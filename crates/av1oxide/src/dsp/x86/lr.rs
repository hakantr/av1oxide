//! 8 bpc loop restoration (Wiener / SGRPROJ) x86_64 AVX2 çekirdekleri (`D02745`,
//! `D02752`, `D02727`, `D02733`, `D02739`; P46 Adım 3 / Paket A).
//!
//! ## Kaynak eşlemesi (`dav1d` @ `99f3354`, salt-okunur)
//!
//! | Kayıt | Yuva | Sembol | Kaynak |
//! |---|---|---|---|
//! | `D02745` | `wiener[0]` | `dav1d_wiener_filter7_8bpc_avx2` | `src/x86/looprestoration_avx2.asm:252-558`, `src/x86/looprestoration.h:73` |
//! | `D02752` | `wiener[1]` | `dav1d_wiener_filter5_8bpc_avx2` | `src/x86/looprestoration_avx2.asm:252-558`, `src/x86/looprestoration.h:74` |
//! | `D02727` | `sgr[0]` | `dav1d_sgr_filter_5x5_8bpc_avx2` | `src/x86/looprestoration_avx2.asm:560-1565`, `src/x86/looprestoration.h:75-77` |
//! | `D02733` | `sgr[1]` | `dav1d_sgr_filter_3x3_8bpc_avx2` | `src/x86/looprestoration_avx2.asm:560-1565`, `src/x86/looprestoration.h:75-77` |
//! | `D02739` | `sgr[2]` | `dav1d_sgr_filter_mix_8bpc_avx2` | `src/x86/looprestoration_avx2.asm:560-1565`, `src/x86/looprestoration.h:75-77` |
//!
//! ## Yalıtım ve güvenlik (P34 / GUV-02 / GUV-04)
//!
//! - Bu modülde tüm SIMD işlevleri yalnız `#[target_feature(enable = "avx2")]`
//!   taşır; EVEX yönergesi üretilmez (`0` EVEX).
//! - Kopyasız O(1) sözleşme: girişte [`wiener_sozlesmesi::<8>`] veya
//!   [`sgr_sozlesmesi::<8>`] ve `Avx2Token::new(CpuFlags::detect())`
//!   denetlenir; sözleşme dışı girdide ilgili skaler devir yardımcısıyla
//!   skaler gövdeye devredilir.
//! - Sınır-güvenli (`SentinelBuffer` / `OverReadProbe`): her kaynak satırı
//!   yalnız sözleşmenin izin verdiği pikseller okunarak yığın üzerindeki
//!   dolgulu `[u8; 420]` tamponuna hazırlanır; çıktı da yalnız `[0, w)`
//!   sütunlarına yazılır.

#![allow(unsafe_code)]
#![allow(clippy::needless_range_loop, clippy::too_many_arguments)]

use core::arch::x86_64::{
    __m128i, __m256i, _mm_alignr_epi8, _mm_cvtsi32_si128, _mm_packus_epi16, _mm_set1_epi8,
    _mm_slli_si128, _mm256_add_epi16, _mm256_add_epi32, _mm256_adds_epi16, _mm256_andnot_si256,
    _mm256_blendv_epi8, _mm256_castsi256_si128, _mm256_cmpeq_epi32, _mm256_cmpgt_epi8,
    _mm256_cvtepi32_ps, _mm256_cvtepu8_epi16, _mm256_cvtepu8_epi32, _mm256_cvttps_epi32,
    _mm256_div_ps, _mm256_extracti128_si256, _mm256_madd_epi16, _mm256_maddubs_epi16,
    _mm256_max_epi32, _mm256_min_epi32, _mm256_min_epu32, _mm256_mullo_epi16, _mm256_mullo_epi32,
    _mm256_packs_epi32, _mm256_packus_epi16, _mm256_permute4x64_epi64, _mm256_set_m128i,
    _mm256_set1_epi8, _mm256_set1_epi16, _mm256_set1_epi32, _mm256_setzero_si256,
    _mm256_shuffle_epi8, _mm256_slli_epi16, _mm256_srai_epi16, _mm256_srai_epi32,
    _mm256_srli_epi32, _mm256_sub_epi32, _mm256_unpackhi_epi16, _mm256_unpacklo_epi16,
};

use crate::cpu::Avx2Token;
use crate::dsp::lr::{
    LrBitDepth, LrEdgeFlags, LrFilterFn, LrParams, sgr_skaler_devret, sgr_sozlesmesi,
    wiener_skaler_devret, wiener_sozlesmesi,
};
use crate::dsp::x86::lr_sse2::{HOR_STRIDE, LrCtx, PAD_ROW_LEN, RowRef, pad_row_8bpc};
use crate::dsp::x86::lr_ssse3::{SGR_BUF_STRIDE, SGR_OUT_STRIDE, SgrRows};
use crate::dsp::x86::mem;

/// 8 bpc `wiener[tap_idx]` AVX2 kurucusu (`D02745`, `D02752`).
#[must_use]
pub const fn wiener_filter_fn(_token: Avx2Token, tap_idx: usize) -> Option<LrFilterFn> {
    match tap_idx {
        0 => Some(wiener_filter7_8bpc_avx2),
        1 => Some(wiener_filter5_8bpc_avx2),
        _ => None,
    }
}

/// 8 bpc `sgr[sgr_idx]` AVX2 kurucusu (`D02727`, `D02733`, `D02739`).
#[must_use]
pub const fn sgr_filter_fn(_token: Avx2Token, sgr_idx: usize) -> Option<LrFilterFn> {
    match sgr_idx {
        0 => Some(sgr_filter_5x5_8bpc_avx2),
        1 => Some(sgr_filter_3x3_8bpc_avx2),
        2 => Some(sgr_filter_mix_8bpc_avx2),
        _ => None,
    }
}

/// 8 bpc 7-dokunuşlu Wiener filtresi — AVX2 (`D02745`, `wiener[0]`).
fn wiener_filter7_8bpc_avx2(
    dst: &mut [u8],
    stride: usize,
    left: &[u8],
    lpf: &[u8],
    lpf_stride: usize,
    lpf_x: usize,
    w: usize,
    h: usize,
    params: &LrParams,
    edges: LrEdgeFlags,
    bd: LrBitDepth,
) {
    wiener_8bpc_avx2::<false>(
        0, dst, stride, left, lpf, lpf_stride, lpf_x, w, h, params, edges, bd,
    );
}

/// 8 bpc 5-dokunuşlu Wiener filtresi — AVX2 (`D02752`, `wiener[1]`).
fn wiener_filter5_8bpc_avx2(
    dst: &mut [u8],
    stride: usize,
    left: &[u8],
    lpf: &[u8],
    lpf_stride: usize,
    lpf_x: usize,
    w: usize,
    h: usize,
    params: &LrParams,
    edges: LrEdgeFlags,
    bd: LrBitDepth,
) {
    wiener_8bpc_avx2::<true>(
        1, dst, stride, left, lpf, lpf_stride, lpf_x, w, h, params, edges, bd,
    );
}

/// 8 bpc SGR 5×5 filtresi — AVX2 (`D02727`, `sgr[0]`).
fn sgr_filter_5x5_8bpc_avx2(
    dst: &mut [u8],
    stride: usize,
    left: &[u8],
    lpf: &[u8],
    lpf_stride: usize,
    lpf_x: usize,
    w: usize,
    h: usize,
    params: &LrParams,
    edges: LrEdgeFlags,
    bd: LrBitDepth,
) {
    sgr_8bpc_avx2::<0>(
        dst, stride, left, lpf, lpf_stride, lpf_x, w, h, params, edges, bd,
    );
}

/// 8 bpc SGR 3×3 filtresi — AVX2 (`D02733`, `sgr[1]`).
fn sgr_filter_3x3_8bpc_avx2(
    dst: &mut [u8],
    stride: usize,
    left: &[u8],
    lpf: &[u8],
    lpf_stride: usize,
    lpf_x: usize,
    w: usize,
    h: usize,
    params: &LrParams,
    edges: LrEdgeFlags,
    bd: LrBitDepth,
) {
    sgr_8bpc_avx2::<1>(
        dst, stride, left, lpf, lpf_stride, lpf_x, w, h, params, edges, bd,
    );
}

/// 8 bpc SGR karma (5×5 + 3×3) filtresi — AVX2 (`D02739`, `sgr[2]`).
fn sgr_filter_mix_8bpc_avx2(
    dst: &mut [u8],
    stride: usize,
    left: &[u8],
    lpf: &[u8],
    lpf_stride: usize,
    lpf_x: usize,
    w: usize,
    h: usize,
    params: &LrParams,
    edges: LrEdgeFlags,
    bd: LrBitDepth,
) {
    sgr_8bpc_avx2::<2>(
        dst, stride, left, lpf, lpf_stride, lpf_x, w, h, params, edges, bd,
    );
}

#[inline(always)]
fn wiener_8bpc_avx2<const FIVE_TAP: bool>(
    tap_idx: usize,
    dst: &mut [u8],
    stride: usize,
    left: &[u8],
    lpf: &[u8],
    lpf_stride: usize,
    lpf_x: usize,
    w: usize,
    h: usize,
    params: &LrParams,
    edges: LrEdgeFlags,
    bd: LrBitDepth,
) {
    if !wiener_sozlesmesi::<8>(
        tap_idx,
        dst.len(),
        stride,
        left.len(),
        lpf.len(),
        lpf_stride,
        lpf_x,
        w,
        h,
        params,
        edges,
        bd,
    ) {
        wiener_skaler_devret::<8>(
            tap_idx, dst, stride, left, lpf, lpf_stride, lpf_x, w, h, params, edges, bd,
        );
        return;
    }
    let LrParams::Wiener { filter } = params else {
        return;
    };
    let c = LrCtx {
        left,
        lpf,
        stride,
        lpf_stride,
        lpf_x,
        w,
        edges,
    };
    // SAFETY: (1) ISA: bu işlevin adresi yalnız `Avx2Token` ile verilir (`wiener_filter_fn`);
    // belirteç AVX2 tespiti + maske izninin kanıtıdır. (2) sınır: `wiener_sozlesmesi::<8>` `dst`,
    // `left` ve `lpf` dilimlerinin sınırlarını O(1) doğruladı; yatay geçiş kaynak satırları
    // sınır denetimli dilimlerden (`yukle32` / `yukle16`) yükler, `w + 3` ötesindeki baytlar
    // yalnız kullanılmayan çıktı sütunlarına karışır ve çıktı yalnız `[0, w)` aralığına
    // yazılır. (3) hizalama/takma ad: tüm vektör yükleme ve saklamaları `mem`
    // içindeki hizasız sabit boyutlu dizi yardımcılarıyla yapılır.
    unsafe {
        wiener_avx2_giris::<FIVE_TAP>(dst, &c, h, filter);
    }
}

#[inline(always)]
fn sgr_8bpc_avx2<const SGR_IDX: usize>(
    dst: &mut [u8],
    stride: usize,
    left: &[u8],
    lpf: &[u8],
    lpf_stride: usize,
    lpf_x: usize,
    w: usize,
    h: usize,
    params: &LrParams,
    edges: LrEdgeFlags,
    bd: LrBitDepth,
) {
    if !sgr_sozlesmesi::<8>(
        SGR_IDX,
        dst.len(),
        stride,
        left.len(),
        lpf.len(),
        lpf_stride,
        lpf_x,
        w,
        h,
        params,
        edges,
        bd,
    ) {
        sgr_skaler_devret::<8>(
            SGR_IDX, dst, stride, left, lpf, lpf_stride, lpf_x, w, h, params, edges, bd,
        );
        return;
    }
    let LrParams::Sgr { s0, s1, w0, w1 } = *params else {
        return;
    };
    let c = LrCtx {
        left,
        lpf,
        stride,
        lpf_stride,
        lpf_x,
        w,
        edges,
    };
    // SAFETY: (1) ISA: bu işlevin adresi yalnız `Avx2Token` ile verilir (`sgr_filter_fn`);
    // belirteç AVX2 tespiti + maske izninin kanıtıdır. (2) sınır: `sgr_sozlesmesi::<8>` `dst`,
    // `left` ve `lpf` dilimlerinin sınırlarını O(1) doğruladı; `pad_row_8bpc` yalnız
    // izinli pikselleri yığın tamponuna kopyalar ve çıktı yalnız `[0, w)` aralığına
    // yazılır. (3) hizalama/takma ad: tüm vektör yükleme ve saklamaları `mem`
    // içindeki hizasız sabit boyutlu dizi yardımcılarıyla yapılır.
    unsafe {
        match SGR_IDX {
            0 => sgr_5x5_avx2_giris(dst, &c, h, s0, w0),
            1 => sgr_3x3_avx2_giris(dst, &c, h, s1, w1),
            _ => sgr_mix_avx2_giris(dst, &c, h, s0, s1, w0, w1),
        }
    }
}

// ---------------------------------------------------------------------------
// Wiener AVX2 (256-bit, 16 piksel / adım)
// ---------------------------------------------------------------------------

// W1: dav1d `wiener_filter7_8bpc_avx2` yöntemi. Yatay geçiş bayt alanında: 32 piksel
// için iki 32 baytlık yükleme (`pad[x]`, `pad[x + 8]`), `pshufb` ile simetrik dokunuş
// çiftleri ve `pmaddubsw`; merkez `pmullw` + `p << 7`. Ara değer `hor' = hor − 2040`
// (`paddsw` doyması C'nin `[0, 8191]` kırpmasıdır). Dikey geçişte `Σ f1 = 128` olduğundan
// ofset ve yuvarlama sadeleşir: `v = clip((Σ f1[k] · hor'_k) >> 11, 0, 255)`.
// Ara satırlar 7 yuvalı halkada; yeni satır boş yuvaya doğrudan yazılır (kopya yok).
// Yatay çıktı 32'lik parça içinde `[A | B]` düzenindedir (A şeritleri: x..x+8, x+16..x+24;
// B: x+8..x+16, x+24..x+32); dikey geçiş aynı düzende okur, `packuswb(A, B)` doğal sırayı verir.

/// Şerit başına dokunuş seçme maskeleri (`pad[x]` tabanlı; iki şeritte aynı):
/// 0: `(p[−3], p[+3])`, 1: `(p[−2], p[−1])`, 2: `(p[+2], p[+1])`, 3: merkez `u16`.
const WIENER_SEC: [[u8; 32]; 4] = {
    let mut t = [[0u8; 32]; 4];
    let mut yari = 0;
    while yari < 2 {
        let mut j = 0;
        while j < 8 {
            let o = yari * 16 + 2 * j;
            t[0][o] = j as u8;
            t[0][o + 1] = (j + 6) as u8;
            t[1][o] = (j + 1) as u8;
            t[1][o + 1] = (j + 2) as u8;
            t[2][o] = (j + 5) as u8;
            t[2][o + 1] = (j + 4) as u8;
            t[3][o] = (j + 3) as u8;
            t[3][o + 1] = 0x80;
            j += 1;
        }
        yari += 1;
    }
    t
};

/// `0, 1, …, 31`.
const SIRA32: [u8; 32] = {
    let mut t = [0u8; 32];
    let mut i = 0;
    while i < 32 {
        t[i] = i as u8;
        i += 1;
    }
    t
};

/// `src[o..o + 32]`; dilim sonunu aşan kısım (yalnız düzlem sonundaki satırlarda) sıfırdır.
/// Aşan baytlar `w + 3` ötesindedir ve geçerli çıktıya karışmaz.
#[target_feature(enable = "avx2")]
#[inline]
fn yukle32(src: &[u8], o: usize) -> __m256i {
    if let Some(p) = src.get(o..o + 32) {
        mem::load_u8x32(mem::chunk::<u8, 32>(p, 0))
    } else {
        let mut t = [0u8; 32];
        let kalan = src.get(o..).unwrap_or(&[]);
        let n = kalan.len().min(32);
        t[..n].copy_from_slice(&kalan[..n]);
        mem::load_u8x32(&t)
    }
}

/// `src[o..o + 16]`; aşan kısım [`yukle32`] gibi.
#[target_feature(enable = "avx2")]
#[inline]
fn yukle16(src: &[u8], o: usize) -> __m128i {
    if let Some(p) = src.get(o..o + 16) {
        mem::load_u8x16(mem::chunk::<u8, 16>(p, 0))
    } else {
        let mut t = [0u8; 16];
        let kalan = src.get(o..).unwrap_or(&[]);
        let n = kalan.len().min(16);
        t[..n].copy_from_slice(&kalan[..n]);
        mem::load_u8x16(&t)
    }
}

#[target_feature(enable = "avx2")]
#[inline]
fn wiener_h8_avx2<const FIVE_TAP: bool>(
    out: &mut [i16; HOR_STRIDE],
    c: &LrCtx<'_>,
    dst: &[u8],
    row: RowRef,
    fh: &[i16; 8],
) {
    // Dolgu tamponu yok: satır kaynaktan doğrudan yüklenir, kenarlar yazmaçta kurulur
    // (bayt saklamalarının ardından gelen geniş yüklemelerdeki saklama→yükleme iletimi
    // bozulması ve satır kopyası kalkar). `P[k]` = satırın `k`. pikseli; `a = P[x−3..x+29]`,
    // `b = P[x+5..x+37]`.
    let w = c.w;
    let have_left = c.edges.contains(LrEdgeFlags::HAVE_LEFT);
    let have_right = c.edges.contains(LrEdgeFlags::HAVE_RIGHT);
    let (src, base) = match row {
        RowRef::Main(r) => (dst, r * c.stride),
        RowRef::Lpf(k) => (c.lpf, k * c.lpf_stride + c.lpf_x),
    };
    // `P[−3..0]` 13..16. baytlarda.
    let sol = if have_left {
        let d = match row {
            RowRef::Main(r) => {
                let l = &c.left[r * 4..r * 4 + 4];
                i32::from_le_bytes([l[0], l[1], l[2], l[3]])
            }
            RowRef::Lpf(_) => i32::from_le_bytes([0, src[base - 3], src[base - 2], src[base - 1]]),
        };
        _mm_slli_si128::<12>(_mm_cvtsi32_si128(d))
    } else {
        _mm_set1_epi8(src[base] as i8)
    };
    let son = _mm256_set1_epi8(src[base + w - 1] as i8);
    let sira = mem::load_u8x32(&SIRA32);
    // `!have_right`: `P[k ≥ w]` = `P[w − 1]`; `ilk` vektörün 0. baytının `P` dizini.
    let sag = |v: __m256i, ilk: isize| {
        let lim = (w as isize - 1 - ilk).clamp(-1, 127) as i8;
        if have_right || lim >= 31 {
            v
        } else {
            _mm256_blendv_epi8(v, son, _mm256_cmpgt_epi8(sira, _mm256_set1_epi8(lim)))
        }
    };
    let s0 = mem::load_u8x32(&WIENER_SEC[0]);
    let s1 = mem::load_u8x32(&WIENER_SEC[1]);
    let s2 = mem::load_u8x32(&WIENER_SEC[2]);
    let s3 = mem::load_u8x32(&WIENER_SEC[3]);
    // Katsayılar `i8` (`f0 ∈ [−5, 10]`, `f1 ∈ [−23, 8]`, `f2 ∈ [−17, 46]`); merkez
    // (128'siz) `f3 = −2(f0 + f1 + f2)` `i16`.
    let k0 = _mm256_set1_epi8(fh[0] as i8);
    let k12 = _mm256_set1_epi16(i16::from_le_bytes([fh[1] as i8 as u8, fh[2] as i8 as u8]));
    let k3 = _mm256_set1_epi16(fh[3]);
    let ofs = _mm256_set1_epi16(-16380);
    let ek = _mm256_set1_epi16(2056);
    let blok = |r: __m256i| {
        let mut t = _mm256_add_epi16(
            _mm256_maddubs_epi16(_mm256_shuffle_epi8(r, s1), k12),
            _mm256_maddubs_epi16(_mm256_shuffle_epi8(r, s2), k12),
        );
        if !FIVE_TAP {
            t = _mm256_add_epi16(t, _mm256_maddubs_epi16(_mm256_shuffle_epi8(r, s0), k0));
        }
        let p = _mm256_shuffle_epi8(r, s3);
        t = _mm256_add_epi16(t, _mm256_mullo_epi16(p, k3));
        let t = _mm256_adds_epi16(t, _mm256_add_epi16(_mm256_slli_epi16::<7>(p), ofs));
        _mm256_add_epi16(_mm256_srai_epi16::<3>(t), ek)
    };
    let mut x = 0usize;
    while x < w {
        let a = if x == 0 {
            let lo = _mm_alignr_epi8::<13>(yukle16(src, base), sol);
            _mm256_set_m128i(yukle16(src, base + 13), lo)
        } else {
            yukle32(src, base + x - 3)
        };
        let a = sag(a, x as isize - 3);
        let b = sag(yukle32(src, base + x + 5), x as isize + 5);
        mem::store_i16x16(mem::chunk_mut::<i16, 16>(out, x), blok(a));
        mem::store_i16x16(mem::chunk_mut::<i16, 16>(out, x + 16), blok(b));
        x += 32;
    }
}

#[target_feature(enable = "avx2")]
#[inline]
fn wiener_v8_avx2<const FIVE_TAP: bool>(
    dst: &mut [u8],
    c: &LrCtx<'_>,
    p_row: usize,
    r: [&[i16; HOR_STRIDE]; 7],
    fv: &[i16; 8],
) {
    let cift = |a: i16, b: i16| _mm256_set1_epi32(i32::from(a as u16) | (i32::from(b) << 16));
    let (ka, kb) = if FIVE_TAP {
        (cift(fv[1], fv[2]), cift(fv[3], 0))
    } else {
        (cift(fv[0], fv[1]), cift(fv[2], fv[3]))
    };
    let z = _mm256_setzero_si256();
    let blok = |o: usize| {
        let y = |k: usize| mem::load_i16x16(mem::chunk::<i16, 16>(r[k], o));
        let v1 = _mm256_add_epi16(y(1), y(5));
        let v2 = _mm256_add_epi16(y(2), y(4));
        let v3 = y(3);
        let (a, b) = if FIVE_TAP {
            (v1, v2)
        } else {
            (_mm256_add_epi16(y(0), y(6)), v1)
        };
        let (cc, d) = if FIVE_TAP { (v3, z) } else { (v2, v3) };
        let lo = _mm256_add_epi32(
            _mm256_madd_epi16(_mm256_unpacklo_epi16(a, b), ka),
            _mm256_madd_epi16(_mm256_unpacklo_epi16(cc, d), kb),
        );
        let hi = _mm256_add_epi32(
            _mm256_madd_epi16(_mm256_unpackhi_epi16(a, b), ka),
            _mm256_madd_epi16(_mm256_unpackhi_epi16(cc, d), kb),
        );
        _mm256_packs_epi32(_mm256_srai_epi32::<11>(lo), _mm256_srai_epi32::<11>(hi))
    };
    let base = p_row * c.stride;
    let mut x = 0usize;
    while x < c.w {
        let v = _mm256_packus_epi16(blok(x), blok(x + 16));
        if x + 32 <= c.w {
            mem::store_u8x32(mem::chunk_mut::<u8, 32>(dst, base + x), v);
        } else {
            let mut t = [0u8; 32];
            mem::store_u8x32(&mut t, v);
            let n = c.w - x;
            dst[base + x..base + c.w].copy_from_slice(&t[..n]);
        }
        x += 32;
    }
}

struct WienerAvx2State {
    hor: [[i16; HOR_STRIDE]; 7],
    ptrs: [usize; 7],
}

impl WienerAvx2State {
    #[target_feature(enable = "avx2")]
    #[inline]
    fn filter_h<const FIVE_TAP: bool>(
        &mut self,
        c: &LrCtx<'_>,
        dst: &[u8],
        row: RowRef,
        r: usize,
        fh: &[i16; 8],
    ) {
        wiener_h8_avx2::<FIVE_TAP>(&mut self.hor[r], c, dst, row, fh);
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    fn filter_v<const FIVE_TAP: bool>(
        &mut self,
        dst: &mut [u8],
        c: &LrCtx<'_>,
        p_row: usize,
        fv: &[i16; 8],
    ) {
        let p = self.ptrs;
        let h = &self.hor;
        wiener_v8_avx2::<FIVE_TAP>(
            dst,
            c,
            p_row,
            [
                &h[p[0]], &h[p[1]], &h[p[2]], &h[p[3]], &h[p[4]], &h[p[5]], &h[p[5]],
            ],
            fv,
        );
        self.ptrs.copy_within(1..6, 0);
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    fn filter_hv<const FIVE_TAP: bool>(
        &mut self,
        dst: &mut [u8],
        c: &LrCtx<'_>,
        p_row: usize,
        row: RowRef,
        filter: &[[i16; 8]; 2],
    ) {
        // `ptrs[0..6]` en çok 6 yuva kullanır; 7 yuvanın biri her zaman boştur.
        let p = self.ptrs;
        let bos = (0..7).find(|s| !p[..6].contains(s)).unwrap_or(6);
        wiener_h8_avx2::<FIVE_TAP>(&mut self.hor[bos], c, dst, row, &filter[0]);
        let h = &self.hor;
        wiener_v8_avx2::<FIVE_TAP>(
            dst,
            c,
            p_row,
            [
                &h[p[0]], &h[p[1]], &h[p[2]], &h[p[3]], &h[p[4]], &h[p[5]], &h[bos],
            ],
            &filter[1],
        );
        self.ptrs.copy_within(1..6, 0);
        self.ptrs[5] = bos;
    }
}

#[target_feature(enable = "avx2")]
fn wiener_avx2_giris<const FIVE_TAP: bool>(
    dst: &mut [u8],
    c: &LrCtx<'_>,
    h: usize,
    filter: &[[i16; 8]; 2],
) {
    let fh = &filter[0];
    let fv = &filter[1];
    let mut st = WienerAvx2State {
        hor: [[0; HOR_STRIDE]; 7],
        ptrs: [0; 7],
    };
    let mut h = h;
    let mut src_row = 0usize;
    let mut p_row = 0usize;

    let tail: usize = 'akis: {
        if c.edges.contains(LrEdgeFlags::HAVE_TOP) {
            st.ptrs[..6].copy_from_slice(&[0, 0, 1, 2, 2, 2]);
            st.filter_h::<FIVE_TAP>(c, dst, RowRef::Lpf(0), 0, fh);
            st.filter_h::<FIVE_TAP>(c, dst, RowRef::Lpf(1), 1, fh);
            st.filter_h::<FIVE_TAP>(c, dst, RowRef::Main(src_row), 2, fh);
            src_row += 1;
            h -= 1;
            if h == 0 {
                break 'akis 1;
            }
            st.ptrs[4] = 3;
            st.ptrs[5] = 3;
            st.filter_h::<FIVE_TAP>(c, dst, RowRef::Main(src_row), 3, fh);
            src_row += 1;
            h -= 1;
            if h == 0 {
                break 'akis 2;
            }
            st.ptrs[5] = 4;
            st.filter_h::<FIVE_TAP>(c, dst, RowRef::Main(src_row), 4, fh);
            src_row += 1;
            h -= 1;
            if h == 0 {
                break 'akis 3;
            }
        } else {
            st.ptrs[..6].copy_from_slice(&[0; 6]);
            st.filter_h::<FIVE_TAP>(c, dst, RowRef::Main(src_row), 0, fh);
            src_row += 1;
            h -= 1;
            if h == 0 {
                break 'akis 1;
            }
            st.ptrs[4] = 1;
            st.ptrs[5] = 1;
            st.filter_h::<FIVE_TAP>(c, dst, RowRef::Main(src_row), 1, fh);
            src_row += 1;
            h -= 1;
            if h == 0 {
                break 'akis 2;
            }
            st.ptrs[5] = 2;
            st.filter_h::<FIVE_TAP>(c, dst, RowRef::Main(src_row), 2, fh);
            src_row += 1;
            h -= 1;
            if h == 0 {
                break 'akis 3;
            }
            st.ptrs[6] = 3;
            st.filter_hv::<FIVE_TAP>(dst, c, p_row, RowRef::Main(src_row), filter);
            src_row += 1;
            p_row += 1;
            h -= 1;
            if h == 0 {
                break 'akis 3;
            }
            st.ptrs[6] = 4;
            st.filter_hv::<FIVE_TAP>(dst, c, p_row, RowRef::Main(src_row), filter);
            src_row += 1;
            p_row += 1;
            h -= 1;
            if h == 0 {
                break 'akis 3;
            }
        }

        st.ptrs[6] = st.ptrs[5] + 1;
        loop {
            st.filter_hv::<FIVE_TAP>(dst, c, p_row, RowRef::Main(src_row), filter);
            src_row += 1;
            p_row += 1;
            h -= 1;
            if h == 0 {
                break;
            }
        }

        if !c.edges.contains(LrEdgeFlags::HAVE_BOTTOM) {
            break 'akis 3;
        }
        st.filter_hv::<FIVE_TAP>(dst, c, p_row, RowRef::Lpf(6), filter);
        p_row += 1;
        st.filter_hv::<FIVE_TAP>(dst, c, p_row, RowRef::Lpf(7), filter);
        p_row += 1;
        1
    };

    for _ in 0..tail {
        st.filter_v::<FIVE_TAP>(dst, c, p_row, fv);
        p_row += 1;
    }
}

// ---------------------------------------------------------------------------
// SGR AVX2 (256-bit, 8 i32 / 16 u8)
// ---------------------------------------------------------------------------

#[target_feature(enable = "avx2")]
#[inline]
fn box3_row_h_avx2(
    sumsq: &mut [i32; SGR_BUF_STRIDE],
    sum: &mut [i32; SGR_BUF_STRIDE],
    pad: &[u8; PAD_ROW_LEN],
    w: usize,
) {
    let z = _mm256_setzero_si256();
    let mut j = 0usize;
    while j < w + 2 {
        let a = _mm256_cvtepu8_epi16(mem::load_u8x16(mem::chunk::<u8, 16>(pad, j + 1)));
        let b = _mm256_cvtepu8_epi16(mem::load_u8x16(mem::chunk::<u8, 16>(pad, j + 2)));
        let c = _mm256_cvtepu8_epi16(mem::load_u8x16(mem::chunk::<u8, 16>(pad, j + 3)));

        let s16 = _mm256_permute4x64_epi64::<0xD8>(_mm256_add_epi16(_mm256_add_epi16(a, b), c));
        mem::store_i32x8(
            mem::chunk_mut::<i32, 8>(sum, j),
            _mm256_unpacklo_epi16(s16, z),
        );
        mem::store_i32x8(
            mem::chunk_mut::<i32, 8>(sum, j + 8),
            _mm256_unpackhi_epi16(s16, z),
        );

        let a_p = _mm256_permute4x64_epi64::<0xD8>(a);
        let b_p = _mm256_permute4x64_epi64::<0xD8>(b);
        let c_p = _mm256_permute4x64_epi64::<0xD8>(c);
        let ab_lo = _mm256_unpacklo_epi16(a_p, b_p);
        let ab_hi = _mm256_unpackhi_epi16(a_p, b_p);
        let c0_lo = _mm256_unpacklo_epi16(c_p, z);
        let c0_hi = _mm256_unpackhi_epi16(c_p, z);
        let sq_lo = _mm256_add_epi32(
            _mm256_madd_epi16(ab_lo, ab_lo),
            _mm256_madd_epi16(c0_lo, c0_lo),
        );
        let sq_hi = _mm256_add_epi32(
            _mm256_madd_epi16(ab_hi, ab_hi),
            _mm256_madd_epi16(c0_hi, c0_hi),
        );
        mem::store_i32x8(mem::chunk_mut::<i32, 8>(sumsq, j), sq_lo);
        mem::store_i32x8(mem::chunk_mut::<i32, 8>(sumsq, j + 8), sq_hi);
        j += 16;
    }
}

#[target_feature(enable = "avx2")]
#[inline]
fn box5_row_h_avx2(
    sumsq: &mut [i32; SGR_BUF_STRIDE],
    sum: &mut [i32; SGR_BUF_STRIDE],
    pad: &[u8; PAD_ROW_LEN],
    w: usize,
) {
    let z = _mm256_setzero_si256();
    let mut j = 0usize;
    while j < w + 2 {
        let a = _mm256_cvtepu8_epi16(mem::load_u8x16(mem::chunk::<u8, 16>(pad, j)));
        let b = _mm256_cvtepu8_epi16(mem::load_u8x16(mem::chunk::<u8, 16>(pad, j + 1)));
        let c = _mm256_cvtepu8_epi16(mem::load_u8x16(mem::chunk::<u8, 16>(pad, j + 2)));
        let d = _mm256_cvtepu8_epi16(mem::load_u8x16(mem::chunk::<u8, 16>(pad, j + 3)));
        let e = _mm256_cvtepu8_epi16(mem::load_u8x16(mem::chunk::<u8, 16>(pad, j + 4)));

        let s16 = _mm256_permute4x64_epi64::<0xD8>(_mm256_add_epi16(
            _mm256_add_epi16(_mm256_add_epi16(a, b), _mm256_add_epi16(c, d)),
            e,
        ));
        mem::store_i32x8(
            mem::chunk_mut::<i32, 8>(sum, j),
            _mm256_unpacklo_epi16(s16, z),
        );
        mem::store_i32x8(
            mem::chunk_mut::<i32, 8>(sum, j + 8),
            _mm256_unpackhi_epi16(s16, z),
        );

        let a_p = _mm256_permute4x64_epi64::<0xD8>(a);
        let b_p = _mm256_permute4x64_epi64::<0xD8>(b);
        let c_p = _mm256_permute4x64_epi64::<0xD8>(c);
        let d_p = _mm256_permute4x64_epi64::<0xD8>(d);
        let e_p = _mm256_permute4x64_epi64::<0xD8>(e);
        let ab_lo = _mm256_unpacklo_epi16(a_p, b_p);
        let ab_hi = _mm256_unpackhi_epi16(a_p, b_p);
        let cd_lo = _mm256_unpacklo_epi16(c_p, d_p);
        let cd_hi = _mm256_unpackhi_epi16(c_p, d_p);
        let e0_lo = _mm256_unpacklo_epi16(e_p, z);
        let e0_hi = _mm256_unpackhi_epi16(e_p, z);
        let sq_lo = _mm256_add_epi32(
            _mm256_add_epi32(
                _mm256_madd_epi16(ab_lo, ab_lo),
                _mm256_madd_epi16(cd_lo, cd_lo),
            ),
            _mm256_madd_epi16(e0_lo, e0_lo),
        );
        let sq_hi = _mm256_add_epi32(
            _mm256_add_epi32(
                _mm256_madd_epi16(ab_hi, ab_hi),
                _mm256_madd_epi16(cd_hi, cd_hi),
            ),
            _mm256_madd_epi16(e0_hi, e0_hi),
        );
        mem::store_i32x8(mem::chunk_mut::<i32, 8>(sumsq, j), sq_lo);
        mem::store_i32x8(mem::chunk_mut::<i32, 8>(sumsq, j + 8), sq_hi);
        j += 16;
    }
}

/// SG1: `calc_row_ab` sekiz şeritte, dikey toplamın hemen ardından yazmaçta
/// (`p = max(a·n − b², 0)`, `z = (p·s + 2^19) >> 20` `u32` sarmalı, `x = X_BY_X[min(z, 255)]`
/// `vpgatherdd` ile, `a' = (x·b·one_by_x + 2^11) >> 12`, `b' = x`). Skaler biçimle bit düzeyinde
/// aynıdır (`pmulld` alt 32 biti = `wrapping_mul`).
#[target_feature(enable = "avx2")]
#[inline]
fn ab8_avx2<const N: i32, const ONE_BY_X: i32>(
    vq: __m256i,
    vs: __m256i,
    sv: __m256i,
) -> (__m256i, __m256i) {
    let p = _mm256_max_epi32(
        _mm256_sub_epi32(
            _mm256_mullo_epi32(vq, _mm256_set1_epi32(N)),
            _mm256_mullo_epi32(vs, vs),
        ),
        _mm256_setzero_si256(),
    );
    let z = _mm256_srli_epi32::<20>(_mm256_add_epi32(
        _mm256_mullo_epi32(p, sv),
        _mm256_set1_epi32(1 << 19),
    ));
    // SG3: `X_BY_X[z] = (256 + (z + 1) / 2) / (z + 1)` (`1 ≤ z ≤ 254`; `z = 0` → 255 `min` ile,
    // `z ≥ 255` → 0). Bölüm `f32` ile kesin: pay/payda küçük tamsayılardır, tam bölümde sonuç
    // tamdır, değilse en yakın tamsayıya uzaklık `≥ 1/256` göreli hatadan çok büyüktür.
    let zc = _mm256_min_epu32(z, _mm256_set1_epi32(255));
    let z1 = _mm256_add_epi32(zc, _mm256_set1_epi32(1));
    let pay = _mm256_add_epi32(_mm256_set1_epi32(256), _mm256_srli_epi32::<1>(z1));
    let q = _mm256_cvttps_epi32(_mm256_div_ps(
        _mm256_cvtepi32_ps(pay),
        _mm256_cvtepi32_ps(z1),
    ));
    let x = _mm256_andnot_si256(
        _mm256_cmpeq_epi32(zc, _mm256_set1_epi32(255)),
        _mm256_min_epi32(q, _mm256_set1_epi32(255)),
    );
    let a = _mm256_srli_epi32::<12>(_mm256_add_epi32(
        _mm256_mullo_epi32(_mm256_mullo_epi32(x, vs), _mm256_set1_epi32(ONE_BY_X)),
        _mm256_set1_epi32(1 << 11),
    ));
    (a, x)
}

#[target_feature(enable = "avx2")]
#[inline]
fn box3_vert_avx2<const K: usize>(
    sums: &SgrRows<3>,
    sp: &mut [usize; 3],
    ab: &mut SgrRows<K>,
    out: usize,
    w: usize,
    s: u32,
) {
    let (oa, ob) = (&mut ab.sq[out], &mut ab.s[out]);
    let (q0, q1, q2) = (&sums.sq[sp[0]], &sums.sq[sp[1]], &sums.sq[sp[2]]);
    let (s0, s1, s2) = (&sums.s[sp[0]], &sums.s[sp[1]], &sums.s[sp[2]]);
    let sv = _mm256_set1_epi32(s as i32);
    let mut x = 0usize;
    while x < w + 2 {
        let vq = _mm256_add_epi32(
            _mm256_add_epi32(
                mem::load_i32x8(mem::chunk::<i32, 8>(q0, x)),
                mem::load_i32x8(mem::chunk::<i32, 8>(q1, x)),
            ),
            mem::load_i32x8(mem::chunk::<i32, 8>(q2, x)),
        );
        let vs = _mm256_add_epi32(
            _mm256_add_epi32(
                mem::load_i32x8(mem::chunk::<i32, 8>(s0, x)),
                mem::load_i32x8(mem::chunk::<i32, 8>(s1, x)),
            ),
            mem::load_i32x8(mem::chunk::<i32, 8>(s2, x)),
        );
        let (a, b) = ab8_avx2::<9, 455>(vq, vs, sv);
        mem::store_i32x8(mem::chunk_mut::<i32, 8>(oa, x), a);
        mem::store_i32x8(mem::chunk_mut::<i32, 8>(ob, x), b);
        x += 8;
    }
    sp.rotate_left(1);
}

#[target_feature(enable = "avx2")]
#[inline]
fn box5_vert_avx2(
    sums: &SgrRows<5>,
    sp: &mut [usize; 5],
    ab: &mut SgrRows<2>,
    out: usize,
    w: usize,
    s: u32,
) {
    let (oa, ob) = (&mut ab.sq[out], &mut ab.s[out]);
    let q = [
        &sums.sq[sp[0]],
        &sums.sq[sp[1]],
        &sums.sq[sp[2]],
        &sums.sq[sp[3]],
        &sums.sq[sp[4]],
    ];
    let t = [
        &sums.s[sp[0]],
        &sums.s[sp[1]],
        &sums.s[sp[2]],
        &sums.s[sp[3]],
        &sums.s[sp[4]],
    ];
    let sv = _mm256_set1_epi32(s as i32);
    let mut x = 0usize;
    while x < w + 2 {
        let vq = _mm256_add_epi32(
            _mm256_add_epi32(
                _mm256_add_epi32(
                    mem::load_i32x8(mem::chunk::<i32, 8>(q[0], x)),
                    mem::load_i32x8(mem::chunk::<i32, 8>(q[1], x)),
                ),
                _mm256_add_epi32(
                    mem::load_i32x8(mem::chunk::<i32, 8>(q[2], x)),
                    mem::load_i32x8(mem::chunk::<i32, 8>(q[3], x)),
                ),
            ),
            mem::load_i32x8(mem::chunk::<i32, 8>(q[4], x)),
        );
        let vs = _mm256_add_epi32(
            _mm256_add_epi32(
                _mm256_add_epi32(
                    mem::load_i32x8(mem::chunk::<i32, 8>(t[0], x)),
                    mem::load_i32x8(mem::chunk::<i32, 8>(t[1], x)),
                ),
                _mm256_add_epi32(
                    mem::load_i32x8(mem::chunk::<i32, 8>(t[2], x)),
                    mem::load_i32x8(mem::chunk::<i32, 8>(t[3], x)),
                ),
            ),
            mem::load_i32x8(mem::chunk::<i32, 8>(t[4], x)),
        );
        let (a, b) = ab8_avx2::<25, 164>(vq, vs, sv);
        mem::store_i32x8(mem::chunk_mut::<i32, 8>(oa, x), a);
        mem::store_i32x8(mem::chunk_mut::<i32, 8>(ob, x), b);
        x += 8;
    }
    sp.rotate_left(2);
}

#[target_feature(enable = "avx2")]
#[inline]
fn finish_filter_row1_avx2<const K: usize>(
    tmp: &mut [i32],
    dst: &[u8],
    row_off: usize,
    ab: &SgrRows<K>,
    ap: [usize; 3],
    w: usize,
) {
    let (b0, b1, b2) = (&ab.s[ap[0]], &ab.s[ap[1]], &ab.s[ap[2]]);
    let (a0, a1, a2) = (&ab.sq[ap[0]], &ab.sq[ap[1]], &ab.sq[ap[2]]);
    let c4 = _mm256_set1_epi32(4);
    let c3 = _mm256_set1_epi32(3);
    let rnd = _mm256_set1_epi32(1 << 8);
    let mut src_row = [0u8; HOR_STRIDE];
    src_row[..w].copy_from_slice(&dst[row_off..row_off + w]);

    let mut i = 0usize;
    while i < w {
        let s16 = mem::load_u8x16(mem::chunk::<u8, 16>(&src_row, i));
        let s_lo = _mm256_cvtepu8_epi32(s16);
        // Shift upper 8 bytes down via a second load at `i + 8`.
        let s_hi = _mm256_cvtepu8_epi32(mem::load_u8x16(mem::chunk::<u8, 16>(&src_row, i + 8)));

        for (off, src_v) in [(i, s_lo), (i + 8, s_hi)] {
            let j = off + 1;
            let b_cross = _mm256_add_epi32(
                _mm256_add_epi32(
                    mem::load_i32x8(mem::chunk::<i32, 8>(b1, j)),
                    mem::load_i32x8(mem::chunk::<i32, 8>(b1, j - 1)),
                ),
                _mm256_add_epi32(
                    mem::load_i32x8(mem::chunk::<i32, 8>(b1, j + 1)),
                    _mm256_add_epi32(
                        mem::load_i32x8(mem::chunk::<i32, 8>(b0, j)),
                        mem::load_i32x8(mem::chunk::<i32, 8>(b2, j)),
                    ),
                ),
            );
            let b_diag = _mm256_add_epi32(
                _mm256_add_epi32(
                    mem::load_i32x8(mem::chunk::<i32, 8>(b0, j - 1)),
                    mem::load_i32x8(mem::chunk::<i32, 8>(b2, j - 1)),
                ),
                _mm256_add_epi32(
                    mem::load_i32x8(mem::chunk::<i32, 8>(b0, j + 1)),
                    mem::load_i32x8(mem::chunk::<i32, 8>(b2, j + 1)),
                ),
            );
            let a_v = _mm256_add_epi32(
                _mm256_mullo_epi32(b_cross, c4),
                _mm256_mullo_epi32(b_diag, c3),
            );

            let a_cross = _mm256_add_epi32(
                _mm256_add_epi32(
                    mem::load_i32x8(mem::chunk::<i32, 8>(a1, j)),
                    mem::load_i32x8(mem::chunk::<i32, 8>(a1, j - 1)),
                ),
                _mm256_add_epi32(
                    mem::load_i32x8(mem::chunk::<i32, 8>(a1, j + 1)),
                    _mm256_add_epi32(
                        mem::load_i32x8(mem::chunk::<i32, 8>(a0, j)),
                        mem::load_i32x8(mem::chunk::<i32, 8>(a2, j)),
                    ),
                ),
            );
            let a_diag = _mm256_add_epi32(
                _mm256_add_epi32(
                    mem::load_i32x8(mem::chunk::<i32, 8>(a0, j - 1)),
                    mem::load_i32x8(mem::chunk::<i32, 8>(a2, j - 1)),
                ),
                _mm256_add_epi32(
                    mem::load_i32x8(mem::chunk::<i32, 8>(a0, j + 1)),
                    mem::load_i32x8(mem::chunk::<i32, 8>(a2, j + 1)),
                ),
            );
            let b_v = _mm256_add_epi32(
                _mm256_mullo_epi32(a_cross, c4),
                _mm256_mullo_epi32(a_diag, c3),
            );

            let prod = _mm256_mullo_epi32(a_v, src_v);
            let res = _mm256_srai_epi32::<9>(_mm256_add_epi32(_mm256_sub_epi32(b_v, prod), rnd));
            mem::store_i32x8(mem::chunk_mut::<i32, 8>(tmp, off), res);
        }
        i += 16;
    }
}

#[target_feature(enable = "avx2")]
#[inline]
fn finish_filter2_avx2(
    tmp: &mut [i32; 2 * SGR_OUT_STRIDE],
    dst: &[u8],
    r0_off: usize,
    r1_off: usize,
    ab: &SgrRows<2>,
    ap: [usize; 2],
    w: usize,
    h: usize,
) {
    let (b0, b1) = (&ab.s[ap[0]], &ab.s[ap[1]]);
    let (a0, a1) = (&ab.sq[ap[0]], &ab.sq[ap[1]]);
    let c6 = _mm256_set1_epi32(6);
    let c5 = _mm256_set1_epi32(5);
    let rnd0 = _mm256_set1_epi32(1 << 8);
    let mut src0_row = [0u8; HOR_STRIDE];
    src0_row[..w].copy_from_slice(&dst[r0_off..r0_off + w]);

    let mut i = 0usize;
    while i < w {
        let s_lo = _mm256_cvtepu8_epi32(mem::load_u8x16(mem::chunk::<u8, 16>(&src0_row, i)));
        let s_hi = _mm256_cvtepu8_epi32(mem::load_u8x16(mem::chunk::<u8, 16>(&src0_row, i + 8)));

        for (off, src_v) in [(i, s_lo), (i + 8, s_hi)] {
            let j = off + 1;
            let b_mid = _mm256_add_epi32(
                mem::load_i32x8(mem::chunk::<i32, 8>(b0, j)),
                mem::load_i32x8(mem::chunk::<i32, 8>(b1, j)),
            );
            let b_side = _mm256_add_epi32(
                _mm256_add_epi32(
                    mem::load_i32x8(mem::chunk::<i32, 8>(b0, j - 1)),
                    mem::load_i32x8(mem::chunk::<i32, 8>(b1, j - 1)),
                ),
                _mm256_add_epi32(
                    mem::load_i32x8(mem::chunk::<i32, 8>(b0, j + 1)),
                    mem::load_i32x8(mem::chunk::<i32, 8>(b1, j + 1)),
                ),
            );
            let a_v = _mm256_add_epi32(
                _mm256_mullo_epi32(b_mid, c6),
                _mm256_mullo_epi32(b_side, c5),
            );

            let a_mid = _mm256_add_epi32(
                mem::load_i32x8(mem::chunk::<i32, 8>(a0, j)),
                mem::load_i32x8(mem::chunk::<i32, 8>(a1, j)),
            );
            let a_side = _mm256_add_epi32(
                _mm256_add_epi32(
                    mem::load_i32x8(mem::chunk::<i32, 8>(a0, j - 1)),
                    mem::load_i32x8(mem::chunk::<i32, 8>(a1, j - 1)),
                ),
                _mm256_add_epi32(
                    mem::load_i32x8(mem::chunk::<i32, 8>(a0, j + 1)),
                    mem::load_i32x8(mem::chunk::<i32, 8>(a1, j + 1)),
                ),
            );
            let b_v = _mm256_add_epi32(
                _mm256_mullo_epi32(a_mid, c6),
                _mm256_mullo_epi32(a_side, c5),
            );

            let prod = _mm256_mullo_epi32(a_v, src_v);
            let res = _mm256_srai_epi32::<9>(_mm256_add_epi32(_mm256_sub_epi32(b_v, prod), rnd0));
            mem::store_i32x8(mem::chunk_mut::<i32, 8>(tmp, off), res);
        }
        i += 16;
    }

    if h <= 1 {
        return;
    }

    let rnd1 = _mm256_set1_epi32(1 << 7);
    let mut src1_row = [0u8; HOR_STRIDE];
    src1_row[..w].copy_from_slice(&dst[r1_off..r1_off + w]);

    let mut i = 0usize;
    while i < w {
        let s_lo = _mm256_cvtepu8_epi32(mem::load_u8x16(mem::chunk::<u8, 16>(&src1_row, i)));
        let s_hi = _mm256_cvtepu8_epi32(mem::load_u8x16(mem::chunk::<u8, 16>(&src1_row, i + 8)));

        for (off, src_v) in [(i, s_lo), (i + 8, s_hi)] {
            let j = off + 1;
            let b_mid = mem::load_i32x8(mem::chunk::<i32, 8>(b1, j));
            let b_side = _mm256_add_epi32(
                mem::load_i32x8(mem::chunk::<i32, 8>(b1, j - 1)),
                mem::load_i32x8(mem::chunk::<i32, 8>(b1, j + 1)),
            );
            let a_v = _mm256_add_epi32(
                _mm256_mullo_epi32(b_mid, c6),
                _mm256_mullo_epi32(b_side, c5),
            );

            let a_mid = mem::load_i32x8(mem::chunk::<i32, 8>(a1, j));
            let a_side = _mm256_add_epi32(
                mem::load_i32x8(mem::chunk::<i32, 8>(a1, j - 1)),
                mem::load_i32x8(mem::chunk::<i32, 8>(a1, j + 1)),
            );
            let b_v = _mm256_add_epi32(
                _mm256_mullo_epi32(a_mid, c6),
                _mm256_mullo_epi32(a_side, c5),
            );

            let prod = _mm256_mullo_epi32(a_v, src_v);
            let res = _mm256_srai_epi32::<8>(_mm256_add_epi32(_mm256_sub_epi32(b_v, prod), rnd1));
            mem::store_i32x8(mem::chunk_mut::<i32, 8>(tmp, SGR_OUT_STRIDE + off), res);
        }
        i += 16;
    }
}

#[target_feature(enable = "avx2")]
#[inline]
fn pack_i32x16_to_u8x16(d16: __m256i, v_lo: __m256i, v_hi: __m256i) -> __m128i {
    let v16 = _mm256_permute4x64_epi64::<0xD8>(_mm256_packs_epi32(v_lo, v_hi));
    let sum16 = _mm256_add_epi16(d16, v16);
    _mm_packus_epi16(
        _mm256_castsi256_si128(sum16),
        _mm256_extracti128_si256::<1>(sum16),
    )
}

#[target_feature(enable = "avx2")]
#[inline]
fn weighted_row1_avx2(dst: &mut [u8], off: usize, t1: &[i32], w: usize, w1: i32) {
    let w1_v = _mm256_set1_epi32(w1);
    let rnd = _mm256_set1_epi32(1 << 10);
    let mut io_row = [0u8; HOR_STRIDE];
    io_row[..w].copy_from_slice(&dst[off..off + w]);

    let mut i = 0usize;
    while i < w {
        let d16 = _mm256_cvtepu8_epi16(mem::load_u8x16(mem::chunk::<u8, 16>(&io_row, i)));
        let v_lo = _mm256_srai_epi32::<11>(_mm256_add_epi32(
            _mm256_mullo_epi32(mem::load_i32x8(mem::chunk::<i32, 8>(t1, i)), w1_v),
            rnd,
        ));
        let v_hi = _mm256_srai_epi32::<11>(_mm256_add_epi32(
            _mm256_mullo_epi32(mem::load_i32x8(mem::chunk::<i32, 8>(t1, i + 8)), w1_v),
            rnd,
        ));
        let out = pack_i32x16_to_u8x16(d16, v_lo, v_hi);
        mem::store_u8x16(mem::chunk_mut::<u8, 16>(&mut io_row, i), out);
        i += 16;
    }

    dst[off..off + w].copy_from_slice(&io_row[..w]);
}

#[target_feature(enable = "avx2")]
#[inline]
fn weighted2_avx2(
    dst: &mut [u8],
    off: usize,
    stride: usize,
    t1: &[i32; 2 * SGR_OUT_STRIDE],
    t2: &[i32; 2 * SGR_OUT_STRIDE],
    w: usize,
    h: usize,
    w0: i32,
    w1: i32,
) {
    let w0_v = _mm256_set1_epi32(w0);
    let w1_v = _mm256_set1_epi32(w1);
    let rnd = _mm256_set1_epi32(1 << 10);

    for j in 0..h {
        let row = off + j * stride;
        let t = j * SGR_OUT_STRIDE;
        let mut io_row = [0u8; HOR_STRIDE];
        io_row[..w].copy_from_slice(&dst[row..row + w]);

        let mut i = 0usize;
        while i < w {
            let d16 = _mm256_cvtepu8_epi16(mem::load_u8x16(mem::chunk::<u8, 16>(&io_row, i)));
            let v_lo = _mm256_srai_epi32::<11>(_mm256_add_epi32(
                _mm256_add_epi32(
                    _mm256_mullo_epi32(mem::load_i32x8(mem::chunk::<i32, 8>(t1, t + i)), w0_v),
                    _mm256_mullo_epi32(mem::load_i32x8(mem::chunk::<i32, 8>(t2, t + i)), w1_v),
                ),
                rnd,
            ));
            let v_hi = _mm256_srai_epi32::<11>(_mm256_add_epi32(
                _mm256_add_epi32(
                    _mm256_mullo_epi32(mem::load_i32x8(mem::chunk::<i32, 8>(t1, t + i + 8)), w0_v),
                    _mm256_mullo_epi32(mem::load_i32x8(mem::chunk::<i32, 8>(t2, t + i + 8)), w1_v),
                ),
                rnd,
            ));
            let out = pack_i32x16_to_u8x16(d16, v_lo, v_hi);
            mem::store_u8x16(mem::chunk_mut::<u8, 16>(&mut io_row, i), out);
            i += 16;
        }

        dst[row..row + w].copy_from_slice(&io_row[..w]);
    }
}

#[target_feature(enable = "avx2")]
#[inline]
fn finish1_avx2(
    dst: &mut [u8],
    c: &LrCtx<'_>,
    dst_row: &mut usize,
    ab: &SgrRows<3>,
    ap: &mut [usize; 3],
    tmp: &mut [i32; 2 * SGR_OUT_STRIDE],
    w1: i32,
) {
    let r = *dst_row;
    finish_filter_row1_avx2::<3>(tmp, dst, r * c.stride, ab, *ap, c.w);
    weighted_row1_avx2(dst, r * c.stride, &tmp[..], c.w, w1);
    *dst_row += 1;
    ap.rotate_left(1);
}

#[target_feature(enable = "avx2")]
#[inline]
fn finish2_avx2(
    dst: &mut [u8],
    c: &LrCtx<'_>,
    dst_row: &mut usize,
    ab: &SgrRows<2>,
    ap: &mut [usize; 2],
    tmp: &mut [i32; 2 * SGR_OUT_STRIDE],
    h: usize,
    w0: i32,
) {
    let r = *dst_row;
    let r1 = if h > 1 { r + 1 } else { r };
    finish_filter2_avx2(tmp, dst, r * c.stride, r1 * c.stride, ab, *ap, c.w, h);
    weighted_row1_avx2(dst, r * c.stride, &tmp[..], c.w, w0);
    *dst_row += 1;
    if h > 1 {
        weighted_row1_avx2(dst, (r + 1) * c.stride, &tmp[SGR_OUT_STRIDE..], c.w, w0);
        *dst_row += 1;
    }
    ap.rotate_left(1);
}

#[target_feature(enable = "avx2")]
#[inline]
fn finish_mix_avx2(
    dst: &mut [u8],
    c: &LrCtx<'_>,
    dst_row: &mut usize,
    ab5: &SgrRows<2>,
    ap5: &mut [usize; 2],
    ab3: &SgrRows<4>,
    ap3: &mut [usize; 4],
    tmp5: &mut [i32; 2 * SGR_OUT_STRIDE],
    tmp3: &mut [i32; 2 * SGR_OUT_STRIDE],
    h: usize,
    w0: i32,
    w1: i32,
) {
    let r = *dst_row;
    let r1 = if h > 1 { r + 1 } else { r };
    finish_filter2_avx2(tmp5, dst, r * c.stride, r1 * c.stride, ab5, *ap5, c.w, h);
    finish_filter_row1_avx2::<4>(
        &mut tmp3[..],
        dst,
        r * c.stride,
        ab3,
        [ap3[0], ap3[1], ap3[2]],
        c.w,
    );
    if h > 1 {
        finish_filter_row1_avx2::<4>(
            &mut tmp3[SGR_OUT_STRIDE..],
            dst,
            (r + 1) * c.stride,
            ab3,
            [ap3[1], ap3[2], ap3[3]],
            c.w,
        );
    }
    weighted2_avx2(dst, r * c.stride, c.stride, tmp5, tmp3, c.w, h, w0, w1);
    *dst_row += h;
    ap5.rotate_left(1);
    ap3.rotate_left(1);
}

#[target_feature(enable = "avx2")]
fn sgr_3x3_avx2_giris(dst: &mut [u8], c: &LrCtx<'_>, h: usize, s1: u32, w1: i32) {
    enum Kuyruk {
        Bitti,
        Vert2,
        Vert1,
    }
    let w = c.w;
    let mut sums = SgrRows::<3>::new();
    let mut ab = SgrRows::<3>::new();
    let mut sp: [usize; 3];
    let mut ap = [0usize, 1, 2];
    let mut tmp = [0i32; 2 * SGR_OUT_STRIDE];
    let mut pad = [0u8; PAD_ROW_LEN];
    let mut h = h;
    let mut sr = 0usize;
    let mut dr = 0usize;

    macro_rules! row_h {
        ($row:expr, $r:expr) => {{
            pad_row_8bpc::<2>(&mut pad, c, dst, $row);
            box3_row_h_avx2(&mut sums.sq[$r], &mut sums.s[$r], &pad, w);
        }};
    }

    let kuyruk = 'akis: {
        if c.edges.contains(LrEdgeFlags::HAVE_TOP) {
            sp = [0, 1, 2];
            row_h!(RowRef::Lpf(0), 0);
            row_h!(RowRef::Lpf(1), 1);
            row_h!(RowRef::Main(sr), sp[2]);
            box3_vert_avx2::<3>(&sums, &mut sp, &mut ab, ap[2], w, s1);
            sr += 1;
            ap.rotate_left(1);
            h -= 1;
            if h == 0 {
                break 'akis Kuyruk::Vert1;
            }
            row_h!(RowRef::Main(sr), sp[2]);
            box3_vert_avx2::<3>(&sums, &mut sp, &mut ab, ap[2], w, s1);
            sr += 1;
            ap.rotate_left(1);
            h -= 1;
            if h == 0 {
                break 'akis Kuyruk::Vert2;
            }
        } else {
            sp = [0, 0, 0];
            row_h!(RowRef::Main(sr), 0);
            sr += 1;
            box3_vert_avx2::<3>(&sums, &mut sp, &mut ab, ap[2], w, s1);
            ap.rotate_left(1);
            h -= 1;
            if h == 0 {
                break 'akis Kuyruk::Vert1;
            }
            sp[2] = 1;
            row_h!(RowRef::Main(sr), sp[2]);
            box3_vert_avx2::<3>(&sums, &mut sp, &mut ab, ap[2], w, s1);
            sr += 1;
            ap.rotate_left(1);
            h -= 1;
            if h == 0 {
                break 'akis Kuyruk::Vert2;
            }
            sp[2] = 2;
        }

        loop {
            row_h!(RowRef::Main(sr), sp[2]);
            box3_vert_avx2::<3>(&sums, &mut sp, &mut ab, ap[2], w, s1);
            sr += 1;
            finish1_avx2(dst, c, &mut dr, &ab, &mut ap, &mut tmp, w1);
            h -= 1;
            if h == 0 {
                break;
            }
        }

        if !c.edges.contains(LrEdgeFlags::HAVE_BOTTOM) {
            break 'akis Kuyruk::Vert2;
        }
        row_h!(RowRef::Lpf(6), sp[2]);
        box3_vert_avx2::<3>(&sums, &mut sp, &mut ab, ap[2], w, s1);
        finish1_avx2(dst, c, &mut dr, &ab, &mut ap, &mut tmp, w1);
        row_h!(RowRef::Lpf(7), sp[2]);
        box3_vert_avx2::<3>(&sums, &mut sp, &mut ab, ap[2], w, s1);
        finish1_avx2(dst, c, &mut dr, &ab, &mut ap, &mut tmp, w1);
        Kuyruk::Bitti
    };

    match kuyruk {
        Kuyruk::Bitti => return,
        Kuyruk::Vert2 => {
            sp[2] = sp[1];
            box3_vert_avx2::<3>(&sums, &mut sp, &mut ab, ap[2], w, s1);
            finish1_avx2(dst, c, &mut dr, &ab, &mut ap, &mut tmp, w1);
        }
        Kuyruk::Vert1 => {
            sp[2] = sp[1];
            box3_vert_avx2::<3>(&sums, &mut sp, &mut ab, ap[2], w, s1);
            ap.rotate_left(1);
        }
    }
    sp[2] = sp[1];
    box3_vert_avx2::<3>(&sums, &mut sp, &mut ab, ap[2], w, s1);
    finish1_avx2(dst, c, &mut dr, &ab, &mut ap, &mut tmp, w1);
}

#[target_feature(enable = "avx2")]
fn sgr_5x5_avx2_giris(dst: &mut [u8], c: &LrCtx<'_>, h: usize, s0: u32, w0: i32) {
    enum Kuyruk {
        Output2,
        Vert2,
        Odd,
        Vert1,
    }
    let w = c.w;
    let mut sums = SgrRows::<5>::new();
    let mut ab = SgrRows::<2>::new();
    let mut sp: [usize; 5];
    let mut ap = [0usize, 1];
    let mut tmp = [0i32; 2 * SGR_OUT_STRIDE];
    let mut pad = [0u8; PAD_ROW_LEN];
    let mut h = h;
    let mut sr = 0usize;
    let mut dr = 0usize;

    macro_rules! row_h {
        ($row:expr, $r:expr) => {{
            pad_row_8bpc::<3>(&mut pad, c, dst, $row);
            box5_row_h_avx2(&mut sums.sq[$r], &mut sums.s[$r], &pad, w);
        }};
    }

    let kuyruk = 'akis: {
        if c.edges.contains(LrEdgeFlags::HAVE_TOP) {
            sp = [0, 0, 1, 2, 3];
            row_h!(RowRef::Lpf(0), 0);
            row_h!(RowRef::Lpf(1), 1);
            row_h!(RowRef::Main(sr), 2);
            sr += 1;
            h -= 1;
            if h == 0 {
                break 'akis Kuyruk::Vert1;
            }
            row_h!(RowRef::Main(sr), 3);
            sr += 1;
            box5_vert_avx2(&sums, &mut sp, &mut ab, ap[1], w, s0);
            ap.rotate_left(1);
            h -= 1;
            if h == 0 {
                break 'akis Kuyruk::Vert2;
            }
            sp[3] = 4;
        } else {
            sp = [0; 5];
            row_h!(RowRef::Main(sr), 0);
            sr += 1;
            h -= 1;
            if h == 0 {
                break 'akis Kuyruk::Vert1;
            }
            sp[4] = 1;
            row_h!(RowRef::Main(sr), 1);
            sr += 1;
            box5_vert_avx2(&sums, &mut sp, &mut ab, ap[1], w, s0);
            ap.rotate_left(1);
            h -= 1;
            if h == 0 {
                break 'akis Kuyruk::Vert2;
            }
            sp[3] = 2;
            sp[4] = 3;
            row_h!(RowRef::Main(sr), 2);
            sr += 1;
            h -= 1;
            if h == 0 {
                break 'akis Kuyruk::Odd;
            }
            row_h!(RowRef::Main(sr), 3);
            sr += 1;
            box5_vert_avx2(&sums, &mut sp, &mut ab, ap[1], w, s0);
            finish2_avx2(dst, c, &mut dr, &ab, &mut ap, &mut tmp, 2, w0);
            h -= 1;
            if h == 0 {
                break 'akis Kuyruk::Vert2;
            }
            sp[3] = 4;
        }

        loop {
            row_h!(RowRef::Main(sr), sp[3]);
            sr += 1;
            h -= 1;
            if h == 0 {
                break 'akis Kuyruk::Odd;
            }
            row_h!(RowRef::Main(sr), sp[4]);
            sr += 1;
            box5_vert_avx2(&sums, &mut sp, &mut ab, ap[1], w, s0);
            finish2_avx2(dst, c, &mut dr, &ab, &mut ap, &mut tmp, 2, w0);
            h -= 1;
            if h == 0 {
                break;
            }
        }

        if !c.edges.contains(LrEdgeFlags::HAVE_BOTTOM) {
            break 'akis Kuyruk::Vert2;
        }
        row_h!(RowRef::Lpf(6), sp[3]);
        row_h!(RowRef::Lpf(7), sp[4]);
        Kuyruk::Output2
    };

    let output_1 = match kuyruk {
        Kuyruk::Output2 => false,
        Kuyruk::Vert2 => {
            sp[3] = sp[2];
            sp[4] = sp[2];
            false
        }
        Kuyruk::Odd => {
            sp[4] = sp[3];
            box5_vert_avx2(&sums, &mut sp, &mut ab, ap[1], w, s0);
            finish2_avx2(dst, c, &mut dr, &ab, &mut ap, &mut tmp, 2, w0);
            true
        }
        Kuyruk::Vert1 => {
            sp[4] = sp[3];
            box5_vert_avx2(&sums, &mut sp, &mut ab, ap[1], w, s0);
            ap.rotate_left(1);
            true
        }
    };
    if output_1 {
        sp[3] = sp[2];
        sp[4] = sp[2];
        box5_vert_avx2(&sums, &mut sp, &mut ab, ap[1], w, s0);
        finish2_avx2(dst, c, &mut dr, &ab, &mut ap, &mut tmp, 1, w0);
    } else {
        box5_vert_avx2(&sums, &mut sp, &mut ab, ap[1], w, s0);
        finish2_avx2(dst, c, &mut dr, &ab, &mut ap, &mut tmp, 2, w0);
    }
}

#[target_feature(enable = "avx2")]
fn sgr_mix_avx2_giris(dst: &mut [u8], c: &LrCtx<'_>, h: usize, s0: u32, s1: u32, w0: i32, w1: i32) {
    enum Kuyruk {
        Output2,
        Vert2,
        Odd,
        Vert1,
    }
    let w = c.w;
    let mut sums5 = SgrRows::<5>::new();
    let mut sums3 = SgrRows::<3>::new();
    let mut ab5 = SgrRows::<2>::new();
    let mut ab3 = SgrRows::<4>::new();
    let mut sp5: [usize; 5];
    let mut sp3: [usize; 3];
    let mut ap5 = [0usize, 1];
    let mut ap3 = [0usize, 1, 2, 3];
    let mut tmp5 = [0i32; 2 * SGR_OUT_STRIDE];
    let mut tmp3 = [0i32; 2 * SGR_OUT_STRIDE];
    let mut pad = [0u8; PAD_ROW_LEN];
    let mut h = h;
    let mut sr = 0usize;
    let mut dr = 0usize;

    macro_rules! row_h35 {
        ($row:expr, $r3:expr, $r5:expr) => {{
            pad_row_8bpc::<3>(&mut pad, c, dst, $row);
            box3_row_h_avx2(&mut sums3.sq[$r3], &mut sums3.s[$r3], &pad, w);
            box5_row_h_avx2(&mut sums5.sq[$r5], &mut sums5.s[$r5], &pad, w);
        }};
    }

    let kuyruk = 'akis: {
        if c.edges.contains(LrEdgeFlags::HAVE_TOP) {
            sp5 = [0, 0, 1, 2, 3];
            sp3 = [0, 1, 2];
            row_h35!(RowRef::Lpf(0), 0, 0);
            row_h35!(RowRef::Lpf(1), 1, 1);
            row_h35!(RowRef::Main(sr), 2, 2);
            sr += 1;
            box3_vert_avx2::<4>(&sums3, &mut sp3, &mut ab3, ap3[3], w, s1);
            ap3.rotate_left(1);
            h -= 1;
            if h == 0 {
                break 'akis Kuyruk::Vert1;
            }
            row_h35!(RowRef::Main(sr), sp3[2], 3);
            sr += 1;
            box5_vert_avx2(&sums5, &mut sp5, &mut ab5, ap5[1], w, s0);
            ap5.rotate_left(1);
            box3_vert_avx2::<4>(&sums3, &mut sp3, &mut ab3, ap3[3], w, s1);
            ap3.rotate_left(1);
            h -= 1;
            if h == 0 {
                break 'akis Kuyruk::Vert2;
            }
            sp5[3] = 4;
        } else {
            sp5 = [0; 5];
            sp3 = [0; 3];
            row_h35!(RowRef::Main(sr), 0, 0);
            sr += 1;
            box3_vert_avx2::<4>(&sums3, &mut sp3, &mut ab3, ap3[3], w, s1);
            ap3.rotate_left(1);
            h -= 1;
            if h == 0 {
                break 'akis Kuyruk::Vert1;
            }
            sp5[4] = 1;
            sp3[2] = 1;
            row_h35!(RowRef::Main(sr), 1, 1);
            sr += 1;
            box5_vert_avx2(&sums5, &mut sp5, &mut ab5, ap5[1], w, s0);
            ap5.rotate_left(1);
            box3_vert_avx2::<4>(&sums3, &mut sp3, &mut ab3, ap3[3], w, s1);
            ap3.rotate_left(1);
            h -= 1;
            if h == 0 {
                break 'akis Kuyruk::Vert2;
            }
            sp5[3] = 2;
            sp5[4] = 3;
            sp3[2] = 2;
            row_h35!(RowRef::Main(sr), 2, 2);
            sr += 1;
            box3_vert_avx2::<4>(&sums3, &mut sp3, &mut ab3, ap3[3], w, s1);
            ap3.rotate_left(1);
            h -= 1;
            if h == 0 {
                break 'akis Kuyruk::Odd;
            }
            row_h35!(RowRef::Main(sr), sp3[2], 3);
            sr += 1;
            box5_vert_avx2(&sums5, &mut sp5, &mut ab5, ap5[1], w, s0);
            box3_vert_avx2::<4>(&sums3, &mut sp3, &mut ab3, ap3[3], w, s1);
            finish_mix_avx2(
                dst, c, &mut dr, &ab5, &mut ap5, &ab3, &mut ap3, &mut tmp5, &mut tmp3, 2, w0, w1,
            );
            h -= 1;
            if h == 0 {
                break 'akis Kuyruk::Vert2;
            }
            sp5[3] = 4;
        }

        loop {
            row_h35!(RowRef::Main(sr), sp3[2], sp5[3]);
            sr += 1;
            box3_vert_avx2::<4>(&sums3, &mut sp3, &mut ab3, ap3[3], w, s1);
            ap3.rotate_left(1);
            h -= 1;
            if h == 0 {
                break 'akis Kuyruk::Odd;
            }
            row_h35!(RowRef::Main(sr), sp3[2], sp5[4]);
            sr += 1;
            box5_vert_avx2(&sums5, &mut sp5, &mut ab5, ap5[1], w, s0);
            box3_vert_avx2::<4>(&sums3, &mut sp3, &mut ab3, ap3[3], w, s1);
            finish_mix_avx2(
                dst, c, &mut dr, &ab5, &mut ap5, &ab3, &mut ap3, &mut tmp5, &mut tmp3, 2, w0, w1,
            );
            h -= 1;
            if h == 0 {
                break;
            }
        }

        if !c.edges.contains(LrEdgeFlags::HAVE_BOTTOM) {
            break 'akis Kuyruk::Vert2;
        }
        row_h35!(RowRef::Lpf(6), sp3[2], sp5[3]);
        box3_vert_avx2::<4>(&sums3, &mut sp3, &mut ab3, ap3[3], w, s1);
        ap3.rotate_left(1);
        row_h35!(RowRef::Lpf(7), sp3[2], sp5[4]);
        Kuyruk::Output2
    };

    let output_1 = match kuyruk {
        Kuyruk::Output2 => false,
        Kuyruk::Vert2 => {
            sp5[3] = sp5[2];
            sp5[4] = sp5[2];
            sp3[2] = sp3[1];
            box3_vert_avx2::<4>(&sums3, &mut sp3, &mut ab3, ap3[3], w, s1);
            ap3.rotate_left(1);
            sp3[2] = sp3[1];
            false
        }
        Kuyruk::Odd => {
            sp5[4] = sp5[3];
            sp3[2] = sp3[1];
            box5_vert_avx2(&sums5, &mut sp5, &mut ab5, ap5[1], w, s0);
            box3_vert_avx2::<4>(&sums3, &mut sp3, &mut ab3, ap3[3], w, s1);
            finish_mix_avx2(
                dst, c, &mut dr, &ab5, &mut ap5, &ab3, &mut ap3, &mut tmp5, &mut tmp3, 2, w0, w1,
            );
            true
        }
        Kuyruk::Vert1 => {
            sp5[4] = sp5[3];
            sp3[2] = sp3[1];
            box5_vert_avx2(&sums5, &mut sp5, &mut ab5, ap5[1], w, s0);
            ap5.rotate_left(1);
            box3_vert_avx2::<4>(&sums3, &mut sp3, &mut ab3, ap3[3], w, s1);
            ap3.rotate_left(1);
            true
        }
    };
    if output_1 {
        sp5[3] = sp5[2];
        sp5[4] = sp5[2];
        sp3[2] = sp3[1];
        box5_vert_avx2(&sums5, &mut sp5, &mut ab5, ap5[1], w, s0);
        box3_vert_avx2::<4>(&sums3, &mut sp3, &mut ab3, ap3[3], w, s1);
        ap3.rotate_left(1);
        finish_mix_avx2(
            dst, c, &mut dr, &ab5, &mut ap5, &ab3, &mut ap3, &mut tmp5, &mut tmp3, 1, w0, w1,
        );
    } else {
        box5_vert_avx2(&sums5, &mut sp5, &mut ab5, ap5[1], w, s0);
        box3_vert_avx2::<4>(&sums3, &mut sp3, &mut ab3, ap3[3], w, s1);
        finish_mix_avx2(
            dst, c, &mut dr, &ab5, &mut ap5, &ab3, &mut ap3, &mut tmp5, &mut tmp3, 2, w0, w1,
        );
    }
}
