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
    __m256i, _mm_cvtsi32_si128, _mm_set1_epi8, _mm_slli_si128, _mm256_add_epi16, _mm256_add_epi32,
    _mm256_adds_epi16, _mm256_alignr_epi8, _mm256_blendv_epi8, _mm256_castsi128_si256,
    _mm256_castsi256_si128, _mm256_cmpgt_epi8, _mm256_inserti128_si256, _mm256_madd_epi16,
    _mm256_maddubs_epi16, _mm256_mullo_epi16, _mm256_packus_epi16, _mm256_set1_epi8,
    _mm256_set1_epi16, _mm256_set1_epi32, _mm256_setzero_si256, _mm256_shuffle_epi8,
    _mm256_slli_epi16, _mm256_srai_epi16, _mm256_srli_epi16, _mm256_unpackhi_epi16,
    _mm256_unpacklo_epi16,
};

use crate::cpu::Avx2Token;
use crate::dsp::lr::{
    LrBitDepth, LrEdgeFlags, LrFilterFn, LrParams, sgr_skaler_devret, sgr_sozlesmesi,
    wiener_skaler_devret, wiener_sozlesmesi,
};
use crate::dsp::x86::lr_avx2_sgr;
use crate::dsp::x86::lr_avx512_wiener::{HSatir, Yuvalar};
use crate::dsp::x86::lr_sse2::{LrCtx, RowRef};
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
    // sınır denetimli dilimlerden (`yukle32`) yükler, `w + 3` ötesindeki baytlar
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
    // `left` ve `lpf` dilimlerinin sınırlarını O(1) doğruladı; çekirdekler (`lr_avx2_sgr`,
    // `#![forbid(unsafe_code)]`) kaynak satırları sınır denetimli dilimlerden okur ve çıktıyı
    // yalnız `[0, w)` aralığına yazar. (3) hizalama/takma ad: tüm vektör yükleme ve
    // saklamaları `mem` içindeki hizasız sabit boyutlu dizi yardımcılarıyla yapılır.
    unsafe {
        match SGR_IDX {
            0 => lr_avx2_sgr::sgr_5x5_avx2_giris(dst, &c, h, s0, w0),
            1 => lr_avx2_sgr::sgr_3x3_avx2_giris(dst, &c, h, s1, w1),
            _ => lr_avx2_sgr::sgr_mix_avx2_giris(dst, &c, h, s0, s1, w0, w1),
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
// Ara satırlar 8 yuvalı, 64 bayta hizalı halkada; yeni satır yuvasına doğrudan yazılır (kopya yok).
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

/// Çağrı başına bir kez kurulan sabitler.
struct WienerSabit {
    sec: [__m256i; 4],
    /// Yatay katsayılar `i8` (`f0 ∈ [−5, 10]`, `f1 ∈ [−23, 8]`, `f2 ∈ [−17, 46]`); merkez
    /// (128'siz) `f3 = −2(f0 + f1 + f2)` `i16`.
    k0: __m256i,
    k12: __m256i,
    k3: __m256i,
    /// Dikey katsayı çiftleri, 32 ile ölçekli: sonuç her dword'ün üst sözcüğündedir.
    ka: __m256i,
    kb: __m256i,
}

#[target_feature(enable = "avx2")]
#[inline]
fn wiener_sabit<const FIVE_TAP: bool>(filter: &[[i16; 8]; 2]) -> WienerSabit {
    let [fh, fv] = filter;
    let cift = |a: i16, b: i16| {
        let (a, b) = (a.wrapping_mul(32), b.wrapping_mul(32));
        _mm256_set1_epi32(i32::from(a as u16) | (i32::from(b) << 16))
    };
    let (ka, kb) = if FIVE_TAP {
        (cift(fv[1], fv[2]), cift(fv[3], 0))
    } else {
        (cift(fv[0], fv[1]), cift(fv[2], fv[3]))
    };
    WienerSabit {
        sec: core::array::from_fn(|i| mem::load_u8x32(&WIENER_SEC[i])),
        k0: _mm256_set1_epi8(fh[0] as i8),
        k12: _mm256_set1_epi16(i16::from_le_bytes([fh[1] as i8 as u8, fh[2] as i8 as u8])),
        k3: _mm256_set1_epi16(fh[3]),
        ka,
        kb,
    }
}

#[target_feature(enable = "avx2")]
#[inline]
fn wiener_h8_avx2<const FIVE_TAP: bool>(
    out: &mut HSatir,
    c: &LrCtx<'_>,
    dst: &[u8],
    row: RowRef,
    s: &WienerSabit,
) {
    // Dolgu tamponu yok: satır kaynaktan doğrudan yüklenir, kenarlar yazmaçta kurulur
    // (bayt saklamalarının ardından gelen geniş yüklemelerdeki saklama→yükleme iletimi
    // bozulması ve satır kopyası kalkar). `P[k]` = satırın `k`. pikseli; `a = P[x−3..x+29]`,
    // `b = P[x+5..x+37]`.
    let w = c.w;
    let have_left = c.edges.contains(LrEdgeFlags::HAVE_LEFT);
    let have_right = c.edges.contains(LrEdgeFlags::HAVE_RIGHT);
    let (src, taban) = match row {
        RowRef::Main(r) => (dst, r * c.stride),
        RowRef::Lpf(k) => (c.lpf, k * c.lpf_stride + c.lpf_x),
    };
    let p = &src[taban..];
    // `P[−3..0]` 13..16. baytlarda.
    let sol = if have_left {
        let d = match row {
            RowRef::Main(r) => i32::from_le_bytes(*mem::chunk::<u8, 4>(c.left, 4 * r)),
            RowRef::Lpf(_) => {
                i32::from_le_bytes([0, src[taban - 3], src[taban - 2], src[taban - 1]])
            }
        };
        _mm_slli_si128::<12>(_mm_cvtsi32_si128(d))
    } else {
        _mm_set1_epi8(p[0] as i8)
    };
    // `!have_right`: `P[k ≥ w]` = `P[w − 1]`; `ilk` vektörün 0. baytının `P` dizini.
    let sag = |v: __m256i, ilk: isize| {
        let lim = (w as isize - 1 - ilk).clamp(-1, 127) as i8;
        let icerde = _mm256_cmpgt_epi8(mem::load_u8x32(&SIRA32), _mm256_set1_epi8(lim));
        _mm256_blendv_epi8(v, _mm256_set1_epi8(p[w - 1] as i8), icerde)
    };
    let ofs = _mm256_set1_epi16(-16380);
    let ek = _mm256_set1_epi16(2056);
    let blok = |r: __m256i| {
        let mut t = _mm256_add_epi16(
            _mm256_maddubs_epi16(_mm256_shuffle_epi8(r, s.sec[1]), s.k12),
            _mm256_maddubs_epi16(_mm256_shuffle_epi8(r, s.sec[2]), s.k12),
        );
        if !FIVE_TAP {
            t = _mm256_add_epi16(
                t,
                _mm256_maddubs_epi16(_mm256_shuffle_epi8(r, s.sec[0]), s.k0),
            );
        }
        let m = _mm256_shuffle_epi8(r, s.sec[3]);
        t = _mm256_add_epi16(t, _mm256_mullo_epi16(m, s.k3));
        let t = _mm256_adds_epi16(t, _mm256_add_epi16(_mm256_slli_epi16::<7>(m), ofs));
        _mm256_add_epi16(_mm256_srai_epi16::<3>(t), ek)
    };
    for (k, o) in out.0.iter_mut().take(w.div_ceil(32)).enumerate() {
        let x = 32 * k;
        let mut a = if k == 0 {
            // `[sol | P[0..16]]` ile `P[0..32]` şerit şerit birleşir.
            let v = yukle32(p, 0);
            let t = _mm256_inserti128_si256::<1>(
                _mm256_castsi128_si256(sol),
                _mm256_castsi256_si128(v),
            );
            _mm256_alignr_epi8::<13>(v, t)
        } else {
            yukle32(p, x - 3)
        };
        let mut b = yukle32(p, x + 5);
        if !have_right && x + 37 > w {
            a = sag(a, x as isize - 3);
            b = sag(b, x as isize + 5);
        }
        mem::store_i16x16(mem::chunk_mut::<i16, 16>(o, 0), blok(a));
        mem::store_i16x16(mem::chunk_mut::<i16, 16>(o, 16), blok(b));
    }
}

#[target_feature(enable = "avx2")]
#[inline]
fn wiener_v8_avx2<const FIVE_TAP: bool>(cikti: &mut [u8], r: [&HSatir; 7], s: &WienerSabit) {
    let z = _mm256_setzero_si256();
    let blok = |k: usize, o: usize| {
        let y = |j: usize| mem::load_i16x16(mem::chunk::<i16, 16>(&r[j].0[k], o));
        let v1 = _mm256_add_epi16(y(1), y(5));
        let v2 = _mm256_add_epi16(y(2), y(4));
        let v3 = y(3);
        let (a, b, cc, d) = if FIVE_TAP {
            (v1, v2, v3, z)
        } else {
            (_mm256_add_epi16(y(0), y(6)), v1, v2, v3)
        };
        let lo = _mm256_add_epi32(
            _mm256_madd_epi16(_mm256_unpacklo_epi16(a, b), s.ka),
            _mm256_madd_epi16(_mm256_unpacklo_epi16(cc, d), s.kb),
        );
        let hi = _mm256_add_epi32(
            _mm256_madd_epi16(_mm256_unpackhi_epi16(a, b), s.ka),
            _mm256_madd_epi16(_mm256_unpackhi_epi16(cc, d), s.kb),
        );
        // `packuswb` üst sözcüğü `[0, 255]`'e doyurur (alt sözcük çöp); tek baytlar sonuçtur.
        _mm256_srli_epi16::<8>(_mm256_packus_epi16(lo, hi))
    };
    for (k, d) in cikti.chunks_mut(32).take(13).enumerate() {
        let v = _mm256_packus_epi16(blok(k, 0), blok(k, 16));
        if let Ok(d) = <&mut [u8; 32]>::try_from(&mut *d) {
            mem::store_u8x32(d, v);
        } else {
            let mut t = [0u8; 32];
            mem::store_u8x32(&mut t, v);
            d.copy_from_slice(&t[..d.len()]);
        }
    }
}

/// Satır sırası `i`: 0 ve 1 üst destek (`Lpf(0)`, `Lpf(1)`), `2..h + 2` bloğun satırları, sonraki
/// ikisi alt destek (`Lpf(6)`, `Lpf(7)`). Üstte ve altta eksik satırların yerine en yakın satır
/// geçer. Yeni satır halkada `i mod 8` yuvasına yazılır: önceki altı satırın yuvalarından ayrıdır.
#[target_feature(enable = "avx2")]
fn wiener_avx2_giris<const FIVE_TAP: bool>(
    dst: &mut [u8],
    c: &LrCtx<'_>,
    h: usize,
    filter: &[[i16; 8]; 2],
) {
    let s = wiener_sabit::<FIVE_TAP>(filter);
    let ust = c.edges.contains(LrEdgeFlags::HAVE_TOP);
    // Kısa bloklarda alt destek kullanılmaz (dav1d `.v1` / `.v2` / `.v3` çıkışları).
    let alt = c.edges.contains(LrEdgeFlags::HAVE_BOTTOM) && h >= if ust { 4 } else { 6 };
    let mut hor = [HSatir([[0; 32]; 13]); 8];
    let ilk = if ust { 0 } else { 2 };
    let mut yuva = Yuvalar::dizi(&[ilk; 6]);
    for i in ilk..h + 5 {
        let satir = if i < 2 {
            Some(RowRef::Lpf(i))
        } else if i < h + 2 {
            Some(RowRef::Main(i - 2))
        } else if alt && i < h + 4 {
            Some(RowRef::Lpf(i + 4 - h))
        } else {
            None
        };
        let yeni = if let Some(r) = satir {
            wiener_h8_avx2::<FIVE_TAP>(&mut hor[i & 7], c, dst, r, &s);
            i & 7
        } else {
            yuva.al(5)
        };
        if i >= 5 {
            let taban = (i - 5) * c.stride;
            let r = [
                &hor[yuva.al(0)],
                &hor[yuva.al(1)],
                &hor[yuva.al(2)],
                &hor[yuva.al(3)],
                &hor[yuva.al(4)],
                &hor[yuva.al(5)],
                &hor[yeni],
            ];
            wiener_v8_avx2::<FIVE_TAP>(&mut dst[taban..taban + c.w], r, &s);
        }
        yuva.ekle(yeni);
    }
}
