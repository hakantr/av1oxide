//! 8 bpc loop restoration (Wiener / SGRPROJ) x86_64 SSSE3 çekirdekleri (`D02750`,
//! `D02756`, `D02731`, `D02737`, `D02743`; P46 Adım 3 / Paket A).
//!
//! ## Kaynak eşlemesi (`dav1d` @ `99f3354`, salt-okunur)
//!
//! | Kayıt | Yuva | Sembol | Kaynak |
//! |---|---|---|---|
//! | `D02750` | `wiener[0]` | `dav1d_wiener_filter7_8bpc_ssse3` | `src/x86/looprestoration_sse.asm:257-579`, `src/x86/looprestoration.h:54` |
//! | `D02756` | `wiener[1]` | `dav1d_wiener_filter5_8bpc_ssse3` | `src/x86/looprestoration_sse.asm:257-579`, `src/x86/looprestoration.h:55` |
//! | `D02731` | `sgr[0]` | `dav1d_sgr_filter_5x5_8bpc_ssse3` | `src/x86/looprestoration_sse.asm:581-1565`, `src/x86/looprestoration.h:56-67` |
//! | `D02737` | `sgr[1]` | `dav1d_sgr_filter_3x3_8bpc_ssse3` | `src/x86/looprestoration_sse.asm:581-1565`, `src/x86/looprestoration.h:56-67` |
//! | `D02743` | `sgr[2]` | `dav1d_sgr_filter_mix_8bpc_ssse3` | `src/x86/looprestoration_sse.asm:581-1565`, `src/x86/looprestoration.h:56-67` |
//!
//! ## Yalıtım ve güvenlik (P34 / GUV-02 / GUV-04)
//!
//! - Bu modülde tüm SIMD işlevleri yalnız `#[target_feature(enable = "ssse3")]`
//!   taşır; SSE4.1+, VEX ve EVEX yönergesi üretilmez (`0` SSE4.1+/VEX/EVEX).
//! - Kopyasız O(1) sözleşme: girişte [`wiener_sozlesmesi::<8>`] veya
//!   [`sgr_sozlesmesi::<8>`] ve `Ssse3Token::new(CpuFlags::detect())`
//!   denetlenir; sözleşme dışı girdide ilgili skaler devir yardımcısıyla
//!   skaler gövdeye devredilir.
//! - Sınır-güvenli (`SentinelBuffer` / `OverReadProbe`): Wiener'de kaynak satırları sınır
//!   denetimli dilimlerden okunur (dilim sonunu aşan yüklemeler sıfırla doldurulmuş yığın
//!   kopyasından); izin verilmeyen sağ pikseller yazmaçta son pikselle değiştirilir; çıktı
//!   yalnız `[0, w)` sütunlarına yazılır.
//! - SGR çekirdekleri [`super::lr_ssse3_sgr`] modülündedir (`#![forbid(unsafe_code)]`,
//!   AVX2/AVX-512 SGR tasarımının 8 piksellik karşılığı); bu modül yalnız sözleşme
//!   denetimini ve girişi taşır.

#![allow(unsafe_code)]
#![allow(clippy::needless_range_loop, clippy::too_many_arguments)]

use core::arch::x86_64::{
    __m128i, _mm_add_epi16, _mm_add_epi32, _mm_adds_epi16, _mm_alignr_epi8, _mm_and_si128,
    _mm_andnot_si128, _mm_cmpgt_epi8, _mm_cvtsi32_si128, _mm_madd_epi16, _mm_maddubs_epi16,
    _mm_mullo_epi16, _mm_or_si128, _mm_packs_epi32, _mm_packus_epi16, _mm_set1_epi8,
    _mm_set1_epi16, _mm_set1_epi32, _mm_setzero_si128, _mm_shuffle_epi8, _mm_slli_epi16,
    _mm_slli_si128, _mm_srai_epi16, _mm_srai_epi32, _mm_unpackhi_epi16, _mm_unpacklo_epi16,
};

use crate::cpu::Ssse3Token;
use crate::dsp::lr::{
    LrBitDepth, LrEdgeFlags, LrFilterFn, LrParams, sgr_skaler_devret, sgr_sozlesmesi,
    wiener_skaler_devret, wiener_sozlesmesi,
};
use crate::dsp::x86::lr_avx512_wiener::Yuvalar;
use crate::dsp::x86::lr_sse2::{HOR_STRIDE, LrCtx, RowRef};
use crate::dsp::x86::{lr_ssse3_sgr, mem};

/// 8 bpc `wiener[tap_idx]` SSSE3 kurucusu (`D02750`, `D02756`).
#[must_use]
pub const fn wiener_filter_fn(_token: Ssse3Token, tap_idx: usize) -> Option<LrFilterFn> {
    match tap_idx {
        0 => Some(wiener_filter7_8bpc_ssse3),
        1 => Some(wiener_filter5_8bpc_ssse3),
        _ => None,
    }
}

/// 8 bpc `sgr[sgr_idx]` SSSE3 kurucusu (`D02731`, `D02737`, `D02743`).
#[must_use]
pub const fn sgr_filter_fn(_token: Ssse3Token, sgr_idx: usize) -> Option<LrFilterFn> {
    match sgr_idx {
        0 => Some(sgr_filter_5x5_8bpc_ssse3),
        1 => Some(sgr_filter_3x3_8bpc_ssse3),
        2 => Some(sgr_filter_mix_8bpc_ssse3),
        _ => None,
    }
}

/// 8 bpc 7-dokunuşlu Wiener filtresi — SSSE3 (`D02750`, `wiener[0]`).
fn wiener_filter7_8bpc_ssse3(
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
    wiener_8bpc_ssse3::<false>(
        0, dst, stride, left, lpf, lpf_stride, lpf_x, w, h, params, edges, bd,
    );
}

/// 8 bpc 5-dokunuşlu Wiener filtresi — SSSE3 (`D02756`, `wiener[1]`).
fn wiener_filter5_8bpc_ssse3(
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
    wiener_8bpc_ssse3::<true>(
        1, dst, stride, left, lpf, lpf_stride, lpf_x, w, h, params, edges, bd,
    );
}

/// 8 bpc SGR 5×5 filtresi — SSSE3 (`D02731`, `sgr[0]`).
fn sgr_filter_5x5_8bpc_ssse3(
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
    sgr_8bpc_ssse3::<0>(
        dst, stride, left, lpf, lpf_stride, lpf_x, w, h, params, edges, bd,
    );
}

/// 8 bpc SGR 3×3 filtresi — SSSE3 (`D02737`, `sgr[1]`).
fn sgr_filter_3x3_8bpc_ssse3(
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
    sgr_8bpc_ssse3::<1>(
        dst, stride, left, lpf, lpf_stride, lpf_x, w, h, params, edges, bd,
    );
}

/// 8 bpc SGR karma (5×5 + 3×3) filtresi — SSSE3 (`D02743`, `sgr[2]`).
fn sgr_filter_mix_8bpc_ssse3(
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
    sgr_8bpc_ssse3::<2>(
        dst, stride, left, lpf, lpf_stride, lpf_x, w, h, params, edges, bd,
    );
}

#[inline(always)]
fn wiener_8bpc_ssse3<const FIVE_TAP: bool>(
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
    // SAFETY: (1) ISA: bu işlevin adresi yalnız `Ssse3Token` ile verilir (`wiener_filter_fn`);
    // belirteç SSSE3 tespiti + maske izninin kanıtıdır. (2) sınır: `wiener_sozlesmesi::<8>` `dst`,
    // `left` ve `lpf` dilimlerinin sınırlarını O(1) doğruladı; kaynak satırları sınır
    // denetimli dilimlerden okunur ve çıktı yalnız `[0, w)` aralığına yazılır. (3)
    // hizalama/takma ad: tüm vektör yükleme ve saklamaları `mem` içindeki hizasız sabit
    // boyutlu dizi yardımcılarıyla yapılır.
    unsafe {
        wiener_ssse3_giris::<FIVE_TAP>(dst, &c, h, filter);
    }
}

#[inline(always)]
fn sgr_8bpc_ssse3<const SGR_IDX: usize>(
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
    // SAFETY: (1) ISA: bu işlevin adresi yalnız `Ssse3Token` ile verilir (`sgr_filter_fn`);
    // belirteç SSSE3 tespiti + maske izninin kanıtıdır. (2) sınır: `sgr_sozlesmesi::<8>` `dst`,
    // `left` ve `lpf` dilimlerinin sınırlarını O(1) doğruladı; çekirdekler (`lr_ssse3_sgr`,
    // `#![forbid(unsafe_code)]`) kaynak satırları sınır denetimli dilimlerden okur ve çıktıyı
    // yalnız `[0, w)` aralığına yazar. (3) hizalama/takma ad: tüm vektör yükleme ve
    // saklamaları `mem` içindeki hizasız sabit boyutlu dizi yardımcılarıyla yapılır.
    unsafe {
        match SGR_IDX {
            0 => lr_ssse3_sgr::sgr_5x5_ssse3_giris(dst, &c, h, s0, w0),
            1 => lr_ssse3_sgr::sgr_3x3_ssse3_giris(dst, &c, h, s1, w1),
            _ => lr_ssse3_sgr::sgr_mix_ssse3_giris(dst, &c, h, s0, s1, w0, w1),
        }
    }
}

// ---------------------------------------------------------------------------
// Wiener SSSE3 (128 bit, 16 piksel / adım)
// ---------------------------------------------------------------------------

// dav1d `wiener_filter7_8bpc_ssse3` yöntemi; [`super::lr`]'deki AVX2 gövdesinin (W1) 128 bitlik
// karşılığı, aynı ara gösterim: yatay geçiş bayt alanında, `pshufb` ile simetrik dokunuş
// çiftleri ve `pmaddubsw`; merkez `pmullw` + `p << 7`; `paddsw` doyması C'nin `[0, 8191]`
// kırpmasıdır, ara değer `hor' = hor − 2040`. Dikey geçişte `Σ f1 = 128` olduğundan ofset ve
// yuvarlama sadeleşir: `v = clip((Σ f1[k] · hor'_k) >> 11, 0, 255)`; simetrik satırlar önce
// toplanır (`pmaddwd` sayısı yarıya iner). Dolgu tamponu yok (satır kaynaktan doğrudan
// yüklenir, kenarlar yazmaçta kurulur); ara satırlar 7 yuvalı halkada, yeni satır boş yuvaya
// doğrudan yazılır; çıktı tam 16'lık parçalarda doğrudan hedefe yazılır. Ara satır düzeni
// doğal sütun sırasıdır.

/// Şerit başına dokunuş seçme maskeleri (pencere `P[x − 3 ..]` tabanlı):
/// 0: `(p[−3], p[+3])`, 1: `(p[−2], p[−1])`, 2: `(p[+2], p[+1])`, 3: merkez `u16`.
const WIENER_SEC16: [[u8; 16]; 4] = {
    let mut t = [[0u8; 16]; 4];
    let mut j = 0;
    while j < 8 {
        let o = 2 * j;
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
    t
};

/// `0, 1, …, 15`.
const SIRA16: [u8; 16] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15];

/// `src[o..o + 16]`; dilim sonunu aşan kısım (yalnız düzlem sonundaki satırlarda) sıfırdır.
#[target_feature(enable = "ssse3")]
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

#[target_feature(enable = "ssse3")]
#[inline]
fn wiener_h_ssse3<const FIVE_TAP: bool>(
    out: &mut [i16; HOR_STRIDE],
    c: &LrCtx<'_>,
    dst: &[u8],
    row: RowRef,
    fh: &[i16; 8],
) {
    // `P[k]` = satırın `k`. pikseli; `a = P[x−3..x+13]` (çıktı `x..x+8`), `b = P[x+5..x+21]`
    // (çıktı `x+8..x+16`).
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
    let son = _mm_set1_epi8(src[base + w - 1] as i8);
    let sira = mem::load_u8x16(&SIRA16);
    // `!have_right`: `P[k ≥ w]` = `P[w − 1]`; `ilk` vektörün 0. baytının `P` dizini.
    let sag = |v: __m128i, ilk: isize| {
        let lim = (w as isize - 1 - ilk).clamp(-1, 127) as i8;
        if have_right || lim >= 15 {
            v
        } else {
            let m = _mm_cmpgt_epi8(sira, _mm_set1_epi8(lim));
            _mm_or_si128(_mm_and_si128(m, son), _mm_andnot_si128(m, v))
        }
    };
    let s0 = mem::load_u8x16(&WIENER_SEC16[0]);
    let s1 = mem::load_u8x16(&WIENER_SEC16[1]);
    let s2 = mem::load_u8x16(&WIENER_SEC16[2]);
    let s3 = mem::load_u8x16(&WIENER_SEC16[3]);
    // Katsayılar `i8` (`f0 ∈ [−5, 10]`, `f1 ∈ [−23, 8]`, `f2 ∈ [−17, 46]`); merkez
    // (128'siz) `f3 = −2(f0 + f1 + f2)` `i16`.
    let k0 = _mm_set1_epi8(fh[0] as i8);
    let k12 = _mm_set1_epi16(i16::from_le_bytes([fh[1] as i8 as u8, fh[2] as i8 as u8]));
    let k3 = _mm_set1_epi16(fh[3]);
    let ofs = _mm_set1_epi16(-16380);
    let ek = _mm_set1_epi16(2056);
    let blok = |r: __m128i| {
        let mut t = _mm_add_epi16(
            _mm_maddubs_epi16(_mm_shuffle_epi8(r, s1), k12),
            _mm_maddubs_epi16(_mm_shuffle_epi8(r, s2), k12),
        );
        if !FIVE_TAP {
            t = _mm_add_epi16(t, _mm_maddubs_epi16(_mm_shuffle_epi8(r, s0), k0));
        }
        let p = _mm_shuffle_epi8(r, s3);
        t = _mm_add_epi16(t, _mm_mullo_epi16(p, k3));
        let t = _mm_adds_epi16(t, _mm_add_epi16(_mm_slli_epi16::<7>(p), ofs));
        _mm_add_epi16(_mm_srai_epi16::<3>(t), ek)
    };
    let mut x = 0usize;
    while x < w {
        let a = if x == 0 {
            _mm_alignr_epi8::<13>(yukle16(src, base), sol)
        } else {
            yukle16(src, base + x - 3)
        };
        let a = sag(a, x as isize - 3);
        let b = sag(yukle16(src, base + x + 5), x as isize + 5);
        mem::store_i16x8(mem::chunk_mut::<i16, 8>(out, x), blok(a));
        mem::store_i16x8(mem::chunk_mut::<i16, 8>(out, x + 8), blok(b));
        x += 16;
    }
}

#[target_feature(enable = "ssse3")]
#[inline]
fn wiener_v_ssse3<const FIVE_TAP: bool>(
    dst: &mut [u8],
    c: &LrCtx<'_>,
    p_row: usize,
    r: [&[i16; HOR_STRIDE]; 7],
    fv: &[i16; 8],
) {
    let cift = |a: i16, b: i16| _mm_set1_epi32(i32::from(a as u16) | (i32::from(b) << 16));
    let (ka, kb) = if FIVE_TAP {
        (cift(fv[1], fv[2]), cift(fv[3], 0))
    } else {
        (cift(fv[0], fv[1]), cift(fv[2], fv[3]))
    };
    let z = _mm_setzero_si128();
    let blok = |o: usize| {
        let y = |k: usize| mem::load_i16x8(mem::chunk::<i16, 8>(r[k], o));
        let v1 = _mm_add_epi16(y(1), y(5));
        let v2 = _mm_add_epi16(y(2), y(4));
        let v3 = y(3);
        let (a, b) = if FIVE_TAP {
            (v1, v2)
        } else {
            (_mm_add_epi16(y(0), y(6)), v1)
        };
        let (cc, d) = if FIVE_TAP { (v3, z) } else { (v2, v3) };
        let lo = _mm_add_epi32(
            _mm_madd_epi16(_mm_unpacklo_epi16(a, b), ka),
            _mm_madd_epi16(_mm_unpacklo_epi16(cc, d), kb),
        );
        let hi = _mm_add_epi32(
            _mm_madd_epi16(_mm_unpackhi_epi16(a, b), ka),
            _mm_madd_epi16(_mm_unpackhi_epi16(cc, d), kb),
        );
        _mm_packs_epi32(_mm_srai_epi32::<11>(lo), _mm_srai_epi32::<11>(hi))
    };
    let base = p_row * c.stride;
    let mut x = 0usize;
    while x < c.w {
        let v = _mm_packus_epi16(blok(x), blok(x + 8));
        if x + 16 <= c.w {
            mem::store_u8x16(mem::chunk_mut::<u8, 16>(dst, base + x), v);
        } else {
            let mut t = [0u8; 16];
            mem::store_u8x16(&mut t, v);
            let n = c.w - x;
            dst[base + x..base + c.w].copy_from_slice(&t[..n]);
        }
        x += 16;
    }
}

struct WienerSsse3State {
    hor: [[i16; HOR_STRIDE]; 7],
    ptrs: Yuvalar,
}

impl WienerSsse3State {
    #[target_feature(enable = "ssse3")]
    #[inline]
    fn filter_h<const FIVE_TAP: bool>(
        &mut self,
        c: &LrCtx<'_>,
        dst: &[u8],
        row: RowRef,
        r: usize,
        fh: &[i16; 8],
    ) {
        wiener_h_ssse3::<FIVE_TAP>(&mut self.hor[r], c, dst, row, fh);
    }

    #[target_feature(enable = "ssse3")]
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
        wiener_v_ssse3::<FIVE_TAP>(
            dst,
            c,
            p_row,
            [
                &h[p.al(0)],
                &h[p.al(1)],
                &h[p.al(2)],
                &h[p.al(3)],
                &h[p.al(4)],
                &h[p.al(5)],
                &h[p.al(5)],
            ],
            fv,
        );
        self.ptrs.v_kaydir();
    }

    #[target_feature(enable = "ssse3")]
    #[inline]
    fn filter_hv<const FIVE_TAP: bool>(
        &mut self,
        dst: &mut [u8],
        c: &LrCtx<'_>,
        p_row: usize,
        row: RowRef,
        filter: &[[i16; 8]; 2],
    ) {
        // İlk 6 girdi en çok 6 yuva kullanır; 7 yuvanın biri her zaman boştur.
        let p = self.ptrs;
        let bos = p.bos();
        wiener_h_ssse3::<FIVE_TAP>(&mut self.hor[bos], c, dst, row, &filter[0]);
        let h = &self.hor;
        wiener_v_ssse3::<FIVE_TAP>(
            dst,
            c,
            p_row,
            [
                &h[p.al(0)],
                &h[p.al(1)],
                &h[p.al(2)],
                &h[p.al(3)],
                &h[p.al(4)],
                &h[p.al(5)],
                &h[bos],
            ],
            &filter[1],
        );
        self.ptrs.ekle(bos);
    }
}

#[target_feature(enable = "ssse3")]
fn wiener_ssse3_giris<const FIVE_TAP: bool>(
    dst: &mut [u8],
    c: &LrCtx<'_>,
    h: usize,
    filter: &[[i16; 8]; 2],
) {
    let fh = &filter[0];
    let fv = &filter[1];
    let mut st = WienerSsse3State {
        hor: [[0; HOR_STRIDE]; 7],
        ptrs: Yuvalar(0),
    };
    let mut h = h;
    let mut src_row = 0usize;
    let mut p_row = 0usize;

    let tail: usize = 'akis: {
        if c.edges.contains(LrEdgeFlags::HAVE_TOP) {
            st.ptrs = Yuvalar::dizi(&[0, 0, 1, 2, 2, 2]);
            st.filter_h::<FIVE_TAP>(c, dst, RowRef::Lpf(0), 0, fh);
            st.filter_h::<FIVE_TAP>(c, dst, RowRef::Lpf(1), 1, fh);
            st.filter_h::<FIVE_TAP>(c, dst, RowRef::Main(src_row), 2, fh);
            src_row += 1;
            h -= 1;
            if h == 0 {
                break 'akis 1;
            }
            st.ptrs.koy(4, 3);
            st.ptrs.koy(5, 3);
            st.filter_h::<FIVE_TAP>(c, dst, RowRef::Main(src_row), 3, fh);
            src_row += 1;
            h -= 1;
            if h == 0 {
                break 'akis 2;
            }
            st.ptrs.koy(5, 4);
            st.filter_h::<FIVE_TAP>(c, dst, RowRef::Main(src_row), 4, fh);
            src_row += 1;
            h -= 1;
            if h == 0 {
                break 'akis 3;
            }
        } else {
            st.ptrs = Yuvalar::dizi(&[0; 6]);
            st.filter_h::<FIVE_TAP>(c, dst, RowRef::Main(src_row), 0, fh);
            src_row += 1;
            h -= 1;
            if h == 0 {
                break 'akis 1;
            }
            st.ptrs.koy(4, 1);
            st.ptrs.koy(5, 1);
            st.filter_h::<FIVE_TAP>(c, dst, RowRef::Main(src_row), 1, fh);
            src_row += 1;
            h -= 1;
            if h == 0 {
                break 'akis 2;
            }
            st.ptrs.koy(5, 2);
            st.filter_h::<FIVE_TAP>(c, dst, RowRef::Main(src_row), 2, fh);
            src_row += 1;
            h -= 1;
            if h == 0 {
                break 'akis 3;
            }
            st.filter_hv::<FIVE_TAP>(dst, c, p_row, RowRef::Main(src_row), filter);
            src_row += 1;
            p_row += 1;
            h -= 1;
            if h == 0 {
                break 'akis 3;
            }
            st.filter_hv::<FIVE_TAP>(dst, c, p_row, RowRef::Main(src_row), filter);
            src_row += 1;
            p_row += 1;
            h -= 1;
            if h == 0 {
                break 'akis 3;
            }
        }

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
