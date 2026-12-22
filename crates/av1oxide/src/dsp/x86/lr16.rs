//! AVX2 16-bpc (`10/12` bit) Loop Restoration (Wiener 7/5 dokunuş ve 10-bpc SGRPROJ 5×5 / 3×3 / karma)
//! çekirdekleri (`5` matris kaydı / `7` yuva adayı; P46 Adım 3 / Paket B).
//!
//! ## Kaynak eşlemesi (`dav1d` @ `99f3354`, salt-okunur)
//!
//! | Matris kaydı | Yuva | Bit derinliği | Sembol | Kaynak |
//! |---|---|---|---|---|
//! | `D02746` | `wiener[0]` | `10` + `12` | `dav1d_wiener_filter7_16bpc_avx2` | `src/x86/looprestoration16.asm:72-358`, `src/x86/looprestoration.h:46` |
//! | `D02753` | `wiener[1]` | `10` + `12` | `dav1d_wiener_filter5_16bpc_avx2` | `src/x86/looprestoration16.asm:72-358`, `src/x86/looprestoration.h:47` |
//! | `D02728` | `sgr[0]` | yalnız `10` | `dav1d_sgr_filter_5x5_16bpc_avx2` | `src/x86/looprestoration16.asm:360-990`, `src/x86/looprestoration.h:49` |
//! | `D02734` | `sgr[1]` | yalnız `10` | `dav1d_sgr_filter_3x3_16bpc_avx2` | `src/x86/looprestoration16.asm:360-990`, `src/x86/looprestoration.h:50` |
//! | `D02740` | `sgr[2]` | yalnız `10` | `dav1d_sgr_filter_mix_16bpc_avx2` | `src/x86/looprestoration16.asm:360-990`, `src/x86/looprestoration.h:51` |
//!
//! ## Yalıtım ve güvenlik (P34 / GUV-02 / GUV-04)
//!
//! - Bütün SIMD işlevleri yalnız `#[target_feature(enable = "avx2")]` taşır;
//!   EVEX (`zmm` / `k0..k7`) yönergesi üretilmez (`0` EVEX).
//! - O(1) sözleşme: girişlerde [`wiener_sozlesmesi`] / [`sgr_sozlesmesi`] ve
//!   [`Avx2Token`] denetlenir; sözleşme dışı girdide [`wiener_skaler_devret`] /
//!   [`sgr_skaler_devret`] ile skaler gövdeye devredilir.
//! - Sınır-güvenli erişim (`0` over-read, `0` over-write): her kaynak satır yalnız
//!   sözleşmenin izin verdiği pikseller okunarak yığın üzerindeki dolgulu
//!   `[i16; 408]` tamponuna hazırlanır; çıktı yalnız `[0, w * 2)` bayt aralığına yazılır.

#![allow(unsafe_code)]
#![allow(clippy::needless_range_loop, clippy::too_many_arguments)]

use core::arch::x86_64::{
    __m256i, _mm256_add_epi16, _mm256_add_epi32, _mm256_adds_epi16, _mm256_blend_epi16,
    _mm256_castsi256_si128, _mm256_extracti128_si256, _mm256_madd_epi16, _mm256_max_epi16,
    _mm256_min_epi16, _mm256_mulhi_epu16, _mm256_mulhrs_epi16, _mm256_mullo_epi16,
    _mm256_mullo_epi32, _mm256_packs_epi32, _mm256_permute2x128_si256, _mm256_set1_epi16,
    _mm256_set1_epi32, _mm256_setzero_si256, _mm256_slli_epi16, _mm256_slli_epi32,
    _mm256_srai_epi32, _mm256_srli_epi16, _mm256_srli_epi32, _mm256_sub_epi16, _mm256_sub_epi32,
    _mm256_unpackhi_epi16, _mm256_unpacklo_epi16,
};

use crate::cpu::Avx2Token;
use crate::dsp::lr::{
    LrBitDepth, LrEdgeFlags, LrFilterFn, LrParams, sgr_skaler_devret, sgr_sozlesmesi,
    wiener_skaler_devret, wiener_sozlesmesi,
};
use crate::dsp::x86::lr_avx2_sgr::x_by_x8;
use crate::dsp::x86::mem;

/// dav1d `REST_UNIT_STRIDE` (`390`) + 16'lı AVX2 adımı hizalama payı (`400`, 16'nın katı).
const REST_UNIT_STRIDE: usize = 400;
/// Dolgulu kaynak satır kapasitesi (`3 + 384 + 16 = 403`, 8'in katına yuvarlanmış `408`).
const PAD_CAP: usize = 408;
/// dav1d `BUF_STRIDE` (`384 + 16 = 400`, 16'nın katı).
pub(super) const BUF_STRIDE: usize = 400;

/// `wiener[0]` (7-tap, 10/12-bpc) AVX2 yuva kurucusu (`D02746`).
#[must_use]
pub const fn wiener_filter7_16bpc_avx2_fn(_token: Avx2Token) -> LrFilterFn {
    wiener_filter7_16bpc_avx2
}

/// `wiener[1]` (5-tap, 10/12-bpc) AVX2 yuva kurucusu (`D02753`).
#[must_use]
pub const fn wiener_filter5_16bpc_avx2_fn(_token: Avx2Token) -> LrFilterFn {
    wiener_filter5_16bpc_avx2
}

/// `sgr[0]` (5×5, 10/12-bpc) AVX2 yuva kurucusu (`D02728`).
#[must_use]
pub const fn sgr_filter_5x5_16bpc_avx2_fn(_token: Avx2Token) -> LrFilterFn {
    sgr_filter_5x5_16bpc_avx2
}

/// `sgr[1]` (3×3, 10/12-bpc) AVX2 yuva kurucusu (`D02734`).
#[must_use]
pub const fn sgr_filter_3x3_16bpc_avx2_fn(_token: Avx2Token) -> LrFilterFn {
    sgr_filter_3x3_16bpc_avx2
}

/// `sgr[2]` (mix, 10/12-bpc) AVX2 yuva kurucusu (`D02740`).
#[must_use]
pub const fn sgr_filter_mix_16bpc_avx2_fn(_token: Avx2Token) -> LrFilterFn {
    sgr_filter_mix_16bpc_avx2
}

/// `wiener[tap_idx]` (10/12-bpc) AVX2 yuva kurucusu (`D02746`, `D02753`).
#[must_use]
pub const fn wiener_16bpc_avx2_fn(_token: Avx2Token, tap_idx: usize) -> Option<LrFilterFn> {
    match tap_idx {
        0 => Some(wiener_filter7_16bpc_avx2),
        1 => Some(wiener_filter5_16bpc_avx2),
        _ => None,
    }
}

/// `sgr[sgr_idx]` (10/12-bpc) AVX2 yuva kurucusu (`D02728`, `D02734`, `D02740`).
#[must_use]
pub const fn sgr_16bpc_avx2_fn(_token: Avx2Token, sgr_idx: usize) -> Option<LrFilterFn> {
    match sgr_idx {
        0 => Some(sgr_filter_5x5_16bpc_avx2),
        1 => Some(sgr_filter_3x3_16bpc_avx2),
        2 => Some(sgr_filter_mix_16bpc_avx2),
        _ => None,
    }
}

/// `sgr[sgr_idx]` (10/12-bpc) AVX2 yuva kurucusu takma adı.
#[must_use]
pub const fn sgr_10bpc_avx2_fn(token: Avx2Token, sgr_idx: usize) -> Option<LrFilterFn> {
    sgr_16bpc_avx2_fn(token, sgr_idx)
}

/// `dav1d_wiener_filter7_16bpc_avx2` (`D02746`, 10-bpc ve 12-bpc).
fn wiener_filter7_16bpc_avx2(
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
    wiener_dispatch_avx2::<0>(
        dst, stride, left, lpf, lpf_stride, lpf_x, w, h, params, edges, bd,
    );
}

/// `dav1d_wiener_filter5_16bpc_avx2` (`D02753`, 10-bpc ve 12-bpc).
fn wiener_filter5_16bpc_avx2(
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
    wiener_dispatch_avx2::<1>(
        dst, stride, left, lpf, lpf_stride, lpf_x, w, h, params, edges, bd,
    );
}

#[inline(always)]
fn wiener_dispatch_avx2<const TAP_IDX: usize>(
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
    match bd {
        LrBitDepth::B10 => {
            if !wiener_sozlesmesi::<10>(
                TAP_IDX,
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
                wiener_skaler_devret::<10>(
                    TAP_IDX, dst, stride, left, lpf, lpf_stride, lpf_x, w, h, params, edges, bd,
                );
                return;
            }
            let LrParams::Wiener { filter } = params else {
                return;
            };
            let c = Ctx {
                left,
                lpf,
                stride,
                lpf_stride,
                lpf_x,
                w,
                edges,
            };
            // SAFETY: (1) ISA: bu işlevin adresi yalnız `Avx2Token` ile verilir (`wiener_*_fn`); belirteç AVX2 tespitinin kanıtıdır.
            // (2) sınır: `wiener_sozlesmesi::<10>` `dst`, `left` ve `lpf` dilim sınırlarını O(1) doğruladı.
            // (3) hizalama/takma ad: tüm SIMD yükleme/saklamalar yığın üzerindeki sabit boyutlu dizilerde `mem` yardımcılarıyla hizasız yapılır; `dst` tek `&mut` referanstır.
            unsafe { wiener_16bpc_avx2_giris::<10, TAP_IDX>(dst, &c, h, filter) }
        }
        LrBitDepth::B12 => {
            if !wiener_sozlesmesi::<12>(
                TAP_IDX,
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
                wiener_skaler_devret::<12>(
                    TAP_IDX, dst, stride, left, lpf, lpf_stride, lpf_x, w, h, params, edges, bd,
                );
                return;
            }
            let LrParams::Wiener { filter } = params else {
                return;
            };
            let c = Ctx {
                left,
                lpf,
                stride,
                lpf_stride,
                lpf_x,
                w,
                edges,
            };
            // SAFETY: (1) ISA: bu işlevin adresi yalnız `Avx2Token` ile verilir (`wiener_*_fn`); belirteç AVX2 tespitinin kanıtıdır.
            // (2) sınır: `wiener_sozlesmesi::<12>` `dst`, `left` ve `lpf` dilim sınırlarını O(1) doğruladı.
            // (3) hizalama/takma ad: tüm SIMD yükleme/saklamalar yığın üzerindeki sabit boyutlu dizilerde `mem` yardımcılarıyla hizasız yapılır; `dst` tek `&mut` referanstır.
            unsafe { wiener_16bpc_avx2_giris::<12, TAP_IDX>(dst, &c, h, filter) }
        }
        LrBitDepth::B8 => {
            wiener_skaler_devret::<10>(
                TAP_IDX, dst, stride, left, lpf, lpf_stride, lpf_x, w, h, params, edges, bd,
            );
        }
    }
}

/// `dav1d_sgr_filter_5x5_16bpc_avx2` (`D02728`, 10-bpc ve 12-bpc).
fn sgr_filter_5x5_16bpc_avx2(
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
    let ok = match bd {
        LrBitDepth::B10 => sgr_sozlesmesi::<10>(
            0,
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
        ),
        LrBitDepth::B12 => sgr_sozlesmesi::<12>(
            0,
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
        ),
        LrBitDepth::B8 => false,
    };
    if !ok {
        if bd == LrBitDepth::B12 {
            sgr_skaler_devret::<12>(
                0, dst, stride, left, lpf, lpf_stride, lpf_x, w, h, params, edges, bd,
            );
        } else {
            sgr_skaler_devret::<10>(
                0, dst, stride, left, lpf, lpf_stride, lpf_x, w, h, params, edges, bd,
            );
        }
        return;
    }
    let LrParams::Sgr { s0, w0, .. } = *params else {
        return;
    };
    let c = Ctx {
        left,
        lpf,
        stride,
        lpf_stride,
        lpf_x,
        w,
        edges,
    };
    // SAFETY: (1) ISA: bu işlevin adresi yalnız `Avx2Token` ile verilir (`sgr_*_fn`); belirteç AVX2 tespitinin kanıtıdır.
    // (2) sınır: `sgr_sozlesmesi::<10/12>` `dst`, `left` ve `lpf` dilim sınırlarını O(1) doğruladı.
    // (3) hizalama/takma ad: tüm SIMD yükleme/saklamalar yığın üzerindeki sabit boyutlu dizilerde `mem` yardımcılarıyla hizasız yapılır; `dst` tek `&mut` referanstır.
    unsafe {
        if bd == LrBitDepth::B12 {
            sgr_5x5_16bpc_avx2_giris::<12>(dst, &c, h, s0, w0);
        } else {
            sgr_5x5_16bpc_avx2_giris::<10>(dst, &c, h, s0, w0);
        }
    }
}

/// `dav1d_sgr_filter_3x3_16bpc_avx2` (`D02734`, 10-bpc ve 12-bpc).
fn sgr_filter_3x3_16bpc_avx2(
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
    let ok = match bd {
        LrBitDepth::B10 => sgr_sozlesmesi::<10>(
            1,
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
        ),
        LrBitDepth::B12 => sgr_sozlesmesi::<12>(
            1,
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
        ),
        LrBitDepth::B8 => false,
    };
    if !ok {
        if bd == LrBitDepth::B12 {
            sgr_skaler_devret::<12>(
                1, dst, stride, left, lpf, lpf_stride, lpf_x, w, h, params, edges, bd,
            );
        } else {
            sgr_skaler_devret::<10>(
                1, dst, stride, left, lpf, lpf_stride, lpf_x, w, h, params, edges, bd,
            );
        }
        return;
    }
    let LrParams::Sgr { s1, w1, .. } = *params else {
        return;
    };
    let c = Ctx {
        left,
        lpf,
        stride,
        lpf_stride,
        lpf_x,
        w,
        edges,
    };
    // SAFETY: (1) ISA: bu işlevin adresi yalnız `Avx2Token` ile verilir (`sgr_*_fn`); belirteç AVX2 tespitinin kanıtıdır.
    // (2) sınır: `sgr_sozlesmesi::<10/12>` `dst`, `left` ve `lpf` dilim sınırlarını O(1) doğruladı.
    // (3) hizalama/takma ad: tüm SIMD yükleme/saklamalar yığın üzerindeki sabit boyutlu dizilerde `mem` yardımcılarıyla hizasız yapılır; `dst` tek `&mut` referanstır.
    unsafe {
        if bd == LrBitDepth::B12 {
            sgr_3x3_16bpc_avx2_giris::<12>(dst, &c, h, s1, w1);
        } else {
            sgr_3x3_16bpc_avx2_giris::<10>(dst, &c, h, s1, w1);
        }
    }
}

/// `dav1d_sgr_filter_mix_16bpc_avx2` (`D02740`, 10-bpc ve 12-bpc).
fn sgr_filter_mix_16bpc_avx2(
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
    let ok = match bd {
        LrBitDepth::B10 => sgr_sozlesmesi::<10>(
            2,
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
        ),
        LrBitDepth::B12 => sgr_sozlesmesi::<12>(
            2,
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
        ),
        LrBitDepth::B8 => false,
    };
    if !ok {
        if bd == LrBitDepth::B12 {
            sgr_skaler_devret::<12>(
                2, dst, stride, left, lpf, lpf_stride, lpf_x, w, h, params, edges, bd,
            );
        } else {
            sgr_skaler_devret::<10>(
                2, dst, stride, left, lpf, lpf_stride, lpf_x, w, h, params, edges, bd,
            );
        }
        return;
    }
    let LrParams::Sgr { s0, s1, w0, w1 } = *params else {
        return;
    };
    let c = Ctx {
        left,
        lpf,
        stride,
        lpf_stride,
        lpf_x,
        w,
        edges,
    };
    // SAFETY: (1) ISA: bu işlevin adresi yalnız `Avx2Token` ile verilir (`sgr_*_fn`); belirteç AVX2 tespitinin kanıtıdır.
    // (2) sınır: `sgr_sozlesmesi::<10/12>` `dst`, `left` ve `lpf` dilim sınırlarını O(1) doğruladı.
    // (3) hizalama/takma ad: tüm SIMD yükleme/saklamalar yığın üzerindeki sabit boyutlu dizilerde `mem` yardımcılarıyla hizasız yapılır; `dst` tek `&mut` referanstır.
    unsafe {
        if bd == LrBitDepth::B12 {
            sgr_mix_16bpc_avx2_giris::<12>(dst, &c, h, s0, s1, w0, w1);
        } else {
            sgr_mix_16bpc_avx2_giris::<10>(dst, &c, h, s0, s1, w0, w1);
        }
    }
}

// ---------------------------------------------------------------------------
// Sınır-güvenli satır hazırlama ve çıktı yardımcıları
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
enum RowRef {
    Main(usize),
    Lpf(usize),
}

struct Ctx<'a> {
    left: &'a [u8],
    lpf: &'a [u8],
    stride: usize,
    lpf_stride: usize,
    lpf_x: usize,
    w: usize,
    edges: LrEdgeFlags,
}

#[inline(always)]
fn read_u16_le(buf: &[u8], off: usize) -> i16 {
    u16::from_le_bytes([buf[off], buf[off + 1]]) as i16
}

/// `pad[3 + x] = src[off + 2x ..][..2]` (`x < n`, küçük sonlu `u16`), tek dilim denetimiyle.
#[inline(always)]
fn kopya_u16(pad: &mut [i16; PAD_CAP], src: &[u8], off: usize, n: usize) {
    let kay = src[off..off + 2 * n].as_chunks::<2>().0;
    for (p, b) in pad[3..3 + n].iter_mut().zip(kay) {
        *p = i16::from_le_bytes(*b);
    }
}

impl Ctx<'_> {
    #[inline(always)]
    fn stage_row(&self, dst: &[u8], row: RowRef, reach: usize, pad: &mut [i16; PAD_CAP]) {
        let w = self.w;
        let have_left = self.edges.contains(LrEdgeFlags::HAVE_LEFT);
        let have_right = self.edges.contains(LrEdgeFlags::HAVE_RIGHT);
        let rreach = if have_right { reach } else { 0 };

        match row {
            RowRef::Main(r) => {
                let base = r * self.stride;
                kopya_u16(pad, dst, base, w + rreach);
                if have_left {
                    let lbase = r * 8;
                    for k in (4 - reach)..4 {
                        pad[k - 1] = read_u16_le(self.left, lbase + k * 2);
                    }
                } else {
                    let p0 = pad[3];
                    for k in 0..reach {
                        pad[3 - 1 - k] = p0;
                    }
                }
            }
            RowRef::Lpf(k) => {
                let base = k * self.lpf_stride + self.lpf_x * 2;
                let lreach = if have_left { reach } else { 0 };
                for x in 0..lreach {
                    let off = base - (lreach - x) * 2;
                    pad[3 - lreach + x] = read_u16_le(self.lpf, off);
                }
                kopya_u16(pad, self.lpf, base, w + rreach);
                if !have_left {
                    let p0 = pad[3];
                    for k in 0..reach {
                        pad[3 - 1 - k] = p0;
                    }
                }
            }
        }
        if !have_right {
            let plast = pad[3 + w - 1];
            for x in 0..reach {
                pad[3 + w + x] = plast;
            }
        }
    }
}

#[target_feature(enable = "avx2")]
#[inline]
fn load_i32x8(src: &[i32; 8]) -> __m256i {
    let mut b = [0u8; 32];
    for (i, &val) in src.iter().enumerate() {
        b[4 * i..4 * i + 4].copy_from_slice(&val.to_le_bytes());
    }
    mem::load_u8x32(&b)
}

/// `v`'nin ilk `min(n, 16)` pikselini `dst[at..]`'e yazar; fazlası yazılmaz.
#[target_feature(enable = "avx2")]
#[inline]
fn sakla_px(dst: &mut [u8], at: usize, v: __m256i, n: usize) {
    if n >= 16 {
        mem::store_u8x32(mem::chunk_mut::<u8, 32>(dst, at), v);
        return;
    }
    let (mut at, mut n, mut q) = (at, n, _mm256_castsi256_si128(v));
    if n >= 8 {
        mem::store_u8x16(mem::chunk_mut::<u8, 16>(dst, at), q);
        q = _mm256_extracti128_si256::<1>(v);
        at += 16;
        n -= 8;
    }
    if n > 0 {
        let mut t = [0u8; 16];
        mem::store_u8x16(&mut t, q);
        dst[at..at + 2 * n].copy_from_slice(&t[..2 * n]);
    }
}

// ---------------------------------------------------------------------------
// Wiener 16-bpc (10-bpc ve 12-bpc) AVX2 çekirdekleri (16 piksel/adım)
// ---------------------------------------------------------------------------

#[inline(always)]
fn pack_f_pair(a: i16, b: i16) -> i32 {
    i32::from(a as u16) | (i32::from(b as u16) << 16)
}

#[target_feature(enable = "avx2")]
#[inline]
fn wiener_filter_h_avx2<const BPC: u32, const TAP_IDX: usize>(
    out: &mut [i16; REST_UNIT_STRIDE],
    pad: &[i16; PAD_CAP],
    fh: &[i16; 8],
    w: usize,
) {
    let f01 = _mm256_set1_epi32(pack_f_pair(fh[0], fh[1]));
    let f1z = _mm256_set1_epi32(pack_f_pair(0, fh[1]));
    let f23 = _mm256_set1_epi32(pack_f_pair(fh[2], fh[3]));
    let f45 = _mm256_set1_epi32(pack_f_pair(fh[4], fh[5]));
    let f6z = _mm256_set1_epi32(pack_f_pair(fh[6], 0));
    let _ = if TAP_IDX == 0 { f1z } else { (f01, f6z).0 };
    let base_const = if BPC == 12 {
        _mm256_set1_epi32((1 << 18) + 16)
    } else {
        _mm256_set1_epi32((1 << 16) + 4)
    };
    let zero = _mm256_setzero_si256();

    let mut x = 0usize;
    while x < w {
        let p0 = mem::load_i16x16(mem::chunk::<i16, 16>(pad, x));
        let p1 = mem::load_i16x16(mem::chunk::<i16, 16>(pad, x + 1));
        let p2 = mem::load_i16x16(mem::chunk::<i16, 16>(pad, x + 2));
        let p3 = mem::load_i16x16(mem::chunk::<i16, 16>(pad, x + 3));
        let p4 = mem::load_i16x16(mem::chunk::<i16, 16>(pad, x + 4));
        let p5 = mem::load_i16x16(mem::chunk::<i16, 16>(pad, x + 5));
        let p6 = mem::load_i16x16(mem::chunk::<i16, 16>(pad, x + 6));

        let p23_lo = _mm256_unpacklo_epi16(p2, p3);
        let p23_hi = _mm256_unpackhi_epi16(p2, p3);
        let p45_lo = _mm256_unpacklo_epi16(p4, p5);
        let p45_hi = _mm256_unpackhi_epi16(p4, p5);

        let mut acc_lo = _mm256_add_epi32(
            base_const,
            _mm256_add_epi32(
                _mm256_madd_epi16(p23_lo, f23),
                _mm256_madd_epi16(p45_lo, f45),
            ),
        );
        let mut acc_hi = _mm256_add_epi32(
            base_const,
            _mm256_add_epi32(
                _mm256_madd_epi16(p23_hi, f23),
                _mm256_madd_epi16(p45_hi, f45),
            ),
        );

        if TAP_IDX == 0 {
            let p01_lo = _mm256_unpacklo_epi16(p0, p1);
            let p01_hi = _mm256_unpackhi_epi16(p0, p1);
            let p6z_lo = _mm256_unpacklo_epi16(p6, zero);
            let p6z_hi = _mm256_unpackhi_epi16(p6, zero);
            acc_lo = _mm256_add_epi32(
                acc_lo,
                _mm256_add_epi32(
                    _mm256_madd_epi16(p01_lo, f01),
                    _mm256_madd_epi16(p6z_lo, f6z),
                ),
            );
            acc_hi = _mm256_add_epi32(
                acc_hi,
                _mm256_add_epi32(
                    _mm256_madd_epi16(p01_hi, f01),
                    _mm256_madd_epi16(p6z_hi, f6z),
                ),
            );
        } else {
            let p01_lo = _mm256_unpacklo_epi16(zero, p1);
            let p01_hi = _mm256_unpackhi_epi16(zero, p1);
            acc_lo = _mm256_add_epi32(acc_lo, _mm256_madd_epi16(p01_lo, f1z));
            acc_hi = _mm256_add_epi32(acc_hi, _mm256_madd_epi16(p01_hi, f1z));
        }

        // Not: _mm256_unpacklo/hi_epi16 ve _mm256_packs_epi32 her ikisi de 128-bit şerit
        // içinde çalıştığı için, unpacklo (0..3, 8..11) ve unpackhi (4..7, 12..15) üzerine
        // doğrudan _mm256_packs_epi32(s_lo, s_hi) uygulamak tam doğal sırayı (0..15) geri verir!
        let (s_lo, s_hi) = if BPC == 12 {
            (
                _mm256_srai_epi32::<5>(acc_lo),
                _mm256_srai_epi32::<5>(acc_hi),
            )
        } else {
            (
                _mm256_srai_epi32::<3>(acc_lo),
                _mm256_srai_epi32::<3>(acc_hi),
            )
        };
        let packed = _mm256_max_epi16(_mm256_packs_epi32(s_lo, s_hi), zero);

        mem::store_i16x16(mem::chunk_mut::<i16, 16>(out, x), packed);
        x += 16;
    }
}

#[target_feature(enable = "avx2")]
#[inline]
fn wiener_filter_v_rows_avx2<const BPC: u32, const TAP_IDX: usize>(
    dst: &mut [u8],
    row_off: usize,
    w: usize,
    r0: &[i16; REST_UNIT_STRIDE],
    r1: &[i16; REST_UNIT_STRIDE],
    r2: &[i16; REST_UNIT_STRIDE],
    r3: &[i16; REST_UNIT_STRIDE],
    r4: &[i16; REST_UNIT_STRIDE],
    r5: &[i16; REST_UNIT_STRIDE],
    r6: &[i16; REST_UNIT_STRIDE],
    fv: &[i16; 8],
) {
    let f01 = _mm256_set1_epi32(pack_f_pair(fv[0], fv[1]));
    let f1z = _mm256_set1_epi32(pack_f_pair(0, fv[1]));
    let f23 = _mm256_set1_epi32(pack_f_pair(fv[2], fv[3]));
    let f45 = _mm256_set1_epi32(pack_f_pair(fv[4], fv[5]));
    let f6z = _mm256_set1_epi32(pack_f_pair(fv[6], 0));
    let _ = if TAP_IDX == 0 { f1z } else { (f01, f6z).0 };

    let round_bits_v = if BPC == 12 { 9 } else { 11 };
    let rounding_off_v = 1i32 << (round_bits_v - 1);
    let round_offset = 1i32 << (BPC as i32 + round_bits_v - 1);
    let const_off = -round_offset + rounding_off_v;
    let v_const = _mm256_set1_epi32(const_off);
    let zero = _mm256_setzero_si256();
    let max_px = _mm256_set1_epi16(((1i32 << BPC) - 1) as i16);

    let mut x = 0usize;
    while x < w {
        let h1 = mem::load_i16x16(mem::chunk::<i16, 16>(r1, x));
        let h2 = mem::load_i16x16(mem::chunk::<i16, 16>(r2, x));
        let h3 = mem::load_i16x16(mem::chunk::<i16, 16>(r3, x));
        let h4 = mem::load_i16x16(mem::chunk::<i16, 16>(r4, x));
        let h5 = mem::load_i16x16(mem::chunk::<i16, 16>(r5, x));

        let h23_lo = _mm256_unpacklo_epi16(h2, h3);
        let h23_hi = _mm256_unpackhi_epi16(h2, h3);
        let h45_lo = _mm256_unpacklo_epi16(h4, h5);
        let h45_hi = _mm256_unpackhi_epi16(h4, h5);

        let mut acc_lo = _mm256_add_epi32(
            v_const,
            _mm256_add_epi32(
                _mm256_madd_epi16(h23_lo, f23),
                _mm256_madd_epi16(h45_lo, f45),
            ),
        );
        let mut acc_hi = _mm256_add_epi32(
            v_const,
            _mm256_add_epi32(
                _mm256_madd_epi16(h23_hi, f23),
                _mm256_madd_epi16(h45_hi, f45),
            ),
        );

        if TAP_IDX == 0 {
            let h0 = mem::load_i16x16(mem::chunk::<i16, 16>(r0, x));
            let h6 = mem::load_i16x16(mem::chunk::<i16, 16>(r6, x));
            let h01_lo = _mm256_unpacklo_epi16(h0, h1);
            let h01_hi = _mm256_unpackhi_epi16(h0, h1);
            let h6z_lo = _mm256_unpacklo_epi16(h6, zero);
            let h6z_hi = _mm256_unpackhi_epi16(h6, zero);
            acc_lo = _mm256_add_epi32(
                acc_lo,
                _mm256_add_epi32(
                    _mm256_madd_epi16(h01_lo, f01),
                    _mm256_madd_epi16(h6z_lo, f6z),
                ),
            );
            acc_hi = _mm256_add_epi32(
                acc_hi,
                _mm256_add_epi32(
                    _mm256_madd_epi16(h01_hi, f01),
                    _mm256_madd_epi16(h6z_hi, f6z),
                ),
            );
        } else {
            let h01_lo = _mm256_unpacklo_epi16(zero, h1);
            let h01_hi = _mm256_unpackhi_epi16(zero, h1);
            acc_lo = _mm256_add_epi32(acc_lo, _mm256_madd_epi16(h01_lo, f1z));
            acc_hi = _mm256_add_epi32(acc_hi, _mm256_madd_epi16(h01_hi, f1z));
        }

        let (s_lo, s_hi) = if BPC == 12 {
            (
                _mm256_srai_epi32::<9>(acc_lo),
                _mm256_srai_epi32::<9>(acc_hi),
            )
        } else {
            (
                _mm256_srai_epi32::<11>(acc_lo),
                _mm256_srai_epi32::<11>(acc_hi),
            )
        };
        let p = _mm256_min_epi16(
            _mm256_max_epi16(_mm256_packs_epi32(s_lo, s_hi), zero),
            max_px,
        );
        sakla_px(dst, row_off + 2 * x, p, w - x);
        x += 16;
    }
}

struct WienerStateAvx2 {
    hor: [[i16; REST_UNIT_STRIDE]; 6],
    tmp: [i16; REST_UNIT_STRIDE],
    pad: [i16; PAD_CAP],
    ptrs: [usize; 7],
}

impl WienerStateAvx2 {
    #[target_feature(enable = "avx2")]
    fn filter_h<const BPC: u32, const TAP_IDX: usize>(
        &mut self,
        c: &Ctx<'_>,
        dst: &[u8],
        row: RowRef,
        r: usize,
        fh: &[i16; 8],
    ) {
        c.stage_row(dst, row, 3, &mut self.pad);
        wiener_filter_h_avx2::<BPC, TAP_IDX>(&mut self.hor[r], &self.pad, fh, c.w);
    }

    #[target_feature(enable = "avx2")]
    fn filter_v<const BPC: u32, const TAP_IDX: usize>(
        &mut self,
        dst: &mut [u8],
        c: &Ctx<'_>,
        p_row: usize,
        fv: &[i16; 8],
    ) {
        let [p0, p1, p2, p3, p4, p5, _] = self.ptrs;
        wiener_filter_v_rows_avx2::<BPC, TAP_IDX>(
            dst,
            p_row * c.stride,
            c.w,
            &self.hor[p0],
            &self.hor[p1],
            &self.hor[p2],
            &self.hor[p3],
            &self.hor[p4],
            &self.hor[p5],
            &self.hor[p5],
            fv,
        );
        self.ptrs.copy_within(1..6, 0);
    }

    #[target_feature(enable = "avx2")]
    fn filter_hv<const BPC: u32, const TAP_IDX: usize>(
        &mut self,
        dst: &mut [u8],
        c: &Ctx<'_>,
        p_row: usize,
        row: RowRef,
        filter: &[[i16; 8]; 2],
    ) {
        c.stage_row(dst, row, 3, &mut self.pad);
        wiener_filter_h_avx2::<BPC, TAP_IDX>(&mut self.tmp, &self.pad, &filter[0], c.w);
        let [p0, p1, p2, p3, p4, p5, p6] = self.ptrs;
        wiener_filter_v_rows_avx2::<BPC, TAP_IDX>(
            dst,
            p_row * c.stride,
            c.w,
            &self.hor[p0],
            &self.hor[p1],
            &self.hor[p2],
            &self.hor[p3],
            &self.hor[p4],
            &self.hor[p5],
            &self.tmp,
            &filter[1],
        );
        self.hor[p6][..c.w].copy_from_slice(&self.tmp[..c.w]);
        self.ptrs.copy_within(1..7, 0);
        self.ptrs[6] = self.ptrs[0];
    }
}

#[target_feature(enable = "avx2")]
fn wiener_16bpc_avx2_giris<const BPC: u32, const TAP_IDX: usize>(
    dst: &mut [u8],
    c: &Ctx<'_>,
    h: usize,
    filter: &[[i16; 8]; 2],
) {
    let fh = &filter[0];
    let fv = &filter[1];
    let mut st = WienerStateAvx2 {
        hor: [[0; REST_UNIT_STRIDE]; 6],
        tmp: [0; REST_UNIT_STRIDE],
        pad: [0; PAD_CAP],
        ptrs: [0; 7],
    };
    let mut h = h;
    let mut src_row = 0usize;
    let mut p_row = 0usize;

    let tail: usize = 'akis: {
        if c.edges.contains(LrEdgeFlags::HAVE_TOP) {
            st.ptrs[..6].copy_from_slice(&[0, 0, 1, 2, 2, 2]);
            st.filter_h::<BPC, TAP_IDX>(c, dst, RowRef::Lpf(0), 0, fh);
            st.filter_h::<BPC, TAP_IDX>(c, dst, RowRef::Lpf(1), 1, fh);
            st.filter_h::<BPC, TAP_IDX>(c, dst, RowRef::Main(src_row), 2, fh);
            src_row += 1;
            h -= 1;
            if h == 0 {
                break 'akis 1;
            }
            st.ptrs[4] = 3;
            st.ptrs[5] = 3;
            st.filter_h::<BPC, TAP_IDX>(c, dst, RowRef::Main(src_row), 3, fh);
            src_row += 1;
            h -= 1;
            if h == 0 {
                break 'akis 2;
            }
            st.ptrs[5] = 4;
            st.filter_h::<BPC, TAP_IDX>(c, dst, RowRef::Main(src_row), 4, fh);
            src_row += 1;
            h -= 1;
            if h == 0 {
                break 'akis 3;
            }
        } else {
            st.ptrs[..6].copy_from_slice(&[0; 6]);
            st.filter_h::<BPC, TAP_IDX>(c, dst, RowRef::Main(src_row), 0, fh);
            src_row += 1;
            h -= 1;
            if h == 0 {
                break 'akis 1;
            }
            st.ptrs[4] = 1;
            st.ptrs[5] = 1;
            st.filter_h::<BPC, TAP_IDX>(c, dst, RowRef::Main(src_row), 1, fh);
            src_row += 1;
            h -= 1;
            if h == 0 {
                break 'akis 2;
            }
            st.ptrs[5] = 2;
            st.filter_h::<BPC, TAP_IDX>(c, dst, RowRef::Main(src_row), 2, fh);
            src_row += 1;
            h -= 1;
            if h == 0 {
                break 'akis 3;
            }
            st.ptrs[6] = 3;
            st.filter_hv::<BPC, TAP_IDX>(dst, c, p_row, RowRef::Main(src_row), filter);
            src_row += 1;
            p_row += 1;
            h -= 1;
            if h == 0 {
                break 'akis 3;
            }
            st.ptrs[6] = 4;
            st.filter_hv::<BPC, TAP_IDX>(dst, c, p_row, RowRef::Main(src_row), filter);
            src_row += 1;
            p_row += 1;
            h -= 1;
            if h == 0 {
                break 'akis 3;
            }
        }

        st.ptrs[6] = st.ptrs[5] + 1;
        loop {
            st.filter_hv::<BPC, TAP_IDX>(dst, c, p_row, RowRef::Main(src_row), filter);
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
        st.filter_hv::<BPC, TAP_IDX>(dst, c, p_row, RowRef::Lpf(6), filter);
        p_row += 1;
        st.filter_hv::<BPC, TAP_IDX>(dst, c, p_row, RowRef::Lpf(7), filter);
        p_row += 1;
        1
    };

    for _ in 0..tail {
        st.filter_v::<BPC, TAP_IDX>(dst, c, p_row, fv);
        p_row += 1;
    }
}

// ---------------------------------------------------------------------------
// SGR 10-bpc AVX2 çekirdekleri (0 EVEX yönergesi!)
// ---------------------------------------------------------------------------

/// Yatay kutu toplamı satırları. `s` (≤ 5 · 4095) doğal sütun sırasında; `q` (kareler) 16
/// sütunluk parça içinde `punpck` sırasındadır: `[0..4 | 8..12]`, `[4..8 | 12..16]` (SSSE3
/// gövdesinde 8 sütunluk parça, sıra doğal).
pub(super) struct Toplam<const N: usize> {
    pub(super) s: [[i16; BUF_STRIDE]; N],
    pub(super) q: [[i32; BUF_STRIDE]; N],
}

impl<const N: usize> Toplam<N> {
    pub(super) const fn new() -> Self {
        Self {
            s: [[0; BUF_STRIDE]; N],
            q: [[0; BUF_STRIDE]; N],
        }
    }
}

/// Dikey toplamdan çıkan tek a/b satırı (doğal sıra): `x` piksel katsayısı (≤ 255), `b`
/// ölçekli kutu toplamı + yuvarlama payı ([`dikey`]).
pub(super) struct Ham {
    pub(super) x: [i16; BUF_STRIDE],
    pub(super) b: [i32; BUF_STRIDE],
}

/// Bir a/b satırının ağırlıklı yatay komşu toplamları (dav1d yöntemi: satır başına bir kez
/// hesaplanır, onu kullanan çıktı satırlarında yalnız toplanır). `x` doğal, `b` `punpck` sırasında.
pub(super) struct Komsu<const N: usize> {
    pub(super) x: [[i16; BUF_STRIDE]; N],
    pub(super) b: [[i32; BUF_STRIDE]; N],
}

impl<const N: usize> Komsu<N> {
    const fn new() -> Self {
        Self {
            x: [[0; BUF_STRIDE]; N],
            b: [[0; BUF_STRIDE]; N],
        }
    }
}

impl Ham {
    const fn new() -> Self {
        Self {
            x: [0; BUF_STRIDE],
            b: [0; BUF_STRIDE],
        }
    }
}

/// 5×5 süzgecin a/b halkası: 5-6-5 komşu toplamları.
pub(super) struct Ab5 {
    pub(super) k: Komsu<2>,
    pub(super) ham: Ham,
}

impl Ab5 {
    pub(super) const fn new() -> Self {
        Self {
            k: Komsu::new(),
            ham: Ham::new(),
        }
    }
}

/// 3×3 süzgecin a/b halkası: üst / alt satır için 3-4-3, orta satır için 4-4-4 toplamları
/// (3×3 tek başına üç, karma dört yuva kullanır).
pub(super) struct Ab3 {
    pub(super) yan: Komsu<4>,
    pub(super) orta: Komsu<4>,
    pub(super) ham: Ham,
}

impl Ab3 {
    pub(super) const fn new() -> Self {
        Self {
            yan: Komsu::new(),
            orta: Komsu::new(),
            ham: Ham::new(),
        }
    }
}

/// SGR satır tamponlarının çalışma alanı (3×3, 5×5 ve karma süzgeç aynı alanı paylaşır).
///
/// dav1d bu tamponları yığında ilklenmemiş tutar: her çağrı okuduğu hücreyi önce yazar. `std`'de
/// alan iş parçacığı yereldir ve kirli yeniden kullanılır (çağrı başına 19–45 KB sıfırlama
/// kalkar); `no_std`'de satırlar eskisi gibi yığında sıfırla kurulur. Testler her çağrıda alanı
/// zehirleyerek sonucun önceki içeriğe bağlı olmadığını doğrular.
#[cfg(feature = "std")]
pub(super) struct SgrAra {
    pub(super) t5: Toplam<5>,
    pub(super) t3: Toplam<3>,
    pub(super) ab5: Ab5,
    pub(super) ab3: Ab3,
}

#[cfg(feature = "std")]
impl SgrAra {
    const fn new() -> Self {
        Self {
            t5: Toplam::new(),
            t3: Toplam::new(),
            ab5: Ab5::new(),
            ab3: Ab3::new(),
        }
    }
}

/// Test: sıfırdan farklıysa her çağrıda çalışma alanı bu bayt desenine zehirlenir.
#[cfg(all(test, feature = "std"))]
pub(crate) static SGR_ARA_ZEHIR: core::sync::atomic::AtomicU8 =
    core::sync::atomic::AtomicU8::new(0);

#[cfg(all(test, feature = "std"))]
impl SgrAra {
    fn zehirle(&mut self, z: u8) {
        let (z16, z32) = (i16::from_ne_bytes([z; 2]), i32::from_ne_bytes([z; 4]));
        let (a, b) = (&mut self.ab5, &mut self.ab3);
        let s16 = (self.t5.s.iter_mut().chain(&mut self.t3.s))
            .chain(a.k.x.iter_mut().chain([&mut a.ham.x]))
            .chain(
                b.yan
                    .x
                    .iter_mut()
                    .chain(&mut b.orta.x)
                    .chain([&mut b.ham.x]),
            );
        let s32 = (self.t5.q.iter_mut().chain(&mut self.t3.q))
            .chain(a.k.b.iter_mut().chain([&mut a.ham.b]))
            .chain(
                b.yan
                    .b
                    .iter_mut()
                    .chain(&mut b.orta.b)
                    .chain([&mut b.ham.b]),
            );
        s16.for_each(|r| r.fill(z16));
        s32.for_each(|r| r.fill(z32));
    }
}

#[cfg(feature = "std")]
std::thread_local! {
    static SGR_ARA: core::cell::RefCell<SgrAra> =
        const { core::cell::RefCell::new(SgrAra::new()) };
}

/// Çalışma alanını ödünç verir (`std`: iş parçacığı yerel, kirli); 16 bpc SSSE3 gövdesi de bu
/// alanı kullanır.
#[cfg(feature = "std")]
#[inline]
pub(super) fn sgr_ara_ile(f: impl FnOnce(&mut SgrAra)) {
    SGR_ARA.with_borrow_mut(|a| {
        #[cfg(test)]
        {
            let z = SGR_ARA_ZEHIR.load(core::sync::atomic::Ordering::Relaxed);
            if z != 0 {
                a.zehirle(z);
            }
        }
        f(a);
    });
}

/// Kare toplamı terimi: `a² + b²`, `punpck` sırasında iki yarı.
#[target_feature(enable = "avx2")]
#[inline]
fn kare2(a: __m256i, b: __m256i) -> (__m256i, __m256i) {
    let (lo, hi) = (_mm256_unpacklo_epi16(a, b), _mm256_unpackhi_epi16(a, b));
    (_mm256_madd_epi16(lo, lo), _mm256_madd_epi16(hi, hi))
}

/// Yatay toplamın çıktı satırları (`s`, `q`; bkz. [`Toplam`]).
type YatayCikti<'a> = Option<(&'a mut [i16; BUF_STRIDE], &'a mut [i32; BUF_STRIDE])>;

/// Bir satırın yatay 3'lü ve / ya da 5'li kutu toplamları ve kare toplamları; `w + 2` sütun,
/// 16'şar. Sütun `j`'nin 5'li penceresi `pad[j .. j + 5]`, 3'lüsü ortadaki üçtür. Çağıranlar
/// istenmeyen çıktıyı sabit `None` verir (satır içinde o yol kalkar).
#[target_feature(enable = "avx2")]
#[inline]
fn yatay(mut uc: YatayCikti<'_>, mut bes: YatayCikti<'_>, pad: &[i16; PAD_CAP], w: usize) {
    let z = _mm256_setzero_si256();
    for j in (0..w + 2).step_by(16) {
        let t = |k: usize| mem::load_i16x16(mem::chunk::<i16, 16>(pad, j + k));
        let (t1, t2, t3) = (t(1), t(2), t(3));
        let s = _mm256_add_epi16(_mm256_add_epi16(t1, t2), t3);
        let (a, b) = (kare2(t1, t3), kare2(t2, z));
        let q = (_mm256_add_epi32(a.0, b.0), _mm256_add_epi32(a.1, b.1));
        if let Some((s3, q3)) = uc.as_mut().map(|(s, q)| (&mut s[..], &mut q[..])) {
            mem::store_i16x16(mem::chunk_mut::<i16, 16>(s3, j), s);
            mem::store_i32x8(mem::chunk_mut::<i32, 8>(q3, j), q.0);
            mem::store_i32x8(mem::chunk_mut::<i32, 8>(q3, j + 8), q.1);
        }
        if let Some((s5, q5)) = bes.as_mut().map(|(s, q)| (&mut s[..], &mut q[..])) {
            let (t0, t4) = (t(0), t(4));
            let s = _mm256_add_epi16(_mm256_add_epi16(s, t0), t4);
            let a = kare2(t0, t4);
            mem::store_i16x16(mem::chunk_mut::<i16, 16>(s5, j), s);
            mem::store_i32x8(mem::chunk_mut::<i32, 8>(q5, j), _mm256_add_epi32(q.0, a.0));
            mem::store_i32x8(
                mem::chunk_mut::<i32, 8>(q5, j + 8),
                _mm256_add_epi32(q.1, a.1),
            );
        }
    }
}

/// `N` satırlık dikey toplam ve a/b satırı (dav1d `sgr_calc_row_ab`; `ALAN = N²`):
/// `x = X_BY_X[…]` ([`x_by_x8`]), `b = (x · Σ · one_by_x + 2¹¹ + 2¹⁵) >> 12`. `2¹⁵` terimi her
/// `b`'ye 8 ekler; ağırlık toplamı 32 (iki / üç satır) ya da 16 (tek satır) olan komşu
/// toplamında bitiş kaydırmasının yuvarlama sabitini (2⁸ / 2⁷) verir.
#[target_feature(enable = "avx2")]
#[inline]
fn dikey<const BPC: u32, const N: usize, const ALAN: i32>(
    t: &Toplam<N>,
    sp: &[usize; N],
    ham: &mut Ham,
    w: usize,
    s: u32,
) {
    const { assert!(N == 3 || N == 5) };
    let z = _mm256_setzero_si256();
    let bir = _mm256_set1_epi16(1);
    let vs = _mm256_set1_epi32(s as i32);
    let vob = _mm256_set1_epi32(if N == 5 { 164 } else { 455 });
    let yuv = _mm256_set1_epi32((1 << 11) + (1 << 15));
    for j in (0..w + 2).step_by(16) {
        let ss = |k: usize| mem::load_i16x16(mem::chunk::<i16, 16>(&t.s[sp[k]], j));
        let qq = |k: usize, o: usize| load_i32x8(mem::chunk::<i32, 8>(&t.q[sp[k]], j + o));
        let (mut q0, mut q1) = (qq(0, 0), qq(0, 8));
        for k in 1..N {
            q0 = _mm256_add_epi32(q0, qq(k, 0));
            q1 = _mm256_add_epi32(q1, qq(k, 8));
        }
        // Σ (`punpck` sırasında 32 bit) ve 8 bit ölçeğine yuvarlanmış `b`, `a`.
        let (r0, r1, b0, b1, a0, a1) = if BPC == 12 {
            // Σ ≤ 25 · 4095 16 bite sığmaz: satır çiftleri `pmaddwd(·, 1)` ile toplanır.
            let cift = |a: __m256i, b: __m256i| {
                (
                    _mm256_madd_epi16(_mm256_unpacklo_epi16(a, b), bir),
                    _mm256_madd_epi16(_mm256_unpackhi_epi16(a, b), bir),
                )
            };
            let (mut r0, mut r1) = cift(ss(0), ss(1));
            let (c0, c1) = cift(ss(2), if N == 5 { ss(3) } else { z });
            (r0, r1) = (_mm256_add_epi32(r0, c0), _mm256_add_epi32(r1, c1));
            if N == 5 {
                let (c0, c1) = cift(ss(4), z);
                (r0, r1) = (_mm256_add_epi32(r0, c0), _mm256_add_epi32(r1, c1));
            }
            let (yb, ya) = (_mm256_set1_epi32(8), _mm256_set1_epi32(128));
            (
                r0,
                r1,
                _mm256_srli_epi32::<4>(_mm256_add_epi32(r0, yb)),
                _mm256_srli_epi32::<4>(_mm256_add_epi32(r1, yb)),
                _mm256_srli_epi32::<8>(_mm256_add_epi32(q0, ya)),
                _mm256_srli_epi32::<8>(_mm256_add_epi32(q1, ya)),
            )
        } else {
            // Σ ≤ 25 · 1023.
            let mut r = ss(0);
            for k in 1..N {
                r = _mm256_add_epi16(r, ss(k));
            }
            let b = _mm256_srli_epi16::<2>(_mm256_add_epi16(r, _mm256_set1_epi16(2)));
            let ya = _mm256_set1_epi32(8);
            (
                _mm256_unpacklo_epi16(r, z),
                _mm256_unpackhi_epi16(r, z),
                _mm256_unpacklo_epi16(b, z),
                _mm256_unpackhi_epi16(b, z),
                _mm256_srli_epi32::<4>(_mm256_add_epi32(q0, ya)),
                _mm256_srli_epi32::<4>(_mm256_add_epi32(q1, ya)),
            )
        };
        // `b ≤ 6399`: dword'ün üst yarısı sıfır, `pmaddwd(b, b) = b²`.
        let x0 = x_by_x8::<ALAN>(a0, _mm256_madd_epi16(b0, b0), vs);
        let x1 = x_by_x8::<ALAN>(a1, _mm256_madd_epi16(b1, b1), vs);
        // `x · Σ · one_by_x + 2¹¹ + 2¹⁵ < 2³²` (işaretsiz): kaydırma mantıksaldır.
        let olcek = |x: __m256i, r: __m256i| {
            let t = _mm256_mullo_epi32(_mm256_mullo_epi32(x, r), vob);
            _mm256_srli_epi32::<12>(_mm256_add_epi32(t, yuv))
        };
        let (t0, t1) = (olcek(x0, r0), olcek(x1, r1));
        // `packssdw` doğal sütun sırasını verir; `b` şerit değişimiyle.
        mem::store_i16x16(
            mem::chunk_mut::<i16, 16>(&mut ham.x, j),
            _mm256_packs_epi32(x0, x1),
        );
        mem::store_i32x8(
            mem::chunk_mut::<i32, 8>(&mut ham.b, j),
            _mm256_permute2x128_si256::<0x20>(t0, t1),
        );
        mem::store_i32x8(
            mem::chunk_mut::<i32, 8>(&mut ham.b, j + 8),
            _mm256_permute2x128_si256::<0x31>(t0, t1),
        );
    }
}

/// `5·sol + 6·orta + 5·sağ` (16 ya da 32 bit komutlarıyla).
macro_rules! k565 {
    ($add:ident, $sll:ident, $l:expr, $m:expr, $r:expr) => {{
        let m = $m;
        let c = $add($add($l, m), $r);
        $add($add($sll::<2>(c), c), m)
    }};
}

/// `(4·(sol + orta + sağ), 3·sol + 4·orta + 3·sağ)`.
macro_rules! k444_343 {
    ($add:ident, $sub:ident, $sll:ident, $l:expr, $m:expr, $r:expr) => {{
        let m = $m;
        let c = $add($add($l, m), $r);
        let dort = $sll::<2>(c);
        (dort, $add($sub(dort, c), m))
    }};
}

/// 16 sütunluk komşu toplamını halka satırına yazar; `b` (doğal sıra) `punpck` sırasına çevrilir.
#[target_feature(enable = "avx2")]
#[inline]
fn komsu_yaz<const N: usize>(
    k: &mut Komsu<N>,
    yuva: usize,
    i: usize,
    x: __m256i,
    b: (__m256i, __m256i),
) {
    mem::store_i16x16(mem::chunk_mut::<i16, 16>(&mut k.x[yuva], i), x);
    mem::store_i32x8(
        mem::chunk_mut::<i32, 8>(&mut k.b[yuva], i),
        _mm256_permute2x128_si256::<0x20>(b.0, b.1),
    );
    mem::store_i32x8(
        mem::chunk_mut::<i32, 8>(&mut k.b[yuva], i + 8),
        _mm256_permute2x128_si256::<0x31>(b.0, b.1),
    );
}

/// Ham satırdan 5×5 komşu toplamları (`w` sütun).
#[target_feature(enable = "avx2")]
#[inline]
fn komsu5(ham: &Ham, k: &mut Komsu<2>, yuva: usize, w: usize) {
    for i in (0..w).step_by(16) {
        let x = |o: usize| mem::load_i16x16(mem::chunk::<i16, 16>(&ham.x, i + o));
        let b = |o: usize| load_i32x8(mem::chunk::<i32, 8>(&ham.b, i + o));
        let kx = k565!(_mm256_add_epi16, _mm256_slli_epi16, x(0), x(1), x(2));
        let b0 = k565!(_mm256_add_epi32, _mm256_slli_epi32, b(0), b(1), b(2));
        let b1 = k565!(_mm256_add_epi32, _mm256_slli_epi32, b(8), b(9), b(10));
        komsu_yaz(k, yuva, i, kx, (b0, b1));
    }
}

/// Ham satırdan 3×3 komşu toplamları (`w` sütun): orta satır ve üst / alt satır ağırlıkları.
#[target_feature(enable = "avx2")]
#[inline]
fn komsu3(ab: &mut Ab3, yuva: usize, w: usize) {
    let ham = &ab.ham;
    for i in (0..w).step_by(16) {
        let x = |o: usize| mem::load_i16x16(mem::chunk::<i16, 16>(&ham.x, i + o));
        let b = |o: usize| load_i32x8(mem::chunk::<i32, 8>(&ham.b, i + o));
        macro_rules! k32 {
            ($o:expr) => {
                k444_343!(
                    _mm256_add_epi32,
                    _mm256_sub_epi32,
                    _mm256_slli_epi32,
                    b($o),
                    b($o + 1),
                    b($o + 2)
                )
            };
        }
        let (xo, xy) = k444_343!(
            _mm256_add_epi16,
            _mm256_sub_epi16,
            _mm256_slli_epi16,
            x(0),
            x(1),
            x(2)
        );
        let ((bo0, by0), (bo1, by1)) = (k32!(0), k32!(8));
        komsu_yaz(&mut ab.orta, yuva, i, xo, (bo0, bo1));
        komsu_yaz(&mut ab.yan, yuva, i, xy, (by0, by1));
    }
}

/// 3×3 halkasına yeni a/b satırı (`out` yuvası); toplam halkası bir satır ilerler.
#[target_feature(enable = "avx2")]
#[inline]
fn box3_vert_avx2<const BPC: u32>(
    sums: &Toplam<3>,
    sp: &mut [usize; 3],
    ab: &mut Ab3,
    out: usize,
    w: usize,
    s: u32,
) {
    dikey::<BPC, 3, 9>(sums, sp, &mut ab.ham, w, s);
    komsu3(ab, out, w);
    sp.rotate_left(1);
}

/// 5×5 halkasına yeni a/b satırı (`out` yuvası); toplam halkası iki satır ilerler.
#[target_feature(enable = "avx2")]
#[inline]
fn box5_vert_avx2<const BPC: u32>(
    sums: &Toplam<5>,
    sp: &mut [usize; 5],
    ab: &mut Ab5,
    out: usize,
    w: usize,
    s: u32,
) {
    dikey::<BPC, 5, 25>(sums, sp, &mut ab.ham, w, s);
    komsu5(&ab.ham, &mut ab.k, out, w);
    sp.rotate_left(2);
}

/// `src[at..]`'ten ilk `min(n, 16)` piksel; `n < 16` ise kalanı sıfırdır ve okunmaz.
#[target_feature(enable = "avx2")]
#[inline]
fn yukle_px(src: &[u8], at: usize, n: usize) -> __m256i {
    if n >= 16 {
        return mem::load_u8x32(mem::chunk::<u8, 32>(src, at));
    }
    let mut t = [0u8; 32];
    t[..2 * n].copy_from_slice(&src[at..at + 2 * n]);
    mem::load_u8x32(&t)
}

/// `(b − x · px) >> SH`, `punpck` sırasında iki yarı (`x ≤ 32 · 255`, `px ≤ 4095`).
#[target_feature(enable = "avx2")]
#[inline]
fn sapma<const SH: i32>(px: __m256i, x: __m256i, b: (__m256i, __m256i)) -> (__m256i, __m256i) {
    let (dus, yuk) = (_mm256_mullo_epi16(x, px), _mm256_mulhi_epu16(x, px));
    (
        _mm256_srai_epi32::<SH>(_mm256_sub_epi32(b.0, _mm256_unpacklo_epi16(dus, yuk))),
        _mm256_srai_epi32::<SH>(_mm256_sub_epi32(b.1, _mm256_unpackhi_epi16(dus, yuk))),
    )
}

/// Çıktı ağırlıkları. `dar`: 10 bitte sapmalar (`|t| ≤ 16 320`) ve ağırlıklar 16 bit yola sığar;
/// 12 bitte sapma 16 bite sığmaz.
#[derive(Clone, Copy)]
struct Agirlik {
    dar: bool,
    w0: i32,
    w1: i32,
}

impl Agirlik {
    fn yeni<const BPC: u32>(w0: i32, w1: i32) -> Self {
        Self {
            dar: BPC == 10 && w0.unsigned_abs() < 2048 && w1.unsigned_abs() < 2048,
            w0,
            w1,
        }
    }
}

/// `px + ((t · w + 2¹⁰) >> 11)`, `[0, 2^BPC)`'ye kırpılır.
#[target_feature(enable = "avx2")]
#[inline]
fn ekle1<const BPC: u32>(px: __m256i, t: (__m256i, __m256i), a: Agirlik) -> __m256i {
    let d = if a.dar {
        // `pmulhrsw(t, 16w) = (t · 16w + 2¹⁴) >> 15`.
        _mm256_mulhrs_epi16(
            _mm256_packs_epi32(t.0, t.1),
            _mm256_set1_epi16((a.w0 << 4) as i16),
        )
    } else {
        let (vw, yuv) = (_mm256_set1_epi32(a.w0), _mm256_set1_epi32(1 << 10));
        let f = |t| _mm256_srai_epi32::<11>(_mm256_add_epi32(_mm256_mullo_epi32(t, vw), yuv));
        _mm256_packs_epi32(f(t.0), f(t.1))
    };
    kirp::<BPC>(_mm256_adds_epi16(px, d))
}

/// `px + ((t5 · w0 + t3 · w1 + 2¹⁰) >> 11)`, `[0, 2^BPC)`'ye kırpılır.
#[target_feature(enable = "avx2")]
#[inline]
fn ekle2<const BPC: u32>(
    px: __m256i,
    t5: (__m256i, __m256i),
    t3: (__m256i, __m256i),
    a: Agirlik,
) -> __m256i {
    let yuv = _mm256_set1_epi32(1 << 10);
    let son = |v| _mm256_srai_epi32::<11>(_mm256_add_epi32(v, yuv));
    let (d0, d1) = if a.dar {
        // Sapmalar 16 bite sığar: dword'ün iki yarısı `(t5, t3)`, tek `pmaddwd`.
        let vw = _mm256_set1_epi32((a.w1 << 16) | (a.w0 & 0xffff));
        let f = |x, y| {
            let c = _mm256_blend_epi16::<0xaa>(x, _mm256_slli_epi32::<16>(y));
            _mm256_madd_epi16(c, vw)
        };
        (f(t5.0, t3.0), f(t5.1, t3.1))
    } else {
        let (vw0, vw1) = (_mm256_set1_epi32(a.w0), _mm256_set1_epi32(a.w1));
        let f = |x, y| _mm256_add_epi32(_mm256_mullo_epi32(x, vw0), _mm256_mullo_epi32(y, vw1));
        (f(t5.0, t3.0), f(t5.1, t3.1))
    };
    let d = _mm256_packs_epi32(son(d0), son(d1));
    kirp::<BPC>(_mm256_adds_epi16(px, d))
}

#[target_feature(enable = "avx2")]
#[inline]
fn kirp<const BPC: u32>(v: __m256i) -> __m256i {
    _mm256_min_epi16(
        _mm256_max_epi16(v, _mm256_setzero_si256()),
        _mm256_set1_epi16((1 << BPC) - 1),
    )
}

/// Halka satırlarından toplam: `x` ve `b` yarıları (`i` = 16 sütunluk parça).
macro_rules! halka {
    ($i:expr, $k0:expr, $y0:expr $(, $k:expr, $y:expr)*) => {{
        let i: usize = $i;
        #[allow(unused_mut)]
        let mut x = mem::load_i16x16(mem::chunk::<i16, 16>(&$k0.x[$y0], i));
        #[allow(unused_mut)]
        let mut b0 = load_i32x8(mem::chunk::<i32, 8>(&$k0.b[$y0], i));
        #[allow(unused_mut)]
        let mut b1 = load_i32x8(mem::chunk::<i32, 8>(&$k0.b[$y0], i + 8));
        $(
            x = _mm256_add_epi16(x, mem::load_i16x16(mem::chunk::<i16, 16>(&$k.x[$y], i)));
            b0 = _mm256_add_epi32(b0, load_i32x8(mem::chunk::<i32, 8>(&$k.b[$y], i)));
            b1 = _mm256_add_epi32(b1, load_i32x8(mem::chunk::<i32, 8>(&$k.b[$y], i + 8)));
        )*
        (x, (b0, b1))
    }};
}

/// 3×3 çıktı satırı.
#[target_feature(enable = "avx2")]
#[inline]
fn finish1_avx2<const BPC: u32>(
    dst: &mut [u8],
    c: &Ctx<'_>,
    dst_row: &mut usize,
    ab: &Ab3,
    ap: &mut [usize; 3],
    w1: i32,
) {
    let a = Agirlik::yeni::<BPC>(w1, 0);
    let satir = *dst_row * c.stride;
    for i in (0..c.w).step_by(16) {
        let (at, n) = (satir + 2 * i, c.w - i);
        let px = yukle_px(dst, at, n);
        let (x, b) = halka!(i, ab.yan, ap[0], ab.orta, ap[1], ab.yan, ap[2]);
        sakla_px(dst, at, ekle1::<BPC>(px, sapma::<9>(px, x, b), a), n);
    }
    *dst_row += 1;
    ap.rotate_left(1);
}

/// 5×5 çıktı satırları: çift satır iki halka satırından, tek satır (`h > 1`) yenisinden.
#[target_feature(enable = "avx2")]
#[inline]
fn finish2_avx2<const BPC: u32>(
    dst: &mut [u8],
    c: &Ctx<'_>,
    dst_row: &mut usize,
    ab: &Ab5,
    ap: &mut [usize; 2],
    h: usize,
    w0: i32,
) {
    let a = Agirlik::yeni::<BPC>(w0, 0);
    let satir = *dst_row * c.stride;
    for i in (0..c.w).step_by(16) {
        let (at, n) = (satir + 2 * i, c.w - i);
        let px = yukle_px(dst, at, n);
        let (x, b) = halka!(i, ab.k, ap[0], ab.k, ap[1]);
        sakla_px(dst, at, ekle1::<BPC>(px, sapma::<9>(px, x, b), a), n);
        if h > 1 {
            let at = at + c.stride;
            let px = yukle_px(dst, at, n);
            let (x, b) = halka!(i, ab.k, ap[1]);
            sakla_px(dst, at, ekle1::<BPC>(px, sapma::<8>(px, x, b), a), n);
        }
    }
    *dst_row += h;
    ap.rotate_left(1);
}

/// Karma süzgecin çıktı satırları (5×5 ve 3×3 sapmalarının ağırlıklı toplamı).
#[target_feature(enable = "avx2")]
#[inline]
fn finish_mix_avx2<const BPC: u32>(
    dst: &mut [u8],
    c: &Ctx<'_>,
    dst_row: &mut usize,
    ab5: &Ab5,
    ap5: &mut [usize; 2],
    ab3: &Ab3,
    ap3: &mut [usize; 4],
    h: usize,
    w0: i32,
    w1: i32,
) {
    let a = Agirlik::yeni::<BPC>(w0, w1);
    let satir = *dst_row * c.stride;
    for i in (0..c.w).step_by(16) {
        let (at, n) = (satir + 2 * i, c.w - i);
        let px = yukle_px(dst, at, n);
        let (x, b) = halka!(i, ab5.k, ap5[0], ab5.k, ap5[1]);
        let t5 = sapma::<9>(px, x, b);
        let (x, b) = halka!(i, ab3.yan, ap3[0], ab3.orta, ap3[1], ab3.yan, ap3[2]);
        let t3 = sapma::<9>(px, x, b);
        sakla_px(dst, at, ekle2::<BPC>(px, t5, t3, a), n);
        if h > 1 {
            let at = at + c.stride;
            let px = yukle_px(dst, at, n);
            let (x, b) = halka!(i, ab5.k, ap5[1]);
            let t5 = sapma::<8>(px, x, b);
            let (x, b) = halka!(i, ab3.yan, ap3[1], ab3.orta, ap3[2], ab3.yan, ap3[3]);
            let t3 = sapma::<9>(px, x, b);
            sakla_px(dst, at, ekle2::<BPC>(px, t5, t3, a), n);
        }
    }
    *dst_row += h;
    ap5.rotate_left(1);
    ap3.rotate_left(1);
}

#[target_feature(enable = "avx2")]
fn sgr_3x3_16bpc_avx2_giris<const BPC: u32>(
    dst: &mut [u8],
    c: &Ctx<'_>,
    h: usize,
    s1: u32,
    w1: i32,
) {
    #[cfg(feature = "std")]
    sgr_ara_ile(|ara| {
        sgr_3x3_16bpc_avx2_govde::<BPC>(dst, c, h, s1, w1, &mut ara.t3, &mut ara.ab3)
    });
    #[cfg(not(feature = "std"))]
    sgr_3x3_16bpc_avx2_govde::<BPC>(dst, c, h, s1, w1, &mut Toplam::new(), &mut Ab3::new());
}

/// [`sgr_3x3_16bpc_avx2_giris`] gövdesi; satır tamponları dışarıdan gelir (`SgrAra`).
#[target_feature(enable = "avx2")]
fn sgr_3x3_16bpc_avx2_govde<const BPC: u32>(
    dst: &mut [u8],
    c: &Ctx<'_>,
    h: usize,
    s1: u32,
    w1: i32,
    sums: &mut Toplam<3>,
    ab: &mut Ab3,
) {
    enum Kuyruk {
        Bitti,
        Vert2,
        Vert1,
    }
    let w = c.w;
    let mut pad = [0i16; PAD_CAP];
    let mut sp: [usize; 3];
    let mut ap = [0usize, 1, 2];
    let mut h = h;
    let mut sr = 0usize;
    let mut dr = 0usize;

    let mut row_h = |sums: &mut Toplam<3>, dst: &[u8], row: RowRef, r: usize| {
        c.stage_row(dst, row, 2, &mut pad);
        yatay(Some((&mut sums.s[r], &mut sums.q[r])), None, &pad, w);
    };

    let kuyruk = 'akis: {
        if c.edges.contains(LrEdgeFlags::HAVE_TOP) {
            sp = [0, 1, 2];
            row_h(sums, dst, RowRef::Lpf(0), 0);
            row_h(sums, dst, RowRef::Lpf(1), 1);
            row_h(sums, dst, RowRef::Main(sr), sp[2]);
            box3_vert_avx2::<BPC>(sums, &mut sp, ab, ap[2], w, s1);
            sr += 1;
            ap.rotate_left(1);
            h -= 1;
            if h == 0 {
                break 'akis Kuyruk::Vert1;
            }
            row_h(sums, dst, RowRef::Main(sr), sp[2]);
            box3_vert_avx2::<BPC>(sums, &mut sp, ab, ap[2], w, s1);
            sr += 1;
            ap.rotate_left(1);
            h -= 1;
            if h == 0 {
                break 'akis Kuyruk::Vert2;
            }
        } else {
            sp = [0, 0, 0];
            row_h(sums, dst, RowRef::Main(sr), 0);
            sr += 1;
            box3_vert_avx2::<BPC>(sums, &mut sp, ab, ap[2], w, s1);
            ap.rotate_left(1);
            h -= 1;
            if h == 0 {
                break 'akis Kuyruk::Vert1;
            }
            sp[2] = 1;
            row_h(sums, dst, RowRef::Main(sr), sp[2]);
            box3_vert_avx2::<BPC>(sums, &mut sp, ab, ap[2], w, s1);
            sr += 1;
            ap.rotate_left(1);
            h -= 1;
            if h == 0 {
                break 'akis Kuyruk::Vert2;
            }
            sp[2] = 2;
        }

        loop {
            row_h(sums, dst, RowRef::Main(sr), sp[2]);
            box3_vert_avx2::<BPC>(sums, &mut sp, ab, ap[2], w, s1);
            sr += 1;
            finish1_avx2::<BPC>(dst, c, &mut dr, ab, &mut ap, w1);
            h -= 1;
            if h == 0 {
                break;
            }
        }

        if !c.edges.contains(LrEdgeFlags::HAVE_BOTTOM) {
            break 'akis Kuyruk::Vert2;
        }
        row_h(sums, dst, RowRef::Lpf(6), sp[2]);
        box3_vert_avx2::<BPC>(sums, &mut sp, ab, ap[2], w, s1);
        finish1_avx2::<BPC>(dst, c, &mut dr, ab, &mut ap, w1);
        row_h(sums, dst, RowRef::Lpf(7), sp[2]);
        box3_vert_avx2::<BPC>(sums, &mut sp, ab, ap[2], w, s1);
        finish1_avx2::<BPC>(dst, c, &mut dr, ab, &mut ap, w1);
        Kuyruk::Bitti
    };

    match kuyruk {
        Kuyruk::Bitti => return,
        Kuyruk::Vert2 => {
            sp[2] = sp[1];
            box3_vert_avx2::<BPC>(sums, &mut sp, ab, ap[2], w, s1);
            finish1_avx2::<BPC>(dst, c, &mut dr, ab, &mut ap, w1);
        }
        Kuyruk::Vert1 => {
            sp[2] = sp[1];
            box3_vert_avx2::<BPC>(sums, &mut sp, ab, ap[2], w, s1);
            ap.rotate_left(1);
        }
    }
    sp[2] = sp[1];
    box3_vert_avx2::<BPC>(sums, &mut sp, ab, ap[2], w, s1);
    finish1_avx2::<BPC>(dst, c, &mut dr, ab, &mut ap, w1);
}

#[target_feature(enable = "avx2")]
fn sgr_5x5_16bpc_avx2_giris<const BPC: u32>(
    dst: &mut [u8],
    c: &Ctx<'_>,
    h: usize,
    s0: u32,
    w0: i32,
) {
    #[cfg(feature = "std")]
    sgr_ara_ile(|ara| {
        sgr_5x5_16bpc_avx2_govde::<BPC>(dst, c, h, s0, w0, &mut ara.t5, &mut ara.ab5)
    });
    #[cfg(not(feature = "std"))]
    sgr_5x5_16bpc_avx2_govde::<BPC>(dst, c, h, s0, w0, &mut Toplam::new(), &mut Ab5::new());
}

/// [`sgr_5x5_16bpc_avx2_giris`] gövdesi; satır tamponları dışarıdan gelir (`SgrAra`).
#[target_feature(enable = "avx2")]
fn sgr_5x5_16bpc_avx2_govde<const BPC: u32>(
    dst: &mut [u8],
    c: &Ctx<'_>,
    h: usize,
    s0: u32,
    w0: i32,
    sums: &mut Toplam<5>,
    ab: &mut Ab5,
) {
    enum Kuyruk {
        Output2,
        Vert2,
        Odd,
        Vert1,
    }
    let w = c.w;
    let mut pad = [0i16; PAD_CAP];
    let mut sp: [usize; 5];
    let mut ap = [0usize, 1];
    let mut h = h;
    let mut sr = 0usize;
    let mut dr = 0usize;

    let mut row_h = |sums: &mut Toplam<5>, dst: &[u8], row: RowRef, r: usize| {
        c.stage_row(dst, row, 3, &mut pad);
        yatay(None, Some((&mut sums.s[r], &mut sums.q[r])), &pad, w);
    };

    let kuyruk = 'akis: {
        if c.edges.contains(LrEdgeFlags::HAVE_TOP) {
            sp = [0, 0, 1, 2, 3];
            row_h(sums, dst, RowRef::Lpf(0), 0);
            row_h(sums, dst, RowRef::Lpf(1), 1);
            row_h(sums, dst, RowRef::Main(sr), 2);
            sr += 1;
            h -= 1;
            if h == 0 {
                break 'akis Kuyruk::Vert1;
            }
            row_h(sums, dst, RowRef::Main(sr), 3);
            sr += 1;
            box5_vert_avx2::<BPC>(sums, &mut sp, ab, ap[1], w, s0);
            ap.rotate_left(1);
            h -= 1;
            if h == 0 {
                break 'akis Kuyruk::Vert2;
            }
            sp[3] = 4;
        } else {
            sp = [0; 5];
            row_h(sums, dst, RowRef::Main(sr), 0);
            sr += 1;
            h -= 1;
            if h == 0 {
                break 'akis Kuyruk::Vert1;
            }
            sp[4] = 1;
            row_h(sums, dst, RowRef::Main(sr), 1);
            sr += 1;
            box5_vert_avx2::<BPC>(sums, &mut sp, ab, ap[1], w, s0);
            ap.rotate_left(1);
            h -= 1;
            if h == 0 {
                break 'akis Kuyruk::Vert2;
            }
            sp[3] = 2;
            sp[4] = 3;
            row_h(sums, dst, RowRef::Main(sr), 2);
            sr += 1;
            h -= 1;
            if h == 0 {
                break 'akis Kuyruk::Odd;
            }
            row_h(sums, dst, RowRef::Main(sr), 3);
            sr += 1;
            box5_vert_avx2::<BPC>(sums, &mut sp, ab, ap[1], w, s0);
            finish2_avx2::<BPC>(dst, c, &mut dr, ab, &mut ap, 2, w0);
            h -= 1;
            if h == 0 {
                break 'akis Kuyruk::Vert2;
            }
            sp[3] = 4;
        }

        loop {
            row_h(sums, dst, RowRef::Main(sr), sp[3]);
            sr += 1;
            h -= 1;
            if h == 0 {
                break 'akis Kuyruk::Odd;
            }
            row_h(sums, dst, RowRef::Main(sr), sp[4]);
            sr += 1;
            box5_vert_avx2::<BPC>(sums, &mut sp, ab, ap[1], w, s0);
            finish2_avx2::<BPC>(dst, c, &mut dr, ab, &mut ap, 2, w0);
            h -= 1;
            if h == 0 {
                break;
            }
        }

        if !c.edges.contains(LrEdgeFlags::HAVE_BOTTOM) {
            break 'akis Kuyruk::Vert2;
        }
        row_h(sums, dst, RowRef::Lpf(6), sp[3]);
        row_h(sums, dst, RowRef::Lpf(7), sp[4]);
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
            box5_vert_avx2::<BPC>(sums, &mut sp, ab, ap[1], w, s0);
            finish2_avx2::<BPC>(dst, c, &mut dr, ab, &mut ap, 2, w0);
            true
        }
        Kuyruk::Vert1 => {
            sp[4] = sp[3];
            box5_vert_avx2::<BPC>(sums, &mut sp, ab, ap[1], w, s0);
            ap.rotate_left(1);
            true
        }
    };
    if output_1 {
        sp[3] = sp[2];
        sp[4] = sp[2];
        box5_vert_avx2::<BPC>(sums, &mut sp, ab, ap[1], w, s0);
        finish2_avx2::<BPC>(dst, c, &mut dr, ab, &mut ap, 1, w0);
    } else {
        box5_vert_avx2::<BPC>(sums, &mut sp, ab, ap[1], w, s0);
        finish2_avx2::<BPC>(dst, c, &mut dr, ab, &mut ap, 2, w0);
    }
}

#[target_feature(enable = "avx2")]
fn sgr_mix_16bpc_avx2_giris<const BPC: u32>(
    dst: &mut [u8],
    c: &Ctx<'_>,
    h: usize,
    s0: u32,
    s1: u32,
    w0: i32,
    w1: i32,
) {
    #[cfg(feature = "std")]
    sgr_ara_ile(|ara| {
        sgr_mix_16bpc_avx2_govde::<BPC>(
            dst,
            c,
            h,
            s0,
            s1,
            w0,
            w1,
            &mut ara.t5,
            &mut ara.t3,
            &mut ara.ab5,
            &mut ara.ab3,
        )
    });
    #[cfg(not(feature = "std"))]
    sgr_mix_16bpc_avx2_govde::<BPC>(
        dst,
        c,
        h,
        s0,
        s1,
        w0,
        w1,
        &mut Toplam::new(),
        &mut Toplam::new(),
        &mut Ab5::new(),
        &mut Ab3::new(),
    );
}

/// [`sgr_mix_16bpc_avx2_giris`] gövdesi; satır tamponları dışarıdan gelir (`SgrAra`).
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
fn sgr_mix_16bpc_avx2_govde<const BPC: u32>(
    dst: &mut [u8],
    c: &Ctx<'_>,
    h: usize,
    s0: u32,
    s1: u32,
    w0: i32,
    w1: i32,
    sums5: &mut Toplam<5>,
    sums3: &mut Toplam<3>,
    ab5: &mut Ab5,
    ab3: &mut Ab3,
) {
    enum Kuyruk {
        Output2,
        Vert2,
        Odd,
        Vert1,
    }
    let w = c.w;
    let mut pad = [0i16; PAD_CAP];
    let mut sp5: [usize; 5];
    let mut sp3: [usize; 3];
    let mut ap5 = [0usize, 1];
    let mut ap3 = [0usize, 1, 2, 3];
    let mut h = h;
    let mut sr = 0usize;
    let mut dr = 0usize;

    let mut row_h35 =
        |s3: &mut Toplam<3>, s5: &mut Toplam<5>, dst: &[u8], row: RowRef, r3: usize, r5: usize| {
            c.stage_row(dst, row, 3, &mut pad);
            let uc = (&mut s3.s[r3], &mut s3.q[r3]);
            yatay(Some(uc), Some((&mut s5.s[r5], &mut s5.q[r5])), &pad, w);
        };

    let kuyruk = 'akis: {
        if c.edges.contains(LrEdgeFlags::HAVE_TOP) {
            sp5 = [0, 0, 1, 2, 3];
            sp3 = [0, 1, 2];
            row_h35(sums3, sums5, dst, RowRef::Lpf(0), 0, 0);
            row_h35(sums3, sums5, dst, RowRef::Lpf(1), 1, 1);
            row_h35(sums3, sums5, dst, RowRef::Main(sr), 2, 2);
            sr += 1;
            box3_vert_avx2::<BPC>(sums3, &mut sp3, ab3, ap3[3], w, s1);
            ap3.rotate_left(1);
            h -= 1;
            if h == 0 {
                break 'akis Kuyruk::Vert1;
            }
            row_h35(sums3, sums5, dst, RowRef::Main(sr), sp3[2], 3);
            sr += 1;
            box5_vert_avx2::<BPC>(sums5, &mut sp5, ab5, ap5[1], w, s0);
            ap5.rotate_left(1);
            box3_vert_avx2::<BPC>(sums3, &mut sp3, ab3, ap3[3], w, s1);
            ap3.rotate_left(1);
            h -= 1;
            if h == 0 {
                break 'akis Kuyruk::Vert2;
            }
            sp5[3] = 4;
        } else {
            sp5 = [0; 5];
            sp3 = [0; 3];
            row_h35(sums3, sums5, dst, RowRef::Main(sr), 0, 0);
            sr += 1;
            box3_vert_avx2::<BPC>(sums3, &mut sp3, ab3, ap3[3], w, s1);
            ap3.rotate_left(1);
            h -= 1;
            if h == 0 {
                break 'akis Kuyruk::Vert1;
            }
            sp5[4] = 1;
            sp3[2] = 1;
            row_h35(sums3, sums5, dst, RowRef::Main(sr), 1, 1);
            sr += 1;
            box5_vert_avx2::<BPC>(sums5, &mut sp5, ab5, ap5[1], w, s0);
            ap5.rotate_left(1);
            box3_vert_avx2::<BPC>(sums3, &mut sp3, ab3, ap3[3], w, s1);
            ap3.rotate_left(1);
            h -= 1;
            if h == 0 {
                break 'akis Kuyruk::Vert2;
            }
            sp5[3] = 2;
            sp5[4] = 3;
            sp3[2] = 2;
            row_h35(sums3, sums5, dst, RowRef::Main(sr), 2, 2);
            sr += 1;
            box3_vert_avx2::<BPC>(sums3, &mut sp3, ab3, ap3[3], w, s1);
            ap3.rotate_left(1);
            h -= 1;
            if h == 0 {
                break 'akis Kuyruk::Odd;
            }
            row_h35(sums3, sums5, dst, RowRef::Main(sr), sp3[2], 3);
            sr += 1;
            box5_vert_avx2::<BPC>(sums5, &mut sp5, ab5, ap5[1], w, s0);
            box3_vert_avx2::<BPC>(sums3, &mut sp3, ab3, ap3[3], w, s1);
            finish_mix_avx2::<BPC>(dst, c, &mut dr, ab5, &mut ap5, ab3, &mut ap3, 2, w0, w1);
            h -= 1;
            if h == 0 {
                break 'akis Kuyruk::Vert2;
            }
            sp5[3] = 4;
        }

        loop {
            row_h35(sums3, sums5, dst, RowRef::Main(sr), sp3[2], sp5[3]);
            sr += 1;
            box3_vert_avx2::<BPC>(sums3, &mut sp3, ab3, ap3[3], w, s1);
            ap3.rotate_left(1);
            h -= 1;
            if h == 0 {
                break 'akis Kuyruk::Odd;
            }
            row_h35(sums3, sums5, dst, RowRef::Main(sr), sp3[2], sp5[4]);
            sr += 1;
            box5_vert_avx2::<BPC>(sums5, &mut sp5, ab5, ap5[1], w, s0);
            box3_vert_avx2::<BPC>(sums3, &mut sp3, ab3, ap3[3], w, s1);
            finish_mix_avx2::<BPC>(dst, c, &mut dr, ab5, &mut ap5, ab3, &mut ap3, 2, w0, w1);
            h -= 1;
            if h == 0 {
                break;
            }
        }

        if !c.edges.contains(LrEdgeFlags::HAVE_BOTTOM) {
            break 'akis Kuyruk::Vert2;
        }
        row_h35(sums3, sums5, dst, RowRef::Lpf(6), sp3[2], sp5[3]);
        box3_vert_avx2::<BPC>(sums3, &mut sp3, ab3, ap3[3], w, s1);
        ap3.rotate_left(1);
        row_h35(sums3, sums5, dst, RowRef::Lpf(7), sp3[2], sp5[4]);
        Kuyruk::Output2
    };

    let output_1 = match kuyruk {
        Kuyruk::Output2 => false,
        Kuyruk::Vert2 => {
            sp5[3] = sp5[2];
            sp5[4] = sp5[2];
            sp3[2] = sp3[1];
            box3_vert_avx2::<BPC>(sums3, &mut sp3, ab3, ap3[3], w, s1);
            ap3.rotate_left(1);
            sp3[2] = sp3[1];
            false
        }
        Kuyruk::Odd => {
            sp5[4] = sp5[3];
            sp3[2] = sp3[1];
            box5_vert_avx2::<BPC>(sums5, &mut sp5, ab5, ap5[1], w, s0);
            box3_vert_avx2::<BPC>(sums3, &mut sp3, ab3, ap3[3], w, s1);
            finish_mix_avx2::<BPC>(dst, c, &mut dr, ab5, &mut ap5, ab3, &mut ap3, 2, w0, w1);
            true
        }
        Kuyruk::Vert1 => {
            sp5[4] = sp5[3];
            sp3[2] = sp3[1];
            box5_vert_avx2::<BPC>(sums5, &mut sp5, ab5, ap5[1], w, s0);
            ap5.rotate_left(1);
            box3_vert_avx2::<BPC>(sums3, &mut sp3, ab3, ap3[3], w, s1);
            ap3.rotate_left(1);
            true
        }
    };
    if output_1 {
        sp5[3] = sp5[2];
        sp5[4] = sp5[2];
        sp3[2] = sp3[1];
        box5_vert_avx2::<BPC>(sums5, &mut sp5, ab5, ap5[1], w, s0);
        box3_vert_avx2::<BPC>(sums3, &mut sp3, ab3, ap3[3], w, s1);
        ap3.rotate_left(1);
        finish_mix_avx2::<BPC>(dst, c, &mut dr, ab5, &mut ap5, ab3, &mut ap3, 1, w0, w1);
    } else {
        box5_vert_avx2::<BPC>(sums5, &mut sp5, ab5, ap5[1], w, s0);
        box3_vert_avx2::<BPC>(sums3, &mut sp3, ab3, ap3[3], w, s1);
        finish_mix_avx2::<BPC>(dst, c, &mut dr, ab5, &mut ap5, ab3, &mut ap3, 2, w0, w1);
    }
}

#[cfg(all(test, feature = "std"))]
mod tests {
    use crate::cpu::CpuFlags;
    use crate::dsp::DspDispatch;
    use crate::dsp::lr::{LrBitDepth, LrDsp, LrEdgeFlags, LrFilterFn, LrParams};
    use crate::dsp::lr_tables::SGR_PARAMS;
    use crate::dsp::x86::lr16_ssse3;
    use core::sync::atomic::Ordering;

    fn zehirle(z: u8) {
        super::SGR_ARA_ZEHIR.store(z, Ordering::Relaxed);
        crate::dsp::scalar::lr::SGR_ARA_ZEHIR.store(z, Ordering::Relaxed);
    }

    /// 16 bit SGR çalışma alanları (AVX2, SSSE3, skaler) kirli yeniden kullanılır: her çağrıda
    /// alan farklı bayt desenlerine zehirlendiğinde 5×5 / 3×3 / karma süzgeçler 10 ve 12 bitte
    /// skalerle bit düzeyinde aynı kalır.
    #[test]
    fn sgr16_ara_kirli_tampon_zehirleme_ile_cikti_degistirmez() {
        let d = DspDispatch::select(CpuFlags::detect());
        let (Some(t2), Some(t1)) = (d.avx2_token(), d.ssse3_token()) else {
            return;
        };
        let isa: [(&str, [LrFilterFn; 3]); 2] = [
            (
                "avx2",
                [
                    super::sgr_filter_5x5_16bpc_avx2_fn(t2),
                    super::sgr_filter_3x3_16bpc_avx2_fn(t2),
                    super::sgr_filter_mix_16bpc_avx2_fn(t2),
                ],
            ),
            (
                "ssse3",
                [
                    lr16_ssse3::sgr_filter_5x5_16bpc_ssse3_fn(t1),
                    lr16_ssse3::sgr_filter_3x3_16bpc_ssse3_fn(t1),
                    lr16_ssse3::sgr_filter_mix_16bpc_ssse3_fn(t1),
                ],
            ),
        ];
        let mut x: u64 = 0x2026_1221_16b5_eed1;
        let mut rnd = move || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };
        for bd in [LrBitDepth::B10, LrBitDepth::B12] {
            let skaler = LrDsp::scalar_for(bd);
            let max = u64::from(bd.bitdepth_max()) + 1;
            for k in 0..3usize {
                for &w in &[1usize, 2, 31, 33, 97, 129, 384] {
                    for &h in &[1usize, 2, 3, 6, 17, 64] {
                        let edges = LrEdgeFlags::from_bits((rnd() & 15) as u8);
                        let reach = if k == 1 { 2 } else { 3 };
                        let rr = if edges.contains(LrEdgeFlags::HAVE_RIGHT) {
                            reach
                        } else {
                            0
                        };
                        let lr = if edges.contains(LrEdgeFlags::HAVE_LEFT) {
                            reach
                        } else {
                            0
                        };
                        let px = |n: usize, rnd: &mut dyn FnMut() -> u64| -> Vec<u8> {
                            (0..n)
                                .flat_map(|_| ((rnd() % max) as u16).to_le_bytes())
                                .collect()
                        };
                        let stride_px = w + rr + 1;
                        let orig = px((h - 1) * stride_px + w + rr, &mut rnd);
                        let left = px(h * 4, &mut rnd);
                        let lpf_stride_px = lr + 1 + w + rr + 3;
                        let lpf = px(8 * lpf_stride_px, &mut rnd);
                        let idx = match k {
                            0 => 14 + (rnd() & 1) as usize,
                            1 => 10 + (rnd() & 3) as usize,
                            _ => (rnd() % 10) as usize,
                        };
                        let (s0, s1) =
                            (u32::from(SGR_PARAMS[idx][0]), u32::from(SGR_PARAMS[idx][1]));
                        let params = LrParams::Sgr {
                            s0,
                            s1,
                            w0: if s0 != 0 { -20 } else { 0 },
                            w1: if s1 != 0 { 60 } else { 128 },
                        };
                        let kos = |f: LrFilterFn, z: u8| {
                            zehirle(z);
                            let mut a = orig.clone();
                            f(
                                &mut a,
                                stride_px * 2,
                                &left,
                                &lpf,
                                lpf_stride_px * 2,
                                lr + 1,
                                w,
                                h,
                                &params,
                                edges,
                                bd,
                            );
                            a
                        };
                        let beklenen = kos(skaler.sgr[k], 0xa5);
                        let e = edges.bits();
                        assert_eq!(
                            kos(skaler.sgr[k], 0x55),
                            beklenen,
                            "skaler sgr[{k}] {bd:?} edges={e:04b} {w}x{h}"
                        );
                        for (ad, f) in &isa {
                            for z in [0xffu8, 0x5a] {
                                assert_eq!(
                                    kos(f[k], z),
                                    beklenen,
                                    "{ad} sgr[{k}] zehir={z:#x} {bd:?} edges={e:04b} {w}x{h}"
                                );
                            }
                        }
                    }
                }
            }
        }
        zehirle(0);
    }
}
