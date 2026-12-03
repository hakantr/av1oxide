//! AVX512ICL 16-bpc (`10/12` bit) Loop Restoration (Wiener 7/5 dokunuş ve 10-bpc SGRPROJ 5×5 / 3×3 / karma)
//! çekirdekleri (`5` matris kaydı / `7` yuva adayı; P46 Adım 3 / Paket B).
//!
//! ## Kaynak eşlemesi (`dav1d` @ `99f3354`, salt-okunur)
//!
//! | Matris kaydı | Yuva | Bit derinliği | Sembol | Kaynak |
//! |---|---|---|---|---|
//! | `D02748` | `wiener[0]` | `10` + `12` | `dav1d_wiener_filter7_16bpc_avx512icl` | `src/x86/looprestoration16_avx512.asm:62-310`, `src/x86/looprestoration.h:56` |
//! | `D02754` | `wiener[1]` | `10` + `12` | `dav1d_wiener_filter5_16bpc_avx512icl` | `src/x86/looprestoration16_avx512.asm:62-310`, `src/x86/looprestoration.h:61` |
//! | `D02730` | `sgr[0]` | yalnız `10` | `dav1d_sgr_filter_5x5_16bpc_avx512icl` | `src/x86/looprestoration16_avx512.asm:315-920`, `src/x86/looprestoration.h:64` |
//! | `D02736` | `sgr[1]` | yalnız `10` | `dav1d_sgr_filter_3x3_16bpc_avx512icl` | `src/x86/looprestoration16_avx512.asm:315-920`, `src/x86/looprestoration.h:65` |
//! | `D02742` | `sgr[2]` | yalnız `10` | `dav1d_sgr_filter_mix_16bpc_avx512icl` | `src/x86/looprestoration16_avx512.asm:315-920`, `src/x86/looprestoration.h:66` |
//!
//! ## Yalıtım ve güvenlik (P34 / GUV-02 / GUV-04)
//!
//! - Bütün SIMD işlevleri `#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]`
//!   taşır; `vpgather*` / `vpscatter*` yönergesi üretilmez (`0` gather/scatter,
//!   `SLOW_GATHER` engeli yoktur).
//! - O(1) sözleşme: girişlerde [`wiener_sozlesmesi`] / [`sgr_sozlesmesi`] ve
//!   [`Avx512IclToken`] denetlenir; sözleşme dışı girdide [`wiener_skaler_devret`] /
//!   [`sgr_skaler_devret`] ile skaler gövdeye devredilir.
//! - Sınır-güvenli erişim (`0` over-read, `0` over-write): her kaynak satır yalnız
//!   sözleşmenin izin verdiği pikseller okunarak yığın üzerindeki dolgulu
//!   `[i16; 432]` tamponuna hazırlanır; çıktı yalnız `[0, w * 2)` bayt aralığına yazılır.

#![allow(unsafe_code)]
#![allow(clippy::needless_range_loop, clippy::too_many_arguments)]

use core::arch::x86_64::{
    _mm512_add_epi32, _mm512_dpwssd_epi32, _mm512_madd_epi16, _mm512_max_epi16, _mm512_min_epi16,
    _mm512_packs_epi32, _mm512_set1_epi16, _mm512_set1_epi32, _mm512_setzero_si512,
    _mm512_srai_epi32, _mm512_unpackhi_epi16, _mm512_unpacklo_epi16,
};

use crate::cpu::Avx512IclToken;
use crate::dsp::lr::{
    LrBitDepth, LrEdgeFlags, LrFilterFn, LrParams, sgr_skaler_devret, sgr_sozlesmesi,
    wiener_skaler_devret, wiener_sozlesmesi,
};
use crate::dsp::x86::lr_avx512_sgr::Sums;
use crate::dsp::x86::lr_sse2::{LrCtx, RowRef};
use crate::dsp::x86::lr16_avx512_sgr::{
    Ab16, fin_mix, fin3, fin5, h3_satir, h5_satir, h35_satir, row16, vert3, vert5,
};
use crate::dsp::x86::mem;

/// dav1d `REST_UNIT_STRIDE` (`390`) + 32'li AVX-512 adımı hizalama payı (`416`, 32'nin katı).
const REST_UNIT_STRIDE: usize = 416;
/// Dolgulu kaynak satır kapasitesi (`3 + 384 + 32 = 419`, 32'nin katına yuvarlanmış `432`).
const PAD_CAP: usize = 432;

/// `wiener[0]` (7-tap, 10/12-bpc) AVX512ICL yuva kurucusu (`D02748`).
#[must_use]
pub const fn wiener_filter7_16bpc_avx512icl_fn(_token: Avx512IclToken) -> LrFilterFn {
    wiener_filter7_16bpc_avx512icl
}

/// `wiener[1]` (5-tap, 10/12-bpc) AVX512ICL yuva kurucusu (`D02754`).
#[must_use]
pub const fn wiener_filter5_16bpc_avx512icl_fn(_token: Avx512IclToken) -> LrFilterFn {
    wiener_filter5_16bpc_avx512icl
}

/// `sgr[0]` (5×5, yalnız 10-bpc) AVX512ICL yuva kurucusu (`D02730`).
#[must_use]
pub const fn sgr_filter_5x5_16bpc_avx512icl_fn(_token: Avx512IclToken) -> LrFilterFn {
    sgr_filter_5x5_16bpc_avx512icl
}

/// `sgr[1]` (3×3, yalnız 10-bpc) AVX512ICL yuva kurucusu (`D02736`).
#[must_use]
pub const fn sgr_filter_3x3_16bpc_avx512icl_fn(_token: Avx512IclToken) -> LrFilterFn {
    sgr_filter_3x3_16bpc_avx512icl
}

/// `sgr[2]` (mix, yalnız 10-bpc) AVX512ICL yuva kurucusu (`D02742`).
#[must_use]
pub const fn sgr_filter_mix_16bpc_avx512icl_fn(_token: Avx512IclToken) -> LrFilterFn {
    sgr_filter_mix_16bpc_avx512icl
}

/// `wiener[tap_idx]` (10/12-bpc) AVX512ICL yuva kurucusu (`D02748`, `D02754`).
#[must_use]
pub const fn wiener_16bpc_avx512icl_fn(
    _token: Avx512IclToken,
    tap_idx: usize,
) -> Option<LrFilterFn> {
    match tap_idx {
        0 => Some(wiener_filter7_16bpc_avx512icl),
        1 => Some(wiener_filter5_16bpc_avx512icl),
        _ => None,
    }
}

/// `sgr[sgr_idx]` (yalnız 10-bpc) AVX512ICL yuva kurucusu (`D02730`, `D02736`, `D02742`).
#[must_use]
pub const fn sgr_10bpc_avx512icl_fn(_token: Avx512IclToken, sgr_idx: usize) -> Option<LrFilterFn> {
    match sgr_idx {
        0 => Some(sgr_filter_5x5_16bpc_avx512icl),
        1 => Some(sgr_filter_3x3_16bpc_avx512icl),
        2 => Some(sgr_filter_mix_16bpc_avx512icl),
        _ => None,
    }
}

/// `dav1d_wiener_filter7_16bpc_avx512icl` (`D02748`, 10-bpc ve 12-bpc).
fn wiener_filter7_16bpc_avx512icl(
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
    wiener_dispatch_avx512icl::<0>(
        dst, stride, left, lpf, lpf_stride, lpf_x, w, h, params, edges, bd,
    );
}

/// `dav1d_wiener_filter5_16bpc_avx512icl` (`D02754`, 10-bpc ve 12-bpc).
fn wiener_filter5_16bpc_avx512icl(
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
    wiener_dispatch_avx512icl::<1>(
        dst, stride, left, lpf, lpf_stride, lpf_x, w, h, params, edges, bd,
    );
}

#[inline(always)]
fn wiener_dispatch_avx512icl<const TAP_IDX: usize>(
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
            // SAFETY: (1) ISA: bu işlevin adresi yalnız `Avx512IclToken` ile verilir (`wiener_*_fn`); belirteç AVX512ICL tespitinin kanıtıdır.
            // (2) sınır: `wiener_sozlesmesi::<10>` `dst`, `left` ve `lpf` dilim sınırlarını O(1) doğruladı.
            // (3) hizalama/takma ad: tüm SIMD yükleme/saklamalar yığın üzerindeki sabit boyutlu dizilerde `mem` yardımcılarıyla hizasız yapılır; `dst` tek `&mut` referanstır.
            unsafe { wiener_16bpc_avx512icl_giris::<10, TAP_IDX>(dst, &c, h, filter) }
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
            // SAFETY: (1) ISA: bu işlevin adresi yalnız `Avx512IclToken` ile verilir (`wiener_*_fn`); belirteç AVX512ICL tespitinin kanıtıdır.
            // (2) sınır: `wiener_sozlesmesi::<12>` `dst`, `left` ve `lpf` dilim sınırlarını O(1) doğruladı.
            // (3) hizalama/takma ad: tüm SIMD yükleme/saklamalar yığın üzerindeki sabit boyutlu dizilerde `mem` yardımcılarıyla hizasız yapılır; `dst` tek `&mut` referanstır.
            unsafe { wiener_16bpc_avx512icl_giris::<12, TAP_IDX>(dst, &c, h, filter) }
        }
        LrBitDepth::B8 => {
            wiener_skaler_devret::<10>(
                TAP_IDX, dst, stride, left, lpf, lpf_stride, lpf_x, w, h, params, edges, bd,
            );
        }
    }
}

/// `dav1d_sgr_filter_5x5_16bpc_avx512icl` (`D02730`, yalnız 10-bpc).
fn sgr_filter_5x5_16bpc_avx512icl(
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
    if !sgr_sozlesmesi::<10>(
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
    ) {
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
    let c = LrCtx {
        left,
        lpf,
        stride,
        lpf_stride,
        lpf_x,
        w,
        edges,
    };
    // SAFETY: (1) ISA: bu işlevin adresi yalnız `Avx512IclToken` ile verilir (`sgr_*_fn`); belirteç AVX512ICL tespitinin kanıtıdır.
    // (2) sınır: `sgr_sozlesmesi::<10>` `dst`, `left` ve `lpf` dilim sınırlarını O(1) doğruladı.
    // (3) hizalama/takma ad: tüm SIMD yükleme/saklamalar yığın üzerindeki sabit boyutlu dizilerde `mem` yardımcılarıyla hizasız yapılır; `dst` tek `&mut` referanstır.
    unsafe { sgr_5x5_10bpc_avx512icl_giris(dst, &c, h, s0, w0) }
}

/// `dav1d_sgr_filter_3x3_16bpc_avx512icl` (`D02736`, yalnız 10-bpc).
fn sgr_filter_3x3_16bpc_avx512icl(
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
    if !sgr_sozlesmesi::<10>(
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
    ) {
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
    let c = LrCtx {
        left,
        lpf,
        stride,
        lpf_stride,
        lpf_x,
        w,
        edges,
    };
    // SAFETY: (1) ISA: bu işlevin adresi yalnız `Avx512IclToken` ile verilir (`sgr_*_fn`); belirteç AVX512ICL tespitinin kanıtıdır.
    // (2) sınır: `sgr_sozlesmesi::<10>` `dst`, `left` ve `lpf` dilim sınırlarını O(1) doğruladı.
    // (3) hizalama/takma ad: tüm SIMD yükleme/saklamalar yığın üzerindeki sabit boyutlu dizilerde `mem` yardımcılarıyla hizasız yapılır; `dst` tek `&mut` referanstır.
    unsafe { sgr_3x3_10bpc_avx512icl_giris(dst, &c, h, s1, w1) }
}

/// `dav1d_sgr_filter_mix_16bpc_avx512icl` (`D02742`, yalnız 10-bpc).
fn sgr_filter_mix_16bpc_avx512icl(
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
    if !sgr_sozlesmesi::<10>(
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
    ) {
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
    let c = LrCtx {
        left,
        lpf,
        stride,
        lpf_stride,
        lpf_x,
        w,
        edges,
    };
    // SAFETY: (1) ISA: bu işlevin adresi yalnız `Avx512IclToken` ile verilir (`sgr_*_fn`); belirteç AVX512ICL tespitinin kanıtıdır.
    // (2) sınır: `sgr_sozlesmesi::<10>` `dst`, `left` ve `lpf` dilim sınırlarını O(1) doğruladı.
    // (3) hizalama/takma ad: tüm SIMD yükleme/saklamalar yığın üzerindeki sabit boyutlu dizilerde `mem` yardımcılarıyla hizasız yapılır; `dst` tek `&mut` referanstır.
    unsafe { sgr_mix_10bpc_avx512icl_giris(dst, &c, h, s0, s1, w0, w1) }
}

// ---------------------------------------------------------------------------
// Sınır-güvenli satır hazırlama ve çıktı yardımcıları
// ---------------------------------------------------------------------------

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

#[inline(always)]
fn write_u16_le(buf: &mut [u8], off: usize, v: i16) {
    buf[off..off + 2].copy_from_slice(&(v as u16).to_le_bytes());
}

impl Ctx<'_> {
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
    #[inline]
    fn stage_row(&self, dst: &[u8], row: RowRef, reach: usize, pad: &mut [i16; PAD_CAP]) {
        let w = self.w;
        let have_left = self.edges.contains(LrEdgeFlags::HAVE_LEFT);
        let have_right = self.edges.contains(LrEdgeFlags::HAVE_RIGHT);
        let rreach = if have_right { reach } else { 0 };
        let n = w + rreach;

        match row {
            RowRef::Main(r) => {
                let base = r * self.stride;
                let mut x = 0usize;
                while x + 32 <= n {
                    let v = mem::load_u8x64(mem::chunk::<u8, 64>(dst, base + x * 2));
                    mem::store_i16x32(mem::chunk_mut::<i16, 32>(pad, 3 + x), v);
                    x += 32;
                }
                while x + 16 <= n {
                    let v = mem::load_u8x32(mem::chunk::<u8, 32>(dst, base + x * 2));
                    mem::store_i16x16(mem::chunk_mut::<i16, 16>(pad, 3 + x), v);
                    x += 16;
                }
                while x < n {
                    pad[3 + x] = read_u16_le(dst, base + x * 2);
                    x += 1;
                }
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
                let mut x = 0usize;
                while x + 32 <= n {
                    let v = mem::load_u8x64(mem::chunk::<u8, 64>(self.lpf, base + x * 2));
                    mem::store_i16x32(mem::chunk_mut::<i16, 32>(pad, 3 + x), v);
                    x += 32;
                }
                while x + 16 <= n {
                    let v = mem::load_u8x32(mem::chunk::<u8, 32>(self.lpf, base + x * 2));
                    mem::store_i16x16(mem::chunk_mut::<i16, 16>(pad, 3 + x), v);
                    x += 16;
                }
                while x < n {
                    pad[3 + x] = read_u16_le(self.lpf, base + x * 2);
                    x += 1;
                }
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

// ---------------------------------------------------------------------------
// Wiener 16-bpc (10-bpc ve 12-bpc) AVX512ICL çekirdekleri (32 piksel/adım, VNNI `vpdpwssd`)
// ---------------------------------------------------------------------------

#[inline(always)]
fn pack_f_pair(a: i16, b: i16) -> i32 {
    i32::from(a as u16) | (i32::from(b as u16) << 16)
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
#[inline]
fn wiener_filter_h_avx512<const BPC: u32, const TAP_IDX: usize>(
    out: &mut [i16; REST_UNIT_STRIDE],
    pad: &[i16; PAD_CAP],
    fh: &[i16; 8],
    w: usize,
) {
    let f01 = _mm512_set1_epi32(pack_f_pair(fh[0], fh[1]));
    let f1z = _mm512_set1_epi32(pack_f_pair(0, fh[1]));
    let f23 = _mm512_set1_epi32(pack_f_pair(fh[2], fh[3]));
    let f45 = _mm512_set1_epi32(pack_f_pair(fh[4], fh[5]));
    let f6z = _mm512_set1_epi32(pack_f_pair(fh[6], 0));
    let _ = if TAP_IDX == 0 { f1z } else { (f01, f6z).0 };
    let base_const = if BPC == 12 {
        _mm512_set1_epi32((1 << 18) + 16)
    } else {
        _mm512_set1_epi32((1 << 16) + 4)
    };
    let zero = _mm512_setzero_si512();

    let mut x = 0usize;
    while x < w {
        let p0 = mem::load_i16x32(mem::chunk::<i16, 32>(pad, x));
        let p1 = mem::load_i16x32(mem::chunk::<i16, 32>(pad, x + 1));
        let p2 = mem::load_i16x32(mem::chunk::<i16, 32>(pad, x + 2));
        let p3 = mem::load_i16x32(mem::chunk::<i16, 32>(pad, x + 3));
        let p4 = mem::load_i16x32(mem::chunk::<i16, 32>(pad, x + 4));
        let p5 = mem::load_i16x32(mem::chunk::<i16, 32>(pad, x + 5));
        let p6 = mem::load_i16x32(mem::chunk::<i16, 32>(pad, x + 6));

        let p23_lo = _mm512_unpacklo_epi16(p2, p3);
        let p23_hi = _mm512_unpackhi_epi16(p2, p3);
        let p45_lo = _mm512_unpacklo_epi16(p4, p5);
        let p45_hi = _mm512_unpackhi_epi16(p4, p5);

        let (acc_lo, acc_hi) = if TAP_IDX == 0 {
            let p01_lo = _mm512_unpacklo_epi16(p0, p1);
            let p01_hi = _mm512_unpackhi_epi16(p0, p1);
            let p6z_lo = _mm512_unpacklo_epi16(p6, zero);
            let p6z_hi = _mm512_unpackhi_epi16(p6, zero);
            let a_lo =
                _mm512_dpwssd_epi32(_mm512_dpwssd_epi32(base_const, p23_lo, f23), p45_lo, f45);
            let b_lo = _mm512_dpwssd_epi32(_mm512_madd_epi16(p01_lo, f01), p6z_lo, f6z);
            let a_hi =
                _mm512_dpwssd_epi32(_mm512_dpwssd_epi32(base_const, p23_hi, f23), p45_hi, f45);
            let b_hi = _mm512_dpwssd_epi32(_mm512_madd_epi16(p01_hi, f01), p6z_hi, f6z);
            (_mm512_add_epi32(a_lo, b_lo), _mm512_add_epi32(a_hi, b_hi))
        } else {
            let p01_lo = _mm512_unpacklo_epi16(zero, p1);
            let p01_hi = _mm512_unpackhi_epi16(zero, p1);
            let a_lo = _mm512_dpwssd_epi32(base_const, p23_lo, f23);
            let b_lo = _mm512_dpwssd_epi32(_mm512_madd_epi16(p01_lo, f1z), p45_lo, f45);
            let a_hi = _mm512_dpwssd_epi32(base_const, p23_hi, f23);
            let b_hi = _mm512_dpwssd_epi32(_mm512_madd_epi16(p01_hi, f1z), p45_hi, f45);
            (_mm512_add_epi32(a_lo, b_lo), _mm512_add_epi32(a_hi, b_hi))
        };

        let (s_lo, s_hi) = if BPC == 12 {
            (
                _mm512_srai_epi32::<5>(acc_lo),
                _mm512_srai_epi32::<5>(acc_hi),
            )
        } else {
            (
                _mm512_srai_epi32::<3>(acc_lo),
                _mm512_srai_epi32::<3>(acc_hi),
            )
        };
        let packed = _mm512_max_epi16(_mm512_packs_epi32(s_lo, s_hi), zero);

        mem::store_i16x32(mem::chunk_mut::<i16, 32>(out, x), packed);
        x += 32;
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
#[inline]
fn wiener_filter_v_rows_avx512<const BPC: u32, const TAP_IDX: usize>(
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
    let f01 = _mm512_set1_epi32(pack_f_pair(fv[0], fv[1]));
    let f1z = _mm512_set1_epi32(pack_f_pair(0, fv[1]));
    let f23 = _mm512_set1_epi32(pack_f_pair(fv[2], fv[3]));
    let f45 = _mm512_set1_epi32(pack_f_pair(fv[4], fv[5]));
    let f6z = _mm512_set1_epi32(pack_f_pair(fv[6], 0));
    let _ = if TAP_IDX == 0 { f1z } else { (f01, f6z).0 };

    let round_bits_v = if BPC == 12 { 9 } else { 11 };
    let rounding_off_v = 1i32 << (round_bits_v - 1);
    let round_offset = 1i32 << (BPC as i32 + round_bits_v - 1);
    let const_off = -round_offset + rounding_off_v;
    let v_const = _mm512_set1_epi32(const_off);
    let zero = _mm512_setzero_si512();
    let max_px = _mm512_set1_epi16(((1i32 << BPC) - 1) as i16);

    let mut x = 0usize;
    while x < w {
        let h1 = mem::load_i16x32(mem::chunk::<i16, 32>(r1, x));
        let h2 = mem::load_i16x32(mem::chunk::<i16, 32>(r2, x));
        let h3 = mem::load_i16x32(mem::chunk::<i16, 32>(r3, x));
        let h4 = mem::load_i16x32(mem::chunk::<i16, 32>(r4, x));
        let h5 = mem::load_i16x32(mem::chunk::<i16, 32>(r5, x));

        let h23_lo = _mm512_unpacklo_epi16(h2, h3);
        let h23_hi = _mm512_unpackhi_epi16(h2, h3);
        let h45_lo = _mm512_unpacklo_epi16(h4, h5);
        let h45_hi = _mm512_unpackhi_epi16(h4, h5);

        let (acc_lo, acc_hi) = if TAP_IDX == 0 {
            let h0 = mem::load_i16x32(mem::chunk::<i16, 32>(r0, x));
            let h6 = mem::load_i16x32(mem::chunk::<i16, 32>(r6, x));
            let h01_lo = _mm512_unpacklo_epi16(h0, h1);
            let h01_hi = _mm512_unpackhi_epi16(h0, h1);
            let h6z_lo = _mm512_unpacklo_epi16(h6, zero);
            let h6z_hi = _mm512_unpackhi_epi16(h6, zero);
            let a_lo = _mm512_dpwssd_epi32(_mm512_dpwssd_epi32(v_const, h23_lo, f23), h45_lo, f45);
            let b_lo = _mm512_dpwssd_epi32(_mm512_madd_epi16(h01_lo, f01), h6z_lo, f6z);
            let a_hi = _mm512_dpwssd_epi32(_mm512_dpwssd_epi32(v_const, h23_hi, f23), h45_hi, f45);
            let b_hi = _mm512_dpwssd_epi32(_mm512_madd_epi16(h01_hi, f01), h6z_hi, f6z);
            (_mm512_add_epi32(a_lo, b_lo), _mm512_add_epi32(a_hi, b_hi))
        } else {
            let h01_lo = _mm512_unpacklo_epi16(zero, h1);
            let h01_hi = _mm512_unpackhi_epi16(zero, h1);
            let a_lo = _mm512_dpwssd_epi32(v_const, h23_lo, f23);
            let b_lo = _mm512_dpwssd_epi32(_mm512_madd_epi16(h01_lo, f1z), h45_lo, f45);
            let a_hi = _mm512_dpwssd_epi32(v_const, h23_hi, f23);
            let b_hi = _mm512_dpwssd_epi32(_mm512_madd_epi16(h01_hi, f1z), h45_hi, f45);
            (_mm512_add_epi32(a_lo, b_lo), _mm512_add_epi32(a_hi, b_hi))
        };

        let (s_lo, s_hi) = if BPC == 12 {
            (
                _mm512_srai_epi32::<9>(acc_lo),
                _mm512_srai_epi32::<9>(acc_hi),
            )
        } else {
            (
                _mm512_srai_epi32::<11>(acc_lo),
                _mm512_srai_epi32::<11>(acc_hi),
            )
        };
        let p = _mm512_min_epi16(
            _mm512_max_epi16(_mm512_packs_epi32(s_lo, s_hi), zero),
            max_px,
        );
        if x + 32 <= w {
            mem::store_u8x64(mem::chunk_mut::<u8, 64>(dst, row_off + x * 2), p);
        } else {
            let mut tail = [0i16; 32];
            mem::store_i16x32(&mut tail, p);
            let rem = w - x;
            for k in 0..rem {
                write_u16_le(dst, row_off + (x + k) * 2, tail[k]);
            }
        }
        x += 32;
    }
}

struct WienerStateAvx512 {
    hor: [[i16; REST_UNIT_STRIDE]; 6],
    tmp: [i16; REST_UNIT_STRIDE],
    pad: [i16; PAD_CAP],
    ptrs: [usize; 7],
}

impl WienerStateAvx512 {
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
    #[inline]
    fn filter_h<const BPC: u32, const TAP_IDX: usize>(
        &mut self,
        c: &Ctx<'_>,
        dst: &[u8],
        row: RowRef,
        r: usize,
        fh: &[i16; 8],
    ) {
        c.stage_row(dst, row, 3, &mut self.pad);
        wiener_filter_h_avx512::<BPC, TAP_IDX>(&mut self.hor[r], &self.pad, fh, c.w);
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
    #[inline]
    fn filter_v<const BPC: u32, const TAP_IDX: usize>(
        &mut self,
        dst: &mut [u8],
        c: &Ctx<'_>,
        p_row: usize,
        fv: &[i16; 8],
    ) {
        let [p0, p1, p2, p3, p4, p5, _] = self.ptrs;
        wiener_filter_v_rows_avx512::<BPC, TAP_IDX>(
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

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
    #[inline]
    fn filter_hv<const BPC: u32, const TAP_IDX: usize>(
        &mut self,
        dst: &mut [u8],
        c: &Ctx<'_>,
        p_row: usize,
        row: RowRef,
        filter: &[[i16; 8]; 2],
    ) {
        c.stage_row(dst, row, 3, &mut self.pad);
        wiener_filter_h_avx512::<BPC, TAP_IDX>(&mut self.tmp, &self.pad, &filter[0], c.w);
        let [p0, p1, p2, p3, p4, p5, p6] = self.ptrs;
        wiener_filter_v_rows_avx512::<BPC, TAP_IDX>(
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
        let mut x = 0usize;
        while x < c.w {
            let v = mem::load_i16x32(mem::chunk::<i16, 32>(&self.tmp, x));
            mem::store_i16x32(mem::chunk_mut::<i16, 32>(&mut self.hor[p6], x), v);
            x += 32;
        }
        self.ptrs.copy_within(1..7, 0);
        self.ptrs[6] = self.ptrs[0];
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
fn wiener_16bpc_avx512icl_giris<const BPC: u32, const TAP_IDX: usize>(
    dst: &mut [u8],
    c: &Ctx<'_>,
    h: usize,
    filter: &[[i16; 8]; 2],
) {
    let fh = &filter[0];
    let fv = &filter[1];
    let mut st = WienerStateAvx512 {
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
// SGR 10-bpc AVX512ICL (dav1d yöntemi; çekirdekler `lr16_avx512_sgr.rs`)
// ---------------------------------------------------------------------------

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
#[inline]
fn finish1(
    dst: &mut [u8],
    c: &LrCtx<'_>,
    dst_row: &mut usize,
    ab: &Ab16<3>,
    ap: &mut [usize; 3],
    w1: i32,
) {
    fin3(dst, *dst_row * c.stride, ab, *ap, c.w, w1);
    *dst_row += 1;
    ap.rotate_left(1);
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
#[inline]
fn finish2(
    dst: &mut [u8],
    c: &LrCtx<'_>,
    dst_row: &mut usize,
    ab: &Ab16<2>,
    ap: &mut [usize; 2],
    h: usize,
    w0: i32,
) {
    fin5(dst, *dst_row * c.stride, c.stride, ab, *ap, c.w, h, w0);
    *dst_row += h;
    ap.rotate_left(1);
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
#[inline]
fn finish_mix(
    dst: &mut [u8],
    c: &LrCtx<'_>,
    dst_row: &mut usize,
    ab5: &Ab16<2>,
    ap5: &mut [usize; 2],
    ab3: &Ab16<4>,
    ap3: &mut [usize; 4],
    h: usize,
    w0: i32,
    w1: i32,
) {
    fin_mix(
        dst,
        *dst_row * c.stride,
        c.stride,
        ab5,
        *ap5,
        ab3,
        *ap3,
        c.w,
        h,
        w0,
        w1,
    );
    *dst_row += h;
    ap5.rotate_left(1);
    ap3.rotate_left(1);
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
fn sgr_3x3_10bpc_avx512icl_giris(dst: &mut [u8], c: &LrCtx<'_>, h: usize, s1: u32, w1: i32) {
    enum Kuyruk {
        Bitti,
        Vert2,
        Vert1,
    }
    let w = c.w;
    let mut sums = Sums::<3>::new();
    let mut ab = Ab16::<3>::new();
    let mut sp: [usize; 3];
    let mut ap = [0usize, 1, 2];
    let mut h = h;
    let mut sr = 0usize;
    let mut dr = 0usize;

    macro_rules! row_h {
        ($row:expr, $r:expr) => {{
            let rw = row16::<2>(c, dst, $row);
            h3_satir(&mut sums, $r, &rw, w);
        }};
    }

    let kuyruk = 'akis: {
        if c.edges.contains(LrEdgeFlags::HAVE_TOP) {
            sp = [0, 1, 2];
            row_h!(RowRef::Lpf(0), 0);
            row_h!(RowRef::Lpf(1), 1);
            row_h!(RowRef::Main(sr), sp[2]);
            vert3::<3>(&sums, &mut sp, &mut ab, ap[2], w, s1);
            sr += 1;
            ap.rotate_left(1);
            h -= 1;
            if h == 0 {
                break 'akis Kuyruk::Vert1;
            }
            row_h!(RowRef::Main(sr), sp[2]);
            vert3::<3>(&sums, &mut sp, &mut ab, ap[2], w, s1);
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
            vert3::<3>(&sums, &mut sp, &mut ab, ap[2], w, s1);
            ap.rotate_left(1);
            h -= 1;
            if h == 0 {
                break 'akis Kuyruk::Vert1;
            }
            sp[2] = 1;
            row_h!(RowRef::Main(sr), sp[2]);
            vert3::<3>(&sums, &mut sp, &mut ab, ap[2], w, s1);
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
            vert3::<3>(&sums, &mut sp, &mut ab, ap[2], w, s1);
            sr += 1;
            finish1(dst, c, &mut dr, &ab, &mut ap, w1);
            h -= 1;
            if h == 0 {
                break;
            }
        }

        if !c.edges.contains(LrEdgeFlags::HAVE_BOTTOM) {
            break 'akis Kuyruk::Vert2;
        }
        row_h!(RowRef::Lpf(6), sp[2]);
        vert3::<3>(&sums, &mut sp, &mut ab, ap[2], w, s1);
        finish1(dst, c, &mut dr, &ab, &mut ap, w1);
        row_h!(RowRef::Lpf(7), sp[2]);
        vert3::<3>(&sums, &mut sp, &mut ab, ap[2], w, s1);
        finish1(dst, c, &mut dr, &ab, &mut ap, w1);
        Kuyruk::Bitti
    };

    match kuyruk {
        Kuyruk::Bitti => return,
        Kuyruk::Vert2 => {
            sp[2] = sp[1];
            vert3::<3>(&sums, &mut sp, &mut ab, ap[2], w, s1);
            finish1(dst, c, &mut dr, &ab, &mut ap, w1);
        }
        Kuyruk::Vert1 => {
            sp[2] = sp[1];
            vert3::<3>(&sums, &mut sp, &mut ab, ap[2], w, s1);
            ap.rotate_left(1);
        }
    }
    sp[2] = sp[1];
    vert3::<3>(&sums, &mut sp, &mut ab, ap[2], w, s1);
    finish1(dst, c, &mut dr, &ab, &mut ap, w1);
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
fn sgr_5x5_10bpc_avx512icl_giris(dst: &mut [u8], c: &LrCtx<'_>, h: usize, s0: u32, w0: i32) {
    enum Kuyruk {
        Output2,
        Vert2,
        Odd,
        Vert1,
    }
    let w = c.w;
    let mut sums = Sums::<5>::new();
    let mut ab = Ab16::<2>::new();
    let mut sp: [usize; 5];
    let mut ap = [0usize, 1];
    let mut h = h;
    let mut sr = 0usize;
    let mut dr = 0usize;

    macro_rules! row_h {
        ($row:expr, $r:expr) => {{
            let rw = row16::<3>(c, dst, $row);
            h5_satir(&mut sums, $r, &rw, w);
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
            vert5(&sums, &mut sp, &mut ab, ap[1], w, s0);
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
            vert5(&sums, &mut sp, &mut ab, ap[1], w, s0);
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
            vert5(&sums, &mut sp, &mut ab, ap[1], w, s0);
            finish2(dst, c, &mut dr, &ab, &mut ap, 2, w0);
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
            vert5(&sums, &mut sp, &mut ab, ap[1], w, s0);
            finish2(dst, c, &mut dr, &ab, &mut ap, 2, w0);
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
            vert5(&sums, &mut sp, &mut ab, ap[1], w, s0);
            finish2(dst, c, &mut dr, &ab, &mut ap, 2, w0);
            true
        }
        Kuyruk::Vert1 => {
            sp[4] = sp[3];
            vert5(&sums, &mut sp, &mut ab, ap[1], w, s0);
            ap.rotate_left(1);
            true
        }
    };
    if output_1 {
        sp[3] = sp[2];
        sp[4] = sp[2];
        vert5(&sums, &mut sp, &mut ab, ap[1], w, s0);
        finish2(dst, c, &mut dr, &ab, &mut ap, 1, w0);
    } else {
        vert5(&sums, &mut sp, &mut ab, ap[1], w, s0);
        finish2(dst, c, &mut dr, &ab, &mut ap, 2, w0);
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
fn sgr_mix_10bpc_avx512icl_giris(
    dst: &mut [u8],
    c: &LrCtx<'_>,
    h: usize,
    s0: u32,
    s1: u32,
    w0: i32,
    w1: i32,
) {
    enum Kuyruk {
        Output2,
        Vert2,
        Odd,
        Vert1,
    }
    let w = c.w;
    let mut sums5 = Sums::<5>::new();
    let mut sums3 = Sums::<3>::new();
    let mut ab5 = Ab16::<2>::new();
    let mut ab3 = Ab16::<4>::new();
    let mut sp5: [usize; 5];
    let mut sp3: [usize; 3];
    let mut ap5 = [0usize, 1];
    let mut ap3 = [0usize, 1, 2, 3];
    let mut h = h;
    let mut sr = 0usize;
    let mut dr = 0usize;

    macro_rules! row_h35 {
        ($row:expr, $r3:expr, $r5:expr) => {{
            let rw = row16::<3>(c, dst, $row);
            h35_satir(&mut sums3, $r3, &mut sums5, $r5, &rw, w);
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
            vert3::<4>(&sums3, &mut sp3, &mut ab3, ap3[3], w, s1);
            ap3.rotate_left(1);
            h -= 1;
            if h == 0 {
                break 'akis Kuyruk::Vert1;
            }
            row_h35!(RowRef::Main(sr), sp3[2], 3);
            sr += 1;
            vert5(&sums5, &mut sp5, &mut ab5, ap5[1], w, s0);
            ap5.rotate_left(1);
            vert3::<4>(&sums3, &mut sp3, &mut ab3, ap3[3], w, s1);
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
            vert3::<4>(&sums3, &mut sp3, &mut ab3, ap3[3], w, s1);
            ap3.rotate_left(1);
            h -= 1;
            if h == 0 {
                break 'akis Kuyruk::Vert1;
            }
            sp5[4] = 1;
            sp3[2] = 1;
            row_h35!(RowRef::Main(sr), 1, 1);
            sr += 1;
            vert5(&sums5, &mut sp5, &mut ab5, ap5[1], w, s0);
            ap5.rotate_left(1);
            vert3::<4>(&sums3, &mut sp3, &mut ab3, ap3[3], w, s1);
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
            vert3::<4>(&sums3, &mut sp3, &mut ab3, ap3[3], w, s1);
            ap3.rotate_left(1);
            h -= 1;
            if h == 0 {
                break 'akis Kuyruk::Odd;
            }
            row_h35!(RowRef::Main(sr), sp3[2], 3);
            sr += 1;
            vert5(&sums5, &mut sp5, &mut ab5, ap5[1], w, s0);
            vert3::<4>(&sums3, &mut sp3, &mut ab3, ap3[3], w, s1);
            finish_mix(dst, c, &mut dr, &ab5, &mut ap5, &ab3, &mut ap3, 2, w0, w1);
            h -= 1;
            if h == 0 {
                break 'akis Kuyruk::Vert2;
            }
            sp5[3] = 4;
        }

        loop {
            row_h35!(RowRef::Main(sr), sp3[2], sp5[3]);
            sr += 1;
            vert3::<4>(&sums3, &mut sp3, &mut ab3, ap3[3], w, s1);
            ap3.rotate_left(1);
            h -= 1;
            if h == 0 {
                break 'akis Kuyruk::Odd;
            }
            row_h35!(RowRef::Main(sr), sp3[2], sp5[4]);
            sr += 1;
            vert5(&sums5, &mut sp5, &mut ab5, ap5[1], w, s0);
            vert3::<4>(&sums3, &mut sp3, &mut ab3, ap3[3], w, s1);
            finish_mix(dst, c, &mut dr, &ab5, &mut ap5, &ab3, &mut ap3, 2, w0, w1);
            h -= 1;
            if h == 0 {
                break;
            }
        }

        if !c.edges.contains(LrEdgeFlags::HAVE_BOTTOM) {
            break 'akis Kuyruk::Vert2;
        }
        row_h35!(RowRef::Lpf(6), sp3[2], sp5[3]);
        vert3::<4>(&sums3, &mut sp3, &mut ab3, ap3[3], w, s1);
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
            vert3::<4>(&sums3, &mut sp3, &mut ab3, ap3[3], w, s1);
            ap3.rotate_left(1);
            sp3[2] = sp3[1];
            false
        }
        Kuyruk::Odd => {
            sp5[4] = sp5[3];
            sp3[2] = sp3[1];
            vert5(&sums5, &mut sp5, &mut ab5, ap5[1], w, s0);
            vert3::<4>(&sums3, &mut sp3, &mut ab3, ap3[3], w, s1);
            finish_mix(dst, c, &mut dr, &ab5, &mut ap5, &ab3, &mut ap3, 2, w0, w1);
            true
        }
        Kuyruk::Vert1 => {
            sp5[4] = sp5[3];
            sp3[2] = sp3[1];
            vert5(&sums5, &mut sp5, &mut ab5, ap5[1], w, s0);
            ap5.rotate_left(1);
            vert3::<4>(&sums3, &mut sp3, &mut ab3, ap3[3], w, s1);
            ap3.rotate_left(1);
            true
        }
    };
    if output_1 {
        sp5[3] = sp5[2];
        sp5[4] = sp5[2];
        sp3[2] = sp3[1];
        vert5(&sums5, &mut sp5, &mut ab5, ap5[1], w, s0);
        vert3::<4>(&sums3, &mut sp3, &mut ab3, ap3[3], w, s1);
        ap3.rotate_left(1);
        finish_mix(dst, c, &mut dr, &ab5, &mut ap5, &ab3, &mut ap3, 1, w0, w1);
    } else {
        vert5(&sums5, &mut sp5, &mut ab5, ap5[1], w, s0);
        vert3::<4>(&sums3, &mut sp3, &mut ab3, ap3[3], w, s1);
        finish_mix(dst, c, &mut dr, &ab5, &mut ap5, &ab3, &mut ap3, 2, w0, w1);
    }
}
