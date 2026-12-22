//! SSSE3 16-bpc (`10/12` bit) Loop Restoration (Wiener 7/5 dokunuş ve 10/12-bpc SGRPROJ 5×5 / 3×3 / karma)
//! çekirdekleri (`5` matris kaydı / `7` yuva adayı; P46 Adım 3 / Paket B).
//!
//! ## Kaynak eşlemesi (`dav1d` @ `99f3354`, salt-okunur)
//!
//! | Matris kaydı | Yuva | Bit derinliği | Sembol | Kaynak |
//! |---|---|---|---|---|
//! | `D02751` | `wiener[0]` | `10` + `12` | `dav1d_wiener_filter7_16bpc_ssse3` | `src/x86/looprestoration16_sse.asm:65-350`, `src/x86/looprestoration.h:35` |
//! | `D02757` | `wiener[1]` | `10` + `12` | `dav1d_wiener_filter5_16bpc_ssse3` | `src/x86/looprestoration16_sse.asm:65-350`, `src/x86/looprestoration.h:36` |
//! | `D02732` | `sgr[0]` | `10` + `12`¹ | `dav1d_sgr_filter_5x5_16bpc_ssse3` | `src/x86/looprestoration16_sse.asm:355-980`, `src/x86/looprestoration.h:38` |
//! | `D02738` | `sgr[1]` | `10` + `12`¹ | `dav1d_sgr_filter_3x3_16bpc_ssse3` | `src/x86/looprestoration16_sse.asm:355-980`, `src/x86/looprestoration.h:39` |
//! | `D02744` | `sgr[2]` | `10` + `12`¹ | `dav1d_sgr_filter_mix_16bpc_ssse3` | `src/x86/looprestoration16_sse.asm:355-980`, `src/x86/looprestoration.h:40` |
//!
//! ¹ 12 bpc SGR'nin dav1d'de SSSE3 karşılığı yoktur (C'de kalır); aynı gövde BPC genel çalışır
//! (`calc_row_ab_ssse3`, `weighted_row1_ssse3`, `weighted2_row_ssse3`).
//!
//! ## Yalıtım ve güvenlik (P34 / GUV-02 / GUV-04)
//!
//! - Bütün SIMD işlevleri yalnız `#[target_feature(enable = "ssse3")]` taşır;
//!   SSE4.1+ (`pmulld`, `pminsd`, `pmaxsd`, `pmovzx*`, `pmovsx*`, `pblendw`, `packusdw`),
//!   VEX ve EVEX yönergesi üretilmez (`0` SSE4.1+/VEX/EVEX).
//! - O(1) sözleşme: girişlerde [`wiener_sozlesmesi`] / [`sgr_sozlesmesi`] ve
//!   [`Ssse3Token`] denetlenir; sözleşme dışı girdide [`wiener_skaler_devret`] /
//!   [`sgr_skaler_devret`] ile skaler gövdeye devredilir.
//! - Sınır-güvenli erişim (`0` over-read, `0` over-write): her kaynak satır yalnız
//!   sözleşmenin izin verdiği pikseller okunarak yığın üzerindeki dolgulu
//!   `[i16; 396]` tamponuna hazırlanır; çıktı yalnız `[0, w * 2)` bayt aralığına yazılır.

#![allow(unsafe_code)]
#![allow(clippy::needless_range_loop, clippy::too_many_arguments)]

use core::arch::x86_64::{
    __m128i, _mm_add_epi16, _mm_add_epi32, _mm_adds_epi16, _mm_and_si128, _mm_madd_epi16,
    _mm_max_epi16, _mm_min_epi16, _mm_mulhi_epu16, _mm_mulhrs_epi16, _mm_mullo_epi16, _mm_or_si128,
    _mm_packs_epi32, _mm_set1_epi16, _mm_set1_epi32, _mm_setzero_si128, _mm_slli_epi16,
    _mm_slli_epi32, _mm_srai_epi32, _mm_srli_epi16, _mm_srli_epi32, _mm_sub_epi16, _mm_sub_epi32,
    _mm_unpackhi_epi16, _mm_unpacklo_epi16,
};

use crate::cpu::Ssse3Token;
use crate::dsp::lr::{
    LrBitDepth, LrEdgeFlags, LrFilterFn, LrParams, sgr_skaler_devret, sgr_sozlesmesi,
    wiener_skaler_devret, wiener_sozlesmesi,
};
use crate::dsp::x86::lr_ssse3_sgr::{mulld16, x_by_x4};
#[cfg(feature = "std")]
use crate::dsp::x86::lr16::sgr_ara_ile;
use crate::dsp::x86::lr16::{Ab3, Ab5, BUF_STRIDE, Ham, Komsu, Toplam};
use crate::dsp::x86::mem;

/// dav1d `REST_UNIT_STRIDE` (`390`) + SIMD hizalama payı (`392`, 8'in katı).
const REST_UNIT_STRIDE: usize = 392;
/// Dolgulu kaynak satır kapasitesi (`3 + 384 + 3 = 390`, 8'in katına yuvarlanmış `396`).
const PAD_CAP: usize = 396;

/// `wiener[0]` (7-tap, 10/12-bpc) SSSE3 yuva kurucusu (`D02751`).
#[must_use]
pub const fn wiener_filter7_16bpc_ssse3_fn(_token: Ssse3Token) -> LrFilterFn {
    wiener_filter7_16bpc_ssse3
}

/// `wiener[1]` (5-tap, 10/12-bpc) SSSE3 yuva kurucusu (`D02757`).
#[must_use]
pub const fn wiener_filter5_16bpc_ssse3_fn(_token: Ssse3Token) -> LrFilterFn {
    wiener_filter5_16bpc_ssse3
}

/// `sgr[0]` (5×5, 10/12-bpc) SSSE3 yuva kurucusu (`D02732`; 12 bpc dav1d'de C).
#[must_use]
pub const fn sgr_filter_5x5_16bpc_ssse3_fn(_token: Ssse3Token) -> LrFilterFn {
    sgr_filter_5x5_16bpc_ssse3
}

/// `sgr[1]` (3×3, 10/12-bpc) SSSE3 yuva kurucusu (`D02738`; 12 bpc dav1d'de C).
#[must_use]
pub const fn sgr_filter_3x3_16bpc_ssse3_fn(_token: Ssse3Token) -> LrFilterFn {
    sgr_filter_3x3_16bpc_ssse3
}

/// `sgr[2]` (mix, 10/12-bpc) SSSE3 yuva kurucusu (`D02744`; 12 bpc dav1d'de C).
#[must_use]
pub const fn sgr_filter_mix_16bpc_ssse3_fn(_token: Ssse3Token) -> LrFilterFn {
    sgr_filter_mix_16bpc_ssse3
}

/// `wiener[tap_idx]` (10/12-bpc) SSSE3 yuva kurucusu (`D02751`, `D02757`).
#[must_use]
pub const fn wiener_16bpc_ssse3_fn(_token: Ssse3Token, tap_idx: usize) -> Option<LrFilterFn> {
    match tap_idx {
        0 => Some(wiener_filter7_16bpc_ssse3),
        1 => Some(wiener_filter5_16bpc_ssse3),
        _ => None,
    }
}

/// `sgr[sgr_idx]` (10/12-bpc) SSSE3 yuva kurucusu (`D02732`, `D02738`, `D02744`; 12 bpc dav1d'de C).
#[must_use]
pub const fn sgr_16bpc_ssse3_fn(_token: Ssse3Token, sgr_idx: usize) -> Option<LrFilterFn> {
    match sgr_idx {
        0 => Some(sgr_filter_5x5_16bpc_ssse3),
        1 => Some(sgr_filter_3x3_16bpc_ssse3),
        2 => Some(sgr_filter_mix_16bpc_ssse3),
        _ => None,
    }
}

/// `dav1d_wiener_filter7_16bpc_ssse3` (`D02751`, 10-bpc ve 12-bpc).
fn wiener_filter7_16bpc_ssse3(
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
    wiener_dispatch_ssse3::<0>(
        dst, stride, left, lpf, lpf_stride, lpf_x, w, h, params, edges, bd,
    );
}

/// `dav1d_wiener_filter5_16bpc_ssse3` (`D02757`, 10-bpc ve 12-bpc).
fn wiener_filter5_16bpc_ssse3(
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
    wiener_dispatch_ssse3::<1>(
        dst, stride, left, lpf, lpf_stride, lpf_x, w, h, params, edges, bd,
    );
}

#[inline(always)]
fn wiener_dispatch_ssse3<const TAP_IDX: usize>(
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
            // SAFETY: (1) ISA: bu işlevin adresi yalnız `Ssse3Token` ile verilir (`wiener_*_fn`); belirteç SSSE3 tespitinin kanıtıdır.
            // (2) sınır: `wiener_sozlesmesi::<10>` `dst`, `left` ve `lpf` dilim sınırlarını O(1) doğruladı.
            // (3) hizalama/takma ad: tüm SIMD yükleme/saklamalar yığın üzerindeki sabit boyutlu dizilerde `mem` yardımcılarıyla hizasız yapılır; `dst` tek `&mut` referanstır.
            unsafe { wiener_16bpc_ssse3_giris::<10, TAP_IDX>(dst, &c, h, filter) }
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
            // SAFETY: (1) ISA: bu işlevin adresi yalnız `Ssse3Token` ile verilir (`wiener_*_fn`); belirteç SSSE3 tespitinin kanıtıdır.
            // (2) sınır: `wiener_sozlesmesi::<12>` `dst`, `left` ve `lpf` dilim sınırlarını O(1) doğruladı.
            // (3) hizalama/takma ad: tüm SIMD yükleme/saklamalar yığın üzerindeki sabit boyutlu dizilerde `mem` yardımcılarıyla hizasız yapılır; `dst` tek `&mut` referanstır.
            unsafe { wiener_16bpc_ssse3_giris::<12, TAP_IDX>(dst, &c, h, filter) }
        }
        LrBitDepth::B8 => {
            wiener_skaler_devret::<10>(
                TAP_IDX, dst, stride, left, lpf, lpf_stride, lpf_x, w, h, params, edges, bd,
            );
        }
    }
}

/// `sgr[0]` 5×5 (10 / 12 bpc). 10 bpc: `dav1d_sgr_filter_5x5_16bpc_ssse3` (`D02732`) yöntemi;
/// 12 bpc'nin dav1d'de SSSE3 karşılığı yoktur (C'de kalır), aynı gövde BPC genel çalışır.
fn sgr_filter_5x5_16bpc_ssse3(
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
    if bd == LrBitDepth::B12 {
        sgr_ssse3_bpc::<12, 0>(
            dst, stride, left, lpf, lpf_stride, lpf_x, w, h, params, edges, bd,
        );
    } else {
        sgr_ssse3_bpc::<10, 0>(
            dst, stride, left, lpf, lpf_stride, lpf_x, w, h, params, edges, bd,
        );
    }
}

/// `sgr[1]` 3×3 (10 / 12 bpc). 10 bpc: `dav1d_sgr_filter_3x3_16bpc_ssse3` (`D02738`) yöntemi.
fn sgr_filter_3x3_16bpc_ssse3(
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
    if bd == LrBitDepth::B12 {
        sgr_ssse3_bpc::<12, 1>(
            dst, stride, left, lpf, lpf_stride, lpf_x, w, h, params, edges, bd,
        );
    } else {
        sgr_ssse3_bpc::<10, 1>(
            dst, stride, left, lpf, lpf_stride, lpf_x, w, h, params, edges, bd,
        );
    }
}

/// `sgr[2]` karma (10 / 12 bpc). 10 bpc: `dav1d_sgr_filter_mix_16bpc_ssse3` (`D02744`) yöntemi.
fn sgr_filter_mix_16bpc_ssse3(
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
    if bd == LrBitDepth::B12 {
        sgr_ssse3_bpc::<12, 2>(
            dst, stride, left, lpf, lpf_stride, lpf_x, w, h, params, edges, bd,
        );
    } else {
        sgr_ssse3_bpc::<10, 2>(
            dst, stride, left, lpf, lpf_stride, lpf_x, w, h, params, edges, bd,
        );
    }
}

/// `BPC` (10 / 12) ve `SGR` (0 = 5×5, 1 = 3×3, 2 = karma) için sözleşme + gövde seçimi;
/// sözleşme dışı girdi (`bd` `BPC` ile uyuşmuyorsa da) skaler `BPC` gövdesine devredilir.
#[inline(always)]
fn sgr_ssse3_bpc<const BPC: u32, const SGR: usize>(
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
    if !sgr_sozlesmesi::<BPC>(
        SGR,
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
        sgr_skaler_devret::<BPC>(
            SGR, dst, stride, left, lpf, lpf_stride, lpf_x, w, h, params, edges, bd,
        );
        return;
    }
    let LrParams::Sgr { s0, s1, w0, w1 } = *params else {
        return;
    };
    // Çekirdek `s`'yi 16 bit çarpanla kullanır (sözdiziminde `s ≤ 3236`).
    if s0.max(s1) > u32::from(u16::MAX) {
        sgr_skaler_devret::<BPC>(
            SGR, dst, stride, left, lpf, lpf_stride, lpf_x, w, h, params, edges, bd,
        );
        return;
    }
    let c = Ctx {
        left,
        lpf,
        stride,
        lpf_stride,
        lpf_x,
        w,
        edges,
    };
    match SGR {
        0 => {
            // SAFETY: (1) ISA: bu işlevin adresi yalnız `Ssse3Token` ile verilir (`sgr_*_fn`); belirteç SSSE3 tespitinin kanıtıdır.
            // (2) sınır: `sgr_sozlesmesi::<BPC>` `dst`, `left` ve `lpf` dilim sınırlarını O(1) doğruladı.
            // (3) hizalama/takma ad: tüm SIMD yükleme/saklamalar yığın üzerindeki sabit boyutlu dizilerde `mem` yardımcılarıyla hizasız yapılır; `dst` tek `&mut` referanstır.
            unsafe { sgr_5x5_ssse3_giris::<BPC>(dst, &c, h, s0, w0) }
        }
        1 => {
            // SAFETY: (1) ISA: bu işlevin adresi yalnız `Ssse3Token` ile verilir (`sgr_*_fn`); belirteç SSSE3 tespitinin kanıtıdır.
            // (2) sınır: `sgr_sozlesmesi::<BPC>` `dst`, `left` ve `lpf` dilim sınırlarını O(1) doğruladı.
            // (3) hizalama/takma ad: tüm SIMD yükleme/saklamalar yığın üzerindeki sabit boyutlu dizilerde `mem` yardımcılarıyla hizasız yapılır; `dst` tek `&mut` referanstır.
            unsafe { sgr_3x3_ssse3_giris::<BPC>(dst, &c, h, s1, w1) }
        }
        _ => {
            // SAFETY: (1) ISA: bu işlevin adresi yalnız `Ssse3Token` ile verilir (`sgr_*_fn`); belirteç SSSE3 tespitinin kanıtıdır.
            // (2) sınır: `sgr_sozlesmesi::<BPC>` `dst`, `left` ve `lpf` dilim sınırlarını O(1) doğruladı.
            // (3) hizalama/takma ad: tüm SIMD yükleme/saklamalar yığın üzerindeki sabit boyutlu dizilerde `mem` yardımcılarıyla hizasız yapılır; `dst` tek `&mut` referanstır.
            unsafe { sgr_mix_ssse3_giris::<BPC>(dst, &c, h, s0, s1, w0, w1) }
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

/// `pad[3 + x] = src[off + 2x ..][..2]` (`x < n`, küçük sonlu u16): 8'li gruplar 16 baytlık
/// yükleme/saklamayla (u16 LE baytları i16 sözcükleriyle aynı bit düzenindedir), kalan skaler.
#[target_feature(enable = "ssse3")]
#[inline]
fn kopya_u16(pad: &mut [i16; PAD_CAP], src: &[u8], off: usize, n: usize) {
    let mut x = 0usize;
    while x + 8 <= n {
        let v = mem::load_u8x16(mem::chunk::<u8, 16>(src, off + x * 2));
        mem::store_i16x8(mem::chunk_mut::<i16, 8>(pad, 3 + x), v);
        x += 8;
    }
    while x < n {
        pad[3 + x] = read_u16_le(src, off + x * 2);
        x += 1;
    }
}

#[inline(always)]
fn read_u16_le(buf: &[u8], off: usize) -> i16 {
    u16::from_le_bytes([buf[off], buf[off + 1]]) as i16
}

impl Ctx<'_> {
    /// Kaynak satırı yığın üzerindeki `pad[0..w + 6]` tamponuna sınır-güvenli olarak
    /// kopyalar (`pad[3 + x] = src[x]`, sol kenar `pad[3 - reach .. 3]`, sağ kenar `pad[3 + w .. 3 + w + reach]`).
    /// Sözleşmenin izin verdiği baytların dışına **hiçbir zaman** dokunmaz (`0` over-read).
    #[target_feature(enable = "ssse3")]
    #[inline]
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

// ---------------------------------------------------------------------------
// Wiener 16-bpc (10-bpc ve 12-bpc) SSSE3 çekirdekleri
// ---------------------------------------------------------------------------

/// `wiener_filter_h` — 8 piksel/adım SSSE3 (`_mm_madd_epi16`).
///
/// Hem `BPC == 10` (`round_bits_h = 3`) hem `BPC == 12` (`round_bits_h = 5`) için
/// `clip_limit = 1 << (BPC + 1 + 7 - round_bits_h) = 1 << 15 = 32768` olduğundan
/// yatay ara çıktı `[0, 32767]` (`0..=0x7FFF`) aralığına kırpılır. `_mm_packs_epi32`
/// üst sınırı otomatik olarak `32767`'de doyurur, `_mm_max_epi16(..., 0)` ise alt
/// sınırı `0`'da kırpar.
#[inline(always)]
fn pack_f_pair(a: i16, b: i16) -> i32 {
    i32::from(a as u16) | (i32::from(b as u16) << 16)
}

#[target_feature(enable = "ssse3")]
#[inline]
fn wiener_filter_h_ssse3<const BPC: u32, const TAP_IDX: usize>(
    out: &mut [i16; REST_UNIT_STRIDE],
    pad: &[i16; PAD_CAP],
    fh: &[i16; 8],
    w: usize,
) {
    let f01 = _mm_set1_epi32(pack_f_pair(fh[0], fh[1]));
    let f1z = _mm_set1_epi32(pack_f_pair(0, fh[1]));
    let f23 = _mm_set1_epi32(pack_f_pair(fh[2], fh[3]));
    let f45 = _mm_set1_epi32(pack_f_pair(fh[4], fh[5]));
    let f6z = _mm_set1_epi32(pack_f_pair(fh[6], 0));
    let _ = if TAP_IDX == 0 { f1z } else { (f01, f6z).0 };
    let base_const = if BPC == 12 {
        _mm_set1_epi32((1 << 18) + 16)
    } else {
        _mm_set1_epi32((1 << 16) + 4)
    };
    let zero = _mm_setzero_si128();

    let mut x = 0usize;
    while x < w {
        let p0 = mem::load_i16x8(mem::chunk::<i16, 8>(pad, x));
        let p1 = mem::load_i16x8(mem::chunk::<i16, 8>(pad, x + 1));
        let p2 = mem::load_i16x8(mem::chunk::<i16, 8>(pad, x + 2));
        let p3 = mem::load_i16x8(mem::chunk::<i16, 8>(pad, x + 3));
        let p4 = mem::load_i16x8(mem::chunk::<i16, 8>(pad, x + 4));
        let p5 = mem::load_i16x8(mem::chunk::<i16, 8>(pad, x + 5));
        let p6 = mem::load_i16x8(mem::chunk::<i16, 8>(pad, x + 6));

        let p23_lo = _mm_unpacklo_epi16(p2, p3);
        let p23_hi = _mm_unpackhi_epi16(p2, p3);
        let p45_lo = _mm_unpacklo_epi16(p4, p5);
        let p45_hi = _mm_unpackhi_epi16(p4, p5);

        let mut acc_lo = _mm_add_epi32(
            base_const,
            _mm_add_epi32(_mm_madd_epi16(p23_lo, f23), _mm_madd_epi16(p45_lo, f45)),
        );
        let mut acc_hi = _mm_add_epi32(
            base_const,
            _mm_add_epi32(_mm_madd_epi16(p23_hi, f23), _mm_madd_epi16(p45_hi, f45)),
        );

        if TAP_IDX == 0 {
            let p01_lo = _mm_unpacklo_epi16(p0, p1);
            let p01_hi = _mm_unpackhi_epi16(p0, p1);
            let p6z_lo = _mm_unpacklo_epi16(p6, zero);
            let p6z_hi = _mm_unpackhi_epi16(p6, zero);
            acc_lo = _mm_add_epi32(
                acc_lo,
                _mm_add_epi32(_mm_madd_epi16(p01_lo, f01), _mm_madd_epi16(p6z_lo, f6z)),
            );
            acc_hi = _mm_add_epi32(
                acc_hi,
                _mm_add_epi32(_mm_madd_epi16(p01_hi, f01), _mm_madd_epi16(p6z_hi, f6z)),
            );
        } else {
            let p01_lo = _mm_unpacklo_epi16(zero, p1);
            let p01_hi = _mm_unpackhi_epi16(zero, p1);
            acc_lo = _mm_add_epi32(acc_lo, _mm_madd_epi16(p01_lo, f1z));
            acc_hi = _mm_add_epi32(acc_hi, _mm_madd_epi16(p01_hi, f1z));
        }

        let (s_lo, s_hi) = if BPC == 12 {
            (_mm_srai_epi32::<5>(acc_lo), _mm_srai_epi32::<5>(acc_hi))
        } else {
            (_mm_srai_epi32::<3>(acc_lo), _mm_srai_epi32::<3>(acc_hi))
        };
        let packed = _mm_max_epi16(_mm_packs_epi32(s_lo, s_hi), zero);

        mem::store_i16x8(mem::chunk_mut::<i16, 8>(out, x), packed);
        x += 8;
    }
}

/// `wiener_filter_v` — 8 piksel/adım SSSE3 (`_mm_madd_epi16`).
#[target_feature(enable = "ssse3")]
#[inline]
fn wiener_filter_v_rows_ssse3<const BPC: u32, const TAP_IDX: usize>(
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
    let f01 = _mm_set1_epi32(pack_f_pair(fv[0], fv[1]));
    let f1z = _mm_set1_epi32(pack_f_pair(0, fv[1]));
    let f23 = _mm_set1_epi32(pack_f_pair(fv[2], fv[3]));
    let f45 = _mm_set1_epi32(pack_f_pair(fv[4], fv[5]));
    let f6z = _mm_set1_epi32(pack_f_pair(fv[6], 0));
    let _ = if TAP_IDX == 0 { f1z } else { (f01, f6z).0 };

    let round_bits_v = if BPC == 12 { 9 } else { 11 };
    let rounding_off_v = 1i32 << (round_bits_v - 1);
    let round_offset = 1i32 << (BPC as i32 + round_bits_v - 1);
    let const_off = -round_offset + rounding_off_v;
    let v_const = _mm_set1_epi32(const_off);
    let zero = _mm_setzero_si128();
    let max_px = _mm_set1_epi16(((1i32 << BPC) - 1) as i16);

    let mut x = 0usize;
    while x < w {
        let h1 = mem::load_i16x8(mem::chunk::<i16, 8>(r1, x));
        let h2 = mem::load_i16x8(mem::chunk::<i16, 8>(r2, x));
        let h3 = mem::load_i16x8(mem::chunk::<i16, 8>(r3, x));
        let h4 = mem::load_i16x8(mem::chunk::<i16, 8>(r4, x));
        let h5 = mem::load_i16x8(mem::chunk::<i16, 8>(r5, x));

        let h23_lo = _mm_unpacklo_epi16(h2, h3);
        let h23_hi = _mm_unpackhi_epi16(h2, h3);
        let h45_lo = _mm_unpacklo_epi16(h4, h5);
        let h45_hi = _mm_unpackhi_epi16(h4, h5);

        let mut acc_lo = _mm_add_epi32(
            v_const,
            _mm_add_epi32(_mm_madd_epi16(h23_lo, f23), _mm_madd_epi16(h45_lo, f45)),
        );
        let mut acc_hi = _mm_add_epi32(
            v_const,
            _mm_add_epi32(_mm_madd_epi16(h23_hi, f23), _mm_madd_epi16(h45_hi, f45)),
        );

        if TAP_IDX == 0 {
            let h0 = mem::load_i16x8(mem::chunk::<i16, 8>(r0, x));
            let h6 = mem::load_i16x8(mem::chunk::<i16, 8>(r6, x));
            let h01_lo = _mm_unpacklo_epi16(h0, h1);
            let h01_hi = _mm_unpackhi_epi16(h0, h1);
            let h6z_lo = _mm_unpacklo_epi16(h6, zero);
            let h6z_hi = _mm_unpackhi_epi16(h6, zero);
            acc_lo = _mm_add_epi32(
                acc_lo,
                _mm_add_epi32(_mm_madd_epi16(h01_lo, f01), _mm_madd_epi16(h6z_lo, f6z)),
            );
            acc_hi = _mm_add_epi32(
                acc_hi,
                _mm_add_epi32(_mm_madd_epi16(h01_hi, f01), _mm_madd_epi16(h6z_hi, f6z)),
            );
        } else {
            let h01_lo = _mm_unpacklo_epi16(zero, h1);
            let h01_hi = _mm_unpackhi_epi16(zero, h1);
            acc_lo = _mm_add_epi32(acc_lo, _mm_madd_epi16(h01_lo, f1z));
            acc_hi = _mm_add_epi32(acc_hi, _mm_madd_epi16(h01_hi, f1z));
        }

        let (s_lo, s_hi) = if BPC == 12 {
            (_mm_srai_epi32::<9>(acc_lo), _mm_srai_epi32::<9>(acc_hi))
        } else {
            (_mm_srai_epi32::<11>(acc_lo), _mm_srai_epi32::<11>(acc_hi))
        };
        let p = _mm_min_epi16(_mm_max_epi16(_mm_packs_epi32(s_lo, s_hi), zero), max_px);
        sakla_px(dst, row_off + 2 * x, p, w - x);
        x += 8;
    }
}

struct WienerStateSsse3 {
    hor: [[i16; REST_UNIT_STRIDE]; 6],
    tmp: [i16; REST_UNIT_STRIDE],
    pad: [i16; PAD_CAP],
    ptrs: [usize; 7],
}

impl WienerStateSsse3 {
    #[target_feature(enable = "ssse3")]
    fn filter_h<const BPC: u32, const TAP_IDX: usize>(
        &mut self,
        c: &Ctx<'_>,
        dst: &[u8],
        row: RowRef,
        r: usize,
        fh: &[i16; 8],
    ) {
        c.stage_row(dst, row, 3, &mut self.pad);
        wiener_filter_h_ssse3::<BPC, TAP_IDX>(&mut self.hor[r], &self.pad, fh, c.w);
    }

    #[target_feature(enable = "ssse3")]
    fn filter_v<const BPC: u32, const TAP_IDX: usize>(
        &mut self,
        dst: &mut [u8],
        c: &Ctx<'_>,
        p_row: usize,
        fv: &[i16; 8],
    ) {
        let [p0, p1, p2, p3, p4, p5, _] = self.ptrs;
        let (r0, r1, r2, r3, r4, r5) = (
            &self.hor[p0],
            &self.hor[p1],
            &self.hor[p2],
            &self.hor[p3],
            &self.hor[p4],
            &self.hor[p5],
        );
        wiener_filter_v_rows_ssse3::<BPC, TAP_IDX>(
            dst,
            p_row * c.stride,
            c.w,
            r0,
            r1,
            r2,
            r3,
            r4,
            r5,
            r5,
            fv,
        );
        self.ptrs.copy_within(1..6, 0);
    }

    #[target_feature(enable = "ssse3")]
    fn filter_hv<const BPC: u32, const TAP_IDX: usize>(
        &mut self,
        dst: &mut [u8],
        c: &Ctx<'_>,
        p_row: usize,
        row: RowRef,
        filter: &[[i16; 8]; 2],
    ) {
        c.stage_row(dst, row, 3, &mut self.pad);
        wiener_filter_h_ssse3::<BPC, TAP_IDX>(&mut self.tmp, &self.pad, &filter[0], c.w);
        let [p0, p1, p2, p3, p4, p5, p6] = self.ptrs;
        wiener_filter_v_rows_ssse3::<BPC, TAP_IDX>(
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

#[target_feature(enable = "ssse3")]
fn wiener_16bpc_ssse3_giris<const BPC: u32, const TAP_IDX: usize>(
    dst: &mut [u8],
    c: &Ctx<'_>,
    h: usize,
    filter: &[[i16; 8]; 2],
) {
    let fh = &filter[0];
    let fv = &filter[1];
    let mut st = WienerStateSsse3 {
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
// SGR 10-bpc SSSE3 çekirdekleri (0 SSE4.1 yönergesi!)
// ---------------------------------------------------------------------------

#[target_feature(enable = "ssse3")]
#[inline]
fn store_i32x4(dst: &mut [i32; 4], v: __m128i) {
    // `mem::store_u8x16` veya `store_i16x8` ile aynı 16 bayt hizasız saklama:
    let mut b = [0u8; 16];
    mem::store_u8x16(&mut b, v);
    for (i, slot) in dst.iter_mut().enumerate() {
        *slot = i32::from_le_bytes([b[4 * i], b[4 * i + 1], b[4 * i + 2], b[4 * i + 3]]);
    }
}

#[target_feature(enable = "ssse3")]
#[inline]
fn load_i32x4(src: &[i32; 4]) -> __m128i {
    let mut b = [0u8; 16];
    for (i, &val) in src.iter().enumerate() {
        b[4 * i..4 * i + 4].copy_from_slice(&val.to_le_bytes());
    }
    mem::load_u8x16(&b)
}

/// Kare toplamı terimi: `a² + b²`, doğal sırada iki yarı.
#[target_feature(enable = "ssse3")]
#[inline]
fn kare2(a: __m128i, b: __m128i) -> (__m128i, __m128i) {
    let (lo, hi) = (_mm_unpacklo_epi16(a, b), _mm_unpackhi_epi16(a, b));
    (_mm_madd_epi16(lo, lo), _mm_madd_epi16(hi, hi))
}

/// Yatay toplamın çıktı satırları (`s`, `q`; bkz. [`Toplam`]).
type YatayCikti<'a> = Option<(&'a mut [i16; BUF_STRIDE], &'a mut [i32; BUF_STRIDE])>;

/// Bir satırın yatay 3'lü ve / ya da 5'li kutu toplamları ve kare toplamları (AVX2 `yatay`'ın 128
/// bit karşılığı); `w + 2` sütun, 8'er.
#[target_feature(enable = "ssse3")]
#[inline]
fn yatay(mut uc: YatayCikti<'_>, mut bes: YatayCikti<'_>, pad: &[i16; PAD_CAP], w: usize) {
    let z = _mm_setzero_si128();
    for j in (0..w + 2).step_by(8) {
        let t = |k: usize| mem::load_i16x8(mem::chunk::<i16, 8>(pad, j + k));
        let (t1, t2, t3) = (t(1), t(2), t(3));
        let s = _mm_add_epi16(_mm_add_epi16(t1, t2), t3);
        let (a, b) = (kare2(t1, t3), kare2(t2, z));
        let q = (_mm_add_epi32(a.0, b.0), _mm_add_epi32(a.1, b.1));
        if let Some((s3, q3)) = uc.as_mut().map(|(s, q)| (&mut s[..], &mut q[..])) {
            mem::store_i16x8(mem::chunk_mut::<i16, 8>(s3, j), s);
            store_i32x4(mem::chunk_mut::<i32, 4>(q3, j), q.0);
            store_i32x4(mem::chunk_mut::<i32, 4>(q3, j + 4), q.1);
        }
        if let Some((s5, q5)) = bes.as_mut().map(|(s, q)| (&mut s[..], &mut q[..])) {
            let (t0, t4) = (t(0), t(4));
            let s = _mm_add_epi16(_mm_add_epi16(s, t0), t4);
            let a = kare2(t0, t4);
            mem::store_i16x8(mem::chunk_mut::<i16, 8>(s5, j), s);
            store_i32x4(mem::chunk_mut::<i32, 4>(q5, j), _mm_add_epi32(q.0, a.0));
            store_i32x4(mem::chunk_mut::<i32, 4>(q5, j + 4), _mm_add_epi32(q.1, a.1));
        }
    }
}

/// `N` satırlık dikey toplam ve a/b satırı; değerler ve `2¹⁵` yuvarlama payı AVX2 `dikey` ile
/// aynıdır. `vs`: `s` her sözcükte (`s < 2¹⁶`, girişte denetlenir).
#[target_feature(enable = "ssse3")]
#[inline]
fn dikey<const BPC: u32, const N: usize, const ALAN: i32>(
    t: &Toplam<N>,
    sp: &[usize; N],
    ham: &mut Ham,
    w: usize,
    s: u32,
) {
    const { assert!(N == 3 || N == 5) };
    let z = _mm_setzero_si128();
    let bir = _mm_set1_epi16(1);
    let vs = _mm_set1_epi16(s as u16 as i16);
    let vob = _mm_set1_epi32(if N == 5 { 164 } else { 455 });
    let yuv = _mm_set1_epi32((1 << 11) + (1 << 15));
    for j in (0..w + 2).step_by(8) {
        let ss = |k: usize| mem::load_i16x8(mem::chunk::<i16, 8>(&t.s[sp[k]], j));
        let qq = |k: usize, o: usize| load_i32x4(mem::chunk::<i32, 4>(&t.q[sp[k]], j + o));
        let (mut q0, mut q1) = (qq(0, 0), qq(0, 4));
        for k in 1..N {
            q0 = _mm_add_epi32(q0, qq(k, 0));
            q1 = _mm_add_epi32(q1, qq(k, 4));
        }
        let (r0, r1, b0, b1) = if BPC == 12 && N == 5 {
            // Σ ≤ 25 · 4095 16 bite sığmaz: satır çiftleri `pmaddwd(·, 1)` ile toplanır.
            let cift = |a: __m128i, b: __m128i| {
                (
                    _mm_madd_epi16(_mm_unpacklo_epi16(a, b), bir),
                    _mm_madd_epi16(_mm_unpackhi_epi16(a, b), bir),
                )
            };
            let (a, b, c) = (cift(ss(0), ss(1)), cift(ss(2), ss(3)), cift(ss(4 % N), z));
            let r0 = _mm_add_epi32(_mm_add_epi32(a.0, b.0), c.0);
            let r1 = _mm_add_epi32(_mm_add_epi32(a.1, b.1), c.1);
            let yb = _mm_set1_epi32(8);
            (
                r0,
                r1,
                _mm_srli_epi32::<4>(_mm_add_epi32(r0, yb)),
                _mm_srli_epi32::<4>(_mm_add_epi32(r1, yb)),
            )
        } else {
            // Σ ≤ 25 · 1023 ya da 9 · 4095: işaretsiz 16 bit.
            let mut r = ss(0);
            for k in 1..N {
                r = _mm_add_epi16(r, ss(k));
            }
            let b = if BPC == 12 {
                _mm_srli_epi16::<4>(_mm_add_epi16(r, _mm_set1_epi16(8)))
            } else {
                _mm_srli_epi16::<2>(_mm_add_epi16(r, _mm_set1_epi16(2)))
            };
            (
                _mm_unpacklo_epi16(r, z),
                _mm_unpackhi_epi16(r, z),
                _mm_unpacklo_epi16(b, z),
                _mm_unpackhi_epi16(b, z),
            )
        };
        let (a0, a1) = if BPC == 12 {
            let ya = _mm_set1_epi32(128);
            (
                _mm_srli_epi32::<8>(_mm_add_epi32(q0, ya)),
                _mm_srli_epi32::<8>(_mm_add_epi32(q1, ya)),
            )
        } else {
            let ya = _mm_set1_epi32(8);
            (
                _mm_srli_epi32::<4>(_mm_add_epi32(q0, ya)),
                _mm_srli_epi32::<4>(_mm_add_epi32(q1, ya)),
            )
        };
        // `b ≤ 6399`: dword'ün üst yarısı sıfır, `pmaddwd(b, b) = b²`.
        let x0 = x_by_x4::<ALAN>(a0, _mm_madd_epi16(b0, b0), vs);
        let x1 = x_by_x4::<ALAN>(a1, _mm_madd_epi16(b1, b1), vs);
        // `x · Σ · one_by_x` 32 bitte: bir çarpan 16 bite sığar (5×5: `x · 164 ≤ 41 820`;
        // 3×3: `Σ ≤ 36 855`), öteki dword'dür ([`mulld16`]).
        let olcek = |x: __m128i, r: __m128i| {
            let xo = _mm_madd_epi16(x, vob);
            let (m, d) = if N == 5 { (xo, r) } else { (r, xo) };
            let t = mulld16(d, _mm_or_si128(m, _mm_slli_epi32::<16>(m)));
            _mm_srli_epi32::<12>(_mm_add_epi32(t, yuv))
        };
        mem::store_i16x8(
            mem::chunk_mut::<i16, 8>(&mut ham.x, j),
            _mm_packs_epi32(x0, x1),
        );
        store_i32x4(mem::chunk_mut::<i32, 4>(&mut ham.b, j), olcek(x0, r0));
        store_i32x4(mem::chunk_mut::<i32, 4>(&mut ham.b, j + 4), olcek(x1, r1));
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

/// Ham satırdan 5×5 komşu toplamları (`w` sütun).
#[target_feature(enable = "ssse3")]
#[inline]
fn komsu5(ham: &Ham, k: &mut Komsu<2>, yuva: usize, w: usize) {
    let (kx, kb) = (&mut k.x[yuva], &mut k.b[yuva]);
    for i in (0..w).step_by(8) {
        let x = |o: usize| mem::load_i16x8(mem::chunk::<i16, 8>(&ham.x, i + o));
        let v = k565!(_mm_add_epi16, _mm_slli_epi16, x(0), x(1), x(2));
        mem::store_i16x8(mem::chunk_mut::<i16, 8>(kx, i), v);
        for i in [i, i + 4] {
            let b = |o: usize| load_i32x4(mem::chunk::<i32, 4>(&ham.b, i + o));
            let v = k565!(_mm_add_epi32, _mm_slli_epi32, b(0), b(1), b(2));
            store_i32x4(mem::chunk_mut::<i32, 4>(kb, i), v);
        }
    }
}

/// Ham satırdan 3×3 komşu toplamları (`w` sütun): orta satır ve üst / alt satır ağırlıkları.
#[target_feature(enable = "ssse3")]
#[inline]
fn komsu3(ab: &mut Ab3, yuva: usize, w: usize) {
    let ham = &ab.ham;
    let (ox, ob) = (&mut ab.orta.x[yuva], &mut ab.orta.b[yuva]);
    let (yx, yb) = (&mut ab.yan.x[yuva], &mut ab.yan.b[yuva]);
    for i in (0..w).step_by(8) {
        let x = |o: usize| mem::load_i16x8(mem::chunk::<i16, 8>(&ham.x, i + o));
        let (o, y) = k444_343!(
            _mm_add_epi16,
            _mm_sub_epi16,
            _mm_slli_epi16,
            x(0),
            x(1),
            x(2)
        );
        mem::store_i16x8(mem::chunk_mut::<i16, 8>(ox, i), o);
        mem::store_i16x8(mem::chunk_mut::<i16, 8>(yx, i), y);
        for i in [i, i + 4] {
            let b = |o: usize| load_i32x4(mem::chunk::<i32, 4>(&ham.b, i + o));
            let (o, y) = k444_343!(
                _mm_add_epi32,
                _mm_sub_epi32,
                _mm_slli_epi32,
                b(0),
                b(1),
                b(2)
            );
            store_i32x4(mem::chunk_mut::<i32, 4>(ob, i), o);
            store_i32x4(mem::chunk_mut::<i32, 4>(yb, i), y);
        }
    }
}

/// 3×3 halkasına yeni a/b satırı (`out` yuvası); toplam halkası bir satır ilerler.
#[target_feature(enable = "ssse3")]
#[inline]
fn box3_vert_ssse3<const BPC: u32>(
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
#[target_feature(enable = "ssse3")]
#[inline]
fn box5_vert_ssse3<const BPC: u32>(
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

/// `src[at..]`'ten ilk `min(n, 8)` piksel; `n < 8` ise kalanı sıfırdır ve okunmaz.
#[target_feature(enable = "ssse3")]
#[inline]
fn yukle_px(src: &[u8], at: usize, n: usize) -> __m128i {
    if n >= 8 {
        return mem::load_u8x16(mem::chunk::<u8, 16>(src, at));
    }
    let mut t = [0u8; 16];
    t[..2 * n].copy_from_slice(&src[at..at + 2 * n]);
    mem::load_u8x16(&t)
}

/// `v`'nin ilk `min(n, 8)` pikselini `dst[at..]`'e yazar; fazlası yazılmaz.
#[target_feature(enable = "ssse3")]
#[inline]
fn sakla_px(dst: &mut [u8], at: usize, v: __m128i, n: usize) {
    if n >= 8 {
        mem::store_u8x16(mem::chunk_mut::<u8, 16>(dst, at), v);
        return;
    }
    let mut t = [0u8; 16];
    mem::store_u8x16(&mut t, v);
    dst[at..at + 2 * n].copy_from_slice(&t[..2 * n]);
}

/// `(b − x · px) >> SH`, doğal sırada iki yarı (`x ≤ 32 · 255`, `px ≤ 4095`).
#[target_feature(enable = "ssse3")]
#[inline]
fn sapma<const SH: i32>(px: __m128i, x: __m128i, b: (__m128i, __m128i)) -> (__m128i, __m128i) {
    let (dus, yuk) = (_mm_mullo_epi16(x, px), _mm_mulhi_epu16(x, px));
    (
        _mm_srai_epi32::<SH>(_mm_sub_epi32(b.0, _mm_unpacklo_epi16(dus, yuk))),
        _mm_srai_epi32::<SH>(_mm_sub_epi32(b.1, _mm_unpackhi_epi16(dus, yuk))),
    )
}

/// `t0 · w0 + t1 · w1` (`|t| < 2¹⁷`, `|w| < 2⁹`) `pmaddwd` ile: `t = H · 64 + L` (`L = t & 63`,
/// `H = t >> 6`) ve `t · w = L · w + H · 64w`.
#[target_feature(enable = "ssse3")]
#[inline]
fn genis_carp(t0: __m128i, t1: __m128i, w0: i32, w1: i32) -> __m128i {
    let cift = |a: i32, b: i32| _mm_set1_epi32((a & 0xffff) | (b << 16));
    let (m63, m16) = (_mm_set1_epi32(63), _mm_set1_epi32(0xffff));
    let l = _mm_or_si128(
        _mm_and_si128(t0, m63),
        _mm_slli_epi32::<16>(_mm_and_si128(t1, m63)),
    );
    let h = _mm_or_si128(
        _mm_and_si128(_mm_srai_epi32::<6>(t0), m16),
        _mm_slli_epi32::<16>(_mm_srai_epi32::<6>(t1)),
    );
    _mm_add_epi32(
        _mm_madd_epi16(l, cift(w0, w1)),
        _mm_madd_epi16(h, cift(w0 << 6, w1 << 6)),
    )
}

/// `px + ((t · w + 2¹⁰) >> 11)`, `[0, 2^BPC)`'ye kırpılır. 10 bitte `|t| ≤ 16 320`:
/// `pmulhrsw(t, 16w) = (t · 16w + 2¹⁴) >> 15`.
#[target_feature(enable = "ssse3")]
#[inline]
fn ekle1<const BPC: u32>(px: __m128i, t: (__m128i, __m128i), w: i32) -> __m128i {
    let d = if BPC == 10 {
        _mm_mulhrs_epi16(_mm_packs_epi32(t.0, t.1), _mm_set1_epi16((w << 4) as i16))
    } else {
        let (z, yuv) = (_mm_setzero_si128(), _mm_set1_epi32(1 << 10));
        let f = |t| _mm_srai_epi32::<11>(_mm_add_epi32(genis_carp(t, z, w, 0), yuv));
        _mm_packs_epi32(f(t.0), f(t.1))
    };
    kirp::<BPC>(_mm_adds_epi16(px, d))
}

/// `px + ((t5 · w0 + t3 · w1 + 2¹⁰) >> 11)`, `[0, 2^BPC)`'ye kırpılır.
#[target_feature(enable = "ssse3")]
#[inline]
fn ekle2<const BPC: u32>(
    px: __m128i,
    t5: (__m128i, __m128i),
    t3: (__m128i, __m128i),
    w0: i32,
    w1: i32,
) -> __m128i {
    let (d0, d1) = if BPC == 10 {
        let vw = _mm_set1_epi32((w0 & 0xffff) | (w1 << 16));
        let (a, b) = (_mm_packs_epi32(t5.0, t5.1), _mm_packs_epi32(t3.0, t3.1));
        (
            _mm_madd_epi16(_mm_unpacklo_epi16(a, b), vw),
            _mm_madd_epi16(_mm_unpackhi_epi16(a, b), vw),
        )
    } else {
        (
            genis_carp(t5.0, t3.0, w0, w1),
            genis_carp(t5.1, t3.1, w0, w1),
        )
    };
    let yuv = _mm_set1_epi32(1 << 10);
    let son = |v| _mm_srai_epi32::<11>(_mm_add_epi32(v, yuv));
    kirp::<BPC>(_mm_adds_epi16(px, _mm_packs_epi32(son(d0), son(d1))))
}

#[target_feature(enable = "ssse3")]
#[inline]
fn kirp<const BPC: u32>(v: __m128i) -> __m128i {
    _mm_min_epi16(
        _mm_max_epi16(v, _mm_setzero_si128()),
        _mm_set1_epi16((1 << BPC) - 1),
    )
}

/// Halka satırlarından toplam: `x` ve `b` yarıları (`i` = 8 sütunluk parça).
macro_rules! halka {
    ($i:expr, $k0:expr, $y0:expr $(, $k:expr, $y:expr)*) => {{
        let i: usize = $i;
        #[allow(unused_mut)]
        let mut x = mem::load_i16x8(mem::chunk::<i16, 8>(&$k0.x[$y0], i));
        #[allow(unused_mut)]
        let mut b0 = load_i32x4(mem::chunk::<i32, 4>(&$k0.b[$y0], i));
        #[allow(unused_mut)]
        let mut b1 = load_i32x4(mem::chunk::<i32, 4>(&$k0.b[$y0], i + 4));
        $(
            x = _mm_add_epi16(x, mem::load_i16x8(mem::chunk::<i16, 8>(&$k.x[$y], i)));
            b0 = _mm_add_epi32(b0, load_i32x4(mem::chunk::<i32, 4>(&$k.b[$y], i)));
            b1 = _mm_add_epi32(b1, load_i32x4(mem::chunk::<i32, 4>(&$k.b[$y], i + 4)));
        )*
        (x, (b0, b1))
    }};
}

/// 3×3 çıktı satırı.
#[target_feature(enable = "ssse3")]
#[inline]
fn finish1_ssse3<const BPC: u32>(
    dst: &mut [u8],
    c: &Ctx<'_>,
    dst_row: &mut usize,
    ab: &Ab3,
    ap: &mut [usize; 3],
    w1: i32,
) {
    let satir = *dst_row * c.stride;
    for i in (0..c.w).step_by(8) {
        let (at, n) = (satir + 2 * i, c.w - i);
        let px = yukle_px(dst, at, n);
        let (x, b) = halka!(i, ab.yan, ap[0], ab.orta, ap[1], ab.yan, ap[2]);
        sakla_px(dst, at, ekle1::<BPC>(px, sapma::<9>(px, x, b), w1), n);
    }
    *dst_row += 1;
    ap.rotate_left(1);
}

/// 5×5 çıktı satırları: çift satır iki halka satırından, tek satır (`h > 1`) yenisinden.
#[target_feature(enable = "ssse3")]
#[inline]
fn finish2_ssse3<const BPC: u32>(
    dst: &mut [u8],
    c: &Ctx<'_>,
    dst_row: &mut usize,
    ab: &Ab5,
    ap: &mut [usize; 2],
    h: usize,
    w0: i32,
) {
    let satir = *dst_row * c.stride;
    for i in (0..c.w).step_by(8) {
        let (at, n) = (satir + 2 * i, c.w - i);
        let px = yukle_px(dst, at, n);
        let (x, b) = halka!(i, ab.k, ap[0], ab.k, ap[1]);
        sakla_px(dst, at, ekle1::<BPC>(px, sapma::<9>(px, x, b), w0), n);
        if h > 1 {
            let at = at + c.stride;
            let px = yukle_px(dst, at, n);
            let (x, b) = halka!(i, ab.k, ap[1]);
            sakla_px(dst, at, ekle1::<BPC>(px, sapma::<8>(px, x, b), w0), n);
        }
    }
    *dst_row += h;
    ap.rotate_left(1);
}

/// Karma süzgecin çıktı satırları (5×5 ve 3×3 sapmalarının ağırlıklı toplamı).
#[target_feature(enable = "ssse3")]
#[inline]
fn finish_mix_ssse3<const BPC: u32>(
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
    let satir = *dst_row * c.stride;
    for i in (0..c.w).step_by(8) {
        let (at, n) = (satir + 2 * i, c.w - i);
        let px = yukle_px(dst, at, n);
        let (x, b) = halka!(i, ab5.k, ap5[0], ab5.k, ap5[1]);
        let t5 = sapma::<9>(px, x, b);
        let (x, b) = halka!(i, ab3.yan, ap3[0], ab3.orta, ap3[1], ab3.yan, ap3[2]);
        let t3 = sapma::<9>(px, x, b);
        sakla_px(dst, at, ekle2::<BPC>(px, t5, t3, w0, w1), n);
        if h > 1 {
            let at = at + c.stride;
            let px = yukle_px(dst, at, n);
            let (x, b) = halka!(i, ab5.k, ap5[1]);
            let t5 = sapma::<8>(px, x, b);
            let (x, b) = halka!(i, ab3.yan, ap3[1], ab3.orta, ap3[2], ab3.yan, ap3[3]);
            let t3 = sapma::<9>(px, x, b);
            sakla_px(dst, at, ekle2::<BPC>(px, t5, t3, w0, w1), n);
        }
    }
    *dst_row += h;
    ap5.rotate_left(1);
    ap3.rotate_left(1);
}

#[target_feature(enable = "ssse3")]
fn sgr_3x3_ssse3_giris<const BPC: u32>(dst: &mut [u8], c: &Ctx<'_>, h: usize, s1: u32, w1: i32) {
    #[cfg(feature = "std")]
    sgr_ara_ile(|ara| sgr_3x3_ssse3_govde::<BPC>(dst, c, h, s1, w1, &mut ara.t3, &mut ara.ab3));
    #[cfg(not(feature = "std"))]
    sgr_3x3_ssse3_govde::<BPC>(dst, c, h, s1, w1, &mut Toplam::new(), &mut Ab3::new());
}

/// [`sgr_3x3_ssse3_giris`] gövdesi; satır tamponları dışarıdan gelir (`SgrAra`).
#[target_feature(enable = "ssse3")]
fn sgr_3x3_ssse3_govde<const BPC: u32>(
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
            box3_vert_ssse3::<BPC>(sums, &mut sp, ab, ap[2], w, s1);
            sr += 1;
            ap.rotate_left(1);
            h -= 1;
            if h == 0 {
                break 'akis Kuyruk::Vert1;
            }
            row_h(sums, dst, RowRef::Main(sr), sp[2]);
            box3_vert_ssse3::<BPC>(sums, &mut sp, ab, ap[2], w, s1);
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
            box3_vert_ssse3::<BPC>(sums, &mut sp, ab, ap[2], w, s1);
            ap.rotate_left(1);
            h -= 1;
            if h == 0 {
                break 'akis Kuyruk::Vert1;
            }
            sp[2] = 1;
            row_h(sums, dst, RowRef::Main(sr), sp[2]);
            box3_vert_ssse3::<BPC>(sums, &mut sp, ab, ap[2], w, s1);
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
            box3_vert_ssse3::<BPC>(sums, &mut sp, ab, ap[2], w, s1);
            sr += 1;
            finish1_ssse3::<BPC>(dst, c, &mut dr, ab, &mut ap, w1);
            h -= 1;
            if h == 0 {
                break;
            }
        }

        if !c.edges.contains(LrEdgeFlags::HAVE_BOTTOM) {
            break 'akis Kuyruk::Vert2;
        }
        row_h(sums, dst, RowRef::Lpf(6), sp[2]);
        box3_vert_ssse3::<BPC>(sums, &mut sp, ab, ap[2], w, s1);
        finish1_ssse3::<BPC>(dst, c, &mut dr, ab, &mut ap, w1);
        row_h(sums, dst, RowRef::Lpf(7), sp[2]);
        box3_vert_ssse3::<BPC>(sums, &mut sp, ab, ap[2], w, s1);
        finish1_ssse3::<BPC>(dst, c, &mut dr, ab, &mut ap, w1);
        Kuyruk::Bitti
    };

    match kuyruk {
        Kuyruk::Bitti => return,
        Kuyruk::Vert2 => {
            sp[2] = sp[1];
            box3_vert_ssse3::<BPC>(sums, &mut sp, ab, ap[2], w, s1);
            finish1_ssse3::<BPC>(dst, c, &mut dr, ab, &mut ap, w1);
        }
        Kuyruk::Vert1 => {
            sp[2] = sp[1];
            box3_vert_ssse3::<BPC>(sums, &mut sp, ab, ap[2], w, s1);
            ap.rotate_left(1);
        }
    }
    sp[2] = sp[1];
    box3_vert_ssse3::<BPC>(sums, &mut sp, ab, ap[2], w, s1);
    finish1_ssse3::<BPC>(dst, c, &mut dr, ab, &mut ap, w1);
}

#[target_feature(enable = "ssse3")]
fn sgr_5x5_ssse3_giris<const BPC: u32>(dst: &mut [u8], c: &Ctx<'_>, h: usize, s0: u32, w0: i32) {
    #[cfg(feature = "std")]
    sgr_ara_ile(|ara| sgr_5x5_ssse3_govde::<BPC>(dst, c, h, s0, w0, &mut ara.t5, &mut ara.ab5));
    #[cfg(not(feature = "std"))]
    sgr_5x5_ssse3_govde::<BPC>(dst, c, h, s0, w0, &mut Toplam::new(), &mut Ab5::new());
}

/// [`sgr_5x5_ssse3_giris`] gövdesi; satır tamponları dışarıdan gelir (`SgrAra`).
#[target_feature(enable = "ssse3")]
fn sgr_5x5_ssse3_govde<const BPC: u32>(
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
            box5_vert_ssse3::<BPC>(sums, &mut sp, ab, ap[1], w, s0);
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
            box5_vert_ssse3::<BPC>(sums, &mut sp, ab, ap[1], w, s0);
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
            box5_vert_ssse3::<BPC>(sums, &mut sp, ab, ap[1], w, s0);
            finish2_ssse3::<BPC>(dst, c, &mut dr, ab, &mut ap, 2, w0);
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
            box5_vert_ssse3::<BPC>(sums, &mut sp, ab, ap[1], w, s0);
            finish2_ssse3::<BPC>(dst, c, &mut dr, ab, &mut ap, 2, w0);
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
            box5_vert_ssse3::<BPC>(sums, &mut sp, ab, ap[1], w, s0);
            finish2_ssse3::<BPC>(dst, c, &mut dr, ab, &mut ap, 2, w0);
            true
        }
        Kuyruk::Vert1 => {
            sp[4] = sp[3];
            box5_vert_ssse3::<BPC>(sums, &mut sp, ab, ap[1], w, s0);
            ap.rotate_left(1);
            true
        }
    };
    if output_1 {
        sp[3] = sp[2];
        sp[4] = sp[2];
        box5_vert_ssse3::<BPC>(sums, &mut sp, ab, ap[1], w, s0);
        finish2_ssse3::<BPC>(dst, c, &mut dr, ab, &mut ap, 1, w0);
    } else {
        box5_vert_ssse3::<BPC>(sums, &mut sp, ab, ap[1], w, s0);
        finish2_ssse3::<BPC>(dst, c, &mut dr, ab, &mut ap, 2, w0);
    }
}

#[target_feature(enable = "ssse3")]
fn sgr_mix_ssse3_giris<const BPC: u32>(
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
        sgr_mix_ssse3_govde::<BPC>(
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
    sgr_mix_ssse3_govde::<BPC>(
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

/// [`sgr_mix_ssse3_giris`] gövdesi; satır tamponları dışarıdan gelir (`SgrAra`).
#[target_feature(enable = "ssse3")]
#[allow(clippy::too_many_arguments)]
fn sgr_mix_ssse3_govde<const BPC: u32>(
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
            box3_vert_ssse3::<BPC>(sums3, &mut sp3, ab3, ap3[3], w, s1);
            ap3.rotate_left(1);
            h -= 1;
            if h == 0 {
                break 'akis Kuyruk::Vert1;
            }
            row_h35(sums3, sums5, dst, RowRef::Main(sr), sp3[2], 3);
            sr += 1;
            box5_vert_ssse3::<BPC>(sums5, &mut sp5, ab5, ap5[1], w, s0);
            ap5.rotate_left(1);
            box3_vert_ssse3::<BPC>(sums3, &mut sp3, ab3, ap3[3], w, s1);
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
            box3_vert_ssse3::<BPC>(sums3, &mut sp3, ab3, ap3[3], w, s1);
            ap3.rotate_left(1);
            h -= 1;
            if h == 0 {
                break 'akis Kuyruk::Vert1;
            }
            sp5[4] = 1;
            sp3[2] = 1;
            row_h35(sums3, sums5, dst, RowRef::Main(sr), 1, 1);
            sr += 1;
            box5_vert_ssse3::<BPC>(sums5, &mut sp5, ab5, ap5[1], w, s0);
            ap5.rotate_left(1);
            box3_vert_ssse3::<BPC>(sums3, &mut sp3, ab3, ap3[3], w, s1);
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
            box3_vert_ssse3::<BPC>(sums3, &mut sp3, ab3, ap3[3], w, s1);
            ap3.rotate_left(1);
            h -= 1;
            if h == 0 {
                break 'akis Kuyruk::Odd;
            }
            row_h35(sums3, sums5, dst, RowRef::Main(sr), sp3[2], 3);
            sr += 1;
            box5_vert_ssse3::<BPC>(sums5, &mut sp5, ab5, ap5[1], w, s0);
            box3_vert_ssse3::<BPC>(sums3, &mut sp3, ab3, ap3[3], w, s1);
            finish_mix_ssse3::<BPC>(dst, c, &mut dr, ab5, &mut ap5, ab3, &mut ap3, 2, w0, w1);
            h -= 1;
            if h == 0 {
                break 'akis Kuyruk::Vert2;
            }
            sp5[3] = 4;
        }

        loop {
            row_h35(sums3, sums5, dst, RowRef::Main(sr), sp3[2], sp5[3]);
            sr += 1;
            box3_vert_ssse3::<BPC>(sums3, &mut sp3, ab3, ap3[3], w, s1);
            ap3.rotate_left(1);
            h -= 1;
            if h == 0 {
                break 'akis Kuyruk::Odd;
            }
            row_h35(sums3, sums5, dst, RowRef::Main(sr), sp3[2], sp5[4]);
            sr += 1;
            box5_vert_ssse3::<BPC>(sums5, &mut sp5, ab5, ap5[1], w, s0);
            box3_vert_ssse3::<BPC>(sums3, &mut sp3, ab3, ap3[3], w, s1);
            finish_mix_ssse3::<BPC>(dst, c, &mut dr, ab5, &mut ap5, ab3, &mut ap3, 2, w0, w1);
            h -= 1;
            if h == 0 {
                break;
            }
        }

        if !c.edges.contains(LrEdgeFlags::HAVE_BOTTOM) {
            break 'akis Kuyruk::Vert2;
        }
        row_h35(sums3, sums5, dst, RowRef::Lpf(6), sp3[2], sp5[3]);
        box3_vert_ssse3::<BPC>(sums3, &mut sp3, ab3, ap3[3], w, s1);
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
            box3_vert_ssse3::<BPC>(sums3, &mut sp3, ab3, ap3[3], w, s1);
            ap3.rotate_left(1);
            sp3[2] = sp3[1];
            false
        }
        Kuyruk::Odd => {
            sp5[4] = sp5[3];
            sp3[2] = sp3[1];
            box5_vert_ssse3::<BPC>(sums5, &mut sp5, ab5, ap5[1], w, s0);
            box3_vert_ssse3::<BPC>(sums3, &mut sp3, ab3, ap3[3], w, s1);
            finish_mix_ssse3::<BPC>(dst, c, &mut dr, ab5, &mut ap5, ab3, &mut ap3, 2, w0, w1);
            true
        }
        Kuyruk::Vert1 => {
            sp5[4] = sp5[3];
            sp3[2] = sp3[1];
            box5_vert_ssse3::<BPC>(sums5, &mut sp5, ab5, ap5[1], w, s0);
            ap5.rotate_left(1);
            box3_vert_ssse3::<BPC>(sums3, &mut sp3, ab3, ap3[3], w, s1);
            ap3.rotate_left(1);
            true
        }
    };
    if output_1 {
        sp5[3] = sp5[2];
        sp5[4] = sp5[2];
        sp3[2] = sp3[1];
        box5_vert_ssse3::<BPC>(sums5, &mut sp5, ab5, ap5[1], w, s0);
        box3_vert_ssse3::<BPC>(sums3, &mut sp3, ab3, ap3[3], w, s1);
        ap3.rotate_left(1);
        finish_mix_ssse3::<BPC>(dst, c, &mut dr, ab5, &mut ap5, ab3, &mut ap3, 1, w0, w1);
    } else {
        box5_vert_ssse3::<BPC>(sums5, &mut sp5, ab5, ap5[1], w, s0);
        box3_vert_ssse3::<BPC>(sums3, &mut sp3, ab3, ap3[3], w, s1);
        finish_mix_ssse3::<BPC>(dst, c, &mut dr, ab5, &mut ap5, ab3, &mut ap3, 2, w0, w1);
    }
}
