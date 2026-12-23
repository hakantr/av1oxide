//! SSSE3 16-bpc (`10/12` bit ortak) intra tahmin çekirdekleri (`22` kayıt / `44` yuva; P45 Adım 2).
//!
//! ## Kaynak eşlemesi (`dav1d` @ `99f3354`, salt-okunur)
//!
//! | Yuva | Sembol | Kaynak |
//! |---|---|---|
//! | `intra_pred[DC_PRED]` (`D01627`) | `dav1d_ipred_dc_16bpc_ssse3` | `src/x86/ipred16_sse.asm:178-429` |
//! | `intra_pred[VERT_PRED]` (`D01677`) | `dav1d_ipred_v_16bpc_ssse3` | `src/x86/ipred16_sse.asm:442-474` |
//! | `intra_pred[HOR_PRED]` (`D01638`) | `dav1d_ipred_h_16bpc_ssse3` | `src/x86/ipred16_sse.asm:476-563` |
//! | `intra_pred[LEFT_DC_PRED]` (`D01643`) | `dav1d_ipred_dc_left_16bpc_ssse3` | `src/x86/ipred16_sse.asm:127-176` |
//! | `intra_pred[TOP_DC_PRED]` (`D01672`) | `dav1d_ipred_dc_top_16bpc_ssse3` | `src/x86/ipred16_sse.asm:110-125` |
//! | `intra_pred[DC_128_PRED]` (`D01622`) | `dav1d_ipred_dc_128_16bpc_ssse3` | `src/x86/ipred16_sse.asm:430-440` |
//! | `intra_pred[Z1_PRED]` (`D01683`) | `dav1d_ipred_z1_16bpc_ssse3` | `src/x86/ipred16_sse.asm:921-1600` |
//! | `intra_pred[Z2_PRED]` (`D01689`) | `dav1d_ipred_z2_16bpc_ssse3` | `src/x86/ipred16_sse.asm:1635-2350` |
//! | `intra_pred[Z3_PRED]` (`D01695`) | `dav1d_ipred_z3_16bpc_ssse3` | `src/x86/ipred16_sse.asm:2352-3035` |
//! | `intra_pred[SMOOTH_PRED]` (`D01661`) | `dav1d_ipred_smooth_16bpc_ssse3` | `src/x86/ipred16_sse.asm:798-918` |
//! | `intra_pred[SMOOTH_V_PRED]` (`D01667`) | `dav1d_ipred_smooth_v_16bpc_ssse3` | `src/x86/ipred16_sse.asm:654-720` |
//! | `intra_pred[SMOOTH_H_PRED]` (`D01655`) | `dav1d_ipred_smooth_h_16bpc_ssse3` | `src/x86/ipred16_sse.asm:722-790` |
//! | `intra_pred[PAETH_PRED]` (`D01649`) | `dav1d_ipred_paeth_16bpc_ssse3` | `src/x86/ipred16_sse.asm:565-646` |
//! | `intra_pred[FILTER_PRED]` (`D01633`) | `dav1d_ipred_filter_16bpc_ssse3` | `src/x86/ipred16_sse.asm:3038-3178` |
//! | `cfl_ac[0..2]` (`D01593`/`D01597`/`D01601`) | `dav1d_ipred_cfl_ac_{420,422,444}_16bpc_ssse3` | `src/x86/ipred16_sse.asm:3485-3965` |
//! | `cfl_pred[0..3]` (`D01609`/`D01613`/`D01617`/`D01605`) | `dav1d_ipred_cfl{,_left,_top,_128}_16bpc_ssse3` | `src/x86/ipred16_sse.asm:3186-3483` |
//! | `pal_pred` (`D01701`) | `dav1d_pal_pred_16bpc_ssse3` | `src/x86/ipred16_sse.asm:3967-4103` |
//!
//! ## Yalıtım ve güvenlik (P34 / GUV-02 / GUV-04)
//!
//! - Bütün SIMD işlevleri yalnız `#[target_feature(enable = "ssse3")]` taşır;
//!   SSE4.1+, VEX ve EVEX komutu üretilmez (`0` SSE4.1+/VEX/EVEX).
//! - Kopyasız O(1) sözleşme: girişlerde [`angular_sozlesmesi`], [`cfl_ac_sozlesmesi`],
//!   [`cfl_pred_sozlesmesi`] ve [`pal_pred_sozlesmesi`] denetlenir; sözleşme dışı
//!   girdide ilgili `*_skaler_devret` yardımcısıyla skaler gövdeye devredilir.

#![allow(unsafe_code)]
#![allow(clippy::too_many_arguments)]
#![allow(clippy::needless_range_loop)]

use core::arch::x86_64::{
    __m128i, _mm_abs_epi16, _mm_add_epi16, _mm_add_epi32, _mm_alignr_epi8, _mm_and_si128,
    _mm_andnot_si128, _mm_bsrli_si128, _mm_cmpeq_epi16, _mm_cmpgt_epi8, _mm_cmpgt_epi16,
    _mm_cvtsi64_si128, _mm_cvtsi128_si32, _mm_cvtsi128_si64, _mm_extract_epi16, _mm_hadd_epi32,
    _mm_madd_epi16, _mm_max_epi16, _mm_min_epi16, _mm_mulhrs_epi16, _mm_mullo_epi16, _mm_or_si128,
    _mm_packs_epi32, _mm_set1_epi8, _mm_set1_epi16, _mm_set1_epi32, _mm_setr_epi8, _mm_setr_epi16,
    _mm_setzero_si128, _mm_shuffle_epi8, _mm_shuffle_epi32, _mm_sign_epi16, _mm_slli_epi16,
    _mm_slli_si128, _mm_srai_epi16, _mm_srai_epi32, _mm_srli_epi16, _mm_sub_epi16,
    _mm_unpackhi_epi8, _mm_unpackhi_epi16, _mm_unpackhi_epi32, _mm_unpackhi_epi64,
    _mm_unpacklo_epi8, _mm_unpacklo_epi16, _mm_unpacklo_epi32, _mm_unpacklo_epi64,
};

use crate::cpu::Ssse3Token;
use crate::dsp::ipred::{
    AngularPredFn, CflAcFn, CflPredFn, CflPredMode, Edge, IntraPredMode, PalPredFn,
    angular_skaler_devret, angular_sozlesmesi, cfl_ac_skaler_devret, cfl_ac_sozlesmesi,
    cfl_pred_skaler_devret, cfl_pred_sozlesmesi, kenar_okuma_araligi, pal_pred_skaler_devret,
    pal_pred_sozlesmesi,
};
use crate::dsp::ipred_tables::{DR_INTRA_DERIVATIVE, FILTER_INTRA_TAPS, SM_WEIGHTS};
use crate::dsp::x86::mem;
use crate::frame::BitDepth;

pub(super) const TMP_LEN: usize = 257;
const TMP_BASE: isize = 128;

/// `intra_pred[mode]` 16-bpc SSSE3 yuva kurucusu (`14` kip).
#[must_use]
pub const fn intra_pred_fn(_token: Ssse3Token, mode: IntraPredMode) -> AngularPredFn {
    match mode {
        IntraPredMode::Dc => ipred_dc_16bpc_ssse3,
        IntraPredMode::Vert => ipred_v_16bpc_ssse3,
        IntraPredMode::Hor => ipred_h_16bpc_ssse3,
        IntraPredMode::LeftDc => ipred_dc_left_16bpc_ssse3,
        IntraPredMode::TopDc => ipred_dc_top_16bpc_ssse3,
        IntraPredMode::Dc128 => ipred_dc_128_16bpc_ssse3,
        IntraPredMode::Z1 => ipred_z1_16bpc_ssse3,
        IntraPredMode::Z2 => ipred_z2_16bpc_ssse3,
        IntraPredMode::Z3 => ipred_z3_16bpc_ssse3,
        IntraPredMode::Smooth => ipred_smooth_16bpc_ssse3,
        IntraPredMode::SmoothV => ipred_smooth_v_16bpc_ssse3,
        IntraPredMode::SmoothH => ipred_smooth_h_16bpc_ssse3,
        IntraPredMode::Paeth => ipred_paeth_16bpc_ssse3,
        IntraPredMode::Filter => ipred_filter_16bpc_ssse3,
    }
}

/// `cfl_ac[layout]` 16-bpc SSSE3 yuva kurucusu (`0 => 420`, `1 => 422`, `2 => 444`).
#[must_use]
pub const fn cfl_ac_fn(_token: Ssse3Token, layout: usize) -> Option<CflAcFn> {
    match layout {
        0 => Some(cfl_ac_420_16bpc_ssse3),
        1 => Some(cfl_ac_422_16bpc_ssse3),
        2 => Some(cfl_ac_444_16bpc_ssse3),
        _ => None,
    }
}

/// `cfl_pred[mode]` 16-bpc SSSE3 yuva kurucusu (`4` kip).
#[must_use]
pub const fn cfl_pred_fn(_token: Ssse3Token, mode: CflPredMode) -> CflPredFn {
    match mode {
        CflPredMode::Dc => cfl_pred_dc_16bpc_ssse3,
        CflPredMode::LeftDc => cfl_pred_left_dc_16bpc_ssse3,
        CflPredMode::TopDc => cfl_pred_top_dc_16bpc_ssse3,
        CflPredMode::Dc128 => cfl_pred_dc_128_16bpc_ssse3,
    }
}

/// `pal_pred` 16-bpc SSSE3 yuva kurucusu.
#[must_use]
pub const fn pal_pred_fn(_token: Ssse3Token) -> PalPredFn {
    pal_pred_16bpc_ssse3
}

/// 4×4 yönlü yazmaç çekirdekleri için hafif sözleşme denetimi
/// ([`angular_sozlesmesi`]'nin 4×4 özeti): bit derinliği, hizalama, açı geçerliliği,
/// kenar ve hedef sınırları. `false` ise çağıran genel denetime (ve gerekirse
/// skaler devire) düşer; sonuç ikisinde de aynıdır.
#[inline(always)]
pub(super) fn hizli_4x4_16(
    mode: IntraPredMode,
    dst_len: usize,
    dst_stride: usize,
    edge: Edge<'_>,
    angle: usize,
    bit_depth: BitDepth,
    bitdepth_max: u16,
) -> bool {
    let Some((back, front)) = kenar_okuma_araligi(mode, 4, 4, angle) else {
        return false;
    };
    ((bit_depth == BitDepth::Ten && bitdepth_max == 1023)
        || (bit_depth == BitDepth::Twelve && bitdepth_max == 4095))
        && (dst_stride | edge.topleft) & 1 == 0
        && dst_stride >= 8
        && dst_len.checked_sub(8).is_some_and(|r| dst_stride <= r / 3)
        && edge.topleft >= 2 * back
        && edge
            .bytes
            .len()
            .checked_sub(edge.topleft)
            .is_some_and(|r| r >= 2 * (front + 1))
}

#[inline(always)]
pub(super) fn angular_kontrol_16(
    mode: IntraPredMode,
    dst: &mut [u8],
    dst_stride: usize,
    edge: Edge<'_>,
    width: usize,
    height: usize,
    angle: usize,
    max_width: usize,
    max_height: usize,
    bit_depth: BitDepth,
    bitdepth_max: u16,
) -> bool {
    if bit_depth == BitDepth::Twelve {
        if angular_sozlesmesi::<12>(
            mode,
            dst.len(),
            dst_stride,
            edge,
            width,
            height,
            angle,
            bit_depth,
            bitdepth_max,
        ) {
            return true;
        }
        angular_skaler_devret::<12>(
            mode,
            dst,
            dst_stride,
            edge,
            width,
            height,
            angle,
            max_width,
            max_height,
            bit_depth,
            bitdepth_max,
        );
        false
    } else {
        if angular_sozlesmesi::<10>(
            mode,
            dst.len(),
            dst_stride,
            edge,
            width,
            height,
            angle,
            bit_depth,
            bitdepth_max,
        ) {
            return true;
        }
        angular_skaler_devret::<10>(
            mode,
            dst,
            dst_stride,
            edge,
            width,
            height,
            angle,
            max_width,
            max_height,
            bit_depth,
            bitdepth_max,
        );
        false
    }
}

#[inline(always)]
pub(super) fn cfl_ac_kontrol_16(
    layout: usize,
    ac: &mut [i16],
    y: &[u8],
    y_stride: usize,
    w_pad: usize,
    h_pad: usize,
    cw: usize,
    ch: usize,
    bit_depth: BitDepth,
) -> bool {
    if bit_depth == BitDepth::Twelve {
        if cfl_ac_sozlesmesi::<12>(
            layout,
            ac.len(),
            y.len(),
            y_stride,
            w_pad,
            h_pad,
            cw,
            ch,
            bit_depth,
        ) {
            return true;
        }
        cfl_ac_skaler_devret::<12>(layout, ac, y, y_stride, w_pad, h_pad, cw, ch, bit_depth);
        false
    } else {
        if cfl_ac_sozlesmesi::<10>(
            layout,
            ac.len(),
            y.len(),
            y_stride,
            w_pad,
            h_pad,
            cw,
            ch,
            bit_depth,
        ) {
            return true;
        }
        cfl_ac_skaler_devret::<10>(layout, ac, y, y_stride, w_pad, h_pad, cw, ch, bit_depth);
        false
    }
}

#[inline(always)]
pub(super) fn cfl_pred_kontrol_16(
    mode: CflPredMode,
    dst: &mut [u8],
    dst_stride: usize,
    edge: Edge<'_>,
    width: usize,
    height: usize,
    ac: &[i16],
    alpha: i32,
    bit_depth: BitDepth,
    bitdepth_max: u16,
) -> bool {
    if bit_depth == BitDepth::Twelve {
        if cfl_pred_sozlesmesi::<12>(
            mode,
            dst.len(),
            dst_stride,
            edge,
            width,
            height,
            ac.len(),
            alpha,
            bit_depth,
            bitdepth_max,
        ) {
            return true;
        }
        cfl_pred_skaler_devret::<12>(
            mode,
            dst,
            dst_stride,
            edge,
            width,
            height,
            ac,
            alpha,
            bit_depth,
            bitdepth_max,
        );
        false
    } else {
        if cfl_pred_sozlesmesi::<10>(
            mode,
            dst.len(),
            dst_stride,
            edge,
            width,
            height,
            ac.len(),
            alpha,
            bit_depth,
            bitdepth_max,
        ) {
            return true;
        }
        cfl_pred_skaler_devret::<10>(
            mode,
            dst,
            dst_stride,
            edge,
            width,
            height,
            ac,
            alpha,
            bit_depth,
            bitdepth_max,
        );
        false
    }
}

#[inline(always)]
pub(super) fn pal_pred_kontrol_16(
    dst: &mut [u8],
    dst_stride: usize,
    pal: &[u8],
    idx: &[u8],
    w: usize,
    h: usize,
    bit_depth: BitDepth,
) -> bool {
    if bit_depth == BitDepth::Twelve {
        if pal_pred_sozlesmesi::<12>(dst.len(), dst_stride, pal.len(), idx.len(), w, h, bit_depth) {
            return true;
        }
        pal_pred_skaler_devret::<12>(dst, dst_stride, pal, idx, w, h, bit_depth);
        false
    } else {
        if pal_pred_sozlesmesi::<10>(dst.len(), dst_stride, pal.len(), idx.len(), w, h, bit_depth) {
            return true;
        }
        pal_pred_skaler_devret::<10>(dst, dst_stride, pal, idx, w, h, bit_depth);
        false
    }
}

#[inline(always)]
fn read_edge_16(edge: Edge<'_>, relative: isize) -> i32 {
    let offset = (edge.topleft as isize + relative * 2) as usize;
    i32::from(u16::from_le_bytes([
        edge.bytes[offset],
        edge.bytes[offset + 1],
    ]))
}

#[inline(always)]
pub(super) fn read_px_16(buf: &[u8], offset: usize) -> i16 {
    i16::from_le_bytes([buf[offset], buf[offset + 1]])
}

#[inline(always)]
pub(super) fn get_filter_strength(wh: usize, angle: usize, is_sm: bool) -> usize {
    if is_sm {
        if wh <= 8 {
            if angle >= 64 {
                return 2;
            }
            if angle >= 40 {
                return 1;
            }
        } else if wh <= 16 {
            if angle >= 48 {
                return 2;
            }
            if angle >= 20 {
                return 1;
            }
        } else if wh <= 24 {
            if angle >= 4 {
                return 3;
            }
        } else {
            return 3;
        }
    } else if wh <= 8 {
        if angle >= 56 {
            return 1;
        }
    } else if wh <= 16 {
        if angle >= 40 {
            return 1;
        }
    } else if wh <= 24 {
        if angle >= 32 {
            return 3;
        }
        if angle >= 16 {
            return 2;
        }
        if angle >= 8 {
            return 1;
        }
    } else if wh <= 32 {
        if angle >= 32 {
            return 3;
        }
        if angle >= 4 {
            return 2;
        }
        return 1;
    } else {
        return 3;
    }
    0
}

#[inline(always)]
pub(super) const fn get_upsample(wh: usize, angle: usize, is_sm: bool) -> bool {
    angle < 40 && wh <= if is_sm { 8 } else { 16 }
}

pub(super) use crate::dsp::ipred::{
    filter_edge_u16 as filter_edge_16, upsample_edge_u16 as upsample_edge_16,
};

/// Yönlü tahmin hazırlığının kenar süzgeci ve yukarı örneklemesi (dav1d
/// `filter_edge` / `upsample_edge`). SSSE3 ve AVX2 gövdeleri SSSE3 vektör yolunu
/// ([`Ssse3Kenar16`]), AVX512ICL gövdeleri kendi vektör yolunu kullanır; hazırlık işlevleri
/// (`z*_hazirla_16`) bu trait üzerinden geneldir.
pub(super) trait Kenar16 {
    /// [`filter_edge_16`] ile aynı sözleşme.
    #[allow(clippy::too_many_arguments)]
    fn suz(
        out: &mut [i16],
        sz: usize,
        lim_from: isize,
        lim_to: isize,
        edge: Edge<'_>,
        in_base: isize,
        from: isize,
        to: isize,
        strength: usize,
    );
    /// [`upsample_edge_16`] ile aynı sözleşme.
    fn ust(
        out: &mut [i16],
        hsz: usize,
        edge: Edge<'_>,
        in_base: isize,
        from: isize,
        to: isize,
        bitdepth_max: i32,
    );
}

/// SSSE3 vektör kenar işlemleri ([`filter_edge16_ssse3`], [`upsample_edge16_ssse3`]): SSSE3 ve
/// AVX2 16 bpc gövdelerinin hazırlığı. Tür yalnız bu iki düzeyin gövdelerinde (adresleri
/// `Ssse3Token` / `Avx2Token` ile verilir; AVX2 SSSE3'ü kapsar) kullanılır.
pub(super) struct Ssse3Kenar16;

impl Kenar16 for Ssse3Kenar16 {
    #[inline(always)]
    fn suz(
        out: &mut [i16],
        sz: usize,
        lim_from: isize,
        lim_to: isize,
        edge: Edge<'_>,
        in_base: isize,
        from: isize,
        to: isize,
        strength: usize,
    ) {
        // SAFETY: (1) ISA: `Ssse3Kenar16` yalnız SSSE3 ve AVX2 16 bpc gövdelerinin hazırlığında
        // kullanılır (adresleri `Ssse3Token` / `Avx2Token` ile verilir; SSSE3 tespit edilmiştir).
        // (2) sınır: gövde her erişimi dilim denetimli yardımcılarla yapar, sözleşme dışında ya da
        // pencere sığmazsa skaler yola düşer. (3) hizalama/takma ad: `out` tek `&mut`, `edge`
        // salt okunur.
        unsafe {
            filter_edge16_ssse3(out, sz, lim_from, lim_to, edge, in_base, from, to, strength);
        }
    }
    #[inline(always)]
    fn ust(
        out: &mut [i16],
        hsz: usize,
        edge: Edge<'_>,
        in_base: isize,
        from: isize,
        to: isize,
        bitdepth_max: i32,
    ) {
        // SAFETY: (1) ISA: `suz` gibi yalnız SSSE3 ve AVX2 gövdelerinden ulaşılır. (2) sınır:
        // gövde erişimlerini dilim denetimli yardımcılarla yapar, sözleşme dışında ya da pencere
        // sığmazsa skaler yola düşer. (3) hizalama/takma ad: `out` tek `&mut`, `edge` salt okunur.
        unsafe { upsample_edge16_ssse3(out, hsz, edge, in_base, from, to, bitdepth_max) }
    }
}

/// 16 kelimelik kenar penceresi yazmaçlarda: `E[m] = in[clip(k0 + m, from, to − 1)]`,
/// `m ∈ [0, 16)`; `in[k]` bayt ofseti `base + 2k`'deki `u16`. Kaynak `clip(k0)`'dan iki
/// 16 baytlık yüklemeyle okunur; uçlardaki tekrar `pshufb` dizinleriyle kurulur (kelime dizini
/// `r` → bayt çifti `2r, 2r + 1`). Pencere dilimin sonunu aşarsa `None`. Makro: SSSE3
/// gövdelerine satır içi açılır (ayrı işlev olarak çağrıldığında yazmaç çifti yığından
/// dönüyordu).
macro_rules! pencere16 {
    ($bytes:expr, $base:expr, $k0:expr, $from:expr, $to:expr) => {
        'pen: {
            let (bytes, base, k0, from, to): (&[u8], isize, isize, isize, isize) =
                ($bytes, $base, $k0, $from, $to);
            let w = k0.max(from).min(to - 1);
            let Ok(s) = usize::try_from(base + 2 * w) else {
                break 'pen None;
            };
            if s.checked_add(32).is_none_or(|e| e > bytes.len()) {
                break 'pen None;
            }
            let v0 = mem::load_u8x16(mem::chunk::<u8, 16>(bytes, s));
            let v1 = mem::load_u8x16(mem::chunk::<u8, 16>(bytes, s + 16));
            if k0 >= from && k0 + 15 < to {
                break 'pen Some((v0, v1));
            }
            // Kelime dizini `clip(k0 + m) − w ∈ [0, 15]` (kırpma tekdüze, `w = clip(k0)`).
            let rampa = _mm_setr_epi16(0, 1, 2, 3, 4, 5, 6, 7);
            let alt = _mm_set1_epi16((from - w) as i16);
            let ust = _mm_set1_epi16((to - 1 - w) as i16);
            Some((
                pencere16_sec!(v0, v1, rampa, alt, ust, k0 - w),
                pencere16_sec!(v0, v1, rampa, alt, ust, k0 - w + 8),
            ))
        }
    };
}

/// `pencere16!`'nın kırpılmış yarısı: kelime dizinleri `clip(rampa + ek)` → bayt çiftleri
/// `(2r, 2r + 1)` = `r · 514 + 256`; `[0, 32)`, alt yarı `v0`'dan, üst yarı `v1`'den `pshufb`.
macro_rules! pencere16_sec {
    ($v0:expr, $v1:expr, $rampa:expr, $alt:expr, $ust:expr, $ek:expr) => {{
        let r = _mm_add_epi16($rampa, _mm_set1_epi16(($ek) as i16));
        let r = _mm_min_epi16(_mm_max_epi16(r, $alt), $ust);
        let b = _mm_add_epi16(_mm_mullo_epi16(r, _mm_set1_epi16(514)), _mm_set1_epi16(256));
        let ust_yari = _mm_cmpgt_epi8(b, _mm_set1_epi8(15));
        _mm_or_si128(
            _mm_shuffle_epi8($v0, _mm_or_si128(b, ust_yari)),
            _mm_shuffle_epi8(
                $v1,
                _mm_or_si128(b, _mm_andnot_si128(ust_yari, _mm_set1_epi8(-128))),
            ),
        )
    }};
}

/// `i → clamp(i + ek, 0, son)` (`i < 8`) kelime dizinlerinin `pshufb` maskesi.
const fn kelime_kaydir(ek: isize, son: isize) -> [u8; 16] {
    let mut m = [0u8; 16];
    let mut i = 0;
    while i < 8 {
        let mut k = i as isize + ek;
        if k < 0 {
            k = 0;
        }
        if k > son {
            k = son;
        }
        m[2 * i] = 2 * k as u8;
        m[2 * i + 1] = 2 * k as u8 + 1;
        i += 1;
    }
    m
}

/// Alt uçta tekrar: `max(i − 1, 0)`, `max(i − 2, 0)`.
static ALT_KAYDIR: [[u8; 16]; 2] = [kelime_kaydir(-1, 7), kelime_kaydir(-2, 7)];
/// Üst uçta tekrar, `[n = 4 | n = 8]`: `min(i + 1, n − 1)`, `min(i + 2, n − 1)`.
static UST_KAYDIR: [[[u8; 16]; 2]; 2] = [
    [kelime_kaydir(1, 3), kelime_kaydir(2, 3)],
    [kelime_kaydir(1, 7), kelime_kaydir(2, 7)],
];

/// `v`'nin ilk dört kelimesini `out[at..at + 4]`'e tek 8 baytlık saklamayla yazar.
macro_rules! yaz16_dort {
    ($out:expr, $at:expr, $v:expr) => {{
        let b = _mm_cvtsi128_si64($v).to_le_bytes();
        let d = mem::chunk_mut::<i16, 4>($out, $at);
        *d = [
            i16::from_le_bytes([b[0], b[1]]),
            i16::from_le_bytes([b[2], b[3]]),
            i16::from_le_bytes([b[4], b[5]]),
            i16::from_le_bytes([b[6], b[7]]),
        ];
    }};
}

/// `v`'nin ilk `n` kelimesini `out[at..at + n]`'e yazar (`n ≥ 8` ise tam 8); daha fazlası yazılmaz.
/// Makro: SSSE3 gövdelerine satır içi açılır.
macro_rules! yaz16_kismi {
    ($out:expr, $at:expr, $v:expr, $n:expr) => {{
        let (out, at, v, n): (&mut [i16], usize, __m128i, usize) = ($out, $at, $v, $n);
        if n >= 8 {
            mem::store_i16x8(mem::chunk_mut(out, at), v);
        } else {
            let d = &mut out[at..at + n];
            if n > 0 {
                d[0] = _mm_extract_epi16::<0>(v) as i16;
            }
            if n > 1 {
                d[1] = _mm_extract_epi16::<1>(v) as i16;
            }
            if n > 2 {
                d[2] = _mm_extract_epi16::<2>(v) as i16;
            }
            if n > 3 {
                d[3] = _mm_extract_epi16::<3>(v) as i16;
            }
            if n > 4 {
                d[4] = _mm_extract_epi16::<4>(v) as i16;
            }
            if n > 5 {
                d[5] = _mm_extract_epi16::<5>(v) as i16;
            }
            if n > 6 {
                d[6] = _mm_extract_epi16::<6>(v) as i16;
            }
        }
    }};
}

/// [`filter_edge_16`] skaler geri düşüşü: soğuk ve satır dışı (vektör gövdenin önsözü ve kod
/// boyu küçük kalır).
#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn suz16_skaler(
    out: &mut [i16],
    sz: usize,
    lim_from: isize,
    lim_to: isize,
    edge: Edge<'_>,
    in_base: isize,
    from: isize,
    to: isize,
    strength: usize,
) {
    filter_edge_16(out, sz, lim_from, lim_to, edge, in_base, from, to, strength);
}

/// [`upsample_edge_16`] skaler geri düşüşü: soğuk ve satır dışı.
#[cold]
#[inline(never)]
fn ust16_skaler(
    out: &mut [i16],
    hsz: usize,
    edge: Edge<'_>,
    in_base: isize,
    from: isize,
    to: isize,
    bitdepth_max: i32,
) {
    upsample_edge_16(out, hsz, edge, in_base, from, to, bitdepth_max);
}

/// 16 bpc kenar süzgeci (dav1d `filter_edge`), SSSE3: her 8 çıktılık parça için `[c − 2, c + 14)`
/// penceresi yazmaçta kurulur (`pencere16!`), beş dokunuş `palignr` kaydırmalarıdır, kopya
/// bölgeleri (`i < lim_from`, `i ≥ lim_to`) maskeyle harmanlanır. `u16` aritmetiği (değerler en
/// çok 12 bit, ağırlık toplamı 16). Son parça `sz − 8`'den örtüşerek yazılır; `sz < 8` kısmi.
/// Pencere sığmazsa ya da girdi olağan dışıysa skaler yol (o, `out[..sz]`'nin tamamını yazar).
#[target_feature(enable = "ssse3")]
#[allow(clippy::too_many_arguments)]
fn filter_edge16_ssse3(
    out: &mut [i16],
    sz: usize,
    lim_from: isize,
    lim_to: isize,
    edge: Edge<'_>,
    in_base: isize,
    from: isize,
    to: isize,
    strength: usize,
) {
    if sz == 0
        || sz > 256
        || sz > out.len()
        || !(1..=3).contains(&strength)
        || !(-256..=0).contains(&from)
        || !(1..=256).contains(&to)
    {
        return suz16_skaler(out, sz, lim_from, lim_to, edge, in_base, from, to, strength);
    }
    const KERNEL: [[i16; 5]; 3] = [[0, 4, 8, 4, 0], [0, 5, 6, 5, 0], [2, 4, 4, 4, 2]];
    let k = KERNEL[strength - 1];
    let copy_end = usize::try_from(lim_from).map_or(0, |v| v.min(sz));
    let filter_end = usize::try_from(lim_to)
        .map_or(0, |v| v.min(sz))
        .max(copy_end);
    let base = edge.topleft as isize + 2 * in_base;
    // Küçük kenar (4 / 8 örnek; z2'nin üst ve sol kenarı): bütün dokunuşlar iki komşu 16 baytlık
    // yüklemeden sabit karıştırmayla kurulur. `from` 0 ya da −1 (köşe girdide), `to` `sz` ya da
    // `sz + 1` (köşe girdinin sonunda).
    if (sz == 4 || sz == 8)
        && (from == 0 || from == -1)
        && (to == sz as isize || to == sz as isize + 1)
    {
        let bas = base as usize;
        if base >= 2 && bas + 18 <= edge.bytes.len() {
            let yuk = |at: usize| mem::load_u8x16(mem::chunk::<u8, 16>(edge.bytes, at));
            let sec = |v: __m128i, m: &[u8; 16]| _mm_shuffle_epi8(v, mem::load_u8x16(m));
            let ust = &UST_KAYDIR[usize::from(sz == 8)];
            let orta = yuk(bas);
            let (a2, a1) = if from == -1 {
                let m = yuk(bas - 2);
                (sec(m, &ALT_KAYDIR[0]), m)
            } else {
                (sec(orta, &ALT_KAYDIR[1]), sec(orta, &ALT_KAYDIR[0]))
            };
            let (b1, b2) = if to == sz as isize {
                (sec(orta, &ust[0]), sec(orta, &ust[1]))
            } else {
                let p = yuk(bas + 2);
                (p, sec(p, &ust[0]))
            };
            let mut t = _mm_add_epi16(
                _mm_mullo_epi16(orta, _mm_set1_epi16(k[2])),
                _mm_mullo_epi16(_mm_add_epi16(a1, b1), _mm_set1_epi16(k[1])),
            );
            if k[0] != 0 {
                let u = _mm_mullo_epi16(_mm_add_epi16(a2, b2), _mm_set1_epi16(k[0]));
                t = _mm_add_epi16(t, u);
            }
            let mut v = _mm_srli_epi16::<4>(_mm_add_epi16(t, _mm_set1_epi16(8)));
            if copy_end != 0 || filter_end != sz {
                let i = _mm_setr_epi16(0, 1, 2, 3, 4, 5, 6, 7);
                let m = _mm_and_si128(
                    _mm_cmpgt_epi16(i, _mm_set1_epi16(copy_end as i16 - 1)),
                    _mm_cmpgt_epi16(_mm_set1_epi16(filter_end as i16), i),
                );
                v = blend_ssse3(orta, v, m);
            }
            if sz == 8 {
                mem::store_i16x8(mem::chunk_mut(out, 0), v);
            } else {
                yaz16_dort!(out, 0, v);
            }
            return;
        }
    }
    let (w0, w1, w2) = (
        _mm_set1_epi16(k[0]),
        _mm_set1_epi16(k[1]),
        _mm_set1_epi16(k[2]),
    );
    let r8 = _mm_set1_epi16(8);
    let rampa = _mm_setr_epi16(0, 1, 2, 3, 4, 5, 6, 7);
    let alt = _mm_set1_epi16(copy_end as i16 - 1);
    let ust = _mm_set1_epi16(filter_end as i16);
    macro_rules! parca {
        ($c:expr) => {{
            let c: usize = $c;
            let Some((e0, e1)) = pencere16!(edge.bytes, base, c as isize - 2, from, to) else {
                return suz16_skaler(out, sz, lim_from, lim_to, edge, in_base, from, to, strength);
            };
            let (p1, p2, p3, p4) = (
                _mm_alignr_epi8::<2>(e1, e0),
                _mm_alignr_epi8::<4>(e1, e0),
                _mm_alignr_epi8::<6>(e1, e0),
                _mm_alignr_epi8::<8>(e1, e0),
            );
            let mut t = _mm_add_epi16(
                _mm_mullo_epi16(p2, w2),
                _mm_mullo_epi16(_mm_add_epi16(p1, p3), w1),
            );
            if k[0] != 0 {
                t = _mm_add_epi16(t, _mm_mullo_epi16(_mm_add_epi16(e0, p4), w0));
            }
            let filt = _mm_srli_epi16::<4>(_mm_add_epi16(t, r8));
            let i = _mm_add_epi16(rampa, _mm_set1_epi16(c as i16));
            let m = _mm_and_si128(_mm_cmpgt_epi16(i, alt), _mm_cmpgt_epi16(ust, i));
            _mm_or_si128(_mm_and_si128(m, filt), _mm_andnot_si128(m, p2))
        }};
    }
    if sz < 8 {
        let v = parca!(0);
        yaz16_kismi!(out, 0, v, sz);
        return;
    }
    let mut c = 0;
    while c + 8 < sz {
        let v = parca!(c);
        mem::store_i16x8(mem::chunk_mut(out, c), v);
        c += 8;
    }
    let v = parca!(sz - 8);
    mem::store_i16x8(mem::chunk_mut(out, sz - 8), v);
}

/// 16 bpc kenar yukarı örneklemesi (dav1d `upsample_edge`), SSSE3 (`hsz ≤ 16`): 8 çıktı çiftlik
/// her yarı için `[k0, k0 + 16)` penceresi (`pencere16!`); dört dokunuş `palignr`. Ara değer
/// `(9 (b + c) − a − d + 8) >> 4`, `s = b + c` ve `x = s − (a + d)` ile tam olarak
/// `(s + (x >> 3) + 1) >> 1`dir (`8s`, 8'in katı); en çok 12 bitlik piksellerde her ara değer
/// `i16`'dadır. Kırpma ve özgün örneklerle serpiştirme sonra. Yalnız `2·hsz − 1` kelime yazılır.
#[target_feature(enable = "ssse3")]
fn upsample_edge16_ssse3(
    out: &mut [i16],
    hsz: usize,
    edge: Edge<'_>,
    in_base: isize,
    from: isize,
    to: isize,
    bitdepth_max: i32,
) {
    if hsz == 0
        || hsz > 16
        || 2 * hsz - 1 > out.len()
        || !(-256..=0).contains(&from)
        || !(1..=256).contains(&to)
        || !(0..=4095).contains(&bitdepth_max)
    {
        return ust16_skaler(out, hsz, edge, in_base, from, to, bitdepth_max);
    }
    let n = 2 * hsz - 1;
    let base = edge.topleft as isize + 2 * in_base;
    let z = _mm_setzero_si128();
    let bir = _mm_set1_epi16(1);
    let mx = _mm_set1_epi16(bitdepth_max as i16);
    // Küçük kenar (z2: 4 / 8 örnek + köşe): dört dokunuş iki komşu yüklemeden sabit
    // karıştırmayla, `2·sz` kelime tam saklamalarla, son özgün örnek ayrı yazılır.
    let sz = hsz - 1;
    if (sz == 4 || sz == 8) && from == 0 && to == hsz as isize {
        let bas = base as usize;
        if base >= 0 && bas + 18 <= edge.bytes.len() {
            let b = mem::load_u8x16(mem::chunk::<u8, 16>(edge.bytes, bas));
            let c = mem::load_u8x16(mem::chunk::<u8, 16>(edge.bytes, bas + 2));
            let a = _mm_shuffle_epi8(b, mem::load_u8x16(&ALT_KAYDIR[0]));
            let d = _mm_shuffle_epi8(c, mem::load_u8x16(&UST_KAYDIR[usize::from(sz == 8)][0]));
            let bc = _mm_add_epi16(b, c);
            let x = _mm_sub_epi16(bc, _mm_add_epi16(a, d));
            let f = _mm_add_epi16(_mm_add_epi16(bc, _mm_srai_epi16::<3>(x)), bir);
            let f = _mm_min_epi16(_mm_max_epi16(_mm_srai_epi16::<1>(f), z), mx);
            mem::store_i16x8(mem::chunk_mut(out, 0), _mm_unpacklo_epi16(b, f));
            if sz == 8 {
                mem::store_i16x8(mem::chunk_mut(out, 8), _mm_unpackhi_epi16(b, f));
            }
            out[2 * sz] = read_edge_16(edge, in_base + sz as isize) as i16;
            return;
        }
    }
    macro_rules! yarim {
        ($k0:expr) => {{
            let Some((e0, e1)) = pencere16!(edge.bytes, base, $k0, from, to) else {
                return ust16_skaler(out, hsz, edge, in_base, from, to, bitdepth_max);
            };
            let (a, b, c, d) = (
                e0,
                _mm_alignr_epi8::<2>(e1, e0),
                _mm_alignr_epi8::<4>(e1, e0),
                _mm_alignr_epi8::<6>(e1, e0),
            );
            let bc = _mm_add_epi16(b, c);
            let x = _mm_sub_epi16(bc, _mm_add_epi16(a, d));
            let f = _mm_add_epi16(_mm_add_epi16(bc, _mm_srai_epi16::<3>(x)), bir);
            let f = _mm_srai_epi16::<1>(f);
            let f = _mm_min_epi16(_mm_max_epi16(f, z), mx);
            (_mm_unpacklo_epi16(b, f), _mm_unpackhi_epi16(b, f))
        }};
    }
    let (o0, o1) = yarim!(-1);
    yaz16_kismi!(out, 0, o0, n);
    if n > 8 {
        yaz16_kismi!(out, 8, o1, n - 8);
    }
    if n > 16 {
        let (o2, o3) = yarim!(7);
        yaz16_kismi!(out, 16, o2, n - 16);
        if n > 24 {
            yaz16_kismi!(out, 24, o3, n - 24);
        }
    }
}

#[target_feature(enable = "ssse3")]
#[inline]
fn load_u8x8(src: &[u8; 8]) -> __m128i {
    _mm_cvtsi64_si128(i64::from_le_bytes(*src))
}

#[target_feature(enable = "ssse3")]
#[inline]
fn blend_ssse3(if_false: __m128i, if_true: __m128i, mask: __m128i) -> __m128i {
    _mm_or_si128(
        _mm_and_si128(if_true, mask),
        _mm_andnot_si128(mask, if_false),
    )
}

#[target_feature(enable = "ssse3")]
#[inline]
fn sum_u16_slice_ssse3(bytes: &[u8], count_px: usize) -> u32 {
    let ones = _mm_set1_epi16(1);
    if count_px == 4 {
        let v = load_u8x8(mem::chunk::<u8, 8>(bytes, 0));
        let s = _mm_madd_epi16(v, ones);
        let s = _mm_add_epi32(s, _mm_shuffle_epi32::<0x01>(s));
        return _mm_cvtsi128_si32(s) as u32;
    }
    let mut acc = _mm_setzero_si128();
    for c in bytes[..count_px * 2].as_chunks::<16>().0 {
        let v = mem::load_u8x16(c);
        acc = _mm_add_epi32(acc, _mm_madd_epi16(v, ones));
    }
    let h = _mm_hadd_epi32(acc, acc);
    let h = _mm_hadd_epi32(h, h);
    _mm_cvtsi128_si32(h) as u32
}

#[target_feature(enable = "ssse3")]
#[inline]
fn dc_gen_top_ssse3(edge: Edge<'_>, width: usize) -> u32 {
    let top = &edge.bytes[edge.topleft + 2..edge.topleft + 2 + width * 2];
    let sum = sum_u16_slice_ssse3(top, width) + (width >> 1) as u32;
    sum >> width.trailing_zeros()
}

#[target_feature(enable = "ssse3")]
#[inline]
fn dc_gen_left_ssse3(edge: Edge<'_>, height: usize) -> u32 {
    let left = &edge.bytes[edge.topleft - height * 2..edge.topleft];
    let sum = sum_u16_slice_ssse3(left, height) + (height >> 1) as u32;
    sum >> height.trailing_zeros()
}

#[target_feature(enable = "ssse3")]
#[inline]
fn dc_gen_ssse3(edge: Edge<'_>, width: usize, height: usize) -> u32 {
    let top = &edge.bytes[edge.topleft + 2..edge.topleft + 2 + width * 2];
    let left = &edge.bytes[edge.topleft - height * 2..edge.topleft];
    let mut dc = sum_u16_slice_ssse3(top, width)
        + sum_u16_slice_ssse3(left, height)
        + ((width + height) >> 1) as u32;
    dc >>= (width + height).trailing_zeros();
    if width != height {
        let mult = if width > height * 2 || height > width * 2 {
            0x6667u64
        } else {
            0xAAABu64
        };
        dc = ((u64::from(dc) * mult) >> 17) as u32;
    }
    dc
}

#[target_feature(enable = "ssse3")]
#[inline]
fn splat_dc_ssse3(dst: &mut [u8], dst_stride: usize, width: usize, height: usize, dc: i16) {
    let v = _mm_set1_epi16(dc);
    if width == 4 {
        for y in 0..height {
            mem::store_u8x8(mem::chunk_mut(dst, y * dst_stride), v);
        }
    } else {
        let row_bytes = width * 2;
        for y in 0..height {
            let row = &mut dst[y * dst_stride..y * dst_stride + row_bytes];
            for d in row.as_chunks_mut::<16>().0 {
                mem::store_u8x16(d, v);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// DC / TopDC / LeftDC / DC128 / V / H
// ---------------------------------------------------------------------------

fn ipred_dc_16bpc_ssse3(
    dst: &mut [u8],
    dst_stride: usize,
    edge: Edge<'_>,
    width: usize,
    height: usize,
    angle: usize,
    max_width: usize,
    max_height: usize,
    bit_depth: BitDepth,
    bitdepth_max: u16,
) {
    if !angular_kontrol_16(
        IntraPredMode::Dc,
        dst,
        dst_stride,
        edge,
        width,
        height,
        angle,
        max_width,
        max_height,
        bit_depth,
        bitdepth_max,
    ) {
        return;
    }
    // SAFETY: (1) ISA: işlev yalnız `Ssse3Token` ile kurulur. (2) sınır:
    // `angular_kontrol_16` tüm kenar ve hedef sınırlarını O(1) doğruladı.
    // (3) hizalama/takma ad: hizasız erişimler `mem` yardımcılarıyladır.
    unsafe { ipred_dc_16bpc_ssse3_giris(dst, dst_stride, edge, width, height) }
}

#[target_feature(enable = "ssse3")]
fn ipred_dc_16bpc_ssse3_giris(
    dst: &mut [u8],
    dst_stride: usize,
    edge: Edge<'_>,
    width: usize,
    height: usize,
) {
    let dc = dc_gen_ssse3(edge, width, height) as i16;
    splat_dc_ssse3(dst, dst_stride, width, height, dc);
}

fn ipred_dc_top_16bpc_ssse3(
    dst: &mut [u8],
    dst_stride: usize,
    edge: Edge<'_>,
    width: usize,
    height: usize,
    angle: usize,
    max_width: usize,
    max_height: usize,
    bit_depth: BitDepth,
    bitdepth_max: u16,
) {
    if !angular_kontrol_16(
        IntraPredMode::TopDc,
        dst,
        dst_stride,
        edge,
        width,
        height,
        angle,
        max_width,
        max_height,
        bit_depth,
        bitdepth_max,
    ) {
        return;
    }
    // SAFETY: (1) ISA: işlev yalnız `Ssse3Token` ile kurulur. (2) sınır:
    // `angular_kontrol_16` tüm kenar ve hedef sınırlarını O(1) doğruladı.
    // (3) hizalama/takma ad: hizasız erişimler `mem` yardımcılarıyladır.
    unsafe { ipred_dc_top_16bpc_ssse3_giris(dst, dst_stride, edge, width, height) }
}

#[target_feature(enable = "ssse3")]
fn ipred_dc_top_16bpc_ssse3_giris(
    dst: &mut [u8],
    dst_stride: usize,
    edge: Edge<'_>,
    width: usize,
    height: usize,
) {
    let dc = dc_gen_top_ssse3(edge, width) as i16;
    splat_dc_ssse3(dst, dst_stride, width, height, dc);
}

fn ipred_dc_left_16bpc_ssse3(
    dst: &mut [u8],
    dst_stride: usize,
    edge: Edge<'_>,
    width: usize,
    height: usize,
    angle: usize,
    max_width: usize,
    max_height: usize,
    bit_depth: BitDepth,
    bitdepth_max: u16,
) {
    if !angular_kontrol_16(
        IntraPredMode::LeftDc,
        dst,
        dst_stride,
        edge,
        width,
        height,
        angle,
        max_width,
        max_height,
        bit_depth,
        bitdepth_max,
    ) {
        return;
    }
    // SAFETY: (1) ISA: işlev yalnız `Ssse3Token` ile kurulur. (2) sınır:
    // `angular_kontrol_16` tüm kenar ve hedef sınırlarını O(1) doğruladı.
    // (3) hizalama/takma ad: hizasız erişimler `mem` yardımcılarıyladır.
    unsafe { ipred_dc_left_16bpc_ssse3_giris(dst, dst_stride, edge, width, height) }
}

#[target_feature(enable = "ssse3")]
fn ipred_dc_left_16bpc_ssse3_giris(
    dst: &mut [u8],
    dst_stride: usize,
    edge: Edge<'_>,
    width: usize,
    height: usize,
) {
    let dc = dc_gen_left_ssse3(edge, height) as i16;
    splat_dc_ssse3(dst, dst_stride, width, height, dc);
}

fn ipred_dc_128_16bpc_ssse3(
    dst: &mut [u8],
    dst_stride: usize,
    edge: Edge<'_>,
    width: usize,
    height: usize,
    angle: usize,
    max_width: usize,
    max_height: usize,
    bit_depth: BitDepth,
    bitdepth_max: u16,
) {
    if !angular_kontrol_16(
        IntraPredMode::Dc128,
        dst,
        dst_stride,
        edge,
        width,
        height,
        angle,
        max_width,
        max_height,
        bit_depth,
        bitdepth_max,
    ) {
        return;
    }
    // SAFETY: (1) ISA: işlev yalnız `Ssse3Token` ile kurulur. (2) sınır:
    // `angular_kontrol_16` tüm kenar ve hedef sınırlarını O(1) doğruladı.
    // (3) hizalama/takma ad: hizasız erişimler `mem` yardımcılarıyladır.
    unsafe { ipred_dc_128_16bpc_ssse3_giris(dst, dst_stride, width, height, bitdepth_max) }
}

#[target_feature(enable = "ssse3")]
fn ipred_dc_128_16bpc_ssse3_giris(
    dst: &mut [u8],
    dst_stride: usize,
    width: usize,
    height: usize,
    bitdepth_max: u16,
) {
    let dc = ((bitdepth_max + 1) >> 1) as i16;
    splat_dc_ssse3(dst, dst_stride, width, height, dc);
}

fn ipred_v_16bpc_ssse3(
    dst: &mut [u8],
    dst_stride: usize,
    edge: Edge<'_>,
    width: usize,
    height: usize,
    angle: usize,
    max_width: usize,
    max_height: usize,
    bit_depth: BitDepth,
    bitdepth_max: u16,
) {
    if !angular_kontrol_16(
        IntraPredMode::Vert,
        dst,
        dst_stride,
        edge,
        width,
        height,
        angle,
        max_width,
        max_height,
        bit_depth,
        bitdepth_max,
    ) {
        return;
    }
    // SAFETY: (1) ISA: işlev yalnız `Ssse3Token` ile kurulur. (2) sınır:
    // `angular_kontrol_16` tüm kenar ve hedef sınırlarını O(1) doğruladı.
    // (3) hizalama/takma ad: hizasız erişimler `mem` yardımcılarıyladır.
    unsafe { ipred_v_16bpc_ssse3_giris(dst, dst_stride, edge, width, height) }
}

#[target_feature(enable = "ssse3")]
fn ipred_v_16bpc_ssse3_giris(
    dst: &mut [u8],
    dst_stride: usize,
    edge: Edge<'_>,
    width: usize,
    height: usize,
) {
    let top = &edge.bytes[edge.topleft + 2..edge.topleft + 2 + width * 2];
    if width == 4 {
        let v = load_u8x8(mem::chunk::<u8, 8>(top, 0));
        for y in 0..height {
            mem::store_u8x8(mem::chunk_mut(dst, y * dst_stride), v);
        }
    } else {
        let row_bytes = width * 2;
        for y in 0..height {
            let row = &mut dst[y * dst_stride..y * dst_stride + row_bytes];
            for (s, d) in top
                .as_chunks::<16>()
                .0
                .iter()
                .zip(row.as_chunks_mut::<16>().0)
            {
                mem::store_u8x16(d, mem::load_u8x16(s));
            }
        }
    }
}

fn ipred_h_16bpc_ssse3(
    dst: &mut [u8],
    dst_stride: usize,
    edge: Edge<'_>,
    width: usize,
    height: usize,
    angle: usize,
    max_width: usize,
    max_height: usize,
    bit_depth: BitDepth,
    bitdepth_max: u16,
) {
    if !angular_kontrol_16(
        IntraPredMode::Hor,
        dst,
        dst_stride,
        edge,
        width,
        height,
        angle,
        max_width,
        max_height,
        bit_depth,
        bitdepth_max,
    ) {
        return;
    }
    // SAFETY: (1) ISA: işlev yalnız `Ssse3Token` ile kurulur. (2) sınır:
    // `angular_kontrol_16` tüm kenar ve hedef sınırlarını O(1) doğruladı.
    // (3) hizalama/takma ad: hizasız erişimler `mem` yardımcılarıyladır.
    unsafe { ipred_h_16bpc_ssse3_giris(dst, dst_stride, edge, width, height) }
}

#[target_feature(enable = "ssse3")]
fn ipred_h_16bpc_ssse3_giris(
    dst: &mut [u8],
    dst_stride: usize,
    edge: Edge<'_>,
    width: usize,
    height: usize,
) {
    let tl = edge.topleft;
    let row_bytes = width * 2;
    for y in (0..height).step_by(4) {
        let l4 = load_u8x8(mem::chunk::<u8, 8>(edge.bytes, tl - (y + 4) * 2));
        let l4 = _mm_unpacklo_epi16(l4, l4);
        let r0 = _mm_shuffle_epi32::<0xFF>(l4);
        let r1 = _mm_shuffle_epi32::<0xAA>(l4);
        let r2 = _mm_shuffle_epi32::<0x55>(l4);
        let r3 = _mm_shuffle_epi32::<0x00>(l4);
        if width == 4 {
            mem::store_u8x8(mem::chunk_mut(dst, y * dst_stride), r0);
            mem::store_u8x8(mem::chunk_mut(dst, (y + 1) * dst_stride), r1);
            mem::store_u8x8(mem::chunk_mut(dst, (y + 2) * dst_stride), r2);
            mem::store_u8x8(mem::chunk_mut(dst, (y + 3) * dst_stride), r3);
        } else {
            for (dy, rv) in [(0, r0), (1, r1), (2, r2), (3, r3)] {
                let row = &mut dst[(y + dy) * dst_stride..(y + dy) * dst_stride + row_bytes];
                for d in row.as_chunks_mut::<16>().0 {
                    mem::store_u8x16(d, rv);
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// PAETH
// ---------------------------------------------------------------------------

fn ipred_paeth_16bpc_ssse3(
    dst: &mut [u8],
    dst_stride: usize,
    edge: Edge<'_>,
    width: usize,
    height: usize,
    angle: usize,
    max_width: usize,
    max_height: usize,
    bit_depth: BitDepth,
    bitdepth_max: u16,
) {
    if !angular_kontrol_16(
        IntraPredMode::Paeth,
        dst,
        dst_stride,
        edge,
        width,
        height,
        angle,
        max_width,
        max_height,
        bit_depth,
        bitdepth_max,
    ) {
        return;
    }
    // SAFETY: (1) ISA: işlev yalnız `Ssse3Token` ile kurulur. (2) sınır:
    // `angular_kontrol_16` tüm kenar ve hedef sınırlarını O(1) doğruladı.
    // (3) hizalama/takma ad: hizasız erişimler `mem` yardımcılarıyladır.
    unsafe { ipred_paeth_16bpc_ssse3_giris(dst, dst_stride, edge, width, height) }
}

#[target_feature(enable = "ssse3")]
#[inline]
fn paeth_vec_ssse3(
    top: __m128i,
    left: __m128i,
    tl: __m128i,
    signed_ldiff: __m128i,
    ldiff: __m128i,
) -> __m128i {
    let base = _mm_add_epi16(signed_ldiff, left);
    let tldiff = _mm_abs_epi16(_mm_sub_epi16(tl, base));
    let tdiff = _mm_abs_epi16(_mm_sub_epi16(base, top));
    let min_t_tl = _mm_min_epi16(tldiff, tdiff);
    let mask_t = _mm_cmpeq_epi16(tdiff, min_t_tl);
    let t_or_tl = blend_ssse3(tl, top, mask_t);
    let mask_not_l = _mm_cmpgt_epi16(ldiff, min_t_tl);
    blend_ssse3(left, t_or_tl, mask_not_l)
}

#[target_feature(enable = "ssse3")]
fn ipred_paeth_16bpc_ssse3_giris(
    dst: &mut [u8],
    dst_stride: usize,
    edge: Edge<'_>,
    width: usize,
    height: usize,
) {
    let tl_idx = edge.topleft;
    let tl_px = read_px_16(edge.bytes, tl_idx);
    let tl_v = _mm_set1_epi16(tl_px);
    if width == 4 {
        let top = load_u8x8(mem::chunk::<u8, 8>(edge.bytes, tl_idx + 2));
        let signed_ldiff = _mm_sub_epi16(top, tl_v);
        let ldiff = _mm_abs_epi16(signed_ldiff);
        for y in 0..height {
            let left_v = _mm_set1_epi16(read_px_16(edge.bytes, tl_idx - (y + 1) * 2));
            let res = paeth_vec_ssse3(top, left_v, tl_v, signed_ldiff, ldiff);
            mem::store_u8x8(mem::chunk_mut(dst, y * dst_stride), res);
        }
    } else {
        for x in (0..width).step_by(8) {
            let top = mem::load_u8x16(mem::chunk::<u8, 16>(edge.bytes, tl_idx + 2 + x * 2));
            let signed_ldiff = _mm_sub_epi16(top, tl_v);
            let ldiff = _mm_abs_epi16(signed_ldiff);
            for y in 0..height {
                let left_v = _mm_set1_epi16(read_px_16(edge.bytes, tl_idx - (y + 1) * 2));
                let res = paeth_vec_ssse3(top, left_v, tl_v, signed_ldiff, ldiff);
                mem::store_u8x16(mem::chunk_mut(dst, y * dst_stride + x * 2), res);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// SMOOTH_V / SMOOTH_H / SMOOTH
// ---------------------------------------------------------------------------

fn ipred_smooth_v_16bpc_ssse3(
    dst: &mut [u8],
    dst_stride: usize,
    edge: Edge<'_>,
    width: usize,
    height: usize,
    angle: usize,
    max_width: usize,
    max_height: usize,
    bit_depth: BitDepth,
    bitdepth_max: u16,
) {
    if !angular_kontrol_16(
        IntraPredMode::SmoothV,
        dst,
        dst_stride,
        edge,
        width,
        height,
        angle,
        max_width,
        max_height,
        bit_depth,
        bitdepth_max,
    ) {
        return;
    }
    // SAFETY: (1) ISA: işlev yalnız `Ssse3Token` ile kurulur. (2) sınır:
    // `angular_kontrol_16` tüm kenar ve hedef sınırlarını O(1) doğruladı.
    // (3) hizalama/takma ad: hizasız erişimler `mem` yardımcılarıyladır.
    unsafe { ipred_smooth_v_16bpc_ssse3_giris(dst, dst_stride, edge, width, height) }
}

#[target_feature(enable = "ssse3")]
fn ipred_smooth_v_16bpc_ssse3_giris(
    dst: &mut [u8],
    dst_stride: usize,
    edge: Edge<'_>,
    width: usize,
    height: usize,
) {
    let tl_idx = edge.topleft;
    let bottom = _mm_set1_epi16(read_px_16(edge.bytes, tl_idx - height * 2));
    let weights_ver = &SM_WEIGHTS[height..height + height];
    if width == 4 {
        let top = load_u8x8(mem::chunk::<u8, 8>(edge.bytes, tl_idx + 2));
        let diff = _mm_sub_epi16(top, bottom);
        for y in 0..height {
            let wv = _mm_set1_epi16(i16::from(weights_ver[y]) << 7);
            let res = _mm_add_epi16(_mm_mulhrs_epi16(diff, wv), bottom);
            mem::store_u8x8(mem::chunk_mut(dst, y * dst_stride), res);
        }
    } else {
        for x in (0..width).step_by(8) {
            let top = mem::load_u8x16(mem::chunk::<u8, 16>(edge.bytes, tl_idx + 2 + x * 2));
            let diff = _mm_sub_epi16(top, bottom);
            for y in 0..height {
                let wv = _mm_set1_epi16(i16::from(weights_ver[y]) << 7);
                let res = _mm_add_epi16(_mm_mulhrs_epi16(diff, wv), bottom);
                mem::store_u8x16(mem::chunk_mut(dst, y * dst_stride + x * 2), res);
            }
        }
    }
}

fn ipred_smooth_h_16bpc_ssse3(
    dst: &mut [u8],
    dst_stride: usize,
    edge: Edge<'_>,
    width: usize,
    height: usize,
    angle: usize,
    max_width: usize,
    max_height: usize,
    bit_depth: BitDepth,
    bitdepth_max: u16,
) {
    if !angular_kontrol_16(
        IntraPredMode::SmoothH,
        dst,
        dst_stride,
        edge,
        width,
        height,
        angle,
        max_width,
        max_height,
        bit_depth,
        bitdepth_max,
    ) {
        return;
    }
    // SAFETY: (1) ISA: işlev yalnız `Ssse3Token` ile kurulur. (2) sınır:
    // `angular_kontrol_16` tüm kenar ve hedef sınırlarını O(1) doğruladı.
    // (3) hizalama/takma ad: hizasız erişimler `mem` yardımcılarıyladır.
    unsafe { ipred_smooth_h_16bpc_ssse3_giris(dst, dst_stride, edge, width, height) }
}

#[target_feature(enable = "ssse3")]
#[inline]
fn sm_weights_1d_8(w_slice: &[u8], offset: usize) -> __m128i {
    _mm_setr_epi16(
        i16::from(w_slice[offset]) << 7,
        i16::from(w_slice[offset + 1]) << 7,
        i16::from(w_slice[offset + 2]) << 7,
        i16::from(w_slice[offset + 3]) << 7,
        i16::from(w_slice[offset + 4]) << 7,
        i16::from(w_slice[offset + 5]) << 7,
        i16::from(w_slice[offset + 6]) << 7,
        i16::from(w_slice[offset + 7]) << 7,
    )
}

#[target_feature(enable = "ssse3")]
fn ipred_smooth_h_16bpc_ssse3_giris(
    dst: &mut [u8],
    dst_stride: usize,
    edge: Edge<'_>,
    width: usize,
    height: usize,
) {
    let tl_idx = edge.topleft;
    let right = _mm_set1_epi16(read_px_16(edge.bytes, tl_idx + width * 2));
    let weights_hor = &SM_WEIGHTS[width..width + width];
    if width == 4 {
        let wh = _mm_setr_epi16(
            i16::from(weights_hor[0]) << 7,
            i16::from(weights_hor[1]) << 7,
            i16::from(weights_hor[2]) << 7,
            i16::from(weights_hor[3]) << 7,
            0,
            0,
            0,
            0,
        );
        for y in 0..height {
            let left = _mm_set1_epi16(read_px_16(edge.bytes, tl_idx - (y + 1) * 2));
            let diff = _mm_sub_epi16(left, right);
            let res = _mm_add_epi16(_mm_mulhrs_epi16(diff, wh), right);
            mem::store_u8x8(mem::chunk_mut(dst, y * dst_stride), res);
        }
    } else {
        for x in (0..width).step_by(8) {
            let wh = sm_weights_1d_8(weights_hor, x);
            for y in 0..height {
                let left = _mm_set1_epi16(read_px_16(edge.bytes, tl_idx - (y + 1) * 2));
                let diff = _mm_sub_epi16(left, right);
                let res = _mm_add_epi16(_mm_mulhrs_epi16(diff, wh), right);
                mem::store_u8x16(mem::chunk_mut(dst, y * dst_stride + x * 2), res);
            }
        }
    }
}

fn ipred_smooth_16bpc_ssse3(
    dst: &mut [u8],
    dst_stride: usize,
    edge: Edge<'_>,
    width: usize,
    height: usize,
    angle: usize,
    max_width: usize,
    max_height: usize,
    bit_depth: BitDepth,
    bitdepth_max: u16,
) {
    if !angular_kontrol_16(
        IntraPredMode::Smooth,
        dst,
        dst_stride,
        edge,
        width,
        height,
        angle,
        max_width,
        max_height,
        bit_depth,
        bitdepth_max,
    ) {
        return;
    }
    // SAFETY: (1) ISA: işlev yalnız `Ssse3Token` ile kurulur. (2) sınır:
    // `angular_kontrol_16` tüm kenar ve hedef sınırlarını O(1) doğruladı.
    // (3) hizalama/takma ad: hizasız erişimler `mem` yardımcılarıyladır.
    unsafe { ipred_smooth_16bpc_ssse3_giris(dst, dst_stride, edge, width, height) }
}

#[target_feature(enable = "ssse3")]
#[inline]
fn sm_weights_2d_4(w_slice: &[u8], offset: usize) -> __m128i {
    let w0 = i16::from(w_slice[offset]);
    let w1 = i16::from(w_slice[offset + 1]);
    let w2 = i16::from(w_slice[offset + 2]);
    let w3 = i16::from(w_slice[offset + 3]);
    _mm_setr_epi16(w0, 256 - w0, w1, 256 - w1, w2, 256 - w2, w3, 256 - w3)
}

#[target_feature(enable = "ssse3")]
fn ipred_smooth_16bpc_ssse3_giris(
    dst: &mut [u8],
    dst_stride: usize,
    edge: Edge<'_>,
    width: usize,
    height: usize,
) {
    let tl_idx = edge.topleft;
    let right_px = read_px_16(edge.bytes, tl_idx + width * 2);
    let bottom_px = read_px_16(edge.bytes, tl_idx - height * 2);
    let right_v = _mm_set1_epi16(right_px);
    let bottom_v = _mm_set1_epi16(bottom_px);
    let rnd = _mm_set1_epi32(256);
    let weights_hor = &SM_WEIGHTS[width..width + width];
    let weights_ver = &SM_WEIGHTS[height..height + height];

    if width == 4 {
        let top = load_u8x8(mem::chunk::<u8, 8>(edge.bytes, tl_idx + 2));
        let top_bottom = _mm_unpacklo_epi16(top, bottom_v);
        let wh = sm_weights_2d_4(weights_hor, 0);
        for y in 0..height {
            let wv = i16::from(weights_ver[y]);
            let wv_pair = _mm_set1_epi32((i32::from(256 - wv) << 16) | (i32::from(wv) & 0xFFFF));
            let left_v = _mm_set1_epi16(read_px_16(edge.bytes, tl_idx - (y + 1) * 2));
            let left_right = _mm_unpacklo_epi16(left_v, right_v);
            let sum = _mm_add_epi32(
                _mm_madd_epi16(top_bottom, wv_pair),
                _mm_madd_epi16(left_right, wh),
            );
            let out32 = _mm_srai_epi32::<9>(_mm_add_epi32(sum, rnd));
            let out16 = _mm_packs_epi32(out32, out32);
            mem::store_u8x8(mem::chunk_mut(dst, y * dst_stride), out16);
        }
    } else {
        for x in (0..width).step_by(8) {
            let top = mem::load_u8x16(mem::chunk::<u8, 16>(edge.bytes, tl_idx + 2 + x * 2));
            let tb_lo = _mm_unpacklo_epi16(top, bottom_v);
            let tb_hi = _mm_unpackhi_epi16(top, bottom_v);
            let wh_lo = sm_weights_2d_4(weights_hor, x);
            let wh_hi = sm_weights_2d_4(weights_hor, x + 4);
            for y in 0..height {
                let wv = i16::from(weights_ver[y]);
                let wv_pair =
                    _mm_set1_epi32((i32::from(256 - wv) << 16) | (i32::from(wv) & 0xFFFF));
                let left_v = _mm_set1_epi16(read_px_16(edge.bytes, tl_idx - (y + 1) * 2));
                let left_right = _mm_unpacklo_epi16(left_v, right_v);
                let sum_lo = _mm_add_epi32(
                    _mm_madd_epi16(tb_lo, wv_pair),
                    _mm_madd_epi16(left_right, wh_lo),
                );
                let sum_hi = _mm_add_epi32(
                    _mm_madd_epi16(tb_hi, wv_pair),
                    _mm_madd_epi16(left_right, wh_hi),
                );
                let out_lo = _mm_srai_epi32::<9>(_mm_add_epi32(sum_lo, rnd));
                let out_hi = _mm_srai_epi32::<9>(_mm_add_epi32(sum_hi, rnd));
                let out16 = _mm_packs_epi32(out_lo, out_hi);
                mem::store_u8x16(mem::chunk_mut(dst, y * dst_stride + x * 2), out16);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Z1 / Z2 / Z3
// ---------------------------------------------------------------------------

pub(super) fn z1_hazirla_16<K: Kenar16>(
    top_buf: &mut [i16],
    edge: Edge<'_>,
    width: usize,
    height: usize,
    angle: usize,
    bitdepth_max: u16,
) -> (i32, usize, usize) {
    let base_angle = angle & 511;
    let is_sm = ((angle >> 9) & 1) != 0;
    let enable = (angle >> 10) != 0;
    let mut dx = i32::from(DR_INTRA_DERIVATIVE[base_angle >> 1]);
    let upsample = enable && get_upsample(width + height, 90 - base_angle, is_sm);
    let (base_inc, max_base_x) = if upsample {
        K::ust(
            top_buf,
            width + height,
            edge,
            1,
            -1,
            (width + width.min(height)) as isize,
            i32::from(bitdepth_max),
        );
        dx <<= 1;
        (2usize, 2 * (width + height) - 2)
    } else {
        let strength = if enable {
            get_filter_strength(width + height, 90 - base_angle, is_sm)
        } else {
            0
        };
        if strength > 0 {
            K::suz(
                top_buf,
                width + height,
                0,
                (width + height) as isize,
                edge,
                1,
                -1,
                (width + width.min(height)) as isize,
                strength,
            );
            (1usize, width + height - 1)
        } else {
            let n = width + width.min(height);
            for i in 0..n {
                top_buf[i] = read_edge_16(edge, 1 + i as isize) as i16;
            }
            (1usize, n - 1)
        }
    };
    let fill = top_buf[max_base_x];
    // Okuma en çok `max_base_x + 2·width + 8`'e uzanır (yatay 64 genişlikte 132).
    let fill_len = (2 * width + 16).min(132);
    // 64 kelimelik küçük tamponda dolgu sona kadar.
    let fill_end = (max_base_x + 1 + fill_len).min(top_buf.len());
    top_buf[max_base_x + 1..fill_end].fill(fill);
    (dx, base_inc, max_base_x)
}

/// Küçük z1 / z3 kenar hazırlığı (`w, h ∈ {4, 8, 16}`), tek pencereden. `m[r]`, köşeden `r`
/// örnek uzaktaki kenar örneğidir (z1'de sağa, `TERS` = z3'te aşağıya) ve `r ≥ n`'de `m[n]`
/// tekrarlanır. Süzgeç, örnekleme ve kopya bu dizide iki yönde aynıdır (çekirdekler simetrik).
/// `p` tam `n + 1` örnektir (`n ≥ 8`); `a` kenar boyunca, `b` öteki blok boyudur.
/// `buf`'ta [`z1_hazirla_16`] / [`z3_hazirla_16`] ile aynı değerler, `max_base`'ten sonra
/// okunabilen 16 kelime dolguyla yazılır. Dönüş: `(base_inc, max_base)`.
#[target_feature(enable = "ssse3")]
fn z13_kucuk_kenar16<const TERS: bool>(
    buf: &mut [i16; 64],
    p: &[u8],
    a: usize,
    b: usize,
    aci: usize,
    angle: usize,
    bitdepth_max: u16,
) -> (usize, usize) {
    let is_sm = ((angle >> 9) & 1) != 0;
    let enable = (angle >> 10) != 0;
    let (wh, n) = (a + b, a + a.min(b));
    let upsample = enable && get_upsample(wh, aci, is_sm);
    let strength = if enable && !upsample {
        get_filter_strength(wh, aci, is_sm)
    } else {
        0
    };
    let rampa = _mm_setr_epi16(0, 1, 2, 3, 4, 5, 6, 7);
    // `m[k..k + 8]`: yükleme pencerenin içinde kalır, taşan şeritler `pshufb` ile `m[n]` olur.
    let yukle = |k: usize| {
        let bas = k.min(n - 7);
        let v = if TERS {
            let v = mem::load_u8x16(mem::chunk::<u8, 16>(p, 2 * (n - 7 - bas)));
            let ters = _mm_setr_epi8(14, 15, 12, 13, 10, 11, 8, 9, 6, 7, 4, 5, 2, 3, 0, 1);
            _mm_shuffle_epi8(v, ters)
        } else {
            mem::load_u8x16(mem::chunk::<u8, 16>(p, 2 * bas))
        };
        let r = _mm_add_epi16(rampa, _mm_set1_epi16((k - bas) as i16));
        let r = _mm_min_epi16(r, _mm_set1_epi16(7));
        let m = _mm_add_epi16(_mm_mullo_epi16(r, _mm_set1_epi16(514)), _mm_set1_epi16(256));
        _mm_shuffle_epi8(v, m)
    };
    let (base_inc, max_base) = if upsample {
        let mut simdi = yukle(0);
        for j in 0..wh.div_ceil(8) {
            let sonraki = yukle(8 * j + 8);
            let orta = _mm_alignr_epi8::<2>(sonraki, simdi);
            let f = ara_ornek16(
                simdi,
                orta,
                _mm_alignr_epi8::<4>(sonraki, simdi),
                _mm_alignr_epi8::<6>(sonraki, simdi),
                bitdepth_max,
            );
            mem::store_i16x8(mem::chunk_mut(buf, 16 * j), _mm_unpacklo_epi16(orta, f));
            mem::store_i16x8(mem::chunk_mut(buf, 16 * j + 8), _mm_unpackhi_epi16(orta, f));
            simdi = sonraki;
        }
        (2, 2 * wh - 2)
    } else if strength > 0 {
        const KERNEL: [[i16; 3]; 3] = [[0, 4, 8], [0, 5, 6], [2, 4, 4]];
        let k = KERNEL[strength - 1];
        let mut simdi = yukle(0);
        // İlk parçanın solundaki örnek `m[0]`'dır.
        let mut onceki = _mm_slli_si128::<14>(simdi);
        for j in 0..wh.div_ceil(8) {
            let sonraki = yukle(8 * j + 8);
            let sol = _mm_alignr_epi8::<14>(simdi, onceki);
            let merkez = _mm_alignr_epi8::<2>(sonraki, simdi);
            let sag = _mm_alignr_epi8::<4>(sonraki, simdi);
            let dis = _mm_add_epi16(sol, _mm_alignr_epi8::<6>(sonraki, simdi));
            let t = _mm_add_epi16(
                _mm_mullo_epi16(merkez, _mm_set1_epi16(k[2])),
                _mm_mullo_epi16(_mm_add_epi16(simdi, sag), _mm_set1_epi16(k[1])),
            );
            let t = _mm_add_epi16(t, _mm_mullo_epi16(dis, _mm_set1_epi16(k[0])));
            let v = _mm_srli_epi16::<4>(_mm_add_epi16(t, _mm_set1_epi16(8)));
            mem::store_i16x8(mem::chunk_mut(buf, 8 * j), v);
            onceki = simdi;
            simdi = sonraki;
        }
        (1, wh - 1)
    } else {
        for at in (0..n).step_by(8) {
            mem::store_i16x8(mem::chunk_mut(buf, at), yukle(at + 1));
        }
        (1, n - 1)
    };
    let dolgu = _mm_set1_epi16(buf[max_base]);
    mem::store_i16x8(mem::chunk_mut(buf, max_base + 1), dolgu);
    mem::store_i16x8(mem::chunk_mut(buf, max_base + 9), dolgu);
    (base_inc, max_base)
}

/// [`z1_hazirla_16`]'nın SSSE3 / AVX2 girişi: `w, h ≤ 16` ise [`z13_kucuk_kenar16`].
#[target_feature(enable = "ssse3")]
#[inline]
pub(super) fn z1_hazirla_16_ssse3(
    top_buf: &mut [i16],
    edge: Edge<'_>,
    width: usize,
    height: usize,
    angle: usize,
    bitdepth_max: u16,
) -> (i32, usize, usize) {
    if width <= 16
        && height <= 16
        && let Some(buf) = top_buf.first_chunk_mut::<64>()
        && let Some(p) = edge
            .bytes
            .get(edge.topleft..)
            .and_then(|s| s.get(..2 * (width + width.min(height) + 1)))
    {
        let base_angle = angle & 511;
        let aci = 90 - base_angle;
        let (base_inc, max_base_x) =
            z13_kucuk_kenar16::<false>(buf, p, width, height, aci, angle, bitdepth_max);
        let dx = i32::from(DR_INTRA_DERIVATIVE[base_angle >> 1]) << (base_inc - 1);
        return (dx, base_inc, max_base_x);
    }
    z1_hazirla_16::<Ssse3Kenar16>(top_buf, edge, width, height, angle, bitdepth_max)
}

/// [`z3_hazirla_16`]'nın SSSE3 / AVX2 girişi: `w, h ≤ 16` ise [`z13_kucuk_kenar16`].
#[target_feature(enable = "ssse3")]
#[inline]
pub(super) fn z3_hazirla_16_ssse3(
    col_buf: &mut [i16],
    edge: Edge<'_>,
    width: usize,
    height: usize,
    angle: usize,
    bitdepth_max: u16,
) -> (i32, usize, usize) {
    let n = height + width.min(height);
    if width <= 16
        && height <= 16
        && let Some(buf) = col_buf.first_chunk_mut::<64>()
        && let Some(p) = edge
            .topleft
            .checked_sub(2 * n)
            .and_then(|o| edge.bytes.get(o..))
            .and_then(|s| s.get(..2 * (n + 1)))
    {
        let base_angle = angle & 511;
        let aci = base_angle - 180;
        let (base_inc, max_base_y) =
            z13_kucuk_kenar16::<true>(buf, p, height, width, aci, angle, bitdepth_max);
        let dy = i32::from(DR_INTRA_DERIVATIVE[(270 - base_angle) >> 1]) << (base_inc - 1);
        return (dy, base_inc, max_base_y);
    }
    z3_hazirla_16::<Ssse3Kenar16>(col_buf, edge, width, height, angle, bitdepth_max)
}

fn ipred_z1_16bpc_ssse3(
    dst: &mut [u8],
    dst_stride: usize,
    edge: Edge<'_>,
    width: usize,
    height: usize,
    angle: usize,
    max_width: usize,
    max_height: usize,
    bit_depth: BitDepth,
    bitdepth_max: u16,
) {
    if !angular_kontrol_16(
        IntraPredMode::Z1,
        dst,
        dst_stride,
        edge,
        width,
        height,
        angle,
        max_width,
        max_height,
        bit_depth,
        bitdepth_max,
    ) {
        return;
    }
    // SAFETY: (1) ISA: işlev yalnız `Ssse3Token` ile kurulur. (2) sınır:
    // `angular_kontrol_16` tüm kenar ve hedef sınırlarını O(1) doğruladı.
    // (3) hizalama/takma ad: hizasız erişimler `mem` yardımcılarıyladır.
    unsafe { ipred_z1_16bpc_ssse3_giris(dst, dst_stride, edge, width, height, angle, bitdepth_max) }
}

#[target_feature(enable = "ssse3")]
fn ipred_z1_16bpc_ssse3_giris(
    dst: &mut [u8],
    dst_stride: usize,
    edge: Edge<'_>,
    width: usize,
    height: usize,
    angle: usize,
    bitdepth_max: u16,
) {
    // Küçük bloklarda (w, h ≤ 16) yazılan ve okunan aralık 64 kelimeye sığar; 320 kelimelik
    // tampon yalnız büyük bloklarda sıfırlanır (her çağrıda 640 baytlık memset yerine).
    let mut kucuk = [0i16; 64];
    let mut buyuk: [i16; 320];
    let top_buf: &mut [i16] = if width <= 16 && height <= 16 {
        &mut kucuk
    } else {
        buyuk = [0i16; 320];
        &mut buyuk
    };
    let (dx, base_inc, max_base_x) =
        z1_hazirla_16_ssse3(top_buf, edge, width, height, angle, bitdepth_max);
    let top_buf: &[i16] = top_buf;
    let fill = top_buf[max_base_x];
    let mut xpos = dx;

    if base_inc == 1 {
        for y in 0..height {
            let base = (xpos >> 6) as usize;
            if base >= max_base_x {
                splat_dc_ssse3(
                    &mut dst[y * dst_stride..],
                    dst_stride,
                    width,
                    height - y,
                    fill,
                );
                break;
            }
            let vf = _mm_set1_epi16(((xpos & 0x3E) as i16) << 9);
            if width == 4 {
                let v0 = mem::load_i16x8(mem::chunk(top_buf, base));
                let v1 = mem::load_i16x8(mem::chunk(top_buf, base + 1));
                let out = _mm_add_epi16(v0, _mm_mulhrs_epi16(_mm_sub_epi16(v1, v0), vf));
                mem::store_u8x8(mem::chunk_mut(dst, y * dst_stride), out);
            } else {
                for x in (0..width).step_by(8) {
                    let v0 = mem::load_i16x8(mem::chunk(top_buf, base + x));
                    let v1 = mem::load_i16x8(mem::chunk(top_buf, base + x + 1));
                    let out = _mm_add_epi16(v0, _mm_mulhrs_epi16(_mm_sub_epi16(v1, v0), vf));
                    mem::store_u8x16(mem::chunk_mut(dst, y * dst_stride + x * 2), out);
                }
            }
            xpos += dx;
        }
    } else {
        let shuf = _mm_setr_epi8(0, 1, 4, 5, 8, 9, 12, 13, 2, 3, 6, 7, 10, 11, 14, 15);
        for y in 0..height {
            let base = (xpos >> 6) as usize;
            if base >= max_base_x {
                splat_dc_ssse3(
                    &mut dst[y * dst_stride..],
                    dst_stride,
                    width,
                    height - y,
                    fill,
                );
                break;
            }
            let vf = _mm_set1_epi16(((xpos & 0x3E) as i16) << 9);
            if width == 4 {
                let raw = _mm_shuffle_epi8(mem::load_i16x8(mem::chunk(top_buf, base)), shuf);
                let v0 = raw;
                let v1 = _mm_bsrli_si128::<8>(raw);
                let out = _mm_add_epi16(v0, _mm_mulhrs_epi16(_mm_sub_epi16(v1, v0), vf));
                mem::store_u8x8(mem::chunk_mut(dst, y * dst_stride), out);
            } else {
                let raw0 = _mm_shuffle_epi8(mem::load_i16x8(mem::chunk(top_buf, base)), shuf);
                let raw1 = _mm_shuffle_epi8(mem::load_i16x8(mem::chunk(top_buf, base + 8)), shuf);
                let v0 = _mm_unpacklo_epi64(raw0, raw1);
                let v1 = _mm_unpackhi_epi64(raw0, raw1);
                let out = _mm_add_epi16(v0, _mm_mulhrs_epi16(_mm_sub_epi16(v1, v0), vf));
                mem::store_u8x16(mem::chunk_mut(dst, y * dst_stride), out);
            }
            xpos += dx;
        }
    }
}

/// z2 4×4 karosunun sol sütunu: sütun `c` (`x0 + c`) için satır `y0`'ın sol dizini
/// `li0 = sol − ((−(x0 + c + 1)·dy) >> 6) − y0·ys`; `[li0 − 7, li0]` tek 16 baytlık yüklemeyle
/// okunur, `pshufb` (`maske`) dört satırın `(v0, v1)` çiftlerini `[v0 r0..r3 | v1 r0..r3]`
/// düzenine koyar. Sütunda soldan okuyan şerit yoksa dizin tampon içine kırpılır (değer kullanılmaz).
macro_rules! z2_sol_sutun {
    ($buf:expr, $son:expr, $sol:expr, $dy:expr, $xc:expr, $yoff:expr, $maske:expr) => {{
        let li0: isize = $sol - ((-(($xc) as isize + 1) * $dy) >> 6) - $yoff;
        let s = (li0 - 7).clamp(0, $son) as usize;
        core::arch::x86_64::_mm_shuffle_epi8(
            $crate::dsp::x86::mem::load_i16x8($crate::dsp::x86::mem::chunk($buf, s)),
            $maske,
        )
    }};
}

/// z2 4×4 karosunun üst satırı: `taban + bx` konumundan tek 16 baytlık yükleme, `pshufb`
/// (`maske`) `[v0 c0..c3 | v1 c0..c3]` düzenini kurar (`inc = 2`'de çift/tek ayrımı). Satırda
/// üstten okuyan şerit yoksa dizin tampon içine kırpılır (değer kullanılmaz).
macro_rules! z2_ust_satir {
    ($buf:expr, $son:expr, $taban:expr, $bx:expr, $maske:expr) => {{
        let s = ($taban + $bx).clamp(0, $son) as usize;
        core::arch::x86_64::_mm_shuffle_epi8(
            $crate::dsp::x86::mem::load_i16x8($crate::dsp::x86::mem::chunk($buf, s)),
            $maske,
        )
    }};
}

/// 16 bpc z2'nin 4×4 karosu (dav1d `ipred_z2` w4/w8 yöntemi): `y0..y0 + 4` satırları ×
/// `x0..x0 + 4` sütunları birlikte, yalnız SSSE3 komutlarıyla (SSSE3 ve AVX2 gövdeleri ortak).
/// Üst katkı satır başına bir yükleme + `pshufb`; sol katkı sütun başına bir yükleme + `pshufb`
/// ve 4×4 kelime devriği. Sütun kesirleri yazmaçta, sol dizinleri skaler hesaplanır (yığın dizisi
/// ve öğe öğe toplama yok). Şerit `(r, c)` `taban_x(r) + c·inc ≥ 0` ise üstten, değilse soldan
/// (skaler gövdeyle aynı kural); karonun tamamı üstten ya da soldan ise öbür yol atlanır.
/// Kullanılan şeritlerin yüklemeleri her zaman tamponun içindedir (üst: `taban_x ≥ −3·inc`;
/// sol: `li0 ∈ [taban − 2h − 2, taban + 6]`), kullanılmayanların dizinleri kırpılır.
/// Argümanlar: `xpos` satır `y0`'ın `xpos`'u, `inc` 1/2 (üst yukarı örnekleme), `ys` 1/2 (sol
/// yukarı örnekleme), `sol` = `taban − 1 − ul`.
macro_rules! z2_karo4 {
    ($dst:expr, $ds:expr, $buf:expr, $taban:expr, $y0:expr, $x0:expr, $xpos:expr, $dx:expr,
     $dy:expr, $inc:expr, $ys:expr, $sol:expr) => {{
        use core::arch::x86_64 as x;
        use $crate::dsp::x86::mem;
        let dst: &mut [u8] = &mut *$dst;
        let (ds, buf, taban): (usize, &[i16], isize) = ($ds, $buf, $taban);
        let (y0, x0, xpos, dx, dy): (usize, usize, isize, isize, isize) = ($y0, $x0, $xpos, $dx, $dy);
        let (inc, ys, sol): (isize, isize, isize) = ($inc, $ys, $sol);
        let son = buf.len() as isize - 8;
        let xc = x0 as isize * inc;
        let xp = [xpos, xpos - dx, xpos - 2 * dx, xpos - 3 * dx];
        let bx = [
            (xp[0] >> 6) + xc,
            (xp[1] >> 6) + xc,
            (xp[2] >> 6) + xc,
            (xp[3] >> 6) + xc,
        ];
        // `xpos` satırdan satıra azalır: en küçük taban son satırda, en büyüğü ilk satırda.
        let tum_ust = bx[3] >= 0;
        let tum_sol = bx[0] + 3 * inc < 0;
        let sifir = x::_mm_setzero_si128();
        let (u01, u23) = if tum_sol {
            (sifir, sifir)
        } else {
            let m = if inc == 1 {
                x::_mm_setr_epi8(0, 1, 2, 3, 4, 5, 6, 7, 2, 3, 4, 5, 6, 7, 8, 9)
            } else {
                x::_mm_setr_epi8(0, 1, 4, 5, 8, 9, 12, 13, 2, 3, 6, 7, 10, 11, 14, 15)
            };
            let s0 = $crate::dsp::x86::ipred16_ssse3::z2_ust_satir!(buf, son, taban, bx[0], m);
            let s1 = $crate::dsp::x86::ipred16_ssse3::z2_ust_satir!(buf, son, taban, bx[1], m);
            let s2 = $crate::dsp::x86::ipred16_ssse3::z2_ust_satir!(buf, son, taban, bx[2], m);
            let s3 = $crate::dsp::x86::ipred16_ssse3::z2_ust_satir!(buf, son, taban, bx[3], m);
            let f = [
                ((xp[0] & 0x3E) as i16) << 9,
                ((xp[1] & 0x3E) as i16) << 9,
                ((xp[2] & 0x3E) as i16) << 9,
                ((xp[3] & 0x3E) as i16) << 9,
            ];
            let f01 = x::_mm_setr_epi16(f[0], f[0], f[0], f[0], f[1], f[1], f[1], f[1]);
            let f23 = x::_mm_setr_epi16(f[2], f[2], f[2], f[2], f[3], f[3], f[3], f[3]);
            let (a01, b01) = (x::_mm_unpacklo_epi64(s0, s1), x::_mm_unpackhi_epi64(s0, s1));
            let (a23, b23) = (x::_mm_unpacklo_epi64(s2, s3), x::_mm_unpackhi_epi64(s2, s3));
            (
                x::_mm_add_epi16(a01, x::_mm_mulhrs_epi16(x::_mm_sub_epi16(b01, a01), f01)),
                x::_mm_add_epi16(a23, x::_mm_mulhrs_epi16(x::_mm_sub_epi16(b23, a23), f23)),
            )
        };
        let (l01, l23) = if tum_ust {
            (sifir, sifir)
        } else {
            let m = if ys == 1 {
                x::_mm_setr_epi8(14, 15, 12, 13, 10, 11, 8, 9, 12, 13, 10, 11, 8, 9, 6, 7)
            } else {
                x::_mm_setr_epi8(14, 15, 10, 11, 6, 7, 2, 3, 12, 13, 8, 9, 4, 5, 0, 1)
            };
            let yoff = y0 as isize * ys;
            let p0 = $crate::dsp::x86::ipred16_ssse3::z2_sol_sutun!(buf, son, sol, dy, x0, yoff, m);
            let p1 = $crate::dsp::x86::ipred16_ssse3::z2_sol_sutun!(buf, son, sol, dy, x0 + 1, yoff, m);
            let p2 = $crate::dsp::x86::ipred16_ssse3::z2_sol_sutun!(buf, son, sol, dy, x0 + 2, yoff, m);
            let p3 = $crate::dsp::x86::ipred16_ssse3::z2_sol_sutun!(buf, son, sol, dy, x0 + 3, yoff, m);
            // Sütun düzeni → satır düzeni (4×4 kelime devriği, `v0` ve `v1` yarıları birlikte).
            let t0 = x::_mm_unpacklo_epi16(p0, p1);
            let t1 = x::_mm_unpacklo_epi16(p2, p3);
            let t2 = x::_mm_unpackhi_epi16(p0, p1);
            let t3 = x::_mm_unpackhi_epi16(p2, p3);
            let (a01, a23) = (x::_mm_unpacklo_epi32(t0, t1), x::_mm_unpackhi_epi32(t0, t1));
            let (b01, b23) = (x::_mm_unpacklo_epi32(t2, t3), x::_mm_unpackhi_epi32(t2, t3));
            // Sütun kesri `((−(x + 1)·dy) & 0x3E) << 9` (satırdan bağımsız); alt 6 bit için
            // 16 bitlik çarpım yeter.
            let xs = x::_mm_add_epi16(
                x::_mm_setr_epi16(1, 2, 3, 4, 1, 2, 3, 4),
                x::_mm_set1_epi16(x0 as i16),
            );
            let af = x::_mm_slli_epi16::<9>(x::_mm_and_si128(
                x::_mm_mullo_epi16(xs, x::_mm_set1_epi16(-(dy as i16))),
                x::_mm_set1_epi16(0x3E),
            ));
            (
                x::_mm_add_epi16(a01, x::_mm_mulhrs_epi16(x::_mm_sub_epi16(b01, a01), af)),
                x::_mm_add_epi16(a23, x::_mm_mulhrs_epi16(x::_mm_sub_epi16(b23, a23), af)),
            )
        };
        let (o01, o23) = if tum_ust {
            (u01, u23)
        } else if tum_sol {
            (l01, l23)
        } else {
            let ci = x::_mm_mullo_epi16(
                x::_mm_setr_epi16(0, 1, 2, 3, 0, 1, 2, 3),
                x::_mm_set1_epi16(inc as i16),
            );
            let b = bx.map(|v| v as i16);
            let m01 = x::_mm_cmpgt_epi16(
                sifir,
                x::_mm_add_epi16(ci, x::_mm_setr_epi16(b[0], b[0], b[0], b[0], b[1], b[1], b[1], b[1])),
            );
            let m23 = x::_mm_cmpgt_epi16(
                sifir,
                x::_mm_add_epi16(ci, x::_mm_setr_epi16(b[2], b[2], b[2], b[2], b[3], b[3], b[3], b[3])),
            );
            (
                x::_mm_or_si128(x::_mm_and_si128(m01, l01), x::_mm_andnot_si128(m01, u01)),
                x::_mm_or_si128(x::_mm_and_si128(m23, l23), x::_mm_andnot_si128(m23, u23)),
            )
        };
        let r0 = y0 * ds + 2 * x0;
        mem::store_u8x8(mem::chunk_mut(dst, r0), o01);
        mem::store_u8x8(mem::chunk_mut(dst, r0 + ds), x::_mm_bsrli_si128::<8>(o01));
        mem::store_u8x8(mem::chunk_mut(dst, r0 + 2 * ds), o23);
        mem::store_u8x8(mem::chunk_mut(dst, r0 + 3 * ds), x::_mm_bsrli_si128::<8>(o23));
    }};
}

/// `w ∈ {4, 8}` z2 bloğunun tamamı 4×4 karolarla ([`z2_karo4`], dört satır birlikte). `z`:
/// hazırlanmış [`Z2Hazirlik`], `taban`: köşenin tampondaki konumu.
macro_rules! z2_karolar16 {
    ($dst:expr, $ds:expr, $z:expr, $taban:expr, $w:expr, $h:expr) => {{
        let ust = 1 + isize::from($z.upsample_above);
        let sol = 1 + isize::from($z.upsample_left);
        let mut xp = (ust << 6) - $z.dx;
        for y0 in (0..$h).step_by(4) {
            for x0 in (0..$w).step_by(4) {
                $crate::dsp::x86::ipred16_ssse3::z2_karo4!(
                    $dst,
                    $ds,
                    &$z.buffer,
                    $taban,
                    y0,
                    x0,
                    xp,
                    $z.dx,
                    $z.dy,
                    ust,
                    sol,
                    $taban - sol
                );
            }
            xp -= 4 * $z.dx;
        }
    }};
}
pub(super) use {z2_karo4, z2_karolar16, z2_sol_sutun, z2_ust_satir};

/// z2'nin geniş blok yolunda (`w ≥ 16`; `w + h > 16` olduğundan kenar yukarı örneklenmez) bir
/// sütun grubunun en çok kayan pencere sayısı: dizin aralığı `h ≤ 64`, pencere başına 8 örnek.
const Z2_PENCERE16: usize = 9;

/// Geniş z2: sekiz sütunluk grubun sol kenar okuma düzeni (8 bpc `z2` geniş yolunun 16 bitlik
/// karşılığı). `x` sütununun sol örneği `köşe − 1 − y + c(x)` ve bir altıdır
/// (`c = ⌈dy·(x + 1) / 64⌉`): satır ilerledikçe yalnız pencerenin adresi kayar, kelime
/// dizinleri ve kesirler sabittir.
pub(super) struct Z2SolGrup16 {
    /// Sütun kesri `f << 9` (`pmulhrsw`).
    kesir: __m128i,
    /// Pencere başına kelime dizinleri (pencere dışı sütun `0x8080`).
    maske: [__m128i; Z2_PENCERE16],
    /// Kullanılan pencere sayısı (0: grup hiçbir satırda sol kenardan okumaz).
    n: usize,
    /// İlk pencerenin `TMP_BASE − y`ye göre başlangıcı.
    bas: isize,
}

impl Z2SolGrup16 {
    /// `x0 .. x0 + 8` sütunları. `c > h` olan sütun hiçbir satırda sol kenardan okumaz
    /// (`dx·dy ≤ 64²`).
    #[inline]
    #[target_feature(enable = "ssse3")]
    pub(super) fn yeni(x0: usize, dy: usize, height: usize) -> Self {
        let c0 = (dy * (x0 + 1)).div_ceil(64);
        let mut g = Self {
            kesir: _mm_setzero_si128(),
            maske: [_mm_setzero_si128(); Z2_PENCERE16],
            n: 0,
            bas: 0,
        };
        if c0 > height {
            // Sonucu her satırda maskelenir; `bas = 0` ile okuması tamponun içindedir.
            return g;
        }
        g.bas = c0 as isize - 1;
        let son = (dy * (x0 + 8)).div_ceil(64).min(height);
        g.n = (son - c0) / 8 + 1;
        // `dy·(x + 1) ≤ 1023 · 64`: işaretsiz 16 bite sığar, `+ 63` de taşmaz.
        let t = _mm_add_epi16(
            _mm_set1_epi16((dy * x0) as u16 as i16),
            _mm_mullo_epi16(
                _mm_set1_epi16(dy as i16),
                _mm_setr_epi16(1, 2, 3, 4, 5, 6, 7, 8),
            ),
        );
        let f = _mm_and_si128(_mm_sub_epi16(_mm_setzero_si128(), t), _mm_set1_epi16(0x3e));
        g.kesir = _mm_slli_epi16::<9>(f);
        let c = _mm_srli_epi16::<6>(_mm_add_epi16(t, _mm_set1_epi16(63)));
        let gecerli = _mm_cmpgt_epi16(_mm_set1_epi16(height as i16 + 1), c);
        let mut k = _mm_sub_epi16(c, _mm_set1_epi16(c0 as i16));
        for m in g.maske.iter_mut().take(g.n) {
            let ic = _mm_and_si128(
                gecerli,
                _mm_and_si128(
                    _mm_cmpgt_epi16(k, _mm_set1_epi16(-1)),
                    _mm_cmpgt_epi16(_mm_set1_epi16(8), k),
                ),
            );
            // Kelime `i` → bayt çifti `(2i, 2i + 1)`.
            let bayt = _mm_add_epi16(
                _mm_mullo_epi16(k, _mm_set1_epi16(0x0202)),
                _mm_set1_epi16(0x0100),
            );
            *m = _mm_or_si128(
                _mm_and_si128(ic, bayt),
                _mm_andnot_si128(ic, _mm_set1_epi8(-128)),
            );
            k = _mm_sub_epi16(k, _mm_set1_epi16(8));
        }
        g
    }

    /// `y` satırının sekiz sol kenar tahmini.
    #[inline]
    #[target_feature(enable = "ssse3")]
    pub(super) fn satir(&self, buf: &[i16; TMP_LEN], y: usize) -> __m128i {
        let p = (TMP_BASE + self.bas) as usize - y;
        let sec = |at: usize| -> __m128i {
            let mut v = _mm_shuffle_epi8(mem::load_i16x8(mem::chunk(buf, at)), self.maske[0]);
            for k in 1..self.n {
                let w = mem::load_i16x8(mem::chunk(buf, at + 8 * k));
                v = _mm_or_si128(v, _mm_shuffle_epi8(w, self.maske[k]));
            }
            v
        };
        let (v0, v1) = (sec(p), sec(p - 1));
        _mm_add_epi16(v0, _mm_mulhrs_epi16(_mm_sub_epi16(v1, v0), self.kesir))
    }
}

/// z2'de ilk `n` sütunun tümünü sol kenardan okuyan ilk satır (en çok `height`): `x` sütunu
/// ancak `dx·(y + 1) > 64·(x + 1)` iken soldan okur.
#[inline(always)]
pub(super) fn z2_ilk_sol_satir(n: usize, dx: usize, height: usize) -> usize {
    (64 * n / dx).min(height)
}

/// z2'nin geniş blok gövdesi (`w ≥ 16`), sekiz sütunluk şeritler: satırlar tümü üst kenardan,
/// karışık ve tümü sol kenardan diye üç aralığa ayrılır.
#[target_feature(enable = "ssse3")]
fn z2_genis16_ssse3(
    dst: &mut [u8],
    dst_stride: usize,
    buf: &[i16; TMP_LEN],
    width: usize,
    height: usize,
    dx: usize,
    dy: usize,
) {
    let rampa = _mm_setr_epi16(0, 1, 2, 3, 4, 5, 6, 7);
    let ust = |xpos: isize, x0: usize| -> __m128i {
        let f = _mm_set1_epi16(((xpos & 0x3e) as i16) << 9);
        let at = (TMP_BASE + (xpos >> 6)) as usize + x0;
        let v0 = mem::load_i16x8(mem::chunk(buf, at));
        let v1 = mem::load_i16x8(mem::chunk(buf, at + 1));
        _mm_add_epi16(v0, _mm_mulhrs_epi16(_mm_sub_epi16(v1, v0), f))
    };
    for x0 in (0..width).step_by(8) {
        let karisik = z2_ilk_sol_satir(x0 + 1, dx, height);
        let sol = z2_ilk_sol_satir(x0 + 8, dx, height);
        for y in 0..karisik {
            let v = ust(64 - (dx * (y + 1)) as isize, x0);
            mem::store_u8x16(mem::chunk_mut(dst, y * dst_stride + 2 * x0), v);
        }
        if karisik == height {
            continue;
        }
        let g = Z2SolGrup16::yeni(x0, dy, height);
        for y in karisik..sol {
            let xpos = 64 - (dx * (y + 1)) as isize;
            let n = -((xpos >> 6) + x0 as isize);
            let m = _mm_cmpgt_epi16(_mm_set1_epi16(n as i16), rampa);
            let v = blend_ssse3(ust(xpos, x0), g.satir(buf, y), m);
            mem::store_u8x16(mem::chunk_mut(dst, y * dst_stride + 2 * x0), v);
        }
        for y in sol..height {
            let v = g.satir(buf, y);
            mem::store_u8x16(mem::chunk_mut(dst, y * dst_stride + 2 * x0), v);
        }
    }
}

/// z2 kenar tamponu ve adımları. `N`: genel yolda [`TMP_LEN`] (köşe [`TMP_BASE`]'te), küçük
/// bloklarda [`KUCUK_TMP`] (köşe [`KUCUK_TABAN`]'da); küçük blok başına 514 bayt yerine 96 bayt
/// sıfırlanır.
pub(super) struct Z2Hazirlik<const N: usize = TMP_LEN> {
    pub buffer: [i16; N],
    pub dx: isize,
    pub dy: isize,
    pub upsample_above: bool,
    pub upsample_left: bool,
}

impl<const N: usize> Z2Hazirlik<N> {
    /// Sıfır tamponlu hazırlık; arayanın çerçevesinde kurulur ve [`z2_hazirla_16`] doğrudan
    /// buraya yazar.
    #[inline(always)]
    pub(super) fn yeni() -> Self {
        Self {
            buffer: [0i16; N],
            dx: 0,
            dy: 0,
            upsample_above: false,
            upsample_left: false,
        }
    }
}

/// z2 kenar tamponunu ve adımlarını arayanın [`Z2Hazirlik`] yapısına (`z`, [`Z2Hazirlik::yeni`]
/// ile kurulmuş) yazar. Yapı değerle döndürülseydi derleyici yerel kopyayı 536 baytlık memcpy ile
/// arayana taşıyordu; arayanın hemen ardından gelen okumaları da bu kopyanın geniş saklamalarından
/// iletilemiyordu.
pub(super) fn z2_hazirla_16<K: Kenar16>(
    z: &mut Z2Hazirlik,
    edge: Edge<'_>,
    width: usize,
    height: usize,
    angle: usize,
    max_width: usize,
    max_height: usize,
    bitdepth_max: u16,
) {
    let base_angle = angle & 511;
    let is_sm = ((angle >> 9) & 1) != 0;
    let enable = (angle >> 10) != 0;
    let mut dy = DR_INTRA_DERIVATIVE[(base_angle - 90) >> 1] as isize;
    let mut dx = DR_INTRA_DERIVATIVE[(180 - base_angle) >> 1] as isize;
    let upsample_left = enable && get_upsample(width + height, 180 - base_angle, is_sm);
    let upsample_above = enable && get_upsample(width + height, base_angle - 90, is_sm);
    z.upsample_above = upsample_above;
    z.upsample_left = upsample_left;
    let buffer = &mut z.buffer;
    let base = TMP_BASE;
    let bdmax = i32::from(bitdepth_max);

    if upsample_above {
        K::ust(
            &mut buffer[TMP_BASE as usize..],
            width + 1,
            edge,
            0,
            0,
            (width + 1) as isize,
            bdmax,
        );
        dx <<= 1;
    } else {
        let strength = if enable {
            get_filter_strength(width + height, base_angle - 90, is_sm)
        } else {
            0
        };
        if strength > 0 {
            K::suz(
                &mut buffer[(TMP_BASE + 1) as usize..],
                width,
                0,
                width.min(max_width) as isize,
                edge,
                1,
                -1,
                width as isize,
                strength,
            );
        } else {
            for i in 0..width {
                buffer[(base + 1 + i as isize) as usize] =
                    read_edge_16(edge, 1 + i as isize) as i16;
            }
        }
    }

    if upsample_left {
        K::ust(
            &mut buffer[(TMP_BASE - 2 * height as isize) as usize..],
            height + 1,
            edge,
            -(height as isize),
            0,
            (height + 1) as isize,
            bdmax,
        );
        dy <<= 1;
    } else {
        let strength = if enable {
            get_filter_strength(width + height, 180 - base_angle, is_sm)
        } else {
            0
        };
        if strength > 0 {
            K::suz(
                &mut buffer[(TMP_BASE - height as isize) as usize..],
                height,
                height.saturating_sub(max_height) as isize,
                height as isize,
                edge,
                -(height as isize),
                0,
                (height + 1) as isize,
                strength,
            );
        } else {
            for i in 0..height {
                buffer[(base - height as isize + i as isize) as usize] =
                    read_edge_16(edge, -(height as isize) + i as isize) as i16;
            }
        }
    }
    buffer[base as usize] = read_edge_16(edge, 0) as i16;
    z.dx = dx;
    z.dy = dy;
}

/// Küçük z2 hazırlığının (`w, h ∈ {4, 8}`) kenar penceresi: köşeden 8 örnek geri, 9 örnek ileri.
const KUCUK_KENAR: usize = 34;

/// Küçük z2 tamponunun boyu ve köşenin konumu. Kullanılan şeritlerin sekiz kelimelik yüklemeleri
/// `[köşe − 16, köşe + 17)` içindedir (yukarı örneklemede: solda son karonun ilk satırı
/// `köşe − 9`'da biter, üstte son karonun ilk satırı en çok `köşe + 9`'da başlar).
pub(super) const KUCUK_TMP: usize = 48;
pub(super) const KUCUK_TABAN: isize = 24;
const _: () = assert!(KUCUK_TABAN >= 16 && KUCUK_TMP as isize >= KUCUK_TABAN + 17);

/// `w, h ∈ {4, 8}` ise ve pencere kenar diliminin içindeyse [`z2_hazirla_kucuk16`]'nın kenar
/// penceresi.
#[inline(always)]
pub(super) fn z2_kucuk_kenar16(
    edge: Edge<'_>,
    width: usize,
    height: usize,
) -> Option<&[u8; KUCUK_KENAR]> {
    if width > 8 || height > 8 {
        return None;
    }
    edge.bytes
        .get(edge.topleft.checked_sub(16)?..)?
        .first_chunk()
}

/// `w, h ∈ {4, 8}` (`sekiz`: 8 mi) için [`z2_hazirla_16`] ile aynı kenar (köşe
/// [`KUCUK_TABAN`]'da) ve adımlar. Kenar tek pencereden (`p[16]` köşe) okunur, sınır bir kez
/// denetlenir. Yazma sırası sol, üst, köşedir: sekiz kelimelik saklamaların fazlası sonraki
/// yazımın altında kalır ya da okunmayan bölgededir (üst okuma dizini en çok `w`, yukarı
/// örneklemede `2w`).
#[target_feature(enable = "ssse3")]
pub(super) fn z2_hazirla_kucuk16(
    z: &mut Z2Hazirlik<KUCUK_TMP>,
    p: &[u8; KUCUK_KENAR],
    sekiz: (bool, bool),
    angle: usize,
    max_width: usize,
    max_height: usize,
    bitdepth_max: u16,
) {
    const TB: usize = KUCUK_TABAN as usize;
    let boy = |s: bool| if s { 8usize } else { 4 };
    let (width, height) = (boy(sekiz.0), boy(sekiz.1));
    let base_angle = angle & 511;
    let is_sm = ((angle >> 9) & 1) != 0;
    let enable = (angle >> 10) != 0;
    let (ust_aci, sol_aci) = (base_angle - 90, 180 - base_angle);
    let mut dy = DR_INTRA_DERIVATIVE[ust_aci >> 1] as isize;
    let mut dx = DR_INTRA_DERIVATIVE[sol_aci >> 1] as isize;
    let wh = width + height;
    z.upsample_left = enable && get_upsample(wh, sol_aci, is_sm);
    z.upsample_above = enable && get_upsample(wh, ust_aci, is_sm);
    let guc = |aci: usize| {
        if enable {
            get_filter_strength(wh, aci, is_sm)
        } else {
            0
        }
    };
    let buffer = &mut z.buffer;
    let yuk = |at: usize| mem::load_u8x16(mem::chunk::<u8, 16>(p, at));
    let sec = |v: __m128i, m: &[u8; 16]| _mm_shuffle_epi8(v, mem::load_u8x16(m));

    let sol_at = 16 - 2 * height;
    let (s0, s1) = (yuk(sol_at), yuk(sol_at + 2));
    let sag = &UST_KAYDIR[usize::from(sekiz.1)][0];
    if z.upsample_left {
        let f = ara_ornek16(sec(s0, &ALT_KAYDIR[0]), s0, s1, sec(s1, sag), bitdepth_max);
        mem::store_i16x8(
            mem::chunk_mut(buffer, TB - 2 * height),
            _mm_unpacklo_epi16(s0, f),
        );
        if sekiz.1 {
            mem::store_i16x8(mem::chunk_mut(buffer, TB - 8), _mm_unpackhi_epi16(s0, f));
        }
        dy <<= 1;
    } else {
        let g = guc(sol_aci);
        let v = if g > 0 {
            suz_kucuk16(
                sec(s0, &ALT_KAYDIR[0]),
                s0,
                s1,
                g,
                height.saturating_sub(max_height),
                height,
            )
        } else {
            s0
        };
        mem::store_i16x8(mem::chunk_mut(buffer, TB - height), v);
    }

    let (u0, u1) = (yuk(16), yuk(18));
    let sag = &UST_KAYDIR[usize::from(sekiz.0)][0];
    if z.upsample_above {
        let f = ara_ornek16(sec(u0, &ALT_KAYDIR[0]), u0, u1, sec(u1, sag), bitdepth_max);
        mem::store_i16x8(mem::chunk_mut(buffer, TB), _mm_unpacklo_epi16(u0, f));
        if sekiz.0 {
            mem::store_i16x8(mem::chunk_mut(buffer, TB + 8), _mm_unpackhi_epi16(u0, f));
        }
        buffer[TB + 2 * width] = read_px_16(p, 16 + 2 * width);
        dx <<= 1;
    } else {
        let g = guc(ust_aci);
        let v = if g > 0 {
            suz_kucuk16(u0, u1, sec(u1, sag), g, 0, width.min(max_width))
        } else {
            u1
        };
        mem::store_i16x8(mem::chunk_mut(buffer, TB + 1), v);
    }
    buffer[TB] = read_px_16(p, 16);
    z.dx = dx;
    z.dy = dy;
}

/// Yukarı örneklemenin ara değeri `(9 (b + c) − a − d + 8) >> 4`, `[0, bitdepth_max]`'a kırpılmış
/// (türetim: [`upsample_edge16_ssse3`]).
#[target_feature(enable = "ssse3")]
#[inline]
fn ara_ornek16(a: __m128i, b: __m128i, c: __m128i, d: __m128i, bitdepth_max: u16) -> __m128i {
    let bc = _mm_add_epi16(b, c);
    let x = _mm_sub_epi16(bc, _mm_add_epi16(a, d));
    let f = _mm_add_epi16(_mm_add_epi16(bc, _mm_srai_epi16::<3>(x)), _mm_set1_epi16(1));
    _mm_min_epi16(
        _mm_max_epi16(_mm_srai_epi16::<1>(f), _mm_setzero_si128()),
        _mm_set1_epi16(bitdepth_max as i16),
    )
}

/// Küçük kenarın süzgeci: `w + h ≤ 16` iken [`get_filter_strength`] en çok 2 verir, yani iki dış
/// dokunuş (güç 3) yoktur. `[alt, ust)` dışındaki örnekler merkezden kopyalanır.
#[target_feature(enable = "ssse3")]
#[inline]
fn suz_kucuk16(
    a1: __m128i,
    orta: __m128i,
    b1: __m128i,
    guc: usize,
    alt: usize,
    ust: usize,
) -> __m128i {
    debug_assert!(guc == 1 || guc == 2);
    let yan = _mm_add_epi16(a1, b1);
    // Ağırlıklar /16: [4 8 4], [5 6 5].
    let toplam = if guc == 1 {
        _mm_slli_epi16::<2>(_mm_add_epi16(yan, _mm_add_epi16(orta, orta)))
    } else {
        _mm_add_epi16(
            _mm_mullo_epi16(yan, _mm_set1_epi16(5)),
            _mm_mullo_epi16(orta, _mm_set1_epi16(6)),
        )
    };
    let v = _mm_srli_epi16::<4>(_mm_add_epi16(toplam, _mm_set1_epi16(8)));
    let i = _mm_setr_epi16(0, 1, 2, 3, 4, 5, 6, 7);
    let m = _mm_and_si128(
        _mm_cmpgt_epi16(i, _mm_set1_epi16(alt as i16 - 1)),
        _mm_cmpgt_epi16(_mm_set1_epi16(ust as i16), i),
    );
    blend_ssse3(orta, v, m)
}

fn ipred_z2_16bpc_ssse3(
    dst: &mut [u8],
    dst_stride: usize,
    edge: Edge<'_>,
    width: usize,
    height: usize,
    angle: usize,
    max_width: usize,
    max_height: usize,
    bit_depth: BitDepth,
    bitdepth_max: u16,
) {
    if !angular_kontrol_16(
        IntraPredMode::Z2,
        dst,
        dst_stride,
        edge,
        width,
        height,
        angle,
        max_width,
        max_height,
        bit_depth,
        bitdepth_max,
    ) {
        return;
    }
    // SAFETY: (1) ISA: işlev yalnız `Ssse3Token` ile kurulur. (2) sınır:
    // `angular_kontrol_16` tüm kenar ve hedef sınırlarını O(1) doğruladı.
    // (3) hizalama/takma ad: hizasız erişimler `mem` yardımcılarıyladır.
    unsafe {
        ipred_z2_16bpc_ssse3_giris(
            dst,
            dst_stride,
            edge,
            width,
            height,
            angle,
            max_width,
            max_height,
            bitdepth_max,
        )
    }
}

#[target_feature(enable = "ssse3")]
fn ipred_z2_16bpc_ssse3_giris(
    dst: &mut [u8],
    dst_stride: usize,
    edge: Edge<'_>,
    width: usize,
    height: usize,
    angle: usize,
    max_width: usize,
    max_height: usize,
    bitdepth_max: u16,
) {
    if let Some(p) = z2_kucuk_kenar16(edge, width, height) {
        let mut z = Z2Hazirlik::<KUCUK_TMP>::yeni();
        let sekiz = (width == 8, height == 8);
        z2_hazirla_kucuk16(&mut z, p, sekiz, angle, max_width, max_height, bitdepth_max);
        z2_karolar16!(dst, dst_stride, z, KUCUK_TABAN, width, height);
        return;
    }
    let mut z = Z2Hazirlik::yeni();
    z2_hazirla_16::<Ssse3Kenar16>(
        &mut z,
        edge,
        width,
        height,
        angle,
        max_width,
        max_height,
        bitdepth_max,
    );
    if width <= 8 {
        z2_karolar16!(dst, dst_stride, z, TMP_BASE, width, height);
        return;
    }
    let (dx, dy) = (z.dx as usize, z.dy as usize);
    z2_genis16_ssse3(dst, dst_stride, &z.buffer, width, height, dx, dy);
}

pub(super) fn z3_hazirla_16<K: Kenar16>(
    col_buf: &mut [i16],
    edge: Edge<'_>,
    width: usize,
    height: usize,
    angle: usize,
    bitdepth_max: u16,
) -> (i32, usize, usize) {
    let base_angle = angle & 511;
    let is_sm = ((angle >> 9) & 1) != 0;
    let enable = (angle >> 10) != 0;
    let a = base_angle - 180;
    let mut dy = i32::from(DR_INTRA_DERIVATIVE[(270 - base_angle) >> 1]);
    let upsample = enable && get_upsample(width + height, a, is_sm);
    let strength = if enable && !upsample {
        get_filter_strength(width + height, a, is_sm)
    } else {
        0
    };
    // Süzgeç / yukarı örnekleme çıktısı (sol kenar aşağıdan yukarı) doğrudan `col_buf`'a yazılır
    // ve yerinde ters çevrilir (ayrı 514 baytlık ara tampon ve skaler kopya yok).
    let (base_inc, max_base_y) = if upsample {
        K::ust(
            col_buf,
            width + height,
            edge,
            -((width + height) as isize),
            width.saturating_sub(height) as isize,
            (width + height + 1) as isize,
            i32::from(bitdepth_max),
        );
        let max_by = 2 * (width + height) - 2;
        col_buf[..=max_by].reverse();
        dy <<= 1;
        (2usize, max_by)
    } else if strength > 0 {
        K::suz(
            col_buf,
            width + height,
            0,
            (width + height) as isize,
            edge,
            -((width + height) as isize),
            width.saturating_sub(height) as isize,
            (width + height + 1) as isize,
            strength,
        );
        let max_by = width + height - 1;
        col_buf[..=max_by].reverse();
        (1usize, max_by)
    } else {
        let max_by = height + width.min(height) - 1;
        for b in 0..=max_by {
            col_buf[b] = read_edge_16(edge, -(1 + b as isize)) as i16;
        }
        (1usize, max_by)
    };
    let fill = col_buf[max_base_y];
    // Okuma en çok `max_base_y + 17`'ye uzanır; 64 kelimelik küçük tamponda dolgu sona kadar.
    let fill_end = (max_base_y + 1 + 132).min(col_buf.len());
    col_buf[max_base_y + 1..fill_end].fill(fill);
    (dy, base_inc, max_base_y)
}

fn ipred_z3_16bpc_ssse3(
    dst: &mut [u8],
    dst_stride: usize,
    edge: Edge<'_>,
    width: usize,
    height: usize,
    angle: usize,
    max_width: usize,
    max_height: usize,
    bit_depth: BitDepth,
    bitdepth_max: u16,
) {
    if !angular_kontrol_16(
        IntraPredMode::Z3,
        dst,
        dst_stride,
        edge,
        width,
        height,
        angle,
        max_width,
        max_height,
        bit_depth,
        bitdepth_max,
    ) {
        return;
    }
    // SAFETY: (1) ISA: işlev yalnız `Ssse3Token` ile kurulur. (2) sınır:
    // `angular_kontrol_16` tüm kenar ve hedef sınırlarını O(1) doğruladı.
    // (3) hizalama/takma ad: hizasız erişimler `mem` yardımcılarıyladır.
    unsafe { ipred_z3_16bpc_ssse3_giris(dst, dst_stride, edge, width, height, angle, bitdepth_max) }
}

#[target_feature(enable = "ssse3")]
#[inline]
fn z3_col4_ssse3(col_buf: &[i16], base: usize, base_inc: usize, vf: __m128i) -> __m128i {
    if base_inc == 1 {
        let v0 = mem::load_i16x8(mem::chunk(col_buf, base));
        let v1 = mem::load_i16x8(mem::chunk(col_buf, base + 1));
        _mm_add_epi16(v0, _mm_mulhrs_epi16(_mm_sub_epi16(v1, v0), vf))
    } else {
        let shuf = _mm_setr_epi8(0, 1, 4, 5, 8, 9, 12, 13, 2, 3, 6, 7, 10, 11, 14, 15);
        let raw = _mm_shuffle_epi8(mem::load_i16x8(mem::chunk(col_buf, base)), shuf);
        let v0 = raw;
        let v1 = _mm_bsrli_si128::<8>(raw);
        _mm_add_epi16(v0, _mm_mulhrs_epi16(_mm_sub_epi16(v1, v0), vf))
    }
}

#[target_feature(enable = "ssse3")]
fn ipred_z3_16bpc_ssse3_giris(
    dst: &mut [u8],
    dst_stride: usize,
    edge: Edge<'_>,
    width: usize,
    height: usize,
    angle: usize,
    bitdepth_max: u16,
) {
    // Küçük bloklarda (w, h ≤ 16) yazılan ve okunan aralık 64 kelimeye sığar; 320 kelimelik
    // tampon yalnız büyük bloklarda sıfırlanır (her çağrıda 640 baytlık memset yerine).
    let mut kucuk = [0i16; 64];
    let mut buyuk: [i16; 320];
    let col_buf: &mut [i16] = if width <= 16 && height <= 16 {
        &mut kucuk
    } else {
        buyuk = [0i16; 320];
        &mut buyuk
    };
    let (dy, base_inc, max_base_y) =
        z3_hazirla_16_ssse3(col_buf, edge, width, height, angle, bitdepth_max);
    let col_buf: &[i16] = col_buf;

    for x in (0..width).step_by(4) {
        let yp0 = (x as i32 + 1) * dy;
        let yp1 = (x as i32 + 2) * dy;
        let yp2 = (x as i32 + 3) * dy;
        let yp3 = (x as i32 + 4) * dy;
        let b0 = ((yp0 >> 6) as usize).min(max_base_y);
        let b1 = ((yp1 >> 6) as usize).min(max_base_y);
        let b2 = ((yp2 >> 6) as usize).min(max_base_y);
        let b3 = ((yp3 >> 6) as usize).min(max_base_y);
        let vf0 = _mm_set1_epi16(((yp0 & 0x3E) as i16) << 9);
        let vf1 = _mm_set1_epi16(((yp1 & 0x3E) as i16) << 9);
        let vf2 = _mm_set1_epi16(((yp2 & 0x3E) as i16) << 9);
        let vf3 = _mm_set1_epi16(((yp3 & 0x3E) as i16) << 9);

        if base_inc == 1 && height >= 8 {
            for y in (0..height).step_by(8) {
                let c0 = z3_col4_ssse3(col_buf, (b0 + y).min(max_base_y), 1, vf0);
                let c1 = z3_col4_ssse3(col_buf, (b1 + y).min(max_base_y), 1, vf1);
                let c2 = z3_col4_ssse3(col_buf, (b2 + y).min(max_base_y), 1, vf2);
                let c3 = z3_col4_ssse3(col_buf, (b3 + y).min(max_base_y), 1, vf3);

                let t0_lo = _mm_unpacklo_epi16(c0, c1);
                let t1_lo = _mm_unpacklo_epi16(c2, c3);
                let r01 = _mm_unpacklo_epi32(t0_lo, t1_lo);
                let r23 = _mm_unpackhi_epi32(t0_lo, t1_lo);

                let t0_hi = _mm_unpackhi_epi16(c0, c1);
                let t1_hi = _mm_unpackhi_epi16(c2, c3);
                let r45 = _mm_unpacklo_epi32(t0_hi, t1_hi);
                let r67 = _mm_unpackhi_epi32(t0_hi, t1_hi);

                mem::store_u8x8(mem::chunk_mut(dst, y * dst_stride + x * 2), r01);
                mem::store_u8x8(
                    mem::chunk_mut(dst, (y + 1) * dst_stride + x * 2),
                    _mm_bsrli_si128::<8>(r01),
                );
                mem::store_u8x8(mem::chunk_mut(dst, (y + 2) * dst_stride + x * 2), r23);
                mem::store_u8x8(
                    mem::chunk_mut(dst, (y + 3) * dst_stride + x * 2),
                    _mm_bsrli_si128::<8>(r23),
                );
                mem::store_u8x8(mem::chunk_mut(dst, (y + 4) * dst_stride + x * 2), r45);
                mem::store_u8x8(
                    mem::chunk_mut(dst, (y + 5) * dst_stride + x * 2),
                    _mm_bsrli_si128::<8>(r45),
                );
                mem::store_u8x8(mem::chunk_mut(dst, (y + 6) * dst_stride + x * 2), r67);
                mem::store_u8x8(
                    mem::chunk_mut(dst, (y + 7) * dst_stride + x * 2),
                    _mm_bsrli_si128::<8>(r67),
                );
            }
        } else {
            for y in (0..height).step_by(4) {
                let step = y * base_inc;
                let c0 = z3_col4_ssse3(col_buf, (b0 + step).min(max_base_y), base_inc, vf0);
                let c1 = z3_col4_ssse3(col_buf, (b1 + step).min(max_base_y), base_inc, vf1);
                let c2 = z3_col4_ssse3(col_buf, (b2 + step).min(max_base_y), base_inc, vf2);
                let c3 = z3_col4_ssse3(col_buf, (b3 + step).min(max_base_y), base_inc, vf3);

                let t0 = _mm_unpacklo_epi16(c0, c1);
                let t1 = _mm_unpacklo_epi16(c2, c3);
                let r01 = _mm_unpacklo_epi32(t0, t1);
                let r23 = _mm_unpackhi_epi32(t0, t1);

                mem::store_u8x8(mem::chunk_mut(dst, y * dst_stride + x * 2), r01);
                mem::store_u8x8(
                    mem::chunk_mut(dst, (y + 1) * dst_stride + x * 2),
                    _mm_bsrli_si128::<8>(r01),
                );
                mem::store_u8x8(mem::chunk_mut(dst, (y + 2) * dst_stride + x * 2), r23);
                mem::store_u8x8(
                    mem::chunk_mut(dst, (y + 3) * dst_stride + x * 2),
                    _mm_bsrli_si128::<8>(r23),
                );
            }
        }
    }
}

// ---------------------------------------------------------------------------
// FILTER_PRED
// ---------------------------------------------------------------------------

fn ipred_filter_16bpc_ssse3(
    dst: &mut [u8],
    dst_stride: usize,
    edge: Edge<'_>,
    width: usize,
    height: usize,
    angle: usize,
    max_width: usize,
    max_height: usize,
    bit_depth: BitDepth,
    bitdepth_max: u16,
) {
    if !angular_kontrol_16(
        IntraPredMode::Filter,
        dst,
        dst_stride,
        edge,
        width,
        height,
        angle,
        max_width,
        max_height,
        bit_depth,
        bitdepth_max,
    ) {
        return;
    }
    // SAFETY: (1) ISA: işlev yalnız `Ssse3Token` ile kurulur. (2) sınır:
    // `angular_kontrol_16` tüm kenar ve hedef sınırlarını O(1) doğruladı.
    // (3) hizalama/takma ad: hizasız erişimler `mem` yardımcılarıyladır.
    unsafe {
        ipred_filter_16bpc_ssse3_giris(
            dst,
            dst_stride,
            edge,
            width,
            height,
            angle & 511,
            bitdepth_max,
        )
    }
}

#[target_feature(enable = "ssse3")]
#[inline]
fn sign_extend_i8x16_ssse3(v: __m128i) -> (__m128i, __m128i) {
    let sign = _mm_cmpgt_epi8(_mm_setzero_si128(), v);
    (_mm_unpacklo_epi8(v, sign), _mm_unpackhi_epi8(v, sign))
}

#[target_feature(enable = "ssse3")]
fn ipred_filter_16bpc_ssse3_giris(
    dst: &mut [u8],
    dst_stride: usize,
    edge: Edge<'_>,
    width: usize,
    height: usize,
    filter_idx: usize,
    bitdepth_max: u16,
) {
    let taps_raw = &FILTER_INTRA_TAPS[filter_idx];
    let mut taps_u8 = [[0u8; 16]; 4];
    for g in 0..4 {
        for i in 0..16 {
            taps_u8[g][i] = taps_raw[g * 16 + i] as u8;
        }
    }
    let (t01_lo, t01_hi) = sign_extend_i8x16_ssse3(mem::load_u8x16(&taps_u8[0]));
    let (t23_lo, t23_hi) = sign_extend_i8x16_ssse3(mem::load_u8x16(&taps_u8[1]));
    let (t45_lo, t45_hi) = sign_extend_i8x16_ssse3(mem::load_u8x16(&taps_u8[2]));
    let (t67_lo, t67_hi) = sign_extend_i8x16_ssse3(mem::load_u8x16(&taps_u8[3]));

    let zero = _mm_setzero_si128();
    let max_v = _mm_set1_epi16(bitdepth_max as i16);
    let rnd = _mm_set1_epi32(8);
    let tl_idx = edge.topleft;

    for y in (0..height).step_by(2) {
        for x in (0..width).step_by(4) {
            let group = x / 4;
            let (p0, p1, p2, p3, p4) = if y == 0 {
                if group == 0 {
                    (
                        read_px_16(edge.bytes, tl_idx),
                        read_px_16(edge.bytes, tl_idx + 2),
                        read_px_16(edge.bytes, tl_idx + 4),
                        read_px_16(edge.bytes, tl_idx + 6),
                        read_px_16(edge.bytes, tl_idx + 8),
                    )
                } else {
                    let col = x * 2;
                    (
                        read_px_16(edge.bytes, tl_idx + col),
                        read_px_16(edge.bytes, tl_idx + col + 2),
                        read_px_16(edge.bytes, tl_idx + col + 4),
                        read_px_16(edge.bytes, tl_idx + col + 6),
                        read_px_16(edge.bytes, tl_idx + col + 8),
                    )
                }
            } else {
                let top_row = (y - 1) * dst_stride;
                let p0 = if group == 0 {
                    read_px_16(edge.bytes, tl_idx - y * 2)
                } else {
                    read_px_16(dst, top_row + (x - 1) * 2)
                };
                (
                    p0,
                    read_px_16(dst, top_row + x * 2),
                    read_px_16(dst, top_row + (x + 1) * 2),
                    read_px_16(dst, top_row + (x + 2) * 2),
                    read_px_16(dst, top_row + (x + 3) * 2),
                )
            };
            let (p5, p6) = if group == 0 {
                (
                    read_px_16(edge.bytes, tl_idx - (y + 1) * 2),
                    read_px_16(edge.bytes, tl_idx - (y + 2) * 2),
                )
            } else {
                (
                    read_px_16(dst, y * dst_stride + (x - 1) * 2),
                    read_px_16(dst, (y + 1) * dst_stride + (x - 1) * 2),
                )
            };

            let p = _mm_setr_epi16(p0, p1, p2, p3, p4, p5, p6, 0);
            let p01 = _mm_shuffle_epi32::<0x00>(p);
            let p23 = _mm_shuffle_epi32::<0x55>(p);
            let p45 = _mm_shuffle_epi32::<0xAA>(p);
            let p67 = _mm_shuffle_epi32::<0xFF>(p);

            let acc_lo = _mm_add_epi32(
                _mm_add_epi32(_mm_madd_epi16(t01_lo, p01), _mm_madd_epi16(t23_lo, p23)),
                _mm_add_epi32(
                    _mm_add_epi32(_mm_madd_epi16(t45_lo, p45), _mm_madd_epi16(t67_lo, p67)),
                    rnd,
                ),
            );
            let acc_hi = _mm_add_epi32(
                _mm_add_epi32(_mm_madd_epi16(t01_hi, p01), _mm_madd_epi16(t23_hi, p23)),
                _mm_add_epi32(
                    _mm_add_epi32(_mm_madd_epi16(t45_hi, p45), _mm_madd_epi16(t67_hi, p67)),
                    rnd,
                ),
            );
            let s_lo = _mm_srai_epi32::<4>(acc_lo);
            let s_hi = _mm_srai_epi32::<4>(acc_hi);
            let packed = _mm_packs_epi32(s_lo, s_hi);
            let clipped = _mm_min_epi16(_mm_max_epi16(packed, zero), max_v);

            mem::store_u8x8(mem::chunk_mut(dst, y * dst_stride + x * 2), clipped);
            mem::store_u8x8(
                mem::chunk_mut(dst, (y + 1) * dst_stride + x * 2),
                _mm_bsrli_si128::<8>(clipped),
            );
        }
    }
}

// ---------------------------------------------------------------------------
// CfL AC (4:2:0, 4:2:2, 4:4:4)
// ---------------------------------------------------------------------------

fn cfl_ac_420_16bpc_ssse3(
    ac: &mut [i16],
    y: &[u8],
    y_stride: usize,
    w_pad: usize,
    h_pad: usize,
    cw: usize,
    ch: usize,
    bit_depth: BitDepth,
) {
    if !cfl_ac_kontrol_16(0, ac, y, y_stride, w_pad, h_pad, cw, ch, bit_depth) {
        return;
    }
    // SAFETY: (1) ISA: işlev yalnız `Ssse3Token` ile kurulur. (2) sınır:
    // `cfl_ac_kontrol_16` tüm tampon sınırlarını O(1) doğruladı.
    // (3) hizalama/takma ad: hizasız erişimler `mem` yardımcılarıyladır.
    unsafe { cfl_ac_16bpc_ssse3_giris::<true, true>(ac, y, y_stride, w_pad, h_pad, cw, ch) }
}

fn cfl_ac_422_16bpc_ssse3(
    ac: &mut [i16],
    y: &[u8],
    y_stride: usize,
    w_pad: usize,
    h_pad: usize,
    cw: usize,
    ch: usize,
    bit_depth: BitDepth,
) {
    if !cfl_ac_kontrol_16(1, ac, y, y_stride, w_pad, h_pad, cw, ch, bit_depth) {
        return;
    }
    // SAFETY: (1) ISA: işlev yalnız `Ssse3Token` ile kurulur. (2) sınır:
    // `cfl_ac_kontrol_16` tüm tampon sınırlarını O(1) doğruladı.
    // (3) hizalama/takma ad: hizasız erişimler `mem` yardımcılarıyladır.
    unsafe { cfl_ac_16bpc_ssse3_giris::<true, false>(ac, y, y_stride, w_pad, h_pad, cw, ch) }
}

fn cfl_ac_444_16bpc_ssse3(
    ac: &mut [i16],
    y: &[u8],
    y_stride: usize,
    w_pad: usize,
    h_pad: usize,
    cw: usize,
    ch: usize,
    bit_depth: BitDepth,
) {
    if !cfl_ac_kontrol_16(2, ac, y, y_stride, w_pad, h_pad, cw, ch, bit_depth) {
        return;
    }
    // SAFETY: (1) ISA: işlev yalnız `Ssse3Token` ile kurulur. (2) sınır:
    // `cfl_ac_kontrol_16` tüm tampon sınırlarını O(1) doğruladı.
    // (3) hizalama/takma ad: hizasız erişimler `mem` yardımcılarıyladır.
    unsafe { cfl_ac_16bpc_ssse3_giris::<false, false>(ac, y, y_stride, w_pad, h_pad, cw, ch) }
}

#[target_feature(enable = "ssse3")]
fn cfl_ac_16bpc_ssse3_giris<const SS_HOR: bool, const SS_VER: bool>(
    ac: &mut [i16],
    y: &[u8],
    y_stride: usize,
    w_pad: usize,
    h_pad: usize,
    cw: usize,
    ch: usize,
) {
    let visible_w = cw - 4 * w_pad;
    let visible_h = ch - 4 * h_pad;

    if SS_HOR {
        let weight = _mm_set1_epi16(if SS_VER { 2 } else { 4 });
        for row in 0..visible_h {
            let luma_row = row << usize::from(SS_VER);
            let r0 = luma_row * y_stride;
            let r1 = (luma_row + 1) * y_stride;
            for x in (0..visible_w).step_by(4) {
                let col_bytes = x * 4;
                let v0 = mem::load_u8x16(mem::chunk::<u8, 16>(y, r0 + col_bytes));
                let mut sum32 = _mm_madd_epi16(v0, weight);
                if SS_VER {
                    let v1 = mem::load_u8x16(mem::chunk::<u8, 16>(y, r1 + col_bytes));
                    sum32 = _mm_add_epi32(sum32, _mm_madd_epi16(v1, weight));
                }
                let packed = _mm_packs_epi32(sum32, sum32);
                let mut tmp = [0i16; 8];
                mem::store_i16x8(&mut tmp, packed);
                ac[row * cw + x..row * cw + x + 4].copy_from_slice(&tmp[..4]);
            }
            if visible_w < cw {
                let last = ac[row * cw + visible_w - 1];
                for x in visible_w..cw {
                    ac[row * cw + x] = last;
                }
            }
        }
    } else {
        for row in 0..visible_h {
            let r0 = row * y_stride;
            if visible_w == 4 {
                let v0 = load_u8x8(mem::chunk::<u8, 8>(y, r0));
                let scaled = _mm_slli_epi16::<3>(v0);
                let mut tmp = [0i16; 8];
                mem::store_i16x8(&mut tmp, scaled);
                ac[row * cw..row * cw + 4].copy_from_slice(&tmp[..4]);
            } else {
                for x in (0..visible_w).step_by(8) {
                    let v0 = mem::load_u8x16(mem::chunk::<u8, 16>(y, r0 + x * 2));
                    let scaled = _mm_slli_epi16::<3>(v0);
                    mem::store_i16x8(mem::chunk_mut(ac, row * cw + x), scaled);
                }
            }
            if visible_w < cw {
                let last = ac[row * cw + visible_w - 1];
                for x in visible_w..cw {
                    ac[row * cw + x] = last;
                }
            }
        }
    }

    for row in visible_h..ch {
        for x in (0..cw).step_by(4) {
            for k in 0..4 {
                ac[row * cw + x + k] = ac[(visible_h - 1) * cw + x + k];
            }
        }
    }

    let total = cw * ch;
    let ones = _mm_set1_epi16(1);
    let mut sum_v = _mm_setzero_si128();
    for c in ac[..total].as_chunks::<8>().0 {
        let v = mem::load_i16x8(c);
        sum_v = _mm_add_epi32(sum_v, _mm_madd_epi16(v, ones));
    }
    let h = _mm_hadd_epi32(sum_v, sum_v);
    let h = _mm_hadd_epi32(h, h);
    let log2sz = cw.trailing_zeros() + ch.trailing_zeros();
    let dc_avg = ((_mm_cvtsi128_si32(h) + ((1i32 << log2sz) >> 1)) >> log2sz) as i16;
    let dc_v = _mm_set1_epi16(dc_avg);
    for c in ac[..total].as_chunks_mut::<8>().0 {
        let v = mem::load_i16x8(c);
        mem::store_i16x8(c, _mm_sub_epi16(v, dc_v));
    }
}

// ---------------------------------------------------------------------------
// CfL PRED (DC, LEFT_DC, TOP_DC, DC_128)
// ---------------------------------------------------------------------------

fn cfl_pred_dc_16bpc_ssse3(
    dst: &mut [u8],
    dst_stride: usize,
    edge: Edge<'_>,
    width: usize,
    height: usize,
    ac: &[i16],
    alpha: i32,
    bit_depth: BitDepth,
    bitdepth_max: u16,
) {
    if !cfl_pred_kontrol_16(
        CflPredMode::Dc,
        dst,
        dst_stride,
        edge,
        width,
        height,
        ac,
        alpha,
        bit_depth,
        bitdepth_max,
    ) {
        return;
    }
    // SAFETY: (1) ISA: işlev yalnız `Ssse3Token` ile kurulur. (2) sınır:
    // `cfl_pred_kontrol_16` tüm tampon sınırlarını O(1) doğruladı.
    // (3) hizalama/takma ad: hizasız erişimler `mem` yardımcılarıyladır.
    unsafe {
        cfl_pred_16bpc_ssse3_giris(
            CflPredMode::Dc,
            dst,
            dst_stride,
            edge,
            width,
            height,
            ac,
            alpha,
            bitdepth_max,
        )
    }
}

fn cfl_pred_left_dc_16bpc_ssse3(
    dst: &mut [u8],
    dst_stride: usize,
    edge: Edge<'_>,
    width: usize,
    height: usize,
    ac: &[i16],
    alpha: i32,
    bit_depth: BitDepth,
    bitdepth_max: u16,
) {
    if !cfl_pred_kontrol_16(
        CflPredMode::LeftDc,
        dst,
        dst_stride,
        edge,
        width,
        height,
        ac,
        alpha,
        bit_depth,
        bitdepth_max,
    ) {
        return;
    }
    // SAFETY: (1) ISA: işlev yalnız `Ssse3Token` ile kurulur. (2) sınır:
    // `cfl_pred_kontrol_16` tüm tampon sınırlarını O(1) doğruladı.
    // (3) hizalama/takma ad: hizasız erişimler `mem` yardımcılarıyladır.
    unsafe {
        cfl_pred_16bpc_ssse3_giris(
            CflPredMode::LeftDc,
            dst,
            dst_stride,
            edge,
            width,
            height,
            ac,
            alpha,
            bitdepth_max,
        )
    }
}

fn cfl_pred_top_dc_16bpc_ssse3(
    dst: &mut [u8],
    dst_stride: usize,
    edge: Edge<'_>,
    width: usize,
    height: usize,
    ac: &[i16],
    alpha: i32,
    bit_depth: BitDepth,
    bitdepth_max: u16,
) {
    if !cfl_pred_kontrol_16(
        CflPredMode::TopDc,
        dst,
        dst_stride,
        edge,
        width,
        height,
        ac,
        alpha,
        bit_depth,
        bitdepth_max,
    ) {
        return;
    }
    // SAFETY: (1) ISA: işlev yalnız `Ssse3Token` ile kurulur. (2) sınır:
    // `cfl_pred_kontrol_16` tüm tampon sınırlarını O(1) doğruladı.
    // (3) hizalama/takma ad: hizasız erişimler `mem` yardımcılarıyladır.
    unsafe {
        cfl_pred_16bpc_ssse3_giris(
            CflPredMode::TopDc,
            dst,
            dst_stride,
            edge,
            width,
            height,
            ac,
            alpha,
            bitdepth_max,
        )
    }
}

fn cfl_pred_dc_128_16bpc_ssse3(
    dst: &mut [u8],
    dst_stride: usize,
    edge: Edge<'_>,
    width: usize,
    height: usize,
    ac: &[i16],
    alpha: i32,
    bit_depth: BitDepth,
    bitdepth_max: u16,
) {
    if !cfl_pred_kontrol_16(
        CflPredMode::Dc128,
        dst,
        dst_stride,
        edge,
        width,
        height,
        ac,
        alpha,
        bit_depth,
        bitdepth_max,
    ) {
        return;
    }
    // SAFETY: (1) ISA: işlev yalnız `Ssse3Token` ile kurulur. (2) sınır:
    // `cfl_pred_kontrol_16` tüm tampon sınırlarını O(1) doğruladı.
    // (3) hizalama/takma ad: hizasız erişimler `mem` yardımcılarıyladır.
    unsafe {
        cfl_pred_16bpc_ssse3_giris(
            CflPredMode::Dc128,
            dst,
            dst_stride,
            edge,
            width,
            height,
            ac,
            alpha,
            bitdepth_max,
        )
    }
}

#[target_feature(enable = "ssse3")]
#[inline]
fn cfl_pred_8_ssse3(
    ac_v: __m128i,
    dc_v: __m128i,
    alpha_sign: __m128i,
    alpha_mag: __m128i,
    zero: __m128i,
    max_v: __m128i,
) -> __m128i {
    let ac_clamped = _mm_max_epi16(ac_v, _mm_set1_epi16(-32767));
    let sign = _mm_sign_epi16(ac_clamped, alpha_sign);
    let abs_ac = _mm_abs_epi16(ac_clamped);
    let scaled = _mm_mulhrs_epi16(abs_ac, alpha_mag);
    let signed = _mm_sign_epi16(scaled, sign);
    let pred = _mm_add_epi16(dc_v, signed);
    _mm_min_epi16(_mm_max_epi16(pred, zero), max_v)
}

#[target_feature(enable = "ssse3")]
fn cfl_pred_16bpc_ssse3_giris(
    mode: CflPredMode,
    dst: &mut [u8],
    dst_stride: usize,
    edge: Edge<'_>,
    width: usize,
    height: usize,
    ac: &[i16],
    alpha: i32,
    bitdepth_max: u16,
) {
    let dc = match mode {
        CflPredMode::Dc => dc_gen_ssse3(edge, width, height) as i16,
        CflPredMode::LeftDc => dc_gen_left_ssse3(edge, height) as i16,
        CflPredMode::TopDc => dc_gen_top_ssse3(edge, width) as i16,
        CflPredMode::Dc128 => ((bitdepth_max + 1) >> 1) as i16,
    };
    let dc_v = _mm_set1_epi16(dc);
    let alpha_sign = _mm_set1_epi16(alpha as i16);
    let alpha_mag = _mm_slli_epi16::<9>(_mm_abs_epi16(alpha_sign));
    let zero = _mm_setzero_si128();
    let max_v = _mm_set1_epi16(bitdepth_max as i16);

    if width == 4 {
        for y in (0..height).step_by(2) {
            let ac_v = mem::load_i16x8(mem::chunk(ac, y * 4));
            let res = cfl_pred_8_ssse3(ac_v, dc_v, alpha_sign, alpha_mag, zero, max_v);
            mem::store_u8x8(mem::chunk_mut(dst, y * dst_stride), res);
            mem::store_u8x8(
                mem::chunk_mut(dst, (y + 1) * dst_stride),
                _mm_bsrli_si128::<8>(res),
            );
        }
    } else {
        for y in 0..height {
            for x in (0..width).step_by(8) {
                let ac_v = mem::load_i16x8(mem::chunk(ac, y * width + x));
                let res = cfl_pred_8_ssse3(ac_v, dc_v, alpha_sign, alpha_mag, zero, max_v);
                mem::store_u8x16(mem::chunk_mut(dst, y * dst_stride + x * 2), res);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// PAL_PRED
// ---------------------------------------------------------------------------

fn pal_pred_16bpc_ssse3(
    dst: &mut [u8],
    dst_stride: usize,
    pal: &[u8],
    idx: &[u8],
    w: usize,
    h: usize,
    bit_depth: BitDepth,
) {
    if !pal_pred_kontrol_16(dst, dst_stride, pal, idx, w, h, bit_depth) {
        return;
    }
    // SAFETY: (1) ISA: işlev yalnız `Ssse3Token` ile kurulur. (2) sınır:
    // `pal_pred_kontrol_16` tüm tampon sınırlarını O(1) doğruladı.
    // (3) hizalama/takma ad: hizasız erişimler `mem` yardımcılarıyladır.
    unsafe { pal_pred_16bpc_ssse3_giris(dst, dst_stride, pal, idx, w, h) }
}

#[target_feature(enable = "ssse3")]
fn pal_pred_16bpc_ssse3_giris(
    dst: &mut [u8],
    dst_stride: usize,
    pal: &[u8],
    idx: &[u8],
    w: usize,
    h: usize,
) {
    let pal_v = mem::load_u8x16(mem::chunk::<u8, 16>(pal, 0));
    let shuf_lo = _mm_setr_epi8(0, 2, 4, 6, 8, 10, 12, 14, 0, 2, 4, 6, 8, 10, 12, 14);
    let shuf_hi = _mm_setr_epi8(1, 3, 5, 7, 9, 11, 13, 15, 1, 3, 5, 7, 9, 11, 13, 15);
    let pal_lo = _mm_shuffle_epi8(pal_v, shuf_lo);
    let pal_hi = _mm_shuffle_epi8(pal_v, shuf_hi);
    let mask7 = _mm_set1_epi8(0x07);

    if w == 4 {
        for y in (0..h).step_by(4) {
            let idx_v = load_u8x8(mem::chunk::<u8, 8>(idx, y * 2));
            let lo_nib = _mm_and_si128(idx_v, mask7);
            let hi_nib = _mm_and_si128(_mm_srli_epi16::<4>(idx_v), mask7);
            let unpacked = _mm_unpacklo_epi8(lo_nib, hi_nib);
            let b_lo = _mm_shuffle_epi8(pal_lo, unpacked);
            let b_hi = _mm_shuffle_epi8(pal_hi, unpacked);
            let px01 = _mm_unpacklo_epi8(b_lo, b_hi);
            let px23 = _mm_unpackhi_epi8(b_lo, b_hi);
            mem::store_u8x8(mem::chunk_mut(dst, y * dst_stride), px01);
            mem::store_u8x8(
                mem::chunk_mut(dst, (y + 1) * dst_stride),
                _mm_bsrli_si128::<8>(px01),
            );
            mem::store_u8x8(mem::chunk_mut(dst, (y + 2) * dst_stride), px23);
            mem::store_u8x8(
                mem::chunk_mut(dst, (y + 3) * dst_stride),
                _mm_bsrli_si128::<8>(px23),
            );
        }
    } else if w == 8 {
        for y in (0..h).step_by(2) {
            let idx_v = load_u8x8(mem::chunk::<u8, 8>(idx, y * 4));
            let lo_nib = _mm_and_si128(idx_v, mask7);
            let hi_nib = _mm_and_si128(_mm_srli_epi16::<4>(idx_v), mask7);
            let unpacked = _mm_unpacklo_epi8(lo_nib, hi_nib);
            let b_lo = _mm_shuffle_epi8(pal_lo, unpacked);
            let b_hi = _mm_shuffle_epi8(pal_hi, unpacked);
            let px0 = _mm_unpacklo_epi8(b_lo, b_hi);
            let px1 = _mm_unpackhi_epi8(b_lo, b_hi);
            mem::store_u8x16(mem::chunk_mut(dst, y * dst_stride), px0);
            mem::store_u8x16(mem::chunk_mut(dst, (y + 1) * dst_stride), px1);
        }
    } else {
        let idx_row = w / 2;
        for y in 0..h {
            for x in (0..w).step_by(16) {
                let idx_v = load_u8x8(mem::chunk::<u8, 8>(idx, y * idx_row + x / 2));
                let lo_nib = _mm_and_si128(idx_v, mask7);
                let hi_nib = _mm_and_si128(_mm_srli_epi16::<4>(idx_v), mask7);
                let unpacked = _mm_unpacklo_epi8(lo_nib, hi_nib);
                let b_lo = _mm_shuffle_epi8(pal_lo, unpacked);
                let b_hi = _mm_shuffle_epi8(pal_hi, unpacked);
                let px0 = _mm_unpacklo_epi8(b_lo, b_hi);
                let px1 = _mm_unpackhi_epi8(b_lo, b_hi);
                mem::store_u8x16(mem::chunk_mut(dst, y * dst_stride + x * 2), px0);
                mem::store_u8x16(mem::chunk_mut(dst, y * dst_stride + (x + 8) * 2), px1);
            }
        }
    }
}
