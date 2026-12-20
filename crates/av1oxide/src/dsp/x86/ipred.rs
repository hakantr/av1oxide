//! 8 bpc intra tahmin (`intra_pred[14]`, `cfl_ac[3]`, `cfl_pred[4]`, `pal_pred`;
//! 22 kayıt) x86_64 AVX2 çekirdekleri — P45 Adım 2 (Paket A).
//!
//! ## Kaynak eşlemesi (`dav1d` @ `99f3354`, salt-okunur)
//!
//! | Kayıtlar | Yuva | Kaynak |
//! |---|---|---|
//! | `D01618`, `D01623`, `D01628`, `D01634`, `D01639`, `D01644` | `intra_pred[DC/VERT/HOR/LEFT_DC/TOP_DC/DC_128]` | `src/x86/ipred_avx2.asm:341-724`, `src/x86/ipred.h:103-108` |
//! | `D01650`, `D01656`, `D01662` | `intra_pred[Z1/Z2/Z3]` | `src/x86/ipred_avx2.asm:725-1840`, `src/x86/ipred.h:109-111` |
//! | `D01668`, `D01673`, `D01678` | `intra_pred[SMOOTH/SMOOTH_V/SMOOTH_H]` | `src/x86/ipred_avx2.asm:2218-2810`, `src/x86/ipred.h:112-114` |
//! | `D01684` | `intra_pred[PAETH]` | `src/x86/ipred_avx2.asm:1841-2217`, `src/x86/ipred.h:115` |
//! | `D01690` | `intra_pred[FILTER]` | `src/x86/ipred_avx2.asm:3684-4110`, `src/x86/ipred.h:116` |
//! | `D01590`, `D01594`, `D01598` | `cfl_ac[420/422/444]` | `src/x86/ipred_avx2.asm:3138-3608`, `src/x86/ipred.h:118-120` |
//! | `D01602`, `D01606`, `D01610`, `D01614` | `cfl_pred[DC/LEFT_DC/TOP_DC/DC_128]` | `src/x86/ipred_avx2.asm:2811-3137`, `src/x86/ipred.h:122-125` |
//! | `D01696` | `pal_pred` | `src/x86/ipred_avx2.asm:3609-3683`, `src/x86/ipred.h:127` |
//!
//! ## Yalıtım ve güvenlik (P34 / GUV-02 / GUV-04)
//!
//! - Bu modülde tüm SIMD işlevleri yalnız `#[target_feature(enable = "avx2")]`
//!   taşır; EVEX yönergesi üretilmez (`0` EVEX).
//! - Kopyasız O(1) sözleşme: girişte [`angular_sozlesmesi::<8>`],
//!   [`cfl_ac_sozlesmesi::<8>`], [`cfl_pred_sozlesmesi::<8>`],
//!   [`pal_pred_sozlesmesi::<8>`] denetlenir; sözleşme dışı girdide ilgili
//!   `*_skaler_devret::<8>` ile skaler gövdeye devredilir.
//! - `OverReadProbe` güvenliği: `edge.bytes` üzerinde yalnız izinli
//!   `[topleft - back .. topleft + 1 + front]` aralığı okunur; `cfl_ac` içinde
//!   yalnız görünür luma bölgesi okunur; `dst` üzerinde her satırda yalnız
//!   `dst[y * dst_stride .. y * dst_stride + w]` baytlarına yazılır.

#![allow(unsafe_code)]
#![allow(clippy::needless_range_loop, clippy::too_many_arguments)]

use core::arch::x86_64::{
    __m128i, __m256i, _mm_abs_epi16, _mm_add_epi8, _mm_add_epi16, _mm_add_epi32, _mm_alignr_epi8,
    _mm_and_si128, _mm_andnot_si128, _mm_cmpgt_epi8, _mm_cmpgt_epi16, _mm_cvtsi32_si128,
    _mm_cvtsi64_si128, _mm_cvtsi128_si32, _mm_maddubs_epi16, _mm_mulhrs_epi16, _mm_or_si128,
    _mm_packus_epi16, _mm_sad_epu8, _mm_set1_epi8, _mm_set1_epi16, _mm_set1_epi32, _mm_set1_epi64x,
    _mm_setr_epi8, _mm_setzero_si128, _mm_shuffle_epi8, _mm_shuffle_epi32, _mm_sign_epi16,
    _mm_slli_epi16, _mm_slli_si128, _mm_srai_epi16, _mm_srli_epi16, _mm_srli_si128, _mm_sub_epi16,
    _mm_unpackhi_epi16, _mm_unpackhi_epi32, _mm_unpackhi_epi64, _mm_unpacklo_epi8,
    _mm_unpacklo_epi16, _mm_unpacklo_epi32, _mm_unpacklo_epi64, _mm256_abs_epi16, _mm256_add_epi16,
    _mm256_add_epi32, _mm256_and_si256, _mm256_andnot_si256, _mm256_avg_epu16, _mm256_blendv_epi8,
    _mm256_broadcastsi128_si256, _mm256_castsi256_si128, _mm256_cmpgt_epi8, _mm256_cmpgt_epi16,
    _mm256_cvtepu8_epi16, _mm256_extracti128_si256, _mm256_madd_epi16, _mm256_maddubs_epi16,
    _mm256_min_epi16, _mm256_mulhrs_epi16, _mm256_mullo_epi16, _mm256_or_si256,
    _mm256_packus_epi16, _mm256_permute4x64_epi64, _mm256_sad_epu8, _mm256_set1_epi8,
    _mm256_set1_epi16, _mm256_set1_epi32, _mm256_set1_epi64x, _mm256_setr_epi8, _mm256_setr_epi16,
    _mm256_setzero_si256, _mm256_shuffle_epi8, _mm256_sign_epi16, _mm256_sll_epi16,
    _mm256_slli_epi16, _mm256_srai_epi16, _mm256_srli_epi16, _mm256_sub_epi8, _mm256_sub_epi16,
    _mm256_unpackhi_epi8, _mm256_unpacklo_epi8, _mm256_xor_si256,
};

use crate::cpu::Avx2Token;
use crate::dsp::ipred::{
    AngularPredFn, CflAcFn, CflPredFn, CflPredMode, Edge, IntraPredMode, PalPredFn,
    angular_skaler_devret, angular_sozlesmesi, cfl_ac_skaler_devret, cfl_ac_sozlesmesi,
    cfl_pred_skaler_devret, cfl_pred_sozlesmesi, pal_pred_skaler_devret, pal_pred_sozlesmesi,
};
// Kenar süzgeci / yukarı örnekleme: desteklenmeyen boylarda SSSE3 ve AVX512 yollarıyla ortak,
// kesmesiz orta bölgesi vektörlenen biçime düşülür.
use super::ipred_ssse3::{
    filter_edge8, filter_edge8_yz, pencere32, upsample_edge8, upsample_edge8_yz,
};
use crate::dsp::ipred_tables::{DR_INTRA_DERIVATIVE, FILTER_INTRA_TAPS, SM_WEIGHTS};
use crate::dsp::x86::mem;
use crate::frame::BitDepth;

const TMP_LEN: usize = 257;
const TMP_BASE: isize = 128;

// ---------------------------------------------------------------------------
// Kurucular (`Avx2Token` kapılı, çalışma zamanında `Token::new` çağrılmaz)
// ---------------------------------------------------------------------------

/// 8 bpc `intra_pred[mode]` AVX2 yuva işaretçisi (`D01618`..`D01690`).
#[must_use]
pub const fn intra_pred_fn(_token: Avx2Token, mode: IntraPredMode) -> AngularPredFn {
    match mode {
        IntraPredMode::Dc => ipred_dc_avx2,
        IntraPredMode::Vert => ipred_vert_avx2,
        IntraPredMode::Hor => ipred_hor_avx2,
        IntraPredMode::LeftDc => ipred_left_dc_avx2,
        IntraPredMode::TopDc => ipred_top_dc_avx2,
        IntraPredMode::Dc128 => ipred_dc_128_avx2,
        IntraPredMode::Z1 => ipred_z1_avx2,
        IntraPredMode::Z2 => ipred_z2_avx2,
        IntraPredMode::Z3 => ipred_z3_avx2,
        IntraPredMode::Smooth => ipred_smooth_avx2,
        IntraPredMode::SmoothV => ipred_smooth_v_avx2,
        IntraPredMode::SmoothH => ipred_smooth_h_avx2,
        IntraPredMode::Paeth => ipred_paeth_avx2,
        IntraPredMode::Filter => ipred_filter_avx2,
    }
}

/// 8 bpc `cfl_ac[layout]` AVX2 yuva işaretçisi (`D01590`, `D01594`, `D01598`).
#[must_use]
pub const fn cfl_ac_fn(_token: Avx2Token, layout: usize) -> Option<CflAcFn> {
    match layout {
        0 => Some(cfl_ac_420_avx2),
        1 => Some(cfl_ac_422_avx2),
        2 => Some(cfl_ac_444_avx2),
        _ => None,
    }
}

/// 8 bpc `cfl_pred[mode]` AVX2 yuva işaretçisi (`D01602`, `D01606`, `D01610`, `D01614`).
#[must_use]
pub const fn cfl_pred_fn(_token: Avx2Token, mode: CflPredMode) -> CflPredFn {
    match mode {
        CflPredMode::Dc => cfl_pred_dc_avx2,
        CflPredMode::LeftDc => cfl_pred_left_dc_avx2,
        CflPredMode::TopDc => cfl_pred_top_dc_avx2,
        CflPredMode::Dc128 => cfl_pred_dc_128_avx2,
    }
}

/// 8 bpc `pal_pred` AVX2 yuva işaretçisi (`D01696`).
#[must_use]
pub const fn pal_pred_fn(_token: Avx2Token) -> PalPredFn {
    pal_pred_avx2
}

// ---------------------------------------------------------------------------
// Ortak yardımcılar (`#[target_feature(enable = "avx2")]`)
// ---------------------------------------------------------------------------

#[target_feature(enable = "avx2")]
#[inline]
fn sum_bytes_avx2(src: &[u8], n: usize) -> u32 {
    let zero128 = _mm_setzero_si128();
    let zero256 = _mm256_setzero_si256();
    match n {
        4 => {
            let v = u32::from_le_bytes(*mem::chunk::<u8, 4>(src, 0));
            _mm_cvtsi128_si32(_mm_sad_epu8(_mm_cvtsi32_si128(v as i32), zero128)) as u32
        }
        8 => {
            let v = u64::from_le_bytes(*mem::chunk::<u8, 8>(src, 0));
            _mm_cvtsi128_si32(_mm_sad_epu8(_mm_cvtsi64_si128(v as i64), zero128)) as u32
        }
        16 => {
            let s = _mm_sad_epu8(mem::load_u8x16(mem::chunk::<u8, 16>(src, 0)), zero128);
            let s = _mm_add_epi32(s, _mm_unpackhi_epi64(s, zero128));
            _mm_cvtsi128_si32(s) as u32
        }
        32 => {
            let s = _mm256_sad_epu8(mem::load_u8x32(mem::chunk::<u8, 32>(src, 0)), zero256);
            let lo = _mm256_castsi256_si128(s);
            let hi = _mm256_extracti128_si256::<1>(s);
            let sum = _mm_add_epi32(lo, hi);
            let sum = _mm_add_epi32(sum, _mm_unpackhi_epi64(sum, zero128));
            _mm_cvtsi128_si32(sum) as u32
        }
        64 => {
            let s0 = _mm256_sad_epu8(mem::load_u8x32(mem::chunk::<u8, 32>(src, 0)), zero256);
            let s1 = _mm256_sad_epu8(mem::load_u8x32(mem::chunk::<u8, 32>(src, 32)), zero256);
            let s = _mm256_add_epi32(s0, s1);
            let lo = _mm256_castsi256_si128(s);
            let hi = _mm256_extracti128_si256::<1>(s);
            let sum = _mm_add_epi32(lo, hi);
            let sum = _mm_add_epi32(sum, _mm_unpackhi_epi64(sum, zero128));
            _mm_cvtsi128_si32(sum) as u32
        }
        _ => unreachable!(),
    }
}

#[target_feature(enable = "avx2")]
#[inline]
fn dc_gen_top_avx2(edge: Edge<'_>, width: usize) -> u32 {
    let top = &edge.bytes[edge.topleft + 1..edge.topleft + 1 + width];
    (sum_bytes_avx2(top, width) + (width as u32 >> 1)) >> width.trailing_zeros()
}

#[target_feature(enable = "avx2")]
#[inline]
fn dc_gen_left_avx2(edge: Edge<'_>, height: usize) -> u32 {
    let left = &edge.bytes[edge.topleft - height..edge.topleft];
    (sum_bytes_avx2(left, height) + (height as u32 >> 1)) >> height.trailing_zeros()
}

#[target_feature(enable = "avx2")]
#[inline]
fn dc_gen_avx2(edge: Edge<'_>, width: usize, height: usize) -> u32 {
    let top = &edge.bytes[edge.topleft + 1..edge.topleft + 1 + width];
    let left = &edge.bytes[edge.topleft - height..edge.topleft];
    let mut dc =
        sum_bytes_avx2(top, width) + sum_bytes_avx2(left, height) + ((width + height) as u32 >> 1);
    dc >>= (width + height).trailing_zeros();
    if width != height {
        let mul = if width > height * 2 || height > width * 2 {
            0x3334u64
        } else {
            0x5556u64
        };
        dc = ((u64::from(dc) * mul) >> 16) as u32;
    }
    dc
}

#[target_feature(enable = "avx2")]
#[inline]
fn splat_dc_avx2(dst: &mut [u8], stride: usize, width: usize, height: usize, dc: i8) {
    let dst = &mut dst[..(height - 1) * stride + width];
    let mut off = 0usize;
    match width {
        4 => {
            let pat = (u32::from(dc as u8) * 0x0101_0101).to_ne_bytes();
            for _ in 0..height {
                dst[off..off + 4].copy_from_slice(&pat);
                off += stride;
            }
        }
        8 => {
            let pat = (u64::from(dc as u8) * 0x0101_0101_0101_0101).to_ne_bytes();
            for _ in 0..height {
                dst[off..off + 8].copy_from_slice(&pat);
                off += stride;
            }
        }
        16 => {
            let v = _mm_set1_epi8(dc);
            for _ in 0..height {
                mem::store_u8x16(mem::chunk_mut::<u8, 16>(dst, off), v);
                off += stride;
            }
        }
        32 => {
            let v = _mm256_set1_epi8(dc);
            for _ in 0..height {
                mem::store_u8x32(mem::chunk_mut::<u8, 32>(dst, off), v);
                off += stride;
            }
        }
        64 => {
            let v = _mm256_set1_epi8(dc);
            for _ in 0..height {
                mem::store_u8x32(mem::chunk_mut::<u8, 32>(dst, off), v);
                mem::store_u8x32(mem::chunk_mut::<u8, 32>(dst, off + 32), v);
                off += stride;
            }
        }
        _ => unreachable!(),
    }
}

// ---------------------------------------------------------------------------
// 1. DC / VERT / HOR / LEFT_DC / TOP_DC / DC_128 (`D01618`..`D01644`)
// ---------------------------------------------------------------------------

#[target_feature(enable = "avx2")]
#[inline]
fn ipred_dc_avx2_giris(
    dst: &mut [u8],
    dst_stride: usize,
    edge: Edge<'_>,
    width: usize,
    height: usize,
) {
    let dc = dc_gen_avx2(edge, width, height) as i8;
    splat_dc_avx2(dst, dst_stride, width, height, dc);
}

#[target_feature(enable = "avx2")]
#[inline]
fn ipred_top_dc_avx2_giris(
    dst: &mut [u8],
    dst_stride: usize,
    edge: Edge<'_>,
    width: usize,
    height: usize,
) {
    let dc = dc_gen_top_avx2(edge, width) as i8;
    splat_dc_avx2(dst, dst_stride, width, height, dc);
}

#[target_feature(enable = "avx2")]
#[inline]
fn ipred_left_dc_avx2_giris(
    dst: &mut [u8],
    dst_stride: usize,
    edge: Edge<'_>,
    width: usize,
    height: usize,
) {
    let dc = dc_gen_left_avx2(edge, height) as i8;
    splat_dc_avx2(dst, dst_stride, width, height, dc);
}

#[target_feature(enable = "avx2")]
#[inline]
fn ipred_dc_128_avx2_giris(dst: &mut [u8], dst_stride: usize, width: usize, height: usize) {
    splat_dc_avx2(dst, dst_stride, width, height, -128i8);
}

#[target_feature(enable = "avx2")]
#[inline]
fn ipred_vert_avx2_giris(
    dst: &mut [u8],
    dst_stride: usize,
    edge: Edge<'_>,
    width: usize,
    height: usize,
) {
    let top = &edge.bytes[edge.topleft + 1..edge.topleft + 1 + width];
    let dst = &mut dst[..(height - 1) * dst_stride + width];
    let mut off = 0usize;
    match width {
        4 => {
            let pat = *mem::chunk::<u8, 4>(top, 0);
            for _ in 0..height {
                dst[off..off + 4].copy_from_slice(&pat);
                off += dst_stride;
            }
        }
        8 => {
            let pat = *mem::chunk::<u8, 8>(top, 0);
            for _ in 0..height {
                dst[off..off + 8].copy_from_slice(&pat);
                off += dst_stride;
            }
        }
        16 => {
            let v = mem::load_u8x16(mem::chunk::<u8, 16>(top, 0));
            for _ in 0..height {
                mem::store_u8x16(mem::chunk_mut::<u8, 16>(dst, off), v);
                off += dst_stride;
            }
        }
        32 => {
            let v = mem::load_u8x32(mem::chunk::<u8, 32>(top, 0));
            for _ in 0..height {
                mem::store_u8x32(mem::chunk_mut::<u8, 32>(dst, off), v);
                off += dst_stride;
            }
        }
        64 => {
            let v0 = mem::load_u8x32(mem::chunk::<u8, 32>(top, 0));
            let v1 = mem::load_u8x32(mem::chunk::<u8, 32>(top, 32));
            for _ in 0..height {
                mem::store_u8x32(mem::chunk_mut::<u8, 32>(dst, off), v0);
                mem::store_u8x32(mem::chunk_mut::<u8, 32>(dst, off + 32), v1);
                off += dst_stride;
            }
        }
        _ => unreachable!(),
    }
}

#[target_feature(enable = "avx2")]
#[inline]
fn ipred_hor_avx2_giris(
    dst: &mut [u8],
    dst_stride: usize,
    edge: Edge<'_>,
    width: usize,
    height: usize,
) {
    let left = &edge.bytes[edge.topleft - height..edge.topleft];
    let dst = &mut dst[..(height - 1) * dst_stride + width];
    let mut off = 0usize;
    match width {
        4 => {
            for &b in left.iter().rev() {
                let pat = (u32::from(b) * 0x0101_0101).to_ne_bytes();
                dst[off..off + 4].copy_from_slice(&pat);
                off += dst_stride;
            }
        }
        8 => {
            for &b in left.iter().rev() {
                let pat = (u64::from(b) * 0x0101_0101_0101_0101).to_ne_bytes();
                dst[off..off + 8].copy_from_slice(&pat);
                off += dst_stride;
            }
        }
        16 => {
            for &b in left.iter().rev() {
                mem::store_u8x16(mem::chunk_mut::<u8, 16>(dst, off), _mm_set1_epi8(b as i8));
                off += dst_stride;
            }
        }
        32 => {
            for &b in left.iter().rev() {
                mem::store_u8x32(
                    mem::chunk_mut::<u8, 32>(dst, off),
                    _mm256_set1_epi8(b as i8),
                );
                off += dst_stride;
            }
        }
        64 => {
            for &b in left.iter().rev() {
                let v = _mm256_set1_epi8(b as i8);
                mem::store_u8x32(mem::chunk_mut::<u8, 32>(dst, off), v);
                mem::store_u8x32(mem::chunk_mut::<u8, 32>(dst, off + 32), v);
                off += dst_stride;
            }
        }
        _ => unreachable!(),
    }
}

// ---------------------------------------------------------------------------
// 2. PAETH (`D01684`) — 128/256-bit AVX2
// ---------------------------------------------------------------------------

#[target_feature(enable = "avx2")]
#[inline]
fn paeth_row8_avx2(
    t16: __m128i,
    ldiff16: __m128i,
    l16: __m128i,
    tl16: __m128i,
    tdiff16: __m128i,
) -> __m128i {
    let t_minus_tl = _mm_sub_epi16(t16, tl16);
    let l_minus_tl = _mm_sub_epi16(l16, tl16);
    let tldiff16 = _mm_abs_epi16(_mm_add_epi16(l_minus_tl, t_minus_tl));
    let gt_lt = _mm_cmpgt_epi16(ldiff16, tdiff16);
    let gt_ltl = _mm_cmpgt_epi16(ldiff16, tldiff16);
    let not_l_mask = _mm_or_si128(gt_lt, gt_ltl);
    let not_t_mask = _mm_cmpgt_epi16(tdiff16, tldiff16);
    let t_or_tl = _mm_or_si128(
        _mm_and_si128(not_t_mask, tl16),
        _mm_andnot_si128(not_t_mask, t16),
    );
    _mm_or_si128(
        _mm_and_si128(not_l_mask, t_or_tl),
        _mm_andnot_si128(not_l_mask, l16),
    )
}

#[target_feature(enable = "avx2")]
#[inline]
fn paeth_row16_avx2(
    t16: __m256i,
    ldiff16: __m256i,
    l16: __m256i,
    tl16: __m256i,
    tdiff16: __m256i,
) -> __m256i {
    let t_minus_tl = _mm256_sub_epi16(t16, tl16);
    let l_minus_tl = _mm256_sub_epi16(l16, tl16);
    let tldiff16 = _mm256_abs_epi16(_mm256_add_epi16(l_minus_tl, t_minus_tl));
    let gt_lt = _mm256_cmpgt_epi16(ldiff16, tdiff16);
    let gt_ltl = _mm256_cmpgt_epi16(ldiff16, tldiff16);
    let not_l_mask = _mm256_or_si256(gt_lt, gt_ltl);
    let not_t_mask = _mm256_cmpgt_epi16(tdiff16, tldiff16);
    let t_or_tl = _mm256_or_si256(
        _mm256_and_si256(not_t_mask, tl16),
        _mm256_andnot_si256(not_t_mask, t16),
    );
    _mm256_or_si256(
        _mm256_and_si256(not_l_mask, t_or_tl),
        _mm256_andnot_si256(not_l_mask, l16),
    )
}

#[target_feature(enable = "avx2")]
fn ipred_paeth_avx2_giris(
    dst: &mut [u8],
    dst_stride: usize,
    edge: Edge<'_>,
    width: usize,
    height: usize,
) {
    let tl = i16::from(edge.bytes[edge.topleft]);
    let top_slice = &edge.bytes[edge.topleft + 1..edge.topleft + 1 + width];
    let left_slice = &edge.bytes[edge.topleft - height..edge.topleft];

    if width <= 8 {
        let zero = _mm_setzero_si128();
        let tl16 = _mm_set1_epi16(tl);
        // Üst satır doğrudan 4/8 baytlık tek yüklemeyle (sıfırlanmış yığın tamponuna değişken
        // boylu kopya + 8 baytlık yükleme, yazma→yükleme iletimini her blokta bozuyordu).
        let raw8 = if width == 4 {
            u64::from(u32::from_le_bytes(*mem::chunk::<u8, 4>(top_slice, 0)))
        } else {
            u64::from_le_bytes(*mem::chunk::<u8, 8>(top_slice, 0))
        };
        let t16 = _mm_unpacklo_epi8(_mm_cvtsi64_si128(raw8 as i64), zero);
        let ldiff16 = _mm_abs_epi16(_mm_sub_epi16(t16, tl16));
        for y in 0..height {
            let l = i16::from(left_slice[height - 1 - y]);
            let l16 = _mm_set1_epi16(l);
            let tdiff16 = _mm_set1_epi16((l - tl).abs());
            let p0 = paeth_row8_avx2(t16, ldiff16, l16, tl16, tdiff16);
            let packed = _mm_packus_epi16(p0, p0);
            let row = y * dst_stride;
            if width == 4 {
                mem::store_u8x4(mem::chunk_mut::<u8, 4>(dst, row), packed);
            } else {
                mem::store_u8x8(mem::chunk_mut::<u8, 8>(dst, row), packed);
            }
        }
        return;
    }

    // width ∈ {16, 32, 64}: 256-bit (16 × i16) şeritlerle işle
    let tl256 = _mm256_set1_epi16(tl);
    let mut top256 = [_mm256_setzero_si256(); 4];
    let mut ldiff256 = [_mm256_setzero_si256(); 4];
    let chunks16 = width / 16;
    for c in 0..chunks16 {
        let t16 = _mm256_cvtepu8_epi16(mem::load_u8x16(mem::chunk::<u8, 16>(top_slice, c * 16)));
        top256[c] = t16;
        ldiff256[c] = _mm256_abs_epi16(_mm256_sub_epi16(t16, tl256));
    }

    for y in 0..height {
        let l = i16::from(left_slice[height - 1 - y]);
        let l256 = _mm256_set1_epi16(l);
        let tdiff256 = _mm256_set1_epi16((l - tl).abs());
        let row = y * dst_stride;
        match width {
            16 => {
                let p0 = paeth_row16_avx2(top256[0], ldiff256[0], l256, tl256, tdiff256);
                let packed = _mm256_permute4x64_epi64::<0xD8>(_mm256_packus_epi16(p0, p0));
                mem::store_u8x16(
                    mem::chunk_mut::<u8, 16>(dst, row),
                    _mm256_castsi256_si128(packed),
                );
            }
            32 => {
                let p0 = paeth_row16_avx2(top256[0], ldiff256[0], l256, tl256, tdiff256);
                let p1 = paeth_row16_avx2(top256[1], ldiff256[1], l256, tl256, tdiff256);
                let packed = _mm256_permute4x64_epi64::<0xD8>(_mm256_packus_epi16(p0, p1));
                mem::store_u8x32(mem::chunk_mut::<u8, 32>(dst, row), packed);
            }
            64 => {
                for g in 0..2 {
                    let p0 =
                        paeth_row16_avx2(top256[2 * g], ldiff256[2 * g], l256, tl256, tdiff256);
                    let p1 = paeth_row16_avx2(
                        top256[2 * g + 1],
                        ldiff256[2 * g + 1],
                        l256,
                        tl256,
                        tdiff256,
                    );
                    let packed = _mm256_permute4x64_epi64::<0xD8>(_mm256_packus_epi16(p0, p1));
                    mem::store_u8x32(mem::chunk_mut::<u8, 32>(dst, row + g * 32), packed);
                }
            }
            _ => unreachable!(),
        }
    }
}

// ---------------------------------------------------------------------------
// 3. SMOOTH / SMOOTH_V / SMOOTH_H (`D01668`, `D01673`, `D01678`) — 128/256-bit AVX2
// ---------------------------------------------------------------------------

// S1 ailesi. Tek yönlü (V/H) çıktı `b + mulhrs(a − b, w << 7)`; bu, `(w·a + (256 − w)·b + 128) >> 8`
// ile bit düzeyinde aynıdır (`256·b` tam bölünür, `pmulhrsw` `(x·128 + 2^14) >> 15` = `(x + 128) >> 8`).
// İki yönlü çıktıda her terim bayt alanında: `pmaddubsw((a, b), (w − 128, 128 − w)) + 128·(a + b)`
// (`|(w − 128)(a − b)| ≤ 127·255`, doyma yok; toplam `u16` kipinde tam), dikey terime `+255`,
// birleşim `pavgw` ve `>> 8` (= `(v + h + 256) >> 9`). `w = 4`'te bir yazmaç dört, `w = 8`'de iki
// satır taşır; satır ağırlıkları genişletilmiş tablolardan tek yüklemeyle gelir.

const fn sm_w7<const R: usize, const N: usize>() -> [i16; N] {
    let mut t = [0i16; N];
    let mut i = 0;
    while i < 128 {
        let mut k = 0;
        while k < R {
            t[i * R + k] = (SM_WEIGHTS[i] as i16) << 7;
            k += 1;
        }
        i += 1;
    }
    t
}

const fn sm_cift<const R: usize, const N: usize>() -> [i16; N] {
    let mut t = [0i16; N];
    let mut i = 0;
    while i < 128 {
        let w = SM_WEIGHTS[i] as i16;
        let c = ((w - 128) as u8 as u16) | (((128 - w) as u8 as u16) << 8);
        let mut k = 0;
        while k < R {
            t[i * R + k] = c as i16;
            k += 1;
        }
        i += 1;
    }
    t
}

/// `w << 7` (`pmulhrsw` çarpanı); `_4` / `_8` her girdiyi 4 / 8 kez yineler.
static SM_W7_1: [i16; 128] = sm_w7::<1, 128>();
static SM_W7_4: [i16; 512] = sm_w7::<4, 512>();
static SM_W7_8: [i16; 1024] = sm_w7::<8, 1024>();
/// `pmaddubsw` ağırlık çifti `(w − 128, 128 − w)` (`i8` × 2); yinelemeler yukarıdaki gibi.
static SM_CIFT_1: [i16; 128] = sm_cift::<1, 128>();
static SM_CIFT_4: [i16; 512] = sm_cift::<4, 512>();
static SM_CIFT_8: [i16; 1024] = sm_cift::<8, 1024>();
/// `w = 4` sütun ağırlıkları (`SM_WEIGHTS[4..8]`) dört satır için yinelenmiş.
static SM_W7_H4: [i16; 16] = sutun4(&sm_w7::<1, 128>());
static SM_CIFT_H4: [i16; 16] = sutun4(&sm_cift::<1, 128>());

const fn sutun4(t: &[i16; 128]) -> [i16; 16] {
    let mut o = [0i16; 16];
    let mut i = 0;
    while i < 16 {
        o[i] = t[4 + i % 4];
        i += 1;
    }
    o
}

/// Dört satırın sol pikselleri (`y..y + 4`): `left[h − 4 − y..h − y]` dörtlüsü (ters sıra:
/// bayt 3 = satır `y`), 32 bitlik öbek olarak.
#[inline(always)]
fn sol4(left: &[u8], height: usize, y: usize) -> i32 {
    let o = height - 4 - y;
    i32::from_le_bytes([left[o], left[o + 1], left[o + 2], left[o + 3]])
}

/// Kelime yayma maskesi: şerit 0 `(a × n, b × n)`, şerit 1 `(c × n, d × n)` kelimeleri
/// (`n = 4`: dört satır × dört sütun; `n = 8`: şerit başına bir satır).
const fn kelime_maske(s0: [u8; 2], s1: [u8; 2], n: usize) -> [u8; 32] {
    let mut m = [0u8; 32];
    let mut i = 0;
    while i < 8 {
        let k0 = if n == 8 { s0[0] } else { s0[i / 4] };
        let k1 = if n == 8 { s1[0] } else { s1[i / 4] };
        m[2 * i] = 2 * k0;
        m[2 * i + 1] = 2 * k0 + 1;
        m[16 + 2 * i] = 2 * k1;
        m[16 + 2 * i + 1] = 2 * k1 + 1;
        i += 1;
    }
    m
}

/// `w = 4`: dört satır `[y, y+1 | y+2, y+3]` (sol dörtlüde kelime 3 = satır `y`).
const SM_M4: [u8; 32] = kelime_maske([3, 2], [1, 0], 4);
/// `w = 8` / `16`: şerit 0 satır `y` / `y + 2`, şerit 1 satır `y + 1` / `y + 3`.
const SM_M8A: [u8; 32] = kelime_maske([3, 3], [2, 2], 8);
const SM_M8B: [u8; 32] = kelime_maske([1, 1], [0, 0], 8);
/// Satır `y + k` kelimesi iki şeritte de (`w ≥ 32`).
const SM_MK: [[u8; 32]; 4] = [
    kelime_maske([3, 3], [3, 3], 8),
    kelime_maske([2, 2], [2, 2], 8),
    kelime_maske([1, 1], [1, 1], 8),
    kelime_maske([0, 0], [0, 0], 8),
];

/// `packuswb(v, v)` ya da `packuswb(v0, v1)` ile oluşan 4×4 düzeni (şerit 0: satır `y`, `y+1`;
/// şerit 1: `y+2`, `y+3`) yazar.
#[target_feature(enable = "avx2")]
#[inline]
fn yaz4x4(dst: &mut [u8], stride: usize, y: usize, p: __m256i) {
    let lo = _mm256_castsi256_si128(p);
    let hi = _mm256_extracti128_si256::<1>(p);
    mem::store_u8x4(mem::chunk_mut::<u8, 4>(dst, y * stride), lo);
    mem::store_u8x4(
        mem::chunk_mut::<u8, 4>(dst, (y + 1) * stride),
        _mm_shuffle_epi32::<0x55>(lo),
    );
    mem::store_u8x4(mem::chunk_mut::<u8, 4>(dst, (y + 2) * stride), hi);
    mem::store_u8x4(
        mem::chunk_mut::<u8, 4>(dst, (y + 3) * stride),
        _mm_shuffle_epi32::<0x55>(hi),
    );
}

/// `packuswb(v01, v23)` düzeni (şerit 0: satır `y` | `y+2`; şerit 1: `y+1` | `y+3`) 8 baytlık
/// dört satıra.
#[target_feature(enable = "avx2")]
#[inline]
fn yaz8x4(dst: &mut [u8], stride: usize, y: usize, p: __m256i) {
    let lo = _mm256_castsi256_si128(p);
    let hi = _mm256_extracti128_si256::<1>(p);
    mem::store_u8x8(mem::chunk_mut::<u8, 8>(dst, y * stride), lo);
    mem::store_u8x8(mem::chunk_mut::<u8, 8>(dst, (y + 1) * stride), hi);
    mem::store_u8x8(
        mem::chunk_mut::<u8, 8>(dst, (y + 2) * stride),
        _mm_unpackhi_epi64(lo, lo),
    );
    mem::store_u8x8(
        mem::chunk_mut::<u8, 8>(dst, (y + 3) * stride),
        _mm_unpackhi_epi64(hi, hi),
    );
}

/// `packuswb(r0, r1)` + `vpermq 0xD8`: şerit 0 satır `y`, şerit 1 satır `y + 1` (16 bayt).
#[target_feature(enable = "avx2")]
#[inline]
fn yaz16x2(dst: &mut [u8], stride: usize, y: usize, r0: __m256i, r1: __m256i) {
    let p = _mm256_permute4x64_epi64::<0xD8>(_mm256_packus_epi16(r0, r1));
    mem::store_u8x16(
        mem::chunk_mut::<u8, 16>(dst, y * stride),
        _mm256_castsi256_si128(p),
    );
    mem::store_u8x16(
        mem::chunk_mut::<u8, 16>(dst, (y + 1) * stride),
        _mm256_extracti128_si256::<1>(p),
    );
}

#[target_feature(enable = "avx2")]
#[inline]
fn yukle_i16x16(t: &[i16], o: usize) -> __m256i {
    mem::load_i16x16(mem::chunk::<i16, 16>(t, o))
}

#[target_feature(enable = "avx2")]
fn ipred_smooth_v_avx2_giris(
    dst: &mut [u8],
    dst_stride: usize,
    edge: Edge<'_>,
    width: usize,
    height: usize,
) {
    let b = i16::from(edge.bytes[edge.topleft - height]);
    let top = &edge.bytes[edge.topleft + 1..edge.topleft + 1 + width];
    let bv = _mm256_set1_epi16(b);
    let h = height;
    match width {
        4 => {
            let t = i32::from_le_bytes([top[0], top[1], top[2], top[3]]);
            let d = _mm256_sub_epi16(_mm256_cvtepu8_epi16(_mm_set1_epi32(t)), bv);
            let mut y = 0;
            while y < h {
                let v = _mm256_add_epi16(
                    _mm256_mulhrs_epi16(d, yukle_i16x16(&SM_W7_4, (h + y) * 4)),
                    bv,
                );
                yaz4x4(dst, dst_stride, y, _mm256_packus_epi16(v, v));
                y += 4;
            }
        }
        8 => {
            let t = i64::from_le_bytes([
                top[0], top[1], top[2], top[3], top[4], top[5], top[6], top[7],
            ]);
            let d = _mm256_sub_epi16(_mm256_cvtepu8_epi16(_mm_set1_epi64x(t)), bv);
            let mut y = 0;
            while y < h {
                let v0 = _mm256_add_epi16(
                    _mm256_mulhrs_epi16(d, yukle_i16x16(&SM_W7_8, (h + y) * 8)),
                    bv,
                );
                let v1 = _mm256_add_epi16(
                    _mm256_mulhrs_epi16(d, yukle_i16x16(&SM_W7_8, (h + y + 2) * 8)),
                    bv,
                );
                yaz8x4(dst, dst_stride, y, _mm256_packus_epi16(v0, v1));
                y += 4;
            }
        }
        16 => {
            let d = _mm256_sub_epi16(
                _mm256_cvtepu8_epi16(mem::load_u8x16(mem::chunk::<u8, 16>(top, 0))),
                bv,
            );
            let mut y = 0;
            while y < h {
                let r0 = _mm256_add_epi16(
                    _mm256_mulhrs_epi16(d, _mm256_set1_epi16(SM_W7_1[h + y])),
                    bv,
                );
                let r1 = _mm256_add_epi16(
                    _mm256_mulhrs_epi16(d, _mm256_set1_epi16(SM_W7_1[h + y + 1])),
                    bv,
                );
                yaz16x2(dst, dst_stride, y, r0, r1);
                y += 2;
            }
        }
        _ => {
            // 32 / 64: 32 sütunluk öbekler; `unpack` şerit düzeni `packuswb` ile doğal sıraya döner.
            let z = _mm256_setzero_si256();
            let mut dl = [z; 2];
            let mut dh = [z; 2];
            let n = width / 32;
            for c in 0..n {
                let t = mem::load_u8x32(mem::chunk::<u8, 32>(top, c * 32));
                dl[c] = _mm256_sub_epi16(_mm256_unpacklo_epi8(t, z), bv);
                dh[c] = _mm256_sub_epi16(_mm256_unpackhi_epi8(t, z), bv);
            }
            for y in 0..h {
                let w = _mm256_set1_epi16(SM_W7_1[h + y]);
                for c in 0..n {
                    let lo = _mm256_add_epi16(_mm256_mulhrs_epi16(dl[c], w), bv);
                    let hi = _mm256_add_epi16(_mm256_mulhrs_epi16(dh[c], w), bv);
                    mem::store_u8x32(
                        mem::chunk_mut::<u8, 32>(dst, y * dst_stride + c * 32),
                        _mm256_packus_epi16(lo, hi),
                    );
                }
            }
        }
    }
}

#[target_feature(enable = "avx2")]
fn ipred_smooth_h_avx2_giris(
    dst: &mut [u8],
    dst_stride: usize,
    edge: Edge<'_>,
    width: usize,
    height: usize,
) {
    let r = i16::from(edge.bytes[edge.topleft + width]);
    let left = &edge.bytes[edge.topleft - height..edge.topleft];
    let rv = _mm256_set1_epi16(r);
    let h = height;
    // Dört satırın `l − r` kelimeleri (`[l(y+3), l(y+2), l(y+1), l(y)]`, her şeritte iki kez).
    let sol =
        |y: usize| _mm256_sub_epi16(_mm256_cvtepu8_epi16(_mm_set1_epi32(sol4(left, h, y))), rv);
    match width {
        4 => {
            let w = yukle_i16x16(&SM_W7_H4, 0);
            let m = mem::load_u8x32(&SM_M4);
            let mut y = 0;
            while y < h {
                let l = _mm256_shuffle_epi8(sol(y), m);
                let v = _mm256_add_epi16(_mm256_mulhrs_epi16(l, w), rv);
                yaz4x4(dst, dst_stride, y, _mm256_packus_epi16(v, v));
                y += 4;
            }
        }
        8 => {
            let w = _mm256_broadcastsi128_si256(mem::load_i16x8(mem::chunk::<i16, 8>(&SM_W7_1, 8)));
            let ma = mem::load_u8x32(&SM_M8A);
            let mb = mem::load_u8x32(&SM_M8B);
            let mut y = 0;
            while y < h {
                let s = sol(y);
                let v0 = _mm256_add_epi16(_mm256_mulhrs_epi16(_mm256_shuffle_epi8(s, ma), w), rv);
                let v1 = _mm256_add_epi16(_mm256_mulhrs_epi16(_mm256_shuffle_epi8(s, mb), w), rv);
                yaz8x4(dst, dst_stride, y, _mm256_packus_epi16(v0, v1));
                y += 4;
            }
        }
        16 => {
            let w = yukle_i16x16(&SM_W7_1, 16);
            let mk = SM_MK.map(|m| mem::load_u8x32(&m));
            let mut y = 0;
            while y < h {
                let s = sol(y);
                let mut r4 = [_mm256_setzero_si256(); 4];
                for k in 0..4 {
                    r4[k] =
                        _mm256_add_epi16(_mm256_mulhrs_epi16(_mm256_shuffle_epi8(s, mk[k]), w), rv);
                }
                yaz16x2(dst, dst_stride, y, r4[0], r4[1]);
                yaz16x2(dst, dst_stride, y + 2, r4[2], r4[3]);
                y += 4;
            }
        }
        _ => {
            // 32 / 64: ağırlıklar `unpack` şerit düzeninde (şerit 0: 0..8 | 8..16, şerit 1: 16..24 | 24..32).
            let z = _mm256_setzero_si256();
            let mut wl = [z; 2];
            let mut wh = [z; 2];
            let n = width / 32;
            for c in 0..n {
                let wb = mem::load_u8x32(mem::chunk::<u8, 32>(&SM_WEIGHTS, width + c * 32));
                wl[c] = _mm256_slli_epi16::<7>(_mm256_unpacklo_epi8(wb, z));
                wh[c] = _mm256_slli_epi16::<7>(_mm256_unpackhi_epi8(wb, z));
            }
            let mk = SM_MK.map(|m| mem::load_u8x32(&m));
            let mut y = 0;
            while y < h {
                let s = sol(y);
                for k in 0..4 {
                    let l = _mm256_shuffle_epi8(s, mk[k]);
                    for c in 0..n {
                        let lo = _mm256_add_epi16(_mm256_mulhrs_epi16(l, wl[c]), rv);
                        let hi = _mm256_add_epi16(_mm256_mulhrs_epi16(l, wh[c]), rv);
                        mem::store_u8x32(
                            mem::chunk_mut::<u8, 32>(dst, (y + k) * dst_stride + c * 32),
                            _mm256_packus_epi16(lo, hi),
                        );
                    }
                }
                y += 4;
            }
        }
    }
}

#[target_feature(enable = "avx2")]
fn ipred_smooth_avx2_giris(
    dst: &mut [u8],
    dst_stride: usize,
    edge: Edge<'_>,
    width: usize,
    height: usize,
) {
    let r = edge.bytes[edge.topleft + width];
    let b = edge.bytes[edge.topleft - height];
    let top = &edge.bytes[edge.topleft + 1..edge.topleft + 1 + width];
    let left = &edge.bytes[edge.topleft - height..edge.topleft];
    let h = height;
    let z = _mm256_setzero_si256();
    let b8 = _mm256_set1_epi8(b as i8);
    let r8 = _mm256_set1_epi8(r as i8);
    let bw = _mm256_set1_epi16(i16::from(b));
    let c255 = _mm256_set1_epi16(255);
    let bir = _mm256_set1_epi16(0x0101);
    // Dört satırın `(l, r)` bayt çiftleri (kelime 3 = satır `y`), her şeritte iki kez.
    let sol = |y: usize| _mm256_unpacklo_epi8(_mm256_set1_epi32(sol4(left, h, y)), r8);
    // `h` terimi: `(w − 128)(l − r) + 128(l + r)`.
    let yatay = |lr: __m256i, wc: __m256i| {
        _mm256_add_epi16(
            _mm256_maddubs_epi16(lr, wc),
            _mm256_slli_epi16::<7>(_mm256_maddubs_epi16(lr, bir)),
        )
    };
    let birles = |v: __m256i, hh: __m256i| _mm256_srli_epi16::<8>(_mm256_avg_epu16(v, hh));
    // `(t, b)` çiftleri ve `128(t + b) + 255` (`t`: sütun kelimeleri).
    let dikey_k =
        |t: __m256i| _mm256_add_epi16(_mm256_slli_epi16::<7>(_mm256_add_epi16(t, bw)), c255);
    match width {
        4 => {
            let t32 = _mm256_set1_epi32(i32::from_le_bytes([top[0], top[1], top[2], top[3]]));
            let tb = _mm256_unpacklo_epi8(t32, b8);
            let kv = dikey_k(_mm256_unpacklo_epi8(t32, z));
            let wc = yukle_i16x16(&SM_CIFT_H4, 0);
            let m = mem::load_u8x32(&SM_M4);
            let mut y = 0;
            while y < h {
                let v = _mm256_add_epi16(
                    _mm256_maddubs_epi16(tb, yukle_i16x16(&SM_CIFT_4, (h + y) * 4)),
                    kv,
                );
                let hh = yatay(_mm256_shuffle_epi8(sol(y), m), wc);
                let o = birles(v, hh);
                yaz4x4(dst, dst_stride, y, _mm256_packus_epi16(o, o));
                y += 4;
            }
        }
        8 => {
            let t64 = _mm256_set1_epi64x(i64::from_le_bytes([
                top[0], top[1], top[2], top[3], top[4], top[5], top[6], top[7],
            ]));
            let tb = _mm256_unpacklo_epi8(t64, b8);
            let kv = dikey_k(_mm256_unpacklo_epi8(t64, z));
            let wc =
                _mm256_broadcastsi128_si256(mem::load_i16x8(mem::chunk::<i16, 8>(&SM_CIFT_1, 8)));
            let ma = mem::load_u8x32(&SM_M8A);
            let mb = mem::load_u8x32(&SM_M8B);
            let mut y = 0;
            while y < h {
                let s = sol(y);
                let v0 = _mm256_add_epi16(
                    _mm256_maddubs_epi16(tb, yukle_i16x16(&SM_CIFT_8, (h + y) * 8)),
                    kv,
                );
                let v1 = _mm256_add_epi16(
                    _mm256_maddubs_epi16(tb, yukle_i16x16(&SM_CIFT_8, (h + y + 2) * 8)),
                    kv,
                );
                let o0 = birles(v0, yatay(_mm256_shuffle_epi8(s, ma), wc));
                let o1 = birles(v1, yatay(_mm256_shuffle_epi8(s, mb), wc));
                yaz8x4(dst, dst_stride, y, _mm256_packus_epi16(o0, o1));
                y += 4;
            }
        }
        16 => {
            // Şerit 0 satır `y`, şerit 1 satır `y + 1`; her şerit 16 sütun (`unpacklo` 0..8, `unpackhi` 8..16).
            let t = _mm256_broadcastsi128_si256(mem::load_u8x16(mem::chunk::<u8, 16>(top, 0)));
            let tbl = _mm256_unpacklo_epi8(t, b8);
            let tbh = _mm256_unpackhi_epi8(t, b8);
            let kvl = dikey_k(_mm256_unpacklo_epi8(t, z));
            let kvh = dikey_k(_mm256_unpackhi_epi8(t, z));
            let wb =
                _mm256_broadcastsi128_si256(mem::load_u8x16(mem::chunk::<u8, 16>(&SM_WEIGHTS, 16)));
            let wm = _mm256_xor_si256(wb, _mm256_set1_epi8(-128));
            let wn = _mm256_sub_epi8(z, wm);
            let wcl = _mm256_unpacklo_epi8(wm, wn);
            let wch = _mm256_unpackhi_epi8(wm, wn);
            let ma = mem::load_u8x32(&SM_M8A);
            let mb = mem::load_u8x32(&SM_M8B);
            let mut y = 0;
            while y < h {
                let s = sol(y);
                for (k, m) in [(0, ma), (2, mb)] {
                    let wv = yukle_i16x16(&SM_CIFT_8, (h + y + k) * 8);
                    let lr = _mm256_shuffle_epi8(s, m);
                    let lo = birles(
                        _mm256_add_epi16(_mm256_maddubs_epi16(tbl, wv), kvl),
                        yatay(lr, wcl),
                    );
                    let hi = birles(
                        _mm256_add_epi16(_mm256_maddubs_epi16(tbh, wv), kvh),
                        yatay(lr, wch),
                    );
                    let p = _mm256_packus_epi16(lo, hi);
                    mem::store_u8x16(
                        mem::chunk_mut::<u8, 16>(dst, (y + k) * dst_stride),
                        _mm256_castsi256_si128(p),
                    );
                    mem::store_u8x16(
                        mem::chunk_mut::<u8, 16>(dst, (y + k + 1) * dst_stride),
                        _mm256_extracti128_si256::<1>(p),
                    );
                }
                y += 4;
            }
        }
        _ => {
            let n = width / 32;
            let mut tbl = [z; 2];
            let mut tbh = [z; 2];
            let mut kvl = [z; 2];
            let mut kvh = [z; 2];
            let mut wcl = [z; 2];
            let mut wch = [z; 2];
            for c in 0..n {
                let t = mem::load_u8x32(mem::chunk::<u8, 32>(top, c * 32));
                tbl[c] = _mm256_unpacklo_epi8(t, b8);
                tbh[c] = _mm256_unpackhi_epi8(t, b8);
                kvl[c] = dikey_k(_mm256_unpacklo_epi8(t, z));
                kvh[c] = dikey_k(_mm256_unpackhi_epi8(t, z));
                let wb = mem::load_u8x32(mem::chunk::<u8, 32>(&SM_WEIGHTS, width + c * 32));
                let wm = _mm256_xor_si256(wb, _mm256_set1_epi8(-128));
                let wn = _mm256_sub_epi8(z, wm);
                wcl[c] = _mm256_unpacklo_epi8(wm, wn);
                wch[c] = _mm256_unpackhi_epi8(wm, wn);
            }
            let mk = SM_MK.map(|m| mem::load_u8x32(&m));
            let mut y = 0;
            while y < h {
                let s = sol(y);
                for k in 0..4 {
                    let wv = _mm256_set1_epi16(SM_CIFT_1[h + y + k]);
                    let lr = _mm256_shuffle_epi8(s, mk[k]);
                    let hk = _mm256_slli_epi16::<7>(_mm256_maddubs_epi16(lr, bir));
                    for c in 0..n {
                        let vl = _mm256_add_epi16(_mm256_maddubs_epi16(tbl[c], wv), kvl[c]);
                        let vh = _mm256_add_epi16(_mm256_maddubs_epi16(tbh[c], wv), kvh[c]);
                        let hl = _mm256_add_epi16(_mm256_maddubs_epi16(lr, wcl[c]), hk);
                        let hh = _mm256_add_epi16(_mm256_maddubs_epi16(lr, wch[c]), hk);
                        mem::store_u8x32(
                            mem::chunk_mut::<u8, 32>(dst, (y + k) * dst_stride + c * 32),
                            _mm256_packus_epi16(birles(vl, hl), birles(vh, hh)),
                        );
                    }
                }
                y += 4;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 4. FILTER_PRED (`D01690`)
// ---------------------------------------------------------------------------

#[target_feature(enable = "avx2")]
fn ipred_filter_avx2_giris(
    dst: &mut [u8],
    stride: usize,
    edge: Edge<'_>,
    width: usize,
    height: usize,
    angle: usize,
) {
    let filter_index = angle & 511;
    let taps_i8 = &FILTER_INTRA_TAPS[filter_index];
    let mut taps_bytes = [0u8; 64];
    for i in 0..64 {
        taps_bytes[i] = taps_i8[i] as u8;
    }
    let t0 = mem::load_u8x16(mem::chunk::<u8, 16>(&taps_bytes, 0));
    let t1 = mem::load_u8x16(mem::chunk::<u8, 16>(&taps_bytes, 16));
    let t2 = mem::load_u8x16(mem::chunk::<u8, 16>(&taps_bytes, 32));
    let t3 = mem::load_u8x16(mem::chunk::<u8, 16>(&taps_bytes, 48));
    let round8 = _mm_set1_epi16(8);

    let mut y = 0;
    while y < height {
        let top_from_edge = y == 0;
        let edge_tl = edge.topleft - y;
        let mut x = 0;
        while x < width {
            let group = x / 4;
            let (p0, p1, p2, p3, p4) = if top_from_edge {
                if group == 0 {
                    (
                        edge.bytes[edge_tl],
                        edge.bytes[edge.topleft + 1],
                        edge.bytes[edge.topleft + 2],
                        edge.bytes[edge.topleft + 3],
                        edge.bytes[edge.topleft + 4],
                    )
                } else {
                    let col = edge.topleft + 4 * group;
                    (
                        edge.bytes[col],
                        edge.bytes[col + 1],
                        edge.bytes[col + 2],
                        edge.bytes[col + 3],
                        edge.bytes[col + 4],
                    )
                }
            } else {
                let top_row = (y - 1) * stride;
                let col = 4 * group;
                let p0 = if group == 0 {
                    edge.bytes[edge_tl]
                } else {
                    dst[top_row + col - 1]
                };
                (
                    p0,
                    dst[top_row + col],
                    dst[top_row + col + 1],
                    dst[top_row + col + 2],
                    dst[top_row + col + 3],
                )
            };
            let (p5, p6) = if group == 0 {
                (edge.bytes[edge_tl - 1], edge.bytes[edge_tl - 2])
            } else {
                (dst[y * stride + x - 1], dst[(y + 1) * stride + x - 1])
            };

            let v01 = _mm_set1_epi16(u16::from_le_bytes([p0, p1]) as i16);
            let v23 = _mm_set1_epi16(u16::from_le_bytes([p2, p3]) as i16);
            let v45 = _mm_set1_epi16(u16::from_le_bytes([p4, p5]) as i16);
            let v60 = _mm_set1_epi16(u16::from_le_bytes([p6, 0]) as i16);

            let acc0 = _mm_add_epi16(_mm_maddubs_epi16(v01, t0), _mm_maddubs_epi16(v23, t1));
            let acc1 = _mm_add_epi16(_mm_maddubs_epi16(v45, t2), _mm_maddubs_epi16(v60, t3));
            let sum = _mm_srai_epi16::<4>(_mm_add_epi16(_mm_add_epi16(acc0, acc1), round8));
            let packed = _mm_packus_epi16(sum, sum);
            let row1 = _mm_shuffle_epi32::<0x55>(packed);

            mem::store_u8x4(mem::chunk_mut::<u8, 4>(dst, y * stride + x), packed);
            mem::store_u8x4(mem::chunk_mut::<u8, 4>(dst, (y + 1) * stride + x), row1);
            x += 4;
        }
        y += 2;
    }
}

// ---------------------------------------------------------------------------
// 5. Z1 / Z2 / Z3 (`D01650`, `D01656`, `D01662`) — 128/256-bit AVX2
// ---------------------------------------------------------------------------

#[inline(always)]
fn get_filter_strength(wh: usize, angle: usize, is_sm: bool) -> usize {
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
fn get_upsample(wh: usize, angle: usize, is_sm: bool) -> bool {
    angle < 40 && wh <= (16 >> usize::from(is_sm))
}

#[target_feature(enable = "avx2")]
#[inline]
fn transpose_store_4x4_u8(dst: &mut [u8], stride: usize, y: usize, x: usize, u0: __m128i) {
    mem::store_u8x4(mem::chunk_mut::<u8, 4>(dst, y * stride + x), u0);
    mem::store_u8x4(
        mem::chunk_mut::<u8, 4>(dst, (y + 1) * stride + x),
        _mm_shuffle_epi32::<0x55>(u0),
    );
    mem::store_u8x4(
        mem::chunk_mut::<u8, 4>(dst, (y + 2) * stride + x),
        _mm_shuffle_epi32::<0xAA>(u0),
    );
    mem::store_u8x4(
        mem::chunk_mut::<u8, 4>(dst, (y + 3) * stride + x),
        _mm_shuffle_epi32::<0xFF>(u0),
    );
}

#[target_feature(enable = "avx2")]
#[inline]
fn transpose_store_8x8_u8(dst: &mut [u8], stride: usize, y: usize, x: usize, c: &[__m128i; 8]) {
    let t0 = _mm_unpacklo_epi8(c[0], c[1]);
    let t1 = _mm_unpacklo_epi8(c[2], c[3]);
    let t2 = _mm_unpacklo_epi8(c[4], c[5]);
    let t3 = _mm_unpacklo_epi8(c[6], c[7]);
    let u0 = _mm_unpacklo_epi16(t0, t1);
    let u1 = _mm_unpackhi_epi16(t0, t1);
    let u2 = _mm_unpacklo_epi16(t2, t3);
    let u3 = _mm_unpackhi_epi16(t2, t3);
    let v0 = _mm_unpacklo_epi32(u0, u2);
    let v1 = _mm_unpackhi_epi32(u0, u2);
    let v2 = _mm_unpacklo_epi32(u1, u3);
    let v3 = _mm_unpackhi_epi32(u1, u3);
    mem::store_u8x8(mem::chunk_mut::<u8, 8>(dst, y * stride + x), v0);
    mem::store_u8x8(
        mem::chunk_mut::<u8, 8>(dst, (y + 1) * stride + x),
        _mm_unpackhi_epi64(v0, v0),
    );
    mem::store_u8x8(mem::chunk_mut::<u8, 8>(dst, (y + 2) * stride + x), v1);
    mem::store_u8x8(
        mem::chunk_mut::<u8, 8>(dst, (y + 3) * stride + x),
        _mm_unpackhi_epi64(v1, v1),
    );
    mem::store_u8x8(mem::chunk_mut::<u8, 8>(dst, (y + 4) * stride + x), v2);
    mem::store_u8x8(
        mem::chunk_mut::<u8, 8>(dst, (y + 5) * stride + x),
        _mm_unpackhi_epi64(v2, v2),
    );
    mem::store_u8x8(mem::chunk_mut::<u8, 8>(dst, (y + 6) * stride + x), v3);
    mem::store_u8x8(
        mem::chunk_mut::<u8, 8>(dst, (y + 7) * stride + x),
        _mm_unpackhi_epi64(v3, v3),
    );
}

/// z1, `W ∈ {4, 8}`, kenar `E = (e0, e1)` yazmaçta (`E[i]`, `i ≤ max_base_x ≤ 31`): `16 / W`
/// satır bir ymm'de. Şerit `(satır r, sütun k)`: `xpos = (y + r + 1)·dx`,
/// `b = (xpos >> 6) + k·inc`; çift `(E[min(b, m)], E[min(b + 1, m)])`, ağırlık
/// `xpos & 0x3E`. `b ≥ m`'de iki örnek de `E[m]` olur, sonuç dolgu değeridir (bellek yolundaki
/// `buf[m]` dolgusunun eşi). Şerit değerleri `i16`'ya sığar: `xpos ≤ 16·1023` ya da yukarı
/// örneklemede (`h ≤ 12`) `≤ 12·2046`.
#[target_feature(enable = "avx2")]
#[inline]
#[allow(clippy::too_many_arguments)]
fn z1_yazmac_avx2<const W: usize>(
    dst: &mut [u8],
    stride: usize,
    e0: __m128i,
    e1: __m128i,
    height: usize,
    dx: i32,
    inc: i16,
    max_base_x: usize,
) {
    const { assert!(W == 4 || W == 8) };
    let rp = 16 / W;
    let pen_alt = _mm256_broadcastsi128_si256(e0);
    let pen_ust = _mm256_broadcastsi128_si256(e1);
    let (satir_v, k_v) = if W == 4 {
        (
            _mm256_setr_epi16(1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4),
            _mm256_setr_epi16(0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3),
        )
    } else {
        (
            _mm256_setr_epi16(1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2),
            _mm256_setr_epi16(0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7),
        )
    };
    let dxv = _mm256_set1_epi16(dx as i16);
    let x_ek = _mm256_mullo_epi16(satir_v, dxv);
    let k_inc = _mm256_mullo_epi16(k_v, _mm256_set1_epi16(inc));
    let m = _mm256_set1_epi16(max_base_x as i16);
    let bir = _mm256_set1_epi16(1);
    let m3e = _mm256_set1_epi16(0x3E);
    let alti4 = _mm256_set1_epi16(64);
    let on5 = _mm256_set1_epi8(15);
    let mul512 = _mm256_set1_epi16(512);
    let x_blok = (rp as i16).wrapping_mul(dx as i16);
    let mut x0: i16 = 0;
    let mut y = 0;
    while y < height {
        let xv = _mm256_add_epi16(_mm256_set1_epi16(x0), x_ek);
        let b = _mm256_add_epi16(_mm256_srai_epi16::<6>(xv), k_inc);
        let i0 = _mm256_min_epi16(b, m);
        let i1 = _mm256_min_epi16(_mm256_add_epi16(b, bir), m);
        let cift_i = _mm256_or_si256(i0, _mm256_slli_epi16::<8>(i1));
        let ust_yari = _mm256_cmpgt_epi8(cift_i, on5);
        let cift = _mm256_blendv_epi8(
            _mm256_shuffle_epi8(pen_alt, cift_i),
            _mm256_shuffle_epi8(pen_ust, cift_i),
            ust_yari,
        );
        let f = _mm256_and_si256(xv, m3e);
        let agirlik = _mm256_or_si256(_mm256_sub_epi16(alti4, f), _mm256_slli_epi16::<8>(f));
        let deger = _mm256_mulhrs_epi16(_mm256_maddubs_epi16(cift, agirlik), mul512);
        let pk = _mm256_packus_epi16(deger, deger);
        let lo = _mm256_castsi256_si128(pk);
        let hi = _mm256_extracti128_si256::<1>(pk);
        let row = y * stride;
        if W == 4 {
            mem::store_u8x4(mem::chunk_mut::<u8, 4>(dst, row), lo);
            mem::store_u8x4(
                mem::chunk_mut::<u8, 4>(dst, row + stride),
                _mm_srli_si128::<4>(lo),
            );
            mem::store_u8x4(mem::chunk_mut::<u8, 4>(dst, row + 2 * stride), hi);
            mem::store_u8x4(
                mem::chunk_mut::<u8, 4>(dst, row + 3 * stride),
                _mm_srli_si128::<4>(hi),
            );
        } else {
            mem::store_u8x8(mem::chunk_mut::<u8, 8>(dst, row), lo);
            mem::store_u8x8(mem::chunk_mut::<u8, 8>(dst, row + stride), hi);
        }
        x0 = x0.wrapping_add(x_blok);
        y += rp;
    }
}

#[target_feature(enable = "avx2")]
pub(super) fn ipred_z1_avx2_giris(
    dst: &mut [u8],
    stride: usize,
    edge: Edge<'_>,
    width: usize,
    height: usize,
    angle: usize,
) {
    let is_sm = (angle >> 9) & 1 == 1;
    let enable = (angle >> 10) != 0;
    let base_angle = angle & 511;
    let mut dx = i32::from(DR_INTRA_DERIVATIVE[base_angle >> 1]);
    let upsample = enable && get_upsample(width + height, 90 - base_angle, is_sm);
    // Küçük bloklar: kenar (≤ 32 bayt) süzgeçten yazmaçta çıkar, satırlar `vpshufb` ile
    // toplanır ([`z1_yazmac_avx2`]); ara tampon, kopya ve satır başı yeniden yükleme yok.
    if width == 4 || (width == 8 && height <= 16) {
        let to = (width + width.min(height)) as isize;
        let kenar = if upsample {
            upsample_edge8_yz(width + height, edge, 1, -1, to)
                .map(|e| (e, 2i16, 2 * (width + height) - 2, dx << 1))
        } else {
            let strength = if enable {
                get_filter_strength(width + height, 90 - base_angle, is_sm)
            } else {
                0
            };
            if strength > 0 {
                filter_edge8_yz(
                    width + height,
                    0,
                    (width + height) as isize,
                    edge,
                    1,
                    -1,
                    to,
                    strength,
                )
                .map(|e| (e, 1, width + height - 1, dx))
            } else {
                pencere32(edge.bytes, edge.topleft as isize + 1, 0, 0, to)
                    .map(|e| (e, 1, to as usize - 1, dx))
            }
        };
        if let Some(((e0, e1), inc, max_base_x, dx)) = kenar {
            if width == 4 {
                z1_yazmac_avx2::<4>(dst, stride, e0, e1, height, dx, inc, max_base_x);
            } else {
                z1_yazmac_avx2::<8>(dst, stride, e0, e1, height, dx, inc, max_base_x);
            }
            return;
        }
    }
    let mut buf = [0u8; 256];
    let (base_inc, max_base_x) = if upsample {
        upsample_edge8(
            &mut buf,
            width + height,
            edge,
            1,
            -1,
            (width + width.min(height)) as isize,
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
            filter_edge8(
                &mut buf,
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
            buf[..n].copy_from_slice(&edge.bytes[edge.topleft + 1..edge.topleft + 1 + n]);
            (1usize, n - 1)
        }
    };
    let fill = buf[max_base_x];
    buf[max_base_x + 1..max_base_x + 1 + 64].fill(fill);

    let shuf128 = _mm_setr_epi8(0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8);
    let shuf256 = _mm256_setr_epi8(
        0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7,
        7, 8,
    );
    let mul512_128 = _mm_set1_epi16(512);
    let mul512_256 = _mm256_set1_epi16(512);

    let mut xpos = dx;
    for y in 0..height {
        let frac = (xpos & 0x3E) as i8;
        let w16 = u16::from_le_bytes([(64 - frac) as u8, frac as u8]) as i16;
        let wpair128 = _mm_set1_epi16(w16);
        let wpair256 = _mm256_set1_epi16(w16);
        let base = ((xpos >> 6) as usize).min(max_base_x);
        let row = y * stride;
        if base_inc == 1 {
            match width {
                4 => {
                    let s0 = mem::load_u8x16(mem::chunk::<u8, 16>(&buf, base));
                    let pairs = _mm_shuffle_epi8(s0, shuf128);
                    let prod = _mm_mulhrs_epi16(_mm_maddubs_epi16(pairs, wpair128), mul512_128);
                    mem::store_u8x4(
                        mem::chunk_mut::<u8, 4>(dst, row),
                        _mm_packus_epi16(prod, prod),
                    );
                }
                8 => {
                    let s0 = mem::load_u8x16(mem::chunk::<u8, 16>(&buf, base));
                    let pairs = _mm_shuffle_epi8(s0, shuf128);
                    let prod = _mm_mulhrs_epi16(_mm_maddubs_epi16(pairs, wpair128), mul512_128);
                    mem::store_u8x8(
                        mem::chunk_mut::<u8, 8>(dst, row),
                        _mm_packus_epi16(prod, prod),
                    );
                }
                16 => {
                    let s0 = _mm256_permute4x64_epi64::<0x94>(mem::load_u8x32(
                        mem::chunk::<u8, 32>(&buf, base),
                    ));
                    let pairs = _mm256_shuffle_epi8(s0, shuf256);
                    let prod =
                        _mm256_mulhrs_epi16(_mm256_maddubs_epi16(pairs, wpair256), mul512_256);
                    let packed = _mm256_permute4x64_epi64::<0xD8>(_mm256_packus_epi16(prod, prod));
                    mem::store_u8x16(
                        mem::chunk_mut::<u8, 16>(dst, row),
                        _mm256_castsi256_si128(packed),
                    );
                }
                32 => {
                    let s0 = _mm256_permute4x64_epi64::<0x94>(mem::load_u8x32(
                        mem::chunk::<u8, 32>(&buf, base),
                    ));
                    let s1 = _mm256_permute4x64_epi64::<0x94>(mem::load_u8x32(
                        mem::chunk::<u8, 32>(&buf, base + 16),
                    ));
                    let p0 = _mm256_mulhrs_epi16(
                        _mm256_maddubs_epi16(_mm256_shuffle_epi8(s0, shuf256), wpair256),
                        mul512_256,
                    );
                    let p1 = _mm256_mulhrs_epi16(
                        _mm256_maddubs_epi16(_mm256_shuffle_epi8(s1, shuf256), wpair256),
                        mul512_256,
                    );
                    let packed = _mm256_permute4x64_epi64::<0xD8>(_mm256_packus_epi16(p0, p1));
                    mem::store_u8x32(mem::chunk_mut::<u8, 32>(dst, row), packed);
                }
                64 => {
                    for g in 0..2 {
                        let s0 =
                            _mm256_permute4x64_epi64::<0x94>(mem::load_u8x32(
                                mem::chunk::<u8, 32>(&buf, base + g * 32),
                            ));
                        let s1 =
                            _mm256_permute4x64_epi64::<0x94>(mem::load_u8x32(
                                mem::chunk::<u8, 32>(&buf, base + g * 32 + 16),
                            ));
                        let p0 = _mm256_mulhrs_epi16(
                            _mm256_maddubs_epi16(_mm256_shuffle_epi8(s0, shuf256), wpair256),
                            mul512_256,
                        );
                        let p1 = _mm256_mulhrs_epi16(
                            _mm256_maddubs_epi16(_mm256_shuffle_epi8(s1, shuf256), wpair256),
                            mul512_256,
                        );
                        let packed = _mm256_permute4x64_epi64::<0xD8>(_mm256_packus_epi16(p0, p1));
                        mem::store_u8x32(mem::chunk_mut::<u8, 32>(dst, row + g * 32), packed);
                    }
                }
                _ => unreachable!(),
            }
        } else {
            let p0 = mem::load_u8x16(mem::chunk::<u8, 16>(&buf, base));
            let r0 = _mm_mulhrs_epi16(_mm_maddubs_epi16(p0, wpair128), mul512_128);
            if width == 4 {
                mem::store_u8x4(mem::chunk_mut::<u8, 4>(dst, row), _mm_packus_epi16(r0, r0));
            } else {
                mem::store_u8x8(mem::chunk_mut::<u8, 8>(dst, row), _mm_packus_epi16(r0, r0));
            }
        }
        xpos += dx;
    }
}

/// [`z2_pencere_yz`] girdisi: blok boyu, yukarı örnekleme / süzgeç kararları ve
/// süzgeç sınırları ([`ipred_z2_avx2_giris`] ile aynı).
#[derive(Clone, Copy)]
struct Z2Kenar {
    width: usize,
    height: usize,
    ua: bool,
    ul: bool,
    s_ust: usize,
    s_sol: usize,
    max_width: usize,
    max_height: usize,
}

/// `v`'nin ilk `n ≤ 16` baytı, kalanı sıfır.
#[target_feature(enable = "avx2")]
#[inline]
fn ilk_n(v: __m128i, n: usize) -> __m128i {
    let rampa = _mm_setr_epi8(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
    _mm_and_si128(v, _mm_cmpgt_epi8(_mm_set1_epi8(n as i8), rampa))
}

/// `v`'nin ilk `n ≤ 16` baytı son `n` şeride kaydırılır (şerit `j ≥ 16 − n` ← `v[j − 16 + n]`),
/// öncesi sıfır (`pshufb` dizininin işaret biti).
#[target_feature(enable = "avx2")]
#[inline]
fn sona_hizala(v: __m128i, n: usize) -> __m128i {
    let rampa = _mm_setr_epi8(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
    _mm_shuffle_epi8(v, _mm_add_epi8(rampa, _mm_set1_epi8((n as i8) - 16)))
}

/// z2 `w = 4` / `w = 8, h ≤ 16` penceresi yazmaçlarda: bellek yolundaki
/// `buf[TMP_BASE − 16 + ua ..][..32]` ile bayt bayt aynı (sol kenar `buf[TMP_BASE − n ..
/// TMP_BASE)`, köşe `buf[TMP_BASE]`, üst kenar `buf[TMP_BASE + 1 ..]`, kalanı sıfır).
/// Süzgeç / yukarı örnekleme [`filter_edge8_yz`] / [`upsample_edge8_yz`] yazmaç çıktılarından;
/// yığın tamponu, sıfırlaması ve parça saklamaları yok (bunlardan hemen sonra yapılan 16
/// baytlık yüklemeler saklamadan yüklemeye iletilemiyor, yükleme saklamaların yazılmasını
/// bekliyordu). Bir yazmaç yolu uygun değilse `None` (çağıran bellek yoluna düşer).
#[target_feature(enable = "avx2")]
#[inline]
fn z2_pencere_yz(edge: Edge<'_>, k: Z2Kenar) -> Option<(__m128i, __m128i)> {
    let (w, h) = (k.width, k.height);
    let tl = edge.topleft;
    // Üst: `buf[TMP_BASE + 1 ..][..16]`.
    let ust = if k.ua {
        // Çıktı `out[0]` köşedir (`buf[TMP_BASE]`), `out[1 .. 2w + 1)` üst kenar.
        let (o0, o1) = upsample_edge8_yz(w + 1, edge, 0, 0, (w + 1) as isize)?;
        ilk_n(_mm_alignr_epi8::<1>(o1, o0), 2 * w)
    } else if k.s_ust > 0 {
        let lim = w.min(k.max_width) as isize;
        let (o0, _) = filter_edge8_yz(w, 0, lim, edge, 1, -1, w as isize, k.s_ust)?;
        ilk_n(o0, w)
    } else {
        let s = edge.bytes.get(tl + 1..tl + 17)?;
        ilk_n(mem::load_u8x16(mem::chunk::<u8, 16>(s, 0)), w)
    };
    // Sol: `buf[TMP_BASE − 16 .. TMP_BASE)`.
    let ih = -(h as isize);
    let sol = if k.ul {
        // `out[0 .. 2h]` → `buf[TMP_BASE − 2h ..= TMP_BASE]`; `out[2h]` köşe (ayrıca yazılır).
        let (o0, _) = upsample_edge8_yz(h + 1, edge, ih, 0, (h + 1) as isize)?;
        sona_hizala(o0, 2 * h)
    } else if k.s_sol > 0 {
        let lf = h.saturating_sub(k.max_height) as isize;
        let (o0, _) = filter_edge8_yz(h, lf, h as isize, edge, ih, 0, (h + 1) as isize, k.s_sol)?;
        sona_hizala(o0, h)
    } else {
        // Kopya: `edge[tl − 16 .. tl)` zaten sona hizalı; son `h` bayt geçerli, öncesi sıfır.
        let s = edge.bytes.get(tl.checked_sub(16)?..tl)?;
        let rampa = _mm_setr_epi8(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
        let v = mem::load_u8x16(mem::chunk::<u8, 16>(s, 0));
        _mm_and_si128(v, _mm_cmpgt_epi8(rampa, _mm_set1_epi8(15 - h as i8)))
    };
    let kose = _mm_cvtsi32_si128(i32::from(edge.bytes[tl]));
    Some(if k.ua {
        // `buf[TMP_BASE − 15 ..= TMP_BASE]`, `buf[TMP_BASE + 1 ..][..16]`.
        (_mm_alignr_epi8::<1>(kose, sol), ust)
    } else {
        // `buf[TMP_BASE − 16 .. TMP_BASE)`, `buf[TMP_BASE ..][..16]`.
        (sol, _mm_or_si128(_mm_slli_si128::<1>(ust), kose))
    })
}

/// z2, `W ∈ {4, 8}`: `16 / W` satır (16 piksel) bir ymm'de. Her pikselin kaynak çifti ve
/// ağırlıkları 16 bitlik şeritlerde hesaplanır: `base_x = (xpos >> 6) + k·inc_x ≥ 0` ise
/// üst kenar (`buf[base + base_x]`, `+1`; ağırlık `xpos & 0x3E`), yoksa sol kenar
/// (`buf[left − by]`, `−1`; `ypos = (y << (6 + ul)) − (k + 1)·dy`, `by = ypos >> 6`,
/// ağırlık `ypos & 0x3E`). Çiftler `buf[w0 .. w0 + 32)` penceresinden iki `vpshufb` ve
/// bayt harmanıyla toplanır; `w0 = base − 16 + ua` (`ua`: üst kenar yukarı örneklendi).
///
/// Pencere sınırı (çağıran `W = 4` ya da `W = 8, h ≤ 16` verir): üst çiftin en büyük
/// dizini `base + W·inc_x` (`xpos < inc_x·64`; `inc_x = 2` yalnız `W + h ≤ 16`'da):
/// `ua = 0`'da `base + W ≤ base + 8`, `ua = 1`'de `base + 2W ≤ base + 16 = w0 + 31`.
/// Sol çiftin en küçüğü `left − ((h − 1) << ul)` (`dy ≥ 1` için `by ≤ (y << ul) − 1`):
/// `ul = 0`'da `base − h`, `ul = 1`'de (`h ≤ 12`) `base − 2h`; iki kenar aynı blokta
/// yukarı örneklenmez (`d < 40` iki yönde birden olamaz), bu yüzden `ua = 1`'de
/// `base − h ≥ base − 12 > w0` ve `ua = 0`'da `≥ base − 16 = w0`. Sol kaynak
/// `by ≥ −(1 << ul)` olduğundan `base`'i aşmaz.
/// Şerit değerleri `i16`'ya sığar: `|xpos| ≤ 16·2046`, `|ypos| ≤ 15·64 + 8·2046`.
#[target_feature(enable = "avx2")]
#[inline]
#[allow(clippy::too_many_arguments)]
fn z2_pencere_avx2<const W: usize>(
    dst: &mut [u8],
    stride: usize,
    pen: (__m128i, __m128i),
    height: usize,
    xpos0: isize,
    dx: i32,
    dy: i32,
    upsample_above: bool,
    upsample_left: bool,
) {
    const { assert!(W == 4 || W == 8) };
    let rp = 16 / W;
    let ul = u32::from(upsample_left);
    let inc_x = 1 + i16::from(upsample_above);
    let ua = i16::from(upsample_above);
    debug_assert!(!(upsample_above && upsample_left));
    let pen_alt = _mm256_broadcastsi128_si256(pen.0);
    let pen_ust = _mm256_broadcastsi128_si256(pen.1);
    // Şerit `j`: satır `j / W`, sütun `k = j % W`.
    let (satir_v, k_v) = if W == 4 {
        (
            _mm256_setr_epi16(0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3),
            _mm256_setr_epi16(0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3),
        )
    } else {
        (
            _mm256_setr_epi16(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1),
            _mm256_setr_epi16(0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7),
        )
    };
    let bir = _mm256_set1_epi16(1);
    let m3e = _mm256_set1_epi16(0x3E);
    let alt_sinir = _mm256_set1_epi16(-1);
    // `xpos` şeridi = satır başı `xpos − satır·dx`; `base_x` ek terimi `k·inc_x`.
    let x_adim = _mm256_mullo_epi16(satir_v, _mm256_set1_epi16(dx as i16));
    let k_inc = _mm256_mullo_epi16(k_v, _mm256_set1_epi16(inc_x));
    // `ypos` şeridi = `(y0 << (6 + ul)) + (satır << (6 + ul)) − (k + 1)·dy`.
    let y_ek = _mm256_sub_epi16(
        _mm256_sll_epi16(satir_v, _mm_cvtsi32_si128(6 + ul as i32)),
        _mm256_mullo_epi16(_mm256_add_epi16(k_v, bir), _mm256_set1_epi16(dy as i16)),
    );
    // Pencereye göre dizinler: sol `left − w0 − by = 15 − ul − ua − by`, üst `16 − ua + base_x`.
    let sol_taban = _mm256_set1_epi16(15 - ul as i16 - ua);
    let ust_taban = _mm256_set1_epi16(16 - ua);
    let alti4 = _mm256_set1_epi16(64);
    let on5 = _mm256_set1_epi8(15);
    let mul512 = _mm256_set1_epi16(512);
    let mut xpos = xpos0 as i16;
    let x_blok = (rp as i16).wrapping_mul(dx as i16);
    let mut y = 0;
    while y < height {
        let xv = _mm256_sub_epi16(_mm256_set1_epi16(xpos), x_adim);
        let base_x = _mm256_add_epi16(_mm256_srai_epi16::<6>(xv), k_inc);
        let ust = _mm256_cmpgt_epi16(base_x, alt_sinir);
        let yv = _mm256_add_epi16(_mm256_set1_epi16(((y as i32) << (6 + ul)) as i16), y_ek);
        let sol_i = _mm256_sub_epi16(sol_taban, _mm256_srai_epi16::<6>(yv));
        let i0 = _mm256_blendv_epi8(sol_i, _mm256_add_epi16(base_x, ust_taban), ust);
        let f = _mm256_blendv_epi8(_mm256_and_si256(yv, m3e), _mm256_and_si256(xv, m3e), ust);
        // İkinci örnek: üstte `i0 + 1`, solda `i0 − 1` (`ust = −1` → `−1 + 2`).
        let i1 = _mm256_sub_epi16(_mm256_sub_epi16(i0, bir), _mm256_add_epi16(ust, ust));
        let cift_i = _mm256_or_si256(i0, _mm256_slli_epi16::<8>(i1));
        let ust_yari = _mm256_cmpgt_epi8(cift_i, on5);
        let cift = _mm256_blendv_epi8(
            _mm256_shuffle_epi8(pen_alt, cift_i),
            _mm256_shuffle_epi8(pen_ust, cift_i),
            ust_yari,
        );
        let agirlik = _mm256_or_si256(_mm256_sub_epi16(alti4, f), _mm256_slli_epi16::<8>(f));
        let deger = _mm256_mulhrs_epi16(_mm256_maddubs_epi16(cift, agirlik), mul512);
        let pk = _mm256_packus_epi16(deger, deger);
        let lo = _mm256_castsi256_si128(pk);
        let hi = _mm256_extracti128_si256::<1>(pk);
        let row = y * stride;
        if W == 4 {
            mem::store_u8x4(mem::chunk_mut::<u8, 4>(dst, row), lo);
            mem::store_u8x4(
                mem::chunk_mut::<u8, 4>(dst, row + stride),
                _mm_srli_si128::<4>(lo),
            );
            mem::store_u8x4(mem::chunk_mut::<u8, 4>(dst, row + 2 * stride), hi);
            mem::store_u8x4(
                mem::chunk_mut::<u8, 4>(dst, row + 3 * stride),
                _mm_srli_si128::<4>(hi),
            );
        } else {
            mem::store_u8x8(mem::chunk_mut::<u8, 8>(dst, row), lo);
            mem::store_u8x8(mem::chunk_mut::<u8, 8>(dst, row + stride), hi);
        }
        xpos = xpos.wrapping_sub(x_blok);
        y += rp;
    }
}

#[target_feature(enable = "avx2")]
pub(super) fn ipred_z2_avx2_giris(
    dst: &mut [u8],
    stride: usize,
    edge: Edge<'_>,
    width: usize,
    height: usize,
    angle: usize,
    max_width: usize,
    max_height: usize,
) {
    let is_sm = (angle >> 9) & 1 == 1;
    let enable = (angle >> 10) != 0;
    let base_angle = angle & 511;
    let mut dy = i32::from(DR_INTRA_DERIVATIVE[(base_angle - 90) >> 1]);
    let mut dx = i32::from(DR_INTRA_DERIVATIVE[(180 - base_angle) >> 1]);
    let upsample_left = enable && get_upsample(width + height, 180 - base_angle, is_sm);
    let upsample_above = enable && get_upsample(width + height, base_angle - 90, is_sm);
    if width == 4 || (width == 8 && height <= 16) {
        let s_ust = if enable && !upsample_above {
            get_filter_strength(width + height, base_angle - 90, is_sm)
        } else {
            0
        };
        let s_sol = if enable && !upsample_left {
            get_filter_strength(width + height, 180 - base_angle, is_sm)
        } else {
            0
        };
        let ks = Z2Kenar {
            width,
            height,
            ua: upsample_above,
            ul: upsample_left,
            s_ust,
            s_sol,
            max_width,
            max_height,
        };
        if let Some(pen) = z2_pencere_yz(edge, ks) {
            if upsample_above {
                dx <<= 1;
            }
            if upsample_left {
                dy <<= 1;
            }
            let xpos = ((1 + isize::from(upsample_above)) << 6) - dx as isize;
            if width == 4 {
                z2_pencere_avx2::<4>(
                    dst,
                    stride,
                    pen,
                    height,
                    xpos,
                    dx,
                    dy,
                    upsample_above,
                    upsample_left,
                );
            } else {
                z2_pencere_avx2::<8>(
                    dst,
                    stride,
                    pen,
                    height,
                    xpos,
                    dx,
                    dy,
                    upsample_above,
                    upsample_left,
                );
            }
            return;
        }
    }
    let mut buf = [0u8; TMP_LEN + 64];
    let base = TMP_BASE;

    if upsample_above {
        upsample_edge8(
            &mut buf[TMP_BASE as usize..],
            width + 1,
            edge,
            0,
            0,
            (width + 1) as isize,
        );
        dx <<= 1;
    } else {
        let strength = if enable {
            get_filter_strength(width + height, base_angle - 90, is_sm)
        } else {
            0
        };
        if strength > 0 {
            filter_edge8(
                &mut buf[(TMP_BASE + 1) as usize..],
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
            buf[(base + 1) as usize..(base + 1) as usize + width]
                .copy_from_slice(&edge.bytes[edge.topleft + 1..edge.topleft + 1 + width]);
        }
    }

    if upsample_left {
        upsample_edge8(
            &mut buf[(TMP_BASE - 2 * height as isize) as usize..],
            height + 1,
            edge,
            -(height as isize),
            0,
            (height + 1) as isize,
        );
        dy <<= 1;
    } else {
        let strength = if enable {
            get_filter_strength(width + height, 180 - base_angle, is_sm)
        } else {
            0
        };
        if strength > 0 {
            filter_edge8(
                &mut buf[(TMP_BASE - height as isize) as usize..],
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
            buf[(base - height as isize) as usize..base as usize]
                .copy_from_slice(&edge.bytes[edge.topleft - height..edge.topleft]);
        }
    }
    buf[base as usize] = edge.bytes[edge.topleft];

    let shuf_inc1 = _mm_setr_epi8(0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8);
    let mul512 = _mm_set1_epi16(512);
    let base_inc_x = 1 + isize::from(upsample_above);
    let left = base - (1 + isize::from(upsample_left));
    let mut xpos = ((1 + isize::from(upsample_above)) << 6) - dx as isize;

    // `w = 4` ve `h <= 16` olan `w = 8`: tüm kaynak çiftleri 32 baytlık pencerede (bkz.
    // [`z2_pencere_avx2`]); bayt bayt yığın tamponu ve iletim duraksaması yok.
    let w0 = (TMP_BASE - 16) as usize + usize::from(upsample_above);
    let pen = (
        mem::load_u8x16(mem::chunk::<u8, 16>(&buf, w0)),
        mem::load_u8x16(mem::chunk::<u8, 16>(&buf, w0 + 16)),
    );
    if width == 4 {
        z2_pencere_avx2::<4>(
            dst,
            stride,
            pen,
            height,
            xpos,
            dx,
            dy,
            upsample_above,
            upsample_left,
        );
        return;
    }
    if width == 8 && height <= 16 {
        z2_pencere_avx2::<8>(
            dst,
            stride,
            pen,
            height,
            xpos,
            dx,
            dy,
            upsample_above,
            upsample_left,
        );
        return;
    }

    let shuf256 = _mm256_setr_epi8(
        0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7,
        7, 8,
    );
    let mul512_256 = _mm256_set1_epi16(512);
    let base_inc_y = 1usize << u32::from(upsample_left);

    let mut left_idx0 = [0u8; 64];
    let mut left_w_bytes = [0u8; 128];
    for col in 0..width {
        let yp0 = -((col as isize + 1) * dy as isize);
        let by0 = yp0 >> 6;
        let fy = (yp0 & 0x3E) as u8;
        left_idx0[col] = (left - by0) as u8;
        left_w_bytes[2 * col] = 64 - fy;
        left_w_bytes[2 * col + 1] = fy;
    }

    for y in 0..height {
        let mut base_x = xpos >> 6;
        let frac_x = (xpos & 0x3E) as u8;
        let w16_x = u16::from_le_bytes([64 - frac_x, frac_x]) as i16;
        let wpair_x = _mm_set1_epi16(w16_x);
        let wpair_x256 = _mm256_set1_epi16(w16_x);
        let y_off = y * base_inc_y;
        let row = y * stride;

        let mut x = 0;
        while x + 8 <= width {
            if base_x >= 0 {
                if base_inc_x == 1 && x + 16 <= width {
                    let idx = (base + base_x) as usize;
                    let s0 = _mm256_permute4x64_epi64::<0x94>(mem::load_u8x32(
                        mem::chunk::<u8, 32>(&buf, idx),
                    ));
                    let pairs = _mm256_shuffle_epi8(s0, shuf256);
                    let prod =
                        _mm256_mulhrs_epi16(_mm256_maddubs_epi16(pairs, wpair_x256), mul512_256);
                    let packed = _mm256_permute4x64_epi64::<0xD8>(_mm256_packus_epi16(prod, prod));
                    mem::store_u8x16(
                        mem::chunk_mut::<u8, 16>(dst, row + x),
                        _mm256_castsi256_si128(packed),
                    );
                    base_x += 16;
                    x += 16;
                } else {
                    let idx = (base + base_x) as usize;
                    let pairs = if base_inc_x == 1 {
                        _mm_shuffle_epi8(
                            mem::load_u8x16(mem::chunk::<u8, 16>(&buf, idx)),
                            shuf_inc1,
                        )
                    } else {
                        mem::load_u8x16(mem::chunk::<u8, 16>(&buf, idx))
                    };
                    let prod = _mm_mulhrs_epi16(_mm_maddubs_epi16(pairs, wpair_x), mul512);
                    mem::store_u8x8(
                        mem::chunk_mut::<u8, 8>(dst, row + x),
                        _mm_packus_epi16(prod, prod),
                    );
                    base_x += 8 * base_inc_x;
                    x += 8;
                }
            } else if base_x + 7 * base_inc_x < 0 {
                let mut p_bytes = [0u8; 16];
                for k in 0..8 {
                    let l_idx = usize::from(left_idx0[x + k]) - y_off;
                    p_bytes[2 * k] = buf[l_idx];
                    p_bytes[2 * k + 1] = buf[l_idx - 1];
                }
                let pv = mem::load_u8x16(&p_bytes);
                let wv = mem::load_u8x16(mem::chunk::<u8, 16>(&left_w_bytes, 2 * x));
                let prod = _mm_mulhrs_epi16(_mm_maddubs_epi16(pv, wv), mul512);
                mem::store_u8x8(
                    mem::chunk_mut::<u8, 8>(dst, row + x),
                    _mm_packus_epi16(prod, prod),
                );
                base_x += 8 * base_inc_x;
                x += 8;
            } else {
                let mut p_bytes = [0u8; 16];
                let mut w_bytes = [0u8; 16];
                for k in 0..8 {
                    if base_x >= 0 {
                        let t_idx = (base + base_x) as usize;
                        p_bytes[2 * k] = buf[t_idx];
                        p_bytes[2 * k + 1] = buf[t_idx + 1];
                        w_bytes[2 * k] = 64 - frac_x;
                        w_bytes[2 * k + 1] = frac_x;
                    } else {
                        let l_idx = usize::from(left_idx0[x + k]) - y_off;
                        p_bytes[2 * k] = buf[l_idx];
                        p_bytes[2 * k + 1] = buf[l_idx - 1];
                        w_bytes[2 * k] = left_w_bytes[2 * (x + k)];
                        w_bytes[2 * k + 1] = left_w_bytes[2 * (x + k) + 1];
                    }
                    base_x += base_inc_x;
                }
                let pv = mem::load_u8x16(&p_bytes);
                let wv = mem::load_u8x16(&w_bytes);
                let prod = _mm_mulhrs_epi16(_mm_maddubs_epi16(pv, wv), mul512);
                mem::store_u8x8(
                    mem::chunk_mut::<u8, 8>(dst, row + x),
                    _mm_packus_epi16(prod, prod),
                );
                x += 8;
            }
        }
        xpos -= dx as isize;
    }
}

/// z3, `W ∈ {4, 8, 16}`, `W + h ≤ 32`: sol kenar çıktısı `E = (e0, e1)` yazmaçta, alt
/// uçtan yukarı sıralı (`E[lb]` = sol-üstün hemen altı). Sütun `k`: `ypos = (k + 1)·dy`,
/// `b = ypos >> 6`, ağırlık `ypos & 0x3E`; piksel `(y, k)` ters kenarın
/// `i = min(b + y·inc, lb)` ve `min(b + y·inc + 1, lb)` örneklerinden, yani `E[lb − i]`'den
/// (bellek yolundaki `rev_buf` ve dolgusunun eşi). `16 / W` satır bir ymm'de.
#[target_feature(enable = "avx2")]
#[inline]
#[allow(clippy::too_many_arguments)]
fn z3_yazmac_avx2<const W: usize>(
    dst: &mut [u8],
    stride: usize,
    e0: __m128i,
    e1: __m128i,
    height: usize,
    dy: i32,
    inc: i16,
    lb: usize,
) {
    const { assert!(W == 4 || W == 8 || W == 16) };
    let rp = 16 / W;
    let pen_alt = _mm256_broadcastsi128_si256(e0);
    let pen_ust = _mm256_broadcastsi128_si256(e1);
    let (satir_v, k_v) = match W {
        4 => (
            _mm256_setr_epi16(0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3),
            _mm256_setr_epi16(0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3),
        ),
        8 => (
            _mm256_setr_epi16(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1),
            _mm256_setr_epi16(0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7),
        ),
        _ => (
            _mm256_setzero_si256(),
            _mm256_setr_epi16(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15),
        ),
    };
    let bir = _mm256_set1_epi16(1);
    let incv = _mm256_set1_epi16(inc);
    let yp = _mm256_mullo_epi16(_mm256_add_epi16(k_v, bir), _mm256_set1_epi16(dy as i16));
    let f = _mm256_and_si256(yp, _mm256_set1_epi16(0x3E));
    let agirlik = _mm256_or_si256(
        _mm256_sub_epi16(_mm256_set1_epi16(64), f),
        _mm256_slli_epi16::<8>(f),
    );
    // Şerit başına `b + r·inc`; satır grubu başına `rp·inc` eklenir.
    let b0 = _mm256_add_epi16(
        _mm256_srai_epi16::<6>(yp),
        _mm256_mullo_epi16(satir_v, incv),
    );
    let adim = _mm256_set1_epi16((rp as i16) * inc);
    let lbv = _mm256_set1_epi16(lb as i16);
    let on5 = _mm256_set1_epi8(15);
    let mul512 = _mm256_set1_epi16(512);
    let mut b = b0;
    let mut y = 0;
    while y < height {
        let i0 = _mm256_sub_epi16(lbv, _mm256_min_epi16(b, lbv));
        let i1 = _mm256_sub_epi16(lbv, _mm256_min_epi16(_mm256_add_epi16(b, bir), lbv));
        let cift_i = _mm256_or_si256(i0, _mm256_slli_epi16::<8>(i1));
        let ust_yari = _mm256_cmpgt_epi8(cift_i, on5);
        let cift = _mm256_blendv_epi8(
            _mm256_shuffle_epi8(pen_alt, cift_i),
            _mm256_shuffle_epi8(pen_ust, cift_i),
            ust_yari,
        );
        let deger = _mm256_mulhrs_epi16(_mm256_maddubs_epi16(cift, agirlik), mul512);
        let pk = _mm256_packus_epi16(deger, deger);
        let lo = _mm256_castsi256_si128(pk);
        let hi = _mm256_extracti128_si256::<1>(pk);
        let row = y * stride;
        match W {
            4 => {
                mem::store_u8x4(mem::chunk_mut::<u8, 4>(dst, row), lo);
                mem::store_u8x4(
                    mem::chunk_mut::<u8, 4>(dst, row + stride),
                    _mm_srli_si128::<4>(lo),
                );
                mem::store_u8x4(mem::chunk_mut::<u8, 4>(dst, row + 2 * stride), hi);
                mem::store_u8x4(
                    mem::chunk_mut::<u8, 4>(dst, row + 3 * stride),
                    _mm_srli_si128::<4>(hi),
                );
            }
            8 => {
                mem::store_u8x8(mem::chunk_mut::<u8, 8>(dst, row), lo);
                mem::store_u8x8(mem::chunk_mut::<u8, 8>(dst, row + stride), hi);
            }
            _ => mem::store_u8x16(
                mem::chunk_mut::<u8, 16>(dst, row),
                _mm_unpacklo_epi64(lo, hi),
            ),
        }
        b = _mm256_add_epi16(b, adim);
        y += rp;
    }
}

#[target_feature(enable = "avx2")]
pub(super) fn ipred_z3_avx2_giris(
    dst: &mut [u8],
    stride: usize,
    edge: Edge<'_>,
    width: usize,
    height: usize,
    angle: usize,
) {
    let is_sm = (angle >> 9) & 1 == 1;
    let enable = (angle >> 10) != 0;
    let base_angle = angle & 511;
    let mut dy = i32::from(DR_INTRA_DERIVATIVE[(270 - base_angle) >> 1]);
    let upsample = enable && get_upsample(width + height, base_angle - 180, is_sm);
    let strength = if enable && !upsample {
        get_filter_strength(width + height, base_angle - 180, is_sm)
    } else {
        0
    };
    let direct = !upsample && strength == 0;

    // Küçük bloklar: süzülmüş/yukarı örneklenmiş sol kenar (≤ 32 bayt) yazmaçta kalır, ters
    // çevirme ve sütun dökümü yerine satırlar doğrudan `vpshufb` ile toplanır
    // ([`z3_yazmac_avx2`]).
    if (width == 4 || width == 8 || width == 16) && width + height <= 32 {
        let wh = width + height;
        let from = width.saturating_sub(height) as isize;
        let kenar = if upsample {
            upsample_edge8_yz(wh, edge, -(wh as isize), from, (wh + 1) as isize)
                .map(|e| (e, 2i16, 2 * wh - 2, dy << 1))
        } else if !direct {
            filter_edge8_yz(
                wh,
                0,
                wh as isize,
                edge,
                -(wh as isize),
                from,
                (wh + 1) as isize,
                strength,
            )
            .map(|e| (e, 1, wh - 1, dy))
        } else {
            let mb = height + width.min(height) - 1;
            pencere32(
                edge.bytes,
                edge.topleft as isize - 1 - mb as isize,
                0,
                0,
                (mb + 1) as isize,
            )
            .map(|e| (e, 1, mb, dy))
        };
        if let Some(((e0, e1), inc, lb, dy)) = kenar {
            match width {
                4 => z3_yazmac_avx2::<4>(dst, stride, e0, e1, height, dy, inc, lb),
                8 => z3_yazmac_avx2::<8>(dst, stride, e0, e1, height, dy, inc, lb),
                _ => z3_yazmac_avx2::<16>(dst, stride, e0, e1, height, dy, inc, lb),
            }
            return;
        }
    }

    let mut rev_buf = [0u8; 256];
    let (base_inc, max_base_y) = if upsample {
        let mut left_out = [0u8; 40];
        upsample_edge8(
            &mut left_out,
            width + height,
            edge,
            -((width + height) as isize),
            width.saturating_sub(height) as isize,
            (width + height + 1) as isize,
        );
        let lb = 2 * (width + height) - 2;
        for b in 0..=lb {
            rev_buf[b] = left_out[lb - b];
        }
        dy <<= 1;
        (2usize, lb)
    } else if !direct {
        let mut left_out = [0u8; 140];
        filter_edge8(
            &mut left_out,
            width + height,
            0,
            (width + height) as isize,
            edge,
            -((width + height) as isize),
            width.saturating_sub(height) as isize,
            (width + height + 1) as isize,
            strength,
        );
        let lb = width + height - 1;
        for b in 0..=lb {
            rev_buf[b] = left_out[lb - b];
        }
        (1usize, lb)
    } else {
        let mb = height + width.min(height) - 1;
        for b in 0..=mb {
            rev_buf[b] = edge.bytes[edge.topleft - 1 - b];
        }
        (1usize, mb)
    };
    let fill = rev_buf[max_base_y];
    let pad_len = height * base_inc + 16;
    rev_buf[max_base_y + 1..max_base_y + 1 + pad_len].fill(fill);

    let shuf_inc1 = _mm_setr_epi8(0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8);
    let shuf256 = _mm256_setr_epi8(
        0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7,
        7, 8,
    );
    let mul512 = _mm_set1_epi16(512);
    let mul512_256 = _mm256_set1_epi16(512);
    let step_dy = dy as usize;

    if width == 4 {
        let mut bases = [0usize; 4];
        let mut wpairs = [_mm_setzero_si128(); 4];
        for k in 0..4 {
            let yp = (k + 1) * step_dy;
            let frac = (yp & 0x3E) as u8;
            bases[k] = (yp >> 6).min(max_base_y);
            wpairs[k] = _mm_set1_epi16(u16::from_le_bytes([64 - frac, frac]) as i16);
        }
        if base_inc == 1 {
            if height == 4 {
                let mut c = [_mm_setzero_si128(); 4];
                for k in 0..4 {
                    let p0 = _mm_shuffle_epi8(
                        mem::load_u8x16(mem::chunk::<u8, 16>(&rev_buf, bases[k])),
                        shuf_inc1,
                    );
                    let r0 = _mm_mulhrs_epi16(_mm_maddubs_epi16(p0, wpairs[k]), mul512);
                    c[k] = _mm_packus_epi16(r0, r0);
                }
                let t0 = _mm_unpacklo_epi8(c[0], c[1]);
                let t1 = _mm_unpacklo_epi8(c[2], c[3]);
                let u0 = _mm_unpacklo_epi16(t0, t1);
                transpose_store_4x4_u8(dst, stride, 0, 0, u0);
            } else {
                for y in (0..height).step_by(8) {
                    let mut c = [_mm_setzero_si128(); 4];
                    for k in 0..4 {
                        let p0 = _mm_shuffle_epi8(
                            mem::load_u8x16(mem::chunk::<u8, 16>(&rev_buf, bases[k] + y)),
                            shuf_inc1,
                        );
                        let r0 = _mm_mulhrs_epi16(_mm_maddubs_epi16(p0, wpairs[k]), mul512);
                        c[k] = _mm_packus_epi16(r0, r0);
                    }
                    let t0 = _mm_unpacklo_epi8(c[0], c[1]);
                    let t1 = _mm_unpacklo_epi8(c[2], c[3]);
                    transpose_store_4x4_u8(dst, stride, y, 0, _mm_unpacklo_epi16(t0, t1));
                    transpose_store_4x4_u8(dst, stride, y + 4, 0, _mm_unpackhi_epi16(t0, t1));
                }
            }
        } else {
            let mut c = [_mm_setzero_si128(); 4];
            for k in 0..4 {
                let p0 = mem::load_u8x16(mem::chunk::<u8, 16>(&rev_buf, bases[k]));
                let r0 = _mm_mulhrs_epi16(_mm_maddubs_epi16(p0, wpairs[k]), mul512);
                c[k] = _mm_packus_epi16(r0, r0);
            }
            let t0 = _mm_unpacklo_epi8(c[0], c[1]);
            let t1 = _mm_unpacklo_epi8(c[2], c[3]);
            transpose_store_4x4_u8(dst, stride, 0, 0, _mm_unpacklo_epi16(t0, t1));
            if height == 8 {
                transpose_store_4x4_u8(dst, stride, 4, 0, _mm_unpackhi_epi16(t0, t1));
            }
        }
        return;
    }

    for x in (0..width).step_by(8) {
        let mut bases = [0usize; 8];
        let mut wpairs128 = [_mm_setzero_si128(); 8];
        let mut wpairs256 = [_mm256_setzero_si256(); 8];
        for k in 0..8 {
            let yp = (x + k + 1) * step_dy;
            let frac = (yp & 0x3E) as u8;
            let w16 = u16::from_le_bytes([64 - frac, frac]) as i16;
            bases[k] = (yp >> 6).min(max_base_y);
            wpairs128[k] = _mm_set1_epi16(w16);
            wpairs256[k] = _mm256_set1_epi16(w16);
        }
        if base_inc == 1 {
            if height == 4 {
                let mut c = [_mm_setzero_si128(); 8];
                for k in 0..8 {
                    let p0 = _mm_shuffle_epi8(
                        mem::load_u8x16(mem::chunk::<u8, 16>(&rev_buf, bases[k])),
                        shuf_inc1,
                    );
                    let r0 = _mm_mulhrs_epi16(_mm_maddubs_epi16(p0, wpairs128[k]), mul512);
                    c[k] = _mm_packus_epi16(r0, r0);
                }
                let t0 = _mm_unpacklo_epi8(c[0], c[1]);
                let t1 = _mm_unpacklo_epi8(c[2], c[3]);
                let t2 = _mm_unpacklo_epi8(c[4], c[5]);
                let t3 = _mm_unpacklo_epi8(c[6], c[7]);
                let u0 = _mm_unpacklo_epi16(t0, t1);
                let u2 = _mm_unpacklo_epi16(t2, t3);
                let v0 = _mm_unpacklo_epi32(u0, u2);
                let v1 = _mm_unpackhi_epi32(u0, u2);
                mem::store_u8x8(mem::chunk_mut::<u8, 8>(dst, x), v0);
                mem::store_u8x8(
                    mem::chunk_mut::<u8, 8>(dst, stride + x),
                    _mm_unpackhi_epi64(v0, v0),
                );
                mem::store_u8x8(mem::chunk_mut::<u8, 8>(dst, 2 * stride + x), v1);
                mem::store_u8x8(
                    mem::chunk_mut::<u8, 8>(dst, 3 * stride + x),
                    _mm_unpackhi_epi64(v1, v1),
                );
            } else if height == 8 {
                let mut c = [_mm_setzero_si128(); 8];
                for k in 0..8 {
                    let p0 = _mm_shuffle_epi8(
                        mem::load_u8x16(mem::chunk::<u8, 16>(&rev_buf, bases[k])),
                        shuf_inc1,
                    );
                    let r0 = _mm_mulhrs_epi16(_mm_maddubs_epi16(p0, wpairs128[k]), mul512);
                    c[k] = _mm_packus_epi16(r0, r0);
                }
                transpose_store_8x8_u8(dst, stride, 0, x, &c);
            } else {
                for y in (0..height).step_by(16) {
                    let mut c_lo = [_mm_setzero_si128(); 8];
                    let mut c_hi = [_mm_setzero_si128(); 8];
                    for k in 0..8 {
                        let s0 =
                            _mm256_permute4x64_epi64::<0x94>(mem::load_u8x32(
                                mem::chunk::<u8, 32>(&rev_buf, bases[k] + y),
                            ));
                        let p0 = _mm256_shuffle_epi8(s0, shuf256);
                        let r0 =
                            _mm256_mulhrs_epi16(_mm256_maddubs_epi16(p0, wpairs256[k]), mul512_256);
                        let packed = _mm256_packus_epi16(r0, r0);
                        c_lo[k] = _mm256_castsi256_si128(packed);
                        c_hi[k] = _mm256_extracti128_si256::<1>(packed);
                    }
                    transpose_store_8x8_u8(dst, stride, y, x, &c_lo);
                    transpose_store_8x8_u8(dst, stride, y + 8, x, &c_hi);
                }
            }
        } else {
            let mut c = [_mm_setzero_si128(); 8];
            for k in 0..8 {
                let p0 = mem::load_u8x16(mem::chunk::<u8, 16>(&rev_buf, bases[k]));
                let r0 = _mm_mulhrs_epi16(_mm_maddubs_epi16(p0, wpairs128[k]), mul512);
                c[k] = _mm_packus_epi16(r0, r0);
            }
            if height == 4 {
                let t0 = _mm_unpacklo_epi8(c[0], c[1]);
                let t1 = _mm_unpacklo_epi8(c[2], c[3]);
                let t2 = _mm_unpacklo_epi8(c[4], c[5]);
                let t3 = _mm_unpacklo_epi8(c[6], c[7]);
                let u0 = _mm_unpacklo_epi16(t0, t1);
                let u2 = _mm_unpacklo_epi16(t2, t3);
                let v0 = _mm_unpacklo_epi32(u0, u2);
                let v1 = _mm_unpackhi_epi32(u0, u2);
                mem::store_u8x8(mem::chunk_mut::<u8, 8>(dst, x), v0);
                mem::store_u8x8(
                    mem::chunk_mut::<u8, 8>(dst, stride + x),
                    _mm_unpackhi_epi64(v0, v0),
                );
                mem::store_u8x8(mem::chunk_mut::<u8, 8>(dst, 2 * stride + x), v1);
                mem::store_u8x8(
                    mem::chunk_mut::<u8, 8>(dst, 3 * stride + x),
                    _mm_unpackhi_epi64(v1, v1),
                );
            } else {
                transpose_store_8x8_u8(dst, stride, 0, x, &c);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 6. CFL_AC (`D01590`, `D01594`, `D01598`) — 128/256-bit AVX2
// ---------------------------------------------------------------------------

#[target_feature(enable = "avx2")]
fn cfl_ac_dc_subtract_avx2(ac: &mut [i16], cw: usize, ch: usize) {
    let total = cw * ch;
    let log2sz = cw.trailing_zeros() + ch.trailing_zeros();
    let ones256 = _mm256_set1_epi16(1);
    let mut sum_v = _mm256_setzero_si256();
    let mut i = 0;
    while i < total {
        let v = mem::load_i16x16(mem::chunk::<i16, 16>(ac, i));
        sum_v = _mm256_add_epi32(sum_v, _mm256_madd_epi16(v, ones256));
        i += 16;
    }
    let lo = _mm256_castsi256_si128(sum_v);
    let hi = _mm256_extracti128_si256::<1>(sum_v);
    let mut sum128 = _mm_add_epi32(lo, hi);
    sum128 = _mm_add_epi32(sum128, _mm_unpackhi_epi64(sum128, _mm_setzero_si128()));
    sum128 = _mm_add_epi32(sum128, _mm_shuffle_epi32::<1>(sum128));
    let mut sum = _mm_cvtsi128_si32(sum128) + ((1i32 << log2sz) >> 1);
    sum >>= log2sz;

    let avg_v = _mm256_set1_epi16(sum as i16);
    let mut j = 0;
    while j < total {
        let v = mem::load_i16x16(mem::chunk::<i16, 16>(ac, j));
        mem::store_i16x16(mem::chunk_mut::<i16, 16>(ac, j), _mm256_sub_epi16(v, avg_v));
        j += 16;
    }
}

#[target_feature(enable = "avx2")]
fn cfl_ac_core_avx2<const SS_HOR: usize, const SS_VER: usize>(
    ac: &mut [i16],
    y_src: &[u8],
    y_stride: usize,
    w_pad: usize,
    h_pad: usize,
    cw: usize,
    ch: usize,
) {
    let visible_w = cw - 4 * w_pad;
    let visible_h = ch - 4 * h_pad;
    let zero128 = _mm_setzero_si128();
    let madd_w128 = if SS_VER == 1 {
        _mm_set1_epi8(2)
    } else {
        _mm_set1_epi8(4)
    };
    let madd_w256 = if SS_VER == 1 {
        _mm256_set1_epi8(2)
    } else {
        _mm256_set1_epi8(4)
    };

    for row in 0..visible_h {
        let luma_row = row << SS_VER;
        let r0_off = luma_row * y_stride;
        let r1_off = (luma_row + 1) * y_stride;
        let ac_row = row * cw;

        let mut x = 0;
        while x + 16 <= visible_w {
            if SS_HOR == 1 {
                let col = x * 2;
                let v0 = mem::load_u8x32(mem::chunk::<u8, 32>(y_src, r0_off + col));
                let s0 = _mm256_maddubs_epi16(v0, madd_w256);
                let res = if SS_VER == 1 {
                    let v1 = mem::load_u8x32(mem::chunk::<u8, 32>(y_src, r1_off + col));
                    _mm256_add_epi16(s0, _mm256_maddubs_epi16(v1, madd_w256))
                } else {
                    s0
                };
                mem::store_i16x16(mem::chunk_mut::<i16, 16>(ac, ac_row + x), res);
            } else {
                let v16 =
                    _mm256_cvtepu8_epi16(mem::load_u8x16(mem::chunk::<u8, 16>(y_src, r0_off + x)));
                let res = _mm256_slli_epi16::<3>(v16);
                mem::store_i16x16(mem::chunk_mut::<i16, 16>(ac, ac_row + x), res);
            }
            x += 16;
        }
        while x + 8 <= visible_w {
            if SS_HOR == 1 {
                let col = x * 2;
                let v0 = mem::load_u8x16(mem::chunk::<u8, 16>(y_src, r0_off + col));
                let s0 = _mm_maddubs_epi16(v0, madd_w128);
                let res = if SS_VER == 1 {
                    let v1 = mem::load_u8x16(mem::chunk::<u8, 16>(y_src, r1_off + col));
                    _mm_add_epi16(s0, _mm_maddubs_epi16(v1, madd_w128))
                } else {
                    s0
                };
                mem::store_i16x8(mem::chunk_mut::<i16, 8>(ac, ac_row + x), res);
            } else {
                let raw8 = u64::from_le_bytes(*mem::chunk::<u8, 8>(y_src, r0_off + x));
                let v16 = _mm_unpacklo_epi8(_mm_cvtsi64_si128(raw8 as i64), zero128);
                let res = _mm_slli_epi16::<3>(v16);
                mem::store_i16x8(mem::chunk_mut::<i16, 8>(ac, ac_row + x), res);
            }
            x += 8;
        }
        if x + 4 <= visible_w {
            if SS_HOR == 1 {
                let col = x * 2;
                let raw0 = u64::from_le_bytes(*mem::chunk::<u8, 8>(y_src, r0_off + col));
                let s0 = _mm_maddubs_epi16(_mm_cvtsi64_si128(raw0 as i64), madd_w128);
                let res = if SS_VER == 1 {
                    let raw1 = u64::from_le_bytes(*mem::chunk::<u8, 8>(y_src, r1_off + col));
                    _mm_add_epi16(
                        s0,
                        _mm_maddubs_epi16(_mm_cvtsi64_si128(raw1 as i64), madd_w128),
                    )
                } else {
                    s0
                };
                let mut tmp = [0i16; 8];
                mem::store_i16x8(&mut tmp, res);
                ac[ac_row + x..ac_row + x + 4].copy_from_slice(&tmp[..4]);
            } else {
                let raw4 = u32::from_le_bytes(*mem::chunk::<u8, 4>(y_src, r0_off + x));
                let v16 = _mm_unpacklo_epi8(_mm_cvtsi32_si128(raw4 as i32), zero128);
                let res = _mm_slli_epi16::<3>(v16);
                let mut tmp = [0i16; 8];
                mem::store_i16x8(&mut tmp, res);
                ac[ac_row + x..ac_row + x + 4].copy_from_slice(&tmp[..4]);
            }
            x += 4;
        }
        if x < cw {
            let fill = ac[ac_row + x - 1];
            while x < cw {
                ac[ac_row + x] = fill;
                x += 1;
            }
        }
    }

    for row in visible_h..ch {
        let src_row = (visible_h - 1) * cw;
        let dst_row = row * cw;
        for col in 0..cw {
            ac[dst_row + col] = ac[src_row + col];
        }
    }

    cfl_ac_dc_subtract_avx2(ac, cw, ch);
}

// ---------------------------------------------------------------------------
// 7. CFL_PRED (`D01602`, `D01606`, `D01610`, `D01614`) — 128/256-bit AVX2
// ---------------------------------------------------------------------------

#[target_feature(enable = "avx2")]
#[inline]
fn cfl_pred_vec8_avx2(
    v_ac: __m128i,
    v_alpha: __m128i,
    v_abs_alpha_shl9: __m128i,
    v_dc: __m128i,
) -> __m128i {
    let sign = _mm_sign_epi16(v_ac, v_alpha);
    let abs_ac = _mm_abs_epi16(v_ac);
    let scaled = _mm_mulhrs_epi16(abs_ac, v_abs_alpha_shl9);
    let signed = _mm_sign_epi16(scaled, sign);
    _mm_add_epi16(signed, v_dc)
}

#[target_feature(enable = "avx2")]
#[inline]
fn cfl_pred_vec16_avx2(
    v_ac: __m256i,
    v_alpha: __m256i,
    v_abs_alpha_shl9: __m256i,
    v_dc: __m256i,
) -> __m256i {
    let sign = _mm256_sign_epi16(v_ac, v_alpha);
    let abs_ac = _mm256_abs_epi16(v_ac);
    let scaled = _mm256_mulhrs_epi16(abs_ac, v_abs_alpha_shl9);
    let signed = _mm256_sign_epi16(scaled, sign);
    _mm256_add_epi16(signed, v_dc)
}

#[target_feature(enable = "avx2")]
fn cfl_pred_core_avx2(
    mode: CflPredMode,
    dst: &mut [u8],
    dst_stride: usize,
    edge: Edge<'_>,
    width: usize,
    height: usize,
    ac: &[i16],
    alpha: i32,
) {
    let dc = match mode {
        CflPredMode::Dc => dc_gen_avx2(edge, width, height) as i16,
        CflPredMode::LeftDc => dc_gen_left_avx2(edge, height) as i16,
        CflPredMode::TopDc => dc_gen_top_avx2(edge, width) as i16,
        CflPredMode::Dc128 => 128,
    };
    if alpha == 0 {
        splat_dc_avx2(dst, dst_stride, width, height, dc as i8);
        return;
    }

    let v_dc128 = _mm_set1_epi16(dc);
    let v_alpha128 = _mm_set1_epi16(alpha as i16);
    let v_abs128 = _mm_slli_epi16::<9>(_mm_abs_epi16(v_alpha128));

    let v_dc256 = _mm256_set1_epi16(dc);
    let v_alpha256 = _mm256_set1_epi16(alpha as i16);
    let v_abs256 = _mm256_slli_epi16::<9>(_mm256_abs_epi16(v_alpha256));

    match width {
        4 => {
            let mut y = 0;
            while y < height {
                let v_ac = mem::load_i16x8(mem::chunk::<i16, 8>(ac, y * 4));
                let res = cfl_pred_vec8_avx2(v_ac, v_alpha128, v_abs128, v_dc128);
                let packed = _mm_packus_epi16(res, res);
                let row1 = _mm_shuffle_epi32::<0x55>(packed);
                mem::store_u8x4(mem::chunk_mut::<u8, 4>(dst, y * dst_stride), packed);
                mem::store_u8x4(mem::chunk_mut::<u8, 4>(dst, (y + 1) * dst_stride), row1);
                y += 2;
            }
        }
        8 => {
            let mut y = 0;
            while y < height {
                let v_ac = mem::load_i16x16(mem::chunk::<i16, 16>(ac, y * 8));
                let res = cfl_pred_vec16_avx2(v_ac, v_alpha256, v_abs256, v_dc256);
                let packed = _mm256_permute4x64_epi64::<0xD8>(_mm256_packus_epi16(res, res));
                let p128 = _mm256_castsi256_si128(packed);
                mem::store_u8x8(mem::chunk_mut::<u8, 8>(dst, y * dst_stride), p128);
                mem::store_u8x8(
                    mem::chunk_mut::<u8, 8>(dst, (y + 1) * dst_stride),
                    _mm_unpackhi_epi64(p128, p128),
                );
                y += 2;
            }
        }
        16 => {
            for y in 0..height {
                let v_ac = mem::load_i16x16(mem::chunk::<i16, 16>(ac, y * 16));
                let res = cfl_pred_vec16_avx2(v_ac, v_alpha256, v_abs256, v_dc256);
                let packed = _mm256_permute4x64_epi64::<0xD8>(_mm256_packus_epi16(res, res));
                mem::store_u8x16(
                    mem::chunk_mut::<u8, 16>(dst, y * dst_stride),
                    _mm256_castsi256_si128(packed),
                );
            }
        }
        32 => {
            for y in 0..height {
                let ac_off = y * 32;
                let r0 = cfl_pred_vec16_avx2(
                    mem::load_i16x16(mem::chunk::<i16, 16>(ac, ac_off)),
                    v_alpha256,
                    v_abs256,
                    v_dc256,
                );
                let r1 = cfl_pred_vec16_avx2(
                    mem::load_i16x16(mem::chunk::<i16, 16>(ac, ac_off + 16)),
                    v_alpha256,
                    v_abs256,
                    v_dc256,
                );
                let packed = _mm256_permute4x64_epi64::<0xD8>(_mm256_packus_epi16(r0, r1));
                mem::store_u8x32(mem::chunk_mut::<u8, 32>(dst, y * dst_stride), packed);
            }
        }
        _ => unreachable!(),
    }
}

// ---------------------------------------------------------------------------
// 8. PAL_PRED (`D01696`) — 128/256-bit `vpshufb`
// ---------------------------------------------------------------------------

#[target_feature(enable = "avx2")]
fn pal_pred_avx2_giris(
    dst: &mut [u8],
    dst_stride: usize,
    pal: &[u8],
    idx: &[u8],
    w: usize,
    h: usize,
) {
    let pal64 = u64::from_le_bytes(*mem::chunk::<u8, 8>(pal, 0));
    let v_pal128 = _mm_cvtsi64_si128(pal64 as i64);
    let v_pal256 = _mm256_set1_epi64x(pal64 as i64);
    let mask_lo128 = _mm_set1_epi8(0x07);
    let mask_lo256 = _mm256_set1_epi8(0x07);

    match w {
        4 => {
            let mut y = 0;
            while y < h {
                let raw8 = u64::from_le_bytes(*mem::chunk::<u8, 8>(idx, y * 2));
                let v_idx = _mm_cvtsi64_si128(raw8 as i64);
                let lo = _mm_and_si128(v_idx, mask_lo128);
                let hi = _mm_and_si128(_mm_srli_epi16::<4>(v_idx), mask_lo128);
                let even = _mm_shuffle_epi8(v_pal128, lo);
                let odd = _mm_shuffle_epi8(v_pal128, hi);
                let out16 = _mm_unpacklo_epi8(even, odd);
                mem::store_u8x4(mem::chunk_mut::<u8, 4>(dst, y * dst_stride), out16);
                mem::store_u8x4(
                    mem::chunk_mut::<u8, 4>(dst, (y + 1) * dst_stride),
                    _mm_shuffle_epi32::<0x55>(out16),
                );
                mem::store_u8x4(
                    mem::chunk_mut::<u8, 4>(dst, (y + 2) * dst_stride),
                    _mm_shuffle_epi32::<0xAA>(out16),
                );
                mem::store_u8x4(
                    mem::chunk_mut::<u8, 4>(dst, (y + 3) * dst_stride),
                    _mm_shuffle_epi32::<0xFF>(out16),
                );
                y += 4;
            }
        }
        8 => {
            let mut y = 0;
            while y < h {
                let raw8 = u64::from_le_bytes(*mem::chunk::<u8, 8>(idx, y * 4));
                let v_idx = _mm_cvtsi64_si128(raw8 as i64);
                let lo = _mm_and_si128(v_idx, mask_lo128);
                let hi = _mm_and_si128(_mm_srli_epi16::<4>(v_idx), mask_lo128);
                let even = _mm_shuffle_epi8(v_pal128, lo);
                let odd = _mm_shuffle_epi8(v_pal128, hi);
                let out16 = _mm_unpacklo_epi8(even, odd);
                mem::store_u8x8(mem::chunk_mut::<u8, 8>(dst, y * dst_stride), out16);
                mem::store_u8x8(
                    mem::chunk_mut::<u8, 8>(dst, (y + 1) * dst_stride),
                    _mm_unpackhi_epi64(out16, out16),
                );
                y += 2;
            }
        }
        16 => {
            let mut y = 0;
            while y < h {
                // 2 satır = 16 idx baytı = 32 piksel
                let v_idx128 = mem::load_u8x16(mem::chunk::<u8, 16>(idx, y * 8));
                let raw0 = u64::from_le_bytes(*mem::chunk::<u8, 8>(idx, y * 8));
                let raw1 = u64::from_le_bytes(*mem::chunk::<u8, 8>(idx, y * 8 + 8));
                let _ = v_idx128;
                for (dy, raw) in [(0, raw0), (1, raw1)] {
                    let v_idx = _mm_cvtsi64_si128(raw as i64);
                    let lo = _mm_and_si128(v_idx, mask_lo128);
                    let hi = _mm_and_si128(_mm_srli_epi16::<4>(v_idx), mask_lo128);
                    let even = _mm_shuffle_epi8(v_pal128, lo);
                    let odd = _mm_shuffle_epi8(v_pal128, hi);
                    mem::store_u8x16(
                        mem::chunk_mut::<u8, 16>(dst, (y + dy) * dst_stride),
                        _mm_unpacklo_epi8(even, odd),
                    );
                }
                y += 2;
            }
        }
        32 => {
            let mut y = 0;
            while y < h {
                // 2 satır = 32 idx baytı = 64 piksel (256-bit `vpshufb`)
                let v_idx = mem::load_u8x32(mem::chunk::<u8, 32>(idx, y * 16));
                let lo = _mm256_and_si256(v_idx, mask_lo256);
                let hi = _mm256_and_si256(_mm256_srli_epi16::<4>(v_idx), mask_lo256);
                let even = _mm256_permute4x64_epi64::<0xD8>(_mm256_shuffle_epi8(v_pal256, lo));
                let odd = _mm256_permute4x64_epi64::<0xD8>(_mm256_shuffle_epi8(v_pal256, hi));
                let row0 = _mm256_unpacklo_epi8(even, odd);
                let row1 = _mm256_unpackhi_epi8(even, odd);
                mem::store_u8x32(mem::chunk_mut::<u8, 32>(dst, y * dst_stride), row0);
                mem::store_u8x32(mem::chunk_mut::<u8, 32>(dst, (y + 1) * dst_stride), row1);
                y += 2;
            }
        }
        64 => {
            for y in 0..h {
                let v_idx = mem::load_u8x32(mem::chunk::<u8, 32>(idx, y * 32));
                let lo = _mm256_and_si256(v_idx, mask_lo256);
                let hi = _mm256_and_si256(_mm256_srli_epi16::<4>(v_idx), mask_lo256);
                let even = _mm256_permute4x64_epi64::<0xD8>(_mm256_shuffle_epi8(v_pal256, lo));
                let odd = _mm256_permute4x64_epi64::<0xD8>(_mm256_shuffle_epi8(v_pal256, hi));
                let p0 = _mm256_unpacklo_epi8(even, odd);
                let p1 = _mm256_unpackhi_epi8(even, odd);
                let row = y * dst_stride;
                mem::store_u8x32(mem::chunk_mut::<u8, 32>(dst, row), p0);
                mem::store_u8x32(mem::chunk_mut::<u8, 32>(dst, row + 32), p1);
            }
        }
        _ => unreachable!(),
    }
}

// ---------------------------------------------------------------------------
// Güvenli giriş sarmalayıcıları (O(1) sözleşme + tek `unsafe` blok)
// ---------------------------------------------------------------------------

macro_rules! avx2_angular_entry {
    ($fn_name:ident, $mode:expr, $call:expr) => {
        fn $fn_name(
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
            // Küçük blok (w ≤ 8) DC/V/H ailesi: sözleşme ve çekirdekten önce güvenli
            // hızlı yol (`dsp::ipred_kucuk`); kapsam dışında hiçbir şey yazmaz.
            if crate::dsp::ipred_kucuk::kucuk_8b(
                $mode,
                dst,
                dst_stride,
                edge,
                width,
                height,
                bit_depth,
                bitdepth_max,
            ) {
                return;
            }
            if !angular_sozlesmesi::<8>(
                $mode,
                dst.len(),
                dst_stride,
                edge,
                width,
                height,
                angle,
                bit_depth,
                bitdepth_max,
            ) {
                angular_skaler_devret::<8>(
                    $mode,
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
                return;
            }
            let call_fn = $call;
            // SAFETY: (1) ISA: bu işlevin adresi yalnız `Avx2Token` ile verilir
            // (`intra_pred_fn`); belirteç AVX2 tespiti + maske izninin kanıtıdır.
            // (2) sınır: `angular_sozlesmesi::<8>` blok boyutunu, `edge` okuma aralığını
            // ve `dst` yazma bölgesini O(1) doğruladı. (3) hizalama/takma ad: tüm SIMD
            // yükleme/saklamalar `mem` içindeki hizasız sabit boyutlu dizi yardımcılarıyla
            // yapılır; `dst` `&mut [u8]` ve `edge.bytes` `&[u8]` ayrık referanslardır.
            unsafe {
                call_fn(
                    dst, dst_stride, edge, width, height, angle, max_width, max_height,
                )
            }
        }
    };
}

#[target_feature(enable = "avx2")]
fn call_dc(
    dst: &mut [u8],
    s: usize,
    e: Edge<'_>,
    w: usize,
    h: usize,
    _a: usize,
    _mw: usize,
    _mh: usize,
) {
    ipred_dc_avx2_giris(dst, s, e, w, h);
}
#[target_feature(enable = "avx2")]
fn call_vert(
    dst: &mut [u8],
    s: usize,
    e: Edge<'_>,
    w: usize,
    h: usize,
    _a: usize,
    _mw: usize,
    _mh: usize,
) {
    ipred_vert_avx2_giris(dst, s, e, w, h);
}
#[target_feature(enable = "avx2")]
fn call_hor(
    dst: &mut [u8],
    s: usize,
    e: Edge<'_>,
    w: usize,
    h: usize,
    _a: usize,
    _mw: usize,
    _mh: usize,
) {
    ipred_hor_avx2_giris(dst, s, e, w, h);
}
#[target_feature(enable = "avx2")]
fn call_left_dc(
    dst: &mut [u8],
    s: usize,
    e: Edge<'_>,
    w: usize,
    h: usize,
    _a: usize,
    _mw: usize,
    _mh: usize,
) {
    ipred_left_dc_avx2_giris(dst, s, e, w, h);
}
#[target_feature(enable = "avx2")]
fn call_top_dc(
    dst: &mut [u8],
    s: usize,
    e: Edge<'_>,
    w: usize,
    h: usize,
    _a: usize,
    _mw: usize,
    _mh: usize,
) {
    ipred_top_dc_avx2_giris(dst, s, e, w, h);
}
#[target_feature(enable = "avx2")]
fn call_dc_128(
    dst: &mut [u8],
    s: usize,
    _e: Edge<'_>,
    w: usize,
    h: usize,
    _a: usize,
    _mw: usize,
    _mh: usize,
) {
    ipred_dc_128_avx2_giris(dst, s, w, h);
}
#[target_feature(enable = "avx2")]
fn call_z1(
    dst: &mut [u8],
    s: usize,
    e: Edge<'_>,
    w: usize,
    h: usize,
    a: usize,
    _mw: usize,
    _mh: usize,
) {
    ipred_z1_avx2_giris(dst, s, e, w, h, a);
}
#[target_feature(enable = "avx2")]
fn call_z2(
    dst: &mut [u8],
    s: usize,
    e: Edge<'_>,
    w: usize,
    h: usize,
    a: usize,
    mw: usize,
    mh: usize,
) {
    ipred_z2_avx2_giris(dst, s, e, w, h, a, mw, mh);
}
#[target_feature(enable = "avx2")]
fn call_z3(
    dst: &mut [u8],
    s: usize,
    e: Edge<'_>,
    w: usize,
    h: usize,
    a: usize,
    _mw: usize,
    _mh: usize,
) {
    ipred_z3_avx2_giris(dst, s, e, w, h, a);
}
#[target_feature(enable = "avx2")]
fn call_smooth(
    dst: &mut [u8],
    s: usize,
    e: Edge<'_>,
    w: usize,
    h: usize,
    _a: usize,
    _mw: usize,
    _mh: usize,
) {
    ipred_smooth_avx2_giris(dst, s, e, w, h);
}
#[target_feature(enable = "avx2")]
fn call_smooth_v(
    dst: &mut [u8],
    s: usize,
    e: Edge<'_>,
    w: usize,
    h: usize,
    _a: usize,
    _mw: usize,
    _mh: usize,
) {
    ipred_smooth_v_avx2_giris(dst, s, e, w, h);
}
#[target_feature(enable = "avx2")]
fn call_smooth_h(
    dst: &mut [u8],
    s: usize,
    e: Edge<'_>,
    w: usize,
    h: usize,
    _a: usize,
    _mw: usize,
    _mh: usize,
) {
    ipred_smooth_h_avx2_giris(dst, s, e, w, h);
}
#[target_feature(enable = "avx2")]
fn call_paeth(
    dst: &mut [u8],
    s: usize,
    e: Edge<'_>,
    w: usize,
    h: usize,
    _a: usize,
    _mw: usize,
    _mh: usize,
) {
    ipred_paeth_avx2_giris(dst, s, e, w, h);
}
#[target_feature(enable = "avx2")]
fn call_filter(
    dst: &mut [u8],
    s: usize,
    e: Edge<'_>,
    w: usize,
    h: usize,
    a: usize,
    _mw: usize,
    _mh: usize,
) {
    ipred_filter_avx2_giris(dst, s, e, w, h, a);
}

avx2_angular_entry!(ipred_dc_avx2, IntraPredMode::Dc, call_dc);
avx2_angular_entry!(ipred_vert_avx2, IntraPredMode::Vert, call_vert);
avx2_angular_entry!(ipred_hor_avx2, IntraPredMode::Hor, call_hor);
avx2_angular_entry!(ipred_left_dc_avx2, IntraPredMode::LeftDc, call_left_dc);
avx2_angular_entry!(ipred_top_dc_avx2, IntraPredMode::TopDc, call_top_dc);
avx2_angular_entry!(ipred_dc_128_avx2, IntraPredMode::Dc128, call_dc_128);
avx2_angular_entry!(ipred_z1_avx2, IntraPredMode::Z1, call_z1);
avx2_angular_entry!(ipred_z2_avx2, IntraPredMode::Z2, call_z2);
avx2_angular_entry!(ipred_z3_avx2, IntraPredMode::Z3, call_z3);
avx2_angular_entry!(ipred_smooth_avx2, IntraPredMode::Smooth, call_smooth);
avx2_angular_entry!(ipred_smooth_v_avx2, IntraPredMode::SmoothV, call_smooth_v);
avx2_angular_entry!(ipred_smooth_h_avx2, IntraPredMode::SmoothH, call_smooth_h);
avx2_angular_entry!(ipred_paeth_avx2, IntraPredMode::Paeth, call_paeth);
avx2_angular_entry!(ipred_filter_avx2, IntraPredMode::Filter, call_filter);

macro_rules! avx2_cfl_ac_entry {
    ($fn_name:ident, $layout:expr, $ss_hor:expr, $ss_ver:expr) => {
        fn $fn_name(
            ac: &mut [i16],
            y: &[u8],
            y_stride: usize,
            w_pad: usize,
            h_pad: usize,
            cw: usize,
            ch: usize,
            bit_depth: BitDepth,
        ) {
            if !cfl_ac_sozlesmesi::<8>(
                $layout,
                ac.len(),
                y.len(),
                y_stride,
                w_pad,
                h_pad,
                cw,
                ch,
                bit_depth,
            ) {
                cfl_ac_skaler_devret::<8>(
                    $layout, ac, y, y_stride, w_pad, h_pad, cw, ch, bit_depth,
                );
                return;
            }
            // SAFETY: (1) ISA: bu işlevin adresi yalnız `Avx2Token` ile verilir
            // (`cfl_ac_fn`); belirteç AVX2 tespiti + maske izninin kanıtıdır.
            // (2) sınır: `cfl_ac_sozlesmesi::<8>` `cw, ch`, `w_pad, h_pad`, `ac.len()`
            // ve `y` luma dilim sınırlarını O(1) doğruladı. (3) hizalama/takma ad: tüm
            // yükleme/saklamalar `mem` içindeki hizasız sabit boyutlu dizi yardımcılarıyla
            // yapılır; `ac` `&mut [i16]` ve `y` `&[u8]` ayrık referanslardır.
            unsafe {
                cfl_ac_core_avx2::<$ss_hor, $ss_ver>(ac, y, y_stride, w_pad, h_pad, cw, ch);
            }
        }
    };
}

avx2_cfl_ac_entry!(cfl_ac_420_avx2, 0, 1, 1);
avx2_cfl_ac_entry!(cfl_ac_422_avx2, 1, 1, 0);
avx2_cfl_ac_entry!(cfl_ac_444_avx2, 2, 0, 0);

macro_rules! avx2_cfl_pred_entry {
    ($fn_name:ident, $mode:expr) => {
        fn $fn_name(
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
            if !cfl_pred_sozlesmesi::<8>(
                $mode,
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
                cfl_pred_skaler_devret::<8>(
                    $mode,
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
                return;
            }
            // SAFETY: (1) ISA: bu işlevin adresi yalnız `Avx2Token` ile verilir
            // (`cfl_pred_fn`); belirteç AVX2 tespiti + maske izninin kanıtıdır.
            // (2) sınır: `cfl_pred_sozlesmesi::<8>` `width, height ∈ 4..=32`,
            // `edge`, `ac` ve `dst` sınırlarını O(1) doğruladı. (3) hizalama/takma ad:
            // tüm yükleme/saklamalar `mem` yardımcılarıyla hizasız yapılır; `dst`,
            // `edge.bytes` ve `ac` ayrık referanslardır.
            unsafe {
                cfl_pred_core_avx2($mode, dst, dst_stride, edge, width, height, ac, alpha);
            }
        }
    };
}

avx2_cfl_pred_entry!(cfl_pred_dc_avx2, CflPredMode::Dc);
avx2_cfl_pred_entry!(cfl_pred_left_dc_avx2, CflPredMode::LeftDc);
avx2_cfl_pred_entry!(cfl_pred_top_dc_avx2, CflPredMode::TopDc);
avx2_cfl_pred_entry!(cfl_pred_dc_128_avx2, CflPredMode::Dc128);

fn pal_pred_avx2(
    dst: &mut [u8],
    dst_stride: usize,
    pal: &[u8],
    idx: &[u8],
    w: usize,
    h: usize,
    bit_depth: BitDepth,
) {
    if !pal_pred_sozlesmesi::<8>(dst.len(), dst_stride, pal.len(), idx.len(), w, h, bit_depth) {
        pal_pred_skaler_devret::<8>(dst, dst_stride, pal, idx, w, h, bit_depth);
        return;
    }
    // SAFETY: (1) ISA: bu işlevin adresi yalnız `Avx2Token` ile verilir
    // (`pal_pred_fn`); belirteç AVX2 tespiti + maske izninin kanıtıdır.
    // (2) sınır: `pal_pred_sozlesmesi::<8>` `w, h ∈ 4..=64`, `pal.len() >= 8`,
    // `idx.len() >= (w*h)/2` ve `dst` sınırlarını O(1) doğruladı. (3) hizalama/takma ad:
    // tüm yükleme/saklamalar `mem` yardımcılarıyla hizasız yapılır; `dst`, `pal`
    // ve `idx` ayrık referanslardır.
    unsafe { pal_pred_avx2_giris(dst, dst_stride, pal, idx, w, h) }
}
