//! 8 bpc intra tahmin (`intra_pred[14]`, `cfl_ac[3]`, `cfl_pred[4]`, `pal_pred`;
//! 22 kayıt) x86_64 SSSE3 çekirdekleri — P45 Adım 2 (Paket A).
//!
//! ## Kaynak eşlemesi (`dav1d` @ `99f3354`, salt-okunur)
//!
//! | Kayıtlar | Yuva | Kaynak |
//! |---|---|---|
//! | `D01621`, `D01626`, `D01632`, `D01637`, `D01642`, `D01648` | `intra_pred[DC/VERT/HOR/LEFT_DC/TOP_DC/DC_128]` | `src/x86/ipred_sse.asm:341-724`, `src/x86/ipred.h:76-81` |
//! | `D01654`, `D01660`, `D01666` | `intra_pred[Z1/Z2/Z3]` | `src/x86/ipred_sse.asm:1174-2240`, `src/x86/ipred.h:82-84` |
//! | `D01671`, `D01676`, `D01682` | `intra_pred[SMOOTH/SMOOTH_V/SMOOTH_H]` | `src/x86/ipred_sse.asm:2598-3230`, `src/x86/ipred.h:85-87` |
//! | `D01688` | `intra_pred[PAETH]` | `src/x86/ipred_sse.asm:2241-2597`, `src/x86/ipred.h:88` |
//! | `D01694` | `intra_pred[FILTER]` | `src/x86/ipred_sse.asm:5219-5414`, `src/x86/ipred.h:89` |
//! | `D01592`, `D01596`, `D01600` | `cfl_ac[420/422/444]` | `src/x86/ipred_sse.asm:3626-4475`, `src/x86/ipred.h:91-93` |
//! | `D01604`, `D01608`, `D01612`, `D01616` | `cfl_pred[DC/LEFT_DC/TOP_DC/DC_128]` | `src/x86/ipred_sse.asm:3231-3625`, `src/x86/ipred.h:95-98` |
//! | `D01700` | `pal_pred` | `src/x86/ipred_sse.asm:5154-5218`, `src/x86/ipred.h:100` |
//!
//! ## Yalıtım ve güvenlik (P34 / GUV-02 / GUV-04)
//!
//! - Bu modülde tüm SIMD işlevleri yalnız `#[target_feature(enable = "ssse3")]`
//!   taşır; SSE4.1+, VEX ve EVEX yönergesi üretilmez (`0` SSE4.1+/VEX/EVEX).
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
    __m128i, _mm_abs_epi16, _mm_add_epi8, _mm_add_epi16, _mm_add_epi32, _mm_alignr_epi8,
    _mm_and_si128, _mm_andnot_si128, _mm_avg_epu16, _mm_cmpeq_epi8, _mm_cmpgt_epi8,
    _mm_cmpgt_epi16, _mm_cvtsi32_si128, _mm_cvtsi64_si128, _mm_cvtsi128_si32, _mm_madd_epi16,
    _mm_maddubs_epi16, _mm_max_epu8, _mm_min_epu8, _mm_mulhrs_epi16, _mm_mullo_epi16, _mm_or_si128,
    _mm_packus_epi16, _mm_sad_epu8, _mm_set1_epi8, _mm_set1_epi16, _mm_setr_epi8, _mm_setr_epi16,
    _mm_setzero_si128, _mm_shuffle_epi8, _mm_shuffle_epi32, _mm_sign_epi16, _mm_slli_epi16,
    _mm_srai_epi16, _mm_srli_epi16, _mm_srli_si128, _mm_sub_epi8, _mm_sub_epi16, _mm_unpackhi_epi8,
    _mm_unpackhi_epi64, _mm_unpacklo_epi8,
};

use crate::cpu::Ssse3Token;
use crate::dsp::ipred::{
    AngularPredFn, CflAcFn, CflPredFn, CflPredMode, Edge, IntraPredMode, PalPredFn,
    angular_skaler_devret, angular_sozlesmesi, cfl_ac_skaler_devret, cfl_ac_sozlesmesi,
    cfl_pred_skaler_devret, cfl_pred_sozlesmesi, pal_pred_skaler_devret, pal_pred_sozlesmesi,
};
use crate::dsp::ipred_tables::{DR_INTRA_DERIVATIVE, FILTER_INTRA_TAPS, SM_WEIGHTS};
use crate::dsp::x86::mem;
use crate::frame::BitDepth;

const TMP_LEN: usize = 257;
const TMP_BASE: isize = 128;

// ---------------------------------------------------------------------------
// Kurucular (`Ssse3Token` kapılı, çalışma zamanında `Token::new` çağrılmaz)
// ---------------------------------------------------------------------------

/// 8 bpc `intra_pred[mode]` SSSE3 yuva işaretçisi (`D01621`..`D01694`).
#[must_use]
pub const fn intra_pred_fn(_token: Ssse3Token, mode: IntraPredMode) -> AngularPredFn {
    match mode {
        IntraPredMode::Dc => ipred_dc_ssse3,
        IntraPredMode::Vert => ipred_vert_ssse3,
        IntraPredMode::Hor => ipred_hor_ssse3,
        IntraPredMode::LeftDc => ipred_left_dc_ssse3,
        IntraPredMode::TopDc => ipred_top_dc_ssse3,
        IntraPredMode::Dc128 => ipred_dc_128_ssse3,
        IntraPredMode::Z1 => ipred_z1_ssse3,
        IntraPredMode::Z2 => ipred_z2_ssse3,
        IntraPredMode::Z3 => ipred_z3_ssse3,
        IntraPredMode::Smooth => ipred_smooth_ssse3,
        IntraPredMode::SmoothV => ipred_smooth_v_ssse3,
        IntraPredMode::SmoothH => ipred_smooth_h_ssse3,
        IntraPredMode::Paeth => ipred_paeth_ssse3,
        IntraPredMode::Filter => ipred_filter_ssse3,
    }
}

/// 8 bpc `cfl_ac[layout]` SSSE3 yuva işaretçisi (`D01592`, `D01596`, `D01600`).
#[must_use]
pub const fn cfl_ac_fn(_token: Ssse3Token, layout: usize) -> Option<CflAcFn> {
    match layout {
        0 => Some(cfl_ac_420_ssse3),
        1 => Some(cfl_ac_422_ssse3),
        2 => Some(cfl_ac_444_ssse3),
        _ => None,
    }
}

/// 8 bpc `cfl_pred[mode]` SSSE3 yuva işaretçisi (`D01604`, `D01608`, `D01612`, `D01616`).
#[must_use]
pub const fn cfl_pred_fn(_token: Ssse3Token, mode: CflPredMode) -> CflPredFn {
    match mode {
        CflPredMode::Dc => cfl_pred_dc_ssse3,
        CflPredMode::LeftDc => cfl_pred_left_dc_ssse3,
        CflPredMode::TopDc => cfl_pred_top_dc_ssse3,
        CflPredMode::Dc128 => cfl_pred_dc_128_ssse3,
    }
}

/// 8 bpc `pal_pred` SSSE3 yuva işaretçisi (`D01700`).
#[must_use]
pub const fn pal_pred_fn(_token: Ssse3Token) -> PalPredFn {
    pal_pred_ssse3
}

// ---------------------------------------------------------------------------
// Ortak yardımcılar (`#[target_feature(enable = "ssse3")]`)
// ---------------------------------------------------------------------------

/// `src[..n]` (`n ∈ {4, 8, 16, 32, 64}`) baytlarının toplamını SSE2 `psadbw` ile hesaplar.
/// Yalnız `src[..n]` baytlarını okur (`OverReadProbe` güvenli).
#[target_feature(enable = "ssse3")]
#[inline]
fn sum_bytes_ssse3(src: &[u8], n: usize) -> u32 {
    let zero = _mm_setzero_si128();
    match n {
        4 => {
            let v = u32::from_le_bytes(*mem::chunk::<u8, 4>(src, 0));
            let m = _mm_cvtsi32_si128(v as i32);
            _mm_cvtsi128_si32(_mm_sad_epu8(m, zero)) as u32
        }
        8 => {
            let v = u64::from_le_bytes(*mem::chunk::<u8, 8>(src, 0));
            let m = _mm_cvtsi64_si128(v as i64);
            _mm_cvtsi128_si32(_mm_sad_epu8(m, zero)) as u32
        }
        16 => {
            let s = _mm_sad_epu8(mem::load_u8x16(mem::chunk::<u8, 16>(src, 0)), zero);
            let s = _mm_add_epi32(s, _mm_unpackhi_epi64(s, zero));
            _mm_cvtsi128_si32(s) as u32
        }
        32 => {
            let s0 = _mm_sad_epu8(mem::load_u8x16(mem::chunk::<u8, 16>(src, 0)), zero);
            let s1 = _mm_sad_epu8(mem::load_u8x16(mem::chunk::<u8, 16>(src, 16)), zero);
            let s = _mm_add_epi32(s0, s1);
            let s = _mm_add_epi32(s, _mm_unpackhi_epi64(s, zero));
            _mm_cvtsi128_si32(s) as u32
        }
        64 => {
            let s0 = _mm_sad_epu8(mem::load_u8x16(mem::chunk::<u8, 16>(src, 0)), zero);
            let s1 = _mm_sad_epu8(mem::load_u8x16(mem::chunk::<u8, 16>(src, 16)), zero);
            let s2 = _mm_sad_epu8(mem::load_u8x16(mem::chunk::<u8, 16>(src, 32)), zero);
            let s3 = _mm_sad_epu8(mem::load_u8x16(mem::chunk::<u8, 16>(src, 48)), zero);
            let s = _mm_add_epi32(_mm_add_epi32(s0, s1), _mm_add_epi32(s2, s3));
            let s = _mm_add_epi32(s, _mm_unpackhi_epi64(s, zero));
            _mm_cvtsi128_si32(s) as u32
        }
        _ => unreachable!(),
    }
}

#[target_feature(enable = "ssse3")]
#[inline]
fn dc_gen_top_ssse3(edge: Edge<'_>, width: usize) -> u32 {
    let top = &edge.bytes[edge.topleft + 1..edge.topleft + 1 + width];
    let sum = sum_bytes_ssse3(top, width) + (width as u32 >> 1);
    sum >> width.trailing_zeros()
}

#[target_feature(enable = "ssse3")]
#[inline]
fn dc_gen_left_ssse3(edge: Edge<'_>, height: usize) -> u32 {
    let left = &edge.bytes[edge.topleft - height..edge.topleft];
    let sum = sum_bytes_ssse3(left, height) + (height as u32 >> 1);
    sum >> height.trailing_zeros()
}

#[target_feature(enable = "ssse3")]
#[inline]
fn dc_gen_ssse3(edge: Edge<'_>, width: usize, height: usize) -> u32 {
    let top = &edge.bytes[edge.topleft + 1..edge.topleft + 1 + width];
    let left = &edge.bytes[edge.topleft - height..edge.topleft];
    let mut dc = sum_bytes_ssse3(top, width)
        + sum_bytes_ssse3(left, height)
        + ((width + height) as u32 >> 1);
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

/// Sabit bir `v` (16×`u8`) vektörünü `dst` tamponunun `width × height` bölgesine yazar.
#[target_feature(enable = "ssse3")]
#[inline]
fn splat_row_ssse3(dst: &mut [u8], stride: usize, width: usize, height: usize, v: __m128i) {
    match width {
        4 => {
            for y in 0..height {
                mem::store_u8x4(mem::chunk_mut::<u8, 4>(dst, y * stride), v);
            }
        }
        8 => {
            for y in 0..height {
                mem::store_u8x8(mem::chunk_mut::<u8, 8>(dst, y * stride), v);
            }
        }
        16 => {
            for y in 0..height {
                mem::store_u8x16(mem::chunk_mut::<u8, 16>(dst, y * stride), v);
            }
        }
        32 => {
            for y in 0..height {
                let row = y * stride;
                mem::store_u8x16(mem::chunk_mut::<u8, 16>(dst, row), v);
                mem::store_u8x16(mem::chunk_mut::<u8, 16>(dst, row + 16), v);
            }
        }
        64 => {
            for y in 0..height {
                let row = y * stride;
                mem::store_u8x16(mem::chunk_mut::<u8, 16>(dst, row), v);
                mem::store_u8x16(mem::chunk_mut::<u8, 16>(dst, row + 16), v);
                mem::store_u8x16(mem::chunk_mut::<u8, 16>(dst, row + 32), v);
                mem::store_u8x16(mem::chunk_mut::<u8, 16>(dst, row + 48), v);
            }
        }
        _ => unreachable!(),
    }
}

// ---------------------------------------------------------------------------
// 1. DC / VERT / HOR / LEFT_DC / TOP_DC / DC_128 (`D01621`..`D01648`)
// ---------------------------------------------------------------------------

#[target_feature(enable = "ssse3")]
fn ipred_dc_ssse3_giris(
    dst: &mut [u8],
    dst_stride: usize,
    edge: Edge<'_>,
    width: usize,
    height: usize,
) {
    let dc = dc_gen_ssse3(edge, width, height) as i8;
    splat_row_ssse3(dst, dst_stride, width, height, _mm_set1_epi8(dc));
}

#[target_feature(enable = "ssse3")]
fn ipred_top_dc_ssse3_giris(
    dst: &mut [u8],
    dst_stride: usize,
    edge: Edge<'_>,
    width: usize,
    height: usize,
) {
    let dc = dc_gen_top_ssse3(edge, width) as i8;
    splat_row_ssse3(dst, dst_stride, width, height, _mm_set1_epi8(dc));
}

#[target_feature(enable = "ssse3")]
fn ipred_left_dc_ssse3_giris(
    dst: &mut [u8],
    dst_stride: usize,
    edge: Edge<'_>,
    width: usize,
    height: usize,
) {
    let dc = dc_gen_left_ssse3(edge, height) as i8;
    splat_row_ssse3(dst, dst_stride, width, height, _mm_set1_epi8(dc));
}

#[target_feature(enable = "ssse3")]
fn ipred_dc_128_ssse3_giris(dst: &mut [u8], dst_stride: usize, width: usize, height: usize) {
    splat_row_ssse3(dst, dst_stride, width, height, _mm_set1_epi8(-128i8));
}

#[target_feature(enable = "ssse3")]
fn ipred_vert_ssse3_giris(
    dst: &mut [u8],
    dst_stride: usize,
    edge: Edge<'_>,
    width: usize,
    height: usize,
) {
    let top = &edge.bytes[edge.topleft + 1..edge.topleft + 1 + width];
    match width {
        4 => {
            let v = _mm_cvtsi32_si128(u32::from_le_bytes(*mem::chunk::<u8, 4>(top, 0)) as i32);
            splat_row_ssse3(dst, dst_stride, 4, height, v);
        }
        8 => {
            let v = _mm_cvtsi64_si128(u64::from_le_bytes(*mem::chunk::<u8, 8>(top, 0)) as i64);
            splat_row_ssse3(dst, dst_stride, 8, height, v);
        }
        16 => {
            let v = mem::load_u8x16(mem::chunk::<u8, 16>(top, 0));
            splat_row_ssse3(dst, dst_stride, 16, height, v);
        }
        32 => {
            let v0 = mem::load_u8x16(mem::chunk::<u8, 16>(top, 0));
            let v1 = mem::load_u8x16(mem::chunk::<u8, 16>(top, 16));
            for y in 0..height {
                let row = y * dst_stride;
                mem::store_u8x16(mem::chunk_mut::<u8, 16>(dst, row), v0);
                mem::store_u8x16(mem::chunk_mut::<u8, 16>(dst, row + 16), v1);
            }
        }
        64 => {
            let v0 = mem::load_u8x16(mem::chunk::<u8, 16>(top, 0));
            let v1 = mem::load_u8x16(mem::chunk::<u8, 16>(top, 16));
            let v2 = mem::load_u8x16(mem::chunk::<u8, 16>(top, 32));
            let v3 = mem::load_u8x16(mem::chunk::<u8, 16>(top, 48));
            for y in 0..height {
                let row = y * dst_stride;
                mem::store_u8x16(mem::chunk_mut::<u8, 16>(dst, row), v0);
                mem::store_u8x16(mem::chunk_mut::<u8, 16>(dst, row + 16), v1);
                mem::store_u8x16(mem::chunk_mut::<u8, 16>(dst, row + 32), v2);
                mem::store_u8x16(mem::chunk_mut::<u8, 16>(dst, row + 48), v3);
            }
        }
        _ => unreachable!(),
    }
}

#[target_feature(enable = "ssse3")]
fn ipred_hor_ssse3_giris(
    dst: &mut [u8],
    dst_stride: usize,
    edge: Edge<'_>,
    width: usize,
    height: usize,
) {
    let left = &edge.bytes[edge.topleft - height..edge.topleft];
    let shuf3 = _mm_set1_epi8(3);
    let shuf2 = _mm_set1_epi8(2);
    let shuf1 = _mm_set1_epi8(1);
    let shuf0 = _mm_set1_epi8(0);
    let mut y = 0;
    while y < height {
        // left[height - 1 - y] = edge[-(y + 1)]
        let chunk4 = u32::from_le_bytes(*mem::chunk::<u8, 4>(left, height - 4 - y));
        let base = _mm_cvtsi32_si128(chunk4 as i32);
        let r0 = _mm_shuffle_epi8(base, shuf3);
        let r1 = _mm_shuffle_epi8(base, shuf2);
        let r2 = _mm_shuffle_epi8(base, shuf1);
        let r3 = _mm_shuffle_epi8(base, shuf0);
        for (dy, rv) in [(0, r0), (1, r1), (2, r2), (3, r3)] {
            let row = (y + dy) * dst_stride;
            match width {
                4 => mem::store_u8x4(mem::chunk_mut::<u8, 4>(dst, row), rv),
                8 => mem::store_u8x8(mem::chunk_mut::<u8, 8>(dst, row), rv),
                16 => mem::store_u8x16(mem::chunk_mut::<u8, 16>(dst, row), rv),
                32 => {
                    mem::store_u8x16(mem::chunk_mut::<u8, 16>(dst, row), rv);
                    mem::store_u8x16(mem::chunk_mut::<u8, 16>(dst, row + 16), rv);
                }
                64 => {
                    mem::store_u8x16(mem::chunk_mut::<u8, 16>(dst, row), rv);
                    mem::store_u8x16(mem::chunk_mut::<u8, 16>(dst, row + 16), rv);
                    mem::store_u8x16(mem::chunk_mut::<u8, 16>(dst, row + 32), rv);
                    mem::store_u8x16(mem::chunk_mut::<u8, 16>(dst, row + 48), rv);
                }
                _ => unreachable!(),
            }
        }
        y += 4;
    }
}

// ---------------------------------------------------------------------------
// 2. PAETH (`D01688`)
// ---------------------------------------------------------------------------

#[target_feature(enable = "ssse3")]
#[inline]
fn paeth_row8_ssse3(
    t16: __m128i,
    ldiff16: __m128i,
    l16: __m128i,
    tl16: __m128i,
    tdiff16: __m128i,
) -> __m128i {
    // base = l + t - tl; tldiff = |tl - base| = |(l - tl) + (t - tl)|
    let t_minus_tl = _mm_sub_epi16(t16, tl16);
    let l_minus_tl = _mm_sub_epi16(l16, tl16);
    let tldiff16 = _mm_abs_epi16(_mm_add_epi16(l_minus_tl, t_minus_tl));
    // Koşul 1: ldiff <= tdiff && ldiff <= tldiff  <=>  !(ldiff > tdiff || ldiff > tldiff)
    let gt_lt = _mm_cmpgt_epi16(ldiff16, tdiff16);
    let gt_ltl = _mm_cmpgt_epi16(ldiff16, tldiff16);
    let not_l_mask = _mm_or_si128(gt_lt, gt_ltl);
    // Koşul 2: tdiff <= tldiff  <=>  !(tdiff > tldiff)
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

#[target_feature(enable = "ssse3")]
fn ipred_paeth_ssse3_giris(
    dst: &mut [u8],
    dst_stride: usize,
    edge: Edge<'_>,
    width: usize,
    height: usize,
) {
    let zero = _mm_setzero_si128();
    let tl = i16::from(edge.bytes[edge.topleft]);
    let tl16 = _mm_set1_epi16(tl);
    let top_slice = &edge.bytes[edge.topleft + 1..edge.topleft + 1 + width];
    let left_slice = &edge.bytes[edge.topleft - height..edge.topleft];

    // Top örneklerini 64 baytlık yığın tamponuna kopyala (16 baytlık güvenli yükleme için)
    let mut top_buf = [0u8; 64];
    top_buf[..width].copy_from_slice(top_slice);

    let mut top16 = [_mm_setzero_si128(); 8];
    let mut ldiff16 = [_mm_setzero_si128(); 8];
    let chunks8 = width.div_ceil(8);
    for c in 0..chunks8 {
        let raw8 = u64::from_le_bytes(*mem::chunk::<u8, 8>(&top_buf, c * 8));
        let t8 = _mm_cvtsi64_si128(raw8 as i64);
        let t16 = _mm_unpacklo_epi8(t8, zero);
        top16[c] = t16;
        ldiff16[c] = _mm_abs_epi16(_mm_sub_epi16(t16, tl16));
    }

    for y in 0..height {
        let l = i16::from(left_slice[height - 1 - y]);
        let l16 = _mm_set1_epi16(l);
        let tdiff16 = _mm_set1_epi16((l - tl).abs());
        let row = y * dst_stride;
        match width {
            4 => {
                let p0 = paeth_row8_ssse3(top16[0], ldiff16[0], l16, tl16, tdiff16);
                let packed = _mm_packus_epi16(p0, p0);
                mem::store_u8x4(mem::chunk_mut::<u8, 4>(dst, row), packed);
            }
            8 => {
                let p0 = paeth_row8_ssse3(top16[0], ldiff16[0], l16, tl16, tdiff16);
                let packed = _mm_packus_epi16(p0, p0);
                mem::store_u8x8(mem::chunk_mut::<u8, 8>(dst, row), packed);
            }
            16 => {
                let p0 = paeth_row8_ssse3(top16[0], ldiff16[0], l16, tl16, tdiff16);
                let p1 = paeth_row8_ssse3(top16[1], ldiff16[1], l16, tl16, tdiff16);
                mem::store_u8x16(mem::chunk_mut::<u8, 16>(dst, row), _mm_packus_epi16(p0, p1));
            }
            32 => {
                for g in 0..2 {
                    let p0 = paeth_row8_ssse3(top16[2 * g], ldiff16[2 * g], l16, tl16, tdiff16);
                    let p1 =
                        paeth_row8_ssse3(top16[2 * g + 1], ldiff16[2 * g + 1], l16, tl16, tdiff16);
                    mem::store_u8x16(
                        mem::chunk_mut::<u8, 16>(dst, row + g * 16),
                        _mm_packus_epi16(p0, p1),
                    );
                }
            }
            64 => {
                for g in 0..4 {
                    let p0 = paeth_row8_ssse3(top16[2 * g], ldiff16[2 * g], l16, tl16, tdiff16);
                    let p1 =
                        paeth_row8_ssse3(top16[2 * g + 1], ldiff16[2 * g + 1], l16, tl16, tdiff16);
                    mem::store_u8x16(
                        mem::chunk_mut::<u8, 16>(dst, row + g * 16),
                        _mm_packus_epi16(p0, p1),
                    );
                }
            }
            _ => unreachable!(),
        }
    }
}

// ---------------------------------------------------------------------------
// 3. SMOOTH / SMOOTH_V / SMOOTH_H (`D01671`, `D01676`, `D01682`)
// ---------------------------------------------------------------------------

/// `wv * top + (256 - wv) * bottom + add` değerini 16-bit işaretsiz şeritlerde hesaplar.
/// Not: `wv ∈ [4, 255]`, `top, bottom ∈ [0, 255]` olduğu için
/// `wv * top + (256 - wv) * bottom <= 256 * 255 = 65280`; `+ 128` veya `+ 255`
/// ile `65535`'i aşmaz (`u16` içinde taşmasızdır).
#[target_feature(enable = "ssse3")]
#[inline]
fn smooth_term8_ssse3(
    a16: __m128i,
    b16: __m128i,
    w16: __m128i,
    inv_w16: __m128i,
    bias16: __m128i,
) -> __m128i {
    // `_mm_mullo_epi16` u16 mod 65536 çarpımı yaptığı için taşmasız u16 toplamı verir.
    let p0 = _mm_mullo_epi16(a16, w16);
    let p1 = _mm_mullo_epi16(b16, inv_w16);
    _mm_add_epi16(_mm_add_epi16(p0, p1), bias16)
}

#[target_feature(enable = "ssse3")]
fn ipred_smooth_v_ssse3_giris(
    dst: &mut [u8],
    dst_stride: usize,
    edge: Edge<'_>,
    width: usize,
    height: usize,
) {
    let zero = _mm_setzero_si128();
    let weights_ver = &SM_WEIGHTS[height..2 * height];
    let bottom = i16::from(edge.bytes[edge.topleft - height]);
    let bottom16 = _mm_set1_epi16(bottom);
    let bias128 = _mm_set1_epi16(128);

    let mut top_buf = [0u8; 64];
    top_buf[..width].copy_from_slice(&edge.bytes[edge.topleft + 1..edge.topleft + 1 + width]);
    let mut top16 = [_mm_setzero_si128(); 8];
    let chunks8 = width.div_ceil(8);
    for c in 0..chunks8 {
        let raw8 = u64::from_le_bytes(*mem::chunk::<u8, 8>(&top_buf, c * 8));
        top16[c] = _mm_unpacklo_epi8(_mm_cvtsi64_si128(raw8 as i64), zero);
    }

    for y in 0..height {
        let wv = i16::from(weights_ver[y]);
        let wv16 = _mm_set1_epi16(wv);
        let inv_wv16 = _mm_set1_epi16(256 - wv);
        let row = y * dst_stride;
        match width {
            4 => {
                let s0 = _mm_srli_epi16::<8>(smooth_term8_ssse3(
                    top16[0], bottom16, wv16, inv_wv16, bias128,
                ));
                mem::store_u8x4(mem::chunk_mut::<u8, 4>(dst, row), _mm_packus_epi16(s0, s0));
            }
            8 => {
                let s0 = _mm_srli_epi16::<8>(smooth_term8_ssse3(
                    top16[0], bottom16, wv16, inv_wv16, bias128,
                ));
                mem::store_u8x8(mem::chunk_mut::<u8, 8>(dst, row), _mm_packus_epi16(s0, s0));
            }
            16 => {
                let s0 = _mm_srli_epi16::<8>(smooth_term8_ssse3(
                    top16[0], bottom16, wv16, inv_wv16, bias128,
                ));
                let s1 = _mm_srli_epi16::<8>(smooth_term8_ssse3(
                    top16[1], bottom16, wv16, inv_wv16, bias128,
                ));
                mem::store_u8x16(mem::chunk_mut::<u8, 16>(dst, row), _mm_packus_epi16(s0, s1));
            }
            32 => {
                for g in 0..2 {
                    let s0 = _mm_srli_epi16::<8>(smooth_term8_ssse3(
                        top16[2 * g],
                        bottom16,
                        wv16,
                        inv_wv16,
                        bias128,
                    ));
                    let s1 = _mm_srli_epi16::<8>(smooth_term8_ssse3(
                        top16[2 * g + 1],
                        bottom16,
                        wv16,
                        inv_wv16,
                        bias128,
                    ));
                    mem::store_u8x16(
                        mem::chunk_mut::<u8, 16>(dst, row + g * 16),
                        _mm_packus_epi16(s0, s1),
                    );
                }
            }
            64 => {
                for g in 0..4 {
                    let s0 = _mm_srli_epi16::<8>(smooth_term8_ssse3(
                        top16[2 * g],
                        bottom16,
                        wv16,
                        inv_wv16,
                        bias128,
                    ));
                    let s1 = _mm_srli_epi16::<8>(smooth_term8_ssse3(
                        top16[2 * g + 1],
                        bottom16,
                        wv16,
                        inv_wv16,
                        bias128,
                    ));
                    mem::store_u8x16(
                        mem::chunk_mut::<u8, 16>(dst, row + g * 16),
                        _mm_packus_epi16(s0, s1),
                    );
                }
            }
            _ => unreachable!(),
        }
    }
}

#[target_feature(enable = "ssse3")]
fn ipred_smooth_h_ssse3_giris(
    dst: &mut [u8],
    dst_stride: usize,
    edge: Edge<'_>,
    width: usize,
    height: usize,
) {
    let zero = _mm_setzero_si128();
    let weights_hor = &SM_WEIGHTS[width..2 * width];
    let right = i16::from(edge.bytes[edge.topleft + width]);
    let right16 = _mm_set1_epi16(right);
    let bias128 = _mm_set1_epi16(128);
    let c256 = _mm_set1_epi16(256);

    let mut wh_buf = [0u8; 64];
    wh_buf[..width].copy_from_slice(weights_hor);
    let mut wh16 = [_mm_setzero_si128(); 8];
    let mut inv_wh16 = [_mm_setzero_si128(); 8];
    let chunks8 = width.div_ceil(8);
    for c in 0..chunks8 {
        let raw8 = u64::from_le_bytes(*mem::chunk::<u8, 8>(&wh_buf, c * 8));
        let w = _mm_unpacklo_epi8(_mm_cvtsi64_si128(raw8 as i64), zero);
        wh16[c] = w;
        inv_wh16[c] = _mm_sub_epi16(c256, w);
    }

    let left_slice = &edge.bytes[edge.topleft - height..edge.topleft];
    for y in 0..height {
        let l16 = _mm_set1_epi16(i16::from(left_slice[height - 1 - y]));
        let row = y * dst_stride;
        match width {
            4 => {
                let s0 = _mm_srli_epi16::<8>(smooth_term8_ssse3(
                    l16,
                    right16,
                    wh16[0],
                    inv_wh16[0],
                    bias128,
                ));
                mem::store_u8x4(mem::chunk_mut::<u8, 4>(dst, row), _mm_packus_epi16(s0, s0));
            }
            8 => {
                let s0 = _mm_srli_epi16::<8>(smooth_term8_ssse3(
                    l16,
                    right16,
                    wh16[0],
                    inv_wh16[0],
                    bias128,
                ));
                mem::store_u8x8(mem::chunk_mut::<u8, 8>(dst, row), _mm_packus_epi16(s0, s0));
            }
            16 => {
                let s0 = _mm_srli_epi16::<8>(smooth_term8_ssse3(
                    l16,
                    right16,
                    wh16[0],
                    inv_wh16[0],
                    bias128,
                ));
                let s1 = _mm_srli_epi16::<8>(smooth_term8_ssse3(
                    l16,
                    right16,
                    wh16[1],
                    inv_wh16[1],
                    bias128,
                ));
                mem::store_u8x16(mem::chunk_mut::<u8, 16>(dst, row), _mm_packus_epi16(s0, s1));
            }
            32 => {
                for g in 0..2 {
                    let s0 = _mm_srli_epi16::<8>(smooth_term8_ssse3(
                        l16,
                        right16,
                        wh16[2 * g],
                        inv_wh16[2 * g],
                        bias128,
                    ));
                    let s1 = _mm_srli_epi16::<8>(smooth_term8_ssse3(
                        l16,
                        right16,
                        wh16[2 * g + 1],
                        inv_wh16[2 * g + 1],
                        bias128,
                    ));
                    mem::store_u8x16(
                        mem::chunk_mut::<u8, 16>(dst, row + g * 16),
                        _mm_packus_epi16(s0, s1),
                    );
                }
            }
            64 => {
                for g in 0..4 {
                    let s0 = _mm_srli_epi16::<8>(smooth_term8_ssse3(
                        l16,
                        right16,
                        wh16[2 * g],
                        inv_wh16[2 * g],
                        bias128,
                    ));
                    let s1 = _mm_srli_epi16::<8>(smooth_term8_ssse3(
                        l16,
                        right16,
                        wh16[2 * g + 1],
                        inv_wh16[2 * g + 1],
                        bias128,
                    ));
                    mem::store_u8x16(
                        mem::chunk_mut::<u8, 16>(dst, row + g * 16),
                        _mm_packus_epi16(s0, s1),
                    );
                }
            }
            _ => unreachable!(),
        }
    }
}

#[target_feature(enable = "ssse3")]
fn ipred_smooth_ssse3_giris(
    dst: &mut [u8],
    dst_stride: usize,
    edge: Edge<'_>,
    width: usize,
    height: usize,
) {
    let zero = _mm_setzero_si128();
    let weights_hor = &SM_WEIGHTS[width..2 * width];
    let weights_ver = &SM_WEIGHTS[height..2 * height];
    let right16 = _mm_set1_epi16(i16::from(edge.bytes[edge.topleft + width]));
    let bottom16 = _mm_set1_epi16(i16::from(edge.bytes[edge.topleft - height]));
    let bias255 = _mm_set1_epi16(255);
    let c256 = _mm_set1_epi16(256);

    let mut top_buf = [0u8; 64];
    top_buf[..width].copy_from_slice(&edge.bytes[edge.topleft + 1..edge.topleft + 1 + width]);
    let mut wh_buf = [0u8; 64];
    wh_buf[..width].copy_from_slice(weights_hor);

    let mut top16 = [_mm_setzero_si128(); 8];
    let mut wh16 = [_mm_setzero_si128(); 8];
    let mut inv_wh16 = [_mm_setzero_si128(); 8];
    let chunks8 = width.div_ceil(8);
    for c in 0..chunks8 {
        let raw_t = u64::from_le_bytes(*mem::chunk::<u8, 8>(&top_buf, c * 8));
        top16[c] = _mm_unpacklo_epi8(_mm_cvtsi64_si128(raw_t as i64), zero);
        let raw_w = u64::from_le_bytes(*mem::chunk::<u8, 8>(&wh_buf, c * 8));
        let w = _mm_unpacklo_epi8(_mm_cvtsi64_si128(raw_w as i64), zero);
        wh16[c] = w;
        inv_wh16[c] = _mm_sub_epi16(c256, w);
    }

    let left_slice = &edge.bytes[edge.topleft - height..edge.topleft];
    for y in 0..height {
        let wv = i16::from(weights_ver[y]);
        let wv16 = _mm_set1_epi16(wv);
        let inv_wv16 = _mm_set1_epi16(256 - wv);
        let l16 = _mm_set1_epi16(i16::from(left_slice[height - 1 - y]));
        let row = y * dst_stride;
        // v_term = wv*top + (256-wv)*bottom + 255; h_term = wh*left + (256-wh)*right
        // pavgw(v_term, h_term) >> 8 == (v_term + h_term + 1) >> 9 == (.. + 256) >> 9
        match width {
            4 => {
                let v = smooth_term8_ssse3(top16[0], bottom16, wv16, inv_wv16, bias255);
                let h = smooth_term8_ssse3(l16, right16, wh16[0], inv_wh16[0], zero);
                let s0 = _mm_srli_epi16::<8>(_mm_avg_epu16(v, h));
                mem::store_u8x4(mem::chunk_mut::<u8, 4>(dst, row), _mm_packus_epi16(s0, s0));
            }
            8 => {
                let v = smooth_term8_ssse3(top16[0], bottom16, wv16, inv_wv16, bias255);
                let h = smooth_term8_ssse3(l16, right16, wh16[0], inv_wh16[0], zero);
                let s0 = _mm_srli_epi16::<8>(_mm_avg_epu16(v, h));
                mem::store_u8x8(mem::chunk_mut::<u8, 8>(dst, row), _mm_packus_epi16(s0, s0));
            }
            16 => {
                let v0 = smooth_term8_ssse3(top16[0], bottom16, wv16, inv_wv16, bias255);
                let h0 = smooth_term8_ssse3(l16, right16, wh16[0], inv_wh16[0], zero);
                let s0 = _mm_srli_epi16::<8>(_mm_avg_epu16(v0, h0));
                let v1 = smooth_term8_ssse3(top16[1], bottom16, wv16, inv_wv16, bias255);
                let h1 = smooth_term8_ssse3(l16, right16, wh16[1], inv_wh16[1], zero);
                let s1 = _mm_srli_epi16::<8>(_mm_avg_epu16(v1, h1));
                mem::store_u8x16(mem::chunk_mut::<u8, 16>(dst, row), _mm_packus_epi16(s0, s1));
            }
            32 => {
                for g in 0..2 {
                    let v0 = smooth_term8_ssse3(top16[2 * g], bottom16, wv16, inv_wv16, bias255);
                    let h0 = smooth_term8_ssse3(l16, right16, wh16[2 * g], inv_wh16[2 * g], zero);
                    let s0 = _mm_srli_epi16::<8>(_mm_avg_epu16(v0, h0));
                    let v1 =
                        smooth_term8_ssse3(top16[2 * g + 1], bottom16, wv16, inv_wv16, bias255);
                    let h1 = smooth_term8_ssse3(
                        l16,
                        right16,
                        wh16[2 * g + 1],
                        inv_wh16[2 * g + 1],
                        zero,
                    );
                    let s1 = _mm_srli_epi16::<8>(_mm_avg_epu16(v1, h1));
                    mem::store_u8x16(
                        mem::chunk_mut::<u8, 16>(dst, row + g * 16),
                        _mm_packus_epi16(s0, s1),
                    );
                }
            }
            64 => {
                for g in 0..4 {
                    let v0 = smooth_term8_ssse3(top16[2 * g], bottom16, wv16, inv_wv16, bias255);
                    let h0 = smooth_term8_ssse3(l16, right16, wh16[2 * g], inv_wh16[2 * g], zero);
                    let s0 = _mm_srli_epi16::<8>(_mm_avg_epu16(v0, h0));
                    let v1 =
                        smooth_term8_ssse3(top16[2 * g + 1], bottom16, wv16, inv_wv16, bias255);
                    let h1 = smooth_term8_ssse3(
                        l16,
                        right16,
                        wh16[2 * g + 1],
                        inv_wh16[2 * g + 1],
                        zero,
                    );
                    let s1 = _mm_srli_epi16::<8>(_mm_avg_epu16(v1, h1));
                    mem::store_u8x16(
                        mem::chunk_mut::<u8, 16>(dst, row + g * 16),
                        _mm_packus_epi16(s0, s1),
                    );
                }
            }
            _ => unreachable!(),
        }
    }
}

// ---------------------------------------------------------------------------
// 4. FILTER_PRED (`D01694`) — `pmaddubsw` 4×2 blok çekirdeği
// ---------------------------------------------------------------------------

#[target_feature(enable = "ssse3")]
fn ipred_filter_ssse3_giris(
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
// 5. Z1 / Z2 / Z3 (`D01654`, `D01660`, `D01666`)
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

use crate::dsp::ipred::{filter_edge_u8, upsample_edge_u8};

/// Kenar dolgu tamponunda `k = 0`ın yeri (`pad[KD + k]`).
const KD: usize = 32;
/// Dolgu tamponu boyu: `k ∈ [-KD, 128 + 18)` ve sağ dolgunun son 16 baytlık saklaması.
const KD_LEN: usize = KD + 176;

/// Kenar girdisinin uçları tekrarlanmış kopyası: `k ∈ [-KD, n_ust)` için
/// `pad[KD + k] = in[clip(k, from, to - 1)]`, `in[k] = edge.bytes[topleft + in_base + k]`.
/// Çağıran `-KD ≤ from ≤ 0 < to ≤ 128` ve `n_ust ≤ 146` sağlar.
#[target_feature(enable = "ssse3")]
#[inline]
fn kenar_dolgu8(
    pad: &mut [u8; KD_LEN],
    edge: Edge<'_>,
    in_base: isize,
    from: isize,
    to: isize,
    n_ust: usize,
) {
    let s0 = (edge.topleft as isize + in_base + from) as usize;
    let len = (to - from) as usize;
    let src = &edge.bytes[s0..s0 + len];
    let d0 = (KD as isize + from) as usize;
    // Sol uç (`k < from`, `from ≤ 0`): `[0, 32)` yeterli; kopya `d0`dan başlayarak üstüne yazar.
    let sol = _mm_set1_epi8(src[0] as i8);
    mem::store_u8x16(mem::chunk_mut::<u8, 16>(pad, 0), sol);
    mem::store_u8x16(mem::chunk_mut::<u8, 16>(pad, 16), sol);
    pad[d0..d0 + len].copy_from_slice(src);
    // Sağ uç (`k ≥ to`).
    let sag = _mm_set1_epi8(src[len - 1] as i8);
    let mut p = d0 + len;
    while p < KD + n_ust {
        mem::store_u8x16(mem::chunk_mut::<u8, 16>(pad, p), sag);
        p += 16;
    }
}

/// 8 bpc kenar süzgeci (dav1d `filter_edge`), SSSE3: girdi uçları tekrarlanmış dolgu tamponuna
/// alınır, beş dokunuş kaydırılmış 16 baytlık yüklemelerle `maddubs` üzerinden süzülür, kopya
/// bölgeleri (`i < lim_from`, `i ≥ lim_to`) maskeyle harmanlanır. 128'den büyük boylar ve olağan
/// dışı aralıklar ortak yola düşer. AVX2 yolu da bunu kullanır.
#[target_feature(enable = "ssse3")]
#[allow(clippy::too_many_arguments)]
fn filter_edge8_dolgu(
    out: &mut [u8],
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
        || sz > 128
        || !(1..=3).contains(&strength)
        || from < -(KD as isize)
        || from > 0
        || to <= 0
        || to > 128
    {
        return filter_edge_u8(out, sz, lim_from, lim_to, edge, in_base, from, to, strength);
    }
    const KERNEL: [[i8; 5]; 3] = [[0, 4, 8, 4, 0], [0, 5, 6, 5, 0], [2, 4, 4, 4, 2]];
    let son_c = (sz - 1) & !15;
    let mut pad = [0u8; KD_LEN];
    kenar_dolgu8(&mut pad, edge, in_base, from, to, son_c + 18);
    let k = KERNEL[strength - 1];
    let w01 = _mm_set1_epi16(i16::from_le_bytes([k[0] as u8, k[1] as u8]));
    let w23 = _mm_set1_epi16(i16::from_le_bytes([k[2] as u8, k[3] as u8]));
    let w4 = _mm_set1_epi16(i16::from(k[4]));
    let z = _mm_setzero_si128();
    let r8 = _mm_set1_epi16(8);
    let copy_end = usize::try_from(lim_from).map_or(0, |v| v.min(sz));
    let filter_end = usize::try_from(lim_to)
        .map_or(0, |v| v.min(sz))
        .max(copy_end);
    // `i ≥ copy_end` ve `i < filter_end` (işaretsiz bayt karşılaştırması; `i, uçlar ≤ 128`).
    let alt = _mm_set1_epi8(copy_end as u8 as i8);
    let ust = _mm_set1_epi8(filter_end as u8 as i8);
    let rampa = _mm_setr_epi8(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
    let mut tmp = [0u8; 128];
    let mut c = 0;
    while c < sz {
        let yk = |d: usize| mem::load_u8x16(mem::chunk::<u8, 16>(&pad, KD + c + d - 2));
        let (p0, p1, p2, p3, p4) = (yk(0), yk(1), yk(2), yk(3), yk(4));
        let topla = |a: __m128i, b: __m128i, e: __m128i| {
            _mm_srli_epi16::<4>(_mm_add_epi16(
                _mm_add_epi16(_mm_maddubs_epi16(a, w01), _mm_maddubs_epi16(b, w23)),
                _mm_add_epi16(_mm_maddubs_epi16(e, w4), r8),
            ))
        };
        let lo = topla(
            _mm_unpacklo_epi8(p0, p1),
            _mm_unpacklo_epi8(p2, p3),
            _mm_unpacklo_epi8(p4, z),
        );
        let hi = topla(
            _mm_unpackhi_epi8(p0, p1),
            _mm_unpackhi_epi8(p2, p3),
            _mm_unpackhi_epi8(p4, z),
        );
        let filt = _mm_packus_epi16(lo, hi);
        let i = _mm_add_epi8(rampa, _mm_set1_epi8(c as u8 as i8));
        let ge_alt = _mm_cmpeq_epi8(_mm_max_epu8(i, alt), i);
        let ge_ust = _mm_cmpeq_epi8(_mm_max_epu8(i, ust), i);
        let m = _mm_andnot_si128(ge_ust, ge_alt);
        mem::store_u8x16(
            mem::chunk_mut::<u8, 16>(&mut tmp, c),
            _mm_or_si128(_mm_and_si128(m, filt), _mm_andnot_si128(m, p2)),
        );
        c += 16;
    }
    out[..sz].copy_from_slice(&tmp[..sz]);
}

/// 8 bpc kenar yukarı örneklemesi (dav1d `upsample_edge`), SSSE3: dolgu tamponundan dört
/// kaydırılmış 16 baytlık yükleme, `maddubs` ile `(9 (b + c) − a − d + 8) >> 4`, `packus` ile
/// kırpma ve özgün örneklerle serpiştirme. `hsz > 16` ortak yola düşer (çağıranlarda yukarı
/// örnekleme yalnız `w + h ≤ 16`). AVX2 yolu da bunu kullanır.
#[target_feature(enable = "ssse3")]
fn upsample_edge8_dolgu(
    out: &mut [u8],
    hsz: usize,
    edge: Edge<'_>,
    in_base: isize,
    from: isize,
    to: isize,
) {
    if hsz == 0 || hsz > 16 || from < -(KD as isize) || from > 0 || to <= 0 || to > 128 {
        return upsample_edge_u8(out, hsz, edge, in_base, from, to);
    }
    let mut pad = [0u8; KD_LEN];
    kenar_dolgu8(&mut pad, edge, in_base, from, to, 18);
    let yk = |d: usize| mem::load_u8x16(mem::chunk::<u8, 16>(&pad, KD + d - 1));
    let (p0, p1, p2, p3) = (yk(0), yk(1), yk(2), yk(3));
    let wa = _mm_set1_epi16(i16::from_le_bytes([(-1i8) as u8, 9]));
    let wb = _mm_set1_epi16(i16::from_le_bytes([9, (-1i8) as u8]));
    let r8 = _mm_set1_epi16(8);
    let f = |a: __m128i, b: __m128i| {
        _mm_srai_epi16::<4>(_mm_add_epi16(
            _mm_add_epi16(_mm_maddubs_epi16(a, wa), _mm_maddubs_epi16(b, wb)),
            r8,
        ))
    };
    let lo = f(_mm_unpacklo_epi8(p0, p1), _mm_unpacklo_epi8(p2, p3));
    let hi = f(_mm_unpackhi_epi8(p0, p1), _mm_unpackhi_epi8(p2, p3));
    let filt = _mm_packus_epi16(lo, hi);
    let mut tmp = [0u8; 32];
    mem::store_u8x16(
        mem::chunk_mut::<u8, 16>(&mut tmp, 0),
        _mm_unpacklo_epi8(p1, filt),
    );
    mem::store_u8x16(
        mem::chunk_mut::<u8, 16>(&mut tmp, 16),
        _mm_unpackhi_epi8(p1, filt),
    );
    out[..2 * hsz - 1].copy_from_slice(&tmp[..2 * hsz - 1]);
}

/// 32 baytlık kenar penceresi yazmaçlarda: `E[m] = in[clip(k0 + m, from, to − 1)]`,
/// `m ∈ [0, 32)`; `in[k] = edge.bytes[base + k]`. Kaynak tek seferde iki 16 baytlık yüklemeyle
/// (`clip(k0)`'dan) okunur, uçlardaki tekrar `pshufb` dizinleriyle kurulur (bellekte dolgu
/// tamponu ve değişken boylu kopya yok). Pencere kaynağın sonunu aşarsa `None`.
/// Çağıran `-32 ≤ from ≤ 0 < to ≤ 128` ve `-2 ≤ k0 ≤ 126` sağlar.
#[target_feature(enable = "ssse3")]
#[inline]
pub(super) fn pencere32(
    bytes: &[u8],
    base: isize,
    k0: isize,
    from: isize,
    to: isize,
) -> Option<(__m128i, __m128i)> {
    let w = k0.max(from).min(to - 1);
    let s = usize::try_from(base + w).ok()?;
    if s.checked_add(32)? > bytes.len() {
        return None;
    }
    let v0 = mem::load_u8x16(mem::chunk::<u8, 16>(bytes, s));
    let v1 = mem::load_u8x16(mem::chunk::<u8, 16>(bytes, s + 16));
    if k0 >= from && k0 + 31 < to {
        return Some((v0, v1));
    }
    // Dizinler 64 kaymalı işaretsiz baytta kesilir: `k0 + m − w ∈ [−2, 141]`.
    let kay = (k0 - w + 64) as u8 as i8;
    let alt = _mm_set1_epi8((from - w + 64).max(0) as u8 as i8);
    let ust = _mm_set1_epi8((to - 1 - w + 64) as u8 as i8);
    let k64 = _mm_set1_epi8(64);
    let on5 = _mm_set1_epi8(15);
    let rampa = _mm_setr_epi8(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
    let topla = |ek: i8| {
        let r = _mm_add_epi8(rampa, _mm_set1_epi8(kay.wrapping_add(ek)));
        let idx = _mm_sub_epi8(_mm_min_epu8(_mm_max_epu8(r, alt), ust), k64);
        // `idx ∈ [0, 32)`: alt yarı `v0`dan, üst yarı `v1`den (bit 7 = sıfırla).
        let ust_yari = _mm_cmpgt_epi8(idx, on5);
        _mm_or_si128(
            _mm_shuffle_epi8(v0, _mm_or_si128(idx, ust_yari)),
            _mm_shuffle_epi8(
                v1,
                _mm_or_si128(idx, _mm_andnot_si128(ust_yari, _mm_set1_epi8(-128))),
            ),
        )
    };
    Some((topla(0), topla(16)))
}

/// [`filter_edge8`] ve [`filter_edge8_yz`]'nin ortak 16 çıktılık bloğu: süzgeç
/// katsayıları ve kopya/süzgeç sınırları.
#[derive(Clone, Copy)]
struct FiltreKur {
    w01: __m128i,
    w23: __m128i,
    w4: __m128i,
    alt: __m128i,
    ust: __m128i,
}

impl FiltreKur {
    #[target_feature(enable = "ssse3")]
    #[inline]
    fn yeni(sz: usize, lim_from: isize, lim_to: isize, strength: usize) -> Self {
        const KERNEL: [[i8; 5]; 3] = [[0, 4, 8, 4, 0], [0, 5, 6, 5, 0], [2, 4, 4, 4, 2]];
        let k = KERNEL[strength - 1];
        let copy_end = usize::try_from(lim_from).map_or(0, |v| v.min(sz));
        let filter_end = usize::try_from(lim_to)
            .map_or(0, |v| v.min(sz))
            .max(copy_end);
        FiltreKur {
            w01: _mm_set1_epi16(i16::from_le_bytes([k[0] as u8, k[1] as u8])),
            w23: _mm_set1_epi16(i16::from_le_bytes([k[2] as u8, k[3] as u8])),
            w4: _mm_set1_epi16(i16::from(k[4])),
            alt: _mm_set1_epi8(copy_end as u8 as i8),
            ust: _mm_set1_epi8(filter_end as u8 as i8),
        }
    }

    /// Çıktı `[c, c + 16)`: `(e0, e1)` = `[c − 2, c + 30)` penceresi ([`pencere32`]); beş
    /// dokunuş `palignr` kaydırmalarıdır, kopya bölgeleri (`i < lim_from`, `i ≥ lim_to`)
    /// maskeyle harmanlanır.
    #[target_feature(enable = "ssse3")]
    #[inline]
    fn blok(&self, e0: __m128i, e1: __m128i, c: usize) -> __m128i {
        let z = _mm_setzero_si128();
        let r8 = _mm_set1_epi16(8);
        let (p0, p1, p2, p3, p4) = (
            e0,
            _mm_alignr_epi8::<1>(e1, e0),
            _mm_alignr_epi8::<2>(e1, e0),
            _mm_alignr_epi8::<3>(e1, e0),
            _mm_alignr_epi8::<4>(e1, e0),
        );
        let topla = |a: __m128i, b: __m128i, e: __m128i| {
            _mm_srli_epi16::<4>(_mm_add_epi16(
                _mm_add_epi16(
                    _mm_maddubs_epi16(a, self.w01),
                    _mm_maddubs_epi16(b, self.w23),
                ),
                _mm_add_epi16(_mm_maddubs_epi16(e, self.w4), r8),
            ))
        };
        let lo = topla(
            _mm_unpacklo_epi8(p0, p1),
            _mm_unpacklo_epi8(p2, p3),
            _mm_unpacklo_epi8(p4, z),
        );
        let hi = topla(
            _mm_unpackhi_epi8(p0, p1),
            _mm_unpackhi_epi8(p2, p3),
            _mm_unpackhi_epi8(p4, z),
        );
        let filt = _mm_packus_epi16(lo, hi);
        let rampa = _mm_setr_epi8(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
        let i = _mm_add_epi8(rampa, _mm_set1_epi8(c as u8 as i8));
        let ge_alt = _mm_cmpeq_epi8(_mm_max_epu8(i, self.alt), i);
        let ge_ust = _mm_cmpeq_epi8(_mm_max_epu8(i, self.ust), i);
        let m = _mm_andnot_si128(ge_ust, ge_alt);
        _mm_or_si128(_mm_and_si128(m, filt), _mm_andnot_si128(m, p2))
    }
}

/// Kenar süzgeci girdisi ortak SIMD yolunun sınırları içinde mi.
#[inline]
fn filtre_girdi_uygun(sz: usize, strength: usize, from: isize, to: isize) -> bool {
    sz != 0
        && sz <= 128
        && (1..=3).contains(&strength)
        && from >= -(KD as isize)
        && from <= 0
        && to > 0
        && to <= 128
}

/// 8 bpc kenar süzgeci (dav1d `filter_edge`), SSSE3: her 16 çıktılık blok için `[c − 2, c + 30)`
/// penceresi yazmaçta kurulur ([`pencere32`]), süzgeç [`FiltreKur::blok`]. Pencere kaynağın
/// sonunu aşarsa dolgulu yol, 128'den büyük boylar ve olağan dışı aralıklar ortak yol. AVX2
/// yolu da bunu kullanır.
#[target_feature(enable = "ssse3")]
#[allow(clippy::too_many_arguments)]
pub(super) fn filter_edge8(
    out: &mut [u8],
    sz: usize,
    lim_from: isize,
    lim_to: isize,
    edge: Edge<'_>,
    in_base: isize,
    from: isize,
    to: isize,
    strength: usize,
) {
    if !filtre_girdi_uygun(sz, strength, from, to) {
        return filter_edge_u8(out, sz, lim_from, lim_to, edge, in_base, from, to, strength);
    }
    let base = edge.topleft as isize + in_base;
    let son_c = (sz - 1) & !15;
    // Pencere başlangıcı `c` ile artar: son bloğun penceresi sığıyorsa hepsi sığar.
    let w_son = (son_c as isize - 2).max(from).min(to - 1);
    if usize::try_from(base + w_son).map_or(true, |s| s + 32 > edge.bytes.len()) {
        return filter_edge8_dolgu(out, sz, lim_from, lim_to, edge, in_base, from, to, strength);
    }
    let kur = FiltreKur::yeni(sz, lim_from, lim_to, strength);
    // Bloklar doğrudan `out`'a (ara tampon ve değişken boylu kopya yok; son blok yazmaçtan
    // parça parça yazılır). Dolgulu yola düşülürse o yol `out[..sz]`'nin tamamını yeniden
    // yazar; önceden yazılmış bloklar sonucu etkilemez.
    let mut c = 0;
    while c < sz {
        let Some((e0, e1)) = pencere32(edge.bytes, base, c as isize - 2, from, to) else {
            return filter_edge8_dolgu(
                out, sz, lim_from, lim_to, edge, in_base, from, to, strength,
            );
        };
        yaz_kismi(out, c, kur.blok(e0, e1, c), (sz - c).min(16));
        c += 16;
    }
}

/// `v`'nin ilk `n ≤ 16` baytını `out[at..at + n]`'e yazar; bellek üzerinden ara kopya yok
/// (8/4/2/1 baytlık saklamalar, sabit kaydırmalar).
#[target_feature(enable = "ssse3")]
#[inline]
pub(super) fn yaz_kismi(out: &mut [u8], at: usize, v: __m128i, n: usize) {
    debug_assert!(n <= 16);
    if n == 16 {
        mem::store_u8x16(mem::chunk_mut::<u8, 16>(out, at), v);
        return;
    }
    let (mut at, mut v) = (at, v);
    if n & 8 != 0 {
        mem::store_u8x8(mem::chunk_mut::<u8, 8>(out, at), v);
        v = _mm_srli_si128::<8>(v);
        at += 8;
    }
    if n & 4 != 0 {
        mem::store_u8x4(mem::chunk_mut::<u8, 4>(out, at), v);
        v = _mm_srli_si128::<4>(v);
        at += 4;
    }
    if n & 2 != 0 {
        let x = _mm_cvtsi128_si32(v) as u16;
        out[at..at + 2].copy_from_slice(&x.to_le_bytes());
        v = _mm_srli_si128::<2>(v);
        at += 2;
    }
    if n & 1 != 0 {
        out[at] = _mm_cvtsi128_si32(v) as u8;
    }
}

/// [`filter_edge8`]'in `sz ≤ 32` yazmaç çıktılı eşi: `(out[0..16), out[16..32))`; `sz`'den
/// sonraki baytlar tanımsızdır (çağıran dizinleri `sz − 1`'e keser). Girdi ortak yola ya da
/// dolgulu yola düşecekse `None`: çağıran bellek yolunu kullanır.
#[target_feature(enable = "ssse3")]
#[inline]
#[allow(clippy::too_many_arguments)]
pub(super) fn filter_edge8_yz(
    sz: usize,
    lim_from: isize,
    lim_to: isize,
    edge: Edge<'_>,
    in_base: isize,
    from: isize,
    to: isize,
    strength: usize,
) -> Option<(__m128i, __m128i)> {
    if sz > 32 || !filtre_girdi_uygun(sz, strength, from, to) {
        return None;
    }
    let base = edge.topleft as isize + in_base;
    let kur = FiltreKur::yeni(sz, lim_from, lim_to, strength);
    let (e0, e1) = pencere32(edge.bytes, base, -2, from, to)?;
    let o0 = kur.blok(e0, e1, 0);
    let o1 = if sz > 16 {
        let (e0, e1) = pencere32(edge.bytes, base, 14, from, to)?;
        kur.blok(e0, e1, 16)
    } else {
        o0
    };
    Some((o0, o1))
}

/// 8 bpc kenar yukarı örneklemesi (dav1d `upsample_edge`), SSSE3: `[−1, 31)` penceresi
/// yazmaçta kurulur ([`pencere32`]), çekirdek [`upsample_edge8_yz`]. Pencere sığmazsa dolgulu
/// yol; `hsz > 16` ortak yol. AVX2 yolu da bunu kullanır.
#[target_feature(enable = "ssse3")]
pub(super) fn upsample_edge8(
    out: &mut [u8],
    hsz: usize,
    edge: Edge<'_>,
    in_base: isize,
    from: isize,
    to: isize,
) {
    if hsz == 0 || hsz > 16 || from < -(KD as isize) || from > 0 || to <= 0 || to > 128 {
        return upsample_edge_u8(out, hsz, edge, in_base, from, to);
    }
    let Some((o0, o1)) = upsample_edge8_yz(hsz, edge, in_base, from, to) else {
        return upsample_edge8_dolgu(out, hsz, edge, in_base, from, to);
    };
    let n = 2 * hsz - 1;
    yaz_kismi(out, 0, o0, n.min(16));
    if n > 16 {
        yaz_kismi(out, 16, o1, n - 16);
    }
}

/// [`upsample_edge8`]'in yazmaç çıktılı çekirdeği: `(out[0..16), out[16..32))`, geçerli
/// uzunluk `2·hsz − 1`. Dört dokunuş `palignr` kaydırmalarıdır; `maddubs` ile
/// `(9 (b + c) − a − d + 8) >> 4`, `packus` ile kırpma ve özgün örneklerle serpiştirme.
/// Girdi olağan dışıysa ya da pencere sığmazsa `None`.
#[target_feature(enable = "ssse3")]
#[inline]
pub(super) fn upsample_edge8_yz(
    hsz: usize,
    edge: Edge<'_>,
    in_base: isize,
    from: isize,
    to: isize,
) -> Option<(__m128i, __m128i)> {
    if hsz == 0 || hsz > 16 || from < -(KD as isize) || from > 0 || to <= 0 || to > 128 {
        return None;
    }
    let base = edge.topleft as isize + in_base;
    let (e0, e1) = pencere32(edge.bytes, base, -1, from, to)?;
    let (p0, p1, p2, p3) = (
        e0,
        _mm_alignr_epi8::<1>(e1, e0),
        _mm_alignr_epi8::<2>(e1, e0),
        _mm_alignr_epi8::<3>(e1, e0),
    );
    let wa = _mm_set1_epi16(i16::from_le_bytes([(-1i8) as u8, 9]));
    let wb = _mm_set1_epi16(i16::from_le_bytes([9, (-1i8) as u8]));
    let r8 = _mm_set1_epi16(8);
    let f = |a: __m128i, b: __m128i| {
        _mm_srai_epi16::<4>(_mm_add_epi16(
            _mm_add_epi16(_mm_maddubs_epi16(a, wa), _mm_maddubs_epi16(b, wb)),
            r8,
        ))
    };
    let lo = f(_mm_unpacklo_epi8(p0, p1), _mm_unpacklo_epi8(p2, p3));
    let hi = f(_mm_unpackhi_epi8(p0, p1), _mm_unpackhi_epi8(p2, p3));
    let filt = _mm_packus_epi16(lo, hi);
    Some((_mm_unpacklo_epi8(p1, filt), _mm_unpackhi_epi8(p1, filt)))
}

/// Z1: `buf[0..=max_base_x]` hazırlandıktan sonra `max_base_x` sonrasını
/// `buf[max_base_x]` ile doldurursak, `base >= max_base_x` taşma durumunda
/// `(fill * (64 - frac) + fill * frac + 32) >> 6 == fill` olduğu için tüm satır
/// dallanmasız `pmaddubsw` + `pmulhrsw` ile hesaplanır!
#[target_feature(enable = "ssse3")]
fn ipred_z1_ssse3_giris(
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
    let mut buf = [0u8; 256];
    let upsample = enable && get_upsample(width + height, 90 - base_angle, is_sm);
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

    // b0_b1 çiftlerini pshufb ile seçmek için maske:
    // base_inc == 1: [0,1, 1,2, 2,3, 3,4, 4,5, 5,6, 6,7, 7,8]
    // base_inc == 2: [0,1, 2,3, 4,5, 6,7, 8,9, 10,11, 12,13, 14,15] (shuf bile gerekmez!)
    let shuf_inc1 = _mm_setr_epi8(0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8);
    let mul512 = _mm_set1_epi16(512);
    let mut xpos = dx;
    for y in 0..height {
        let frac = (xpos & 0x3E) as i8;
        let wpair = _mm_set1_epi16(u16::from_le_bytes([(64 - frac) as u8, frac as u8]) as i16);
        let base = ((xpos >> 6) as usize).min(max_base_x);
        let row = y * stride;
        if base_inc == 1 {
            match width {
                4 => {
                    let s0 = mem::load_u8x16(mem::chunk::<u8, 16>(&buf, base));
                    let pairs = _mm_shuffle_epi8(s0, shuf_inc1);
                    let prod = _mm_mulhrs_epi16(_mm_maddubs_epi16(pairs, wpair), mul512);
                    mem::store_u8x4(
                        mem::chunk_mut::<u8, 4>(dst, row),
                        _mm_packus_epi16(prod, prod),
                    );
                }
                8 => {
                    let s0 = mem::load_u8x16(mem::chunk::<u8, 16>(&buf, base));
                    let pairs = _mm_shuffle_epi8(s0, shuf_inc1);
                    let prod = _mm_mulhrs_epi16(_mm_maddubs_epi16(pairs, wpair), mul512);
                    mem::store_u8x8(
                        mem::chunk_mut::<u8, 8>(dst, row),
                        _mm_packus_epi16(prod, prod),
                    );
                }
                16 => {
                    let b0 = base;
                    let b1 = (base + 8).min(max_base_x);
                    let p0 = _mm_shuffle_epi8(
                        mem::load_u8x16(mem::chunk::<u8, 16>(&buf, b0)),
                        shuf_inc1,
                    );
                    let p1 = _mm_shuffle_epi8(
                        mem::load_u8x16(mem::chunk::<u8, 16>(&buf, b1)),
                        shuf_inc1,
                    );
                    let r0 = _mm_mulhrs_epi16(_mm_maddubs_epi16(p0, wpair), mul512);
                    let r1 = _mm_mulhrs_epi16(_mm_maddubs_epi16(p1, wpair), mul512);
                    mem::store_u8x16(mem::chunk_mut::<u8, 16>(dst, row), _mm_packus_epi16(r0, r1));
                }
                32 => {
                    for g in 0..2 {
                        let b0 = (base + g * 16).min(max_base_x);
                        let b1 = (base + g * 16 + 8).min(max_base_x);
                        let p0 = _mm_shuffle_epi8(
                            mem::load_u8x16(mem::chunk::<u8, 16>(&buf, b0)),
                            shuf_inc1,
                        );
                        let p1 = _mm_shuffle_epi8(
                            mem::load_u8x16(mem::chunk::<u8, 16>(&buf, b1)),
                            shuf_inc1,
                        );
                        let r0 = _mm_mulhrs_epi16(_mm_maddubs_epi16(p0, wpair), mul512);
                        let r1 = _mm_mulhrs_epi16(_mm_maddubs_epi16(p1, wpair), mul512);
                        mem::store_u8x16(
                            mem::chunk_mut::<u8, 16>(dst, row + g * 16),
                            _mm_packus_epi16(r0, r1),
                        );
                    }
                }
                64 => {
                    for g in 0..4 {
                        let b0 = (base + g * 16).min(max_base_x);
                        let b1 = (base + g * 16 + 8).min(max_base_x);
                        let p0 = _mm_shuffle_epi8(
                            mem::load_u8x16(mem::chunk::<u8, 16>(&buf, b0)),
                            shuf_inc1,
                        );
                        let p1 = _mm_shuffle_epi8(
                            mem::load_u8x16(mem::chunk::<u8, 16>(&buf, b1)),
                            shuf_inc1,
                        );
                        let r0 = _mm_mulhrs_epi16(_mm_maddubs_epi16(p0, wpair), mul512);
                        let r1 = _mm_mulhrs_epi16(_mm_maddubs_epi16(p1, wpair), mul512);
                        mem::store_u8x16(
                            mem::chunk_mut::<u8, 16>(dst, row + g * 16),
                            _mm_packus_epi16(r0, r1),
                        );
                    }
                }
                _ => unreachable!(),
            }
        } else {
            // base_inc == 2: yalnız width + height <= 16 iken etkin (width ∈ {4, 8})
            match width {
                4 => {
                    let p0 = mem::load_u8x16(mem::chunk::<u8, 16>(&buf, base));
                    let r0 = _mm_mulhrs_epi16(_mm_maddubs_epi16(p0, wpair), mul512);
                    mem::store_u8x4(mem::chunk_mut::<u8, 4>(dst, row), _mm_packus_epi16(r0, r0));
                }
                8 => {
                    let p0 = mem::load_u8x16(mem::chunk::<u8, 16>(&buf, base));
                    let r0 = _mm_mulhrs_epi16(_mm_maddubs_epi16(p0, wpair), mul512);
                    mem::store_u8x8(mem::chunk_mut::<u8, 8>(dst, row), _mm_packus_epi16(r0, r0));
                }
                _ => unreachable!(),
            }
        }
        xpos += dx;
    }
}

/// 8 bpc z2'nin 4×4 karosu (16 bpc `ipred16_ssse3::z2_karo4`'ün bayt karşılığı; dav1d
/// `ipred_z2` w4/w8 yöntemi): `y0..y0 + 4` satırları × `x0..x0 + 4` sütunları birlikte. Üst
/// katkı satır başına tek 8 baytlık yükleme + `pshufb` (sıfır genişletmeli `[a0..a3 | b0..b3]`
/// kelimeleri); sol katkı sütun başına tek 8 baytlık yükleme + `pshufb` ve 4×4 kelime devriği.
/// Ara değer `a + mulhrs(b − a, f << 9)` = `(a·(64 − f) + b·f + 32) >> 6` (skaler gövdeyle aynı).
/// Şerit `(r, c)` `taban_x(r) + c·inc ≥ 0` ise üstten, değilse soldan; karonun tamamı üstten ya da
/// soldan ise öbür yol atlanır. Kullanılan şeritlerin yüklemeleri her zaman tamponun içindedir
/// (üst: `taban_x ≥ −3·inc`; sol: `li0 ∈ [taban − 2h − 2, taban + 6]`), kullanılmayanların
/// dizinleri kırpılır. Argümanlar: `xpos` satır `y0`'ın `xpos`'u, `inc` 1/2 (üst yukarı
/// örnekleme), `ys` 1/2 (sol yukarı örnekleme), `sol` = `taban − 1 − ul`.
macro_rules! z2_karo4_8 {
    ($dst:expr, $ds:expr, $buf:expr, $taban:expr, $y0:expr, $x0:expr, $xpos:expr, $dx:expr,
     $dy:expr, $inc:expr, $ys:expr, $sol:expr) => {{
        use core::arch::x86_64 as x;
        let dst: &mut [u8] = &mut *$dst;
        let (ds, buf, taban): (usize, &[u8], isize) = ($ds, $buf, $taban);
        let (y0, x0, xpos, dx, dy): (usize, usize, isize, isize, isize) =
            ($y0, $x0, $xpos, $dx, $dy);
        let (inc, ys, sol): (isize, isize, isize) = ($inc, $ys, $sol);
        let son = buf.len() as isize - 8;
        // `buf[s..s + 8]` alt yarıya, maskeyle kelimelere (`-128` → 0).
        macro_rules! yukle8 {
            ($s:expr, $m:expr) => {
                x::_mm_shuffle_epi8(
                    x::_mm_cvtsi64_si128(i64::from_le_bytes(*mem::chunk::<u8, 8>(
                        buf,
                        ($s).clamp(0, son) as usize,
                    ))),
                    $m,
                )
            };
        }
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
                x::_mm_setr_epi8(0, -128, 1, -128, 2, -128, 3, -128, 1, -128, 2, -128, 3, -128, 4, -128)
            } else {
                x::_mm_setr_epi8(0, -128, 2, -128, 4, -128, 6, -128, 1, -128, 3, -128, 5, -128, 7, -128)
            };
            let s0 = yukle8!(taban + bx[0], m);
            let s1 = yukle8!(taban + bx[1], m);
            let s2 = yukle8!(taban + bx[2], m);
            let s3 = yukle8!(taban + bx[3], m);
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
            // `buf[li0 − 7..=li0]`: `a_r = buf[li0 − r·ys]`, `b_r = buf[li0 − r·ys − 1]`.
            let m = if ys == 1 {
                x::_mm_setr_epi8(7, -128, 6, -128, 5, -128, 4, -128, 6, -128, 5, -128, 4, -128, 3, -128)
            } else {
                x::_mm_setr_epi8(7, -128, 5, -128, 3, -128, 1, -128, 6, -128, 4, -128, 2, -128, 0, -128)
            };
            let yoff = y0 as isize * ys;
            let li = [0isize, 1, 2, 3].map(|c| sol - ((-(x0 as isize + c + 1) * dy) >> 6) - yoff - 7);
            let p0 = yukle8!(li[0], m);
            let p1 = yukle8!(li[1], m);
            let p2 = yukle8!(li[2], m);
            let p3 = yukle8!(li[3], m);
            // Sütun düzeni → satır düzeni (4×4 kelime devriği, `a` ve `b` yarıları birlikte).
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
        // Bayta (değerler 0..255): `[r0 c0..c3, r1 …, r2 …, r3 …]`.
        let v = x::_mm_packus_epi16(o01, o23);
        let r0 = y0 * ds + x0;
        mem::store_u8x4(mem::chunk_mut(dst, r0), v);
        mem::store_u8x4(mem::chunk_mut(dst, r0 + ds), x::_mm_srli_si128::<4>(v));
        mem::store_u8x4(mem::chunk_mut(dst, r0 + 2 * ds), x::_mm_srli_si128::<8>(v));
        mem::store_u8x4(mem::chunk_mut(dst, r0 + 3 * ds), x::_mm_srli_si128::<12>(v));
    }};
}

/// [`z2_genis`]te bir sütun grubunun en çok kayan pencere sayısı: dizin aralığı `h ≤ 64`, pencere
/// başına 15 çift.
const Z2_PENCERE: usize = 5;

/// [`z2_genis`]: sekiz sütunluk grubun sol kenar okuma düzeni. Satırdan bağımsızdır; satır
/// ilerledikçe yalnız pencerenin adresi bir bayt aşağı kayar.
#[derive(Clone, Copy)]
struct Z2SolGrup {
    /// Sütun başına `(64 − f, f)` ağırlık çiftleri.
    agirlik: __m128i,
    /// Pencere başına çift dizinleri (`(i, i − 1)`; pencere dışı sütun `0x80`).
    maske: [__m128i; Z2_PENCERE],
    /// Kullanılan pencere sayısı (0: grup hiçbir satırda sol kenardan okumaz).
    n: usize,
    /// İlk pencerenin `TMP_BASE − y`ye göre başlangıcı.
    bas: isize,
}

impl Z2SolGrup {
    /// `x0 .. x0 + 8` sütunları. `x` sütununun satır konumu `64·y − dy·(x + 1)`dir: kesri satırdan
    /// bağımsız, tam kısmı `y − c(x)` (`c = ⌈dy·(x + 1) / 64⌉`). Sol kenar örneği
    /// `buf[TMP_BASE − 1 − y + c]` ve bir altıdır; `c > h` olan sütun hiçbir satırda sol kenardan
    /// okumaz (`dx·dy ≤ 64²`).
    #[inline]
    #[target_feature(enable = "ssse3")]
    fn yeni(x0: usize, dy: usize, height: usize) -> Self {
        let c0 = (dy * (x0 + 1)).div_ceil(64);
        let mut g = Self {
            agirlik: _mm_setzero_si128(),
            maske: [_mm_setzero_si128(); Z2_PENCERE],
            n: 0,
            bas: c0 as isize - 2,
        };
        if c0 > height {
            return g;
        }
        let son = (dy * (x0 + 8)).div_ceil(64).min(height);
        g.n = (son - c0) / 15 + 1;
        // `dy·(x + 1) ≤ 1023 · 64`: işaretsiz 16 bite sığar, `+ 63` de taşmaz.
        let t = _mm_add_epi16(
            _mm_set1_epi16((dy * x0) as u16 as i16),
            _mm_mullo_epi16(
                _mm_set1_epi16(dy as i16),
                _mm_setr_epi16(1, 2, 3, 4, 5, 6, 7, 8),
            ),
        );
        let f = _mm_and_si128(_mm_sub_epi16(_mm_setzero_si128(), t), _mm_set1_epi16(0x3e));
        g.agirlik = _mm_or_si128(_mm_sub_epi16(_mm_set1_epi16(64), f), _mm_slli_epi16::<8>(f));
        let c = _mm_srli_epi16::<6>(_mm_add_epi16(t, _mm_set1_epi16(63)));
        let gecerli = _mm_cmpgt_epi16(_mm_set1_epi16(height as i16 + 1), c);
        let mut k = _mm_sub_epi16(c, _mm_set1_epi16(c0 as i16 - 1));
        for m in g.maske.iter_mut().take(g.n) {
            let ic = _mm_and_si128(
                gecerli,
                _mm_and_si128(
                    _mm_cmpgt_epi16(k, _mm_setzero_si128()),
                    _mm_cmpgt_epi16(_mm_set1_epi16(16), k),
                ),
            );
            let cift = _mm_or_si128(k, _mm_slli_epi16::<8>(_mm_sub_epi16(k, _mm_set1_epi16(1))));
            *m = _mm_or_si128(
                _mm_and_si128(ic, cift),
                _mm_andnot_si128(ic, _mm_set1_epi8(-128)),
            );
            k = _mm_sub_epi16(k, _mm_set1_epi16(15));
        }
        g
    }

    /// `y` satırının sekiz sol kenar tahmini (16 bit şeritlerde).
    #[inline]
    #[target_feature(enable = "ssse3")]
    fn satir(&self, buf: &[u8; TMP_LEN + 64], y: usize) -> __m128i {
        let p = (TMP_BASE + self.bas) as usize - y;
        let mut cift =
            _mm_shuffle_epi8(mem::load_u8x16(mem::chunk::<u8, 16>(buf, p)), self.maske[0]);
        for k in 1..self.n {
            cift = _mm_or_si128(
                cift,
                _mm_shuffle_epi8(
                    mem::load_u8x16(mem::chunk::<u8, 16>(buf, p + 15 * k)),
                    self.maske[k],
                ),
            );
        }
        _mm_mulhrs_epi16(_mm_maddubs_epi16(cift, self.agirlik), _mm_set1_epi16(512))
    }
}

/// z2'nin geniş blok gövdesi (`w ≥ 16`; `W = 8` ile `8×32`). Bu boylarda kenar yukarı örneklenmez
/// (`w + h > 16`). `buf`: köşe `TMP_BASE`de, üst kenar yukarısında, sol kenar aşağısında.
///
/// Sol kenar çiftlerinin dizini satırla yalnız öteleme kadar değişir: çift dizinleri ve ağırlıklar
/// sütun grubu başına bir kez kurulur, satır başına bir (dik açıda birkaç) yükleme ve bayt
/// karıştırma yeter. `W` sütunluk şeritte satırlar üç aralığa ayrılır: tümü üst kenardan, karışık,
/// tümü sol kenardan.
#[inline]
#[target_feature(enable = "ssse3")]
pub(super) fn z2_genis<const W: usize>(
    dst: &mut [u8],
    stride: usize,
    buf: &[u8; TMP_LEN + 64],
    width: usize,
    height: usize,
    dx: usize,
    dy: usize,
) {
    let mul512 = _mm_set1_epi16(512);
    let rampa = _mm_setr_epi8(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
    let sakla = |dst: &mut [u8], at: usize, v: __m128i| {
        if W == 8 {
            mem::store_u8x8(mem::chunk_mut::<u8, 8>(dst, at), v);
        } else {
            mem::store_u8x16(mem::chunk_mut::<u8, 16>(dst, at), v);
        }
    };
    let ust = |xpos: isize, x0: usize| -> __m128i {
        let f = (xpos & 0x3e) as u8;
        let ag = _mm_set1_epi16(i16::from_le_bytes([64 - f, f]));
        let at = (TMP_BASE + (xpos >> 6)) as usize + x0;
        let a = mem::load_u8x16(mem::chunk::<u8, 16>(buf, at));
        let b = mem::load_u8x16(mem::chunk::<u8, 16>(buf, at + 1));
        let lo = _mm_mulhrs_epi16(_mm_maddubs_epi16(_mm_unpacklo_epi8(a, b), ag), mul512);
        let hi = if W == 8 {
            lo
        } else {
            _mm_mulhrs_epi16(_mm_maddubs_epi16(_mm_unpackhi_epi8(a, b), ag), mul512)
        };
        _mm_packus_epi16(lo, hi)
    };
    // İlk `n` sütunun tümünü sol kenardan okuyan ilk satır: `x` sütunu ancak
    // `dx·(y + 1) > 64·(x + 1)` iken soldan okur.
    let ilk = |n: usize| ((64 * n) / dx).min(height);
    for x0 in (0..width).step_by(W) {
        let (karisik, sol) = (ilk(x0 + 1), ilk(x0 + W));
        for y in 0..karisik {
            let v = ust(64 - (dx * (y + 1)) as isize, x0);
            sakla(dst, y * stride + x0, v);
        }
        if karisik == height {
            continue;
        }
        let g0 = Z2SolGrup::yeni(x0, dy, height);
        let g1 = if W == 8 {
            g0
        } else {
            Z2SolGrup::yeni(x0 + 8, dy, height)
        };
        let sol_satir = |y: usize| -> __m128i {
            let lo = g0.satir(buf, y);
            _mm_packus_epi16(lo, if W == 8 { lo } else { g1.satir(buf, y) })
        };
        for y in karisik..sol {
            let xpos = 64 - (dx * (y + 1)) as isize;
            let n = -((xpos >> 6) + x0 as isize);
            let m = _mm_cmpgt_epi8(_mm_set1_epi8(n as i8), rampa);
            let v = _mm_or_si128(
                _mm_and_si128(m, sol_satir(y)),
                _mm_andnot_si128(m, ust(xpos, x0)),
            );
            sakla(dst, y * stride + x0, v);
        }
        for y in sol..height {
            sakla(dst, y * stride + x0, sol_satir(y));
        }
    }
}

#[target_feature(enable = "ssse3")]
fn ipred_z2_ssse3_giris(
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

    let base_inc_x = 1 + isize::from(upsample_above);
    let left = base - (1 + isize::from(upsample_left));
    let xpos = ((1 + isize::from(upsample_above)) << 6) - dx as isize;
    if width <= 8 {
        // w ∈ {4, 8} (h 4'ün katı): 4×4 karolar, dört satır birlikte ([`z2_karo4_8`]).
        let ys = 1 + isize::from(upsample_left);
        let mut xp = xpos;
        for y0 in (0..height).step_by(4) {
            let mut x0 = 0;
            while x0 < width {
                z2_karo4_8!(
                    dst,
                    stride,
                    &buf,
                    base,
                    y0,
                    x0,
                    xp,
                    dx as isize,
                    dy as isize,
                    base_inc_x,
                    ys,
                    left
                );
                x0 += 4;
            }
            xp -= 4 * dx as isize;
        }
        return;
    }
    z2_genis::<16>(dst, stride, &buf, width, height, dx as usize, dy as usize);
}

/// Z3: Sol kenar ters sırada (`rev_buf[k] = left_edge[-(1 + k)]`) düzleştirilip
/// `max_base_y` sonrası `fill` ile doldurulur, ardından sütunlar `pmaddubsw` + `pmulhrsw`
/// ile 4/8 piksel olarak hesaplanır.
#[target_feature(enable = "ssse3")]
fn ipred_z3_ssse3_giris(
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
    let mut left_out = [0u8; TMP_LEN];
    let upsample = enable && get_upsample(width + height, base_angle - 180, is_sm);
    let strength = if enable && !upsample {
        get_filter_strength(width + height, base_angle - 180, is_sm)
    } else {
        0
    };
    let direct = !upsample && strength == 0;

    // `rev_buf[base]` = `left[-(1 + base)]`, `rev_buf[base + 1]` = `left[-(2 + base)]`
    let mut rev_buf = [0u8; 512];
    let (base_inc, max_base_y) = if upsample {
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
    rev_buf[max_base_y + 1..].fill(fill);

    // `col_buf[x * 64 + y]` içine her `x` sütununu SIMD ile üret, sonra `dst` satırlarına yaz
    let shuf_inc1 = _mm_setr_epi8(0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8);
    let mul512 = _mm_set1_epi16(512);
    let mut col_buf = [[0u8; 64]; 64];
    let mut ypos = dy as usize;
    for x in 0..width {
        let frac = (ypos & 0x3E) as i8;
        let wpair = _mm_set1_epi16(u16::from_le_bytes([(64 - frac) as u8, frac as u8]) as i16);
        let base = (ypos >> 6).min(max_base_y);
        if base_inc == 1 {
            let mut y = 0;
            while y + 8 <= height {
                let b0 = (base + y).min(max_base_y);
                let p0 = _mm_shuffle_epi8(
                    mem::load_u8x16(mem::chunk::<u8, 16>(&rev_buf, b0)),
                    shuf_inc1,
                );
                let r0 = _mm_mulhrs_epi16(_mm_maddubs_epi16(p0, wpair), mul512);
                mem::store_u8x8(
                    mem::chunk_mut::<u8, 8>(&mut col_buf[x], y),
                    _mm_packus_epi16(r0, r0),
                );
                y += 8;
            }
            if height == 4 {
                let p0 = _mm_shuffle_epi8(
                    mem::load_u8x16(mem::chunk::<u8, 16>(&rev_buf, base)),
                    shuf_inc1,
                );
                let r0 = _mm_mulhrs_epi16(_mm_maddubs_epi16(p0, wpair), mul512);
                mem::store_u8x4(
                    mem::chunk_mut::<u8, 4>(&mut col_buf[x], 0),
                    _mm_packus_epi16(r0, r0),
                );
            }
        } else {
            // base_inc == 2 (height ∈ {4, 8})
            let p0 = mem::load_u8x16(mem::chunk::<u8, 16>(&rev_buf, base));
            let r0 = _mm_mulhrs_epi16(_mm_maddubs_epi16(p0, wpair), mul512);
            if height == 4 {
                mem::store_u8x4(
                    mem::chunk_mut::<u8, 4>(&mut col_buf[x], 0),
                    _mm_packus_epi16(r0, r0),
                );
            } else {
                mem::store_u8x8(
                    mem::chunk_mut::<u8, 8>(&mut col_buf[x], 0),
                    _mm_packus_epi16(r0, r0),
                );
            }
        }
        ypos += dy as usize;
    }

    for y in 0..height {
        let row = y * stride;
        for x in 0..width {
            dst[row + x] = col_buf[x][y];
        }
    }
}

// ---------------------------------------------------------------------------
// 6. CFL_AC (`D01592`, `D01596`, `D01600`)
// ---------------------------------------------------------------------------

#[target_feature(enable = "ssse3")]
fn cfl_ac_dc_subtract_ssse3(ac: &mut [i16], cw: usize, ch: usize) {
    let total = cw * ch;
    let log2sz = cw.trailing_zeros() + ch.trailing_zeros();
    let ones16 = _mm_set1_epi16(1);
    let mut sum_v = _mm_setzero_si128();
    let mut i = 0;
    while i < total {
        let v = mem::load_i16x8(mem::chunk::<i16, 8>(ac, i));
        sum_v = _mm_add_epi32(sum_v, _mm_madd_epi16(v, ones16));
        i += 8;
    }
    sum_v = _mm_add_epi32(sum_v, _mm_unpackhi_epi64(sum_v, _mm_setzero_si128()));
    sum_v = _mm_add_epi32(sum_v, _mm_shuffle_epi32::<1>(sum_v));
    let mut sum = _mm_cvtsi128_si32(sum_v) + ((1i32 << log2sz) >> 1);
    sum >>= log2sz;

    let avg_v = _mm_set1_epi16(sum as i16);
    let mut j = 0;
    while j < total {
        let v = mem::load_i16x8(mem::chunk::<i16, 8>(ac, j));
        mem::store_i16x8(mem::chunk_mut::<i16, 8>(ac, j), _mm_sub_epi16(v, avg_v));
        j += 8;
    }
}

#[target_feature(enable = "ssse3")]
fn cfl_ac_core_ssse3<const SS_HOR: usize, const SS_VER: usize>(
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
    let zero = _mm_setzero_si128();
    let madd_w = if SS_VER == 1 {
        _mm_set1_epi8(2)
    } else {
        _mm_set1_epi8(4)
    };

    for row in 0..visible_h {
        let luma_row = row << SS_VER;
        let r0_off = luma_row * y_stride;
        let r1_off = (luma_row + 1) * y_stride;
        let ac_row = row * cw;

        let mut x = 0;
        while x + 8 <= visible_w {
            if SS_HOR == 1 {
                let col = x * 2;
                let v0 = mem::load_u8x16(mem::chunk::<u8, 16>(y_src, r0_off + col));
                let s0 = _mm_maddubs_epi16(v0, madd_w);
                let res = if SS_VER == 1 {
                    let v1 = mem::load_u8x16(mem::chunk::<u8, 16>(y_src, r1_off + col));
                    _mm_add_epi16(s0, _mm_maddubs_epi16(v1, madd_w))
                } else {
                    s0
                };
                mem::store_i16x8(mem::chunk_mut::<i16, 8>(ac, ac_row + x), res);
            } else {
                // 4:4:4 (SS_HOR == 0, SS_VER == 0): 8 luma baytını oku, << 3
                let raw8 = u64::from_le_bytes(*mem::chunk::<u8, 8>(y_src, r0_off + x));
                let v16 = _mm_unpacklo_epi8(_mm_cvtsi64_si128(raw8 as i64), zero);
                let res = _mm_slli_epi16::<3>(v16);
                mem::store_i16x8(mem::chunk_mut::<i16, 8>(ac, ac_row + x), res);
            }
            x += 8;
        }
        if x + 4 <= visible_w {
            if SS_HOR == 1 {
                let col = x * 2;
                let raw0 = u64::from_le_bytes(*mem::chunk::<u8, 8>(y_src, r0_off + col));
                let s0 = _mm_maddubs_epi16(_mm_cvtsi64_si128(raw0 as i64), madd_w);
                let res = if SS_VER == 1 {
                    let raw1 = u64::from_le_bytes(*mem::chunk::<u8, 8>(y_src, r1_off + col));
                    _mm_add_epi16(
                        s0,
                        _mm_maddubs_epi16(_mm_cvtsi64_si128(raw1 as i64), madd_w),
                    )
                } else {
                    s0
                };
                let mut tmp = [0i16; 8];
                mem::store_i16x8(&mut tmp, res);
                ac[ac_row + x..ac_row + x + 4].copy_from_slice(&tmp[..4]);
            } else {
                let raw4 = u32::from_le_bytes(*mem::chunk::<u8, 4>(y_src, r0_off + x));
                let v16 = _mm_unpacklo_epi8(_mm_cvtsi32_si128(raw4 as i32), zero);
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
        for x in 0..cw {
            ac[dst_row + x] = ac[src_row + x];
        }
    }

    cfl_ac_dc_subtract_ssse3(ac, cw, ch);
}

// ---------------------------------------------------------------------------
// 7. CFL_PRED (`D01604`, `D01608`, `D01612`, `D01616`)
// ---------------------------------------------------------------------------

#[target_feature(enable = "ssse3")]
#[inline]
fn cfl_pred_vec8_ssse3(
    v_ac: __m128i,
    v_alpha: __m128i,
    v_abs_alpha_shl9: __m128i,
    v_dc: __m128i,
) -> __m128i {
    // dav1d `ipred_cfl_ssse3` (`src/x86/ipred_sse.asm:3590-3596`):
    // psignw sign, ac, alpha -> pabsw abs_ac, ac -> pmulhrsw scaled, abs_ac, |alpha|<<9
    // -> psignw signed, scaled, sign -> paddw res, signed, dc
    let sign = _mm_sign_epi16(v_ac, v_alpha);
    let abs_ac = _mm_abs_epi16(v_ac);
    let scaled = _mm_mulhrs_epi16(abs_ac, v_abs_alpha_shl9);
    let signed = _mm_sign_epi16(scaled, sign);
    _mm_add_epi16(signed, v_dc)
}

#[target_feature(enable = "ssse3")]
fn cfl_pred_core_ssse3(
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
        CflPredMode::Dc => dc_gen_ssse3(edge, width, height) as i16,
        CflPredMode::LeftDc => dc_gen_left_ssse3(edge, height) as i16,
        CflPredMode::TopDc => dc_gen_top_ssse3(edge, width) as i16,
        CflPredMode::Dc128 => 128,
    };
    if alpha == 0 {
        splat_row_ssse3(dst, dst_stride, width, height, _mm_set1_epi8(dc as i8));
        return;
    }

    let v_dc = _mm_set1_epi16(dc);
    let v_alpha = _mm_set1_epi16(alpha as i16);
    let v_abs_alpha_shl9 = _mm_slli_epi16::<9>(_mm_abs_epi16(v_alpha));

    match width {
        4 => {
            let mut y = 0;
            while y < height {
                // 2 satırı (2 × 4 = 8 i16) tek 128-bit vektörde işle
                let v_ac = mem::load_i16x8(mem::chunk::<i16, 8>(ac, y * 4));
                let res = cfl_pred_vec8_ssse3(v_ac, v_alpha, v_abs_alpha_shl9, v_dc);
                let packed = _mm_packus_epi16(res, res);
                let row1 = _mm_shuffle_epi32::<0x55>(packed);
                mem::store_u8x4(mem::chunk_mut::<u8, 4>(dst, y * dst_stride), packed);
                mem::store_u8x4(mem::chunk_mut::<u8, 4>(dst, (y + 1) * dst_stride), row1);
                y += 2;
            }
        }
        8 => {
            for y in 0..height {
                let v_ac = mem::load_i16x8(mem::chunk::<i16, 8>(ac, y * 8));
                let res = cfl_pred_vec8_ssse3(v_ac, v_alpha, v_abs_alpha_shl9, v_dc);
                mem::store_u8x8(
                    mem::chunk_mut::<u8, 8>(dst, y * dst_stride),
                    _mm_packus_epi16(res, res),
                );
            }
        }
        16 => {
            for y in 0..height {
                let ac_off = y * 16;
                let r0 = cfl_pred_vec8_ssse3(
                    mem::load_i16x8(mem::chunk::<i16, 8>(ac, ac_off)),
                    v_alpha,
                    v_abs_alpha_shl9,
                    v_dc,
                );
                let r1 = cfl_pred_vec8_ssse3(
                    mem::load_i16x8(mem::chunk::<i16, 8>(ac, ac_off + 8)),
                    v_alpha,
                    v_abs_alpha_shl9,
                    v_dc,
                );
                mem::store_u8x16(
                    mem::chunk_mut::<u8, 16>(dst, y * dst_stride),
                    _mm_packus_epi16(r0, r1),
                );
            }
        }
        32 => {
            for y in 0..height {
                let ac_off = y * 32;
                let row = y * dst_stride;
                for g in 0..2 {
                    let r0 = cfl_pred_vec8_ssse3(
                        mem::load_i16x8(mem::chunk::<i16, 8>(ac, ac_off + g * 16)),
                        v_alpha,
                        v_abs_alpha_shl9,
                        v_dc,
                    );
                    let r1 = cfl_pred_vec8_ssse3(
                        mem::load_i16x8(mem::chunk::<i16, 8>(ac, ac_off + g * 16 + 8)),
                        v_alpha,
                        v_abs_alpha_shl9,
                        v_dc,
                    );
                    mem::store_u8x16(
                        mem::chunk_mut::<u8, 16>(dst, row + g * 16),
                        _mm_packus_epi16(r0, r1),
                    );
                }
            }
        }
        _ => unreachable!(),
    }
}

// ---------------------------------------------------------------------------
// 8. PAL_PRED (`D01700`) — `pshufb` 8-renk palet açma
// ---------------------------------------------------------------------------

#[target_feature(enable = "ssse3")]
fn pal_pred_ssse3_giris(
    dst: &mut [u8],
    dst_stride: usize,
    pal: &[u8],
    idx: &[u8],
    w: usize,
    h: usize,
) {
    let pal64 = u64::from_le_bytes(*mem::chunk::<u8, 8>(pal, 0));
    let v_pal = _mm_cvtsi64_si128(pal64 as i64);
    let mask_lo = _mm_set1_epi8(0x07);

    match w {
        4 => {
            let mut y = 0;
            while y < h {
                // 4 satır = 8 idx baytı = 16 piksel
                let raw8 = u64::from_le_bytes(*mem::chunk::<u8, 8>(idx, y * 2));
                let v_idx = _mm_cvtsi64_si128(raw8 as i64);
                let lo = _mm_and_si128(v_idx, mask_lo);
                let hi = _mm_and_si128(_mm_srli_epi16::<4>(v_idx), mask_lo);
                let even = _mm_shuffle_epi8(v_pal, lo);
                let odd = _mm_shuffle_epi8(v_pal, hi);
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
                // 2 satır = 8 idx baytı = 16 piksel
                let raw8 = u64::from_le_bytes(*mem::chunk::<u8, 8>(idx, y * 4));
                let v_idx = _mm_cvtsi64_si128(raw8 as i64);
                let lo = _mm_and_si128(v_idx, mask_lo);
                let hi = _mm_and_si128(_mm_srli_epi16::<4>(v_idx), mask_lo);
                let even = _mm_shuffle_epi8(v_pal, lo);
                let odd = _mm_shuffle_epi8(v_pal, hi);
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
            for y in 0..h {
                let raw8 = u64::from_le_bytes(*mem::chunk::<u8, 8>(idx, y * 8));
                let v_idx = _mm_cvtsi64_si128(raw8 as i64);
                let lo = _mm_and_si128(v_idx, mask_lo);
                let hi = _mm_and_si128(_mm_srli_epi16::<4>(v_idx), mask_lo);
                let even = _mm_shuffle_epi8(v_pal, lo);
                let odd = _mm_shuffle_epi8(v_pal, hi);
                let out16 = _mm_unpacklo_epi8(even, odd);
                mem::store_u8x16(mem::chunk_mut::<u8, 16>(dst, y * dst_stride), out16);
            }
        }
        32 => {
            for y in 0..h {
                let v_idx = mem::load_u8x16(mem::chunk::<u8, 16>(idx, y * 16));
                let lo = _mm_and_si128(v_idx, mask_lo);
                let hi = _mm_and_si128(_mm_srli_epi16::<4>(v_idx), mask_lo);
                let even = _mm_shuffle_epi8(v_pal, lo);
                let odd = _mm_shuffle_epi8(v_pal, hi);
                let row = y * dst_stride;
                mem::store_u8x16(
                    mem::chunk_mut::<u8, 16>(dst, row),
                    _mm_unpacklo_epi8(even, odd),
                );
                mem::store_u8x16(
                    mem::chunk_mut::<u8, 16>(dst, row + 16),
                    _mm_unpackhi_epi8(even, odd),
                );
            }
        }
        64 => {
            for y in 0..h {
                let row = y * dst_stride;
                let idx_off = y * 32;
                for g in 0..2 {
                    let v_idx = mem::load_u8x16(mem::chunk::<u8, 16>(idx, idx_off + g * 16));
                    let lo = _mm_and_si128(v_idx, mask_lo);
                    let hi = _mm_and_si128(_mm_srli_epi16::<4>(v_idx), mask_lo);
                    let even = _mm_shuffle_epi8(v_pal, lo);
                    let odd = _mm_shuffle_epi8(v_pal, hi);
                    mem::store_u8x16(
                        mem::chunk_mut::<u8, 16>(dst, row + g * 32),
                        _mm_unpacklo_epi8(even, odd),
                    );
                    mem::store_u8x16(
                        mem::chunk_mut::<u8, 16>(dst, row + g * 32 + 16),
                        _mm_unpackhi_epi8(even, odd),
                    );
                }
            }
        }
        _ => unreachable!(),
    }
}

// ---------------------------------------------------------------------------
// Güvenli giriş sarmalayıcıları (O(1) sözleşme + tek `unsafe` blok)
// ---------------------------------------------------------------------------

macro_rules! ssse3_angular_entry {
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
            // SAFETY: (1) ISA: bu işlevin adresi yalnız `Ssse3Token` ile verilir
            // (`intra_pred_fn`); belirteç SSSE3 tespiti + maske izninin kanıtıdır.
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

#[target_feature(enable = "ssse3")]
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
    ipred_dc_ssse3_giris(dst, s, e, w, h);
}
#[target_feature(enable = "ssse3")]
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
    ipred_vert_ssse3_giris(dst, s, e, w, h);
}
#[target_feature(enable = "ssse3")]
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
    ipred_hor_ssse3_giris(dst, s, e, w, h);
}
#[target_feature(enable = "ssse3")]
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
    ipred_left_dc_ssse3_giris(dst, s, e, w, h);
}
#[target_feature(enable = "ssse3")]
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
    ipred_top_dc_ssse3_giris(dst, s, e, w, h);
}
#[target_feature(enable = "ssse3")]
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
    ipred_dc_128_ssse3_giris(dst, s, w, h);
}
#[target_feature(enable = "ssse3")]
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
    ipred_z1_ssse3_giris(dst, s, e, w, h, a);
}
#[target_feature(enable = "ssse3")]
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
    ipred_z2_ssse3_giris(dst, s, e, w, h, a, mw, mh);
}
#[target_feature(enable = "ssse3")]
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
    ipred_z3_ssse3_giris(dst, s, e, w, h, a);
}
#[target_feature(enable = "ssse3")]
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
    ipred_smooth_ssse3_giris(dst, s, e, w, h);
}
#[target_feature(enable = "ssse3")]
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
    ipred_smooth_v_ssse3_giris(dst, s, e, w, h);
}
#[target_feature(enable = "ssse3")]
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
    ipred_smooth_h_ssse3_giris(dst, s, e, w, h);
}
#[target_feature(enable = "ssse3")]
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
    ipred_paeth_ssse3_giris(dst, s, e, w, h);
}
#[target_feature(enable = "ssse3")]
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
    ipred_filter_ssse3_giris(dst, s, e, w, h, a);
}

ssse3_angular_entry!(ipred_dc_ssse3, IntraPredMode::Dc, call_dc);
ssse3_angular_entry!(ipred_vert_ssse3, IntraPredMode::Vert, call_vert);
ssse3_angular_entry!(ipred_hor_ssse3, IntraPredMode::Hor, call_hor);
ssse3_angular_entry!(ipred_left_dc_ssse3, IntraPredMode::LeftDc, call_left_dc);
ssse3_angular_entry!(ipred_top_dc_ssse3, IntraPredMode::TopDc, call_top_dc);
ssse3_angular_entry!(ipred_dc_128_ssse3, IntraPredMode::Dc128, call_dc_128);
ssse3_angular_entry!(ipred_z1_ssse3, IntraPredMode::Z1, call_z1);
ssse3_angular_entry!(ipred_z2_ssse3, IntraPredMode::Z2, call_z2);
ssse3_angular_entry!(ipred_z3_ssse3, IntraPredMode::Z3, call_z3);
ssse3_angular_entry!(ipred_smooth_ssse3, IntraPredMode::Smooth, call_smooth);
ssse3_angular_entry!(ipred_smooth_v_ssse3, IntraPredMode::SmoothV, call_smooth_v);
ssse3_angular_entry!(ipred_smooth_h_ssse3, IntraPredMode::SmoothH, call_smooth_h);
ssse3_angular_entry!(ipred_paeth_ssse3, IntraPredMode::Paeth, call_paeth);
ssse3_angular_entry!(ipred_filter_ssse3, IntraPredMode::Filter, call_filter);

macro_rules! ssse3_cfl_ac_entry {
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
            // SAFETY: (1) ISA: bu işlevin adresi yalnız `Ssse3Token` ile verilir
            // (`cfl_ac_fn`); belirteç SSSE3 tespiti + maske izninin kanıtıdır.
            // (2) sınır: `cfl_ac_sozlesmesi::<8>` `cw, ch`, `w_pad, h_pad`, `ac.len()`
            // ve `y` luma dilim sınırlarını O(1) doğruladı. (3) hizalama/takma ad: tüm
            // yükleme/saklamalar `mem` içindeki hizasız sabit boyutlu dizi yardımcılarıyla
            // yapılır; `ac` `&mut [i16]` ve `y` `&[u8]` ayrık referanslardır.
            unsafe {
                cfl_ac_core_ssse3::<$ss_hor, $ss_ver>(ac, y, y_stride, w_pad, h_pad, cw, ch);
            }
        }
    };
}

ssse3_cfl_ac_entry!(cfl_ac_420_ssse3, 0, 1, 1);
ssse3_cfl_ac_entry!(cfl_ac_422_ssse3, 1, 1, 0);
ssse3_cfl_ac_entry!(cfl_ac_444_ssse3, 2, 0, 0);

macro_rules! ssse3_cfl_pred_entry {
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
            // SAFETY: (1) ISA: bu işlevin adresi yalnız `Ssse3Token` ile verilir
            // (`cfl_pred_fn`); belirteç SSSE3 tespiti + maske izninin kanıtıdır.
            // (2) sınır: `cfl_pred_sozlesmesi::<8>` `width, height ∈ 4..=32`,
            // `edge`, `ac` ve `dst` sınırlarını O(1) doğruladı. (3) hizalama/takma ad:
            // tüm yükleme/saklamalar `mem` yardımcılarıyla hizasız yapılır; `dst`,
            // `edge.bytes` ve `ac` ayrık referanslardır.
            unsafe {
                cfl_pred_core_ssse3($mode, dst, dst_stride, edge, width, height, ac, alpha);
            }
        }
    };
}

ssse3_cfl_pred_entry!(cfl_pred_dc_ssse3, CflPredMode::Dc);
ssse3_cfl_pred_entry!(cfl_pred_left_dc_ssse3, CflPredMode::LeftDc);
ssse3_cfl_pred_entry!(cfl_pred_top_dc_ssse3, CflPredMode::TopDc);
ssse3_cfl_pred_entry!(cfl_pred_dc_128_ssse3, CflPredMode::Dc128);

fn pal_pred_ssse3(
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
    // SAFETY: (1) ISA: bu işlevin adresi yalnız `Ssse3Token` ile verilir
    // (`pal_pred_fn`); belirteç SSSE3 tespiti + maske izninin kanıtıdır.
    // (2) sınır: `pal_pred_sozlesmesi::<8>` `w, h ∈ 4..=64`, `pal.len() >= 8`,
    // `idx.len() >= (w*h)/2` ve `dst` sınırlarını O(1) doğruladı. (3) hizalama/takma ad:
    // tüm yükleme/saklamalar `mem` yardımcılarıyla hizasız yapılır; `dst`, `pal`
    // ve `idx` ayrık referanslardır.
    unsafe { pal_pred_ssse3_giris(dst, dst_stride, pal, idx, w, h) }
}
