//! AVX-512 (Ice Lake) 16-bpc (`10/12` bit) loop filter (deblocking) çekirdekleri (`4` kayıt / `8` yuva; P46 Adım 2).
//!
//! ## Kaynak eşlemesi (`dav1d` @ `99f3354`, salt-okunur)
//!
//! | Yuva | Sembol | Kaynak |
//! |---|---|---|
//! | `loop_filter_sb[0][0]` (`D02706`) | `dav1d_lpf_h_sb_y_16bpc_avx512icl` | `src/x86/loopfilter16_avx512.asm:792-840`, `src/x86/loopfilter.h:65` |
//! | `loop_filter_sb[0][1]` (`D02712`) | `dav1d_lpf_v_sb_y_16bpc_avx512icl` | `src/x86/loopfilter16_avx512.asm:745-790`, `src/x86/loopfilter.h:61` |
//! | `loop_filter_sb[1][0]` (`D02718`) | `dav1d_lpf_h_sb_uv_16bpc_avx512icl` | `src/x86/loopfilter16_avx512.asm:876-910`, `src/x86/loopfilter.h:66` |
//! | `loop_filter_sb[1][1]` (`D02724`) | `dav1d_lpf_v_sb_uv_16bpc_avx512icl` | `src/x86/loopfilter16_avx512.asm:842-874`, `src/x86/loopfilter.h:62` |
//!
//! ## Yalıtım ve güvenlik (P34 / GUV-02 / GUV-04)
//!
//! - Bütün SIMD işlevleri `#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]`
//!   taşır; `vpgather*`/`vpscatter*` üretilmez (`0` gather/scatter).
//! - Kopyasız O(1) sözleşme: girişlerde [`lpf_sb_sozlesmesi`] denetlenir;
//!   sözleşme dışı girdide [`lpf_sb_skaler_devret`] ile skaler gövdeye devredilir.
//! - Sınır-güvenli erişim: yalnız etkin kenarların (`mask != 0 && level != 0`)
//!   gerçekten ihtiyaç duyduğu komşu pikseller okunur ve yazılır.

#![allow(unsafe_code)]
#![allow(clippy::too_many_arguments)]

use core::arch::x86_64::{
    __m128i, __m256i, _mm_abs_epi16, _mm_add_epi16, _mm_and_si128, _mm_andnot_si128,
    _mm_blendv_epi8, _mm_cmpgt_epi16, _mm_cvtsi32_si128, _mm_cvtsi64_si128, _mm_max_epi16,
    _mm_min_epi16, _mm_or_si128, _mm_set1_epi16, _mm_setr_epi16, _mm_setzero_si128, _mm_srai_epi16,
    _mm_srli_epi16, _mm_sub_epi16, _mm_test_all_zeros, _mm_unpackhi_epi16, _mm_unpackhi_epi32,
    _mm_unpackhi_epi64, _mm_unpacklo_epi16, _mm_unpacklo_epi32, _mm_unpacklo_epi64,
    _mm256_abs_epi16, _mm256_add_epi16, _mm256_and_si256, _mm256_andnot_si256, _mm256_blendv_epi8,
    _mm256_castsi256_si128, _mm256_cmpgt_epi16, _mm256_extracti128_si256, _mm256_inserti128_si256,
    _mm256_max_epi16, _mm256_min_epi16, _mm256_or_si256, _mm256_set1_epi16, _mm256_setr_epi16,
    _mm256_setr_m128i, _mm256_setzero_si256, _mm256_srai_epi16, _mm256_srli_epi16,
    _mm256_sub_epi16, _mm256_unpackhi_epi32, _mm256_unpackhi_epi64, _mm256_unpacklo_epi16,
    _mm256_unpacklo_epi32,
};

use core::arch::x86_64::{
    __m512i, _mm512_abs_epi16, _mm512_add_epi8, _mm512_add_epi16, _mm512_castsi128_si512,
    _mm512_castsi512_si128, _mm512_castsi512_si256, _mm512_cmpeq_epi8_mask,
    _mm512_cmpeq_epi16_mask, _mm512_cmpge_epu8_mask, _mm512_cmpge_epu16_mask,
    _mm512_cmpgt_epi16_mask, _mm512_cmple_epi16_mask, _mm512_cmple_epu8_mask,
    _mm512_cmplt_epu8_mask, _mm512_cmpneq_epi8_mask, _mm512_cmpneq_epi16_mask,
    _mm512_cvtepu8_epi16, _mm512_extracti32x4_epi32, _mm512_inserti32x4, _mm512_mask_blend_epi8,
    _mm512_mask_blend_epi16, _mm512_maskz_mov_epi8, _mm512_maskz_mov_epi16, _mm512_max_epi16,
    _mm512_min_epi16, _mm512_permutexvar_epi8, _mm512_permutexvar_epi16, _mm512_set1_epi8,
    _mm512_set1_epi16, _mm512_setzero_si512, _mm512_sll_epi16, _mm512_slli_epi16,
    _mm512_srai_epi16, _mm512_srli_epi16, _mm512_sub_epi16, _mm512_unpackhi_epi16,
    _mm512_unpackhi_epi32, _mm512_unpackhi_epi64, _mm512_unpacklo_epi16, _mm512_unpacklo_epi32,
    _mm512_unpacklo_epi64, _mm512_zextsi128_si512,
};

use super::lf_avx512::{MaskKaynak, kod128};
use crate::cpu::Avx512IclToken;
use crate::dsp::lf::{
    LfMask, LimLut, LoopFilterBitsFn, LoopFilterSbFn, lpf_sb_skaler_devret,
    lpf_sb_skaler_devret_bit, lpf_sb_sozlesmesi,
};
use crate::dsp::x86::mem;

/// `loop_filter_sb[plane][dir]` 16-bpc (`BPC ∈ {10, 12}`) AVX512ICL yuva kurucusu.
#[must_use]
pub const fn loop_filter_sb_fn<const BPC: u32>(
    _token: Avx512IclToken,
    plane: usize,
    dir: usize,
) -> Option<LoopFilterSbFn> {
    const { assert!(BPC == 10 || BPC == 12) };
    match (plane, dir) {
        (0, 0) => Some(lpf_h_sb_y_16bpc_avx512::<BPC>),
        (0, 1) => Some(lpf_v_sb_y_16bpc_avx512::<BPC>),
        (1, 0) => Some(lpf_h_sb_uv_16bpc_avx512::<BPC>),
        (1, 1) => Some(lpf_v_sb_uv_16bpc_avx512::<BPC>),
        _ => None,
    }
}

#[inline(always)]
fn level_or(level: &[[u8; 4]], at: usize, fallback: usize, idx: usize) -> usize {
    let l = level[at][idx];
    usize::from(if l != 0 { l } else { level[fallback][idx] })
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
#[inline]
fn load_u8x8(src: &[u8; 8]) -> __m128i {
    _mm_cvtsi64_si128(i64::from_le_bytes(*src))
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
#[inline]
fn load_u8x4(src: &[u8; 4]) -> __m128i {
    _mm_cvtsi32_si128(i32::from_le_bytes(*src))
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
#[inline]
fn transpose_4x4_epi16(
    r0: __m128i,
    r1: __m128i,
    r2: __m128i,
    r3: __m128i,
) -> (__m128i, __m128i, __m128i, __m128i) {
    let t0 = _mm_unpacklo_epi16(r0, r1);
    let t1 = _mm_unpacklo_epi16(r2, r3);
    let c01 = _mm_unpacklo_epi32(t0, t1);
    let c23 = _mm_unpackhi_epi32(t0, t1);
    (
        c01,
        _mm_unpackhi_epi64(c01, c01),
        c23,
        _mm_unpackhi_epi64(c23, c23),
    )
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
#[inline]
fn transpose_4x8_to_8x4_epi16(r0: __m128i, r1: __m128i, r2: __m128i, r3: __m128i) -> [__m128i; 8] {
    let t0 = _mm_unpacklo_epi16(r0, r1);
    let t1 = _mm_unpacklo_epi16(r2, r3);
    let t2 = _mm_unpackhi_epi16(r0, r1);
    let t3 = _mm_unpackhi_epi16(r2, r3);
    let q01 = _mm_unpacklo_epi32(t0, t1);
    let q23 = _mm_unpackhi_epi32(t0, t1);
    let q45 = _mm_unpacklo_epi32(t2, t3);
    let q67 = _mm_unpackhi_epi32(t2, t3);
    [
        q01,
        _mm_unpackhi_epi64(q01, q01),
        q23,
        _mm_unpackhi_epi64(q23, q23),
        q45,
        _mm_unpackhi_epi64(q45, q45),
        q67,
        _mm_unpackhi_epi64(q67, q67),
    ]
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
#[inline]
fn filter_narrow4_128_avx512<const BPC: u32>(
    p1: __m128i,
    p0: __m128i,
    q0: __m128i,
    q1: __m128i,
    fm: __m128i,
    hev: __m128i,
) -> (__m128i, __m128i, __m128i, __m128i) {
    let shift = BPC - 8;
    let max_px = _mm_set1_epi16(((1i32 << BPC) - 1) as i16);
    let zero = _mm_setzero_si128();
    let clip_min = _mm_set1_epi16((-128i32 << shift) as i16);
    let clip_max = _mm_set1_epi16(((128i32 << shift) - 1) as i16);
    let c4 = _mm_set1_epi16(4);
    let c3 = _mm_set1_epi16(3);
    let c1 = _mm_set1_epi16(1);

    let p1_m_q1 = _mm_sub_epi16(p1, q1);
    let fv_hev = _mm_and_si128(
        _mm_min_epi16(_mm_max_epi16(p1_m_q1, clip_min), clip_max),
        hev,
    );
    let q0_m_p0 = _mm_sub_epi16(q0, p0);
    let q0_m_p0_x3 = _mm_add_epi16(_mm_add_epi16(q0_m_p0, q0_m_p0), q0_m_p0);
    let fv = _mm_min_epi16(
        _mm_max_epi16(_mm_add_epi16(q0_m_p0_x3, fv_hev), clip_min),
        clip_max,
    );
    let f1 = _mm_srai_epi16::<3>(_mm_min_epi16(_mm_add_epi16(fv, c4), clip_max));
    let f2 = _mm_srai_epi16::<3>(_mm_min_epi16(_mm_add_epi16(fv, c3), clip_max));

    let np0 = _mm_min_epi16(_mm_max_epi16(_mm_add_epi16(p0, f2), zero), max_px);
    let nq0 = _mm_min_epi16(_mm_max_epi16(_mm_sub_epi16(q0, f1), zero), max_px);

    let f_outer = _mm_andnot_si128(hev, _mm_srai_epi16::<1>(_mm_add_epi16(f1, c1)));
    let np1 = _mm_min_epi16(_mm_max_epi16(_mm_add_epi16(p1, f_outer), zero), max_px);
    let nq1 = _mm_min_epi16(_mm_max_epi16(_mm_sub_epi16(q1, f_outer), zero), max_px);

    (
        _mm_blendv_epi8(p1, np1, fm),
        _mm_blendv_epi8(p0, np0, fm),
        _mm_blendv_epi8(q0, nq0, fm),
        _mm_blendv_epi8(q1, nq1, fm),
    )
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
#[inline]
fn filter_wd4_128_avx512<const BPC: u32>(
    p1: __m128i,
    p0: __m128i,
    q0: __m128i,
    q1: __m128i,
    ve: __m128i,
    vi: __m128i,
    vh: __m128i,
) -> (__m128i, __m128i, __m128i, __m128i) {
    let d_p1p0 = _mm_abs_epi16(_mm_sub_epi16(p1, p0));
    let d_q1q0 = _mm_abs_epi16(_mm_sub_epi16(q1, q0));
    let d_p0q0 = _mm_abs_epi16(_mm_sub_epi16(p0, q0));
    let d_p1q1 = _mm_abs_epi16(_mm_sub_epi16(p1, q1));

    let max_pq10 = _mm_max_epi16(d_p1p0, d_q1q0);
    let hev = _mm_cmpgt_epi16(max_pq10, vh);
    let edge_val = _mm_add_epi16(_mm_add_epi16(d_p0q0, d_p0q0), _mm_srli_epi16::<1>(d_p1q1));
    let not_fm = _mm_or_si128(_mm_cmpgt_epi16(max_pq10, vi), _mm_cmpgt_epi16(edge_val, ve));
    let fm = _mm_andnot_si128(not_fm, _mm_set1_epi16(-1));

    filter_narrow4_128_avx512::<BPC>(p1, p0, q0, q1, fm, hev)
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
#[inline]
fn filter_wd6_128_avx512<const BPC: u32>(
    p2: __m128i,
    p1: __m128i,
    p0: __m128i,
    q0: __m128i,
    q1: __m128i,
    q2: __m128i,
    ve: __m128i,
    vi: __m128i,
    vh: __m128i,
) -> (__m128i, __m128i, __m128i, __m128i) {
    let shift = BPC - 8;
    let vf = _mm_set1_epi16((1i32 << shift) as i16);
    let c4 = _mm_set1_epi16(4);

    let d_p1p0 = _mm_abs_epi16(_mm_sub_epi16(p1, p0));
    let d_q1q0 = _mm_abs_epi16(_mm_sub_epi16(q1, q0));
    let d_p2p1 = _mm_abs_epi16(_mm_sub_epi16(p2, p1));
    let d_q2q1 = _mm_abs_epi16(_mm_sub_epi16(q2, q1));
    let d_p0q0 = _mm_abs_epi16(_mm_sub_epi16(p0, q0));
    let d_p1q1 = _mm_abs_epi16(_mm_sub_epi16(p1, q1));

    let max_pq10 = _mm_max_epi16(d_p1p0, d_q1q0);
    let hev = _mm_cmpgt_epi16(max_pq10, vh);
    let max_step = _mm_max_epi16(max_pq10, _mm_max_epi16(d_p2p1, d_q2q1));
    let edge_val = _mm_add_epi16(_mm_add_epi16(d_p0q0, d_p0q0), _mm_srli_epi16::<1>(d_p1q1));
    let not_fm = _mm_or_si128(_mm_cmpgt_epi16(max_step, vi), _mm_cmpgt_epi16(edge_val, ve));
    let fm = _mm_andnot_si128(not_fm, _mm_set1_epi16(-1));

    let d_p2p0 = _mm_abs_epi16(_mm_sub_epi16(p2, p0));
    let d_q2q0 = _mm_abs_epi16(_mm_sub_epi16(q2, q0));
    let max_flat = _mm_max_epi16(max_pq10, _mm_max_epi16(d_p2p0, d_q2q0));
    let flat8in = _mm_andnot_si128(_mm_cmpgt_epi16(max_flat, vf), fm);
    let narrow_mask = _mm_andnot_si128(flat8in, fm);

    let (np1, np0, nq0, nq1) = filter_narrow4_128_avx512::<BPC>(p1, p0, q0, q1, narrow_mask, hev);

    let p1p0_x2 = _mm_add_epi16(_mm_add_epi16(p1, p0), _mm_add_epi16(p1, p0));
    let q0q1_x2 = _mm_add_epi16(_mm_add_epi16(q0, q1), _mm_add_epi16(q0, q1));
    let p2_x3 = _mm_add_epi16(_mm_add_epi16(p2, p2), p2);
    let q2_x3 = _mm_add_epi16(_mm_add_epi16(q2, q2), q2);

    let fp1 = _mm_srli_epi16::<3>(_mm_add_epi16(
        _mm_add_epi16(p2_x3, p1p0_x2),
        _mm_add_epi16(q0, c4),
    ));
    let fp0 = _mm_srli_epi16::<3>(_mm_add_epi16(
        _mm_add_epi16(p2, p1p0_x2),
        _mm_add_epi16(_mm_add_epi16(q0, q0), _mm_add_epi16(q1, c4)),
    ));
    let fq0 = _mm_srli_epi16::<3>(_mm_add_epi16(
        _mm_add_epi16(p1, q0q1_x2),
        _mm_add_epi16(_mm_add_epi16(p0, p0), _mm_add_epi16(q2, c4)),
    ));
    let fq1 = _mm_srli_epi16::<3>(_mm_add_epi16(
        _mm_add_epi16(p0, q0q1_x2),
        _mm_add_epi16(q2_x3, c4),
    ));

    (
        _mm_blendv_epi8(np1, fp1, flat8in),
        _mm_blendv_epi8(np0, fp0, flat8in),
        _mm_blendv_epi8(nq0, fq0, flat8in),
        _mm_blendv_epi8(nq1, fq1, flat8in),
    )
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
#[inline]
fn filter_wd8_128_avx512<const BPC: u32>(
    p3: __m128i,
    p2: __m128i,
    p1: __m128i,
    p0: __m128i,
    q0: __m128i,
    q1: __m128i,
    q2: __m128i,
    q3: __m128i,
    ve: __m128i,
    vi: __m128i,
    vh: __m128i,
) -> (__m128i, __m128i, __m128i, __m128i, __m128i, __m128i) {
    let shift = BPC - 8;
    let vf = _mm_set1_epi16((1i32 << shift) as i16);
    let c4 = _mm_set1_epi16(4);

    let d_p1p0 = _mm_abs_epi16(_mm_sub_epi16(p1, p0));
    let d_q1q0 = _mm_abs_epi16(_mm_sub_epi16(q1, q0));
    let d_p2p1 = _mm_abs_epi16(_mm_sub_epi16(p2, p1));
    let d_q2q1 = _mm_abs_epi16(_mm_sub_epi16(q2, q1));
    let d_p3p2 = _mm_abs_epi16(_mm_sub_epi16(p3, p2));
    let d_q3q2 = _mm_abs_epi16(_mm_sub_epi16(q3, q2));
    let d_p0q0 = _mm_abs_epi16(_mm_sub_epi16(p0, q0));
    let d_p1q1 = _mm_abs_epi16(_mm_sub_epi16(p1, q1));

    let max_pq10 = _mm_max_epi16(d_p1p0, d_q1q0);
    let hev = _mm_cmpgt_epi16(max_pq10, vh);
    let max_step = _mm_max_epi16(
        max_pq10,
        _mm_max_epi16(_mm_max_epi16(d_p2p1, d_q2q1), _mm_max_epi16(d_p3p2, d_q3q2)),
    );
    let edge_val = _mm_add_epi16(_mm_add_epi16(d_p0q0, d_p0q0), _mm_srli_epi16::<1>(d_p1q1));
    let not_fm = _mm_or_si128(_mm_cmpgt_epi16(max_step, vi), _mm_cmpgt_epi16(edge_val, ve));
    let fm = _mm_andnot_si128(not_fm, _mm_set1_epi16(-1));

    let d_p2p0 = _mm_abs_epi16(_mm_sub_epi16(p2, p0));
    let d_q2q0 = _mm_abs_epi16(_mm_sub_epi16(q2, q0));
    let d_p3p0 = _mm_abs_epi16(_mm_sub_epi16(p3, p0));
    let d_q3q0 = _mm_abs_epi16(_mm_sub_epi16(q3, q0));
    let max_flat = _mm_max_epi16(
        max_pq10,
        _mm_max_epi16(_mm_max_epi16(d_p2p0, d_q2q0), _mm_max_epi16(d_p3p0, d_q3q0)),
    );
    let flat8in = _mm_andnot_si128(_mm_cmpgt_epi16(max_flat, vf), fm);
    let narrow_mask = _mm_andnot_si128(flat8in, fm);

    let (np1, np0, nq0, nq1) = filter_narrow4_128_avx512::<BPC>(p1, p0, q0, q1, narrow_mask, hev);

    let sum_mid = _mm_add_epi16(_mm_add_epi16(p2, p1), _mm_add_epi16(p0, q0));
    let p3_x2 = _mm_add_epi16(p3, p3);
    let q3_x2 = _mm_add_epi16(q3, q3);

    let fp2 = _mm_srli_epi16::<3>(_mm_add_epi16(
        _mm_add_epi16(p3_x2, p3),
        _mm_add_epi16(_mm_add_epi16(p2, sum_mid), c4),
    ));
    let fp1 = _mm_srli_epi16::<3>(_mm_add_epi16(
        _mm_add_epi16(p3_x2, p1),
        _mm_add_epi16(_mm_add_epi16(sum_mid, q1), c4),
    ));
    let fp0 = _mm_srli_epi16::<3>(_mm_add_epi16(
        _mm_add_epi16(p3, p0),
        _mm_add_epi16(_mm_add_epi16(sum_mid, _mm_add_epi16(q1, q2)), c4),
    ));
    let fq0 = _mm_srli_epi16::<3>(_mm_add_epi16(
        _mm_add_epi16(sum_mid, q0),
        _mm_add_epi16(_mm_add_epi16(q1, _mm_add_epi16(q2, q3)), c4),
    ));
    let fq1 = _mm_srli_epi16::<3>(_mm_add_epi16(
        _mm_add_epi16(_mm_add_epi16(p1, p0), _mm_add_epi16(q0, q2)),
        _mm_add_epi16(_mm_add_epi16(q1, q1), _mm_add_epi16(q3_x2, c4)),
    ));
    let fq2 = _mm_srli_epi16::<3>(_mm_add_epi16(
        _mm_add_epi16(_mm_add_epi16(p0, q0), _mm_add_epi16(q1, c4)),
        _mm_add_epi16(_mm_add_epi16(q2, q2), _mm_add_epi16(q3_x2, q3)),
    ));

    (
        _mm_blendv_epi8(p2, fp2, flat8in),
        _mm_blendv_epi8(np1, fp1, flat8in),
        _mm_blendv_epi8(np0, fp0, flat8in),
        _mm_blendv_epi8(nq0, fq0, flat8in),
        _mm_blendv_epi8(nq1, fq1, flat8in),
        _mm_blendv_epi8(q2, fq2, flat8in),
    )
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
#[inline]
fn filter_wd16_128_avx512<const BPC: u32>(
    p: &[__m128i; 14],
    ve: __m128i,
    vi: __m128i,
    vh: __m128i,
) -> [__m128i; 12] {
    let [p6, p5, p4, p3, p2, p1, p0, q0, q1, q2, q3, q4, q5, q6] = *p;
    let shift = BPC - 8;
    let vf = _mm_set1_epi16((1i32 << shift) as i16);
    let c8 = _mm_set1_epi16(8);

    let (w8_p2, w8_p1, w8_p0, w8_q0, w8_q1, w8_q2) =
        filter_wd8_128_avx512::<BPC>(p3, p2, p1, p0, q0, q1, q2, q3, ve, vi, vh);

    let d_p1p0 = _mm_abs_epi16(_mm_sub_epi16(p1, p0));
    let d_q1q0 = _mm_abs_epi16(_mm_sub_epi16(q1, q0));
    let d_p2p1 = _mm_abs_epi16(_mm_sub_epi16(p2, p1));
    let d_q2q1 = _mm_abs_epi16(_mm_sub_epi16(q2, q1));
    let d_p3p2 = _mm_abs_epi16(_mm_sub_epi16(p3, p2));
    let d_q3q2 = _mm_abs_epi16(_mm_sub_epi16(q3, q2));
    let d_p0q0 = _mm_abs_epi16(_mm_sub_epi16(p0, q0));
    let d_p1q1 = _mm_abs_epi16(_mm_sub_epi16(p1, q1));

    let max_pq10 = _mm_max_epi16(d_p1p0, d_q1q0);
    let max_step = _mm_max_epi16(
        max_pq10,
        _mm_max_epi16(_mm_max_epi16(d_p2p1, d_q2q1), _mm_max_epi16(d_p3p2, d_q3q2)),
    );
    let edge_val = _mm_add_epi16(_mm_add_epi16(d_p0q0, d_p0q0), _mm_srli_epi16::<1>(d_p1q1));
    let not_fm = _mm_or_si128(_mm_cmpgt_epi16(max_step, vi), _mm_cmpgt_epi16(edge_val, ve));
    let fm = _mm_andnot_si128(not_fm, _mm_set1_epi16(-1));

    let d_p2p0 = _mm_abs_epi16(_mm_sub_epi16(p2, p0));
    let d_q2q0 = _mm_abs_epi16(_mm_sub_epi16(q2, q0));
    let d_p3p0 = _mm_abs_epi16(_mm_sub_epi16(p3, p0));
    let d_q3q0 = _mm_abs_epi16(_mm_sub_epi16(q3, q0));
    let d_p4p0 = _mm_abs_epi16(_mm_sub_epi16(p4, p0));
    let d_q4q0 = _mm_abs_epi16(_mm_sub_epi16(q4, q0));
    let d_p5p0 = _mm_abs_epi16(_mm_sub_epi16(p5, p0));
    let d_q5q0 = _mm_abs_epi16(_mm_sub_epi16(q5, q0));
    let d_p6p0 = _mm_abs_epi16(_mm_sub_epi16(p6, p0));
    let d_q6q0 = _mm_abs_epi16(_mm_sub_epi16(q6, q0));

    let max_flat16 = _mm_max_epi16(
        _mm_max_epi16(
            max_pq10,
            _mm_max_epi16(_mm_max_epi16(d_p2p0, d_q2q0), _mm_max_epi16(d_p3p0, d_q3q0)),
        ),
        _mm_max_epi16(
            _mm_max_epi16(d_p4p0, d_q4q0),
            _mm_max_epi16(_mm_max_epi16(d_p5p0, d_q5q0), _mm_max_epi16(d_p6p0, d_q6q0)),
        ),
    );
    let flat16 = _mm_andnot_si128(_mm_cmpgt_epi16(max_flat16, vf), fm);

    let p6_x2 = _mm_add_epi16(p6, p6);
    let p6_x4 = _mm_add_epi16(p6_x2, p6_x2);
    let p6_x7 = _mm_sub_epi16(_mm_add_epi16(p6_x4, p6_x4), p6);
    let p54_x2 = _mm_add_epi16(_mm_add_epi16(p5, p4), _mm_add_epi16(p5, p4));
    let mut s = _mm_add_epi16(
        _mm_add_epi16(_mm_add_epi16(p6_x7, p54_x2), _mm_add_epi16(p3, p2)),
        _mm_add_epi16(_mm_add_epi16(p1, p0), _mm_add_epi16(q0, c8)),
    );
    let f16_p5 = _mm_srli_epi16::<4>(s);

    s = _mm_sub_epi16(_mm_add_epi16(s, _mm_add_epi16(p3, q1)), p6_x2);
    let f16_p4 = _mm_srli_epi16::<4>(s);

    s = _mm_sub_epi16(
        _mm_add_epi16(s, _mm_add_epi16(p2, q2)),
        _mm_add_epi16(p6, p5),
    );
    let f16_p3 = _mm_srli_epi16::<4>(s);

    s = _mm_sub_epi16(
        _mm_add_epi16(s, _mm_add_epi16(p1, q3)),
        _mm_add_epi16(p6, p4),
    );
    let f16_p2 = _mm_srli_epi16::<4>(s);

    s = _mm_sub_epi16(
        _mm_add_epi16(s, _mm_add_epi16(p0, q4)),
        _mm_add_epi16(p6, p3),
    );
    let f16_p1 = _mm_srli_epi16::<4>(s);

    s = _mm_sub_epi16(
        _mm_add_epi16(s, _mm_add_epi16(q0, q5)),
        _mm_add_epi16(p6, p2),
    );
    let f16_p0 = _mm_srli_epi16::<4>(s);

    s = _mm_sub_epi16(
        _mm_add_epi16(s, _mm_add_epi16(q1, q6)),
        _mm_add_epi16(p6, p1),
    );
    let f16_q0 = _mm_srli_epi16::<4>(s);

    s = _mm_sub_epi16(
        _mm_add_epi16(s, _mm_add_epi16(q2, q6)),
        _mm_add_epi16(p5, p0),
    );
    let f16_q1 = _mm_srli_epi16::<4>(s);

    s = _mm_sub_epi16(
        _mm_add_epi16(s, _mm_add_epi16(q3, q6)),
        _mm_add_epi16(p4, q0),
    );
    let f16_q2 = _mm_srli_epi16::<4>(s);

    s = _mm_sub_epi16(
        _mm_add_epi16(s, _mm_add_epi16(q4, q6)),
        _mm_add_epi16(p3, q1),
    );
    let f16_q3 = _mm_srli_epi16::<4>(s);

    s = _mm_sub_epi16(
        _mm_add_epi16(s, _mm_add_epi16(q5, q6)),
        _mm_add_epi16(p2, q2),
    );
    let f16_q4 = _mm_srli_epi16::<4>(s);

    s = _mm_sub_epi16(
        _mm_add_epi16(s, _mm_add_epi16(q6, q6)),
        _mm_add_epi16(p1, q3),
    );
    let f16_q5 = _mm_srli_epi16::<4>(s);

    [
        _mm_blendv_epi8(p5, f16_p5, flat16),
        _mm_blendv_epi8(p4, f16_p4, flat16),
        _mm_blendv_epi8(p3, f16_p3, flat16),
        _mm_blendv_epi8(w8_p2, f16_p2, flat16),
        _mm_blendv_epi8(w8_p1, f16_p1, flat16),
        _mm_blendv_epi8(w8_p0, f16_p0, flat16),
        _mm_blendv_epi8(w8_q0, f16_q0, flat16),
        _mm_blendv_epi8(w8_q1, f16_q1, flat16),
        _mm_blendv_epi8(w8_q2, f16_q2, flat16),
        _mm_blendv_epi8(q3, f16_q3, flat16),
        _mm_blendv_epi8(q4, f16_q4, flat16),
        _mm_blendv_epi8(q5, f16_q5, flat16),
    ]
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
#[inline]
fn filter_narrow4_256_avx512<const BPC: u32>(
    p1: __m256i,
    p0: __m256i,
    q0: __m256i,
    q1: __m256i,
    fm: __m256i,
    hev: __m256i,
) -> (__m256i, __m256i, __m256i, __m256i) {
    let shift = BPC - 8;
    let max_px = _mm256_set1_epi16(((1i32 << BPC) - 1) as i16);
    let zero = _mm256_setzero_si256();
    let clip_min = _mm256_set1_epi16((-128i32 << shift) as i16);
    let clip_max = _mm256_set1_epi16(((128i32 << shift) - 1) as i16);
    let c4 = _mm256_set1_epi16(4);
    let c3 = _mm256_set1_epi16(3);
    let c1 = _mm256_set1_epi16(1);

    let p1_m_q1 = _mm256_sub_epi16(p1, q1);
    let fv_hev = _mm256_and_si256(
        _mm256_min_epi16(_mm256_max_epi16(p1_m_q1, clip_min), clip_max),
        hev,
    );
    let q0_m_p0 = _mm256_sub_epi16(q0, p0);
    let q0_m_p0_x3 = _mm256_add_epi16(_mm256_add_epi16(q0_m_p0, q0_m_p0), q0_m_p0);
    let fv = _mm256_min_epi16(
        _mm256_max_epi16(_mm256_add_epi16(q0_m_p0_x3, fv_hev), clip_min),
        clip_max,
    );
    let f1 = _mm256_srai_epi16::<3>(_mm256_min_epi16(_mm256_add_epi16(fv, c4), clip_max));
    let f2 = _mm256_srai_epi16::<3>(_mm256_min_epi16(_mm256_add_epi16(fv, c3), clip_max));

    let np0 = _mm256_min_epi16(_mm256_max_epi16(_mm256_add_epi16(p0, f2), zero), max_px);
    let nq0 = _mm256_min_epi16(_mm256_max_epi16(_mm256_sub_epi16(q0, f1), zero), max_px);

    let f_outer = _mm256_andnot_si256(hev, _mm256_srai_epi16::<1>(_mm256_add_epi16(f1, c1)));
    let np1 = _mm256_min_epi16(
        _mm256_max_epi16(_mm256_add_epi16(p1, f_outer), zero),
        max_px,
    );
    let nq1 = _mm256_min_epi16(
        _mm256_max_epi16(_mm256_sub_epi16(q1, f_outer), zero),
        max_px,
    );

    (
        _mm256_blendv_epi8(p1, np1, fm),
        _mm256_blendv_epi8(p0, np0, fm),
        _mm256_blendv_epi8(q0, nq0, fm),
        _mm256_blendv_epi8(q1, nq1, fm),
    )
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
#[inline]
fn filter_wd4_256_avx512<const BPC: u32>(
    p1: __m256i,
    p0: __m256i,
    q0: __m256i,
    q1: __m256i,
    ve: __m256i,
    vi: __m256i,
    vh: __m256i,
) -> (__m256i, __m256i, __m256i, __m256i) {
    let d_p1p0 = _mm256_abs_epi16(_mm256_sub_epi16(p1, p0));
    let d_q1q0 = _mm256_abs_epi16(_mm256_sub_epi16(q1, q0));
    let d_p0q0 = _mm256_abs_epi16(_mm256_sub_epi16(p0, q0));
    let d_p1q1 = _mm256_abs_epi16(_mm256_sub_epi16(p1, q1));

    let max_pq10 = _mm256_max_epi16(d_p1p0, d_q1q0);
    let hev = _mm256_cmpgt_epi16(max_pq10, vh);
    let edge_val = _mm256_add_epi16(
        _mm256_add_epi16(d_p0q0, d_p0q0),
        _mm256_srli_epi16::<1>(d_p1q1),
    );
    let not_fm = _mm256_or_si256(
        _mm256_cmpgt_epi16(max_pq10, vi),
        _mm256_cmpgt_epi16(edge_val, ve),
    );
    let fm = _mm256_andnot_si256(not_fm, _mm256_set1_epi16(-1));

    filter_narrow4_256_avx512::<BPC>(p1, p0, q0, q1, fm, hev)
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
#[inline]
fn edge_h_avx512<const BPC: u32>(
    dst: &mut [u8],
    off: usize,
    stride: usize,
    wd: usize,
    e: i16,
    i: i16,
    h: i16,
) {
    let ve = _mm_set1_epi16(e);
    let vi = _mm_set1_epi16(i);
    let vh = _mm_set1_epi16(h);
    match wd {
        4 => {
            let r0 = load_u8x8(mem::chunk::<u8, 8>(dst, off - 4));
            let r1 = load_u8x8(mem::chunk::<u8, 8>(dst, off + stride - 4));
            let r2 = load_u8x8(mem::chunk::<u8, 8>(dst, off + 2 * stride - 4));
            let r3 = load_u8x8(mem::chunk::<u8, 8>(dst, off + 3 * stride - 4));
            let (p1, p0, q0, q1) = transpose_4x4_epi16(r0, r1, r2, r3);
            let (op1, op0, oq0, oq1) = filter_wd4_128_avx512::<BPC>(p1, p0, q0, q1, ve, vi, vh);
            let (w0, w1, w2, w3) = transpose_4x4_epi16(op1, op0, oq0, oq1);
            mem::store_u8x8(mem::chunk_mut::<u8, 8>(dst, off - 4), w0);
            mem::store_u8x8(mem::chunk_mut::<u8, 8>(dst, off + stride - 4), w1);
            mem::store_u8x8(mem::chunk_mut::<u8, 8>(dst, off + 2 * stride - 4), w2);
            mem::store_u8x8(mem::chunk_mut::<u8, 8>(dst, off + 3 * stride - 4), w3);
        }
        6 => {
            let load6 = |d: &[u8], row_off: usize| -> __m128i {
                let lo = load_u8x8(mem::chunk::<u8, 8>(d, row_off));
                let hi = load_u8x4(mem::chunk::<u8, 4>(d, row_off + 8));
                _mm_unpacklo_epi64(lo, hi)
            };
            let r0 = load6(dst, off - 6);
            let r1 = load6(dst, off + stride - 6);
            let r2 = load6(dst, off + 2 * stride - 6);
            let r3 = load6(dst, off + 3 * stride - 6);
            let cols = transpose_4x8_to_8x4_epi16(r0, r1, r2, r3);
            let (op1, op0, oq0, oq1) = filter_wd6_128_avx512::<BPC>(
                cols[0], cols[1], cols[2], cols[3], cols[4], cols[5], ve, vi, vh,
            );
            let (w0, w1, w2, w3) = transpose_4x4_epi16(op1, op0, oq0, oq1);
            mem::store_u8x8(mem::chunk_mut::<u8, 8>(dst, off - 4), w0);
            mem::store_u8x8(mem::chunk_mut::<u8, 8>(dst, off + stride - 4), w1);
            mem::store_u8x8(mem::chunk_mut::<u8, 8>(dst, off + 2 * stride - 4), w2);
            mem::store_u8x8(mem::chunk_mut::<u8, 8>(dst, off + 3 * stride - 4), w3);
        }
        8 => {
            let r0 = mem::load_u8x16(mem::chunk::<u8, 16>(dst, off - 8));
            let r1 = mem::load_u8x16(mem::chunk::<u8, 16>(dst, off + stride - 8));
            let r2 = mem::load_u8x16(mem::chunk::<u8, 16>(dst, off + 2 * stride - 8));
            let r3 = mem::load_u8x16(mem::chunk::<u8, 16>(dst, off + 3 * stride - 8));
            let cols = transpose_4x8_to_8x4_epi16(r0, r1, r2, r3);
            let (op2, op1, op0, oq0, oq1, oq2) = filter_wd8_128_avx512::<BPC>(
                cols[0], cols[1], cols[2], cols[3], cols[4], cols[5], cols[6], cols[7], ve, vi, vh,
            );
            let (w0_lo, w1_lo, w2_lo, w3_lo) = transpose_4x4_epi16(op2, op1, op0, oq0);
            let z = _mm_setzero_si128();
            let (w0_hi, w1_hi, w2_hi, w3_hi) = transpose_4x4_epi16(oq1, oq2, z, z);
            mem::store_u8x8(mem::chunk_mut::<u8, 8>(dst, off - 6), w0_lo);
            mem::store_u8x4(mem::chunk_mut::<u8, 4>(dst, off + 2), w0_hi);
            mem::store_u8x8(mem::chunk_mut::<u8, 8>(dst, off + stride - 6), w1_lo);
            mem::store_u8x4(mem::chunk_mut::<u8, 4>(dst, off + stride + 2), w1_hi);
            mem::store_u8x8(mem::chunk_mut::<u8, 8>(dst, off + 2 * stride - 6), w2_lo);
            mem::store_u8x4(mem::chunk_mut::<u8, 4>(dst, off + 2 * stride + 2), w2_hi);
            mem::store_u8x8(mem::chunk_mut::<u8, 8>(dst, off + 3 * stride - 6), w3_lo);
            mem::store_u8x4(mem::chunk_mut::<u8, 4>(dst, off + 3 * stride + 2), w3_hi);
        }
        _ => {
            let load6 = |d: &[u8], row_off: usize| -> __m128i {
                let lo = load_u8x8(mem::chunk::<u8, 8>(d, row_off));
                let hi = load_u8x4(mem::chunk::<u8, 4>(d, row_off + 8));
                _mm_unpacklo_epi64(lo, hi)
            };
            let r0_l = mem::load_u8x16(mem::chunk::<u8, 16>(dst, off - 14));
            let r1_l = mem::load_u8x16(mem::chunk::<u8, 16>(dst, off + stride - 14));
            let r2_l = mem::load_u8x16(mem::chunk::<u8, 16>(dst, off + 2 * stride - 14));
            let r3_l = mem::load_u8x16(mem::chunk::<u8, 16>(dst, off + 3 * stride - 14));
            let cols_l = transpose_4x8_to_8x4_epi16(r0_l, r1_l, r2_l, r3_l);

            let r0_r = load6(dst, off + 2);
            let r1_r = load6(dst, off + stride + 2);
            let r2_r = load6(dst, off + 2 * stride + 2);
            let r3_r = load6(dst, off + 3 * stride + 2);
            let cols_r = transpose_4x8_to_8x4_epi16(r0_r, r1_r, r2_r, r3_r);

            let p = [
                cols_l[0], cols_l[1], cols_l[2], cols_l[3], cols_l[4], cols_l[5], cols_l[6],
                cols_l[7], cols_r[0], cols_r[1], cols_r[2], cols_r[3], cols_r[4], cols_r[5],
            ];
            let out = filter_wd16_128_avx512::<BPC>(&p, ve, vi, vh);
            let (w0_a, w1_a, w2_a, w3_a) = transpose_4x4_epi16(out[0], out[1], out[2], out[3]);
            let (w0_b, w1_b, w2_b, w3_b) = transpose_4x4_epi16(out[4], out[5], out[6], out[7]);
            let (w0_c, w1_c, w2_c, w3_c) = transpose_4x4_epi16(out[8], out[9], out[10], out[11]);

            for (row_idx, (wa, wb, wc)) in [
                (0usize, (w0_a, w0_b, w0_c)),
                (1, (w1_a, w1_b, w1_c)),
                (2, (w2_a, w2_b, w2_c)),
                (3, (w3_a, w3_b, w3_c)),
            ] {
                let roff = off + row_idx * stride;
                mem::store_u8x16(
                    mem::chunk_mut::<u8, 16>(dst, roff - 12),
                    _mm_unpacklo_epi64(wa, wb),
                );
                mem::store_u8x8(mem::chunk_mut::<u8, 8>(dst, roff + 4), wc);
            }
        }
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
#[inline]
fn edge_h_pair_avx512<const BPC: u32>(
    dst: &mut [u8],
    off0: usize,
    off1: usize,
    stride: usize,
    wd: usize,
    e0: i16,
    i0: i16,
    h0: i16,
    e1: i16,
    i1: i16,
    h1: i16,
) {
    if wd == 4 {
        let r0_0 = load_u8x8(mem::chunk::<u8, 8>(dst, off0 - 4));
        let r1_0 = load_u8x8(mem::chunk::<u8, 8>(dst, off0 + stride - 4));
        let r2_0 = load_u8x8(mem::chunk::<u8, 8>(dst, off0 + 2 * stride - 4));
        let r3_0 = load_u8x8(mem::chunk::<u8, 8>(dst, off0 + 3 * stride - 4));

        let r0_1 = load_u8x8(mem::chunk::<u8, 8>(dst, off1 - 4));
        let r1_1 = load_u8x8(mem::chunk::<u8, 8>(dst, off1 + stride - 4));
        let r2_1 = load_u8x8(mem::chunk::<u8, 8>(dst, off1 + 2 * stride - 4));
        let r3_1 = load_u8x8(mem::chunk::<u8, 8>(dst, off1 + 3 * stride - 4));

        let r0 = _mm256_inserti128_si256::<1>(_mm256_setr_m128i(r0_0, r0_0), r0_1);
        let r1 = _mm256_inserti128_si256::<1>(_mm256_setr_m128i(r1_0, r1_0), r1_1);
        let r2 = _mm256_inserti128_si256::<1>(_mm256_setr_m128i(r2_0, r2_0), r2_1);
        let r3 = _mm256_inserti128_si256::<1>(_mm256_setr_m128i(r3_0, r3_0), r3_1);

        let t0 = _mm256_unpacklo_epi16(r0, r1);
        let t1 = _mm256_unpacklo_epi16(r2, r3);
        let c01 = _mm256_unpacklo_epi32(t0, t1);
        let c23 = _mm256_unpackhi_epi32(t0, t1);
        let p1 = c01;
        let p0 = _mm256_unpackhi_epi64(c01, c01);
        let q0 = c23;
        let q1 = _mm256_unpackhi_epi64(c23, c23);

        let ve = _mm256_setr_m128i(_mm_set1_epi16(e0), _mm_set1_epi16(e1));
        let vi = _mm256_setr_m128i(_mm_set1_epi16(i0), _mm_set1_epi16(i1));
        let vh = _mm256_setr_m128i(_mm_set1_epi16(h0), _mm_set1_epi16(h1));

        let (op1, op0, oq0, oq1) = filter_wd4_256_avx512::<BPC>(p1, p0, q0, q1, ve, vi, vh);

        let u0 = _mm256_unpacklo_epi16(op1, op0);
        let u1 = _mm256_unpacklo_epi16(oq0, oq1);
        let w01 = _mm256_unpacklo_epi32(u0, u1);
        let w23 = _mm256_unpackhi_epi32(u0, u1);
        let w0 = w01;
        let w1 = _mm256_unpackhi_epi64(w01, w01);
        let w2 = w23;
        let w3 = _mm256_unpackhi_epi64(w23, w23);

        mem::store_u8x8(
            mem::chunk_mut::<u8, 8>(dst, off0 - 4),
            _mm256_castsi256_si128(w0),
        );
        mem::store_u8x8(
            mem::chunk_mut::<u8, 8>(dst, off0 + stride - 4),
            _mm256_castsi256_si128(w1),
        );
        mem::store_u8x8(
            mem::chunk_mut::<u8, 8>(dst, off0 + 2 * stride - 4),
            _mm256_castsi256_si128(w2),
        );
        mem::store_u8x8(
            mem::chunk_mut::<u8, 8>(dst, off0 + 3 * stride - 4),
            _mm256_castsi256_si128(w3),
        );

        mem::store_u8x8(
            mem::chunk_mut::<u8, 8>(dst, off1 - 4),
            _mm256_extracti128_si256::<1>(w0),
        );
        mem::store_u8x8(
            mem::chunk_mut::<u8, 8>(dst, off1 + stride - 4),
            _mm256_extracti128_si256::<1>(w1),
        );
        mem::store_u8x8(
            mem::chunk_mut::<u8, 8>(dst, off1 + 2 * stride - 4),
            _mm256_extracti128_si256::<1>(w2),
        );
        mem::store_u8x8(
            mem::chunk_mut::<u8, 8>(dst, off1 + 3 * stride - 4),
            _mm256_extracti128_si256::<1>(w3),
        );
    } else {
        edge_h_avx512::<BPC>(dst, off0, stride, wd, e0, i0, h0);
        edge_h_avx512::<BPC>(dst, off1, stride, wd, e1, i1, h1);
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
#[inline]
fn edge_v_avx512<const BPC: u32>(
    dst: &mut [u8],
    off: usize,
    stride: usize,
    wd: usize,
    e: i16,
    i: i16,
    h: i16,
) {
    let ve = _mm_set1_epi16(e);
    let vi = _mm_set1_epi16(i);
    let vh = _mm_set1_epi16(h);
    match wd {
        4 => {
            let p1 = load_u8x8(mem::chunk::<u8, 8>(dst, off - 2 * stride));
            let p0 = load_u8x8(mem::chunk::<u8, 8>(dst, off - stride));
            let q0 = load_u8x8(mem::chunk::<u8, 8>(dst, off));
            let q1 = load_u8x8(mem::chunk::<u8, 8>(dst, off + stride));
            let (op1, op0, oq0, oq1) = filter_wd4_128_avx512::<BPC>(p1, p0, q0, q1, ve, vi, vh);
            mem::store_u8x8(mem::chunk_mut::<u8, 8>(dst, off - 2 * stride), op1);
            mem::store_u8x8(mem::chunk_mut::<u8, 8>(dst, off - stride), op0);
            mem::store_u8x8(mem::chunk_mut::<u8, 8>(dst, off), oq0);
            mem::store_u8x8(mem::chunk_mut::<u8, 8>(dst, off + stride), oq1);
        }
        6 => {
            let p2 = load_u8x8(mem::chunk::<u8, 8>(dst, off - 3 * stride));
            let p1 = load_u8x8(mem::chunk::<u8, 8>(dst, off - 2 * stride));
            let p0 = load_u8x8(mem::chunk::<u8, 8>(dst, off - stride));
            let q0 = load_u8x8(mem::chunk::<u8, 8>(dst, off));
            let q1 = load_u8x8(mem::chunk::<u8, 8>(dst, off + stride));
            let q2 = load_u8x8(mem::chunk::<u8, 8>(dst, off + 2 * stride));
            let (op1, op0, oq0, oq1) =
                filter_wd6_128_avx512::<BPC>(p2, p1, p0, q0, q1, q2, ve, vi, vh);
            mem::store_u8x8(mem::chunk_mut::<u8, 8>(dst, off - 2 * stride), op1);
            mem::store_u8x8(mem::chunk_mut::<u8, 8>(dst, off - stride), op0);
            mem::store_u8x8(mem::chunk_mut::<u8, 8>(dst, off), oq0);
            mem::store_u8x8(mem::chunk_mut::<u8, 8>(dst, off + stride), oq1);
        }
        8 => {
            let p3 = load_u8x8(mem::chunk::<u8, 8>(dst, off - 4 * stride));
            let p2 = load_u8x8(mem::chunk::<u8, 8>(dst, off - 3 * stride));
            let p1 = load_u8x8(mem::chunk::<u8, 8>(dst, off - 2 * stride));
            let p0 = load_u8x8(mem::chunk::<u8, 8>(dst, off - stride));
            let q0 = load_u8x8(mem::chunk::<u8, 8>(dst, off));
            let q1 = load_u8x8(mem::chunk::<u8, 8>(dst, off + stride));
            let q2 = load_u8x8(mem::chunk::<u8, 8>(dst, off + 2 * stride));
            let q3 = load_u8x8(mem::chunk::<u8, 8>(dst, off + 3 * stride));
            let (op2, op1, op0, oq0, oq1, oq2) =
                filter_wd8_128_avx512::<BPC>(p3, p2, p1, p0, q0, q1, q2, q3, ve, vi, vh);
            mem::store_u8x8(mem::chunk_mut::<u8, 8>(dst, off - 3 * stride), op2);
            mem::store_u8x8(mem::chunk_mut::<u8, 8>(dst, off - 2 * stride), op1);
            mem::store_u8x8(mem::chunk_mut::<u8, 8>(dst, off - stride), op0);
            mem::store_u8x8(mem::chunk_mut::<u8, 8>(dst, off), oq0);
            mem::store_u8x8(mem::chunk_mut::<u8, 8>(dst, off + stride), oq1);
            mem::store_u8x8(mem::chunk_mut::<u8, 8>(dst, off + 2 * stride), oq2);
        }
        _ => {
            let p = [
                load_u8x8(mem::chunk::<u8, 8>(dst, off - 7 * stride)),
                load_u8x8(mem::chunk::<u8, 8>(dst, off - 6 * stride)),
                load_u8x8(mem::chunk::<u8, 8>(dst, off - 5 * stride)),
                load_u8x8(mem::chunk::<u8, 8>(dst, off - 4 * stride)),
                load_u8x8(mem::chunk::<u8, 8>(dst, off - 3 * stride)),
                load_u8x8(mem::chunk::<u8, 8>(dst, off - 2 * stride)),
                load_u8x8(mem::chunk::<u8, 8>(dst, off - stride)),
                load_u8x8(mem::chunk::<u8, 8>(dst, off)),
                load_u8x8(mem::chunk::<u8, 8>(dst, off + stride)),
                load_u8x8(mem::chunk::<u8, 8>(dst, off + 2 * stride)),
                load_u8x8(mem::chunk::<u8, 8>(dst, off + 3 * stride)),
                load_u8x8(mem::chunk::<u8, 8>(dst, off + 4 * stride)),
                load_u8x8(mem::chunk::<u8, 8>(dst, off + 5 * stride)),
                load_u8x8(mem::chunk::<u8, 8>(dst, off + 6 * stride)),
            ];
            let out = filter_wd16_128_avx512::<BPC>(&p, ve, vi, vh);
            mem::store_u8x8(mem::chunk_mut::<u8, 8>(dst, off - 6 * stride), out[0]);
            mem::store_u8x8(mem::chunk_mut::<u8, 8>(dst, off - 5 * stride), out[1]);
            mem::store_u8x8(mem::chunk_mut::<u8, 8>(dst, off - 4 * stride), out[2]);
            mem::store_u8x8(mem::chunk_mut::<u8, 8>(dst, off - 3 * stride), out[3]);
            mem::store_u8x8(mem::chunk_mut::<u8, 8>(dst, off - 2 * stride), out[4]);
            mem::store_u8x8(mem::chunk_mut::<u8, 8>(dst, off - stride), out[5]);
            mem::store_u8x8(mem::chunk_mut::<u8, 8>(dst, off), out[6]);
            mem::store_u8x8(mem::chunk_mut::<u8, 8>(dst, off + stride), out[7]);
            mem::store_u8x8(mem::chunk_mut::<u8, 8>(dst, off + 2 * stride), out[8]);
            mem::store_u8x8(mem::chunk_mut::<u8, 8>(dst, off + 3 * stride), out[9]);
            mem::store_u8x8(mem::chunk_mut::<u8, 8>(dst, off + 4 * stride), out[10]);
            mem::store_u8x8(mem::chunk_mut::<u8, 8>(dst, off + 5 * stride), out[11]);
        }
    }
}

/// 4 ardışık yatay kenar bloğunu (`gx..gx+4`, 16 piksel = 32 bayt) `wd == 4` ile 256-bit YMM'de birlikte işler.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
#[inline]
fn edge_v_quad_wd4_avx512<const BPC: u32>(
    dst: &mut [u8],
    off: usize,
    stride: usize,
    e: [i16; 4],
    i: [i16; 4],
    h: [i16; 4],
) {
    let ve = _mm256_setr_epi16(
        e[0], e[0], e[0], e[0], e[1], e[1], e[1], e[1], e[2], e[2], e[2], e[2], e[3], e[3], e[3],
        e[3],
    );
    let vi = _mm256_setr_epi16(
        i[0], i[0], i[0], i[0], i[1], i[1], i[1], i[1], i[2], i[2], i[2], i[2], i[3], i[3], i[3],
        i[3],
    );
    let vh = _mm256_setr_epi16(
        h[0], h[0], h[0], h[0], h[1], h[1], h[1], h[1], h[2], h[2], h[2], h[2], h[3], h[3], h[3],
        h[3],
    );
    let p1 = mem::load_u8x32(mem::chunk::<u8, 32>(dst, off - 2 * stride));
    let p0 = mem::load_u8x32(mem::chunk::<u8, 32>(dst, off - stride));
    let q0 = mem::load_u8x32(mem::chunk::<u8, 32>(dst, off));
    let q1 = mem::load_u8x32(mem::chunk::<u8, 32>(dst, off + stride));
    let (op1, op0, oq0, oq1) = filter_wd4_256_avx512::<BPC>(p1, p0, q0, q1, ve, vi, vh);
    mem::store_u8x32(mem::chunk_mut::<u8, 32>(dst, off - 2 * stride), op1);
    mem::store_u8x32(mem::chunk_mut::<u8, 32>(dst, off - stride), op0);
    mem::store_u8x32(mem::chunk_mut::<u8, 32>(dst, off), oq0);
    mem::store_u8x32(mem::chunk_mut::<u8, 32>(dst, off + stride), oq1);
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
#[inline]
fn edge_v_pair_avx512<const BPC: u32>(
    dst: &mut [u8],
    off: usize,
    stride: usize,
    wd: usize,
    e0: i16,
    i0: i16,
    h0: i16,
    e1: i16,
    i1: i16,
    h1: i16,
) {
    let ve = _mm_setr_epi16(e0, e0, e0, e0, e1, e1, e1, e1);
    let vi = _mm_setr_epi16(i0, i0, i0, i0, i1, i1, i1, i1);
    let vh = _mm_setr_epi16(h0, h0, h0, h0, h1, h1, h1, h1);
    match wd {
        4 => {
            let p1 = mem::load_u8x16(mem::chunk::<u8, 16>(dst, off - 2 * stride));
            let p0 = mem::load_u8x16(mem::chunk::<u8, 16>(dst, off - stride));
            let q0 = mem::load_u8x16(mem::chunk::<u8, 16>(dst, off));
            let q1 = mem::load_u8x16(mem::chunk::<u8, 16>(dst, off + stride));
            let (op1, op0, oq0, oq1) = filter_wd4_128_avx512::<BPC>(p1, p0, q0, q1, ve, vi, vh);
            mem::store_u8x16(mem::chunk_mut::<u8, 16>(dst, off - 2 * stride), op1);
            mem::store_u8x16(mem::chunk_mut::<u8, 16>(dst, off - stride), op0);
            mem::store_u8x16(mem::chunk_mut::<u8, 16>(dst, off), oq0);
            mem::store_u8x16(mem::chunk_mut::<u8, 16>(dst, off + stride), oq1);
        }
        6 => {
            let p2 = mem::load_u8x16(mem::chunk::<u8, 16>(dst, off - 3 * stride));
            let p1 = mem::load_u8x16(mem::chunk::<u8, 16>(dst, off - 2 * stride));
            let p0 = mem::load_u8x16(mem::chunk::<u8, 16>(dst, off - stride));
            let q0 = mem::load_u8x16(mem::chunk::<u8, 16>(dst, off));
            let q1 = mem::load_u8x16(mem::chunk::<u8, 16>(dst, off + stride));
            let q2 = mem::load_u8x16(mem::chunk::<u8, 16>(dst, off + 2 * stride));
            let (op1, op0, oq0, oq1) =
                filter_wd6_128_avx512::<BPC>(p2, p1, p0, q0, q1, q2, ve, vi, vh);
            mem::store_u8x16(mem::chunk_mut::<u8, 16>(dst, off - 2 * stride), op1);
            mem::store_u8x16(mem::chunk_mut::<u8, 16>(dst, off - stride), op0);
            mem::store_u8x16(mem::chunk_mut::<u8, 16>(dst, off), oq0);
            mem::store_u8x16(mem::chunk_mut::<u8, 16>(dst, off + stride), oq1);
        }
        8 => {
            let p3 = mem::load_u8x16(mem::chunk::<u8, 16>(dst, off - 4 * stride));
            let p2 = mem::load_u8x16(mem::chunk::<u8, 16>(dst, off - 3 * stride));
            let p1 = mem::load_u8x16(mem::chunk::<u8, 16>(dst, off - 2 * stride));
            let p0 = mem::load_u8x16(mem::chunk::<u8, 16>(dst, off - stride));
            let q0 = mem::load_u8x16(mem::chunk::<u8, 16>(dst, off));
            let q1 = mem::load_u8x16(mem::chunk::<u8, 16>(dst, off + stride));
            let q2 = mem::load_u8x16(mem::chunk::<u8, 16>(dst, off + 2 * stride));
            let q3 = mem::load_u8x16(mem::chunk::<u8, 16>(dst, off + 3 * stride));
            let (op2, op1, op0, oq0, oq1, oq2) =
                filter_wd8_128_avx512::<BPC>(p3, p2, p1, p0, q0, q1, q2, q3, ve, vi, vh);
            mem::store_u8x16(mem::chunk_mut::<u8, 16>(dst, off - 3 * stride), op2);
            mem::store_u8x16(mem::chunk_mut::<u8, 16>(dst, off - 2 * stride), op1);
            mem::store_u8x16(mem::chunk_mut::<u8, 16>(dst, off - stride), op0);
            mem::store_u8x16(mem::chunk_mut::<u8, 16>(dst, off), oq0);
            mem::store_u8x16(mem::chunk_mut::<u8, 16>(dst, off + stride), oq1);
            mem::store_u8x16(mem::chunk_mut::<u8, 16>(dst, off + 2 * stride), oq2);
        }
        _ => {
            let p = [
                mem::load_u8x16(mem::chunk::<u8, 16>(dst, off - 7 * stride)),
                mem::load_u8x16(mem::chunk::<u8, 16>(dst, off - 6 * stride)),
                mem::load_u8x16(mem::chunk::<u8, 16>(dst, off - 5 * stride)),
                mem::load_u8x16(mem::chunk::<u8, 16>(dst, off - 4 * stride)),
                mem::load_u8x16(mem::chunk::<u8, 16>(dst, off - 3 * stride)),
                mem::load_u8x16(mem::chunk::<u8, 16>(dst, off - 2 * stride)),
                mem::load_u8x16(mem::chunk::<u8, 16>(dst, off - stride)),
                mem::load_u8x16(mem::chunk::<u8, 16>(dst, off)),
                mem::load_u8x16(mem::chunk::<u8, 16>(dst, off + stride)),
                mem::load_u8x16(mem::chunk::<u8, 16>(dst, off + 2 * stride)),
                mem::load_u8x16(mem::chunk::<u8, 16>(dst, off + 3 * stride)),
                mem::load_u8x16(mem::chunk::<u8, 16>(dst, off + 4 * stride)),
                mem::load_u8x16(mem::chunk::<u8, 16>(dst, off + 5 * stride)),
                mem::load_u8x16(mem::chunk::<u8, 16>(dst, off + 6 * stride)),
            ];
            let out = filter_wd16_128_avx512::<BPC>(&p, ve, vi, vh);
            mem::store_u8x16(mem::chunk_mut::<u8, 16>(dst, off - 6 * stride), out[0]);
            mem::store_u8x16(mem::chunk_mut::<u8, 16>(dst, off - 5 * stride), out[1]);
            mem::store_u8x16(mem::chunk_mut::<u8, 16>(dst, off - 4 * stride), out[2]);
            mem::store_u8x16(mem::chunk_mut::<u8, 16>(dst, off - 3 * stride), out[3]);
            mem::store_u8x16(mem::chunk_mut::<u8, 16>(dst, off - 2 * stride), out[4]);
            mem::store_u8x16(mem::chunk_mut::<u8, 16>(dst, off - stride), out[5]);
            mem::store_u8x16(mem::chunk_mut::<u8, 16>(dst, off), out[6]);
            mem::store_u8x16(mem::chunk_mut::<u8, 16>(dst, off + stride), out[7]);
            mem::store_u8x16(mem::chunk_mut::<u8, 16>(dst, off + 2 * stride), out[8]);
            mem::store_u8x16(mem::chunk_mut::<u8, 16>(dst, off + 3 * stride), out[9]);
            mem::store_u8x16(mem::chunk_mut::<u8, 16>(dst, off + 4 * stride), out[10]);
            mem::store_u8x16(mem::chunk_mut::<u8, 16>(dst, off + 5 * stride), out[11]);
        }
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
fn lpf_h_sb_16bpc_avx512_giris<const BPC: u32, const PLANE: usize>(
    dst: &mut [u8],
    stride: usize,
    mk: MaskKaynak<'_>,
    level: &[[u8; 4]],
    lvl_stride: usize,
    lvl_idx: usize,
    lut: &LimLut,
    w4: usize,
    y0: usize,
    count: usize,
) {
    let shift = BPC - 8;
    let tabs = (count >= 4).then(|| GenisTablo16::yeni(lut));
    // Tek sütundaki `gy_chunk..gy_chunk + n_units` birimlerinin eski (kenar
    // başına) yolu.
    macro_rules! eski_parca {
        ($gx:expr, $gy_chunk:expr, $n_units:expr) => {{
            let (gx, gy_chunk, n_units) = ($gx, $gy_chunk, $n_units);
            let y_end = gy_chunk + n_units;
            let mut gy = gy_chunk;
            while gy < y_end {
                let v0 = mk.kod(0, gy, gx);
                if v0 == 0 {
                    gy += 1;
                    continue;
                }
                let l0 = level_or(
                    level,
                    gy * lvl_stride + gx,
                    gy * lvl_stride + gx - 1,
                    lvl_idx,
                );
                if l0 == 0 || l0 >= 64 {
                    gy += 1;
                    continue;
                }
                let wd0 = if PLANE == 0 {
                    if v0 > 3 {
                        gy += 1;
                        continue;
                    }
                    4usize << (v0 - 1)
                } else {
                    if v0 > 2 {
                        gy += 1;
                        continue;
                    }
                    4 + 2 * usize::from(v0 - 1)
                };
                if gx == 1 && wd0 > 8 {
                    gy += 1;
                    continue;
                }
                let off0 = gy * 4 * stride + gx * 8;
                if wd0 >= 16 && off0 + 3 * stride + 14 > dst.len() {
                    gy += 1;
                    continue;
                }
                let e0 = (lut.e[l0] << shift) as i16;
                let i0 = (lut.i[l0] << shift) as i16;
                let h0 = (((l0 >> 4) as i32) << shift) as i16;

                if wd0 == 4 && gy + 1 < y_end && mk.kod(0, gy + 1, gx) == v0 {
                    let l1 = level_or(
                        level,
                        (gy + 1) * lvl_stride + gx,
                        (gy + 1) * lvl_stride + gx - 1,
                        lvl_idx,
                    );
                    if l1 > 0 && l1 < 64 {
                        let off1 = (gy + 1) * 4 * stride + gx * 8;
                        let e1 = (lut.e[l1] << shift) as i16;
                        let i1 = (lut.i[l1] << shift) as i16;
                        let h1 = (((l1 >> 4) as i32) << shift) as i16;
                        edge_h_pair_avx512::<BPC>(
                            dst, off0, off1, stride, 4, e0, i0, h0, e1, i1, h1,
                        );
                        gy += 2;
                        continue;
                    }
                }

                edge_h_avx512::<BPC>(dst, off0, stride, wd0, e0, i0, h0);
                gy += 1;
            }
        }};
    }
    if let Some(tabs) = tabs.as_ref() {
        // Satır parçaları birbirinden bağımsızdır; her parçada sütunlar soldan
        // sağa işlenir. 16 sütunluk karonun maske/seviye değerleri tek
        // devrikle toplanır (bkz. `lf_avx512::h_tile_topla`).
        let mut gy_chunk = y0;
        while gy_chunk < y0 + count {
            let n_units = (y0 + count - gy_chunk).min(8);
            let mut gx0 = 1;
            while gx0 < w4 {
                // Karolar 16 sütuna hizalıdır (ilk karo 1..16): bölge sınırını aşmazlar.
                let ncols = (w4 - gx0).min(16 - (gx0 & 15));
                // Bit maskesi: karonun sütun kodu bitleri bir kez okunur; kenar taşıyan
                // sütun yoksa seviye toplama atlanır.
                let mut kw = [[0u32; 16]; 3];
                let mut nz = (1u32 << ncols) - 1;
                if let Some(bm) = &mk.bit {
                    nz &= bm.sutun_karo(gx0, gy_chunk, n_units, &mut kw);
                    if nz == 0 {
                        gx0 += ncols;
                        continue;
                    }
                }
                let mut zr = [_mm512_setzero_si512(); 16];
                let tile = n_units >= 4
                    && super::lf_avx512::h_tile_topla(
                        &mk, level, lvl_stride, lvl_idx, gx0, gy_chunk, n_units, &mut zr,
                    );
                let mut it = if mk.bit.is_some() {
                    nz
                } else {
                    (1u32 << ncols) - 1
                };
                while it != 0 {
                    let c = it.trailing_zeros() as usize;
                    it &= it - 1;
                    let gx = gx0 + c;
                    let ok = if tile {
                        let z = zr[c];
                        // Maske kodu hep sıfırsa süzülecek kenar yok: çağrı atlanır.
                        let m = match &mk.bit {
                            Some(_) => kod128([kw[0][c], kw[1][c], kw[2][c]]),
                            None => _mm512_castsi512_si128(z),
                        };
                        if _mm_test_all_zeros(m, m) != 0 {
                            true
                        } else {
                            lpf_h_genis16_govde::<BPC, PLANE>(
                                dst,
                                stride,
                                tabs,
                                gx,
                                gy_chunk,
                                n_units,
                                m,
                                _mm512_extracti32x4_epi32::<1>(z),
                                _mm512_extracti32x4_epi32::<2>(z),
                            )
                        }
                    } else {
                        n_units >= 4
                            && lpf_h_genis16::<BPC, PLANE>(
                                dst, stride, &mk, level, lvl_stride, lvl_idx, tabs, gx, gy_chunk,
                                n_units,
                            )
                    };
                    if !ok {
                        eski_parca!(gx, gy_chunk, n_units);
                    }
                }
                gx0 += ncols;
            }
            gy_chunk += n_units;
        }
        return;
    }
    for gx in 1..w4 {
        eski_parca!(gx, y0, count);
    }
}

/// Ortak 16 bpc süzgeç gövdesi: çağrı yerinde açılır ki 14 sütun
/// yazmaçlarda kalsın. `BPC` ve `PLANE` çağrı yerinin genel parametreleridir.
macro_rules! genis16_suz_govde {
    ($o:expr, $e:expr, $iv:expr, $h:expr, $act:expr, $wide:expr, $w16:expr) => {{
        let o: &mut [__m512i; 14] = $o;
        let (e, iv, h, act, wide, w16): (__m512i, __m512i, __m512i, u32, u32, u32) =
            ($e, $iv, $h, $act, $wide, $w16);
        'genis16: {
            let r = &*o;
            let (p3, p2, p1, p0) = (r[3], r[4], r[5], r[6]);
            let (q0, q1, q2, q3) = (r[7], r[8], r[9], r[10]);
            let (p6, p5, p4, q4, q5, q6) = (r[0], r[1], r[2], r[11], r[12], r[13]);
            let f = _mm512_set1_epi16(1 << (BPC - 8));
            let le = |a: __m512i, b: __m512i| _mm512_cmple_epi16_mask(a, b);
            let ap1p0 = fark16(p1, p0);
            let aq1q0 = fark16(q1, q0);
            let ap0q0 = fark16(p0, q0);
            let half = _mm512_srli_epi16::<1>(fark16(p1, q1));
            let mut fm = le(ap1p0, iv)
                & le(aq1q0, iv)
                & le(_mm512_add_epi16(_mm512_add_epi16(ap0q0, ap0q0), half), e)
                & act;
            let mut flat8in = 0u32;
            if wide != 0 {
                let c6 = le(fark16(p2, p1), iv) & le(fark16(q2, q1), iv);
                let mut f_in =
                    le(fark16(p2, p0), f) & le(ap1p0, f) & le(aq1q0, f) & le(fark16(q2, q0), f);
                let c = if PLANE == 0 {
                    f_in &= le(fark16(p3, p0), f) & le(fark16(q3, q0), f);
                    c6 & le(fark16(p3, p2), iv) & le(fark16(q3, q2), iv)
                } else {
                    c6
                };
                fm &= !wide | c;
                flat8in = f_in & wide;
            }
            if fm == 0 {
                break 'genis16 (0, 0);
            }
            let mut use16 = 0u32;
            if w16 != 0 {
                let f_out = le(fark16(p6, p0), f)
                    & le(fark16(p5, p0), f)
                    & le(fark16(p4, p0), f)
                    & le(fark16(q4, q0), f)
                    & le(fark16(q5, q0), f)
                    & le(fark16(q6, q0), f);
                use16 = fm & w16 & flat8in & f_out;
            }
            let use_flat = fm & wide & flat8in & !use16;
            let use4 = fm & !use16 & !use_flat;
            if use4 != 0 {
                genis16_dar::<BPC>(o, h, use4);
            }
            if use_flat != 0 {
                if PLANE == 0 {
                    genis16_duz8(o, use_flat);
                } else {
                    genis16_duz6(o, use_flat);
                }
            }
            if use16 != 0 {
                genis16_duz16(o, use16);
                (1, 13)
            } else if use_flat != 0 {
                if PLANE == 0 { (4, 10) } else { (5, 9) }
            } else {
                (5, 9)
            }
        }
    }};
}

/// [`genis16_suz_govde`]'in işlev hâli: v yolunda iç içe açılım daha
/// yavaştır (yazmaç baskısı), satır dışı tutulur.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
#[inline(never)]
fn genis16_suz<const BPC: u32, const PLANE: usize>(
    o: &mut [__m512i; 14],
    e: __m512i,
    iv: __m512i,
    h: __m512i,
    act: u32,
    wide: u32,
    w16: u32,
) -> (usize, usize) {
    genis16_suz_govde!(o, e, iv, h, act, wide, w16)
}

/// Dört 128 bit şeritte aynı anda 8×8 `u16` devrik (şerit içi; iki kez
/// uygulanınca kimlik). Makro: işlev olarak satır dışı kalırsa dizi yığına iner.
macro_rules! devrik8x16 {
    ($a:expr) => {{
        let a: &mut [__m512i; 8] = $a;
        let mut t = *a;
        for i in 0..4 {
            t[i] = _mm512_unpacklo_epi16(a[2 * i], a[2 * i + 1]);
            t[i + 4] = _mm512_unpackhi_epi16(a[2 * i], a[2 * i + 1]);
        }
        let mut u = t;
        for j in 0..2 {
            for k in 0..2 {
                let (x, y) = (t[4 * j + 2 * k], t[4 * j + 2 * k + 1]);
                u[4 * j + k] = _mm512_unpacklo_epi32(x, y);
                u[4 * j + 2 + k] = _mm512_unpackhi_epi32(x, y);
            }
        }
        for p in 0..4 {
            let (x, y) = (u[2 * p], u[2 * p + 1]);
            a[2 * p] = _mm512_unpacklo_epi64(x, y);
            a[2 * p + 1] = _mm512_unpackhi_epi64(x, y);
        }
    }};
}

/// Bir sütundaki en çok 8 birimin maske/seviye değerlerini birim başına
/// toplar (eski yol) ve [`lpf_h_genis16_govde`]'yi çağırır; karo yolu
/// toplamayı 16 sütun için tek devrikle yapar, bu işlev karo sınır
/// denetimini geçemeyen parçalar içindir.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
#[inline]
fn lpf_h_genis16<const BPC: u32, const PLANE: usize>(
    dst: &mut [u8],
    stride: usize,
    mk: &MaskKaynak<'_>,
    level: &[[u8; 4]],
    lvl_stride: usize,
    lvl_idx: usize,
    tabs: &GenisTablo16,
    gx: usize,
    gy0: usize,
    n_units: usize,
) -> bool {
    let mut mb = [0u8; 16];
    let mut cb = [0u8; 16];
    let mut pb = [0u8; 16];
    for k in 0..n_units {
        let gy = gy0 + k;
        mb[k] = mk.kod(0, gy, gx);
        let lv = &level[gy * lvl_stride + gx - 1..gy * lvl_stride + gx + 1];
        pb[k] = lv[0][lvl_idx];
        cb[k] = lv[1][lvl_idx];
    }
    lpf_h_genis16_govde::<BPC, PLANE>(
        dst,
        stride,
        tabs,
        gx,
        gy0,
        n_units,
        mem::load_u8x16(&mb),
        mem::load_u8x16(&cb),
        mem::load_u8x16(&pb),
    )
}

/// Bir sütundaki en çok 8 birimi (32 satır) dikey kenarda süzer: satırlar
/// 32 bayt (16 piksel) okunur, şerit içi 8×8 `u16` devrikle sütun
/// vektörlerine çevrilir ve ortak 16 bit gövdeyle süzülür. `mv16`/`lc16`/
/// `lp16`: birim başına maske kodu, mevcut ve önceki sütun seviyesi (ilk
/// `n_units` bayt; sonrası sıfır). Erişim sınırın dışına taşacaksa `false`
/// döner.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
#[inline]
fn lpf_h_genis16_govde<const BPC: u32, const PLANE: usize>(
    dst: &mut [u8],
    stride: usize,
    tabs: &GenisTablo16,
    gx: usize,
    gy0: usize,
    n_units: usize,
    mv16: __m128i,
    lc16: __m128i,
    lp16: __m128i,
) -> bool {
    // Satır sayısı 8'in katı olan parçalar için sabit `NL`'li ayrı gövdeler
    // (8 bit eşi gibi): yükleme/saklama dalları derleme zamanında çözülür.
    macro_rules! cagri {
        ($nl:literal) => {
            lpf_h_genis16_govde_nl::<BPC, PLANE, $nl>(
                dst, stride, tabs, gx, gy0, n_units, mv16, lc16, lp16,
            )
        };
    }
    match n_units {
        4 => cagri!(2),
        6 => cagri!(3),
        8 => cagri!(4),
        _ => cagri!(0),
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
#[inline(never)]
fn lpf_h_genis16_govde_nl<const BPC: u32, const PLANE: usize, const NL: usize>(
    dst: &mut [u8],
    stride: usize,
    tabs: &GenisTablo16,
    gx: usize,
    gy0: usize,
    n_units: usize,
    mv16: __m128i,
    lc16: __m128i,
    lp16: __m128i,
) -> bool {
    let x = 4 * gx;
    let n_rows = if NL == 0 { 4 * n_units } else { 8 * NL };
    let row0 = 4 * gy0;
    if stride > (1 << 40) || x < 8 || (row0 + n_rows - 1) * stride + 2 * (x + 8) > dst.len() {
        return false;
    }
    let max_v: i8 = if PLANE == 0 { 3 } else { 2 };
    if _mm_test_all_zeros(mv16, mv16) != 0 {
        return true;
    }
    let z = _mm512_setzero_si512();
    let mv = _mm512_zextsi128_si512(mv16);
    let lc = _mm512_zextsi128_si512(lc16);
    let lp = _mm512_zextsi128_si512(lp16);
    let lv = _mm512_mask_blend_epi8(_mm512_cmpeq_epi8_mask(lc, z), lc, lp);
    let active = _mm512_cmpneq_epi8_mask(mv, z)
        & _mm512_cmple_epu8_mask(mv, _mm512_set1_epi8(max_v))
        & _mm512_cmpneq_epi8_mask(lv, z)
        & _mm512_cmplt_epu8_mask(lv, _mm512_set1_epi8(64));
    if active == 0 {
        return true;
    }
    let l = _mm512_maskz_mov_epi8(active, lv);
    let sh = _mm_cvtsi32_si128((BPC - 8) as i32);
    let yay = mem::load_u8x64(&BIRIM_YAY16);
    let w16 = |v8: __m512i| -> __m512i {
        _mm512_permutexvar_epi16(yay, _mm512_cvtepu8_epi16(_mm512_castsi512_si256(v8)))
    };
    let e = _mm512_sll_epi16(
        w16(_mm512_permutexvar_epi8(l, mem::load_u8x64(&tabs.e))),
        sh,
    );
    let iv = _mm512_sll_epi16(
        w16(_mm512_permutexvar_epi8(l, mem::load_u8x64(&tabs.i))),
        sh,
    );
    let h = _mm512_sll_epi16(
        w16(_mm512_permutexvar_epi8(l, mem::load_u8x64(&tabs.h))),
        sh,
    );
    let code = w16(_mm512_maskz_mov_epi8(active, mv));
    let px_mask: u32 = if n_rows == 32 {
        u32::MAX
    } else {
        (1u32 << n_rows) - 1
    };
    let act = _mm512_cmpneq_epi16_mask(code, z) & px_mask;
    let wide = _mm512_cmpge_epu16_mask(code, _mm512_set1_epi16(2)) & px_mask;
    let w16m = if PLANE == 0 {
        _mm512_cmpeq_epi16_mask(code, _mm512_set1_epi16(3)) & px_mask
    } else {
        0
    };
    // --- satırları yükle ve devir --------------------------------------------
    let base = row0 * stride + 2 * (x - 8);
    let half_at =
        |j: usize, h: usize| mem::load_u8x16(mem::chunk::<u8, 16>(dst, base + j * stride + 16 * h));
    let mut lo = [z; 8];
    let mut hi = [z; 8];
    // 8 satırın katı parçalar (16/24/32 satır) tek dilimden ve satır başına
    // dalsız yüklenir (`NL` = 128 bitlik şerit sayısı); diğerleri dallı genel
    // yoldan geçer.
    macro_rules! yukle_nl {
        ($nl:literal) => {{
            // Satırlar `Pencere` imleciyle dörder satırlık gruplar hâlinde sırayla
            // tüketilir (satır başına çarpma yok); her satır 32 bayt = iki 16 baytlık yarı.
            let Some(pw) = mem::Pencere::yeni(dst, base, stride, 8 * $nl, 32) else {
                return false;
            };
            let mut im = pw.imlec::<32>(0);
            macro_rules! lane {
                ($l:literal) => {{
                    macro_rules! grup {
                        ($g:literal) => {{
                            let rows = im.satirlar::<4, 32>();
                            for (i, row) in rows.into_iter().enumerate() {
                                let r = 4 * $g + i;
                                let (a, b) = (
                                    mem::load_u8x16(row.first_chunk::<16>().unwrap()),
                                    mem::load_u8x16(row.last_chunk::<16>().unwrap()),
                                );
                                if $l == 0 {
                                    lo[r] = _mm512_castsi128_si512(a);
                                    hi[r] = _mm512_castsi128_si512(b);
                                } else {
                                    lo[r] = _mm512_inserti32x4::<$l>(lo[r], a);
                                    hi[r] = _mm512_inserti32x4::<$l>(hi[r], b);
                                }
                            }
                        }};
                    }
                    grup!(0);
                    grup!(1);
                }};
            }
            lane!(0);
            lane!(1);
            if $nl > 2 {
                lane!(2);
            }
            if $nl > 3 {
                lane!(3);
            }
        }};
    }
    match NL {
        2 => yukle_nl!(2),
        3 => yukle_nl!(3),
        4 => yukle_nl!(4),
        _ => {
            for r in 0..8 {
                for (hh, dst_arr) in [(0usize, &mut lo), (1usize, &mut hi)] {
                    let mut v = z;
                    if r < n_rows {
                        v = _mm512_castsi128_si512(half_at(r, hh));
                    }
                    if 8 + r < n_rows {
                        v = _mm512_inserti32x4::<1>(v, half_at(8 + r, hh));
                    }
                    if 16 + r < n_rows {
                        v = _mm512_inserti32x4::<2>(v, half_at(16 + r, hh));
                    }
                    if 24 + r < n_rows {
                        v = _mm512_inserti32x4::<3>(v, half_at(24 + r, hh));
                    }
                    dst_arr[r] = v;
                }
            }
        }
    }
    devrik8x16!(&mut lo);
    devrik8x16!(&mut hi);
    // Sütunlar: lo[c] = sütun c (x−8+c), hi[c] = sütun 8+c.
    let mut col = [
        lo[1], lo[2], lo[3], lo[4], lo[5], lo[6], lo[7], hi[0], hi[1], hi[2], hi[3], hi[4], hi[5],
        hi[6],
    ];
    let (w0, w1) = genis16_suz_govde!(&mut col, e, iv, h, act, wide, w16m);
    if w0 >= w1 {
        return true;
    }
    // Yazmaç taşımaları; dilim kopyası `memcpy` çağrısına dönüşebiliyor.
    #[allow(clippy::manual_memcpy)]
    for k in 0..7 {
        lo[1 + k] = col[k];
        hi[k] = col[7 + k];
    }
    devrik8x16!(&mut lo);
    devrik8x16!(&mut hi);
    macro_rules! sakla_nl {
        ($nl:literal) => {{
            let Some(mut pw) = mem::PencereMut::yeni(dst, base, stride, 8 * $nl, 32) else {
                return false;
            };
            let mut im = pw.imlec::<32>(0);
            macro_rules! lane {
                ($l:literal) => {{
                    macro_rules! grup {
                        ($g:literal) => {{
                            let rows = im.satirlar_mut::<4, 32>();
                            for (i, row) in rows.into_iter().enumerate() {
                                let r = 4 * $g + i;
                                let (va, vb) = (lo[r], hi[r]);
                                let (a, b) = row.split_at_mut(16);
                                mem::store_u8x16(
                                    a.first_chunk_mut::<16>().unwrap(),
                                    if $l == 0 {
                                        _mm512_castsi512_si128(va)
                                    } else {
                                        _mm512_extracti32x4_epi32::<$l>(va)
                                    },
                                );
                                mem::store_u8x16(
                                    b.first_chunk_mut::<16>().unwrap(),
                                    if $l == 0 {
                                        _mm512_castsi512_si128(vb)
                                    } else {
                                        _mm512_extracti32x4_epi32::<$l>(vb)
                                    },
                                );
                            }
                        }};
                    }
                    grup!(0);
                    grup!(1);
                }};
            }
            lane!(0);
            lane!(1);
            if $nl > 2 {
                lane!(2);
            }
            if $nl > 3 {
                lane!(3);
            }
        }};
    }
    match NL {
        2 => sakla_nl!(2),
        3 => sakla_nl!(3),
        4 => sakla_nl!(4),
        _ => {
            for r in 0..8 {
                for (hh, src_arr) in [(0usize, &lo), (1usize, &hi)] {
                    let v = src_arr[r];
                    let mut put = |j: usize, x: __m128i| {
                        mem::store_u8x16(
                            mem::chunk_mut::<u8, 16>(dst, base + j * stride + 16 * hh),
                            x,
                        );
                    };
                    if r < n_rows {
                        put(r, _mm512_castsi512_si128(v));
                    }
                    if 8 + r < n_rows {
                        put(8 + r, _mm512_extracti32x4_epi32::<1>(v));
                    }
                    if 16 + r < n_rows {
                        put(16 + r, _mm512_extracti32x4_epi32::<2>(v));
                    }
                    if 24 + r < n_rows {
                        put(24 + r, _mm512_extracti32x4_epi32::<3>(v));
                    }
                }
            }
        }
    }
    true
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
fn lpf_v_sb_16bpc_avx512_giris<const BPC: u32, const PLANE: usize>(
    dst: &mut [u8],
    stride: usize,
    mk: MaskKaynak<'_>,
    level: &[[u8; 4]],
    lvl_stride: usize,
    lvl_idx: usize,
    lut: &LimLut,
    w4: usize,
    y0: usize,
    count: usize,
) {
    let shift = BPC - 8;
    let tabs = GenisTablo16::yeni(lut);
    for gy in y0..y0 + count {
        if gy == 0 {
            continue;
        }
        let mut gx_chunk = 0usize;
        // Bölge sütununun sınıf bitleri (satır `gy`): bölge başına bir kez okunur.
        let mut bolge: (usize, [u32; 3]) = (usize::MAX, [0; 3]);
        while gx_chunk < w4 {
            let n_units = (w4 - gx_chunk).min(8);
            let gx_end = gx_chunk + n_units;
            // Parçada hiç kenar yoksa (maske kodları sıfır) satır dışı çağrı atlanır:
            // çağrı da hemen `true` dönerdi.
            let m128 = if let Some(bm) = &mk.bit {
                let rx = gx_chunk >> bm.shx;
                if bolge.0 != rx {
                    bolge = (rx, bm.satir_bolge(gy, rx));
                }
                if bolge.1[0] | bolge.1[1] | bolge.1[2] == 0 {
                    // Bölge satırında hiç kenar yok: bölgenin kalanı atlanır.
                    gx_chunk = (rx + 1) << bm.shx;
                    continue;
                }
                let sh = gx_chunk & ((1usize << bm.shx) - 1);
                let valid = (1u32 << n_units) - 1;
                let w = [
                    (bolge.1[0] >> sh) & valid,
                    (bolge.1[1] >> sh) & valid,
                    (bolge.1[2] >> sh) & valid,
                ];
                if w[0] | w[1] | w[2] == 0 {
                    gx_chunk = gx_end;
                    continue;
                }
                kod128(w)
            } else {
                let mseg = &mk.bayt[gy * mk.adim + gx_chunk..gy * mk.adim + gx_end];
                let mut b = [0u8; 16];
                b[..n_units].copy_from_slice(mseg);
                if u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]) == 0 {
                    gx_chunk = gx_end;
                    continue;
                }
                mem::load_u8x16(&b)
            };
            if lpf_v_genis16::<BPC, PLANE>(
                dst,
                stride,
                m128,
                level,
                gy * lvl_stride + gx_chunk,
                (gy - 1) * lvl_stride + gx_chunk,
                lvl_idx,
                &tabs,
                gy,
                gx_chunk * 4,
                n_units,
            ) {
                gx_chunk = gx_end;
                continue;
            }
            let w4 = gx_end;
            let mut gx = gx_chunk;
            while gx < w4 {
                let v0 = mk.kod(1, gy, gx);
                if v0 == 0 {
                    gx += 1;
                    continue;
                }
                let l0 = level_or(
                    level,
                    gy * lvl_stride + gx,
                    (gy - 1) * lvl_stride + gx,
                    lvl_idx,
                );
                if l0 == 0 || l0 >= 64 {
                    gx += 1;
                    continue;
                }
                let wd0 = if PLANE == 0 {
                    if v0 > 3 {
                        gx += 1;
                        continue;
                    }
                    4usize << (v0 - 1)
                } else {
                    if v0 > 2 {
                        gx += 1;
                        continue;
                    }
                    4 + 2 * usize::from(v0 - 1)
                };
                if gy == 1 && wd0 > 8 {
                    gx += 1;
                    continue;
                }
                let off0 = gy * 4 * stride + gx * 8;
                if wd0 >= 16 && off0 + 6 * stride + 8 > dst.len() {
                    gx += 1;
                    continue;
                }
                let e0 = (lut.e[l0] << shift) as i16;
                let i0 = (lut.i[l0] << shift) as i16;
                let h0 = (((l0 >> 4) as i32) << shift) as i16;

                if wd0 == 4
                    && gx + 3 < w4
                    && mk.kod(1, gy, gx + 1) == v0
                    && mk.kod(1, gy, gx + 2) == v0
                    && mk.kod(1, gy, gx + 3) == v0
                {
                    let l1 = level_or(
                        level,
                        gy * lvl_stride + gx + 1,
                        (gy - 1) * lvl_stride + gx + 1,
                        lvl_idx,
                    );
                    let l2 = level_or(
                        level,
                        gy * lvl_stride + gx + 2,
                        (gy - 1) * lvl_stride + gx + 2,
                        lvl_idx,
                    );
                    let l3 = level_or(
                        level,
                        gy * lvl_stride + gx + 3,
                        (gy - 1) * lvl_stride + gx + 3,
                        lvl_idx,
                    );
                    if l1 > 0 && l1 < 64 && l2 > 0 && l2 < 64 && l3 > 0 && l3 < 64 {
                        let e = [
                            e0,
                            (lut.e[l1] << shift) as i16,
                            (lut.e[l2] << shift) as i16,
                            (lut.e[l3] << shift) as i16,
                        ];
                        let i = [
                            i0,
                            (lut.i[l1] << shift) as i16,
                            (lut.i[l2] << shift) as i16,
                            (lut.i[l3] << shift) as i16,
                        ];
                        let h = [
                            h0,
                            (((l1 >> 4) as i32) << shift) as i16,
                            (((l2 >> 4) as i32) << shift) as i16,
                            (((l3 >> 4) as i32) << shift) as i16,
                        ];
                        edge_v_quad_wd4_avx512::<BPC>(dst, off0, stride, e, i, h);
                        gx += 4;
                        continue;
                    }
                }

                if gx + 1 < w4
                    && mk.kod(1, gy, gx + 1) == v0
                    && (wd0 < 16 || off0 + 6 * stride + 16 <= dst.len())
                {
                    let l1 = level_or(
                        level,
                        gy * lvl_stride + gx + 1,
                        (gy - 1) * lvl_stride + gx + 1,
                        lvl_idx,
                    );
                    if l1 > 0 && l1 < 64 {
                        let e1 = (lut.e[l1] << shift) as i16;
                        let i1 = (lut.i[l1] << shift) as i16;
                        let h1 = (((l1 >> 4) as i32) << shift) as i16;
                        edge_v_pair_avx512::<BPC>(dst, off0, stride, wd0, e0, i0, h0, e1, i1, h1);
                        gx += 2;
                        continue;
                    }
                }

                edge_v_avx512::<BPC>(dst, off0, stride, wd0, e0, i0, h0);
                gx += 1;
            }
            gx_chunk = gx_end;
        }
    }
}

// ---------------------------------------------------------------------------
// Geniş (32 şeritli, 16 bit) yatay kenar çekirdeği: bir kenar satırındaki
// 8 birim (32 piksel) tek geçişte süzülür (8 bpc çekirdeğinin 16 bit eşi).
// ---------------------------------------------------------------------------

/// Seviye → `E`/`I`/`H` bayt tabloları (kaydırmadan önce, seviye `< 64`).
struct GenisTablo16 {
    e: [u8; 64],
    i: [u8; 64],
    h: [u8; 64],
}

impl GenisTablo16 {
    fn yeni(lut: &LimLut) -> Self {
        let mut e = [0u8; 64];
        let mut i = [0u8; 64];
        let mut h = [0u8; 64];
        for l in 0..64 {
            e[l] = lut.e[l].clamp(0, 255) as u8;
            i[l] = lut.i[l].clamp(0, 255) as u8;
            h[l] = (l >> 4) as u8;
        }
        Self { e, i, h }
    }
}

/// `[0, 4, 8, …, 60]`: dört baytlık seviye hücrelerinden birini seçer.
const fn lvl_sec16() -> [u8; 64] {
    let mut v = [0u8; 64];
    let mut i = 0;
    while i < 16 {
        v[i] = (4 * i) as u8;
        i += 1;
    }
    v
}

/// `[0,0,0,0,1,1,1,1,…]` (16 bit küçük-endian dizinler, 32 şerit).
const fn birim_yay16() -> [u8; 64] {
    let mut v = [0u8; 64];
    let mut i = 0;
    while i < 32 {
        v[2 * i] = (i / 4) as u8;
        i += 1;
    }
    v
}

static LVL_SEC16: [u8; 64] = lvl_sec16();
static BIRIM_YAY16: [u8; 64] = birim_yay16();

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
#[inline]
fn fark16(a: __m512i, b: __m512i) -> __m512i {
    _mm512_abs_epi16(_mm512_sub_epi16(a, b))
}

/// `v`'nin ilk `n` baytını (`n ≤ 64`) `out`'a yazar.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
#[inline]
fn genis16_sakla(out: &mut [u8], v: __m512i, n: usize) {
    if n == 64 {
        mem::store_u8x64(mem::chunk_mut::<u8, 64>(out, 0), v);
        return;
    }
    mem::store_u8x64_kn(out, v, n);
}

/// `src`'nin ilk `n` baytını (`n ≤ 64`) yükler; tam 64 baytta maskesiz yükleme.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
#[inline]
fn genis16_yukle(src: &[u8], n: usize) -> __m512i {
    if n == 64 {
        mem::load_u8x64(mem::chunk::<u8, 64>(src, 0))
    } else {
        mem::load_u8_kn(src, n)
    }
}

/// Bir kenar satırındaki en çok 8 birimi (32 piksel) süzer; erişim sınırın
/// dışına taşacaksa `false` döner.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
#[inline(never)]
fn lpf_v_genis16<const BPC: u32, const PLANE: usize>(
    dst: &mut [u8],
    stride: usize,
    m128: __m128i,
    level: &[[u8; 4]],
    lvl_cur: usize,
    lvl_prev: usize,
    lvl_idx: usize,
    tabs: &GenisTablo16,
    gy: usize,
    x0: usize,
    n_units: usize,
) -> bool {
    let n_px = 4 * n_units;
    let n_b = 2 * n_px;
    let unit_mask: u64 = (1u64 << n_units) - 1;
    let z = _mm512_setzero_si512();
    let m = _mm512_zextsi128_si512(m128);
    let nz = _mm512_cmpneq_epi8_mask(m, z);
    if nz & unit_mask == 0 {
        return true;
    }
    let max_v: i8 = if PLANE == 0 { 3 } else { 2 };
    let flat = level.as_flattened();
    let sel = _mm512_add_epi8(mem::load_u8x64(&LVL_SEC16), _mm512_set1_epi8(lvl_idx as i8));
    let lc = _mm512_permutexvar_epi8(sel, mem::load_u8_kn(&flat[lvl_cur * 4..], n_units * 4));
    let lp = _mm512_permutexvar_epi8(sel, mem::load_u8_kn(&flat[lvl_prev * 4..], n_units * 4));
    let l = _mm512_mask_blend_epi8(_mm512_cmpeq_epi8_mask(lc, z), lc, lp);
    let mut active = nz
        & _mm512_cmple_epu8_mask(m, _mm512_set1_epi8(max_v))
        & _mm512_cmpneq_epi8_mask(l, z)
        & _mm512_cmplt_epu8_mask(l, _mm512_set1_epi8(64))
        & unit_mask;
    if active == 0 {
        return true;
    }
    let row = 4 * gy;
    let mut is16 = if PLANE == 0 {
        _mm512_cmpeq_epi8_mask(m, _mm512_set1_epi8(3)) & active
    } else {
        0
    };
    if is16 != 0 && row < 7 {
        active &= !is16;
        is16 = 0;
        if active == 0 {
            return true;
        }
    }
    let is_wide = _mm512_cmpge_epu8_mask(m, _mm512_set1_epi8(2)) & active;
    let (back, fwd) = if is16 != 0 {
        (7usize, 6usize)
    } else if is_wide != 0 {
        if PLANE == 0 { (4, 3) } else { (3, 2) }
    } else {
        (2, 1)
    };
    let xb = 2 * x0;
    if row < back || (row + fwd) * stride + xb + n_b > dst.len() {
        return false;
    }
    let sh = _mm_cvtsi32_si128((BPC - 8) as i32);
    let yay = mem::load_u8x64(&BIRIM_YAY16);
    let w16 = |v8: __m512i| -> __m512i {
        _mm512_permutexvar_epi16(yay, _mm512_cvtepu8_epi16(_mm512_castsi512_si256(v8)))
    };
    let e = _mm512_sll_epi16(
        w16(_mm512_permutexvar_epi8(l, mem::load_u8x64(&tabs.e))),
        sh,
    );
    let iv = _mm512_sll_epi16(
        w16(_mm512_permutexvar_epi8(l, mem::load_u8x64(&tabs.i))),
        sh,
    );
    let h = _mm512_sll_epi16(
        w16(_mm512_permutexvar_epi8(l, mem::load_u8x64(&tabs.h))),
        sh,
    );
    let code = w16(_mm512_maskz_mov_epi8(active, m));
    let px_mask: u32 = if n_px == 32 {
        u32::MAX
    } else {
        (1u32 << n_px) - 1
    };
    let act = _mm512_cmpneq_epi16_mask(code, z) & px_mask;
    let wide = _mm512_cmpge_epu16_mask(code, _mm512_set1_epi16(2)) & px_mask;
    let w16m = if PLANE == 0 {
        _mm512_cmpeq_epi16_mask(code, _mm512_set1_epi16(3)) & px_mask
    } else {
        0
    };
    // Tam genişlikli (32 piksel = 64 bayt) parça: (geri, ileri) satır sayısına göre
    // sabit gövde; satırlar `Pencere` ile tek denetimle yüklenir/saklanır.
    if n_b == 64 {
        macro_rules! tam {
            ($back:literal, $fwd:literal) => {{
                const ILK: usize = 7 - $back;
                const K: usize = $back + $fwd + 1;
                let off = (row - $back) * stride + xb;
                let Some(pw) = mem::Pencere::yeni(dst, off, stride, K, 64) else {
                    return false;
                };
                let mut im = pw.imlec::<64>(0);
                let rows = im.satirlar::<K, 64>();
                let mut r = [z; 14];
                for i in 0..K {
                    r[ILK + i] = mem::load_u8x64(rows[i]);
                }
                let (w0, w1) = genis16_suz::<BPC, PLANE>(&mut r, e, iv, h, act, wide, w16m);
                let Some(mut pm) = mem::PencereMut::yeni(dst, off, stride, K, 64) else {
                    return false;
                };
                let mut imm = pm.imlec::<64>(0);
                for (i, d) in imm.satirlar_mut::<K, 64>().into_iter().enumerate() {
                    if w0 <= ILK + i && ILK + i < w1 {
                        mem::store_u8x64(d, r[ILK + i]);
                    }
                }
                return true;
            }};
        }
        if PLANE == 0 {
            if back == 7 {
                tam!(7, 6);
            } else if back == 4 {
                tam!(4, 3);
            }
        } else if back == 3 {
            tam!(3, 2);
        }
        if back == 2 {
            tam!(2, 1);
        }
    }
    // Sabit indisli (açılmış) yükleme/saklama: dizi yazmaçta kalır.
    let first = 7 - back;
    let last = 8 + fwd;
    let mut r = [z; 14];
    macro_rules! yukle {
        ($($k:literal)*) => {$(
            if first <= $k && $k < last {
                r[$k] = genis16_yukle(&dst[(row + $k - 7) * stride + xb..], n_b);
            }
        )*};
    }
    yukle!(0 1 2 3 4 5 6 7 8 9 10 11 12 13);
    let (w0, w1) = genis16_suz::<BPC, PLANE>(&mut r, e, iv, h, act, wide, w16m);
    macro_rules! sakla {
        ($($k:literal)*) => {$(
            if w0 <= $k && $k < w1 {
                genis16_sakla(&mut dst[(row + $k - 7) * stride + xb..], r[$k], n_b);
            }
        )*};
    }
    sakla!(0 1 2 3 4 5 6 7 8 9 10 11 12 13);
    true
}

/// 16 bit dar süzgeç (dav1d `loop_filter` wd4 dalı).
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
#[inline]
fn genis16_dar<const BPC: u32>(o: &mut [__m512i; 14], h: __m512i, use4: u32) {
    let (p1, p0, q0, q1) = (o[5], o[6], o[7], o[8]);
    let hev =
        _mm512_cmpgt_epi16_mask(fark16(p1, p0), h) | _mm512_cmpgt_epi16_mask(fark16(q1, q0), h);
    let lo = _mm512_set1_epi16(-(128i16 << (BPC - 8)));
    let hi = _mm512_set1_epi16((128i16 << (BPC - 8)) - 1);
    let pmax = _mm512_set1_epi16(((1i32 << BPC) - 1) as i16);
    let z = _mm512_setzero_si512();
    let clip_d = |v: __m512i| _mm512_min_epi16(_mm512_max_epi16(v, lo), hi);
    let clip_p = |v: __m512i| _mm512_min_epi16(_mm512_max_epi16(v, z), pmax);
    let mut f = _mm512_maskz_mov_epi16(hev, clip_d(_mm512_sub_epi16(p1, q1)));
    let d = _mm512_sub_epi16(q0, p0);
    f = clip_d(_mm512_add_epi16(
        _mm512_add_epi16(_mm512_add_epi16(d, d), d),
        f,
    ));
    let f1 = _mm512_srai_epi16::<3>(_mm512_min_epi16(
        _mm512_add_epi16(f, _mm512_set1_epi16(4)),
        hi,
    ));
    let f2 = _mm512_srai_epi16::<3>(_mm512_min_epi16(
        _mm512_add_epi16(f, _mm512_set1_epi16(3)),
        hi,
    ));
    let np0 = clip_p(_mm512_add_epi16(p0, f2));
    let nq0 = clip_p(_mm512_sub_epi16(q0, f1));
    let f3 = _mm512_srai_epi16::<1>(_mm512_add_epi16(f1, _mm512_set1_epi16(1)));
    let np1 = clip_p(_mm512_add_epi16(p1, f3));
    let nq1 = clip_p(_mm512_sub_epi16(q1, f3));
    o[6] = _mm512_mask_blend_epi16(use4, o[6], np0);
    o[7] = _mm512_mask_blend_epi16(use4, o[7], nq0);
    let nh = use4 & !hev;
    o[5] = _mm512_mask_blend_epi16(nh, o[5], np1);
    o[8] = _mm512_mask_blend_epi16(nh, o[8], nq1);
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
#[inline]
fn a16(a: __m512i, b: __m512i) -> __m512i {
    _mm512_add_epi16(a, b)
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
#[inline]
fn d2(a: __m512i) -> __m512i {
    _mm512_slli_epi16::<1>(a)
}

/// Luma wd8 (`p2..q2`), kayan toplam (her çıktı bir öncekinden dört terimlik
/// farkla; yuvarlama sabiti 4 ilk toplamda).
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
#[inline]
fn genis16_duz8(o: &mut [__m512i; 14], m: u32) {
    let (p3, p2, p1, p0, q0, q1, q2, q3) = (o[3], o[4], o[5], o[6], o[7], o[8], o[9], o[10]);
    let sh = |v: __m512i| _mm512_srli_epi16::<3>(v);
    // 3·p3 + 2·p2 + p1 + p0 + q0 + 4
    let mut s = a16(
        a16(a16(d2(p3), p3), d2(p2)),
        a16(a16(p1, p0), a16(q0, _mm512_set1_epi16(4))),
    );
    let mut v = [s; 6];
    v[0] = sh(s);
    s = kaydir16b(s, p1, q1, p3, p2);
    v[1] = sh(s);
    s = kaydir16b(s, p0, q2, p3, p1);
    v[2] = sh(s);
    s = kaydir16b(s, q0, q3, p3, p0);
    v[3] = sh(s);
    s = kaydir16b(s, q1, q3, p2, q0);
    v[4] = sh(s);
    s = kaydir16b(s, q2, q3, p1, q1);
    v[5] = sh(s);
    for j in 0..6 {
        o[4 + j] = _mm512_mask_blend_epi16(m, o[4 + j], v[j]);
    }
}

/// Kroma wd6 (`p1..q1`), kayan toplam.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
#[inline]
fn genis16_duz6(o: &mut [__m512i; 14], m: u32) {
    let (p2, p1, p0, q0, q1, q2) = (o[4], o[5], o[6], o[7], o[8], o[9]);
    let sh = |v: __m512i| _mm512_srli_epi16::<3>(v);
    // 3·p2 + 2·p1 + 2·p0 + q0 + 4
    let mut s = a16(
        a16(a16(d2(p2), p2), a16(d2(p1), d2(p0))),
        a16(q0, _mm512_set1_epi16(4)),
    );
    let mut v = [s; 4];
    v[0] = sh(s);
    s = kaydir16b(s, q0, q1, p2, p2);
    v[1] = sh(s);
    s = kaydir16b(s, q1, q2, p2, p1);
    v[2] = sh(s);
    s = kaydir16b(s, q2, q2, p1, p0);
    v[3] = sh(s);
    for j in 0..4 {
        o[5 + j] = _mm512_mask_blend_epi16(m, o[5 + j], v[j]);
    }
}

/// `s + a + b − c − d` (modüler 16 bit).
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
#[inline]
fn kaydir16b(s: __m512i, a: __m512i, b: __m512i, c: __m512i, d: __m512i) -> __m512i {
    _mm512_sub_epi16(
        _mm512_add_epi16(s, _mm512_add_epi16(a, b)),
        _mm512_add_epi16(c, d),
    )
}

/// Luma wd16 (`p5..q5`), kayan toplam; ara değerler 16 bit modüler, gerçek
/// toplam her adımda `16·(2^BPC − 1) + 8 < 65536`.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
#[inline]
fn genis16_duz16(o: &mut [__m512i; 14], m: u32) {
    let (p6, p5, p4, p3, p2, p1, p0) = (o[0], o[1], o[2], o[3], o[4], o[5], o[6]);
    let (q0, q1, q2, q3, q4, q5, q6) = (o[7], o[8], o[9], o[10], o[11], o[12], o[13]);
    let sh = |v: __m512i| _mm512_srli_epi16::<4>(v);
    let p6x7 = _mm512_sub_epi16(_mm512_slli_epi16::<3>(p6), p6);
    let mut s = a16(
        a16(p6x7, d2(a16(p5, p4))),
        a16(a16(a16(p3, p2), a16(p1, p0)), a16(q0, _mm512_set1_epi16(8))),
    );
    let mut v = [s; 12];
    v[0] = sh(s);
    s = kaydir16b(s, p3, q1, p6, p6);
    v[1] = sh(s);
    s = kaydir16b(s, p2, q2, p6, p5);
    v[2] = sh(s);
    s = kaydir16b(s, p1, q3, p6, p4);
    v[3] = sh(s);
    s = kaydir16b(s, p0, q4, p6, p3);
    v[4] = sh(s);
    s = kaydir16b(s, q0, q5, p6, p2);
    v[5] = sh(s);
    s = kaydir16b(s, q1, q6, p6, p1);
    v[6] = sh(s);
    s = kaydir16b(s, q2, q6, p5, p0);
    v[7] = sh(s);
    s = kaydir16b(s, q3, q6, p4, q0);
    v[8] = sh(s);
    s = kaydir16b(s, q4, q6, p3, q1);
    v[9] = sh(s);
    s = kaydir16b(s, q5, q6, p2, q2);
    v[10] = sh(s);
    s = kaydir16b(s, q6, q6, p1, q3);
    v[11] = sh(s);
    for j in 0..12 {
        o[1 + j] = _mm512_mask_blend_epi16(m, o[1 + j], v[j]);
    }
}

/// Bit maskeli giriş ([`LoopFilterBitsFn`]): sözleşme `mask.kapsar` ile denetlenir.
fn lpf_sb_16bpc_avx512_bit<const BPC: u32, const PLANE: usize, const DIR: usize>(
    dst: &mut [u8],
    stride: usize,
    mask: LfMask<'_>,
    level: &[[u8; 4]],
    lvl_stride: usize,
    lvl_idx: usize,
    lut: &LimLut,
    w4: usize,
    y0: usize,
    count: usize,
) {
    if !mask.kapsar(w4, y0 + count)
        || !lpf_sb_sozlesmesi::<BPC>(
            PLANE,
            DIR,
            dst.len(),
            stride,
            (y0 + count) * w4.max(1),
            w4.max(1),
            level.len(),
            lvl_stride,
            lvl_idx,
            w4,
            y0,
            count,
        )
    {
        lpf_sb_skaler_devret_bit::<BPC>(
            PLANE, DIR, dst, stride, mask, level, lvl_stride, lvl_idx, lut, w4, y0, count,
        );
        return;
    }
    if count == 0 || w4 == 0 || (DIR == 0 && w4 <= 1) || (DIR == 1 && y0 == 0 && count == 1) {
        return;
    }
    // SAFETY: (1) ISA: bu işlev yalnız `Avx512IclToken` ile kurulan tablo girişidir
    // (`loop_filter_bits_table`). (2) sınır: `mask.kapsar` ve `lpf_sb_sozlesmesi` `dst`,
    // `mask` ve `level` dilim sınırlarını O(1) doğruladı. (3) hizalama/takma ad: tüm
    // bellek erişimleri `mem::chunk` ve `mem::chunk_mut` üzerinden hizasızdır; `&mut`
    // tek erişim yoludur.
    unsafe {
        if DIR == 0 {
            lpf_h_sb_16bpc_avx512_giris::<BPC, PLANE>(
                dst,
                stride,
                MaskKaynak::bitler(mask),
                level,
                lvl_stride,
                lvl_idx,
                lut,
                w4,
                y0,
                count,
            );
        } else {
            lpf_v_sb_16bpc_avx512_giris::<BPC, PLANE>(
                dst,
                stride,
                MaskKaynak::bitler(mask),
                level,
                lvl_stride,
                lvl_idx,
                lut,
                w4,
                y0,
                count,
            );
        }
    }
}

/// Bit maskeli `loop_filter_sb` girişleri (`[plane][dir]`); belirteç AVX512ICL kanıtıdır.
#[must_use]
pub const fn loop_filter_bits_table<const BPC: u32>(
    _token: Avx512IclToken,
) -> [[LoopFilterBitsFn; 2]; 2] {
    const { assert!(BPC == 10 || BPC == 12) };
    [
        [
            lpf_sb_16bpc_avx512_bit::<BPC, 0, 0>,
            lpf_sb_16bpc_avx512_bit::<BPC, 0, 1>,
        ],
        [
            lpf_sb_16bpc_avx512_bit::<BPC, 1, 0>,
            lpf_sb_16bpc_avx512_bit::<BPC, 1, 1>,
        ],
    ]
}

fn lpf_h_sb_y_16bpc_avx512<const BPC: u32>(
    dst: &mut [u8],
    stride: usize,
    mask: &[u8],
    mask_stride: usize,
    level: &[[u8; 4]],
    lvl_stride: usize,
    lvl_idx: usize,
    lut: &LimLut,
    w4: usize,
    y0: usize,
    count: usize,
) {
    if !lpf_sb_sozlesmesi::<BPC>(
        0,
        0,
        dst.len(),
        stride,
        mask.len(),
        mask_stride,
        level.len(),
        lvl_stride,
        lvl_idx,
        w4,
        y0,
        count,
    ) {
        lpf_sb_skaler_devret::<BPC>(
            0,
            0,
            dst,
            stride,
            mask,
            mask_stride,
            level,
            lvl_stride,
            lvl_idx,
            lut,
            w4,
            y0,
            count,
        );
        return;
    }
    // SAFETY: (1) ISA: bu işlev yalnız `Avx512IclToken` ile kurulur (`loop_filter_sb_fn`).
    // (2) sınır: `lpf_sb_sozlesmesi` `dst`, `mask` ve `level` dilim sınırlarını O(1) doğruladı.
    // (3) hizalama/takma ad: tüm bellek erişimleri `mem::chunk` ve `mem::chunk_mut` üzerinden hizasızdır; `&mut` tek erişim yoludur.
    unsafe {
        lpf_h_sb_16bpc_avx512_giris::<BPC, 0>(
            dst,
            stride,
            MaskKaynak::baytlar(mask, mask_stride),
            level,
            lvl_stride,
            lvl_idx,
            lut,
            w4,
            y0,
            count,
        )
    }
}

fn lpf_v_sb_y_16bpc_avx512<const BPC: u32>(
    dst: &mut [u8],
    stride: usize,
    mask: &[u8],
    mask_stride: usize,
    level: &[[u8; 4]],
    lvl_stride: usize,
    lvl_idx: usize,
    lut: &LimLut,
    w4: usize,
    y0: usize,
    count: usize,
) {
    if !lpf_sb_sozlesmesi::<BPC>(
        0,
        1,
        dst.len(),
        stride,
        mask.len(),
        mask_stride,
        level.len(),
        lvl_stride,
        lvl_idx,
        w4,
        y0,
        count,
    ) {
        lpf_sb_skaler_devret::<BPC>(
            0,
            1,
            dst,
            stride,
            mask,
            mask_stride,
            level,
            lvl_stride,
            lvl_idx,
            lut,
            w4,
            y0,
            count,
        );
        return;
    }
    // SAFETY: (1) ISA: bu işlev yalnız `Avx512IclToken` ile kurulur (`loop_filter_sb_fn`).
    // (2) sınır: `lpf_sb_sozlesmesi` `dst`, `mask` ve `level` dilim sınırlarını O(1) doğruladı.
    // (3) hizalama/takma ad: tüm bellek erişimleri `mem::chunk` ve `mem::chunk_mut` üzerinden hizasızdır; `&mut` tek erişim yoludur.
    unsafe {
        lpf_v_sb_16bpc_avx512_giris::<BPC, 0>(
            dst,
            stride,
            MaskKaynak::baytlar(mask, mask_stride),
            level,
            lvl_stride,
            lvl_idx,
            lut,
            w4,
            y0,
            count,
        )
    }
}

fn lpf_h_sb_uv_16bpc_avx512<const BPC: u32>(
    dst: &mut [u8],
    stride: usize,
    mask: &[u8],
    mask_stride: usize,
    level: &[[u8; 4]],
    lvl_stride: usize,
    lvl_idx: usize,
    lut: &LimLut,
    w4: usize,
    y0: usize,
    count: usize,
) {
    if !lpf_sb_sozlesmesi::<BPC>(
        1,
        0,
        dst.len(),
        stride,
        mask.len(),
        mask_stride,
        level.len(),
        lvl_stride,
        lvl_idx,
        w4,
        y0,
        count,
    ) {
        lpf_sb_skaler_devret::<BPC>(
            1,
            0,
            dst,
            stride,
            mask,
            mask_stride,
            level,
            lvl_stride,
            lvl_idx,
            lut,
            w4,
            y0,
            count,
        );
        return;
    }
    // SAFETY: (1) ISA: bu işlev yalnız `Avx512IclToken` ile kurulur (`loop_filter_sb_fn`).
    // (2) sınır: `lpf_sb_sozlesmesi` `dst`, `mask` ve `level` dilim sınırlarını O(1) doğruladı.
    // (3) hizalama/takma ad: tüm bellek erişimleri `mem::chunk` ve `mem::chunk_mut` üzerinden hizasızdır; `&mut` tek erişim yoludur.
    unsafe {
        lpf_h_sb_16bpc_avx512_giris::<BPC, 1>(
            dst,
            stride,
            MaskKaynak::baytlar(mask, mask_stride),
            level,
            lvl_stride,
            lvl_idx,
            lut,
            w4,
            y0,
            count,
        )
    }
}

fn lpf_v_sb_uv_16bpc_avx512<const BPC: u32>(
    dst: &mut [u8],
    stride: usize,
    mask: &[u8],
    mask_stride: usize,
    level: &[[u8; 4]],
    lvl_stride: usize,
    lvl_idx: usize,
    lut: &LimLut,
    w4: usize,
    y0: usize,
    count: usize,
) {
    if !lpf_sb_sozlesmesi::<BPC>(
        1,
        1,
        dst.len(),
        stride,
        mask.len(),
        mask_stride,
        level.len(),
        lvl_stride,
        lvl_idx,
        w4,
        y0,
        count,
    ) {
        lpf_sb_skaler_devret::<BPC>(
            1,
            1,
            dst,
            stride,
            mask,
            mask_stride,
            level,
            lvl_stride,
            lvl_idx,
            lut,
            w4,
            y0,
            count,
        );
        return;
    }
    // SAFETY: (1) ISA: bu işlev yalnız `Avx512IclToken` ile kurulur (`loop_filter_sb_fn`).
    // (2) sınır: `lpf_sb_sozlesmesi` `dst`, `mask` ve `level` dilim sınırlarını O(1) doğruladı.
    // (3) hizalama/takma ad: tüm bellek erişimleri `mem::chunk` ve `mem::chunk_mut` üzerinden hizasızdır; `&mut` tek erişim yoludur.
    unsafe {
        lpf_v_sb_16bpc_avx512_giris::<BPC, 1>(
            dst,
            stride,
            MaskKaynak::baytlar(mask, mask_stride),
            level,
            lvl_stride,
            lvl_idx,
            lut,
            w4,
            y0,
            count,
        )
    }
}
