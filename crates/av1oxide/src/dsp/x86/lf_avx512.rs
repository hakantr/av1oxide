//! 8 bpc loop filter (deblocking) x86_64 AVX512ICL çekirdekleri (`D02705`,
//! `D02711`, `D02717`, `D02723`; P46 Adım 2 / Paket A).
//!
//! ## Kaynak eşlemesi (`dav1d` @ `99f3354`, salt-okunur)
//!
//! | Kayıt | Yuva | Sembol | Kaynak |
//! |---|---|---|---|
//! | `D02705` | `loop_filter_sb[0][0]` | `dav1d_lpf_h_sb_y_8bpc_avx512icl` | `src/x86/loopfilter_avx512.asm:1391-1440`, `src/x86/loopfilter.h:65` |
//! | `D02711` | `loop_filter_sb[0][1]` | `dav1d_lpf_v_sb_y_8bpc_avx512icl` | `src/x86/loopfilter_avx512.asm:1339-1389`, `src/x86/loopfilter.h:61` |
//! | `D02717` | `loop_filter_sb[1][0]` | `dav1d_lpf_h_sb_uv_8bpc_avx512icl` | `src/x86/loopfilter_avx512.asm:1482-1522`, `src/x86/loopfilter.h:66` |
//! | `D02723` | `loop_filter_sb[1][1]` | `dav1d_lpf_v_sb_uv_8bpc_avx512icl` | `src/x86/loopfilter_avx512.asm:1442-1480`, `src/x86/loopfilter.h:62` |
//!
//! ## Yalıtım ve güvenlik (P34 / GUV-02 / GUV-04)
//!
//! - Bu modülde tüm SIMD işlevleri
//!   `#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]` taşır;
//!   `vpgather*` / `vpscatter*` komutu üretilmez (`0` gather/scatter).
//! - Kopyasız O(1) sözleşme: girişte [`lpf_sb_sozlesmesi::<8>`] denetlenir;
//!   sözleşme dışı girdide [`lpf_sb_skaler_devret::<8>`] ile skaler gövdeye
//!   devredilir.
//! - Sınır-güvenli (`SentinelBuffer` / `OverReadProbe`): yalnız etkin
//!   (`v != 0 && l != 0`) kenarların kendi filtre genişliği (`wd ∈ {4, 6, 8, 16}`)
//!   kapsamındaki komşu pikselleri okunur ve yalnız değiştirilen genişlik
//!   (`wd ∈ {4, 6}` → 4 piksel, `wd == 8` → 6 piksel, `wd == 16` → 12 piksel)
//!   geri yazılır.

#![allow(unsafe_code)]
#![allow(clippy::needless_range_loop, clippy::too_many_arguments)]

use core::arch::x86_64::{
    __m128i, __m256i, _MM_HINT_T0, _mm_cvtsi64_si128, _mm_cvtsi128_si32, _mm_extract_epi32,
    _mm_mask_mov_epi8, _mm_maskz_mov_epi8, _mm_prefetch, _mm_set1_epi8, _mm_setr_epi8,
    _mm_setr_epi32, _mm_setzero_si128, _mm_shuffle_epi8, _mm_test_all_zeros, _mm_unpackhi_epi32,
    _mm_unpackhi_epi64, _mm_unpacklo_epi32, _mm_unpacklo_epi64, _mm256_abs_epi16, _mm256_add_epi16,
    _mm256_cmpeq_epi16_mask, _mm256_cmpgt_epi16_mask, _mm256_cvtepu8_epi16, _mm256_cvtusepi16_epi8,
    _mm256_mask_mov_epi16, _mm256_maskz_mov_epi16, _mm256_max_epi16, _mm256_min_epi16,
    _mm256_mullo_epi16, _mm256_set1_epi16, _mm256_set1_epi64x, _mm256_setr_epi8,
    _mm256_setzero_si256, _mm256_shuffle_epi8, _mm256_slli_epi16, _mm256_srai_epi16,
    _mm256_srli_epi16, _mm256_sub_epi16,
};
use core::arch::x86_64::{
    __m512i, _mm512_add_epi8, _mm512_add_epi16, _mm512_adds_epi8, _mm512_adds_epu8,
    _mm512_and_si512, _mm512_castsi128_si512, _mm512_castsi512_si128, _mm512_cmpeq_epi8_mask,
    _mm512_cmpge_epu8_mask, _mm512_cmpgt_epu8_mask, _mm512_cmple_epu8_mask, _mm512_cmplt_epu8_mask,
    _mm512_cmpneq_epi8_mask, _mm512_extracti32x4_epi32, _mm512_inserti32x4, _mm512_maddubs_epi16,
    _mm512_mask_blend_epi8, _mm512_maskz_mov_epi8, _mm512_mulhrs_epi16, _mm512_or_si512,
    _mm512_packus_epi16, _mm512_permutexvar_epi8, _mm512_set1_epi8, _mm512_set1_epi16,
    _mm512_setzero_si512, _mm512_slli_epi16, _mm512_srai_epi16, _mm512_srli_epi16,
    _mm512_sub_epi16, _mm512_subs_epi8, _mm512_subs_epu8, _mm512_unpackhi_epi8,
    _mm512_unpackhi_epi16, _mm512_unpackhi_epi32, _mm512_unpackhi_epi64, _mm512_unpacklo_epi8,
    _mm512_unpacklo_epi16, _mm512_unpacklo_epi32, _mm512_unpacklo_epi64, _mm512_xor_si512,
    _mm512_zextsi128_si512,
};

use crate::cpu::Avx512IclToken;
use crate::dsp::lf::{
    LfMask, LimLut, LoopFilterBitsFn, LoopFilterSbFn, lpf_sb_skaler_devret,
    lpf_sb_skaler_devret_bit, lpf_sb_sozlesmesi,
};
use crate::dsp::x86::mem;

/// Kenar maskesi kaynağı: bayt maskesi (kayıtlı `loop_filter_sb` girişleri) ya da dav1d
/// bit maskeleri ([`LoopFilterBitsFn`] girişleri). Sıcak yollar `bit` doluyken bit
/// kümelerini doğrudan okur; yavaş yollar [`MaskKaynak::kod`] ile hücre başına okur.
#[derive(Clone, Copy)]
pub(super) struct MaskKaynak<'a> {
    /// Bayt maskesi (`bit` yokken).
    pub bayt: &'a [u8],
    /// Bayt maskesi satır adımı.
    pub adim: usize,
    /// Bit maskeleri.
    pub bit: Option<LfMask<'a>>,
}

impl<'a> MaskKaynak<'a> {
    pub(super) const fn baytlar(bayt: &'a [u8], adim: usize) -> Self {
        Self {
            bayt,
            adim,
            bit: None,
        }
    }

    pub(super) const fn bitler(m: LfMask<'a>) -> Self {
        Self {
            bayt: &[],
            adim: 0,
            bit: Some(m),
        }
    }

    /// `dir` (0 sütun, 1 satır kenarı) için `(gy, gx)` hücresinin kenar kodu.
    #[inline(always)]
    pub(super) fn kod(&self, dir: usize, gy: usize, gx: usize) -> u8 {
        match &self.bit {
            Some(m) => m.code(dir, gy, gx),
            None => self.bayt[gy * self.adim + gx],
        }
    }
}

/// Üç sınıf bit kümesinden (bit i = birim i) 16 baytlık kenar kodu vektörü (0, 1, 2, 3).
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
#[inline]
pub(super) fn kod128(w: [u32; 3]) -> __m128i {
    let v = _mm_maskz_mov_epi8(w[0] as u16, _mm_set1_epi8(1));
    let v = _mm_mask_mov_epi8(v, w[1] as u16, _mm_set1_epi8(2));
    _mm_mask_mov_epi8(v, w[2] as u16, _mm_set1_epi8(3))
}

/// 8 bpc `loop_filter_sb[plane][dir]` AVX512ICL kurucusu (`D02705`, `D02711`,
/// `D02717`, `D02723`).
#[must_use]
pub const fn loop_filter_sb_fn(
    _token: Avx512IclToken,
    plane: usize,
    dir: usize,
) -> Option<LoopFilterSbFn> {
    match (plane, dir) {
        (0, 0) => Some(lpf_h_sb_y_8bpc_avx512icl),
        (0, 1) => Some(lpf_v_sb_y_8bpc_avx512icl),
        (1, 0) => Some(lpf_h_sb_uv_8bpc_avx512icl),
        (1, 1) => Some(lpf_v_sb_uv_8bpc_avx512icl),
        _ => None,
    }
}

fn lpf_h_sb_y_8bpc_avx512icl(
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
    lpf_sb_8bpc_avx512::<0, 0>(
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
}

fn lpf_v_sb_y_8bpc_avx512icl(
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
    lpf_sb_8bpc_avx512::<0, 1>(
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
}

fn lpf_h_sb_uv_8bpc_avx512icl(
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
    lpf_sb_8bpc_avx512::<1, 0>(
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
}

fn lpf_v_sb_uv_8bpc_avx512icl(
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
    lpf_sb_8bpc_avx512::<1, 1>(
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
}

#[inline(always)]
fn lpf_sb_8bpc_avx512<const PLANE: usize, const DIR: usize>(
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
    if !lpf_sb_sozlesmesi::<8>(
        PLANE,
        DIR,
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
        lpf_sb_skaler_devret::<8>(
            PLANE,
            DIR,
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
    lpf_sb_8bpc_govde::<PLANE, DIR>(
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
    );
}

/// Bit maskeli giriş ([`LoopFilterBitsFn`]): sözleşme `mask.kapsar` ile denetlenir.
fn lpf_sb_8bpc_avx512_bit<const PLANE: usize, const DIR: usize>(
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
    // Bayt maskesi sözleşmesi bit maskesinde yerini `kapsar` denetimine bırakır
    // (`mask_len`/`mask_stride` kısıtları sağlanmış sayılır).
    if !mask.kapsar(w4, y0 + count)
        || !lpf_sb_sozlesmesi::<8>(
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
        lpf_sb_skaler_devret_bit::<8>(
            PLANE, DIR, dst, stride, mask, level, lvl_stride, lvl_idx, lut, w4, y0, count,
        );
        return;
    }
    lpf_sb_8bpc_govde::<PLANE, DIR>(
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

fn lpf_sb_8bpc_govde<const PLANE: usize, const DIR: usize>(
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
    if count == 0 || w4 == 0 || (DIR == 0 && w4 <= 1) || (DIR == 1 && y0 == 0 && count == 1) {
        return;
    }
    // SAFETY: (1) ISA: bu işlevin adresi yalnız `Avx512IclToken` ile verilir
    // (`loop_filter_sb_fn`); belirteç AVX512ICL tespiti + maske izninin kanıtıdır.
    // (2) sınır: `lpf_sb_sozlesmesi::<8>` `dst`, `mask` ve `level` dilimlerinin
    // sınırlarını O(1) doğruladı; çekirdek yalnız etkin kenarların kendi `wd`
    // penceresini sınır denetimli dizi yardımcılarıyla okur ve yazar.
    // (3) hizalama/takma ad: tüm vektör erişimleri `mem` içindeki hizasız sabit
    // boyutlu dizi sarmalayıcılarıyla yapılır; `dst` `&mut` tek yazma yoludur.
    unsafe {
        if DIR == 0 {
            lpf_h_sb_avx512_giris::<PLANE>(
                dst, stride, mk, level, lvl_stride, lvl_idx, lut, w4, y0, count,
            );
        } else {
            lpf_v_sb_avx512_giris::<PLANE>(
                dst, stride, mk, level, lvl_stride, lvl_idx, lut, w4, y0, count,
            );
        }
    }
}

/// Bit maskeli `loop_filter_sb` girişleri (`[plane][dir]`); belirteç AVX512ICL kanıtıdır.
#[must_use]
pub const fn loop_filter_bits_table(_token: Avx512IclToken) -> [[LoopFilterBitsFn; 2]; 2] {
    [
        [
            lpf_sb_8bpc_avx512_bit::<0, 0>,
            lpf_sb_8bpc_avx512_bit::<0, 1>,
        ],
        [
            lpf_sb_8bpc_avx512_bit::<1, 0>,
            lpf_sb_8bpc_avx512_bit::<1, 1>,
        ],
    ]
}

#[inline(always)]
fn level_or(level: &[[u8; 4]], at: usize, fallback: usize, idx: usize) -> usize {
    let l = level[at][idx];
    usize::from(if l != 0 { l } else { level[fallback][idx] })
}

#[inline(always)]
const fn edge_wd<const PLANE: usize>(v: u8) -> usize {
    if PLANE == 0 {
        4 << (v - 1)
    } else {
        4 + 2 * ((v - 1) as usize)
    }
}

#[derive(Clone, Copy, Default)]
struct Batch4 {
    off: [usize; 4],
    wd: [u8; 4],
    e_packed: u64,
    i_packed: u64,
    h_packed: u64,
    wd_packed: u64,
}

impl Batch4 {
    #[inline(always)]
    fn reset(&mut self) {
        self.e_packed = 0;
        self.i_packed = 0;
        self.h_packed = 0;
        self.wd_packed = 0;
    }

    #[inline(always)]
    fn push(&mut self, n: usize, off: usize, wd: usize, e: i32, i: i32, h: usize) {
        self.off[n] = off;
        self.wd[n] = wd as u8;
        let sh = n * 16;
        self.e_packed |= ((e as u16) as u64) << sh;
        self.i_packed |= ((i as u16) as u64) << sh;
        self.h_packed |= ((h as u16) as u64) << sh;
        self.wd_packed |= (wd as u64) << sh;
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
#[inline]
fn broadcast_packed4_avx512(packed: u64) -> __m256i {
    let shuf = _mm256_setr_epi8(
        0, 1, 0, 1, 0, 1, 0, 1, 2, 3, 2, 3, 2, 3, 2, 3, 4, 5, 4, 5, 4, 5, 4, 5, 6, 7, 6, 7, 6, 7,
        6, 7,
    );
    _mm256_shuffle_epi8(_mm256_set1_epi64x(packed as i64), shuf)
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
#[inline]
fn le_mask_avx512(a: __m256i, b: __m256i) -> u16 {
    !_mm256_cmpgt_epi16_mask(a, b)
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
#[inline]
fn pack_tap_u8_avx512(v: __m256i) -> __m128i {
    _mm256_cvtusepi16_epi8(_mm256_max_epi16(v, _mm256_setzero_si256()))
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
#[inline]
fn prepare_batch_avx512(batch: &Batch4, n: usize) -> (__m256i, __m256i, __m256i, __m256i, usize) {
    let mut min_wd = batch.wd[0] as usize;
    for b in 1..n {
        let w = batch.wd[b] as usize;
        if w < min_wd {
            min_wd = w;
        }
    }
    let e_v = broadcast_packed4_avx512(batch.e_packed);
    let i_v = broadcast_packed4_avx512(batch.i_packed);
    let h_v = broadcast_packed4_avx512(batch.h_packed);
    let wd_v = broadcast_packed4_avx512(batch.wd_packed);
    (e_v, i_v, h_v, wd_v, min_wd)
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
#[inline]
fn filter_wd4_only_avx512(
    p1: __m256i,
    p0: __m256i,
    q0: __m256i,
    q1: __m256i,
    e_v: __m256i,
    i_v: __m256i,
    h_v: __m256i,
    wd_v: __m256i,
) -> Option<(__m256i, __m256i, __m256i, __m256i)> {
    let abs_p1_p0 = _mm256_abs_epi16(_mm256_sub_epi16(p1, p0));
    let abs_q1_q0 = _mm256_abs_epi16(_mm256_sub_epi16(q1, q0));
    let abs_p0_q0 = _mm256_abs_epi16(_mm256_sub_epi16(p0, q0));
    let abs_p1_q1 = _mm256_abs_epi16(_mm256_sub_epi16(p1, q1));
    let term_e = _mm256_add_epi16(
        _mm256_slli_epi16::<1>(abs_p0_q0),
        _mm256_srli_epi16::<1>(abs_p1_q1),
    );
    let fm = _mm256_cmpgt_epi16_mask(wd_v, _mm256_setzero_si256())
        & le_mask_avx512(abs_p1_p0, i_v)
        & le_mask_avx512(abs_q1_q0, i_v)
        & le_mask_avx512(term_e, e_v);
    if fm == 0 {
        return None;
    }
    let one = _mm256_set1_epi16(1);
    let hev = _mm256_cmpgt_epi16_mask(abs_p1_p0, h_v) | _mm256_cmpgt_epi16_mask(abs_q1_q0, h_v);
    let lo = _mm256_set1_epi16(-128);
    let hi = _mm256_set1_epi16(127);
    let clip = |v: __m256i| _mm256_max_epi16(_mm256_min_epi16(v, hi), lo);
    let fv_hev = _mm256_maskz_mov_epi16(hev, clip(_mm256_sub_epi16(p1, q1)));
    let q0_m_p0_3 = _mm256_mullo_epi16(_mm256_sub_epi16(q0, p0), _mm256_set1_epi16(3));
    let fv = clip(_mm256_add_epi16(q0_m_p0_3, fv_hev));
    let f1 = _mm256_srai_epi16::<3>(_mm256_min_epi16(
        _mm256_add_epi16(fv, _mm256_set1_epi16(4)),
        hi,
    ));
    let f2 = _mm256_srai_epi16::<3>(_mm256_min_epi16(
        _mm256_add_epi16(fv, _mm256_set1_epi16(3)),
        hi,
    ));
    let fv2 = _mm256_maskz_mov_epi16(!hev, _mm256_srai_epi16::<1>(_mm256_add_epi16(f1, one)));
    Some((
        _mm256_mask_mov_epi16(p1, fm, _mm256_add_epi16(p1, fv2)),
        _mm256_mask_mov_epi16(p0, fm, _mm256_add_epi16(p0, f2)),
        _mm256_mask_mov_epi16(q0, fm, _mm256_sub_epi16(q0, f1)),
        _mm256_mask_mov_epi16(q1, fm, _mm256_sub_epi16(q1, fv2)),
    ))
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
#[inline]
fn filter_step1_avx512<const PLANE: usize>(
    p1: __m256i,
    p0: __m256i,
    q0: __m256i,
    q1: __m256i,
    p2: __m256i,
    q2: __m256i,
    p3: __m256i,
    q3: __m256i,
    e_v: __m256i,
    i_v: __m256i,
    wd_v: __m256i,
    max_wd: usize,
) -> (u16, u16, u16, __m256i, __m256i) {
    let abs_p1_p0 = _mm256_abs_epi16(_mm256_sub_epi16(p1, p0));
    let abs_q1_q0 = _mm256_abs_epi16(_mm256_sub_epi16(q1, q0));
    let abs_p0_q0 = _mm256_abs_epi16(_mm256_sub_epi16(p0, q0));
    let abs_p1_q1 = _mm256_abs_epi16(_mm256_sub_epi16(p1, q1));

    let term_e = _mm256_add_epi16(
        _mm256_slli_epi16::<1>(abs_p0_q0),
        _mm256_srli_epi16::<1>(abs_p1_q1),
    );
    let mut fm = _mm256_cmpgt_epi16_mask(wd_v, _mm256_setzero_si256())
        & le_mask_avx512(abs_p1_p0, i_v)
        & le_mask_avx512(abs_q1_q0, i_v)
        & le_mask_avx512(term_e, e_v);

    if max_wd >= 6 {
        let c6 = le_mask_avx512(_mm256_abs_epi16(_mm256_sub_epi16(p2, p1)), i_v)
            & le_mask_avx512(_mm256_abs_epi16(_mm256_sub_epi16(q2, q1)), i_v);
        let gt4 = _mm256_cmpgt_epi16_mask(wd_v, _mm256_set1_epi16(4));
        fm &= !gt4 | c6;
    }

    if PLANE == 0 && max_wd >= 8 {
        let c8 = le_mask_avx512(_mm256_abs_epi16(_mm256_sub_epi16(p3, p2)), i_v)
            & le_mask_avx512(_mm256_abs_epi16(_mm256_sub_epi16(q3, q2)), i_v);
        let gt6 = _mm256_cmpgt_epi16_mask(wd_v, _mm256_set1_epi16(6));
        fm &= !gt6 | c8;
    }

    if fm == 0 {
        return (0, 0, 0, abs_p1_p0, abs_q1_q0);
    }

    let one = _mm256_set1_epi16(1);
    let flat6 = if max_wd >= 6 {
        le_mask_avx512(abs_p1_p0, one)
            & le_mask_avx512(abs_q1_q0, one)
            & le_mask_avx512(_mm256_abs_epi16(_mm256_sub_epi16(p2, p0)), one)
            & le_mask_avx512(_mm256_abs_epi16(_mm256_sub_epi16(q2, q0)), one)
    } else {
        0
    };

    let flat8 = if PLANE == 0 && max_wd >= 8 {
        flat6
            & le_mask_avx512(_mm256_abs_epi16(_mm256_sub_epi16(p3, p0)), one)
            & le_mask_avx512(_mm256_abs_epi16(_mm256_sub_epi16(q3, q0)), one)
    } else {
        0
    };

    (fm, flat6, flat8, abs_p1_p0, abs_q1_q0)
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
#[inline]
fn filter_step2_avx512<const PLANE: usize>(
    p6: __m256i,
    p5: __m256i,
    p4: __m256i,
    p3: __m256i,
    p2: __m256i,
    p1: __m256i,
    p0: __m256i,
    q0: __m256i,
    q1: __m256i,
    q2: __m256i,
    q3: __m256i,
    q4: __m256i,
    q5: __m256i,
    q6: __m256i,
    fm: u16,
    flat6: u16,
    flat8: u16,
    cand16: u16,
    abs_p1_p0: __m256i,
    abs_q1_q0: __m256i,
    h_v: __m256i,
    wd_v: __m256i,
    max_wd: usize,
) -> ([__m256i; 12], bool, bool) {
    let one = _mm256_set1_epi16(1);
    let m16 = if PLANE == 0 && max_wd >= 16 && cand16 != 0 {
        let flat8out = le_mask_avx512(_mm256_abs_epi16(_mm256_sub_epi16(p6, p0)), one)
            & le_mask_avx512(_mm256_abs_epi16(_mm256_sub_epi16(p5, p0)), one)
            & le_mask_avx512(_mm256_abs_epi16(_mm256_sub_epi16(p4, p0)), one)
            & le_mask_avx512(_mm256_abs_epi16(_mm256_sub_epi16(q4, q0)), one)
            & le_mask_avx512(_mm256_abs_epi16(_mm256_sub_epi16(q5, q0)), one)
            & le_mask_avx512(_mm256_abs_epi16(_mm256_sub_epi16(q6, q0)), one);
        cand16 & flat8out
    } else {
        0
    };

    let m8 = if PLANE == 0 && max_wd >= 8 {
        let ge8 = _mm256_cmpgt_epi16_mask(wd_v, _mm256_set1_epi16(6));
        fm & !m16 & ge8 & flat8
    } else {
        0
    };

    let m6 = if PLANE == 1 && max_wd >= 6 {
        let is6 = _mm256_cmpeq_epi16_mask(wd_v, _mm256_set1_epi16(6));
        fm & is6 & flat6
    } else {
        0
    };

    let m4 = fm & !(m16 | m8 | m6);

    let mut out_p5 = p5;
    let mut out_p4 = p4;
    let mut out_p3 = p3;
    let mut out_p2 = p2;
    let mut out_p1 = p1;
    let mut out_p0 = p0;
    let mut out_q0 = q0;
    let mut out_q1 = q1;
    let mut out_q2 = q2;
    let mut out_q3 = q3;
    let mut out_q4 = q4;
    let mut out_q5 = q5;

    if m4 != 0 {
        let hev = _mm256_cmpgt_epi16_mask(abs_p1_p0, h_v) | _mm256_cmpgt_epi16_mask(abs_q1_q0, h_v);
        let lo = _mm256_set1_epi16(-128);
        let hi = _mm256_set1_epi16(127);
        let clip = |v: __m256i| _mm256_max_epi16(_mm256_min_epi16(v, hi), lo);

        let fv_hev = _mm256_maskz_mov_epi16(hev, clip(_mm256_sub_epi16(p1, q1)));
        let q0_m_p0_3 = _mm256_mullo_epi16(_mm256_sub_epi16(q0, p0), _mm256_set1_epi16(3));
        let fv = clip(_mm256_add_epi16(q0_m_p0_3, fv_hev));
        let f1 = _mm256_srai_epi16::<3>(_mm256_min_epi16(
            _mm256_add_epi16(fv, _mm256_set1_epi16(4)),
            hi,
        ));
        let f2 = _mm256_srai_epi16::<3>(_mm256_min_epi16(
            _mm256_add_epi16(fv, _mm256_set1_epi16(3)),
            hi,
        ));
        let fv2 = _mm256_maskz_mov_epi16(!hev, _mm256_srai_epi16::<1>(_mm256_add_epi16(f1, one)));

        out_p1 = _mm256_mask_mov_epi16(out_p1, m4, _mm256_add_epi16(p1, fv2));
        out_p0 = _mm256_mask_mov_epi16(out_p0, m4, _mm256_add_epi16(p0, f2));
        out_q0 = _mm256_mask_mov_epi16(out_q0, m4, _mm256_sub_epi16(q0, f1));
        out_q1 = _mm256_mask_mov_epi16(out_q1, m4, _mm256_sub_epi16(q1, fv2));
    }

    if PLANE == 1 && max_wd >= 6 && m6 != 0 {
        let four = _mm256_set1_epi16(4);
        let p2_2 = _mm256_slli_epi16::<1>(p2);
        let p1_2 = _mm256_slli_epi16::<1>(p1);
        let p0_2 = _mm256_slli_epi16::<1>(p0);
        let q0_2 = _mm256_slli_epi16::<1>(q0);
        let q1_2 = _mm256_slli_epi16::<1>(q1);
        let q2_2 = _mm256_slli_epi16::<1>(q2);

        let mid = _mm256_add_epi16(p0_2, four);
        let mid_q = _mm256_add_epi16(q0_2, four);
        let r_p1 = _mm256_srli_epi16::<3>(_mm256_add_epi16(
            _mm256_add_epi16(_mm256_add_epi16(p2_2, p2), p1_2),
            _mm256_add_epi16(mid, q0),
        ));
        let r_p0 = _mm256_srli_epi16::<3>(_mm256_add_epi16(
            _mm256_add_epi16(p2, p1_2),
            _mm256_add_epi16(_mm256_add_epi16(mid, q0_2), q1),
        ));
        let r_q0 = _mm256_srli_epi16::<3>(_mm256_add_epi16(
            _mm256_add_epi16(p1, p0_2),
            _mm256_add_epi16(_mm256_add_epi16(mid_q, q1_2), q2),
        ));
        let r_q1 = _mm256_srli_epi16::<3>(_mm256_add_epi16(
            _mm256_add_epi16(p0, mid_q),
            _mm256_add_epi16(q1_2, _mm256_add_epi16(q2_2, q2)),
        ));

        out_p1 = _mm256_mask_mov_epi16(out_p1, m6, r_p1);
        out_p0 = _mm256_mask_mov_epi16(out_p0, m6, r_p0);
        out_q0 = _mm256_mask_mov_epi16(out_q0, m6, r_q0);
        out_q1 = _mm256_mask_mov_epi16(out_q1, m6, r_q1);
    }

    let has_m8 = PLANE == 0 && max_wd >= 8 && m8 != 0;
    if has_m8 {
        let four = _mm256_set1_epi16(4);
        let p3_2 = _mm256_slli_epi16::<1>(p3);
        let p2_2 = _mm256_slli_epi16::<1>(p2);
        let p1_2 = _mm256_slli_epi16::<1>(p1);
        let p0_2 = _mm256_slli_epi16::<1>(p0);
        let q0_2 = _mm256_slli_epi16::<1>(q0);
        let q1_2 = _mm256_slli_epi16::<1>(q1);
        let q2_2 = _mm256_slli_epi16::<1>(q2);
        let q3_2 = _mm256_slli_epi16::<1>(q3);

        let p1_p0_q0_4 = _mm256_add_epi16(_mm256_add_epi16(p1, p0), _mm256_add_epi16(q0, four));
        let p0_q0_q1_4 = _mm256_add_epi16(_mm256_add_epi16(p0, q0), _mm256_add_epi16(q1, four));

        let r_p2 = _mm256_srli_epi16::<3>(_mm256_add_epi16(
            _mm256_add_epi16(p3_2, p3),
            _mm256_add_epi16(p2_2, p1_p0_q0_4),
        ));
        let r_p1 = _mm256_srli_epi16::<3>(_mm256_add_epi16(
            _mm256_add_epi16(p3_2, p2),
            _mm256_add_epi16(p1_2, p0_q0_q1_4),
        ));
        let r_p0 = _mm256_srli_epi16::<3>(_mm256_add_epi16(
            _mm256_add_epi16(p3, p2),
            _mm256_add_epi16(
                _mm256_add_epi16(p1, p0_2),
                _mm256_add_epi16(_mm256_add_epi16(q0, q1), _mm256_add_epi16(q2, four)),
            ),
        ));
        let r_q0 = _mm256_srli_epi16::<3>(_mm256_add_epi16(
            _mm256_add_epi16(p2, p1),
            _mm256_add_epi16(
                _mm256_add_epi16(p0, q0_2),
                _mm256_add_epi16(_mm256_add_epi16(q1, q2), _mm256_add_epi16(q3, four)),
            ),
        ));
        let r_q1 = _mm256_srli_epi16::<3>(_mm256_add_epi16(
            _mm256_add_epi16(p1_p0_q0_4, q1_2),
            _mm256_add_epi16(q2, q3_2),
        ));
        let r_q2 = _mm256_srli_epi16::<3>(_mm256_add_epi16(
            _mm256_add_epi16(p0_q0_q1_4, q2_2),
            _mm256_add_epi16(q3_2, q3),
        ));

        out_p2 = _mm256_mask_mov_epi16(out_p2, m8, r_p2);
        out_p1 = _mm256_mask_mov_epi16(out_p1, m8, r_p1);
        out_p0 = _mm256_mask_mov_epi16(out_p0, m8, r_p0);
        out_q0 = _mm256_mask_mov_epi16(out_q0, m8, r_q0);
        out_q1 = _mm256_mask_mov_epi16(out_q1, m8, r_q1);
        out_q2 = _mm256_mask_mov_epi16(out_q2, m8, r_q2);
    }

    let has_m16 = PLANE == 0 && max_wd >= 16 && m16 != 0;
    if has_m16 {
        let eight = _mm256_set1_epi16(8);
        let p6_2 = _mm256_slli_epi16::<1>(p6);
        let p6_7 = _mm256_sub_epi16(_mm256_slli_epi16::<3>(p6), p6);
        let p5_2 = _mm256_slli_epi16::<1>(p5);
        let p4_2 = _mm256_slli_epi16::<1>(p4);
        let q4_2 = _mm256_slli_epi16::<1>(q4);
        let q5_2 = _mm256_slli_epi16::<1>(q5);
        let q6_7 = _mm256_sub_epi16(_mm256_slli_epi16::<3>(q6), q6);

        let sum_p3_q0 = _mm256_add_epi16(
            _mm256_add_epi16(p3, p2),
            _mm256_add_epi16(p1, _mm256_add_epi16(p0, q0)),
        );
        let sum_p0_q3 = _mm256_add_epi16(
            _mm256_add_epi16(p0, q0),
            _mm256_add_epi16(q1, _mm256_add_epi16(q2, q3)),
        );

        let s_p5 = _mm256_add_epi16(
            _mm256_add_epi16(p6_7, _mm256_add_epi16(p5_2, p4_2)),
            _mm256_add_epi16(sum_p3_q0, eight),
        );
        let s_p4 = _mm256_add_epi16(_mm256_sub_epi16(s_p5, p6_2), _mm256_add_epi16(p3, q1));
        let s_p3 = _mm256_add_epi16(
            _mm256_sub_epi16(s_p4, _mm256_add_epi16(p6, p5)),
            _mm256_add_epi16(p2, q2),
        );
        let s_p2 = _mm256_add_epi16(
            _mm256_sub_epi16(s_p3, _mm256_add_epi16(p6, p4)),
            _mm256_add_epi16(p1, q3),
        );
        let s_p1 = _mm256_add_epi16(
            _mm256_sub_epi16(s_p2, _mm256_add_epi16(p6, p3)),
            _mm256_add_epi16(p0, q4),
        );
        let s_p0 = _mm256_add_epi16(
            _mm256_sub_epi16(s_p1, _mm256_add_epi16(p6, p2)),
            _mm256_add_epi16(q0, q5),
        );
        let s_q0 = _mm256_add_epi16(
            _mm256_sub_epi16(s_p0, _mm256_add_epi16(p6, p1)),
            _mm256_add_epi16(q1, q6),
        );
        let s_q1 = _mm256_add_epi16(
            _mm256_sub_epi16(s_q0, _mm256_add_epi16(p5, p0)),
            _mm256_add_epi16(q2, q6),
        );
        let s_q2 = _mm256_add_epi16(
            _mm256_sub_epi16(s_q1, _mm256_add_epi16(p4, q0)),
            _mm256_add_epi16(q3, q6),
        );
        let s_q3 = _mm256_add_epi16(
            _mm256_sub_epi16(s_q2, _mm256_add_epi16(p3, q1)),
            _mm256_add_epi16(q4, q6),
        );
        let s_q4 = _mm256_add_epi16(
            _mm256_sub_epi16(s_q3, _mm256_add_epi16(p2, q2)),
            _mm256_add_epi16(q5, q6),
        );
        let s_q5 = _mm256_add_epi16(
            _mm256_add_epi16(q6_7, _mm256_add_epi16(q5_2, q4_2)),
            _mm256_add_epi16(sum_p0_q3, eight),
        );

        out_p5 = _mm256_mask_mov_epi16(out_p5, m16, _mm256_srli_epi16::<4>(s_p5));
        out_p4 = _mm256_mask_mov_epi16(out_p4, m16, _mm256_srli_epi16::<4>(s_p4));
        out_p3 = _mm256_mask_mov_epi16(out_p3, m16, _mm256_srli_epi16::<4>(s_p3));
        out_p2 = _mm256_mask_mov_epi16(out_p2, m16, _mm256_srli_epi16::<4>(s_p2));
        out_p1 = _mm256_mask_mov_epi16(out_p1, m16, _mm256_srli_epi16::<4>(s_p1));
        out_p0 = _mm256_mask_mov_epi16(out_p0, m16, _mm256_srli_epi16::<4>(s_p0));
        out_q0 = _mm256_mask_mov_epi16(out_q0, m16, _mm256_srli_epi16::<4>(s_q0));
        out_q1 = _mm256_mask_mov_epi16(out_q1, m16, _mm256_srli_epi16::<4>(s_q1));
        out_q2 = _mm256_mask_mov_epi16(out_q2, m16, _mm256_srli_epi16::<4>(s_q2));
        out_q3 = _mm256_mask_mov_epi16(out_q3, m16, _mm256_srli_epi16::<4>(s_q3));
        out_q4 = _mm256_mask_mov_epi16(out_q4, m16, _mm256_srli_epi16::<4>(s_q4));
        out_q5 = _mm256_mask_mov_epi16(out_q5, m16, _mm256_srli_epi16::<4>(s_q5));
    }

    (
        [
            out_p5, out_p4, out_p3, out_p2, out_p1, out_p0, out_q0, out_q1, out_q2, out_q3, out_q4,
            out_q5,
        ],
        has_m8,
        has_m16,
    )
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
#[inline]
fn load_h_4x4_avx512(dst: &[u8], off: usize, stride: usize) -> __m128i {
    let r0 = u32::from_le_bytes(*mem::chunk::<u8, 4>(dst, off)) as i32;
    let r1 = u32::from_le_bytes(*mem::chunk::<u8, 4>(dst, off + stride)) as i32;
    let r2 = u32::from_le_bytes(*mem::chunk::<u8, 4>(dst, off + 2 * stride)) as i32;
    let r3 = u32::from_le_bytes(*mem::chunk::<u8, 4>(dst, off + 3 * stride)) as i32;
    _mm_setr_epi32(r0, r1, r2, r3)
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
#[inline]
fn load_h_2x2_avx512(dst: &[u8], off_a: usize, off_b: usize, stride: usize) -> __m128i {
    let mut rows = [0i32; 4];
    for k in 0..4 {
        let d = k * stride;
        let a = u16::from_le_bytes(*mem::chunk::<u8, 2>(dst, off_a + d)) as u32;
        let b = u16::from_le_bytes(*mem::chunk::<u8, 2>(dst, off_b + d)) as u32;
        rows[k] = (a | (b << 16)) as i32;
    }
    _mm_setr_epi32(rows[0], rows[1], rows[2], rows[3])
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
#[inline]
fn transpose_in_h_avx512(
    m0: __m128i,
    m1: __m128i,
    m2: __m128i,
    m3: __m128i,
) -> (__m256i, __m256i, __m256i, __m256i) {
    let shuf = _mm_setr_epi8(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15);
    let t0 = _mm_shuffle_epi8(m0, shuf);
    let t1 = _mm_shuffle_epi8(m1, shuf);
    let t2 = _mm_shuffle_epi8(m2, shuf);
    let t3 = _mm_shuffle_epi8(m3, shuf);
    let u01_lo = _mm_unpacklo_epi32(t0, t1);
    let u01_hi = _mm_unpackhi_epi32(t0, t1);
    let u23_lo = _mm_unpacklo_epi32(t2, t3);
    let u23_hi = _mm_unpackhi_epi32(t2, t3);
    (
        _mm256_cvtepu8_epi16(_mm_unpacklo_epi64(u01_lo, u23_lo)),
        _mm256_cvtepu8_epi16(_mm_unpackhi_epi64(u01_lo, u23_lo)),
        _mm256_cvtepu8_epi16(_mm_unpacklo_epi64(u01_hi, u23_hi)),
        _mm256_cvtepu8_epi16(_mm_unpackhi_epi64(u01_hi, u23_hi)),
    )
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
#[inline]
fn transpose_out_h_avx512(c0: __m256i, c1: __m256i, c2: __m256i, c3: __m256i) -> [__m128i; 4] {
    let shuf = _mm_setr_epi8(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15);
    let b0 = pack_tap_u8_avx512(c0);
    let b1 = pack_tap_u8_avx512(c1);
    let b2 = pack_tap_u8_avx512(c2);
    let b3 = pack_tap_u8_avx512(c3);
    let v_lo = _mm_unpacklo_epi32(b0, b1);
    let v_hi = _mm_unpackhi_epi32(b0, b1);
    let w_lo = _mm_unpacklo_epi32(b2, b3);
    let w_hi = _mm_unpackhi_epi32(b2, b3);
    [
        _mm_shuffle_epi8(_mm_unpacklo_epi64(v_lo, w_lo), shuf),
        _mm_shuffle_epi8(_mm_unpackhi_epi64(v_lo, w_lo), shuf),
        _mm_shuffle_epi8(_mm_unpacklo_epi64(v_hi, w_hi), shuf),
        _mm_shuffle_epi8(_mm_unpackhi_epi64(v_hi, w_hi), shuf),
    ]
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
#[inline]
fn store_h_4x4_avx512(dst: &mut [u8], off: usize, stride: usize, r: __m128i) {
    *mem::chunk_mut::<u8, 4>(dst, off) = (_mm_cvtsi128_si32(r) as u32).to_le_bytes();
    *mem::chunk_mut::<u8, 4>(dst, off + stride) = (_mm_extract_epi32::<1>(r) as u32).to_le_bytes();
    *mem::chunk_mut::<u8, 4>(dst, off + 2 * stride) =
        (_mm_extract_epi32::<2>(r) as u32).to_le_bytes();
    *mem::chunk_mut::<u8, 4>(dst, off + 3 * stride) =
        (_mm_extract_epi32::<3>(r) as u32).to_le_bytes();
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
#[inline]
fn flush_h_batch_avx512<const PLANE: usize>(
    dst: &mut [u8],
    stride: usize,
    batch: &Batch4,
    n: usize,
    max_wd: usize,
) {
    if max_wd == 4 {
        let e_v = broadcast_packed4_avx512(batch.e_packed);
        let i_v = broadcast_packed4_avx512(batch.i_packed);
        let h_v = broadcast_packed4_avx512(batch.h_packed);
        let wd_v = broadcast_packed4_avx512(batch.wd_packed);
        let z128 = _mm_setzero_si128();
        let m0 = load_h_4x4_avx512(dst, batch.off[0] - 2, stride);
        let m1 = if n > 1 {
            load_h_4x4_avx512(dst, batch.off[1] - 2, stride)
        } else {
            z128
        };
        let m2 = if n > 2 {
            load_h_4x4_avx512(dst, batch.off[2] - 2, stride)
        } else {
            z128
        };
        let m3 = if n > 3 {
            load_h_4x4_avx512(dst, batch.off[3] - 2, stride)
        } else {
            z128
        };
        let (p1, p0, q0, q1) = transpose_in_h_avx512(m0, m1, m2, m3);
        if let Some((op1, op0, oq0, oq1)) =
            filter_wd4_only_avx512(p1, p0, q0, q1, e_v, i_v, h_v, wd_v)
        {
            let mid = transpose_out_h_avx512(op1, op0, oq0, oq1);
            for b in 0..n {
                store_h_4x4_avx512(dst, batch.off[b] - 2, stride, mid[b]);
            }
        }
        return;
    }
    flush_h_batch_wide_avx512::<PLANE>(dst, stride, batch, n, max_wd);
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
#[inline(never)]
fn flush_h_batch_wide_avx512<const PLANE: usize>(
    dst: &mut [u8],
    stride: usize,
    batch: &Batch4,
    n: usize,
    max_wd: usize,
) {
    let (e_v, i_v, h_v, wd_v, _min_wd) = prepare_batch_avx512(batch, n);
    let mut m_in = [_mm_setzero_si128(); 4];
    for b in 0..n {
        m_in[b] = load_h_4x4_avx512(dst, batch.off[b] - 2, stride);
    }
    let (p1, p0, q0, q1) = transpose_in_h_avx512(m_in[0], m_in[1], m_in[2], m_in[3]);

    let z = _mm256_setzero_si256();
    let (p3, p2, q2, q3) = if PLANE == 0 && max_wd >= 8 {
        let mut m8 = [_mm_setzero_si128(); 4];
        for b in 0..n {
            if batch.wd[b] >= 8 {
                let o = batch.off[b];
                m8[b] = load_h_2x2_avx512(dst, o - 4, o + 2, stride);
            }
        }
        transpose_in_h_avx512(m8[0], m8[1], m8[2], m8[3])
    } else if PLANE == 1 && max_wd >= 6 {
        let mut m6 = [_mm_setzero_si128(); 4];
        for b in 0..n {
            if batch.wd[b] >= 6 {
                let o = batch.off[b];
                m6[b] = load_h_2x2_avx512(dst, o - 3, o + 1, stride);
            }
        }
        let (p2_v, _, _, q2_v) = transpose_in_h_avx512(m6[0], m6[1], m6[2], m6[3]);
        (z, p2_v, q2_v, z)
    } else {
        (z, z, z, z)
    };

    let (fm, flat6, flat8, abs_p1_p0, abs_q1_q0) =
        filter_step1_avx512::<PLANE>(p1, p0, q0, q1, p2, q2, p3, q3, e_v, i_v, wd_v, max_wd);
    if fm == 0 {
        return;
    }

    let cand16 = if PLANE == 0 && max_wd >= 16 {
        fm & _mm256_cmpeq_epi16_mask(wd_v, _mm256_set1_epi16(16)) & flat8
    } else {
        0
    };

    let (p6, p5, p4, q4, q5, q6) = if PLANE == 0 && max_wd >= 16 && cand16 != 0 {
        let mut m16_lo = [_mm_setzero_si128(); 4];
        let mut m16_hi = [_mm_setzero_si128(); 4];
        for b in 0..n {
            if batch.wd[b] >= 16 {
                let o = batch.off[b];
                m16_lo[b] = load_h_4x4_avx512(dst, o - 7, stride);
                m16_hi[b] = load_h_4x4_avx512(dst, o + 3, stride);
            }
        }
        let (p6_v, p5_v, p4_v, _) =
            transpose_in_h_avx512(m16_lo[0], m16_lo[1], m16_lo[2], m16_lo[3]);
        let (_, q4_v, q5_v, q6_v) =
            transpose_in_h_avx512(m16_hi[0], m16_hi[1], m16_hi[2], m16_hi[3]);
        (p6_v, p5_v, p4_v, q4_v, q5_v, q6_v)
    } else {
        (z, z, z, z, z, z)
    };

    let (out, has_m8, has_m16) = filter_step2_avx512::<PLANE>(
        p6, p5, p4, p3, p2, p1, p0, q0, q1, q2, q3, q4, q5, q6, fm, flat6, flat8, cand16,
        abs_p1_p0, abs_q1_q0, h_v, wd_v, max_wd,
    );

    let mid = transpose_out_h_avx512(out[4], out[5], out[6], out[7]);
    for b in 0..n {
        store_h_4x4_avx512(dst, batch.off[b] - 2, stride, mid[b]);
    }
    if has_m8 || has_m16 {
        let lo8 = transpose_out_h_avx512(out[3], out[4], out[5], out[6]);
        let hi8 = transpose_out_h_avx512(out[5], out[6], out[7], out[8]);
        for b in 0..n {
            if batch.wd[b] >= 8 {
                store_h_4x4_avx512(dst, batch.off[b] - 3, stride, lo8[b]);
                store_h_4x4_avx512(dst, batch.off[b] - 1, stride, hi8[b]);
            }
        }
    }
    if has_m16 {
        let lo16 = transpose_out_h_avx512(out[0], out[1], out[2], out[3]);
        let hi16 = transpose_out_h_avx512(out[8], out[9], out[10], out[11]);
        for b in 0..n {
            if batch.wd[b] == 16 {
                store_h_4x4_avx512(dst, batch.off[b] - 6, stride, lo16[b]);
                store_h_4x4_avx512(dst, batch.off[b] + 2, stride, hi16[b]);
            }
        }
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
#[inline]
fn load_v_tap_avx512(
    dst: &[u8],
    stride: usize,
    tap_idx: usize,
    need_wd: usize,
    batch: &Batch4,
    n: usize,
    contig4: bool,
    contig2: bool,
    min_wd: usize,
) -> __m256i {
    let add_stride = tap_idx * stride;
    let sub_stride = 7 * stride;
    if contig4 && min_wd >= need_wd {
        let base = (batch.off[0] + add_stride) - sub_stride;
        return _mm256_cvtepu8_epi16(mem::load_u8x16(mem::chunk::<u8, 16>(dst, base)));
    }
    if contig2 && min_wd >= need_wd {
        let base = (batch.off[0] + add_stride) - sub_stride;
        return _mm256_cvtepu8_epi16(_mm_cvtsi64_si128(i64::from_le_bytes(*mem::chunk::<u8, 8>(
            dst, base,
        ))));
    }
    let need_u8 = need_wd as u8;
    let mut row = [0u8; 16];
    for b in 0..n {
        if batch.wd[b] >= need_u8 {
            let s = mem::chunk::<u8, 4>(dst, (batch.off[b] + add_stride) - sub_stride);
            row[b * 4..b * 4 + 4].copy_from_slice(s);
        }
    }
    _mm256_cvtepu8_epi16(mem::load_u8x16(&row))
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
#[inline]
fn store_v_tap_avx512(
    dst: &mut [u8],
    stride: usize,
    tap_idx: usize,
    need_wd: usize,
    batch: &Batch4,
    n: usize,
    contig4: bool,
    contig2: bool,
    min_wd: usize,
    v: __m256i,
) {
    let packed = pack_tap_u8_avx512(v);
    let add_stride = tap_idx * stride;
    let sub_stride = 7 * stride;
    if contig4 && min_wd >= need_wd {
        let base = (batch.off[0] + add_stride) - sub_stride;
        mem::store_u8x16(mem::chunk_mut::<u8, 16>(dst, base), packed);
        return;
    }
    if contig2 && min_wd >= need_wd {
        let base = (batch.off[0] + add_stride) - sub_stride;
        mem::store_u8x8(mem::chunk_mut::<u8, 8>(dst, base), packed);
        return;
    }
    let need_u8 = need_wd as u8;
    let mut row = [0u8; 16];
    mem::store_u8x16(&mut row, packed);
    for b in 0..n {
        if batch.wd[b] >= need_u8 {
            let d = mem::chunk_mut::<u8, 4>(dst, (batch.off[b] + add_stride) - sub_stride);
            d.copy_from_slice(&row[b * 4..b * 4 + 4]);
        }
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
#[inline]
fn flush_v_batch_avx512<const PLANE: usize>(
    dst: &mut [u8],
    stride: usize,
    batch: &Batch4,
    n: usize,
    max_wd: usize,
) {
    let contig4 = n == 4
        && batch.off[1] == batch.off[0] + 4
        && batch.off[2] == batch.off[0] + 8
        && batch.off[3] == batch.off[0] + 12;
    let contig2 = n == 2 && batch.off[1] == batch.off[0] + 4;
    if max_wd == 4 {
        let e_v = broadcast_packed4_avx512(batch.e_packed);
        let i_v = broadcast_packed4_avx512(batch.i_packed);
        let h_v = broadcast_packed4_avx512(batch.h_packed);
        let wd_v = broadcast_packed4_avx512(batch.wd_packed);
        let p1 = load_v_tap_avx512(dst, stride, 5, 4, batch, n, contig4, contig2, 4);
        let p0 = load_v_tap_avx512(dst, stride, 6, 4, batch, n, contig4, contig2, 4);
        let q0 = load_v_tap_avx512(dst, stride, 7, 4, batch, n, contig4, contig2, 4);
        let q1 = load_v_tap_avx512(dst, stride, 8, 4, batch, n, contig4, contig2, 4);
        if let Some((op1, op0, oq0, oq1)) =
            filter_wd4_only_avx512(p1, p0, q0, q1, e_v, i_v, h_v, wd_v)
        {
            store_v_tap_avx512(dst, stride, 5, 4, batch, n, contig4, contig2, 4, op1);
            store_v_tap_avx512(dst, stride, 6, 4, batch, n, contig4, contig2, 4, op0);
            store_v_tap_avx512(dst, stride, 7, 4, batch, n, contig4, contig2, 4, oq0);
            store_v_tap_avx512(dst, stride, 8, 4, batch, n, contig4, contig2, 4, oq1);
        }
        return;
    }
    flush_v_batch_wide_avx512::<PLANE>(dst, stride, batch, n, max_wd, contig4, contig2);
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
#[inline(never)]
fn flush_v_batch_wide_avx512<const PLANE: usize>(
    dst: &mut [u8],
    stride: usize,
    batch: &Batch4,
    n: usize,
    max_wd: usize,
    contig4: bool,
    contig2: bool,
) {
    let (e_v, i_v, h_v, wd_v, min_wd) = prepare_batch_avx512(batch, n);

    let p1 = load_v_tap_avx512(dst, stride, 5, 4, batch, n, contig4, contig2, min_wd);
    let p0 = load_v_tap_avx512(dst, stride, 6, 4, batch, n, contig4, contig2, min_wd);
    let q0 = load_v_tap_avx512(dst, stride, 7, 4, batch, n, contig4, contig2, min_wd);
    let q1 = load_v_tap_avx512(dst, stride, 8, 4, batch, n, contig4, contig2, min_wd);

    let z = _mm256_setzero_si256();
    let (p2, q2) = if max_wd >= 6 {
        let need = if PLANE == 0 { 8 } else { 6 };
        (
            load_v_tap_avx512(dst, stride, 4, need, batch, n, contig4, contig2, min_wd),
            load_v_tap_avx512(dst, stride, 9, need, batch, n, contig4, contig2, min_wd),
        )
    } else {
        (z, z)
    };

    let (p3, q3) = if PLANE == 0 && max_wd >= 8 {
        (
            load_v_tap_avx512(dst, stride, 3, 8, batch, n, contig4, contig2, min_wd),
            load_v_tap_avx512(dst, stride, 10, 8, batch, n, contig4, contig2, min_wd),
        )
    } else {
        (z, z)
    };

    let (fm, flat6, flat8, abs_p1_p0, abs_q1_q0) =
        filter_step1_avx512::<PLANE>(p1, p0, q0, q1, p2, q2, p3, q3, e_v, i_v, wd_v, max_wd);
    if fm == 0 {
        return;
    }

    let cand16 = if PLANE == 0 && max_wd >= 16 {
        fm & _mm256_cmpeq_epi16_mask(wd_v, _mm256_set1_epi16(16)) & flat8
    } else {
        0
    };

    let (p6, p5, p4, q4, q5, q6) = if PLANE == 0 && max_wd >= 16 && cand16 != 0 {
        (
            load_v_tap_avx512(dst, stride, 0, 16, batch, n, contig4, contig2, min_wd),
            load_v_tap_avx512(dst, stride, 1, 16, batch, n, contig4, contig2, min_wd),
            load_v_tap_avx512(dst, stride, 2, 16, batch, n, contig4, contig2, min_wd),
            load_v_tap_avx512(dst, stride, 11, 16, batch, n, contig4, contig2, min_wd),
            load_v_tap_avx512(dst, stride, 12, 16, batch, n, contig4, contig2, min_wd),
            load_v_tap_avx512(dst, stride, 13, 16, batch, n, contig4, contig2, min_wd),
        )
    } else {
        (z, z, z, z, z, z)
    };

    let (out, has_m8, has_m16) = filter_step2_avx512::<PLANE>(
        p6, p5, p4, p3, p2, p1, p0, q0, q1, q2, q3, q4, q5, q6, fm, flat6, flat8, cand16,
        abs_p1_p0, abs_q1_q0, h_v, wd_v, max_wd,
    );

    store_v_tap_avx512(
        dst, stride, 5, 4, batch, n, contig4, contig2, min_wd, out[4],
    );
    store_v_tap_avx512(
        dst, stride, 6, 4, batch, n, contig4, contig2, min_wd, out[5],
    );
    store_v_tap_avx512(
        dst, stride, 7, 4, batch, n, contig4, contig2, min_wd, out[6],
    );
    store_v_tap_avx512(
        dst, stride, 8, 4, batch, n, contig4, contig2, min_wd, out[7],
    );
    if has_m8 || has_m16 {
        store_v_tap_avx512(
            dst, stride, 4, 8, batch, n, contig4, contig2, min_wd, out[3],
        );
        store_v_tap_avx512(
            dst, stride, 9, 8, batch, n, contig4, contig2, min_wd, out[8],
        );
    }
    if has_m16 {
        store_v_tap_avx512(
            dst, stride, 1, 16, batch, n, contig4, contig2, min_wd, out[0],
        );
        store_v_tap_avx512(
            dst, stride, 2, 16, batch, n, contig4, contig2, min_wd, out[1],
        );
        store_v_tap_avx512(
            dst, stride, 3, 16, batch, n, contig4, contig2, min_wd, out[2],
        );
        store_v_tap_avx512(
            dst, stride, 10, 16, batch, n, contig4, contig2, min_wd, out[9],
        );
        store_v_tap_avx512(
            dst, stride, 11, 16, batch, n, contig4, contig2, min_wd, out[10],
        );
        store_v_tap_avx512(
            dst, stride, 12, 16, batch, n, contig4, contig2, min_wd, out[11],
        );
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
fn lpf_h_sb_avx512_giris<const PLANE: usize>(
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
    let mut batch = Batch4::default();
    let mut n = 0usize;
    let mut max_wd = 0usize;
    let max_v = if PLANE == 0 { 3 } else { 2 };
    let tabs = (count >= 4).then(|| GenisTablo::yeni(lut));
    // Tek sütundaki `gy0..gy0 + n_units` birimlerinin eski (kenar başına) yolu.
    macro_rules! eski_sutun {
        ($gx:expr, $gy0:expr, $n_units:expr) => {{
            let (gx, gy0, n_units) = ($gx, $gy0, $n_units);
            for gy in gy0..gy0 + n_units {
                let v = mk.kod(0, gy, gx);
                if v == 0 || v > max_v {
                    continue;
                }
                let l = level_or(
                    level,
                    gy * lvl_stride + gx,
                    gy * lvl_stride + gx - 1,
                    lvl_idx,
                );
                if l == 0 || l >= 64 {
                    continue;
                }
                let wd = edge_wd::<PLANE>(v);
                let off = gy * 4 * stride + gx * 4;
                if (gx == 1 && wd > 8) || (wd >= 16 && off + 3 * stride + 7 > dst.len()) {
                    continue;
                }
                if count == 1 && n > 0 && (max_wd > 4 || wd > 4) {
                    flush_h_batch_avx512::<PLANE>(dst, stride, &batch, n, max_wd);
                    batch.reset();
                    n = 0;
                    max_wd = 0;
                }
                batch.push(n, off, wd, lut.e[l], lut.i[l], l >> 4);
                if wd > max_wd {
                    max_wd = wd;
                }
                n += 1;
                if n == 4 {
                    flush_h_batch_avx512::<PLANE>(dst, stride, &batch, 4, max_wd);
                    batch.reset();
                    n = 0;
                    max_wd = 0;
                }
            }
        }};
    }
    if let Some(tabs) = tabs.as_ref() {
        // Satır parçaları (16 birim) birbirinden bağımsızdır (dikey kenarlar
        // yalnız kendi 4 satırını değiştirir); her parçada sütunlar soldan
        // sağa işlenir (komşu kenarların bağımlılığı korunur). 16 sütunluk
        // karonun maske/seviye değerleri tek devrikle toplanır.
        let mut gy0 = y0;
        while gy0 < y0 + count {
            let n_units = (y0 + count - gy0).min(16);
            let mut gx0 = 1;
            while gx0 < w4 {
                // Karolar 16 sütuna hizalıdır (ilk karo 1..16): bölge sınırını aşmazlar.
                let ncols = (w4 - gx0).min(16 - (gx0 & 15));
                // Bit maskesi: karonun sütun kodu bitleri bir kez okunur; kenar taşıyan
                // sütun yoksa seviye toplama, devrik ve önceden getirme de atlanır.
                let mut kw = [[0u32; 16]; 3];
                let mut nz = (1u32 << ncols) - 1;
                if let Some(bm) = &mk.bit {
                    nz &= bm.sutun_karo(gx0, gy0, n_units, &mut kw);
                    if nz == 0 {
                        gx0 += ncols;
                        continue;
                    }
                }
                // Bir sonraki karonun (64 piksel sağda) satırlarını önceden getir:
                // 8K karede süzgeç aşamaları kare boyunca ayrı yürüdüğünden veri
                // önbellekte değil ve 64 satırın ilk dokunuşu art arda bekleniyordu.
                {
                    let ilk = gy0 * 4 * stride + 4 * gx0 + 64;
                    let p = dst.as_ptr().wrapping_add(ilk);
                    for r in 0..4 * n_units {
                        let q = p.wrapping_add(r * stride);
                        _mm_prefetch::<{ _MM_HINT_T0 }>(q.cast());
                        _mm_prefetch::<{ _MM_HINT_T0 }>(q.wrapping_add(64).cast());
                    }
                }
                // Karo çıkış parametresiyle toplanır: `Option<[__m512i; 16]>` döndürmek
                // 1 KiB'lık bir `memcpy` üretiyordu.
                let mut zr = [_mm512_setzero_si512(); 16];
                let tile = n_units >= 4
                    && h_tile_topla(&mk, level, lvl_stride, lvl_idx, gx0, gy0, n_units, &mut zr);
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
                        // Maske kodu hep sıfırsa (ccvb'de sütunların ~%68'i) bu sütunda
                        // süzülecek kenar yok: çağrı ve 12 argümanı atlanır.
                        let m = match &mk.bit {
                            Some(_) => kod128([kw[0][c], kw[1][c], kw[2][c]]),
                            None => _mm512_castsi512_si128(z),
                        };
                        if _mm_test_all_zeros(m, m) != 0 {
                            true
                        } else {
                            lpf_h_genis_govde::<PLANE>(
                                dst,
                                stride,
                                tabs,
                                gx,
                                gy0,
                                n_units,
                                m,
                                _mm512_extracti32x4_epi32::<1>(z),
                                _mm512_extracti32x4_epi32::<2>(z),
                            )
                        }
                    } else {
                        n_units >= 4
                            && lpf_h_genis_avx512::<PLANE>(
                                dst, stride, &mk, level, lvl_stride, lvl_idx, tabs, gx, gy0,
                                n_units,
                            )
                    };
                    if !ok {
                        eski_sutun!(gx, gy0, n_units);
                    }
                    if n > 0 {
                        flush_h_batch_avx512::<PLANE>(dst, stride, &batch, n, max_wd);
                        batch.reset();
                        n = 0;
                        max_wd = 0;
                    }
                }
                gx0 += ncols;
            }
            gy0 += n_units;
        }
        return;
    }
    for gx in 1..w4 {
        eski_sutun!(gx, y0, count);
        if count > 1 && n > 0 {
            flush_h_batch_avx512::<PLANE>(dst, stride, &batch, n, max_wd);
            batch.reset();
            n = 0;
            max_wd = 0;
        }
    }
    if n > 0 {
        flush_h_batch_avx512::<PLANE>(dst, stride, &batch, n, max_wd);
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
fn lpf_v_sb_avx512_giris<const PLANE: usize>(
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
    let mut batch = Batch4::default();
    let max_v = if PLANE == 0 { 3 } else { 2 };
    let tabs = GenisTablo::yeni(lut);
    for gy in y0..y0 + count {
        if gy == 0 {
            continue;
        }
        let mut gx0 = 0usize;
        // Bölge sütununun sınıf bitleri (satır `gy`): bölge başına bir kez okunur.
        let mut bolge: (usize, [u32; 3]) = (usize::MAX, [0; 3]);
        while gx0 < w4 {
            let n_units = (w4 - gx0).min(16);
            // Parçada hiç kenar yoksa (maske kodları sıfır) çağrı atlanır: çağrı
            // da hemen `true` dönerdi (ccvb'de çağrıların çoğu).
            let m128 = if let Some(bm) = &mk.bit {
                let rx = gx0 >> bm.shx;
                if bolge.0 != rx {
                    bolge = (rx, bm.satir_bolge(gy, rx));
                }
                if bolge.1[0] | bolge.1[1] | bolge.1[2] == 0 {
                    // Bölge satırında hiç kenar yok: bölgenin kalanı atlanır.
                    gx0 = (rx + 1) << bm.shx;
                    continue;
                }
                let sh = gx0 & ((1usize << bm.shx) - 1);
                let valid = (1u32 << n_units) - 1;
                let w = [
                    (bolge.1[0] >> sh) & valid,
                    (bolge.1[1] >> sh) & valid,
                    (bolge.1[2] >> sh) & valid,
                ];
                if w[0] | w[1] | w[2] == 0 {
                    gx0 += n_units;
                    continue;
                }
                kod128(w)
            } else {
                let mseg = &mk.bayt[gy * mk.adim + gx0..gy * mk.adim + gx0 + n_units];
                let mut b = [0u8; 16];
                b[..n_units].copy_from_slice(mseg);
                let m = mem::load_u8x16(&b);
                if _mm_test_all_zeros(m, m) != 0 {
                    gx0 += n_units;
                    continue;
                }
                m
            };
            if lpf_v_genis_avx512::<PLANE>(
                dst,
                stride,
                m128,
                level,
                gy * lvl_stride + gx0,
                (gy - 1) * lvl_stride + gx0,
                lvl_idx,
                &tabs,
                gy,
                gx0 * 4,
                n_units,
            ) {
                gx0 += n_units;
                continue;
            }
            let mut n = 0usize;
            let mut max_wd = 0usize;
            for gx in gx0..gx0 + n_units {
                let v = mk.kod(1, gy, gx);
                if v == 0 || v > max_v {
                    continue;
                }
                let l = level_or(
                    level,
                    gy * lvl_stride + gx,
                    (gy - 1) * lvl_stride + gx,
                    lvl_idx,
                );
                if l == 0 || l >= 64 {
                    continue;
                }
                let wd = edge_wd::<PLANE>(v);
                let off = gy * 4 * stride + gx * 4;
                if (gy == 1 && wd > 8) || (wd >= 16 && off + 6 * stride + 4 > dst.len()) {
                    continue;
                }
                batch.push(n, off, wd, lut.e[l], lut.i[l], l >> 4);
                if wd > max_wd {
                    max_wd = wd;
                }
                n += 1;
                if n == 4 {
                    flush_v_batch_avx512::<PLANE>(dst, stride, &batch, 4, max_wd);
                    batch.reset();
                    n = 0;
                    max_wd = 0;
                }
            }
            if n > 0 {
                flush_v_batch_avx512::<PLANE>(dst, stride, &batch, n, max_wd);
                batch.reset();
            }
            gx0 += n_units;
        }
    }
}

// ---------------------------------------------------------------------------
// Geniş (64 şeritli, 8 bit) yatay kenar çekirdeği — dav1d `lpf_v_sb_*_8bpc_avx512icl`
// yöntemi: bir kenar satırındaki 16 birim (64 piksel) tek geçişte süzülür;
// süzgeç genişliği şerit maskeleriyle seçilir.
// ---------------------------------------------------------------------------

/// Seviye → `E`/`I` bayt tabloları (seviye `< 64`).
struct GenisTablo {
    e: [u8; 64],
    i: [u8; 64],
    h: [u8; 64],
}

impl GenisTablo {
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

/// `[0,0,0,0,1,1,1,1,…,15,15,15,15]`: birim değerini dört piksel şeridine yayar.
const fn birim_yay() -> [u8; 64] {
    let mut v = [0u8; 64];
    let mut i = 0;
    while i < 64 {
        v[i] = (i / 4) as u8;
        i += 1;
    }
    v
}

static BIRIM_YAY: [u8; 64] = birim_yay();

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
#[inline]
fn fark_u8(a: __m512i, b: __m512i) -> __m512i {
    _mm512_or_si512(_mm512_subs_epu8(a, b), _mm512_subs_epu8(b, a))
}

/// İşaretli bayt aritmetik sağa kaydırma (`N` bit): tek ve çift baytlar
/// 16 bit `vpsraw` ile ayrı kaydırılıp birleştirilir.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
#[inline]
fn sra_i8<const N: u32>(x: __m512i) -> __m512i {
    let hi = _mm512_and_si512(
        _mm512_srai_epi16::<N>(x),
        _mm512_set1_epi16(0xFF00u16 as i16),
    );
    let lo = _mm512_srli_epi16::<8>(_mm512_srai_epi16::<N>(_mm512_slli_epi16::<8>(x)));
    _mm512_or_si512(hi, lo)
}

/// İşaretli bayt `>> 3`.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
#[inline]
fn sra3_i8(x: __m512i) -> __m512i {
    sra_i8::<3>(x)
}

/// İşaretli bayt `>> 1`.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
#[inline]
fn sra1_i8(x: __m512i) -> __m512i {
    sra_i8::<1>(x)
}

/// `v`'nin ilk `n` baytını (`n ≤ 64`) `out`'a yazar.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
#[inline]
fn genis_sakla(out: &mut [u8], v: __m512i, n: usize) {
    if n == 64 {
        mem::store_u8x64(mem::chunk_mut::<u8, 64>(out, 0), v);
        return;
    }
    mem::store_u8x64_kn(out, v, n);
}

/// `src`'nin ilk `n` baytını (`n ≤ 64`) yükler; tam 64 baytta maskesiz yükleme
/// (önceki tam genişlikli saklamadan iletim alabilsin diye).
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
#[inline]
fn genis_yukle(src: &[u8], n: usize) -> __m512i {
    if n == 64 {
        mem::load_u8x64(mem::chunk::<u8, 64>(src, 0))
    } else {
        mem::load_u8_kn(src, n)
    }
}

// Aşağıdaki süzgeç parçaları makrodur: `fn` olarak ayrı kalınca derleyici büyük
// çağıranlara açmıyor ve 14 zmm'lik diziler her çağrıda yığına iniyordu.

/// Dar süzgeç (dav1d `loop_filter` wd4 dalı): `use4` şeritlerinde `p1..q1`.
macro_rules! genis_dar {
    ($o:expr, $h:expr, $use4:expr) => {{
        let o: &mut [__m512i; 14] = $o;
        let (h, use4) = ($h, $use4);
        let (p1, p0, q0, q1) = (o[5], o[6], o[7], o[8]);
        let hev =
            _mm512_cmpgt_epu8_mask(fark_u8(p1, p0), h) | _mm512_cmpgt_epu8_mask(fark_u8(q1, q0), h);
        let sb = _mm512_set1_epi8(-128);
        let (ps1, ps0) = (_mm512_xor_si512(p1, sb), _mm512_xor_si512(p0, sb));
        let (qs0, qs1) = (_mm512_xor_si512(q0, sb), _mm512_xor_si512(q1, sb));
        let mut f = _mm512_maskz_mov_epi8(hev, _mm512_subs_epi8(ps1, qs1));
        let t = _mm512_subs_epi8(qs0, ps0);
        f = _mm512_adds_epi8(f, t);
        f = _mm512_adds_epi8(f, t);
        f = _mm512_adds_epi8(f, t);
        let f1 = sra3_i8(_mm512_adds_epi8(f, _mm512_set1_epi8(4)));
        let f2 = sra3_i8(_mm512_adds_epi8(f, _mm512_set1_epi8(3)));
        let np0 = _mm512_xor_si512(_mm512_adds_epi8(ps0, f2), sb);
        let nq0 = _mm512_xor_si512(_mm512_subs_epi8(qs0, f1), sb);
        let f3 = sra1_i8(_mm512_adds_epi8(f1, _mm512_set1_epi8(1)));
        let np1 = _mm512_xor_si512(_mm512_adds_epi8(ps1, f3), sb);
        let nq1 = _mm512_xor_si512(_mm512_subs_epi8(qs1, f3), sb);
        o[6] = _mm512_mask_blend_epi8(use4, o[6], np0);
        o[7] = _mm512_mask_blend_epi8(use4, o[7], nq0);
        let nh = use4 & !hev;
        o[5] = _mm512_mask_blend_epi8(nh, o[5], np1);
        o[8] = _mm512_mask_blend_epi8(nh, o[8], nq1);
    }};
}

/// Bir yarıda wd8 çıktıları (`p2..q2`): kayan toplam (her çıktı bir
/// öncekinden dört terimlik farkla; ilk toplama yuvarlama sabiti 4 katılır).
macro_rules! duz8_yari {
    ($x:expr) => {{
        let x: &[__m512i; 14] = $x;
        let (p3, p2, p1, p0, q0, q1, q2, q3) = (x[3], x[4], x[5], x[6], x[7], x[8], x[9], x[10]);
        let sh = |v: __m512i| _mm512_srli_epi16::<3>(v);
        // 3·p3 + 2·p2 + p1 + p0 + q0 + 4
        let mut s = t16(
            t16(t16(k2(p3), p3), k2(p2)),
            t16(t16(p1, p0), t16(q0, _mm512_set1_epi16(4))),
        );
        let mut o = [s; 6];
        o[0] = sh(s);
        s = kaydir16(s, p1, q1, p3, p2);
        o[1] = sh(s);
        s = kaydir16(s, p0, q2, p3, p1);
        o[2] = sh(s);
        s = kaydir16(s, q0, q3, p3, p0);
        o[3] = sh(s);
        s = kaydir16(s, q1, q3, p2, q0);
        o[4] = sh(s);
        s = kaydir16(s, q2, q3, p1, q1);
        o[5] = sh(s);
        o
    }};
}

/// Bir yarıda wd6 çıktıları (`p1..q1`): kayan toplam.
macro_rules! duz6_yari {
    ($x:expr) => {{
        let x: &[__m512i; 14] = $x;
        let (p2, p1, p0, q0, q1, q2) = (x[4], x[5], x[6], x[7], x[8], x[9]);
        let sh = |v: __m512i| _mm512_srli_epi16::<3>(v);
        // 3·p2 + 2·p1 + 2·p0 + q0 + 4
        let mut s = t16(
            t16(t16(k2(p2), p2), t16(k2(p1), k2(p0))),
            t16(q0, _mm512_set1_epi16(4)),
        );
        let mut o = [s; 4];
        o[0] = sh(s);
        s = kaydir16(s, q0, q1, p2, p2);
        o[1] = sh(s);
        s = kaydir16(s, q1, q2, p2, p1);
        o[2] = sh(s);
        s = kaydir16(s, q2, q2, p1, p0);
        o[3] = sh(s);
        o
    }};
}

/// Luma wd8 düz süzgeci: `use_flat` şeritlerinde `p2..q2`.
macro_rules! genis_duz8 {
    ($o:expr, $m:expr) => {{
        let o: &mut [__m512i; 14] = $o;
        let m: u64 = $m;
        let z = _mm512_setzero_si512();
        let (mut lo, mut hi) = ([z; 14], [z; 14]);
        for k in 0..14 {
            lo[k] = _mm512_unpacklo_epi8(o[k], z);
            hi[k] = _mm512_unpackhi_epi8(o[k], z);
        }
        let a = duz8_yari!(&lo);
        let b = duz8_yari!(&hi);
        for j in 0..6 {
            o[4 + j] = _mm512_mask_blend_epi8(m, o[4 + j], _mm512_packus_epi16(a[j], b[j]));
        }
    }};
}

/// Kroma wd6 düz süzgeci: `use_flat` şeritlerinde `p1..q1`.
macro_rules! genis_duz6 {
    ($o:expr, $m:expr) => {{
        let o: &mut [__m512i; 14] = $o;
        let m: u64 = $m;
        let z = _mm512_setzero_si512();
        let (mut lo, mut hi) = ([z; 14], [z; 14]);
        for k in 0..14 {
            lo[k] = _mm512_unpacklo_epi8(o[k], z);
            hi[k] = _mm512_unpackhi_epi8(o[k], z);
        }
        let a = duz6_yari!(&lo);
        let b = duz6_yari!(&hi);
        for j in 0..4 {
            o[5 + j] = _mm512_mask_blend_epi8(m, o[5 + j], _mm512_packus_epi16(a[j], b[j]));
        }
    }};
}

/// Luma wd16 düz süzgeci: `use16` şeritlerinde `p5..q5` (dav1d yöntemi: iki
/// girdi baytı `punpck` ile eşlenip `pmaddubsw` ile ağırlıklı toplanır; kayan
/// toplam yalnız iki 16 bit yazmaçta (lo/hi) tutulur, çıktı `pmulhrsw` ile
/// `(s + 8) >> 4` yuvarlanır).
macro_rules! genis_duz16 {
    ($o:expr, $m:expr) => {{
        let o: &mut [__m512i; 14] = $o;
        let m: u64 = $m;
        let (p6, p5, p4, p3, p2, p1, p0) = (o[0], o[1], o[2], o[3], o[4], o[5], o[6]);
        let (q0, q1, q2, q3, q4, q5, q6) = (o[7], o[8], o[9], o[10], o[11], o[12], o[13]);
        // Bayt çifti ağırlıkları (alt bayt ilk girdinin, üst bayt ikincinin).
        let w71 = _mm512_set1_epi16(0x0107);
        let w22 = _mm512_set1_epi16(0x0202);
        let w11 = _mm512_set1_epi16(0x0101);
        let wm1 = _mm512_set1_epi16(0x01FF); // (-1, +1)
        let r2048 = _mm512_set1_epi16(2048);
        macro_rules! cift {
            ($a:expr, $b:expr) => {{
                let (a, b) = ($a, $b);
                (_mm512_unpacklo_epi8(a, b), _mm512_unpackhi_epi8(a, b))
            }};
        }
        macro_rules! topla {
            ($s:expr, $c:expr, $w:expr) => {{
                let (c, w) = ($c, $w);
                (
                    _mm512_add_epi16($s.0, _mm512_maddubs_epi16(c.0, w)),
                    _mm512_add_epi16($s.1, _mm512_maddubs_epi16(c.1, w)),
                )
            }};
        }
        macro_rules! cikti {
            ($s:expr) => {{
                let s = $s;
                _mm512_packus_epi16(
                    _mm512_mulhrs_epi16(s.0, r2048),
                    _mm512_mulhrs_epi16(s.1, r2048),
                )
            }};
        }
        // p6·7 + p5·2 + p4·2 + p3 + p2 + p1 + p0 + q0
        let c63 = cift!(p6, p3);
        let mut s = (
            _mm512_maddubs_epi16(c63.0, w71),
            _mm512_maddubs_epi16(c63.1, w71),
        );
        s = topla!(s, cift!(p5, p4), w22);
        s = topla!(s, cift!(p2, p1), w11);
        s = topla!(s, cift!(p0, q0), w11);
        let mut r = [p5; 12];
        r[0] = cikti!(s);
        // Her adım: iki (çıkan, giren) çifti; ağırlık (-1, +1).
        s = topla!(s, c63, wm1);
        let c61 = cift!(p6, q1);
        s = topla!(s, c61, wm1);
        r[1] = cikti!(s);
        s = topla!(s, cift!(p6, p2), wm1);
        let c52 = cift!(p5, q2);
        s = topla!(s, c52, wm1);
        r[2] = cikti!(s);
        s = topla!(s, cift!(p6, p1), wm1);
        let c43 = cift!(p4, q3);
        s = topla!(s, c43, wm1);
        r[3] = cikti!(s);
        s = topla!(s, cift!(p6, p0), wm1);
        let c34 = cift!(p3, q4);
        s = topla!(s, c34, wm1);
        r[4] = cikti!(s);
        s = topla!(s, cift!(p6, q0), wm1);
        let c25 = cift!(p2, q5);
        s = topla!(s, c25, wm1);
        r[5] = cikti!(s);
        let c16 = cift!(p1, q6);
        s = topla!(s, c61, wm1);
        s = topla!(s, c16, wm1);
        r[6] = cikti!(s);
        s = topla!(s, c52, wm1);
        s = topla!(s, cift!(p0, q6), wm1);
        r[7] = cikti!(s);
        s = topla!(s, c43, wm1);
        s = topla!(s, cift!(q0, q6), wm1);
        r[8] = cikti!(s);
        s = topla!(s, c34, wm1);
        s = topla!(s, cift!(q1, q6), wm1);
        r[9] = cikti!(s);
        s = topla!(s, c25, wm1);
        s = topla!(s, cift!(q2, q6), wm1);
        r[10] = cikti!(s);
        s = topla!(s, c16, wm1);
        s = topla!(s, cift!(q3, q6), wm1);
        r[11] = cikti!(s);
        for j in 0..12 {
            o[1 + j] = _mm512_mask_blend_epi8(m, o[1 + j], r[j]);
        }
    }};
}

/// Ortak süzgeç gövdesi (satır içi açılan makro; `fn` olarak ayrı kalınca
/// çağrı sınırında 14 zmm yığına iniyordu): `$o` (`0 = p6 … 13 = q6`)
/// yerel `[__m512i; 14]` dizisinden süzülmüş değerleri yerinde yazar;
/// değişen aralığı `(w0, w1)` döndürür.
macro_rules! genis_suz {
    ($plane:expr, $o:expr, $e:expr, $iv:expr, $h:expr, $act:expr, $wide:expr, $w16:expr) => {{
        let (e, iv, h, act, wide, w16) = ($e, $iv, $h, $act, $wide, $w16);
        let o: &mut [__m512i; 14] = $o;
        'suz: {
        // Süzgeçler yalnız kendi (ayrık) şerit kümelerine yazar ve şerit bazında
    // hesaplar; bu yüzden tek dizi üzerinde yerinde çalışmak sonucu değiştirmez.
    let r = &*o;
    let (p3, p2, p1, p0) = (r[3], r[4], r[5], r[6]);
    let (q0, q1, q2, q3) = (r[7], r[8], r[9], r[10]);
    let (p6, p5, p4, q4, q5, q6) = (r[0], r[1], r[2], r[11], r[12], r[13]);
    let one = _mm512_set1_epi8(1);
    let le = |a: __m512i, b: __m512i| _mm512_cmple_epu8_mask(a, b);
    let ap1p0 = fark_u8(p1, p0);
    let aq1q0 = fark_u8(q1, q0);
    let ap0q0 = fark_u8(p0, q0);
    let ap1q1 = fark_u8(p1, q1);
    let half = _mm512_and_si512(_mm512_srli_epi16::<1>(ap1q1), _mm512_set1_epi8(0x7F));
    let mut fm = le(ap1p0, iv)
        & le(aq1q0, iv)
        & le(_mm512_adds_epu8(_mm512_adds_epu8(ap0q0, ap0q0), half), e)
        & act;
    let mut flat8in = 0u64;
    if wide != 0 {
        let c6 = le(fark_u8(p2, p1), iv) & le(fark_u8(q2, q1), iv);
        let mut f_in =
            le(fark_u8(p2, p0), one) & le(ap1p0, one) & le(aq1q0, one) & le(fark_u8(q2, q0), one);
        let c = if $plane == 0 {
            f_in &= le(fark_u8(p3, p0), one) & le(fark_u8(q3, q0), one);
            c6 & le(fark_u8(p3, p2), iv) & le(fark_u8(q3, q2), iv)
        } else {
            c6
        };
        fm &= !wide | c;
        flat8in = f_in & wide;
    }
    if fm == 0 {
        break 'suz (0, 0);
    }
    let mut use16 = 0u64;
    if w16 != 0 {
        let f_out = le(fark_u8(p6, p0), one)
            & le(fark_u8(p5, p0), one)
            & le(fark_u8(p4, p0), one)
            & le(fark_u8(q4, q0), one)
            & le(fark_u8(q5, q0), one)
            & le(fark_u8(q6, q0), one);
        use16 = fm & w16 & flat8in & f_out;
    }
    let use_flat = fm & wide & flat8in & !use16;
    let use4 = fm & !use16 & !use_flat;
    if use4 != 0 {
        genis_dar!(o, h, use4);
    }
    if use_flat != 0 {
        if $plane == 0 {
            genis_duz8!(o, use_flat);
        } else {
            genis_duz6!(o, use_flat);
        }
    }
    if use16 != 0 {
        genis_duz16!(o, use16);
        (1, 13)
    } else if use_flat != 0 {
        if $plane == 0 { (4, 10) } else { (5, 9) }
    } else {
        (5, 9)
    }
        }
    }};
}

/// Bir kenar satırındaki en çok 16 birimi (64 piksel) süzer. Satır
/// erişimleri sınırın dışına taşacaksa `false` döner (çağıran parçayı eski
/// yoldan işler).
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
#[allow(clippy::too_many_lines)]
fn lpf_v_genis_avx512<const PLANE: usize>(
    dst: &mut [u8],
    stride: usize,
    m128: __m128i,
    level: &[[u8; 4]],
    lvl_cur: usize,
    lvl_prev: usize,
    lvl_idx: usize,
    tabs: &GenisTablo,
    gy: usize,
    x0: usize,
    n_units: usize,
) -> bool {
    let n_px = 4 * n_units;
    let unit_mask: u64 = (1u64 << n_units) - 1;
    // --- birim değerleri (ilk 16 bayt) ---------------------------------------
    let m = _mm512_zextsi128_si512(m128);
    let max_v: i8 = if PLANE == 0 { 3 } else { 2 };
    let nz = _mm512_cmpneq_epi8_mask(m, _mm512_setzero_si512());
    if nz & unit_mask == 0 {
        return true;
    }
    let flat = level.as_flattened();
    let sel = _mm512_add_epi8(
        _mm512_maskz_mov_epi8(u64::MAX, mem::load_u8x64(&LVL_SEC)),
        _mm512_set1_epi8(lvl_idx as i8),
    );
    let lc = _mm512_permutexvar_epi8(sel, mem::load_u8_kn(&flat[lvl_cur * 4..], n_units * 4));
    let lp = _mm512_permutexvar_epi8(sel, mem::load_u8_kn(&flat[lvl_prev * 4..], n_units * 4));
    let l = _mm512_mask_blend_epi8(_mm512_cmpeq_epi8_mask(lc, _mm512_setzero_si512()), lc, lp);
    let mut active = nz
        & _mm512_cmple_epu8_mask(m, _mm512_set1_epi8(max_v))
        & _mm512_cmpneq_epi8_mask(l, _mm512_setzero_si512())
        & _mm512_cmplt_epu8_mask(l, _mm512_set1_epi8(64))
        & unit_mask;
    if active == 0 {
        return true;
    }
    let is16 = if PLANE == 0 {
        _mm512_cmpeq_epi8_mask(m, _mm512_set1_epi8(3)) & active
    } else {
        0
    };
    let row = 4 * gy;
    // dav1d `loop_filter` sınırları: wd16 üstte 7, altta 6 satır ister.
    if is16 != 0 && row < 7 {
        active &= !is16;
        if active == 0 {
            return true;
        }
    }
    let is16 = if row < 7 { 0 } else { is16 };
    let is_wide = _mm512_cmpge_epu8_mask(m, _mm512_set1_epi8(2)) & active;
    let (back, fwd) = if is16 != 0 {
        (7usize, 6usize)
    } else if is_wide != 0 {
        if PLANE == 0 { (4, 3) } else { (3, 2) }
    } else {
        (2, 1)
    };
    if row < back || (row + fwd) * stride + x0 + n_px > dst.len() {
        return false;
    }
    // --- birimden şeride ---------------------------------------------------
    let yay = mem::load_u8x64(&BIRIM_YAY);
    let spread = |v: __m512i| _mm512_permutexvar_epi8(yay, v);
    let e_u = _mm512_permutexvar_epi8(l, mem::load_u8x64(&tabs.e));
    let i_u = _mm512_permutexvar_epi8(l, mem::load_u8x64(&tabs.i));
    let h_u = _mm512_permutexvar_epi8(l, mem::load_u8x64(&tabs.h));
    let code_u = _mm512_maskz_mov_epi8(active, m);
    let e = spread(e_u);
    let iv = spread(i_u);
    let h = spread(h_u);
    let code = spread(code_u);
    let px_mask: u64 = if n_px == 64 {
        u64::MAX
    } else {
        (1u64 << n_px) - 1
    };
    let act = _mm512_cmpneq_epi8_mask(code, _mm512_setzero_si512()) & px_mask;
    let wide = _mm512_cmpge_epu8_mask(code, _mm512_set1_epi8(2)) & px_mask;
    let w16 = if PLANE == 0 {
        _mm512_cmpeq_epi8_mask(code, _mm512_set1_epi8(3)) & px_mask
    } else {
        0
    };
    // --- satırlar ------------------------------------------------------------
    let z = _mm512_setzero_si512();
    // Sabit indisli (açılmış) yükleme/saklama: dizi dinamik indisle erişilmediği için
    // yazmaçta kalır (yığına gidip gelme yazma→yükleme bekleyişi yaratıyordu).
    // Tam genişlikli (64 piksel) parça: (geri, ileri) satır sayısına göre sabit
    // gövde; satırlar `Pencere` ile tek denetimle ve genişlik dallanması olmadan
    // yüklenir/saklanır (dav1d `FILTER 4/8/16` seçimi).
    if n_px == 64 {
        macro_rules! tam {
            ($back:literal, $fwd:literal) => {{
                const ILK: usize = 7 - $back;
                const K: usize = $back + $fwd + 1;
                let off = (row - $back) * stride + x0;
                let Some(pw) = mem::Pencere::yeni(dst, off, stride, K, 64) else {
                    return false;
                };
                let mut im = pw.imlec::<64>(0);
                let rows = im.satirlar::<K, 64>();
                let mut r = [z; 14];
                for i in 0..K {
                    r[ILK + i] = mem::load_u8x64(rows[i]);
                }
                let (w0, w1) = genis_suz!(PLANE, &mut r, e, iv, h, act, wide, w16);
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
    let first = 7 - back;
    let last = 8 + fwd;
    let mut r = [z; 14];
    macro_rules! yukle {
        ($($k:literal)*) => {$(
            if first <= $k && $k < last {
                r[$k] = genis_yukle(&dst[(row + $k - 7) * stride + x0..], n_px);
            }
        )*};
    }
    yukle!(0 1 2 3 4 5 6 7 8 9 10 11 12 13);
    let (w0, w1) = genis_suz!(PLANE, &mut r, e, iv, h, act, wide, w16);
    macro_rules! sakla {
        ($($k:literal)*) => {$(
            if w0 <= $k && $k < w1 {
                genis_sakla(&mut dst[(row + $k - 7) * stride + x0..], r[$k], n_px);
            }
        )*};
    }
    sakla!(0 1 2 3 4 5 6 7 8 9 10 11 12 13);
    true
}

/// Dört 128 bit şeritte aynı anda 16×16 bayt devrik (şerit içi; iki kez
/// uygulanınca kimlik). Makro: işlev olarak derleyici satır dışı bırakınca
/// 16 zmm'lik dizi yığına iniyordu (inline kararı çağıran sayısına bağlı).
macro_rules! devrik16 {
    ($z:expr) => {{
        let z: &mut [__m512i; 16] = $z;
        let mut s1 = *z;
        for i in 0..8 {
            s1[i] = _mm512_unpacklo_epi8(z[2 * i], z[2 * i + 1]);
            s1[i + 8] = _mm512_unpackhi_epi8(z[2 * i], z[2 * i + 1]);
        }
        let mut s2 = s1;
        for g in 0..2 {
            for j in 0..4 {
                let (a, b) = (s1[8 * g + 2 * j], s1[8 * g + 2 * j + 1]);
                s2[8 * g + j] = _mm512_unpacklo_epi16(a, b);
                s2[8 * g + 4 + j] = _mm512_unpackhi_epi16(a, b);
            }
        }
        let mut s3 = s2;
        for q in 0..4 {
            for k in 0..2 {
                let (a, b) = (s2[4 * q + 2 * k], s2[4 * q + 2 * k + 1]);
                s3[4 * q + k] = _mm512_unpacklo_epi32(a, b);
                s3[4 * q + 2 + k] = _mm512_unpackhi_epi32(a, b);
            }
        }
        for p in 0..8 {
            let (a, b) = (s3[2 * p], s3[2 * p + 1]);
            z[2 * p] = _mm512_unpacklo_epi64(a, b);
            z[2 * p + 1] = _mm512_unpackhi_epi64(a, b);
        }
    }};
}

/// `[0, 4, 8, …, 60]`: 16 hücrenin (4 bayt) `lvl_idx`'inci baytlarını seçen
/// `vpermb` dizin tablosu (`lvl_idx` çalışma zamanında eklenir).
const fn seviye_dizin() -> [u8; 64] {
    let mut v = [0u8; 64];
    let mut i = 0;
    while i < 16 {
        v[i] = (4 * i) as u8;
        i += 1;
    }
    v
}

static SEVIYE_DIZIN: [u8; 64] = seviye_dizin();

/// 16 ardışık hücreyi (`[u8; 4]`) 64 baytlık vektör olarak yükler.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
#[inline]
fn hucre16_yukle(level: &[[u8; 4]], at: usize) -> __m512i {
    let c: &[[u8; 4]; 16] = mem::chunk::<[u8; 4], 16>(level, at);
    mem::load_u8x64(bytemuck::cast_ref(c))
}

/// 16 sütun × en çok 16 birimlik karonun (`gx0..gx0 + 16`, `gy0..gy0 +
/// n_units`) maske kodlarını, mevcut ve önceki sütun seviyelerini tek devrikle
/// sütun vektörlerine çevirir: dönen `zr[c]`'nin 128 bitlik şeritleri sütun
/// `gx0 + c` için `[maske, mevcut seviye, önceki seviye]`dir (birim sırasıyla,
/// `n_units` sonrası sıfır). Okuma sınırın dışına taşacaksa `None`.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
#[inline]
pub(super) fn h_tile_topla(
    mk: &MaskKaynak<'_>,
    level: &[[u8; 4]],
    lvl_stride: usize,
    lvl_idx: usize,
    gx0: usize,
    gy0: usize,
    n_units: usize,
    zr: &mut [__m512i; 16],
) -> bool {
    let gl = gy0 + n_units - 1;
    if gx0 == 0
        || (mk.bit.is_none() && mk.bayt.len() < gl * mk.adim + gx0 + 16)
        || level.len() < gl * lvl_stride + gx0 + 16
    {
        return false;
    }
    let idx = _mm512_add_epi8(
        mem::load_u8x64(&SEVIYE_DIZIN),
        _mm512_set1_epi8(lvl_idx as i8),
    );
    let z = _mm512_setzero_si512();
    *zr = [z; 16];
    for k in 0..n_units {
        let gy = gy0 + k;
        // Bit maskesinde maske şeridi sıfır kalır (sütun kodları bitlerden gelir).
        let m = if mk.bit.is_some() {
            _mm_setzero_si128()
        } else {
            mem::load_u8x16(mem::chunk::<u8, 16>(mk.bayt, gy * mk.adim + gx0))
        };
        let cur = _mm512_permutexvar_epi8(idx, hucre16_yukle(level, gy * lvl_stride + gx0));
        let prv = _mm512_permutexvar_epi8(idx, hucre16_yukle(level, gy * lvl_stride + gx0 - 1));
        let v = _mm512_zextsi128_si512(m);
        let v = _mm512_inserti32x4::<1>(v, _mm512_castsi512_si128(cur));
        zr[k] = _mm512_inserti32x4::<2>(v, _mm512_castsi512_si128(prv));
    }
    devrik16!(zr);
    true
}

/// Bir sütundaki en çok 16 birimin maske/seviye değerlerini birim başına
/// toplar (eski yol: tek tek bayt okuma) ve [`lpf_h_genis_govde`]'yi çağırır.
/// Karo yolu ([`lpf_h_tile_avx512`]) toplamayı 16 sütun için tek devrikle yapar;
/// bu işlev karo sınır denetimini geçemeyen parçalar içindir.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
#[inline]
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn lpf_h_genis_avx512<const PLANE: usize>(
    dst: &mut [u8],
    stride: usize,
    mk: &MaskKaynak<'_>,
    level: &[[u8; 4]],
    lvl_stride: usize,
    lvl_idx: usize,
    tabs: &GenisTablo,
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
    lpf_h_genis_govde::<PLANE>(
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

/// Bir sütundaki en çok 16 birimi (64 satır) dikey kenarda süzer (dav1d
/// `lpf_h_sb_*` yöntemi): satırlar 16 bayt okunur, şerit içi devrikle
/// sütun vektörlerine çevrilir, ortak gövdeyle süzülür ve geri yazılır.
/// `mv16`/`lc16`/`lp16`: birim başına maske kodu, mevcut ve önceki sütun
/// seviyesi (ilk `n_units` bayt; sonrası sıfır). Erişim sınırın dışına
/// taşacaksa `false` döner.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
#[inline]
#[allow(clippy::too_many_arguments)]
fn lpf_h_genis_govde<const PLANE: usize>(
    dst: &mut [u8],
    stride: usize,
    tabs: &GenisTablo,
    gx: usize,
    gy0: usize,
    n_units: usize,
    mv16: __m128i,
    lc16: __m128i,
    lp16: __m128i,
) -> bool {
    // Satır sayısı 16'nın katı olan (yaygın) parçalar için sabit `NL`'li ayrı
    // gövdeler: yükleme/saklama dalları ve diziler derleme zamanında çözülür
    // ve 16 sütun vektörü yazmaçta kalabilir.
    macro_rules! cagri {
        ($nl:literal) => {
            lpf_h_genis_govde_nl::<PLANE, $nl>(
                dst, stride, tabs, gx, gy0, n_units, mv16, lc16, lp16,
            )
        };
    }
    match n_units {
        4 => cagri!(1),
        8 => cagri!(2),
        12 => cagri!(3),
        16 => cagri!(4),
        _ => cagri!(0),
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
#[inline(never)]
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn lpf_h_genis_govde_nl<const PLANE: usize, const NL: usize>(
    dst: &mut [u8],
    stride: usize,
    tabs: &GenisTablo,
    gx: usize,
    gy0: usize,
    n_units: usize,
    mv16: __m128i,
    lc16: __m128i,
    lp16: __m128i,
) -> bool {
    let x = 4 * gx;
    let n_rows = if NL == 0 { 4 * n_units } else { 16 * NL };
    let row0 = 4 * gy0;
    // `stride` sınırı: satır ofsetlerinin taşmadığını derleyiciye bildirir
    // (satır başına sınır denetimleri tek denetime iner).
    if stride > (1 << 40) || x < 8 || (row0 + n_rows - 1) * stride + x + 8 > dst.len() {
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
    let m = _mm512_maskz_mov_epi8(active, mv);
    let l = _mm512_maskz_mov_epi8(active, lv);
    let yay = mem::load_u8x64(&BIRIM_YAY);
    let spread = |v: __m512i| _mm512_permutexvar_epi8(yay, v);
    let e = spread(_mm512_permutexvar_epi8(l, mem::load_u8x64(&tabs.e)));
    let iv = spread(_mm512_permutexvar_epi8(l, mem::load_u8x64(&tabs.i)));
    let h = spread(_mm512_permutexvar_epi8(l, mem::load_u8x64(&tabs.h)));
    let code = spread(m);
    let px_mask: u64 = if n_rows == 64 {
        u64::MAX
    } else {
        (1u64 << n_rows) - 1
    };
    let act = _mm512_cmpneq_epi8_mask(code, _mm512_setzero_si512()) & px_mask;
    let wide = _mm512_cmpge_epu8_mask(code, _mm512_set1_epi8(2)) & px_mask;
    let w16 = if PLANE == 0 {
        _mm512_cmpeq_epi8_mask(code, _mm512_set1_epi8(3)) & px_mask
    } else {
        0
    };
    // --- satırları yükle ve devir --------------------------------------------
    let z0 = _mm512_setzero_si512();
    let mut zr = [z0; 16];
    let base = row0 * stride + x - 8;
    let row_at = |j: usize| mem::load_u8x16(mem::chunk::<u8, 16>(dst, base + j * stride));
    // 16 satırın katı olan parçalar (16/32/48/64 satır: 4/8/12/16 birim) tek
    // dilim ve satır başına dalsız yüklenir/saklanır (`NL` = 128 bitlik şerit
    // sayısı); diğer uzunluklar satır başına dallı genel yoldan geçer. Dizi
    // açık ifadeyle kurulur; döngüyle kurulunca yığına yazılıp `memcpy` ile
    // taşınıyor ve satır başına sınır dalları ölçülebilir süre alıyordu.
    // Kapanış yerine makro: kapanış satır dışı kalınca her çağrı bütün
    // zmm'leri yığına taşırıyordu.
    macro_rules! yukle_nl {
        ($nl:literal) => {{
            // Satırlar `Pencere` imleciyle dört satırlık gruplar hâlinde sırayla
            // tüketilir (adres: grup başına bir `lea`, satır başına çarpma yok).
            let Some(pw) = mem::Pencere::yeni(dst, base, stride, 16 * $nl, 16) else {
                return false;
            };
            let mut im = pw.imlec::<16>(0);
            let mut s: [__m512i; 16] = [z0; 16];
            macro_rules! lane {
                ($l:literal) => {{
                    let [a0, a1, a2, a3] = im.satirlar::<4, 16>();
                    let [a4, a5, a6, a7] = im.satirlar::<4, 16>();
                    let [a8, a9, a10, a11] = im.satirlar::<4, 16>();
                    let [a12, a13, a14, a15] = im.satirlar::<4, 16>();
                    let rows = [
                        a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15,
                    ];
                    for r in 0..16 {
                        let x = mem::load_u8x16(rows[r]);
                        s[r] = if $l == 0 {
                            _mm512_castsi128_si512(x)
                        } else {
                            _mm512_inserti32x4::<$l>(s[r], x)
                        };
                    }
                }};
            }
            lane!(0);
            if $nl > 1 {
                lane!(1);
            }
            if $nl > 2 {
                lane!(2);
            }
            if $nl > 3 {
                lane!(3);
            }
            zr = s;
        }};
    }
    match NL {
        1 => yukle_nl!(1),
        2 => yukle_nl!(2),
        3 => yukle_nl!(3),
        4 => yukle_nl!(4),
        _ => {
            for (r, zv) in zr.iter_mut().enumerate() {
                let mut v = z0;
                if r < n_rows {
                    v = _mm512_castsi128_si512(row_at(r));
                }
                if 16 + r < n_rows {
                    v = _mm512_inserti32x4::<1>(v, row_at(16 + r));
                }
                if 32 + r < n_rows {
                    v = _mm512_inserti32x4::<2>(v, row_at(32 + r));
                }
                if 48 + r < n_rows {
                    v = _mm512_inserti32x4::<3>(v, row_at(48 + r));
                }
                *zv = v;
            }
        }
    }
    devrik16!(&mut zr);
    let Ok(sutun) = <&mut [__m512i; 14]>::try_from(&mut zr[1..15]) else {
        return false;
    };
    let (w0, w1) = genis_suz!(PLANE, sutun, e, iv, h, act, wide, w16);
    if w0 >= w1 {
        return true;
    }
    devrik16!(&mut zr);
    macro_rules! sakla_nl {
        ($nl:literal) => {{
            let Some(mut pw) = mem::PencereMut::yeni(dst, base, stride, 16 * $nl, 16) else {
                return false;
            };
            let mut im = pw.imlec::<16>(0);
            macro_rules! lane {
                ($l:literal) => {{
                    macro_rules! grup {
                        ($g:literal) => {{
                            let rows = im.satirlar_mut::<4, 16>();
                            for (i, d) in rows.into_iter().enumerate() {
                                let v = zr[4 * $g + i];
                                mem::store_u8x16(
                                    d,
                                    if $l == 0 {
                                        _mm512_castsi512_si128(v)
                                    } else {
                                        _mm512_extracti32x4_epi32::<$l>(v)
                                    },
                                );
                            }
                        }};
                    }
                    grup!(0);
                    grup!(1);
                    grup!(2);
                    grup!(3);
                }};
            }
            lane!(0);
            if $nl > 1 {
                lane!(1);
            }
            if $nl > 2 {
                lane!(2);
            }
            if $nl > 3 {
                lane!(3);
            }
        }};
    }
    match NL {
        1 => sakla_nl!(1),
        2 => sakla_nl!(2),
        3 => sakla_nl!(3),
        4 => sakla_nl!(4),
        _ => {
            for (r, zv) in zr.iter().enumerate() {
                let v = *zv;
                let mut put = |j: usize, x: __m128i| {
                    mem::store_u8x16(mem::chunk_mut::<u8, 16>(dst, base + j * stride), x);
                };
                if r < n_rows {
                    put(r, _mm512_castsi512_si128(v));
                }
                if 16 + r < n_rows {
                    put(16 + r, _mm512_extracti32x4_epi32::<1>(v));
                }
                if 32 + r < n_rows {
                    put(32 + r, _mm512_extracti32x4_epi32::<2>(v));
                }
                if 48 + r < n_rows {
                    put(48 + r, _mm512_extracti32x4_epi32::<3>(v));
                }
            }
        }
    }
    true
}

/// `(a + b)`, 16 bit.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
#[inline]
fn t16(a: __m512i, b: __m512i) -> __m512i {
    _mm512_add_epi16(a, b)
}

/// `2·a`, 16 bit.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
#[inline]
fn k2(a: __m512i) -> __m512i {
    _mm512_slli_epi16::<1>(a)
}

/// `s + a + b − c − d` (16 bit kayan toplam adımı).
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
#[inline]
fn kaydir16(s: __m512i, a: __m512i, b: __m512i, c: __m512i, d: __m512i) -> __m512i {
    _mm512_sub_epi16(
        _mm512_add_epi16(s, _mm512_add_epi16(a, b)),
        _mm512_add_epi16(c, d),
    )
}

/// `[0, 4, 8, …, 60]`: dört baytlık seviye hücrelerinden birini seçer.
const fn lvl_sec() -> [u8; 64] {
    let mut v = [0u8; 64];
    let mut i = 0;
    while i < 16 {
        v[i] = (4 * i) as u8;
        i += 1;
    }
    v
}

static LVL_SEC: [u8; 64] = lvl_sec();
