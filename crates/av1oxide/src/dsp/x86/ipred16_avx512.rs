//! AVX-512 (Ice Lake) 16-bpc (`10/12` bit ortak) intra tahmin çekirdekleri (`9` kayıt / `18` yuva; P45 Adım 2).
//!
//! ## Kaynak eşlemesi (`dav1d` @ `99f3354`, salt-okunur)
//!
//! `src/x86/ipred.h:142-151` kapsam eşitliği gereği 16-bpc AVX-512ICL yalnızca
//! `8` `intra_pred` kipi (`Paeth`, `Smooth`, `SmoothH`, `SmoothV`, `Z1`, `Z2`,
//! `Z3`, `Filter`) ve `pal_pred` (`1`) için tanımlanır (`DC`, `VERT`, `HOR`,
//! `LEFT_DC`, `TOP_DC`, `DC_128`, `cfl_ac[3]` ve `cfl_pred[4]` 16-bpc'de
//! `avx2`'de kalır):
//!
//! | Yuva | Sembol | Kaynak |
//! |---|---|---|
//! | `intra_pred[PAETH_PRED]` (`D01647`) | `dav1d_ipred_paeth_16bpc_avx512icl` | `src/x86/ipred16_avx512.asm:117-227` |
//! | `intra_pred[SMOOTH_V_PRED]` (`D01665`) | `dav1d_ipred_smooth_v_16bpc_avx512icl` | `src/x86/ipred16_avx512.asm:229-313` |
//! | `intra_pred[SMOOTH_H_PRED]` (`D01653`) | `dav1d_ipred_smooth_h_16bpc_avx512icl` | `src/x86/ipred16_avx512.asm:315-419` |
//! | `intra_pred[SMOOTH_PRED]` (`D01659`) | `dav1d_ipred_smooth_16bpc_avx512icl` | `src/x86/ipred16_avx512.asm:421-570` |
//! | `intra_pred[Z1_PRED]` (`D01681`) | `dav1d_ipred_z1_16bpc_avx512icl` | `src/x86/ipred16_avx512.asm:572-1215` |
//! | `intra_pred[Z2_PRED]` (`D01687`) | `dav1d_ipred_z2_16bpc_avx512icl` | `src/x86/ipred16_avx512.asm:1217-1895` |
//! | `intra_pred[Z3_PRED]` (`D01693`) | `dav1d_ipred_z3_16bpc_avx512icl` | `src/x86/ipred16_avx512.asm:1897-2418` |
//! | `intra_pred[FILTER_PRED]` (`D01631`) | `dav1d_ipred_filter_16bpc_avx512icl` | `src/x86/ipred16_avx512.asm:2521-2658` |
//! | `pal_pred` (`D01699`) | `dav1d_pal_pred_16bpc_avx512icl` | `src/x86/ipred16_avx512.asm:2420-2511` |
//!
//! ## Yalıtım ve güvenlik (P34 / GUV-02 / GUV-04)
//!
//! - Bütün SIMD işlevleri `#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]`
//!   taşır; `vpgather*`/`vpscatter*` üretilmez (`0` gather/scatter, `SLOW_GATHER`
//!   engeli yoktur).
//! - Kopyasız O(1) sözleşme: girişlerde `ipred16_ssse3` içindeki ortak sözleşme
//!   denetleyicileri kullanılır; sözleşme dışı girdide skaler gövdeye devredilir.

#![allow(unsafe_code)]
#![allow(clippy::too_many_arguments)]
#![allow(clippy::needless_range_loop)]

use core::arch::x86_64::{
    __m128i, __m256i, __m512i, _mm_abs_epi16, _mm_add_epi16, _mm_blendv_epi8, _mm_bsrli_si128,
    _mm_cmpeq_epi16, _mm_cmpgt_epi16, _mm_cvtsi64_si128, _mm_cvtsi128_si64, _mm_dpwssd_epi32,
    _mm_insert_epi16, _mm_max_epi16, _mm_min_epi16, _mm_mulhrs_epi16, _mm_packs_epi32,
    _mm_set1_epi16, _mm_set1_epi32, _mm_setr_epi8, _mm_setr_epi16, _mm_setzero_si128,
    _mm_shuffle_epi8, _mm_srai_epi32, _mm_sub_epi16, _mm_unpackhi_epi16, _mm_unpackhi_epi32,
    _mm_unpackhi_epi64, _mm_unpacklo_epi16, _mm_unpacklo_epi32, _mm_unpacklo_epi64,
    _mm256_abs_epi16, _mm256_add_epi16, _mm256_blendv_epi8, _mm256_broadcastd_epi32,
    _mm256_broadcastsi128_si256, _mm256_castsi256_si128, _mm256_cmpeq_epi16, _mm256_cmpgt_epi16,
    _mm256_cvtepi8_epi16, _mm256_cvtepu8_epi32, _mm256_dpwssd_epi32, _mm256_extracti128_si256,
    _mm256_min_epi16, _mm256_mulhrs_epi16, _mm256_multishift_epi64_epi8, _mm256_or_si256,
    _mm256_packs_epi32, _mm256_permutexvar_epi16, _mm256_set1_epi16, _mm256_set1_epi32,
    _mm256_set1_epi64x, _mm256_setr_epi16, _mm256_shuffle_epi32, _mm256_slli_epi32,
    _mm256_srai_epi32, _mm256_srli_epi16, _mm256_srli_epi32, _mm256_sub_epi16,
    _mm256_unpackhi_epi16, _mm256_unpacklo_epi16, _mm512_abs_epi16, _mm512_add_epi16,
    _mm512_broadcast_i32x4, _mm512_castsi512_si128, _mm512_castsi512_si256,
    _mm512_cmpeq_epi16_mask, _mm512_cmpgt_epi16_mask, _mm512_cvtepu8_epi32, _mm512_dpwssd_epi32,
    _mm512_extracti32x4_epi32, _mm512_mask_blend_epi16, _mm512_mulhrs_epi16,
    _mm512_multishift_epi64_epi8, _mm512_packs_epi32, _mm512_permutexvar_epi16, _mm512_set1_epi16,
    _mm512_set1_epi32, _mm512_set1_epi64, _mm512_setr_epi32, _mm512_shuffle_i32x4,
    _mm512_srai_epi32, _mm512_srli_epi16, _mm512_sub_epi16, _mm512_unpackhi_epi16,
    _mm512_unpacklo_epi16,
};

use crate::cpu::Avx512IclToken;
use crate::dsp::ipred::{AngularPredFn, Edge, IntraPredMode, PalPredFn};
use crate::dsp::ipred::{filter_edge_u16, upsample_edge_u16};
use crate::dsp::ipred_tables::{DR_INTRA_DERIVATIVE, FILTER_INTRA_TAPS, SM_WEIGHTS};
use crate::dsp::x86::ipred16_ssse3::{
    Kenar16, angular_kontrol_16, get_filter_strength, get_upsample, hizli_4x4_16,
    pal_pred_kontrol_16, read_px_16, z1_hazirla_16, z2_hazirla_16, z3_hazirla_16,
};
use crate::dsp::x86::mem;
use crate::frame::BitDepth;
use core::arch::x86_64::{
    _mm_add_epi32, _mm_cvtepu16_epi32, _mm_extract_epi16, _mm_mask_blend_epi16, _mm_max_epi32,
    _mm_min_epi32, _mm_mullo_epi16, _mm_mullo_epi32, _mm_packus_epi32, _mm_slli_si128,
    _mm_srli_epi16, _mm_srli_si128, _mm_sub_epi32, _mm256_add_epi32, _mm256_and_si256,
    _mm256_castsi128_si256, _mm256_cvtepi32_epi16, _mm256_cvtepu16_epi32, _mm256_inserti128_si256,
    _mm256_mask_blend_epi16, _mm256_max_epi32, _mm256_min_epi32, _mm256_movepi16_mask,
    _mm256_mullo_epi16, _mm256_mullo_epi32, _mm256_setzero_si256, _mm256_slli_epi16,
    _mm256_srai_epi16, _mm256_sub_epi32, _mm512_add_epi32, _mm512_castsi256_si512,
    _mm512_cvtepi32_epi16, _mm512_cvtepu16_epi32, _mm512_inserti32x4,
    _mm512_mask_blend_epi16 as harmanla16, _mm512_max_epi16, _mm512_max_epi32, _mm512_min_epi16,
    _mm512_min_epi32, _mm512_mullo_epi16, _mm512_mullo_epi32, _mm512_permutex2var_epi16,
    _mm512_setzero_si512, _mm512_sub_epi32,
};

const TMP_BASE: isize = 128;

// ---------------------------------------------------------------------------
// Kenar süzgeci ve yukarı örnekleme (dav1d `filter_edge` / `upsample_edge`)
// ---------------------------------------------------------------------------

/// AVX512ICL gövdelerinin kenar işlemleri. Tür modül dışına açılmaz ve yalnız
/// `Avx512IclToken` ile verilen gövdelerin hazırlığında kullanılır.
struct Avx512Kenar16;

impl Kenar16 for Avx512Kenar16 {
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
        // SAFETY: (1) ISA: `Avx512Kenar16` yalnız bu modülün AVX512ICL
        // gövdelerinde (adresleri `Avx512IclToken` ile verilir) kullanılır;
        // AVX-512F/BW/VL tespit edilmiştir. (2) sınır: gövde her erişimi dilim
        // denetimli yardımcılarla yapar, sözleşme dışında skaler yola düşer.
        // (3) hizalama/takma ad: `out` tek `&mut`, `edge` salt okunur.
        unsafe {
            filter_edge16_avx512(out, sz, lim_from, lim_to, edge, in_base, from, to, strength);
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
        // SAFETY: (1) ISA: `suz` gibi yalnız AVX512ICL gövdelerinden ulaşılır.
        // (2) sınır: gövde erişimlerini dilim denetimli yardımcılarla yapar,
        // sözleşme dışında skaler yola düşer. (3) hizalama/takma ad: `out` tek
        // `&mut`, `edge` salt okunur.
        unsafe { upsample_edge16_avx512(out, hsz, edge, in_base, from, to, bitdepth_max) }
    }
}

/// `0, 1, …, 31` (kelime rampası).
static RAMPA16: [i16; 32] = {
    let mut v = [0i16; 32];
    let mut i = 0;
    while i < 32 {
        v[i] = i as i16;
        i += 1;
    }
    v
};

/// `[0, 32, 1, 33, …]`: iki yazmacın ilk 16 kelimesini sırayla dizer.
static SERPISTIR16: [i16; 32] = {
    let mut v = [0i16; 32];
    let mut i = 0;
    while i < 16 {
        v[2 * i] = i as i16;
        v[2 * i + 1] = (32 + i) as i16;
        i += 1;
    }
    v
};

/// Kenar girdisi `in[j] = edge[in_base + from + j]`, `j ∈ [0, len)`. Çıktı
/// `i`'nin dokunuşu `t` için `in[clip(i + t − from, 0, len − 1)]`; 32 çıktılık
/// parça `i0`'dan başlar. Pencere `in[b .. b + 64]` iki yazmaçtadır (`b` =
/// parçanın en küçük kesilmiş dizini; açıklık en çok 36 kelime).
#[derive(Clone, Copy)]
struct KenarPencere {
    lo: __m512i,
    hi: __m512i,
    b: isize,
    len: isize,
    from: isize,
    i0: isize,
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
#[inline]
fn kenar_pencere(
    bytes: &[u8],
    s0: usize,
    len: usize,
    from: isize,
    i0: usize,
    t_min: isize,
) -> KenarPencere {
    let b = (i0 as isize + t_min - from).clamp(0, len as isize - 1);
    let nw = (len - b as usize).min(64);
    let kaynak = &bytes[s0 + 2 * b as usize..];
    let lo = mem::load_u8_kn(kaynak, (2 * nw).min(64));
    let hi = if nw > 32 {
        mem::load_u8_kn(&kaynak[64..], 2 * nw - 64)
    } else {
        _mm512_setzero_si512()
    };
    KenarPencere {
        lo,
        hi,
        b,
        len: len as isize,
        from,
        i0: i0 as isize,
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
#[inline]
fn kenar_dokunus16(p: &KenarPencere, ramp: __m512i, t: isize) -> __m512i {
    let j = _mm512_add_epi16(ramp, _mm512_set1_epi16((p.i0 + t - p.from) as i16));
    let j = _mm512_min_epi16(
        _mm512_max_epi16(j, _mm512_setzero_si512()),
        _mm512_set1_epi16((p.len - 1) as i16),
    );
    let idx = _mm512_sub_epi16(j, _mm512_set1_epi16(p.b as i16));
    _mm512_permutex2var_epi16(p.lo, idx, p.hi)
}

/// Kenar girdisi dilimde mi? `in[0]`'ın bayt ofseti ve `len`.
#[inline(always)]
fn kenar_girdisi(edge: Edge<'_>, in_base: isize, from: isize, to: isize) -> Option<(usize, usize)> {
    let len = to - from;
    let s0 = edge.topleft as isize + 2 * (in_base + from);
    if len <= 0 || len > 4096 || s0 < 0 || s0 as usize + 2 * len as usize > edge.bytes.len() {
        return None;
    }
    Some((s0 as usize, len as usize))
}

/// 16 bpc kenar süzgeci (dav1d `filter_edge`), AVX512ICL: 32 çıktılık her
/// parçada beş dokunuş iki yazmaçlık pencereden `vpermi2w` ile toplanır.
/// Değerler en çok 12 bit ve ağırlık toplamı 16 olduğundan toplam `u16`'ya
/// sığar.
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
#[allow(clippy::too_many_arguments)]
fn filter_edge16_avx512(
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
    let Some((s0, len)) = kenar_girdisi(edge, in_base, from, to)
        .filter(|_| (1..=3).contains(&strength) && sz <= out.len() && sz <= 4096)
    else {
        return filter_edge_u16(out, sz, lim_from, lim_to, edge, in_base, from, to, strength);
    };
    const KERNEL: [[i16; 5]; 3] = [[0, 4, 8, 4, 0], [0, 5, 6, 5, 0], [2, 4, 4, 4, 2]];
    let k = KERNEL[strength - 1];
    let copy_end = usize::try_from(lim_from).map_or(0, |v| v.min(sz));
    let filter_end = usize::try_from(lim_to)
        .map_or(0, |v| v.min(sz))
        .max(copy_end);
    let ramp = mem::load_i16x32(&RAMPA16);
    let r8 = _mm512_set1_epi16(8);
    let mut i0 = 0;
    while i0 < sz {
        let n = (sz - i0).min(32);
        let p = kenar_pencere(edge.bytes, s0, len, from, i0, -2);
        let p2 = kenar_dokunus16(&p, ramp, 0);
        let mut s = _mm512_mullo_epi16(p2, _mm512_set1_epi16(k[2]));
        for (t, w) in [(-1isize, k[1]), (1, k[3])] {
            s = _mm512_add_epi16(
                s,
                _mm512_mullo_epi16(kenar_dokunus16(&p, ramp, t), _mm512_set1_epi16(w)),
            );
        }
        if k[0] != 0 {
            for t in [-2isize, 2] {
                s = _mm512_add_epi16(
                    s,
                    _mm512_mullo_epi16(kenar_dokunus16(&p, ramp, t), _mm512_set1_epi16(k[0])),
                );
            }
        }
        let filt = _mm512_srli_epi16::<4>(_mm512_add_epi16(s, r8));
        let bits = |e: usize| {
            let e = e.saturating_sub(i0).min(32);
            if e == 32 { u32::MAX } else { (1u32 << e) - 1 }
        };
        let fmask = bits(filter_end) & !bits(copy_end);
        mem::store_i16_kn(&mut out[i0..], harmanla16(fmask, p2, filt), n);
        i0 += 32;
    }
}

/// 16 bpc kenar yukarı örneklemesi (dav1d `upsample_edge`), AVX512ICL
/// (`hsz ≤ 16`: tek parça; ara değerler 32 bit hesaplanır).
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
fn upsample_edge16_avx512(
    out: &mut [i16],
    hsz: usize,
    edge: Edge<'_>,
    in_base: isize,
    from: isize,
    to: isize,
    bitdepth_max: i32,
) {
    let Some((s0, len)) = kenar_girdisi(edge, in_base, from, to)
        .filter(|_| (1..=16).contains(&hsz) && 2 * hsz - 1 <= out.len())
    else {
        return upsample_edge_u16(out, hsz, edge, in_base, from, to, bitdepth_max);
    };
    let ramp = mem::load_i16x32(&RAMPA16);
    let p = kenar_pencere(edge.bytes, s0, len, from, 0, -1);
    let genis =
        |t: isize| _mm512_cvtepu16_epi32(_mm512_castsi512_si256(kenar_dokunus16(&p, ramp, t)));
    let b16 = kenar_dokunus16(&p, ramp, 0);
    let (a, b, c, d) = (
        genis(-1),
        _mm512_cvtepu16_epi32(_mm512_castsi512_si256(b16)),
        genis(1),
        genis(2),
    );
    let f = _mm512_sub_epi32(
        _mm512_mullo_epi32(_mm512_add_epi32(b, c), _mm512_set1_epi32(9)),
        _mm512_add_epi32(a, d),
    );
    let f = _mm512_srai_epi32::<4>(_mm512_add_epi32(f, _mm512_set1_epi32(8)));
    let f = _mm512_min_epi32(
        _mm512_max_epi32(f, _mm512_setzero_si512()),
        _mm512_set1_epi32(bitdepth_max),
    );
    let f = _mm512_castsi256_si512(_mm512_cvtepi32_epi16(f));
    let karisik = _mm512_permutex2var_epi16(b16, mem::load_i16x32(&SERPISTIR16), f);
    mem::store_i16_kn(out, karisik, 2 * hsz - 1);
}

/// `intra_pred[mode]` 16-bpc AVX-512ICL yuva kurucusu (yalnız `8` kip:
/// `Paeth`, `Smooth`, `SmoothH`, `SmoothV`, `Z1`, `Z2`, `Z3`, `Filter`).
#[must_use]
pub const fn intra_pred_fn(_token: Avx512IclToken, mode: IntraPredMode) -> Option<AngularPredFn> {
    match mode {
        IntraPredMode::Paeth => Some(ipred_paeth_16bpc_avx512),
        IntraPredMode::Smooth => Some(ipred_smooth_16bpc_avx512),
        IntraPredMode::SmoothH => Some(ipred_smooth_h_16bpc_avx512),
        IntraPredMode::SmoothV => Some(ipred_smooth_v_16bpc_avx512),
        IntraPredMode::Z1 => Some(ipred_z1_16bpc_avx512),
        IntraPredMode::Z2 => Some(ipred_z2_16bpc_avx512),
        IntraPredMode::Z3 => Some(ipred_z3_16bpc_avx512),
        IntraPredMode::Filter => Some(ipred_filter_16bpc_avx512),
        IntraPredMode::Dc
        | IntraPredMode::Vert
        | IntraPredMode::Hor
        | IntraPredMode::LeftDc
        | IntraPredMode::TopDc
        | IntraPredMode::Dc128 => None,
    }
}

/// `pal_pred` 16-bpc AVX-512ICL yuva kurucusu.
#[must_use]
pub const fn pal_pred_fn(_token: Avx512IclToken) -> PalPredFn {
    pal_pred_16bpc_avx512
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
#[inline]
fn load_u8x8(src: &[u8; 8]) -> __m128i {
    _mm_cvtsi64_si128(i64::from_le_bytes(*src))
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
#[inline]
fn splat_dc_avx512(dst: &mut [u8], dst_stride: usize, width: usize, height: usize, dc: i16) {
    if width == 4 {
        let v = _mm_set1_epi16(dc);
        for y in 0..height {
            mem::store_u8x8(mem::chunk_mut(dst, y * dst_stride), v);
        }
    } else if width == 8 {
        let v = _mm_set1_epi16(dc);
        for y in 0..height {
            mem::store_u8x16(mem::chunk_mut(dst, y * dst_stride), v);
        }
    } else if width == 16 {
        let v = _mm256_set1_epi16(dc);
        for y in 0..height {
            mem::store_u8x32(mem::chunk_mut(dst, y * dst_stride), v);
        }
    } else {
        let v = _mm512_set1_epi16(dc);
        let row_bytes = width * 2;
        for y in 0..height {
            let row = &mut dst[y * dst_stride..y * dst_stride + row_bytes];
            for d in row.as_chunks_mut::<64>().0 {
                mem::store_u8x64(d, v);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// PAETH
// ---------------------------------------------------------------------------

fn ipred_paeth_16bpc_avx512(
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
    if width == 4
        && height == 4
        && hizli_4x4_16(
            IntraPredMode::Paeth,
            dst.len(),
            dst_stride,
            edge,
            angle,
            bit_depth,
            bitdepth_max,
        )
    {
        // SAFETY: (1) ISA: işlev yalnız `Avx512IclToken` ile kurulur. (2) sınır:
        // `hizli_4x4_16` 4x4 kenar ve hedef sınırlarını `angular_sozlesmesi` ile
        // aynı ölçüte göre doğruladı. (3) hizalama/takma ad: hizasız erişimler
        // `mem` yardımcılarıyladır.
        return unsafe { ps_4x4_avx512::<0>(dst, dst_stride, edge) };
    }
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
    // SAFETY: (1) ISA: işlev yalnız `Avx512IclToken` ile kurulur. (2) sınır:
    // `angular_kontrol_16` tüm kenar ve hedef sınırlarını O(1) doğruladı.
    // (3) hizalama/takma ad: hizasız erişimler `mem` yardımcılarıyladır.
    unsafe { ipred_paeth_16bpc_avx512_giris(dst, dst_stride, edge, width, height) }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
#[inline]
fn paeth_vec_128_avx512(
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
    let t_or_tl = _mm_blendv_epi8(tl, top, mask_t);
    let mask_not_l = _mm_cmpgt_epi16(ldiff, min_t_tl);
    _mm_blendv_epi8(left, t_or_tl, mask_not_l)
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
#[inline]
fn paeth_vec_256_avx512(
    top: __m256i,
    left: __m256i,
    tl: __m256i,
    signed_ldiff: __m256i,
    ldiff: __m256i,
) -> __m256i {
    let base = _mm256_add_epi16(signed_ldiff, left);
    let tldiff = _mm256_abs_epi16(_mm256_sub_epi16(tl, base));
    let tdiff = _mm256_abs_epi16(_mm256_sub_epi16(base, top));
    let min_t_tl = _mm256_min_epi16(tldiff, tdiff);
    let mask_t = _mm256_cmpeq_epi16(tdiff, min_t_tl);
    let t_or_tl = _mm256_blendv_epi8(tl, top, mask_t);
    let mask_not_l = _mm256_cmpgt_epi16(ldiff, min_t_tl);
    _mm256_blendv_epi8(left, t_or_tl, mask_not_l)
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
#[inline]
fn paeth_vec_512_avx512(
    top: __m512i,
    left: __m512i,
    tl: __m512i,
    signed_ldiff: __m512i,
    ldiff: __m512i,
) -> __m512i {
    let base = _mm512_add_epi16(signed_ldiff, left);
    let tldiff = _mm512_abs_epi16(_mm512_sub_epi16(tl, base));
    let tdiff = _mm512_abs_epi16(_mm512_sub_epi16(base, top));
    let mask_tl_lt_t = _mm512_cmpgt_epi16_mask(tdiff, tldiff);
    let min_t_tl = _mm512_mask_blend_epi16(mask_tl_lt_t, tdiff, tldiff);
    let mask_t = _mm512_cmpeq_epi16_mask(tdiff, min_t_tl);
    let t_or_tl = _mm512_mask_blend_epi16(mask_t, tl, top);
    let mask_not_l = _mm512_cmpgt_epi16_mask(ldiff, min_t_tl);
    _mm512_mask_blend_epi16(mask_not_l, left, t_or_tl)
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
fn ipred_paeth_16bpc_avx512_giris(
    dst: &mut [u8],
    dst_stride: usize,
    edge: Edge<'_>,
    width: usize,
    height: usize,
) {
    let tl_idx = edge.topleft;
    let tl_px = read_px_16(edge.bytes, tl_idx);
    if width == 4 {
        let tl_v = _mm_set1_epi16(tl_px);
        let top = load_u8x8(mem::chunk::<u8, 8>(edge.bytes, tl_idx + 2));
        let signed_ldiff = _mm_sub_epi16(top, tl_v);
        let ldiff = _mm_abs_epi16(signed_ldiff);
        for y in 0..height {
            let left_v = _mm_set1_epi16(read_px_16(edge.bytes, tl_idx - (y + 1) * 2));
            let res = paeth_vec_128_avx512(top, left_v, tl_v, signed_ldiff, ldiff);
            mem::store_u8x8(mem::chunk_mut(dst, y * dst_stride), res);
        }
    } else if width == 8 {
        let tl_v = _mm_set1_epi16(tl_px);
        let top = mem::load_u8x16(mem::chunk::<u8, 16>(edge.bytes, tl_idx + 2));
        let signed_ldiff = _mm_sub_epi16(top, tl_v);
        let ldiff = _mm_abs_epi16(signed_ldiff);
        for y in 0..height {
            let left_v = _mm_set1_epi16(read_px_16(edge.bytes, tl_idx - (y + 1) * 2));
            let res = paeth_vec_128_avx512(top, left_v, tl_v, signed_ldiff, ldiff);
            mem::store_u8x16(mem::chunk_mut(dst, y * dst_stride), res);
        }
    } else if width == 16 {
        let tl_v = _mm256_set1_epi16(tl_px);
        let top = mem::load_u8x32(mem::chunk::<u8, 32>(edge.bytes, tl_idx + 2));
        let signed_ldiff = _mm256_sub_epi16(top, tl_v);
        let ldiff = _mm256_abs_epi16(signed_ldiff);
        for y in 0..height {
            let left_v = _mm256_set1_epi16(read_px_16(edge.bytes, tl_idx - (y + 1) * 2));
            let res = paeth_vec_256_avx512(top, left_v, tl_v, signed_ldiff, ldiff);
            mem::store_u8x32(mem::chunk_mut(dst, y * dst_stride), res);
        }
    } else {
        let tl_v = _mm512_set1_epi16(tl_px);
        for x in (0..width).step_by(32) {
            let top = mem::load_u8x64(mem::chunk::<u8, 64>(edge.bytes, tl_idx + 2 + x * 2));
            let signed_ldiff = _mm512_sub_epi16(top, tl_v);
            let ldiff = _mm512_abs_epi16(signed_ldiff);
            for y in 0..height {
                let left_v = _mm512_set1_epi16(read_px_16(edge.bytes, tl_idx - (y + 1) * 2));
                let res = paeth_vec_512_avx512(top, left_v, tl_v, signed_ldiff, ldiff);
                mem::store_u8x64(mem::chunk_mut(dst, y * dst_stride + x * 2), res);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// SMOOTH_V / SMOOTH_H / SMOOTH
// ---------------------------------------------------------------------------

fn ipred_smooth_v_16bpc_avx512(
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
    if width == 4
        && height == 4
        && hizli_4x4_16(
            IntraPredMode::SmoothV,
            dst.len(),
            dst_stride,
            edge,
            angle,
            bit_depth,
            bitdepth_max,
        )
    {
        // SAFETY: (1) ISA: işlev yalnız `Avx512IclToken` ile kurulur. (2) sınır:
        // `hizli_4x4_16` 4x4 kenar ve hedef sınırlarını `angular_sozlesmesi` ile
        // aynı ölçüte göre doğruladı. (3) hizalama/takma ad: hizasız erişimler
        // `mem` yardımcılarıyladır.
        return unsafe { ps_4x4_avx512::<1>(dst, dst_stride, edge) };
    }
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
    // SAFETY: (1) ISA: işlev yalnız `Avx512IclToken` ile kurulur. (2) sınır:
    // `angular_kontrol_16` tüm kenar ve hedef sınırlarını O(1) doğruladı.
    // (3) hizalama/takma ad: hizasız erişimler `mem` yardımcılarıyladır.
    unsafe { ipred_smooth_v_16bpc_avx512_giris(dst, dst_stride, edge, width, height) }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
fn ipred_smooth_v_16bpc_avx512_giris(
    dst: &mut [u8],
    dst_stride: usize,
    edge: Edge<'_>,
    width: usize,
    height: usize,
) {
    let tl_idx = edge.topleft;
    let bottom_px = read_px_16(edge.bytes, tl_idx - height * 2);
    let weights_ver = &SM_WEIGHTS[height..height + height];
    if width == 4 {
        let bottom = _mm_set1_epi16(bottom_px);
        let top = load_u8x8(mem::chunk::<u8, 8>(edge.bytes, tl_idx + 2));
        let diff = _mm_sub_epi16(top, bottom);
        for y in 0..height {
            let wv = _mm_set1_epi16(i16::from(weights_ver[y]) << 7);
            let res = _mm_add_epi16(_mm_mulhrs_epi16(diff, wv), bottom);
            mem::store_u8x8(mem::chunk_mut(dst, y * dst_stride), res);
        }
    } else if width == 8 {
        let bottom = _mm_set1_epi16(bottom_px);
        let top = mem::load_u8x16(mem::chunk::<u8, 16>(edge.bytes, tl_idx + 2));
        let diff = _mm_sub_epi16(top, bottom);
        for y in 0..height {
            let wv = _mm_set1_epi16(i16::from(weights_ver[y]) << 7);
            let res = _mm_add_epi16(_mm_mulhrs_epi16(diff, wv), bottom);
            mem::store_u8x16(mem::chunk_mut(dst, y * dst_stride), res);
        }
    } else if width == 16 {
        let bottom = _mm256_set1_epi16(bottom_px);
        let top = mem::load_u8x32(mem::chunk::<u8, 32>(edge.bytes, tl_idx + 2));
        let diff = _mm256_sub_epi16(top, bottom);
        for y in 0..height {
            let wv = _mm256_set1_epi16(i16::from(weights_ver[y]) << 7);
            let res = _mm256_add_epi16(_mm256_mulhrs_epi16(diff, wv), bottom);
            mem::store_u8x32(mem::chunk_mut(dst, y * dst_stride), res);
        }
    } else {
        let bottom = _mm512_set1_epi16(bottom_px);
        for x in (0..width).step_by(32) {
            let top = mem::load_u8x64(mem::chunk::<u8, 64>(edge.bytes, tl_idx + 2 + x * 2));
            let diff = _mm512_sub_epi16(top, bottom);
            for y in 0..height {
                let wv = _mm512_set1_epi16(i16::from(weights_ver[y]) << 7);
                let res = _mm512_add_epi16(_mm512_mulhrs_epi16(diff, wv), bottom);
                mem::store_u8x64(mem::chunk_mut(dst, y * dst_stride + x * 2), res);
            }
        }
    }
}

fn ipred_smooth_h_16bpc_avx512(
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
    if width == 4
        && height == 4
        && hizli_4x4_16(
            IntraPredMode::SmoothH,
            dst.len(),
            dst_stride,
            edge,
            angle,
            bit_depth,
            bitdepth_max,
        )
    {
        // SAFETY: (1) ISA: işlev yalnız `Avx512IclToken` ile kurulur. (2) sınır:
        // `hizli_4x4_16` 4x4 kenar ve hedef sınırlarını `angular_sozlesmesi` ile
        // aynı ölçüte göre doğruladı. (3) hizalama/takma ad: hizasız erişimler
        // `mem` yardımcılarıyladır.
        return unsafe { ps_4x4_avx512::<2>(dst, dst_stride, edge) };
    }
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
    // SAFETY: (1) ISA: işlev yalnız `Avx512IclToken` ile kurulur. (2) sınır:
    // `angular_kontrol_16` tüm kenar ve hedef sınırlarını O(1) doğruladı.
    // (3) hizalama/takma ad: hizasız erişimler `mem` yardımcılarıyladır.
    unsafe { ipred_smooth_h_16bpc_avx512_giris(dst, dst_stride, edge, width, height) }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
#[inline]
fn sm_weights_1d_8_avx512(w_slice: &[u8], offset: usize) -> __m128i {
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

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
#[inline]
fn sm_weights_1d_16_avx512(w_slice: &[u8], offset: usize) -> __m256i {
    _mm256_setr_epi16(
        i16::from(w_slice[offset]) << 7,
        i16::from(w_slice[offset + 1]) << 7,
        i16::from(w_slice[offset + 2]) << 7,
        i16::from(w_slice[offset + 3]) << 7,
        i16::from(w_slice[offset + 4]) << 7,
        i16::from(w_slice[offset + 5]) << 7,
        i16::from(w_slice[offset + 6]) << 7,
        i16::from(w_slice[offset + 7]) << 7,
        i16::from(w_slice[offset + 8]) << 7,
        i16::from(w_slice[offset + 9]) << 7,
        i16::from(w_slice[offset + 10]) << 7,
        i16::from(w_slice[offset + 11]) << 7,
        i16::from(w_slice[offset + 12]) << 7,
        i16::from(w_slice[offset + 13]) << 7,
        i16::from(w_slice[offset + 14]) << 7,
        i16::from(w_slice[offset + 15]) << 7,
    )
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
#[inline]
fn sm_weights_1d_32_avx512(w_slice: &[u8], offset: usize) -> __m512i {
    #[inline(always)]
    fn pack2(w: &[u8], i: usize) -> i32 {
        (((i32::from(w[i + 1]) << 7) & 0xFFFF) << 16) | ((i32::from(w[i]) << 7) & 0xFFFF)
    }
    _mm512_setr_epi32(
        pack2(w_slice, offset),
        pack2(w_slice, offset + 2),
        pack2(w_slice, offset + 4),
        pack2(w_slice, offset + 6),
        pack2(w_slice, offset + 8),
        pack2(w_slice, offset + 10),
        pack2(w_slice, offset + 12),
        pack2(w_slice, offset + 14),
        pack2(w_slice, offset + 16),
        pack2(w_slice, offset + 18),
        pack2(w_slice, offset + 20),
        pack2(w_slice, offset + 22),
        pack2(w_slice, offset + 24),
        pack2(w_slice, offset + 26),
        pack2(w_slice, offset + 28),
        pack2(w_slice, offset + 30),
    )
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
fn ipred_smooth_h_16bpc_avx512_giris(
    dst: &mut [u8],
    dst_stride: usize,
    edge: Edge<'_>,
    width: usize,
    height: usize,
) {
    let tl_idx = edge.topleft;
    let right_px = read_px_16(edge.bytes, tl_idx + width * 2);
    let weights_hor = &SM_WEIGHTS[width..width + width];
    if width == 4 {
        let right = _mm_set1_epi16(right_px);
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
    } else if width == 8 {
        let right = _mm_set1_epi16(right_px);
        let wh = sm_weights_1d_8_avx512(weights_hor, 0);
        for y in 0..height {
            let left = _mm_set1_epi16(read_px_16(edge.bytes, tl_idx - (y + 1) * 2));
            let diff = _mm_sub_epi16(left, right);
            let res = _mm_add_epi16(_mm_mulhrs_epi16(diff, wh), right);
            mem::store_u8x16(mem::chunk_mut(dst, y * dst_stride), res);
        }
    } else if width == 16 {
        let right = _mm256_set1_epi16(right_px);
        let wh = sm_weights_1d_16_avx512(weights_hor, 0);
        for y in 0..height {
            let left = _mm256_set1_epi16(read_px_16(edge.bytes, tl_idx - (y + 1) * 2));
            let diff = _mm256_sub_epi16(left, right);
            let res = _mm256_add_epi16(_mm256_mulhrs_epi16(diff, wh), right);
            mem::store_u8x32(mem::chunk_mut(dst, y * dst_stride), res);
        }
    } else {
        let right = _mm512_set1_epi16(right_px);
        for x in (0..width).step_by(32) {
            let wh = sm_weights_1d_32_avx512(weights_hor, x);
            for y in 0..height {
                let left = _mm512_set1_epi16(read_px_16(edge.bytes, tl_idx - (y + 1) * 2));
                let diff = _mm512_sub_epi16(left, right);
                let res = _mm512_add_epi16(_mm512_mulhrs_epi16(diff, wh), right);
                mem::store_u8x64(mem::chunk_mut(dst, y * dst_stride + x * 2), res);
            }
        }
    }
}

fn ipred_smooth_16bpc_avx512(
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
    if width == 4
        && height == 4
        && hizli_4x4_16(
            IntraPredMode::Smooth,
            dst.len(),
            dst_stride,
            edge,
            angle,
            bit_depth,
            bitdepth_max,
        )
    {
        // SAFETY: (1) ISA: işlev yalnız `Avx512IclToken` ile kurulur. (2) sınır:
        // `hizli_4x4_16` 4x4 kenar ve hedef sınırlarını `angular_sozlesmesi` ile
        // aynı ölçüte göre doğruladı. (3) hizalama/takma ad: hizasız erişimler
        // `mem` yardımcılarıyladır.
        return unsafe { ps_4x4_avx512::<3>(dst, dst_stride, edge) };
    }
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
    // SAFETY: (1) ISA: işlev yalnız `Avx512IclToken` ile kurulur. (2) sınır:
    // `angular_kontrol_16` tüm kenar ve hedef sınırlarını O(1) doğruladı.
    // (3) hizalama/takma ad: hizasız erişimler `mem` yardımcılarıyladır.
    unsafe { ipred_smooth_16bpc_avx512_giris(dst, dst_stride, edge, width, height) }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
#[inline]
fn sm_weights_2d_4_avx512(w_slice: &[u8], offset: usize) -> __m128i {
    let w0 = i16::from(w_slice[offset]);
    let w1 = i16::from(w_slice[offset + 1]);
    let w2 = i16::from(w_slice[offset + 2]);
    let w3 = i16::from(w_slice[offset + 3]);
    _mm_setr_epi16(w0, 256 - w0, w1, 256 - w1, w2, 256 - w2, w3, 256 - w3)
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
fn ipred_smooth_16bpc_avx512_giris(
    dst: &mut [u8],
    dst_stride: usize,
    edge: Edge<'_>,
    width: usize,
    height: usize,
) {
    let tl_idx = edge.topleft;
    let right_px = read_px_16(edge.bytes, tl_idx + width * 2);
    let bottom_px = read_px_16(edge.bytes, tl_idx - height * 2);
    let weights_hor = &SM_WEIGHTS[width..width + width];
    let weights_ver = &SM_WEIGHTS[height..height + height];

    if width == 4 {
        let right_v = _mm_set1_epi16(right_px);
        let bottom_v = _mm_set1_epi16(bottom_px);
        let rnd = _mm_set1_epi32(256);
        let top = load_u8x8(mem::chunk::<u8, 8>(edge.bytes, tl_idx + 2));
        let top_bottom = _mm_unpacklo_epi16(top, bottom_v);
        let wh = sm_weights_2d_4_avx512(weights_hor, 0);
        for y in 0..height {
            let wv = i16::from(weights_ver[y]);
            let wv_pair = _mm_set1_epi32((i32::from(256 - wv) << 16) | (i32::from(wv) & 0xFFFF));
            let left_v = _mm_set1_epi16(read_px_16(edge.bytes, tl_idx - (y + 1) * 2));
            let left_right = _mm_unpacklo_epi16(left_v, right_v);
            let sum = _mm_dpwssd_epi32(_mm_dpwssd_epi32(rnd, top_bottom, wv_pair), left_right, wh);
            let out32 = _mm_srai_epi32::<9>(sum);
            let out16 = _mm_packs_epi32(out32, out32);
            mem::store_u8x8(mem::chunk_mut(dst, y * dst_stride), out16);
        }
    } else if width == 8 {
        let right_v = _mm_set1_epi16(right_px);
        let bottom_v = _mm_set1_epi16(bottom_px);
        let rnd = _mm_set1_epi32(256);
        let top = mem::load_u8x16(mem::chunk::<u8, 16>(edge.bytes, tl_idx + 2));
        let tb_lo = _mm_unpacklo_epi16(top, bottom_v);
        let tb_hi = _mm_unpackhi_epi16(top, bottom_v);
        let wh_lo = sm_weights_2d_4_avx512(weights_hor, 0);
        let wh_hi = sm_weights_2d_4_avx512(weights_hor, 4);
        for y in 0..height {
            let wv = i16::from(weights_ver[y]);
            let wv_pair = _mm_set1_epi32((i32::from(256 - wv) << 16) | (i32::from(wv) & 0xFFFF));
            let left_v = _mm_set1_epi16(read_px_16(edge.bytes, tl_idx - (y + 1) * 2));
            let left_right = _mm_unpacklo_epi16(left_v, right_v);
            let sum_lo = _mm_dpwssd_epi32(_mm_dpwssd_epi32(rnd, tb_lo, wv_pair), left_right, wh_lo);
            let sum_hi = _mm_dpwssd_epi32(_mm_dpwssd_epi32(rnd, tb_hi, wv_pair), left_right, wh_hi);
            let out_lo = _mm_srai_epi32::<9>(sum_lo);
            let out_hi = _mm_srai_epi32::<9>(sum_hi);
            let out16 = _mm_packs_epi32(out_lo, out_hi);
            mem::store_u8x16(mem::chunk_mut(dst, y * dst_stride), out16);
        }
    } else if width == 16 {
        let right_v = _mm256_set1_epi16(right_px);
        let bottom_v = _mm256_set1_epi16(bottom_px);
        let rnd = _mm256_set1_epi32(256);
        let c256 = _mm256_set1_epi16(256);
        let top = mem::load_u8x32(mem::chunk::<u8, 32>(edge.bytes, tl_idx + 2));
        let tb_lo = _mm256_unpacklo_epi16(top, bottom_v);
        let tb_hi = _mm256_unpackhi_epi16(top, bottom_v);
        let wh_raw = _mm256_srli_epi16::<7>(sm_weights_1d_16_avx512(weights_hor, 0));
        let inv_wh = _mm256_sub_epi16(c256, wh_raw);
        let wh_lo = _mm256_unpacklo_epi16(wh_raw, inv_wh);
        let wh_hi = _mm256_unpackhi_epi16(wh_raw, inv_wh);
        for y in 0..height {
            let wv = i16::from(weights_ver[y]);
            let wv_pair = _mm256_set1_epi32((i32::from(256 - wv) << 16) | (i32::from(wv) & 0xFFFF));
            let left_v = _mm256_set1_epi16(read_px_16(edge.bytes, tl_idx - (y + 1) * 2));
            let left_right = _mm256_unpacklo_epi16(left_v, right_v);
            let sum_lo =
                _mm256_dpwssd_epi32(_mm256_dpwssd_epi32(rnd, tb_lo, wv_pair), left_right, wh_lo);
            let sum_hi =
                _mm256_dpwssd_epi32(_mm256_dpwssd_epi32(rnd, tb_hi, wv_pair), left_right, wh_hi);
            let out_lo = _mm256_srai_epi32::<9>(sum_lo);
            let out_hi = _mm256_srai_epi32::<9>(sum_hi);
            let out16 = _mm256_packs_epi32(out_lo, out_hi);
            mem::store_u8x32(mem::chunk_mut(dst, y * dst_stride), out16);
        }
    } else {
        let right_v = _mm512_set1_epi16(right_px);
        let bottom_v = _mm512_set1_epi16(bottom_px);
        let rnd = _mm512_set1_epi32(256);
        let c256 = _mm512_set1_epi16(256);
        for x in (0..width).step_by(32) {
            let top = mem::load_u8x64(mem::chunk::<u8, 64>(edge.bytes, tl_idx + 2 + x * 2));
            let tb_lo = _mm512_unpacklo_epi16(top, bottom_v);
            let tb_hi = _mm512_unpackhi_epi16(top, bottom_v);
            let wh_raw = _mm512_srli_epi16::<7>(sm_weights_1d_32_avx512(weights_hor, x));
            let inv_wh = _mm512_sub_epi16(c256, wh_raw);
            let wh_lo = _mm512_unpacklo_epi16(wh_raw, inv_wh);
            let wh_hi = _mm512_unpackhi_epi16(wh_raw, inv_wh);
            for y in 0..height {
                let wv = i16::from(weights_ver[y]);
                let wv_pair =
                    _mm512_set1_epi32((i32::from(256 - wv) << 16) | (i32::from(wv) & 0xFFFF));
                let left_v = _mm512_set1_epi16(read_px_16(edge.bytes, tl_idx - (y + 1) * 2));
                let left_right = _mm512_unpacklo_epi16(left_v, right_v);
                let sum_lo = _mm512_dpwssd_epi32(
                    _mm512_dpwssd_epi32(rnd, tb_lo, wv_pair),
                    left_right,
                    wh_lo,
                );
                let sum_hi = _mm512_dpwssd_epi32(
                    _mm512_dpwssd_epi32(rnd, tb_hi, wv_pair),
                    left_right,
                    wh_hi,
                );
                let out_lo = _mm512_srai_epi32::<9>(sum_lo);
                let out_hi = _mm512_srai_epi32::<9>(sum_hi);
                let out16 = _mm512_packs_epi32(out_lo, out_hi);
                mem::store_u8x64(mem::chunk_mut(dst, y * dst_stride + x * 2), out16);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 4x4 PAETH / SMOOTH / SMOOTH_V / SMOOTH_H: hafif sözleşme + dört satır tek vektörde
// ---------------------------------------------------------------------------

/// 4x4 ağırlık tabloları (`SM_WEIGHTS[4..8]`), bayt görünümü; `tur`:
/// 0 = `w_y << 7` (satır başına 4 sözcük, 16 sözcük), 1 = `w_x << 7` (sütun),
/// 2 = dword çifti `(w_y, 256 - w_y)` (16 dword), 3 = dword çifti `(w_x, 256 - w_x)`.
const fn sm4_tablo(tur: usize) -> [u8; 64] {
    let mut o = [0u8; 64];
    if tur < 2 {
        let mut k = 0;
        while k < 16 {
            let w = SM_WEIGHTS[4 + if tur == 0 { k / 4 } else { k % 4 }] as u16;
            let v = (w << 7).to_le_bytes();
            o[2 * k] = v[0];
            o[2 * k + 1] = v[1];
            k += 1;
        }
    } else {
        let mut k = 0;
        while k < 16 {
            let w = SM_WEIGHTS[4 + if tur == 2 { k / 4 } else { k % 4 }] as u16;
            let a = w.to_le_bytes();
            let b = (256 - w).to_le_bytes();
            o[4 * k] = a[0];
            o[4 * k + 1] = a[1];
            o[4 * k + 2] = b[0];
            o[4 * k + 3] = b[1];
            k += 1;
        }
    }
    o
}
static SM4_WV7: [u8; 64] = sm4_tablo(0);
static SM4_WH7: [u8; 64] = sm4_tablo(1);
static SM4_WVP: [u8; 64] = sm4_tablo(2);
static SM4_WHP: [u8; 64] = sm4_tablo(3);

/// 16 sözcük = 4 satır x 4 piksel sonucunu `dst`'e dört 8 baytlık saklamayla yazar.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
#[inline]
fn sakla_4x4_16(dst: &mut [u8], dst_stride: usize, out: __m256i) {
    let Some(mut r) = mem::SatirlarMut::<4, 8>::yeni(dst, 0, dst_stride) else {
        panic!("sakla_4x4_16: hedef pencere dışı");
    };
    let lo = _mm256_castsi256_si128(out);
    let hi = _mm256_extracti128_si256::<1>(out);
    mem::store_u8x8(r.satir_mut::<8>(0), lo);
    mem::store_u8x8(r.satir_mut::<8>(1), _mm_bsrli_si128::<8>(lo));
    mem::store_u8x8(r.satir_mut::<8>(2), hi);
    mem::store_u8x8(r.satir_mut::<8>(3), _mm_bsrli_si128::<8>(hi));
}

/// 4x4 PAETH / SMOOTH_V / SMOOTH_H / SMOOTH (`M`: 0, 1, 2, 3). Kenar, `hizli_4x4_16`
/// sözleşmesiyle (üst 5 + sol 4 sözcük) doğrulanmıştır.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
fn ps_4x4_avx512<const M: u8>(dst: &mut [u8], dst_stride: usize, edge: Edge<'_>) {
    use core::arch::x86_64::{
        _mm256_broadcastq_epi64, _mm256_set_epi16, _mm512_broadcast_i32x4, _mm512_permutexvar_epi32,
    };
    let tl = edge.topleft;
    // top = [t0..t3, 0...]; left = [L3, L2, L1, L0, ...] (E(-4) .. E(-1)); L_y = E(-1 - y).
    let top = load_u8x8(mem::chunk::<u8, 8>(edge.bytes, tl + 2));
    let left = load_u8x8(mem::chunk::<u8, 8>(edge.bytes, tl - 8));
    let satir_idx = _mm256_set_epi16(0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3);
    let left_p = _mm256_permutexvar_epi16(satir_idx, _mm256_castsi128_si256(left));
    let top_p = _mm256_broadcastq_epi64(top);
    let out = if M == 0 {
        let tl_v = _mm256_set1_epi16(read_px_16(edge.bytes, tl));
        let signed_ldiff = _mm256_sub_epi16(top_p, tl_v);
        let ldiff = _mm256_abs_epi16(signed_ldiff);
        paeth_vec_256_avx512(top_p, left_p, tl_v, signed_ldiff, ldiff)
    } else if M == 1 {
        let bottom = _mm256_set1_epi16(_mm_extract_epi16::<0>(left) as i16);
        let wv = mem::load_u8x32(mem::chunk::<u8, 32>(&SM4_WV7, 0));
        _mm256_add_epi16(
            _mm256_mulhrs_epi16(_mm256_sub_epi16(top_p, bottom), wv),
            bottom,
        )
    } else if M == 2 {
        let right = _mm256_set1_epi16(_mm_extract_epi16::<3>(top) as i16);
        let wh = mem::load_u8x32(mem::chunk::<u8, 32>(&SM4_WH7, 0));
        _mm256_add_epi16(
            _mm256_mulhrs_epi16(_mm256_sub_epi16(left_p, right), wh),
            right,
        )
    } else {
        let right = _mm_set1_epi16(_mm_extract_epi16::<3>(top) as i16);
        let bottom = _mm_set1_epi16(_mm_extract_epi16::<0>(left) as i16);
        let tb = _mm512_broadcast_i32x4(_mm_unpacklo_epi16(top, bottom));
        let lr = _mm_unpacklo_epi16(left, right);
        let lr_idx = _mm512_setr_epi32(3, 3, 3, 3, 2, 2, 2, 2, 1, 1, 1, 1, 0, 0, 0, 0);
        let lr_p =
            _mm512_permutexvar_epi32(lr_idx, _mm512_castsi256_si512(_mm256_castsi128_si256(lr)));
        let wvp = mem::load_u8x64(&SM4_WVP);
        let whp = mem::load_u8x64(&SM4_WHP);
        let sum = _mm512_dpwssd_epi32(
            _mm512_dpwssd_epi32(_mm512_set1_epi32(256), tb, wvp),
            lr_p,
            whp,
        );
        _mm512_cvtepi32_epi16(_mm512_srai_epi32::<9>(sum))
    };
    sakla_4x4_16(dst, dst_stride, out);
}

// ---------------------------------------------------------------------------
// Z1 / Z2 / Z3
// ---------------------------------------------------------------------------

fn ipred_z1_16bpc_avx512(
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
    if width == 4
        && height == 4
        && hizli_4x4_16(
            IntraPredMode::Z1,
            dst.len(),
            dst_stride,
            edge,
            angle,
            bit_depth,
            bitdepth_max,
        )
    {
        // SAFETY: (1) ISA: işlev yalnız `Avx512IclToken` ile kurulur. (2) sınır:
        // `hizli_4x4_16` 4x4 kenar ve hedef sınırlarını `angular_sozlesmesi` ile
        // aynı ölçüte göre doğruladı. (3) hizalama/takma ad: hizasız erişimler
        // `mem` yardımcılarıyladır.
        return unsafe { z1_4x4_avx512(dst, dst_stride, edge, angle, bitdepth_max) };
    }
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
    // SAFETY: (1) ISA: işlev yalnız `Avx512IclToken` ile kurulur. (2) sınır:
    // `angular_kontrol_16` tüm kenar ve hedef sınırlarını O(1) doğruladı.
    // (3) hizalama/takma ad: hizasız erişimler `mem` yardımcılarıyladır.
    unsafe {
        if width == 4 && height == 4 {
            return z1_4x4_avx512(dst, dst_stride, edge, angle, bitdepth_max);
        }
        ipred_z1_16bpc_avx512_giris(dst, dst_stride, edge, width, height, angle, bitdepth_max)
    }
}

/// 16 bpc `z1`, `w + h ≤ 32`, `w + min(w, h) ≤ 32` (16×16 süzgeçte iki kaynaklı `vpermi2w`), `w ≤ 16`, `w * h ≥ 32`: üst kenar dizisi (süzgeç /
/// yukarı örnekleme dahil) tek zmm yazmaçta kurulur; 32 pikselin dizin ve
/// ağırlıkları vektörde, değerler tek `vpermw` ile alınır (`max_base_x`
/// kıstırması dolgu değerini verir; dav1d `ipred_z1_c` ile aynı sonuç).
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
fn z1_yazmac_avx512(
    dst: &mut [u8],
    dst_stride: usize,
    edge: Edge<'_>,
    width: usize,
    height: usize,
    angle: usize,
    bitdepth_max: u16,
) {
    use core::arch::x86_64::{
        _mm512_and_si512, _mm512_min_epi16, _mm512_slli_epi16, _mm512_srai_epi16,
    };
    let base_angle = angle & 511;
    let is_sm = ((angle >> 9) & 1) != 0;
    let enable = (angle >> 10) != 0;
    let wh = width + height;
    let mn = width.min(height);
    let mut dx = DR_INTRA_DERIVATIVE[base_angle >> 1] as i16;
    let ua = enable && get_upsample(wh, 90 - base_angle, is_sm);
    let ramp = mem::load_i16x32(&RAMPA16);
    let sifir = _mm512_setzero_si512();
    let bmax = i32::from(bitdepth_max);
    let (t, inc, mbx) = if ua {
        dx <<= 1;
        let ham = mem::load_u16x32_fill(edge.bytes, edge.topleft, sifir);
        (
            z2r_ust(ham, ramp, 1, (width + mn) as i16, bmax),
            2i16,
            (2 * wh - 2) as i16,
        )
    } else {
        let sg = if enable {
            get_filter_strength(wh, 90 - base_angle, is_sm)
        } else {
            0
        };
        if sg > 0 {
            let ham = mem::load_u16x32_fill(edge.bytes, edge.topleft, sifir);
            let maske = (((1u64 << wh) - 1) & 0xffff_ffff) as u32;
            (
                if width + mn > 31 {
                    let hi = mem::load_u16x32_fill(edge.bytes, edge.topleft + 64, sifir);
                    z2r_suz::<true>(ham, hi, ramp, 1, (width + mn) as i16, maske, sg)
                } else {
                    z2r_suz::<false>(ham, sifir, ramp, 1, (width + mn) as i16, maske, sg)
                },
                1i16,
                (wh - 1) as i16,
            )
        } else {
            (
                mem::load_u16x32_fill(edge.bytes, edge.topleft + 2, sifir),
                1i16,
                (width + mn - 1) as i16,
            )
        }
    };
    let lw = width.trailing_zeros() as usize - 2;
    let r = 8usize >> lw;
    let xs = mem::load_i16x32(&Z2P_X[lw]);
    let ysb = mem::load_i16x32(&Z2P_Y[lw]);
    let one = _mm512_set1_epi16(1);
    let dxv = _mm512_set1_epi16(dx);
    let xsb = _mm512_mullo_epi16(xs, _mm512_set1_epi16(inc));
    let m3e = _mm512_set1_epi16(0x3e);
    let mbxv = _mm512_set1_epi16(mbx);
    let mut xpos = _mm512_mullo_epi16(dxv, _mm512_add_epi16(ysb, one));
    let xstep = _mm512_set1_epi16(dx * r as i16);
    let mut y0 = 0;
    while y0 < height {
        let base = _mm512_add_epi16(_mm512_srai_epi16::<6>(xpos), xsb);
        let i0 = _mm512_min_epi16(base, mbxv);
        let i1 = _mm512_min_epi16(_mm512_add_epi16(base, one), mbxv);
        let f = _mm512_slli_epi16::<9>(_mm512_and_si512(xpos, m3e));
        let v0 = _mm512_permutexvar_epi16(i0, t);
        let v1 = _mm512_permutexvar_epi16(i1, t);
        let out = _mm512_add_epi16(v0, _mm512_mulhrs_epi16(_mm512_sub_epi16(v1, v0), f));
        z13_sakla(dst, dst_stride, out, lw, y0);
        xpos = _mm512_add_epi16(xpos, xstep);
        y0 += r;
    }
}

/// 16 bpc `z3`, `w + h ≤ 32`, `h + min(w, h) ≤ 32`, `w ≤ 16`, `w * h ≥ 32`: sol kenar dizisi
/// ters çevrilmiş sütun tamponu olarak tek zmm yazmaçta kurulur; konum
/// `((x + 1) * dy >> 6) + y * inc` (dav1d `ipred_z3_c`), ağırlık parçalar
/// arasında sabittir.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
fn z3_yazmac_avx512(
    dst: &mut [u8],
    dst_stride: usize,
    edge: Edge<'_>,
    width: usize,
    height: usize,
    angle: usize,
    bitdepth_max: u16,
) -> bool {
    use core::arch::x86_64::{
        _mm512_and_si512, _mm512_max_epi16, _mm512_min_epi16, _mm512_slli_epi16, _mm512_srai_epi16,
    };
    let wh = width + height;
    if edge.topleft < 2 * wh.max(32) {
        return false;
    }
    let base_angle = angle & 511;
    let is_sm = ((angle >> 9) & 1) != 0;
    let enable = (angle >> 10) != 0;
    let a = base_angle - 180;
    let mut dy = DR_INTRA_DERIVATIVE[(270 - base_angle) >> 1] as i16;
    let ua = enable && get_upsample(wh, a, is_sm);
    let sg = if enable && !ua {
        get_filter_strength(wh, a, is_sm)
    } else {
        0
    };
    let ramp = mem::load_i16x32(&RAMPA16);
    let sifir = _mm512_setzero_si512();
    let bmax = i32::from(bitdepth_max);
    let from = width.saturating_sub(height);
    let (t, inc, mbx) = if ua || sg > 0 {
        // in[j] = E(-wh + from + j)
        let ham = mem::load_u16x32_fill(edge.bytes, edge.topleft - 2 * wh + 2 * from, sifir);
        let ofs = -(from as i16);
        let son = (wh - from) as i16;
        let (ileri, max_by) = if ua {
            dy <<= 1;
            (z2r_ust(ham, ramp, ofs, son, bmax), 2 * wh - 2)
        } else {
            let maske = (((1u64 << wh) - 1) & 0xffff_ffff) as u32;
            let y = if wh > 31 {
                let hi =
                    mem::load_u16x32_fill(edge.bytes, edge.topleft - 2 * wh + 2 * from + 64, sifir);
                z2r_suz::<true>(ham, hi, ramp, ofs, son, maske, sg)
            } else {
                z2r_suz::<false>(ham, sifir, ramp, ofs, son, maske, sg)
            };
            (y, wh - 1)
        };
        let ters = _mm512_max_epi16(
            _mm512_sub_epi16(_mm512_set1_epi16(max_by as i16), ramp),
            sifir,
        );
        (
            _mm512_permutexvar_epi16(ters, ileri),
            if ua { 2i16 } else { 1 },
            max_by as i16,
        )
    } else {
        // T[b] = E(-(1 + b)): E(-32 ..= -1) yüklenir, ters çevrilir.
        let ham = mem::load_u16x32_fill(edge.bytes, edge.topleft - 64, sifir);
        let ters = _mm512_sub_epi16(_mm512_set1_epi16(31), ramp);
        (
            _mm512_permutexvar_epi16(ters, ham),
            1i16,
            (height + width.min(height) - 1) as i16,
        )
    };
    let lw = width.trailing_zeros() as usize - 2;
    let r = 8usize >> lw;
    let xs = mem::load_i16x32(&Z2P_X[lw]);
    let ysb = mem::load_i16x32(&Z2P_Y[lw]);
    let one = _mm512_set1_epi16(1);
    let ypos = _mm512_mullo_epi16(_mm512_set1_epi16(dy), _mm512_add_epi16(xs, one));
    let f = _mm512_slli_epi16::<9>(_mm512_and_si512(ypos, _mm512_set1_epi16(0x3e)));
    let mut base = _mm512_add_epi16(
        _mm512_srai_epi16::<6>(ypos),
        _mm512_mullo_epi16(ysb, _mm512_set1_epi16(inc)),
    );
    let bstep = _mm512_set1_epi16(r as i16 * inc);
    let mbxv = _mm512_set1_epi16(mbx);
    let mut y0 = 0;
    while y0 < height {
        let i0 = _mm512_min_epi16(base, mbxv);
        let i1 = _mm512_min_epi16(_mm512_add_epi16(base, one), mbxv);
        let v0 = _mm512_permutexvar_epi16(i0, t);
        let v1 = _mm512_permutexvar_epi16(i1, t);
        let out = _mm512_add_epi16(v0, _mm512_mulhrs_epi16(_mm512_sub_epi16(v1, v0), f));
        z13_sakla(dst, dst_stride, out, lw, y0);
        base = _mm512_add_epi16(base, bstep);
        y0 += r;
    }
    true
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
fn ipred_z1_16bpc_avx512_giris(
    dst: &mut [u8],
    dst_stride: usize,
    edge: Edge<'_>,
    width: usize,
    height: usize,
    angle: usize,
    bitdepth_max: u16,
) {
    if width + height <= 32
        && width + height.min(width) <= 32
        && width <= 16
        && width * height >= 32
    {
        return z1_yazmac_avx512(dst, dst_stride, edge, width, height, angle, bitdepth_max);
    }
    // `w + h <= 16` (4x4, 4x8, 8x4, ...): en çok `max_base_x = 2(w+h) - 2 = 30`
    // ve `2w + 16 <= 32` dolgu; 64 öğe yeter. 640 baytlık tamponu sıfırlamak
    // küçük bloklarda çağrının büyük kısmıydı.
    if width + height <= 16 {
        z1_govde::<64>(dst, dst_stride, edge, width, height, angle, bitdepth_max)
    } else {
        z1_govde::<320>(dst, dst_stride, edge, width, height, angle, bitdepth_max)
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
fn z1_govde<const N: usize>(
    dst: &mut [u8],
    dst_stride: usize,
    edge: Edge<'_>,
    width: usize,
    height: usize,
    angle: usize,
    bitdepth_max: u16,
) {
    let mut top_buf = [0i16; N];
    let (dx, base_inc, max_base_x) =
        z1_hazirla_16::<Avx512Kenar16, N>(&mut top_buf, edge, width, height, angle, bitdepth_max);
    let fill = top_buf[max_base_x];
    let mut xpos = dx;

    if base_inc == 1 {
        for y in 0..height {
            let base = (xpos >> 6) as usize;
            if base >= max_base_x {
                splat_dc_avx512(
                    &mut dst[y * dst_stride..],
                    dst_stride,
                    width,
                    height - y,
                    fill,
                );
                break;
            }
            if width == 4 {
                let vf = _mm_set1_epi16(((xpos & 0x3E) as i16) << 9);
                let v0 = mem::load_i16x8(mem::chunk(&top_buf, base));
                let v1 = mem::load_i16x8(mem::chunk(&top_buf, base + 1));
                let out = _mm_add_epi16(v0, _mm_mulhrs_epi16(_mm_sub_epi16(v1, v0), vf));
                mem::store_u8x8(mem::chunk_mut(dst, y * dst_stride), out);
            } else if width == 8 {
                let vf = _mm_set1_epi16(((xpos & 0x3E) as i16) << 9);
                let v0 = mem::load_i16x8(mem::chunk(&top_buf, base));
                let v1 = mem::load_i16x8(mem::chunk(&top_buf, base + 1));
                let out = _mm_add_epi16(v0, _mm_mulhrs_epi16(_mm_sub_epi16(v1, v0), vf));
                mem::store_u8x16(mem::chunk_mut(dst, y * dst_stride), out);
            } else if width == 16 {
                let vf = _mm256_set1_epi16(((xpos & 0x3E) as i16) << 9);
                let v0 = mem::load_i16x16(mem::chunk(&top_buf, base));
                let v1 = mem::load_i16x16(mem::chunk(&top_buf, base + 1));
                let out = _mm256_add_epi16(v0, _mm256_mulhrs_epi16(_mm256_sub_epi16(v1, v0), vf));
                mem::store_u8x32(mem::chunk_mut(dst, y * dst_stride), out);
            } else {
                let vf = _mm512_set1_epi16(((xpos & 0x3E) as i16) << 9);
                for x in (0..width).step_by(32) {
                    let v0 = mem::load_i16x32(mem::chunk(&top_buf, base + x));
                    let v1 = mem::load_i16x32(mem::chunk(&top_buf, base + x + 1));
                    let out =
                        _mm512_add_epi16(v0, _mm512_mulhrs_epi16(_mm512_sub_epi16(v1, v0), vf));
                    mem::store_u8x64(mem::chunk_mut(dst, y * dst_stride + x * 2), out);
                }
            }
            xpos += dx;
        }
    } else {
        let shuf = _mm_setr_epi8(0, 1, 4, 5, 8, 9, 12, 13, 2, 3, 6, 7, 10, 11, 14, 15);
        for y in 0..height {
            let base = (xpos >> 6) as usize;
            if base >= max_base_x {
                splat_dc_avx512(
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
                let raw = _mm_shuffle_epi8(mem::load_i16x8(mem::chunk(&top_buf, base)), shuf);
                let v0 = raw;
                let v1 = _mm_bsrli_si128::<8>(raw);
                let out = _mm_add_epi16(v0, _mm_mulhrs_epi16(_mm_sub_epi16(v1, v0), vf));
                mem::store_u8x8(mem::chunk_mut(dst, y * dst_stride), out);
            } else {
                for x in (0..width).step_by(8) {
                    let raw0 =
                        _mm_shuffle_epi8(mem::load_i16x8(mem::chunk(&top_buf, base + x * 2)), shuf);
                    let raw1 = _mm_shuffle_epi8(
                        mem::load_i16x8(mem::chunk(&top_buf, base + x * 2 + 8)),
                        shuf,
                    );
                    let v0 = _mm_unpacklo_epi64(raw0, raw1);
                    let v1 = _mm_unpackhi_epi64(raw0, raw1);
                    let out = _mm_add_epi16(v0, _mm_mulhrs_epi16(_mm_sub_epi16(v1, v0), vf));
                    mem::store_u8x16(mem::chunk_mut(dst, y * dst_stride + x * 2), out);
                }
            }
            xpos += dx;
        }
    }
}

fn ipred_z2_16bpc_avx512(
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
    if width == 4
        && height == 4
        && hizli_4x4_16(
            IntraPredMode::Z2,
            dst.len(),
            dst_stride,
            edge,
            angle,
            bit_depth,
            bitdepth_max,
        )
    {
        // SAFETY: (1) ISA: işlev yalnız `Avx512IclToken` ile kurulur. (2) sınır:
        // `hizli_4x4_16` 4x4 kenar ve hedef sınırlarını `angular_sozlesmesi` ile
        // aynı ölçüte göre doğruladı. (3) hizalama/takma ad: hizasız erişimler
        // `mem` yardımcılarıyladır.
        return unsafe {
            z2_4x4_avx512(
                dst,
                dst_stride,
                edge,
                angle,
                max_width,
                max_height,
                bitdepth_max,
            )
        };
    }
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
    // SAFETY: (1) ISA: işlev yalnız `Avx512IclToken` ile kurulur. (2) sınır:
    // `angular_kontrol_16` tüm kenar ve hedef sınırlarını O(1) doğruladı.
    // (3) hizalama/takma ad: hizasız erişimler `mem` yardımcılarıyladır.
    unsafe {
        if width == 4 && height == 4 {
            return z2_4x4_avx512(
                dst,
                dst_stride,
                edge,
                angle,
                max_width,
                max_height,
                bitdepth_max,
            );
        }
        ipred_z2_16bpc_avx512_giris(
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

/// `z2` 4×4 için kenar penceresi dizinleri: `e[k] = E(k - 4)` (kelime `k`),
/// `E(r)` sol-üstten `r` kelime ötedeki kenar örneğidir.
pub(super) static Z2S_IDX: [[i16; 32]; 9] = {
    const fn d(v: [i16; 8]) -> [i16; 32] {
        let mut o = [0i16; 32];
        let mut i = 0;
        while i < 8 {
            o[i] = v[i];
            i += 1;
        }
        o
    }
    [
        d([0, 0, 1, 2, 0, 0, 0, 0]), // sol a / süzgeç sol
        d([0, 1, 2, 3, 0, 0, 0, 0]), // sol b / orta
        d([1, 2, 3, 4, 0, 0, 0, 0]), // sol c / sağ
        d([2, 3, 4, 4, 0, 0, 0, 0]), // sol d
        d([4, 4, 5, 6, 0, 0, 0, 0]), // üst a
        d([4, 5, 6, 7, 0, 0, 0, 0]), // üst b
        d([5, 6, 7, 8, 0, 0, 0, 0]), // üst c
        d([6, 7, 8, 8, 0, 0, 0, 0]), // üst d
        d([4, 4, 5, 6, 7, 0, 0, 0]), // üst süzgeç sol (5 kayma: sol-üst + 4)
    ]
};
/// Üst süzgeç orta / sağ (lane 0 = sol-üst kopyası).
pub(super) static Z2S_UST: [[i16; 32]; 2] = {
    const fn d(v: [i16; 8]) -> [i16; 32] {
        let mut o = [0i16; 32];
        let mut i = 0;
        while i < 8 {
            o[i] = v[i];
            i += 1;
        }
        o
    }
    [d([4, 5, 6, 7, 8, 0, 0, 0]), d([5, 6, 7, 8, 8, 0, 0, 0])]
};
/// 4×4'ün 16 lane'i: `lane = 4y + x`.
pub(super) static Z2S_X: [i16; 16] = [0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3];
pub(super) static Z2S_Y: [i16; 16] = [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3];

/// Kenar dizisi `i16x8`'in ilk `n` kelimesi (üst yarı sıfır).
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
#[inline]
pub(super) fn z2s_perm(e: __m512i, idx: &[i16; 32]) -> __m128i {
    _mm512_castsi512_si128(_mm512_permutexvar_epi16(mem::load_i16x32(idx), e))
}

/// dav1d `upsample_edge` (4 çıktı + son örnek): `[b0 f0 b1 f1 b2 f2 b3 f3]`.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
#[inline]
pub(super) fn z2s_yukari(
    a: __m128i,
    b: __m128i,
    c: __m128i,
    d: __m128i,
    bitdepth_max: i32,
) -> __m128i {
    let (a, b32, c, d) = (
        _mm_cvtepu16_epi32(a),
        _mm_cvtepu16_epi32(b),
        _mm_cvtepu16_epi32(c),
        _mm_cvtepu16_epi32(d),
    );
    let f = _mm_sub_epi32(
        _mm_mullo_epi32(_mm_add_epi32(b32, c), _mm_set1_epi32(9)),
        _mm_add_epi32(a, d),
    );
    let f = _mm_srai_epi32::<4>(_mm_add_epi32(f, _mm_set1_epi32(8)));
    let f = _mm_min_epi32(
        _mm_max_epi32(f, _mm_setzero_si128()),
        _mm_set1_epi32(bitdepth_max),
    );
    _mm_unpacklo_epi16(_mm_packus_epi32(b32, b32), _mm_packus_epi32(f, f))
}

/// dav1d `filter_edge` çekirdeği (güç 1/2): `(k1·(l+r) + k0·c + 8) >> 4`;
/// `süz` lane'lerinde süzülür, diğerlerinde `c` kalır.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
#[inline]
pub(super) fn z2s_suz(l: __m128i, c: __m128i, r: __m128i, guc: usize, suz: u8) -> __m128i {
    let (k1, k0) = if guc == 2 { (5, 6) } else { (4, 8) };
    let s = _mm_add_epi16(
        _mm_mullo_epi16(_mm_add_epi16(l, r), _mm_set1_epi16(k1)),
        _mm_mullo_epi16(c, _mm_set1_epi16(k0)),
    );
    let f = _mm_srli_epi16::<4>(_mm_add_epi16(s, _mm_set1_epi16(8)));
    _mm_mask_blend_epi16(suz, c, f)
}

/// 16 bpc `z2` 4×4 (dav1d `ipred_z2_c` ile aynı sonuç): kenar hazırlığı iki
/// ayrı `[i16; 257]` tampon ve çağrı başı hazırlık nesnesi yerine yazmaçlarda
/// yapılır; 16 piksel tek vektörde, üst/sol seçimi `vpermw` + maske ile.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
fn z2_4x4_avx512(
    dst: &mut [u8],
    dst_stride: usize,
    edge: Edge<'_>,
    angle: usize,
    max_width: usize,
    max_height: usize,
    bitdepth_max: u16,
) {
    let base_angle = angle & 511;
    let is_sm = ((angle >> 9) & 1) != 0;
    let enable = (angle >> 10) != 0;
    let mut dy = i32::from(DR_INTRA_DERIVATIVE[(base_angle - 90) >> 1]);
    let mut dx = i32::from(DR_INTRA_DERIVATIVE[(180 - base_angle) >> 1]);
    let ul = enable && get_upsample(8, 180 - base_angle, is_sm);
    let ua = enable && get_upsample(8, base_angle - 90, is_sm);
    let g_ust = if enable && !ua {
        get_filter_strength(8, base_angle - 90, is_sm)
    } else {
        0
    };
    let g_sol = if enable && !ul {
        get_filter_strength(8, 180 - base_angle, is_sm)
    } else {
        0
    };
    // e[k] = E(k - 4), k = 0..8 (E(-4) .. E(4)).
    let e = mem::load_u8_kn(&edge.bytes[edge.topleft - 8..], 18);
    let bmax = i32::from(bitdepth_max);

    // --- üst kenar: sözcük 0 = E(0) ---------------------------------------
    let (ua_a, ua_b, ua_c, ua_d) = (
        z2s_perm(e, &Z2S_IDX[4]),
        z2s_perm(e, &Z2S_IDX[5]),
        z2s_perm(e, &Z2S_IDX[6]),
        z2s_perm(e, &Z2S_IDX[7]),
    );
    let ust_yukari = z2s_yukari(ua_a, ua_b, ua_c, ua_d, bmax);
    // Süzgeçsiz/süzgeçli: lane 0 = E(0), lane 1..4 = süzülmüş üst[0..4].
    let ust_l = z2s_perm(e, &Z2S_IDX[8]);
    let ust_c = z2s_perm(e, &Z2S_UST[0]);
    let ust_r = z2s_perm(e, &Z2S_UST[1]);
    let lim_w = max_width.min(4);
    let ust_mask: u8 = if g_ust > 0 {
        (((1u32 << lim_w) - 1) << 1) as u8
    } else {
        0
    };
    let ust_n = z2s_suz(ust_l, ust_c, ust_r, g_ust, ust_mask);
    let ust_v = _mm_mask_blend_epi16(if ua { 0xff } else { 0 }, ust_n, ust_yukari);
    let ust_8 = z2s_perm(e, &Z2S_IDX[7]); // lane 2 = e[8] (üst yukarı son örnek)
    let ust_son = _mm_set1_epi16(_mm_extract_epi16::<2>(ust_8) as i16);

    // --- sol kenar: sözcükler 4..8 (yukarı örneklenmişse 0..8) ----------------
    let (sa, sb, sc, sd) = (
        z2s_perm(e, &Z2S_IDX[0]),
        z2s_perm(e, &Z2S_IDX[1]),
        z2s_perm(e, &Z2S_IDX[2]),
        z2s_perm(e, &Z2S_IDX[3]),
    );
    let sol_yukari = z2s_yukari(sa, sb, sc, sd, bmax);
    let lim_from = 4usize.saturating_sub(max_height);
    let sol_mask: u8 = if g_sol > 0 {
        (0x0f_u32 & !((1u32 << lim_from) - 1)) as u8
    } else {
        0
    };
    let sol_n = z2s_suz(sa, sb, sc, g_sol, sol_mask);
    // süzülmüş sol[0..4] kelime 4..8'e yerleşir.
    let sol_n = _mm_slli_si128::<8>(sol_n);
    let sol_v = _mm_mask_blend_epi16(if ul { 0xff } else { 0 }, sol_n, sol_yukari);

    // buf: sözcük 8..16 = sol, 16..24 = üst, 24 = üst sonu (B = 16).
    let buf = _mm512_inserti32x4::<3>(
        _mm512_inserti32x4::<2>(
            _mm512_inserti32x4::<1>(_mm512_setzero_si512(), sol_v),
            ust_v,
        ),
        ust_son,
    );

    if ua {
        dx <<= 1;
    }
    if ul {
        dy <<= 1;
    }
    let binc = 1 + i16::from(ua);
    let xs = mem::load_i16x16(&Z2S_X);
    let ys = mem::load_i16x16(&Z2S_Y);
    let xpos = _mm256_sub_epi16(
        _mm256_set1_epi16(binc << 6),
        _mm256_mullo_epi16(
            _mm256_set1_epi16(dx as i16),
            _mm256_add_epi16(ys, _mm256_set1_epi16(1)),
        ),
    );
    let base_x = _mm256_add_epi16(
        _mm256_srai_epi16::<6>(xpos),
        _mm256_mullo_epi16(xs, _mm256_set1_epi16(binc)),
    );
    let fx = _mm256_slli_epi16::<9>(_mm256_and_si256(xpos, _mm256_set1_epi16(0x3e)));
    let ypos = _mm256_sub_epi16(
        _mm256_mullo_epi16(ys, _mm256_set1_epi16(64 << u32::from(ul))),
        _mm256_mullo_epi16(
            _mm256_set1_epi16(dy as i16),
            _mm256_add_epi16(xs, _mm256_set1_epi16(1)),
        ),
    );
    let base_y = _mm256_srai_epi16::<6>(ypos);
    let fy = _mm256_slli_epi16::<9>(_mm256_and_si256(ypos, _mm256_set1_epi16(0x3e)));
    let sol_lane = _mm256_movepi16_mask(base_x);
    let t0 = _mm256_add_epi16(base_x, _mm256_set1_epi16(16));
    let l0 = _mm256_sub_epi16(_mm256_set1_epi16(15 - i16::from(ul)), base_y);
    let i0 = _mm256_mask_blend_epi16(sol_lane, t0, l0);
    let i1 = _mm256_mask_blend_epi16(
        sol_lane,
        _mm256_add_epi16(t0, _mm256_set1_epi16(1)),
        _mm256_sub_epi16(l0, _mm256_set1_epi16(1)),
    );
    let f = _mm256_mask_blend_epi16(sol_lane, fx, fy);
    let v0 = _mm512_castsi512_si256(_mm512_permutexvar_epi16(_mm512_castsi256_si512(i0), buf));
    let v1 = _mm512_castsi512_si256(_mm512_permutexvar_epi16(_mm512_castsi256_si512(i1), buf));
    let out = _mm256_add_epi16(v0, _mm256_mulhrs_epi16(_mm256_sub_epi16(v1, v0), f));
    z4x4_sakla(dst, dst_stride, out);
}

/// `z2` pencere yolu için şerit tabloları: `L` şeridinin sütunu `L & (w - 1)`,
/// satırı `L >> log2(w)` (32 şerit = bir parça; `w = 4, 8, 16, 32`).
static Z2P_X: [[i16; 32]; 4] = {
    let mut t = [[0i16; 32]; 4];
    let mut k = 0;
    while k < 4 {
        let mut l = 0;
        while l < 32 {
            t[k][l] = (l & ((4usize << k) - 1)) as i16;
            l += 1;
        }
        k += 1;
    }
    t
};
static Z2P_Y: [[i16; 32]; 4] = {
    let mut t = [[0i16; 32]; 4];
    let mut k = 0;
    while k < 4 {
        let mut l = 0;
        while l < 32 {
            t[k][l] = (l >> (2 + k)) as i16;
            l += 1;
        }
        k += 1;
    }
    t
};

/// 16 bpc `z2` pencere yolu (`w, h ∈ {4, 8, 16, 32}`, `(h << ul) + (w << ua) + 4 ≤ 64`):
/// hazırlanan kenar tamponunun 64 kelimelik penceresi iki yazmaçta tutulur
/// ([`z2_dongu_avx512`]).
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
fn z2_pencere_avx512(
    dst: &mut [u8],
    dst_stride: usize,
    z: &crate::dsp::x86::ipred16_ssse3::Z2Hazirlik,
    width: usize,
    height: usize,
) {
    let ul = i16::from(z.upsample_left);
    let k_ust = ((height as i16) << ul) + 2;
    let o = (TMP_BASE as usize) - ((height << usize::from(z.upsample_left)) + 2);
    let lo = mem::load_i16x32(mem::chunk(&z.buffer, o));
    let hi = mem::load_i16x32(mem::chunk(&z.buffer, o + 32));
    z2_dongu_avx512(
        dst,
        dst_stride,
        lo,
        hi,
        k_ust,
        k_ust - 1 - ul,
        z.dx as i16,
        z.dy as i16,
        z.upsample_above,
        z.upsample_left,
        width,
        height,
    );
}

/// 32 şeritlik parçayı (`lane = x + w * satır`) `y0`'dan başlayan satırlara yazar
/// (`w = 4 << lw`).
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
#[inline]
fn z13_sakla(dst: &mut [u8], dst_stride: usize, out: __m512i, lw: usize, y0: usize) {
    use core::arch::x86_64::_mm512_extracti64x4_epi64;
    let row = y0 * dst_stride;
    match lw {
        0 => {
            for q in 0..4 {
                let x = match q {
                    0 => _mm512_castsi512_si128(out),
                    1 => _mm512_extracti32x4_epi32::<1>(out),
                    2 => _mm512_extracti32x4_epi32::<2>(out),
                    _ => _mm512_extracti32x4_epi32::<3>(out),
                };
                mem::store_u8x8(mem::chunk_mut(dst, row + (2 * q) * dst_stride), x);
                mem::store_u8x8(
                    mem::chunk_mut(dst, row + (2 * q + 1) * dst_stride),
                    _mm_srli_si128::<8>(x),
                );
            }
        }
        1 => {
            mem::store_u8x16(mem::chunk_mut(dst, row), _mm512_castsi512_si128(out));
            mem::store_u8x16(
                mem::chunk_mut(dst, row + dst_stride),
                _mm512_extracti32x4_epi32::<1>(out),
            );
            mem::store_u8x16(
                mem::chunk_mut(dst, row + 2 * dst_stride),
                _mm512_extracti32x4_epi32::<2>(out),
            );
            mem::store_u8x16(
                mem::chunk_mut(dst, row + 3 * dst_stride),
                _mm512_extracti32x4_epi32::<3>(out),
            );
        }
        2 => {
            mem::store_u8x32(mem::chunk_mut(dst, row), _mm512_castsi512_si256(out));
            mem::store_u8x32(
                mem::chunk_mut(dst, row + dst_stride),
                _mm512_extracti64x4_epi64::<1>(out),
            );
        }
        _ => mem::store_u8x64(mem::chunk_mut(dst, row), out),
    }
}

/// `z2` ortak parça döngüsü (`w ∈ {4, 8, 16, 32}`, `w * h ≥ 32`). Kenar
/// değerleri `vpermi2w` kaynakları `lo`/`hi`'de; üst piksel için dizin
/// `taban_x + k_ust`, sol piksel için `k_sol − taban_y` (dav1d
/// `ipred_z2_c` ile aynı konumlar). 32 piksellik parçanın dizinleri ve
/// ağırlıkları vektörde hesaplanır; parçadan parçaya konumlar toplamsal ilerler.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
fn z2_dongu_avx512(
    dst: &mut [u8],
    dst_stride: usize,
    lo: __m512i,
    hi: __m512i,
    k_ust: i16,
    k_sol: i16,
    dx: i16,
    dy: i16,
    ua: bool,
    ul: bool,
    width: usize,
    height: usize,
) {
    use core::arch::x86_64::{
        _mm512_and_si512, _mm512_mask_sub_epi16, _mm512_movepi16_mask, _mm512_slli_epi16,
        _mm512_srai_epi16,
    };
    let lw = width.trailing_zeros() as usize - 2;
    let ul = i16::from(ul);
    let inc = 1 + i16::from(ua);
    let xs = mem::load_i16x32(&Z2P_X[lw]);
    let ysb = mem::load_i16x32(&Z2P_Y[lw]);
    let one = _mm512_set1_epi16(1);
    let dxv = _mm512_set1_epi16(dx);
    let dyv = _mm512_set1_epi16(dy);
    let xsb = _mm512_mullo_epi16(xs, _mm512_set1_epi16(inc));
    let m3e = _mm512_set1_epi16(0x3e);
    let kv = _mm512_set1_epi16(k_ust);
    let kl = _mm512_set1_epi16(k_sol);
    let r = 8usize >> lw; // parça başına satır (w=4: 8, 8: 4, 16: 2, 32: 1)
    let mut xpos = _mm512_sub_epi16(
        _mm512_set1_epi16(inc << 6),
        _mm512_mullo_epi16(dxv, _mm512_add_epi16(ysb, one)),
    );
    let mut ypos = _mm512_sub_epi16(
        _mm512_mullo_epi16(ysb, _mm512_set1_epi16(64 << ul)),
        _mm512_mullo_epi16(dyv, _mm512_add_epi16(xs, one)),
    );
    let xstep = _mm512_mullo_epi16(dxv, _mm512_set1_epi16(r as i16));
    let ystep = _mm512_set1_epi16((r as i16) * (64 << ul));
    let mut y0 = 0;
    while y0 < height {
        let base_x = _mm512_add_epi16(_mm512_srai_epi16::<6>(xpos), xsb);
        let fx = _mm512_slli_epi16::<9>(_mm512_and_si512(xpos, m3e));
        let base_y = _mm512_srai_epi16::<6>(ypos);
        let fy = _mm512_slli_epi16::<9>(_mm512_and_si512(ypos, m3e));
        let sol = _mm512_movepi16_mask(base_x);
        let t0 = _mm512_add_epi16(base_x, kv);
        let l0 = _mm512_sub_epi16(kl, base_y);
        let i0 = harmanla16(sol, t0, l0);
        let i1 = _mm512_mask_sub_epi16(_mm512_add_epi16(i0, one), sol, i0, one);
        let f = harmanla16(sol, fx, fy);
        let v0 = _mm512_permutex2var_epi16(lo, i0, hi);
        let v1 = _mm512_permutex2var_epi16(lo, i1, hi);
        let out = _mm512_add_epi16(v0, _mm512_mulhrs_epi16(_mm512_sub_epi16(v1, v0), f));
        z13_sakla(dst, dst_stride, out, lw, y0);
        xpos = _mm512_sub_epi16(xpos, xstep);
        ypos = _mm512_add_epi16(ypos, ystep);
        y0 += r;
    }
}

/// Kenar süzgeci (`filter_edge`) yazmaçta: `ham` şerit `j`'de `in[j]` taşır; çıktı
/// şeridi `i`'nin dokunuşu `in[clip(i + t + ofs, 0, son)]`. `maske` şeritleri
/// süzülür, diğerleri `ham`dan kopyalanır. `IKI`: `son == 32` (33 şerit) için
/// `in[32]` ikinci kaynaktan (`hi` şerit 0) okunur.
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
#[inline]
fn z2r_suz<const IKI: bool>(
    ham: __m512i,
    hi: __m512i,
    ramp: __m512i,
    ofs: i16,
    son: i16,
    maske: u32,
    guc: usize,
) -> __m512i {
    let k = [[0i16, 4, 8, 4, 0], [0, 5, 6, 5, 0], [2, 4, 4, 4, 2]][guc - 1];
    let sifir = _mm512_setzero_si512();
    let ust = _mm512_set1_epi16(son);
    let dok = |t: i16| {
        let j = _mm512_min_epi16(
            _mm512_max_epi16(_mm512_add_epi16(ramp, _mm512_set1_epi16(t + ofs)), sifir),
            ust,
        );
        if IKI {
            // 33. şerit (`in[32]`) için ikinci kaynak: tek `vpermi2w`.
            _mm512_permutex2var_epi16(ham, j, hi)
        } else {
            _mm512_permutexvar_epi16(j, ham)
        }
    };
    let mut s = _mm512_add_epi16(
        _mm512_mullo_epi16(dok(0), _mm512_set1_epi16(k[2])),
        _mm512_mullo_epi16(_mm512_add_epi16(dok(-1), dok(1)), _mm512_set1_epi16(k[1])),
    );
    if k[0] != 0 {
        s = _mm512_add_epi16(
            s,
            _mm512_mullo_epi16(_mm512_add_epi16(dok(-2), dok(2)), _mm512_set1_epi16(k[0])),
        );
    }
    let f = _mm512_srli_epi16::<4>(_mm512_add_epi16(s, _mm512_set1_epi16(8)));
    harmanla16(maske, ham, f)
}

/// Kenar yukarı örneklemesi (`upsample_edge`) yazmaçta: dokunuşlar
/// `in[clip(i + t + ofs, 0, son)]`; sonuç `[b0, f0, b1, f1, …]` (`b` = `t = 0`
/// dokunuşu, `f` = 4 dokunuşlu 9/−1 süzgeci). `i < 16` şeritleri geçerlidir.
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
#[inline]
fn z2r_ust(ham: __m512i, ramp: __m512i, ofs: i16, son: i16, bitdepth_max: i32) -> __m512i {
    let sifir = _mm512_setzero_si512();
    let ust = _mm512_set1_epi16(son);
    let dok = |t: i16| {
        let j = _mm512_min_epi16(
            _mm512_max_epi16(_mm512_add_epi16(ramp, _mm512_set1_epi16(t + ofs)), sifir),
            ust,
        );
        let v = _mm512_permutexvar_epi16(j, ham);
        (v, _mm512_cvtepu16_epi32(_mm512_castsi512_si256(v)))
    };
    let (a, (b16, b), c, d) = (dok(-1).1, dok(0), dok(1).1, dok(2).1);
    let f = _mm512_sub_epi32(
        _mm512_mullo_epi32(_mm512_add_epi32(b, c), _mm512_set1_epi32(9)),
        _mm512_add_epi32(a, d),
    );
    let f = _mm512_srai_epi32::<4>(_mm512_add_epi32(f, _mm512_set1_epi32(8)));
    let f = _mm512_min_epi32(
        _mm512_max_epi32(f, _mm512_setzero_si512()),
        _mm512_set1_epi32(bitdepth_max),
    );
    let f = _mm512_castsi256_si512(_mm512_cvtepi32_epi16(f));
    _mm512_permutex2var_epi16(b16, mem::load_i16x32(&SERPISTIR16), f)
}

/// 16 bpc `z2`, `w, h ∈ {4, 8, 16}` ve `w * h ≥ 32`: kenar hazırlığı (süzgeç /
/// yukarı örnekleme) bellek tamponu olmadan iki yazmaçta yapılır; sol dizi
/// şerit `a`, üst dizi şerit `b` (dav1d `ipred16_avx512.asm` z2 yöntemi).
/// `false`: kenar tamponu pencereye uymuyor (çağıran genel yola düşer).
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
fn z2_yazmac_avx512(
    dst: &mut [u8],
    dst_stride: usize,
    edge: Edge<'_>,
    width: usize,
    height: usize,
    angle: usize,
    max_width: usize,
    max_height: usize,
    bitdepth_max: u16,
) -> bool {
    if edge.topleft < 2 * height {
        return false;
    }
    let base_angle = angle & 511;
    let is_sm = ((angle >> 9) & 1) != 0;
    let enable = (angle >> 10) != 0;
    let wh = width + height;
    let mut dy = DR_INTRA_DERIVATIVE[(base_angle - 90) >> 1] as i16;
    let mut dx = DR_INTRA_DERIVATIVE[(180 - base_angle) >> 1] as i16;
    let ul = enable && get_upsample(wh, 180 - base_angle, is_sm);
    let ua = enable && get_upsample(wh, base_angle - 90, is_sm);
    let sa = if enable && !ua {
        get_filter_strength(wh, base_angle - 90, is_sm)
    } else {
        0
    };
    let sl = if enable && !ul {
        get_filter_strength(wh, 180 - base_angle, is_sm)
    } else {
        0
    };
    let sifir = _mm512_setzero_si512();
    let a_ham = mem::load_u16x32_fill(edge.bytes, edge.topleft - 2 * height, sifir);
    let b_ham = mem::load_u16x32_fill(edge.bytes, edge.topleft, sifir);
    let ramp = mem::load_i16x32(&RAMPA16);
    let bmax = i32::from(bitdepth_max);
    let b = if ua {
        dx <<= 1;
        z2r_ust(b_ham, ramp, 0, width as i16, bmax)
    } else if sa > 0 {
        let fe = width.min(max_width);
        z2r_suz::<false>(
            b_ham,
            sifir,
            ramp,
            0,
            width as i16,
            (((1u64 << (fe + 1)) - 2) & 0xffff_ffff) as u32,
            sa,
        )
    } else {
        b_ham
    };
    let a = if ul {
        dy <<= 1;
        z2r_ust(a_ham, ramp, 0, height as i16, bmax)
    } else if sl > 0 {
        let lf = height.saturating_sub(max_height);
        let m = (((1u64 << height) - 1) & !((1u64 << lf) - 1)) as u32;
        z2r_suz::<false>(a_ham, sifir, ramp, 0, height as i16, m, sl)
    } else {
        a_ham
    };
    let ul = i16::from(ul);
    z2_dongu_avx512(
        dst,
        dst_stride,
        a,
        b,
        32,
        ((height as i16) << ul) - 1 - ul,
        dx,
        dy,
        ua,
        ul != 0,
        width,
        height,
    );
    true
}

/// 16 bpc `z2`, pencereye sığmayan büyük bloklar (`w ∈ {16, 32, 64}`, `h ≥ 16`,
/// yukarı örnekleme yok): satır satır; üst pikseller kenar tamponundan sürekli
/// (hizasız) yüklenir, sol pikseller satıra kayan 64 kelimelik pencereden
/// `vpermi2w` ile alınır. Sol dizin farkı `C[x] − C[0]` satırdan bağımsızdır
/// (pencere satırla birlikte kayar), bu yüzden dizin vektörleri çağrı başına bir
/// kez kurulur. `false`: pencere yetmiyor (hiçbir şey yazılmadı; genel yol).
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
fn z2_buyuk_avx512(
    dst: &mut [u8],
    dst_stride: usize,
    z: &crate::dsp::x86::ipred16_ssse3::Z2Hazirlik,
    width: usize,
    height: usize,
) -> bool {
    use core::arch::x86_64::{_mm512_set1_epi16 as set1, _mm512_sub_epi16 as sub};
    if z.upsample_above || z.upsample_left || width > 64 || height > 64 {
        return false;
    }
    let dx = z.dx as i32;
    let dy = z.dy as i32;
    let base = TMP_BASE as usize;
    // Sol dizinin `C[x] = taban − 1 + ceil(dy·(x + 1) / 64)` farkı ve ağırlıkları.
    let c0 = (dy + 63) >> 6;
    let mut crel = [0i16; 64];
    let mut fyv = [0i16; 64];
    let mut acc = 0i32;
    for x in 0..width {
        acc += dy;
        crel[x] = (((acc + 63) >> 6) - c0 + 1) as i16;
        fyv[x] = (((-acc) & 0x3e) << 9) as i16;
    }
    // Ön geçiş: her satırın sol şeridi pencereye sığıyor mu?
    for y in 0..height {
        let x0 = (64 - dx * (y as i32 + 1)) >> 6;
        let nl = (-x0).clamp(0, width as i32) as usize;
        if nl > 0 && crel[nl - 1] > 62 {
            return false;
        }
    }
    let nc = width.div_ceil(32);
    let bir = set1(1);
    let sifir = _mm512_setzero_si512();
    for y in 0..height {
        let xpos = 64 - dx * (y as i32 + 1);
        let x0 = xpos >> 6;
        let fx = set1(((xpos & 0x3e) << 9) as i16);
        let row = y * dst_stride;
        // Sol pencere: `s` satırla kayar (`C[0] − y − 1`).
        let s = base - 1 + c0 as usize - y - 1;
        let lo = mem::load_i16x32(mem::chunk(&z.buffer, s));
        let hi = mem::load_i16x32(mem::chunk(&z.buffer, s + 32));
        for c in 0..nc {
            let cx = 32 * c;
            let gecerli = (width - cx).min(32);
            let t = x0 + cx as i32;
            let ust_maske: u32 = if t >= 0 {
                u32::MAX
            } else if t > -32 {
                u32::MAX << (-t)
            } else {
                0
            };
            let gmaske: u32 = if gecerli == 32 {
                u32::MAX
            } else {
                (1u32 << gecerli) - 1
            };
            let mut out = sifir;
            if ust_maske & gmaske != 0 {
                let idx = (base as i32 + t) as usize;
                let v0 = mem::load_i16x32(mem::chunk(&z.buffer, idx));
                let v1 = mem::load_i16x32(mem::chunk(&z.buffer, idx + 1));
                out = _mm512_add_epi16(v0, _mm512_mulhrs_epi16(sub(v1, v0), fx));
            }
            if ust_maske & gmaske != gmaske {
                let ci = mem::load_i16x32(mem::chunk(&crel, cx));
                let f = mem::load_i16x32(mem::chunk(&fyv, cx));
                let v0 = _mm512_permutex2var_epi16(lo, ci, hi);
                let v1 = _mm512_permutex2var_epi16(lo, sub(ci, bir), hi);
                let sol = _mm512_add_epi16(v0, _mm512_mulhrs_epi16(sub(v1, v0), f));
                out = harmanla16(ust_maske, sol, out);
            }
            if gecerli == 32 {
                mem::store_u8x64(mem::chunk_mut(dst, row + 2 * cx), out);
            } else {
                mem::store_u8x64_kn(&mut dst[row + 2 * cx..], out, 2 * gecerli);
            }
        }
    }
    true
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
fn ipred_z2_16bpc_avx512_giris(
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
    if width <= 16
        && height <= 16
        && width * height >= 32
        && z2_yazmac_avx512(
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
    {
        return;
    }
    let z = z2_hazirla_16::<Avx512Kenar16>(
        edge,
        width,
        height,
        angle,
        max_width,
        max_height,
        bitdepth_max,
    );
    if matches!(width, 4 | 8 | 16 | 32)
        && matches!(height, 4 | 8 | 16 | 32)
        && width * height >= 32
        && (height << usize::from(z.upsample_left)) + (width << usize::from(z.upsample_above)) + 4
            <= 64
    {
        return z2_pencere_avx512(dst, dst_stride, &z, width, height);
    }
    if width >= 16 && height >= 16 && z2_buyuk_avx512(dst, dst_stride, &z, width, height) {
        return;
    }
    let base = TMP_BASE;
    let base_inc_x = 1 + isize::from(z.upsample_above);
    let y_step = 1usize << u32::from(z.upsample_left);
    let left = base - (1 + isize::from(z.upsample_left));
    let mut xpos = ((1 + isize::from(z.upsample_above)) << 6) - z.dx;
    let shuf = _mm_setr_epi8(0, 1, 4, 5, 8, 9, 12, 13, 2, 3, 6, 7, 10, 11, 14, 15);

    let mut left_idx0 = [0usize; 64];
    let mut left_af = [0i16; 72];
    let mut yp0 = -z.dy;
    for col in 0..width {
        left_idx0[col] = (left - (yp0 >> 6)) as usize;
        left_af[col] = ((yp0 & 0x3E) as i16) << 9;
        yp0 -= z.dy;
    }

    for y in 0..height {
        let base_x0 = xpos >> 6;
        let fx = ((xpos & 0x3E) as i16) << 9;
        let vf_x = _mm_set1_epi16(fx);
        let vf_x256 = _mm256_set1_epi16(fx);
        let y_off = y * y_step;
        let row = y * dst_stride;

        let mut x = 0;
        while x + 16 <= width && base_x0 + (x as isize) * base_inc_x >= 0 && base_inc_x == 1 {
            let idx = (base + base_x0 + x as isize) as usize;
            let v0 = mem::load_i16x16(mem::chunk(&z.buffer, idx));
            let v1 = mem::load_i16x16(mem::chunk(&z.buffer, idx + 1));
            let out = _mm256_add_epi16(v0, _mm256_mulhrs_epi16(_mm256_sub_epi16(v1, v0), vf_x256));
            mem::store_u8x32(mem::chunk_mut(dst, row + x * 2), out);
            x += 16;
        }
        while x + 8 <= width && base_x0 + (x as isize) * base_inc_x >= 0 && base_inc_x == 1 {
            let idx = (base + base_x0 + x as isize) as usize;
            let v0 = mem::load_i16x8(mem::chunk(&z.buffer, idx));
            let v1 = mem::load_i16x8(mem::chunk(&z.buffer, idx + 1));
            let out = _mm_add_epi16(v0, _mm_mulhrs_epi16(_mm_sub_epi16(v1, v0), vf_x));
            mem::store_u8x16(mem::chunk_mut(dst, row + x * 2), out);
            x += 8;
        }
        while x < width {
            let bx0 = base_x0 + (x as isize) * base_inc_x;
            let bx3 = bx0 + 3 * base_inc_x;
            let out = if bx0 >= 0 {
                let idx = (base + bx0) as usize;
                let (v0, v1) = if base_inc_x == 1 {
                    (
                        mem::load_i16x8(mem::chunk(&z.buffer, idx)),
                        mem::load_i16x8(mem::chunk(&z.buffer, idx + 1)),
                    )
                } else {
                    let raw = _mm_shuffle_epi8(mem::load_i16x8(mem::chunk(&z.buffer, idx)), shuf);
                    (raw, _mm_bsrli_si128::<8>(raw))
                };
                _mm_add_epi16(v0, _mm_mulhrs_epi16(_mm_sub_epi16(v1, v0), vf_x))
            } else if bx3 < 0 {
                let l0 = left_idx0[x] - y_off;
                let l1 = left_idx0[x + 1] - y_off;
                let l2 = left_idx0[x + 2] - y_off;
                let l3 = left_idx0[x + 3] - y_off;
                let v0 = _mm_setr_epi16(
                    z.buffer[l0],
                    z.buffer[l1],
                    z.buffer[l2],
                    z.buffer[l3],
                    0,
                    0,
                    0,
                    0,
                );
                let v1 = _mm_setr_epi16(
                    z.buffer[l0 - 1],
                    z.buffer[l1 - 1],
                    z.buffer[l2 - 1],
                    z.buffer[l3 - 1],
                    0,
                    0,
                    0,
                    0,
                );
                let vf = mem::load_i16x8(mem::chunk(&left_af, x));
                _mm_add_epi16(v0, _mm_mulhrs_epi16(_mm_sub_epi16(v1, v0), vf))
            } else {
                let mut a0 = [0i16; 8];
                let mut a1 = [0i16; 8];
                let mut af = [0i16; 8];
                for k in 0..4 {
                    let bx = bx0 + (k as isize) * base_inc_x;
                    if bx >= 0 {
                        let ti = (base + bx) as usize;
                        a0[k] = z.buffer[ti];
                        a1[k] = z.buffer[ti + 1];
                        af[k] = fx;
                    } else {
                        let li = left_idx0[x + k] - y_off;
                        a0[k] = z.buffer[li];
                        a1[k] = z.buffer[li - 1];
                        af[k] = left_af[x + k];
                    }
                }
                let v0 = mem::load_i16x8(&a0);
                let v1 = mem::load_i16x8(&a1);
                let vf = mem::load_i16x8(&af);
                _mm_add_epi16(v0, _mm_mulhrs_epi16(_mm_sub_epi16(v1, v0), vf))
            };
            mem::store_u8x8(mem::chunk_mut(dst, row + x * 2), out);
            x += 4;
        }
        xpos -= z.dx;
    }
}

fn ipred_z3_16bpc_avx512(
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
    if width == 4
        && height == 4
        && hizli_4x4_16(
            IntraPredMode::Z3,
            dst.len(),
            dst_stride,
            edge,
            angle,
            bit_depth,
            bitdepth_max,
        )
    {
        // SAFETY: (1) ISA: işlev yalnız `Avx512IclToken` ile kurulur. (2) sınır:
        // `hizli_4x4_16` 4x4 kenar ve hedef sınırlarını `angular_sozlesmesi` ile
        // aynı ölçüte göre doğruladı. (3) hizalama/takma ad: hizasız erişimler
        // `mem` yardımcılarıyladır.
        return unsafe { z3_4x4_avx512(dst, dst_stride, edge, angle, bitdepth_max) };
    }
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
    // SAFETY: (1) ISA: işlev yalnız `Avx512IclToken` ile kurulur. (2) sınır:
    // `angular_kontrol_16` tüm kenar ve hedef sınırlarını O(1) doğruladı.
    // (3) hizalama/takma ad: hizasız erişimler `mem` yardımcılarıyladır.
    unsafe {
        if width == 4 && height == 4 {
            return z3_4x4_avx512(dst, dst_stride, edge, angle, bitdepth_max);
        }
        ipred_z3_16bpc_avx512_giris(dst, dst_stride, edge, width, height, angle, bitdepth_max)
    }
}

/// `z1`/`z3` 4×4 kenar penceresi dizinleri (`in[0..9)` dokuz kelime):
/// yukarı örnekleme `a, b, c, d` ve süzgeç sol/orta/sağ dokunuşları.
const fn z13s_idx(v: [i16; 8]) -> [i16; 32] {
    let mut o = [0i16; 32];
    let mut i = 0;
    while i < 8 {
        o[i] = v[i];
        i += 1;
    }
    o
}
pub(super) static Z13S_A: [i16; 32] = z13s_idx([0, 0, 1, 2, 3, 4, 5, 6]);
pub(super) static Z13S_B: [i16; 32] = z13s_idx([0, 1, 2, 3, 4, 5, 6, 7]);
pub(super) static Z13S_C: [i16; 32] = z13s_idx([1, 2, 3, 4, 5, 6, 7, 8]);
pub(super) static Z13S_D: [i16; 32] = z13s_idx([2, 3, 4, 5, 6, 7, 8, 8]);
/// `z1` yukarı örneklemesi `from = -1` olduğundan merkez bir kelime kayar.
static Z1S_A: [i16; 32] = z13s_idx([0, 1, 2, 3, 4, 5, 6, 7]);
static Z1S_B: [i16; 32] = z13s_idx([1, 2, 3, 4, 5, 6, 7, 8]);
static Z1S_C: [i16; 32] = z13s_idx([2, 3, 4, 5, 6, 7, 8, 8]);
static Z1S_D: [i16; 32] = z13s_idx([3, 4, 5, 6, 7, 8, 8, 8]);
/// Ters çevirme: `rev[b] = 14 - b` (yukarı örnekli) ve `7 - b`.
pub(super) static Z3S_TERS: [[i16; 32]; 2] = {
    let mut o = [[0i16; 32]; 2];
    let mut b = 0;
    while b < 32 {
        o[0][b] = if b <= 7 { 7 - b as i16 } else { 0 };
        o[1][b] = if b <= 14 { 14 - b as i16 } else { 0 };
        b += 1;
    }
    o
};

/// 8 çıktılık dav1d `upsample_edge`: `[b0 f0 b1 f1 … b7 f7]` (16 kelime).
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
#[inline]
pub(super) fn z13s_yukari(e: __m512i, bitdepth_max: i32, z1: bool) -> __m256i {
    let g = |idx: &[i16; 32]| _mm256_cvtepu16_epi32(z2s_perm(e, idx));
    let (a, b, c, d) = if z1 {
        (g(&Z1S_A), g(&Z1S_B), g(&Z1S_C), g(&Z1S_D))
    } else {
        (g(&Z13S_A), g(&Z13S_B), g(&Z13S_C), g(&Z13S_D))
    };
    let f = _mm256_sub_epi32(
        _mm256_mullo_epi32(_mm256_add_epi32(b, c), _mm256_set1_epi32(9)),
        _mm256_add_epi32(a, d),
    );
    let f = _mm256_srai_epi32::<4>(_mm256_add_epi32(f, _mm256_set1_epi32(8)));
    let f = _mm256_min_epi32(
        _mm256_max_epi32(f, _mm256_setzero_si256()),
        _mm256_set1_epi32(bitdepth_max),
    );
    let (b16, f16) = (_mm256_cvtepi32_epi16(b), _mm256_cvtepi32_epi16(f));
    _mm256_inserti128_si256::<1>(
        _mm256_castsi128_si256(_mm_unpacklo_epi16(b16, f16)),
        _mm_unpackhi_epi16(b16, f16),
    )
}

/// 16 bpc `z1` 4×4 (dav1d `ipred_z1_c` ile aynı sonuç): kenar yazmaçlarda
/// hazırlanır, 16 piksel tek vektörde; `max_base_x` ötesi dizinler kırpılır
/// (dolgu bölgesi `top[max_base_x]` ile aynıdır).
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
fn z1_4x4_avx512(
    dst: &mut [u8],
    dst_stride: usize,
    edge: Edge<'_>,
    angle: usize,
    bitdepth_max: u16,
) {
    let base_angle = angle & 511;
    let is_sm = ((angle >> 9) & 1) != 0;
    let enable = (angle >> 10) != 0;
    let mut dx = i32::from(DR_INTRA_DERIVATIVE[base_angle >> 1]);
    let ua = enable && get_upsample(8, 90 - base_angle, is_sm);
    let guc = if enable && !ua {
        get_filter_strength(8, 90 - base_angle, is_sm)
    } else {
        0
    };
    // in[j] = E(j), j = 0..8.
    let e = mem::load_u8_kn(&edge.bytes[edge.topleft..], 18);
    let yukari = z13s_yukari(e, i32::from(bitdepth_max), true);
    let c = z2s_perm(e, &Z13S_C);
    let nonups = if guc > 0 {
        z2s_suz(z2s_perm(e, &Z13S_B), c, z2s_perm(e, &Z13S_D), guc, 0xff)
    } else {
        c
    };
    let buf = _mm512_castsi256_si512(_mm256_mask_blend_epi16(
        if ua { 0xffff } else { 0 },
        _mm256_castsi128_si256(nonups),
        yukari,
    ));
    let (m, binc) = if ua { (14i16, 2i16) } else { (7, 1) };
    if ua {
        dx <<= 1;
    }
    let xs = mem::load_i16x16(&Z2S_X);
    let ys = mem::load_i16x16(&Z2S_Y);
    let xpos = _mm256_mullo_epi16(
        _mm256_set1_epi16(dx as i16),
        _mm256_add_epi16(ys, _mm256_set1_epi16(1)),
    );
    let base = _mm256_add_epi16(
        _mm256_srai_epi16::<6>(xpos),
        _mm256_mullo_epi16(xs, _mm256_set1_epi16(binc)),
    );
    let mx = _mm256_set1_epi16(m);
    let i0 = _mm256_min_epi16(base, mx);
    let i1 = _mm256_min_epi16(_mm256_add_epi16(base, _mm256_set1_epi16(1)), mx);
    let f = _mm256_slli_epi16::<9>(_mm256_and_si256(xpos, _mm256_set1_epi16(0x3e)));
    let v0 = _mm512_castsi512_si256(_mm512_permutexvar_epi16(_mm512_castsi256_si512(i0), buf));
    let v1 = _mm512_castsi512_si256(_mm512_permutexvar_epi16(_mm512_castsi256_si512(i1), buf));
    z4x4_sakla(
        dst,
        dst_stride,
        _mm256_add_epi16(v0, _mm256_mulhrs_epi16(_mm256_sub_epi16(v1, v0), f)),
    );
}

/// 16 `i16` → 4 satır × 4 piksel (`lane = 4y + x`).
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
#[inline]
fn z4x4_sakla(dst: &mut [u8], dst_stride: usize, out: __m256i) {
    let lo = _mm256_castsi256_si128(out);
    let hi = _mm256_extracti128_si256::<1>(out);
    // Denetim bir kez (4 satır x 8 bayt); satır saklamaları denetimsizdir.
    let Some(mut r) = mem::SatirlarMut::<4, 8>::yeni(dst, 0, dst_stride) else {
        // Sözleşme dışı hedef: panik (sözleşme denetimi çağıranda yapılmıştır).
        panic!("z4x4_sakla: hedef pencere dışı");
    };
    mem::store_u8x8(r.satir_mut::<8>(0), lo);
    mem::store_u8x8(r.satir_mut::<8>(1), _mm_srli_si128::<8>(lo));
    mem::store_u8x8(r.satir_mut::<8>(2), hi);
    mem::store_u8x8(r.satir_mut::<8>(3), _mm_srli_si128::<8>(hi));
}

/// 16 bpc `z3` 4×4 (dav1d `ipred_z3_c` ile aynı sonuç): sol kenar ters çevrilmiş
/// sütun tamponu olarak yazmaçta kurulur (`col[b] = sol[max_by - b]`).
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
fn z3_4x4_avx512(
    dst: &mut [u8],
    dst_stride: usize,
    edge: Edge<'_>,
    angle: usize,
    bitdepth_max: u16,
) {
    let base_angle = angle & 511;
    let is_sm = ((angle >> 9) & 1) != 0;
    let enable = (angle >> 10) != 0;
    let a = base_angle - 180;
    let mut dy = i32::from(DR_INTRA_DERIVATIVE[(270 - base_angle) >> 1]);
    let ua = enable && get_upsample(8, a, is_sm);
    let guc = if enable && !ua {
        get_filter_strength(8, a, is_sm)
    } else {
        0
    };
    // in[j] = E(-8 + j), j = 0..8.
    let e = mem::load_u8_kn(&edge.bytes[edge.topleft - 16..], 18);
    let yukari = z13s_yukari(e, i32::from(bitdepth_max), false);
    let b = z2s_perm(e, &Z13S_B);
    let nonups = if guc > 0 {
        z2s_suz(z2s_perm(e, &Z13S_A), b, z2s_perm(e, &Z13S_C), guc, 0xff)
    } else {
        b
    };
    let ileri = _mm256_mask_blend_epi16(
        if ua { 0xffff } else { 0 },
        _mm256_castsi128_si256(nonups),
        yukari,
    );
    let ters = mem::load_i16x32(&Z3S_TERS[usize::from(ua)]);
    let buf = _mm512_permutexvar_epi16(ters, _mm512_castsi256_si512(ileri));
    let (m, binc) = if ua { (14i16, 2i16) } else { (7, 1) };
    if ua {
        dy <<= 1;
    }
    let xs = mem::load_i16x16(&Z2S_X);
    let ys = mem::load_i16x16(&Z2S_Y);
    let ypos = _mm256_mullo_epi16(
        _mm256_set1_epi16(dy as i16),
        _mm256_add_epi16(xs, _mm256_set1_epi16(1)),
    );
    let base = _mm256_add_epi16(
        _mm256_srai_epi16::<6>(ypos),
        _mm256_mullo_epi16(ys, _mm256_set1_epi16(binc)),
    );
    let mx = _mm256_set1_epi16(m);
    let i0 = _mm256_min_epi16(base, mx);
    let i1 = _mm256_min_epi16(_mm256_add_epi16(base, _mm256_set1_epi16(1)), mx);
    let f = _mm256_slli_epi16::<9>(_mm256_and_si256(ypos, _mm256_set1_epi16(0x3e)));
    let v0 = _mm512_castsi512_si256(_mm512_permutexvar_epi16(_mm512_castsi256_si512(i0), buf));
    let v1 = _mm512_castsi512_si256(_mm512_permutexvar_epi16(_mm512_castsi256_si512(i1), buf));
    z4x4_sakla(
        dst,
        dst_stride,
        _mm256_add_epi16(v0, _mm256_mulhrs_epi16(_mm256_sub_epi16(v1, v0), f)),
    );
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
#[inline]
fn z3_col4_avx512(col_buf: &[i16; 320], base: usize, base_inc: usize, vf: __m128i) -> __m128i {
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

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
#[inline]
fn z3_col16_avx512(col_buf: &[i16; 320], base: usize, vf: __m256i) -> __m256i {
    let v0 = mem::load_i16x16(mem::chunk(col_buf, base));
    let v1 = mem::load_i16x16(mem::chunk(col_buf, base + 1));
    _mm256_add_epi16(v0, _mm256_mulhrs_epi16(_mm256_sub_epi16(v1, v0), vf))
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
#[inline]
fn transpose_store_8x4_i16_avx512(
    c0: __m128i,
    c1: __m128i,
    c2: __m128i,
    c3: __m128i,
    dst: &mut [u8],
    dst_stride: usize,
    y: usize,
    x_bytes: usize,
) {
    let t0_lo = _mm_unpacklo_epi16(c0, c1);
    let t1_lo = _mm_unpacklo_epi16(c2, c3);
    let r01 = _mm_unpacklo_epi32(t0_lo, t1_lo);
    let r23 = _mm_unpackhi_epi32(t0_lo, t1_lo);

    let t0_hi = _mm_unpackhi_epi16(c0, c1);
    let t1_hi = _mm_unpackhi_epi16(c2, c3);
    let r45 = _mm_unpacklo_epi32(t0_hi, t1_hi);
    let r67 = _mm_unpackhi_epi32(t0_hi, t1_hi);

    mem::store_u8x8(mem::chunk_mut(dst, y * dst_stride + x_bytes), r01);
    mem::store_u8x8(
        mem::chunk_mut(dst, (y + 1) * dst_stride + x_bytes),
        _mm_bsrli_si128::<8>(r01),
    );
    mem::store_u8x8(mem::chunk_mut(dst, (y + 2) * dst_stride + x_bytes), r23);
    mem::store_u8x8(
        mem::chunk_mut(dst, (y + 3) * dst_stride + x_bytes),
        _mm_bsrli_si128::<8>(r23),
    );
    mem::store_u8x8(mem::chunk_mut(dst, (y + 4) * dst_stride + x_bytes), r45);
    mem::store_u8x8(
        mem::chunk_mut(dst, (y + 5) * dst_stride + x_bytes),
        _mm_bsrli_si128::<8>(r45),
    );
    mem::store_u8x8(mem::chunk_mut(dst, (y + 6) * dst_stride + x_bytes), r67);
    mem::store_u8x8(
        mem::chunk_mut(dst, (y + 7) * dst_stride + x_bytes),
        _mm_bsrli_si128::<8>(r67),
    );
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
fn ipred_z3_16bpc_avx512_giris(
    dst: &mut [u8],
    dst_stride: usize,
    edge: Edge<'_>,
    width: usize,
    height: usize,
    angle: usize,
    bitdepth_max: u16,
) {
    if width + height <= 32
        && height + width.min(height) <= 32
        && width <= 16
        && width * height >= 32
        && z3_yazmac_avx512(dst, dst_stride, edge, width, height, angle, bitdepth_max)
    {
        return;
    }
    let mut col_buf = [0i16; 320];
    let (dy, base_inc, max_base_y) =
        z3_hazirla_16::<Avx512Kenar16>(&mut col_buf, edge, width, height, angle, bitdepth_max);

    for x in (0..width).step_by(4) {
        let yp0 = (x as i32 + 1) * dy;
        let yp1 = (x as i32 + 2) * dy;
        let yp2 = (x as i32 + 3) * dy;
        let yp3 = (x as i32 + 4) * dy;
        let b0 = ((yp0 >> 6) as usize).min(max_base_y);
        let b1 = ((yp1 >> 6) as usize).min(max_base_y);
        let b2 = ((yp2 >> 6) as usize).min(max_base_y);
        let b3 = ((yp3 >> 6) as usize).min(max_base_y);
        let f0 = ((yp0 & 0x3E) as i16) << 9;
        let f1 = ((yp1 & 0x3E) as i16) << 9;
        let f2 = ((yp2 & 0x3E) as i16) << 9;
        let f3 = ((yp3 & 0x3E) as i16) << 9;

        if base_inc == 1 && height >= 16 {
            let vf0 = _mm256_set1_epi16(f0);
            let vf1 = _mm256_set1_epi16(f1);
            let vf2 = _mm256_set1_epi16(f2);
            let vf3 = _mm256_set1_epi16(f3);
            for y in (0..height).step_by(16) {
                let c0 = z3_col16_avx512(&col_buf, (b0 + y).min(max_base_y), vf0);
                let c1 = z3_col16_avx512(&col_buf, (b1 + y).min(max_base_y), vf1);
                let c2 = z3_col16_avx512(&col_buf, (b2 + y).min(max_base_y), vf2);
                let c3 = z3_col16_avx512(&col_buf, (b3 + y).min(max_base_y), vf3);
                transpose_store_8x4_i16_avx512(
                    _mm256_castsi256_si128(c0),
                    _mm256_castsi256_si128(c1),
                    _mm256_castsi256_si128(c2),
                    _mm256_castsi256_si128(c3),
                    dst,
                    dst_stride,
                    y,
                    x * 2,
                );
                transpose_store_8x4_i16_avx512(
                    _mm256_extracti128_si256::<1>(c0),
                    _mm256_extracti128_si256::<1>(c1),
                    _mm256_extracti128_si256::<1>(c2),
                    _mm256_extracti128_si256::<1>(c3),
                    dst,
                    dst_stride,
                    y + 8,
                    x * 2,
                );
            }
        } else if base_inc == 1 && height == 8 {
            let vf0 = _mm_set1_epi16(f0);
            let vf1 = _mm_set1_epi16(f1);
            let vf2 = _mm_set1_epi16(f2);
            let vf3 = _mm_set1_epi16(f3);
            let c0 = z3_col4_avx512(&col_buf, b0, 1, vf0);
            let c1 = z3_col4_avx512(&col_buf, b1, 1, vf1);
            let c2 = z3_col4_avx512(&col_buf, b2, 1, vf2);
            let c3 = z3_col4_avx512(&col_buf, b3, 1, vf3);
            transpose_store_8x4_i16_avx512(c0, c1, c2, c3, dst, dst_stride, 0, x * 2);
        } else {
            let vf0 = _mm_set1_epi16(f0);
            let vf1 = _mm_set1_epi16(f1);
            let vf2 = _mm_set1_epi16(f2);
            let vf3 = _mm_set1_epi16(f3);
            for y in (0..height).step_by(4) {
                let step = y * base_inc;
                let c0 = z3_col4_avx512(&col_buf, (b0 + step).min(max_base_y), base_inc, vf0);
                let c1 = z3_col4_avx512(&col_buf, (b1 + step).min(max_base_y), base_inc, vf1);
                let c2 = z3_col4_avx512(&col_buf, (b2 + step).min(max_base_y), base_inc, vf2);
                let c3 = z3_col4_avx512(&col_buf, (b3 + step).min(max_base_y), base_inc, vf3);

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

fn ipred_filter_16bpc_avx512(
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
    // SAFETY: (1) ISA: işlev yalnız `Avx512IclToken` ile kurulur. (2) sınır:
    // `angular_kontrol_16` tüm kenar ve hedef sınırlarını O(1) doğruladı.
    // (3) hizalama/takma ad: hizasız erişimler `mem` yardımcılarıyladır.
    unsafe {
        ipred_filter_16bpc_avx512_giris(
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

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
fn ipred_filter_16bpc_avx512_giris(
    dst: &mut [u8],
    dst_stride: usize,
    edge: Edge<'_>,
    width: usize,
    height: usize,
    filter_idx: usize,
    bitdepth_max: u16,
) {
    let taps_raw = &FILTER_TAPS_U8[filter_idx];
    // i8 katsayılar doğrudan işaret genişletilir (bayt dönüşüm döngüsü yok).
    let tap = |g: usize| -> __m256i {
        _mm256_cvtepi8_epi16(mem::load_u8x16(mem::chunk::<u8, 16>(taps_raw, g * 16)))
    };
    let t01 = tap(0);
    let t23 = tap(1);
    let t45 = tap(2);
    let t67 = tap(3);
    // Sol komşu (p5, p6) katkısı bağımsız toplamdan ayrılır: tc her şeritte
    // (tap5, tap6) çiftidir; döngüye bağlı zincir yalnız
    // dpwssd -> srai -> packs -> min/max -> pshufb -> yayın -> dpwssd olur.
    let tc = _mm256_or_si256(_mm256_srli_epi32::<16>(t45), _mm256_slli_epi32::<16>(t67));
    let zero = _mm_setzero_si128();
    let max_v = _mm_set1_epi16(bitdepth_max as i16);
    let rnd = _mm256_set1_epi32(8);
    // Çıktıdan sol komşu çifti: (satır y son sütunu, satır y+1 son sütunu).
    let sol_maske = _mm_setr_epi8(6, 7, 14, 15, 6, 7, 14, 15, 6, 7, 14, 15, 6, 7, 14, 15);
    let tl_idx = edge.topleft;

    // Her parça sütunu için üst satır (bir önceki satır çiftinin alt satırı, 4 piksel)
    // yazmaçta/yığında tutulur: hedef bellekten yeniden yüklemek iletim bozulması üretir.
    let mut ust_satir = [0u64; 8];
    for (g, u) in ust_satir.iter_mut().enumerate().take(width / 4) {
        *u = u64::from_le_bytes(*mem::chunk::<u8, 8>(edge.bytes, tl_idx + 2 + 8 * g));
    }
    let mut y = 0;
    while y < height {
        let mut p0 = read_px_16(edge.bytes, tl_idx - y * 2) as u16;
        let sol0 = u32::from(read_px_16(edge.bytes, tl_idx - (y + 1) * 2) as u16)
            | (u32::from(read_px_16(edge.bytes, tl_idx - (y + 2) * 2) as u16) << 16);
        let mut vc = _mm256_set1_epi32(sol0 as i32);
        let mut x = 0;
        while x < width {
            let group = x / 4;
            let eski = ust_satir[group & 7];
            // Sözcükler: [p0, t0, t1, t2, t3, 0, 0, 0]
            let ust = _mm_insert_epi16::<0>(
                _mm_slli_si128::<2>(_mm_cvtsi64_si128(eski as i64)),
                i32::from(p0),
            );
            p0 = (eski >> 48) as u16;
            let p256 = _mm256_broadcastsi128_si256(ust);
            let p01 = _mm256_shuffle_epi32::<0x00>(p256);
            let p23 = _mm256_shuffle_epi32::<0x55>(p256);
            let p4 = _mm256_shuffle_epi32::<0xAA>(p256);
            let ind = _mm256_dpwssd_epi32(
                _mm256_dpwssd_epi32(_mm256_dpwssd_epi32(rnd, t01, p01), t23, p23),
                t45,
                p4,
            );
            let acc = _mm256_dpwssd_epi32(ind, tc, vc);
            let shifted = _mm256_srai_epi32::<4>(acc);
            let lo = _mm256_castsi256_si128(shifted);
            let hi = _mm256_extracti128_si256::<1>(shifted);
            let packed = _mm_packs_epi32(lo, hi);
            let clipped = _mm_min_epi16(_mm_max_epi16(packed, zero), max_v);

            mem::store_u8x8(mem::chunk_mut(dst, y * dst_stride + x * 2), clipped);
            let row1 = _mm_bsrli_si128::<8>(clipped);
            mem::store_u8x8(mem::chunk_mut(dst, (y + 1) * dst_stride + x * 2), row1);
            ust_satir[group & 7] = _mm_cvtsi128_si64(row1) as u64;
            vc = _mm256_broadcastd_epi32(_mm_shuffle_epi8(clipped, sol_maske));
            x += 4;
        }
        y += 2;
    }
}

/// `FILTER_INTRA_TAPS` bayt görünümü (derleme zamanı; çalışma zamanı dönüşümü yok).
const FILTER_TAPS_U8: [[u8; 64]; 5] = {
    let mut o = [[0u8; 64]; 5];
    let mut i = 0;
    while i < 5 {
        let mut j = 0;
        while j < 64 {
            o[i][j] = FILTER_INTRA_TAPS[i][j] as u8;
            j += 1;
        }
        i += 1;
    }
    o
};

// ---------------------------------------------------------------------------
// PAL_PRED
// ---------------------------------------------------------------------------

fn pal_pred_16bpc_avx512(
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
    // SAFETY: (1) ISA: işlev yalnız `Avx512IclToken` ile kurulur. (2) sınır:
    // `pal_pred_kontrol_16` tüm tampon sınırlarını O(1) doğruladı.
    // (3) hizalama/takma ad: hizasız erişimler `mem` yardımcılarıyladır.
    unsafe { pal_pred_16bpc_avx512_giris(dst, dst_stride, pal, idx, w, h) }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
fn pal_pred_16bpc_avx512_giris(
    dst: &mut [u8],
    dst_stride: usize,
    pal: &[u8],
    idx: &[u8],
    w: usize,
    h: usize,
) {
    let pal128 = mem::load_u8x16(mem::chunk::<u8, 16>(pal, 0));
    let pal256 = _mm256_broadcastsi128_si256(pal128);
    let pal512 = _mm512_broadcast_i32x4(pal128);
    let unpack256 = _mm256_set1_epi64x(0x0024_0020_0004_0000);
    let unpack512 = _mm512_set1_epi64(0x0024_0020_0004_0000);

    if w == 4 {
        for y in (0..h).step_by(4) {
            let idx8 = load_u8x8(mem::chunk::<u8, 8>(idx, y * 2));
            let ext = _mm256_cvtepu8_epi32(idx8);
            let nib = _mm256_multishift_epi64_epi8(unpack256, ext);
            let px = _mm256_permutexvar_epi16(nib, pal256);
            let lo = _mm256_castsi256_si128(px);
            let hi = _mm256_extracti128_si256::<1>(px);
            mem::store_u8x8(mem::chunk_mut(dst, y * dst_stride), lo);
            mem::store_u8x8(
                mem::chunk_mut(dst, (y + 1) * dst_stride),
                _mm_bsrli_si128::<8>(lo),
            );
            mem::store_u8x8(mem::chunk_mut(dst, (y + 2) * dst_stride), hi);
            mem::store_u8x8(
                mem::chunk_mut(dst, (y + 3) * dst_stride),
                _mm_bsrli_si128::<8>(hi),
            );
        }
    } else if w == 8 {
        for y in (0..h).step_by(4) {
            let idx16 = mem::load_u8x16(mem::chunk::<u8, 16>(idx, y * 4));
            let ext = _mm512_cvtepu8_epi32(idx16);
            let nib = _mm512_multishift_epi64_epi8(unpack512, ext);
            let px = _mm512_permutexvar_epi16(nib, pal512);
            mem::store_u8x16(
                mem::chunk_mut(dst, y * dst_stride),
                _mm512_castsi512_si128(px),
            );
            mem::store_u8x16(
                mem::chunk_mut(dst, (y + 1) * dst_stride),
                _mm512_extracti32x4_epi32::<1>(px),
            );
            mem::store_u8x16(
                mem::chunk_mut(dst, (y + 2) * dst_stride),
                _mm512_extracti32x4_epi32::<2>(px),
            );
            mem::store_u8x16(
                mem::chunk_mut(dst, (y + 3) * dst_stride),
                _mm512_extracti32x4_epi32::<3>(px),
            );
        }
    } else if w == 16 {
        for y in (0..h).step_by(2) {
            let idx16 = mem::load_u8x16(mem::chunk::<u8, 16>(idx, y * 8));
            let ext = _mm512_cvtepu8_epi32(idx16);
            let nib = _mm512_multishift_epi64_epi8(unpack512, ext);
            let px = _mm512_permutexvar_epi16(nib, pal512);
            mem::store_u8x32(
                mem::chunk_mut(dst, y * dst_stride),
                _mm512_castsi512_si256(px),
            );
            mem::store_u8x32(
                mem::chunk_mut(dst, (y + 1) * dst_stride),
                _mm512_castsi512_si256(_mm512_shuffle_i32x4::<0xEE>(px, px)),
            );
        }
    } else {
        let idx_row = w / 2;
        for y in 0..h {
            for x in (0..w).step_by(32) {
                let idx16 = mem::load_u8x16(mem::chunk::<u8, 16>(idx, y * idx_row + x / 2));
                let ext = _mm512_cvtepu8_epi32(idx16);
                let nib = _mm512_multishift_epi64_epi8(unpack512, ext);
                let px = _mm512_permutexvar_epi16(nib, pal512);
                mem::store_u8x64(mem::chunk_mut(dst, y * dst_stride + x * 2), px);
            }
        }
    }
}
