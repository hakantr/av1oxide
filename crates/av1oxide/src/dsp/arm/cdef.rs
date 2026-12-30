//! `aarch64` NEON 8-bpc CDEF çekirdekleri (`F5-CDEF` `4 / 8` kayıt = `4` yuva; `P51` / `F5a`, `P58-M4` vektörizasyonu).
//!
//! ## Kaynak eşlemesi (`dav1d` @ `99f3354`, salt-okunur)
//!
//! | Sembol | Matris Kaydı | Kaynak |
//! |---|---|---|
//! | `dav1d_cdef_find_dir_8bpc_neon` | `D00440` | `src/arm/64/cdef_tmpl.S:269-518`, `src/arm/cdef_init_tmpl.c:55` |
//! | `dav1d_cdef_filter8_8bpc_neon` | `D00442` (`fb[0]`, `8×8`) | `src/arm/64/cdef.S:35-320`, `src/arm/64/cdef_tmpl.S:30-267` |
//! | `dav1d_cdef_filter4_8bpc_neon` | `D00444` (`fb[1]`, `4×8`), `D00446` (`fb[2]`, `4×4`) | `src/arm/64/cdef.S:35-320`, `src/arm/64/cdef_tmpl.S:30-267` |
//!
//! ## Güvenlik ve ISA Sınırı (`GUV-02`, `S3ze`)
//!
//! - Bu modül `#![forbid(unsafe_code)]` taşır; tüm bellek yükleme/saklama
//!   işlemleri [`super::mem`] içindeki sabit boyutlu dizi yardımcılarıyla yapılır.
//! - Giriş işaretçileri yalnız [`NeonToken`] ile alınabilir ([`find_dir_neon_fn`],
//!   [`filter_8x8_neon_fn`], [`filter_4x8_neon_fn`], [`filter_4x4_neon_fn`]).
//! - Sıcak döngülerde sabit `256` (`8×8`, `16` adımlı) ve `128` (`4×H`, `8` adımlı,
//!   2 satır birleşik) yığın tamponları ile sabit boyutlu dilim pencereleri
//!   (`first_chunk`) kullanılarak `panic_bounds_check` üretimi sıfırlanmıştır.

#![forbid(unsafe_code)]

use core::arch::aarch64::{
    int8x16_t, int16x8_t, uint8x16_t, uint8x16x4_t, uint16x8_t, uint32x4_t, vabdq_u8, vaddq_s16,
    vaddq_s32, vaddq_u8, vaddq_u32, vaddvq_s32, vaddvq_u32, vbslq_s8, vbslq_u8, vcgtq_u8,
    vcltzq_s8, vcombine_s16, vcombine_u8, vcreate_u8, vdup_n_s16, vdup_n_u8, vdupq_n_s8,
    vdupq_n_s16, vdupq_n_u8, vdupq_n_u16, vdupq_n_u32, vextq_s16, vextq_u8, vget_high_s16,
    vget_high_u8, vget_lane_u64, vget_low_s16, vget_low_u8, vget_low_u16, vgetq_lane_u32,
    vhaddq_s8, vmaxq_u8, vminq_u8, vmlal_high_s16, vmlal_s16, vmlaq_u8, vmovl_high_u16, vmovl_u8,
    vmovl_u16, vmovn_u16, vmull_high_s16, vmull_s16, vmulq_u32, vnegq_s8, vpaddq_s16, vqsubq_u8,
    vqtbl4q_u8, vreinterpret_u64_u8, vreinterpretq_s8_u8, vreinterpretq_s16_u16,
    vreinterpretq_u8_s8, vreinterpretq_u8_u16, vreinterpretq_u8_u32, vreinterpretq_u16_s16,
    vreinterpretq_u32_s32, vreinterpretq_u32_u8, vrev64_s16, vrev64q_s16, vrhaddq_s8, vrshrq_n_s8,
    vsetq_lane_u32, vshlq_u8, vsqaddq_u8, vsubl_u8,
};

use super::giris::store_i16x8;
use crate::cpu::NeonToken;
use crate::dsp::arm::mem;
use crate::dsp::cdef::{
    CdefBitDepth, CdefBlockSize, CdefDirFn, CdefDirResult, CdefEdgeFlags, CdefFilterFn,
    CdefFilterParams, DIR_CENTER_WEIGHT, clamped_shift, ulog2,
};

/// Eksik kenar dolgu sabiti (`i16::MIN` = `-32768`, `u16` görünümünde `0x8000 = 32768`;
/// `dav1d` `CDEF_VERY_LARGE`):
/// - İşaretsiz uzayda `32768 > 4095` olduğundan `vminq_u16` dolguyu yok sayar ve
///   `damping <= 13` için `|32768 - px| >> shift > threshold` olduğundan `clip == 0` üretir.
/// - İşaretli uzayda `-32768 < 0 <= px` olduğundan `vmaxq_s16` maskesiz olarak dolguyu yok sayar.
pub(crate) const PAD_FILL_16: i16 = i16::MIN;

/// Kenarlı (i16) yolun `W = 8` dolgu tamponu: `16 × 16 = 256` `i16`. Süzgeç döngüsü her satırda
/// [`T8_SATIR_PENCERE`] elemanlık sabit bir pencere alır (`y·16 ≤ 112`, `112 + 136 ≤ 256`) ve
/// yüklemeler pencere içi dizini `& 127` ile maskeler (`127 + 8 ≤ 136`): sınır derleyiciye
/// kanıtlıdır, yüklemede yedek dal kalmaz. Pencere içi geçerli dizin `34 + o ∈ [0, 68]`.
/// Tampon 256'da kalır: 264'e büyütmek tam kenarlı yolun sıfır ilk değerini satır içi 16
/// `stp q` deposundan `_bzero` çağrısına çeviriyordu (10 / 12 bpc 8x8 tam kenar pri +%4,5).
pub(crate) const TMP8_LEN: usize = 256;
/// Satır başına yükleme penceresi (bkz. [`TMP8_LEN`]).
pub(crate) const T8_SATIR_PENCERE: usize = 136;
/// Kenarlı (i16) yolun `W = 4` dolgu tamponu: `128` `i16` + 4 elemanlık kuyruk (`& 127`).
pub(crate) const TMP4_LEN: usize = 128 + 4;
pub(crate) type Tmp8 = [i16; TMP8_LEN];
pub(crate) type Tmp4 = [i16; TMP4_LEN];

/// `W = 8` için 16-adımlı dolgu tamponu (`16 × 16 = 256` `i16`) ve `(2, 2)` başlangıç ofseti.
pub(crate) const PAD_STRIDE: usize = 16;
pub(crate) const PAD_BASE: isize = (2 * PAD_STRIDE + 2) as isize;

/// `W = 4` için 8-adımlı dolgu tamponu (`16 × 8 = 128` `i16`) ve `(2, 2)` başlangıç ofseti.
pub(crate) const PAD_STRIDE_4: usize = 8;
pub(crate) const PAD_BASE_4: isize = (2 * PAD_STRIDE_4 + 2) as isize;

/// `PAD_STRIDE = 16` (`W = 8`) için `dav1d_cdef_directions[12][2]` (`y * 16 + x`) tablosu.
#[allow(clippy::identity_op, clippy::neg_multiply, clippy::erasing_op)]
pub(crate) const CDEF_DIRECTIONS_16: [[isize; 2]; 12] = [
    [1 * 16 + 0, 2 * 16 + 0],   // 6
    [1 * 16 + 0, 2 * 16 - 1],   // 7
    [-1 * 16 + 1, -2 * 16 + 2], // 0
    [0 * 16 + 1, -1 * 16 + 2],  // 1
    [0 * 16 + 1, 0 * 16 + 2],   // 2
    [0 * 16 + 1, 1 * 16 + 2],   // 3
    [1 * 16 + 1, 2 * 16 + 2],   // 4
    [1 * 16 + 0, 2 * 16 + 1],   // 5
    [1 * 16 + 0, 2 * 16 + 0],   // 6
    [1 * 16 + 0, 2 * 16 - 1],   // 7
    [-1 * 16 + 1, -2 * 16 + 2], // 0
    [0 * 16 + 1, -1 * 16 + 2],  // 1
];

/// `PAD_STRIDE_4 = 8` (`W = 4`) için `dav1d_cdef_directions[12][2]` (`y * 8 + x`) tablosu.
#[allow(clippy::identity_op, clippy::neg_multiply, clippy::erasing_op)]
pub(crate) const CDEF_DIRECTIONS_8: [[isize; 2]; 12] = [
    [1 * 8 + 0, 2 * 8 + 0],   // 6
    [1 * 8 + 0, 2 * 8 - 1],   // 7
    [-1 * 8 + 1, -2 * 8 + 2], // 0
    [0 * 8 + 1, -1 * 8 + 2],  // 1
    [0 * 8 + 1, 0 * 8 + 2],   // 2
    [0 * 8 + 1, 1 * 8 + 2],   // 3
    [1 * 8 + 1, 2 * 8 + 2],   // 4
    [1 * 8 + 0, 2 * 8 + 1],   // 5
    [1 * 8 + 0, 2 * 8 + 0],   // 6
    [1 * 8 + 0, 2 * 8 - 1],   // 7
    [-1 * 8 + 1, -2 * 8 + 2], // 0
    [0 * 8 + 1, -1 * 8 + 2],  // 1
];

const DIV8_U16: [u16; 8] = [840, 420, 280, 210, 168, 140, 120, 105];
const ALT_FACT0_U16: [u16; 8] = [420, 210, 140, 105, 105, 105, 105, 105];
const ALT_FACT1_U16: [u16; 4] = [140, 210, 420, 0];

/// 8-bpc `cdef/dir` ARM64 NEON yuva işaretçisi (`D00440`).
#[must_use]
pub const fn find_dir_neon_fn(_token: NeonToken) -> CdefDirFn {
    mem::find_dir_8bpc_entry
}

/// 8-bpc `cdef/fb[0]` (`8×8`) ARM64 NEON yuva işaretçisi (`D00442`).
#[must_use]
pub const fn filter_8x8_neon_fn(_token: NeonToken) -> CdefFilterFn {
    mem::filter_8bpc_entry::<8, 8>
}

/// 8-bpc `cdef/fb[1]` (`4×8`) ARM64 NEON yuva işaretçisi (`D00444`).
#[must_use]
pub const fn filter_4x8_neon_fn(_token: NeonToken) -> CdefFilterFn {
    mem::filter_8bpc_entry::<4, 8>
}

/// 8-bpc `cdef/fb[2]` (`4×4`) ARM64 NEON yuva işaretçisi (`D00446`).
#[must_use]
pub const fn filter_4x4_neon_fn(_token: NeonToken) -> CdefFilterFn {
    mem::filter_8bpc_entry::<4, 4>
}

#[target_feature(enable = "neon")]
pub(super) fn find_dir_8bpc_neon(
    img: &[u8],
    stride: usize,
    bit_depth: CdefBitDepth,
) -> CdefDirResult {
    let ok = bit_depth == CdefBitDepth::B8
        && stride >= 8
        && 7usize
            .checked_mul(stride)
            .and_then(|v| v.checked_add(8))
            .is_some_and(|need| img.len() >= need);
    if !ok {
        return (crate::dsp::cdef::CdefDsp::scalar_for(bit_depth).dir)(img, stride, bit_depth);
    }
    cdef_find_dir_8bpc_neon(img, stride)
}

#[target_feature(enable = "neon")]
pub(super) fn filter_8bpc_dispatch_neon<const W: usize, const H: usize>(
    dst: &mut [u8],
    stride: usize,
    left: &[u8],
    top: &[u8],
    bottom: &[u8],
    params: CdefFilterParams,
) {
    // Hızlı yol (K2'de çağrıların ~%98'i): 8 bpc, tam kenar, yuva boyutu eşleşiyor. Yalnız
    // u8 yolunun okuduğu / yazdığı aralıklar denetlenir; sözleşme dışı her giriş aşağıdaki
    // genel yola (ve gerekirse skaler yedeğe) düşer.
    if params.edges == CdefEdgeFlags::ALL
        && params.bit_depth == CdefBitDepth::B8
        && params.size.w() == W
        && params.size.h() == H
        && params.damping <= 6
        && params.dir < 8
        && stride >= W + 4
        && left.len() >= 2 * H
        && top.len() >= stride + W + 4
        && bottom.len() >= stride + W + 4
        && (H - 1)
            .checked_mul(stride)
            .is_some_and(|v| dst.len() >= v + W + 2)
    {
        tam8_dagit::<W, H>(dst, stride, left, top, bottom, params);
        return;
    }
    let w = params.size.w();
    let h = params.size.h();
    let e = params.edges;
    let ok = params.bit_depth == CdefBitDepth::B8
        && params.damping <= 6
        && params.dir < 8
        && stride >= w + 4
        && (h - 1)
            .checked_mul(stride)
            .and_then(|v| v.checked_add(w + 2))
            .is_some_and(|need| dst.len() >= need)
        && (!e.contains(CdefEdgeFlags::HAVE_LEFT) || left.len() >= h * 2)
        && (!e.contains(CdefEdgeFlags::HAVE_TOP)
            || stride
                .checked_add(w + 4)
                .is_some_and(|need| top.len() >= need))
        && (!e.contains(CdefEdgeFlags::HAVE_BOTTOM)
            || stride
                .checked_add(w + 4)
                .is_some_and(|need| bottom.len() >= need));
    if !ok {
        let fb = crate::dsp::cdef::CdefDsp::scalar_for(params.bit_depth).fb[params.size.index()];
        fb(dst, stride, left, top, bottom, params);
        return;
    }
    if (w, h) != (W, H) {
        match params.size {
            CdefBlockSize::W8H8 => {
                cdef_filter_8bpc_neon::<8, 8>(dst, stride, left, top, bottom, params)
            }
            CdefBlockSize::W4H8 => {
                cdef_filter_8bpc_neon::<4, 8>(dst, stride, left, top, bottom, params)
            }
            CdefBlockSize::W4H4 => {
                cdef_filter_8bpc_neon::<4, 4>(dst, stride, left, top, bottom, params)
            }
        }
        return;
    }
    cdef_filter_8bpc_neon::<W, H>(dst, stride, left, top, bottom, params);
}

#[inline]
#[target_feature(enable = "neon")]
fn rev8_s16(v: int16x8_t) -> int16x8_t {
    let r = vrev64q_s16(v);
    vextq_s16::<4>(r, r)
}

#[inline]
#[target_feature(enable = "neon")]
fn add_shifted_16<const EXT: i32>(
    lo: int16x8_t,
    hi: int16x8_t,
    v: int16x8_t,
    zero: int16x8_t,
) -> (int16x8_t, int16x8_t) {
    (
        vaddq_s16(lo, vextq_s16::<EXT>(zero, v)),
        vaddq_s16(hi, vextq_s16::<EXT>(v, zero)),
    )
}

#[inline]
#[target_feature(enable = "neon")]
fn cost_hv_neon(v: int16x8_t) -> u32 {
    let sq = vaddq_s32(
        vmull_s16(vget_low_s16(v), vget_low_s16(v)),
        vmull_high_s16(v, v),
    );
    (vaddvq_s32(sq) as u32).wrapping_mul(DIR_CENTER_WEIGHT)
}

#[inline]
#[target_feature(enable = "neon")]
fn cost_diag_neon(lo: int16x8_t, hi: int16x8_t, div_lo: uint32x4_t, div_hi: uint32x4_t) -> u32 {
    let r = vrev64q_s16(hi);
    let rev_hi = vextq_s16::<5>(r, r);
    let sq_lo = vmlal_s16(
        vmull_s16(vget_low_s16(lo), vget_low_s16(lo)),
        vget_low_s16(rev_hi),
        vget_low_s16(rev_hi),
    );
    let sq_hi = vmlal_high_s16(vmull_high_s16(lo, lo), rev_hi, rev_hi);
    let w_lo = vmulq_u32(vreinterpretq_u32_s32(sq_lo), div_lo);
    let w_hi = vmulq_u32(vreinterpretq_u32_s32(sq_hi), div_hi);
    vaddvq_u32(vaddq_u32(w_lo, w_hi))
}

#[inline]
#[target_feature(enable = "neon")]
fn cost_alt_neon(
    lo: int16x8_t,
    hi: int16x8_t,
    f0: uint32x4_t,
    f1: uint32x4_t,
    f2: uint32x4_t,
) -> u32 {
    let s0 = vmull_s16(vget_low_s16(lo), vget_low_s16(lo));
    let s1 = vmull_high_s16(lo, lo);
    let s2 = vmull_s16(vget_low_s16(hi), vget_low_s16(hi));
    let w0 = vmulq_u32(vreinterpretq_u32_s32(s0), f0);
    let w1 = vmulq_u32(vreinterpretq_u32_s32(s1), f1);
    let w2 = vmulq_u32(vreinterpretq_u32_s32(s2), f2);
    vaddvq_u32(vaddq_u32(vaddq_u32(w0, w1), w2))
}

/// 8×8 merkezlenmiş (`px ∈ [-128, 127]`) NEON satırlarından 8 yön maliyetini ve en iyi yönü hesaplar.
/// `K` (8 / 16 bpc çağıranı) her çağıran için ayrı örnek üretir: tek çağrı yerli örnek satır içine
/// alınır (ayrı çağrıda 8 satır yığın üzerinden geçiyordu: 8 depo + 8 yükleme + çağrı).
#[inline]
#[target_feature(enable = "neon")]
pub(crate) fn compute_dir_from_rows_neon<const K: u8>(rows: &[int16x8_t; 8]) -> CdefDirResult {
    let zero = vdupq_n_s16(0);
    let zero4 = vdup_n_s16(0);
    let [r0, r1, r2, r3, r4, r5, r6, r7] = *rows;

    // Yatay toplam ağacı (`v_hv0`) + `(x >> 1)` çift toplamları (`p01..p67`).
    let p01 = vpaddq_s16(r0, r1);
    let p23 = vpaddq_s16(r2, r3);
    let p45 = vpaddq_s16(r4, r5);
    let p67 = vpaddq_s16(r6, r7);
    let v_hv0 = vpaddq_s16(vpaddq_s16(p01, p23), vpaddq_s16(p45, p67));

    // Çift satır toplamları (`s01..s67`) ve dikey toplam (`v_hv1`).
    let s01 = vaddq_s16(r0, r1);
    let s23 = vaddq_s16(r2, r3);
    let s45 = vaddq_s16(r4, r5);
    let s67 = vaddq_s16(r6, r7);
    let v_hv1 = vaddq_s16(vaddq_s16(s01, s23), vaddq_s16(s45, s67));

    // alt[2] (`3 - (y >> 1) + x`) ve alt[3] (`(y >> 1) + x`).
    let (mut a2_lo, mut a2_hi) = (s67, zero);
    (a2_lo, a2_hi) = add_shifted_16::<7>(a2_lo, a2_hi, s45, zero);
    (a2_lo, a2_hi) = add_shifted_16::<6>(a2_lo, a2_hi, s23, zero);
    (a2_lo, a2_hi) = add_shifted_16::<5>(a2_lo, a2_hi, s01, zero);

    let (mut a3_lo, mut a3_hi) = (s01, zero);
    (a3_lo, a3_hi) = add_shifted_16::<7>(a3_lo, a3_hi, s23, zero);
    (a3_lo, a3_hi) = add_shifted_16::<6>(a3_lo, a3_hi, s45, zero);
    (a3_lo, a3_hi) = add_shifted_16::<5>(a3_lo, a3_hi, s67, zero);

    // diag[0] (`y + x`) ve diag[1] (`7 + y - x`).
    let (mut d0_lo, mut d0_hi) = (r0, zero);
    (d0_lo, d0_hi) = add_shifted_16::<7>(d0_lo, d0_hi, r1, zero);
    (d0_lo, d0_hi) = add_shifted_16::<6>(d0_lo, d0_hi, r2, zero);
    (d0_lo, d0_hi) = add_shifted_16::<5>(d0_lo, d0_hi, r3, zero);
    (d0_lo, d0_hi) = add_shifted_16::<4>(d0_lo, d0_hi, r4, zero);
    (d0_lo, d0_hi) = add_shifted_16::<3>(d0_lo, d0_hi, r5, zero);
    (d0_lo, d0_hi) = add_shifted_16::<2>(d0_lo, d0_hi, r6, zero);
    (d0_lo, d0_hi) = add_shifted_16::<1>(d0_lo, d0_hi, r7, zero);

    let (mut d1_lo, mut d1_hi) = (rev8_s16(r0), zero);
    (d1_lo, d1_hi) = add_shifted_16::<7>(d1_lo, d1_hi, rev8_s16(r1), zero);
    (d1_lo, d1_hi) = add_shifted_16::<6>(d1_lo, d1_hi, rev8_s16(r2), zero);
    (d1_lo, d1_hi) = add_shifted_16::<5>(d1_lo, d1_hi, rev8_s16(r3), zero);
    (d1_lo, d1_hi) = add_shifted_16::<4>(d1_lo, d1_hi, rev8_s16(r4), zero);
    (d1_lo, d1_hi) = add_shifted_16::<3>(d1_lo, d1_hi, rev8_s16(r5), zero);
    (d1_lo, d1_hi) = add_shifted_16::<2>(d1_lo, d1_hi, rev8_s16(r6), zero);
    (d1_lo, d1_hi) = add_shifted_16::<1>(d1_lo, d1_hi, rev8_s16(r7), zero);

    // alt[0] (`y + (x >> 1)`) ve alt[1] (`3 + y - (x >> 1)`).
    let h0 = vget_low_s16(p01);
    let h1 = vget_high_s16(p01);
    let h2 = vget_low_s16(p23);
    let h3 = vget_high_s16(p23);
    let h4 = vget_low_s16(p45);
    let h5 = vget_high_s16(p45);
    let h6 = vget_low_s16(p67);
    let h7 = vget_high_s16(p67);

    let (mut a0_lo, mut a0_hi) = (vcombine_s16(h0, zero4), zero);
    (a0_lo, a0_hi) = add_shifted_16::<7>(a0_lo, a0_hi, vcombine_s16(h1, zero4), zero);
    (a0_lo, a0_hi) = add_shifted_16::<6>(a0_lo, a0_hi, vcombine_s16(h2, zero4), zero);
    (a0_lo, a0_hi) = add_shifted_16::<5>(a0_lo, a0_hi, vcombine_s16(h3, zero4), zero);
    (a0_lo, a0_hi) = add_shifted_16::<4>(a0_lo, a0_hi, vcombine_s16(h4, zero4), zero);
    (a0_lo, a0_hi) = add_shifted_16::<3>(a0_lo, a0_hi, vcombine_s16(h5, zero4), zero);
    (a0_lo, a0_hi) = add_shifted_16::<2>(a0_lo, a0_hi, vcombine_s16(h6, zero4), zero);
    (a0_lo, a0_hi) = add_shifted_16::<1>(a0_lo, a0_hi, vcombine_s16(h7, zero4), zero);

    let (mut a1_lo, mut a1_hi) = (vcombine_s16(vrev64_s16(h0), zero4), zero);
    (a1_lo, a1_hi) = add_shifted_16::<7>(a1_lo, a1_hi, vcombine_s16(vrev64_s16(h1), zero4), zero);
    (a1_lo, a1_hi) = add_shifted_16::<6>(a1_lo, a1_hi, vcombine_s16(vrev64_s16(h2), zero4), zero);
    (a1_lo, a1_hi) = add_shifted_16::<5>(a1_lo, a1_hi, vcombine_s16(vrev64_s16(h3), zero4), zero);
    (a1_lo, a1_hi) = add_shifted_16::<4>(a1_lo, a1_hi, vcombine_s16(vrev64_s16(h4), zero4), zero);
    (a1_lo, a1_hi) = add_shifted_16::<3>(a1_lo, a1_hi, vcombine_s16(vrev64_s16(h5), zero4), zero);
    (a1_lo, a1_hi) = add_shifted_16::<2>(a1_lo, a1_hi, vcombine_s16(vrev64_s16(h6), zero4), zero);
    (a1_lo, a1_hi) = add_shifted_16::<1>(a1_lo, a1_hi, vcombine_s16(vrev64_s16(h7), zero4), zero);

    let div8 = mem::load_u16x8(&DIV8_U16);
    let div_lo = vmovl_u16(vget_low_u16(div8));
    let div_hi = vmovl_high_u16(div8);

    let af0_8 = mem::load_u16x8(&ALT_FACT0_U16);
    let af0 = vmovl_u16(vget_low_u16(af0_8));
    let af1 = vmovl_high_u16(af0_8);
    let af2 = vmovl_u16(mem::load_u16x4(&ALT_FACT1_U16));

    let c0 = cost_diag_neon(d0_lo, d0_hi, div_lo, div_hi);
    let c1 = cost_alt_neon(a0_lo, a0_hi, af0, af1, af2);
    let c2 = cost_hv_neon(v_hv0);
    let c3 = cost_alt_neon(a1_lo, a1_hi, af0, af1, af2);
    let c4 = cost_diag_neon(d1_lo, d1_hi, div_lo, div_hi);
    let c5 = cost_alt_neon(a2_lo, a2_hi, af0, af1, af2);
    let c6 = cost_hv_neon(v_hv1);
    let c7 = cost_alt_neon(a3_lo, a3_hi, af0, af1, af2);
    let cost = [c0, c1, c2, c3, c4, c5, c6, c7];

    let mut best_dir = 0usize;
    let mut best_cost = c0;
    for (n, &c) in cost.iter().enumerate().skip(1) {
        if c > best_cost {
            best_cost = c;
            best_dir = n;
        }
    }

    CdefDirResult {
        dir: best_dir as u8,
        var: best_cost.wrapping_sub(cost[(best_dir ^ 4) & 7]) >> 10,
    }
}

/// Çağıran (`find_dir_8bpc_neon`) `img.len() ≥ 7·stride + 8` denetledi: satırlar doğrudan
/// yüklenir. Sınır denetimleri alınmayan (soğuk) panik dallarıdır; önceki sıfır yedekli
/// yüklemede geçerli yol her satırda alınan dal oluyordu.
#[target_feature(enable = "neon")]
fn cdef_find_dir_8bpc_neon(img: &[u8], stride: usize) -> CdefDirResult {
    let v_128 = vdup_n_u8(128);
    let mut rows = [vdupq_n_s16(0); 8];
    for (r, row) in rows.iter_mut().enumerate() {
        let src8 = mem::chunk::<u8, 8>(img, r * stride);
        *row = vreinterpretq_s16_u16(vsubl_u8(mem::load_u8x8(src8), v_128));
    }
    compute_dir_from_rows_neon::<8>(&rows)
}

macro_rules! cdef_constrain_i16x8 {
    ($p:expr, $px:expr, $v_thresh:expr, $neg_shift:expr) => {{
        let p_v = $p;
        let px_v = $px;
        let adiff = core::arch::aarch64::vabdq_u16(
            core::arch::aarch64::vreinterpretq_u16_s16(p_v),
            core::arch::aarch64::vreinterpretq_u16_s16(px_v),
        );
        let shifted = core::arch::aarch64::vshlq_u16(adiff, $neg_shift);
        let clip = core::arch::aarch64::vreinterpretq_s16_u16(core::arch::aarch64::vqsubq_u16(
            $v_thresh, shifted,
        ));
        let diff = core::arch::aarch64::vqsubq_s16(p_v, px_v);
        core::arch::aarch64::vmaxq_s16(
            core::arch::aarch64::vminq_s16(diff, clip),
            core::arch::aarch64::vnegq_s16(clip),
        )
    }};
}

macro_rules! cdef_load_tmp_w8 {
    ($tmp:expr, $idx_expr:expr) => {{
        let idx = (($idx_expr) as usize) & 127;
        $crate::dsp::arm::mem::load_i16x8($crate::dsp::arm::mem::chunk::<i16, 8>($tmp, idx))
    }};
}

macro_rules! cdef_load_tmp_w4_2rows {
    ($tmp:expr, $idx_expr:expr) => {{
        let idx0 = (($idx_expr) as usize) & 127;
        let idx1 = (idx0 + $crate::dsp::arm::cdef::PAD_STRIDE_4) & 127;
        core::arch::aarch64::vcombine_s16(
            $crate::dsp::arm::mem::load_i16x4($crate::dsp::arm::mem::chunk::<i16, 4>($tmp, idx0)),
            $crate::dsp::arm::mem::load_i16x4($crate::dsp::arm::mem::chunk::<i16, 4>($tmp, idx1)),
        )
    }};
}

macro_rules! cdef_filter_core_8lanes {
    (
        $load_mac:ident,
        $pri:expr,
        $sec:expr,
        $tmp:expr,
        $base:expr,
        $d_pri:expr,
        $d_sec0:expr,
        $d_sec1:expr,
        $v_pri_thresh:expr,
        $v_sec_thresh:expr,
        $pri_neg_shift:expr,
        $sec_neg_shift:expr,
        $pri_tap0:expr,
        $pri_tap1:expr
    ) => {{
        use core::arch::aarch64::{
            vaddq_s16, vcltzq_s16, vdupq_n_s16, vmaxq_s16, vminq_s16, vminq_u16, vmulq_n_s16,
            vreinterpretq_s16_u16, vreinterpretq_u16_s16, vrshrq_n_s16,
        };
        let px = $load_mac!($tmp, $base);
        // Yuvarlama `srshr #4` olarak kalır: toplamayla tek `srsra` komutuna birleşir. Sabiti
        // (`+ 8`) toplamın başlangıcına katıp `sshr` kullanmak (ARM6 S4c deseni) burada
        // ölçüldü ve reddedildi: işaret maskesi `cmlt #0` yerine yazmaçla karşılaştırmaya
        // döner, 8 bpc 8x8 pri kenarlı yolda +%5 cyc.
        let mut sum = vdupq_n_s16(0);
        let mut min_u = vreinterpretq_u16_s16(px);
        let mut max_s = px;

        if $pri {
            let p0_0 = $load_mac!($tmp, $base + $d_pri[0]);
            let p1_0 = $load_mac!($tmp, $base - $d_pri[0]);
            let c0_0 = cdef_constrain_i16x8!(p0_0, px, $v_pri_thresh, $pri_neg_shift);
            let c1_0 = cdef_constrain_i16x8!(p1_0, px, $v_pri_thresh, $pri_neg_shift);
            sum = vaddq_s16(sum, vmulq_n_s16(vaddq_s16(c0_0, c1_0), $pri_tap0));

            let p0_1 = $load_mac!($tmp, $base + $d_pri[1]);
            let p1_1 = $load_mac!($tmp, $base - $d_pri[1]);
            let c0_1 = cdef_constrain_i16x8!(p0_1, px, $v_pri_thresh, $pri_neg_shift);
            let c1_1 = cdef_constrain_i16x8!(p1_1, px, $v_pri_thresh, $pri_neg_shift);
            sum = vaddq_s16(sum, vmulq_n_s16(vaddq_s16(c0_1, c1_1), $pri_tap1));

            if $sec {
                min_u = vminq_u16(
                    min_u,
                    vminq_u16(
                        vminq_u16(vreinterpretq_u16_s16(p0_0), vreinterpretq_u16_s16(p1_0)),
                        vminq_u16(vreinterpretq_u16_s16(p0_1), vreinterpretq_u16_s16(p1_1)),
                    ),
                );
                max_s = vmaxq_s16(
                    max_s,
                    vmaxq_s16(vmaxq_s16(p0_0, p1_0), vmaxq_s16(p0_1, p1_1)),
                );
            }
        }

        if $sec {
            for k in 0..2usize {
                let off2 = $d_sec0[k & 1];
                let off3 = $d_sec1[k & 1];
                let s0 = $load_mac!($tmp, $base + off2);
                let s1 = $load_mac!($tmp, $base - off2);
                let s2 = $load_mac!($tmp, $base + off3);
                let s3 = $load_mac!($tmp, $base - off3);
                let cs0 = cdef_constrain_i16x8!(s0, px, $v_sec_thresh, $sec_neg_shift);
                let cs1 = cdef_constrain_i16x8!(s1, px, $v_sec_thresh, $sec_neg_shift);
                let cs2 = cdef_constrain_i16x8!(s2, px, $v_sec_thresh, $sec_neg_shift);
                let cs3 = cdef_constrain_i16x8!(s3, px, $v_sec_thresh, $sec_neg_shift);
                let cs_tot = vaddq_s16(vaddq_s16(cs0, cs1), vaddq_s16(cs2, cs3));
                if k == 0 {
                    sum = vaddq_s16(sum, vaddq_s16(cs_tot, cs_tot));
                } else {
                    sum = vaddq_s16(sum, cs_tot);
                }
                if $pri {
                    let u01 = vminq_u16(vreinterpretq_u16_s16(s0), vreinterpretq_u16_s16(s1));
                    let u23 = vminq_u16(vreinterpretq_u16_s16(s2), vreinterpretq_u16_s16(s3));
                    min_u = vminq_u16(min_u, vminq_u16(u01, u23));
                    max_s = vmaxq_s16(max_s, vmaxq_s16(vmaxq_s16(s0, s1), vmaxq_s16(s2, s3)));
                }
            }
        }

        let neg = vreinterpretq_s16_u16(vcltzq_s16(sum));
        let mut out = vaddq_s16(px, vrshrq_n_s16::<4>(vaddq_s16(sum, neg)));
        if $pri && $sec {
            out = vminq_s16(vmaxq_s16(out, vreinterpretq_s16_u16(min_u)), max_s);
        }
        out
    }};
}

pub(crate) use {
    cdef_constrain_i16x8, cdef_filter_core_8lanes, cdef_load_tmp_w4_2rows, cdef_load_tmp_w8,
};

#[inline]
#[target_feature(enable = "neon")]
fn copy_row8_8bpc(tmp: &mut Tmp8, t_idx: usize, src: &[u8], off: usize) {
    if let Some(s8) = src.get(off..).and_then(|s| s.first_chunk::<8>())
        && let Some(d8) = tmp.get_mut(t_idx..).and_then(|d| d.first_chunk_mut::<8>())
    {
        store_i16x8(d8, vreinterpretq_s16_u16(vmovl_u8(mem::load_u8x8(s8))));
    }
}

#[inline]
#[target_feature(enable = "neon")]
fn copy_row4_8bpc(tmp: &mut Tmp4, t_idx: usize, src: &[u8], off: usize) {
    if let Some(s4) = src.get(off..).and_then(|s| s.first_chunk::<4>())
        && let Some(d4) = tmp.get_mut(t_idx..).and_then(|d| d.first_chunk_mut::<4>())
    {
        d4[0] = i16::from(s4[0]);
        d4[1] = i16::from(s4[1]);
        d4[2] = i16::from(s4[2]);
        d4[3] = i16::from(s4[3]);
    }
}

#[target_feature(enable = "neon")]
fn pad_w8_8bpc_into_tmp<const H: usize>(
    tmp: &mut Tmp8,
    dst: &[u8],
    stride: usize,
    left: &[u8],
    top: &[u8],
    bottom: &[u8],
    edges: CdefEdgeFlags,
) {
    if edges == CdefEdgeFlags::ALL {
        for row in 0..2usize {
            let t_base = (PAD_BASE + (-2isize + row as isize) * PAD_STRIDE as isize) as usize;
            let row_base = row * stride;
            if let Some(s12) = top.get(row_base..).and_then(|s| s.first_chunk::<12>())
                && let Some((s8, s_rest)) = s12.split_first_chunk::<8>()
                && let Some(s4) = s_rest.first_chunk::<4>()
                && let Some(d12) = tmp
                    .get_mut(t_base - 2..)
                    .and_then(|d| d.first_chunk_mut::<12>())
                && let Some((d8, d_rest)) = d12.split_first_chunk_mut::<8>()
                && let Some(d4) = d_rest.first_chunk_mut::<4>()
            {
                store_i16x8(d8, vreinterpretq_s16_u16(vmovl_u8(mem::load_u8x8(s8))));
                d4[0] = i16::from(s4[0]);
                d4[1] = i16::from(s4[1]);
                d4[2] = i16::from(s4[2]);
                d4[3] = i16::from(s4[3]);
            }
        }
        for y in 0..H {
            let t_base = PAD_BASE as usize + y * PAD_STRIDE;
            let l_base = y * 2;
            if let Some(s2) = left.get(l_base..).and_then(|s| s.first_chunk::<2>())
                && let Some(d2) = tmp
                    .get_mut(t_base - 2..)
                    .and_then(|d| d.first_chunk_mut::<2>())
            {
                d2[0] = i16::from(s2[0]);
                d2[1] = i16::from(s2[1]);
            }
            let d_base = y * stride;
            if let Some(s10) = dst.get(d_base..).and_then(|s| s.first_chunk::<10>())
                && let Some((s8, s_rest)) = s10.split_first_chunk::<8>()
                && let Some(s2) = s_rest.first_chunk::<2>()
                && let Some(d10) = tmp
                    .get_mut(t_base..)
                    .and_then(|d| d.first_chunk_mut::<10>())
                && let Some((d8, d_rest)) = d10.split_first_chunk_mut::<8>()
                && let Some(d2) = d_rest.first_chunk_mut::<2>()
            {
                store_i16x8(d8, vreinterpretq_s16_u16(vmovl_u8(mem::load_u8x8(s8))));
                d2[0] = i16::from(s2[0]);
                d2[1] = i16::from(s2[1]);
            }
        }
        for row in 0..2usize {
            let t_base = PAD_BASE as usize + (H + row) * PAD_STRIDE;
            let row_base = row * stride;
            if let Some(s12) = bottom.get(row_base..).and_then(|s| s.first_chunk::<12>())
                && let Some((s8, s_rest)) = s12.split_first_chunk::<8>()
                && let Some(s4) = s_rest.first_chunk::<4>()
                && let Some(d12) = tmp
                    .get_mut(t_base - 2..)
                    .and_then(|d| d.first_chunk_mut::<12>())
                && let Some((d8, d_rest)) = d12.split_first_chunk_mut::<8>()
                && let Some(d4) = d_rest.first_chunk_mut::<4>()
            {
                store_i16x8(d8, vreinterpretq_s16_u16(vmovl_u8(mem::load_u8x8(s8))));
                d4[0] = i16::from(s4[0]);
                d4[1] = i16::from(s4[1]);
                d4[2] = i16::from(s4[2]);
                d4[3] = i16::from(s4[3]);
            }
        }
        return;
    }

    let has_left = edges.contains(CdefEdgeFlags::HAVE_LEFT);
    let has_right = edges.contains(CdefEdgeFlags::HAVE_RIGHT);
    let has_top = edges.contains(CdefEdgeFlags::HAVE_TOP);
    let has_bottom = edges.contains(CdefEdgeFlags::HAVE_BOTTOM);

    if has_top {
        for row in 0..2usize {
            let t_base = (PAD_BASE + (-2isize + row as isize) * PAD_STRIDE as isize) as usize;
            let row_base = row * stride;
            if has_left
                && let Some(s2) = top.get(row_base..).and_then(|s| s.first_chunk::<2>())
                && let Some(d2) = tmp
                    .get_mut(t_base - 2..)
                    .and_then(|d| d.first_chunk_mut::<2>())
            {
                d2[0] = i16::from(s2[0]);
                d2[1] = i16::from(s2[1]);
            }
            copy_row8_8bpc(tmp, t_base, top, row_base + 2);
            if has_right
                && let Some(s2) = top.get(row_base + 10..).and_then(|s| s.first_chunk::<2>())
                && let Some(d2) = tmp
                    .get_mut(t_base + 8..)
                    .and_then(|d| d.first_chunk_mut::<2>())
            {
                d2[0] = i16::from(s2[0]);
                d2[1] = i16::from(s2[1]);
            }
        }
    }
    if has_left {
        for y in 0..H {
            let t_base = PAD_BASE as usize + y * PAD_STRIDE;
            let l_base = y * 2;
            if let Some(s2) = left.get(l_base..).and_then(|s| s.first_chunk::<2>())
                && let Some(d2) = tmp
                    .get_mut(t_base - 2..)
                    .and_then(|d| d.first_chunk_mut::<2>())
            {
                d2[0] = i16::from(s2[0]);
                d2[1] = i16::from(s2[1]);
            }
        }
    }
    for y in 0..H {
        let t_base = PAD_BASE as usize + y * PAD_STRIDE;
        let d_base = y * stride;
        copy_row8_8bpc(tmp, t_base, dst, d_base);
        if has_right
            && let Some(s2) = dst.get(d_base + 8..).and_then(|s| s.first_chunk::<2>())
            && let Some(d2) = tmp
                .get_mut(t_base + 8..)
                .and_then(|d| d.first_chunk_mut::<2>())
        {
            d2[0] = i16::from(s2[0]);
            d2[1] = i16::from(s2[1]);
        }
    }
    if has_bottom {
        for row in 0..2usize {
            let t_base = PAD_BASE as usize + (H + row) * PAD_STRIDE;
            let row_base = row * stride;
            if has_left
                && let Some(s2) = bottom.get(row_base..).and_then(|s| s.first_chunk::<2>())
                && let Some(d2) = tmp
                    .get_mut(t_base - 2..)
                    .and_then(|d| d.first_chunk_mut::<2>())
            {
                d2[0] = i16::from(s2[0]);
                d2[1] = i16::from(s2[1]);
            }
            copy_row8_8bpc(tmp, t_base, bottom, row_base + 2);
            if has_right
                && let Some(s2) = bottom
                    .get(row_base + 10..)
                    .and_then(|s| s.first_chunk::<2>())
                && let Some(d2) = tmp
                    .get_mut(t_base + 8..)
                    .and_then(|d| d.first_chunk_mut::<2>())
            {
                d2[0] = i16::from(s2[0]);
                d2[1] = i16::from(s2[1]);
            }
        }
    }
}

#[target_feature(enable = "neon")]
fn pad_w4_8bpc_into_tmp<const H: usize>(
    tmp: &mut Tmp4,
    dst: &[u8],
    stride: usize,
    left: &[u8],
    top: &[u8],
    bottom: &[u8],
    edges: CdefEdgeFlags,
) {
    if edges == CdefEdgeFlags::ALL {
        for row in 0..2usize {
            let t_base = (PAD_BASE_4 + (-2isize + row as isize) * PAD_STRIDE_4 as isize) as usize;
            let row_base = row * stride;
            if let Some(s8) = top.get(row_base..).and_then(|s| s.first_chunk::<8>())
                && let Some(d8) = tmp
                    .get_mut(t_base - 2..)
                    .and_then(|d| d.first_chunk_mut::<8>())
            {
                store_i16x8(d8, vreinterpretq_s16_u16(vmovl_u8(mem::load_u8x8(s8))));
            }
        }
        for y in 0..H {
            let t_base = PAD_BASE_4 as usize + y * PAD_STRIDE_4;
            let l_base = y * 2;
            if let Some(s2) = left.get(l_base..).and_then(|s| s.first_chunk::<2>())
                && let Some(d2) = tmp
                    .get_mut(t_base - 2..)
                    .and_then(|d| d.first_chunk_mut::<2>())
            {
                d2[0] = i16::from(s2[0]);
                d2[1] = i16::from(s2[1]);
            }
            let d_base = y * stride;
            if let Some(s6) = dst.get(d_base..).and_then(|s| s.first_chunk::<6>())
                && let Some(d6) = tmp.get_mut(t_base..).and_then(|d| d.first_chunk_mut::<6>())
            {
                d6[0] = i16::from(s6[0]);
                d6[1] = i16::from(s6[1]);
                d6[2] = i16::from(s6[2]);
                d6[3] = i16::from(s6[3]);
                d6[4] = i16::from(s6[4]);
                d6[5] = i16::from(s6[5]);
            }
        }
        for row in 0..2usize {
            let t_base = PAD_BASE_4 as usize + (H + row) * PAD_STRIDE_4;
            let row_base = row * stride;
            if let Some(s8) = bottom.get(row_base..).and_then(|s| s.first_chunk::<8>())
                && let Some(d8) = tmp
                    .get_mut(t_base - 2..)
                    .and_then(|d| d.first_chunk_mut::<8>())
            {
                store_i16x8(d8, vreinterpretq_s16_u16(vmovl_u8(mem::load_u8x8(s8))));
            }
        }
        return;
    }

    let has_left = edges.contains(CdefEdgeFlags::HAVE_LEFT);
    let has_right = edges.contains(CdefEdgeFlags::HAVE_RIGHT);
    let has_top = edges.contains(CdefEdgeFlags::HAVE_TOP);
    let has_bottom = edges.contains(CdefEdgeFlags::HAVE_BOTTOM);

    if has_top {
        for row in 0..2usize {
            let t_base = (PAD_BASE_4 + (-2isize + row as isize) * PAD_STRIDE_4 as isize) as usize;
            let row_base = row * stride;
            if has_left
                && let Some(s2) = top.get(row_base..).and_then(|s| s.first_chunk::<2>())
                && let Some(d2) = tmp
                    .get_mut(t_base - 2..)
                    .and_then(|d| d.first_chunk_mut::<2>())
            {
                d2[0] = i16::from(s2[0]);
                d2[1] = i16::from(s2[1]);
            }
            copy_row4_8bpc(tmp, t_base, top, row_base + 2);
            if has_right
                && let Some(s2) = top.get(row_base + 6..).and_then(|s| s.first_chunk::<2>())
                && let Some(d2) = tmp
                    .get_mut(t_base + 4..)
                    .and_then(|d| d.first_chunk_mut::<2>())
            {
                d2[0] = i16::from(s2[0]);
                d2[1] = i16::from(s2[1]);
            }
        }
    }
    if has_left {
        for y in 0..H {
            let t_base = PAD_BASE_4 as usize + y * PAD_STRIDE_4;
            let l_base = y * 2;
            if let Some(s2) = left.get(l_base..).and_then(|s| s.first_chunk::<2>())
                && let Some(d2) = tmp
                    .get_mut(t_base - 2..)
                    .and_then(|d| d.first_chunk_mut::<2>())
            {
                d2[0] = i16::from(s2[0]);
                d2[1] = i16::from(s2[1]);
            }
        }
    }
    for y in 0..H {
        let t_base = PAD_BASE_4 as usize + y * PAD_STRIDE_4;
        let d_base = y * stride;
        copy_row4_8bpc(tmp, t_base, dst, d_base);
        if has_right
            && let Some(s2) = dst.get(d_base + 4..).and_then(|s| s.first_chunk::<2>())
            && let Some(d2) = tmp
                .get_mut(t_base + 4..)
                .and_then(|d| d.first_chunk_mut::<2>())
        {
            d2[0] = i16::from(s2[0]);
            d2[1] = i16::from(s2[1]);
        }
    }
    if has_bottom {
        for row in 0..2usize {
            let t_base = PAD_BASE_4 as usize + (H + row) * PAD_STRIDE_4;
            let row_base = row * stride;
            if has_left
                && let Some(s2) = bottom.get(row_base..).and_then(|s| s.first_chunk::<2>())
                && let Some(d2) = tmp
                    .get_mut(t_base - 2..)
                    .and_then(|d| d.first_chunk_mut::<2>())
            {
                d2[0] = i16::from(s2[0]);
                d2[1] = i16::from(s2[1]);
            }
            copy_row4_8bpc(tmp, t_base, bottom, row_base + 2);
            if has_right
                && let Some(s2) = bottom
                    .get(row_base + 6..)
                    .and_then(|s| s.first_chunk::<2>())
                && let Some(d2) = tmp
                    .get_mut(t_base + 4..)
                    .and_then(|d| d.first_chunk_mut::<2>())
            {
                d2[0] = i16::from(s2[0]);
                d2[1] = i16::from(s2[1]);
            }
        }
    }
}

#[target_feature(enable = "neon")]
#[allow(clippy::too_many_arguments)]
fn run_w8_8bpc_loop<const H: usize, const PRI: bool, const SEC: bool>(
    dst: &mut [u8],
    stride: usize,
    tmp: &Tmp8,
    dir: usize,
    v_pri_thresh: uint16x8_t,
    v_sec_thresh: uint16x8_t,
    pri_neg_shift: int16x8_t,
    sec_neg_shift: int16x8_t,
    pri_tap0: i16,
    pri_tap1: i16,
) {
    let d_pri = &CDEF_DIRECTIONS_16[(dir & 7) + 2];
    let d_sec0 = &CDEF_DIRECTIONS_16[(dir & 7) + 4];
    let d_sec1 = &CDEF_DIRECTIONS_16[dir & 7];
    for y in 0..H {
        // Satır penceresi: `y·16 + 136 ≤ 256` (`y < H ≤ 8`); merkez pencere içinde `PAD_BASE`.
        let w = mem::chunk::<i16, T8_SATIR_PENCERE>(tmp, y * PAD_STRIDE);
        let out8 = cdef_filter_core_8lanes!(
            cdef_load_tmp_w8,
            PRI,
            SEC,
            w,
            PAD_BASE,
            d_pri,
            d_sec0,
            d_sec1,
            v_pri_thresh,
            v_sec_thresh,
            pri_neg_shift,
            sec_neg_shift,
            pri_tap0,
            pri_tap1
        );
        let u8_vec = vmovn_u16(vreinterpretq_u16_s16(out8));
        if let Some(dst8) = dst
            .get_mut(y * stride..)
            .and_then(|s| s.first_chunk_mut::<8>())
        {
            mem::store_u8x8(dst8, u8_vec);
        }
    }
}

#[target_feature(enable = "neon")]
#[allow(clippy::too_many_arguments)]
fn run_w4_8bpc_loop<const H: usize, const PRI: bool, const SEC: bool>(
    dst: &mut [u8],
    stride: usize,
    tmp: &Tmp4,
    dir: usize,
    v_pri_thresh: uint16x8_t,
    v_sec_thresh: uint16x8_t,
    pri_neg_shift: int16x8_t,
    sec_neg_shift: int16x8_t,
    pri_tap0: i16,
    pri_tap1: i16,
) {
    let d_pri = &CDEF_DIRECTIONS_8[(dir & 7) + 2];
    let d_sec0 = &CDEF_DIRECTIONS_8[(dir & 7) + 4];
    let d_sec1 = &CDEF_DIRECTIONS_8[dir & 7];
    let mut y = 0usize;
    while y < H {
        let base_y = PAD_BASE_4 + (y as isize) * (PAD_STRIDE_4 as isize);
        let out8 = cdef_filter_core_8lanes!(
            cdef_load_tmp_w4_2rows,
            PRI,
            SEC,
            tmp,
            base_y,
            d_pri,
            d_sec0,
            d_sec1,
            v_pri_thresh,
            v_sec_thresh,
            pri_neg_shift,
            sec_neg_shift,
            pri_tap0,
            pri_tap1
        );
        let u8_vec = vmovn_u16(vreinterpretq_u16_s16(out8));
        let packed64 = vget_lane_u64::<0>(vreinterpret_u64_u8(u8_vec));
        if let Some(dst4) = dst
            .get_mut(y * stride..)
            .and_then(|s| s.first_chunk_mut::<4>())
        {
            *dst4 = (packed64 as u32).to_le_bytes();
        }
        if let Some(dst4) = dst
            .get_mut((y + 1) * stride..)
            .and_then(|s| s.first_chunk_mut::<4>())
        {
            *dst4 = ((packed64 >> 32) as u32).to_le_bytes();
        }
        y += 2;
    }
}

/// Tam kenarlı (`edges == ALL`) 8 bpc yolunun ara tampon adımı (`W = 8`): dav1d
/// `cdef_padding8_edged_8bpc` düzeni, 12 satır × 16 bayt (sütun 0 = `x − 2`).
const T8_ADIM: usize = 16;
/// Merkez pikselin (`y = 0`, `x = 0`) tampondaki yeri; yön kaydırmaları `|o| ≤ 2·16 + 2 = 34`.
const T8_MERKEZ: isize = 2 * T8_ADIM as isize + 2;
/// Kaydırma başına pencere: satır çiftleri `16·y` (`y ∈ {0, 2, 4, 6}`) + `16` + 8 bayt ≤ 120.
/// Pencere çağrı başına bir kez sınır denetimiyle alınır (`34 + o ∈ [0, 68]`, `68 + 120 ≤ 192`);
/// döngüdeki dizinler sabit sınırlı olduğundan yüklemelerde dal kalmaz.
const T8_PENCERE: usize = 6 * T8_ADIM + T8_ADIM + 8;

/// 12 baytlık satırı (8 + 4) 16 kulvarlı vektöre alır; üst 4 bayt sıfır (okunmaz).
#[inline]
#[target_feature(enable = "neon")]
fn t8_satir12(s: &[u8], at: usize) -> uint8x16_t {
    let (lo, hi) = mem::chunk::<u8, 12>(s, at)
        .split_first_chunk::<8>()
        .expect("8 + 4");
    let hi: &[u8; 4] = hi.first_chunk().expect("4");
    vcombine_u8(
        mem::load_u8x8(lo),
        vcreate_u8(u64::from(u32::from_le_bytes(*hi))),
    )
}

/// Satır çifti (`b`, `b + 16`) 8'er bayt → tek `u8x16` (dav1d `load_px_8`, `w = 8`).
#[inline]
#[target_feature(enable = "neon")]
fn t8_cift(w: &[u8; T8_PENCERE], i: usize) -> uint8x16_t {
    vcombine_u8(
        mem::load_u8x8(mem::chunk::<u8, 8>(w, i)),
        mem::load_u8x8(mem::chunk::<u8, 8>(w, i + T8_ADIM)),
    )
}

/// `acc += tap · constrain(p − px)`, u8 kulvarlarda (dav1d `handle_pixel_8`): fark
/// `|p − px| ≤ 255`, kırpma `max(0, esik − (|p − px| >> kay))`, işaret `px > p` maskesiyle.
#[inline]
#[target_feature(enable = "neon")]
fn t8_sinirla(
    px: uint8x16_t,
    p: uint8x16_t,
    esik: uint8x16_t,
    kay: int8x16_t,
    tap: uint8x16_t,
    acc: uint8x16_t,
) -> uint8x16_t {
    let ad = vabdq_u8(px, p);
    let m = vminq_u8(vqsubq_u8(esik, vshlq_u8(ad, kay)), ad);
    let c = vbslq_u8(
        vcgtq_u8(px, p),
        vreinterpretq_u8_s8(vnegq_s8(vreinterpretq_s8_u8(m))),
        m,
    );
    vmlaq_u8(acc, c, tap)
}

/// Yön çiftinin (`±d[0]`, `±d[1]`) `N` baytlık pencereleri; `merkez + o` sınır denetimi
/// burada (çağrı başına bir kez) yapılır.
#[inline(always)]
fn t_pencereler<'a, const N: usize>(
    t: &'a [u8],
    merkez: isize,
    d: &[isize; 2],
) -> [[&'a [u8; N]; 2]; 2] {
    let pen = |o: isize| mem::chunk::<u8, N>(t, (merkez + o) as usize);
    [[pen(d[0]), pen(-d[0])], [pen(d[1]), pen(-d[1])]]
}

/// Süzgeç adımı (dav1d `filter_func_8` gövdesi): `px` ve yön komşuları (`p[k][±]`,
/// `s0[k][±]`, `s1[k][±]`) yüklenmiş olarak verilir; sonuç [0, 255] u8 kulvarları.
#[allow(clippy::too_many_arguments)]
#[inline]
#[target_feature(enable = "neon")]
fn t8_cekirdek<const PRI: bool, const SEC: bool>(
    px: uint8x16_t,
    p: [[uint8x16_t; 2]; 2],
    s0: [[uint8x16_t; 2]; 2],
    s1: [[uint8x16_t; 2]; 2],
    pri_taps: [uint8x16_t; 2],
    pri_esik: uint8x16_t,
    pri_kay: int8x16_t,
    sec_esik: uint8x16_t,
    sec_kay: int8x16_t,
) -> uint8x16_t {
    let sec_taps = [vdupq_n_u8(2), vdupq_n_u8(1)];
    let mut a1 = vdupq_n_u8(255);
    let mut a2 = vdupq_n_u8(0);
    let mut mn = px;
    let mut mx = px;
    for k in 0..2 {
        if PRI {
            let [p0, p1] = p[k];
            if SEC {
                mn = vminq_u8(vminq_u8(mn, p0), p1);
                mx = vmaxq_u8(vmaxq_u8(mx, p0), p1);
            }
            a1 = t8_sinirla(px, p0, pri_esik, pri_kay, pri_taps[k], a1);
            a2 = t8_sinirla(px, p1, pri_esik, pri_kay, pri_taps[k], a2);
        }
        if SEC {
            let [q0, q1] = s0[k];
            let [q2, q3] = s1[k];
            if PRI {
                mn = vminq_u8(vminq_u8(vminq_u8(mn, q0), vminq_u8(q1, q2)), q3);
                mx = vmaxq_u8(vmaxq_u8(vmaxq_u8(mx, q0), vmaxq_u8(q1, q2)), q3);
            }
            a1 = t8_sinirla(px, q0, sec_esik, sec_kay, sec_taps[k], a1);
            a2 = t8_sinirla(px, q1, sec_esik, sec_kay, sec_taps[k], a2);
            a1 = t8_sinirla(px, q2, sec_esik, sec_kay, sec_taps[k], a1);
            a2 = t8_sinirla(px, q3, sec_esik, sec_kay, sec_taps[k], a2);
        }
    }
    let (s1, s2) = (vreinterpretq_s8_u8(a1), vreinterpretq_s8_u8(a2));
    let yuv = vrhaddq_s8(s1, s2);
    let asg = vhaddq_s8(s1, s2);
    let yarim = vbslq_s8(vcltzq_s8(yuv), asg, yuv);
    let out = vsqaddq_u8(px, vrshrq_n_s8::<3>(yarim));
    if PRI && SEC {
        vmaxq_u8(vminq_u8(out, mx), mn)
    } else {
        out
    }
}

/// Tam kenarlı u8 çekirdeklerinin güç paketi: güçler, kaydırmaları ve yön. Süper blok
/// döngüsü sabit kısmı bir kez kurar, blok başına yalnız yönü (ve luma birincil gücünü)
/// değiştirir. 6 bayt olduğundan çekirdeğe tek değer olarak geçer.
#[derive(Clone, Copy)]
pub(super) struct T8Guc {
    pub(super) pri: u8,
    pub(super) sec: u8,
    pub(super) damping: u8,
    pub(super) dir: u8,
    pri_kay: u8,
    sec_kay: u8,
}

impl T8Guc {
    #[inline(always)]
    pub(super) fn yeni(pri: u8, sec: u8, damping: u8) -> Self {
        Self {
            pri,
            sec,
            damping,
            dir: 0,
            pri_kay: Self::kaydirma(pri, damping),
            sec_kay: Self::kaydirma(sec, damping),
        }
    }

    /// Yalnız birincil gücü (ve kaydırmasını) değiştirir: luma gücü bloğun varyansına bağlı.
    #[inline(always)]
    pub(super) fn pri_ile(self, pri: u8) -> Self {
        Self {
            pri,
            pri_kay: Self::kaydirma(pri, self.damping),
            ..self
        }
    }

    #[inline(always)]
    pub(super) fn yonlu(self, dir: u8) -> Self {
        Self { dir, ..self }
    }

    /// `damping − ulog2(güç)`, alttan 0'a kırpılmış (`damping ≤ 6` olduğundan üst sınır
    /// gerekmez; `ulog2 = 31 − clz`, `g | 1` ile `ulog2(0) = 0`; kullanılmayan dalın
    /// kaydırması).
    #[inline(always)]
    fn kaydirma(g: u8, damping: u8) -> u8 {
        damping.saturating_sub((31 - (u32::from(g) | 1).leading_zeros()) as u8)
    }
}

/// 8 bpc tam kenarlı 8×8 süzgeç (dav1d `cdef_padding8_edged` + `cdef_filter8_*_edged_8bpc`).
///
/// - Ara tampon u8, satır çifti tek `u8x16`.
/// - Toplam iki u8 akümülatörde: `+o` yanı (`-1` başlangıç) ve `−o` yanı (`0`). Yan başına
///   `|Σ| ≤ 4·15 + 2·15 + 2·(4 + 4) + (4 + 4) = 114`, i8'e sığar.
/// - `srhadd` / `shadd` + işaret seçimi `(sum − (sum < 0)) >> 1`, `srshr #3` ile
///   `(8 + sum − (sum < 0)) >> 4`; `usqadd` ile `px +` (sonuç [0, 255]).
#[target_feature(enable = "neon")]
fn tam8_w8<const PRI: bool, const SEC: bool>(
    dst: &mut [u8],
    stride: usize,
    left: &[u8],
    top: &[u8],
    bottom: &[u8],
    guc: T8Guc,
) {
    let (pri, sec, dir) = (guc.pri, guc.sec, usize::from(guc.dir & 7));
    // Sıfırlamasız yazım: 12 satırın her biri aşağıda 16 baytlık tek `store_u8x16` ile tam
    // üstüne yazılır (satır 0–1 üst, 2–9 sol + dst + sağ, 10–11 alt; sütun 12–15 okunmayan
    // sıfır). İlk değer ölü depo olarak elenir (derlenmiş kodda sıfır deposu yok).
    let mut t = [[0u8; T8_ADIM]; 12];
    for r in 0..2 {
        mem::store_u8x16(&mut t[r], t8_satir12(top, r * stride));
        mem::store_u8x16(&mut t[10 + r], t8_satir12(bottom, r * stride));
    }
    let sol = mem::chunk::<u8, 16>(left, 0);
    for y in 0..8 {
        let l = u16::from_le_bytes([sol[2 * y], sol[2 * y + 1]]);
        let (d8, r2) = mem::chunk::<u8, 10>(dst, y * stride)
            .split_first_chunk::<8>()
            .expect("8 + 2");
        let r2 = u16::from_le_bytes([r2[0], r2[1]]);
        let sag = vcombine_u8(mem::load_u8x8(d8), vcreate_u8(u64::from(r2)));
        mem::store_u8x16(
            &mut t[2 + y],
            vextq_u8::<14>(vreinterpretq_u8_u16(vdupq_n_u16(l)), sag),
        );
    }
    let t = t.as_flattened();
    let w_px = mem::chunk::<u8, T8_PENCERE>(t, T8_MERKEZ as usize);
    let bos = [[w_px; 2]; 2];
    let pw = |d: &[isize; 2]| t_pencereler::<T8_PENCERE>(t, T8_MERKEZ, d);
    let w_p = if PRI {
        pw(&CDEF_DIRECTIONS_16[dir + 2])
    } else {
        bos
    };
    let w_s0 = if SEC {
        pw(&CDEF_DIRECTIONS_16[dir + 4])
    } else {
        bos
    };
    let w_s1 = if SEC {
        pw(&CDEF_DIRECTIONS_16[dir])
    } else {
        bos
    };
    let pri_tap0 = 4 - (pri & 1);
    let pri_taps = [vdupq_n_u8(pri_tap0), vdupq_n_u8((pri_tap0 & 3) | 2)];
    let pri_esik = vdupq_n_u8(pri);
    let sec_esik = vdupq_n_u8(sec);
    let pri_kay = vdupq_n_s8(-(guc.pri_kay as i8));
    let sec_kay = vdupq_n_s8(-(guc.sec_kay as i8));

    for c in 0..4usize {
        let y = 2 * c;
        let i = y * T8_ADIM;
        let yk = |w: [[&[u8; T8_PENCERE]; 2]; 2]| {
            [
                [t8_cift(w[0][0], i), t8_cift(w[0][1], i)],
                [t8_cift(w[1][0], i), t8_cift(w[1][1], i)],
            ]
        };
        let out = t8_cekirdek::<PRI, SEC>(
            t8_cift(w_px, i),
            if PRI {
                yk(w_p)
            } else {
                [[vdupq_n_u8(0); 2]; 2]
            },
            if SEC {
                yk(w_s0)
            } else {
                [[vdupq_n_u8(0); 2]; 2]
            },
            if SEC {
                yk(w_s1)
            } else {
                [[vdupq_n_u8(0); 2]; 2]
            },
            pri_taps,
            pri_esik,
            pri_kay,
            sec_esik,
            sec_kay,
        );
        mem::store_u8x8(mem::chunk_mut::<u8, 8>(dst, y * stride), vget_low_u8(out));
        mem::store_u8x8(
            mem::chunk_mut::<u8, 8>(dst, (y + 1) * stride),
            vget_high_u8(out),
        );
    }
}

/// Tam kenarlı 4×H yolunun satır adımı: dav1d `cdef_padding4_edged_8bpc` düzeni (satır başına
/// 8 bayt, sütun 0 = `x − 2`). Burada satırlar bellek tamponu yerine yazmaçlarda tutulur.
const T4_ADIM: usize = 8;
/// Merkez pikselin 8 satırlık (64 bayt) pencerede yeri; yön kaydırmaları `|o| ≤ 2·8 + 2 = 18`,
/// dizin `18 + o + {0..3, 8..11, 16..19, 24..27} ∈ [0, 63]`.
const T4_MERKEZ: isize = 2 * T4_ADIM as isize + 2;
/// 4 satır × 4 baytlık kulvar dizinleri (`tbl` tabanı).
const T4_TABAN: [u8; 16] = [0, 1, 2, 3, 8, 9, 10, 11, 16, 17, 18, 19, 24, 25, 26, 27];

/// 8 bpc tam kenarlı 4×4 süzgeç (dav1d `cdef_filter4_*_edged_8bpc` hesabı): 8 dolgu satırı
/// (64 bayt) dört yazmaçta tutulur, her komşu tek `tbl` ile alınır; bellek tamponu yoktur.
#[target_feature(enable = "neon")]
fn tam8_w4x4<const PRI: bool, const SEC: bool>(
    dst: &mut [u8],
    stride: usize,
    left: &[u8],
    top: &[u8],
    bottom: &[u8],
    guc: T8Guc,
) {
    const H: usize = 4;
    let (pri, sec, dir) = (guc.pri, guc.sec, usize::from(guc.dir & 7));
    // Satırlar (`H + 4` adet, 8 bayt): 0–1 üst, 2..H+2 sol + dst + sağ, H+2.. alt. dst
    // satırı dav1d `padding4_edged` gibi 4 + 2 bayt okunur (önceki 4 baytlık `dst`
    // depolarıyla hizalı; depodan yüklemeye aktarım bozulmaz).
    // Sol iki sütun (`H` satır × 2 bayt = 8 bayt) tek yüklemede.
    let sol = u64::from_le_bytes(*mem::chunk::<u8, { 2 * H }>(left, 0));
    let satir = |s: &[u8], at: usize| u64::from_le_bytes(*mem::chunk::<u8, 8>(s, at));
    let orta = |y: usize| t4_orta(dst, stride, sol, y);
    let cift = |a: u64, b: u64| vcombine_u8(vcreate_u8(a), vcreate_u8(b));
    // 8 satır = 64 bayt = 4 yazmaç (`tbl` tablosu): üst, dst 0–1, dst 2–3, alt.
    let tablo = uint8x16x4_t(
        cift(satir(top, 0), satir(top, stride)),
        cift(orta(0), orta(1)),
        cift(orta(2), orta(3)),
        cift(satir(bottom, 0), satir(bottom, stride)),
    );
    let taban = mem::load_u8x16(&T4_TABAN);
    let dizin = |o: isize| vaddq_u8(taban, vdupq_n_u8((T4_MERKEZ + o) as u8));
    let dizinler = |d: &[isize; 2]| [[dizin(d[0]), dizin(-d[0])], [dizin(d[1]), dizin(-d[1])]];
    let bos = [[taban; 2]; 2];
    let i_px = dizin(0);
    let i_p = if PRI {
        dizinler(&CDEF_DIRECTIONS_8[dir + 2])
    } else {
        bos
    };
    let i_s0 = if SEC {
        dizinler(&CDEF_DIRECTIONS_8[dir + 4])
    } else {
        bos
    };
    let i_s1 = if SEC {
        dizinler(&CDEF_DIRECTIONS_8[dir])
    } else {
        bos
    };
    let pri_tap0 = 4 - (pri & 1);
    let pri_taps = [vdupq_n_u8(pri_tap0), vdupq_n_u8((pri_tap0 & 3) | 2)];
    let pri_esik = vdupq_n_u8(pri);
    let sec_esik = vdupq_n_u8(sec);
    let pri_kay = vdupq_n_s8(-(guc.pri_kay as i8));
    let sec_kay = vdupq_n_s8(-(guc.sec_kay as i8));

    let o = {
        let al = |i: uint8x16_t| vqtbl4q_u8(tablo, i);
        let yk = |i: [[uint8x16_t; 2]; 2]| [[al(i[0][0]), al(i[0][1])], [al(i[1][0]), al(i[1][1])]];
        vreinterpretq_u32_u8(t8_cekirdek::<PRI, SEC>(
            al(i_px),
            if PRI {
                yk(i_p)
            } else {
                [[vdupq_n_u8(0); 2]; 2]
            },
            if SEC {
                yk(i_s0)
            } else {
                [[vdupq_n_u8(0); 2]; 2]
            },
            if SEC {
                yk(i_s1)
            } else {
                [[vdupq_n_u8(0); 2]; 2]
            },
            pri_taps,
            pri_esik,
            pri_kay,
            sec_esik,
            sec_kay,
        ))
    };
    let sat = |v: u32| v.to_le_bytes();
    *mem::chunk_mut::<u8, 4>(dst, 0) = sat(vgetq_lane_u32::<0>(o));
    *mem::chunk_mut::<u8, 4>(dst, stride) = sat(vgetq_lane_u32::<1>(o));
    *mem::chunk_mut::<u8, 4>(dst, 2 * stride) = sat(vgetq_lane_u32::<2>(o));
    *mem::chunk_mut::<u8, 4>(dst, 3 * stride) = sat(vgetq_lane_u32::<3>(o));
}

/// 4×4 tablosunun orta satırı `y`: sol 2 + `dst` 4 + sağ 2 bayt (küçük uçlu `u64`). Kapanış
/// yerine her zaman satır içi işlev: kapanış satır içine alınmadığında satır başına çağrı ve
/// tablo yazmaçlarının yığına taşması oluşuyordu.
#[inline(always)]
fn t4_orta(dst: &[u8], stride: usize, sol: u64, y: usize) -> u64 {
    let d = u32::from_le_bytes(*mem::chunk::<u8, 4>(dst, y * stride));
    let r = u16::from_le_bytes(*mem::chunk::<u8, 2>(dst, y * stride + 4));
    (sol >> (16 * y)) & 0xffff | u64::from(d) << 16 | u64::from(r) << 48
}

/// 4×8 kaydırma penceresi: iki 4'lü grup (`i ∈ {0, 32}`) × satır başına 4 baytlık şerit
/// (`i + 3·8 + 4 ≤ 60`). Pencere çağrı başına bir kez sınır denetimiyle alınır
/// (`18 + o ∈ [0, 36]`, `36 + 60 = 96 = 12 · 8`); döngüdeki dizinler sabittir.
const T4_PENCERE: usize = 3 * T4_ADIM + 4 + 32;
/// 4×8 tampon satır sayısı (`8 + 4`).
const T4_SATIR: usize = 8 + 4;

/// 4 satırı (adım 8, her satırın ilk 4 baytı) tek `u8x16`'ya alır. Satır başına 4 baytlık
/// şerit yüklemesi, tampona 8 baytlık satır depolarıyla yazılan veriyi tek depodan okur
/// (32 baytlık `ldp q` + `uzp1` birden çok depoyu aştığı için aktarım beklemesine yol açar).
#[inline]
#[target_feature(enable = "neon")]
fn t4_dortlu(w: &[u8; T4_PENCERE], i: usize) -> uint8x16_t {
    let s = |k: usize| u32::from_le_bytes(*mem::chunk::<u8, 4>(w, i + k * T4_ADIM));
    let v = vdupq_n_u32(s(0));
    let v = vsetq_lane_u32::<1>(s(1), v);
    let v = vsetq_lane_u32::<2>(s(2), v);
    vreinterpretq_u8_u32(vsetq_lane_u32::<3>(s(3), v))
}

/// 8 bpc tam kenarlı 4×8 süzgeç (dav1d `cdef_padding4_edged` + `cdef_filter4_*_edged_8bpc`):
/// vektör başına 4 satır, satırlar 8 baytlık bellek tamponunda (4×8\'de 12 satır `tbl` için
/// yazmaç baskısı yaratır).
#[target_feature(enable = "neon")]
fn tam8_w4x8<const PRI: bool, const SEC: bool>(
    dst: &mut [u8],
    stride: usize,
    left: &[u8],
    top: &[u8],
    bottom: &[u8],
    guc: T8Guc,
) {
    const H: usize = 8;
    let (pri, sec, dir) = (guc.pri, guc.sec, usize::from(guc.dir & 7));
    // Satır 0–1 üst, 2..H+2 sol + dst + sağ, H+2..H+4 alt: her satır tek 8 baytlık yazımla
    // tam üstüne yazılır. Sıfır kalanlar: kuyruk satırı ve `H = 4`'te 9–11 (yalnız atılan
    // kulvarlara ya da kullanılmayan pencere sonuna düşer).
    let mut t = [[0u8; T4_ADIM]; T4_SATIR];
    for r in 0..2 {
        t[r] = *mem::chunk::<u8, 8>(top, r * stride);
        t[H + 2 + r] = *mem::chunk::<u8, 8>(bottom, r * stride);
    }
    let sol = &left[..2 * H];
    // dst satırı dav1d `padding4_edged` gibi 4 + 2 bayt okunur (`ldr s` + `ldr h`): önceki
    // 4 baytlık `dst` depolarıyla hizalı kalır (depodan yüklemeye aktarım bozulmaz).
    for y in 0..H {
        let d = u32::from_le_bytes(*mem::chunk::<u8, 4>(dst, y * stride));
        let r = u16::from_le_bytes(*mem::chunk::<u8, 2>(dst, y * stride + 4));
        let l = u16::from_le_bytes([sol[2 * y], sol[2 * y + 1]]);
        t[2 + y] = (u64::from(l) | u64::from(d) << 16 | u64::from(r) << 48).to_le_bytes();
    }
    let t = t.as_flattened();
    let w_px = mem::chunk::<u8, T4_PENCERE>(t, T4_MERKEZ as usize);
    let bos = [[w_px; 2]; 2];
    let pw = |d: &[isize; 2]| t_pencereler::<T4_PENCERE>(t, T4_MERKEZ, d);
    let w_p = if PRI {
        pw(&CDEF_DIRECTIONS_8[dir + 2])
    } else {
        bos
    };
    let w_s0 = if SEC {
        pw(&CDEF_DIRECTIONS_8[dir + 4])
    } else {
        bos
    };
    let w_s1 = if SEC {
        pw(&CDEF_DIRECTIONS_8[dir])
    } else {
        bos
    };
    let pri_tap0 = 4 - (pri & 1);
    let pri_taps = [vdupq_n_u8(pri_tap0), vdupq_n_u8((pri_tap0 & 3) | 2)];
    let pri_esik = vdupq_n_u8(pri);
    let sec_esik = vdupq_n_u8(sec);
    let pri_kay = vdupq_n_s8(-(guc.pri_kay as i8));
    let sec_kay = vdupq_n_s8(-(guc.sec_kay as i8));

    for g in 0..H / 4 {
        let i = 4 * g * T4_ADIM;
        let yk = |w: [[&[u8; T4_PENCERE]; 2]; 2]| {
            [
                [t4_dortlu(w[0][0], i), t4_dortlu(w[0][1], i)],
                [t4_dortlu(w[1][0], i), t4_dortlu(w[1][1], i)],
            ]
        };
        let out = t8_cekirdek::<PRI, SEC>(
            t4_dortlu(w_px, i),
            if PRI {
                yk(w_p)
            } else {
                [[vdupq_n_u8(0); 2]; 2]
            },
            if SEC {
                yk(w_s0)
            } else {
                [[vdupq_n_u8(0); 2]; 2]
            },
            if SEC {
                yk(w_s1)
            } else {
                [[vdupq_n_u8(0); 2]; 2]
            },
            pri_taps,
            pri_esik,
            pri_kay,
            sec_esik,
            sec_kay,
        );
        let o = vreinterpretq_u32_u8(out);
        let y = 4 * g;
        let sat = |v: u32| v.to_le_bytes();
        *mem::chunk_mut::<u8, 4>(dst, y * stride) = sat(vgetq_lane_u32::<0>(o));
        *mem::chunk_mut::<u8, 4>(dst, (y + 1) * stride) = sat(vgetq_lane_u32::<1>(o));
        *mem::chunk_mut::<u8, 4>(dst, (y + 2) * stride) = sat(vgetq_lane_u32::<2>(o));
        *mem::chunk_mut::<u8, 4>(dst, (y + 3) * stride) = sat(vgetq_lane_u32::<3>(o));
    }
}

/// 4×H tam kenarlı yol seçimi: 4×4 `tbl`, 4×8 bellek tamponu.
#[inline]
#[target_feature(enable = "neon")]
fn tam8_w4_sec<const H: usize, const PRI: bool, const SEC: bool>(
    dst: &mut [u8],
    stride: usize,
    left: &[u8],
    top: &[u8],
    bottom: &[u8],
    guc: T8Guc,
) {
    if H == 4 {
        tam8_w4x4::<PRI, SEC>(dst, stride, left, top, bottom, guc);
    } else {
        tam8_w4x8::<PRI, SEC>(dst, stride, left, top, bottom, guc);
    }
}

/// Tam kenarlı 8 bpc u8 yolunun dağıtımı (güç / kaydırma kurulumu + pri / sec dalı).
/// Çağıran `edges == ALL`, `damping ≤ 6`, `dir < 8` ve dilim aralıklarını denetlemiştir.
#[inline]
#[target_feature(enable = "neon")]
pub(super) fn tam8_dagit<const W: usize, const H: usize>(
    dst: &mut [u8],
    stride: usize,
    left: &[u8],
    top: &[u8],
    bottom: &[u8],
    params: CdefFilterParams,
) {
    let guc = T8Guc::yeni(params.pri_strength, params.sec_strength, params.damping);
    tam8_guc::<W, H>(dst, stride, left, top, bottom, guc.yonlu(params.dir));
}

/// [`tam8_dagit`]'in kurulumu hazır biçimi: yalnız pri / sec dalı. Süper blok döngüsü
/// doğrudan buraya girer; koşullar aynıdır.
#[inline]
#[target_feature(enable = "neon")]
pub(super) fn tam8_guc<const W: usize, const H: usize>(
    dst: &mut [u8],
    stride: usize,
    left: &[u8],
    top: &[u8],
    bottom: &[u8],
    guc: T8Guc,
) {
    macro_rules! yol {
        ($pri:literal, $sec:literal) => {
            if W == 8 {
                tam8_w8::<$pri, $sec>(dst, stride, left, top, bottom, guc)
            } else {
                tam8_w4_sec::<H, $pri, $sec>(dst, stride, left, top, bottom, guc)
            }
        };
    }
    match (guc.pri != 0, guc.sec != 0) {
        (true, true) => yol!(true, true),
        (true, false) => yol!(true, false),
        (false, true) => yol!(false, true),
        (false, false) => {}
    }
}

#[target_feature(enable = "neon")]
fn cdef_filter_8bpc_neon<const W: usize, const H: usize>(
    dst: &mut [u8],
    stride: usize,
    left: &[u8],
    top: &[u8],
    bottom: &[u8],
    params: CdefFilterParams,
) {
    let pri_strength = u16::from(params.pri_strength);
    let sec_strength = u16::from(params.sec_strength);
    if pri_strength == 0 && sec_strength == 0 {
        return;
    }

    let dir = usize::from(params.dir & 7);
    let v_pri_thresh = vdupq_n_u16(pri_strength);
    let v_sec_thresh = vdupq_n_u16(sec_strength);
    let pri_tap0 = (4 - ((i32::from(params.pri_strength)) & 1)) as i16;
    let pri_tap1 = (pri_tap0 & 3) | 2;

    let pri_shift = if pri_strength != 0 {
        clamped_shift(i32::from(params.damping) - ulog2(u32::from(params.pri_strength)) as i32)
    } else {
        0
    };
    let sec_shift = if sec_strength != 0 {
        clamped_shift(i32::from(params.damping) - ulog2(u32::from(params.sec_strength)) as i32)
    } else {
        0
    };
    let pri_neg_shift = vdupq_n_s16(-(pri_shift as i16));
    let sec_neg_shift = vdupq_n_s16(-(sec_shift as i16));

    if W == 8 {
        let mut tmp = if params.edges == CdefEdgeFlags::ALL {
            [0i16; TMP8_LEN]
        } else {
            [PAD_FILL_16; TMP8_LEN]
        };
        pad_w8_8bpc_into_tmp::<H>(&mut tmp, dst, stride, left, top, bottom, params.edges);
        match (pri_strength != 0, sec_strength != 0) {
            (true, true) => run_w8_8bpc_loop::<H, true, true>(
                dst,
                stride,
                &tmp,
                dir,
                v_pri_thresh,
                v_sec_thresh,
                pri_neg_shift,
                sec_neg_shift,
                pri_tap0,
                pri_tap1,
            ),
            (true, false) => run_w8_8bpc_loop::<H, true, false>(
                dst,
                stride,
                &tmp,
                dir,
                v_pri_thresh,
                v_sec_thresh,
                pri_neg_shift,
                sec_neg_shift,
                pri_tap0,
                pri_tap1,
            ),
            _ => run_w8_8bpc_loop::<H, false, true>(
                dst,
                stride,
                &tmp,
                dir,
                v_pri_thresh,
                v_sec_thresh,
                pri_neg_shift,
                sec_neg_shift,
                pri_tap0,
                pri_tap1,
            ),
        }
    } else {
        let mut tmp = if params.edges == CdefEdgeFlags::ALL {
            [0i16; TMP4_LEN]
        } else {
            [PAD_FILL_16; TMP4_LEN]
        };
        pad_w4_8bpc_into_tmp::<H>(&mut tmp, dst, stride, left, top, bottom, params.edges);
        match (pri_strength != 0, sec_strength != 0) {
            (true, true) => run_w4_8bpc_loop::<H, true, true>(
                dst,
                stride,
                &tmp,
                dir,
                v_pri_thresh,
                v_sec_thresh,
                pri_neg_shift,
                sec_neg_shift,
                pri_tap0,
                pri_tap1,
            ),
            (true, false) => run_w4_8bpc_loop::<H, true, false>(
                dst,
                stride,
                &tmp,
                dir,
                v_pri_thresh,
                v_sec_thresh,
                pri_neg_shift,
                sec_neg_shift,
                pri_tap0,
                pri_tap1,
            ),
            _ => run_w4_8bpc_loop::<H, false, true>(
                dst,
                stride,
                &tmp,
                dir,
                v_pri_thresh,
                v_sec_thresh,
                pri_neg_shift,
                sec_neg_shift,
                pri_tap0,
                pri_tap1,
            ),
        }
    }
}
