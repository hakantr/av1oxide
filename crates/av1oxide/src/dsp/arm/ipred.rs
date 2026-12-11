//! `aarch64` NEON intra tahmin (`ipred`, `cfl_ac`, `cfl_pred`, `pal_pred`) çekirdekleri
//! (`P54` / `F5d` — `F5-IPRED`, `P58-M4` sıcak döngü iyileştirmesi).
//!
//! Referans: `dav1d` `src/arm/ipred.h` + `src/arm/64/{ipred.S,ipred16.S}` (`99f3354`).
//! Kapsam (`44` `dispatch-matrix.csv` kaydı = `66` yuva @ `8 / 10 / 12` bpc):
//! - `intra_pred[0..13]`: `DC`, `VERT`, `HOR`, `LEFT_DC`, `TOP_DC`, `DC_128`,
//!   `Z1`, `Z2`, `Z3`, `SMOOTH`, `SMOOTH_V`, `SMOOTH_H`, `PAETH`, `FILTER`
//! - `cfl_ac[0..2]`: `4:2:0`, `4:2:2`, `4:4:4`
//! - `cfl_pred[0..3]`: `DC`, `LEFT_DC`, `TOP_DC`, `DC_128`
//! - `pal_pred`

#![forbid(unsafe_code)]
#![allow(clippy::too_many_arguments, clippy::needless_range_loop)]

use core::arch::aarch64::{
    int16x8_t, int32x4_t, uint8x16_t, uint16x4_t, uint16x8_t, vabsq_s32, vaddlvq_u8, vaddlvq_u16,
    vaddq_s32, vaddq_u8, vaddq_u16, vaddvq_s32, vandq_u8, vbslq_s32, vcltq_s32, vcombine_u8,
    vcombine_u16, vdup_n_u8, vdup_n_u16, vdup_n_u32, vdupq_n_s16, vdupq_n_s32, vdupq_n_u8,
    vdupq_n_u16, vdupq_n_u32, vget_high_u8, vget_lane_u32, vget_lane_u64, vget_low_s16,
    vget_low_u8, vget_low_u16, vmaxq_s32, vmaxvq_u8, vminq_s32, vmovl_u8, vmovn_high_u32,
    vmovn_u16, vmovn_u32, vmull_high_s16, vmull_s16, vnegq_s32, vpadalq_s16, vpaddlq_u8,
    vpaddlq_u16, vqtbl1q_u8, vreinterpret_u8_u32, vreinterpret_u16_u8, vreinterpret_u32_u8,
    vreinterpret_u64_u8, vreinterpret_u64_u16, vreinterpretq_s16_u16, vreinterpretq_u8_u16,
    vreinterpretq_u8_u32, vreinterpretq_u16_u8, vreinterpretq_u32_s32, vrshrq_n_s32, vshlq_n_s16,
    vshlq_n_u8, vshrq_n_u8, vsubq_s16, vzip1q_u8,
};

use super::giris::store_i16x8;
use super::mem::{chunk, chunk_mut, load_i16x8, load_u8x8, load_u8x16, store_u8x8, store_u8x16};
use crate::cpu::NeonToken;
use crate::dsp::ipred::{
    AngularPredFn, CflAcFn, CflPredFn, CflPredMode, Edge, IntraPredMode, PalPredFn,
};
use crate::dsp::ipred_tables::FILTER_INTRA_TAPS;

/// `FILTER_INTRA_TAPS` tablosunun 8 çıktı (`yy=0..2 × xx=0..4`) × 7 girdi (`p0..p6`)
/// için NEON dostu `i16` sütun düzeni (derleme zamanında hesaplanır).
pub(super) const FILTER_TAPS_NEON: [[[i16; 8]; 7]; 5] = {
    let mut out = [[[0i16; 8]; 7]; 5];
    let mut fi = 0usize;
    while fi < 5 {
        let taps = &FILTER_INTRA_TAPS[fi];
        let mut idx = 0usize;
        while idx < 8 {
            let slot = idx * 2;
            out[fi][0][idx] = taps[slot] as i16;
            out[fi][1][idx] = taps[slot + 1] as i16;
            out[fi][2][idx] = taps[slot + 16] as i16;
            out[fi][3][idx] = taps[slot + 17] as i16;
            out[fi][4][idx] = taps[slot + 32] as i16;
            out[fi][5][idx] = taps[slot + 33] as i16;
            out[fi][6][idx] = taps[slot + 48] as i16;
            idx += 1;
        }
        fi += 1;
    }
    out
};

/// `intra_pred[mode]` `NeonToken`-kapılı giriş fonksiyonu.
#[must_use]
pub fn intra_pred_fn<const BPC: u32>(_neon: NeonToken, mode: IntraPredMode) -> AngularPredFn {
    match mode {
        IntraPredMode::Dc => super::giris::ipred_angular::<BPC, 0>,
        IntraPredMode::Vert => super::giris::ipred_angular::<BPC, 1>,
        IntraPredMode::Hor => super::giris::ipred_angular::<BPC, 2>,
        IntraPredMode::LeftDc => super::giris::ipred_angular::<BPC, 3>,
        IntraPredMode::TopDc => super::giris::ipred_angular::<BPC, 4>,
        IntraPredMode::Dc128 => super::giris::ipred_angular::<BPC, 5>,
        IntraPredMode::Z1 => super::giris::ipred_angular::<BPC, 6>,
        IntraPredMode::Z2 => super::giris::ipred_angular::<BPC, 7>,
        IntraPredMode::Z3 => super::giris::ipred_angular::<BPC, 8>,
        IntraPredMode::Smooth => super::giris::ipred_angular::<BPC, 9>,
        IntraPredMode::SmoothV => super::giris::ipred_angular::<BPC, 10>,
        IntraPredMode::SmoothH => super::giris::ipred_angular::<BPC, 11>,
        IntraPredMode::Paeth => super::giris::ipred_angular::<BPC, 12>,
        IntraPredMode::Filter => super::giris::ipred_angular::<BPC, 13>,
    }
}

/// `cfl_ac[layout]` `NeonToken`-kapılı giriş fonksiyonu.
#[must_use]
pub fn cfl_ac_fn<const BPC: u32>(_neon: NeonToken, layout: usize) -> Option<CflAcFn> {
    match layout {
        0 => Some(super::giris::ipred_cfl_ac::<BPC, 0>),
        1 => Some(super::giris::ipred_cfl_ac::<BPC, 1>),
        2 => Some(super::giris::ipred_cfl_ac::<BPC, 2>),
        _ => None,
    }
}

/// `cfl_pred[mode]` `NeonToken`-kapılı giriş fonksiyonu.
#[must_use]
pub fn cfl_pred_fn<const BPC: u32>(_neon: NeonToken, mode: CflPredMode) -> CflPredFn {
    match mode {
        CflPredMode::Dc => super::giris::ipred_cfl_pred::<BPC, 0>,
        CflPredMode::LeftDc => super::giris::ipred_cfl_pred::<BPC, 1>,
        CflPredMode::TopDc => super::giris::ipred_cfl_pred::<BPC, 2>,
        CflPredMode::Dc128 => super::giris::ipred_cfl_pred::<BPC, 3>,
    }
}

/// `pal_pred` `NeonToken`-kapılı giriş fonksiyonu.
#[must_use]
pub fn pal_pred_fn<const BPC: u32>(_neon: NeonToken) -> PalPredFn {
    super::giris::ipred_pal_pred::<BPC>
}

#[inline(always)]
const fn bpp_of<const BPC: u32>() -> usize {
    if BPC == 8 { 1 } else { 2 }
}

#[inline(always)]
const fn bd_max_of<const BPC: u32>() -> i32 {
    (1i32 << BPC) - 1
}

#[inline(always)]
fn read_px<const BPC: u32>(buf: &[u8], off: usize) -> i32 {
    if BPC == 8 {
        i32::from(buf[off])
    } else {
        i32::from(u16::from_le_bytes([buf[off], buf[off + 1]]))
    }
}

#[target_feature(enable = "neon")]
#[inline]
fn load_px8_u16<const BPC: u32>(buf: &[u8], byte_off: usize) -> uint16x8_t {
    if BPC == 8 {
        vmovl_u8(load_u8x8(chunk::<u8, 8>(buf, byte_off)))
    } else {
        vreinterpretq_u16_u8(load_u8x16(chunk::<u8, 16>(buf, byte_off)))
    }
}

#[target_feature(enable = "neon")]
#[inline]
fn load_px4_u16<const BPC: u32>(buf: &[u8], byte_off: usize) -> uint16x4_t {
    if BPC == 8 {
        let u = u32::from_le_bytes(*chunk::<u8, 4>(buf, byte_off));
        vget_low_u16(vmovl_u8(vreinterpret_u8_u32(vdup_n_u32(u))))
    } else {
        vreinterpret_u16_u8(load_u8x8(chunk::<u8, 8>(buf, byte_off)))
    }
}

#[target_feature(enable = "neon")]
#[inline]
fn store_px4_u16<const BPC: u32>(dst: &mut [u8], byte_off: usize, v: uint16x4_t) {
    if BPC == 8 {
        let u8v = vmovn_u16(vcombine_u16(v, v));
        let w = vget_lane_u32::<0>(vreinterpret_u32_u8(u8v));
        *chunk_mut::<u8, 4>(dst, byte_off) = w.to_ne_bytes();
    } else {
        let w = vget_lane_u64::<0>(vreinterpret_u64_u16(v));
        *chunk_mut::<u8, 8>(dst, byte_off) = w.to_ne_bytes();
    }
}

#[target_feature(enable = "neon")]
#[inline]
fn store_px8_u16<const BPC: u32>(dst: &mut [u8], byte_off: usize, v: uint16x8_t) {
    if BPC == 8 {
        store_u8x8(chunk_mut::<u8, 8>(dst, byte_off), vmovn_u16(v));
    } else {
        store_u8x16(chunk_mut::<u8, 16>(dst, byte_off), vreinterpretq_u8_u16(v));
    }
}

// ============================================================================
// DC / VERT / HOR
// ============================================================================

#[target_feature(enable = "neon")]
#[inline]
fn sum_contiguous<const BPC: u32>(buf: &[u8], byte_off: usize, n_px: usize) -> u32 {
    if BPC == 8 {
        match n_px {
            4 => {
                let b = chunk::<u8, 4>(buf, byte_off);
                u32::from(b[0]) + u32::from(b[1]) + u32::from(b[2]) + u32::from(b[3])
            }
            8 => {
                let v = vcombine_u8(load_u8x8(chunk::<u8, 8>(buf, byte_off)), vdup_n_u8(0));
                u32::from(vaddlvq_u8(v))
            }
            16 => u32::from(vaddlvq_u8(load_u8x16(chunk::<u8, 16>(buf, byte_off)))),
            32 => {
                let v0 = load_u8x16(chunk::<u8, 16>(buf, byte_off));
                let v1 = load_u8x16(chunk::<u8, 16>(buf, byte_off + 16));
                u32::from(vaddlvq_u8(v0)) + u32::from(vaddlvq_u8(v1))
            }
            _ => {
                let mut s = 0u32;
                let mut x = 0usize;
                while x < n_px {
                    s += u32::from(vaddlvq_u8(load_u8x16(chunk::<u8, 16>(buf, byte_off + x))));
                    x += 16;
                }
                s
            }
        }
    } else {
        match n_px {
            4 => {
                let v = vcombine_u16(load_px4_u16::<BPC>(buf, byte_off), vdup_n_u16(0));
                vaddlvq_u16(v)
            }
            8 => vaddlvq_u16(load_px8_u16::<BPC>(buf, byte_off)),
            16 => {
                let v0 = load_px8_u16::<BPC>(buf, byte_off);
                let v1 = load_px8_u16::<BPC>(buf, byte_off + 16);
                vaddlvq_u16(v0) + vaddlvq_u16(v1)
            }
            _ => {
                let mut s = 0u32;
                let mut x = 0usize;
                while x < n_px {
                    let v = load_px8_u16::<BPC>(buf, byte_off + x * 2);
                    s += vaddlvq_u16(v);
                    x += 8;
                }
                s
            }
        }
    }
}

#[target_feature(enable = "neon")]
#[inline]
fn dc_gen_top_neon<const BPC: u32>(edge: Edge<'_>, w: usize) -> u32 {
    let sum = sum_contiguous::<BPC>(edge.bytes, edge.topleft + bpp_of::<BPC>(), w);
    (sum + (w as u32 >> 1)) >> w.trailing_zeros()
}

#[target_feature(enable = "neon")]
#[inline]
fn dc_gen_left_neon<const BPC: u32>(edge: Edge<'_>, h: usize) -> u32 {
    let bpp = bpp_of::<BPC>();
    let sum = sum_contiguous::<BPC>(edge.bytes, edge.topleft - h * bpp, h);
    (sum + (h as u32 >> 1)) >> h.trailing_zeros()
}

#[target_feature(enable = "neon")]
#[inline]
fn dc_gen_neon<const BPC: u32>(edge: Edge<'_>, w: usize, h: usize) -> u32 {
    let bpp = bpp_of::<BPC>();
    let mut dc = ((w + h) >> 1) as u32
        + sum_contiguous::<BPC>(edge.bytes, edge.topleft + bpp, w)
        + sum_contiguous::<BPC>(edge.bytes, edge.topleft - h * bpp, h);
    dc >>= (w + h).trailing_zeros();
    if w != h {
        let (mul, sh) = if BPC > 8 {
            if w > h * 2 || h > w * 2 {
                (0x6667u64, 17)
            } else {
                (0xAAABu64, 17)
            }
        } else if w > h * 2 || h > w * 2 {
            (0x3334u64, 16)
        } else {
            (0x5556u64, 16)
        };
        dc = ((u64::from(dc) * mul) >> sh) as u32;
    }
    dc
}

#[target_feature(enable = "neon")]
fn splat_dc_neon<const BPC: u32>(dst: &mut [u8], stride: usize, w: usize, h: usize, dc: u16) {
    let bpp = bpp_of::<BPC>();
    let w_bytes = w * bpp;
    let v16 = if BPC == 8 {
        vdupq_n_u8(dc as u8)
    } else {
        vreinterpretq_u8_u16(vdupq_n_u16(dc))
    };
    match w_bytes {
        4 => {
            let b4 = [dc as u8; 4];
            for y in 0..h {
                *chunk_mut::<u8, 4>(dst, y * stride) = b4;
            }
        }
        8 => {
            let v8 = vget_low_u8(v16);
            for y in 0..h {
                store_u8x8(chunk_mut::<u8, 8>(dst, y * stride), v8);
            }
        }
        16 => {
            for y in 0..h {
                store_u8x16(chunk_mut::<u8, 16>(dst, y * stride), v16);
            }
        }
        32 => {
            for y in 0..h {
                let off = y * stride;
                store_u8x16(chunk_mut::<u8, 16>(dst, off), v16);
                store_u8x16(chunk_mut::<u8, 16>(dst, off + 16), v16);
            }
        }
        64 => {
            for y in 0..h {
                let off = y * stride;
                store_u8x16(chunk_mut::<u8, 16>(dst, off), v16);
                store_u8x16(chunk_mut::<u8, 16>(dst, off + 16), v16);
                store_u8x16(chunk_mut::<u8, 16>(dst, off + 32), v16);
                store_u8x16(chunk_mut::<u8, 16>(dst, off + 48), v16);
            }
        }
        _ => {
            for y in 0..h {
                let row_off = y * stride;
                let mut x = 0usize;
                while x < w_bytes {
                    store_u8x16(chunk_mut::<u8, 16>(dst, row_off + x), v16);
                    x += 16;
                }
            }
        }
    }
}

// ============================================================================
// PAETH / SMOOTH
// ============================================================================

// ============================================================================
// Yönlü modlar (Z1 / Z2 / Z3) ve FILTER_PRED
// ============================================================================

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
pub(super) fn get_upsample(wh: usize, angle: usize, is_sm: bool) -> bool {
    angle < 40 && wh <= (16 >> usize::from(is_sm))
}

#[target_feature(enable = "neon")]
pub(super) fn angular_neon<const BPC: u32, const MODE: usize>(
    dst: &mut [u8],
    stride: usize,
    edge: Edge<'_>,
    w: usize,
    h: usize,
    angle: usize,
    max_width: usize,
    max_height: usize,
) {
    match MODE {
        // Yönsüz: 10 / 12 bpc `u16` (ipred16), 8 bpc `u8` (ipred8) gövdeleri.
        0..=5 | 9..=12 if BPC > 8 => super::ipred16::yonsuz::<BPC, MODE>(dst, stride, edge, w, h),
        0..=5 | 9..=12 => super::ipred8::yonsuz::<MODE>(dst, stride, edge, w, h),
        // 8 bpc yönlü: u8 çekirdekleri (ipred8); Z3 `W, H ≤ 16` yazmaç gövdesinde.
        6 if BPC == 8 => super::ipred8::z1(dst, stride, edge, w, h, angle),
        7 if BPC == 8 => super::ipred8::z2(dst, stride, edge, w, h, angle, max_width, max_height),
        8 if BPC == 8 => super::ipred8::z3(dst, stride, edge, w, h, angle),
        // 10 / 12 bpc yönlü: u16 çekirdekler (ipred16).
        6 => super::ipred16::z1::<BPC>(dst, stride, edge, w, h, angle),
        7 => super::ipred16::z2::<BPC>(dst, stride, edge, w, h, angle, max_width, max_height),
        8 => super::ipred16::z3::<BPC>(dst, stride, edge, w, h, angle),
        _ if BPC > 8 => super::ipred16::filter::<BPC>(dst, stride, edge, w, h, angle),
        _ => super::ipred8::filter(dst, stride, edge, w, h, angle),
    }
}

// ============================================================================
// CfL AC / CfL PRED / PAL_PRED
// ============================================================================

#[target_feature(enable = "neon")]
#[inline]
fn cfl_ac_row8<const BPC: u32, const LAYOUT: usize>(
    y: &[u8],
    y0_off: usize,
    y1_off: usize,
    x: usize,
) -> int16x8_t {
    let bpp = bpp_of::<BPC>();
    if LAYOUT == 0 {
        let r0 = if BPC == 8 {
            vpaddlq_u8(load_u8x16(chunk::<u8, 16>(y, y0_off + 2 * x)))
        } else {
            let a = load_px8_u16::<BPC>(y, y0_off + 4 * x);
            let b = load_px8_u16::<BPC>(y, y0_off + 4 * x + 16);
            vcombine_u16(vmovn_u32(vpaddlq_u16(a)), vmovn_u32(vpaddlq_u16(b)))
        };
        let r1 = if BPC == 8 {
            vpaddlq_u8(load_u8x16(chunk::<u8, 16>(y, y1_off + 2 * x)))
        } else {
            let a = load_px8_u16::<BPC>(y, y1_off + 4 * x);
            let b = load_px8_u16::<BPC>(y, y1_off + 4 * x + 16);
            vcombine_u16(vmovn_u32(vpaddlq_u16(a)), vmovn_u32(vpaddlq_u16(b)))
        };
        vshlq_n_s16::<1>(vreinterpretq_s16_u16(vaddq_u16(r0, r1)))
    } else if LAYOUT == 1 {
        let r0 = if BPC == 8 {
            vpaddlq_u8(load_u8x16(chunk::<u8, 16>(y, y0_off + 2 * x)))
        } else {
            let a = load_px8_u16::<BPC>(y, y0_off + 4 * x);
            let b = load_px8_u16::<BPC>(y, y0_off + 4 * x + 16);
            vcombine_u16(vmovn_u32(vpaddlq_u16(a)), vmovn_u32(vpaddlq_u16(b)))
        };
        vshlq_n_s16::<2>(vreinterpretq_s16_u16(r0))
    } else {
        let r0 = load_px8_u16::<BPC>(y, y0_off + x * bpp);
        vshlq_n_s16::<3>(vreinterpretq_s16_u16(r0))
    }
}

#[target_feature(enable = "neon")]
pub(super) fn cfl_ac_neon<const BPC: u32, const LAYOUT: usize>(
    ac: &mut [i16],
    y: &[u8],
    y_stride: usize,
    w_pad: usize,
    h_pad: usize,
    cw: usize,
    ch: usize,
) {
    let ss_hor = usize::from(LAYOUT != 2);
    let ss_ver = usize::from(LAYOUT == 0);
    let bpp = bpp_of::<BPC>();
    let visible_w = cw - 4 * w_pad;
    let visible_h = ch - 4 * h_pad;
    let n = cw * ch;
    let log2sz = cw.trailing_zeros() + ch.trailing_zeros();

    // Hızlı yol: dolgu yok ve genişlik 8'in katıysa tek geçişte hem üret hem toplamı biriktir.
    if w_pad == 0 && h_pad == 0 && cw >= 8 {
        let mut acc_s32: int32x4_t = vdupq_n_s32(0);
        for row in 0..ch {
            let luma_row = row << ss_ver;
            let y0_off = luma_row * y_stride;
            let y1_off = (luma_row + 1) * y_stride;
            let mut x = 0usize;
            while x < cw {
                let sum_s16 = cfl_ac_row8::<BPC, LAYOUT>(y, y0_off, y1_off, x);
                acc_s32 = vpadalq_s16(acc_s32, sum_s16);
                store_i16x8(chunk_mut::<i16, 8>(ac, row * cw + x), sum_s16);
                x += 8;
            }
        }
        let sum = ((1i32 << log2sz) >> 1) + vaddvq_s32(acc_s32);
        let avg = vdupq_n_s16((sum >> log2sz) as i16);
        let mut i = 0usize;
        while i < n {
            let v = vsubq_s16(load_i16x8(chunk::<i16, 8>(ac, i)), avg);
            store_i16x8(chunk_mut::<i16, 8>(ac, i), v);
            i += 8;
        }
        return;
    }

    for row in 0..visible_h {
        let luma_row = row << ss_ver;
        let y0_off = luma_row * y_stride;
        let y1_off = (luma_row + 1) * y_stride;
        let mut x = 0usize;

        while x + 8 <= visible_w {
            let sum_s16 = cfl_ac_row8::<BPC, LAYOUT>(y, y0_off, y1_off, x);
            store_i16x8(chunk_mut::<i16, 8>(ac, row * cw + x), sum_s16);
            x += 8;
        }

        while x < visible_w {
            let col = (x << ss_hor) * bpp;
            let mut sum = read_px::<BPC>(y, y0_off + col);
            if ss_hor != 0 {
                sum += read_px::<BPC>(y, y0_off + col + bpp);
            }
            if ss_ver != 0 {
                sum += read_px::<BPC>(y, y1_off + col);
                if ss_hor != 0 {
                    sum += read_px::<BPC>(y, y1_off + col + bpp);
                }
            }
            ac[row * cw + x] = (sum << (1 + (1 - ss_ver) + (1 - ss_hor))) as i16;
            x += 1;
        }
        let pad_val = ac[row * cw + visible_w - 1];
        while x < cw {
            ac[row * cw + x] = pad_val;
            x += 1;
        }
    }

    for row in visible_h..ch {
        for x in 0..cw {
            ac[row * cw + x] = ac[(row - 1) * cw + x];
        }
    }

    let mut acc_s32: int32x4_t = vdupq_n_s32(0);
    let mut i = 0usize;
    while i < n {
        acc_s32 = vpadalq_s16(acc_s32, load_i16x8(chunk::<i16, 8>(ac, i)));
        i += 8;
    }
    let sum = ((1i32 << log2sz) >> 1) + vaddvq_s32(acc_s32);
    let avg = vdupq_n_s16((sum >> log2sz) as i16);
    let mut i = 0usize;
    while i < n {
        let v = vsubq_s16(load_i16x8(chunk::<i16, 8>(ac, i)), avg);
        store_i16x8(chunk_mut::<i16, 8>(ac, i), v);
        i += 8;
    }
}

#[target_feature(enable = "neon")]
pub(super) fn cfl_pred_neon<const BPC: u32, const MODE: usize>(
    dst: &mut [u8],
    stride: usize,
    edge: Edge<'_>,
    w: usize,
    h: usize,
    ac: &[i16],
    alpha: i32,
) {
    let dc = match MODE {
        0 => dc_gen_neon::<BPC>(edge, w, h) as i32,
        1 => dc_gen_left_neon::<BPC>(edge, h) as i32,
        2 => dc_gen_top_neon::<BPC>(edge, w) as i32,
        _ => 1i32 << (BPC - 1),
    };
    if alpha == 0 {
        splat_dc_neon::<BPC>(dst, stride, w, h, dc as u16);
        return;
    }

    let bpp = bpp_of::<BPC>();
    let dc_v = vdupq_n_s32(dc);
    let alpha_v = vdupq_n_s16(alpha as i16);
    let zero = vdupq_n_s32(0);
    let max_v = vdupq_n_s32(bd_max_of::<BPC>());

    if w == 4 {
        let mut y = 0usize;
        while y + 2 <= h {
            let ac_v = load_i16x8(chunk::<i16, 8>(ac, y * 4));
            let d_lo = vmull_s16(vget_low_s16(ac_v), vget_low_s16(alpha_v));
            let d_hi = vmull_high_s16(ac_v, alpha_v);
            let q_lo = vrshrq_n_s32::<6>(vabsq_s32(d_lo));
            let q_hi = vrshrq_n_s32::<6>(vabsq_s32(d_hi));
            let s_lo = vbslq_s32(vcltq_s32(d_lo, zero), vnegq_s32(q_lo), q_lo);
            let s_hi = vbslq_s32(vcltq_s32(d_hi, zero), vnegq_s32(q_hi), q_hi);
            let v_lo = vminq_s32(vmaxq_s32(vaddq_s32(dc_v, s_lo), zero), max_v);
            let v_hi = vminq_s32(vmaxq_s32(vaddq_s32(dc_v, s_hi), zero), max_v);
            store_px4_u16::<BPC>(dst, y * stride, vmovn_u32(vreinterpretq_u32_s32(v_lo)));
            store_px4_u16::<BPC>(
                dst,
                (y + 1) * stride,
                vmovn_u32(vreinterpretq_u32_s32(v_hi)),
            );
            y += 2;
        }
        return;
    }

    for y in 0..h {
        let row_off = y * stride;
        let mut x = 0usize;
        while x < w {
            let ac_v = load_i16x8(chunk::<i16, 8>(ac, y * w + x));
            let d_lo = vmull_s16(vget_low_s16(ac_v), vget_low_s16(alpha_v));
            let d_hi = vmull_high_s16(ac_v, alpha_v);

            let q_lo = vrshrq_n_s32::<6>(vabsq_s32(d_lo));
            let q_hi = vrshrq_n_s32::<6>(vabsq_s32(d_hi));

            let s_lo = vbslq_s32(vcltq_s32(d_lo, zero), vnegq_s32(q_lo), q_lo);
            let s_hi = vbslq_s32(vcltq_s32(d_hi, zero), vnegq_s32(q_hi), q_hi);

            let v_lo = vminq_s32(vmaxq_s32(vaddq_s32(dc_v, s_lo), zero), max_v);
            let v_hi = vminq_s32(vmaxq_s32(vaddq_s32(dc_v, s_hi), zero), max_v);
            let out = vmovn_high_u32(
                vmovn_u32(vreinterpretq_u32_s32(v_lo)),
                vreinterpretq_u32_s32(v_hi),
            );
            store_px8_u16::<BPC>(dst, row_off + x * bpp, out);
            x += 8;
        }
    }
}

/// `idx[0..n]` içinde geçersiz nibble (`b & 0x88 != 0`) olup olmadığını NEON ile denetler.
#[target_feature(enable = "neon")]
pub(super) fn pal_idx_gecerli_neon(idx: &[u8], n: usize) -> bool {
    let m88 = vdupq_n_u8(0x88);
    let mut i = 0usize;
    let mut bad = 0u8;
    while i + 16 <= n {
        let v = load_u8x16(chunk::<u8, 16>(idx, i));
        bad |= vmaxvq_u8(vandq_u8(v, m88));
        i += 16;
    }
    while i < n {
        bad |= idx[i] & 0x88;
        i += 1;
    }
    bad == 0
}

#[target_feature(enable = "neon")]
pub(super) fn pal_pred_neon<const BPC: u32>(
    dst: &mut [u8],
    stride: usize,
    pal: &[u8],
    idx: &[u8],
    w: usize,
    h: usize,
) {
    let m07 = vdupq_n_u8(0x07);
    let half_w = w / 2;

    if BPC == 8 {
        let pal_v: uint8x16_t = vcombine_u8(load_u8x8(chunk::<u8, 8>(pal, 0)), vdup_n_u8(0));
        match w {
            4 => {
                let mut y = 0usize;
                while y + 4 <= h {
                    let b8 = load_u8x8(chunk::<u8, 8>(idx, y * 2));
                    let raw = vcombine_u8(b8, vdup_n_u8(0));
                    let lo = vandq_u8(raw, m07);
                    let hi = vandq_u8(vshrq_n_u8::<4>(raw), m07);
                    let nibs = vzip1q_u8(lo, hi);
                    let out = vqtbl1q_u8(pal_v, nibs);
                    let lo64 = vget_lane_u64::<0>(vreinterpret_u64_u8(vget_low_u8(out)));
                    let hi64 = vget_lane_u64::<0>(vreinterpret_u64_u8(vget_high_u8(out)));
                    let off = y * stride;
                    *chunk_mut::<u8, 4>(dst, off) = (lo64 as u32).to_le_bytes();
                    *chunk_mut::<u8, 4>(dst, off + stride) = ((lo64 >> 32) as u32).to_le_bytes();
                    *chunk_mut::<u8, 4>(dst, off + 2 * stride) = (hi64 as u32).to_le_bytes();
                    *chunk_mut::<u8, 4>(dst, off + 3 * stride) =
                        ((hi64 >> 32) as u32).to_le_bytes();
                    y += 4;
                }
            }
            8 => {
                let mut y = 0usize;
                while y + 2 <= h {
                    let b8 = load_u8x8(chunk::<u8, 8>(idx, y * 4));
                    let raw = vcombine_u8(b8, vdup_n_u8(0));
                    let lo = vandq_u8(raw, m07);
                    let hi = vandq_u8(vshrq_n_u8::<4>(raw), m07);
                    let nibs = vzip1q_u8(lo, hi);
                    let out = vqtbl1q_u8(pal_v, nibs);
                    store_u8x8(chunk_mut::<u8, 8>(dst, y * stride), vget_low_u8(out));
                    store_u8x8(chunk_mut::<u8, 8>(dst, (y + 1) * stride), vget_high_u8(out));
                    y += 2;
                }
            }
            16 => {
                for y in 0..h {
                    let b8 = load_u8x8(chunk::<u8, 8>(idx, y * 8));
                    let raw = vcombine_u8(b8, vdup_n_u8(0));
                    let lo = vandq_u8(raw, m07);
                    let hi = vandq_u8(vshrq_n_u8::<4>(raw), m07);
                    let nibs = vzip1q_u8(lo, hi);
                    let out = vqtbl1q_u8(pal_v, nibs);
                    store_u8x16(chunk_mut::<u8, 16>(dst, y * stride), out);
                }
            }
            _ => {
                for y in 0..h {
                    let row_off = y * stride;
                    let idx_off = y * half_w;
                    let mut x = 0usize;
                    while x < w {
                        let b8 = load_u8x8(chunk::<u8, 8>(idx, idx_off + x / 2));
                        let raw = vcombine_u8(b8, vdup_n_u8(0));
                        let lo = vandq_u8(raw, m07);
                        let hi = vandq_u8(vshrq_n_u8::<4>(raw), m07);
                        let nibs = vzip1q_u8(lo, hi);
                        let out = vqtbl1q_u8(pal_v, nibs);
                        store_u8x16(chunk_mut::<u8, 16>(dst, row_off + x), out);
                        x += 16;
                    }
                }
            }
        }
    } else {
        let pal_v: uint8x16_t = load_u8x16(chunk::<u8, 16>(pal, 0));
        let ones = vdupq_n_u8(1);
        if w == 4 {
            let mut y = 0usize;
            while y + 2 <= h {
                let u = u32::from_le_bytes(*chunk::<u8, 4>(idx, y * 2));
                let raw4 = vreinterpretq_u8_u32(vdupq_n_u32(u));
                let lo = vandq_u8(raw4, m07);
                let hi = vandq_u8(vshrq_n_u8::<4>(raw4), m07);
                let nibs8 = vzip1q_u8(lo, hi);
                let even = vshlq_n_u8::<1>(nibs8);
                let odd = vaddq_u8(even, ones);
                let b_idx = vzip1q_u8(even, odd);
                let out = vqtbl1q_u8(pal_v, b_idx);
                store_u8x8(chunk_mut::<u8, 8>(dst, y * stride), vget_low_u8(out));
                store_u8x8(chunk_mut::<u8, 8>(dst, (y + 1) * stride), vget_high_u8(out));
                y += 2;
            }
        } else {
            for y in 0..h {
                let row_off = y * stride;
                let idx_off = y * half_w;
                let mut x = 0usize;
                while x < w {
                    let u = u32::from_le_bytes(*chunk::<u8, 4>(idx, idx_off + x / 2));
                    let raw4 = vreinterpretq_u8_u32(vdupq_n_u32(u));
                    let lo = vandq_u8(raw4, m07);
                    let hi = vandq_u8(vshrq_n_u8::<4>(raw4), m07);
                    let nibs8 = vzip1q_u8(lo, hi);
                    let even = vshlq_n_u8::<1>(nibs8);
                    let odd = vaddq_u8(even, ones);
                    let b_idx = vzip1q_u8(even, odd);
                    let out = vqtbl1q_u8(pal_v, b_idx);
                    store_u8x16(chunk_mut::<u8, 16>(dst, row_off + 2 * x), out);
                    x += 8;
                }
            }
        }
    }
}
