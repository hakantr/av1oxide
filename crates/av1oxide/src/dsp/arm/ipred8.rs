//! `aarch64` NEON 8 bpc yönlü intra tahmin (`Z1` / `Z2` / `Z3`) — dav1d
//! `ipred_z{1,2,3}_fill*_8bpc_neon`, `ipred_z1_filter_edge_8bpc_neon` ve
//! `ipred_z{1,2}_upsample_edge_8bpc_neon` düzeni.
//!
//! Kenarlar 8 bit yerel dizilerde tutulur; ara değerler `u8x16` şeritlerinde
//! `umull`/`umlal` + `rshrn #6` ile hesaplanır (`i16` ara tip ve skaler uç
//! döngüleri yok). Kenar süzgeci ve yukarı örnekleme, okuma kesmesini
//! (`[from, to - 1]`) önceden doldurulmuş bir dolgu dizisine taşır; vektör
//! döngüsü sınır denetimi içermez.
//!
//! - `Z1` / `Z3`: satır (sütun) başına tek taban, `16` piksel şerit; `Z3`
//!   sütunları `8x8` bayt devriğiyle satırlara çevrilir.
//! - `Z3` orta bloklar (`W, H ∈ {4, 8, 16}`): sol kenar (süzgeç / yukarı örnekleme
//!   dahil) iki yazmaçta, sütun başına iki `tbx` toplaması; dağıtıcı yalnız kuyruk
//!   çağrısı yapar (genel yolun yazmaç saklaması orta bloklara yüklenmez).
//! - `Z2`: üst şerit doğrudan yüklenir; sol değerler ters çevrilmiş sol kenar
//!   (`L[0]` = sol-üst) üzerinde şerit başı `tbl` (`vqtbl4q` + `vqtbx1q`, `65`
//!   bayta kadar) ile toplanır, karışık şeritte `bsl` ile seçilir.
//!
//! - 4x4 (yönlü çağrıların ~%93'ü): kenar tek `16` baytlık yüklemeyle
//!   yazmaca alınır; süzgeç / yukarı örnekleme yazmaçta yapılır, `16` piksel tek
//!   `tbl` toplaması ve tek ara değer hesabıyla üretilir (ara tampon yok). Kenar
//!   tamponu bu yüklemeyi kapsamıyorsa genel yola düşülür.
//!
//! 10/12 bpc yolu `ipred.rs`'teki `u16` çekirdeklerinde kalır.

#![forbid(unsafe_code)]
// `manual_memcpy`: süzgeç dışı uçlar 0–3 baytlık kopyalardır; `copy_from_slice`
// bunları libc `memmove` çağrısına çevirir (4x4 örneklemesinde ölçüldü).
#![allow(
    clippy::too_many_arguments,
    clippy::needless_range_loop,
    clippy::manual_memcpy
)]

use core::arch::aarch64::{
    int16x8_t, uint8x8_t, uint8x16_t, uint8x16x2_t, uint8x16x4_t, vaddl_high_u8, vaddl_u8,
    vaddq_s8, vaddq_s16, vaddq_u8, vaddq_u16, vaddw_high_u8, vaddw_u8, vandq_s16, vbslq_s16,
    vbslq_u8, vcgezq_s16, vcgtq_u8, vcltq_u8, vdup_n_u8, vdupq_n_s8, vdupq_n_s16, vdupq_n_u8,
    vextq_u8, vget_high_u8, vget_low_u8, vgetq_lane_u32, vmaxq_s8, vminq_s8, vminq_s16,
    vmlal_high_u8, vmlal_u8, vmlsq_s16, vmovn_high_s16, vmovn_s16, vmull_high_u8, vmull_u8,
    vmulq_n_u16, vmulq_s16, vqrshrun_high_n_s16, vqrshrun_n_s16, vqtbl1q_u8, vqtbl2q_u8,
    vqtbl4q_u8, vqtbx1q_u8, vqtbx2q_u8, vreinterpret_u8_u32, vreinterpret_u16_u8,
    vreinterpret_u32_u16, vreinterpretq_s8_u8, vreinterpretq_s16_u16, vreinterpretq_u8_s8,
    vreinterpretq_u32_u8, vrev64q_u8, vrshrn_high_n_u16, vrshrn_n_u16, vshll_high_n_u8, vshll_n_u8,
    vshlq_n_u16, vshlq_s16, vshrq_n_s16, vsubq_s16, vsubq_u8, vtrn1_u8, vtrn1_u16, vtrn1_u32,
    vtrn2_u8, vtrn2_u16, vtrn2_u32, vuzp1q_u8, vuzp2q_u8, vzip1q_u8, vzip2q_u8,
};

use super::ipred::{get_filter_strength, get_upsample};
use super::mem::{chunk, chunk_mut, load_i16x8, load_u8x16, store_u8x8, store_u8x16};
use crate::dsp::ipred::Edge;
use crate::dsp::ipred_tables::DR_INTRA_DERIVATIVE;

/// Şerit indisleri `0..16`.
const SERIT: [u8; 16] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15];

#[target_feature(enable = "neon")]
#[inline]
fn yukle(s: &[u8], at: usize) -> uint8x16_t {
    load_u8x16(chunk::<u8, 16>(s, at))
}

/// `(b0·w0 + b1·w1 + 32) >> 6`, `16` şerit.
#[target_feature(enable = "neon")]
#[inline]
fn ara(b0: uint8x16_t, b1: uint8x16_t, w0: uint8x16_t, w1: uint8x16_t) -> uint8x16_t {
    let lo = vmlal_u8(
        vmull_u8(vget_low_u8(b0), vget_low_u8(w0)),
        vget_low_u8(b1),
        vget_low_u8(w1),
    );
    let hi = vmlal_high_u8(vmull_high_u8(b0, w0), b1, w1);
    vrshrn_high_n_u16::<6>(vrshrn_n_u16::<6>(lo), hi)
}

/// `v`'nin ilk `n` (`4`, `8` ya da `16`) baytını `dst[off..]`'a yazar.
#[target_feature(enable = "neon")]
#[inline]
fn yaz(dst: &mut [u8], off: usize, n: usize, v: uint8x16_t) {
    if n >= 16 {
        store_u8x16(chunk_mut::<u8, 16>(dst, off), v);
    } else if n == 8 {
        store_u8x8(chunk_mut::<u8, 8>(dst, off), vget_low_u8(v));
    } else {
        let d = vgetq_lane_u32::<0>(vreinterpretq_u32_u8(v));
        dst[off..off + 4].copy_from_slice(&d.to_le_bytes());
    }
}

/// `v`'nin ilk `n` (`4` ya da `8`) baytını yazar.
#[target_feature(enable = "neon")]
#[inline]
fn yaz8(dst: &mut [u8], off: usize, n: usize, v: uint8x8_t) {
    if n == 8 {
        store_u8x8(chunk_mut::<u8, 8>(dst, off), v);
    } else {
        let mut t = [0u8; 8];
        store_u8x8(&mut t, v);
        dst[off..off + 4].copy_from_slice(&t[..4]);
    }
}

/// `l[i] = s[m - i]`, `i = 0..=m` (vektör ters çevirme + skaler kalan).
#[target_feature(enable = "neon")]
#[inline]
fn ters(l: &mut [u8], s: &[u8], m: usize) {
    let n = m + 1;
    let mut i = 0usize;
    while i + 16 <= n {
        let v = vrev64q_u8(yukle(s, n - 16 - i));
        store_u8x16(chunk_mut::<u8, 16>(l, i), vextq_u8::<8>(v, v));
        i += 16;
    }
    while i < n {
        l[i] = s[m - i];
        i += 1;
    }
}

/// Dolgu dizisi: `p[k] = in[clamp(k - kay, from, to - 1)]`, `k = 0..p.len()`;
/// `in[j] = edge.bytes[topleft + in_base + j]`.
#[inline(always)]
fn dolgu(
    p: &mut [u8],
    n: usize,
    kay: isize,
    edge: Edge<'_>,
    in_base: isize,
    from: isize,
    to: isize,
) {
    let base = edge.topleft as isize + in_base;
    let hi = to - 1;
    let k0 = (from + kay).clamp(0, n as isize) as usize;
    let k1 = (hi + kay + 1).clamp(k0 as isize, n as isize) as usize;
    let sol = edge.bytes[(base + from) as usize];
    let sag = edge.bytes[(base + hi) as usize];
    p[..k0].fill(sol);
    let s0 = (base + k0 as isize - kay) as usize;
    p[k0..k1].copy_from_slice(&edge.bytes[s0..s0 + (k1 - k0)]);
    p[k1..].fill(sag);
}

/// 8 bpc yönlü kenar süzgeci (dav1d `filter_edge`): `out[i]`, `i` için
/// `[lim_from, lim_to)` dışında kesilmiş ham değer, içinde `5` musluklu süzgeç.
/// `out` en az `sz` yukarı `16`'ya yuvarlanmış uzunlukta olmalı (fazlası çöp).
#[target_feature(enable = "neon")]
pub(super) fn kenar_suz_u8(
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
    let mut p = [0u8; 176];
    dolgu(&mut p, sz + 4, 2, edge, in_base, from, to);
    let mut i = 0usize;
    while i < sz {
        let b = yukle(&p, i + 1);
        let c = yukle(&p, i + 2);
        let d = yukle(&p, i + 3);
        let r = match strength {
            1 => {
                let lo = vaddq_u16(
                    vaddl_u8(vget_low_u8(b), vget_low_u8(d)),
                    vshll_n_u8::<1>(vget_low_u8(c)),
                );
                let hi = vaddq_u16(vaddl_high_u8(b, d), vshll_high_n_u8::<1>(c));
                vrshrn_high_n_u16::<2>(vrshrn_n_u16::<2>(lo), hi)
            }
            2 => {
                let lo = vmlal_u8(
                    vmulq_n_u16(vaddl_u8(vget_low_u8(b), vget_low_u8(d)), 5),
                    vget_low_u8(c),
                    vdup_n_u8(6),
                );
                let hi = vmlal_high_u8(vmulq_n_u16(vaddl_high_u8(b, d), 5), c, vdupq_n_u8(6));
                vrshrn_high_n_u16::<4>(vrshrn_n_u16::<4>(lo), hi)
            }
            _ => {
                let a = yukle(&p, i);
                let e = yukle(&p, i + 4);
                let lo = vaddq_u16(
                    vaddl_u8(vget_low_u8(a), vget_low_u8(e)),
                    vshlq_n_u16::<1>(vaddw_u8(
                        vaddl_u8(vget_low_u8(b), vget_low_u8(c)),
                        vget_low_u8(d),
                    )),
                );
                let hi = vaddq_u16(
                    vaddl_high_u8(a, e),
                    vshlq_n_u16::<1>(vaddw_high_u8(vaddl_high_u8(b, c), d)),
                );
                vrshrn_high_n_u16::<3>(vrshrn_n_u16::<3>(lo), hi)
            }
        };
        store_u8x16(chunk_mut::<u8, 16>(out, i), r);
        i += 16;
    }
    let copy_end = usize::try_from(lim_from).map_or(0, |v| v.min(sz));
    let filter_end = usize::try_from(lim_to).map_or(0, |v| v.min(sz));
    for j in 0..copy_end {
        out[j] = p[j + 2];
    }
    for j in filter_end.max(copy_end)..sz {
        out[j] = p[j + 2];
    }
}

/// 8 bpc yönlü kenar yukarı örneklemesi (dav1d `upsample_edge`):
/// `out[2i] = in[i]`, `out[2i+1] = clip((9·(in[i]+in[i+1]) − in[i−1] − in[i+2] + 8) >> 4)`.
/// `hsz ≤ 17`; `out` en az `64` bayt olmalı (fazlası çöp).
#[target_feature(enable = "neon")]
pub(super) fn kenar_yukari_u8(
    out: &mut [u8],
    hsz: usize,
    edge: Edge<'_>,
    in_base: isize,
    from: isize,
    to: isize,
) {
    let mut p = [0u8; 48];
    dolgu(&mut p, hsz + 2, 1, edge, in_base, from, to);
    let mut i = 0usize;
    while i + 1 < hsz {
        let a = yukle(&p, i);
        let b = yukle(&p, i + 1);
        let c = yukle(&p, i + 2);
        let d = yukle(&p, i + 3);
        let s_lo = vsubq_s16(
            vreinterpretq_s16_u16(vmulq_n_u16(vaddl_u8(vget_low_u8(b), vget_low_u8(c)), 9)),
            vreinterpretq_s16_u16(vaddl_u8(vget_low_u8(a), vget_low_u8(d))),
        );
        let s_hi = vsubq_s16(
            vreinterpretq_s16_u16(vmulq_n_u16(vaddl_high_u8(b, c), 9)),
            vreinterpretq_s16_u16(vaddl_high_u8(a, d)),
        );
        let tek = vqrshrun_high_n_s16::<4>(vqrshrun_n_s16::<4>(s_lo), s_hi);
        store_u8x16(chunk_mut::<u8, 16>(out, 2 * i), vzip1q_u8(b, tek));
        store_u8x16(chunk_mut::<u8, 16>(out, 2 * i + 16), vzip2q_u8(b, tek));
        i += 16;
    }
    out[2 * (hsz - 1)] = p[hsz];
}

/// `Z1` (`0 < açı < 90`), 8 bpc.
#[target_feature(enable = "neon")]
pub(super) fn z1(
    dst: &mut [u8],
    stride: usize,
    edge: Edge<'_>,
    w: usize,
    h: usize,
    angle_in: usize,
) {
    if w == 4 && h == 4 && z1_4x4(dst, stride, edge, angle_in) {
        return;
    }
    let angle = angle_in & 511;
    let is_sm = ((angle_in >> 9) & 1) == 1;
    let enable = (angle_in >> 10) != 0;
    let mut dx = i32::from(DR_INTRA_DERIVATIVE[angle >> 1]);
    let mut t = [0u8; 224];
    let upsample = enable && get_upsample(w + h, 90 - angle, is_sm);
    let (inc, max_x) = if upsample {
        kenar_yukari_u8(&mut t, w + h, edge, 1, -1, (w + w.min(h)) as isize);
        dx <<= 1;
        (2usize, 2 * (w + h) - 2)
    } else {
        let s = if enable {
            get_filter_strength(w + h, 90 - angle, is_sm)
        } else {
            0
        };
        if s > 0 {
            kenar_suz_u8(
                &mut t,
                w + h,
                0,
                (w + h) as isize,
                edge,
                1,
                -1,
                (w + w.min(h)) as isize,
                s,
            );
            (1usize, w + h - 1)
        } else {
            let len = w + w.min(h);
            let s0 = edge.topleft + 1;
            t[..len].copy_from_slice(&edge.bytes[s0..s0 + len]);
            (1usize, len - 1)
        }
    };
    let fill = t[max_x];
    t[max_x + 1..max_x + 49].fill(fill);
    let fv = vdupq_n_u8(fill);
    let n = w.min(16);
    let mut xpos = dx;
    for y in 0..h {
        let base = (xpos >> 6) as usize;
        if base >= max_x {
            for yy in y..h {
                let mut x = 0usize;
                while x < w {
                    yaz(dst, yy * stride + x, n, fv);
                    x += 16;
                }
            }
            return;
        }
        let frac = (xpos & 0x3E) as u8;
        let w0 = vdupq_n_u8(64 - frac);
        let w1 = vdupq_n_u8(frac);
        let off = y * stride;
        let mut x = 0usize;
        while x < w {
            let idx = (base + x * inc).min(max_x + 1);
            let (b0, b1) = if inc == 1 {
                (yukle(&t, idx), yukle(&t, idx + 1))
            } else {
                let r0 = yukle(&t, idx);
                let r1 = yukle(&t, idx + 16);
                (vuzp1q_u8(r0, r1), vuzp2q_u8(r0, r1))
            };
            yaz(dst, off + x, n, ara(b0, b1, w0, w1));
            x += 16;
        }
        xpos += dx;
    }
}

/// Sol kenar tablosu toplama: `L[idx]`, `idx ≤ 79` (`vqtbl4q` `0..64`, `vqtbx1q` `64..80`).
#[target_feature(enable = "neon")]
#[inline]
fn topla(tab: uint8x16x4_t, tab5: uint8x16_t, idx: uint8x16_t) -> uint8x16_t {
    vqtbx1q_u8(vqtbl4q_u8(tab, idx), tab5, vsubq_u8(idx, vdupq_n_u8(64)))
}

/// `Z2` (`90 < açı < 180`), 8 bpc.
#[target_feature(enable = "neon")]
pub(super) fn z2(
    dst: &mut [u8],
    stride: usize,
    edge: Edge<'_>,
    w: usize,
    h: usize,
    angle_in: usize,
    max_width: usize,
    max_height: usize,
) {
    if w == 4 && h == 4 && z2_4x4(dst, stride, edge, angle_in, max_width, max_height) {
        return;
    }
    let orta = match (w, h) {
        (4, 8) => z2_orta::<4, 8>(dst, stride, edge, angle_in, max_width, max_height),
        (4, 16) => z2_orta::<4, 16>(dst, stride, edge, angle_in, max_width, max_height),
        (8, 4) => z2_orta::<8, 4>(dst, stride, edge, angle_in, max_width, max_height),
        (8, 8) => z2_orta::<8, 8>(dst, stride, edge, angle_in, max_width, max_height),
        (8, 16) => z2_orta::<8, 16>(dst, stride, edge, angle_in, max_width, max_height),
        (16, 4) => z2_orta::<16, 4>(dst, stride, edge, angle_in, max_width, max_height),
        (16, 8) => z2_orta::<16, 8>(dst, stride, edge, angle_in, max_width, max_height),
        (16, 16) => z2_orta::<16, 16>(dst, stride, edge, angle_in, max_width, max_height),
        _ => false,
    };
    if orta {
        return;
    }
    const TB: usize = 48;
    let angle = angle_in & 511;
    let is_sm = ((angle_in >> 9) & 1) == 1;
    let enable = (angle_in >> 10) != 0;
    let mut dy = i32::from(DR_INTRA_DERIVATIVE[(angle - 90) >> 1]);
    let mut dx = i32::from(DR_INTRA_DERIVATIVE[(180 - angle) >> 1]);
    let up_l = enable && get_upsample(w + h, 180 - angle, is_sm);
    let up_a = enable && get_upsample(w + h, angle - 90, is_sm);
    let tl = edge.bytes[edge.topleft];
    // `t[TB + k]` = üst konum `k` (`k = 0` sol-üst); `l[q]` = sol konum `−q`.
    let mut t = [0u8; 208];
    let mut l = [0u8; 80];

    if up_a {
        kenar_yukari_u8(&mut t[TB..], w + 1, edge, 0, 0, (w + 1) as isize);
        dx <<= 1;
    } else {
        let s = if enable {
            get_filter_strength(w + h, angle - 90, is_sm)
        } else {
            0
        };
        if s > 0 {
            kenar_suz_u8(
                &mut t[TB + 1..],
                w,
                0,
                w.min(max_width) as isize,
                edge,
                1,
                -1,
                w as isize,
                s,
            );
        } else {
            let s0 = edge.topleft + 1;
            t[TB + 1..TB + 1 + w].copy_from_slice(&edge.bytes[s0..s0 + w]);
        }
    }
    if up_l {
        let mut raw = [0u8; 64];
        kenar_yukari_u8(&mut raw, h + 1, edge, -(h as isize), 0, (h + 1) as isize);
        ters(&mut l, &raw, 2 * h);
        dy <<= 1;
    } else {
        let s = if enable {
            get_filter_strength(w + h, 180 - angle, is_sm)
        } else {
            0
        };
        if s > 0 {
            let mut raw = [0u8; 80];
            kenar_suz_u8(
                &mut raw,
                h,
                h.saturating_sub(max_height) as isize,
                h as isize,
                edge,
                -(h as isize),
                0,
                (h + 1) as isize,
                s,
            );
            raw[h] = tl;
            ters(&mut l, &raw, h);
        } else {
            let s0 = edge.topleft - h;
            ters(&mut l, &edge.bytes[s0..=edge.topleft], h);
        }
    }
    t[TB] = tl;
    l[0] = tl;

    let inc_x = 1 + isize::from(up_a);
    let up_l_kay = u32::from(up_l);
    // Sütun başı sol tablo indisi (`q = 1 + up_l + ((−(x+1)·dy) >> 6)`) ve ağırlıklar.
    let mut qcol = [0u8; 80];
    let mut wy0 = [0u8; 80];
    let mut wy1 = [0u8; 80];
    for k in 0..w {
        let yk = -((k as i32) + 1) * dy;
        qcol[k] = (1 + i32::from(up_l) + (yk >> 6)) as u8;
        let f = (yk & 0x3E) as u8;
        wy1[k] = f;
        wy0[k] = 64 - f;
    }
    let tab = uint8x16x4_t(yukle(&l, 0), yukle(&l, 16), yukle(&l, 32), yukle(&l, 48));
    let tab5 = yukle(&l, 64);
    let serit = load_u8x16(&SERIT);
    let bir = vdupq_n_u8(1);
    let n = w.min(16);

    let mut xpos = (inc_x << 6) - dx as isize;
    for y in 0..h {
        let bx0 = xpos >> 6;
        let fx = (xpos & 0x3E) as u8;
        let w0x = vdupq_n_u8(64 - fx);
        let w1x = vdupq_n_u8(fx);
        let yv = vdupq_n_u8(((y as u32) << up_l_kay) as u8);
        let off = y * stride;
        let mut x = 0usize;
        while x < w {
            let bf = bx0 + x as isize * inc_x;
            let bl = bf + (n as isize - 1) * inc_x;
            let ust = |t: &[u8]| -> (uint8x16_t, uint8x16_t) {
                let idx = (TB as isize + bf) as usize;
                if inc_x == 1 {
                    (yukle(t, idx), yukle(t, idx + 1))
                } else {
                    let r0 = yukle(t, idx);
                    let r1 = yukle(t, idx + 16);
                    (vuzp1q_u8(r0, r1), vuzp2q_u8(r0, r1))
                }
            };
            let out = if bf >= 0 {
                let (b0, b1) = ust(&t);
                ara(b0, b1, w0x, w1x)
            } else {
                let idx = vaddq_u8(yukle(&qcol, x), yv);
                let s = ara(
                    topla(tab, tab5, idx),
                    topla(tab, tab5, vaddq_u8(idx, bir)),
                    yukle(&wy0, x),
                    yukle(&wy1, x),
                );
                if bl < 0 {
                    s
                } else {
                    let (b0, b1) = ust(&t);
                    let u = ara(b0, b1, w0x, w1x);
                    let k = ((-bf) + inc_x - 1) / inc_x;
                    vbslq_u8(vcltq_u8(serit, vdupq_n_u8(k as u8)), s, u)
                }
            };
            yaz(dst, off + x, n, out);
            x += 16;
        }
        xpos -= dx as isize;
    }
}

/// Yazmaçtaki `16` baytlık kenar çizgisinde `5` musluklu süzgeç (dav1d
/// `filter_edge` çekirdeği); şerit `j`, `x[j-2..=j+2]`'den hesaplanır
/// (uçlardaki `2` şerit sıfırla beslenir, kullanılmaz).
#[target_feature(enable = "neon")]
#[inline]
fn suz_yazmac(x: uint8x16_t, strength: usize) -> uint8x16_t {
    let z = vdupq_n_u8(0);
    let b = vextq_u8::<15>(z, x);
    let d = vextq_u8::<1>(x, z);
    let c = x;
    match strength {
        1 => {
            let lo = vaddq_u16(
                vaddl_u8(vget_low_u8(b), vget_low_u8(d)),
                vshll_n_u8::<1>(vget_low_u8(c)),
            );
            let hi = vaddq_u16(vaddl_high_u8(b, d), vshll_high_n_u8::<1>(c));
            vrshrn_high_n_u16::<2>(vrshrn_n_u16::<2>(lo), hi)
        }
        2 => {
            let lo = vmlal_u8(
                vmulq_n_u16(vaddl_u8(vget_low_u8(b), vget_low_u8(d)), 5),
                vget_low_u8(c),
                vdup_n_u8(6),
            );
            let hi = vmlal_high_u8(vmulq_n_u16(vaddl_high_u8(b, d), 5), c, vdupq_n_u8(6));
            vrshrn_high_n_u16::<4>(vrshrn_n_u16::<4>(lo), hi)
        }
        _ => {
            let a = vextq_u8::<14>(z, x);
            let e = vextq_u8::<2>(x, z);
            let lo = vaddq_u16(
                vaddl_u8(vget_low_u8(a), vget_low_u8(e)),
                vshlq_n_u16::<1>(vaddw_u8(
                    vaddl_u8(vget_low_u8(b), vget_low_u8(c)),
                    vget_low_u8(d),
                )),
            );
            let hi = vaddq_u16(
                vaddl_high_u8(a, e),
                vshlq_n_u16::<1>(vaddw_high_u8(vaddl_high_u8(b, c), d)),
            );
            vrshrn_high_n_u16::<3>(vrshrn_n_u16::<3>(lo), hi)
        }
    }
}

/// Yazmaçtaki kenar çizgisinde yukarı örnekleme ara değeri (dav1d
/// `upsample_edge`): şerit `j` = `clip((9·(x[j]+x[j+1]) − x[j−1] − x[j+2] + 8) >> 4)`.
#[target_feature(enable = "neon")]
#[inline]
fn yukari_yazmac(x: uint8x16_t) -> uint8x16_t {
    let z = vdupq_n_u8(0);
    let a = vextq_u8::<15>(z, x);
    let c = vextq_u8::<1>(x, z);
    let d = vextq_u8::<2>(x, z);
    let s_lo = vsubq_s16(
        vreinterpretq_s16_u16(vmulq_n_u16(vaddl_u8(vget_low_u8(x), vget_low_u8(c)), 9)),
        vreinterpretq_s16_u16(vaddl_u8(vget_low_u8(a), vget_low_u8(d))),
    );
    let s_hi = vsubq_s16(
        vreinterpretq_s16_u16(vmulq_n_u16(vaddl_high_u8(x, c), 9)),
        vreinterpretq_s16_u16(vaddl_high_u8(a, d)),
    );
    vqrshrun_high_n_s16::<4>(vqrshrun_n_s16::<4>(s_lo), s_hi)
}

/// `i16x8` → `u8x16` (iki yarı, kesme).
#[target_feature(enable = "neon")]
#[inline]
fn dar(lo: int16x8_t, hi: int16x8_t) -> uint8x16_t {
    vreinterpretq_u8_s8(vmovn_high_s16(vmovn_s16(lo), hi))
}

/// `Z2` 4x4, kenar yazmaçta: kenar tek `16` baytlık yüklemeyle alınır
/// (şerit `j` = sol-üstten `j − 8` konum), süzgeç / yukarı örnekleme
/// yazmaçta yapılır, `16` piksel tek `tbl` toplamasıyla hesaplanır.
/// Kenar tamponu `topleft ± 8` aralığını kapsamıyorsa `false` (genel yol).
#[target_feature(enable = "neon")]
fn z2_4x4(
    dst: &mut [u8],
    stride: usize,
    edge: Edge<'_>,
    angle_in: usize,
    max_width: usize,
    max_height: usize,
) -> bool {
    const W: usize = 4;
    const H: usize = 4;
    // Üst çizgi: konum `clamp(p, 0, W)`; sol çizgi: `clamp(p, −H, 0)`.
    const IDX_UST: [u8; 16] = [8, 8, 8, 8, 8, 8, 8, 8, 8, 9, 10, 11, 12, 12, 12, 12];
    const IDX_SOL: [u8; 16] = [4, 4, 4, 4, 4, 5, 6, 7, 8, 8, 8, 8, 8, 8, 8, 8];
    // Şerit `4r + c`: `r + 1`, `r`, `c`, `c + 1`.
    const R1: [i16; 16] = [1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4];
    const C0: [i16; 8] = [0, 1, 2, 3, 0, 1, 2, 3];
    const C1: [i16; 8] = [1, 2, 3, 4, 1, 2, 3, 4];
    let tl_i = edge.topleft;
    if tl_i < 8 || edge.bytes.len() < tl_i + 8 {
        return false;
    }
    let angle = angle_in & 511;
    let is_sm = ((angle_in >> 9) & 1) == 1;
    let enable = (angle_in >> 10) != 0;
    let mut dy = i32::from(DR_INTRA_DERIVATIVE[(angle - 90) >> 1]);
    let mut dx = i32::from(DR_INTRA_DERIVATIVE[(180 - angle) >> 1]);
    let up_l = enable && get_upsample(W + H, 180 - angle, is_sm);
    let up_a = enable && get_upsample(W + H, angle - 90, is_sm);

    let v = yukle(edge.bytes, tl_i - 8);
    let serit = load_u8x16(&SERIT);
    let sifir = vdupq_n_u8(0);
    let ust = vqtbl1q_u8(v, load_u8x16(&IDX_UST));
    let sol = vqtbl1q_u8(v, load_u8x16(&IDX_SOL));

    // Üst tablo yarısı (`tab.1`): şerit `k` = üst konum `k` (`0` sol-üst).
    let tab1 = if up_a {
        dx <<= 1;
        vzip2q_u8(ust, yukari_yazmac(ust))
    } else {
        let s = if enable {
            get_filter_strength(W + H, angle - 90, is_sm)
        } else {
            0
        };
        let e = if s > 0 {
            // Konum `1..=lim` süzülür (`lim = min(W, max_width)`), sol-üst ham.
            let lim = W.min(max_width) as u8;
            let m = vcltq_u8(vsubq_u8(serit, vdupq_n_u8(9)), vdupq_n_u8(lim));
            vbslq_u8(m, suz_yazmac(ust, s), ust)
        } else {
            ust
        };
        vextq_u8::<8>(e, sifir)
    };
    // Sol tablo yarısı (`tab.0`): şerit `16 − q` = sol konum `−q`.
    let tab0 = if up_l {
        dy <<= 1;
        vzip1q_u8(sol, yukari_yazmac(sol))
    } else {
        let s = if enable {
            get_filter_strength(W + H, 180 - angle, is_sm)
        } else {
            0
        };
        let e = if s > 0 {
            // Ham sol indis `i ∈ [lim_from, H)` süzülür; şerit `8 − H + i`.
            let lim_from = H.saturating_sub(max_height) as u8;
            let m = vcltq_u8(
                vsubq_u8(serit, vdupq_n_u8(8 - H as u8 + lim_from)),
                vdupq_n_u8(H as u8 - lim_from),
            );
            vbslq_u8(m, suz_yazmac(sol, s), sol)
        } else {
            sol
        };
        vextq_u8::<8>(sifir, e)
    };
    let tab = uint8x16x2_t(tab0, tab1);

    // Piksel indisleri (`i16`, iki yarı: satır 0–1, 2–3).
    let inc_x = 1 + i16::from(up_a);
    let c0 = vshlq_s16(load_i16x8(&C0), vdupq_n_s16(i16::from(up_a)));
    let c1 = load_i16x8(&C1);
    let yk = vmulq_s16(c1, vdupq_n_s16(-(dy as i16)));
    let qk = vaddq_s16(vshrq_n_s16::<6>(yk), vdupq_n_s16(1 + i16::from(up_l)));
    let fy = vandq_s16(yk, vdupq_n_s16(0x3E));
    let yari = |r1: int16x8_t| -> (int16x8_t, int16x8_t, int16x8_t) {
        let xpos = vmlsq_s16(vdupq_n_s16(inc_x << 6), r1, vdupq_n_s16(dx as i16));
        let bf = vaddq_s16(vshrq_n_s16::<6>(xpos), c0);
        let ust_m = vcgezq_s16(bf);
        // `r << up_l` = `(r + 1 − 1) << up_l`.
        let r = vshlq_s16(vsubq_s16(r1, vdupq_n_s16(1)), vdupq_n_s16(i16::from(up_l)));
        let q = vaddq_s16(qk, r);
        let i0 = vbslq_s16(
            ust_m,
            vaddq_s16(bf, vdupq_n_s16(16)),
            vsubq_s16(vdupq_n_s16(16), q),
        );
        let d = vbslq_s16(ust_m, vdupq_n_s16(1), vdupq_n_s16(-1));
        let w1 = vbslq_s16(ust_m, vandq_s16(xpos, vdupq_n_s16(0x3E)), fy);
        (i0, d, w1)
    };
    let (i0a, da, w1a) = yari(load_i16x8(chunk::<i16, 8>(&R1, 0)));
    let (i0b, db, w1b) = yari(load_i16x8(chunk::<i16, 8>(&R1, 8)));
    let i0 = dar(i0a, i0b);
    let i1 = vaddq_u8(i0, dar(da, db));
    let w1 = dar(w1a, w1b);
    let w0 = vsubq_u8(vdupq_n_u8(64), w1);
    let out = ara(vqtbl2q_u8(tab, i0), vqtbl2q_u8(tab, i1), w0, w1);
    yaz_4x4(dst, stride, out);
    true
}

/// `Z1` / `Z3` 4x4 piksel toplama (şerit `4r + c`). Adım `k` için konum
/// `pos = carpan·d`, taban `pos >> 6`, kesir `pos & 0x3E`; adım içi indis
/// `i = taban + kay·inc`, okunan değerler `l[min(i, mx)]`, `l[min(i + 1, mx)]`
/// (`mx` ötesi dolgu). `l[i]`, `tab` şeridi `bas + yon·i`'dedir.
#[target_feature(enable = "neon")]
#[inline]
fn z13_topla(
    tab: uint8x16x2_t,
    carpan: [int16x8_t; 2],
    kay: [int16x8_t; 2],
    d: i32,
    inc_kay: i16,
    mx: i16,
    bas: i16,
    yon_eksi: bool,
) -> uint8x16_t {
    let yari = |carpan: int16x8_t, kay: int16x8_t| -> (int16x8_t, int16x8_t, int16x8_t) {
        let pos = vmulq_s16(carpan, vdupq_n_s16(d as i16));
        let i = vaddq_s16(vshrq_n_s16::<6>(pos), vshlq_s16(kay, vdupq_n_s16(inc_kay)));
        let m = vdupq_n_s16(mx);
        let i0 = vminq_s16(i, m);
        let i1 = vminq_s16(vaddq_s16(i, vdupq_n_s16(1)), m);
        let b = vdupq_n_s16(bas);
        let (s0, s1) = if yon_eksi {
            (vsubq_s16(b, i0), vsubq_s16(b, i1))
        } else {
            (vaddq_s16(b, i0), vaddq_s16(b, i1))
        };
        (s0, s1, vandq_s16(pos, vdupq_n_s16(0x3E)))
    };
    let (a0, a1, af) = yari(carpan[0], kay[0]);
    let (b0, b1, bf) = yari(carpan[1], kay[1]);
    let w1 = dar(af, bf);
    ara(
        vqtbl2q_u8(tab, dar(a0, b0)),
        vqtbl2q_u8(tab, dar(a1, b1)),
        vsubq_u8(vdupq_n_u8(64), w1),
        w1,
    )
}

/// 4x4 çıktı vektörünü (`şerit 4r + c`) dört satıra yazar.
#[target_feature(enable = "neon")]
#[inline]
fn yaz_4x4(dst: &mut [u8], stride: usize, out: uint8x16_t) {
    let o = vreinterpretq_u32_u8(out);
    let satirlar = [
        vgetq_lane_u32::<0>(o),
        vgetq_lane_u32::<1>(o),
        vgetq_lane_u32::<2>(o),
        vgetq_lane_u32::<3>(o),
    ];
    for (r, d) in satirlar.iter().enumerate() {
        let off = r * stride;
        dst[off..off + 4].copy_from_slice(&d.to_le_bytes());
    }
}

/// Şerit `4r + c` için `r + 1`, `r`, `c`, `c + 1` (`i16`, iki yarı).
const R1_4X4: [i16; 16] = [1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4];
const R0_4X4: [i16; 16] = [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3];
const C0_4X4: [i16; 16] = [0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3];
const C1_4X4: [i16; 16] = [1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4];
/// Kenar çizgisi: şerit `j` → `clamp(j, 4, 12)` (`9` konum, iki yanda `2`'şer
/// süzgeç payı).
const IDX_4_12: [u8; 16] = [4, 4, 4, 4, 4, 5, 6, 7, 8, 9, 10, 11, 12, 12, 12, 12];

#[target_feature(enable = "neon")]
#[inline]
fn yukle_i16x2(c: &[i16; 16]) -> [int16x8_t; 2] {
    [
        load_i16x8(chunk::<i16, 8>(c, 0)),
        load_i16x8(chunk::<i16, 8>(c, 8)),
    ]
}

/// `Z1` 4x4, kenar yazmaçta (şerit `j` = sol-üstten `j − 4` konum; üst konum
/// `0..=8`). Kenar tamponu kapsamıyorsa `false`.
#[target_feature(enable = "neon")]
fn z1_4x4(dst: &mut [u8], stride: usize, edge: Edge<'_>, angle_in: usize) -> bool {
    let tl_i = edge.topleft;
    if tl_i < 4 || edge.bytes.len() < tl_i + 12 {
        return false;
    }
    let angle = angle_in & 511;
    let is_sm = ((angle_in >> 9) & 1) == 1;
    let enable = (angle_in >> 10) != 0;
    let mut dx = i32::from(DR_INTRA_DERIVATIVE[angle >> 1]);
    let x = vqtbl1q_u8(yukle(edge.bytes, tl_i - 4), load_u8x16(&IDX_4_12));
    let sifir = vdupq_n_u8(0);
    // `t[i]` (`i ≤ mx`): yukarı örneklemede `zip(x, u)` şeridi `10 + i`,
    // değilse `e` şeridi `5 + i` (konum `i + 1`).
    let (tab, inc_kay, mx, bas) = if enable && get_upsample(8, 90 - angle, is_sm) {
        dx <<= 1;
        let u = yukari_yazmac(x);
        (uint8x16x2_t(vzip1q_u8(x, u), vzip2q_u8(x, u)), 1, 14, 10)
    } else {
        let s = if enable {
            get_filter_strength(8, 90 - angle, is_sm)
        } else {
            0
        };
        let e = if s > 0 { suz_yazmac(x, s) } else { x };
        (uint8x16x2_t(e, sifir), 0, 7, 5)
    };
    let out = z13_topla(
        tab,
        yukle_i16x2(&R1_4X4),
        yukle_i16x2(&C0_4X4),
        dx,
        inc_kay,
        mx,
        bas,
        false,
    );
    yaz_4x4(dst, stride, out);
    true
}

/// `Z3` 4x4, kenar yazmaçta (şerit `j` = sol-üstten `j − 12` konum; sol konum
/// `−8..=0`). Kenar tamponu kapsamıyorsa `false`.
#[target_feature(enable = "neon")]
fn z3_4x4(dst: &mut [u8], stride: usize, edge: Edge<'_>, angle_in: usize) -> bool {
    let tl_i = edge.topleft;
    if tl_i < 12 || edge.bytes.len() < tl_i + 4 {
        return false;
    }
    let angle = angle_in & 511;
    let is_sm = ((angle_in >> 9) & 1) == 1;
    let enable = (angle_in >> 10) != 0;
    let mut dy = i32::from(DR_INTRA_DERIVATIVE[(270 - angle) >> 1]);
    let x = vqtbl1q_u8(yukle(edge.bytes, tl_i - 12), load_u8x16(&IDX_4_12));
    let sifir = vdupq_n_u8(0);
    // `l[i]` (sol piksel `i`, konum `−1 − i`): yukarı örneklemede `zip(x, u)`
    // şeridi `22 − i`, değilse `e` şeridi `11 − i`.
    let (tab, inc_kay, mx, bas) = if enable && get_upsample(8, angle - 180, is_sm) {
        dy <<= 1;
        let u = yukari_yazmac(x);
        (uint8x16x2_t(vzip1q_u8(x, u), vzip2q_u8(x, u)), 1, 14, 22)
    } else {
        let s = if enable {
            get_filter_strength(8, angle - 180, is_sm)
        } else {
            0
        };
        let e = if s > 0 { suz_yazmac(x, s) } else { x };
        (uint8x16x2_t(e, sifir), 0, 7, 11)
    };
    let out = z13_topla(
        tab,
        yukle_i16x2(&C1_4X4),
        yukle_i16x2(&R0_4X4),
        dy,
        inc_kay,
        mx,
        bas,
        true,
    );
    yaz_4x4(dst, stride, out);
    true
}

/// `8x8` bayt devriği: `c[k]` sütunları → satırlar.
#[target_feature(enable = "neon")]
#[inline]
fn devrik8(c: [uint8x8_t; 8]) -> [uint8x8_t; 8] {
    let p0 = vtrn1_u8(c[0], c[1]);
    let p1 = vtrn2_u8(c[0], c[1]);
    let p2 = vtrn1_u8(c[2], c[3]);
    let p3 = vtrn2_u8(c[2], c[3]);
    let p4 = vtrn1_u8(c[4], c[5]);
    let p5 = vtrn2_u8(c[4], c[5]);
    let p6 = vtrn1_u8(c[6], c[7]);
    let p7 = vtrn2_u8(c[6], c[7]);
    let u = vreinterpret_u16_u8;
    let q0 = vtrn1_u16(u(p0), u(p2));
    let q2 = vtrn2_u16(u(p0), u(p2));
    let q1 = vtrn1_u16(u(p1), u(p3));
    let q3 = vtrn2_u16(u(p1), u(p3));
    let q4 = vtrn1_u16(u(p4), u(p6));
    let q6 = vtrn2_u16(u(p4), u(p6));
    let q5 = vtrn1_u16(u(p5), u(p7));
    let q7 = vtrn2_u16(u(p5), u(p7));
    let v = vreinterpret_u32_u16;
    let b = |x| vreinterpret_u8_u32(x);
    [
        b(vtrn1_u32(v(q0), v(q4))),
        b(vtrn1_u32(v(q1), v(q5))),
        b(vtrn1_u32(v(q2), v(q6))),
        b(vtrn1_u32(v(q3), v(q7))),
        b(vtrn2_u32(v(q0), v(q4))),
        b(vtrn2_u32(v(q1), v(q5))),
        b(vtrn2_u32(v(q2), v(q6))),
        b(vtrn2_u32(v(q3), v(q7))),
    ]
}

/// `5` musluklu süzgeç, şerit `j` = süzülmüş `v[j + 2]` (musluklar `ext(v0, v1, 0..=4)`).
#[target_feature(enable = "neon")]
#[inline]
fn suz5_ext(v0: uint8x16_t, v1: uint8x16_t, strength: usize) -> uint8x16_t {
    suz5(
        v0,
        vextq_u8::<1>(v0, v1),
        vextq_u8::<2>(v0, v1),
        vextq_u8::<3>(v0, v1),
        vextq_u8::<4>(v0, v1),
        strength,
    )
}

/// `Z3` orta blok (`W, H ∈ {4, 8, 16}`, 4x4 dışı) yazmaç gövdesi: sol kenar
/// `l[0..32]` iki yazmaçta (`m`'yi aşan şeritler dolgu), sütun başına iki `tbx`
/// toplaması + ara değer (taban `m`'yi aşınca dolgu, dal yok), `8x8` bayt devriği.
/// Kenar tamponu `topleft − 32` gerisini kapsamıyorsa genel yol.
#[target_feature(enable = "neon")]
#[inline(never)]
fn z3_orta<const W: usize, const H: usize>(
    dst: &mut [u8],
    stride: usize,
    edge: Edge<'_>,
    angle_in: usize,
) {
    let tl_i = edge.topleft;
    if tl_i < 32 {
        return z3_genel(dst, stride, edge, W, H, angle_in);
    }
    let angle = angle_in & 511;
    let is_sm = ((angle_in >> 9) & 1) == 1;
    let enable = (angle_in >> 10) != 0;
    let mut dy = i32::from(DR_INTRA_DERIVATIVE[(270 - angle) >> 1]);
    let upsample = enable && get_upsample(W + H, angle - 180, is_sm);
    let strength = if enable && !upsample {
        get_filter_strength(W + H, angle - 180, is_sm)
    } else {
        0
    };
    // `R[k]` = sol piksel `clamp(k, −1, mp)` (`−1` = sol-üst), `R[kb..kb + 16]`
    // tek `tbx` ile: tablo `edge[tl − 32 .. tl]`, indis `31 − k`, `32` → sol-üst.
    let et = uint8x16x2_t(yukle(edge.bytes, tl_i - 32), yukle(edge.bytes, tl_i - 16));
    let tlv = vdupq_n_u8(edge.bytes[tl_i]);
    let mp = H + W.min(H) - 1;
    let s8 = vreinterpretq_s8_u8(load_u8x16(&SERIT));
    let r = |kb: i8| -> uint8x16_t {
        let k = vaddq_s8(s8, vdupq_n_s8(kb));
        let c = vmaxq_s8(vminq_s8(k, vdupq_n_s8(mp as i8)), vdupq_n_s8(-1));
        vqtbx2q_u8(tlv, et, vsubq_u8(vdupq_n_u8(31), vreinterpretq_u8_s8(c)))
    };
    // `l[i]` = sol piksel `i`, süzülmüş / yukarı örneklenmiş; `m` son geçerli indis.
    let (l0, l1, m, inc) = if upsample {
        // `l[2j] = R[j]`, `l[2j+1] = (9·(R[j] + R[j+1]) − R[j−1] − R[j+2] + 8) >> 4`.
        let (r0, r1) = (r(-2), r(14));
        let x = vextq_u8::<2>(r0, r1);
        let u = yukari4(
            vextq_u8::<1>(r0, r1),
            x,
            vextq_u8::<3>(r0, r1),
            vextq_u8::<4>(r0, r1),
        );
        dy <<= 1;
        (vzip1q_u8(x, u), vzip2q_u8(x, u), 2 * (W + H) - 2, 2usize)
    } else if strength > 0 {
        let (r0, r1) = (r(-2), r(14));
        let a = suz5_ext(r0, r1, strength);
        let b = if W + H > 16 {
            suz5_ext(r1, r(30), strength)
        } else {
            vdupq_n_u8(0)
        };
        (a, b, W + H - 1, 1usize)
    } else {
        (r(0), r(16), mp, 1usize)
    };
    let fill_v = vqtbl2q_u8(uint8x16x2_t(l0, l1), vdupq_n_u8(m as u8));
    let s = load_u8x16(&SERIT);
    let fv = fill_v;
    let mv = vdupq_n_u8(m as u8);
    let tab = uint8x16x2_t(
        vbslq_u8(vcgtq_u8(s, mv), fv, l0),
        vbslq_u8(vcgtq_u8(vaddq_u8(s, vdupq_n_u8(16)), mv), fv, l1),
    );
    // `32`'yi aşan indis dolgu.
    z3_satir(dst, stride, W, H, dy, inc, |i| vqtbx2q_u8(fv, tab, i));
}

/// `Z3` (`180 < açı < 270`), 8 bpc.
#[target_feature(enable = "neon")]
pub(super) fn z3(
    dst: &mut [u8],
    stride: usize,
    edge: Edge<'_>,
    w: usize,
    h: usize,
    angle_in: usize,
) {
    // İnce dağıtıcı (yalnız kuyruk çağrıları): genel yol ayrı işlevde, yazmaç
    // saklama / yığın çerçevesi yalnız orada.
    match (w, h) {
        (4, 4) if z3_4x4(dst, stride, edge, angle_in) => {}
        (4, 8) => z3_orta::<4, 8>(dst, stride, edge, angle_in),
        (4, 16) => z3_orta::<4, 16>(dst, stride, edge, angle_in),
        (8, 4) => z3_orta::<8, 4>(dst, stride, edge, angle_in),
        (8, 8) => z3_orta::<8, 8>(dst, stride, edge, angle_in),
        (8, 16) => z3_orta::<8, 16>(dst, stride, edge, angle_in),
        (16, 4) => z3_orta::<16, 4>(dst, stride, edge, angle_in),
        (16, 8) => z3_orta::<16, 8>(dst, stride, edge, angle_in),
        (16, 16) => z3_orta::<16, 16>(dst, stride, edge, angle_in),
        _ => z3_genel(dst, stride, edge, w, h, angle_in),
    }
}

/// `Z3` satır gövdesi (dav1d `ipred_z3_fill1` / `fill2` düzeni, devrik yok). `t` =
/// tablo `tbx`'i (tablo dışı indis dolgu). `16` sütunluk parçada sütun `x` tabanı /
/// kesri bir kez (`ypos = (x + 1)·dy`); satır `y` = `l[taban + inc·y]`,
/// `l[taban + inc·y + 1]` ara değeri. `inc = 1`'de satır `y + 1`'in ilk toplaması satır
/// `y`'nin ikincisidir: satır başına tek `tbx`.
#[target_feature(enable = "neon")]
#[inline]
fn z3_satir(
    dst: &mut [u8],
    stride: usize,
    w: usize,
    h: usize,
    dy: i32,
    inc: usize,
    t: impl Fn(uint8x16_t) -> uint8x16_t,
) {
    let s = load_u8x16(&SERIT);
    let bir = vdupq_n_u8(1);
    let mut cx = 0;
    while cx < w {
        // `(x + 1)·dy ≤ 64·1023` `u16`'ya sığar; taban doygun (`uqshrn`), tablo dışı dolgu.
        let b = vdupq_n_u16((cx + 1) as u16);
        let y0 = vmulq_n_u16(vaddq_u16(vmovl_u8(vget_low_u8(s)), b), dy as u16);
        let y1 = vmulq_n_u16(vaddq_u16(vmovl_high_u8(s), b), dy as u16);
        let mut i = vqshrn_high_n_u16::<6>(vqshrn_n_u16::<6>(y0), y1);
        let f = vandq_u8(vmovn_high_u16(vmovn_u16(y0), y1), vdupq_n_u8(0x3E));
        let nf = vsubq_u8(vdupq_n_u8(64), f);
        let mut v0 = t(i);
        for y in 0..h {
            let v1 = if inc == 1 {
                i = vqaddq_u8(i, bir);
                t(i)
            } else {
                let v1 = t(vqaddq_u8(i, bir));
                i = vqaddq_u8(i, vdupq_n_u8(2));
                v1
            };
            let o = ara(v0, v1, nf, f);
            let off = y * stride + cx;
            if w >= 16 {
                store_u8x16(chunk_mut::<u8, 16>(dst, off), o);
            } else {
                yaz8(dst, off, w, vget_low_u8(o));
            }
            v0 = if inc == 1 { v1 } else { t(i) };
        }
        cx += 16;
    }
}

/// `Z3` genel yol (büyük bloklar; kenar tamponu dar olduğunda tüm boylar).
#[target_feature(enable = "neon")]
#[inline(never)]
fn z3_genel(dst: &mut [u8], stride: usize, edge: Edge<'_>, w: usize, h: usize, angle_in: usize) {
    let angle = angle_in & 511;
    let is_sm = ((angle_in >> 9) & 1) == 1;
    let enable = (angle_in >> 10) != 0;
    let mut dy = i32::from(DR_INTRA_DERIVATIVE[(270 - angle) >> 1]);
    let upsample = enable && get_upsample(w + h, angle - 180, is_sm);
    let strength = if enable && !upsample {
        get_filter_strength(w + h, angle - 180, is_sm)
    } else {
        0
    };
    // `l[i]` = sol piksel `i` (`edge[−1 − i]`), süzülmüş / yukarı örneklenmiş.
    let mut l = [0u8; 224];
    let (inc, m) = if upsample {
        let mut raw = [0u8; 64];
        kenar_yukari_u8(
            &mut raw,
            w + h,
            edge,
            -((w + h) as isize),
            w.saturating_sub(h) as isize,
            (w + h + 1) as isize,
        );
        let m = 2 * (w + h) - 2;
        ters(&mut l, &raw, m);
        dy <<= 1;
        (2usize, m)
    } else if strength > 0 {
        let mut raw = [0u8; 144];
        kenar_suz_u8(
            &mut raw,
            w + h,
            0,
            (w + h) as isize,
            edge,
            -((w + h) as isize),
            w.saturating_sub(h) as isize,
            (w + h + 1) as isize,
            strength,
        );
        let m = w + h - 1;
        ters(&mut l, &raw, m);
        (1usize, m)
    } else {
        let m = h + w.min(h) - 1;
        let s0 = edge.topleft - 1 - m;
        ters(&mut l, &edge.bytes[s0..edge.topleft], m);
        (1usize, m)
    };
    let fill = l[m];
    l[m + 1..(m + 49).max(64)].fill(fill);
    let fv = vdupq_n_u8(fill);
    // Satır yolu (dav1d `ipred_z3_fill1` `160 / 320 / 640:`): `m < 64` ve `inc = 1` iken
    // `l[0..64]` dört yazmaçta, devrik yok.
    if inc == 1 && m < 64 && w >= 8 {
        let tab = uint8x16x4_t(yukle(&l, 0), yukle(&l, 16), yukle(&l, 32), yukle(&l, 48));
        z3_satir(dst, stride, w, h, dy, 1, |i| vqtbx4q_u8(fv, tab, i));
        return;
    }

    let xg = w.min(8);
    let mut x = 0usize;
    while x < w {
        let mut y = 0usize;
        while y < h {
            let mut c = [vdupq_n_u8(0); 8];
            for k in 0..xg {
                let ypos = ((x + k + 1) as i32) * dy;
                let base = (ypos >> 6) as usize;
                c[k] = if base >= m {
                    fv
                } else {
                    let frac = (ypos & 0x3E) as u8;
                    let idx = (base + y * inc).min(m + 1);
                    let (b0, b1) = if inc == 1 {
                        (yukle(&l, idx), yukle(&l, idx + 1))
                    } else {
                        let r0 = yukle(&l, idx);
                        let r1 = yukle(&l, idx + 16);
                        (vuzp1q_u8(r0, r1), vuzp2q_u8(r0, r1))
                    };
                    ara(b0, b1, vdupq_n_u8(64 - frac), vdupq_n_u8(frac))
                };
            }
            let alt = devrik8([
                vget_low_u8(c[0]),
                vget_low_u8(c[1]),
                vget_low_u8(c[2]),
                vget_low_u8(c[3]),
                vget_low_u8(c[4]),
                vget_low_u8(c[5]),
                vget_low_u8(c[6]),
                vget_low_u8(c[7]),
            ]);
            for r in 0..h.min(8) {
                yaz8(dst, (y + r) * stride + x, xg, alt[r]);
            }
            if h >= 16 {
                let ust = devrik8([
                    vget_high_u8(c[0]),
                    vget_high_u8(c[1]),
                    vget_high_u8(c[2]),
                    vget_high_u8(c[3]),
                    vget_high_u8(c[4]),
                    vget_high_u8(c[5]),
                    vget_high_u8(c[6]),
                    vget_high_u8(c[7]),
                ]);
                for r in 0..8 {
                    yaz8(dst, (y + 8 + r) * stride + x, xg, ust[r]);
                }
            }
            y += 16;
        }
        x += xg;
    }
}

// ============================================================================
// Yönsüz 8 bpc (DC / V / H / LEFT / TOP / 128 / SMOOTH* / PAETH / FILTER) — dav1d
// `ipred_{dc,v,h,smooth,smooth_v,smooth_h,paeth,filter}_8bpc_neon` düzeni: `u8`
// şeritler; SMOOTH `.8h` mod `2^16` `mla` (`alt·256 + w·(üst − alt)` gerçek değeri
// `[0, 65 280]`) + `rshrn #8`, iki yön `uhadd` ile; PAETH `uabd` + `uqxtn`; FILTER
// `.8h` + `sqrshrun #4`.
// ============================================================================

use super::mem::{load_u8x8, load_u16x8};
use crate::dsp::ipred_tables::SM_WEIGHTS;
use core::arch::aarch64::{
    int16x4_t, uint16x8_t, vabdq_u8, vabdq_u16, vaddlv_u8, vaddlvq_u8, vaddlvq_u16, vandq_u8,
    vcleq_u8, vcombine_u8, vcreate_u8, vdup_laneq_s16, vdup_n_s16, vdup_n_u32, vdupq_lane_u8,
    vdupq_laneq_u16, vdupq_n_u16, vdupq_n_u32, vext_u8, vextq_s16, vextq_u16, vget_high_s16,
    vget_lane_s16, vget_lane_u32, vget_low_s16, vgetq_lane_s16, vhaddq_u16, vmlaq_lane_s16,
    vmlaq_u16, vmovl_u8, vmulq_lane_s16, vpadalq_u8, vpaddlq_u8, vqmovn_high_u16, vqmovn_u16,
    vreinterpret_u32_u8, vreinterpretq_u8_u32, vset_lane_s16, vsubl_high_u8, vsubl_u8,
};

/// Kenar tamponundan tek piksel (`rel`: sol-üste göre).
#[inline(always)]
fn k1(edge: Edge<'_>, rel: isize) -> u8 {
    edge.bytes[(edge.topleft as isize + rel) as usize]
}

/// `4` bayt, üst baytlar sıfır (`ldr s`).
#[target_feature(enable = "neon")]
#[inline]
fn k4z(edge: Edge<'_>, rel: isize) -> uint8x8_t {
    let o = (edge.topleft as isize + rel) as usize;
    vcreate_u8(u64::from(u32::from_le_bytes(*chunk::<u8, 4>(
        edge.bytes, o,
    ))))
}

/// `4` bayt iki kez (`ld1r {.2s}`).
#[target_feature(enable = "neon")]
#[inline]
fn k4d(edge: Edge<'_>, rel: isize) -> uint8x8_t {
    let o = (edge.topleft as isize + rel) as usize;
    vreinterpret_u8_u32(vdup_n_u32(u32::from_le_bytes(*chunk::<u8, 4>(
        edge.bytes, o,
    ))))
}

/// `4` bayt dört kez (`ld1r {.4s}`).
#[target_feature(enable = "neon")]
#[inline]
fn k4q(edge: Edge<'_>, rel: isize) -> uint8x16_t {
    let o = (edge.topleft as isize + rel) as usize;
    vreinterpretq_u8_u32(vdupq_n_u32(u32::from_le_bytes(*chunk::<u8, 4>(
        edge.bytes, o,
    ))))
}

#[target_feature(enable = "neon")]
#[inline]
fn k8(edge: Edge<'_>, rel: isize) -> uint8x8_t {
    let o = (edge.topleft as isize + rel) as usize;
    load_u8x8(chunk::<u8, 8>(edge.bytes, o))
}

#[target_feature(enable = "neon")]
#[inline]
fn k16(edge: Edge<'_>, rel: isize) -> uint8x16_t {
    yukle(edge.bytes, (edge.topleft as isize + rel) as usize)
}

/// Sol `[l3, l2, l1, l0]` (`×4`) → satır `r` = `l_r ×4` (`tbl`).
const SOL_4X4: [u8; 16] = [3, 3, 3, 3, 2, 2, 2, 2, 1, 1, 1, 1, 0, 0, 0, 0];
const W4: [u16; 4] = [
    SM_WEIGHTS[4] as u16,
    SM_WEIGHTS[5] as u16,
    SM_WEIGHTS[6] as u16,
    SM_WEIGHTS[7] as u16,
];
/// SMOOTH 4x4 ağırlıkları: satır çifti `0 | 1`, `2 | 3` ve sütun.
const SM8_V01: [u16; 8] = [W4[0], W4[0], W4[0], W4[0], W4[1], W4[1], W4[1], W4[1]];
const SM8_V23: [u16; 8] = [W4[2], W4[2], W4[2], W4[2], W4[3], W4[3], W4[3], W4[3]];
const SM8_H: [u16; 8] = [W4[0], W4[1], W4[2], W4[3], W4[0], W4[1], W4[2], W4[3]];

/// 4x4 yazımı (şerit `4r + c`); satırlar `split_at_mut` zinciriyle ayrılır.
#[target_feature(enable = "neon")]
#[inline]
fn yaz4(dst: &mut [u8], stride: usize, out: uint8x16_t) {
    let o = vreinterpretq_u32_u8(out);
    let (r0, k) = dst.split_at_mut(stride);
    let (r1, k) = k.split_at_mut(stride);
    let (r2, r3) = k.split_at_mut(stride);
    r0[..4].copy_from_slice(&vgetq_lane_u32::<0>(o).to_le_bytes());
    r1[..4].copy_from_slice(&vgetq_lane_u32::<1>(o).to_le_bytes());
    r2[..4].copy_from_slice(&vgetq_lane_u32::<2>(o).to_le_bytes());
    r3[..4].copy_from_slice(&vgetq_lane_u32::<3>(o).to_le_bytes());
}

/// PAETH (`16` şerit): `|üst − sk| ≤ |sol − sk|, |üst + sol − 2sk|` → sol;
/// `|sol − sk| ≤ |üst + sol − 2sk|` → üst; değilse sk. `pl` = `|üst − sk|`,
/// `tl2` = `2·sk` (`u16`).
#[target_feature(enable = "neon")]
#[inline]
fn paeth16(
    ust: uint8x16_t,
    sol: uint8x16_t,
    sk: uint8x16_t,
    pl: uint8x16_t,
    tl2: uint16x8_t,
) -> uint8x16_t {
    let pt = vabdq_u8(sol, sk);
    let lo = vabdq_u16(vaddl_u8(vget_low_u8(sol), vget_low_u8(ust)), tl2);
    let hi = vabdq_u16(vaddl_high_u8(sol, ust), tl2);
    let ptl = vqmovn_high_u16(vqmovn_u16(lo), hi);
    let m1 = vandq_u8(vcleq_u8(pl, pt), vcleq_u8(pl, ptl));
    let m2 = vcleq_u8(pt, ptl);
    vbslq_u8(m1, sol, vbslq_u8(m2, ust, sk))
}

/// Yönsüz 4x4 gövdeleri, 8 bpc (`MODE`: 0 DC, 1 V, 2 H, 3 LEFT, 4 TOP, 5 DC_128,
/// 9 SMOOTH, 10 SMOOTH_V, 11 SMOOTH_H, 12 PAETH). Kenar `[−4, 4]`; hedef `3·stride + 4`.
#[target_feature(enable = "neon")]
pub(super) fn yonsuz_4x4<const MODE: usize>(dst: &mut [u8], stride: usize, edge: Edge<'_>) {
    // Kipin okuma penceresi tek dilimle alınır (`topleft` sabit, uzunluk sabit):
    // gövdedeki okumaların sınır denetimleri derlemede katlanır.
    let edge = match MODE {
        0 | 9..=12 => Edge::new(chunk::<u8, 9>(edge.bytes, edge.topleft.wrapping_sub(4)), 4),
        1 | 4 => Edge::new(chunk::<u8, 5>(edge.bytes, edge.topleft), 0),
        2 | 3 => Edge::new(chunk::<u8, 5>(edge.bytes, edge.topleft.wrapping_sub(4)), 4),
        _ => edge,
    };
    let sol = || vqtbl1q_u8(k4q(edge, -4), load_u8x16(&SOL_4X4));
    let out = match MODE {
        0 => {
            let s = u32::from(vaddlv_u8(k4z(edge, -4))) + u32::from(vaddlv_u8(k4z(edge, 1)));
            vdupq_n_u8(((s + 4) >> 3) as u8)
        }
        1 => k4q(edge, 1),
        2 => sol(),
        3 => vdupq_n_u8(((u32::from(vaddlv_u8(k4z(edge, -4))) + 2) >> 2) as u8),
        4 => vdupq_n_u8(((u32::from(vaddlv_u8(k4z(edge, 1))) + 2) >> 2) as u8),
        5 => vdupq_n_u8(128),
        9..=11 => {
            let wh = load_u16x8(&SM8_H);
            // Dikey: `alt·256 + wv·(üst − alt)`; yatay: `sağ·256 + wh·(sol − sağ)`.
            let dikey = |alt: uint8x8_t| {
                let d = vsubl_u8(vget_low_u8(k4q(edge, 1)), alt);
                let b = vshll_n_u8::<8>(alt);
                (
                    vmlaq_u16(b, d, load_u16x8(&SM8_V01)),
                    vmlaq_u16(b, d, load_u16x8(&SM8_V23)),
                )
            };
            let yatay = |sag: uint8x16_t| {
                let l = sol();
                let b = vshll_n_u8::<8>(vget_low_u8(sag));
                (
                    vmlaq_u16(b, vsubl_u8(vget_low_u8(l), vget_low_u8(sag)), wh),
                    vmlaq_u16(b, vsubl_high_u8(l, sag), wh),
                )
            };
            let (a, b) = match MODE {
                10 => dikey(vdup_n_u8(k1(edge, -4))),
                11 => yatay(vdupq_n_u8(k1(edge, 4))),
                _ => {
                    let (v01, v23) = dikey(vdup_n_u8(k1(edge, -4)));
                    let (h01, h23) = yatay(vdupq_n_u8(k1(edge, 4)));
                    (vhaddq_u16(v01, h01), vhaddq_u16(v23, h23))
                }
            };
            vrshrn_high_n_u16::<8>(vrshrn_n_u16::<8>(a), b)
        }
        _ => {
            let t = k4q(edge, 1);
            let sk = vdupq_n_u8(k1(edge, 0));
            let tl2 = vshll_n_u8::<1>(vget_low_u8(sk));
            paeth16(t, sol(), sk, vabdq_u8(t, sk), tl2)
        }
    };
    yaz4(dst, stride, out);
}

/// FILTER `4x2` adımı (`.8h`): `sol` = `[p6, p5, p0, ·]`, `ust` = `p1..p4`.
/// Dönüş `sqrshrun #4` öncesi toplam.
#[target_feature(enable = "neon")]
#[inline]
fn suz8_4x2(f: &[int16x8_t; 7], ust: int16x4_t, sol: int16x4_t) -> int16x8_t {
    let mut a = vmulq_lane_s16::<0>(f[1], ust);
    a = vmlaq_lane_s16::<1>(a, f[2], ust);
    a = vmlaq_lane_s16::<2>(a, f[3], ust);
    a = vmlaq_lane_s16::<3>(a, f[4], ust);
    a = vmlaq_lane_s16::<2>(a, f[0], sol);
    a = vmlaq_lane_s16::<1>(a, f[5], sol);
    vmlaq_lane_s16::<0>(a, f[6], sol)
}

#[target_feature(enable = "neon")]
#[inline]
fn genis(v: uint8x8_t) -> int16x8_t {
    vreinterpretq_s16_u16(vmovl_u8(v))
}

/// FILTER 4x4, 8 bpc (`angle & 511` < 5). Kenar `[−4, 4]`.
#[target_feature(enable = "neon")]
pub(super) fn filter_4x4(dst: &mut [u8], stride: usize, edge: Edge<'_>, angle: usize) {
    let t = &super::ipred::FILTER_TAPS_NEON[angle & 511];
    let f: [int16x8_t; 7] = core::array::from_fn(|i| load_i16x8(&t[i]));
    // `x` = konum `−4..=3`; satır 0 | 1 sol `[l1, l0, sk, ·]` = konum `−2..=1`.
    let x = genis(k8(edge, -4));
    let ust = vget_low_s16(genis(k4d(edge, 1)));
    let a = vqrshrun_n_s16::<4>(suz8_4x2(&f, ust, vget_low_s16(vextq_s16::<2>(x, x))));
    // Satır 2 | 3: üst = satır 1, sol `[l3, l2, l1, ·]`.
    let b = vqrshrun_n_s16::<4>(suz8_4x2(&f, vget_high_s16(genis(a)), vget_low_s16(x)));
    yaz4(dst, stride, vcombine_u8(a, b));
}

// ---------------------------------------------------------------------------
// Genel gövde (`w × h`; 4x4 hafif yolda). Satır başına `N = max(W / 16, 1)` vektör
// (`W = 4` / `8`'de ilk vektörün alt baytları); PAETH `W ≤ 8` dav1d gibi satır paketli
// (`W = 4` dört, `W = 8` iki satır / vektör).
// ---------------------------------------------------------------------------

/// Satır yazımı: `W = 4` / `8` ilk vektörün alt baytları, diğerleri `N` vektör.
#[target_feature(enable = "neon")]
#[inline]
fn satir8<const W: usize, const N: usize>(r: &mut [u8], v: &[uint8x16_t; N]) {
    if W == 4 {
        let d = vgetq_lane_u32::<0>(vreinterpretq_u32_u8(v[0]));
        r[..4].copy_from_slice(&d.to_le_bytes());
    } else if W == 8 {
        store_u8x8(chunk_mut::<u8, 8>(r, 0), vget_low_u8(v[0]));
    } else {
        let (c, _) = r[..W].as_chunks_mut::<16>();
        for (d, &x) in c.iter_mut().zip(v) {
            store_u8x16(d, x);
        }
    }
}

/// `h` satırı sırayla `f(y, satır)` ile işler (ilk `h − 1` satır `chunks_exact_mut`).
#[inline(always)]
fn her_satir8(dst: &mut [u8], stride: usize, h: usize, mut f: impl FnMut(usize, &mut [u8])) {
    let (ilk, son) = dst.split_at_mut((h - 1) * stride);
    for (y, r) in ilk.chunks_exact_mut(stride).enumerate() {
        f(y, r);
    }
    f(h - 1, son);
}

/// Üst kenarın `N` vektörü (`W = 4`: dört kez, `W = 8`: iki kez).
#[target_feature(enable = "neon")]
#[inline]
fn ust8<const W: usize, const N: usize>(edge: Edge<'_>) -> [uint8x16_t; N] {
    let mut v = [vdupq_n_u8(0); N];
    for (i, x) in v.iter_mut().enumerate() {
        *x = match W {
            4 => k4q(edge, 1),
            8 => {
                let t = k8(edge, 1);
                vcombine_u8(t, t)
            }
            _ => k16(edge, 1 + 16 * i as isize),
        };
    }
    v
}

/// `n` piksellik kenar toplamı (`n ≤ 64`). Makro: satır içi kalsın.
macro_rules! topla8 {
    ($edge:expr, $rel:expr, $n:expr) => {{
        let (edge, rel, n): (Edge<'_>, isize, usize) = ($edge, $rel, $n);
        match n {
            4 => u32::from(vaddlv_u8(k4z(edge, rel))),
            8 => u32::from(vaddlv_u8(k8(edge, rel))),
            16 => u32::from(vaddlvq_u8(k16(edge, rel))),
            _ => {
                let mut a = vpaddlq_u8(k16(edge, rel));
                let mut i = 16;
                while i < n {
                    a = vpadalq_u8(a, k16(edge, rel + i as isize));
                    i += 16;
                }
                vaddlvq_u16(a)
            }
        }
    }};
}

/// DC / LEFT / TOP / DC_128 değeri (`MODE` 0, 3, 4, 5).
#[target_feature(enable = "neon")]
#[inline]
fn dc8_degeri<const MODE: usize, const W: usize>(edge: Edge<'_>, h: usize) -> u8 {
    match MODE {
        0 => {
            let mut dc =
                ((W + h) >> 1) as u32 + topla8!(edge, 1, W) + topla8!(edge, -(h as isize), h);
            dc >>= (W + h).trailing_zeros();
            if W != h {
                let mul = if W > h * 2 || h > W * 2 {
                    0x6667u32
                } else {
                    0xAAAB
                };
                dc = (dc * mul) >> 17;
            }
            dc as u8
        }
        3 => ((topla8!(edge, -(h as isize), h) + (h as u32 >> 1)) >> h.trailing_zeros()) as u8,
        4 => ((topla8!(edge, 1, W) + (W as u32 >> 1)) >> W.trailing_zeros()) as u8,
        _ => 128,
    }
}

/// V: üst satır her satıra.
#[target_feature(enable = "neon")]
#[inline(never)]
fn vert8_n<const W: usize, const N: usize>(
    dst: &mut [u8],
    stride: usize,
    edge: Edge<'_>,
    h: usize,
) {
    let v = ust8::<W, N>(edge);
    her_satir8(dst, stride, h, |_, r| satir8::<W, N>(r, &v));
}

/// DC / LEFT / TOP / DC_128 gövdesi.
#[target_feature(enable = "neon")]
#[inline(never)]
fn dc8_n<const MODE: usize, const W: usize, const N: usize>(
    dst: &mut [u8],
    stride: usize,
    edge: Edge<'_>,
    h: usize,
) {
    let v = [vdupq_n_u8(dc8_degeri::<MODE, W>(edge, h)); N];
    her_satir8(dst, stride, h, |_, r| satir8::<W, N>(r, &v));
}

/// Yönsüz genel gövdenin sabitleri (`N` `u8` vektör, `M` `u16` vektör / satır).
struct Yonsuz8<const N: usize, const M: usize> {
    ust: [uint8x16_t; N],
    /// PAETH `|üst − sk|`.
    pl: [uint8x16_t; N],
    /// SMOOTH_V / SMOOTH: `üst − alt` (`u16`, mod `2^16`).
    d: [uint16x8_t; M],
    /// SMOOTH_H / SMOOTH: sütun ağırlıkları.
    wx: [uint16x8_t; M],
    /// `alt·256`, `sağ·256`.
    ba: uint16x8_t,
    bs: uint16x8_t,
    sag: uint8x8_t,
    sk: uint8x16_t,
    tl2: uint16x8_t,
}

/// Bir satır: `l` = sol piksel yayılmış, `w` = satır ağırlığı yayılmış (`u16`).
#[target_feature(enable = "neon")]
#[inline]
fn yonsuz8_satir<const MODE: usize, const N: usize, const M: usize>(
    s: &Yonsuz8<N, M>,
    l: uint8x16_t,
    w: uint16x8_t,
) -> [uint8x16_t; N] {
    let mut r = s.ust;
    if MODE == 2 {
        return [l; N];
    }
    if MODE == 12 {
        for i in 0..N {
            r[i] = paeth16(s.ust[i], l, s.sk, s.pl[i], s.tl2);
        }
        return r;
    }
    let dl = vsubl_u8(vget_low_u8(l), s.sag);
    let mut a = s.d;
    for m in 0..M {
        a[m] = match MODE {
            10 => vmlaq_u16(s.ba, s.d[m], w),
            11 => vmlaq_u16(s.bs, s.wx[m], dl),
            _ => vhaddq_u16(vmlaq_u16(s.ba, s.d[m], w), vmlaq_u16(s.bs, s.wx[m], dl)),
        };
    }
    if M == 1 {
        let x = vrshrn_n_u16::<8>(a[0]);
        r[0] = vcombine_u8(x, x);
    } else {
        for i in 0..N {
            r[i] = vrshrn_high_n_u16::<8>(vrshrn_n_u16::<8>(a[2 * i]), a[2 * i + 1]);
        }
    }
    r
}

/// `G` satırlık grup: sol `lv` (şerit `7 − j` = satır `j`), ağırlık `wv` (şerit `j`);
/// her satırda şerit `7` / `0` yayılır, sonra vektörler bir şerit kaydırılır (`ext`):
/// satır gövdesi sabit, açılmasa da şerit seçim tablosu yok.
#[target_feature(enable = "neon")]
#[inline]
fn yonsuz8_grup<
    'a,
    const MODE: usize,
    const W: usize,
    const N: usize,
    const M: usize,
    const G: usize,
>(
    dst: &'a mut [u8],
    stride: usize,
    son: bool,
    s: &Yonsuz8<N, M>,
    mut lv: uint8x8_t,
    mut wv: uint16x8_t,
) -> &'a mut [u8] {
    let mut kalan = dst;
    if MODE != 12 {
        // SMOOTH* / H: döngü (açılmış biçim test17 / test55 SMOOTH'ta ölçülü kayıp).
        for j in 0..G {
            let r = if son && j + 1 == G {
                core::mem::take(&mut kalan)
            } else {
                let (r, k) = core::mem::take(&mut kalan).split_at_mut(stride);
                kalan = k;
                r
            };
            let l = vdupq_lane_u8::<7>(lv);
            let w = vdupq_laneq_u16::<0>(wv);
            lv = vext_u8::<7>(lv, lv);
            wv = vextq_u16::<1>(wv, wv);
            satir8::<W, N>(r, &yonsuz8_satir::<MODE, N, M>(s, l, w));
        }
        return kalan;
    }
    // PAETH: satırlar makroyla açılır (derleyici `G = 8` döngüsünü açmıyordu); satır `j`
    // solu `lv` şeridi `7 − j` (sabit şerit, `ext` zinciri yok).
    macro_rules! satir {
        ($j:literal) => {{
            let r = if son && $j + 1 == G {
                core::mem::take(&mut kalan)
            } else {
                let (r, k) = core::mem::take(&mut kalan).split_at_mut(stride);
                kalan = k;
                r
            };
            let l = vdupq_lane_u8::<{ 7 - $j }>(lv);
            let w = vdupq_laneq_u16::<$j>(wv);
            satir8::<W, N>(r, &yonsuz8_satir::<MODE, N, M>(s, l, w));
        }};
    }
    satir!(0);
    satir!(1);
    satir!(2);
    satir!(3);
    if G == 8 {
        satir!(4);
        satir!(5);
        satir!(6);
        satir!(7);
    }
    kalan
}

/// `SM_WEIGHTS[at..][..8]` (`u16`).
#[target_feature(enable = "neon")]
#[inline]
fn sm8(at: usize) -> uint16x8_t {
    vmovl_u8(load_u8x8(chunk::<u8, 8>(&SM_WEIGHTS, at)))
}

/// PAETH `W ≤ 8` paket indisleri: grup içi vektör `k` için sol (`u8x8` şerit `7 − j` =
/// satır `j`): `W = 4` dört satır, `W = 8` iki satır / vektör.
const SOL_P4: [[u8; 16]; 2] = [
    [7, 7, 7, 7, 6, 6, 6, 6, 5, 5, 5, 5, 4, 4, 4, 4],
    [3, 3, 3, 3, 2, 2, 2, 2, 1, 1, 1, 1, 0, 0, 0, 0],
];
const SOL_P8: [[u8; 16]; 4] = [
    [7, 7, 7, 7, 7, 7, 7, 7, 6, 6, 6, 6, 6, 6, 6, 6],
    [5, 5, 5, 5, 5, 5, 5, 5, 4, 4, 4, 4, 4, 4, 4, 4],
    [3, 3, 3, 3, 3, 3, 3, 3, 2, 2, 2, 2, 2, 2, 2, 2],
    [1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0],
];

/// `P = 16 / W` satırlık paket yazımı (`r` ilk satırdan başlar).
#[target_feature(enable = "neon")]
#[inline]
fn paket_yaz<const W: usize>(r: &mut [u8], stride: usize, v: uint8x16_t) {
    if W == 4 {
        let o = vreinterpretq_u32_u8(v);
        let d = [
            vgetq_lane_u32::<0>(o),
            vgetq_lane_u32::<1>(o),
            vgetq_lane_u32::<2>(o),
            vgetq_lane_u32::<3>(o),
        ];
        for (k, x) in d.iter().enumerate() {
            let at = k * stride;
            r[at..at + 4].copy_from_slice(&x.to_le_bytes());
        }
    } else {
        store_u8x8(chunk_mut::<u8, 8>(r, 0), vget_low_u8(v));
        store_u8x8(chunk_mut::<u8, 8>(r, stride), vget_high_u8(v));
    }
}

/// PAETH `W ≤ 8` paket gövdesi: sekiz (h = 4'te dört) satırlık grupta sol bir kez
/// yüklenir, vektör `k` (`P = 16 / W` satır) `tbl` ile yayılır. Gruplar tek döngü
/// yerinde (`split_at_mut`) ayrılır.
#[target_feature(enable = "neon")]
#[inline(never)]
fn paeth8_paket<const W: usize>(dst: &mut [u8], stride: usize, edge: Edge<'_>, h: usize) {
    let ust = ust8::<W, 1>(edge)[0];
    let sk = vdupq_n_u8(k1(edge, 0));
    let tl2 = vshll_n_u8::<1>(vget_low_u8(sk));
    let pl = vabdq_u8(ust, sk);
    let p = 16 / W;
    let gs = h.min(8);
    let ng = if h == 4 { 1 } else { h >> 3 };
    let mut kalan = dst;
    for g in 0..ng {
        let r = if g + 1 == ng {
            core::mem::take(&mut kalan)
        } else {
            let (r, k) = core::mem::take(&mut kalan).split_at_mut(gs * stride);
            kalan = k;
            r
        };
        let lv = if gs == 4 {
            vcombine_u8(k4d(edge, -4), vdup_n_u8(0))
        } else {
            vcombine_u8(k8(edge, -((g * 8 + 8) as isize)), vdup_n_u8(0))
        };
        for k in 0..gs / p {
            let si = if W == 4 { &SOL_P4[k] } else { &SOL_P8[k] };
            let l = vqtbl1q_u8(lv, load_u8x16(si));
            paket_yaz::<W>(
                &mut r[k * p * stride..],
                stride,
                paeth16(ust, l, sk, pl, tl2),
            );
        }
    }
}

/// H / SMOOTH / SMOOTH_V / SMOOTH_H / PAETH gövdesi.
#[target_feature(enable = "neon")]
#[inline(never)]
fn yonsuz8_n<const MODE: usize, const W: usize, const N: usize, const M: usize>(
    dst: &mut [u8],
    stride: usize,
    edge: Edge<'_>,
    h: usize,
) {
    let ust = if matches!(MODE, 9 | 10 | 12) {
        ust8::<W, N>(edge)
    } else {
        [vdupq_n_u8(0); N]
    };
    let s0 = vdupq_n_u16(0);
    let mut s = Yonsuz8 {
        ust,
        pl: ust,
        d: [s0; M],
        wx: [s0; M],
        ba: s0,
        bs: s0,
        sag: vdup_n_u8(0),
        sk: vdupq_n_u8(0),
        tl2: s0,
    };
    if matches!(MODE, 9 | 10) {
        let alt = vdupq_n_u8(k1(edge, -(h as isize)));
        s.ba = vshll_n_u8::<8>(vget_low_u8(alt));
        for m in 0..M {
            s.d[m] = if m % 2 == 0 {
                vsubl_u8(vget_low_u8(ust[m / 2]), vget_low_u8(alt))
            } else {
                vsubl_high_u8(ust[m / 2], alt)
            };
        }
    }
    if matches!(MODE, 9 | 11) {
        s.sag = vdup_n_u8(k1(edge, W as isize));
        s.bs = vshll_n_u8::<8>(s.sag);
        for m in 0..M {
            s.wx[m] = if W == 4 {
                load_u16x8(&SM8_H)
            } else {
                sm8(W + 8 * m)
            };
        }
    }
    if MODE == 12 {
        s.sk = vdupq_n_u8(k1(edge, 0));
        s.tl2 = vshll_n_u8::<1>(vget_low_u8(s.sk));
        for i in 0..N {
            s.pl[i] = vabdq_u8(ust[i], s.sk);
        }
    }
    if h == 4 {
        let lv = if MODE == 10 {
            vdup_n_u8(0)
        } else {
            k4d(edge, -4)
        };
        yonsuz8_grup::<MODE, W, N, M, 4>(dst, stride, true, &s, lv, sm8(4));
        return;
    }
    let mut kalan = dst;
    let mut g = 0;
    while g < h {
        let lv = if MODE == 10 {
            vdup_n_u8(0)
        } else {
            k8(edge, -((g + 8) as isize))
        };
        let wv = if matches!(MODE, 9 | 10) {
            sm8(h + g)
        } else {
            s0
        };
        g += 8;
        kalan = yonsuz8_grup::<MODE, W, N, M, 8>(kalan, stride, g == h, &s, lv, wv);
    }
}

/// Yönsüz kiplerin 8 bpc genel gövdesi (`MODE` 0–5, 9–12; `w ∈ {4, …, 64}`).
#[target_feature(enable = "neon")]
#[inline]
pub(super) fn yonsuz<const MODE: usize>(
    dst: &mut [u8],
    stride: usize,
    edge: Edge<'_>,
    w: usize,
    h: usize,
) {
    if MODE == 1 {
        return match w {
            4 => vert8_n::<4, 1>(dst, stride, edge, h),
            8 => vert8_n::<8, 1>(dst, stride, edge, h),
            16 => vert8_n::<16, 1>(dst, stride, edge, h),
            32 => vert8_n::<32, 2>(dst, stride, edge, h),
            _ => vert8_n::<64, 4>(dst, stride, edge, h),
        };
    }
    if matches!(MODE, 0 | 3 | 4 | 5) {
        return match w {
            4 => dc8_n::<MODE, 4, 1>(dst, stride, edge, h),
            8 => dc8_n::<MODE, 8, 1>(dst, stride, edge, h),
            16 => dc8_n::<MODE, 16, 1>(dst, stride, edge, h),
            32 => dc8_n::<MODE, 32, 2>(dst, stride, edge, h),
            _ => dc8_n::<MODE, 64, 4>(dst, stride, edge, h),
        };
    }
    match w {
        4 if MODE == 12 => paeth8_paket::<4>(dst, stride, edge, h),
        8 if MODE == 12 => paeth8_paket::<8>(dst, stride, edge, h),
        4 => yonsuz8_n::<MODE, 4, 1, 1>(dst, stride, edge, h),
        8 => yonsuz8_n::<MODE, 8, 1, 1>(dst, stride, edge, h),
        16 => yonsuz8_n::<MODE, 16, 1, 2>(dst, stride, edge, h),
        32 => yonsuz8_n::<MODE, 32, 2, 4>(dst, stride, edge, h),
        _ => yonsuz8_n::<MODE, 64, 4, 8>(dst, stride, edge, h),
    }
}

/// FILTER genel gövdesi, 8 bpc (dav1d `ipred_filter_8bpc` düzeni; `B = W / 4` blok).
#[target_feature(enable = "neon")]
#[inline(never)]
fn filter8_n<const W: usize, const B: usize>(
    dst: &mut [u8],
    stride: usize,
    edge: Edge<'_>,
    h: usize,
    angle: usize,
) {
    let t = &super::ipred::FILTER_TAPS_NEON[angle & 511];
    let f: [int16x8_t; 7] = core::array::from_fn(|i| load_i16x8(&t[i]));
    let s4 = |rel: isize| vget_low_s16(genis(k4d(edge, rel)));
    let mut ust: [int16x4_t; B] = core::array::from_fn(|b| s4(1 + 4 * b as isize));
    let mut kalan = dst;
    let mut y = 0;
    while y < h {
        let (r0, k) = core::mem::take(&mut kalan).split_at_mut(stride);
        let r1 = if y + 2 == h {
            k
        } else {
            let (r1, k) = k.split_at_mut(stride);
            kalan = k;
            r1
        };
        let (c0, _) = r0[..W].as_chunks_mut::<4>();
        let (c1, _) = r1[..W].as_chunks_mut::<4>();
        let mut sol = s4(-(y as isize) - 2);
        let mut onceki_sk = vdup_n_s16(0);
        for b in 0..B {
            if b > 0 {
                sol = vset_lane_s16::<2>(vget_lane_s16::<3>(onceki_sk), sol);
            }
            let o = vqrshrun_n_s16::<4>(suz8_4x2(&f, ust[b], sol));
            let ow = vreinterpret_u32_u8(o);
            c0[b].copy_from_slice(&vget_lane_u32::<0>(ow).to_le_bytes());
            c1[b].copy_from_slice(&vget_lane_u32::<1>(ow).to_le_bytes());
            let a = genis(o);
            onceki_sk = ust[b];
            ust[b] = vget_high_s16(a);
            sol = vset_lane_s16::<1>(vgetq_lane_s16::<3>(a), vdup_laneq_s16::<7>(a));
        }
        y += 2;
    }
}

/// FILTER 8 bpc genel gövdesi (`w, h ≤ 32`, süzgeç indisi `< 5`).
#[target_feature(enable = "neon")]
#[inline]
pub(super) fn filter(
    dst: &mut [u8],
    stride: usize,
    edge: Edge<'_>,
    w: usize,
    h: usize,
    angle: usize,
) {
    match w {
        4 => filter8_n::<4, 1>(dst, stride, edge, h, angle),
        8 => filter8_n::<8, 2>(dst, stride, edge, h, angle),
        16 => filter8_n::<16, 4>(dst, stride, edge, h, angle),
        _ => filter8_n::<32, 8>(dst, stride, edge, h, angle),
    }
}

// ---------------------------------------------------------------------------
// `Z2` orta bloklar (`W, H ∈ {4, 8, 16}`, 4x4 dışı): üst ve ters sol kenar
// çizgisi yazmaçta süzülür / yukarı örneklenir; her `16` şeritlik vektörde
// (`W = 16` bir, `W = 8` iki, `W = 4` dört satır) üst ve sol değerler `tbl2`
// ile alınır, şerit taban konumu `< 0` ise sol seçilir (seçim ara değerden önce:
// tek ara değer hesabı).
// ---------------------------------------------------------------------------

use core::arch::aarch64::{vcltzq_s8, vdupq_laneq_u8, vqmovn_high_s16, vqmovn_s16, vsraq_n_s16};
use core::arch::aarch64::{
    vmovl_high_u8, vmovn_high_u16, vmovn_u16, vqaddq_u8, vqshrn_high_n_u16, vqshrn_n_u16,
    vqtbx4q_u8,
};

/// Çizgi kaynak indisi: şerit `j` (`yari` ise `16 + j`) → konum `clamp(j − 1, 0, n)`.
/// Kaynak `tbl2` çifti: üst `l0` = konum `0..16`, `l1` = konum `1..17` (konum `16`
/// → bayt `31`); sol `l0` şerit `15 − q` = konum `q`, `l1` şerit `0` = konum `16`.
const fn cizgi_idx(n: usize, ust: bool, yari: bool) -> [u8; 16] {
    let mut r = [0u8; 16];
    let mut j = 0;
    while j < 16 {
        let p = j as isize + if yari { 16 } else { 0 } - 1;
        let p = if p < 0 {
            0
        } else if p > n as isize {
            n
        } else {
            p as usize
        };
        r[j] = if p == 16 {
            if ust { 31 } else { 16 }
        } else if ust {
            p as u8
        } else {
            (15 - p) as u8
        };
        j += 1;
    }
    r
}

/// Şerit `j` için sütun `j % w` (`yari` ise `j + 8`).
const fn serit_sutun(w: usize, yari: bool) -> [i16; 8] {
    let mut r = [0i16; 8];
    let mut j = 0;
    while j < 8 {
        r[j] = ((j + if yari { 8 } else { 0 }) % w) as i16;
        j += 1;
    }
    r
}

/// Şerit `j` için satır `j / w` (`yari` ise `j + 8`).
const fn serit_satir(w: usize, yari: bool) -> [i16; 8] {
    let mut r = [0i16; 8];
    let mut j = 0;
    while j < 8 {
        r[j] = ((j + if yari { 8 } else { 0 }) / w) as i16;
        j += 1;
    }
    r
}

/// `5` musluklu kenar süzgeci (`a..e` = konum `j − 2 .. j + 2`).
#[target_feature(enable = "neon")]
#[inline]
fn suz5(
    a: uint8x16_t,
    b: uint8x16_t,
    c: uint8x16_t,
    d: uint8x16_t,
    e: uint8x16_t,
    strength: usize,
) -> uint8x16_t {
    match strength {
        1 => {
            let lo = vaddq_u16(
                vaddl_u8(vget_low_u8(b), vget_low_u8(d)),
                vshll_n_u8::<1>(vget_low_u8(c)),
            );
            let hi = vaddq_u16(vaddl_high_u8(b, d), vshll_high_n_u8::<1>(c));
            vrshrn_high_n_u16::<2>(vrshrn_n_u16::<2>(lo), hi)
        }
        2 => {
            let lo = vmlal_u8(
                vmulq_n_u16(vaddl_u8(vget_low_u8(b), vget_low_u8(d)), 5),
                vget_low_u8(c),
                vdup_n_u8(6),
            );
            let hi = vmlal_high_u8(vmulq_n_u16(vaddl_high_u8(b, d), 5), c, vdupq_n_u8(6));
            vrshrn_high_n_u16::<4>(vrshrn_n_u16::<4>(lo), hi)
        }
        _ => {
            let lo = vaddq_u16(
                vaddl_u8(vget_low_u8(a), vget_low_u8(e)),
                vshlq_n_u16::<1>(vaddw_u8(
                    vaddl_u8(vget_low_u8(b), vget_low_u8(c)),
                    vget_low_u8(d),
                )),
            );
            let hi = vaddq_u16(
                vaddl_high_u8(a, e),
                vshlq_n_u16::<1>(vaddw_high_u8(vaddl_high_u8(b, c), d)),
            );
            vrshrn_high_n_u16::<3>(vrshrn_n_u16::<3>(lo), hi)
        }
    }
}

/// Yukarı örnekleme ara değeri: `clip((9·(b + c) − a − d + 8) >> 4)`.
#[target_feature(enable = "neon")]
#[inline]
fn yukari4(a: uint8x16_t, b: uint8x16_t, c: uint8x16_t, d: uint8x16_t) -> uint8x16_t {
    let s_lo = vsubq_s16(
        vreinterpretq_s16_u16(vmulq_n_u16(vaddl_u8(vget_low_u8(b), vget_low_u8(c)), 9)),
        vreinterpretq_s16_u16(vaddl_u8(vget_low_u8(a), vget_low_u8(d))),
    );
    let s_hi = vsubq_s16(
        vreinterpretq_s16_u16(vmulq_n_u16(vaddl_high_u8(b, c), 9)),
        vreinterpretq_s16_u16(vaddl_high_u8(a, d)),
    );
    vqrshrun_high_n_s16::<4>(vqrshrun_n_s16::<4>(s_lo), s_hi)
}

/// `Z2` orta blok kenar çizgisi: tablo `e[k]` = konum `k` (`0` sol-üst; yukarı
/// örneklemede yarım adım, `0..=2N`); süzgeç `[1, lim]` konumlarına, okuma
/// `[0, N]`'ye kıstırılır (genel yolun `kenar_suz_u8` / `kenar_yukari_u8` + `ters`
/// düzeniyle aynı değerler).
#[target_feature(enable = "neon")]
#[inline]
fn z2_cizgi8(
    l0: uint8x16_t,
    l1: uint8x16_t,
    ia: [u8; 16],
    ib: [u8; 16],
    up: bool,
    s: usize,
    lim: usize,
) -> uint8x16x2_t {
    let src = uint8x16x2_t(l0, l1);
    // `a` şerit `j` = konum `j − 1`, `b` = konum `j + 15` (kıstırılmış).
    let a = vqtbl2q_u8(src, load_u8x16(&ia));
    let b = vqtbl2q_u8(src, load_u8x16(&ib));
    let i = vextq_u8::<1>(a, b);
    let ham = vextq_u8::<2>(a, b);
    if up {
        let u = yukari4(a, i, ham, vextq_u8::<3>(a, b));
        return uint8x16x2_t(vzip1q_u8(i, u), vzip2q_u8(i, u));
    }
    // Şerit `j` = konum `j + 1`.
    let f = if s > 0 {
        let f = suz5(a, i, ham, vextq_u8::<3>(a, b), vextq_u8::<4>(a, b), s);
        vbslq_u8(vcltq_u8(load_u8x16(&SERIT), vdupq_n_u8(lim as u8)), f, ham)
    } else {
        ham
    };
    let tl = vdupq_laneq_u8::<0>(a);
    uint8x16x2_t(vextq_u8::<15>(tl, f), vextq_u8::<15>(f, f))
}

/// `Z2` orta blok (`W, H ∈ {4, 8, 16}`, 4x4 dışı) yazmaç gövdesi. Kenar
/// tamponu `topleft − 16 ..= topleft + 16` aralığını kapsamıyorsa `false`.
#[target_feature(enable = "neon")]
#[inline(never)]
fn z2_orta<const W: usize, const H: usize>(
    dst: &mut [u8],
    stride: usize,
    edge: Edge<'_>,
    angle_in: usize,
    max_width: usize,
    max_height: usize,
) -> bool {
    let tl_i = edge.topleft;
    if tl_i < 16 || edge.bytes.len() < tl_i + 17 {
        return false;
    }
    let angle = angle_in & 511;
    let is_sm = ((angle_in >> 9) & 1) == 1;
    let enable = (angle_in >> 10) != 0;
    let dy = DR_INTRA_DERIVATIVE[(angle - 90) >> 1] as i16;
    let dx = DR_INTRA_DERIVATIVE[(180 - angle) >> 1] as i16;
    let up_l = enable && get_upsample(W + H, 180 - angle, is_sm);
    let up_a = enable && get_upsample(W + H, angle - 90, is_sm);
    let s_t = if enable && !up_a {
        get_filter_strength(W + H, angle - 90, is_sm)
    } else {
        0
    };
    let s_l = if enable && !up_l {
        get_filter_strength(W + H, 180 - angle, is_sm)
    } else {
        0
    };
    let et = z2_cizgi8(
        yukle(edge.bytes, tl_i),
        yukle(edge.bytes, tl_i + 1),
        const { cizgi_idx(W, true, false) },
        const { cizgi_idx(W, true, true) },
        up_a,
        s_t,
        W.min(max_width),
    );
    let el = z2_cizgi8(
        yukle(edge.bytes, tl_i - 15),
        yukle(edge.bytes, tl_i - 16),
        const { cizgi_idx(H, false, false) },
        const { cizgi_idx(H, false, true) },
        up_l,
        s_l,
        H.min(max_height),
    );
    let ua = i16::from(up_a);
    let ul = i16::from(up_l);
    let dx = dx << ua;
    let dy = dy << ul;
    let p = 16 / W;
    let cl = load_i16x8(&const { serit_sutun(W, false) });
    let ch = load_i16x8(&const { serit_sutun(W, true) });
    let rl = load_i16x8(&const { serit_satir(W, false) });
    let rh = load_i16x8(&const { serit_satir(W, true) });
    // Üst: `xpos = ((1 + up_a) << 6) − (r + 1)·dx`, taban `(xpos >> 6) + (c << up_a)`.
    let x0 = vdupq_n_s16(((1 + ua) << 6) - dx);
    let dxv = vdupq_n_s16(dx);
    let mut xl = vmlsq_s16(x0, rl, dxv);
    let mut xh = vmlsq_s16(x0, rh, dxv);
    let x_adim = vdupq_n_s16(p as i16 * dx);
    let ckl = vshlq_s16(cl, vdupq_n_s16(ua));
    let ckh = vshlq_s16(ch, vdupq_n_s16(ua));
    // Sol: `yk = −(c + 1)·dy`, `q = 1 + up_l + (yk >> 6) + (r << up_l)`, kesir
    // `yk & 0x3E`. Sol seçilen şeritte `0 ≤ q`, `q + 1 ≤ 16`; `u8` sarması zararsız.
    let bir16 = vdupq_n_s16(1);
    let ykl = vmulq_s16(vaddq_s16(cl, bir16), vdupq_n_s16(-dy));
    let ykh = vmulq_s16(vaddq_s16(ch, bir16), vdupq_n_s16(-dy));
    let dar8 =
        |lo: int16x8_t, hi: int16x8_t| vreinterpretq_u8_s8(vmovn_high_s16(vmovn_s16(lo), hi));
    let k3e = vdupq_n_u8(0x3E);
    let fy = vandq_u8(dar8(ykl, ykh), k3e);
    let q0 = vdupq_n_s16(1 + ul);
    let ulv = vdupq_n_s16(ul);
    let mut q = dar8(
        vaddq_s16(vaddq_s16(vshrq_n_s16::<6>(ykl), q0), vshlq_s16(rl, ulv)),
        vaddq_s16(vaddq_s16(vshrq_n_s16::<6>(ykh), q0), vshlq_s16(rh, ulv)),
    );
    let q_adim = vdupq_n_u8((p as u8) << ul);
    let bir = vdupq_n_u8(1);
    let k64 = vdupq_n_u8(64);
    let mut off = 0usize;
    for _ in 0..H / p {
        // Taban `i8`'e doygun daraltılır: işaret sol seçimini, bayt `tbl` indisini verir.
        let tb = vqmovn_high_s16(
            vqmovn_s16(vsraq_n_s16::<6>(ckl, xl)),
            vsraq_n_s16::<6>(ckh, xh),
        );
        let m = vcltzq_s8(tb);
        let ti = vreinterpretq_u8_s8(tb);
        let fx = vandq_u8(dar8(xl, xh), k3e);
        let b0 = vbslq_u8(m, vqtbl2q_u8(el, q), vqtbl2q_u8(et, ti));
        let b1 = vbslq_u8(
            m,
            vqtbl2q_u8(el, vaddq_u8(q, bir)),
            vqtbl2q_u8(et, vaddq_u8(ti, bir)),
        );
        let w1 = vbslq_u8(m, fy, fx);
        let out = ara(b0, b1, vsubq_u8(k64, w1), w1);
        if W == 16 {
            yaz(dst, off, 16, out);
        } else {
            paket_yaz::<W>(&mut dst[off..], stride, out);
        }
        off += p * stride;
        xl = vsubq_s16(xl, x_adim);
        xh = vsubq_s16(xh, x_adim);
        q = vaddq_u8(q, q_adim);
    }
    true
}
