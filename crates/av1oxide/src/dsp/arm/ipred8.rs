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
//!   sütunları `8x8` bayt devriğiyle satırlara çevrilir (`Z3` yalnız `w > 4`;
//!   4×N `ipred.rs`'teki yolda kalır).
//! - `Z2`: üst şerit doğrudan yüklenir; sol değerler ters çevrilmiş sol kenar
//!   (`L[0]` = sol-üst) üzerinde şerit başı `tbl` (`vqtbl4q` + `vqtbx1q`, `65`
//!   bayta kadar) ile toplanır, karışık şeritte `bsl` ile seçilir.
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
    uint8x8_t, uint8x16_t, uint8x16x4_t, vaddl_high_u8, vaddl_u8, vaddq_u8, vaddq_u16,
    vaddw_high_u8, vaddw_u8, vbslq_u8, vcltq_u8, vdup_n_u8, vdupq_n_u8, vextq_u8, vget_high_u8,
    vget_low_u8, vgetq_lane_u32, vmlal_high_u8, vmlal_u8, vmull_high_u8, vmull_u8, vmulq_n_u16,
    vqrshrun_high_n_s16, vqrshrun_n_s16, vqtbl4q_u8, vqtbx1q_u8, vreinterpret_u8_u32,
    vreinterpret_u16_u8, vreinterpret_u32_u16, vreinterpretq_s16_u16, vreinterpretq_u32_u8,
    vrev64q_u8, vrshrn_high_n_u16, vrshrn_n_u16, vshll_high_n_u8, vshll_n_u8, vshlq_n_u16,
    vsubq_s16, vsubq_u8, vtrn1_u8, vtrn1_u16, vtrn1_u32, vtrn2_u8, vtrn2_u16, vtrn2_u32, vuzp1q_u8,
    vuzp2q_u8, vzip1q_u8, vzip2q_u8,
};

use super::ipred::{get_filter_strength, get_upsample};
use super::mem::{chunk, chunk_mut, load_u8x16, store_u8x8, store_u8x16};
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
    l[m + 1..m + 49].fill(fill);
    let fv = vdupq_n_u8(fill);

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
