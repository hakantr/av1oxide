//! `aarch64` NEON 8 bpc loop filter şerit çekirdekleri (ARM1 LF-2).
//!
//! Yöntem: dav1d `src/arm/64/loopfilter.S` (`lpf_16_wd16` / `lpf_16_wd8` / `lpf_16_wd6` /
//! `lpf_16_wd4`). Kenar doğrultusunda ardışık **dört kenar (16 piksel)** tek bir
//! `uint8x16_t` şeridinde birlikte süzülür; şerit `k` = baytlar `4k..4k+3` (kenar `k`).
//! Kenar başına `L`/`E`/`I`/`H` ve `wd` sınıfı bayt şeritlerine yayılır; karar maskeleri
//! (`fm`, `flat8in`, `flat8out`) şerit başınadır. Dar süzgeç işaretli 8 bit doygun
//! aritmetikle (`x ^ 0x80`), 6/8/16 dokunuşlu süzgeçler 16 bit kayan toplamla
//! (`vaddl`/`vrshrn`) hesaplanır. Sonuç bayt maskeli/kenar başı NEON çekirdeğiyle
//! (ve skaler başvuruyla) bit düzeyinde aynıdır.
//!
//! - Satır kenarları (`dir == 1`, dikey süzme): dört ardışık sütun kenarı, satırlar 16 bayt.
//! - Sütun kenarları (`dir == 0`, yatay süzme): dört ardışık satır kenarı = 16 piksel satırı;
//!   `wd <= 8` için satır başına 8 bayt (`x-4..x+4`) 8×16, `wd == 16` için 16 bayt
//!   (`x-8..x+8`) 16×16 bayt devriğiyle sütun şeritlerine çevrilir.
//!
//! Grup yüklemesi dilim sınırına sığmazsa ya da grup uygun değilse işlevler `false`
//! döner ve çağıran kenar başı yola düşer (aynı sonuç).

#![forbid(unsafe_code)]
#![allow(
    clippy::too_many_arguments,
    clippy::many_single_char_names,
    clippy::needless_range_loop
)]

use core::arch::aarch64::{
    int8x8_t, int16x8_t, uint8x8_t, uint8x16_t, uint16x8_t, vabdq_u8, vaddl_u8, vaddq_s16,
    vaddq_u16, vaddw_high_s8, vaddw_u8, vandq_s8, vandq_u8, vbicq_u8, vbslq_u8, vcgtq_u8, vcleq_u8,
    vcombine_s8, vcombine_u8, vdup_n_u8, vdupq_n_s8, vdupq_n_u8, vdupq_n_u32, veorq_u8,
    vget_high_u8, vget_low_s8, vget_low_u8, vmaxq_u8, vmaxvq_u8, vmovl_s8, vmull_u8, vmulq_n_s16,
    vmvnq_u8, vorrq_u8, vqaddq_s8, vqaddq_u8, vqmovn_s16, vqsubq_s8, vqtbl1q_u8,
    vreinterpretq_s8_u8, vreinterpretq_u8_s8, vreinterpretq_u8_u32, vreinterpretq_u8_u64,
    vreinterpretq_u16_u8, vreinterpretq_u32_u16, vreinterpretq_u64_u8, vrshrn_n_u16, vrshrq_n_s8,
    vshll_n_u8, vshrq_n_s8, vshrq_n_u8, vsubl_high_s8, vsubl_s8, vsubq_u16, vtrn1q_u8, vtrn1q_u16,
    vtrn1q_u32, vtrn1q_u64, vtrn2q_u8, vtrn2q_u16, vtrn2q_u32, vtrn2q_u64,
};

use super::mem::{chunk, chunk_mut, load_u8x8, load_u8x16, store_u8x8, store_u8x16};
use crate::dsp::lf::LimLut;

/// Şerit başı yayma dizini: bayt `k` → baytlar `4k..4k+3`.
const YAY: [u8; 16] = [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3];

/// `l`/`e`/`i`/`h` ve sınıf maskelerinin şerit vektörleri.
#[derive(Clone, Copy)]
struct Grup {
    /// Kenarı olan ve süzülebilir (`L != 0`) şeritler.
    var: uint8x16_t,
    /// Luma: `wd >= 8`; kroma: `wd == 6` (geniş süzgeç sınıfı).
    genis: uint8x16_t,
    /// Luma `wd == 16`.
    uzun: uint8x16_t,
    e: uint8x16_t,
    i: uint8x16_t,
    h: uint8x16_t,
}

/// Dört baytı (`b[k]`) şerit `k`'nin dört baytına yayar.
#[target_feature(enable = "neon")]
#[inline]
fn yay(b: [u8; 4]) -> uint8x16_t {
    vqtbl1q_u8(
        vreinterpretq_u8_u32(vdupq_n_u32(u32::from_le_bytes(b))),
        load_u8x16(&YAY),
    )
}

impl Grup {
    #[target_feature(enable = "neon")]
    #[inline]
    fn kur<const PLANE: usize>(l: [u8; 4], wd: [u8; 4], lut: &LimLut) -> Self {
        let mut e = [0u8; 4];
        let mut i = [0u8; 4];
        let mut var = [0u8; 4];
        let mut genis = [0u8; 4];
        let mut uzun = [0u8; 4];
        for k in 0..4 {
            if l[k] == 0 {
                continue;
            }
            e[k] = lut.e[usize::from(l[k])] as u8;
            i[k] = lut.i[usize::from(l[k])] as u8;
            var[k] = 0xff;
            genis[k] = if (PLANE == 0 && wd[k] >= 8) || (PLANE == 1 && wd[k] == 6) {
                0xff
            } else {
                0
            };
            uzun[k] = if wd[k] == 16 { 0xff } else { 0 };
        }
        Self {
            var: yay(var),
            genis: yay(genis),
            uzun: yay(uzun),
            e: yay(e),
            i: yay(i),
            h: vshrq_n_u8::<4>(yay(l)),
        }
    }
}

#[inline(always)]
fn level_or8(level: &[[u8; 4]], at: usize, fallback: usize, idx: usize) -> u8 {
    let l = level[at][idx];
    if l != 0 { l } else { level[fallback][idx] }
}

#[inline(always)]
const fn wd_of<const PLANE: usize>(kod: u8) -> u8 {
    if PLANE == 0 {
        4 << (kod - 1)
    } else {
        4 + 2 * (kod - 1)
    }
}

/// Dar (`wd == 4`) süzgeç: `(p1', p0', q0', q1')`; `hev` şeritlerinde `p1`/`q1` değişmez.
#[target_feature(enable = "neon")]
#[inline]
fn dar(
    p1: uint8x16_t,
    p0: uint8x16_t,
    q0: uint8x16_t,
    q1: uint8x16_t,
    hev: uint8x16_t,
) -> (uint8x16_t, uint8x16_t, uint8x16_t, uint8x16_t) {
    let s80 = vdupq_n_u8(0x80);
    let ps1 = vreinterpretq_s8_u8(veorq_u8(p1, s80));
    let ps0 = vreinterpretq_s8_u8(veorq_u8(p0, s80));
    let qs0 = vreinterpretq_s8_u8(veorq_u8(q0, s80));
    let qs1 = vreinterpretq_s8_u8(veorq_u8(q1, s80));
    // f = iclip_diff(p1 - q1) & hev
    let f = vandq_s8(vqsubq_s8(ps1, qs1), vreinterpretq_s8_u8(hev));
    // f = iclip_diff(3 * (q0 - p0) + f) (16 bit ara değer, doygun daraltma)
    let d_lo = vmulq_n_s16(vsubl_s8(vget_low_s8(qs0), vget_low_s8(ps0)), 3);
    let d_hi = vmulq_n_s16(vsubl_high_s8(qs0, ps0), 3);
    let t_lo = vaddq_s16_w(d_lo, vget_low_s8(f));
    let t_hi = vaddw_high_s8(d_hi, f);
    let f = vcombine_s8(vqmovn_s16(t_lo), vqmovn_s16(t_hi));
    // f1 = imin(f + 4, 127) >> 3, f2 = imin(f + 3, 127) >> 3
    let f1 = vshrq_n_s8::<3>(vqaddq_s8(f, vdupq_n_s8(4)));
    let f2 = vshrq_n_s8::<3>(vqaddq_s8(f, vdupq_n_s8(3)));
    let np0 = veorq_u8(vreinterpretq_u8_s8(vqaddq_s8(ps0, f2)), s80);
    let nq0 = veorq_u8(vreinterpretq_u8_s8(vqsubq_s8(qs0, f1)), s80);
    // !hev: f3 = (f1 + 1) >> 1
    let f3 = vrshrq_n_s8::<1>(f1);
    let np1 = veorq_u8(vreinterpretq_u8_s8(vqaddq_s8(ps1, f3)), s80);
    let nq1 = veorq_u8(vreinterpretq_u8_s8(vqsubq_s8(qs1, f3)), s80);
    (vbslq_u8(hev, p1, np1), np0, nq0, vbslq_u8(hev, q1, nq1))
}

/// `vaddw_s8` karşılığı (düşük yarı): `a + sext(b)`.
#[target_feature(enable = "neon")]
#[inline]
fn vaddq_s16_w(a: int16x8_t, b: int8x8_t) -> int16x8_t {
    vaddq_s16(a, vmovl_s8(b))
}

/// 8 dokunuşlu süzgeç (yarım şerit): `[p2', p1', p0', q0', q1', q2']`, `(Σ + 4) >> 3`.
#[target_feature(enable = "neon")]
#[inline]
fn f8_yari(
    p3: uint8x8_t,
    p2: uint8x8_t,
    p1: uint8x8_t,
    p0: uint8x8_t,
    q0: uint8x8_t,
    q1: uint8x8_t,
    q2: uint8x8_t,
    q3: uint8x8_t,
) -> [uint8x8_t; 6] {
    // 3·p3 + 2·p2 + p1 + p0 + q0
    let mut s: uint16x8_t = vaddl_u8(p3, p3);
    s = vaddw_u8(s, p3);
    s = vaddq_u16(s, vaddl_u8(p2, p2));
    s = vaddq_u16(s, vaddl_u8(p1, p0));
    s = vaddw_u8(s, q0);
    let o0 = vrshrn_n_u16::<3>(s);
    s = vaddq_u16(vsubq_u16(s, vaddl_u8(p3, p2)), vaddl_u8(p1, q1));
    let o1 = vrshrn_n_u16::<3>(s);
    s = vaddq_u16(vsubq_u16(s, vaddl_u8(p3, p1)), vaddl_u8(p0, q2));
    let o2 = vrshrn_n_u16::<3>(s);
    s = vaddq_u16(vsubq_u16(s, vaddl_u8(p3, p0)), vaddl_u8(q0, q3));
    let o3 = vrshrn_n_u16::<3>(s);
    s = vaddq_u16(vsubq_u16(s, vaddl_u8(p2, q0)), vaddl_u8(q1, q3));
    let o4 = vrshrn_n_u16::<3>(s);
    s = vaddq_u16(vsubq_u16(s, vaddl_u8(p1, q1)), vaddl_u8(q2, q3));
    let o5 = vrshrn_n_u16::<3>(s);
    [o0, o1, o2, o3, o4, o5]
}

/// 6 dokunuşlu süzgeç (kroma, yarım şerit): `[p1', p0', q0', q1']`.
#[target_feature(enable = "neon")]
#[inline]
fn f6_yari(
    p2: uint8x8_t,
    p1: uint8x8_t,
    p0: uint8x8_t,
    q0: uint8x8_t,
    q1: uint8x8_t,
    q2: uint8x8_t,
) -> [uint8x8_t; 4] {
    // 3·p2 + 2·p1 + 2·p0 + q0
    let mut s: uint16x8_t = vaddl_u8(p2, p2);
    s = vaddw_u8(s, p2);
    s = vaddq_u16(s, vaddl_u8(p1, p1));
    s = vaddq_u16(s, vaddl_u8(p0, p0));
    s = vaddw_u8(s, q0);
    let o0 = vrshrn_n_u16::<3>(s);
    s = vaddq_u16(vsubq_u16(s, vaddl_u8(p2, p2)), vaddl_u8(q0, q1));
    let o1 = vrshrn_n_u16::<3>(s);
    s = vaddq_u16(vsubq_u16(s, vaddl_u8(p2, p1)), vaddl_u8(q1, q2));
    let o2 = vrshrn_n_u16::<3>(s);
    s = vaddq_u16(vsubq_u16(s, vaddl_u8(p1, p0)), vaddl_u8(q2, q2));
    let o3 = vrshrn_n_u16::<3>(s);
    [o0, o1, o2, o3]
}

/// 16 dokunuşlu süzgeç (yarım şerit): `[p5', p4', …, q5']`, `(Σ + 8) >> 4`.
/// `r` = `[p6, p5, p4, p3, p2, p1, p0, q0, q1, q2, q3, q4, q5, q6]`.
#[target_feature(enable = "neon")]
#[inline]
fn f16_yari(r: [uint8x8_t; 14]) -> [uint8x8_t; 12] {
    let [p6, p5, p4, p3, p2, p1, p0, q0, q1, q2, q3, q4, q5, q6] = r;
    // 7·p6 + 2·p5 + 2·p4 + p3 + p2 + p1 + p0 + q0
    let mut s: uint16x8_t = vmull_u8(p6, vdup_n_u8(7));
    s = vaddq_u16(s, vshll_n_u8::<1>(p5));
    s = vaddq_u16(s, vshll_n_u8::<1>(p4));
    s = vaddq_u16(s, vaddl_u8(p3, p2));
    s = vaddq_u16(s, vaddl_u8(p1, p0));
    s = vaddw_u8(s, q0);
    let mut o = [vdup_n_u8(0); 12];
    o[0] = vrshrn_n_u16::<4>(s);
    let adim = |s: &mut uint16x8_t, a: uint8x8_t, b: uint8x8_t, c: uint8x8_t, d: uint8x8_t| {
        *s = vaddq_u16(vsubq_u16(*s, vaddl_u8(a, b)), vaddl_u8(c, d));
        vrshrn_n_u16::<4>(*s)
    };
    o[1] = adim(&mut s, p6, p6, p3, q1);
    o[2] = adim(&mut s, p6, p5, p2, q2);
    o[3] = adim(&mut s, p6, p4, p1, q3);
    o[4] = adim(&mut s, p6, p3, p0, q4);
    o[5] = adim(&mut s, p6, p2, q0, q5);
    o[6] = adim(&mut s, p6, p1, q1, q6);
    o[7] = adim(&mut s, p5, p0, q2, q6);
    o[8] = adim(&mut s, p4, q0, q3, q6);
    o[9] = adim(&mut s, p3, q1, q4, q6);
    o[10] = adim(&mut s, p2, q2, q5, q6);
    o[11] = adim(&mut s, p1, q3, q6, q6);
    o
}

/// Luma şerit süzgeci. `r` = `[p6, …, p0, q0, …, q6]`; `UZUN` değilse yalnız `r[3..=10]`
/// (`p3..q3`) geçerlidir. Değişebilecek satır aralığını (`r` dizini, kapalı) döndürür;
/// hiçbir şerit süzülmüyorsa `None`.
#[target_feature(enable = "neon")]
#[inline]
fn suz_luma<const UZUN: bool>(r: &mut [uint8x16_t; 14], g: &Grup) -> Option<(usize, usize)> {
    let [p3, p2, p1, p0, q0, q1, q2, q3] = [r[3], r[4], r[5], r[6], r[7], r[8], r[9], r[10]];
    let ap1p0 = vabdq_u8(p1, p0);
    let aq1q0 = vabdq_u8(q1, q0);
    let ap0q0 = vabdq_u8(p0, q0);
    let ap1q1 = vabdq_u8(p1, q1);
    let edge = vqaddq_u8(vqaddq_u8(ap0q0, ap0q0), vshrq_n_u8::<1>(ap1q1));
    let max_ic = vmaxq_u8(ap1p0, aq1q0);
    let mut fm = vandq_u8(g.var, vandq_u8(vcleq_u8(max_ic, g.i), vcleq_u8(edge, g.e)));
    let genis_ok = vcleq_u8(
        vmaxq_u8(
            vmaxq_u8(vabdq_u8(p2, p1), vabdq_u8(q2, q1)),
            vmaxq_u8(vabdq_u8(p3, p2), vabdq_u8(q3, q2)),
        ),
        g.i,
    );
    fm = vandq_u8(fm, vorrq_u8(vmvnq_u8(g.genis), genis_ok));
    if vmaxvq_u8(fm) == 0 {
        return None;
    }
    let hev = vcgtq_u8(max_ic, g.h);
    let (np1, np0, nq0, nq1) = dar(p1, p0, q0, q1, hev);
    let mut op2 = p2;
    let mut op1 = vbslq_u8(fm, np1, p1);
    let mut op0 = vbslq_u8(fm, np0, p0);
    let mut oq0 = vbslq_u8(fm, nq0, q0);
    let mut oq1 = vbslq_u8(fm, nq1, q1);
    let mut oq2 = q2;

    let bir = vdupq_n_u8(1);
    let flat8in = vcleq_u8(
        vmaxq_u8(
            vmaxq_u8(vmaxq_u8(vabdq_u8(p2, p0), max_ic), vabdq_u8(q2, q0)),
            vmaxq_u8(vabdq_u8(p3, p0), vabdq_u8(q3, q0)),
        ),
        bir,
    );
    let mut sel8 = vandq_u8(vandq_u8(fm, g.genis), flat8in);
    let mut sel16 = vdupq_n_u8(0);
    if UZUN {
        let flat8out = vcleq_u8(
            vmaxq_u8(
                vmaxq_u8(vabdq_u8(r[0], p0), vabdq_u8(r[1], p0)),
                vmaxq_u8(
                    vmaxq_u8(vabdq_u8(r[2], p0), vabdq_u8(r[11], q0)),
                    vmaxq_u8(vabdq_u8(r[12], q0), vabdq_u8(r[13], q0)),
                ),
            ),
            bir,
        );
        sel16 = vandq_u8(vandq_u8(sel8, g.uzun), flat8out);
        sel8 = vbicq_u8(sel8, sel16);
    }
    let var8 = vmaxvq_u8(sel8) != 0;
    let var16 = UZUN && vmaxvq_u8(sel16) != 0;
    if var8 {
        let lo = f8_yari(
            vget_low_u8(p3),
            vget_low_u8(p2),
            vget_low_u8(p1),
            vget_low_u8(p0),
            vget_low_u8(q0),
            vget_low_u8(q1),
            vget_low_u8(q2),
            vget_low_u8(q3),
        );
        let hi = f8_yari(
            vget_high_u8(p3),
            vget_high_u8(p2),
            vget_high_u8(p1),
            vget_high_u8(p0),
            vget_high_u8(q0),
            vget_high_u8(q1),
            vget_high_u8(q2),
            vget_high_u8(q3),
        );
        op2 = vbslq_u8(sel8, vcombine_u8(lo[0], hi[0]), op2);
        op1 = vbslq_u8(sel8, vcombine_u8(lo[1], hi[1]), op1);
        op0 = vbslq_u8(sel8, vcombine_u8(lo[2], hi[2]), op0);
        oq0 = vbslq_u8(sel8, vcombine_u8(lo[3], hi[3]), oq0);
        oq1 = vbslq_u8(sel8, vcombine_u8(lo[4], hi[4]), oq1);
        oq2 = vbslq_u8(sel8, vcombine_u8(lo[5], hi[5]), oq2);
    }
    if var16 {
        let mut rl = [vdup_n_u8(0); 14];
        let mut rh = [vdup_n_u8(0); 14];
        for k in 0..14 {
            rl[k] = vget_low_u8(r[k]);
            rh[k] = vget_high_u8(r[k]);
        }
        let lo = f16_yari(rl);
        let hi = f16_yari(rh);
        let s = |k: usize, eski: uint8x16_t| vbslq_u8(sel16, vcombine_u8(lo[k], hi[k]), eski);
        r[1] = s(0, r[1]);
        r[2] = s(1, r[2]);
        r[3] = s(2, r[3]);
        op2 = s(3, op2);
        op1 = s(4, op1);
        op0 = s(5, op0);
        oq0 = s(6, oq0);
        oq1 = s(7, oq1);
        oq2 = s(8, oq2);
        r[10] = s(9, r[10]);
        r[11] = s(10, r[11]);
        r[12] = s(11, r[12]);
    }
    r[4] = op2;
    r[5] = op1;
    r[6] = op0;
    r[7] = oq0;
    r[8] = oq1;
    r[9] = oq2;
    Some(if var16 {
        (1, 12)
    } else if var8 {
        (4, 9)
    } else {
        (5, 8)
    })
}

/// Kroma şerit süzgeci (`wd` 4/6). `r[4..=9]` = `p2..q2`.
#[target_feature(enable = "neon")]
#[inline]
fn suz_kroma(r: &mut [uint8x16_t; 14], g: &Grup) -> Option<(usize, usize)> {
    let [p2, p1, p0, q0, q1, q2] = [r[4], r[5], r[6], r[7], r[8], r[9]];
    let ap1p0 = vabdq_u8(p1, p0);
    let aq1q0 = vabdq_u8(q1, q0);
    let ap0q0 = vabdq_u8(p0, q0);
    let ap1q1 = vabdq_u8(p1, q1);
    let edge = vqaddq_u8(vqaddq_u8(ap0q0, ap0q0), vshrq_n_u8::<1>(ap1q1));
    let max_ic = vmaxq_u8(ap1p0, aq1q0);
    let mut fm = vandq_u8(g.var, vandq_u8(vcleq_u8(max_ic, g.i), vcleq_u8(edge, g.e)));
    let genis_ok = vcleq_u8(vmaxq_u8(vabdq_u8(p2, p1), vabdq_u8(q2, q1)), g.i);
    fm = vandq_u8(fm, vorrq_u8(vmvnq_u8(g.genis), genis_ok));
    if vmaxvq_u8(fm) == 0 {
        return None;
    }
    let hev = vcgtq_u8(max_ic, g.h);
    let (np1, np0, nq0, nq1) = dar(p1, p0, q0, q1, hev);
    let mut op1 = vbslq_u8(fm, np1, p1);
    let mut op0 = vbslq_u8(fm, np0, p0);
    let mut oq0 = vbslq_u8(fm, nq0, q0);
    let mut oq1 = vbslq_u8(fm, nq1, q1);
    let flat6 = vcleq_u8(
        vmaxq_u8(vmaxq_u8(vabdq_u8(p2, p0), max_ic), vabdq_u8(q2, q0)),
        vdupq_n_u8(1),
    );
    let sel6 = vandq_u8(vandq_u8(fm, g.genis), flat6);
    if vmaxvq_u8(sel6) != 0 {
        let lo = f6_yari(
            vget_low_u8(p2),
            vget_low_u8(p1),
            vget_low_u8(p0),
            vget_low_u8(q0),
            vget_low_u8(q1),
            vget_low_u8(q2),
        );
        let hi = f6_yari(
            vget_high_u8(p2),
            vget_high_u8(p1),
            vget_high_u8(p0),
            vget_high_u8(q0),
            vget_high_u8(q1),
            vget_high_u8(q2),
        );
        op1 = vbslq_u8(sel6, vcombine_u8(lo[0], hi[0]), op1);
        op0 = vbslq_u8(sel6, vcombine_u8(lo[1], hi[1]), op0);
        oq0 = vbslq_u8(sel6, vcombine_u8(lo[2], hi[2]), oq0);
        oq1 = vbslq_u8(sel6, vcombine_u8(lo[3], hi[3]), oq1);
    }
    r[5] = op1;
    r[6] = op0;
    r[7] = oq0;
    r[8] = oq1;
    Some((5, 8))
}

/// 8×8 bayt devriği, iki 64 bitlik yarıda bağımsız (8 satır × 16 → 8 sütun × 16); kendi tersidir.
#[target_feature(enable = "neon")]
#[inline]
fn devrik8(a: [uint8x16_t; 8]) -> [uint8x16_t; 8] {
    let t0 = vtrn1q_u8(a[0], a[1]);
    let t1 = vtrn2q_u8(a[0], a[1]);
    let t2 = vtrn1q_u8(a[2], a[3]);
    let t3 = vtrn2q_u8(a[2], a[3]);
    let t4 = vtrn1q_u8(a[4], a[5]);
    let t5 = vtrn2q_u8(a[4], a[5]);
    let t6 = vtrn1q_u8(a[6], a[7]);
    let t7 = vtrn2q_u8(a[6], a[7]);
    let h = |x| vreinterpretq_u16_u8(x);
    let u0 = vtrn1q_u16(h(t0), h(t2));
    let u2 = vtrn2q_u16(h(t0), h(t2));
    let u1 = vtrn1q_u16(h(t1), h(t3));
    let u3 = vtrn2q_u16(h(t1), h(t3));
    let u4 = vtrn1q_u16(h(t4), h(t6));
    let u6 = vtrn2q_u16(h(t4), h(t6));
    let u5 = vtrn1q_u16(h(t5), h(t7));
    let u7 = vtrn2q_u16(h(t5), h(t7));
    let w = |x| vreinterpretq_u32_u16(x);
    let b = |x| vreinterpretq_u8_u32(x);
    [
        b(vtrn1q_u32(w(u0), w(u4))),
        b(vtrn1q_u32(w(u1), w(u5))),
        b(vtrn1q_u32(w(u2), w(u6))),
        b(vtrn1q_u32(w(u3), w(u7))),
        b(vtrn2q_u32(w(u0), w(u4))),
        b(vtrn2q_u32(w(u1), w(u5))),
        b(vtrn2q_u32(w(u2), w(u6))),
        b(vtrn2q_u32(w(u3), w(u7))),
    ]
}

/// 16×16 bayt devriği; kendi tersidir.
#[target_feature(enable = "neon")]
#[inline]
fn devrik16(a: [uint8x16_t; 16]) -> [uint8x16_t; 16] {
    let ust = devrik8([a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7]]);
    let alt = devrik8([a[8], a[9], a[10], a[11], a[12], a[13], a[14], a[15]]);
    // ust[c]: düşük yarı = sütun c (satır 0..7), yüksek yarı = sütun c+8 (satır 0..7);
    // alt[c]: aynı, satır 8..15.
    let mut o = [vdupq_n_u8(0); 16];
    for c in 0..8 {
        let (x, y) = (vreinterpretq_u64_u8(ust[c]), vreinterpretq_u64_u8(alt[c]));
        o[c] = vreinterpretq_u8_u64(vtrn1q_u64(x, y));
        o[c + 8] = vreinterpretq_u8_u64(vtrn2q_u64(x, y));
    }
    o
}

/// Şerit parametreleri: dört kenarın `L` ve `wd` değerleri (kenar başı yolun korumalarıyla);
/// `l[k] == 0` şerit süzülmez.
#[inline(always)]
fn seritler<const PLANE: usize>(
    kod: [u8; 4],
    l_of: impl Fn(usize) -> u8,
    kenar_ok: impl Fn(u8) -> bool,
) -> ([u8; 4], [u8; 4]) {
    let mut l = [0u8; 4];
    let mut wd = [0u8; 4];
    for k in 0..4 {
        if kod[k] == 0 {
            continue;
        }
        let lv = l_of(k);
        if lv == 0 || lv >= 64 {
            continue;
        }
        let w = wd_of::<PLANE>(kod[k]);
        if !kenar_ok(w) {
            continue;
        }
        l[k] = lv;
        wd[k] = w;
    }
    (l, wd)
}

/// Satır kenarı grubu (`dir == 1`, dikey süzme): `gy` satırında `gx0..gx0+4` sütun kenarları
/// (`kod[k]`: 0 = kenar yok, `1..=3` sınıf). `false`: grup yolu uygun değil (kenar başı yol).
#[target_feature(enable = "neon")]
pub(super) fn grup_v<const PLANE: usize>(
    dst: &mut [u8],
    stride: usize,
    level: &[[u8; 4]],
    lvl_stride: usize,
    lvl_idx: usize,
    lut: &LimLut,
    gx0: usize,
    gy: usize,
    kod: [u8; 4],
) -> bool {
    if PLANE == 1 && kod.iter().any(|&k| k > 2) {
        return false;
    }
    let (l, wd) = seritler::<PLANE>(
        kod,
        |k| {
            level_or8(
                level,
                gy * lvl_stride + gx0 + k,
                (gy - 1) * lvl_stride + gx0 + k,
                lvl_idx,
            )
        },
        |w| !(gy == 1 && w > 8),
    );
    if l == [0; 4] {
        return true;
    }
    let off = gy * 4 * stride + gx0 * 4;
    let g = Grup::kur::<PLANE>(l, wd, lut);
    let uzun = wd.contains(&16);
    // Satır `i` (`r` dizini) = `off + (i - 7) * stride`.
    let (ilk, son) = if uzun {
        (0, 13)
    } else if PLANE == 0 {
        (3, 10)
    } else {
        (4, 9)
    };
    if off + ilk * stride < 7 * stride || off + (son - 7) * stride + 16 > dst.len() {
        return false;
    }
    let at = |i: usize| off + i * stride - 7 * stride;
    let mut r = [vdupq_n_u8(0); 14];
    for i in ilk..=son {
        r[i] = load_u8x16(chunk::<u8, 16>(dst, at(i)));
    }
    let aralik = if PLANE == 1 {
        suz_kroma(&mut r, &g)
    } else if uzun {
        suz_luma::<true>(&mut r, &g)
    } else {
        suz_luma::<false>(&mut r, &g)
    };
    if let Some((a, b)) = aralik {
        for i in a..=b {
            store_u8x16(chunk_mut::<u8, 16>(dst, at(i)), r[i]);
        }
    }
    true
}

/// Sütun kenarı grubu (`dir == 0`, yatay süzme): `gx` sütununda `gy0..gy0+4` satır kenarları
/// (16 piksel satırı). `false`: grup yolu uygun değil (kenar başı yol).
#[target_feature(enable = "neon")]
pub(super) fn grup_h<const PLANE: usize>(
    dst: &mut [u8],
    stride: usize,
    level: &[[u8; 4]],
    lvl_stride: usize,
    lvl_idx: usize,
    lut: &LimLut,
    gx: usize,
    gy0: usize,
    kod: [u8; 4],
) -> bool {
    if PLANE == 1 && kod.iter().any(|&k| k > 2) {
        return false;
    }
    let (l, wd) = seritler::<PLANE>(
        kod,
        |k| {
            let gy = gy0 + k;
            level_or8(
                level,
                gy * lvl_stride + gx,
                gy * lvl_stride + gx - 1,
                lvl_idx,
            )
        },
        |w| !(gx == 1 && w > 8),
    );
    if l == [0; 4] {
        return true;
    }
    let g = Grup::kur::<PLANE>(l, wd, lut);
    let uzun = wd.contains(&16);
    let x = gx * 4;
    let row0 = gy0 * 4 * stride;
    let (sol, genislik) = if uzun { (8, 16) } else { (4, 8) };
    if x < sol || row0 + 15 * stride + x - sol + genislik > dst.len() {
        return false;
    }
    let at = |i: usize| row0 + i * stride + x - sol;
    if uzun {
        let mut a = [vdupq_n_u8(0); 16];
        for i in 0..16 {
            a[i] = load_u8x16(chunk::<u8, 16>(dst, at(i)));
        }
        let mut c = devrik16(a);
        // c[0] = p7, c[1..15] = p6..q6, c[15] = q7.
        let mut r = [vdupq_n_u8(0); 14];
        r.copy_from_slice(&c[1..15]);
        if suz_luma::<true>(&mut r, &g).is_none() {
            return true;
        }
        c[1..15].copy_from_slice(&r);
        let a = devrik16(c);
        for i in 0..16 {
            store_u8x16(chunk_mut::<u8, 16>(dst, at(i)), a[i]);
        }
    } else {
        let mut a = [vdupq_n_u8(0); 8];
        for i in 0..8 {
            a[i] = vcombine_u8(
                load_u8x8(chunk::<u8, 8>(dst, at(i))),
                load_u8x8(chunk::<u8, 8>(dst, at(i + 8))),
            );
        }
        let mut c = devrik8(a);
        // c[0..8] = p3..q3 → r[3..=10].
        let mut r = [vdupq_n_u8(0); 14];
        r[3..11].copy_from_slice(&c);
        let aralik = if PLANE == 1 {
            suz_kroma(&mut r, &g)
        } else {
            suz_luma::<false>(&mut r, &g)
        };
        if aralik.is_none() {
            return true;
        }
        c.copy_from_slice(&r[3..11]);
        let a = devrik8(c);
        for i in 0..8 {
            store_u8x8(chunk_mut::<u8, 8>(dst, at(i)), vget_low_u8(a[i]));
            store_u8x8(chunk_mut::<u8, 8>(dst, at(i + 8)), vget_high_u8(a[i]));
        }
    }
    true
}
