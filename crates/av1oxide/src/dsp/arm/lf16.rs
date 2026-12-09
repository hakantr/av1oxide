//! `aarch64` NEON 10/12 bpc loop filter şerit çekirdekleri (ARM1 LF-3).
//!
//! Yöntem: dav1d `src/arm/64/loopfilter16.S` (`lpf_8_wd16` / `lpf_8_wd8` / `lpf_8_wd6` /
//! `lpf_8_wd4`). Kenar doğrultusunda ardışık **iki kenar (8 piksel)** tek bir `uint16x8_t`
//! şeridinde birlikte süzülür; şerit `k` = 16 bit öğeler `4k..4k+3` (kenar `k`). Eşikler
//! `<< (bpc - 8)` ölçeklidir; dar süzgeç 16 bit işaretli aritmetikle (`iclip_diff` sınırları),
//! 6/8/16 dokunuşlu süzgeçler 16 bit kayan toplamla (`Σ ≤ 16 · 4095 < 2^16`) hesaplanır.
//! Sonuç kenar başı NEON çekirdeğiyle (ve skaler başvuruyla) bit düzeyinde aynıdır.
//!
//! - Satır kenarları (`dir == 1`, LF-4 L4): yalnız kroma; iki ardışık sütun kenarı = satır
//!   başına 8 piksel, yüklenen satırlar grubun en yüksek sınıfına göre (dav1d
//!   `lpf_v_{4,6}_8`): dar sınıf `p1..q1`, wd6 `p2..q2`. Luma satır kenarlarında grup yolu
//!   ölçümde kenar başı `i32x4` yoldan pahalıydı (ARM2 dört varyant; LF-4 sınıfa özgü
//!   yükleme ile wd8 / wd16 çiftlerinde mikro +%37…+%50); luma kenar başı yolda kalır.
//! - Sütun kenarları (`dir == 0`): iki ardışık satır kenarı = 8 piksel satırı; `wd <= 8`
//!   için satır başına 8 piksel (`x-4..x+4`) 8×8, `wd == 16` için 16 piksel (`x-8..x+8`)
//!   iki 8×8 16 bit devriğiyle sütun şeritlerine çevrilir.
//!
//! Grup yüklemesi dilim sınırına sığmazsa ya da grup uygun değilse işlevler `false` döner
//! ve çağıran kenar başı yola düşer (aynı sonuç).

#![forbid(unsafe_code)]
#![allow(
    clippy::too_many_arguments,
    clippy::many_single_char_names,
    clippy::needless_range_loop
)]

use core::arch::aarch64::{
    int16x8_t, uint16x8_t, vabdq_u16, vaddq_s16, vaddq_u16, vandq_s16, vandq_u16, vbicq_u16,
    vbslq_u16, vcgtq_u16, vcleq_u16, vcombine_u16, vdup_n_u16, vdupq_n_s16, vdupq_n_u16, vmaxq_s16,
    vmaxq_u16, vmaxvq_u16, vminq_s16, vmulq_n_s16, vmulq_n_u16, vmvnq_u16, vorrq_u16,
    vreinterpretq_s16_u16, vreinterpretq_u8_u16, vreinterpretq_u16_s16, vreinterpretq_u16_u8,
    vreinterpretq_u16_u32, vreinterpretq_u16_u64, vreinterpretq_u32_u16, vreinterpretq_u64_u16,
    vrshrq_n_s16, vrshrq_n_u16, vshlq_n_u16, vshrq_n_s16, vshrq_n_u16, vsubq_s16, vsubq_u16,
    vtrn1q_u16, vtrn1q_u32, vtrn1q_u64, vtrn2q_u16, vtrn2q_u32, vtrn2q_u64,
};

use super::mem::{chunk, chunk_mut, load_u8x16, store_u8x16};
use crate::dsp::lf::LimLut;

/// İki kenarın değerlerini (`a` → öğeler 0..3, `b` → 4..7) yayar.
#[target_feature(enable = "neon")]
#[inline]
fn yay(a: u16, b: u16) -> uint16x8_t {
    vcombine_u16(vdup_n_u16(a), vdup_n_u16(b))
}

/// Şerit eşikleri ve sınıf maskeleri.
#[derive(Clone, Copy)]
struct Grup {
    var: uint16x8_t,
    /// Luma: `wd >= 8`; kroma: `wd == 6`.
    genis: uint16x8_t,
    /// Luma `wd == 16`.
    uzun: uint16x8_t,
    e: uint16x8_t,
    i: uint16x8_t,
    h: uint16x8_t,
}

impl Grup {
    #[target_feature(enable = "neon")]
    #[inline]
    fn kur<const BPC: u32, const PLANE: usize>(l: [u8; 2], wd: [u8; 2], lut: &LimLut) -> Self {
        let s = BPC - 8;
        let mut e = [0u16; 2];
        let mut i = [0u16; 2];
        let mut h = [0u16; 2];
        let mut var = [0u16; 2];
        let mut genis = [0u16; 2];
        let mut uzun = [0u16; 2];
        for k in 0..2 {
            if l[k] == 0 {
                continue;
            }
            let li = usize::from(l[k]);
            e[k] = (lut.e[li] as u16) << s;
            i[k] = (lut.i[li] as u16) << s;
            h[k] = u16::from(l[k] >> 4) << s;
            var[k] = 0xffff;
            genis[k] = if (PLANE == 0 && wd[k] >= 8) || (PLANE == 1 && wd[k] == 6) {
                0xffff
            } else {
                0
            };
            uzun[k] = if wd[k] == 16 { 0xffff } else { 0 };
        }
        Self {
            var: yay(var[0], var[1]),
            genis: yay(genis[0], genis[1]),
            uzun: yay(uzun[0], uzun[1]),
            e: yay(e[0], e[1]),
            i: yay(i[0], i[1]),
            h: yay(h[0], h[1]),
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

/// Piksel kırpma `[0, 2^bpc - 1]` (işaretli ara değer).
#[target_feature(enable = "neon")]
#[inline]
fn kirp<const BPC: u32>(v: int16x8_t) -> uint16x8_t {
    vreinterpretq_u16_s16(vminq_s16(
        vmaxq_s16(v, vdupq_n_s16(0)),
        vdupq_n_s16(((1i32 << BPC) - 1) as i16),
    ))
}

/// Dar (`wd == 4`) süzgeç: `(p1', p0', q0', q1')`; `hev` şeritlerinde `p1`/`q1` değişmez.
#[target_feature(enable = "neon")]
#[inline]
fn dar<const BPC: u32>(
    p1: uint16x8_t,
    p0: uint16x8_t,
    q0: uint16x8_t,
    q1: uint16x8_t,
    hev: uint16x8_t,
) -> (uint16x8_t, uint16x8_t, uint16x8_t, uint16x8_t) {
    let s = BPC - 8;
    let lo = vdupq_n_s16((-128i32 << s) as i16);
    let hi = vdupq_n_s16(((128i32 << s) - 1) as i16);
    let iclip = |x: int16x8_t| vminq_s16(vmaxq_s16(x, lo), hi);
    let sp1 = vreinterpretq_s16_u16(p1);
    let sp0 = vreinterpretq_s16_u16(p0);
    let sq0 = vreinterpretq_s16_u16(q0);
    let sq1 = vreinterpretq_s16_u16(q1);
    let f = vandq_s16(iclip(vsubq_s16(sp1, sq1)), vreinterpretq_s16_u16(hev));
    let f = iclip(vaddq_s16(vmulq_n_s16(vsubq_s16(sq0, sp0), 3), f));
    let f1 = vshrq_n_s16::<3>(vminq_s16(vaddq_s16(f, vdupq_n_s16(4)), hi));
    let f2 = vshrq_n_s16::<3>(vminq_s16(vaddq_s16(f, vdupq_n_s16(3)), hi));
    let np0 = kirp::<BPC>(vaddq_s16(sp0, f2));
    let nq0 = kirp::<BPC>(vsubq_s16(sq0, f1));
    let f3 = vrshrq_n_s16::<1>(f1);
    let np1 = kirp::<BPC>(vaddq_s16(sp1, f3));
    let nq1 = kirp::<BPC>(vsubq_s16(sq1, f3));
    (vbslq_u16(hev, p1, np1), np0, nq0, vbslq_u16(hev, q1, nq1))
}

/// 8 dokunuşlu süzgeç: `[p2', p1', p0', q0', q1', q2']`, `(Σ + 4) >> 3`.
#[target_feature(enable = "neon")]
#[inline]
fn f8(
    p3: uint16x8_t,
    p2: uint16x8_t,
    p1: uint16x8_t,
    p0: uint16x8_t,
    q0: uint16x8_t,
    q1: uint16x8_t,
    q2: uint16x8_t,
    q3: uint16x8_t,
) -> [uint16x8_t; 6] {
    let a = vaddq_u16;
    let d = vsubq_u16;
    // 3·p3 + 2·p2 + p1 + p0 + q0
    let mut s = a(
        a(vmulq_n_u16(p3, 3), vshlq_n_u16::<1>(p2)),
        a(a(p1, p0), q0),
    );
    let o0 = vrshrq_n_u16::<3>(s);
    s = a(d(s, a(p3, p2)), a(p1, q1));
    let o1 = vrshrq_n_u16::<3>(s);
    s = a(d(s, a(p3, p1)), a(p0, q2));
    let o2 = vrshrq_n_u16::<3>(s);
    s = a(d(s, a(p3, p0)), a(q0, q3));
    let o3 = vrshrq_n_u16::<3>(s);
    s = a(d(s, a(p2, q0)), a(q1, q3));
    let o4 = vrshrq_n_u16::<3>(s);
    s = a(d(s, a(p1, q1)), a(q2, q3));
    let o5 = vrshrq_n_u16::<3>(s);
    [o0, o1, o2, o3, o4, o5]
}

/// 6 dokunuşlu süzgeç (kroma): `[p1', p0', q0', q1']`.
#[target_feature(enable = "neon")]
#[inline]
fn f6(
    p2: uint16x8_t,
    p1: uint16x8_t,
    p0: uint16x8_t,
    q0: uint16x8_t,
    q1: uint16x8_t,
    q2: uint16x8_t,
) -> [uint16x8_t; 4] {
    let a = vaddq_u16;
    let d = vsubq_u16;
    // 3·p2 + 2·p1 + 2·p0 + q0
    let mut s = a(
        a(vmulq_n_u16(p2, 3), vshlq_n_u16::<1>(p1)),
        a(vshlq_n_u16::<1>(p0), q0),
    );
    let o0 = vrshrq_n_u16::<3>(s);
    s = a(d(s, a(p2, p2)), a(q0, q1));
    let o1 = vrshrq_n_u16::<3>(s);
    s = a(d(s, a(p2, p1)), a(q1, q2));
    let o2 = vrshrq_n_u16::<3>(s);
    s = a(d(s, a(p1, p0)), a(q2, q2));
    let o3 = vrshrq_n_u16::<3>(s);
    [o0, o1, o2, o3]
}

/// 16 dokunuşlu süzgeç: `[p5', …, q5']`, `(Σ + 8) >> 4`.
/// `r` = `[p6, p5, p4, p3, p2, p1, p0, q0, q1, q2, q3, q4, q5, q6]`.
#[target_feature(enable = "neon")]
#[inline]
fn f16(r: &[uint16x8_t; 14]) -> [uint16x8_t; 12] {
    let [p6, p5, p4, p3, p2, p1, p0, q0, q1, q2, q3, q4, q5, q6] = *r;
    let a = vaddq_u16;
    // 7·p6 + 2·p5 + 2·p4 + p3 + p2 + p1 + p0 + q0
    let mut s = a(
        a(vmulq_n_u16(p6, 7), vshlq_n_u16::<1>(a(p5, p4))),
        a(a(a(p3, p2), a(p1, p0)), q0),
    );
    let mut o = [vdupq_n_u16(0); 12];
    o[0] = vrshrq_n_u16::<4>(s);
    let adim = |s: &mut uint16x8_t, x: uint16x8_t, y: uint16x8_t, z: uint16x8_t, w: uint16x8_t| {
        *s = vaddq_u16(vsubq_u16(*s, vaddq_u16(x, y)), vaddq_u16(z, w));
        vrshrq_n_u16::<4>(*s)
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

/// Luma şerit süzgeci (bkz. `lf8::suz_luma`). `UZUN` değilse yalnız `r[3..=10]` geçerlidir.
#[target_feature(enable = "neon")]
#[inline]
fn suz_luma<const BPC: u32, const UZUN: bool>(
    r: &mut [uint16x8_t; 14],
    g: &Grup,
) -> Option<(usize, usize)> {
    let [p3, p2, p1, p0, q0, q1, q2, q3] = [r[3], r[4], r[5], r[6], r[7], r[8], r[9], r[10]];
    let ap1p0 = vabdq_u16(p1, p0);
    let aq1q0 = vabdq_u16(q1, q0);
    let edge = vaddq_u16(
        vshlq_n_u16::<1>(vabdq_u16(p0, q0)),
        vshrq_n_u16::<1>(vabdq_u16(p1, q1)),
    );
    let max_ic = vmaxq_u16(ap1p0, aq1q0);
    let mut fm = vandq_u16(
        g.var,
        vandq_u16(vcleq_u16(max_ic, g.i), vcleq_u16(edge, g.e)),
    );
    let genis_ok = vcleq_u16(
        vmaxq_u16(
            vmaxq_u16(vabdq_u16(p2, p1), vabdq_u16(q2, q1)),
            vmaxq_u16(vabdq_u16(p3, p2), vabdq_u16(q3, q2)),
        ),
        g.i,
    );
    fm = vandq_u16(fm, vorrq_u16(vmvnq_u16(g.genis), genis_ok));
    if vmaxvq_u16(fm) == 0 {
        return None;
    }
    let hev = vcgtq_u16(max_ic, g.h);
    let (np1, np0, nq0, nq1) = dar::<BPC>(p1, p0, q0, q1, hev);
    let mut op2 = p2;
    let mut op1 = vbslq_u16(fm, np1, p1);
    let mut op0 = vbslq_u16(fm, np0, p0);
    let mut oq0 = vbslq_u16(fm, nq0, q0);
    let mut oq1 = vbslq_u16(fm, nq1, q1);
    let mut oq2 = q2;

    let f = vdupq_n_u16(1 << (BPC - 8));
    let flat8in = vcleq_u16(
        vmaxq_u16(
            vmaxq_u16(vmaxq_u16(vabdq_u16(p2, p0), max_ic), vabdq_u16(q2, q0)),
            vmaxq_u16(vabdq_u16(p3, p0), vabdq_u16(q3, q0)),
        ),
        f,
    );
    let mut sel8 = vandq_u16(vandq_u16(fm, g.genis), flat8in);
    let mut sel16 = vdupq_n_u16(0);
    if UZUN {
        let flat8out = vcleq_u16(
            vmaxq_u16(
                vmaxq_u16(vabdq_u16(r[0], p0), vabdq_u16(r[1], p0)),
                vmaxq_u16(
                    vmaxq_u16(vabdq_u16(r[2], p0), vabdq_u16(r[11], q0)),
                    vmaxq_u16(vabdq_u16(r[12], q0), vabdq_u16(r[13], q0)),
                ),
            ),
            f,
        );
        sel16 = vandq_u16(vandq_u16(sel8, g.uzun), flat8out);
        sel8 = vbicq_u16(sel8, sel16);
    }
    let var8 = vmaxvq_u16(sel8) != 0;
    let var16 = UZUN && vmaxvq_u16(sel16) != 0;
    if var8 {
        let o = f8(p3, p2, p1, p0, q0, q1, q2, q3);
        op2 = vbslq_u16(sel8, o[0], op2);
        op1 = vbslq_u16(sel8, o[1], op1);
        op0 = vbslq_u16(sel8, o[2], op0);
        oq0 = vbslq_u16(sel8, o[3], oq0);
        oq1 = vbslq_u16(sel8, o[4], oq1);
        oq2 = vbslq_u16(sel8, o[5], oq2);
    }
    if var16 {
        let o = f16(r);
        let s = |k: usize, eski: uint16x8_t| vbslq_u16(sel16, o[k], eski);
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

/// Dar şerit süzgeci (grupta geniş sınıflı şerit yok): `r` = `p1, p0, q0, q1`;
/// `suz_luma` / `suz_kroma`'nın `genis == 0` özel durumu. Süzülen şerit yoksa `false`.
#[target_feature(enable = "neon")]
#[inline]
fn suz_dar<const BPC: u32>(r: &mut [uint16x8_t; 4], g: &Grup) -> bool {
    let [p1, p0, q0, q1] = *r;
    let edge = vaddq_u16(
        vshlq_n_u16::<1>(vabdq_u16(p0, q0)),
        vshrq_n_u16::<1>(vabdq_u16(p1, q1)),
    );
    let max_ic = vmaxq_u16(vabdq_u16(p1, p0), vabdq_u16(q1, q0));
    let fm = vandq_u16(
        g.var,
        vandq_u16(vcleq_u16(max_ic, g.i), vcleq_u16(edge, g.e)),
    );
    if vmaxvq_u16(fm) == 0 {
        return false;
    }
    let (np1, np0, nq0, nq1) = dar::<BPC>(p1, p0, q0, q1, vcgtq_u16(max_ic, g.h));
    *r = [
        vbslq_u16(fm, np1, p1),
        vbslq_u16(fm, np0, p0),
        vbslq_u16(fm, nq0, q0),
        vbslq_u16(fm, nq1, q1),
    ];
    true
}

/// Kroma şerit süzgeci (`wd` 4/6). `r[4..=9]` = `p2..q2`.
#[target_feature(enable = "neon")]
#[inline]
fn suz_kroma<const BPC: u32>(r: &mut [uint16x8_t; 14], g: &Grup) -> Option<(usize, usize)> {
    let [p2, p1, p0, q0, q1, q2] = [r[4], r[5], r[6], r[7], r[8], r[9]];
    let ap1p0 = vabdq_u16(p1, p0);
    let aq1q0 = vabdq_u16(q1, q0);
    let edge = vaddq_u16(
        vshlq_n_u16::<1>(vabdq_u16(p0, q0)),
        vshrq_n_u16::<1>(vabdq_u16(p1, q1)),
    );
    let max_ic = vmaxq_u16(ap1p0, aq1q0);
    let mut fm = vandq_u16(
        g.var,
        vandq_u16(vcleq_u16(max_ic, g.i), vcleq_u16(edge, g.e)),
    );
    let genis_ok = vcleq_u16(vmaxq_u16(vabdq_u16(p2, p1), vabdq_u16(q2, q1)), g.i);
    fm = vandq_u16(fm, vorrq_u16(vmvnq_u16(g.genis), genis_ok));
    if vmaxvq_u16(fm) == 0 {
        return None;
    }
    let hev = vcgtq_u16(max_ic, g.h);
    let (np1, np0, nq0, nq1) = dar::<BPC>(p1, p0, q0, q1, hev);
    let mut op1 = vbslq_u16(fm, np1, p1);
    let mut op0 = vbslq_u16(fm, np0, p0);
    let mut oq0 = vbslq_u16(fm, nq0, q0);
    let mut oq1 = vbslq_u16(fm, nq1, q1);
    let flat6 = vcleq_u16(
        vmaxq_u16(vmaxq_u16(vabdq_u16(p2, p0), max_ic), vabdq_u16(q2, q0)),
        vdupq_n_u16(1 << (BPC - 8)),
    );
    let sel6 = vandq_u16(vandq_u16(fm, g.genis), flat6);
    if vmaxvq_u16(sel6) != 0 {
        let o = f6(p2, p1, p0, q0, q1, q2);
        op1 = vbslq_u16(sel6, o[0], op1);
        op0 = vbslq_u16(sel6, o[1], op0);
        oq0 = vbslq_u16(sel6, o[2], oq0);
        oq1 = vbslq_u16(sel6, o[3], oq1);
    }
    r[5] = op1;
    r[6] = op0;
    r[7] = oq0;
    r[8] = oq1;
    Some((5, 8))
}

/// 8×8 16 bit devriği; kendi tersidir.
#[target_feature(enable = "neon")]
#[inline]
fn devrik8(a: [uint16x8_t; 8]) -> [uint16x8_t; 8] {
    let t0 = vtrn1q_u16(a[0], a[1]);
    let t1 = vtrn2q_u16(a[0], a[1]);
    let t2 = vtrn1q_u16(a[2], a[3]);
    let t3 = vtrn2q_u16(a[2], a[3]);
    let t4 = vtrn1q_u16(a[4], a[5]);
    let t5 = vtrn2q_u16(a[4], a[5]);
    let t6 = vtrn1q_u16(a[6], a[7]);
    let t7 = vtrn2q_u16(a[6], a[7]);
    let w = |x| vreinterpretq_u32_u16(x);
    let u0 = vtrn1q_u32(w(t0), w(t2));
    let u2 = vtrn2q_u32(w(t0), w(t2));
    let u1 = vtrn1q_u32(w(t1), w(t3));
    let u3 = vtrn2q_u32(w(t1), w(t3));
    let u4 = vtrn1q_u32(w(t4), w(t6));
    let u6 = vtrn2q_u32(w(t4), w(t6));
    let u5 = vtrn1q_u32(w(t5), w(t7));
    let u7 = vtrn2q_u32(w(t5), w(t7));
    let d = |x| vreinterpretq_u64_u16(vreinterpretq_u16_u32(x));
    let b = |x| vreinterpretq_u16_u64(x);
    [
        b(vtrn1q_u64(d(u0), d(u4))),
        b(vtrn1q_u64(d(u1), d(u5))),
        b(vtrn1q_u64(d(u2), d(u6))),
        b(vtrn1q_u64(d(u3), d(u7))),
        b(vtrn2q_u64(d(u0), d(u4))),
        b(vtrn2q_u64(d(u1), d(u5))),
        b(vtrn2q_u64(d(u2), d(u6))),
        b(vtrn2q_u64(d(u3), d(u7))),
    ]
}

#[target_feature(enable = "neon")]
#[inline]
fn yukle(dst: &[u8], at: usize) -> uint16x8_t {
    vreinterpretq_u16_u8(load_u8x16(chunk::<u8, 16>(dst, at)))
}

#[target_feature(enable = "neon")]
#[inline]
fn yaz(dst: &mut [u8], at: usize, v: uint16x8_t) {
    store_u8x16(chunk_mut::<u8, 16>(dst, at), vreinterpretq_u8_u16(v));
}

/// Şerit parametreleri: iki kenarın `L` ve `wd` değerleri (kenar başı yolun korumalarıyla).
#[inline(always)]
fn seritler<const PLANE: usize>(
    kod: [u8; 2],
    l_of: impl Fn(usize) -> u8,
    kenar_ok: impl Fn(u8) -> bool,
) -> ([u8; 2], [u8; 2]) {
    let mut l = [0u8; 2];
    let mut wd = [0u8; 2];
    for k in 0..2 {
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

/// Kroma satır kenarı grubu (`dir == 1`, LF-4 L4): `gy` satırında `gx0..gx0+2` sütun
/// kenarları (satır başına 8 piksel). `false`: grup yolu uygun değil (luma ya da kenar başı
/// yol). Luma: wd8 / wd16 çiftlerinde mikro +%37…+%50 (satır dışı biçim daha kötü).
#[target_feature(enable = "neon")]
pub(super) fn grup_v<const BPC: u32, const PLANE: usize>(
    dst: &mut [u8],
    stride: usize,
    level: &[[u8; 4]],
    lvl_stride: usize,
    lvl_idx: usize,
    lut: &LimLut,
    gx0: usize,
    gy: usize,
    kod: [u8; 2],
) -> bool {
    if PLANE != 1 || kod.iter().any(|&k| k > 2) {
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
    if l == [0; 2] {
        return true;
    }
    let g = Grup::kur::<BPC, PLANE>(l, wd, lut);
    let genis = wd.contains(&6);
    let off = gy * 4 * stride + gx0 * 8;
    // Satır `i` (`r` dizini) = `off + (i - 7) * stride`.
    let (ilk, son) = if genis { (4, 9) } else { (5, 8) };
    if off + ilk * stride < 7 * stride || off + (son - 7) * stride + 16 > dst.len() {
        return false;
    }
    let at = |i: usize| off + i * stride - 7 * stride;
    if !genis {
        let mut r = [vdupq_n_u16(0); 4];
        for k in 0..4 {
            r[k] = yukle(dst, at(5 + k));
        }
        if suz_dar::<BPC>(&mut r, &g) {
            for k in 0..4 {
                yaz(dst, at(5 + k), r[k]);
            }
        }
        return true;
    }
    let mut r = [vdupq_n_u16(0); 14];
    for i in ilk..=son {
        r[i] = yukle(dst, at(i));
    }
    if let Some((a, b)) = suz_kroma::<BPC>(&mut r, &g) {
        for i in a..=b {
            yaz(dst, at(i), r[i]);
        }
    }
    true
}

/// Sütun kenarı grubu (`dir == 0`): `gx` sütununda `gy0..gy0+2` satır kenarları (8 piksel
/// satırı). `false`: grup yolu uygun değil (kenar başı yol).
#[target_feature(enable = "neon")]
pub(super) fn grup_h<const BPC: u32, const PLANE: usize>(
    dst: &mut [u8],
    stride: usize,
    level: &[[u8; 4]],
    lvl_stride: usize,
    lvl_idx: usize,
    lut: &LimLut,
    gx: usize,
    gy0: usize,
    kod: [u8; 2],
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
    if l == [0; 2] {
        return true;
    }
    let g = Grup::kur::<BPC, PLANE>(l, wd, lut);
    let uzun = wd.contains(&16);
    let x = gx * 4;
    let row0 = gy0 * 4 * stride;
    let (sol, genislik) = if uzun { (8, 16) } else { (4, 8) };
    if x < sol || row0 + 7 * stride + (x - sol + genislik) * 2 > dst.len() {
        return false;
    }
    let at = |i: usize| row0 + i * stride + (x - sol) * 2;
    if uzun {
        let mut sl = [vdupq_n_u16(0); 8];
        let mut sg = [vdupq_n_u16(0); 8];
        for i in 0..8 {
            sl[i] = yukle(dst, at(i));
            sg[i] = yukle(dst, at(i) + 16);
        }
        // Sol: p7..p0, sağ: q0..q7.
        let cl = devrik8(sl);
        let cg = devrik8(sg);
        let mut r = [vdupq_n_u16(0); 14];
        r[..7].copy_from_slice(&cl[1..]);
        r[7..].copy_from_slice(&cg[..7]);
        if suz_luma::<BPC, true>(&mut r, &g).is_none() {
            return true;
        }
        let mut cl = cl;
        let mut cg = cg;
        cl[1..].copy_from_slice(&r[..7]);
        cg[..7].copy_from_slice(&r[7..]);
        let sl = devrik8(cl);
        let sg = devrik8(cg);
        for i in 0..8 {
            yaz(dst, at(i), sl[i]);
            yaz(dst, at(i) + 16, sg[i]);
        }
    } else {
        let mut a = [vdupq_n_u16(0); 8];
        for i in 0..8 {
            a[i] = yukle(dst, at(i));
        }
        let mut c = devrik8(a);
        let mut r = [vdupq_n_u16(0); 14];
        r[3..11].copy_from_slice(&c);
        let aralik = if PLANE == 1 {
            suz_kroma::<BPC>(&mut r, &g)
        } else {
            suz_luma::<BPC, false>(&mut r, &g)
        };
        if aralik.is_none() {
            return true;
        }
        c.copy_from_slice(&r[3..11]);
        let a = devrik8(c);
        for i in 0..8 {
            yaz(dst, at(i), a[i]);
        }
    }
    true
}
