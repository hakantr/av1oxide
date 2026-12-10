//! `aarch64` NEON 10 / 12 bpc yönlü intra tahmin (`Z2`) — dav1d
//! `ipred_z2_fill*_16bpc_neon`, `ipred_z1_filter_edge_16bpc_neon` ve
//! `ipred_z{1,2}_upsample_edge_16bpc_neon` düzeni (`ipred8.rs`'in `u16` karşılığı).
//!
//! Kenarlar `u16` yerel dizilerde tutulur. Kenar süzgeci ve yukarı örnekleme
//! okuma kesmesini (`[from, to − 1]`) önceden doldurulmuş bir dolgu dizisine
//! taşır; vektör döngüleri sınır denetimi ve skaler baş / kuyruk içermez.
//!
//! - `Z2`: üst şerit doğrudan yüklenir; sol değerler ters çevrilmiş sol kenar
//!   (`L[0]` = sol-üst) üzerinde şerit başı bayt `tbl` toplamasıyla alınır
//!   (`u16` öğe `k` → bayt `2k`, `2k + 1`), karışık şeritte `bsl` ile seçilir.
//!   Genel yolda sütun grubu (`8` piksel) dışta, satır içte döner; sol indis /
//!   kesir grup başına yazmaçta kalır. `w = 4`'te iki satır tek vektördedir
//!   (dav1d w4 düzeni).
//! - 4x4: kenar iki `u16x8` yüklemesiyle
//!   yazmaca alınır; süzgeç / yukarı örnekleme yazmaçta yapılır, `16` piksel
//!   tek `tbl` tablosundan (`64` bayt) üretilir (ara tampon yok). Kenar tamponu
//!   bu yüklemeyi kapsamıyorsa genel yola düşülür.
//!
//! **Ara değer** `(b0·(64 − f) + b1·f + 32) >> 6` (`f = 0..62` çift): 12 bpc'de
//! `4095 · 64 = 262 080 > 65 535`, yani çarpım `u16` şeridine sığmaz (10 bpc'de
//! de `1023 · 64 = 65 472` sınırdadır, toplam taşar). `64·b0` 64'ün katı
//! olduğundan sonuç `b0 + ⌊(f·(b1 − b0) + 32) / 64⌋`'dir; `d = b1 − b0`,
//! `|d| ≤ 4095` `i16`'ya sığar ve `sqrdmulh(d, f·512)` tam olarak
//! `(2·d·f·512 + 2^15) >> 16 = ⌊(d·f + 32) / 64⌋` verir (`f·512 ≤ 31 744 < 2^15`,
//! doyma yok). Böylece 8 piksel üç `.8h` komutuyla hesaplanır (dav1d `.4s`
//! `umull` / `umlal` + `rshrn` ya da w4'te `ushll #6` + `smlal` kullanır).

#![forbid(unsafe_code)]
#![allow(clippy::too_many_arguments)]

use core::arch::aarch64::{
    int16x8_t, uint8x16_t, uint8x16x2_t, uint8x16x4_t, uint16x4_t, uint16x8_t, vaddl_high_u16,
    vaddl_u16, vaddq_s16, vaddq_u16, vandq_s16, vbslq_u16, vcgezq_s16, vcltq_u16, vcombine_s16,
    vcombine_u16, vdup_n_s16, vdup_n_u16, vdupq_n_s16, vdupq_n_u8, vdupq_n_u16, vextq_u16,
    vget_high_u16, vget_low_u16, vminq_u16, vmlsq_s16, vmulq_n_s16, vmulq_n_u16, vmulq_n_u32,
    vmulq_s16, vqrdmulhq_s16, vqrshrun_high_n_s32, vqrshrun_n_s32, vqtbl2q_u8, vqtbl4q_u8,
    vqtbx2q_u8, vqtbx4q_u8, vreinterpret_u8_u16, vreinterpret_u16_u8, vreinterpretq_s16_u16,
    vreinterpretq_s32_u32, vreinterpretq_u8_u16, vreinterpretq_u16_s16, vreinterpretq_u16_u8,
    vreinterpretq_u16_u64, vreinterpretq_u64_u16, vrev64q_u16, vrshrq_n_u16, vshlq_n_s16,
    vshlq_n_u16, vshlq_s16, vshrq_n_s16, vsubq_s16, vsubq_s32, vsubq_u8, vsubq_u16, vuzp1q_u16,
    vuzp2q_u16, vzip1q_u16, vzip1q_u64, vzip2q_u16,
};

use super::ipred::{get_filter_strength, get_upsample};
use super::mem::{
    chunk, chunk_mut, load_i16x8, load_u8x8, load_u8x16, load_u16x8, store_u8x8, store_u8x16,
    store_u16x4, store_u16x8,
};
use crate::dsp::ipred::Edge;
use crate::dsp::ipred_tables::DR_INTRA_DERIVATIVE;

/// Şerit indisleri `0..8`.
const SERIT: [u16; 8] = [0, 1, 2, 3, 4, 5, 6, 7];

#[inline(always)]
const fn bd_max<const BPC: u32>() -> u16 {
    ((1u32 << BPC) - 1) as u16
}

#[target_feature(enable = "neon")]
#[inline]
fn yukle(s: &[u16], at: usize) -> uint16x8_t {
    load_u16x8(chunk::<u16, 8>(s, at))
}

/// Kenar tamponundan `8` piksel (`rel` = sol-üste göre piksel konumu).
#[target_feature(enable = "neon")]
#[inline]
fn kenar8(edge: Edge<'_>, rel: isize) -> uint16x8_t {
    let o = (edge.topleft as isize + 2 * rel) as usize;
    vreinterpretq_u16_u8(load_u8x16(chunk::<u8, 16>(edge.bytes, o)))
}

/// Kenar tamponundan tek piksel.
#[inline(always)]
fn kenar1(edge: Edge<'_>, rel: isize) -> u16 {
    let o = (edge.topleft as isize + 2 * rel) as usize;
    u16::from_le_bytes([edge.bytes[o], edge.bytes[o + 1]])
}

/// `(b0·(64 − f) + b1·f + 32) >> 6`, `8` şerit (`f` = `0..62`; modül belgesi).
#[target_feature(enable = "neon")]
#[inline]
fn ara(b0: uint16x8_t, b1: uint16x8_t, f: int16x8_t) -> uint16x8_t {
    let d = vsubq_s16(vreinterpretq_s16_u16(b1), vreinterpretq_s16_u16(b0));
    let t = vqrdmulhq_s16(d, vshlq_n_s16::<9>(f));
    vreinterpretq_u16_s16(vaddq_s16(vreinterpretq_s16_u16(b0), t))
}

/// `v`'nin ilk `n` (`4` ya da `8`) pikselini `dst[off..]`'a (bayt) yazar.
#[target_feature(enable = "neon")]
#[inline]
fn yaz(dst: &mut [u8], off: usize, n: usize, v: uint16x8_t) {
    if n >= 8 {
        store_u8x16(chunk_mut::<u8, 16>(dst, off), vreinterpretq_u8_u16(v));
    } else {
        store_u8x8(
            chunk_mut::<u8, 8>(dst, off),
            vreinterpret_u8_u16(vget_low_u16(v)),
        );
    }
}

/// `u16` öğe indisleri (`0..=127`) → `tbl` bayt indisleri (`2k`, `2k + 1`).
#[target_feature(enable = "neon")]
#[inline]
fn bayt_idx(k: int16x8_t) -> uint8x16_t {
    // `k·514 + 256` = `2k | (2k + 1) << 8` (küçük sonlu); `u16` sarması zararsız.
    vreinterpretq_u8_u16(vaddq_u16(
        vmulq_n_u16(vreinterpretq_u16_s16(k), 514),
        vdupq_n_u16(256),
    ))
}

/// `l[i] = s[m - i]`, `i = 0..=m` (vektör ters çevirme + skaler kalan).
#[target_feature(enable = "neon")]
#[inline]
fn ters(l: &mut [u16], s: &[u16], m: usize) {
    let n = m + 1;
    let mut i = 0usize;
    while i + 8 <= n {
        let v = vrev64q_u16(yukle(s, n - 8 - i));
        store_u16x8(chunk_mut::<u16, 8>(l, i), vextq_u16::<4>(v, v));
        i += 8;
    }
    while i < n {
        l[i] = s[m - i];
        i += 1;
    }
}

/// Dolgu dizisi: `p[k] = in[clamp(k − kay, from, to − 1)]`, `k = 0..n`;
/// `in[j]` = kenarın `in_base + j` konumundaki pikseli. `p[n..]` belirsizdir
/// (vektör döngülerinin `n` ötesi okuması yalnız atılan şeritleri besler).
#[target_feature(enable = "neon")]
#[inline]
fn dolgu(
    p: &mut [u16],
    n: usize,
    kay: isize,
    edge: Edge<'_>,
    in_base: isize,
    from: isize,
    to: isize,
) {
    let hi = to - 1;
    let k0 = (from + kay).clamp(0, n as isize) as usize;
    let k1 = (hi + kay + 1).clamp(k0 as isize, n as isize) as usize;
    let sol = kenar1(edge, in_base + from);
    let sag = kenar1(edge, in_base + hi);
    // Sol dolgu (`k0 ≤ 2` çağıranlarda): tek vektör deposu, kopya üzerine yazar.
    if k0 <= 8 {
        store_u16x8(chunk_mut::<u16, 8>(p, 0), vdupq_n_u16(sol));
    } else {
        p[..k0].fill(sol);
    }
    // `p[k] = in[k − kay]`, `k ∈ [k0, k1)`: 8'li, 4'lü yükleme + skaler kalan.
    let mut k = k0;
    while k + 8 <= k1 {
        store_u16x8(
            chunk_mut::<u16, 8>(p, k),
            kenar8(edge, in_base + k as isize - kay),
        );
        k += 8;
    }
    if k + 4 <= k1 {
        let o = (edge.topleft as isize + 2 * (in_base + k as isize - kay)) as usize;
        store_u16x4(
            chunk_mut::<u16, 4>(p, k),
            vreinterpret_u16_u8(load_u8x8(chunk::<u8, 8>(edge.bytes, o))),
        );
        k += 4;
    }
    while k < k1 {
        p[k] = kenar1(edge, in_base + k as isize - kay);
        k += 1;
    }
    // Sağ dolgu `[k1, n)`: vektör depoları.
    let sv = vdupq_n_u16(sag);
    let mut k = k1;
    while k < n {
        if k + 8 <= p.len() {
            store_u16x8(chunk_mut::<u16, 8>(p, k), sv);
            k += 8;
        } else {
            p[k..n].fill(sag);
            break;
        }
    }
}

/// `5` musluklu kenar süzgeci (`strength` `1..=3`), `8` şerit: şerit `j`, `a..e`
/// = `x[j−2..=j+2]`. 12 bpc'de en büyük toplam `16 · 4095 = 65 520` `u16`'ya sığar.
#[target_feature(enable = "neon")]
#[inline]
fn suz8(
    a: uint16x8_t,
    b: uint16x8_t,
    c: uint16x8_t,
    d: uint16x8_t,
    e: uint16x8_t,
    strength: usize,
) -> uint16x8_t {
    match strength {
        1 => vrshrq_n_u16::<2>(vaddq_u16(vaddq_u16(b, d), vshlq_n_u16::<1>(c))),
        2 => vrshrq_n_u16::<4>(vaddq_u16(
            vmulq_n_u16(vaddq_u16(b, d), 5),
            vmulq_n_u16(c, 6),
        )),
        _ => vrshrq_n_u16::<3>(vaddq_u16(
            vaddq_u16(a, e),
            vshlq_n_u16::<1>(vaddq_u16(vaddq_u16(b, c), d)),
        )),
    }
}

/// Yukarı örnekleme ara değeri `clip((9·(b + c) − a − d + 8) >> 4, 0, max)`, `8` şerit.
/// `9 · 2 · 4095 = 73 710` `u16`'yı aştığından `.4s`'te hesaplanır.
#[target_feature(enable = "neon")]
#[inline]
fn yukari8<const BPC: u32>(
    a: uint16x8_t,
    b: uint16x8_t,
    c: uint16x8_t,
    d: uint16x8_t,
) -> uint16x8_t {
    let lo = vsubq_s32(
        vreinterpretq_s32_u32(vmulq_n_u32(vaddl_u16(vget_low_u16(b), vget_low_u16(c)), 9)),
        vreinterpretq_s32_u32(vaddl_u16(vget_low_u16(a), vget_low_u16(d))),
    );
    let hi = vsubq_s32(
        vreinterpretq_s32_u32(vmulq_n_u32(vaddl_high_u16(b, c), 9)),
        vreinterpretq_s32_u32(vaddl_high_u16(a, d)),
    );
    vminq_u16(
        vqrshrun_high_n_s32::<4>(vqrshrun_n_s32::<4>(lo), hi),
        vdupq_n_u16(bd_max::<BPC>()),
    )
}

/// 10/12 bpc yönlü kenar süzgeci (dav1d `filter_edge`): `out[i]`, `i` için
/// `[lim_from, lim_to)` dışında kesilmiş ham değer, içinde `5` musluklu süzgeç.
/// `out` en az `sz` yukarı `8`'e yuvarlanmış uzunlukta olmalı (fazlası çöp).
#[target_feature(enable = "neon")]
pub(super) fn kenar_suz(
    out: &mut [u16],
    sz: usize,
    lim_from: isize,
    lim_to: isize,
    edge: Edge<'_>,
    in_base: isize,
    from: isize,
    to: isize,
    strength: usize,
) {
    // `sz ≤ 64` (`Z2`): `n = sz + 4`, sağ dolgu deposu `≤ n + 7`.
    let mut p = [0u16; 80];
    dolgu(&mut p, sz + 4, 2, edge, in_base, from, to);
    let mut i = 0usize;
    while i < sz {
        let r = suz8(
            yukle(&p, i),
            yukle(&p, i + 1),
            yukle(&p, i + 2),
            yukle(&p, i + 3),
            yukle(&p, i + 4),
            strength,
        );
        store_u16x8(chunk_mut::<u16, 8>(out, i), r);
        i += 8;
    }
    let copy_end = usize::try_from(lim_from).map_or(0, |v| v.min(sz));
    let filter_end = usize::try_from(lim_to).map_or(0, |v| v.min(sz));
    // Süzülmeyen uçlar (çoğu çağrıda boş): ham değer.
    if copy_end > 0 {
        out[..copy_end].copy_from_slice(&p[2..copy_end + 2]);
    }
    let fe = filter_end.max(copy_end);
    if fe < sz {
        out[fe..sz].copy_from_slice(&p[fe + 2..sz + 2]);
    }
}

/// 10/12 bpc yönlü kenar yukarı örneklemesi (dav1d `upsample_edge`):
/// `out[2i] = in[i]`, `out[2i+1] = clip((9·(in[i]+in[i+1]) − in[i−1] − in[i+2] + 8) >> 4)`.
/// `hsz ≤ 17`; `out` en az `40` öğe olmalı (fazlası çöp).
#[target_feature(enable = "neon")]
pub(super) fn kenar_yukari<const BPC: u32>(
    out: &mut [u16],
    hsz: usize,
    edge: Edge<'_>,
    in_base: isize,
    from: isize,
    to: isize,
) {
    let mut p = [0u16; 24];
    dolgu(&mut p, hsz + 2, 1, edge, in_base, from, to);
    let mut i = 0usize;
    while i + 1 < hsz {
        let b = yukle(&p, i + 1);
        let tek = yukari8::<BPC>(yukle(&p, i), b, yukle(&p, i + 2), yukle(&p, i + 3));
        store_u16x8(chunk_mut::<u16, 8>(out, 2 * i), vzip1q_u16(b, tek));
        store_u16x8(chunk_mut::<u16, 8>(out, 2 * i + 8), vzip2q_u16(b, tek));
        i += 8;
    }
    out[2 * (hsz - 1)] = p[hsz];
}

/// Sol kenar tablosu toplama: `L[k]`, `k ≤ 79` (bayt `tbl`: `0..64`, `64..128`, `128..160`).
#[target_feature(enable = "neon")]
#[inline]
fn topla(
    t0: uint8x16x4_t,
    t1: uint8x16x4_t,
    t2: uint8x16x2_t,
    tek: bool,
    idx: uint8x16_t,
) -> uint16x8_t {
    let r = vqtbl4q_u8(t0, idx);
    if tek {
        return vreinterpretq_u16_u8(r);
    }
    let r = vqtbx4q_u8(r, t1, vsubq_u8(idx, vdupq_n_u8(64)));
    vreinterpretq_u16_u8(vqtbx2q_u8(r, t2, vsubq_u8(idx, vdupq_n_u8(128))))
}

/// `Z2` (`90 < açı < 180`), 10 / 12 bpc.
#[target_feature(enable = "neon")]
pub(super) fn z2<const BPC: u32>(
    dst: &mut [u8],
    stride: usize,
    edge: Edge<'_>,
    w: usize,
    h: usize,
    angle_in: usize,
    max_width: usize,
    max_height: usize,
) {
    if w == 4 && h == 4 && z2_4x4::<BPC>(dst, stride, edge, angle_in, max_width, max_height) {
        return;
    }
    const TB: usize = 16;
    let angle = angle_in & 511;
    let is_sm = ((angle_in >> 9) & 1) == 1;
    let enable = (angle_in >> 10) != 0;
    let mut dy = i32::from(DR_INTRA_DERIVATIVE[(angle - 90) >> 1]);
    let mut dx = i32::from(DR_INTRA_DERIVATIVE[(180 - angle) >> 1]);
    let up_l = enable && get_upsample(w + h, 180 - angle, is_sm);
    let up_a = enable && get_upsample(w + h, angle - 90, is_sm);
    let tl = kenar1(edge, 0);
    // `t[TB + k]` = üst konum `k` (`k = 0` sol-üst); `l[q]` = sol konum `−q`.
    let mut t = [0u16; 88];
    let mut l = [0u16; 80];

    if up_a {
        kenar_yukari::<BPC>(&mut t[TB..], w + 1, edge, 0, 0, (w + 1) as isize);
        dx <<= 1;
    } else {
        let s = if enable {
            get_filter_strength(w + h, angle - 90, is_sm)
        } else {
            0
        };
        if s > 0 {
            kenar_suz(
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
        } else if w == 4 {
            let o = edge.topleft + 2;
            let v = vreinterpret_u16_u8(load_u8x8(chunk::<u8, 8>(edge.bytes, o)));
            store_u16x4(chunk_mut::<u16, 4>(&mut t, TB + 1), v);
        } else {
            let mut k = 0;
            while k < w {
                store_u16x8(
                    chunk_mut::<u16, 8>(&mut t, TB + 1 + k),
                    kenar8(edge, 1 + k as isize),
                );
                k += 8;
            }
        }
    }
    if up_l {
        let mut raw = [0u16; 24];
        kenar_yukari::<BPC>(&mut raw, h + 1, edge, -(h as isize), 0, (h + 1) as isize);
        ters(&mut l, &raw, 2 * h);
        dy <<= 1;
    } else {
        let s = if enable {
            get_filter_strength(w + h, 180 - angle, is_sm)
        } else {
            0
        };
        let mut raw = [0u16; 72];
        if s > 0 {
            kenar_suz(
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
        } else {
            let mut k = 0;
            while k < h {
                store_u16x8(
                    chunk_mut::<u16, 8>(&mut raw, k),
                    kenar8(edge, k as isize - h as isize),
                );
                k += 8;
            }
        }
        ters(&mut l, &raw, h);
    }
    t[TB] = tl;
    l[0] = tl;

    let inc_x = 1 + isize::from(up_a);
    let up_l_kay = u32::from(up_l);
    // Sol tablo yalnız `≤ 32` öğe gerektiriyorsa tek `tbl4` (en büyük indis
    // `q + 1 ≤ (h << up_l) + 1`).
    let tek = (h << up_l_kay) + 2 <= 32;
    let bl8 = |i: usize| vreinterpretq_u8_u16(yukle(&l, i * 8));
    let t0 = uint8x16x4_t(bl8(0), bl8(1), bl8(2), bl8(3));
    let t1 = uint8x16x4_t(bl8(4), bl8(5), bl8(6), bl8(7));
    let t2 = uint8x16x2_t(bl8(8), bl8(9));
    if w == 4 {
        const TBI: isize = TB as isize;
        // Şerit `4r + c`: `c + 1`, `r`, `c`.
        const C1: [i16; 8] = [1, 2, 3, 4, 1, 2, 3, 4];
        const R: [i16; 8] = [0, 0, 0, 0, 1, 1, 1, 1];
        const C: [u16; 8] = [0, 1, 2, 3, 0, 1, 2, 3];
        let t = &t[..];
        let ul = i16::from(up_l);
        let yk = vmulq_n_s16(load_i16x8(&C1), -(dy as i16));
        let q0 = vaddq_s16(
            vaddq_s16(vshrq_n_s16::<6>(yk), vdupq_n_s16(1 + ul)),
            vshlq_s16(load_i16x8(&R), vdupq_n_s16(ul)),
        );
        let fy = vandq_s16(yk, vdupq_n_s16(0x3E));
        let mut bq = vreinterpretq_u16_u8(bayt_idx(q0));
        let q_adim = vdupq_n_u16(514 << (1 + ul));
        let q_bir = vdupq_n_u16(514);
        let c = load_u16x8(&C);
        let dx = dx as isize;
        let mut xpos = (inc_x << 6) - dx;
        let mut off = 0usize;
        let sifir = vdupq_n_u16(0);
        for _ in 0..h / 2 {
            let (xp0, xp1) = (xpos, xpos - dx);
            let (bf0, bf1) = (xp0 >> 6, xp1 >> 6);
            // Satır `y` tamamen solda değilse üst, satır `y + 1` tamamen üstte değilse sol gerekir.
            let ust_var = bf0 + 3 * inc_x >= 0;
            let sol_var = bf1 < 0;
            let u = if ust_var {
                let f = vcombine_s16(
                    vdup_n_s16((xp0 & 0x3E) as i16),
                    vdup_n_s16((xp1 & 0x3E) as i16),
                );
                // `t` 88 öğe: indis `≤ 80` kıstırması sınır denetimini kaldırır.
                let i0 = (TBI + bf0).clamp(0, 80) as usize;
                let i1 = (TBI + bf1).clamp(0, 80) as usize;
                let r0 = yukle(t, i0);
                let r1 = yukle(t, i1);
                if up_a {
                    ara(vuzp1q_u16(r0, r1), vuzp2q_u16(r0, r1), f)
                } else {
                    let iki = |a: uint16x8_t, b: uint16x8_t| {
                        vreinterpretq_u16_u64(vzip1q_u64(
                            vreinterpretq_u64_u16(a),
                            vreinterpretq_u64_u16(b),
                        ))
                    };
                    ara(
                        iki(r0, r1),
                        iki(vextq_u16::<1>(r0, r0), vextq_u16::<1>(r1, r1)),
                        f,
                    )
                }
            } else {
                sifir
            };
            let out = if !sol_var {
                u
            } else {
                let s = ara(
                    topla(t0, t1, t2, tek, vreinterpretq_u8_u16(bq)),
                    topla(t0, t1, t2, tek, vreinterpretq_u8_u16(vaddq_u16(bq, q_bir))),
                    fy,
                );
                if ust_var {
                    let k = |bf: isize| (((-bf).max(0) + inc_x - 1) >> u32::from(up_a)) as u16;
                    let m = vcltq_u16(c, vcombine_u16(vdup_n_u16(k(bf0)), vdup_n_u16(k(bf1))));
                    vbslq_u16(m, s, u)
                } else {
                    s
                }
            };
            store_u8x8(
                chunk_mut::<u8, 8>(dst, off),
                vreinterpret_u8_u16(vget_low_u16(out)),
            );
            store_u8x8(
                chunk_mut::<u8, 8>(dst, off + stride),
                vreinterpret_u8_u16(vget_high_u16(out)),
            );
            bq = vaddq_u16(bq, q_adim);
            xpos -= 2 * dx;
            off += 2 * stride;
        }
        return;
    }
    let serit = load_u16x8(&SERIT);
    let s1 = vaddq_s16(vreinterpretq_s16_u16(serit), vdupq_n_s16(1));
    let n = w.min(8);
    // Bayt indisi `q·514 + 256` satır başına `514 << up_l` artar (`u16` sarması zararsız).
    let q_adim = vdupq_n_u16(514 << up_l_kay);
    let q_bir = vdupq_n_u16(514);

    // Sütun grubu dışta, satır içte: grup başına sol indis / kesir yazmaçta kalır.
    let mut x = 0usize;
    while x < w {
        // `q = 1 + up_l + ((−(x+1)·dy) >> 6)`, kesir `(−(x+1)·dy) & 0x3E`.
        let yk = vmulq_n_s16(vaddq_s16(s1, vdupq_n_s16(x as i16)), -(dy as i16));
        let q0 = vaddq_s16(vshrq_n_s16::<6>(yk), vdupq_n_s16(1 + i16::from(up_l)));
        let fy = vandq_s16(yk, vdupq_n_s16(0x3E));
        let mut bq = vreinterpretq_u16_u8(bayt_idx(q0));
        let xb = x as isize * inc_x;
        let mut xpos = (inc_x << 6) - dx as isize;
        let mut off = 2 * x;
        for _ in 0..h {
            let bf = (xpos >> 6) + xb;
            let ust = |t: &[u16]| -> uint16x8_t {
                let fx = vdupq_n_s16((xpos & 0x3E) as i16);
                let idx = (TB as isize + bf) as usize;
                if inc_x == 1 {
                    ara(yukle(t, idx), yukle(t, idx + 1), fx)
                } else {
                    let r0 = yukle(t, idx);
                    let r1 = yukle(t, idx + 8);
                    ara(vuzp1q_u16(r0, r1), vuzp2q_u16(r0, r1), fx)
                }
            };
            let out = if bf >= 0 {
                ust(&t)
            } else {
                let s = ara(
                    topla(t0, t1, t2, tek, vreinterpretq_u8_u16(bq)),
                    topla(t0, t1, t2, tek, vreinterpretq_u8_u16(vaddq_u16(bq, q_bir))),
                    fy,
                );
                if bf + (n as isize - 1) * inc_x < 0 {
                    s
                } else {
                    let u = ust(&t);
                    let k = ((-bf) + inc_x - 1) >> u32::from(up_a);
                    vbslq_u16(vcltq_u16(serit, vdupq_n_u16(k as u16)), s, u)
                }
            };
            yaz(dst, off, n, out);
            bq = vaddq_u16(bq, q_adim);
            xpos -= dx as isize;
            off += stride;
        }
        x += 8;
    }
}

/// Yazmaçtaki `8` şeritlik kenar çizgisinde süzgeç: şerit `j`, `x[j−2..=j+2]`
/// (uçlarda sıfır; o şeritler kullanılmaz).
#[target_feature(enable = "neon")]
#[inline]
fn suz_yazmac(x: uint16x8_t, strength: usize) -> uint16x8_t {
    let z = vdupq_n_u16(0);
    suz8(
        vextq_u16::<6>(z, x),
        vextq_u16::<7>(z, x),
        x,
        vextq_u16::<1>(x, z),
        vextq_u16::<2>(x, z),
        strength,
    )
}

/// Yazmaçtaki çizgide yukarı örnekleme ara değeri: şerit `j` = `up(x[j−1], x[j], x[j+1], x[j+2])`.
#[target_feature(enable = "neon")]
#[inline]
fn yukari_yazmac<const BPC: u32>(x: uint16x8_t) -> uint16x8_t {
    let z = vdupq_n_u16(0);
    yukari8::<BPC>(
        vextq_u16::<7>(z, x),
        x,
        vextq_u16::<1>(x, z),
        vextq_u16::<2>(x, z),
    )
}

/// Şerit `4r + c` (`r` satır, `c` sütun) için `r + 1` ve `c` (iki yarı: satır 0–1, 2–3).
const R1_4X4: [i16; 16] = [1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4];
const C0_4X4: [i16; 8] = [0, 1, 2, 3, 0, 1, 2, 3];
const C1_4X4: [i16; 8] = [1, 2, 3, 4, 1, 2, 3, 4];
/// Üst çizgi `T[j]` = piksel `clamp(j − 1, 0, 4)` (kenar tablosu `V`, bayt `16 + 2p`).
const IDX_UST: [u8; 16] = [
    16, 17, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 24, 25, 24, 25,
];
/// Sol çizgi `S[j]` = piksel `clamp(j − 6, −4, 0)`.
const IDX_SOL: [u8; 16] = [8, 9, 8, 9, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 16, 17];
/// Süzülmüş sol çizgiden tablo yarısı `e[8..16]` = `[F2 ×5, F3, F4, F5]` (bayt).
const IDX_SOL_TAB: [u8; 16] = [4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 6, 7, 8, 9, 10, 11];

/// `Z2` 4x4, kenar yazmaçta. Tablo `e[0..32]` (`u16`, dört `u16x8`):
/// `e[16 − q]` = sol konum `−q` (`q ≥ 1`), `e[16 + k]` = üst konum `k`
/// (yukarı örneklemede yarım adım). Kenar tamponu `topleft ± 8` pikseli
/// kapsamıyorsa `false` (genel yol).
#[target_feature(enable = "neon")]
fn z2_4x4<const BPC: u32>(
    dst: &mut [u8],
    stride: usize,
    edge: Edge<'_>,
    angle_in: usize,
    max_width: usize,
    max_height: usize,
) -> bool {
    const W: usize = 4;
    const H: usize = 4;
    let tl_i = edge.topleft;
    if tl_i < 16 || edge.bytes.len() < tl_i + 16 {
        return false;
    }
    let angle = angle_in & 511;
    let is_sm = ((angle_in >> 9) & 1) == 1;
    let enable = (angle_in >> 10) != 0;
    let mut dy = i32::from(DR_INTRA_DERIVATIVE[(angle - 90) >> 1]);
    let mut dx = i32::from(DR_INTRA_DERIVATIVE[(180 - angle) >> 1]);
    let up_l = enable && get_upsample(W + H, 180 - angle, is_sm);
    let up_a = enable && get_upsample(W + H, angle - 90, is_sm);

    // `V` = pikseller `−8..8` (bayt `16 + 2p` = piksel `p`).
    let v = uint8x16x2_t(
        vreinterpretq_u8_u16(kenar8(edge, -8)),
        vreinterpretq_u8_u16(kenar8(edge, 0)),
    );
    let ust = vreinterpretq_u16_u8(vqtbl2q_u8(v, load_u8x16(&IDX_UST)));
    let sol = vreinterpretq_u16_u8(vqtbl2q_u8(v, load_u8x16(&IDX_SOL)));
    let serit = load_u16x8(&SERIT);
    let sifir = vdupq_n_u16(0);

    // Üst yarı (`e[16..32]`).
    let (e2, e3) = if up_a {
        dx <<= 1;
        // `e[16 + 2i] = T[i + 1]`, `e[16 + 2i + 1] = U[i + 1]`.
        let u = yukari_yazmac::<BPC>(ust);
        let a = vextq_u16::<1>(ust, ust);
        let b = vextq_u16::<1>(u, u);
        (vzip1q_u16(a, b), vzip2q_u16(a, b))
    } else {
        let s = if enable {
            get_filter_strength(W + H, angle - 90, is_sm)
        } else {
            0
        };
        let f = if s > 0 {
            // Konum `1..=lim` (şerit `2..=1 + lim`) süzülür.
            let lim = W.min(max_width) as u16;
            let m = vcltq_u16(vsubq_u16(serit, vdupq_n_u16(2)), vdupq_n_u16(lim));
            vbslq_u16(m, suz_yazmac(ust, s), ust)
        } else {
            ust
        };
        (vextq_u16::<1>(f, f), sifir)
    };
    // Sol yarı (`e[0..16]`).
    let (e0, e1) = if up_l {
        dy <<= 1;
        // `e[8 + m]` = ham `raw[m]`: `raw[2i] = S[2 + i]`, `raw[2i + 1] = U[2 + i]`.
        let u = yukari_yazmac::<BPC>(sol);
        (
            sifir,
            vzip1q_u16(vextq_u16::<2>(sol, sol), vextq_u16::<2>(u, u)),
        )
    } else {
        let s = if enable {
            get_filter_strength(W + H, 180 - angle, is_sm)
        } else {
            0
        };
        let f = if s > 0 {
            // Ham sol indis `i ∈ [lim_from, H)` (konum `−4 + i`, şerit `2 + i`) süzülür.
            let lim_from = H.saturating_sub(max_height) as u16;
            let m = vcltq_u16(
                vsubq_u16(serit, vdupq_n_u16(2 + lim_from)),
                vdupq_n_u16(H as u16 - lim_from),
            );
            vbslq_u16(m, suz_yazmac(sol, s), sol)
        } else {
            sol
        };
        let fb = uint8x16x2_t(vreinterpretq_u8_u16(f), vreinterpretq_u8_u16(sifir));
        (
            sifir,
            vreinterpretq_u16_u8(vqtbl2q_u8(fb, load_u8x16(&IDX_SOL_TAB))),
        )
    };
    let tab = uint8x16x4_t(
        vreinterpretq_u8_u16(e0),
        vreinterpretq_u8_u16(e1),
        vreinterpretq_u8_u16(e2),
        vreinterpretq_u8_u16(e3),
    );

    let inc_x = 1 + i16::from(up_a);
    let c0 = vshlq_s16(load_i16x8(&C0_4X4), vdupq_n_s16(i16::from(up_a)));
    let yk = vmulq_s16(load_i16x8(&C1_4X4), vdupq_n_s16(-(dy as i16)));
    let qk = vaddq_s16(vshrq_n_s16::<6>(yk), vdupq_n_s16(1 + i16::from(up_l)));
    let fy = vandq_s16(yk, vdupq_n_s16(0x3E));
    let yari = |r1: int16x8_t| -> uint16x8_t {
        let xpos = vmlsq_s16(vdupq_n_s16(inc_x << 6), r1, vdupq_n_s16(dx as i16));
        let bf = vaddq_s16(vshrq_n_s16::<6>(xpos), c0);
        let ust_m = vcgezq_s16(bf);
        // `r << up_l` = `(r + 1 − 1) << up_l`.
        let r = vshlq_s16(vsubq_s16(r1, vdupq_n_s16(1)), vdupq_n_s16(i16::from(up_l)));
        let q = vaddq_s16(qk, r);
        let i0 = vreinterpretq_s16_u16(vbslq_u16(
            ust_m,
            vreinterpretq_u16_s16(vaddq_s16(bf, vdupq_n_s16(16))),
            vreinterpretq_u16_s16(vsubq_s16(vdupq_n_s16(16), q)),
        ));
        let d = vreinterpretq_s16_u16(vbslq_u16(ust_m, vdupq_n_u16(1), vdupq_n_u16(0xFFFF)));
        let f = vreinterpretq_s16_u16(vbslq_u16(
            ust_m,
            vreinterpretq_u16_s16(vandq_s16(xpos, vdupq_n_s16(0x3E))),
            vreinterpretq_u16_s16(fy),
        ));
        let b0 = vreinterpretq_u16_u8(vqtbl4q_u8(tab, bayt_idx(i0)));
        let b1 = vreinterpretq_u16_u8(vqtbl4q_u8(tab, bayt_idx(vaddq_s16(i0, d))));
        ara(b0, b1, f)
    };
    let a = yari(load_i16x8(chunk::<i16, 8>(&R1_4X4, 0)));
    let b = yari(load_i16x8(chunk::<i16, 8>(&R1_4X4, 8)));
    let mut satir = |r: usize, v: uint16x4_t| {
        store_u8x8(chunk_mut::<u8, 8>(dst, r * stride), vreinterpret_u8_u16(v));
    };
    satir(0, vget_low_u16(a));
    satir(1, vget_high_u16(a));
    satir(2, vget_low_u16(b));
    satir(3, vget_high_u16(b));
    true
}
