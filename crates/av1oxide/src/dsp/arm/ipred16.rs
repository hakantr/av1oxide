//! `aarch64` NEON 10 / 12 bpc yönlü intra tahmin (`Z1` / `Z2` / `Z3`) — dav1d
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
    vaddl_u16, vaddq_s16, vaddq_u16, vandq_s16, vbslq_u16, vcgeq_s16, vcgezq_s16, vcgtq_s16,
    vcltq_s16, vcltq_u16, vcombine_s16, vcombine_u16, vdup_n_s16, vdup_n_u16, vdupq_laneq_u16,
    vdupq_n_s16, vdupq_n_u8, vdupq_n_u16, vextq_u16, vget_high_u8, vget_high_u16, vget_low_u8,
    vget_low_u16, vminq_s16, vminq_u16, vmlsq_s16, vmulq_n_s16, vmulq_n_u16, vmulq_n_u32,
    vmulq_s16, vorrq_u16, vqrdmulhq_s16, vqrshrun_high_n_s32, vqrshrun_n_s32, vqtbl2q_u8,
    vqtbl4q_u8, vqtbx2q_u8, vqtbx4q_u8, vreinterpret_u8_u16, vreinterpret_u16_u8,
    vreinterpretq_s16_u16, vreinterpretq_s32_u32, vreinterpretq_u8_u16, vreinterpretq_u8_u32,
    vreinterpretq_u16_s16, vreinterpretq_u16_u8, vreinterpretq_u16_u64, vreinterpretq_u32_u16,
    vreinterpretq_u64_u16, vreinterpretq_u64_u32, vrev64_u16, vrev64q_u16, vrshrq_n_u16,
    vshlq_n_s16, vshlq_n_u16, vshlq_s16, vshrq_n_s16, vsubq_s16, vsubq_s32, vsubq_u8, vsubq_u16,
    vtrn1q_u16, vtrn1q_u32, vtrn1q_u64, vtrn2q_u16, vtrn2q_u32, vtrn2q_u64, vuzp1q_u16, vuzp2q_u16,
    vzip1q_u16, vzip1q_u64, vzip2q_u16,
};

use super::ipred::{get_filter_strength, get_upsample};
use super::mem::{
    chunk, chunk_mut, load_i16x8, load_u8x8, load_u8x16, load_u16x8, store_u8x8, store_u8x16,
    store_u16x4, store_u16x8,
};
use crate::dsp::ipred::Edge;
use crate::dsp::ipred_tables::{DR_INTRA_DERIVATIVE, SM_WEIGHTS};
use core::arch::aarch64::{
    int16x4_t, int32x4_t, uint8x16x3_t, vabdq_u16, vabsq_s16, vadd_u16, vaddlvq_u16, vaddv_u16,
    vandq_u16, vcleq_u16, vcltzq_s16, vdup_lane_u16, vdupq_lane_u16, vdupq_n_s32, vget_high_s16,
    vget_lane_u16, vget_low_s16, vmaxq_s16, vmlal_high_lane_s16, vmlal_high_s16, vmlal_lane_s16,
    vmlal_s16, vmlaq_lane_s16, vmovl_u8, vmull_high_lane_s16, vmull_lane_s16, vmulq_lane_s16,
    vqtbl3q_u8, vreinterpret_s16_u16, vrshrq_n_s16, vshrn_n_s32,
};

/// Şerit indisleri `0..8`.
use core::arch::aarch64::{
    vdup_laneq_s16, vget_lane_s16, vgetq_lane_s16, vreinterpret_u8_s16, vset_lane_s16,
};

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
    ara_k(b0, b1, vshlq_n_s16::<9>(f))
}

/// [`ara`], kesir önceden `<< 9` (`k = f·512 ≤ 31744`).
#[target_feature(enable = "neon")]
#[inline]
fn ara_k(b0: uint16x8_t, b1: uint16x8_t, k: int16x8_t) -> uint16x8_t {
    let d = vsubq_s16(vreinterpretq_s16_u16(b1), vreinterpretq_s16_u16(b0));
    let t = vqrdmulhq_s16(d, k);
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

/// Kenar süzgeci yazmaçta (`sz ≤ 24`): dolgu dizisi `p` (`p[k] = in[clamp(k − 2,
/// from, to − 1)]`) dört vektörde, doğrudan kenardan yüklenir; kıstırılan uçlar
/// şerit seçimiyle (`bsl`). Çıkış `i`, `p[i..=i + 4]`'ten (`vext`). `lim` dışı
/// çıkışlar ham (`p[i + 2]`). Yükleme aralığı tamponda değilse `false`.
#[target_feature(enable = "neon")]
#[inline]
#[allow(clippy::too_many_arguments)]
fn kenar_suz_yazmac(
    out: &mut [u16],
    sz: usize,
    lim_from: isize,
    lim_to: isize,
    edge: Edge<'_>,
    in_base: isize,
    from: isize,
    to: isize,
    strength: usize,
) -> bool {
    const IOTA: [i16; 8] = [0, 1, 2, 3, 4, 5, 6, 7];
    let bas = edge.topleft as isize + 2 * (in_base - 2);
    if bas < 0 || bas as usize + 64 > edge.bytes.len() {
        return false;
    }
    let bas = bas as usize;
    let sol = vdupq_n_u16(kenar1(edge, in_base + from));
    let sag = vdupq_n_u16(kenar1(edge, in_base + to - 1));
    let iota = load_i16x8(&IOTA);
    // `k < from + 2` → sol, `k > to + 1` → sağ (`k` = `p` indisi).
    let alt = vdupq_n_s16((from + 2) as i16);
    let ust = vdupq_n_s16((to + 1) as i16);
    let pv = |j: usize| -> uint16x8_t {
        let v = vreinterpretq_u16_u8(load_u8x16(chunk::<u8, 16>(edge.bytes, bas + 16 * j)));
        let k = vaddq_s16(iota, vdupq_n_s16(8 * j as i16));
        let v = vbslq_u16(vcltq_s16(k, alt), sol, v);
        vbslq_u16(vcgtq_s16(k, ust), sag, v)
    };
    let lim = lim_from > 0 || lim_to < sz as isize;
    let lf = vdupq_n_s16(lim_from.clamp(0, 64) as i16);
    let lt = vdupq_n_s16(lim_to.clamp(0, 64) as i16);
    let mut a = pv(0);
    let mut j = 0usize;
    while 8 * j < sz {
        let b = pv(j + 1);
        let c = vextq_u16::<2>(a, b);
        let mut r = suz8(
            a,
            vextq_u16::<1>(a, b),
            c,
            vextq_u16::<3>(a, b),
            vextq_u16::<4>(a, b),
            strength,
        );
        if lim {
            let i = vaddq_s16(iota, vdupq_n_s16(8 * j as i16));
            let ham = vorrq_u16(vcltq_s16(i, lf), vcgeq_s16(i, lt));
            r = vbslq_u16(ham, c, r);
        }
        store_u16x8(chunk_mut::<u16, 8>(out, 8 * j), r);
        a = b;
        j += 1;
    }
    true
}

/// [`kenar_suz_p`] dolgu boyu seçimi (`P ≥ sz + 12`; küçük bloklarda sıfırlama kısa).
#[target_feature(enable = "neon")]
#[inline]
#[allow(clippy::too_many_arguments)]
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
    if sz <= 24 && kenar_suz_yazmac(out, sz, lim_from, lim_to, edge, in_base, from, to, strength) {
        return;
    }
    kenar_suz_dizi(out, sz, lim_from, lim_to, edge, in_base, from, to, strength);
}

/// Büyük blok (`Z1` / `Z3` `N = 160`, `40 < sz ≤ 128`) süzgeci, güç `3`: çıkış
/// sabit boylu, döngü üst sınırı sabit → tam açılır, sınır denetimi yok. `sz`'den
/// `16`'nın katına kadar fazlası çöp.
#[target_feature(enable = "neon")]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn kenar_suz_160(
    out: &mut [u16; 160],
    sz: usize,
    lim_from: isize,
    lim_to: isize,
    edge: Edge<'_>,
    in_base: isize,
    from: isize,
    to: isize,
) {
    // `N = 160` boyları `w + h ∈ {48, 64, 80, 96, 128}`: `16` adım, ilk üçü koşulsuz.
    assert!(sz > 40 && sz <= 128);
    let mut p = [0u16; 144];
    dolgu(&mut p, sz + 4, 2, edge, in_base, from, to);
    for j in 0..8 {
        let i = 16 * j;
        if i >= sz {
            break;
        }
        for i in [i, i + 8] {
            let r = suz8(
                yukle(&p, i),
                yukle(&p, i + 1),
                yukle(&p, i + 2),
                yukle(&p, i + 3),
                yukle(&p, i + 4),
                3,
            );
            store_u16x8(chunk_mut::<u16, 8>(out, i), r);
        }
    }
    let copy_end = usize::try_from(lim_from).map_or(0, |v| v.min(sz));
    let filter_end = usize::try_from(lim_to).map_or(0, |v| v.min(sz));
    if copy_end > 0 {
        out[..copy_end].copy_from_slice(&p[2..copy_end + 2]);
    }
    let fe = filter_end.max(copy_end);
    if fe < sz {
        out[fe..sz].copy_from_slice(&p[fe + 2..sz + 2]);
    }
}

/// [`kenar_suz`]'un dizi yolu (`P` boyuna göre); `Z1` / `Z3` `N = 160` güç `≠ 3`
/// için doğrudan bunu çağırır (güç `3` → [`kenar_suz_160`]).
#[target_feature(enable = "neon")]
#[inline]
#[allow(clippy::too_many_arguments)]
fn kenar_suz_dizi(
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
    // `S = 3` sabit örnek: `sz > 32`'de dav1d güç seçimi hep `3` (döngü dalsız açılır).
    let (a, b, c) = (lim_from, lim_to, edge);
    match (sz, strength) {
        (..=20, _) => kenar_suz_p::<32, 0>(out, sz, a, b, c, in_base, from, to, strength),
        (..=68, 3) => kenar_suz_p::<80, 3>(out, sz, a, b, c, in_base, from, to, 3),
        (..=68, _) => kenar_suz_p::<80, 0>(out, sz, a, b, c, in_base, from, to, strength),
        (_, 3) => kenar_suz_p::<144, 3>(out, sz, a, b, c, in_base, from, to, 3),
        _ => kenar_suz_p::<144, 0>(out, sz, a, b, c, in_base, from, to, strength),
    }
}

/// 10/12 bpc yönlü kenar süzgeci (dav1d `filter_edge`): `out[i]`, `i` için
/// `[lim_from, lim_to)` dışında kesilmiş ham değer, içinde `5` musluklu süzgeç.
/// `out` en az `sz` yukarı `8`'e yuvarlanmış uzunlukta olmalı (fazlası çöp).
/// `P` dolgu dizisi boyu: `≥ sz + 12`; `S ≠ 0` → güç sabit `S` (`strength` yok sayılır).
#[target_feature(enable = "neon")]
// Ayrı işlev: [`kenar_suz`] içine alınınca büyük boyut döngüsü kötüleşiyor (64x64 +151).
#[inline(never)]
// `as_chunks` biçimi (Z1 satır döngüsüyle birlikte) ölçüldü: Z1 w32 / w64 +109 / +201 instr.
#[allow(clippy::chunks_exact_to_as_chunks)]
fn kenar_suz_p<const P: usize, const S: usize>(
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
    // `n = sz + 4`, sağ dolgu deposu `≤ n + 7`.
    // Tek denetim: döngüde `p` / `out` sınır denetimi kalmaz (çağıran sayısından bağımsız).
    assert!(sz + 12 <= P);
    let strength = if S == 0 { strength } else { S };
    let mut p = [0u16; P];
    dolgu(&mut p, sz + 4, 2, edge, in_base, from, to);
    for (j, o) in out[..sz.next_multiple_of(8)]
        .chunks_exact_mut(8)
        .enumerate()
    {
        let i = 8 * j;
        let r = suz8(
            yukle(&p, i),
            yukle(&p, i + 1),
            yukle(&p, i + 2),
            yukle(&p, i + 3),
            yukle(&p, i + 4),
            strength,
        );
        store_u16x8(chunk_mut::<u16, 8>(o, 0), r);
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
/// `hsz ≤ 17`; `out` en az `2·hsz + 8` öğe olmalı (fazlası çöp).
#[target_feature(enable = "neon")]
pub(super) fn kenar_yukari<const BPC: u32>(
    out: &mut [u16],
    hsz: usize,
    edge: Edge<'_>,
    in_base: isize,
    from: isize,
    to: isize,
) {
    if kenar_yukari_yazmac::<BPC>(out, hsz, edge, in_base, from, to) {
        return;
    }
    let mut p = [0u16; 32];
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

/// [`kenar_yukari`] yazmaçta: `p[k] = in[clamp(k − 1, from, to − 1)]` üç vektörde
/// (`24` öğe ≥ `hsz + 2`), doğrudan kenardan; uçlar şerit seçimiyle. Yükleme
/// aralığı tamponda değilse `false`.
#[target_feature(enable = "neon")]
#[inline]
fn kenar_yukari_yazmac<const BPC: u32>(
    out: &mut [u16],
    hsz: usize,
    edge: Edge<'_>,
    in_base: isize,
    from: isize,
    to: isize,
) -> bool {
    const IOTA: [i16; 8] = [0, 1, 2, 3, 4, 5, 6, 7];
    let bas = edge.topleft as isize + 2 * (in_base - 1);
    if hsz > 17 || bas < 0 || bas as usize + 48 > edge.bytes.len() {
        return false;
    }
    let bas = bas as usize;
    let sol = vdupq_n_u16(kenar1(edge, in_base + from));
    let sag = vdupq_n_u16(kenar1(edge, in_base + to - 1));
    let iota = load_i16x8(&IOTA);
    // `k < from + 1` → sol, `k > to` → sağ.
    let alt = vdupq_n_s16((from + 1) as i16);
    let ust = vdupq_n_s16(to as i16);
    let mut pv = [vdupq_n_u16(0); 3];
    for (j, v) in pv.iter_mut().enumerate() {
        let x = vreinterpretq_u16_u8(load_u8x16(chunk::<u8, 16>(edge.bytes, bas + 16 * j)));
        let k = vaddq_s16(iota, vdupq_n_s16(8 * j as i16));
        let x = vbslq_u16(vcltq_s16(k, alt), sol, x);
        *v = vbslq_u16(vcgtq_s16(k, ust), sag, x);
    }
    let mut j = 0usize;
    while 8 * j + 1 < hsz {
        let (a, b) = (pv[j], pv[j + 1]);
        let x1 = vextq_u16::<1>(a, b);
        let tek = yukari8::<BPC>(a, x1, vextq_u16::<2>(a, b), vextq_u16::<3>(a, b));
        store_u16x8(chunk_mut::<u16, 8>(out, 16 * j), vzip1q_u16(x1, tek));
        store_u16x8(chunk_mut::<u16, 8>(out, 16 * j + 8), vzip2q_u16(x1, tek));
        j += 1;
    }
    out[2 * (hsz - 1)] = kenar1(edge, in_base + (hsz as isize - 1).clamp(from, to - 1));
    true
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
    let kucuk = match (w, h) {
        (4, 8) => z2_kucuk::<BPC, 4, 8>(dst, stride, edge, angle_in, max_width, max_height),
        (8, 4) => z2_kucuk::<BPC, 8, 4>(dst, stride, edge, angle_in, max_width, max_height),
        (8, 8) => z2_kucuk::<BPC, 8, 8>(dst, stride, edge, angle_in, max_width, max_height),
        _ => false,
    };
    if kucuk {
        return;
    }
    if w + h <= 24 {
        z2_n::<BPC, 56, 32, 24>(dst, stride, edge, w, h, angle_in, max_width, max_height);
    } else {
        z2_n::<BPC, 88, 80, 72>(dst, stride, edge, w, h, angle_in, max_width, max_height);
    }
}

/// `Z2` genel gövdesi; dizi boyları blok boyuna göre (`w + h ≤ 24` → üst `56`,
/// sol `32` (tek `tbl4`), ham sol `24`; değilse `88` / `80` / `72`).
#[target_feature(enable = "neon")]
#[inline]
fn z2_n<const BPC: u32, const NT: usize, const NL: usize, const NR: usize>(
    dst: &mut [u8],
    stride: usize,
    edge: Edge<'_>,
    w: usize,
    h: usize,
    angle_in: usize,
    max_width: usize,
    max_height: usize,
) {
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
    let mut t = [0u16; NT];
    let mut l = [0u16; NL];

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
        let mut raw = [0u16; NR];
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
    let tek = NL <= 32 || (h << up_l_kay) + 2 <= 32;
    let bl8 = |i: usize| vreinterpretq_u8_u16(yukle(&l, i * 8));
    let t0 = uint8x16x4_t(bl8(0), bl8(1), bl8(2), bl8(3));
    let (t1, t2) = if NL > 32 {
        (
            uint8x16x4_t(bl8(4), bl8(5), bl8(6), bl8(7)),
            uint8x16x2_t(bl8(8), bl8(9)),
        )
    } else {
        let z = vdupq_n_u8(0);
        (uint8x16x4_t(z, z, z, z), uint8x16x2_t(z, z))
    };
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
                // `t` `NT` öğe: indis `≤ NT − 8` kıstırması sınır denetimini kaldırır.
                let i0 = (TBI + bf0).clamp(0, NT as isize - 8) as usize;
                let i1 = (TBI + bf1).clamp(0, NT as isize - 8) as usize;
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

/// Konum dizisinden `tbl` bayt indisleri (`p` → `2p`, `2p + 1`).
const fn ciz_idx(p: [u8; 8]) -> [u8; 16] {
    let mut o = [0u8; 16];
    let mut i = 0;
    while i < 8 {
        o[2 * i] = 2 * p[i];
        o[2 * i + 1] = 2 * p[i] + 1;
        i += 1;
    }
    o
}
/// Kenar çizgisi şeritleri: `A` = konum `−1..=6`, `B` = `7..=14`, `[0, N]`'ye kıstırılmış.
const CIZ8_A: [u8; 16] = ciz_idx([0, 0, 1, 2, 3, 4, 5, 6]);
const CIZ8_B: [u8; 16] = ciz_idx([7, 8, 8, 8, 8, 8, 8, 8]);
const CIZ4_A: [u8; 16] = ciz_idx([0, 0, 1, 2, 3, 4, 4, 4]);
const CIZ4_B: [u8; 16] = ciz_idx([4, 4, 4, 4, 4, 4, 4, 4]);

/// `Z2` küçük blok kenar çizgisi (üst ya da ters sol; konum `0` = sol-üst): `p` =
/// konum `0..8` | `8..16`. Çıkış tablosu `e[k]` = konum `k` (yukarı örneklemede
/// yarım adım, `0..=2N`), süzgeç `[1, lim]` konumlarına; `[0, N]` dışı kıstırılır
/// (genel yolun `kenar_suz` / `kenar_yukari` + `ters` düzeniyle aynı değerler).
#[target_feature(enable = "neon")]
#[inline]
fn z2_cizgi<const BPC: u32, const N: usize>(
    p0: uint16x8_t,
    p1: uint16x8_t,
    up: bool,
    s: usize,
    lim: usize,
) -> uint8x16x3_t {
    let q = uint8x16x2_t(vreinterpretq_u8_u16(p0), vreinterpretq_u8_u16(p1));
    let (ia, ib) = if N == 8 {
        (&CIZ8_A, &CIZ8_B)
    } else {
        (&CIZ4_A, &CIZ4_B)
    };
    let a = vreinterpretq_u16_u8(vqtbl2q_u8(q, load_u8x16(ia)));
    let b = vreinterpretq_u16_u8(vqtbl2q_u8(q, load_u8x16(ib)));
    let i = vextq_u16::<1>(a, b);
    let ham = vextq_u16::<2>(a, b);
    let u8v = vreinterpretq_u8_u16;
    if up {
        // `e[2i] = konum i`, `e[2i + 1]` = ara değer `(i − 1, i, i + 1, i + 2)`.
        let u = yukari8::<BPC>(a, i, ham, vextq_u16::<3>(a, b));
        uint8x16x3_t(
            u8v(vzip1q_u16(i, u)),
            u8v(vzip2q_u16(i, u)),
            u8v(vextq_u16::<1>(b, b)),
        )
    } else {
        let f = if s > 0 {
            let f = suz8(a, i, ham, vextq_u16::<3>(a, b), vextq_u16::<4>(a, b), s);
            vbslq_u16(
                vcltq_u16(load_u16x8(&SERIT), vdupq_n_u16(lim as u16)),
                f,
                ham,
            )
        } else {
            ham
        };
        let tl = vdupq_laneq_u16::<0>(p0);
        uint8x16x3_t(
            u8v(vextq_u16::<7>(tl, f)),
            u8v(vextq_u16::<7>(f, f)),
            vdupq_n_u8(0),
        )
    }
}

/// `Z2` küçük blok (`W, H ∈ {4, 8}`, 4x4 dışı) yazmaç gövdesi: üst ve ters sol
/// çizgi yazmaçta süzülür / yukarı örneklenir ([`z2_cizgi`]); her vektörde
/// (`W = 8` bir satır, `W = 4` iki satır) üst ve sol ara değer `tbl3` ile
/// alınır, şerit taban konumu `< 0` ise sol seçilir. Kenar tamponu `±16`
/// pikseli kapsamıyorsa `false` (genel yol).
#[target_feature(enable = "neon")]
// Satır dışı: üç örnek `z2` içine alınınca 4x4 yolu +18 komut kötüleşiyor.
#[inline(never)]
fn z2_kucuk<const BPC: u32, const W: usize, const H: usize>(
    dst: &mut [u8],
    stride: usize,
    edge: Edge<'_>,
    angle_in: usize,
    max_width: usize,
    max_height: usize,
) -> bool {
    let tl_i = edge.topleft;
    if tl_i < 30 || edge.bytes.len() < tl_i + 32 {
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
    let ters8 = |v: uint16x8_t| {
        let r = vrev64q_u16(v);
        vextq_u16::<4>(r, r)
    };
    let et = z2_cizgi::<BPC, W>(
        kenar8(edge, 0),
        kenar8(edge, 8),
        up_a,
        s_t,
        W.min(max_width),
    );
    let el = z2_cizgi::<BPC, H>(
        ters8(kenar8(edge, -7)),
        ters8(kenar8(edge, -15)),
        up_l,
        s_l,
        H.min(max_height),
    );
    let ua = i16::from(up_a);
    let ul = i16::from(up_l);
    let dx = dx << ua;
    let dy = dy << ul;
    // Şerit `(r, c)`: `W = 8` → `r = 0`, `c = 0..8`; `W = 4` → `r = 0, 1`, `c = 0..4`.
    const C8: [i16; 8] = [0, 1, 2, 3, 4, 5, 6, 7];
    const C4: [i16; 8] = [0, 1, 2, 3, 0, 1, 2, 3];
    const R4: [i16; 8] = [0, 0, 0, 0, 1, 1, 1, 1];
    let (c, r) = if W == 8 {
        (load_i16x8(&C8), vdupq_n_s16(0))
    } else {
        (load_i16x8(&C4), load_i16x8(&R4))
    };
    let adim = (8 / W) as i16;
    // Sol: `q = 1 + up_l + ((−(c + 1)·dy) >> 6) + (y << up_l)`, kesir `(−(c + 1)·dy) & 0x3E`.
    let yk = vmulq_n_s16(vaddq_s16(c, vdupq_n_s16(1)), -dy);
    let fy = vandq_s16(yk, vdupq_n_s16(0x3E));
    let mut q = vaddq_s16(
        vaddq_s16(vshrq_n_s16::<6>(yk), vdupq_n_s16(1 + ul)),
        vshlq_s16(r, vdupq_n_s16(ul)),
    );
    let q_adim = vdupq_n_s16(adim << ul);
    // Üst: `xpos = ((1 + up_a) << 6) − (y + 1)·dx`, taban `(xpos >> 6) + c·(1 + up_a)`.
    let mut xpos = vmlsq_s16(
        vdupq_n_s16((1 + ua) << 6),
        vaddq_s16(r, vdupq_n_s16(1)),
        vdupq_n_s16(dx),
    );
    let x_adim = vdupq_n_s16(adim * dx);
    let ck = vshlq_s16(c, vdupq_n_s16(ua));
    let bir = vdupq_n_s16(1);
    let mut off = 0usize;
    for _ in 0..H / adim as usize {
        let taban = vaddq_s16(vshrq_n_s16::<6>(xpos), ck);
        let ust = ara(
            vreinterpretq_u16_u8(vqtbl3q_u8(et, bayt_idx(taban))),
            vreinterpretq_u16_u8(vqtbl3q_u8(et, bayt_idx(vaddq_s16(taban, bir)))),
            vandq_s16(xpos, vdupq_n_s16(0x3E)),
        );
        let sol = ara(
            vreinterpretq_u16_u8(vqtbl3q_u8(el, bayt_idx(q))),
            vreinterpretq_u16_u8(vqtbl3q_u8(el, bayt_idx(vaddq_s16(q, bir)))),
            fy,
        );
        let out = vbslq_u16(vcltzq_s16(taban), sol, ust);
        if W == 8 {
            yaz(dst, off, 8, out);
            off += stride;
        } else {
            yaz(dst, off, 4, out);
            yaz(dst, off + stride, 4, vextq_u16::<4>(out, out));
            off += 2 * stride;
        }
        xpos = vsubq_s16(xpos, x_adim);
        q = vaddq_s16(q, q_adim);
    }
    true
}

/// `t[0..n]` = kenar pikselleri `bas + i` (`n` `4`'ün katı; `8`'li + `4`'lü yükleme).
#[target_feature(enable = "neon")]
#[inline]
fn kenar_kopya(t: &mut [u16], edge: Edge<'_>, bas: isize, n: usize) {
    let mut k = 0usize;
    while k + 8 <= n {
        store_u16x8(chunk_mut::<u16, 8>(t, k), kenar8(edge, bas + k as isize));
        k += 8;
    }
    if k < n {
        store_u16x4(chunk_mut::<u16, 4>(t, k), kenar4(edge, bas + k as isize));
    }
}

/// `l[0..n]` = kenar pikselleri `−1 − i` (ters; `n` `4`'ün katı).
#[target_feature(enable = "neon")]
#[inline]
fn kenar_ters_kopya(l: &mut [u16], edge: Edge<'_>, n: usize) {
    let mut k = 0usize;
    while k + 8 <= n {
        let v = vrev64q_u16(kenar8(edge, -(k as isize) - 8));
        store_u16x8(chunk_mut::<u16, 8>(l, k), vextq_u16::<4>(v, v));
        k += 8;
    }
    if k < n {
        store_u16x4(
            chunk_mut::<u16, 4>(l, k),
            vrev64_u16(kenar4(edge, -(k as isize) - 4)),
        );
    }
}

/// Kenar tamponundan `4` piksel.
#[target_feature(enable = "neon")]
#[inline]
fn kenar4(edge: Edge<'_>, rel: isize) -> uint16x4_t {
    let o = (edge.topleft as isize + 2 * rel) as usize;
    vreinterpret_u16_u8(load_u8x8(chunk::<u8, 8>(edge.bytes, o)))
}

/// `t[from..from + 24]` = `v` (dolgu; okuma `≤ from + 16`).
#[target_feature(enable = "neon")]
#[inline]
fn dolgu_sag(t: &mut [u16], from: usize, v: u16) {
    let sv = vdupq_n_u16(v);
    store_u16x8(chunk_mut::<u16, 8>(t, from), sv);
    store_u16x8(chunk_mut::<u16, 8>(t, from + 8), sv);
    store_u16x8(chunk_mut::<u16, 8>(t, from + 16), sv);
}

/// `w` piksellik `h − y0` satırı `v` ile doldurur.
#[target_feature(enable = "neon")]
#[inline]
fn satir_doldur(dst: &mut [u8], stride: usize, w: usize, y0: usize, h: usize, v: u16) {
    let sv = vdupq_n_u16(v);
    let n = w.min(8);
    for y in y0..h {
        let mut x = 0usize;
        while x < w {
            yaz(dst, y * stride + 2 * x, n, sv);
            x += 8;
        }
    }
}

/// `Z1` (`0 < açı < 90`), 10 / 12 bpc.
#[target_feature(enable = "neon")]
pub(super) fn z1<const BPC: u32>(
    dst: &mut [u8],
    stride: usize,
    edge: Edge<'_>,
    w: usize,
    h: usize,
    angle_in: usize,
) {
    if w == 4 && h == 4 {
        z13_4x4::<BPC>(dst, stride, edge, angle_in, 90 - (angle_in & 511), false);
    } else if w + h <= 40 {
        z1_n::<BPC, 64>(dst, stride, edge, w, h, angle_in);
    } else {
        z1_n::<BPC, 160>(dst, stride, edge, w, h, angle_in);
    }
}

/// `Z1` gövdesi; `N` kenar dizisi boyu (`≥ max_x + 25`, `≥ 2·(w + h) + 8`):
/// `w + h ≤ 40` → `64`, değilse `160` (sıfırlama küçük bloklarda kısa).
#[target_feature(enable = "neon")]
#[inline]
// `as_chunks` biçimi ölçüldü: satır döngüsü kötüleşiyor (Z1 w64 +201 instr).
#[allow(clippy::chunks_exact_to_as_chunks)]
fn z1_n<const BPC: u32, const N: usize>(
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
    // `t[i]` = üst konum `i + 1` (süzülmüş / yukarı örneklenmiş); `max_x` ötesi dolgu.
    let mut t = [0u16; N];
    let upsample = enable && get_upsample(w + h, 90 - angle, is_sm);
    let (up, max_x) = if upsample {
        kenar_yukari::<BPC>(&mut t, w + h, edge, 1, -1, (w + w.min(h)) as isize);
        dx <<= 1;
        (true, 2 * (w + h) - 2)
    } else {
        let s = if enable {
            get_filter_strength(w + h, 90 - angle, is_sm)
        } else {
            0
        };
        if s > 0 {
            if N > 64 {
                match t.first_chunk_mut::<160>() {
                    Some(o) if s == 3 => {
                        kenar_suz_160(
                            o,
                            w + h,
                            0,
                            (w + h) as isize,
                            edge,
                            1,
                            -1,
                            (w + w.min(h)) as isize,
                        );
                    }
                    _ => {
                        kenar_suz_dizi(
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
                    }
                }
            } else {
                kenar_suz(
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
            }
            (false, w + h - 1)
        } else {
            let len = w + w.min(h);
            kenar_kopya(&mut t, edge, 1, len);
            (false, len - 1)
        }
    };
    let fill = t[max_x];
    dolgu_sag(&mut t, max_x + 1, fill);
    let t = &t[..];
    let sinir = max_x + 1;
    let dx = dx as isize;
    let mut xpos = dx;
    if w == 4 {
        // İki satır tek vektörde (şerit `0..4` satır `y`, `4..8` satır `y + 1`).
        let mut y = 0usize;
        while y < h {
            let (xp0, xp1) = (xpos, xpos + dx);
            let b0 = (xp0 >> 6) as usize;
            if b0 >= max_x {
                satir_doldur(dst, stride, w, y, h, fill);
                return;
            }
            let b1 = ((xp1 >> 6) as usize).min(sinir);
            let f = vcombine_s16(
                vdup_n_s16((xp0 & 0x3E) as i16),
                vdup_n_s16((xp1 & 0x3E) as i16),
            );
            let r0 = yukle(t, b0.min(sinir));
            let r1 = yukle(t, b1);
            let out = if up {
                ara(vuzp1q_u16(r0, r1), vuzp2q_u16(r0, r1), f)
            } else {
                ara(
                    iki_yari(r0, r1),
                    iki_yari(vextq_u16::<1>(r0, r0), vextq_u16::<1>(r1, r1)),
                    f,
                )
            };
            let off = y * stride;
            store_u8x8(
                chunk_mut::<u8, 8>(dst, off),
                vreinterpret_u8_u16(vget_low_u16(out)),
            );
            store_u8x8(
                chunk_mut::<u8, 8>(dst, off + stride),
                vreinterpret_u8_u16(vget_high_u16(out)),
            );
            xpos += 2 * dx;
            y += 2;
        }
        return;
    }
    // `w ≥ 8`: satırda `base + x < max_x` olan `n` parça hesaplanır (tek yükleme
    // / 8 piksel, `vext`; okuma `≤ max_x + 15`, `24`'lük dolgu içinde), kalan
    // parçalar dolgu (`w ≤ 16` açık: okuma `≤ max_x + 22`). Yukarı örnekleme
    // yalnız `w + h ≤ 16` (`w = 8`).
    let fv = vreinterpretq_u8_u16(vdupq_n_u16(fill));
    // Satır döngüsü `w` dalı dışarıda; satırlar `chunks_mut(stride)` (çarpmasız
    // sınır denetimi); kesir skalerde `<< 9` (`ara_k`). `base ≥ max_x` → dolgu.
    macro_rules! satirlar {
        (|$satir:ident, $base:ident, $f:ident| $govde:block) => {
            let mut xpos = dx;
            for $satir in dst.chunks_mut(stride).take(h) {
                let $base = (xpos >> 6) as usize;
                let $satir = &mut $satir[..2 * w];
                if $base >= max_x {
                    for d in $satir.chunks_exact_mut(16) {
                        store_u8x16(chunk_mut::<u8, 16>(d, 0), fv);
                    }
                } else {
                    let $f = vdupq_n_s16(((xpos & 0x3E) << 9) as i16);
                    $govde
                }
                xpos += dx;
            }
        };
    }
    if up {
        satirlar!(|satir, base, f| {
            let r0 = yukle(t, base);
            let r1 = yukle(t, base + 8);
            let out = ara_k(vuzp1q_u16(r0, r1), vuzp2q_u16(r0, r1), f);
            store_u8x16(chunk_mut::<u8, 16>(satir, 0), vreinterpretq_u8_u16(out));
        });
    } else if w == 8 {
        satirlar!(|satir, base, f| {
            let n0 = yukle(t, base);
            let out = ara_k(n0, vextq_u16::<1>(n0, yukle(t, base + 8)), f);
            store_u8x16(chunk_mut::<u8, 16>(satir, 0), vreinterpretq_u8_u16(out));
        });
    } else if w == 16 {
        // Okuma `≤ base + 23 ≤ max_x + 22`: dolgu içinde.
        satirlar!(|satir, base, f| {
            let n0 = yukle(t, base);
            let n1 = yukle(t, base + 8);
            let n2 = yukle(t, base + 16);
            let o0 = ara_k(n0, vextq_u16::<1>(n0, n1), f);
            let o1 = ara_k(n1, vextq_u16::<1>(n1, n2), f);
            store_u8x16(chunk_mut::<u8, 16>(satir, 0), vreinterpretq_u8_u16(o0));
            store_u8x16(chunk_mut::<u8, 16>(satir, 16), vreinterpretq_u8_u16(o1));
        });
    } else {
        satirlar!(|satir, base, f| {
            let n = (max_x - base).div_ceil(8).min(w / 8);
            let rad = &t[base..base + 8 * n + 8];
            let (sol, sag) = satir.split_at_mut(16 * n);
            let mut n0 = yukle(rad, 0);
            for (s1, d) in rad[8..].chunks_exact(8).zip(sol.chunks_exact_mut(16)) {
                let n1 = load_u16x8(chunk::<u16, 8>(s1, 0));
                let out = ara_k(n0, vextq_u16::<1>(n0, n1), f);
                store_u8x16(chunk_mut::<u8, 16>(d, 0), vreinterpretq_u8_u16(out));
                n0 = n1;
            }
            for d in sag.chunks_exact_mut(16) {
                store_u8x16(chunk_mut::<u8, 16>(d, 0), fv);
            }
        });
    }
}

/// `[a.lo, b.lo]` (iki `u16x4` yarısı tek vektörde).
#[target_feature(enable = "neon")]
#[inline]
fn iki_yari(a: uint16x8_t, b: uint16x8_t) -> uint16x8_t {
    vreinterpretq_u16_u64(vzip1q_u64(
        vreinterpretq_u64_u16(a),
        vreinterpretq_u64_u16(b),
    ))
}

/// `8x8` `u16` devrik: `c[k]` sütunları (şerit = satır) → satırlar.
#[target_feature(enable = "neon")]
#[inline]
fn devrik8(c: [uint16x8_t; 8]) -> [uint16x8_t; 8] {
    let t0 = vtrn1q_u16(c[0], c[1]);
    let t1 = vtrn2q_u16(c[0], c[1]);
    let t2 = vtrn1q_u16(c[2], c[3]);
    let t3 = vtrn2q_u16(c[2], c[3]);
    let t4 = vtrn1q_u16(c[4], c[5]);
    let t5 = vtrn2q_u16(c[4], c[5]);
    let t6 = vtrn1q_u16(c[6], c[7]);
    let t7 = vtrn2q_u16(c[6], c[7]);
    let w = vreinterpretq_u32_u16;
    let u0 = vtrn1q_u32(w(t0), w(t2));
    let u2 = vtrn2q_u32(w(t0), w(t2));
    let u1 = vtrn1q_u32(w(t1), w(t3));
    let u3 = vtrn2q_u32(w(t1), w(t3));
    let u4 = vtrn1q_u32(w(t4), w(t6));
    let u6 = vtrn2q_u32(w(t4), w(t6));
    let u5 = vtrn1q_u32(w(t5), w(t7));
    let u7 = vtrn2q_u32(w(t5), w(t7));
    let d = vreinterpretq_u64_u32;
    let g = |x| vreinterpretq_u16_u64(x);
    [
        g(vtrn1q_u64(d(u0), d(u4))),
        g(vtrn1q_u64(d(u1), d(u5))),
        g(vtrn1q_u64(d(u2), d(u6))),
        g(vtrn1q_u64(d(u3), d(u7))),
        g(vtrn2q_u64(d(u0), d(u4))),
        g(vtrn2q_u64(d(u1), d(u5))),
        g(vtrn2q_u64(d(u2), d(u6))),
        g(vtrn2q_u64(d(u3), d(u7))),
    ]
}

/// `Z3` (`180 < açı < 270`), 10 / 12 bpc.
#[target_feature(enable = "neon")]
pub(super) fn z3<const BPC: u32>(
    dst: &mut [u8],
    stride: usize,
    edge: Edge<'_>,
    w: usize,
    h: usize,
    angle_in: usize,
) {
    if w == 4 && h == 4 {
        z13_4x4::<BPC>(dst, stride, edge, angle_in, (angle_in & 511) - 180, true);
    } else if w + h <= 40 {
        z3_n::<BPC, 64>(dst, stride, edge, w, h, angle_in);
    } else {
        z3_n::<BPC, 160>(dst, stride, edge, w, h, angle_in);
    }
}

/// `Z3` gövdesi; `N` sol kenar dizisi boyu (`≥ m + 25`): `w + h ≤ 40` → `64`,
/// değilse `160`.
#[target_feature(enable = "neon")]
#[inline]
// Devrik satırları indisle yazılır: yineleyici biçimi diziyi belleğe taşırıyor
// (Z3 w64 +78 instr; `enumerate` + `chunks_mut` denemesi +4170).
#[allow(clippy::needless_range_loop)]
fn z3_n<const BPC: u32, const N: usize>(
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
    // `l[i]` = sol piksel `i` (`edge[−1 − i]`), süzülmüş / yukarı örneklenmiş.
    let mut l = [0u16; N];
    let (up, m) = if upsample {
        let mut raw = [0u16; 40];
        kenar_yukari::<BPC>(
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
        (true, m)
    } else {
        let s = if enable {
            get_filter_strength(w + h, angle - 180, is_sm)
        } else {
            0
        };
        if s > 0 {
            let mut raw = [0u16; N];
            if N > 64 {
                match raw.first_chunk_mut::<160>() {
                    Some(o) if s == 3 => {
                        kenar_suz_160(
                            o,
                            w + h,
                            0,
                            (w + h) as isize,
                            edge,
                            -((w + h) as isize),
                            w.saturating_sub(h) as isize,
                            (w + h + 1) as isize,
                        );
                    }
                    _ => {
                        kenar_suz_dizi(
                            &mut raw,
                            w + h,
                            0,
                            (w + h) as isize,
                            edge,
                            -((w + h) as isize),
                            w.saturating_sub(h) as isize,
                            (w + h + 1) as isize,
                            s,
                        );
                    }
                }
            } else {
                kenar_suz(
                    &mut raw,
                    w + h,
                    0,
                    (w + h) as isize,
                    edge,
                    -((w + h) as isize),
                    w.saturating_sub(h) as isize,
                    (w + h + 1) as isize,
                    s,
                );
            }
            let m = w + h - 1;
            ters(&mut l, &raw, m);
            (false, m)
        } else {
            let n = h + w.min(h);
            kenar_ters_kopya(&mut l, edge, n);
            (false, n - 1)
        }
    };
    let fill = l[m];
    dolgu_sag(&mut l, m + 1, fill);
    let l = &l[..];
    let fv = vdupq_n_u16(fill);
    let inc = 1 + usize::from(up);
    // Sütun `k`, satır `y..y + 8` (`base ≥ m` → dolgu). Makro: kapanış biçimi
    // satır içine alınmıyordu (w = 4'te 4 gerçek çağrı).
    macro_rules! kolon {
        ($k:expr, $y:expr) => {{
            let ypos = (($k + 1) as i32) * dy;
            let base = (ypos >> 6) as usize;
            if base < m {
                let f = vdupq_n_s16((ypos & 0x3E) as i16);
                let idx = (base + $y * inc).min(m + 1);
                if up {
                    let r0 = yukle(l, idx);
                    let r1 = yukle(l, idx + 8);
                    ara(vuzp1q_u16(r0, r1), vuzp2q_u16(r0, r1), f)
                } else {
                    ara(yukle(l, idx), yukle(l, idx + 1), f)
                }
            } else {
                fv
            }
        }};
    }
    if w == 4 {
        // `4` sütun × `8` satır → `4x8` devrik: `u[r]` = satır `r` (alt) / `r + 4` (üst).
        let mut y = 0usize;
        while y < h {
            let (c0, c1, c2, c3) = (
                kolon!(0usize, y),
                kolon!(1usize, y),
                kolon!(2usize, y),
                kolon!(3usize, y),
            );
            let t0 = vtrn1q_u16(c0, c1);
            let t1 = vtrn2q_u16(c0, c1);
            let t2 = vtrn1q_u16(c2, c3);
            let t3 = vtrn2q_u16(c2, c3);
            let g = vreinterpretq_u32_u16;
            let u = [
                vtrn1q_u32(g(t0), g(t2)),
                vtrn1q_u32(g(t1), g(t3)),
                vtrn2q_u32(g(t0), g(t2)),
                vtrn2q_u32(g(t1), g(t3)),
            ];
            for (r, v) in u.into_iter().enumerate() {
                let v = vreinterpretq_u8_u32(v);
                store_u8x8(chunk_mut::<u8, 8>(dst, (y + r) * stride), vget_low_u8(v));
                store_u8x8(
                    chunk_mut::<u8, 8>(dst, (y + r + 4) * stride),
                    vget_high_u8(v),
                );
            }
            y += 8;
        }
        return;
    }
    let xg = 8;
    let mut x = 0usize;
    while x < w {
        let mut y = 0usize;
        while y < h {
            let mut c = [fv; 8];
            for (k, ck) in c.iter_mut().enumerate() {
                *ck = kolon!(x + k, y);
            }
            let satir = devrik8(c);
            for r in 0..(h - y).min(8) {
                yaz(dst, (y + r) * stride + 2 * x, xg, satir[r]);
            }
            y += 8;
        }
        x += xg;
    }
}

/// `Z1` / `Z3` 4x4, kenar yazmaçta. "Alan" konumu `i` (`−1..=7`): `Z1`'de üst
/// piksel `i + 1`, `Z3`'te sol piksel `−1 − i` (ters); okuma `[−1, 7]`'ye
/// kıstırılır. `v0` = konum `−1..=6`, `v1` = `0..=7`. Süzgeç / yukarı örnekleme
/// yazmaçta; `16` piksel (`şerit 4r + c`) tek `tbl2` tablosundan.
/// `Z1`: adım çarpanı `r + 1`, adım içi kayma `c`; `Z3`: `c + 1` ve `r`.
#[target_feature(enable = "neon")]
fn z13_4x4<const BPC: u32>(
    dst: &mut [u8],
    stride: usize,
    edge: Edge<'_>,
    angle_in: usize,
    a: usize,
    z3: bool,
) {
    const R1: [i16; 16] = [1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4];
    const R0: [i16; 16] = [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3];
    const C0: [i16; 8] = [0, 1, 2, 3, 0, 1, 2, 3];
    const C1: [i16; 8] = [1, 2, 3, 4, 1, 2, 3, 4];
    let angle = angle_in & 511;
    let is_sm = ((angle_in >> 9) & 1) == 1;
    let enable = (angle_in >> 10) != 0;
    let mut d = i32::from(DR_INTRA_DERIVATIVE[if z3 { 270 - angle } else { angle } >> 1]);
    let (v0, v1) = if z3 {
        let ters8 = |v: uint16x8_t| {
            let r = vrev64q_u16(v);
            vextq_u16::<4>(r, r)
        };
        (ters8(kenar8(edge, -7)), ters8(kenar8(edge, -8)))
    } else {
        (kenar8(edge, 0), kenar8(edge, 1))
    };
    let son = vdupq_laneq_u16::<7>(v1);
    let dd = vextq_u16::<1>(v1, son);
    let ee = vextq_u16::<2>(v1, son);
    let up = enable && get_upsample(8, a, is_sm);
    let (tab, mx) = if up {
        d <<= 1;
        let u = yukari8::<BPC>(v0, v1, dd, ee);
        (
            uint8x16x2_t(
                vreinterpretq_u8_u16(vzip1q_u16(v1, u)),
                vreinterpretq_u8_u16(vzip2q_u16(v1, u)),
            ),
            14i16,
        )
    } else {
        let s = if enable {
            get_filter_strength(8, a, is_sm)
        } else {
            0
        };
        let e = if s > 0 {
            let aa = vextq_u16::<7>(vdupq_laneq_u16::<0>(v0), v0);
            suz8(aa, v0, v1, dd, ee, s)
        } else {
            v1
        };
        let eb = vreinterpretq_u8_u16(e);
        (uint8x16x2_t(eb, eb), 7i16)
    };
    let inc_kay = i16::from(up);
    let mxv = vdupq_n_s16(mx);
    let dv = vdupq_n_s16(d as i16);
    let yari = |carpan: int16x8_t, kay: int16x8_t| -> uint16x8_t {
        let pos = vmulq_s16(carpan, dv);
        let i = vaddq_s16(vshrq_n_s16::<6>(pos), vshlq_s16(kay, vdupq_n_s16(inc_kay)));
        let i0 = vminq_s16(i, mxv);
        let i1 = vminq_s16(vaddq_s16(i, vdupq_n_s16(1)), mxv);
        let b0 = vreinterpretq_u16_u8(vqtbl2q_u8(tab, bayt_idx(i0)));
        let b1 = vreinterpretq_u16_u8(vqtbl2q_u8(tab, bayt_idx(i1)));
        ara(b0, b1, vandq_s16(pos, vdupq_n_s16(0x3E)))
    };
    let (ca, ka, cb, kb) = if z3 {
        let c1 = load_i16x8(&C1);
        (
            c1,
            load_i16x8(chunk::<i16, 8>(&R0, 0)),
            c1,
            load_i16x8(chunk::<i16, 8>(&R0, 8)),
        )
    } else {
        let c0 = load_i16x8(&C0);
        (
            load_i16x8(chunk::<i16, 8>(&R1, 0)),
            c0,
            load_i16x8(chunk::<i16, 8>(&R1, 8)),
            c0,
        )
    };
    let lo = yari(ca, ka);
    let hi = yari(cb, kb);
    let mut satir = |r: usize, v: uint16x4_t| {
        store_u8x8(chunk_mut::<u8, 8>(dst, r * stride), vreinterpret_u8_u16(v));
    };
    satir(0, vget_low_u16(lo));
    satir(1, vget_high_u16(lo));
    satir(2, vget_low_u16(hi));
    satir(3, vget_high_u16(hi));
}

// ============================================================================
// Yönsüz 4x4 (DC / V / H / LEFT / TOP / 128 / SMOOTH* / PAETH): iki `u16x8`
// (satır 0 | 1, satır 2 | 3), kenar iki `u16x4` yüklemesiyle (dav1d w4 gövdeleri).
// ============================================================================

/// `SM_WEIGHTS` 4'lük ağırlıklar.
const SM4: [i16; 4] = [
    SM_WEIGHTS[4] as i16,
    SM_WEIGHTS[5] as i16,
    SM_WEIGHTS[6] as i16,
    SM_WEIGHTS[7] as i16,
];
/// Satır ağırlıkları (satır çifti `0 | 1`, `2 | 3`) ve sütun ağırlıkları.
const SMV01: [i16; 8] = [
    SM4[0], SM4[0], SM4[0], SM4[0], SM4[1], SM4[1], SM4[1], SM4[1],
];
const SMV23: [i16; 8] = [
    SM4[2], SM4[2], SM4[2], SM4[2], SM4[3], SM4[3], SM4[3], SM4[3],
];
const SMH: [i16; 8] = [
    SM4[0], SM4[1], SM4[2], SM4[3], SM4[0], SM4[1], SM4[2], SM4[3],
];

/// 4x4 yazımı: `a` = satır 0 | 1, `b` = satır 2 | 3. Satırlar `split_at_mut`
/// zinciriyle ayrılır (satır başı tek uzunluk denetimi). Makro: köprüde satır içi
/// kalsın (`#[inline(always)]` + `target_feature` birlikte olmuyor).
macro_rules! yaz_4x4 {
    ($dst:expr, $stride:expr, $a:expr, $b:expr) => {{
        let (r0, k) = $dst.split_at_mut($stride);
        let (r1, k) = k.split_at_mut($stride);
        let (r2, r3) = k.split_at_mut($stride);
        store_u8x8(
            chunk_mut::<u8, 8>(r0, 0),
            vreinterpret_u8_u16(vget_low_u16($a)),
        );
        store_u8x8(
            chunk_mut::<u8, 8>(r1, 0),
            vreinterpret_u8_u16(vget_high_u16($a)),
        );
        store_u8x8(
            chunk_mut::<u8, 8>(r2, 0),
            vreinterpret_u8_u16(vget_low_u16($b)),
        );
        store_u8x8(
            chunk_mut::<u8, 8>(r3, 0),
            vreinterpret_u8_u16(vget_high_u16($b)),
        );
    }};
}

/// Sol kenar `[l3, l2, l1, l0]` → satır vektörleri (`l0 ×4 | l1 ×4`, `l2 ×4 | l3 ×4`).
#[target_feature(enable = "neon")]
#[inline]
fn sol_satirlar(l: uint16x4_t) -> (uint16x8_t, uint16x8_t) {
    (
        vcombine_u16(vdup_lane_u16::<3>(l), vdup_lane_u16::<2>(l)),
        vcombine_u16(vdup_lane_u16::<1>(l), vdup_lane_u16::<0>(l)),
    )
}

/// `b + ((v − b)·w + 128) >> 8` (`sqrdmulh`, `w << 7`; `|v − b| ≤ 4095`, doyma yok).
#[target_feature(enable = "neon")]
#[inline]
fn smooth_tek(v: uint16x8_t, b: uint16x8_t, w: &[i16; 8]) -> uint16x8_t {
    let d = vsubq_s16(vreinterpretq_s16_u16(v), vreinterpretq_s16_u16(b));
    let t = vqrdmulhq_s16(d, vshlq_n_s16::<7>(load_i16x8(w)));
    vreinterpretq_u16_s16(vaddq_s16(vreinterpretq_s16_u16(b), t))
}

/// SMOOTH: `(256·(alt + sağ) + 256 + wv·(üst − alt) + wh·(sol − sağ)) >> 9` (`.4s`).
#[target_feature(enable = "neon")]
#[inline]
fn smooth_cift(
    ust: uint16x8_t,
    sol: uint16x8_t,
    alt: uint16x8_t,
    sag: uint16x8_t,
    taban: int32x4_t,
    wv: &[i16; 8],
) -> uint16x8_t {
    let dt = vsubq_s16(vreinterpretq_s16_u16(ust), vreinterpretq_s16_u16(alt));
    let dl = vsubq_s16(vreinterpretq_s16_u16(sol), vreinterpretq_s16_u16(sag));
    let wv = load_i16x8(wv);
    let wh = load_i16x8(&SMH);
    let lo = vmlal_s16(
        vmlal_s16(taban, vget_low_s16(dt), vget_low_s16(wv)),
        vget_low_s16(dl),
        vget_low_s16(wh),
    );
    let hi = vmlal_high_s16(vmlal_high_s16(taban, dt, wv), dl, wh);
    vreinterpretq_u16_s16(vcombine_s16(vshrn_n_s32::<9>(lo), vshrn_n_s32::<9>(hi)))
}

/// PAETH: `|üst − sk| ≤ |sol − sk|, |üst + sol − 2sk|` → sol; `|sol − sk| ≤ …` → üst; değilse sk.
#[target_feature(enable = "neon")]
#[inline]
fn paeth8(ust: uint16x8_t, sol: uint16x8_t, sk: uint16x8_t) -> uint16x8_t {
    let pl = vabdq_u16(ust, sk);
    let pt = vabdq_u16(sol, sk);
    let ptl = vreinterpretq_u16_s16(vabsq_s16(vsubq_s16(
        vreinterpretq_s16_u16(vaddq_u16(ust, sol)),
        vreinterpretq_s16_u16(vaddq_u16(sk, sk)),
    )));
    let m1 = vandq_u16(vcleq_u16(pl, pt), vcleq_u16(pl, ptl));
    let m2 = vcleq_u16(pt, ptl);
    vbslq_u16(m1, sol, vbslq_u16(m2, ust, sk))
}

/// Yönsüz 4x4 gövdeleri (`MODE`: 0 DC, 1 V, 2 H, 3 LEFT, 4 TOP, 5 DC_128, 9 SMOOTH,
/// 10 SMOOTH_V, 11 SMOOTH_H, 12 PAETH). Kenar `[−4, 4]` piksel; hedef `3·stride + 8` bayt.
#[target_feature(enable = "neon")]
pub(super) fn yonsuz_4x4<const BPC: u32, const MODE: usize>(
    dst: &mut [u8],
    stride: usize,
    edge: Edge<'_>,
) {
    let (a, b) = match MODE {
        0 => {
            let s = vaddv_u16(vadd_u16(kenar4(edge, -4), kenar4(edge, 1)));
            let v = vdupq_n_u16((s + 4) >> 3);
            (v, v)
        }
        1 => {
            let t = kenar4(edge, 1);
            let v = vcombine_u16(t, t);
            (v, v)
        }
        2 => sol_satirlar(kenar4(edge, -4)),
        3 => {
            let v = vdupq_n_u16((vaddv_u16(kenar4(edge, -4)) + 2) >> 2);
            (v, v)
        }
        4 => {
            let v = vdupq_n_u16((vaddv_u16(kenar4(edge, 1)) + 2) >> 2);
            (v, v)
        }
        5 => {
            let v = vdupq_n_u16(1 << (BPC - 1));
            (v, v)
        }
        9 => {
            let t = kenar4(edge, 1);
            let l = kenar4(edge, -4);
            let ust = vcombine_u16(t, t);
            let (l01, l23) = sol_satirlar(l);
            let alt = vdupq_lane_u16::<0>(l);
            let sag = vdupq_lane_u16::<3>(t);
            let taban = vdupq_n_s32(
                256 * (i32::from(vget_lane_u16::<0>(l)) + i32::from(vget_lane_u16::<3>(t))) + 256,
            );
            (
                smooth_cift(ust, l01, alt, sag, taban, &SMV01),
                smooth_cift(ust, l23, alt, sag, taban, &SMV23),
            )
        }
        10 => {
            let t = kenar4(edge, 1);
            let ust = vcombine_u16(t, t);
            let alt = vdupq_n_u16(kenar1(edge, -4));
            (smooth_tek(ust, alt, &SMV01), smooth_tek(ust, alt, &SMV23))
        }
        11 => {
            let (l01, l23) = sol_satirlar(kenar4(edge, -4));
            let sag = vdupq_n_u16(kenar1(edge, 4));
            (smooth_tek(l01, sag, &SMH), smooth_tek(l23, sag, &SMH))
        }
        _ => {
            let t = kenar4(edge, 1);
            let ust = vcombine_u16(t, t);
            let (l01, l23) = sol_satirlar(kenar4(edge, -4));
            let sk = vdupq_n_u16(kenar1(edge, 0));
            (paeth8(ust, l01, sk), paeth8(ust, l23, sk))
        }
    };
    yaz_4x4!(dst, stride, a, b);
}

/// FILTER 4x4 (dav1d `ipred_filter_16bpc` w4): iki `4x2` adım, `8` çıktı tek
/// vektörde; `p0..p6` şerit seçimiyle (`p0` sol-üst, `p1..p4` üst, `p5` / `p6` sol).
/// 10 bpc `.8h` (`mul` / `mla`, dav1d ile aynı), 12 bpc `.4s`.
#[target_feature(enable = "neon")]
#[inline]
fn suz_4x2<const BPC: u32>(f: &[int16x8_t; 7], ust: int16x4_t, sol: int16x4_t) -> int16x8_t {
    // `sol` = `[p6, p5, p0, ·]`.
    if BPC == 10 {
        let mut a = vmulq_lane_s16::<0>(f[1], ust);
        a = vmlaq_lane_s16::<1>(a, f[2], ust);
        a = vmlaq_lane_s16::<2>(a, f[3], ust);
        a = vmlaq_lane_s16::<3>(a, f[4], ust);
        a = vmlaq_lane_s16::<2>(a, f[0], sol);
        a = vmlaq_lane_s16::<1>(a, f[5], sol);
        a = vmlaq_lane_s16::<0>(a, f[6], sol);
        let a = vmaxq_s16(vrshrq_n_s16::<4>(a), vdupq_n_s16(0));
        vminq_s16(a, vdupq_n_s16(bd_max::<BPC>() as i16))
    } else {
        let mut lo = vmull_lane_s16::<0>(vget_low_s16(f[1]), ust);
        lo = vmlal_lane_s16::<1>(lo, vget_low_s16(f[2]), ust);
        lo = vmlal_lane_s16::<2>(lo, vget_low_s16(f[3]), ust);
        lo = vmlal_lane_s16::<3>(lo, vget_low_s16(f[4]), ust);
        lo = vmlal_lane_s16::<2>(lo, vget_low_s16(f[0]), sol);
        lo = vmlal_lane_s16::<1>(lo, vget_low_s16(f[5]), sol);
        lo = vmlal_lane_s16::<0>(lo, vget_low_s16(f[6]), sol);
        let mut hi = vmull_high_lane_s16::<0>(f[1], ust);
        hi = vmlal_high_lane_s16::<1>(hi, f[2], ust);
        hi = vmlal_high_lane_s16::<2>(hi, f[3], ust);
        hi = vmlal_high_lane_s16::<3>(hi, f[4], ust);
        hi = vmlal_high_lane_s16::<2>(hi, f[0], sol);
        hi = vmlal_high_lane_s16::<1>(hi, f[5], sol);
        hi = vmlal_high_lane_s16::<0>(hi, f[6], sol);
        let v = vqrshrun_high_n_s32::<4>(vqrshrun_n_s32::<4>(lo), hi);
        vreinterpretq_s16_u16(vminq_u16(v, vdupq_n_u16(bd_max::<BPC>())))
    }
}

/// FILTER 4x4 gövdesi (`angle & 511` = süzgeç indisi `< 5`). Kenar `[−4, 4]` piksel.
#[target_feature(enable = "neon")]
pub(super) fn filter_4x4<const BPC: u32>(
    dst: &mut [u8],
    stride: usize,
    edge: Edge<'_>,
    angle: usize,
) {
    let t = &super::ipred::FILTER_TAPS_NEON[angle & 511];
    let f = [
        load_i16x8(&t[0]),
        load_i16x8(&t[1]),
        load_i16x8(&t[2]),
        load_i16x8(&t[3]),
        load_i16x8(&t[4]),
        load_i16x8(&t[5]),
        load_i16x8(&t[6]),
    ];
    let s = |v: uint16x4_t| vreinterpret_s16_u16(v);
    // Satır 0 | 1: `p0` = sk, `p5` = l0, `p6` = l1 (`[−2, 1]` → `[l1, l0, sk, ·]`).
    let a = suz_4x2::<BPC>(&f, s(kenar4(edge, 1)), s(kenar4(edge, -2)));
    // Satır 2 | 3: üst = satır 1, `p0` = l1, `p5` = l2, `p6` = l3 (`[−4, −1]`).
    let b = suz_4x2::<BPC>(&f, vget_high_s16(a), s(kenar4(edge, -4)));
    yaz_4x4!(
        dst,
        stride,
        vreinterpretq_u16_s16(a),
        vreinterpretq_u16_s16(b)
    );
}

// ============================================================================
// Yönsüz kiplerin genel gövdesi (10 / 12 bpc, `w × h`; 4x4 hafif yolda)
// ============================================================================

/// Satır yazımı: `W = 4` yarım vektör, diğerleri `N` tam vektör (satır başı tek
/// uzunluk denetimi).
#[target_feature(enable = "neon")]
#[inline]
fn satir_yaz<const W: usize, const N: usize>(dst: &mut [u8], off: usize, v: &[uint16x8_t; N]) {
    if W == 4 {
        store_u8x8(
            chunk_mut::<u8, 8>(dst, off),
            vreinterpret_u8_u16(vget_low_u16(v[0])),
        );
    } else {
        let (c, _) = dst[off..off + 16 * N].as_chunks_mut::<16>();
        for (d, &x) in c.iter_mut().zip(v) {
            store_u8x16(d, vreinterpretq_u8_u16(x));
        }
    }
}

/// `v`'nin `j`. şeridini yayar (`j` sabit katlanır).
#[target_feature(enable = "neon")]
#[inline]
fn yay_u16(v: uint16x8_t, j: usize) -> uint16x8_t {
    match j {
        0 => vdupq_laneq_u16::<0>(v),
        1 => vdupq_laneq_u16::<1>(v),
        2 => vdupq_laneq_u16::<2>(v),
        3 => vdupq_laneq_u16::<3>(v),
        4 => vdupq_laneq_u16::<4>(v),
        5 => vdupq_laneq_u16::<5>(v),
        6 => vdupq_laneq_u16::<6>(v),
        _ => vdupq_laneq_u16::<7>(v),
    }
}

/// Yönsüz genel gövdenin sabitleri (kip başına yalnız gerekenler kurulur).
struct YonsuzSabit<const N: usize> {
    ust: [uint16x8_t; N],
    /// SMOOTH_V / SMOOTH: `üst − alt`; SMOOTH_H: `wx << 7`; SMOOTH: `wx`.
    k: [int16x8_t; N],
    k2: [int16x8_t; N],
    alt: uint16x8_t,
    sag: uint16x8_t,
    sk: uint16x8_t,
    taban: int32x4_t,
}

/// Bir satırın vektörleri. `l` = sol piksel yayılmış, `w` = satır ağırlığı yayılmış
/// (SMOOTH_V `<< 7`, SMOOTH ham).
#[target_feature(enable = "neon")]
#[inline]
fn yonsuz_satir<const MODE: usize, const N: usize>(
    s: &YonsuzSabit<N>,
    l: uint16x8_t,
    w: int16x8_t,
) -> [uint16x8_t; N] {
    let mut r = s.ust;
    for i in 0..N {
        r[i] = match MODE {
            2 => l,
            10 => vreinterpretq_u16_s16(vaddq_s16(
                vreinterpretq_s16_u16(s.alt),
                vqrdmulhq_s16(s.k[i], w),
            )),
            11 => {
                let d = vsubq_s16(vreinterpretq_s16_u16(l), vreinterpretq_s16_u16(s.sag));
                vreinterpretq_u16_s16(vaddq_s16(
                    vreinterpretq_s16_u16(s.sag),
                    vqrdmulhq_s16(d, s.k[i]),
                ))
            }
            9 => {
                let dl = vsubq_s16(vreinterpretq_s16_u16(l), vreinterpretq_s16_u16(s.sag));
                let lo = vmlal_s16(
                    vmlal_s16(s.taban, vget_low_s16(s.k2[i]), vget_low_s16(w)),
                    vget_low_s16(s.k[i]),
                    vget_low_s16(dl),
                );
                let hi = vmlal_high_s16(vmlal_high_s16(s.taban, s.k2[i], w), s.k[i], dl);
                vreinterpretq_u16_s16(vcombine_s16(vshrn_n_s32::<9>(lo), vshrn_n_s32::<9>(hi)))
            }
            _ => paeth8(s.ust[i], l, s.sk),
        };
    }
    r
}

/// `h` satırı sırayla `f(y, satır)` ile işler: ilk `h − 1` satır `stride` boylu
/// dilimler (`chunks_exact_mut`, satır başı uzunluk denetimi döngü dışına çıkar), son
/// satır kalan dilim.
#[inline(always)]
fn her_satir(dst: &mut [u8], stride: usize, h: usize, mut f: impl FnMut(usize, &mut [u8])) {
    let (ilk, son) = dst.split_at_mut((h - 1) * stride);
    for (y, r) in ilk.chunks_exact_mut(stride).enumerate() {
        f(y, r);
    }
    f(h - 1, son);
}

/// `G` satırlık grup: sol `lv` (şerit `7 − j` = satır `j`), ağırlık `wv` (şerit `j`).
/// Satırlar `split_at_mut` zinciriyle ayrılır; `son` grubun son satırı kalan dilimdir.
/// Dönüş: grubun ardından kalan dilim.
#[target_feature(enable = "neon")]
#[inline]
fn yonsuz_grup<'a, const MODE: usize, const W: usize, const N: usize, const G: usize>(
    dst: &'a mut [u8],
    stride: usize,
    son: bool,
    s: &YonsuzSabit<N>,
    lv: uint16x8_t,
    wv: int16x8_t,
) -> &'a mut [u8] {
    let mut kalan = dst;
    for j in 0..G {
        let r = if son && j + 1 == G {
            core::mem::take(&mut kalan)
        } else {
            let (r, k) = core::mem::take(&mut kalan).split_at_mut(stride);
            kalan = k;
            r
        };
        let l = yay_u16(lv, 7 - j);
        let w = vreinterpretq_s16_u16(yay_u16(vreinterpretq_u16_s16(wv), j));
        satir_yaz::<W, N>(r, 0, &yonsuz_satir::<MODE, N>(s, l, w));
    }
    kalan
}

/// `n` piksellik kenar toplamı (`rel` başlangıç; `n ≤ 64`, şerit toplamı `≤ 8·4095`).
#[target_feature(enable = "neon")]
#[inline]
fn kenar_topla(edge: Edge<'_>, rel: isize, n: usize) -> u32 {
    if n == 4 {
        return u32::from(vaddv_u16(kenar4(edge, rel)));
    }
    let mut a = kenar8(edge, rel);
    let mut i = 8;
    while i < n {
        a = vaddq_u16(a, kenar8(edge, rel + i as isize));
        i += 8;
    }
    vaddlvq_u16(a)
}

/// Satır ağırlıkları `SM_WEIGHTS[h + g ..][..8]` (`i16`).
#[target_feature(enable = "neon")]
#[inline]
fn sm_agirlik8(at: usize) -> int16x8_t {
    vreinterpretq_s16_u16(vmovl_u8(load_u8x8(chunk::<u8, 8>(&SM_WEIGHTS, at))))
}

/// Üst kenarın `N` vektörü (`W = 4`: yarım vektör iki kez). Makro: işlev biçimi satır
/// içi açılmıyor ve dizi yığında kalıp her satırda yeniden yükleniyordu.
macro_rules! ust_n {
    ($w:expr, $n:expr, $edge:expr) => {{
        let mut v = [vdupq_n_u16(0); $n];
        for (i, x) in v.iter_mut().enumerate() {
            *x = if $w == 4 {
                let t = kenar4($edge, 1);
                vcombine_u16(t, t)
            } else {
                kenar8($edge, 1 + 8 * i as isize)
            };
        }
        v
    }};
}

/// V: üst satır her satıra (bpc'den bağımsız).
#[target_feature(enable = "neon")]
#[inline(never)]
fn vert_n<const W: usize, const N: usize>(dst: &mut [u8], stride: usize, edge: Edge<'_>, h: usize) {
    let v = ust_n!(W, N, edge);
    her_satir(dst, stride, h, |_, r| satir_yaz::<W, N>(r, 0, &v));
}

/// DC / LEFT / TOP / DC_128 gövdesi (satır dışı: köprünün çerçevesini büyütmesin).
#[target_feature(enable = "neon")]
#[inline(never)]
fn dc_n<const BPC: u32, const MODE: usize, const W: usize, const N: usize>(
    dst: &mut [u8],
    stride: usize,
    edge: Edge<'_>,
    h: usize,
) {
    let v = [vdupq_n_u16(dc_degeri::<BPC, MODE, W>(edge, h)); N];
    her_satir(dst, stride, h, |_, r| satir_yaz::<W, N>(r, 0, &v));
}

/// DC / LEFT / TOP / DC_128 değeri (`MODE` 0, 3, 4, 5).
#[target_feature(enable = "neon")]
#[inline]
fn dc_degeri<const BPC: u32, const MODE: usize, const W: usize>(edge: Edge<'_>, h: usize) -> u16 {
    match MODE {
        0 => {
            let mut dc = ((W + h) >> 1) as u32
                + kenar_topla(edge, 1, W)
                + kenar_topla(edge, -(h as isize), h);
            dc >>= (W + h).trailing_zeros();
            if W != h {
                let mul = if W > h * 2 || h > W * 2 {
                    0x6667u32
                } else {
                    0xAAAB
                };
                dc = (dc * mul) >> 17;
            }
            dc as u16
        }
        3 => ((kenar_topla(edge, -(h as isize), h) + (h as u32 >> 1)) >> h.trailing_zeros()) as u16,
        4 => ((kenar_topla(edge, 1, W) + (W as u32 >> 1)) >> W.trailing_zeros()) as u16,
        _ => 1 << (BPC - 1),
    }
}

/// H / SMOOTH / SMOOTH_V / SMOOTH_H / PAETH gövdesi (bpc'den bağımsız: 10 ve 12 bpc aynı
/// kopyayı kullanır).
#[target_feature(enable = "neon")]
#[inline(never)]
fn yonsuz_n<const MODE: usize, const W: usize, const N: usize>(
    dst: &mut [u8],
    stride: usize,
    edge: Edge<'_>,
    h: usize,
) {
    // Üst kenar yalnız onu okuyan kiplerde (H / SMOOTH_H sözleşmesinde üst yok).
    let ust = if matches!(MODE, 9 | 10 | 12) {
        ust_n!(W, N, edge)
    } else {
        [vdupq_n_u16(0); N]
    };
    let sifir = vdupq_n_s16(0);
    let mut s = YonsuzSabit {
        ust,
        k: [sifir; N],
        k2: [sifir; N],
        alt: vdupq_n_u16(0),
        sag: vdupq_n_u16(0),
        sk: vdupq_n_u16(0),
        taban: vdupq_n_s32(0),
    };
    let s16 = vreinterpretq_s16_u16;
    match MODE {
        10 => {
            s.alt = vdupq_n_u16(kenar1(edge, -(h as isize)));
            for i in 0..N {
                s.k[i] = vsubq_s16(s16(ust[i]), s16(s.alt));
            }
        }
        11 => {
            s.sag = vdupq_n_u16(kenar1(edge, W as isize));
            for (i, k) in s.k.iter_mut().enumerate() {
                *k = vshlq_n_s16::<7>(sm_agirlik8(W + 8 * i));
            }
        }
        9 => {
            let alt = kenar1(edge, -(h as isize));
            let sag = kenar1(edge, W as isize);
            s.sag = vdupq_n_u16(sag);
            s.taban = vdupq_n_s32(256 * (i32::from(alt) + i32::from(sag)) + 256);
            for i in 0..N {
                s.k[i] = sm_agirlik8(W + 8 * i);
                s.k2[i] = vsubq_s16(s16(ust[i]), vdupq_n_s16(alt as i16));
            }
        }
        12 => s.sk = vdupq_n_u16(kenar1(edge, 0)),
        _ => {}
    }
    // Geniş PAETH / SMOOTH: 8 satırı açmak yazmaçları taşırır; satır satır (skaler sol
    // ve ağırlık yüklemesi).
    if (MODE == 12 && N >= 2) || (MODE == 9 && N >= 4) {
        her_satir(dst, stride, h, |y, r| {
            let l = vdupq_n_u16(kenar1(edge, -1 - y as isize));
            let w = vdupq_n_s16(i16::from(SM_WEIGHTS[h + y]));
            satir_yaz::<W, N>(r, 0, &yonsuz_satir::<MODE, N>(&s, l, w));
        });
        return;
    }
    if h == 4 {
        let l = kenar4(edge, -4);
        let mut wv = sm_agirlik8(4);
        if MODE == 10 {
            wv = vshlq_n_s16::<7>(wv);
        }
        yonsuz_grup::<MODE, W, N, 4>(dst, stride, true, &s, vcombine_u16(l, l), wv);
        return;
    }
    let mut kalan = dst;
    let mut g = 0;
    while g < h {
        let lv = if matches!(MODE, 2 | 9 | 11 | 12) {
            kenar8(edge, -((g + 8) as isize))
        } else {
            vdupq_n_u16(0)
        };
        let mut wv = if matches!(MODE, 9 | 10) {
            sm_agirlik8(h + g)
        } else {
            sifir
        };
        if MODE == 10 {
            wv = vshlq_n_s16::<7>(wv);
        }
        g += 8;
        kalan = yonsuz_grup::<MODE, W, N, 8>(kalan, stride, g == h, &s, lv, wv);
    }
}

/// Yönsüz kiplerin 10 / 12 bpc genel gövdesi (`MODE` 0–5, 9–12; `w ∈ {4, …, 64}`).
/// Kenar ve hedef [`super::giris`] sözleşmesiyle denetlenmiştir; erişimler denetimli.
#[target_feature(enable = "neon")]
#[inline]
pub(super) fn yonsuz<const BPC: u32, const MODE: usize>(
    dst: &mut [u8],
    stride: usize,
    edge: Edge<'_>,
    w: usize,
    h: usize,
) {
    if MODE == 1 {
        return match w {
            4 => vert_n::<4, 1>(dst, stride, edge, h),
            8 => vert_n::<8, 1>(dst, stride, edge, h),
            16 => vert_n::<16, 2>(dst, stride, edge, h),
            32 => vert_n::<32, 4>(dst, stride, edge, h),
            _ => vert_n::<64, 8>(dst, stride, edge, h),
        };
    }
    if matches!(MODE, 0 | 3 | 4 | 5) {
        return match w {
            4 => dc_n::<BPC, MODE, 4, 1>(dst, stride, edge, h),
            8 => dc_n::<BPC, MODE, 8, 1>(dst, stride, edge, h),
            16 => dc_n::<BPC, MODE, 16, 2>(dst, stride, edge, h),
            32 => dc_n::<BPC, MODE, 32, 4>(dst, stride, edge, h),
            _ => dc_n::<BPC, MODE, 64, 8>(dst, stride, edge, h),
        };
    }
    match w {
        4 => yonsuz_n::<MODE, 4, 1>(dst, stride, edge, h),
        8 => yonsuz_n::<MODE, 8, 1>(dst, stride, edge, h),
        16 => yonsuz_n::<MODE, 16, 2>(dst, stride, edge, h),
        32 => yonsuz_n::<MODE, 32, 4>(dst, stride, edge, h),
        _ => yonsuz_n::<MODE, 64, 8>(dst, stride, edge, h),
    }
}

/// FILTER genel gövdesi (dav1d `ipred_filter_16bpc` düzeni): `4x2` bloklar satır
/// çifti boyunca soldan sağa. Blok girdileri: üst `p1..p4` (ilk çiftte kenar, sonra
/// önceki çiftin alt satırı), `p0` sol-üst, `p5` / `p6` sol (ilk sütunda kenar, sonra
/// soldaki bloğun 3. / 7. şeridi). `B = W / 4` blok.
#[target_feature(enable = "neon")]
#[inline(never)]
fn filter_n<const BPC: u32, const W: usize, const B: usize>(
    dst: &mut [u8],
    stride: usize,
    edge: Edge<'_>,
    h: usize,
    angle: usize,
) {
    let t = &super::ipred::FILTER_TAPS_NEON[angle & 511];
    let f: [int16x8_t; 7] = core::array::from_fn(|i| load_i16x8(&t[i]));
    let s = vreinterpret_s16_u16;
    // Önceki satır çiftinin alt satırı (blok başına 4 piksel).
    let mut ust: [int16x4_t; B] = core::array::from_fn(|b| s(kenar4(edge, 1 + 4 * b as isize)));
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
        let (c0, _) = r0[..2 * W].as_chunks_mut::<8>();
        let (c1, _) = r1[..2 * W].as_chunks_mut::<8>();
        // İlk blok: `[p6, p5, p0, ·]` = sol kenar `[−(y + 2), −(y − 1)]`.
        let mut sol = s(kenar4(edge, -(y as isize) - 2));
        let mut onceki_sk = vdup_n_s16(0);
        for b in 0..B {
            if b > 0 {
                // `p0`: ilk çiftte üst kenar `x − 1`, sonra önceki çiftin `x − 1` pikseli.
                sol = vset_lane_s16::<2>(vget_lane_s16::<3>(onceki_sk), sol);
            }
            let a = suz_4x2::<BPC>(&f, ust[b], sol);
            store_u8x8(&mut c0[b], vreinterpret_u8_s16(vget_low_s16(a)));
            store_u8x8(&mut c1[b], vreinterpret_u8_s16(vget_high_s16(a)));
            onceki_sk = ust[b];
            ust[b] = vget_high_s16(a);
            // Sonraki blok: `p6` = şerit 7, `p5` = şerit 3.
            sol = vset_lane_s16::<1>(vgetq_lane_s16::<3>(a), vdup_laneq_s16::<7>(a));
        }
        y += 2;
    }
}

/// FILTER 10 / 12 bpc genel gövdesi (`w, h ≤ 32`, süzgeç indisi `< 5`).
#[target_feature(enable = "neon")]
#[inline]
pub(super) fn filter<const BPC: u32>(
    dst: &mut [u8],
    stride: usize,
    edge: Edge<'_>,
    w: usize,
    h: usize,
    angle: usize,
) {
    match w {
        4 => filter_n::<BPC, 4, 1>(dst, stride, edge, h, angle),
        8 => filter_n::<BPC, 8, 2>(dst, stride, edge, h, angle),
        16 => filter_n::<BPC, 16, 4>(dst, stride, edge, h, angle),
        _ => filter_n::<BPC, 32, 8>(dst, stride, edge, h, angle),
    }
}
