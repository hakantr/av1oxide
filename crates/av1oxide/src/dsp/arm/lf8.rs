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
    vcombine_s8, vcombine_u8, vdup_n_u8, vdupq_n_s8, vdupq_n_u8, veorq_u8, vget_high_u8,
    vget_low_s8, vget_low_u8, vmaxq_u8, vmaxvq_u8, vmovl_s8, vmull_u8, vmulq_n_s16, vmvnq_u8,
    vorrq_u8, vqaddq_s8, vqaddq_u8, vqmovn_s16, vqsubq_s8, vqtbl1q_u8, vreinterpretq_s8_u8,
    vreinterpretq_u8_s8, vreinterpretq_u8_u32, vreinterpretq_u8_u64, vreinterpretq_u16_u8,
    vreinterpretq_u32_u16, vreinterpretq_u64_u8, vrshrn_n_u16, vrshrq_n_s8, vshll_n_u8, vshrq_n_s8,
    vshrq_n_u8, vsubl_high_s8, vsubl_s8, vsubq_u16, vtrn1q_u8, vtrn1q_u16, vtrn1q_u32, vtrn1q_u64,
    vtrn2q_u8, vtrn2q_u16, vtrn2q_u32, vtrn2q_u64,
};
use core::arch::aarch64::{
    uint8x16x2_t, uint8x16x4_t, vaddq_u8, vceqzq_u8, vcltq_u8, vqtbl2q_u8, vqtbl4q_u8, vtstq_u8,
};

use super::mem::{chunk, chunk_mut, load_u8x8, load_u8x16, store_u8x8, store_u8x16};
use crate::dsp::lf::LimLut;

/// Şerit `k` (baytlar `4k..4k+3`) → dörtlü bit `k`.
const BIT: [u8; 16] = [1, 1, 1, 1, 2, 2, 2, 2, 4, 4, 4, 4, 8, 8, 8, 8];
/// Satır kenarı: ardışık dört `[u8; 4]` düzeyinden şerit `k` → bayt `4k` (+ `lvl_idx`).
const YAY4: [u8; 16] = [0, 0, 0, 0, 4, 4, 4, 4, 8, 8, 8, 8, 12, 12, 12, 12];
/// Sütun kenarı: dört satırın `[sol, güncel]` düzey çiftinden (8 bayt) şerit `k` → bayt `8k`
/// (+ `lvl_idx`; güncel için + 4).
const YAY8: [u8; 16] = [0, 0, 0, 0, 8, 8, 8, 8, 16, 16, 16, 16, 24, 24, 24, 24];

/// `l`/`e`/`i`/`h` ve sınıf maskelerinin şerit vektörleri.
#[derive(Clone, Copy)]
struct Grup {
    /// Kenarı olan ve süzülebilir (`0 < L < 64`) şeritler.
    var: uint8x16_t,
    /// Luma: `wd >= 8`; kroma: `wd == 6` (geniş süzgeç sınıfı).
    genis: uint8x16_t,
    /// Luma `wd == 16`.
    uzun: uint8x16_t,
    e: uint8x16_t,
    i: uint8x16_t,
    h: uint8x16_t,
}

/// Çağrı başı grup kurulum tabloları (dav1d `lpf_func` önsözü karşılığı): `LimLut` `i`
/// dizisinin bayt kopyası (`vqtbl4q`; `L >= 64` → 0; `E` grup kurulumunda aritmetik) ve
/// düzey baytı seçme dizinleri.
#[derive(Clone, Copy)]
pub(super) struct Tablo {
    i: uint8x16x4_t,
    ix_v: uint8x16_t,
    ix_h: uint8x16_t,
    ix_h_sol: uint8x16_t,
}

impl Tablo {
    /// `lvl_idx >= 4`: `None` (grup yolu kapalı; kenar başı yol aynı denetimi yapar).
    #[target_feature(enable = "neon")]
    pub(super) fn kur(lut: &LimLut, lvl_idx: usize) -> Option<Self> {
        if lvl_idx >= 4 {
            return None;
        }
        // `E = 2 · (L + 2) + I` (dav1d `lpf_func` gibi aritmetik): E tablosu yazmaç tutmaz
        // (Katman 6, yazmaç baskısı). Kural tutmayan LUT'ta grup yolu kapalı (kenar başı yol).
        // 8 bitte sarma: `(2 · (L + 2) + I) mod 256 == e as u8`.
        let mut i = [0u8; 64];
        let mut fark = 0i32;
        for k in 0..64 {
            // Dalsız biriktirme (yöneyleşir); erken çıkışlı döngü çağrı başı ~800 komuttu.
            fark |= lut.e[k] ^ (2 * (k as i32 + 2) + lut.i[k]);
            i[k] = lut.i[k] as u8;
        }
        if fark != 0 {
            return None;
        }
        let q = |a: &[u8; 64]| {
            uint8x16x4_t(
                load_u8x16(chunk::<u8, 16>(a, 0)),
                load_u8x16(chunk::<u8, 16>(a, 16)),
                load_u8x16(chunk::<u8, 16>(a, 32)),
                load_u8x16(chunk::<u8, 16>(a, 48)),
            )
        };
        let idx = vdupq_n_u8(lvl_idx as u8);
        let ix_h_sol = vaddq_u8(load_u8x16(&YAY8), idx);
        Some(Self {
            i: q(&i),
            ix_v: vaddq_u8(load_u8x16(&YAY4), idx),
            ix_h: vaddq_u8(ix_h_sol, vdupq_n_u8(4)),
            ix_h_sol,
        })
    }
}

/// Dörtlü sınıf bitleri (`b[c] >> i`, `i..i+4`): `(var, genis, uzun)` dörtlü maskeleri.
/// Öncelik `b[2] > b[1] > b[0]` (kenar başı `sinif_kodu` ile aynı); `ilk_kenar` (`gx == 1` /
/// `gy == 1`) wd16 kenarlarını düşürür (kenar başı yol korumasıyla aynı). `None`: kroma
/// wd16 sınıfı (grup yolu uygun değil).
#[inline(always)]
fn dortlu<const PLANE: usize>(b: &[u32; 3], i: u32, ilk_kenar: bool) -> Option<(u8, u8, u8)> {
    let n0 = ((b[0] >> i) & 0xf) as u8;
    let n1 = ((b[1] >> i) & 0xf) as u8;
    let mut n2 = ((b[2] >> i) & 0xf) as u8;
    if PLANE == 1 && n2 != 0 {
        return None;
    }
    let mut var = n0 | n1 | n2;
    if ilk_kenar {
        var &= !n2;
        n2 = 0;
    }
    let genis = if PLANE == 0 { n1 | n2 } else { n1 };
    Some((var, genis, n2))
}

/// `s[at..at + 16]` → vektör; dilim dışı `None` (grup yolu kenar başı yola düşer).
#[target_feature(enable = "neon")]
#[inline]
fn yukle16(s: &[u8], at: usize) -> Option<uint8x16_t> {
    s.get(at..)?.first_chunk::<16>().map(|a| load_u8x16(a))
}

/// `s[at..at + 8]` → vektör; dilim dışı `None`.
#[target_feature(enable = "neon")]
#[inline]
fn yukle8(s: &[u8], at: usize) -> Option<uint8x8_t> {
    s.get(at..)?.first_chunk::<8>().map(|a| load_u8x8(a))
}

impl Grup {
    /// Şerit düzeyleri (`c`: güncel, `p`: yedek; `c == 0` → `p`) ve dörtlü maskelerden
    /// grup vektörleri; dalsız (`L == 0` ya da `L >= 64` şerit süzülmez). Süzülecek şerit
    /// yoksa `None`: `E` / `I` tablo aramaları yapılmadan çıkılır (dav1d `lpf_func` erken
    /// çıkışı).
    #[target_feature(enable = "neon")]
    #[inline]
    fn kur(
        t: &Tablo,
        c: uint8x16_t,
        p: uint8x16_t,
        (var, genis, uzun): (u8, u8, u8),
    ) -> Option<Self> {
        let l = vbslq_u8(vceqzq_u8(c), p, c);
        let bit = load_u8x16(&BIT);
        let serit = |n: u8| vtstq_u8(vdupq_n_u8(n), bit);
        let gecerli = vandq_u8(vtstq_u8(l, l), vcltq_u8(l, vdupq_n_u8(64)));
        let var = vandq_u8(serit(var), gecerli);
        if vmaxvq_u8(var) == 0 {
            return None;
        }
        let ic = vqtbl4q_u8(t.i, l);
        let l2 = vaddq_u8(l, vdupq_n_u8(2));
        Some(Self {
            var,
            genis: serit(genis),
            uzun: serit(uzun),
            e: vaddq_u8(vaddq_u8(l2, l2), ic),
            i: ic,
            h: vshrq_n_u8::<4>(l),
        })
    }
}

/// Dar (`wd == 4`) süzgeç: `(p1', p0', q0', q1')`; `hev` şeritlerinde `p1`/`q1` değişmez.
macro_rules! dar {
    ($p1:expr, $p0:expr, $q0:expr, $q1:expr, $hev:expr $(,)?) => {{
        let p1: uint8x16_t = $p1;
        let p0: uint8x16_t = $p0;
        let q0: uint8x16_t = $q0;
        let q1: uint8x16_t = $q1;
        let hev: uint8x16_t = $hev;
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
    }};
}

/// `vaddw_s8` karşılığı (düşük yarı): `a + sext(b)`.
#[target_feature(enable = "neon")]
#[inline]
fn vaddq_s16_w(a: int16x8_t, b: int8x8_t) -> int16x8_t {
    vaddq_s16(a, vmovl_s8(b))
}

/// 8 dokunuşlu süzgeç (yarım şerit): `[p2', p1', p0', q0', q1', q2']`, `(Σ + 4) >> 3`.
macro_rules! f8_yari {
    ($p3:expr, $p2:expr, $p1:expr, $p0:expr, $q0:expr, $q1:expr, $q2:expr, $q3:expr $(,)?) => {{
        let p3: uint8x8_t = $p3;
        let p2: uint8x8_t = $p2;
        let p1: uint8x8_t = $p1;
        let p0: uint8x8_t = $p0;
        let q0: uint8x8_t = $q0;
        let q1: uint8x8_t = $q1;
        let q2: uint8x8_t = $q2;
        let q3: uint8x8_t = $q3;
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
    }};
}

/// 6 dokunuşlu süzgeç (kroma, yarım şerit): `[p1', p0', q0', q1']`.
macro_rules! f6_yari {
    ($p2:expr, $p1:expr, $p0:expr, $q0:expr, $q1:expr, $q2:expr $(,)?) => {{
        let p2: uint8x8_t = $p2;
        let p1: uint8x8_t = $p1;
        let p0: uint8x8_t = $p0;
        let q0: uint8x8_t = $q0;
        let q1: uint8x8_t = $q1;
        let q2: uint8x8_t = $q2;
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
    }};
}

/// 16 dokunuşlu süzgeç (yarım şerit): `[p5', p4', …, q5']`, `(Σ + 8) >> 4`.
/// `r` = `[p6, p5, p4, p3, p2, p1, p0, q0, q1, q2, q3, q4, q5, q6]`. Makro (metin olarak
/// açılır): işlev biçimi satır kenarı döngüsünde satır içine açılmıyor, 14 + 12 yarım vektör
/// yığından geçiyordu (Katman 6).
macro_rules! f16_yari {
    ($r:expr) => {{
        let r: [uint8x8_t; 14] = $r;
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
    }};
}

/// Luma şerit süzgeci. `r` = `[p6, …, p0, q0, …, q6]`; `UZUN` değilse yalnız `r[3..=10]`
/// (`p3..q3`) geçerlidir. Değişebilecek satır aralığını (`r` dizini, kapalı) döndürür;
/// hiçbir şerit süzülmüyorsa `None`.
///
/// Gövde makrodur (`suz_luma!`, ifade bloğu): satır kenarı grubu ([`grup_v`]) sabit dizinli `r` ile satır
/// içi açar (satır dışı `suz_luma::<true>` 14 vektörü yığından geçiriyordu; LF-4). Sütun
/// kenarı ([`grup_h`]) işlev biçimini kullanır (satır içi açma orada mikroda +%5-7).
macro_rules! suz_luma {
    ($uzun:expr, $r:ident, $g:ident) => {{
        let [p3, p2, p1, p0, q0, q1, q2, q3] =
            [$r[3], $r[4], $r[5], $r[6], $r[7], $r[8], $r[9], $r[10]];
        let ap1p0 = vabdq_u8(p1, p0);
        let aq1q0 = vabdq_u8(q1, q0);
        let ap0q0 = vabdq_u8(p0, q0);
        let ap1q1 = vabdq_u8(p1, q1);
        let edge = vqaddq_u8(vqaddq_u8(ap0q0, ap0q0), vshrq_n_u8::<1>(ap1q1));
        let max_ic = vmaxq_u8(ap1p0, aq1q0);
        let mut fm = vandq_u8(
            $g.var,
            vandq_u8(vcleq_u8(max_ic, $g.i), vcleq_u8(edge, $g.e)),
        );
        let genis_ok = vcleq_u8(
            vmaxq_u8(
                vmaxq_u8(vabdq_u8(p2, p1), vabdq_u8(q2, q1)),
                vmaxq_u8(vabdq_u8(p3, p2), vabdq_u8(q3, q2)),
            ),
            $g.i,
        );
        fm = vandq_u8(fm, vorrq_u8(vmvnq_u8($g.genis), genis_ok));
        if vmaxvq_u8(fm) == 0 {
            None
        } else {
            let hev = vcgtq_u8(max_ic, $g.h);
            let (np1, np0, nq0, nq1) = dar!(p1, p0, q0, q1, hev);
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
            let mut sel8 = vandq_u8(vandq_u8(fm, $g.genis), flat8in);
            let mut sel16 = vdupq_n_u8(0);
            if $uzun {
                let flat8out = vcleq_u8(
                    vmaxq_u8(
                        vmaxq_u8(vabdq_u8($r[0], p0), vabdq_u8($r[1], p0)),
                        vmaxq_u8(
                            vmaxq_u8(vabdq_u8($r[2], p0), vabdq_u8($r[11], q0)),
                            vmaxq_u8(vabdq_u8($r[12], q0), vabdq_u8($r[13], q0)),
                        ),
                    ),
                    bir,
                );
                sel16 = vandq_u8(vandq_u8(sel8, $g.uzun), flat8out);
                sel8 = vbicq_u8(sel8, sel16);
            }
            let var8 = vmaxvq_u8(sel8) != 0;
            let var16 = $uzun && vmaxvq_u8(sel16) != 0;
            if var8 {
                let lo = f8_yari!(
                    vget_low_u8(p3),
                    vget_low_u8(p2),
                    vget_low_u8(p1),
                    vget_low_u8(p0),
                    vget_low_u8(q0),
                    vget_low_u8(q1),
                    vget_low_u8(q2),
                    vget_low_u8(q3),
                );
                let hi = f8_yari!(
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
                    rl[k] = vget_low_u8($r[k]);
                    rh[k] = vget_high_u8($r[k]);
                }
                let lo = f16_yari!(rl);
                let hi = f16_yari!(rh);
                let s =
                    |k: usize, eski: uint8x16_t| vbslq_u8(sel16, vcombine_u8(lo[k], hi[k]), eski);
                $r[1] = s(0, $r[1]);
                $r[2] = s(1, $r[2]);
                $r[3] = s(2, $r[3]);
                op2 = s(3, op2);
                op1 = s(4, op1);
                op0 = s(5, op0);
                oq0 = s(6, oq0);
                oq1 = s(7, oq1);
                oq2 = s(8, oq2);
                $r[10] = s(9, $r[10]);
                $r[11] = s(10, $r[11]);
                $r[12] = s(11, $r[12]);
            }
            $r[4] = op2;
            $r[5] = op1;
            $r[6] = op0;
            $r[7] = oq0;
            $r[8] = oq1;
            $r[9] = oq2;
            Some(if var16 {
                (1, 12)
            } else if var8 {
                (4, 9)
            } else {
                (5, 8)
            })
        }
    }};
}

/// [`suz_luma!`] işlev biçimi (sütun kenarı, wd <= 8).
#[target_feature(enable = "neon")]
#[inline]
fn suz_luma(r: &mut [uint8x16_t; 14], g: &Grup) -> Option<(usize, usize)> {
    suz_luma!(false, r, g)
}

/// [`satir_oku`] yazma karşılığı: `r[k]` → `dst[bas + k·stride ..][..16]` (aralık
/// [`satir_oku`] ile denetlenmiş olmalı). Makro: işlev biçimi satır içine açılmayınca dizi
/// yığından geçiyordu.
macro_rules! satir_yaz {
    ($dst:expr, $bas:expr, $stride:expr, $r:expr) => {{
        let r = $r;
        let stride: usize = $stride;
        let mut w: &mut [u8] = &mut $dst[$bas..];
        for k in 0..r.len() - 1 {
            let (a, b) = w.split_at_mut(stride);
            store_u8x16(a.first_chunk_mut::<16>().expect("stride >= 16"), r[k]);
            w = b;
        }
        store_u8x16(chunk_mut::<u8, 16>(w, 0), r[r.len() - 1]);
    }};
}

/// Sütun kenarı wd16 grubu (yükleme + 16×16 devrik + süzme + saklama) satır dışı: süzgeç
/// gövdesi ve 16 satır yazmaçta kalır (eski `suz_luma_uzun` 14 vektörü bellekten geçiriyordu);
/// sütun döngüsünün wd <= 8 yolunda yazmaç baskısı artmaz. `dst[bas + i·stride ..][..16]`
/// (`i < 16`) çağıranca denetlenmiştir.
#[target_feature(enable = "neon")]
#[inline(never)]
fn h_uzun(dst: &mut [u8], bas: usize, stride: usize, g: &Grup) {
    let mut a = [vdupq_n_u8(0); 16];
    {
        let mut w: &[u8] = &dst[bas..];
        for (k, v) in a.iter_mut().enumerate() {
            let s = if k < 15 {
                let (s, kalan) = w.split_at(stride);
                w = kalan;
                s
            } else {
                w
            };
            *v = load_u8x16(chunk::<u8, 16>(s, 0));
        }
    }
    let c = devrik16(a);
    // c[0] = p7, c[1..15] = p6..q6, c[15] = q7.
    let mut r: [uint8x16_t; 14] = core::array::from_fn(|k| c[k + 1]);
    if suz_luma!(true, r, g).is_none() {
        return;
    }
    let c: [uint8x16_t; 16] = core::array::from_fn(|k| match k {
        0 => c[0],
        15 => c[15],
        _ => r[k - 1],
    });
    satir_yaz!(dst, bas, stride, devrik16(c));
}

/// Dar şerit süzgeci (LF-4 L2; dav1d `lpf_16_wd4`): grupta geniş sınıflı şerit yok
/// (`genis == 0`), `r` = `p1, p0, q0, q1`. `suz_luma` / `suz_kroma`'nın `genis == 0`
/// özel durumu. Süzülen şerit yoksa `false` (saklama yok).
#[target_feature(enable = "neon")]
#[inline]
fn suz_dar(r: &mut [uint8x16_t; 4], g: &Grup) -> bool {
    let [p1, p0, q0, q1] = *r;
    let ap0q0 = vabdq_u8(p0, q0);
    let edge = vqaddq_u8(vqaddq_u8(ap0q0, ap0q0), vshrq_n_u8::<1>(vabdq_u8(p1, q1)));
    let max_ic = vmaxq_u8(vabdq_u8(p1, p0), vabdq_u8(q1, q0));
    let fm = vandq_u8(g.var, vandq_u8(vcleq_u8(max_ic, g.i), vcleq_u8(edge, g.e)));
    if vmaxvq_u8(fm) == 0 {
        return false;
    }
    let (np1, np0, nq0, nq1) = dar!(p1, p0, q0, q1, vcgtq_u8(max_ic, g.h));
    *r = [
        vbslq_u8(fm, np1, p1),
        vbslq_u8(fm, np0, p0),
        vbslq_u8(fm, nq0, q0),
        vbslq_u8(fm, nq1, q1),
    ];
    true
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
    let (np1, np0, nq0, nq1) = dar!(p1, p0, q0, q1, hev);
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
        let lo = f6_yari!(
            vget_low_u8(p2),
            vget_low_u8(p1),
            vget_low_u8(p0),
            vget_low_u8(q0),
            vget_low_u8(q1),
            vget_low_u8(q2),
        );
        let hi = f6_yari!(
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

/// `dst[bas + k·stride ..][..16]` satırları (`k < N`): satır başı tek denetim (`split_at`
/// zinciri; satır adresi yazmaçta ilerler). Tampon sonunu aşarsa ya da `stride < 16` ise `None`.
#[target_feature(enable = "neon")]
#[inline]
fn satir_oku<const N: usize>(dst: &[u8], bas: usize, stride: usize) -> Option<[uint8x16_t; N]> {
    if stride < 16 {
        return None;
    }
    let mut w = dst.get(bas..)?;
    let mut r = [vdupq_n_u8(0); N];
    for k in 0..N - 1 {
        let (a, b) = w.split_at_checked(stride)?;
        r[k] = load_u8x16(a.first_chunk::<16>()?);
        w = b;
    }
    r[N - 1] = load_u8x16(w.first_chunk::<16>()?);
    Some(r)
}

/// Satır kenarı grubu (`dir == 1`, dikey süzme): `gy` satırında `gx0..gx0+4` sütun kenarları
/// (`b[c] >> i` dörtlüsü). `false`: grup yolu uygun değil (kenar başı yol).
#[target_feature(enable = "neon")]
pub(super) fn grup_v<const PLANE: usize>(
    dst: &mut [u8],
    stride: usize,
    level: &[[u8; 4]],
    lvl_stride: usize,
    t: &Tablo,
    gx0: usize,
    gy: usize,
    b: &[u32; 3],
    i: u32,
) -> bool {
    let Some(d) = dortlu::<PLANE>(b, i, gy == 1) else {
        return false;
    };
    let lv = level.as_flattened();
    let (Some(c), Some(p)) = (
        yukle16(lv, (gy * lvl_stride + gx0) * 4),
        yukle16(lv, ((gy - 1) * lvl_stride + gx0) * 4),
    ) else {
        return false;
    };
    let Some(g) = Grup::kur(t, vqtbl1q_u8(c, t.ix_v), vqtbl1q_u8(p, t.ix_v), d) else {
        return true;
    };
    let off = gy * 4 * stride + gx0 * 4;
    if d.1 == 0 {
        // Yalnız wd4 şeritleri: `p1..q1` dört satır (dav1d `lpf_v_4_16`).
        let Some(bas) = off.checked_sub(2 * stride) else {
            return false;
        };
        let Some(mut r) = satir_oku::<4>(dst, bas, stride) else {
            return false;
        };
        if suz_dar(&mut r, &g) {
            satir_yaz!(dst, bas, stride, r);
        }
        return true;
    }
    let uzun = d.2 != 0;
    // Satır `i` (`r` dizini) = `off + (i - 7) * stride`. Yükleme / saklama aralıkları sabit
    // dizinli: çalışma zamanı aralığı `r`'yi yığına iter (LF-4; mikro wd8 / wd16 %-40).
    let Some(bas) = off.checked_sub(7 * stride) else {
        return false;
    };
    let at = |i: usize| bas + i * stride;
    let mut r = [vdupq_n_u8(0); 14];
    macro_rules! yukle {
        ($ilk:literal, $son:literal) => {{
            let Some(y) = satir_oku::<{ $son - $ilk + 1 }>(dst, at($ilk), stride) else {
                return false;
            };
            for k in 0..=$son - $ilk {
                r[$ilk + k] = y[k];
            }
        }};
    }
    macro_rules! sakla {
        ($a:literal, $b:literal) => {{
            let y: [uint8x16_t; $b - $a + 1] = core::array::from_fn(|k| r[$a + k]);
            satir_yaz!(dst, at($a), stride, y);
        }};
    }
    let aralik = if PLANE == 1 {
        yukle!(4, 9);
        suz_kroma(&mut r, &g)
    } else if uzun {
        yukle!(0, 13);
        suz_luma!(true, r, g)
    } else {
        yukle!(3, 10);
        suz_luma!(false, r, g)
    };
    match aralik {
        Some((1, _)) => sakla!(1, 12),
        Some((4, _)) => sakla!(4, 9),
        Some(_) => sakla!(5, 8),
        None => {}
    }
    true
}

/// Sütun kenarı grubu (`dir == 0`, yatay süzme): `gx` sütununda `gy0..gy0+4` satır kenarları
/// (16 piksel satırı; `b[c] >> i` dörtlüsü). `false`: grup yolu uygun değil (kenar başı yol).
#[target_feature(enable = "neon")]
pub(super) fn grup_h<const PLANE: usize>(
    dst: &mut [u8],
    stride: usize,
    level: &[[u8; 4]],
    lvl_stride: usize,
    t: &Tablo,
    gx: usize,
    gy0: usize,
    b: &[u32; 3],
    i: u32,
) -> bool {
    let Some(d) = dortlu::<PLANE>(b, i, gx == 1) else {
        return false;
    };
    // Satır `k`: `[gx - 1, gx]` düzey çifti (8 bayt).
    let lv = level.as_flattened();
    let cift = |k: usize| yukle8(lv, ((gy0 + k) * lvl_stride + gx - 1) * 4);
    let (Some(r0), Some(r1), Some(r2), Some(r3)) = (cift(0), cift(1), cift(2), cift(3)) else {
        return false;
    };
    let tb = uint8x16x2_t(vcombine_u8(r0, r1), vcombine_u8(r2, r3));
    let Some(g) = Grup::kur(t, vqtbl2q_u8(tb, t.ix_h), vqtbl2q_u8(tb, t.ix_h_sol), d) else {
        return true;
    };
    let uzun = d.2 != 0;
    let x = gx * 4;
    let row0 = gy0 * 4 * stride;
    let (sol, genislik) = if uzun { (8, 16) } else { (4, 8) };
    if x < sol || row0 + 15 * stride + x - sol + genislik > dst.len() {
        return false;
    }
    let at = |i: usize| row0 + i * stride + x - sol;
    if uzun {
        h_uzun(dst, at(0), stride, &g);
    } else {
        // 16 satır × 8 bayt: denetimler `split_at` zinciriyle (satır başı 2 komut, döngü
        // başında); `a[i]` = satır `i` ve `i + 8`.
        let mut y = [vdup_n_u8(0); 16];
        {
            let mut w: &[u8] = &dst[at(0)..];
            for (k, v) in y.iter_mut().enumerate() {
                let s = if k < 15 {
                    let (s, kalan) = w.split_at(stride);
                    w = kalan;
                    s
                } else {
                    w
                };
                *v = load_u8x8(chunk::<u8, 8>(s, 0));
            }
        }
        let a: [uint8x16_t; 8] = core::array::from_fn(|i| vcombine_u8(y[i], y[i + 8]));
        let mut c = devrik8(a);
        // c[0..8] = p3..q3 → r[3..=10].
        if d.1 == 0 {
            // Yalnız wd4 şeritleri: dar süzgeç `c[2..6]` = `p1..q1` üzerinde.
            let mut r = [c[2], c[3], c[4], c[5]];
            if !suz_dar(&mut r, &g) {
                return true;
            }
            c[2..6].copy_from_slice(&r);
        } else {
            let mut r = [vdupq_n_u8(0); 14];
            r[3..11].copy_from_slice(&c);
            let aralik = if PLANE == 1 {
                suz_kroma(&mut r, &g)
            } else {
                suz_luma(&mut r, &g)
            };
            if aralik.is_none() {
                return true;
            }
            c.copy_from_slice(&r[3..11]);
        }
        let a = devrik8(c);
        let mut w: &mut [u8] = &mut dst[at(0)..];
        for k in 0..16 {
            let v = if k < 8 {
                vget_low_u8(a[k])
            } else {
                vget_high_u8(a[k - 8])
            };
            if k < 15 {
                let (s, kalan) = w.split_at_mut(stride);
                store_u8x8(chunk_mut::<u8, 8>(s, 0), v);
                w = kalan;
            } else {
                store_u8x8(chunk_mut::<u8, 8>(w, 0), v);
            }
        }
    }
    true
}
