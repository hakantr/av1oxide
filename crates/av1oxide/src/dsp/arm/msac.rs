//! `aarch64` MSAC entropi çözücü hızlı çekirdekleri (`P54` / `F5d` — `F5-MSAC`, `P55` / `F5e`, `Faz P4`).
//!
//! Referans: `dav1d` `src/arm/msac.h` + `src/arm/64/msac.S` (`99f3354`).
//! Bu modül 7 ARM64 MSAC işlevini (`decode_symbol_adapt4_neon`,
//! `decode_symbol_adapt8_neon`, `decode_symbol_adapt16_neon`,
//! `decode_hi_tok_neon`, `decode_bool_adapt_neon`, `decode_bool_equi_neon`,
//! `decode_bool_neon`) `%100 #![forbid(unsafe_code)]` ve `#[inline(always)]`
//! olarak gerçekler:
//! - Sembol arama kritik yolu (`s.rng` / `s.dif` seri bağımlılık zinciri) AArch64
//!   GPR yazmaçlarında kalır (`GPR ↔ NEON` `umov` gecikmesi = `0` çevrim) ve
//!   çağıran `decode_coefs` / `decode_b` döngülerine doğrudan satır içi açılır.
//! - CDF olasılık adaptasyonu sabit boyutlu `&mut [u16; N]` dilimi üzerinde
//!   16-bit yükleme/saklama genişliğini korur (Apple M4 LSU'da 128b vektör saklama
//!   → 16b skaler yükleme genişlik uyumsuzluğu stall'unu önler) ve yeniden
//!   ölçeklemede 64-bit tek yüklemeli [`ctx_norm_fast`] / [`ctx_refill_fast`] kullanır.
//! - `adapt8` / `adapt16`: arama skaler kalır (tahmin edilen dal, kısa gecikme), CDF
//!   uyarlaması dalsız NEON ile yapılır ([`adapt_neon_guncelle`]); skaler güncellemenin
//!   `val`'e bağlı iki döngüsü (15 öğeye kadar) kalkar. `adapt4` / `hi_tok` skaler kalır:
//!   aynı CDF'nin hemen ardından okunduğu yerde vektör saklamadan skaler yüklemeye aktarım
//!   gecikmesi kritik yola girer (gerçek girdi oynatmasında ölçüldü).

#![forbid(unsafe_code)]

use core::arch::aarch64::{
    uint16x8_t, vaddq_u16, vbslq_u16, vceqq_u16, vcltq_u16, vdupq_n_s16, vdupq_n_u16, vshlq_u16,
    vsubq_u16,
};

use crate::dsp::arm::mem;
use crate::entropy::msac::{MsacContext, ctx_norm_fast, ctx_norm_yaprak, ctx_refill_fast};

/// Şerit dizinleri `0..16`.
const SERIT16: [u16; 16] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15];

/// Skaler sıralı sembol araması ve aralık doğrulaması (`msac.c:126-165`), normalizasyonsuz:
/// `(val, new_dif, new_rng)`; durum değişmez. Bozuk aralıkta `None`.
#[inline(always)]
fn sembol_bul<const N: usize>(
    s: &MsacContext<'_>,
    cdf: &[u16; N],
    nsym: usize,
) -> Option<(usize, u64, u32)> {
    let c = (s.dif >> 48) as u32;
    let r = s.rng >> 8;
    let mut v = s.rng;
    let mut u = v;
    let mut val = 0usize;
    let mut min_p = (nsym as u32) << 2;

    while val < nsym {
        u = v;
        v = ((r.wrapping_mul(u32::from(cdf[val] >> 6))) >> 1).wrapping_add(min_p);
        if c >= v {
            break;
        }
        min_p -= 4;
        val += 1;
    }
    if val == nsym {
        u = v;
        v = 0;
    }

    let (new_dif, new_rng) = s.symbol_interval(u, v)?;
    Some((val, new_dif, new_rng))
}

/// Dalsız arama, `nsym <= 3` (`adapt4` / `hi_tok`): üç `v_i` bağımsız hesaplanır, `val` ilk başarısız
/// karşılaştırmaya kadarki önek uzunluğudur (sıralı aramanın ilk-başarısızlık anlamı; CDF tekdüze
/// olmasa da aynı). `i >= nsym` için `v_i = 0` (karşılaştırma hep başarısız, `vs[nsym] = 0`).
#[inline(always)]
fn sembol_bul3<const N: usize>(
    s: &MsacContext<'_>,
    cdf: &[u16; N],
    nsym: usize,
) -> Option<(usize, u64, u32)> {
    let c = (s.dif >> 48) as u32;
    let r = s.rng >> 8;
    let vh = |i: usize| -> u32 {
        let ham = ((r.wrapping_mul(u32::from(cdf[i] >> 6))) >> 1)
            .wrapping_add((nsym.wrapping_sub(i) as u32) << 2);
        if i < nsym { ham } else { 0 }
    };
    let (v0, v1, v2) = (vh(0), vh(1), vh(2));
    let b0 = c < v0;
    let b1 = b0 & (c < v1);
    let b2 = b1 & (c < v2);
    let val = usize::from(b0) + usize::from(b1) + usize::from(b2);
    let u = if b1 {
        if b2 { v2 } else { v1 }
    } else if b0 {
        v0
    } else {
        s.rng
    };
    let v = if b1 {
        if b2 { 0 } else { v2 }
    } else if b0 {
        v1
    } else {
        v0
    };
    let (new_dif, new_rng) = s.symbol_interval(u, v)?;
    Some((val, new_dif, new_rng))
}

/// `adapt4` / `hi_tok` (`MAX_SYM <= 3`): dalsız arama ([`sembol_bul3`]) ve dalsız CDF güncellemesi;
/// `val`'e bağlı koşullu dal yok (lo_tok / hi_tok döngüsündeki tahmin edilemeyen dal kalkar).
#[inline(always)]
fn adapt_symbol_fixed<const N: usize, const MAX_SYM: usize>(
    s: &mut MsacContext<'_>,
    cdf: &mut [u16; N],
    n_symbols: usize,
) -> usize {
    const { assert!(MAX_SYM <= 3 && N >= 4) };
    let nsym = n_symbols.min(MAX_SYM);
    let Some((val, new_dif, new_rng)) = sembol_bul3(s, cdf, nsym) else {
        return 0;
    };
    if s.allow_update_cdf {
        let count = u32::from(cdf[nsym]);
        let rate = (4 + (count >> 4) + u32::from(nsym > 2)).min(31);
        let mut i = 0usize;
        while i < MAX_SYM {
            let m = i32::from(cdf[i]);
            let yukari = (m + ((32768 - m) >> rate)) as u16;
            let asagi = (m - (m >> rate)) as u16;
            let y = if i < val { yukari } else { asagi };
            cdf[i] = if i < nsym { y } else { cdf[i] };
            i += 1;
        }
        cdf[nsym] = (count + u32::from(count < 32)) as u16;
    }
    ctx_norm_fast(
        s.buf, &mut s.pos, &mut s.dif, &mut s.rng, &mut s.cnt, new_dif, new_rng,
    );
    val
}

#[inline(always)]
pub(super) fn adapt4_neon(s: &mut MsacContext<'_>, cdf: &mut [u16; 4], n_symbols: usize) -> usize {
    if n_symbols == 0 {
        return 0;
    }
    adapt_symbol_fixed::<4, 3>(s, cdf, n_symbols)
}

/// 8 şeritlik dalsız CDF uyarlaması: `i < val` şeritleri `cdf + (32768 − cdf) >> rate`,
/// `val <= i < nsym` şeritleri `cdf − cdf >> rate`, `nsym` şeridi sayaç, üstü değişmez
/// (skaler döngüyle bit eşdeğer; `32768 − cdf` `cdf <= 32768` için `u16`'ya sığar).
#[target_feature(enable = "neon")]
#[inline]
fn guncelle8(
    c: uint16x8_t,
    io: uint16x8_t,
    valv: uint16x8_t,
    nv: uint16x8_t,
    sayac: uint16x8_t,
    eksi_rate: i16,
) -> uint16x8_t {
    let lt = vcltq_u16(io, valv);
    let a = vbslq_u16(lt, vsubq_u16(vdupq_n_u16(32768), c), c);
    let t = vshlq_u16(a, vdupq_n_s16(eksi_rate));
    let y = vbslq_u16(lt, vaddq_u16(c, t), vsubq_u16(c, t));
    let y = vbslq_u16(vcltq_u16(io, nv), y, c);
    vbslq_u16(vceqq_u16(io, nv), sayac, y)
}

/// `adapt8` (`N = 8`, `MAX_SYM = 7`) / `adapt16` (`N = 16`, `MAX_SYM = 15`): skaler arama,
/// dalsız NEON CDF uyarlaması.
#[target_feature(enable = "neon")]
#[inline]
pub(super) fn adapt_neon_guncelle<const N: usize, const MAX_SYM: usize>(
    s: &mut MsacContext<'_>,
    cdf: &mut [u16; N],
    n_symbols: usize,
) -> usize {
    if n_symbols == 0 {
        return 0;
    }
    let nsym = n_symbols.min(MAX_SYM);
    let Some((val, new_dif, new_rng)) = sembol_bul(s, cdf, nsym) else {
        return 0;
    };
    // CDF güncellemesi msac durumuna bağlı değil: normalizasyondan önce yapılır (dav1d sırası) ve
    // normalizasyonun dolgusu satır içidir; satır dışı bu çekirdek yaprak işlev kalır.
    if s.allow_update_cdf {
        let count = u32::from(cdf[nsym]);
        let rate = (4 + (count >> 4) + u32::from(nsym > 2)).min(31);
        let sayac = vdupq_n_u16((count + u32::from(count < 32)) as u16);
        let valv = vdupq_n_u16(val as u16);
        let nv = vdupq_n_u16(nsym as u16);
        let mut k = 0;
        while k < N {
            let c = mem::load_u16x8(mem::chunk::<u16, 8>(cdf, k));
            let io = mem::load_u16x8(mem::chunk::<u16, 8>(&SERIT16, k));
            let y = guncelle8(c, io, valv, nv, sayac, -(rate as i16));
            mem::store_u16x8(mem::chunk_mut::<u16, 8>(cdf, k), y);
            k += 8;
        }
    }
    ctx_norm_yaprak(
        s.buf, &mut s.pos, &mut s.dif, &mut s.rng, &mut s.cnt, new_dif, new_rng,
    );
    val
}

#[inline(always)]
pub(super) fn hi_tok_neon(s: &mut MsacContext<'_>, cdf: &mut [u16; 4]) -> usize {
    let mut tok_br = adapt_symbol_fixed::<4, 3>(s, cdf, 3);
    let mut tok = 3 + tok_br;
    if tok_br == 3 {
        tok_br = adapt_symbol_fixed::<4, 3>(s, cdf, 3);
        tok = 6 + tok_br;
        if tok_br == 3 {
            tok_br = adapt_symbol_fixed::<4, 3>(s, cdf, 3);
            tok = 9 + tok_br;
            if tok_br == 3 {
                tok = 12 + adapt_symbol_fixed::<4, 3>(s, cdf, 3);
            }
        }
    }
    tok
}

#[inline(always)]
pub(super) fn bool_adapt_neon(s: &mut MsacContext<'_>, cdf: &mut [u16; 2]) -> u32 {
    let r = s.rng;
    let dif = s.dif;
    let c0 = u32::from(cdf[0]) & 0x7fff;
    let v = (((r >> 8).wrapping_mul(c0 >> 6)) >> 1) + 4;
    let vw = u64::from(v) << 48;
    let ge = dif >= vw;
    let new_dif = if ge { dif.wrapping_sub(vw) } else { dif };
    let new_rng = if ge { r.wrapping_sub(v) } else { v };
    let bit = u32::from(!ge);

    if s.allow_update_cdf {
        let count = u32::from(cdf[1]);
        let rate = (4 + (count >> 4)).min(31);
        let c0_i = c0 as i32;
        // Dalsız: `asagi + bit · (yukari − asagi)`.
        let yukari = c0_i + ((32768 - c0_i) >> rate);
        let asagi = c0_i - (c0_i >> rate);
        cdf[0] = (asagi + (bit as i32) * (yukari - asagi)) as u16;
        cdf[1] = (count + u32::from(count < 32)) as u16;
    }

    ctx_norm_fast(
        s.buf, &mut s.pos, &mut s.dif, &mut s.rng, &mut s.cnt, new_dif, new_rng,
    );
    bit
}

#[inline(always)]
pub(super) fn bool_equi_neon(s: &mut MsacContext<'_>) -> u32 {
    let r = s.rng;
    let dif = s.dif;
    let v = ((r >> 8) << 7) + 4;
    let vw = u64::from(v) << 48;
    let ge = dif >= vw;
    let new_dif = if ge { dif.wrapping_sub(vw) } else { dif };
    let new_rng = if ge { r.wrapping_sub(v) } else { v };
    let bit = u32::from(!ge);

    let d = 0xbfffu32.wrapping_sub(new_rng) >> 14;
    debug_assert_eq!(d, 15 ^ (31 ^ new_rng.leading_zeros()));
    let old_cnt = s.cnt;
    s.dif = new_dif << d;
    s.rng = new_rng << d;
    s.cnt = old_cnt - d as i32;
    if (old_cnt as u32) < d {
        ctx_refill_fast(s.buf, &mut s.pos, &mut s.dif, &mut s.cnt);
    }
    bit
}

#[inline(always)]
pub(super) fn bool_neon(s: &mut MsacContext<'_>, f: u32) -> u32 {
    let f = f & 0x7fff;
    let r = s.rng;
    let dif = s.dif;
    let v = (((r >> 8).wrapping_mul(f >> 6)) >> 1) + 4;
    let vw = u64::from(v) << 48;
    let ge = dif >= vw;
    let new_dif = if ge { dif.wrapping_sub(vw) } else { dif };
    let new_rng = if ge { r.wrapping_sub(v) } else { v };
    let bit = u32::from(!ge);

    ctx_norm_fast(
        s.buf, &mut s.pos, &mut s.dif, &mut s.rng, &mut s.cnt, new_dif, new_rng,
    );
    bit
}
