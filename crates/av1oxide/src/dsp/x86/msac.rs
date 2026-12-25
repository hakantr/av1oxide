//! x86_64 SSE2 MSAC entropi çözücü çekirdekleri (P47 / `F4-MSAC`).
//!
//! Referans: `dav1d` `src/x86/msac.h` + `src/x86/msac.asm` (`99f3354`).
//! Bu modül 7 SSE2 MSAC işlevini (`decode_symbol_adapt4_sse2`,
//! `decode_symbol_adapt8_sse2`, `decode_symbol_adapt16_sse2`,
//! `decode_hi_tok_sse2`, `decode_bool_adapt_sse2`, `decode_bool_equi_sse2`,
//! `decode_bool_sse2`) saf `core::arch::x86_64` SSE2 intrinsics ile gerçekler.
//! P34 modül izolasyonu gereği AVX2 varyantı (`decode_symbol_adapt16_avx2`)
//! ayrı `dsp::x86::msac_avx2` modülündedir (`objdump -d`: bu modülde `0`
//! SSSE3+/VEX/EVEX komutu).

#![allow(unsafe_code)]

use crate::cpu::Sse2Token;
#[cfg(not(feature = "msac-trace"))]
use crate::decode::palet::dalga_gez;
use crate::dsp::x86::mem::{chunk, chunk_mut, load_u16x4, load_u16x8, store_u16x4, store_u16x8};
#[cfg(not(feature = "msac-trace"))]
use crate::entropy::msac::ctx_norm_yerel;
use crate::entropy::msac::{MsacContext, ctx_norm_ctx};
use core::arch::x86_64::{
    __m128i, _mm_add_epi16, _mm_and_si128, _mm_avg_epu16, _mm_cmpeq_epi16, _mm_cvtsi32_si128,
    _mm_cvtsi128_si64, _mm_insert_epi16, _mm_movemask_epi8, _mm_mulhi_epu16, _mm_packs_epi16,
    _mm_set1_epi16, _mm_setzero_si128, _mm_slli_epi16, _mm_sra_epi16, _mm_srli_epi16,
    _mm_sub_epi16, _mm_subs_epu16,
};

/// `n_symbols` (`0..=15`) için `EC_MIN_PROB * (n_symbols - i)` (`i < n_symbols`,
/// `i >= n_symbols` için `0`). `i == n_symbols` şeridinde `min_prob == 0` ve
/// `cdf[n_symbols] <= 32` olduğundan `v[n_symbols] == 0` olur; `c >= 0` her
/// zaman doğru olduğu için `tzcnt` en geç `n_symbols` şeridinde durur.
pub(crate) const MIN_PROB: [[u16; 16]; 16] = {
    let mut t = [[0u16; 16]; 16];
    let mut n = 1usize;
    while n <= 15 {
        let mut i = 0usize;
        while i < n {
            t[n][i] = ((n - i) * 4) as u16;
            i += 1;
        }
        n += 1;
    }
    t
};

/// `n_symbols` (`0..=15`) için aktif CDF olasılık şeritlerinin maskesi
/// (`i < n_symbols ? 0xFFFF : 0x0000`). `cdf[n_symbols]` sayaç hücresinin ve
/// `cdf[n_symbols + 1 ..]` dolgu hücrelerinin vektörel güncellemede
/// kirlenmesini önler (`msac.c` / `coef_oracle` / `msacdump` tam CDF paritesi).
pub(crate) const MASK_LT: [[u16; 16]; 16] = {
    let mut t = [[0u16; 16]; 16];
    let mut n = 1usize;
    while n <= 15 {
        let mut i = 0usize;
        while i < n {
            t[n][i] = 0xFFFF;
            i += 1;
        }
        n += 1;
    }
    t
};

/// `n_symbols` sayaç şeridinde 1, diğer şeritlerde 0.
pub(crate) const ONEHOT: [[u16; 16]; 16] = {
    let mut t = [[0u16; 16]; 16];
    let mut n = 0usize;
    while n <= 15 {
        t[n][n] = 1;
        n += 1;
    }
    t
};

/// 4 şeritli aralık uçları (dalsız): `val == 0` → `(rng, v[0])`, aksi hâlde
/// `(v[val − 1], v[val])`. `w = v ‖ rng` (rng en alt 16 bitte); `val`
/// veriye bağlı ve tahmin edilemez olduğundan dal yerine değişken kaydırma.
/// `val <= 3` iken iki uç da alt 64 bitten çıkar; `u128` kaydırması (`shrd`) gerekmez.
#[inline(always)]
pub(super) fn uv4(v64: u64, rng: u32, val: usize) -> (u32, u32) {
    debug_assert!(rng <= 0xffff && val <= 3);
    let w = (v64 << 16) | u64::from(rng & 0xffff);
    let s = val * 16;
    ((w >> s) as u32 & 0xffff, (v64 >> s) as u32 & 0xffff)
}

/// Sayaç hücresine `count < 32` ise 1 ekler. `birim`, [`ONEHOT`] satırının `v`'ye
/// karşılık gelen dilimidir; o şeritte `delta` maskeli olduğundan `v` eski `count`'u taşır.
#[target_feature(enable = "sse2")]
#[inline]
pub(super) fn sayac_ekle(v: __m128i, birim: __m128i, count: u32) -> __m128i {
    _mm_add_epi16(
        v,
        _mm_and_si128(birim, _mm_set1_epi16(i16::from(count < 32))),
    )
}

/// [`uv4`]'ün 3 sembollü (`v[3] == 0`) biçimi: `w = rng | v0 << 16 | v1 << 32 | v2 << 48`
/// üzerinde tek 64 bit kaydırma. `v[3]` bilerek atılır: sayaç hücresi `<= 32` iken `q == 0`
/// olduğundan sıfırdır; bu değişmez yalnız dahili durumda (ac2d çekirdeği, `hi_tok_regs`)
/// kullanılır — genel API yolları (`adapt4`/`hi_tok`) geçersiz CDF için aralık doğrulamasını
/// [`uv4`] ile korur. `val <= 3`.
#[cfg(not(feature = "msac-trace"))]
#[inline(always)]
pub(super) fn uv3(v64: u64, rng: u32, val: usize) -> (u32, u32) {
    debug_assert!(rng <= 0xffff && val <= 3);
    let w = (v64 << 16) | u64::from(rng & 0xffff);
    let pair = (w >> (val * 16)) as u32;
    (pair & 0xffff, pair >> 16)
}

/// Simge sonu normalizasyonu. `YEREL`: `s` çağıranın yerel kopyasıdır; dolgu değer geçer, kopyanın
/// adresi kaçmaz ve alanları döngü boyunca yazmaçta kalır ([`pal_dalga_sse2`]).
#[inline(always)]
fn norm<const YEREL: bool>(s: &mut MsacContext<'_>, new_dif: u64, new_rng: u32) {
    #[cfg(not(feature = "msac-trace"))]
    if YEREL {
        return ctx_norm_yerel(s, new_dif, new_rng);
    }
    ctx_norm_ctx(s, new_dif, new_rng);
}

#[target_feature(enable = "sse2")]
#[inline]
fn adapt4_sse2<const YEREL: bool>(
    s: &mut MsacContext<'_>,
    cdf: &mut [u16; 4],
    n_symbols: usize,
) -> usize {
    if n_symbols == 0 {
        return 0;
    }
    let nsym = n_symbols.min(3);
    let m0 = load_u16x4(cdf);
    let r_vec = _mm_set1_epi16((s.rng & 0xff00) as i16);
    let c_vec = _mm_set1_epi16((s.dif >> 48) as i16);
    let min_p = load_u16x4(chunk::<u16, 4>(&MIN_PROB[nsym], 0));
    let q = _mm_slli_epi16(_mm_srli_epi16(m0, 6), 7);
    let v = _mm_add_epi16(_mm_mulhi_epu16(q, r_vec), min_p);
    let eq = _mm_cmpeq_epi16(_mm_subs_epu16(v, c_vec), _mm_setzero_si128());
    let mask = _mm_movemask_epi8(eq) as u32;
    let val = ((mask.trailing_zeros() >> 1) as usize).min(nsym);

    let v64 = _mm_cvtsi128_si64(v) as u64;
    let (u_val, v_val) = uv4(v64, s.rng, val);

    let Some((new_dif, new_rng)) = s.symbol_interval(u_val, v_val) else {
        return 0;
    };
    if s.allow_update_cdf {
        let count = u32::from(cdf[nsym]);
        let rate = 4 + (count >> 4) + u32::from(nsym > 2);
        let rate_v = _mm_cvtsi32_si128(rate as i32);
        let ones = _mm_set1_epi16(-1);
        let target = _mm_avg_epu16(ones, eq);
        let diff = _mm_sra_epi16(_mm_sub_epi16(target, m0), rate_v);
        let delta = _mm_sub_epi16(diff, eq);
        let mask_lt = load_u16x4(chunk::<u16, 4>(&MASK_LT[nsym], 0));
        let m0_new = _mm_add_epi16(m0, _mm_and_si128(delta, mask_lt));
        // Sayaç hücresi vektörde birleştirilir: tek saklama (ayrı skaler `u16`
        // saklaması sonraki 8 baytlık yüklemede yazma→yükleme iletimini bozar).
        let birim = load_u16x4(chunk::<u16, 4>(&ONEHOT[nsym], 0));
        let yeni = sayac_ekle(m0_new, birim, count);
        store_u16x4(cdf, yeni);
    }

    norm::<YEREL>(s, new_dif, new_rng);
    val
}

#[target_feature(enable = "sse2")]
#[inline]
fn adapt8_sse2<const YEREL: bool>(
    s: &mut MsacContext<'_>,
    cdf: &mut [u16; 8],
    n_symbols: usize,
) -> usize {
    if n_symbols == 0 {
        return 0;
    }
    let nsym = n_symbols.min(7);
    let m0 = load_u16x8(cdf);
    let r_vec = _mm_set1_epi16((s.rng & 0xff00) as i16);
    let c_vec = _mm_set1_epi16((s.dif >> 48) as i16);
    let min_p = load_u16x8(chunk::<u16, 8>(&MIN_PROB[nsym], 0));
    let q = _mm_slli_epi16(_mm_srli_epi16(m0, 6), 7);
    let v = _mm_add_epi16(_mm_mulhi_epu16(q, r_vec), min_p);
    let eq = _mm_cmpeq_epi16(_mm_subs_epu16(v, c_vec), _mm_setzero_si128());
    let mask = _mm_movemask_epi8(eq) as u32;
    let val = ((mask.trailing_zeros() >> 1) as usize).min(nsym);

    // Dalsız aralık uçları: `a[0] = rng`, `a[1..] = v`.
    let mut v_arr = [0u16; 9];
    store_u16x8(chunk_mut::<u16, 8>(&mut v_arr, 1), v);
    v_arr[0] = s.rng as u16;
    let u_val = u32::from(v_arr[val]);
    let v_val = u32::from(v_arr[val + 1]);

    let Some((new_dif, new_rng)) = s.symbol_interval(u_val, v_val) else {
        return 0;
    };
    if s.allow_update_cdf {
        let count = u32::from(cdf[nsym]);
        let rate = 4 + (count >> 4) + u32::from(nsym > 2);
        let rate_v = _mm_cvtsi32_si128(rate as i32);
        let ones = _mm_set1_epi16(-1);
        let target = _mm_avg_epu16(ones, eq);
        let diff = _mm_sra_epi16(_mm_sub_epi16(target, m0), rate_v);
        let delta = _mm_sub_epi16(diff, eq);
        let mask_lt = load_u16x8(chunk::<u16, 8>(&MASK_LT[nsym], 0));
        let m0_new = _mm_add_epi16(m0, _mm_and_si128(delta, mask_lt));
        let birim = load_u16x8(chunk::<u16, 8>(&ONEHOT[nsym], 0));
        let yeni = sayac_ekle(m0_new, birim, count);
        store_u16x8(cdf, yeni);
    }

    norm::<YEREL>(s, new_dif, new_rng);
    val
}

#[target_feature(enable = "sse2")]
#[inline]
fn adapt16_sse2(s: &mut MsacContext<'_>, cdf: &mut [u16; 16], n_symbols: usize) -> usize {
    if n_symbols == 0 {
        return 0;
    }
    let nsym = n_symbols.min(15);
    let m0 = load_u16x8(chunk::<u16, 8>(cdf, 0));
    let m1 = load_u16x8(chunk::<u16, 8>(cdf, 8));
    let r_vec = _mm_set1_epi16((s.rng & 0xff00) as i16);
    let c_vec = _mm_set1_epi16((s.dif >> 48) as i16);
    let min_p0 = load_u16x8(chunk::<u16, 8>(&MIN_PROB[nsym], 0));
    let min_p1 = load_u16x8(chunk::<u16, 8>(&MIN_PROB[nsym], 8));
    let q0 = _mm_slli_epi16(_mm_srli_epi16(m0, 6), 7);
    let q1 = _mm_slli_epi16(_mm_srli_epi16(m1, 6), 7);
    let v0 = _mm_add_epi16(_mm_mulhi_epu16(q0, r_vec), min_p0);
    let v1 = _mm_add_epi16(_mm_mulhi_epu16(q1, r_vec), min_p1);
    let zero = _mm_setzero_si128();
    let eq0 = _mm_cmpeq_epi16(_mm_subs_epu16(v0, c_vec), zero);
    let eq1 = _mm_cmpeq_epi16(_mm_subs_epu16(v1, c_vec), zero);
    let packed = _mm_packs_epi16(eq0, eq1);
    let mask = _mm_movemask_epi8(packed) as u32;
    let val = (mask.trailing_zeros() as usize).min(nsym);

    // Dalsız aralık uçları: `a[0] = rng`, `a[1..] = v`.
    let mut v_arr = [0u16; 17];
    store_u16x8(chunk_mut::<u16, 8>(&mut v_arr, 1), v0);
    store_u16x8(chunk_mut::<u16, 8>(&mut v_arr, 9), v1);
    v_arr[0] = s.rng as u16;
    let u_val = u32::from(v_arr[val]);
    let v_val = u32::from(v_arr[val + 1]);

    let Some((new_dif, new_rng)) = s.symbol_interval(u_val, v_val) else {
        return 0;
    };
    if s.allow_update_cdf {
        let count = u32::from(cdf[nsym]);
        let rate = 4 + (count >> 4) + u32::from(nsym > 2);
        let rate_v = _mm_cvtsi32_si128(rate as i32);
        let ones = _mm_set1_epi16(-1);
        let target0 = _mm_avg_epu16(ones, eq0);
        let target1 = _mm_avg_epu16(ones, eq1);
        let diff0 = _mm_sra_epi16(_mm_sub_epi16(target0, m0), rate_v);
        let diff1 = _mm_sra_epi16(_mm_sub_epi16(target1, m1), rate_v);
        let delta0 = _mm_sub_epi16(diff0, eq0);
        let delta1 = _mm_sub_epi16(diff1, eq1);
        let mask_lt0 = load_u16x8(chunk::<u16, 8>(&MASK_LT[nsym], 0));
        let mask_lt1 = load_u16x8(chunk::<u16, 8>(&MASK_LT[nsym], 8));
        let m0_new = _mm_add_epi16(m0, _mm_and_si128(delta0, mask_lt0));
        let m1_new = _mm_add_epi16(m1, _mm_and_si128(delta1, mask_lt1));
        let birim0 = load_u16x8(chunk::<u16, 8>(&ONEHOT[nsym], 0));
        let birim1 = load_u16x8(chunk::<u16, 8>(&ONEHOT[nsym], 8));
        let y0 = sayac_ekle(m0_new, birim0, count);
        let y1 = sayac_ekle(m1_new, birim1, count);
        store_u16x8(chunk_mut::<u16, 8>(cdf, 0), y0);
        store_u16x8(chunk_mut::<u16, 8>(cdf, 8), y1);
    }

    ctx_norm_ctx(s, new_dif, new_rng);
    val
}

/// AC döngülerinde satır içi kalmalıdır: çağrı, döngünün vektör sabitlerini her üst simgede
/// yeniden yükletir. SSE2 x86_64 tabanında açık olduğundan zorunlu satır içi her çağıranda geçerlidir.
#[target_feature(enable = "sse2")]
#[inline(always)]
fn hi_tok_sse2(s: &mut MsacContext<'_>, cdf: &mut [u16; 4]) -> usize {
    let mut m0 = load_u16x4(cdf);
    let mut count = u32::from(cdf[3]);
    let min_p = load_u16x4(&[12, 8, 4, 0]);
    let mask_lt = load_u16x4(&[0xFFFF, 0xFFFF, 0xFFFF, 0]);
    let ones = _mm_set1_epi16(-1);
    let zero = _mm_setzero_si128();
    let update = s.allow_update_cdf;
    let mut tok = 0usize;

    let mut round = 0usize;
    while round < 4 {
        let r_vec = _mm_set1_epi16((s.rng & 0xff00) as i16);
        let c_vec = _mm_set1_epi16((s.dif >> 48) as i16);
        let q = _mm_slli_epi16(_mm_srli_epi16(m0, 6), 7);
        let v = _mm_add_epi16(_mm_mulhi_epu16(q, r_vec), min_p);
        let eq = _mm_cmpeq_epi16(_mm_subs_epu16(v, c_vec), zero);
        let mask = _mm_movemask_epi8(eq) as u32;
        let val = ((mask.trailing_zeros() >> 1) as usize).min(3);

        // GPR üzerinden 4×u16 şerit çekimi (store-to-load stall önlemi).
        let v_u64 = _mm_cvtsi128_si64(v) as u64;
        // Dalsız aralık uçları ([`uv4`]): `v_val = v[val]`, `u_val = val ? v[val − 1] : rng`.
        let (u_val, v_val) = uv4(v_u64, s.rng, val);

        let Some((new_dif, new_rng)) = s.symbol_interval(u_val, v_val) else {
            tok = 3 * (round + 1);
            break;
        };
        if update {
            let rate = 5 + (count >> 4);
            let rate_v = _mm_cvtsi32_si128(rate as i32);
            let target = _mm_avg_epu16(ones, eq);
            let diff = _mm_sra_epi16(_mm_sub_epi16(target, m0), rate_v);
            let delta = _mm_sub_epi16(diff, eq);
            m0 = _mm_add_epi16(m0, _mm_and_si128(delta, mask_lt));
            count += u32::from(count < 32);
        }

        ctx_norm_ctx(s, new_dif, new_rng);

        tok = 3 * (round + 1) + val;
        if val < 3 {
            break;
        }
        round += 1;
    }

    if update {
        store_u16x4(cdf, _mm_insert_epi16::<3>(m0, count as i32));
    }
    tok
}

#[inline(always)]
fn bool_adapt_govde(s: &mut MsacContext<'_>, cdf: &mut [u16; 2]) -> u32 {
    let c0 = u32::from(cdf[0]) & 0x7fff;
    let rng = s.rng;
    let v = (((rng >> 8).wrapping_mul(c0 >> 6)) >> 1) + 4;
    let dif = s.dif;
    let vw = u64::from(v) << 48;
    // `dif - vw` borcu = çözülen bit (dav1d `sub; setb; cmovb`): tek karşılaştırma.
    let (dif_vw, borrow) = dif.overflowing_sub(vw);
    let bit = u32::from(borrow);
    let new_rng = if borrow { v } else { rng.wrapping_sub(v) };
    let new_dif = if borrow { dif } else { dif_vw };
    // Güncelleme (dav1d `msac_decode_bool_adapt`): bit yazmaçta, `imul` ile
    // `bit ? c0 − 32769 : c0`; `cdf[0] = c0 − bit − (t >> rate)`.
    if s.allow_update_cdf {
        let count = u32::from(cdf[1]);
        // `count <= 32` olduğundan `rate <= 6`.
        let rate = 4 + (count >> 4);
        let c0_i = c0 as i32;
        let b = bit as i32;
        let t = c0_i.wrapping_add(b.wrapping_mul(-32769));
        cdf[0] = (c0_i - b - (t >> rate)) as u16;
        cdf[1] = (count + u32::from(count < 32)) as u16;
    }
    ctx_norm_ctx(s, new_dif, new_rng);
    bit
}

#[target_feature(enable = "sse2")]
#[inline]
fn bool_equi_sse2(s: &mut MsacContext<'_>) -> u32 {
    let r = s.rng;
    let dif = s.dif;
    let v = ((r >> 8) << 7) + 4;
    let vw = u64::from(v) << 48;
    let ge = dif >= vw;
    let new_dif = if ge { dif.wrapping_sub(vw) } else { dif };
    let new_rng = if ge { r.wrapping_sub(v) } else { v };
    let bit = u32::from(!ge);

    // `msac.asm:422-427`: `16 - clz(new_rng) = (0xbfff - new_rng) >> 14` (`0 < d <= 2`).
    let d = 0xbfffu32.wrapping_sub(new_rng) >> 14;
    debug_assert_eq!(d, 15 ^ (31 ^ new_rng.leading_zeros()));
    let old_cnt = s.cnt;
    s.dif = new_dif << d;
    s.rng = new_rng << d;
    s.cnt = old_cnt - d as i32;
    if (old_cnt as u32) < d {
        crate::entropy::msac::ctx_refill_ctx(s);
    }
    bit
}

#[target_feature(enable = "sse2")]
#[inline]
fn bool_sse2(s: &mut MsacContext<'_>, f: u32) -> u32 {
    let f = f & 0x7fff;
    let r = s.rng;
    let dif = s.dif;
    let v = (((r >> 8).wrapping_mul(f >> 6)) >> 1) + 4;
    let vw = u64::from(v) << 48;
    let ge = dif >= vw;
    let new_dif = if ge { dif.wrapping_sub(vw) } else { dif };
    let new_rng = if ge { r.wrapping_sub(v) } else { v };
    let bit = u32::from(!ge);

    ctx_norm_ctx(s, new_dif, new_rng);
    bit
}

/// `dav1d_msac_decode_symbol_adapt4_sse2` (`x86-msac-0007`: `1 <= n_symbols <= 3`, `cdf.len() >= 4`).
#[inline(always)]
pub fn decode_symbol_adapt4_sse2(
    token: Sse2Token,
    s: &mut MsacContext<'_>,
    cdf: &mut [u16; 4],
    n_symbols: usize,
) -> usize {
    adapt4_giris::<false>(token, s, cdf, n_symbols)
}

/// [`adapt4_sse2`] girişi; `YEREL` için bkz. [`norm`].
#[inline(always)]
fn adapt4_giris<const YEREL: bool>(
    _token: Sse2Token,
    s: &mut MsacContext<'_>,
    cdf: &mut [u16; 4],
    n_symbols: usize,
) -> usize {
    // SAFETY: (1) ISA: `_token` (`Sse2Token`) bu işlemcide SSE2'nin
    // doğrulandığını ve maskeyle kapatılmadığını kanıtlar; `adapt4_sse2`
    // yalnız SSE2 `#[target_feature(enable = "sse2")]` ister.
    // (2) sınır: `cdf` sabit boyutlu `&mut [u16; 4]` dizisidir ve `nsym = n_symbols.min(3) <= 3`
    // ile tüm dizinlemeler `[0..4)` aralığındadır.
    // (3) hizalama/takma ad: yükleme ve saklama `load_u16x4`/`store_u16x4` ile
    // hizasız ve tek `&mut` referans üzerinden yapılır.
    unsafe { adapt4_sse2::<YEREL>(s, cdf, n_symbols) }
}

/// `dav1d_msac_decode_symbol_adapt8_sse2` (`x86-msac-0008`: `1 <= n_symbols <= 7`, `cdf.len() >= 8`).
#[inline(always)]
pub fn decode_symbol_adapt8_sse2(
    token: Sse2Token,
    s: &mut MsacContext<'_>,
    cdf: &mut [u16; 8],
    n_symbols: usize,
) -> usize {
    adapt8_giris::<false>(token, s, cdf, n_symbols)
}

/// [`adapt8_sse2`] girişi; `YEREL` için bkz. [`norm`].
#[inline(always)]
fn adapt8_giris<const YEREL: bool>(
    _token: Sse2Token,
    s: &mut MsacContext<'_>,
    cdf: &mut [u16; 8],
    n_symbols: usize,
) -> usize {
    // SAFETY: (1) ISA: `_token` (`Sse2Token`) bu işlemcide SSE2'nin
    // doğrulandığını kanıtlar; `adapt8_sse2` yalnız SSE2 `#[target_feature]` ister.
    // (2) sınır: `cdf` sabit boyutlu `&mut [u16; 8]` dizisidir ve `nsym = n_symbols.min(7) <= 7`
    // ile tüm dizinlemeler `[0..8)` aralığındadır.
    // (3) hizalama/takma ad: yükleme ve saklama `load_u16x8`/`store_u16x8` ile
    // hizasız ve tek `&mut` referans üzerinden yapılır.
    unsafe { adapt8_sse2::<YEREL>(s, cdf, n_symbols) }
}

/// Palet indekslerinin tek geçişli dalga cephesi çözümü (genel palet, `3 <= pal_sz <= 8`): msac
/// durumu yerel kopyada, döngü boyunca yazmaçta kalır; sonda geri yazılır.
#[cfg(not(feature = "msac-trace"))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn pal_dalga_sse2(
    token: Sse2Token,
    s: &mut MsacContext<'_>,
    cdf: &mut [[u16; 8]],
    pal: &mut [u8],
    pal_sz: usize,
    w: usize,
    h: usize,
    stride: usize,
) {
    let nsym = pal_sz - 1;
    let mut y = s.clone();
    if pal_sz <= 4 {
        dalga_gez(pal, w, h, stride, |c| {
            adapt4_giris::<true>(token, &mut y, chunk_mut::<u16, 4>(&mut cdf[c], 0), nsym)
        });
    } else {
        dalga_gez(pal, w, h, stride, |c| {
            adapt8_giris::<true>(token, &mut y, &mut cdf[c], nsym)
        });
    }
    *s = y;
}

/// `dav1d_msac_decode_symbol_adapt16_sse2` (`x86-msac-0006`: `1 <= n_symbols <= 15`, `cdf.len() >= 16`).
#[inline(always)]
pub fn decode_symbol_adapt16_sse2(
    _token: Sse2Token,
    s: &mut MsacContext<'_>,
    cdf: &mut [u16; 16],
    n_symbols: usize,
) -> usize {
    // SAFETY: (1) ISA: `_token` (`Sse2Token`) bu işlemcide SSE2'nin
    // doğrulandığını kanıtlar; `adapt16_sse2` yalnız SSE2 `#[target_feature]` ister.
    // (2) sınır: `cdf` sabit boyutlu `&mut [u16; 16]` dizisidir ve `nsym = n_symbols.min(15) <= 15`
    // ile tüm dizinlemeler `[0..16)` aralığındadır.
    // (3) hizalama/takma ad: yükleme ve saklama `load_u16x8`/`store_u16x8` ile
    // hizasız ve tek `&mut` referans üzerinden yapılır.
    unsafe { adapt16_sse2(s, cdf, n_symbols) }
}

/// `dav1d_msac_decode_hi_tok_sse2` (`x86-msac-0004`: `cdf.len() >= 4`).
#[inline(always)]
pub fn decode_hi_tok_sse2(_token: Sse2Token, s: &mut MsacContext<'_>, cdf: &mut [u16; 4]) -> usize {
    // SAFETY: (1) ISA: `_token` (`Sse2Token`) bu işlemcide SSE2'nin
    // doğrulandığını kanıtlar; `hi_tok_sse2` yalnız SSE2 `#[target_feature]` ister.
    // (2) sınır: `cdf` sabit boyutlu `&mut [u16; 4]` dizisidir ve tüm erişimler
    // `[0..4)` aralığındadır.
    // (3) hizalama/takma ad: yükleme ve saklama `load_u16x4`/`store_u16x4` ile
    // hizasız ve tek `&mut` referans üzerinden yapılır.
    unsafe { hi_tok_sse2(s, cdf) }
}

/// [`decode_hi_tok_sse2`]'nin tek kopyalı biçimi: seyrek çağıranlar (blok başına en çok bir DC / EOB
/// simgesi) gövdeyi çoğaltmasın.
#[inline(never)]
pub(crate) fn decode_hi_tok_sse2_cagri(
    token: Sse2Token,
    s: &mut MsacContext<'_>,
    cdf: &mut [u16; 4],
) -> usize {
    decode_hi_tok_sse2(token, s, cdf)
}

/// `dav1d_msac_decode_bool_adapt_sse2` (`x86-msac-0001`: `cdf.len() >= 2`).
#[inline(always)]
pub fn decode_bool_adapt_sse2(
    _token: Sse2Token,
    s: &mut MsacContext<'_>,
    cdf: &mut [u16; 2],
) -> u32 {
    bool_adapt_govde(s, cdf)
}

/// Belirteçsiz giriş: gövde SSE komutu içermez (yalnız tamsayı), bu yüzden ISA
/// kanıtı gerekmez; üretim yolu ISA dağıtımı olmadan doğrudan buraya gelir.
#[inline(always)]
pub(crate) fn decode_bool_adapt_taban(s: &mut MsacContext<'_>, cdf: &mut [u16; 2]) -> u32 {
    bool_adapt_govde(s, cdf)
}

/// `dav1d_msac_decode_bool_equi_sse2` (`x86-msac-0002`).
#[inline(always)]
pub fn decode_bool_equi_sse2(_token: Sse2Token, s: &mut MsacContext<'_>) -> u32 {
    // SAFETY: (1) ISA: `_token` (`Sse2Token`) bu işlemcide SSE2'nin
    // doğrulandığını kanıtlar; `bool_equi_sse2` yalnız SSE2 `#[target_feature]` ister.
    // (2) sınır: tampon erişimi `ctx_refill_fast` içinde `pos + 8 <= buf.len()`
    // kontrolüyle sınırlandırılmıştır, tampon dışına okuma yapılmaz.
    // (3) hizalama/takma ad: `&mut MsacContext` tek erişim yoludur.
    unsafe { bool_equi_sse2(s) }
}

/// `dav1d_msac_decode_bool_sse2` (`x86-msac-0003`).
#[inline(always)]
pub fn decode_bool_sse2(_token: Sse2Token, s: &mut MsacContext<'_>, f: u32) -> u32 {
    // SAFETY: (1) ISA: `_token` (`Sse2Token`) bu işlemcide SSE2'nin
    // doğrulandığını kanıtlar; `bool_sse2` yalnız SSE2 `#[target_feature]` ister.
    // (2) sınır: tampon erişimi `ctx_norm_fast` / `ctx_refill_fast` içinde
    // `pos + 8 <= buf.len()` kontrolüyle sınırlandırılmıştır.
    // (3) hizalama/takma ad: `&mut MsacContext` tek erişim yoludur.
    unsafe { bool_sse2(s, f) }
}

#[cfg(test)]
mod tests {
    use super::uv4;

    fn sonraki(d: &mut u64) -> u64 {
        *d ^= *d << 13;
        *d ^= *d >> 7;
        *d ^= *d << 17;
        *d
    }

    #[test]
    fn uv4_u128_kaydirmasiyla_birebir() {
        let mut d = 0x5eed_0004_u64;
        for i in 0..4096u32 {
            // Üst bitleri dolu uçlar: `v[3]` ve `rng` bit 15 seçimde korunmalı.
            let v64 = sonraki(&mut d) | if i & 1 == 0 { 0x8000_8000_8000_8000 } else { 0 };
            let rng = if i & 2 == 0 {
                0xffff
            } else {
                sonraki(&mut d) as u32 & 0xffff
            };
            let w = (u128::from(v64) << 16) | u128::from(rng);
            for val in 0..=3usize {
                let pair = (w >> (val * 16)) as u32;
                assert_eq!(
                    uv4(v64, rng, val),
                    (pair & 0xffff, pair >> 16),
                    "v64={v64:016x} rng={rng:04x} val={val}"
                );
            }
        }
    }
}
