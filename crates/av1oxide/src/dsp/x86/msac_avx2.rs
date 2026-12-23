//! x86_64 AVX2+BMI1+BMI2 MSAC entropi çözücü çekirdekleri (P47 / `F4-MSAC`, 5.D.1).
//!
//! Referans: `dav1d` `src/x86/msac.h` + `src/x86/msac.asm` (`99f3354`).
//! `Avx2Token`, `CPUID 7 EBX` üzerinden `AVX2 + BMI1 + BMI2` (ve `OSXSAVE/XCR0`)
//! yetkisini birlikte kanıtlar (`cpu/x86.rs:LEAF7_EBX_AVX2`). Bu modül
//! `adapt4/8/16`, `hi_tok` ve birleşik 2B AC/dequant çekirdeklerini
//! 3-operand VEX + BMI1 (`tzcnt`) + BMI2 (`shlx`/`shrx`) kod üretimiyle
//! gerçekler (`objdump -d`: bu modülde `0` EVEX komutu).

#![allow(unsafe_code)]

use crate::cpu::Avx2Token;
#[cfg(not(feature = "msac-trace"))]
use crate::dsp::x86::mem::store_u8x32;
use crate::dsp::x86::mem::{
    chunk, chunk_mut, load_u16x4, load_u16x8, load_u16x16, store_u16x4, store_u16x8, store_u16x16,
};
#[cfg(not(feature = "msac-trace"))]
use crate::dsp::x86::msac::uv3;
use crate::dsp::x86::msac::{MASK_LT, MIN_PROB, ONEHOT, sayac_ekle, uv4};
#[cfg(not(feature = "msac-trace"))]
use crate::entropy::msac::ctx_refill_val;
use crate::entropy::msac::{MsacContext, ctx_norm_ctx};
#[cfg(not(feature = "msac-trace"))]
use core::arch::x86_64::{__m128i, _mm256_setzero_si256};
use core::arch::x86_64::{
    _mm_add_epi16, _mm_and_si128, _mm_avg_epu16, _mm_cmpeq_epi16, _mm_cvtsi32_si128,
    _mm_cvtsi128_si64, _mm_insert_epi16, _mm_max_epu16, _mm_movemask_epi8, _mm_mulhi_epu16,
    _mm_set1_epi16, _mm_slli_epi16, _mm_sra_epi16, _mm_srli_epi16, _mm_sub_epi16, _mm256_add_epi16,
    _mm256_and_si256, _mm256_avg_epu16, _mm256_cmpeq_epi16, _mm256_max_epu16, _mm256_movemask_epi8,
    _mm256_mulhi_epu16, _mm256_set1_epi16, _mm256_slli_epi16, _mm256_sra_epi16, _mm256_srli_epi16,
    _mm256_sub_epi16,
};

/// `tests/msac_x86.rs` için: `decode_ac_2d_avx2`'nin beklediği rc-dizinli bağlam tablosunu
/// 5x5 ofset tablosundan kurar.
#[doc(hidden)]
pub use crate::tables::decode::lo_ctx_rc_tablosu;

#[target_feature(enable = "avx2,bmi1,bmi2")]
#[inline]
fn adapt4_avx2(s: &mut MsacContext<'_>, cdf: &mut [u16; 4], n_symbols: usize) -> usize {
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
    let eq = _mm_cmpeq_epi16(_mm_max_epu16(v, c_vec), c_vec);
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
        let birim = load_u16x4(chunk::<u16, 4>(&ONEHOT[nsym], 0));
        let yeni = sayac_ekle(m0_new, birim, count);
        store_u16x4(cdf, yeni);
    }

    ctx_norm_ctx(s, new_dif, new_rng);
    val
}

#[target_feature(enable = "avx2,bmi1,bmi2")]
#[inline]
fn adapt8_avx2(s: &mut MsacContext<'_>, cdf: &mut [u16; 8], n_symbols: usize) -> usize {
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
    let eq = _mm_cmpeq_epi16(_mm_max_epu16(v, c_vec), c_vec);
    let mask = _mm_movemask_epi8(eq) as u32;
    let val = ((mask.trailing_zeros() >> 1) as usize).min(nsym);

    // Dalsız aralık uçları: `a[0] = rng`, `a[1..] = v`; `u = a[val]`, `v = a[val + 1]`.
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

    ctx_norm_ctx(s, new_dif, new_rng);
    val
}

#[target_feature(enable = "avx2,bmi1,bmi2")]
#[inline]
fn adapt16_avx2(s: &mut MsacContext<'_>, cdf: &mut [u16; 16], n_symbols: usize) -> usize {
    if n_symbols == 0 {
        return 0;
    }
    let nsym = n_symbols.min(15);
    let m0 = load_u16x16(cdf);
    let r_vec = _mm256_set1_epi16((s.rng & 0xff00) as i16);
    let c_vec = _mm256_set1_epi16((s.dif >> 48) as i16);
    let min_p = load_u16x16(&MIN_PROB[nsym]);
    let q = _mm256_slli_epi16(_mm256_srli_epi16(m0, 6), 7);
    let v = _mm256_add_epi16(_mm256_mulhi_epu16(q, r_vec), min_p);
    let eq = _mm256_cmpeq_epi16(_mm256_max_epu16(v, c_vec), c_vec);
    let mask = _mm256_movemask_epi8(eq) as u32;
    let val = ((mask.trailing_zeros() >> 1) as usize).min(nsym);

    // Dalsız aralık uçları: `a[0] = rng`, `a[1..] = v`; `u = a[val]`, `v = a[val + 1]`.
    let mut v_arr = [0u16; 17];
    store_u16x16(chunk_mut::<u16, 16>(&mut v_arr, 1), v);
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
        let ones = _mm256_set1_epi16(-1);
        let target = _mm256_avg_epu16(ones, eq);
        let diff = _mm256_sra_epi16(_mm256_sub_epi16(target, m0), rate_v);
        let delta = _mm256_sub_epi16(diff, eq);
        let mask_lt = load_u16x16(&MASK_LT[nsym]);
        let m0_new = _mm256_add_epi16(m0, _mm256_and_si256(delta, mask_lt));
        let birim = load_u16x16(&ONEHOT[nsym]);
        let artis = _mm256_and_si256(birim, _mm256_set1_epi16(i16::from(count < 32)));
        let yeni = _mm256_add_epi16(m0_new, artis);
        store_u16x16(cdf, yeni);
    }

    ctx_norm_ctx(s, new_dif, new_rng);
    val
}

#[target_feature(enable = "avx2,bmi1,bmi2")]
#[inline]
fn hi_tok_avx2(s: &mut MsacContext<'_>, cdf: &mut [u16; 4]) -> usize {
    let mut m0 = load_u16x4(cdf);
    let mut count = u32::from(cdf[3]);
    let min_p = load_u16x4(&[12, 8, 4, 0]);
    let mask_lt = load_u16x4(&[0xFFFF, 0xFFFF, 0xFFFF, 0]);
    let ones = _mm_set1_epi16(-1);
    let update = s.allow_update_cdf;
    let mut tok = 0usize;

    let mut round = 0usize;
    while round < 4 {
        let r_vec = _mm_set1_epi16((s.rng & 0xff00) as i16);
        let c_vec = _mm_set1_epi16((s.dif >> 48) as i16);
        let q = _mm_slli_epi16(_mm_srli_epi16(m0, 6), 7);
        let v = _mm_add_epi16(_mm_mulhi_epu16(q, r_vec), min_p);
        let eq = _mm_cmpeq_epi16(_mm_max_epu16(v, c_vec), c_vec);
        let mask = _mm_movemask_epi8(eq) as u32;
        let val = ((mask.trailing_zeros() >> 1) as usize).min(3);

        let v64 = _mm_cvtsi128_si64(v) as u64;
        let (u_val, v_val) = uv4(v64, s.rng, val);

        let Some((new_dif, new_rng)) = s.symbol_interval(u_val, v_val) else {
            tok = 3 * (round + 1);
            break;
        };
        ctx_norm_ctx(s, new_dif, new_rng);

        if update {
            let rate = 5 + (count >> 4);
            let rate_v = _mm_cvtsi32_si128(rate as i32);
            let target = _mm_avg_epu16(ones, eq);
            let diff = _mm_sra_epi16(_mm_sub_epi16(target, m0), rate_v);
            let delta = _mm_sub_epi16(diff, eq);
            m0 = _mm_add_epi16(m0, _mm_and_si128(delta, mask_lt));
            count += u32::from(count < 32);
        }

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

/// Yazmaçta tutulan msac durumu (`MsacContext`'in `pos/dif/rng/cnt` alanları) ve
/// sabit `n_symbols` için hazır vektörler: palet sıkı döngüleri bunu kopyalayıp
/// simge simge ilerletir, sonda geri yazar.
#[cfg(not(feature = "msac-trace"))]
struct AdaptYazmac<'b> {
    buf: &'b [u8],
    pos: usize,
    dif: u64,
    rng: u32,
    cnt: i32,
    update: bool,
    nsym: usize,
    rate_taban: u32,
    min_p: __m128i,
    mask_lt: __m128i,
    birim: __m128i,
}

#[cfg(not(feature = "msac-trace"))]
impl<'b> AdaptYazmac<'b> {
    #[target_feature(enable = "avx2,bmi1,bmi2")]
    #[inline]
    fn yeni(s: &MsacContext<'b>, nsym: usize) -> Self {
        Self {
            buf: s.buf,
            pos: s.pos,
            dif: s.dif,
            rng: s.rng,
            cnt: s.cnt,
            update: s.allow_update_cdf,
            nsym,
            rate_taban: 4 + u32::from(nsym > 2),
            min_p: load_u16x8(chunk::<u16, 8>(&MIN_PROB[nsym], 0)),
            mask_lt: load_u16x8(chunk::<u16, 8>(&MASK_LT[nsym], 0)),
            birim: load_u16x8(chunk::<u16, 8>(&ONEHOT[nsym], 0)),
        }
    }

    fn geri_yaz(&self, s: &mut MsacContext<'_>) {
        s.pos = self.pos;
        s.dif = self.dif;
        s.rng = self.rng;
        s.cnt = self.cnt;
    }

    /// Tek simge: `N8 = false` [`adapt4_avx2`], `N8 = true` [`adapt8_avx2`] ile
    /// birebir (aralık denetimi ve CDF güncellemesi dahil); CDF satırı
    /// `cells[at..at + 8]`.
    #[target_feature(enable = "avx2,bmi1,bmi2")]
    #[inline]
    fn simge<const N8: bool>(&mut self, cells: &mut [u16], at: usize) -> usize {
        let nsym = self.nsym;
        let m0 = if N8 {
            load_u16x8(chunk::<u16, 8>(cells, at))
        } else {
            load_u16x4(chunk::<u16, 4>(cells, at))
        };
        let rng = self.rng;
        let dif = self.dif;
        let r_vec = _mm_set1_epi16((rng & 0xff00) as i16);
        let c_vec = _mm_set1_epi16((dif >> 48) as i16);
        let q = _mm_slli_epi16(_mm_srli_epi16(m0, 6), 7);
        let v = _mm_add_epi16(_mm_mulhi_epu16(q, r_vec), self.min_p);
        let eq = _mm_cmpeq_epi16(_mm_max_epu16(v, c_vec), c_vec);
        let mask = _mm_movemask_epi8(eq) as u32;
        let val = ((mask.trailing_zeros() >> 1) as usize).min(nsym);
        let (u_val, v_val) = if N8 {
            let mut v_arr = [0u16; 9];
            store_u16x8(chunk_mut::<u16, 8>(&mut v_arr, 1), v);
            v_arr[0] = rng as u16;
            (u32::from(v_arr[val]), u32::from(v_arr[val + 1]))
        } else {
            uv4(_mm_cvtsi128_si64(v) as u64, rng, val)
        };
        // `MsacContext::symbol_interval` + `ctx_norm_ctx` (yazmaçta).
        let new_dif = dif.wrapping_sub(u64::from(v_val) << 48);
        let range = u_val.wrapping_sub(v_val);
        if !(range <= rng && (new_dif >> 48) < u64::from(range)) {
            return 0;
        }
        let d = 15 ^ (31 ^ range.leading_zeros());
        let old_cnt = self.cnt;
        self.dif = new_dif << d;
        self.rng = range << d;
        self.cnt = old_cnt - d as i32;
        if (old_cnt as u32) < d {
            (self.pos, self.dif, self.cnt) = ctx_refill_val(self.buf, self.pos, self.dif, self.cnt);
        }
        if self.update {
            let count = u32::from(cells[at + nsym]);
            let rate = self.rate_taban + (count >> 4);
            let rate_v = _mm_cvtsi32_si128(rate as i32);
            let target = _mm_avg_epu16(_mm_set1_epi16(-1), eq);
            let diff = _mm_sra_epi16(_mm_sub_epi16(target, m0), rate_v);
            let delta = _mm_sub_epi16(diff, eq);
            let m0_new = _mm_add_epi16(m0, _mm_and_si128(delta, self.mask_lt));
            let yeni = sayac_ekle(m0_new, self.birim, count);
            if N8 {
                store_u16x8(chunk_mut::<u16, 8>(cells, at), yeni);
            } else {
                store_u16x4(chunk_mut::<u16, 4>(cells, at), yeni);
            }
        }
        val
    }
}

/// Palet indekslerinin tek geçişli dalga cephesi çözümü (genel palet,
/// `3 <= pal_sz <= 8`): her konumda `konum` bağlamı ve renk çözüm verisini
/// verir, simge yazmaçtaki msac durumuyla çözülür ve `coz` ile bulunan renk
/// `pal_tmp`'ye yazılır (`read_pal_indices`'in genel dalı ile birebir).
#[cfg(not(feature = "msac-trace"))]
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx2,bmi1,bmi2")]
fn pal_dalga_avx2_core<const N8: bool, R, K, C>(
    s: &mut MsacContext<'_>,
    cells: &mut [u16],
    cdf_taban: usize,
    pal_tmp: &mut [u8],
    pal_sz: usize,
    w4: usize,
    h4: usize,
    stride: usize,
    konum: K,
    coz: C,
) where
    R: Copy,
    K: Fn(&[u8], usize, usize, bool, bool) -> (u8, R),
    C: Fn(R, usize) -> u8,
{
    let nsym = if N8 {
        (pal_sz - 1).min(7)
    } else {
        (pal_sz - 1).min(3)
    };
    let mut y = AdaptYazmac::yeni(s, nsym);
    for i in 1..4 * (w4 + h4) - 1 {
        let first = i.min(w4 * 4 - 1);
        let last = i.saturating_sub(h4 * 4 - 1);
        let mut have_top = i > first;
        let mut base = first + (i - first) * stride;
        let mut j = first;
        loop {
            let (c, r) = konum(pal_tmp, base, stride, j > 0, have_top);
            let val = y.simge::<N8>(cells, cdf_taban + usize::from(c) * 8);
            pal_tmp[base] = coz(r, val);
            if j == last {
                break;
            }
            j -= 1;
            have_top = true;
            base = base + stride - 1;
        }
    }
    y.geri_yaz(s);
}

/// [`pal_dalga_avx2_core`] girişi (AVX2+BMI1+BMI2): `pal_sz <= 4` için
/// 4 şeritli, aksi hâlde 8 şeritli gövde.
#[cfg(not(feature = "msac-trace"))]
#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub fn pal_dalga_avx2<R, K, C>(
    _token: Avx2Token,
    s: &mut MsacContext<'_>,
    cells: &mut [u16],
    cdf_taban: usize,
    pal_tmp: &mut [u8],
    pal_sz: usize,
    w4: usize,
    h4: usize,
    stride: usize,
    konum: K,
    coz: C,
) where
    R: Copy,
    K: Fn(&[u8], usize, usize, bool, bool) -> (u8, R),
    C: Fn(R, usize) -> u8,
{
    // SAFETY: (1) ISA: `_token` (`Avx2Token`) `AVX2 + BMI1 + BMI2` yetkisinin
    // CPUID ve XCR0 üzerinden doğrulandığını kanıtlar; çekirdek yalnız
    // `avx2,bmi1,bmi2` ister.
    // (2) sınır: CDF satırları `chunk`/`chunk_mut`, palet tamponu ve bit akışı
    // sınır denetimli dilim erişimiyle okunur/yazılır; dizinleme taşamaz.
    // (3) hizalama/takma ad: yükleme/saklama hizasız `load_u16x4/8` ve
    // `store_u16x4/8` yardımcılarıyla, ayrık `&mut` referanslar üzerinden yapılır.
    unsafe {
        if pal_sz <= 4 {
            pal_dalga_avx2_core::<false, R, K, C>(
                s, cells, cdf_taban, pal_tmp, pal_sz, w4, h4, stride, konum, coz,
            );
        } else {
            pal_dalga_avx2_core::<true, R, K, C>(
                s, cells, cdf_taban, pal_tmp, pal_sz, w4, h4, stride, konum, coz,
            );
        }
    }
}

/// `dav1d_msac_decode_symbol_adapt4` (AVX2+BMI1+BMI2, `1 <= n_symbols <= 3`, `cdf.len() >= 4`).
#[inline(always)]
pub fn decode_symbol_adapt4_avx2(
    _token: Avx2Token,
    s: &mut MsacContext<'_>,
    cdf: &mut [u16; 4],
    n_symbols: usize,
) -> usize {
    // SAFETY: (1) ISA: `_token` (`Avx2Token`) `AVX2 + BMI1 + BMI2` yetkisinin
    // CPUID ve XCR0 üzerinden doğrulandığını kanıtlar; `adapt4_avx2` yalnız
    // `avx2,bmi1,bmi2` ister.
    // (2) sınır: `cdf` sabit boyutlu `&mut [u16; 4]` dizisidir ve `nsym = n_symbols.min(3) <= 3`
    // ile tüm dizinlemeler `[0..4)` aralığındadır.
    // (3) hizalama/takma ad: yükleme/saklama `load_u16x4`/`store_u16x4` ile
    // hizasız ve tek `&mut` referans üzerinden yapılır.
    unsafe { adapt4_avx2(s, cdf, n_symbols) }
}

/// `dav1d_msac_decode_symbol_adapt8` (AVX2+BMI1+BMI2, `1 <= n_symbols <= 7`, `cdf.len() >= 8`).
#[inline(always)]
pub fn decode_symbol_adapt8_avx2(
    _token: Avx2Token,
    s: &mut MsacContext<'_>,
    cdf: &mut [u16; 8],
    n_symbols: usize,
) -> usize {
    // SAFETY: (1) ISA: `_token` (`Avx2Token`) `AVX2 + BMI1 + BMI2` yetkisini
    // kanıtlar; `adapt8_avx2` yalnız `avx2,bmi1,bmi2` ister.
    // (2) sınır: `cdf` sabit boyutlu `&mut [u16; 8]` dizisidir ve `nsym = n_symbols.min(7) <= 7`
    // ile tüm dizinlemeler `[0..8)` aralığındadır.
    // (3) hizalama/takma ad: yükleme/saklama `load_u16x8`/`store_u16x8` ile
    // hizasız ve tek `&mut` referans üzerinden yapılır.
    unsafe { adapt8_avx2(s, cdf, n_symbols) }
}

/// `dav1d_msac_decode_symbol_adapt16_avx2` (`x86-msac-0005`: `1 <= n_symbols <= 15`, `cdf.len() >= 16`).
#[inline(always)]
pub fn decode_symbol_adapt16_avx2(
    _token: Avx2Token,
    s: &mut MsacContext<'_>,
    cdf: &mut [u16; 16],
    n_symbols: usize,
) -> usize {
    // SAFETY: (1) ISA: `_token` (`Avx2Token`) `AVX2 + BMI1 + BMI2` yetkisini
    // kanıtlar; `adapt16_avx2` yalnız `avx2,bmi1,bmi2` ister.
    // (2) sınır: `cdf` sabit boyutlu `&mut [u16; 16]` dizisidir ve `nsym = n_symbols.min(15) <= 15`
    // ile tüm dizinlemeler `[0..16)` aralığındadır.
    // (3) hizalama/takma ad: yükleme ve saklama `load_u16x16`/`store_u16x16` ile
    // hizasız ve tek `&mut` referans üzerinden yapılır.
    unsafe { adapt16_avx2(s, cdf, n_symbols) }
}

/// `dav1d_msac_decode_hi_tok` (AVX2+BMI1+BMI2, `cdf.len() >= 4`).
#[inline(always)]
pub fn decode_hi_tok_avx2(_token: Avx2Token, s: &mut MsacContext<'_>, cdf: &mut [u16; 4]) -> usize {
    // SAFETY: (1) ISA: `_token` (`Avx2Token`) `AVX2 + BMI1 + BMI2` yetkisini
    // kanıtlar; `hi_tok_avx2` yalnız `avx2,bmi1,bmi2` ister.
    // (2) sınır: `cdf` sabit boyutlu `&mut [u16; 4]` dizisidir ve tüm erişimler
    // `[0..4)` aralığındadır.
    // (3) hizalama/takma ad: yükleme/saklama `load_u16x4`/`store_u16x4` ile
    // hizasız ve tek `&mut` referans üzerinden yapılır.
    unsafe { hi_tok_avx2(s, cdf) }
}

/// `levels[..n32 * 32]` bölgesini 256-bit saklamalarla sıfırlar (`1 <= n32 <= 36`).
///
/// Bir sayma döngüsü LLVM'in döngü kalıbı tanımasıyla `memset` kütüphane
/// çağrısına dönüşüyordu (ccvb'de çözüm başına ~20 bin çağrı). Burada uzunluk
/// sınıfına göre uçları örtüşen sabit sayıda düz saklama yapılır: `H` saklama
/// baştan ve `H` saklama sondan (`n32 <= 2 * H`), araya kalan bölge örtüşmeyle
/// kapanır.
#[cfg(not(feature = "msac-trace"))]
#[target_feature(enable = "avx2")]
#[inline]
fn levels_temizle_avx2(levels: &mut [u8; 32 * 34 + 64], n32: usize) {
    #[target_feature(enable = "avx2")]
    #[inline]
    fn uclu<const H: usize>(levels: &mut [u8; 32 * 34 + 64], n: usize) {
        let z = _mm256_setzero_si256();
        for i in 0..H {
            store_u8x32(chunk_mut::<u8, 32>(levels, i * 32), z);
            store_u8x32(chunk_mut::<u8, 32>(levels, n - 32 * (i + 1)), z);
        }
    }
    let n = n32 * 32;
    match n32 {
        0 => {}
        1..=2 => uclu::<1>(levels, n),
        3..=4 => uclu::<2>(levels, n),
        5..=8 => uclu::<4>(levels, n),
        9..=16 => uclu::<8>(levels, n),
        17..=32 => uclu::<16>(levels, n),
        _ => uclu::<18>(levels, n),
    }
}

/// 2B AC katsayı döngüsü + `eob` + `dc_tok` çözümü (AVX2+BMI1+BMI2 birleşik çekirdek).
///
/// `MsacContext` alanları (`dif`, `rng`, `cnt`, `pos`) döngü boyunca yerel
/// yazmaçlarda tutulur; `n_symbols == 3` ve `UPDATE` derleme zamanında sabittir.
#[cfg(not(feature = "msac-trace"))]
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx2,bmi1,bmi2")]
fn decode_ac_2d_avx2_core<const SLH: usize, const UPDATE: bool>(
    s: &mut MsacContext<'_>,
    lo_cdf: &mut [[u16; 4]; 41],
    hi_cdf: &mut [[u16; 4]; 21],
    levels: &mut [u8; 32 * 34 + 64],
    cf: &mut [i32; 1024],
    scan: &[u16],
    lo_ctx_rc: &[u8; 1024],
    slw: usize,
    eob_idx: usize,
    eob_tok: usize,
) -> (usize, usize) {
    let shift = SLH + 2;
    let stride = 4usize << SLH;
    let mask = stride - 1;
    let scan = &scan[..=eob_idx];

    // `levels` temizleme: `memset` çağrısı yerine 256-bit AVX2 sıfırlama.
    // `clear_bytes <= 32 * 34 = 1088 <= 1152 = 36 * 32`.
    let clear_bytes = stride * ((4usize << slw) + 2);
    levels_temizle_avx2(levels, ((clear_bytes + 31) >> 5).min(36));

    let buf = s.buf;
    let mut pos = s.pos;
    let mut dif = s.dif;
    let mut rng = s.rng;
    let mut cnt = s.cnt;

    let min_p = load_u16x4(&[12, 8, 4, 0]);
    let mask_lt = load_u16x4(&[0xFFFF, 0xFFFF, 0xFFFF, 0]);
    let ones = _mm_set1_epi16(-1);

    let mut rc = usize::from(scan[eob_idx]) & 0x3ff;
    let x0 = rc >> shift;
    let y0 = rc & mask;
    let mut tok = eob_tok + 1;
    let mut level_tok = tok * 0x41;
    if eob_tok == 2 {
        let hi_ctx = if x0 | y0 > 1 { 14 } else { 7 };
        tok = hi_tok_regs::<UPDATE>(
            buf,
            &mut pos,
            &mut dif,
            &mut rng,
            &mut cnt,
            &mut hi_cdf[hi_ctx],
            min_p,
            mask_lt,
            ones,
        );
        level_tok = tok + (3 << 6);
    }
    cf[rc] = (tok << 11) as i32;
    levels[rc] = level_tok as u8;

    for &scan_rc in scan[1..eob_idx].iter().rev() {
        let rc_i = usize::from(scan_rc) & 0x3ff;
        let x = rc_i >> shift;
        let y = rc_i & mask;

        let mut mag = u32::from(levels[rc_i + 1])
            + u32::from(levels[rc_i + stride])
            + u32::from(levels[rc_i + stride + 1]);
        let hi_mag = mag;
        mag += u32::from(levels[rc_i + 2]) + u32::from(levels[rc_i + 2 * stride]);
        let offset = usize::from(lo_ctx_rc[rc_i]);
        let add = (((mag + 64) >> 7) as usize).min(4);
        let lo_ctx = offset + add;

        let cdf = &mut lo_cdf[lo_ctx];
        let m0 = load_u16x4(cdf);
        let r_vec = _mm_set1_epi16((rng & 0xff00) as i16);
        let c_vec = _mm_set1_epi16((dif >> 48) as i16);
        let q = _mm_slli_epi16(_mm_srli_epi16(m0, 6), 7);
        let v = _mm_add_epi16(_mm_mulhi_epu16(q, r_vec), min_p);
        let eq = _mm_cmpeq_epi16(_mm_max_epu16(v, c_vec), c_vec);
        let mask_b = _mm_movemask_epi8(eq) as u32;
        let val = ((mask_b | 0xc0).trailing_zeros() >> 1) as usize;

        let v64 = _mm_cvtsi128_si64(v) as u64;
        let (u_val, v_val) = uv3(v64, rng, val);

        let new_dif = dif.wrapping_sub(u64::from(v_val) << 48);
        let new_rng = u_val.wrapping_sub(v_val);
        let d = 15 ^ (31 ^ new_rng.leading_zeros());
        let old_cnt = cnt;
        dif = new_dif << d;
        rng = new_rng << d;
        cnt = old_cnt - d as i32;
        if (old_cnt as u32) < d {
            (pos, dif, cnt) = ctx_refill_val(buf, pos, dif, cnt);
        }

        if UPDATE {
            let count = u32::from(cdf[3]);
            let rate = 5 + (count >> 4);
            let rate_v = _mm_cvtsi32_si128(rate as i32);
            let target = _mm_avg_epu16(ones, eq);
            let diff = _mm_sra_epi16(_mm_sub_epi16(target, m0), rate_v);
            let delta = _mm_sub_epi16(diff, eq);
            let m0_new = _mm_add_epi16(m0, _mm_and_si128(delta, mask_lt));
            store_u16x4(
                cdf,
                _mm_insert_epi16::<3>(m0_new, (count + u32::from(count < 32)) as i32),
            );
        }

        if val == 3 {
            let mag = hi_mag & 63;
            let base_ctx = if (x | y) > 1 { 14 } else { 7 };
            let hi_add = (if mag > 12 { 6 } else { (mag + 1) >> 1 }) as usize;
            let hi_ctx = base_ctx + hi_add;
            let htok = hi_tok_regs::<UPDATE>(
                buf,
                &mut pos,
                &mut dif,
                &mut rng,
                &mut cnt,
                &mut hi_cdf[hi_ctx],
                min_p,
                mask_lt,
                ones,
            );
            levels[rc_i] = (htok + (3 << 6)) as u8;
            cf[rc_i] = ((htok << 11) | rc) as i32;
            rc = rc_i;
        } else {
            let t = (val as u32) * 0x17ff41;
            levels[rc_i] = t as u8;
            let v_cf = (t >> 9) & (rc as u32).wrapping_add(!0x7ffu32);
            if val != 0 {
                rc = rc_i;
            }
            cf[rc_i] = v_cf as i32;
        }
    }

    // `dc_tok` (`dc_ctx == 0` 2B sınıfında) + `dc_hi_tok` sıcak yazmaçlarla.
    let dc_cdf = &mut lo_cdf[0];
    let m0 = load_u16x4(dc_cdf);
    let r_vec = _mm_set1_epi16((rng & 0xff00) as i16);
    let c_vec = _mm_set1_epi16((dif >> 48) as i16);
    let q = _mm_slli_epi16(_mm_srli_epi16(m0, 6), 7);
    let v = _mm_add_epi16(_mm_mulhi_epu16(q, r_vec), min_p);
    let eq = _mm_cmpeq_epi16(_mm_max_epu16(v, c_vec), c_vec);
    let mask_b = _mm_movemask_epi8(eq) as u32;
    let mut dc_tok = ((mask_b | 0xc0).trailing_zeros() >> 1) as usize;

    let v64 = _mm_cvtsi128_si64(v) as u64;
    let (u_val, v_val) = uv3(v64, rng, dc_tok);
    let new_dif = dif.wrapping_sub(u64::from(v_val) << 48);
    let new_rng = u_val.wrapping_sub(v_val);
    let d = 15 ^ (31 ^ new_rng.leading_zeros());
    let old_cnt = cnt;
    dif = new_dif << d;
    rng = new_rng << d;
    cnt = old_cnt - d as i32;
    if (old_cnt as u32) < d {
        (pos, dif, cnt) = ctx_refill_val(buf, pos, dif, cnt);
    }
    if UPDATE {
        let count = u32::from(dc_cdf[3]);
        let rate = 5 + (count >> 4);
        let rate_v = _mm_cvtsi32_si128(rate as i32);
        let target = _mm_avg_epu16(ones, eq);
        let diff = _mm_sra_epi16(_mm_sub_epi16(target, m0), rate_v);
        let delta = _mm_sub_epi16(diff, eq);
        let m0_new = _mm_add_epi16(m0, _mm_and_si128(delta, mask_lt));
        store_u16x4(
            dc_cdf,
            _mm_insert_epi16::<3>(m0_new, (count + u32::from(count < 32)) as i32),
        );
    }
    if dc_tok == 3 {
        let mag =
            (u32::from(levels[1]) + u32::from(levels[stride]) + u32::from(levels[stride + 1])) & 63;
        let hi_ctx = if mag > 12 { 6 } else { (mag as usize + 1) >> 1 };
        dc_tok = hi_tok_regs::<UPDATE>(
            buf,
            &mut pos,
            &mut dif,
            &mut rng,
            &mut cnt,
            &mut hi_cdf[hi_ctx],
            min_p,
            mask_lt,
            ones,
        );
    }

    s.pos = pos;
    s.dif = dif;
    s.rng = rng;
    s.cnt = cnt;
    (rc, dc_tok)
}

#[cfg(not(feature = "msac-trace"))]
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx2,bmi1,bmi2")]
#[inline]
fn hi_tok_regs<const UPDATE: bool>(
    buf: &[u8],
    pos: &mut usize,
    dif: &mut u64,
    rng: &mut u32,
    cnt: &mut i32,
    cdf: &mut [u16; 4],
    min_p: core::arch::x86_64::__m128i,
    mask_lt: core::arch::x86_64::__m128i,
    ones: core::arch::x86_64::__m128i,
) -> usize {
    let mut m0 = load_u16x4(cdf);
    let mut count = u32::from(cdf[3]);
    let mut tok = 0usize;
    let mut round = 0usize;
    while round < 4 {
        let r_vec = _mm_set1_epi16((*rng & 0xff00) as i16);
        let c_vec = _mm_set1_epi16((*dif >> 48) as i16);
        let q = _mm_slli_epi16(_mm_srli_epi16(m0, 6), 7);
        let v = _mm_add_epi16(_mm_mulhi_epu16(q, r_vec), min_p);
        let eq = _mm_cmpeq_epi16(_mm_max_epu16(v, c_vec), c_vec);
        let mask_b = _mm_movemask_epi8(eq) as u32;
        let val = ((mask_b | 0xc0).trailing_zeros() >> 1) as usize;

        let v64 = _mm_cvtsi128_si64(v) as u64;
        let (u_val, v_val) = uv3(v64, *rng, val);

        let new_dif = (*dif).wrapping_sub(u64::from(v_val) << 48);
        let new_rng = u_val.wrapping_sub(v_val);
        let d = 15 ^ (31 ^ new_rng.leading_zeros());
        let old_cnt = *cnt;
        *dif = new_dif << d;
        *rng = new_rng << d;
        *cnt = old_cnt - d as i32;
        if (old_cnt as u32) < d {
            (*pos, *dif, *cnt) = ctx_refill_val(buf, *pos, *dif, *cnt);
        }

        if UPDATE {
            let rate = 5 + (count >> 4);
            let rate_v = _mm_cvtsi32_si128(rate as i32);
            let target = _mm_avg_epu16(ones, eq);
            let diff = _mm_sra_epi16(_mm_sub_epi16(target, m0), rate_v);
            let delta = _mm_sub_epi16(diff, eq);
            m0 = _mm_add_epi16(m0, _mm_and_si128(delta, mask_lt));
            count += u32::from(count < 32);
        }

        tok = 3 * (round + 1) + val;
        if val < 3 {
            break;
        }
        round += 1;
    }

    if UPDATE {
        store_u16x4(cdf, _mm_insert_epi16::<3>(m0, count as i32));
    }
    tok
}

#[cfg(not(feature = "msac-trace"))]
#[cold]
#[inline(never)]
#[target_feature(enable = "avx2,bmi1,bmi2")]
fn read_golomb_regs(
    buf: &[u8],
    pos: usize,
    dif: u64,
    rng: u32,
    cnt: i32,
) -> (u32, usize, u64, u32, i32) {
    // Durum değer olarak girer/çıkar: çağıranın yerel değişkenlerinin adresi
    // kaçmaz (yazmaçta kalır); bit başına bellek turu yok.
    let (mut p, mut d, mut r, mut c) = (pos, dif, rng, cnt);
    let mut len = 0u32;
    let mut val = 1u32;
    loop {
        let bit = bool_equi_regs(buf, &mut p, &mut d, &mut r, &mut c);
        if bit != 0 || len >= 32 {
            break;
        }
        len += 1;
    }
    while len > 0 {
        len -= 1;
        val = val
            .wrapping_shl(1)
            .wrapping_add(bool_equi_regs(buf, &mut p, &mut d, &mut r, &mut c));
    }
    (val.wrapping_sub(1), p, d, r, c)
}

#[cfg(not(feature = "msac-trace"))]
#[target_feature(enable = "avx2,bmi1,bmi2")]
#[inline]
fn bool_equi_regs(buf: &[u8], pos: &mut usize, dif: &mut u64, rng: &mut u32, cnt: &mut i32) -> u32 {
    let r = *rng;
    let df = *dif;
    let v = ((r >> 8) << 7) + 4;
    let vw = u64::from(v) << 48;
    let ge = df >= vw;
    let new_dif = if ge { df.wrapping_sub(vw) } else { df };
    let new_rng = if ge { r.wrapping_sub(v) } else { v };
    let bit = u32::from(!ge);
    let d = 0xbfffu32.wrapping_sub(new_rng) >> 14;
    let old_cnt = *cnt;
    *dif = new_dif << d;
    *rng = new_rng << d;
    *cnt = old_cnt - d as i32;
    if (old_cnt as u32) < d {
        (*pos, *dif, *cnt) = ctx_refill_val(buf, *pos, *dif, *cnt);
    }
    bit
}

#[cfg(not(feature = "msac-trace"))]
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx2,bmi1,bmi2")]
fn dequant_no_qm_avx2_core(
    s: &mut MsacContext<'_>,
    cf: &mut [i32; 1024],
    mut rc: usize,
    ac_dq: u32,
    dq_shift: u32,
    cf_max: u32,
    mut cul_level: u32,
) -> u32 {
    let buf = s.buf;
    let mut pos = s.pos;
    let mut dif = s.dif;
    let mut rng = s.rng;
    let mut cnt = s.cnt;

    while rc != 0 {
        let sign = bool_equi_regs(buf, &mut pos, &mut dif, &mut rng, &mut cnt);
        let rc_tok = cf[rc] as u32;
        let dq = if rc_tok >= (15 << 11) {
            let (g, p, d, r, c) = read_golomb_regs(buf, pos, dif, rng, cnt);
            (pos, dif, rng, cnt) = (p, d, r, c);
            let tok = g.wrapping_add(15) & 0xfffff;
            cul_level += tok;
            ((ac_dq.wrapping_mul(tok) & 0xffffff) >> dq_shift).min(cf_max.wrapping_add(sign))
        } else {
            let tok = rc_tok >> 11;
            cul_level += tok;
            (ac_dq * tok) >> dq_shift
        };
        cf[rc] = if sign != 0 { -(dq as i32) } else { dq as i32 };
        rc = (rc_tok & 0x3ff) as usize;
    }

    s.pos = pos;
    s.dif = dif;
    s.rng = rng;
    s.cnt = cnt;
    cul_level
}

#[cfg(not(feature = "msac-trace"))]
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx2,bmi1,bmi2")]
fn decode_ac_2d_avx2_entry<const SLH: usize>(
    s: &mut MsacContext<'_>,
    lo_cdf: &mut [[u16; 4]; 41],
    hi_cdf: &mut [[u16; 4]; 21],
    levels: &mut [u8; 32 * 34 + 64],
    cf: &mut [i32; 1024],
    scan: &[u16],
    lo_ctx_rc: &[u8; 1024],
    slw: usize,
    eob_idx: usize,
    eob_tok: usize,
) -> (usize, usize) {
    if s.allow_update_cdf {
        decode_ac_2d_avx2_core::<SLH, true>(
            s, lo_cdf, hi_cdf, levels, cf, scan, lo_ctx_rc, slw, eob_idx, eob_tok,
        )
    } else {
        decode_ac_2d_avx2_core::<SLH, false>(
            s, lo_cdf, hi_cdf, levels, cf, scan, lo_ctx_rc, slw, eob_idx, eob_tok,
        )
    }
}

/// 2B AC katsayı döngüsü + `dc_tok` güvenli AVX2+BMI1+BMI2 girişi (`decode/coef.rs`).
///
/// `#[doc(hidden)] pub`: `tests/msac_x86.rs` karşılaştırmalı testi için dış erişim
/// (üretim çağrısı yalnız `decode/coef.rs`).
#[doc(hidden)]
#[cfg(not(feature = "msac-trace"))]
#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub fn decode_ac_2d_avx2<const SLH: usize>(
    _token: Avx2Token,
    s: &mut MsacContext<'_>,
    lo_cdf: &mut [[u16; 4]; 41],
    hi_cdf: &mut [[u16; 4]; 21],
    levels: &mut [u8; 32 * 34 + 64],
    cf: &mut [i32; 1024],
    scan: &[u16],
    lo_ctx_rc: &[u8; 1024],
    slw: usize,
    eob_idx: usize,
    eob_tok: usize,
) -> (usize, usize) {
    // SAFETY: (1) ISA: `_token` (`Avx2Token`) `AVX2 + BMI1 + BMI2` yetkisini
    // kanıtlar. (2) sınır: `lo_cdf`, `hi_cdf`, `levels`, `cf` sabit boyutlu
    // referanslardır; tüm dizinlemeler güvenli Rust dilim denetimi altındadır.
    // (3) hizalama/takma ad: tüm SIMD erişimleri `load_u16x4`/`store_u16x4`/
    // `store_u8x32` ile hizasız ve ayrık `&mut` referanslar üzerinden yapılır.
    unsafe {
        decode_ac_2d_avx2_entry::<SLH>(
            s, lo_cdf, hi_cdf, levels, cf, scan, lo_ctx_rc, slw, eob_idx, eob_tok,
        )
    }
}

/// QM'siz AC işaret + dequant döngüsü güvenli AVX2+BMI1+BMI2 girişi (`decode/coef.rs`).
#[cfg(not(feature = "msac-trace"))]
#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub(crate) fn dequant_no_qm_avx2(
    _token: Avx2Token,
    s: &mut MsacContext<'_>,
    cf: &mut [i32; 1024],
    rc: usize,
    ac_dq: u32,
    dq_shift: u32,
    cf_max: u32,
    cul_level: u32,
) -> u32 {
    // SAFETY: (1) ISA: `_token` (`Avx2Token`) `AVX2 + BMI1 + BMI2` yetkisini
    // kanıtlar. (2) sınır: `cf` sabit 1024 elemanlı dizidir ve `rc = rc_tok & 0x3ff`.
    // (3) hizalama/takma ad: `s` ve `cf` ayrık `&mut` referanslardır.
    unsafe { dequant_no_qm_avx2_core(s, cf, rc, ac_dq, dq_shift, cf_max, cul_level) }
}

/// `read_golomb` (`recon_tmpl.c:49-57`) AVX2+BMI1+BMI2 girişi: durum yazmaçta
/// (bit başına bellek turu yok); `decode/coef.rs` DC/QM yolları için.
#[cfg(not(feature = "msac-trace"))]
#[inline(always)]
pub(crate) fn read_golomb_avx2(_token: Avx2Token, s: &mut MsacContext<'_>) -> u32 {
    // SAFETY: (1) ISA: `_token` (`Avx2Token`) `AVX2 + BMI1 + BMI2` yetkisini
    // kanıtlar. (2) sınır: tampon erişimi `ctx_refill_val` içinde
    // `pos + 8 <= buf.len()` denetimiyle sınırlıdır. (3) hizalama/takma ad:
    // `s` tek `&mut` referanstır; alanlar ayrık `&mut` olarak geçirilir.
    unsafe { read_golomb_avx2_core(s) }
}

#[cfg(not(feature = "msac-trace"))]
#[target_feature(enable = "avx2,bmi1,bmi2")]
fn read_golomb_avx2_core(s: &mut MsacContext<'_>) -> u32 {
    let (g, p, d, r, c) = read_golomb_regs(s.buf, s.pos, s.dif, s.rng, s.cnt);
    (s.pos, s.dif, s.rng, s.cnt) = (p, d, r, c);
    g
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cpu::{CpuFlags, Sse2Token};
    use crate::dsp::DspDispatch;
    use crate::dsp::x86::msac::{
        decode_symbol_adapt4_sse2, decode_symbol_adapt8_sse2, decode_symbol_adapt16_sse2,
    };

    const BUYUK_SAYACLAR: [u16; 14] = [
        33, 47, 48, 63, 64, 176, 191, 192, 255, 256, 432, 0x7fff, 0x8000, 0xffff,
    ];

    fn belirtecler() -> Option<(Sse2Token, Avx2Token)> {
        let dsp = DspDispatch::select(CpuFlags::detect());
        Some((dsp.sse2_token()?, dsp.avx2_token()?))
    }

    fn sonraki(d: &mut u64) -> u64 {
        *d ^= *d << 13;
        *d ^= *d >> 7;
        *d ^= *d << 17;
        *d
    }

    fn satir(d: &mut u64, nsym: usize, count: u16) -> [u16; 16] {
        let mut cdf = [0xDEADu16; 16];
        for c in &mut cdf[..nsym] {
            *c = 1 + (sonraki(d) % 32767) as u16;
        }
        cdf[..nsym].sort_unstable_by(|a, b| b.cmp(a));
        cdf[nsym] = count;
        cdf
    }

    fn uclar(cdf: &[u16; 16], rng: u32, nsym: usize, serit: usize) -> [u16; 16] {
        let mut v = [0u16; 16];
        let min_p = MIN_PROB[nsym];
        for ((v, &x), &alt) in v.iter_mut().zip(cdf).zip(&min_p).take(serit) {
            let q = u32::from((x >> 6) << 7);
            *v = (((q * (rng & 0xff00)) >> 16) as u16).wrapping_add(alt);
        }
        v
    }

    /// Eski vektör güncellemesinin skaler modeli: `min(31)` ve sayaç şeridinin
    /// ayrıca seçilmesi dahil.
    fn model(cdf: &mut [u16; 16], rng: u32, dif: u64, nsym: usize, serit: usize) -> usize {
        let v = uclar(cdf, rng, nsym, serit);
        let c = (dif >> 48) as u16;
        let val = (0..serit).find(|&i| v[i] <= c).unwrap_or(nsym).min(nsym);
        let u = if val == 0 { rng } else { u32::from(v[val - 1]) };
        let alt = u32::from(v[val]);
        let yeni_dif = dif.wrapping_sub(u64::from(alt) << 48);
        let aralik = u.wrapping_sub(alt);
        if !(aralik <= rng && (yeni_dif >> 48) < u64::from(aralik)) {
            return 0;
        }
        let count = u32::from(cdf[nsym]);
        let rate = (4 + (count >> 4) + u32::from(nsym > 2)).min(31);
        for (x, &sinir) in cdf.iter_mut().zip(&v).take(nsym) {
            let (hedef, eq) = if sinir <= c {
                (0xffffu16, 0xffffu16)
            } else {
                (0x8000, 0)
            };
            let fark = ((hedef.wrapping_sub(*x) as i16) >> rate.min(15)) as u16;
            *x = x.wrapping_add(fark.wrapping_sub(eq));
        }
        cdf[nsym] = (count + u32::from(count < 32)) as u16;
        val
    }

    #[test]
    fn adapt_sayac_guncellemesi_eski_modelle_birebir() {
        let Some((sse2, avx2)) = belirtecler() else {
            return;
        };
        let buf = [0x5au8; 64];
        let mut d = 0x5eed_5a7a_u64;
        for serit in [4usize, 8, 16] {
            for nsym in 1..serit {
                for count in (0..=32u16).chain(BUYUK_SAYACLAR) {
                    for hedef_val in 0..=nsym {
                        let ilk = satir(&mut d, nsym, count);
                        let rng = 0x8000 + (sonraki(&mut d) as u32 & 0x7fff);
                        let c = uclar(&ilk, rng, nsym, serit)[hedef_val];
                        let dif = (u64::from(c) << 48) | (sonraki(&mut d) >> 16);
                        let mut beklenen = ilk;
                        let val = model(&mut beklenen, rng, dif, nsym, serit);
                        if count <= 32 {
                            assert_eq!(val, hedef_val, "nsym={nsym} count={count}");
                        }
                        for vex in [false, true] {
                            let mut s = MsacContext::init(&buf, false);
                            s.rng = rng;
                            s.dif = dif;
                            let mut cdf = ilk;
                            let sonuc = match serit {
                                4 => {
                                    let x = chunk_mut::<u16, 4>(&mut cdf, 0);
                                    if vex {
                                        decode_symbol_adapt4_avx2(avx2, &mut s, x, nsym)
                                    } else {
                                        decode_symbol_adapt4_sse2(sse2, &mut s, x, nsym)
                                    }
                                }
                                8 => {
                                    let x = chunk_mut::<u16, 8>(&mut cdf, 0);
                                    if vex {
                                        decode_symbol_adapt8_avx2(avx2, &mut s, x, nsym)
                                    } else {
                                        decode_symbol_adapt8_sse2(sse2, &mut s, x, nsym)
                                    }
                                }
                                _ if vex => {
                                    decode_symbol_adapt16_avx2(avx2, &mut s, &mut cdf, nsym)
                                }
                                _ => decode_symbol_adapt16_sse2(sse2, &mut s, &mut cdf, nsym),
                            };
                            let durum = (serit, nsym, count, hedef_val, vex);
                            assert_eq!(sonuc, val, "{durum:?}");
                            assert_eq!(cdf, beklenen, "{durum:?}");
                        }
                    }
                }
            }
        }
    }

    /// Yazmaçtaki palet yolu (`AdaptYazmac::simge`) tek tek `adapt4/8` çağrılarıyla
    /// aynı CDF'yi ve msac durumunu üretir.
    #[cfg(not(feature = "msac-trace"))]
    #[test]
    fn palet_dalgasi_sayac_guncellemesi_tekil_adapt_ile_birebir() {
        let Some((_, avx2)) = belirtecler() else {
            return;
        };
        let mut d = 0x5eed_9a1e_u64;
        let mut buf = [0u8; 64];
        for b in &mut buf {
            *b = sonraki(&mut d) as u8;
        }
        for pal_sz in 3..=8usize {
            let nsym = pal_sz - 1;
            for count in (0..=32u16).chain(BUYUK_SAYACLAR) {
                let mut ilk = [0u16; 8];
                ilk.copy_from_slice(&satir(&mut d, nsym, count)[..8]);

                let mut s = MsacContext::init(&buf, false);
                let mut cells = ilk;
                let mut pal = [0u8; 16];
                pal_dalga_avx2(
                    avx2,
                    &mut s,
                    &mut cells,
                    0,
                    &mut pal,
                    pal_sz,
                    1,
                    1,
                    4,
                    |_, _, _, _, _| (0, ()),
                    |(), val| val as u8,
                );

                let mut t = MsacContext::init(&buf, false);
                let mut beklenen = ilk;
                let mut beklenen_pal = [0u8; 16];
                for i in 1..7usize {
                    for j in (i.saturating_sub(3)..=i.min(3)).rev() {
                        let val = if pal_sz <= 4 {
                            let x = chunk_mut::<u16, 4>(&mut beklenen, 0);
                            decode_symbol_adapt4_avx2(avx2, &mut t, x, nsym)
                        } else {
                            decode_symbol_adapt8_avx2(avx2, &mut t, &mut beklenen, nsym)
                        };
                        beklenen_pal[j + (i - j) * 4] = val as u8;
                    }
                }
                assert_eq!(cells, beklenen, "pal_sz={pal_sz} count={count}");
                assert_eq!(pal, beklenen_pal, "pal_sz={pal_sz} count={count}");
                assert_eq!(
                    (s.dif, s.rng, s.cnt, s.pos),
                    (t.dif, t.rng, t.cnt, t.pos),
                    "pal_sz={pal_sz} count={count}"
                );
            }
        }
    }
}
