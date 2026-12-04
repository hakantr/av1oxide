//! 8 bpc büyük blok ters dönüşüm: iki-satır-paketli (dword çifti) 16 şeritli dct16/dct32 çekirdekleri (S1-ITX).
//!
//! dav1d `src/x86/itx_avx512.asm` içindeki `idct_16x16_internal` (`IDCT16_1D_PACKED`, `.main_fast5`),
//! `inv_txfm_add_dct_dct_16x32_8bpc` (`.fast`, `.main_oddhalf_fast`, `IDCT_16x32_END`) akışının
//! `core::arch::x86_64` karşılığıdır (`.asm`, `.S`, `asm!` yoktur).
//!
//! ## Düzen
//!
//! Bir ZMM yazmacı `16` şeritin (sütun ya da satır konumu) her biri için **bir dword = iki `i16`**
//! (bir kelebeğin iki girdisi) taşır. Bu düzende bir döndürme (`ITX_MUL2X_PACK`) iki `vpdpwssd`
//! ve bir `vpmultishiftqb` ile biter; toplama/çıkarma tek komutta iki satır işler. Kelebeklerin
//! döndürme çıktısı kesme (`vpmultishiftqb`, doyurmasız) ile birleştirilir: dav1d asm ile aynı;
//! geçerli (uyumlu) akışlarda ara değerler `i16`'ya sığar, taşma olmaz.

#![forbid(unsafe_code)]

use super::{
    __m256i, __m512i, chunk, chunk_mut, ekle_yaz_z32_satir, hedef, idct32_yaz_z32_half_from_coeff,
    load_u8x16, pair, sifirla_katsayi, store_i32x16, store_u8x16, z32,
};
use crate::dsp::x86::mem::{load_i16x32, load_i32x16};
use core::arch::x86_64::{
    __mmask64, _mm256_castsi128_si256, _mm256_inserti128_si256, _mm512_add_epi16,
    _mm512_adds_epi16, _mm512_broadcast_i32x4, _mm512_castsi512_si256, _mm512_dpwssd_epi32,
    _mm512_extracti32x4_epi32, _mm512_inserti64x4, _mm512_mask_multishift_epi64_epi8,
    _mm512_mulhrs_epi16, _mm512_packs_epi32, _mm512_packus_epi16, _mm512_permutex2var_epi16,
    _mm512_permutexvar_epi8, _mm512_permutexvar_epi32, _mm512_permutexvar_epi64, _mm512_set1_epi16,
    _mm512_set1_epi32, _mm512_set1_epi64, _mm512_setr_epi32, _mm512_setr_epi64,
    _mm512_setzero_si512, _mm512_shuffle_epi8, _mm512_shuffle_i32x4, _mm512_slli_epi32,
    _mm512_srai_epi32, _mm512_srli_epi32, _mm512_subs_epi16, _mm512_unpackhi_epi16,
    _mm512_unpackhi_epi32, _mm512_unpackhi_epi64, _mm512_unpacklo_epi16, _mm512_unpacklo_epi32,
    _mm512_unpacklo_epi64, _mm512_zextsi256_si512,
};

/// `pd_2048`.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
#[inline]
fn rnd() -> __m512i {
    _mm512_set1_epi32(2048)
}

/// `int_mshift` (`vpmultishiftqb` seçici baytları, dav1d `int_mshift`).
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
#[inline]
fn msh() -> __m512i {
    _mm512_set1_epi64(i64::from_le_bytes([12, 20, 0, 0, 44, 52, 0, 0]))
}

/// `vpmultishiftqb` yazma maskesi: her qword'ün `0, 1, 4, 5` numaralı baytları.
const K7: __mmask64 = 0x3333_3333_3333_3333;

/// `[lo, hi]` `i16` çiftini her dword'e yayar (`pw_<lo>_<hi>`).
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
#[inline]
fn kk(lo: i16, hi: i16) -> __m512i {
    _mm512_set1_epi32(pair(lo, hi))
}

/// `pmulhrsw` sabiti (`pw_<a>_<b>x8`): dword başına `[a*8, b*8]`.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
#[inline]
fn kx8(a: i16, b: i16) -> __m512i {
    _mm512_set1_epi32(pair(a * 8, b * 8))
}

/// dav1d `int16_perm` yerine: `[A.w0, B.w0, A.w2, B.w2, ...]` (A, B `i32x16` ZMM; alt `i16` alınır).
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
#[inline]
fn cift_idx() -> __m512i {
    _mm512_setr_epi32(
        pair(0, 32),
        pair(2, 34),
        pair(4, 36),
        pair(6, 38),
        pair(8, 40),
        pair(10, 42),
        pair(12, 44),
        pair(14, 46),
        pair(16, 48),
        pair(18, 50),
        pair(20, 52),
        pair(22, 54),
        pair(24, 56),
        pair(26, 58),
        pair(28, 60),
        pair(30, 62),
    )
}

/// dav1d `int_shuf3` (128-bit şeritlere yayılır).
const INT_SHUF3: [u8; 16] = [0, 1, 8, 9, 4, 5, 12, 13, 2, 3, 10, 11, 6, 7, 14, 15];
/// dav1d `int_shuf4`.
const INT_SHUF4: [u8; 16] = [8, 9, 0, 1, 12, 13, 4, 5, 10, 11, 2, 3, 14, 15, 6, 7];
/// dav1d `end_16x32p`.
const END_16X32P: [u8; 64] = [
    0, 32, 1, 48, 2, 36, 3, 52, 16, 40, 17, 56, 18, 44, 19, 60, 4, 33, 5, 49, 6, 37, 7, 53, 20, 41,
    21, 57, 22, 45, 23, 61, 8, 35, 9, 51, 10, 39, 11, 55, 24, 43, 25, 59, 26, 47, 27, 63, 12, 34,
    13, 50, 14, 38, 15, 54, 28, 42, 29, 58, 30, 46, 31, 62,
];

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
#[inline]
fn bc16(b: &[u8; 16]) -> __m512i {
    _mm512_broadcast_i32x4(load_u8x16(b))
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
#[inline]
fn yukle64(b: &[u8; 64]) -> __m512i {
    crate::dsp::x86::mem::load_u8x64(b)
}

/// 128-bit şerit içi çift/tek sözcük seçim indeksleri (`vpermt2w`): sonuç şeridinin ilk dört sözcüğü `a`dan,
/// son dördü `b`den gelir. `b_deint`: `b` zaten `[çift | tek]` (dört + dört) düzeninde.
const fn idx_tab(a_tek: bool, b_tek: bool, b_deint: bool) -> [i16; 32] {
    let mut t = [0i16; 32];
    let mut i = 0;
    while i < 32 {
        let seri = i / 8;
        let p = i % 8;
        let v = if p < 4 {
            8 * seri + 2 * p + a_tek as usize
        } else if b_deint {
            32 + 8 * seri + if b_tek { 4 } else { 0 } + (p - 4)
        } else {
            32 + 8 * seri + 2 * (p - 4) + b_tek as usize
        };
        t[i] = v as i16;
        i += 1;
    }
    t
}
/// `[a.çift | b.çift]` (`a`, `b` ham dword-çift düzeninde).
const IDX_CC: [i16; 32] = idx_tab(false, false, false);
/// `[a.tek | b.tek]`.
const IDX_TT: [i16; 32] = idx_tab(true, true, false);
/// `[a.çift | b.çift]`, `b` zaten `[çift | tek]`.
const IDX_CC_D: [i16; 32] = idx_tab(false, false, true);
/// `[a.tek | b.tek]`, `b` zaten `[çift | tek]`.
const IDX_TT_D: [i16; 32] = idx_tab(true, true, true);

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
#[inline]
fn sozcuk_perm(a: __m512i, idx: &[i16; 32], b: __m512i) -> __m512i {
    _mm512_permutex2var_epi16(a, load_i16x32(idx), b)
}

/// `ITX_MUL2X_PACK` bayrak `5` (takas + kesmeli birleştirme): `[c1, c2]` döndürmesi.
macro_rules! mul5 {
    ($a:expr, $c1:expr, $c2:expr) => {{
        let a = $a;
        let t1 = _mm512_dpwssd_epi32(rnd(), a, kk($c1, $c2));
        let t2 = _mm512_dpwssd_epi32(rnd(), a, kk(-($c2), $c1));
        _mm512_mask_multishift_epi64_epi8(_mm512_slli_epi32::<4>(t1), K7, msh(), t2)
    }};
}

/// `ITX_MUL2X_PACK` bayrak `0` (doyurmalı paketleme): `[-c2, c1]` ve `[c1, c2]`.
macro_rules! mul0 {
    ($a:expr, $c1:expr, $c2:expr) => {{
        let a = $a;
        let t1 = _mm512_dpwssd_epi32(rnd(), a, kk(-($c2), $c1));
        let t2 = _mm512_dpwssd_epi32(rnd(), a, kk($c1, $c2));
        _mm512_packs_epi32(_mm512_srai_epi32::<12>(t2), _mm512_srai_epi32::<12>(t1))
    }};
}

/// Kesmeli birleştirme: `t1` yüksek sözcük, `t2` alçak sözcük (`vpmultishiftqb`).
macro_rules! ms {
    ($a:expr, $k1:expr, $k2:expr) => {{
        let a = $a;
        let t1 = _mm512_dpwssd_epi32(rnd(), a, $k1);
        let t2 = _mm512_dpwssd_epi32(rnd(), a, $k2);
        _mm512_mask_multishift_epi64_epi8(_mm512_slli_epi32::<4>(t1), K7, msh(), t2)
    }};
}

/// dav1d `idct_16x16_internal.main4` ... `.main5` ... sonu (16 şeritli paketli dct16'nın ikinci yarısı).
/// Girdi: `m8, m0, m1, m5, m7, m3` döndürülmüş (`t8a/t15a`, `t9a/t14a`, ...), `m6`, `m9` ham çiftler.
/// Çıktı: `m0..m7` (dct16 çıkışları, dav1d yorumlarındaki sıra).
macro_rules! idct16_main4 {
    ($m0:ident, $m1:ident, $m2:ident, $m3:ident, $m4:ident, $m5:ident, $m6:ident, $m7:ident,
     $m8:ident, $m9:ident) => {{
        $m2 = _mm512_subs_epi16($m8, $m0); // t9 t14
        $m8 = _mm512_adds_epi16($m8, $m0); // t8 t15
        $m4 = _mm512_subs_epi16($m1, $m5); // t10 t13
        $m1 = _mm512_adds_epi16($m1, $m5); // t11 t12
        $m6 = mul0!($m6, 1567, 3784); // t3 t2
        $m0 = _mm512_subs_epi16($m8, $m1); // t11a t12a
        $m8 = _mm512_adds_epi16($m8, $m1); // t8a t15a
        $m1 = _mm512_subs_epi16($m7, $m3); // t5a t6a
        $m7 = _mm512_adds_epi16($m7, $m3); // t4 t7
        idct16_main5!($m0, $m1, $m2, $m3, $m4, $m5, $m6, $m7, $m8, $m9);
    }};
}

macro_rules! idct16_main5 {
    ($m0:ident, $m1:ident, $m2:ident, $m3:ident, $m4:ident, $m5:ident, $m6:ident, $m7:ident,
     $m8:ident, $m9:ident) => {{
        $m2 = mul5!($m2, 1567, 3784); // t9a t14a
        $m4 = mul5!($m4, -3784, 1567); // t10a t13a
        let m11 = kk(-2896, 2896);
        let m12 = kk(2896, 2896);
        $m3 = _mm512_adds_epi16($m2, $m4); // t9 t14
        $m2 = _mm512_subs_epi16($m2, $m4); // t10 t13
        // t0 t1
        let a1 = _mm512_srai_epi32::<12>(_mm512_dpwssd_epi32(rnd(), $m9, m11));
        let a2 = _mm512_srai_epi32::<12>(_mm512_dpwssd_epi32(rnd(), $m9, m12));
        $m9 = _mm512_packs_epi32(a2, a1);
        // t5 t6
        let b1 = _mm512_srai_epi32::<12>(_mm512_dpwssd_epi32(rnd(), $m1, m12));
        let b2 = _mm512_srai_epi32::<12>(_mm512_dpwssd_epi32(rnd(), $m1, m11));
        $m1 = _mm512_packs_epi32(b2, b1);
        // t11 t12 (paketsiz)
        $m4 = _mm512_srai_epi32::<12>(_mm512_dpwssd_epi32(rnd(), $m0, m11));
        $m5 = _mm512_srai_epi32::<12>(_mm512_dpwssd_epi32(rnd(), $m0, m12));
        // t10a t13a (paketsiz)
        let c1 = _mm512_srai_epi32::<12>(_mm512_dpwssd_epi32(rnd(), $m2, m11));
        let c2 = _mm512_srai_epi32::<12>(_mm512_dpwssd_epi32(rnd(), $m2, m12));
        $m0 = c1;
        let m11b = c2;
        // (`pshufb deint` + `punpck*qdq` çiftleri tek `vpermt2w`)
        let n2 = sozcuk_perm($m7, &IDX_TT_D, $m1); // t7 t6
        $m7 = sozcuk_perm($m7, &IDX_CC_D, $m1); // t4 t5
        $m2 = n2;
        $m1 = _mm512_subs_epi16($m9, $m6); // dct4 out3 out2
        $m9 = _mm512_adds_epi16($m9, $m6); // dct4 out0 out1
        $m5 = _mm512_packs_epi32($m5, m11b); // t12 t13a
        $m4 = _mm512_packs_epi32($m4, $m0); // t11 t10a
        let n0 = sozcuk_perm($m8, &IDX_TT, $m3); // t15a t14
        $m8 = sozcuk_perm($m8, &IDX_CC, $m3); // t8a t9
        $m0 = n0;
        $m3 = _mm512_subs_epi16($m9, $m2); // dct8 out7 out6
        $m9 = _mm512_adds_epi16($m9, $m2); // dct8 out0 out1
        $m2 = _mm512_subs_epi16($m1, $m7); // dct8 out4 out5
        $m1 = _mm512_adds_epi16($m1, $m7); // dct8 out3 out2
        $m7 = _mm512_subs_epi16($m9, $m0); // out15 out14
        $m0 = _mm512_adds_epi16($m0, $m9); // out0 out1
        $m6 = _mm512_subs_epi16($m1, $m5); // out12 out13
        $m1 = _mm512_adds_epi16($m1, $m5); // out3 out2
        $m5 = _mm512_subs_epi16($m2, $m4); // out11 out10
        $m2 = _mm512_adds_epi16($m2, $m4); // out4 out5
        $m4 = _mm512_subs_epi16($m3, $m8); // out8 out9
        $m3 = _mm512_adds_epi16($m3, $m8); // out7 out6
    }};
}

/// dav1d `16x32.main_oddhalf` `.main2` ile devamı (`t16..t31` kelebekleri ve çıkış toplamı).
/// Girdi: `m14..m21` (`t16a/t31a` ... `t23a/t24a` çiftleri), `m0..m7` (çift yarı çıkışları).
/// Çıktı: `m0..m7`, `m14..m21` (`out0..out31`, dav1d yorumlarındaki sıra).
macro_rules! oddhalf16_main2 {
    ($m0:ident, $m1:ident, $m2:ident, $m3:ident, $m4:ident, $m5:ident, $m6:ident, $m7:ident,
     $m14:ident, $m15:ident, $m16:ident, $m17:ident, $m18:ident, $m19:ident, $m20:ident,
     $m21:ident) => {{
        let mut m8 = _mm512_subs_epi16($m21, $m17); // t17 t30
        $m21 = _mm512_adds_epi16($m21, $m17); // t16 t31
        $m17 = _mm512_subs_epi16($m15, $m20); // t18 t29
        $m20 = _mm512_adds_epi16($m20, $m15); // t19 t28
        $m15 = _mm512_subs_epi16($m18, $m16); // t21 t26
        $m18 = _mm512_adds_epi16($m18, $m16); // t20 t27
        $m16 = _mm512_subs_epi16($m14, $m19); // t22 t25
        $m14 = _mm512_adds_epi16($m14, $m19); // t23 t24
        m8 = mul5!(m8, 799, 4017); // t17a t30a
        $m17 = mul5!($m17, -4017, 799); // t18a t29a
        $m15 = mul5!($m15, 3406, 2276); // t21a t26a
        $m16 = mul5!($m16, -2276, 3406); // t22a t25a
        let mut m11 = kk(-3784, 1567);
        $m19 = _mm512_subs_epi16($m21, $m20); // t19a t28a
        $m21 = _mm512_adds_epi16($m21, $m20); // t16a t31a
        $m20 = _mm512_subs_epi16($m14, $m18); // t20a t27a
        $m14 = _mm512_adds_epi16($m14, $m18); // t23a t24a
        $m18 = _mm512_subs_epi16(m8, $m17); // t18 t29
        m8 = _mm512_adds_epi16(m8, $m17); // t17 t30
        $m17 = _mm512_subs_epi16($m16, $m15); // t21 t26
        $m15 = _mm512_adds_epi16($m15, $m16); // t22 t25
        $m18 = ms!($m18, kk(1567, 3784), m11); // t18a t29a
        $m19 = ms!($m19, kk(1567, 3784), m11); // t19 t28
        $m20 = ms!($m20, m11, kk(-1567, -3784)); // t20 t27
        $m17 = ms!($m17, m11, kk(-1567, -3784)); // t21a t26a
        $m16 = _mm512_subs_epi16($m21, $m14); // t23 t24
        $m14 = _mm512_adds_epi16($m14, $m21); // t16 t31
        $m21 = _mm512_subs_epi16(m8, $m15); // t22a t25a
        $m15 = _mm512_adds_epi16($m15, m8); // t17a t30a
        m8 = _mm512_subs_epi16($m18, $m17); // t21 t26
        $m18 = _mm512_adds_epi16($m18, $m17); // t18 t29
        $m17 = _mm512_adds_epi16($m19, $m20); // t19a t28a
        $m19 = _mm512_subs_epi16($m19, $m20); // t20a t27a
        m11 = kk(-2896, 2896);
        let m12 = kk(2896, 2896);
        let p1 = _mm512_srai_epi32::<12>(_mm512_dpwssd_epi32(rnd(), $m16, m11));
        let p2 = _mm512_srai_epi32::<12>(_mm512_dpwssd_epi32(rnd(), $m21, m11));
        let m9 = _mm512_packs_epi32(p1, p2); // t23a t22
        let q1 = _mm512_srai_epi32::<12>(_mm512_dpwssd_epi32(rnd(), $m16, m12));
        let q2 = _mm512_srai_epi32::<12>(_mm512_dpwssd_epi32(rnd(), $m21, m12));
        $m16 = _mm512_packs_epi32(q1, q2); // t24a t25
        // t21a t26a, t20 t27 (paketsiz)
        let s1 = _mm512_srai_epi32::<12>(_mm512_dpwssd_epi32(rnd(), m8, m11));
        let s2 = _mm512_srai_epi32::<12>(_mm512_dpwssd_epi32(rnd(), m8, m12));
        let u1 = _mm512_srai_epi32::<12>(_mm512_dpwssd_epi32(rnd(), $m19, m11));
        let u2 = _mm512_srai_epi32::<12>(_mm512_dpwssd_epi32(rnd(), $m19, m12));
        let m11p = _mm512_packs_epi32(u2, s2); // t27 t26a
        let m8p = _mm512_packs_epi32(u1, s1); // t20 t21a
        $m20 = sozcuk_perm($m14, &IDX_CC, $m15); // t16 t17a
        $m14 = sozcuk_perm($m14, &IDX_TT, $m15); // t31 t30a
        let n15 = sozcuk_perm($m17, &IDX_TT, $m18); // t28a t29
        $m17 = sozcuk_perm($m17, &IDX_CC, $m18); // t19a t18
        $m15 = n15;
        $m21 = _mm512_subs_epi16($m0, $m14); // out31 out30
        $m0 = _mm512_adds_epi16($m0, $m14); // out0 out1
        $m14 = _mm512_subs_epi16($m7, $m20); // out16 out17
        $m7 = _mm512_adds_epi16($m7, $m20); // out15 out14
        $m20 = _mm512_subs_epi16($m1, $m15); // out28 out29
        $m1 = _mm512_adds_epi16($m1, $m15); // out3 out2
        $m15 = _mm512_subs_epi16($m6, $m17); // out19 out18
        $m6 = _mm512_adds_epi16($m6, $m17); // out12 out13
        $m17 = _mm512_subs_epi16($m4, m9); // out23 out22
        $m4 = _mm512_adds_epi16($m4, m9); // out8 out9
        $m18 = _mm512_subs_epi16($m3, $m16); // out24 out25
        $m3 = _mm512_adds_epi16($m3, $m16); // out7 out6
        $m16 = _mm512_subs_epi16($m5, m8p); // out20 out21
        $m5 = _mm512_adds_epi16($m5, m8p); // out11 out10
        $m19 = _mm512_subs_epi16($m2, m11p); // out27 out26
        $m2 = _mm512_adds_epi16($m2, m11p); // out4 out5
    }};
}

/// `idct_16x16_internal.main_fast5` (alt yarı sıfır): `m8, m0, m5, m1, m7, m3` çift-kopya (`w, w`),
/// `m9`, `m6` `(0, w)` biçiminde; ardından `.main4`.
macro_rules! idct16_fast5 {
    ($m0:ident, $m1:ident, $m2:ident, $m3:ident, $m4:ident, $m5:ident, $m6:ident, $m7:ident,
     $m8:ident, $m9:ident) => {{
        $m8 = _mm512_mulhrs_epi16($m8, kx8(401, 4076)); // t8a t15a
        $m0 = _mm512_mulhrs_epi16($m0, kx8(-2598, 3166)); // t9a t14a
        $m5 = _mm512_mulhrs_epi16($m5, kx8(1931, 3612)); // t10a t13a
        $m1 = _mm512_mulhrs_epi16($m1, kx8(-1189, 3920)); // t11a t12a
        $m7 = _mm512_mulhrs_epi16($m7, kx8(799, 4017)); // t4a t7a
        $m3 = _mm512_mulhrs_epi16($m3, kx8(-2276, 3406)); // t5a t6a
        idct16_main4!($m0, $m1, $m2, $m3, $m4, $m5, $m6, $m7, $m8, $m9);
    }};
}

/// `16x32.main_oddhalf_fast`: `m21, m17, m20, m15, m18, m16, m19, m14` çift-kopya girdiler.
macro_rules! oddhalf16_fast {
    ($m0:ident, $m1:ident, $m2:ident, $m3:ident, $m4:ident, $m5:ident, $m6:ident, $m7:ident,
     $m14:ident, $m15:ident, $m16:ident, $m17:ident, $m18:ident, $m19:ident, $m20:ident,
     $m21:ident) => {{
        $m21 = _mm512_mulhrs_epi16($m21, kx8(201, 4091)); // t16a t31a
        $m17 = _mm512_mulhrs_epi16($m17, kx8(-2751, 3035)); // t17a t30a
        $m20 = _mm512_mulhrs_epi16($m20, kx8(1751, 3703)); // t18a t29a
        $m15 = _mm512_mulhrs_epi16($m15, kx8(-1380, 3857)); // t19a t28a
        $m18 = _mm512_mulhrs_epi16($m18, kx8(995, 3973)); // t20a t27a
        $m16 = _mm512_mulhrs_epi16($m16, kx8(-2106, 3513)); // t21a t26a
        $m19 = _mm512_mulhrs_epi16($m19, kx8(2440, 3290)); // t22a t25a
        $m14 = _mm512_mulhrs_epi16($m14, kx8(-601, 4052)); // t23a t24a
        oddhalf16_main2!(
            $m0, $m1, $m2, $m3, $m4, $m5, $m6, $m7, $m14, $m15, $m16, $m17, $m18, $m19, $m20, $m21
        );
    }};
}

/// dav1d `32x16.transpose_round`: 16 çift-paketli satırı (`m0..m7`, `m14..m21`) 32 şeritli satırlara
/// çevirir; `rc` her sözcüğe uygulanan `pmulhrsw` yuvarlama sabitidir. Çıktı: `m0..m7, m9, m14, m15,
/// m17..m21` (dav1d yorumlarındaki `a0..dF` sırası).
macro_rules! transpose_round {
    ($rc:expr, $m0:ident, $m1:ident, $m2:ident, $m3:ident, $m4:ident, $m5:ident, $m6:ident,
     $m7:ident, $m8:ident, $m9:ident, $m14:ident, $m15:ident, $m16:ident, $m17:ident, $m18:ident,
     $m19:ident, $m20:ident, $m21:ident) => {{
        let rc = $rc;
        $m8 = _mm512_unpacklo_epi16($m0, $m2);
        $m0 = _mm512_unpackhi_epi16($m0, $m2);
        $m2 = _mm512_unpacklo_epi16($m1, $m3);
        $m1 = _mm512_unpackhi_epi16($m1, $m3);
        $m3 = _mm512_unpacklo_epi16($m4, $m6);
        $m4 = _mm512_unpackhi_epi16($m4, $m6);
        $m6 = _mm512_unpacklo_epi16($m5, $m7);
        $m5 = _mm512_unpackhi_epi16($m5, $m7);
        $m7 = _mm512_unpacklo_epi16($m14, $m16);
        $m14 = _mm512_unpackhi_epi16($m14, $m16);
        $m16 = _mm512_unpacklo_epi16($m15, $m17);
        $m15 = _mm512_unpackhi_epi16($m15, $m17);
        $m17 = _mm512_unpacklo_epi16($m19, $m21);
        $m19 = _mm512_unpackhi_epi16($m19, $m21);
        $m21 = _mm512_unpackhi_epi16($m18, $m20);
        $m18 = _mm512_unpacklo_epi16($m18, $m20);
        $m20 = _mm512_unpacklo_epi16($m8, $m1);
        $m8 = _mm512_unpackhi_epi16($m8, $m1);
        $m1 = _mm512_unpacklo_epi16($m0, $m2);
        $m0 = _mm512_unpackhi_epi16($m0, $m2);
        $m2 = _mm512_unpacklo_epi16($m3, $m5);
        $m3 = _mm512_unpackhi_epi16($m3, $m5);
        $m5 = _mm512_unpacklo_epi16($m4, $m6);
        $m4 = _mm512_unpackhi_epi16($m4, $m6);
        $m20 = _mm512_mulhrs_epi16($m20, rc);
        $m8 = _mm512_mulhrs_epi16($m8, rc);
        $m1 = _mm512_mulhrs_epi16($m1, rc);
        $m0 = _mm512_mulhrs_epi16($m0, rc);
        $m6 = _mm512_unpacklo_epi16($m7, $m15);
        $m7 = _mm512_unpackhi_epi16($m7, $m15);
        $m15 = _mm512_unpacklo_epi16($m14, $m16);
        $m14 = _mm512_unpackhi_epi16($m14, $m16);
        $m2 = _mm512_mulhrs_epi16($m2, rc);
        $m3 = _mm512_mulhrs_epi16($m3, rc);
        $m5 = _mm512_mulhrs_epi16($m5, rc);
        $m4 = _mm512_mulhrs_epi16($m4, rc);
        $m16 = _mm512_unpackhi_epi16($m18, $m19);
        $m18 = _mm512_unpacklo_epi16($m18, $m19);
        $m19 = _mm512_unpacklo_epi16($m21, $m17);
        $m21 = _mm512_unpackhi_epi16($m21, $m17);
        $m6 = _mm512_mulhrs_epi16($m6, rc);
        $m7 = _mm512_mulhrs_epi16($m7, rc);
        $m15 = _mm512_mulhrs_epi16($m15, rc);
        $m14 = _mm512_mulhrs_epi16($m14, rc);
        $m17 = _mm512_unpacklo_epi16($m8, $m0); // a2 a6 aa ae
        $m8 = _mm512_unpackhi_epi16($m8, $m0); // a3 a7 ab af
        $m0 = _mm512_unpacklo_epi16($m20, $m1); // a0 a4 a8 ac
        $m20 = _mm512_unpackhi_epi16($m20, $m1); // a1 a5 a9 ad
        $m16 = _mm512_mulhrs_epi16($m16, rc);
        $m18 = _mm512_mulhrs_epi16($m18, rc);
        $m19 = _mm512_mulhrs_epi16($m19, rc);
        $m21 = _mm512_mulhrs_epi16($m21, rc);
        $m1 = _mm512_unpacklo_epi16($m2, $m5); // b0 b4 b8 bc
        $m2 = _mm512_unpackhi_epi16($m2, $m5); // b1 b5 b9 bd
        $m5 = _mm512_unpacklo_epi16($m3, $m4); // b2 b6 ba be
        $m3 = _mm512_unpackhi_epi16($m3, $m4); // b3 b7 bb bf
        $m4 = _mm512_unpacklo_epi16($m6, $m15); // c0 c4 c8 cc
        $m6 = _mm512_unpackhi_epi16($m6, $m15); // c1 c5 c9 cd
        $m15 = _mm512_unpacklo_epi16($m7, $m14); // c2 c6 ca ce
        $m7 = _mm512_unpackhi_epi16($m7, $m14); // c3 c7 cb cf
        $m14 = _mm512_unpacklo_epi16($m18, $m19); // d0 d4 d8 dc
        $m18 = _mm512_unpackhi_epi16($m18, $m19); // d1 d5 d9 dd
        $m9 = _mm512_unpacklo_epi16($m16, $m21); // d2 d6 da de
        $m16 = _mm512_unpackhi_epi16($m16, $m21); // d3 d7 db df
        $m21 = _mm512_shuffle_i32x4::<0xEE>($m0, $m1); // a8 ac b8 bc
        $m0 = _mm512_inserti64x4::<1>($m0, _mm512_castsi512_si256($m1)); // a0 a4 b0 b4
        $m1 = _mm512_inserti64x4::<1>($m17, _mm512_castsi512_si256($m5)); // a2 a6 b2 b6
        $m5 = _mm512_shuffle_i32x4::<0xEE>($m17, $m5); // aa ae ba be
        $m17 = _mm512_inserti64x4::<1>($m8, _mm512_castsi512_si256($m3)); // a3 a7 b3 b7
        $m19 = _mm512_shuffle_i32x4::<0xEE>($m8, $m3); // ab af bb bf
        $m3 = _mm512_inserti64x4::<1>($m4, _mm512_castsi512_si256($m14)); // c0 c4 d0 d4
        $m4 = _mm512_shuffle_i32x4::<0xEE>($m4, $m14); // c8 cc d8 dc
        $m14 = _mm512_inserti64x4::<1>($m20, _mm512_castsi512_si256($m2)); // a1 a5 b1 b5
        $m20 = _mm512_shuffle_i32x4::<0xEE>($m20, $m2); // a9 ad b9 bd
        $m2 = _mm512_inserti64x4::<1>($m6, _mm512_castsi512_si256($m18)); // c1 c5 d1 d5
        $m6 = _mm512_shuffle_i32x4::<0xEE>($m6, $m18); // c9 cd d9 dd
        $m18 = _mm512_inserti64x4::<1>($m15, _mm512_castsi512_si256($m9)); // c2 c6 d2 d6
        $m15 = _mm512_shuffle_i32x4::<0xEE>($m15, $m9); // ca ce da de
        $m9 = _mm512_inserti64x4::<1>($m7, _mm512_castsi512_si256($m16)); // c3 c7 d3 d7
        $m7 = _mm512_shuffle_i32x4::<0xEE>($m7, $m16); // cb cf db df
    }};
}

/// `IDCT_16x32_END`: iki çıkış yazmacını (4 satır: `y, y+1, y+3, y+2` sırası) hedefe ekler.
macro_rules! idct16x32_end {
    ($d:expr, $y:expr, $a:expr, $b:expr, $c2048:expr, $perm:expr, $perm32:expr) => {{
        let y = $y;
        let x0 = load_u8x16($d.satir_mut::<16>(y));
        let x1 = load_u8x16($d.satir_mut::<16>(y + 1));
        let x3 = load_u8x16($d.satir_mut::<16>(y + 3));
        let x2 = load_u8x16($d.satir_mut::<16>(y + 2));
        let m8 =
            _mm512_zextsi256_si512(_mm256_inserti128_si256::<1>(_mm256_castsi128_si256(x0), x1));
        let m9 =
            _mm512_zextsi256_si512(_mm256_inserti128_si256::<1>(_mm256_castsi128_si256(x3), x2));
        let a = _mm512_mulhrs_epi16($a, $c2048);
        let b = _mm512_mulhrs_epi16($b, $c2048);
        let m8 = _mm512_permutexvar_epi8($perm, m8);
        let m9 = _mm512_permutexvar_epi8($perm, m9);
        let m8 = _mm512_add_epi16(m8, a);
        let m9 = _mm512_add_epi16(m9, b);
        let p = _mm512_permutexvar_epi32($perm32, _mm512_packus_epi16(m8, m9));
        store_u8x16($d.satir_mut::<16>(y), _mm512_extracti32x4_epi32::<0>(p));
        store_u8x16($d.satir_mut::<16>(y + 1), _mm512_extracti32x4_epi32::<1>(p));
        store_u8x16($d.satir_mut::<16>(y + 2), _mm512_extracti32x4_epi32::<2>(p));
        store_u8x16($d.satir_mut::<16>(y + 3), _mm512_extracti32x4_epi32::<3>(p));
    }};
}

/// `coeff[k * STEP ..][..16]` (`k = 0..16`) bölgesini sıfırlar: `x < 16`, `y < 16` dolu katsayı satırları.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
#[inline]
fn sifirla_satirlar_16<const STEP: usize>(coeff: &mut [i32; 1024]) {
    let z = _mm512_setzero_si512();
    macro_rules! s {
        ($k:literal) => {
            store_i32x16(chunk_mut(coeff, $k * STEP), z)
        };
    }
    s!(0);
    s!(1);
    s!(2);
    s!(3);
    s!(4);
    s!(5);
    s!(6);
    s!(7);
    s!(8);
    s!(9);
    s!(10);
    s!(11);
    s!(12);
    s!(13);
    s!(14);
    s!(15);
}

/// `16×32` DCT_DCT, `eob ≤ 150` (sağ yarı sıfır): dav1d `inv_txfm_add_dct_dct_16x32_8bpc.fast`.
#[allow(unused_assignments)]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
#[inline(never)]
pub(super) fn dct_dct_16x32_yarim(dst: &mut [u8], stride: usize, coeff: &mut [i32; 1024]) {
    let mut d = hedef::<32, 16>(dst, stride, 0);
    let idx = cift_idx();
    macro_rules! ld {
        ($xa:literal, $xb:literal) => {
            _mm512_mulhrs_epi16(
                _mm512_permutex2var_epi16(
                    load_i32x16(chunk(coeff, $xa * 32)),
                    idx,
                    load_i32x16(chunk(coeff, $xb * 32)),
                ),
                _mm512_set1_epi16(2896 * 8),
            )
        };
    }
    let mut m8 = ld!(15, 1);
    let mut m9 = ld!(8, 0);
    let mut m0 = ld!(7, 9);
    let mut m7 = ld!(14, 2);
    let mut m1 = ld!(3, 13);
    let mut m3 = ld!(6, 10);
    let mut m5 = ld!(11, 5);
    let mut m6 = ld!(12, 4);
    let mut m2: __m512i;
    let mut m4: __m512i;
    // idct_16x16.main2 (tam 16 girdi)
    m8 = mul5!(m8, 401, 4076); // t8a t15a
    m0 = mul5!(m0, 3166, 2598); // t9a t14a
    m5 = mul5!(m5, 1931, 3612); // t10a t13a
    m1 = mul5!(m1, 3920, 1189); // t11a t12a
    m7 = mul5!(m7, 799, 4017); // t4a t7a
    m3 = mul5!(m3, 3406, 2276); // t5a t6a
    idct16_main4!(m0, m1, m2, m3, m4, m5, m6, m7, m8, m9);
    // ara tur kaydırması + devrik (dav1d `.fast`)
    let s3 = bc16(&INT_SHUF3);
    let s4 = bc16(&INT_SHUF4);
    let m11 = _mm512_set1_epi16(16384);
    m0 = _mm512_mulhrs_epi16(_mm512_shuffle_epi8(m0, s3), m11);
    m1 = _mm512_mulhrs_epi16(_mm512_shuffle_epi8(m1, s4), m11);
    m2 = _mm512_mulhrs_epi16(_mm512_shuffle_epi8(m2, s3), m11);
    m3 = _mm512_mulhrs_epi16(_mm512_shuffle_epi8(m3, s4), m11);
    m4 = _mm512_mulhrs_epi16(_mm512_shuffle_epi8(m4, s3), m11);
    m5 = _mm512_mulhrs_epi16(_mm512_shuffle_epi8(m5, s4), m11);
    m6 = _mm512_mulhrs_epi16(_mm512_shuffle_epi8(m6, s3), m11);
    m7 = _mm512_mulhrs_epi16(_mm512_shuffle_epi8(m7, s4), m11);
    let mut m17 = _mm512_unpackhi_epi32(m0, m1);
    m0 = _mm512_unpacklo_epi32(m0, m1);
    let m16 = _mm512_unpackhi_epi32(m2, m3);
    m2 = _mm512_unpacklo_epi32(m2, m3);
    let m18 = _mm512_unpackhi_epi32(m4, m5);
    m4 = _mm512_unpacklo_epi32(m4, m5);
    m5 = _mm512_unpackhi_epi32(m6, m7);
    m6 = _mm512_unpacklo_epi32(m6, m7);
    m1 = _mm512_inserti64x4::<1>(m0, _mm512_castsi512_si256(m2));
    m3 = _mm512_shuffle_i32x4::<0xEE>(m0, m2);
    m2 = _mm512_inserti64x4::<1>(m4, _mm512_castsi512_si256(m6));
    m4 = _mm512_shuffle_i32x4::<0xEE>(m4, m6);
    let mut m15 = _mm512_inserti64x4::<1>(m17, _mm512_castsi512_si256(m16));
    m17 = _mm512_shuffle_i32x4::<0xEE>(m17, m16);
    let mut m16 = _mm512_inserti64x4::<1>(m18, _mm512_castsi512_si256(m5));
    let mut m18 = _mm512_shuffle_i32x4::<0xEE>(m18, m5);
    m0 = _mm512_shuffle_i32x4::<0x88>(m1, m2); //  0  2
    m1 = _mm512_shuffle_i32x4::<0xDD>(m1, m2); //  4  6
    m2 = _mm512_shuffle_i32x4::<0x88>(m3, m4); //  8 10
    m3 = _mm512_shuffle_i32x4::<0xDD>(m3, m4); // 12 14
    let mut m14 = _mm512_shuffle_i32x4::<0x88>(m15, m16); //  1  3
    m15 = _mm512_shuffle_i32x4::<0xDD>(m15, m16); //  5  7
    m16 = _mm512_shuffle_i32x4::<0x88>(m17, m18); //  9 11
    let mut m17 = _mm512_shuffle_i32x4::<0xDD>(m17, m18); // 13 15
    // çift yarı: idct_16x16.main_fast5 (alt yarı sıfır)
    let z = _mm512_setzero_si512();
    m8 = _mm512_unpackhi_epi16(m0, m0);
    let mut m9 = _mm512_unpacklo_epi16(z, m0);
    m0 = _mm512_unpackhi_epi16(m3, m3);
    m5 = _mm512_unpackhi_epi16(m2, m2);
    m7 = _mm512_unpacklo_epi16(m1, m1);
    m1 = _mm512_unpackhi_epi16(m1, m1);
    m3 = _mm512_unpacklo_epi16(m3, m3);
    m6 = _mm512_unpacklo_epi16(z, m2);
    idct16_fast5!(m0, m1, m2, m3, m4, m5, m6, m7, m8, m9);
    // tek yarı: `16x32.main_oddhalf_fast`
    let mut m21 = _mm512_unpacklo_epi16(m14, m14);
    m14 = _mm512_unpackhi_epi16(m14, m14);
    m18 = _mm512_unpacklo_epi16(m15, m15);
    m15 = _mm512_unpackhi_epi16(m15, m15);
    let mut m20 = _mm512_unpacklo_epi16(m16, m16);
    m16 = _mm512_unpackhi_epi16(m16, m16);
    let mut m19 = _mm512_unpacklo_epi16(m17, m17);
    m17 = _mm512_unpackhi_epi16(m17, m17);
    oddhalf16_fast!(
        m0, m1, m2, m3, m4, m5, m6, m7, m14, m15, m16, m17, m18, m19, m20, m21
    );
    // pass2: çıkış
    let c2048 = _mm512_set1_epi16(2048);
    let perm = yukle64(&END_16X32P);
    let perm32 = _mm512_srli_epi32::<8>(perm);
    idct16x32_end!(d, 0, m0, m1, c2048, perm, perm32);
    idct16x32_end!(d, 4, m2, m3, c2048, perm, perm32);
    idct16x32_end!(d, 8, m4, m5, c2048, perm, perm32);
    idct16x32_end!(d, 12, m6, m7, c2048, perm, perm32);
    idct16x32_end!(d, 16, m14, m15, c2048, perm, perm32);
    idct16x32_end!(d, 20, m16, m17, c2048, perm, perm32);
    idct16x32_end!(d, 24, m18, m19, c2048, perm, perm32);
    idct16x32_end!(d, 28, m20, m21, c2048, perm, perm32);
    // Geçerli akışta yalnız `x < 16`, `y < 16` dolu (tarama öneki, eob <= 150): 16 satırın ilk 64 baytı.
    sifirla_satirlar_16::<32>(coeff);
}

/// `i32` satırından her sözcüğü (`i16`) çift-kopya (`w, w`) dword'lere açar (`dup16_perm`).
const DUP32_PERM: [u8; 64] = {
    let mut t = [0u8; 64];
    let mut j = 0;
    while j < 16 {
        t[4 * j] = (4 * j) as u8;
        t[4 * j + 1] = (4 * j + 1) as u8;
        t[4 * j + 2] = (4 * j) as u8;
        t[4 * j + 3] = (4 * j + 1) as u8;
        j += 1;
    }
    t
};

/// 32 noktalı satır dönüşümü (`x`, yalnız `x < 16` dolu) 16 şeritli çift-paketli ilk geçiş + devrik:
/// `idct16 main_fast` + `16x32.main_oddhalf_fast`, ardından yazmaçta devrik (`transpose_round`); 16 satırı
/// (`y = 0..16`, her biri 32 şeritli ZMM) `coeff[OUT + y * 16 ..]` içine yazar.
///
/// `ROW`: `x` başına katsayı adımı (`h`: 32 ya da 16); `RECT2`: 2:1 dikdörtgen ölçekleme (`2896/4096`) ve
/// ara yuvarlama kaydırması (`>> 1` yerine `>> 2`).
#[allow(unused_assignments)]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
#[inline(never)]
fn gecis1_x16<const ROW: usize, const RECT2: bool, const OUT: usize>(coeff: &mut [i32; 1024]) {
    let dup = yukle64(&DUP32_PERM);
    macro_rules! olcekle {
        ($v:expr) => {
            if RECT2 {
                _mm512_mulhrs_epi16($v, _mm512_set1_epi16(2896 * 8))
            } else {
                $v
            }
        };
    }
    macro_rules! satir {
        ($x:literal) => {
            load_i32x16(chunk(coeff, $x * ROW))
        };
    }
    macro_rules! cift {
        ($x:literal) => {
            olcekle!(_mm512_permutexvar_epi8(dup, satir!($x)))
        };
    }
    // çift yarı (`idct16 main_fast`), girdiler x0, x2, ..., x14
    let mut m9 = olcekle!(_mm512_slli_epi32::<16>(satir!(0)));
    let mut m6 = olcekle!(_mm512_slli_epi32::<16>(satir!(8)));
    let mut m8 = cift!(2);
    let mut m0 = cift!(14);
    let mut m5 = cift!(10);
    let mut m1 = cift!(6);
    let mut m7 = cift!(4);
    let mut m3 = cift!(12);
    let mut m2: __m512i;
    let mut m4: __m512i;
    idct16_fast5!(m0, m1, m2, m3, m4, m5, m6, m7, m8, m9);
    // tek yarı: x1, x3, ..., x15
    let mut m21 = cift!(1);
    let mut m17 = cift!(15);
    let mut m20 = cift!(9);
    let mut m15 = cift!(7);
    let mut m18 = cift!(5);
    let mut m16 = cift!(11);
    let mut m19 = cift!(13);
    let mut m14 = cift!(3);
    oddhalf16_fast!(
        m0, m1, m2, m3, m4, m5, m6, m7, m14, m15, m16, m17, m18, m19, m20, m21
    );
    let mut m8: __m512i;
    let mut m9: __m512i;
    transpose_round!(
        _mm512_set1_epi16(if RECT2 { 16384 } else { 8192 }),
        m0,
        m1,
        m2,
        m3,
        m4,
        m5,
        m6,
        m7,
        m8,
        m9,
        m14,
        m15,
        m16,
        m17,
        m18,
        m19,
        m20,
        m21
    );
    macro_rules! sk {
        ($k:literal, $v:expr) => {
            store_i32x16(chunk_mut(coeff, OUT + $k * 16), $v)
        };
    }
    sk!(1, _mm512_shuffle_i32x4::<0x88>(m14, m2));
    sk!(5, _mm512_shuffle_i32x4::<0xDD>(m14, m2));
    sk!(3, _mm512_shuffle_i32x4::<0x88>(m17, m9));
    sk!(7, _mm512_shuffle_i32x4::<0xDD>(m17, m9));
    sk!(10, _mm512_shuffle_i32x4::<0x88>(m5, m15));
    sk!(14, _mm512_shuffle_i32x4::<0xDD>(m5, m15));
    sk!(2, _mm512_shuffle_i32x4::<0x88>(m1, m18));
    sk!(6, _mm512_shuffle_i32x4::<0xDD>(m1, m18));
    sk!(4, _mm512_shuffle_i32x4::<0xDD>(m0, m3));
    sk!(0, _mm512_shuffle_i32x4::<0x88>(m0, m3));
    sk!(12, _mm512_shuffle_i32x4::<0xDD>(m21, m4));
    sk!(8, _mm512_shuffle_i32x4::<0x88>(m21, m4));
    sk!(9, _mm512_shuffle_i32x4::<0x88>(m20, m6));
    sk!(13, _mm512_shuffle_i32x4::<0xDD>(m20, m6));
    sk!(11, _mm512_shuffle_i32x4::<0x88>(m19, m7));
    sk!(15, _mm512_shuffle_i32x4::<0xDD>(m19, m7));
}

/// `32×32` DCT_DCT, `eob < 136` (alt/sağ yarılar sıfır): dav1d `inv_txfm_add_dct_dct_32x32_8bpc.fast`.
///
/// Birinci geçiş 16 şeritli çift-paketli + devrik yazmaçta ([`gecis1_x16`]); ikinci geçiş 32 şeritli
/// ZMM (`idct32_yaz_z32_half_from_coeff`).
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
#[inline(never)]
pub(super) fn dct_dct_32x32_ceyrek(dst: &mut [u8], stride: usize, coeff: &mut [i32; 1024]) {
    gecis1_x16::<32, false, 256>(coeff);
    idct32_yaz_z32_half_from_coeff::<256, 0>(dst, stride, 0, coeff);
    sifirla_katsayi::<512>(coeff);
}

/// `32×16` DCT_DCT, `eob <= 150` (`x >= 16` sıfır): dav1d `inv_txfm_add_dct_dct_32x16_8bpc.fast`.
///
/// Birinci geçiş [`gecis1_x16`] (16 şeritli çift-paketli + yazmaçta devrik), ikinci geçiş 32 şeritli ZMM
/// `idct16` (`y`: 16 giriş, hepsi olası dolu).
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
#[inline(never)]
pub(super) fn dct_dct_32x16_yarim(dst: &mut [u8], stride: usize, coeff: &mut [i32; 1024]) {
    gecis1_x16::<16, true, 256>(coeff);
    let mut d = hedef::<16, 32>(dst, stride, 0);
    macro_rules! ld {
        ($k:literal) => {
            load_i32x16(chunk(coeff, 256 + $k * 16))
        };
    }
    let (mut r0, mut r1, mut r2, mut r3, mut r4, mut r5, mut r6, mut r7) = (
        ld!(0),
        ld!(1),
        ld!(2),
        ld!(3),
        ld!(4),
        ld!(5),
        ld!(6),
        ld!(7),
    );
    let (mut r8, mut r9, mut r10, mut r11, mut r12, mut r13, mut r14, mut r15) = (
        ld!(8),
        ld!(9),
        ld!(10),
        ld!(11),
        ld!(12),
        ld!(13),
        ld!(14),
        ld!(15),
    );
    idct16_v!(
        z32, r0, r1, r2, r3, r4, r5, r6, r7, r8, r9, r10, r11, r12, r13, r14, r15
    );
    round_p2_16_v!(
        z32, r0, r1, r2, r3, r4, r5, r6, r7, r8, r9, r10, r11, r12, r13, r14, r15
    );
    ekle_yaz_z32_8_v!(&mut d, 0, r0, r1, r2, r3, r4, r5, r6, r7);
    ekle_yaz_z32_8_v!(&mut d, 8, r8, r9, r10, r11, r12, r13, r14, r15);
    sifirla_katsayi::<512>(coeff);
}

/// dav1d `deint_shuf` (128 bitlik şeritlere yayılır).
const DEINT_SHUF: [u8; 16] = [0, 1, 4, 5, 8, 9, 12, 13, 2, 3, 6, 7, 10, 11, 14, 15];

/// `ITX_MUL2X_PACK` bayrak `8` (paketsiz): `(x·[a, b] + 2048) >> 12` (dword başına tek sonuç).
macro_rules! mulp8 {
    ($x:expr, $a:expr, $b:expr) => {
        _mm512_srai_epi32::<12>(_mm512_dpwssd_epi32(rnd(), $x, kk($a, $b)))
    };
}

/// dav1d `inv_txfm_add_dct_dct_16x64_8bpc.main_oddhalf_fast` (sekiz dolu tek girdi: satır `1, 3, 5, 7, 9,
/// 11, 13, 15`, çift-kopya `(w, w)`): `idct64` tek yarısının 32 çıkışı `O[y]` (`y = 0..32`), çift-paketli
/// (`O[a]` alçak, `O[b]` yüksek sözcük); sonuç sırası `[(0,1), (3,2), (4,5), (7,6), (8,9), (11,10),
/// (12,13), (15,14), (16,17), (19,18), (20,21), (23,22), (24,25), (27,26), (28,29), (31,30)]`
/// (`idct32` çift çıkışlarıyla aynı çift sırası).
#[allow(unused_assignments, clippy::too_many_arguments)]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
#[inline(never)]
fn idct64_tek_hizli(
    r1: __m512i,
    r3: __m512i,
    r5: __m512i,
    r7: __m512i,
    r9: __m512i,
    r11: __m512i,
    r13: __m512i,
    r15: __m512i,
) -> [__m512i; 16] {
    let mut m8 = _mm512_mulhrs_epi16(r1, kx8(101, 4095)); // t32a t63a
    let mut m21 = _mm512_mulhrs_epi16(r15, kx8(-1474, 3822)); // t35a t60a
    let mut m14 = _mm512_mulhrs_epi16(r9, kx8(897, 3996)); // t36a t59a
    let mut m17 = _mm512_mulhrs_epi16(r7, kx8(-700, 4036)); // t39a t56a
    let mut m18 = _mm512_mulhrs_epi16(r5, kx8(501, 4065)); // t40a t55a
    let mut m19 = _mm512_mulhrs_epi16(r11, kx8(-1092, 3948)); // t43a t52a
    let mut m16 = _mm512_mulhrs_epi16(r13, kx8(1285, 3889)); // t44a t51a
    let mut m15 = _mm512_mulhrs_epi16(r3, kx8(-301, 4085)); // t47a t48a
    let mut m22 = m8;
    let mut m29 = m21;
    let mut m26 = m14;
    let mut m25 = m17;
    let mut m24 = m18;
    let mut m27 = m19;
    let mut m28 = m16;
    let mut m20 = m15;
    // `.main_oddhalf2`
    m8 = mul5!(m8, 401, 4076); // t33a t62a
    m21 = mul5!(m21, -4076, 401); // t34a t61a
    m14 = mul5!(m14, 3166, 2598); // t37a t58a
    m17 = mul5!(m17, -2598, 3166); // t38a t57a
    m18 = mul5!(m18, 1931, 3612); // t41a t54a
    m19 = mul5!(m19, -3612, 1931); // t42a t53a
    m16 = mul5!(m16, 3920, 1189); // t45a t50a
    m15 = mul5!(m15, -1189, 3920); // t46a t49a
    let mut m23 = _mm512_subs_epi16(m25, m26); // t36a t59a
    m25 = _mm512_adds_epi16(m25, m26); // t39a t56a
    m26 = _mm512_subs_epi16(m24, m27); // t43a t52a
    m27 = _mm512_adds_epi16(m27, m24); // t40a t55a
    m24 = _mm512_subs_epi16(m20, m28); // t44a t51a
    m20 = _mm512_adds_epi16(m20, m28); // t47a t48a
    m28 = _mm512_subs_epi16(m8, m21); // t34 t61
    m8 = _mm512_adds_epi16(m8, m21); // t33 t62
    m21 = _mm512_subs_epi16(m17, m14); // t37 t58
    m17 = _mm512_adds_epi16(m17, m14); // t38 t57
    m14 = _mm512_subs_epi16(m18, m19); // t42 t53
    m18 = _mm512_adds_epi16(m18, m19); // t41 t54
    m19 = _mm512_subs_epi16(m15, m16); // t45 t50
    m15 = _mm512_adds_epi16(m15, m16); // t46 t49
    m16 = _mm512_subs_epi16(m22, m29); // t35a t60a
    m22 = _mm512_adds_epi16(m22, m29); // t32a t63a
    m16 = ms!(m16, kk(799, 4017), kk(-4017, 799)); // t35 t60
    m28 = ms!(m28, kk(799, 4017), kk(-4017, 799)); // t34a t61a
    m23 = ms!(m23, kk(-4017, 799), kk(-799, -4017)); // t36 t59
    m21 = ms!(m21, kk(-4017, 799), kk(-799, -4017)); // t37a t58a
    m26 = ms!(m26, kk(3406, 2276), kk(-2276, 3406)); // t43 t52
    m14 = ms!(m14, kk(3406, 2276), kk(-2276, 3406)); // t42a t53a
    m24 = ms!(m24, kk(-2276, 3406), kk(-3406, -2276)); // t44 t51
    m19 = ms!(m19, kk(-2276, 3406), kk(-3406, -2276)); // t45a t50a
    m29 = _mm512_subs_epi16(m22, m25); // t39 t56
    m22 = _mm512_adds_epi16(m22, m25); // t32 t63
    m25 = _mm512_subs_epi16(m20, m27); // t40 t55
    m20 = _mm512_adds_epi16(m20, m27); // t47 t48
    m27 = _mm512_subs_epi16(m8, m17); // t38a t57a
    m8 = _mm512_adds_epi16(m8, m17); // t33a t62a
    m17 = _mm512_subs_epi16(m15, m18); // t41a t54a
    m15 = _mm512_adds_epi16(m15, m18); // t46a t49a
    m18 = _mm512_adds_epi16(m16, m23); // t35a t60a
    m16 = _mm512_subs_epi16(m16, m23); // t36a t59a
    m23 = _mm512_subs_epi16(m24, m26); // t43a t52a
    m24 = _mm512_adds_epi16(m24, m26); // t44a t51a
    m26 = _mm512_adds_epi16(m28, m21); // t34 t61
    m28 = _mm512_subs_epi16(m28, m21); // t37 t58
    m21 = _mm512_subs_epi16(m19, m14); // t42 t53
    m19 = _mm512_adds_epi16(m19, m14); // t45 t50
    m29 = mul5!(m29, 1567, 3784); // t39a t56a
    m27 = mul5!(m27, 1567, 3784); // t38 t57
    m16 = mul5!(m16, 1567, 3784); // t36 t59
    m28 = mul5!(m28, 1567, 3784); // t37a t58a
    m25 = ms!(m25, kk(-3784, 1567), kk(-1567, -3784)); // t40a t55a
    m17 = ms!(m17, kk(-3784, 1567), kk(-1567, -3784)); // t41 t54
    m23 = ms!(m23, kk(-3784, 1567), kk(-1567, -3784)); // t43 t52
    m21 = ms!(m21, kk(-3784, 1567), kk(-1567, -3784)); // t42a t53a
    let deint = bc16(&DEINT_SHUF);
    m14 = _mm512_adds_epi16(m22, m20); // t32a t63a
    m22 = _mm512_subs_epi16(m22, m20); // t47a t48a
    m20 = _mm512_subs_epi16(m8, m15); // t46 t49
    m8 = _mm512_adds_epi16(m8, m15); // t33 t62
    m15 = _mm512_adds_epi16(m18, m24); // t35 t60
    m18 = _mm512_subs_epi16(m18, m24); // t44 t51
    m24 = _mm512_subs_epi16(m26, m19); // t45a t50a
    m26 = _mm512_adds_epi16(m26, m19); // t34a t61a
    m14 = _mm512_shuffle_epi8(m14, deint);
    m8 = _mm512_shuffle_epi8(m8, deint);
    m15 = _mm512_shuffle_epi8(m15, deint);
    m26 = _mm512_shuffle_epi8(m26, deint);
    m19 = _mm512_subs_epi16(m29, m25); // t40 t55
    m25 = _mm512_adds_epi16(m25, m29); // t39 t56
    m29 = _mm512_subs_epi16(m27, m17); // t41a t54a
    m27 = _mm512_adds_epi16(m27, m17); // t38a t57a
    m17 = _mm512_subs_epi16(m16, m23); // t43a t52a
    m16 = _mm512_adds_epi16(m16, m23); // t36a t59a
    let m9 = _mm512_subs_epi16(m28, m21); // t42 t53
    m28 = _mm512_adds_epi16(m28, m21); // t37 t58
    m25 = _mm512_shuffle_epi8(m25, deint);
    m27 = _mm512_shuffle_epi8(m27, deint);
    m16 = _mm512_shuffle_epi8(m16, deint);
    m28 = _mm512_shuffle_epi8(m28, deint);
    let m13 = mulp8!(m22, 2896, 2896); // t47 t48 (`ITX_MUL2X_PACK 22, 13, 21`)
    m21 = mulp8!(m22, -2896, 2896);
    let m23 = mulp8!(m20, 2896, 2896); // t46a t49a (`ITX_MUL2X_PACK 20, 23, 22`)
    m22 = mulp8!(m20, -2896, 2896);
    m21 = _mm512_packs_epi32(m21, m22); // t47 t46a
    let m13 = _mm512_packs_epi32(m13, m23); // t48 t49a
    m22 = mulp8!(m18, 2896, 2896); // t44a t51a (`ITX_MUL2X_PACK 18, 22, 20`)
    m20 = mulp8!(m18, -2896, 2896);
    let m23 = mulp8!(m24, 2896, 2896); // t45 t50 (`ITX_MUL2X_PACK 24, 23, 18`)
    m18 = mulp8!(m24, -2896, 2896);
    m20 = _mm512_packs_epi32(m20, m18); // t44a t45
    m22 = _mm512_packs_epi32(m22, m23); // t51a t50
    m24 = mulp8!(m19, 2896, 2896); // t40a t55a (`ITX_MUL2X_PACK 19, 24, 18`)
    m18 = mulp8!(m19, -2896, 2896);
    let m23 = mulp8!(m29, 2896, 2896); // t41 t54 (`ITX_MUL2X_PACK 29, 23, 19`)
    m19 = mulp8!(m29, -2896, 2896);
    m18 = _mm512_packs_epi32(m18, m19); // t40a t41
    m24 = _mm512_packs_epi32(m24, m23); // t55a t54
    let m23 = mulp8!(m17, 2896, 2896); // t43 t52 (`ITX_MUL2X_PACK 17, 23, 19`)
    m19 = mulp8!(m17, -2896, 2896);
    let m29 = mulp8!(m9, 2896, 2896); // t42a t53a (`ITX_MUL2X_PACK 9, 29, 17`)
    m17 = mulp8!(m9, -2896, 2896);
    m19 = _mm512_packs_epi32(m19, m17); // t43 t42a
    let m23 = _mm512_packs_epi32(m23, m29); // t52 t53a
    let o24 = _mm512_unpacklo_epi64(m25, m27); // t39 t38a
    let o7 = _mm512_unpackhi_epi64(m25, m27); // t56 t57a
    let o3 = _mm512_unpackhi_epi64(m15, m26); // t60 t61a
    let o28 = _mm512_unpacklo_epi64(m15, m26); // t35 t34a
    let o4 = _mm512_unpackhi_epi64(m16, m28); // t59a t58
    let o27 = _mm512_unpacklo_epi64(m16, m28); // t36a t37
    let o0 = _mm512_unpackhi_epi64(m14, m8); // t63a t62
    let o31 = _mm512_unpacklo_epi64(m14, m8); // t32a t33
    [
        o0, o3, o4, o7, m24, m23, m22, m13, m21, m20, m19, m18, o24, o27, o28, o31,
    ]
}

/// 64 noktalı dönüşümün çeyrek yolu (16 giriş dolu, `x < 16`) 1. geçişi, 16 şeritli çift-paketli
/// (dav1d `inv_txfm_add_dct_dct_64x64_8bpc.fast`): `idct32` çift yarısı (`main_fast5` + `main_oddhalf_fast`,
/// dolu olmayan girdiler sıfır) ve [`idct64_tek_hizli`] tek yarısı çift-paketli kalır, `E ± O` toplamları
/// yuvarlanıp (`SHIFT`) açıldıktan sonra 64 konumun (`T[x]`, 16 satırlık YMM) dizisi döner.
///
/// `STR`: girdi satırı (`x`) başına katsayı adımı; `RECT2`: 2:1 dikdörtgen ölçekleme.
#[allow(unused_assignments)]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
#[inline(never)]
pub(super) fn idct64_gecis1_ceyrek<const RECT2: bool, const SHIFT: u32, const STR: usize>(
    coeff: &[i32; 1024],
) -> [__m256i; 64] {
    let dup = yukle64(&DUP32_PERM);
    let z = _mm512_setzero_si512();
    macro_rules! olcekle {
        ($v:expr) => {
            if RECT2 {
                _mm512_mulhrs_epi16($v, _mm512_set1_epi16(2896 * 8))
            } else {
                $v
            }
        };
    }
    macro_rules! satir {
        ($x:literal) => {
            load_i32x16(chunk(coeff, $x * STR))
        };
    }
    macro_rules! cift {
        ($x:literal) => {
            olcekle!(_mm512_permutexvar_epi8(dup, satir!($x)))
        };
    }
    // 32 noktalı çift yarı (`idct32` girdileri `z_k = x_{2k}`, `k < 8`): `main_fast5` + `main_oddhalf_fast`.
    let mut m9 = olcekle!(_mm512_slli_epi32::<16>(satir!(0)));
    let mut m6 = z;
    let mut m8 = cift!(4);
    let mut m0 = z;
    let mut m5 = z;
    let mut m1 = cift!(12);
    let mut m7 = cift!(8);
    let mut m3 = z;
    let mut m2: __m512i;
    let mut m4: __m512i;
    idct16_fast5!(m0, m1, m2, m3, m4, m5, m6, m7, m8, m9);
    let mut m21 = cift!(2);
    let mut m17 = z;
    let mut m20 = z;
    let mut m15 = cift!(14);
    let mut m18 = cift!(10);
    let mut m16 = z;
    let mut m19 = z;
    let mut m14 = cift!(6);
    oddhalf16_fast!(
        m0, m1, m2, m3, m4, m5, m6, m7, m14, m15, m16, m17, m18, m19, m20, m21
    );
    let e = [
        m0, m1, m2, m3, m4, m5, m6, m7, m14, m15, m16, m17, m18, m19, m20, m21,
    ];
    // 64 noktalı tek yarı: satır 1, 3, ..., 15.
    let o = idct64_tek_hizli(
        cift!(1),
        cift!(3),
        cift!(5),
        cift!(7),
        cift!(9),
        cift!(11),
        cift!(13),
        cift!(15),
    );
    let mut t = [_mm512_castsi512_si256(z); 64];
    // Çift-paketli yazmaç: her 128 bitlik şeritte alçak 4 sözcük `A` (4 satır), yüksek 4 sözcük `B`.
    let ia = _mm512_setr_epi64(0, 2, 4, 6, 0, 2, 4, 6);
    let ib = _mm512_setr_epi64(1, 3, 5, 7, 1, 3, 5, 7);
    let yuvarla = |v: __m512i| -> __m512i {
        if SHIFT == 1 {
            _mm512_mulhrs_epi16(v, _mm512_set1_epi16(16384))
        } else if SHIFT == 2 {
            _mm512_mulhrs_epi16(v, _mm512_set1_epi16(8192))
        } else {
            v
        }
    };
    macro_rules! son {
        ($($j:literal: $a:literal $b:literal),*) => {
            $({
                let (ej, oj) = (e[$j], o[$j]);
                let p = yuvarla(_mm512_adds_epi16(ej, oj));
                let m = yuvarla(_mm512_subs_epi16(ej, oj));
                t[$a] = _mm512_castsi512_si256(_mm512_permutexvar_epi64(ia, p));
                t[$b] = _mm512_castsi512_si256(_mm512_permutexvar_epi64(ib, p));
                t[63 - $a] = _mm512_castsi512_si256(_mm512_permutexvar_epi64(ia, m));
                t[63 - $b] = _mm512_castsi512_si256(_mm512_permutexvar_epi64(ib, m));
            })*
        };
    }
    son!(0: 0 1, 1: 3 2, 2: 4 5, 3: 7 6, 4: 8 9, 5: 11 10, 6: 12 13, 7: 15 14,
        8: 16 17, 9: 19 18, 10: 20 21, 11: 23 22, 12: 24 25, 13: 27 26, 14: 28 29, 15: 31 30);
    t
}

/// `32×64` DCT_DCT, `eob < 136` (alt/sağ yarılar sıfır): dav1d `inv_txfm_add_dct_dct_32x64_8bpc.fast`.
///
/// 1. geçiş [`gecis1_x16`] (16 şeritli çift-paketli `idct32` + yazmaçta devrik, 2:1 dikdörtgen ölçekleme),
/// 2. geçiş 32 şeritli ZMM `idct64` çeyrek yolu.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
#[inline(never)]
pub(super) fn dct_dct_32x64_ceyrek(dst: &mut [u8], stride: usize, coeff: &mut [i32; 1024]) {
    gecis1_x16::<32, true, 512>(coeff);
    macro_rules! u {
        ($($y:literal)*) => {
            [$(load_i32x16(chunk(coeff, 512 + $y * 16))),*]
        };
    }
    let u: [__m512i; 16] = u!(0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15);
    let ee = super::idct64_qtr_even_ee_z32(&u);
    let e = super::idct64_qtr_even_z32(&u, &ee);
    super::idct64_qtr_odd_yaz_z32(dst, stride, 0, &u, &e);
    sifirla_katsayi::<1024>(coeff);
}
