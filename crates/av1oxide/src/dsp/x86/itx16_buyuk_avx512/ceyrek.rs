//! 10 bpc idct32 çeyrek (sol-üst 8x8 sıfırdan farklı; `eob <= 35`) birinci geçişi, dav1d'nin
//! `32x8_10bpc.main_fast2` paketli düzeniyle (`src/x86/itx16_avx512.asm`) gerçeklenir.
//!
//! Düzen: bir zmm 4 adet 128 bitlik şeritten oluşur; şerit `j` iki "yuva" taşır:
//! `[a(y_{2j}, y_{2j+1}) | b(y_{2j}, y_{2j+1})]` (her biri iki `i32`). Böylece iki farklı
//! katsayı yuvasının kelebeği tek `pmulld` ile (düşük qword `c0`, yüksek qword `c1` ile) yapılır
//! ve 8 şeritli (ymm) yola göre komut sayısı yarıya iner. Sonuç satır başına 32 `i16` (64 bayt)
//! olarak, ikinci geçişin beklediği düzende yazılır.

#![forbid(unsafe_code)]

use core::arch::x86_64::{
    __m512i, _mm_setr_epi32, _mm512_add_epi32, _mm512_broadcast_i32x4, _mm512_castsi256_si512,
    _mm512_castsi512_si256, _mm512_extracti64x4_epi64, _mm512_mask_blend_epi64, _mm512_max_epi32,
    _mm512_min_epi32, _mm512_mullo_epi32, _mm512_packs_epi32, _mm512_permutex2var_epi64,
    _mm512_permutexvar_epi16, _mm512_set1_epi32, _mm512_setr_epi64, _mm512_shuffle_epi32,
    _mm512_shuffle_i32x4, _mm512_srai_epi32, _mm512_sub_epi32, _mm512_unpackhi_epi64,
    _mm512_unpacklo_epi64,
};

use super::{p1z, sakla_i32x8, sakla_i32x16, yukle_i32x8};
use crate::dsp::x86::mem::load_i16x32;

/// 128 bitlik şerit başına `[c0, c0, c1, c1]` katsayı vektörü.
macro_rules! cp {
    ($a:expr, $b:expr) => {
        _mm512_broadcast_i32x4(_mm_setr_epi32($a, $a, $b, $b))
    };
}

/// 128 bitlik şerit devriği: `(a, b, c, d)` zmm dörtlüsünden `T_j = [a.j | b.j | c.j | d.j]`.
macro_rules! serit_devrik {
    ($a:expr, $b:expr, $c:expr, $d:expr) => {{
        let t0 = _mm512_shuffle_i32x4::<0x44>($a, $b);
        let t1 = _mm512_shuffle_i32x4::<0xEE>($a, $b);
        let t2 = _mm512_shuffle_i32x4::<0x44>($c, $d);
        let t3 = _mm512_shuffle_i32x4::<0xEE>($c, $d);
        (
            _mm512_shuffle_i32x4::<0x88>(t0, t2),
            _mm512_shuffle_i32x4::<0xDD>(t0, t2),
            _mm512_shuffle_i32x4::<0x88>(t1, t3),
            _mm512_shuffle_i32x4::<0xDD>(t1, t3),
        )
    }};
}

macro_rules! kirp2 {
    ($lo:expr, $hi:expr; $($v:ident),+) => {
        $( $v = _mm512_min_epi32(_mm512_max_epi32($v, $lo), $hi); )+
    };
}

/// `(v + 2048) >> 12`
macro_rules! rs12 {
    ($v:expr, $rnd:expr) => {
        _mm512_srai_epi32::<12>(_mm512_add_epi32($v, $rnd))
    };
}

/// Sütun `k` (8 y) çiftini `[a|b]` şerit düzenine dizer.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
#[inline]
fn yuva2(a: core::arch::x86_64::__m256i, b: core::arch::x86_64::__m256i) -> __m512i {
    _mm512_permutex2var_epi64(
        _mm512_castsi256_si512(a),
        _mm512_setr_epi64(0, 8, 1, 9, 2, 10, 3, 11),
        _mm512_castsi256_si512(b),
    )
}

/// 32 noktalı idct'nin çeyrek (yalnız k = 0..7) birinci geçişi. `coeff[k * sh + y]` (y < 8)
/// girişini okur; her satır `y` için 32 `i16` sonucu eski düzende (`y * sh` ve `(8 + y) * sh`
/// konumlarında 16'şar `i16`) yazar.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
#[inline(never)]
pub(super) fn gecis1_dct32_ceyrek<const SHIFT: u32, const RECT2: bool, const BASE: usize>(
    coeff: &mut [i32; 1024],
    sh: usize,
) {
    let rnd = _mm512_set1_epi32(2048);
    let m12 = _mm512_set1_epi32(2896);
    let lo = _mm512_set1_epi32(-131_072);
    let hi = _mm512_set1_epi32(131_071);

    let x0 = yukle_i32x8(coeff, 0);
    let x1 = yukle_i32x8(coeff, sh);
    let x2 = yukle_i32x8(coeff, 2 * sh);
    let x3 = yukle_i32x8(coeff, 3 * sh);
    let x4 = yukle_i32x8(coeff, 4 * sh);
    let x5 = yukle_i32x8(coeff, 5 * sh);
    let x6 = yukle_i32x8(coeff, 6 * sh);
    let x7 = yukle_i32x8(coeff, 7 * sh);
    let mut m0 = yuva2(x0, x0);
    let mut m1 = yuva2(x4, x4);
    let mut m4 = yuva2(x2, x6);
    let mut m16 = yuva2(x1, x5);
    let mut m17 = yuva2(x7, x3);
    if RECT2 {
        m0 = p1z::olcekle_181(m0);
        m1 = p1z::olcekle_181(m1);
        m4 = p1z::olcekle_181(m4);
        m16 = p1z::olcekle_181(m16);
        m17 = p1z::olcekle_181(m17);
    }

    // --- main_fast2 (idct8 çekirdeği) ---
    let mut m8 = _mm512_mullo_epi32(m1, cp!(799, 4017)); // t4 t7
    m0 = _mm512_mullo_epi32(m0, _mm512_set1_epi32(2896)); // t0 t1
    m8 = rs12!(m8, rnd);
    m0 = rs12!(m0, rnd);
    let mut m3 = _mm512_mullo_epi32(m8, m12);
    let mut m2 = m0;
    // idct_8x8.main3
    let t = _mm512_shuffle_epi32::<0x4E>(m3);
    m3 = _mm512_add_epi32(m3, rnd);
    let mut m9 = _mm512_sub_epi32(m3, t);
    m3 = _mm512_add_epi32(m3, t);
    m9 = _mm512_srai_epi32::<12>(m9);
    m3 = _mm512_srai_epi32::<12>(m3);
    m1 = _mm512_unpackhi_epi64(m8, m3); // t7 t6
    m8 = _mm512_mask_blend_epi64(0xAA, m8, m9); // t4 t5

    let mut m6 = _mm512_mullo_epi32(m4, cp!(4076, 3920)); // t15 t12
    m4 = _mm512_mullo_epi32(m4, cp!(401, -1189)); // t9 t10
    m6 = rs12!(m6, rnd);
    m4 = rs12!(m4, rnd);
    let mut m5 = m6;
    m9 = m4;

    // --- idct_16x8.main3 ---
    m3 = _mm512_sub_epi32(m0, m1);
    m0 = _mm512_add_epi32(m0, m1);
    let mut m7 = _mm512_mullo_epi32(m5, cp!(3784, -3784));
    m5 = _mm512_mullo_epi32(m5, _mm512_set1_epi32(1567));
    m1 = _mm512_add_epi32(m2, m8);
    m2 = _mm512_sub_epi32(m2, m8);
    m8 = _mm512_mullo_epi32(m4, cp!(1567, -1567));
    m4 = _mm512_mullo_epi32(m4, _mm512_set1_epi32(3784));
    kirp2!(lo, hi; m0, m1);
    // (max ve min ayrı dizilimde de aynı sonucu verir: kirp2 clamp'tir)
    m7 = _mm512_add_epi32(m7, rnd);
    m5 = _mm512_add_epi32(m5, rnd);
    m7 = _mm512_add_epi32(m7, m8);
    m5 = _mm512_sub_epi32(m5, m4);
    m7 = _mm512_srai_epi32::<12>(m7); // t14a t10a
    m5 = _mm512_srai_epi32::<12>(m5); // t9a t13a
    m4 = _mm512_unpackhi_epi64(m9, m7);
    m8 = _mm512_unpacklo_epi64(m9, m5);
    m5 = _mm512_unpackhi_epi64(m6, m5);
    m6 = _mm512_unpacklo_epi64(m6, m7);
    m7 = _mm512_sub_epi32(m8, m4); // t11a t10
    m8 = _mm512_add_epi32(m8, m4); // t8a t9
    m4 = _mm512_sub_epi32(m6, m5); // t12a t13
    m6 = _mm512_add_epi32(m6, m5); // t15a t14
    kirp2!(lo, hi; m4, m7);
    m4 = _mm512_mullo_epi32(m4, m12);
    m7 = _mm512_mullo_epi32(m7, m12);
    kirp2!(lo, hi; m2, m3, m6, m8);
    m4 = _mm512_add_epi32(m4, rnd);
    m5 = _mm512_add_epi32(m4, m7);
    m4 = _mm512_sub_epi32(m4, m7);
    m4 = _mm512_srai_epi32::<12>(m4); // t11 t10a
    m5 = _mm512_srai_epi32::<12>(m5); // t12 t13a
    // m0..m6, m8 (t8a t9), m4 (t11 t10a), m5 (t12 t13a), m6 (t15a t14): dct16 çıkışlarının girdisi
    // dav1d'de bu noktada main3 sonrası yazmaçlar aynen kalır; 32x8.main3'te kullanılır.

    // --- fast2 tek-sayılı yarı (t16..t31) ---
    let mut m23 = _mm512_mullo_epi32(m16, cp!(4091, 3973)); // t16 t20
    let mut m16b = _mm512_mullo_epi32(m16, cp!(201, 995)); // t31 t27
    let mut m22 = _mm512_mullo_epi32(m17, cp!(1380, 601)); // -t19 -t25
    let mut m17b = _mm512_mullo_epi32(m17, cp!(3857, 4052)); // t28 t24
    m23 = _mm512_add_epi32(m23, rnd);
    m16b = _mm512_add_epi32(m16b, rnd);
    m17b = _mm512_add_epi32(m17b, rnd);
    m22 = _mm512_sub_epi32(rnd, m22);
    m23 = _mm512_srai_epi32::<12>(m23);
    m16b = _mm512_srai_epi32::<12>(m16b);
    m22 = _mm512_srai_epi32::<12>(m22);
    m17b = _mm512_srai_epi32::<12>(m17b);
    let mut m20 = m23;
    m9 = m16b;
    let mut m19 = m22;
    let mut m18 = m17b;
    let mut m16 = m16b;
    m17 = m17b;

    // --- 32x8.main3 ---
    let c11 = cp!(4017, 2276);
    let c10 = cp!(799, 3406);
    // dct16 çıkışları (m0..m7)
    m7 = _mm512_sub_epi32(m0, m6); // out15 out14
    m0 = _mm512_add_epi32(m0, m6);
    m6 = _mm512_sub_epi32(m1, m5);
    m1 = _mm512_add_epi32(m1, m5);
    m5 = _mm512_sub_epi32(m2, m4);
    m2 = _mm512_add_epi32(m2, m4);
    m4 = _mm512_sub_epi32(m3, m8);
    m3 = _mm512_add_epi32(m3, m8);
    // ITX_MULSUB_2D 20, 9 (c10, c11)
    {
        let a = _mm512_mullo_epi32(m20, c11);
        let b = _mm512_mullo_epi32(m9, c11);
        let n20 = _mm512_mullo_epi32(m20, c10);
        let n9 = _mm512_mullo_epi32(m9, c10);
        let n9 = _mm512_add_epi32(n9, _mm512_add_epi32(a, rnd));
        let n20 = _mm512_sub_epi32(_mm512_add_epi32(n20, rnd), b);
        m20 = _mm512_srai_epi32::<12>(n20);
        m9 = _mm512_srai_epi32::<12>(n9);
    }
    // ITX_MULSUB_2D 18, 19 (flags 2)
    {
        let a = _mm512_mullo_epi32(m18, c11);
        let b = _mm512_mullo_epi32(m19, c11);
        let n18 = _mm512_mullo_epi32(m18, c10);
        let n19 = _mm512_mullo_epi32(m19, c10);
        let a = _mm512_sub_epi32(rnd, a);
        let n19 = _mm512_sub_epi32(a, n19);
        let n18 = _mm512_sub_epi32(_mm512_add_epi32(n18, rnd), b);
        m18 = _mm512_srai_epi32::<12>(n18);
        m19 = _mm512_srai_epi32::<12>(n19);
    }
    kirp2!(lo, hi; m7, m0, m6, m1, m5, m2, m4, m3);
    let m21 = _mm512_unpackhi_epi64(m16, m20); // t20 t21a
    m16 = _mm512_unpacklo_epi64(m16, m20); // t16 t17a
    m20 = _mm512_unpacklo_epi64(m22, m19); // t19 t18a
    m22 = _mm512_unpackhi_epi64(m22, m19); // t23 t22a
    m19 = _mm512_unpacklo_epi64(m23, m9); // t31 t30a
    let mut m23 = _mm512_unpackhi_epi64(m23, m9); // t27 t26a
    m9 = _mm512_unpackhi_epi64(m17, m18); // t24 t25a
    m17 = _mm512_unpacklo_epi64(m17, m18); // t28 t29a
    let mut m21 = m21;
    m18 = _mm512_sub_epi32(m16, m20); // t19a t18
    m20 = _mm512_add_epi32(m20, m16); // t16a t17
    m16 = _mm512_sub_epi32(m19, m17); // t28a t29
    m19 = _mm512_add_epi32(m19, m17); // t31a t30
    m17 = _mm512_sub_epi32(m22, m21); // t20a t21
    m22 = _mm512_add_epi32(m22, m21); // t23a t22
    m21 = _mm512_sub_epi32(m9, m23); // t27a t26
    m23 = _mm512_add_epi32(m23, m9); // t24a t25
    kirp2!(lo, hi; m18, m16, m17, m21);
    kirp2!(lo, hi; m20, m22, m19, m23);

    // --- main4 ---
    let c11 = _mm512_set1_epi32(3784);
    let c10 = _mm512_set1_epi32(1567);
    {
        let a = _mm512_mullo_epi32(m16, c11);
        let b = _mm512_mullo_epi32(m18, c11);
        let n16 = _mm512_mullo_epi32(m16, c10);
        let n18 = _mm512_mullo_epi32(m18, c10);
        let n18 = _mm512_add_epi32(n18, _mm512_add_epi32(a, rnd));
        let n16 = _mm512_sub_epi32(_mm512_add_epi32(n16, rnd), b);
        m16 = _mm512_srai_epi32::<12>(n16);
        m18 = _mm512_srai_epi32::<12>(n18);
    }
    {
        let a = _mm512_mullo_epi32(m21, c11);
        let b = _mm512_mullo_epi32(m17, c11);
        let n21 = _mm512_mullo_epi32(m21, c10);
        let n17 = _mm512_mullo_epi32(m17, c10);
        let a = _mm512_sub_epi32(rnd, a);
        let n17 = _mm512_sub_epi32(a, n17);
        let n21 = _mm512_sub_epi32(_mm512_add_epi32(n21, rnd), b);
        m21 = _mm512_srai_epi32::<12>(n21);
        m17 = _mm512_srai_epi32::<12>(n17);
    }
    m9 = _mm512_add_epi32(m20, m22); // t16 t17a
    m20 = _mm512_sub_epi32(m20, m22); // t23 t22a
    m22 = _mm512_add_epi32(m19, m23); // t31 t30a
    m19 = _mm512_sub_epi32(m19, m23); // t24 t25a
    m23 = _mm512_sub_epi32(m16, m17); // t20a t21
    m16 = _mm512_add_epi32(m16, m17); // t19a t18
    m17 = _mm512_sub_epi32(m18, m21); // t27a t26
    m21 = _mm512_add_epi32(m21, m18); // t28a t29
    kirp2!(lo, hi; m20, m19, m23, m17);
    m19 = _mm512_mullo_epi32(m19, m12);
    m20 = _mm512_mullo_epi32(m20, m12);
    m17 = _mm512_mullo_epi32(m17, m12);
    m23 = _mm512_mullo_epi32(m23, m12);
    kirp2!(lo, hi; m22, m21, m16, m9);
    m19 = _mm512_add_epi32(m19, rnd);
    m17 = _mm512_add_epi32(m17, rnd);
    m18 = _mm512_sub_epi32(m19, m20); // t23a t22
    m19 = _mm512_add_epi32(m19, m20); // t24a t25
    m20 = _mm512_add_epi32(m17, m23); // t27 t26a
    m17 = _mm512_sub_epi32(m17, m23); // t20 t21a
    m20 = _mm512_srai_epi32::<12>(m20);
    m19 = _mm512_srai_epi32::<12>(m19);
    m18 = _mm512_srai_epi32::<12>(m18);
    m17 = _mm512_srai_epi32::<12>(m17);

    // --- çıkış: A_i = e_i + o_i, B_i = e_i - o_i; (v + r) >> SHIFT; i16'ya doyurmalı paket ---
    let r = _mm512_set1_epi32(1 << (SHIFT - 1));
    macro_rules! cikis {
        ($e:ident, $o:ident) => {{
            let e = _mm512_add_epi32($e, r);
            let a = _mm512_srai_epi32::<SHIFT>(_mm512_add_epi32(e, $o));
            let b = _mm512_srai_epi32::<SHIFT>(_mm512_sub_epi32(e, $o));
            _mm512_packs_epi32(a, b)
        }};
    }
    let p0 = cikis!(m0, m22);
    let p1 = cikis!(m1, m21);
    let p2 = cikis!(m2, m20);
    let p3 = cikis!(m3, m19);
    let p4 = cikis!(m4, m18);
    let p5 = cikis!(m5, m17);
    let p6 = cikis!(m6, m16);
    let p7 = cikis!(m7, m9);

    let (a0, a1, a2, a3) = serit_devrik!(p0, p1, p2, p3);
    let (b0, b1, b2, b3) = serit_devrik!(p4, p5, p6, p7);

    // Sözcük endeks tablosu: x -> 2 * (4 i + s) + p
    const fn tablo(p: i16) -> [i16; 32] {
        // A_i yuvaları (lo, hi) ve B_i yuvaları (lo, hi) için x
        const A: [(i16, i16); 8] = [
            (0, 1),
            (3, 2),
            (4, 5),
            (7, 6),
            (8, 9),
            (11, 10),
            (12, 13),
            (15, 14),
        ];
        const B: [(i16, i16); 8] = [
            (31, 30),
            (28, 29),
            (27, 26),
            (24, 25),
            (23, 22),
            (20, 21),
            (19, 18),
            (16, 17),
        ];
        let mut t = [0i16; 32];
        let mut i = 0;
        while i < 8 {
            let base = 8 * i as i16;
            t[A[i].0 as usize] = base + p;
            t[A[i].1 as usize] = base + 2 + p;
            t[B[i].0 as usize] = base + 4 + p;
            t[B[i].1 as usize] = base + 6 + p;
            i += 1;
        }
        t
    }
    const T0: [i16; 32] = tablo(0);
    const T1: [i16; 32] = tablo(1);
    let i0 = load_i16x32(&T0);
    let i1 = load_i16x32(&T1);

    macro_rules! yaz_satir {
        ($y:expr, $s0:expr, $s1:expr, $idx:expr) => {{
            let r = core::arch::x86_64::_mm512_permutex2var_epi16($s0, $idx, $s1);
            if BASE == 0 {
                sakla_i32x8(coeff, $y * sh, _mm512_castsi512_si256(r));
                sakla_i32x8(coeff, (8 + $y) * sh, _mm512_extracti64x4_epi64::<1>(r));
            } else {
                sakla_i32x16(coeff, BASE + 16 * $y, r);
            }
        }};
    }
    yaz_satir!(0, a0, b0, i0);
    yaz_satir!(1, a0, b0, i1);
    yaz_satir!(2, a1, b1, i0);
    yaz_satir!(3, a1, b1, i1);
    yaz_satir!(4, a2, b2, i0);
    yaz_satir!(5, a2, b2, i1);
    yaz_satir!(6, a3, b3, i0);
    yaz_satir!(7, a3, b3, i1);
}

/// Çeyrek birinci geçişin 64 bayt/satır çıktısının `coeff` içindeki tabanı (`i32` birimi);
/// `y` satırı `P64_TABAN + 16 * y` konumunda 32 `i16`. 2. geçiş yayma bölgesi (`< 768`) ile
/// çakışmaz; `sifirla_katsayi::<1024>` bölgeyi temizler.
pub(super) const P64_TABAN: usize = 768;

/// 16 satırlı blokların (`n = 512` `i32`) çeyrek birinci geçişi için 64 bayt/satır tabanı: giriş
/// (`< 128`) ve 2. geçiş yayma bölgesiyle çakışmaz, `n` içinde kalır; `sifirla_katsayi::<512>`
/// bölgeyi temizler. 512 sonrası dokunulmaz (sözleşme).
pub(super) const P64_TABAN_16: usize = 384;

/// 16 noktalı idct çeyrek (sol-üst 8x8 sıfırdan farklı; `eob <= 35`) birinci geçişi: dav1d
/// `idct_8x8.main_fast` + `idct_16x8.main_fast` + `idct_8x16.main_end2` dizisinin birebir
/// karşılığı (yuva çifti düzeni, bkz. modül belgesi). `coeff[k * sh + y]` (`k, y < 8`) girişini
/// okur; satır `y` için 16 `i16` sonucu `BASE + 8 * y` konumunda (satır başına 32 bayt,
/// 8 satır = 64 `i32`) yazar.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
#[inline(never)]
pub(in crate::dsp::x86) fn gecis1_dct16_ceyrek<
    const SHIFT: u32,
    const RECT2: bool,
    const BASE: usize,
>(
    coeff: &mut [i32; 1024],
    sh: usize,
) {
    let rnd = _mm512_set1_epi32(2048);
    let m12 = _mm512_set1_epi32(2896);
    let lo = _mm512_set1_epi32(-131_072);
    let hi = _mm512_set1_epi32(131_071);

    let x0 = yukle_i32x8(coeff, 0);
    let x1 = yukle_i32x8(coeff, sh);
    let x2 = yukle_i32x8(coeff, 2 * sh);
    let x3 = yukle_i32x8(coeff, 3 * sh);
    let x4 = yukle_i32x8(coeff, 4 * sh);
    let x5 = yukle_i32x8(coeff, 5 * sh);
    let x6 = yukle_i32x8(coeff, 6 * sh);
    let x7 = yukle_i32x8(coeff, 7 * sh);
    let mut m0 = yuva2(x0, x4);
    let mut m1 = yuva2(x2, x6);
    let mut m4 = yuva2(x1, x3);
    let mut m7 = yuva2(x7, x5);
    if RECT2 {
        m0 = p1z::olcekle_181(m0);
        m1 = p1z::olcekle_181(m1);
        m4 = p1z::olcekle_181(m4);
        m7 = p1z::olcekle_181(m7);
    }

    // --- idct_8x8.main_fast ---
    let mut m3 = _mm512_mullo_epi32(m1, cp!(4017, 3406)); // t7a t6a
    m1 = _mm512_mullo_epi32(m1, cp!(799, -2276)); // t4a t5a
    let mut m2 = _mm512_mullo_epi32(m0, cp!(2896, 3784)); // t0 t3
    m0 = _mm512_mullo_epi32(m0, cp!(2896, 1567)); // t1 t2
    m3 = rs12!(m3, rnd);
    m1 = rs12!(m1, rnd);
    m0 = rs12!(m0, rnd);
    m2 = rs12!(m2, rnd);
    let mut m8 = _mm512_unpacklo_epi64(m1, m3); // t4a t7a
    m1 = _mm512_unpackhi_epi64(m1, m3); // t5a t6a
    m3 = _mm512_sub_epi32(m8, m1); // t5 t6
    m8 = _mm512_add_epi32(m8, m1); // t4 t7
    kirp2!(lo, hi; m3);
    m1 = _mm512_unpackhi_epi64(m2, m0); // t3 t2
    m2 = _mm512_unpacklo_epi64(m2, m0); // t0 t1
    m3 = _mm512_mullo_epi32(m3, m12);
    m0 = _mm512_add_epi32(m2, m1); // dct4 out0 out1
    m2 = _mm512_sub_epi32(m2, m1); // dct4 out3 out2
    kirp2!(lo, hi; m8, m0, m2);
    // main3
    m1 = _mm512_shuffle_epi32::<0x4E>(m3);
    m3 = _mm512_add_epi32(m3, rnd);
    let m9 = _mm512_sub_epi32(m3, m1);
    m3 = _mm512_add_epi32(m3, m1);
    let m9 = _mm512_srai_epi32::<12>(m9);
    m3 = _mm512_srai_epi32::<12>(m3);
    m1 = _mm512_unpackhi_epi64(m8, m3); // t7 t6
    m8 = _mm512_mask_blend_epi64(0xAA, m8, m9); // t4 t5

    // --- idct_16x8.main_fast ---
    let mut m6 = _mm512_mullo_epi32(m4, cp!(4076, 3920)); // t15a t12a
    m4 = _mm512_mullo_epi32(m4, cp!(401, -1189)); // t8a t11a
    let mut m5 = _mm512_mullo_epi32(m7, cp!(-2598, 1931)); // t9a t10a
    m7 = _mm512_mullo_epi32(m7, cp!(3166, 3612)); // t14a t13a
    m4 = rs12!(m4, rnd);
    m6 = rs12!(m6, rnd);
    m5 = rs12!(m5, rnd);
    m7 = rs12!(m7, rnd);
    let m9 = _mm512_add_epi32(m4, m5); // t8 t11
    m4 = _mm512_sub_epi32(m4, m5); // t9 t10
    m5 = _mm512_sub_epi32(m6, m7); // t14 t13
    m6 = _mm512_add_epi32(m6, m7); // t15 t12
    kirp2!(lo, hi; m5, m4, m6);
    let mut m9 = m9;
    kirp2!(lo, hi; m9);
    m3 = _mm512_sub_epi32(m0, m1); // dct8 out7 out6
    m0 = _mm512_add_epi32(m0, m1); // dct8 out0 out1
    m7 = _mm512_mullo_epi32(m5, cp!(3784, -3784));
    m5 = _mm512_mullo_epi32(m5, _mm512_set1_epi32(1567));
    m1 = _mm512_add_epi32(m2, m8); // dct8 out3 out2
    m2 = _mm512_sub_epi32(m2, m8); // dct8 out4 out5
    m8 = _mm512_mullo_epi32(m4, cp!(1567, -1567));
    m4 = _mm512_mullo_epi32(m4, _mm512_set1_epi32(3784));
    kirp2!(lo, hi; m0, m1);
    m7 = _mm512_add_epi32(m7, rnd);
    m5 = _mm512_add_epi32(m5, rnd);
    m7 = _mm512_add_epi32(m7, m8);
    m5 = _mm512_sub_epi32(m5, m4);
    m7 = _mm512_srai_epi32::<12>(m7); // t14a t10a
    m5 = _mm512_srai_epi32::<12>(m5); // t9a t13a
    m4 = _mm512_unpackhi_epi64(m9, m7);
    m8 = _mm512_unpacklo_epi64(m9, m5);
    m5 = _mm512_unpackhi_epi64(m6, m5);
    m6 = _mm512_unpacklo_epi64(m6, m7);
    m7 = _mm512_sub_epi32(m8, m4); // t11a t10
    m8 = _mm512_add_epi32(m8, m4); // t8a t9
    m4 = _mm512_sub_epi32(m6, m5); // t12a t13
    m6 = _mm512_add_epi32(m6, m5); // t15a t14
    kirp2!(lo, hi; m4, m7);
    m4 = _mm512_mullo_epi32(m4, m12);
    m7 = _mm512_mullo_epi32(m7, m12);
    kirp2!(lo, hi; m2, m3, m6, m8);
    m4 = _mm512_add_epi32(m4, rnd);
    m5 = _mm512_add_epi32(m4, m7);
    m4 = _mm512_sub_epi32(m4, m7);
    m4 = _mm512_srai_epi32::<12>(m4); // t11 t10a
    m5 = _mm512_srai_epi32::<12>(m5); // t12 t13a

    // --- idct_8x16.main_end2 ---
    let r = _mm512_set1_epi32(1 << (SHIFT - 1));
    m0 = _mm512_add_epi32(m0, r);
    m1 = _mm512_add_epi32(m1, r);
    m2 = _mm512_add_epi32(m2, r);
    m3 = _mm512_add_epi32(m3, r);
    m7 = _mm512_sub_epi32(m0, m6); // out15 out14
    m0 = _mm512_add_epi32(m0, m6); // out0 out1
    m6 = _mm512_sub_epi32(m1, m5); // out12 out13
    m1 = _mm512_add_epi32(m1, m5); // out3 out2
    m5 = _mm512_sub_epi32(m2, m4); // out11 out10
    m2 = _mm512_add_epi32(m2, m4); // out4 out5
    m4 = _mm512_sub_epi32(m3, m8); // out8 out9
    m3 = _mm512_add_epi32(m3, m8); // out7 out6
    macro_rules! kay {
        ($($v:ident),+) => { $( $v = _mm512_srai_epi32::<SHIFT>($v); )+ };
    }
    kay!(m0, m1, m2, m3, m4, m5, m6, m7);
    let p0 = _mm512_packs_epi32(m0, m1); // 0 1 3 2
    let p1 = _mm512_packs_epi32(m2, m3); // 4 5 7 6
    let p2 = _mm512_packs_epi32(m4, m5); // 8 9 11 10
    let p3 = _mm512_packs_epi32(m6, m7); // 12 13 15 14
    let (t0, t1, t2, t3) = serit_devrik!(p0, p1, p2, p3);

    // T_j dword sırası (0 1 3 2 4 5 7 6 ...): satır çifti (2j, 2j+1) = [düşük sözcükler | yüksek]
    const fn endeks() -> [i16; 32] {
        let mut t = [0i16; 32];
        let mut o = 0;
        while o < 16 {
            let pos = (o ^ ((o >> 1) & 1)) as i16;
            t[o] = 2 * pos;
            t[16 + o] = 2 * pos + 1;
            o += 1;
        }
        t
    }
    const IDX: [i16; 32] = endeks();
    let idx = load_i16x32(&IDX);
    sakla_i32x16(coeff, BASE, _mm512_permutexvar_epi16(idx, t0));
    sakla_i32x16(coeff, BASE + 16, _mm512_permutexvar_epi16(idx, t1));
    sakla_i32x16(coeff, BASE + 32, _mm512_permutexvar_epi16(idx, t2));
    sakla_i32x16(coeff, BASE + 48, _mm512_permutexvar_epi16(idx, t3));
}

/// 16 noktalı çeyrek birinci geçişin satır-ardışık çıktı tabanı (`i32` birimi; 8 satır x 8).
/// Giriş (`< 232`) ve 2. geçiş yayma bölgesiyle (`< 296`) çakışmaz, `n = 512` içinde kalır;
/// `sifirla_katsayi::<512>` bölgeyi temizler.
pub(super) const P16_TABAN: usize = 448;

/// 16x16 (`n = 256`) için aynı çıktı tabanı: giriş (`< 120`) ve `n` içinde kalır.
pub(in crate::dsp::x86) const P16_TABAN_256: usize = 192;
