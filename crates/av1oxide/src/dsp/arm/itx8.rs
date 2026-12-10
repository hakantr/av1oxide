//! `aarch64` NEON 8 bpc ters dönüşüm + ekleme: `i16` doyurmalı düzen (dav1d `src/arm/64/itx.S`).
//!
//! ## Yöntem
//!
//! dav1d 1.5.5 `itx.S`'in 8 bpc düzeni: katsayılar `int16` şeritlerde, kelebek çarpımları
//! `smull` / `smlal` (32 bit, tam) + `sqrshrn #12` (yuvarlamalı, doyurmalı daraltma),
//! toplamalar `sqadd` / `sqsub`. Her çekirdek `itx.S`'teki makronun işlem sırasını birebir
//! izler (aynı doyurma noktaları), böylece çıktı dav1d ARM asm'iyle her girdide aynıdır.
//! 10 / 12 bpc ve henüz taşınmamış boyutlar `i32` yolunda ([`super::itx`]) kalır.
//!
//! ## Doğruluk kanıtı (8 bpc, uyumlu girdi → dav1d C / skaler ile bit-birebir)
//!
//! 1. **Girdi aralığı.** Çözücü katsayıyı `dq_sat = min(dq, cf_max + sign)`, `cf = ±dq_sat`
//!    ile kırpar (`decode/coef.rs::dequant_block`, dav1d `recon_tmpl.c:636`); 8 bpc'de
//!    `cf_max = 32767` → `cf ∈ [−32768, 32767]` = `int16`. Yüklemedeki `sqxtn` bu aralıkta
//!    kayıpsızdır.
//! 2. **Ara değer sınırı.** AV1 §7.13.3 (2D ters dönüşüm süreci): satır dönüşümünde `T[]`'ye
//!    yazılan her değerin `BitDepth + 8` bit, sütun dönüşümünde `Max(BitDepth + 6, 16)` bit
//!    işaretli tamsayıya sığması **bit akışı uyumluluk şartıdır**; 8 bpc'de ikisi de 16 bit.
//!    Kelebek çıktıları (`B()` / ölçekli toplamlar) bu `T[]` değerleridir.
//! 3. **Sonuç.** Uyumlu akışta hiçbir ara değer `int16` dışına çıkmaz; dolayısıyla
//!    `sqrshrn` / `sqadd` / `sqsub` / `sqrdmulh` doyurması hiç devreye girmez ve her işlem
//!    C'nin `int` aritmetiğiyle aynı değeri verir. C'nin aşama kırpmaları (`CLIP`, satır /
//!    sütun `iclip` = `[INT16_MIN, INT16_MAX]`) bu değerlerde etkisizdir.
//! 4. **Çarpım eşdeğerliği.** `smull` / `smlal` 32 bitte tamdır (`|x·c| ≤ 2^15 · 4096`);
//!    `sqrshrn #12` = `(x + 2048) >> 12`; `sqrdmulh(x, c·8)` = `(x·c + 2048) >> 12`
//!    (`2896·8` → `(x·181 + 128) >> 8`, `(5793 − 4096)·8` → identity4 artığı).
//! 5. **asm kısayolları.** (a) 8×8 / 8×16'da özdeşlik ilk geçişi `sqshl #1` ile ara
//!    `srshr #1` birbirini götürür; ikisi de atlanır. `|x| < 2^14` iken (uyumlu girdide ara
//!    değer sınırı gereği) `srshr(sqshl(x, 1), 1) = x` olduğundan sonuç değişmez.
//!    (b) 16×16 / 8×16 / 4×16'da `eob < eob_half` iken, 32'lik ailede `eob` dilim eşiklerinin
//!    (`eob_32x32` / `eob_16x32` / `eob_8x32`; 64'lük ailede de aynı tablolar) altındaki 8'lik
//!    gruplar okunmaz. 64'lük ailede `in[32 …]` hiç okunmaz (katsayılar en çok 32×32).
//!    Uyumlu akışta tarama sırası gereği o katsayılar sıfırdır ve sıfırın dönüşümü sıfırdır.
//!    Katsayı tamponu her durumda tamamen sıfırlanır.
//! 6. **Uyumsuz girdi** (ör. `±cf_max` uç desenleri): sonuç dav1d C'den farklı olabilir;
//!    hedef dav1d ARM asm davranışıdır (proje ilkesi). Her durumda panik yoktur, piksel
//!    `[0, 255]`'tedir ve katsayı sıfırlama sözleşmesi korunur.
//!
//! Doğrulama: `tests/itx_arm64.rs` (C oracle small / large ile birebir; extreme küme dav1d ARM
//! asm çıktısıyla birebir; ileri dönüşümle üretilen geçerli katsayılarla skalerle birebir).

#![forbid(unsafe_code)]

use core::arch::aarch64::*;

use super::giris::{load_i32x4, store_i32x4};
use crate::dsp::arm::mem::{
    chunk, chunk_mut, load_i16x8, load_u8x8, load_u8x16, store_u8x8, store_u8x16,
};

/// 1B tür kodu (`const` parametre): DCT.
pub(super) const DCT: u8 = 0;
/// ADST.
pub(super) const ADST: u8 = 1;
/// flipADST.
pub(super) const FLIP: u8 = 2;
/// Özdeşlik.
pub(super) const IDEN: u8 = 3;

/// `TxSize` dizinleri (`dsp::itx::TxSize::index`).
pub(super) const T4X4: usize = 0;
/// `TX_8X8`.
pub(super) const T8X8: usize = 1;
/// `TX_16X16`.
pub(super) const T16X16: usize = 2;
/// `TX_4X8` (`w = 4`, `h = 8`).
pub(super) const T4X8: usize = 5;
/// `TX_8X4`.
pub(super) const T8X4: usize = 6;
/// `TX_8X16` (`w = 8`, `h = 16`).
pub(super) const T8X16: usize = 7;
/// `TX_16X8`.
pub(super) const T16X8: usize = 8;
/// `TX_4X16` (`w = 4`, `h = 16`). `TX_16X4` (14) `govde` seçiminde son koldur.
pub(super) const T4X16: usize = 13;
/// `TX_32X32`.
pub(super) const T32X32: usize = 3;
/// `TX_16X32` (`w = 16`, `h = 32`).
pub(super) const T16X32: usize = 9;
/// `TX_32X16`.
pub(super) const T32X16: usize = 10;
/// `TX_8X32` (`w = 8`, `h = 32`).
pub(super) const T8X32: usize = 15;
/// `TX_32X8`.
pub(super) const T32X8: usize = 16;
/// `TX_64X64`.
pub(super) const T64X64: usize = 4;
/// `TX_32X64` (`w = 32`, `h = 64`).
pub(super) const T32X64: usize = 11;
/// `TX_64X32`.
pub(super) const T64X32: usize = 12;
/// `TX_16X64` (`w = 16`, `h = 64`).
pub(super) const T16X64: usize = 17;
/// `TX_64X16`.
pub(super) const T64X16: usize = 18;

/// `identity16` / `identity_8x16_shift*` çarpanı: `2·(5793 − 4096)·8`.
const IDEN16: i16 = 2 * (5793 - 4096) * 8;
/// `identity4` / `identity_8x4_shift1` çarpanı: `(5793 − 4096)·8`.
const IDEN4: i16 = (5793 - 4096) * 8;

// `itx.S` `.4h` / `.8h` ortak 1B dönüşümleri, makro gövdesi olarak: her çağrı yerinde satır içi
// açılır (iki çağrı noktalı büyük işlevlerin `[V; N]` dizilerini yığından geçirmesini önler).
// Çağrı yeri yardımcıları blok içi `use h4::*` / `use h8::*` ile bağlar (`h4!` / `h8!`).
// Şeritler bağımsızdır; her işlem dav1d makrosunun komutuyla aynı şerit anlamını taşır
// (`ml!` = `smull_smlal` + `sqrshrn #12`, `mls!` = `smull_smlsl` + `sqrshrn #12`).
// Dönüşüm makroları katsayı yazmaçlarını ilk argüman `$k` ile alır (makro hijyeni: yerel
// değişken makro gövdesinden görünmez); çağıran işlev `let kt = katsayi(…);` ile bir kez yükler.

/// Kelebek katsayıları (dav1d `idct_coeffs` + `iadst*_coeffs` + `neg` yerine eksi değerler):
/// beş `.8h` yazmacı. Çarpmalar şerit indeksli (`smull v.4s, v.4h, vK.h[i]`), dav1d gibi.
const KATSAYI: [i16; 40] = [
    2896, 1567, 3784, 799, 4017, 3406, 2276, 401, 4076, 3166, 2598, 1931, 3612, 3920, 1189, 201,
    4091, 3035, 2751, 1751, 3703, 3857, 1380, 995, 3973, 3513, 2106, 2440, 3290, 4052, 601, -4017,
    -3784, -3406, -2276, -1567, -799, 0, 0, 0,
];

/// `c`'nin tablodaki yeri: (yazmaç, şerit). Tabloda yoksa derleme hatası.
const fn yer(c: i16) -> (usize, i32) {
    let mut i = 0;
    while i < KATSAYI.len() {
        if KATSAYI[i] == c {
            return (i / 8, (i % 8) as i32);
        }
        i += 1;
    }
    panic!("katsayı tabloda yok");
}

/// Katsayı yazmaçları. `black_box`: LLVM tabloyu sabit vektöre katlayıp her çarpma için
/// `mov` + `dup` kurmasın; yazmaçlar bir kez yüklenir, çarpmalar şerit indeksli kalır.
#[target_feature(enable = "neon")]
#[inline]
fn katsayi(gerek: bool) -> [int16x8_t; 5] {
    if !gerek {
        // `IDTX`: kelebek yok, yükleme de yok (`gerek` sabit katlanır).
        return [vdupq_n_s16(0); 5];
    }
    core::hint::black_box([0, 1, 2, 3, 4].map(|i| load_i16x8(chunk(&KATSAYI, 8 * i))))
}

/// Yalnız ilk yazmacı (`idct4` / `idct8` sabitleri) `black_box` ile yükler; kalanlar düz sabit
/// (kullanılmazlar). 4x4'te beş yazmacın yığından geçmesi dönüşümün kendisi kadar sürer.
#[target_feature(enable = "neon")]
#[inline]
fn katsayi1(gerek: bool) -> [int16x8_t; 5] {
    if !gerek {
        return [vdupq_n_s16(0); 5];
    }
    let k0 = core::hint::black_box(load_i16x8(chunk(&KATSAYI, 0)));
    [k0, k0, k0, k0, k0]
}

/// `smull_smlal` + `sqrshrn #12`, şerit indeksli: `sat16((a·ca + b·cb + 2048) >> 12)`.
macro_rules! ml {
    ($k:ident, $a:expr, $ca:expr, $b:expr, $cb:expr) => {
        mlq::<{ yer($ca).1 }, { yer($cb).1 }>($a, $k[yer($ca).0], $b, $k[yer($cb).0])
    };
}

/// `smull_smlsl` + `sqrshrn #12`, şerit indeksli: `sat16((a·ca − b·cb + 2048) >> 12)`.
macro_rules! mls {
    ($k:ident, $a:expr, $ca:expr, $b:expr, $cb:expr) => {
        mlsq::<{ yer($ca).1 }, { yer($cb).1 }>($a, $k[yer($ca).0], $b, $k[yer($cb).0])
    };
}

/// `idct_4`: `v0.h = {2896, 2896·8, 1567, 3784}`.
macro_rules! idct4 {
    ($k:ident, $r:expr) => {{
        let [r0, r1, r2, r3] = $r;
        let v6 = ml!($k, r1, 3784, r3, 1567);
        let v7 = mls!($k, r1, 1567, r3, 3784);
        let v2 = ml!($k, r0, 2896, r2, 2896);
        let v3 = mls!($k, r0, 2896, r2, 2896);
        [qadd(v2, v6), qadd(v3, v7), qsub(v3, v7), qsub(v2, v6)]
    }};
}

/// 4 noktalı 1B dönüşüm (`T` = [`DCT`] / [`ADST`] / [`FLIP`] / [`IDEN`]); özdeşlik
/// `inv_identity_*_x4` = `x + sqrdmulh(x, (5793 − 4096)·8)`, doyurmalı.
macro_rules! tx4 {
    ($k:ident, $t:expr, $r:expr) => {{
        let r = $r;
        match $t {
            DCT => idct4!($k, r),
            ADST => iadst4::<false>(r),
            FLIP => iadst4::<true>(r),
            _ => r.map(|x| qadd(x, rdmulh(x, IDEN4))),
        }
    }};
}

/// `idct_8`: `v0.h[4..8] = {799, 4017, 3406, 2276}`.
macro_rules! idct8 {
    ($k:ident, $r:expr) => {{
        let r = $r;
        let [e0, e1, e2, e3] = kirp(idct4!($k, [r[0], r[2], r[4], r[6]]));
        let t4a = mls!($k, r[1], 799, r[7], 4017);
        let t7a = ml!($k, r[1], 4017, r[7], 799);
        let t5a = mls!($k, r[5], 3406, r[3], 2276);
        let t6a = ml!($k, r[5], 2276, r[3], 3406);
        let [t4, t5a, t7, t6a] = kirp([
            qadd(t4a, t5a),
            qsub(t4a, t5a),
            qadd(t7a, t6a),
            qsub(t7a, t6a),
        ]);
        let t5 = mls!($k, t6a, 2896, t5a, 2896);
        let t6 = ml!($k, t6a, 2896, t5a, 2896);
        [
            qadd(e0, t7),
            qadd(e1, t6),
            qadd(e2, t5),
            qadd(e3, t4),
            qsub(e3, t4),
            qsub(e2, t5),
            qsub(e1, t6),
            qsub(e0, t7),
        ]
    }};
}

/// `iadst_8`: `iadst8_coeffs` + `idct_coeffs`; `$ters` = flipADST (çıkış sırası ters).
macro_rules! iadst8 {
    ($k:ident, $ters:expr, $r:expr) => {{
        let r = $r;
        let t0a = ml!($k, r[7], 4076, r[0], 401);
        let t1a = mls!($k, r[7], 401, r[0], 4076);
        let t2a = ml!($k, r[5], 3612, r[2], 1931);
        let t3a = mls!($k, r[5], 1931, r[2], 3612);
        let t4a = ml!($k, r[3], 2598, r[4], 3166);
        let t5a = mls!($k, r[3], 3166, r[4], 2598);
        let t6a = ml!($k, r[1], 1189, r[6], 3920);
        let t7a = mls!($k, r[1], 3920, r[6], 1189);

        let [t0, t4, t1, t5, t2, t6, t3, t7] = kirp([
            qadd(t0a, t4a),
            qsub(t0a, t4a),
            qadd(t1a, t5a),
            qsub(t1a, t5a),
            qadd(t2a, t6a),
            qsub(t2a, t6a),
            qadd(t3a, t7a),
            qsub(t3a, t7a),
        ]);

        let t4a = ml!($k, t4, 3784, t5, 1567);
        let t5a = mls!($k, t4, 1567, t5, 3784);
        let t6a = mls!($k, t7, 3784, t6, 1567);
        let t7a = ml!($k, t7, 1567, t6, 3784);

        let o0 = qadd(t0, t2);
        let o7 = qneg(qadd(t1, t3));
        let o1 = qneg(qadd(t4a, t6a));
        let o6 = qadd(t5a, t7a);
        let [t2, t3, t6, t7] = kirp([qsub(t0, t2), qsub(t1, t3), qsub(t4a, t6a), qsub(t5a, t7a)]);

        let o3 = qneg(ml!($k, t2, 2896, t3, 2896));
        let o4 = mls!($k, t2, 2896, t3, 2896);
        let o5 = qneg(mls!($k, t6, 2896, t7, 2896));
        let o2 = ml!($k, t6, 2896, t7, 2896);
        if $ters {
            [o7, o6, o5, o4, o3, o2, o1, o0]
        } else {
            [o0, o1, o2, o3, o4, o5, o6, o7]
        }
    }};
}

/// 8 noktalı 1B dönüşüm (`inv_identity_*_x8` = `sqshl #1`).
macro_rules! tx8 {
    ($k:ident, $t:expr, $r:expr) => {{
        let r = $r;
        match $t {
            DCT => idct8!($k, r),
            ADST => iadst8!($k, false, r),
            FLIP => iadst8!($k, true, r),
            _ => r.map(|x| qshl1(x)),
        }
    }};
}

/// `idct_16`: `v1.h = {401, 4076, 3166, 2598, 1931, 3612, 3920, 1189}`. `t10a` dav1d'de 32 bitte
/// `neg` edilip daraltılır: `sqrshrn(−(a·3784 + b·1567))` = `ml(a, −3784, b, −1567)`.
macro_rules! idct16 {
    ($k:ident, $r:expr) => {{
        let r = $r;
        let e = kirp(idct8!(
            $k,
            [r[0], r[2], r[4], r[6], r[8], r[10], r[12], r[14]]
        ));
        let t8a = mls!($k, r[1], 401, r[15], 4076);
        let t15a = ml!($k, r[1], 4076, r[15], 401);
        let t9a = mls!($k, r[9], 3166, r[7], 2598);
        let t14a = ml!($k, r[9], 2598, r[7], 3166);
        let t10a = mls!($k, r[5], 1931, r[11], 3612);
        let t13a = ml!($k, r[5], 3612, r[11], 1931);
        let t11a = mls!($k, r[13], 3920, r[3], 1189);
        let t12a = ml!($k, r[13], 1189, r[3], 3920);

        let [t9, t8, t14, t15, t10, t11, t12, t13] = kirp([
            qsub(t8a, t9a),
            qadd(t8a, t9a),
            qsub(t15a, t14a),
            qadd(t15a, t14a),
            qsub(t11a, t10a),
            qadd(t11a, t10a),
            qadd(t12a, t13a),
            qsub(t12a, t13a),
        ]);

        let t9a = mls!($k, t14, 1567, t9, 3784);
        let t14a = ml!($k, t14, 3784, t9, 1567);
        let t13a = mls!($k, t13, 1567, t10, 3784);
        let t10a = ml!($k, t13, -3784, t10, -1567);

        let [t11a, t8a, t12a, t15a, t9, t10, t13, t14] = kirp([
            qsub(t8, t11),
            qadd(t8, t11),
            qsub(t15, t12),
            qadd(t15, t12),
            qadd(t9a, t10a),
            qsub(t9a, t10a),
            qsub(t14a, t13a),
            qadd(t14a, t13a),
        ]);

        let t11 = mls!($k, t12a, 2896, t11a, 2896);
        let t12 = ml!($k, t12a, 2896, t11a, 2896);
        let t10a = mls!($k, t13, 2896, t10, 2896);
        let t13a = ml!($k, t13, 2896, t10, 2896);
        [
            qadd(e[0], t15a),
            qadd(e[1], t14),
            qadd(e[2], t13a),
            qadd(e[3], t12),
            qadd(e[4], t11),
            qadd(e[5], t10a),
            qadd(e[6], t9),
            qadd(e[7], t8a),
            qsub(e[7], t8a),
            qsub(e[6], t9),
            qsub(e[5], t10a),
            qsub(e[4], t11),
            qsub(e[3], t12),
            qsub(e[2], t13a),
            qsub(e[1], t14),
            qsub(e[0], t15a),
        ]
    }};
}

/// `iadst_16`: `iadst16_coeffs` + `idct_coeffs`; `$ters` = flipADST.
macro_rules! iadst16 {
    ($k:ident, $ters:expr, $r:expr) => {{
        let r = $r;
        let t0 = ml!($k, r[15], 4091, r[0], 201);
        let t1 = mls!($k, r[15], 201, r[0], 4091);
        let t2 = ml!($k, r[13], 3973, r[2], 995);
        let t3 = mls!($k, r[13], 995, r[2], 3973);
        let t4 = ml!($k, r[11], 3703, r[4], 1751);
        let t5 = mls!($k, r[11], 1751, r[4], 3703);
        let t6 = ml!($k, r[9], 3290, r[6], 2440);
        let t7 = mls!($k, r[9], 2440, r[6], 3290);
        let t8 = ml!($k, r[7], 2751, r[8], 3035);
        let t9 = mls!($k, r[7], 3035, r[8], 2751);
        let t10 = ml!($k, r[5], 2106, r[10], 3513);
        let t11 = mls!($k, r[5], 3513, r[10], 2106);
        let t12 = ml!($k, r[3], 1380, r[12], 3857);
        let t13 = mls!($k, r[3], 3857, r[12], 1380);
        let t14 = ml!($k, r[1], 601, r[14], 4052);
        let t15 = mls!($k, r[1], 4052, r[14], 601);

        let [
            t8a,
            t0a,
            t9a,
            t1a,
            t2a,
            t10a,
            t3a,
            t11a,
            t4a,
            t12a,
            t5a,
            t13a,
            t6a,
            t14a,
            t7a,
            t15a,
        ] = kirp([
            qsub(t0, t8),
            qadd(t0, t8),
            qsub(t1, t9),
            qadd(t1, t9),
            qadd(t2, t10),
            qsub(t2, t10),
            qadd(t3, t11),
            qsub(t3, t11),
            qadd(t4, t12),
            qsub(t4, t12),
            qadd(t5, t13),
            qsub(t5, t13),
            qadd(t6, t14),
            qsub(t6, t14),
            qadd(t7, t15),
            qsub(t7, t15),
        ]);

        let t8 = ml!($k, t8a, 4017, t9a, 799);
        let t9 = mls!($k, t8a, 799, t9a, 4017);
        let t10 = ml!($k, t10a, 2276, t11a, 3406);
        let t11 = mls!($k, t10a, 3406, t11a, 2276);
        let t12 = mls!($k, t13a, 4017, t12a, 799);
        let t13 = ml!($k, t13a, 799, t12a, 4017);
        let t14 = mls!($k, t15a, 2276, t14a, 3406);
        let t15 = ml!($k, t15a, 3406, t14a, 2276);

        let [
            t4,
            t0,
            t5,
            t1,
            t2,
            t6,
            t3,
            t7,
            t8a,
            t12a,
            t9a,
            t13a,
            t10a,
            t14a,
            t11a,
            t15a,
        ] = kirp([
            qsub(t0a, t4a),
            qadd(t0a, t4a),
            qsub(t1a, t5a),
            qadd(t1a, t5a),
            qadd(t2a, t6a),
            qsub(t2a, t6a),
            qadd(t3a, t7a),
            qsub(t3a, t7a),
            qadd(t8, t12),
            qsub(t8, t12),
            qadd(t9, t13),
            qsub(t9, t13),
            qadd(t10, t14),
            qsub(t10, t14),
            qadd(t11, t15),
            qsub(t11, t15),
        ]);

        let t4a = ml!($k, t4, 3784, t5, 1567);
        let t5a = mls!($k, t4, 1567, t5, 3784);
        let t6a = mls!($k, t7, 3784, t6, 1567);
        let t7a = ml!($k, t7, 1567, t6, 3784);
        let t12 = ml!($k, t12a, 3784, t13a, 1567);
        let t13 = mls!($k, t12a, 1567, t13a, 3784);
        let t14 = mls!($k, t15a, 3784, t14a, 1567);
        let t15 = ml!($k, t15a, 1567, t14a, 3784);

        let o0 = qadd(t0, t2);
        let o15 = qneg(qadd(t1, t3));
        let o13 = qneg(qadd(t13, t15));
        let o2 = qadd(t12, t14);
        let o1 = qneg(qadd(t8a, t10a));
        let o14 = qadd(t9a, t11a);
        let o3 = qneg(qadd(t4a, t6a));
        let o12 = qadd(t5a, t7a);
        let [t2a, t3a, t15a, t14a, t10, t11, t6, t7] = kirp([
            qsub(t0, t2),
            qsub(t1, t3),
            qsub(t13, t15),
            qsub(t12, t14),
            qsub(t8a, t10a),
            qsub(t9a, t11a),
            qsub(t4a, t6a),
            qsub(t5a, t7a),
        ]);

        let o8 = mls!($k, t2a, 2896, t3a, 2896);
        let o7 = qneg(ml!($k, t2a, 2896, t3a, 2896));
        let o5 = qneg(ml!($k, t14a, 2896, t15a, 2896));
        let o10 = mls!($k, t14a, 2896, t15a, 2896);
        let o4 = ml!($k, t6, 2896, t7, 2896);
        let o11 = qneg(mls!($k, t6, 2896, t7, 2896));
        let o6 = ml!($k, t10, 2896, t11, 2896);
        let o9 = qneg(mls!($k, t10, 2896, t11, 2896));
        let o = [
            o0, o1, o2, o3, o4, o5, o6, o7, o8, o9, o10, o11, o12, o13, o14, o15,
        ];
        if $ters {
            [
                o15, o14, o13, o12, o11, o10, o9, o8, o7, o6, o5, o4, o3, o2, o1, o0,
            ]
        } else {
            o
        }
    }};
}

/// 16 noktalı 1B dönüşüm (`inv_identity_*_x16` = `2x + sqrdmulh(x, 2·1697·8)`, doyurmalı).
macro_rules! tx16 {
    ($k:ident, $t:expr, $r:expr) => {{
        let r = $r;
        match $t {
            DCT => idct16!($k, r),
            ADST => iadst16!($k, false, r),
            FLIP => iadst16!($k, true, r),
            _ => r.map(|x| qadd(qadd(x, x), rdmulh(x, IDEN16))),
        }
    }};
}

/// `inv_dct32_odd_8h_x16_neon`: tek girişler `o[k] = in[2k + 1]`, çıkış `t16 … t31`
/// (`idct_coeffs` 16…31 ve 0…7). `neg` + `sqrshrn` çiftleri eksi sabitli `ml` ile aynıdır
/// (`|a·c + b·d| < 2^28`, 32 bit taşma yok).
macro_rules! dct32_odd {
    ($k:ident, $o:expr) => {{
        let o = $o;
        let t16a = mls!($k, o[0], 201, o[15], 4091);
        let t31a = ml!($k, o[0], 4091, o[15], 201);
        let t17a = mls!($k, o[8], 3035, o[7], 2751);
        let t30a = ml!($k, o[8], 2751, o[7], 3035);
        let t18a = mls!($k, o[4], 1751, o[11], 3703);
        let t29a = ml!($k, o[4], 3703, o[11], 1751);
        let t19a = mls!($k, o[12], 3857, o[3], 1380);
        let t28a = ml!($k, o[12], 1380, o[3], 3857);
        let t20a = mls!($k, o[2], 995, o[13], 3973);
        let t27a = ml!($k, o[2], 3973, o[13], 995);
        let t21a = mls!($k, o[10], 3513, o[5], 2106);
        let t26a = ml!($k, o[10], 2106, o[5], 3513);
        let t22a = mls!($k, o[6], 2440, o[9], 3290);
        let t25a = ml!($k, o[6], 3290, o[9], 2440);
        let t23a = mls!($k, o[14], 4052, o[1], 601);
        let t24a = ml!($k, o[14], 601, o[1], 4052);

        let [
            t17,
            t16,
            t30,
            t31,
            t18,
            t19,
            t20,
            t21,
            t22,
            t23,
            t24,
            t25,
            t26,
            t27,
            t28,
            t29,
        ] = kirp([
            qsub(t16a, t17a),
            qadd(t16a, t17a),
            qsub(t31a, t30a),
            qadd(t31a, t30a),
            qsub(t19a, t18a),
            qadd(t19a, t18a),
            qadd(t20a, t21a),
            qsub(t20a, t21a),
            qsub(t23a, t22a),
            qadd(t23a, t22a),
            qadd(t24a, t25a),
            qsub(t24a, t25a),
            qsub(t27a, t26a),
            qadd(t27a, t26a),
            qadd(t28a, t29a),
            qsub(t28a, t29a),
        ]);

        let t17a = mls!($k, t30, 799, t17, 4017);
        let t30a = ml!($k, t30, 4017, t17, 799);
        let t18a = ml!($k, t29, -4017, t18, -799);
        let t29a = mls!($k, t29, 799, t18, 4017);
        let t21a = mls!($k, t26, 3406, t21, 2276);
        let t26a = ml!($k, t26, 2276, t21, 3406);
        let t22a = ml!($k, t25, -2276, t22, -3406);
        let t25a = mls!($k, t25, 3406, t22, 2276);

        let [
            t29,
            t30,
            t18,
            t17,
            t19a,
            t16a,
            t20a,
            t23a,
            t21,
            t22,
            t24a,
            t27a,
            t25,
            t26,
            t28a,
            t31a,
        ] = kirp([
            qsub(t30a, t29a),
            qadd(t30a, t29a),
            qsub(t17a, t18a),
            qadd(t17a, t18a),
            qsub(t16, t19),
            qadd(t16, t19),
            qsub(t23, t20),
            qadd(t23, t20),
            qsub(t22a, t21a),
            qadd(t22a, t21a),
            qadd(t24, t27),
            qsub(t24, t27),
            qadd(t25a, t26a),
            qsub(t25a, t26a),
            qsub(t31, t28),
            qadd(t31, t28),
        ]);

        let t18a = mls!($k, t29, 1567, t18, 3784);
        let t29a = ml!($k, t29, 3784, t18, 1567);
        let t19 = mls!($k, t28a, 1567, t19a, 3784);
        let t28 = ml!($k, t28a, 3784, t19a, 1567);
        let t20 = ml!($k, t27a, -3784, t20a, -1567);
        let t27 = mls!($k, t27a, 1567, t20a, 3784);
        let t21a = ml!($k, t26, -3784, t21, -1567);
        let t26a = mls!($k, t26, 1567, t21, 3784);

        let [
            t23,
            o16,
            t24,
            o31,
            t22a,
            o17,
            o30,
            t25a,
            t21,
            o18,
            o19,
            t20a,
            o29,
            t26,
            o28,
            t27a,
        ] = kirp([
            qsub(t16a, t23a),
            qadd(t16a, t23a),
            qsub(t31a, t24a),
            qadd(t31a, t24a),
            qsub(t17, t22),
            qadd(t17, t22),
            qadd(t30, t25),
            qsub(t30, t25),
            qsub(t18a, t21a),
            qadd(t18a, t21a),
            qadd(t19, t20),
            qsub(t19, t20),
            qadd(t29a, t26a),
            qsub(t29a, t26a),
            qadd(t28, t27),
            qsub(t28, t27),
        ]);

        let o20 = mls!($k, t27a, 2896, t20a, 2896);
        let o27 = ml!($k, t27a, 2896, t20a, 2896);
        let o26 = ml!($k, t26, 2896, t21, 2896);
        let o21 = mls!($k, t26, 2896, t21, 2896);
        let o22 = mls!($k, t25a, 2896, t22a, 2896);
        let o25 = ml!($k, t25a, 2896, t22a, 2896);
        let o23 = mls!($k, t24, 2896, t23, 2896);
        let o24 = ml!($k, t24, 2896, t23, 2896);
        [
            o16, o17, o18, o19, o20, o21, o22, o23, o24, o25, o26, o27, o28, o29, o30, o31,
        ]
    }};
}

/// `[f(0), f(1), …, f(31)]` açık liste: 32 elemanlı `from_fn` / `map` döngüsünü LLVM açmaz ve
/// diziyi bellekte tutar (her eleman için `ldr` / `str`); açık liste yazmaçlarda kalır.
macro_rules! acik32 {
    ($f:expr) => {{
        let f = $f;
        [
            f(0),
            f(1),
            f(2),
            f(3),
            f(4),
            f(5),
            f(6),
            f(7),
            f(8),
            f(9),
            f(10),
            f(11),
            f(12),
            f(13),
            f(14),
            f(15),
            f(16),
            f(17),
            f(18),
            f(19),
            f(20),
            f(21),
            f(22),
            f(23),
            f(24),
            f(25),
            f(26),
            f(27),
            f(28),
            f(29),
            f(30),
            f(31),
        ]
    }};
}

/// `[f(0), …, f(15)]` açık liste (bkz. [`acik32!`]).
macro_rules! acik16 {
    ($f:expr) => {{
        let f = $f;
        [
            f(0),
            f(1),
            f(2),
            f(3),
            f(4),
            f(5),
            f(6),
            f(7),
            f(8),
            f(9),
            f(10),
            f(11),
            f(12),
            f(13),
            f(14),
            f(15),
        ]
    }};
}

/// 32 noktalı ters DCT: çift girişlerde `inv_dct_8h_x16`, tek girişlerde [`dct32_odd!`];
/// `out[j] = e[j] + t[31 − j]`, `out[31 − j] = e[j] − t[31 − j]` (doyurmalı; dav1d
/// `store2` / `combine`). Çift yarı çıkışı `kirp` (10 bpc `inv_txfm_horz_dct_32x4`).
macro_rules! idct32 {
    ($k:ident, $r:expr) => {{
        let r = $r;
        let e = kirp(idct16!(
            $k,
            [
                r[0], r[2], r[4], r[6], r[8], r[10], r[12], r[14], r[16], r[18], r[20], r[22],
                r[24], r[26], r[28], r[30],
            ]
        ));
        let t = dct32_odd!(
            $k,
            [
                r[1], r[3], r[5], r[7], r[9], r[11], r[13], r[15], r[17], r[19], r[21], r[23],
                r[25], r[27], r[29], r[31],
            ]
        );
        acik32!(|j: usize| if j < 16 {
            qadd(e[j], t[15 - j])
        } else {
            qsub(e[31 - j], t[j - 16])
        })
    }};
}

/// Dikey 32 noktalı DCT + `srshr #4` + ekleme (`inv_txfm_add_vert_dct_8x32` `combine`):
/// çift / tek yarılar hesaplandıktan sonra çıktı 4'er satırlık çiftler hâlinde
/// (`j` ve `31 − j`) hemen eklenir; 32 çıktı aynı anda canlı tutulmaz.
macro_rules! idct32_ekle {
    ($k:ident, $dst:expr, $ds:expr, $x0:expr, $r:expr) => {{
        let (dst, ds, x0): (&mut [u8], usize, usize) = ($dst, $ds, $x0);
        let r: [int16x8_t; 32] = $r;
        let e = idct16!($k, [
            r[0], r[2], r[4], r[6], r[8], r[10], r[12], r[14], r[16], r[18], r[20], r[22], r[24],
            r[26], r[28], r[30],
        ]);
        let t = dct32_odd!($k, [
            r[1], r[3], r[5], r[7], r[9], r[11], r[13], r[15], r[17], r[19], r[21], r[23], r[25],
            r[27], r[29], r[31],
        ]);
        for q in 0..4 {
            let a = [0, 1, 2, 3].map(|i| vrshrq_n_s16::<4>(qadd(e[4 * q + i], t[15 - 4 * q - i])));
            ekle8!(&mut *dst, ds, x0, 4 * q; a);
            let b = [0, 1, 2, 3].map(|i| vrshrq_n_s16::<4>(qsub(e[4 * q + 3 - i], t[12 - 4 * q + i])));
            ekle8!(&mut *dst, ds, x0, 28 - 4 * q; b);
        }
    }};
}

/// `.4h` bağlamında ifade (`use h4::*`).
macro_rules! h4 {
    ($e:expr) => {{
        #[allow(unused_imports)]
        use h4::*;
        $e
    }};
}

/// `.8h` bağlamında ifade (`use h8::*`).
macro_rules! h8 {
    ($e:expr) => {{
        #[allow(unused_imports)]
        use h8::*;
        $e
    }};
}

/// `.4h` (4 şerit) işlemleri.
mod h4 {
    use core::arch::aarch64::*;
    pub(super) type V = int16x4_t;

    /// Ara kırpma kancası: `i16` düzende yok (doyurma yeter), olduğu gibi döner.
    #[inline(always)]
    pub(super) fn kirp<const N: usize>(r: [V; N]) -> [V; N] {
        r
    }

    #[target_feature(enable = "neon")]
    #[inline]
    pub(super) fn qadd(a: V, b: V) -> V {
        vqadd_s16(a, b)
    }
    #[target_feature(enable = "neon")]
    #[inline]
    pub(super) fn qsub(a: V, b: V) -> V {
        vqsub_s16(a, b)
    }
    #[target_feature(enable = "neon")]
    #[inline]
    pub(super) fn qneg(a: V) -> V {
        vqneg_s16(a)
    }
    #[target_feature(enable = "neon")]
    #[inline]
    pub(super) fn qshl1(a: V) -> V {
        vqshl_n_s16::<1>(a)
    }
    #[target_feature(enable = "neon")]
    #[inline]
    pub(super) fn rdmulh(a: V, c: i16) -> V {
        vqrdmulh_n_s16(a, c)
    }

    /// Şerit indeksli `smull` + `smlal` + `sqrshrn #12`.
    #[target_feature(enable = "neon")]
    #[inline]
    pub(super) fn mlq<const LA: i32, const LB: i32>(a: V, ka: int16x8_t, b: V, kb: int16x8_t) -> V {
        vqrshrn_n_s32::<12>(vmlal_laneq_s16::<LB>(vmull_laneq_s16::<LA>(a, ka), b, kb))
    }
    /// Şerit indeksli `smull` + `smlsl` + `sqrshrn #12`.
    #[target_feature(enable = "neon")]
    #[inline]
    pub(super) fn mlsq<const LA: i32, const LB: i32>(
        a: V,
        ka: int16x8_t,
        b: V,
        kb: int16x8_t,
    ) -> V {
        vqrshrn_n_s32::<12>(vmlsl_laneq_s16::<LB>(vmull_laneq_s16::<LA>(a, ka), b, kb))
    }

    /// `iadst_4x4`: `v0.h = {1321, 3803, 2482, 3344}`, `v0.s[2] = 3344`; 32 bit ara toplam.
    #[target_feature(enable = "neon")]
    #[inline]
    pub(super) fn iadst4<const TERS: bool>(r: [V; 4]) -> [V; 4] {
        let [a, b, c, d] = r;
        let v3 = vaddw_s16(vsubl_s16(a, c), d);
        let v4 = vmlal_n_s16(vmlal_n_s16(vmull_n_s16(a, 1321), c, 3803), d, 2482);
        let v7 = vmull_n_s16(b, 3344);
        let v5 = vmlsl_n_s16(vmlsl_n_s16(vmull_n_s16(a, 2482), c, 1321), d, 3803);
        let o3 = vsubq_s32(vaddq_s32(v4, v5), v7);
        let o2 = vmulq_n_s32(v3, 3344);
        let o0 = vaddq_s32(v4, v7);
        let o1 = vaddq_s32(v5, v7);
        let o = [
            vqrshrn_n_s32::<12>(o0),
            vqrshrn_n_s32::<12>(o1),
            vqrshrn_n_s32::<12>(o2),
            vqrshrn_n_s32::<12>(o3),
        ];
        if TERS { [o[3], o[2], o[1], o[0]] } else { o }
    }
}

/// `.8h` (8 şerit) işlemleri.
mod h8 {
    use core::arch::aarch64::*;
    pub(super) type V = int16x8_t;

    /// Ara kırpma kancası: `i16` düzende yok (doyurma yeter), olduğu gibi döner.
    #[inline(always)]
    pub(super) fn kirp<const N: usize>(r: [V; N]) -> [V; N] {
        r
    }

    #[target_feature(enable = "neon")]
    #[inline]
    pub(super) fn qadd(a: V, b: V) -> V {
        vqaddq_s16(a, b)
    }
    #[target_feature(enable = "neon")]
    #[inline]
    pub(super) fn qsub(a: V, b: V) -> V {
        vqsubq_s16(a, b)
    }
    #[target_feature(enable = "neon")]
    #[inline]
    pub(super) fn qneg(a: V) -> V {
        vqnegq_s16(a)
    }
    #[target_feature(enable = "neon")]
    #[inline]
    pub(super) fn qshl1(a: V) -> V {
        vqshlq_n_s16::<1>(a)
    }
    #[target_feature(enable = "neon")]
    #[inline]
    pub(super) fn rdmulh(a: V, c: i16) -> V {
        vqrdmulhq_n_s16(a, c)
    }

    /// Şerit indeksli `smull` / `smull2` + `smlal` / `smlal2` + `sqrshrn` / `sqrshrn2 #12`.
    #[target_feature(enable = "neon")]
    #[inline]
    pub(super) fn mlq<const LA: i32, const LB: i32>(a: V, ka: V, b: V, kb: V) -> V {
        let lo = vmlal_laneq_s16::<LB>(
            vmull_laneq_s16::<LA>(vget_low_s16(a), ka),
            vget_low_s16(b),
            kb,
        );
        let hi = vmlal_high_laneq_s16::<LB>(vmull_high_laneq_s16::<LA>(a, ka), b, kb);
        vqrshrn_high_n_s32::<12>(vqrshrn_n_s32::<12>(lo), hi)
    }
    /// Şerit indeksli `smull_smlsl` + `smull2_smlsl2` + `sqrshrn` / `sqrshrn2 #12`.
    #[target_feature(enable = "neon")]
    #[inline]
    pub(super) fn mlsq<const LA: i32, const LB: i32>(a: V, ka: V, b: V, kb: V) -> V {
        let lo = vmlsl_laneq_s16::<LB>(
            vmull_laneq_s16::<LA>(vget_low_s16(a), ka),
            vget_low_s16(b),
            kb,
        );
        let hi = vmlsl_high_laneq_s16::<LB>(vmull_high_laneq_s16::<LA>(a, ka), b, kb);
        vqrshrn_high_n_s32::<12>(vqrshrn_n_s32::<12>(lo), hi)
    }

    /// `iadst_8x4`: alt / üst yarıda [`super::h4::iadst4`] ile aynı 32 bit işlemler.
    #[target_feature(enable = "neon")]
    #[inline]
    pub(super) fn iadst4<const TERS: bool>(r: [V; 4]) -> [V; 4] {
        let lo = super::h4::iadst4::<TERS>(r.map(|x| vget_low_s16(x)));
        let hi = super::h4::iadst4::<TERS>(r.map(|x| vget_high_s16(x)));
        [0, 1, 2, 3].map(|i| vcombine_s16(lo[i], hi[i]))
    }
}

/// `transpose_4x4h` (`util.S`).
#[target_feature(enable = "neon")]
#[inline]
fn devrik4x4h(r: [int16x4_t; 4]) -> [int16x4_t; 4] {
    let t4 = vtrn1_s16(r[0], r[1]);
    let t5 = vtrn2_s16(r[0], r[1]);
    let t6 = vtrn1_s16(r[2], r[3]);
    let t7 = vtrn2_s16(r[2], r[3]);
    let s = vreinterpret_s32_s16;
    let h = vreinterpret_s16_s32;
    [
        h(vtrn1_s32(s(t4), s(t6))),
        h(vtrn1_s32(s(t5), s(t7))),
        h(vtrn2_s32(s(t4), s(t6))),
        h(vtrn2_s32(s(t5), s(t7))),
    ]
}

/// `transpose_8x8h` (`util.S`).
#[target_feature(enable = "neon")]
#[inline]
fn devrik8x8h(r: [int16x8_t; 8]) -> [int16x8_t; 8] {
    let s = vreinterpretq_s32_s16;
    let d = vreinterpretq_s64_s32;
    let h = |x: int64x2_t| vreinterpretq_s16_s64(x);
    let a = [0, 2, 4, 6].map(|i| (vtrn1q_s16(r[i], r[i + 1]), vtrn2q_s16(r[i], r[i + 1])));
    let b0 = (
        vtrn1q_s32(s(a[0].0), s(a[1].0)),
        vtrn2q_s32(s(a[0].0), s(a[1].0)),
    );
    let b1 = (
        vtrn1q_s32(s(a[0].1), s(a[1].1)),
        vtrn2q_s32(s(a[0].1), s(a[1].1)),
    );
    let b2 = (
        vtrn1q_s32(s(a[2].0), s(a[3].0)),
        vtrn2q_s32(s(a[2].0), s(a[3].0)),
    );
    let b3 = (
        vtrn1q_s32(s(a[2].1), s(a[3].1)),
        vtrn2q_s32(s(a[2].1), s(a[3].1)),
    );
    [
        h(vtrn1q_s64(d(b0.0), d(b2.0))),
        h(vtrn1q_s64(d(b1.0), d(b3.0))),
        h(vtrn1q_s64(d(b0.1), d(b2.1))),
        h(vtrn1q_s64(d(b1.1), d(b3.1))),
        h(vtrn2q_s64(d(b0.0), d(b2.0))),
        h(vtrn2q_s64(d(b1.0), d(b3.0))),
        h(vtrn2q_s64(d(b0.1), d(b2.1))),
        h(vtrn2q_s64(d(b1.1), d(b3.1))),
    ]
}

/// `coeff[o .. o + 4]` → `.4h` (doyurmalı daraltma, `ld1 .4h` karşılığı).
#[target_feature(enable = "neon")]
#[inline]
fn oku4h(coeff: &[i32], o: usize) -> int16x4_t {
    vqmovn_s32(load_i32x4(chunk(coeff, o)))
}

/// `coeff[o .. o + 8]` → `.8h`.
#[target_feature(enable = "neon")]
#[inline]
fn oku8h(coeff: &[i32], o: usize) -> int16x8_t {
    vcombine_s16(oku4h(coeff, o), oku4h(coeff, o + 4))
}

/// Satır içi sıfırlama için sıfır vektörü. `black_box`: LLVM ardışık sabit sıfır yazmalarını
/// `memset`'e birleştirmesin; 256 baytın üstünde `memset` bir `bzero` çağrısıdır ve çağrı
/// boyunca canlı bütün vektörler yığına taşınır.
#[target_feature(enable = "neon")]
#[inline]
fn sifir() -> int32x4_t {
    core::hint::black_box(vdupq_n_s32(0))
}

/// `coeff[o .. o + 8] = 0` (`z` = [`sifir`]); dav1d `st1 {v_zero}` gibi okumanın hemen ardından.
#[target_feature(enable = "neon")]
#[inline]
fn sil8(coeff: &mut [i32], o: usize, z: int32x4_t) {
    store_i32x4(chunk_mut(coeff, o), z);
    store_i32x4(chunk_mut(coeff, o + 4), z);
}

/// 4 piksel genişlikte `2·N` satır: `v[i]` = satır `2i` | `2i + 1` (`srshr` uygulanmış).
/// Önce bütün satırlar okunur, sonra `uaddw` + `sqxtun` + yazma (dav1d `load_add_store4`
/// boru hattı). Makro: çağrı yerinde açılır (dizi yığından geçmez, satır denetimleri
/// sözleşmeyle birleşir).
macro_rules! ekle4 {
    ($dst:expr, $ds:expr, $v:expr $(,)?) => {{
        let (dst, ds): (&mut [u8], usize) = ($dst, $ds);
        let v = $v;
        let mut p = v.map(|_| vdup_n_u8(0));
        for (i, pi) in p.iter_mut().enumerate() {
            let a = u32::from_le_bytes(*chunk::<u8, 4>(dst, 2 * i * ds));
            let b = u32::from_le_bytes(*chunk::<u8, 4>(dst, (2 * i + 1) * ds));
            *pi = vreinterpret_u8_u32(vset_lane_u32::<1>(b, vdup_n_u32(a)));
        }
        for i in 0..v.len() {
            let q = vreinterpret_u32_u8(vqmovun_s16(vreinterpretq_s16_u16(vaddw_u8(
                vreinterpretq_u16_s16(v[i]),
                p[i],
            ))));
            *chunk_mut::<u8, 4>(dst, 2 * i * ds) = vget_lane_u32::<0>(q).to_le_bytes();
            *chunk_mut::<u8, 4>(dst, (2 * i + 1) * ds) = vget_lane_u32::<1>(q).to_le_bytes();
        }
    }};
}

/// 8 piksel genişlikte `v.len()` satır (`x0` sütunundan): önce okuma, sonra `uaddw` + `sqxtun`
/// + yazma (dav1d `load_add_store`). `v`'ye `srshr` uygulanmış. Makro (bkz. [`ekle4!`]).
macro_rules! ekle8 {
    ($dst:expr, $ds:expr, $x0:expr, $v:expr $(,)?) => {{
        let (dst, ds, x0): (&mut [u8], usize, usize) = ($dst, $ds, $x0);
        let v = $v;
        let mut p = v.map(|_| vdup_n_u8(0));
        for (y, py) in p.iter_mut().enumerate() {
            *py = load_u8x8(chunk(dst, y * ds + x0));
        }
        for y in 0..v.len() {
            let q = vqmovun_s16(vreinterpretq_s16_u16(vaddw_u8(
                vreinterpretq_u16_s16(v[y]),
                p[y],
            )));
            store_u8x8(chunk_mut(dst, y * ds + x0), q);
        }
    }};
    ($dst:expr, $ds:expr, $x0:expr, $y0:expr; $v:expr) => {{
        let (dst, ds, x0, y0): (&mut [u8], usize, usize, usize) = ($dst, $ds, $x0, $y0);
        let v = $v;
        let mut p = v.map(|_| vdup_n_u8(0));
        for (y, py) in p.iter_mut().enumerate() {
            *py = load_u8x8(chunk(dst, (y0 + y) * ds + x0));
        }
        for y in 0..v.len() {
            let q = vqmovun_s16(vreinterpretq_s16_u16(vaddw_u8(
                vreinterpretq_u16_s16(v[y]),
                p[y],
            )));
            store_u8x8(chunk_mut(dst, (y0 + y) * ds + x0), q);
        }
    }};
}

/// `inv_txfm_add_4x4_neon` (8 bpc): `Y` satır (ilk geçiş, yatay), `D` sütun (dikey) 1B türü.
/// `v[x]` şeridi `y` = `coeff[x·4 + y]`.
#[target_feature(enable = "neon")]
#[inline]
fn itx4x4<const Y: u8, const D: u8>(dst: &mut [u8], ds: usize, coeff: &mut [i32]) {
    let kt = katsayi1(Y != IDEN || D != IDEN);
    let v = [0, 4, 8, 12].map(|o| oku4h(coeff, o));
    coeff[..16].fill(0);
    let v = h4!(tx4!(kt, D, devrik4x4h(tx4!(kt, Y, v))));
    let r = |a, b| vrshrq_n_s16::<4>(vcombine_s16(a, b));
    ekle4!(dst, ds, [r(v[0], v[1]), r(v[2], v[3])]);
}

/// `inv_txfm_add_8x8_neon` / `inv_txfm_identity_add_8x8_neon`: ilk geçiş + `srshr #1`
/// (ilk geçiş özdeşlikse `sqshl #1` ile `srshr #1` birbirini götürür, ikisi de atlanır),
/// `transpose_8x8h`, ikinci geçiş, `srshr #4` + ekleme.
#[target_feature(enable = "neon")]
#[inline]
fn itx8x8<const Y: u8, const D: u8>(dst: &mut [u8], ds: usize, coeff: &mut [i32]) {
    let kt = katsayi(Y != IDEN || D != IDEN);
    let v = [0, 8, 16, 24, 32, 40, 48, 56].map(|o| oku8h(coeff, o));
    coeff[..64].fill(0);
    let v = if Y == IDEN {
        v
    } else {
        h8!(tx8!(kt, Y, v)).map(|x| vrshrq_n_s16::<1>(x))
    };
    let v = h8!(tx8!(kt, D, devrik8x8h(v)));
    ekle8!(dst, ds, 0, v.map(|x| vrshrq_n_s16::<4>(x)));
}

/// `inv_txfm_add_8x4_neon` (`w = 8`, `h = 4`): giriş `sqrdmulh 2896·8`, `.4h` 8 noktalı ilk
/// geçiş, iki `transpose_4x4h`, `.8h` 4 noktalı ikinci geçiş.
#[target_feature(enable = "neon")]
#[inline]
fn itx8x4<const Y: u8, const D: u8>(dst: &mut [u8], ds: usize, coeff: &mut [i32]) {
    let kt = katsayi(Y != IDEN || D != IDEN);
    let v = [0, 4, 8, 12, 16, 20, 24, 28].map(|o| vqrdmulh_n_s16(oku4h(coeff, o), 2896 * 8));
    coeff[..32].fill(0);
    let v = h4!(tx8!(kt, Y, v));
    let a = devrik4x4h([v[0], v[1], v[2], v[3]]);
    let b = devrik4x4h([v[4], v[5], v[6], v[7]]);
    let v = h8!(tx4!(kt, D, [0, 1, 2, 3].map(|i| vcombine_s16(a[i], b[i]))));
    ekle8!(dst, ds, 0, v.map(|x| vrshrq_n_s16::<4>(x)));
}

/// `inv_txfm_add_4x8_neon` (`w = 4`, `h = 8`): giriş `sqrdmulh 2896·8`, `.8h` 4 noktalı ilk
/// geçiş, `transpose_4x8h`, `.4h` 8 noktalı ikinci geçiş.
#[target_feature(enable = "neon")]
#[inline]
fn itx4x8<const Y: u8, const D: u8>(dst: &mut [u8], ds: usize, coeff: &mut [i32]) {
    let kt = katsayi(Y != IDEN || D != IDEN);
    let v = [0, 8, 16, 24].map(|o| vqrdmulhq_n_s16(oku8h(coeff, o), 2896 * 8));
    coeff[..32].fill(0);
    let v = h8!(tx4!(kt, Y, v));
    let a = devrik4x4h(v.map(|x| vget_low_s16(x)));
    let b = devrik4x4h(v.map(|x| vget_high_s16(x)));
    let v = h4!(tx8!(
        kt,
        D,
        [a[0], a[1], a[2], a[3], b[0], b[1], b[2], b[3]]
    ));
    let r = |a, b| vrshrq_n_s16::<4>(vcombine_s16(a, b));
    ekle4!(
        dst,
        ds,
        [r(v[0], v[1]), r(v[2], v[3]), r(v[4], v[5]), r(v[6], v[7])],
    );
}

/// `transpose_4x8h`: alt ve üst `4×4` bloklar ayrı ayrı devrilir.
#[target_feature(enable = "neon")]
#[inline]
fn devrik4x8h(r: [int16x8_t; 4]) -> [int16x8_t; 4] {
    let a = devrik4x4h(r.map(|x| vget_low_s16(x)));
    let b = devrik4x4h(r.map(|x| vget_high_s16(x)));
    [0, 1, 2, 3].map(|i| vcombine_s16(a[i], b[i]))
}

/// `identity_8x16_shift1`: `x + srshr(sqrdmulh(x, 2·1697·8), 1)`, doyurmalı.
#[target_feature(enable = "neon")]
#[inline]
fn iden16_kay1(x: int16x8_t) -> int16x8_t {
    vqaddq_s16(x, vrshrq_n_s16::<1>(vqrdmulhq_n_s16(x, IDEN16)))
}

/// `(TX, TP)` yuvasının `eob_half` eşiği (`def_fn_16x16` / `def_fn_416` / `def_fn_816`):
/// `eob` bunun altındaysa ikinci satır yarısının katsayıları sıfır kabul edilir (uyumlu akışta
/// tarama sırası gereği sıfırdır).
const fn eob_yarim(tx: usize, tp: usize) -> usize {
    // 10 = identity_dct (V_DCT), 12 / 14 = identity_(flip)adst; 11 / 13 / 15 = *_identity.
    match (tx, tp) {
        (T16X16, 10 | 11) => 8,
        (T16X16, _) => 36,
        (T4X16, 11 | 13 | 15) => 8,
        (T4X16, 10 | 12 | 14) => 32,
        (T4X16, _) => 29,
        (T8X16, 11 | 13 | 15) => 8,
        (T8X16, 10 | 12 | 14) => 64,
        _ => 43,
    }
}

/// `inv_txfm_add_16x16_neon`: iki 8 satırlık grupta yatay 16 noktalı geçiş + `srshr #2`
/// (özdeşlikte `identity_8x16_shift2`), devrik ara tampon; `eob < eob_half` ise ikinci grup
/// sıfırdır. Sonra iki 8 sütunluk grupta dikey 16 noktalı geçiş + `srshr #4` + ekleme.
/// Katsayı tamponu her durumda tamamen sıfırlanır (proje sözleşmesi; dav1d atlanan yarıya
/// dokunmaz, uyumlu akışta orası zaten sıfırdır).
#[target_feature(enable = "neon")]
#[inline]
fn itx16x16<const Y: u8, const D: u8>(
    dst: &mut [u8],
    ds: usize,
    coeff: &mut [i32],
    eh: usize,
    eob: usize,
) {
    let kt = katsayi(Y != IDEN || D != IDEN);
    let ikinci = eob >= eh;
    let z = sifir();
    // Gruplar açık dizilerle (çalışma zamanı indeksli ara tampon yığına düşer); her grup
    // okunduktan hemen sonra satır içi sıfırlanır (atlanan grup da: tampon tamamen sıfır).
    let gr: [[[int16x8_t; 8]; 2]; 2] = core::array::from_fn(|g| {
        if g > 0 && !ikinci {
            for k in 0..16 {
                sil8(coeff, k * 16 + g * 8, z);
            }
            return [[vdupq_n_s16(0); 8]; 2];
        }
        let v: [int16x8_t; 16] = acik16!(|k: usize| oku8h(coeff, k * 16 + g * 8));
        for k in 0..16 {
            sil8(coeff, k * 16 + g * 8, z);
        }
        let v = if Y == IDEN {
            acik16!(|i: usize| vrhaddq_s16(v[i], vshrq_n_s16::<1>(vqrdmulhq_n_s16(v[i], IDEN16))))
        } else {
            let v = h8!(tx16!(kt, Y, v));
            acik16!(|i: usize| vrshrq_n_s16::<2>(v[i]))
        };
        [
            devrik8x8h([v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7]]),
            devrik8x8h([v[8], v[9], v[10], v[11], v[12], v[13], v[14], v[15]]),
        ]
    });
    let sutun = |c: usize| -> [int16x8_t; 16] { acik16!(|y: usize| gr[y / 8][c][y % 8]) };
    for c in 0..2 {
        let v = h8!(tx16!(kt, D, sutun(c)));
        ekle8!(
            &mut *dst,
            ds,
            c * 8,
            acik16!(|i: usize| vrshrq_n_s16::<4>(v[i]))
        );
    }
}

/// `inv_txfm_add_16x8_neon` (`w = 16`, `h = 8`): giriş ölçeği, yatay 16 noktalı geçiş +
/// `srshr #1` (özdeşlikte `identity_8x16_shift1`), iki 8×8 blokta dikey 8 noktalı geçiş.
#[target_feature(enable = "neon")]
#[inline]
fn itx16x8<const Y: u8, const D: u8>(dst: &mut [u8], ds: usize, coeff: &mut [i32]) {
    let kt = katsayi(Y != IDEN || D != IDEN);
    let v: [int16x8_t; 16] =
        core::array::from_fn(|k| vqrdmulhq_n_s16(oku8h(coeff, k * 8), 2896 * 8));
    coeff[..128].fill(0);
    let v = if Y == IDEN {
        v.map(|x| iden16_kay1(x))
    } else {
        h8!(tx16!(kt, Y, v)).map(|x| vrshrq_n_s16::<1>(x))
    };
    let a = devrik8x8h([v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7]]);
    let a = h8!(tx8!(kt, D, a));
    ekle8!(dst, ds, 0, a.map(|x| vrshrq_n_s16::<4>(x)));
    let b = devrik8x8h([v[8], v[9], v[10], v[11], v[12], v[13], v[14], v[15]]);
    let b = h8!(tx8!(kt, D, b));
    ekle8!(dst, ds, 8, b.map(|x| vrshrq_n_s16::<4>(x)));
}

/// `inv_txfm_add_8x16_neon` (`w = 8`, `h = 16`): iki 8 satırlık yarıda giriş ölçeği + yatay
/// 8 noktalı geçiş + `srshr #1` (özdeşlikte ikisi de atlanır), `eob < eob_half` ise ikinci
/// yarı sıfır; dikey 16 noktalı geçiş.
#[target_feature(enable = "neon")]
#[inline]
fn itx8x16<const Y: u8, const D: u8>(
    dst: &mut [u8],
    ds: usize,
    coeff: &mut [i32],
    eh: usize,
    eob: usize,
) {
    let kt = katsayi(Y != IDEN || D != IDEN);
    let yari = |coeff: &[i32], g: usize| {
        let v = [0, 1, 2, 3, 4, 5, 6, 7]
            .map(|x| vqrdmulhq_n_s16(oku8h(coeff, x * 16 + g * 8), 2896 * 8));
        let v = if Y == IDEN {
            v
        } else {
            h8!(tx8!(kt, Y, v)).map(|x| vrshrq_n_s16::<1>(x))
        };
        devrik8x8h(v)
    };
    let ust = if eob < eh {
        [vdupq_n_s16(0); 8]
    } else {
        yari(coeff, 1)
    };
    let alt = yari(coeff, 0);
    coeff[..128].fill(0);
    let v = h8!(tx16!(
        kt,
        D,
        [
            alt[0], alt[1], alt[2], alt[3], alt[4], alt[5], alt[6], alt[7], ust[0], ust[1], ust[2],
            ust[3], ust[4], ust[5], ust[6], ust[7],
        ]
    ));
    ekle8!(dst, ds, 0, v.map(|x| vrshrq_n_s16::<4>(x)));
}

/// `inv_txfm_add_16x4_neon` (`w = 16`, `h = 4`): `.4h` yatay 16 noktalı geçiş, `ins` ile
/// `x | x + 4` çiftleri + `srshr #1` (özdeşlikte çiftler + `identity_8x16_shift1`),
/// `transpose_4x8h`, iki 8 sütunluk blokta `.8h` dikey 4 noktalı geçiş.
#[target_feature(enable = "neon")]
#[inline]
fn itx16x4<const Y: u8, const D: u8>(dst: &mut [u8], ds: usize, coeff: &mut [i32]) {
    let kt = katsayi(Y != IDEN || D != IDEN);
    let v: [int16x4_t; 16] = core::array::from_fn(|k| oku4h(coeff, k * 4));
    coeff[..64].fill(0);
    let (p, q) = if Y == IDEN {
        let p = [0, 1, 2, 3].map(|i| iden16_kay1(vcombine_s16(v[i], v[i + 4])));
        let q = [0, 1, 2, 3].map(|i| iden16_kay1(vcombine_s16(v[8 + i], v[12 + i])));
        (p, q)
    } else {
        let v = h4!(tx16!(kt, Y, v));
        let p = [0, 1, 2, 3].map(|i| vrshrq_n_s16::<1>(vcombine_s16(v[i], v[i + 4])));
        let q = [0, 1, 2, 3].map(|i| vrshrq_n_s16::<1>(vcombine_s16(v[8 + i], v[12 + i])));
        (p, q)
    };
    let a = h8!(tx4!(kt, D, devrik4x8h(p)));
    ekle8!(dst, ds, 0, a.map(|x| vrshrq_n_s16::<4>(x)));
    let b = h8!(tx4!(kt, D, devrik4x8h(q)));
    ekle8!(dst, ds, 8, b.map(|x| vrshrq_n_s16::<4>(x)));
}

/// `inv_txfm_add_4x16_neon` (`w = 4`, `h = 16`): iki 8 satırlık yarıda `.8h` yatay 4 noktalı
/// geçiş + `srshr #1` (özdeşlikte `identity_8x4_shift1`), `eob < eob_half` ise ikinci yarı
/// sıfır; `transpose_4x8h`, `.4h` dikey 16 noktalı geçiş.
#[target_feature(enable = "neon")]
#[inline]
fn itx4x16<const Y: u8, const D: u8>(
    dst: &mut [u8],
    ds: usize,
    coeff: &mut [i32],
    eh: usize,
    eob: usize,
) {
    let kt = katsayi(Y != IDEN || D != IDEN);
    let yari = |coeff: &[i32], g: usize| {
        let v = [0, 1, 2, 3].map(|x| oku8h(coeff, x * 16 + g * 8));
        let v = if Y == IDEN {
            v.map(|x| vrhaddq_s16(x, vqrdmulhq_n_s16(x, IDEN4)))
        } else {
            h8!(tx4!(kt, Y, v)).map(|x| vrshrq_n_s16::<1>(x))
        };
        let t = devrik4x8h(v);
        let lo = t.map(|x| vget_low_s16(x));
        let hi = t.map(|x| vget_high_s16(x));
        [lo[0], lo[1], lo[2], lo[3], hi[0], hi[1], hi[2], hi[3]]
    };
    let ust = if eob < eh {
        [vdup_n_s16(0); 8]
    } else {
        yari(coeff, 1)
    };
    let alt = yari(coeff, 0);
    coeff[..64].fill(0);
    let v = h4!(tx16!(
        kt,
        D,
        [
            alt[0], alt[1], alt[2], alt[3], alt[4], alt[5], alt[6], alt[7], ust[0], ust[1], ust[2],
            ust[3], ust[4], ust[5], ust[6], ust[7],
        ]
    ));
    let r = |a, b| vrshrq_n_s16::<4>(vcombine_s16(a, b));
    ekle4!(
        dst,
        ds,
        [
            r(v[0], v[1]),
            r(v[2], v[3]),
            r(v[4], v[5]),
            r(v[6], v[7]),
            r(v[8], v[9]),
            r(v[10], v[11]),
            r(v[12], v[13]),
            r(v[14], v[15]),
        ],
    );
}

/// `[V; 32]`'den `[V; 8]` dilim (`k·8 …`).
#[inline(always)]
fn sekiz(v: &[int16x8_t; 32], k: usize) -> [int16x8_t; 8] {
    core::array::from_fn(|i| v[k * 8 + i])
}

/// 32'lik ailenin `eob` dilim eşikleri (`eob_32x32` / `eob_16x32` / `eob_8x32`, son eleman
/// `w·h` hep geçildiği için atılır): `k`. 8'lik satır (ya da sütun) grubu ancak
/// `eob ≥ esik[k − 1]` ise okunur.
const fn eob_dilim(tx: usize) -> [usize; 3] {
    match tx {
        T32X32 => [36, 136, 300],
        T16X32 | T32X16 => [36, 151, 279],
        _ => [43, 107, 171],
    }
}

/// `inv_txfm_add_dct_dct_32x32_8bpc_neon`: dört 8 satırlık grupta yatay 32 noktalı DCT +
/// `srshr #2` (`inv_txfm_horz_dct_32x8`), `eob_32x32` eşiğinin altındaki gruplar sıfır;
/// dört 8 sütunluk grupta dikey 32 noktalı DCT + `srshr #4` + ekleme.
#[target_feature(enable = "neon")]
#[inline]
fn dct32x32(dst: &mut [u8], ds: usize, coeff: &mut [i32], eob: usize) {
    let kt = katsayi(true);
    let esik = eob_dilim(T32X32);
    // g. grup, c. sütun bloğu: 8 satır. Atlanan gruplar sıfır (önce doldurma yok).
    let gr: [[[int16x8_t; 8]; 4]; 4] = core::array::from_fn(|g| {
        if g > 0 && eob < esik[g - 1] {
            return [[vdupq_n_s16(0); 8]; 4];
        }
        let v: [int16x8_t; 32] = acik32!(|x: usize| oku8h(coeff, x * 32 + g * 8));
        let v = h8!(idct32!(kt, v));
        let v = acik32!(|i: usize| vrshrq_n_s16::<2>(v[i]));
        [0, 1, 2, 3].map(|c| devrik8x8h(sekiz(&v, c)))
    });
    coeff[..1024].fill(0);
    let sutun = |c: usize| -> [int16x8_t; 32] { acik32!(|y: usize| gr[y / 8][c][y % 8]) };
    for c in 0..4 {
        let tc = sutun(c);
        h8!(idct32_ekle!(kt, &mut *dst, ds, c * 8, tc));
    }
}

/// `inv_txfm_add_dct_dct_16x32_8bpc_neon` (`w = 16`, `h = 32`): dört 8 satırlık grupta giriş
/// ölçeği + yatay 16 noktalı DCT + `srshr #1` (`inv_txfm_horz_scale_16x8`), `eob_16x32`
/// eşiği; iki 8 sütunluk grupta dikey 32 noktalı DCT.
#[target_feature(enable = "neon")]
#[inline]
fn dct16x32(dst: &mut [u8], ds: usize, coeff: &mut [i32], eob: usize) {
    let kt = katsayi(true);
    let esik = eob_dilim(T16X32);
    let gr: [[[int16x8_t; 8]; 2]; 4] = core::array::from_fn(|g| {
        if g > 0 && eob < esik[g - 1] {
            return [[vdupq_n_s16(0); 8]; 2];
        }
        let v: [int16x8_t; 16] =
            acik16!(|x: usize| vqrdmulhq_n_s16(oku8h(coeff, x * 32 + g * 8), 2896 * 8));
        let v = h8!(idct16!(kt, v));
        let v = acik16!(|i: usize| vrshrq_n_s16::<1>(v[i]));
        [
            devrik8x8h([v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7]]),
            devrik8x8h([v[8], v[9], v[10], v[11], v[12], v[13], v[14], v[15]]),
        ]
    });
    coeff[..512].fill(0);
    let sutun = |c: usize| -> [int16x8_t; 32] { acik32!(|y: usize| gr[y / 8][c][y % 8]) };
    for c in 0..2 {
        let tc = sutun(c);
        h8!(idct32_ekle!(kt, &mut *dst, ds, c * 8, tc));
    }
}

/// `inv_txfm_add_dct_dct_32x16_8bpc_neon` (`w = 32`, `h = 16`): iki 8 satırlık grupta giriş
/// ölçeği + yatay 32 noktalı DCT + `srshr #1`, `eob < 36` ise ikinci grup sıfır; dört 8
/// sütunluk grupta dikey 16 noktalı DCT.
#[target_feature(enable = "neon")]
#[inline]
fn dct32x16(dst: &mut [u8], ds: usize, coeff: &mut [i32], eob: usize) {
    let kt = katsayi(true);
    let ikinci = eob >= eob_dilim(T32X16)[0];
    let gr: [[[int16x8_t; 8]; 4]; 2] = core::array::from_fn(|g| {
        if g > 0 && !ikinci {
            return [[vdupq_n_s16(0); 8]; 4];
        }
        let v: [int16x8_t; 32] =
            acik32!(|x: usize| vqrdmulhq_n_s16(oku8h(coeff, x * 16 + g * 8), 2896 * 8));
        let v = h8!(idct32!(kt, v));
        let v = acik32!(|i: usize| vrshrq_n_s16::<1>(v[i]));
        [0, 1, 2, 3].map(|c| devrik8x8h(sekiz(&v, c)))
    });
    coeff[..512].fill(0);
    let sutun = |c: usize| -> [int16x8_t; 16] { acik16!(|y: usize| gr[y / 8][c][y % 8]) };
    for c in 0..4 {
        let tc = sutun(c);
        let v = h8!(idct16!(kt, tc));
        let v = acik16!(|i: usize| vrshrq_n_s16::<4>(v[i]));
        ekle8!(&mut *dst, ds, c * 8, v);
    }
}

/// `inv_txfm_add_dct_dct_8x32_8bpc_neon` (`w = 8`, `h = 32`): dört 8 satırlık grupta yatay
/// 8 noktalı DCT + `srshr #2`, `eob_8x32` eşiği; dikey 32 noktalı DCT.
#[target_feature(enable = "neon")]
#[inline]
fn dct8x32(dst: &mut [u8], ds: usize, coeff: &mut [i32], eob: usize) {
    let kt = katsayi(true);
    let esik = eob_dilim(T8X32);
    let gr: [[int16x8_t; 8]; 4] = core::array::from_fn(|g| {
        if g > 0 && eob < esik[g - 1] {
            return [vdupq_n_s16(0); 8];
        }
        let v = [0, 1, 2, 3, 4, 5, 6, 7].map(|x| oku8h(coeff, x * 32 + g * 8));
        devrik8x8h(h8!(idct8!(kt, v)).map(|x| vrshrq_n_s16::<2>(x)))
    });
    coeff[..256].fill(0);
    let t: [int16x8_t; 32] = acik32!(|y: usize| gr[y / 8][y % 8]);
    h8!(idct32_ekle!(kt, dst, ds, 0, t));
}

/// `inv_txfm_add_dct_dct_32x8_8bpc_neon` (`w = 32`, `h = 8`): yatay 32 noktalı DCT +
/// `srshr #2`; dört 8×8 blokta dikey 8 noktalı DCT.
#[target_feature(enable = "neon")]
#[inline]
fn dct32x8(dst: &mut [u8], ds: usize, coeff: &mut [i32]) {
    let kt = katsayi(true);
    let v: [int16x8_t; 32] = acik32!(|x: usize| oku8h(coeff, x * 8));
    coeff[..256].fill(0);
    let v = h8!(idct32!(kt, v));
    let v = acik32!(|i: usize| vrshrq_n_s16::<2>(v[i]));
    for c in 0..4 {
        let b = h8!(idct8!(kt, devrik8x8h(sekiz(&v, c))));
        ekle8!(dst, ds, c * 8, b.map(|x| vrshrq_n_s16::<4>(x)));
    }
}

/// 32'lik ailede `IDTX` (`inv_txfm_add_identity_identity_{32x32,16x32,32x16,8x32,32x8}`):
/// 8×8 bloklar; `(r, c)` bloğu `max(r, c) = 0` ya da `eob ≥ esik[max(r, c) − 1]` ise işlenir
/// (dav1d iç/dış döngü eşikleri). Blok başına ölçek / kaydırma dav1d ile aynı:
/// 32×32 `srshr #2`; 16×32 ölçek + `identity_8x8_shift1` + `#2`; 32×16 ölçek + `sqshl #1` +
/// `identity_8x8` + `#4`; 8×32 `srshr #1` + `#2`; 32×8 `#3`.
#[target_feature(enable = "neon")]
#[inline]
fn iden32<const TX: usize>(dst: &mut [u8], ds: usize, coeff: &mut [i32], eob: usize) {
    let (w, h) = match TX {
        T32X32 => (32, 32),
        T16X32 => (16, 32),
        T32X16 => (32, 16),
        T8X32 => (8, 32),
        _ => (32, 8),
    };
    let esik = eob_dilim(TX);
    for r in 0..h / 8 {
        for c in 0..w / 8 {
            let m = if r > c { r } else { c };
            if m > 0 && eob < esik[m - 1] {
                continue;
            }
            let v = [0, 1, 2, 3, 4, 5, 6, 7].map(|x| oku8h(coeff, (c * 8 + x) * h + r * 8));
            let v = match TX {
                T16X32 => v.map(|x| iden16_kay1(vqrdmulhq_n_s16(x, 2896 * 8))),
                T32X16 => v.map(|x| {
                    let x = vqshlq_n_s16::<1>(vqrdmulhq_n_s16(x, 2896 * 8));
                    vqaddq_s16(vqaddq_s16(x, x), vqrdmulhq_n_s16(x, IDEN16))
                }),
                T8X32 => v.map(|x| vrshrq_n_s16::<1>(x)),
                _ => v,
            };
            let v = devrik8x8h(v);
            let v = match TX {
                T32X16 => v.map(|x| vrshrq_n_s16::<4>(x)),
                T32X8 => v.map(|x| vrshrq_n_s16::<3>(x)),
                _ => v.map(|x| vrshrq_n_s16::<2>(x)),
            };
            ekle8!(&mut dst[r * 8 * ds..], ds, c * 8, v);
        }
    }
    coeff[..w * h].fill(0);
}

/// `idct64_coeffs`: blok başına bir `.8h` ön çarpımlı (`·8`) `sqrdmulh` sabiti ve bir `.8h`
/// `{d0, d1, d2, d3, −d0, −d1, 0, 0}` kelebek sabiti (`neg` yerine eksiler). Şerit indeksli.
#[rustfmt::skip]
const KATSAYI64: [i16; 64] = [
    101 * 8, 4095 * 8, 2967 * 8, -2824 * 8, 1660 * 8, 3745 * 8, 3822 * 8, -1474 * 8,
    4036 * 8, -700 * 8, 2359 * 8, 3349 * 8, 3461 * 8, -2191 * 8, 897 * 8, 3996 * 8,
    501 * 8, 4065 * 8, 3229 * 8, -2520 * 8, 2019 * 8, 3564 * 8, 3948 * 8, -1092 * 8,
    4085 * 8, -301 * 8, 2675 * 8, 3102 * 8, 3659 * 8, -1842 * 8, 1285 * 8, 3889 * 8,
    4076, 401, 4017, 799, -4076, -401, 0, 0,
    -3166, -2598, -799, -4017, 3166, 2598, 0, 0,
    3612, 1931, 2276, 3406, -3612, -1931, 0, 0,
    -3920, -1189, -3406, -2276, 3920, 1189, 0, 0,
];

/// [`KATSAYI64`] yazmaçları (`black_box`: bkz. [`katsayi`]).
#[target_feature(enable = "neon")]
#[inline]
fn katsayi64() -> [int16x8_t; 8] {
    // Açık dizi: `map` örneği birden çok çağırandan sonra satır dışına çıkıyor (8 / 10 bpc).
    let y = |i: usize| load_i16x8(chunk(&KATSAYI64, 8 * i));
    core::hint::black_box([y(0), y(1), y(2), y(3), y(4), y(5), y(6), y(7)])
}

/// `inv_dct64_step1_neon`: tek yarının dörtte biri. Girişin bir eşi sıfır olduğundan ilk kelebek
/// tek `sqrdmulh` (`c` = `idct64_coeffs` ·8, şerit indeksli); `d` = `{d0, d1, d2, d3, −d0, −d1}`.
/// Çıkış `t32a t33 t34a t35 t60 t61a t62 t63a` düzeninde (blok başına adlar kayar).
#[target_feature(enable = "neon")]
#[inline]
fn dct64_adim1(p: [int16x8_t; 4], c: int16x8_t, d: int16x8_t) -> [int16x8_t; 8] {
    use h8::{mlq, mlsq, qadd, qsub};
    let t63a = vqrdmulhq_laneq_s16::<1>(p[0], c);
    let t32a = vqrdmulhq_laneq_s16::<0>(p[0], c);
    let t62a = vqrdmulhq_laneq_s16::<2>(p[1], c);
    let t33a = vqrdmulhq_laneq_s16::<3>(p[1], c);
    let t61a = vqrdmulhq_laneq_s16::<5>(p[2], c);
    let t34a = vqrdmulhq_laneq_s16::<4>(p[2], c);
    let t60a = vqrdmulhq_laneq_s16::<6>(p[3], c);
    let t35a = vqrdmulhq_laneq_s16::<7>(p[3], c);

    let t32 = qadd(t32a, t33a);
    let t33 = qsub(t32a, t33a);
    let t34 = qsub(t35a, t34a);
    let t35 = qadd(t35a, t34a);
    let t60 = qadd(t60a, t61a);
    let t61 = qsub(t60a, t61a);
    let t62 = qsub(t63a, t62a);
    let t63 = qadd(t63a, t62a);

    // `neg` + `sqrshrn` = eksi sabitli çarpma (şerit 4 / 5 = −d0 / −d1).
    let t34a = mlq::<4, 5>(t61, d, t34, d);
    let t61a = mlsq::<1, 0>(t61, d, t34, d);
    let t33a = mlsq::<1, 0>(t62, d, t33, d);
    let t62a = mlq::<0, 1>(t62, d, t33, d);

    let t32a = qadd(t32, t35);
    let t35a = qsub(t32, t35);
    let t33 = qadd(t33a, t34a);
    let t34 = qsub(t33a, t34a);
    let t60a = qsub(t63, t60);
    let t63a = qadd(t63, t60);
    let t61 = qsub(t62a, t61a);
    let t62 = qadd(t62a, t61a);

    let t61a = mlq::<2, 3>(t61, d, t34, d);
    let t34a = mlsq::<3, 2>(t61, d, t34, d);
    let t60 = mlq::<2, 3>(t60a, d, t35a, d);
    let t35 = mlsq::<3, 2>(t60a, d, t35a, d);
    [t32a, t33, t34a, t35, t60, t61a, t62, t63a]
}

/// 64 noktalı DCT'nin tek yarısının gövdesi: `$o!(k)` = `in[2k + 1]` (`k < 16`; `in[33 …]` sıfır),
/// `inv_dct64_step1_neon` ×4 + `inv_dct64_step2_neon`. Çıkış dav1d yığın düzeninde
/// (`s[k]` = yuva `32 + k`); birleştirme `out[j] = e[j] ± s[31 − j]`. Girişler `step1`
/// bloklarında gerektikçe açılır; 8 bpc [`dct64_tek`] dizi indeksiyle (makine kodu değişmez),
/// 10 bpc [`dct64_tek_f`] okuyucuyla açar.
macro_rules! dct64_tek_govde {
    ($kt:ident, $o:ident) => {{
        use h8::{mlq, mlsq, qadd, qsub};
        let k64 = katsayi64();
        let b = [
            dct64_adim1([$o!(0), $o!(15), $o!(8), $o!(7)], k64[0], k64[4]),
            dct64_adim1([$o!(3), $o!(12), $o!(11), $o!(4)], k64[1], k64[5]),
            dct64_adim1([$o!(2), $o!(13), $o!(10), $o!(5)], k64[2], k64[6]),
            dct64_adim1([$o!(1), $o!(14), $o!(9), $o!(6)], k64[3], k64[7]),
        ];
        let mut s: [int16x8_t; 32] = acik32!(|k: usize| b[k / 8][k % 8]);
        for i in 0..4 {
            let (a, bb, c, d) = (s[i], s[15 - i], s[7 - i], s[8 + i]);
            let (e, f, g, h) = (s[16 + i], s[31 - i], s[23 - i], s[24 + i]);
            let t32 = qadd(a, bb);
            let t39 = qsub(a, bb);
            let t63 = qadd(c, d);
            let t56 = qsub(c, d);
            let t40 = qsub(f, e);
            let t47 = qadd(f, e);
            let t48 = qadd(h, g);
            let t55 = qsub(h, g);

            let t56a = ml!($kt, t56, 3784, t39, 1567);
            let t39a = mls!($kt, t56, 1567, t39, 3784);
            let t40a = ml!($kt, t55, -3784, t40, -1567);
            let t55a = mls!($kt, t55, 1567, t40, 3784);

            let t32a = qadd(t32, t47);
            let t47a = qsub(t32, t47);
            let t39 = qadd(t39a, t40a);
            let t40 = qsub(t39a, t40a);
            let t48a = qsub(t63, t48);
            let t63a = qadd(t63, t48);
            let t55 = qsub(t56a, t55a);
            let t56 = qadd(t56a, t55a);

            s[i] = t32a;
            s[7 - i] = t39;
            s[8 + i] = mls!($kt, t55, 2896, t40, 2896);
            s[15 - i] = mls!($kt, t48a, 2896, t47a, 2896);
            s[16 + i] = ml!($kt, t48a, 2896, t47a, 2896);
            s[23 - i] = ml!($kt, t55, 2896, t40, 2896);
            s[24 + i] = t56;
            s[31 - i] = t63a;
        }
        s
    }};
}

/// [`dct64_tek_govde!`], girişler dizide (`o[k]` = `in[2k + 1]`).
#[target_feature(enable = "neon")]
#[inline]
fn dct64_tek(kt: [int16x8_t; 5], o: [int16x8_t; 16]) -> [int16x8_t; 32] {
    macro_rules! g {
        ($i:expr) => {
            o[$i]
        };
    }
    dct64_tek_govde!(kt, g)
}

/// [`dct64_tek_govde!`], girişler `o(k)` ile `step1` bloklarında gerektikçe okunur (10 bpc dikey
/// geçiş satır tablosundan doğrudan okur).
#[target_feature(enable = "neon")]
#[inline]
fn dct64_tek_f(kt: [int16x8_t; 5], o: impl Fn(usize) -> int16x8_t) -> [int16x8_t; 32] {
    macro_rules! g {
        ($i:expr) => {
            o($i)
        };
    }
    dct64_tek_govde!(kt, g)
}

/// 64 noktalı DCT'nin iki yarısı (`r[k] = in[k]`, `in[32 …]` sıfır): çift yarı
/// `inv_dct_8h_x16` + `inv_dct32_odd` (üst sekizleri sıfır, dav1d `clear_upper8`), tek yarı
/// [`dct64_tek`]. Dönen `(e, s)`: `out[j] = e[j] + s[31 − j]`, `out[63 − j] = e[j] − s[31 − j]`.
#[target_feature(enable = "neon")]
#[inline]
fn dct64_yarilar(r: [int16x8_t; 32]) -> ([int16x8_t; 32], [int16x8_t; 32]) {
    let kt = katsayi(true);
    let z = vdupq_n_s16(0);
    let cift: [int16x8_t; 32] = acik32!(|k: usize| if k < 16 { r[2 * k] } else { z });
    let e = h8!(idct32!(kt, cift));
    let s = dct64_tek(kt, acik16!(|k: usize| r[2 * k + 1]));
    (e, s)
}

/// Yatay 64 noktalı DCT + `srshr #SH` + sekiz 8×8 devrik (`inv_txfm_horz_dct_64x8`):
/// `[c]` = `8c … 8c + 7` sütunları, 8 satır.
#[target_feature(enable = "neon")]
#[inline]
fn dct64_yatay<const SH: i32>(r: [int16x8_t; 32]) -> [[int16x8_t; 8]; 8] {
    use h8::{qadd, qsub};
    let (e, s) = dct64_yarilar(r);
    [0, 1, 2, 3, 4, 5, 6, 7].map(|c| {
        let b: [int16x8_t; 8] = core::array::from_fn(|i| {
            let j = 8 * c + i;
            let o = if j < 32 {
                qadd(e[j], s[31 - j])
            } else {
                qsub(e[63 - j], s[j - 32])
            };
            vrshrq_n_s16::<SH>(o)
        });
        devrik8x8h(b)
    })
}

/// Dikey 64 noktalı DCT + `srshr #4` + ekleme (`inv_txfm_add_vert_dct_8x64`
/// `add_dest_addsub`): 4'er satırlık `j` / `63 − j` çiftleri.
#[target_feature(enable = "neon")]
#[inline]
fn dct64_ekle(dst: &mut [u8], ds: usize, x0: usize, r: [int16x8_t; 32]) {
    use h8::{qadd, qsub};
    let (e, s) = dct64_yarilar(r);
    for q in 0..8 {
        let a = [0, 1, 2, 3].map(|i| vrshrq_n_s16::<4>(qadd(e[4 * q + i], s[31 - 4 * q - i])));
        ekle8!(&mut *dst, ds, x0, 4 * q; a);
        let b = [0, 1, 2, 3].map(|i| vrshrq_n_s16::<4>(qsub(e[4 * q + 3 - i], s[28 - 4 * q + i])));
        ekle8!(&mut *dst, ds, x0, 60 - 4 * q; b);
    }
}

/// 64'lük aile (`DCT_DCT`): `inv_txfm_add_dct_dct_{64x64,64x32,32x64,64x16,16x64}`.
/// Katsayılar en çok `32 × 32` (`sw = min(w, 32)`, `sh = min(h, 32)`, `coeff[x·sh + y]`).
/// Yatay geçiş 8 satırlık gruplarda (`eob_32x32` / `eob_16x32` eşikleri), dikey 8 sütunluk
/// gruplarda. 64x64 / 64x16 yatay `srshr #2`, 64x32 ölçek + `#1`, 32x64 ölçek + `#1`
/// (`horz_scale_dct_32x8`), 16x64 `#2` (`horz_16x8`).
#[target_feature(enable = "neon")]
#[inline]
fn dct64<const TX: usize>(dst: &mut [u8], ds: usize, coeff: &mut [i32], eob: usize) {
    let kt = katsayi(true);
    let (sw, sh) = match TX {
        T64X16 => (32, 16),
        T16X64 => (16, 32),
        _ => (32, 32),
    };
    let esik = match TX {
        T16X64 | T64X16 => [36, 151, 279],
        _ => [36, 136, 300],
    };
    let atla = |g: usize| g > 0 && eob < esik[g - 1];
    match TX {
        T64X64 | T64X32 | T64X16 => {
            // [g][c]: g. satır grubu, c. 8 sütunluk blok (64 sütun).
            let mut gr = [[[vdupq_n_s16(0); 8]; 8]; 4];
            for (g, gg) in gr.iter_mut().enumerate().take(sh / 8) {
                if atla(g) {
                    break;
                }
                let v: [int16x8_t; 32] = acik32!(|x: usize| oku8h(coeff, x * sh + g * 8));
                *gg = if TX == T64X32 {
                    dct64_yatay::<1>(acik32!(|x: usize| vqrdmulhq_n_s16(v[x], 2896 * 8)))
                } else {
                    dct64_yatay::<2>(v)
                };
            }
            coeff[..sw * sh].fill(0);
            let al = |c: usize, y: usize| gr[y / 8][c][y % 8];
            for c in 0..8 {
                let sutun = |y: usize| al(c, y);
                match TX {
                    T64X64 => dct64_ekle(dst, ds, c * 8, acik32!(sutun)),
                    T64X32 => h8!(idct32_ekle!(kt, &mut *dst, ds, c * 8, acik32!(sutun))),
                    _ => {
                        let v = h8!(idct16!(kt, acik16!(sutun)));
                        ekle8!(
                            &mut *dst,
                            ds,
                            c * 8,
                            acik16!(|i: usize| vrshrq_n_s16::<4>(v[i]))
                        );
                    }
                }
            }
        }
        T32X64 => {
            let gr: [[[int16x8_t; 8]; 4]; 4] = core::array::from_fn(|g| {
                if atla(g) {
                    return [[vdupq_n_s16(0); 8]; 4];
                }
                let v: [int16x8_t; 32] =
                    acik32!(|x: usize| vqrdmulhq_n_s16(oku8h(coeff, x * 32 + g * 8), 2896 * 8));
                let v = h8!(idct32!(kt, v));
                let v = acik32!(|i: usize| vrshrq_n_s16::<1>(v[i]));
                [0, 1, 2, 3].map(|c| devrik8x8h(sekiz(&v, c)))
            });
            coeff[..1024].fill(0);
            let al = |c: usize, y: usize| gr[y / 8][c][y % 8];
            for c in 0..4 {
                dct64_ekle(dst, ds, c * 8, acik32!(|y: usize| al(c, y)));
            }
        }
        _ => {
            // TX_16X64: `inv_txfm_horz_16x8` (ölçeksiz, `srshr #2`).
            let gr: [[[int16x8_t; 8]; 2]; 4] = core::array::from_fn(|g| {
                if atla(g) {
                    return [[vdupq_n_s16(0); 8]; 2];
                }
                let v: [int16x8_t; 16] = acik16!(|x: usize| oku8h(coeff, x * 32 + g * 8));
                let v = h8!(idct16!(kt, v));
                let v = acik16!(|i: usize| vrshrq_n_s16::<2>(v[i]));
                [
                    devrik8x8h([v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7]]),
                    devrik8x8h([v[8], v[9], v[10], v[11], v[12], v[13], v[14], v[15]]),
                ]
            });
            coeff[..512].fill(0);
            let al = |c: usize, y: usize| gr[y / 8][c][y % 8];
            for c in 0..2 {
                dct64_ekle(dst, ds, c * 8, acik32!(|y: usize| al(c, y)));
            }
        }
    }
}

/// `idct_dc w, h, shift` + `idct_dc_w*`: yalnız `coeff[0]` okunur ve sıfırlanır;
/// `sqrdmulh 2896·8` (2:1 dikdörtgende bir kez daha), `srshr #shift`, `sqrdmulh`, `srshr #4`,
/// bütün `w × h` piksele ekleme.
#[target_feature(enable = "neon")]
#[inline]
fn dc<const W: usize, const H: usize, const SHIFT: i32>(
    dst: &mut [u8],
    ds: usize,
    coeff: &mut [i32],
) {
    let dc = vqmovns_s32(coeff[0]);
    coeff[0] = 0;
    let mut v = vqrdmulhq_n_s16(vdupq_n_s16(dc), 2896 * 8);
    if W == 2 * H || 2 * W == H {
        v = vqrdmulhq_n_s16(v, 2896 * 8);
    }
    if SHIFT > 0 {
        v = vrshlq_s16(v, vdupq_n_s16(-(SHIFT as i16)));
    }
    let v = vrshrq_n_s16::<4>(vqrdmulhq_n_s16(v, 2896 * 8));
    match (W, H) {
        (4, 4) => ekle4!(dst, ds, [v; 2]),
        (4, 8) => ekle4!(dst, ds, [v; 4]),
        (4, _) => ekle4!(dst, ds, [v; 8]),
        (8, 32) => {
            ekle8!(&mut *dst, ds, 0, [v; 16]);
            ekle8!(&mut *dst, ds, 0, 16; [v; 16]);
        }
        (8, _) => ekle8!(dst, ds, 0, [v; H]),
        // `idct_dc_w16` / `idct_dc_w32`: satır başına 16 baytlık `uaddw` + `uaddw2` + `sqxtun2`,
        // tek geçiş (8 baytlık sütun geçişleri aynı satırlara dört kez döner).
        _ => {
            let u = vreinterpretq_u16_s16(v);
            for y in 0..H {
                // Satır tek dilimde: sınır denetimi satır başına bir kez.
                let satir = chunk_mut::<u8, W>(dst, y * ds);
                for x0 in (0..W).step_by(16) {
                    let r = chunk_mut::<u8, 16>(satir, x0);
                    let p = load_u8x16(r);
                    let lo = vreinterpretq_s16_u16(vaddw_u8(u, vget_low_u8(p)));
                    let hi = vreinterpretq_s16_u16(vaddw_high_u8(u, p));
                    store_u8x16(r, vqmovun_high_s16(vqmovun_s16(lo), hi));
                }
            }
        }
    }
}

/// `iwht4` (`itx.S`): sarmalayan (doyurmasız) `i16` toplama.
#[target_feature(enable = "neon")]
#[inline]
fn iwht4(r: [int16x4_t; 4]) -> [int16x4_t; 4] {
    let v16 = vadd_s16(r[0], r[1]);
    let v21 = vsub_s16(r[2], r[3]);
    let v20 = vshr_n_s16::<1>(vsub_s16(v16, v21));
    let v18 = vsub_s16(v20, r[1]);
    let v17 = vsub_s16(v20, r[3]);
    let v19 = vadd_s16(v21, v18);
    let v16 = vsub_s16(v16, v17);
    [v16, v17, v18, v19]
}

/// `inv_txfm_add_wht_wht_4x4_8bpc_neon`: `sshr #2`, `iwht4`, devrik, `iwht4`, ekleme
/// (`srshr` yok).
#[target_feature(enable = "neon")]
#[inline]
fn wht4x4(dst: &mut [u8], ds: usize, coeff: &mut [i32]) {
    let v = [0, 4, 8, 12].map(|o| vshr_n_s16::<2>(oku4h(coeff, o)));
    coeff[..16].fill(0);
    let v = iwht4(devrik4x4h(iwht4(v)));
    ekle4!(
        dst,
        ds,
        [vcombine_s16(v[0], v[1]), vcombine_s16(v[2], v[3])],
    );
}

/// `(TX, TP)` yuvasının `i16` gövdesi (dav1d `inv_txfm_add_<tür>_<boyut>_8bpc_neon`).
/// Çağıran sözleşmeyi denetler: `TX` hücresi, `coeff ≥ 1024`, `eob < sw·sh` (WHT hariç),
/// hedefte `h` satır × `w` bayt.
#[target_feature(enable = "neon")]
#[inline]
pub(super) fn govde<const TX: usize, const TP: usize>(
    dst: &mut [u8],
    ds: usize,
    coeff: &mut [i32],
    eob: usize,
) {
    if matches!(TX, T64X64 | T32X64 | T64X32 | T16X64 | T64X16) {
        // 64'lük ailede yalnız `DCT_DCT` desteklenir (`is_supported`).
        match TX {
            T64X64 if eob == 0 => dc::<64, 64, 2>(dst, ds, coeff),
            T64X32 if eob == 0 => dc::<64, 32, 1>(dst, ds, coeff),
            T32X64 if eob == 0 => dc::<32, 64, 1>(dst, ds, coeff),
            T64X16 if eob == 0 => dc::<64, 16, 2>(dst, ds, coeff),
            T16X64 if eob == 0 => dc::<16, 64, 2>(dst, ds, coeff),
            _ => dct64::<TX>(dst, ds, coeff, eob),
        }
        return;
    }
    if matches!(TX, T32X32 | T16X32 | T32X16 | T8X32 | T32X8) {
        // 32'lik ailede yalnız `DCT_DCT` (0) ve `IDTX` (9) desteklenir (`is_supported`).
        match (TP, TX) {
            (9, _) => iden32::<TX>(dst, ds, coeff, eob),
            (_, T32X32) if eob == 0 => dc::<32, 32, 2>(dst, ds, coeff),
            (_, T16X32) if eob == 0 => dc::<16, 32, 1>(dst, ds, coeff),
            (_, T32X16) if eob == 0 => dc::<32, 16, 1>(dst, ds, coeff),
            (_, T8X32) if eob == 0 => dc::<8, 32, 2>(dst, ds, coeff),
            (_, T32X8) if eob == 0 => dc::<32, 8, 2>(dst, ds, coeff),
            (_, T32X32) => dct32x32(dst, ds, coeff, eob),
            (_, T16X32) => dct16x32(dst, ds, coeff, eob),
            (_, T32X16) => dct32x16(dst, ds, coeff, eob),
            (_, T8X32) => dct8x32(dst, ds, coeff, eob),
            _ => dct32x8(dst, ds, coeff),
        }
        return;
    }
    let eh = eob_yarim(TX, TP);
    macro_rules! sec {
        ($y:ident, $d:ident) => {
            match TX {
                T4X4 => itx4x4::<$y, $d>(dst, ds, coeff),
                T8X8 => itx8x8::<$y, $d>(dst, ds, coeff),
                T4X8 => itx4x8::<$y, $d>(dst, ds, coeff),
                T8X4 => itx8x4::<$y, $d>(dst, ds, coeff),
                T16X16 => itx16x16::<$y, $d>(dst, ds, coeff, eh, eob),
                T8X16 => itx8x16::<$y, $d>(dst, ds, coeff, eh, eob),
                T16X8 => itx16x8::<$y, $d>(dst, ds, coeff),
                T4X16 => itx4x16::<$y, $d>(dst, ds, coeff, eh, eob),
                _ => itx16x4::<$y, $d>(dst, ds, coeff), // TX_16X4 (14)
            }
        };
    }
    match TP {
        0 if eob == 0 => match TX {
            T4X4 => dc::<4, 4, 0>(dst, ds, coeff),
            T8X8 => dc::<8, 8, 1>(dst, ds, coeff),
            T4X8 => dc::<4, 8, 0>(dst, ds, coeff),
            T8X4 => dc::<8, 4, 0>(dst, ds, coeff),
            T16X16 => dc::<16, 16, 2>(dst, ds, coeff),
            T8X16 => dc::<8, 16, 1>(dst, ds, coeff),
            T16X8 => dc::<16, 8, 1>(dst, ds, coeff),
            T4X16 => dc::<4, 16, 1>(dst, ds, coeff),
            _ => dc::<16, 4, 1>(dst, ds, coeff),
        },
        0 => sec!(DCT, DCT),
        1 => sec!(DCT, ADST),
        2 => sec!(ADST, DCT),
        3 => sec!(ADST, ADST),
        4 => sec!(DCT, FLIP),
        5 => sec!(FLIP, DCT),
        6 => sec!(FLIP, FLIP),
        7 => sec!(FLIP, ADST),
        8 => sec!(ADST, FLIP),
        9 => sec!(IDEN, IDEN),
        10 => sec!(IDEN, DCT),
        11 => sec!(DCT, IDEN),
        12 => sec!(IDEN, ADST),
        13 => sec!(ADST, IDEN),
        14 => sec!(IDEN, FLIP),
        15 => sec!(FLIP, IDEN),
        _ => wht4x4(dst, ds, coeff),
    }
}

// 10 bpc gövdeleri (`itx16.S` düzeni): bu dosyanın 1B makrolarını `.4s` bağlamında kullanır;
// makrolar metin sırasıyla görünür olduğundan bildirim dosya sonundadır.
#[path = "itx10.rs"]
pub(super) mod itx10;
