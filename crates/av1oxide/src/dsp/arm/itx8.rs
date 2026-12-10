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
//!    (b) 16×16 / 8×16 / 4×16'da `eob < eob_half` iken ikinci satır yarısı (`y ≥ 8`) okunmaz.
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

use super::giris::load_i32x4;
use crate::dsp::arm::mem::{chunk, chunk_mut, load_u8x8, store_u8x8};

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

/// `identity16` / `identity_8x16_shift*` çarpanı: `2·(5793 − 4096)·8`.
const IDEN16: i16 = 2 * (5793 - 4096) * 8;
/// `identity4` / `identity_8x4_shift1` çarpanı: `(5793 − 4096)·8`.
const IDEN4: i16 = (5793 - 4096) * 8;

/// `itx.S` `.4h` / `.8h` ortak 1B dönüşümleri, makro gövdesi olarak: her çağrı yerinde satır içi
/// açılır (iki çağrı noktalı büyük işlevlerin `[V; N]` dizilerini yığından geçirmesini önler).
/// Çağrı yeri yardımcıları blok içi `use h4::*` / `use h8::*` ile bağlar ([`h4!`] / [`h8!`]).
/// Şeritler bağımsızdır; her işlem dav1d makrosunun komutuyla aynı şerit anlamını taşır
/// (`ml` = `smull_smlal` + `sqrshrn #12`, `mls` = `smull_smlsl` + `sqrshrn #12`).
///
/// `idct_4`: `v0.h = {2896, 2896·8, 1567, 3784}`.
macro_rules! idct4 {
    ($r:expr) => {{
        let [r0, r1, r2, r3] = $r;
        let v6 = ml(r1, 3784, r3, 1567);
        let v7 = mls(r1, 1567, r3, 3784);
        let v2 = ml(r0, 2896, r2, 2896);
        let v3 = mls(r0, 2896, r2, 2896);
        [qadd(v2, v6), qadd(v3, v7), qsub(v3, v7), qsub(v2, v6)]
    }};
}

/// 4 noktalı 1B dönüşüm (`T` = [`DCT`] / [`ADST`] / [`FLIP`] / [`IDEN`]); özdeşlik
/// `inv_identity_*_x4` = `x + sqrdmulh(x, (5793 − 4096)·8)`, doyurmalı.
macro_rules! tx4 {
    ($t:expr, $r:expr) => {{
        let r = $r;
        match $t {
            DCT => idct4!(r),
            ADST => iadst4::<false>(r),
            FLIP => iadst4::<true>(r),
            _ => r.map(|x| qadd(x, rdmulh(x, IDEN4))),
        }
    }};
}

/// `idct_8`: `v0.h[4..8] = {799, 4017, 3406, 2276}`.
macro_rules! idct8 {
    ($r:expr) => {{
        let r = $r;
        let [e0, e1, e2, e3] = idct4!([r[0], r[2], r[4], r[6]]);
        let t4a = mls(r[1], 799, r[7], 4017);
        let t7a = ml(r[1], 4017, r[7], 799);
        let t5a = mls(r[5], 3406, r[3], 2276);
        let t6a = ml(r[5], 2276, r[3], 3406);
        let t4 = qadd(t4a, t5a);
        let t5a = qsub(t4a, t5a);
        let t7 = qadd(t7a, t6a);
        let t6a = qsub(t7a, t6a);
        let t5 = mls(t6a, 2896, t5a, 2896);
        let t6 = ml(t6a, 2896, t5a, 2896);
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
    ($ters:expr, $r:expr) => {{
        let r = $r;
        let t0a = ml(r[7], 4076, r[0], 401);
        let t1a = mls(r[7], 401, r[0], 4076);
        let t2a = ml(r[5], 3612, r[2], 1931);
        let t3a = mls(r[5], 1931, r[2], 3612);
        let t4a = ml(r[3], 2598, r[4], 3166);
        let t5a = mls(r[3], 3166, r[4], 2598);
        let t6a = ml(r[1], 1189, r[6], 3920);
        let t7a = mls(r[1], 3920, r[6], 1189);

        let t0 = qadd(t0a, t4a);
        let t4 = qsub(t0a, t4a);
        let t1 = qadd(t1a, t5a);
        let t5 = qsub(t1a, t5a);
        let t2 = qadd(t2a, t6a);
        let t6 = qsub(t2a, t6a);
        let t3 = qadd(t3a, t7a);
        let t7 = qsub(t3a, t7a);

        let t4a = ml(t4, 3784, t5, 1567);
        let t5a = mls(t4, 1567, t5, 3784);
        let t6a = mls(t7, 3784, t6, 1567);
        let t7a = ml(t7, 1567, t6, 3784);

        let o0 = qadd(t0, t2);
        let t2 = qsub(t0, t2);
        let o7 = qneg(qadd(t1, t3));
        let t3 = qsub(t1, t3);
        let o1 = qneg(qadd(t4a, t6a));
        let t6 = qsub(t4a, t6a);
        let o6 = qadd(t5a, t7a);
        let t7 = qsub(t5a, t7a);

        let o3 = qneg(ml(t2, 2896, t3, 2896));
        let o4 = mls(t2, 2896, t3, 2896);
        let o5 = qneg(mls(t6, 2896, t7, 2896));
        let o2 = ml(t6, 2896, t7, 2896);
        if $ters {
            [o7, o6, o5, o4, o3, o2, o1, o0]
        } else {
            [o0, o1, o2, o3, o4, o5, o6, o7]
        }
    }};
}

/// 8 noktalı 1B dönüşüm (`inv_identity_*_x8` = `sqshl #1`).
macro_rules! tx8 {
    ($t:expr, $r:expr) => {{
        let r = $r;
        match $t {
            DCT => idct8!(r),
            ADST => iadst8!(false, r),
            FLIP => iadst8!(true, r),
            _ => r.map(|x| qshl1(x)),
        }
    }};
}

/// `idct_16`: `v1.h = {401, 4076, 3166, 2598, 1931, 3612, 3920, 1189}`. `t10a` dav1d'de 32 bitte
/// `neg` edilip daraltılır: `sqrshrn(−(a·3784 + b·1567))` = `ml(a, −3784, b, −1567)`.
macro_rules! idct16 {
    ($r:expr) => {{
        let r = $r;
        let e = idct8!([r[0], r[2], r[4], r[6], r[8], r[10], r[12], r[14]]);
        let t8a = mls(r[1], 401, r[15], 4076);
        let t15a = ml(r[1], 4076, r[15], 401);
        let t9a = mls(r[9], 3166, r[7], 2598);
        let t14a = ml(r[9], 2598, r[7], 3166);
        let t10a = mls(r[5], 1931, r[11], 3612);
        let t13a = ml(r[5], 3612, r[11], 1931);
        let t11a = mls(r[13], 3920, r[3], 1189);
        let t12a = ml(r[13], 1189, r[3], 3920);

        let t9 = qsub(t8a, t9a);
        let t8 = qadd(t8a, t9a);
        let t14 = qsub(t15a, t14a);
        let t15 = qadd(t15a, t14a);
        let t10 = qsub(t11a, t10a);
        let t11 = qadd(t11a, t10a);
        let t12 = qadd(t12a, t13a);
        let t13 = qsub(t12a, t13a);

        let t9a = mls(t14, 1567, t9, 3784);
        let t14a = ml(t14, 3784, t9, 1567);
        let t13a = mls(t13, 1567, t10, 3784);
        let t10a = ml(t13, -3784, t10, -1567);

        let t11a = qsub(t8, t11);
        let t8a = qadd(t8, t11);
        let t12a = qsub(t15, t12);
        let t15a = qadd(t15, t12);
        let t9 = qadd(t9a, t10a);
        let t10 = qsub(t9a, t10a);
        let t13 = qsub(t14a, t13a);
        let t14 = qadd(t14a, t13a);

        let t11 = mls(t12a, 2896, t11a, 2896);
        let t12 = ml(t12a, 2896, t11a, 2896);
        let t10a = mls(t13, 2896, t10, 2896);
        let t13a = ml(t13, 2896, t10, 2896);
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
    ($ters:expr, $r:expr) => {{
        let r = $r;
        let t0 = ml(r[15], 4091, r[0], 201);
        let t1 = mls(r[15], 201, r[0], 4091);
        let t2 = ml(r[13], 3973, r[2], 995);
        let t3 = mls(r[13], 995, r[2], 3973);
        let t4 = ml(r[11], 3703, r[4], 1751);
        let t5 = mls(r[11], 1751, r[4], 3703);
        let t6 = ml(r[9], 3290, r[6], 2440);
        let t7 = mls(r[9], 2440, r[6], 3290);
        let t8 = ml(r[7], 2751, r[8], 3035);
        let t9 = mls(r[7], 3035, r[8], 2751);
        let t10 = ml(r[5], 2106, r[10], 3513);
        let t11 = mls(r[5], 3513, r[10], 2106);
        let t12 = ml(r[3], 1380, r[12], 3857);
        let t13 = mls(r[3], 3857, r[12], 1380);
        let t14 = ml(r[1], 601, r[14], 4052);
        let t15 = mls(r[1], 4052, r[14], 601);

        let t8a = qsub(t0, t8);
        let t0a = qadd(t0, t8);
        let t9a = qsub(t1, t9);
        let t1a = qadd(t1, t9);
        let t2a = qadd(t2, t10);
        let t10a = qsub(t2, t10);
        let t3a = qadd(t3, t11);
        let t11a = qsub(t3, t11);
        let t4a = qadd(t4, t12);
        let t12a = qsub(t4, t12);
        let t5a = qadd(t5, t13);
        let t13a = qsub(t5, t13);
        let t6a = qadd(t6, t14);
        let t14a = qsub(t6, t14);
        let t7a = qadd(t7, t15);
        let t15a = qsub(t7, t15);

        let t8 = ml(t8a, 4017, t9a, 799);
        let t9 = mls(t8a, 799, t9a, 4017);
        let t10 = ml(t10a, 2276, t11a, 3406);
        let t11 = mls(t10a, 3406, t11a, 2276);
        let t12 = mls(t13a, 4017, t12a, 799);
        let t13 = ml(t13a, 799, t12a, 4017);
        let t14 = mls(t15a, 2276, t14a, 3406);
        let t15 = ml(t15a, 3406, t14a, 2276);

        let t4 = qsub(t0a, t4a);
        let t0 = qadd(t0a, t4a);
        let t5 = qsub(t1a, t5a);
        let t1 = qadd(t1a, t5a);
        let t2 = qadd(t2a, t6a);
        let t6 = qsub(t2a, t6a);
        let t3 = qadd(t3a, t7a);
        let t7 = qsub(t3a, t7a);
        let t8a = qadd(t8, t12);
        let t12a = qsub(t8, t12);
        let t9a = qadd(t9, t13);
        let t13a = qsub(t9, t13);
        let t10a = qadd(t10, t14);
        let t14a = qsub(t10, t14);
        let t11a = qadd(t11, t15);
        let t15a = qsub(t11, t15);

        let t4a = ml(t4, 3784, t5, 1567);
        let t5a = mls(t4, 1567, t5, 3784);
        let t6a = mls(t7, 3784, t6, 1567);
        let t7a = ml(t7, 1567, t6, 3784);
        let t12 = ml(t12a, 3784, t13a, 1567);
        let t13 = mls(t12a, 1567, t13a, 3784);
        let t14 = mls(t15a, 3784, t14a, 1567);
        let t15 = ml(t15a, 1567, t14a, 3784);

        let t2a = qsub(t0, t2);
        let o0 = qadd(t0, t2);
        let t3a = qsub(t1, t3);
        let o15 = qneg(qadd(t1, t3));
        let t15a = qsub(t13, t15);
        let o13 = qneg(qadd(t13, t15));
        let o2 = qadd(t12, t14);
        let t14a = qsub(t12, t14);
        let o1 = qneg(qadd(t8a, t10a));
        let t10 = qsub(t8a, t10a);
        let o14 = qadd(t9a, t11a);
        let t11 = qsub(t9a, t11a);
        let o3 = qneg(qadd(t4a, t6a));
        let t6 = qsub(t4a, t6a);
        let o12 = qadd(t5a, t7a);
        let t7 = qsub(t5a, t7a);

        let o8 = mls(t2a, 2896, t3a, 2896);
        let o7 = qneg(ml(t2a, 2896, t3a, 2896));
        let o5 = qneg(ml(t14a, 2896, t15a, 2896));
        let o10 = mls(t14a, 2896, t15a, 2896);
        let o4 = ml(t6, 2896, t7, 2896);
        let o11 = qneg(mls(t6, 2896, t7, 2896));
        let o6 = ml(t10, 2896, t11, 2896);
        let o9 = qneg(mls(t10, 2896, t11, 2896));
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
    ($t:expr, $r:expr) => {{
        let r = $r;
        match $t {
            DCT => idct16!(r),
            ADST => iadst16!(false, r),
            FLIP => iadst16!(true, r),
            _ => r.map(|x| qadd(qadd(x, x), rdmulh(x, IDEN16))),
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
    /// `smull_smlal`: `sat16((a·ca + b·cb + 2048) >> 12)`.
    #[target_feature(enable = "neon")]
    #[inline]
    pub(super) fn ml(a: V, ca: i16, b: V, cb: i16) -> V {
        vqrshrn_n_s32::<12>(vmlal_n_s16(vmull_n_s16(a, ca), b, cb))
    }
    /// `smull_smlsl`: `sat16((a·ca − b·cb + 2048) >> 12)`.
    #[target_feature(enable = "neon")]
    #[inline]
    pub(super) fn mls(a: V, ca: i16, b: V, cb: i16) -> V {
        vqrshrn_n_s32::<12>(vmlsl_n_s16(vmull_n_s16(a, ca), b, cb))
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
    /// `smull_smlal` + `smull2_smlal2`, `sqrshrn` + `sqrshrn2 #12`.
    #[target_feature(enable = "neon")]
    #[inline]
    pub(super) fn ml(a: V, ca: i16, b: V, cb: i16) -> V {
        let lo = vmlal_n_s16(vmull_n_s16(vget_low_s16(a), ca), vget_low_s16(b), cb);
        let hi = vmlal_high_n_s16(vmull_high_n_s16(a, ca), b, cb);
        vqrshrn_high_n_s32::<12>(vqrshrn_n_s32::<12>(lo), hi)
    }
    /// `smull_smlsl` + `smull2_smlsl2`, `sqrshrn` + `sqrshrn2 #12`.
    #[target_feature(enable = "neon")]
    #[inline]
    pub(super) fn mls(a: V, ca: i16, b: V, cb: i16) -> V {
        let lo = vmlsl_n_s16(vmull_n_s16(vget_low_s16(a), ca), vget_low_s16(b), cb);
        let hi = vmlsl_high_n_s16(vmull_high_n_s16(a, ca), b, cb);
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
}

/// `inv_txfm_add_4x4_neon` (8 bpc): `Y` satır (ilk geçiş, yatay), `D` sütun (dikey) 1B türü.
/// `v[x]` şeridi `y` = `coeff[x·4 + y]`.
#[target_feature(enable = "neon")]
#[inline]
fn itx4x4<const Y: u8, const D: u8>(dst: &mut [u8], ds: usize, coeff: &mut [i32]) {
    let v = [0, 4, 8, 12].map(|o| oku4h(coeff, o));
    coeff[..16].fill(0);
    let v = h4!(tx4!(D, devrik4x4h(tx4!(Y, v))));
    let r = |a, b| vrshrq_n_s16::<4>(vcombine_s16(a, b));
    ekle4!(dst, ds, [r(v[0], v[1]), r(v[2], v[3])]);
}

/// `inv_txfm_add_8x8_neon` / `inv_txfm_identity_add_8x8_neon`: ilk geçiş + `srshr #1`
/// (ilk geçiş özdeşlikse `sqshl #1` ile `srshr #1` birbirini götürür, ikisi de atlanır),
/// `transpose_8x8h`, ikinci geçiş, `srshr #4` + ekleme.
#[target_feature(enable = "neon")]
#[inline]
fn itx8x8<const Y: u8, const D: u8>(dst: &mut [u8], ds: usize, coeff: &mut [i32]) {
    let v = [0, 8, 16, 24, 32, 40, 48, 56].map(|o| oku8h(coeff, o));
    coeff[..64].fill(0);
    let v = if Y == IDEN {
        v
    } else {
        h8!(tx8!(Y, v)).map(|x| vrshrq_n_s16::<1>(x))
    };
    let v = h8!(tx8!(D, devrik8x8h(v)));
    ekle8!(dst, ds, 0, v.map(|x| vrshrq_n_s16::<4>(x)));
}

/// `inv_txfm_add_8x4_neon` (`w = 8`, `h = 4`): giriş `sqrdmulh 2896·8`, `.4h` 8 noktalı ilk
/// geçiş, iki `transpose_4x4h`, `.8h` 4 noktalı ikinci geçiş.
#[target_feature(enable = "neon")]
#[inline]
fn itx8x4<const Y: u8, const D: u8>(dst: &mut [u8], ds: usize, coeff: &mut [i32]) {
    let v = [0, 4, 8, 12, 16, 20, 24, 28].map(|o| vqrdmulh_n_s16(oku4h(coeff, o), 2896 * 8));
    coeff[..32].fill(0);
    let v = h4!(tx8!(Y, v));
    let a = devrik4x4h([v[0], v[1], v[2], v[3]]);
    let b = devrik4x4h([v[4], v[5], v[6], v[7]]);
    let v = h8!(tx4!(D, [0, 1, 2, 3].map(|i| vcombine_s16(a[i], b[i]))));
    ekle8!(dst, ds, 0, v.map(|x| vrshrq_n_s16::<4>(x)));
}

/// `inv_txfm_add_4x8_neon` (`w = 4`, `h = 8`): giriş `sqrdmulh 2896·8`, `.8h` 4 noktalı ilk
/// geçiş, `transpose_4x8h`, `.4h` 8 noktalı ikinci geçiş.
#[target_feature(enable = "neon")]
#[inline]
fn itx4x8<const Y: u8, const D: u8>(dst: &mut [u8], ds: usize, coeff: &mut [i32]) {
    let v = [0, 8, 16, 24].map(|o| vqrdmulhq_n_s16(oku8h(coeff, o), 2896 * 8));
    coeff[..32].fill(0);
    let v = h8!(tx4!(Y, v));
    let a = devrik4x4h(v.map(|x| vget_low_s16(x)));
    let b = devrik4x4h(v.map(|x| vget_high_s16(x)));
    let v = h4!(tx8!(D, [a[0], a[1], a[2], a[3], b[0], b[1], b[2], b[3]]));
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
    let mut t = [[vdupq_n_s16(0); 16]; 2];
    let gruplar = if eob < eh { 1 } else { 2 };
    for g in 0..gruplar {
        let v: [int16x8_t; 16] = core::array::from_fn(|k| oku8h(coeff, k * 16 + g * 8));
        let v = if Y == IDEN {
            v.map(|x| vrhaddq_s16(x, vshrq_n_s16::<1>(vqrdmulhq_n_s16(x, IDEN16))))
        } else {
            h8!(tx16!(Y, v)).map(|x| vrshrq_n_s16::<2>(x))
        };
        let a = devrik8x8h([v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7]]);
        let b = devrik8x8h([v[8], v[9], v[10], v[11], v[12], v[13], v[14], v[15]]);
        for r in 0..8 {
            t[0][g * 8 + r] = a[r];
            t[1][g * 8 + r] = b[r];
        }
    }
    coeff[..256].fill(0);
    let v = h8!(tx16!(D, t[0]));
    ekle8!(dst, ds, 0, v.map(|x| vrshrq_n_s16::<4>(x)));
    let v = h8!(tx16!(D, t[1]));
    ekle8!(dst, ds, 8, v.map(|x| vrshrq_n_s16::<4>(x)));
}

/// `inv_txfm_add_16x8_neon` (`w = 16`, `h = 8`): giriş ölçeği, yatay 16 noktalı geçiş +
/// `srshr #1` (özdeşlikte `identity_8x16_shift1`), iki 8×8 blokta dikey 8 noktalı geçiş.
#[target_feature(enable = "neon")]
#[inline]
fn itx16x8<const Y: u8, const D: u8>(dst: &mut [u8], ds: usize, coeff: &mut [i32]) {
    let v: [int16x8_t; 16] =
        core::array::from_fn(|k| vqrdmulhq_n_s16(oku8h(coeff, k * 8), 2896 * 8));
    coeff[..128].fill(0);
    let v = if Y == IDEN {
        v.map(|x| iden16_kay1(x))
    } else {
        h8!(tx16!(Y, v)).map(|x| vrshrq_n_s16::<1>(x))
    };
    let a = devrik8x8h([v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7]]);
    let a = h8!(tx8!(D, a));
    ekle8!(dst, ds, 0, a.map(|x| vrshrq_n_s16::<4>(x)));
    let b = devrik8x8h([v[8], v[9], v[10], v[11], v[12], v[13], v[14], v[15]]);
    let b = h8!(tx8!(D, b));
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
    let yari = |coeff: &[i32], g: usize| {
        let v = [0, 1, 2, 3, 4, 5, 6, 7]
            .map(|x| vqrdmulhq_n_s16(oku8h(coeff, x * 16 + g * 8), 2896 * 8));
        let v = if Y == IDEN {
            v
        } else {
            h8!(tx8!(Y, v)).map(|x| vrshrq_n_s16::<1>(x))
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
    let v: [int16x4_t; 16] = core::array::from_fn(|k| oku4h(coeff, k * 4));
    coeff[..64].fill(0);
    let (p, q) = if Y == IDEN {
        let p = [0, 1, 2, 3].map(|i| iden16_kay1(vcombine_s16(v[i], v[i + 4])));
        let q = [0, 1, 2, 3].map(|i| iden16_kay1(vcombine_s16(v[8 + i], v[12 + i])));
        (p, q)
    } else {
        let v = h4!(tx16!(Y, v));
        let p = [0, 1, 2, 3].map(|i| vrshrq_n_s16::<1>(vcombine_s16(v[i], v[i + 4])));
        let q = [0, 1, 2, 3].map(|i| vrshrq_n_s16::<1>(vcombine_s16(v[8 + i], v[12 + i])));
        (p, q)
    };
    let a = h8!(tx4!(D, devrik4x8h(p)));
    ekle8!(dst, ds, 0, a.map(|x| vrshrq_n_s16::<4>(x)));
    let b = h8!(tx4!(D, devrik4x8h(q)));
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
    let yari = |coeff: &[i32], g: usize| {
        let v = [0, 1, 2, 3].map(|x| oku8h(coeff, x * 16 + g * 8));
        let v = if Y == IDEN {
            v.map(|x| vrhaddq_s16(x, vqrdmulhq_n_s16(x, IDEN4)))
        } else {
            h8!(tx4!(Y, v)).map(|x| vrshrq_n_s16::<1>(x))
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
        (8, 4) => ekle8!(dst, ds, 0, [v; 4]),
        (8, 8) => ekle8!(dst, ds, 0, [v; 8]),
        (8, _) => ekle8!(dst, ds, 0, [v; 16]),
        (_, 4) => {
            ekle8!(dst, ds, 0, [v; 4]);
            ekle8!(dst, ds, 8, [v; 4]);
        }
        (_, 8) => {
            ekle8!(dst, ds, 0, [v; 8]);
            ekle8!(dst, ds, 8, [v; 8]);
        }
        _ => {
            ekle8!(dst, ds, 0, [v; 16]);
            ekle8!(dst, ds, 8, [v; 16]);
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
