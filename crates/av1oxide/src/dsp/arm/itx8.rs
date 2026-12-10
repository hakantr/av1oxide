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
//! 5. **Uyumsuz girdi** (ör. `±cf_max` uç desenleri): sonuç dav1d C'den farklı olabilir;
//!    hedef dav1d ARM asm davranışıdır (proje ilkesi). Her durumda panik yoktur, piksel
//!    `[0, 255]`'tedir ve katsayı sıfırlama sözleşmesi korunur.
//!
//! Doğrulama: `tests/itx_arm64.rs` (C oracle small / large ile birebir; extreme küme dav1d ARM
//! asm çıktısıyla birebir; ileri dönüşümle üretilen geçerli katsayılarla skalerle birebir).

#![forbid(unsafe_code)]

use core::arch::aarch64::*;

use super::giris::load_i32x4;
use crate::dsp::arm::mem::{chunk, chunk_mut};

/// 1B tür kodu (`const` parametre): DCT.
pub(super) const DCT: u8 = 0;
/// ADST.
pub(super) const ADST: u8 = 1;
/// flipADST.
pub(super) const FLIP: u8 = 2;
/// Özdeşlik.
pub(super) const IDEN: u8 = 3;

/// `idct_4` (`itx.S`): `v0.h = {2896, 2896·8, 1567, 3784}`.
#[target_feature(enable = "neon")]
#[inline]
fn idct4(r: [int16x4_t; 4]) -> [int16x4_t; 4] {
    let [r0, r1, r2, r3] = r;
    // smull_smlal v6: r1·3784 + r3·1567; smull_smlsl v4: r1·1567 − r3·3784.
    let v6 = vqrshrn_n_s32::<12>(vmlal_n_s16(vmull_n_s16(r1, 3784), r3, 1567));
    let v7 = vqrshrn_n_s32::<12>(vmlsl_n_s16(vmull_n_s16(r1, 1567), r3, 3784));
    let v2 = vqrshrn_n_s32::<12>(vmlal_n_s16(vmull_n_s16(r0, 2896), r2, 2896));
    let v3 = vqrshrn_n_s32::<12>(vmlsl_n_s16(vmull_n_s16(r0, 2896), r2, 2896));
    [
        vqadd_s16(v2, v6),
        vqadd_s16(v3, v7),
        vqsub_s16(v3, v7),
        vqsub_s16(v2, v6),
    ]
}

/// `iadst_4x4` (`itx.S`): `v0.h = {1321, 3803, 2482, 3344}`, `v0.s[2] = 3344`.
/// `FLIP` çıkış sırasını ters çevirir (`inv_flipadst_4h_x4`).
#[target_feature(enable = "neon")]
#[inline]
fn iadst4<const TERS: bool>(r: [int16x4_t; 4]) -> [int16x4_t; 4] {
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

/// `inv_identity_4h_x4` (`itx.S`): `x + sqrdmulh(x, (5793 − 4096)·8)`, doyurmalı.
#[target_feature(enable = "neon")]
#[inline]
fn iiden4(r: [int16x4_t; 4]) -> [int16x4_t; 4] {
    r.map(|x| vqadd_s16(x, vqrdmulh_n_s16(x, (5793 - 4096) * 8)))
}

/// 4 noktalı 1B dönüşüm (`T` = [`DCT`] / [`ADST`] / [`FLIP`] / [`IDEN`]).
#[target_feature(enable = "neon")]
#[inline]
fn tx4<const T: u8>(r: [int16x4_t; 4]) -> [int16x4_t; 4] {
    match T {
        DCT => idct4(r),
        ADST => iadst4::<false>(r),
        FLIP => iadst4::<true>(r),
        _ => iiden4(r),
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

/// `coeff[0..16]`'yı `.4h` dört vektöre doyurmalı daraltarak okur ve sıfırlar
/// (`ld1 {v16.4h-v19.4h}` + `st1 {v31.8h}` ×2). `v[x]` şeridi `y` = `coeff[x·4 + y]`.
#[target_feature(enable = "neon")]
#[inline]
fn oku_sifirla4x4(coeff: &mut [i32]) -> [int16x4_t; 4] {
    let v = [0, 4, 8, 12].map(|o| vqmovn_s32(load_i32x4(chunk(coeff, o))));
    coeff[..16].fill(0);
    v
}

/// `L(itx_4x4_end)`: `a` = satır 0 | 1, `b` = satır 2 | 3 (`.8h`, `srshr #4` uygulanmış);
/// `uaddw` + `sqxtun`, satır başına 4 bayt.
#[target_feature(enable = "neon")]
#[inline]
fn ekle4x4(dst: &mut [u8], ds: usize, a: int16x8_t, b: int16x8_t) {
    let oku = |o: usize| u32::from_le_bytes(*chunk::<u8, 4>(dst, o));
    let p0 = vreinterpret_u8_u32(vset_lane_u32::<1>(oku(ds), vdup_n_u32(oku(0))));
    let p1 = vreinterpret_u8_u32(vset_lane_u32::<1>(oku(3 * ds), vdup_n_u32(oku(2 * ds))));
    let u = vreinterpretq_u16_s16;
    let s = vreinterpretq_s16_u16;
    let q0 = vreinterpret_u32_u8(vqmovun_s16(s(vaddw_u8(u(a), p0))));
    let q1 = vreinterpret_u32_u8(vqmovun_s16(s(vaddw_u8(u(b), p1))));
    for (i, w) in [
        vget_lane_u32::<0>(q0),
        vget_lane_u32::<1>(q0),
        vget_lane_u32::<0>(q1),
        vget_lane_u32::<1>(q1),
    ]
    .into_iter()
    .enumerate()
    {
        *chunk_mut::<u8, 4>(dst, i * ds) = w.to_le_bytes();
    }
}

/// `inv_txfm_add_4x4_neon` (8 bpc): `Y` satır (ilk geçiş, yatay), `D` sütun (dikey) 1B türü.
/// Sözleşme girişte denetlendi (`coeff ≥ 16`, hedefte 4 satır × 4 bayt).
#[target_feature(enable = "neon")]
#[inline]
pub(super) fn itx4x4<const Y: u8, const D: u8>(dst: &mut [u8], ds: usize, coeff: &mut [i32]) {
    let v = tx4::<Y>(oku_sifirla4x4(coeff));
    let v = tx4::<D>(devrik4x4h(v));
    let a = vrshrq_n_s16::<4>(vcombine_s16(v[0], v[1]));
    let b = vrshrq_n_s16::<4>(vcombine_s16(v[2], v[3]));
    ekle4x4(dst, ds, a, b);
}

/// `inv_txfm_add_dct_dct_4x4_8bpc_neon` DC yolu (`eob == 0`): yalnız `coeff[0]` okunur ve
/// sıfırlanır; `sqrdmulh(dc, 2896·8)` ×2 + `srshr #4`.
#[target_feature(enable = "neon")]
#[inline]
pub(super) fn dc4x4(dst: &mut [u8], ds: usize, coeff: &mut [i32]) {
    let dc = vqmovns_s32(coeff[0]);
    coeff[0] = 0;
    let v = vqrdmulhq_n_s16(vdupq_n_s16(dc), 2896 * 8);
    let v = vrshrq_n_s16::<4>(vqrdmulhq_n_s16(v, 2896 * 8));
    ekle4x4(dst, ds, v, v);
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
pub(super) fn wht4x4(dst: &mut [u8], ds: usize, coeff: &mut [i32]) {
    let v = oku_sifirla4x4(coeff).map(|x| vshr_n_s16::<2>(x));
    let v = iwht4(devrik4x4h(iwht4(v)));
    ekle4x4(dst, ds, vcombine_s16(v[0], v[1]), vcombine_s16(v[2], v[3]));
}
