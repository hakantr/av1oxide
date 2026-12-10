//! `aarch64` NEON 10 bpc ters dönüşüm + ekleme: dav1d `src/arm/64/itx16.S` düzeni.
//!
//! ## Yöntem
//!
//! dav1d 1.5.5 `itx16.S`'in 10 bpc düzeni (ARM64 16 bpc asm'i yalnız 10 bpc'dir; 12 bpc C'ye
//! düşer, bizde de `i32` genel yolda kalır):
//!
//! - **İlk (yatay) geçiş `.4s`:** katsayılar `int32` şeritlerde (4 satır), kelebekler `mul` +
//!   `mla` / `mls` (32 bit, sarmalı) + `srshr #12`, toplamalar `sqadd` / `sqsub`; dav1d'nin
//!   satır kırpma noktalarında (`idct_8` / `idct_16` / `iadst_8` / `iadst_16` içi) `smin` /
//!   `smax` `[−2^17, 2^17 − 1]`. Çekirdekler [`super`]'deki 1B makrolardır (`s4` bağlamı:
//!   aynı işlem sırası, `kirp` kancası burada etkin). Ardından `sqrshrn #shift` ile `.8h`'ye
//!   daraltma ve `transpose_4x8h`.
//! - **İkinci (dikey) geçiş `.8h` / `.4h`:** 8 bpc ile aynı işlevler (`itx16.S` `X(inv_*_8h_*)`
//!   ile `itx.S`'tekileri çağırır), `srshr #4`, `usqadd` + `smin 0x3ff`.
//!
//! ## Doğruluk kanıtı (10 bpc, uyumlu girdi → dav1d C / skaler ile bit-birebir)
//!
//! 1. **Girdi aralığı.** Çözücü `cf ∈ [−2^17, 2^17 − 1]` (`cf_max = 2^17 − 1`) üretir.
//! 2. **Ara değer sınırı.** AV1 §7.13.3: satır dönüşümünde `T[]` değerleri `BitDepth + 8 = 18`
//!    bit, sütun dönüşümünde `Max(BitDepth + 6, 16) = 16` bit işaretli tamsayıya sığar
//!    (uyumluluk şartı). Satır kırpmaları (`[−2^17, 2^17 − 1]`) ve sütun daraltması
//!    (`sqrshrn` → `int16`) bu değerlerde etkisizdir; C'nin `iclip`'leri de öyle.
//! 3. **32 bit sarma devreye girmez.** Bir kelebek `a·c₀ ± b·c₁`'dir; `|a|, |b| < 2^17`
//!    (18 bit, kırpma sonrası ya da kırpılmış değerlerin bir toplamı ≤ 2^18) ve `c ≤ 4096 = 2^12`
//!    iken `|a·c₀ ± b·c₁| < 2·2^18·2^12 = 2^31`. `rect2` ölçeği `sqrdmulh(x, 2896·8·2^16)` =
//!    `(x·2896 + 2048) >> 12` (`|x| < 2^17`, tam). `iadst4`'teki üç terimli toplam
//!    `< 3·2^17·3803 < 2^31`. Dolayısıyla `mul` / `mla` sonuçları C'nin `int` çarpımlarıyla
//!    aynıdır; `srshr #12` = `(x + 2048) >> 12`.
//! 4. **Sütun geçişi** 16 bit; 8 bpc kanıtı ([`super`] belge 2–4) aynen geçerlidir.
//! 5. **eob dilimleri** (`eob_16x16` / `eob_8x16` / `eob_4x16` ve özdeşlik varyantları): eşiğin
//!    altındaki 4 satırlık gruplar okunmaz; uyumlu akışta tarama sırası gereği o katsayılar
//!    sıfırdır. Katsayı tamponu her durumda tamamen sıfırlanır.
//! 6. **Uyumsuz girdi:** hedef dav1d ARM asm davranışıdır (32 bit sarma, doyurma ve kırpma
//!    noktaları birebir). Panik yoktur; piksel `[0, 1023]`'tedir (`usqadd` + `smin`).
//!
//! Doğrulama: `tests/itx_arm64.rs` (C oracle small / large ile birebir; extreme küme dav1d ARM
//! asm (`itx-extreme-10-asm-expect.bin`) ile birebir; geçerli katsayılarla skalerle birebir).

#![forbid(unsafe_code)]

use core::arch::aarch64::*;

use super::super::giris::{load_i32x4, store_i32x4};
use super::{
    ADST, DCT, FLIP, IDEN, IDEN4, IDEN16, KATSAYI, KATSAYI64, T4X4, T4X8, T4X16, T8X4, T8X8, T8X16,
    T8X32, T16X8, T16X16, T16X32, T16X64, T32X8, T32X16, T32X32, T32X64, T64X16, T64X32, T64X64,
    dct64_tek_f, devrik4x4h, devrik4x8h, devrik8x8h, h4, h8, katsayi, sifir, yer,
};
use crate::dsp::arm::mem::{
    chunk, chunk_mut, load_i16x8, load_u8x8, load_u8x16, store_u8x8, store_u8x16,
};

/// `.4s` bağlamında ifade (`use s4::*`).
macro_rules! s4 {
    ($e:expr) => {{
        #[allow(unused_imports)]
        use s4::*;
        $e
    }};
}

/// `.4s` (4 şerit `int32`) işlemleri: dav1d `itx16.S` ilk geçiş.
mod s4 {
    use core::arch::aarch64::*;
    pub(super) type V = int32x4_t;

    #[target_feature(enable = "neon")]
    #[inline]
    pub(super) fn qadd(a: V, b: V) -> V {
        vqaddq_s32(a, b)
    }
    #[target_feature(enable = "neon")]
    #[inline]
    pub(super) fn qsub(a: V, b: V) -> V {
        vqsubq_s32(a, b)
    }
    #[target_feature(enable = "neon")]
    #[inline]
    pub(super) fn qneg(a: V) -> V {
        vqnegq_s32(a)
    }
    #[target_feature(enable = "neon")]
    #[inline]
    pub(super) fn qshl1(a: V) -> V {
        vqshlq_n_s32::<1>(a)
    }
    /// `sqrdmulh v.4s, c·2^16` (`c` = `.8h` düzenindeki çarpan).
    #[target_feature(enable = "neon")]
    #[inline]
    pub(super) fn rdmulh(a: V, c: i16) -> V {
        vqrdmulhq_n_s32(a, i32::from(c) << 16)
    }

    /// Satır kırpması (`row_clip_min/max` = `[−2^17, 2^17 − 1]`, `smin` sonra `smax`).
    #[target_feature(enable = "neon")]
    #[inline]
    pub(super) fn kirp<const N: usize>(r: [V; N]) -> [V; N] {
        let (ust, alt) = (vdupq_n_s32(0x1_ffff), vdupq_n_s32(-0x2_0000));
        r.map(|x| vmaxq_s32(vminq_s32(x, ust), alt))
    }

    /// `KATSAYI` yazmacının `L`. şeridi, `int32` yazmaç çiftinden (`k.0` = şerit 0–3,
    /// `k.1` = 4–7): `mul v.4s, a.4s, k.s[L % 4]`.
    #[target_feature(enable = "neon")]
    #[inline]
    fn carp<const L: i32>(a: V, k: int32x4x2_t) -> V {
        match L {
            0 => vmulq_laneq_s32::<0>(a, k.0),
            1 => vmulq_laneq_s32::<1>(a, k.0),
            2 => vmulq_laneq_s32::<2>(a, k.0),
            3 => vmulq_laneq_s32::<3>(a, k.0),
            4 => vmulq_laneq_s32::<0>(a, k.1),
            5 => vmulq_laneq_s32::<1>(a, k.1),
            6 => vmulq_laneq_s32::<2>(a, k.1),
            _ => vmulq_laneq_s32::<3>(a, k.1),
        }
    }

    /// `mul_mla` + `srshr #12`: `(a·ca + b·cb + 2048) >> 12`, 32 bit sarmalı çarpım.
    #[target_feature(enable = "neon")]
    #[inline]
    pub(super) fn mlq<const LA: i32, const LB: i32>(
        a: V,
        ka: int32x4x2_t,
        b: V,
        kb: int32x4x2_t,
    ) -> V {
        vrshrq_n_s32::<12>(vaddq_s32(carp::<LA>(a, ka), carp::<LB>(b, kb)))
    }
    /// `mul_mls` + `srshr #12`: `(a·ca − b·cb + 2048) >> 12`.
    #[target_feature(enable = "neon")]
    #[inline]
    pub(super) fn mlsq<const LA: i32, const LB: i32>(
        a: V,
        ka: int32x4x2_t,
        b: V,
        kb: int32x4x2_t,
    ) -> V {
        vrshrq_n_s32::<12>(vsubq_s32(carp::<LA>(a, ka), carp::<LB>(b, kb)))
    }

    /// `iadst_4x4` (`itx16.S`): 32 bit sarmalı `mul` / `mla` / `mls` / `add`, `srshr #12`.
    #[target_feature(enable = "neon")]
    #[inline]
    pub(super) fn iadst4<const TERS: bool>(r: [V; 4]) -> [V; 4] {
        let [a, b, c, d] = r;
        let v3 = vaddq_s32(vsubq_s32(a, c), d);
        let v4 = vmlaq_n_s32(vmlaq_n_s32(vmulq_n_s32(a, 1321), c, 3803), d, 2482);
        let v7 = vmulq_n_s32(b, 3344);
        let v5 = vmlsq_n_s32(vmlsq_n_s32(vmulq_n_s32(a, 2482), c, 1321), d, 3803);
        let o3 = vsubq_s32(vaddq_s32(v4, v5), v7);
        let o2 = vmulq_n_s32(v3, 3344);
        let o0 = vaddq_s32(v4, v7);
        let o1 = vaddq_s32(v5, v7);
        let o = [o0, o1, o2, o3].map(|x| vrshrq_n_s32::<12>(x));
        if TERS { [o[3], o[2], o[1], o[0]] } else { o }
    }
}

/// [`KATSAYI`] `i32` olarak (`.4s` şerit çarpımları için önceden genişletilmiş).
const K32: [i32; 40] = {
    let mut t = [0i32; 40];
    let mut i = 0;
    while i < 40 {
        t[i] = KATSAYI[i] as i32;
        i += 1;
    }
    t
};

/// `.4s` kelebek katsayıları: [`super::KATSAYI`]'nin `int32` kopyası, yazmaç başına bir çift
/// (dav1d `idct_coeffs` `.int` tabloları). `black_box`: LLVM sabitleri `dup` + çarpmaya
/// katlamasın; çarpmalar şerit indeksli kalır.
#[target_feature(enable = "neon")]
#[inline]
fn katsayi32(gerek: bool) -> [int32x4x2_t; 5] {
    if !gerek {
        // Satır özdeşliği: kelebek yok, yükleme de yok.
        return [int32x4x2_t(vdupq_n_s32(0), vdupq_n_s32(0)); 5];
    }
    core::hint::black_box([0, 1, 2, 3, 4].map(|i| {
        int32x4x2_t(
            load_i32x4(chunk(&K32, 8 * i)),
            load_i32x4(chunk(&K32, 8 * i + 4)),
        )
    }))
}

/// `coeff[o .. o + 4]` → `.4s` (`ld1 .4s`).
#[target_feature(enable = "neon")]
#[inline]
fn oku4s(coeff: &[i32], o: usize) -> int32x4_t {
    load_i32x4(chunk(coeff, o))
}

/// `coeff[o .. o + 4] = 0` (`st1 {v_zero}`).
#[target_feature(enable = "neon")]
#[inline]
fn sil4(coeff: &mut [i32], o: usize, z: int32x4_t) {
    store_i32x4(chunk_mut(coeff, o), z);
}

/// Küçük bloklar (4 / 8 noktalı) için [`katsayi32`]: yalnız ilk `N` yazmaç çifti yüklenir
/// ([`bb`]; 4 noktalı sabitler ilk çiftte, `iadst8` ikinci çifte uzanır); kalan girişler ilk
/// çifttir ve kullanılmaz. Beş çiftin yığından geçmesi 4x4'ün kendisinden uzun sürer.
#[target_feature(enable = "neon")]
#[inline]
fn katsayi32n<const N: usize>(gerek: bool) -> [int32x4x2_t; 5] {
    if !gerek {
        return [int32x4x2_t(vdupq_n_s32(0), vdupq_n_s32(0)); 5];
    }
    let y: [int32x4x2_t; N] = bb(core::array::from_fn(|i| {
        int32x4x2_t(
            load_i32x4(chunk(&K32, 8 * i)),
            load_i32x4(chunk(&K32, 8 * i + 4)),
        )
    }));
    core::array::from_fn(|i| y[if i < N { i } else { 0 }])
}

/// `N ≥ 2` (8 noktalı) ise `black_box`; tek yazmaçta (4 noktalı) LLVM'in kurduğu sabitler
/// yığın gidiş-dönüşünden ucuzdur.
#[inline(always)]
fn bb<T, const N: usize>(y: [T; N]) -> [T; N] {
    if N >= 2 { core::hint::black_box(y) } else { y }
}

/// [`katsayi32n`]'in `.8h` karşılığı (ikinci geçiş).
#[target_feature(enable = "neon")]
#[inline]
fn katsayin<const N: usize>(gerek: bool) -> [int16x8_t; 5] {
    if !gerek {
        return [vdupq_n_s16(0); 5];
    }
    let y: [int16x8_t; N] = bb(core::array::from_fn(|i| load_i16x8(chunk(&KATSAYI, 8 * i))));
    core::array::from_fn(|i| y[if i < N { i } else { 0 }])
}

/// `scale_input .4s, 2896·8·2^16` (`rect2`).
#[target_feature(enable = "neon")]
#[inline]
fn olcek(x: int32x4_t) -> int32x4_t {
    vqrdmulhq_n_s32(x, (2896 * 8) << 16)
}

/// `sqrshrn` / `sqrshrn2 #S`: `v[i]` | `v[i + 4]` çiftleri, sonra `transpose_4x8h`
/// (4 satır × 8 sütun; `v[x]` şeridi `y`).
#[target_feature(enable = "neon")]
#[inline]
fn daralt_devrik<const S: i32>(v: [int32x4_t; 8]) -> [int16x8_t; 4] {
    devrik4x8h([0, 1, 2, 3].map(|i| vqrshrn_high_n_s32::<S>(vqrshrn_n_s32::<S>(v[i]), v[i + 4])))
}

/// `sqxtn` / `sqxtn2` (kaydırmasız daraltma, `shift = 0`): `v[i]` | `v[i + 4]` çiftleri, sonra
/// `transpose_4x8h` (`transpose_4x4h` ×2 + `ins` ile aynı yerleşim).
#[target_feature(enable = "neon")]
#[inline]
fn daralt0_devrik(v: [int32x4_t; 8]) -> [int16x8_t; 4] {
    devrik4x8h([0, 1, 2, 3].map(|i| vqmovn_high_s32(vqmovn_s32(v[i]), v[i + 4])))
}

/// `load_add_store` (10 bpc): `x0` piksel sütunundan 8 piksel × `v.len()` satır; `v`'ye
/// `srshr #4` uygulanmış. `usqadd` + `smin 0x3ff` (önce okuma, sonra yazma).
macro_rules! ekle8w {
    ($dst:expr, $ds:expr, $x0:expr, $y0:expr; $v:expr) => {{
        let (dst, ds, x0, y0): (&mut [u8], usize, usize, usize) = ($dst, $ds, $x0, $y0);
        let v = $v;
        let mut p = v.map(|_| vdupq_n_u16(0));
        for (y, py) in p.iter_mut().enumerate() {
            *py = vreinterpretq_u16_u8(load_u8x16(chunk(dst, (y0 + y) * ds + 2 * x0)));
        }
        let m = vdupq_n_s16(0x3ff);
        for y in 0..v.len() {
            let q = vminq_s16(vreinterpretq_s16_u16(vsqaddq_u16(p[y], v[y])), m);
            store_u8x16(
                chunk_mut(dst, (y0 + y) * ds + 2 * x0),
                vreinterpretq_u8_s16(q),
            );
        }
    }};
}

/// `load_add_store4` (10 bpc): 4 piksel genişlikte `2·N` satır; `v[i]` = satır `2i` | `2i + 1`
/// (`srshr` uygulanmış).
macro_rules! ekle4w {
    ($dst:expr, $ds:expr, $v:expr $(,)?) => {{
        let (dst, ds): (&mut [u8], usize) = ($dst, $ds);
        let v = $v;
        let mut p = v.map(|_| vdupq_n_u16(0));
        for (i, pi) in p.iter_mut().enumerate() {
            let a = load_u8x8(chunk(dst, 2 * i * ds));
            let b = load_u8x8(chunk(dst, (2 * i + 1) * ds));
            *pi = vreinterpretq_u16_u8(vcombine_u8(a, b));
        }
        let m = vdupq_n_s16(0x3ff);
        for i in 0..v.len() {
            let q =
                vreinterpretq_u8_s16(vminq_s16(vreinterpretq_s16_u16(vsqaddq_u16(p[i], v[i])), m));
            store_u8x8(chunk_mut(dst, 2 * i * ds), vget_low_u8(q));
            store_u8x8(chunk_mut(dst, (2 * i + 1) * ds), vget_high_u8(q));
        }
    }};
}

/// `(TX, TP)` yuvasının 4 satırlık grup eşikleri (`eob_16x16` / `eob_8x16` / `eob_4x16` ve
/// `_identity` varyantları; 16x8 yalnız ilki): `g ≥ 1`. grup `eob ≥ esik[g − 1]` ise okunur.
const fn esikler(tx: usize, tp: usize) -> [usize; 3] {
    // 10 / 12 / 14 = identity_* (`identity1`: satır özdeş); 11 / 13 / 15 = *_identity.
    match (tx, tp) {
        (T16X16, 10..=15) => [4, 8, 12],
        (T16X16, _) => [10, 36, 78],
        (T8X16 | T16X8, 10 | 12 | 14) => [4, 64, 96],
        (T8X16 | T16X8, 11 | 13 | 15) => [4, 8, 12],
        (T8X16 | T16X8, _) => [10, 43, 75],
        (T4X16, 10 | 12 | 14) => [16, 32, 48],
        (T4X16, 11 | 13 | 15) => [4, 8, 12],
        (T4X16, _) => [13, 29, 45],
        // `def_fn_8x8` / `def_fns_48` `eob_half` (yalnız ikinci 4 satırlık grup).
        (T8X8, 10..=15) => [4, 0, 0],
        (T8X8, _) => [10, 0, 0],
        (T4X8, 10 | 12 | 14) => [16, 0, 0],
        (T4X8, 11 | 13 | 15) => [4, 0, 0],
        (T4X8, _) => [13, 0, 0],
        _ => [0, 0, 0],
    }
}

/// 16 sütunlu satır grubu (`inv_txfm_horz_16x4` / 16x8'in yarısı): `coeff[x·sh + y0 …]` okunur
/// ve sıfırlanır, (`OLCEK` ise `rect2`), `.4s` 16 noktalı dönüşüm, `sqrshrn #S` + devrik:
/// `[sütun 0–7, sütun 8–15]` × 4 satır.
#[target_feature(enable = "neon")]
#[inline]
fn satir16<const Y: u8, const S: i32, const OLCEK: bool>(
    kt: [int32x4x2_t; 5],
    coeff: &mut [i32],
    sh: usize,
    y0: usize,
    z: int32x4_t,
) -> [[int16x8_t; 4]; 2] {
    let v: [int32x4_t; 16] = acik16!(|x: usize| oku4s(coeff, x * sh + y0));
    for x in 0..16 {
        sil4(coeff, x * sh + y0, z);
    }
    let v = if OLCEK { v.map(|x| olcek(x)) } else { v };
    let v = s4!(tx16!(kt, Y, v));
    [
        daralt_devrik::<S>([v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7]]),
        daralt_devrik::<S>([v[8], v[9], v[10], v[11], v[12], v[13], v[14], v[15]]),
    ]
}

/// 8 sütunlu satır grubu (8x16): `rect2`, `.4s` 8 noktalı dönüşüm, `sqrshrn #1` + devrik.
#[target_feature(enable = "neon")]
#[inline]
fn satir8<const Y: u8>(
    kt: [int32x4x2_t; 5],
    coeff: &mut [i32],
    y0: usize,
    z: int32x4_t,
) -> [int16x8_t; 4] {
    let v: [int32x4_t; 8] = [0, 1, 2, 3, 4, 5, 6, 7].map(|x| olcek(oku4s(coeff, x * 16 + y0)));
    for x in 0..8 {
        sil4(coeff, x * 16 + y0, z);
    }
    let v = s4!(tx8!(kt, Y, v));
    daralt_devrik::<1>(v)
}

/// 4 sütunlu satır grubu (4x16): `.4s` 4 noktalı dönüşüm, `sqrshrn #1`, `transpose_4x4h`.
#[target_feature(enable = "neon")]
#[inline]
fn satir4<const Y: u8>(
    kt: [int32x4x2_t; 5],
    coeff: &mut [i32],
    y0: usize,
    z: int32x4_t,
) -> [int16x4_t; 4] {
    let v: [int32x4_t; 4] = [0, 1, 2, 3].map(|x| oku4s(coeff, x * 16 + y0));
    for x in 0..4 {
        sil4(coeff, x * 16 + y0, z);
    }
    let v = s4!(tx4!(kt, Y, v));
    devrik4x4h(v.map(|x| vqrshrn_n_s32::<1>(x)))
}

/// `inv_txfm_add_16x16_neon` (10 bpc): dört 4 satırlık grupta yatay geçiş + `sqrshrn #2`
/// (eşik altı gruplar sıfır), iki 8 sütunluk grupta `.8h` dikey 16 noktalı geçiş.
#[target_feature(enable = "neon")]
#[inline]
fn itx16x16<const Y: u8, const D: u8>(
    dst: &mut [u8],
    ds: usize,
    coeff: &mut [i32],
    esik: [usize; 3],
    eob: usize,
) {
    let (kt, k32) = (katsayi(D != IDEN), katsayi32(Y != IDEN));
    let z = sifir();
    let gr: [[[int16x8_t; 4]; 2]; 4] = core::array::from_fn(|g| {
        if g > 0 && eob < esik[g - 1] {
            for x in 0..16 {
                sil4(coeff, x * 16 + 4 * g, z);
            }
            return [[vdupq_n_s16(0); 4]; 2];
        }
        satir16::<Y, 2, false>(k32, coeff, 16, 4 * g, z)
    });
    let sutun = |c: usize| -> [int16x8_t; 16] { acik16!(|y: usize| gr[y / 4][c][y % 4]) };
    for c in 0..2 {
        let v = h8!(tx16!(kt, D, sutun(c)));
        ekle8w!(&mut *dst, ds, 8 * c, 0; acik16!(|i: usize| vrshrq_n_s16::<4>(v[i])));
    }
}

/// `inv_txfm_add_16x8_neon` (10 bpc): iki 4 satırlık grupta `rect2` + yatay 16 noktalı geçiş +
/// `sqrshrn #1` (`eob < esik[0]` ise ikinci grup sıfır), iki 8×8 blokta dikey 8 noktalı geçiş.
#[target_feature(enable = "neon")]
#[inline]
fn itx16x8<const Y: u8, const D: u8>(
    dst: &mut [u8],
    ds: usize,
    coeff: &mut [i32],
    esik: [usize; 3],
    eob: usize,
) {
    let (kt, k32) = (katsayi(D != IDEN), katsayi32(Y != IDEN));
    let z = sifir();
    let ust = if eob < esik[0] {
        for x in 0..16 {
            sil4(coeff, x * 8 + 4, z);
        }
        [[vdupq_n_s16(0); 4]; 2]
    } else {
        satir16::<Y, 1, true>(k32, coeff, 8, 4, z)
    };
    let alt = satir16::<Y, 1, true>(k32, coeff, 8, 0, z);
    for c in 0..2 {
        let (a, b) = (alt[c], ust[c]);
        let v = h8!(tx8!(
            kt,
            D,
            [a[0], a[1], a[2], a[3], b[0], b[1], b[2], b[3]]
        ));
        ekle8w!(&mut *dst, ds, 8 * c, 0; v.map(|x| vrshrq_n_s16::<4>(x)));
    }
}

/// `inv_txfm_add_8x16_neon` (10 bpc): dört 4 satırlık grupta `rect2` + yatay 8 noktalı geçiş +
/// `sqrshrn #1` (eşik altı gruplar sıfır), `.8h` dikey 16 noktalı geçiş.
#[target_feature(enable = "neon")]
#[inline]
fn itx8x16<const Y: u8, const D: u8>(
    dst: &mut [u8],
    ds: usize,
    coeff: &mut [i32],
    esik: [usize; 3],
    eob: usize,
) {
    let (kt, k32) = (katsayi(D != IDEN), katsayi32(Y != IDEN));
    let z = sifir();
    let gr: [[int16x8_t; 4]; 4] = core::array::from_fn(|g| {
        if g > 0 && eob < esik[g - 1] {
            for x in 0..8 {
                sil4(coeff, x * 16 + 4 * g, z);
            }
            return [vdupq_n_s16(0); 4];
        }
        satir8::<Y>(k32, coeff, 4 * g, z)
    });
    let v = h8!(tx16!(kt, D, acik16!(|y: usize| gr[y / 4][y % 4])));
    ekle8w!(dst, ds, 0, 0; acik16!(|i: usize| vrshrq_n_s16::<4>(v[i])));
}

/// `inv_txfm_add_16x4_neon` (10 bpc): `.4s` yatay 16 noktalı geçiş + `sqrshrn #1`, iki 8
/// sütunluk blokta `.8h` dikey 4 noktalı geçiş.
#[target_feature(enable = "neon")]
#[inline]
fn itx16x4<const Y: u8, const D: u8>(dst: &mut [u8], ds: usize, coeff: &mut [i32]) {
    let (kt, k32) = (katsayi(D != IDEN), katsayi32(Y != IDEN));
    let z = sifir();
    let ab = satir16::<Y, 1, false>(k32, coeff, 4, 0, z);
    for (c, blok) in ab.into_iter().enumerate() {
        let v = h8!(tx4!(kt, D, blok));
        ekle8w!(&mut *dst, ds, 8 * c, 0; v.map(|x| vrshrq_n_s16::<4>(x)));
    }
}

/// `inv_txfm_add_4x16_neon` (10 bpc): dört 4 satırlık grupta `.4s` yatay 4 noktalı geçiş +
/// `sqrshrn #1` (eşik altı gruplar sıfır), `.4h` dikey 16 noktalı geçiş.
#[target_feature(enable = "neon")]
#[inline]
fn itx4x16<const Y: u8, const D: u8>(
    dst: &mut [u8],
    ds: usize,
    coeff: &mut [i32],
    esik: [usize; 3],
    eob: usize,
) {
    let (kt, k32) = (katsayi(D != IDEN), katsayi32(Y != IDEN));
    let z = sifir();
    let gr: [[int16x4_t; 4]; 4] = core::array::from_fn(|g| {
        if g > 0 && eob < esik[g - 1] {
            for x in 0..4 {
                sil4(coeff, x * 16 + 4 * g, z);
            }
            return [vdup_n_s16(0); 4];
        }
        satir4::<Y>(k32, coeff, 4 * g, z)
    });
    let v = h4!(tx16!(kt, D, acik16!(|y: usize| gr[y / 4][y % 4])));
    let r = |i: usize| vrshrq_n_s16::<4>(vcombine_s16(v[2 * i], v[2 * i + 1]));
    ekle4w!(dst, ds, [r(0), r(1), r(2), r(3), r(4), r(5), r(6), r(7)]);
}

/// `inv_txfm_add_8x8_neon` (10 bpc): iki 4 satırlık grupta yatay 8 noktalı geçiş + `sqrshrn #1`
/// (`eob < eob_half` ise ikinci grup sıfır), `.8h` dikey 8 noktalı geçiş.
#[target_feature(enable = "neon")]
#[inline]
fn itx8x8<const Y: u8, const D: u8>(
    dst: &mut [u8],
    ds: usize,
    coeff: &mut [i32],
    esik: [usize; 3],
    eob: usize,
) {
    let (kt, k32) = (katsayin::<2>(D != IDEN), katsayi32n::<2>(Y != IDEN));
    let z = vdupq_n_s32(0);
    let grup = |coeff: &mut [i32], g: usize| -> [int16x8_t; 4] {
        let v: [int32x4_t; 8] = [0, 1, 2, 3, 4, 5, 6, 7].map(|x| oku4s(coeff, x * 8 + 4 * g));
        for x in 0..8 {
            sil4(coeff, x * 8 + 4 * g, z);
        }
        daralt_devrik::<1>(s4!(tx8!(k32, Y, v)))
    };
    let ust = if eob < esik[0] {
        for x in 0..8 {
            sil4(coeff, x * 8 + 4, z);
        }
        [vdupq_n_s16(0); 4]
    } else {
        grup(&mut *coeff, 1)
    };
    let alt = grup(&mut *coeff, 0);
    let v = h8!(tx8!(
        kt,
        D,
        [
            alt[0], alt[1], alt[2], alt[3], ust[0], ust[1], ust[2], ust[3]
        ]
    ));
    ekle8w!(dst, ds, 0, 0; v.map(|x| vrshrq_n_s16::<4>(x)));
}

/// `inv_txfm_add_8x4_neon` (10 bpc): `rect2` + yatay 8 noktalı geçiş + `sqxtn`, `.8h` dikey 4
/// noktalı geçiş.
#[target_feature(enable = "neon")]
#[inline]
fn itx8x4<const Y: u8, const D: u8>(dst: &mut [u8], ds: usize, coeff: &mut [i32]) {
    let (kt, k32) = (katsayin::<1>(D != IDEN), katsayi32n::<2>(Y != IDEN));
    let z = vdupq_n_s32(0);
    let v: [int32x4_t; 8] = [0, 1, 2, 3, 4, 5, 6, 7].map(|x| olcek(oku4s(coeff, x * 4)));
    for x in 0..8 {
        sil4(coeff, x * 4, z);
    }
    let r = daralt0_devrik(s4!(tx8!(k32, Y, v)));
    let v = h8!(tx4!(kt, D, r));
    ekle8w!(dst, ds, 0, 0; v.map(|x| vrshrq_n_s16::<4>(x)));
}

/// `inv_txfm_add_4x8_neon` (10 bpc): iki 4 satırlık grupta `rect2` + yatay 4 noktalı geçiş +
/// `sqxtn` (`eob < eob_half` ise ikinci grup sıfır), `.4h` dikey 8 noktalı geçiş.
#[target_feature(enable = "neon")]
#[inline]
fn itx4x8<const Y: u8, const D: u8>(
    dst: &mut [u8],
    ds: usize,
    coeff: &mut [i32],
    esik: [usize; 3],
    eob: usize,
) {
    let (kt, k32) = (katsayin::<2>(D != IDEN), katsayi32n::<1>(Y != IDEN));
    let z = vdupq_n_s32(0);
    let grup = |coeff: &mut [i32], g: usize| -> [int16x4_t; 4] {
        let v: [int32x4_t; 4] = [0, 1, 2, 3].map(|x| olcek(oku4s(coeff, x * 8 + 4 * g)));
        for x in 0..4 {
            sil4(coeff, x * 8 + 4 * g, z);
        }
        devrik4x4h(s4!(tx4!(k32, Y, v)).map(|x| vqmovn_s32(x)))
    };
    let ust = if eob < esik[0] {
        for x in 0..4 {
            sil4(coeff, x * 8 + 4, z);
        }
        [vdup_n_s16(0); 4]
    } else {
        grup(&mut *coeff, 1)
    };
    let alt = grup(&mut *coeff, 0);
    let v = h4!(tx8!(
        kt,
        D,
        [
            alt[0], alt[1], alt[2], alt[3], ust[0], ust[1], ust[2], ust[3]
        ]
    ));
    let r = |i: usize| vrshrq_n_s16::<4>(vcombine_s16(v[2 * i], v[2 * i + 1]));
    ekle4w!(dst, ds, [r(0), r(1), r(2), r(3)]);
}

/// `inv_txfm_add_4x4_neon` (10 bpc): yatay 4 noktalı `.4s` geçiş (kırpmasız) + `sqxtn`,
/// `transpose_4x4h`, `.4h` dikey 4 noktalı geçiş, `srshr #4`.
#[target_feature(enable = "neon")]
#[inline]
fn itx4x4<const Y: u8, const D: u8>(dst: &mut [u8], ds: usize, coeff: &mut [i32]) {
    let (kt, k32) = (katsayin::<1>(D != IDEN), katsayi32n::<1>(Y != IDEN));
    let z = vdupq_n_s32(0);
    let v: [int32x4_t; 4] = [0, 1, 2, 3].map(|x| oku4s(coeff, x * 4));
    for x in 0..4 {
        sil4(coeff, x * 4, z);
    }
    let r = devrik4x4h(s4!(tx4!(k32, Y, v)).map(|x| vqmovn_s32(x)));
    let v = h4!(tx4!(kt, D, r));
    let r = |i: usize| vrshrq_n_s16::<4>(vcombine_s16(v[2 * i], v[2 * i + 1]));
    ekle4w!(dst, ds, [r(0), r(1)]);
}

/// 32 sütunlu satır grubu (`inv_txfm_horz{,_scale}_dct_32x4`): `coeff[x·sh + y0 …]` 4 satır
/// okunur ve sıfırlanır, (`OLCEK` ise `rect2`), `.4s` 32 noktalı DCT (çift yarı `idct16` +
/// kırpma, tek yarı `inv_dct32_odd_4s` üç kırpmayla), `sqadd` / `sqsub` + `sqrshrn #S` + devrik:
/// 4 × [8 sütun] × 4 satır.
#[target_feature(enable = "neon")]
#[inline]
fn satir32<const S: i32, const OLCEK: bool, const SH: usize>(
    kt: [int32x4x2_t; 5],
    coeff: &mut [i32],
    y0: usize,
    z: int32x4_t,
) -> [[int16x8_t; 4]; 4] {
    // Tek sınır denetimi: alt dilimin boyu sabit, `x·SH + 4 ≤ 31·SH + 4` derleme anında bilinir.
    let coeff = &mut coeff[y0..y0 + 31 * SH + 4];
    let v: [int32x4_t; 32] = acik32!(|x: usize| oku4s(coeff, x * SH));
    for x in 0..32 {
        sil4(coeff, x * SH, z);
    }
    let v = if OLCEK {
        acik32!(|x: usize| olcek(v[x]))
    } else {
        v
    };
    let v = s4!(idct32!(kt, v));
    [0, 1, 2, 3].map(|c| daralt_devrik::<S>(core::array::from_fn(|i| v[8 * c + i])))
}

/// `inv_txfm_add_vert_dct_8x32_neon` (10 bpc): `x0` sütunundan 8 sütun, `.8h` dikey 32 noktalı
/// DCT; çıktı 4'er satırlık çiftler (`j`, `31 − j`) hâlinde `srshr #4` + `usqadd` + `smin`.
#[target_feature(enable = "neon")]
#[inline]
fn dikey32(
    kt: [int16x8_t; 5],
    dst: &mut [u8],
    ds: usize,
    x0: usize,
    r: impl Fn(usize) -> int16x8_t,
) {
    // Çift yarı önce yüklenip dönüştürülür, tek yarının girişleri ancak sonra okunur (dav1d
    // `inv_txfm_add_vert_dct_8x32` sırası): 32 giriş aynı anda canlı tutulmaz.
    h8!({
        let e = idct16!(kt, acik16!(|i: usize| r(2 * i)));
        let t = dct32_odd!(kt, acik16!(|i: usize| r(2 * i + 1)));
        for q in 0..4 {
            let a = [0, 1, 2, 3].map(|i| vrshrq_n_s16::<4>(qadd(e[4 * q + i], t[15 - 4 * q - i])));
            ekle8w!(&mut *dst, ds, x0, 4 * q; a);
            let b =
                [0, 1, 2, 3].map(|i| vrshrq_n_s16::<4>(qsub(e[4 * q + 3 - i], t[12 - 4 * q + i])));
            ekle8w!(&mut *dst, ds, x0, 28 - 4 * q; b);
        }
    })
}

/// `eob_32x32` / `eob_16x32` / `eob_8x32` (4 satırlık gruplar; son eleman `w·h` atılır): `g`.
/// grup (`g ≥ 1`) ancak `eob ≥ esik[g − 1]` ise okunur.
const fn esik32(tx: usize) -> [usize; 7] {
    match tx {
        T32X32 => [10, 36, 78, 136, 210, 300, 406],
        T16X32 | T32X16 => [10, 36, 78, 151, 215, 279, 343],
        _ => [10, 43, 75, 107, 139, 171, 203],
    }
}

/// `inv_txfm_add_dct_dct_32x32_16bpc_neon`: sekiz 4 satırlık grupta yatay 32 noktalı DCT +
/// `sqrshrn #2` (`eob_32x32`; atlanan gruplar sıfırlanır), dört 8 sütunluk grupta dikey 32.
#[target_feature(enable = "neon")]
#[inline]
fn dct32x32(dst: &mut [u8], ds: usize, coeff: &mut [i32], eob: usize) {
    let (kt, k32) = (katsayi(true), katsayi32(true));
    let z = sifir();
    let esik = esik32(T32X32);
    // Atlanan gruplar sıfır kalır (dav1d geçici tamponu sıfırla doldurur); yerinde kurulur.
    let mut gr: [[[int16x8_t; 4]; 4]; 8] = [[[vdupq_n_s16(0); 4]; 4]; 8];
    for (g, gg) in gr.iter_mut().enumerate() {
        if g > 0 && eob < esik[g - 1] {
            for x in 0..32 {
                sil4(coeff, x * 32 + 4 * g, z);
            }
            continue;
        }
        *gg = satir32::<2, false, 32>(k32, coeff, 4 * g, z);
    }
    let al = |c: usize, y: usize| gr[y / 4][c][y % 4];
    for c in 0..4 {
        dikey32(kt, &mut *dst, ds, 8 * c, |y: usize| al(c, y));
    }
}

/// `inv_txfm_add_dct_dct_16x32_16bpc_neon`: sekiz 4 satırlık grupta `rect2` + yatay 16 noktalı
/// DCT + `sqrshrn #1` (`eob_16x32`), iki 8 sütunluk grupta dikey 32.
#[target_feature(enable = "neon")]
#[inline]
fn dct16x32(dst: &mut [u8], ds: usize, coeff: &mut [i32], eob: usize) {
    let (kt, k32) = (katsayi(true), katsayi32(true));
    let z = sifir();
    let esik = esik32(T16X32);
    // Atlanan gruplar sıfır kalır (dav1d geçici tamponu sıfırla doldurur); yerinde kurulur.
    let mut gr: [[[int16x8_t; 4]; 2]; 8] = [[[vdupq_n_s16(0); 4]; 2]; 8];
    for (g, gg) in gr.iter_mut().enumerate() {
        if g > 0 && eob < esik[g - 1] {
            for x in 0..16 {
                sil4(coeff, x * 32 + 4 * g, z);
            }
            continue;
        }
        *gg = satir16::<DCT, 1, true>(k32, coeff, 32, 4 * g, z);
    }
    let al = |c: usize, y: usize| gr[y / 4][c][y % 4];
    for c in 0..2 {
        dikey32(kt, &mut *dst, ds, 8 * c, |y: usize| al(c, y));
    }
}

/// `inv_txfm_add_dct_dct_32x16_16bpc_neon`: dört 4 satırlık grupta `rect2` + yatay 32 noktalı
/// DCT + `sqrshrn #1` (`eob_16x32` ilk üç), dört 8 sütunluk grupta dikey 16 noktalı DCT.
#[target_feature(enable = "neon")]
#[inline]
fn dct32x16(dst: &mut [u8], ds: usize, coeff: &mut [i32], eob: usize) {
    let (kt, k32) = (katsayi(true), katsayi32(true));
    let z = sifir();
    let esik = esik32(T32X16);
    // Dört grupta `from_fn` yerinde kurulumdan hızlı ölçüldü (32x32 / 16x32 / 8x32 tersine).
    let gr: [[[int16x8_t; 4]; 4]; 4] = core::array::from_fn(|g| {
        if g > 0 && eob < esik[g - 1] {
            for x in 0..32 {
                sil4(coeff, x * 16 + 4 * g, z);
            }
            return [[vdupq_n_s16(0); 4]; 4];
        }
        satir32::<1, true, 16>(k32, coeff, 4 * g, z)
    });
    let sutun = |c: usize| -> [int16x8_t; 16] { acik16!(|y: usize| gr[y / 4][c][y % 4]) };
    for c in 0..4 {
        let v = h8!(tx16!(kt, DCT, sutun(c)));
        ekle8w!(&mut *dst, ds, 8 * c, 0; acik16!(|i: usize| vrshrq_n_s16::<4>(v[i])));
    }
}

/// `inv_txfm_add_dct_dct_8x32_16bpc_neon`: sekiz 4 satırlık grupta `.4s` yatay 8 noktalı DCT +
/// `sqrshrn #2` (`eob_8x32`), dikey 32.
#[target_feature(enable = "neon")]
#[inline]
fn dct8x32(dst: &mut [u8], ds: usize, coeff: &mut [i32], eob: usize) {
    let (kt, k32) = (katsayi(true), katsayi32(true));
    let z = sifir();
    let esik = esik32(T8X32);
    // Atlanan gruplar sıfır kalır (dav1d geçici tamponu sıfırla doldurur); yerinde kurulur.
    let mut gr: [[int16x8_t; 4]; 8] = [[vdupq_n_s16(0); 4]; 8];
    for (g, gg) in gr.iter_mut().enumerate() {
        if g > 0 && eob < esik[g - 1] {
            for x in 0..8 {
                sil4(coeff, x * 32 + 4 * g, z);
            }
            continue;
        }
        let v: [int32x4_t; 8] = [0, 1, 2, 3, 4, 5, 6, 7].map(|x| oku4s(coeff, x * 32 + 4 * g));
        for x in 0..8 {
            sil4(coeff, x * 32 + 4 * g, z);
        }
        *gg = daralt_devrik::<2>(s4!(tx8!(k32, DCT, v)));
    }
    dikey32(kt, dst, ds, 0, |y: usize| gr[y / 4][y % 4]);
}

/// `inv_txfm_add_dct_dct_32x8_16bpc_neon`: iki 4 satırlık grupta yatay 32 noktalı DCT +
/// `sqrshrn #2` (`eob < 10` ise ikinci grup sıfır), dört 8×8 blokta dikey 8 noktalı DCT.
#[target_feature(enable = "neon")]
#[inline]
fn dct32x8(dst: &mut [u8], ds: usize, coeff: &mut [i32], eob: usize) {
    let (kt, k32) = (katsayi(true), katsayi32(true));
    let z = sifir();
    let ust = if eob < 10 {
        for x in 0..32 {
            sil4(coeff, x * 8 + 4, z);
        }
        [[vdupq_n_s16(0); 4]; 4]
    } else {
        satir32::<2, false, 8>(k32, coeff, 4, z)
    };
    let alt = satir32::<2, false, 8>(k32, coeff, 0, z);
    for c in 0..4 {
        let (a, u) = (alt[c], ust[c]);
        let v = h8!(tx8!(
            kt,
            DCT,
            [a[0], a[1], a[2], a[3], u[0], u[1], u[2], u[3]]
        ));
        ekle8w!(&mut *dst, ds, 8 * c, 0; v.map(|x| vrshrq_n_s16::<4>(x)));
    }
}

/// 32'lik ailede `IDTX` (`inv_txfm_add_identity_identity_{32x32,16x32,32x16,8x32,32x8}_16bpc`):
/// 8×8 bloklar, `(r, c)` bloğu `max(r, c) = 0` ya da `eob ≥ esik[2·max(r, c) − 1]` ise işlenir
/// (dav1d iç / dış döngü eşikleri, tek indisli girişler). Blok `.4s`: 32×32 `sqxtn`, `srshr #2`;
/// 16×32 `rect2` + `identity_4x16_shift1` + `sqxtn`, `#2`; 32×16 `rect2` + `sqshl #1` +
/// `identity_4x16` + `sqxtn`, `#4`; 8×32 `sqrshrn #1`, `#2`; 32×8 `sqxtn`, `#3`.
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
    let e = esik32(TX);
    let esik = [e[1], e[3], e[5]];
    let z = sifir();
    for r in 0..h / 8 {
        for c in 0..w / 8 {
            let m = if r > c { r } else { c };
            let o = |x: usize, k: usize| (c * 8 + x) * h + r * 8 + 4 * k;
            if m > 0 && eob < esik[m - 1] {
                for x in 0..8 {
                    sil4(coeff, o(x, 0), z);
                    sil4(coeff, o(x, 1), z);
                }
                continue;
            }
            let v: [[int32x4_t; 2]; 8] =
                [0, 1, 2, 3, 4, 5, 6, 7].map(|x| [oku4s(coeff, o(x, 0)), oku4s(coeff, o(x, 1))]);
            for x in 0..8 {
                sil4(coeff, o(x, 0), z);
                sil4(coeff, o(x, 1), z);
            }
            let f = |x: int32x4_t| -> int32x4_t {
                s4!(match TX {
                    T16X32 => {
                        let x = olcek(x);
                        qadd(x, vrshrq_n_s32::<1>(rdmulh(x, IDEN16)))
                    }
                    T32X16 => {
                        let x = qshl1(olcek(x));
                        qadd(qadd(x, x), rdmulh(x, IDEN16))
                    }
                    _ => x,
                })
            };
            let n = |a: int32x4_t, b: int32x4_t| -> int16x8_t {
                let (a, b) = (f(a), f(b));
                if TX == T8X32 {
                    vqrshrn_high_n_s32::<1>(vqrshrn_n_s32::<1>(a), b)
                } else {
                    vqmovn_high_s32(vqmovn_s32(a), b)
                }
            };
            let v = devrik8x8h(v.map(|[a, b]| n(a, b)));
            let v = match TX {
                T32X16 => v.map(|x| vrshrq_n_s16::<4>(x)),
                T32X8 => v.map(|x| vrshrq_n_s16::<3>(x)),
                _ => v.map(|x| vrshrq_n_s16::<2>(x)),
            };
            ekle8w!(&mut *dst, ds, c * 8, r * 8; v);
        }
    }
}

/// `idct64_coeffs` kelebek satırları (`{d0, d1, d2, d3, −d0, −d1, 0, 0}` ×4) `i32` olarak.
const D64: [i32; 32] = {
    let mut t = [0i32; 32];
    let mut i = 0;
    while i < 32 {
        t[i] = KATSAYI64[32 + i] as i32;
        i += 1;
    }
    t
};

/// `inv_dct64_step1_neon` (10 bpc, `.4s`): ilk kelebek `sqrdmulh` (`c` = `KATSAYI64[8b …]`,
/// `idct64_coeffs · 8 · 2^16`), iki kırpma noktası; `d` = blok `b`'nin kelebek çifti.
#[target_feature(enable = "neon")]
#[inline]
fn dct64_adim1_4s<const B: usize>(p: [int32x4_t; 4], d: int32x4x2_t) -> [int32x4_t; 8] {
    s4!({
        let c = |i: usize| KATSAYI64[8 * B + i];
        let t63a = rdmulh(p[0], c(1));
        let t32a = rdmulh(p[0], c(0));
        let t62a = rdmulh(p[1], c(2));
        let t33a = rdmulh(p[1], c(3));
        let t61a = rdmulh(p[2], c(5));
        let t34a = rdmulh(p[2], c(4));
        let t60a = rdmulh(p[3], c(6));
        let t35a = rdmulh(p[3], c(7));

        let [t32, t33, t34, t35, t60, t61, t62, t63] = kirp([
            qadd(t32a, t33a),
            qsub(t32a, t33a),
            qsub(t35a, t34a),
            qadd(t35a, t34a),
            qadd(t60a, t61a),
            qsub(t60a, t61a),
            qsub(t63a, t62a),
            qadd(t63a, t62a),
        ]);

        // `neg` + `srshr` = eksi sabitli çarpma (şerit 4 / 5 = −d0 / −d1; 32 bit sarmada eş).
        let t34a = mlq::<4, 5>(t61, d, t34, d);
        let t61a = mlsq::<1, 0>(t61, d, t34, d);
        let t33a = mlsq::<1, 0>(t62, d, t33, d);
        let t62a = mlq::<0, 1>(t62, d, t33, d);

        let [t32a, t35a, t33, t34, t60a, t63a, t61, t62] = kirp([
            qadd(t32, t35),
            qsub(t32, t35),
            qadd(t33a, t34a),
            qsub(t33a, t34a),
            qsub(t63, t60),
            qadd(t63, t60),
            qsub(t62a, t61a),
            qadd(t62a, t61a),
        ]);

        let t61a = mlq::<2, 3>(t61, d, t34, d);
        let t34a = mlsq::<3, 2>(t61, d, t34, d);
        let t60 = mlq::<2, 3>(t60a, d, t35a, d);
        let t35 = mlsq::<3, 2>(t60a, d, t35a, d);
        [t32a, t33, t34a, t35, t60, t61a, t62, t63a]
    })
}

/// 64 noktalı DCT'nin tek yarısı (10 bpc, `.4s`): `inv_dct64_step1` ×4 + `inv_dct64_step2`
/// (her biri iki kırpma noktası). Çıkış `s[k]` = yuva `32 + k` (bkz. `itx8` `dct64_tek`).
#[target_feature(enable = "neon")]
#[inline]
fn dct64_tek4s(kt: [int32x4x2_t; 5], mut o: impl FnMut(usize) -> int32x4_t) -> [int32x4_t; 32] {
    let d = |b: usize| {
        int32x4x2_t(
            load_i32x4(chunk(&D64, 8 * b)),
            load_i32x4(chunk(&D64, 8 * b + 4)),
        )
    };
    let b = [
        dct64_adim1_4s::<0>([o(0), o(15), o(8), o(7)], d(0)),
        dct64_adim1_4s::<1>([o(3), o(12), o(11), o(4)], d(1)),
        dct64_adim1_4s::<2>([o(2), o(13), o(10), o(5)], d(2)),
        dct64_adim1_4s::<3>([o(1), o(14), o(9), o(6)], d(3)),
    ];
    let mut s: [int32x4_t; 32] = acik32!(|k: usize| b[k / 8][k % 8]);
    s4!(for i in 0..4 {
        let (a, bb, c, dd) = (s[i], s[15 - i], s[7 - i], s[8 + i]);
        let (e, f, g, h) = (s[16 + i], s[31 - i], s[23 - i], s[24 + i]);
        let [t32, t39, t63, t56, t40, t47, t48, t55] = kirp([
            qadd(a, bb),
            qsub(a, bb),
            qadd(c, dd),
            qsub(c, dd),
            qsub(f, e),
            qadd(f, e),
            qadd(h, g),
            qsub(h, g),
        ]);

        let t56a = ml!(kt, t56, 3784, t39, 1567);
        let t39a = mls!(kt, t56, 1567, t39, 3784);
        let t40a = ml!(kt, t55, -3784, t40, -1567);
        let t55a = mls!(kt, t55, 1567, t40, 3784);

        let [t32a, t47a, t39, t40, t48a, t63a, t55, t56] = kirp([
            qadd(t32, t47),
            qsub(t32, t47),
            qadd(t39a, t40a),
            qsub(t39a, t40a),
            qsub(t63, t48),
            qadd(t63, t48),
            qsub(t56a, t55a),
            qadd(t56a, t55a),
        ]);

        s[i] = t32a;
        s[7 - i] = t39;
        s[8 + i] = mls!(kt, t55, 2896, t40, 2896);
        s[15 - i] = mls!(kt, t48a, 2896, t47a, 2896);
        s[16 + i] = ml!(kt, t48a, 2896, t47a, 2896);
        s[23 - i] = ml!(kt, t55, 2896, t40, 2896);
        s[24 + i] = t56;
        s[31 - i] = t63a;
    });
    s
}

/// 64 sütunlu satır grubu (`inv_txfm_dct_clear{,_scale}_4s_x64` + `inv_txfm_horz_dct_64x4`):
/// `coeff[x·SH + y0 …]` (32 giriş sütunu) 4 satır okunur ve sıfırlanır, (`OLCEK` ise `rect2`),
/// çift yarı `idct32` (üst yarı sıfır, `clear_upper8`) + birleştirme kırpması, tek yarı
/// [`dct64_tek4s`]; `sqadd` / `sqsub` + `srshl −S` + `sqxtn` (= `sqrshrn #S`) + devrik:
/// 8 × [8 sütun] × 4 satır, satır tablosundaki yerine doğrudan yazılır (dönüş değeri iki 512 B
/// `memcpy` ile taşınıyordu).
#[target_feature(enable = "neon")]
#[inline]
fn satir64<const S: i32, const OLCEK: bool, const SH: usize>(
    kt: [int32x4x2_t; 5],
    coeff: &mut [i32],
    y0: usize,
    z: int32x4_t,
    cikis: &mut [[int16x8_t; 4]; 8],
) {
    let coeff = &mut coeff[y0..y0 + 31 * SH + 4];
    // dav1d `inv_txfm_dct_clear{,_scale}_4s_x64` sırası: çift girişler okunup sıfırlanır ve çift
    // yarı hesaplanır; tek girişler `step1` bloklarında gerektikçe okunup sıfırlanır.
    let mut oku = |x: usize| {
        let v = oku4s(coeff, x * SH);
        sil4(coeff, x * SH, z);
        if OLCEK { olcek(v) } else { v }
    };
    let cift: [int32x4_t; 16] = core::array::from_fn(|k| oku(2 * k));
    let sifir32 = vdupq_n_s32(0);
    let e = s4!(kirp(idct32!(
        kt,
        acik32!(|k: usize| if k < 16 { cift[k] } else { sifir32 })
    )));
    let s = dct64_tek4s(kt, |k: usize| oku(2 * k + 1));
    for (c, cc) in cikis.iter_mut().enumerate() {
        let o: [int32x4_t; 8] = core::array::from_fn(|i| {
            let j = 8 * c + i;
            s4!(if j < 32 {
                qadd(e[j], s[31 - j])
            } else {
                qsub(e[63 - j], s[j - 32])
            })
        });
        *cc = daralt_devrik::<S>(o);
    }
}

/// `inv_txfm_add_vert_dct_8x64_neon` (10 bpc): `.8h` 64 noktalı DCT, girişler satır
/// tablosundan gerektikçe okunur (dav1d `inv_txfm_dct_8h_x64` sırası: çift yarı `idct32`, sonra tek
/// yarı `itx8` `dct64_tek_f`); `j` / `63 − j` 4'er satırlık çiftler hâlinde `srshr #4` + `usqadd` +
/// `smin`.
#[target_feature(enable = "neon")]
#[inline]
fn dikey64(
    kt: [int16x8_t; 5],
    dst: &mut [u8],
    ds: usize,
    x0: usize,
    r: impl Fn(usize) -> int16x8_t,
) {
    let z = vdupq_n_s16(0);
    let e = h8!(idct32!(
        kt,
        acik32!(|k: usize| if k < 16 { r(2 * k) } else { z })
    ));
    let s = dct64_tek_f(kt, |k: usize| r(2 * k + 1));
    h8!(for q in 0..8 {
        let a = [0, 1, 2, 3].map(|i| vrshrq_n_s16::<4>(qadd(e[4 * q + i], s[31 - 4 * q - i])));
        ekle8w!(&mut *dst, ds, x0, 4 * q; a);
        let b = [0, 1, 2, 3].map(|i| vrshrq_n_s16::<4>(qsub(e[4 * q + 3 - i], s[28 - 4 * q + i])));
        ekle8w!(&mut *dst, ds, x0, 60 - 4 * q; b);
    });
}

/// 64'lük aile (`inv_txfm_add_dct_dct_{64x64,64x32,64x16,32x64,16x64}_16bpc_neon`): 4 satırlık
/// gruplarda yatay geçiş (`eob_32x32` / `eob_16x32`; atlanan gruplar sıfırlanır, satır
/// tablosunda sıfır), 8 sütunluk gruplarda dikey geçiş. 64x64 / 64x16 `#2`, 64x32 `rect2` + `#1`,
/// 32x64 `rect2` + `#1` (`horz_scale_dct_32x4`), 16x64 `#2` (`horz_16x4`).
#[target_feature(enable = "neon")]
#[inline]
fn dct64<const TX: usize>(dst: &mut [u8], ds: usize, coeff: &mut [i32], eob: usize) {
    let (kt, k32) = (katsayi(true), katsayi32(true));
    let z = sifir();
    let esik = esik32(if matches!(TX, T64X16 | T16X64) {
        T16X32
    } else {
        T32X32
    });
    let atla = |g: usize| g > 0 && eob < esik[g - 1];
    match TX {
        T64X64 | T64X32 | T64X16 => {
            let mut gr = [[[vdupq_n_s16(0); 4]; 8]; 8];
            let sh = if TX == T64X16 { 16 } else { 32 };
            for (g, gg) in gr.iter_mut().enumerate().take(sh / 4) {
                if atla(g) {
                    for x in 0..32 {
                        sil4(coeff, x * sh + 4 * g, z);
                    }
                    continue;
                }
                match TX {
                    T64X64 => satir64::<2, false, 32>(k32, coeff, 4 * g, z, gg),
                    T64X32 => satir64::<1, true, 32>(k32, coeff, 4 * g, z, gg),
                    _ => satir64::<2, false, 16>(k32, coeff, 4 * g, z, gg),
                }
            }
            let al = |c: usize, y: usize| gr[y / 4][c][y % 4];
            for c in 0..8 {
                match TX {
                    T64X64 => dikey64(kt, &mut *dst, ds, 8 * c, |y: usize| al(c, y)),
                    T64X32 => dikey32(kt, &mut *dst, ds, 8 * c, |y: usize| al(c, y)),
                    _ => {
                        let v = h8!(tx16!(kt, DCT, acik16!(|y: usize| al(c, y))));
                        ekle8w!(&mut *dst, ds, 8 * c, 0; acik16!(|i: usize| vrshrq_n_s16::<4>(v[i])));
                    }
                }
            }
        }
        T32X64 => {
            let mut gr = [[[vdupq_n_s16(0); 4]; 4]; 8];
            for (g, gg) in gr.iter_mut().enumerate() {
                if atla(g) {
                    for x in 0..32 {
                        sil4(coeff, x * 32 + 4 * g, z);
                    }
                    continue;
                }
                *gg = satir32::<1, true, 32>(k32, coeff, 4 * g, z);
            }
            let al = |c: usize, y: usize| gr[y / 4][c][y % 4];
            for c in 0..4 {
                dikey64(kt, &mut *dst, ds, 8 * c, |y: usize| al(c, y));
            }
        }
        _ => {
            // TX_16X64: `inv_txfm_horz_16x4` (ölçeksiz, `#2`).
            let mut gr = [[[vdupq_n_s16(0); 4]; 2]; 8];
            for (g, gg) in gr.iter_mut().enumerate() {
                if atla(g) {
                    for x in 0..16 {
                        sil4(coeff, x * 32 + 4 * g, z);
                    }
                    continue;
                }
                *gg = satir16::<DCT, 2, false>(k32, coeff, 32, 4 * g, z);
            }
            let al = |c: usize, y: usize| gr[y / 4][c][y % 4];
            for c in 0..2 {
                dikey64(kt, &mut *dst, ds, 8 * c, |y: usize| al(c, y));
            }
        }
    }
}

/// `idct_dc w, h, shift` (10 bpc) + `idct_dc_w*`: yalnız `coeff[0]` okunur ve sıfırlanır;
/// `.4s` `sqrdmulh 2896·8·2^16` (2:1 dikdörtgende bir kez daha), `sqrshrn #shift`, `.8h`
/// `sqrdmulh 2896·8`, `srshr #4`, bütün `w × h` piksele `usqadd` + `smin 0x3ff`.
#[target_feature(enable = "neon")]
#[inline]
fn dc<const W: usize, const H: usize, const SHIFT: i32>(
    dst: &mut [u8],
    ds: usize,
    coeff: &mut [i32],
) {
    let mut v = olcek(vdupq_n_s32(coeff[0]));
    coeff[0] = 0;
    if W == 2 * H || 2 * W == H {
        v = olcek(v);
    }
    let n = match SHIFT {
        1 => vqrshrn_n_s32::<1>(v),
        2 => vqrshrn_n_s32::<2>(v),
        _ => vqmovn_s32(v),
    };
    let v = vrshrq_n_s16::<4>(vqrdmulhq_n_s16(vcombine_s16(n, n), 2896 * 8));
    match W {
        4 => match H {
            4 => ekle4w!(dst, ds, [v; 2]),
            8 => ekle4w!(dst, ds, [v; 4]),
            _ => ekle4w!(dst, ds, [v; 8]),
        },
        // `idct_dc_w{8,16,32}`: satır satır, satırda `W / 8` yazmaç.
        _ => {
            let m = vdupq_n_s16(0x3ff);
            for y in 0..H {
                for x0 in (0..W).step_by(8) {
                    let o = y * ds + 2 * x0;
                    let p = vreinterpretq_u16_u8(load_u8x16(chunk(dst, o)));
                    let q = vminq_s16(vreinterpretq_s16_u16(vsqaddq_u16(p, v)), m);
                    store_u8x16(chunk_mut(dst, o), vreinterpretq_u8_s16(q));
                }
            }
        }
    }
}

/// `(TX, TP)` yuvasının 10 bpc gövdesi (dav1d `inv_txfm_add_<tür>_<boyut>_16bpc_neon`).
/// Çağıran sözleşmeyi denetler: `TX` hücresi, `coeff ≥ 1024`, `eob < sw·sh`, hedefte `h` satır ×
/// `2w` bayt.
#[target_feature(enable = "neon")]
#[inline]
pub(in crate::dsp::arm) fn govde<const TX: usize, const TP: usize>(
    dst: &mut [u8],
    ds: usize,
    coeff: &mut [i32],
    eob: usize,
) {
    let esik = esikler(TX, TP);
    macro_rules! sec {
        ($y:ident, $d:ident) => {
            match TX {
                T16X16 => itx16x16::<$y, $d>(dst, ds, coeff, esik, eob),
                T8X16 => itx8x16::<$y, $d>(dst, ds, coeff, esik, eob),
                T16X8 => itx16x8::<$y, $d>(dst, ds, coeff, esik, eob),
                T4X16 => itx4x16::<$y, $d>(dst, ds, coeff, esik, eob),
                T8X8 => itx8x8::<$y, $d>(dst, ds, coeff, esik, eob),
                T4X8 => itx4x8::<$y, $d>(dst, ds, coeff, esik, eob),
                T8X4 => itx8x4::<$y, $d>(dst, ds, coeff),
                T4X4 => itx4x4::<$y, $d>(dst, ds, coeff),
                _ => itx16x4::<$y, $d>(dst, ds, coeff), // TX_16X4 (14)
            }
        };
    }
    match TP {
        // 64'lük ailede yalnız `DCT_DCT` desteklenir (`is_supported`).
        _ if matches!(TX, T64X64 | T64X32 | T32X64 | T64X16 | T16X64) => match TX {
            T64X64 if eob == 0 => dc::<64, 64, 2>(dst, ds, coeff),
            T64X32 if eob == 0 => dc::<64, 32, 1>(dst, ds, coeff),
            T32X64 if eob == 0 => dc::<32, 64, 1>(dst, ds, coeff),
            T64X16 if eob == 0 => dc::<64, 16, 2>(dst, ds, coeff),
            T16X64 if eob == 0 => dc::<16, 64, 2>(dst, ds, coeff),
            _ => dct64::<TX>(dst, ds, coeff, eob),
        },
        _ if matches!(TX, T32X32 | T16X32 | T32X16 | T8X32 | T32X8) => match (TP, TX) {
            // 32'lik ailede yalnız `DCT_DCT` (0) ve `IDTX` (9) desteklenir (`is_supported`).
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
            _ => dct32x8(dst, ds, coeff, eob),
        },
        0 if eob == 0 => match TX {
            T16X16 => dc::<16, 16, 2>(dst, ds, coeff),
            T8X16 => dc::<8, 16, 1>(dst, ds, coeff),
            T16X8 => dc::<16, 8, 1>(dst, ds, coeff),
            T4X16 => dc::<4, 16, 1>(dst, ds, coeff),
            T8X8 => dc::<8, 8, 1>(dst, ds, coeff),
            T4X8 => dc::<4, 8, 0>(dst, ds, coeff),
            T8X4 => dc::<8, 4, 0>(dst, ds, coeff),
            T4X4 => dc::<4, 4, 0>(dst, ds, coeff),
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
        _ => sec!(FLIP, IDEN),
    }
}
