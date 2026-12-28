//! `aarch64` NEON ölçekli hareket dengelemesi (`mc_scaled[0..=9]`, `mct_scaled[0..=9]`;
//! 8 / 10 / 12 bpc — `60` yuva).
//!
//! `%100
//!
//! ## Blok başı yatay plan
//!
//! Süzgeç vektörleri ve yükleme konumları satırdan bağımsızdır; blok başında bir kez kurulur
//! ([`Grup8`], [`Grup16`], [`IkiGrup`]). Satır döngüsü 8 sütunluk gruplarla ilerler.
//!
//! - **8-tap, 8 bpc:** pikseller `p - 128` ile `i8`e taşınır; `sum(|f|) <= 255` olduğundan
//!   ([`FILTRE_I8`] derleme anında denetler) bütün ara toplamlar `i16`ya sığar. Kayma
//!   `128 * 64 = 8192`, yuvarlamalı `>> 2`den sonra `2048` olarak geri eklenir.
//! - **8-tap, 10 / 12 bpc:** `i32` toplam, tek adımda yuvarlamalı daraltma.
//! - **Bilinear:** sözleşme `dx <= 2048` der; komşu dört sütunun piksel çiftleri en çok
//!   `6 + 2 = 8` piksel tutar ve tek yüklemeden `tbl` ile ayrılır. Pencere satırda okunan
//!   bölgenin sonunu (`son_x + 5`) geçmez. `16 * 4095 = 65520` `u16`ya sığar.

#![forbid(unsafe_code)]
#![allow(clippy::too_many_arguments)]

use core::arch::aarch64::{
    int8x8_t, int16x8_t, int32x4_t, uint8x8_t, uint8x16_t, uint16x8_t, vaddq_s16, vdup_n_s8,
    vdup_n_u8, vdupq_n_s16, vdupq_n_s32, vdupq_n_u8, vdupq_n_u16, veor_u8, vget_lane_s16,
    vget_lane_u32, vget_low_s16, vget_low_u8, vget_low_u16, vminq_u16, vmlal_high_laneq_s16,
    vmlal_high_n_s16, vmlal_high_s16, vmlal_laneq_s16, vmlal_n_s16, vmlaq_n_u16, vmull_s8,
    vmull_s16, vmull_u8, vmulq_n_u16, vmulq_u16, vpaddq_s16, vpaddq_s32, vpaddq_u16, vqmovn_u16,
    vqrshrn_high_n_s32, vqrshrn_n_s32, vqrshrun_high_n_s32, vqrshrun_n_s32, vqtbl1q_u8,
    vreinterpret_s8_u8, vreinterpret_u8_u16, vreinterpret_u32_u8, vreinterpret_u32_u16,
    vreinterpretq_s16_u8, vreinterpretq_s16_u16, vreinterpretq_u8_u16, vreinterpretq_u16_s16,
    vreinterpretq_u16_u8, vrshrn_n_u16, vrshrq_n_s16, vrshrq_n_u16, vtbl1_u8,
};

use super::giris::store_i16x8;
use super::mem::{chunk, chunk_mut, load_i16x8, load_u8x8, load_u8x16, store_u8x8, store_u8x16};
use crate::cpu::NeonToken;
use crate::dsp::mc::{Filter2d, McPrepScaledFn, McPutScaledFn};
use crate::dsp::mc_tables::MC_SUBPEL_FILTERS;

/// Bilinear yuva dizini (`FILTER_2D_BILINEAR`).
pub(super) const BILIN: usize = 9;

/// Alt piksel filtreleri `i16` × 8 düzeninde: `[tablo][p]`, `p = 0` → birim `[0,0,0,64,0,0,0,0]`.
static FILTRE_I16: [[[i16; 8]; 16]; 6] = filtre_tablosu();

/// [`FILTRE_I16`]'nın `i8` hâli (ikiye tümleyen baytlar). `sum(|f|) <= 255` derleme anında denetlenir.
static FILTRE_I8: [[[u8; 8]; 16]; 6] = filtre_tablosu_i8();

const fn filtre_tablosu() -> [[[i16; 8]; 16]; 6] {
    let mut t = [[[0i16; 8]; 16]; 6];
    let mut k = 0;
    while k < 6 {
        t[k][0][3] = 64;
        let mut p = 1;
        while p < 16 {
            let mut i = 0;
            while i < 8 {
                t[k][p][i] = MC_SUBPEL_FILTERS[k][p - 1][i] as i16;
                i += 1;
            }
            p += 1;
        }
        k += 1;
    }
    t
}

const fn filtre_tablosu_i8() -> [[[u8; 8]; 16]; 6] {
    let f = filtre_tablosu();
    let mut t = [[[0u8; 8]; 16]; 6];
    let mut k = 0;
    while k < 6 {
        let mut p = 0;
        while p < 16 {
            let (mut i, mut toplam, mut mutlak) = (0, 0i16, 0i16);
            while i < 8 {
                let c = f[k][p][i];
                assert!(c >= -128 && c <= 127);
                t[k][p][i] = c as i8 as u8;
                toplam += c;
                mutlak += c.abs();
                i += 1;
            }
            assert!(toplam == 64 && mutlak <= 255);
            p += 1;
        }
        k += 1;
    }
    t
}

/// `mc_scaled[fi]` (`8 / 10 / 12` bpc) için [`NeonToken`]-kapılı kurucu.
#[must_use]
pub const fn put_scaled_fn<const BPC: u32>(_neon: NeonToken, fi: usize) -> McPutScaledFn {
    match fi {
        0 => super::giris::mc_put_scaled::<BPC, 0>,
        1 => super::giris::mc_put_scaled::<BPC, 1>,
        2 => super::giris::mc_put_scaled::<BPC, 2>,
        3 => super::giris::mc_put_scaled::<BPC, 3>,
        4 => super::giris::mc_put_scaled::<BPC, 4>,
        5 => super::giris::mc_put_scaled::<BPC, 5>,
        6 => super::giris::mc_put_scaled::<BPC, 6>,
        7 => super::giris::mc_put_scaled::<BPC, 7>,
        8 => super::giris::mc_put_scaled::<BPC, 8>,
        _ => super::giris::mc_put_scaled::<BPC, 9>,
    }
}

/// `mct_scaled[fi]` (`8 / 10 / 12` bpc) için [`NeonToken`]-kapılı kurucu.
#[must_use]
pub const fn prep_scaled_fn<const BPC: u32>(_neon: NeonToken, fi: usize) -> McPrepScaledFn {
    match fi {
        0 => super::giris::mc_prep_scaled::<BPC, 0>,
        1 => super::giris::mc_prep_scaled::<BPC, 1>,
        2 => super::giris::mc_prep_scaled::<BPC, 2>,
        3 => super::giris::mc_prep_scaled::<BPC, 3>,
        4 => super::giris::mc_prep_scaled::<BPC, 4>,
        5 => super::giris::mc_prep_scaled::<BPC, 5>,
        6 => super::giris::mc_prep_scaled::<BPC, 6>,
        7 => super::giris::mc_prep_scaled::<BPC, 7>,
        8 => super::giris::mc_prep_scaled::<BPC, 8>,
        _ => super::giris::mc_prep_scaled::<BPC, 9>,
    }
}

#[inline]
const fn tablolar(f: Filter2d, w: usize, h: usize) -> (usize, usize) {
    let (kh, kv) = (f.horizontal_table(), f.vertical_table());
    (
        if w > 4 { kh } else { 3 + (kh & 1) },
        if h > 4 { kv } else { 3 + (kv & 1) },
    )
}

/// 8 bpc 8-tap: sekiz sütunun süzgeçleri ve pencere başları (satır başına göre piksel).
#[derive(Clone, Copy)]
struct Grup8 {
    kat: [int8x8_t; 8],
    yuk: [u16; 8],
}

/// 10 / 12 bpc 8-tap: sekiz sütunun süzgeçleri ve pencere başları (satır başına göre piksel).
#[derive(Clone, Copy)]
struct Grup16 {
    kat: [int16x8_t; 8],
    yuk: [u16; 8],
}

/// Bilinear: dört sütunun ortak yüklemesi.
#[derive(Clone, Copy)]
struct IkiGrup {
    /// Piksel çiftlerini ayıran `tbl` dizini (8 bpc'de ilk 8 bayt).
    diz: uint8x16_t,
    /// Çift başına `[16 - m, m]` (8 bpc'de `u8`, aksi `u16`).
    agr: uint8x16_t,
    /// 8 piksellik yüklemenin sonu (dışta), satır başına göre piksel.
    son: u16,
}

/// 8-tap planı. `BPC == 8` ise yalnız `p8`, aksi yalnız `p16` dolar; kullanılmayan sütunlar
/// (`w < 8`) sıfır süzgeçle satır başını okur.
#[target_feature(enable = "neon")]
#[inline]
fn kur8<const BPC: u32>(
    p8: &mut [Grup8],
    p16: &mut [Grup16],
    th: usize,
    w: usize,
    mx: i32,
    dx: i32,
) {
    for x in 0..w {
        let t = (mx + x as i32 * dx) as usize;
        let (ofs, f) = ((t >> 10) as u16, (t >> 6) & 15);
        if BPC == 8 {
            let g = &mut p8[x >> 3];
            g.kat[x & 7] = vreinterpret_s8_u8(load_u8x8(&FILTRE_I8[th][f]));
            g.yuk[x & 7] = ofs;
        } else {
            let g = &mut p16[x >> 3];
            g.kat[x & 7] = load_i16x8(&FILTRE_I16[th][f]);
            g.yuk[x & 7] = ofs;
        }
    }
}

/// Bilinear planı; `w = 2`de son sütun yinelenir.
#[target_feature(enable = "neon")]
#[inline]
fn kur2<const BPC: u32>(p: &mut [IkiGrup], w: usize, mx: i32, dx: i32) {
    let konum = |x: usize| {
        let t = (mx + x as i32 * dx) as usize;
        (t >> 10, ((t >> 6) & 15) as u8)
    };
    let sinir = konum(w - 1).0 + 5;
    for (i, g) in p.iter_mut().enumerate() {
        // Yükleme `[son - 8, son)`: ilk sütunun sol pikselinden (`ofs + 3`) başlar, bölge
        // sonunda sola kayar. Dizinler iki durumda da `0..=7`.
        let son = (konum(4 * i).0 + 11).min(sinir);
        let (mut d, mut a) = ([0u8; 16], [0u8; 16]);
        for c in 0..4 {
            let (ofs, m) = konum((4 * i + c).min(w - 1));
            let k = (ofs + 11 - son) as u8;
            if BPC == 8 {
                d[2 * c] = k;
                d[2 * c + 1] = k + 1;
                a[2 * c] = 16 - m;
                a[2 * c + 1] = m;
            } else {
                for b in 0..4 {
                    d[4 * c + b] = 2 * k + b as u8;
                }
                a[4 * c] = 16 - m;
                a[4 * c + 2] = m;
            }
        }
        *g = IkiGrup {
            diz: load_u8x16(&d),
            agr: load_u8x16(&a),
            son: son as u16,
        };
    }
}

/// 8 bpc 8-tap yatay geçiş: sekiz sütun (`YARIM`: ilk dördü, sonuç iki yarıda da aynı).
#[target_feature(enable = "neon")]
#[inline]
fn yatay8_8<const YARIM: bool>(satir: &[u8], g: &Grup8) -> int16x8_t {
    let isaret = vdup_n_u8(0x80);
    macro_rules! sutun {
        ($i:literal) => {
            vmull_s8(
                vreinterpret_s8_u8(veor_u8(
                    load_u8x8(chunk::<u8, 8>(satir, usize::from(g.yuk[$i]))),
                    isaret,
                )),
                g.kat[$i],
            )
        };
    }
    let a = vpaddq_s16(
        vpaddq_s16(sutun!(0), sutun!(1)),
        vpaddq_s16(sutun!(2), sutun!(3)),
    );
    let b = if YARIM {
        a
    } else {
        vpaddq_s16(
            vpaddq_s16(sutun!(4), sutun!(5)),
            vpaddq_s16(sutun!(6), sutun!(7)),
        )
    };
    vaddq_s16(vrshrq_n_s16::<2>(vpaddq_s16(a, b)), vdupq_n_s16(2048))
}

/// 10 / 12 bpc 8-tap yatay geçiş: sekiz sütun (`YARIM`: ilk dördü, sonuç iki yarıda da aynı).
#[target_feature(enable = "neon")]
#[inline]
fn yatay8_16<const BPC: u32, const YARIM: bool>(satir: &[u8], g: &Grup16) -> int16x8_t {
    macro_rules! sutun {
        ($i:literal) => {{
            let p = vreinterpretq_s16_u8(load_u8x16(chunk::<u8, 16>(
                satir,
                2 * usize::from(g.yuk[$i]),
            )));
            let f = g.kat[$i];
            vmlal_high_s16(vmull_s16(vget_low_s16(p), vget_low_s16(f)), p, f)
        }};
    }
    let a = vpaddq_s32(
        vpaddq_s32(sutun!(0), sutun!(1)),
        vpaddq_s32(sutun!(2), sutun!(3)),
    );
    let b = if YARIM {
        a
    } else {
        vpaddq_s32(
            vpaddq_s32(sutun!(4), sutun!(5)),
            vpaddq_s32(sutun!(6), sutun!(7)),
        )
    };
    if BPC == 12 {
        vqrshrn_high_n_s32::<4>(vqrshrn_n_s32::<4>(a), b)
    } else {
        vqrshrn_high_n_s32::<2>(vqrshrn_n_s32::<2>(a), b)
    }
}

/// Bilinear yatay geçiş, dört sütun: `[p0 * (16 - m), p1 * m]` çarpım çiftleri.
#[target_feature(enable = "neon")]
#[inline]
fn yatay2_4<const BPC: u32>(src: &[u8], taban: usize, g: &IkiGrup) -> uint16x8_t {
    let son = usize::from(g.son);
    if BPC == 8 {
        let p = load_u8x8(chunk::<u8, 8>(src, taban + son - 8));
        vmull_u8(vtbl1_u8(p, vget_low_u8(g.diz)), vget_low_u8(g.agr))
    } else {
        let p = load_u8x16(chunk::<u8, 16>(src, taban + 2 * son - 16));
        vmulq_u16(
            vreinterpretq_u16_u8(vqtbl1q_u8(p, g.diz)),
            vreinterpretq_u16_u8(g.agr),
        )
    }
}

/// İki dörtlünün çarpım çiftlerini toplar: sekiz sütunun ara değeri.
#[target_feature(enable = "neon")]
#[inline]
fn yatay2_topla<const BPC: u32>(a: uint16x8_t, b: uint16x8_t) -> int16x8_t {
    let t = vpaddq_u16(a, b);
    vreinterpretq_s16_u16(if BPC == 12 { vrshrq_n_u16::<2>(t) } else { t })
}

/// 8 bpc `put` saklaması: `v`nin ilk `n` (8 / 4 / 2) pikseli, `x` sütunundan.
#[target_feature(enable = "neon")]
#[inline(always)]
fn sakla_put8(satir: &mut [u8], x: usize, n: usize, v: uint8x8_t) {
    match n {
        8 => store_u8x8(chunk_mut::<u8, 8>(satir, x), v),
        4 => {
            *chunk_mut::<u8, 4>(satir, x) =
                vget_lane_u32::<0>(vreinterpret_u32_u8(v)).to_le_bytes();
        }
        _ => {
            let b = vget_lane_u32::<0>(vreinterpret_u32_u8(v)).to_le_bytes();
            *chunk_mut::<u8, 2>(satir, x) = [b[0], b[1]];
        }
    }
}

/// `put` saklaması: `v` (`[0, 65535]`e kırpılmış) `n` (8 / 4 / 2) pikseli, `x` sütunundan.
#[target_feature(enable = "neon")]
#[inline(always)]
fn sakla_put<const BPC: u32>(satir: &mut [u8], x: usize, n: usize, v: uint16x8_t) {
    if BPC == 8 {
        sakla_put8(satir, x, n, vqmovn_u16(v));
    } else {
        let v = vminq_u16(v, vdupq_n_u16(((1u32 << BPC) - 1) as u16));
        match n {
            8 => store_u8x16(chunk_mut::<u8, 16>(satir, 2 * x), vreinterpretq_u8_u16(v)),
            4 => store_u8x8(
                chunk_mut::<u8, 8>(satir, 2 * x),
                vreinterpret_u8_u16(vget_low_u16(v)),
            ),
            _ => {
                *chunk_mut::<u8, 4>(satir, 2 * x) =
                    vget_lane_u32::<0>(vreinterpret_u32_u16(vget_low_u16(v))).to_le_bytes();
            }
        }
    }
}

/// `prep` saklaması: `v`nin ilk `n` (8 / 4 / 2) ara değeri, `x` sütunundan.
#[target_feature(enable = "neon")]
#[inline(always)]
fn sakla_prep(satir: &mut [i16], x: usize, n: usize, v: int16x8_t) {
    let d = vget_low_s16(v);
    match n {
        8 => store_i16x8(chunk_mut::<i16, 8>(satir, x), v),
        4 => {
            *chunk_mut::<i16, 4>(satir, x) = [
                vget_lane_s16::<0>(d),
                vget_lane_s16::<1>(d),
                vget_lane_s16::<2>(d),
                vget_lane_s16::<3>(d),
            ];
        }
        _ => *chunk_mut::<i16, 2>(satir, x) = [vget_lane_s16::<0>(d), vget_lane_s16::<1>(d)],
    }
}

/// 8-tap dikey toplamın başlangıcı: `prep` 10 / 12 bpc'de `-8192 << 6`, aksi 0.
const fn bas8(bpc: u32, prep: bool) -> i32 {
    if prep && bpc != 8 { -(8192 << 6) } else { 0 }
}

/// 8-tap dikey toplamı yuvarlar, daraltır ve `y` satırına saklar.
#[target_feature(enable = "neon")]
#[inline(always)]
fn bitir8<const BPC: u32, const PREP: bool>(
    dst: &mut [u8],
    tmp: &mut [i16],
    x: usize,
    n: usize,
    lo: int32x4_t,
    hi: int32x4_t,
) {
    if PREP {
        sakla_prep(
            tmp,
            x,
            n,
            vqrshrn_high_n_s32::<6>(vqrshrn_n_s32::<6>(lo), hi),
        );
    } else if BPC == 12 {
        sakla_put::<BPC>(
            dst,
            x,
            n,
            vqrshrun_high_n_s32::<8>(vqrshrun_n_s32::<8>(lo), hi),
        );
    } else {
        sakla_put::<BPC>(
            dst,
            x,
            n,
            vqrshrun_high_n_s32::<10>(vqrshrun_n_s32::<10>(lo), hi),
        );
    }
}

/// Sekiz satırın ağırlıklı toplamı (`$r[j]`: `j`. satırın sekiz ara değeri).
macro_rules! dikey8 {
    ($bas:ident, $fv:ident, $r:ident) => {{
        let r0 = $r[0];
        let mut lo = vmlal_laneq_s16::<0>($bas, vget_low_s16(r0), $fv);
        let mut hi = vmlal_high_laneq_s16::<0>($bas, r0, $fv);
        dikey8!(@ $fv, $r, lo, hi, 1 2 3 4 5 6 7);
        (lo, hi)
    }};
    (@ $fv:ident, $r:ident, $lo:ident, $hi:ident, $($j:literal)*) => {$(
        let rj = $r[$j];
        $lo = vmlal_laneq_s16::<$j>($lo, vget_low_s16(rj), $fv);
        $hi = vmlal_high_laneq_s16::<$j>($hi, rj, $fv);
    )*};
}

/// 8-tap ölçekli NEON çekirdeği, `w >= 16` (`PREP = false` → `put`, `PREP = true` → `prep`).
/// `N`: satır tablosunun genişliği (`w <= N`), `G = N / 8`: plan grubu sayısı.
#[target_feature(enable = "neon")]
fn olcekli8_neon<const BPC: u32, const PREP: bool, const N: usize, const G: usize>(
    dst: &mut [u8],
    ds: usize,
    tmp: &mut [i16],
    src: &[u8],
    ss: usize,
    w: usize,
    h: usize,
    mx: i32,
    my: i32,
    dx: i32,
    dy: i32,
    f: Filter2d,
) {
    let (th, tv) = tablolar(f, w, h);
    let mut p8 = [Grup8 {
        kat: [vdup_n_s8(0); 8],
        yuk: [0; 8],
    }; G];
    let mut p16 = [Grup16 {
        kat: [vdupq_n_s16(0); 8],
        yuk: [0; 8],
    }; G];
    kur8::<BPC>(&mut p8, &mut p16, th, w, mx, dx);
    let gs = w / 8;
    let (p8, p16) = (&p8[..gs], &p16[..gs]);

    let mut halka = [[0i16; N]; 8];
    let mut bas = 0usize;
    let mut in_y: i32 = -8;
    let mut my = my;
    let bas_v = vdupq_n_s32(bas8(BPC, PREP));
    for y in 0..h {
        let hedef_y = my >> 10;
        while in_y < hedef_y {
            let satir = &src[(in_y + 8) as usize * ss..];
            let ara = halka[bas].as_chunks_mut::<8>().0;
            if BPC == 8 {
                for (a, g) in ara.iter_mut().zip(p8) {
                    store_i16x8(a, yatay8_8::<false>(satir, g));
                }
            } else {
                for (a, g) in ara.iter_mut().zip(p16) {
                    store_i16x8(a, yatay8_16::<BPC, false>(satir, g));
                }
            }
            bas = (bas + 1) & 7;
            in_y += 1;
        }
        let fv = load_i16x8(&FILTRE_I16[tv][((my & 1023) >> 6) as usize]);
        let (dst, tmp) = if PREP {
            (&mut [][..], &mut tmp[y * w..])
        } else {
            (&mut dst[y * ds..], &mut [][..])
        };
        let mut x = 0usize;
        while x < w {
            macro_rules! satir {
                ($j:literal) => {
                    load_i16x8(chunk::<i16, 8>(&halka[(bas + $j) & 7], x))
                };
            }
            let r = [
                satir!(0),
                satir!(1),
                satir!(2),
                satir!(3),
                satir!(4),
                satir!(5),
                satir!(6),
                satir!(7),
            ];
            let (lo, hi) = dikey8!(bas_v, fv, r);
            bitir8::<BPC, PREP>(dst, tmp, x, 8, lo, hi);
            x += 8;
        }
        my += dy;
    }
}

/// 8-tap ölçekli NEON çekirdeği, `w <= 8`: dikey pencere 8 yazmaçta (yeni satır girdikçe
/// kaydırılır), halka tablosu yok; `w <= 4` için yatay geçiş yalnız 4 sütun.
/// [`olcekli8_neon`] ile bit-birebir.
#[target_feature(enable = "neon")]
fn olcekli8_dar_neon<const BPC: u32, const PREP: bool>(
    dst: &mut [u8],
    ds: usize,
    tmp: &mut [i16],
    src: &[u8],
    ss: usize,
    w: usize,
    h: usize,
    mx: i32,
    my: i32,
    dx: i32,
    dy: i32,
    f: Filter2d,
) {
    let (th, tv) = tablolar(f, w, h);
    let mut p8 = [Grup8 {
        kat: [vdup_n_s8(0); 8],
        yuk: [0; 8],
    }];
    let mut p16 = [Grup16 {
        kat: [vdupq_n_s16(0); 8],
        yuk: [0; 8],
    }];
    kur8::<BPC>(&mut p8, &mut p16, th, w, mx, dx);
    let mut p = [vdupq_n_s16(0); 8];
    let mut in_y: i32 = -8;
    let mut my = my;
    let bas_v = vdupq_n_s32(bas8(BPC, PREP));
    for y in 0..h {
        let hedef_y = my >> 10;
        while in_y < hedef_y {
            let satir = &src[(in_y + 8) as usize * ss..];
            let yeni = match (BPC == 8, w <= 4) {
                (true, true) => yatay8_8::<true>(satir, &p8[0]),
                (true, false) => yatay8_8::<false>(satir, &p8[0]),
                (false, true) => yatay8_16::<BPC, true>(satir, &p16[0]),
                (false, false) => yatay8_16::<BPC, false>(satir, &p16[0]),
            };
            p = [p[1], p[2], p[3], p[4], p[5], p[6], p[7], yeni];
            in_y += 1;
        }
        let fv = load_i16x8(&FILTRE_I16[tv][((my & 1023) >> 6) as usize]);
        let (lo, hi) = dikey8!(bas_v, fv, p);
        let (dst, tmp) = if PREP {
            (&mut [][..], &mut tmp[y * w..])
        } else {
            (&mut dst[y * ds..], &mut [][..])
        };
        bitir8::<BPC, PREP>(dst, tmp, 0, w, lo, hi);
        my += dy;
    }
}

/// Bilinear dikey geçiş ve saklama: `a * (16 - m) + b * m`, sekiz sütun.
#[target_feature(enable = "neon")]
#[inline(always)]
fn dikey2<const BPC: u32, const PREP: bool>(
    dst: &mut [u8],
    tmp: &mut [i16],
    x: usize,
    n: usize,
    a: int16x8_t,
    b: int16x8_t,
    m: i16,
) {
    if BPC == 8 {
        // `16 * 4080 = 65280`: toplam ve yuvarlama `u16`ya sığar.
        let (a, b) = (vreinterpretq_u16_s16(a), vreinterpretq_u16_s16(b));
        let t = vmlaq_n_u16(vmulq_n_u16(a, (16 - m) as u16), b, m as u16);
        if PREP {
            sakla_prep(tmp, x, n, vreinterpretq_s16_u16(vrshrq_n_u16::<4>(t)));
        } else {
            sakla_put8(dst, x, n, vrshrn_n_u16::<8>(t));
        }
        return;
    }
    let bas_v = vdupq_n_s32(if PREP { -(8192 << 4) } else { 0 });
    let lo = vmlal_n_s16(
        vmlal_n_s16(bas_v, vget_low_s16(a), 16 - m),
        vget_low_s16(b),
        m,
    );
    let hi = vmlal_high_n_s16(vmlal_high_n_s16(bas_v, a, 16 - m), b, m);
    if PREP {
        sakla_prep(
            tmp,
            x,
            n,
            vqrshrn_high_n_s32::<4>(vqrshrn_n_s32::<4>(lo), hi),
        );
    } else if BPC == 12 {
        sakla_put::<BPC>(
            dst,
            x,
            n,
            vqrshrun_high_n_s32::<6>(vqrshrun_n_s32::<6>(lo), hi),
        );
    } else {
        sakla_put::<BPC>(
            dst,
            x,
            n,
            vqrshrun_high_n_s32::<8>(vqrshrun_n_s32::<8>(lo), hi),
        );
    }
}

/// Bilinear ölçekli NEON çekirdeği, `w >= 16`. `N`: satır tablosunun genişliği (`w <= N`),
/// `G = N / 4`: plan grubu sayısı.
#[target_feature(enable = "neon")]
fn olcekli2_neon<const BPC: u32, const PREP: bool, const N: usize, const G: usize>(
    dst: &mut [u8],
    ds: usize,
    tmp: &mut [i16],
    src: &[u8],
    ss: usize,
    w: usize,
    h: usize,
    mx: i32,
    my: i32,
    dx: i32,
    dy: i32,
) {
    let mut plan = [IkiGrup {
        diz: vdupq_n_u8(0),
        agr: vdupq_n_u8(0),
        son: 0,
    }; G];
    let plan = &mut plan[..w / 4];
    kur2::<BPC>(plan, w, mx, dx);
    let plan = plan.as_chunks::<2>().0;

    let mut halka = [[0i16; N]; 2];
    let mut in_y: i32 = -2;
    let mut my = my;
    for y in 0..h {
        let src_y = my >> 10;
        while in_y < src_y {
            let taban = (in_y + 5) as usize * ss;
            let ara = halka[(in_y & 1) as usize].as_chunks_mut::<8>().0;
            for (a, [g0, g1]) in ara.iter_mut().zip(plan) {
                let (c0, c1) = (
                    yatay2_4::<BPC>(src, taban, g0),
                    yatay2_4::<BPC>(src, taban, g1),
                );
                store_i16x8(a, yatay2_topla::<BPC>(c0, c1));
            }
            in_y += 1;
        }
        let m = ((my & 1023) >> 6) as i16;
        let (ra, rb) = (
            &halka[(src_y & 1) as usize],
            &halka[((src_y + 1) & 1) as usize],
        );
        let (dst, tmp) = if PREP {
            (&mut [][..], &mut tmp[y * w..])
        } else {
            (&mut dst[y * ds..], &mut [][..])
        };
        let mut x = 0usize;
        while x < w {
            let a = load_i16x8(chunk::<i16, 8>(ra, x));
            let b = load_i16x8(chunk::<i16, 8>(rb, x));
            dikey2::<BPC, PREP>(dst, tmp, x, 8, a, b, m);
            x += 8;
        }
        my += dy;
    }
}

/// Bilinear ölçekli NEON çekirdeği, `w <= 8`: iki satır yazmaçta, tablo yok.
/// [`olcekli2_neon`] ile bit-birebir.
#[target_feature(enable = "neon")]
fn olcekli2_dar_neon<const BPC: u32, const PREP: bool>(
    dst: &mut [u8],
    ds: usize,
    tmp: &mut [i16],
    src: &[u8],
    ss: usize,
    w: usize,
    h: usize,
    mx: i32,
    my: i32,
    dx: i32,
    dy: i32,
) {
    let mut plan = [IkiGrup {
        diz: vdupq_n_u8(0),
        agr: vdupq_n_u8(0),
        son: 0,
    }; 2];
    kur2::<BPC>(&mut plan[..w.div_ceil(4)], w, mx, dx);
    let (mut ra, mut rb) = (vdupq_n_s16(0), vdupq_n_s16(0));
    let mut in_y: i32 = -2;
    let mut my = my;
    for y in 0..h {
        let src_y = my >> 10;
        while in_y < src_y {
            let taban = (in_y + 5) as usize * ss;
            let c0 = yatay2_4::<BPC>(src, taban, &plan[0]);
            let c1 = if w <= 4 {
                c0
            } else {
                yatay2_4::<BPC>(src, taban, &plan[1])
            };
            ra = rb;
            rb = yatay2_topla::<BPC>(c0, c1);
            in_y += 1;
        }
        let m = ((my & 1023) >> 6) as i16;
        let (dst, tmp) = if PREP {
            (&mut [][..], &mut tmp[y * w..])
        } else {
            (&mut dst[y * ds..], &mut [][..])
        };
        dikey2::<BPC, PREP>(dst, tmp, 0, w, ra, rb, m);
        my += dy;
    }
}

/// `mc_scaled[FI]` NEON gövdesi (`put`).
#[target_feature(enable = "neon")]
pub(super) fn put_scaled_neon<const BPC: u32, const FI: usize>(
    dst: &mut [u8],
    ds: usize,
    src: &[u8],
    ss: usize,
    w: usize,
    h: usize,
    mx: i32,
    my: i32,
    dx: i32,
    dy: i32,
) {
    if FI == BILIN {
        match w {
            0..=8 => {
                olcekli2_dar_neon::<BPC, false>(dst, ds, &mut [], src, ss, w, h, mx, my, dx, dy)
            }
            9..=16 => {
                olcekli2_neon::<BPC, false, 16, 4>(dst, ds, &mut [], src, ss, w, h, mx, my, dx, dy)
            }
            _ => olcekli2_neon::<BPC, false, 128, 32>(
                dst,
                ds,
                &mut [],
                src,
                ss,
                w,
                h,
                mx,
                my,
                dx,
                dy,
            ),
        }
        return;
    }
    let f = Filter2d::from_index(FI).unwrap_or(Filter2d::Regular);
    match w {
        0..=8 => {
            olcekli8_dar_neon::<BPC, false>(dst, ds, &mut [], src, ss, w, h, mx, my, dx, dy, f)
        }
        9..=16 => {
            olcekli8_neon::<BPC, false, 16, 2>(dst, ds, &mut [], src, ss, w, h, mx, my, dx, dy, f)
        }
        _ => {
            olcekli8_neon::<BPC, false, 128, 16>(dst, ds, &mut [], src, ss, w, h, mx, my, dx, dy, f)
        }
    }
}

/// `mct_scaled[FI]` NEON gövdesi (`prep`).
#[target_feature(enable = "neon")]
pub(super) fn prep_scaled_neon<const BPC: u32, const FI: usize>(
    tmp: &mut [i16],
    src: &[u8],
    ss: usize,
    w: usize,
    h: usize,
    mx: i32,
    my: i32,
    dx: i32,
    dy: i32,
) {
    if FI == BILIN {
        match w {
            0..=8 => olcekli2_dar_neon::<BPC, true>(&mut [], 0, tmp, src, ss, w, h, mx, my, dx, dy),
            9..=16 => {
                olcekli2_neon::<BPC, true, 16, 4>(&mut [], 0, tmp, src, ss, w, h, mx, my, dx, dy)
            }
            _ => {
                olcekli2_neon::<BPC, true, 128, 32>(&mut [], 0, tmp, src, ss, w, h, mx, my, dx, dy)
            }
        }
        return;
    }
    let f = Filter2d::from_index(FI).unwrap_or(Filter2d::Regular);
    match w {
        0..=8 => olcekli8_dar_neon::<BPC, true>(&mut [], 0, tmp, src, ss, w, h, mx, my, dx, dy, f),
        9..=16 => {
            olcekli8_neon::<BPC, true, 16, 2>(&mut [], 0, tmp, src, ss, w, h, mx, my, dx, dy, f)
        }
        _ => olcekli8_neon::<BPC, true, 128, 16>(&mut [], 0, tmp, src, ss, w, h, mx, my, dx, dy, f),
    }
}

#[cfg(test)]
mod testler {
    use alloc::vec;
    use alloc::vec::Vec;

    use super::{prep_scaled_fn, put_scaled_fn};
    use crate::cpu::{CpuFlags, NeonToken};
    use crate::dsp::mc::{McDsp, olcekli_sozlesmesi, olcekli16_sozlesmesi};
    use crate::frame::BitDepth;

    /// Uç pikseller (yalnız 0 ve en büyük değer: 16 bitlik ara toplamların en kötü hâli) ve
    /// sözleşmenin en kısa kaynağı (8-tap `son_x + 8`, bilinear `son_x + 5` sütun ve satır).
    fn uc_pikseller<const BPC: u32>(bd: BitDepth) {
        let Some(neon) = NeonToken::new(CpuFlags::detect()) else {
            return;
        };
        let bpp = if BPC == 8 { 1 } else { 2 };
        let bm = ((1u32 << BPC) - 1) as u16;
        let sk = McDsp::scalar_for(bd);
        let mut s = 0x2026_1228u32;
        let mut r = move || {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            s
        };
        for fi in 0..10 {
            let ek = if fi == super::BILIN { 5 } else { 8 };
            for w in [2usize, 4, 8, 16, 32, 64, 128] {
                for h in [1usize, 2, 3, 6, 8, 16] {
                    for dx in [1i32, 64, 512, 1024, 1500, 2048] {
                        let (mx, my) = ((r() & 1023) as i32, (r() & 1023) as i32);
                        let dy = [1i32, 1024, 1500, 2048][(r() & 3) as usize];
                        let en = ((mx + dx * (w as i32 - 1)) >> 10) as usize + ek;
                        let boy = ((my + dy * (h as i32 - 1)) >> 10) as usize + ek;
                        // Satır türü: gürültü, hep en büyük, hep 0.
                        let src: Vec<u8> = (0..en * boy)
                            .flat_map(|i| {
                                let ust = match (i / en) % 5 {
                                    0 => true,
                                    1 => false,
                                    _ => r() & 1 == 1,
                                };
                                let p = if ust { bm } else { 0 }.to_le_bytes();
                                p.into_iter().take(bpp)
                            })
                            .collect();
                        let ss = en * bpp;
                        let ds = w * bpp;
                        // Sözleşme sağlanmazsa giriş skalere devreder ve sınama boş geçerdi.
                        let (bilin, n) = (fi == super::BILIN, src.len());
                        assert!(if BPC == 8 {
                            olcekli_sozlesmesi(bilin, n, ss, w, h, mx, my, dx, dy)
                        } else {
                            olcekli16_sozlesmesi(bilin, n, ss, w, h, mx, my, dx, dy, bd, bm)
                        });
                        let (mut a, mut b) = (vec![0u8; ds * h], vec![1u8; ds * h]);
                        sk.mc_scaled[fi](&mut a, ds, &src, ss, w, h, mx, my, dx, dy, bd, bm);
                        put_scaled_fn::<BPC>(neon, fi)(
                            &mut b, ds, &src, ss, w, h, mx, my, dx, dy, bd, bm,
                        );
                        assert_eq!(a, b, "put {fi} {BPC} {w}x{h} {mx} {my} {dx} {dy}");
                        let (mut a, mut b) = (vec![0i16; w * h], vec![1i16; w * h]);
                        sk.mct_scaled[fi](&mut a, &src, ss, w, h, mx, my, dx, dy, bd, bm);
                        prep_scaled_fn::<BPC>(neon, fi)(
                            &mut b, &src, ss, w, h, mx, my, dx, dy, bd, bm,
                        );
                        assert_eq!(a, b, "prep {fi} {BPC} {w}x{h} {mx} {my} {dx} {dy}");
                    }
                }
            }
        }
    }

    #[test]
    fn olcekli_uc_pikseller_ve_en_kisa_kaynak() {
        uc_pikseller::<8>(BitDepth::Eight);
        uc_pikseller::<10>(BitDepth::Ten);
        uc_pikseller::<12>(BitDepth::Twelve);
    }
}
