//! `aarch64` NEON SuperRes yatay büyütme çekirdeği (`resize/resize`, 8 / 10 / 12 bpc).
//!
//! `%100 #![forbid(unsafe_code)]`; tek giriş kapısı `super::giris::mc_resize` üzerinden
//! [`NeonToken`] ile verilir. Aritmetik [`crate::dsp::scalar::resize`] ile bit-aynıdır:
//! çıktı `x` için `t = mx0 + x·dx`; 8 dokunuş `RESIZE_FILTER[(t & 0x3fff) >> 8]`, kaynak
//! `(t >> 14) − 4 + k` (`[0, src_w - 1]` aralığına kırpılır), `(-sum + 64) >> 7` sonucu
//! `[0, (1 << BPC) - 1]` aralığına kırpılır.
//!
//! Konum ve süzgeç bütün satırlarda aynıdır: dış döngü 8 sütunluk blok, iç döngü satır.
//!
//! ## 10 / 12 bpc
//!
//! Toplam 32 bittir. Süzgeçler blok boyunca yazmaçta kalır; iç blokta sütun başına tek
//! yükleme, kenar bloğunda satır içinde kalan pencere + sabit `tbl` dizini.
//!
//! ## 8 bpc: 16 bit toplamın kesinliği
//!
//! `G = −F` olsun (satır toplamı +128). `G`'nin işareti dokunuş sırasına bağlıdır
//! (`− + − + + − + −`), büyüklükler `0..=128`: çarpımlar `u8 × u8 → u16` (`umlal` /
//! `umlsl`) ile birikir; ara taşmalar mod 2¹⁶ olduğundan yalnız son değer önemlidir.
//! 64 satır ve `0..=255` pikseller üzerinde kesin sınırlar:
//!
//! | Toplam | En küçük | En büyük | `i16` |
//! |---|---|---|---|
//! | dokunuş 0..=3 | −5610 | 32640 | sığar |
//! | dokunuş 4..=7 | −5610 | 32640 | sığar |
//! | dokunuş 3 ve 4 birlikte | 0 | 40290 | sığmaz |
//! | sekizi birden | −11220 | 43860 | sığmaz |
//!
//! Bu yüzden iki yarı ayrı biriktirilir ve bir kez doymalı toplanır (`sqadd`). Doyma
//! yalnız gerçek toplam `i16` dışındayken olur; 32767 da daha büyüğü de 255'e, −32768 da
//! daha küçüğü de 0'a gider (`sqrshrun #7`). Tablo koşulları derleme zamanında denetlenir.

#![forbid(unsafe_code)]
#![allow(clippy::too_many_arguments)]

use core::arch::aarch64::{
    int8x16_t, int16x8_t, int32x4_t, uint8x8_t, uint8x16_t, uint16x8_t, vaddq_s8, vcombine_s8,
    vcombine_u8, vcreate_u8, vdup_n_s8, vdupq_n_s8, vdupq_n_s16, vdupq_n_u8, vdupq_n_u16,
    vget_low_s16, vget_low_u8, vmaxq_s8, vminq_s8, vminq_u16, vmlal_high_s16, vmlal_high_u8,
    vmlsl_high_u8, vmlsl_u8, vmull_s16, vmull_u8, vpaddq_s32, vqaddq_s16, vqrshrun_high_n_s32,
    vqrshrun_n_s16, vqrshrun_n_s32, vqtbl1q_u8, vreinterpretq_s8_u8, vreinterpretq_s16_u8,
    vreinterpretq_s16_u16, vreinterpretq_u8_s8, vreinterpretq_u8_u16, vreinterpretq_u8_u32,
    vreinterpretq_u16_u8, vreinterpretq_u32_u16, vzip1q_u8, vzip1q_u16, vzip1q_u32, vzip2q_u16,
    vzip2q_u32,
};

use super::mem::{chunk, chunk_mut, load_i16x8, load_u8x8, load_u8x16, store_u8x8, store_u8x16};
use crate::cpu::NeonToken;
use crate::dsp::resize::ResizeFn;
use crate::dsp::resize_tables::RESIZE_FILTER;

/// `0..8` sütunları için açılmış dizi.
macro_rules! sekiz {
    ($k:ident => $e:expr) => {
        [
            {
                let $k = 0usize;
                $e
            },
            {
                let $k = 1usize;
                $e
            },
            {
                let $k = 2usize;
                $e
            },
            {
                let $k = 3usize;
                $e
            },
            {
                let $k = 4usize;
                $e
            },
            {
                let $k = 5usize;
                $e
            },
            {
                let $k = 6usize;
                $e
            },
            {
                let $k = 7usize;
                $e
            },
        ]
    };
}

/// Bir blokta art arda işlenen en çok satır: komşu blokların paylaştığı satır parçaları L1'den
/// düşmeden yeniden kullanılır.
const SERIT: usize = 32;

/// 8 bpc devrik düzeninde dokunuş sırası: her `q` yazmacı aynı işaretli iki dokunuş taşır
/// (`[0|2]` eksi, `[1|3]` artı, `[4|6]` artı, `[5|7]` eksi).
const SIRA: [usize; 8] = [0, 2, 1, 3, 4, 6, 5, 7];

/// 16 bit tablonun koşulları: işaret düzeni sabit, yarım toplamlar `i16`'ya sığar.
const fn tablo_dar_toplama_uygun() -> bool {
    const ISARET: [i32; 8] = [-1, 1, -1, 1, 1, -1, 1, -1];
    let mut i = 0;
    while i < 64 {
        let mut yari = 0;
        while yari < 2 {
            let mut arti = 0i32;
            let mut eksi = 0i32;
            let mut k = 4 * yari;
            while k < 4 * yari + 4 {
                let g = -(RESIZE_FILTER[i][k] as i32);
                if g * ISARET[k] < 0 {
                    return false;
                }
                if g > 0 {
                    arti += 255 * g;
                } else {
                    eksi += 255 * g;
                }
                k += 1;
            }
            if arti > i16::MAX as i32 || eksi < i16::MIN as i32 {
                return false;
            }
            yari += 1;
        }
        i += 1;
    }
    true
}

const _: () = assert!(tablo_dar_toplama_uygun());

/// `|RESIZE_FILTER|` katsayıları, [`SIRA`] düzeninde (8 bpc).
static BUYUKLUK_U8: [[u8; 8]; 64] = buyukluk_u8();

const fn buyukluk_u8() -> [[u8; 8]; 64] {
    let mut out = [[0u8; 8]; 64];
    let mut i = 0;
    while i < 64 {
        let mut k = 0;
        while k < 8 {
            out[i][k] = RESIZE_FILTER[i][SIRA[k]].unsigned_abs();
            k += 1;
        }
        i += 1;
    }
    out
}

/// `−RESIZE_FILTER` katsayıları `i16` × 8 düzeninde (10 / 12 bpc).
static KATSAYI_I16: [[i16; 8]; 64] = katsayi_i16();

const fn katsayi_i16() -> [[i16; 8]; 64] {
    let mut out = [[0i16; 8]; 64];
    let mut i = 0;
    while i < 64 {
        let mut k = 0;
        while k < 8 {
            out[i][k] = -(RESIZE_FILTER[i][k] as i16);
            k += 1;
        }
        i += 1;
    }
    out
}

/// `resize/resize` (`8 / 10 / 12` bpc) için [`NeonToken`]-kapılı yuva kurucusu.
#[must_use]
pub const fn resize_fn<const BPC: u32>(_neon: NeonToken) -> ResizeFn {
    super::giris::mc_resize::<BPC>
}

/// Sekiz sütunun süzgeç büyüklüklerini devirir: sonuç `[0|2]`, `[1|3]`, `[4|6]`, `[5|7]`
/// dokunuşları, her yarıda 8 sütun.
#[target_feature(enable = "neon")]
#[inline]
fn devrik_katsayi(fil: &[usize; 8]) -> [uint8x16_t; 4] {
    let satir = |j: usize| {
        let r = load_u8x8(&BUYUKLUK_U8[fil[j]]);
        vcombine_u8(r, r)
    };
    let z0 = vreinterpretq_u16_u8(vzip1q_u8(satir(0), satir(1)));
    let z1 = vreinterpretq_u16_u8(vzip1q_u8(satir(2), satir(3)));
    let z2 = vreinterpretq_u16_u8(vzip1q_u8(satir(4), satir(5)));
    let z3 = vreinterpretq_u16_u8(vzip1q_u8(satir(6), satir(7)));
    let a = vreinterpretq_u32_u16(vzip1q_u16(z0, z1));
    let b = vreinterpretq_u32_u16(vzip2q_u16(z0, z1));
    let c = vreinterpretq_u32_u16(vzip1q_u16(z2, z3));
    let e = vreinterpretq_u32_u16(vzip2q_u16(z2, z3));
    [
        vreinterpretq_u8_u32(vzip1q_u32(a, c)),
        vreinterpretq_u8_u32(vzip2q_u32(a, c)),
        vreinterpretq_u8_u32(vzip1q_u32(b, e)),
        vreinterpretq_u8_u32(vzip2q_u32(b, e)),
    ]
}

/// İki dokunuşun pencere dizinleri: `clamp(v + alt | v + ust, 0, tavan)`.
#[target_feature(enable = "neon")]
#[inline]
fn dizin(v: int8x16_t, alt: i8, ust: i8, tavan: int8x16_t) -> uint8x16_t {
    let k = vcombine_s8(vdup_n_s8(alt), vdup_n_s8(ust));
    let i = vmaxq_s8(vaddq_s8(v, k), vdupq_n_s8(0));
    vreinterpretq_u8_s8(vminq_s8(i, tavan))
}

/// 8 çıktının süzgeci. `p` ve `c` sırası: `[0|2]`, `[1|3]`, `[4|6]`, `[5|7]`.
#[target_feature(enable = "neon")]
#[inline]
fn suz8(p: [uint8x16_t; 4], c: [uint8x16_t; 4]) -> uint8x8_t {
    let [p02, p13, p46, p57] = p;
    let [c02, c13, c46, c57] = c;

    let a = vmull_u8(vget_low_u8(p13), vget_low_u8(c13));
    let a = vmlal_high_u8(a, p13, c13);
    let a = vmlsl_u8(a, vget_low_u8(p02), vget_low_u8(c02));
    let a = vmlsl_high_u8(a, p02, c02);

    let b = vmull_u8(vget_low_u8(p46), vget_low_u8(c46));
    let b = vmlal_high_u8(b, p46, c46);
    let b = vmlsl_u8(b, vget_low_u8(p57), vget_low_u8(c57));
    let b = vmlsl_high_u8(b, p57, c57);

    vqrshrun_n_s16::<7>(vqaddq_s16(
        vreinterpretq_s16_u16(a),
        vreinterpretq_s16_u16(b),
    ))
}

/// `n` (1..=8) çıktı baytını `d[x..x + n]` aralığına yazar.
#[target_feature(enable = "neon")]
#[inline]
fn yaz8(d: &mut [u8], x: usize, n: usize, r: uint8x8_t) {
    if n == 8 {
        store_u8x8(chunk_mut::<u8, 8>(d, x), r);
    } else {
        let mut t = [0u8; 8];
        store_u8x8(&mut t, r);
        d[x..x + n].copy_from_slice(&t[..n]);
    }
}

/// 8 bpc gövdesi: turda 8 çıktı, devrik düzen.
#[target_feature(enable = "neon")]
fn buyut8(
    dst: &mut [u8],
    ds: usize,
    src: &[u8],
    ss: usize,
    dst_w: usize,
    h: usize,
    src_w: usize,
    dx: i32,
    mx0: i32,
) {
    let son = src_w as i64 - 1;
    let adim = dx as u32;
    let mut t = mx0 as u64;
    let mut x = 0usize;
    while x < dst_w {
        let n = (dst_w - x).min(8);
        // İlk sütunun 0. dokunuşunun kaynak konumu (−4 ve üstü).
        let w0 = (t >> 14) as i64 - 4;
        let kesir = (t & 0x3fff) as u32;
        let mut fil = [0usize; 8];
        // Sütunların `w0`'a göre kaymaları, bayt başına bir sütun.
        let mut kayma = 0u64;
        for (j, f) in fil.iter_mut().enumerate() {
            let v = kesir + j as u32 * adim;
            *f = ((v >> 8) & 63) as usize;
            kayma |= u64::from((v >> 14) as u8) << (8 * j);
        }
        let c = devrik_katsayi(&fil);

        if (kesir + 7 * adim) >> 14 <= 8 {
            // Bütün dokunuşlar 16 baytlık tek pencerede; kenar kırpması dizinlerdedir.
            let taban = w0.clamp(0, (son - 15).max(0));
            let fark = (w0 - taban).min(15) as i8;
            let tavan = vdupq_n_s8(son.min(15) as i8);
            let k = vcreate_u8(kayma);
            let v = vaddq_s8(vreinterpretq_s8_u8(vcombine_u8(k, k)), vdupq_n_s8(fark));
            let i02 = dizin(v, 0, 2, tavan);
            let i13 = dizin(v, 1, 3, tavan);
            let i46 = dizin(v, 4, 6, tavan);
            let i57 = dizin(v, 5, 7, tavan);
            let o = taban as usize;

            let mut y = 0usize;
            while y < h {
                let s = &src[y * ss..];
                let w = if src_w >= 16 {
                    load_u8x16(chunk::<u8, 16>(s, o))
                } else {
                    let mut p = [0u8; 16];
                    p[..src_w].copy_from_slice(&s[..src_w]);
                    load_u8x16(&p)
                };
                let p = [
                    vqtbl1q_u8(w, i02),
                    vqtbl1q_u8(w, i13),
                    vqtbl1q_u8(w, i46),
                    vqtbl1q_u8(w, i57),
                ];
                yaz8(&mut dst[y * ds..], x, n, suz8(p, c));
                y += 1;
            }
        } else {
            // Geniş adım (büyütme dışı `dx`): pikseller tek tek, devrik sırada toplanır.
            let mut y = 0usize;
            while y < h {
                let s = &src[y * ss..];
                let mut b = [0u8; 64];
                for (satir, &k) in b.as_chunks_mut::<8>().0.iter_mut().zip(&SIRA) {
                    for (j, px) in satir.iter_mut().enumerate() {
                        let v = kesir + j as u32 * adim;
                        let sx = (w0 + i64::from(v >> 14) + k as i64).clamp(0, son);
                        *px = s[sx as usize];
                    }
                }
                let p = [
                    load_u8x16(chunk::<u8, 16>(&b, 0)),
                    load_u8x16(chunk::<u8, 16>(&b, 16)),
                    load_u8x16(chunk::<u8, 16>(&b, 32)),
                    load_u8x16(chunk::<u8, 16>(&b, 48)),
                ];
                yaz8(&mut dst[y * ds..], x, n, suz8(p, c));
                y += 1;
            }
        }
        t += 8 * u64::from(adim);
        x += n;
    }
}

/// Tek çıktı sütununun 8 dokunuşlu kısmi çarpım toplamı (`4 × i32`, 10 / 12 bpc).
#[target_feature(enable = "neon")]
#[inline]
fn carp(p: int16x8_t, f: int16x8_t) -> int32x4_t {
    vmlal_high_s16(vmull_s16(vget_low_s16(p), vget_low_s16(f)), p, f)
}

/// 8 sütunu süzer: `(toplam + 64) >> 7`, `[0, ust]` kırpmalı (alt sınır `sqrshrun`'da).
#[target_feature(enable = "neon")]
#[inline]
fn suz16(p: &[int16x8_t; 8], f: &[int16x8_t; 8], ust: uint16x8_t) -> uint8x16_t {
    let a = vpaddq_s32(
        vpaddq_s32(carp(p[0], f[0]), carp(p[1], f[1])),
        vpaddq_s32(carp(p[2], f[2]), carp(p[3], f[3])),
    );
    let b = vpaddq_s32(
        vpaddq_s32(carp(p[4], f[4]), carp(p[5], f[5])),
        vpaddq_s32(carp(p[6], f[6]), carp(p[7], f[7])),
    );
    let r = vqrshrun_high_n_s32::<7>(vqrshrun_n_s32::<7>(a), b);
    vreinterpretq_u8_u16(vminq_u16(r, ust))
}

/// `n` (1..=8) çıktı pikselini `d[at..at + 2n]` aralığına yazar.
#[target_feature(enable = "neon")]
#[inline]
fn yaz16(d: &mut [u8], at: usize, n: usize, r: uint8x16_t) {
    if n == 8 {
        store_u8x16(chunk_mut::<u8, 16>(d, at), r);
    } else {
        let mut t = [0u8; 16];
        store_u8x16(&mut t, r);
        d[at..at + 2 * n].copy_from_slice(&t[..2 * n]);
    }
}

/// 10 / 12 bpc gövdesi: 32 bit toplam, turda 8 çıktı.
#[target_feature(enable = "neon")]
fn buyut16<const BPC: u32>(
    dst: &mut [u8],
    ds: usize,
    src: &[u8],
    ss: usize,
    dst_w: usize,
    h: usize,
    src_w: usize,
    dx: i32,
    mx0: i32,
) {
    if src_w >= 8 {
        bloklar16::<BPC>(dst, ds, src, ss, dst_w, h, src_w, dx, mx0);
        return;
    }
    // Dar kaynak: son pikseli 8'e yinelemek `[0, src_w - 1]` kırpmasıyla aynı sonucu verir.
    for y in 0..h {
        let s = &src[y * ss..][..2 * src_w];
        let mut t = [0u8; 16];
        for (i, p) in t.as_chunks_mut::<2>().0.iter_mut().enumerate() {
            p.copy_from_slice(&s[2 * i.min(src_w - 1)..][..2]);
        }
        bloklar16::<BPC>(&mut dst[y * ds..], ds, &t, 16, dst_w, 1, 8, dx, mx0);
    }
}

/// Blok döngüsü; `src_w >= 8`.
#[target_feature(enable = "neon")]
#[inline]
fn bloklar16<const BPC: u32>(
    dst: &mut [u8],
    ds: usize,
    src: &[u8],
    ss: usize,
    dst_w: usize,
    h: usize,
    src_w: usize,
    dx: i32,
    mx0: i32,
) {
    let vmax = vdupq_n_u16(((1u32 << BPC) - 1) as u16);
    let son = src_w as i64 - 1;
    let adim = dx as u64;
    // Sütun başına dilim boyu: satır döngüsündeki sınır denetimi hepsi için aynı.
    let boy = (h - 1) * ss + 16;
    let mut t = mx0 as u64;
    let mut x = 0usize;
    while x < dst_w {
        let n = (dst_w - x).min(8);
        let mut bas = [0i64; 8];
        let mut f = [vdupq_n_s16(0); 8];
        for (k, (b, c)) in bas.iter_mut().zip(f.iter_mut()).enumerate() {
            // Kuyrukta fazla sütunlar son geçerli sütunu yineler.
            let v = t + k.min(n - 1) as u64 * adim;
            *b = (v >> 14) as i64 - 4;
            *c = load_i16x8(&KATSAYI_I16[((v >> 8) & 63) as usize]);
        }
        t += 8 * adim;
        // Satır içinde kalan 8 piksellik pencere: iç blokta `bas`'ın kendisi.
        let yer = |k: usize| bas[k].clamp(0, src_w as i64 - 8);
        let c: [&[u8]; 8] = sekiz!(k => &src[2 * yer(k) as usize..][..boy]);
        let mut at = 0usize;
        let mut d_at = 2 * x;
        // Konumlar azalmaz: uçlar bütün bloğu sınırlar.
        if bas[0] >= 0 && bas[7] + 7 <= son {
            for _ in 0..h {
                let p = sekiz!(k => vreinterpretq_s16_u8(load_u8x16(chunk(c[k], at))));
                yaz16(dst, d_at, n, suz16(&p, &f, vmax));
                at = at.wrapping_add(ss);
                d_at = d_at.wrapping_add(ds);
            }
        } else {
            let mut dizin = [vdupq_n_u8(0); 8];
            for (k, q) in dizin.iter_mut().enumerate() {
                let mut b = [0u8; 16];
                for (i, p) in b.as_chunks_mut::<2>().0.iter_mut().enumerate() {
                    let r = ((bas[k] + i as i64).clamp(0, son) - yer(k)) as u8;
                    *p = [2 * r, 2 * r + 1];
                }
                *q = load_u8x16(&b);
            }
            for _ in 0..h {
                let p = sekiz!(k => vreinterpretq_s16_u8(vqtbl1q_u8(
                    load_u8x16(chunk(c[k], at)),
                    dizin[k],
                )));
                yaz16(dst, d_at, n, suz16(&p, &f, vmax));
                at = at.wrapping_add(ss);
                d_at = d_at.wrapping_add(ds);
            }
        }
        x += n;
    }
}

/// 8 / 10 / 12 bpc NEON yatay SuperRes büyütme gövdesi.
///
/// Sözleşme (`buyutme_sozlesmesi` / `buyutme16_sozlesmesi`) çağıran köprüde denetlenmiştir.
#[target_feature(enable = "neon")]
pub(super) fn resize_neon<const BPC: u32>(
    dst: &mut [u8],
    ds: usize,
    src: &[u8],
    ss: usize,
    dst_w: usize,
    h: usize,
    src_w: usize,
    dx: i32,
    mx0: i32,
) {
    let mut y = 0usize;
    while y < h {
        let (d, s, n) = (&mut dst[y * ds..], &src[y * ss..], (h - y).min(SERIT));
        if BPC == 8 {
            buyut8(d, ds, s, ss, dst_w, n, src_w, dx, mx0);
        } else {
            buyut16::<BPC>(d, ds, s, ss, dst_w, n, src_w, dx, mx0);
        }
        y += n;
    }
}

#[cfg(all(test, feature = "std"))]
mod sinir_testi {
    use crate::cpu::CpuFlags;
    use crate::dsp::DspDispatch;
    use crate::dsp::resize::{ResizeBitDepth, scalar_for};
    use crate::frame::BitDepth;
    use alloc::vec;
    use alloc::vec::Vec;

    /// Yol sınırları skalerle aynı: `dx` uçları (8 bpc tek pencere eşiği 18724 / 18725 ve hemen
    /// üstü dahil), dar kaynak, bütün kuyruk boyları, şerit sınırı; piksellerin yarısı 0 / en
    /// büyük, yarısı rastgele. Kaynak ve hedef sözleşmenin en kısa boyundadır; hedefin satır
    /// dolgusu da karşılaştırılır.
    #[test]
    #[cfg_attr(miri, ignore)]
    fn resize_yol_sinirlari_skalerle_ayni() {
        let d = DspDispatch::select(CpuFlags::detect());
        let derinlik = [
            (8u32, BitDepth::Eight, ResizeBitDepth::B8),
            (10, BitDepth::Ten, ResizeBitDepth::B10),
            (12, BitDepth::Twelve, ResizeBitDepth::B12),
        ];
        let mut x: u64 = 0x5253_5a31;
        for (bpc, bd, rbd) in derinlik {
            let bpp = if bpc == 8 { 1 } else { 2 };
            let (neon, skaler) = (d.for_bit_depth(bd).resize(), scalar_for(rbd));
            assert!(
                !core::ptr::fn_addr_eq(neon, skaler),
                "NEON yuvası kurulmamış: bpc {bpc}"
            );
            for dx in [1, 8192, 11000, 16384, 18724, 18725, 20000, 32768, 1 << 16] {
                for src_w in [1usize, 2, 3, 7, 8, 9, 15, 16, 17, 40] {
                    for h in [1usize, 2, super::SERIT, super::SERIT + 1] {
                        let ss = (src_w + 5) * bpp;
                        let mut src: Vec<u8> = Vec::new();
                        for _ in 0..(h * (src_w + 5) - 5) {
                            x ^= x << 13;
                            x ^= x >> 7;
                            x ^= x << 17;
                            let v = match x >> 62 {
                                0 => 0u16,
                                1 => (1 << bpc) - 1,
                                _ => (x >> 16) as u16 & ((1 << bpc) - 1),
                            };
                            src.extend_from_slice(&v.to_le_bytes()[..bpp]);
                        }
                        for dst_w in [1usize, 2, 3, 4, 5, 6, 7, 8, 9, 23, 64] {
                            for mx0 in [0, 255, 8192, 0x3fff] {
                                let ds = (dst_w + 3) * bpp;
                                let kos = |f: super::ResizeFn| {
                                    let mut a = vec![0xA5u8; (h - 1) * ds + dst_w * bpp];
                                    f(&mut a, ds, &src, ss, dst_w, h, src_w, dx, mx0, rbd);
                                    a
                                };
                                assert!(
                                    kos(neon) == kos(skaler),
                                    "bpc {bpc} dx {dx} mx0 {mx0} src_w {src_w} dst_w {dst_w} h {h}"
                                );
                            }
                        }
                    }
                }
            }
        }
    }
}
