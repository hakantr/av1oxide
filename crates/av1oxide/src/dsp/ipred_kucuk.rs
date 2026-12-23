//! 8 bpc küçük blok (`w ≤ 8`) DC / VERT / HOR / LEFT_DC / TOP_DC / DC_128 hızlı yolu.
//!
//! Yoğun intra akışlarda (ör. argon `test42333`, 8K, çoğu blok 4×4) tahmin çağrılarının
//! çoğu bu kiplerdedir. Bu boyutta iş çok küçüktür (dav1d `ipred_avx512.asm` `.w4` dalı
//! ~20 µop); asıl maliyet girişin kendisidir: genel `angular_sozlesmesi` denetimi,
//! bayt döngüsüyle kenar toplamı ve ağır gövdenin yazmaç kaydı. Bu yol girişin en başında,
//! sözleşmeden ve ISA çekirdeğinden önce çalışır:
//!
//! - Kenar toplamı SWAR ile: 8 bayt `u64` içinde bayt çiftlerine, sonra tek çarpmayla
//!   tek toplama indirgenir (döngü yok).
//! - Satırlar `u32` / `u64` desen saklamasıyla yazılır.
//! - Bütün erişimler güvenli `get` / `first_chunk` ile yapılır. Herhangi bir sınır tutmazsa
//!   `false` döner ve çağıran olağan (sözleşmeli) yola gider; panik yolu yoktur.
//!
//! **Eşdeğerlik:** kabul koşulları, bu kipler için `angular_sozlesmesi::<8>`'in istediklerinin
//! aynısıdır (bit derinliği 8, `bitdepth_max = 255`, geçerli blok boyutu, `kenar_okuma_araligi`
//! okuma aralığı, `dst_stride ≥ w`, hedef bölge sonu). Hızlı yolun kabul ettiği her girdi eski
//! yolda da sözleşmeyi geçer; değer formülleri dav1d `ipred_tmpl.c` (`dc_gen`, `splat_dc`,
//! `ipred_v`, `ipred_h`) ile aynıdır, sonuç bit düzeyinde aynıdır.

#![forbid(unsafe_code)]

use crate::dsp::ipred::{Edge, IntraPredMode};
use crate::frame::BitDepth;

/// 8 baytın (`u64`, küçük sonlu) toplamı: bayt çiftleri `u16` şeritlerine (≤ 510), sonra
/// tek çarpmayla üst şeritte birikir (≤ 2040).
#[inline(always)]
const fn topla8(x: u64) -> u32 {
    let t = (x & 0x00ff_00ff_00ff_00ff) + ((x >> 8) & 0x00ff_00ff_00ff_00ff);
    (t.wrapping_mul(0x0001_0001_0001_0001) >> 48) as u32
}

/// `b[at..at + n]` baytlarının toplamı (`n ∈ {4, 8}`); aralık dışıysa `None`.
#[inline(always)]
fn kenar_topla(b: &[u8], at: usize, n: usize) -> Option<u32> {
    let s = b.get(at..)?;
    if n == 4 {
        Some(topla8(u64::from(u32::from_le_bytes(
            *s.first_chunk::<4>()?,
        ))))
    } else {
        Some(topla8(u64::from_le_bytes(*s.first_chunk::<8>()?)))
    }
}

/// `h` satıra, satır başına `W` baytlık sabit deseni yazar (`h ≥ 1`; `bolge` son satırın
/// `W`. baytında biter).
#[inline(always)]
fn yay<const W: usize>(bolge: &mut [u8], stride: usize, h: usize, desen: [u8; W]) {
    let mut kalan = bolge;
    for _ in 1..h {
        let Some((satir, alt)) = kalan.split_at_mut_checked(stride) else {
            return;
        };
        if let Some(d) = satir.first_chunk_mut::<W>() {
            *d = desen;
        }
        kalan = alt;
    }
    if let Some(d) = kalan.first_chunk_mut::<W>() {
        *d = desen;
    }
}

/// 4×4 DC: küçük bloklu akışlarda tahmin çağrılarının büyük çoğunluğu. Sol (4) + köşe +
/// üst (4) tek 9 baytlık pencereden okunur, dört satır döngüsüz yazılır. Pencere ya da
/// hedef sığmazsa hiçbir şey yazmadan `false`.
#[inline(always)]
fn dc_4x4(dst: &mut [u8], stride: usize, edge: Edge<'_>) -> bool {
    let pencere = edge
        .topleft
        .checked_sub(4)
        .and_then(|bas| edge.bytes.get(bas..))
        .and_then(|b| b.first_chunk::<9>());
    // İki dörtlü dizi olarak okunur: bayt bayt açılınca LLVM sekiz ayrı yükleme üretiyor.
    let Some((sol, [_, ust @ ..])) = pencere.and_then(|p| p.split_first_chunk::<4>()) else {
        return false;
    };
    let Some(ust) = ust.first_chunk::<4>() else {
        return false;
    };
    let (sol, ust) = (u32::from_le_bytes(*sol), u32::from_le_bytes(*ust));
    let toplam = topla8(u64::from(sol) | (u64::from(ust) << 32));
    let desen = [((toplam + 4) >> 3) as u8; 4];
    let Some((s0, kalan)) = dst.split_at_mut_checked(stride) else {
        return false;
    };
    let Some((s1, kalan)) = kalan.split_at_mut_checked(stride) else {
        return false;
    };
    let Some((s2, s3)) = kalan.split_at_mut_checked(stride) else {
        return false;
    };
    let (Some(d0), Some(d1), Some(d2), Some(d3)) = (
        s0.first_chunk_mut::<4>(),
        s1.first_chunk_mut::<4>(),
        s2.first_chunk_mut::<4>(),
        s3.first_chunk_mut::<4>(),
    ) else {
        return false;
    };
    *d0 = desen;
    *d1 = desen;
    *d2 = desen;
    *d3 = desen;
    true
}

/// Tek bayt değeri satır boyunca yayar (`w ∈ {4, 8}`).
#[inline(always)]
fn yay_dc(bolge: &mut [u8], stride: usize, w: usize, h: usize, dc: u8) {
    if w == 4 {
        yay::<4>(bolge, stride, h, [dc; 4]);
    } else {
        yay::<8>(bolge, stride, h, [dc; 8]);
    }
}

/// Küçük blok hızlı yolu; yazdıysa `true`, aksi hâlde (kip/boyut kapsam dışı ya da sınırlar
/// tutmuyor) hiçbir şey yazmadan `false`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn kucuk_8b(
    mode: IntraPredMode,
    dst: &mut [u8],
    dst_stride: usize,
    edge: Edge<'_>,
    w: usize,
    h: usize,
    bit_depth: BitDepth,
    bitdepth_max: u16,
) -> bool {
    // 4×4 DC: kabul koşulları genel küçük blok yolununkiyle aynı (`dst_stride ≥ 4`'ü ilk üç
    // satırın 4 baytlık penceresi denetler).
    if matches!(mode, IntraPredMode::Dc) && w == 4 && h == 4 {
        return bit_depth == BitDepth::Eight
            && bitdepth_max == 255
            && dc_4x4(dst, dst_stride, edge);
    }
    // Kapsam: `w ∈ {4, 8}`; DC ve LEFT_DC'de `h ∈ {4, 8}`, diğerlerinde `h ≤ 4·w` (geçerli
    // blok boyutu: ikinin kuvveti, `4 ≤ h ≤ 64`, en-boy oranı ≤ 4).
    let h_tamam = h.is_power_of_two() && h >= 4;
    let kapsam = match mode {
        IntraPredMode::Dc | IntraPredMode::LeftDc => h <= 8,
        IntraPredMode::Vert | IntraPredMode::Hor | IntraPredMode::TopDc | IntraPredMode::Dc128 => {
            h <= 4 * w
        }
        _ => false,
    };
    if !(kapsam && h_tamam && (w == 4 || w == 8))
        || bit_depth != BitDepth::Eight
        || bitdepth_max != 255
        || dst_stride < w
    {
        return false;
    }
    // `kenar_okuma_araligi`: geri okuma (sol sütun) ve ileri okuma (üst satır) uzunlukları;
    // sözleşme `topleft ≥ geri` ve `len ≥ topleft + ileri + 1` ister.
    let (geri, ileri) = match mode {
        IntraPredMode::Dc => (h, w),
        IntraPredMode::Vert | IntraPredMode::TopDc => (0, w),
        IntraPredMode::Hor | IntraPredMode::LeftDc => (h, 0),
        _ => (0, 0),
    };
    let tl = edge.topleft;
    let b = edge.bytes;
    if tl < geri || b.len() <= tl + ileri {
        return false;
    }
    let Some(son) = (h - 1)
        .checked_mul(dst_stride)
        .and_then(|n| n.checked_add(w))
    else {
        return false;
    };
    let Some(bolge) = dst.get_mut(..son) else {
        return false;
    };
    match mode {
        IntraPredMode::Dc => {
            let (Some(ust), Some(sol)) = (kenar_topla(b, tl + 1, w), kenar_topla(b, tl - h, h))
            else {
                return false;
            };
            let mut dc = (ust + sol + ((w + h) as u32 >> 1)) >> (w + h).trailing_zeros();
            if w != h {
                dc = ((u64::from(dc) * 0x5556) >> 16) as u32;
            }
            yay_dc(bolge, dst_stride, w, h, dc as u8);
        }
        IntraPredMode::LeftDc => {
            let Some(sol) = kenar_topla(b, tl - h, h) else {
                return false;
            };
            let dc = (sol + (h as u32 >> 1)) >> h.trailing_zeros();
            yay_dc(bolge, dst_stride, w, h, dc as u8);
        }
        IntraPredMode::TopDc => {
            let Some(ust) = kenar_topla(b, tl + 1, w) else {
                return false;
            };
            let dc = (ust + (w as u32 >> 1)) >> w.trailing_zeros();
            yay_dc(bolge, dst_stride, w, h, dc as u8);
        }
        IntraPredMode::Dc128 => yay_dc(bolge, dst_stride, w, h, 128),
        IntraPredMode::Vert => {
            let Some(ust) = b.get(tl + 1..) else {
                return false;
            };
            if w == 4 {
                let Some(&desen) = ust.first_chunk::<4>() else {
                    return false;
                };
                yay::<4>(bolge, dst_stride, h, desen);
            } else {
                let Some(&desen) = ust.first_chunk::<8>() else {
                    return false;
                };
                yay::<8>(bolge, dst_stride, h, desen);
            }
        }
        IntraPredMode::Hor => {
            // `y`. satır `b[tl - 1 - y]` ile dolar; sol sütun `b[tl - h .. tl]` (ters sıra).
            let Some(sol) = b.get(tl - h..tl) else {
                return false;
            };
            for (satir, &v) in bolge.chunks_mut(dst_stride).zip(sol.iter().rev()) {
                if w == 4 {
                    if let Some(d) = satir.first_chunk_mut::<4>() {
                        *d = [v; 4];
                    }
                } else if let Some(d) = satir.first_chunk_mut::<8>() {
                    *d = [v; 8];
                }
            }
        }
        _ => return false,
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dsp::scalar::ipred::intra_pred;

    /// Hızlı yol, kapsadığı her kip/boyutta skaler genel gövdeyle bit düzeyinde aynıdır ve
    /// kapsam dışında hiçbir şey yazmaz.
    #[test]
    fn skaler_baslangicla_ayni() {
        let kipler = [
            IntraPredMode::Dc,
            IntraPredMode::Vert,
            IntraPredMode::Hor,
            IntraPredMode::LeftDc,
            IntraPredMode::TopDc,
            IntraPredMode::Dc128,
            IntraPredMode::Paeth,
        ];
        let mut tohum = 0x1234_5678_u32;
        let mut rnd = || {
            tohum ^= tohum << 13;
            tohum ^= tohum >> 17;
            tohum ^= tohum << 5;
            tohum
        };
        for &kip in &kipler {
            for (w, h) in [
                (4, 4),
                (4, 8),
                (8, 4),
                (8, 8),
                (4, 16),
                (8, 16),
                (8, 32),
                (16, 16),
            ] {
                for _ in 0..50 {
                    let mut kenar = [0u8; 160];
                    for v in &mut kenar {
                        *v = rnd() as u8;
                    }
                    let e = Edge::new(&kenar, 80);
                    let stride = 40;
                    let mut a = [0xa5u8; 40 * 33];
                    let mut r = a;
                    let yazdi = kucuk_8b(kip, &mut a, stride, e, w, h, BitDepth::Eight, 255);
                    let beklenen = match kip {
                        IntraPredMode::Dc | IntraPredMode::LeftDc => w <= 8 && h <= 8,
                        IntraPredMode::Paeth => false,
                        _ => w <= 8 && h <= 4 * w,
                    };
                    assert_eq!(yazdi, beklenen, "{kip:?} {w}x{h}");
                    if yazdi {
                        // Başvuru: skaler genel gövde (skaler giriş artık bu hızlı yolu
                        // kendisi kullandığından tablo üzerinden değil, doğrudan).
                        intra_pred::<8>(
                            kip,
                            &mut r,
                            stride,
                            e,
                            w,
                            h,
                            0,
                            w,
                            h,
                            BitDepth::Eight,
                            255,
                        );
                        assert_eq!(a, r, "{kip:?} {w}x{h}");
                    } else {
                        assert!(a.iter().all(|&v| v == 0xa5));
                    }
                }
            }
        }
    }

    /// 4×4 DC yolu: tam sığan pencere / hedefte yazar, bir bayt eksikte ve kapsam dışı
    /// parametrelerde hiçbir şey yazmadan `false` döner.
    #[test]
    fn dc_4x4_sinirlari() {
        let kenar = [10u8, 20, 30, 41, 255, 50, 60, 70, 80, 99];
        // (10 + 20 + 30 + 41 + 50 + 60 + 70 + 80 + 4) >> 3 = 365 >> 3 = 45
        let kos = |uz: usize, tl: usize, n: usize, stride: usize, bd: BitDepth, enb: u16| {
            let mut dst = [0u8; 40];
            let e = Edge::new(&kenar[..uz], tl);
            let y = kucuk_8b(IntraPredMode::Dc, &mut dst[..n], stride, e, 4, 4, bd, enb);
            if !y {
                assert!(dst.iter().all(|&v| v == 0), "{uz} {tl} {n} {stride}");
            }
            (y, dst)
        };
        let (y, dst) = kos(9, 4, 28, 8, BitDepth::Eight, 255);
        assert!(y);
        for (i, &v) in dst.iter().enumerate() {
            let ic = i < 28 && i % 8 < 4;
            assert_eq!(v, if ic { 45 } else { 0 }, "{i}");
        }
        for (uz, tl, n, stride) in [
            (8, 4, 28, 8),
            (9, 3, 28, 8),
            (9, 5, 28, 8),
            (9, 4, 27, 8),
            (9, 4, 28, 3),
        ] {
            assert!(
                !kos(uz, tl, n, stride, BitDepth::Eight, 255).0,
                "{uz} {tl} {n} {stride}"
            );
        }
        assert!(!kos(9, 4, 28, 8, BitDepth::Ten, 255).0);
        assert!(!kos(9, 4, 28, 8, BitDepth::Eight, 1023).0);
    }

    /// Sınır tutmazsa (kenar ya da hedef kısa) yazmadan `false` döner.
    #[test]
    fn sinir_disi_yazmaz() {
        let kenar = [7u8; 16];
        let mut dst = [0u8; 64];
        // Sol sütun için `topleft ≥ h` gerekir.
        assert!(!kucuk_8b(
            IntraPredMode::Dc,
            &mut dst,
            8,
            Edge::new(&kenar, 2),
            4,
            4,
            BitDepth::Eight,
            255
        ));
        // Üst satır için `len > topleft + w`.
        assert!(!kucuk_8b(
            IntraPredMode::Vert,
            &mut dst,
            8,
            Edge::new(&kenar, 12),
            4,
            4,
            BitDepth::Eight,
            255
        ));
        // Hedef bölge kısa.
        assert!(!kucuk_8b(
            IntraPredMode::Dc128,
            &mut dst[..20],
            8,
            Edge::new(&kenar, 8),
            4,
            4,
            BitDepth::Eight,
            255
        ));
        // 10 bit kapsam dışı.
        assert!(!kucuk_8b(
            IntraPredMode::Dc128,
            &mut dst,
            8,
            Edge::new(&kenar, 8),
            4,
            4,
            BitDepth::Ten,
            1023
        ));
        assert!(dst.iter().all(|&v| v == 0));
    }
}
