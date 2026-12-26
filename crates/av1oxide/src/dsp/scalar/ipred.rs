//! Skaler intra tahmin çekirdekleri — S2b.2.
//!
//! Bu modül dav1d'nin **C yolunu** (`src/ipred_tmpl.c` + `src/pal.c`, asm
//! olmadan) bit-exact yeniden gerçekleştirir. Üst düzey sözleşme, mod
//! numaralandırması, kenar okuma aralıkları ve kaynak satır eşlemesi
//! [`crate::dsp::ipred`] belgesindedir; burada yalnız gövde ve aritmetik
//! ayrıntıları vardır.
//!
//! ## `const` generic monomorfizasyon
//!
//! dav1d her bit derinliği için `BITDEPTH=8` ve `BITDEPTH=16` olmak üzere
//! **iki kez** derlenir (`src/ipred_tmpl.c`); 10 ve 12-bit aynı 16bpc gövdesini
//! `bitdepth_max` ile paylaşır. Bu port aynı ayrımı `const HIGHBD: bool` ile
//! yapar: [`dispatch`] 8-bit'te `false`, 10/12-bit'te `true` monomorfizasyonunu
//! seçer. Böylece sıcak yol tek bir sabit dallanma taşır ve `u16` depolama
//! yalnız 16bpc'de okunur (`include/common/bitdepth.h:44-82`).
//!
//! ## Tanımlı aritmetik
//!
//! C'deki `int` taşması/kaydırması tanımsız davranıştır. Burada pikseller ve
//! kenar tamponları `i16` (geçerli piksel en çok 4095), çarpım toplamları `i32`
//! tutulur; 16 bitte kalan her toplamın sınırı yerinde yazılıdır. Geçerli AV1
//! piksel/açı aralığında sonuç C ile bit-aynıdır. Piksel yazımı C'deki `pixel = (pixel) x` dönüşümü gibi
//! **kırparak** yazar (`x as u8` / `(x as u16)`); `iclip_pixel` açıkça
//! `[0, bitdepth_max]` aralığına kırpar.
//!
//! ## Açı bayrakları
//!
//! `angle & 511` temel açı; `(angle >> 9) & 1` yumuşak blok; `angle >> 10`
//! (sıfırdan farklıysa) kenar filtresi/upsample etkin. Kaynak:
//! `src/ipred_tmpl.c:409-412` (Z1), `462-466` (Z2), `542-546` (Z3).
//!
//! ## AK/AC ve palette
//!
//! `cfl_ac[3]` biçimleri `ss_hor`/`ss_ver` ile ayrılır (`src/ipred_tmpl.c:672-740`);
//! `cfl_pred` DC üretimi `src/ipred_tmpl.c:96-137, 207-226` ile aynıdır;
//! `pal_pred` iki nibble'ı iki piksele açar (`src/ipred_tmpl.c:723-735`).
//! `pal_idx_finish` [`crate::dsp::scalar::pal`] içindedir.

#![forbid(unsafe_code)]
// Mekanik dav1d portu: döngü indeksleri C'deki gibi açıkça kullanılır ve
// çekirdek imzaları dav1d `decl_*` sözleşmesiyle birebir aynı sayıda
// parametre taşır (ADR-0003).
#![allow(clippy::needless_range_loop)]

use crate::dsp::ipred::{CflPredMode, Edge, IntraPredMode};
use crate::dsp::ipred_tables::{DR_INTRA_DERIVATIVE, FILTER_INTRA_TAPS, SM_WEIGHTS};
use crate::frame::{BitDepth, ChromaFormat};

/// En büyük blok kenarı (AV1 tx üst sınırı).
const MAX_DIM: usize = 64;

/// Yerel kenar tamponunun uzunluğu: dav1d'nin 257 pikselik `scratch.edge`
/// (`src/internal.h:438`) ile aynı bütçe; yerel dizilerde `TMP_BASE`
/// çevresinde indekslenir.
const TMP_LEN: usize = 257;

/// Yerel kenar tamponunda sol-üst pikselin konumu (dav1d `edge + 128`).
const TMP_BASE: usize = 128;

/// `dav1d_filter_intra_taps` x86 yerleşiminde çıktı başına katsayı adımı
/// (`src/ipred_tmpl.c:586-601`: `FLT_INCR 2`).
const FLT_INCR: usize = 2;

#[inline(always)]
const fn pixel_bytes<const HIGHBD: bool>() -> usize {
    if HIGHBD { 2 } else { 1 }
}

#[inline(always)]
fn clip_isize(value: isize, low: isize, high: isize) -> isize {
    value.max(low).min(high)
}

/// F3c: `BPC` bit derinliğinin en büyük piksel değeri (derleme zamanı sabiti).
#[inline(always)]
const fn bpc_max<const BPC: u32>() -> u32 {
    (1u32 << BPC) - 1
}

#[inline(always)]
fn clip_pixel(value: i32, bitdepth_max: i32) -> i32 {
    value.max(0).min(bitdepth_max)
}

#[inline(always)]
fn read_edge<const HIGHBD: bool>(edge: Edge<'_>, relative: isize) -> i32 {
    let offset = edge.topleft as isize + relative * pixel_bytes::<HIGHBD>() as isize;
    debug_assert!(offset >= 0);
    let offset = offset as usize;
    if HIGHBD {
        i32::from(u16::from_le_bytes([
            edge.bytes[offset],
            edge.bytes[offset + 1],
        ]))
    } else {
        i32::from(edge.bytes[offset])
    }
}

/// Bir pikselin baytları (`i16`: geçerli piksel en çok 4095'tir).
#[inline(always)]
fn piksel<const HIGHBD: bool>(p: &[u8]) -> i16 {
    if HIGHBD {
        i16::from_le_bytes([p[0], p[1]])
    } else {
        i16::from(p[0])
    }
}

/// `edge` üzerinde `relative` konumundan başlayan `n` pikselin baytları.
#[inline(always)]
fn kenar<'a, const HIGHBD: bool>(edge: Edge<'a>, relative: isize, n: usize) -> &'a [u8] {
    let bytes = pixel_bytes::<HIGHBD>();
    let ilk = edge.topleft as isize + relative * bytes as isize;
    debug_assert!(ilk >= 0);
    &edge.bytes[ilk as usize..][..n * bytes]
}

/// `edge` üzerinde `relative` konumundan başlayan `out.len()` pikseli `out`a açar.
#[inline(always)]
fn kenar_ac<const HIGHBD: bool>(out: &mut [i16], edge: Edge<'_>, relative: isize) {
    let k = kenar::<HIGHBD>(edge, relative, out.len());
    if HIGHBD {
        for (o, p) in out.iter_mut().zip(k.as_chunks::<2>().0) {
            *o = i16::from_le_bytes(*p);
        }
    } else {
        for (o, &p) in out.iter_mut().zip(k) {
            *o = i16::from(p);
        }
    }
}

/// Hedefin `y` satırında `x`ten başlayan `n` pikselin baytları.
#[inline(always)]
fn satir<const HIGHBD: bool>(
    dst: &mut [u8],
    stride: usize,
    y: usize,
    x: usize,
    n: usize,
) -> &mut [u8] {
    let bytes = pixel_bytes::<HIGHBD>();
    &mut dst[y * stride + x * bytes..][..n * bytes]
}

/// `it`in değerlerini `satir`a sırayla yazar (`pixel = (pixel) x`: kırparak).
#[inline(always)]
fn yaz<const HIGHBD: bool>(satir: &mut [u8], it: impl Iterator<Item = i32>) {
    if HIGHBD {
        for (o, v) in satir.as_chunks_mut::<2>().0.iter_mut().zip(it) {
            *o = (v as u16).to_le_bytes();
        }
    } else {
        for (o, v) in satir.iter_mut().zip(it) {
            *o = v as u8;
        }
    }
}

/// `satir`ı tek değerle doldurur.
#[inline(always)]
fn doldur<const HIGHBD: bool>(satir: &mut [u8], v: i32) {
    if HIGHBD {
        satir.as_chunks_mut::<2>().0.fill((v as u16).to_le_bytes());
    } else {
        satir.fill(v as u8);
    }
}

/// `(a · (64 − frac) + b · frac + 32) >> 6`. 8 bitte toplam `255 · 64 + 32 < 2^15`tir.
#[inline(always)]
fn karistir<const HIGHBD: bool>(a: i16, b: i16, frac: i16) -> i32 {
    let ters = 64 - frac;
    if HIGHBD {
        (i32::from(a) * i32::from(ters) + i32::from(b) * i32::from(frac) + 32) >> 6
    } else {
        i32::from(
            a.wrapping_mul(ters)
                .wrapping_add(b.wrapping_mul(frac))
                .wrapping_add(32)
                >> 6,
        )
    }
}

/// `get_filter_strength` (`src/ipred_tmpl.c:333-368`).
#[must_use]
fn get_filter_strength(wh: usize, angle: usize, is_sm: bool) -> usize {
    if is_sm {
        if wh <= 8 {
            if angle >= 64 {
                return 2;
            }
            if angle >= 40 {
                return 1;
            }
        } else if wh <= 16 {
            if angle >= 48 {
                return 2;
            }
            if angle >= 20 {
                return 1;
            }
        } else if wh <= 24 {
            if angle >= 4 {
                return 3;
            }
        } else {
            return 3;
        }
    } else if wh <= 8 {
        if angle >= 56 {
            return 1;
        }
    } else if wh <= 16 {
        if angle >= 40 {
            return 1;
        }
    } else if wh <= 24 {
        if angle >= 32 {
            return 3;
        }
        if angle >= 16 {
            return 2;
        }
        if angle >= 8 {
            return 1;
        }
    } else if wh <= 32 {
        if angle >= 32 {
            return 3;
        }
        if angle >= 4 {
            return 2;
        }
        return 1;
    } else {
        return 3;
    }
    0
}

/// `get_upsample` (`src/ipred_tmpl.c:396-398`): `angle < 40 && wh <= 16>>is_sm`.
#[must_use]
fn get_upsample(wh: usize, angle: usize, is_sm: bool) -> bool {
    angle < 40 && wh <= (16 >> usize::from(is_sm))
}

/// `angle` parametresinin çözümlenmiş biçimi (temel açı + iki bayrak).
#[derive(Clone, Copy)]
struct AngleFlags {
    angle: usize,
    is_sm: bool,
    enable: bool,
}

#[must_use]
fn parse_angle(angle: usize) -> AngleFlags {
    AngleFlags {
        angle: angle & 511,
        is_sm: (angle >> 9) & 1 == 1,
        enable: angle >> 10 != 0,
    }
}

/// Bir açısal kenarın en uzun hâli (`w + h`) ile süzgecin iki yandaki ikişer komşusu.
const PENCERE_LEN: usize = 2 * MAX_DIM + 4;

/// `g[k] = edge[in_base + clip(k − geri, from, to − 1)]`: süzgeç penceresi, uçları yinelenmiş.
#[inline(always)]
fn pencere_ac<const HIGHBD: bool>(
    g: &mut [i16],
    geri: isize,
    edge: Edge<'_>,
    in_base: isize,
    from: isize,
    to: isize,
) {
    let n = g.len();
    let bas = clip_isize(from + geri, 0, n as isize) as usize;
    let son = clip_isize(to + geri, bas as isize, n as isize) as usize;
    kenar_ac::<HIGHBD>(&mut g[bas..son], edge, in_base + bas as isize - geri);
    if bas > 0 {
        g[..bas].fill(read_edge::<HIGHBD>(edge, in_base + from) as i16);
    }
    if son < n {
        g[son..].fill(read_edge::<HIGHBD>(edge, in_base + to - 1) as i16);
    }
}

/// `filter_edge` (`src/ipred_tmpl.c:370-394`).
///
/// `out[i]`, `edge` üzerinde `in_base + i` konumuna karşılık gelir; ilk
/// `min(sz, lim_from)` örnek kopyalanır, `min(lim_to, sz)`'e kadar 5'li
/// çekirdekle süzülür, kalanı kopyalanır.
#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn filter_edge<const HIGHBD: bool>(
    out: &mut [i16],
    sz: usize,
    lim_from: usize,
    lim_to: usize,
    edge: Edge<'_>,
    in_base: isize,
    from: isize,
    to: isize,
    strength: usize,
) {
    // Simetrik çekirdeğin dış, ara ve orta ağırlığı.
    const KERNEL: [[u16; 3]; 3] = [[0, 4, 8], [0, 5, 6], [2, 4, 4]];
    assert!((1..=3).contains(&strength), "filtre gücü 1..3 olmalı");
    let mut g = [0i16; PENCERE_LEN];
    let g = &mut g[..sz + 4];
    pencere_ac::<HIGHBD>(g, 2, edge, in_base, from, to);
    let out = &mut out[..sz];
    out.copy_from_slice(&g[2..sz + 2]);
    let bas = lim_from.min(sz);
    let son = lim_to.min(sz).max(bas);
    let [dis, ara, orta] = KERNEL[strength - 1];
    // Ağırlıklar toplamı 16: `16 · 4095 + 8 < 2^16`, işaretsiz 16 bit yeter.
    for (o, p) in out[bas..son]
        .iter_mut()
        .zip(g[bas..son + 4].array_windows::<5>())
    {
        let p = p.map(|v| v as u16);
        let sum = (p[0].wrapping_add(p[4]).wrapping_mul(dis))
            .wrapping_add(p[1].wrapping_add(p[3]).wrapping_mul(ara))
            .wrapping_add(p[2].wrapping_mul(orta));
        *o = (sum.wrapping_add(8) >> 4) as i16;
    }
}

/// `upsample_edge` (`src/ipred_tmpl.c:400-418`).
///
/// `out[2i]` kaynak örneği, `out[2i+1]` `{-1,9,9,-1}` çekirdeğiyle üretilen
/// ara örnektir; son örnek `out[2(hsz-1)]`'dir.
#[inline(never)]
fn upsample_edge<const HIGHBD: bool>(
    out: &mut [i16],
    hsz: usize,
    edge: Edge<'_>,
    in_base: isize,
    from: isize,
    to: isize,
    bitdepth_max: i32,
) {
    // Koşul ([`get_upsample`]) `w + h ≤ 16`: en çok 17 örnek ve üç komşu.
    let mut g = [0i16; 20];
    let g = &mut g[..hsz + 2];
    pencere_ac::<HIGHBD>(g, 1, edge, in_base, from, to);
    let out = &mut out[..2 * hsz - 1];
    for (o, p) in out
        .as_chunks_mut::<2>()
        .0
        .iter_mut()
        .zip(g.array_windows::<4>())
    {
        let p = p.map(i32::from);
        let ara = (9 * (p[1] + p[2]) - (p[0] + p[3]) + 8) >> 4;
        *o = [p[1] as i16, clip_pixel(ara, bitdepth_max) as i16];
    }
    out[2 * (hsz - 1)] = g[hsz];
}

// ---------------------------------------------------------------------------
// Doğrulama (ADR-0003: her çağrıda O(1) sözleşme denetimi)
// ---------------------------------------------------------------------------

fn validate_geometry(width: usize, height: usize) {
    assert!(
        (4..=MAX_DIM).contains(&width) && width.is_power_of_two(),
        "genişlik 4..=64 ve 2'nin kuvveti olmalı: {width}"
    );
    assert!(
        (4..=MAX_DIM).contains(&height) && height.is_power_of_two(),
        "yükseklik 4..=64 ve 2'nin kuvveti olmalı: {height}"
    );
}

fn validate_dst<const HIGHBD: bool>(dst: &[u8], stride: usize, width: usize, height: usize) {
    let bytes = pixel_bytes::<HIGHBD>();
    assert!(
        stride >= width * bytes,
        "dst_stride satırdan küçük: {stride} < {}",
        width * bytes
    );
    if HIGHBD {
        assert!(
            stride.is_multiple_of(2),
            "16bpc dst_stride çift olmalı: {stride}"
        );
    }
    let required = (height - 1) * stride + width * bytes;
    assert!(
        dst.len() >= required,
        "dst dilimi kısa: {} < {required}",
        dst.len()
    );
}

fn validate_edge<const HIGHBD: bool>(edge: Edge<'_>, back: usize, front: usize) {
    let bytes = pixel_bytes::<HIGHBD>();
    assert!(
        edge.topleft >= back * bytes,
        "edge.topleft geri aralığı kapsamıyor: {} < {}",
        edge.topleft,
        back * bytes
    );
    assert!(
        edge.topleft.is_multiple_of(bytes),
        "edge.topleft piksel hizasında değil: {}",
        edge.topleft
    );
    let required = edge.topleft + (front + 1) * bytes;
    assert!(
        edge.bytes.len() >= required,
        "edge dilimi ileri aralığı kapsamıyor: {} < {required}",
        edge.bytes.len()
    );
}

/// Modun `edge` üzerinde okuduğu **(geri, ileri) piksel aralığı**.
///
/// Ayrıntılı tablo [`crate::dsp::ipred`] belgesindedir. Bu işlev çekirdeğin
/// ön denetiminin **tek kaynağıdır** ve sentinel testleri aynı sınırı kullanır.
#[must_use]
pub fn required_range(
    mode: IntraPredMode,
    width: usize,
    height: usize,
    angle: usize,
) -> (usize, usize) {
    let flags = parse_angle(angle);
    match mode {
        IntraPredMode::Dc
        | IntraPredMode::Paeth
        | IntraPredMode::Smooth
        | IntraPredMode::SmoothV
        | IntraPredMode::SmoothH
        | IntraPredMode::Filter => (height, width),
        IntraPredMode::TopDc | IntraPredMode::Vert => (0, width),
        IntraPredMode::LeftDc | IntraPredMode::Hor => (height, 0),
        IntraPredMode::Dc128 => (0, 0),
        IntraPredMode::Z1 => {
            assert!(flags.angle < 90, "Z1 açısı 90'dan küçük olmalı");
            (0, width + width.min(height))
        }
        IntraPredMode::Z2 => {
            assert!(
                flags.angle > 90 && flags.angle < 180,
                "Z2 açısı 90..180 aralığında olmalı"
            );
            (height, width)
        }
        IntraPredMode::Z3 => {
            assert!(flags.angle > 180, "Z3 açısı 180'den büyük olmalı");
            let upsample =
                flags.enable && get_upsample(width + height, flags.angle - 180, flags.is_sm);
            let strength = if flags.enable && !upsample {
                get_filter_strength(width + height, flags.angle - 180, flags.is_sm)
            } else {
                0
            };
            if upsample || strength > 0 {
                (width + height, 0)
            } else {
                (height + width.min(height), 0)
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Ortak tabanlar
// ---------------------------------------------------------------------------

fn splat_dc<const HIGHBD: bool>(
    dst: &mut [u8],
    stride: usize,
    width: usize,
    height: usize,
    dc: i32,
) {
    for y in 0..height {
        doldur::<HIGHBD>(satir::<HIGHBD>(dst, stride, y, 0, width), dc);
    }
}

/// `edge` üzerinde `relative` konumundan başlayan `n` pikselin toplamı.
#[inline(always)]
fn kenar_toplami<const HIGHBD: bool>(edge: Edge<'_>, relative: isize, n: usize) -> u32 {
    let k = kenar::<HIGHBD>(edge, relative, n);
    if HIGHBD {
        k.as_chunks::<2>()
            .0
            .iter()
            .map(|p| u32::from(u16::from_le_bytes(*p)))
            .sum()
    } else {
        k.iter().map(|&p| u32::from(p)).sum()
    }
}

fn dc_gen_top<const HIGHBD: bool>(edge: Edge<'_>, width: usize) -> u32 {
    let dc = (width >> 1) as u32 + kenar_toplami::<HIGHBD>(edge, 1, width);
    dc >> width.trailing_zeros()
}

fn dc_gen_left<const HIGHBD: bool>(edge: Edge<'_>, height: usize) -> u32 {
    let dc = (height >> 1) as u32 + kenar_toplami::<HIGHBD>(edge, -(height as isize), height);
    dc >> height.trailing_zeros()
}

fn dc_gen<const HIGHBD: bool>(edge: Edge<'_>, width: usize, height: usize) -> u32 {
    let mut dc = ((width + height) >> 1) as u32
        + kenar_toplami::<HIGHBD>(edge, 1, width)
        + kenar_toplami::<HIGHBD>(edge, -(height as isize), height);
    dc >>= (width + height).trailing_zeros();
    if width != height {
        let (multiplier, shift) = if HIGHBD {
            if width > height * 2 || height > width * 2 {
                (0x6667u64, 17)
            } else {
                (0xAAABu64, 17)
            }
        } else if width > height * 2 || height > width * 2 {
            (0x3334u64, 16)
        } else {
            (0x5556u64, 16)
        };
        dc = ((u64::from(dc) * multiplier) >> shift) as u32;
    }
    dc
}

#[inline(never)]
fn paeth<const HIGHBD: bool>(
    dst: &mut [u8],
    stride: usize,
    edge: Edge<'_>,
    width: usize,
    height: usize,
) {
    let top_left = read_edge::<HIGHBD>(edge, 0) as i16;
    let mut ust = [0i16; MAX_DIM];
    let ust = &mut ust[..width];
    kenar_ac::<HIGHBD>(ust, edge, 1);
    for y in 0..height {
        let left = read_edge::<HIGHBD>(edge, -(y as isize + 1)) as i16;
        // `|top − base| = |left − top_left|` satır boyunca sabittir; farklar `[−8190, 8190]`.
        let tdiff = left.wrapping_sub(top_left).wrapping_abs();
        let hedef = satir::<HIGHBD>(dst, stride, y, 0, width);
        yaz::<HIGHBD>(
            hedef,
            ust.iter().map(|&top| {
                let ust_fark = top.wrapping_sub(top_left);
                let ldiff = ust_fark.wrapping_abs();
                let tldiff = ust_fark
                    .wrapping_add(left.wrapping_sub(top_left))
                    .wrapping_abs();
                let ikinci = if tdiff <= tldiff { top } else { top_left };
                i32::from(if ldiff <= tdiff && ldiff <= tldiff {
                    left
                } else {
                    ikinci
                })
            }),
        );
    }
}

#[inline(never)]
fn smooth<const HIGHBD: bool>(
    dst: &mut [u8],
    stride: usize,
    edge: Edge<'_>,
    width: usize,
    height: usize,
) {
    let weights_hor = &SM_WEIGHTS[width..width + width];
    let weights_ver = &SM_WEIGHTS[height..height + height];
    let right = read_edge::<HIGHBD>(edge, width as isize);
    let bottom = read_edge::<HIGHBD>(edge, -(height as isize));
    // `w · a + (256 − w) · b = w · (a − b) + 256 · b`: farklar ve ağırlıklar `i16`ya sığar.
    let mut ust = [0i16; MAX_DIM];
    let ust = &mut ust[..width];
    kenar_ac::<HIGHBD>(ust, edge, 1);
    for u in ust.iter_mut() {
        *u = u.wrapping_sub(bottom as i16);
    }
    for (y, &agirlik) in weights_ver.iter().enumerate() {
        let agirlik = i16::from(agirlik);
        let sol = (read_edge::<HIGHBD>(edge, -(y as isize + 1)) - right) as i16;
        let sabit = 256 * (bottom + right) + 256;
        let hedef = satir::<HIGHBD>(dst, stride, y, 0, width);
        yaz::<HIGHBD>(
            hedef,
            ust.iter().zip(weights_hor).map(|(&u, &w)| {
                let v = i32::from(u) * i32::from(agirlik)
                    + i32::from(i16::from(w)) * i32::from(sol)
                    + sabit;
                v >> 9
            }),
        );
    }
}

#[inline(never)]
fn smooth_v<const HIGHBD: bool>(
    dst: &mut [u8],
    stride: usize,
    edge: Edge<'_>,
    width: usize,
    height: usize,
) {
    let weights_ver = &SM_WEIGHTS[height..height + height];
    let bottom = read_edge::<HIGHBD>(edge, -(height as isize));
    let mut ust = [0i16; MAX_DIM];
    let ust = &mut ust[..width];
    kenar_ac::<HIGHBD>(ust, edge, 1);
    for u in ust.iter_mut() {
        *u = u.wrapping_sub(bottom as i16);
    }
    for (y, &agirlik) in weights_ver.iter().enumerate() {
        let agirlik = i16::from(agirlik);
        let hedef = satir::<HIGHBD>(dst, stride, y, 0, width);
        yaz::<HIGHBD>(
            hedef,
            ust.iter()
                .map(|&u| (i32::from(u) * i32::from(agirlik) + 256 * bottom + 128) >> 8),
        );
    }
}

#[inline(never)]
fn smooth_h<const HIGHBD: bool>(
    dst: &mut [u8],
    stride: usize,
    edge: Edge<'_>,
    width: usize,
    height: usize,
) {
    let weights_hor = &SM_WEIGHTS[width..width + width];
    let right = read_edge::<HIGHBD>(edge, width as isize);
    for y in 0..height {
        let sol = (read_edge::<HIGHBD>(edge, -(y as isize + 1)) - right) as i16;
        let hedef = satir::<HIGHBD>(dst, stride, y, 0, width);
        yaz::<HIGHBD>(
            hedef,
            weights_hor
                .iter()
                .map(|&w| (i32::from(i16::from(w)) * i32::from(sol) + 256 * right + 128) >> 8),
        );
    }
}

/// `base`ten `adim`la ilerlerken `son`dan küçük kalan ilk konumların sayısı, en çok `n`.
#[inline(always)]
fn gecerli_sayi(base: usize, adim: usize, son: usize, n: usize) -> usize {
    let kalan = son.saturating_sub(base);
    n.min(if adim == 2 { kalan.div_ceil(2) } else { kalan })
}

/// `buffer[base ..]` üzerinde `adim`la ilerleyen aradeğerleme satırı.
#[inline(always)]
fn acisal_satir<const HIGHBD: bool>(
    hedef: &mut [u8],
    buffer: &[i16],
    base: usize,
    adim: usize,
    n: usize,
    frac: i16,
) {
    if adim == 2 {
        let cift = buffer[base..base + 2 * n].as_chunks::<2>().0;
        yaz::<HIGHBD>(
            hedef,
            cift.iter().map(|&[a, b]| karistir::<HIGHBD>(a, b, frac)),
        );
    } else {
        let a = &buffer[base..base + n];
        let b = &buffer[base + 1..base + 1 + n];
        yaz::<HIGHBD>(
            hedef,
            a.iter()
                .zip(b)
                .map(|(&a, &b)| karistir::<HIGHBD>(a, b, frac)),
        );
    }
}

#[inline(never)]
fn z1<const HIGHBD: bool>(
    dst: &mut [u8],
    stride: usize,
    edge: Edge<'_>,
    width: usize,
    height: usize,
    angle: usize,
    bitdepth_max: i32,
) {
    let flags = parse_angle(angle);
    let angle = flags.angle;
    assert!(angle < 90, "Z1 açısı 90'dan küçük olmalı: {angle}");
    let mut dx = usize::from(
        *DR_INTRA_DERIVATIVE
            .get(angle >> 1)
            .unwrap_or_else(|| panic!("Z1 açısı tablo dışı: {angle}")),
    );
    let mut buffer = [0i16; TMP_LEN];
    let upsample = flags.enable && get_upsample(width + height, 90 - angle, flags.is_sm);
    let (base_inc, max_base_x) = if upsample {
        upsample_edge::<HIGHBD>(
            &mut buffer,
            width + height,
            edge,
            1,
            -1,
            (width + width.min(height)) as isize,
            bitdepth_max,
        );
        dx <<= 1;
        (2, 2 * (width + height) - 2)
    } else {
        let strength = if flags.enable {
            get_filter_strength(width + height, 90 - angle, flags.is_sm)
        } else {
            0
        };
        if strength > 0 {
            filter_edge::<HIGHBD>(
                &mut buffer,
                width + height,
                0,
                width + height,
                edge,
                1,
                -1,
                (width + width.min(height)) as isize,
                strength,
            );
            (1, width + height - 1)
        } else {
            kenar_ac::<HIGHBD>(&mut buffer[..width + width.min(height)], edge, 1);
            (1, width + width.min(height) - 1)
        }
    };
    let fill = i32::from(buffer[max_base_x]);
    let mut xpos = dx;
    for y in 0..height {
        let base = xpos >> 6;
        let n = gecerli_sayi(base, base_inc, max_base_x, width);
        let hedef = satir::<HIGHBD>(dst, stride, y, 0, width);
        let (sol, sag) = hedef.split_at_mut(n * pixel_bytes::<HIGHBD>());
        if n > 0 {
            acisal_satir::<HIGHBD>(sol, &buffer, base, base_inc, n, (xpos & 0x3E) as i16);
        }
        doldur::<HIGHBD>(sag, fill);
        xpos += dx;
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn z2<const HIGHBD: bool>(
    dst: &mut [u8],
    stride: usize,
    edge: Edge<'_>,
    width: usize,
    height: usize,
    angle: usize,
    max_width: usize,
    max_height: usize,
    bitdepth_max: i32,
) {
    let flags = parse_angle(angle);
    let angle = flags.angle;
    assert!(
        angle > 90 && angle < 180,
        "Z2 açısı 90..180 aralığında olmalı: {angle}"
    );
    let mut dy = i32::from(
        *DR_INTRA_DERIVATIVE
            .get((angle - 90) >> 1)
            .unwrap_or_else(|| panic!("Z2 açısı tablo dışı: {angle}")),
    );
    let mut dx = i32::from(
        *DR_INTRA_DERIVATIVE
            .get((180 - angle) >> 1)
            .unwrap_or_else(|| panic!("Z2 açısı tablo dışı: {angle}")),
    );
    let upsample_left = flags.enable && get_upsample(width + height, 180 - angle, flags.is_sm);
    let upsample_above = flags.enable && get_upsample(width + height, angle - 90, flags.is_sm);
    let mut buffer = [0i16; TMP_LEN];

    if upsample_above {
        upsample_edge::<HIGHBD>(
            &mut buffer[TMP_BASE..],
            width + 1,
            edge,
            0,
            0,
            (width + 1) as isize,
            bitdepth_max,
        );
        dx <<= 1;
    } else {
        let strength = if flags.enable {
            get_filter_strength(width + height, angle - 90, flags.is_sm)
        } else {
            0
        };
        if strength > 0 {
            filter_edge::<HIGHBD>(
                &mut buffer[TMP_BASE + 1..],
                width,
                0,
                max_width,
                edge,
                1,
                -1,
                width as isize,
                strength,
            );
        } else {
            kenar_ac::<HIGHBD>(&mut buffer[TMP_BASE + 1..][..width], edge, 1);
        }
    }
    if upsample_left {
        upsample_edge::<HIGHBD>(
            &mut buffer[TMP_BASE - 2 * height..],
            height + 1,
            edge,
            -(height as isize),
            0,
            (height + 1) as isize,
            bitdepth_max,
        );
        dy <<= 1;
    } else {
        let strength = if flags.enable {
            get_filter_strength(width + height, 180 - angle, flags.is_sm)
        } else {
            0
        };
        if strength > 0 {
            filter_edge::<HIGHBD>(
                &mut buffer[TMP_BASE - height..],
                height,
                height.saturating_sub(max_height),
                height,
                edge,
                -(height as isize),
                0,
                (height + 1) as isize,
                strength,
            );
        } else {
            kenar_ac::<HIGHBD>(
                &mut buffer[TMP_BASE - height..][..height],
                edge,
                -(height as isize),
            );
        }
    }
    buffer[TMP_BASE] = read_edge::<HIGHBD>(edge, 0) as i16;

    let base_inc_x = 1 + usize::from(upsample_above);
    // Sol kenar tamponda geriye doğru uzanır: `base_y` arttıkça konum azalır.
    let left = TMP_BASE as i32 - (1 + i32::from(upsample_left));
    let mut xpos = ((1 + i32::from(upsample_above)) << 6) - dx;
    for y in 0..height {
        let base_x = xpos >> 6;
        // Üst kenara düşen ilk sütun.
        let sol_n = if base_x >= 0 {
            0
        } else {
            width.min((base_x.unsigned_abs() as usize).div_ceil(base_inc_x))
        };
        let hedef = satir::<HIGHBD>(dst, stride, y, 0, width);
        let (sol, sag) = hedef.split_at_mut(sol_n * pixel_bytes::<HIGHBD>());
        let mut ypos = ((y as i32) << (6 + u32::from(upsample_left))) - dy;
        yaz::<HIGHBD>(
            sol,
            core::iter::repeat_with(|| {
                let k = (left - (ypos >> 6)) as usize;
                let frac = (ypos & 0x3E) as i16;
                ypos -= dy;
                let cift = &buffer[k - 1..=k];
                karistir::<HIGHBD>(cift[1], cift[0], frac)
            }),
        );
        if sol_n < width {
            let ilk = TMP_BASE as i32 + base_x + (sol_n * base_inc_x) as i32;
            acisal_satir::<HIGHBD>(
                sag,
                &buffer,
                ilk as usize,
                base_inc_x,
                width - sol_n,
                (xpos & 0x3E) as i16,
            );
        }
        xpos -= dx;
    }
}

#[inline(never)]
fn z3<const HIGHBD: bool>(
    dst: &mut [u8],
    stride: usize,
    edge: Edge<'_>,
    width: usize,
    height: usize,
    angle: usize,
    bitdepth_max: i32,
) {
    let bytes = pixel_bytes::<HIGHBD>();
    let flags = parse_angle(angle);
    let angle = flags.angle;
    assert!(angle > 180, "Z3 açısı 180'den büyük olmalı: {angle}");
    let mut dy = usize::from(
        *DR_INTRA_DERIVATIVE
            .get((270 - angle) >> 1)
            .unwrap_or_else(|| panic!("Z3 açısı tablo dışı: {angle}")),
    );
    // `sol[max_base_y − k]`, kenarın `k`. örneğidir: aşağı indikçe konum azalır.
    let mut sol = [0i16; TMP_LEN];
    let upsample = flags.enable && get_upsample(width + height, angle - 180, flags.is_sm);
    let (base_inc, max_base_y) = if upsample {
        upsample_edge::<HIGHBD>(
            &mut sol,
            width + height,
            edge,
            -((width + height) as isize),
            (width.saturating_sub(height)) as isize,
            (width + height + 1) as isize,
            bitdepth_max,
        );
        dy <<= 1;
        (2, 2 * (width + height) - 2)
    } else {
        let strength = if flags.enable {
            get_filter_strength(width + height, angle - 180, flags.is_sm)
        } else {
            0
        };
        if strength > 0 {
            filter_edge::<HIGHBD>(
                &mut sol,
                width + height,
                0,
                width + height,
                edge,
                -((width + height) as isize),
                width.saturating_sub(height) as isize,
                (width + height + 1) as isize,
                strength,
            );
            (1, width + height - 1)
        } else {
            let n = height + width.min(height);
            kenar_ac::<HIGHBD>(&mut sol[..n], edge, -(n as isize));
            (1, n - 1)
        }
    };
    let fill = i32::from(sol[0]);
    let mut ypos = dy;
    for x in 0..width {
        let frac = (ypos & 0x3E) as i16;
        let base = ypos >> 6;
        let n = gecerli_sayi(base, base_inc, max_base_y, height);
        let mut hedef = dst[x * bytes..].chunks_mut(stride).take(height);
        let mut sutuna = |v: i32| {
            if let Some(o) = hedef.next() {
                doldur::<HIGHBD>(&mut o[..bytes], v);
            }
        };
        if n > 0 {
            let ust = max_base_y - base;
            if base_inc == 2 {
                for &[b, a] in sol[ust + 1 - 2 * n..=ust].as_chunks::<2>().0.iter().rev() {
                    sutuna(karistir::<HIGHBD>(a, b, frac));
                }
            } else {
                for &[b, a] in sol[ust - n..=ust].array_windows::<2>().rev() {
                    sutuna(karistir::<HIGHBD>(a, b, frac));
                }
            }
        }
        for _ in n..height {
            sutuna(fill);
        }
        ypos += dy;
    }
}

#[inline(never)]
fn filter<const HIGHBD: bool>(
    dst: &mut [u8],
    stride: usize,
    edge: Edge<'_>,
    width: usize,
    height: usize,
    angle: usize,
    bitdepth_max: i32,
) {
    let filter_index = angle & 511;
    assert!(
        filter_index < 5,
        "filtre indeksi 0..4 olmalı: {filter_index}"
    );
    assert!(
        width <= 32 && height <= 32,
        "FILTER_PRED yalnız ≤32×32: {width}×{height}"
    );
    assert!(
        width.is_multiple_of(4) && height.is_multiple_of(2),
        "FILTER_PRED blok boyutu 4/2'nin katı olmalı"
    );
    let taps = &FILTER_INTRA_TAPS[filter_index];
    // dav1d `ipred_filter_c` (`src/ipred_tmpl.c:618-670`). Satırların ilk öğesi sol komşudur:
    // `ust` çiftin üstündeki satır (ilk çiftte üst kenar, sonra önceki çiftin ikinci satırı),
    // `cift` üretilen iki satır.
    let mut ust = [0i16; 33];
    kenar_ac::<HIGHBD>(&mut ust[..width + 1], edge, 0);
    for y in (0..height).step_by(2) {
        let mut cift = [[0i16; 33]; 2];
        for (k, c) in cift.iter_mut().enumerate() {
            c[0] = read_edge::<HIGHBD>(edge, -((y + k) as isize + 1)) as i16;
        }
        for x in (0..width).step_by(4) {
            let p = [
                ust[x],
                ust[x + 1],
                ust[x + 2],
                ust[x + 3],
                ust[x + 4],
                cift[0][x],
                cift[1][x],
            ]
            .map(i32::from);
            for (yy, c) in cift.iter_mut().enumerate() {
                for (xx, o) in c[x + 1..x + 5].iter_mut().enumerate() {
                    let slot = (yy * 4 + xx) * FLT_INCR;
                    let accum = i32::from(taps[slot]) * p[0]
                        + i32::from(taps[slot + 1]) * p[1]
                        + i32::from(taps[slot + 16]) * p[2]
                        + i32::from(taps[slot + 17]) * p[3]
                        + i32::from(taps[slot + 32]) * p[4]
                        + i32::from(taps[slot + 33]) * p[5]
                        + i32::from(taps[slot + 48]) * p[6];
                    *o = clip_pixel((accum + 8) >> 4, bitdepth_max) as i16;
                }
            }
        }
        for (k, c) in cift.iter().enumerate() {
            yaz::<HIGHBD>(
                satir::<HIGHBD>(dst, stride, y + k, 0, width),
                c[1..].iter().map(|&v| i32::from(v)),
            );
        }
        ust = cift[1];
    }
}

// ---------------------------------------------------------------------------
// Genel giriş noktaları
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn dispatch<const HIGHBD: bool>(
    mode: IntraPredMode,
    dst: &mut [u8],
    dst_stride: usize,
    edge: Edge<'_>,
    width: usize,
    height: usize,
    angle: usize,
    max_width: usize,
    max_height: usize,
    bitdepth_max: u16,
) {
    validate_geometry(width, height);
    validate_dst::<HIGHBD>(dst, dst_stride, width, height);
    let (back, front) = required_range(mode, width, height, angle);
    validate_edge::<HIGHBD>(edge, back, front);
    if HIGHBD {
        assert!(
            bitdepth_max <= 4095,
            "16bpc bitdepth_max 4095'i aşamaz: {bitdepth_max}"
        );
    }
    let max = if HIGHBD { i32::from(bitdepth_max) } else { 255 };
    match mode {
        IntraPredMode::Dc => splat_dc::<HIGHBD>(
            dst,
            dst_stride,
            width,
            height,
            dc_gen::<HIGHBD>(edge, width, height) as i32,
        ),
        IntraPredMode::Vert => {
            let ust = kenar::<HIGHBD>(edge, 1, width);
            for y in 0..height {
                satir::<HIGHBD>(dst, dst_stride, y, 0, width).copy_from_slice(ust);
            }
        }
        IntraPredMode::Hor => {
            for y in 0..height {
                let value = read_edge::<HIGHBD>(edge, -(y as isize + 1));
                doldur::<HIGHBD>(satir::<HIGHBD>(dst, dst_stride, y, 0, width), value);
            }
        }
        IntraPredMode::LeftDc => splat_dc::<HIGHBD>(
            dst,
            dst_stride,
            width,
            height,
            dc_gen_left::<HIGHBD>(edge, height) as i32,
        ),
        IntraPredMode::TopDc => splat_dc::<HIGHBD>(
            dst,
            dst_stride,
            width,
            height,
            dc_gen_top::<HIGHBD>(edge, width) as i32,
        ),
        IntraPredMode::Dc128 => {
            let dc = if HIGHBD { (max + 1) >> 1 } else { 128 };
            splat_dc::<HIGHBD>(dst, dst_stride, width, height, dc);
        }
        IntraPredMode::Z1 => z1::<HIGHBD>(dst, dst_stride, edge, width, height, angle, max),
        IntraPredMode::Z2 => z2::<HIGHBD>(
            dst, dst_stride, edge, width, height, angle, max_width, max_height, max,
        ),
        IntraPredMode::Z3 => z3::<HIGHBD>(dst, dst_stride, edge, width, height, angle, max),
        IntraPredMode::Smooth => smooth::<HIGHBD>(dst, dst_stride, edge, width, height),
        IntraPredMode::SmoothV => smooth_v::<HIGHBD>(dst, dst_stride, edge, width, height),
        IntraPredMode::SmoothH => smooth_h::<HIGHBD>(dst, dst_stride, edge, width, height),
        IntraPredMode::Paeth => paeth::<HIGHBD>(dst, dst_stride, edge, width, height),
        IntraPredMode::Filter => filter::<HIGHBD>(dst, dst_stride, edge, width, height, angle, max),
    }
}

/// Bir intra tahmin modunu skaler olarak uygular.
///
/// Ayrıntılı sözleşme [`crate::dsp::ipred`] belgesindedir.
///
/// # Panikler
///
/// Boyut/stride/kenar aralığı sözleşmeyi ihlal ederse panikler.
#[allow(clippy::too_many_arguments)]
pub fn intra_pred<const BPC: u32>(
    mode: IntraPredMode,
    dst: &mut [u8],
    dst_stride: usize,
    edge: Edge<'_>,
    width: usize,
    height: usize,
    angle: usize,
    max_width: usize,
    max_height: usize,
    bit_depth: BitDepth,
    bitdepth_max: u16,
) {
    debug_assert_eq!(bit_depth.bits(), BPC, "yuva bit derinliği ≠ çağrı");
    debug_assert_eq!(
        u32::from(bitdepth_max),
        bpc_max::<BPC>(),
        "bitdepth_max ≠ yuva"
    );
    let bitdepth_max = bpc_max::<BPC>() as u16;
    if BPC == 8 {
        dispatch::<false>(
            mode,
            dst,
            dst_stride,
            edge,
            width,
            height,
            angle,
            max_width,
            max_height,
            bitdepth_max,
        );
    } else {
        dispatch::<true>(
            mode,
            dst,
            dst_stride,
            edge,
            width,
            height,
            angle,
            max_width,
            max_height,
            bitdepth_max,
        );
    }
}

macro_rules! angular_wrapper {
    ($name:ident, $mode:expr, $doc:literal) => {
        #[doc = $doc]
        #[allow(clippy::too_many_arguments)]
        pub fn $name<const BPC: u32>(
            dst: &mut [u8],
            dst_stride: usize,
            edge: Edge<'_>,
            width: usize,
            height: usize,
            angle: usize,
            max_width: usize,
            max_height: usize,
            bit_depth: BitDepth,
            bitdepth_max: u16,
        ) {
            // 8 bpc küçük blok (w ≤ 8) DC/V/H ailesi: genel gövdeden önce güvenli hızlı yol
            // (`dsp::ipred_kucuk`, saf skaler Rust); kapsam dışında hiçbir şey yazmaz.
            if BPC == 8
                && crate::dsp::ipred_kucuk::kucuk_8b(
                    $mode,
                    dst,
                    dst_stride,
                    edge,
                    width,
                    height,
                    bit_depth,
                    bitdepth_max,
                )
            {
                return;
            }
            intra_pred::<BPC>(
                $mode,
                dst,
                dst_stride,
                edge,
                width,
                height,
                angle,
                max_width,
                max_height,
                bit_depth,
                bitdepth_max,
            );
        }
    };
}

angular_wrapper!(ipred_dc, IntraPredMode::Dc, "`DC_PRED` skaler çekirdeği.");
angular_wrapper!(
    ipred_vert,
    IntraPredMode::Vert,
    "`VERT_PRED` skaler çekirdeği."
);
angular_wrapper!(
    ipred_hor,
    IntraPredMode::Hor,
    "`HOR_PRED` skaler çekirdeği."
);
angular_wrapper!(
    ipred_left_dc,
    IntraPredMode::LeftDc,
    "`LEFT_DC_PRED` skaler çekirdeği."
);
angular_wrapper!(
    ipred_top_dc,
    IntraPredMode::TopDc,
    "`TOP_DC_PRED` skaler çekirdeği."
);
angular_wrapper!(
    ipred_dc_128,
    IntraPredMode::Dc128,
    "`DC_128_PRED` skaler çekirdeği."
);
angular_wrapper!(ipred_z1, IntraPredMode::Z1, "`Z1_PRED` skaler çekirdeği.");
angular_wrapper!(ipred_z2, IntraPredMode::Z2, "`Z2_PRED` skaler çekirdeği.");
angular_wrapper!(ipred_z3, IntraPredMode::Z3, "`Z3_PRED` skaler çekirdeği.");
angular_wrapper!(
    ipred_smooth,
    IntraPredMode::Smooth,
    "`SMOOTH_PRED` skaler çekirdeği."
);
angular_wrapper!(
    ipred_smooth_v,
    IntraPredMode::SmoothV,
    "`SMOOTH_V_PRED` skaler çekirdeği."
);
angular_wrapper!(
    ipred_smooth_h,
    IntraPredMode::SmoothH,
    "`SMOOTH_H_PRED` skaler çekirdeği."
);
angular_wrapper!(
    ipred_paeth,
    IntraPredMode::Paeth,
    "`PAETH_PRED` skaler çekirdeği."
);
angular_wrapper!(
    ipred_filter,
    IntraPredMode::Filter,
    "`FILTER_PRED` skaler çekirdeği."
);

// ---------------------------------------------------------------------------
// CfL
// ---------------------------------------------------------------------------

/// `cfl_ac` satırı: her çıktı `ust` ve (`ss_ver`) `alt` satırlarının `N` baytlık birer öbeğinden
/// (`ss_hor` ise iki, değilse bir piksel) toplanır.
///
/// `ipred_tmpl.c:672`: `ac[x] = ac_sum << (1 + !ss_ver + !ss_hor)`. C'de `ac_sum` `int`'tir ve
/// sonuç `int16_t`'ye daralır. Kaydırma kroma biçimine **bağlıdır**, bu yüzden en büyük değer her
/// zaman aynıdır: 4:4:4 `4095<<3`, 4:2:2 `8190<<2`, 4:2:0 `16380<<1` → hepsi **32 760 < 32768**:
/// bütün hesap `i16`ya sığar.
#[inline(always)]
fn cfl_ac_satiri<const HIGHBD: bool, const N: usize>(
    out: &mut [i16],
    ust: &[u8],
    alt: &[u8],
    ss_hor: bool,
    ss_ver: bool,
) {
    let kayma = 1 + u32::from(!ss_ver) + u32::from(!ss_hor);
    let obek = |p: &[u8; N]| {
        let ilk = piksel::<HIGHBD>(p);
        if ss_hor {
            ilk.wrapping_add(piksel::<HIGHBD>(&p[N / 2..]))
        } else {
            ilk
        }
    };
    let ust = ust.as_chunks::<N>().0;
    let alt = alt.as_chunks::<N>().0;
    for ((o, u), a) in out.iter_mut().zip(ust).zip(alt) {
        let mut sum = obek(u);
        if ss_ver {
            sum = sum.wrapping_add(obek(a));
        }
        *o = sum << kayma;
    }
}

#[allow(clippy::too_many_arguments)]
fn cfl_ac_impl<const HIGHBD: bool>(
    format: ChromaFormat,
    ac: &mut [i16],
    y: &[u8],
    y_stride: usize,
    w_pad: usize,
    h_pad: usize,
    cw: usize,
    ch: usize,
) {
    let (ss_hor, ss_ver) = match format {
        ChromaFormat::C420 => (true, true),
        ChromaFormat::C422 => (true, false),
        ChromaFormat::C444 => (false, false),
        ChromaFormat::Monochrome => return,
    };
    // Bozuk girdi söz dizimi çözümünü geçersiz parametrelerle buraya
    // getirebilir; panik yerine sessizce dön (geçerli akışlarda değişmez).
    if !(4..=32).contains(&cw)
        || !cw.is_power_of_two()
        || !(4..=32).contains(&ch)
        || !ch.is_power_of_two()
        || w_pad.saturating_mul(4) >= cw
        || h_pad.saturating_mul(4) >= ch
    {
        return;
    }
    debug_assert!(
        w_pad * 4 < cw && h_pad * 4 < ch,
        "cfl_ac w_pad/h_pad sınır dışı: {w_pad}/{h_pad}"
    );
    if ac.len() < cw * ch {
        return;
    }
    let bytes = pixel_bytes::<HIGHBD>();
    let luma_width = cw << usize::from(ss_hor);
    let luma_height = ch << usize::from(ss_ver);
    let row_bytes = luma_width * bytes;
    if y_stride < row_bytes {
        return;
    }
    let Some(required) = (luma_height - 1)
        .checked_mul(y_stride)
        .and_then(|v| v.checked_add(row_bytes))
    else {
        return;
    };
    if y.len() < required {
        return;
    }

    let visible_w = cw - 4 * w_pad;
    let visible_h = ch - 4 * h_pad;
    let ac = &mut ac[..cw * ch];
    for (row, ac) in ac.chunks_exact_mut(cw).take(visible_h).enumerate() {
        let ilk = (row << usize::from(ss_ver)) * y_stride;
        let n = (visible_w << usize::from(ss_hor)) * bytes;
        let ust = &y[ilk..][..n];
        let alt = if ss_ver {
            &y[ilk + y_stride..][..n]
        } else {
            ust
        };
        let ac = &mut ac[..cw];
        let (gorunen, dolgu) = ac.split_at_mut(visible_w);
        match (HIGHBD, ss_hor) {
            (false, false) => cfl_ac_satiri::<HIGHBD, 1>(gorunen, ust, alt, ss_hor, ss_ver),
            (true, true) => cfl_ac_satiri::<HIGHBD, 4>(gorunen, ust, alt, ss_hor, ss_ver),
            _ => cfl_ac_satiri::<HIGHBD, 2>(gorunen, ust, alt, ss_hor, ss_ver),
        }
        dolgu.fill(gorunen[visible_w - 1]);
    }
    for row in visible_h..ch {
        ac.copy_within((row - 1) * cw..row * cw, row * cw);
    }

    // `ipred_tmpl.c:684-691`: `int sum`; `log2sz ≤ 6+6 = 12` için en büyük
    // `2^11 + 1024·32767 ≈ 3,36e7 < 2^31−1` ⇒ taşma yok.
    let log2sz = cw.trailing_zeros() + ch.trailing_zeros();
    let mut sum = (1i32 << log2sz) >> 1;
    for value in ac.iter() {
        sum += i32::from(*value);
    }
    // Ortalama `[0, 32760]` içindedir.
    let ortalama = (sum >> log2sz) as i16;
    for value in ac.iter_mut() {
        *value = value.wrapping_sub(ortalama);
    }
}

macro_rules! cfl_ac_wrapper {
    ($name:ident, $format:expr, $doc:literal) => {
        #[doc = $doc]
        #[allow(clippy::too_many_arguments)]
        pub fn $name<const BPC: u32>(
            ac: &mut [i16],
            y: &[u8],
            y_stride: usize,
            w_pad: usize,
            h_pad: usize,
            cw: usize,
            ch: usize,
            bit_depth: BitDepth,
        ) {
            debug_assert_eq!(bit_depth.bits(), BPC, "yuva bit derinliği ≠ çağrı");
            if BPC == 8 {
                cfl_ac_impl::<false>($format, ac, y, y_stride, w_pad, h_pad, cw, ch);
            } else {
                cfl_ac_impl::<true>($format, ac, y, y_stride, w_pad, h_pad, cw, ch);
            }
        }
    };
}

cfl_ac_wrapper!(cfl_ac_420, ChromaFormat::C420, "4:2:0 `cfl_ac` çekirdeği.");
cfl_ac_wrapper!(cfl_ac_422, ChromaFormat::C422, "4:2:2 `cfl_ac` çekirdeği.");
cfl_ac_wrapper!(cfl_ac_444, ChromaFormat::C444, "4:4:4 `cfl_ac` çekirdeği.");

#[allow(clippy::too_many_arguments)]
fn cfl_pred_impl<const HIGHBD: bool>(
    mode: CflPredMode,
    dst: &mut [u8],
    dst_stride: usize,
    edge: Edge<'_>,
    width: usize,
    height: usize,
    ac: &[i16],
    alpha: i32,
    bitdepth_max: u16,
) {
    assert!(
        (4..=32).contains(&width) && width.is_power_of_two(),
        "cfl_pred genişliği 4..=32 ve 2'nin kuvveti olmalı: {width}"
    );
    assert!(
        (4..=32).contains(&height) && height.is_power_of_two(),
        "cfl_pred yüksekliği 4..=32 ve 2'nin kuvveti olmalı: {height}"
    );
    assert!(
        (-16..=16).contains(&alpha),
        "cfl_pred alpha q3 [-16,16] dışında: {alpha}"
    );
    validate_dst::<HIGHBD>(dst, dst_stride, width, height);
    match mode {
        CflPredMode::Dc => validate_edge::<HIGHBD>(edge, height, width),
        CflPredMode::TopDc => validate_edge::<HIGHBD>(edge, 0, width),
        CflPredMode::LeftDc => {
            let bytes = pixel_bytes::<HIGHBD>();
            assert!(
                edge.topleft >= height * bytes
                    && edge.topleft.is_multiple_of(bytes)
                    && edge.bytes.len() >= edge.topleft,
                "cfl_pred LeftDc kenar dilimi sol komşuları kapsamıyor"
            );
        }
        CflPredMode::Dc128 => {
            let bytes = pixel_bytes::<HIGHBD>();
            assert!(
                edge.topleft.is_multiple_of(bytes) && edge.bytes.len() >= edge.topleft,
                "cfl_pred Dc128 kenar dilimi topleft sınırını sağlamıyor"
            );
        }
    }
    assert!(ac.len() >= width * height, "cfl_pred ac dilimi kısa");
    let max = if HIGHBD {
        assert!(bitdepth_max <= 4095, "16bpc bitdepth_max 4095'i aşamaz");
        i32::from(bitdepth_max)
    } else {
        255
    };
    let dc = match mode {
        CflPredMode::Dc => dc_gen::<HIGHBD>(edge, width, height),
        CflPredMode::LeftDc => dc_gen_left::<HIGHBD>(edge, height),
        CflPredMode::TopDc => dc_gen_top::<HIGHBD>(edge, width),
        CflPredMode::Dc128 => {
            if HIGHBD {
                ((max + 1) >> 1) as u32
            } else {
                128
            }
        }
    };
    for (y, ac) in ac.chunks_exact(width).take(height).enumerate() {
        // `ipred_tmpl.c:145-148` (`cfl_pred`): `alpha` `int` (`|α| ≤ 16`),
        // `ac` `int16_t` ⇒ `|diff| ≤ 524 288`; `+ 32` taşmaz.
        yaz::<HIGHBD>(
            satir::<HIGHBD>(dst, dst_stride, y, 0, width),
            ac.iter().map(|&ac| {
                let diff = i32::from(alpha as i16) * i32::from(ac);
                let absolute = (diff.abs() + 32) >> 6;
                let signed = if diff < 0 { -absolute } else { absolute };
                clip_pixel(dc as i32 + signed, max)
            }),
        );
    }
}

macro_rules! cfl_pred_wrapper {
    ($name:ident, $mode:expr, $doc:literal) => {
        #[doc = $doc]
        #[allow(clippy::too_many_arguments)]
        pub fn $name<const BPC: u32>(
            dst: &mut [u8],
            dst_stride: usize,
            edge: Edge<'_>,
            width: usize,
            height: usize,
            ac: &[i16],
            alpha: i32,
            bit_depth: BitDepth,
            bitdepth_max: u16,
        ) {
            debug_assert_eq!(bit_depth.bits(), BPC, "yuva bit derinliği ≠ çağrı");
            debug_assert_eq!(
                u32::from(bitdepth_max),
                bpc_max::<BPC>(),
                "bitdepth_max ≠ yuva"
            );
            let bitdepth_max = bpc_max::<BPC>() as u16;
            if BPC == 8 {
                cfl_pred_impl::<false>(
                    $mode,
                    dst,
                    dst_stride,
                    edge,
                    width,
                    height,
                    ac,
                    alpha,
                    bitdepth_max,
                );
            } else {
                cfl_pred_impl::<true>(
                    $mode,
                    dst,
                    dst_stride,
                    edge,
                    width,
                    height,
                    ac,
                    alpha,
                    bitdepth_max,
                );
            }
        }
    };
}

cfl_pred_wrapper!(
    cfl_pred_dc,
    CflPredMode::Dc,
    "`cfl_pred[DC_PRED]` skaler çekirdeği."
);
cfl_pred_wrapper!(
    cfl_pred_left_dc,
    CflPredMode::LeftDc,
    "`cfl_pred[LEFT_DC_PRED]` skaler çekirdeği."
);
cfl_pred_wrapper!(
    cfl_pred_top_dc,
    CflPredMode::TopDc,
    "`cfl_pred[TOP_DC_PRED]` skaler çekirdeği."
);
cfl_pred_wrapper!(
    cfl_pred_dc_128,
    CflPredMode::Dc128,
    "`cfl_pred[DC_128_PRED]` skaler çekirdeği."
);

/// `pal_pred` skaler çekirdeği (dav1d `src/ipred_tmpl.c:723-735`).
///
/// # Panikler
///
/// Boyut, palet/indeks dilimi veya nibble sözleşmesi ihlal edilirse panikler.
pub fn pal_pred<const BPC: u32>(
    dst: &mut [u8],
    dst_stride: usize,
    pal: &[u8],
    idx: &[u8],
    w: usize,
    h: usize,
    bit_depth: BitDepth,
) {
    assert!(
        (4..=MAX_DIM).contains(&w) && w.is_power_of_two(),
        "pal_pred genişliği 4..=64 ve 2'nin kuvveti olmalı: {w}"
    );
    assert!(
        (4..=MAX_DIM).contains(&h) && h.is_power_of_two(),
        "pal_pred yüksekliği 4..=64 ve 2'nin kuvveti olmalı: {h}"
    );
    debug_assert_eq!(bit_depth.bits(), BPC, "yuva bit derinliği ≠ çağrı");
    let bytes = if BPC == 8 { 1 } else { 2 };
    assert!(pal.len() >= 8 * bytes, "pal_pred palet dilimi kısa");
    assert!(
        idx.len() >= w * h / 2,
        "pal_pred indeks dilimi kısa: {} < {}",
        idx.len(),
        w * h / 2
    );
    let required = (h - 1) * dst_stride + w * bytes;
    assert!(dst.len() >= required, "pal_pred hedef dilimi kısa");
    let highbd = BPC > 8;
    let pal_get = |index: usize| -> i32 {
        if highbd {
            i32::from(u16::from_le_bytes([pal[index * 2], pal[index * 2 + 1]]))
        } else {
            i32::from(pal[index])
        }
    };
    let palette = [
        pal_get(0),
        pal_get(1),
        pal_get(2),
        pal_get(3),
        pal_get(4),
        pal_get(5),
        pal_get(6),
        pal_get(7),
    ];
    for (y, idx) in idx.chunks_exact(w / 2).take(h).enumerate() {
        let hedef = &mut dst[y * dst_stride..][..w * bytes];
        let coz = |packed: u8| {
            assert!(
                packed & 0x88 == 0,
                "pal_pred indeks nibble'ı 0..7 dışında: {packed:#04x}"
            );
            [
                palette[usize::from(packed & 7)],
                palette[usize::from(packed >> 4) & 7],
            ]
        };
        if highbd {
            for (o, &packed) in hedef.as_chunks_mut::<4>().0.iter_mut().zip(idx) {
                let [[a, b], [c, d]] = coz(packed).map(|v| (v as u16).to_le_bytes());
                *o = [a, b, c, d];
            }
        } else {
            for (o, &packed) in hedef.as_chunks_mut::<2>().0.iter_mut().zip(idx) {
                *o = coz(packed).map(|v| v as u8);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{gecerli_sayi, get_filter_strength, get_upsample, required_range};
    #[cfg(feature = "std")]
    use crate::dsp::ipred::Edge;
    use crate::dsp::ipred::IntraPredMode;
    #[cfg(feature = "std")]
    use crate::frame::BitDepth;

    #[test]
    fn filtre_gucu_esikleri_dav1d_ile_ayni() {
        // `src/ipred_tmpl.c:333-368` tablosunun sınır örnekleri.
        assert_eq!(get_filter_strength(8, 56, false), 1);
        assert_eq!(get_filter_strength(8, 55, false), 0);
        assert_eq!(get_filter_strength(16, 40, false), 1);
        assert_eq!(get_filter_strength(24, 32, false), 3);
        assert_eq!(get_filter_strength(24, 16, false), 2);
        assert_eq!(get_filter_strength(24, 8, false), 1);
        assert_eq!(get_filter_strength(32, 32, false), 3);
        assert_eq!(get_filter_strength(32, 4, false), 2);
        assert_eq!(get_filter_strength(32, 3, false), 1);
        assert_eq!(get_filter_strength(33, 0, false), 3);
        assert_eq!(get_filter_strength(8, 64, true), 2);
        assert_eq!(get_filter_strength(8, 40, true), 1);
        assert_eq!(get_filter_strength(16, 48, true), 2);
        assert_eq!(get_filter_strength(16, 20, true), 1);
        assert_eq!(get_filter_strength(24, 4, true), 3);
        assert_eq!(get_filter_strength(25, 0, true), 3);
    }

    /// Tek tek sayımla aynı. Akışlarda iki kat örneklenen kenarda sınır satıra hiç girmez
    /// (en dik açı 51°), bu yüzden `adim == 2` kolunu yalnız bu test sınar.
    #[test]
    fn gecerli_sayi_sayimla_ayni() {
        for adim in [1, 2] {
            for base in 0..40usize {
                for n in 0..12 {
                    let say = (0..n).take_while(|x| base + x * adim < 30).count();
                    assert_eq!(gecerli_sayi(base, adim, 30, n), say, "{base} {adim} {n}");
                }
            }
        }
    }

    #[test]
    fn upsample_kosulu_dav1d_ile_ayni() {
        assert!(get_upsample(8, 39, false));
        assert!(!get_upsample(8, 40, false));
        assert!(get_upsample(16, 0, false));
        assert!(!get_upsample(17, 0, false));
        assert!(get_upsample(8, 0, true));
        assert!(!get_upsample(9, 0, true));
    }

    #[test]
    fn kenar_araligi_tablosu() {
        use IntraPredMode as M;
        assert_eq!(required_range(M::Dc, 8, 4, 0), (4, 8));
        assert_eq!(required_range(M::Dc128, 64, 64, 0), (0, 0));
        assert_eq!(required_range(M::Z1, 8, 4, 0), (0, 12));
        assert_eq!(required_range(M::Z2, 8, 4, 93), (4, 8));
        // Z3 bayraksız: h + min(w,h).
        assert_eq!(required_range(M::Z3, 8, 4, 183), (8, 0));
        // Z3 kenar filtresi etkin ve upsample uygun (angle-180 = 3): w + h.
        assert_eq!(required_range(M::Z3, 8, 4, 183 | (1 << 10)), (12, 0));
        assert_eq!(required_range(M::Z3, 8, 8, 183 | (1 << 10)), (16, 0));
        // Z3 upsample uygun değil (wh = 40 > 16), kenar filtresi gücü 3: w + h.
        assert_eq!(required_range(M::Z3, 32, 8, 203 | (1 << 10)), (40, 0));
    }

    #[cfg(feature = "std")]
    #[test]
    fn gecersiz_kenar_dilimi_panikler() {
        let bytes = [0u8; 4];
        let edge = Edge::new(&bytes, 2);
        let mut dst = [0u8; 16];
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            super::intra_pred::<8>(
                IntraPredMode::Dc,
                &mut dst,
                4,
                edge,
                4,
                4,
                0,
                0,
                0,
                BitDepth::Eight,
                255,
            );
        }));
        assert!(result.is_err(), "kısa kenar dilimi panik üretmeliydi");
    }

    #[test]
    fn cfl_pred_dc128_ve_tek_kenar_kipleri_gereksiz_komsu_istemez() {
        use crate::dsp::ipred::Edge;
        use crate::frame::BitDepth;

        let mut dst = [0u8; 16];
        let ac = [0i16; 16];
        super::cfl_pred_dc_128::<8>(
            &mut dst,
            4,
            Edge::new(&[], 0),
            4,
            4,
            &ac,
            0,
            BitDepth::Eight,
            255,
        );
        assert_eq!(dst, [128u8; 16]);
    }

    #[test]
    fn cfl_ac_tasan_luma_uzunluguyla_ciktiyi_degistirmez() {
        use crate::frame::BitDepth;

        let mut ac = [9i16; 16];
        super::cfl_ac_444::<8>(&mut ac, &[7u8; 16], usize::MAX, 0, 0, 4, 4, BitDepth::Eight);
        assert_eq!(ac, [9; 16]);
    }
}
