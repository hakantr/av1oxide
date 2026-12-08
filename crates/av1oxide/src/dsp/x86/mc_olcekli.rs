//! MC ölçekli AVX2 çekirdekleri (8 bpc) — F4-MC b (P33): `mc_scaled[0..9]`
//! (`put`), `mct_scaled[0..9]` (`prep`); 9 adet 8-tap birleşimi + bilinear.
//!
//! ## Sözleşme
//!
//! Kaynak dolgu hücresi (blok satırı −3, sütunu −3). Çıktı sütunu `x`'in kaynak
//! ofseti `(mx + x·dx) >> 10`, alt piksel `((mx + x·dx) & 1023) >> 6`; çıktı
//! satırı `y` için `(my + y·dy) >> 10` ve `((my + y·dy) & 1023) >> 6`.
//! **Okuma bölgesi** (8-tap): dolgu satırları `0 ..= ((my + dy·(h−1)) >> 10) + 7`,
//! sütunları `0 ..= ((mx + dx·(w−1)) >> 10) + 7`; bilinear: satırlar
//! `3 ..= son + 4`, sütunlar `3 ..= son + 4`. Gövde yalnız bu bölgeyi okur
//! (sütun başına 8 / 2 baytlık yükleme, aşım yok). Girişte O(1) denetim
//! ([`crate::dsp::mc::olcekli_sozlesmesi`]): `w` 2'nin kuvveti 2…128, `h`
//! 1…128 (OBMC üst komşusu `3·2^k` yükseklik; satır döngüsü `h`'den bağımsız),
//! `mx`, `my` 0…1023, `dx`, `dy` 1…2048 (AV1 ölçek sınırı), bölgenin son
//! baytı kaynak diliminde, hedef `h` satır × `w` (`prep` `w·h`). Sözleşme dışı
//! girdi skalere devreder ve sayılır.
//!
//! ## Yöntem
//!
//! - **Sütun önhesabı** (çağrı başına bir kez): her sütunun kaynak ofseti ve
//!   filtresi (`u64`; alt piksel 0'da `[0, 0, 0, 64, 0, 0, 0, 0]`:
//!   `(64·s + 2) >> 2 = s << 4`, skaler "filtre yok" yoluyla aynı).
//! - **Yatay** (8-tap): 4 sütunluk alt grup için kaynaktan tek 16 baytlık
//!   yükleme (alt gruptaki sütunların ofsetleri en çok 6 fark eder, `dx <= 2048`);
//!   her sütunun 8 baytlık penceresi iki `pshufb` ile (bayt 0..3 / 4..7) ayrılır,
//!   dizin ve süzgeç baytları çağrı başına bir kez hazırlanır; `pmaddubsw` +
//!   `pmaddwd(·, 1)`, iki yarının toplamı, `(Σ + 2) >> 2`. Bilinear: sütun başına 2 bayt
//!   ve `(16−m, m)` ağırlığı, `pmaddubsw` (kaydırmasız).
//! - **Dikey**: 8-tap 8 satırlık halka (skalerle aynı döndürme), satır
//!   ikilileri `punpck*wd` + `pmaddwd`; satır filtresi alt piksel 0'da
//!   `[0, 0, 0, 64, …]` (`put` `(64·m + 512) >> 10 = (m + 8) >> 4`, `prep` `m`).
//!   Bilinear 2 satırlık halka. `put` `(Σ + 512) >> 10` (bilinear
//!   `(Σ + 128) >> 8`), `prep` `(Σ + 32) >> 6` (bilinear `(Σ + 8) >> 4`).
//! - **`dy = 1024` ve `dy = 2048`** ayrı dallardır (dav1d gibi): satır filtresi
//!   bir kez seçilir, her çıktı satırı tam 1 / 2 yeni ara satır üretir.

#![allow(unsafe_code)]
#![allow(clippy::too_many_arguments)]

use super::mem::{
    Pencere, chunk, chunk_mut, load_i16x16, load_u8x16, store_i16x8, store_i16x16, store_i32x8,
    store_u8x8, store_u8x16,
};
use crate::cpu::Avx2Token;
use crate::dsp::mc::{
    Filter2d, McPrepScaledFn, McPutScaledFn, olcekli_sozlesmesi, skaler_devri_say,
};
use crate::dsp::mc_tables::MC_SUBPEL_FILTERS;
use crate::dsp::scalar::mc as scalar;
use crate::frame::BitDepth;
use core::arch::x86_64::{
    __m128i, __m256i, _mm_add_epi32, _mm_cvtsi32_si128, _mm_cvtsi64_si128, _mm_cvtsi128_si32,
    _mm_cvtsi128_si64, _mm_madd_epi16, _mm_maddubs_epi16, _mm_packs_epi32, _mm_packus_epi16,
    _mm_set_epi64x, _mm_set1_epi32, _mm_setr_epi16, _mm_setzero_si128, _mm_srai_epi32,
    _mm_unpackhi_epi16, _mm_unpacklo_epi16, _mm256_add_epi32, _mm256_and_si256, _mm256_blend_epi16,
    _mm256_castsi128_si256, _mm256_castsi256_si128, _mm256_extract_epi32, _mm256_extracti128_si256,
    _mm256_inserti128_si256, _mm256_madd_epi16, _mm256_maddubs_epi16, _mm256_min_epi32,
    _mm256_mullo_epi32, _mm256_packs_epi32, _mm256_packus_epi16, _mm256_permute2x128_si256,
    _mm256_permute4x64_epi64, _mm256_permutevar8x32_epi32, _mm256_set1_epi16, _mm256_set1_epi32,
    _mm256_setr_epi8, _mm256_setr_epi16, _mm256_setr_epi32, _mm256_setr_epi64x,
    _mm256_shuffle_epi8, _mm256_slli_epi32, _mm256_srai_epi32, _mm256_srli_epi32, _mm256_sub_epi32,
    _mm256_unpackhi_epi16, _mm256_unpacklo_epi16,
};

/// Bilinear yuva indeksi.
const BILIN: usize = 9;
/// Alt piksel 0 ("filtre yok") yerine geçen birim filtre: tap 3 = 64.
const BIRIM: i64 = 64 << 24;

/// Bütün alt piksel filtreleri `u64` olarak (derleme zamanında): `[tablo][p]`,
/// `p` 0…15 (0 → birim). Satır ve sütun başına filtre seçimi tek tablo okuması
/// (P34: dizi `map` kapanışlı çevirme satır içine alınmıyordu).
static FILTRE_U64: [[i64; 16]; 6] = filtre_tablosu();

const fn filtre_tablosu() -> [[i64; 16]; 6] {
    let mut t = [[BIRIM; 16]; 6];
    let mut k = 0;
    while k < 6 {
        let mut p = 1;
        while p < 16 {
            let f = &MC_SUBPEL_FILTERS[k][p - 1];
            let mut v = 0i64;
            let mut i = 0;
            while i < 8 {
                v |= ((f[i] as u8) as i64) << (8 * i);
                i += 1;
            }
            t[k][p] = v;
            p += 1;
        }
        k += 1;
    }
    t
}

/// Filtre: `tablo` (0…5) ve alt piksel `p` (0…15; 0 → birim).
#[inline]
pub(super) fn filtre(tablo: usize, p: usize) -> i64 {
    FILTRE_U64[tablo][p]
}

/// `w`'ye göre yatay, `h`'ye göre dikey tablo (dav1d `GET_H/V_FILTER`).
pub(super) fn tablolar(f: Filter2d, w: usize, h: usize) -> (usize, usize) {
    let (kh, kv) = (f.horizontal_table(), f.vertical_table());
    (
        if w > 4 { kh } else { 3 + (kh & 1) },
        if h > 4 { kv } else { 3 + (kv & 1) },
    )
}

/// Çıktı hedefi: `put` (`dst`, adım) ya da `prep` (`tmp`, adım `w`).
struct Hedef<'a> {
    dst: &'a mut [u8],
    tmp: &'a mut [i16],
    ds: usize,
}

/// Bir çıktı satırının 16 sütununu (`i32` iki yarı, lane düzeni) yuvarlar ve
/// yazar: `x` sütun başı, `w` blok genişliği.
#[target_feature(enable = "avx2")]
#[inline]
fn sakla<const PREP: bool>(
    hd: &mut Hedef<'_>,
    y: usize,
    x: usize,
    w: usize,
    lo: __m256i,
    hi: __m256i,
) {
    let v = _mm256_packs_epi32(lo, hi); // 16 × i16, sütun sırası (lane başına)
    if PREP {
        let o = y * w + x;
        let n = (w - x).min(16);
        if n == 16 {
            store_i16x16(chunk_mut(hd.tmp, o), v);
        } else {
            let l = _mm256_castsi256_si128(v);
            match n {
                8 => store_i16x8(chunk_mut(hd.tmp, o), l),
                4 => {
                    let b = _mm_cvtsi128_si64(l).to_le_bytes();
                    for (k, t) in hd.tmp[o..o + 4].iter_mut().enumerate() {
                        *t = i16::from_le_bytes([b[2 * k], b[2 * k + 1]]);
                    }
                }
                _ => {
                    let b = _mm_cvtsi128_si32(l).to_le_bytes();
                    hd.tmp[o] = i16::from_le_bytes([b[0], b[1]]);
                    hd.tmp[o + 1] = i16::from_le_bytes([b[2], b[3]]);
                }
            }
        }
    } else {
        let p = _mm256_permute4x64_epi64::<0xd8>(_mm256_packus_epi16(v, v));
        let l = _mm256_castsi256_si128(p);
        let o = y * hd.ds + x;
        match (w - x).min(16) {
            16 => store_u8x16(chunk_mut(hd.dst, o), l),
            8 => store_u8x8(chunk_mut(hd.dst, o), l),
            4 => chunk_mut::<u8, 4>(hd.dst, o).copy_from_slice(&_mm_cvtsi128_si32(l).to_le_bytes()),
            _ => chunk_mut::<u8, 2>(hd.dst, o)
                .copy_from_slice(&_mm_cvtsi128_si32(l).to_le_bytes()[..2]),
        }
    }
}

/// 16 baytlık kaynak penceresi: dilimin içindeyse tek yükleme, sonda (okuma
/// bölgesinden artan baytlar dilimde yoksa) sıfırla tamamlanmış kopya. Sütun
/// pencereleri yalnız bölge içindeki baytları kullanır; artan baytlar sonuca girmez.
macro_rules! ld16 {
    ($src:expr, $o:expr) => {{
        let (src, o): (&[u8], usize) = ($src, $o);
        if o + 16 <= src.len() {
            load_u8x16(chunk::<u8, 16>(src, o))
        } else {
            let mut t = [0u8; 16];
            let n = src.len().saturating_sub(o).min(16);
            t[..n].copy_from_slice(&src[o..o + n]);
            load_u8x16(&t)
        }
    }};
}

/// Satır filtresi `fv`'nin (`u64`, 8 × `i8`) `pmaddwd` katsayı ikilileri.
#[inline]
pub(super) const fn kat_ikili(fv: i64, j: usize) -> i32 {
    let a = (fv >> (16 * j)) as i8 as i32;
    let b = (fv >> (16 * j + 8)) as i8 as i32;
    (a & 0xffff) | (b << 16)
}

/// Dikey filtre katsayı ikilileri: `[tablo][alt piksel][j]` = `(f[2j], f[2j+1])`
/// `pmaddwd` dword'ü (derleme zamanında; satır başına tek bellek işlenenli yayın).
static KAT_TAB: [[[i32; 4]; 16]; 6] = kat_tablosu();

const fn kat_tablosu() -> [[[i32; 4]; 16]; 6] {
    let t = filtre_tablosu();
    let mut o = [[[0i32; 4]; 16]; 6];
    let mut k = 0;
    while k < 6 {
        let mut p = 0;
        while p < 16 {
            let mut j = 0;
            while j < 4 {
                o[k][p][j] = kat_ikili(t[k][p], j);
                j += 1;
            }
            p += 1;
        }
        k += 1;
    }
    o
}

/// Şerit çekirdeği makrosu: `$ad` işlevi bir 8 sütunluk şeridi (`x0`) tüm `h`
/// satır boyunca işler. `$yuk` makrosu bir ara satırın iki 16 baytlık kaynak
/// penceresini verir (`$hizli`: denetimi şerit başında yapılmış satır imleci;
/// yavaş: dilim sonunda kopyalı yükleme). `$pen` hızlı yolda `Pencere`.
macro_rules! serit_fn {
    ($ad:ident, $pen:ty, $cinit:ident, $yuk:ident) => {
        #[target_feature(enable = "avx2")]
        #[allow(unused_variables, unused_assignments)]
        fn $ad<const PREP: bool>(
            hd: &mut Hedef<'_>,
            src: &[u8],
            pen: $pen,
            g: &Gov,
            x0: usize,
            n: usize,
        ) {
            let (ss, w, h, th, tv, r0) = (g.ss, g.w, g.h, g.th, g.tv, g.r0);
            let bir = _mm256_set1_epi16(1);
            let iki = _mm256_set1_epi32(2);
            let yuv = _mm256_set1_epi32(if PREP { 32 } else { 512 });
            let wswap = _mm256_setr_epi8(
                2, 3, 0, 1, 6, 7, 4, 5, 10, 11, 8, 9, 14, 15, 12, 13, 2, 3, 0, 1, 6, 7, 4, 5, 10,
                11, 8, 9, 14, 15, 12, 13,
            );
            let yay = _mm256_setr_epi8(
                0, 0, 0, 0, 4, 4, 4, 4, 8, 8, 8, 8, 12, 12, 12, 12, 0, 0, 0, 0, 4, 4, 4, 4, 8, 8,
                8, 8, 12, 12, 12, 12,
            );
            let ofs_yay = _mm256_setr_epi32(0, 0, 0, 0, 4, 4, 4, 4);
            let iota = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
            // --- şerit başı: sütun konumları, kaynak ofsetleri, süzgeç baytları ---
            let xs = _mm256_min_epi32(
                _mm256_add_epi32(iota, _mm256_set1_epi32(x0 as i32)),
                _mm256_set1_epi32(w as i32 - 1),
            );
            let pos = _mm256_add_epi32(
                _mm256_set1_epi32(g.mx),
                _mm256_mullo_epi32(xs, _mm256_set1_epi32(g.dx)),
            );
            let ofs = _mm256_srli_epi32::<10>(pos);
            let idx = _mm256_and_si256(_mm256_srli_epi32::<6>(pos), _mm256_set1_epi32(15));
            let ob0 = _mm256_extract_epi32::<0>(ofs) as usize;
            let ob1 = _mm256_extract_epi32::<4>(ofs) as usize;
            let rel = _mm256_sub_epi32(ofs, _mm256_permutevar8x32_epi32(ofs, ofs_yay));
            let ia = _mm256_add_epi32(
                _mm256_shuffle_epi8(rel, yay),
                _mm256_set1_epi32(0x0302_0100),
            );
            let ib = _mm256_add_epi32(ia, _mm256_set1_epi32(0x0404_0404));
            let mut ix = [0i32; 8];
            store_i32x8(&mut ix, idx);
            let ft = &FILTRE_U64[th];
            let a0 = _mm256_setr_epi64x(
                ft[ix[0] as usize & 15],
                ft[ix[1] as usize & 15],
                ft[ix[2] as usize & 15],
                ft[ix[3] as usize & 15],
            );
            let a1 = _mm256_setr_epi64x(
                ft[ix[4] as usize & 15],
                ft[ix[5] as usize & 15],
                ft[ix[6] as usize & 15],
                ft[ix[7] as usize & 15],
            );
            let dsec = _mm256_setr_epi32(0, 2, 4, 6, 1, 3, 5, 7);
            let q0 = _mm256_permutevar8x32_epi32(a0, dsec);
            let q1 = _mm256_permutevar8x32_epi32(a1, dsec);
            let fa = _mm256_permute2x128_si256::<0x20>(q0, q1);
            let fb = _mm256_permute2x128_si256::<0x31>(q0, q1);
            #[allow(unused_mut)]
            let mut cur = $cinit!(pen, ob0, ob1);
            // Bir ara satırın yatay sonucu: 8 sütun, dword başına bir `i32`.
            macro_rules! yatay {
                ($r:expr) => {{
                    let (lo, hi) = $yuk!(src, ss, ob0, ob1, cur, $r);
                    let d = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(lo), hi);
                    let a = _mm256_shuffle_epi8(d, ia);
                    let b = _mm256_shuffle_epi8(d, ib);
                    let sa = _mm256_madd_epi16(_mm256_maddubs_epi16(a, fa), bir);
                    let sb = _mm256_madd_epi16(_mm256_maddubs_epi16(b, fb), bir);
                    _mm256_srai_epi32::<2>(_mm256_add_epi32(_mm256_add_epi32(sa, sb), iki))
                }};
            }
            macro_rules! cift {
                ($a:expr, $b:expr) => {
                    _mm256_blend_epi16::<0xaa>($a, _mm256_slli_epi32::<16>($b))
                };
            }
            // Başlangıç penceresi: ara satırlar `r0 .. r0 + 8`.
            let t0 = yatay!(r0);
            let t1 = yatay!(r0 + 1);
            let t2 = yatay!(r0 + 2);
            let t3 = yatay!(r0 + 3);
            let t4 = yatay!(r0 + 4);
            let t5 = yatay!(r0 + 5);
            let t6 = yatay!(r0 + 6);
            let t7 = yatay!(r0 + 7);
            let mut p0 = cift!(t0, t1);
            let mut p1 = cift!(t2, t3);
            let mut p2 = cift!(t4, t5);
            let mut p3 = cift!(t6, t7);
            let mut son = r0 + 7; // pencerenin son ara satırı
            let kt = &KAT_TAB[tv];
            for y in 0..h {
                let pl = g.plan[y & 127];
                if pl >= 16 {
                    if pl < 32 {
                        son += 1;
                        let t = yatay!(son);
                        let s0 = _mm256_shuffle_epi8(p0, wswap);
                        let s1 = _mm256_shuffle_epi8(p1, wswap);
                        let s2 = _mm256_shuffle_epi8(p2, wswap);
                        let s3 = _mm256_shuffle_epi8(p3, wswap);
                        p0 = _mm256_blend_epi16::<0xaa>(s0, s1);
                        p1 = _mm256_blend_epi16::<0xaa>(s1, s2);
                        p2 = _mm256_blend_epi16::<0xaa>(s2, s3);
                        p3 = cift!(s3, t);
                    } else {
                        let ta = yatay!(son + 1);
                        let tb = yatay!(son + 2);
                        son += 2;
                        p0 = p1;
                        p1 = p2;
                        p2 = p3;
                        p3 = cift!(ta, tb);
                    }
                }
                let k = &kt[(pl & 15) as usize];
                let mut acc = _mm256_add_epi32(
                    _mm256_madd_epi16(p0, _mm256_set1_epi32(k[0])),
                    _mm256_madd_epi16(p1, _mm256_set1_epi32(k[1])),
                );
                acc = _mm256_add_epi32(acc, _mm256_madd_epi16(p2, _mm256_set1_epi32(k[2])));
                acc = _mm256_add_epi32(acc, _mm256_madd_epi16(p3, _mm256_set1_epi32(k[3])));
                acc = _mm256_add_epi32(acc, yuv);
                acc = if PREP {
                    _mm256_srai_epi32::<6>(acc)
                } else {
                    _mm256_srai_epi32::<10>(acc)
                };
                let v = _mm_packs_epi32(
                    _mm256_castsi256_si128(acc),
                    _mm256_extracti128_si256::<1>(acc),
                );
                if PREP {
                    let o = y * w + x0;
                    match n {
                        8 => store_i16x8(chunk_mut(hd.tmp, o), v),
                        4 => chunk_mut::<i16, 4>(hd.tmp, o).copy_from_slice(&{
                            let b = _mm_cvtsi128_si64(v).to_le_bytes();
                            [
                                i16::from_le_bytes([b[0], b[1]]),
                                i16::from_le_bytes([b[2], b[3]]),
                                i16::from_le_bytes([b[4], b[5]]),
                                i16::from_le_bytes([b[6], b[7]]),
                            ]
                        }),
                        _ => {
                            let b = _mm_cvtsi128_si32(v).to_le_bytes();
                            hd.tmp[o] = i16::from_le_bytes([b[0], b[1]]);
                            hd.tmp[o + 1] = i16::from_le_bytes([b[2], b[3]]);
                        }
                    }
                } else {
                    let q = _mm_packus_epi16(v, v);
                    let o = y * hd.ds + x0;
                    match n {
                        8 => store_u8x8(chunk_mut(hd.dst, o), q),
                        4 => chunk_mut::<u8, 4>(hd.dst, o)
                            .copy_from_slice(&_mm_cvtsi128_si32(q).to_le_bytes()),
                        _ => chunk_mut::<u8, 2>(hd.dst, o)
                            .copy_from_slice(&_mm_cvtsi128_si32(q).to_le_bytes()[..2]),
                    }
                }
            }
        }
    };
}

/// Hızlı yol yüklemesi: tek satır imleci (`ob0`'dan 32 bayt), iki 16 baytlık pencere.
macro_rules! yuk_hizli {
    ($src:expr, $ss:expr, $ob0:expr, $ob1:expr, $cur:ident, $r:expr) => {{
        let sat = $cur.satirlar::<1, 32>()[0];
        let d = ($ob1 - $ob0) & 15;
        (
            load_u8x16(chunk::<u8, 16>(sat, 0)),
            load_u8x16(chunk::<u8, 16>(sat, d)),
        )
    }};
}

/// Yavaş yol yüklemesi: bölgenin son baytları dilimin sonuna yakınsa kopyalı yükleme.
macro_rules! yuk_yavas {
    ($src:expr, $ss:expr, $ob0:expr, $ob1:expr, $cur:ident, $r:expr) => {{
        let taban = $r * $ss;
        (ld16!($src, taban + $ob0), ld16!($src, taban + $ob1))
    }};
}

macro_rules! cinit_hizli {
    ($pen:expr, $ob0:expr, $ob1:expr) => {
        $pen.imlec::<32>($ob0)
    };
}
macro_rules! cinit_yavas {
    ($pen:expr, $ob0:expr, $ob1:expr) => {
        ()
    };
}
serit_fn!(serit_hizli, Pencere<'_>, cinit_hizli, yuk_hizli);
serit_fn!(serit_yavas, (), cinit_yavas, yuk_yavas);

/// 8-tap ölçekli çağrı bağlamı (şeritler arasında ortak).
struct Gov {
    ss: usize,
    w: usize,
    h: usize,
    th: usize,
    tv: usize,
    r0: usize,
    mx: i32,
    dx: i32,
    plan: [u8; 128],
}

/// 8-tap ölçekli gövde (dav1d `put/prep_8tap_scaled` şerit düzeni): çıktı 8
/// sütunluk şeritler hâlinde, her şerit tüm `h` satırı boyunca yazmaçlarda
/// taşınan dikey pencereyle işlenir (ara tampon / halka bellek yok). Dikey
/// pencere 4 `ymm`: sütun başına dword = (eski satır, yeni satır) `i16` çifti
/// (`P0 = (r0,r1) … P3 = (r6,r7)`), böylece dikey süzgeç 4 `pmaddwd`;
/// pencerenin 1 satır kayması word takasıyla (`pshufb`) + `pblendw`, 2 satır
/// kayması yazmaç kopyasıyla yapılır. Yatay adımda 4 sütunluk alt grup için
/// kaynaktan tek 16 baytlık yükleme (alt gruptaki sütunların ofseti en çok 8
/// fark eder), sütun pencereleri `pshufb` ile ayrılır (`ia/ib`), süzgeç baytları
/// `fa/fb` yazmaçlarındadır; şerit başında vektörde hazırlanır. Satır başına yeni
/// ara satır sayısı (0/1/2) ve dikey süzgeç dizini çağrı başına bir kez `plan`'a
/// yazılır, her şerit aynı planı yineler.
#[target_feature(enable = "avx2")]
fn olcekli8<const PREP: bool>(
    hd: &mut Hedef<'_>,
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
    let mut g = Gov {
        ss,
        w,
        h,
        th,
        tv,
        r0: (my >> 10) as usize,
        mx,
        dx,
        plan: [0u8; 128],
    };
    // Satır planı: bit 0..3 dikey süzgeç alt pikseli, bit 4..5 bu çıktı satırından
    // önce eklenecek yeni ara satır sayısı (`dy <= 2048` → en çok 2).
    {
        let mut yy = my;
        let mut onceki = my >> 10;
        for p in g.plan.iter_mut().take(h) {
            let sat = yy >> 10;
            *p = (((yy & 1023) >> 6) as u8) | (((sat - onceki) as u8) << 4);
            onceki = sat;
            yy += dy;
        }
    }
    let nsat = (((my + dy * (h as i32 - 1)) >> 10) as usize + 8) - g.r0;
    let mut x0 = 0usize;
    while x0 < w {
        let n = (w - x0).min(8);
        // Şeridin en sağ sütununun 16 baytlık penceresi `ob1 + 16`'ya kadar uzanır;
        // 32 baytlık imleç için `ob0 + 32` gerekir. `ob0`/`ob1` şerit başında hesaplanır.
        let ob0 = ((mx + x0 as i32 * dx) >> 10) as usize;
        let ob1 = ((mx + (x0 + 4).min(w - 1) as i32 * dx) >> 10) as usize;
        let genis = ob1 + 16;
        let hizli = if n == 8 {
            Pencere::yeni(src, g.r0 * ss, ss, nsat, (ob0 + 32).max(genis))
        } else {
            None
        };
        if let Some(pen) = hizli {
            serit_hizli::<PREP>(hd, src, pen, &g, x0, n);
        } else {
            serit_yavas::<PREP>(hd, src, (), &g, x0, n);
        }
        x0 += 8;
    }
}

/// Bilinear yatay: sütun başına `(s[o+3], s[o+4])` ve `(16−m, m)`.
#[target_feature(enable = "avx2")]
#[inline]
fn yatay2<const R: usize>(
    ara: &mut [i16; R],
    src: &[u8],
    taban: usize,
    ofs: &[usize],
    agr: &[i16],
    gw: usize,
) {
    let p = |x: usize| i16::from_le_bytes(*chunk(src, taban + ofs[x] + 3));
    let mut g = 0;
    while g < gw {
        let s = _mm256_setr_epi16(
            p(g),
            p(g + 1),
            p(g + 2),
            p(g + 3),
            p(g + 4),
            p(g + 5),
            p(g + 6),
            p(g + 7),
            p(g + 8),
            p(g + 9),
            p(g + 10),
            p(g + 11),
            p(g + 12),
            p(g + 13),
            p(g + 14),
            p(g + 15),
        );
        let a = load_i16x16(chunk(agr, g));
        store_i16x16(chunk_mut(ara, g), _mm256_maddubs_epi16(s, a));
        g += 16;
    }
}

/// Bilinear ölçekli gövde.
#[target_feature(enable = "avx2")]
/// `G` sütun kapasitesi (`w.max(16)`), `R = G + 16`.
fn olcekli2<const PREP: bool, const G: usize, const R: usize>(
    hd: &mut Hedef<'_>,
    src: &[u8],
    ss: usize,
    w: usize,
    h: usize,
    mx: i32,
    my: i32,
    dx: i32,
    dy: i32,
) {
    let gw = w.max(16);
    let mut ofs = [0usize; G];
    // `(16 − m) | m << 8`: `pmaddubsw` ağırlık ikilisi.
    let mut agr = [0i16; G];
    for x in 0..gw {
        if x < w {
            let t = mx + x as i32 * dx;
            ofs[x] = (t >> 10) as usize;
            let m = (t & 1023) >> 6;
            agr[x] = ((16 - m) | (m << 8)) as i16;
        } else {
            ofs[x] = ofs[w - 1];
        }
    }
    let mut halka = [[0i16; R]; 2];
    let mut in_y: i32 = -2;
    let mut my = my;
    let yuv = _mm256_set1_epi32(if PREP { 8 } else { 128 });
    for y in 0..h {
        let src_y = my >> 10;
        while in_y < src_y {
            // Ara satır `in_y` → dolgu satırı `in_y + 5`.
            let slot = (in_y & 1) as usize;
            yatay2(
                &mut halka[slot],
                src,
                (in_y + 5) as usize * ss,
                &ofs,
                &agr,
                gw,
            );
            in_y += 1;
        }
        let m = (my & 1023) >> 6;
        let k = _mm256_set1_epi32((16 - m) | (m << 16));
        let (ra, rb) = (
            &halka[(src_y & 1) as usize],
            &halka[((src_y + 1) & 1) as usize],
        );
        let mut x = 0;
        while x < w {
            let a = load_i16x16(chunk(ra, x));
            let b = load_i16x16(chunk(rb, x));
            let lo = _mm256_add_epi32(_mm256_madd_epi16(_mm256_unpacklo_epi16(a, b), k), yuv);
            let hi = _mm256_add_epi32(_mm256_madd_epi16(_mm256_unpackhi_epi16(a, b), k), yuv);
            let (lo, hi) = if PREP {
                (_mm256_srai_epi32::<4>(lo), _mm256_srai_epi32::<4>(hi))
            } else {
                (_mm256_srai_epi32::<8>(lo), _mm256_srai_epi32::<8>(hi))
            };
            sakla::<PREP>(hd, y, x, w, lo, hi);
            x += 16;
        }
        my += dy;
    }
}

/// 8-tap giriş (şerit çekirdeği genişlikten bağımsızdır).
#[target_feature(enable = "avx2")]
fn olcekli8_w<const PREP: bool>(
    hd: &mut Hedef<'_>,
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
    olcekli8::<PREP>(hd, src, ss, w, h, mx, my, dx, dy, f)
}

/// Bilinear dar yol (`w = N` ∈ {2, 4, 8}): xmm; sütun başına `(s[o+3], s[o+4])`
/// bayt ikilisi tek `u32`/`u64` kelimede toplanır (`N` sütun, fazlası yok),
/// `pmaddubsw` ağırlığı `(16−m, m)`, dikey `pmaddwd`. Aritmetik geniş yolla aynı.
#[target_feature(enable = "avx2")]
fn olcekli2_dar<const PREP: bool, const N: usize>(
    hd: &mut Hedef<'_>,
    src: &[u8],
    ss: usize,
    h: usize,
    mx: i32,
    my: i32,
    dx: i32,
    dy: i32,
) {
    let mut ofs = [0usize; N];
    let mut agr = [0i16; 8];
    for x in 0..N {
        let t = mx + x as i32 * dx;
        ofs[x] = (t >> 10) as usize;
        let m = (t & 1023) >> 6;
        agr[x] = ((16 - m) | (m << 8)) as i16;
    }
    let a = _mm_setr_epi16(
        agr[0], agr[1], agr[2], agr[3], agr[4], agr[5], agr[6], agr[7],
    );
    // Dolgu satırı tabanından `N` sütunun bayt ikilileri → `pmaddubsw`.
    let yatay = |taban: usize| -> __m128i {
        let p = |x: usize| u64::from(u16::from_le_bytes(*chunk(src, taban + ofs[x] + 3)));
        let s = match N {
            2 => _mm_cvtsi32_si128((p(0) | p(1) << 16) as i32),
            4 => _mm_cvtsi64_si128((p(0) | p(1) << 16 | p(2) << 32 | p(3) << 48) as i64),
            _ => _mm_set_epi64x(
                (p(4) | p(5) << 16 | p(6) << 32 | p(7) << 48) as i64,
                (p(0) | p(1) << 16 | p(2) << 32 | p(3) << 48) as i64,
            ),
        };
        _mm_maddubs_epi16(s, a)
    };
    let mut halka = [_mm_setzero_si128(); 2];
    let mut in_y: i32 = -2;
    let mut my = my;
    let yuv = _mm_set1_epi32(if PREP { 8 } else { 128 });
    for y in 0..h {
        let src_y = my >> 10;
        while in_y < src_y {
            // Ara satır `in_y` → dolgu satırı `in_y + 5`.
            halka[(in_y & 1) as usize] = yatay((in_y + 5) as usize * ss);
            in_y += 1;
        }
        let m = (my & 1023) >> 6;
        let k = _mm_set1_epi32((16 - m) | (m << 16));
        let (ra, rb) = (
            halka[(src_y & 1) as usize],
            halka[((src_y + 1) & 1) as usize],
        );
        let lo = _mm_add_epi32(_mm_madd_epi16(_mm_unpacklo_epi16(ra, rb), k), yuv);
        let hi = _mm_add_epi32(_mm_madd_epi16(_mm_unpackhi_epi16(ra, rb), k), yuv);
        let (lo, hi) = if PREP {
            (_mm_srai_epi32::<4>(lo), _mm_srai_epi32::<4>(hi))
        } else {
            (_mm_srai_epi32::<8>(lo), _mm_srai_epi32::<8>(hi))
        };
        let v = _mm_packs_epi32(lo, hi);
        if PREP {
            let o = y * N;
            match N {
                8 => store_i16x8(chunk_mut(hd.tmp, o), v),
                4 => {
                    let b = _mm_cvtsi128_si64(v).to_le_bytes();
                    for (k, t) in hd.tmp[o..o + 4].iter_mut().enumerate() {
                        *t = i16::from_le_bytes([b[2 * k], b[2 * k + 1]]);
                    }
                }
                _ => {
                    let b = _mm_cvtsi128_si32(v).to_le_bytes();
                    hd.tmp[o] = i16::from_le_bytes([b[0], b[1]]);
                    hd.tmp[o + 1] = i16::from_le_bytes([b[2], b[3]]);
                }
            }
        } else {
            let p = _mm_packus_epi16(v, v);
            let o = y * hd.ds;
            match N {
                8 => store_u8x8(chunk_mut(hd.dst, o), p),
                4 => *chunk_mut::<u8, 4>(hd.dst, o) = _mm_cvtsi128_si32(p).to_le_bytes(),
                _ => {
                    let b = _mm_cvtsi128_si32(p).to_le_bytes();
                    *chunk_mut::<u8, 2>(hd.dst, o) = [b[0], b[1]];
                }
            }
        }
        my += dy;
    }
}

/// Bilinear genişlik sınıfı seçimi.
#[target_feature(enable = "avx2")]
fn olcekli2_w<const PREP: bool>(
    hd: &mut Hedef<'_>,
    src: &[u8],
    ss: usize,
    w: usize,
    h: usize,
    mx: i32,
    my: i32,
    dx: i32,
    dy: i32,
) {
    match w {
        ..=2 => olcekli2_dar::<PREP, 2>(hd, src, ss, h, mx, my, dx, dy),
        4 => olcekli2_dar::<PREP, 4>(hd, src, ss, h, mx, my, dx, dy),
        8 => olcekli2_dar::<PREP, 8>(hd, src, ss, h, mx, my, dx, dy),
        16 => olcekli2::<PREP, 16, 32>(hd, src, ss, w, h, mx, my, dx, dy),
        32 => olcekli2::<PREP, 32, 48>(hd, src, ss, w, h, mx, my, dx, dy),
        64 => olcekli2::<PREP, 64, 80>(hd, src, ss, w, h, mx, my, dx, dy),
        _ => olcekli2::<PREP, 128, 144>(hd, src, ss, w, h, mx, my, dx, dy),
    }
}

/// Bit derinliğine göre skaler gövde (P34 16 bpc gövdesinin devri de).
pub(super) fn put_skaler<const F: usize>(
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
    bd: BitDepth,
    bdmax: u16,
) {
    let f = Filter2d::from_index(F).unwrap_or(Filter2d::Regular);
    macro_rules! cagir {
        ($b:literal) => {
            if F == BILIN {
                scalar::put_bilin_scaled::<$b>(dst, ds, src, ss, w, h, mx, my, dx, dy, bd, bdmax)
            } else {
                scalar::put_8tap_scaled::<$b>(dst, ds, src, ss, w, h, mx, my, dx, dy, f, bd, bdmax)
            }
        };
    }
    match bd {
        BitDepth::Eight => cagir!(8),
        BitDepth::Ten => cagir!(10),
        BitDepth::Twelve => cagir!(12),
    }
}

pub(super) fn prep_skaler<const F: usize>(
    tmp: &mut [i16],
    src: &[u8],
    ss: usize,
    w: usize,
    h: usize,
    mx: i32,
    my: i32,
    dx: i32,
    dy: i32,
    bd: BitDepth,
    bdmax: u16,
) {
    let f = Filter2d::from_index(F).unwrap_or(Filter2d::Regular);
    macro_rules! cagir {
        ($b:literal) => {
            if F == BILIN {
                scalar::prep_bilin_scaled::<$b>(tmp, src, ss, w, h, mx, my, dx, dy, bd, bdmax)
            } else {
                scalar::prep_8tap_scaled::<$b>(tmp, src, ss, w, h, mx, my, dx, dy, f, bd, bdmax)
            }
        };
    }
    match bd {
        BitDepth::Eight => cagir!(8),
        BitDepth::Ten => cagir!(10),
        BitDepth::Twelve => cagir!(12),
    }
}

fn put_giris<const F: usize>(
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
    bd: BitDepth,
    bdmax: u16,
) {
    let ok = bd == BitDepth::Eight
        && ds >= w
        && olcekli_sozlesmesi(F == BILIN, src.len(), ss, w, h, mx, my, dx, dy)
        && h >= 1
        && (h - 1)
            .checked_mul(ds)
            .and_then(|v| v.checked_add(w))
            .is_some_and(|need| dst.len() >= need);
    if !ok {
        skaler_devri_say();
        return put_skaler::<F>(dst, ds, src, ss, w, h, mx, my, dx, dy, bd, bdmax);
    }
    let mut hd = Hedef {
        dst,
        tmp: &mut [],
        ds,
    };
    let f = Filter2d::from_index(F).unwrap_or(Filter2d::Regular);
    if F == BILIN {
        // SAFETY: (1) ISA: bu işlevin adresi yalnız `Avx2Token` ile verilir
        // (`put_scaled_fn`); belirteç AVX2 tespiti + maske izninin kanıtıdır.
        // (2) sınır: `olcekli_sozlesmesi` okuma bölgesinin son baytını kaynak
        // diliminde, hedef denetimi `h` satır × `w` baytı kapsar; erişimler
        // denetimlidir. (3) hizalama/takma ad: `dst` tek `&mut`, `src` `&`.
        unsafe { olcekli2_w::<false>(&mut hd, src, ss, w, h, mx, my, dx, dy) }
    } else {
        // SAFETY: (1) ISA: bu işlevin adresi yalnız `Avx2Token` ile verilir
        // (`put_scaled_fn`); belirteç AVX2 tespitinin kanıtıdır. (2) sınır:
        // `olcekli_sozlesmesi` 8-tap okuma bölgesini, hedef denetimi `h` satır ×
        // `w` baytı kapsar; erişimler denetimlidir. (3) hizalama/takma ad: `dst`
        // tek `&mut`, `src` `&`.
        unsafe { olcekli8_w::<false>(&mut hd, src, ss, w, h, mx, my, dx, dy, f) }
    }
}

fn prep_giris<const F: usize>(
    tmp: &mut [i16],
    src: &[u8],
    ss: usize,
    w: usize,
    h: usize,
    mx: i32,
    my: i32,
    dx: i32,
    dy: i32,
    bd: BitDepth,
    bdmax: u16,
) {
    let ok = bd == BitDepth::Eight
        && olcekli_sozlesmesi(F == BILIN, src.len(), ss, w, h, mx, my, dx, dy)
        && tmp.len() >= w * h;
    if !ok {
        skaler_devri_say();
        return prep_skaler::<F>(tmp, src, ss, w, h, mx, my, dx, dy, bd, bdmax);
    }
    let mut hd = Hedef {
        dst: &mut [],
        tmp,
        ds: w,
    };
    let f = Filter2d::from_index(F).unwrap_or(Filter2d::Regular);
    if F == BILIN {
        // SAFETY: (1) ISA: bu işlevin adresi yalnız `Avx2Token` ile verilir
        // (`prep_scaled_fn`); belirteç AVX2 tespitinin kanıtıdır. (2) sınır:
        // `olcekli_sozlesmesi` bilinear okuma bölgesini, `tmp.len() ≥ w·h` çıktıyı
        // kapsar; erişimler denetimlidir. (3) hizalama/takma ad: `tmp` tek `&mut`,
        // `src` `&`.
        unsafe { olcekli2_w::<true>(&mut hd, src, ss, w, h, mx, my, dx, dy) }
    } else {
        // SAFETY: (1) ISA: bu işlevin adresi yalnız `Avx2Token` ile verilir
        // (`prep_scaled_fn`); belirteç AVX2 tespitinin kanıtıdır. (2) sınır:
        // `olcekli_sozlesmesi` 8-tap okuma bölgesini, `tmp.len() ≥ w·h` çıktıyı
        // kapsar; erişimler denetimlidir. (3) hizalama/takma ad: `tmp` tek `&mut`,
        // `src` `&`.
        unsafe { olcekli8_w::<true>(&mut hd, src, ss, w, h, mx, my, dx, dy, f) }
    }
}

/// `mc_scaled[filtre]` AVX2 yuvası (yalnız belirteçle).
#[must_use]
pub fn put_scaled_fn(_avx2: Avx2Token, f: Filter2d) -> McPutScaledFn {
    match f.index() {
        0 => put_giris::<0>,
        1 => put_giris::<1>,
        2 => put_giris::<2>,
        3 => put_giris::<3>,
        4 => put_giris::<4>,
        5 => put_giris::<5>,
        6 => put_giris::<6>,
        7 => put_giris::<7>,
        8 => put_giris::<8>,
        _ => put_giris::<BILIN>,
    }
}

/// `mct_scaled[filtre]` AVX2 yuvası (yalnız belirteçle).
#[must_use]
pub fn prep_scaled_fn(_avx2: Avx2Token, f: Filter2d) -> McPrepScaledFn {
    match f.index() {
        0 => prep_giris::<0>,
        1 => prep_giris::<1>,
        2 => prep_giris::<2>,
        3 => prep_giris::<3>,
        4 => prep_giris::<4>,
        5 => prep_giris::<5>,
        6 => prep_giris::<6>,
        7 => prep_giris::<7>,
        8 => prep_giris::<8>,
        _ => prep_giris::<BILIN>,
    }
}
