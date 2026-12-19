//! MC warp AVX2 çekirdekleri (8 bpc) — F4-MC b (P33): `warp8x8`, `warp8x8t`.
//!
//! ## Sözleşme
//!
//! Kaynak dolgu hücresi (blok satırı −3, sütunu −3) `15 × 15` piksellik okuma
//! bölgesinin başıdır. Girişte O(1) denetim ([`crate::dsp::mc::warp_sozlesmesi`]):
//! `src_stride ≥ 15`, kaynak dilimi `14·ss + 15 + MC_KUYRUK` bayt (satır başına
//! 16 baytlık yükleme bölgeyi en çok 1 bayt aşar), hedef 8 satır × 8 piksel
//! (`warp8x8` bayt, `warp8x8t` `i16`, satır adımı ≥ 8) ve filtre indeksinin
//! `64 + ((t + 512) >> 10)` bütün `(satır, sütun)` için `[0, 192]` içinde
//! olması — `t` satır ve sütunda doğrusal olduğundan köşe değerleri yeter.
//! Sözleşme dışı girdi skalere devreder ve sayılır.
//!
//! ## Yöntem
//!
//! Süzgeçler tek bayt tablosunda ([`WARP_2B`]) çift/tek dokunuş düzenindedir:
//! `(f0, f2, f4, f6, f1, f3, f5, f7)`; tablo 257 girişe (sıfır) doldurulur, dizin
//! `(t + 512 + 2¹⁶) >> 10` bayta indirgenir (sınır denetimi yok). Bir süzgeç 16 baytlık
//! yüklemeyle `(i, i + 1)` girişlerinden alınır; üst 8 bayt kullanılmaz (`punpckl*`
//! yalnız alt `qword`'leri birleştirir), böylece üst yarı yüklemesi `vinserti128`'in
//! bellek işlenenine katlanır.
//!
//! **Dizinler vektörde.** Bir satırın sekiz süzgeç dizini `t + x·a` (`x = 0..8`) tek
//! yazmaçta tutulur; satır başına `vpaddd` (`+b`; dikeyde `+d`) ve `vpsrld 10`, sonuç
//! 32 baytlık diziye yazılır ve süzgeçler bayt dizinle (`4x`) okunur. Sütun başına
//! tamsayı tümevarım değişkeni yoktur (derleyicinin sekiz yatay + sekiz dikey değişkeni
//! yığına taşırması böyle önlenir); dizin `and`'i de kalkar. `a == 0` (satırda tek
//! süzgeç) çağrı başına seçilir (`A0`): tek arama, yayma.
//!
//! - **Yatay** (satır başına, 15 satır): sekiz süzgeç `(x0 x1 | x4 x5)` ve
//!   `(x2 x3 | x6 x7)` yazmaçlarına dizilir; satırın 16 baytı iki
//!   lane'e yayılır, `pshufb` her çıktı için `(s0, s2, s4, s6, s1, s3, s5, s7)` sırasını
//!   kurar; `pmaddubsw` (ikililer doymaz), `phaddw` çift ve tek yarı toplamlarını verir
//!   (her biri `i16`'ya sığar; ikisi de derleme zamanında bütün süzgeçler için
//!   kanıtlanır), `pmaddwd(·, 8192) + 2¹⁵` sütun başına bir `dword`ün üst yarısına
//!   `(Σ + 4) >> 3` koyar. Sütunlar doğal sırada.
//! - **Dikey** (aktarım yok): ardışık iki çift satır `(r_j, r_{j+2})` `psrld` +
//!   `pblendw` ile sütun başına bir `dword`te birleşir; çıktı satırı `y` için
//!   `(y, y+2)`, `(y+4, y+6)`, `(y+1, y+3)`, `(y+5, y+7)` çiftleri sekiz sütunun
//!   süzgeç katsayı çiftleriyle (`·256`, `punpck*bw` sıfırla) `pmaddwd` edilir; pencere
//!   satır satır kayar (her yatay satır hemen tüketilir). Ham satır tutulmaz: yeni çift
//!   `(r_j, r_{j+2})`, `r_j`'yi üst yarısında taşıyan önceki çiftten `psrld` ile kurulur.
//!   `warp8x8`: `((Σ·256 >> 18) + 1) >> 1` (`packusdw` + `pavgw`), `warp8x8t`:
//!   `((Σ·256 >> 13) + 2) >> 2` (`packssdw` + `pmulhrsw`) — ikisi de
//!   `(Σ + 2¹⁰) >> 11` / `(Σ + 2⁶) >> 7` ile aynı.

#![allow(unsafe_code)]
#![allow(clippy::too_many_arguments)]

use super::mem::{Pencere, chunk, chunk_mut, load_u8x16, store_i16x8, store_u8x8, store_u8x32};
use crate::cpu::Avx2Token;
use crate::dsp::mc::{Warp8x8Fn, Warp8x8tFn, skaler_devri_say, warp_sozlesmesi};
use crate::dsp::mc_tables::{MC_WARP_FILTER, N_WARP_FILTERS};
use crate::dsp::scalar::mc as scalar;
use crate::frame::BitDepth;
use core::arch::x86_64::{
    __m128i, __m256i, _mm_packus_epi16, _mm_shuffle_epi32, _mm_unpackhi_epi16, _mm_unpackhi_epi32,
    _mm_unpackhi_epi64, _mm_unpacklo_epi16, _mm_unpacklo_epi32, _mm_unpacklo_epi64,
    _mm256_add_epi32, _mm256_alignr_epi8, _mm256_avg_epu16, _mm256_blend_epi16,
    _mm256_broadcastq_epi64, _mm256_broadcastsi128_si256, _mm256_castsi128_si256,
    _mm256_castsi256_si128, _mm256_extracti128_si256, _mm256_hadd_epi16, _mm256_inserti128_si256,
    _mm256_madd_epi16, _mm256_maddubs_epi16, _mm256_mulhrs_epi16, _mm256_mullo_epi32,
    _mm256_packs_epi32, _mm256_packus_epi32, _mm256_permute4x64_epi64, _mm256_set1_epi16,
    _mm256_set1_epi32, _mm256_setr_epi8, _mm256_setr_epi32, _mm256_setzero_si256,
    _mm256_shuffle_epi8, _mm256_srai_epi32, _mm256_srli_epi32, _mm256_unpackhi_epi8,
    _mm256_unpackhi_epi32, _mm256_unpacklo_epi8, _mm256_unpacklo_epi16, _mm256_unpacklo_epi32,
    _mm256_unpacklo_epi64,
};

/// Ortak süzgeç tablosu (yatay ve dikey), bayt görünümü: giriş `i` `8i..8i + 8`
/// baytlarında `(f0, f2, f4, f6, f1, f3, f5, f7)`; 257 girişe sıfırla doldurulmuş
/// (dizin bayttır, 16 baytlık yükleme `i + 1`'e taşar).
static WARP_2B: [u8; 257 * 8] = {
    let t = tablo2();
    let mut b = [0u8; 257 * 8];
    let mut i = 0;
    while i < 256 {
        let v = t[i].to_le_bytes();
        let mut k = 0;
        while k < 8 {
            b[8 * i + k] = v[k];
            k += 1;
        }
        i += 1;
    }
    b
};

const fn tablo2() -> [i64; 256] {
    const SIRA: [usize; 8] = [0, 2, 4, 6, 1, 3, 5, 7];
    let mut t = [0i64; 256];
    let mut i = 0;
    while i < N_WARP_FILTERS {
        let mut v = 0u64;
        let mut k = 0;
        while k < 8 {
            v |= ((MC_WARP_FILTER[i][SIRA[k]] as u8) as u64) << (8 * k);
            k += 1;
        }
        t[i] = v as i64;
        i += 1;
    }
    t
}

// Yatay geçişin kesinliği: 8 bit piksellerle (`0..=255`) çift dokunuşların
// (`f0, f2, f4, f6`) ve tek dokunuşların (`f1, f3, f5, f7`) toplamı her süzgeçte `i16`'ya
// sığar; `pmaddubsw` ikilileri bu yarıların alt kümesi olduğundan doymaz.
const _: () = {
    let mut i = 0;
    while i < N_WARP_FILTERS {
        let mut g = 0;
        while g < 2 {
            let (mut arti, mut eksi) = (0i32, 0i32);
            let mut j = 0;
            while j < 4 {
                let c = MC_WARP_FILTER[i][2 * j + g] as i32;
                if c > 0 {
                    arti += c;
                } else {
                    eksi += c;
                }
                j += 1;
            }
            assert!(255 * arti <= i16::MAX as i32 && 255 * eksi >= i16::MIN as i32);
            g += 1;
        }
        i += 1;
    }
};

/// Önyargılı dizin: `indeks(t) = (t + ONYARGI) >> 10`.
const ONYARGI: i32 = 512 + (64 << 10);
/// Dikey geçiş filtre tablosu: `(f0, …, f7)` sırası, küçük sonlu `i64` (P34 16 bpc
/// gövdesi de kullanır).
pub(super) static WARP_V: [i64; N_WARP_FILTERS] = tablo(false);

/// `WARP_V`'nin 256 girişe sıfırla doldurulmuş kopyası (dizin `& 255` ile sınırsız
/// erişimde panik yolu olmasın diye).
pub(super) static WARP_V256: [i64; 256] = {
    let v = tablo(false);
    let mut t = [0i64; 256];
    let mut i = 0;
    while i < N_WARP_FILTERS {
        t[i] = v[i];
        i += 1;
    }
    t
};

/// `WARP_V256` süzgecinin ilk dört katsayısı (`Σ_{k<4}` dword'ü; `i32`'ye bitişik).
pub(super) static WARP_VL: [i32; 288] = bol(false);
/// `WARP_V256` süzgecinin son dört katsayısı (`Σ_{k≥4}` dword'ü).
pub(super) static WARP_VH: [i32; 288] = bol(true);

const fn bol(ust: bool) -> [i32; 288] {
    let mut t = [0i32; 288];
    let mut i = 0;
    while i < 256 {
        let v = WARP_V256[i];
        t[i] = if ust { (v >> 32) as i32 } else { v as i32 };
        i += 1;
    }
    t
}

const fn tablo(yatay: bool) -> [i64; N_WARP_FILTERS] {
    const SIRA: [usize; 8] = [0, 4, 1, 5, 2, 6, 3, 7];
    let mut t = [0i64; N_WARP_FILTERS];
    let mut i = 0;
    while i < N_WARP_FILTERS {
        let mut v = 0u64;
        let mut k = 0;
        while k < 8 {
            let c = MC_WARP_FILTER[i][if yatay { SIRA[k] } else { k }];
            v |= ((c as u8) as u64) << (8 * k);
            k += 1;
        }
        t[i] = v as i64;
        i += 1;
    }
    t
}

/// Warp filtre indeksi `64 + ((t + 512) >> 10)` (sözleşme `[0, 192]`'yi
/// girişte denetler).
#[inline(always)]
pub(super) fn indeks(t: i32) -> usize {
    (64 + ((t + 512) >> 10)) as usize
}

/// `i` girişinin süzgeci `xmm` alt yarısında (üst yarı `i + 1` girişi, kullanılmaz).
#[target_feature(enable = "avx2")]
#[inline]
fn suz(i: u8) -> __m128i {
    load_u8x16(chunk(&WARP_2B, usize::from(i) * 8))
}

/// Sekiz sütunun önyargılı dizin baytları: `x` sütununun dizini `(tv[x] >> 10) as u8`
/// bayt `4x`'tedir (`tv[x] = t + x·a`, önyargılı, sözleşmeyle `[0, 193·2¹⁰)`).
#[target_feature(enable = "avx2")]
#[inline]
fn dizin_baytlari(tv: __m256i) -> [u8; 32] {
    let mut d = [0u8; 32];
    store_u8x32(&mut d, _mm256_srli_epi32::<10>(tv));
    d
}

/// `t + x·a` (`x = 0..8`) dizin yazmacı.
#[target_feature(enable = "avx2")]
#[inline]
fn dizin_yazmaci(t: i32, a: i32) -> __m256i {
    _mm256_add_epi32(
        _mm256_set1_epi32(t),
        _mm256_mullo_epi32(
            _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7),
            _mm256_set1_epi32(a),
        ),
    )
}

/// `[lo | hi]`.
#[target_feature(enable = "avx2")]
#[inline]
fn ikiz(lo: __m128i, hi: __m128i) -> __m256i {
    _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(lo), hi)
}

/// Yatay süzgeçler: `(x0 x1 | x4 x5)`, `(x2 x3 | x6 x7)` (`d`: [`dizin_baytlari`]).
#[target_feature(enable = "avx2")]
#[inline]
fn yatay_suzgec(d: &[u8; 32]) -> (__m256i, __m256i) {
    let f = |x: usize| suz(d[4 * x]);
    (
        _mm256_unpacklo_epi64(ikiz(f(0), f(4)), ikiz(f(1), f(5))),
        _mm256_unpacklo_epi64(ikiz(f(2), f(6)), ikiz(f(3), f(7))),
    )
}

/// Bir kaynak satırının yatay geçişi: sütun başına bir `dword`, üst 16 bitte
/// `(Σ + 4) >> 3` (`i16`); alt 16 bit önemsizdir. Sütunlar doğal sırada.
#[target_feature(enable = "avx2")]
#[inline]
fn yatay_satir(s: &[u8; 16], f01: __m256i, f23: __m256i) -> __m256i {
    // Çıktı `x`: `(s[x], s[x+2], s[x+4], s[x+6], s[x+1], s[x+3], s[x+5], s[x+7])`.
    let ka = _mm256_setr_epi8(
        0, 2, 4, 6, 1, 3, 5, 7, 1, 3, 5, 7, 2, 4, 6, 8, //
        4, 6, 8, 10, 5, 7, 9, 11, 5, 7, 9, 11, 6, 8, 10, 12,
    );
    let kb = _mm256_setr_epi8(
        2, 4, 6, 8, 3, 5, 7, 9, 3, 5, 7, 9, 4, 6, 8, 10, //
        6, 8, 10, 12, 7, 9, 11, 13, 7, 9, 11, 13, 8, 10, 12, 14,
    );
    let v = _mm256_broadcastsi128_si256(load_u8x16(s));
    let p0 = _mm256_maddubs_epi16(_mm256_shuffle_epi8(v, ka), f01);
    let p1 = _mm256_maddubs_epi16(_mm256_shuffle_epi8(v, kb), f23);
    // `[E0 O0 E1 O1 E2 O2 E3 O3 | E4 …]` → `(E + O)·2¹³ + 2¹⁵`.
    _mm256_add_epi32(
        _mm256_madd_epi16(_mm256_hadd_epi16(p0, p1), _mm256_set1_epi16(8192)),
        _mm256_set1_epi32(32768),
    )
}

/// `(r_j, r_{j+2})` satır çifti: `dword` başına alt yarı `r_j`, üst yarı `r_{j+2}`.
#[target_feature(enable = "avx2")]
#[inline]
fn cift(rj: __m256i, rj2: __m256i) -> __m256i {
    _mm256_blend_epi16::<0xAA>(_mm256_srli_epi32::<16>(rj), rj2)
}

/// Dikey süzgeç katsayı çiftleri (`·256`), sütun başına `dword`: `(f0, f2)`, `(f4, f6)`,
/// `(f1, f3)`, `(f5, f7)` (`d`: [`dizin_baytlari`]).
#[target_feature(enable = "avx2")]
#[inline]
fn dikey_suzgec(d: &[u8; 32]) -> [__m256i; 4] {
    let f = |x: usize| suz(d[4 * x]);
    let t1 = _mm256_unpacklo_epi16(ikiz(f(0), f(4)), ikiz(f(1), f(5)));
    let t2 = _mm256_unpacklo_epi16(ikiz(f(2), f(6)), ikiz(f(3), f(7)));
    let u0 = _mm256_unpacklo_epi32(t1, t2);
    let u1 = _mm256_unpackhi_epi32(t1, t2);
    let z = _mm256_setzero_si256();
    [
        _mm256_unpacklo_epi8(z, u0),
        _mm256_unpackhi_epi8(z, u0),
        _mm256_unpacklo_epi8(z, u1),
        _mm256_unpackhi_epi8(z, u1),
    ]
}

/// `Σ·256` (sütun başına `i32`).
#[target_feature(enable = "avx2")]
#[inline]
fn dikey_toplam(
    p02: __m256i,
    p46: __m256i,
    p13: __m256i,
    p57: __m256i,
    k: &[__m256i; 4],
) -> __m256i {
    _mm256_add_epi32(
        _mm256_add_epi32(_mm256_madd_epi16(p02, k[0]), _mm256_madd_epi16(p46, k[1])),
        _mm256_add_epi32(_mm256_madd_epi16(p13, k[2]), _mm256_madd_epi16(p57, k[3])),
    )
}

/// İki çıktı satırı (`y`, `y + 1`) yazılır (`v0`, `v1` = `Σ·256`).
#[target_feature(enable = "avx2")]
#[inline]
fn yaz2<const T: bool>(
    dst: &mut [u8],
    tmp: &mut [i16],
    ds: usize,
    y: usize,
    v0: __m256i,
    v1: __m256i,
) {
    if T {
        // `((Σ·256 >> 13) + 2) >> 2` = `(Σ + 64) >> 7` (`pmulhrsw` 8192).
        let p = _mm256_packs_epi32(_mm256_srai_epi32::<13>(v0), _mm256_srai_epi32::<13>(v1));
        let p = _mm256_permute4x64_epi64::<0xD8>(_mm256_mulhrs_epi16(p, _mm256_set1_epi16(8192)));
        store_i16x8(chunk_mut(tmp, y * ds), _mm256_castsi256_si128(p));
        store_i16x8(
            chunk_mut(tmp, (y + 1) * ds),
            _mm256_extracti128_si256::<1>(p),
        );
    } else {
        // `((Σ·256 >> 18) + 1) >> 1` = `(Σ + 1024) >> 11`; negatifler önce 0'a doyar.
        let p = _mm256_packus_epi32(_mm256_srai_epi32::<18>(v0), _mm256_srai_epi32::<18>(v1));
        let p = _mm256_avg_epu16(p, _mm256_setzero_si256());
        let b = _mm_packus_epi16(_mm256_castsi256_si128(p), _mm256_extracti128_si256::<1>(p));
        // `[y 0-3, y+1 0-3, y 4-7, y+1 4-7]` → `[y 0-7, y+1 0-7]`.
        let b = _mm_shuffle_epi32::<0xD8>(b);
        store_u8x8(chunk_mut(dst, y * ds), b);
        store_u8x8(chunk_mut(dst, (y + 1) * ds), _mm_unpackhi_epi64(b, b));
    }
}

/// 8×8 `i16` aktarımı: `r[0..8]` satırları → sütunlar.
#[target_feature(enable = "avx2")]
#[inline]
pub(super) fn aktar(r: &[__m128i; 16], ilk: usize) -> [__m128i; 8] {
    let a0 = _mm_unpacklo_epi16(r[ilk], r[ilk + 1]);
    let a1 = _mm_unpackhi_epi16(r[ilk], r[ilk + 1]);
    let a2 = _mm_unpacklo_epi16(r[ilk + 2], r[ilk + 3]);
    let a3 = _mm_unpackhi_epi16(r[ilk + 2], r[ilk + 3]);
    let a4 = _mm_unpacklo_epi16(r[ilk + 4], r[ilk + 5]);
    let a5 = _mm_unpackhi_epi16(r[ilk + 4], r[ilk + 5]);
    let a6 = _mm_unpacklo_epi16(r[ilk + 6], r[ilk + 7]);
    let a7 = _mm_unpackhi_epi16(r[ilk + 6], r[ilk + 7]);
    let b0 = _mm_unpacklo_epi32(a0, a2);
    let b1 = _mm_unpackhi_epi32(a0, a2);
    let b2 = _mm_unpacklo_epi32(a1, a3);
    let b3 = _mm_unpackhi_epi32(a1, a3);
    let b4 = _mm_unpacklo_epi32(a4, a6);
    let b5 = _mm_unpackhi_epi32(a4, a6);
    let b6 = _mm_unpacklo_epi32(a5, a7);
    let b7 = _mm_unpackhi_epi32(a5, a7);
    [
        _mm_unpacklo_epi64(b0, b4),
        _mm_unpackhi_epi64(b0, b4),
        _mm_unpacklo_epi64(b1, b5),
        _mm_unpackhi_epi64(b1, b5),
        _mm_unpacklo_epi64(b2, b6),
        _mm_unpackhi_epi64(b2, b6),
        _mm_unpacklo_epi64(b3, b7),
        _mm_unpackhi_epi64(b3, b7),
    ]
}

/// `[lo | hi]` sütun ikilisini `y` satır kaydırır (lane başına `palignr`).
#[target_feature(enable = "avx2")]
#[inline]
pub(super) fn kaydir(hi: __m256i, lo: __m256i, y: usize) -> __m256i {
    match y {
        0 => lo,
        1 => _mm256_alignr_epi8::<2>(hi, lo),
        2 => _mm256_alignr_epi8::<4>(hi, lo),
        3 => _mm256_alignr_epi8::<6>(hi, lo),
        4 => _mm256_alignr_epi8::<8>(hi, lo),
        5 => _mm256_alignr_epi8::<10>(hi, lo),
        6 => _mm256_alignr_epi8::<12>(hi, lo),
        _ => _mm256_alignr_epi8::<14>(hi, lo),
    }
}

/// Warp gövdesi: `T = false` → `warp8x8` (bayt), `true` → `warp8x8t` (`i16`);
/// `A0`: `a == 0` (satırda tek yatay süzgeç).
#[target_feature(enable = "avx2")]
fn warp_govde<const T: bool, const A0: bool>(
    dst: &mut [u8],
    tmp: &mut [i16],
    ds: usize,
    src: &[u8],
    ss: usize,
    abcd: &[i16; 4],
    mx: i32,
    my: i32,
) {
    let [a, b, c, d] = abcd.map(i32::from);
    // 15 kaynak satırı sırayla tüketilir; pencere bir kez doğrulanır (boyutlar sabit
    // olduğundan satır başına denetim kalmaz). `warp_sozlesmesi` girişte
    // `14·ss + 15 + MC_KUYRUK <= src.len()` olduğunu doğruladı.
    let Some(pen) = Pencere::yeni(src, 0, ss, 15, 16) else {
        debug_assert!(
            false,
            "warp: kaynak penceresi sözleşmeyle doğrulanmış olmalı"
        );
        return;
    };
    let mut im = pen.imlec::<16>(0);
    let mut tx = mx + ONYARGI;
    let mut tv = dizin_yazmaci(tx, a);
    let bv = _mm256_set1_epi32(b);
    let mut h = || {
        let [s] = im.satirlar::<1, 16>();
        let (f01, f23) = if A0 {
            let k = _mm256_broadcastq_epi64(suz((tx >> 10) as u8));
            tx += b;
            (k, k)
        } else {
            let f = yatay_suzgec(&dizin_baytlari(tv));
            tv = _mm256_add_epi32(tv, bv);
            f
        };
        yatay_satir(s, f01, f23)
    };
    let (r0, r1, r2, r3, r4) = (h(), h(), h(), h(), h());
    let (r5, r6) = (h(), h());
    // Kayan çiftler: `q[k]` = `(r_{y+k}, r_{y+k+2})`, `k = 0..5`.
    let mut q = [
        cift(r0, r2),
        cift(r1, r3),
        cift(r2, r4),
        cift(r3, r5),
        cift(r4, r6),
    ];
    let mut uv = dizin_yazmaci(my + ONYARGI, c);
    let dv = _mm256_set1_epi32(d);
    let mut k = || {
        let k = dikey_suzgec(&dizin_baytlari(uv));
        uv = _mm256_add_epi32(uv, dv);
        k
    };
    for s in 0..4 {
        let y = 2 * s;
        // `cift` ilk işlenenin yalnız üst yarısını okur: `q[3]`'ün üst yarısı `r_{y+5}`.
        let q5 = cift(q[3], h());
        let v0 = dikey_toplam(q[0], q[4], q[1], q5, &k());
        let q6 = cift(q[4], h());
        let v1 = dikey_toplam(q[1], q5, q[2], q6, &k());
        yaz2::<T>(dst, tmp, ds, y, v0, v1);
        q = [q[2], q[3], q[4], q5, q6];
    }
}

macro_rules! skaler {
    ($bd:expr, $f:ident ( $($a:expr),* )) => {
        match $bd {
            BitDepth::Eight => scalar::$f::<8>($($a),*),
            BitDepth::Ten => scalar::$f::<10>($($a),*),
            BitDepth::Twelve => scalar::$f::<12>($($a),*),
        }
    };
}

fn warp8x8_giris(
    dst: &mut [u8],
    ds: usize,
    src: &[u8],
    ss: usize,
    abcd: &[i16; 4],
    mx: i32,
    my: i32,
    bd: BitDepth,
    bdmax: u16,
) {
    if bd != BitDepth::Eight || !warp_sozlesmesi(src.len(), ss, abcd, mx, my, dst.len(), ds) {
        skaler_devri_say();
        return skaler!(bd, warp8x8(dst, ds, src, ss, abcd, mx, my, bd, bdmax));
    }
    // SAFETY: (1) ISA: bu işlevin adresi yalnız `Avx2Token` ile verilir
    // (`warp8x8_fn`); belirteç AVX2 tespiti + maske izninin kanıtıdır. (2) sınır:
    // `warp_sozlesmesi` kaynak bölgesini (15 satır, `MC_KUYRUK`), hedefte 8 satır
    // × 8 baytı ve filtre indeksinin `[0, 192]` aralığını kapsar; kaynak satırları
    // sözleşmenin kapsadığı `Pencere` (15 × 16 bayt) üzerinden okunur, diğer erişimler
    // denetimlidir. (3) hizalama/takma ad: `dst` tek `&mut`, `src` `&`.
    unsafe {
        if abcd[0] == 0 {
            warp_govde::<false, true>(dst, &mut [], ds, src, ss, abcd, mx, my);
        } else {
            warp_govde::<false, false>(dst, &mut [], ds, src, ss, abcd, mx, my);
        }
    }
}

fn warp8x8t_giris(
    tmp: &mut [i16],
    ts: usize,
    src: &[u8],
    ss: usize,
    abcd: &[i16; 4],
    mx: i32,
    my: i32,
    bd: BitDepth,
    bdmax: u16,
) {
    if bd != BitDepth::Eight || !warp_sozlesmesi(src.len(), ss, abcd, mx, my, tmp.len(), ts) {
        skaler_devri_say();
        return skaler!(bd, warp8x8t(tmp, ts, src, ss, abcd, mx, my, bd, bdmax));
    }
    // SAFETY: (1) ISA: bu işlevin adresi yalnız `Avx2Token` ile verilir
    // (`warp8x8t_fn`); belirteç AVX2 tespitinin kanıtıdır. (2) sınır:
    // `warp_sozlesmesi` kaynak bölgesini, `tmp`'de 8 satır × 8 öğeyi ve filtre
    // indeksini kapsar; kaynak satırları doğrulanmış `Pencere` üzerinden okunur, diğer
    // erişimler denetimlidir. (3) hizalama/takma ad: `tmp`
    // tek `&mut`, `src` `&`.
    unsafe {
        if abcd[0] == 0 {
            warp_govde::<true, true>(&mut [], tmp, ts, src, ss, abcd, mx, my);
        } else {
            warp_govde::<true, false>(&mut [], tmp, ts, src, ss, abcd, mx, my);
        }
    }
}

/// `warp8x8` AVX2 yuvası (yalnız belirteçle).
#[must_use]
pub fn warp8x8_fn(_avx2: Avx2Token) -> Warp8x8Fn {
    warp8x8_giris
}

/// `warp8x8t` AVX2 yuvası (yalnız belirteçle).
#[must_use]
pub fn warp8x8t_fn(_avx2: Avx2Token) -> Warp8x8tFn {
    warp8x8t_giris
}
