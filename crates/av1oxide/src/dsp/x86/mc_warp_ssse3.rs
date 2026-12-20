//! MC warp SSSE3 çekirdekleri (8 bpc) — F4-MC d (P35): `warp8x8`, `warp8x8t`;
//! SSE4.1 ([`super::mc_warp_sse41`]) ve 16 bpc SSSE3 ([`super::mc16_warp_ssse3`])
//! gövdelerinin ortak yardımcıları.
//!
//! ## Sözleşme
//!
//! AVX2 gövdeleriyle ([`super::mc_warp`]) aynı: girişte O(1) denetim
//! ([`crate::dsp::mc::warp_sozlesmesi`]): kaynak bölgesi `15 × 15` piksel ve
//! `MC_KUYRUK` (satır başına 16 baytlık yükleme bölgeyi en çok 1 bayt aşar),
//! hedef 8 satır × 8 piksel, filtre indeksi köşelerde `[0, 192]`. Sözleşme
//! dışı girdi skalere devreder ve sayılır.
//!
//! ## Yöntem
//!
//! Aritmetik AVX2 gövdesiyle aynıdır; yazmaç 128 bittir.
//!
//! - **Yatay** (15 satır × 8 çıktı): `pshufb` her çıktı `x` için
//!   `(s[x+k], s[x+k+4])` (k = 0…3) baytlarını dizer (bir yazmaçta iki çıktı),
//!   filtreler aynı düzende derleme zamanı tablosundan `u64` olarak;
//!   `pmaddubsw` (ikili toplam en çok 32385, doymaz), `pmaddwd(·, 1)`,
//!   `phaddd` sıralı `[x0..x3]`, `[x4..x7]`; `(Σ + 4) >> 3`, `packssdw`.
//! - **Dikey** (8 satır × 8 çıktı): ara satırlar 8×8 `i16` aktarımıyla
//!   sütunlara çevrilir; çıktı satırı `y` için her sütun `palignr` ile `y`
//!   kadar kaydırılır, `pmaddwd` (filtre `i16`, derleme zamanı tablosu
//!   [`WARP_V16`]; `pmovsxbw` SSE4.1 olduğundan kullanılmaz), `phaddd` ağacı
//!   sıralı çıktı verir (AVX2'deki `vpermd` gerekmez); `warp8x8`
//!   `(Σ + 1024) >> 11` → bayt, `warp8x8t` `(Σ + 64) >> 7`.
//!
//! - **8 bpc SSSE3 gövdesi** (`warp_govde`, dav1d yöntemi): süzgeçler tek tabloda
//!   ([`WARP_EO`]) çift/tek dokunuş düzeninde `(f0, f2, f4, f6, f1, f3, f5, f7)`, dizin
//!   bayta indirgenmiş (256 giriş, sınır denetimi yok); kaynak satırları bir kez
//!   doğrulanan `Pencere` üzerinden.
//!   - Yatay: `pshufb` + `pmaddubsw` + `phaddw` (çift ve tek yarı toplamları `i16`'ya
//!     sığar; derleme zamanında kanıtlanır) + `pmaddwd(·, 8192) + 2¹⁵`: sütun başına
//!     `dword` üst yarısında `(Σ + 4) >> 3`, sütunlar doğal sırada.
//!   - Dikey (aktarım yok): `(r_j, r_{j+2})` çiftleri `psrld` + `pand` + `por` ile sütun
//!     başına bir `dword`te; çıktı satırı `y` için `(y, y+2)`, `(y+4, y+6)`, `(y+1, y+3)`,
//!     `(y+5, y+7)` çiftleri sütun süzgeçlerinin dokunuş çiftleriyle `pmaddwd` edilir;
//!     süzgeçler `punpcklwd`/`punpck*dq` ile sütunlara, `punpck*bw` sıfırla `i16 · 256`
//!     olarak dağıtılır. Satır sonu `(Σ·256 + önyargı·256) >> (kayma + 8)`.
//!   - SSE4.1 ([`super::mc_warp_sse41`]) ve 16 bpc gövdeleri ortak
//!     [`yatay`]/[`aktar`]/[`dikey`]'i kullanır.
//!
//! SSE4.1 ve üstü komut yoktur.

#![allow(unsafe_code)]
#![allow(clippy::too_many_arguments)]

use super::mc_warp::indeks;
use super::mem::{Pencere, chunk, chunk_mut, load_u8x16, store_i16x8, store_u8x8};
use crate::cpu::Ssse3Token;
use crate::dsp::mc::{Warp8x8Fn, Warp8x8tFn, skaler_devri_say, warp_sozlesmesi};
use crate::dsp::mc_tables::{MC_WARP_FILTER, N_WARP_FILTERS};
use crate::dsp::scalar::mc as scalar;
use crate::frame::BitDepth;
use core::arch::x86_64::{
    __m128i, _mm_add_epi32, _mm_alignr_epi8, _mm_and_si128, _mm_cvtsi64_si128, _mm_hadd_epi16,
    _mm_hadd_epi32, _mm_madd_epi16, _mm_maddubs_epi16, _mm_or_si128, _mm_packs_epi32,
    _mm_packus_epi16, _mm_set_epi64x, _mm_set1_epi16, _mm_set1_epi32, _mm_setr_epi8,
    _mm_setzero_si128, _mm_shuffle_epi8, _mm_srai_epi32, _mm_srli_epi32, _mm_unpackhi_epi8,
    _mm_unpackhi_epi16, _mm_unpackhi_epi32, _mm_unpackhi_epi64, _mm_unpacklo_epi8,
    _mm_unpacklo_epi16, _mm_unpacklo_epi32, _mm_unpacklo_epi64,
};

/// Yatay geçiş filtre tablosu: her satır `(f0, f4, f1, f5, f2, f6, f3, f7)`
/// bayt düzeninde, küçük sonlu `i64` (AVX2 tablosuyla aynı, kendi kopyası).
static WARP_H: [i64; N_WARP_FILTERS] = tablo_h();
/// Dikey geçiş (ve 16 bpc yatay geçiş) filtre tablosu: `(f0, …, f7)` `i16`.
pub(super) static WARP_V16: [[i16; 8]; N_WARP_FILTERS] = tablo_v16();

/// Çift/tek dokunuş düzenli ortak süzgeç tablosu (8 bpc SSSE3 gövdesi; yatay ve dikey):
/// her satır `(f0, f2, f4, f6, f1, f3, f5, f7)` bayt düzeninde küçük sonlu `i64`; 256
/// girişe sıfırla doldurulmuş (dizin bayttır, erişimde sınır denetimi yok).
static WARP_EO: [i64; 256] = tablo_eo();

const fn tablo_eo() -> [i64; 256] {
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
// sığar (`phaddw` sarmaz); `pmaddubsw` ikilileri bu yarıların alt kümesi olduğundan
// doymaz.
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

/// Önyargılı dizin: `indeks(t) = 64 + ((t + 512) >> 10) = (t + ONYARGI) >> 10`.
const ONYARGI: i32 = 512 + (64 << 10);

/// [`indeks`] bayta indirgenmiş olarak: sözleşme değeri `[0, 192]`'de tutar, bayt
/// indirgemesi değeri değiştirmez; 256 girişli tablolarda sınır denetimi kalmaz.
#[inline(always)]
fn dizin8(t: i32) -> usize {
    usize::from(((t + ONYARGI) >> 10) as u8)
}

const fn tablo_h() -> [i64; N_WARP_FILTERS] {
    const SIRA: [usize; 8] = [0, 4, 1, 5, 2, 6, 3, 7];
    let mut t = [0i64; N_WARP_FILTERS];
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

const fn tablo_v16() -> [[i16; 8]; N_WARP_FILTERS] {
    let mut t = [[0i16; 8]; N_WARP_FILTERS];
    let mut i = 0;
    while i < N_WARP_FILTERS {
        let mut k = 0;
        while k < 8 {
            t[i][k] = MC_WARP_FILTER[i][k] as i16;
            k += 1;
        }
        i += 1;
    }
    t
}

/// Yatay geçiş: 15 ara satır (`i16` × 8).
#[target_feature(enable = "ssse3")]
#[inline]
pub(super) fn yatay(src: &[u8], ss: usize, abcd: &[i16; 4], mx: i32) -> [__m128i; 16] {
    // Çıktı x için (s[x+k], s[x+k+4]) baytları; bir yazmaçta x ve x+1.
    let q = [
        _mm_setr_epi8(0, 4, 1, 5, 2, 6, 3, 7, 1, 5, 2, 6, 3, 7, 4, 8),
        _mm_setr_epi8(2, 6, 3, 7, 4, 8, 5, 9, 3, 7, 4, 8, 5, 9, 6, 10),
        _mm_setr_epi8(4, 8, 5, 9, 6, 10, 7, 11, 5, 9, 6, 10, 7, 11, 8, 12),
        _mm_setr_epi8(6, 10, 7, 11, 8, 12, 9, 13, 7, 11, 8, 12, 9, 13, 10, 14),
    ];
    let bir = _mm_set1_epi16(1);
    let yuv = _mm_set1_epi32(4);
    let (a, b) = (i32::from(abcd[0]), i32::from(abcd[1]));
    let mut ara = [_mm_setzero_si128(); 16];
    let mut t0 = mx;
    for (r, satir) in ara.iter_mut().enumerate().take(15) {
        let s = load_u8x16(chunk(src, r * ss));
        let f = |x: i32| WARP_H[indeks(t0 + x * a)];
        let mut p = [_mm_setzero_si128(); 4];
        for (j, pj) in p.iter_mut().enumerate() {
            let x = 2 * j as i32;
            let fj = _mm_set_epi64x(f(x + 1), f(x));
            *pj = _mm_madd_epi16(_mm_maddubs_epi16(_mm_shuffle_epi8(s, q[j]), fj), bir);
        }
        let lo = _mm_srai_epi32::<3>(_mm_add_epi32(_mm_hadd_epi32(p[0], p[1]), yuv));
        let hi = _mm_srai_epi32::<3>(_mm_add_epi32(_mm_hadd_epi32(p[2], p[3]), yuv));
        *satir = _mm_packs_epi32(lo, hi);
        t0 += b;
    }
    ara
}

/// 8 bpc SSSE3 yatay geçişi, çift/tek düzen: satır `j`'nin `[x0..x3]` ve `[x4..x7]`
/// sütunları `r[j]`'nin `dword`lerinin üst yarısında `(Σ + 4) >> 3` olarak (alt yarı atık).
/// `pshufb` her çıktı için `(s0, s2, s4, s6, s1, s3, s5, s7)` sırasını kurar (bir
/// yazmaçta iki çıktı); `pmaddubsw`, `phaddw` (çift ve tek yarı toplamları `i16`'ya sığar),
/// `pmaddwd(·, 8192) + 2¹⁵`. Kaynak satırları doğrulanmış [`Pencere`] üzerinden.
#[target_feature(enable = "ssse3")]
#[inline]
fn yatay_eo(pen: &Pencere<'_>, a: i32, b: i32, mx: i32) -> [[__m128i; 2]; 15] {
    let q = [
        _mm_setr_epi8(0, 2, 4, 6, 1, 3, 5, 7, 1, 3, 5, 7, 2, 4, 6, 8),
        _mm_setr_epi8(2, 4, 6, 8, 3, 5, 7, 9, 3, 5, 7, 9, 4, 6, 8, 10),
        _mm_setr_epi8(4, 6, 8, 10, 5, 7, 9, 11, 5, 7, 9, 11, 6, 8, 10, 12),
        _mm_setr_epi8(6, 8, 10, 12, 7, 9, 11, 13, 7, 9, 11, 13, 8, 10, 12, 14),
    ];
    let k8192 = _mm_set1_epi16(8192);
    let yuv = _mm_set1_epi32(1 << 15);
    let mut im = pen.imlec::<16>(0);
    // `from_fn` diziyi sıfır ilklendirmeden yerinde kurar (önceki `[[0; 2]; 15]` + üzerine yazma
    // her blokta 480 baytlık memset'e dönüşüyordu); satırlar imleçten sırayla okunur.
    core::array::from_fn(|j| {
        let [s] = im.satirlar::<1, 16>();
        let s = load_u8x16(s);
        let t0 = mx + j as i32 * b;
        let f = |x: i32| WARP_EO[dizin8(t0 + x * a)];
        let p: [__m128i; 4] = core::array::from_fn(|j| {
            let x = 2 * j as i32;
            _mm_maddubs_epi16(_mm_shuffle_epi8(s, q[j]), _mm_set_epi64x(f(x + 1), f(x)))
        });
        [
            _mm_add_epi32(_mm_madd_epi16(_mm_hadd_epi16(p[0], p[1]), k8192), yuv),
            _mm_add_epi32(_mm_madd_epi16(_mm_hadd_epi16(p[2], p[3]), k8192), yuv),
        ]
    })
}

/// Dört sütunun dikey süzgeçleri (`c[i]` alt 8 baytı çift/tek düzende) → dokunuş çiftleri
/// `[(f0, f2), (f4, f6), (f1, f3), (f5, f7)]`; her yazmaçta dört sütunun `i16 · 256`
/// çifti (`punpck*bw` sıfırla: işaret korunur).
#[target_feature(enable = "ssse3")]
#[inline]
fn katsayi4(c: [__m128i; 4]) -> [__m128i; 4] {
    let z = _mm_setzero_si128();
    let a = _mm_unpacklo_epi16(c[0], c[1]);
    let b = _mm_unpacklo_epi16(c[2], c[3]);
    let l = _mm_unpacklo_epi32(a, b);
    let h = _mm_unpackhi_epi32(a, b);
    [
        _mm_unpacklo_epi8(z, l),
        _mm_unpackhi_epi8(z, l),
        _mm_unpacklo_epi8(z, h),
        _mm_unpackhi_epi8(z, h),
    ]
}

/// 8×8 `i16` aktarımı: `r[ilk..ilk+8]` satırları → sütunlar.
#[target_feature(enable = "ssse3")]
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

/// `[lo | hi]` sütununu `y` satır kaydırır (`palignr`).
#[target_feature(enable = "ssse3")]
#[inline]
fn kaydir(hi: __m128i, lo: __m128i, y: usize) -> __m128i {
    match y {
        0 => lo,
        1 => _mm_alignr_epi8::<2>(hi, lo),
        2 => _mm_alignr_epi8::<4>(hi, lo),
        3 => _mm_alignr_epi8::<6>(hi, lo),
        4 => _mm_alignr_epi8::<8>(hi, lo),
        5 => _mm_alignr_epi8::<10>(hi, lo),
        6 => _mm_alignr_epi8::<12>(hi, lo),
        _ => _mm_alignr_epi8::<14>(hi, lo),
    }
}

/// Dikey geçişin çıktı satırı `y`: sütun `x`'in `i16` filtresi `k[x]`;
/// sıralı `i32` toplamlar `([x0..x3], [x4..x7])`.
#[target_feature(enable = "ssse3")]
#[inline]
pub(super) fn dikey(
    ust: &[__m128i; 8],
    alt: &[__m128i; 8],
    y: usize,
    k: &[__m128i; 8],
) -> (__m128i, __m128i) {
    let m: [__m128i; 8] = core::array::from_fn(|x| _mm_madd_epi16(kaydir(alt[x], ust[x], y), k[x]));
    (
        _mm_hadd_epi32(_mm_hadd_epi32(m[0], m[1]), _mm_hadd_epi32(m[2], m[3])),
        _mm_hadd_epi32(_mm_hadd_epi32(m[4], m[5]), _mm_hadd_epi32(m[6], m[7])),
    )
}

/// 8 bpc dikey satır sonu: `T = false` `(Σ + 1024) >> 11` → bayt, `true`
/// `(Σ + 64) >> 7` → `i16`.
#[target_feature(enable = "ssse3")]
#[inline]
pub(super) fn satir_yaz<const T: bool>(
    dst: &mut [u8],
    tmp: &mut [i16],
    o: usize,
    (lo, hi): (__m128i, __m128i),
) {
    let yuv = _mm_set1_epi32(if T { 64 } else { 1024 });
    let (lo, hi) = (_mm_add_epi32(lo, yuv), _mm_add_epi32(hi, yuv));
    if T {
        let p = _mm_packs_epi32(_mm_srai_epi32::<7>(lo), _mm_srai_epi32::<7>(hi));
        store_i16x8(chunk_mut(tmp, o), p);
    } else {
        let p = _mm_packs_epi32(_mm_srai_epi32::<11>(lo), _mm_srai_epi32::<11>(hi));
        store_u8x8(chunk_mut(dst, o), _mm_packus_epi16(p, p));
    }
}

/// Warp gövdesi: `T = false` → `warp8x8` (bayt), `true` → `warp8x8t` (`i16`).
#[target_feature(enable = "ssse3")]
fn warp_govde<const T: bool>(
    dst: &mut [u8],
    tmp: &mut [i16],
    ds: usize,
    src: &[u8],
    ss: usize,
    abcd: &[i16; 4],
    mx: i32,
    my: i32,
) {
    // 15 kaynak satırı bir kez doğrulanan pencereden okunur; `warp_sozlesmesi` girişte
    // `14·ss + 15 + MC_KUYRUK <= src.len()` olduğunu doğruladı.
    let Some(pen) = Pencere::yeni(src, 0, ss, 15, 16) else {
        debug_assert!(
            false,
            "warp: kaynak penceresi sözleşmeyle doğrulanmış olmalı"
        );
        return;
    };
    let [a, b, c, d] = abcd.map(i32::from);
    let r = yatay_eo(&pen, a, b, mx);
    // Aktarım yok: `q[j]` sütun başına `(r_j, r_{j+2})` `i16` çifti (`r_j` alt yarıya
    // `psrld`, `r_{j+2}` üst yarıda maskelenir).
    let maske = _mm_set1_epi32(-65536);
    let q: [[__m128i; 2]; 13] = core::array::from_fn(|j| {
        core::array::from_fn(|h| {
            _mm_or_si128(
                _mm_srli_epi32::<16>(r[j][h]),
                _mm_and_si128(r[j + 2][h], maske),
            )
        })
    });
    // Toplam `Σ · 256` (katsayılar `·256`): `T = false` `(Σ + 1024) >> 11`,
    // `true` `(Σ + 64) >> 7`, önyargı ve kayma `·256` ölçeğinde.
    let yuv = _mm_set1_epi32(if T { 64 << 8 } else { 1024 << 8 });
    let mut t0 = my;
    for y in 0..8 {
        let k = |x: i32| _mm_cvtsi64_si128(WARP_EO[dizin8(t0 + x * c)]);
        let kl = katsayi4([k(0), k(1), k(2), k(3)]);
        let kh = katsayi4([k(4), k(5), k(6), k(7)]);
        // Çıktı satırı `y`: `(y, y+2)·(f0, f2) + (y+4, y+6)·(f4, f6) + (y+1, y+3)·(f1, f3)
        // + (y+5, y+7)·(f5, f7)`.
        let top = |kk: &[__m128i; 4], h: usize| {
            let s0 = _mm_add_epi32(
                _mm_madd_epi16(q[y][h], kk[0]),
                _mm_madd_epi16(q[y + 4][h], kk[1]),
            );
            let s1 = _mm_add_epi32(
                _mm_madd_epi16(q[y + 1][h], kk[2]),
                _mm_madd_epi16(q[y + 5][h], kk[3]),
            );
            _mm_add_epi32(_mm_add_epi32(s0, s1), yuv)
        };
        let (lo, hi) = (top(&kl, 0), top(&kh, 1));
        if T {
            let p = _mm_packs_epi32(_mm_srai_epi32::<15>(lo), _mm_srai_epi32::<15>(hi));
            store_i16x8(chunk_mut(tmp, y * ds), p);
        } else {
            let p = _mm_packs_epi32(_mm_srai_epi32::<19>(lo), _mm_srai_epi32::<19>(hi));
            store_u8x8(chunk_mut(dst, y * ds), _mm_packus_epi16(p, p));
        }
        t0 += d;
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
    // SAFETY: (1) ISA: bu işlevin adresi yalnız `Ssse3Token` ile verilir
    // (`warp8x8_fn`); belirteç SSSE3 tespiti + maske izninin kanıtıdır. (2) sınır:
    // `warp_sozlesmesi` kaynak bölgesini (15 satır, `MC_KUYRUK`), hedefte 8 satır
    // × 8 baytı ve filtre indeksinin `[0, 192]` aralığını kapsar; kaynak satırları
    // sözleşmenin kapsadığı `Pencere` (15 × 16 bayt) üzerinden okunur, süzgeç dizinleri
    // bayta indirgenmiş 256 girişli tablolardan, diğer erişimler denetimlidir.
    // (3) hizalama/takma ad: `dst` tek `&mut`, `src` `&`.
    unsafe { warp_govde::<false>(dst, &mut [], ds, src, ss, abcd, mx, my) }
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
    // SAFETY: (1) ISA: bu işlevin adresi yalnız `Ssse3Token` ile verilir
    // (`warp8x8t_fn`); belirteç SSSE3 tespitinin kanıtıdır. (2) sınır:
    // `warp_sozlesmesi` kaynak bölgesini, `tmp`'de 8 satır × 8 öğeyi ve filtre
    // indeksini kapsar; kaynak satırları doğrulanmış `Pencere` üzerinden okunur,
    // süzgeç dizinleri bayt dizinli tablolardan, diğer erişimler denetimlidir.
    // (3) hizalama/takma ad: `tmp` tek `&mut`, `src` `&`.
    unsafe { warp_govde::<true>(&mut [], tmp, ts, src, ss, abcd, mx, my) }
}

/// `warp8x8` SSSE3 yuvası (yalnız belirteçle).
#[must_use]
pub fn warp8x8_fn(_ssse3: Ssse3Token) -> Warp8x8Fn {
    warp8x8_giris
}

/// `warp8x8t` SSSE3 yuvası (yalnız belirteçle).
#[must_use]
pub fn warp8x8t_fn(_ssse3: Ssse3Token) -> Warp8x8tFn {
    warp8x8t_giris
}
