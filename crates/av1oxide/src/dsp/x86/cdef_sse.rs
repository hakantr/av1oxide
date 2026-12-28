//! CDEF SSSE3 ve SSE4.1 çekirdekleri (128 bit) — F4-CDEF c (P30).
//!
//! Yöntem AVX2 gövdeleriyle ([`super::cdef`]) aynıdır: dolgu tamponu yok,
//! kaynak satırları dilimlerden doğrudan okunur, bir tapın komşuları satır
//! yazmacından tek `pshufb` ile alınır (8 bpc'de seçme **ve** `u8 → i16`
//! genişletme), eksik kenar komşusu = merkez piksel (maske), dört kenarlı yol
//! maskesiz. Fark yazmaç genişliğidir: 128 bit yazmaçta `W = 8` **bir** satır,
//! `W = 4` **iki** satır taşır (AVX2'de iki / dört). Tap seçme maskeleri AVX2
//! tablolarının alt yarısıdır (her 128 bit yarı aynı).
//!
//! ## SSSE3 ↔ SSE4.1
//!
//! Gövdeler bir kez yazılır (`dir_govdesi!`, `filter8_govdesi!`,
//! `filter16_govdesi!`) ve iki modülde, her biri kendi `#[target_feature]`'ı
//! ve düzeye özgü yardımcılarıyla açılır; makine kodu düzey başına ayrıdır:
//!
//! | İşlem | SSSE3 (`ssse3`) | SSE4.1 (`sse41`) |
//! |---|---|---|
//! | maskeli seçim | `pand` + `pandn` + `por` | aynı (`pblendvb` 8×8'de yavaş; aşağıda) |
//! | `u8 → i16` | `punpcklbw` (sıfırla) | `pmovzxbw` |
//! | 32 bit ekleme | `movd` + `pslldq` + `por` | `pinsrd` |
//! | 32 bit çarpım (`dir` maliyeti) | `pmuludq` ×2 + karıştırma | `pmulld` |
//! | en büyük maliyet | `pcmpgtd` + seçim | `pmaxud` |
//! | `constrain` alt sınırı | `pminsw` | `pminuw` |
//!
//! `pminsw` ile `pminuw` burada aynı sonucu verir: iki işlenen de
//! `[0, 2^15)` içindedir (`|d| ≤ 4095`, eşik ≤ 240). İşaretli 32 bit en büyük
//! seçimi de işaretsizle aynıdır: her yön maliyeti `< 2^31`'dir (en büyük
//! kısmi toplam `|Σ| ≤ 1024`; köşegen maliyeti `≤ 28 · 27 525 120 + 105 ·
//! 2^20 ≈ 881·10^6`, alt yönler ve satır/sütun da `≤ 881·10^6`).
//!
//! dav1d SSE4.1'de 16 bpc `fb` gövdesi yoktur (`src/x86/cdef.h`: 16 bpc SSE4.1
//! yalnız `dir`); 16 bpc `fb` SSE4.1 düzeyinde SSSE3 gövdesiyle kalır.
//!
//! ## Yetki ve `unsafe` (ADR-0003 §2.3-2.4)
//!
//! Gövdeler güvenli `#[target_feature]` işlevleridir; yuva işaretçileri yalnız
//! [`Ssse3Token`] / [`Sse41Token`] ile verilir. `unsafe` yalnız yedi girişteki
//! ve SSSE3 süper blok döngüsü girişindeki (`sb`) tek çağrıdır; dosya
//! `audit::UNSAFE_EXEMPTIONS` defterindedir.
//!
//! ## Süper blok döngüsü (CDEF-S3)
//!
//! `sb` AVX2 `cdef::sb`'in SSSE3 eşidir (`x86::cdef_sb` dağıtımı, `CdefSbToken::Ssse3`):
//! süzülen her tam kenarlı 8×8'de luma ve iki kroma doğrudan kenar maskesiz çekirdeğe
//! gider; kenar blokları ve pencereleri yetmeyen bloklar genel yoldan.
//!
//! ```compile_fail,E0061
//! // Belirteçsiz yuva işaretçisi alınamaz.
//! let _ = av1oxide::dsp::x86::cdef_sse::filter_ssse3_fn();
//! ```

#![allow(clippy::needless_range_loop)]
#![allow(unsafe_code)]

use super::cdef::{
    DIR_AB, MAX_ROWS, OFS16_W4, SbPar, TAPS16, Tap, UV_DIR422, ilog2, pencere_tamam,
    pencere_tamam16, sb16_govdesi, sel_table, yedek2, yedek4,
};
use super::cdef_avx512::{Sb16Par, Sb420Durum, Sb420Par, Sb420Say};
use super::mem::{chunk, chunk_mut, load_u8x16, store_u8x4, store_u8x8, store_u8x16};
use crate::cpu::{Sse41Token, Ssse3Token};
use crate::dsp::cdef::{
    CdefBitDepth, CdefBlockSize, CdefDirFn, CdefDirResult, CdefDsp, CdefEdgeFlags, CdefFilterFn,
    CdefFilterParams, DIR_CENTER_WEIGHT, DIV_TABLE, adjust_strength,
};
use core::arch::x86_64::{
    __m128i, _mm_abs_epi8, _mm_abs_epi16, _mm_add_epi8, _mm_add_epi16, _mm_add_epi32,
    _mm_adds_epi8, _mm_alignr_epi8, _mm_and_si128, _mm_andnot_si128, _mm_bslli_si128,
    _mm_bsrli_si128, _mm_castpd_si128, _mm_castsi128_ps, _mm_cmpeq_epi32, _mm_cmpgt_epi16,
    _mm_cmpgt_epi32, _mm_cvtepu8_epi16, _mm_cvtsi32_si128, _mm_cvtsi64_si128, _mm_hadd_epi16,
    _mm_hadd_epi32, _mm_insert_epi16, _mm_insert_epi32, _mm_madd_epi16, _mm_maddubs_epi16,
    _mm_max_epi16, _mm_max_epu8, _mm_max_epu32, _mm_min_epi16, _mm_min_epu8, _mm_min_epu16,
    _mm_movemask_ps, _mm_mulhi_epu16, _mm_mulhrs_epi16, _mm_mullo_epi16, _mm_mullo_epi32,
    _mm_or_si128, _mm_packs_epi16, _mm_set1_epi8, _mm_set1_epi16, _mm_set1_epi32, _mm_setr_epi8,
    _mm_setr_epi32, _mm_setr_pd, _mm_setzero_si128, _mm_shuffle_epi8, _mm_shuffle_epi32,
    _mm_sign_epi8, _mm_sign_epi16, _mm_slli_epi16, _mm_slli_epi32, _mm_slli_si128, _mm_srai_epi16,
    _mm_srl_epi16, _mm_srli_epi16, _mm_srli_si128, _mm_sub_epi16, _mm_subs_epi8, _mm_subs_epu8,
    _mm_subs_epu16, _mm_unpackhi_epi8, _mm_unpackhi_epi16, _mm_unpacklo_epi8, _mm_unpacklo_epi16,
    _mm_unpacklo_epi64, _mm_xor_si128,
};

/// `s[off..off+N]` küçük sonlu tamsayısı (denetimli dizi referansıyla).
macro_rules! le {
    ($t:ty, $n:literal, $s:expr, $off:expr) => {
        <$t>::from_le_bytes(*chunk::<u8, $n>($s, $off))
    };
}

/// 256 bit seçme tablosunun alt 128 bit yarısı (bayt dizisi; iki yarı aynı).
const fn alt_yari<const N: usize>(t: [[i16; 16]; N]) -> [[u8; 16]; N] {
    let mut o = [[0u8; 16]; N];
    let mut i = 0;
    while i < N {
        let mut x = 0;
        while x < 8 {
            let v = t[i][x] as u16;
            o[i][2 * x] = v as u8;
            o[i][2 * x + 1] = (v >> 8) as u8;
            x += 1;
        }
        i += 1;
    }
    o
}

/// 8 bpc seçme maskeleri ([`sel_table`]); `V*` geçerlilik maskeleri.
pub(super) const SEL8: [[u8; 16]; 5] = alt_yari(sel_table(8, false));
pub(super) const VSEL8: [[u8; 16]; 5] = alt_yari(sel_table(8, true));
pub(super) const SEL4: [[u8; 16]; 5] = alt_yari(sel_table(4, false));
pub(super) const VSEL4: [[u8; 16]; 5] = alt_yari(sel_table(4, true));

// ---------------------------------------------------------------------------
// Belirteçli yuva işaretçileri
// ---------------------------------------------------------------------------

/// 8 bpc `dir` (SSSE3): yalnız [`Ssse3Token`] ile.
#[must_use]
pub const fn find_dir_ssse3_fn(_t: Ssse3Token) -> CdefDirFn {
    find_dir_ssse3_entry
}

/// 16 bpc `dir` (SSSE3): yalnız [`Ssse3Token`] ile.
#[must_use]
pub const fn find_dir16_ssse3_fn(_t: Ssse3Token) -> CdefDirFn {
    find_dir16_ssse3_entry
}

/// 8 bpc `fb` (SSSE3): yalnız [`Ssse3Token`] ile.
#[must_use]
pub const fn filter_ssse3_fn(_t: Ssse3Token) -> CdefFilterFn {
    filter_ssse3_entry
}

/// 16 bpc `fb` (SSSE3): yalnız [`Ssse3Token`] ile.
#[must_use]
pub const fn filter16_ssse3_fn(_t: Ssse3Token) -> CdefFilterFn {
    filter16_ssse3_entry
}

/// 8 bpc `dir` (SSE4.1): yalnız [`Sse41Token`] ile.
#[must_use]
pub const fn find_dir_sse41_fn(_t: Sse41Token) -> CdefDirFn {
    find_dir_sse41_entry
}

/// 16 bpc `dir` (SSE4.1): yalnız [`Sse41Token`] ile.
#[must_use]
pub const fn find_dir16_sse41_fn(_t: Sse41Token) -> CdefDirFn {
    find_dir16_sse41_entry
}

/// 8 bpc `fb` (SSE4.1): yalnız [`Sse41Token`] ile.
#[must_use]
pub const fn filter_sse41_fn(_t: Sse41Token) -> CdefFilterFn {
    filter_sse41_entry
}

// ---------------------------------------------------------------------------
// Sözleşme denetimleri (AVX2 girişleriyle aynı okuma sınırları)
// ---------------------------------------------------------------------------

/// `dir` sözleşmesi: bit derinliği sınıfı ve `img` boyu (8 bpc: en büyük okuma
/// `img[7*stride .. 7*stride + 8]`, 16 bpc: `.. + 16`).
pub(super) fn dir_ok(img: &[u8], stride: usize, bit_depth: CdefBitDepth, hbd: bool) -> bool {
    (bit_depth != CdefBitDepth::B8) == hbd
        && 7usize
            .checked_mul(stride)
            .and_then(|v| v.checked_add(if hbd { 16 } else { 8 }))
            .is_some_and(|need| img.len() >= need)
}

/// `fb` sözleşmesi: yalnız **okuma** sınırları (`bpp` = 1 ya da 2). Eksik
/// kenarın dilimi okunmaz; varsa tam satır aralığı gerekir.
pub(super) fn filter_ok(
    stride: usize,
    dst: &[u8],
    left: &[u8],
    top: &[u8],
    bottom: &[u8],
    p: &CdefFilterParams,
    hbd: bool,
) -> bool {
    let (w, h, e) = (p.size.w(), p.size.h(), p.edges);
    let bpp = if hbd { 2 } else { 1 };
    let damping_max = 6 + p.bit_depth.min_8() as u8;
    // `stride` üst sınırı aşağıdaki çarpım ve toplamları taşmasız kılar
    // (`h, w <= 8`, `bpp <= 2`); blok başına taşma denetimli çarpma yok.
    (p.bit_depth != CdefBitDepth::B8) == hbd
        && p.damping <= damping_max
        && p.dir < 8
        && stride <= usize::MAX >> 4
        && stride >= bpp * (w + 4)
        && dst.len() >= (h - 1) * stride + bpp * (w + 2)
        && (!e.contains(CdefEdgeFlags::HAVE_LEFT) || left.len() >= h * 2 * bpp)
        && (!e.contains(CdefEdgeFlags::HAVE_TOP) || top.len() >= stride + bpp * (w + 4))
        && (!e.contains(CdefEdgeFlags::HAVE_BOTTOM) || bottom.len() >= stride + bpp * (w + 4))
}

/// Sözleşme dışı `fb` girdisi: o bit derinliğinin skaler monomorfu.
pub(super) fn filter_skaler(
    dst: &mut [u8],
    stride: usize,
    left: &[u8],
    top: &[u8],
    bottom: &[u8],
    params: CdefFilterParams,
) {
    let fb = CdefDsp::scalar_for(params.bit_depth).fb[params.size.index()];
    fb(dst, stride, left, top, bottom, params);
}

// ---------------------------------------------------------------------------
// Girişler (belirteçli işaretçilerin hedefi; tek `unsafe` çağrı)
// ---------------------------------------------------------------------------

/// 8 bpc `dir` (SSSE3) girişi.
fn find_dir_ssse3_entry(img: &[u8], stride: usize, bit_depth: CdefBitDepth) -> CdefDirResult {
    if !dir_ok(img, stride, bit_depth, false) {
        return (CdefDsp::scalar_for(bit_depth).dir)(img, stride, bit_depth);
    }
    // SAFETY: (1) ISA: bu işlevin adresi yalnız `Ssse3Token` ile verilir
    // (`find_dir_ssse3_fn`); belirteç SSSE3 tespiti + maske izninin kanıtıdır.
    // (2) sınır: `dir_ok` en büyük okumayı (`img[7*stride .. 7*stride + 8]`)
    // kapsar; gövdenin yüklemeleri ayrıca denetimli dizi referanslarıdır.
    // (3) hizalama/takma ad: gövde `img`'yi yalnız okur, yerel dizilere yazar.
    unsafe { ssse3::find_dir(img, stride) }
}

/// 16 bpc `dir` (SSSE3) girişi.
fn find_dir16_ssse3_entry(img: &[u8], stride: usize, bit_depth: CdefBitDepth) -> CdefDirResult {
    if !dir_ok(img, stride, bit_depth, true) {
        return (CdefDsp::scalar_for(bit_depth).dir)(img, stride, bit_depth);
    }
    // SAFETY: (1) ISA: adres yalnız `Ssse3Token` ile verilir
    // (`find_dir16_ssse3_fn`). (2) sınır: `dir_ok` en büyük okumayı
    // (`img[7*stride .. 7*stride + 16]`) kapsar. (3) hizalama/takma ad: gövde
    // `img`'yi yalnız okur.
    unsafe { ssse3::find_dir16(img, stride, bit_depth.min_8() as i32) }
}

/// 8 bpc `dir` (SSE4.1) girişi.
fn find_dir_sse41_entry(img: &[u8], stride: usize, bit_depth: CdefBitDepth) -> CdefDirResult {
    if !dir_ok(img, stride, bit_depth, false) {
        return (CdefDsp::scalar_for(bit_depth).dir)(img, stride, bit_depth);
    }
    // SAFETY: (1) ISA: adres yalnız `Sse41Token` ile verilir
    // (`find_dir_sse41_fn`); belirteç SSE4.1 + SSSE3 tespiti ve maske iznidir.
    // (2) sınır: `dir_ok` en büyük okumayı kapsar. (3) hizalama/takma ad:
    // gövde `img`'yi yalnız okur.
    unsafe { sse41::find_dir(img, stride) }
}

/// 16 bpc `dir` (SSE4.1) girişi.
fn find_dir16_sse41_entry(img: &[u8], stride: usize, bit_depth: CdefBitDepth) -> CdefDirResult {
    if !dir_ok(img, stride, bit_depth, true) {
        return (CdefDsp::scalar_for(bit_depth).dir)(img, stride, bit_depth);
    }
    // SAFETY: (1) ISA: adres yalnız `Sse41Token` ile verilir
    // (`find_dir16_sse41_fn`). (2) sınır: `dir_ok` en büyük okumayı kapsar.
    // (3) hizalama/takma ad: gövde `img`'yi yalnız okur.
    unsafe { sse41::find_dir16(img, stride, bit_depth.min_8() as i32) }
}

/// 8 bpc `fb` (SSSE3) girişi.
fn filter_ssse3_entry(
    dst: &mut [u8],
    stride: usize,
    left: &[u8],
    top: &[u8],
    bottom: &[u8],
    params: CdefFilterParams,
) {
    if !filter_ok(stride, dst, left, top, bottom, &params, false) {
        return filter_skaler(dst, stride, left, top, bottom, params);
    }
    // SAFETY: (1) ISA: adres yalnız `Ssse3Token` ile verilir
    // (`filter_ssse3_fn`). (2) sınır: `filter_ok` gövdenin okuduğu her baytı
    // kapsar (dst satırları sütun `0..w+2`, bayrağı olan kenarda top/bottom
    // `row*stride + w + 4`, left `2h`); yüklemeler denetimli dizi
    // referanslarıdır. (3) hizalama/takma ad: `dst` tek `&mut`, kaynaklar `&`.
    unsafe { ssse3::filter(dst, stride, left, top, bottom, params) }
}

/// 16 bpc `fb` (SSSE3) girişi.
fn filter16_ssse3_entry(
    dst: &mut [u8],
    stride: usize,
    left: &[u8],
    top: &[u8],
    bottom: &[u8],
    params: CdefFilterParams,
) {
    if !filter_ok(stride, dst, left, top, bottom, &params, true) {
        return filter_skaler(dst, stride, left, top, bottom, params);
    }
    // SAFETY: (1) ISA: adres yalnız `Ssse3Token` ile verilir
    // (`filter16_ssse3_fn`). (2) sınır: `filter_ok` (`bpp = 2`) gövdenin
    // okuduğu her baytı kapsar; yüklemeler denetimli dizi referanslarıdır.
    // (3) hizalama/takma ad: `dst` tek `&mut`, kaynaklar `&`.
    unsafe { ssse3::filter16(dst, stride, left, top, bottom, params) }
}

/// 8 bpc `fb` (SSE4.1) girişi.
fn filter_sse41_entry(
    dst: &mut [u8],
    stride: usize,
    left: &[u8],
    top: &[u8],
    bottom: &[u8],
    params: CdefFilterParams,
) {
    if !filter_ok(stride, dst, left, top, bottom, &params, false) {
        return filter_skaler(dst, stride, left, top, bottom, params);
    }
    // SAFETY: (1) ISA: adres yalnız `Sse41Token` ile verilir
    // (`filter_sse41_fn`). (2) sınır: `filter_ok` gövdenin okuduğu her baytı
    // kapsar. (3) hizalama/takma ad: `dst` tek `&mut`, kaynaklar `&`.
    unsafe { sse41::filter(dst, stride, left, top, bottom, params) }
}

/// Belirteçli 8 bpc `filter` girişi (SSSE3): `x86::cdef_sb::suz_dogrudan`'ın SSSE3 kolu.
/// Sözleşme dışı girdide skaler yola düşer ([`filter_ssse3_fn`] yuvasıyla aynı giriş).
pub(crate) fn filter(
    _t: Ssse3Token,
    dst: &mut [u8],
    stride: usize,
    left: &[u8],
    top: &[u8],
    bottom: &[u8],
    params: CdefFilterParams,
) {
    filter_ssse3_entry(dst, stride, left, top, bottom, params);
}

/// Süper blok döngüsü girişi (`x86::cdef_sb` dağıtımı); düzen ve bit derinliği [`SbPar`]'dadır.
/// Sözleşme `arm::cdef_sb::sb_govde` ve `cdef_avx512::sb420` / `sb16` ile aynıdır: kenar bayrağı
/// eksik ya da pencereleri yetmeyen ilk blokta hiçbir şey yazmadan o bloğun `bx`'i döner.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn sb(
    t: Ssse3Token,
    data: &mut [&mut [u8]; 3],
    tops: &[&[u8]; 3],
    lr: &mut [[[u8; 32]; 3]; 2],
    durum: &mut Sb420Durum,
    p: SbPar<'_>,
    say: &mut Sb420Say,
    noskip: u8,
    yonler: &[(u8, u32); 8],
    bx: usize,
    bx_end: usize,
    bx0: usize,
) -> usize {
    let _ = t;
    // SAFETY: (1) ISA: `t` (`Ssse3Token`) SSSE3 tespiti ve maske izninin kanıtıdır. (2) sınır:
    // gövdeler güvenli Rust dilimleriyle çalışır, her bloğun pencerelerini süzmeden önce denetler
    // ve çekirdeğin bütün yüklemeleri denetimli dizi referanslarıdır. (3) hizalama/takma ad:
    // düzlemler tek `&mut` diziden ayrık alınır, üst satır tamponları ve `lr` ayrı nesnelerdir.
    unsafe {
        sb_dagit(
            data, tops, lr, durum, p, say, noskip, yonler, bx, bx_end, bx0,
        )
    }
}

/// [`sb`]'nin düzene göre gövde seçimi (`p` çağıranda sabittir; seçim derleme zamanında kalkar).
#[inline]
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "ssse3")]
fn sb_dagit(
    data: &mut [&mut [u8]; 3],
    tops: &[&[u8]; 3],
    lr: &mut [[[u8; 32]; 3]; 2],
    durum: &mut Sb420Durum,
    p: SbPar<'_>,
    say: &mut Sb420Say,
    noskip: u8,
    yonler: &[(u8, u32); 8],
    bx: usize,
    bx_end: usize,
    bx0: usize,
) -> usize {
    macro_rules! govde {
        ($f:expr, $p:expr) => {
            $f(
                data, tops, lr, durum, $p, say, noskip, yonler, bx, bx_end, bx0,
            )
        };
    }
    match p {
        SbPar::B8Y420(p) => govde!(ssse3::sb8_govde::<1, 1>, p),
        SbPar::B8Y422(p) => govde!(ssse3::sb8_govde::<1, 0>, p),
        SbPar::B8Y444(p) => govde!(ssse3::sb8_govde::<0, 0>, p),
        SbPar::B16(p) => govde!(ssse3::sb16_govde, p),
    }
}

// ---------------------------------------------------------------------------
// Gövde makroları (düzey modüllerinde açılır)
// ---------------------------------------------------------------------------

/// `dir` (8 ve 16 bpc): satırlar `i16` lane'lerde `px − 128`
/// (16 bpc: `(px >> bitdepth_min_8) − 128`), maliyet dav1d
/// `src/cdef_tmpl.c:247-303` ile bit-exact. Kısmi toplamlar 16 lane'lik
/// (alt `l` = indeks 0..7, üst `h` = 8..15) yazmaç çiftlerinde bayt
/// kaydırmalarıyla birikir.
macro_rules! dir_govdesi {
    ($tf:literal) => {
        /// 8 satırdan yön sonucu.
        #[target_feature(enable = $tf)]
        fn dir_maliyet(r: [__m128i; 8]) -> CdefDirResult {
            let z = _mm_setzero_si128();
            // lane x → 7 − x
            let rev = _mm_setr_epi8(14, 15, 12, 13, 10, 11, 8, 9, 6, 7, 4, 5, 2, 3, 0, 1);
            let (mut d0l, mut d0h, mut d1l, mut d1h) = (z, z, z, z);
            let (mut a0l, mut a0h, mut a1l, mut a1h) = (z, z, z, z);
            macro_rules! ekle {
                ($l:ident, $h:ident, $v:expr, $b:literal, $rr:literal) => {{
                    let v = $v;
                    $l = _mm_add_epi16($l, _mm_bslli_si128::<$b>(v));
                    $h = _mm_add_epi16($h, _mm_bsrli_si128::<$rr>(v));
                }};
            }
            macro_rules! satir {
                ($y:literal, $b:literal, $rr:literal) => {{
                    let x = r[$y];
                    // diag[0][y + x], diag[1][7 + y − x] (ters satır)
                    ekle!(d0l, d0h, x, $b, $rr);
                    ekle!(d1l, d1h, _mm_shuffle_epi8(x, rev), $b, $rr);
                }};
            }
            satir!(0, 0, 16);
            satir!(1, 2, 14);
            satir!(2, 4, 12);
            satir!(3, 6, 10);
            satir!(4, 8, 8);
            satir!(5, 10, 6);
            satir!(6, 12, 4);
            satir!(7, 14, 2);
            // alt[0][y + (x >> 1)], alt[1][3 + y − (x >> 1)]: `q_y = phaddw(r_y, r_y+4)` alt yarıda
            // satır `y`'nin, üst yarıda satır `y + 4`'ün ikili toplamları (`x >> 1` = 0..3). Üst
            // yarının hedefi alt yarınınkinden tam 4 lane yukarıda olduğundan iki satır tek
            // kaydırmayla eklenir; alt[1] için yarılar kendi içinde ters çevrilir (dav1d
            // `cdef_dir` yöntemi: satır başına iki `phaddw` yerine iki satıra bir).
            let rev4 = _mm_setr_epi8(6, 7, 4, 5, 2, 3, 0, 1, 14, 15, 12, 13, 10, 11, 8, 9);
            let q = [
                _mm_hadd_epi16(r[0], r[4]),
                _mm_hadd_epi16(r[1], r[5]),
                _mm_hadd_epi16(r[2], r[6]),
                _mm_hadd_epi16(r[3], r[7]),
            ];
            macro_rules! ikili {
                ($y:literal, $b:literal, $rr:literal) => {{
                    ekle!(a0l, a0h, q[$y], $b, $rr);
                    ekle!(a1l, a1h, _mm_shuffle_epi8(q[$y], rev4), $b, $rr);
                }};
            }
            ikili!(0, 0, 16);
            ikili!(1, 2, 14);
            ikili!(2, 4, 12);
            ikili!(3, 6, 10);
            // alt[2][3 − (y >> 1) + x], alt[3][(y >> 1) + x]: s_m = r_2m + r_2m+1
            let s0 = _mm_add_epi16(r[0], r[1]);
            let s1 = _mm_add_epi16(r[2], r[3]);
            let s2 = _mm_add_epi16(r[4], r[5]);
            let s3 = _mm_add_epi16(r[6], r[7]);
            let (mut a2l, mut a2h, mut a3l, mut a3h) = (z, z, z, z);
            ekle!(a2l, a2h, s0, 6, 10);
            ekle!(a2l, a2h, s1, 4, 12);
            ekle!(a2l, a2h, s2, 2, 14);
            ekle!(a2l, a2h, s3, 0, 16);
            ekle!(a3l, a3h, s0, 0, 16);
            ekle!(a3l, a3h, s1, 2, 14);
            ekle!(a3l, a3h, s2, 4, 12);
            ekle!(a3l, a3h, s3, 6, 10);
            // hv: satır toplamları ve sütun toplamları. Satır toplamları `q`'dan iki `phaddw`
            // katıyla lane sırası (0, 4, 1, 5, 2, 6, 3, 7) olarak çıkar; maliyet[2] bütün
            // lane'lerin aynı ağırlıklı (105) kare toplamı olduğundan sıra sonucu değiştirmez.
            let hv0 = _mm_hadd_epi16(_mm_hadd_epi16(q[0], q[1]), _mm_hadd_epi16(q[2], q[3]));
            let hv1 = _mm_add_epi16(_mm_add_epi16(s0, s1), _mm_add_epi16(s2, s3));

            // ---- maliyetler (dav1d `src/cdef_tmpl.c:263-292`) ---------------
            // köşegen: (d[n]² + d[14−n]²)·div[n] (n < 7), d[7]²·105 — üst
            // yazmacın lane n ← lane 6 − n, son lane 0. alt: (a[n]² +
            // a[10−n]²)·div[2n+1] (n < 3), a[n]²·105 — üst lane n ← 2 − n.
            let rev7 = _mm_setr_epi8(12, 13, 10, 11, 8, 9, 6, 7, 4, 5, 2, 3, 0, 1, -128, -128);
            let rev3 = _mm_setr_epi8(
                4, 5, 2, 3, 0, 1, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128,
            );
            let d = |i: usize| DIV_TABLE[i] as i32;
            let c = DIR_CENTER_WEIGHT as i32;
            let w_d_lo = _mm_setr_epi32(d(0), d(1), d(2), d(3));
            let w_d_hi = _mm_setr_epi32(d(4), d(5), d(6), c);
            let w_a_lo = _mm_setr_epi32(d(1), d(3), d(5), c);
            let w_c = _mm_set1_epi32(c);
            let terim = |lo: __m128i, hi: __m128i, wl: __m128i, wh: __m128i| {
                let a = _mm_unpacklo_epi16(lo, hi);
                let b = _mm_unpackhi_epi16(lo, hi);
                _mm_add_epi32(
                    mul32(_mm_madd_epi16(a, a), wl),
                    mul32(_mm_madd_epi16(b, b), wh),
                )
            };
            let c0 = terim(d0l, _mm_shuffle_epi8(d0h, rev7), w_d_lo, w_d_hi);
            let c4 = terim(d1l, _mm_shuffle_epi8(d1h, rev7), w_d_lo, w_d_hi);
            let c1 = terim(a0l, _mm_shuffle_epi8(a0h, rev3), w_a_lo, w_c);
            let c3 = terim(a1l, _mm_shuffle_epi8(a1h, rev3), w_a_lo, w_c);
            let c5 = terim(a2l, _mm_shuffle_epi8(a2h, rev3), w_a_lo, w_c);
            let c7 = terim(a3l, _mm_shuffle_epi8(a3h, rev3), w_a_lo, w_c);
            let c2 = mul32(_mm_madd_epi16(hv0, hv0), w_c);
            let c6 = mul32(_mm_madd_epi16(hv1, hv1), w_c);
            let cost_lo = _mm_hadd_epi32(_mm_hadd_epi32(c0, c1), _mm_hadd_epi32(c2, c3));
            let cost_hi = _mm_hadd_epi32(_mm_hadd_epi32(c4, c5), _mm_hadd_epi32(c6, c7));

            // En iyi yön dalsız (dav1d `src/cdef_tmpl.c:294-301`, katı `>`): en
            // büyük maliyet, ona eşit **ilk** lane.
            let m = max32(cost_lo, cost_hi);
            let m = max32(m, _mm_shuffle_epi32::<0x4e>(m));
            let m = max32(m, _mm_shuffle_epi32::<0xb1>(m));
            let maske = _mm_movemask_ps(_mm_castsi128_ps(_mm_cmpeq_epi32(cost_lo, m)))
                | (_mm_movemask_ps(_mm_castsi128_ps(_mm_cmpeq_epi32(cost_hi, m))) << 4);
            let best = (maske as u32).trailing_zeros() as usize & 7;
            let mut b = [0u8; 32];
            store_u8x16(chunk_mut(&mut b, 0), cost_lo);
            store_u8x16(chunk_mut(&mut b, 16), cost_hi);
            let cost = |i: usize| u32::from_le_bytes(*chunk::<u8, 4>(&b, 4 * i));
            CdefDirResult {
                dir: best as u8,
                var: cost(best).wrapping_sub(cost(best ^ 4)) >> 10,
            }
        }

        /// 8 bpc yön taraması — dav1d `cdef_find_dir_c` ile bit-exact.
        #[target_feature(enable = $tf)]
        pub(super) fn find_dir(img: &[u8], stride: usize) -> CdefDirResult {
            let k = _mm_set1_epi16(128);
            let satir = |y: usize| {
                _mm_sub_epi16(u8_i16(_mm_cvtsi64_si128(le!(i64, 8, img, y * stride))), k)
            };
            dir_maliyet([
                satir(0),
                satir(1),
                satir(2),
                satir(3),
                satir(4),
                satir(5),
                satir(6),
                satir(7),
            ])
        }

        /// 16 bpc yön taraması: `(px >> shift) − 128`, sonra 8 bpc maliyeti.
        #[target_feature(enable = $tf)]
        pub(super) fn find_dir16(img: &[u8], stride: usize, shift: i32) -> CdefDirResult {
            let sh = _mm_cvtsi32_si128(shift);
            let k = _mm_set1_epi16(128);
            let satir =
                |y: usize| _mm_sub_epi16(_mm_srl_epi16(load_u8x16(chunk(img, y * stride)), sh), k);
            dir_maliyet([
                satir(0),
                satir(1),
                satir(2),
                satir(3),
                satir(4),
                satir(5),
                satir(6),
                satir(7),
            ])
        }
    };
}

/// 8 bpc `fb`: `W = 8` yazmaç = bir satır; `W = 4` yazmaç = iki satır
/// (lane 0..3 satır `y`, 4..7 satır `y+1`).
macro_rules! filter8_govdesi {
    ($tf:literal) => {
        /// Kenar satırı (`top`/`bottom`, bayt 0 = sütun −2): sütun `−2 .. w+2`.
        #[target_feature(enable = $tf)]
        #[inline]
        fn edge_row<const W: usize>(s: &[u8], o: usize) -> __m128i {
            let v = _mm_cvtsi64_si128(le!(i64, 8, s, o));
            if W == 8 {
                ek32_2(v, le!(i32, 4, s, o + 8))
            } else {
                v
            }
        }

        /// Blok satırı: sütun −2, −1 `left`'ten (`l`), `0 .. w+2` `dst`'den.
        #[target_feature(enable = $tf)]
        #[inline]
        fn block_row<const W: usize>(dst: &[u8], o: usize, l: i32) -> __m128i {
            if W == 8 {
                let v = _mm_slli_si128::<2>(_mm_cvtsi64_si128(le!(i64, 8, dst, o)));
                let v = _mm_insert_epi16::<0>(v, l);
                _mm_insert_epi16::<5>(v, i32::from(le!(u16, 2, dst, o + 8)))
            } else {
                let v = _mm_slli_si128::<2>(_mm_cvtsi32_si128(le!(i32, 4, dst, o)));
                let v = _mm_insert_epi16::<0>(v, l);
                _mm_insert_epi16::<3>(v, i32::from(le!(u16, 2, dst, o + 4)))
            }
        }

        /// 8 bpc CDEF filtresi — dav1d `cdef_filter_block_c` ile bit-exact.
        #[target_feature(enable = $tf)]
        pub(super) fn filter(
            dst: &mut [u8],
            stride: usize,
            left: &[u8],
            top: &[u8],
            bottom: &[u8],
            params: CdefFilterParams,
        ) {
            let pri = i32::from(params.pri_strength);
            let sec = i32::from(params.sec_strength);
            if pri == 0 && sec == 0 {
                return; // sözleşme dışı; skaler yolla aynı karar
            }
            let all = params.edges.bits() == 0b1111;
            match (params.size.w(), all, pri != 0 && sec != 0) {
                (8, true, true) => {
                    filter_w::<8, false, true>(dst, stride, left, top, bottom, params)
                }
                (8, true, false) => {
                    filter_w::<8, false, false>(dst, stride, left, top, bottom, params)
                }
                (8, false, true) => {
                    filter_w::<8, true, true>(dst, stride, left, top, bottom, params)
                }
                (8, false, false) => {
                    filter_w::<8, true, false>(dst, stride, left, top, bottom, params)
                }
                (_, true, true) => {
                    filter_w::<4, false, true>(dst, stride, left, top, bottom, params)
                }
                (_, true, false) => {
                    filter_w::<4, false, false>(dst, stride, left, top, bottom, params)
                }
                (_, false, true) => {
                    filter_w::<4, true, true>(dst, stride, left, top, bottom, params)
                }
                (_, false, false) => {
                    filter_w::<4, true, false>(dst, stride, left, top, bottom, params)
                }
            }
        }

        #[target_feature(enable = $tf)]
        fn filter_w<const W: usize, const EDGES: bool, const MINMAX: bool>(
            dst: &mut [u8],
            stride: usize,
            left: &[u8],
            top: &[u8],
            bottom: &[u8],
            params: CdefFilterParams,
        ) {
            let h = params.size.h();
            let n_rows = h + 4;
            let e = params.edges;
            let has_top = !EDGES || e.contains(CdefEdgeFlags::HAVE_TOP);
            let has_bottom = !EDGES || e.contains(CdefEdgeFlags::HAVE_BOTTOM);
            let has_left = !EDGES || e.contains(CdefEdgeFlags::HAVE_LEFT);

            // ---- 1) kaynak satırları (rows[i] = mantıksal satır i − 2) ------
            let z = _mm_setzero_si128();
            let mut rows = [z; MAX_ROWS];
            if has_top {
                rows[0] = edge_row::<W>(top, 0);
                rows[1] = edge_row::<W>(top, stride);
            }
            for r in 0..h {
                let l = if has_left {
                    i32::from(le!(u16, 2, left, 2 * r))
                } else {
                    0
                };
                rows[r + 2] = block_row::<W>(dst, r * stride, l);
            }
            if has_bottom {
                rows[h + 2] = edge_row::<W>(bottom, 0);
                rows[h + 3] = edge_row::<W>(bottom, stride);
            }
            // W = 8 → srcs[i] = rows[i]; W = 4 → srcs[i] = [rows[i] ‖ rows[i+1]]
            let n_src = if W == 8 { n_rows } else { n_rows - 1 };
            let pack = |rs: &[__m128i; MAX_ROWS], i: usize| -> __m128i {
                if W == 8 {
                    rs[i]
                } else {
                    _mm_unpacklo_epi64(rs[i], rs[i + 1])
                }
            };
            let mut srcs = [z; MAX_ROWS];
            for (i, v) in srcs.iter_mut().enumerate().take(n_src) {
                *v = pack(&rows, i);
            }
            // Geçerlilik (yalnız kenar yolunda): bayt 0xFF = komşu yok.
            let mut vsrcs = [z; MAX_ROWS];
            if EDGES {
                let mut col = [0u8; 16];
                if !e.contains(CdefEdgeFlags::HAVE_LEFT) {
                    col[0] = 0xff;
                    col[1] = 0xff;
                }
                if !e.contains(CdefEdgeFlags::HAVE_RIGHT) {
                    for c in col.iter_mut().skip(W + 2) {
                        *c = 0xff;
                    }
                }
                let colv = load_u8x16(&col);
                let allv = load_u8x16(&[0xff; 16]);
                let mut vrows = [z; MAX_ROWS];
                for (i, v) in vrows.iter_mut().enumerate().take(n_rows) {
                    let missing = (i < 2 && !has_top) || (i >= h + 2 && !has_bottom);
                    *v = if missing { allv } else { colv };
                }
                for (i, v) in vsrcs.iter_mut().enumerate().take(n_src) {
                    *v = pack(&vrows, i);
                }
            }

            // ---- 2) tap listesi (dav1d `src/cdef_tmpl.c:121-155`) -----------
            let (sel, vsel) = if W == 8 {
                (&SEL8, &VSEL8)
            } else {
                (&SEL4, &VSEL4)
            };
            let pri = i32::from(params.pri_strength);
            let sec = i32::from(params.sec_strength);
            let dir = usize::from(params.dir);
            let mut pt = [Tap::default(); 4];
            let mut st = [Tap::default(); 8];
            let (mut np, mut ns) = (0usize, 0usize);
            let tap = |a: i32, b: i32, k: i32| Tap {
                row: (a + 2) as usize,
                bi: (b + 2) as usize,
                k: k as i16,
            };
            if pri != 0 {
                let mut k = 4 - (params.pri_strength & 1) as i32;
                for j in 0..2usize {
                    let (a, b) = DIR_AB[dir + 2][j];
                    pt[np] = tap(a, b, k);
                    pt[np + 1] = tap(-a, -b, k);
                    np += 2;
                    k = (k & 3) | 2;
                }
            }
            if sec != 0 {
                for j in 0..2usize {
                    let k = 2 - j as i32;
                    let (a2, b2) = DIR_AB[dir + 4][j];
                    let (a3, b3) = DIR_AB[dir][j];
                    st[ns] = tap(a2, b2, k);
                    st[ns + 1] = tap(-a2, -b2, k);
                    st[ns + 2] = tap(a3, b3, k);
                    st[ns + 3] = tap(-a3, -b3, k);
                    ns += 4;
                }
            }
            let pri_thr = _mm_set1_epi16(pri as i16);
            let sec_thr = _mm_set1_epi16(sec as i16);
            let pri_cnt = _mm_cvtsi32_si128(if pri != 0 {
                (i32::from(params.damping) - ilog2(pri)).clamp(0, 31)
            } else {
                0
            });
            let sec_cnt = _mm_cvtsi32_si128(if sec != 0 {
                (i32::from(params.damping) - ilog2(sec)).clamp(0, 31)
            } else {
                0
            });
            let center = load_u8x16(&sel[2]);
            let pick = _mm_setr_epi8(0, 2, 4, 6, 8, 10, 12, 14, -1, -1, -1, -1, -1, -1, -1, -1);
            let eight = _mm_set1_epi16(8);

            // ---- 3) satır grupları (W = 8: 1 satır; W = 4: 2 satır) ---------
            let group = if W == 8 { 1 } else { 2 };
            let mut y = 0usize;
            while y < h {
                let px = _mm_shuffle_epi8(srcs[y + 2], center);
                let mut sum = z;
                let mut minv = px;
                let mut maxv = px;
                let mut step = |t: &Tap, thr: __m128i, cnt: __m128i| {
                    let i = y + t.row;
                    let mut p = _mm_shuffle_epi8(srcs[i], load_u8x16(&sel[t.bi]));
                    if EDGES {
                        let inv = _mm_shuffle_epi8(vsrcs[i], load_u8x16(&vsel[t.bi]));
                        p = blend(p, px, inv);
                    }
                    let d = _mm_sub_epi16(p, px);
                    let ad = _mm_abs_epi16(d);
                    let c = min16(ad, _mm_subs_epu16(thr, _mm_srl_epi16(ad, cnt)));
                    let cs = _mm_sign_epi16(c, d);
                    sum = _mm_add_epi16(sum, _mm_mullo_epi16(cs, _mm_set1_epi16(t.k)));
                    if MINMAX {
                        minv = _mm_min_epi16(p, minv);
                        maxv = _mm_max_epi16(p, maxv);
                    }
                };
                for t in &pt[..np] {
                    step(t, pri_thr, pri_cnt);
                }
                for t in &st[..ns] {
                    step(t, sec_thr, sec_cnt);
                }
                // `(sum - (sum < 0) + 8) >> 4` (dav1d `src/cdef_tmpl.c:165,184,210`)
                let neg = _mm_cmpgt_epi16(z, sum);
                let r = _mm_sub_epi16(sum, _mm_srli_epi16::<15>(neg));
                let r = _mm_srai_epi16::<4>(_mm_add_epi16(r, eight));
                let mut r = _mm_add_epi16(r, px);
                if MINMAX {
                    r = _mm_min_epi16(_mm_max_epi16(r, minv), maxv);
                }
                // i16 → u8: alt bayt (C `pixel` dönüşümü, mod 256).
                let packed = _mm_shuffle_epi8(r, pick);
                if W == 8 {
                    store_u8x8(chunk_mut(dst, y * stride), packed);
                } else {
                    store_u8x4(chunk_mut(dst, y * stride), packed);
                    store_u8x4(
                        chunk_mut(dst, (y + 1) * stride),
                        _mm_srli_si128::<4>(packed),
                    );
                }
                y += group;
            }
        }
    };
}

/// 16 bpc kenar dolgusu (`0xC000`, işaretli −16 384). Eksik kenar pikseli
/// bununla doldurulur; tap katkısı 0 olur ve kırpma aralığını değiştirmez:
///
/// - `d = p − px ∈ [−20 479, −16 384]` (`px ≤ 4095`; taşma yok, `|d|` hiç
///   `0x8000` olmaz, `pminsw` güvenli). `damping ≤ 10` ve `u = ilog2(eşik)` için
///   `|d| >> max(damping − u, 0) ≥ 2^(4+u) > eşik`: `constrain` = 0.
/// - İşaretli en büyükte (`pmaxsw`) en küçük, işaretsiz en küçükte en büyük
///   değerdir. SSSE3'te `pminuw` yoktur; MINMAX en küçüğü `a − psubusw(a, b)`.
///
/// AVX2 gövdesinin `0x8000` dolgusu burada kullanılamaz: `px = 0` iken
/// `|d| = 0x8000` olur ve işaretli `pminsw` onu seçer.
const DOLGU16S: i16 = -16384;
/// İki dolgu pikseli (`left` sütunu yerine, 32 bit).
const DOLGU16S_2: u32 = 0xC000_C000;

/// Bir tapın `constrain` katkısı (dav1d `src/cdef_tmpl.c:37-42`); `$mm`
/// (MINMAX) iken `$minv` (işaretsiz) / `$maxv` (işaretli) güncellenir.
macro_rules! katki16 {
    ($p:expr, $px:expr, $thr:expr, $cnt:expr, $mm:expr, $minv:ident, $maxv:ident) => {{
        let p: __m128i = $p;
        let d = _mm_sub_epi16(p, $px);
        let ad = _mm_abs_epi16(d);
        let c = _mm_min_epi16(ad, _mm_subs_epu16($thr, _mm_srl_epi16(ad, $cnt)));
        if $mm {
            $minv = _mm_sub_epi16($minv, _mm_subs_epu16($minv, p));
            $maxv = _mm_max_epi16(p, $maxv);
        }
        _mm_sign_epi16(c, d)
    }};
}

/// Bir satır grubunun süzgeç sonucu. `$pen!(o)` tampon konumu `o`'daki tap
/// penceresini okur; `$taban` grubun tap satırı 0'ının konumu, `$merkez`
/// merkez pikselin kayması, `$ofs[i]` tap `i`'nin kayması; `$pri` / `$sec`: birincil /
/// ikincil taplar süzülür mü.
///
/// `i16` aritmetiği yeterlidir: `|constrain| ≤ eşik` (12 bit'te birincil
/// ≤ 240, ikincil ≤ 64), `|sum| ≤ 12·240 + 12·64 = 3 648`.
macro_rules! grup16 {
    ($pen:ident, $taban:expr, $merkez:expr, $ofs:expr, $k:expr, $pri:expr, $sec:expr, $mm:expr) => {{
        let (taban, ofs, k) = ($taban, $ofs, $k);
        let px = $pen!(taban + $merkez);
        let mut minv = px;
        let mut maxv = px;
        let mut sum = _mm_setzero_si128();
        if $pri {
            for j in 0..2usize {
                let c = _mm_add_epi16(
                    katki16!(
                        $pen!(taban + ofs[2 * j]),
                        px,
                        k.pri_thr,
                        k.pri_cnt,
                        $mm,
                        minv,
                        maxv
                    ),
                    katki16!(
                        $pen!(taban + ofs[2 * j + 1]),
                        px,
                        k.pri_thr,
                        k.pri_cnt,
                        $mm,
                        minv,
                        maxv
                    ),
                );
                sum = _mm_add_epi16(sum, _mm_mullo_epi16(c, k.pk[j]));
            }
        }
        if $sec {
            for j in 0..2usize {
                let b = 4 + 4 * j;
                let c = _mm_add_epi16(
                    _mm_add_epi16(
                        katki16!(
                            $pen!(taban + ofs[b]),
                            px,
                            k.sec_thr,
                            k.sec_cnt,
                            $mm,
                            minv,
                            maxv
                        ),
                        katki16!(
                            $pen!(taban + ofs[b + 1]),
                            px,
                            k.sec_thr,
                            k.sec_cnt,
                            $mm,
                            minv,
                            maxv
                        ),
                    ),
                    _mm_add_epi16(
                        katki16!(
                            $pen!(taban + ofs[b + 2]),
                            px,
                            k.sec_thr,
                            k.sec_cnt,
                            $mm,
                            minv,
                            maxv
                        ),
                        katki16!(
                            $pen!(taban + ofs[b + 3]),
                            px,
                            k.sec_thr,
                            k.sec_cnt,
                            $mm,
                            minv,
                            maxv
                        ),
                    ),
                );
                // sec_tap: k = 0 → 2, k = 1 → 1
                let c = if j == 0 { _mm_slli_epi16::<1>(c) } else { c };
                sum = _mm_add_epi16(sum, c);
            }
        }
        // `(sum - (sum < 0) + 8) >> 4` (dav1d `src/cdef_tmpl.c:165,184,210`):
        // `sum + (sum >> 15)` sonra `pmulhrsw(·, 2048)` = `(· + 8) >> 4`.
        let r = _mm_add_epi16(sum, _mm_srai_epi16::<15>(sum));
        let r = _mm_add_epi16(_mm_mulhrs_epi16(r, _mm_set1_epi16(2048)), px);
        if $mm {
            // dav1d `src/cdef_tmpl.c:165` — `iclip(v, min, max)`
            _mm_min_epi16(_mm_max_epi16(r, minv), maxv)
        } else {
            r
        }
    }};
}

/// 8 sütunluk tamponun ([`filter16_govdesi`]: satır 5 pencere × 16 bayt) tap kaymaları, yön
/// başına: satır `row · 80`, pencere `bi · 16`.
static OFS16S_W8: [[usize; 12]; 8] = {
    let mut o = [[0usize; 12]; 8];
    let mut d = 0;
    while d < 8 {
        let mut i = 0;
        while i < 12 {
            o[d][i] = TAPS16[d][i].row * 80 + 16 * TAPS16[d][i].bi;
            i += 1;
        }
        d += 1;
    }
    o
};

/// 16 bpc `fb` (dav1d `cdef_filter_{4x4,4x8,8x8}_16bpc` yöntemi; kod alınmadı):
/// kaynak satırları dolgulu yığın tamponuna yazılır, tap penceresi tampondan
/// hizasız okunur, eksik kenar [`DOLGU16S`]. Kenar bayrakları yalnız tampon
/// kurulumunu etkiler (süzgeç döngüsü tek biçim).
///
/// - `W = 8`: satır 12 piksel (24 bayt) tek 16 baytlık saklamaya sığmaz; satır
///   başına beş sütun penceresi (`palignr`) ayrı 16 baytlık saklamalarla yazılır,
///   tap okuması bir saklamayla birebir örtüşür (saklamadan okumaya iletim).
/// - `W = 4`: satır 8 piksel tek 16 baytlık saklama; tap penceresi iki 8 baytlık
///   okuma (`satır | satır + 1`), her biri saklamanın içinde.
macro_rules! filter16_govdesi {
    ($tf:literal) => {
        /// 16 bpc çağrı sabitleri: eşikler, kaydırma sayıları, birincil katsayılar.
        #[derive(Clone, Copy)]
        struct Kat16 {
            pri: bool,
            sec: bool,
            pri_thr: __m128i,
            sec_thr: __m128i,
            pri_cnt: __m128i,
            sec_cnt: __m128i,
            pk: [__m128i; 2],
        }

        /// [`Kat16`] kurulumu (dav1d `src/cdef_tmpl.c:121-155`).
        #[target_feature(enable = $tf)]
        #[inline]
        fn kat16_kur(params: CdefFilterParams) -> Kat16 {
            let bd_min8 = params.bit_depth.min_8() as i32;
            let pri = i32::from(params.pri_strength);
            let sec = i32::from(params.sec_strength);
            let damping = i32::from(params.damping);
            // `pri_tap = 4 − ((pri_strength >> bitdepth_min_8) & 1)` (dav1d `:122`);
            // k = 1'de `(pri_tap & 3) | 2` (dav1d `:139`).
            let k0 = 4 - ((pri >> bd_min8) & 1);
            let pri_sh = if pri != 0 {
                (damping - ilog2(pri)).clamp(0, 31)
            } else {
                0
            };
            let sec_sh = if sec != 0 {
                (damping - ilog2(sec)).clamp(0, 31)
            } else {
                0
            };
            Kat16 {
                pri: pri != 0,
                sec: sec != 0,
                pri_thr: _mm_set1_epi16(pri as i16),
                sec_thr: _mm_set1_epi16(sec as i16),
                pri_cnt: _mm_cvtsi32_si128(pri_sh),
                sec_cnt: _mm_cvtsi32_si128(sec_sh),
                pk: [
                    _mm_set1_epi16(k0 as i16),
                    _mm_set1_epi16(((k0 & 3) | 2) as i16),
                ],
            }
        }

        /// 16 bpc CDEF filtresi — dav1d `cdef_filter_block_c` ile bit-exact.
        #[target_feature(enable = $tf)]
        pub(super) fn filter16(
            dst: &mut [u8],
            stride: usize,
            left: &[u8],
            top: &[u8],
            bottom: &[u8],
            params: CdefFilterParams,
        ) {
            let pri = i32::from(params.pri_strength);
            let sec = i32::from(params.sec_strength);
            if pri == 0 && sec == 0 {
                return;
            }
            match (params.size, pri != 0 && sec != 0) {
                (CdefBlockSize::W8H8, true) => {
                    filter16_w8::<true>(dst, stride, left, top, bottom, params)
                }
                (CdefBlockSize::W8H8, false) => {
                    filter16_w8::<false>(dst, stride, left, top, bottom, params)
                }
                (CdefBlockSize::W4H8, true) => {
                    filter16_w4::<8, true>(dst, stride, left, top, bottom, params)
                }
                (CdefBlockSize::W4H8, false) => {
                    filter16_w4::<8, false>(dst, stride, left, top, bottom, params)
                }
                (CdefBlockSize::W4H4, true) => {
                    filter16_w4::<4, true>(dst, stride, left, top, bottom, params)
                }
                (CdefBlockSize::W4H4, false) => {
                    filter16_w4::<4, false>(dst, stride, left, top, bottom, params)
                }
            }
        }

        /// 16 bpc 8×8 gövde. Tampon: 12 satır × 5 pencere × 16 bayt; satır `r` =
        /// kaynak satırı `r − 2`, pencere `k` = sütun `k − 2 ..= k + 5`.
        #[target_feature(enable = $tf)]
        fn filter16_w8<const MINMAX: bool>(
            dst: &mut [u8],
            stride: usize,
            left: &[u8],
            top: &[u8],
            bottom: &[u8],
            params: CdefFilterParams,
        ) {
            const SATIR: usize = 5 * 16;
            const N: usize = 12 * SATIR;
            let e = params.edges;
            let has_top = e.contains(CdefEdgeFlags::HAVE_TOP);
            let has_bottom = e.contains(CdefEdgeFlags::HAVE_BOTTOM);
            let has_left = e.contains(CdefEdgeFlags::HAVE_LEFT);
            let has_right = e.contains(CdefEdgeFlags::HAVE_RIGHT);
            let dolgu = _mm_set1_epi16(DOLGU16S);
            // Sol: `lo` bayt 0..4 (sütun −2, −1); sağ: `hi` bayt 4..8 (sütun 8, 9).
            let sol_tut = _mm_setr_epi32(0, -1, -1, -1);
            let sag_tut = _mm_setr_epi32(-1, 0, -1, -1);
            let sol_dolgu = _mm_andnot_si128(sol_tut, dolgu);
            let sag_dolgu = _mm_andnot_si128(sag_tut, dolgu);
            let mut tmp = [0u8; N];
            // Satır `r`'nin beş penceresi (`lo` sütun −2..5, `hi` alt yarı sütun 6..9).
            macro_rules! yaz {
                ($r:expr, $lo:expr, $hi:expr) => {{
                    let (lo, hi): (__m128i, __m128i) = ($lo, $hi);
                    let o = $r * SATIR;
                    store_u8x16(chunk_mut(&mut tmp, o), lo);
                    store_u8x16(chunk_mut(&mut tmp, o + 16), _mm_alignr_epi8::<2>(hi, lo));
                    store_u8x16(chunk_mut(&mut tmp, o + 32), _mm_alignr_epi8::<4>(hi, lo));
                    store_u8x16(chunk_mut(&mut tmp, o + 48), _mm_alignr_epi8::<6>(hi, lo));
                    store_u8x16(chunk_mut(&mut tmp, o + 64), _mm_alignr_epi8::<8>(hi, lo));
                }};
            }
            // Kenar satırı (`top`/`bottom`, indeks 0 = sütun −2): sütun −2..9 (24 bayt).
            macro_rules! kenar {
                ($r:expr, $var:expr, $s:expr, $o:expr) => {{
                    if $var {
                        let mut lo = load_u8x16(chunk($s, $o));
                        let mut hi = _mm_cvtsi64_si128(le!(i64, 8, $s, $o + 16));
                        if !has_left {
                            lo = _mm_or_si128(_mm_and_si128(lo, sol_tut), sol_dolgu);
                        }
                        if !has_right {
                            hi = _mm_or_si128(_mm_and_si128(hi, sag_tut), sag_dolgu);
                        }
                        yaz!($r, lo, hi);
                    } else {
                        yaz!($r, dolgu, dolgu);
                    }
                }};
            }
            kenar!(0, has_top, top, 0);
            kenar!(1, has_top, top, stride);
            for r in 0..8 {
                // Blok satırı: sütun −2, −1 `left`'ten, 0..9 `dst`'den.
                let o = r * stride;
                let l = if has_left {
                    le!(u32, 4, left, 4 * r)
                } else {
                    DOLGU16S_2
                };
                let lo = _mm_or_si128(
                    _mm_slli_si128::<4>(load_u8x16(chunk(dst, o))),
                    _mm_cvtsi32_si128(l as i32),
                );
                let mut hi = _mm_cvtsi64_si128(le!(i64, 8, dst, o + 12));
                if !has_right {
                    hi = _mm_or_si128(_mm_and_si128(hi, sag_tut), sag_dolgu);
                }
                yaz!(r + 2, lo, hi);
            }
            kenar!(10, has_bottom, bottom, 0);
            kenar!(11, has_bottom, bottom, stride);

            let k = kat16_kur(params);
            let ofs = &OFS16S_W8[usize::from(params.dir) & 7];
            macro_rules! pen8 {
                ($o:expr) => {
                    load_u8x16(chunk(&tmp, $o))
                };
            }
            for y in 0..8 {
                let r = grup16!(
                    pen8,
                    y * SATIR,
                    2 * SATIR + 32,
                    ofs,
                    &k,
                    MINMAX || k.pri,
                    MINMAX || k.sec,
                    MINMAX
                );
                store_u8x16(chunk_mut(dst, y * stride), r);
            }
        }

        /// 16 bpc 4×`H` gövde (`H` 4 ya da 8). Tampon: `H + 4` satır × 16 bayt
        /// (en çok 12); satır `r` = kaynak satırı `r − 2`, sütun `−2 ..= 5`; her satır
        /// tek 16 baytlık saklama.
        #[target_feature(enable = $tf)]
        fn filter16_w4<const H: usize, const MINMAX: bool>(
            dst: &mut [u8],
            stride: usize,
            left: &[u8],
            top: &[u8],
            bottom: &[u8],
            params: CdefFilterParams,
        ) {
            const N: usize = 12 * 16;
            let e = params.edges;
            let has_top = e.contains(CdefEdgeFlags::HAVE_TOP);
            let has_bottom = e.contains(CdefEdgeFlags::HAVE_BOTTOM);
            let has_left = e.contains(CdefEdgeFlags::HAVE_LEFT);
            let has_right = e.contains(CdefEdgeFlags::HAVE_RIGHT);
            let dolgu = _mm_set1_epi16(DOLGU16S);
            // Sol: bayt 0..4 (sütun −2, −1); sağ: bayt 12..16 (sütun 4, 5).
            let sol_tut = _mm_setr_epi32(0, -1, -1, -1);
            let sag_tut = _mm_setr_epi32(-1, -1, -1, 0);
            let sol_dolgu = _mm_andnot_si128(sol_tut, dolgu);
            let sag_dolgu = _mm_andnot_si128(sag_tut, dolgu);
            let mut tmp = [0u8; N];
            // Kenar satırı: sütun −2..5 (16 bayt).
            macro_rules! kenar {
                ($r:expr, $var:expr, $s:expr, $o:expr) => {{
                    let v = if $var {
                        let mut v = load_u8x16(chunk($s, $o));
                        if !has_left {
                            v = _mm_or_si128(_mm_and_si128(v, sol_tut), sol_dolgu);
                        }
                        if !has_right {
                            v = _mm_or_si128(_mm_and_si128(v, sag_tut), sag_dolgu);
                        }
                        v
                    } else {
                        dolgu
                    };
                    store_u8x16(chunk_mut(&mut tmp, $r * 16), v);
                }};
            }
            kenar!(0, has_top, top, 0);
            kenar!(1, has_top, top, stride);
            for r in 0..H {
                // Blok satırı: sütun −2, −1 `left`'ten, 0..5 `dst`'den.
                let o = r * stride;
                let l = if has_left {
                    le!(u32, 4, left, 4 * r)
                } else {
                    DOLGU16S_2
                };
                let q0 = (u64::from(le!(u32, 4, dst, o)) << 32) | u64::from(l);
                let q1 = le!(u64, 8, dst, o + 4);
                let mut v =
                    _mm_unpacklo_epi64(_mm_cvtsi64_si128(q0 as i64), _mm_cvtsi64_si128(q1 as i64));
                if !has_right {
                    v = _mm_or_si128(_mm_and_si128(v, sag_tut), sag_dolgu);
                }
                store_u8x16(chunk_mut(&mut tmp, (r + 2) * 16), v);
            }
            kenar!(H + 2, has_bottom, bottom, 0);
            kenar!(H + 3, has_bottom, bottom, stride);

            let k = kat16_kur(params);
            let ofs = &OFS16_W4[usize::from(params.dir) & 7];
            // `[satır | satır + 1]`: iki 8 baytlık okuma (her biri bir satır saklamasının içinde).
            macro_rules! pen4 {
                ($o:expr) => {{
                    let w: &[u8; 24] = chunk(&tmp, $o);
                    _mm_unpacklo_epi64(
                        _mm_cvtsi64_si128(le!(i64, 8, w, 0)),
                        _mm_cvtsi64_si128(le!(i64, 8, w, 16)),
                    )
                }};
            }
            let mut y = 0usize;
            while y < H {
                let r = grup16!(
                    pen4,
                    y * 16,
                    2 * 16 + 4,
                    ofs,
                    &k,
                    MINMAX || k.pri,
                    MINMAX || k.sec,
                    MINMAX
                );
                store_u8x8(chunk_mut(dst, y * stride), r);
                store_u8x8(chunk_mut(dst, (y + 1) * stride), _mm_srli_si128::<8>(r));
                y += 2;
            }
        }
    };
}

// ---------------------------------------------------------------------------
// SSSE3
// ---------------------------------------------------------------------------

/// SSSE3 gövdeleri (8 bpc `dir` + `fb`, 16 bpc `dir` + `fb`).
mod ssse3 {
    use super::*;

    /// `m ? b : a` (bayt maskesi; `pand` + `pandn` + `por`).
    #[target_feature(enable = "ssse3")]
    #[inline]
    fn blend(a: __m128i, b: __m128i, m: __m128i) -> __m128i {
        _mm_or_si128(_mm_and_si128(m, b), _mm_andnot_si128(m, a))
    }

    /// İşlenenler `[0, 2^15)` içinde: işaretli en küçük (`pminsw`).
    #[target_feature(enable = "ssse3")]
    #[inline]
    fn min16(a: __m128i, b: __m128i) -> __m128i {
        _mm_min_epi16(a, b)
    }

    /// Alt 8 bayt `u8 → i16` (`punpcklbw` sıfırla).
    #[target_feature(enable = "ssse3")]
    #[inline]
    fn u8_i16(v: __m128i) -> __m128i {
        _mm_unpacklo_epi8(v, _mm_setzero_si128())
    }

    /// 32 bit lane 2'ye ekleme (lane 2 sıfırken; `movd` + `pslldq` + `por`).
    #[target_feature(enable = "ssse3")]
    #[inline]
    fn ek32_2(v: __m128i, x: i32) -> __m128i {
        _mm_or_si128(v, _mm_slli_si128::<8>(_mm_cvtsi32_si128(x)))
    }

    /// 32 bit çarpımın alt yarısı; `b` lane'leri `< 2^16` (maliyet ağırlıkları ≤ 840).
    /// `b` her iki sözcüğe çoğaltılır (`b·(1 + 2^16)`; sabit ağırlıkta derleme zamanında):
    /// `pmullw` alt sözcükte `lo16(a_lo·b)`, üstte `lo16(a_hi·b)`; `pmulhuw` alt sözcüğün
    /// `hi16(a_lo·b)`'si 16 sola kaydırılıp eklenir: `a_lo·b + (a_hi·b << 16) = a·b (mod 2^32)`
    /// (dav1d `MULLD` SSSE3 yöntemi; `pmuludq` çifti + karıştırmalar yerine 4 komut).
    #[target_feature(enable = "ssse3")]
    #[inline]
    fn mul32(a: __m128i, b: __m128i) -> __m128i {
        let b2 = _mm_or_si128(b, _mm_slli_epi32::<16>(b));
        _mm_add_epi32(
            _mm_mullo_epi16(a, b2),
            _mm_slli_epi32::<16>(_mm_mulhi_epu16(a, b2)),
        )
    }

    /// 32 bit en büyük (işaretli; maliyetler `< 2^31`).
    #[target_feature(enable = "ssse3")]
    #[inline]
    fn max32(a: __m128i, b: __m128i) -> __m128i {
        blend(b, a, _mm_cmpgt_epi32(a, b))
    }

    dir_govdesi!("ssse3");
    filter8_govdesi!("ssse3");
    filter16_govdesi!("ssse3");

    /// 8 bpc luma tamponunun tap kaymaları (bayt), yön başına: satır `row · 16`, sütun `bi`.
    /// Kroma tamponunda U ve V serpiştirilidir, sütun adımı 2 bayttır: [`OFS16_W4`].
    static OFS8: [[usize; 12]; 8] = {
        let mut o = [[0usize; 12]; 8];
        let mut d = 0;
        while d < 8 {
            let mut i = 0;
            while i < 12 {
                o[d][i] = TAPS16[d][i].row * 16 + TAPS16[d][i].bi;
                i += 1;
            }
            d += 1;
        }
        o
    };

    /// [`grup8`] güç sınırı: `i8` toplamları ve doygun fark bu aralıkta tamdır (8 bpc
    /// sözdiziminin tamamı). Dışındaki değerler (yalnız doğrudan API) [`filter`]'a gider.
    #[inline(always)]
    const fn grup8_uygun(p: CdefFilterParams) -> bool {
        p.pri_strength <= 15 && p.sec_strength <= 4 && p.damping <= 6
    }

    /// 8 bpc blok sabitleri: eşikler, kaydırma sayıları ve maskeleri (`0xFF >> kayma`),
    /// sonuç ağırlıkları.
    #[derive(Clone, Copy)]
    struct Kat8 {
        pthr: __m128i,
        pcnt: __m128i,
        pmask: __m128i,
        /// Birincil güç çiftse bütün bitler 1 (`(k0, k1) = (4, 2)`), tekse 0 (`(3, 3)`).
        cift: __m128i,
        /// `[w, 1]` bayt çiftleri: `w` çift güçte 2, tek güçte 3, birincil yoksa 1.
        agirlik: __m128i,
        sthr: __m128i,
        scnt: __m128i,
        smask: __m128i,
    }

    /// [`Kat8`] kurulumu (dav1d `src/cdef_tmpl.c:121-155`; 8 bpc'de `bitdepth_min_8 = 0`).
    #[target_feature(enable = "ssse3")]
    #[inline]
    fn kat8_kur<const PRI: bool, const SEC: bool>(params: CdefFilterParams) -> Kat8 {
        let z = _mm_setzero_si128();
        let damping = i32::from(params.damping);
        let esik = |guc: u8| {
            let kayma = (damping - ilog2(i32::from(guc))).clamp(0, 7);
            (
                _mm_set1_epi8(guc as i8),
                _mm_cvtsi32_si128(kayma),
                _mm_set1_epi8((0xFFu32 >> kayma) as u8 as i8),
            )
        };
        let (pthr, pcnt, pmask) = if PRI {
            esik(params.pri_strength)
        } else {
            (z, z, z)
        };
        let (sthr, scnt, smask) = if SEC {
            esik(params.sec_strength)
        } else {
            (z, z, z)
        };
        let tek = i16::from(params.pri_strength & 1);
        Kat8 {
            pthr,
            pcnt,
            pmask,
            cift: _mm_set1_epi16(tek - 1),
            agirlik: _mm_set1_epi16(if PRI { 0x0102 + tek } else { 0x0101 }),
            sthr,
            scnt,
            smask,
        }
    }

    /// Tam kenarlı 8 bpc süzgecin 16 pikseli (iki tampon satırının sekizer baytı), **8 bit
    /// şeritlerde**. `w`: 16 bayt adımlı tampon satırları, grubun tap satırı 0'ından başlar;
    /// `merkez`: merkez pencerenin kayması. Hem luma (iki satır × 8 sütun) hem serpiştirilmiş
    /// kroma (iki satır × 4 sütun × U, V) bu gövdeyi kullanır; yalnız `ofs` tablosu değişir.
    ///
    /// Bir tapın katkısı (dav1d `src/cdef_tmpl.c:37-42`): `d = p − px` işaretli doygun `i8`
    /// farkıdır (iki terim de `x ^ 0x80` ile kaydırılır), `c = sign(d) · min(|d|, (thr −
    /// (|d| >> s))₊)`. Doygunluk sonucu değiştirmez: `s ≤ 6 − ⌊log₂ thr⌋` olduğundan
    /// `127 >> s ≥ 2^(⌊log₂ thr⌋ + 1) − 1 ≥ thr`, yani `|d| ≥ 127` iken katkı zaten sıfırdır.
    ///
    /// Toplamlar `i8`'de tamdır: birincilde `a0`, `a1` (ikişer tap, `|·| ≤ 30`), ikincilde
    /// `2·a2 + a1 ≤ 48`. `S = 4·a0 + 2·a1 = 2·(2·a0 + a1)` (çift güç) ya da `3·(a0 + a1)` (tek
    /// güç); parantez içi `≤ 90`. İkincil toplam eklenerek tek `pmaddubsw` ile `i16`'ya geçilir.
    ///
    /// `PRI && SEC` iken tampon ham piksel taşır (min/maks `u8`'de); ötekilerde kaydırılmış
    /// (`x ^ 0x80`) piksel taşır, tap başına çevirme gerekmez.
    #[target_feature(enable = "ssse3")]
    #[inline]
    fn grup8<const PRI: bool, const SEC: bool>(
        w: &[u8; 152],
        merkez: usize,
        ofs: &[usize; 12],
        k: &Kat8,
    ) -> __m128i {
        let z = _mm_setzero_si128();
        let isaret = _mm_set1_epi8(-128);
        // `& 127`: kayma en çok 72; maske pencere (152 bayt) içinde denetimsiz okutur. İki
        // yarı `f64` olarak okunur: üst yarı ayrı yazmaca değil doğrudan yüklenir (`movhpd`).
        let pen = |o: usize| {
            let o = o & 127;
            _mm_castpd_si128(_mm_setr_pd(le!(f64, 8, w, o), le!(f64, 8, w, o + 16)))
        };
        let px = pen(merkez);
        let x = if PRI && SEC {
            _mm_xor_si128(px, isaret)
        } else {
            px
        };
        let mut minv = px;
        let mut maxv = px;
        let mut kat = |j: usize, thr: __m128i, cnt: __m128i, mask: __m128i| {
            let mut p = pen(ofs[j]);
            if PRI && SEC {
                minv = _mm_min_epu8(minv, p);
                maxv = _mm_max_epu8(maxv, p);
                p = _mm_xor_si128(p, isaret);
            }
            let d = _mm_subs_epi8(p, x);
            let ad = _mm_abs_epi8(d);
            let t = _mm_subs_epu8(thr, _mm_and_si128(_mm_srl_epi16(ad, cnt), mask));
            _mm_sign_epi8(_mm_min_epu8(t, ad), d)
        };
        let (mut b, mut s) = (z, z);
        if PRI {
            let mut p = |j| kat(j, k.pthr, k.pcnt, k.pmask);
            let a0 = _mm_add_epi8(p(0), p(1));
            let a1 = _mm_add_epi8(p(2), p(3));
            b = _mm_add_epi8(_mm_add_epi8(a1, a0), _mm_and_si128(a0, k.cift));
        }
        if SEC {
            // dav1d `src/cdef_tmpl.c:125,144-155`: `k = 0` dörtlüsü katsayı 2, `k = 1` dörtlüsü 1.
            let mut p = |j| kat(j, k.sthr, k.scnt, k.smask);
            let a2 = _mm_add_epi8(_mm_add_epi8(p(4), p(5)), _mm_add_epi8(p(6), p(7)));
            let a1 = _mm_add_epi8(_mm_add_epi8(p(8), p(9)), _mm_add_epi8(p(10), p(11)));
            s = _mm_add_epi8(_mm_add_epi8(a2, a2), a1);
        }
        // `(S − (S < 0) + 8) >> 4` (dav1d `src/cdef_tmpl.c:165,184,210`): `S + (S >> 15)` sonra
        // `pmulhrsw(·, 2048)` = `(· + 8) >> 4`.
        let bol = |v: __m128i| {
            let v = _mm_maddubs_epi16(k.agirlik, v);
            _mm_mulhrs_epi16(
                _mm_add_epi16(v, _mm_srai_epi16::<15>(v)),
                _mm_set1_epi16(2048),
            )
        };
        let (u, v) = if PRI { (b, s) } else { (s, z) };
        let r = _mm_packs_epi16(bol(_mm_unpacklo_epi8(u, v)), bol(_mm_unpackhi_epi8(u, v)));
        if PRI && SEC {
            // dav1d `src/cdef_tmpl.c:165` — `iclip(v, min, max)`; `[min, max] ⊂ [0, 255]`
            // olduğundan önceki doygun toplama sonucu değiştirmez.
            let r = _mm_xor_si128(_mm_adds_epi8(x, r), isaret);
            _mm_min_epu8(_mm_max_epu8(r, minv), maxv)
        } else {
            _mm_xor_si128(_mm_add_epi8(x, r), isaret)
        }
    }

    /// [`grup8`] tampon satırı: `PRI && SEC` değilse kaydırılmış (`x ^ 0x80`) piksel.
    #[target_feature(enable = "ssse3")]
    #[inline]
    fn satir8<const HAM: bool>(v: __m128i) -> __m128i {
        if HAM {
            v
        } else {
            _mm_xor_si128(v, _mm_set1_epi8(-128))
        }
    }

    /// Tam kenarlı 8×8 (8 bpc): dört [`grup8`]. `dst`, `top` ve `bottom` sütun −2'den başlar;
    /// `left` süzme öncesi iki sütunun yedeğidir. Tampon satırı `r` = kaynak satırı `r − 2`,
    /// sütun −2..9, tek 16 baytlık saklama; tap pencereleri saklamanın içindedir.
    #[target_feature(enable = "ssse3")]
    #[inline]
    fn duzlem8_tam<const PRI: bool, const SEC: bool>(
        dst: &mut [u8],
        stride: usize,
        left: &[u8; 32],
        top: &[u8],
        bottom: &[u8],
        params: CdefFilterParams,
    ) {
        let z = _mm_setzero_si128();
        macro_rules! kenar {
            ($s:expr, $o:expr) => {
                if PRI && SEC {
                    satir8::<true>(edge_row::<8>($s, $o))
                } else {
                    satir8::<false>(edge_row::<8>($s, $o))
                }
            };
        }
        macro_rules! blok {
            ($r:expr) => {{
                let v = edge_row::<8>(dst, $r * stride);
                let v = _mm_insert_epi16::<0>(v, i32::from(le!(u16, 2, left, 2 * $r)));
                if PRI && SEC {
                    satir8::<true>(v)
                } else {
                    satir8::<false>(v)
                }
            }};
        }
        let tmp: [__m128i; 16] = [
            kenar!(top, 0),
            kenar!(top, stride),
            blok!(0),
            blok!(1),
            blok!(2),
            blok!(3),
            blok!(4),
            blok!(5),
            blok!(6),
            blok!(7),
            kenar!(bottom, 0),
            kenar!(bottom, stride),
            z,
            z,
            z,
            z,
        ];
        let tmp: &[u8] = bytemuck::bytes_of(&tmp);
        let ofs = &OFS8[usize::from(params.dir & 7)];
        let k = kat8_kur::<PRI, SEC>(params);
        for g in 0..4 {
            let r = grup8::<PRI, SEC>(chunk(tmp, 32 * g), 2 * 16 + 2, ofs, &k);
            store_u8x8(chunk_mut(dst, 2 * g * stride + 2), r);
            store_u8x8(
                chunk_mut(dst, (2 * g + 1) * stride + 2),
                _mm_srli_si128::<8>(r),
            );
        }
    }

    /// [`duzlem8_tam`]'ın güce göre seçimi (ikisi de sıfırsa süzgeç etkisizdir).
    #[target_feature(enable = "ssse3")]
    #[inline]
    fn duzlem8(
        dst: &mut [u8],
        stride: usize,
        left: &[u8; 32],
        top: &[u8],
        bottom: &[u8],
        params: CdefFilterParams,
    ) {
        if !grup8_uygun(params) {
            return filter(&mut dst[2..], stride, left, top, bottom, params);
        }
        match (params.pri_strength != 0, params.sec_strength != 0) {
            (true, true) => duzlem8_tam::<true, true>(dst, stride, left, top, bottom, params),
            (true, false) => duzlem8_tam::<true, false>(dst, stride, left, top, bottom, params),
            (false, true) => duzlem8_tam::<false, true>(dst, stride, left, top, bottom, params),
            (false, false) => {}
        }
    }

    /// Tam kenarlı `4 × H` kroma çifti (8 bpc, `H ∈ {4, 8}`): U ve V aynı yönü, gücü ve sönümü
    /// paylaşır; satırları bayt bayt serpiştirilir, [`grup8`] iki düzlemi birlikte süzer.
    /// Diziler `[U, V]`; `dst`, `top` ve `bottom` sütun −2'den başlar.
    #[target_feature(enable = "ssse3")]
    #[inline]
    fn uv8_tam<const H: usize, const PRI: bool, const SEC: bool>(
        [du, dv]: [&mut [u8]; 2],
        stride: usize,
        [lu, lv]: [&[u8; 32]; 2],
        [tu, tv]: [&[u8]; 2],
        [bu, bv]: [&[u8]; 2],
        params: CdefFilterParams,
    ) {
        const { assert!(H == 4 || H == 8) };
        let serpistir = |u: __m128i, v: __m128i| {
            let v = _mm_unpacklo_epi8(u, v);
            if PRI && SEC {
                satir8::<true>(v)
            } else {
                satir8::<false>(v)
            }
        };
        let mut tmp = [_mm_setzero_si128(); 16];
        for r in 0..2 {
            let o = r * stride;
            tmp[r] = serpistir(edge_row::<4>(tu, o), edge_row::<4>(tv, o));
            tmp[(H + 2 + r) & 15] = serpistir(edge_row::<4>(bu, o), edge_row::<4>(bv, o));
        }
        for r in 0..H {
            let al = |d: &[u8], l: &[u8; 32]| {
                _mm_insert_epi16::<0>(
                    edge_row::<4>(d, r * stride),
                    i32::from(le!(u16, 2, l, 2 * r)),
                )
            };
            tmp[(r + 2) & 15] = serpistir(al(du, lu), al(dv, lv));
        }
        let tmp: &[u8] = bytemuck::bytes_of(&tmp);
        let ofs = &OFS16_W4[usize::from(params.dir & 7)];
        let k = kat8_kur::<PRI, SEC>(params);
        // `[U V U V U V U V | sonraki satır]` → `[U₀ (4) | V₀ (4) | U₁ (4) | V₁ (4)]`.
        let ayir = _mm_setr_epi8(0, 2, 4, 6, 1, 3, 5, 7, 8, 10, 12, 14, 9, 11, 13, 15);
        for g in 0..H / 2 {
            let r = grup8::<PRI, SEC>(chunk(tmp, 32 * g), 2 * 16 + 4, ofs, &k);
            let r = _mm_shuffle_epi8(r, ayir);
            let (o0, o1) = (2 * g * stride + 2, (2 * g + 1) * stride + 2);
            store_u8x4(chunk_mut(du, o0), r);
            store_u8x4(chunk_mut(dv, o0), _mm_srli_si128::<4>(r));
            store_u8x4(chunk_mut(du, o1), _mm_srli_si128::<8>(r));
            store_u8x4(chunk_mut(dv, o1), _mm_srli_si128::<12>(r));
        }
    }

    /// [`uv8_tam`]'ın güce göre seçimi.
    #[target_feature(enable = "ssse3")]
    #[inline]
    fn uv8<const H: usize>(
        dst: [&mut [u8]; 2],
        stride: usize,
        left: [&[u8; 32]; 2],
        top: [&[u8]; 2],
        bottom: [&[u8]; 2],
        params: CdefFilterParams,
    ) {
        if !grup8_uygun(params) {
            for (((d, l), t), b) in dst.into_iter().zip(left).zip(top).zip(bottom) {
                filter(&mut d[2..], stride, l, t, b, params);
            }
            return;
        }
        match (params.pri_strength != 0, params.sec_strength != 0) {
            (true, true) => uv8_tam::<H, true, true>(dst, stride, left, top, bottom, params),
            (true, false) => uv8_tam::<H, true, false>(dst, stride, left, top, bottom, params),
            (false, true) => uv8_tam::<H, false, true>(dst, stride, left, top, bottom, params),
            (false, false) => {}
        }
    }

    /// Tam kenarlı 16 bpc blok (`W = 8`: 8×8, `W = 4`: 4×4); AVX2 `suz16_tam`'ın SSSE3 eşi.
    /// `dst`, `top` ve `bottom` sütun −2'den başlar; `left` süzme öncesi iki sütunun yedeğidir.
    /// Tampon ve çekirdek [`filter16`] ile aynı; kenar dolgusu ve çalışma anı güç dalları yoktur.
    #[inline]
    #[target_feature(enable = "ssse3")]
    fn suz16_tam<const W: usize, const PRI: bool, const SEC: bool>(
        dst: &mut [u8],
        stride: usize,
        left: &[u8; 32],
        top: &[u8],
        bottom: &[u8],
        dir: usize,
        k: &Kat16,
    ) {
        const { assert!(W == 8 || W == 4) };
        const SATIR: usize = 5 * 16;
        let sol_tut = _mm_setr_epi32(0, -1, -1, -1);
        let sol = |v: __m128i, r: usize| {
            _mm_or_si128(
                _mm_and_si128(v, sol_tut),
                _mm_cvtsi32_si128(le!(i32, 4, left, 4 * r)),
            )
        };
        if W == 8 {
            // Satırın beş penceresi (`palignr`): sütun `k − 2 ..= k + 5`. Satırlar doğrudan
            // yerinde kurulur (tampon önceden sıfırlanmaz).
            let pen = |lo: __m128i, hi: __m128i| {
                [
                    lo,
                    _mm_alignr_epi8::<2>(hi, lo),
                    _mm_alignr_epi8::<4>(hi, lo),
                    _mm_alignr_epi8::<6>(hi, lo),
                    _mm_alignr_epi8::<8>(hi, lo),
                ]
            };
            macro_rules! kenar {
                ($s:expr, $o:expr) => {
                    pen(
                        load_u8x16(chunk($s, $o)),
                        _mm_cvtsi64_si128(le!(i64, 8, $s, $o + 16)),
                    )
                };
            }
            macro_rules! blok {
                ($r:expr) => {
                    pen(
                        sol(load_u8x16(chunk(dst, $r * stride)), $r),
                        _mm_cvtsi64_si128(le!(i64, 8, dst, $r * stride + 16)),
                    )
                };
            }
            let tmp: [[__m128i; 5]; 12] = [
                kenar!(top, 0),
                kenar!(top, stride),
                blok!(0),
                blok!(1),
                blok!(2),
                blok!(3),
                blok!(4),
                blok!(5),
                blok!(6),
                blok!(7),
                kenar!(bottom, 0),
                kenar!(bottom, stride),
            ];
            let tmp: &[u8] = bytemuck::bytes_of(&tmp);
            macro_rules! pen8 {
                ($o:expr) => {
                    load_u8x16(chunk(tmp, $o))
                };
            }
            let ofs = &OFS16S_W8[dir & 7];
            for y in 0..8 {
                let r = grup16!(
                    pen8,
                    y * SATIR,
                    2 * SATIR + 32,
                    ofs,
                    k,
                    PRI,
                    SEC,
                    PRI && SEC
                );
                store_u8x16(chunk_mut(dst, y * stride + 4), r);
            }
        } else {
            macro_rules! blok {
                ($r:expr) => {
                    sol(load_u8x16(chunk(dst, $r * stride)), $r)
                };
            }
            let tmp: [__m128i; 8] = [
                load_u8x16(chunk(top, 0)),
                load_u8x16(chunk(top, stride)),
                blok!(0),
                blok!(1),
                blok!(2),
                blok!(3),
                load_u8x16(chunk(bottom, 0)),
                load_u8x16(chunk(bottom, stride)),
            ];
            let tmp: &[u8] = bytemuck::bytes_of(&tmp);
            macro_rules! pen4 {
                ($o:expr) => {{
                    let w: &[u8; 24] = chunk(tmp, $o);
                    _mm_unpacklo_epi64(
                        _mm_cvtsi64_si128(le!(i64, 8, w, 0)),
                        _mm_cvtsi64_si128(le!(i64, 8, w, 16)),
                    )
                }};
            }
            let ofs = &OFS16_W4[dir & 7];
            for y in (0..4).step_by(2) {
                let r = grup16!(pen4, y * 16, 2 * 16 + 4, ofs, k, PRI, SEC, PRI && SEC);
                store_u8x8(chunk_mut(dst, y * stride + 4), r);
                store_u8x8(chunk_mut(dst, (y + 1) * stride + 4), _mm_srli_si128::<8>(r));
            }
        }
    }

    /// [`suz16_tam`]'ın güce göre seçimi (ikisi de sıfırsa süzgeç etkisizdir).
    #[inline]
    #[target_feature(enable = "ssse3")]
    fn suz16<const W: usize>(
        dst: &mut [u8],
        stride: usize,
        left: &[u8; 32],
        top: &[u8],
        bottom: &[u8],
        dir: usize,
        k: &Kat16,
    ) {
        match (k.pri, k.sec) {
            (true, true) => suz16_tam::<W, true, true>(dst, stride, left, top, bottom, dir, k),
            (true, false) => suz16_tam::<W, true, false>(dst, stride, left, top, bottom, dir, k),
            (false, true) => suz16_tam::<W, false, true>(dst, stride, left, top, bottom, dir, k),
            (false, false) => {}
        }
    }

    sb16_govdesi!("ssse3");

    /// Süper blok döngüsü gövdesi — AVX2 `sb8_govde`'nin (`super::super::cdef`) SSSE3 eşi
    /// (dav1d `cdef_brow` blok döngüsü). Süzülen her 8×8'de luma ve iki kroma doğrudan tam
    /// kenarlı çekirdeğe gider: düzlem kurulumu, işlev işaretçisi ve giriş sözleşmesi katmanı
    /// yoktur. Sözleşme AVX2 eşiyle aynıdır: kenar bayrağı eksik ya da pencereleri yetmeyen ilk
    /// blokta hiçbir şey yazmadan o bloğun `bx`'i döner.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    #[inline(never)]
    #[target_feature(enable = "ssse3")]
    pub(super) fn sb8_govde<const SSH: usize, const SSV: usize>(
        data: &mut [&mut [u8]; 3],
        tops: &[&[u8]; 3],
        lr: &mut [[[u8; 32]; 3]; 2],
        durum: &mut Sb420Durum,
        p: &Sb420Par,
        say: &mut Sb420Say,
        noskip: u8,
        yonler: &[(u8, u32); 8],
        mut bx: usize,
        bx_end: usize,
        bx0: usize,
    ) -> usize {
        let (ys, uvs) = (p.ys, p.uvs);
        let chroma = p.chroma;
        let mut bit = durum.bit & 1;
        let mut prev = durum.prev_saved;
        let [dy, du, dv] = data;
        let (uh, uw) = (8 >> SSV, 8 >> SSH);
        let uv_size = match (SSH, SSV) {
            (1, 1) => CdefBlockSize::W4H4,
            (1, _) => CdefBlockSize::W4H8,
            _ => CdefBlockSize::W8H8,
        };
        let ust_alt = p.have_top && p.have_bottom;
        let y_alt = p.y_row + 8 * ys;
        let uv_alt = p.uv_row + uh * uvs;
        // SB düzeyi pencere denetimi (AVX2 eşiyle aynı): koşullar `bx`'te tekdüzedir; ilk ve
        // son blok yeterse blok başına denetim atlanır.
        let pencere = |b: usize| {
            let (x, xuv) = (b * 4, (b * 4) >> SSH);
            pencere_tamam::<8>(dy.len(), tops[0].len(), ys, x, y_alt)
                && if SSH == 1 {
                    pencere_tamam::<4>(du.len(), tops[1].len(), uvs, xuv, uv_alt)
                        && pencere_tamam::<4>(dv.len(), tops[2].len(), uvs, xuv, uv_alt)
                } else {
                    pencere_tamam::<8>(du.len(), tops[1].len(), uvs, xuv, uv_alt)
                        && pencere_tamam::<8>(dv.len(), tops[2].len(), uvs, xuv, uv_alt)
                }
        };
        let hepsi = bx < bx_end && {
            let son = bx + ((bx_end - bx - 1) & !1);
            ust_alt && bx > 0 && son + 2 < p.bw && pencere(bx) && pencere(son)
        };
        while bx < bx_end {
            let i = ((bx - bx0) >> 1) & 7;
            if (noskip >> i) & 1 == 0 {
                say.skipped8 += 1;
                prev = [false; 2];
                bx += 2;
                continue;
            }
            let (dir, var) = yonler[i];
            let (luma, ypri) = if p.y_pri != 0 {
                let adj = adjust_strength(i32::from(p.y_pri), var) as u8;
                (adj != 0 || p.y_sec != 0, adj)
            } else {
                (p.y_sec != 0, 0)
            };
            if !luma && !chroma {
                if p.dir_var {
                    say.dir_hist[usize::from(dir & 7)] += 1;
                }
                if p.y_pri != 0 {
                    say.adj_zero += 1;
                }
                prev = [false; 2];
                bit ^= 1;
                bx += 2;
                continue;
            }
            // Kenar blokları (`edges != ALL`) ve pencereleri yetmeyen bloklar genel yola.
            let (x, xuv) = (bx * 4, (bx * 4) >> SSH);
            if !hepsi {
                let tam = ust_alt && bx > 0 && bx + 2 < p.bw;
                let y_ok = !luma || pencere_tamam::<8>(dy.len(), tops[0].len(), ys, x, y_alt);
                let uv_ok = !chroma
                    || if SSH == 1 {
                        pencere_tamam::<4>(du.len(), tops[1].len(), uvs, xuv, uv_alt)
                            && pencere_tamam::<4>(dv.len(), tops[2].len(), uvs, xuv, uv_alt)
                    } else {
                        pencere_tamam::<8>(du.len(), tops[1].len(), uvs, xuv, uv_alt)
                            && pencere_tamam::<8>(dv.len(), tops[2].len(), uvs, xuv, uv_alt)
                    };
                if !(tam && y_ok && uv_ok) {
                    break;
                }
            }
            let (lb, rb) = {
                let (a, b) = lr.split_at_mut(1);
                if bit == 0 {
                    (&mut a[0], &mut b[0])
                } else {
                    (&mut b[0], &mut a[0])
                }
            };
            if luma {
                let ydir = if p.y_pri != 0 { dir & 7 } else { 0 };
                let off = p.y_row + x;
                if !prev[0] {
                    yedek2::<8>(&mut lb[0], dy, off - 2, ys);
                }
                yedek2::<8>(&mut rb[0], dy, off + 6, ys);
                let (ust, alt) = dy.split_at_mut(y_alt);
                let params = CdefFilterParams {
                    bit_depth: CdefBitDepth::B8,
                    size: CdefBlockSize::W8H8,
                    pri_strength: ypri,
                    sec_strength: p.y_sec,
                    dir: ydir,
                    damping: p.damping,
                    edges: CdefEdgeFlags::ALL,
                };
                duzlem8(
                    &mut ust[off - 2..],
                    ys,
                    &lb[0],
                    &tops[0][x..],
                    &alt[x - 2..],
                    params,
                );
            }
            if chroma {
                let udir = match (p.uv_pri != 0, SSH == 1 && SSV == 0) {
                    (false, _) => 0,
                    (true, false) => dir & 7,
                    (true, true) => UV_DIR422[usize::from(dir & 7)],
                };
                let params = CdefFilterParams {
                    bit_depth: CdefBitDepth::B8,
                    size: uv_size,
                    pri_strength: p.uv_pri,
                    sec_strength: p.uv_sec,
                    dir: udir,
                    damping: p.damping - 1,
                    edges: CdefEdgeFlags::ALL,
                };
                let off = p.uv_row + xuv;
                // Yedekler önce iki düzlem için alınır: bir düzlemin süzülmesi ötekinin baytlarını
                // değiştirmez.
                for (k, d) in [&mut *du, &mut *dv].into_iter().enumerate() {
                    let pl = k + 1;
                    if uh == 4 {
                        if !prev[1] {
                            yedek2::<4>(&mut lb[pl], d, off - 2, uvs);
                        }
                        yedek2::<4>(&mut rb[pl], d, off + uw - 2, uvs);
                    } else {
                        if !prev[1] {
                            yedek2::<8>(&mut lb[pl], d, off - 2, uvs);
                        }
                        yedek2::<8>(&mut rb[pl], d, off + uw - 2, uvs);
                    }
                }
                let (uu, ua) = du.split_at_mut(uv_alt);
                let (vu, va) = dv.split_at_mut(uv_alt);
                let dst = [&mut uu[off - 2..], &mut vu[off - 2..]];
                let sol = [&lb[1], &lb[2]];
                let top = [&tops[1][xuv..], &tops[2][xuv..]];
                let bot = [&ua[xuv - 2..], &va[xuv - 2..]];
                match (SSH, SSV) {
                    (1, 1) => uv8::<4>(dst, uvs, sol, top, bot, params),
                    (1, _) => uv8::<8>(dst, uvs, sol, top, bot, params),
                    _ => {
                        for (((d, l), t), b) in dst.into_iter().zip(sol).zip(top).zip(bot) {
                            duzlem8(d, uvs, l, t, b, params);
                        }
                    }
                }
            }
            if p.dir_var {
                say.dir_hist[usize::from(dir & 7)] += 1;
            }
            if luma {
                say.luma += 1;
            } else if p.y_pri != 0 {
                say.adj_zero += 1;
            }
            if chroma {
                say.chroma += 2;
                if SSH == 1 && SSV == 0 && p.uv_pri != 0 {
                    say.uv422_pri += 1;
                }
            }
            say.filtered8 += 1;
            prev = [luma, chroma];
            bit ^= 1;
            bx += 2;
        }
        durum.bit = bit;
        durum.prev_saved = prev;
        bx
    }
}

// ---------------------------------------------------------------------------
// SSE4.1
// ---------------------------------------------------------------------------

/// SSE4.1 gövdeleri (8 bpc `dir` + `fb`, 16 bpc `dir`).
mod sse41 {
    use super::*;

    /// `m ? b : a` (`pand` + `pandn` + `por`). `pblendvb` (SSE4.1) denendi:
    /// eski kodlamada maske örtük `xmm0` işlenenidir; 8×8 gövdesinde yazmaç
    /// baskısıyla çekirdek ölçümü 83,6 → 113,9 ns (+%36; 4×8 ve 4×4 değişmedi),
    /// geri alındı (P30 ölçümü, `docs/baseline/f4-cdef-kapisi.md`).
    #[target_feature(enable = "sse4.1")]
    #[inline]
    fn blend(a: __m128i, b: __m128i, m: __m128i) -> __m128i {
        _mm_or_si128(_mm_and_si128(m, b), _mm_andnot_si128(m, a))
    }

    /// İşaretsiz en küçük (`pminuw`).
    #[target_feature(enable = "sse4.1")]
    #[inline]
    fn min16(a: __m128i, b: __m128i) -> __m128i {
        _mm_min_epu16(a, b)
    }

    /// Alt 8 bayt `u8 → i16` (`pmovzxbw`).
    #[target_feature(enable = "sse4.1")]
    #[inline]
    fn u8_i16(v: __m128i) -> __m128i {
        _mm_cvtepu8_epi16(v)
    }

    /// 32 bit lane 2'ye ekleme (`pinsrd`).
    #[target_feature(enable = "sse4.1")]
    #[inline]
    fn ek32_2(v: __m128i, x: i32) -> __m128i {
        _mm_insert_epi32::<2>(v, x)
    }

    /// 32 bit çarpımın alt yarısı (`pmulld`).
    #[target_feature(enable = "sse4.1")]
    #[inline]
    fn mul32(a: __m128i, b: __m128i) -> __m128i {
        _mm_mullo_epi32(a, b)
    }

    /// 32 bit işaretsiz en büyük (`pmaxud`).
    #[target_feature(enable = "sse4.1")]
    #[inline]
    fn max32(a: __m128i, b: __m128i) -> __m128i {
        _mm_max_epu32(a, b)
    }

    dir_govdesi!("sse4.1");
    filter8_govdesi!("sse4.1");
}
