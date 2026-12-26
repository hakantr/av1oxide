//! MC warp AVX512ICL çekirdekleri (8 bpc) — F4-MC e (P36): `warp8x8`,
//! `warp8x8t`.
//!
//! ## Sözleşme
//!
//! AVX2 gövdesinin sözleşmesi ([`super::mc_warp`],
//! [`crate::dsp::mc::warp_sozlesmesi`]): kaynak 15 satır × 16 bayt
//! (`MC_KUYRUK` içinde), hedef 8 × 8, filtre indeksi `[0, 192]`. Sözleşme dışı
//! girdi skalere devreder ve sayılır. Yuva `SLOW_GATHER` bayrağı olan
//! işlemcide kurulmaz (`dsp::candidate_entry`).
//!
//! ## Yöntem
//!
//! Filtre indeksi satır içinde `7·|a|` (dikeyde `7·|c|`) kadar oynar; bu yüzden
//! bir satırdaki 8 süzgeç tablonun birkaç **ardışık** girişinden gelir. Süzgeçler
//! `vpgatherdq` ile toplanmaz: `K` (8/16/32) ardışık giriş yazmaçlara yüklenip
//! `vpermq`/`vpermt2q`/`vpermd` ile seçilir ([`permuta`], `yatay` çift satır
//! yolu). Yatay süzgeçte `7·|a| + |b|` ≥ 64512 (ve dikeyde `7·|c|` ≥ 31744) iken `vpgatherdq` kalır (dizin `& 255`, 256
//! girişli [`super::mc_warp::WARP_V256`]).
//!
//! - **Yatay** (`govde`): iki kaynak satırı tek zmm'de (16 dword = 2 satır × 8
//!   çıktı); süzgeç dörtlüleri `WARP_VL`/`WARP_VH`'den; `vpdpbusd` (VNNI,
//!   `u8 × i8`) `Σ_{k<4}` ve `Σ_{k≥4}`'ü iki çağrıyla aynı dword'de biriktirir;
//!   `(Σ + 4) >> 3`, `vpmovdw` → 16 `i16` (ara satır çifti). Ara satırlar
//!   yazmaçta kalır.
//! - **Dikey** ([`warp_dikey_q`], 16 bpc gövdesiyle ortak): iki çıkış satırı bir
//!   zmm'de; ara satır ikilisi `(r, r+1)` sütun başına bir dword (`vpermw`,
//!   pencere çıkış çiftleri arasında paylaşılır), filtre ikilisi `(f[2j],
//!   f[2j+1])` `vpermt2b` (sıfırlayan maske) ile `i16`'nın **üst baytına**
//!   alınır (`f << 8`, işaret genişletme yok; toplamlar 256 kat); `vpdpwssds`
//!   (bölünmeyen biçim, bkz. [`super::lr_avx512_wiener`]; süzgeç mutlak toplamı en çok
//!   222 olduğundan her `i16` girdide `|Σ| ≤ 2¹⁵ · 222 · 256 < 2³¹`, doygunluğa ulaşılmaz). `warp8x8` `(Σ + 1024·256) >> 19` → `[0, 255]`,
//!   `warp8x8t` `(Σ + 64·256) >> 15` (8 bpc'de `PREP_BIAS` 0).
//!
//! Filtre indeksi `64 + ((t + 512) >> 10) = (t + 66048) >> 10` (aritmetik
//! kaydırma; `64·1024` 1024'ün katı).

#![allow(unsafe_code)]
#![allow(clippy::too_many_arguments)]

use super::mc_warp::{WARP_V256, WARP_VH, WARP_VL};
use super::mem::{
    chunk, chunk_mut, gather_i64x8_256, load_i16x32, load_i32x16_d, load_i64x8, load_u8x16,
    load_u8x64, store_i16x8, store_u8x8,
};
use crate::cpu::Avx512IclToken;
use crate::dsp::mc::{Warp8x8Fn, Warp8x8tFn, skaler_devri_say, warp_sozlesmesi};
use crate::dsp::scalar::mc as scalar;
use crate::frame::BitDepth;
use core::arch::x86_64::{
    __m256i, __m512i, _mm_srli_si128, _mm256_add_epi32, _mm256_castsi128_si256,
    _mm256_castsi256_si128, _mm256_extracti128_si256, _mm256_inserti128_si256, _mm256_mullo_epi32,
    _mm256_set1_epi32, _mm256_setr_epi32, _mm256_srai_epi32, _mm256_sub_epi32, _mm512_add_epi32,
    _mm512_castsi256_si512, _mm512_castsi512_si256, _mm512_cvtepi32_epi16, _mm512_cvtepi64_epi16,
    _mm512_cvtepu32_epi64, _mm512_cvtsepi32_epi16, _mm512_cvtusepi32_epi8, _mm512_dpbusd_epi32,
    _mm512_dpwssds_epi32, _mm512_extracti64x4_epi64, _mm512_inserti64x4, _mm512_mask_blend_epi32,
    _mm512_mask_blend_epi64, _mm512_maskz_permutex2var_epi8, _mm512_max_epi32, _mm512_mullo_epi32,
    _mm512_permutex2var_epi32, _mm512_permutex2var_epi64, _mm512_permutexvar_epi8,
    _mm512_permutexvar_epi16, _mm512_permutexvar_epi32, _mm512_permutexvar_epi64,
    _mm512_set1_epi32, _mm512_set1_epi64, _mm512_setr_epi32, _mm512_setzero_si512,
    _mm512_srai_epi32, _mm512_srli_epi64, _mm512_sub_epi32, _mm512_test_epi32_mask,
    _mm512_test_epi64_mask, _mm512_zextsi128_si512, _mm512_zextsi256_si512,
};

/// Filtre indeksi `64 + ((t + 512) >> 10)`'un toplamsal sabiti (`t`'ye
/// eklenip 10 bit kaydırılır).
pub(super) const INDEKS_EK: i32 = 512 + (64 << 10);

/// `vpermb` dizinleri: qword `x` = satır baytları `x..x+8`.
static YATAY_SIRA: [u8; 64] = {
    let mut m = [0u8; 64];
    let mut i = 0;
    while i < 64 {
        m[i] = (i / 8 + i % 8) as u8;
        i += 1;
    }
    m
};

/// Çift satır yatay geçişi (`yatay2`): kaynak zmm'si alt xmm'de satır a, üst
/// xmm'de satır b; dword `(r, x)` (`r` satır, `x` sütun) = `s[16r + x + j]`
/// (`j` 0…3) ya da `+4` (üst dörtlü).
static CIFT_ALT: [u8; 64] = cift_sira(0);
static CIFT_UST: [u8; 64] = cift_sira(4);

const fn cift_sira(ek: usize) -> [u8; 64] {
    let mut m = [0u8; 64];
    let mut p = 0;
    while p < 64 {
        let (d, j) = (p / 4, p % 4);
        let (r, x) = (d / 8, d % 8);
        m[p] = (16 * r + x + ek + j) as u8;
        p += 1;
    }
    m
}

/// `vpermw` dizinleri (dikey): 32 `i16`'lık pencere ara satır `b..b+4`'ten;
/// alt yarı dword `x` = `(mid[b][x], mid[b+1][x])`, üst yarı `(mid[b+1][x],
/// mid[b+2][x])`.
pub(super) static DIKEY_SIRA: [i16; 32] = {
    let mut m = [0i16; 32];
    let mut w = 0;
    while w < 32 {
        let (h, i) = (w / 16, w % 16);
        m[w] = (8 * (h + i % 2) + i / 2) as i16;
        w += 1;
    }
    m
};

/// `vpermt2b` dizinleri (dikey filtre ikilisi `j`): dword `(h, x)` (`h` satır
/// yarısı, `x` sütun) bayt 1 = `f_x[2j]`, bayt 3 = `f_x[2j+1]` (ikinci kaynak
/// `h = 1`, +64); bayt 0 ve 2 sıfırlayan maskeyle 0 → `psraw 8` işaret
/// genişletir.
pub(super) static DIKEY_FILTRE: [[u8; 64]; 4] = [
    dikey_filtre(0),
    dikey_filtre(1),
    dikey_filtre(2),
    dikey_filtre(3),
];

const fn dikey_filtre(j: usize) -> [u8; 64] {
    let mut m = [0u8; 64];
    let mut p = 0;
    while p < 64 {
        let d = p / 4;
        let (h, x) = (d / 8, d % 8);
        m[p] = match p % 4 {
            1 => (64 * h + 8 * x + 2 * j) as u8,
            3 => (64 * h + 8 * x + 2 * j + 1) as u8,
            _ => 0,
        };
        p += 1;
    }
    m
}

/// Tek baytları seçen sıfırlayan maske.
pub(super) const TEK_BAYT: u64 = 0xAAAA_AAAA_AAAA_AAAA;

/// `vpermt2b`: toplanmış qword süzgeçlerden (`f0`, `f1`: iki satır) `i16` ikilileri,
/// ×256 ölçekli: işaret genişletme yok; süzgeç
/// baytı `i16`'nın üst baytında (`f << 8`) kalır, toplamlar 256 kat büyür.
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi")]
#[inline]
pub(super) fn filtre_ikilisi256(f0: __m512i, dizin: __m512i, f1: __m512i) -> __m512i {
    _mm512_maskz_permutex2var_epi8(TEK_BAYT, f0, dizin, f1)
}

/// `ix` şeritlerinin hepsi `[i0, i0 + K)` içindeyse `WARP_V256[ix]`; toplama yok,
/// tablonun `K` ardışık girişi yazmaçlara yüklenir ve `vpermq`/`vpermt2q` ile
/// seçilir (`K` 8, 16 ya da 32). `i0` sözleşmeyle `[0, 192]`'dedir (yükleme
/// sınırı için ayrıca kısılır; dizinler donanımda yazmaç içi seçilir, bellek
/// dışına erişim yoktur).
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
#[inline]
pub(super) fn permuta<const K: usize>(i0: i32, ix: __m256i) -> __m512i {
    let b = (i0 as usize).min(192);
    let idx = _mm512_cvtepu32_epi64(_mm256_sub_epi32(ix, _mm256_set1_epi32(i0)));
    let t = |j: usize| load_i64x8(chunk(&WARP_V256, b + 8 * j));
    match K {
        8 => _mm512_permutexvar_epi64(idx, t(0)),
        16 => _mm512_permutex2var_epi64(t(0), idx, t(1)),
        _ => {
            let m = _mm512_test_epi64_mask(idx, _mm512_set1_epi64(16));
            _mm512_mask_blend_epi64(
                m,
                _mm512_permutex2var_epi64(t(0), idx, t(1)),
                _mm512_permutex2var_epi64(t(2), idx, t(3)),
            )
        }
    }
}

/// Yatay geçiş (8 bpc, gather): ara satır çiftleri `p[k]` = satırlar `2k`, `2k+1`
/// (16 `i16`, `(Σ + 4) >> 3`; satır 15 için satır 14 yinelenir). `7·|a| + |b|`
/// büyükken ([`yatay2`] kapsamı dışı) kullanılır; filtreler `vpgatherdq` ile
/// toplanır.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
#[inline]
fn yatay(src: &[u8], ss: usize, abcd: &[i16; 4], mx: i32) -> [__m256i; 8] {
    let (a, b) = (i32::from(abcd[0]), i32::from(abcd[1]));
    let xa = _mm256_mullo_epi32(
        _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7),
        _mm256_set1_epi32(a),
    );
    let sira = load_u8x64(&YATAY_SIRA);
    let yuv = _mm512_set1_epi32(4);
    let t0 = mx + INDEKS_EK;
    macro_rules! satir {
        ($r:expr) => {{
            let ix = _mm256_srai_epi32::<10>(_mm256_add_epi32(xa, _mm256_set1_epi32(t0 + b * $r)));
            let f = gather_i64x8_256(&WARP_V256, ix);
            let s = _mm512_permutexvar_epi8(
                sira,
                _mm512_zextsi128_si512(load_u8x16(chunk(src, $r * ss))),
            );
            let d = _mm512_dpbusd_epi32(_mm512_setzero_si512(), s, f);
            // qword `x`'in alt dword'ü: `Σ_{k<4} + Σ_{k≥4}`.
            let v = _mm512_add_epi32(d, _mm512_srli_epi64::<32>(d));
            let v = _mm512_srai_epi32::<3>(_mm512_add_epi32(v, yuv));
            _mm512_cvtepi64_epi16(v)
        }};
    }
    macro_rules! cift {
        ($r:expr, $q:expr) => {{
            let (u, v) = (satir!($r), satir!($q));
            _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(u), v)
        }};
    }
    let r14 = satir!(14);
    [
        cift!(0, 1),
        cift!(2, 3),
        cift!(4, 5),
        cift!(6, 7),
        cift!(8, 9),
        cift!(10, 11),
        cift!(12, 13),
        _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(r14), r14),
    ]
}

/// Dikey pencere `w` (ara satır çiftleri `w`, `w+1` = satırlar `2w..2w+3`): sütun
/// başına `(mid[b][x], mid[b+1][x])` ikilileri (`vpermw`). Dikey geçişte çıkış
/// çifti `q`, pencereleri `q..q+3` kullanır; pencere `w` çıkış çiftleri arasında
/// paylaşılır (16 yerine 7 `vpermw`).
macro_rules! warp_pencere {
    ($zs:expr, $ma:expr, $mb:expr) => {
        _mm512_permutexvar_epi16(
            $zs,
            _mm512_inserti64x4::<1>(_mm512_castsi256_si512($ma), $mb),
        )
    };
}

/// Dikey geçiş kurulumu: `(c, d, xc)`, `xc` dword `(h, x)` = `x·c + h·d`.
macro_rules! warp_dikey_kur {
    ($abcd:expr) => {{
        let (c, d) = (i32::from($abcd[2]), i32::from($abcd[3]));
        let xc = _mm512_add_epi32(
            _mm512_mullo_epi32(
                _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7),
                _mm512_set1_epi32(c),
            ),
            _mm512_mullo_epi32(
                _mm512_setr_epi32(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1),
                _mm512_set1_epi32(d),
            ),
        );
        (c, d, xc)
    }};
}

/// Dikey geçiş, çıkış satırı çifti `$q`: süzgeç ×256 (`f << 8`), birikim `$yuv`'dan.
/// `$kv` > 0: süzgeç `$kv` ardışık tablo girişinden yazmaçta seçilir
/// ([`permuta`]); 0: `vpgatherdq`.
macro_rules! warp_dikey_q {
    ($kv:expr, $xc:expr, $c:expr, $d:expr, $my:expr, $yuv:expr, $q:literal, $za:expr, $zb:expr, $zc:expr, $zd:expr) => {{
        let alt = (7 * $c).min(0);
        let t = $my + INDEKS_EK + 2 * $d * $q;
        let ix = _mm512_srai_epi32::<10>(_mm512_add_epi32($xc, _mm512_set1_epi32(t)));
        let (f0, f1) = if $kv > 0 {
            (
                permuta::<{ $kv }>((t + alt) >> 10, _mm512_castsi512_si256(ix)),
                permuta::<{ $kv }>((t + $d + alt) >> 10, _mm512_extracti64x4_epi64::<1>(ix)),
            )
        } else {
            (
                gather_i64x8_256(&WARP_V256, _mm512_castsi512_si256(ix)),
                gather_i64x8_256(&WARP_V256, _mm512_extracti64x4_epi64::<1>(ix)),
            )
        };
        let acc = _mm512_dpwssds_epi32(
            $yuv,
            $za,
            filtre_ikilisi256(f0, load_u8x64(&DIKEY_FILTRE[0]), f1),
        );
        let acc = _mm512_dpwssds_epi32(
            acc,
            $zb,
            filtre_ikilisi256(f0, load_u8x64(&DIKEY_FILTRE[1]), f1),
        );
        let acc = _mm512_dpwssds_epi32(
            acc,
            $zc,
            filtre_ikilisi256(f0, load_u8x64(&DIKEY_FILTRE[2]), f1),
        );
        _mm512_dpwssds_epi32(
            acc,
            $zd,
            filtre_ikilisi256(f0, load_u8x64(&DIKEY_FILTRE[3]), f1),
        )
    }};
}

/// Dikey geçiş toplamları (`[__m512i; 4]`, çıkış satırı çiftleri; dword `x` satır
/// `2q`, `8 + x` satır `2q+1`): `$m` 8 ara satır çifti (`[__m256i; 8]`, her biri
/// 16 `i16`), süzgeç ×256, birikim `$yuv`'dan (zaten ×256). Makro: ara değerler
/// yazmaçta kalsın diye açık biçimde açılır.
macro_rules! warp_dikey {
    ($kv:expr, $m:expr, $abcd:expr, $my:expr, $yuv:expr) => {{
        let (c, d, xc) = warp_dikey_kur!($abcd);
        let zs = load_i16x32(&DIKEY_SIRA);
        let (z0, z1, z2, z3, z4, z5, z6) = (
            warp_pencere!(zs, $m[0], $m[1]),
            warp_pencere!(zs, $m[1], $m[2]),
            warp_pencere!(zs, $m[2], $m[3]),
            warp_pencere!(zs, $m[3], $m[4]),
            warp_pencere!(zs, $m[4], $m[5]),
            warp_pencere!(zs, $m[5], $m[6]),
            warp_pencere!(zs, $m[6], $m[7]),
        );
        [
            warp_dikey_q!($kv, xc, c, d, $my, $yuv, 0, z0, z1, z2, z3),
            warp_dikey_q!($kv, xc, c, d, $my, $yuv, 1, z1, z2, z3, z4),
            warp_dikey_q!($kv, xc, c, d, $my, $yuv, 2, z2, z3, z4, z5),
            warp_dikey_q!($kv, xc, c, d, $my, $yuv, 3, z3, z4, z5, z6),
        ]
    }};
}
pub(super) use {warp_dikey_kur, warp_dikey_q, warp_pencere};

/// Warp gövdesi: `T = false` → `warp8x8` (bayt), `true` → `warp8x8t` (`i16`).
/// Yatay ve dikey süzgeç seçim kademeleri (`KH`: 16/32/64/0 = gather, `KV`: 8/32/0)
/// derleme zamanı parametresidir; her birleşim yatay ve dikey gövdeyi tek
/// işlevde birleştirir (ara satır çiftleri yazmaçta kalır, bellek turu yok).
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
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
    macro_rules! dikey_sec {
        ($kh:literal) => {{
            let kc = 7 * i32::from(abcd[2]).abs();
            if kc < 7168 {
                govde::<$kh, 8>(T, dst, tmp, ds, src, ss, abcd, mx, my)
            } else if kc < 31744 {
                govde::<$kh, 32>(T, dst, tmp, ds, src, ss, abcd, mx, my)
            } else {
                govde::<$kh, 0>(T, dst, tmp, ds, src, ss, abcd, mx, my)
            }
        }};
    }
    let ka = 7 * i32::from(abcd[0]).abs() + i32::from(abcd[1]).abs();
    if ka < 15360 {
        dikey_sec!(16)
    } else if ka < 31744 {
        dikey_sec!(32)
    } else if ka < 64512 {
        dikey_sec!(64)
    } else {
        dikey_sec!(0)
    }
}

/// Tek birleşim (`KH`, `KV`; `t_cikti`: `warp8x8t`).
///
/// - **Yatay** (`KH` 16 ya da 32; 0 = gather, [`yatay`]): iki kaynak satırı tek
///   zmm'de (16 dword = 2 satır × 8 çıktı); süzgeç dörtlüleri `WARP_VL`/`WARP_VH`
///   tablolarından yazmaçta seçilir (toplama yok): `Σ_{k<4}` ve `Σ_{k≥4}` iki
///   `vpdpbusd` ile aynı dword'de birikir. Sonuç ara satır çiftleri `mid[k]`
///   (satırlar `2k`, `2k+1`; 16 `i16`) yazmaçlarda kalır, bellek turu yoktur
///   (bellekten dönen ara satırlar 64 baytlık yüklemede iki saklamayı kapsayıp
///   yazma→yükleme iletimini bozuyordu). Satır 15 için satır 14 yinelenir.
///   Çiftteki 16 süzgeç indeksi en çok `KH` ardışık değer alır
///   (`7·|a| + |b| < 1024·(KH − 1)`).
/// - **Dikey** (`KV` 8/16/32; 0 = gather): çıkış satırı yarısındaki 8 indeks en
///   çok `KV` ardışık değer alır (`7·|c| < 1024·(KV − 1)`); süzgeç tablodan
///   yüklenip `vpermq`/`vpermt2q` ile seçilir ([`permuta`]). Süzgeç ×256
///   (`f << 8`): toplam 256 kat, kaydırma 19 / 15. Dikey pencere `w` (ara satırlar
///   `2w..2w+3` = çiftler `w`, `w+1`) çıkış çiftlerinde `q + j = w` ile paylaşılır
///   (16 yerine 7 `vpermw`).
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
#[inline(never)]
fn govde<const KH: usize, const KV: usize>(
    t_cikti: bool,
    dst: &mut [u8],
    tmp: &mut [i16],
    ds: usize,
    src: &[u8],
    ss: usize,
    abcd: &[i16; 4],
    mx: i32,
    my: i32,
) {
    // Kaynak: 14 satır adımı + 16 bayt (satır 14); tek denetim, satır başına denetim yok.
    assert!(ss < 1 << 40);
    let src = &src[..14 * ss + 16];
    let (a, b) = (i32::from(abcd[0]), i32::from(abcd[1]));
    let xa8 = _mm256_mullo_epi32(
        _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7),
        _mm256_set1_epi32(a),
    );
    let xa = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(xa8), xa8);
    let sl = load_u8x64(&CIFT_ALT);
    let su = load_u8x64(&CIFT_UST);
    let yuv4 = _mm512_set1_epi32(4);
    let alt = (7 * a).min(0);
    let satir_ofset = _mm512_setr_epi32(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1);
    let t0 = mx + INDEKS_EK;
    // Çift `$p` (satırlar `2p`, `2p+1`): 16 `i16`. Döngü yerine açık makro:
    // döngü açılmazsa ara satırlar belleğe taşar.
    macro_rules! cift {
        ($p:literal) => {{
            // son çiftte ikinci satır birincinin yinelenmesidir (satır 15 yok).
            let bb = if $p == 7 { 0 } else { b };
            let t = t0 + 2 * b * $p;
            let ra = 2 * $p;
            let rb = if $p == 7 { 14 } else { 2 * $p + 1 };
            let ix = _mm512_srai_epi32::<10>(_mm512_add_epi32(
                xa,
                _mm512_add_epi32(
                    _mm512_set1_epi32(t),
                    _mm512_mullo_epi32(satir_ofset, _mm512_set1_epi32(bb)),
                ),
            ));
            let i0 = (t + alt + bb.min(0)) >> 10;
            let idx = _mm512_sub_epi32(ix, _mm512_set1_epi32(i0));
            let tb = (i0 & 255) as usize;
            let (fl, fh) = if KH == 16 {
                (
                    _mm512_permutexvar_epi32(idx, load_i32x16_d(chunk(&WARP_VL, tb))),
                    _mm512_permutexvar_epi32(idx, load_i32x16_d(chunk(&WARP_VH, tb))),
                )
            } else if KH == 64 {
                // 64 giriş: iki `vpermt2d` (32'şer) + bit 5 ile seçim.
                let m32 = _mm512_test_epi32_mask(idx, _mm512_set1_epi32(32));
                let sec = |t: &[i32; 288]| {
                    _mm512_mask_blend_epi32(
                        m32,
                        _mm512_permutex2var_epi32(
                            load_i32x16_d(chunk(t, tb)),
                            idx,
                            load_i32x16_d(chunk(t, tb + 16)),
                        ),
                        _mm512_permutex2var_epi32(
                            load_i32x16_d(chunk(t, tb + 32)),
                            idx,
                            load_i32x16_d(chunk(t, tb + 48)),
                        ),
                    )
                };
                (sec(&WARP_VL), sec(&WARP_VH))
            } else {
                (
                    _mm512_permutex2var_epi32(
                        load_i32x16_d(chunk(&WARP_VL, tb)),
                        idx,
                        load_i32x16_d(chunk(&WARP_VL, tb + 16)),
                    ),
                    _mm512_permutex2var_epi32(
                        load_i32x16_d(chunk(&WARP_VH, tb)),
                        idx,
                        load_i32x16_d(chunk(&WARP_VH, tb + 16)),
                    ),
                )
            };
            let s0 = _mm256_inserti128_si256::<1>(
                _mm256_castsi128_si256(load_u8x16(chunk(src, ra * ss))),
                load_u8x16(chunk(src, rb * ss)),
            );
            let s = _mm512_zextsi256_si512(s0);
            let acc = _mm512_dpbusd_epi32(yuv4, _mm512_permutexvar_epi8(sl, s), fl);
            let acc = _mm512_dpbusd_epi32(acc, _mm512_permutexvar_epi8(su, s), fh);
            _mm512_cvtepi32_epi16(_mm512_srai_epi32::<3>(acc))
        }};
    }
    let m: [__m256i; 8] = if KH == 0 {
        yatay(src, ss, abcd, mx)
    } else {
        [
            cift!(0),
            cift!(1),
            cift!(2),
            cift!(3),
            cift!(4),
            cift!(5),
            cift!(6),
            cift!(7),
        ]
    };
    let yuv = _mm512_set1_epi32(if t_cikti { 64 << 8 } else { 1024 << 8 });
    let toplam = warp_dikey!(KV, m, abcd, my, yuv);
    for (q, s) in toplam.into_iter().enumerate() {
        let y = 2 * q;
        if t_cikti {
            let v: __m256i = _mm512_cvtsepi32_epi16(_mm512_srai_epi32::<15>(s));
            store_i16x8(chunk_mut(tmp, y * ds), _mm256_castsi256_si128(v));
            store_i16x8(
                chunk_mut(tmp, (y + 1) * ds),
                _mm256_extracti128_si256::<1>(v),
            );
        } else {
            let v = _mm512_max_epi32(_mm512_srai_epi32::<19>(s), _mm512_setzero_si512());
            let b = _mm512_cvtusepi32_epi8(v);
            store_u8x8(chunk_mut(dst, y * ds), b);
            store_u8x8(chunk_mut(dst, (y + 1) * ds), _mm_srli_si128::<8>(b));
        }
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
    // SAFETY: (1) ISA: bu işlevin adresi yalnız `Avx512IclToken` ile verilir
    // (`warp8x8_fn`); belirteç AVX512ICL (VBMI, VNNI dahil) tespitinin
    // kanıtıdır. (2) sınır: `warp_sozlesmesi` kaynak bölgesini (15 satır × 16
    // bayt, `MC_KUYRUK`), hedefte 8 satır × 8 baytı ve filtre indeksinin
    // `[0, 192]` aralığını kapsar; toplama dizinleri ayrıca denetlenir, erişimler
    // denetimlidir. (3) hizalama/takma ad: `dst` tek `&mut`, `src` `&`.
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
    // SAFETY: (1) ISA: bu işlevin adresi yalnız `Avx512IclToken` ile verilir
    // (`warp8x8t_fn`); belirteç AVX512ICL tespitinin kanıtıdır. (2) sınır:
    // `warp_sozlesmesi` kaynak bölgesini, `tmp`'de 8 satır × 8 öğeyi ve filtre
    // indeksini kapsar; toplama dizinleri ayrıca denetlenir. (3) hizalama/takma
    // ad: `tmp` tek `&mut`, `src` `&`.
    unsafe { warp_govde::<true>(&mut [], tmp, ts, src, ss, abcd, mx, my) }
}

/// `warp8x8` AVX512ICL yuvası (yalnız belirteçle).
#[must_use]
pub fn warp8x8_fn(_avx512: Avx512IclToken) -> Warp8x8Fn {
    warp8x8_giris
}

/// `warp8x8t` AVX512ICL yuvası (yalnız belirteçle).
#[must_use]
pub fn warp8x8t_fn(_avx512: Avx512IclToken) -> Warp8x8tFn {
    warp8x8t_giris
}
