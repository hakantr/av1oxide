//! CDEF AVX-512 (AVX512ICL) filtre ve yön çekirdekleri, 8 ve 16 bpc.
//!
//! Dört kenarı mevcut 8 bpc 4×4 ve 8×8 blokların komşu satırları bir kez
//! paketlenir. VBMI bir pikselin dört komşusunu aynı `i32` şeridine dizer,
//! GFNI her komşu farkını bayt içinde kaydırır ve VNNI katkıları toplar.
//! Diğer 8 bpc bloklarda yöntem AVX2 ve SSE gövdeleriyle aynıdır (satırlar
//! dilimlerden, tap komşusu satır yazmacından `pshufb`, eksik kenar = merkez
//! piksel); 512 bit yazmaç dört 128 bit şerit taşır (`W = 8`: şerit `k` =
//! satır `y + k`; `W = 4`: şerit `k` = satırlar `y + 2k`, `y + 2k + 1`).
//! Çıktı satırları maskeli saklamayla ([`super::mem::store_u8_k`]) yazılır.
//!
//! 16 bpc bloklar (dav1d `cdef_filter_4x4_16bpc` düzeni): bir 4×4 dörtlüğün
//! 8 × 8 kelimelik komşuluğu iki yazmaçtadır; her `i32` şeridi bir pikselin
//! `k = 0` ve `k = 1` komşusunu tek `vpermi2w` ile toplar, `vpdpwssds` iki tap
//! katsayısını birlikte uygular. Eksik kenar pikselleri −16384'tür (katkısı
//! 0, en küçük/en büyükte seçilmez); bütün kenar durumları aynı gövdededir.
//! 4×8 ve 8×8 dörtlükleri ortak satır gruplarını paylaşır.
//!
//! Yön araması dav1d `f5e4faa` düzenini izler. Bir 8×8 bloktaki pikselleri
//! çizgilere göre dizer ve VNNI ile dörder pikseli toplar.
//!
//! ## Yetki ve `unsafe`
//!
//! `#[target_feature]` işlevleri AVX-512F/BW/VL kullanır. Paketli filtre için
//! VBMI, VNNI ve GFNI, yön araması için VBMI ve VNNI de gerekir. Yuva
//! işaretçileri yalnız bu özellikleri doğrulayan [`Avx512IclToken`] ile verilir.
//!
//! ```compile_fail,E0061
//! // Belirteçsiz yuva işaretçisi alınamaz.
//! let _ = av1oxide::dsp::x86::cdef_avx512::filter_avx512_fn();
//! ```

#![allow(clippy::needless_range_loop)]
#![allow(unsafe_code)]

use super::cdef::{DIR_AB, MAX_ROWS, TAPS16, Tap, ilog2, pencere_tamam16, sb16_govdesi, yedek4};
use super::cdef_sse::{SEL4, SEL8, VSEL4, VSEL8, dir_ok, filter_ok, filter_skaler};
use super::mem::{
    Satirlar, SatirlarMut, chunk, chunk_mut, load_i32x16, load_u8x16, load_u8x64, store_u8_k,
    store_u8x16,
};
use crate::cpu::Avx512IclToken;
use crate::dsp::cdef::{
    CdefBitDepth, CdefBlockSize, CdefDirFn, CdefDirResult, CdefDsp, CdefEdgeFlags, CdefFilterFn,
    CdefFilterParams, adjust_strength,
};
use core::arch::x86_64::_mm512_setr_epi64;
use core::arch::x86_64::{
    __m128i, __m512i, _mm_cvtsi32_si128, _mm_cvtsi64_si128, _mm_insert_epi16, _mm_insert_epi32,
    _mm_set_epi64x, _mm_setzero_si128, _mm_slli_si128, _mm_srli_si128, _mm_unpacklo_epi64,
    _mm256_castsi256_si128, _mm256_extracti128_si256, _mm512_abs_epi16, _mm512_add_epi16,
    _mm512_broadcast_i32x4, _mm512_castsi128_si512, _mm512_cvtepi16_epi8, _mm512_inserti32x4,
    _mm512_mask_blend_epi16, _mm512_mask_sub_epi16, _mm512_max_epi16, _mm512_min_epi16,
    _mm512_min_epu16, _mm512_movepi16_mask, _mm512_mulhrs_epi16, _mm512_mullo_epi16,
    _mm512_or_si512, _mm512_set1_epi16, _mm512_setzero_si512, _mm512_shuffle_epi8,
    _mm512_slli_epi16, _mm512_srai_epi16, _mm512_srl_epi16, _mm512_sub_epi16, _mm512_subs_epu16,
};
use core::arch::x86_64::{
    _mm_cvtsi128_si32, _mm_loadu_si128, _mm256_add_epi32, _mm256_cmpeq_epi32_mask,
    _mm256_maskz_compress_epi32, _mm256_max_epi32, _mm256_permute2x128_si256, _mm256_shuffle_epi32,
    _mm256_sub_epi32, _mm512_add_epi32, _mm512_castps_si512, _mm512_castsi512_ps,
    _mm512_castsi512_si256, _mm512_cmpgt_epu16_mask, _mm512_dpbusd_epi32,
    _mm512_extracti64x4_epi64, _mm512_madd_epi16, _mm512_mask_blend_epi32, _mm512_mullo_epi32,
    _mm512_packs_epi32, _mm512_packus_epi16, _mm512_permutex2var_epi8, _mm512_permutexvar_epi8,
    _mm512_set1_epi8, _mm512_set1_epi32, _mm512_shuffle_ps, _mm512_xor_si512,
};
use core::arch::x86_64::{
    _mm512_bitshuffle_epi64_mask, _mm512_castsi512_si128, _mm512_mask_permutexvar_epi8,
};

use core::arch::x86_64::{
    _mm_cvtsi128_si64, _mm_extract_epi32, _mm512_and_si512, _mm512_cmplt_epu8_mask,
    _mm512_cvtepi32_epi8, _mm512_gf2p8affine_epi64_epi8, _mm512_mask_sub_epi8, _mm512_max_epi32,
    _mm512_max_epu8, _mm512_min_epi32, _mm512_min_epu8, _mm512_set1_epi64, _mm512_srai_epi32,
    _mm512_srli_epi32, _mm512_sub_epi8, _mm512_subs_epu8,
};

use core::arch::x86_64::{
    _mm512_bslli_epi128, _mm512_maskz_permutexvar_epi8, _mm512_shuffle_i32x4,
};

use core::arch::x86_64::{
    __m256i, _mm_or_si128, _mm_set1_epi16, _mm256_unpackhi_epi64, _mm256_unpacklo_epi64,
    _mm512_cmpgt_epi16_mask, _mm512_cvtepi32_epi16, _mm512_dpwssds_epi32, _mm512_mask_mov_epi32,
    _mm512_permutex2var_epi16, _mm512_permutex2var_epi32,
};

/// `s[off..off+N]` küçük sonlu tamsayısı (denetimli dizi referansıyla).
macro_rules! le {
    ($t:ty, $n:literal, $s:expr, $off:expr) => {
        <$t>::from_le_bytes(*chunk::<u8, $n>($s, $off))
    };
}

/// AVX512ICL yön yuvası (`HBD`: 10 ve 12 bit piksel deposu).
#[must_use]
pub const fn find_dir_avx512_fn<const HBD: bool>(_t: Avx512IclToken) -> CdefDirFn {
    find_dir_entry::<HBD>
}

fn find_dir_entry<const HBD: bool>(img: &[u8], stride: usize, bd: CdefBitDepth) -> CdefDirResult {
    // SAFETY: (1) ISA: yuva yalnız AVX512ICL belirteciyle alınır (VBMI ve VNNI dahil).
    // (2) sınır: gövde okumadan önce sekizinci satırın sonunu doğrular.
    // (3) hizalama/takma ad: girdi salt okunur bir dilimdir.
    unsafe { find_dir::<HBD>(img, stride, bd) }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
fn find_dir<const HBD: bool>(img: &[u8], stride: usize, bd: CdefBitDepth) -> CdefDirResult {
    if !dir_ok(img, stride, bd, HBD) {
        return (CdefDsp::scalar_for(bd).dir)(img, stride, bd);
    }
    let base = img.as_ptr();
    let pixels = if HBD {
        let row = |y: usize| {
            // SAFETY: (1) ISA: `_mm_loadu_si128` SSE2 gerektirir ve x86_64 bunu sağlar.
            // (2) sınır: `dir_ok` 7*stride + 16 baytı doğruladı, y 0..8 içindedir.
            // (3) hizalama/takma ad: yükleme hizasızdır ve kaynak salt okunurdur.
            unsafe { _mm_loadu_si128(base.add(y * stride).cast()) }
        };
        let shift = _mm_cvtsi32_si128(bd.min_8() as i32);
        let even = _mm512_srl_epi16(z4(row(0), row(2), row(4), row(6)), shift);
        let odd = _mm512_srl_epi16(z4(row(1), row(3), row(5), row(7)), shift);
        if _mm512_cmpgt_epu16_mask(_mm512_or_si512(even, odd), _mm512_set1_epi16(255)) != 0 {
            return (CdefDsp::scalar_for(bd).dir)(img, stride, bd);
        }
        _mm512_packus_epi16(even, odd)
    } else {
        let row = |y: usize| {
            // SAFETY: (1) ISA: `read_unaligned` ek işlemci özelliği gerektirmez.
            // (2) sınır: `dir_ok` 7*stride + 8 baytı doğruladı, y 0..8 içindedir.
            // (3) hizalama/takma ad: okuma hizasızdır ve kaynak salt okunurdur.
            unsafe { base.add(y * stride).cast::<i64>().read_unaligned() }
        };
        let row_pair =
            |y: usize| _mm_unpacklo_epi64(_mm_cvtsi64_si128(row(y)), _mm_cvtsi64_si128(row(y + 1)));
        z4(row_pair(0), row_pair(2), row_pair(4), row_pair(6))
    };
    dir_costs(pixels)
}

const NO_LINE: usize = 15;

/// Her 32 bit şeride ait çizginin en çok sekiz pikselini iki permütasyona diz.
/// İkinci ve dördüncü 128 bit şerit, yönün 90° karşılığını taşır.
const fn dir_permutations(dirs: [usize; 4], lines: [usize; 8]) -> [[u8; 64]; 2] {
    let mut order = [[64u8; 64]; 2];
    let mut i = 0;
    while i < 16 {
        let dir = dirs[i % 4] + 4 * (i / 4 % 2);
        let line = lines[i / 8 * 4 + i % 4];
        let mut n = 0;
        let mut pixel = 0;
        while pixel < 64 {
            let (y, x) = (pixel / 8, pixel % 8);
            let segment = match dir {
                0 => y + x,
                1 => y + x / 2,
                2 => y,
                3 => 3 + y - x / 2,
                4 => 7 + y - x,
                5 => 3 + x - y / 2,
                6 => x,
                _ => y / 2 + x,
            };
            if segment == line {
                order[n / 4][4 * i + n % 4] = pixel as u8;
                n += 1;
            }
            pixel += 1;
        }
        i += 1;
    }
    order
}

// Çizgiler uzunluğa göre eşlenir. İlk iki grup merkez, son iki grup kenar
// çaprazlarını taşır. Ortadaki gruplar eksenleri ve eğik yönlerin merkezini taşır.
const DIR_GATHERS: [[[u8; 64]; 2]; 6] = [
    dir_permutations([0; 4], [4, 10, 6, 8, 5, 9, 7, NO_LINE]),
    dir_permutations([1, 1, 3, 3], [7, NO_LINE, 2, 8, 2, 8, 7, NO_LINE]),
    dir_permutations([2, 2, 1, 1], [0, 1, 3, 4, 4, 5, 5, 6]),
    dir_permutations([2, 2, 3, 3], [2, 3, 3, 4, 6, 7, 5, 6]),
    dir_permutations([0; 4], [0, 14, 2, 12, 1, 13, 3, 11]),
    dir_permutations([1, 1, 3, 3], [1, 9, 0, 10, 0, 10, 1, 9]),
];
const DIR_CENTER: [i32; 16] = [
    168, 120, 105, 140, 168, 120, 105, 140, 140, 105, 140, 105, 140, 105, 140, 105,
];
const DIR_EDGES: [i32; 16] = [
    840, 280, 210, 420, 840, 280, 210, 420, 420, 210, 420, 210, 420, 210, 420, 210,
];

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
#[inline]
fn dir_costs(pixels: __m512i) -> CdefDirResult {
    let pixels = _mm512_xor_si512(pixels, _mm512_set1_epi8(-128));
    let ones = _mm512_set1_epi8(1);
    let zero = _mm512_setzero_si512();
    let gather = |group: usize, half| load_u8x64(&DIR_GATHERS[group][half]);
    let padded = |group, half| _mm512_permutex2var_epi8(pixels, gather(group, half), zero);
    let full = |group, half| _mm512_permutexvar_epi8(gather(group, half), pixels);
    let sum = |a, b| _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(zero, ones, a), ones, b);
    let square_pair = |a, b| {
        let packed = _mm512_packs_epi32(a, b);
        _mm512_madd_epi16(packed, packed)
    };

    let d0 = sum(padded(0, 0), padded(0, 1));
    let d1 = sum(padded(1, 0), padded(1, 1));
    let d2 = sum(full(2, 0), full(2, 1));
    let d3 = sum(full(3, 0), full(3, 1));
    let d4 = _mm512_dpbusd_epi32(zero, ones, padded(4, 0));
    let d5 = _mm512_dpbusd_epi32(zero, ones, padded(5, 0));

    // Her çizginin toplamının karesi 840 / çizgi uzunluğu ile çarpılır.
    let diagonal = _mm512_add_epi32(
        _mm512_mullo_epi32(square_pair(d0, d1), load_i32x16(&DIR_CENTER)),
        _mm512_mullo_epi32(square_pair(d4, d5), load_i32x16(&DIR_EDGES)),
    );
    let axis = _mm512_mullo_epi32(square_pair(d2, d3), _mm512_set1_epi32(105));
    let first = _mm512_castps_si512(_mm512_shuffle_ps::<0xc9>(
        _mm512_castsi512_ps(diagonal),
        _mm512_castsi512_ps(axis),
    ));
    let lanes = _mm512_add_epi32(first, _mm512_mask_blend_epi32(0x6666, diagonal, axis));
    let cost = _mm256_add_epi32(
        _mm512_castsi512_si256(lanes),
        _mm512_extracti64x4_epi64::<1>(lanes),
    );

    let opposite = _mm256_permute2x128_si256::<0x01>(cost, cost);
    let best = _mm256_max_epi32(cost, opposite);
    let best = _mm256_max_epi32(best, _mm256_shuffle_epi32::<0x4e>(best));
    let best = _mm256_max_epi32(best, _mm256_shuffle_epi32::<0xb1>(best));
    let winners = _mm256_cmpeq_epi32_mask(best, cost);
    let variance = _mm256_maskz_compress_epi32(winners, _mm256_sub_epi32(best, opposite));
    CdefDirResult {
        dir: winners.trailing_zeros() as u8,
        var: (_mm_cvtsi128_si32(_mm256_castsi256_si128(variance)) as u32) >> 10,
    }
}

/// 8 bpc `fb` (AVX512ICL): yalnız [`Avx512IclToken`] ile.
#[must_use]
pub const fn filter_avx512_fn(_t: Avx512IclToken) -> CdefFilterFn {
    filter_avx512_entry
}

/// 16 bpc `fb` (AVX512ICL): yalnız [`Avx512IclToken`] ile.
#[must_use]
pub const fn filter16_avx512_fn(_t: Avx512IclToken) -> CdefFilterFn {
    filter16_avx512_entry
}

/// 8 bpc `fb` (AVX512ICL) girişi.
fn filter_avx512_entry(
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
    // Sıcak yol (dört kenar mevcut, bayt aritmetiği aralığı) doğrudan paketli
    // çekirdeğe gider: genel `filter8`'in büyük yığın çerçevesi ve ek çağrı
    // katmanı blok başına ödenmez.
    let (pri, sec) = (params.pri_strength, params.sec_strength);
    // Eksik kenarlar da paketli yoldadır: komşu dizini eksik bölgeye düşen
    // şeritler merkez pikseli alır (katkı 0, en küçük/en büyüğü etkilemez).
    let paketli = pri <= 15 && sec <= 4 && (pri | sec) != 0 && (2..=6).contains(&params.damping);
    let tam = params.edges.bits() == 0b1111;
    // SAFETY: (1) ISA: bu işlevin adresi yalnız `Avx512IclToken` ile verilir
    // (`filter_avx512_fn`); belirteç VBMI, VNNI ve GFNI dahil AVX512ICL
    // tespiti + maske izninin kanıtıdır. (2) sınır: `filter_ok` dst
    // satırlarında `0..w+2`, mevcut kenarlarda top/bottom satırlarında
    // `w+4`, left'te `2h` baytı kapsar. Geniş yüklemeler ayrıca dilim
    // boyunu denetler. (3) hizalama/takma ad: `dst` tek `&mut`, kaynaklar `&`.
    unsafe {
        match params.size {
            CdefBlockSize::W8H8 if paketli && tam => {
                packed_filter8::<false>(dst, stride, left, top, bottom, params);
            }
            CdefBlockSize::W4H4 if paketli && tam => {
                packed_filter4::<false>(dst, stride, left, top, bottom, params);
            }
            CdefBlockSize::W8H8 if paketli => {
                packed_filter8::<true>(dst, stride, left, top, bottom, params);
            }
            CdefBlockSize::W4H4 if paketli => {
                packed_filter4::<true>(dst, stride, left, top, bottom, params);
            }
            _ => filter8(dst, stride, left, top, bottom, params),
        }
    }
}

/// Çözücünün 8 bpc doğrudan çağrısı (`decode::cdef`): işlev işaretçisi ve
/// [`filter_ok`] katmanı olmadan paketli 4×4/8×8 çekirdeklerine gider; diğer
/// durumlar [`filter_avx512_entry`]'ye düşer. Çağıranın satır içine alınır.
///
/// Tam [`filter_ok`] yerine yalnız paketli çekirdeklerin hızlı pencerelerinin
/// istediği uzunluklar denetlenir; yetmeyen girdi sözleşmeli girişe düşer.
/// Çekirdekler belleğe yalnız denetimli pencerelerle erişir.
#[inline(always)]
pub(crate) fn suz_dogrudan(
    t: Avx512IclToken,
    dst: &mut [u8],
    stride: usize,
    left: &[u8],
    top: &[u8],
    bottom: &[u8],
    params: CdefFilterParams,
) {
    let _ = t;
    let (pri, sec) = (params.pri_strength, params.sec_strength);
    let paketli = params.bit_depth == CdefBitDepth::B8
        && pri <= 15
        && sec <= 4
        && (pri | sec) != 0
        && params.dir < 8
        && (2..=6).contains(&params.damping);
    if !paketli {
        return filter_avx512_entry(dst, stride, left, top, bottom, params);
    }
    // Paketli çekirdekler kendi pencere denetimini yapar; yetmeyen girdide
    // (dilim sonu köşe blokları) sözleşmeli denetim ve skaler devir çekirdeğin
    // soğuk yolundadır.
    if params.size == CdefBlockSize::W4H8 {
        return filter_avx512_entry(dst, stride, left, top, bottom, params);
    }
    let e = params.edges.bits();
    let tam = e == 0b1111;
    // SAFETY: (1) ISA: `t` (`Avx512IclToken`) VBMI, VNNI, GFNI ve BITALG dahil
    // AVX512ICL tespitinin kanıtıdır. (2) sınır: paketli çekirdekler bütün
    // okuma/yazmaları denetimli pencerelerden yapar (aşımda panik, bellek
    // dışına erişim yok). (3) hizalama/takma ad: `dst` tek `&mut`, kaynaklar `&`.
    unsafe {
        match (params.size, tam) {
            (CdefBlockSize::W8H8, true) => {
                packed_filter8::<false>(dst, stride, left, top, bottom, params);
            }
            (CdefBlockSize::W8H8, false) => {
                packed_filter8::<true>(dst, stride, left, top, bottom, params);
            }
            (_, false) => {
                packed_filter4::<true>(dst, stride, left, top, bottom, params);
            }
            (_, true) => {
                packed_filter4::<false>(dst, stride, left, top, bottom, params);
            }
        }
    }
}

/// SB başına sabit girdiler ([`sb420`]).
#[derive(Clone, Copy)]
pub(crate) struct Sb420Par {
    /// Luma ve kroma satır adımı (bayt).
    pub ys: usize,
    pub uvs: usize,
    /// Bandın ilk satırının düzlem içindeki bayt ofseti (`plane_y * stride`).
    pub y_row: usize,
    pub uv_row: usize,
    /// Kare genişliği (4 piksellik birim) ve bandın üst ve alt komşusu var mı.
    pub bw: usize,
    pub have_top: bool,
    pub have_bottom: bool,
    /// Luma birincil/ikincil, kroma birincil/ikincil güç; sönümleme (luma).
    pub y_pri: u8,
    pub y_sec: u8,
    pub uv_pri: u8,
    pub uv_sec: u8,
    pub damping: u8,
    /// Kroma gücü sıfırdan farklı mı (`uv_lvl != 0`).
    pub chroma: bool,
    /// Yön/varyans geçerli mi (`y_pri != 0 || uv_pri != 0`).
    pub dir_var: bool,
}

/// Bloklar arası durum: yedek çift tamponunun seçici biti ve "önceki blok sağ
/// yedeğini yazdı" bayrakları (luma, kroma).
pub(crate) struct Sb420Durum {
    pub bit: usize,
    pub prev_saved: [bool; 2],
}

/// [`sb420`]'nin sayaçları (`ToolCounts` alanlarına eklenir).
#[derive(Default)]
pub(crate) struct Sb420Say {
    pub luma: u64,
    pub chroma: u64,
    pub adj_zero: u64,
    pub skipped8: u64,
    pub filtered8: u64,
    pub dir_hist: [u64; 8],
    /// 4:2:2 kromada birincil güç sıfırdan farklı bloklar (`cdef_uv422_pri`).
    pub uv422_pri: u64,
}

/// [`sb420_tam`] için belirteçli giriş (çağıranın satır içine alınır).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn sb420(
    t: Avx512IclToken,
    data: &mut [&mut [u8]; 3],
    tops: &[&[u8]; 3],
    lr: &mut [[[u8; 32]; 3]; 2],
    durum: &mut Sb420Durum,
    p: &Sb420Par,
    say: &mut Sb420Say,
    noskip: u8,
    yonler: &[(u8, u32); 8],
    bx: usize,
    bx_end: usize,
    bx0: usize,
) -> usize {
    let _ = t;
    // SAFETY: (1) ISA: `t` (`Avx512IclToken`) VBMI, VNNI, GFNI ve BITALG dahil
    // AVX512ICL tespitinin kanıtıdır. (2) sınır: çekirdek bütün okuma/yazmaları
    // denetimli `Satirlar`/`SatirlarMut` pencerelerinden yapar ve bir bloğu
    // yazmadan önce pencerelerini doğrular. (3) hizalama/takma ad: düzlemler
    // tek `&mut` dizisinden ayrık alınır, üst satır tamponları paylaşılan dilimdir.
    unsafe {
        sb420_tam(
            data, tops, lr, durum, p, say, noskip, yonler, bx, bx_end, bx0,
        )
    }
}

// Sağ iki sütun yedeği (dav1d `backup2x8`): çekirdek bloğu süzmeden önce zaten
// yazmaçta tuttuğu ham satırlardan bir sonraki bloğun sol sütunlarını çıkarır.
// 8×8: satır `r` (16 bayt: sütun `0..16`) için bayt 6 ve 7; ilk dört satır `raw_ab`,
// sonraki dört `raw_cd` (satır başına bir 128 bit şerit).
const fn sag_yedek8_dizin() -> [u8; 64] {
    let mut idx = [0u8; 64];
    let mut i = 0;
    while i < 16 {
        let r = i / 2;
        let c = i % 2;
        idx[i] = if r < 4 {
            (16 * r + 6 + c) as u8
        } else {
            (64 + 16 * (r - 4) + 6 + c) as u8
        };
        i += 1;
    }
    idx
}

// 4×4: gövde yazmacı `[üst0, üst1, gövde0..3, alt0, alt1]` (satır başına bir
// qword); gövde satırı `r` qword `2 + r`, sütun 2 ve 3 (bloğun son iki sütunu).
const fn sag_yedek4_dizin() -> [u8; 64] {
    let mut idx = [0u8; 64];
    let mut i = 0;
    while i < 8 {
        let r = i / 2;
        let c = i % 2;
        idx[i] = (16 + 8 * r + 2 + c) as u8;
        i += 1;
    }
    idx
}

static SAG_YEDEK8: [u8; 64] = sag_yedek8_dizin();
static SAG_YEDEK4: [u8; 64] = sag_yedek4_dizin();

/// 8 bpc 4:2:0 süper bloğun blokları (dav1d `cdef_brow` blok döngüsü): her
/// süzülen 8×8'de luma 8×8 ve iki kroma 4×4 tek gövdede işlenir; düzlem kurulumu,
/// parametre denetimi ve çağrı yükü yoktur, bloğun sağ iki sütunu (bir sonraki
/// bloğun sol yedeği) çekirdeğin zaten yazmaçta tuttuğu ham satırlardan `lr`'ye
/// yazılır. Atlanan bloklar (`noskip` biti 0) burada sayılır. Dört kenarı mevcut
/// bloklar kenarsız gövdeyi (`K = false`), kare kenarındaki bloklar eksik kenar
/// komşularını merkez pikselle değiştiren gövdeyi (`K = true`) kullanır.
///
/// Pencereleri yetmeyen ilk blokta **hiçbir şey yazmadan** o bloğun `bx`'i döner;
/// çağıran o bloğu genel yolla işleyip döngüyü sonrasından sürdürür. `bx_end`'e
/// ulaşılırsa `bx_end` döner. Parametreler paketli çekirdek aralığındadır
/// (çağıran garanti eder: güç ≤ 15, ikincil ≤ 4, `3 <= damping <= 6`).
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni,gfni,avx512bitalg")]
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn sb420_tam(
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
    static SIFIR12: [u8; 12] = [0; 12];
    let (ys, uvs) = (p.ys, p.uvs);
    if ys.max(uvs) > STRIDE_SINIR {
        return bx;
    }
    let chroma = p.chroma;
    let mut bit = durum.bit & 1;
    let mut prev = durum.prev_saved;
    // Sol yedekler döngü boyunca yazmaçta taşınır (blok başına bellek turu ve
    // `lr` saklama/yükleme yok); girişte `lr[bit]`'ten alınır, çıkışta geri yazılır.
    let mut sy = load_u8x16(chunk::<u8, 16>(&lr[bit][0], 0));
    let mut su = le!(i64, 8, &lr[bit][1], 0);
    let mut sv = le!(i64, 8, &lr[bit][2], 0);
    let [dy, du, dv] = data;
    let sag_idx = load_u8x64(&SAG_YEDEK4);
    let li = load_u8x64(&PACKED_LEFT4);
    let ust_alt = u8::from(p.have_top) << 2 | u8::from(p.have_bottom) << 3;
    while bx < bx_end {
        let i = ((bx - bx0) >> 1) & 7;
        if (noskip >> i) & 1 == 0 {
            say.skipped8 += 1;
            prev = [false; 2];
            bx += 2;
            continue;
        }
        let e = u8::from(bx > 0) | u8::from(bx + 2 < p.bw) << 1 | ust_alt;
        let (dir, var) = yonler[i];
        let (luma, ypri) = if p.y_pri != 0 {
            let adj = adjust_strength(i32::from(p.y_pri), var) as u8;
            (adj != 0 || p.y_sec != 0, adj)
        } else {
            (p.y_sec != 0, 0)
        };
        let ydir = if p.y_pri != 0 { dir & 7 } else { 0 };
        let udir = if p.uv_pri != 0 { dir & 7 } else { 0 };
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
        let (x, xuv) = (bx * 4, bx * 2);
        let (y_off, uv_off) = (p.y_row + x, p.uv_row + xuv);
        let has_left = e & 1 != 0;
        // Blok gövdesi: `$k` = eksik kenar var (maskeli). Aynı gövde iki kez açılır.
        macro_rules! govde {
            ($k:literal) => {{
                // --- luma kenar satırları (paylaşılan okuma) ve gövde penceresi
                let mut edge_y = _mm512_setzero_si512();
                let mut dly = None;
                if luma {
                    let (t0, t1) = if !$k || e & 4 != 0 {
                        let Some(t) = Satirlar::<2, 12>::yeni(tops[0], x, ys) else {
                            break;
                        };
                        (t.satir(0), t.satir(1))
                    } else {
                        (&SIFIR12, &SIFIR12)
                    };
                    let (b0, b1) = if !$k || e & 8 != 0 {
                        let Some(bo) = Satirlar::<2, 12>::yeni(
                            dy,
                            y_off.wrapping_add(ys.wrapping_mul(8)).wrapping_sub(2),
                            ys,
                        ) else {
                            break;
                        };
                        (bo.satir(0), bo.satir(1))
                    } else {
                        (&SIFIR12, &SIFIR12)
                    };
                    edge_y = z4(kenar12(t0), kenar12(t1), kenar12(b0), kenar12(b1));
                    if has_left && !prev[0] {
                        let Some(w) = Satirlar::<8, 2>::yeni(dy, y_off - 2, ys) else {
                            break;
                        };
                        let q = |a: usize| {
                            let r = |k: usize| u64::from(u16::from_le_bytes(*w.satir::<2>(a + k)));
                            (r(0) | r(1) << 16 | r(2) << 32 | r(3) << 48) as i64
                        };
                        sy = _mm_set_epi64x(q(4), q(0));
                    }
                    dly = SatirlarMut::<8, 16>::yeni(dy, y_off, ys);
                    if dly.is_none() {
                        break;
                    }
                }
                // --- kroma kenar satırları ve gövde pencereleri -------------
                let (mut tu0, mut tu1, mut bu0, mut bu1) = (0i64, 0i64, 0i64, 0i64);
                let (mut tv0, mut tv1, mut bv0, mut bv1) = (0i64, 0i64, 0i64, 0i64);
                let (mut dlu, mut dlv) = (None, None);
                if chroma {
                    let q = |r: &[u8; 8]| i64::from_le_bytes(*r);
                    if !$k || e & 4 != 0 {
                        let (Some(tu), Some(tv)) = (
                            Satirlar::<2, 8>::yeni(tops[1], xuv, uvs),
                            Satirlar::<2, 8>::yeni(tops[2], xuv, uvs),
                        ) else {
                            break;
                        };
                        (tu0, tu1) = (q(tu.satir(0)), q(tu.satir(1)));
                        (tv0, tv1) = (q(tv.satir(0)), q(tv.satir(1)));
                    }
                    if !$k || e & 8 != 0 {
                        let o = uv_off.wrapping_add(uvs.wrapping_mul(4)).wrapping_sub(2);
                        let (Some(bu), Some(bv)) = (
                            Satirlar::<2, 8>::yeni(du, o, uvs),
                            Satirlar::<2, 8>::yeni(dv, o, uvs),
                        ) else {
                            break;
                        };
                        (bu0, bu1) = (q(bu.satir(0)), q(bu.satir(1)));
                        (bv0, bv1) = (q(bv.satir(0)), q(bv.satir(1)));
                    }
                    if has_left && !prev[1] {
                        let (Some(wu), Some(wv)) = (
                            Satirlar::<4, 2>::yeni(du, uv_off - 2, uvs),
                            Satirlar::<4, 2>::yeni(dv, uv_off - 2, uvs),
                        ) else {
                            break;
                        };
                        let q = |w: &Satirlar<'_, 4, 2>| {
                            let r = |k: usize| u64::from(u16::from_le_bytes(*w.satir::<2>(k)));
                            (r(0) | r(1) << 16 | r(2) << 32 | r(3) << 48) as i64
                        };
                        su = q(&wu);
                        sv = q(&wv);
                    }
                    dlu = SatirlarMut::<4, 8>::yeni(du, uv_off, uvs);
                    dlv = SatirlarMut::<4, 8>::yeni(dv, uv_off, uvs);
                    if dlu.is_none() || dlv.is_none() {
                        break;
                    }
                }
                // --- luma 8×8 --------------------------------------------
                if let (true, Some(dly)) = (luma, dly.as_mut()) {
                    let left = if has_left {
                        _mm512_castsi128_si512(sy)
                    } else {
                        _mm512_setzero_si512()
                    };
                    let mut body = |first: usize, perm: &[u8; 64]| {
                        let mut row = |r: usize| load_u8x16(dly.satir_mut::<16>(r));
                        let raw = z4(row(first), row(first + 1), row(first + 2), row(first + 3));
                        let prefix = _mm512_maskz_permutexvar_epi8(
                            0x0003_0003_0003_0003,
                            load_u8x64(perm),
                            left,
                        );
                        (_mm512_or_si512(_mm512_bslli_epi128::<2>(raw), prefix), raw)
                    };
                    let (ab, raw_ab) = body(0, &PACKED_LEFT8_FIRST);
                    let (cd, raw_cd) = body(4, &PACKED_LEFT8_SECOND);
                    let sag = _mm512_permutex2var_epi8(raw_ab, load_u8x64(&SAG_YEDEK8), raw_cd);
                    sy = _mm512_castsi512_si128(sag);
                    let a = _mm512_shuffle_i32x4::<0b01000100>(edge_y, ab);
                    let b = _mm512_shuffle_i32x4::<0b01001110>(ab, cd);
                    let c = _mm512_shuffle_i32x4::<0b11101110>(cd, edge_y);
                    let params = CdefFilterParams {
                        bit_depth: CdefBitDepth::B8,
                        size: CdefBlockSize::W8H8,
                        pri_strength: ypri,
                        sec_strength: p.y_sec,
                        dir: ydir,
                        damping: p.damping,
                        edges: CdefEdgeFlags::ALL,
                    };
                    let k = packed_sabit(params);
                    match (ypri != 0, p.y_sec != 0) {
                        (true, true) => {
                            packed_filter8_yaz::<true, true, $k, 16>(dly, a, b, c, &k, e)
                        }
                        (true, false) => {
                            packed_filter8_yaz::<true, false, $k, 16>(dly, a, b, c, &k, e)
                        }
                        _ => packed_filter8_yaz::<false, true, $k, 16>(dly, a, b, c, &k, e),
                    }
                }

                // --- iki kroma 4×4 ---------------------------------------
                if let (Some(mut dlu), Some(mut dlv)) = (dlu, dlv) {
                    let params = CdefFilterParams {
                        bit_depth: CdefBitDepth::B8,
                        size: CdefBlockSize::W4H4,
                        pri_strength: p.uv_pri,
                        sec_strength: p.uv_sec,
                        dir: udir,
                        damping: p.damping - 1,
                        edges: CdefEdgeFlags::ALL,
                    };
                    let k = packed_sabit(params);
                    let m = KENAR_MASKE[usize::from(e)];
                    macro_rules! kroma {
                        ($d:ident, $t0:expr, $t1:expr, $b0:expr, $b1:expr, $sol:ident) => {{
                            let qd = |r: &[u8; 8]| i64::from_le_bytes(*r);
                            let body = _mm512_setr_epi64(
                                $t0,
                                $t1,
                                qd($d.satir_mut::<8>(0)),
                                qd($d.satir_mut::<8>(1)),
                                qd($d.satir_mut::<8>(2)),
                                qd($d.satir_mut::<8>(3)),
                                $b0,
                                $b1,
                            );
                            let sag = _mm512_permutexvar_epi8(sag_idx, body);
                            let nsol = _mm_cvtsi128_si64(_mm512_castsi512_si128(sag));
                            let src = _mm512_permutex2var_epi8(
                                body,
                                li,
                                _mm512_set1_epi64(if has_left { $sol } else { 0 }),
                            );
                            let r = match (p.uv_pri != 0, p.uv_sec != 0) {
                                (true, true) => packed_dortluk::<true, true, $k>(src, &k, m),
                                (true, false) => packed_dortluk::<true, false, $k>(src, &k, m),
                                _ => packed_dortluk::<false, true, $k>(src, &k, m),
                            };
                            $sol = nsol;
                            let out = _mm512_cvtepi32_epi8(r);
                            *$d.satir_mut::<4>(0) = _mm_cvtsi128_si32(out).to_le_bytes();
                            *$d.satir_mut::<4>(1) = _mm_extract_epi32::<1>(out).to_le_bytes();
                            *$d.satir_mut::<4>(2) = _mm_extract_epi32::<2>(out).to_le_bytes();
                            *$d.satir_mut::<4>(3) = _mm_extract_epi32::<3>(out).to_le_bytes();
                        }};
                    }
                    kroma!(dlu, tu0, tu1, bu0, bu1, su);
                    kroma!(dlv, tv0, tv1, bv0, bv1, sv);
                }
            }};
        }
        if e == 0b1111 {
            govde!(false);
        } else {
            govde!(true);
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
        }
        say.filtered8 += 1;
        prev = [luma, chroma];
        bit ^= 1;
        bx += 2;
    }
    // Sonraki bloğun (ya da genel yolun) sol yedeği `lr[bit]`'te olmalı.
    store_u8x16(chunk_mut::<u8, 16>(&mut lr[bit][0], 0), sy);
    *chunk_mut::<u8, 8>(&mut lr[bit][1], 0) = su.to_le_bytes();
    *chunk_mut::<u8, 8>(&mut lr[bit][2], 0) = sv.to_le_bytes();
    durum.bit = bit;
    durum.prev_saved = prev;
    bx
}

/// 8 bpc 4:2:2 süper bloğun blokları ([`sb420_tam`]'in eşi): her süzülen 8×8'de
/// luma 8×8 ve iki kroma 4×8 (iki 4×4 dörtlük, ortak sol yedek ve kenar satırları)
/// tek gövdede işlenir; düzlem kurulumu,
/// parametre denetimi ve çağrı yükü yoktur, bloğun sağ iki sütunu (bir sonraki
/// bloğun sol yedeği) çekirdeğin zaten yazmaçta tuttuğu ham satırlardan `lr`'ye
/// yazılır. Atlanan bloklar (`noskip` biti 0) burada sayılır. Dört kenarı mevcut
/// bloklar kenarsız gövdeyi (`K = false`), kare kenarındaki bloklar eksik kenar
/// komşularını merkez pikselle değiştiren gövdeyi (`K = true`) kullanır.
///
/// Pencereleri yetmeyen ilk blokta **hiçbir şey yazmadan** o bloğun `bx`'i döner;
/// çağıran o bloğu genel yolla işleyip döngüyü sonrasından sürdürür. `bx_end`'e
/// ulaşılırsa `bx_end` döner. Parametreler paketli çekirdek aralığındadır
/// (çağıran garanti eder: güç ≤ 15, ikincil ≤ 4, `3 <= damping <= 6`).
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni,gfni,avx512bitalg")]
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn sb422_tam(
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
    static SIFIR12: [u8; 12] = [0; 12];
    let (ys, uvs) = (p.ys, p.uvs);
    if ys.max(uvs) > STRIDE_SINIR {
        return bx;
    }
    let chroma = p.chroma;
    let mut bit = durum.bit & 1;
    let mut prev = durum.prev_saved;
    // Sol yedekler döngü boyunca yazmaçta taşınır (blok başına bellek turu ve
    // `lr` saklama/yükleme yok); girişte `lr[bit]`'ten alınır, çıkışta geri yazılır.
    let mut sy = load_u8x16(chunk::<u8, 16>(&lr[bit][0], 0));
    let mut su = load_u8x16(chunk::<u8, 16>(&lr[bit][1], 0));
    let mut sv = load_u8x16(chunk::<u8, 16>(&lr[bit][2], 0));
    let [dy, du, dv] = data;
    let sag_idx = load_u8x64(&SAG_YEDEK422);
    let li_u = load_u8x64(&PACKED_LEFT422_UST);
    let li_l = load_u8x64(&PACKED_LEFT422_ALT);
    let ust_alt = u8::from(p.have_top) << 2 | u8::from(p.have_bottom) << 3;
    while bx < bx_end {
        let i = ((bx - bx0) >> 1) & 7;
        if (noskip >> i) & 1 == 0 {
            say.skipped8 += 1;
            prev = [false; 2];
            bx += 2;
            continue;
        }
        let e = u8::from(bx > 0) | u8::from(bx + 2 < p.bw) << 1 | ust_alt;
        let (dir, var) = yonler[i];
        let (luma, ypri) = if p.y_pri != 0 {
            let adj = adjust_strength(i32::from(p.y_pri), var) as u8;
            (adj != 0 || p.y_sec != 0, adj)
        } else {
            (p.y_sec != 0, 0)
        };
        let ydir = if p.y_pri != 0 { dir & 7 } else { 0 };
        let udir = if p.uv_pri != 0 {
            UV_DIR422[usize::from(dir & 7)]
        } else {
            0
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
        let (x, xuv) = (bx * 4, bx * 2);
        let (y_off, uv_off) = (p.y_row + x, p.uv_row + xuv);
        let has_left = e & 1 != 0;
        // Blok gövdesi: `$k` = eksik kenar var (maskeli). Aynı gövde iki kez açılır.
        macro_rules! govde {
            ($k:literal) => {{
                // --- luma kenar satırları (paylaşılan okuma) ve gövde penceresi
                let mut edge_y = _mm512_setzero_si512();
                let mut dly = None;
                if luma {
                    let (t0, t1) = if !$k || e & 4 != 0 {
                        let Some(t) = Satirlar::<2, 12>::yeni(tops[0], x, ys) else {
                            break;
                        };
                        (t.satir(0), t.satir(1))
                    } else {
                        (&SIFIR12, &SIFIR12)
                    };
                    let (b0, b1) = if !$k || e & 8 != 0 {
                        let Some(bo) = Satirlar::<2, 12>::yeni(
                            dy,
                            y_off.wrapping_add(ys.wrapping_mul(8)).wrapping_sub(2),
                            ys,
                        ) else {
                            break;
                        };
                        (bo.satir(0), bo.satir(1))
                    } else {
                        (&SIFIR12, &SIFIR12)
                    };
                    edge_y = z4(kenar12(t0), kenar12(t1), kenar12(b0), kenar12(b1));
                    if has_left && !prev[0] {
                        let Some(w) = Satirlar::<8, 2>::yeni(dy, y_off - 2, ys) else {
                            break;
                        };
                        let q = |a: usize| {
                            let r = |k: usize| u64::from(u16::from_le_bytes(*w.satir::<2>(a + k)));
                            (r(0) | r(1) << 16 | r(2) << 32 | r(3) << 48) as i64
                        };
                        sy = _mm_set_epi64x(q(4), q(0));
                    }
                    dly = SatirlarMut::<8, 16>::yeni(dy, y_off, ys);
                    if dly.is_none() {
                        break;
                    }
                }
                // --- kroma kenar satırları ve gövde pencereleri (4×8) -------
                let (mut tu0, mut tu1, mut bu0, mut bu1) = (0i64, 0i64, 0i64, 0i64);
                let (mut tv0, mut tv1, mut bv0, mut bv1) = (0i64, 0i64, 0i64, 0i64);
                let (mut dlu, mut dlv) = (None, None);
                if chroma {
                    let q = |r: &[u8; 8]| i64::from_le_bytes(*r);
                    if !$k || e & 4 != 0 {
                        let (Some(tu), Some(tv)) = (
                            Satirlar::<2, 8>::yeni(tops[1], xuv, uvs),
                            Satirlar::<2, 8>::yeni(tops[2], xuv, uvs),
                        ) else {
                            break;
                        };
                        (tu0, tu1) = (q(tu.satir(0)), q(tu.satir(1)));
                        (tv0, tv1) = (q(tv.satir(0)), q(tv.satir(1)));
                    }
                    if !$k || e & 8 != 0 {
                        let o = uv_off.wrapping_add(uvs.wrapping_mul(8)).wrapping_sub(2);
                        let (Some(bu), Some(bv)) = (
                            Satirlar::<2, 8>::yeni(du, o, uvs),
                            Satirlar::<2, 8>::yeni(dv, o, uvs),
                        ) else {
                            break;
                        };
                        (bu0, bu1) = (q(bu.satir(0)), q(bu.satir(1)));
                        (bv0, bv1) = (q(bv.satir(0)), q(bv.satir(1)));
                    }
                    if has_left && !prev[1] {
                        let (Some(wu), Some(wv)) = (
                            Satirlar::<8, 2>::yeni(du, uv_off - 2, uvs),
                            Satirlar::<8, 2>::yeni(dv, uv_off - 2, uvs),
                        ) else {
                            break;
                        };
                        let q = |w: &Satirlar<'_, 8, 2>| {
                            let r = |k: usize| u64::from(u16::from_le_bytes(*w.satir::<2>(k)));
                            let lo = r(0) | r(1) << 16 | r(2) << 32 | r(3) << 48;
                            let hi = r(4) | r(5) << 16 | r(6) << 32 | r(7) << 48;
                            _mm_set_epi64x(hi as i64, lo as i64)
                        };
                        su = q(&wu);
                        sv = q(&wv);
                    }
                    dlu = SatirlarMut::<8, 8>::yeni(du, uv_off, uvs);
                    dlv = SatirlarMut::<8, 8>::yeni(dv, uv_off, uvs);
                    if dlu.is_none() || dlv.is_none() {
                        break;
                    }
                }
                // --- luma 8×8 --------------------------------------------
                if let (true, Some(dly)) = (luma, dly.as_mut()) {
                    let left = if has_left {
                        _mm512_castsi128_si512(sy)
                    } else {
                        _mm512_setzero_si512()
                    };
                    let mut body = |first: usize, perm: &[u8; 64]| {
                        let mut row = |r: usize| load_u8x16(dly.satir_mut::<16>(r));
                        let raw = z4(row(first), row(first + 1), row(first + 2), row(first + 3));
                        let prefix = _mm512_maskz_permutexvar_epi8(
                            0x0003_0003_0003_0003,
                            load_u8x64(perm),
                            left,
                        );
                        (_mm512_or_si512(_mm512_bslli_epi128::<2>(raw), prefix), raw)
                    };
                    let (ab, raw_ab) = body(0, &PACKED_LEFT8_FIRST);
                    let (cd, raw_cd) = body(4, &PACKED_LEFT8_SECOND);
                    let sag = _mm512_permutex2var_epi8(raw_ab, load_u8x64(&SAG_YEDEK8), raw_cd);
                    sy = _mm512_castsi512_si128(sag);
                    let a = _mm512_shuffle_i32x4::<0b01000100>(edge_y, ab);
                    let b = _mm512_shuffle_i32x4::<0b01001110>(ab, cd);
                    let c = _mm512_shuffle_i32x4::<0b11101110>(cd, edge_y);
                    let params = CdefFilterParams {
                        bit_depth: CdefBitDepth::B8,
                        size: CdefBlockSize::W8H8,
                        pri_strength: ypri,
                        sec_strength: p.y_sec,
                        dir: ydir,
                        damping: p.damping,
                        edges: CdefEdgeFlags::ALL,
                    };
                    let k = packed_sabit(params);
                    match (ypri != 0, p.y_sec != 0) {
                        (true, true) => {
                            packed_filter8_yaz::<true, true, $k, 16>(dly, a, b, c, &k, e)
                        }
                        (true, false) => {
                            packed_filter8_yaz::<true, false, $k, 16>(dly, a, b, c, &k, e)
                        }
                        _ => packed_filter8_yaz::<false, true, $k, 16>(dly, a, b, c, &k, e),
                    }
                }

                // --- iki kroma 4×8 (her biri iki dörtlük) -----------------
                if let (Some(mut dlu), Some(mut dlv)) = (dlu, dlv) {
                    let params = CdefFilterParams {
                        bit_depth: CdefBitDepth::B8,
                        size: CdefBlockSize::W4H8,
                        pri_strength: p.uv_pri,
                        sec_strength: p.uv_sec,
                        dir: udir,
                        damping: p.damping - 1,
                        edges: CdefEdgeFlags::ALL,
                    };
                    let k = packed_sabit(params);
                    // Üst dörtlüğün altı, alt dörtlüğün üstü blok içindedir.
                    let m_ust = KENAR_MASKE[usize::from((e | 8) & 15)];
                    let m_alt = KENAR_MASKE[usize::from((e | 4) & 15)];
                    macro_rules! kroma {
                        ($d:ident, $t0:expr, $t1:expr, $b0:expr, $b1:expr, $sol:ident) => {{
                            let qd = |r: &[u8; 8]| i64::from_le_bytes(*r);
                            let (r0, r1, r2, r3) = (
                                qd($d.satir_mut::<8>(0)),
                                qd($d.satir_mut::<8>(1)),
                                qd($d.satir_mut::<8>(2)),
                                qd($d.satir_mut::<8>(3)),
                            );
                            let (r4, r5, r6, r7) = (
                                qd($d.satir_mut::<8>(4)),
                                qd($d.satir_mut::<8>(5)),
                                qd($d.satir_mut::<8>(6)),
                                qd($d.satir_mut::<8>(7)),
                            );
                            let ust = _mm512_setr_epi64($t0, $t1, r0, r1, r2, r3, r4, r5);
                            let alt = _mm512_setr_epi64(r2, r3, r4, r5, r6, r7, $b0, $b1);
                            let sag = _mm512_permutex2var_epi8(ust, sag_idx, alt);
                            let sol = if has_left {
                                _mm512_broadcast_i32x4($sol)
                            } else {
                                _mm512_setzero_si512()
                            };
                            let src_u = _mm512_permutex2var_epi8(ust, li_u, sol);
                            let src_a = _mm512_permutex2var_epi8(alt, li_l, sol);
                            let (ru, ra) = match (p.uv_pri != 0, p.uv_sec != 0) {
                                (true, true) => (
                                    packed_dortluk::<true, true, $k>(src_u, &k, m_ust),
                                    packed_dortluk::<true, true, $k>(src_a, &k, m_alt),
                                ),
                                (true, false) => (
                                    packed_dortluk::<true, false, $k>(src_u, &k, m_ust),
                                    packed_dortluk::<true, false, $k>(src_a, &k, m_alt),
                                ),
                                _ => (
                                    packed_dortluk::<false, true, $k>(src_u, &k, m_ust),
                                    packed_dortluk::<false, true, $k>(src_a, &k, m_alt),
                                ),
                            };
                            $sol = _mm512_castsi512_si128(sag);
                            let (ou, oa) = (_mm512_cvtepi32_epi8(ru), _mm512_cvtepi32_epi8(ra));
                            *$d.satir_mut::<4>(0) = _mm_cvtsi128_si32(ou).to_le_bytes();
                            *$d.satir_mut::<4>(1) = _mm_extract_epi32::<1>(ou).to_le_bytes();
                            *$d.satir_mut::<4>(2) = _mm_extract_epi32::<2>(ou).to_le_bytes();
                            *$d.satir_mut::<4>(3) = _mm_extract_epi32::<3>(ou).to_le_bytes();
                            *$d.satir_mut::<4>(4) = _mm_cvtsi128_si32(oa).to_le_bytes();
                            *$d.satir_mut::<4>(5) = _mm_extract_epi32::<1>(oa).to_le_bytes();
                            *$d.satir_mut::<4>(6) = _mm_extract_epi32::<2>(oa).to_le_bytes();
                            *$d.satir_mut::<4>(7) = _mm_extract_epi32::<3>(oa).to_le_bytes();
                        }};
                    }
                    kroma!(dlu, tu0, tu1, bu0, bu1, su);
                    kroma!(dlv, tv0, tv1, bv0, bv1, sv);
                }
            }};
        }
        if e == 0b1111 {
            govde!(false);
        } else {
            govde!(true);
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
            if p.uv_pri != 0 {
                say.uv422_pri += 1;
            }
        }
        say.filtered8 += 1;
        prev = [luma, chroma];
        bit ^= 1;
        bx += 2;
    }
    // Sonraki bloğun (ya da genel yolun) sol yedeği `lr[bit]`'te olmalı.
    store_u8x16(chunk_mut::<u8, 16>(&mut lr[bit][0], 0), sy);
    store_u8x16(chunk_mut::<u8, 16>(&mut lr[bit][1], 0), su);
    store_u8x16(chunk_mut::<u8, 16>(&mut lr[bit][2], 0), sv);
    durum.bit = bit;
    durum.prev_saved = prev;
    bx
}

/// [`sb422_tam`] için belirteçli giriş (çağıranın satır içine alınır).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn sb422(
    t: Avx512IclToken,
    data: &mut [&mut [u8]; 3],
    tops: &[&[u8]; 3],
    lr: &mut [[[u8; 32]; 3]; 2],
    durum: &mut Sb420Durum,
    p: &Sb420Par,
    say: &mut Sb420Say,
    noskip: u8,
    yonler: &[(u8, u32); 8],
    bx: usize,
    bx_end: usize,
    bx0: usize,
) -> usize {
    let _ = t;
    // SAFETY: (1) ISA: `t` (`Avx512IclToken`) VBMI, VNNI, GFNI ve BITALG dahil
    // AVX512ICL tespitinin kanıtıdır. (2) sınır: çekirdek bütün okuma/yazmaları
    // denetimli `Satirlar`/`SatirlarMut` pencerelerinden yapar ve bir bloğu
    // yazmadan önce pencerelerini doğrular. (3) hizalama/takma ad: düzlemler
    // tek `&mut` dizisinden ayrık alınır, üst satır tamponları paylaşılan dilimdir.
    unsafe {
        sb422_tam(
            data, tops, lr, durum, p, say, noskip, yonler, bx, bx_end, bx0,
        )
    }
}

// 4:2:2 kroma yön tablosu (`uv_dirs[1]`, dav1d `cdef_apply_tmpl.c`).
const UV_DIR422: [u8; 8] = [7, 0, 2, 4, 5, 6, 6, 6];

// 4×8 kroma: sağ iki sütun yedeği. `ust` gövde satırları qword 2..5 (satır
// 0..3), `alt` yazmacının qword 2..5'i satır 4..7; 16 bayt = satır başına 2.
const fn sag_yedek422_dizin() -> [u8; 64] {
    let mut idx = [0u8; 64];
    let mut i = 0;
    while i < 16 {
        let r = (i / 2) % 4;
        let c = i % 2;
        let b = 16 + 8 * r + 2 + c;
        idx[i] = if i < 8 { b as u8 } else { (64 + b) as u8 };
        i += 1;
    }
    idx
}
static SAG_YEDEK422: [u8; 64] = sag_yedek422_dizin();

// 4×8 kromanın iki dörtlüğü için sol ekleme tabloları. Dörtlüğün 8×8
// komşuluğunda (satır `y`, bayt `8y + x`) gövde satırları (`x - 0` ile okunur)
// 2 bayt kaydırılır ve sol iki sütunu 16 baytlık sol yedekten (satır başına 2 bayt;
// ikinci kaynak 16 baytlık şeridin yayımıdır) alır; üst/alt kenar satırları
// zaten `x - 2`den başlar. Üst dörtlükte gövde satırları ızgara 2..8 (gövde
// satırı 0..5), alt dörtlükte ızgara 0..6 (gövde satırı 2..7)'dir.
const fn packed_left422<const ALT: bool>() -> [u8; 64] {
    let mut perm = [0u8; 64];
    let mut i = 0;
    while i < 64 {
        let y = i / 8;
        let x = i % 8;
        // Izgara satırının gövde satırı sırası (kenar satırı ise `None`).
        let govde_sira = if ALT {
            if y < 6 { Some(y + 2) } else { None }
        } else if y >= 2 {
            Some(y - 2)
        } else {
            None
        };
        perm[i] = match govde_sira {
            Some(r) => {
                if x < 2 {
                    (64 + 2 * r + x) as u8
                } else {
                    (i - 2) as u8
                }
            }
            None => i as u8,
        };
        i += 1;
    }
    perm
}
static PACKED_LEFT422_UST: [u8; 64] = packed_left422::<false>();
static PACKED_LEFT422_ALT: [u8; 64] = packed_left422::<true>();

/// [`sb444_tam`] için belirteçli giriş (çağıranın satır içine alınır).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn sb444(
    t: Avx512IclToken,
    data: &mut [&mut [u8]; 3],
    tops: &[&[u8]; 3],
    lr: &mut [[[u8; 32]; 3]; 2],
    durum: &mut Sb420Durum,
    p: &Sb420Par,
    say: &mut Sb420Say,
    noskip: u8,
    yonler: &[(u8, u32); 8],
    bx: usize,
    bx_end: usize,
    bx0: usize,
) -> usize {
    let _ = t;
    // SAFETY: (1) ISA: `t` (`Avx512IclToken`) VBMI, VNNI, GFNI ve BITALG dahil
    // AVX512ICL tespitinin kanıtıdır. (2) sınır: çekirdek bütün okuma/yazmaları
    // denetimli `Satirlar`/`SatirlarMut` pencerelerinden yapar ve bir bloğu
    // yazmadan önce pencerelerini doğrular. (3) hizalama/takma ad: düzlemler
    // tek `&mut` dizisinden ayrık alınır, üst satır tamponları paylaşılan dilimdir.
    unsafe {
        sb444_tam(
            data, tops, lr, durum, p, say, noskip, yonler, bx, bx_end, bx0,
        )
    }
}

/// 8 bpc 4:4:4 süper blok döngüsü ([`sb420_tam`]'in eşi): üç düzlem de 8×8'dir,
/// luma ile aynı paketli 8×8 gövdesi kullanılır (kroma gücü/yönü/sönümü ile).
/// Sol yedekler döngü boyunca üç xmm yazmaçta taşınır.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni,gfni,avx512bitalg")]
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn sb444_tam(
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
    static SIFIR12: [u8; 12] = [0; 12];
    let (ys, uvs) = (p.ys, p.uvs);
    if ys.max(uvs) > STRIDE_SINIR {
        return bx;
    }
    let chroma = p.chroma;
    let mut bit = durum.bit & 1;
    let mut prev = durum.prev_saved;
    let mut s0 = load_u8x16(chunk::<u8, 16>(&lr[bit][0], 0));
    let mut s1 = load_u8x16(chunk::<u8, 16>(&lr[bit][1], 0));
    let mut s2 = load_u8x16(chunk::<u8, 16>(&lr[bit][2], 0));
    let [d0, d1, d2] = data;
    let ust_alt = u8::from(p.have_top) << 2 | u8::from(p.have_bottom) << 3;
    while bx < bx_end {
        let i = ((bx - bx0) >> 1) & 7;
        if (noskip >> i) & 1 == 0 {
            say.skipped8 += 1;
            prev = [false; 2];
            bx += 2;
            continue;
        }
        let e = u8::from(bx > 0) | u8::from(bx + 2 < p.bw) << 1 | ust_alt;
        let (dir, var) = yonler[i];
        let (luma, ypri) = if p.y_pri != 0 {
            let adj = adjust_strength(i32::from(p.y_pri), var) as u8;
            (adj != 0 || p.y_sec != 0, adj)
        } else {
            (p.y_sec != 0, 0)
        };
        let ydir = if p.y_pri != 0 { dir & 7 } else { 0 };
        let udir = if p.uv_pri != 0 { dir & 7 } else { 0 };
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
        let x = bx * 4;
        let (y_off, uv_off) = (p.y_row + x, p.uv_row + x);
        let has_left = e & 1 != 0;
        macro_rules! govde {
            ($k:literal) => {{
                macro_rules! hazirla {
                    ($on:expr, $d:ident, $top:expr, $st:expr, $off:expr, $sreg:ident, $pv:expr, $win:ident, $edge:ident) => {
                        let mut $edge = _mm512_setzero_si512();
                        let mut $win = None;
                        if $on {
                            let (t0, t1) = if !$k || e & 4 != 0 {
                                let Some(t) = Satirlar::<2, 12>::yeni($top, x, $st) else {
                                    break;
                                };
                                (t.satir(0), t.satir(1))
                            } else {
                                (&SIFIR12, &SIFIR12)
                            };
                            let (b0, b1) = if !$k || e & 8 != 0 {
                                let Some(bo) = Satirlar::<2, 12>::yeni(
                                    $d,
                                    $off.wrapping_add($st.wrapping_mul(8)).wrapping_sub(2),
                                    $st,
                                ) else {
                                    break;
                                };
                                (bo.satir(0), bo.satir(1))
                            } else {
                                (&SIFIR12, &SIFIR12)
                            };
                            $edge = z4(kenar12(t0), kenar12(t1), kenar12(b0), kenar12(b1));
                            if has_left && !$pv {
                                let Some(w) = Satirlar::<8, 2>::yeni($d, $off - 2, $st) else {
                                    break;
                                };
                                let q = |a: usize| {
                                    let r = |k: usize| {
                                        u64::from(u16::from_le_bytes(*w.satir::<2>(a + k)))
                                    };
                                    (r(0) | r(1) << 16 | r(2) << 32 | r(3) << 48) as i64
                                };
                                $sreg = _mm_set_epi64x(q(4), q(0));
                            }
                            $win = SatirlarMut::<8, 16>::yeni($d, $off, $st);
                            if $win.is_none() {
                                break;
                            }
                        }
                    };
                }
                hazirla!(luma, d0, tops[0], ys, y_off, s0, prev[0], w0, e0);
                hazirla!(chroma, d1, tops[1], uvs, uv_off, s1, prev[1], w1, e1);
                hazirla!(chroma, d2, tops[2], uvs, uv_off, s2, prev[1], w2, e2);
                macro_rules! suz {
                    ($win:ident, $edge:ident, $sreg:ident, $pri:expr, $sec:expr, $dir:expr, $damp:expr) => {
                        if let Some(dly) = $win.as_mut() {
                            let left = if has_left {
                                _mm512_castsi128_si512($sreg)
                            } else {
                                _mm512_setzero_si512()
                            };
                            let mut body = |first: usize, perm: &[u8; 64]| {
                                let mut row = |r: usize| load_u8x16(dly.satir_mut::<16>(r));
                                let raw =
                                    z4(row(first), row(first + 1), row(first + 2), row(first + 3));
                                let prefix = _mm512_maskz_permutexvar_epi8(
                                    0x0003_0003_0003_0003,
                                    load_u8x64(perm),
                                    left,
                                );
                                (_mm512_or_si512(_mm512_bslli_epi128::<2>(raw), prefix), raw)
                            };
                            let (ab, raw_ab) = body(0, &PACKED_LEFT8_FIRST);
                            let (cd, raw_cd) = body(4, &PACKED_LEFT8_SECOND);
                            let sag =
                                _mm512_permutex2var_epi8(raw_ab, load_u8x64(&SAG_YEDEK8), raw_cd);
                            $sreg = _mm512_castsi512_si128(sag);
                            let a = _mm512_shuffle_i32x4::<0b01000100>($edge, ab);
                            let b = _mm512_shuffle_i32x4::<0b01001110>(ab, cd);
                            let c = _mm512_shuffle_i32x4::<0b11101110>(cd, $edge);
                            let params = CdefFilterParams {
                                bit_depth: CdefBitDepth::B8,
                                size: CdefBlockSize::W8H8,
                                pri_strength: $pri,
                                sec_strength: $sec,
                                dir: $dir,
                                damping: $damp,
                                edges: CdefEdgeFlags::ALL,
                            };
                            let k = packed_sabit(params);
                            match ($pri != 0, $sec != 0) {
                                (true, true) => {
                                    packed_filter8_yaz::<true, true, $k, 16>(dly, a, b, c, &k, e)
                                }
                                (true, false) => {
                                    packed_filter8_yaz::<true, false, $k, 16>(dly, a, b, c, &k, e)
                                }
                                _ => packed_filter8_yaz::<false, true, $k, 16>(dly, a, b, c, &k, e),
                            }
                        }
                    };
                }
                suz!(w0, e0, s0, ypri, p.y_sec, ydir, p.damping);
                suz!(w1, e1, s1, p.uv_pri, p.uv_sec, udir, p.damping - 1);
                suz!(w2, e2, s2, p.uv_pri, p.uv_sec, udir, p.damping - 1);
            }};
        }
        if e == 0b1111 {
            govde!(false);
        } else {
            govde!(true);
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
        }
        say.filtered8 += 1;
        prev = [luma, chroma];
        bit ^= 1;
        bx += 2;
    }
    store_u8x16(chunk_mut::<u8, 16>(&mut lr[bit][0], 0), s0);
    store_u8x16(chunk_mut::<u8, 16>(&mut lr[bit][1], 0), s1);
    store_u8x16(chunk_mut::<u8, 16>(&mut lr[bit][2], 0), s2);
    durum.bit = bit;
    durum.prev_saved = prev;
    bx
}

/// SB başına sabit girdiler ([`sb16`]; 10/12 bit 4:2:0 ya da tek renk).
#[derive(Clone, Copy)]
pub(crate) struct Sb16Par {
    pub bit_depth: CdefBitDepth,
    /// Luma ve kroma satır adımı (bayt).
    pub ys: usize,
    pub uvs: usize,
    /// Bandın ilk satırının düzlem içindeki bayt ofseti (`plane_y * stride`).
    pub y_row: usize,
    pub uv_row: usize,
    /// Kare genişliği (4 piksellik birim) ve bandın üst ve alt komşusu var mı.
    pub bw: usize,
    pub have_top: bool,
    pub have_bottom: bool,
    /// Bit derinliğine ölçeklenmiş luma/kroma birincil ve ikincil güçleri
    /// (`<< bitdepth_min_8`); sönümleme (luma, kroma `damping - 1`).
    pub y_pri: u8,
    pub y_sec: u8,
    pub uv_pri: u8,
    pub uv_sec: u8,
    pub damping: u8,
    /// Kroma süzülecek mi (4:2:0 ve `uv_lvl != 0`).
    pub chroma: bool,
    /// Yön/varyans geçerli mi (`y_pri != 0 || uv_pri != 0`).
    pub dir_var: bool,
}

/// [`sb16_tam`] için belirteçli giriş (çağıranın satır içine alınır).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn sb16(
    t: Avx512IclToken,
    data: &mut [&mut [u8]; 3],
    tops: &[&[u8]; 3],
    lr: &mut [[[u8; 32]; 3]; 2],
    durum: &mut Sb420Durum,
    p: &Sb16Par,
    say: &mut Sb420Say,
    noskip: u8,
    yonler: &[(u8, u32); 8],
    bx: usize,
    bx_end: usize,
    bx0: usize,
) -> usize {
    let _ = t;
    // SAFETY: (1) ISA: `t` (`Avx512IclToken`) AVX512ICL tespitinin kanıtıdır
    // (paketli 16 bpc çekirdekler VBMI ve VNNI de ister). (2) sınır: çekirdek
    // düzlemlere yalnız dilim denetimli pencerelerle erişir; süzgeç
    // çekirdeklerinin girişi sözleşme uzunluklarını denetler, yetmezse
    // sözleşmeli girişe (skaler devir dahil) düşer. (3) hizalama/takma ad:
    // düzlemler tek `&mut` dizisinden ayrık alınır; kenar tamponları
    // paylaşılan dilimdir.
    unsafe {
        sb16_tam(
            data, tops, lr, durum, p, say, noskip, yonler, bx, bx_end, bx0,
        )
    }
}

/// Bir düzlem bloğunu 16 bpc paketli çekirdekle süzer (`filter_plane` eşi):
/// alt iki satır canlı satırlardır (`dst` ile aynı tampon, `split_at_mut`).
/// Dilimler yetmezse sözleşmeli girişe düşer.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
#[inline]
#[allow(clippy::too_many_arguments)]
fn suz16_duzlem<const B: u8>(
    plane: &mut [u8],
    stride: usize,
    row0: usize,
    off: usize,
    top: &[u8],
    left: &[u8],
    params: CdefFilterParams,
) {
    let (w, h) = (params.size.w(), params.size.h());
    let have_bottom = params.edges.contains(CdefEdgeFlags::HAVE_BOTTOM);
    let top = if params.edges.contains(CdefEdgeFlags::HAVE_TOP) {
        top
    } else {
        &[]
    };
    let left = if params.edges.contains(CdefEdgeFlags::HAVE_LEFT) {
        left
    } else {
        &[]
    };
    let mid = row0.wrapping_add(h.wrapping_mul(stride));
    let (dst, bottom): (&mut [u8], &[u8]) = if have_bottom && mid <= plane.len() {
        let (up, low) = plane.split_at_mut(mid);
        let low: &[u8] = low;
        // Alt iki satır `x − 2` sütunundan başlar (`off - row0 = 2x` bayt).
        let b = (off - row0).wrapping_sub(4);
        match (up.get_mut(off..), low.get(b..)) {
            (Some(d), Some(b)) => (d, b),
            (Some(d), None) => (d, &[]),
            (None, _) => return,
        }
    } else {
        match plane.get_mut(off..) {
            Some(d) => (d, &[]),
            None => return,
        }
    };
    let ok = stride >= 2 * (w + 4)
        && stride <= usize::MAX >> 4
        && dst.len() >= (h - 1) * stride + 2 * (w + 2)
        && (left.is_empty() && !params.edges.contains(CdefEdgeFlags::HAVE_LEFT)
            || left.len() >= h * 4)
        && (!params.edges.contains(CdefEdgeFlags::HAVE_TOP) || top.len() >= stride + 2 * (w + 4))
        && (!params.edges.contains(CdefEdgeFlags::HAVE_BOTTOM)
            || bottom.len() >= stride + 2 * (w + 4));
    if ok && (params.pri_strength | params.sec_strength) != 0 {
        paket16_boyut::<B>(dst, stride, left, top, bottom, params);
    } else {
        filter16_avx512_entry(dst, stride, left, top, bottom, params);
    }
}

/// 10/12 bit 4:2:0 (ya da tek renk) süper bloğun blokları: [`sb420_tam`]'in
/// 16 bpc eşi. Her blokta bloğun sağ iki sütunu (bir sonraki bloğun sol
/// yedeği) süzmeden önce okunur; luma 8×8 ve (varsa) iki kroma 4×4 doğrudan
/// paketli çekirdeğe gider (blok başına `filter_plane`/`cdef_paket`/işlev
/// işaretçisi yok). Sol sütun bloğu (`bx == 0`) ve pencereleri yetmeyen ilk
/// blokta hiçbir şey yazmadan o bloğun `bx`'i döner.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn sb16_tam(
    data: &mut [&mut [u8]; 3],
    tops: &[&[u8]; 3],
    lr: &mut [[[u8; 32]; 3]; 2],
    durum: &mut Sb420Durum,
    p: &Sb16Par,
    say: &mut Sb420Say,
    noskip: u8,
    yonler: &[(u8, u32); 8],
    mut bx: usize,
    bx_end: usize,
    bx0: usize,
) -> usize {
    // Tam kenarlı blokların hızlı döngüsü; kaldığı bloktan (kare kenarı, bandın üst / alt
    // komşusu yok, pencere yetmiyor) aşağıdaki genel döngü sürdürür.
    bx = sb16_govde(
        data, tops, lr, durum, p, say, noskip, yonler, bx, bx_end, bx0,
    );
    if bx >= bx_end {
        return bx;
    }
    let (ys, uvs) = (p.ys, p.uvs);
    if ys.max(uvs) > STRIDE_SINIR {
        return bx;
    }
    let chroma = p.chroma;
    let mut bit = durum.bit & 1;
    let mut prev = durum.prev_saved;
    let [dy, du, dv] = data;
    let ust_alt = u8::from(p.have_top) << 2 | u8::from(p.have_bottom) << 3;
    while bx < bx_end {
        let i = ((bx - bx0) >> 1) & 7;
        if (noskip >> i) & 1 == 0 {
            say.skipped8 += 1;
            prev = [false; 2];
            bx += 2;
            continue;
        }
        if bx == 0 {
            break;
        }
        let e = 1 | u8::from(bx + 2 < p.bw) << 1 | ust_alt;
        let (dir, var) = yonler[i];
        let (luma, ypri) = if p.y_pri != 0 {
            let adj = adjust_strength(i32::from(p.y_pri), var) as u8;
            (adj != 0 || p.y_sec != 0, adj)
        } else {
            (p.y_sec != 0, 0)
        };
        let ydir = if p.y_pri != 0 { dir & 7 } else { 0 };
        let udir = if p.uv_pri != 0 { dir & 7 } else { 0 };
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
        // Byte ofsetleri: piksel başına 2 bayt.
        let (xb, xub) = (bx * 8, bx * 4);
        // Satırın sağ ucunda gövde penceresi çekirdek sözleşmesinin
        // `(w + 2)` pikselini taşımıyorsa blok genel yolun köşe tamponundan
        // geçer (skaler devre düşmemek için burada bırakılır).
        if (luma && ys < xb + 20) || (chroma && uvs < xub + 12) {
            break;
        }
        let (y_off, uv_off) = (p.y_row + xb, p.uv_row + xub);
        // --- sağ/sol yedekler: süzmeden önce canlı piksellerden (pencereler
        // yazmadan önce doğrulanır) -------------------------------------
        let mut sag_y = [0u32; 8];
        let mut sag_u = [0u32; 4];
        let mut sag_v = [0u32; 4];
        if luma {
            let Some(w) = Satirlar::<8, 4>::yeni(dy, y_off + 12, ys) else {
                break;
            };
            for r in 0..8 {
                sag_y[r] = u32::from_le_bytes(*w.satir::<4>(r));
            }
            if !prev[0] {
                let Some(w) = Satirlar::<8, 4>::yeni(dy, y_off - 4, ys) else {
                    break;
                };
                for r in 0..8 {
                    *chunk_mut::<u8, 4>(&mut lr[bit][0], 4 * r) = *w.satir::<4>(r);
                }
            }
        }
        if chroma {
            let (Some(wu), Some(wv)) = (
                Satirlar::<4, 4>::yeni(du, uv_off + 4, uvs),
                Satirlar::<4, 4>::yeni(dv, uv_off + 4, uvs),
            ) else {
                break;
            };
            for r in 0..4 {
                sag_u[r] = u32::from_le_bytes(*wu.satir::<4>(r));
                sag_v[r] = u32::from_le_bytes(*wv.satir::<4>(r));
            }
            if !prev[1] {
                let (Some(wu), Some(wv)) = (
                    Satirlar::<4, 4>::yeni(du, uv_off - 4, uvs),
                    Satirlar::<4, 4>::yeni(dv, uv_off - 4, uvs),
                ) else {
                    break;
                };
                for r in 0..4 {
                    *chunk_mut::<u8, 4>(&mut lr[bit][1], 4 * r) = *wu.satir::<4>(r);
                    *chunk_mut::<u8, 4>(&mut lr[bit][2], 4 * r) = *wv.satir::<4>(r);
                }
            }
        }
        let edges = CdefEdgeFlags::from_bits(e).unwrap_or(CdefEdgeFlags::ALL);
        // --- luma 8×8 --------------------------------------------------
        if luma {
            let params = CdefFilterParams {
                bit_depth: p.bit_depth,
                size: CdefBlockSize::W8H8,
                pri_strength: ypri,
                sec_strength: p.y_sec,
                dir: ydir,
                damping: p.damping,
                edges,
            };
            suz16_duzlem::<2>(
                dy,
                ys,
                p.y_row,
                y_off,
                &tops[0][xb.min(tops[0].len())..],
                &lr[bit][0],
                params,
            );
            for r in 0..8 {
                *chunk_mut::<u8, 4>(&mut lr[bit ^ 1][0], 4 * r) = sag_y[r].to_le_bytes();
            }
        }
        // --- iki kroma 4×4 ---------------------------------------------
        if chroma {
            let params = CdefFilterParams {
                bit_depth: p.bit_depth,
                size: CdefBlockSize::W4H4,
                pri_strength: p.uv_pri,
                sec_strength: p.uv_sec,
                dir: udir,
                damping: p.damping - 1,
                edges,
            };
            suz16_duzlem::<0>(
                du,
                uvs,
                p.uv_row,
                uv_off,
                &tops[1][xub.min(tops[1].len())..],
                &lr[bit][1],
                params,
            );
            suz16_duzlem::<0>(
                dv,
                uvs,
                p.uv_row,
                uv_off,
                &tops[2][xub.min(tops[2].len())..],
                &lr[bit][2],
                params,
            );
            for r in 0..4 {
                *chunk_mut::<u8, 4>(&mut lr[bit ^ 1][1], 4 * r) = sag_u[r].to_le_bytes();
                *chunk_mut::<u8, 4>(&mut lr[bit ^ 1][2], 4 * r) = sag_v[r].to_le_bytes();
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

/// 16 bpc `fb` (AVX512ICL) girişi.
fn filter16_avx512_entry(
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
    // SAFETY: (1) ISA: adres yalnız `Avx512IclToken` ile verilir
    // (`filter16_avx512_fn`; VBMI ve VNNI dahil). (2) sınır: `filter_ok`
    // (`bpp = 2`) dst'de `(h - 1) * stride + 2(w + 2)`, mevcut kenarlarda
    // top/bottom'da `stride + 2(w + 4)`, left'te `4h` baytı kapsar; gövdenin
    // en geniş okuması (8×8 sağ yarı, `y * stride + 4 .. + 20`) bu sınırdadır
    // ve yüklemeler ayrıca dilim denetimlidir. (3) hizalama/takma ad: `dst`
    // tek `&mut`, kaynaklar `&`.
    unsafe {
        match params.size {
            CdefBlockSize::W4H4 => paket16_boyut::<0>(dst, stride, left, top, bottom, params),
            CdefBlockSize::W4H8 => paket16_boyut::<1>(dst, stride, left, top, bottom, params),
            CdefBlockSize::W8H8 => paket16_boyut::<2>(dst, stride, left, top, bottom, params),
        }
    }
}

/// İki 128 bit şeritten 512 bit yazmaç (üst iki şerit 0).
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
#[inline]
fn z2(a: __m128i, b: __m128i) -> __m512i {
    _mm512_inserti32x4::<1>(_mm512_castsi128_si512(a), b)
}

/// Dört 128 bit şeritten 512 bit yazmaç.
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
#[inline]
fn z4(a: __m128i, b: __m128i, c: __m128i, d: __m128i) -> __m512i {
    let v = _mm512_inserti32x4::<1>(_mm512_castsi128_si512(a), b);
    _mm512_inserti32x4::<3>(_mm512_inserti32x4::<2>(v, c), d)
}

/// 128 bit tablo satırı dört şeride yayılmış.
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
#[inline]
fn yay(m: &[u8; 16]) -> __m512i {
    _mm512_broadcast_i32x4(load_u8x16(m))
}

/// `d < 0` olan lane'lerde `−c`, diğerlerinde `c` (`psignw` eşi; `c = 0` iken
/// fark etmez).
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
#[inline]
fn isaret(c: __m512i, d: __m512i) -> __m512i {
    _mm512_mask_sub_epi16(c, _mm512_movepi16_mask(d), _mm512_setzero_si512(), c)
}

// ---------------------------------------------------------------------------
// 8 bpc
// ---------------------------------------------------------------------------

/// 8 bpc kenar satırı: sütun `−2 .. w+2` (bayt 0 = sütun −2).
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
#[inline]
fn edge_row<const W: usize>(s: &[u8], o: usize) -> __m128i {
    let v = _mm_cvtsi64_si128(le!(i64, 8, s, o));
    if W == 8 {
        _mm_insert_epi32::<2>(v, le!(i32, 4, s, o + 8))
    } else {
        v
    }
}

/// [`edge_row::<8>`]'in denetimi önceden yapılmış eşi (12 baytlık satır).
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
#[inline]
fn kenar12(r: &[u8; 12]) -> __m128i {
    let (a, b) = r.split_at(8);
    let v = _mm_cvtsi64_si128(i64::from_le_bytes(a.try_into().unwrap_or([0; 8])));
    _mm_insert_epi32::<2>(v, i32::from_le_bytes(b.try_into().unwrap_or([0; 4])))
}

/// 8 bpc blok satırı: sütun −2, −1 `left`'ten (`l`), `0 .. w+2` `dst`'den.
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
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

/// Paketli çekirdeğin pencereleri yetmediğinde (dilim sonu köşe blokları):
/// sözleşme denetimi, uygunsa genel `filter8`, değilse skaler devir.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni,gfni,avx512bitalg")]
#[cold]
fn filter8_denetimli(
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
    filter8(dst, stride, left, top, bottom, params);
}

/// 8 bpc CDEF filtresi (AVX-512) — dav1d `cdef_filter_block_c` ile bit-exact.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni,gfni,avx512bitalg")]
fn filter8(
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
    let all = params.edges.bits() == 0b1111;
    // Bayt aritmetiğini AV1'in 8 bpc güç aralığında kullan.
    if all && pri <= 15 && sec <= 4 {
        match params.size {
            CdefBlockSize::W4H4 => {
                return packed_filter4::<false>(dst, stride, left, top, bottom, params);
            }
            CdefBlockSize::W8H8 => {
                return packed_filter8::<false>(dst, stride, left, top, bottom, params);
            }
            CdefBlockSize::W4H8 => {}
        }
    }
    match (params.size.w(), all, pri != 0 && sec != 0) {
        (8, true, true) => filter8_w::<8, false, true>(dst, stride, left, top, bottom, params),
        (8, true, false) => filter8_w::<8, false, false>(dst, stride, left, top, bottom, params),
        (8, false, true) => filter8_w::<8, true, true>(dst, stride, left, top, bottom, params),
        (8, false, false) => filter8_w::<8, true, false>(dst, stride, left, top, bottom, params),
        (_, true, true) => filter8_w::<4, false, true>(dst, stride, left, top, bottom, params),
        (_, true, false) => filter8_w::<4, false, false>(dst, stride, left, top, bottom, params),
        (_, false, true) => filter8_w::<4, true, true>(dst, stride, left, top, bottom, params),
        (_, false, false) => filter8_w::<4, true, false>(dst, stride, left, top, bottom, params),
    }
}

/// `W = 8`: şerit `k` = satır `i + k`; `W = 4`: şerit `k` = satırlar
/// `i + 2k`, `i + 2k + 1` (`[r ‖ r']`).
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
#[inline]
fn pack8<const W: usize>(rs: &[__m128i; MAX_ROWS], i: usize, h: usize) -> __m512i {
    if W == 8 {
        z4(rs[i], rs[i + 1], rs[i + 2], rs[i + 3])
    } else {
        let p = |j: usize| _mm_unpacklo_epi64(rs[j], rs[j + 1]);
        if h == 4 {
            z2(p(i), p(i + 2))
        } else {
            z4(p(i), p(i + 2), p(i + 4), p(i + 6))
        }
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
fn filter8_w<const W: usize, const EDGES: bool, const MINMAX: bool>(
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

    // ---- 1) kaynak satırları (rows[i] = mantıksal satır i − 2; 4×4'te
    // rows[8..12] sıfır: yalnız yazılmayan şeritleri besler) --------------
    let z128 = _mm_setzero_si128();
    let mut rows = [z128; MAX_ROWS];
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
    // Grup kaynakları: W = 8 → i = 0 .. n_rows − 3; W = 4 → i = 0 ..= 4.
    let z = _mm512_setzero_si512();
    let n_src = if W == 8 { n_rows - 3 } else { 5 };
    let mut srcs = [z; MAX_ROWS];
    for (i, v) in srcs.iter_mut().enumerate().take(n_src) {
        *v = pack8::<W>(&rows, i, h);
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
        let mut vrows = [z128; MAX_ROWS];
        for (i, v) in vrows.iter_mut().enumerate().take(n_rows) {
            let missing = (i < 2 && !has_top) || (i >= h + 2 && !has_bottom);
            *v = if missing { allv } else { colv };
        }
        for (i, v) in vsrcs.iter_mut().enumerate().take(n_src) {
            *v = pack8::<W>(&vrows, i, h);
        }
    }

    // ---- 2) tap listesi (dav1d `src/cdef_tmpl.c:121-155`) -----------------
    let (sel, vsel) = if W == 8 {
        (&SEL8, &VSEL8)
    } else {
        (&SEL4, &VSEL4)
    };
    let selz: [__m512i; 5] = core::array::from_fn(|i| yay(&sel[i]));
    let vselz: [__m512i; 5] = if EDGES {
        core::array::from_fn(|i| yay(&vsel[i]))
    } else {
        [z; 5]
    };
    let pri = i32::from(params.pri_strength);
    let sec = i32::from(params.sec_strength);
    let (pt, st) = TAPS16[usize::from(params.dir) & 7].split_at(4);
    let k0 = 4 - (pri & 1);
    let pk = [
        _mm512_set1_epi16(k0 as i16),
        _mm512_set1_epi16(((k0 & 3) | 2) as i16),
    ];
    let pri_thr = _mm512_set1_epi16(pri as i16);
    let sec_thr = _mm512_set1_epi16(sec as i16);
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
    let r2048 = _mm512_set1_epi16(2048);

    // ---- 3) satır grupları (W = 8: 4 satır; W = 4: 8 satır) ---------------
    let group = if W == 8 { 4 } else { 8 };
    let mut y = 0usize;
    while y < h {
        let px = _mm512_shuffle_epi8(srcs[y + 2], selz[2]);
        let mut minv = px;
        let mut maxv = px;
        let mut cons = |t: &Tap, thr: __m512i, cnt: __m128i| -> __m512i {
            let i = y + t.row;
            let bi = t.bi.min(4);
            let mut p = _mm512_shuffle_epi8(srcs[i], selz[bi]);
            if EDGES {
                let inv = _mm512_shuffle_epi8(vsrcs[i], vselz[bi]);
                p = _mm512_mask_blend_epi16(_mm512_movepi16_mask(inv), p, px);
            }
            let d = _mm512_sub_epi16(p, px);
            let ad = _mm512_abs_epi16(d);
            let c = _mm512_min_epu16(ad, _mm512_subs_epu16(thr, _mm512_srl_epi16(ad, cnt)));
            if MINMAX {
                minv = _mm512_min_epi16(p, minv);
                maxv = _mm512_max_epi16(p, maxv);
            }
            isaret(c, d)
        };
        let mut sum = z;
        if pri != 0 {
            for j in 0..2usize {
                let c = _mm512_add_epi16(
                    cons(&pt[2 * j], pri_thr, pri_cnt),
                    cons(&pt[2 * j + 1], pri_thr, pri_cnt),
                );
                sum = _mm512_add_epi16(sum, _mm512_mullo_epi16(c, pk[j]));
            }
        }
        if sec != 0 {
            for j in 0..2usize {
                let c = _mm512_add_epi16(
                    _mm512_add_epi16(
                        cons(&st[4 * j], sec_thr, sec_cnt),
                        cons(&st[4 * j + 1], sec_thr, sec_cnt),
                    ),
                    _mm512_add_epi16(
                        cons(&st[4 * j + 2], sec_thr, sec_cnt),
                        cons(&st[4 * j + 3], sec_thr, sec_cnt),
                    ),
                );
                let c = if j == 0 { _mm512_slli_epi16::<1>(c) } else { c };
                sum = _mm512_add_epi16(sum, c);
            }
        }
        // `(sum - (sum < 0) + 8) >> 4` (dav1d `src/cdef_tmpl.c:165,184,210`)
        let r = _mm512_add_epi16(sum, _mm512_srai_epi16::<15>(sum));
        let mut r = _mm512_add_epi16(_mm512_mulhrs_epi16(r, r2048), px);
        if MINMAX {
            r = _mm512_min_epi16(_mm512_max_epi16(r, minv), maxv);
        }
        // i16 → u8 (alt bayt, C `pixel` dönüşümü: mod 256; `vpmovwb`).
        let b = _mm512_cvtepi16_epi8(r);
        let (lo, hi) = (_mm256_castsi256_si128(b), _mm256_extracti128_si256::<1>(b));
        if W == 8 {
            // satır y+k = bayt 8k .. 8k+8; maske yalnız w = 8 sütunu açar.
            for (k, v) in [lo, _mm_srli_si128::<8>(lo), hi, _mm_srli_si128::<8>(hi)]
                .into_iter()
                .enumerate()
            {
                store_u8_k::<10>(chunk_mut(dst, (y + k) * stride), v, 0x00ff);
            }
        } else {
            // satır y+j = bayt 4j .. 4j+4; 4×4'te yalnız ilk dört satır.
            let satirlar = [
                lo,
                _mm_srli_si128::<4>(lo),
                _mm_srli_si128::<8>(lo),
                _mm_srli_si128::<12>(lo),
                hi,
                _mm_srli_si128::<4>(hi),
                _mm_srli_si128::<8>(hi),
                _mm_srli_si128::<12>(hi),
            ];
            for (j, v) in satirlar.into_iter().enumerate().take(h - y) {
                store_u8_k::<6>(chunk_mut(dst, (y + j) * stride), v, 0x000f);
            }
        }
        y += group;
    }
}

// ---------------------------------------------------------------------------
// 8 bpc, dört kenarı mevcut 4×4 ve 8×8 bloklar
// ---------------------------------------------------------------------------

// TAPS16'daki satır ve sütun kaydırmalarını bayt indislerine çevirir.
// Bir i32 şeridinin dört baytı aynı pikselin komşularını taşır.
const fn packed_taps() -> [[[u8; 64]; 3]; 8] {
    let mut table = [[[0; 64]; 3]; 8];
    let mut dir = 0;
    while dir < 8 {
        let mut g = 0;
        while g < 3 {
            let mut i = 0;
            while i < 64 {
                let p = i / 4;
                let tap = TAPS16[dir][g * 4 + i % 4];
                table[dir][g][i] = ((p / 4 + tap.row) * 8 + p % 4 + tap.bi) as u8;
                i += 1;
            }
            g += 1;
        }
        dir += 1;
    }
    table
}

const fn packed_centers() -> [u8; 64] {
    let mut idx = [0; 64];
    let mut i = 0;
    while i < idx.len() {
        let p = i / 4;
        idx[i] = ((2 + p / 4) * 8 + p % 4 + 2) as u8;
        i += 1;
    }
    idx
}

static PACKED_TAPS: [[[u8; 64]; 3]; 8] = packed_taps();
static PACKED_CENTERS: [u8; 64] = packed_centers();

/// Kenar bayrağına (`LEFT = 1, RIGHT = 2, TOP = 4, BOTTOM = 8`) göre 8×8
/// komşuluğun (bayt `8r + c`; satır/sütun `−2 ..`) geçerli baytları (dav1d
/// `edge_mask`).
const fn kenar_maskeleri() -> [u64; 16] {
    let mut t = [0u64; 16];
    let mut e = 0;
    while e < 16 {
        let mut m = 0u64;
        let mut r = 0;
        while r < 8 {
            let mut c = 0;
            while c < 8 {
                let satir = (r >= 2 && r < 6) || (r < 2 && e & 4 != 0) || (r >= 6 && e & 8 != 0);
                let sutun = (c >= 2 && c < 6) || (c < 2 && e & 1 != 0) || (c >= 6 && e & 2 != 0);
                if satir && sutun {
                    m |= 1 << (8 * r + c);
                }
                c += 1;
            }
            r += 1;
        }
        t[e] = m;
        e += 1;
    }
    t
}

static KENAR_MASKE: [u64; 16] = kenar_maskeleri();

// GFNI dönüşüm matrisinde her çıkış biti, sağa kaydırmada karşılık gelen
// giriş bitini seçer. Dışarı taşan bitlerin matris satırları sıfır kalır.
const fn right_shift_affine(shift: usize) -> i64 {
    let mut out = 0u64;
    let mut bit = 0;
    while bit + shift < 8 {
        out |= 1u64 << ((7 - bit) * 8 + bit + shift);
        bit += 1;
    }
    out as i64
}

/// `damping - ilog2(güç)` (alt sınır 0) kaydırmasının GFNI matrisi; dizin
/// `damping + lzcnt32(güç) - 30` (dav1d `gf_shr`: baştaki iki kayıt `>> 0`).
/// Paketli yolda `güç <= 15` ve `2 <= damping <= 6` olduğundan dizin `0..=7`dir.
static PACKED_SHIFTS: [i64; 8] = [
    right_shift_affine(0),
    right_shift_affine(0),
    right_shift_affine(1),
    right_shift_affine(2),
    right_shift_affine(3),
    right_shift_affine(4),
    right_shift_affine(5),
    right_shift_affine(6),
];

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni,gfni,avx512bitalg")]
#[inline]
fn packed_signed_taps(
    p: __m512i,
    center: __m512i,
    strength: __m512i,
    shift: __m512i,
    weights: __m512i,
    sum: __m512i,
) -> __m512i {
    // İşareti ağırlığa uygula. VNNI farkı işaretsiz, ağırlığı işaretli okur.
    let negative = _mm512_cmplt_epu8_mask(p, center);
    let diff = _mm512_mask_sub_epi8(_mm512_sub_epi8(p, center), negative, center, p);
    let shifted = _mm512_gf2p8affine_epi64_epi8::<0>(diff, shift);
    let limited = _mm512_min_epu8(diff, _mm512_subs_epu8(strength, shifted));
    let signed = _mm512_mask_sub_epi8(weights, negative, _mm512_setzero_si512(), weights);
    _mm512_dpbusd_epi32(sum, limited, signed)
}

/// Bir blok boyunca değişmeyen paketli süzgeç sabitleri. dav1d gibi blok
/// başına bir kez kurulur; 8×8'in dört dörtlüğü aynı yazmaçları kullanır
/// (dörtlük başına `ilog2`, yayım ve tablo yüklemesi yok).
#[derive(Clone, Copy)]
struct PackedSabit {
    center: __m512i,
    taps: [__m512i; 3],
    pri_strength: __m512i,
    pri_shift: __m512i,
    pri_weights: __m512i,
    sec_strength: __m512i,
    sec_shift: __m512i,
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni,gfni,avx512bitalg")]
#[inline]
fn packed_sabit(params: CdefFilterParams) -> PackedSabit {
    let taps = &PACKED_TAPS[usize::from(params.dir & 7)];
    let shift = |strength: u8| {
        if strength == 0 {
            return _mm512_setzero_si512();
        }
        // `damping + lzcnt(güç) - 30`; paketli yolda 0..=7 aralığındadır (maske
        // yalnız sınır denetimini kaldırır).
        let i = (u32::from(params.damping) + u32::from(strength).leading_zeros() - 30) as usize;
        _mm512_set1_epi64(PACKED_SHIFTS[i & 7])
    };
    let pri = params.pri_strength;
    let k0 = 4 - (pri & 1);
    let k1 = (k0 & 3) | 2;
    PackedSabit {
        center: load_u8x64(&PACKED_CENTERS),
        taps: [
            load_u8x64(&taps[0]),
            load_u8x64(&taps[1]),
            load_u8x64(&taps[2]),
        ],
        pri_strength: _mm512_set1_epi8(pri as i8),
        pri_shift: shift(pri),
        pri_weights: _mm512_set1_epi32(i32::from_le_bytes([k0, k0, k1, k1])),
        sec_strength: _mm512_set1_epi8(params.sec_strength as i8),
        sec_shift: shift(params.sec_strength),
    }
}

/// Bir 4×4 dörtlüğün 16 pikseli: sonuç her `i32` şeridinin alt baytında
/// (üst baytlar sıfır). `PRI`/`SEC` blok başına bir kez seçilir.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni,gfni,avx512bitalg")]
#[inline]
fn packed_dortluk<const PRI: bool, const SEC: bool, const K: bool>(
    block: __m512i,
    k: &PackedSabit,
    maske: u64,
) -> __m512i {
    let center = _mm512_permutexvar_epi8(k.center, block);
    // `K`: eksik kenar bölgesine düşen komşular merkez pikseli alır.
    let komsu = |idx: __m512i| {
        if K {
            let gecerli = _mm512_bitshuffle_epi64_mask(_mm512_set1_epi64(maske as i64), idx);
            _mm512_mask_permutexvar_epi8(center, gecerli, idx, block)
        } else {
            _mm512_permutexvar_epi8(idx, block)
        }
    };
    let mut lo = center;
    let mut hi = center;
    let mut sum = _mm512_setzero_si512();
    if PRI {
        let p = komsu(k.taps[0]);
        sum = packed_signed_taps(p, center, k.pri_strength, k.pri_shift, k.pri_weights, sum);
        lo = _mm512_min_epu8(lo, p);
        hi = _mm512_max_epu8(hi, p);
    }
    if SEC {
        let p0 = komsu(k.taps[1]);
        let p1 = komsu(k.taps[2]);
        sum = packed_signed_taps(
            p0,
            center,
            k.sec_strength,
            k.sec_shift,
            _mm512_set1_epi8(2),
            sum,
        );
        sum = packed_signed_taps(
            p1,
            center,
            k.sec_strength,
            k.sec_shift,
            _mm512_set1_epi8(1),
            sum,
        );
        lo = _mm512_min_epu8(lo, _mm512_min_epu8(p0, p1));
        hi = _mm512_max_epu8(hi, _mm512_max_epu8(p0, p1));
    }
    // `(sum + 8 - (sum < 0)) >> 4` ve ardından merkez pikseli ekle.
    let rounding = _mm512_add_epi32(_mm512_srai_epi32::<31>(sum), _mm512_set1_epi32(8));
    let mask = _mm512_set1_epi32(255);
    let result = _mm512_add_epi32(
        _mm512_srai_epi32::<4>(_mm512_add_epi32(sum, rounding)),
        _mm512_and_si512(center, mask),
    );
    if PRI && SEC {
        // Dört komşu baytının en küçük ve en büyük değerini alt bayta indir.
        let lo = _mm512_min_epu8(lo, _mm512_srli_epi32::<16>(lo));
        let lo = _mm512_min_epu8(lo, _mm512_srli_epi32::<8>(lo));
        let hi = _mm512_max_epu8(hi, _mm512_srli_epi32::<16>(hi));
        let hi = _mm512_max_epu8(hi, _mm512_srli_epi32::<8>(hi));
        _mm512_min_epi32(
            _mm512_max_epi32(result, _mm512_and_si512(lo, mask)),
            _mm512_and_si512(hi, mask),
        )
    } else {
        result
    }
}

// Gövde satırları x=0'dan başlar. Sol komşuları ikinci yazmaçtan ekleriz.
// Üst ve alt kenar satırları zaten x=-2'den başlar.
const fn packed_insert_left4() -> [u8; 64] {
    let mut perm = [0u8; 64];
    let mut i = 0;
    while i < 64 {
        let y = i / 8;
        let x = i % 8;
        perm[i] = if y >= 2 && y < 6 {
            if x < 2 {
                (64 + (y - 2) * 2 + x) as u8
            } else {
                (i - 2) as u8
            }
        } else {
            i as u8
        };
        i += 1;
    }
    perm
}

const fn packed_left8<const FIRST: usize>() -> [u8; 64] {
    let mut perm = [0; 64];
    let mut lane = 0;
    while lane < 4 {
        perm[16 * lane] = (2 * (FIRST + lane)) as u8;
        perm[16 * lane + 1] = (2 * (FIRST + lane) + 1) as u8;
        lane += 1;
    }
    perm
}

static PACKED_LEFT4: [u8; 64] = packed_insert_left4();
static PACKED_LEFT8_FIRST: [u8; 64] = packed_left8::<0>();
static PACKED_LEFT8_SECOND: [u8; 64] = packed_left8::<4>();

/// Pencereleri yetmeyen (dilim sonu köşe blokları) tam kenarlı blok: sözleşme
/// denetimi, uygunsa genel `filter8_w` yolu, değilse skaler devir. Sıcak
/// çekirdeklerin yığın çerçevesini şişirmemek için satır dışıdır.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni,gfni,avx512bitalg")]
#[inline(never)]
#[cold]
fn paketli_yavas<const W: usize>(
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
    if params.pri_strength != 0 && params.sec_strength != 0 {
        filter8_w::<W, false, true>(dst, stride, left, top, bottom, params)
    } else {
        filter8_w::<W, false, false>(dst, stride, left, top, bottom, params)
    }
}

/// Paketli tam-kenar yollarının kabul ettiği en büyük satır adımı.
const STRIDE_SINIR: usize = 1 << 40;

/// 4×4, dört kenar mevcut: tek pencere denetimi, gövde okuma ve yazma aynı
/// pencereden.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni,gfni,avx512bitalg")]
fn packed_filter4_tam(
    dst: &mut [u8],
    stride: usize,
    left: &[u8],
    top: &[u8],
    bottom: &[u8],
    params: CdefFilterParams,
) {
    // Piksel adımı bu sınırın altındayken pencere aritmetiği taşamaz (taşma
    // denetimleri sabit katlanır).
    if stride > STRIDE_SINIR {
        return paketli_yavas::<4>(dst, stride, left, top, bottom, params);
    }
    let (Some(t), Some(bo)) = (
        Satirlar::<2, 8>::yeni(top, 0, stride),
        Satirlar::<2, 8>::yeni(bottom, 0, stride),
    ) else {
        return paketli_yavas::<4>(dst, stride, left, top, bottom, params);
    };
    if left.len() < 8 {
        return paketli_yavas::<4>(dst, stride, left, top, bottom, params);
    }
    let Some(mut d) = SatirlarMut::<4, 8>::yeni(dst, 0, stride) else {
        return paketli_yavas::<4>(dst, stride, left, top, bottom, params);
    };
    let q = |r: &[u8; 8]| i64::from_le_bytes(*r);
    let body = _mm512_setr_epi64(
        q(t.satir(0)),
        q(t.satir(1)),
        q(d.satir_mut::<8>(0)),
        q(d.satir_mut::<8>(1)),
        q(d.satir_mut::<8>(2)),
        q(d.satir_mut::<8>(3)),
        q(bo.satir(0)),
        q(bo.satir(1)),
    );
    let sol = le!(i64, 8, left, 0);
    let src = _mm512_permutex2var_epi8(body, load_u8x64(&PACKED_LEFT4), _mm512_set1_epi64(sol));
    let k = packed_sabit(params);
    let m = KENAR_MASKE[15];
    let r = match (params.pri_strength != 0, params.sec_strength != 0) {
        (true, true) => packed_dortluk::<true, true, false>(src, &k, m),
        (true, false) => packed_dortluk::<true, false, false>(src, &k, m),
        _ => packed_dortluk::<false, true, false>(src, &k, m),
    };
    let out = _mm512_cvtepi32_epi8(r);
    *d.satir_mut::<4>(0) = _mm_cvtsi128_si32(out).to_le_bytes();
    *d.satir_mut::<4>(1) = _mm_extract_epi32::<1>(out).to_le_bytes();
    *d.satir_mut::<4>(2) = _mm_extract_epi32::<2>(out).to_le_bytes();
    *d.satir_mut::<4>(3) = _mm_extract_epi32::<3>(out).to_le_bytes();
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni,gfni,avx512bitalg")]
fn packed_filter4<const K: bool>(
    dst: &mut [u8],
    stride: usize,
    left: &[u8],
    top: &[u8],
    bottom: &[u8],
    params: CdefFilterParams,
) {
    if !K {
        return packed_filter4_tam(dst, stride, left, top, bottom, params);
    }
    let row = |n: usize| -> i64 {
        let off = n * stride;
        i64::from(le!(u16, 2, left, 2 * n))
            | (i64::from(le!(u32, 4, dst, off)) << 16)
            | (i64::from(le!(u16, 2, dst, off + 4)) << 48)
    };
    // Eksik kenarın satırları yerine geçerli herhangi bir bellek (gövde)
    // okunur; o baytlara düşen komşular maskeyle merkez pikseli alır.
    // `K = false`: dört kenar mevcut (sabit katlanır).
    let e = if K { params.edges.bits() } else { 0b1111 };
    let dst_r: &[u8] = dst;
    let hizli = (
        Satirlar::<4, 8>::yeni(dst_r, 0, stride),
        Satirlar::<2, 8>::yeni(if e & 4 != 0 { top } else { dst_r }, 0, stride),
        Satirlar::<2, 8>::yeni(if e & 8 != 0 { bottom } else { dst_r }, 0, stride),
    );
    if K && (!matches!(hizli, (Some(_), Some(_), Some(_))) || (e & 1 != 0 && left.len() < 8)) {
        return filter8_denetimli(dst, stride, left, top, bottom, params);
    }
    let sol_ok = e & 1 == 0 || left.len() >= 8;
    let sol = if e & 1 != 0 && sol_ok {
        le!(i64, 8, left, 0)
    } else {
        0
    };
    let src = if let (Some(d), Some(t), Some(bo), true) = (hizli.0, hizli.1, hizli.2, sol_ok) {
        let q = |r: &[u8; 8]| i64::from_le_bytes(*r);
        let body = _mm512_setr_epi64(
            q(t.satir(0)),
            q(t.satir(1)),
            q(d.satir(0)),
            q(d.satir(1)),
            q(d.satir(2)),
            q(d.satir(3)),
            q(bo.satir(0)),
            q(bo.satir(1)),
        );
        _mm512_permutex2var_epi8(body, load_u8x64(&PACKED_LEFT4), _mm512_set1_epi64(sol))
    } else {
        // Yalnız `K = false`: pencereler yetmedi (dilim sonu köşe blokları);
        // sözleşmeli girişin denetimi ve skaler devri burada (soğuk yol).
        if !filter_ok(stride, dst, left, top, bottom, &params, false) {
            return filter_skaler(dst, stride, left, top, bottom, params);
        }
        _mm512_setr_epi64(
            le!(i64, 8, top, 0),
            le!(i64, 8, top, stride),
            row(0),
            row(1),
            row(2),
            row(3),
            le!(i64, 8, bottom, 0),
            le!(i64, 8, bottom, stride),
        )
    };
    let k = packed_sabit(params);
    let m = KENAR_MASKE[usize::from(e & 15)];
    let r = match (params.pri_strength != 0, params.sec_strength != 0) {
        (true, true) => packed_dortluk::<true, true, K>(src, &k, m),
        (true, false) => packed_dortluk::<true, false, K>(src, &k, m),
        _ => packed_dortluk::<false, true, K>(src, &k, m),
    };
    let out = _mm512_cvtepi32_epi8(r);
    let Some(mut d) = SatirlarMut::<4, 4>::yeni(dst, 0, stride) else {
        unreachable!("CDEF 4x4: dst sınırı girişte denetlendi")
    };
    *d.satir_mut::<4>(0) = _mm_cvtsi128_si32(out).to_le_bytes();
    *d.satir_mut::<4>(1) = _mm_extract_epi32::<1>(out).to_le_bytes();
    *d.satir_mut::<4>(2) = _mm_extract_epi32::<2>(out).to_le_bytes();
    *d.satir_mut::<4>(3) = _mm_extract_epi32::<3>(out).to_le_bytes();
}

// 16 bayt aralıklı sekiz satırdan bir 4×4 bölgenin 8×8 komşuluğunu seçer.
const fn packed_quadrant<const X: usize>() -> [u8; 64] {
    let mut indices = [0u8; 64];
    let mut i = 0;
    while i < 64 {
        indices[i] = (16 * (i / 8) + X + i % 8) as u8;
        i += 1;
    }
    indices
}

static PACKED_QUAD_LEFT: [u8; 64] = packed_quadrant::<0>();
static PACKED_QUAD_RIGHT: [u8; 64] = packed_quadrant::<4>();

/// 8×8 giriş: sekiz gövde satırı (16 bayt) ile üst/alt kenar satırlarından
/// (12 bayt) dört yazmaçlık paketi kurar.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni,gfni,avx512bitalg")]
#[inline]
fn paket8_kur(
    d: &mut SatirlarMut<'_, 8, 16>,
    kenar: [&[u8; 12]; 4],
    left: &[u8; 16],
    sol_var: bool,
) -> (__m512i, __m512i, __m512i) {
    let edge = z4(
        kenar12(kenar[0]),
        kenar12(kenar[1]),
        kenar12(kenar[2]),
        kenar12(kenar[3]),
    );
    let left = if sol_var {
        _mm512_castsi128_si512(load_u8x16(left))
    } else {
        _mm512_setzero_si512()
    };
    let mut body = |first: usize, perm: &[u8; 64]| {
        let mut row = |y: usize| load_u8x16(d.satir_mut::<16>(y));
        let raw = z4(row(first), row(first + 1), row(first + 2), row(first + 3));
        let prefix = _mm512_maskz_permutexvar_epi8(0x0003_0003_0003_0003, load_u8x64(perm), left);
        _mm512_or_si512(_mm512_bslli_epi128::<2>(raw), prefix)
    };
    let ab = body(0, &PACKED_LEFT8_FIRST);
    let cd = body(4, &PACKED_LEFT8_SECOND);
    (
        _mm512_shuffle_i32x4::<0b01000100>(edge, ab),
        _mm512_shuffle_i32x4::<0b01001110>(ab, cd),
        _mm512_shuffle_i32x4::<0b11101110>(cd, edge),
    )
}

/// 8×8, dört kenar mevcut: tek pencere denetimi, gövde okuma ve yazma aynı
/// pencereden.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni,gfni,avx512bitalg")]
fn packed_filter8_tam(
    dst: &mut [u8],
    stride: usize,
    left: &[u8],
    top: &[u8],
    bottom: &[u8],
    params: CdefFilterParams,
) {
    if stride > STRIDE_SINIR {
        return paketli_yavas::<8>(dst, stride, left, top, bottom, params);
    }
    let (Some(t), Some(bo)) = (
        Satirlar::<2, 12>::yeni(top, 0, stride),
        Satirlar::<2, 12>::yeni(bottom, 0, stride),
    ) else {
        return paketli_yavas::<8>(dst, stride, left, top, bottom, params);
    };
    let Some(sol) = left.first_chunk::<16>() else {
        return paketli_yavas::<8>(dst, stride, left, top, bottom, params);
    };
    let Some(mut d) = SatirlarMut::<8, 16>::yeni(dst, 0, stride) else {
        return paketli_yavas::<8>(dst, stride, left, top, bottom, params);
    };
    let (a, b, c) = paket8_kur(
        &mut d,
        [t.satir(0), t.satir(1), bo.satir(0), bo.satir(1)],
        sol,
        true,
    );
    let k = packed_sabit(params);
    match (params.pri_strength != 0, params.sec_strength != 0) {
        (true, true) => packed_filter8_yaz::<true, true, false, 16>(&mut d, a, b, c, &k, 0b1111),
        (true, false) => packed_filter8_yaz::<true, false, false, 16>(&mut d, a, b, c, &k, 0b1111),
        _ => packed_filter8_yaz::<false, true, false, 16>(&mut d, a, b, c, &k, 0b1111),
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni,gfni,avx512bitalg")]
fn packed_filter8<const K: bool>(
    dst: &mut [u8],
    stride: usize,
    left: &[u8],
    top: &[u8],
    bottom: &[u8],
    params: CdefFilterParams,
) {
    if !K {
        return packed_filter8_tam(dst, stride, left, top, bottom, params);
    }
    // `K = true`: eksik kenarın satırları sıfır satırla yer değiştirir; o
    // baytlara düşen komşular maskeyle merkez pikseli alır.
    let e = params.edges.bits();
    static SIFIR: [u8; 12] = [0; 12];
    let t = if e & 4 != 0 {
        Satirlar::<2, 12>::yeni(top, 0, stride)
    } else {
        None
    };
    let bo = if e & 8 != 0 {
        Satirlar::<2, 12>::yeni(bottom, 0, stride)
    } else {
        None
    };
    if (e & 4 != 0 && t.is_none()) || (e & 8 != 0 && bo.is_none()) {
        return filter8_denetimli(dst, stride, left, top, bottom, params);
    }
    let sol = left.first_chunk::<16>();
    if e & 1 != 0 && sol.is_none() {
        return filter8_denetimli(dst, stride, left, top, bottom, params);
    }
    let Some(mut d) = SatirlarMut::<8, 16>::yeni(dst, 0, stride) else {
        return filter8_denetimli(dst, stride, left, top, bottom, params);
    };
    let (t0, t1) = t.map_or((&SIFIR, &SIFIR), |t| (t.satir(0), t.satir(1)));
    let (b0, b1) = bo.map_or((&SIFIR, &SIFIR), |b| (b.satir(0), b.satir(1)));
    let (a, b, c) = paket8_kur(
        &mut d,
        [t0, t1, b0, b1],
        sol.unwrap_or(&[0; 16]),
        e & 1 != 0,
    );
    let k = packed_sabit(params);
    match (params.pri_strength != 0, params.sec_strength != 0) {
        (true, true) => packed_filter8_yaz::<true, true, true, 16>(&mut d, a, b, c, &k, e),
        (true, false) => packed_filter8_yaz::<true, false, true, 16>(&mut d, a, b, c, &k, e),
        _ => packed_filter8_yaz::<false, true, true, 16>(&mut d, a, b, c, &k, e),
    }
}

// İki dörtlüğün (sol, sağ) `i32` şerit sonuçlarından dört 8 piksellik satır:
// bayt `8y + x` = satır `y`, sütun `x` (alt 32 bayt).
const fn packed_birlestir() -> [u8; 64] {
    let mut perm = [0u8; 64];
    let mut i = 0;
    while i < 32 {
        let y = i / 8;
        let x = i % 8;
        perm[i] = if x < 4 {
            (4 * (4 * y + x)) as u8
        } else {
            (64 + 4 * (4 * y + x - 4)) as u8
        };
        i += 1;
    }
    perm
}

static PACKED_BIRLESTIR: [u8; 64] = packed_birlestir();

/// 8×8 bloğun dört dörtlüğünü aynı sabitlerle süzer ve yazar. Dört bağımsız
/// zincir iç içe yürür (dav1d `cdef_filter_8x8`); bütün girişler yazmaçta
/// olduğundan yazım sırası komşuları etkilemez.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni,gfni,avx512bitalg")]
#[inline]
#[allow(clippy::too_many_arguments)]
fn packed_filter8_yaz<const PRI: bool, const SEC: bool, const K: bool, const W: usize>(
    d: &mut SatirlarMut<'_, 8, W>,
    a: __m512i,
    b: __m512i,
    c: __m512i,
    k: &PackedSabit,
    e: u8,
) {
    const { assert!(W >= 8) };
    let left_idx = load_u8x64(&PACKED_QUAD_LEFT);
    let right_idx = load_u8x64(&PACKED_QUAD_RIGHT);
    // Dörtlüklerin blok içine bakan kenarları her zaman vardır (dav1d
    // `.mask_edges`: sol-üst alt+sağ, sağ-üst alt+sol, sol-alt üst+sağ,
    // sağ-alt üst+sol).
    let m = |ek: u8| KENAR_MASKE[usize::from((e | ek) & 15)];
    let tl = packed_dortluk::<PRI, SEC, K>(_mm512_permutex2var_epi8(a, left_idx, b), k, m(0xA));
    let tr = packed_dortluk::<PRI, SEC, K>(_mm512_permutex2var_epi8(a, right_idx, b), k, m(0x9));
    let bl = packed_dortluk::<PRI, SEC, K>(_mm512_permutex2var_epi8(b, left_idx, c), k, m(0x6));
    let br = packed_dortluk::<PRI, SEC, K>(_mm512_permutex2var_epi8(b, right_idx, c), k, m(0x5));
    let birlestir = load_u8x64(&PACKED_BIRLESTIR);
    let ust = _mm512_castsi512_si256(_mm512_permutex2var_epi8(tl, birlestir, tr));
    let alt = _mm512_castsi512_si256(_mm512_permutex2var_epi8(bl, birlestir, br));
    for (half, v) in [ust, alt].into_iter().enumerate() {
        let row = half * 4;
        let first = _mm256_castsi256_si128(v);
        let second = _mm256_extracti128_si256::<1>(v);
        *d.satir_mut::<8>(row) = _mm_cvtsi128_si64(first).to_le_bytes();
        *d.satir_mut::<8>(row + 1) = _mm_cvtsi128_si64(_mm_srli_si128::<8>(first)).to_le_bytes();
        *d.satir_mut::<8>(row + 2) = _mm_cvtsi128_si64(second).to_le_bytes();
        *d.satir_mut::<8>(row + 3) = _mm_cvtsi128_si64(_mm_srli_si128::<8>(second)).to_le_bytes();
    }
}

// ---------------------------------------------------------------------------
// 16 bpc
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// 16 bpc 4×4: iki yazmaçlık komşuluk tablosu (dav1d `cdef_filter_4x4_16bpc`)
// ---------------------------------------------------------------------------
//
// 8 satır × 8 sütun kelime (sütun −2..5): satır 0-1 üst, 2-5 gövde (sol iki
// sütun `left`ten), 6-7 alt. Piksel `(y, x)` kelime `(y + 2) * 8 + x + 2`'dir.
// Her `i32` şeridi bir pikselin `k = 0` ve `k = 1` komşusunu taşır; tek
// `vpermi2w` ikisini toplar, `vpdpwssds` iki tap katsayısını birlikte uygular.
// Eksik kenar pikselleri −16384'tür: farkı büyük olduğundan katkısı 0 olur,
// işaretsiz en küçükte ve işaretli en büyükte de seçilmez (dav1d düzeni).

/// Yön `d`'nin (`DIR_AB` sırası) iki tap ofseti, `i32` şeridinde iki kelime.
const fn paket16_yon() -> [i32; 12] {
    let mut t = [0i32; 12];
    let mut d = 0;
    while d < 12 {
        let (a0, b0) = DIR_AB[d][0];
        let (a1, b1) = DIR_AB[d][1];
        let o0 = (a0 * 8 + b0) as i16 as u16 as i32;
        let o1 = (a1 * 8 + b1) as i16 as u16 as i32;
        t[d] = o0 | (o1 << 16);
        d += 1;
    }
    t
}

static PAKET16_YON: [i32; 12] = paket16_yon();

/// Şerit `i` = piksel `(i / 4, i % 4)`: iki kelimesi de merkez indeksidir.
const fn paket16_merkez() -> [i32; 16] {
    let mut t = [0i32; 16];
    let mut i = 0;
    while i < 16 {
        let c = ((i / 4 + 2) * 8 + i % 4 + 2) as i32;
        t[i] = c | (c << 16);
        i += 1;
    }
    t
}

static PAKET16_MERKEZ: [i32; 16] = paket16_merkez();

/// Bir yön çiftinin (`+off`, `−off`) kısıtlı farklarını `sum`'a ekler;
/// `MINMAX` iken komşuları en küçük/en büyüğe katar.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
#[inline]
#[allow(clippy::too_many_arguments)]
fn paket16_cift<const MINMAX: bool>(
    lo: __m512i,
    hi: __m512i,
    merkez: __m512i,
    px: __m512i,
    yon: i32,
    esik: __m512i,
    kayma: __m128i,
    taps: __m512i,
    sum: __m512i,
    mn: &mut __m512i,
    mx: &mut __m512i,
) -> __m512i {
    let off = _mm512_set1_epi32(yon);
    let mut sum = sum;
    for idx in [_mm512_add_epi16(merkez, off), _mm512_sub_epi16(merkez, off)] {
        let p = _mm512_permutex2var_epi16(lo, idx, hi);
        let ad = _mm512_abs_epi16(_mm512_sub_epi16(p, px));
        let t = _mm512_subs_epu16(esik, _mm512_srl_epi16(ad, kayma));
        let c = _mm512_min_epi16(ad, t);
        let c = _mm512_mask_sub_epi16(c, _mm512_cmpgt_epi16_mask(px, p), _mm512_setzero_si512(), c);
        sum = _mm512_dpwssds_epi32(sum, c, taps);
        if MINMAX {
            *mn = _mm512_min_epu16(*mn, p);
            *mx = _mm512_max_epi16(*mx, p);
        }
    }
    sum
}

/// Bir 16 bpc bloğun bütün dörtlüklerinde ortak sabitler.
#[derive(Clone, Copy)]
struct Paket16Sabit {
    merkez: __m512i,
    kelime: __m512i,
    pri_taps: __m512i,
    pri_esik: __m512i,
    pri_kayma: __m128i,
    sec_taps: __m512i,
    sec_esik: __m512i,
    sec_kayma: __m128i,
    pri: bool,
    sec: bool,
    dir: usize,
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
#[inline]
fn paket16_sabit(params: CdefFilterParams) -> Paket16Sabit {
    let pri = i32::from(params.pri_strength);
    let sec = i32::from(params.sec_strength);
    let kayma = |strength: i32| {
        if strength == 0 {
            return _mm_setzero_si128();
        }
        _mm_cvtsi32_si128((i32::from(params.damping) - ilog2(strength)).clamp(0, 31))
    };
    let k0 = 4 - ((pri >> params.bit_depth.min_8()) & 1);
    let k1 = (k0 & 3) | 2;
    Paket16Sabit {
        merkez: load_i32x16(&PAKET16_MERKEZ),
        kelime: _mm512_set1_epi32(0xffff),
        pri_taps: _mm512_set1_epi32(k0 | (k1 << 16)),
        pri_esik: _mm512_set1_epi16(pri as i16),
        pri_kayma: kayma(pri),
        sec_taps: _mm512_set1_epi32(2 | (1 << 16)),
        sec_esik: _mm512_set1_epi16(sec as i16),
        sec_kayma: kayma(sec),
        pri: pri != 0,
        sec: sec != 0,
        dir: usize::from(params.dir & 7),
    }
}

/// Dörtlük sonucu: `px + ((8 + sum - (sum < 0)) >> 4)`; ikisi de güçlüyken (`MINMAX`) komşu
/// aralığına kırpılır.
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
#[inline]
fn paket16_bitir<const MINMAX: bool>(
    px: __m512i,
    sum: __m512i,
    mn: __m512i,
    mx: __m512i,
    k: &Paket16Sabit,
) -> __m256i {
    let yuvarla = _mm512_add_epi32(_mm512_srai_epi32::<31>(sum), _mm512_set1_epi32(8));
    let mut r = _mm512_add_epi32(
        _mm512_srai_epi32::<4>(_mm512_add_epi32(sum, yuvarla)),
        _mm512_and_si512(px, k.kelime),
    );
    if MINMAX {
        let mn = _mm512_min_epu16(mn, _mm512_srli_epi32::<16>(mn));
        let mx = _mm512_and_si512(_mm512_max_epi16(mx, _mm512_srli_epi32::<16>(mx)), k.kelime);
        r = _mm512_min_epi32(_mm512_max_epi32(r, _mm512_and_si512(mn, k.kelime)), mx);
    }
    _mm512_cvtepi32_epi16(r)
}

/// Bir 4×4 dörtlüğün 16 pikseli (`lo`, `hi` komşuluk tablosu): satır `y`
/// kelimeleri `4y .. 4y + 4`.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
#[inline]
fn paket16_dortluk<const MINMAX: bool>(lo: __m512i, hi: __m512i, k: &Paket16Sabit) -> __m256i {
    let px = _mm512_permutex2var_epi16(lo, k.merkez, hi);
    let mut mn = px;
    let mut mx = px;
    let mut sum = _mm512_setzero_si512();
    if k.pri {
        sum = paket16_cift::<MINMAX>(
            lo,
            hi,
            k.merkez,
            px,
            PAKET16_YON[k.dir + 2],
            k.pri_esik,
            k.pri_kayma,
            k.pri_taps,
            sum,
            &mut mn,
            &mut mx,
        );
    }
    if k.sec {
        for d in [k.dir + 4, k.dir] {
            sum = paket16_cift::<MINMAX>(
                lo,
                hi,
                k.merkez,
                px,
                PAKET16_YON[d],
                k.sec_esik,
                k.sec_kayma,
                k.sec_taps,
                sum,
                &mut mn,
                &mut mx,
            );
        }
    }
    paket16_bitir::<MINMAX>(px, sum, mn, mx, k)
}

// ---------------------------------------------------------------------------
// 16 bpc süper blok döngüsünün tam kenarlı çekirdeği (`cdef::sb16_govdesi`)
// ---------------------------------------------------------------------------

/// Döngünün blok sabitleri; yön çağrıda ayrıca verilir (`Paket16Sabit::dir` kullanılmaz).
type Kat16 = Paket16Sabit;

#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
#[inline]
fn kat16_kur(params: CdefFilterParams) -> Kat16 {
    paket16_sabit(params)
}

/// Dört gövde satırının sol iki sütununa (`dword` 0) `left`'in dört `dword`'ünü koyan indeks;
/// satır sırası `[2, 3, 0, 1]` ([`suz16_tam`]).
static SOL_YERLES: [i32; 16] = [18, 1, 2, 3, 19, 5, 6, 7, 16, 9, 10, 11, 17, 13, 14, 15];

/// Tam kenarlı 4×4 dörtlük: [`paket16_dortluk`]'un güçleri derleme zamanında belli biçimi.
/// `idx`: üç yön çiftinin (birincil, iki ikincil) `+off` / `−off` komşu indeksleri; 8×8'in dört
/// dörtlüğünde ortaktır.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
#[inline]
fn dortluk_tam<const PRI: bool, const SEC: bool>(
    lo: __m512i,
    hi: __m512i,
    idx: &[__m512i; 6],
    k: &Kat16,
) -> __m256i {
    let px = _mm512_permutex2var_epi16(lo, k.merkez, hi);
    let (mut mn, mut mx) = (px, px);
    let mut sum = _mm512_setzero_si512();
    // Taplar makroyla açılır: altı adımlık döngüyü derleyici açmıyor, indeksleri belleğe
    // yazıp geri okuyordu.
    macro_rules! tap {
        ($i:literal, $esik:ident, $kayma:ident, $taps:ident) => {{
            let p = _mm512_permutex2var_epi16(lo, idx[$i], hi);
            let ad = _mm512_abs_epi16(_mm512_sub_epi16(p, px));
            let t = _mm512_subs_epu16(k.$esik, _mm512_srl_epi16(ad, k.$kayma));
            let c = _mm512_min_epi16(ad, t);
            let eksi = _mm512_cmpgt_epi16_mask(px, p);
            let c = _mm512_mask_sub_epi16(c, eksi, _mm512_setzero_si512(), c);
            sum = _mm512_dpwssds_epi32(sum, c, k.$taps);
            if PRI && SEC {
                mn = _mm512_min_epu16(mn, p);
                mx = _mm512_max_epi16(mx, p);
            }
        }};
    }
    if PRI {
        tap!(0, pri_esik, pri_kayma, pri_taps);
        tap!(1, pri_esik, pri_kayma, pri_taps);
    }
    if SEC {
        tap!(2, sec_esik, sec_kayma, sec_taps);
        tap!(3, sec_esik, sec_kayma, sec_taps);
        tap!(4, sec_esik, sec_kayma, sec_taps);
        tap!(5, sec_esik, sec_kayma, sec_taps);
    }
    if PRI && SEC {
        paket16_bitir::<true>(px, sum, mn, mx, k)
    } else {
        paket16_bitir::<false>(px, sum, mn, mx, k)
    }
}

/// Tam kenarlı 16 bpc blok (`W = 8`: 8×8, `W = 4`: 4×4). `dst`, `top` ve `bottom` sütun −2'den
/// başlar; `left` bloğun solundaki iki sütunun süzme öncesi yedeğidir. Komşuluk tabloları
/// [`paket16_govde_suz`] ile aynıdır (`A = [üst, 0-1]`, `B = [2-5]`, `C = [6-7, alt]`; 4×4'te
/// `B = [2-3, alt]`). Gövde satırları `[2, 3, 0, 1]` sırasında yüklenir: üst ve alt satırlar
/// yerlerine tek `vinserti32x4` ile girer.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
#[inline]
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
    let dir = dir & 7;
    let cift = |d: usize| {
        let off = _mm512_set1_epi32(PAKET16_YON[d]);
        (
            _mm512_add_epi16(k.merkez, off),
            _mm512_sub_epi16(k.merkez, off),
        )
    };
    let ((p0, p1), (s0, s1), (s2, s3)) = (cift(dir + 2), cift(dir + 4), cift(dir));
    let idx = [p0, p1, s0, s1, s2, s3];
    let yerles = load_i32x16(&SOL_YERLES);
    macro_rules! satir {
        ($s:expr, $o:expr) => {
            load_u8x16(chunk::<u8, 16>($s, $o))
        };
    }
    // `y .. y + 4` satırlarının `sut` baytından başlayan 16 baytı, `[2, 3, 0, 1]` sırasında.
    macro_rules! dort {
        ($y:expr, $sut:expr) => {{
            let o = |r: usize| ($y + r) * stride + $sut;
            z4(
                satir!(dst, o(2)),
                satir!(dst, o(3)),
                satir!(dst, o(0)),
                satir!(dst, o(1)),
            )
        }};
    }
    macro_rules! sol {
        ($v:expr, $o:expr) => {
            _mm512_permutex2var_epi32($v, yerles, _mm512_castsi128_si512(satir!(left, $o)))
        };
    }
    macro_rules! ustle {
        ($v:expr, $sut:expr) => {
            _mm512_inserti32x4::<1>(
                _mm512_inserti32x4::<0>($v, satir!(top, $sut)),
                satir!(top, stride + $sut),
            )
        };
    }
    macro_rules! altla {
        ($v:expr, $sut:expr) => {
            _mm512_inserti32x4::<3>(
                _mm512_inserti32x4::<2>($v, satir!(bottom, $sut)),
                satir!(bottom, stride + $sut),
            )
        };
    }
    if W == 4 {
        let g = sol!(dort!(0, 0), 0);
        let r = dortluk_tam::<PRI, SEC>(ustle!(g, 0), altla!(g, 0), &idx, k);
        let (a, b) = (_mm256_castsi256_si128(r), _mm256_extracti128_si256::<1>(r));
        for (y, v) in [a, _mm_srli_si128::<8>(a), b, _mm_srli_si128::<8>(b)]
            .into_iter()
            .enumerate()
        {
            *chunk_mut::<u8, 8>(dst, y * stride + 4) = _mm_cvtsi128_si64(v).to_le_bytes();
        }
    } else {
        let (l0, l1) = (sol!(dort!(0, 0), 0), sol!(dort!(4, 0), 16));
        let (r0, r1) = (dort!(0, 8), dort!(4, 8));
        // `[2, 3 | 4, 5]`.
        let (lb, rb) = (
            _mm512_shuffle_i32x4::<0b11_10_01_00>(l0, l1),
            _mm512_shuffle_i32x4::<0b11_10_01_00>(r0, r1),
        );
        let (la, ra) = (ustle!(l0, 0), ustle!(r0, 8));
        let (lc, rc) = (altla!(l1, 0), altla!(r1, 8));
        let ust = (
            dortluk_tam::<PRI, SEC>(la, lb, &idx, k),
            dortluk_tam::<PRI, SEC>(ra, rb, &idx, k),
        );
        let alt = (
            dortluk_tam::<PRI, SEC>(lb, lc, &idx, k),
            dortluk_tam::<PRI, SEC>(rb, rc, &idx, k),
        );
        for (y0, (sl, sg)) in [(0usize, ust), (4, alt)] {
            let (c, t) = (_mm256_unpacklo_epi64(sl, sg), _mm256_unpackhi_epi64(sl, sg));
            let v = [
                _mm256_castsi256_si128(c),
                _mm256_castsi256_si128(t),
                _mm256_extracti128_si256::<1>(c),
                _mm256_extracti128_si256::<1>(t),
            ];
            for (j, v) in v.into_iter().enumerate() {
                store_u8x16(chunk_mut::<u8, 16>(dst, (y0 + j) * stride + 4), v);
            }
        }
    }
}

/// [`suz16_tam`]'ın güce göre seçimi (ikisi de sıfırsa süzgeç etkisizdir).
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
#[inline]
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

sb16_govdesi!("avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni");

/// 16 bpc kenar satırının sütun `−2 + 2s .. 6 + 2s` kelimeleri (`s` = 0 sol,
/// 4 bayt kaydırmalı sağ yarı için `o + 8`); kenar yoksa −16384.
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
#[inline]
fn paket16_kenar(s: &[u8], o: usize, var: bool) -> __m128i {
    if var {
        load_u8x16(chunk::<u8, 16>(s, o))
    } else {
        _mm_set1_epi16(-16384)
    }
}

/// 16 bpc gövde satırı `y`: `[L(2y) L(2y+1) d0 .. d5]`. Son satırda yalnız
/// `12` bayt güvencelidir (`filter_ok`, `w = 4`).
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
#[inline]
fn paket16_govde(dst: &[u8], o: usize, left: &[u8], y: usize, has_left: bool) -> __m128i {
    let d = if dst.len() >= o + 16 {
        load_u8x16(chunk::<u8, 16>(dst, o))
    } else {
        _mm_insert_epi32::<2>(
            _mm_cvtsi64_si128(le!(i64, 8, dst, o)),
            le!(i32, 4, dst, o + 8),
        )
    };
    let l = if has_left {
        le!(i32, 4, left, 4 * y)
    } else {
        0
    };
    _mm_or_si128(_mm_slli_si128::<4>(d), _mm_cvtsi32_si128(l))
}

/// Dörtlük çıktısını (`4 × 4` kelime) `y0` satırından başlayarak yazar.
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
#[inline]
fn paket16_yaz4(dst: &mut [u8], stride: usize, y0: usize, out: __m256i) {
    let a = _mm256_castsi256_si128(out);
    let b = _mm256_extracti128_si256::<1>(out);
    *chunk_mut::<u8, 8>(dst, y0 * stride) = _mm_cvtsi128_si64(a).to_le_bytes();
    *chunk_mut::<u8, 8>(dst, (y0 + 1) * stride) =
        _mm_cvtsi128_si64(_mm_srli_si128::<8>(a)).to_le_bytes();
    *chunk_mut::<u8, 8>(dst, (y0 + 2) * stride) = _mm_cvtsi128_si64(b).to_le_bytes();
    *chunk_mut::<u8, 8>(dst, (y0 + 3) * stride) =
        _mm_cvtsi128_si64(_mm_srli_si128::<8>(b)).to_le_bytes();
}

/// 16 bpc CDEF (AVX-512, bütün kenar durumları ve üç blok boyutu) — dav1d
/// `cdef_filter_block_c` ile bit-exact. Satır grupları `A = [üst, 0-1]`,
/// `B = [2-5]`, `C = [6-7, alt]` (4×4'te `B = [2-3, alt]`); üst dörtlükler
/// `(A, B)`, alt dörtlükler `(B, C)` tablosunu kullanır. 8×8'de sağ dörtlükler
/// sütun `2 .. 9` tablosuyla aynı biçimde kurulur. Bütün girişler çıktı
/// yazılmadan önce yazmaçlara alınır.
/// Blok boyutu derleme zamanında (`B`: 0 = 4×4, 1 = 4×8, 2 = 8×8) seçilmiş
/// gövde: küçük blok büyüğün kurulumunu ve dallarını taşımaz.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
#[inline(never)]
fn paket16_boyut<const B: u8>(
    dst: &mut [u8],
    stride: usize,
    left: &[u8],
    top: &[u8],
    bottom: &[u8],
    params: CdefFilterParams,
) {
    if params.pri_strength == 0 && params.sec_strength == 0 {
        return;
    }
    let k = paket16_sabit(params);
    if k.pri && k.sec {
        paket16_govde_suz::<B, true>(dst, stride, left, top, bottom, params, &k);
    } else {
        paket16_govde_suz::<B, false>(dst, stride, left, top, bottom, params, &k);
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
#[inline]
fn paket16_govde_suz<const B: u8, const MINMAX: bool>(
    dst: &mut [u8],
    stride: usize,
    left: &[u8],
    top: &[u8],
    bottom: &[u8],
    params: CdefFilterParams,
    k: &Paket16Sabit,
) {
    let e = params.edges;
    let has_top = e.contains(CdefEdgeFlags::HAVE_TOP);
    let has_bottom = e.contains(CdefEdgeFlags::HAVE_BOTTOM);
    let has_left = e.contains(CdefEdgeFlags::HAVE_LEFT);
    let has_right = e.contains(CdefEdgeFlags::HAVE_RIGHT);
    let cok_buyuk = _mm512_set1_epi16(-16384);
    // Hızlı yol (4×4 ve 8×8): bütün satır erişimleri tek pencere denetimiyle
    // (satır başına dilim denetimi ve kısa son satır dalı yok). Pencereler
    // yetmezse (dilim sonu köşe blokları) aşağıdaki denetimli yol çalışır.
    if B != 1 {
        let sol_m = if has_left { 0u16 } else { 0x1111 };
        let sag_m = if has_right { 0u16 } else { 0x8888 };
        if stride <= STRIDE_SINIR {
            if B == 0 {
                if let Some(mut d) = SatirlarMut::<4, 16>::yeni(dst, 0, stride) {
                    let t = if has_top {
                        Satirlar::<2, 16>::yeni(top, 0, stride)
                    } else {
                        None
                    };
                    let b = if has_bottom {
                        Satirlar::<2, 16>::yeni(bottom, 0, stride)
                    } else {
                        None
                    };
                    if (!has_top || t.is_some())
                        && (!has_bottom || b.is_some())
                        && (!has_left || left.len() >= 16)
                    {
                        let kenar = |w: &Option<Satirlar<'_, 2, 16>>, y: usize| match w {
                            Some(w) => load_u8x16(w.satir::<16>(y)),
                            None => _mm_set1_epi16(-16384),
                        };
                        let lft = |y: usize| {
                            if has_left {
                                le!(i32, 4, left, 4 * y)
                            } else {
                                0
                            }
                        };
                        let mut gv = |y: usize| {
                            let r = load_u8x16(d.satir_mut::<16>(y));
                            _mm_or_si128(_mm_slli_si128::<4>(r), _mm_cvtsi32_si128(lft(y)))
                        };
                        let (g0, g1, g2, g3) = (gv(0), gv(1), gv(2), gv(3));
                        let m = sol_m | sag_m;
                        let maskele = |v: __m512i| {
                            if m != 0 {
                                _mm512_mask_mov_epi32(v, m, cok_buyuk)
                            } else {
                                v
                            }
                        };
                        let a = maskele(z4(kenar(&t, 0), kenar(&t, 1), g0, g1));
                        let bq = maskele(z4(g2, g3, kenar(&b, 0), kenar(&b, 1)));
                        let out = paket16_dortluk::<MINMAX>(a, bq, k);
                        let (lo, hi) = (
                            _mm256_castsi256_si128(out),
                            _mm256_extracti128_si256::<1>(out),
                        );
                        *d.satir_mut::<8>(0) = _mm_cvtsi128_si64(lo).to_le_bytes();
                        *d.satir_mut::<8>(1) =
                            _mm_cvtsi128_si64(_mm_srli_si128::<8>(lo)).to_le_bytes();
                        *d.satir_mut::<8>(2) = _mm_cvtsi128_si64(hi).to_le_bytes();
                        *d.satir_mut::<8>(3) =
                            _mm_cvtsi128_si64(_mm_srli_si128::<8>(hi)).to_le_bytes();
                        return;
                    }
                }
            } else if let Some(mut d) = SatirlarMut::<8, 20>::yeni(dst, 0, stride) {
                let t = if has_top {
                    Satirlar::<2, 24>::yeni(top, 0, stride)
                } else {
                    None
                };
                let b = if has_bottom {
                    Satirlar::<2, 24>::yeni(bottom, 0, stride)
                } else {
                    None
                };
                if (!has_top || t.is_some())
                    && (!has_bottom || b.is_some())
                    && (!has_left || left.len() >= 32)
                {
                    let kenar = |w: &Option<Satirlar<'_, 2, 24>>, y: usize, o: usize| match w {
                        Some(w) => load_u8x16(chunk::<u8, 16>(w.satir::<24>(y), o)),
                        None => _mm_set1_epi16(-16384),
                    };
                    let lft = |y: usize| {
                        if has_left {
                            le!(i32, 4, left, 4 * y)
                        } else {
                            0
                        }
                    };
                    let mut sol = [_mm_setzero_si128(); 8];
                    let mut sag = [_mm_setzero_si128(); 8];
                    for y in 0..8 {
                        let r = d.satir_mut::<20>(y);
                        sol[y] = _mm_or_si128(
                            _mm_slli_si128::<4>(load_u8x16(chunk::<u8, 16>(r, 0))),
                            _mm_cvtsi32_si128(lft(y)),
                        );
                        sag[y] = load_u8x16(chunk::<u8, 16>(r, 4));
                    }
                    let maskele = |v: __m512i, m: u16| {
                        if m != 0 {
                            _mm512_mask_mov_epi32(v, m, cok_buyuk)
                        } else {
                            v
                        }
                    };
                    let al = maskele(z4(kenar(&t, 0, 0), kenar(&t, 1, 0), sol[0], sol[1]), sol_m);
                    let bl = maskele(z4(sol[2], sol[3], sol[4], sol[5]), sol_m);
                    let cl = maskele(z4(sol[6], sol[7], kenar(&b, 0, 0), kenar(&b, 1, 0)), sol_m);
                    let ar = maskele(z4(kenar(&t, 0, 8), kenar(&t, 1, 8), sag[0], sag[1]), sag_m);
                    let br = maskele(z4(sag[2], sag[3], sag[4], sag[5]), sag_m);
                    let cr = maskele(z4(sag[6], sag[7], kenar(&b, 0, 8), kenar(&b, 1, 8)), sag_m);
                    let ust_sol = paket16_dortluk::<MINMAX>(al, bl, k);
                    let ust_sag = paket16_dortluk::<MINMAX>(ar, br, k);
                    let alt_sol = paket16_dortluk::<MINMAX>(bl, cl, k);
                    let alt_sag = paket16_dortluk::<MINMAX>(br, cr, k);
                    for (y0, sl, sg) in [(0usize, ust_sol, ust_sag), (4, alt_sol, alt_sag)] {
                        let cift = _mm256_unpacklo_epi64(sl, sg);
                        let tek = _mm256_unpackhi_epi64(sl, sg);
                        store_u8x16(
                            chunk_mut::<u8, 16>(d.satir_mut::<20>(y0), 0),
                            _mm256_castsi256_si128(cift),
                        );
                        store_u8x16(
                            chunk_mut::<u8, 16>(d.satir_mut::<20>(y0 + 1), 0),
                            _mm256_castsi256_si128(tek),
                        );
                        store_u8x16(
                            chunk_mut::<u8, 16>(d.satir_mut::<20>(y0 + 2), 0),
                            _mm256_extracti128_si256::<1>(cift),
                        );
                        store_u8x16(
                            chunk_mut::<u8, 16>(d.satir_mut::<20>(y0 + 3), 0),
                            _mm256_extracti128_si256::<1>(tek),
                        );
                    }
                    return;
                }
            }
        }
    }
    let govde = |y: usize| paket16_govde(dst, y * stride, left, y, has_left);
    let ust = |o: usize| {
        (
            paket16_kenar(top, o, has_top),
            paket16_kenar(top, o + stride, has_top),
        )
    };
    let alt = |o: usize| {
        (
            paket16_kenar(bottom, o, has_bottom),
            paket16_kenar(bottom, o + stride, has_bottom),
        )
    };
    let sol_maske = if has_left { 0u16 } else { 0x1111 };
    let sag_maske = if has_right { 0u16 } else { 0x8888 };
    let maskele = |v: __m512i, m: u16| {
        if m != 0 {
            _mm512_mask_mov_epi32(v, m, cok_buyuk)
        } else {
            v
        }
    };
    let _ = params;
    match B {
        0 => {
            let (t0, t1) = ust(0);
            let (b0, b1) = alt(0);
            let m = sol_maske | sag_maske;
            let a = maskele(z4(t0, t1, govde(0), govde(1)), m);
            let b = maskele(z4(govde(2), govde(3), b0, b1), m);
            let out = paket16_dortluk::<MINMAX>(a, b, k);
            paket16_yaz4(dst, stride, 0, out);
        }
        1 => {
            let (t0, t1) = ust(0);
            let (b0, b1) = alt(0);
            let m = sol_maske | sag_maske;
            let a = maskele(z4(t0, t1, govde(0), govde(1)), m);
            let b = maskele(z4(govde(2), govde(3), govde(4), govde(5)), m);
            let c = maskele(z4(govde(6), govde(7), b0, b1), m);
            let ust_yari = paket16_dortluk::<MINMAX>(a, b, k);
            let alt_yari = paket16_dortluk::<MINMAX>(b, c, k);
            paket16_yaz4(dst, stride, 0, ust_yari);
            paket16_yaz4(dst, stride, 4, alt_yari);
        }
        _ => {
            // Sağ yarı: sütun 2 .. 9 (`dst` baytı 4, kenar satırlarında 8).
            let sag = |y: usize| load_u8x16(chunk::<u8, 16>(dst, y * stride + 4));
            let (tl0, tl1) = ust(0);
            let (tr0, tr1) = ust(8);
            let (bl0, bl1) = alt(0);
            let (br0, br1) = alt(8);
            let al = maskele(z4(tl0, tl1, govde(0), govde(1)), sol_maske);
            let bl = maskele(z4(govde(2), govde(3), govde(4), govde(5)), sol_maske);
            let cl = maskele(z4(govde(6), govde(7), bl0, bl1), sol_maske);
            let ar = maskele(z4(tr0, tr1, sag(0), sag(1)), sag_maske);
            let br = maskele(z4(sag(2), sag(3), sag(4), sag(5)), sag_maske);
            let cr = maskele(z4(sag(6), sag(7), br0, br1), sag_maske);
            let ust_sol = paket16_dortluk::<MINMAX>(al, bl, k);
            let ust_sag = paket16_dortluk::<MINMAX>(ar, br, k);
            let alt_sol = paket16_dortluk::<MINMAX>(bl, cl, k);
            let alt_sag = paket16_dortluk::<MINMAX>(br, cr, k);
            for (y0, sol, sag) in [(0, ust_sol, ust_sag), (4, alt_sol, alt_sag)] {
                // Satır `y0 + 2j` ve `y0 + 2j + 1` (j = 0, 1): iki dörtlüğün
                // 64 bitlik yarıları yan yana.
                let cift = _mm256_unpacklo_epi64(sol, sag);
                let tek = _mm256_unpackhi_epi64(sol, sag);
                let satir = [
                    _mm256_castsi256_si128(cift),
                    _mm256_castsi256_si128(tek),
                    _mm256_extracti128_si256::<1>(cift),
                    _mm256_extracti128_si256::<1>(tek),
                ];
                for (j, v) in satir.into_iter().enumerate() {
                    store_u8x16(chunk_mut::<u8, 16>(dst, (y0 + j) * stride), v);
                }
            }
        }
    }
}
