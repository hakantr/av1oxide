//! Film grain 8 bpc AVX512ICL (`vpermb`) çekirdekleri — F4-FG b (P41 — Adım 2).
//!
//! ## Kapsam (4 kayıt) ve `SLOW_GATHER` Paritesi
//!
//! `dav1d` (`src/x86/filmgrain.h:74-82`, `src/x86/filmgrain_avx512.asm`) 8 bpc
//! için yalnız uygulama yuvalarında (`fgy_32x32xn` ve
//! `fguv_32x32xn[420/422/444]`) AVX512ICL gövdesi tanımlar; `generate_grain_*`
//! yuvaları AVX2'de kalır.
//!
//! 8 bpc AVX512ICL gövdeleri ölçekleme tablosu aramasını `vpgatherdd` yerine
//! 4 × `__m512i` tablo yazmacı üzerinde `vpermi2b` + `vpermt2b`
//! (`_mm512_permutex2var_epi8`) + `vpmovb2m` + `vpblendmb` ile yaptığı için
//! `SLOW_GATHER` (`0x20`, örn. Zen 4) bayrağından **etkilenmez** ve
//! `SLOW_GATHER` açıkken de kurulur (`filmgrain.h:76`:
//! `if (BITDEPTH == 8 || !(flags & DAV1D_X86_CPU_FLAG_SLOW_GATHER))`).
//!
//! ## Sözleşme (kopyasız)
//!
//! Çekirdekler çağrı başına yerel kopya yapmaz; `src`, `dst` ve luma
//! dilimlerine doğrudan erişir ve yalnız sözleşme bölgesini okur/yazar.
//! Kısmi genişlikler (`pw = 145` → `bw = 17` / kromada `bw = 9`) ve kalan
//! satırlar [`super::mem::load_u8_kn`], [`super::mem::store_u8x32_kn`] ve
//! [`super::mem::store_u8_kn`] maskeli yardımcılarıyla ZMM'de işlenir.

#![allow(unsafe_code)]
#![allow(clippy::too_many_arguments)]
#![allow(clippy::needless_range_loop)]

use super::fg::{GRAIN_MAX, GRAIN_MIN, W};
use super::fg_ssse3::{OLCEKLEME_BOYU, uv_katsayi_sozlesmesi};
use super::mem::{
    Pencere, PencereMut, Satirlar, chunk, chunk_mut, load_i16x16, load_i16x32, load_u8_kn,
    load_u8x16, load_u8x32, load_u8x64, store_u8_kn, store_u8x16, store_u8x32, store_u8x32_kn,
};
use crate::bitstream::frame_header::FilmGrainData;
use crate::cpu::Avx512IclToken;
use crate::dsp::fg::{
    FG_BLOCK_SIZE, FgBitDepth, FguvFn, FgyFn, GrainLut, fg_skaler_devri_say, fguv_sozlesmesi,
    fgy_sozlesmesi,
};
use crate::dsp::scalar::fg as scalar;
use core::arch::x86_64::{
    __m128i, __m256i, __m512i, _MM_HINT_ET0, _MM_HINT_T0, _mm_prefetch, _mm256_add_epi16,
    _mm256_castsi128_si256, _mm256_castsi256_si128, _mm256_extracti128_si256,
    _mm256_inserti128_si256, _mm256_mask_blend_epi16, _mm256_max_epi16, _mm256_min_epi16,
    _mm256_mulhrs_epi16, _mm256_mullo_epi16, _mm256_set1_epi16, _mm256_setzero_si256,
    _mm512_add_epi16, _mm512_avg_epu8, _mm512_castsi256_si512, _mm512_castsi512_si128,
    _mm512_castsi512_si256, _mm512_extracti64x4_epi64, _mm512_inserti64x4, _mm512_maddubs_epi16,
    _mm512_mask_blend_epi8, _mm512_mask_blend_epi16, _mm512_max_epi16, _mm512_max_epu8,
    _mm512_min_epi16, _mm512_min_epu8, _mm512_movepi8_mask, _mm512_mulhrs_epi16,
    _mm512_mullo_epi16, _mm512_packus_epi16, _mm512_permutex2var_epi8, _mm512_set1_epi8,
    _mm512_set1_epi16, _mm512_set1_epi32, _mm512_setzero_si512, _mm512_shuffle_i32x4,
    _mm512_srai_epi16, _mm512_unpackhi_epi8, _mm512_unpacklo_epi8,
};
use core::arch::x86_64::{
    _mm_cvtsi32_si128, _mm512_broadcast_i32x4, _mm512_castsi128_si512, _mm512_cvtepi16_epi8,
    _mm512_inserti32x4, _mm512_mask_mov_epi8, _mm512_packs_epi16, _mm512_set_epi64,
    _mm512_set1_epi64, _mm512_shuffle_epi8, _mm512_ternarylogic_epi32,
};

/// `luma` yatay 2:1 alt-örneklemesi için çift bayt dizinleri (`[0, 2, 4, ..., 126]`).
const PB_EVEN: [u8; 64] = [
    0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30, 32, 34, 36, 38, 40, 42, 44, 46, 48,
    50, 52, 54, 56, 58, 60, 62, 64, 66, 68, 70, 72, 74, 76, 78, 80, 82, 84, 86, 88, 90, 92, 94, 96,
    98, 100, 102, 104, 106, 108, 110, 112, 114, 116, 118, 120, 122, 124, 126,
];

/// `luma` yatay 2:1 alt-örneklemesi için tek bayt dizinleri (`[1, 3, 5, ..., 127]`).
const PB_ODD: [u8; 64] = [
    1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31, 33, 35, 37, 39, 41, 43, 45, 47, 49,
    51, 53, 55, 57, 59, 61, 63, 65, 67, 69, 71, 73, 75, 77, 79, 81, 83, 85, 87, 89, 91, 93, 95, 97,
    99, 101, 103, 105, 107, 109, 111, 113, 115, 117, 119, 121, 123, 125, 127,
];

/// Döngüsüz blok satırı tohum hesabı (LLVM'in 1..=2 elemanlık döngüyü
/// vektörleştirip fonksiyon girişinde XMM prologu üretmesini önler).
#[inline(always)]
const fn satir_tohumlari(data: &FilmGrainData, row_num: usize, overlap: bool) -> [u32; 2] {
    let r0 = row_num & 0xFFFF;
    let s0 = data.seed ^ ((((r0 * 37 + 178) & 0xFF) << 8) | ((r0 * 173 + 105) & 0xFF)) as u32;
    let s1 = if overlap && row_num != 0 {
        let r1 = (row_num - 1) & 0xFFFF;
        data.seed ^ ((((r1 * 37 + 178) & 0xFF) << 8) | ((r1 * 173 + 105) & 0xFF)) as u32
    } else {
        0
    };
    [s0, s1]
}

/// Bloğun 8-bit rastgele değerinden (`0..=255`) derleme zamanında üst sınırı
/// (`<= 39`) kanıtlanabilir LUT ofseti `(offx, offy)`.
#[inline(always)]
const fn ofset512(randval: i32, sx: usize, sy: usize) -> (usize, usize) {
    let rv = (randval as u8) as usize;
    (
        3 + (2 >> sx) * (3 + (rv >> 4)),
        3 + (2 >> sy) * (3 + (rv & 0xF)),
    )
}

/// Bloğun dört LUT ofseti (`o`, `ust`, `sol`, `kose`); her bileşen `6..=39`
/// aralığında olduğu için `y < 32` ve `x < 32` erişimleri derleme zamanında
/// `73 × 82` LUT sınırları içindedir.
#[derive(Clone, Copy)]
struct Ofsetler512 {
    o: (usize, usize),
    ust: (usize, usize),
    sol: (usize, usize),
    kose: (usize, usize),
}

impl Ofsetler512 {
    #[inline(always)]
    fn yeni(offsets: &[[i32; 2]; 2], sx: usize, sy: usize) -> Self {
        Self {
            o: ofset512(offsets[0][0], sx, sy),
            ust: ofset512(offsets[0][1], sx, sy),
            sol: ofset512(offsets[1][0], sx, sy),
            kose: ofset512(offsets[1][1], sx, sy),
        }
    }
}

/// 256 baytlık ölçekleme tablosunun 4 × `__m512i` yazmaçtaki gösterimi.
#[derive(Clone, Copy)]
struct OlcekTablosu {
    s0: __m512i,
    s1: __m512i,
    s2: __m512i,
    s3: __m512i,
}

impl OlcekTablosu {
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
    #[inline]
    fn yeni(scaling: &[u8; OLCEKLEME_BOYU]) -> Self {
        Self {
            s0: load_u8x64(chunk(scaling, 0)),
            s1: load_u8x64(chunk(scaling, 64)),
            s2: load_u8x64(chunk(scaling, 128)),
            s3: load_u8x64(chunk(scaling, 192)),
        }
    }
}

/// LUT satırındaki ardışık iki `i16` örneğini tek `i32` olarak paketler.
#[inline(always)]
fn paket_i16x2(satir: &[i16; 82], x: usize) -> i32 {
    let a = chunk::<i16, 2>(satir, x);
    (a[0] as u16 as i32) | ((a[1] as u16 as i32) << 16)
}

/// 64 baytlık `idx` vektörünün ölçekleme tablosundaki karşılıklarını
/// `vpermi2b` + `vpermt2b` + `vpmovb2m` + `vpblendmb` ile çağrısız üretir.
macro_rules! olcekle64 {
    ($t:expr, $idx:expr) => {{
        let idx_v: __m512i = $idx;
        let lo = _mm512_permutex2var_epi8(($t).s0, idx_v, ($t).s1);
        let hi = _mm512_permutex2var_epi8(($t).s2, idx_v, ($t).s3);
        let k = _mm512_movepi8_mask(idx_v);
        _mm512_mask_blend_epi8(k, lo, hi)
    }};
}

/// 8 bpc tahıl değerleri `[-128, 127]` aralığındadır (`GRAIN_MIN/MAX`, dav1d
/// `entry = int8_t`); AVX-512 gürültü ekleme yolu tabloyu `i8` kopya olarak
/// kullanır: iki satır tek 32 baytlık yüklemeyle `zmm`'e girer, çarpım
/// `vpmaddubsw` ile yapılır (dav1d `filmgrain_avx512.asm`).
use crate::dsp::fg::{GrainLut8, LUT8_SATIR};

/// Soğuk (DRAM) büyük karelerde blok yürüyüşü donanım önceden getirmesini
/// atlatır (her blok 32 satır × 3 akış yeni satır ister); `ON_GETIR` bayt ilerisi
/// yazılım önceden getirmesiyle istenir. Yalnız çok geniş düzlemlerde açılır.
const ON_GETIR: usize = 256;
/// Önceden getirmenin açıldığı en küçük çekirdek genişliği (bayt).
const ON_GETIR_ESIK: usize = 2048;

/// `i16` tablosunun `i8` kopyası (satır başı 80 bayt; okunan en büyük sütun 75).
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
#[inline]
pub(super) fn lut_i8(lut: &GrainLut) -> GrainLut8 {
    const { assert!(GRAIN_MIN >= -128 && GRAIN_MAX <= 127) };
    let mut o = [[0u8; LUT8_SATIR]; 73];
    for (d, satir) in o.iter_mut().zip(lut.iter()) {
        // Sütun 0..32, 32..64 ve (örtüşmeli) 48..80 (okunan en büyük sütun 75).
        for ofs in [0usize, 32, 48] {
            let v = _mm512_cvtepi16_epi8(load_i16x32(chunk(satir, ofs)));
            store_u8x32(chunk_mut(d, ofs), v);
        }
    }
    o
}

/// `pb_even`/`interleave_hl` (dav1d): her 128 bit şeritte `[8,0,9,1,..,15,7]`.
const INTERLEAVE_HL: [u8; 16] = [8, 0, 9, 1, 10, 2, 11, 3, 12, 4, 13, 5, 14, 6, 15, 7];

/// 64 piksellik `fgy` çekirdek hesabı, tahıl `i8` (`g`: iki satır × 32 × `i8`).
macro_rules! fgy8_hesapla64 {
    ($s:expr, $g:expr, $t:expr, $ihl:expr, $carpan:expr, $vmin:expr, $vmax:expr, $z:expr) => {{
        let s_v: __m512i = $s;
        let g_v: __m512i = $g;
        let sc = olcekle64!($t, s_v);
        let scp = _mm512_shuffle_epi8(sc, $ihl);
        let gl = _mm512_unpacklo_epi8($z, g_v);
        let gh = _mm512_unpackhi_epi8(g_v, $z);
        let n_lo = _mm512_mulhrs_epi16(_mm512_maddubs_epi16(scp, gl), $carpan);
        let n_hi = _mm512_mulhrs_epi16(_mm512_maddubs_epi16(scp, gh), $carpan);
        let s_lo = _mm512_unpacklo_epi8(s_v, $z);
        let s_hi = _mm512_unpackhi_epi8(s_v, $z);
        let b = _mm512_packus_epi16(_mm512_add_epi16(s_lo, n_lo), _mm512_add_epi16(s_hi, n_hi));
        _mm512_max_epu8(_mm512_min_epu8(b, $vmax), $vmin)
    }};
}

/// 64 piksellik `fgy` çekirdek hesabı (`s`: 64 × `u8`, `g_lo`/`g_hi`: 2 × 32 × `i16`).
macro_rules! fgy_hesapla64 {
    ($s:expr, $g_lo:expr, $g_hi:expr, $t:expr, $carpan:expr, $vmin:expr, $vmax:expr, $z:expr) => {{
        let s_v: __m512i = $s;
        let sc = olcekle64!($t, s_v);
        let s_lo = _mm512_unpacklo_epi8(s_v, $z);
        let s_hi = _mm512_unpackhi_epi8(s_v, $z);
        let sc_lo = _mm512_unpacklo_epi8(sc, $z);
        let sc_hi = _mm512_unpackhi_epi8(sc, $z);
        let n_lo = _mm512_mulhrs_epi16(_mm512_mullo_epi16(sc_lo, $g_lo), $carpan);
        let n_hi = _mm512_mulhrs_epi16(_mm512_mullo_epi16(sc_hi, $g_hi), $carpan);
        let b = _mm512_packus_epi16(_mm512_add_epi16(s_lo, n_lo), _mm512_add_epi16(s_hi, n_hi));
        _mm512_max_epu8(_mm512_min_epu8(b, $vmax), $vmin)
    }};
}

/// 32 örnekli (`SX = 0`) tek LUT satırını yükler ve gerekiyorsa ilk 2 örneğini
/// sol blokla yatay harmanlar.
macro_rules! satir32_yatay_m {
    ($lut:expr, $oy:expr, $ox:expr, $sol_oy:expr, $sol_ox:expr, $xstart:expr, $w0:expr, $w1:expr, $bin24:expr, $gmin:expr, $gmax:expr) => {{
        let mut g = load_i16x32(chunk(&($lut)[$oy], $ox));
        if $xstart > 0 {
            let eski = _mm512_set1_epi32(paket_i16x2(&($lut)[$sol_oy], $sol_ox + FG_BLOCK_SIZE));
            let x = _mm512_add_epi16(_mm512_mullo_epi16(eski, $w0), _mm512_mullo_epi16(g, $w1));
            let r = _mm512_max_epi16(
                _mm512_min_epi16(_mm512_mulhrs_epi16(x, $bin24), $gmax),
                $gmin,
            );
            g = _mm512_mask_blend_epi16(0x0003, g, r);
        }
        g
    }};
}

/// 32 örnekli (`SX = 0, SY = 0`) dikey örtüşme satırını (`y < ystart`)
/// yatay + dikey harman sırasıyla üretir.
macro_rules! satir32_ust_m {
    ($lut:expr, $of:expr, $y:expr, $xstart:expr, $w0:expr, $w1:expr, $bin24:expr, $gmin:expr, $gmax:expr) => {{
        let cur = satir32_yatay_m!(
            $lut,
            ($of).o.1 + $y,
            ($of).o.0,
            ($of).sol.1 + $y,
            ($of).sol.0,
            $xstart,
            $w0,
            $w1,
            $bin24,
            $gmin,
            $gmax
        );
        let top = satir32_yatay_m!(
            $lut,
            ($of).ust.1 + $y + FG_BLOCK_SIZE,
            ($of).ust.0,
            ($of).kose.1 + $y + FG_BLOCK_SIZE,
            ($of).kose.0,
            $xstart,
            $w0,
            $w1,
            $bin24,
            $gmin,
            $gmax
        );
        let wy = W[0][$y];
        let x = _mm512_add_epi16(
            _mm512_mullo_epi16(top, _mm512_set1_epi16(wy[0] as i16)),
            _mm512_mullo_epi16(cur, _mm512_set1_epi16(wy[1] as i16)),
        );
        _mm512_max_epi16(
            _mm512_min_epi16(_mm512_mulhrs_epi16(x, $bin24), $gmax),
            $gmin,
        )
    }};
}

/// `fgy` kısmi genişlik (`bw < 32`) soğuk bloğu: sıcak döngüdeki ZMM yazmaç
/// tahsisini bozmamak için sabitlerini kendi içinde kurar.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
#[inline(never)]
fn fgy_kismi_blok(
    dst: &mut [u8],
    src: &[u8],
    stride: usize,
    data: &FilmGrainData,
    scaling: &[u8; OLCEKLEME_BOYU],
    lut: &GrainLut,
    of: &Ofsetler512,
    bx: usize,
    bw: usize,
    bh: usize,
    xstart: usize,
    ystart: usize,
) {
    assert!((1..=FG_BLOCK_SIZE).contains(&bh) && bw < FG_BLOCK_SIZE);
    let sinir = if data.clip_to_restricted_range {
        (16, 235)
    } else {
        (0, 255)
    };
    let shift = data.scaling_shift as u32;
    let carpan = _mm512_set1_epi16(1 << (15 - shift));
    let vmin = _mm512_set1_epi8(sinir.0 as i8);
    let vmax = _mm512_set1_epi8(sinir.1 as u8 as i8);
    let t = OlcekTablosu::yeni(scaling);
    let z = _mm512_setzero_si512();
    let w0 = _mm512_set1_epi32(27 | (17 << 16));
    let w1 = _mm512_set1_epi32(17 | (27 << 16));
    let bin24 = _mm512_set1_epi16(1 << 10);
    let gmin = _mm512_set1_epi16(GRAIN_MIN as i16);
    let gmax = _mm512_set1_epi16(GRAIN_MAX as i16);

    macro_rules! cift_kismi {
        ($y:expr, $ga:expr, $gb:expr) => {{
            let i0 = ($y) * stride + bx;
            let i1 = i0 + stride;
            let g_lo = _mm512_shuffle_i32x4::<0x88>($ga, $gb);
            let g_hi = _mm512_shuffle_i32x4::<0xDD>($ga, $gb);
            let s0 = load_u8_kn(&src[i0..i0 + bw], bw);
            let s1 = _mm512_castsi512_si256(load_u8_kn(&src[i1..i1 + bw], bw));
            let s = _mm512_inserti64x4::<1>(s0, s1);
            let out = fgy_hesapla64!(s, g_lo, g_hi, t, carpan, vmin, vmax, z);
            store_u8x32_kn(&mut dst[i0..i0 + bw], _mm512_castsi512_si256(out), bw);
            store_u8x32_kn(
                &mut dst[i1..i1 + bw],
                _mm512_extracti64x4_epi64::<1>(out),
                bw,
            );
        }};
    }
    macro_rules! tek_kismi {
        ($y:expr, $ga:expr) => {{
            let i0 = ($y) * stride + bx;
            let g_lo = _mm512_shuffle_i32x4::<0x88>($ga, z);
            let g_hi = _mm512_shuffle_i32x4::<0xDD>($ga, z);
            let s = load_u8_kn(&src[i0..i0 + bw], bw);
            let out = fgy_hesapla64!(s, g_lo, g_hi, t, carpan, vmin, vmax, z);
            store_u8x32_kn(&mut dst[i0..i0 + bw], _mm512_castsi512_si256(out), bw);
        }};
    }

    if ystart == 2 {
        let g0 = satir32_ust_m!(lut, of, 0, xstart, w0, w1, bin24, gmin, gmax);
        let g1 = satir32_ust_m!(lut, of, 1, xstart, w0, w1, bin24, gmin, gmax);
        cift_kismi!(0, g0, g1);
    } else if ystart == 1 {
        let g0 = satir32_ust_m!(lut, of, 0, xstart, w0, w1, bin24, gmin, gmax);
        tek_kismi!(0, g0);
    }
    let mut y = ystart;
    while y + 2 <= bh {
        let g0 = satir32_yatay_m!(
            lut,
            of.o.1 + y,
            of.o.0,
            of.sol.1 + y,
            of.sol.0,
            xstart,
            w0,
            w1,
            bin24,
            gmin,
            gmax
        );
        let g1 = satir32_yatay_m!(
            lut,
            of.o.1 + y + 1,
            of.o.0,
            of.sol.1 + y + 1,
            of.sol.0,
            xstart,
            w0,
            w1,
            bin24,
            gmin,
            gmax
        );
        cift_kismi!(y, g0, g1);
        y += 2;
    }
    if y < bh {
        let g0 = satir32_yatay_m!(
            lut,
            of.o.1 + y,
            of.o.0,
            of.sol.1 + y,
            of.sol.0,
            xstart,
            w0,
            w1,
            bin24,
            gmin,
            gmax
        );
        tek_kismi!(y, g0);
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
#[inline(never)]
fn fgy_govde<const PF: bool>(
    dst: &mut [u8],
    src: &[u8],
    stride: usize,
    data: &FilmGrainData,
    pw: usize,
    scaling: &[u8; OLCEKLEME_BOYU],
    lut: &GrainLut,
    l8o: Option<&GrainLut8>,
    bh: usize,
    row_num: usize,
) {
    assert!((1..=FG_BLOCK_SIZE).contains(&bh) && (1..=(1 << 16)).contains(&pw));
    assert!(stride >= pw && stride <= (1 << 20));
    let gerekli = (bh - 1) * stride + pw;
    assert!(src.len() >= gerekli && dst.len() >= gerekli);
    let overlap = data.overlap_flag;
    let ust_var = overlap && row_num != 0;
    let sinir = if data.clip_to_restricted_range {
        (16, 235)
    } else {
        (0, 255)
    };
    let shift = data.scaling_shift as u32;
    let carpan = _mm512_set1_epi16(1 << (15 - shift));
    let vmin = _mm512_set1_epi8(sinir.0 as i8);
    let vmax = _mm512_set1_epi8(sinir.1 as u8 as i8);
    let z = _mm512_setzero_si512();
    let w0 = _mm512_set1_epi32(27 | (17 << 16));
    let w1 = _mm512_set1_epi32(17 | (27 << 16));
    let bin24 = _mm512_set1_epi16(1 << 10);
    let gmin = _mm512_set1_epi16(GRAIN_MIN as i16);
    let gmax = _mm512_set1_epi16(GRAIN_MAX as i16);
    let tablo = OlcekTablosu::yeni(scaling);
    let ystart = if ust_var { bh.min(2) } else { 0 };
    let s_span = stride + FG_BLOCK_SIZE;
    let mut seed = satir_tohumlari(data, row_num, overlap);
    let mut offsets = [[0i32; 2]; 2];
    let mut bx = 0usize;

    macro_rules! tek_tam {
        ($i0:expr, $ga:expr) => {{
            let i0_v: usize = $i0;
            let g_lo = _mm512_shuffle_i32x4::<0x88>($ga, z);
            let g_hi = _mm512_shuffle_i32x4::<0xDD>($ga, z);
            let s = _mm512_castsi256_si512(load_u8x32(chunk(src, i0_v)));
            let out = fgy_hesapla64!(s, g_lo, g_hi, tablo, carpan, vmin, vmax, z);
            store_u8x32(chunk_mut(dst, i0_v), _mm512_castsi512_si256(out));
        }};
    }

    // Tam blok (`bw == 32`) döngüsü: tahıl `i8` kopyadan (dav1d yöntemi).
    let l8_own;
    let l8: &GrainLut8 = match l8o {
        Some(x) => x,
        None => {
            l8_own = lut_i8(lut);
            &l8_own
        }
    };
    let ihl = _mm512_broadcast_i32x4(load_u8x16(&INTERLEAVE_HL));
    // `pb_27_17_17_27` (sol örtüşme ağırlıkları, bayt çiftleri).
    let w_h = _mm512_set1_epi64(i64::from_le_bytes([27, 17, 17, 27, 0, 32, 0, 32]));
    // Dikey örtüşme: satır 0 (27, 17), satır 1 (17, 27).
    let w_v = _mm512_mask_blend_epi16(
        0xFFFF_0000,
        _mm512_set1_epi16(i16::from_le_bytes([27, 17])),
        _mm512_set1_epi16(i16::from_le_bytes([17, 27])),
    );
    let rnd1024 = _mm512_set1_epi16(1 << 10);
    // Her 256 bitlik yarının ilk 4 baytı (iki satırın örtüşen 2+2 sütunu).
    // Bayt karışımı vektör maskesiyle (`vpternlogd`): çekirdek döngüde `kmov` yok.
    let h_vec = _mm512_set_epi64(0, 0, 0, 0xFFFF_FFFF, 0, 0, 0, 0xFFFF_FFFF);

    // Satır çifti: `satirlar[r]` ve `satirlar[r + 1]` içinden 32'şer bayt (`c` sütunundan).
    macro_rules! cift8 {
        ($satirlar:expr, $r:expr, $c:expr) => {{
            let (r, c): (usize, usize) = ($r, $c);
            let a = load_u8x32(chunk(&($satirlar)[r], c));
            let b = load_u8x32(chunk(&($satirlar)[r + 1], c));
            _mm512_inserti64x4::<1>(_mm512_castsi256_si512(a), b)
        }};
    }
    // Sol blokla yatay örtüşme: `cur` çiftinin ilk 2 sütunu (`sr`: sol satırlar, `y`, `sc` sütun).
    macro_rules! yatay8 {
        ($cur:expr, $satirlar:expr, $sr:expr, $sc:expr) => {{
            let cur: __m512i = $cur;
            let (sr, sc): (usize, usize) = ($sr, $sc);
            let l0 = u32::from_le_bytes(*chunk::<u8, 4>(&($satirlar)[sr], sc));
            let l1 = u32::from_le_bytes(*chunk::<u8, 4>(&($satirlar)[sr + 1], sc));
            let sol = _mm512_inserti32x4::<2>(
                _mm512_castsi128_si512(_mm_cvtsi32_si128(l0 as i32)),
                _mm_cvtsi32_si128(l1 as i32),
            );
            let p = _mm512_unpacklo_epi8(sol, cur);
            let m = _mm512_mulhrs_epi16(_mm512_maddubs_epi16(w_h, p), rnd1024);
            let pk = _mm512_packs_epi16(m, m);
            _mm512_ternarylogic_epi32::<0xCA>(h_vec, pk, cur)
        }};
    }
    // Dikey örtüşme (`top`, `cur`) -> `i8` tahıl çifti.
    macro_rules! dikey8 {
        ($top:expr, $cur:expr) => {{
            let (t, c): (__m512i, __m512i) = ($top, $cur);
            let lo = _mm512_mulhrs_epi16(
                _mm512_maddubs_epi16(w_v, _mm512_unpacklo_epi8(t, c)),
                rnd1024,
            );
            let hi = _mm512_mulhrs_epi16(
                _mm512_maddubs_epi16(w_v, _mm512_unpackhi_epi8(t, c)),
                rnd1024,
            );
            _mm512_packs_epi16(lo, hi)
        }};
    }
    // `win`: tam bant (`bh == 32`) için blok başına bir kez denetlenen 32 satırlık
    // pencereler; yoksa (kısmi bant) satır çifti dilimleri.
    macro_rules! cift8_uygula {
        (true, $win:expr, $y:expr, $g:expr) => {{
            let (sw, dw) = &mut $win;
            let [s_a, s_b] = sw.satirlar::<2, 32>();
            let [d_a, d_b] = dw.satirlar_mut::<2, 32>();
            let s =
                _mm512_inserti64x4::<1>(_mm512_castsi256_si512(load_u8x32(s_a)), load_u8x32(s_b));
            if PF {
                for r in [s_a, s_b] {
                    _mm_prefetch::<{ _MM_HINT_T0 }>(r.as_ptr().wrapping_add(ON_GETIR).cast());
                }
                for r in [&*d_a, &*d_b] {
                    _mm_prefetch::<{ _MM_HINT_ET0 }>(r.as_ptr().wrapping_add(ON_GETIR).cast());
                }
            }
            let out = fgy8_hesapla64!(s, $g, tablo, ihl, carpan, vmin, vmax, z);
            store_u8x32(d_a, _mm512_castsi512_si256(out));
            store_u8x32(d_b, _mm512_extracti64x4_epi64::<1>(out));
        }};
        (false, $win:expr, $y:expr, $g:expr) => {{
            let y_v: usize = $y;
            {
                let i0_v = y_v * stride + bx;
                let s_win = &src[i0_v..i0_v + s_span];
                let s0 = load_u8x32(s_win.first_chunk::<32>().unwrap());
                let s1 = load_u8x32(s_win.last_chunk::<32>().unwrap());
                let s = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(s0), s1);
                let out = fgy8_hesapla64!(s, $g, tablo, ihl, carpan, vmin, vmax, z);
                let d_win = &mut dst[i0_v..i0_v + s_span];
                store_u8x32(
                    d_win.first_chunk_mut::<32>().unwrap(),
                    _mm512_castsi512_si256(out),
                );
                store_u8x32(
                    d_win.last_chunk_mut::<32>().unwrap(),
                    _mm512_extracti64x4_epi64::<1>(out),
                );
            }
        }};
    }

    // Tam blok döngüsü; `$tam = true`: `bh == 32` (pencereli yol, `dst` bir kez
    // ödünç alınır; ystart ∈ {0, 2} ve çift satır sayısı olduğundan tek satırlı
    // yollar ulaşılamaz).
    macro_rules! blok_dongusu {
        ($tam:tt) => {
            #[allow(unused_mut, unused_variables)]
            let mut ana = blok_ana!($tam);
            while bx + FG_BLOCK_SIZE <= pw {
                if overlap && bx != 0 {
                    offsets[1] = offsets[0];
                }
                offsets[0][0] = scalar::get_random_number(8, &mut seed[0]);
                if ust_var {
                    offsets[0][1] = scalar::get_random_number(8, &mut seed[1]);
                }
                let xstart = if overlap && bx != 0 { 2 } else { 0 };
                let of = Ofsetler512::yeni(&offsets, 0, 0);
                #[allow(unused_mut, unused_variables)]
                let mut win = blok_pencere!($tam, ana, bx);
                // LUT satırları blok başına bir kez dilimlenir (satır başı denetim yok).
                let cur_rows = &l8[of.o.1..of.o.1 + bh];
                if ystart == 2 {
                    let mut cur = cift8!(cur_rows, 0, of.o.0);
                    let ust_rows = &l8[of.ust.1 + FG_BLOCK_SIZE..of.ust.1 + FG_BLOCK_SIZE + 2];
                    let mut top = cift8!(ust_rows, 0, of.ust.0);
                    if xstart > 0 {
                        let sol_rows = &l8[of.sol.1..of.sol.1 + 2];
                        cur = yatay8!(cur, sol_rows, 0, of.sol.0 + FG_BLOCK_SIZE);
                        let kose_rows =
                            &l8[of.kose.1 + FG_BLOCK_SIZE..of.kose.1 + FG_BLOCK_SIZE + 2];
                        top = yatay8!(top, kose_rows, 0, of.kose.0 + FG_BLOCK_SIZE);
                    }
                    let g = dikey8!(top, cur);
                    cift8_uygula!($tam, win, 0usize, g);
                } else if ystart == 1 {
                    tek_satir_ust!($tam, of, xstart);
                }
                let mut y = ystart;
                if xstart > 0 {
                    let sol_rows = &l8[of.sol.1..of.sol.1 + bh];
                    while y + 2 <= bh {
                        let cur = cift8!(cur_rows, y, of.o.0);
                        let g = yatay8!(cur, sol_rows, y, of.sol.0 + FG_BLOCK_SIZE);
                        cift8_uygula!($tam, win, y, g);
                        y += 2;
                    }
                } else {
                    while y + 2 <= bh {
                        let g = cift8!(cur_rows, y, of.o.0);
                        cift8_uygula!($tam, win, y, g);
                        y += 2;
                    }
                }
                if y < bh {
                    tek_satir_son!($tam, y, of, xstart);
                }
                bx += FG_BLOCK_SIZE;
            }
        };
    }
    // Pencere kurma: tam bantta `(Satirlar, SatirlarMut)`, aksi hâlde birim.
    // Bant başına bir kez denetlenen ana pencereler; blok başına imleç kesilir.
    macro_rules! blok_ana {
        (true) => {{
            match (
                Pencere::yeni(src, 0, stride, FG_BLOCK_SIZE, pw),
                PencereMut::yeni(dst, 0, stride, FG_BLOCK_SIZE, pw),
            ) {
                (Some(sp), Some(dp)) => (sp, dp),
                _ => unreachable!("FG Y: 32 satırlık pencere girişte denetlendi"),
            }
        }};
        (false) => {{}};
    }
    macro_rules! blok_pencere {
        (true, $ana:expr, $bx:expr) => {{
            let (sp, dp) = &mut $ana;
            (sp.imlec::<32>($bx), dp.imlec::<32>($bx))
        }};
        (false, $ana:expr, $bx:expr) => {{}};
    }
    macro_rules! tek_satir_ust {
        (true, $of:expr, $xs:expr) => {
            unreachable!("FG Y: bh = 32 iken ystart 1 olamaz")
        };
        (false, $of:expr, $xs:expr) => {{
            let g0 = satir32_ust_m!(lut, $of, 0, $xs, w0, w1, bin24, gmin, gmax);
            tek_tam!(bx, g0);
        }};
    }
    macro_rules! tek_satir_son {
        (true, $y:expr, $of:expr, $xs:expr) => {
            unreachable!("FG Y: bh = 32 iken tek satır kalmaz")
        };
        (false, $y:expr, $of:expr, $xs:expr) => {{
            let i0 = $y * stride + bx;
            let g0 = satir32_yatay_m!(
                lut,
                ($of).o.1 + $y,
                ($of).o.0,
                ($of).sol.1 + $y,
                ($of).sol.0,
                $xs,
                w0,
                w1,
                bin24,
                gmin,
                gmax
            );
            tek_tam!(i0, g0);
        }};
    }

    if bh == FG_BLOCK_SIZE && Satirlar::<32, 32>::yeni(src, 0, stride).is_some() {
        blok_dongusu!(true);
    } else {
        blok_dongusu!(false);
    }

    // Varsa en sondaki tek kısmi genişlikli blok (`bw < 32`).
    if bx < pw {
        let bw = pw - bx;
        if overlap && bx != 0 {
            offsets[1] = offsets[0];
        }
        offsets[0][0] = scalar::get_random_number(8, &mut seed[0]);
        if ust_var {
            offsets[0][1] = scalar::get_random_number(8, &mut seed[1]);
        }
        let xstart = if overlap && bx != 0 { bw.min(2) } else { 0 };
        let of = Ofsetler512::yeni(&offsets, 0, 0);
        fgy_kismi_blok(
            dst, src, stride, data, scaling, lut, &of, bx, bw, bh, xstart, ystart,
        );
    }
}

/// [`fguv_hesapla64`]'in `i8` tahıllı eşi (`g`: dört satır × 16 × `i8`, şerit = satır).
macro_rules! fguv8_hesapla64 {
    ($csfl:expr, $s:expr, $avg_u8:expr, $g:expr, $t:expr, $ihl:expr, $carpan:expr, $carpan_uv:expr, $ofs:expr, $vmin:expr, $vmax:expr, $z:expr) => {{
        let s_v: __m512i = $s;
        let avg_v: __m512i = $avg_u8;
        let g_v: __m512i = $g;
        let idx = if $csfl {
            avg_v
        } else {
            let p_lo = _mm512_unpacklo_epi8(avg_v, s_v);
            let p_hi = _mm512_unpackhi_epi8(avg_v, s_v);
            let v_lo = _mm512_add_epi16(
                _mm512_srai_epi16::<6>(_mm512_maddubs_epi16(p_lo, $carpan_uv)),
                $ofs,
            );
            let v_hi = _mm512_add_epi16(
                _mm512_srai_epi16::<6>(_mm512_maddubs_epi16(p_hi, $carpan_uv)),
                $ofs,
            );
            _mm512_packus_epi16(v_lo, v_hi)
        };
        let sc = olcekle64!($t, idx);
        let scp = _mm512_shuffle_epi8(sc, $ihl);
        let gl = _mm512_unpacklo_epi8($z, g_v);
        let gh = _mm512_unpackhi_epi8(g_v, $z);
        let n_lo = _mm512_mulhrs_epi16(_mm512_maddubs_epi16(scp, gl), $carpan);
        let n_hi = _mm512_mulhrs_epi16(_mm512_maddubs_epi16(scp, gh), $carpan);
        let s_lo = _mm512_unpacklo_epi8(s_v, $z);
        let s_hi = _mm512_unpackhi_epi8(s_v, $z);
        let b = _mm512_packus_epi16(_mm512_add_epi16(s_lo, n_lo), _mm512_add_epi16(s_hi, n_hi));
        _mm512_max_epu8(_mm512_min_epu8(b, $vmax), $vmin)
    }};
}

/// 64 kroma pikseli (`s`: 64 × `u8`) ve 64 luma ortalaması (`avg_u8`: 64 × `u8`)
/// üzerinden `CSFL` / `!CSFL` ölçekleme araması, gürültü ve kırpma.
macro_rules! fguv_hesapla64 {
    ($csfl:expr, $s:expr, $avg_u8:expr, $g_lo:expr, $g_hi:expr, $t:expr, $carpan:expr, $carpan_uv:expr, $ofs:expr, $vmin:expr, $vmax:expr, $z:expr) => {{
        let s_v: __m512i = $s;
        let avg_v: __m512i = $avg_u8;
        let idx = if $csfl {
            avg_v
        } else {
            let p_lo = _mm512_unpacklo_epi8(avg_v, s_v);
            let p_hi = _mm512_unpackhi_epi8(avg_v, s_v);
            let v_lo = _mm512_add_epi16(
                _mm512_srai_epi16::<6>(_mm512_maddubs_epi16(p_lo, $carpan_uv)),
                $ofs,
            );
            let v_hi = _mm512_add_epi16(
                _mm512_srai_epi16::<6>(_mm512_maddubs_epi16(p_hi, $carpan_uv)),
                $ofs,
            );
            _mm512_packus_epi16(v_lo, v_hi)
        };
        let sc = olcekle64!($t, idx);
        let s_lo = _mm512_unpacklo_epi8(s_v, $z);
        let s_hi = _mm512_unpackhi_epi8(s_v, $z);
        let sc_lo = _mm512_unpacklo_epi8(sc, $z);
        let sc_hi = _mm512_unpackhi_epi8(sc, $z);
        let n_lo = _mm512_mulhrs_epi16(_mm512_mullo_epi16(sc_lo, $g_lo), $carpan);
        let n_hi = _mm512_mulhrs_epi16(_mm512_mullo_epi16(sc_hi, $g_hi), $carpan);
        let b = _mm512_packus_epi16(_mm512_add_epi16(s_lo, n_lo), _mm512_add_epi16(s_hi, n_hi));
        _mm512_max_epu8(_mm512_min_epu8(b, $vmax), $vmin)
    }};
}

/// 16 örnekli (`SX = 1`) tek LUT satırını (`y`) yatay ve gerekiyorsa (`y < ystart`)
/// dikey harman sırasıyla 256-bit yazmaca yükler.
macro_rules! satir16_yukle_m {
    ($sy:expr, $lut:expr, $of:expr, $y:expr, $xstart:expr, $ystart:expr) => {{
        let bstep = FG_BLOCK_SIZE >> 1;
        let bh_k = FG_BLOCK_SIZE >> ($sy);
        let yatay = |oy: usize, ox: usize, sol_oy: usize, sol_ox: usize| -> __m256i {
            let mut g = load_i16x16(chunk(&($lut)[oy], ox));
            if $xstart > 0 {
                let eski = _mm256_set1_epi16(($lut)[sol_oy][sol_ox + bstep]);
                let x = _mm256_add_epi16(
                    _mm256_mullo_epi16(eski, _mm256_set1_epi16(23)),
                    _mm256_mullo_epi16(g, _mm256_set1_epi16(22)),
                );
                let r = _mm256_mulhrs_epi16(x, _mm256_set1_epi16(1 << 10));
                let r = _mm256_max_epi16(
                    _mm256_min_epi16(r, _mm256_set1_epi16(GRAIN_MAX as i16)),
                    _mm256_set1_epi16(GRAIN_MIN as i16),
                );
                g = _mm256_mask_blend_epi16(0x0001, g, r);
            }
            g
        };
        let y_v: usize = $y;
        let mut g = yatay(($of).o.1 + y_v, ($of).o.0, ($of).sol.1 + y_v, ($of).sol.0);
        if y_v < $ystart {
            let top = yatay(
                ($of).ust.1 + y_v + bh_k,
                ($of).ust.0,
                ($of).kose.1 + y_v + bh_k,
                ($of).kose.0,
            );
            let w = W[$sy][y_v & 1];
            let x = _mm256_add_epi16(
                _mm256_mullo_epi16(top, _mm256_set1_epi16(w[0] as i16)),
                _mm256_mullo_epi16(g, _mm256_set1_epi16(w[1] as i16)),
            );
            let r = _mm256_mulhrs_epi16(x, _mm256_set1_epi16(1 << 10));
            g = _mm256_max_epi16(
                _mm256_min_epi16(r, _mm256_set1_epi16(GRAIN_MAX as i16)),
                _mm256_set1_epi16(GRAIN_MIN as i16),
            );
        }
        g
    }};
}

/// `fguv 444` (`SX = 0, SY = 0`) kısmi genişlik (`bw < 32`) soğuk bloğu.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
#[inline(never)]
fn fguv444_kismi_blok<const CSFL: bool>(
    dst: &mut [u8],
    src: &[u8],
    stride: usize,
    luma: &[u8],
    luma_stride: usize,
    data: &FilmGrainData,
    scaling: &[u8; OLCEKLEME_BOYU],
    lut: &GrainLut,
    of: &Ofsetler512,
    bx: usize,
    bw: usize,
    bh: usize,
    xstart: usize,
    ystart: usize,
    uv: usize,
    is_id: bool,
) {
    assert!((1..=FG_BLOCK_SIZE).contains(&bh) && bw < FG_BLOCK_SIZE);
    let sinir = if data.clip_to_restricted_range {
        (16, if is_id { 235 } else { 240 })
    } else {
        (0, 255)
    };
    let shift = data.scaling_shift as u32;
    let (lm, m, off) = (data.uv_luma_mult[uv], data.uv_mult[uv], data.uv_offset[uv]);
    let carpan = _mm512_set1_epi16(1 << (15 - shift));
    let carpan_uv = _mm512_set1_epi16(((lm & 0xFF) as i16) | ((m as i16) << 8));
    let ofs = _mm512_set1_epi16(off as i16);
    let vmin = _mm512_set1_epi8(sinir.0 as i8);
    let vmax = _mm512_set1_epi8(sinir.1 as u8 as i8);
    let t = OlcekTablosu::yeni(scaling);
    let z = _mm512_setzero_si512();
    let w0 = _mm512_set1_epi32(27 | (17 << 16));
    let w1 = _mm512_set1_epi32(17 | (27 << 16));
    let bin24 = _mm512_set1_epi16(1 << 10);
    let gmin = _mm512_set1_epi16(GRAIN_MIN as i16);
    let gmax = _mm512_set1_epi16(GRAIN_MAX as i16);

    macro_rules! cift_kismi {
        ($y:expr, $ga:expr, $gb:expr) => {{
            let i0 = ($y) * stride + bx;
            let i1 = i0 + stride;
            let lx0 = ($y) * luma_stride + bx;
            let lx1 = lx0 + luma_stride;
            let g_lo = _mm512_shuffle_i32x4::<0x88>($ga, $gb);
            let g_hi = _mm512_shuffle_i32x4::<0xDD>($ga, $gb);
            let s0 = load_u8_kn(&src[i0..i0 + bw], bw);
            let s1 = _mm512_castsi512_si256(load_u8_kn(&src[i1..i1 + bw], bw));
            let s = _mm512_inserti64x4::<1>(s0, s1);
            let l0 = load_u8_kn(&luma[lx0..lx0 + bw], bw);
            let l1 = _mm512_castsi512_si256(load_u8_kn(&luma[lx1..lx1 + bw], bw));
            let l = _mm512_inserti64x4::<1>(l0, l1);
            let out = fguv_hesapla64!(
                CSFL, s, l, g_lo, g_hi, t, carpan, carpan_uv, ofs, vmin, vmax, z
            );
            store_u8x32_kn(&mut dst[i0..i0 + bw], _mm512_castsi512_si256(out), bw);
            store_u8x32_kn(
                &mut dst[i1..i1 + bw],
                _mm512_extracti64x4_epi64::<1>(out),
                bw,
            );
        }};
    }
    macro_rules! tek_kismi {
        ($y:expr, $ga:expr) => {{
            let i0 = ($y) * stride + bx;
            let lx0 = ($y) * luma_stride + bx;
            let g_lo = _mm512_shuffle_i32x4::<0x88>($ga, z);
            let g_hi = _mm512_shuffle_i32x4::<0xDD>($ga, z);
            let s = load_u8_kn(&src[i0..i0 + bw], bw);
            let l = load_u8_kn(&luma[lx0..lx0 + bw], bw);
            let out = fguv_hesapla64!(
                CSFL, s, l, g_lo, g_hi, t, carpan, carpan_uv, ofs, vmin, vmax, z
            );
            store_u8x32_kn(&mut dst[i0..i0 + bw], _mm512_castsi512_si256(out), bw);
        }};
    }

    if ystart == 2 {
        let g0 = satir32_ust_m!(lut, of, 0, xstart, w0, w1, bin24, gmin, gmax);
        let g1 = satir32_ust_m!(lut, of, 1, xstart, w0, w1, bin24, gmin, gmax);
        cift_kismi!(0, g0, g1);
    } else if ystart == 1 {
        let g0 = satir32_ust_m!(lut, of, 0, xstart, w0, w1, bin24, gmin, gmax);
        tek_kismi!(0, g0);
    }
    let mut y = ystart;
    while y + 2 <= bh {
        let g0 = satir32_yatay_m!(
            lut,
            of.o.1 + y,
            of.o.0,
            of.sol.1 + y,
            of.sol.0,
            xstart,
            w0,
            w1,
            bin24,
            gmin,
            gmax
        );
        let g1 = satir32_yatay_m!(
            lut,
            of.o.1 + y + 1,
            of.o.0,
            of.sol.1 + y + 1,
            of.sol.0,
            xstart,
            w0,
            w1,
            bin24,
            gmin,
            gmax
        );
        cift_kismi!(y, g0, g1);
        y += 2;
    }
    if y < bh {
        let g0 = satir32_yatay_m!(
            lut,
            of.o.1 + y,
            of.o.0,
            of.sol.1 + y,
            of.sol.0,
            xstart,
            w0,
            w1,
            bin24,
            gmin,
            gmax
        );
        tek_kismi!(y, g0);
    }
}

/// `fguv 420 / 422` (`SX = 1`) kısmi genişlik (`bw < 16`) veya `bh % 4 != 0` kalan satırlar
/// soğuk yolu.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
#[inline(never)]
fn fguv42x_kismi_adim<const SY: usize, const CSFL: bool>(
    dst: &mut [u8],
    src: &[u8],
    stride: usize,
    luma: &[u8],
    luma_stride: usize,
    data: &FilmGrainData,
    scaling: &[u8; OLCEKLEME_BOYU],
    lut: &GrainLut,
    of: &Ofsetler512,
    bx: usize,
    bw: usize,
    y_bas: usize,
    bh: usize,
    xstart: usize,
    ystart: usize,
    uv: usize,
    is_id: bool,
) {
    assert!(bh >= 1 && bh <= (FG_BLOCK_SIZE >> SY) && (1..=(FG_BLOCK_SIZE >> 1)).contains(&bw));
    let sinir = if data.clip_to_restricted_range {
        (16, if is_id { 235 } else { 240 })
    } else {
        (0, 255)
    };
    let shift = data.scaling_shift as u32;
    let (lm, m, off) = (data.uv_luma_mult[uv], data.uv_mult[uv], data.uv_offset[uv]);
    let carpan = _mm512_set1_epi16(1 << (15 - shift));
    let carpan_uv = _mm512_set1_epi16(((lm & 0xFF) as i16) | ((m as i16) << 8));
    let ofs = _mm512_set1_epi16(off as i16);
    let vmin = _mm512_set1_epi8(sinir.0 as i8);
    let vmax = _mm512_set1_epi8(sinir.1 as u8 as i8);
    let pb_even = load_u8x64(&PB_EVEN);
    let pb_odd = load_u8x64(&PB_ODD);
    let t = OlcekTablosu::yeni(scaling);
    let z = _mm512_setzero_si512();
    let lw = bw << 1;
    let mut y = y_bas;
    while y < bh {
        let n_satir = (bh - y).min(4);
        let mut s_rows = [_mm512_castsi512_si128(z); 4];
        let mut l_rows = [_mm256_setzero_si256(); 4];
        let mut g_rows = [_mm256_setzero_si256(); 4];
        for r in 0..n_satir {
            let yr = y + r;
            let i = yr * stride + bx;
            let lx = (yr << SY) * luma_stride + (bx << 1);
            s_rows[r] = if bw == 16 {
                load_u8x16(chunk(src, i))
            } else {
                _mm512_castsi512_si128(load_u8_kn(&src[i..i + bw], bw))
            };
            l_rows[r] = if lw == 32 {
                load_u8x32(chunk(luma, lx))
            } else {
                _mm512_castsi512_si256(load_u8_kn(&luma[lx..lx + lw], lw))
            };
            g_rows[r] = satir16_yukle_m!(SY, lut, of, yr, xstart, ystart);
        }
        let s01 = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(s_rows[0]), s_rows[1]);
        let s23 = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(s_rows[2]), s_rows[3]);
        let s = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(s01), s23);
        let l01 = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(l_rows[0]), l_rows[1]);
        let l23 = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(l_rows[2]), l_rows[3]);
        let even = _mm512_permutex2var_epi8(l01, pb_even, l23);
        let odd = _mm512_permutex2var_epi8(l01, pb_odd, l23);
        let avg_u8 = _mm512_avg_epu8(even, odd);

        let g_a = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(g_rows[0]), g_rows[1]);
        let g_b = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(g_rows[2]), g_rows[3]);
        let g_lo = _mm512_shuffle_i32x4::<0x88>(g_a, g_b);
        let g_hi = _mm512_shuffle_i32x4::<0xDD>(g_a, g_b);
        let out = fguv_hesapla64!(
            CSFL, s, avg_u8, g_lo, g_hi, t, carpan, carpan_uv, ofs, vmin, vmax, z
        );
        let out_lo = _mm512_castsi512_si256(out);
        let out_hi = _mm512_extracti64x4_epi64::<1>(out);
        let cikti: [__m128i; 4] = [
            _mm256_castsi256_si128(out_lo),
            _mm256_extracti128_si256::<1>(out_lo),
            _mm256_castsi256_si128(out_hi),
            _mm256_extracti128_si256::<1>(out_hi),
        ];
        for r in 0..n_satir {
            let i = (y + r) * stride + bx;
            if bw == 16 {
                store_u8x16(chunk_mut(dst, i), cikti[r]);
            } else {
                store_u8_kn(&mut dst[i..i + bw], cikti[r], bw);
            }
        }
        y += n_satir;
    }
}

/// `fguv 444` (`SX = 0, SY = 0`) sıcak gövdesi.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
#[inline(never)]
fn fguv444_govde_ic<const CSFL: bool, const PF: bool>(
    dst: &mut [u8],
    src: &[u8],
    stride: usize,
    data: &FilmGrainData,
    pw: usize,
    scaling: &[u8; OLCEKLEME_BOYU],
    lut: &GrainLut,
    l8o: Option<&GrainLut8>,
    bh: usize,
    row_num: usize,
    luma: &[u8],
    luma_stride: usize,
    uv: usize,
    is_id: bool,
) {
    assert!((1..=FG_BLOCK_SIZE).contains(&bh) && (1..=(1 << 16)).contains(&pw));
    assert!(stride >= pw && stride <= (1 << 20));
    assert!(luma_stride >= pw && luma_stride <= (1 << 20));
    let gerekli = (bh - 1) * stride + pw;
    let luma_gerekli = (bh - 1) * luma_stride + pw;
    assert!(src.len() >= gerekli && dst.len() >= gerekli && luma.len() >= luma_gerekli);
    let overlap = data.overlap_flag;
    let ust_var = overlap && row_num != 0;
    let sinir = if data.clip_to_restricted_range {
        (16, if is_id { 235 } else { 240 })
    } else {
        (0, 255)
    };
    let shift = data.scaling_shift as u32;
    let (lm, m, off) = (data.uv_luma_mult[uv], data.uv_mult[uv], data.uv_offset[uv]);
    let carpan = _mm512_set1_epi16(1 << (15 - shift));
    let carpan_uv = _mm512_set1_epi16(((lm & 0xFF) as i16) | ((m as i16) << 8));
    let ofs = _mm512_set1_epi16(off as i16);
    let vmin = _mm512_set1_epi8(sinir.0 as i8);
    let vmax = _mm512_set1_epi8(sinir.1 as u8 as i8);
    let z = _mm512_setzero_si512();
    let w0 = _mm512_set1_epi32(27 | (17 << 16));
    let w1 = _mm512_set1_epi32(17 | (27 << 16));
    let bin24 = _mm512_set1_epi16(1 << 10);
    let gmin = _mm512_set1_epi16(GRAIN_MIN as i16);
    let gmax = _mm512_set1_epi16(GRAIN_MAX as i16);
    let tablo = OlcekTablosu::yeni(scaling);
    let ystart = if ust_var { bh.min(2) } else { 0 };
    let s_span = stride + FG_BLOCK_SIZE;
    let l_span = luma_stride + FG_BLOCK_SIZE;
    let mut seed = satir_tohumlari(data, row_num, overlap);
    let mut offsets = [[0i32; 2]; 2];
    let mut bx = 0usize;

    // Tahıl `i8` kopyadan (dav1d yöntemi): iki satır × 32 × `i8` tek `zmm`'de.
    let l8_own;
    let l8: &GrainLut8 = match l8o {
        Some(x) => x,
        None => {
            l8_own = lut_i8(lut);
            &l8_own
        }
    };
    let ihl = _mm512_broadcast_i32x4(load_u8x16(&INTERLEAVE_HL));
    let w_h = _mm512_set1_epi64(i64::from_le_bytes([27, 17, 17, 27, 0, 32, 0, 32]));
    let w_v = _mm512_mask_blend_epi16(
        0xFFFF_0000,
        _mm512_set1_epi16(i16::from_le_bytes([27, 17])),
        _mm512_set1_epi16(i16::from_le_bytes([17, 27])),
    );
    let rnd1024 = _mm512_set1_epi16(1 << 10);
    // Bayt karışımı vektör maskesiyle (`vpternlogd`): çekirdek döngüde `kmov` yok.
    let h_vec = _mm512_set_epi64(0, 0, 0, 0xFFFF_FFFF, 0, 0, 0, 0xFFFF_FFFF);
    macro_rules! cift8 {
        ($satirlar:expr, $r:expr, $c:expr) => {{
            let (r, c): (usize, usize) = ($r, $c);
            let a = load_u8x32(chunk(&($satirlar)[r], c));
            let b = load_u8x32(chunk(&($satirlar)[r + 1], c));
            _mm512_inserti64x4::<1>(_mm512_castsi256_si512(a), b)
        }};
    }
    macro_rules! yatay8 {
        ($cur:expr, $satirlar:expr, $sr:expr, $sc:expr) => {{
            let cur: __m512i = $cur;
            let (sr, sc): (usize, usize) = ($sr, $sc);
            let l0 = u32::from_le_bytes(*chunk::<u8, 4>(&($satirlar)[sr], sc));
            let l1 = u32::from_le_bytes(*chunk::<u8, 4>(&($satirlar)[sr + 1], sc));
            let sol = _mm512_inserti32x4::<2>(
                _mm512_castsi128_si512(_mm_cvtsi32_si128(l0 as i32)),
                _mm_cvtsi32_si128(l1 as i32),
            );
            let p = _mm512_unpacklo_epi8(sol, cur);
            let m = _mm512_mulhrs_epi16(_mm512_maddubs_epi16(w_h, p), rnd1024);
            _mm512_ternarylogic_epi32::<0xCA>(h_vec, _mm512_packs_epi16(m, m), cur)
        }};
    }
    macro_rules! dikey8 {
        ($top:expr, $cur:expr) => {{
            let (t, c): (__m512i, __m512i) = ($top, $cur);
            let lo = _mm512_mulhrs_epi16(
                _mm512_maddubs_epi16(w_v, _mm512_unpacklo_epi8(t, c)),
                rnd1024,
            );
            let hi = _mm512_mulhrs_epi16(
                _mm512_maddubs_epi16(w_v, _mm512_unpackhi_epi8(t, c)),
                rnd1024,
            );
            _mm512_packs_epi16(lo, hi)
        }};
    }
    macro_rules! cift444_uygula8 {
        ($i0:expr, $lx0:expr, $g:expr) => {{
            let i0_v: usize = $i0;
            let lx0_v: usize = $lx0;
            let s_win = &src[i0_v..i0_v + s_span];
            let s0 = load_u8x32(s_win.first_chunk::<32>().unwrap());
            let s1 = load_u8x32(s_win.last_chunk::<32>().unwrap());
            let s = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(s0), s1);
            let l_win = &luma[lx0_v..lx0_v + l_span];
            let l0 = load_u8x32(l_win.first_chunk::<32>().unwrap());
            let l1 = load_u8x32(l_win.last_chunk::<32>().unwrap());
            let l = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(l0), l1);
            if PF {
                for (p, o) in [
                    (s_win.as_ptr(), 0usize),
                    (s_win.as_ptr(), stride),
                    (l_win.as_ptr(), 0usize),
                    (l_win.as_ptr(), luma_stride),
                ] {
                    _mm_prefetch::<{ _MM_HINT_T0 }>(p.wrapping_add(o + ON_GETIR).cast());
                }
                for o in [0usize, stride] {
                    _mm_prefetch::<{ _MM_HINT_ET0 }>(
                        dst.as_ptr().wrapping_add(i0_v + o + ON_GETIR).cast(),
                    );
                }
            }
            let out = fguv8_hesapla64!(
                CSFL, s, l, $g, tablo, ihl, carpan, carpan_uv, ofs, vmin, vmax, z
            );
            let d_win = &mut dst[i0_v..i0_v + s_span];
            store_u8x32(
                d_win.first_chunk_mut::<32>().unwrap(),
                _mm512_castsi512_si256(out),
            );
            store_u8x32(
                d_win.last_chunk_mut::<32>().unwrap(),
                _mm512_extracti64x4_epi64::<1>(out),
            );
        }};
    }
    macro_rules! tek444 {
        ($i0:expr, $lx0:expr, $ga:expr) => {{
            let i0_v: usize = $i0;
            let lx0_v: usize = $lx0;
            let g_lo = _mm512_shuffle_i32x4::<0x88>($ga, z);
            let g_hi = _mm512_shuffle_i32x4::<0xDD>($ga, z);
            let s = _mm512_castsi256_si512(load_u8x32(chunk(src, i0_v)));
            let l = _mm512_castsi256_si512(load_u8x32(chunk(luma, lx0_v)));
            let out = fguv_hesapla64!(
                CSFL, s, l, g_lo, g_hi, tablo, carpan, carpan_uv, ofs, vmin, vmax, z
            );
            store_u8x32(chunk_mut(dst, i0_v), _mm512_castsi512_si256(out));
        }};
    }

    while bx + FG_BLOCK_SIZE <= pw {
        if overlap && bx != 0 {
            offsets[1] = offsets[0];
        }
        offsets[0][0] = scalar::get_random_number(8, &mut seed[0]);
        if ust_var {
            offsets[0][1] = scalar::get_random_number(8, &mut seed[1]);
        }
        let xstart = if overlap && bx != 0 { 2 } else { 0 };
        let of = Ofsetler512::yeni(&offsets, 0, 0);
        let cur_rows = &l8[of.o.1..of.o.1 + bh];
        if ystart == 2 {
            let mut cur = cift8!(cur_rows, 0, of.o.0);
            let ust_rows = &l8[of.ust.1 + FG_BLOCK_SIZE..of.ust.1 + FG_BLOCK_SIZE + 2];
            let mut top = cift8!(ust_rows, 0, of.ust.0);
            if xstart > 0 {
                let sol_rows = &l8[of.sol.1..of.sol.1 + 2];
                cur = yatay8!(cur, sol_rows, 0, of.sol.0 + FG_BLOCK_SIZE);
                let kose_rows = &l8[of.kose.1 + FG_BLOCK_SIZE..of.kose.1 + FG_BLOCK_SIZE + 2];
                top = yatay8!(top, kose_rows, 0, of.kose.0 + FG_BLOCK_SIZE);
            }
            let g = dikey8!(top, cur);
            cift444_uygula8!(bx, bx, g);
        } else if ystart == 1 {
            let g0 = satir32_ust_m!(lut, of, 0, xstart, w0, w1, bin24, gmin, gmax);
            tek444!(bx, bx, g0);
        }
        let mut y = ystart;
        let mut i0 = y * stride + bx;
        let mut lx0 = y * luma_stride + bx;
        if xstart > 0 {
            let sol_rows = &l8[of.sol.1..of.sol.1 + bh];
            while y + 2 <= bh {
                let cur = cift8!(cur_rows, y, of.o.0);
                let g = yatay8!(cur, sol_rows, y, of.sol.0 + FG_BLOCK_SIZE);
                cift444_uygula8!(i0, lx0, g);
                i0 += 2 * stride;
                lx0 += 2 * luma_stride;
                y += 2;
            }
        } else {
            while y + 2 <= bh {
                let g = cift8!(cur_rows, y, of.o.0);
                cift444_uygula8!(i0, lx0, g);
                i0 += 2 * stride;
                lx0 += 2 * luma_stride;
                y += 2;
            }
        }
        if y < bh {
            let g0 = satir32_yatay_m!(
                lut,
                of.o.1 + y,
                of.o.0,
                of.sol.1 + y,
                of.sol.0,
                xstart,
                w0,
                w1,
                bin24,
                gmin,
                gmax
            );
            tek444!(i0, lx0, g0);
        }
        bx += FG_BLOCK_SIZE;
    }
    if bx < pw {
        let bw = pw - bx;
        if overlap && bx != 0 {
            offsets[1] = offsets[0];
        }
        offsets[0][0] = scalar::get_random_number(8, &mut seed[0]);
        if ust_var {
            offsets[0][1] = scalar::get_random_number(8, &mut seed[1]);
        }
        let xstart = if overlap && bx != 0 { bw.min(2) } else { 0 };
        let of = Ofsetler512::yeni(&offsets, 0, 0);
        fguv444_kismi_blok::<CSFL>(
            dst,
            src,
            stride,
            luma,
            luma_stride,
            data,
            scaling,
            lut,
            &of,
            bx,
            bw,
            bh,
            xstart,
            ystart,
            uv,
            is_id,
        );
    }
}

/// `fguv 420 / 422` (`SX = 1`) sıcak gövdesi.
#[allow(unused_assignments)]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
#[inline(never)]
fn fguv42x_govde_ic<const SY: usize, const CSFL: bool, const PF: bool>(
    dst: &mut [u8],
    src: &[u8],
    stride: usize,
    data: &FilmGrainData,
    pw: usize,
    scaling: &[u8; OLCEKLEME_BOYU],
    lut: &GrainLut,
    l8o: Option<&GrainLut8>,
    bh: usize,
    row_num: usize,
    luma: &[u8],
    luma_stride: usize,
    uv: usize,
    is_id: bool,
) {
    let bh_k = FG_BLOCK_SIZE >> SY;
    let bstep = FG_BLOCK_SIZE >> 1;
    assert!(bh >= 1 && bh <= bh_k && (1..=(1 << 16)).contains(&pw));
    assert!(stride >= pw && stride <= (1 << 20));
    let luma_min_w = ((pw - 1) << 1) + 2;
    assert!(luma_stride >= luma_min_w && luma_stride <= (1 << 20));
    let gerekli = (bh - 1) * stride + pw;
    let luma_gerekli = ((bh - 1) << SY) * luma_stride + luma_min_w;
    assert!(src.len() >= gerekli && dst.len() >= gerekli && luma.len() >= luma_gerekli);
    let overlap = data.overlap_flag;
    let ust_var = overlap && row_num != 0;
    let sinir = if data.clip_to_restricted_range {
        (16, if is_id { 235 } else { 240 })
    } else {
        (0, 255)
    };
    let shift = data.scaling_shift as u32;
    let (lm, m, off) = (data.uv_luma_mult[uv], data.uv_mult[uv], data.uv_offset[uv]);
    let carpan = _mm512_set1_epi16(1 << (15 - shift));
    let carpan_uv = _mm512_set1_epi16(((lm & 0xFF) as i16) | ((m as i16) << 8));
    let ofs = _mm512_set1_epi16(off as i16);
    let vmin = _mm512_set1_epi8(sinir.0 as i8);
    let vmax = _mm512_set1_epi8(sinir.1 as u8 as i8);
    let pb_even = load_u8x64(&PB_EVEN);
    let pb_odd = load_u8x64(&PB_ODD);
    let z = _mm512_setzero_si512();
    let tablo = OlcekTablosu::yeni(scaling);
    let ystart = if ust_var { bh.min(2 >> SY) } else { 0 };
    let lstep = luma_stride << SY;
    let s_span4 = 3 * stride + 16;
    let s_span2 = stride + 16;
    let l_span4 = 3 * lstep + 32;
    let l_span2 = lstep + 32;
    let mut seed = satir_tohumlari(data, row_num, overlap);
    let mut offsets = [[0i32; 2]; 2];
    let mut bx = 0usize;

    // Tahıl `i8` kopyadan (dav1d yöntemi): dört satır × 16 bayt tek `zmm`'de.
    let l8_own;
    let l8: &[[u8; LUT8_SATIR]] = match l8o {
        Some(x) => x,
        None => {
            l8_own = lut_i8(lut);
            &l8_own
        }
    };
    let ihl = _mm512_broadcast_i32x4(load_u8x16(&INTERLEAVE_HL));
    let rnd1024 = _mm512_set1_epi16(1 << 10);
    // Sol örtüşme: ilk sütun (23, 22), diğerleri aynen (0, 32).
    let w_h = _mm512_set1_epi64(i64::from_le_bytes([23, 22, 0, 32, 0, 32, 0, 32]));
    // Her 128 bit şeridin ilk baytı (dört satırın örtüşen ilk sütunu).
    // Her 128 bit şeridin ilk baytı (dört satır) ve ilk iki şerit (iki satır): vektör maskeleri.
    let h_vec4 = _mm512_set_epi64(0, 0xFF, 0, 0xFF, 0, 0xFF, 0, 0xFF);
    let h_vec2 = _mm512_set_epi64(0, 0, 0, 0, 0, 0xFF, 0, 0xFF);

    macro_rules! satir4 {
        ($satirlar:expr, $r:expr, $c:expr) => {{
            let (r, c): (usize, usize) = ($r, $c);
            let a = load_u8x16(chunk(&($satirlar)[r], c));
            let b = load_u8x16(chunk(&($satirlar)[r + 1], c));
            let d = load_u8x16(chunk(&($satirlar)[r + 2], c));
            let e = load_u8x16(chunk(&($satirlar)[r + 3], c));
            let lo = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(a), b);
            let hi = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(d), e);
            _mm512_inserti64x4::<1>(_mm512_castsi256_si512(lo), hi)
        }};
    }
    macro_rules! dword4 {
        ($satirlar:expr, $r:expr, $c:expr, $n:expr) => {{
            let (r, c): (usize, usize) = ($r, $c);
            let ld = |k: usize| -> __m128i {
                _mm_cvtsi32_si128(u32::from_le_bytes(*chunk::<u8, 4>(&($satirlar)[r + k], c)) as i32)
            };
            let l0 = ld(0);
            let l1 = ld(1);
            if $n == 4 {
                let l2 = ld(2);
                let l3 = ld(3);
                _mm512_inserti64x4::<1>(
                    _mm512_castsi256_si512(_mm256_inserti128_si256::<1>(
                        _mm256_castsi128_si256(l0),
                        l1,
                    )),
                    _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(l2), l3),
                )
            } else {
                _mm512_inserti32x4::<1>(_mm512_castsi128_si512(l0), l1)
            }
        }};
    }
    macro_rules! yatay_uv8 {
        ($cur:expr, $sol:expr, $mask:expr) => {{
            let cur: __m512i = $cur;
            let p = _mm512_unpacklo_epi8($sol, cur);
            let m = _mm512_mulhrs_epi16(_mm512_maddubs_epi16(w_h, p), rnd1024);
            _mm512_ternarylogic_epi32::<0xCA>($mask, _mm512_packs_epi16(m, m), cur)
        }};
    }
    macro_rules! dortlu16_s {
        ($i0:expr, $lx0:expr, $y:expr, $win:expr, $g:expr) => {{
            let i0_v: usize = $i0;
            let s_win = &src[i0_v..i0_v + s_span4];
            let s_mid = &s_win[stride..stride + s_span2];
            let s01 = _mm256_inserti128_si256::<1>(
                _mm256_castsi128_si256(load_u8x16(s_win.first_chunk::<16>().unwrap())),
                load_u8x16(s_mid.first_chunk::<16>().unwrap()),
            );
            let s23 = _mm256_inserti128_si256::<1>(
                _mm256_castsi128_si256(load_u8x16(s_mid.last_chunk::<16>().unwrap())),
                load_u8x16(s_win.last_chunk::<16>().unwrap()),
            );
            let s = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(s01), s23);
            let lx0_v: usize = $lx0;
            let l_win = &luma[lx0_v..lx0_v + l_span4];
            let l_mid = &l_win[lstep..lstep + l_span2];
            let l01 = _mm512_inserti64x4::<1>(
                _mm512_castsi256_si512(load_u8x32(l_win.first_chunk::<32>().unwrap())),
                load_u8x32(l_mid.first_chunk::<32>().unwrap()),
            );
            let l23 = _mm512_inserti64x4::<1>(
                _mm512_castsi256_si512(load_u8x32(l_mid.last_chunk::<32>().unwrap())),
                load_u8x32(l_win.last_chunk::<32>().unwrap()),
            );
            let even = _mm512_permutex2var_epi8(l01, pb_even, l23);
            let odd = _mm512_permutex2var_epi8(l01, pb_odd, l23);
            let avg_u8 = _mm512_avg_epu8(even, odd);
            let out = fguv8_hesapla64!(
                CSFL, s, avg_u8, $g, tablo, ihl, carpan, carpan_uv, ofs, vmin, vmax, z
            );
            let out_lo = _mm512_castsi512_si256(out);
            let out_hi = _mm512_extracti64x4_epi64::<1>(out);
            let d_win = &mut dst[i0_v..i0_v + s_span4];
            store_u8x16(
                d_win.first_chunk_mut::<16>().unwrap(),
                _mm256_castsi256_si128(out_lo),
            );
            store_u8x16(
                d_win.last_chunk_mut::<16>().unwrap(),
                _mm256_extracti128_si256::<1>(out_hi),
            );
            let d_mid = &mut d_win[stride..stride + s_span2];
            store_u8x16(
                d_mid.first_chunk_mut::<16>().unwrap(),
                _mm256_extracti128_si256::<1>(out_lo),
            );
            store_u8x16(
                d_mid.last_chunk_mut::<16>().unwrap(),
                _mm256_castsi256_si128(out_hi),
            );
        }};
    }

    // Pencereli sürüm: src/luma/dst satır imleçleri (`Pencere` bant başına bir kez denetlenir;
    // satırlar sırayla tüketilir, satır başına adres çarpması/denetimi yok).
    macro_rules! dortlu16_w {
        ($i0:expr, $lx0:expr, $y:expr, $win:expr, $g:expr) => {{
            let (sw, lw, dw) = &mut $win;
            let [s_a, s_b, s_c, s_d] = sw.satirlar::<4, 16>();
            let [l_a, l_b, l_c, l_d] = lw.satirlar::<4, 32>();
            let [d_a, d_b, d_c, d_d] = dw.satirlar_mut::<4, 16>();
            let s01 = _mm256_inserti128_si256::<1>(
                _mm256_castsi128_si256(load_u8x16(s_a)),
                load_u8x16(s_b),
            );
            let s23 = _mm256_inserti128_si256::<1>(
                _mm256_castsi128_si256(load_u8x16(s_c)),
                load_u8x16(s_d),
            );
            let s = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(s01), s23);
            let l01 =
                _mm512_inserti64x4::<1>(_mm512_castsi256_si512(load_u8x32(l_a)), load_u8x32(l_b));
            let l23 =
                _mm512_inserti64x4::<1>(_mm512_castsi256_si512(load_u8x32(l_c)), load_u8x32(l_d));
            if PF {
                for r in [s_a, s_b, s_c, s_d] {
                    _mm_prefetch::<{ _MM_HINT_T0 }>(r.as_ptr().wrapping_add(ON_GETIR).cast());
                }
                for r in [l_a, l_b, l_c, l_d] {
                    _mm_prefetch::<{ _MM_HINT_T0 }>(r.as_ptr().wrapping_add(2 * ON_GETIR).cast());
                }
                for r in [&*d_a, &*d_b, &*d_c, &*d_d] {
                    _mm_prefetch::<{ _MM_HINT_ET0 }>(r.as_ptr().wrapping_add(ON_GETIR).cast());
                }
            }
            let even = _mm512_permutex2var_epi8(l01, pb_even, l23);
            let odd = _mm512_permutex2var_epi8(l01, pb_odd, l23);
            let avg_u8 = _mm512_avg_epu8(even, odd);
            let out = fguv8_hesapla64!(
                CSFL, s, avg_u8, $g, tablo, ihl, carpan, carpan_uv, ofs, vmin, vmax, z
            );
            let out_lo = _mm512_castsi512_si256(out);
            let out_hi = _mm512_extracti64x4_epi64::<1>(out);
            store_u8x16(d_a, _mm256_castsi256_si128(out_lo));
            store_u8x16(d_b, _mm256_extracti128_si256::<1>(out_lo));
            store_u8x16(d_c, _mm256_castsi256_si128(out_hi));
            store_u8x16(d_d, _mm256_extracti128_si256::<1>(out_hi));
        }};
    }
    macro_rules! dortlu16 {
        (true, $i0:expr, $lx0:expr, $y:expr, $win:expr, $g:expr) => {
            dortlu16_w!($i0, $lx0, $y, $win, $g)
        };
        (false, $i0:expr, $lx0:expr, $y:expr, $win:expr, $g:expr) => {
            dortlu16_s!($i0, $lx0, $y, $win, $g)
        };
    }
    // Bant başına bir kez denetlenen ana pencereler (`$r` satır); blok başına imleç kesilir.
    macro_rules! uv_ana {
        (true, $r:tt) => {{
            match (
                Pencere::yeni(src, 0, stride, $r, pw),
                Pencere::yeni(luma, 0, lstep, $r, pw << 1),
                PencereMut::yeni(dst, 0, stride, $r, pw),
            ) {
                (Some(a), Some(b), Some(c)) => (a, b, c),
                _ => unreachable!("FG UV: pencere girişte denetlendi"),
            }
        }};
        (false, $r:tt) => {{}};
    }
    macro_rules! uv_pencere {
        (true, $ana:expr, $bx:expr) => {{
            let (sp, lp, dp) = &mut $ana;
            (
                sp.imlec::<16>($bx),
                lp.imlec::<32>($bx << 1),
                dp.imlec::<16>($bx),
            )
        }};
        (false, $ana:expr, $bx:expr) => {{}};
    }

    // Tam blok (`bw == 16`, `bh % 4 == 0`) sıcak döngüsü: sıfır iç `call`.
    // `$tam = true`: `bh == bh_k` (pencereli yol, `dst` bir kez ödünç alınır).
    macro_rules! uv_dongu {
        ($tam:tt, $r:tt) => {
            // Dikey örtüşme ağırlıkları (üst, mevcut): SY = 1 tek satır (23, 22);
            // SY = 0 satır 0 (27, 17), satır 1 (17, 27).
            let w_v = if SY == 1 {
                _mm512_set1_epi16(i16::from_le_bytes([23, 22]))
            } else {
                _mm512_mask_blend_epi16(
                    0xFFFF_FF00,
                    _mm512_set1_epi16(i16::from_le_bytes([27, 17])),
                    _mm512_set1_epi16(i16::from_le_bytes([17, 27])),
                )
            };
            let v_maske: u64 = if SY == 1 { 0xFFFF } else { 0xFFFF_FFFF };
            #[allow(unused_mut, unused_variables)]
            let mut ana = uv_ana!($tam, $r);
            while bx + bstep <= pw {
                if overlap && bx != 0 {
                    offsets[1] = offsets[0];
                }
                offsets[0][0] = scalar::get_random_number(8, &mut seed[0]);
                if ust_var {
                    offsets[0][1] = scalar::get_random_number(8, &mut seed[1]);
                }
                let xstart = usize::from(overlap && bx != 0);
                let of = Ofsetler512::yeni(&offsets, 1, SY);
                let mut y = 0usize;
                #[allow(unused_assignments, unused_variables)]
                let mut i0 = bx;
                #[allow(unused_assignments, unused_variables)]
                let mut lx0 = bx << 1;
                let ox_s = of.sol.0 + bstep;
                #[allow(unused_mut, unused_variables)]
                let mut win = uv_pencere!($tam, ana, bx);
                let cur_rows = &l8[of.o.1..of.o.1 + bh];
                if ystart > 0 {
                    let mut cur = satir4!(cur_rows, 0, of.o.0);
                    let ust_rows = &l8[of.ust.1 + bh_k..of.ust.1 + bh_k + 2];
                    let a = load_u8x16(chunk(&ust_rows[0], of.ust.0));
                    let b = if SY == 0 {
                        load_u8x16(chunk(&ust_rows[1], of.ust.0))
                    } else {
                        a
                    };
                    let mut top = _mm512_inserti32x4::<1>(_mm512_castsi128_si512(a), b);
                    if xstart > 0 {
                        let sol_rows = &l8[of.sol.1..of.sol.1 + 4];
                        cur = yatay_uv8!(cur, dword4!(sol_rows, 0, ox_s, 4), h_vec4);
                        let kose_rows = &l8[of.kose.1 + bh_k..of.kose.1 + bh_k + 2];
                        top = yatay_uv8!(top, dword4!(kose_rows, 0, of.kose.0 + bstep, 2), h_vec2);
                    }
                    let lo = _mm512_mulhrs_epi16(
                        _mm512_maddubs_epi16(w_v, _mm512_unpacklo_epi8(top, cur)),
                        rnd1024,
                    );
                    let hi = _mm512_mulhrs_epi16(
                        _mm512_maddubs_epi16(w_v, _mm512_unpackhi_epi8(top, cur)),
                        rnd1024,
                    );
                    let g = _mm512_mask_mov_epi8(cur, v_maske, _mm512_packs_epi16(lo, hi));
                    dortlu16!($tam, i0, lx0, 0usize, win, g);
                    i0 += 4 * stride;
                    lx0 += 4 * lstep;
                    y = 4;
                }
                if xstart > 0 {
                    let sol_rows = &l8[of.sol.1..of.sol.1 + bh];
                    while y + 4 <= bh {
                        let cur = satir4!(cur_rows, y, of.o.0);
                        let g = yatay_uv8!(cur, dword4!(sol_rows, y, ox_s, 4), h_vec4);
                        dortlu16!($tam, i0, lx0, y, win, g);
                        i0 += 4 * stride;
                        lx0 += 4 * lstep;
                        y += 4;
                    }
                } else {
                    while y + 4 <= bh {
                        let g = satir4!(cur_rows, y, of.o.0);
                        dortlu16!($tam, i0, lx0, y, win, g);
                        i0 += 4 * stride;
                        lx0 += 4 * lstep;
                        y += 4;
                    }
                }
                bx += bstep;
            }
        };
    }
    if (bh & 3) == 0 {
        if bh == bh_k && SY == 1 && Satirlar::<16, 16>::yeni(src, 0, stride).is_some() {
            uv_dongu!(true, 16);
        } else if bh == bh_k && SY == 0 && Satirlar::<32, 16>::yeni(src, 0, stride).is_some() {
            uv_dongu!(true, 32);
        } else {
            uv_dongu!(false, 16);
        }
    }
    while bx < pw {
        let bw = bstep.min(pw - bx);
        if overlap && bx != 0 {
            offsets[1] = offsets[0];
        }
        offsets[0][0] = scalar::get_random_number(8, &mut seed[0]);
        if ust_var {
            offsets[0][1] = scalar::get_random_number(8, &mut seed[1]);
        }
        let xstart = usize::from(overlap && bx != 0);
        let of = Ofsetler512::yeni(&offsets, 1, SY);
        fguv42x_kismi_adim::<SY, CSFL>(
            dst,
            src,
            stride,
            luma,
            luma_stride,
            data,
            scaling,
            lut,
            &of,
            bx,
            bw,
            0,
            bh,
            xstart,
            ystart,
            uv,
            is_id,
        );
        bx += bstep;
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
fn fguv_govde<const SX: usize, const SY: usize>(
    dst: &mut [u8],
    src: &[u8],
    stride: usize,
    data: &FilmGrainData,
    pw: usize,
    scaling: &[u8; OLCEKLEME_BOYU],
    lut: &GrainLut,
    l8o: Option<&GrainLut8>,
    bh: usize,
    row_num: usize,
    luma: &[u8],
    luma_stride: usize,
    uv: usize,
    is_id: bool,
) {
    macro_rules! cagri444 {
        ($csfl:literal, $pf:literal) => {
            fguv444_govde_ic::<$csfl, $pf>(
                dst,
                src,
                stride,
                data,
                pw,
                scaling,
                lut,
                l8o,
                bh,
                row_num,
                luma,
                luma_stride,
                uv,
                is_id,
            )
        };
    }
    macro_rules! cagri42x {
        ($csfl:literal, $pf:literal) => {
            fguv42x_govde_ic::<SY, $csfl, $pf>(
                dst,
                src,
                stride,
                data,
                pw,
                scaling,
                lut,
                l8o,
                bh,
                row_num,
                luma,
                luma_stride,
                uv,
                is_id,
            )
        };
    }
    let pf = pw >= ON_GETIR_ESIK;
    let csfl = data.chroma_scaling_from_luma;
    if SX == 0 {
        match (csfl, pf) {
            (true, true) => cagri444!(true, true),
            (true, false) => cagri444!(true, false),
            (false, true) => cagri444!(false, true),
            (false, false) => cagri444!(false, false),
        }
    } else {
        match (csfl, pf) {
            (true, true) => cagri42x!(true, true),
            (true, false) => cagri42x!(true, false),
            (false, true) => cagri42x!(false, true),
            (false, false) => cagri42x!(false, false),
        }
    }
}

#[inline(always)]
fn fgy_giris_ic(
    dst: &mut [u8],
    src: &[u8],
    stride: usize,
    data: &FilmGrainData,
    pw: usize,
    scaling: &[u8],
    grain_lut: &GrainLut,
    l8o: Option<&GrainLut8>,
    bh: usize,
    row_num: usize,
    bd: FgBitDepth,
) {
    let tablo = scaling.first_chunk::<OLCEKLEME_BOYU>();
    let Some(tablo) = tablo.filter(|_| {
        bd == FgBitDepth::B8 && fgy_sozlesmesi(dst.len(), src.len(), stride, pw, bh, data)
    }) else {
        fg_skaler_devri_say();
        let f = match bd {
            FgBitDepth::B8 => scalar::fgy_32x32xn::<8>,
            FgBitDepth::B10 => scalar::fgy_32x32xn::<10>,
            FgBitDepth::B12 => scalar::fgy_32x32xn::<12>,
        };
        return f(
            dst, src, stride, data, pw, scaling, grain_lut, bh, row_num, bd,
        );
    };
    // SAFETY: (1) ISA: bu işlevin adresi yalnız `Avx512IclToken` ile verilir
    // (`fgy_fn`); belirteç AVX512ICL (F/BW/VL/VBMI) tespiti + maske izninin
    // kanıtıdır. (2) sınır: `fgy_sozlesmesi` `src`/`dst`'nin `(bh−1)·stride + pw`
    // baytı kapsadığını ve `stride ≥ pw`'yi, `first_chunk` tablonun 256 baytını
    // garanti eder; kısmi genişlikler maskeli yükleme/saklama ile yalnız `bw`
    // bayta dokunur. (3) hizalama/takma ad: `dst` tek `&mut`, diğerleri `&`.
    unsafe {
        if pw >= ON_GETIR_ESIK {
            fgy_govde::<true>(
                dst, src, stride, data, pw, tablo, grain_lut, l8o, bh, row_num,
            )
        } else {
            fgy_govde::<false>(
                dst, src, stride, data, pw, tablo, grain_lut, l8o, bh, row_num,
            )
        }
    }
}

fn fgy_giris(
    dst: &mut [u8],
    src: &[u8],
    stride: usize,
    data: &FilmGrainData,
    pw: usize,
    scaling: &[u8],
    grain_lut: &GrainLut,
    bh: usize,
    row_num: usize,
    bd: FgBitDepth,
) {
    fgy_giris_ic(
        dst, src, stride, data, pw, scaling, grain_lut, None, bh, row_num, bd,
    );
}

/// Kare başına üretilmiş `i8` tabloyla `fgy` (bkz. [`grain8_uret`]).
fn fgy8_giris(
    dst: &mut [u8],
    src: &[u8],
    stride: usize,
    data: &FilmGrainData,
    pw: usize,
    scaling: &[u8],
    grain_lut: &GrainLut,
    l8: &GrainLut8,
    bh: usize,
    row_num: usize,
    bd: FgBitDepth,
) {
    fgy_giris_ic(
        dst,
        src,
        stride,
        data,
        pw,
        scaling,
        grain_lut,
        Some(l8),
        bh,
        row_num,
        bd,
    );
}

/// `fguv` girişlerinin ortak sözleşme + skaler devir denetimi.
fn fguv_on_denetim<'a>(
    dst: &[u8],
    src: &[u8],
    stride: usize,
    data: &FilmGrainData,
    pw: usize,
    scaling: &'a [u8],
    bh: usize,
    luma: &[u8],
    luma_stride: usize,
    uv: usize,
    sx: usize,
    sy: usize,
    bd: FgBitDepth,
) -> Option<&'a [u8; OLCEKLEME_BOYU]> {
    scaling.first_chunk::<OLCEKLEME_BOYU>().filter(|_| {
        bd == FgBitDepth::B8
            && fguv_sozlesmesi(
                dst.len(),
                src.len(),
                stride,
                pw,
                bh,
                luma.len(),
                luma_stride,
                uv,
                sx,
                sy,
                data,
            )
            && uv_katsayi_sozlesmesi(data, uv)
    })
}

#[inline(always)]
fn fguv_420_giris_ic(
    dst: &mut [u8],
    src: &[u8],
    stride: usize,
    data: &FilmGrainData,
    pw: usize,
    scaling: &[u8],
    grain_lut: &GrainLut,
    l8o: Option<&GrainLut8>,
    bh: usize,
    row_num: usize,
    luma: &[u8],
    luma_stride: usize,
    uv: usize,
    is_id: bool,
    bd: FgBitDepth,
) {
    let Some(tablo) = fguv_on_denetim(
        dst,
        src,
        stride,
        data,
        pw,
        scaling,
        bh,
        luma,
        luma_stride,
        uv,
        1,
        1,
        bd,
    ) else {
        fg_skaler_devri_say();
        let f = match bd {
            FgBitDepth::B8 => scalar::fguv_32x32xn_420::<8>,
            FgBitDepth::B10 => scalar::fguv_32x32xn_420::<10>,
            FgBitDepth::B12 => scalar::fguv_32x32xn_420::<12>,
        };
        return f(
            dst,
            src,
            stride,
            data,
            pw,
            scaling,
            grain_lut,
            bh,
            row_num,
            luma,
            luma_stride,
            uv,
            is_id,
            bd,
        );
    };
    // SAFETY: (1) ISA: bu işlevin adresi yalnız `Avx512IclToken` ile verilir
    // (`fguv_fn`); belirteç AVX512ICL (F/BW/VL/VBMI) tespiti + maske izninin
    // kanıtıdır. (2) sınır: `fguv_on_denetim` `src`/`dst` ve `luma` (4:2:0)
    // dilim sınırlarını, `uv < 2`'yi ve 256 baytlık ölçekleme tablosunu garanti
    // eder; kısmi genişlikler maskeli yükleme/saklama ile sınırlıdır.
    // (3) hizalama/takma ad: `dst` tek `&mut`, diğerleri `&`.
    unsafe {
        fguv_govde::<1, 1>(
            dst,
            src,
            stride,
            data,
            pw,
            tablo,
            grain_lut,
            l8o,
            bh,
            row_num,
            luma,
            luma_stride,
            uv,
            is_id,
        )
    }
}

#[inline(always)]
fn fguv_422_giris_ic(
    dst: &mut [u8],
    src: &[u8],
    stride: usize,
    data: &FilmGrainData,
    pw: usize,
    scaling: &[u8],
    grain_lut: &GrainLut,
    l8o: Option<&GrainLut8>,
    bh: usize,
    row_num: usize,
    luma: &[u8],
    luma_stride: usize,
    uv: usize,
    is_id: bool,
    bd: FgBitDepth,
) {
    let Some(tablo) = fguv_on_denetim(
        dst,
        src,
        stride,
        data,
        pw,
        scaling,
        bh,
        luma,
        luma_stride,
        uv,
        1,
        0,
        bd,
    ) else {
        fg_skaler_devri_say();
        let f = match bd {
            FgBitDepth::B8 => scalar::fguv_32x32xn_422::<8>,
            FgBitDepth::B10 => scalar::fguv_32x32xn_422::<10>,
            FgBitDepth::B12 => scalar::fguv_32x32xn_422::<12>,
        };
        return f(
            dst,
            src,
            stride,
            data,
            pw,
            scaling,
            grain_lut,
            bh,
            row_num,
            luma,
            luma_stride,
            uv,
            is_id,
            bd,
        );
    };
    // SAFETY: (1) ISA: bu işlevin adresi yalnız `Avx512IclToken` ile verilir
    // (`fguv_fn`); belirteç AVX512ICL (F/BW/VL/VBMI) tespiti + maske izninin
    // kanıtıdır. (2) sınır: `fguv_on_denetim` `src`/`dst` ve `luma` (4:2:2)
    // dilim sınırlarını, `uv < 2`'yi ve 256 baytlık ölçekleme tablosunu garanti
    // eder; kısmi genişlikler maskeli yükleme/saklama ile sınırlıdır.
    // (3) hizalama/takma ad: `dst` tek `&mut`, diğerleri `&`.
    unsafe {
        fguv_govde::<1, 0>(
            dst,
            src,
            stride,
            data,
            pw,
            tablo,
            grain_lut,
            l8o,
            bh,
            row_num,
            luma,
            luma_stride,
            uv,
            is_id,
        )
    }
}

fn fguv_420_giris(
    dst: &mut [u8],
    src: &[u8],
    stride: usize,
    data: &FilmGrainData,
    pw: usize,
    scaling: &[u8],
    grain_lut: &GrainLut,
    bh: usize,
    row_num: usize,
    luma: &[u8],
    luma_stride: usize,
    uv: usize,
    is_id: bool,
    bd: FgBitDepth,
) {
    fguv_420_giris_ic(
        dst,
        src,
        stride,
        data,
        pw,
        scaling,
        grain_lut,
        None,
        bh,
        row_num,
        luma,
        luma_stride,
        uv,
        is_id,
        bd,
    );
}

/// Kare başına üretilmiş `i8` tabloyla.
fn fguv8_420_giris(
    dst: &mut [u8],
    src: &[u8],
    stride: usize,
    data: &FilmGrainData,
    pw: usize,
    scaling: &[u8],
    grain_lut: &GrainLut,
    l8: &GrainLut8,
    bh: usize,
    row_num: usize,
    luma: &[u8],
    luma_stride: usize,
    uv: usize,
    is_id: bool,
    bd: FgBitDepth,
) {
    fguv_420_giris_ic(
        dst,
        src,
        stride,
        data,
        pw,
        scaling,
        grain_lut,
        Some(l8),
        bh,
        row_num,
        luma,
        luma_stride,
        uv,
        is_id,
        bd,
    );
}

fn fguv_422_giris(
    dst: &mut [u8],
    src: &[u8],
    stride: usize,
    data: &FilmGrainData,
    pw: usize,
    scaling: &[u8],
    grain_lut: &GrainLut,
    bh: usize,
    row_num: usize,
    luma: &[u8],
    luma_stride: usize,
    uv: usize,
    is_id: bool,
    bd: FgBitDepth,
) {
    fguv_422_giris_ic(
        dst,
        src,
        stride,
        data,
        pw,
        scaling,
        grain_lut,
        None,
        bh,
        row_num,
        luma,
        luma_stride,
        uv,
        is_id,
        bd,
    );
}

/// Kare başına üretilmiş `i8` tabloyla.
fn fguv8_422_giris(
    dst: &mut [u8],
    src: &[u8],
    stride: usize,
    data: &FilmGrainData,
    pw: usize,
    scaling: &[u8],
    grain_lut: &GrainLut,
    l8: &GrainLut8,
    bh: usize,
    row_num: usize,
    luma: &[u8],
    luma_stride: usize,
    uv: usize,
    is_id: bool,
    bd: FgBitDepth,
) {
    fguv_422_giris_ic(
        dst,
        src,
        stride,
        data,
        pw,
        scaling,
        grain_lut,
        Some(l8),
        bh,
        row_num,
        luma,
        luma_stride,
        uv,
        is_id,
        bd,
    );
}

#[inline(always)]
fn fguv_444_giris_ic(
    dst: &mut [u8],
    src: &[u8],
    stride: usize,
    data: &FilmGrainData,
    pw: usize,
    scaling: &[u8],
    grain_lut: &GrainLut,
    l8o: Option<&GrainLut8>,
    bh: usize,
    row_num: usize,
    luma: &[u8],
    luma_stride: usize,
    uv: usize,
    is_id: bool,
    bd: FgBitDepth,
) {
    let Some(tablo) = fguv_on_denetim(
        dst,
        src,
        stride,
        data,
        pw,
        scaling,
        bh,
        luma,
        luma_stride,
        uv,
        0,
        0,
        bd,
    ) else {
        fg_skaler_devri_say();
        let f = match bd {
            FgBitDepth::B8 => scalar::fguv_32x32xn_444::<8>,
            FgBitDepth::B10 => scalar::fguv_32x32xn_444::<10>,
            FgBitDepth::B12 => scalar::fguv_32x32xn_444::<12>,
        };
        return f(
            dst,
            src,
            stride,
            data,
            pw,
            scaling,
            grain_lut,
            bh,
            row_num,
            luma,
            luma_stride,
            uv,
            is_id,
            bd,
        );
    };
    // SAFETY: (1) ISA: bu işlevin adresi yalnız `Avx512IclToken` ile verilir
    // (`fguv_fn`); belirteç AVX512ICL (F/BW/VL/VBMI) tespiti + maske izninin
    // kanıtıdır. (2) sınır: `fguv_on_denetim` `src`/`dst` ve `luma` (4:4:4)
    // dilim sınırlarını, `uv < 2`'yi ve 256 baytlık ölçekleme tablosunu garanti
    // eder; kısmi genişlikler maskeli yükleme/saklama ile sınırlıdır.
    // (3) hizalama/takma ad: `dst` tek `&mut`, diğerleri `&`.
    unsafe {
        fguv_govde::<0, 0>(
            dst,
            src,
            stride,
            data,
            pw,
            tablo,
            grain_lut,
            l8o,
            bh,
            row_num,
            luma,
            luma_stride,
            uv,
            is_id,
        )
    }
}

fn fguv_444_giris(
    dst: &mut [u8],
    src: &[u8],
    stride: usize,
    data: &FilmGrainData,
    pw: usize,
    scaling: &[u8],
    grain_lut: &GrainLut,
    bh: usize,
    row_num: usize,
    luma: &[u8],
    luma_stride: usize,
    uv: usize,
    is_id: bool,
    bd: FgBitDepth,
) {
    fguv_444_giris_ic(
        dst,
        src,
        stride,
        data,
        pw,
        scaling,
        grain_lut,
        None,
        bh,
        row_num,
        luma,
        luma_stride,
        uv,
        is_id,
        bd,
    );
}

/// Kare başına üretilmiş `i8` tabloyla.
fn fguv8_444_giris(
    dst: &mut [u8],
    src: &[u8],
    stride: usize,
    data: &FilmGrainData,
    pw: usize,
    scaling: &[u8],
    grain_lut: &GrainLut,
    l8: &GrainLut8,
    bh: usize,
    row_num: usize,
    luma: &[u8],
    luma_stride: usize,
    uv: usize,
    is_id: bool,
    bd: FgBitDepth,
) {
    fguv_444_giris_ic(
        dst,
        src,
        stride,
        data,
        pw,
        scaling,
        grain_lut,
        Some(l8),
        bh,
        row_num,
        luma,
        luma_stride,
        uv,
        is_id,
        bd,
    );
}

/// `fgy_32x32xn` 8 bpc AVX512ICL yuvası (yalnız belirteçle; `SLOW_GATHER`'dan etkilenmez).
#[must_use]
pub fn fgy_fn(_icl: Avx512IclToken) -> FgyFn {
    fgy_giris
}

/// `fguv_32x32xn[düzen]` 8 bpc AVX512ICL yuvası (yalnız belirteçle; `SLOW_GATHER`'dan etkilenmez).
#[must_use]
pub fn fguv_fn(_icl: Avx512IclToken, duzen: usize) -> FguvFn {
    match duzen {
        0 => fguv_420_giris,
        1 => fguv_422_giris,
        _ => fguv_444_giris,
    }
}

/// 8 bpc tahıl tablosunu kare başına bir kez `i8` kopyaya çevirir.
fn grain8_uret_giris(lut: &GrainLut) -> alloc::boxed::Box<GrainLut8> {
    // SAFETY: (1) ISA: bu işlevin adresi yalnız `Avx512IclToken` ile verilir
    // (`grain8_uret_fn`); belirteç AVX512ICL (F/BW/VL/VBMI) tespiti + maske
    // izninin kanıtıdır. (2) sınır: `lut_i8` tabloyu sabit boyutlu dizi
    // sarmalayıcılarıyla (`chunk`/`chunk_mut`) okur ve yazar, denetimlidir.
    // (3) hizalama/takma ad: `lut` `&`, çıktı yeni sahipli dizidir.
    alloc::boxed::Box::new(unsafe { lut_i8(lut) })
}

/// Tahıl `i8` dönüşümü yuvası (yalnız belirteçle).
#[must_use]
pub fn grain8_uret_fn(_icl: Avx512IclToken) -> fn(&GrainLut) -> alloc::boxed::Box<GrainLut8> {
    grain8_uret_giris
}

/// Kare başına `i8` tabloyla `fgy` yuvası.
#[must_use]
pub fn fgy8_fn(_icl: Avx512IclToken) -> crate::dsp::fg::Fgy8Fn {
    fgy8_giris
}

/// Kare başına `i8` tabloyla `fguv` yuvaları (`0` = 4:2:0, `1` = 4:2:2, `2` = 4:4:4).
#[must_use]
pub fn fguv8_fn(_icl: Avx512IclToken, duzen: usize) -> crate::dsp::fg::Fguv8Fn {
    match duzen {
        0 => fguv8_420_giris,
        1 => fguv8_422_giris,
        _ => fguv8_444_giris,
    }
}
