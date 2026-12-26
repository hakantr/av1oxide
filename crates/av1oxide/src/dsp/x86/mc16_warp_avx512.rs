//! MC warp AVX512ICL çekirdekleri (16 bpc, 10/12 bit) — F4-MC e (P36):
//! `warp8x8`, `warp8x8t`.
//!
//! ## Sözleşme
//!
//! AVX2 gövdesinin sözleşmesi ([`super::mc16_warp`],
//! [`crate::dsp::mc::warp16_sozlesmesi`]): kaynak 15 satır × 30 bayt, hedef
//! 8 × 8, filtre indeksi `[0, 192]`. Satırlar **maskeli** yüklenir (30 bayt;
//! okuma bölgenin içinde biter). Yuva `SLOW_GATHER` bayrağı olan işlemcide
//! kurulmaz.
//!
//! ## Yöntem
//!
//! 8 bpc gövdesiyle aynı yapı ([`super::mc_warp_avx512`]): süzgeçler
//! `vpgatherdq` yerine ardışık tablo girişlerinden yazmaçta seçilir (`K` 8/32;
//! `7·|a|` ≥ 31744'te gather), ara satır çiftleri yazmaçta kalır, yatay ve dikey
//! tek işlevdedir ve iç içe sıralanır.
//!
//! - **Yatay** (iki satır bir zmm'de; 15. satır çifti satır 14'ü yineler):
//!   lane `(h, p)` (`h` satır, `p` çıktı paritesi) dword `i` = çıktı `x = 2i+p`
//!   için `(s[x+2j], s[x+2j+1])` ikilisi (`vpermw`), süzgeç ikilisi
//!   `(f_x[2j], f_x[2j+1])` ([`super::mc_warp_avx512::filtre_ikilisi256`], ×256),
//!   `vpdpwssds` (doygunluğa ulaşılmaz); `vpermd` sütun sırasını kurar;
//!   `(Σ + r·256) >> (7−ib+8)`, `vpmovsdw` (ara değer `[−6015, 22395]`, AVX2
//!   gövdesindeki gerekçe; ×256'da `|Σ| < 2^31`).
//! - **Dikey:** 8 bpc gövdesiyle ortak ([`super::mc_warp_avx512::warp_dikey_q`]);
//!   `warp8x8` `(Σ + r·256) >> (7+ib+8)`, `vpmovusdw` + `pminuw(bitdepth_max)`;
//!   `warp8x8t` `(Σ + 64·256) >> 15 − 8192`, `vpmovsdw`.

#![allow(unsafe_code)]
#![allow(clippy::too_many_arguments)]

use super::mc_warp::WARP_V256;
use super::mc_warp_avx512::{
    DIKEY_FILTRE, DIKEY_SIRA, INDEKS_EK, filtre_ikilisi256, permuta, warp_dikey_kur, warp_dikey_q,
    warp_pencere,
};
use super::mem::{
    chunk, chunk_mut, gather_i64x8_256, load_i16x32, load_u8_kz, load_u8x64, store_i16x8,
    store_u8x16,
};
use crate::cpu::Avx512IclToken;
use crate::dsp::mc::{Warp8x8Fn, Warp8x8tFn, skaler_devri_say, warp16_sozlesmesi};
use crate::dsp::scalar::mc as scalar;
use crate::frame::BitDepth;
use core::arch::x86_64::{
    _mm_cvtsi32_si128, _mm256_add_epi32, _mm256_castsi256_si128, _mm256_extracti128_si256,
    _mm256_min_epu16, _mm256_mullo_epi32, _mm256_set1_epi16, _mm256_set1_epi32, _mm256_setr_epi32,
    _mm256_srai_epi32, _mm512_add_epi32, _mm512_castsi256_si512, _mm512_castsi512_si256,
    _mm512_cvtsepi32_epi16, _mm512_cvtusepi32_epi16, _mm512_dpwssds_epi32,
    _mm512_extracti64x4_epi64, _mm512_inserti64x4, _mm512_max_epi32, _mm512_mullo_epi32,
    _mm512_permutexvar_epi16, _mm512_permutexvar_epi32, _mm512_set1_epi32, _mm512_setr_epi32,
    _mm512_setzero_si512, _mm512_sra_epi32, _mm512_srai_epi32, _mm512_sub_epi32,
};

/// `prep` ara değerinden çıkarılan sabit (dav1d `PREP_BIAS`, 16 bpc).
const PREP_BIAS: i32 = 8192;

/// `vpermw` dizinleri (yatay ikili `j`): word `w`, lane `(h, p)`, dword `i`,
/// sözcük `b` → satır `h`'nin pikseli `2i + p + 2j + b` (`16h +` piksel).
static YATAY_SIRA: [[i16; 32]; 4] = [yatay_sira(0), yatay_sira(1), yatay_sira(2), yatay_sira(3)];

const fn yatay_sira(j: usize) -> [i16; 32] {
    let mut m = [0i16; 32];
    let mut w = 0;
    while w < 32 {
        let serit = w / 8;
        let (h, p) = (serit / 2, serit % 2);
        let (i, b) = ((w % 8) / 2, w % 2);
        m[w] = (16 * h + 2 * i + p + 2 * j + b) as i16;
        w += 1;
    }
    m
}

/// `vpermt2b` dizinleri (yatay filtre ikilisi `j`): dword (lane `(h, p)`, `i`)
/// bayt 1 = `f_x[2j]`, bayt 3 = `f_x[2j+1]` (`x = 2i + p`; `h = 1` ikinci
/// kaynak, +64).
static YATAY_FILTRE: [[u8; 64]; 4] = [
    yatay_filtre(0),
    yatay_filtre(1),
    yatay_filtre(2),
    yatay_filtre(3),
];

const fn yatay_filtre(j: usize) -> [u8; 64] {
    let mut m = [0u8; 64];
    let mut q = 0;
    while q < 64 {
        let d = q / 4;
        let serit = d / 4;
        let (h, p) = (serit / 2, serit % 2);
        let x = 2 * (d % 4) + p;
        m[q] = match q % 4 {
            1 => (64 * h + 8 * x + 2 * j) as u8,
            3 => (64 * h + 8 * x + 2 * j + 1) as u8,
            _ => 0,
        };
        q += 1;
    }
    m
}

/// `vpermd`: lane `(h, p)` dword `i` (çıktı `2i + p`) → satır `h` sütun sırası.
static SUTUN_SIRA: [u8; 16] = {
    let mut m = [0u8; 16];
    let mut k = 0;
    while k < 16 {
        let (h, x) = (k / 8, k % 8);
        m[k] = (4 * (2 * h + x % 2) + x / 2) as u8;
        k += 1;
    }
    m
};

/// Warp gövdesi: `T = false` → `warp8x8` (`u16` piksel), `true` → `warp8x8t`.
/// Süzgeç seçim kademeleri `KH` (yatay, satır başına) ve `KV` (dikey): 8, 32 ya da
/// 0 (`vpgatherdq`); eşikler `7·|a|`, `7·|c|` < 7168 / < 31744.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
fn warp16_govde<const T: bool>(
    dst: &mut [u8],
    tmp: &mut [i16],
    ds: usize,
    src: &[u8],
    ss: usize,
    abcd: &[i16; 4],
    mx: i32,
    my: i32,
    bitdepth_max: u16,
) {
    macro_rules! dikey_sec {
        ($kh:literal) => {{
            let kc = 7 * i32::from(abcd[2]).abs();
            if kc < 7168 {
                govde16::<$kh, 8>(T, dst, tmp, ds, src, ss, abcd, mx, my, bitdepth_max)
            } else if kc < 31744 {
                govde16::<$kh, 32>(T, dst, tmp, ds, src, ss, abcd, mx, my, bitdepth_max)
            } else {
                govde16::<$kh, 0>(T, dst, tmp, ds, src, ss, abcd, mx, my, bitdepth_max)
            }
        }};
    }
    let ka = 7 * i32::from(abcd[0]).abs();
    if ka < 7168 {
        dikey_sec!(8)
    } else if ka < 31744 {
        dikey_sec!(32)
    } else {
        dikey_sec!(0)
    }
}

/// Tek birleşim.
///
/// - **Yatay:** iki satır bir zmm'de (15. satır çifti satır 14'ü yineler): lane
///   `(h, p)` dword `i` = çıktı `x = 2i+p` için `(s[x+2j], s[x+2j+1])` ikilisi
///   (`vpermw`), süzgeç ikilisi tablodan yazmaçta seçilen qword'lerden
///   (`KH > 0`, [`permuta`]; yoksa `vpgatherdq`), ×256 (`f << 8`, işaret
///   genişletme yok); `(Σ + r) >> (sh + 8)`. Ara satır çiftleri yazmaçta kalır
///   (`[__m256i; 8]`; bellekten 64 baytlık yükleme iki saklamayı kapsayıp
///   yazma→yükleme iletimini bozuyordu).
/// - **Dikey:** 8 bpc ile ortak ([`warp_dikey`]).
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
#[inline(never)]
fn govde16<const KH: usize, const KV: usize>(
    t_cikti: bool,
    dst: &mut [u8],
    tmp: &mut [i16],
    ds: usize,
    src: &[u8],
    ss: usize,
    abcd: &[i16; 4],
    mx: i32,
    my: i32,
    bitdepth_max: u16,
) {
    let ib = if bitdepth_max == 4095 { 2 } else { 4 };
    let sh_h = 7 - ib;
    // Kaynak: 14 satır adımı + 30 bayt; tek denetim, satır başına denetim yok.
    assert!(ss < 1 << 40);
    let src = &src[..14 * ss + 30];
    let (a, b) = (i32::from(abcd[0]), i32::from(abcd[1]));
    let xa = _mm256_mullo_epi32(
        _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7),
        _mm256_set1_epi32(a),
    );
    let alt = (7 * a).min(0);
    let zs0 = load_i16x32(&YATAY_SIRA[0]);
    let zs1 = load_i16x32(&YATAY_SIRA[1]);
    let zs2 = load_i16x32(&YATAY_SIRA[2]);
    let zs3 = load_i16x32(&YATAY_SIRA[3]);
    let g0 = load_u8x64(&YATAY_FILTRE[0]);
    let g1 = load_u8x64(&YATAY_FILTRE[1]);
    let g2 = load_u8x64(&YATAY_FILTRE[2]);
    let g3 = load_u8x64(&YATAY_FILTRE[3]);
    let s = SUTUN_SIRA.map(i32::from);
    let sira = _mm512_setr_epi32(
        s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7], s[8], s[9], s[10], s[11], s[12], s[13],
        s[14], s[15],
    );
    let yuv_h = _mm512_set1_epi32(1 << (sh_h + 7));
    let sh = _mm_cvtsi32_si128(sh_h + 8);
    let t0 = mx + INDEKS_EK;
    // Satır `$r` süzgeci (8 qword): `t = mx + r·b`.
    macro_rules! suzgec {
        ($r:expr) => {{
            let t = t0 + b * ($r as i32);
            let ix = _mm256_srai_epi32::<10>(_mm256_add_epi32(xa, _mm256_set1_epi32(t)));
            if KH > 0 {
                permuta::<KH>((t + alt) >> 10, ix)
            } else {
                gather_i64x8_256(&WARP_V256, ix)
            }
        }};
    }
    // Çift `$q`: satırlar `2q`, `2q+1` (son çiftte ikincisi satır 14).
    macro_rules! cift {
        ($q:literal) => {{
            let (r0, r1): (usize, usize) = (2 * $q, if $q == 7 { 14 } else { 2 * $q + 1 });
            let f0 = suzgec!(r0);
            let f1 = suzgec!(r1);
            let v = _mm512_inserti64x4::<1>(
                load_u8_kz::<30>(chunk(src, r0 * ss)),
                _mm512_castsi512_si256(load_u8_kz::<30>(chunk(src, r1 * ss))),
            );
            let acc = _mm512_dpwssds_epi32(
                yuv_h,
                _mm512_permutexvar_epi16(zs0, v),
                filtre_ikilisi256(f0, g0, f1),
            );
            let acc = _mm512_dpwssds_epi32(
                acc,
                _mm512_permutexvar_epi16(zs1, v),
                filtre_ikilisi256(f0, g1, f1),
            );
            let acc = _mm512_dpwssds_epi32(
                acc,
                _mm512_permutexvar_epi16(zs2, v),
                filtre_ikilisi256(f0, g2, f1),
            );
            let acc = _mm512_dpwssds_epi32(
                acc,
                _mm512_permutexvar_epi16(zs3, v),
                filtre_ikilisi256(f0, g3, f1),
            );
            _mm512_cvtsepi32_epi16(_mm512_sra_epi32(_mm512_permutexvar_epi32(sira, acc), sh))
        }};
    }
    let sh_v = if t_cikti { 7 } else { 7 + ib };
    let yuv_v = _mm512_set1_epi32(1 << (sh_v + 7));
    let (c, d, xc) = warp_dikey_kur!(abcd);
    let zs = load_i16x32(&DIKEY_SIRA);
    // Yatay çiftler ile dikey pencereler/çıkışlar iç içe: çıkış çifti `q` çiftler
    // `0..q+4`'e dayanır; böylece en çok 4 pencere + 1 çift canlı kalır (yazmaç
    // taşması yazma→yükleme iletimini bozuyordu).
    let m0 = cift!(0);
    let m1 = cift!(1);
    let z0 = warp_pencere!(zs, m0, m1);
    let m2 = cift!(2);
    let z1 = warp_pencere!(zs, m1, m2);
    let m3 = cift!(3);
    let z2 = warp_pencere!(zs, m2, m3);
    let m4 = cift!(4);
    let z3 = warp_pencere!(zs, m3, m4);
    let t0q = warp_dikey_q!(KV, xc, c, d, my, yuv_v, 0, z0, z1, z2, z3);
    let m5 = cift!(5);
    let z4 = warp_pencere!(zs, m4, m5);
    let t1q = warp_dikey_q!(KV, xc, c, d, my, yuv_v, 1, z1, z2, z3, z4);
    let m6 = cift!(6);
    let z5 = warp_pencere!(zs, m5, m6);
    let t2q = warp_dikey_q!(KV, xc, c, d, my, yuv_v, 2, z2, z3, z4, z5);
    let m7 = cift!(7);
    let z6 = warp_pencere!(zs, m6, m7);
    let t3q = warp_dikey_q!(KV, xc, c, d, my, yuv_v, 3, z3, z4, z5, z6);
    let toplam = [t0q, t1q, t2q, t3q];
    let sh_v = _mm_cvtsi32_si128(sh_v + 8);
    let bias = _mm512_set1_epi32(PREP_BIAS);
    let max = _mm256_set1_epi16(bitdepth_max as i16);
    for (q, s) in toplam.into_iter().enumerate() {
        let y = 2 * q;
        let v = _mm512_sra_epi32(s, sh_v);
        if t_cikti {
            let p = _mm512_cvtsepi32_epi16(_mm512_sub_epi32(v, bias));
            store_i16x8(chunk_mut(tmp, y * ds), _mm256_castsi256_si128(p));
            store_i16x8(
                chunk_mut(tmp, (y + 1) * ds),
                _mm256_extracti128_si256::<1>(p),
            );
        } else {
            let p = _mm512_cvtusepi32_epi16(_mm512_max_epi32(v, _mm512_setzero_si512()));
            let p = _mm256_min_epu16(p, max);
            store_u8x16(chunk_mut(dst, y * ds), _mm256_castsi256_si128(p));
            store_u8x16(
                chunk_mut(dst, (y + 1) * ds),
                _mm256_extracti128_si256::<1>(p),
            );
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

fn warp8x8_16_giris(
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
    if !warp16_sozlesmesi(src.len(), ss, abcd, mx, my, dst.len(), ds, 2, bd, bdmax) {
        skaler_devri_say();
        return skaler!(bd, warp8x8(dst, ds, src, ss, abcd, mx, my, bd, bdmax));
    }
    // SAFETY: (1) ISA: bu işlevin adresi yalnız `Avx512IclToken` ile verilir
    // (`warp8x8_fn`); belirteç AVX512ICL (VBMI, VNNI dahil) tespitinin
    // kanıtıdır. (2) sınır: `warp16_sozlesmesi` kaynak bölgesini (15 satır × 30
    // bayt, `MC_KUYRUK`), hedefte 8 satır × 16 baytı ve filtre indeksinin
    // `[0, 192]` aralığını kapsar; toplama dizinleri ayrıca denetlenir. (3)
    // hizalama/takma ad: `dst` tek `&mut`, `src` `&`.
    unsafe { warp16_govde::<false>(dst, &mut [], ds, src, ss, abcd, mx, my, bdmax) }
}

fn warp8x8t_16_giris(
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
    if !warp16_sozlesmesi(src.len(), ss, abcd, mx, my, tmp.len(), ts, 1, bd, bdmax) {
        skaler_devri_say();
        return skaler!(bd, warp8x8t(tmp, ts, src, ss, abcd, mx, my, bd, bdmax));
    }
    // SAFETY: (1) ISA: bu işlevin adresi yalnız `Avx512IclToken` ile verilir
    // (`warp8x8t_fn`); belirteç AVX512ICL tespitinin kanıtıdır. (2) sınır:
    // `warp16_sozlesmesi` kaynak bölgesini, `tmp`'de 8 satır × 8 öğeyi ve filtre
    // indeksini kapsar; toplama dizinleri ayrıca denetlenir. (3) hizalama/takma
    // ad: `tmp` tek `&mut`, `src` `&`.
    unsafe { warp16_govde::<true>(&mut [], tmp, ts, src, ss, abcd, mx, my, bdmax) }
}

/// 16 bpc `warp8x8` AVX512ICL yuvası (yalnız belirteçle).
#[must_use]
pub fn warp8x8_fn(_avx512: Avx512IclToken) -> Warp8x8Fn {
    warp8x8_16_giris
}

/// 16 bpc `warp8x8t` AVX512ICL yuvası (yalnız belirteçle).
#[must_use]
pub fn warp8x8t_fn(_avx512: Avx512IclToken) -> Warp8x8tFn {
    warp8x8t_16_giris
}
