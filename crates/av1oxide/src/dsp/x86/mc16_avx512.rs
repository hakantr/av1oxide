//! MC 16 bpc (10/12 bit) AVX512ICL `put`/`prep` çekirdekleri — F4-MC e (P36):
//! `mc[0..9]`, `mct[0..9]`.
//!
//! ## Sözleşme
//!
//! AVX2 gövdesinin sözleşmesi ([`super::mc16`]): girişte O(1)
//! [`crate::dsp::mc::simd16_sozlesmesi`]; sözleşme dışı girdi skalere devreder
//! ve sayılır. Aynı giriş, aynı denetimden sonra `w < 16` bloklarını, `put` kopyasını ve
//! `w = 16` `prep` kopyasını AVX2 gövdesine verir. `w ≥ 16` şeritleri satır başına 24 piksel okur
//! (bölgeden bir piksel fazla: 2 bayt ≤ `MC_KUYRUK`; çıktıya karışmaz); yazma yalnız `h` satır
//! × `w` piksel.
//!
//! ## Yöntem
//!
//! AVX2 gövdesinin yöntemi 512 bitte: şerit 16 sütun × 2 satır, satır başına bir 256 bitlik yarı.
//! Süzgeç tap sınıfına göre 2, 4, 6 ya da 8 tap koşar; dikey geçişte satır ikilisi bir kez açılıp
//! katıldığı bütün çıktı satır çiftlerine birikir, ara satır belleğe yazılmaz. Çarpma ve toplama
//! `vpdpwssds` ile birleşiktir (toplamlar `i32`'den çok küçük, doygunluk oluşmaz; doygunluksuz biçimi
//! LLVM genel hedefte çarpma ve toplamaya böler). Ölçek ve yuvarlama AVX2 gövdesiyle aynıdır.

#![forbid(unsafe_code)]
#![allow(clippy::too_many_arguments)]

use super::mc::BILIN;
use super::mc16::{self as avx2, Hedef, Is, Tap, katsayi, satir_cifti};
use super::mem::{
    chunk, chunk_mut, load_u8x32, load_u8x64, store_i16x16, store_i16x32, store_u8x32,
};
use crate::cpu::Avx512IclToken;
use crate::dsp::mc::{Filter2d, McPrepFn, McPutFn};
use core::arch::x86_64::{
    __m256i, __m512i, _mm_cvtsi32_si128, _mm_set1_epi16, _mm256_castsi256_si128,
    _mm256_setzero_si256, _mm512_alignr_epi8, _mm512_broadcast_i32x4, _mm512_castsi256_si512,
    _mm512_castsi512_si256, _mm512_dpwssds_epi32, _mm512_extracti64x4_epi64, _mm512_inserti64x4,
    _mm512_mask_blend_epi16, _mm512_max_epi16, _mm512_min_epi16, _mm512_min_epu16,
    _mm512_packs_epi32, _mm512_packus_epi32, _mm512_set1_epi16, _mm512_set1_epi32,
    _mm512_setzero_si512, _mm512_shuffle_epi32, _mm512_shuffle_i64x2, _mm512_sll_epi16,
    _mm512_slli_epi32, _mm512_srai_epi32, _mm512_srli_epi32, _mm512_sub_epi16,
    _mm512_unpackhi_epi16, _mm512_unpacklo_epi16,
};

/// `prep` ara değerinden çıkarılan sabit (dav1d `PREP_BIAS`, 16 bpc).
const PREP_BIAS: i32 = 8192;

// ---------------------------------------------------------------------------
// Giriş
// ---------------------------------------------------------------------------

/// Yol seçimi (`w ≥ 16`; ölçek ve yuvarlama türetimi AVX2 gövdesiyle aynı). Süzgeç türleri (`fh`,
/// `fv`) değerdir: her çekirdek ikilide `PREP` başına bir kez bulunur.
#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
#[inline(never)]
pub(super) fn govde<const PREP: bool>(
    hd: &mut Hedef<'_>,
    src: &[u8],
    ss: usize,
    w: usize,
    h: usize,
    fh: usize,
    fv: usize,
    mx: u8,
    my: u8,
    bitdepth_max: u16,
) {
    let on_iki = bitdepth_max == 4095;
    let ib = if on_iki { 2 } else { 4 };
    if mx == 0 && my == 0 {
        return kopya::<PREP>(hd, src, ss, w, h, ib);
    }
    // Ara geçiş 10 bitte `>> 2` yerine `·4 >> 4`; iki boyutlu `put` dikey 12 bitte `>> 8` yerine
    // `·4 >> 10`.
    let (kat_ara, kat_son) = if on_iki { (1, 4) } else { (4, 1) };
    let bias = PREP_BIAS << 4;
    let mut d = Is {
        ss: u32::try_from(ss).expect("satır adımı"),
        w,
        h,
        kh: _mm256_setzero_si256(),
        kv: _mm256_setzero_si256(),
        rh: 0,
        rv: 0,
        max: bitdepth_max as i16,
    };
    if my == 0 {
        // `put`: (Σ + r_ara + (r_ib << sh_ara)) >> 6 ; `prep`: (Σ + r_ara) >> sh_ara − bias.
        let (kat, r) = match (PREP, on_iki) {
            (true, _) => (kat_ara, 8 - bias),
            (_, true) => (1, 40),
            _ => (1, 34),
        };
        let tap;
        (tap, d.kh) = katsayi(fh, w, mx, _mm_set1_epi16(kat));
        d.rh = r;
        return match tap {
            Tap::Iki => yol_h::<PREP, 1, 3>(hd, src, &d),
            Tap::Dort | Tap::Alti => yol_h::<PREP, 3, 1>(hd, src, &d),
            Tap::Sekiz => yol_h::<PREP, 4, 0>(hd, src, &d),
        };
    }
    if mx == 0 {
        // `put`: (Σ + 32) >> 6 ; `prep`: (Σ + r_ara) >> sh_ara − bias.
        let (kat, r) = if PREP { (kat_ara, 8 - bias) } else { (1, 32) };
        let tap;
        (tap, d.kv) = katsayi(fv, h, my, _mm_set1_epi16(kat));
        d.rv = r;
        return match tap {
            Tap::Iki => yol_v::<PREP, 1, 3>(hd, src, &d),
            Tap::Dort => yol_v::<PREP, 2, 2>(hd, src, &d),
            Tap::Alti => yol_v::<PREP, 3, 1>(hd, src, &d),
            Tap::Sekiz => yol_v::<PREP, 4, 0>(hd, src, &d),
        };
    }
    // `put`: (Σ + r) >> (6 + ib), `prep`: (Σ + 32) >> 6 − bias. Tap toplamı 64 olduğundan `put`
    // yuvarlaması ve `prep` payı yatay geçişin yuvarlamasına katılır.
    let (th, tv);
    (th, d.kh) = katsayi(fh, w, mx, _mm_set1_epi16(kat_ara));
    (tv, d.kv) = katsayi(fv, h, my, _mm_set1_epi16(if PREP { 1 } else { kat_son }));
    if PREP {
        (d.rh, d.rv) = (8 - bias, 32);
    } else {
        d.rh = 8 + ((1 << (ib - 1)) << 4);
    }
    match (th, tv) {
        (Tap::Iki, _) => yol_hv::<PREP, 1, 3, 1, 3>(hd, src, &d),
        (Tap::Sekiz, Tap::Dort) => yol_hv::<PREP, 4, 0, 2, 2>(hd, src, &d),
        (Tap::Sekiz, Tap::Sekiz) => yol_hv::<PREP, 4, 0, 4, 0>(hd, src, &d),
        (Tap::Sekiz, _) => yol_hv::<PREP, 4, 0, 3, 1>(hd, src, &d),
        (_, Tap::Dort) => yol_hv::<PREP, 3, 1, 2, 2>(hd, src, &d),
        (_, Tap::Sekiz) => yol_hv::<PREP, 3, 1, 4, 0>(hd, src, &d),
        _ => yol_hv::<PREP, 3, 1, 3, 1>(hd, src, &d),
    }
}

// ---------------------------------------------------------------------------
// Ortak yardımcılar
// ---------------------------------------------------------------------------

/// Bir satırın şeritte okunan bölgesi: 24 piksel (16 çıktı × 8 tap = 23; son piksel çıktıya karışmaz).
const PENCERE16: usize = 48;

/// İki satırın aynı sütunundan 16'şar piksel: `[a | b]`.
#[target_feature(enable = "avx512f,avx512bw")]
#[inline]
fn yukle2(a: &[u8; 32], b: &[u8; 32]) -> __m512i {
    _mm512_inserti64x4::<1>(_mm512_castsi256_si512(load_u8x32(a)), load_u8x32(b))
}

/// Tap ikilileri ayrı ayrı bütün dword'lere yayılmış.
#[target_feature(enable = "avx512f,avx512bw")]
#[inline]
fn kat512(k: __m256i) -> [__m512i; 4] {
    let k = _mm512_broadcast_i32x4(_mm256_castsi256_si128(k));
    [
        _mm512_shuffle_epi32::<0x00>(k),
        _mm512_shuffle_epi32::<0x55>(k),
        _mm512_shuffle_epi32::<0xAA>(k),
        _mm512_shuffle_epi32::<0xFF>(k),
    ]
}

/// `B / 2` piksel sağa kayık pencere: `v0` şerit `L`'de piksel `8L..8L + 7`, `v1` `8L + 8..8L + 15`.
#[target_feature(enable = "avx512f,avx512bw")]
#[inline]
fn kayik(v0: __m512i, v1: __m512i, b: usize) -> __m512i {
    match b {
        0 => v0,
        2 => _mm512_alignr_epi8::<2>(v1, v0),
        4 => _mm512_alignr_epi8::<4>(v1, v0),
        6 => _mm512_alignr_epi8::<6>(v1, v0),
        8 => _mm512_alignr_epi8::<8>(v1, v0),
        10 => _mm512_alignr_epi8::<10>(v1, v0),
        12 => _mm512_alignr_epi8::<12>(v1, v0),
        _ => _mm512_alignr_epi8::<14>(v1, v0),
    }
}

/// İki satırın 16'şar çıktısının yatay tap toplamları + `r`: çift çıktılar `x + S + 2i`, tek
/// çıktılar `x + S + 2i + 1` piksel ofsetinden (`dword j` = çıktı `2j` / `2j + 1`). Pencereler satır
/// başına iki yüklemeden kaydırılarak türetilir (her ofsetten yükleme önbellek satırını kesiyordu).
#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
#[inline]
fn yatay_toplam<const P: usize, const S: usize>(
    a: &[u8; PENCERE16],
    b: &[u8; PENCERE16],
    k: &[__m512i; 4],
    r: __m512i,
) -> (__m512i, __m512i) {
    let (v0, v1) = (
        yukle2(chunk(a, 0), chunk(b, 0)),
        yukle2(chunk(a, 16), chunk(b, 16)),
    );
    let (mut cift, mut tek) = (r, r);
    for (i, ki) in k.iter().enumerate().take(P) {
        let o = 2 * (S + 2 * i);
        cift = _mm512_dpwssds_epi32(cift, kayik(v0, v1, o), *ki);
        tek = _mm512_dpwssds_epi32(tek, kayik(v0, v1, o + 2), *ki);
    }
    (cift, tek)
}

/// Yatay ara satır çifti (`i16`, sıralı 16'şar değer): çift toplamların 4..20. bitleri düşük
/// sözcüğe, tek toplamların aynı bitleri yüksek sözcüğe (ara değer `i16`'ya sığar).
#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
#[inline]
fn yatay_ara<const P: usize, const S: usize>(
    a: &[u8; PENCERE16],
    b: &[u8; PENCERE16],
    k: &[__m512i; 4],
    r: __m512i,
) -> __m512i {
    let (cift, tek) = yatay_toplam::<P, S>(a, b, k, r);
    _mm512_mask_blend_epi16(
        0xAAAA_AAAA,
        _mm512_srli_epi32::<4>(cift),
        _mm512_slli_epi32::<12>(tek),
    )
}

/// Dikey süzgecin birikimi: satır ikilisi `q` (çıktı satırı `y`'nin son tap ikilisi) `P` çıktı satır
/// çiftine katılır; dönen değer `y` (ve üst yarıda `y + 1`) için tamamlanmış toplamdır. `b[i]`:
/// `y + 2(i + 1)` çıktısının şimdiye kadarki toplamı; `r` yuvarlaması toplamın başlangıcıdır.
#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
#[inline]
fn biriktir<const P: usize>(
    b: &mut [__m512i; 3],
    q: __m512i,
    k: &[__m512i; 4],
    r: __m512i,
) -> __m512i {
    if P == 1 {
        return _mm512_dpwssds_epi32(r, q, k[0]);
    }
    let cikti = _mm512_dpwssds_epi32(b[0], q, k[P - 1]);
    for i in 0..P - 2 {
        b[i] = _mm512_dpwssds_epi32(b[i + 1], q, k[P - 2 - i]);
    }
    b[P - 2] = _mm512_dpwssds_epi32(r, q, k[0]);
    cikti
}

/// `[önceki çiftin üst satırı | bu çiftin alt satırı]`: `v`'nin bir satır yukarısı.
#[target_feature(enable = "avx512f,avx512bw")]
#[inline]
fn bir_ust(onceki: __m512i, v: __m512i) -> __m512i {
    _mm512_shuffle_i64x2::<0b01_00_11_10>(onceki, v)
}

/// Son kaydırma ve paketleme: `put` `packusdw` + `pminuw(max)`, `prep` `packssdw` (`− PREP_BIAS`
/// yuvarlamanın içindedir).
#[target_feature(enable = "avx512f,avx512bw")]
#[inline]
fn paketle<const PREP: bool, const KAY: u32>(lo: __m512i, hi: __m512i, max: __m512i) -> __m512i {
    let (lo, hi) = (_mm512_srai_epi32::<KAY>(lo), _mm512_srai_epi32::<KAY>(hi));
    if PREP {
        _mm512_packs_epi32(lo, hi)
    } else {
        _mm512_min_epu16(_mm512_packus_epi32(lo, hi), max)
    }
}

/// `v`'nin iki yarısını `y` ve `y + 1` satırlarının `x..x + 16` çıktılarına yazar.
#[target_feature(enable = "avx512f,avx512bw")]
#[inline]
fn yaz16<const PREP: bool>(hd: &mut Hedef<'_>, w: usize, x: usize, y: usize, v: __m512i) {
    let (a, b) = (_mm512_castsi512_si256(v), _mm512_extracti64x4_epi64::<1>(v));
    if PREP {
        let t = &mut hd.tmp[y * w + x..][..w + 16];
        store_i16x16(chunk_mut(t, 0), a);
        store_i16x16(chunk_mut(t, w), b);
    } else {
        let t = &mut hd.dst[y * hd.ds + 2 * x..][..hd.ds + 32];
        store_u8x32(chunk_mut(t, 0), a);
        store_u8x32(chunk_mut(t, hd.ds), b);
    }
}

// ---------------------------------------------------------------------------
// Yollar (`w ≥ 16`)
// ---------------------------------------------------------------------------

/// Kopya: `put` satır başına 32 baytlık parçalar, `prep` `(p << ib) − 8192` (64 bayt).
#[target_feature(enable = "avx512f,avx512bw")]
fn kopya<const PREP: bool>(hd: &mut Hedef<'_>, src: &[u8], ss: usize, w: usize, h: usize, ib: i32) {
    let ibv = _mm_cvtsi32_si128(ib);
    let bias = _mm512_set1_epi16(PREP_BIAS as i16);
    for y in 0..h {
        let s0 = (y + 3) * ss + 6;
        let mut x = 0;
        if PREP {
            let o = y * w;
            while x < w {
                let v = _mm512_sll_epi16(load_u8x64(chunk(src, s0 + 2 * x)), ibv);
                store_i16x32(chunk_mut(hd.tmp, o + x), _mm512_sub_epi16(v, bias));
                x += 32;
            }
        } else {
            // 32 baytlık parçalar (16 piksel): bellek bağlı kopyada 64 baytlık
            // saklamalar satır başına daha çok önbellek satırı sınırı aşıyordu (P36
            // hücre ölçümü: `w` 64/128'de AVX2'den %10 yavaş).
            let d0 = y * hd.ds;
            while x < w {
                store_u8x32(
                    chunk_mut(hd.dst, d0 + 2 * x),
                    load_u8x32(chunk(src, s0 + 2 * x)),
                );
                x += 16;
            }
        }
    }
}

/// Yalnız yatay: 16 sütunluk şerit × 2 satır; dolgu satırı `y + 3`.
#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
#[inline(never)]
fn yol_h<const PREP: bool, const P: usize, const S: usize>(hd: &mut Hedef<'_>, src: &[u8], d: &Is) {
    let (ss, w, h) = (d.ss as usize, d.w, d.h);
    let k = kat512(d.kh);
    let r = _mm512_set1_epi32(d.rh);
    let (sifir, max) = (_mm512_setzero_si512(), _mm512_set1_epi16(d.max));
    for y in (0..h).step_by(2) {
        let o = (y + 3) * ss;
        for x in (0..w).step_by(16) {
            let (a, b) = satir_cifti(src, o + 2 * x, ss);
            let v = if PREP {
                yatay_ara::<P, S>(a, b, &k, r)
            } else {
                let (cift, tek) = yatay_toplam::<P, S>(a, b, &k, r);
                let v = _mm512_mask_blend_epi16(
                    0xAAAA_AAAA,
                    _mm512_srli_epi32::<6>(cift),
                    _mm512_slli_epi32::<10>(tek),
                );
                _mm512_min_epi16(_mm512_max_epi16(v, sifir), max)
            };
            yaz16::<PREP>(hd, w, x, y, v);
        }
    }
}

/// Yalnız dikey: dolgu sütunu `x + 3`; 16 sütunluk şeritler aşağı doğru ikişer satır yürür, satır
/// ikilileri bir kez açılıp [`biriktir`] ile `P` çıktıya katılır.
#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
#[inline(never)]
fn yol_v<const PREP: bool, const P: usize, const S: usize>(hd: &mut Hedef<'_>, src: &[u8], d: &Is) {
    let (ss, w, h) = (d.ss as usize, d.w, d.h);
    let k = kat512(d.kv);
    let (r, max) = (_mm512_set1_epi32(d.rv), _mm512_set1_epi16(d.max));
    for x in (0..w).step_by(16) {
        let mut o = S * ss + 2 * (x + 3);
        let mut onceki = yukle2(chunk(src, o), chunk(src, o));
        o += ss;
        let (mut bl, mut bh) = ([r; 3], [r; 3]);
        for _ in 1..P {
            let (a, b) = satir_cifti(src, o, ss);
            let v = yukle2(a, b);
            o += 2 * ss;
            let ust = bir_ust(onceki, v);
            onceki = v;
            biriktir::<P>(&mut bl, _mm512_unpacklo_epi16(ust, v), &k, r);
            biriktir::<P>(&mut bh, _mm512_unpackhi_epi16(ust, v), &k, r);
        }
        for y in (0..h).step_by(2) {
            let (a, b) = satir_cifti(src, o, ss);
            let v = yukle2(a, b);
            o += 2 * ss;
            let ust = bir_ust(onceki, v);
            onceki = v;
            let lo = biriktir::<P>(&mut bl, _mm512_unpacklo_epi16(ust, v), &k, r);
            let hi = biriktir::<P>(&mut bh, _mm512_unpackhi_epi16(ust, v), &k, r);
            let v = if PREP {
                paketle::<PREP, 4>(lo, hi, max)
            } else {
                paketle::<PREP, 6>(lo, hi, max)
            };
            yaz16::<PREP>(hd, w, x, y, v);
        }
    }
}

/// İki boyutlu: 16 sütunluk şeritler aşağı doğru ikişer satır yürür. Yatay ara satır çifti belleğe
/// yazılmadan dikey birikime girer (ara satır halkası yok).
#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
#[inline(never)]
fn yol_hv<const PREP: bool, const P: usize, const S: usize, const PV: usize, const SV: usize>(
    hd: &mut Hedef<'_>,
    src: &[u8],
    d: &Is,
) {
    let (ss, w, h) = (d.ss as usize, d.w, d.h);
    let (kh, kv) = (kat512(d.kh), kat512(d.kv));
    let rh = _mm512_set1_epi32(d.rh);
    let (rv, max) = (_mm512_set1_epi32(d.rv), _mm512_set1_epi16(d.max));
    for x in (0..w).step_by(16) {
        let mut o = SV * ss + 2 * x;
        let mut onceki = yatay_ara::<P, S>(chunk(src, o), chunk(src, o), &kh, rh);
        o += ss;
        let (mut bl, mut bh) = ([rv; 3], [rv; 3]);
        for _ in 1..PV {
            let (a, b) = satir_cifti(src, o, ss);
            let v = yatay_ara::<P, S>(a, b, &kh, rh);
            o += 2 * ss;
            let ust = bir_ust(onceki, v);
            onceki = v;
            biriktir::<PV>(&mut bl, _mm512_unpacklo_epi16(ust, v), &kv, rv);
            biriktir::<PV>(&mut bh, _mm512_unpackhi_epi16(ust, v), &kv, rv);
        }
        for y in (0..h).step_by(2) {
            let (a, b) = satir_cifti(src, o, ss);
            let v = yatay_ara::<P, S>(a, b, &kh, rh);
            o += 2 * ss;
            let ust = bir_ust(onceki, v);
            onceki = v;
            let lo = biriktir::<PV>(&mut bl, _mm512_unpacklo_epi16(ust, v), &kv, rv);
            let hi = biriktir::<PV>(&mut bh, _mm512_unpackhi_epi16(ust, v), &kv, rv);
            let v = if PREP {
                paketle::<PREP, 6>(lo, hi, max)
            } else {
                paketle::<PREP, 10>(lo, hi, max)
            };
            yaz16::<PREP>(hd, w, x, y, v);
        }
    }
}

// ---------------------------------------------------------------------------
// Yuvalar
// ---------------------------------------------------------------------------

/// 16 bpc `mc[f]` AVX512ICL yuvası (yalnız belirteçle).
#[must_use]
pub fn put16_fn(_avx512: Avx512IclToken, f: Filter2d) -> McPutFn {
    use Filter2d as F;
    match f {
        F::Regular => avx2::put16_giris_icl::<0, 0>,
        F::RegularSmooth => avx2::put16_giris_icl::<0, 1>,
        F::RegularSharp => avx2::put16_giris_icl::<0, 2>,
        F::SharpRegular => avx2::put16_giris_icl::<2, 0>,
        F::SharpSmooth => avx2::put16_giris_icl::<2, 1>,
        F::Sharp => avx2::put16_giris_icl::<2, 2>,
        F::SmoothRegular => avx2::put16_giris_icl::<1, 0>,
        F::Smooth => avx2::put16_giris_icl::<1, 1>,
        F::SmoothSharp => avx2::put16_giris_icl::<1, 2>,
        F::Bilinear => avx2::put16_giris_icl::<BILIN, BILIN>,
    }
}

/// 16 bpc `mct[f]` AVX512ICL yuvası (yalnız belirteçle).
#[must_use]
pub fn prep16_fn(_avx512: Avx512IclToken, f: Filter2d) -> McPrepFn {
    use Filter2d as F;
    match f {
        F::Regular => avx2::prep16_giris_icl::<0, 0>,
        F::RegularSmooth => avx2::prep16_giris_icl::<0, 1>,
        F::RegularSharp => avx2::prep16_giris_icl::<0, 2>,
        F::SharpRegular => avx2::prep16_giris_icl::<2, 0>,
        F::SharpSmooth => avx2::prep16_giris_icl::<2, 1>,
        F::Sharp => avx2::prep16_giris_icl::<2, 2>,
        F::SmoothRegular => avx2::prep16_giris_icl::<1, 0>,
        F::Smooth => avx2::prep16_giris_icl::<1, 1>,
        F::SmoothSharp => avx2::prep16_giris_icl::<1, 2>,
        F::Bilinear => avx2::prep16_giris_icl::<BILIN, BILIN>,
    }
}
