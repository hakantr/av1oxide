//! MC AVX512ICL çekirdekleri (8 bpc) — F4-MC e (P36): `put` (`mc[0..9]`) ve
//! `prep` (`mct[0..9]`).
//!
//! ## Sözleşme
//!
//! AVX2 gövdesinin kopyasız sözleşmesi ([`super::mc`]): girişte O(1)
//! [`crate::dsp::mc::simd_sozlesmesi`]; sözleşme dışı girdi skalere devreder ve
//! sayılır. Giriş AVX2 modülündedir ([`super::mc::put_giris_icl`],
//! [`super::mc::prep_giris_icl`]): aynı denetimden sonra `w < 32` blokları AVX2
//! gövdelerine (AVX2 girişinin yol seçimiyle), `w ≥ 32` blokları bu modülün
//! [`genis`] gövdesine verir. Bu modülde `unsafe` yoktur. Yatay pencere **maskeli** yüklenir: maske yalnız okuma
//! bölgesinin baytlarını seçer (maskesiz baytlar okunmaz), dilim denetimi tam
//! pencere boyudur; AVX2 yolunun [`crate::dsp::mc::MC_KUYRUK`] aşımı da yoktur.
//!
//! ## Yöntem
//!
//! AVX2 gövdesinin aritmetiği (tap sayısı, `pmaddubsw`/`pmaddwd`, yuvarlama)
//! 512 bitte, 32 sütunluk şeritlerle:
//!
//! - **Yatay:** şeridin `31+N` baytlık penceresi bir zmm'e maskeli yüklenir;
//!   ikili `k` için `vpermb` (VBMI) her 128 bitlik lane'e 8 çıktının
//!   `(s[x+S+2k], s[x+S+2k+1])` ikililerini dizer, `pmaddubsw`.
//! - **Dikey:** iki satır bir zmm'de (`[satır j | satır j+1]`, 32 bayt),
//!   `punpck*bw` ile iki çıkış satırının ikilileri birden; ikililer kayan
//!   pencerede.
//! - **İki boyutlu:** yatay geçiş `i16` ara satır (zmm, 32 sütun), dikey
//!   `punpck*wd` + `pmaddwd`.
//! - **Saklama:** `put` `packuswb` lane içidir; `vpermq` dizinleri sırayı geri
//!   kurar. `prep` doğrudan 64 baytlık saklama (dikey yolda `vpermt2q`).

#![forbid(unsafe_code)]
#![allow(clippy::too_many_arguments)]

use super::mc as avx2;
use super::mc::{BILIN, Hedef, filtre_satiri};
pub(crate) use super::mc::{
    ortala_dogrudan, prep_dogrudan_icl, prep_dogrudan_onayli, put_dogrudan_icl,
    put_dogrudan_onayli, put_dogrudan_onayli_sd,
};
/// Çözücünün doğrudan çağrıları (`decode::intra`): gövde AVX2 modülündedir.
pub(crate) use super::mc_karisim::{blend_h_onayli, blend_v_onayli};
use super::mem::{
    Pencere, PencereMut, chunk, chunk_mut, kopya_satirlar, load_u8_kz, load_u8x16, load_u8x32,
    load_u8x64, store_i16x32, store_u8x16, store_u8x32, store_u8x64,
};
use crate::cpu::Avx512IclToken;
use crate::dsp::mc::{Filter2d, McPrepFn, McPutFn};
use core::arch::x86_64::{
    __m128i, _mm_cvtsi128_si64, _mm_setzero_si128, _mm256_castsi256_si128, _mm512_alignr_epi64,
    _mm512_castsi128_si512, _mm512_castsi512_si128, _mm512_extracti32x4_epi32, _mm512_inserti32x4,
    _mm512_shuffle_i64x2,
};
use core::arch::x86_64::{
    __m256i, __m512i, _mm256_avg_epu8, _mm256_avg_epu16, _mm512_add_epi16, _mm512_add_epi32,
    _mm512_avg_epu8, _mm512_avg_epu16, _mm512_castsi256_si512, _mm512_castsi512_si256,
    _mm512_cvtepu8_epi16, _mm512_extracti64x4_epi64, _mm512_inserti64x4, _mm512_madd_epi16,
    _mm512_maddubs_epi16, _mm512_mulhrs_epi16, _mm512_mullo_epi16, _mm512_packs_epi32,
    _mm512_packus_epi16, _mm512_permutex2var_epi64, _mm512_permutexvar_epi8,
    _mm512_permutexvar_epi64, _mm512_set1_epi16, _mm512_set1_epi32, _mm512_setr_epi64,
    _mm512_setzero_si512, _mm512_slli_epi16, _mm512_srai_epi16, _mm512_srai_epi32,
    _mm512_srli_epi16, _mm512_unpackhi_epi8, _mm512_unpackhi_epi16, _mm512_unpacklo_epi8,
    _mm512_unpacklo_epi16,
};
use core::arch::x86_64::{
    _mm_cvtsi128_si32, _mm_extract_epi32, _mm_extract_epi64, _mm256_alignr_epi64,
    _mm256_extracti128_si256, _mm256_setzero_si256, _mm256_srai_epi16, _mm512_broadcast_i32x4,
    _mm512_cvtepi32_epi16, _mm512_cvtsepi32_epi16, _mm512_cvtusepi16_epi8, _mm512_cvtusepi32_epi8,
    _mm512_dpbusd_epi32, _mm512_dpwssds_epi32, _mm512_mask_broadcast_i32x4, _mm512_max_epi16,
    _mm512_max_epi32, _mm512_permutex2var_epi16, _mm512_shrdi_epi32, _mm512_shuffle_epi8,
};

// ---------------------------------------------------------------------------
// Dış yüzey (belirteçli)
// ---------------------------------------------------------------------------

/// `mc[filtre]` (8 bpc) yuvasının AVX512ICL girişi; yalnız [`Avx512IclToken`] ile.
#[must_use]
pub const fn put_fn(_avx512: Avx512IclToken, filtre: Filter2d) -> McPutFn {
    match filtre {
        Filter2d::Regular => avx2::put_giris_icl::<0, 0>,
        Filter2d::RegularSmooth => avx2::put_giris_icl::<0, 1>,
        Filter2d::RegularSharp => avx2::put_giris_icl::<0, 2>,
        Filter2d::SharpRegular => avx2::put_giris_icl::<2, 0>,
        Filter2d::SharpSmooth => avx2::put_giris_icl::<2, 1>,
        Filter2d::Sharp => avx2::put_giris_icl::<2, 2>,
        Filter2d::SmoothRegular => avx2::put_giris_icl::<1, 0>,
        Filter2d::Smooth => avx2::put_giris_icl::<1, 1>,
        Filter2d::SmoothSharp => avx2::put_giris_icl::<1, 2>,
        Filter2d::Bilinear => avx2::put_giris_icl::<BILIN, BILIN>,
    }
}

/// `mct[filtre]` (8 bpc) yuvasının AVX512ICL girişi; yalnız [`Avx512IclToken`] ile.
#[must_use]
pub const fn prep_fn(_avx512: Avx512IclToken, filtre: Filter2d) -> McPrepFn {
    match filtre {
        Filter2d::Regular => avx2::prep_giris_icl::<0, 0>,
        Filter2d::RegularSmooth => avx2::prep_giris_icl::<0, 1>,
        Filter2d::RegularSharp => avx2::prep_giris_icl::<0, 2>,
        Filter2d::SharpRegular => avx2::prep_giris_icl::<2, 0>,
        Filter2d::SharpSmooth => avx2::prep_giris_icl::<2, 1>,
        Filter2d::Sharp => avx2::prep_giris_icl::<2, 2>,
        Filter2d::SmoothRegular => avx2::prep_giris_icl::<1, 0>,
        Filter2d::Smooth => avx2::prep_giris_icl::<1, 1>,
        Filter2d::SmoothSharp => avx2::prep_giris_icl::<1, 2>,
        Filter2d::Bilinear => avx2::prep_giris_icl::<BILIN, BILIN>,
    }
}

/// Geniş yol (`w ≥ 32`) dağıtımı: [`super::mc::put_giris_icl`] /
/// [`super::mc::prep_giris_icl`] sözleşme denetiminden sonra çağırır.
/// `#[inline(never)]`: ThinLTO bu gövdeyi AVX2 modülünün birimine almaz
/// (alırsa iç çağrılananları dış bağlantıya yükseltilirdi).
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi")]
#[inline(never)]
pub(super) fn genis<const FH: usize, const FV: usize, const PREP: bool>(
    hd: &mut Hedef<'_>,
    src: &[u8],
    ss: usize,
    w: usize,
    h: usize,
    mx: u8,
    my: u8,
) {
    match (mx != 0, my != 0) {
        (false, false) => kopya::<PREP>(hd, src, ss, w, h),
        (true, false) => yol_h::<FH, PREP>(hd, src, ss, w, h, mx),
        (false, true) => yol_v::<FV, PREP>(hd, src, ss, w, h, my),
        (true, true) => yol_hv::<FH, FV, PREP>(hd, src, ss, w, h, mx, my),
    }
}

// ---------------------------------------------------------------------------
// Yol seçimi
// ---------------------------------------------------------------------------

/// Dikey iki-boyutlu çekirdeklerin `pmaddwd` katsayı ikilileri (`(f[s0+2k],
/// f[s0+2k+1])` 16 bitlik çiftleri, `put` için ×64, `prep` için ×1): filtre
/// satırı başına tek yükleme. Dizin: `[prep][s0][tablo][m − 1][k]`.
type DikeyCift = [[[[[i32; 4]; 15]; 6]; 3]; 2];
static DIKEY_CIFT: DikeyCift = dikey_cift_kur();

const fn dikey_cift_kur() -> DikeyCift {
    let mut t = [[[[[0i32; 4]; 15]; 6]; 3]; 2];
    let mut pr = 0;
    while pr < 2 {
        let olcek = if pr == 1 { 1 } else { 64 };
        let mut s0 = 0;
        while s0 < 3 {
            let mut tb = 0;
            while tb < 6 {
                let mut m = 0;
                while m < 15 {
                    let f = crate::dsp::mc_tables::MC_SUBPEL_FILTERS[tb][m];
                    let mut k = 0;
                    while k < 4 - s0 {
                        let a = s0 + 2 * k;
                        if a + 1 < 8 {
                            let lo = (f[a] as i32 * olcek) as u16;
                            let hi = (f[a + 1] as i32 * olcek) as u16;
                            t[pr][s0][tb][m][k] = (lo as u32 | ((hi as u32) << 16)) as i32;
                        }
                        k += 1;
                    }
                    m += 1;
                }
                tb += 1;
            }
            s0 += 1;
        }
        pr += 1;
    }
    t
}

/// [`DIKEY_CIFT`] satırı: filtre türü `t`, boyut (`h`), alt piksel `m ≥ 1`.
#[inline(always)]
fn dikey_cift<const NP: usize, const PREP: bool>(
    t: usize,
    boyut: usize,
    m: u8,
) -> &'static [i32; 4] {
    let tablo = if boyut > 4 { t } else { 3 + (t & 1) };
    &DIKEY_CIFT[usize::from(PREP)][(8 - 2 * NP) / 2][tablo][usize::from(m) - 1]
}

/// Tap sayısı (`w`, `h` ≥ 32 dalında boyut > 4): `sharp` → 8; aksi hâlde 6.
/// Dikeyde `h ≤ 4` 4 tap (AVX2 gövdesiyle aynı kural).
const fn tap(t: usize, boyut: usize) -> usize {
    if boyut <= 4 {
        4
    } else if t == 2 {
        8
    } else {
        6
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vbmi")]
fn yol_h<const FH: usize, const PREP: bool>(
    hd: &mut Hedef<'_>,
    src: &[u8],
    ss: usize,
    w: usize,
    h: usize,
    mx: u8,
) {
    if FH == BILIN {
        return yatay::<2, PREP, true>(hd, src, ss, w, h, &kat_bilin(mx));
    }
    let f = filtre_satiri(FH, w, mx);
    match tap(FH, w) {
        8 => yatay::<8, PREP, false>(hd, src, ss, w, h, &kat_b::<8>(f)),
        _ => yatay::<6, PREP, false>(hd, src, ss, w, h, &kat_b::<6>(f)),
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vbmi")]
fn yol_v<const FV: usize, const PREP: bool>(
    hd: &mut Hedef<'_>,
    src: &[u8],
    ss: usize,
    w: usize,
    h: usize,
    my: u8,
) {
    if FV == BILIN {
        return dikey::<2, PREP, true>(hd, src, ss, w, h, &kat_bilin(my));
    }
    let f = filtre_satiri(FV, h, my);
    match tap(FV, h) {
        8 => dikey::<8, PREP, false>(hd, src, ss, w, h, &kat_b::<8>(f)),
        6 => dikey::<6, PREP, false>(hd, src, ss, w, h, &kat_b::<6>(f)),
        _ => dikey::<4, PREP, false>(hd, src, ss, w, h, &kat_b::<4>(f)),
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vbmi")]
fn yol_hv<const FH: usize, const FV: usize, const PREP: bool>(
    hd: &mut Hedef<'_>,
    src: &[u8],
    ss: usize,
    w: usize,
    h: usize,
    mx: u8,
    my: u8,
) {
    if FH == BILIN {
        return iki::<2, 2, PREP, true>(hd, src, ss, w, h, &kat_bilin(mx), &kat_bilin_w(my));
    }
    let fh = filtre_satiri(FH, w, mx);
    let fv = filtre_satiri(FV, h, my);
    macro_rules! hv {
        ($nh:literal, $nv:literal) => {
            iki::<$nh, $nv, PREP, false>(hd, src, ss, w, h, &kat_b::<$nh>(fh), &kat_w::<$nv>(fv))
        };
    }
    match (tap(FH, w), tap(FV, h)) {
        (8, 8) => hv!(8, 8),
        (8, 6) => hv!(8, 6),
        (8, _) => hv!(8, 4),
        (_, 8) => hv!(6, 8),
        (_, 6) => hv!(6, 6),
        _ => hv!(6, 4),
    }
}

/// `w = 16` iki boyutlu yol (`h` çift): bir zmm iki satır taşır (`[satır j |
/// satır j+1]`, 16'şar sütun). Yatay geçiş iki satırı tek `vpermb` +
/// `pmaddubsw` ile süzer; tek konumlu çiftler `vshufi64x2` ile komşu
/// çiftlerden kurulur, her ara satır bir kez süzülür. Dikey geçiş iki çıkış
/// satırını birlikte üretir.
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi,avx512vnni,avx512vbmi2")]
pub(super) fn yol_hv16<const FH: usize, const FV: usize, const PREP: bool>(
    hd: &mut Hedef<'_>,
    src: &[u8],
    ss: usize,
    h: usize,
    mx: u8,
    my: u8,
) {
    if FH == BILIN {
        return iki16::<2, 2, PREP, true>(hd, src, ss, h, &kat_bilin(mx), &kat_bilin_w(my));
    }
    let fh = filtre_satiri(FH, 16, mx);
    match tap(FV, h) {
        8 => hv16_vnni::<4, PREP>(hd, src, ss, h, 16, fh, dikey_cift::<4, PREP>(FV, h, my)),
        6 => hv16_vnni::<3, PREP>(hd, src, ss, h, 16, fh, dikey_cift::<3, PREP>(FV, h, my)),
        _ => hv16_vnni::<2, PREP>(hd, src, ss, h, 16, fh, dikey_cift::<2, PREP>(FV, h, my)),
    }
}

/// `w ≥ 32` hv (`h` çift, bilinear değil): dav1d `.hv_w16` yöntemi gibi
/// 16 sütunluk şeritler; her şerit [`hv16_vnni`] ile süzülür (`prep` çıkışı
/// `w` adımlı `tmp`'ye şerit ofsetiyle yazılır).
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi,avx512vnni,avx512vbmi2")]
pub(super) fn yol_hv_serit<const FH: usize, const FV: usize, const PREP: bool>(
    hd: &mut Hedef<'_>,
    src: &[u8],
    ss: usize,
    w: usize,
    h: usize,
    mx: u8,
    my: u8,
) {
    let fh = filtre_satiri(FH, w, mx);
    let ds = hd.ds;
    for x in (0..w).step_by(16) {
        let mut sh = Hedef {
            dst: if PREP { &mut [] } else { &mut hd.dst[x..] },
            ds,
            tmp: if PREP { &mut hd.tmp[x..] } else { &mut [] },
        };
        let sr = &src[x..];
        match tap(FV, h) {
            8 => hv16_vnni::<4, PREP>(&mut sh, sr, ss, h, w, fh, dikey_cift::<4, PREP>(FV, h, my)),
            6 => hv16_vnni::<3, PREP>(&mut sh, sr, ss, h, w, fh, dikey_cift::<3, PREP>(FV, h, my)),
            _ => hv16_vnni::<2, PREP>(&mut sh, sr, ss, h, w, fh, dikey_cift::<2, PREP>(FV, h, my)),
        }
    }
}

/// `w = 4` hv (`h % 4 == 0`; dav1d yöntemi): yatayda 4 dokunuşlu tablo
/// (`w ≤ 4`), dört kaynak satırı bir zmm'de tek `vpdpbusd`; dikeyde dört
/// çıkış satırı birlikte (satır dörtlükleri `valignq` ile kaydırılır, ikililer
/// `vpermt2w`).
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
pub(super) fn yol_hv4<const FH: usize, const FV: usize, const PREP: bool>(
    hd: &mut Hedef<'_>,
    src: &[u8],
    ss: usize,
    h: usize,
    mx: u8,
    my: u8,
) {
    let fh = filtre_satiri(FH, 4, mx);
    match tap(FV, h) {
        8 => hv4_vnni::<4, PREP>(hd, src, ss, h, fh, dikey_cift::<4, PREP>(FV, h, my)),
        6 => hv4_vnni::<3, PREP>(hd, src, ss, h, fh, dikey_cift::<3, PREP>(FV, h, my)),
        _ => hv4_vnni::<2, PREP>(hd, src, ss, h, fh, dikey_cift::<2, PREP>(FV, h, my)),
    }
}

static HV4_PENCERE: [u8; 64] = hv4_pencere();
static HV4_CIFT: [i16; 32] = hv4_cift();

const fn hv4_pencere() -> [u8; 64] {
    let mut m = [0u8; 64];
    let mut i = 0;
    while i < 64 {
        let j = i % 16;
        m[i] = (2 + j / 4 + j % 4) as u8;
        i += 1;
    }
    m
}

const fn hv4_cift() -> [i16; 32] {
    let mut m = [0i16; 32];
    let mut i = 0;
    while i < 4 {
        let mut c = 0;
        while c < 4 {
            m[8 * i + 2 * c] = (4 * i + c) as i16;
            m[8 * i + 2 * c + 1] = (32 + 4 * i + c) as i16;
            c += 1;
        }
        i += 1;
    }
    m
}

/// Kaynak satırları `r0 .. r0 + 4`'ün ara değerleri (`son`'dan sonrası
/// tekrarlanır, kullanılmaz).
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
#[inline]
fn hv4_dortluk(src: &[u8], ss: usize, r0: usize, son: usize, pen: __m512i, c: __m512i) -> __m256i {
    let r = |i: usize| load_u8x16(chunk(src, (r0 + i).min(son) * ss));
    let v = _mm512_inserti32x4::<1>(_mm512_castsi128_si512(r(0)), r(1));
    let v = _mm512_inserti32x4::<3>(_mm512_inserti32x4::<2>(v, r(2)), r(3));
    let acc = _mm512_dpbusd_epi32(_mm512_set1_epi32(34), _mm512_shuffle_epi8(v, pen), c);
    _mm256_srai_epi16::<2>(_mm512_cvtsepi32_epi16(acc))
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
fn hv4_vnni<const NP: usize, const PREP: bool>(
    hd: &mut Hedef<'_>,
    src: &[u8],
    ss: usize,
    h: usize,
    fh: &[i8; 8],
    fvp: &[i32; 4],
) {
    let s0 = (8 - 2 * NP) / 2;
    let son = h + 6;
    let c = _mm512_set1_epi32(i32::from_le_bytes([
        fh[2] as u8,
        fh[3] as u8,
        fh[4] as u8,
        fh[5] as u8,
    ]));
    let pen = load_u8x64(&HV4_PENCERE);
    let cv: [__m512i; NP] = core::array::from_fn(|k| _mm512_set1_epi32(fvp[k]));
    let idx = super::mem::load_i16x32(&HV4_CIFT);
    // Satır dörtlüğü `m`: kaynak satırları `s0 + 4m ..+4`'ün ara değerleri
    // (`son`'dan sonrası tekrarlanır, kullanılmaz).
    let dortluk = |m: usize| hv4_dortluk(src, ss, s0 + 4 * m, son, pen, c);
    let kay = |a: __m256i, b: __m256i, r: usize| match r {
        0 => a,
        1 => _mm256_alignr_epi64::<1>(b, a),
        2 => _mm256_alignr_epi64::<2>(b, a),
        _ => _mm256_alignr_epi64::<3>(b, a),
    };
    // Gereken dörtlük sayısı: `NP` ikili, en büyük satır kayması `2NP − 1`.
    const G: usize = 3;
    let ng = (2 * NP - 1) / 4 + 2;
    let mut g = [_mm256_setzero_si256(); G];
    for (m, gm) in g.iter_mut().enumerate().take(ng) {
        *gm = dortluk(m);
    }
    let baslangic = _mm512_set1_epi32(if PREP { -480 } else { 0 });
    let hh = h.next_multiple_of(4);
    let mut dw = put_penceresi::<PREP>(&mut *hd.dst, hd.ds, hh, 4);
    let mut di = dw.as_mut().map(|w| w.imlec::<4>(0));
    let mut tw = prep_penceresi::<PREP>(&mut *hd.tmp, hh / 4, 32, 32);
    let mut ti = tw.as_mut().map(|w| w.imlec::<32>(0));
    let mut y = 0;
    loop {
        let mut acc = baslangic;
        for (k, ck) in cv.iter().enumerate() {
            let sh = 2 * k;
            let (q0, q1) = (sh / 4, (sh + 1) / 4);
            let a = kay(g[q0], g[q0 + 1], sh % 4);
            let b = kay(g[q1], g[q1 + 1], (sh + 1) % 4);
            let p = _mm512_permutex2var_epi16(
                _mm512_castsi256_si512(a),
                idx,
                _mm512_castsi256_si512(b),
            );
            acc = _mm512_dpwssds_epi32(acc, p, *ck);
        }
        if PREP {
            let r = _mm512_cvtepi32_epi16(_mm512_srai_epi32::<6>(acc));
            if let Some(ti) = ti.as_mut() {
                let [d] = ti.satirlar_mut::<1, 32>();
                store_u8x32(d, r);
            }
        } else if let Some(di) = di.as_mut() {
            let r = _mm512_max_epi32(_mm512_srai_epi32::<16>(acc), _mm512_setzero_si512());
            let b = _mm512_cvtusepi32_epi8(r);
            let [d0, d1, d2, d3] = di.satirlar_mut::<4, 4>();
            *d0 = _mm_cvtsi128_si32(b).to_le_bytes();
            *d1 = _mm_extract_epi32::<1>(b).to_le_bytes();
            *d2 = _mm_extract_epi32::<2>(b).to_le_bytes();
            *d3 = _mm_extract_epi32::<3>(b).to_le_bytes();
        }
        y += 4;
        if y >= h {
            break;
        }
        let yeni = dortluk(y / 4 + ng - 1);
        g = core::array::from_fn(|m| {
            if m + 1 < ng {
                g[m + 1]
            } else if m + 1 == ng {
                yeni
            } else {
                g[m]
            }
        });
    }
}

/// `w = 16` hv (dav1d `put/prep_{6,8}tap .hv_w16` yöntemi): iki kaynak satırı
/// tek zmm'de (`[satır a | satır b]`), süzgeç ağırlıkları 4'lü pencerelerle
/// (`vpermb`): `P3` = `W(o)`, `P4` = `W(o + 4)`, `P5` = `W(o + 8)`. İki
/// biriktirici `a = c0·P3 + c1·P4` ve `b = c0·P4 + c1·P5` (`b` çıktıları `a`'nınkilerden 4 sütun
/// ilerde: `P4` iki kez kullanılır, satır başına iki `vpermb` yerine zmm
/// başına üç). `vpackssdw` sonucu dword başına **iki satırın aynı sütunu**
/// (`z = (satır 2m−1, satır 2m)`); dikey ikililer `(2m, 2m+1)` = `vpshrdd(z_m, z_{m+1})`,
/// `(2m+1, 2m+2)` = `z_{m+1}`. Sütun sırası [`HV16_ZC`] (çıkışta `vpermb`/`vpermt2w` düzeltir).
static HV16_P: [[u8; 64]; 3] = [hv16_p(0), hv16_p(4), hv16_p(8)];
/// `vpermb`: `vpackuswb(ua, ub)` baytlarından (her dword'ün üst sözcüğü) iki satırın sütun sırası.
static HV16_CIKIS: [u8; 64] = hv16_cikis();
/// `vpermt2w`: iki satırın dword düşük sözcükleri → doğal sütun sırası (`prep`).
static HV16_PREP_CIKIS: [i16; 32] = hv16_prep_cikis();

/// Dword `d` (zmm içi) ↔ doğal sütun: şerit `l = d / 4`, şerit tabanları `0, 2, 8, 10`;
/// şerit içinde `taban, taban+1, taban+4, taban+5`.
const HV16_ZC: [usize; 16] = [0, 1, 4, 5, 2, 3, 6, 7, 8, 9, 12, 13, 10, 11, 14, 15];

const fn hv16_p(k: usize) -> [u8; 64] {
    let mut m = [0u8; 64];
    let taban = [0usize, 2, 8, 10];
    let mut i = 0;
    while i < 64 {
        let (d, t) = (i / 4, i % 4);
        let (l, jj) = (d / 4, d % 4);
        let (sutun, satir) = (taban[l] + (jj >> 1), jj & 1);
        m[i] = (32 * satir + sutun + k + t) as u8;
        i += 1;
    }
    m
}

const fn hv16_cikis() -> [u8; 64] {
    let mut m = [0u8; 64];
    let mut d = 0;
    while d < 16 {
        let (l, j) = (d / 4, d % 4);
        let c = HV16_ZC[d];
        m[c] = (16 * l + 2 * j + 1) as u8;
        m[16 + c] = (16 * l + 8 + 2 * j + 1) as u8;
        d += 1;
    }
    m
}

const fn hv16_prep_cikis() -> [i16; 32] {
    let mut m = [0i16; 32];
    let mut d = 0;
    while d < 16 {
        let c = HV16_ZC[d];
        m[c] = (2 * d) as i16;
        m[16 + c] = (32 + 2 * d) as i16;
        d += 1;
    }
    m
}

#[target_feature(enable = "avx512f,avx512bw,avx512vbmi,avx512vnni,avx512vbmi2")]
fn hv16_vnni<const NP: usize, const PREP: bool>(
    hd: &mut Hedef<'_>,
    src: &[u8],
    ss: usize,
    h: usize,
    ts: usize,
    fh: &[i8; 8],
    fvp: &[i32; 4],
) {
    let s0 = (8 - 2 * NP) / 2;
    let b4 = |k: usize| {
        i32::from_le_bytes([
            fh[k] as u8,
            fh[k + 1] as u8,
            fh[k + 2] as u8,
            fh[k + 3] as u8,
        ])
    };
    let c = [_mm512_set1_epi32(b4(0)), _mm512_set1_epi32(b4(4))];
    let pen = [
        load_u8x64(&HV16_P[0]),
        load_u8x64(&HV16_P[1]),
        load_u8x64(&HV16_P[2]),
    ];
    let cv: [__m512i; NP] = core::array::from_fn(|k| _mm512_set1_epi32(fvp[k]));
    // Kaynak satırları `s0 .. s0 + h + 2 NP − 1` sırayla tüketilir (32 bayt/satır): önce tek satır
    // (`z_0`'ın üst yarısı), sonra çiftler; çıkış satırları `0 .. h` (16 bayt/sütun). Sınır
    // denetimi pencere kurulurken bir kez yapılır (döngüde satır başına dilim denetimi yok).
    let sw = super::mem::Pencere::yeni(src, s0 * ss, ss, h + 2 * NP - 1, 32)
        .expect("SIMD yüklemesi dilim sınırını aşıyor");
    let mut si = sw.imlec::<32>(0);
    let mut dw = if PREP {
        None
    } else {
        Some(
            super::mem::PencereMut::yeni(&mut *hd.dst, 0, hd.ds, h, 16)
                .expect("SIMD saklaması dilim sınırını aşıyor"),
        )
    };
    let mut di = dw.as_mut().map(|w| w.imlec::<16>(0));
    let mut tw = prep_penceresi::<PREP>(&mut *hd.tmp, h, 2 * ts, 32);
    let mut ti = tw.as_mut().map(|w| w.imlec::<32>(0));
    let yatay = |q0: &[u8; 32], q1: &[u8; 32]| {
        let v = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(load_u8x32(q0)), load_u8x32(q1));
        let (p3, p4, p5) = (
            _mm512_permutexvar_epi8(pen[0], v),
            _mm512_permutexvar_epi8(pen[1], v),
            _mm512_permutexvar_epi8(pen[2], v),
        );
        let bias = _mm512_set1_epi32(34);
        let a = _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(bias, p3, c[0]), p4, c[1]);
        let b = _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(bias, p4, c[0]), p5, c[1]);
        _mm512_srai_epi16::<2>(_mm512_packs_epi32(a, b))
    };
    let [r0] = si.satirlar::<1, 32>();
    let mut z = [yatay(r0, r0); 5];
    // Sabit dizinli döngü: yineleyici zinciri diziyi bellekte tutuyordu (yığına taşma).
    #[allow(clippy::needless_range_loop)]
    for k in 1..=NP {
        let [q0, q1] = si.satirlar::<2, 32>();
        z[k] = yatay(q0, q1);
    }
    let mut s: [__m512i; 4] = core::array::from_fn(|k| _mm512_shrdi_epi32::<16>(z[k], z[k + 1]));
    let baslangic = _mm512_set1_epi32(if PREP { -480 } else { 0 });
    let cikis = load_u8x64(&HV16_CIKIS);
    let prep_cikis = super::mem::load_i16x32(&HV16_PREP_CIKIS);
    let mut y = 0;
    loop {
        let (mut ua, mut ub) = (baslangic, baslangic);
        for k in 0..NP {
            ua = _mm512_dpwssds_epi32(ua, s[k], cv[k]);
            ub = _mm512_dpwssds_epi32(ub, z[k + 1], cv[k]);
        }
        if PREP {
            if let Some(ti) = ti.as_mut() {
                let [d0, d1] = ti.satirlar_mut::<2, 32>();
                let r = _mm512_permutex2var_epi16(
                    _mm512_srai_epi32::<6>(ua),
                    prep_cikis,
                    _mm512_srai_epi32::<6>(ub),
                );
                store_u8x32(d0, _mm512_castsi512_si256(r));
                store_u8x32(d1, _mm512_extracti64x4_epi64::<1>(r));
            }
        } else if let Some(di) = di.as_mut() {
            let [d0, d1] = di.satirlar_mut::<2, 16>();
            let r = _mm512_permutexvar_epi8(cikis, _mm512_packus_epi16(ua, ub));
            store_u8x16(d0, _mm512_castsi512_si128(r));
            store_u8x16(d1, _mm512_extracti32x4_epi32::<1>(r));
        }
        y += 2;
        if y >= h {
            break;
        }
        let [q0, q1] = si.satirlar::<2, 32>();
        let zn = yatay(q0, q1);
        let sn = _mm512_shrdi_epi32::<16>(z[NP], zn);
        z = core::array::from_fn(|k| {
            if k < NP {
                z[k + 1]
            } else if k == NP {
                zn
            } else {
                z[k]
            }
        });
        s = core::array::from_fn(|k| {
            if k + 1 < NP {
                s[k + 1]
            } else if k + 1 == NP {
                sn
            } else {
                s[k]
            }
        });
    }
}

/// `w = 16` yalnız-yatay yolun (`h16_vnni_yatay`) 4'lü pencere dizinleri: satır başına 16 çıktı.
static HV16_PENCERE: [[u8; 64]; 2] = [hv16_pencere(0), hv16_pencere(1)];

const fn hv16_pencere(g: usize) -> [u8; 64] {
    let mut m = [0u8; 64];
    let mut i = 0;
    while i < 64 {
        m[i] = (4 * (i / 16) + (i % 16) / 4 + i % 4 + 4 * g) as u8;
        i += 1;
    }
    m
}

/// `vpermb` dizinleri (`w = 16`, iki satır): lane `L` satır `L / 2`'nin
/// `8(L % 2) ..` çıktıları; ikinci satırın penceresi 32. bayttan başlar.
static IKILI16: [[u8; 64]; 4] = [ikili16(0), ikili16(1), ikili16(2), ikili16(3)];

const fn ikili16(k: usize) -> [u8; 64] {
    let mut m = [0u8; 64];
    let mut l = 0;
    while l < 4 {
        let taban = (l / 2) * 32 + (l % 2) * 8;
        let mut i = 0;
        while i < 8 {
            m[16 * l + 2 * i] = (taban + i + 2 * k) as u8;
            m[16 * l + 2 * i + 1] = (taban + i + 2 * k + 1) as u8;
            i += 1;
        }
        l += 1;
    }
    m
}

/// 16 çıktılık yatay pencere (`15 + N` bayt, maskeli).
#[target_feature(enable = "avx512f,avx512bw")]
#[inline]
fn pencere16<const N: usize>(src: &[u8], o: usize) -> __m512i {
    match N {
        8 => load_u8_kz::<23>(chunk(src, o)),
        6 => load_u8_kz::<21>(chunk(src, o)),
        4 => load_u8_kz::<19>(chunk(src, o)),
        _ => load_u8_kz::<17>(chunk(src, o)),
    }
}

/// Satır `j` (`o0`) ve `j + 1` (`o1`) için 16'şar yatay çıktı.
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi")]
#[inline]
fn h16x2<const N: usize>(
    src: &[u8],
    o0: usize,
    o1: Option<usize>,
    c: &[__m512i; 4],
    ix: &[__m512i; 4],
) -> __m512i {
    let s = (8 - N) / 2;
    let a = pencere16::<N>(src, o0 + s);
    // `o1 = None`: son çiftin ikinci satırı okuma bölgesinin dışındadır.
    let b = match o1 {
        Some(o1) => pencere16::<N>(src, o1 + s),
        None => _mm512_setzero_si512(),
    };
    let v = _mm512_inserti64x4::<1>(a, _mm512_castsi512_si256(b));
    let mut acc = _mm512_setzero_si512();
    for k in 0..N / 2 {
        let p = _mm512_permutexvar_epi8(ix[k], v);
        acc = _mm512_add_epi16(acc, _mm512_maddubs_epi16(p, c[k]));
    }
    acc
}

/// `[a: satır j+1 | b: satır j+2]` (`a = [j | j+1]`, `b = [j+2 | j+3]`).
#[target_feature(enable = "avx512f,avx512bw")]
#[inline]
fn tek_cift(a: __m512i, b: __m512i) -> __m512i {
    _mm512_shuffle_i64x2::<0b0100_1110>(a, b)
}

#[target_feature(enable = "avx512f,avx512bw,avx512vbmi")]
fn iki16<const NH: usize, const NV: usize, const PREP: bool, const BIL: bool>(
    hd: &mut Hedef<'_>,
    src: &[u8],
    ss: usize,
    h: usize,
    ch: &[__m512i; 4],
    cv: &[__m512i; 4],
) {
    let sv = (8 - NV) / 2;
    let n = NV / 2;
    let ix: [__m512i; 4] = core::array::from_fn(|k| load_u8x64(&IKILI16[k]));
    // Gereken son ara satır `h + sv + NV − 2`; ötesi okunmaz.
    let son = h + sv + NV - 2;
    let cift = |r: usize| {
        let o1 = (r < son).then_some((r + 1) * ss);
        yuv_ara::<BIL>(h16x2::<NH>(src, r * ss, o1, ch, &ix))
    };
    // `hp[i]` = ara satırlar `y + sv + 2i`, `+1`.
    let mut hp = [_mm512_setzero_si512(); 5];
    for (i, hi) in hp.iter_mut().enumerate().take(n + 1) {
        *hi = cift(sv + 2 * i);
    }
    let mut y = 0;
    loop {
        let r = if BIL {
            bilin_dikey::<PREP>(hp[0], tek_cift(hp[0], hp[1]), cv)
        } else {
            let mut lo = _mm512_setzero_si512();
            let mut hi = _mm512_setzero_si512();
            for (k, c) in cv.iter().enumerate().take(n) {
                let (a, b) = (hp[k], tek_cift(hp[k], hp[k + 1]));
                lo = _mm512_add_epi32(lo, _mm512_madd_epi16(_mm512_unpacklo_epi16(a, b), *c));
                hi = _mm512_add_epi32(hi, _mm512_madd_epi16(_mm512_unpackhi_epi16(a, b), *c));
            }
            _mm512_packs_epi32(yuv_son::<PREP>(lo), yuv_son::<PREP>(hi))
        };
        if PREP {
            store_i16x32(chunk_mut(hd.tmp, y * 16), r);
        } else {
            let p = paket64(r, r);
            let ds = hd.ds;
            store_u8x16(chunk_mut(hd.dst, y * ds), _mm512_castsi512_si128(p));
            store_u8x16(
                chunk_mut(hd.dst, (y + 1) * ds),
                _mm512_extracti32x4_epi32::<1>(p),
            );
        }
        y += 2;
        if y >= h {
            break;
        }
        hp = kaydir(hp, n + 1, cift(y + sv + NV));
    }
}

/// `w = 8` iki boyutlu yol (`h` dördün katı): bir zmm dört satır taşır
/// (lane `L` = satır `j + L`, 8'er sütun). Ara konumlu dörtlükler `valignq`
/// ile komşu dörtlüklerden kurulur, her ara satır bir kez süzülür; dikey geçiş
/// dört çıkış satırını birlikte üretir.
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi,avx512vnni")]
pub(super) fn yol_hv8<const FH: usize, const FV: usize, const PREP: bool>(
    hd: &mut Hedef<'_>,
    src: &[u8],
    ss: usize,
    h: usize,
    mx: u8,
    my: u8,
) {
    if FH == BILIN {
        if h.is_multiple_of(4) {
            return iki8::<2, 2, PREP, true>(hd, src, ss, h, &kat_bilin(mx), &kat_bilin_w(my));
        }
        return avx2::yol_hv::<FH, FV, PREP>(hd, src, ss, 8, h, mx, my);
    }
    let fh = filtre_satiri(FH, 8, mx);
    match tap(FV, h) {
        8 => hv8_vnni::<4, PREP>(hd, src, ss, h, fh, dikey_cift::<4, PREP>(FV, h, my)),
        6 => hv8_vnni::<3, PREP>(hd, src, ss, h, fh, dikey_cift::<3, PREP>(FV, h, my)),
        _ => hv8_vnni::<2, PREP>(hd, src, ss, h, fh, dikey_cift::<2, PREP>(FV, h, my)),
    }
}

/// dav1d `put_8tap`/`prep_8tap` `.hv_w8` yöntemi: yatay süzgeç iki satırı bir
/// zmm'de (`[a, a, b, b]` lane'leri) 4'lü dokunuş gruplarıyla `vpdpbusd`'ler,
/// ara değer `m = mid + 8` (`+34`, `>> 2`; dav1d ölçeği). Dikeyde satır
/// çiftleri `vpermt2w` ile `(m_j, m_j+1)` kelime ikililerine dizilir; her
/// döngü iki çıkış satırı üretir ve yalnız bir yeni ikili kaydı kurar.
static HV8_KARISTIR: [[u8; 64]; 2] = [hv8_karistir(0), hv8_karistir(1)];
static HV8_CIFT: [i16; 32] = hv8_cift();
/// `vpermb`: `vpackuswb(acc, acc)` baytlarından (her dword'ün üst sözcüğü) iki satırın 8'er çıktısı.
static HV8_CIKIS: [u8; 64] = hv8_cikis();

const fn hv8_karistir(k: usize) -> [u8; 64] {
    let mut m = [0u8; 64];
    let mut i = 0;
    while i < 64 {
        let (l, j) = (i / 16, i % 16);
        m[i] = (4 * ((l % 2) + k) + j / 4 + j % 4) as u8;
        i += 1;
    }
    m
}

/// `vpermt2w`: ikililer `t_a = [A | B]` (kaynak satırları `2m−1`, `2m`) ve `t_b = [A' | B']`
/// (`2m+1`, `2m+2`) ara değerlerinden: dword `c < 8` = `(B[c], A'[c])` (çıkış satırı `y`,
/// satır ikilisi `(2m, 2m+1)`), dword `8 + c` = `(A'[c], B'[c])` (çıkış satırı `y+1`,
/// `(2m+1, 2m+2)`).
const fn hv8_cift() -> [i16; 32] {
    let mut m = [0i16; 32];
    let mut c = 0;
    while c < 8 {
        m[2 * c] = (8 + c) as i16;
        m[2 * c + 1] = (32 + c) as i16;
        m[16 + 2 * c] = (32 + c) as i16;
        m[16 + 2 * c + 1] = (40 + c) as i16;
        c += 1;
    }
    m
}

const fn hv8_cikis() -> [u8; 64] {
    let mut m = [0u8; 64];
    let mut j = 0;
    while j < 16 {
        m[j] = (16 * (j / 4) + 2 * (j % 4) + 1) as u8;
        j += 1;
    }
    m
}

/// Kaynak satırları `a`, `b`'nin ara değerleri: `[m(a) | m(b)]`, 16 kelime.
#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
#[inline]
fn hv8_yatay(a: &[u8; 16], b: &[u8; 16], kar: &[__m512i; 2], c: &[__m512i; 2]) -> __m256i {
    let v =
        _mm512_mask_broadcast_i32x4(_mm512_broadcast_i32x4(load_u8x16(a)), 0xff00, load_u8x16(b));
    let acc = _mm512_dpbusd_epi32(_mm512_set1_epi32(34), _mm512_shuffle_epi8(v, kar[0]), c[0]);
    let acc = _mm512_dpbusd_epi32(acc, _mm512_shuffle_epi8(v, kar[1]), c[1]);
    _mm256_srai_epi16::<2>(_mm512_cvtsepi32_epi16(acc))
}

#[target_feature(enable = "avx512f,avx512bw,avx512vbmi,avx512vnni")]
fn hv8_vnni<const NP: usize, const PREP: bool>(
    hd: &mut Hedef<'_>,
    src: &[u8],
    ss: usize,
    h: usize,
    fh: &[i8; 8],
    fvp: &[i32; 4],
) {
    let s0 = (8 - 2 * NP) / 2;
    let b4 = |k: usize| {
        i32::from_le_bytes([
            fh[k] as u8,
            fh[k + 1] as u8,
            fh[k + 2] as u8,
            fh[k + 3] as u8,
        ])
    };
    let c = [_mm512_set1_epi32(b4(0)), _mm512_set1_epi32(b4(4))];
    let kar = [load_u8x64(&HV8_KARISTIR[0]), load_u8x64(&HV8_KARISTIR[1])];
    let cv: [__m512i; NP] = core::array::from_fn(|k| _mm512_set1_epi32(fvp[k]));
    let idx = super::mem::load_i16x32(&HV8_CIFT);
    // Kaynak satırları `s0 .. s0 + h + 2 NP − 1` sırayla tüketilir (16 bayt/satır): önce tek satır,
    // sonra çiftler (dav1d `.hv_w8` gibi). Denetim pencere kurulurken bir kez yapılır.
    let sw = Pencere::yeni(src, s0 * ss, ss, h + 2 * NP - 1, 16)
        .expect("SIMD yüklemesi dilim sınırını aşıyor");
    let mut si = sw.imlec::<16>(0);
    let cift = |a: __m256i, b: __m256i| {
        _mm512_permutex2var_epi16(_mm512_castsi256_si512(a), idx, _mm512_castsi256_si512(b))
    };
    let [r0] = si.satirlar::<1, 16>();
    let mut t = hv8_yatay(r0, r0, &kar, &c);
    let mut p: [__m512i; NP] = [_mm512_setzero_si512(); NP];
    for pk in p.iter_mut() {
        let [q0, q1] = si.satirlar::<2, 16>();
        let yeni = hv8_yatay(q0, q1, &kar, &c);
        *pk = cift(t, yeni);
        t = yeni;
    }
    let baslangic = _mm512_set1_epi32(if PREP { -480 } else { 0 });
    let cikis = load_u8x64(&HV8_CIKIS);
    let mut dw = put_penceresi::<PREP>(&mut *hd.dst, hd.ds, h, 8);
    let mut di = dw.as_mut().map(|w| w.imlec::<8>(0));
    let mut tw = prep_penceresi::<PREP>(&mut *hd.tmp, h / 2, 32, 32);
    let mut ti = tw.as_mut().map(|w| w.imlec::<32>(0));
    let mut y = 0;
    loop {
        let mut acc = baslangic;
        for k in 0..NP {
            acc = _mm512_dpwssds_epi32(acc, p[k], cv[k]);
        }
        if PREP {
            let r = _mm512_cvtepi32_epi16(_mm512_srai_epi32::<6>(acc));
            if let Some(ti) = ti.as_mut() {
                let [d] = ti.satirlar_mut::<1, 32>();
                store_u8x32(d, r);
            }
        } else if let Some(di) = di.as_mut() {
            let b = _mm512_castsi512_si128(_mm512_permutexvar_epi8(
                cikis,
                _mm512_packus_epi16(acc, acc),
            ));
            let [d0, d1] = di.satirlar_mut::<2, 8>();
            *d0 = _mm_cvtsi128_si64(b).to_le_bytes();
            *d1 = _mm_extract_epi64::<1>(b).to_le_bytes();
        }
        y += 2;
        if y >= h {
            break;
        }
        let [q0, q1] = si.satirlar::<2, 16>();
        let yeni = hv8_yatay(q0, q1, &kar, &c);
        let son_cift = cift(t, yeni);
        p = core::array::from_fn(|k| if k + 1 < NP { p[k + 1] } else { son_cift });
        t = yeni;
    }
}

/// Yalnız yatay, `w ∈ {8, 16}`, bilinear dışı: dav1d `put_8tap`/`prep_8tap`
/// `.h` yöntemi (`vpermb`/`pshufb` + `vpdpbusd`). Satır başına 16 çıktı
/// (`w = 16`) ya da iki satır bir zmm'de (`w = 8`); filtre 8 dokunuşlu
/// düzende (6 dokunuşlu satırların dış katsayıları sıfırdır).
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi,avx512vnni")]
pub(super) fn yol_h_vnni<const FH: usize, const PREP: bool>(
    hd: &mut Hedef<'_>,
    src: &[u8],
    ss: usize,
    w: usize,
    h: usize,
    mx: u8,
) {
    let f = filtre_satiri(FH, w, mx);
    if w == 16 {
        h16_vnni_yatay::<PREP>(hd, src, ss, h, f);
    } else {
        h8_vnni_yatay::<PREP>(hd, src, ss, h, f);
    }
}

/// `put` çıkışı için `h` satır × `w` bayt yazılabilir pencere (`PREP` iken yok): denetim bir kez.
#[inline(always)]
fn put_penceresi<'a, const PREP: bool>(
    dst: &'a mut [u8],
    ds: usize,
    h: usize,
    w: usize,
) -> Option<PencereMut<'a>> {
    if PREP {
        None
    } else {
        Some(PencereMut::yeni(dst, 0, ds, h, w).expect("SIMD saklaması dilim sınırını aşıyor"))
    }
}

/// `prep` çıkışı (`i16` ara tampon) için bayt penceresi: `n` saklama, her biri `w` bayt, saklamalar
/// arası adım `adim` bayt (`PREP` değilse yok). Denetim bir kez.
#[inline(always)]
fn prep_penceresi<'a, const PREP: bool>(
    tmp: &'a mut [i16],
    n: usize,
    adim: usize,
    w: usize,
) -> Option<PencereMut<'a>> {
    if PREP {
        Some(
            PencereMut::yeni(bytemuck::cast_slice_mut::<i16, u8>(tmp), 0, adim, n, w)
                .expect("SIMD saklaması dilim sınırını aşıyor"),
        )
    } else {
        None
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vbmi,avx512vnni")]
fn h16_vnni_yatay<const PREP: bool>(
    hd: &mut Hedef<'_>,
    src: &[u8],
    ss: usize,
    h: usize,
    f: &[i8; 8],
) {
    let b4 =
        |k: usize| i32::from_le_bytes([f[k] as u8, f[k + 1] as u8, f[k + 2] as u8, f[k + 3] as u8]);
    let c0 = _mm512_set1_epi32(b4(0));
    let c1 = _mm512_set1_epi32(b4(4));
    let p0 = load_u8x64(&HV16_PENCERE[0]);
    let p1 = load_u8x64(&HV16_PENCERE[1]);
    let bas = _mm512_set1_epi32(if PREP { 2 } else { 34 });
    let sw = Pencere::yeni(src, 3 * ss, ss, h, 32).expect("SIMD yüklemesi dilim sınırını aşıyor");
    let mut si = sw.imlec::<32>(0);
    let mut dw = put_penceresi::<PREP>(&mut *hd.dst, hd.ds, h, 16);
    let mut di = dw.as_mut().map(|w| w.imlec::<16>(0));
    let mut tw = prep_penceresi::<PREP>(&mut *hd.tmp, h, 32, 32);
    let mut ti = tw.as_mut().map(|w| w.imlec::<32>(0));
    for _ in 0..h {
        let [sr] = si.satirlar::<1, 32>();
        let v = _mm512_castsi256_si512(load_u8x32(sr));
        let acc = _mm512_dpbusd_epi32(bas, _mm512_permutexvar_epi8(p0, v), c0);
        let acc = _mm512_dpbusd_epi32(acc, _mm512_permutexvar_epi8(p1, v), c1);
        if PREP {
            let r = _mm512_cvtsepi32_epi16(_mm512_srai_epi32::<2>(acc));
            if let Some(ti) = ti.as_mut() {
                let [d] = ti.satirlar_mut::<1, 32>();
                store_u8x32(d, r);
            }
        } else if let Some(di) = di.as_mut() {
            let r = _mm512_max_epi32(_mm512_srai_epi32::<6>(acc), _mm512_setzero_si512());
            let [d] = di.satirlar_mut::<1, 16>();
            store_u8x16(d, _mm512_cvtusepi32_epi8(r));
        }
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vbmi,avx512vnni")]
fn h8_vnni_yatay<const PREP: bool>(
    hd: &mut Hedef<'_>,
    src: &[u8],
    ss: usize,
    h: usize,
    f: &[i8; 8],
) {
    let b4 =
        |k: usize| i32::from_le_bytes([f[k] as u8, f[k + 1] as u8, f[k + 2] as u8, f[k + 3] as u8]);
    let c = [_mm512_set1_epi32(b4(0)), _mm512_set1_epi32(b4(4))];
    let kar = [load_u8x64(&HV8_KARISTIR[0]), load_u8x64(&HV8_KARISTIR[1])];
    let bas = _mm512_set1_epi32(if PREP { 2 } else { 34 });
    let hh = h.next_multiple_of(2);
    let sw = Pencere::yeni(src, 3 * ss, ss, hh, 16).expect("SIMD yüklemesi dilim sınırını aşıyor");
    let mut si = sw.imlec::<16>(0);
    let mut dw = put_penceresi::<PREP>(&mut *hd.dst, hd.ds, hh, 8);
    let mut di = dw.as_mut().map(|w| w.imlec::<8>(0));
    let mut tw = prep_penceresi::<PREP>(&mut *hd.tmp, hh / 2, 32, 32);
    let mut ti = tw.as_mut().map(|w| w.imlec::<32>(0));
    for _ in (0..h).step_by(2) {
        let [ra, rb] = si.satirlar::<2, 16>();
        let a = load_u8x16(ra);
        let b = load_u8x16(rb);
        let v = _mm512_mask_broadcast_i32x4(_mm512_broadcast_i32x4(a), 0xff00, b);
        let acc = _mm512_dpbusd_epi32(bas, _mm512_shuffle_epi8(v, kar[0]), c[0]);
        let acc = _mm512_dpbusd_epi32(acc, _mm512_shuffle_epi8(v, kar[1]), c[1]);
        if PREP {
            let r = _mm512_cvtsepi32_epi16(_mm512_srai_epi32::<2>(acc));
            if let Some(ti) = ti.as_mut() {
                let [d] = ti.satirlar_mut::<1, 32>();
                store_u8x32(d, r);
            }
        } else if let Some(di) = di.as_mut() {
            let r = _mm512_max_epi32(_mm512_srai_epi32::<6>(acc), _mm512_setzero_si512());
            let b8 = _mm512_cvtusepi32_epi8(r);
            let [d0, d1] = di.satirlar_mut::<2, 8>();
            *d0 = _mm_cvtsi128_si64(b8).to_le_bytes();
            *d1 = _mm_extract_epi64::<1>(b8).to_le_bytes();
        }
    }
}

/// `w = 16` yalnız dikey, bilinear dışı (dav1d `.v_w16` yöntemi): üç ardışık
/// satır bir zmm'de (`[r0 | r1 | r2]`), tek `vpermb` iki çıkış satırının
/// ikililerini birden kurar (`[lo(r0,r1) | hi(r0,r1) | lo(r1,r2) | hi(r1,r2)]`);
/// `N/2` ikili kayan pencerede, `pmaddubsw` ve toplama zmm'de. Çıkış `put`:
/// iki satır tek `vpmovuswb`; `prep`: iki satır tek 64 baytlık saklama.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi")]
pub(super) fn yol_v16_avx512<const FV: usize, const PREP: bool>(
    hd: &mut Hedef<'_>,
    src: &[u8],
    ss: usize,
    h: usize,
    my: u8,
) {
    let f = filtre_satiri(FV, h, my);
    match tap(FV, h) {
        8 => v16_avx512::<8, PREP>(hd, src, ss, h, &kat_b::<8>(f)),
        6 => v16_avx512::<6, PREP>(hd, src, ss, h, &kat_b::<6>(f)),
        _ => v16_avx512::<4, PREP>(hd, src, ss, h, &kat_b::<4>(f)),
    }
}

static V16_PERM: [u8; 64] = v16_perm();

const fn v16_perm() -> [u8; 64] {
    let mut m = [0u8; 64];
    let mut l = 0;
    while l < 4 {
        let (ra, rb) = if l < 2 { (0, 1) } else { (1, 2) };
        let mut q = 0;
        while q < 16 {
            let r = if q % 2 == 0 { ra } else { rb };
            m[16 * l + q] = (16 * r + (l % 2) * 8 + q / 2) as u8;
            q += 1;
        }
        l += 1;
    }
    m
}

#[target_feature(enable = "avx512f,avx512bw,avx512vbmi")]
fn v16_avx512<const N: usize, const PREP: bool>(
    hd: &mut Hedef<'_>,
    src: &[u8],
    ss: usize,
    h: usize,
    c: &[__m512i; 4],
) {
    let s = (8 - N) / 2;
    let n = N / 2;
    let perm = load_u8x64(&V16_PERM);
    // Kaynak satırları `s .. s + h + N - 1` (sütun 3'ten 16 bayt) sırayla tüketilir.
    let sw = Pencere::yeni(src, s * ss + 3, ss, h + N - 1, 16)
        .expect("SIMD yüklemesi dilim sınırını aşıyor");
    let mut si = sw.imlec::<16>(0);
    let mut dw = put_penceresi::<PREP>(&mut *hd.dst, hd.ds, h, 16);
    let mut di = dw.as_mut().map(|w| w.imlec::<16>(0));
    let hh = h.next_multiple_of(2);
    let mut tw = prep_penceresi::<PREP>(&mut *hd.tmp, hh / 2, 64, 64);
    let mut ti = tw.as_mut().map(|w| w.imlec::<64>(0));
    let kur = |r0: __m128i, r1: __m128i, r2: __m128i| {
        let z =
            _mm512_inserti32x4::<2>(_mm512_inserti32x4::<1>(_mm512_castsi128_si512(r0), r1), r2);
        _mm512_permutexvar_epi8(perm, z)
    };
    let mut satir = [_mm_setzero_si128(); 9];
    for sj in satir.iter_mut().take(N + 1) {
        let [r] = si.satirlar::<1, 16>();
        *sj = load_u8x16(r);
    }
    let mut p = [_mm512_setzero_si512(); 4];
    for (k, pk) in p.iter_mut().enumerate().take(n) {
        *pk = kur(satir[2 * k], satir[2 * k + 1], satir[2 * k + 2]);
    }
    let mut son = satir[N];
    let mut y = 0;
    loop {
        let mut acc = _mm512_maddubs_epi16(p[0], c[0]);
        for k in 1..n {
            acc = _mm512_add_epi16(acc, _mm512_maddubs_epi16(p[k], c[k]));
        }
        let v = yuv_v::<PREP, false>(acc);
        if PREP {
            if let Some(ti) = ti.as_mut() {
                let [d] = ti.satirlar_mut::<1, 64>();
                store_u8x64(d, v);
            }
        } else if let Some(di) = di.as_mut() {
            let b = _mm512_cvtusepi16_epi8(_mm512_max_epi16(v, _mm512_setzero_si512()));
            let [d0, d1] = di.satirlar_mut::<2, 16>();
            store_u8x16(d0, _mm256_castsi256_si128(b));
            store_u8x16(d1, _mm256_extracti128_si256::<1>(b));
        }
        y += 2;
        if y >= h {
            break;
        }
        let [ra, rb] = si.satirlar::<2, 16>();
        let a = load_u8x16(ra);
        let b = load_u8x16(rb);
        let nw = kur(son, a, b);
        p = core::array::from_fn(|k| if k + 1 < n { p[k + 1] } else { nw });
        son = b;
    }
}

/// `vpermb` dizinleri (`w = 8`, dört satır): lane `L` satır `L`'nin
/// penceresi `16L`. bayttan başlar.
static IKILI8: [[u8; 64]; 4] = [ikili8(0), ikili8(1), ikili8(2), ikili8(3)];

const fn ikili8(k: usize) -> [u8; 64] {
    let mut m = [0u8; 64];
    let mut l = 0;
    while l < 4 {
        let mut i = 0;
        while i < 8 {
            m[16 * l + 2 * i] = (16 * l + i + 2 * k) as u8;
            m[16 * l + 2 * i + 1] = (16 * l + i + 2 * k + 1) as u8;
            i += 1;
        }
        l += 1;
    }
    m
}

/// 8 çıktılık yatay pencere (`7 + N` bayt, maskeli) bir 128 bitlik lane'de.
#[target_feature(enable = "avx512f,avx512bw")]
#[inline]
fn pencere8<const N: usize>(src: &[u8], o: usize) -> __m128i {
    _mm512_castsi512_si128(match N {
        8 => load_u8_kz::<15>(chunk(src, o)),
        6 => load_u8_kz::<13>(chunk(src, o)),
        4 => load_u8_kz::<11>(chunk(src, o)),
        _ => load_u8_kz::<9>(chunk(src, o)),
    })
}

/// Ara satırlar `r .. r + 4`'ün yatay süzgeci; `son`'dan sonraki satırlar
/// okunmaz (sıfır kalır).
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi")]
#[inline]
fn h8x4<const N: usize>(
    src: &[u8],
    ss: usize,
    r: usize,
    son: usize,
    c: &[__m512i; 4],
    ix: &[__m512i; 4],
) -> __m512i {
    let s = (8 - N) / 2;
    let satir = |j: usize| {
        if r + j <= son {
            pencere8::<N>(src, (r + j) * ss + s)
        } else {
            _mm_setzero_si128()
        }
    };
    let v = _mm512_inserti32x4::<1>(_mm512_castsi128_si512(satir(0)), satir(1));
    let v = _mm512_inserti32x4::<3>(_mm512_inserti32x4::<2>(v, satir(2)), satir(3));
    let mut acc = _mm512_setzero_si512();
    for k in 0..N / 2 {
        let p = _mm512_permutexvar_epi8(ix[k], v);
        acc = _mm512_add_epi16(acc, _mm512_maddubs_epi16(p, c[k]));
    }
    acc
}

/// Dörtlük penceresinden `m` satır kaymış dörtlük (`q[a]` = satırlar
/// `4a .. 4a + 4`).
#[target_feature(enable = "avx512f,avx512bw")]
#[inline]
fn dortluk_kay(q: &[__m512i; 3], m: usize) -> __m512i {
    let a = m / 4;
    match m % 4 {
        0 => q[a],
        1 => _mm512_alignr_epi64::<2>(q[a + 1], q[a]),
        2 => _mm512_alignr_epi64::<4>(q[a + 1], q[a]),
        _ => _mm512_alignr_epi64::<6>(q[a + 1], q[a]),
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vbmi")]
fn iki8<const NH: usize, const NV: usize, const PREP: bool, const BIL: bool>(
    hd: &mut Hedef<'_>,
    src: &[u8],
    ss: usize,
    h: usize,
    ch: &[__m512i; 4],
    cv: &[__m512i; 4],
) {
    let sv = (8 - NV) / 2;
    let n = NV / 2;
    // Dörtlük penceresi: `m ≤ NV − 1` kayması için gereken dörtlük sayısı.
    let nq = (NV - 1) / 4 + 2;
    let son = h + sv + NV - 2;
    let ix: [__m512i; 4] = core::array::from_fn(|k| load_u8x64(&IKILI8[k]));
    let dortluk = |r: usize| yuv_ara::<BIL>(h8x4::<NH>(src, ss, r, son, ch, &ix));
    let mut q = [_mm512_setzero_si512(); 3];
    for (i, qi) in q.iter_mut().enumerate().take(nq) {
        *qi = dortluk(sv + 4 * i);
    }
    let mut y = 0;
    loop {
        let r = if BIL {
            bilin_dikey::<PREP>(q[0], dortluk_kay(&q, 1), cv)
        } else {
            let mut lo = _mm512_setzero_si512();
            let mut hi = _mm512_setzero_si512();
            for (k, c) in cv.iter().enumerate().take(n) {
                let (a, b) = (dortluk_kay(&q, 2 * k), dortluk_kay(&q, 2 * k + 1));
                lo = _mm512_add_epi32(lo, _mm512_madd_epi16(_mm512_unpacklo_epi16(a, b), *c));
                hi = _mm512_add_epi32(hi, _mm512_madd_epi16(_mm512_unpackhi_epi16(a, b), *c));
            }
            _mm512_packs_epi32(yuv_son::<PREP>(lo), yuv_son::<PREP>(hi))
        };
        if PREP {
            store_i16x32(chunk_mut(hd.tmp, y * 8), r);
        } else {
            let p = _mm512_packus_epi16(r, r);
            let ds = hd.ds;
            let satirlar = [
                _mm512_castsi512_si128(p),
                _mm512_extracti32x4_epi32::<1>(p),
                _mm512_extracti32x4_epi32::<2>(p),
                _mm512_extracti32x4_epi32::<3>(p),
            ];
            for (l, v) in satirlar.into_iter().enumerate() {
                *chunk_mut::<u8, 8>(hd.dst, (y + l) * ds) = _mm_cvtsi128_si64(v).to_le_bytes();
            }
        }
        y += 4;
        if y >= h {
            break;
        }
        q = kaydir(q, nq, dortluk(y + sv + 4 * (nq - 1)));
    }
}

// ---------------------------------------------------------------------------
// Katsayılar, dizinler, yuvarlama
// ---------------------------------------------------------------------------

/// `pmaddubsw` ikilileri: `k < N/2` için `(f[S+2k], f[S+2k+1])` baytları.
#[target_feature(enable = "avx512f,avx512bw")]
#[inline]
fn kat_b<const N: usize>(f: &[i8; 8]) -> [__m512i; 4] {
    let s = (8 - N) / 2;
    let mut c = [_mm512_setzero_si512(); 4];
    for (k, ck) in c.iter_mut().enumerate().take(N / 2) {
        let lo = f[s + 2 * k] as u8;
        let hi = f[s + 2 * k + 1] as u8;
        *ck = _mm512_set1_epi16(i16::from_le_bytes([lo, hi]));
    }
    c
}

/// Bilinear `pmaddubsw` ikilisi `(16 − m, m)`.
#[target_feature(enable = "avx512f,avx512bw")]
#[inline]
fn kat_bilin(m: u8) -> [__m512i; 4] {
    let mut c = [_mm512_setzero_si512(); 4];
    c[0] = _mm512_set1_epi16(i16::from_le_bytes([16 - m, m]));
    c
}

/// `pmaddwd` ikilileri (iki boyutlu dikey geçiş).
#[target_feature(enable = "avx512f,avx512bw")]
#[inline]
fn kat_w<const N: usize>(f: &[i8; 8]) -> [__m512i; 4] {
    let s = (8 - N) / 2;
    let mut c = [_mm512_setzero_si512(); 4];
    for (k, ck) in c.iter_mut().enumerate().take(N / 2) {
        let lo = i32::from(f[s + 2 * k]) & 0xffff;
        let hi = i32::from(f[s + 2 * k + 1]) << 16;
        *ck = _mm512_set1_epi32(hi | lo);
    }
    c
}

/// Bilinear iki boyutlu dikey: [1], [2] `u16` yolu için `16 − m` ve `m`.
#[target_feature(enable = "avx512f,avx512bw")]
#[inline]
fn kat_bilin_w(m: u8) -> [__m512i; 4] {
    let mut c = [_mm512_setzero_si512(); 4];
    c[1] = _mm512_set1_epi16(16 - i16::from(m));
    c[2] = _mm512_set1_epi16(i16::from(m));
    c
}

/// `vpermb` dizinleri: ikili `k`, lane `L` (çıktı `8L..8L+7`), çıktı `i` →
/// pencere baytları `8L+i+2k`, `8L+i+2k+1`.
static IKILI: [[u8; 64]; 4] = [ikili(0), ikili(1), ikili(2), ikili(3)];

const fn ikili(k: usize) -> [u8; 64] {
    let mut m = [0u8; 64];
    let mut l = 0;
    while l < 4 {
        let mut i = 0;
        while i < 8 {
            m[16 * l + 2 * i] = (8 * l + i + 2 * k) as u8;
            m[16 * l + 2 * i + 1] = (8 * l + i + 2 * k + 1) as u8;
            i += 1;
        }
        l += 1;
    }
    m
}

#[target_feature(enable = "avx512f,avx512bw")]
#[inline]
fn ikili_dizin() -> [__m512i; 4] {
    core::array::from_fn(|k| load_u8x64(&IKILI[k]))
}

/// Yalnız yatay: `put` `(Σ+34)>>6`, `prep` `(Σ+2)>>2`; bilinear `put`
/// `(Σ+8)>>4`, `prep` `Σ`.
#[target_feature(enable = "avx512f,avx512bw")]
#[inline]
fn yuv_h<const PREP: bool, const BIL: bool>(v: __m512i) -> __m512i {
    match (PREP, BIL) {
        (false, false) => _mm512_srai_epi16::<6>(_mm512_add_epi16(v, _mm512_set1_epi16(34))),
        (true, false) => _mm512_mulhrs_epi16(v, _mm512_set1_epi16(8192)),
        (false, true) => _mm512_mulhrs_epi16(v, _mm512_set1_epi16(2048)),
        (true, true) => v,
    }
}

/// Yalnız dikey: `put` `(Σ+32)>>6`, `prep` `(Σ+2)>>2`; bilinear `put`
/// `(Σ+8)>>4`, `prep` `Σ`.
#[target_feature(enable = "avx512f,avx512bw")]
#[inline]
fn yuv_v<const PREP: bool, const BIL: bool>(v: __m512i) -> __m512i {
    match (PREP, BIL) {
        (false, false) => _mm512_mulhrs_epi16(v, _mm512_set1_epi16(512)),
        (true, false) => _mm512_mulhrs_epi16(v, _mm512_set1_epi16(8192)),
        (false, true) => _mm512_mulhrs_epi16(v, _mm512_set1_epi16(2048)),
        (true, true) => v,
    }
}

/// İki boyutlu ara satır: 8-tap `(Σ+2)>>2`, bilinear `Σ`.
#[target_feature(enable = "avx512f,avx512bw")]
#[inline]
fn yuv_ara<const BIL: bool>(v: __m512i) -> __m512i {
    if BIL {
        v
    } else {
        _mm512_mulhrs_epi16(v, _mm512_set1_epi16(8192))
    }
}

/// İki boyutlu son adım (`i32`): `put` `(Σ+512)>>10`, `prep` `(Σ+32)>>6`.
#[target_feature(enable = "avx512f,avx512bw")]
#[inline]
fn yuv_son<const PREP: bool>(v: __m512i) -> __m512i {
    if PREP {
        _mm512_srai_epi32::<6>(_mm512_add_epi32(v, _mm512_set1_epi32(32)))
    } else {
        _mm512_srai_epi32::<10>(_mm512_add_epi32(v, _mm512_set1_epi32(512)))
    }
}

/// Bilinear iki boyutlu dikey adım `u16`'da (AVX2 gövdesindeki gerekçe:
/// `t ≤ 65 280`): `put` `(t+128)>>8`, `prep` `(t+8)>>4`.
#[target_feature(enable = "avx512f,avx512bw")]
#[inline]
fn bilin_dikey<const PREP: bool>(a: __m512i, b: __m512i, cv: &[__m512i; 4]) -> __m512i {
    let t = _mm512_add_epi16(_mm512_mullo_epi16(a, cv[1]), _mm512_mullo_epi16(b, cv[2]));
    if PREP {
        _mm512_srli_epi16::<4>(_mm512_add_epi16(t, _mm512_set1_epi16(8)))
    } else {
        _mm512_srli_epi16::<8>(_mm512_add_epi16(t, _mm512_set1_epi16(128)))
    }
}

// ---------------------------------------------------------------------------
// Saklama
// ---------------------------------------------------------------------------

/// `packuswb(a, b)` lane içi qword sırası `[a0 b0 a1 b1 a2 b2 a3 b3]` → sıralı.
#[target_feature(enable = "avx512f,avx512bw")]
#[inline]
fn paket64(a: __m512i, b: __m512i) -> __m512i {
    let sira = _mm512_setr_epi64(0, 2, 4, 6, 1, 3, 5, 7);
    _mm512_permutexvar_epi64(sira, _mm512_packus_epi16(a, b))
}

/// 32 `i16` → `put` 32 bayt ya da `prep` 32 öğe, satır `y` sütun `x`.
#[target_feature(enable = "avx512f,avx512bw")]
#[inline]
fn sakla32<const PREP: bool>(hd: &mut Hedef<'_>, w: usize, y: usize, x: usize, v: __m512i) {
    if PREP {
        store_i16x32(chunk_mut(hd.tmp, y * w + x), v);
    } else {
        let b: __m256i = _mm512_castsi512_si256(paket64(v, v));
        store_u8x32(chunk_mut(hd.dst, y * hd.ds + x), b);
    }
}

/// 64 `i16` (`a` sütun `x..x+32`, `b` `x+32..x+64`).
#[target_feature(enable = "avx512f,avx512bw")]
#[inline]
fn sakla64<const PREP: bool>(
    hd: &mut Hedef<'_>,
    w: usize,
    y: usize,
    x: usize,
    a: __m512i,
    b: __m512i,
) {
    if PREP {
        store_i16x32(chunk_mut(hd.tmp, y * w + x), a);
        store_i16x32(chunk_mut(hd.tmp, y * w + x + 32), b);
    } else {
        store_u8x64(chunk_mut(hd.dst, y * hd.ds + x), paket64(a, b));
    }
}

/// İki çıkış satırı × 32 (dikey yol): `a0` lane'leri `[y: 0..7, y: 16..23,
/// y+1: 0..7, y+1: 16..23]`, `a1` aynı düzende `8..15`, `24..31`.
#[target_feature(enable = "avx512f,avx512bw")]
#[inline]
fn sakla32x2<const PREP: bool>(
    hd: &mut Hedef<'_>,
    w: usize,
    y: usize,
    x: usize,
    a0: __m512i,
    a1: __m512i,
) {
    if PREP {
        let s0 = _mm512_setr_epi64(0, 1, 8, 9, 2, 3, 10, 11);
        let s1 = _mm512_setr_epi64(4, 5, 12, 13, 6, 7, 14, 15);
        store_i16x32(
            chunk_mut(hd.tmp, y * w + x),
            _mm512_permutex2var_epi64(a0, s0, a1),
        );
        store_i16x32(
            chunk_mut(hd.tmp, (y + 1) * w + x),
            _mm512_permutex2var_epi64(a0, s1, a1),
        );
    } else {
        // `packuswb` lane içi: lane 0..1 satır `y` sütun 0..31, lane 2..3 satır `y+1`.
        let p = _mm512_packus_epi16(a0, a1);
        let ds = hd.ds;
        store_u8x32(chunk_mut(hd.dst, y * ds + x), _mm512_castsi512_si256(p));
        store_u8x32(
            chunk_mut(hd.dst, (y + 1) * ds + x),
            _mm512_extracti64x4_epi64::<1>(p),
        );
    }
}

// ---------------------------------------------------------------------------
// Yatay toplam
// ---------------------------------------------------------------------------

/// 32 çıktı: `base` = satırın dolgu ofseti + şeridin blok sütunu. Pencere
/// `base+S .. base+S+31+N` (`W = 31+N` bayt) maskeli yüklenir.
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi")]
#[inline]
fn h32<const N: usize, const W: usize>(
    src: &[u8],
    base: usize,
    c: &[__m512i; 4],
    ix: &[__m512i; 4],
) -> __m512i {
    const { assert!(W == 31 + N && N.is_multiple_of(2) && N >= 2 && N <= 8) };
    let s = (8 - N) / 2;
    let v = load_u8_kz::<W>(chunk(src, base + s));
    let mut acc = _mm512_setzero_si512();
    for k in 0..N / 2 {
        let p = _mm512_permutexvar_epi8(ix[k], v);
        acc = _mm512_add_epi16(acc, _mm512_maddubs_epi16(p, c[k]));
    }
    acc
}

/// [`h32`]'yi `N`'ye uyan pencere boyuyla çağırır.
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi")]
#[inline]
fn h32w<const N: usize>(src: &[u8], base: usize, c: &[__m512i; 4], ix: &[__m512i; 4]) -> __m512i {
    match N {
        8 => h32::<8, 39>(src, base, c, ix),
        6 => h32::<6, 37>(src, base, c, ix),
        4 => h32::<4, 35>(src, base, c, ix),
        _ => h32::<2, 33>(src, base, c, ix),
    }
}

/// Kayan pencere: ilk `n` öğe bir sola kayar, `n-1`. öğe `yeni` olur (AVX2
/// gövdesindeki gerekçe: yeni dizi öğeleri yazmaçta tutar).
#[inline(always)]
fn kaydir<T: Copy, const K: usize>(a: [T; K], n: usize, yeni: T) -> [T; K] {
    core::array::from_fn(|k| {
        if k + 1 < n {
            a[k + 1]
        } else if k + 1 == n {
            yeni
        } else {
            a[k]
        }
    })
}

// ---------------------------------------------------------------------------
// Yollar (`w ≥ 32`)
// ---------------------------------------------------------------------------

/// Kesirsiz yol: genişliği derleme zamanında sabitlenmiş gövdeye ([`kopya_sabit`]) dağıtır.
#[target_feature(enable = "avx512f,avx512bw")]
fn kopya<const PREP: bool>(hd: &mut Hedef<'_>, src: &[u8], ss: usize, w: usize, h: usize) {
    debug_assert!(matches!(w, 32 | 64 | 128));
    match w {
        32 => kopya_sabit::<PREP, 32>(hd, src, ss, h),
        64 => kopya_sabit::<PREP, 64>(hd, src, ss, h),
        _ => kopya_sabit::<PREP, 128>(hd, src, ss, h),
    }
}

/// `h` satır × `W` piksel: `put` olduğu gibi kopyalar, `prep` `piksel << 4` yazar. Satır başına
/// tek uzunluk denetimi yapılır; satır içi erişimler sabit boylu diziler üzerindedir.
#[target_feature(enable = "avx512f,avx512bw")]
#[inline]
fn kopya_sabit<const PREP: bool, const W: usize>(
    hd: &mut Hedef<'_>,
    src: &[u8],
    ss: usize,
    h: usize,
) {
    if h == 0 {
        return;
    }
    let bas = 3 * ss + 3;
    let satirlar = src[bas..bas + (h - 1) * ss + W].chunks(ss);
    if PREP {
        for (d, s) in hd.tmp.as_chunks_mut::<W>().0[..h].iter_mut().zip(satirlar) {
            let s: &[u8; W] = s.first_chunk().expect("kaynak satırı W piksel");
            for x in (0..W).step_by(32) {
                let v = _mm512_cvtepu8_epi16(load_u8x32(chunk(s, x)));
                store_i16x32(chunk_mut(d, x), _mm512_slli_epi16::<4>(v));
            }
        }
    } else {
        let ds = hd.ds;
        let hedef = hd.dst[..(h - 1) * ds + W].chunks_mut(ds);
        for (d, s) in hedef.zip(satirlar) {
            let s: &[u8; W] = s.first_chunk().expect("kaynak satırı W piksel");
            let d: &mut [u8; W] = d.first_chunk_mut().expect("hedef satırı W piksel");
            if W == 32 {
                store_u8x32(chunk_mut(d, 0), load_u8x32(chunk(s, 0)));
            } else {
                for x in (0..W).step_by(64) {
                    store_u8x64(chunk_mut(d, x), load_u8x64(chunk(s, x)));
                }
            }
        }
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vbmi")]
#[inline]
fn yatay<const N: usize, const PREP: bool, const BIL: bool>(
    hd: &mut Hedef<'_>,
    src: &[u8],
    ss: usize,
    w: usize,
    h: usize,
    c: &[__m512i; 4],
) {
    let ix = ikili_dizin();
    if w == 32 {
        for y in 0..h {
            let v = yuv_h::<PREP, BIL>(h32w::<N>(src, (y + 3) * ss, c, &ix));
            sakla32::<PREP>(hd, w, y, 0, v);
        }
        return;
    }
    for y in 0..h {
        let o = (y + 3) * ss;
        for x in (0..w).step_by(64) {
            let a = yuv_h::<PREP, BIL>(h32w::<N>(src, o + x, c, &ix));
            let b = yuv_h::<PREP, BIL>(h32w::<N>(src, o + x + 32, c, &ix));
            sakla64::<PREP>(hd, w, y, x, a, b);
        }
    }
}

/// `[a | b]` (iki 32 baytlık satır) zmm.
#[target_feature(enable = "avx512f,avx512bw")]
#[inline]
fn cift(a: __m256i, b: __m256i) -> __m512i {
    _mm512_inserti64x4::<1>(_mm512_castsi256_si512(a), b)
}

/// Yalnız dikey, 32 sütunluk şerit, iki çıkış satırı bir zmm'de: `X_j =
/// [satır j | satır j+1]`; ikili `k` `unpack(X_j, X_{j+1})` (`j = y+S+2k`) iki
/// satırın ikilisini birden kurar; ikililer iki satırlık kayan pencerede.
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi")]
#[inline]
fn dikey<const N: usize, const PREP: bool, const BIL: bool>(
    hd: &mut Hedef<'_>,
    src: &[u8],
    ss: usize,
    w: usize,
    h: usize,
    c: &[__m512i; 4],
) {
    let s = (8 - N) / 2;
    let n = N / 2;
    for x in (0..w).step_by(32) {
        let yuk = |j: usize| load_u8x32(chunk(src, j * ss + 3 + x));
        let mut lo = [_mm512_setzero_si512(); 4];
        let mut hi = [_mm512_setzero_si512(); 4];
        let mut satir = [_mm512_castsi512_si256(_mm512_setzero_si512()); 9];
        for (j, sj) in satir.iter_mut().enumerate().take(N + 1) {
            *sj = yuk(s + j);
        }
        for k in 0..n {
            let x0 = cift(satir[2 * k], satir[2 * k + 1]);
            let x1 = cift(satir[2 * k + 1], satir[2 * k + 2]);
            lo[k] = _mm512_unpacklo_epi8(x0, x1);
            hi[k] = _mm512_unpackhi_epi8(x0, x1);
        }
        let mut son = satir[N];
        let mut y = 0;
        // Sonraki iki yeni satırın ofseti (satır `y+S+N−1`, `y = 2`'de).
        let mut oa = (s + N + 1) * ss + 3 + x;
        loop {
            let mut a0 = _mm512_setzero_si512();
            let mut a1 = _mm512_setzero_si512();
            for k in 0..n {
                a0 = _mm512_add_epi16(a0, _mm512_maddubs_epi16(lo[k], c[k]));
                a1 = _mm512_add_epi16(a1, _mm512_maddubs_epi16(hi[k], c[k]));
            }
            sakla32x2::<PREP>(hd, w, y, x, yuv_v::<PREP, BIL>(a0), yuv_v::<PREP, BIL>(a1));
            y += 2;
            if y >= h {
                break;
            }
            let a = load_u8x32(chunk(src, oa));
            let b = load_u8x32(chunk(src, oa + ss));
            oa += 2 * ss;
            let x0 = cift(son, a);
            let x1 = cift(a, b);
            lo = kaydir(lo, n, _mm512_unpacklo_epi8(x0, x1));
            hi = kaydir(hi, n, _mm512_unpackhi_epi8(x0, x1));
            son = b;
        }
    }
}

/// İki boyutlu yol, 32 sütunluk şerit: `NH` tap yatay → `i16` ara satır, `NV`
/// tap dikey (`pmaddwd`); ara satırlar kayan pencerede.
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi")]
fn iki<const NH: usize, const NV: usize, const PREP: bool, const BIL: bool>(
    hd: &mut Hedef<'_>,
    src: &[u8],
    ss: usize,
    w: usize,
    h: usize,
    ch: &[__m512i; 4],
    cv: &[__m512i; 4],
) {
    let sv = (8 - NV) / 2;
    let n = NV / 2;
    let ix = ikili_dizin();
    for x in (0..w).step_by(32) {
        let ara = |j: usize| yuv_ara::<BIL>(h32w::<NH>(src, j * ss + x, ch, &ix));
        let mut m = [_mm512_setzero_si512(); 8];
        for (j, mj) in m.iter_mut().enumerate().take(NV - 1) {
            *mj = ara(sv + j);
        }
        for y in 0..h {
            m[NV - 1] = ara(y + sv + NV - 1);
            let r = if BIL {
                bilin_dikey::<PREP>(m[0], m[1], cv)
            } else {
                let mut lo = _mm512_setzero_si512();
                let mut hi = _mm512_setzero_si512();
                for k in 0..n {
                    let (a, b) = (m[2 * k], m[2 * k + 1]);
                    lo =
                        _mm512_add_epi32(lo, _mm512_madd_epi16(_mm512_unpacklo_epi16(a, b), cv[k]));
                    hi =
                        _mm512_add_epi32(hi, _mm512_madd_epi16(_mm512_unpackhi_epi16(a, b), cv[k]));
                }
                _mm512_packs_epi32(yuv_son::<PREP>(lo), yuv_son::<PREP>(hi))
            };
            sakla32::<PREP>(hd, w, y, x, r);
            m = kaydir(m, NV, m[NV - 1]);
        }
    }
}

/// İki tam piksel kaynağın ortalaması ([`crate::dsp::ortalama`]): `n` baytlık satır, `OGE` öğe
/// boyu (1: 8 bpc, 2: 10/12 bpc). Pencereler bir kez denetlenir; 16 bayt ve altı ortak gövdenin bu
/// komut kümesiyle derlenen kopyasıdır.
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
#[inline(never)]
pub(super) fn ortala<const OGE: usize>(
    dst: &mut [u8],
    ds: usize,
    a: (&[u8], usize),
    b: (&[u8], usize),
    n: usize,
    h: usize,
) {
    match n {
        32 => ortala_genis::<OGE, 32>(dst, ds, a, b, h),
        64 => ortala_genis::<OGE, 64>(dst, ds, a, b, h),
        128 => ortala_genis::<OGE, 128>(dst, ds, a, b, h),
        256 => ortala_genis::<OGE, 256>(dst, ds, a, b, h),
        _ => crate::dsp::ortalama::ortala::<OGE>(dst, ds, a, b, n, h),
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
#[inline]
fn ortala_genis<const OGE: usize, const N: usize>(
    dst: &mut [u8],
    ds: usize,
    a: (&[u8], usize),
    b: (&[u8], usize),
    h: usize,
) {
    let pa = Pencere::yeni(a.0, 0, a.1, h, N).expect("ortala: kaynak dışında");
    let pb = Pencere::yeni(b.0, 0, b.1, h, N).expect("ortala: kaynak dışında");
    let mut pd = PencereMut::yeni(dst, 0, ds, h, N).expect("ortala: hedef dışında");
    let (mut ia, mut ib, mut id) = (pa.imlec::<N>(0), pb.imlec::<N>(0), pd.imlec::<N>(0));
    for _ in 0..h {
        let [a] = ia.satirlar::<1, N>();
        let [b] = ib.satirlar::<1, N>();
        let [d] = id.satirlar_mut::<1, N>();
        if N == 32 {
            let (a, b) = (load_u8x32(chunk(a, 0)), load_u8x32(chunk(b, 0)));
            let v = if OGE == 1 {
                _mm256_avg_epu8(a, b)
            } else {
                _mm256_avg_epu16(a, b)
            };
            store_u8x32(chunk_mut(d, 0), v);
            continue;
        }
        for x in (0..N).step_by(64) {
            let (a, b) = (load_u8x64(chunk(a, x)), load_u8x64(chunk(b, x)));
            let v = if OGE == 1 {
                _mm512_avg_epu8(a, b)
            } else {
                _mm512_avg_epu16(a, b)
            };
            store_u8x64(chunk_mut(d, x), v);
        }
    }
}

/// Tam piksel `put` blok kopyası (kesirsiz MV, blok kaynak düzleminin içinde):
/// `ph` satır × `N` bayt; sınır denetimi bir kez yapılır, satır döngüsü
/// denetimsizdir ([`kopya_satirlar`]). Doğrudan `put`'a dağıtım katmanlarını
/// atlar (dav1d `mc()` kesirsiz kopyası).
#[inline(always)]
pub fn kopya_blok<const N: usize>(
    dst: &mut [u8],
    doff: usize,
    ds: usize,
    src: &[u8],
    soff: usize,
    ss: usize,
    ph: usize,
) {
    kopya_satirlar::<N>(&mut dst[doff..], ds, src, soff, ss, ph);
}
