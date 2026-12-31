//! MC 16 bpc (10/12 bit) AVX2 `put`/`prep` çekirdekleri — F4-MC c (P34):
//! `mc[0..9]`, `mct[0..9]` (9 adet 8-tap birleşimi + bilinear).
//!
//! ## Sözleşme (P32 kopyasız sözleşmesinin 16 bpc karşılığı)
//!
//! `src` dolgu hücresinin başıdır (blok satırı −3, sütunu −3); pikseller `u16`
//! (yerel bayt sırası), satır adımları **bayt**. Girişte O(1)
//! [`crate::dsp::mc::simd16_sozlesmesi`]: `w` 2'nin kuvveti 2…128, `h` çift
//! 2…128, `mx, my < 16`, kaynak satır adımı `≥ (w+7)·2`, kaynak dilimi
//! `(h+6)·ss + (w+7)·2 + K` bayt, bit derinliği 10/12 ve `bitdepth_max` tutarlı;
//! `put` hedefi `(h−1)·ds + 2w` bayt, `prep` `tmp` `w·h` öğe. Sözleşme dışı
//! girdi skalere devreder ve sayılır.
//!
//! **Okuma bölgesi:** satır `0..=h+6`, sütun `0..=w+6` (`(h+7)` × `(w+7)` piksel).
//! `w ≥ 8` şeritleri satır başına 15 piksel okur ve bölgenin içinde biter; `w ≤ 4`
//! yolu 8 piksellik yüklemelerle satır bölgesini en çok 2 piksel (4 bayt ≤ `K`) aşar
//! (`w = 2`: sütun 10'a kadar, bölge 8'e kadar). Aşan baytlar çıktıya karışmaz (yalnız
//! yazılmayan sütunlara gider).
//! **Yazma** yalnız `h` satır × `w` piksel (`prep`: `w·h` öğe).
//!
//! ## Yöntem
//!
//! - **Tap ikilileri:** `N`-tap filtre `S = (8−N)/2`. sütundan başlayan `P = N/2`
//!   ikiliyle (`pmaddwd`, katsayı ikilisi `(f[S+2i], f[S+2i+1])`): boyut ≤ 4 dört tap,
//!   regular / smooth altı, sharp sekiz, bilinear `(16−m, m)` iki tap (`P = 1, S = 3`).
//!   Pikseller ≤ 4095 olduğundan `i16` olarak çarpılır.
//! - **Şerit:** 8 sütun × 2 satır, satır başına bir ymm şeridi. Dikey geçişte satır ikilisi
//!   (`punpck{l,h}wd`) bir kez açılır ve katıldığı `P` çıktı satır çiftinin toplamına
//!   eklenir; ara satır halkası yoktur, şerit aşağı doğru yazmaçlarda yürür.
//! - **Yatay:** çift çıktılar `x + S + 2i`, tek çıktılar `x + S + 2i + 1` piksel ofsetinden
//!   (`dword j` = çıktı `2j` / `2j + 1`); 16 bitlik sıralı satır, çift toplamın sağa, tek
//!   toplamın sola kaydırılıp harmanlanmasıyla çıkar. `w ≤ 4`te piksel ikilileri `pshufb` ile.
//! - **Ölçek:** kaydırmalar derleme zamanı sabiti olsun diye katsayılar 10 / 12 bite göre
//!   `·4` alınır (bilinear 64 ölçeğine getirilir): ara geçiş `>> 4`, iki boyutlu `put`
//!   `>> 10`, `prep` `>> 6`, tek boyutlu `put` `>> 6`.
//! - **Yuvarlama** (`ib` = 10 bitte 4, 12 bitte 2; dav1d `mc_tmpl.c`): 8-tap ara
//!   `(Σ + r) >> (6−ib)`, `put` yalnız yatay `(Σ + 32 + r) >> 6`, yalnız dikey
//!   `(Σ + 32) >> 6`, iki boyutlu `(Σ + r') >> (6+ib)`; `prep` yalnız yatay/dikey
//!   `(Σ + r) >> (6−ib)`, iki boyutlu `(Σ + 32) >> 6`, sonra `− PREP_BIAS`
//!   (8192); kopya `(p << ib) − 8192`. Tap toplamı 64 olduğundan iki boyutlu `put`
//!   yuvarlaması ve `prep` payı yatay geçişin yuvarlamasına katılır.
//!
//! `unsafe` yalnız belirteçli girişlerdeki `#[target_feature]` çağrısıdır
//! (`put16_giris`/`prep16_giris`); dosya `audit::UNSAFE_EXEMPTIONS` defterinde
//! kayıtlıdır. Yükleme/saklama [`super::mem`] yardımcılarıyla yapılır.

#![allow(unsafe_code)]
#![allow(clippy::too_many_arguments)]

use super::mc::{BILIN, filtre_satiri, prep_skaler, put_skaler};
use super::mem::{
    PencereMut, chunk, chunk_mut, kopya_satirlar, load_u8x16, load_u8x32, store_i16x8,
    store_i16x16, store_u8x4, store_u8x8, store_u8x16, store_u8x32,
};
use crate::cpu::Avx2Token;
use crate::dsp::mc::{McPrepFn, McPutFn, simd16_sozlesmesi, skaler_devri_say};
use crate::frame::BitDepth;
use core::arch::x86_64::{
    __m128i, __m256i, _mm_cvtepi8_epi16, _mm_cvtsi32_si128, _mm_cvtsi64_si128, _mm_cvtsi128_si32,
    _mm_cvtsi128_si64, _mm_mullo_epi16, _mm_set1_epi16, _mm_set1_epi32, _mm_sll_epi16,
    _mm_srli_si128, _mm_sub_epi16, _mm256_add_epi32, _mm256_blend_epi16,
    _mm256_broadcastsi128_si256, _mm256_castsi128_si256, _mm256_castsi256_si128,
    _mm256_extracti128_si256, _mm256_inserti128_si256, _mm256_madd_epi16, _mm256_max_epi16,
    _mm256_min_epi16, _mm256_min_epu16, _mm256_mullo_epi16, _mm256_packs_epi32,
    _mm256_packus_epi32, _mm256_permute2x128_si256, _mm256_set1_epi16, _mm256_set1_epi32,
    _mm256_setr_epi8, _mm256_setzero_si256, _mm256_shuffle_epi8, _mm256_shuffle_epi32,
    _mm256_slli_epi32, _mm256_srai_epi32, _mm256_srli_epi32, _mm256_sub_epi16,
    _mm256_unpackhi_epi16, _mm256_unpacklo_epi16,
};

/// `prep` ara değerinden çıkarılan sabit (dav1d `PREP_BIAS`, 16 bpc).
const PREP_BIAS: i32 = 8192;

/// Hedef: `put` için bayt düzlemi (adım bayt), `prep` için `tmp` (adım `w`).
pub(super) struct Hedef<'a> {
    pub(super) dst: &'a mut [u8],
    pub(super) ds: usize,
    pub(super) tmp: &'a mut [i16],
}

/// Bir çağrının çekirdek değerleri; katsayılar 64 ölçekli tabloya göre derinlik katsayısıyla
/// çarpılmıştır (kaydırmalar böylece derleme zamanı sabiti).
#[derive(Clone, Copy)]
pub(super) struct Is {
    /// Kaynak satır adımı (bayt); `u32`: `adım + pencere` taşmaz, satır çifti tek denetimle
    /// alınır ([`satir_cifti`]).
    pub(super) ss: u32,
    pub(super) w: usize,
    pub(super) h: usize,
    /// Yatay ve dikey katsayılar (`i16`, ilk tap ikilisi başta, her şeritte aynı).
    pub(super) kh: __m256i,
    pub(super) kv: __m256i,
    /// Yatay geçişin yuvarlaması (iki boyutluda ikinci geçişin yuvarlaması / `prep` payı içinde).
    pub(super) rh: i32,
    /// Dikey geçişin yuvarlaması (`prep` yalnız dikeyde `− PREP_BIAS` içinde).
    pub(super) rv: i32,
    /// `put` kırpma sınırı.
    pub(super) max: i16,
}

// ---------------------------------------------------------------------------
// Giriş
// ---------------------------------------------------------------------------

/// `put` girişi: sözleşme denetimi + AVX2 gövdesi ya da skaler devir.
fn put16_giris<const FH: usize, const FV: usize>(
    dst: &mut [u8],
    dst_stride: usize,
    src: &[u8],
    src_stride: usize,
    w: usize,
    h: usize,
    mx: u8,
    my: u8,
    bit_depth: BitDepth,
    bitdepth_max: u16,
) {
    let ok = h >= 1
        && w.checked_mul(2).is_some_and(|w2| {
            dst_stride >= w2
                && (h - 1)
                    .checked_mul(dst_stride)
                    .and_then(|v| v.checked_add(w2))
                    .is_some_and(|son| {
                        simd16_sozlesmesi(
                            src.len(),
                            src_stride,
                            w,
                            h,
                            mx,
                            my,
                            bit_depth,
                            bitdepth_max,
                            dst.len(),
                            son,
                        )
                    })
        });
    if !ok {
        skaler_devri_say();
        put_skaler::<FH, FV>(
            dst,
            dst_stride,
            src,
            src_stride,
            w,
            h,
            mx,
            my,
            bit_depth,
            bitdepth_max,
        );
        return;
    }
    let mut hd = Hedef {
        dst,
        ds: dst_stride,
        tmp: &mut [],
    };
    // SAFETY: (1) ISA: bu işlevin adresi yalnız `Avx2Token` ile verilir
    // (`put16_fn`); belirteç AVX2 tespitinin kanıtıdır. (2) sınır:
    // `simd16_sozlesmesi` kaynak bölgesini + `MC_KUYRUK`'u ve hedefte `h` satır ×
    // `2w` baytı kapsar; gövde erişimleri dilim/dizi denetimlidir. (3)
    // hizalama/takma ad: `dst` tek `&mut`, `src` `&`; ödünç kuralları çakışmayı dışlar.
    unsafe { govde::<false>(&mut hd, src, src_stride, w, h, FH, FV, mx, my, bitdepth_max) }
}

/// `prep` girişi: sözleşme denetimi + AVX2 gövdesi ya da skaler devir.
fn prep16_giris<const FH: usize, const FV: usize>(
    tmp: &mut [i16],
    src: &[u8],
    src_stride: usize,
    w: usize,
    h: usize,
    mx: u8,
    my: u8,
    bit_depth: BitDepth,
    bitdepth_max: u16,
) {
    let ok = w.checked_mul(h).is_some_and(|wh| {
        simd16_sozlesmesi(
            src.len(),
            src_stride,
            w,
            h,
            mx,
            my,
            bit_depth,
            bitdepth_max,
            tmp.len(),
            wh,
        )
    });
    if !ok {
        skaler_devri_say();
        prep_skaler::<FH, FV>(tmp, src, src_stride, w, h, mx, my, bit_depth, bitdepth_max);
        return;
    }
    let mut hd = Hedef {
        dst: &mut [],
        ds: 0,
        tmp,
    };
    // SAFETY: (1) ISA: bu işlevin adresi yalnız `Avx2Token` ile verilir
    // (`prep16_fn`); belirteç AVX2 tespitinin kanıtıdır. (2) sınır:
    // `simd16_sozlesmesi` kaynak bölgesini + `MC_KUYRUK`'u ve `tmp`'de `w·h` öğeyi
    // kapsar; erişimler denetimlidir. (3) hizalama/takma ad: `tmp` tek `&mut`,
    // `src` `&`.
    unsafe { govde::<true>(&mut hd, src, src_stride, w, h, FH, FV, mx, my, bitdepth_max) }
}

/// Tap sınıfı: tap ikilisi sayısı `P`, ilk tap `S`.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Tap {
    /// Bilinear: `(1, 3)`.
    Iki,
    /// Boyut ≤ 4: `(2, 2)`.
    Dort,
    /// Regular / smooth: `(3, 1)`.
    Alti,
    /// Sharp: `(4, 0)`.
    Sekiz,
}

/// Süzgeç türü `t`, boyut (`w` ya da `h`) ve alt piksel `m ≥ 1` için tap sınıfı ile `kat`
/// (`i16`, bütün sözcüklerde aynı) ile çarpılmış katsayılar: ilk tap ikilisi 0. dword'de.
#[target_feature(enable = "avx2")]
#[inline]
pub(super) fn katsayi(t: usize, boyut: usize, m: u8, kat: __m128i) -> (Tap, __m256i) {
    let (tap, v) = if t == BILIN {
        // `(16−m, m)` 8-tap tabloların 64 ölçeğinde.
        let m = i32::from(m) * 4;
        (Tap::Iki, _mm_set1_epi32((64 - m) | (m << 16)))
    } else {
        let f = filtre_satiri(t, boyut, m).map(i8::cast_unsigned);
        let v = _mm_cvtepi8_epi16(_mm_cvtsi64_si128(i64::from_le_bytes(f)));
        if boyut <= 4 {
            (Tap::Dort, _mm_srli_si128::<4>(v))
        } else if t == 2 {
            (Tap::Sekiz, v)
        } else {
            (Tap::Alti, _mm_srli_si128::<2>(v))
        }
    };
    (tap, _mm256_broadcastsi128_si256(_mm_mullo_epi16(v, kat)))
}

/// Yol seçimi: kopya / yalnız yatay / yalnız dikey / iki boyutlu ve tap sınıfları. Süzgeç türleri
/// (`fh`, `fv`) değerdir: her çekirdek ikilide `PREP` başına bir kez bulunur.
#[target_feature(enable = "avx2")]
fn govde<const PREP: bool>(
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
    // Tek kaydırmalık ölçek: ara geçiş 10 bitte `>> 2` yerine `·4 >> 4`; iki boyutlu `put`
    // dikey 12 bitte `>> 8` yerine `·4 >> 10`.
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
        return match (tap, w <= 4) {
            (Tap::Iki, false) => yol_h::<PREP, 1, 3>(hd, src, &d),
            (Tap::Iki, true) => yol_h4::<PREP, 1, 3>(hd, src, &d),
            (Tap::Dort, _) => yol_h4::<PREP, 2, 2>(hd, src, &d),
            (Tap::Alti, _) => yol_h::<PREP, 3, 1>(hd, src, &d),
            (Tap::Sekiz, _) => yol_h::<PREP, 4, 0>(hd, src, &d),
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
    // `put`: (Σ + r) >> (6 + ib), `prep`: (Σ + 32) >> 6 − bias. Tap toplamı 64 olduğundan
    // `put` yuvarlaması (64 · 2^(ib−1)) ve `prep` payı ara değere `2^(ib−1)` / `− bias`
    // eklenerek yatay geçişin yuvarlamasına katılır.
    let (th, tv);
    (th, d.kh) = katsayi(fh, w, mx, _mm_set1_epi16(kat_ara));
    (tv, d.kv) = katsayi(fv, h, my, _mm_set1_epi16(if PREP { 1 } else { kat_son }));
    if PREP {
        (d.rh, d.rv) = (8 - bias, 32);
    } else {
        d.rh = 8 + ((1 << (ib - 1)) << 4);
    }
    match (th, tv, w <= 4) {
        (Tap::Iki, _, false) => yol_hv::<PREP, 1, 3, 1, 3>(hd, src, &d),
        (Tap::Iki, _, true) => yol_hv4::<PREP, 1, 3, 1, 3>(hd, src, &d),
        (Tap::Dort, Tap::Dort, _) => yol_hv4::<PREP, 2, 2, 2, 2>(hd, src, &d),
        (Tap::Dort, Tap::Sekiz, _) => yol_hv4::<PREP, 2, 2, 4, 0>(hd, src, &d),
        (Tap::Dort, _, _) => yol_hv4::<PREP, 2, 2, 3, 1>(hd, src, &d),
        (Tap::Alti, Tap::Dort, _) => yol_hv::<PREP, 3, 1, 2, 2>(hd, src, &d),
        (Tap::Alti, Tap::Sekiz, _) => yol_hv::<PREP, 3, 1, 4, 0>(hd, src, &d),
        (Tap::Alti, _, _) => yol_hv::<PREP, 3, 1, 3, 1>(hd, src, &d),
        (Tap::Sekiz, Tap::Dort, _) => yol_hv::<PREP, 4, 0, 2, 2>(hd, src, &d),
        (Tap::Sekiz, Tap::Sekiz, _) => yol_hv::<PREP, 4, 0, 4, 0>(hd, src, &d),
        (Tap::Sekiz, _, _) => yol_hv::<PREP, 4, 0, 3, 1>(hd, src, &d),
    }
}

// ---------------------------------------------------------------------------
// Ortak yardımcılar
// ---------------------------------------------------------------------------

/// Bir satırın `w ≥ 8` şeridinde okunan bölgesi: 8 çıktı × 8 tap = 15 piksel.
const PENCERE8: usize = 30;
/// Bir satırın `w ≤ 4` yolunda okunan bölgesi: 11 piksel.
const PENCERE4: usize = 22;

/// `o` ve `o + ss` ofsetlerinden `N`'er bayt; iki satır tek uzunluk denetimiyle.
#[inline(always)]
pub(super) fn satir_cifti<const N: usize>(src: &[u8], o: usize, ss: usize) -> (&[u8; N], &[u8; N]) {
    let p = &src[o..][..ss + N];
    (chunk(p, 0), chunk(p, ss))
}

/// İki satırın aynı sütunundan 8'er piksel: `[a | b]`.
#[target_feature(enable = "avx2")]
#[inline]
fn yukle2(a: &[u8; 16], b: &[u8; 16]) -> __m256i {
    _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(load_u8x16(a)), load_u8x16(b))
}

/// Tap ikilileri ayrı ayrı bütün dword'lere yayılmış.
#[target_feature(enable = "avx2")]
#[inline]
fn kat256(k: __m256i) -> [__m256i; 4] {
    [
        _mm256_shuffle_epi32::<0x00>(k),
        _mm256_shuffle_epi32::<0x55>(k),
        _mm256_shuffle_epi32::<0xAA>(k),
        _mm256_shuffle_epi32::<0xFF>(k),
    ]
}

/// İki satırın 8'er çıktısının yatay tap toplamları + `r`: çift çıktılar `x + S + 2i`, tek
/// çıktılar `x + S + 2i + 1` piksel ofsetinden (`dword j` = çıktı `2j` / `2j + 1`).
#[target_feature(enable = "avx2")]
#[inline]
fn yatay_toplam<const P: usize, const S: usize>(
    a: &[u8; PENCERE8],
    b: &[u8; PENCERE8],
    k: &[__m256i; 4],
    r: __m256i,
) -> (__m256i, __m256i) {
    let (mut cift, mut tek) = (r, r);
    for (i, ki) in k.iter().enumerate().take(P) {
        let o = 2 * (S + 2 * i);
        cift = _mm256_add_epi32(
            cift,
            _mm256_madd_epi16(yukle2(chunk(a, o), chunk(b, o)), *ki),
        );
        let o = o + 2;
        tek = _mm256_add_epi32(
            tek,
            _mm256_madd_epi16(yukle2(chunk(a, o), chunk(b, o)), *ki),
        );
    }
    (cift, tek)
}

/// Yatay ara satır çifti (`i16`, sıralı 8'er değer): çift toplamların 4..20. bitleri düşük
/// sözcüğe, tek toplamların aynı bitleri yüksek sözcüğe (paketleme ve şerit açma yok; ara
/// değer `i16`'ya sığar).
#[target_feature(enable = "avx2")]
#[inline]
fn yatay_ara<const P: usize, const S: usize>(
    a: &[u8; PENCERE8],
    b: &[u8; PENCERE8],
    k: &[__m256i; 4],
    r: __m256i,
) -> __m256i {
    let (cift, tek) = yatay_toplam::<P, S>(a, b, k, r);
    _mm256_blend_epi16::<0xAA>(_mm256_srli_epi32::<4>(cift), _mm256_slli_epi32::<12>(tek))
}

/// `w ≤ 4`: iki satırın 4'er çıktısının yatay tap toplamları + `r` (`i32`, `[a | b]`).
#[target_feature(enable = "avx2")]
#[inline]
fn yatay4<const P: usize, const S: usize>(
    a: &[u8; PENCERE4],
    b: &[u8; PENCERE4],
    k: &[__m256i; 4],
    r: __m256i,
) -> __m256i {
    const {
        assert!(P <= 2);
    }
    // Piksel ikilileri (0,1) (1,2) (2,3) (3,4) ve (2,3) (3,4) (4,5) (5,6).
    let ikili = [
        _mm256_setr_epi8(
            0, 1, 2, 3, 2, 3, 4, 5, 4, 5, 6, 7, 6, 7, 8, 9, 0, 1, 2, 3, 2, 3, 4, 5, 4, 5, 6, 7, 6,
            7, 8, 9,
        ),
        _mm256_setr_epi8(
            4, 5, 6, 7, 6, 7, 8, 9, 8, 9, 10, 11, 10, 11, 12, 13, 4, 5, 6, 7, 6, 7, 8, 9, 8, 9, 10,
            11, 10, 11, 12, 13,
        ),
    ];
    let v = yukle2(chunk(a, 2 * S), chunk(b, 2 * S));
    let mut t = r;
    for i in 0..P {
        t = _mm256_add_epi32(t, _mm256_madd_epi16(_mm256_shuffle_epi8(v, ikili[i]), k[i]));
    }
    t
}

/// Dikey süzgecin birikimi: satır ikilisi `q` (çıktı satırı `y`'nin son tap ikilisi) `P` çıktı
/// satır çiftine katılır; dönen değer `y` (ve üst şeritte `y + 1`) için tamamlanmış toplamdır.
/// `b[i]`: `y + 2(i + 1)` çıktısının şimdiye kadarki toplamı.
#[target_feature(enable = "avx2")]
#[inline]
fn biriktir<const P: usize>(b: &mut [__m256i; 3], q: __m256i, k: &[__m256i; 4]) -> __m256i {
    if P == 1 {
        return _mm256_madd_epi16(q, k[0]);
    }
    let cikti = _mm256_add_epi32(b[0], _mm256_madd_epi16(q, k[P - 1]));
    for i in 0..P - 2 {
        b[i] = _mm256_add_epi32(b[i + 1], _mm256_madd_epi16(q, k[P - 2 - i]));
    }
    b[P - 2] = _mm256_madd_epi16(q, k[0]);
    cikti
}

/// `[önceki çiftin üst satırı | bu çiftin alt satırı]`: `v`'nin bir satır yukarısı.
#[target_feature(enable = "avx2")]
#[inline]
fn bir_ust(onceki: __m256i, v: __m256i) -> __m256i {
    _mm256_permute2x128_si256::<0x21>(onceki, v)
}

/// Son kaydırma ve paketleme: `put` `packusdw` + `pminuw(max)`, `prep` `packssdw`
/// (`− PREP_BIAS` yuvarlamanın içindedir).
#[target_feature(enable = "avx2")]
#[inline]
fn paketle<const PREP: bool, const KAY: i32>(lo: __m256i, hi: __m256i, max: __m256i) -> __m256i {
    let (lo, hi) = (_mm256_srai_epi32::<KAY>(lo), _mm256_srai_epi32::<KAY>(hi));
    if PREP {
        _mm256_packs_epi32(lo, hi)
    } else {
        _mm256_min_epu16(_mm256_packus_epi32(lo, hi), max)
    }
}

/// `v`'nin iki şeridini `y` ve `y + 1` satırlarının `x..x + 8` çıktılarına yazar.
#[target_feature(enable = "avx2")]
#[inline]
fn yaz8<const PREP: bool>(hd: &mut Hedef<'_>, w: usize, x: usize, y: usize, v: __m256i) {
    let (a, b) = (_mm256_castsi256_si128(v), _mm256_extracti128_si256::<1>(v));
    if PREP {
        let t = &mut hd.tmp[y * w + x..][..w + 8];
        store_i16x8(chunk_mut(t, 0), a);
        store_i16x8(chunk_mut(t, w), b);
    } else {
        let t = &mut hd.dst[y * hd.ds + 2 * x..][..hd.ds + 16];
        store_u8x16(chunk_mut(t, 0), a);
        store_u8x16(chunk_mut(t, hd.ds), b);
    }
}

/// `v`'nin iki şeridinin ilk `w` (2/4) değerini `y` ve `y + 1` satırlarına yazar.
#[target_feature(enable = "avx2")]
#[inline]
fn yaz4<const PREP: bool>(hd: &mut Hedef<'_>, w: usize, y: usize, v: __m256i) {
    let (a, b) = (_mm256_castsi256_si128(v), _mm256_extracti128_si256::<1>(v));
    if PREP {
        yaz_tmp4(hd.tmp, y * w, w, a);
        yaz_tmp4(hd.tmp, y * w + w, w, b);
    } else {
        let t = &mut hd.dst[y * hd.ds..][..hd.ds + 2 * w];
        if w == 4 {
            store_u8x8(chunk_mut(t, 0), a);
            store_u8x8(chunk_mut(t, hd.ds), b);
        } else {
            store_u8x4(chunk_mut(t, 0), a);
            store_u8x4(chunk_mut(t, hd.ds), b);
        }
    }
}

/// `v`'nin ilk `w` (2/4) değeri `tmp[o..]`'ya.
#[target_feature(enable = "avx2")]
#[inline]
fn yaz_tmp4(tmp: &mut [i16], o: usize, w: usize, v: __m128i) {
    if w == 4 {
        let b = _mm_cvtsi128_si64(v).to_le_bytes();
        let t: &mut [i16; 4] = chunk_mut(tmp, o);
        *t = core::array::from_fn(|k| i16::from_le_bytes([b[2 * k], b[2 * k + 1]]));
    } else {
        let b = _mm_cvtsi128_si32(v).to_le_bytes();
        let t: &mut [i16; 2] = chunk_mut(tmp, o);
        *t = core::array::from_fn(|k| i16::from_le_bytes([b[2 * k], b[2 * k + 1]]));
    }
}

// ---------------------------------------------------------------------------
// Yollar
// ---------------------------------------------------------------------------

/// Kopya: `put` satır kopyası, `prep` `(p << ib) − 8192`.
#[target_feature(enable = "avx2")]
fn kopya<const PREP: bool>(hd: &mut Hedef<'_>, src: &[u8], ss: usize, w: usize, h: usize, ib: i32) {
    if !PREP {
        // put: genişlik dalı satır döngüsünün dışında (`kopya_put`).
        return kopya_put(hd, src, ss, w, h);
    }
    match w {
        16 => return kopya_prep_w::<16, 32>(hd.tmp, src, ss, h, ib),
        32 => return kopya_prep_w::<32, 64>(hd.tmp, src, ss, h, ib),
        64 => return kopya_prep_w::<64, 128>(hd.tmp, src, ss, h, ib),
        128 => return kopya_prep_w::<128, 256>(hd.tmp, src, ss, h, ib),
        _ => {}
    }
    let ibv = _mm_cvtsi32_si128(ib);
    let b8 = _mm_set1_epi16(PREP_BIAS as i16);
    for y in 0..h {
        let s0 = (y + 3) * ss + 6;
        let o = y * w;
        let v = _mm_sub_epi16(_mm_sll_epi16(load_u8x16(chunk(src, s0)), ibv), b8);
        match w {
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
    }
}

/// `prep` kopyası, `W ≥ 16` sütun (`B = 2·W` bayt) × 2 satır adımı; sınır denetimi satır çiftinde
/// birdir (döngü belleğe bağlıdır, bkz. AVX-512 gövdesi).
#[target_feature(enable = "avx2")]
#[inline]
fn kopya_prep_w<const W: usize, const B: usize>(
    tmp: &mut [i16],
    src: &[u8],
    ss: usize,
    h: usize,
    ib: i32,
) {
    let kat = _mm256_set1_epi16(1 << ib);
    let bias = _mm256_set1_epi16(PREP_BIAS as i16);
    let mut o = 3 * ss + 6;
    for t in tmp[..W * h].chunks_exact_mut(2 * W) {
        let (a, b) = satir_cifti::<B>(src, o, ss);
        let (ta, tb) = t.split_at_mut(W);
        for (t, s) in [(ta, a), (tb, b)] {
            for x in (0..W).step_by(16) {
                let v = _mm256_mullo_epi16(load_u8x32(chunk(s, 2 * x)), kat);
                store_i16x16(chunk_mut(t, x), _mm256_sub_epi16(v, bias));
            }
        }
        o += 2 * ss;
    }
}

/// Tam piksel `put`: `w` (2, 4, 8, 16, 32, 64, 128 piksel) için sabit bayt genişlikli satır döngüsü.
#[target_feature(enable = "avx2")]
fn kopya_put(hd: &mut Hedef<'_>, src: &[u8], ss: usize, w: usize, h: usize) {
    match w {
        2 => kopya_put_b::<4>(hd, src, ss, h),
        4 => kopya_put_b::<8>(hd, src, ss, h),
        8 => kopya_put_b::<16>(hd, src, ss, h),
        16 => kopya_put_genis::<32>(hd, src, ss, h),
        32 => kopya_put_genis::<64>(hd, src, ss, h),
        64 => kopya_put_genis::<128>(hd, src, ss, h),
        _ => kopya_put_genis::<256>(hd, src, ss, h),
    }
}

#[target_feature(enable = "avx2")]
#[inline]
fn kopya_put_b<const B: usize>(hd: &mut Hedef<'_>, src: &[u8], ss: usize, h: usize) {
    kopya_satirlar::<B>(hd.dst, hd.ds, src, 3 * ss + 6, ss, h);
}

/// `B ≥ 32` bayt × 2 satır adımı, 32 baytlık yazmaçlarla ([`kopya_satirlar`] satır dışı derlendiğinde
/// temel hedefin 16 baytlık yazmaçlarını kullanır).
#[target_feature(enable = "avx2")]
#[inline]
fn kopya_put_genis<const B: usize>(hd: &mut Hedef<'_>, src: &[u8], ss: usize, h: usize) {
    let mut dw = PencereMut::yeni(hd.dst, 0, hd.ds, h, B).expect("kopya: hedef dışında");
    let mut im = dw.imlec::<B>(0);
    let mut o = 3 * ss + 6;
    for _ in (0..h).step_by(2) {
        let (a, b) = satir_cifti::<B>(src, o, ss);
        let [da, db] = im.satirlar_mut::<2, B>();
        for (d, s) in [(da, a), (db, b)] {
            for x in (0..B).step_by(32) {
                store_u8x32(chunk_mut(d, x), load_u8x32(chunk(s, x)));
            }
        }
        o += 2 * ss;
    }
}

/// Yalnız yatay, `w ≥ 8`: 8 sütunluk şerit × 2 satır; dolgu satırı `y + 3`.
#[target_feature(enable = "avx2")]
#[inline(never)]
fn yol_h<const PREP: bool, const P: usize, const S: usize>(hd: &mut Hedef<'_>, src: &[u8], d: &Is) {
    let (ss, w, h) = (d.ss as usize, d.w, d.h);
    let k = kat256(d.kh);
    let r = _mm256_set1_epi32(d.rh);
    let (sifir, max) = (_mm256_setzero_si256(), _mm256_set1_epi16(d.max));
    for y in (0..h).step_by(2) {
        let o = (y + 3) * ss;
        for x in (0..w).step_by(8) {
            let (a, b) = satir_cifti(src, o + 2 * x, ss);
            let v = if PREP {
                yatay_ara::<P, S>(a, b, &k, r)
            } else {
                let (cift, tek) = yatay_toplam::<P, S>(a, b, &k, r);
                let v = _mm256_blend_epi16::<0xAA>(
                    _mm256_srli_epi32::<6>(cift),
                    _mm256_slli_epi32::<10>(tek),
                );
                _mm256_min_epi16(_mm256_max_epi16(v, sifir), max)
            };
            yaz8::<PREP>(hd, w, x, y, v);
        }
    }
}

/// Yalnız yatay, `w ≤ 4`: satır çiftleri.
#[target_feature(enable = "avx2")]
#[inline(never)]
fn yol_h4<const PREP: bool, const P: usize, const S: usize>(
    hd: &mut Hedef<'_>,
    src: &[u8],
    d: &Is,
) {
    let (ss, w, h) = (d.ss as usize, d.w, d.h);
    let k = kat256(d.kh);
    let r = _mm256_set1_epi32(d.rh);
    let max = _mm256_set1_epi16(d.max);
    for y in (0..h).step_by(2) {
        let o = (y + 3) * ss;
        let (a, b) = satir_cifti(src, o, ss);
        let t = yatay4::<P, S>(a, b, &k, r);
        let v = if PREP {
            paketle::<PREP, 4>(t, t, max)
        } else {
            paketle::<PREP, 6>(t, t, max)
        };
        yaz4::<PREP>(hd, w, y, v);
    }
}

/// Yalnız dikey: dolgu sütunu `x + 3`; 8 sütunluk şeritler (`w ≤ 4` tek şerit) aşağı doğru
/// ikişer satır yürür, satır ikilileri bir kez açılıp [`biriktir`] ile `P` çıktıya katılır.
#[target_feature(enable = "avx2")]
#[inline(never)]
fn yol_v<const PREP: bool, const P: usize, const S: usize>(hd: &mut Hedef<'_>, src: &[u8], d: &Is) {
    if d.w <= 4 {
        dikey_serit::<PREP, P, S, true>(hd, src, 0, d);
    } else {
        for x in (0..d.w).step_by(8) {
            dikey_serit::<PREP, P, S, false>(hd, src, x, d);
        }
    }
}

#[target_feature(enable = "avx2")]
#[inline]
fn dikey_serit<const PREP: bool, const P: usize, const S: usize, const DAR: bool>(
    hd: &mut Hedef<'_>,
    src: &[u8],
    x: usize,
    d: &Is,
) {
    let (ss, w, h) = (d.ss as usize, d.w, d.h);
    let k = kat256(d.kv);
    let (r, max) = (_mm256_set1_epi32(d.rv), _mm256_set1_epi16(d.max));
    let mut o = S * ss + 2 * (x + 3);
    let mut onceki = yukle2(chunk(src, o), chunk(src, o));
    o += ss;
    let (mut bl, mut bh) = ([_mm256_setzero_si256(); 3], [_mm256_setzero_si256(); 3]);
    for _ in 1..P {
        let (a, b) = satir_cifti(src, o, ss);
        let v = yukle2(a, b);
        o += 2 * ss;
        let ust = bir_ust(onceki, v);
        biriktir::<P>(&mut bl, _mm256_unpacklo_epi16(ust, v), &k);
        if !DAR {
            biriktir::<P>(&mut bh, _mm256_unpackhi_epi16(ust, v), &k);
        }
        onceki = v;
    }
    for y in (0..h).step_by(2) {
        let (a, b) = satir_cifti(src, o, ss);
        let v = yukle2(a, b);
        o += 2 * ss;
        let ust = bir_ust(onceki, v);
        onceki = v;
        let lo = biriktir::<P>(&mut bl, _mm256_unpacklo_epi16(ust, v), &k);
        let lo = _mm256_add_epi32(lo, r);
        let hi = if DAR {
            lo
        } else {
            _mm256_add_epi32(biriktir::<P>(&mut bh, _mm256_unpackhi_epi16(ust, v), &k), r)
        };
        let v = if PREP {
            paketle::<PREP, 4>(lo, hi, max)
        } else {
            paketle::<PREP, 6>(lo, hi, max)
        };
        if DAR {
            yaz4::<PREP>(hd, w, y, v);
        } else {
            yaz8::<PREP>(hd, w, x, y, v);
        }
    }
}

/// İki boyutlu, `w ≥ 8`: 8 sütunluk şeritler aşağı doğru ikişer satır yürür. Yatay ara satır
/// çifti belleğe yazılmadan dikey birikime girer (ara satır halkası yok).
#[target_feature(enable = "avx2")]
#[inline(never)]
fn yol_hv<const PREP: bool, const P: usize, const S: usize, const PV: usize, const SV: usize>(
    hd: &mut Hedef<'_>,
    src: &[u8],
    d: &Is,
) {
    let (ss, w, h) = (d.ss as usize, d.w, d.h);
    let (kh, kv) = (kat256(d.kh), kat256(d.kv));
    let rh = _mm256_set1_epi32(d.rh);
    let (rv, max) = (_mm256_set1_epi32(d.rv), _mm256_set1_epi16(d.max));
    for x in (0..w).step_by(8) {
        let mut o = SV * ss + 2 * x;
        let mut onceki = yatay_ara::<P, S>(chunk(src, o), chunk(src, o), &kh, rh);
        o += ss;
        let (mut bl, mut bh) = ([_mm256_setzero_si256(); 3], [_mm256_setzero_si256(); 3]);
        for _ in 1..PV {
            let (a, b) = satir_cifti(src, o, ss);
            let v = yatay_ara::<P, S>(a, b, &kh, rh);
            o += 2 * ss;
            let ust = bir_ust(onceki, v);
            biriktir::<PV>(&mut bl, _mm256_unpacklo_epi16(ust, v), &kv);
            biriktir::<PV>(&mut bh, _mm256_unpackhi_epi16(ust, v), &kv);
            onceki = v;
        }
        for y in (0..h).step_by(2) {
            let (a, b) = satir_cifti(src, o, ss);
            let v = yatay_ara::<P, S>(a, b, &kh, rh);
            o += 2 * ss;
            let ust = bir_ust(onceki, v);
            onceki = v;
            let lo = biriktir::<PV>(&mut bl, _mm256_unpacklo_epi16(ust, v), &kv);
            let hi = biriktir::<PV>(&mut bh, _mm256_unpackhi_epi16(ust, v), &kv);
            let v = if PREP {
                paketle::<PREP, 6>(_mm256_add_epi32(lo, rv), _mm256_add_epi32(hi, rv), max)
            } else {
                paketle::<PREP, 10>(lo, hi, max)
            };
            yaz8::<PREP>(hd, w, x, y, v);
        }
    }
}

/// İki boyutlu, `w ≤ 4`: satır başına 4 yatay toplam (`i32`); satır ikilisi üst satırın düşük
/// sözcükleriyle alt satırın yüksek sözcüğe kaydırılmış toplamlarından harmanlanır.
#[target_feature(enable = "avx2")]
#[inline(never)]
fn yol_hv4<const PREP: bool, const P: usize, const S: usize, const PV: usize, const SV: usize>(
    hd: &mut Hedef<'_>,
    src: &[u8],
    d: &Is,
) {
    let (ss, w, h) = (d.ss as usize, d.w, d.h);
    let (kh, kv) = (kat256(d.kh), kat256(d.kv));
    let rh = _mm256_set1_epi32(d.rh);
    let (rv, max) = (_mm256_set1_epi32(d.rv), _mm256_set1_epi16(d.max));
    let mut o = SV * ss;
    let mut onceki = _mm256_srli_epi32::<4>(yatay4::<P, S>(chunk(src, o), chunk(src, o), &kh, rh));
    o += ss;
    let mut bt = [_mm256_setzero_si256(); 3];
    for _ in 1..PV {
        let (a, b) = satir_cifti(src, o, ss);
        let t = yatay4::<P, S>(a, b, &kh, rh);
        o += 2 * ss;
        let v = _mm256_srli_epi32::<4>(t);
        let q = _mm256_blend_epi16::<0xAA>(bir_ust(onceki, v), _mm256_slli_epi32::<12>(t));
        onceki = v;
        biriktir::<PV>(&mut bt, q, &kv);
    }
    for y in (0..h).step_by(2) {
        let (a, b) = satir_cifti(src, o, ss);
        let t = yatay4::<P, S>(a, b, &kh, rh);
        o += 2 * ss;
        let v = _mm256_srli_epi32::<4>(t);
        let q = _mm256_blend_epi16::<0xAA>(bir_ust(onceki, v), _mm256_slli_epi32::<12>(t));
        onceki = v;
        let t = biriktir::<PV>(&mut bt, q, &kv);
        let v = if PREP {
            let t = _mm256_add_epi32(t, rv);
            paketle::<PREP, 6>(t, t, max)
        } else {
            paketle::<PREP, 10>(t, t, max)
        };
        yaz4::<PREP>(hd, w, y, v);
    }
}

// ---------------------------------------------------------------------------
// Yuvalar
// ---------------------------------------------------------------------------

/// 16 bpc `mc[f]` AVX2 yuvası (yalnız belirteçle); `f` dav1d `Filter2d` sırası.
#[must_use]
pub fn put16_fn(_avx2: Avx2Token, f: crate::dsp::mc::Filter2d) -> McPutFn {
    use crate::dsp::mc::Filter2d as F;
    match f {
        F::Regular => put16_giris::<0, 0>,
        F::RegularSmooth => put16_giris::<0, 1>,
        F::RegularSharp => put16_giris::<0, 2>,
        F::SharpRegular => put16_giris::<2, 0>,
        F::SharpSmooth => put16_giris::<2, 1>,
        F::Sharp => put16_giris::<2, 2>,
        F::SmoothRegular => put16_giris::<1, 0>,
        F::Smooth => put16_giris::<1, 1>,
        F::SmoothSharp => put16_giris::<1, 2>,
        F::Bilinear => put16_giris::<BILIN, BILIN>,
    }
}

/// 16 bpc `mct[f]` AVX2 yuvası (yalnız belirteçle).
#[must_use]
pub fn prep16_fn(_avx2: Avx2Token, f: crate::dsp::mc::Filter2d) -> McPrepFn {
    use crate::dsp::mc::Filter2d as F;
    match f {
        F::Regular => prep16_giris::<0, 0>,
        F::RegularSmooth => prep16_giris::<0, 1>,
        F::RegularSharp => prep16_giris::<0, 2>,
        F::SharpRegular => prep16_giris::<2, 0>,
        F::SharpSmooth => prep16_giris::<2, 1>,
        F::Sharp => prep16_giris::<2, 2>,
        F::SmoothRegular => prep16_giris::<1, 0>,
        F::Smooth => prep16_giris::<1, 1>,
        F::SmoothSharp => prep16_giris::<1, 2>,
        F::Bilinear => prep16_giris::<BILIN, BILIN>,
    }
}

// ---------------------------------------------------------------------------
// P36: AVX512ICL girişleri (adres yalnız [`super::mc16_avx512`] belirteçli işaretçileriyle)
// ---------------------------------------------------------------------------
//
// Girişler bu modüldedir: dar bloklar bu modülün AVX2 gövdelerini, geniş bloklar
// `mc16_avx512`'in gövdelerini çağırır. Paylaşılan AVX2 gövdelerinin bütün çağırıcıları
// aynı kod üretim biriminde kalır ve iç bağlantıları korunur (başka birimden
// çağrılan tek kopya dış bağlantıya geçip LLVM'nin yerel işlev iyileştirmelerini
// yitiriyordu: AVX2 hücrelerinde +%10–20, P36 hız bütçesi tanı koşusu).

/// `put` girişi: AVX2 girişiyle aynı sözleşme denetimi (aksi hâlde skaler devir);
/// `w < 16` ve kopya (`mx = my = 0`) AVX2 gövdesi, aksi hâlde AVX512ICL gövdesi.
/// Tek giriş, tek `#[target_feature]` çağrısı (P36 hücre ölçümü: AVX2 girişine
/// devretmek çağrı başına sabit maliyet ekliyordu; bellek bağlı 16 bpc kopyada
/// AVX-512 yolu AVX2'den yavaştı).
pub(super) fn put16_giris_icl<const FH: usize, const FV: usize>(
    dst: &mut [u8],
    dst_stride: usize,
    src: &[u8],
    src_stride: usize,
    w: usize,
    h: usize,
    mx: u8,
    my: u8,
    bit_depth: BitDepth,
    bitdepth_max: u16,
) {
    let ok = h >= 1
        && w.checked_mul(2).is_some_and(|w2| {
            dst_stride >= w2
                && (h - 1)
                    .checked_mul(dst_stride)
                    .and_then(|v| v.checked_add(w2))
                    .is_some_and(|son| {
                        simd16_sozlesmesi(
                            src.len(),
                            src_stride,
                            w,
                            h,
                            mx,
                            my,
                            bit_depth,
                            bitdepth_max,
                            dst.len(),
                            son,
                        )
                    })
        });
    if !ok {
        skaler_devri_say();
        put_skaler::<FH, FV>(
            dst,
            dst_stride,
            src,
            src_stride,
            w,
            h,
            mx,
            my,
            bit_depth,
            bitdepth_max,
        );
        return;
    }
    // SAFETY: (1) ISA: bu işlevin adresi yalnız `Avx512IclToken` ile verilir
    // (`mc16_avx512::put16_fn`); belirteç AVX512ICL (AVX2'yi kapsar) tespiti + maske izninin
    // kanıtıdır. (2) sınır: `simd16_sozlesmesi` kaynak bölgesini + `MC_KUYRUK`'u ve
    // hedefte `h` satır × `2w` baytı kapsar (iki gövdenin de sözleşmesi); gövde
    // erişimleri dilim/dizi denetimlidir. (3) hizalama/takma ad: hizasız erişim;
    // `dst` tek `&mut`, `src` `&`.
    unsafe {
        // Her dal `Hedef`'ini kendisi kurar: dar dalda yapı yazmaçlarda kalır
        // (AVX2 girişiyle aynı kod; ortak kurulum dar dalda yığına yazılıyordu).
        if w < 16 || (w < 32 && mx == 0 && my == 0) {
            let mut hd = Hedef {
                dst,
                ds: dst_stride,
                tmp: &mut [],
            };
            govde::<false>(&mut hd, src, src_stride, w, h, FH, FV, mx, my, bitdepth_max);
        } else {
            let mut hd = Hedef {
                dst,
                ds: dst_stride,
                tmp: &mut [],
            };
            super::mc16_avx512::govde::<false>(
                &mut hd,
                src,
                src_stride,
                w,
                h,
                FH,
                FV,
                mx,
                my,
                bitdepth_max,
            );
        }
    }
}

/// Filtre indeksi (`Filter2d` sırası) → `(FH, FV)`; `$m!(FH, FV)` her birleşim için açılır.
macro_rules! filtre_ac16 {
    ($f:expr, $m:ident) => {
        match $f {
            0 => $m!(0, 0),
            1 => $m!(0, 1),
            2 => $m!(0, 2),
            3 => $m!(2, 0),
            4 => $m!(2, 1),
            5 => $m!(2, 2),
            6 => $m!(1, 0),
            7 => $m!(1, 1),
            8 => $m!(1, 2),
            _ => $m!(BILIN, BILIN),
        }
    };
}

/// Çözücünün 10/12 bpc doğrudan `put` çağrısı (`decode::intra::mc_sik`):
/// [`put16_giris_icl`]'in sözleşme denetiminden sonraki gövdesi; çağıran
/// `simd16_sozlesmesi` koşullarını (şekil, kaynak/hedef uzunluğu, `bitdepth_max`
/// bit derinliğiyle tutarlı) kendi değişmezleriyle sağlamıştır. `f` ≤ 9
/// (`Filter2d` indeksi). Çekirdekler dilim denetimlidir: koşul ihlali bellek
/// dışı erişim değil panik olur.
#[inline(never)]
pub(crate) fn put16_dogrudan_onayli(
    _t: crate::cpu::Avx512IclToken,
    f: usize,
    dst: &mut [u8],
    dst_stride: usize,
    src: &[u8],
    src_stride: usize,
    w: usize,
    h: usize,
    mx: u8,
    my: u8,
    bitdepth_max: u16,
) {
    macro_rules! yol {
        ($fh:expr, $fv:expr) => {{
            const FH: usize = $fh;
            const FV: usize = $fv;
            // SAFETY: (1) ISA: `_t` (`Avx512IclToken`) AVX512ICL (AVX2'yi kapsar)
            // tespiti + maske izninin kanıtıdır. (2) sınır: çağıran
            // `simd16_sozlesmesi` koşullarını sağladı (kaynak bölgesi + `MC_KUYRUK`,
            // hedefte `h` satır × `2w` bayt); erişimler dilim/dizi denetimlidir.
            // (3) hizalama/takma ad: hizasız erişim; `dst` tek `&mut`, `src` `&`.
            unsafe {
                let mut hd = Hedef {
                    dst,
                    ds: dst_stride,
                    tmp: &mut [],
                };
                if w < 16 || (w < 32 && mx == 0 && my == 0) {
                    govde::<false>(&mut hd, src, src_stride, w, h, FH, FV, mx, my, bitdepth_max);
                } else {
                    super::mc16_avx512::govde::<false>(
                        &mut hd,
                        src,
                        src_stride,
                        w,
                        h,
                        FH,
                        FV,
                        mx,
                        my,
                        bitdepth_max,
                    );
                }
            }
        }};
    }
    filtre_ac16!(f, yol)
}

/// [`put16_dogrudan_onayli`]'nin `prep` karşılığı (`mct[f]` yuvası; `tmp`'de `w·h` öğe).
#[inline(never)]
pub(crate) fn prep16_dogrudan_onayli(
    _t: crate::cpu::Avx512IclToken,
    f: usize,
    tmp: &mut [i16],
    src: &[u8],
    src_stride: usize,
    w: usize,
    h: usize,
    mx: u8,
    my: u8,
    bitdepth_max: u16,
) {
    macro_rules! yol {
        ($fh:expr, $fv:expr) => {{
            const FH: usize = $fh;
            const FV: usize = $fv;
            // SAFETY: (1) ISA: `_t` AVX512ICL tespiti + maske izninin kanıtıdır.
            // (2) sınır: çağıran `simd16_sozlesmesi` koşullarını sağladı (kaynak
            // bölgesi + `MC_KUYRUK`, `tmp`'de `w·h` öğe); erişimler denetimlidir.
            // (3) hizalama/takma ad: hizasız erişim; `tmp` tek `&mut`, `src` `&`.
            unsafe {
                let mut hd = Hedef {
                    dst: &mut [],
                    ds: 0,
                    tmp,
                };
                if w < 16 || (w < 32 && mx == 0 && my == 0) {
                    govde::<true>(&mut hd, src, src_stride, w, h, FH, FV, mx, my, bitdepth_max);
                } else {
                    super::mc16_avx512::govde::<true>(
                        &mut hd,
                        src,
                        src_stride,
                        w,
                        h,
                        FH,
                        FV,
                        mx,
                        my,
                        bitdepth_max,
                    );
                }
            }
        }};
    }
    filtre_ac16!(f, yol)
}

/// `prep` girişi: [`put16_giris`] gibi (`w < 16` ve `w = 16` kopyası AVX2 gövdesi).
pub(super) fn prep16_giris_icl<const FH: usize, const FV: usize>(
    tmp: &mut [i16],
    src: &[u8],
    src_stride: usize,
    w: usize,
    h: usize,
    mx: u8,
    my: u8,
    bit_depth: BitDepth,
    bitdepth_max: u16,
) {
    let ok = w.checked_mul(h).is_some_and(|wh| {
        simd16_sozlesmesi(
            src.len(),
            src_stride,
            w,
            h,
            mx,
            my,
            bit_depth,
            bitdepth_max,
            tmp.len(),
            wh,
        )
    });
    if !ok {
        skaler_devri_say();
        prep_skaler::<FH, FV>(tmp, src, src_stride, w, h, mx, my, bit_depth, bitdepth_max);
        return;
    }
    // SAFETY: (1) ISA: bu işlevin adresi yalnız `Avx512IclToken` ile verilir
    // (`mc16_avx512::prep16_fn`); belirteç AVX512ICL (AVX2'yi kapsar) tespitinin kanıtıdır.
    // (2) sınır: `simd16_sozlesmesi` kaynak bölgesini + `MC_KUYRUK`'u ve `tmp`'de
    // `w·h` öğeyi kapsar; erişimler denetimlidir. (3) hizalama/takma ad: hizasız
    // erişim; `tmp` tek `&mut`, `src` `&`.
    unsafe {
        // Her dal `Hedef`'ini kendisi kurar: dar dalda yapı yazmaçlarda kalır
        // (AVX2 girişiyle aynı kod; ortak kurulum dar dalda yığına yazılıyordu).
        if w < 16 || (w < 32 && mx == 0 && my == 0) {
            let mut hd = Hedef {
                dst: &mut [],
                ds: 0,
                tmp,
            };
            govde::<true>(&mut hd, src, src_stride, w, h, FH, FV, mx, my, bitdepth_max);
        } else {
            let mut hd = Hedef {
                dst: &mut [],
                ds: 0,
                tmp,
            };
            super::mc16_avx512::govde::<true>(
                &mut hd,
                src,
                src_stride,
                w,
                h,
                FH,
                FV,
                mx,
                my,
                bitdepth_max,
            );
        }
    }
}

#[cfg(all(test, feature = "std"))]
mod dogrudan_testi {
    use crate::cpu::CpuFlags;
    use crate::dsp::DspDispatch;
    use crate::dsp::mc::MC_KUYRUK;
    use crate::frame::BitDepth;

    /// `put16_dogrudan_onayli` / `prep16_dogrudan_onayli` skaler yuvayla
    /// (`mc[f]`, `mct[f]`) 10 ve 12 bpc, tüm süzgeçler, tüm genişlik/yükseklik,
    /// tüm kesir konumlarında birebir aynıdır.
    #[test]
    fn dogrudan_put_prep_skalerle_ayni() {
        let skaler = DspDispatch::select(CpuFlags::NONE);
        let aktif = DspDispatch::select(CpuFlags::detect());
        let mut s = 0x1234_5678_9abc_def1u64;
        let mut r = move |n: u64| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s % n
        };
        let mut sinanan = 0usize;
        for bd in [BitDepth::Ten, BitDepth::Twelve] {
            let Some(t) = aktif.for_bit_depth(bd).mc_paketli16() else {
                continue;
            };
            let bmax = bd.max_sample() as u16;
            for _ in 0..1500 {
                let w = 2usize << r(7); // 2..128
                let h = 2 * (1 + r(64) as usize).min(64); // 2..128 çift
                let h = h.min(128);
                let f = r(10) as usize;
                let (mx, my) = (r(16) as u8, r(16) as u8);
                let ss = (w + 7) * 2 + 2 * r(8) as usize;
                let src_len = ((h + 6) * ss + (w + 7) * 2 + MC_KUYRUK + r(4) as usize) & !1;
                let mut src = vec![0u8; src_len];
                for c in src.chunks_mut(2) {
                    let v = r(u64::from(bmax) + 1) as u16;
                    c.copy_from_slice(&v.to_le_bytes());
                }
                let ds = 2 * w + 2 * r(8) as usize;
                let mut d1 = vec![0xA5u8; (h - 1) * ds + 2 * w + 5];
                let mut d2 = d1.clone();
                (skaler.for_bit_depth(bd).mc().mc[f])(
                    &mut d1, ds, &src, ss, w, h, mx, my, bd, bmax,
                );
                crate::dsp::x86::mc16::put16_dogrudan_onayli(
                    t, f, &mut d2, ds, &src, ss, w, h, mx, my, bmax,
                );
                assert_eq!(d1, d2, "put bd={bd:?} f={f} w={w} h={h} mx={mx} my={my}");
                let mut t1 = vec![0x55i16; w * h + 3];
                let mut t2 = t1.clone();
                (skaler.for_bit_depth(bd).mc().mct[f])(&mut t1, &src, ss, w, h, mx, my, bd, bmax);
                crate::dsp::x86::mc16::prep16_dogrudan_onayli(
                    t, f, &mut t2, &src, ss, w, h, mx, my, bmax,
                );
                assert_eq!(t1, t2, "prep bd={bd:?} f={f} w={w} h={h} mx={mx} my={my}");
                sinanan += 1;
            }
        }
        // AVX512ICL olmayan makinede (belirteç yok) test boştur.
        let _ = sinanan;
    }
}
