//! CDEF AVX2 çekirdekleri — 8 bpc: S15.4 pilotu, F4-CDEF a (P28) yeniden yazımı;
//! 16 bpc (10 ve 12 bit): F4-CDEF b (P29).
//!
//! ## `filter`: dolgu kopyası yok (P28)
//!
//! S15.4 pilotu bloğu önce 192 öğelik bir i16 dolgu tamponuna skaler döngüyle
//! kopyalıyordu (dav1d `src/cdef_tmpl.c:56-102` C yolu). Bu gövde tampon kurmaz:
//! kaynak satırları (`top` 2, blok `h`, `bottom` 2) `dst`/`left`/`top`/`bottom`
//! dilimlerinden **vektör yüklemeleriyle** doğrudan okunur — her satır bir kez,
//! 16 baytlık bir yazmaçta (bayt `j` = mantıksal sütun `j − 2`). Bir tapın
//! komşuları satır yazmacından tek `pshufb` ile alınır: aynı maske baytları
//! seçer **ve** `u8 → i16` genişletir. 8 genişlikte iki satır, 4 genişlikte dört
//! satır tek 256 bit yazmaçtadır (ADR-0003 §2.6 madde 4–5).
//!
//! Okuma sözleşmesi değişmedi ([`crate::dsp::cdef`] modül belgesi): `dst`
//! satırlarında sütun `0 .. w+2`, `left` `2h` bayt, `top`/`bottom`
//! `stride + w + 4` bayt; bütün yüklemeler bu aralıklarda denetimli dizi
//! referanslarıyla yapılır — dilim dışına 0 bayt.
//!
//! ## Kenarlar: geçersiz komşu = merkez piksel
//!
//! dav1d C yolu kenarda eksik pikseli `INT16_MIN` ile doldurur; bu değerin
//! `constrain` katkısı 0'dır ve min/max'i değiştirmez. Bu gövde eksik komşunun
//! yerine **o çıktı pikselinin kendi değerini** (`px`) koyar: `p − px = 0` ⟹
//! `constrain = 0` (katkı 0), `min(px, min) = min` ve `max(px, max) = max`
//! (min/max `px` ile başlar) — sonuç bit-aynıdır ve `damping` koşulundan
//! bağımsızdır. Geçerlilik, satır yazmacının eşi olan bir **maske yazmacından**
//! aynı `pshufb` ile alınır ve `blendv` ile uygulanır. Dört kenarın da
//! bulunduğu (çözme hattında en sık) durumda maske kodu derleme zamanında
//! kalkar (`EDGES = false`).
//!
//! ## `dir`: 64 piksel tek geçiş (P28)
//!
//! Sekiz satır bir kez yüklenir; kısmi toplamlar (`diag`, `alt`, `hv`)
//! bellekten geçmeden yazmaçlarda bayt kaydırmalarıyla (`pslldq`/`psrldq`)
//! birikir, maliyetler `pmaddwd` + `pmulld` ile hesaplanır ve sekiz yön
//! `phaddd` ile birleştirilir (dav1d `src/x86/cdef_avx2.asm` `cdef_dir`
//! yaklaşımı; kod kopyalanmadı).
//!
//! ## 16 bpc (P29)
//!
//! Aynı yöntem, `u16` piksellerle: dolgu tamponu yok, satırlar dilimlerden
//! doğrudan (`load_u8x16`, `cvtsi64`, `pinsrd`), eksik kenar = merkez piksel
//! (maske). Piksel zaten 16 bit olduğundan genişletme yoktur; satır kaynağı 12
//! (`W = 8`) ya da 8 (`W = 4`) piksel, yani 24/16 bayttır ve bir tap penceresi
//! iki `pshufb`'un `or`'udur (8 bpc'de tek `pshufb`). Tap listesi yön başına
//! derleme zamanı tablosundadır (`TAPS16`); aynı katsayılı tap'ların
//! `constrain` toplamı bir kez çarpılır, yuvarlama `pmulhrsw` ile (dav1d
//! `src/x86/cdef16_avx2.asm` düzeni; kod kopyalanmadı). `i16` yeterlidir:
//! `|sum| ≤ 12·240 + 12·64 = 3 648` (12 bit, en büyük güç). `dir` satırları
//! `(px >> bitdepth_min_8) − 128` ile 8 bit'e indirgenir ve 8 bpc maliyet gövdesi
//! (`dir_maliyet`, satır çifti girdisi `[r_k | r_{7−k}]`) aynen kullanılır (dav1d AVX2
//! de 16 bpc'de 8 bpc gövdesini çağırır).
//!
//! ## Yetki ve `unsafe` (F3b / P25, ADR-0003 §2.3-2.4)
//!
//! - **ISA yetkisi kurulumdadır:** AVX2 gövdelerine giden yol yalnız bir
//!   [`Avx2Token`] ile açılır — [`find_dir`]/[`filter`] belirteci parametre
//!   olarak ister, dispatch yuvası işaretçisi [`find_dir_fn`]/[`filter_fn`]
//!   ile yalnız belirteçle verilir. Çağrı başına `is_x86_feature_detected!`
//!   yoktur; O(1) uzunluk/stride/parametre denetimi her çağrıda kalır.
//! - **Çekirdekler güvenli `#[target_feature]` işlevleridir** (target_feature
//!   1.1): işaretçisiz intrinsic'ler güvenlidir; yüklemeler tamsayı
//!   dönüşümleriyle (`from_le_bytes` + `cvtsi64`), saklamalar [`super::mem`]
//!   yardımcılarıyla, sınırı denetlenen dizi referanslarıyla yapılır.
//! - Bu dosyada `unsafe` yalnız dört girişteki **tek çağrıdır**
//!   (`find_dir_entry`, `filter_entry`, `find_dir16_entry`, `filter16_entry`);
//!   dosya `audit::UNSAFE_EXEMPTIONS` defterinde kayıtlıdır.
//!
//! ```compile_fail,E0061
//! // Belirteçsiz çekirdek çağrısı derlenmez.
//! let img = [0u8; 64];
//! let _ = av1oxide::dsp::x86::cdef::find_dir(
//!     &img, 8, av1oxide::dsp::cdef::CdefBitDepth::B8,
//! );
//! ```

// Döngüler dav1d kaynağındaki indekslemeyi **birebir** yansıtır
// (`cdef_dirs[k]`); denetim izi bu yüzden korunur.
#![allow(clippy::needless_range_loop)]
#![allow(unsafe_code)]

use super::cdef_avx512::{Sb16Par, Sb420Durum, Sb420Par, Sb420Say};
use super::mem::{
    Satirlar, chunk, chunk_mut, load_i16x16, load_u8x16, load_u8x32, store_i32x8, store_u8x4,
    store_u8x8, store_u8x16, store_u8x32,
};
use crate::cpu::Avx2Token;
use crate::dsp::cdef::{
    CDEF_DIRECTIONS, CdefBitDepth, CdefBlockSize, CdefDirFn, CdefDirResult, CdefDsp, CdefEdgeFlags,
    CdefFilterFn, CdefFilterParams, DIR_CENTER_WEIGHT, DIV_TABLE, adjust_strength,
};
use core::arch::x86_64::{
    __m128i, __m256i, _mm_add_epi16, _mm_blend_epi32, _mm_cvtsi32_si128, _mm_cvtsi64_si128,
    _mm_insert_epi16, _mm_insert_epi32, _mm_set_epi64x, _mm_set1_epi16, _mm_setr_epi8,
    _mm_setzero_si128, _mm_slli_si128, _mm_srl_epi16, _mm_srli_si128, _mm_sub_epi16,
    _mm_unpackhi_epi64, _mm_unpacklo_epi64, _mm256_abs_epi16, _mm256_add_epi8, _mm256_add_epi16,
    _mm256_add_epi32, _mm256_and_si256, _mm256_blend_epi32, _mm256_blendv_epi8,
    _mm256_bslli_epi128, _mm256_bsrli_epi128, _mm256_castsi128_si256, _mm256_castsi256_ps,
    _mm256_castsi256_si128, _mm256_cmpeq_epi32, _mm256_cmpgt_epi16, _mm256_cvtepu8_epi16,
    _mm256_extracti128_si256, _mm256_hadd_epi16, _mm256_hadd_epi32, _mm256_inserti128_si256,
    _mm256_madd_epi16, _mm256_maddubs_epi16, _mm256_max_epi16, _mm256_max_epu8, _mm256_max_epu32,
    _mm256_min_epi16, _mm256_min_epu8, _mm256_min_epu16, _mm256_movemask_ps, _mm256_mulhrs_epi16,
    _mm256_mullo_epi16, _mm256_mullo_epi32, _mm256_or_si256, _mm256_packus_epi16,
    _mm256_permute2x128_si256, _mm256_permutevar8x32_epi32, _mm256_set_m128i, _mm256_set1_epi8,
    _mm256_set1_epi16, _mm256_set1_epi32, _mm256_setr_epi8, _mm256_setr_epi32,
    _mm256_setzero_si256, _mm256_shuffle_epi8, _mm256_shuffle_epi32, _mm256_sign_epi16,
    _mm256_slli_epi16, _mm256_srai_epi16, _mm256_srl_epi16, _mm256_srli_epi16, _mm256_srli_epi32,
    _mm256_sub_epi16, _mm256_sub_epi32, _mm256_subs_epu8, _mm256_subs_epu16, _mm256_unpackhi_epi8,
    _mm256_unpackhi_epi16, _mm256_unpacklo_epi8, _mm256_unpacklo_epi16,
};

/// Kaynak satır sayısı en çok `h + 4 = 12` (mantıksal −2 .. h+1).
pub(super) const MAX_ROWS: usize = 12;

/// Bir tap: kaynak satır kayması, sütun kayması indeksi ve katsayı.
#[derive(Clone, Copy, Default)]
pub(super) struct Tap {
    /// Satır kayması `a + 2 ∈ [0, 4]`.
    pub(super) row: usize,
    /// Sütun kayması `b + 2 ∈ [0, 4]` (seçme maskesi tablosu indeksi).
    pub(super) bi: usize,
    /// Tap katsayısı (`pri_tap` ya da `sec_tap`).
    pub(super) k: i16,
}

/// Yön tablosunun `12` tabanlı paketlenmiş ofsetini `(satır, sütun)`'a çözer.
///
/// `off = a*12 + b`, `b ∈ [−2, 2]`. `a = (off + 2) / 12` (Öklid bölmesi)
/// seçilir çünkü `b + 2 ∈ [0, 4] ⊂ [0, 12)` olur; sonra `b = off − a*12`.
const fn unpack_offset(off: i16) -> (i32, i32) {
    let off = off as i32;
    let a = (off + 2).div_euclid(12);
    let b = off - a * 12;
    assert!(a >= -2 && a <= 2 && b >= -2 && b <= 2, "ofset aralık dışı");
    (a, b)
}

/// [`CDEF_DIRECTIONS`]'ın çözülmüş `(a, b)` biçimi (derleme zamanı; çağrı
/// başına bölme yok).
pub(super) const DIR_AB: [[(i32, i32); 2]; 12] = {
    let mut t = [[(0, 0); 2]; 12];
    let mut i = 0;
    while i < 12 {
        t[i][0] = unpack_offset(CDEF_DIRECTIONS[i][0]);
        t[i][1] = unpack_offset(CDEF_DIRECTIONS[i][1]);
        i += 1;
    }
    t
};

/// Güç değerinin `ulog2`'si (dav1d `intops.h:67`); `v > 0` beklenir.
#[must_use]
pub(super) fn ilog2(v: i32) -> i32 {
    debug_assert!(v > 0, "ulog2(0) tanımsız");
    31 - (v as u32).leading_zeros() as i32
}

/// Belirteçli `dir` girişi: AVX2 gövdesi yalnız [`Avx2Token`] ile çağrılır.
///
/// Sözleşme dışı girdide (16bpc, kısa tampon) skaler yola düşer.
pub fn find_dir(
    _avx2: Avx2Token,
    img: &[u8],
    stride: usize,
    bit_depth: CdefBitDepth,
) -> CdefDirResult {
    find_dir_entry(img, stride, bit_depth)
}

/// Dispatch yuvası işaretçisi (`dir`): yalnız [`Avx2Token`] ile verilir.
#[must_use]
pub const fn find_dir_fn(_avx2: Avx2Token) -> CdefDirFn {
    find_dir_entry
}

/// Belirteçli `filter` girişi: AVX2 gövdesi yalnız [`Avx2Token`] ile çağrılır.
///
/// Sözleşme dışı girdide skaler yola düşer. `damping > 6` durumu da skaler
/// yola düşer (AV1'de `damping ∈ [3,6]`, `cdef_damping ∈ [0,3]` + 3); gövde
/// bu sınıra dayanmaz ama S15.4 sözleşmesi korunur.
pub fn filter(
    _avx2: Avx2Token,
    dst: &mut [u8],
    stride: usize,
    left: &[u8],
    top: &[u8],
    bottom: &[u8],
    params: CdefFilterParams,
) {
    filter_entry(dst, stride, left, top, bottom, params);
}

/// Dispatch yuvası işaretçisi (`filter`): yalnız [`Avx2Token`] ile verilir.
#[must_use]
pub const fn filter_fn(_avx2: Avx2Token) -> CdefFilterFn {
    filter_entry
}

/// `dir` girişi. Adresi yalnız [`find_dir`]/[`find_dir_fn`] (belirteçli) ile
/// dışarı verilir.
fn find_dir_entry(img: &[u8], stride: usize, bit_depth: CdefBitDepth) -> CdefDirResult {
    if bit_depth != CdefBitDepth::B8
        || 7usize
            .checked_mul(stride)
            .and_then(|v| v.checked_add(8))
            .is_none_or(|need| img.len() < need)
    {
        // Sözleşme dışı / 16bpc: o bit derinliğinin skaler monomorfu.
        return (CdefDsp::scalar_for(bit_depth).dir)(img, stride, bit_depth);
    }
    // SAFETY: (1) ISA: bu işlevin adresi yalnız `Avx2Token` ile verilir
    // (`find_dir`, `find_dir_fn`); belirteç AVX2 tespiti + maske izninin
    // kanıtıdır (`cpu::token`). (2) sınır: `img.len() >= 7*stride + 8`; gövdenin
    // en büyük okuması `img[7*stride .. 7*stride + 8]`'dir ve ayrıca denetlenir.
    // (3) hizalama/takma ad: gövde `img`'yi yalnız okur, yerel dizilere yazar.
    unsafe { find_dir_avx2(img, stride) }
}

/// `filter` girişi. Adresi yalnız [`filter`]/[`filter_fn`] (belirteçli) ile
/// dışarı verilir.
fn filter_entry(
    dst: &mut [u8],
    stride: usize,
    left: &[u8],
    top: &[u8],
    bottom: &[u8],
    params: CdefFilterParams,
) {
    let w = params.size.w();
    let h = params.size.h();
    // Sözleşme kontrolleri: yalnız **okuma** sınırlarını güvenceye alır.
    // Eksik kenarın dilimi okunmaz (çözme hattı onu boş geçirir); varsa tam
    // satır aralığı gerekir.
    let e = params.edges;
    let ok = params.bit_depth == CdefBitDepth::B8
        && params.damping <= 6
        && params.dir < 8
        && stride >= w + 4
        && (h - 1)
            .checked_mul(stride)
            .and_then(|v| v.checked_add(w + 2))
            .is_some_and(|need| dst.len() >= need)
        && (!e.contains(CdefEdgeFlags::HAVE_LEFT) || left.len() >= h * 2)
        && (!e.contains(CdefEdgeFlags::HAVE_TOP)
            || stride
                .checked_add(w + 4)
                .is_some_and(|need| top.len() >= need))
        && (!e.contains(CdefEdgeFlags::HAVE_BOTTOM)
            || stride
                .checked_add(w + 4)
                .is_some_and(|need| bottom.len() >= need));
    if !ok {
        let fb = CdefDsp::scalar_for(params.bit_depth).fb[params.size.index()];
        fb(dst, stride, left, top, bottom, params);
        return;
    }
    // SAFETY: (1) ISA: bu işlevin adresi yalnız `Avx2Token` ile verilir
    // (`filter`, `filter_fn`); belirteç AVX2 tespiti + maske izninin kanıtıdır.
    // (2) sınır: yukarıdaki denetimler gövdenin okuduğu her baytı kapsar (dst
    // satırları sütun `0..w+2`; bayrağı olan kenarda top/bottom
    // `row*stride + w + 4`, left `2h`; bayraksız kenar dilimi okunmaz);
    // gövdenin yüklemeleri bu aralıklarda denetimli dizi referanslarıdır.
    // (3) hizalama/takma ad: `dst` tek `&mut`, kaynaklar `&`; ödünç kuralları
    // çakışmayı dışlar.
    unsafe { filter_avx2(dst, stride, left, top, bottom, params) }
}

// ---------------------------------------------------------------------------
// dir
// ---------------------------------------------------------------------------

/// Satır çiftleri `p[k] = [r_k | r_{7−k}]` (`k < 4`; alt 128 bit satır `k`, üst satır `7 − k`),
/// `i16` lane'lerde `px − 128` (dav1d `cdef_tmpl.c:249`). İki satırın 8'er baytı tek 16 baytlık
/// vektörde birleşir ve tek genişletmeyle `i16`'ya açılır; sınır denetimi [`Satirlar`] kurulurken
/// bir kez yapılır.
#[target_feature(enable = "avx2")]
#[inline]
fn dir_ciftleri(s: Satirlar<'_, 8, 8>) -> [__m256i; 4] {
    let q = |y: usize| i64::from_le_bytes(*s.satir::<8>(y));
    core::array::from_fn(|k| {
        let v = _mm256_cvtepu8_epi16(_mm_set_epi64x(q(7 - k), q(k)));
        _mm256_sub_epi16(v, _mm256_set1_epi16(128))
    })
}

/// `(lo, hi) += v`'nin `N` lane (bayt `B = 2N`) kaydırılmış katkısı, iki 128
/// bit yarıda ayrı ayrı: `lo` lane `n` ← `v[n − N]`, `hi` lane `n` ←
/// `v[n + 8 − N]` (`R = 16 − 2N`; immediate'ler derleme zamanı sabitidir).
#[target_feature(enable = "avx2")]
#[inline]
fn acc_shift<const B: i32, const R: i32>(lo: &mut __m256i, hi: &mut __m256i, v: __m256i) {
    *lo = _mm256_add_epi16(*lo, _mm256_bslli_epi128::<B>(v));
    *hi = _mm256_add_epi16(*hi, _mm256_bsrli_epi128::<R>(v));
}

/// Her 128 bit yarıda `Σ (lo[n]² + hi[n]²) · w[n]` (8 lane), yarı başına
/// 4 × i32 kısmi toplam (sarmalı; C `unsigned` semantiği).
#[target_feature(enable = "avx2")]
#[inline]
fn cost_terms(lo: __m256i, hi: __m256i, w_lo: __m256i, w_hi: __m256i) -> __m256i {
    let a = _mm256_unpacklo_epi16(lo, hi);
    let b = _mm256_unpackhi_epi16(lo, hi);
    _mm256_add_epi32(
        _mm256_mullo_epi32(_mm256_madd_epi16(a, a), w_lo),
        _mm256_mullo_epi32(_mm256_madd_epi16(b, b), w_hi),
    )
}

/// 8x8 blok üzerinde yön taraması (AVX2) — dav1d `cdef_find_dir_c` ile bit-exact; 8 ve 16 bpc'nin
/// ortak maliyet gövdesi (dav1d `src/cdef_tmpl.c:247-303`; dav1d AVX2 de 16 bpc'de 8 bpc maliyet
/// gövdesini çağırır).
///
/// Yazmaç düzeni (dav1d `cdef_avx2.asm` `cdef_dir` yöntemi): girdi satır çiftleri
/// `p[k] = [r_k | r_{7−k}]` (`k < 4`); `m_k = [r_k | r_{7−k}]` (`k < 8`), `m_{7−k}` = `p[k]`'nin
/// yarıları takaslı. Her yön çifti tek 256 bit yazmaçta birikir; üst yarıda satır sırası terstir:
/// - köşegen: `Σ_k m_k`, `k` lane kaydırmayla — alt yarı lane `n` = `diag[0][n]`, üst yarı lane
///   `n` = `diag[1][14 − n]`;
/// - alt 0/1: `hadd(m_k, m_{k+4})` (`k < 4`; alt yarı `[r_k ikilileri | r_{k+4} ikilileri]`), `k`
///   lane kaydırmayla — alt yarı `alt[0][n]`, üst yarı lane `n` = `alt[1][10 − n]`;
/// - alt 2/3: `m_{2j} + m_{2j+1}` = `[s_j | s_{3−j}]` (`s_m = r_{2m} + r_{2m+1}`), `3 − j` lane
///   kaydırmayla — alt yarı `alt[2][3 − m + x]`, üst yarı `alt[3][m + x]`;
/// - satır toplamları alt 0/1 ara sonuçlarının `hadd` ağacının alt yarısı (sıra maliyeti
///   değiştirmez), sütun toplamları `s_0 + s_1 + s_2 + s_3`.
///
/// Köşegen maliyeti `n ↔ 14 − n`, alt maliyeti `n ↔ 10 − n` altında simetrik olduğundan ters
/// sıralı üst yarılar maliyeti değiştirmez.
#[target_feature(enable = "avx2")]
#[inline]
fn dir_maliyet(p: [__m256i; 4]) -> CdefDirResult {
    let z = _mm256_setzero_si256();
    let takas = |v: __m256i| _mm256_permute2x128_si256::<0x01>(v, v);
    let [m0, m1, m2, m3] = p;
    let (m4, m5, m6, m7) = (takas(m3), takas(m2), takas(m1), takas(m0));

    // ---- kısmi toplamlar (dav1d `src/cdef_tmpl.c:247-260`) -------------------
    let (mut dl, mut dh) = (z, z);
    acc_shift::<0, 16>(&mut dl, &mut dh, m0);
    acc_shift::<2, 14>(&mut dl, &mut dh, m1);
    acc_shift::<4, 12>(&mut dl, &mut dh, m2);
    acc_shift::<6, 10>(&mut dl, &mut dh, m3);
    acc_shift::<8, 8>(&mut dl, &mut dh, m4);
    acc_shift::<10, 6>(&mut dl, &mut dh, m5);
    acc_shift::<12, 4>(&mut dl, &mut dh, m6);
    acc_shift::<14, 2>(&mut dl, &mut dh, m7);
    let a0 = _mm256_hadd_epi16(m0, m4);
    let a1 = _mm256_hadd_epi16(m1, m5);
    let a2 = _mm256_hadd_epi16(m2, m6);
    let a3 = _mm256_hadd_epi16(m3, m7);
    let (mut al, mut ah) = (z, z);
    acc_shift::<0, 16>(&mut al, &mut ah, a0);
    acc_shift::<2, 14>(&mut al, &mut ah, a1);
    acc_shift::<4, 12>(&mut al, &mut ah, a2);
    acc_shift::<6, 10>(&mut al, &mut ah, a3);
    let s03 = _mm256_add_epi16(m0, m1);
    let s12 = _mm256_add_epi16(m2, m3);
    let s21 = _mm256_add_epi16(m4, m5);
    let s30 = _mm256_add_epi16(m6, m7);
    let (mut bl, mut bh) = (z, z);
    acc_shift::<6, 10>(&mut bl, &mut bh, s03);
    acc_shift::<4, 12>(&mut bl, &mut bh, s12);
    acc_shift::<2, 14>(&mut bl, &mut bh, s21);
    acc_shift::<0, 16>(&mut bl, &mut bh, s30);
    // hv: sütun toplamları (|Σ| ≤ 1024 i16'ya sığar) ve satır toplamları.
    let t = _mm256_add_epi16(s03, s12);
    let hv1 = _mm_add_epi16(_mm256_castsi256_si128(t), _mm256_extracti128_si256::<1>(t));
    let hv0 = _mm256_castsi256_si128(_mm256_hadd_epi16(
        _mm256_hadd_epi16(a0, a1),
        _mm256_hadd_epi16(a2, a3),
    ));

    // ---- maliyetler (dav1d `src/cdef_tmpl.c:263-292`) ---------------------
    // diag: (d[n]² + d[14−n]²)·div[n] (n < 7), d[7]²·105 — `hi` lane n ←
    // hi[6 − n], son lane 0. alt: (a[n]² + a[10−n]²)·div[2n+1] (n < 3),
    // a[n]²·105 — `hi` lane n ← hi[2 − n], kalanı 0.
    let rev7 = _mm256_setr_epi8(
        12, 13, 10, 11, 8, 9, 6, 7, 4, 5, 2, 3, 0, 1, -128, -128, 12, 13, 10, 11, 8, 9, 6, 7, 4, 5,
        2, 3, 0, 1, -128, -128,
    );
    let rev3 = _mm256_setr_epi8(
        4, 5, 2, 3, 0, 1, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, 4, 5, 2, 3,
        0, 1, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128,
    );
    let d = |i: usize| DIV_TABLE[i] as i32;
    let c = DIR_CENTER_WEIGHT as i32;
    let w_d_lo = _mm256_setr_epi32(d(0), d(1), d(2), d(3), d(0), d(1), d(2), d(3));
    let w_d_hi = _mm256_setr_epi32(d(4), d(5), d(6), c, d(4), d(5), d(6), c);
    let w_a_lo = _mm256_setr_epi32(d(1), d(3), d(5), c, d(1), d(3), d(5), c);
    let w_c = _mm256_set1_epi32(c);
    let c04 = cost_terms(dl, _mm256_shuffle_epi8(dh, rev7), w_d_lo, w_d_hi); // [c0 | c4]
    let c13 = cost_terms(al, _mm256_shuffle_epi8(ah, rev3), w_a_lo, w_c); // [c1 | c3]
    let c57 = cost_terms(bl, _mm256_shuffle_epi8(bh, rev3), w_a_lo, w_c); // [c5 | c7]
    let hv = _mm256_set_m128i(hv1, hv0);
    let c26 = _mm256_mullo_epi32(_mm256_madd_epi16(hv, hv), w_c); // [c2 | c6]
    // Yarı başına yatay toplam: alt [c0, c1, c2, c5], üst [c4, c3, c6, c7].
    let t = _mm256_hadd_epi32(_mm256_hadd_epi32(c04, c13), _mm256_hadd_epi32(c26, c57));
    // Doğal sıraya diz: lane n = cost[n].
    let cost = _mm256_permutevar8x32_epi32(t, _mm256_setr_epi32(0, 1, 2, 5, 4, 3, 6, 7));

    // En iyi yön dalsız (dav1d `src/cdef_tmpl.c:294-301`, katı `>`): en büyük
    // (işaretsiz) maliyet, ona eşit **ilk** lane. `cost[dir ^ 4]` = yarıları
    // takas edilmiş vektörün aynı lane'i.
    let m = _mm256_max_epu32(cost, _mm256_permute2x128_si256::<0x01>(cost, cost));
    let m = _mm256_max_epu32(m, _mm256_shuffle_epi32::<0x4e>(m));
    let m = _mm256_max_epu32(m, _mm256_shuffle_epi32::<0xb1>(m));
    let eq = _mm256_cmpeq_epi32(cost, m);
    let best_dir = (_mm256_movemask_ps(_mm256_castsi256_ps(eq)) as u32).trailing_zeros() as usize;
    let swapped = _mm256_permute2x128_si256::<0x01>(cost, cost);
    let mut var = [0i32; 8];
    store_i32x8(
        &mut var,
        _mm256_srli_epi32::<10>(_mm256_sub_epi32(cost, swapped)),
    );
    CdefDirResult {
        dir: best_dir as u8,
        var: var[best_dir & 7] as u32,
    }
}

/// 8 bpc yön taraması (AVX2): satır çiftleri + [`dir_maliyet`]. Giriş `7·stride + 8 ≤ img.len()`
/// olduğunu denetler; pencere kurulamazsa (sözleşme dışı) skaler gövdeye düşer.
#[target_feature(enable = "avx2")]
fn find_dir_avx2(img: &[u8], stride: usize) -> CdefDirResult {
    match Satirlar::<8, 8>::yeni(img, 0, stride) {
        Some(s) => dir_maliyet(dir_ciftleri(s)),
        None => (CdefDsp::scalar_for(CdefBitDepth::B8).dir)(img, stride, CdefBitDepth::B8),
    }
}

// ---------------------------------------------------------------------------
// filter
// ---------------------------------------------------------------------------

/// `s[off..off+N]` küçük sonlu tamsayısı (denetimli dizi referansıyla).
macro_rules! le {
    ($t:ty, $n:literal, $s:expr, $off:expr) => {
        <$t>::from_le_bytes(*chunk::<u8, $n>($s, $off))
    };
}

/// Kenar satırının (`top`/`bottom`, indeks 0 = sütun −2) yazmacı: sütun
/// `−2 .. w+2` (8 bayt; `W = 8` iken + 4 bayt).
#[target_feature(enable = "avx2")]
#[inline]
fn edge_row<const W: usize>(s: &[u8], o: usize) -> __m128i {
    let v = _mm_cvtsi64_si128(le!(i64, 8, s, o));
    if W == 8 {
        _mm_insert_epi32::<2>(v, le!(i32, 4, s, o + 8))
    } else {
        v
    }
}

/// Blok satırının yazmacı: sütun −2, −1 `left`'ten (`l`), `0 .. w+2` `dst`'den.
///
/// `W = 8`: sütun 0..7 (8 bayt) + 8, 9 (2 bayt) — `o + 10 ≤ (h−1)·stride + w + 2`.
/// `W = 4`: sütun 0..3 (4 bayt) + 4, 5 (2 bayt) — `o + 6 ≤ (h−1)·stride + w + 2`.
#[target_feature(enable = "avx2")]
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

/// Tap seçme maskeleri, sütun kayması `b ∈ [−2, 2]` (indeks `b + 2`); her
/// 128 bit yarıda aynı. `W = 8`: lane `x` ← bayt `b + 2 + x` (bir satır).
/// `W = 4`: lane `x < 4` ← bayt `b + 2 + x`, lane `4 + x` ← bayt
/// `8 + b + 2 + x` (yarıda iki satır). `dup = false`: üst bayt `0x80` → 0
/// (`u8 → i16`); `dup = true`: üst bayt aynı bayt (geçerlilik `0xFFFF`/0).
pub(super) const fn sel_table(w: usize, dup: bool) -> [[i16; 16]; 5] {
    let mut t = [[0i16; 16]; 5];
    let mut bi = 0;
    while bi < 5 {
        let mut half = 0;
        while half < 2 {
            let mut x = 0;
            while x < 8 {
                let src = if w == 8 || x < 4 {
                    bi + x
                } else {
                    8 + bi + x - 4
                };
                let hi = if dup { src } else { 0x80 };
                t[bi][half * 8 + x] = (src | (hi << 8)) as u16 as i16;
                x += 1;
            }
            half += 1;
        }
        bi += 1;
    }
    t
}

/// [`sel_table`] örnekleri (derleme zamanı).
const SEL8: [[i16; 16]; 5] = sel_table(8, false);
const VSEL8: [[i16; 16]; 5] = sel_table(8, true);
const SEL4: [[i16; 16]; 5] = sel_table(4, false);
const VSEL4: [[i16; 16]; 5] = sel_table(4, true);

/// 8-bit CDEF filtresi (AVX2) — dav1d `cdef_filter_block_c` ile bit-exact.
///
/// Güvenli `#[target_feature]` işlevidir. Doğruluk için çağıranın sözleşmesi
/// (`filter_entry`): `stride >= w+4`, `dst.len() >= (h-1)*stride + w + 2`,
/// bayrağı olan kenarda `left.len() >= h*2`, `top/bottom.len() >= stride + w
/// + 4`; 8-bit, `damping <= 6`, `dir < 8`; bellek erişimleri ayrıca denetimlidir.
#[target_feature(enable = "avx2")]
fn filter_avx2(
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
        return; // sözleşme dışı; skaler yolla aynı karar (dst değişmez)
    }
    let all = params.edges.bits() == 0b1111;
    match (params.size.w(), all, pri != 0 && sec != 0) {
        (8, true, true) => filter_w::<8, false, true>(dst, stride, left, top, bottom, params),
        (8, true, false) => filter_w::<8, false, false>(dst, stride, left, top, bottom, params),
        (8, false, true) => filter_w::<8, true, true>(dst, stride, left, top, bottom, params),
        (8, false, false) => filter_w::<8, true, false>(dst, stride, left, top, bottom, params),
        (_, true, true) => filter_w::<4, false, true>(dst, stride, left, top, bottom, params),
        (_, true, false) => filter_w::<4, false, false>(dst, stride, left, top, bottom, params),
        (_, false, true) => filter_w::<4, true, true>(dst, stride, left, top, bottom, params),
        (_, false, false) => filter_w::<4, true, false>(dst, stride, left, top, bottom, params),
    }
}

/// Genişlik `W`, kenar maskesi `EDGES`, kırpma `MINMAX` için gövde.
///
/// `W = 8`: yazmaç = iki satır (`y`, `y+1`); `W = 4`: dört satır (alt yarı
/// `y`, `y+1`; üst yarı `y+2`, `y+3`). Monomorflar `filter_avx2` içine satır
/// içi açılır: P28'de `inline(never)` denendi, skaler kipte yerleşim etkisiyle
/// vq002 +%1,9 (satır içi: +%0,5) ve 8×8 çekirdek +%2 ölçüldü; geri alındı.
#[target_feature(enable = "avx2")]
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

    // ---- 1) kaynak satırları (dolgu yok: doğrudan dilimlerden) ------------
    // rows[i] = mantıksal satır i − 2. Bayrağı olmayan kenarın dilimi okunmaz.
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

    // Grup kaynakları bir kez kurulur (tap başına `vinserti128` yok):
    //   W = 8 → srcs[i] = [rows[i] | rows[i+1]]
    //   W = 4 → srcs[i] = [rows[i] ‖ rows[i+1] | rows[i+2] ‖ rows[i+3]]
    let z = _mm256_setzero_si256();
    let n_src = if W == 8 { n_rows - 1 } else { n_rows - 3 };
    let pack = |rs: &[__m128i; MAX_ROWS], i: usize| -> __m256i {
        if W == 8 {
            _mm256_set_m128i(rs[i + 1], rs[i])
        } else {
            _mm256_set_m128i(
                _mm_unpacklo_epi64(rs[i + 2], rs[i + 3]),
                _mm_unpacklo_epi64(rs[i], rs[i + 1]),
            )
        }
    };
    let mut srcs = [z; MAX_ROWS];
    for (i, v) in srcs.iter_mut().enumerate().take(n_src) {
        *v = pack(&rows, i);
    }
    // Geçerlilik (yalnız kenar yolunda): bayt 0xFF = komşu yok.
    let mut vsrcs = [z; MAX_ROWS];
    if EDGES {
        let mut col = [0i8; 16];
        if !e.contains(CdefEdgeFlags::HAVE_LEFT) {
            col[0] = -1;
            col[1] = -1;
        }
        if !e.contains(CdefEdgeFlags::HAVE_RIGHT) {
            for c in col.iter_mut().skip(W + 2) {
                *c = -1;
            }
        }
        let colv = v16(&col);
        let allv = v16(&[-1i8; 16]);
        let mut vrows = [z128; MAX_ROWS];
        for (i, v) in vrows.iter_mut().enumerate().take(n_rows) {
            let missing = (i < 2 && !has_top) || (i >= h + 2 && !has_bottom);
            *v = if missing { allv } else { colv };
        }
        for (i, v) in vsrcs.iter_mut().enumerate().take(n_src) {
            *v = pack(&vrows, i);
        }
    }

    // ---- 2) tap listesi (küçük indeksler; eşik/kaydırma grup başına) -------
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
        // dav1d `src/cdef_tmpl.c:121-123,131,139` — 8-bit'te `bitdepth_min_8 = 0`.
        let mut k = 4 - (params.pri_strength & 1) as i32;
        for j in 0..2usize {
            let (a, b) = DIR_AB[dir + 2][j]; // dir
            // `tmp[x + off]` **ve** `tmp[x - off]`: negatif ofset satırı da çevirir.
            pt[np] = tap(a, b, k);
            pt[np + 1] = tap(-a, -b, k);
            np += 2;
            k = (k & 3) | 2; // dav1d `src/cdef_tmpl.c:139`
        }
    }
    if sec != 0 {
        // dav1d `src/cdef_tmpl.c:125,144-155`
        for j in 0..2usize {
            let k = 2 - j as i32; // sec_tap (dav1d `:151`)
            let (a2, b2) = DIR_AB[dir + 4][j]; // dir + 2
            let (a3, b3) = DIR_AB[dir][j]; // dir - 2
            st[ns] = tap(a2, b2, k);
            st[ns + 1] = tap(-a2, -b2, k);
            st[ns + 2] = tap(a3, b3, k);
            st[ns + 3] = tap(-a3, -b3, k);
            ns += 4;
        }
    }
    let pri_thr = _mm256_set1_epi16(pri as i16);
    let sec_thr = _mm256_set1_epi16(sec as i16);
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
    let center = load_i16x16(&sel[2]);
    let pick = _mm256_setr_epi8(
        0, 2, 4, 6, 8, 10, 12, 14, -1, -1, -1, -1, -1, -1, -1, -1, 0, 2, 4, 6, 8, 10, 12, 14, -1,
        -1, -1, -1, -1, -1, -1, -1,
    );
    let eight = _mm256_set1_epi16(8);

    // ---- 3) satır grupları (W = 8: 2 satır; W = 4: 4 satır) -------------
    let group = if W == 8 { 2 } else { 4 };
    let mut y = 0usize;
    while y < h {
        let px = _mm256_shuffle_epi8(srcs[y + 2], center);
        let mut sum = z;
        let mut minv = px;
        let mut maxv = px;
        // Bir tapın katkısı (dav1d `src/cdef_tmpl.c:37-42`, 16-bit lane):
        //   d = p − px; ad = |d|; t = max(0, thr − (ad >> shift));
        //   c = min_epu16(ad, t); c = sign_epi16(c, d)  [= apply_sign]
        let mut step = |t: &Tap, thr: __m256i, cnt: __m128i| {
            let i = y + t.row;
            let mut p = _mm256_shuffle_epi8(srcs[i], load_i16x16(&sel[t.bi]));
            if EDGES {
                // Komşu yoksa merkez piksel: katkı 0, min/max değişmez.
                let inv = _mm256_shuffle_epi8(vsrcs[i], load_i16x16(&vsel[t.bi]));
                p = _mm256_blendv_epi8(p, px, inv);
            }
            let d = _mm256_sub_epi16(p, px);
            let ad = _mm256_abs_epi16(d);
            let c = _mm256_min_epu16(ad, _mm256_subs_epu16(thr, _mm256_srl_epi16(ad, cnt)));
            let cs = _mm256_sign_epi16(c, d);
            sum = _mm256_add_epi16(sum, _mm256_mullo_epi16(cs, _mm256_set1_epi16(t.k)));
            if MINMAX {
                minv = _mm256_min_epi16(p, minv);
                maxv = _mm256_max_epi16(p, maxv);
            }
        };
        for t in &pt[..np] {
            step(t, pri_thr, pri_cnt);
        }
        for t in &st[..ns] {
            step(t, sec_thr, sec_cnt);
        }
        // `(sum - (sum < 0) + 8) >> 4` (dav1d `src/cdef_tmpl.c:165,184,210`)
        let neg = _mm256_cmpgt_epi16(z, sum);
        let r = _mm256_sub_epi16(sum, _mm256_srli_epi16::<15>(neg));
        let r = _mm256_srai_epi16::<4>(_mm256_add_epi16(r, eight));
        let mut r = _mm256_add_epi16(r, px);
        if MINMAX {
            // dav1d `src/cdef_tmpl.c:165` — `iclip(v, min, max)`, işaretli
            r = _mm256_min_epi16(_mm256_max_epi16(r, minv), maxv);
        }
        // i16 → u8: alt bayt (değer 0..255).
        let packed = _mm256_shuffle_epi8(r, pick);
        let lo = _mm256_castsi256_si128(packed);
        let hi = _mm256_extracti128_si256::<1>(packed);
        if W == 8 {
            store_u8x8(chunk_mut(dst, y * stride), lo);
            store_u8x8(chunk_mut(dst, (y + 1) * stride), hi);
        } else {
            store_u8x4(chunk_mut(dst, y * stride), lo);
            store_u8x4(chunk_mut(dst, (y + 1) * stride), _mm_srli_si128::<4>(lo));
            store_u8x4(chunk_mut(dst, (y + 2) * stride), hi);
            store_u8x4(chunk_mut(dst, (y + 3) * stride), _mm_srli_si128::<4>(hi));
        }
        y += group;
    }
}

// ---------------------------------------------------------------------------
// Süper blok döngüsü (CDEF-V0): 8 bpc tam kenarlı bloklar, çekirdeğe doğrudan
// ---------------------------------------------------------------------------

/// 4:2:2 kroma yönü (`decode::cdef::UV_DIRS[1]`, `cdef_apply_tmpl.c:120-121`).
pub(super) const UV_DIR422: [u8; 8] = [7, 0, 2, 4, 5, 6, 6, 6];

/// Süper blok döngüsü girişi (`x86::cdef_sb` dağıtımı); düzen ve bit derinliği [`SbPar`]'dadır.
/// Sözleşme `arm::cdef_sb::sb_govde` ve `cdef_avx512::sb420` / `sb16` ile aynıdır: kenar bayrağı
/// eksik ya da pencereleri yetmeyen ilk blokta hiçbir şey yazmadan o bloğun `bx`'i döner.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn sb(
    t: Avx2Token,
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
    // SAFETY: (1) ISA: `t` (`Avx2Token`) AVX2 tespiti ve maske izninin kanıtıdır. (2) sınır:
    // gövdeler güvenli Rust dilimleriyle çalışır, her bloğun pencerelerini süzmeden önce denetler
    // ve çekirdeğin bütün yüklemeleri denetimli dizi referanslarıdır. (3) hizalama/takma ad:
    // düzlemler tek `&mut` diziden ayrık alınır, üst satır tamponları ve `lr` ayrı nesnelerdir.
    unsafe {
        sb_dagit(
            data, tops, lr, durum, p, say, noskip, yonler, bx, bx_end, bx0,
        )
    }
}

/// Süper blok döngüsünün düzeni ve sabitleri ([`sb`] ve SSSE3 eşi).
pub(crate) enum SbPar<'a> {
    /// 8 bpc 4:2:0, 4:2:2 ve 4:4:4 (ya da tek renk).
    B8Y420(&'a Sb420Par),
    B8Y422(&'a Sb420Par),
    B8Y444(&'a Sb420Par),
    /// 10 / 12 bpc 4:2:0 ya da tek renk.
    B16(&'a Sb16Par),
}

/// [`sb`]'nin düzene göre gövde seçimi (`p` çağıranda sabittir; seçim derleme zamanında kalkar).
#[inline]
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx2")]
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
        SbPar::B8Y420(p) => govde!(sb8_govde::<1, 1>, p),
        SbPar::B8Y422(p) => govde!(sb8_govde::<1, 0>, p),
        SbPar::B8Y444(p) => govde!(sb8_govde::<0, 0>, p),
        SbPar::B16(p) => govde!(sb16_govde, p),
    }
}

/// İki piksellik sütun yedeği (`H` satır): `src[o + r·stride ..][..2]` → `dst[2r ..][..2]`.
#[inline(always)]
pub(super) fn yedek2<const H: usize>(dst: &mut [u8; 32], src: &[u8], o: usize, stride: usize) {
    for r in 0..H {
        dst[2 * r..2 * r + 2].copy_from_slice(&src[o + r * stride..o + r * stride + 2]);
    }
}

/// Bir düzlem bloğunun pencereleri yetiyor mu (`filter_entry` sözleşmesinin tam kenarlı
/// karşılığı; `x` = blok sol sütunu, `alt` = bloğun altındaki ilk satırın ofseti).
#[inline(always)]
pub(super) fn pencere_tamam<const W: usize>(
    duzlem: usize,
    top: usize,
    stride: usize,
    x: usize,
    alt: usize,
) -> bool {
    // Blok satırları ve sağ yedek `x + W + 2`'ye kadar okur (bir satırda kalmalı); alt iki
    // satır `x − 2 .. x + W + 2`, üst iki satır (önekli tampon, dizin `x`'ten) `W + 4` bayt.
    x >= 2
        && x + W + 2 <= stride
        && alt
            .checked_add(stride + x + W + 2)
            .is_some_and(|v| v <= duzlem)
        && x + stride + W + 4 <= top
}

/// `s[b..b + N]` satır penceresi: tap satırı `b` (`≤ 7`) blok başına bir kez seçilir, grup
/// ve satır dizinleri pencere içinde sabit kalır. Eski `s[(i + satır) & 15]` biçimi her
/// (tap, grup) çiftinde `lea` + `and` + `shl` dizin hesabı üretiyordu (suz_tam'da statik
/// komutların ~%15'i). `b ≤ 7`, `N ≤ 9` olduğundan dilim her zaman içerdedir; çağıranın
/// `b & 7` maskesi denetimi derleyicide kaldırır.
#[inline(always)]
pub(super) fn satir_penceresi<T, const N: usize>(s: &[T; 16], b: usize) -> &[T; N] {
    match s[b..b + N].try_into() {
        Ok(p) => p,
        // Uzunluk her zaman `N`; dal derleyicide kaybolur.
        Err(_) => unreachable!(),
    }
}

/// [`sel_table`]'ın 8 girişe tamamlanmış biçimi: dizin `& 7` ile sınır denetimsiz okunur
/// (girdiler 5..7 kullanılmaz).
const fn sekize(t: [[i16; 16]; 5]) -> [[i16; 16]; 8] {
    let mut r = [[0i16; 16]; 8];
    let mut i = 0;
    while i < 5 {
        r[i] = t[i];
        i += 1;
    }
    r
}
const SEL8X: [[i16; 16]; 8] = sekize(SEL8);
const SEL4X: [[i16; 16]; 8] = sekize(SEL4);

/// Tam kenarlı (dört kenar mevcut) 8 bpc gövde, CDEF-V0 aile B: genişlik `W`, yükseklik `H`,
/// birincil `PRI` ve ikincil `SEC` güç derleme zamanında bilinir.
///
/// [`filter_w`]'dan farkı döngü düzeni: **tap dışta, satır grubu içte**. Bir tapın seçme
/// maskesi ve katsayısı bir kez yüklenip bloğun bütün satır gruplarına (8×8'de dört) uygulanır;
/// tap başına skaler ek yük (tap kaydı okuma, dizin denetimi, katsayı yayımı) gruplara bölünür.
/// Tap sayısı derleme zamanında sabittir (birincil 4, ikincil 8), döngüler açılır. Tap
/// konumları yön başına derleme zamanı tablosundan ([`TAPS16`]) gelir; kaynak ve maske dizinleri
/// `& 15` / `& 7` ile sınır denetimsizdir. Aritmetik ve sonuç [`filter_w`] ile bit düzeyinde
/// aynıdır (aynı tap sırası, aynı `i16` toplamı).
#[target_feature(enable = "avx2")]
#[inline]
fn filter_tam<const W: usize, const H: usize, const PRI: bool, const SEC: bool>(
    dst: &mut [u8],
    stride: usize,
    left: &[u8],
    top: &[u8],
    bottom: &[u8],
    params: CdefFilterParams,
) {
    let minmax = PRI && SEC;
    // ---- 1) kaynak satırları: rows[i] = mantıksal satır i − 2 ----------------------------
    let z128 = _mm_setzero_si128();
    let mut rows = [z128; 16];
    rows[0] = edge_row::<W>(top, 0);
    rows[1] = edge_row::<W>(top, stride);
    for r in 0..H {
        let l = i32::from(le!(u16, 2, left, 2 * r));
        rows[(r + 2) & 15] = block_row::<W>(dst, r * stride, l);
    }
    rows[(H + 2) & 15] = edge_row::<W>(bottom, 0);
    rows[(H + 3) & 15] = edge_row::<W>(bottom, stride);
    //   W = 8 → srcs[i] = [rows[i] | rows[i+1]]
    //   W = 4 → srcs[i] = [rows[i] ‖ rows[i+1] | rows[i+2] ‖ rows[i+3]]
    let z = _mm256_setzero_si256();
    let n_src = if W == 8 { H + 3 } else { H + 1 };
    let mut srcs = [z; 16];
    for (i, v) in srcs.iter_mut().enumerate().take(n_src) {
        *v = if W == 8 {
            _mm256_set_m128i(rows[(i + 1) & 15], rows[i & 15])
        } else {
            _mm256_set_m128i(
                _mm_unpacklo_epi64(rows[(i + 2) & 15], rows[(i + 3) & 15]),
                _mm_unpacklo_epi64(rows[i & 15], rows[(i + 1) & 15]),
            )
        };
    }

    // ---- 2) gruplar: W = 8 iki satır, W = 4 dört satır ------------------------------------
    let step = if W == 8 { 2 } else { 4 };
    let ng = H / step;
    let sel = if W == 8 { &SEL8X } else { &SEL4X };
    let center = load_i16x16(&sel[2]);
    let mut px = [z; 4];
    let mut sum = [z; 4];
    let mut minv = [z; 4];
    let mut maxv = [z; 4];
    for g in 0..ng {
        px[g] = _mm256_shuffle_epi8(srcs[(g * step + 2) & 15], center);
        minv[g] = px[g];
        maxv[g] = px[g];
    }
    let taps = &TAPS16[usize::from(params.dir & 7)];
    let damping = i32::from(params.damping);
    // Bir tapın katkısı (dav1d `src/cdef_tmpl.c:37-42`, 16-bit lane):
    //   d = p − px; ad = |d|; t = max(0, thr − (ad >> shift)); c = sign(d) · min(ad, t).
    // Aynı katsayılı taplar önce kendi aralarında toplanır, katsayıyla bir kez çarpılır
    // (`Σ k·cᵢ = k·Σ cᵢ`; `i16` toplamı mod 2¹⁶ değişmez, gerçek değer zaten `i16` içinde).
    let mut tap = |t: &Tap, thr: __m256i, cnt: __m128i, acc: &mut [__m256i; 4]| {
        let ctl = load_i16x16(&sel[t.bi & 7]);
        let w: &[__m256i; 8] = satir_penceresi(&srcs, t.row & 7);
        for g in 0..ng {
            let p = _mm256_shuffle_epi8(w[g * step], ctl);
            let d = _mm256_sub_epi16(p, px[g]);
            let ad = _mm256_abs_epi16(d);
            let c = _mm256_min_epu16(ad, _mm256_subs_epu16(thr, _mm256_srl_epi16(ad, cnt)));
            acc[g] = _mm256_add_epi16(acc[g], _mm256_sign_epi16(c, d));
            if minmax {
                minv[g] = _mm256_min_epi16(p, minv[g]);
                maxv[g] = _mm256_max_epi16(p, maxv[g]);
            }
        }
    };
    if PRI {
        // dav1d `src/cdef_tmpl.c:121-123,131,139` — 8-bit'te `bitdepth_min_8 = 0`.
        let pri = i32::from(params.pri_strength);
        let thr = _mm256_set1_epi16(pri as i16);
        let cnt = _mm_cvtsi32_si128((damping - ilog2(pri)).clamp(0, 31));
        let k0 = 4 - (pri & 1);
        let k1 = (k0 & 3) | 2;
        let mut a0 = [z; 4];
        let mut a1 = [z; 4];
        tap(&taps[0], thr, cnt, &mut a0);
        tap(&taps[1], thr, cnt, &mut a0);
        tap(&taps[2], thr, cnt, &mut a1);
        tap(&taps[3], thr, cnt, &mut a1);
        let (k0, k1) = (_mm256_set1_epi16(k0 as i16), _mm256_set1_epi16(k1 as i16));
        for g in 0..ng {
            let t = _mm256_add_epi16(_mm256_mullo_epi16(a0[g], k0), _mm256_mullo_epi16(a1[g], k1));
            sum[g] = _mm256_add_epi16(sum[g], t);
        }
    }
    if SEC {
        // dav1d `src/cdef_tmpl.c:125,144-155`: `k = 0` dörtlüsü katsayı 2, `k = 1` dörtlüsü 1.
        let sec = i32::from(params.sec_strength);
        let thr = _mm256_set1_epi16(sec as i16);
        let cnt = _mm_cvtsi32_si128((damping - ilog2(sec)).clamp(0, 31));
        let mut a2 = [z; 4];
        let mut a1 = [z; 4];
        for t in &taps[4..8] {
            tap(t, thr, cnt, &mut a2);
        }
        for t in &taps[8..12] {
            tap(t, thr, cnt, &mut a1);
        }
        for g in 0..ng {
            let t = _mm256_add_epi16(_mm256_slli_epi16::<1>(a2[g]), a1[g]);
            sum[g] = _mm256_add_epi16(sum[g], t);
        }
    }

    // ---- 3) sonuç: `(sum − (sum < 0) + 8) >> 4` (dav1d `src/cdef_tmpl.c:165,184,210`) -----
    let pick = _mm256_setr_epi8(
        0, 2, 4, 6, 8, 10, 12, 14, -1, -1, -1, -1, -1, -1, -1, -1, 0, 2, 4, 6, 8, 10, 12, 14, -1,
        -1, -1, -1, -1, -1, -1, -1,
    );
    let eight = _mm256_set1_epi16(8);
    for g in 0..ng {
        let s = sum[g];
        let neg = _mm256_cmpgt_epi16(z, s);
        let r = _mm256_sub_epi16(s, _mm256_srli_epi16::<15>(neg));
        let r = _mm256_srai_epi16::<4>(_mm256_add_epi16(r, eight));
        let mut r = _mm256_add_epi16(r, px[g]);
        if minmax {
            // dav1d `src/cdef_tmpl.c:165` — `iclip(v, min, max)`, işaretli
            r = _mm256_min_epi16(_mm256_max_epi16(r, minv[g]), maxv[g]);
        }
        let packed = _mm256_shuffle_epi8(r, pick);
        let lo = _mm256_castsi256_si128(packed);
        let hi = _mm256_extracti128_si256::<1>(packed);
        let y = g * step;
        if W == 8 {
            store_u8x8(chunk_mut(dst, y * stride), lo);
            store_u8x8(chunk_mut(dst, (y + 1) * stride), hi);
        } else {
            store_u8x4(chunk_mut(dst, y * stride), lo);
            store_u8x4(chunk_mut(dst, (y + 1) * stride), _mm_srli_si128::<4>(lo));
            store_u8x4(chunk_mut(dst, (y + 2) * stride), hi);
            store_u8x4(chunk_mut(dst, (y + 3) * stride), _mm_srli_si128::<4>(hi));
        }
    }
}

/// Aile C (u8 alanı) pencere maskeleri, sütun kayması `b ∈ [−2, 2]` (indeks `b + 2`; 5..7
/// kullanılmaz, dizin `& 7`). İki yarıda aynı. `ALT`: bayt `x < 8` ← kaynak bayt `b + 2 + x`,
/// `x ≥ 8` sıfır; `UST`: bayt `x < 8` sıfır, `x ≥ 8` ← kaynak bayt `b + 2 + x − 8`.
const fn u8_pencere(ust: bool) -> [[u8; 32]; 8] {
    let mut t = [[0x80u8; 32]; 8];
    let mut bi = 0;
    while bi < 5 {
        let mut x = 0;
        while x < 16 {
            let v = if (x >= 8) == ust {
                (bi + (x & 7)) as u8
            } else {
                0x80
            };
            t[bi][x] = v;
            t[bi][16 + x] = v;
            x += 1;
        }
        bi += 1;
    }
    t
}
const U8_ALT: [[u8; 32]; 8] = u8_pencere(false);
const U8_UST: [[u8; 32]; 8] = u8_pencere(true);

/// Tam kenarlı 8×8 (8 bpc) gövde, CDEF-V0 aile C: **u8 alanı**, yazmaç başına 32 piksel
/// (dört satır: alt yarı `y`, `y+1`; üst yarı `y+2`, `y+3`).
///
/// Bir tapın katkısı işaretli tek değer yerine iki işaretsiz parçayla tutulur:
/// `d⁺ = (p − px)₊`, `d⁻ = (px − p)₊` (biri sıfır), `|d| = d⁺ | d⁻`,
/// `t = (thr − (|d| >> shift))₊`, `c⁺ = min(d⁺, t)`, `c⁻ = min(d⁻, t)`; `c⁺ − c⁻` dav1d
/// `constrain`'ının (`src/cdef_tmpl.c:37-42`) tam değeridir. Parçalar katsayıyla u8'de toplanır:
/// birincil `k0·(c₀ + c₁) + k1·(c₂ + c₃) ≤ 180` (8 bpc'de güç ≤ 15, `(k0, k1) ∈ {(4, 2), (3, 3)}`),
/// ikincil `2·Σ c + Σ c ≤ 48` (güç ≤ 4); toplam ≤ 228 < 256, taşma yok. Sonda `S⁺ − S⁻`
/// `pmaddubsw` (`[1, −1]`) ile `i16`'ya geçer; yuvarlama, `px` eklemesi ve (ikisi de
/// varsa) min/maks kırpması [`filter_w`] ile aynıdır. Kırpma u8'e paketlendikten sonra yapılır:
/// `min, max ∈ [0, 255]` olduğundan `clamp(sat(r)) = clamp(r)`; kırpmasız yollarda
/// `px + adj` zaten `[0, 255]` içindedir (birincil ya da ikincil katsayı toplamı 12 < 16).
/// Dört satırlık pencere iki `pshufb`'un `or`'udur: `Q[i] = [R(i) | R(i+2)]`, satır çifti
/// `[R(i) ‖ R(i+1)]` için `ALT(Q[i]) | UST(Q[i+1])`.
#[target_feature(enable = "avx2")]
#[inline]
fn filter_tam_u8<const PRI: bool, const SEC: bool>(
    dst: &mut [u8],
    stride: usize,
    left: &[u8],
    top: &[u8],
    bottom: &[u8],
    params: CdefFilterParams,
) {
    let minmax = PRI && SEC;
    // ---- 1) kaynak satırları: R[i] = mantıksal satır i − 2, bayt 0..11 = sütun −2..9 -------
    let z128 = _mm_setzero_si128();
    let mut rows = [z128; 16];
    rows[0] = edge_row::<8>(top, 0);
    rows[1] = edge_row::<8>(top, stride);
    for r in 0..8 {
        let l = i32::from(le!(u16, 2, left, 2 * r));
        rows[(r + 2) & 15] = block_row::<8>(dst, r * stride, l);
    }
    rows[10] = edge_row::<8>(bottom, 0);
    rows[11] = edge_row::<8>(bottom, stride);
    let z = _mm256_setzero_si256();
    // `w` = tap satırından başlayan satır penceresi ([`satir_penceresi`]); `i` grup içi sabit.
    // Dört satırlık yazmaç alt yarıda `w[i]`, `w[i+1]`, üst yarıda `w[i+2]`, `w[i+3]` satırlarını
    // taşır. Kaynak yazmaç çiftleri (`[w[i] ‖ w[i+2]]`, `[w[i+1] ‖ w[i+3]]`) tap anında 128 bit
    // satır okumalarından kurulur; önceden kurulup saklanan 256 bit çift dizisi yoktur. O dizinin
    // bazı öğelerini derleyici iki 128 bit saklamaya bölüyor, tap'in dinamik dizinli 256 bit
    // okuması iki saklamayı birden kapsadığı için saklamadan okumaya iletim başarısız oluyordu
    // (13491c1 V0a ccvb: `suz_tam` örneklerinin ~%25'i bu okumalarda). Okunan iki satır bitişik
    // değildir (`i`, `i+2`), okumalar tek 256 bit okumada birleşmez.
    let pencere = |w: &[__m128i; 8], i: usize, bi: usize| -> __m256i {
        let a = _mm256_set_m128i(w[i + 2], w[i]);
        let b = _mm256_set_m128i(w[i + 3], w[i + 1]);
        _mm256_or_si256(
            _mm256_shuffle_epi8(a, load_u8x32(&U8_ALT[bi & 7])),
            _mm256_shuffle_epi8(b, load_u8x32(&U8_UST[bi & 7])),
        )
    };

    // ---- 2) iki grup (satır 0..3, 4..7) ------------------------------------------------------
    let w2: &[__m128i; 8] = satir_penceresi(&rows, 2);
    let px = [pencere(w2, 0, 2), pencere(w2, 4, 2)];
    let mut minv = px;
    let mut maxv = px;
    let taps = &TAPS16[usize::from(params.dir & 7)];
    let damping = i32::from(params.damping);
    let mut tap = |t: &Tap,
                   thr: __m256i,
                   cnt: __m128i,
                   mask: __m256i,
                   ap: &mut [__m256i; 2],
                   an: &mut [__m256i; 2]| {
        let w: &[__m128i; 8] = satir_penceresi(&rows, t.row & 7);
        for g in 0..2 {
            let p = pencere(w, 4 * g, t.bi);
            let dp = _mm256_subs_epu8(p, px[g]);
            let dn = _mm256_subs_epu8(px[g], p);
            let ad = _mm256_or_si256(dp, dn);
            let sh = _mm256_and_si256(_mm256_srl_epi16(ad, cnt), mask);
            let t = _mm256_subs_epu8(thr, sh);
            ap[g] = _mm256_add_epi8(ap[g], _mm256_min_epu8(dp, t));
            an[g] = _mm256_add_epi8(an[g], _mm256_min_epu8(dn, t));
            if minmax {
                minv[g] = _mm256_min_epu8(p, minv[g]);
                maxv[g] = _mm256_max_epu8(p, maxv[g]);
            }
        }
    };
    let kaydir = |s: i32| -> (__m128i, __m256i) {
        let s = s.clamp(0, 31);
        (
            _mm_cvtsi32_si128(s),
            _mm256_set1_epi8((0xFFu32 >> s.min(8)) as u8 as i8),
        )
    };
    let mut sp = [z; 2];
    let mut sn = [z; 2];
    if PRI {
        // dav1d `src/cdef_tmpl.c:121-123,131,139` — 8-bit'te `bitdepth_min_8 = 0`.
        let pri = i32::from(params.pri_strength);
        let thr = _mm256_set1_epi8(pri as i8);
        let (cnt, mask) = kaydir(damping - ilog2(pri));
        let (mut a0p, mut a0n, mut a1p, mut a1n) = ([z; 2], [z; 2], [z; 2], [z; 2]);
        tap(&taps[0], thr, cnt, mask, &mut a0p, &mut a0n);
        tap(&taps[1], thr, cnt, mask, &mut a0p, &mut a0n);
        tap(&taps[2], thr, cnt, mask, &mut a1p, &mut a1n);
        tap(&taps[3], thr, cnt, mask, &mut a1p, &mut a1n);
        // (k0, k1) = (4, 2) → 2·(2·a0 + a1); (3, 3) → 3·(a0 + a1).
        let cift = pri & 1 == 0;
        for g in 0..2 {
            let birlestir = |a0: __m256i, a1: __m256i| {
                if cift {
                    let t = _mm256_add_epi8(_mm256_add_epi8(a0, a0), a1);
                    _mm256_add_epi8(t, t)
                } else {
                    let t = _mm256_add_epi8(a0, a1);
                    _mm256_add_epi8(_mm256_add_epi8(t, t), t)
                }
            };
            sp[g] = birlestir(a0p[g], a1p[g]);
            sn[g] = birlestir(a0n[g], a1n[g]);
        }
    }
    if SEC {
        // dav1d `src/cdef_tmpl.c:125,144-155`: `k = 0` dörtlüsü katsayı 2, `k = 1` dörtlüsü 1.
        let sec = i32::from(params.sec_strength);
        let thr = _mm256_set1_epi8(sec as i8);
        let (cnt, mask) = kaydir(damping - ilog2(sec));
        let (mut a2p, mut a2n, mut a1p, mut a1n) = ([z; 2], [z; 2], [z; 2], [z; 2]);
        for t in &taps[4..8] {
            tap(t, thr, cnt, mask, &mut a2p, &mut a2n);
        }
        for t in &taps[8..12] {
            tap(t, thr, cnt, mask, &mut a1p, &mut a1n);
        }
        for g in 0..2 {
            let p = _mm256_add_epi8(_mm256_add_epi8(a2p[g], a2p[g]), a1p[g]);
            let n = _mm256_add_epi8(_mm256_add_epi8(a2n[g], a2n[g]), a1n[g]);
            sp[g] = _mm256_add_epi8(sp[g], p);
            sn[g] = _mm256_add_epi8(sn[g], n);
        }
    }

    // ---- 3) sonuç: `S = S⁺ − S⁻` (i16), `(S − (S < 0) + 8) >> 4` (dav1d `src/cdef_tmpl.c:165,184,210`)
    let bir_eksi = _mm256_set1_epi16(0xFF01u16 as i16);
    let eight = _mm256_set1_epi16(8);
    for g in 0..2 {
        let yuvarla = |s: __m256i| {
            let neg = _mm256_cmpgt_epi16(z, s);
            let r = _mm256_sub_epi16(s, _mm256_srli_epi16::<15>(neg));
            _mm256_srai_epi16::<4>(_mm256_add_epi16(r, eight))
        };
        let lo = _mm256_maddubs_epi16(_mm256_unpacklo_epi8(sp[g], sn[g]), bir_eksi);
        let hi = _mm256_maddubs_epi16(_mm256_unpackhi_epi8(sp[g], sn[g]), bir_eksi);
        let lo = _mm256_add_epi16(yuvarla(lo), _mm256_unpacklo_epi8(px[g], z));
        let hi = _mm256_add_epi16(yuvarla(hi), _mm256_unpackhi_epi8(px[g], z));
        let mut r = _mm256_packus_epi16(lo, hi);
        if minmax {
            // dav1d `src/cdef_tmpl.c:165` — `iclip(v, min, max)`
            r = _mm256_min_epu8(_mm256_max_epu8(r, minv[g]), maxv[g]);
        }
        let a = _mm256_castsi256_si128(r);
        let b = _mm256_extracti128_si256::<1>(r);
        let y = 4 * g;
        store_u8x8(chunk_mut(dst, y * stride), a);
        store_u8x8(chunk_mut(dst, (y + 1) * stride), _mm_unpackhi_epi64(a, a));
        store_u8x8(chunk_mut(dst, (y + 2) * stride), b);
        store_u8x8(chunk_mut(dst, (y + 3) * stride), _mm_unpackhi_epi64(b, b));
    }
}

/// Aile D (iki düzlem tek yazmaçta) pencere maskeleri, `W = 4`, sütun kayması `b ∈ [−2, 2]`
/// (indeks `b + 2`; 5..7 kullanılmaz). Kaynak yarı = `[R(i) (8 bayt) ‖ R(i+1) (8 bayt)]`.
/// `ALT`: bayt `x < 4` ← `b + 2 + x`, `4 ≤ x < 8` ← `8 + b + 2 + x − 4`, `x ≥ 8` sıfır;
/// `UST`: aynı seçim `8 + x` konumlarına. İki yarıda aynı.
const fn uv_pencere(ust: bool) -> [[u8; 32]; 8] {
    let mut t = [[0x80u8; 32]; 8];
    let mut bi = 0;
    while bi < 5 {
        let mut x = 0;
        while x < 8 {
            let v = (if x < 4 { bi + x } else { 8 + bi + x - 4 }) as u8;
            let at = if ust { 8 + x } else { x };
            t[bi][at] = v;
            t[bi][16 + at] = v;
            x += 1;
        }
        bi += 1;
    }
    t
}
const UV_ALT: [[u8; 32]; 8] = uv_pencere(false);
const UV_UST: [[u8; 32]; 8] = uv_pencere(true);

/// `W = 4` kroma düzleminin satırları `R(i)` (`i = 0 .. H+3`, mantıksal satır `i − 2`), 8 bayt
/// küçük sonlu: sütun −2..5. Kenar satırları `t` / `b`'den (indeks 0 = sütun −2); blok
/// satırlarında sütun −2, −1 sol yedekten (`l`), 0..3 ve 4, 5 `d`'den — [`block_row`]`::<4>` ile
/// aynı baytlar ve aynı dilim sınırı (`o + 6`). Skaler okunur; yazmaçlara çağıran taşır.
#[inline(always)]
fn uv_satirlari<const H: usize>(
    d: &[u8],
    l: &[u8],
    (t, b): (&[u8], &[u8]),
    stride: usize,
) -> [i64; 12] {
    let mut r = [0i64; 12];
    r[0] = le!(i64, 8, t, 0);
    r[1] = le!(i64, 8, t, stride);
    for y in 0..H {
        let o = y * stride;
        let v = u64::from(le!(u16, 2, l, 2 * y))
            | (u64::from(le!(u32, 4, d, o)) << 16)
            | (u64::from(le!(u16, 2, d, o + 4)) << 48);
        r[y + 2] = v as i64;
    }
    r[H + 2] = le!(i64, 8, b, 0);
    r[H + 3] = le!(i64, 8, b, stride);
    r
}

/// Tam kenarlı `4 × H` (8 bpc, `H ∈ {4, 8}`) kroma gövdesi, CDEF-V0 aile D: **U ve V tek
/// yazmaçta** (alt yarı U, üst yarı V; yarı başına dört satır × 4 piksel, u8). İki kroma düzlemi
/// yönü, gücü ve sönümü paylaştığı için tap maskeleri ve eşikler ortaktır; 4:2:0'da iki
/// düzlemin bütün bloğu tek yazmaçtır. Aritmetik [`filter_tam_u8`] ile aynıdır (u8 parçaları,
/// toplam ≤ 228, sonda `pmaddubsw`); güç sınırı çağıranda denetlenir.
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx2")]
#[inline]
fn filter_uv_u8<const H: usize, const PRI: bool, const SEC: bool>(
    du: &mut [u8],
    dv: &mut [u8],
    stride: usize,
    lu: &[u8],
    lv: &[u8],
    (tu, tv): (&[u8], &[u8]),
    (bu, bv): (&[u8], &[u8]),
    params: CdefFilterParams,
) {
    let minmax = PRI && SEC;
    // ---- 1) satırlar: R[i] = mantıksal satır i − 2, 8 bayt = sütun −2..5 (skaler) -----------
    // Çift dizisi `X(i) = [R(i) ‖ R(i+1)]` (16 bayt) düzlem başına ayrı 128 bit dizidedir; pencere
    // yazmacı (alt yarı U, üst yarı V) tap anında iki 128 bit okumadan kurulur. Önceki biçimde
    // satırlar satır içine alınmayan bir kapanışta 128 bit diziye yazılıyor, U/V yazmaç dizisi
    // 256 bit okumalarla kuruluyor ve bu okumalar iki saklamayı birden kapsıyordu (saklamadan
    // okumaya iletim hatası; 13491c1 V0a ccvb: `sb8_govde<1,1>` örneklerinin ~%65'i).
    let ru = uv_satirlari::<H>(du, lu, (tu, bu), stride);
    let rv = uv_satirlari::<H>(dv, lv, (tv, bv), stride);
    let z128 = _mm_setzero_si128();
    let (mut xu, mut xv) = ([z128; 16], [z128; 16]);
    for i in 0..H + 3 {
        xu[i] = _mm_set_epi64x(ru[i + 1], ru[i]);
        xv[i] = _mm_set_epi64x(rv[i + 1], rv[i]);
    }
    let z = _mm256_setzero_si256();
    // Dört satırlık pencere: `ALT([Xu(i) ‖ Xv(i)]) | UST([Xu(i+2) ‖ Xv(i+2)])` = satır i .. i+3.
    // `wu`, `wv` = tap satırından başlayan pencereler ([`satir_penceresi`]); `i` grup içi sabit.
    let pencere = |wu: &[__m128i; 8], wv: &[__m128i; 8], i: usize, bi: usize| -> __m256i {
        _mm256_or_si256(
            _mm256_shuffle_epi8(_mm256_set_m128i(wv[i], wu[i]), load_u8x32(&UV_ALT[bi & 7])),
            _mm256_shuffle_epi8(
                _mm256_set_m128i(wv[i + 2], wu[i + 2]),
                load_u8x32(&UV_UST[bi & 7]),
            ),
        )
    };
    let ng = H / 4;
    let mut px = [z; 2];
    let (w2u, w2v): (&[__m128i; 8], &[__m128i; 8]) =
        (satir_penceresi(&xu, 2), satir_penceresi(&xv, 2));
    for (g, v) in px.iter_mut().enumerate().take(ng) {
        *v = pencere(w2u, w2v, 4 * g, 2);
    }
    let mut minv = px;
    let mut maxv = px;
    let taps = &TAPS16[usize::from(params.dir & 7)];
    let damping = i32::from(params.damping);
    let mut tap = |t: &Tap,
                   thr: __m256i,
                   cnt: __m128i,
                   mask: __m256i,
                   ap: &mut [__m256i; 2],
                   an: &mut [__m256i; 2]| {
        let r = t.row & 7;
        let (wu, wv): (&[__m128i; 8], &[__m128i; 8]) =
            (satir_penceresi(&xu, r), satir_penceresi(&xv, r));
        for g in 0..ng {
            let p = pencere(wu, wv, 4 * g, t.bi);
            let dp = _mm256_subs_epu8(p, px[g]);
            let dn = _mm256_subs_epu8(px[g], p);
            let ad = _mm256_or_si256(dp, dn);
            let sh = _mm256_and_si256(_mm256_srl_epi16(ad, cnt), mask);
            let t = _mm256_subs_epu8(thr, sh);
            ap[g] = _mm256_add_epi8(ap[g], _mm256_min_epu8(dp, t));
            an[g] = _mm256_add_epi8(an[g], _mm256_min_epu8(dn, t));
            if minmax {
                minv[g] = _mm256_min_epu8(p, minv[g]);
                maxv[g] = _mm256_max_epu8(p, maxv[g]);
            }
        }
    };
    let kaydir = |s: i32| -> (__m128i, __m256i) {
        let s = s.clamp(0, 31);
        (
            _mm_cvtsi32_si128(s),
            _mm256_set1_epi8((0xFFu32 >> s.min(8)) as u8 as i8),
        )
    };
    let mut sp = [z; 2];
    let mut sn = [z; 2];
    if PRI {
        // dav1d `src/cdef_tmpl.c:121-123,131,139` — 8-bit'te `bitdepth_min_8 = 0`.
        let pri = i32::from(params.pri_strength);
        let thr = _mm256_set1_epi8(pri as i8);
        let (cnt, mask) = kaydir(damping - ilog2(pri));
        let (mut a0p, mut a0n, mut a1p, mut a1n) = ([z; 2], [z; 2], [z; 2], [z; 2]);
        tap(&taps[0], thr, cnt, mask, &mut a0p, &mut a0n);
        tap(&taps[1], thr, cnt, mask, &mut a0p, &mut a0n);
        tap(&taps[2], thr, cnt, mask, &mut a1p, &mut a1n);
        tap(&taps[3], thr, cnt, mask, &mut a1p, &mut a1n);
        // (k0, k1) = (4, 2) → 2·(2·a0 + a1); (3, 3) → 3·(a0 + a1).
        let cift = pri & 1 == 0;
        let birlestir = |a0: __m256i, a1: __m256i| {
            if cift {
                let t = _mm256_add_epi8(_mm256_add_epi8(a0, a0), a1);
                _mm256_add_epi8(t, t)
            } else {
                let t = _mm256_add_epi8(a0, a1);
                _mm256_add_epi8(_mm256_add_epi8(t, t), t)
            }
        };
        for g in 0..ng {
            sp[g] = birlestir(a0p[g], a1p[g]);
            sn[g] = birlestir(a0n[g], a1n[g]);
        }
    }
    if SEC {
        // dav1d `src/cdef_tmpl.c:125,144-155`: `k = 0` dörtlüsü katsayı 2, `k = 1` dörtlüsü 1.
        let sec = i32::from(params.sec_strength);
        let thr = _mm256_set1_epi8(sec as i8);
        let (cnt, mask) = kaydir(damping - ilog2(sec));
        let (mut a2p, mut a2n, mut a1p, mut a1n) = ([z; 2], [z; 2], [z; 2], [z; 2]);
        for t in &taps[4..8] {
            tap(t, thr, cnt, mask, &mut a2p, &mut a2n);
        }
        for t in &taps[8..12] {
            tap(t, thr, cnt, mask, &mut a1p, &mut a1n);
        }
        for g in 0..ng {
            let p = _mm256_add_epi8(_mm256_add_epi8(a2p[g], a2p[g]), a1p[g]);
            let n = _mm256_add_epi8(_mm256_add_epi8(a2n[g], a2n[g]), a1n[g]);
            sp[g] = _mm256_add_epi8(sp[g], p);
            sn[g] = _mm256_add_epi8(sn[g], n);
        }
    }

    // ---- 3) sonuç (dav1d `src/cdef_tmpl.c:165,184,210`), alt yarı U, üst yarı V ----------
    let bir_eksi = _mm256_set1_epi16(0xFF01u16 as i16);
    let eight = _mm256_set1_epi16(8);
    let yuvarla = |s: __m256i| {
        let neg = _mm256_cmpgt_epi16(z, s);
        let r = _mm256_sub_epi16(s, _mm256_srli_epi16::<15>(neg));
        _mm256_srai_epi16::<4>(_mm256_add_epi16(r, eight))
    };
    for g in 0..ng {
        let lo = _mm256_maddubs_epi16(_mm256_unpacklo_epi8(sp[g], sn[g]), bir_eksi);
        let hi = _mm256_maddubs_epi16(_mm256_unpackhi_epi8(sp[g], sn[g]), bir_eksi);
        let lo = _mm256_add_epi16(yuvarla(lo), _mm256_unpacklo_epi8(px[g], z));
        let hi = _mm256_add_epi16(yuvarla(hi), _mm256_unpackhi_epi8(px[g], z));
        let mut r = _mm256_packus_epi16(lo, hi);
        if minmax {
            // dav1d `src/cdef_tmpl.c:165` — `iclip(v, min, max)`
            r = _mm256_min_epu8(_mm256_max_epu8(r, minv[g]), maxv[g]);
        }
        let y = 4 * g;
        for (d, v) in [
            (&mut *du, _mm256_castsi256_si128(r)),
            (&mut *dv, _mm256_extracti128_si256::<1>(r)),
        ] {
            store_u8x4(chunk_mut(d, y * stride), v);
            store_u8x4(chunk_mut(d, (y + 1) * stride), _mm_srli_si128::<4>(v));
            store_u8x4(chunk_mut(d, (y + 2) * stride), _mm_srli_si128::<8>(v));
            store_u8x4(chunk_mut(d, (y + 3) * stride), _mm_srli_si128::<12>(v));
        }
    }
}

/// Tam kenarlı tek düzlem bloğu: birincil/ikincil güce göre [`filter_tam`] monomorfu (ikisi
/// de sıfırsa süzgeç etkisizdir, `dst` değişmez).
#[target_feature(enable = "avx2")]
#[inline]
fn suz_tam<const W: usize, const H: usize>(
    dst: &mut [u8],
    stride: usize,
    left: &[u8],
    top: &[u8],
    bottom: &[u8],
    params: CdefFilterParams,
) {
    // Aile C (u8 alanı) 8×8'de; toplam sınırı 8 bpc güçlerine dayanır (birincil ≤ 15,
    // ikincil ≤ 4; [`filter_tam_u8`]). Sınır dışı güç (sözdiziminde yok) `i16` gövdesine gider.
    if W == 8 && H == 8 && params.pri_strength <= 15 && params.sec_strength <= 4 {
        match (params.pri_strength != 0, params.sec_strength != 0) {
            (true, true) => filter_tam_u8::<true, true>(dst, stride, left, top, bottom, params),
            (true, false) => filter_tam_u8::<true, false>(dst, stride, left, top, bottom, params),
            (false, true) => filter_tam_u8::<false, true>(dst, stride, left, top, bottom, params),
            (false, false) => {}
        }
        return;
    }
    match (params.pri_strength != 0, params.sec_strength != 0) {
        (true, true) => filter_tam::<W, H, true, true>(dst, stride, left, top, bottom, params),
        (true, false) => filter_tam::<W, H, true, false>(dst, stride, left, top, bottom, params),
        (false, true) => filter_tam::<W, H, false, true>(dst, stride, left, top, bottom, params),
        (false, false) => {}
    }
}

/// Süper blok döngüsü gövdesi (dav1d `cdef_brow` blok döngüsü; `arm::cdef_sb::sb_govde`'nin
/// 8 bpc AVX2 eşi). Süzülen her 8×8'de luma ve iki kroma doğrudan tam kenarlı çekirdeğe gider:
/// düzlem kurulumu, işlev işaretçisi ve giriş sözleşmesi katmanı yoktur.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
#[inline(never)]
#[target_feature(enable = "avx2")]
fn sb8_govde<const SSH: usize, const SSV: usize>(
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
    // SB düzeyi pencere denetimi: koşullar `bx`'te tekdüzedir (alt sınır ilk blokta, üst
    // sınırlar son blokta en sıkı); ilk ve son blok yeterse blok başına denetim atlanır.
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
            suz_tam::<8, 8>(
                &mut ust[off..],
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
            // Aile D: 4:2:0 / 4:2:2'de iki kroma düzlemi tek yazmaçta (u8 toplam sınırı 8 bpc
            // güçlerine dayanır; aşan güç düzlem başına gövdeye gider). Yedekler önce iki düzlem
            // için alınır: bir düzlemin süzülmesi ötekinin baytlarını değiştirmez.
            if SSH == 1 && p.uv_pri <= 15 && p.uv_sec <= 4 {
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
                let (gu, gv) = (&mut uu[off..], &mut vu[off..]);
                let ust = (&tops[1][xuv..], &tops[2][xuv..]);
                let alt = (&ua[xuv - 2..], &va[xuv - 2..]);
                let (lu, lv) = (&lb[1], &lb[2]);
                macro_rules! uv {
                    ($h:literal) => {
                        match (p.uv_pri != 0, p.uv_sec != 0) {
                            (true, true) => filter_uv_u8::<$h, true, true>(
                                gu, gv, uvs, lu, lv, ust, alt, params,
                            ),
                            (true, false) => filter_uv_u8::<$h, true, false>(
                                gu, gv, uvs, lu, lv, ust, alt, params,
                            ),
                            (false, true) => filter_uv_u8::<$h, false, true>(
                                gu, gv, uvs, lu, lv, ust, alt, params,
                            ),
                            (false, false) => {}
                        }
                    };
                }
                if SSV == 1 {
                    uv!(4);
                } else {
                    uv!(8);
                }
            } else {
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
                    let (ust, alt) = d.split_at_mut(uv_alt);
                    let (dst, top, bot) = (&mut ust[off..], &tops[pl][xuv..], &alt[xuv - 2..]);
                    match (SSH, SSV) {
                        (1, 1) => suz_tam::<4, 4>(dst, uvs, &lb[pl], top, bot, params),
                        (1, _) => suz_tam::<4, 8>(dst, uvs, &lb[pl], top, bot, params),
                        _ => suz_tam::<8, 8>(dst, uvs, &lb[pl], top, bot, params),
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

/// `[i8; 16]` → yazmaç.
#[target_feature(enable = "avx2")]
#[inline]
fn v16(m: &[i8; 16]) -> __m128i {
    _mm_setr_epi8(
        m[0], m[1], m[2], m[3], m[4], m[5], m[6], m[7], m[8], m[9], m[10], m[11], m[12], m[13],
        m[14], m[15],
    )
}

// ---------------------------------------------------------------------------
// 16 bpc (10 ve 12 bit) — F4-CDEF b (P29)
// ---------------------------------------------------------------------------

/// Belirteçli 16 bpc `dir` dispatch yuvası işaretçisi: yalnız [`Avx2Token`] ile.
#[must_use]
pub const fn find_dir16_fn(_avx2: Avx2Token) -> CdefDirFn {
    find_dir16_entry
}

/// Belirteçli 16 bpc `filter` dispatch yuvası işaretçisi: yalnız [`Avx2Token`] ile.
#[must_use]
pub const fn filter16_fn(_avx2: Avx2Token) -> CdefFilterFn {
    filter16_entry
}

/// 16 bpc `dir` girişi. Adresi yalnız [`find_dir16_fn`] (belirteçli) ile verilir.
fn find_dir16_entry(img: &[u8], stride: usize, bit_depth: CdefBitDepth) -> CdefDirResult {
    if bit_depth == CdefBitDepth::B8
        || 7usize
            .checked_mul(stride)
            .and_then(|v| v.checked_add(16))
            .is_none_or(|need| img.len() < need)
    {
        // Sözleşme dışı: o bit derinliğinin skaler monomorfu.
        return (CdefDsp::scalar_for(bit_depth).dir)(img, stride, bit_depth);
    }
    let shift = bit_depth.min_8() as i32;
    // SAFETY: (1) ISA: bu işlevin adresi yalnız `Avx2Token` ile verilir
    // (`find_dir16_fn`); belirteç AVX2 tespiti + maske izninin kanıtıdır
    // (`cpu::token`). (2) sınır: `img.len() >= 7*stride + 16`; gövdenin en büyük
    // okuması `img[7*stride .. 7*stride + 16]`'dır ve ayrıca denetlenir.
    // (3) hizalama/takma ad: gövde `img`'yi yalnız okur, yerel dizilere yazar.
    unsafe { find_dir16_avx2(img, stride, shift) }
}

/// 16 bpc `filter` girişi. Adresi yalnız [`filter16_fn`] (belirteçli) ile verilir.
fn filter16_entry(
    dst: &mut [u8],
    stride: usize,
    left: &[u8],
    top: &[u8],
    bottom: &[u8],
    params: CdefFilterParams,
) {
    let w = params.size.w();
    let h = params.size.h();
    let e = params.edges;
    // Sözleşme (bayt; `bpp = 2`): yalnız okuma sınırlarını güvenceye alır.
    // `damping` 16 bpc'de `cdef_damping + 3 + bitdepth_min_8` ≤ 10.
    let ok = params.bit_depth != CdefBitDepth::B8
        && params.damping <= 6 + params.bit_depth.min_8() as u8
        && params.dir < 8
        && stride >= 2 * (w + 4)
        && (h - 1)
            .checked_mul(stride)
            .and_then(|v| v.checked_add(2 * (w + 2)))
            .is_some_and(|need| dst.len() >= need)
        && (!e.contains(CdefEdgeFlags::HAVE_LEFT) || left.len() >= h * 4)
        && (!e.contains(CdefEdgeFlags::HAVE_TOP)
            || stride
                .checked_add(2 * (w + 4))
                .is_some_and(|need| top.len() >= need))
        && (!e.contains(CdefEdgeFlags::HAVE_BOTTOM)
            || stride
                .checked_add(2 * (w + 4))
                .is_some_and(|need| bottom.len() >= need));
    if !ok {
        let fb = CdefDsp::scalar_for(params.bit_depth).fb[params.size.index()];
        fb(dst, stride, left, top, bottom, params);
        return;
    }
    // SAFETY: (1) ISA: bu işlevin adresi yalnız `Avx2Token` ile verilir
    // (`filter16_fn`); belirteç AVX2 tespiti + maske izninin kanıtıdır.
    // (2) sınır: yukarıdaki denetimler gövdenin okuduğu her baytı kapsar (dst
    // satırları sütun `0..w+2`; bayrağı olan kenarda top/bottom
    // `row*stride + 2(w+4)`, left `4h`; bayraksız kenar dilimi okunmaz);
    // gövdenin yüklemeleri bu aralıklarda denetimli dizi referanslarıdır.
    // (3) hizalama/takma ad: `dst` tek `&mut`, kaynaklar `&`.
    unsafe { filter16_avx2(dst, stride, left, top, bottom, params) }
}

/// 16 bpc satırın 8 pikseli, `i16` lane'lerde `(px >> bitdepth_min_8) − 128`
/// (dav1d `cdef_tmpl.c:249`).
#[target_feature(enable = "avx2")]
#[inline]
fn dir_row16(img: &[u8], off: usize, sh: __m128i) -> __m128i {
    let v = load_u8x16(chunk(img, off));
    _mm_sub_epi16(_mm_srl_epi16(v, sh), _mm_set1_epi16(128))
}

/// 16 bpc yön taraması (AVX2): satırlar 8 bit'e indirgendikten sonra 8 bpc
/// gövdesiyle aynı maliyet hesabı ([`dir_maliyet`]; satır çiftleri `[r_k | r_{7−k}]`).
#[target_feature(enable = "avx2")]
fn find_dir16_avx2(img: &[u8], stride: usize, shift: i32) -> CdefDirResult {
    let sh = _mm_cvtsi32_si128(shift);
    let r0 = dir_row16(img, 0, sh);
    let r1 = dir_row16(img, stride, sh);
    let r2 = dir_row16(img, 2 * stride, sh);
    let r3 = dir_row16(img, 3 * stride, sh);
    let r4 = dir_row16(img, 4 * stride, sh);
    let r5 = dir_row16(img, 5 * stride, sh);
    let r6 = dir_row16(img, 6 * stride, sh);
    let r7 = dir_row16(img, 7 * stride, sh);
    dir_maliyet([
        _mm256_set_m128i(r7, r0),
        _mm256_set_m128i(r6, r1),
        _mm256_set_m128i(r5, r2),
        _mm256_set_m128i(r4, r3),
    ])
}

/// 16 bpc CDEF filtresi (AVX2) — dav1d `cdef_filter_block_c` ile bit-exact.
///
/// Güvenli `#[target_feature]` işlevidir; çağıranın sözleşmesi
/// `filter16_entry`'dedir.
#[target_feature(enable = "avx2")]
fn filter16_avx2(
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
        return; // sözleşme dışı; skaler yolla aynı karar (dst değişmez)
    }
    match (params.size, pri != 0 && sec != 0) {
        (CdefBlockSize::W8H8, true) => filter16_w8::<true>(dst, stride, left, top, bottom, params),
        (CdefBlockSize::W8H8, false) => {
            filter16_w8::<false>(dst, stride, left, top, bottom, params)
        }
        (CdefBlockSize::W4H8, true) => {
            filter16_w4::<8, true>(dst, stride, left, top, bottom, params);
        }
        (CdefBlockSize::W4H8, false) => {
            filter16_w4::<8, false>(dst, stride, left, top, bottom, params);
        }
        (CdefBlockSize::W4H4, true) => {
            filter16_w4::<4, true>(dst, stride, left, top, bottom, params);
        }
        (CdefBlockSize::W4H4, false) => {
            filter16_w4::<4, false>(dst, stride, left, top, bottom, params);
        }
    }
}

/// 16 bpc tap tablosu, yön başına (derleme zamanı; çağrı başına hesap yok):
/// `[0..4]` birincil (`k = 0` çifti, `k = 1` çifti), `[4..12]` ikincil (`k = 0`
/// dörtlüsü, `k = 1` dörtlüsü). Katsayılar çağrıda (`pri_tap` bit derinliğine
/// ve güce bağlı); `k` alanı kullanılmaz.
pub(super) const TAPS16: [[Tap; 12]; 8] = {
    let mut t = [[Tap {
        row: 0,
        bi: 0,
        k: 0,
    }; 12]; 8];
    let mut dir = 0;
    while dir < 8 {
        let mut j = 0;
        while j < 2 {
            let (a, b) = DIR_AB[dir + 2][j];
            t[dir][2 * j] = Tap {
                row: (a + 2) as usize,
                bi: (b + 2) as usize,
                k: 0,
            };
            t[dir][2 * j + 1] = Tap {
                row: (2 - a) as usize,
                bi: (2 - b) as usize,
                k: 0,
            };
            let (a2, b2) = DIR_AB[dir + 4][j];
            let (a3, b3) = DIR_AB[dir][j];
            t[dir][4 + 4 * j] = Tap {
                row: (a2 + 2) as usize,
                bi: (b2 + 2) as usize,
                k: 0,
            };
            t[dir][4 + 4 * j + 1] = Tap {
                row: (2 - a2) as usize,
                bi: (2 - b2) as usize,
                k: 0,
            };
            t[dir][4 + 4 * j + 2] = Tap {
                row: (a3 + 2) as usize,
                bi: (b3 + 2) as usize,
                k: 0,
            };
            t[dir][4 + 4 * j + 3] = Tap {
                row: (2 - a3) as usize,
                bi: (2 - b3) as usize,
                k: 0,
            };
            j += 1;
        }
        dir += 1;
    }
    t
};

/// [`TAPS16`] taplarının tampon kayması (bayt), yön başına: satır `row · adim`, sütun `2 · bi`.
pub(super) const fn ofs16(adim: usize) -> [[usize; 12]; 8] {
    let mut o = [[0usize; 12]; 8];
    let mut d = 0;
    while d < 8 {
        let mut i = 0;
        while i < 12 {
            o[d][i] = TAPS16[d][i].row * adim + 2 * TAPS16[d][i].bi;
            i += 1;
        }
        d += 1;
    }
    o
}

/// 8 sütunluk (satır adımı 32 bayt) ve 4 sütunluk (16 bayt) tamponların tap kaymaları.
static OFS16_W8: [[usize; 12]; 8] = ofs16(32);
pub(super) static OFS16_W4: [[usize; 12]; 8] = ofs16(16);

/// 16 bpc dolgu pikseli (komşu yok): `0x8000`. Geçerli piksel `0 ..= 4095`
/// iken `p − px` sarmalı `|d| ≥ 28 673` verir; `damping ≤ 10` ve
/// `u = ilog2(eşik)` için `|d| >> max(damping − u, 0) ≥ 28·2^u > eşik`
/// olduğundan `constrain` katkısı 0'dır. İşaretsiz min'de en büyük, işaretli
/// max'ta en küçük değerdir: kırpma aralığını da değiştirmez. Böylece kenar
/// bayrakları yalnız tampon kurulumunu etkiler (süzgeç döngüsü tek biçim).
const DOLGU16: i16 = i16::MIN;
/// İki dolgu pikseli (`left` sütunu yerine, 32 bit).
const DOLGU16_2: i32 = 0x8000_8000_u32 as i32;

/// 16 bpc çağrı sabitleri: eşikler, kaydırma sayıları, birincil katsayılar.
#[derive(Clone, Copy)]
struct Kat16 {
    pri: bool,
    sec: bool,
    pri_thr: __m256i,
    sec_thr: __m256i,
    pri_cnt: __m128i,
    sec_cnt: __m128i,
    pk: [__m256i; 2],
}

/// [`Kat16`] kurulumu (dav1d `src/cdef_tmpl.c:121-155`).
#[target_feature(enable = "avx2")]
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
        pri_thr: _mm256_set1_epi16(pri as i16),
        sec_thr: _mm256_set1_epi16(sec as i16),
        pri_cnt: _mm_cvtsi32_si128(pri_sh),
        sec_cnt: _mm_cvtsi32_si128(sec_sh),
        pk: [
            _mm256_set1_epi16(k0 as i16),
            _mm256_set1_epi16(((k0 & 3) | 2) as i16),
        ],
    }
}

/// Tampondan bir grubun tap penceresi; `$o` = grubun ilk satırının pencere
/// başı (bayt). `8`: satır adımı 32 bayt, `[satır | satır+1]` (iki 16 baytlık
/// okuma). `4`: satır adımı 16 bayt, `[satır, +1 | +2, +3]` (dört 8 baytlık
/// okuma). Her okuma tek bir satır saklamasının içindedir (saklamadan okumaya
/// iletim bozulmaz). Makro: `#[target_feature]` gövdesinde satır içi kalsın
/// (ayrı işlev olarak dışarı alındığında yazmaç bellekten dönüyordu).
macro_rules! pencere16 {
    (8, $tmp:expr, $o:expr) => {{
        let w: &[u8; 48] = chunk($tmp, $o);
        _mm256_inserti128_si256::<1>(
            _mm256_castsi128_si256(load_u8x16(chunk(w, 0))),
            load_u8x16(chunk(w, 32)),
        )
    }};
    (4, $tmp:expr, $o:expr) => {{
        let w: &[u8; 56] = chunk($tmp, $o);
        let a = _mm_unpacklo_epi64(
            _mm_cvtsi64_si128(le!(i64, 8, w, 0)),
            _mm_cvtsi64_si128(le!(i64, 8, w, 16)),
        );
        let b = _mm_unpacklo_epi64(
            _mm_cvtsi64_si128(le!(i64, 8, w, 32)),
            _mm_cvtsi64_si128(le!(i64, 8, w, 48)),
        );
        _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(a), b)
    }};
}

/// Bir tapın `constrain` katkısı (dav1d `src/cdef_tmpl.c:37-42`); `$mm`
/// (MINMAX) iken `$minv` / `$maxv` güncellenir. Dolgu (0x8000) işaretsiz
/// min'de en büyük, işaretli max'ta en küçük değerdir.
macro_rules! katki16 {
    ($w:tt, $tmp:expr, $o:expr, $px:expr, $thr:expr, $cnt:expr, $mm:expr, $minv:ident, $maxv:ident) => {{
        let p = pencere16!($w, $tmp, $o);
        let d = _mm256_sub_epi16(p, $px);
        let ad = _mm256_abs_epi16(d);
        let c = _mm256_min_epu16(ad, _mm256_subs_epu16($thr, _mm256_srl_epi16(ad, $cnt)));
        if $mm {
            $minv = _mm256_min_epu16(p, $minv);
            $maxv = _mm256_max_epi16(p, $maxv);
        }
        _mm256_sign_epi16(c, d)
    }};
}

/// Bir satır grubunun süzgeç sonucu (`8`: 2 satır, `4`: 4 satır; `$adim`
/// satır adımı bayt). `$taban` = grubun tap satırı 0'ının (çıktı satırı − 2)
/// tampon konumu; `$ofs[i]` = tap `i`'nin satır ve sütun kayması (bayt); `$pri` / `$sec`:
/// birincil / ikincil taplar süzülür mü.
///
/// Piksel 16 bittir; `i16` aritmetiği yeterlidir: `|constrain| ≤ eşik`
/// (12 bit'te birincil ≤ 240, ikincil ≤ 64), `|sum| ≤ 12·240 + 12·64 = 3 648`.
macro_rules! grup16 {
    ($w:tt, $adim:expr, $tmp:expr, $taban:expr, $ofs:expr, $k:expr, $pri:expr, $sec:expr, $mm:expr) => {{
        let (tmp, taban, ofs, k) = ($tmp, $taban, $ofs, $k);
        let px = pencere16!($w, tmp, taban + 2 * $adim + 4);
        let mut minv = px;
        let mut maxv = px;
        let mut sum = _mm256_setzero_si256();
        if $pri {
            for j in 0..2usize {
                let c = _mm256_add_epi16(
                    katki16!(
                        $w,
                        tmp,
                        taban + ofs[2 * j],
                        px,
                        k.pri_thr,
                        k.pri_cnt,
                        $mm,
                        minv,
                        maxv
                    ),
                    katki16!(
                        $w,
                        tmp,
                        taban + ofs[2 * j + 1],
                        px,
                        k.pri_thr,
                        k.pri_cnt,
                        $mm,
                        minv,
                        maxv
                    ),
                );
                sum = _mm256_add_epi16(sum, _mm256_mullo_epi16(c, k.pk[j]));
            }
        }
        if $sec {
            for j in 0..2usize {
                let b = 4 + 4 * j;
                let c = _mm256_add_epi16(
                    _mm256_add_epi16(
                        katki16!(
                            $w,
                            tmp,
                            taban + ofs[b],
                            px,
                            k.sec_thr,
                            k.sec_cnt,
                            $mm,
                            minv,
                            maxv
                        ),
                        katki16!(
                            $w,
                            tmp,
                            taban + ofs[b + 1],
                            px,
                            k.sec_thr,
                            k.sec_cnt,
                            $mm,
                            minv,
                            maxv
                        ),
                    ),
                    _mm256_add_epi16(
                        katki16!(
                            $w,
                            tmp,
                            taban + ofs[b + 2],
                            px,
                            k.sec_thr,
                            k.sec_cnt,
                            $mm,
                            minv,
                            maxv
                        ),
                        katki16!(
                            $w,
                            tmp,
                            taban + ofs[b + 3],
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
                let c = if j == 0 { _mm256_slli_epi16::<1>(c) } else { c };
                sum = _mm256_add_epi16(sum, c);
            }
        }
        // `(sum - (sum < 0) + 8) >> 4` (dav1d `src/cdef_tmpl.c:165,184,210`):
        // `sum + (sum >> 15)` sonra `pmulhrsw(·, 2048)` = `(· + 8) >> 4`.
        let r = _mm256_add_epi16(sum, _mm256_srai_epi16::<15>(sum));
        let r = _mm256_add_epi16(_mm256_mulhrs_epi16(r, _mm256_set1_epi16(2048)), px);
        if $mm {
            // dav1d `src/cdef_tmpl.c:165` — `iclip(v, min, max)`
            _mm256_min_epi16(_mm256_max_epi16(r, minv), maxv)
        } else {
            r
        }
    }};
}

/// 16 bpc 8×8 gövde. Tampon: 12 satır × 32 bayt; satır `r` = kaynak satırı
/// `r − 2`, sütun `−2 ..= 9` (bayt `0 .. 24`). Her satır tek 32 baytlık
/// saklamayla yazılır; eksik kenar [`DOLGU16`] ile doldurulur.
#[target_feature(enable = "avx2")]
fn filter16_w8<const MINMAX: bool>(
    dst: &mut [u8],
    stride: usize,
    left: &[u8],
    top: &[u8],
    bottom: &[u8],
    params: CdefFilterParams,
) {
    const N: usize = 12 * 32;
    let e = params.edges;
    let has_top = e.contains(CdefEdgeFlags::HAVE_TOP);
    let has_bottom = e.contains(CdefEdgeFlags::HAVE_BOTTOM);
    let has_left = e.contains(CdefEdgeFlags::HAVE_LEFT);
    let has_right = e.contains(CdefEdgeFlags::HAVE_RIGHT);
    let dolgu = _mm256_set1_epi16(DOLGU16);
    let mut tmp = [0u8; N];
    // Kenar satırı (`top`/`bottom`, indeks 0 = sütun −2): sütun −2..9 (24 bayt).
    macro_rules! kenar {
        ($s:expr, $o:expr) => {{
            let mut v = _mm256_inserti128_si256::<1>(
                _mm256_castsi128_si256(load_u8x16(chunk($s, $o))),
                _mm_cvtsi64_si128(le!(i64, 8, $s, $o + 16)),
            );
            if !has_left {
                v = _mm256_blend_epi32::<0b0000_0001>(v, dolgu);
            }
            if !has_right {
                v = _mm256_blend_epi32::<0b0010_0000>(v, dolgu);
            }
            v
        }};
    }
    for r in 0..2 {
        let v = if has_top {
            kenar!(top, r * stride)
        } else {
            dolgu
        };
        store_u8x32(chunk_mut(&mut tmp, r * 32), v);
    }
    for r in 0..8 {
        // Blok satırı: sütun −2, −1 `left`'ten, 0..9 `dst`'den (`o + 20 ≤
        // 7·stride + 2(w+2)`).
        let o = r * stride;
        let l = if has_left {
            le!(i32, 4, left, 4 * r)
        } else {
            DOLGU16_2
        };
        let lo = _mm_blend_epi32::<0b0001>(
            _mm_slli_si128::<4>(load_u8x16(chunk(dst, o))),
            _mm_cvtsi32_si128(l),
        );
        let mut v = _mm256_inserti128_si256::<1>(
            _mm256_castsi128_si256(lo),
            _mm_cvtsi64_si128(le!(i64, 8, dst, o + 12)),
        );
        if !has_right {
            v = _mm256_blend_epi32::<0b0010_0000>(v, dolgu);
        }
        store_u8x32(chunk_mut(&mut tmp, (r + 2) * 32), v);
    }
    for r in 0..2 {
        let v = if has_bottom {
            kenar!(bottom, r * stride)
        } else {
            dolgu
        };
        store_u8x32(chunk_mut(&mut tmp, (r + 10) * 32), v);
    }

    let k = kat16_kur(params);
    let ofs = &OFS16_W8[usize::from(params.dir) & 7];
    let mut y = 0usize;
    while y < 8 {
        let r = grup16!(
            8,
            32,
            &tmp,
            y * 32,
            ofs,
            &k,
            MINMAX || k.pri,
            MINMAX || k.sec,
            MINMAX
        );
        store_u8x16(chunk_mut(dst, y * stride), _mm256_castsi256_si128(r));
        store_u8x16(
            chunk_mut(dst, (y + 1) * stride),
            _mm256_extracti128_si256::<1>(r),
        );
        y += 2;
    }
}

/// 16 bpc 4×`H` gövde (`H` 4 ya da 8). Tampon: `H + 4` satır × 16 bayt
/// (en çok 12); satır `r` = kaynak satırı `r − 2`, sütun `−2 ..= 5`. Her satır
/// tek 16 baytlık saklamayla yazılır; eksik kenar [`DOLGU16`] ile doldurulur.
#[target_feature(enable = "avx2")]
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
    let dolgu = _mm_set1_epi16(DOLGU16);
    let mut tmp = [0u8; N];
    // Kenar satırı: sütun −2..5 (16 bayt).
    macro_rules! kenar {
        ($s:expr, $o:expr) => {{
            let mut v = load_u8x16(chunk($s, $o));
            if !has_left {
                v = _mm_blend_epi32::<0b0001>(v, dolgu);
            }
            if !has_right {
                v = _mm_blend_epi32::<0b1000>(v, dolgu);
            }
            v
        }};
    }
    for r in 0..2 {
        let v = if has_top {
            kenar!(top, r * stride)
        } else {
            dolgu
        };
        store_u8x16(chunk_mut(&mut tmp, r * 16), v);
    }
    for r in 0..H {
        // Blok satırı: sütun −2, −1 `left`'ten, 0..5 `dst`'den (`o + 12 ≤
        // (h−1)·stride + 2(w+2)`).
        let o = r * stride;
        let l = if has_left {
            le!(u32, 4, left, 4 * r)
        } else {
            DOLGU16_2 as u32
        };
        let q0 = (u64::from(le!(u32, 4, dst, o)) << 32) | u64::from(l);
        let q1 = le!(u64, 8, dst, o + 4);
        let mut v = _mm_set_epi64x(q1 as i64, q0 as i64);
        if !has_right {
            v = _mm_blend_epi32::<0b1000>(v, dolgu);
        }
        store_u8x16(chunk_mut(&mut tmp, (r + 2) * 16), v);
    }
    for r in 0..2 {
        let v = if has_bottom {
            kenar!(bottom, r * stride)
        } else {
            dolgu
        };
        store_u8x16(chunk_mut(&mut tmp, (r + H + 2) * 16), v);
    }

    let k = kat16_kur(params);
    let ofs = &OFS16_W4[usize::from(params.dir) & 7];
    let mut y = 0usize;
    while y < H {
        let r = grup16!(
            4,
            16,
            &tmp,
            y * 16,
            ofs,
            &k,
            MINMAX || k.pri,
            MINMAX || k.sec,
            MINMAX
        );
        let (lo, hi) = (_mm256_castsi256_si128(r), _mm256_extracti128_si256::<1>(r));
        store_u8x8(chunk_mut(dst, y * stride), lo);
        store_u8x8(chunk_mut(dst, (y + 1) * stride), _mm_unpackhi_epi64(lo, lo));
        store_u8x8(chunk_mut(dst, (y + 2) * stride), hi);
        store_u8x8(chunk_mut(dst, (y + 3) * stride), _mm_unpackhi_epi64(hi, hi));
        y += 4;
    }
}

/// Tam kenarlı 16 bpc blok (`W = 8`: 8×8, `W = 4`: 4×4). `dst`, `top` ve `bottom` sütun −2'den
/// başlar; `left` bloğun solundaki iki sütunun süzme öncesi yedeğidir. [`filter16_w8`] /
/// [`filter16_w4`] ile aynı tampon ve çekirdek; kenar dolgusu ve çalışma anı güç dalları yoktur.
#[inline]
#[target_feature(enable = "avx2")]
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
    if W == 8 {
        // Satır: sütun −2 ..= 9 (24 bayt).
        macro_rules! satir {
            ($s:expr, $o:expr) => {
                _mm256_inserti128_si256::<1>(
                    _mm256_castsi128_si256(load_u8x16(chunk($s, $o))),
                    _mm_cvtsi64_si128(le!(i64, 8, $s, $o + 16)),
                )
            };
        }
        macro_rules! blok {
            ($r:expr) => {
                _mm256_blend_epi32::<0b0000_0001>(
                    satir!(dst, $r * stride),
                    _mm256_castsi128_si256(_mm_cvtsi32_si128(le!(i32, 4, left, 4 * $r))),
                )
            };
        }
        // Satırlar doğrudan yerinde kurulur (tampon önceden sıfırlanmaz).
        let tmp: [__m256i; 12] = [
            satir!(top, 0),
            satir!(top, stride),
            blok!(0),
            blok!(1),
            blok!(2),
            blok!(3),
            blok!(4),
            blok!(5),
            blok!(6),
            blok!(7),
            satir!(bottom, 0),
            satir!(bottom, stride),
        ];
        let tmp: &[u8] = bytemuck::bytes_of(&tmp);
        let ofs = &OFS16_W8[dir & 7];
        for y in (0..8).step_by(2) {
            let r = grup16!(8, 32, tmp, y * 32, ofs, k, PRI, SEC, PRI && SEC);
            store_u8x16(chunk_mut(dst, y * stride + 4), _mm256_castsi256_si128(r));
            store_u8x16(
                chunk_mut(dst, (y + 1) * stride + 4),
                _mm256_extracti128_si256::<1>(r),
            );
        }
    } else {
        // Satır: sütun −2 ..= 5 (16 bayt).
        macro_rules! blok {
            ($r:expr) => {
                _mm_insert_epi32::<0>(
                    load_u8x16(chunk(dst, $r * stride)),
                    le!(i32, 4, left, 4 * $r),
                )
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
        let ofs = &OFS16_W4[dir & 7];
        let r = grup16!(4, 16, tmp, 0, ofs, k, PRI, SEC, PRI && SEC);
        let (lo, hi) = (_mm256_castsi256_si128(r), _mm256_extracti128_si256::<1>(r));
        store_u8x8(chunk_mut(dst, 4), lo);
        store_u8x8(chunk_mut(dst, stride + 4), _mm_unpackhi_epi64(lo, lo));
        store_u8x8(chunk_mut(dst, 2 * stride + 4), hi);
        store_u8x8(chunk_mut(dst, 3 * stride + 4), _mm_unpackhi_epi64(hi, hi));
    }
}

/// [`suz16_tam`]'ın güce göre seçimi (ikisi de sıfırsa süzgeç etkisizdir).
#[inline]
#[target_feature(enable = "avx2")]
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

/// İki piksellik (4 bayt) sütun yedeği, `H` satır: `src[o + r·stride ..][..4]` → `dst[4r ..][..4]`.
#[inline(always)]
pub(super) fn yedek4<const H: usize>(dst: &mut [u8; 32], src: &[u8], o: usize, stride: usize) {
    for r in 0..H {
        *chunk_mut::<u8, 4>(dst, 4 * r) = *chunk::<u8, 4>(src, o + r * stride);
    }
}

/// 16 bpc süper blok döngüsü gövdesi; AVX2 ve SSSE3 modüllerinde açılır. Modülün `kat16_kur` ve
/// `suz16::<W>` işlevlerini kullanır (akış iki düzeyde aynıdır, çekirdek düzeye özeldir).
macro_rules! sb16_govdesi {
    ($tf:literal) => {
        /// [`sb`]'nin 10 / 12 bpc gövdesi: [`sb8_govde`]'nin 16 bpc eşi. Süzülen her 8×8'de luma ve iki kroma 4×4
        /// doğrudan tam kenarlı çekirdeğe gider. Kroma sabitleri SB başına, luma sabitleri birincil güç
        /// değiştikçe kurulur.
        #[allow(clippy::too_many_arguments)]
        #[inline(never)]
        #[target_feature(enable = $tf)]
        pub(super) fn sb16_govde(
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
            let (ys, uvs) = (p.ys, p.uvs);
            let chroma = p.chroma;
            let mut bit = durum.bit & 1;
            let mut prev = durum.prev_saved;
            let [dy, du, dv] = data;
            let ust_alt = p.have_top && p.have_bottom;
            // Üst ya da alt komşusu olmayan bantta hiçbir blok, karenin sol ve sağ kenarında bu
            // blok tam kenarlı değildir: sabitler kurulmadan genel yola bırakılır.
            if !ust_alt || bx == 0 || bx + 2 >= p.bw {
                return bx;
            }
            let y_alt = p.y_row + 8 * ys;
            let uv_alt = p.uv_row + 4 * uvs;
            // Pencereler bayt cinsinden denetlenir (piksel 2 bayt): `pencere_tamam`'ın `W` piksellik
            // sınırları `2W` baytlık blok ve 2 baytlık piksel için.
            let (yn, un, vn) = (dy.len(), du.len(), dv.len());
            let y_pencere = |x: usize| pencere_tamam16::<8>(yn, tops[0].len(), ys, x, y_alt);
            let uv_pencere = |x: usize| {
                pencere_tamam16::<4>(un, tops[1].len(), uvs, x, uv_alt)
                    && pencere_tamam16::<4>(vn, tops[2].len(), uvs, x, uv_alt)
            };
            // SB düzeyi denetim: koşullar `bx`'te tekdüzedir; ilk ve son blok yeterse blok başına
            // denetim atlanır.
            let hepsi = bx < bx_end && {
                let son = bx + ((bx_end - bx - 1) & !1);
                ust_alt
                    && bx > 0
                    && son + 2 < p.bw
                    && y_pencere(bx * 8)
                    && y_pencere(son * 8)
                    && (!chroma || (uv_pencere(bx * 4) && uv_pencere(son * 4)))
            };
            let par = |size, pri_strength, sec_strength, damping| CdefFilterParams {
                bit_depth: p.bit_depth,
                size,
                pri_strength,
                sec_strength,
                dir: 0,
                damping,
                edges: CdefEdgeFlags::ALL,
            };
            let mut y_pri = 0u8;
            let mut ky = kat16_kur(par(CdefBlockSize::W8H8, y_pri, p.y_sec, p.damping));
            let kuv = if chroma {
                kat16_kur(par(CdefBlockSize::W4H4, p.uv_pri, p.uv_sec, p.damping - 1))
            } else {
                ky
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
                let (x, xuv) = (bx * 8, bx * 4);
                if !hepsi {
                    let tam = ust_alt && bx > 0 && bx + 2 < p.bw;
                    if !(tam && (!luma || y_pencere(x)) && (!chroma || uv_pencere(xuv))) {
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
                    let off = p.y_row + x;
                    if !prev[0] {
                        yedek4::<8>(&mut lb[0], dy, off - 4, ys);
                    }
                    yedek4::<8>(&mut rb[0], dy, off + 12, ys);
                    if ypri != y_pri {
                        y_pri = ypri;
                        ky = kat16_kur(par(CdefBlockSize::W8H8, y_pri, p.y_sec, p.damping));
                    }
                    let ydir = if p.y_pri != 0 { dir & 7 } else { 0 };
                    let (ust, alt) = dy.split_at_mut(y_alt);
                    suz16::<8>(
                        &mut ust[off - 4..],
                        ys,
                        &lb[0],
                        &tops[0][x..],
                        &alt[x - 4..],
                        usize::from(ydir),
                        &ky,
                    );
                }
                if chroma {
                    let udir = if p.uv_pri != 0 { dir & 7 } else { 0 };
                    let off = p.uv_row + xuv;
                    for (k, d) in [&mut *du, &mut *dv].into_iter().enumerate() {
                        let pl = k + 1;
                        if !prev[1] {
                            yedek4::<4>(&mut lb[pl], d, off - 4, uvs);
                        }
                        yedek4::<4>(&mut rb[pl], d, off + 4, uvs);
                        let (ust, alt) = d.split_at_mut(uv_alt);
                        suz16::<4>(
                            &mut ust[off - 4..],
                            uvs,
                            &lb[pl],
                            &tops[pl][xuv..],
                            &alt[xuv - 4..],
                            usize::from(udir),
                            &kuv,
                        );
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
    };
}
pub(super) use sb16_govdesi;

sb16_govdesi!("avx2");

/// [`pencere_tamam`]'ın 16 bpc karşılığı: `x`, `stride` ve `alt` bayt; blok `W` piksel.
#[inline(always)]
pub(super) fn pencere_tamam16<const W: usize>(
    duzlem: usize,
    top: usize,
    stride: usize,
    x: usize,
    alt: usize,
) -> bool {
    let sag = x + 2 * (W + 2);
    x >= 4
        && sag <= stride
        && alt.checked_add(stride + sag).is_some_and(|v| v <= duzlem)
        && x + stride + 2 * (W + 4) <= top
}
