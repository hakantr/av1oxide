//! Bellek erişimli x86 intrinsic'lerinin dilim tabanlı sarmalayıcıları (F3b / P25).
//!
//! Rust 1.99.1'de `core::arch` intrinsic'lerinin çoğu, uygun
//! `#[target_feature]` bağlamında **güvenlidir** (target_feature 1.1). Yalnız
//! işaretçi alan yükleme/saklama intrinsic'leri `unsafe` kalır; bu modül
//! onların **tek** yeridir. Her yardımcı sabit boyutlu bir dizi referansı
//! (`&[T; N]`) alır: erişilen baytlar tür düzeyinde dizinin içindedir, sınır
//! denetimi çağıranın dilimden diziyi ayırdığı yerde ([`chunk`],
//! [`chunk_mut`]) bir kez yapılır ve aşımda panik verir (bellek dışına erişim
//! yoktur).
//!
//! 128-bit yardımcılar `#[target_feature(enable = "sse2")]`, 256-bit
//! yardımcılar `#[target_feature(enable = "avx2")]`, maskeli saklamalar (P30)
//! `#[target_feature(enable = "avx512bw,avx512vl")]` taşır (Rust 1.99.1, SSE2
//! derleme yapılandırmasında etkin olsa bile özelliğin işlevde listelenmesini
//! ister). Hepsi güvenli target_feature işlevleridir; 128-bit yardımcılar
//! SSSE3/SSE4.1 ve AVX2 gövdelerinden, 256-bit yardımcılar yalnız AVX2
//! gövdelerinden çağrılır (her ikisi SSE2'yi kapsar). P36: 512-bit yardımcılar
//! `#[target_feature(enable = "avx512f,avx512bw")]` taşır ve yalnız AVX512ICL
//! gövdelerinden çağrılır.

#![allow(unsafe_code, clippy::items_after_test_module)]

use core::arch::x86_64::_mm512_maskz_permutex2var_epi8;
use core::arch::x86_64::{
    __m128i, __m256i, __m512i, _mm_loadu_si128, _mm_mask_storeu_epi8, _mm_storel_epi64,
    _mm_storeu_si32, _mm_storeu_si128, _mm256_loadu_si256, _mm256_mask_storeu_epi8,
    _mm256_set1_epi32, _mm256_storeu_si256, _mm512_i32gather_epi64, _mm512_loadu_si512,
    _mm512_mask_loadu_epi8, _mm512_mask_loadu_epi16, _mm512_mask_storeu_epi8,
    _mm512_mask_storeu_epi16, _mm512_maskz_loadu_epi8, _mm512_storeu_si512,
};
use core::arch::x86_64::{
    __m128i as M128, _mm256_and_si256, _mm256_blend_epi16, _mm256_cvtepu8_epi16,
    _mm256_i32gather_epi32, _mm256_set1_epi16, _mm256_setzero_si256, _mm256_slli_epi32,
    _mm256_srli_epi32, _mm256_srlv_epi32, _mm256_unpackhi_epi8, _mm256_unpacklo_epi8,
    _mm512_and_si512, _mm512_i32gather_epi32, _mm512_set1_epi32, _mm512_srli_epi32,
};
#[cfg(feature = "std")]
use core::arch::x86_64::{_MM_HINT_T0, _mm_prefetch};

/// `d[o..]`deki `h` satırın (adım `stride`) ilk `n` baytını L1'e önceden getirir. Yalnız ipucudur:
/// bellek içeriği değişmez, `d` dışına düşen adresler atlanır. Tek kullanan süper blok döngüsü yalnız
/// `std` ile derlenir.
#[cfg(feature = "std")]
#[inline]
pub(crate) fn satirlari_getir(d: &[u8], o: usize, stride: usize, n: usize, h: usize) {
    // SAFETY: (1) ISA: gövde yalnız SSE ister, SSE x86_64 temel özelliğidir.
    // (2) sınır: gövde belleğe erişmez (`prefetcht0` ipucudur); adresler ayrıca `d` içinden alınır.
    // (3) hizalama/takma ad: hizalama koşulu yoktur, `d` paylaşımlı ödünç alınmıştır.
    unsafe { satirlari_getir_sse(d, o, stride, n, h) }
}

#[cfg(feature = "std")]
#[target_feature(enable = "sse")]
fn satirlari_getir_sse(d: &[u8], o: usize, stride: usize, n: usize, h: usize) {
    for r in 0..h {
        let Some(s) = d.get(o + r * stride..) else {
            return;
        };
        for c in s[..n.min(s.len())].chunks(64) {
            _mm_prefetch::<{ _MM_HINT_T0 }>(c.as_ptr().cast());
        }
    }
}

/// `s[at .. at + N]`'i sabit boyutlu diziye ayırır; aşımda panik.
#[inline(always)]
#[must_use]
pub fn chunk<T, const N: usize>(s: &[T], at: usize) -> &[T; N] {
    s[at..]
        .first_chunk::<N>()
        .expect("SIMD yüklemesi dilim sınırını aşıyor")
}

/// `s[at .. at + N]`'i değiştirilebilir sabit boyutlu diziye ayırır; aşımda panik.
#[inline(always)]
#[must_use]
pub fn chunk_mut<T, const N: usize>(s: &mut [T], at: usize) -> &mut [T; N] {
    s[at..]
        .first_chunk_mut::<N>()
        .expect("SIMD saklaması dilim sınırını aşıyor")
}

/// `R` satırlık, satır başına en az `W` bayt erişilebilir pencere: sınır
/// denetimi kurulurken **bir kez** yapılır, satır erişimleri denetimsizdir
/// (SIMD çekirdeklerinin satır başına tekrarlanan dilim denetimlerini
/// kaldırır). `satir::<N>(y)` için `y < R` ve `N <= W` derleme zamanında
/// sabit katlanır; aşım panik verir.
#[derive(Clone, Copy)]
pub struct Satirlar<'a, const R: usize, const W: usize> {
    s: &'a [u8],
    stride: usize,
}

impl<'a, const R: usize, const W: usize> Satirlar<'a, R, W> {
    /// `s[o..]` üzerinde `stride` adımlı pencere; `R` satırın her biri `W`
    /// bayta kadar okunabiliyorsa `Some`.
    #[inline(always)]
    #[must_use]
    pub fn yeni(s: &'a [u8], o: usize, stride: usize) -> Option<Self> {
        const { assert!(R > 0 && W > 0) };
        let son = stride.checked_mul(R - 1)?.checked_add(W)?;
        let s = s.get(o..)?;
        (s.len() >= son).then_some(Self { s, stride })
    }

    /// Satır `y`'nin ilk `N` baytı.
    #[inline(always)]
    #[must_use]
    pub fn satir<const N: usize>(&self, y: usize) -> &'a [u8; N] {
        const { assert!(N <= W) };
        assert!(y < R, "Satirlar: satır aralık dışı");
        // SAFETY: (1) ISA: işaretçi aritmetiği ve okuma ek işlemci özelliği
        // gerektirmez. (2) sınır: `yeni` `(R - 1) * stride + W <= s.len()`
        // olduğunu taşmasız doğruladı; `y < R` ve `N <= W` iken `y * stride + N`
        // bu sınırın içindedir. (3) hizalama/takma ad: `[u8; N]`'nin hizası 1'dir;
        // paylaşılan referanstan salt okuma.
        unsafe { &*self.s.as_ptr().add(y * self.stride).cast::<[u8; N]>() }
    }
}

/// [`Satirlar`]'ın yazılabilir eşi (`dst` satır saklamaları).
pub struct SatirlarMut<'a, const R: usize, const W: usize> {
    s: &'a mut [u8],
    stride: usize,
}

impl<'a, const R: usize, const W: usize> SatirlarMut<'a, R, W> {
    /// `s[o..]` üzerinde `stride` adımlı yazılabilir pencere.
    #[inline(always)]
    #[must_use]
    pub fn yeni(s: &'a mut [u8], o: usize, stride: usize) -> Option<Self> {
        const { assert!(R > 0 && W > 0) };
        let son = stride.checked_mul(R - 1)?.checked_add(W)?;
        let s = s.get_mut(o..)?;
        if s.len() >= son {
            Some(Self { s, stride })
        } else {
            None
        }
    }

    /// Satır `y`'nin ilk `N` baytı (yazma).
    #[inline(always)]
    #[must_use]
    pub fn satir_mut<const N: usize>(&mut self, y: usize) -> &mut [u8; N] {
        const { assert!(N <= W) };
        assert!(y < R, "SatirlarMut: satır aralık dışı");
        // SAFETY: (1) ISA: işaretçi aritmetiği ve yazma ek işlemci özelliği
        // gerektirmez. (2) sınır: `yeni` `(R - 1) * stride + W <= s.len()`
        // olduğunu taşmasız doğruladı; `y < R` ve `N <= W` iken `y * stride + N`
        // bu sınırın içindedir. (3) hizalama/takma ad: `[u8; N]`'nin hizası 1'dir;
        // `&mut self` tek yazarı garanti eder, dönen referans `self`'in ödüncüne
        // bağlıdır.
        unsafe { &mut *self.s.as_mut_ptr().add(y * self.stride).cast::<[u8; N]>() }
    }
}

/// `rows` satır × `w` bayt erişilebilir pencere: denetim kurulurken **bir kez** yapılır;
/// [`Pencere::imlec`] ile blok başına `W` baytlık sütun dilimi (`c + W <= w`) tek karşılaştırmayla
/// alınır ve [`Imlec`] satırları sırayla tüketir (satır başına çarpma/denetim yok).
#[derive(Clone, Copy)]
pub struct Pencere<'a> {
    p: *const u8,
    stride: usize,
    rows: usize,
    w: usize,
    _m: core::marker::PhantomData<&'a [u8]>,
}

impl<'a> Pencere<'a> {
    /// `s[o..]` üzerinde `stride` adımlı `rows` satır × `w` bayt pencere; sığmıyorsa `None`.
    #[inline(always)]
    #[must_use]
    pub fn yeni(s: &'a [u8], o: usize, stride: usize, rows: usize, w: usize) -> Option<Self> {
        let son = stride.checked_mul(rows.checked_sub(1)?)?.checked_add(w)?;
        let s = s.get(o..)?;
        (s.len() >= son).then_some(Self {
            p: s.as_ptr(),
            stride,
            rows,
            w,
            _m: core::marker::PhantomData,
        })
    }

    /// `c` bayt sütunundan başlayan `W` baytlık satır imleci; `c + W <= w` değilse panik.
    #[inline(always)]
    #[must_use]
    pub fn imlec<const W: usize>(&self, c: usize) -> Imlec<'a, W> {
        assert!(c <= self.w && W <= self.w - c, "Pencere: sütun aralık dışı");
        Imlec {
            p: self.p.wrapping_add(c),
            stride: self.stride,
            kalan: self.rows,
            _m: core::marker::PhantomData,
        }
    }
}

/// [`Pencere::imlec`] imleci: kalan satırların ilk `W` baytı; her çağrı `K` satırı tüketip ilerler.
pub struct Imlec<'a, const W: usize> {
    p: *const u8,
    stride: usize,
    kalan: usize,
    _m: core::marker::PhantomData<&'a [u8]>,
}

impl<'a, const W: usize> Imlec<'a, W> {
    /// Sıradaki `K` satırın ilk `N` baytı; imleç `K` satır ilerler. Kalan satır `K`'dan azsa panik.
    #[inline(always)]
    #[must_use]
    pub fn satirlar<const K: usize, const N: usize>(&mut self) -> [&'a [u8; N]; K] {
        const { assert!(N <= W && K > 0) };
        assert!(self.kalan >= K, "Imlec: satır kalmadı");
        let p = self.p;
        let stride = self.stride;
        self.p = p.wrapping_add(K * stride);
        self.kalan -= K;
        // SAFETY: (1) ISA: işaretçi aritmetiği ve okuma ek işlemci özelliği gerektirmez.
        // (2) sınır: `Pencere::yeni` `(rows - 1) * stride + w <= uzunluk` olduğunu taşmasız
        // doğruladı, `Pencere::imlec` `c + W <= w` olduğunu denetledi; `kalan >= K` iken
        // `K` satırın her biri `(rows - kalan + k) * stride + c + N` (`N <= W`) ile pencerenin
        // içindedir. (3) hizalama/takma ad: `[u8; N]` hizası 1'dir; paylaşılan `&'a [u8]`
        // üzerinden salt okumadır.
        core::array::from_fn(|k| unsafe { &*p.add(k * stride).cast::<[u8; N]>() })
    }
}

/// [`Pencere`]'nin yazılabilir eşi.
pub struct PencereMut<'a> {
    p: *mut u8,
    stride: usize,
    rows: usize,
    w: usize,
    _m: core::marker::PhantomData<&'a mut [u8]>,
}

impl<'a> PencereMut<'a> {
    /// `s[o..]` üzerinde `stride` adımlı `rows` satır × `w` bayt yazılabilir pencere.
    #[inline(always)]
    #[must_use]
    pub fn yeni(s: &'a mut [u8], o: usize, stride: usize, rows: usize, w: usize) -> Option<Self> {
        let son = stride.checked_mul(rows.checked_sub(1)?)?.checked_add(w)?;
        let s = s.get_mut(o..)?;
        (s.len() >= son).then_some(Self {
            p: s.as_mut_ptr(),
            stride,
            rows,
            w,
            _m: core::marker::PhantomData,
        })
    }

    /// `c` bayt sütunundan başlayan `W` baytlık yazılabilir satır imleci (`&mut self` tek yazarı
    /// garanti eder); `c + W <= w` değilse panik.
    #[inline(always)]
    #[must_use]
    pub fn imlec<const W: usize>(&mut self, c: usize) -> ImlecMut<'_, W> {
        assert!(
            c <= self.w && W <= self.w - c,
            "PencereMut: sütun aralık dışı"
        );
        ImlecMut {
            p: self.p.wrapping_add(c),
            stride: self.stride,
            kalan: self.rows,
            _m: core::marker::PhantomData,
        }
    }
}

/// [`PencereMut::imlec`] imleci.
pub struct ImlecMut<'a, const W: usize> {
    p: *mut u8,
    stride: usize,
    kalan: usize,
    _m: core::marker::PhantomData<&'a mut [u8]>,
}

impl<const W: usize> ImlecMut<'_, W> {
    /// Sıradaki `K` satırın ilk `N` baytı (yazma); imleç `K` satır ilerler. Kalan satır `K`'dan
    /// azsa ya da `stride < N` (satırlar çakışırdı) ise panik.
    #[inline(always)]
    #[must_use]
    pub fn satirlar_mut<const K: usize, const N: usize>(&mut self) -> [&mut [u8; N]; K] {
        const { assert!(N <= W && K > 0) };
        assert!(self.kalan >= K, "ImlecMut: satır kalmadı");
        assert!(self.stride >= N, "ImlecMut: satırlar çakışır");
        let p = self.p;
        let stride = self.stride;
        self.p = p.wrapping_add(K * stride);
        self.kalan -= K;
        // SAFETY: (1) ISA: işaretçi aritmetiği ve yazma ek işlemci özelliği gerektirmez.
        // (2) sınır: `PencereMut::yeni` `(rows - 1) * stride + w <= uzunluk` olduğunu taşmasız
        // doğruladı, `PencereMut::imlec` `c + W <= w` olduğunu denetledi; `kalan >= K` iken
        // `K` satırın her biri pencerenin içindedir. (3) hizalama/takma ad: `[u8; N]` hizası 1'dir;
        // `stride >= N` satırların ayrık olduğunu, `PencereMut` tek `&mut [u8]` ödünçlü ve `imlec`
        // `&mut self` aldığı için başka yazar olmadığını garanti eder; dönen referanslar `&mut self`'e
        // bağlıdır.
        core::array::from_fn(|k| unsafe { &mut *p.add(k * stride).cast::<[u8; N]>() })
    }
}

/// `rows` satır × `w` bayt erişilebilir **okunur ve yazılır** pencere (aynı `&mut [u8]`'dan):
/// denetim kurulurken bir kez yapılır; satır erişimleri yalnız `y < rows` (ve sütun) denetimi
/// taşır. Okuma `&self`, yazma `&mut self` aldığından dönen referanslar çakışamaz.
pub struct PencereRw<'a> {
    p: *mut u8,
    stride: usize,
    rows: usize,
    w: usize,
    _m: core::marker::PhantomData<&'a mut [u8]>,
}

impl<'a> PencereRw<'a> {
    /// `s` üzerinde `stride` adımlı `rows` satır × `w` bayt pencere; sığmıyorsa `None`.
    #[inline(always)]
    #[must_use]
    pub fn yeni(s: &'a mut [u8], stride: usize, rows: usize, w: usize) -> Option<Self> {
        let son = stride.checked_mul(rows.checked_sub(1)?)?.checked_add(w)?;
        (s.len() >= son).then_some(Self {
            p: s.as_mut_ptr(),
            stride,
            rows,
            w,
            _m: core::marker::PhantomData,
        })
    }

    /// Satır `y`, sütun `c`'den başlayan `N` bayt (okuma); sınır aşımı panik.
    #[inline(always)]
    #[must_use]
    pub fn oku<const N: usize>(&self, y: usize, c: usize) -> &[u8; N] {
        assert!(
            y < self.rows && c <= self.w && N <= self.w - c,
            "PencereRw: okuma aralık dışı"
        );
        // SAFETY: (1) ISA: işaretçi aritmetiği ve okuma ek işlemci özelliği gerektirmez.
        // (2) sınır: `yeni` `(rows - 1) * stride + w <= uzunluk` olduğunu taşmasız doğruladı;
        // `y < rows` ve `c + N <= w` iken `y * stride + c + N` bu sınırın içindedir.
        // (3) hizalama/takma ad: `[u8; N]` hizası 1'dir; `&self` ödüncü boyunca yazma
        // (`&mut self`) olamaz, kaynak tek `&mut [u8]` ödüncünden gelir.
        unsafe { &*self.p.add(y * self.stride + c).cast::<[u8; N]>() }
    }

    /// Satır `y`'nin sütun `c`'den başlayan `n` baytı (yazma, dilim); sınır aşımı panik.
    #[inline(always)]
    #[must_use]
    pub fn yaz_dilim(&mut self, y: usize, c: usize, n: usize) -> &mut [u8] {
        assert!(
            y < self.rows && c <= self.w && n <= self.w - c,
            "PencereRw: yazma aralık dışı"
        );
        // SAFETY: (1) ISA: işaretçi aritmetiği ve yazma ek işlemci özelliği gerektirmez.
        // (2) sınır: `yeni` `(rows - 1) * stride + w <= uzunluk` olduğunu taşmasız doğruladı;
        // `y < rows` ve `c + n <= w` iken `y * stride + c + n` bu sınırın içindedir.
        // (3) hizalama/takma ad: `u8` hizası 1'dir; `&mut self` tek yazarı garanti eder ve
        // dönen dilim `self`'in ödüncüne bağlıdır.
        unsafe { core::slice::from_raw_parts_mut(self.p.add(y * self.stride + c), n) }
    }

    /// Satır `y`'nin sütun `c`'den başlayan `N` baytı (yazma, dizi); sınır aşımı panik.
    #[inline(always)]
    #[must_use]
    pub fn yaz<const N: usize>(&mut self, y: usize, c: usize) -> &mut [u8; N] {
        assert!(
            y < self.rows && c <= self.w && N <= self.w - c,
            "PencereRw: yazma aralık dışı"
        );
        // SAFETY: (1) ISA: işaretçi aritmetiği ve yazma ek işlemci özelliği gerektirmez.
        // (2) sınır: `yeni` `(rows - 1) * stride + w <= uzunluk` olduğunu taşmasız doğruladı;
        // `y < rows` ve `c + N <= w` iken `y * stride + c + N` bu sınırın içindedir.
        // (3) hizalama/takma ad: `[u8; N]` hizası 1'dir; `&mut self` tek yazarı garanti eder ve
        // dönen referans `self`'in ödüncüne bağlıdır.
        unsafe { &mut *self.p.add(y * self.stride + c).cast::<[u8; N]>() }
    }

    /// Satır `y`'nin ilk `w` baytı (okuma, dilim); sınır aşımı panik.
    #[inline(always)]
    #[must_use]
    pub fn satir(&self, y: usize) -> &[u8] {
        assert!(y < self.rows, "PencereRw: satır aralık dışı");
        // SAFETY: (1) ISA: işaretçi aritmetiği ve okuma ek işlemci özelliği gerektirmez.
        // (2) sınır: `yeni` `(rows - 1) * stride + w <= uzunluk` olduğunu taşmasız doğruladı;
        // `y < rows` iken `y * stride + w` bu sınırın içindedir. (3) hizalama/takma ad: `u8`
        // hizası 1'dir; `&self` ödüncü boyunca yazma (`&mut self`) olamaz.
        unsafe { core::slice::from_raw_parts(self.p.add(y * self.stride), self.w) }
    }
}

/// 16 baytı hizasız yükler.
#[target_feature(enable = "sse2")]
#[inline]
#[must_use]
pub fn load_u8x16(src: &[u8; 16]) -> __m128i {
    // SAFETY: (1) ISA: `_mm_loadu_si128` SSE2'dir; işlev SSE2
    // `#[target_feature]` taşır. (2) sınır: `src` tam 16 bayttır, komut tam 16
    // bayt okur. (3) hizalama/takma ad: hizasız yüklemedir; paylaşılan
    // referanstan salt okuma.
    unsafe { _mm_loadu_si128(src.as_ptr().cast::<__m128i>()) }
}

/// 32 baytı hizasız yükler (P34: 16 bpc satırları bayt dilimindedir).
#[target_feature(enable = "avx2")]
#[inline]
#[must_use]
pub fn load_u8x32(src: &[u8; 32]) -> __m256i {
    // SAFETY: (1) ISA: `_mm256_loadu_si256` AVX'tir; işlev AVX2
    // `#[target_feature]` taşır. (2) sınır: `src` tam 32 bayttır, komut tam 32
    // bayt okur. (3) hizalama/takma ad: hizasız yüklemedir; paylaşılan
    // referanstan salt okuma.
    unsafe { _mm256_loadu_si256(src.as_ptr().cast::<__m256i>()) }
}

/// 16 baytı hizasız saklar.
#[target_feature(enable = "sse2")]
#[inline]
pub fn store_u8x16(dst: &mut [u8; 16], v: __m128i) {
    // SAFETY: (1) ISA: `_mm_storeu_si128` SSE2'dir; işlev SSE2
    // `#[target_feature]` taşır. (2) sınır: `dst` tam 16 bayttır, komut tam 16
    // bayt yazar. (3) hizalama/takma ad: hizasız saklamadır; `&mut` tek erişim
    // yoludur.
    unsafe { _mm_storeu_si128(dst.as_mut_ptr().cast::<__m128i>(), v) }
}

/// `v`'nin ilk `n ≤ 16` baytını `dst[at..at + n]`'e yazar: 16 ise tek saklama, değilse
/// 8/4/2/1 baytlık saklamalar ve sabit kaydırmalar (yığın tamponu ve değişken boylu kopya yok;
/// `n`'den sonraki baytlara dokunulmaz).
#[target_feature(enable = "sse2")]
#[inline]
pub fn store_u8_kismi(dst: &mut [u8], at: usize, v: __m128i, n: usize) {
    debug_assert!(n <= 16);
    if n >= 16 {
        store_u8x16(chunk_mut::<u8, 16>(dst, at), v);
        return;
    }
    let (mut at, mut v) = (at, v);
    if n & 8 != 0 {
        store_u8x8(chunk_mut::<u8, 8>(dst, at), v);
        v = core::arch::x86_64::_mm_srli_si128::<8>(v);
        at += 8;
    }
    if n & 4 != 0 {
        store_u8x4(chunk_mut::<u8, 4>(dst, at), v);
        v = core::arch::x86_64::_mm_srli_si128::<4>(v);
        at += 4;
    }
    let x = core::arch::x86_64::_mm_cvtsi128_si32(v) as u32;
    if n & 2 != 0 {
        dst[at..at + 2].copy_from_slice(&(x as u16).to_le_bytes());
        at += 2;
        if n & 1 != 0 {
            dst[at] = (x >> 16) as u8;
        }
    } else if n & 1 != 0 {
        dst[at] = x as u8;
    }
}

/// Alt 64 bit lane'i 8 bayt olarak saklar (`movq`).
#[target_feature(enable = "sse2")]
#[inline]
pub fn store_u8x8(dst: &mut [u8; 8], v: __m128i) {
    // SAFETY: (1) ISA: `_mm_storel_epi64` SSE2'dir; işlev SSE2
    // `#[target_feature]` taşır. (2) sınır: `dst` tam 8 bayttır, komut yalnız
    // alt 8 baytı yazar. (3) hizalama/takma ad: hizasız saklamadır; `&mut` tek
    // erişim yoludur.
    unsafe { _mm_storel_epi64(dst.as_mut_ptr().cast::<__m128i>(), v) }
}

/// Alt 32 bit lane'i 4 bayt olarak saklar.
#[target_feature(enable = "sse2")]
#[inline]
pub fn store_u8x4(dst: &mut [u8; 4], v: __m128i) {
    // SAFETY: (1) ISA: `_mm_storeu_si32` SSE2'dir; işlev SSE2
    // `#[target_feature]` taşır. (2) sınır: `dst` tam 4 bayttır, komut yalnız 4
    // bayt yazar. (3) hizalama/takma ad: hizasız saklamadır; `&mut` tek erişim
    // yoludur.
    unsafe { _mm_storeu_si32(dst.as_mut_ptr(), v) }
}

/// P30 — AVX-512 maskeli 8 bit saklama: `v`'nin `k` maskesindeki baytları
/// `dst`'ye yazar. `k`'nın yalnız `N`'den küçük bitleri kullanılır; yazılan
/// her bayt dizinin içindedir (fazladan açılan bir lane bile `dst` dışına
/// yazamaz, yalnız bloğun komşu sütununu değiştirir — sentinel testi bunu
/// yakalar).
#[target_feature(enable = "avx512bw,avx512vl")]
#[inline]
pub fn store_u8_k<const N: usize>(dst: &mut [u8; N], v: __m128i, k: u16) {
    const { assert!(N >= 1 && N <= 16, "maskeli 8 bit saklama en çok 16 bayt") };
    let k = k & ((1u32 << N) - 1) as u16;
    // SAFETY: (1) ISA: `_mm_mask_storeu_epi8` AVX512BW + VL'dir; işlev bu
    // özellikleri `#[target_feature]` ile taşır. (2) sınır: maske yalnız
    // `i < N` baytlarını seçer ve `dst` tam `N` bayttır; maskesiz bayta
    // yazılmaz. (3) hizalama/takma ad: hizasız maskeli saklamadır; `&mut` tek
    // erişim yoludur.
    unsafe { _mm_mask_storeu_epi8(dst.as_mut_ptr().cast::<i8>(), k, v) }
}

/// 16 i16'yı hizasız yükler.
#[target_feature(enable = "avx2")]
#[inline]
#[must_use]
pub fn load_i16x16(src: &[i16; 16]) -> __m256i {
    // SAFETY: (1) ISA: işlev `#[target_feature(enable = "avx2")]` taşır ve
    // yalnız AVX2 bağlamından çağrılabilir (güvenli target_feature işlevi).
    // (2) sınır: `src` tam 32 bayttır, komut tam 32 bayt okur.
    // (3) hizalama/takma ad: hizasız yüklemedir; paylaşılan referanstan salt
    // okuma.
    unsafe { _mm256_loadu_si256(src.as_ptr().cast::<__m256i>()) }
}

/// 16 i16'yı hizasız saklar.
#[target_feature(enable = "avx2")]
#[inline]
pub fn store_i16x16(dst: &mut [i16; 16], v: __m256i) {
    // SAFETY: (1) ISA: işlev `#[target_feature(enable = "avx2")]` taşır ve
    // yalnız AVX2 bağlamından çağrılabilir. (2) sınır: `dst` tam 32 bayttır,
    // komut tam 32 bayt yazar. (3) hizalama/takma ad: hizasız saklamadır;
    // `&mut` tek erişim yoludur.
    unsafe { _mm256_storeu_si256(dst.as_mut_ptr().cast::<__m256i>(), v) }
}

/// 32 baytı hizasız saklar (P32, MC `put` `w ≥ 32` yatay yolu).
#[target_feature(enable = "avx2")]
#[inline]
pub fn store_u8x32(dst: &mut [u8; 32], v: __m256i) {
    // SAFETY: (1) ISA: işlev `#[target_feature(enable = "avx2")]` taşır ve
    // yalnız AVX2 bağlamından çağrılabilir. (2) sınır: `dst` tam 32 bayttır,
    // komut tam 32 bayt yazar. (3) hizalama/takma ad: hizasız saklamadır;
    // `&mut` tek erişim yoludur.
    unsafe { _mm256_storeu_si256(dst.as_mut_ptr().cast::<__m256i>(), v) }
}

/// 8 i16'yı hizasız saklar (P32, MC `prep` çıkışı).
#[target_feature(enable = "sse2")]
#[inline]
pub fn store_i16x8(dst: &mut [i16; 8], v: __m128i) {
    // SAFETY: (1) ISA: `_mm_storeu_si128` SSE2'dir; işlev SSE2
    // `#[target_feature]` taşır. (2) sınır: `dst` tam 16 bayttır, komut tam 16
    // bayt yazar. (3) hizalama/takma ad: hizasız saklamadır; `&mut` tek erişim
    // yoludur.
    unsafe { _mm_storeu_si128(dst.as_mut_ptr().cast::<__m128i>(), v) }
}

/// 8 i32'yi hizasız saklar.
#[target_feature(enable = "avx2")]
#[inline]
pub fn store_i32x8(dst: &mut [i32; 8], v: __m256i) {
    // SAFETY: (1) ISA: işlev `#[target_feature(enable = "avx2")]` taşır ve
    // yalnız AVX2 bağlamından çağrılabilir. (2) sınır: `dst` tam 32 bayttır,
    // komut tam 32 bayt yazar. (3) hizalama/takma ad: hizasız saklamadır;
    // `&mut` tek erişim yoludur.
    unsafe { _mm256_storeu_si256(dst.as_mut_ptr().cast::<__m256i>(), v) }
}

/// 8 i16'yı hizasız yükler (P35, SSSE3 MC bileşik girdileri).
#[target_feature(enable = "sse2")]
#[inline]
#[must_use]
pub fn load_i16x8(src: &[i16; 8]) -> __m128i {
    // SAFETY: (1) ISA: `_mm_loadu_si128` SSE2'dir; işlev SSE2
    // `#[target_feature]` taşır. (2) sınır: `src` tam 16 bayttır, komut tam 16
    // bayt okur. (3) hizalama/takma ad: hizasız yüklemedir; paylaşılan
    // referanstan salt okuma.
    unsafe { _mm_loadu_si128(src.as_ptr().cast::<__m128i>()) }
}

/// P36: 64 baytı hizasız yükler.
#[target_feature(enable = "avx512f,avx512bw")]
#[inline]
#[must_use]
pub fn load_u8x64(src: &[u8; 64]) -> __m512i {
    // SAFETY: (1) ISA: `_mm512_loadu_si512` AVX-512F'dir; işlev bu özelliği
    // `#[target_feature]` ile taşır. (2) sınır: `src` tam 64 bayttır, komut tam
    // 64 bayt okur. (3) hizalama/takma ad: hizasız yüklemedir; paylaşılan
    // referanstan salt okuma.
    unsafe { _mm512_loadu_si512(src.as_ptr().cast::<__m512i>()) }
}

/// P36: 64 baytı hizasız saklar.
#[target_feature(enable = "avx512f,avx512bw")]
#[inline]
pub fn store_u8x64(dst: &mut [u8; 64], v: __m512i) {
    // SAFETY: (1) ISA: `_mm512_storeu_si512` AVX-512F'dir; işlev bu özelliği
    // taşır. (2) sınır: `dst` tam 64 bayttır, komut tam 64 bayt yazar. (3)
    // hizalama/takma ad: hizasız saklamadır; `&mut` tek erişim yoludur.
    unsafe { _mm512_storeu_si512(dst.as_mut_ptr().cast::<__m512i>(), v) }
}

/// P36: 32 i16'yı hizasız yükler.
#[target_feature(enable = "avx512f,avx512bw")]
#[inline]
#[must_use]
pub fn load_i16x32(src: &[i16; 32]) -> __m512i {
    // SAFETY: (1) ISA: `_mm512_loadu_si512` AVX-512F'dir; işlev bu özelliği
    // taşır. (2) sınır: `src` tam 32 öğe = 64 bayttır, komut tam 64 bayt okur.
    // (3) hizalama/takma ad: hizasız yüklemedir; paylaşılan referanstan salt
    // okuma.
    unsafe { _mm512_loadu_si512(src.as_ptr().cast::<__m512i>()) }
}

/// P36: 32 i16'yı hizasız saklar.
#[target_feature(enable = "avx512f,avx512bw")]
#[inline]
pub fn store_i16x32(dst: &mut [i16; 32], v: __m512i) {
    // SAFETY: (1) ISA: `_mm512_storeu_si512` AVX-512F'dir; işlev bu özelliği
    // taşır. (2) sınır: `dst` tam 32 öğe = 64 bayttır, komut tam 64 bayt yazar.
    // (3) hizalama/takma ad: hizasız saklamadır; `&mut` tek erişim yoludur.
    unsafe { _mm512_storeu_si512(dst.as_mut_ptr().cast::<__m512i>(), v) }
}

/// P36: dizinin ilk `N` baytını (`N ≤ 64`) 64 baytlık yazmacın alt baytlarına
/// yükler, üst baytlar sıfır (`vmovdqu8` sıfırlayan maske). Okuma yalnız dizinin
/// içindedir (maskeli lane'ler belleğe dokunmaz).
#[target_feature(enable = "avx512f,avx512bw")]
#[inline]
#[must_use]
pub fn load_u8_kz<const N: usize>(src: &[u8; N]) -> __m512i {
    const { assert!(N >= 1 && N <= 64, "maskeli yükleme en çok 64 bayt") };
    let k = if N == 64 { u64::MAX } else { (1u64 << N) - 1 };
    // SAFETY: (1) ISA: `_mm512_maskz_loadu_epi8` AVX-512BW'dir; işlev bu
    // özelliği taşır. (2) sınır: maske yalnız `i < N` baytlarını seçer ve `src`
    // tam `N` bayttır; maskesiz lane'ler okunmaz (hata bastırmalı yükleme). (3)
    // hizalama/takma ad: hizasız yüklemedir; paylaşılan referanstan salt okuma.
    unsafe { _mm512_maskz_loadu_epi8(k, src.as_ptr().cast::<i8>()) }
}

/// P36: dilimin ilk `n` baytını (`n ≤ 64`, çalışma zamanı uzunluğu) 64
/// baytlık yazmacın alt baytlarına yükler, üst baytlar sıfır. `n > 64` ya da
/// `n > src.len()` panik; maskeli lane'ler belleğe dokunmaz.
#[target_feature(enable = "avx512f,avx512bw")]
#[inline]
#[must_use]
pub fn load_u8_kn(src: &[u8], n: usize) -> __m512i {
    assert!(n <= 64 && n <= src.len(), "maskeli yükleme dilim dışında");
    let k = if n == 64 { u64::MAX } else { (1u64 << n) - 1 };
    // SAFETY: (1) ISA: `_mm512_maskz_loadu_epi8` AVX-512BW'dir; işlev bu
    // özelliği taşır. (2) sınır: maske yalnız `i < n` baytlarını seçer ve
    // `n ≤ src.len()` (yukarıdaki denetim); maskesiz lane'ler okunmaz (hata
    // bastırmalı yükleme, `n = 0`'da hiçbir bayt). (3) hizalama/takma ad:
    // hizasız yüklemedir; paylaşılan referanstan salt okuma.
    unsafe { _mm512_maskz_loadu_epi8(k, src.as_ptr().cast::<i8>()) }
}

/// `src[off ..]` diliminin ilk `min(64, src.len() − off)` baytını yükler; dilim
/// dışında kalan baytlar `dolgu`dan gelir (maskeli lane'ler belleğe dokunmaz).
/// `off > src.len()` ise tamamı `dolgu`dur. Panik yok.
#[target_feature(enable = "avx512f,avx512bw")]
#[inline]
#[must_use]
pub fn load_u8x64_fill(src: &[u8], off: usize, dolgu: __m512i) -> __m512i {
    let off = off.min(src.len());
    let n = (src.len() - off).min(64);
    let k = if n == 64 { u64::MAX } else { (1u64 << n) - 1 };
    // SAFETY: (1) ISA: `_mm512_mask_loadu_epi8` AVX512BW'dir; işlev bu özelliği
    // taşır. (2) sınır: `off ≤ src.len()` ve maske yalnız `i < n ≤ src.len() − off`
    // baytlarını seçer (yukarıdaki hesap); maskesiz lane'ler okunmaz (hata
    // bastırmalı yükleme). (3) hizalama/takma ad: hizasız maskeli yüklemedir;
    // paylaşılan referanstan salt okuma.
    unsafe { _mm512_mask_loadu_epi8(dolgu, k, src.as_ptr().add(off).cast::<i8>()) }
}

/// `src[off ..]` bayt diliminden en çok 32 little-endian `u16`'yı yükler
/// (`off` bayt ofsetidir); dilim dışında kalan sözcükler `dolgu`dan gelir
/// (maskeli lane'ler belleğe dokunmaz). `off ≥ src.len()` ise tamamı `dolgu`dur.
#[target_feature(enable = "avx512f,avx512bw")]
#[inline]
#[must_use]
pub fn load_u16x32_fill(src: &[u8], off: usize, dolgu: __m512i) -> __m512i {
    let off = off.min(src.len());
    let n = ((src.len() - off) / 2).min(32);
    let k = if n == 32 { u32::MAX } else { (1u32 << n) - 1 };
    // SAFETY: (1) ISA: `_mm512_mask_loadu_epi16` AVX512BW'dir; işlev bu özelliği
    // taşır. (2) sınır: `off ≤ src.len()` ve maske yalnız `i < n` sözcüklerini
    // seçer; `off + 2n ≤ src.len()` (yukarıdaki hesap); maskesiz lane'ler okunmaz.
    // (3) hizalama/takma ad: hizasız maskeli yüklemedir; paylaşılan referanstan
    // salt okuma.
    unsafe { _mm512_mask_loadu_epi16(dolgu, k, src.as_ptr().add(off).cast::<i16>()) }
}

/// P36: `v`'nin ilk `n` baytını (`n ≤ 16`, çalışma zamanı uzunluğu) `dst`'nin
/// başına yazar (maskeli saklama); `dst`'nin öbür baytları değişmez. `n > 16`
/// ya da `n > dst.len()` panik.
#[target_feature(enable = "avx512bw,avx512vl")]
#[inline]
pub fn store_u8_kn(dst: &mut [u8], v: __m128i, n: usize) {
    assert!(n <= 16 && n <= dst.len(), "maskeli saklama dilim dışında");
    let k = ((1u32 << n) - 1) as u16;
    // SAFETY: (1) ISA: `_mm_mask_storeu_epi8` AVX512BW + VL'dir; işlev bu
    // özellikleri taşır. (2) sınır: maske yalnız `i < n ≤ dst.len()` baytlarını
    // seçer (yukarıdaki denetim); maskesiz bayta yazılmaz. (3) hizalama/takma
    // ad: hizasız maskeli saklamadır; `&mut` tek erişim yoludur.
    unsafe { _mm_mask_storeu_epi8(dst.as_mut_ptr().cast::<i8>(), k, v) }
}

/// [`store_u8_kn`]'nin 64 baytlık (`zmm`) karşılığı (`n ≤ 64`): tek maskeli saklama.
#[target_feature(enable = "avx512f,avx512bw")]
#[inline]
pub fn store_u8x64_kn(dst: &mut [u8], v: __m512i, n: usize) {
    assert!(n <= 64 && n <= dst.len(), "maskeli saklama dilim dışında");
    let k = if n == 64 { u64::MAX } else { (1u64 << n) - 1 };
    // SAFETY: (1) ISA: `_mm512_mask_storeu_epi8` AVX512BW'dir; işlev bu
    // özelliği taşır. (2) sınır: maske yalnız `i < n ≤ dst.len()` baytlarını
    // seçer (yukarıdaki denetim); maskesiz bayta yazılmaz. (3) hizalama/takma
    // ad: hizasız maskeli saklamadır; `&mut` tek erişim yoludur.
    unsafe { _mm512_mask_storeu_epi8(dst.as_mut_ptr().cast::<i8>(), k, v) }
}

/// P36: [`store_u8_kn`]'nin 32 baytlık (`ymm`) karşılığı (`n ≤ 32`).
#[target_feature(enable = "avx512bw,avx512vl")]
#[inline]
pub fn store_u8x32_kn(dst: &mut [u8], v: __m256i, n: usize) {
    assert!(n <= 32 && n <= dst.len(), "maskeli saklama dilim dışında");
    let k = if n == 32 { u32::MAX } else { (1u32 << n) - 1 };
    // SAFETY: (1) ISA: `_mm256_mask_storeu_epi8` AVX512BW + VL'dir; işlev bu
    // özellikleri taşır. (2) sınır: maske yalnız `i < n ≤ dst.len()` baytlarını
    // seçer (yukarıdaki denetim); maskesiz bayta yazılmaz. (3) hizalama/takma
    // ad: hizasız maskeli saklamadır; `&mut` tek erişim yoludur.
    unsafe { _mm256_mask_storeu_epi8(dst.as_mut_ptr().cast::<i8>(), k, v) }
}

/// `v`'nin ilk `n` kelimesini (`n ≤ 32`) `dst`'nin başına yazar (maskeli
/// saklama); `dst`'nin öbür kelimeleri değişmez. `n > 32` ya da
/// `n > dst.len()` panik.
#[target_feature(enable = "avx512f,avx512bw")]
#[inline]
pub fn store_i16_kn(dst: &mut [i16], v: __m512i, n: usize) {
    assert!(n <= 32 && n <= dst.len(), "maskeli saklama dilim dışında");
    let k = if n == 32 { u32::MAX } else { (1u32 << n) - 1 };
    // SAFETY: (1) ISA: `_mm512_mask_storeu_epi16` AVX512BW'dir; işlev bu
    // özelliği taşır. (2) sınır: maske yalnız `i < n ≤ dst.len()` kelimelerini
    // seçer (yukarıdaki denetim); maskesiz kelimeye yazılmaz. (3) hizalama/takma
    // ad: hizasız maskeli saklamadır; `&mut` tek erişim yoludur.
    unsafe { _mm512_mask_storeu_epi16(dst.as_mut_ptr(), k, v) }
}

/// J3: 16 `i32`'yi (64 bayt) tek komutla hizasız yükler.
#[target_feature(enable = "avx512f")]
#[inline]
#[must_use]
pub fn load_i32x16_d(src: &[i32; 16]) -> __m512i {
    // SAFETY: (1) ISA: `_mm512_loadu_si512` AVX-512F'dir; işlev bu özelliği
    // taşır. (2) sınır: `src` tam 16 öğe = 64 bayttır, komut tam 64 bayt okur.
    // (3) hizalama/takma ad: hizasız yüklemedir; paylaşılan referanstan salt
    // okuma.
    unsafe { _mm512_loadu_si512(src.as_ptr().cast::<__m512i>()) }
}

/// J1: 8 `i64`'ü (64 bayt) hizasız yükler.
#[target_feature(enable = "avx512f")]
#[inline]
#[must_use]
pub fn load_i64x8(src: &[i64; 8]) -> __m512i {
    // SAFETY: (1) ISA: `_mm512_loadu_si512` AVX-512F'dir; işlev bu özelliği
    // taşır. (2) sınır: `src` tam 8 öğe = 64 bayttır, komut tam 64 bayt okur.
    // (3) hizalama/takma ad: hizasız yüklemedir; paylaşılan referanstan salt
    // okuma.
    unsafe { _mm512_loadu_si512(src.as_ptr().cast::<__m512i>()) }
}

/// J2: `tablo[idx[i] & 255]` (`i` 0…7) 8 `i64` toplama (`vpgatherdq`). Dizin
/// `& 255` ile 256 girişli tabloya sınırlanır (vektör denetimi ve panik yolu
/// yoktur); çağıran gerçek aralığı (`[0, 192]`) sözleşmeyle ayrıca güvenceler.
#[target_feature(enable = "avx512f,avx512vl")]
#[inline]
#[must_use]
pub fn gather_i64x8_256(tablo: &[i64; 256], idx: __m256i) -> __m512i {
    let i = _mm256_and_si256(idx, _mm256_set1_epi32(255));
    // SAFETY: (1) ISA: `_mm512_i32gather_epi64` AVX-512F'dir; işlev bu özelliği
    // taşır. (2) sınır: her dizin `& 255` ile `0..=255`'tir, tablo 256 girişlidir,
    // ölçek 8 `i64` boyudur; okunan her öğe `tablo`'nun içindedir. (3)
    // hizalama/takma ad: doğal hizalı `i64` dizisinden, paylaşılan referans
    // üzerinden salt okuma.
    unsafe { _mm512_i32gather_epi64::<8>(i, tablo.as_ptr()) }
}

/// P39: 8 bpc film grain ölçekleme tablosu araması — `tablo[idx[i] & 0xFF]`
/// (`i` 0…7, 32 bitlik şeritler; sonuç `0..=255`). `vpgatherdd` her şeritte
/// dizinden başlayarak 4 bayt okur; tablo bu yüzden 256 + 3 = 259 bayttır
/// (çözme hattının ölçekleme tamponu `SCALING_SIZE_MAX` bayttır). Dizinler
/// `& 0xFF` ile tablonun ilk 256 girişine sınırlanır.
pub const OLCEKLEME_TOPLAMA: usize = 259;

/// P39: [`OLCEKLEME_TOPLAMA`] baytlık tablodan 8 bayt değer (32 bitlik şeritlere).
#[target_feature(enable = "avx2")]
#[inline]
#[must_use]
pub fn gather_u8_256(tablo: &[u8; OLCEKLEME_TOPLAMA], idx: __m256i) -> __m256i {
    let m = _mm256_set1_epi32(0xFF);
    let i = _mm256_and_si256(idx, m);
    // SAFETY: (1) ISA: `_mm256_i32gather_epi32` AVX2'dir; işlev AVX2
    // `#[target_feature]` taşır. (2) sınır: her dizin `& 0xFF` ile `0..=255`'tir,
    // ölçek 1; şerit `tablo[i .. i + 4]`'ü okur, en büyük okunan bayt 258 <
    // `tablo.len()` = 259. (3) hizalama/takma ad: hizasız 32 bitlik okumalar,
    // paylaşılan referans üzerinden salt okuma.
    let g = unsafe { _mm256_i32gather_epi32::<1>(tablo.as_ptr().cast::<i32>(), i) };
    _mm256_and_si256(g, m)
}

/// `tablo[v[i]]` (16 `u16` şerit, aynı sıra); `v`'nin şeritleri `≤ 255`
/// olmalıdır (çağıranlar sıfır genişletilmiş baytlar ya da `& 0xFF` maskesi verir).
/// Çift şeritler 32 bitlik şeridin alt, tek şeritler üst yarısından iki
/// `vpgatherdd` ile okunur ve `vpblendw` ile birleşir.
#[target_feature(enable = "avx2")]
#[inline]
fn olcekleme_u16(tablo: &[u8; OLCEKLEME_TOPLAMA], v: __m256i) -> __m256i {
    let cift = _mm256_and_si256(v, _mm256_set1_epi32(0xFFFF));
    let tek = _mm256_srli_epi32::<16>(v);
    // SAFETY: (1) ISA: `_mm256_i32gather_epi32` AVX2'dir; işlev AVX2
    // `#[target_feature]` taşır. (2) sınır: dizinler `v`'nin `u16` şeritleridir
    // ve bu işlevin üç çağıranı onları sıfır genişletilmiş baytlardan ya da
    // `& 0xFF` maskesiyle kurar (`0..=255`), ölçek 1; şerit `tablo[i .. i + 4]`'ü okur, en büyük okunan
    // bayt 258 < 259. (3) hizalama/takma ad: hizasız 32 bitlik okumalar,
    // paylaşılan referans üzerinden salt okuma.
    let (gc, gt) = unsafe {
        (
            _mm256_i32gather_epi32::<1>(tablo.as_ptr().cast::<i32>(), cift),
            _mm256_i32gather_epi32::<1>(tablo.as_ptr().cast::<i32>(), tek),
        )
    };
    let w = _mm256_blend_epi16::<0xAA>(gc, _mm256_slli_epi32::<16>(gt));
    _mm256_and_si256(w, _mm256_set1_epi16(0xFF))
}

/// P39: `tablo[v[i] & 0xFF]` (16 `u16` şerit, aynı sıra); maske dizinleri tablonun
/// ilk 256 girişine sınırlar.
#[target_feature(enable = "avx2")]
#[inline]
#[must_use]
pub fn olcekleme16_u16(tablo: &[u8; OLCEKLEME_TOPLAMA], v: __m256i) -> __m256i {
    olcekleme_u16(tablo, _mm256_and_si256(v, _mm256_set1_epi16(0xFF)))
}

/// P39: 16 baytın `u16` genişlemesi ve ölçekleme değerleri — `(s, tablo[s])`
/// (16 şerit, doğal sıra; dizinler sıfır genişletilmiş baytlar, yapı gereği `≤ 255`).
#[target_feature(enable = "avx2")]
#[inline]
#[must_use]
pub fn olcekleme16(tablo: &[u8; OLCEKLEME_TOPLAMA], s: M128) -> (__m256i, __m256i) {
    let s16 = _mm256_cvtepu8_epi16(s);
    (s16, olcekleme_u16(tablo, s16))
}

/// P39: 32 baytın `u16` genişlemeleri ve ölçekleme değerleri —
/// `(lo, hi, tablo[lo], tablo[hi])`; `lo` = `punpcklbw` (baytlar 0–7, 16–23),
/// `hi` = `punpckhbw` (8–15, 24–31) şerit sırası.
#[target_feature(enable = "avx2")]
#[inline]
#[must_use]
pub fn olcekleme32(
    tablo: &[u8; OLCEKLEME_TOPLAMA],
    s: __m256i,
) -> (__m256i, __m256i, __m256i, __m256i) {
    let z = _mm256_setzero_si256();
    let (lo, hi) = (_mm256_unpacklo_epi8(s, z), _mm256_unpackhi_epi8(s, z));
    (lo, hi, olcekleme_u16(tablo, lo), olcekleme_u16(tablo, hi))
}

/// 32 `u16` dizinden (`v`, her biri `<= MASK`) 32 ölçekleme baytı: dav1d
/// `filmgrain16_avx512.asm` gibi bayt adresli (`SCALE = 1`) iki `vpgatherdd`
/// (alt/üst yarım sözcük) + tek `vpermt2b` (bayt 0 seçimi, kalan bayt sıfır).
/// Her gather dizinin ardından 3 bayt okur; bu yüzden `MASK + 4 <= N` aranır
/// (10 bpc: tablo 4096 baytlık dizi, dizinler `<= 1023`).
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
#[inline]
#[must_use]
pub fn olcekleme16_dogrudan_512<const MASK: u32, const N: usize>(
    tablo: &[u8; N],
    v: __m512i,
) -> __m512i {
    // Derleme zamanı sabiti: geçerli örneklerde katlanır, ulaşılamaz örneklerde panik kalır.
    assert!(MASK as usize + 4 <= N && (MASK + 1).is_power_of_two() && MASK < 0x1_0000);
    const KONTROL: [u8; 64] = {
        let mut k = [0u8; 64];
        let mut i = 0;
        while i < 64 {
            // Çıkış bayt 4d: gl bayt 4d; çıkış bayt 4d+2: gh bayt 4d (+64); kalanlar maske ile sıfır.
            k[i] = match i % 4 {
                0 => i as u8,
                2 => (64 + i - 2) as u8,
                _ => 0,
            };
            i += 1;
        }
        k
    };
    let m = _mm512_set1_epi32(MASK as i32);
    let alt = _mm512_and_si512(v, m);
    let ust = _mm512_and_si512(_mm512_srli_epi32::<16>(v), m);
    // SAFETY: (1) ISA: `_mm512_i32gather_epi32` AVX-512F'dir; işlev AVX-512F/BW/VL/VBMI
    // `#[target_feature]` taşır. (2) sınır: `alt` ve `ust` `& MASK` ile `0..=MASK`
    // aralığındadır, `SCALE = 1` ile `tablo[d .. d + 4]` okunur ve derleme zamanında
    // `MASK + 4 <= N` doğrulanmıştır. (3) hizalama/takma ad: hizasız 32 bitlik okumalar,
    // paylaşılan referans üzerinden salt okuma.
    let (gl, gh) = unsafe {
        (
            _mm512_i32gather_epi32::<1>(alt, tablo.as_ptr().cast::<i32>()),
            _mm512_i32gather_epi32::<1>(ust, tablo.as_ptr().cast::<i32>()),
        )
    };
    _mm512_maskz_permutex2var_epi8(0x5555_5555_5555_5555, gl, load_u8x64(&KONTROL), gh)
}

/// `h` satır × `B` bayt kopya: satır `y` için `dst[y·ds ..][..B] = src[s0 + y·ss ..][..B]`. Tüm bölge
/// döngüden önce bir kez denetlenir (satır başına sınır denetimi yok); `dst` ve `src` ayrı (`&mut` / `&`)
/// olduğundan çakışmaz.
#[inline]
pub fn kopya_satirlar<const B: usize>(
    dst: &mut [u8],
    ds: usize,
    src: &[u8],
    s0: usize,
    ss: usize,
    h: usize,
) {
    if h == 0 {
        return;
    }
    let son = h - 1;
    let d_son = son.checked_mul(ds).and_then(|v| v.checked_add(B));
    let s_son = son
        .checked_mul(ss)
        .and_then(|v| v.checked_add(s0))
        .and_then(|v| v.checked_add(B));
    assert!(
        d_son.is_some_and(|v| v <= dst.len()) && s_son.is_some_and(|v| v <= src.len()),
        "kopya_satirlar: bölge dilim dışında"
    );
    let (dp, sp) = (dst.as_mut_ptr(), src.as_ptr());
    for y in 0..h {
        // SAFETY: (1) ISA: yalnız `copy_nonoverlapping` (özel komut yok). (2) sınır: yukarıdaki
        // `assert!` en son satırın (`y = h − 1`) `dst[(h−1)·ds ..][..B]` ve `src[s0 + (h−1)·ss ..][..B]`
        // aralıklarının dilim içinde olduğunu doğrular (toplamalar taşmasız); `y ≤ h − 1` için
        // `y·ds ≤ (h−1)·ds` ve `y·ss ≤ (h−1)·ss` olduğundan her satır da içeridedir. (3) hizalama/takma ad:
        // bayt kopyası (hizalama 1); `dst` tek `&mut`, `src` paylaşılan referans, çakışmazlar.
        unsafe { core::ptr::copy_nonoverlapping(sp.add(s0 + y * ss), dp.add(y * ds), B) };
    }
}

/// P42: `N` (`1024` ya da `4096`) baytlık 16 bpc film grain ölçekleme
/// tablosundan 16 `u16` dizin için 16 ölçekleme baytı (`0..=255`, aynı sıra).
///
/// `dav1d`'nin `filmgrain16_avx2.asm` dosyası `vpgatherdd` ile `[scalingq + m4]`
/// (`4095`'te +3 bayt taşma) ve `[scalingq + m3 - 2]` (`0`'da -2 bayt taşma)
/// okur; bu modülde tablo dışına erişim yasaktır. Her dizin `& (N − 1)` ile
/// `[0, N)` aralığına maskelenir, `idx >> 2` dword diziniyle (`SCALE = 4`,
/// 4 bayt hizalı) `tablo[(idx & !3) .. (idx & !3) + 4]` okunur ve `(idx & 3) * 8`
/// bit sağa kaydırılarak hedef bayt seçilir.
#[target_feature(enable = "avx2")]
#[inline]
#[must_use]
pub fn olcekleme16_gather<const N: usize>(tablo: &[u8; N], v: __m256i) -> __m256i {
    const {
        assert!(
            N == 1024 || N == 4096,
            "16 bpc ölçekleme tablosu 1024 ya da 4096 bayt"
        );
    }
    let mask = _mm256_set1_epi32((N - 1) as i32);
    let cift = _mm256_and_si256(v, mask);
    let tek = _mm256_and_si256(_mm256_srli_epi32::<16>(v), mask);
    let dc = _mm256_srli_epi32::<2>(cift);
    let dt = _mm256_srli_epi32::<2>(tek);
    // SAFETY: (1) ISA: `_mm256_i32gather_epi32` AVX2'dir; işlev AVX2
    // `#[target_feature]` taşır. (2) sınır: `cift` ve `tek` `& (N - 1)` ile
    // `0..N` aralığındadır, `>> 2` sonrası her dword dizini `d` `0..N/4`
    // içindedir ve `SCALE = 4` ile `tablo[d * 4 .. d * 4 + 4]` okunur (`d * 4 + 4 <= N`).
    // (3) hizalama/takma ad: 4 bayt adımlı 32 bitlik okumalar, paylaşılan
    // referans üzerinden salt okuma.
    let (gc, gt) = unsafe {
        (
            _mm256_i32gather_epi32::<4>(tablo.as_ptr().cast::<i32>(), dc),
            _mm256_i32gather_epi32::<4>(tablo.as_ptr().cast::<i32>(), dt),
        )
    };
    let uc = _mm256_set1_epi32(3);
    let sc = _mm256_slli_epi32::<3>(_mm256_and_si256(cift, uc));
    let st = _mm256_slli_epi32::<3>(_mm256_and_si256(tek, uc));
    let bc = _mm256_srlv_epi32(gc, sc);
    let bt = _mm256_slli_epi32::<16>(_mm256_srlv_epi32(gt, st));
    let w = _mm256_blend_epi16::<0xAA>(bc, bt);
    _mm256_and_si256(w, _mm256_set1_epi16(0xFF))
}

/// 16 `u16` dizinden (`v`, her biri `<= MASK`) 16 ölçekleme baytı (`0..=255`, aynı sıra):
/// [`olcekleme16_dogrudan_512`]'nin 256 bitlik eşi (iki bayt adresli `vpgatherdd` + harman).
/// Her gather dizinin ardından 3 bayt okur; bu yüzden `MASK + 4 <= N` aranır.
#[target_feature(enable = "avx2")]
#[inline]
#[must_use]
pub fn olcekleme16_dogrudan_256<const MASK: u32, const N: usize>(
    tablo: &[u8; N],
    v: __m256i,
) -> __m256i {
    // Derleme zamanı sabiti: geçerli örneklerde katlanır, ulaşılamaz örneklerde panik kalır.
    assert!(MASK as usize + 4 <= N && (MASK + 1).is_power_of_two() && MASK < 0x1_0000);
    let m = _mm256_set1_epi32(MASK as i32);
    let alt = _mm256_and_si256(v, m);
    let ust = _mm256_and_si256(_mm256_srli_epi32::<16>(v), m);
    // SAFETY: (1) ISA: `_mm256_i32gather_epi32` AVX2'dir; işlev AVX2 `#[target_feature]`
    // taşır. (2) sınır: `alt` ve `ust` `& MASK` ile `0..=MASK` aralığındadır, `SCALE = 1`
    // ile `tablo[d .. d + 4]` okunur ve derleme zamanında `MASK + 4 <= N` doğrulanmıştır.
    // (3) hizalama/takma ad: hizasız 32 bitlik okumalar, paylaşılan referans üzerinden salt okuma.
    let (gl, gh) = unsafe {
        (
            _mm256_i32gather_epi32::<1>(tablo.as_ptr().cast::<i32>(), alt),
            _mm256_i32gather_epi32::<1>(tablo.as_ptr().cast::<i32>(), ust),
        )
    };
    let w = _mm256_blend_epi16::<0xAA>(gl, _mm256_slli_epi32::<16>(gh));
    _mm256_and_si256(w, _mm256_set1_epi16(0xFF))
}

#[cfg(all(test, feature = "std"))]
mod tests {
    use super::{chunk, chunk_mut};

    /// Getirme yalnız ipucudur: tampon sonunu aşan satır, genişlik ve başlangıçlar panik vermez.
    #[test]
    fn satirlari_getir_sinir_disini_atlar() {
        let d = [7u8; 1000];
        for (o, stride, n, h) in [
            (0, 100, 100, 10),
            (0, 100, 100, 11),
            (950, 100, 100, 4),
            (1000, 64, 64, 1),
            (5000, 64, 64, 2),
            (0, 0, 64, 3),
            (0, 100, 0, 3),
            (0, 100, 64, 0),
        ] {
            super::satirlari_getir(&d, o, stride, n, h);
        }
        assert_eq!(d, [7u8; 1000]);
    }

    /// Dizi ayırma sınırda döner, aşımda panik verir (bellek dışına erişim
    /// yok). Intrinsic yardımcıları güvenli `#[target_feature]` işlevleridir;
    /// onlar çekirdek testleri (sentinel, bit-aynılık) üzerinden sınanır.
    #[test]
    fn chunk_sinirda_doner_asimda_panik() {
        let v = [1u8, 2, 3, 4, 5];
        assert_eq!(chunk::<u8, 2>(&v, 3), &[4, 5]);
        assert!(std::panic::catch_unwind(|| chunk::<u8, 2>(&v, 4)).is_err());
        assert!(std::panic::catch_unwind(|| chunk::<u8, 1>(&v, 6)).is_err());
        let mut w = [0u8; 4];
        *chunk_mut::<u8, 2>(&mut w, 2) = [7, 8];
        assert_eq!(w, [0, 0, 7, 8]);
    }

    /// `Pencere`/`Imlec` satırları sırayla, doğru adreslerden tüketir; sığmayan pencere ve
    /// fazla satır isteği reddedilir (`ImlecMut` yazmaları yalnız kendi sütunlarına düşer).
    #[test]
    fn pencere_imlec_sirayla_tuketir_ve_siniri_korur() {
        use super::{Pencere, PencereMut};
        let (stride, rows) = (10usize, 6usize);
        let buf: Vec<u8> = (0..(stride * rows) as u8).collect();
        // 6 satır x 8 bayt, 2. bayttan: son satır 2 + 5 * 10 + 8 = 60 baytı tam kullanır.
        assert!(Pencere::yeni(&buf, 2, stride, rows, 8).is_some());
        assert!(Pencere::yeni(&buf, 3, stride, rows, 8).is_none());
        assert!(Pencere::yeni(&buf, 2, stride, rows, 9).is_none());
        let p = Pencere::yeni(&buf, 2, stride, rows, 8).unwrap();
        let mut im = p.imlec::<4>(4);
        let [a, b] = im.satirlar::<2, 4>();
        assert_eq!((a, b), (&[6, 7, 8, 9], &[16, 17, 18, 19]));
        let [c, d, e, f] = im.satirlar::<4, 3>();
        assert_eq!(
            [c, d, e, f],
            [&[26, 27, 28], &[36, 37, 38], &[46, 47, 48], &[56, 57, 58]]
        );
        assert!(
            std::panic::catch_unwind(|| {
                let mut im = p.imlec::<4>(4);
                let _ = im.satirlar::<4, 4>();
                let _ = im.satirlar::<4, 4>();
            })
            .is_err()
        );
        assert!(std::panic::catch_unwind(|| p.imlec::<4>(5)).is_err());
        let mut w = vec![0u8; stride * rows];
        let mut pm = PencereMut::yeni(&mut w, 2, stride, rows, 8).unwrap();
        let mut im = pm.imlec::<4>(4);
        for (k, r) in im.satirlar_mut::<3, 4>().into_iter().enumerate() {
            *r = [k as u8 + 1; 4];
        }
        assert_eq!(&w[6..10], &[1; 4]);
        assert_eq!(&w[16..20], &[2; 4]);
        assert_eq!(&w[26..30], &[3; 4]);
        assert_eq!(w.iter().filter(|&&v| v != 0).count(), 12);
    }

    /// P36: çalışma zamanı uzunluklu maskeli yükleme yalnız ilk `n` baytı okur
    /// (dilimin hemen ötesindeki bayt 0xFF olsa da lane `n` sıfırdır) ve
    /// maskeli saklama yalnız ilk `n` baytı yazar (komşu nöbetçiler aynı).
    /// AVX512ICL yoksa atlanır (belirteç yok).
    #[test]
    fn p36_maskeli_yukleme_ve_saklama_siniri() {
        if !crate::cpu::CpuFlags::detect().contains(crate::cpu::CpuFlags::AVX512ICL) {
            return;
        }
        // SAFETY: (1) ISA: yukarıda AVX512ICL tespit edildi (AVX-512F/BW/VL
        // dahil). (2) sınır: yardımcılar dilim uzunluğunu kendileri denetler; çağrı
        // yalnız bu dizilerin içindedir. (3) hizalama/takma ad: diziler yereldir,
        // hizasız erişim yardımcıların kendisindedir.
        unsafe { p36_sinir_govdesi() }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl")]
    fn p36_sinir_govdesi() {
        use super::{load_u8_kn, store_u8_kn, store_u8x32_kn, store_u8x64};
        use core::arch::x86_64::{_mm_set1_epi8, _mm256_set1_epi8};
        let kaynak: [u8; 65] = core::array::from_fn(|i| if i < 40 { i as u8 + 1 } else { 0xFF });
        for n in 0..=40 {
            let mut b = [0u8; 64];
            store_u8x64(&mut b, load_u8_kn(&kaynak[..n], n));
            for (i, &v) in b.iter().enumerate() {
                assert_eq!(v, if i < n { i as u8 + 1 } else { 0 }, "n={n} lane {i}");
            }
        }
        for n in 0..=16 {
            let mut d = [0xA5u8; 18];
            store_u8_kn(&mut d[1..=n], _mm_set1_epi8(7), n);
            for (i, &v) in d.iter().enumerate() {
                assert_eq!(
                    v,
                    if (1..=n).contains(&i) { 7 } else { 0xA5 },
                    "n={n} bayt {i}"
                );
            }
        }
        for n in 0..=32 {
            let mut d = [0xA5u8; 34];
            store_u8x32_kn(&mut d[1..=n], _mm256_set1_epi8(7), n);
            for (i, &v) in d.iter().enumerate() {
                assert_eq!(
                    v,
                    if (1..=n).contains(&i) { 7 } else { 0xA5 },
                    "n={n} bayt {i}"
                );
            }
        }
    }
}

use crate::decode::refmvs::RefBlock;
use crate::decode::refmvs_tmvs::TemporalBlock;

/// P46: 4 adet `RefBlock`'u (`4 × 12 = 48` bayt, `#[repr(C)]`) ardışık üç
/// `__m128i` yazmacı (`3 × 16 = 48` bayt) ile yazar (`splat_mv` SSE2/AVX2/AVX512ICL).
#[target_feature(enable = "sse2")]
#[inline]
pub fn store_refblock_x4(dst: &mut [RefBlock; 4], m0: __m128i, m1: __m128i, m2: __m128i) {
    const { assert!(core::mem::size_of::<[RefBlock; 4]>() == 48) };
    let p = dst.as_mut_ptr().cast::<__m128i>();
    // SAFETY: (1) ISA: `_mm_storeu_si128` SSE2'dir; işlev SSE2 `#[target_feature]`
    // taşır. (2) sınır: `dst` tam `4 × 12 = 48` bayttır; üç `storeu_si128`
    // `[0..16)`, `[16..32)` ve `[32..48)` aralıklarına tam 48 bayt yazar,
    // dizi dışına taşmaz. (3) hizalama/takma ad: hizasız saklamadır, `RefBlock`
    // her bayt deseninde geçerli `#[repr(C)]` tam sayı alanlarından oluşur ve
    // `&mut` tek erişim yoludur.
    unsafe {
        _mm_storeu_si128(p, m0);
        _mm_storeu_si128(p.add(1), m1);
        _mm_storeu_si128(p.add(2), m2);
    }
}

/// P46: 8 adet `RefBlock`'u (`8 × 12 = 96` bayt, `#[repr(C)]`) ardışık üç
/// `__m256i` yazmacı (`3 × 32 = 96` bayt) ile yazar (`splat_mv` AVX2).
#[target_feature(enable = "avx2")]
#[inline]
pub fn store_refblock_x8_avx2(dst: &mut [RefBlock; 8], m0: __m256i, m1: __m256i, m2: __m256i) {
    const { assert!(core::mem::size_of::<[RefBlock; 8]>() == 96) };
    let p = dst.as_mut_ptr().cast::<__m256i>();
    // SAFETY: (1) ISA: `_mm256_storeu_si256` AVX'tir; işlev AVX2 `#[target_feature]`
    // taşır. (2) sınır: `dst` tam `8 × 12 = 96` bayttır; üç `storeu_si256`
    // `[0..32)`, `[32..64)` ve `[64..96)` aralıklarına tam 96 bayt yazar,
    // dizi dışına taşmaz. (3) hizalama/takma ad: hizasız saklamadır, `RefBlock`
    // her bayt deseninde geçerli `#[repr(C)]` tam sayı alanlarından oluşur ve
    // `&mut` tek erişim yoludur.
    unsafe {
        _mm256_storeu_si256(p, m0);
        _mm256_storeu_si256(p.add(1), m1);
        _mm256_storeu_si256(p.add(2), m2);
    }
}

/// P46: 16 adet `RefBlock`'u (`16 × 12 = 192` bayt, `#[repr(C)]`) ardışık üç
/// `__m512i` yazmacı (`3 × 64 = 192` bayt) ile yazar (`splat_mv` AVX512ICL).
#[target_feature(enable = "avx512f")]
#[inline]
pub fn store_refblock_x16_avx512(dst: &mut [RefBlock; 16], m0: __m512i, m1: __m512i, m2: __m512i) {
    const { assert!(core::mem::size_of::<[RefBlock; 16]>() == 192) };
    let p = dst.as_mut_ptr().cast::<__m512i>();
    // SAFETY: (1) ISA: `_mm512_storeu_si512` AVX-512F'dir; işlev bu özelliği
    // `#[target_feature]` ile taşır. (2) sınır: `dst` tam `16 × 12 = 192`
    // bayttır; üç `storeu_si512` `[0..64)`, `[64..128)` ve `[128..192)`
    // aralıklarına tam 192 bayt yazar, dizi dışına taşmaz. (3) hizalama/takma
    // ad: hizasız saklamadır, `RefBlock` her bayt deseninde geçerli `#[repr(C)]`
    // tam sayı alanlarından oluşur ve `&mut` tek erişim yoludur.
    unsafe {
        _mm512_storeu_si512(p, m0);
        _mm512_storeu_si512(p.add(1), m1);
        _mm512_storeu_si512(p.add(2), m2);
    }
}

/// P46: 4 adet `TemporalBlock`'u (`4 × 6 = 24` bayt, `#[repr(C)]`) bir `__m128i`
/// (`16` bayt) ve bir 64-bit (`8` bayt) saklama ile yazar (`save_tmvs` SSSE3/AVX2/AVX-512).
#[target_feature(enable = "sse2")]
#[inline]
pub fn store_temporal_x4(dst: &mut [TemporalBlock; 4], m0: __m128i, m1: __m128i) {
    const { assert!(core::mem::size_of::<[TemporalBlock; 4]>() == 24) };
    let p = dst.as_mut_ptr().cast::<u8>();
    // SAFETY: (1) ISA: `_mm_storeu_si128` ve `_mm_storel_epi64` SSE2'dir; işlev
    // SSE2 `#[target_feature]` taşır. (2) sınır: `dst` tam `4 × 6 = 24`
    // bayttır; `[0..16)` ve `[16..24)` aralıklarına tam 24 bayt yazılır, dizi
    // dışına taşmaz. (3) hizalama/takma ad: hizasız saklamadır, `TemporalBlock`
    // her bayt deseninde geçerli `#[repr(C)]` tam sayı alanlarından (`Mv` + `u8`
    // + sıfırlanmış dolgu baytı) oluşur ve `&mut` tek erişim yoludur.
    unsafe {
        _mm_storeu_si128(p.cast::<__m128i>(), m0);
        _mm_storel_epi64(p.add(16).cast::<__m128i>(), m1);
    }
}

/// P46: 8 adet `TemporalBlock`'u (`8 × 6 = 48` bayt, `#[repr(C)]`) ardışık üç
/// `__m128i` yazmacı (`3 × 16 = 48` bayt) ile yazar (`save_tmvs` SSSE3/AVX2/AVX-512).
#[target_feature(enable = "sse2")]
#[inline]
pub fn store_temporal_x8(dst: &mut [TemporalBlock; 8], m0: __m128i, m1: __m128i, m2: __m128i) {
    const { assert!(core::mem::size_of::<[TemporalBlock; 8]>() == 48) };
    let p = dst.as_mut_ptr().cast::<__m128i>();
    // SAFETY: (1) ISA: `_mm_storeu_si128` SSE2'dir; işlev SSE2 `#[target_feature]`
    // taşır. (2) sınır: `dst` tam `8 × 6 = 48` bayttır; üç `storeu_si128`
    // `[0..16)`, `[16..32)` ve `[32..48)` aralıklarına tam 48 bayt yazar,
    // dizi dışına taşmaz. (3) hizalama/takma ad: hizasız saklamadır, `TemporalBlock`
    // her bayt deseninde geçerli `#[repr(C)]` tam sayı alanlarından oluşur ve
    // `&mut` tek erişim yoludur.
    unsafe {
        _mm_storeu_si128(p, m0);
        _mm_storeu_si128(p.add(1), m1);
        _mm_storeu_si128(p.add(2), m2);
    }
}

/// P46: 4 i32'yi (`16` bayt) hizasız yükler (`unsafe` yok: `load_u8x16` üzerinden).
#[target_feature(enable = "sse2")]
#[inline]
#[must_use]
pub fn load_i32x4(src: &[i32; 4]) -> __m128i {
    let mut b = [0u8; 16];
    let mut i = 0;
    while i < 4 {
        let le = src[i].to_le_bytes();
        b[4 * i] = le[0];
        b[4 * i + 1] = le[1];
        b[4 * i + 2] = le[2];
        b[4 * i + 3] = le[3];
        i += 1;
    }
    load_u8x16(&b)
}

/// P46: 4 i32'yi (`16` bayt) hizasız saklar (`unsafe` yok: `store_u8x16` üzerinden).
#[target_feature(enable = "sse2")]
#[inline]
pub fn store_i32x4(dst: &mut [i32; 4], v: __m128i) {
    let mut b = [0u8; 16];
    store_u8x16(&mut b, v);
    let mut i = 0;
    while i < 4 {
        dst[i] = i32::from_le_bytes([b[4 * i], b[4 * i + 1], b[4 * i + 2], b[4 * i + 3]]);
        i += 1;
    }
}

/// P46: 8 i32'yi (`32` bayt) hizasız yükler (`unsafe` yok: `load_u8x32` üzerinden).
#[target_feature(enable = "avx2")]
#[inline]
#[must_use]
pub fn load_i32x8(src: &[i32; 8]) -> __m256i {
    let mut b = [0u8; 32];
    let mut i = 0;
    while i < 8 {
        let le = src[i].to_le_bytes();
        b[4 * i] = le[0];
        b[4 * i + 1] = le[1];
        b[4 * i + 2] = le[2];
        b[4 * i + 3] = le[3];
        i += 1;
    }
    load_u8x32(&b)
}

/// P46: 16 i32'yi (`64` bayt) hizasız yükler (`unsafe` yok: `load_u8x64` üzerinden).
#[target_feature(enable = "avx512f,avx512bw")]
#[inline]
#[must_use]
pub fn load_i32x16(src: &[i32; 16]) -> __m512i {
    let mut b = [0u8; 64];
    let mut i = 0;
    while i < 16 {
        let le = src[i].to_le_bytes();
        b[4 * i] = le[0];
        b[4 * i + 1] = le[1];
        b[4 * i + 2] = le[2];
        b[4 * i + 3] = le[3];
        i += 1;
    }
    load_u8x64(&b)
}

/// P46: 16 i32'yi (`64` bayt) hizasız saklar (`unsafe` yok: `store_u8x64` üzerinden).
#[target_feature(enable = "avx512f,avx512bw")]
#[inline]
pub fn store_i32x16(dst: &mut [i32; 16], v: __m512i) {
    let mut b = [0u8; 64];
    store_u8x64(&mut b, v);
    let mut i = 0;
    while i < 16 {
        dst[i] = i32::from_le_bytes([b[4 * i], b[4 * i + 1], b[4 * i + 2], b[4 * i + 3]]);
        i += 1;
    }
}

/// P47: 4 u16'yı (`8` bayt) alt 64-bit şeride yükler (`movq`, `unsafe` yok).
#[target_feature(enable = "sse2")]
#[inline]
#[must_use]
pub fn load_u16x4(src: &[u16; 4]) -> __m128i {
    let w = u64::from(src[0])
        | (u64::from(src[1]) << 16)
        | (u64::from(src[2]) << 32)
        | (u64::from(src[3]) << 48);
    core::arch::x86_64::_mm_cvtsi64_si128(w as i64)
}

/// P47: alt 64-bit şeridi 4 u16 (`8` bayt) olarak saklar (`movq`, `unsafe` yok).
#[target_feature(enable = "sse2")]
#[inline]
pub fn store_u16x4(dst: &mut [u16; 4], v: __m128i) {
    // Tek 8 baytlık saklama: dört ayrı u16 saklaması (`vmovd` + `vpextrw` +
    // `mov`) sonraki 8 baytlık yüklemeyle yazma-yükleme iletimini bozuyordu.
    let w = core::arch::x86_64::_mm_cvtsi128_si64(v) as u64;
    *bytemuck::cast_mut::<[u16; 4], [u8; 8]>(dst) = w.to_le_bytes();
}

/// P47: 8 u16'yı (`16` bayt) hizasız yükler (`unsafe` yok: `load_u8x16` üzerinden).
#[target_feature(enable = "sse2")]
#[inline]
#[must_use]
pub fn load_u16x8(src: &[u16; 8]) -> __m128i {
    let mut b = [0u8; 16];
    let mut i = 0;
    while i < 8 {
        let le = src[i].to_le_bytes();
        b[2 * i] = le[0];
        b[2 * i + 1] = le[1];
        i += 1;
    }
    load_u8x16(&b)
}

/// P47: 8 u16'yı (`16` bayt) hizasız saklar (`unsafe` yok: `store_u8x16` üzerinden).
#[target_feature(enable = "sse2")]
#[inline]
pub fn store_u16x8(dst: &mut [u16; 8], v: __m128i) {
    store_u8x16(bytemuck::cast_mut::<[u16; 8], [u8; 16]>(dst), v);
}

/// P47: 16 u16'yı (`32` bayt) hizasız yükler (`unsafe` yok: `load_u8x32` üzerinden).
#[target_feature(enable = "avx2")]
#[inline]
#[must_use]
pub fn load_u16x16(src: &[u16; 16]) -> __m256i {
    let mut b = [0u8; 32];
    let mut i = 0;
    while i < 16 {
        let le = src[i].to_le_bytes();
        b[2 * i] = le[0];
        b[2 * i + 1] = le[1];
        i += 1;
    }
    load_u8x32(&b)
}

/// P47: 16 u16'yı (`32` bayt) hizasız saklar (`unsafe` yok: `store_u8x32` üzerinden).
#[target_feature(enable = "avx2")]
#[inline]
pub fn store_u16x16(dst: &mut [u16; 16], v: __m256i) {
    store_u8x32(bytemuck::cast_mut::<[u16; 16], [u8; 32]>(dst), v);
}
