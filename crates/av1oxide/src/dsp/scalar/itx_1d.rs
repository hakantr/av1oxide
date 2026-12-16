//! Ters dönüşüm 1 boyutlu çekirdekleri — dav1d `src/itx_1d.c` **mekanik portu**.
//!
//! ## Kaynak ve lisans
//!
//! Kaynak: dav1d `99f3354ed0b9b4bf3c7c9347318dbcc522c94af5`, `src/itx_1d.c`
//! (BSD-2-Clause; bkz. `UPSTREAM.md`). Her işlevin başında kaynak satır aralığı
//! yazılıdır. Çelişki hâlinde dav1d kaynağı esastır.
//!
//! ## Aritmetik sözleşmesi (tanımlı davranış)
//!
//! dav1d C'si `int` (32-bit) ara değerler kullanır; geçerli AV1 katsayı
//! aralığında taşma **oluşmaz** (dav1d `src/itx_1d.c:37-63` yorumu, 19+sign
//! bit katsayı için ters çevrilmiş katsayı hilesi), ancak C'de işaretli taşma
//! yine de UB'dir. Bu port **her ara değeri `i64`** tutar; böylece:
//!
//! - geçerli aralıkta sonuç C ile **bit-aynıdır** (taşma yoksa genişletme
//!   sonucu değiştirmez),
//! - geçersiz/bozuk girdide bile Rust tarafında taşma/panik yoktur (sonuç
//!   tanımlıdır; bu girdiler AV1 uyumlu değildir).
//!
//! `>>` Rust'ta `i64` için **aritmetiktir** (C'de GCC'nin davranışıyla aynı).
//! `clip` sınırları çağıran tarafından verilir (`min`/`max`); dav1d'deki
//! `CLIP(a) = iclip(a, min, max, min, max)` ile birebir aynıdır.
//!
//! ## 64 noktalı dönüşümlerde sıfır bölgeleri
//!
//! 64 noktalı DCT yalnız **ilk 32 girişi** okur: `inv_dct64` → `inv_dct32`
//! çağrısı `stride << 1` ile yapılır ve ardından yalnız `in1..in31` (tek
//! indeksler) okunur; bileşik stride'lar nedeniyle erişilen en büyük indeks
//! 31'dir (dav1d `src/itx_1d.c:436-781`). AV1'de 64 noktalı dönüşümün üst yarı
//! katsayıları zaten sıfırdır; `inv_txfm_add_c` bu yüzden `sw = min(w,32)`,
//! `sh = min(h,32)` ile yalnız sol üst 32×32 bölgeyi okur
//! (dav1d `src/itx_tmpl.c:102,109-127`).
//!
//! ## FLIPADST
//!
//! dav1d flipADST'yi aynı ADST gövdesini **negatif çıkış stride'ı** ile
//! çağırarak yapar (`src/itx_1d.c:965-979`). Negatif stride yerine burada
//! `flip: bool` ve indeks eşlemesi kullanılır:
//! `out[k] = c[(sz-1-k)*stride]`; okunan ve yazılan kümeler aynıdır.
//!
//! ## İki örnek: `i64` (genel API) ve [`s32`] (iç skaler yol)
//!
//! Gövde tek kaynaktır (`itx_1d_govde.in`) ve iki kez açılır. Üst düzey işlevler `i64` ara
//! değer kullanır (yukarıdaki sözleşme). [`s32`] örneği dav1d C'nin kendi yöntemidir: `int`
//! (32 bit) ara değerler, burada **sarmalı** [`S32`] ile; geçerli AV1 katsayı aralığında
//! (`|c| ≤ cf_max`, 19+işaret bit) dav1d taşma olmadığını güvenceler (`src/itx_1d.c:37-63`),
//! dolayısıyla sonuç `i64` örneğiyle ve C ile bit-aynıdır. Aralık dışı (AV1 uyumsuz) girdide
//! sonuç modüler aritmetikle tanımlıdır, panik yoktur. Skaler `inverse_transform_add` yolu
//! [`s32`] örneğini yalnız ilk geçişin okuduğu bütün katsayılar `[−2^19, 2^19)` içindeyken
//! kullanır (ara tampon yarı boy, kaydır/kırp döngüsü 32 bit şeritlerde); aralık dışında
//! `i64` örneğine döner, böylece skaler sonuç her girdide `i64` sözleşmesiyle aynı kalır.

#![forbid(unsafe_code)]

/// 1B dönüşüm türü — dav1d `src/itx_1d.h:40-46` sırası **korunur**
/// (`DCT=0, ADST=1, IDENTITY=2, FLIPADST=3`); `TX1D_FNS` bu indeksle okunur.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Tx1dType {
    /// DCT-II ters dönüşümü.
    Dct = 0,
    /// ADST ters dönüşümü.
    Adst = 1,
    /// Özdeşlik (ölçekli) dönüşümü.
    Identity = 2,
    /// FlipADST (ADST'nin ters çıktı sırası).
    FlipAdst = 3,
}

/// Üst düzey (genel API) örneğin ara değer türü.
type T = i64;
include!("itx_1d_govde.in");

/// 32 bit sarmalı ara değer (dav1d C'nin `int` ara değerinin tanımlı karşılığı): toplama,
/// çıkarma, çarpma ve olumsuzlama modüler; `>>` aritmetik. Yalnız [`s32`] gövdesinin kullandığı
/// işlemler tanımlıdır.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
#[repr(transparent)]
pub(crate) struct S32(pub(crate) i32);

impl core::ops::Add for S32 {
    type Output = S32;
    #[inline(always)]
    fn add(self, o: S32) -> S32 {
        S32(self.0.wrapping_add(o.0))
    }
}
impl core::ops::Add<i32> for S32 {
    type Output = S32;
    #[inline(always)]
    fn add(self, o: i32) -> S32 {
        S32(self.0.wrapping_add(o))
    }
}
impl core::ops::Sub for S32 {
    type Output = S32;
    #[inline(always)]
    fn sub(self, o: S32) -> S32 {
        S32(self.0.wrapping_sub(o.0))
    }
}
impl core::ops::Mul<i32> for S32 {
    type Output = S32;
    #[inline(always)]
    fn mul(self, o: i32) -> S32 {
        S32(self.0.wrapping_mul(o))
    }
}
impl core::ops::Mul<S32> for i32 {
    type Output = S32;
    #[inline(always)]
    fn mul(self, o: S32) -> S32 {
        S32(self.wrapping_mul(o.0))
    }
}
impl core::ops::MulAssign<i32> for S32 {
    #[inline(always)]
    fn mul_assign(&mut self, o: i32) {
        self.0 = self.0.wrapping_mul(o);
    }
}
impl core::ops::Neg for S32 {
    type Output = S32;
    #[inline(always)]
    fn neg(self) -> S32 {
        S32(self.0.wrapping_neg())
    }
}
impl core::ops::Shr<i32> for S32 {
    type Output = S32;
    #[inline(always)]
    fn shr(self, o: i32) -> S32 {
        S32(self.0 >> o)
    }
}

/// Gövdenin sarmalı 32 bit örneği (dav1d C yöntemi; bkz. modül belgesi). İşlev adları ve
/// `TX1D_FNS` tablosu üst düzeydekilerle aynıdır.
#[expect(
    dead_code,
    reason = "WHT (kayıpsız 4×4) skaler yolda i64 örneğiyle kalır; s32 örneğinin WHT'si kullanılmaz"
)]
pub(crate) mod s32 {
    use super::S32;
    type T = S32;
    include!("itx_1d_govde.in");
}
