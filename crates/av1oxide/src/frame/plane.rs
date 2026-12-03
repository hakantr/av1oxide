//! Düzlem (plane) tipi, yerleşim hesabı ve düzlem deposu.
//!
//! ## Boyut zinciri (BLK-05)
//!
//! [`PlaneLayout::compute`] BLK-05'in zorunlu kıldığı zinciri **checked**
//! aritmetikle yürütür:
//!
//! ```text
//! genişlik × bayt/örnek  →  satır baytı (row_bytes)
//! row_bytes → hizalanmış stride
//! stride × yükseklik     →  düzlem alanı (area)
//! area + padding         →  toplam tahsis (total)
//! ```
//!
//! Taşma, doyma veya geçersiz parametre **panik değil**
//! [`Error`](crate::error::Error) üretir; hatanın hangi adımda olduğu
//! [`SizeStage`](crate::error::SizeStage) ile bildirilir.
//!
//! ## Bellek yerleşimi ve SIMD over-read payı (BLK-06, SMD-05)
//!
//! ```text
//! satır 0 : [ row_bytes ][ stride − row_bytes = satır dolgusu ]
//! satır 1 : [ row_bytes ][ satır dolgusu ]
//! ...
//! satır n-1: [ row_bytes ][ satır dolgusu ]
//! sonra    : [ padding baytı — SIMD çekirdeklerinin taşan okuması için ]
//! ```
//!
//! `stride` **bayt** cinsindendir (örnek değil): 10/12-bit'te `stride ≈ 2 × genişlik`.
//! `padding` payı, çekirdeklerin son satırın ötesine birkaç bayt taşan okumasına
//! izin verir; bu payın **sözleşmede yazılı** olması BLK-06'nın şartıdır ve
//! sentinel testleriyle doğrulanır (S15.3, `tests/common/sentinel.rs`).

#![forbid(unsafe_code)]

use alloc::sync::Arc;
use alloc::vec::Vec;

use crate::error::{Error, Result, SizeStage};
use crate::frame::BitDepth;

/// Çerçeve içindeki düzlem kimliği (BLK-03: YUV düzlemleri).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PlaneType {
    /// Parlaklık düzlemi (her zaman vardır).
    Y,
    /// Chroma U (Cb) düzlemi.
    U,
    /// Chroma V (Cr) düzlemi.
    V,
}

impl PlaneType {
    /// Düzlemlerin depodaki sabit sırası: Y=0, U=1, V=2.
    #[must_use]
    pub const fn index(self) -> usize {
        match self {
            Self::Y => 0,
            Self::U => 1,
            Self::V => 2,
        }
    }

    /// Chroma düzlemi mi? (U veya V)
    #[must_use]
    pub const fn is_chroma(self) -> bool {
        !matches!(self, Self::Y)
    }
}

/// Bir düzlemin **hesaplanmış** yerleşimi (tahsis yapılmadan).
///
/// Boyut sözleşmesini test etmenin ve bütçe kontrolünü tahsisten **önce**
/// yapmanın yoludur (BLK-05, BLK-07).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PlaneLayout {
    row_bytes: usize,
    stride: usize,
    area: usize,
    total: usize,
    width: usize,
    height: usize,
    bit_depth: BitDepth,
    align: usize,
    padding: usize,
}

/// Satır adımı 1024 baytın katıysa bir superblok satırları aynı L1/L2
/// kümelerine düşer ve birbirini dışarı atar (dav1d `picture.c` aynı önlemi
/// alır): iki hizalama birimi eklenir. Çözme sırasındaki çalışma tamponu
/// (`PicBuf`) da aynı kuralı kullanır.
pub(crate) fn kume_dolgulu_adim(stride: usize, align: usize) -> Result<usize> {
    if stride & 1023 == 0 {
        stride.checked_add(align * 2).ok_or(Error::SizeOverflow {
            stage: SizeStage::Stride,
            lhs: stride,
            rhs: align * 2,
        })
    } else {
        Ok(stride)
    }
}

impl PlaneLayout {
    /// Varsayılan hizalama: 64 bayt.
    ///
    /// F1.5 varsayılanıdır; kesin değer S15.4 pilotu ve S15.6 karar kaydı ile
    /// ölçüm üzerinden dondurulur (PRF/SMD).
    pub const DEFAULT_ALIGN: usize = 64;

    /// Varsayılan over-read payı: 64 bayt (BLK-06).
    ///
    /// En geniş desteklenen SIMD erişiminin (AVX-512'de 64 bayt) bir satır
    /// ötesine taşan okumasını karşılar.
    pub const DEFAULT_PADDING: usize = 64;

    /// BLK-05 zincirini varsayılan hizalama ve padding ile yürütür.
    ///
    /// # Hatalar
    ///
    /// - [`Error::InvalidArgument`]: genişlik veya yükseklik sıfır, ya da
    ///   `align` sıfır / 2'nin kuvveti değil.
    /// - [`Error::SizeOverflow`]: zincirin ilgili adımı `usize` aralığını aştı.
    pub fn compute(
        width: usize,
        height: usize,
        bit_depth: BitDepth,
        align: usize,
        padding: usize,
    ) -> Result<Self> {
        if width == 0 || height == 0 {
            return Err(Error::InvalidArgument(
                "düzlem boyutu sıfır olamaz (genişlik ve yükseklik ≥ 1)",
            ));
        }
        if align == 0 || !align.is_power_of_two() {
            return Err(Error::InvalidArgument(
                "hizalama sıfırdan farklı ve 2'nin kuvveti olmalı",
            ));
        }

        let bytes_per_sample = bit_depth.bytes_per_sample();
        let row_bytes = width
            .checked_mul(bytes_per_sample)
            .ok_or(Error::SizeOverflow {
                stage: SizeStage::RowBytes,
                lhs: width,
                rhs: bytes_per_sample,
            })?;

        // Hizalama: `align` 2'nin kuvveti olduğu için bit maskesi yeterlidir.
        let stride = row_bytes
            .checked_add(align - 1)
            .ok_or(Error::SizeOverflow {
                stage: SizeStage::Stride,
                lhs: row_bytes,
                rhs: align - 1,
            })?
            & !(align - 1);
        let stride = kume_dolgulu_adim(stride, align)?;

        let area = stride.checked_mul(height).ok_or(Error::SizeOverflow {
            stage: SizeStage::PlaneArea,
            lhs: stride,
            rhs: height,
        })?;

        let total = area.checked_add(padding).ok_or(Error::SizeOverflow {
            stage: SizeStage::TotalAllocation,
            lhs: area,
            rhs: padding,
        })?;

        Ok(Self {
            row_bytes,
            stride,
            area,
            total,
            width,
            height,
            bit_depth,
            align,
            padding,
        })
    }

    /// Önceden belirlenmiş satır adımıyla yerleşim kurar (paylaşılan çözme
    /// tamponları için). `stride` satır baytından küçük olamaz; hizalama
    /// adımın böldüğü en büyük ikinin kuvvetidir (`DEFAULT_ALIGN` ile sınırlı
    /// değildir, ondan küçük olamaz).
    pub(crate) fn with_stride(
        width: usize,
        height: usize,
        bit_depth: BitDepth,
        stride: usize,
        padding: usize,
    ) -> Option<Self> {
        if width == 0 || height == 0 || stride == 0 {
            return None;
        }
        let row_bytes = width.checked_mul(bit_depth.bytes_per_sample())?;
        if stride < row_bytes {
            return None;
        }
        let align = 1usize << stride.trailing_zeros();
        if align < Self::DEFAULT_ALIGN {
            return None;
        }
        let area = stride.checked_mul(height)?;
        let total = area.checked_add(padding)?;
        Some(Self {
            row_bytes,
            stride,
            area,
            total,
            width,
            height,
            bit_depth,
            align,
            padding,
        })
    }

    /// Bir satırın **anlamlı** bayt sayısı: `genişlik × bayt/örnek`.
    #[must_use]
    pub const fn row_bytes(&self) -> usize {
        self.row_bytes
    }

    /// Satırlar arası bayt adımı (hizalanmış, `≥ row_bytes`).
    #[must_use]
    pub const fn stride(&self) -> usize {
        self.stride
    }

    /// Satır dolgusu: `stride − row_bytes`.
    #[must_use]
    pub const fn row_padding(&self) -> usize {
        self.stride - self.row_bytes
    }

    /// `stride × yükseklik` — satırların toplam baytı.
    #[must_use]
    pub const fn area(&self) -> usize {
        self.area
    }

    /// Tahsis edilecek toplam bayt: `area + padding`.
    #[must_use]
    pub const fn total(&self) -> usize {
        self.total
    }

    /// Düzlem genişliği (örnek).
    #[must_use]
    pub const fn width(&self) -> usize {
        self.width
    }

    /// Düzlem yüksekliği (satır).
    #[must_use]
    pub const fn height(&self) -> usize {
        self.height
    }

    /// Bit derinliği.
    #[must_use]
    pub const fn bit_depth(&self) -> BitDepth {
        self.bit_depth
    }

    /// Kullanılan hizalama (bayt).
    #[must_use]
    pub const fn align(&self) -> usize {
        self.align
    }

    /// Over-read payı (bayt).
    #[must_use]
    pub const fn padding(&self) -> usize {
        self.padding
    }
}

/// Çözücünün referans tamponunu salt-okunur paylaşan kaynak.
///
/// Çıktı karesi referans karesiyle aynı belleği gösterebilir; kaynak
/// değişmezdir ve son paylaşan bırakınca kendi temizliğini yapar.
pub(crate) trait SharedPlanes: Send + Sync {
    /// `idx` düzleminin (`0 = Y`, `1 = U`, `2 = V`) ham deposu.
    fn plane_bytes(&self, idx: usize) -> &[u8];
}

/// Düzlem deposu: sahipli ya da referans karesiyle paylaşılan.
#[derive(Clone)]
enum PlaneStore {
    Owned(Vec<u8>),
    Shared {
        src: Arc<dyn SharedPlanes>,
        idx: u8,
        len: usize,
        /// Bütçe muhasebesinde sayılan bayt: aynı düzlemin varsayılan
        /// yerleşimli sahipli kopyasının boyu (sınırlı kipteki ihtiyaçla aynı).
        acct: usize,
    },
}

impl PlaneStore {
    #[inline]
    fn bytes(&self) -> &[u8] {
        match self {
            Self::Owned(v) => v,
            Self::Shared { src, idx, len, .. } => &src.plane_bytes(usize::from(*idx))[..*len],
        }
    }
}

/// Tek bir görüntü düzlemi: hizalı, padding'li bayt deposu.
///
/// Depo **bayt** (`Vec<u8>`) cinsindendir. 10/12-bit örnekler `u16` hücrelerde
/// **küçük-endian** olarak durur; `u16` depolama 16-bit görüntü anlamına gelmez
/// (BLK-04, bkz. [`BitDepth`]).
///
/// Çözücü çıktısında depo referans karesiyle paylaşılabilir; değiştirilebilir
/// erişim ([`FramePlane::data_mut`], [`FramePlane::row_mut`]) ilk yazmada
/// kopyalar. Paylaşılan depoda satır ve kuyruk dolgusunun içeriği
/// belirtilmemiştir; eşitlik karşılaştırması yalnız görünür örneklere bakar.
#[derive(Clone)]
pub struct FramePlane {
    plane: PlaneType,
    layout: PlaneLayout,
    data: PlaneStore,
}

impl core::fmt::Debug for FramePlane {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("FramePlane")
            .field("plane", &self.plane)
            .field("layout", &self.layout)
            .field("shared", &matches!(self.data, PlaneStore::Shared { .. }))
            .field("len", &self.data.bytes().len())
            .finish()
    }
}

impl PartialEq for FramePlane {
    fn eq(&self, other: &Self) -> bool {
        if self.plane != other.plane
            || self.layout.width() != other.layout.width()
            || self.layout.height() != other.layout.height()
            || self.layout.bit_depth() != other.layout.bit_depth()
        {
            return false;
        }
        (0..self.height()).all(|y| self.row(y) == other.row(y))
    }
}

impl Eq for FramePlane {}

impl FramePlane {
    /// Düzlemi varsayılan hizalama ve over-read payıyla ayırır.
    ///
    /// # Hatalar
    ///
    /// Bkz. [`PlaneLayout::compute`]; ayırıcı başarısız olursa
    /// [`Error::AllocationFailed`](crate::error::Error::AllocationFailed)
    /// (düşebilir ayırma, P38). Bütçe denetimi için
    /// [`Frame::new_bounded`](crate::frame::Frame::new_bounded) kullanılır.
    pub fn new(plane: PlaneType, width: usize, height: usize, bit_depth: BitDepth) -> Result<Self> {
        Self::new_aligned(
            plane,
            width,
            height,
            bit_depth,
            PlaneLayout::DEFAULT_ALIGN,
            PlaneLayout::DEFAULT_PADDING,
        )
    }

    /// Düzlemi **açık** hizalama ve over-read payıyla ayırır.
    ///
    /// # Hatalar
    ///
    /// Bkz. [`PlaneLayout::compute`].
    pub fn new_aligned(
        plane: PlaneType,
        width: usize,
        height: usize,
        bit_depth: BitDepth,
        align: usize,
        padding: usize,
    ) -> Result<Self> {
        let layout = PlaneLayout::compute(width, height, bit_depth, align, padding)?;
        Self::from_layout(plane, layout)
    }

    /// Hesaplanmış yerleşimden düzlem üretir (tahsis burada yapılır; düşebilir,
    /// sıfır dolu). Bütçe denetimi çağıranındır.
    pub(crate) fn from_layout(plane: PlaneType, layout: PlaneLayout) -> Result<Self> {
        Ok(Self {
            plane,
            layout,
            data: PlaneStore::Owned(crate::frame::butce::dolu_vec(layout.total(), 0u8)?),
        })
    }

    /// Havuzdan geri dönüştürülmüş `buf` kapasitesi `[total, 2*total]` aralığındaysa
    /// yeniden tahsis yapmadan `src` (`src_stride`) satırlarını kopyalayıp satır/kuyruk
    /// dolgusunu sıfırlayarak düzlem üretir (`F8b-1`). Satırlar bitişikse görünür alan
    /// tek seferde kopyalanır. Bütçe denetimi çağıranındır.
    pub(crate) fn from_layout_with_pic(
        plane: PlaneType,
        layout: PlaneLayout,
        mut buf: Vec<u8>,
        src: &[u8],
        src_stride: usize,
        allow_reuse: bool,
    ) -> Result<Self> {
        let total = layout.total();
        let row_bytes = layout.row_bytes();
        let dst_stride = layout.stride();
        let height = layout.height();
        let mut data = if allow_reuse
            && total > 0
            && buf.capacity() >= total
            && buf.capacity() <= total.saturating_mul(2)
        {
            buf.resize(total, 0);
            buf
        } else {
            drop(buf);
            crate::frame::butce::zeroed_vec(total)?
        };
        let area = layout.area();
        if src_stride == row_bytes && dst_stride == row_bytes {
            data[..area].copy_from_slice(&src[..area]);
        } else {
            for y in 0..height {
                let dst_off = y * dst_stride;
                let src_off = y * src_stride;
                data[dst_off..dst_off + row_bytes]
                    .copy_from_slice(&src[src_off..src_off + row_bytes]);
                data[dst_off + row_bytes..dst_off + dst_stride].fill(0);
            }
        }
        data[area..].fill(0);
        Ok(Self {
            plane,
            layout,
            data: PlaneStore::Owned(data),
        })
    }

    /// Görünür alanı tamamen Film Grain çekirdeklerince (`fgy`/`fguv`) yazılacak
    /// düzlem için tampon hazırlar: havuzdan dönen `buf` kapasitesi uygunsa yalnız
    /// satır/kuyruk dolgusunu sıfırlar (tam düzlem kopyası/sıfırlaması yapmaz).
    pub(crate) fn from_layout_for_grain(
        plane: PlaneType,
        layout: PlaneLayout,
        mut buf: Vec<u8>,
        allow_reuse: bool,
    ) -> Result<Self> {
        let total = layout.total();
        let row_bytes = layout.row_bytes();
        let dst_stride = layout.stride();
        let height = layout.height();
        let data = if allow_reuse
            && total > 0
            && buf.capacity() >= total
            && buf.capacity() <= total.saturating_mul(2)
        {
            if buf.len() != total {
                buf.resize(total, 0);
            }
            if dst_stride > row_bytes {
                for y in 0..height {
                    let dst_off = y * dst_stride;
                    crate::kisa::sifirla_u8(&mut buf[dst_off + row_bytes..dst_off + dst_stride]);
                }
            }
            let area = layout.area();
            if total > area {
                buf[area..total].fill(0);
            }
            buf
        } else {
            drop(buf);
            crate::frame::butce::zeroed_vec(total)?
        };
        Ok(Self {
            plane,
            layout,
            data: PlaneStore::Owned(data),
        })
    }

    /// Referans olarak saklanmayan (`refresh_frame_flags == 0`) bir `PicBuf`
    /// düzlem vektörünü sıfır ek tahsisle yerinde (`in-place`) [`FramePlane`]
    /// düzenine sıkıştırır (`4.A.1`).
    pub(crate) fn from_owned_pic_buf(
        plane: PlaneType,
        layout: PlaneLayout,
        mut buf: Vec<u8>,
        src_stride: usize,
        allow_reuse: bool,
    ) -> Result<Self> {
        let total = layout.total();
        let row_bytes = layout.row_bytes();
        let dst_stride = layout.stride();
        let height = layout.height();
        if src_stride >= dst_stride && buf.len() >= total {
            if src_stride > dst_stride {
                for y in 0..height {
                    let dst_off = y * dst_stride;
                    let src_off = y * src_stride;
                    if dst_off != src_off {
                        buf.copy_within(src_off..src_off + row_bytes, dst_off);
                    }
                    if dst_stride > row_bytes {
                        buf[dst_off + row_bytes..dst_off + dst_stride].fill(0);
                    }
                }
            } else if dst_stride > row_bytes {
                for y in 0..height {
                    let dst_off = y * dst_stride;
                    buf[dst_off + row_bytes..dst_off + dst_stride].fill(0);
                }
            }
            let area = layout.area();
            if total > area {
                buf[area..total].fill(0);
            }
            buf.truncate(total);
            if !allow_reuse {
                buf.shrink_to_fit();
            }
            return Ok(Self {
                plane,
                layout,
                data: PlaneStore::Owned(buf),
            });
        }
        Self::from_layout_with_pic(plane, layout, Vec::new(), &buf, src_stride, false)
    }

    /// Paylaşılan referans tamponunun `idx` düzlemini kopyasız gösterir.
    /// Kaynak `layout.total()` bayttan kısaysa `None` döner.
    pub(crate) fn from_shared(
        plane: PlaneType,
        layout: PlaneLayout,
        src: Arc<dyn SharedPlanes>,
        idx: usize,
    ) -> Option<Self> {
        let len = layout.total();
        if src.plane_bytes(idx).len() < len {
            return None;
        }
        let acct = PlaneLayout::compute(
            layout.width(),
            layout.height(),
            layout.bit_depth(),
            PlaneLayout::DEFAULT_ALIGN,
            PlaneLayout::DEFAULT_PADDING,
        )
        .ok()?
        .total();
        Some(Self {
            plane,
            layout,
            data: PlaneStore::Shared {
                src,
                idx: u8::try_from(idx).ok()?,
                len,
                acct,
            },
        })
    }

    /// Sahipli ve paylaşılan sahibe devredilebilir mi? (Depo yerleşimin
    /// tamamını taşır ve muhasebe yerleşimi hesaplanabilir.)
    pub(crate) fn can_share_owned(&self) -> bool {
        matches!(&self.data, PlaneStore::Owned(v) if v.len() >= self.layout.total())
            && PlaneLayout::compute(
                self.layout.width(),
                self.layout.height(),
                self.layout.bit_depth(),
                PlaneLayout::DEFAULT_ALIGN,
                PlaneLayout::DEFAULT_PADDING,
            )
            .is_ok()
    }

    /// Sahipli düzlemi parçalarına ayırır; paylaşılan düzlemi geri verir.
    pub(crate) fn into_owned_parts(
        self,
    ) -> core::result::Result<(PlaneType, PlaneLayout, Vec<u8>), Self> {
        match self.data {
            PlaneStore::Owned(v) => Ok((self.plane, self.layout, v)),
            PlaneStore::Shared { .. } => Err(self),
        }
    }

    /// Paylaşılan depoyu sahipli kopyaya çevirir (yazmadan önce).
    fn make_owned(&mut self) {
        if let PlaneStore::Shared { .. } = self.data {
            let v = self.data.bytes().to_vec();
            self.data = PlaneStore::Owned(v);
        }
    }

    /// Düzlemin düşebilir kopyası (`clone` eşdeğeri; bütçe denetimi
    /// çağıranındır).
    #[allow(dead_code)]
    pub(crate) fn try_clone(&self) -> Result<Self> {
        Ok(Self {
            plane: self.plane,
            layout: self.layout,
            data: PlaneStore::Owned(crate::frame::butce::kopya_vec(self.data.bytes())?),
        })
    }

    /// Bu düzlemin kimliği (Y/U/V).
    #[must_use]
    pub const fn plane(&self) -> PlaneType {
        self.plane
    }

    /// Hesaplanmış yerleşim (stride, padding, toplam tahsis).
    #[must_use]
    pub const fn layout(&self) -> &PlaneLayout {
        &self.layout
    }

    /// Düzlem genişliği (örnek).
    #[must_use]
    pub const fn width(&self) -> usize {
        self.layout.width()
    }

    /// Düzlem yüksekliği (satır).
    #[must_use]
    pub const fn height(&self) -> usize {
        self.layout.height()
    }

    /// Bit derinliği.
    #[must_use]
    pub const fn bit_depth(&self) -> BitDepth {
        self.layout.bit_depth()
    }

    /// Satır adımı (bayt).
    #[must_use]
    pub const fn stride(&self) -> usize {
        self.layout.stride()
    }

    /// Örnek sayısı: `genişlik × yükseklik` (tahsis kararı bu değere dayanır).
    #[must_use]
    pub const fn sample_count(&self) -> usize {
        self.layout.width() * self.layout.height()
    }

    /// Tahsis edilen toplam bayt (`stride × yükseklik + padding`).
    #[must_use]
    ///
    /// Referans karesiyle paylaşılan depoda, sahipli kopyanın alacağı bayt
    /// sayılır (bütçe sınırlı kipte kare kopyalanır).
    pub fn allocation_bytes(&self) -> usize {
        match &self.data {
            PlaneStore::Owned(v) => v.len(),
            PlaneStore::Shared { acct, .. } => *acct,
        }
    }

    /// Ham depo: `stride × yükseklik` satır baytı + son padding.
    ///
    /// Satırlara [`FramePlane::row`] ile erişmek tercih edilir; bu görünüm
    /// çekirdeklerin (SMD-05) taşan okumasına izin veren tam aralıktır.
    #[must_use]
    pub fn data(&self) -> &[u8] {
        self.data.bytes()
    }

    /// Sahipli depoyu döndürür; paylaşılan depoda `None` (kaynak kendi
    /// temizliğini yapar).
    #[cfg(feature = "std")]
    pub(crate) fn into_data(self) -> Option<Vec<u8>> {
        match self.data {
            PlaneStore::Owned(v) => Some(v),
            PlaneStore::Shared { .. } => None,
        }
    }

    /// Ham depo (değiştirilebilir). Paylaşılan depo önce kopyalanır.
    #[must_use]
    pub fn data_mut(&mut self) -> &mut [u8] {
        self.make_owned();
        match &mut self.data {
            PlaneStore::Owned(v) => v,
            PlaneStore::Shared { .. } => &mut [],
        }
    }

    /// Tek bir satırın **anlamlı** baytları (`row_bytes`), satır dolgusu hariç.
    ///
    /// `y` aralık dışındaysa `None` döner (panik yok).
    #[must_use]
    pub fn row(&self, y: usize) -> Option<&[u8]> {
        if y >= self.height() {
            return None;
        }
        let start = y * self.stride();
        Some(&self.data.bytes()[start..start + self.layout.row_bytes()])
    }

    /// Tek bir satırın anlamlı baytları (değiştirilebilir).
    ///
    /// `y` aralık dışındaysa `None` döner (panik yok).
    #[must_use]
    pub fn row_mut(&mut self, y: usize) -> Option<&mut [u8]> {
        let row_bytes = self.layout.row_bytes();
        let stride = self.stride();
        if y >= self.height() {
            return None;
        }
        let start = y * stride;
        Some(&mut self.data_mut()[start..start + row_bytes])
    }
}

#[cfg(test)]
mod tests {
    use super::{FramePlane, PlaneLayout, PlaneType, SharedPlanes};
    use alloc::sync::Arc;
    use alloc::vec;
    use alloc::vec::Vec;

    /// Satır adımı 1024 baytın katı olmamalı (L1/L2 küme çakışması); diğer
    /// genişliklerde adım yalnız hizalamayla belirlenir.
    #[test]
    fn stride_1024_kati_olmaz() {
        for (w, bd, beklenen) in [
            (8192, BitDepth::Eight, 8192 + 128),
            (4096, BitDepth::Eight, 4096 + 128),
            (512, BitDepth::Ten, 1024 + 128),
            (7680, BitDepth::Eight, 7680),
            (1920, BitDepth::Eight, 1920),
            (432, BitDepth::Eight, 448),
        ] {
            let l = PlaneLayout::compute(w, 64, bd, 64, 0).unwrap();
            assert_eq!(l.stride(), beklenen, "genişlik {w}");
            assert_ne!(l.stride() & 1023, 0, "genişlik {w}");
        }
    }

    struct Kaynak(Vec<u8>);

    impl SharedPlanes for Kaynak {
        fn plane_bytes(&self, _idx: usize) -> &[u8] {
            &self.0
        }
    }

    #[test]
    fn paylasilan_duzlem_yazmada_kopyalar_ve_gorunur_ornekleri_karsilastirir() {
        // 3×2 düzlem, adım 128: satır dolguları sıfırdan farklı.
        let mut ham = vec![0xAAu8; 128 * 2 + 64];
        ham[..3].copy_from_slice(&[1, 2, 3]);
        ham[128..131].copy_from_slice(&[4, 5, 6]);
        let kaynak: Arc<dyn SharedPlanes> = Arc::new(Kaynak(ham));
        let layout = PlaneLayout::with_stride(3, 2, BitDepth::Eight, 128, 64).expect("yerleşim");
        assert_eq!(layout.align(), 128);
        let paylasilan =
            FramePlane::from_shared(PlaneType::Y, layout, Arc::clone(&kaynak), 0).expect("düzlem");
        assert_eq!(paylasilan.row(0), Some(&[1u8, 2, 3][..]));
        assert_eq!(paylasilan.row(1), Some(&[4u8, 5, 6][..]));
        assert_eq!(paylasilan.data().len(), 128 * 2 + 64);
        // Muhasebe: varsayılan yerleşimli sahipli kopyanın boyu.
        assert_eq!(paylasilan.allocation_bytes(), 64 * 2 + 64);

        let mut sahipli = FramePlane::new(PlaneType::Y, 3, 2, BitDepth::Eight).expect("düzlem");
        sahipli
            .row_mut(0)
            .expect("satır")
            .copy_from_slice(&[1, 2, 3]);
        sahipli
            .row_mut(1)
            .expect("satır")
            .copy_from_slice(&[4, 5, 6]);
        assert_eq!(paylasilan, sahipli, "dolgu farkı eşitliği bozmamalı");

        let mut yazilan = paylasilan.clone();
        yazilan.row_mut(1).expect("satır")[2] = 9;
        assert_eq!(yazilan.row(1), Some(&[4u8, 5, 9][..]));
        assert_eq!(
            paylasilan.row(1),
            Some(&[4u8, 5, 6][..]),
            "kaynak değişmemeli"
        );
        assert_ne!(yazilan, paylasilan);
        assert_eq!(kaynak.plane_bytes(0)[130], 6);

        // Kısa kaynak ve yetersiz hizalı adım reddedilir.
        let kisa = PlaneLayout::with_stride(3, 4, BitDepth::Eight, 128, 64).expect("yerleşim");
        assert!(FramePlane::from_shared(PlaneType::Y, kisa, kaynak, 0).is_none());
        assert!(PlaneLayout::with_stride(3, 2, BitDepth::Eight, 96, 64).is_none());
        assert!(PlaneLayout::with_stride(70, 2, BitDepth::Eight, 64, 64).is_none());
    }
    use crate::error::{Error, SizeStage};
    use crate::frame::BitDepth;

    #[test]
    fn duzlem_kimligi_sirasi() {
        assert_eq!(PlaneType::Y.index(), 0);
        assert_eq!(PlaneType::U.index(), 1);
        assert_eq!(PlaneType::V.index(), 2);
        assert!(!PlaneType::Y.is_chroma());
        assert!(PlaneType::U.is_chroma());
        assert!(PlaneType::V.is_chroma());
    }

    #[test]
    fn stride_hizalanir_ve_bayt_cinsindendir() {
        let layout =
            PlaneLayout::compute(100, 8, BitDepth::Eight, 64, 64).expect("yerleşim hesaplanmalı");
        assert_eq!(layout.row_bytes(), 100);
        assert_eq!(layout.stride(), 128, "100 bayt → 64'ün katı 128");
        assert_eq!(layout.row_padding(), 28);
        assert_eq!(layout.area(), 128 * 8);
        assert_eq!(layout.total(), 128 * 8 + 64);

        // 10-bit: stride **bayt** cinsindendir → 2 bayt/örnek.
        let ten_bit =
            PlaneLayout::compute(100, 8, BitDepth::Ten, 64, 64).expect("yerleşim hesaplanmalı");
        assert_eq!(ten_bit.row_bytes(), 200);
        assert_eq!(ten_bit.stride(), 256);
    }

    #[test]
    fn hizali_yerlesimde_dolgu_yok() {
        let layout =
            PlaneLayout::compute(64, 4, BitDepth::Eight, 64, 16).expect("yerleşim hesaplanmalı");
        assert_eq!(layout.stride(), 64);
        assert_eq!(layout.row_padding(), 0);
        assert_eq!(layout.total(), 64 * 4 + 16);
    }

    #[test]
    fn gecersiz_parametreler_reddedilir() {
        assert!(matches!(
            PlaneLayout::compute(0, 4, BitDepth::Eight, 64, 0),
            Err(Error::InvalidArgument(_))
        ));
        assert!(matches!(
            PlaneLayout::compute(4, 0, BitDepth::Eight, 64, 0),
            Err(Error::InvalidArgument(_))
        ));
        for bad_align in [0usize, 3, 6, 100] {
            assert!(
                matches!(
                    PlaneLayout::compute(4, 4, BitDepth::Eight, bad_align, 0),
                    Err(Error::InvalidArgument(_))
                ),
                "hizalama {bad_align} reddedilmeli"
            );
        }
    }

    #[test]
    fn tasma_her_asamada_yakalanir_ve_panik_yok() {
        // RowBytes: usize::MAX × 2
        assert_eq!(
            PlaneLayout::compute(usize::MAX, 1, BitDepth::Ten, 64, 0),
            Err(Error::SizeOverflow {
                stage: SizeStage::RowBytes,
                lhs: usize::MAX,
                rhs: 2,
            })
        );
        // Stride: row_bytes + (align - 1)
        assert_eq!(
            PlaneLayout::compute(usize::MAX, 1, BitDepth::Eight, 64, 0),
            Err(Error::SizeOverflow {
                stage: SizeStage::Stride,
                lhs: usize::MAX,
                rhs: 63,
            })
        );
        // PlaneArea: stride × height
        assert_eq!(
            PlaneLayout::compute(64, usize::MAX, BitDepth::Eight, 64, 0),
            Err(Error::SizeOverflow {
                stage: SizeStage::PlaneArea,
                lhs: 64,
                rhs: usize::MAX,
            })
        );
        // TotalAllocation: area + padding
        assert_eq!(
            PlaneLayout::compute(64, 1, BitDepth::Eight, 64, usize::MAX),
            Err(Error::SizeOverflow {
                stage: SizeStage::TotalAllocation,
                lhs: 64,
                rhs: usize::MAX,
            })
        );
    }

    #[test]
    fn duzlem_deposu_dogru_boyutta_ayrilir() {
        let plane = FramePlane::new(PlaneType::Y, 100, 8, BitDepth::Ten).expect("düzlem ayrılmalı");
        assert_eq!(plane.width(), 100);
        assert_eq!(plane.height(), 8);
        assert_eq!(plane.stride(), 256);
        assert_eq!(plane.sample_count(), 800);
        assert_eq!(plane.allocation_bytes(), 256 * 8 + 64);
        assert_eq!(plane.data().len(), plane.allocation_bytes());
        assert!(plane.data().iter().all(|&b| b == 0), "depo sıfırlanmalı");
    }

    #[test]
    fn satir_erisimi_sinirlari_korur() {
        let mut plane =
            FramePlane::new_aligned(PlaneType::U, 4, 2, BitDepth::Eight, 8, 8).expect("ayrılmalı");
        assert_eq!(plane.stride(), 8);
        assert_eq!(plane.row(0).map(<[u8]>::len), Some(4));
        assert_eq!(plane.row(1).map(<[u8]>::len), Some(4));
        assert_eq!(plane.row(2), None, "aralık dışı satır panik üretmemeli");

        if let Some(row) = plane.row_mut(1) {
            row.fill(9);
        }
        assert_eq!(plane.row(1), Some(&[9u8; 4][..]));
        assert_eq!(plane.row(0), Some(&[0u8; 4][..]));
    }

    #[test]
    fn cikti_duzlemi_gorunur_pikselleri_kopyalar_ve_dolguyu_sifirlar() {
        let cases: [(usize, usize, &[u8], &[u8]); 2] = [
            (2, 2, &[1, 2, 3, 4, 255], &[1, 2, 3, 4, 0, 0]),
            (
                4,
                3,
                &[1, 2, 255, 3, 4, 255],
                &[1, 2, 0, 0, 3, 4, 0, 0, 0, 0],
            ),
        ];
        for (align, stride, src, expected) in cases {
            for reuse in [false, true] {
                let layout = PlaneLayout::compute(2, 2, BitDepth::Eight, align, 2).unwrap();
                let dirty = alloc::vec![255; layout.total()];
                let plane = FramePlane::from_layout_with_pic(
                    PlaneType::Y,
                    layout,
                    dirty,
                    src,
                    stride,
                    reuse,
                )
                .unwrap();
                assert_eq!(plane.data(), expected);
            }
        }
    }

    #[test]
    fn tasmada_tahsis_yapilmaz() {
        assert!(FramePlane::new(PlaneType::Y, usize::MAX, 2, BitDepth::Twelve).is_err());
    }
}
