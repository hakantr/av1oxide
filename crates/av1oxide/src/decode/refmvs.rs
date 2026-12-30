//! Uzamsal hareket vektörü referans ızgarası — S2b.5.
//!
//! dav1d `src/refmvs.c` (salt-okunur referans @ `99f3354`) uzamsal yolunun
//! birebir karşılığı. Kapsam **yalnız uzamsal adaylardır**; temporal mv
//! (`save_tmvs`/`load_tmvs`, `use_ref_frame_mvs`) P15'tedir ve bu modülde
//! yoktur.
//!
//! ## Kaynak eşlemesi (dav1d @ `99f3354`)
//!
//! | Kural | dav1d satırı |
//! |---|---|
//! | `add_spatial_candidate` | `src/refmvs.c:42-86` |
//! | `scan_row` / `scan_col` | `src/refmvs.c:88-176` |
//! | `dav1d_refmvs_find` (uzamsal) | `src/refmvs.c:349-700` |
//! | tek referans yolu + kırpma | `src/refmvs.c:613-626` |
//! | `dav1d_refmvs_tile_sbrow_init` sınırları | `src/refmvs.c:682-712` |
//! | `splat_intrabc_mv` / `splat_intraref` | `src/decode.c:530-543`, `:562-574` |
//!
//! ## Tasarım notu: halka tampon yerine kare ızgarası
//!
//! dav1d `refmvs_frame.r` alanı, tile satırı başına 35 satırlık **halka
//! tampon** kullanır ve `rt->r[(by4 & 31) + 5]` ile adresler. Bu port,
//! davranışsal olarak eşdeğer olan **kare genişliğinde açık ızgara** kullanır
//! (4×4 blok başına bir kayıt). Taramalar `tile_row.start`/`tile_col.start`
//! ile sınırlandığından halka tamponun tuttuğu eski satırlar hiçbir zaman
//! okunmaz: bir bloğun üst/sol/sağ-üst adayları ya bu tile satırında daha
//! önce çözülmüştür ya da hiç okunmaz. `bs` alanı aday blok boyutunu taşır ve
//! `scan_row`/`scan_col` ilerlemesini belirler.
#![forbid(unsafe_code)]

use alloc::vec::Vec;

use crate::bitstream::frame_header::{
    FrameHeader, WarpedMotionParams, WarpedMotionType, get_poc_diff,
};
use crate::decode::refmvs_tmvs::{MfmvPlan, TemporalBlock, mv_projection_aralikta};
use crate::dsp::refmvs::RefmvsDsp;
use crate::tables::decode as t;

/// `INVALID_MV` (`src/refmvs.h:40`): `0x80008000` → `y = x = -32768`.
pub(crate) const INVALID_MV: i16 = i16::MIN;

/// `BLOCK_DIMENSIONS[bs][0..2]` (`bw4`, `bh4`), 256 girişli: aday taramasında `bs`
/// baytıyla sınır denetimsiz arama. Izgarada `bs < 22`; tablo dışı değer `1×1`
/// sayılır (tarama döngüleri ilerler, panik yok).
static BOYUT_WH: [[u8; 2]; 256] = {
    let mut tab = [[1u8; 2]; 256];
    let mut i = 0;
    while i < t::BLOCK_DIMENSIONS.len() {
        tab[i] = [t::BLOCK_DIMENSIONS[i][0], t::BLOCK_DIMENSIONS[i][1]];
        i += 1;
    }
    tab
};

#[inline(always)]
fn bw4_of(bs: u8) -> usize {
    usize::from(BOYUT_WH[usize::from(bs)][0])
}

#[inline(always)]
fn bh4_of(bs: u8) -> usize {
    usize::from(BOYUT_WH[usize::from(bs)][1])
}

/// `union mv` (`dav1d/headers.h`): `y` alt 16 bit, `x` üst 16 bit.
#[derive(Clone, Copy, Debug, Default, Eq)]
#[repr(C)]
pub struct Mv {
    /// Dikey bileşen (1/8 piksel).
    pub y: i16,
    /// Yatay bileşen (1/8 piksel).
    pub x: i16,
}

/// Eşitlik tek 32 bitlik karşılaştırmadır (`union mv.n`): türetilen alan alan
/// karşılaştırma bazı çağıranlarda vektör karşılaştırması + maske zincirine dönüşüyordu.
impl PartialEq for Mv {
    #[inline(always)]
    fn eq(&self, other: &Self) -> bool {
        self.n() == other.n()
    }
}

impl Mv {
    /// Sıfır vektör.
    pub const ZERO: Self = Self { y: 0, x: 0 };
    /// Geçersiz (intra) işareti.
    pub const INVALID: Self = Self {
        y: INVALID_MV,
        x: INVALID_MV,
    };

    /// `union mv.n` — paketlenmiş 32-bit karşılaştırma anahtarı.
    #[must_use]
    #[inline(always)]
    pub fn n(self) -> i32 {
        ((u32::from(self.x as u16) << 16) | u32::from(self.y as u16)) as i32
    }

    /// `mv.n == INVALID_MV`.
    #[must_use]
    pub fn is_invalid(self) -> bool {
        self == Self::INVALID
    }
}

/// `refmvs_block` (`src/refmvs.h:57-62`) — 4×4 blok başına bir kayıt.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct RefBlock {
    /// İki referans MV'si.
    pub mv: [Mv; 2],
    /// `[0] = 0: intra/intrabc, [1] = -1: tek referans`.
    pub ref_pair: [i8; 2],
    /// `enum BlockSize` — aday taramasında ilerleme adımı.
    pub bs: u8,
    /// `1 = globalmv+affine, 2 = newmv` (intrabc'de 0).
    pub mf: u8,
}

const _: () = assert!(core::mem::size_of::<Mv>() == 4 && core::mem::size_of::<RefBlock>() == 12);

/// `BS_8x8` — yazılmamış ızgara hücresinin güvenli varsayılan boyutu.
pub const BS_8X8: u8 = 4;

/// Yazılmamış ızgara hücresi: geçersiz MV, `ref_pair = [0, -1]`
/// (dav1d `refmvs_block` sıfır başlatması + `INVALID_MV`).
pub const INVALID_BLOCK: RefBlock = RefBlock {
    mv: [Mv::INVALID, Mv::INVALID],
    ref_pair: [0, -1],
    bs: BS_8X8,
    mf: 0,
};

impl Default for RefBlock {
    fn default() -> Self {
        INVALID_BLOCK
    }
}

/// `refmvs_candidate`.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Candidate {
    /// Aday MV çifti (`[0]` = ilk referans; compound'da `[1]` = ikinci).
    pub mv: [Mv; 2],
    /// Ağırlık.
    pub weight: i32,
}

/// Tile sınırları (`refmvs_tile.tile_row/tile_col`, 4×4 biriminde).
#[derive(Clone, Copy, Default)]
pub(crate) struct TileBounds {
    /// Tile satırı başlangıcı.
    pub row_start: usize,
    /// Tile satırı bitişi (kare yüksekliğine kırpılmış).
    pub row_end: usize,
    /// Tile sütunu başlangıcı.
    pub col_start: usize,
    /// Tile sütunu bitişi (kare genişliğine kırpılmış).
    pub col_end: usize,
}

/// `load_tmvs` penceresinin 8×8 satır sayısı.
const RP_PENCERE: usize = 16;

/// Kayan ızgarada ([`RefMvs::izgara_kaydir`]) çözülen SB satırının üstünde tutulan 4×4 satır sayısı:
/// en uzak aday satırı `by4 − 5`tir; `save_tmvs` 8×8 satırlarla adreslediği için çifttir.
const IZGARA_UST: usize = 6;

/// Kare genişliğinde uzamsal MV ızgarası + kare başına temporal durum.
pub(crate) struct RefMvs {
    /// F3c: `Dav1dRefmvsDSPContext` yuvaları (kurulum tablosunun kopyası).
    dsp: RefmvsDsp,
    pub(crate) grid: Vec<RefBlock>,
    pub(crate) iw4: usize,
    pub(crate) ih4: usize,
    pub(crate) x_base: usize,
    pub(crate) y_base: usize,
    pub(crate) stride: usize,
    /// Tanılama: çözülen kare sırası (`dav1d` `dav1d_decode_frame` sırası).
    /// Yalnız `AV1OXIDE_REFMVS_TRACE` açıkken okunur.
    frame: u32,
    /// Tanılama: kare içi çağrı sırası.
    seq: core::sync::atomic::AtomicU32,
    /// `rf->sign_bias[7]` — `poc_diff > 0` (`refmvs.c:879-887`).
    sign_bias: [u8; 7],
    /// `rf->mfmv_sign[7]` — `poc_diff < 0`; `save_tmvs` filtresi.
    mfmv_sign: [u8; 7],
    /// `rf->pocdiff[7]` — `iclip(get_poc_diff(poc, ref_poc), -31, 31)`.
    pocdiff: [i8; 7],
    /// `rf->use_ref_frame_mvs` (türetilmiş: `n_mfmvs > 0`).
    use_ref_frame_mvs: bool,
    /// `frm_hdr->use_ref_frame_mvs` — `globalmv_ctx` başlangıç değeri
    /// (`refmvs.c:400`); türetilmiş alandan **farklıdır**.
    hdr_use_ref_frame_mvs: bool,
    /// `rf->rp_proj` — geçerli karenin projeksiyonu (tam kare, 8×8; paralel tile'lar arasında sıfır-kopya paylaşılır).
    /// ST kare düzeninde yalnız çözülen 16 satırlık penceredir ([`Self::rp_pencere_kur`]).
    pub(crate) rp_proj: alloc::sync::Arc<Vec<TemporalBlock>>,
    /// `rp_proj`un ilk satırının kare içindeki 8×8 satır numarası (tam karede 0). En yüksek karede
    /// 8192 satır vardır; `u16` yapının dolgusuna sığar, kare çözücünün yerleşimi değişmez.
    rp_taban: u16,
    /// Tembel (pencere pencere) projeksiyon: doluysa `rp_proj` boştur ve okuyucular bunu kullanır.
    rp_tembel: Option<alloc::sync::Arc<crate::decode::refmvs_tembel::RpTembel>>,
    /// `rf->rp_stride`.
    rp_stride: usize,
    /// `frm_hdr->gmv[7]`.
    gmv: [WarpedMotionParams; 7],
    /// `frm_hdr->hp`.
    hp: bool,
    /// `frm_hdr->force_integer_mv`.
    force_integer_mv: bool,
    /// `rf->n_mfmvs`, `mfmv_ref`, `mfmv_ref2cur`, `mfmv_ref2ref`.
    mfmv: MfmvPlan,
}

/// Temporal MV haritasının SB satırı yükleme/kaydetme noktası: tek iş parçacıklı yolların (eski
/// karo sıralı yol ve ST kare düzeni) tek mekanizması (dav1d `decode.c:3249-3252` `load_tmvs`,
/// `2766` / `3258-3261` `dav1d_refmvs_save_tmvs`). Kayıt karo SB satırı bitince, ızgara
/// önbellekte sıcakken yapılır; kare sonunda tüm ızgarayı soğuk okumak gerekmez.
pub(crate) struct TmvsSatir<'r, 'o> {
    /// Tamamlanmış referans haritaları (`None`: bu karede SB satırı yüklemesi yok).
    #[cfg_attr(
        not(all(feature = "std", not(target_arch = "wasm32"))),
        allow(dead_code)
    )]
    kaynak: Option<[Option<&'r [TemporalBlock]>; 7]>,
    /// Kare `tmvs` haritası (varsayılanla doldurulmuş) ve öğe adımı (`None`: kayıt yok).
    hedef: Option<(&'o mut [TemporalBlock], usize)>,
    /// SB satırının 8×8 satır sayısı.
    sb8: usize,
    /// Yapılan (karo sütunu, SB satırı) kaydı sayısı.
    kayit: usize,
}

impl<'r, 'o> TmvsSatir<'r, 'o> {
    /// `sb8`: SB satırının 8×8 satır sayısı (SB64'te 8, SB128'de 16).
    pub(crate) fn new(
        kaynak: Option<[Option<&'r [TemporalBlock]>; 7]>,
        hedef: Option<(&'o mut [TemporalBlock], usize)>,
        sb8: usize,
    ) -> Self {
        Self {
            kaynak,
            hedef,
            sb8,
            kayit: 0,
        }
    }

    /// SB satırı `sby` çözülmeden önce: satır 16'lık bir pencerenin başıysa o pencereyi yükler
    /// (SB64'te iki SB satırı, SB128'de bir; `load_tmvs` sözleşmesi hizalı pencere ister).
    #[cfg(all(feature = "std", not(target_arch = "wasm32")))]
    pub(crate) fn yukle(&self, refmvs: &mut RefMvs, sby: usize) {
        let r0 = sby * self.sb8;
        if let Some(kaynak) = self.kaynak.as_ref()
            && r0.is_multiple_of(16)
        {
            refmvs.load_temporal_pencere(kaynak, r0 / 16);
        }
    }

    /// SB satırı `sby`nin `[col_start4, col_end4)` (4×4 birimi) sütunları çözüldü: bu bölgenin
    /// temporal MV'leri kaydedilir. Kayıt yoksa hiçbir şey yapmaz.
    #[inline]
    pub(crate) fn kaydet(
        &mut self,
        refmvs: &RefMvs,
        sby: usize,
        col_start4: usize,
        col_end4: usize,
    ) {
        if let Some((out, stride)) = self.hedef.as_mut() {
            self.kayit += 1;
            let r0 = sby * self.sb8;
            if let Some(dilim) = out.get_mut(r0 * *stride..) {
                refmvs.save_temporal_bolge(
                    dilim,
                    *stride,
                    r0,
                    r0 + self.sb8,
                    col_start4 >> 1,
                    col_end4 >> 1,
                );
            }
        }
    }

    /// `hedef` varsayılanla doldurulmamış, önceki kareden kalan haritaysa: SB satırı `sby`nin
    /// [`Self::kaydet`]in yazmayacağı hücrelerini temizler (`save_tmvs` kare genişliğindeki hücrelerin
    /// hepsini yazar, sağ dolguyu yazmaz).
    #[cfg_attr(
        not(all(feature = "std", not(target_arch = "wasm32"))),
        allow(dead_code)
    )]
    pub(crate) fn temizle(&mut self, refmvs: &RefMvs, sby: usize) {
        let Some((out, stride)) = self.hedef.as_mut() else {
            return;
        };
        let yazilan = if refmvs.grid.is_empty() {
            0
        } else {
            refmvs.iw4 >> 1
        };
        let satirlar = out.chunks_mut((*stride).max(1)).skip(sby * self.sb8);
        for satir in satirlar.take(self.sb8) {
            if let Some(dolgu) = satir.get_mut(yazilan..) {
                dolgu.fill(TemporalBlock::default());
            }
        }
    }

    /// SB satırları sırayla kaydedilen, varsayılanla doldurulmamış haritayı bitirir: kaydedilmemiş
    /// satır kaldıysa (kayıt sayısı `beklenen`den az) varsayılanla doldurur.
    #[cfg_attr(
        not(all(feature = "std", not(target_arch = "wasm32"))),
        allow(dead_code)
    )]
    pub(crate) fn kalani_temizle(self, beklenen: usize) {
        if let Some((out, stride)) = self.hedef
            && self.kayit != beklenen
            && let Some(kalan) = out.get_mut(self.kayit * self.sb8 * stride..)
        {
            kalan.fill(TemporalBlock::default());
        }
    }

    /// Kaydı bitirir: `beklenen` kadar (karo sütunu × SB satırı) kayıt yapılmadıysa (ör. karo
    /// verisi SB satırları bitmeden sonlandı) tüm kare kaydedilir.
    pub(crate) fn tamamla(self, refmvs: &RefMvs, beklenen: usize) {
        if let Some((out, stride)) = self.hedef
            && self.kayit != beklenen
        {
            refmvs.save_temporal(out, stride);
        }
    }
}

impl RefMvs {
    /// Kare boyutlarına göre (8 piksele yuvarlanmış) ızgara kurar.
    #[cfg(test)]
    pub(crate) fn new(
        width: usize,
        height: usize,
        dsp: RefmvsDsp,
        butce: &crate::frame::butce::Butce,
    ) -> crate::error::Result<Self> {
        Self::new_with_reuse(width, height, dsp, Vec::new(), butce)
    }

    /// `Key` / `Intra` (`!allow_intrabc`) karelerde tam `iw4 × ih4` ızgarası
    /// ayırmadan hafif `RefMvs` kabuğu kurar.
    pub(crate) fn new_empty(width: usize, height: usize, dsp: RefmvsDsp) -> Self {
        let iw4 = ((width + 7) >> 3) << 1;
        let ih4 = ((height + 7) >> 3) << 1;
        Self {
            dsp,
            grid: Vec::new(),
            iw4,
            ih4,
            x_base: 0,
            y_base: 0,
            stride: iw4,
            frame: 0,
            seq: core::sync::atomic::AtomicU32::new(0),
            sign_bias: [0; 7],
            mfmv_sign: [0; 7],
            pocdiff: [0; 7],
            use_ref_frame_mvs: false,
            hdr_use_ref_frame_mvs: false,
            rp_proj: alloc::sync::Arc::new(Vec::new()),
            rp_taban: 0,
            rp_tembel: None,
            rp_stride: 0,
            gmv: [WarpedMotionParams::default(); 7],
            hp: false,
            force_integer_mv: false,
            mfmv: MfmvPlan::default(),
        }
    }

    /// Havuzdan geri dönüştürülmüş `old_grid` varsa kapasitesi eşleştiğinde
    /// yeniden kullanarak `RefMvs` kurar (`F8b-1`).
    pub(crate) fn new_with_reuse(
        width: usize,
        height: usize,
        dsp: RefmvsDsp,
        old_grid: Vec<RefBlock>,
        butce: &crate::frame::butce::Butce,
    ) -> crate::error::Result<Self> {
        use crate::error::{Error, SizeStage};
        let w_plus = width.checked_add(7).ok_or(Error::SizeOverflow {
            stage: SizeStage::Stride,
            lhs: width,
            rhs: 7,
        })?;
        let h_plus = height.checked_add(7).ok_or(Error::SizeOverflow {
            stage: SizeStage::Stride,
            lhs: height,
            rhs: 7,
        })?;
        let iw4 = (w_plus >> 3).checked_mul(2).ok_or(Error::SizeOverflow {
            stage: SizeStage::Stride,
            lhs: w_plus >> 3,
            rhs: 2,
        })?;
        let ih4 = (h_plus >> 3).checked_mul(2).ok_or(Error::SizeOverflow {
            stage: SizeStage::Stride,
            lhs: h_plus >> 3,
            rhs: 2,
        })?;
        let len = iw4.checked_mul(ih4).ok_or(Error::SizeOverflow {
            stage: SizeStage::PlaneArea,
            lhs: iw4,
            rhs: ih4,
        })?;
        // Kare ızgarası her karede baştan doldurulmaz (dav1d halkası da
        // temizlenmez): okunan her hücre bu karede, okunmadan önce `splat` ile
        // yazılır; ızgara dışı erişim `block_at`'te geçersiz bloktur.
        let grid = butce.reuse_vec_kirli(old_grid, len, INVALID_BLOCK)?;
        Ok(Self {
            dsp,
            grid,
            iw4,
            ih4,
            x_base: 0,
            y_base: 0,
            stride: iw4,
            frame: 0,
            seq: core::sync::atomic::AtomicU32::new(0),
            sign_bias: [0; 7],
            mfmv_sign: [0; 7],
            pocdiff: [0; 7],
            use_ref_frame_mvs: false,
            hdr_use_ref_frame_mvs: false,
            rp_proj: alloc::sync::Arc::new(Vec::new()),
            rp_taban: 0,
            rp_tembel: None,
            rp_stride: 0,
            gmv: [WarpedMotionParams::default(); 7],
            hp: false,
            force_integer_mv: false,
            mfmv: MfmvPlan::default(),
        })
    }

    /// [`Self::fork_for_tile`]in `need_grid` ile ayıracağı ızgara baytı (havuzdan dönen ızgara
    /// aynı uzunlukta kullanılır); kare ızgara boyutu `(iw4, ih4)` başlıktan verilir.
    #[cfg(all(feature = "std", not(target_arch = "wasm32")))]
    pub(crate) fn karo_izgara_bayti_geo(iw4: usize, ih4: usize, tile: TileBounds) -> usize {
        let s = tile
            .col_end
            .min(iw4)
            .saturating_sub(tile.col_start.min(iw4))
            .max(32);
        let rows = tile
            .row_end
            .min(ih4)
            .saturating_sub(tile.row_start.min(ih4))
            .max(32);
        s.saturating_mul(rows)
            .saturating_mul(core::mem::size_of::<RefBlock>())
    }

    /// Salt okunur temporal projeksiyonu paylaşır ve karo ızgarasını geçersiz
    /// bloklarla başlatır. Kapasitesi uygunsa geri dönen ızgarayı kullanır.
    pub(crate) fn fork_for_tile(
        &self,
        tile: TileBounds,
        need_grid: bool,
        mut grid: Vec<RefBlock>,
    ) -> crate::error::Result<Self> {
        use crate::error::{Error, SizeStage};
        let (grid, x_base, y_base, stride) = if need_grid {
            let x0 = tile.col_start.min(self.iw4);
            let y0 = tile.row_start.min(self.ih4);
            let x1 = tile.col_end.min(self.iw4);
            let y1 = tile.row_end.min(self.ih4);
            let s = x1.saturating_sub(x0).max(32);
            let rows = y1.saturating_sub(y0).max(32);
            let len = s.checked_mul(rows).ok_or(Error::SizeOverflow {
                stage: SizeStage::PlaneArea,
                lhs: s,
                rhs: rows,
            })?;
            if grid.len() == len {
                // Havuzdan dönen aynı boyutlu ızgara baştan doldurulmaz: kare ızgarası
                // gibi, okunan her hücre bu karede okunmadan önce `splat` ile yazılır.
            } else if (len..=len.saturating_mul(2)).contains(&grid.capacity()) {
                grid.clear();
                grid.resize(len, INVALID_BLOCK);
            } else {
                drop(grid);
                grid = crate::frame::butce::dolu_vec(len, INVALID_BLOCK)?;
            }
            (grid, x0, y0, s)
        } else {
            (Vec::new(), 0, 0, 0)
        };
        Ok(Self {
            dsp: self.dsp,
            grid,
            iw4: self.iw4,
            ih4: self.ih4,
            x_base,
            y_base,
            stride,
            frame: self.frame,
            seq: core::sync::atomic::AtomicU32::new(0),
            sign_bias: self.sign_bias,
            mfmv_sign: self.mfmv_sign,
            pocdiff: self.pocdiff,
            use_ref_frame_mvs: self.use_ref_frame_mvs,
            hdr_use_ref_frame_mvs: self.hdr_use_ref_frame_mvs,
            rp_proj: alloc::sync::Arc::clone(&self.rp_proj),
            rp_taban: self.rp_taban,
            rp_tembel: self.rp_tembel.clone(),
            rp_stride: self.rp_stride,
            gmv: self.gmv,
            hp: self.hp,
            force_integer_mv: self.force_integer_mv,
            mfmv: self.mfmv,
        })
    }

    /// Kareyi SB satırı sırasıyla çözen tek iş parçacıklı düzen: `by` (4×4 birimi) satırında başlayan SB
    /// satırı çözülmeden önce ızgarayı oraya kaydırır. Üstteki [`IZGARA_UST`] satır başa taşınır,
    /// SB satırı onların altına yazılır: kare boyunca aynı 22 (SB128'de 38) satır kullanılır ve
    /// önbellekte kalır (4K'da 6,2 MB yerine 0,25–0,45 MB). Hücre erişimleri `y_base`e göre olduğundan
    /// değişmez.
    ///
    /// Çağıran, temporal MV'leri SB satırı biter bitmez kaydetmelidir ([`TmvsSatir::kaydet`]); kare sonu
    /// kaydı ([`Self::save_temporal`]) kayan ızgarada geçersizdir. Ayırma tam kare boyunda kalır.
    #[cfg_attr(
        not(all(feature = "std", not(target_arch = "wasm32"))),
        allow(dead_code)
    )]
    pub(crate) fn izgara_kaydir(&mut self, by: usize) {
        let taban = by.saturating_sub(IZGARA_UST);
        if taban <= self.y_base {
            return;
        }
        let ilk = (taban - self.y_base) * self.stride;
        let son = (by - self.y_base) * self.stride;
        if son <= self.grid.len() {
            self.grid.copy_within(ilk..son, 0);
        }
        self.y_base = taban;
    }

    /// Bir 4×4 hücrenin ızgara kaydı (`find_matching_ref` için).
    #[must_use]
    pub(crate) fn block_at(&self, x: usize, y: usize) -> RefBlock {
        if x >= self.iw4 || y >= self.ih4 || x < self.x_base || y < self.y_base {
            return INVALID_BLOCK;
        }
        self.grid[(y - self.y_base) * self.stride + (x - self.x_base)]
    }

    /// [`Self::block_at`] ile aynı hücre; konumun ızgara içinde olduğu çağıranca
    /// kanıtlıdır (aynı karo içinde, kare sınırının içinde). Aralık denetimi yoktur;
    /// yanlış konum yine de dilim indeks denetimine takılır (bellek güvenliği korunur).
    #[must_use]
    #[inline(always)]
    pub(crate) fn block_in_tile(&self, x: usize, y: usize) -> RefBlock {
        self.grid[y.wrapping_sub(self.y_base) * self.stride + x.wrapping_sub(self.x_base)]
    }

    /// `dav1d_refmvs_init_frame` (`refmvs.c:833-931`) — temporal durum.
    ///
    /// `ref_poc[i]` = `f->refpoc[i]` (7 referansın `frame_offset`'ı),
    /// `ref_ref_poc[i][j]` = `i` referansının `refpoc[j]`'si,
    /// `ref_tmvs[i]` = `i` referansının kaydedilmiş 8×8 MV ızgarası (yoksa
    /// `None`; boyut uyuşmazlığı çağıranın sorumluluğundadır).
    #[allow(clippy::needless_range_loop, clippy::too_many_arguments)]
    pub(crate) fn init_frame(
        &mut self,
        hdr: &FrameHeader,
        order_hint_n_bits: u8,
        ref_poc: &[u8; 7],
        ref_ref_poc: &[[u8; 7]; 7],
        ref_tmvs: &[Option<&[TemporalBlock]>; 7],
        old_rp_proj: Vec<TemporalBlock>,
        rp_tembel: bool,
        butce: &crate::frame::butce::Butce,
    ) -> crate::error::Result<()> {
        self.hp = hdr.hp;
        self.force_integer_mv = hdr.force_integer_mv;
        self.hdr_use_ref_frame_mvs = hdr.use_ref_frame_mvs;
        self.gmv = hdr.gmv;
        let poc = i32::from(hdr.frame_offset);
        for i in 0..7 {
            let d = get_poc_diff(order_hint_n_bits, i32::from(ref_poc[i]), poc);
            self.sign_bias[i] = u8::from(d > 0);
            self.mfmv_sign[i] = u8::from(d < 0);
            self.pocdiff[i] =
                get_poc_diff(order_hint_n_bits, poc, i32::from(ref_poc[i])).clamp(-31, 31) as i8;
        }

        // `rp_stride`, kare genişliği 128'e hizalanmış 8×8 sütun sayısıdır.
        self.rp_stride = ((hdr.width[0] as usize + 127) & !127) >> 3;
        let ih8 = (hdr.height as usize + 7) >> 3;
        self.rp_tembel = None;
        if rp_tembel {
            // Tembel projeksiyon (`tembel_kur`): toplam bayt istekli yüklemeyle aynı kare başında deftere
            // yazılır; pencereler yüklenirken ayrıca yazılmaz ve tampon ayrılmaz.
            let bayt = (self.rp_stride * ih8.max(1))
                .checked_mul(core::mem::size_of::<TemporalBlock>())
                .ok_or(crate::error::Error::SizeOverflow {
                    stage: crate::error::SizeStage::PlaneArea,
                    lhs: self.rp_stride,
                    rhs: ih8,
                })?;
            butce.ayir(bayt)?;
            drop(old_rp_proj);
            self.rp_proj = alloc::sync::Arc::new(Vec::new());
        } else {
            self.rp_proj = alloc::sync::Arc::new(butce.reuse_vec(
                old_rp_proj,
                self.rp_stride * ih8.max(1),
                TemporalBlock::default(),
            )?);
        }

        // Temporal MV kurulumu (`refmvs.c:889-931`).
        let mut plan = MfmvPlan::default();
        if hdr.use_ref_frame_mvs && order_hint_n_bits != 0 {
            let has = |i: usize| ref_tmvs[i].is_some();
            let diff = |a: u8, b: i32| get_poc_diff(order_hint_n_bits, i32::from(a), b);
            let mut total = 2usize;
            if has(0) && ref_ref_poc[0][6] != ref_poc[3] {
                plan.mfmv_ref[plan.n_mfmvs] = 0;
                plan.n_mfmvs += 1;
                total = 3;
            }
            if has(4) && diff(ref_poc[4], poc) > 0 {
                plan.mfmv_ref[plan.n_mfmvs] = 4;
                plan.n_mfmvs += 1;
            }
            if has(5) && diff(ref_poc[5], poc) > 0 {
                plan.mfmv_ref[plan.n_mfmvs] = 5;
                plan.n_mfmvs += 1;
            }
            if plan.n_mfmvs < total && has(6) && diff(ref_poc[6], poc) > 0 {
                plan.mfmv_ref[plan.n_mfmvs] = 6;
                plan.n_mfmvs += 1;
            }
            if plan.n_mfmvs < total && has(1) {
                plan.mfmv_ref[plan.n_mfmvs] = 1;
                plan.n_mfmvs += 1;
            }
            for n in 0..plan.n_mfmvs {
                let r = usize::from(plan.mfmv_ref[n]);
                let rpoc = i32::from(ref_poc[r]);
                let diff1 = get_poc_diff(order_hint_n_bits, rpoc, poc);
                if diff1.abs() > 31 {
                    plan.mfmv_ref2cur[n] = crate::decode::refmvs_tmvs::INVALID_REF2CUR;
                } else {
                    plan.mfmv_ref2cur[n] = if r < 4 { -diff1 } else { diff1 } as i8;
                    for m in 0..7 {
                        let rrpoc = i32::from(ref_ref_poc[r][m]);
                        let diff2 = get_poc_diff(order_hint_n_bits, rpoc, rrpoc);
                        // dav1d `refmvs.c:924-926`: `(unsigned) diff2 > 31U`
                        // **negatif** farkı da eler (unsigned karşılaştırma).
                        // `unsigned_abs()` kullanmak -N'i geçirir ve
                        // `mfmv_ref2ref` 251 gibi geçersiz bir `den` üretir.
                        plan.mfmv_ref2ref[n][m] = if (diff2 as u32) > 31 { 0 } else { diff2 as u8 };
                    }
                }
            }
        }
        self.mfmv = plan;
        self.use_ref_frame_mvs = plan.n_mfmvs > 0;
        Ok(())
    }

    /// ST kare düzeni (`init_frame(.., rp_tembel = true, ..)`'den sonra; bütün projeksiyonun baytı orada
    /// deftere yazılmıştır): `rp_proj` tam kare yerine tek 16 satırlık penceredir. Pencereler SB satırı
    /// sırasıyla yüklenir ve birbirinin üstüne yazılır ([`Self::load_temporal_pencere`]).
    #[cfg_attr(
        not(all(feature = "std", not(target_arch = "wasm32"))),
        allow(dead_code)
    )]
    #[inline(never)]
    pub(crate) fn rp_pencere_kur(&mut self) -> crate::error::Result<()> {
        if !self.use_ref_frame_mvs {
            return Ok(());
        }
        let n = self.rp_stride * RP_PENCERE;
        let mut pencere: Vec<TemporalBlock> = Vec::new();
        pencere
            .try_reserve_exact(n)
            .map_err(|_| crate::error::Error::AllocationFailed {
                requested: n.saturating_mul(core::mem::size_of::<TemporalBlock>()),
            })?;
        pencere.extend(core::iter::repeat_n(TemporalBlock::default(), n));
        self.rp_proj = alloc::sync::Arc::new(pencere);
        Ok(())
    }

    /// Tembel projeksiyonu kurar (`init_frame(.., rp_tembel = true, ..)`'den sonra): kaynaklar referans
    /// tmvs ızgaralarıdır, `ilerlemeli[i]` kurulum anında bitmemiş olanları işaretler.
    pub(crate) fn tembel_kur(
        &mut self,
        kaynak: [Option<alloc::sync::Arc<crate::decode::progress::TmvsShared>>; 7],
        ilerlemeli: [bool; 7],
        iptal: alloc::sync::Arc<core::sync::atomic::AtomicBool>,
    ) {
        if !self.use_ref_frame_mvs {
            return;
        }
        let ih8 = (self.ih4 >> 1).max(1);
        self.rp_tembel = Some(alloc::sync::Arc::new(
            crate::decode::refmvs_tembel::RpTembel::yeni(
                self.rp_stride,
                self.iw4 >> 1,
                ih8,
                self.dsp.load_tmvs,
                self.mfmv,
                kaynak,
                ilerlemeli,
                iptal,
            ),
        ));
    }

    /// Tembel projeksiyonda 8×8 satırlar `[a, b)` için pencereleri yükler (istekli kipte işlevsiz).
    #[cfg_attr(
        not(all(feature = "std", not(target_arch = "wasm32"))),
        allow(dead_code)
    )]
    pub(crate) fn rp_pencere_hazirla(
        &self,
        a: usize,
        b: usize,
    ) -> core::result::Result<(), crate::decode::progress::Iptal> {
        match &self.rp_tembel {
            Some(t) => t.hazirla(a, b),
            None => Ok(()),
        }
    }

    /// Tembel projeksiyon (kareler arası hat; bitmemiş referans varken).
    #[cfg_attr(
        not(all(feature = "std", not(target_arch = "wasm32"))),
        allow(dead_code)
    )]
    pub(crate) fn tembel(&self) -> Option<&crate::decode::refmvs_tembel::RpTembel> {
        self.rp_tembel.as_deref()
    }

    /// Tembel pencere yükleme hatası oldu mu?
    #[cfg_attr(
        not(all(feature = "std", not(target_arch = "wasm32"))),
        allow(dead_code)
    )]
    pub(crate) fn rp_basarisiz(&self) -> bool {
        self.rp_tembel.as_ref().is_some_and(|t| t.basarisiz())
    }

    /// `rp_proj[idx]` (kare dışı indeks varsayılan; tembel kipte pencere gerekirse yüklenir).
    #[cfg(all(test, feature = "std"))]
    #[inline(always)]
    fn rp_hucre(&self, idx: usize) -> TemporalBlock {
        match &self.rp_tembel {
            Some(t) => t.hucre(idx),
            None => self.rp_proj.get(idx).copied().unwrap_or_default(),
        }
    }

    /// `load_tmvs` (`refmvs.c:719-790`) — kare başına bir kez, bütün satırlar.
    ///
    /// Tek tile satırı kullandığımız için projeksiyon tamponu tam karedir;
    /// 16 satırlık pencereler sırayla doldurulur (dav1d `tile_row_idx = 0`).
    pub(crate) fn load_temporal(
        &mut self,
        refs: &[Option<&[TemporalBlock]>; 7],
        pool: Option<&crate::thread::WorkerPool>,
    ) {
        if !self.use_ref_frame_mvs {
            return;
        }
        {
            static CALL: core::sync::atomic::AtomicU32 = core::sync::atomic::AtomicU32::new(0);
            let call = CALL.fetch_add(1, core::sync::atomic::Ordering::Relaxed);
            trace::maybe_dump_refs(call, refs, self.rp_stride, self.iw4 >> 1);
        }
        let rp_stride = self.rp_stride;
        let iw8 = self.iw4 >> 1;
        let load = self.dsp.load_tmvs;
        let mfmv = self.mfmv;
        let rp_proj = alloc::sync::Arc::make_mut(&mut self.rp_proj);
        let ih8 = rp_proj.len() / rp_stride.max(1);
        // 16 satırlık pencereler birbirinden bağımsızdır (her pencere kendi
        // dilimine yazar, kaynaklar salt okunur): büyük karelerde paralel.
        #[cfg(all(feature = "std", not(target_arch = "wasm32")))]
        if let Some(pool) = pool
            && rp_stride > 0
            && ih8 >= 64
        {
            let guard = pool.acquire_scope_workers(pool.n_threads().saturating_sub(1));
            if guard.total_threads() > 1 {
                let mut jobs: Vec<(usize, &mut [TemporalBlock])> = Vec::new();
                let mut rem: &mut [TemporalBlock] = &mut rp_proj[..];
                let mut row = 0usize;
                while row < ih8 {
                    let end = (row + 16).min(ih8);
                    let take = if end >= ih8 {
                        rem.len()
                    } else {
                        (end - row) * rp_stride
                    };
                    let (a, b) = rem.split_at_mut(take);
                    rem = b;
                    jobs.push((row, a));
                    row = end;
                }
                jobs.reverse();
                let queue = crate::sync::Mutex::new(jobs);
                let run = || loop {
                    let Some((row, win)) = queue.lock().pop() else {
                        break;
                    };
                    let end = (row + 16).min(ih8);
                    crate::dsp::profil_olc!(
                        RefmvsLoadTmvs,
                        load(
                            win,
                            rp_stride,
                            iw8,
                            ih8.max(1),
                            &mfmv,
                            refs,
                            0,
                            0,
                            iw8,
                            row,
                            end,
                        )
                    );
                };
                let n_spawn = guard.total_threads().saturating_sub(1);
                let panicked = pool.scoped_run(n_spawn, &run);
                drop(queue);
                drop(guard);
                assert!(!panicked, "load_temporal işçisi panikledi");
                return;
            }
        }
        let _ = pool;
        let mut row = 0usize;
        while row < ih8 {
            let end = (row + 16).min(ih8);
            // `load_tmvs` 16 satırlık **pencere** yazar (`(py & 15)`); tam
            // kare tamponunda pencere başını dilime kaydırarak mutlak satıra
            // eşleriz. Aksi hâlde 16. satırdan sonrası 0..15'e yazılırdı.
            let base = row * rp_stride;
            // dav1d iş parçacıksız yolda `col_start8=0`,
            // `col_end8 = bw >> 1` verir (`decode.c:3227-3228`); `iw8` de
            // kare genişliğidir — hizalı `rp_stride` **değildir**.
            crate::dsp::profil_olc!(
                RefmvsLoadTmvs,
                load(
                    &mut rp_proj[base..],
                    rp_stride,
                    iw8,
                    ih8.max(1),
                    &mfmv,
                    refs,
                    0,
                    0,
                    iw8,
                    row,
                    end,
                )
            );
            row = end;
        }
    }

    /// [`Self::load_temporal`]'ın tek pencere sürümü (dav1d `dav1d_decode_frame_main`,
    /// `decode.c:3249-3252`, SB satırı başına `load_tmvs`): yalnız `pencere`nin 16 satırı
    /// (8×8 satırlar `[16·pencere, 16·pencere + 16)`) projekte edilir. Pencereler birbirinden
    /// bağımsızdır (her çağrı yalnız kendi satırlarını geçersiz kılar, projeksiyon 8 satırlık hizalı
    /// bandı aşmaz): pencereler sırayla yüklendiğinde tam kare yüklemesiyle aynı `rp_proj` oluşur.
    ///
    /// Pencere 16 satıra hizalıdır: `load_tmvs` sözleşmesi (`load_tmvs_sozlesmesi`) hizasız
    /// başlangıçta 16 satırlık pencere ister; kare sonundaki kısa pencerede 8'e hizalı başlangıç
    /// sözleşmeyi bozar ve yükleme **hiç yapılmaz** (skaler devir de sözleşmeye bakar).
    ///
    /// Tek pencerelik `rp_proj`da ([`Self::rp_pencere_kur`]) yeni pencere öncekinin üstüne yazılır; kısa
    /// son pencerenin kare dışı satırları tam karedeki gibi varsayılan okunur. `load_tmvs` geçersiz
    /// hücrenin yalnız vektörünü yazar: `ref_` önceki pencereden kalabilir ve okunmaz
    /// ([`paketle_hucre`]).
    #[cfg(all(feature = "std", not(target_arch = "wasm32")))]
    pub(crate) fn load_temporal_pencere(
        &mut self,
        refs: &[Option<&[TemporalBlock]>; 7],
        pencere: usize,
    ) {
        if !self.use_ref_frame_mvs {
            return;
        }
        let row0 = pencere * 16;
        let row1 = row0 + 16;
        if row0 == 0 {
            static CALL: core::sync::atomic::AtomicU32 = core::sync::atomic::AtomicU32::new(0);
            let call = CALL.fetch_add(1, core::sync::atomic::Ordering::Relaxed);
            trace::maybe_dump_refs(call, refs, self.rp_stride, self.iw4 >> 1);
        }
        let rp_stride = self.rp_stride;
        let iw8 = self.iw4 >> 1;
        let load = self.dsp.load_tmvs;
        let mfmv = self.mfmv;
        let rp_proj = alloc::sync::Arc::make_mut(&mut self.rp_proj);
        let ih8 = (self.ih4 >> 1).max(1);
        let row1 = row1.min(ih8);
        if rp_stride == 0 || row0 >= row1 {
            return;
        }
        // `load_tmvs` 16 satırlık pencereye yazar: dilim pencere başından verilir (bkz.
        // `load_temporal`).
        let base = if rp_proj.len() < rp_stride * ih8 {
            self.rp_taban = row0 as u16;
            if let Some(kare_disi) = rp_proj.get_mut((row1 - row0) * rp_stride..) {
                kare_disi.fill(TemporalBlock::default());
            }
            0
        } else {
            row0 * rp_stride
        };
        crate::dsp::profil_olc!(
            RefmvsLoadTmvs,
            load(
                &mut rp_proj[base..],
                rp_stride,
                iw8,
                ih8.max(1),
                &mfmv,
                refs,
                0,
                0,
                iw8,
                row0,
                row1,
            )
        );
    }

    /// [`Self::load_temporal`]'ın ilerlemeli referans sürümü: her 16 satırlık pencere için,
    /// pencerede kullanılan referansların temporal ızgarasında pencere sonuna kadar olan 8×8
    /// satırlar kesinleşene dek bekler (dav1d `load_tmvs` + `entropy_progress`), sonra yalnız
    /// kesinleşmiş önek dilimleriyle projeksiyonu yapar. Tek iş parçacığında sırayla çalışır
    /// (bekleyen işçiler havuzu tutmasın). `refs[i]`, `Some` iken referansın varlığını bildirir;
    /// `pg[i]` doluysa gerçek (ilerlemeli) ızgaradır, değilse `refs[i]` tamamlanmış dilimdir.
    pub(crate) fn load_temporal_ilerlemeli(
        &mut self,
        refs: &[Option<&[TemporalBlock]>; 7],
        pg: &[Option<&crate::decode::progress::TmvsShared>; 7],
        cancel: &core::sync::atomic::AtomicBool,
    ) -> core::result::Result<(), crate::decode::progress::Iptal> {
        if !self.use_ref_frame_mvs {
            return Ok(());
        }
        let rp_stride = self.rp_stride;
        let iw8 = self.iw4 >> 1;
        let load = self.dsp.load_tmvs;
        let mfmv = self.mfmv;
        let rp_proj = alloc::sync::Arc::make_mut(&mut self.rp_proj);
        let ih8 = rp_proj.len() / rp_stride.max(1);
        let mut row = 0usize;
        while row < ih8 {
            let end = (row + 16).min(ih8);
            let mut win_refs: [Option<&[TemporalBlock]>; 7] = *refs;
            for &mref in mfmv.mfmv_ref.iter().take(mfmv.n_mfmvs.min(3)) {
                let r = usize::from(mref);
                if let Some(Some(t)) = pg.get(r) {
                    // Pencere satırları `[row, end)`: kaynak da aynı satırlardan okunur.
                    let t0 = crate::decode::zaman::simdi();
                    t.wait_rows(end, cancel)?;
                    crate::decode::zaman::bekleme("bekle_tmvs", 0, end as u64, t0);
                    win_refs[r] = Some(t.prefix());
                }
            }
            let base = row * rp_stride;
            crate::dsp::profil_olc!(
                RefmvsLoadTmvs,
                load(
                    &mut rp_proj[base..],
                    rp_stride,
                    iw8,
                    ih8.max(1),
                    &mfmv,
                    &win_refs,
                    0,
                    0,
                    iw8,
                    row,
                    end,
                )
            );
            row = end;
        }
        Ok(())
    }

    /// `dav1d_refmvs_save_tmvs` (`refmvs.h:141-159`) — kare sonunda 8×8 ızgara.
    pub(crate) fn save_temporal(&self, out: &mut [TemporalBlock], stride: usize) {
        debug_assert_eq!(self.y_base, 0, "kayan ızgarada kare sonu kaydı yok");
        self.save_temporal_region(out, stride, self.iw4 >> 1, (self.ih4 >> 1).max(1));
    }

    /// Tek karolu karede 8×8 satırlar `[row0, row1)` için temporal ızgarayı `out`a yazar
    /// (`out`, `(row1 - row0) * stride` öğelik, **varsayılanla doldurulmuş** satır dilimidir).
    /// Kare tamamlanınca [`Self::save_temporal`] ile aynı bayt dizisini üretir.
    pub(crate) fn save_temporal_rows(
        &self,
        out: &mut [TemporalBlock],
        stride: usize,
        row0: usize,
        row1: usize,
    ) {
        self.save_temporal_bolge(out, stride, row0, row1, 0, usize::MAX);
    }

    /// Tam kare ızgarasının 8×8 bölgesi `[row0, row1) × [col0, col1)` (kare sınırına kırpılır) için
    /// temporal ızgarayı `out`a yazar; `out` satır `row0`dan başlayan, **varsayılanla doldurulmuş**
    /// dilimdir. Bölgeler kareyi örtünce [`Self::save_temporal`] ile aynı bayt dizisi oluşur.
    pub(crate) fn save_temporal_bolge(
        &self,
        out: &mut [TemporalBlock],
        stride: usize,
        row0: usize,
        row1: usize,
        col0: usize,
        col1: usize,
    ) {
        let cols = (self.iw4 >> 1).min(col1);
        let rows = (self.ih4 >> 1).max(1);
        let hi = row1.min(rows);
        if self.grid.is_empty() || self.stride == 0 || col0 >= cols || row0 >= hi {
            return;
        }
        // Kayan ızgarada bölge çözülen SB satırıdır; tam ızgarada `ust == 0`.
        let ust = self.y_base >> 1;
        debug_assert!(row0 >= ust);
        crate::dsp::profil_olc!(
            RefmvsSaveTmvs,
            (self.dsp.save_tmvs)(
                out,
                stride,
                &self.grid,
                self.stride,
                &self.mfmv_sign,
                cols,
                hi - ust,
                col0,
                row0 - ust,
            )
        );
    }

    /// Tile yerel `RefMvs` ızgarasını doğrudan kare `tmvs` haritasındaki
    /// `[y_base..row_end) × [x_base..col_end)` dikdörtgenine yazar.
    pub(crate) fn save_tile_temporal(
        &self,
        out: &mut [TemporalBlock],
        stride: usize,
        out_y0: usize,
        row_end: usize,
        col_end: usize,
    ) {
        let rows = row_end.min(self.ih4).saturating_sub(self.y_base) >> 1;
        let cols = col_end.min(self.iw4).saturating_sub(self.x_base) >> 1;
        if rows == 0 || cols == 0 {
            return;
        }
        let offset = ((self.y_base >> 1).saturating_sub(out_y0))
            .saturating_mul(stride)
            .saturating_add(self.x_base >> 1);
        if let Some(sub) = out.get_mut(offset..) {
            self.save_temporal_region(sub, stride, cols, rows);
        }
    }

    /// [`Self::save_tile_temporal`]'ın satır dilimi sürümü: `out`, kare `tmvs`
    /// haritasının `out_y0`'dan (8×8 satır) başlayan bir diliminin tamamıdır; yalnız
    /// dilimle kesişen karo satırları yazılır.
    #[cfg_attr(
        not(all(feature = "std", not(target_arch = "wasm32"))),
        allow(dead_code)
    )]
    pub(crate) fn save_tile_temporal_dilim(
        &self,
        out: &mut [TemporalBlock],
        stride: usize,
        out_y0: usize,
        row_end: usize,
        col_end: usize,
    ) {
        let rows = row_end.min(self.ih4).saturating_sub(self.y_base) >> 1;
        let cols = col_end.min(self.iw4).saturating_sub(self.x_base) >> 1;
        if rows == 0 || cols == 0 || stride == 0 {
            return;
        }
        let tile_y0 = self.y_base >> 1;
        let chunk_rows = out.len().div_ceil(stride);
        let lo = tile_y0.max(out_y0);
        let hi = (tile_y0 + rows).min(out_y0 + chunk_rows);
        if lo >= hi || self.grid.is_empty() || self.stride == 0 {
            return;
        }
        let Some(sub) = out.get_mut((lo - out_y0) * stride + (self.x_base >> 1)..) else {
            return;
        };
        crate::dsp::profil_olc!(
            RefmvsSaveTmvs,
            (self.dsp.save_tmvs)(
                sub,
                stride,
                &self.grid,
                self.stride,
                &self.mfmv_sign,
                cols,
                hi - tile_y0,
                0,
                lo - tile_y0,
            )
        );
    }

    fn save_temporal_region(
        &self,
        out: &mut [TemporalBlock],
        stride: usize,
        cols: usize,
        rows: usize,
    ) {
        if self.grid.is_empty() || self.stride == 0 || cols == 0 || rows == 0 {
            return;
        }
        crate::dsp::profil_olc!(
            RefmvsSaveTmvs,
            (self.dsp.save_tmvs)(
                out,
                stride,
                &self.grid,
                self.stride,
                &self.mfmv_sign,
                cols,
                rows,
                0,
                0,
            )
        );
    }

    /// `splat_oneref_mv` (`decode.c:530-543`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn splat_inter(
        &mut self,
        bx4: usize,
        by4: usize,
        bw4: usize,
        bh4: usize,
        bs: u8,
        mv: Mv,
        ref0: i8,
        interintra: bool,
        inter_mode: u8,
    ) {
        // `mf = (mode == GLOBALMV && imin(bw4,bh4) >= 2) | ((mode == NEWMV) * 2)`
        const GLOBALMV: u8 = 2;
        const NEWMV: u8 = 3;
        let tmpl = RefBlock {
            mv: [mv, Mv::ZERO],
            ref_pair: [ref0 + 1, if interintra { 0 } else { -1 }],
            bs,
            mf: (u8::from(inter_mode == GLOBALMV) & u8::from(bw4.min(bh4) >= 2))
                | ((u8::from(inter_mode == NEWMV)) << 1),
        };
        self.splat(bx4, by4, bw4, bh4, tmpl);
    }

    /// `splat_tworef_mv` (`decode.c:545-560`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn splat_tworef(
        &mut self,
        bx4: usize,
        by4: usize,
        bw4: usize,
        bh4: usize,
        bs: u8,
        mv: [Mv; 2],
        ref0: i8,
        ref1: i8,
        comp_mode: u8,
    ) {
        // `mf = (mode == GLOBALMV_GLOBALMV) | !!((1 << mode) & 0xbc) * 2`
        const COMP_GLOBALMV_GLOBALMV: u8 = 6;
        let mf = u8::from(comp_mode == COMP_GLOBALMV_GLOBALMV)
            | ((u8::from((1u8 << comp_mode) & 0xbc != 0)) << 1);
        let tmpl = RefBlock {
            mv,
            ref_pair: [ref0 + 1, ref1 + 1],
            bs,
            mf,
        };
        self.splat(bx4, by4, bw4, bh4, tmpl);
    }

    /// Tanılama izi için kare sırasını bildirir (`dec.frame_no`).
    pub(crate) fn set_frame(&mut self, frame: u32) {
        self.frame = frame;
        self.seq.store(0, core::sync::atomic::Ordering::Relaxed);
    }

    #[inline]
    fn get(&self, x: usize, y: usize) -> RefBlock {
        self.grid[(y - self.y_base) * self.stride + (x - self.x_base)]
    }

    /// `splat_intrabc_mv` (`decode.c:530-543`).
    pub(crate) fn splat_intrabc(
        &mut self,
        bx4: usize,
        by4: usize,
        bw4: usize,
        bh4: usize,
        bs: u8,
        mv: Mv,
    ) {
        let tmpl = RefBlock {
            mv: [mv, Mv::ZERO],
            ref_pair: [0, -1],
            bs,
            mf: 0,
        };
        self.splat(bx4, by4, bw4, bh4, tmpl);
    }

    /// `splat_intraref` (`decode.c:562-574`).
    pub(crate) fn splat_intra(&mut self, bx4: usize, by4: usize, bw4: usize, bh4: usize, bs: u8) {
        let tmpl = RefBlock {
            mv: [Mv::INVALID, Mv::ZERO],
            ref_pair: [0, -1],
            bs,
            mf: 0,
        };
        self.splat(bx4, by4, bw4, bh4, tmpl);
    }

    fn splat(&mut self, bx4: usize, by4: usize, bw4: usize, bh4: usize, tmpl: RefBlock) {
        if self.grid.is_empty() || self.stride == 0 {
            return;
        }
        let x0 = bx4.min(self.iw4);
        let y0 = by4.min(self.ih4);
        let x1 = (bx4 + bw4).min(self.iw4);
        let y1 = (by4 + bh4).min(self.ih4);
        let lx0 = x0.saturating_sub(self.x_base);
        let ly0 = y0.saturating_sub(self.y_base);
        // F3c: `splat_mv` yuvası; bölge kare sınırına kırpılmıştır (kare
        // geneli ızgara, dav1d'deki 32+5 satırlık halka yerine).
        crate::dsp::profil_olc!(
            RefmvsSplatMv,
            (self.dsp.splat_mv)(
                &mut self.grid,
                self.stride,
                tmpl,
                lx0,
                ly0,
                x1.saturating_sub(x0),
                y1.saturating_sub(y0),
            )
        );
    }

    /// `add_spatial_candidate` (`refmvs.c:42-86`).
    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    fn add_spatial_candidate(
        stack: &mut [Candidate; 8],
        cnt: &mut usize,
        weight: i32,
        b: &RefBlock,
        ref_pair: [i8; 2],
        gmv: [Mv; 2],
        have_newmv: &mut i32,
        have_refmv: &mut i32,
    ) {
        if b.mv[0].is_invalid() {
            return;
        }
        if ref_pair[1] == -1 {
            for n in 0..2 {
                if b.ref_pair[n] == ref_pair[0] {
                    let cand_mv = if (b.mf & 1) != 0 && !gmv[0].is_invalid() {
                        gmv[0]
                    } else {
                        b.mv[n]
                    };
                    *have_refmv = 1;
                    *have_newmv |= i32::from(b.mf >> 1);
                    let last = *cnt;
                    for c in stack.iter_mut().take(last) {
                        if c.mv[0].n() == cand_mv.n() {
                            c.weight += weight;
                            return;
                        }
                    }
                    if last < 8 {
                        stack[last].mv[0] = cand_mv;
                        stack[last].weight = weight;
                        *cnt = last + 1;
                    }
                    return;
                }
            }
        } else if b.ref_pair == ref_pair {
            let g = |n: usize| {
                if (b.mf & 1) != 0 && !gmv[n].is_invalid() {
                    gmv[n]
                } else {
                    b.mv[n]
                }
            };
            let cand = [g(0), g(1)];
            *have_refmv = 1;
            *have_newmv |= i32::from(b.mf >> 1);
            let last = *cnt;
            for c in stack.iter_mut().take(last) {
                if c.mv[0].n() == cand[0].n() && c.mv[1].n() == cand[1].n() {
                    c.weight += weight;
                    return;
                }
            }
            if last < 8 {
                stack[last].mv = cand;
                stack[last].weight = weight;
                *cnt = last + 1;
            }
        }
    }

    /// `scan_row` (`refmvs.c:88-135`).
    #[allow(clippy::too_many_arguments)]
    #[inline(never)]
    fn scan_row(
        &self,
        stack: &mut [Candidate; 8],
        cnt: &mut usize,
        ref_pair: [i8; 2],
        gmv: [Mv; 2],
        b: usize,
        by: usize,
        bw4: usize,
        w4: usize,
        max_rows: usize,
        step: usize,
        have_newmv: &mut i32,
        have_refmv: &mut i32,
    ) -> usize {
        // Satır tabanı bir kez (aday başına çarpma ve kayıt kopyası yok).
        let row = &self.grid[(by - self.y_base) * self.stride + (b - self.x_base)..];
        let mut cand = &row[0];
        let mut cand_bw4 = bw4_of(cand.bs);
        let mut len = step.max(bw4.min(cand_bw4));
        if bw4 <= cand_bw4 {
            let weight = if bw4 == 1 {
                2
            } else {
                2.max((2 * max_rows).min(bh4_of(cand.bs)))
            };
            Self::add_spatial_candidate(
                stack,
                cnt,
                (len * weight) as i32,
                cand,
                ref_pair,
                gmv,
                have_newmv,
                have_refmv,
            );
            return weight >> 1;
        }
        let mut x = 0usize;
        loop {
            Self::add_spatial_candidate(
                stack,
                cnt,
                (len * 2) as i32,
                cand,
                ref_pair,
                gmv,
                have_newmv,
                have_refmv,
            );
            x += len;
            if x >= w4 {
                return 1;
            }
            cand = &row[x];
            cand_bw4 = bw4_of(cand.bs);
            len = step.max(cand_bw4);
        }
    }

    /// `scan_col` (`refmvs.c:138-176`).
    #[allow(clippy::too_many_arguments)]
    #[inline(never)]
    fn scan_col(
        &self,
        stack: &mut [Candidate; 8],
        cnt: &mut usize,
        ref_pair: [i8; 2],
        gmv: [Mv; 2],
        bx: usize,
        by: usize,
        bh4: usize,
        h4: usize,
        max_cols: usize,
        step: usize,
        have_newmv: &mut i32,
        have_refmv: &mut i32,
    ) -> usize {
        // Sütun tabanı bir kez; satırlar adım (`stride`) eklenerek (aday başına çarpma ve
        // kayıt kopyası yok).
        let stride = self.stride;
        let col = &self.grid[(by - self.y_base) * stride + (bx - self.x_base)..];
        let mut cand = &col[0];
        let mut cand_bh4 = bh4_of(cand.bs);
        let mut len = step.max(bh4.min(cand_bh4));
        if bh4 <= cand_bh4 {
            let weight = if bh4 == 1 {
                2
            } else {
                2.max((2 * max_cols).min(bw4_of(cand.bs)))
            };
            Self::add_spatial_candidate(
                stack,
                cnt,
                (len * weight) as i32,
                cand,
                ref_pair,
                gmv,
                have_newmv,
                have_refmv,
            );
            return weight >> 1;
        }
        let mut y = 0usize;
        let mut off = 0usize;
        loop {
            Self::add_spatial_candidate(
                stack,
                cnt,
                (len * 2) as i32,
                cand,
                ref_pair,
                gmv,
                have_newmv,
                have_refmv,
            );
            y += len;
            if y >= h4 {
                return 1;
            }
            off += len * stride;
            cand = &col[off];
            cand_bh4 = bh4_of(cand.bs);
            len = step.max(cand_bh4);
        }
    }

    /// Compound genişletilmiş adaylar (`refmvs.c:603-666`); `cnt < 2` iken çağrılır,
    /// yeni aday sayısını (2) döndürür.
    #[cold]
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn compound_genisletilmis(
        &self,
        stack: &mut [Candidate; 8],
        cnt: usize,
        ref_pair: [i8; 2],
        tgmv: [Mv; 2],
        (by4, bx4): (usize, usize),
        (w4, h4): (usize, usize),
        (n_rows_var, n_cols_var): (bool, bool),
    ) -> usize {
        let sign0 = self.sign_bias[usize::from(ref_pair[0] as u8) - 1];
        let sign1 = self.sign_bias[usize::from(ref_pair[1] as u8) - 1];
        let sz4 = w4.min(h4);
        let mut same = [Candidate::default(); 4];
        let mut same_count = [0usize; 4];
        if n_rows_var {
            let mut x = 0usize;
            while x < sz4 {
                let b = self.get(bx4 + x, by4 - 1);
                add_compound_extended_candidate(
                    &mut same,
                    &mut same_count,
                    b,
                    sign0,
                    sign1,
                    ref_pair,
                    &self.sign_bias,
                );
                x += bw4_of(b.bs);
            }
        }
        if n_cols_var {
            let mut y = 0usize;
            while y < sz4 {
                let b = self.get(bx4 - 1, by4 + y);
                add_compound_extended_candidate(
                    &mut same,
                    &mut same_count,
                    b,
                    sign0,
                    sign1,
                    ref_pair,
                    &self.sign_bias,
                );
                y += bh4_of(b.bs);
            }
        }
        // "same" ve "diff" adaylarını birleştir.
        for n in 0..2 {
            let mut m = same_count[n];
            if m >= 2 {
                continue;
            }
            let l = same_count[2 + n];
            if l != 0 {
                same[m].mv[n] = same[2].mv[n];
                m += 1;
                if m == 2 {
                    continue;
                }
                if l == 2 {
                    same[1].mv[n] = same[3].mv[n];
                    continue;
                }
            }
            while m < 2 {
                same[m].mv[n] = tgmv[n];
                m += 1;
            }
        }
        // C kodu adayları doğrudan `mvstack[cnt..]` üzerinde tutar;
        // burada yerel `same` dizisi kullanıldığı için son değerler
        // dav1d'nin yazdığı yerlere birebir taşınır.
        if cnt == 0 {
            stack[0].mv = same[0].mv;
            stack[1].mv = same[1].mv;
            stack[0].weight = 2;
            stack[1].weight = 2;
        } else {
            let eq =
                stack[0].mv[0].n() == same[0].mv[0].n() && stack[0].mv[1].n() == same[0].mv[1].n();
            stack[1].mv = if eq { same[1].mv } else { same[0].mv };
            stack[1].weight = 2;
        }
        2
    }

    /// `dav1d_refmvs_find` (`refmvs.c:349-700`) — yalnız uzamsal yol.
    ///
    /// `intra_edge_flags`: `EDGE_I444_TOP_HAS_RIGHT` biti kullanılır.
    /// Dönüş: `(aday yığını, aday sayısı, bağlam, zamansal aday sayısı)`; son
    /// değer tanılama sayacı içindir (`ToolCounts::temporal_candidate`) ve
    /// ortak sayaç yerine çağrı başına yerel olarak toplanır.
    #[allow(clippy::too_many_arguments, clippy::needless_range_loop)]
    pub(crate) fn find(
        &self,
        ref_pair: [i8; 2],
        bs: u8,
        intra_edge_flags: u8,
        by4: usize,
        bx4: usize,
        tile: TileBounds,
    ) -> ([Candidate; 8], usize, usize, u32) {
        let b_dim = &t::BLOCK_DIMENSIONS[usize::from(bs)];
        let bw4 = usize::from(b_dim[0]);
        let bh4 = usize::from(b_dim[1]);
        let w4 = bw4.min(16).min(tile.col_end - bx4);
        let h4 = bh4.min(16).min(tile.row_end - by4);
        // `tgmv`/`gmv` (`refmvs.c:358-380`): global motion vektörü; `gmv`
        // yalnız öteleme dışı türlerde geçerlidir (spatial aday yerine geçer).
        let mut tgmv = [Mv::ZERO, Mv::ZERO];
        let mut gmv = [Mv::INVALID, Mv::INVALID];
        for n in 0..2 {
            let r = ref_pair[n];
            if r > 0 {
                let wp = &self.gmv[usize::from(r as u8) - 1];
                tgmv[n] = get_gmv_2d(wp, bx4, by4, bw4, bh4, self.hp, self.force_integer_mv);
                gmv[n] = if wp.kind.raw() > WarpedMotionType::Translation.raw() {
                    tgmv[n]
                } else {
                    Mv::INVALID
                };
            }
        }
        if trace::enabled() {
            trace::maybe_dump_grid(self.frame, by4, bx4, &self.grid, self.iw4);
            let taban = usize::from(self.rp_taban);
            trace::maybe_dump_tmvs(self.frame, by4, bx4, &self.rp_proj, self.rp_stride, taban);
        }

        let mut stack = [Candidate::default(); 8];
        let mut cnt = 0usize;
        let mut have_newmv = 0i32;
        let mut have_col_mvs = 0i32;
        let mut have_row_mvs = 0i32;
        // `~0U` nöbetçisi: geçerli tarama sayısı yerine kullanılan `None`.
        let mut max_rows = 0usize;
        let mut n_rows: Option<usize> = None;
        let mut top_y = 0usize;
        if by4 > tile.row_start {
            max_rows = ((by4 - tile.row_start + 1) >> 1).min(2 + usize::from(bh4 > 1));
            top_y = by4 - 1;
            let step = if bw4 >= 16 { 4 } else { 1 };
            let r = self.scan_row(
                &mut stack,
                &mut cnt,
                ref_pair,
                gmv,
                bx4,
                top_y,
                bw4,
                w4,
                max_rows,
                step,
                &mut have_newmv,
                &mut have_row_mvs,
            );
            n_rows = Some(r);
        }
        let mut max_cols = 0usize;
        let mut n_cols: Option<usize> = None;
        if bx4 > tile.col_start {
            max_cols = ((bx4 - tile.col_start + 1) >> 1).min(2 + usize::from(bw4 > 1));
            let step = if bh4 >= 16 { 4 } else { 1 };
            let r = self.scan_col(
                &mut stack,
                &mut cnt,
                ref_pair,
                gmv,
                bx4 - 1,
                by4,
                bh4,
                h4,
                max_cols,
                step,
                &mut have_newmv,
                &mut have_col_mvs,
            );
            n_cols = Some(r);
        }

        // top/right
        if n_rows.is_some()
            && intra_edge_flags & crate::decode::edge_tree::EDGE_I444_TOP_HAS_RIGHT != 0
            && bw4.max(bh4) <= 16
            && bw4 + bx4 < tile.col_end
        {
            let b = self.get(bx4 + bw4, top_y);
            Self::add_spatial_candidate(
                &mut stack,
                &mut cnt,
                4,
                &b,
                ref_pair,
                gmv,
                &mut have_newmv,
                &mut have_row_mvs,
            );
        }

        let nearest_match = (have_col_mvs + have_row_mvs) as usize;
        let nearest_cnt = cnt;
        for n in 0..nearest_cnt {
            stack[n].weight += 640;
        }

        // temporal adaylar (`refmvs.c:404-467`).
        // `globalmv_ctx` **başlık** bayrağından gelir (`refmvs.c:400`), plan
        // türetilmiş `use_ref_frame_mvs`'ten değil.
        let mut globalmv_ctx = usize::from(self.hdr_use_ref_frame_mvs);
        let mut hits = 0u32;
        if self.use_ref_frame_mvs {
            let stride = self.rp_stride;
            let by8 = by4 >> 1;
            let bx8 = bx4 >> 1;
            let rp_by8 = by8 - usize::from(self.rp_taban);
            let step_h = if bw4 >= 16 { 2 } else { 1 };
            let step_v = if bh4 >= 16 { 2 } else { 1 };
            let w8 = ((w4 + 1) >> 1).min(8);
            let h8 = ((h4 + 1) >> 1).min(8);
            // dav1d burada **koşu** (run) tabanlı bir tarama yapar
            // (`refmvs.c:404-443`): `run = &rb[0]`, iç döngü `x = step_h`'tan
            // başlar ama `rb[0]` koşunun başlangıcıdır ve ilk farklı hücrede
            // (veya sonda) `2 * run_len` ağırlığıyla **eklenir**. Rust önce
            // hücreleri tek tek `x = step_h`'tan başlayarak ekliyordu; bu,
            // pencerenin ilk hücresini `(by8, bx8)` **tamamen atlıyordu**
            // (T40: `test30` k2, by4=0 bx4=54, `n_mvs` 1 ↔ 2). Ayrıca
            // `globalmv_ctx` yanlış hücreden hesaplanıyordu. Burada koşu
            // mantığı birebir kurulur.
            // Hücre `u64` olarak paketlenir (`y | x << 16 | ref << 32`); geçersiz
            // MV (`INVALID_MV`) kanonik biçimde `ref = 0` ile yazılır. Böylece
            // koşu eşitliği (`refmvs.c:426-430`: INVALID_MV'de `.ref` okunmaz)
            // tek 64 bit karşılaştırmadır ve `ref - 1 < 31` denetimi geçersiz
            // hücreyi de eler. Koşular akışla birleştirilir (ara dizi yok).
            let tp = TemporalParams::new(self, ref_pair, tgmv[0]);
            // Zamansal aday taraması iki kez derlenir: istekli (kare başına tek dilim) ve tembel (pencere
            // pencere) ızgara için; istekli kopyada hücre okumada tembel dal yoktur.
            macro_rules! zamansal_tara {
                ($rp:ident, $oku:ident, $hizli:expr) => {{
            let mut run = 0u64;
            let mut len = 0usize;
            let mut first = true;
            // Koşu adımı: hücre önceki koşunun devamı değilse önceki koşu eklenir.
            let mut kosu_adimi = |c: u64| {
                    if len != 0 && c == run {
                        len += 1;
                    } else {
                        if len != 0 {
                            let gctx = if first {
                                first = false;
                                Some(&mut globalmv_ctx)
                            } else {
                                None
                            };
                            hits += add_temporal_candidate(
                                &tp,
                                &mut stack,
                                &mut cnt,
                                run,
                                gctx,
                                (2 * len) as i32,
                            );
                        }
                        run = c;
                        len = 1;
                    }
            };
            let mut y = 0usize;
            while y < h8 {
                let row = (rp_by8 + y) * stride + bx8;
                let mut x = 0usize;
                // Satırın hücreleri tek sınır denetimiyle (kare içinde her zaman);
                // dışına taşan satırda eksik hücre varsayılan sayılır.
                if let Some(hucreler) = $rp.get(row..row + w8).filter(|_| $hizli) {
                    while x < w8 {
                        kosu_adimi(paketle_hucre(hucreler[x]));
                        x += step_h;
                    }
                } else {
                    while x < w8 {
                        kosu_adimi(paketle_hucre($oku(row + x)));
                        x += step_h;
                    }
                }
                y += step_v;
            }
            if len != 0 {
                let gctx = if first { Some(&mut globalmv_ctx) } else { None };
                hits +=
                    add_temporal_candidate(&tp, &mut stack, &mut cnt, run, gctx, (2 * len) as i32);
            }
            // Sağ-alt/sol-alt köşe adayları (`refmvs.c:445-465`).
            if bw4.min(bh4) >= 2 && bw4.max(bh4) < 16 {
                let bh8 = bh4 >> 1;
                let bw8 = bw4 >> 1;
                let row = (rp_by8 + bh8) * stride;
                let has_bottom = by8 + bh8 < (tile.row_end >> 1).min((by8 & !7) + 8);
                if has_bottom && bx8 > (tile.col_start >> 1).max(bx8 & !7) {
                    let rb = $oku(row + bx8 - 1);
                    hits += add_temporal_candidate(
                        &tp,
                        &mut stack,
                        &mut cnt,
                        paketle_hucre(rb),
                        None,
                        2,
                    );
                }
                if bx8 + bw8 < (tile.col_end >> 1).min((bx8 & !7) + 8) {
                    if has_bottom {
                        let rb = $oku(row + bx8 + bw8);
                        hits += add_temporal_candidate(
                            &tp,
                            &mut stack,
                            &mut cnt,
                            paketle_hucre(rb),
                            None,
                            2,
                        );
                    }
                    let has_prev =
                        by8 + bh8 >= 1 && by8 + bh8 - 1 < (tile.row_end >> 1).min((by8 & !7) + 8);
                    if has_prev {
                        // `rb[bw8 - stride]` — `rb` tabanı `bx8`'i içerir
                        // (`refmvs.c:459-460`: `rbi[... + bx8]`). Taban
                        // düşerse yanlış sütun (x=1) okunur.
                        // **Tuzak:** dav1d `rb` işaretçisi `(by8 & 15)` 16
                        // satırlık pencereye göre kurulur ve `rb[bw8 -
                        // stride]` geri sarar (`refmvs.c:455-462`). Rust
                        // tam-kare tamponunda ilk `rb` satırı kare alt
                        // sınırında **tampon dışına** düşer; eski kod bunu
                        // `get(row + bx8 + bw8)` ile ön kontrol edip adayı
                        // **düşürüyordu** (T40: `test5883_3500` k5, kare alt
                        // satırı, ağırlık 2 ↔ 4). Doğru indeks doğrudan
                        // `(by8 + bh8 - 1) * stride + bx8 + bw8`'dir.
                        let rb = $oku(row + bx8 + bw8 - stride);
                        hits += add_temporal_candidate(
                            &tp,
                            &mut stack,
                            &mut cnt,
                            paketle_hucre(rb),
                            None,
                            2,
                        );
                    }
                }
            }
                }};
            }
            if let Some(t) = self.rp_tembel.as_deref() {
                let rp: &[TemporalBlock] = &[];
                let oku = |idx: usize| -> TemporalBlock { t.hucre(idx) };
                zamansal_tara!(rp, oku, false)
            } else {
                let rp: &[TemporalBlock] = &self.rp_proj;
                let oku =
                    |idx: usize| -> TemporalBlock { rp.get(idx).copied().unwrap_or_default() };
                zamansal_tara!(rp, oku, true)
            }
        }

        // top/left (sol-üst çapraz) — `refmvs.c:484-489`.
        //
        // **Tuzak:** koşul `(n_rows | n_cols) != ~0U`'dur ve `~0U` ile OR
        // her zaman `~0U` verdiği için bu, "**iki tarama da yapıldı**"
        // demektir (tek tarama yetmez). Yalnız üst taraması yapıldığında
        // (ör. tile sütununun ilk bloğu: `bx4 == tile_col.start`) dav1d
        // çaprazı **eklemez**; Rust önceden ekliyordu (T33, `test10103`
        // kare 0 · by4=16 · bx4=384: dav1d `n_mvs=0`, Rust `n_mvs=1`).
        if n_rows.is_some() && n_cols.is_some() {
            let mut dummy_newmv = 0i32;
            let b = if bx4 > 0 {
                self.get(bx4 - 1, by4 - 1)
            } else {
                INVALID_BLOCK
            };
            Self::add_spatial_candidate(
                &mut stack,
                &mut cnt,
                4,
                &b,
                ref_pair,
                gmv,
                &mut dummy_newmv,
                &mut have_row_mvs,
            );
        }

        // "secondary" (komşu olmayan) üst/sol — 8x8 çözünürlükte.
        let mut have_dummy = 0i32;
        for n in 2..=3usize {
            if n_rows.is_none_or(|v| n > v) && n <= max_rows {
                // **Halka tampon tuzağı:** dav1d `rt->r` dizisini
                // `(by4 & 31)` ile adresler (`refmvs.c:493-499`); satır
                // işaretçileri `tile_sbrow_init`'te (`refmvs.c:682-712`)
                // SB satırına göre kurulur. `by4 & 31 == 0` olan SB
                // satırlarında (sb64'te her ikinci SB satırı) ifade
                // **negatiftir** ve halka tamponda "extra" satıra düşer:
                // mantıksal satır `by4 - 3`/`by4 - 5`'tir. Rust önceden
                // `.max(0)` ile **kare başındaki 0. satıra** kırpıyordu
                // (T33'te `by4=32` için yanlış aday kaynağı).
                let local = (by4 & 31) as isize - 2 * n as isize + 1;
                let by = ((by4 - (by4 & 31)) as isize + (local | 1)).max(0) as usize;
                let by = by.min(self.ih4 - 1);
                let bx = (bx4 | 1).min(self.iw4 - 1);
                let step = if bw4 >= 16 { 4 } else { 2 };
                let r = self.scan_row(
                    &mut stack,
                    &mut cnt,
                    ref_pair,
                    gmv,
                    bx,
                    by,
                    bw4,
                    w4,
                    (1 + max_rows).saturating_sub(n),
                    step,
                    &mut have_dummy,
                    &mut have_row_mvs,
                );
                let cur = n_rows.unwrap_or(0);
                n_rows = Some(cur + r);
            }
            if n_cols.is_none_or(|v| n > v) && n <= max_cols {
                let by = (by4 | 1).min(self.ih4 - 1);
                let localx = bx4 as isize - (n as isize) * 2 + 1;
                let bx = ((localx | 1).max(0) as usize).min(self.iw4 - 1);
                let step = if bh4 >= 16 { 4 } else { 2 };
                let r = self.scan_col(
                    &mut stack,
                    &mut cnt,
                    ref_pair,
                    gmv,
                    bx,
                    by,
                    bh4,
                    h4,
                    (1 + max_cols).saturating_sub(n),
                    step,
                    &mut have_dummy,
                    &mut have_col_mvs,
                );
                let cur = n_cols.unwrap_or(0);
                n_cols = Some(cur + r);
            }
        }

        // Tek referans: komşu olmayan referanslardan genişletilmiş adaylar
        // (`refmvs.c:640-666`).
        if ref_pair[1] == -1 && cnt < 2 && ref_pair[0] > 0 {
            let sign = self.sign_bias[usize::from(ref_pair[0] as u8) - 1];
            let sz4 = w4.min(h4);
            if n_rows.is_some() {
                let top_y = by4 - 1;
                let mut x = 0usize;
                while x < sz4 && cnt < 2 {
                    let b = self.get(bx4 + x, top_y);
                    add_single_extended_candidate(&mut stack, &mut cnt, b, sign, &self.sign_bias);
                    x += bw4_of(b.bs);
                }
            }
            if n_cols.is_some() {
                let mut y = 0usize;
                while y < sz4 && cnt < 2 {
                    let b = self.get(bx4 - 1, by4 + y);
                    add_single_extended_candidate(&mut stack, &mut cnt, b, sign, &self.sign_bias);
                    y += bh4_of(b.bs);
                }
            }
        }

        let ref_match_count = have_col_mvs + have_row_mvs;

        // bağlam kurulumu (`refmvs.c:549-567`)
        let (refmv_ctx, newmv_ctx) = match nearest_match {
            0 => {
                let refmv_ctx = ref_match_count.min(2) as usize;
                let newmv_ctx = usize::from(ref_match_count > 0);
                (refmv_ctx, newmv_ctx)
            }
            1 => {
                let refmv_ctx = ((ref_match_count * 3) as usize).min(4);
                let newmv_ctx = (3 - have_newmv) as usize;
                (refmv_ctx, newmv_ctx)
            }
            _ => (5, (5 - have_newmv) as usize),
        };
        let ctx = (refmv_ctx << 4) | (globalmv_ctx << 3) | newmv_ctx;

        // sıralama (`refmvs.c:570-601`): önce "nearest", sonra "secondary".
        let mut len = nearest_cnt;
        while len > 0 {
            let mut last = 0usize;
            for n in 1..len {
                if stack[n - 1].weight < stack[n].weight {
                    stack.swap(n - 1, n);
                    last = n;
                }
            }
            len = last;
        }
        let mut len = cnt;
        while len > nearest_cnt {
            let mut last = nearest_cnt;
            for n in (nearest_cnt + 1)..len {
                if stack[n - 1].weight < stack[n].weight {
                    stack.swap(n - 1, n);
                    last = n;
                }
            }
            len = last;
        }

        // Kırpma sınırları (`refmvs.c:613-626`).
        let left = -((bx4 + bw4 + 4) as i32) * 4 * 8;
        let right = ((self.iw4 - bx4 + 4) as i32) * 4 * 8;
        let top = -((by4 + bh4 + 4) as i32) * 4 * 8;
        let bottom = ((self.ih4 - by4 + 4) as i32) * 4 * 8;

        let mut ctx = ctx;
        if ref_pair[1] > 0 {
            // Compound: genişletilmiş adaylar (`refmvs.c:603-666`) — seyrek yol,
            // `find` gövdesini şişirmesin diye ayrı soğuk işlevde.
            if cnt < 2 {
                cnt = self.compound_genisletilmis(
                    &mut stack,
                    cnt,
                    ref_pair,
                    tgmv,
                    (by4, bx4),
                    (w4, h4),
                    (n_rows.is_some(), n_cols.is_some()),
                );
            }
            for c in stack.iter_mut().take(cnt) {
                c.mv[0].x = clip_i32(i32::from(c.mv[0].x), left, right) as i16;
                c.mv[0].y = clip_i32(i32::from(c.mv[0].y), top, bottom) as i16;
                c.mv[1].x = clip_i32(i32::from(c.mv[1].x), left, right) as i16;
                c.mv[1].y = clip_i32(i32::from(c.mv[1].y), top, bottom) as i16;
            }
            ctx = match refmv_ctx >> 1 {
                0 => newmv_ctx.min(1),
                1 => 1 + newmv_ctx.min(3),
                _ => clip_i32(3 + newmv_ctx as i32, 4, 7) as usize,
            };
        } else {
            for c in stack.iter_mut().take(cnt) {
                c.mv[0].x = clip_i32(i32::from(c.mv[0].x), left, right) as i16;
                c.mv[0].y = clip_i32(i32::from(c.mv[0].y), top, bottom) as i16;
            }
            for c in stack.iter_mut().skip(cnt).take(2 - cnt.min(2)) {
                c.mv[0] = tgmv[0];
            }
        }

        if trace::enabled() {
            let seq = self.seq.fetch_add(1, core::sync::atomic::Ordering::Relaxed);
            trace::emit(
                self.frame,
                seq,
                by4,
                bx4,
                bs,
                ref_pair,
                intra_edge_flags,
                &stack,
                cnt.min(8),
                ctx,
                tile,
            );
        }

        (stack, cnt.min(8), ctx, hits)
    }
}

/// `fix_int_mv_precision` (`env.h:462-466`).
#[inline]
fn fix_int_mv_precision(mv: &mut Mv) {
    let x = i32::from(mv.x);
    let y = i32::from(mv.y);
    mv.x = ((x - (x >> 15) + 3) & !7) as i16;
    mv.y = ((y - (y >> 15) + 3) & !7) as i16;
}

/// `get_gmv_2d` (`env.h:476-522`).
pub(crate) fn get_gmv_2d(
    gmv: &WarpedMotionParams,
    bx4: usize,
    by4: usize,
    bw4: usize,
    bh4: usize,
    hp: bool,
    force_integer_mv: bool,
) -> Mv {
    match gmv.kind {
        WarpedMotionType::Identity => Mv::ZERO,
        WarpedMotionType::Translation => {
            let mut res = Mv {
                y: (gmv.matrix[0] >> 13) as i16,
                x: (gmv.matrix[1] >> 13) as i16,
            };
            if force_integer_mv {
                fix_int_mv_precision(&mut res);
            }
            res
        }
        WarpedMotionType::RotZoom | WarpedMotionType::Affine => {
            let x = (bx4 * 4 + bw4 * 2) as i32 - 1;
            let y = (by4 * 4 + bh4 * 2) as i32 - 1;
            let xc = (gmv.matrix[2] - (1 << 16)).wrapping_mul(x)
                + gmv.matrix[3].wrapping_mul(y)
                + gmv.matrix[0];
            let yc = (gmv.matrix[5] - (1 << 16)).wrapping_mul(y)
                + gmv.matrix[4].wrapping_mul(x)
                + gmv.matrix[1];
            let shift = 16 - (3 - i32::from(!hp));
            let round = (1 << shift) >> 1;
            let sgn = |v: i32| if v < 0 { -1 } else { 1 };
            let mut res = Mv {
                y: (sgn(yc) * (((yc.abs() + round) >> shift) << i32::from(!hp))) as i16,
                x: (sgn(xc) * (((xc.abs() + round) >> shift) << i32::from(!hp))) as i16,
            };
            if force_integer_mv {
                fix_int_mv_precision(&mut res);
            }
            res
        }
    }
}

/// `add_compound_extended_candidate` (`refmvs.c:240-288`).
///
/// `same` dört adaylık yereldir: `[0..2]` "same" (bir bileşen), `[2..4]`
/// "diff" (öteki bileşen) adayları. `same_count` `[same0, same1, diff0,
/// diff1]` sayarlar.
fn add_compound_extended_candidate(
    same: &mut [Candidate; 4],
    same_count: &mut [usize; 4],
    cand_b: RefBlock,
    sign0: u8,
    sign1: u8,
    ref_pair: [i8; 2],
    sign_bias: &[u8; 7],
) {
    for n in 0..2 {
        let cand_ref = cand_b.ref_pair[n];
        if cand_ref <= 0 {
            break;
        }
        let mut cand_mv = cand_b.mv[n];
        if cand_ref == ref_pair[0] {
            if same_count[0] < 2 {
                same[same_count[0]].mv[0] = cand_mv;
                same_count[0] += 1;
            }
            if same_count[3] < 2 {
                if sign1 ^ sign_bias[usize::from(cand_ref as u8) - 1] != 0 {
                    cand_mv.y = cand_mv.y.wrapping_neg();
                    cand_mv.x = cand_mv.x.wrapping_neg();
                }
                same[2 + same_count[3]].mv[1] = cand_mv;
                same_count[3] += 1;
            }
        } else if cand_ref == ref_pair[1] {
            if same_count[1] < 2 {
                same[same_count[1]].mv[1] = cand_mv;
                same_count[1] += 1;
            }
            if same_count[2] < 2 {
                if sign0 ^ sign_bias[usize::from(cand_ref as u8) - 1] != 0 {
                    cand_mv.y = cand_mv.y.wrapping_neg();
                    cand_mv.x = cand_mv.x.wrapping_neg();
                }
                same[2 + same_count[2]].mv[0] = cand_mv;
                same_count[2] += 1;
            }
        } else {
            let i_cand_mv = Mv {
                y: cand_mv.y.wrapping_neg(),
                x: cand_mv.x.wrapping_neg(),
            };
            if same_count[2] < 2 {
                same[2 + same_count[2]].mv[0] =
                    if sign0 ^ sign_bias[usize::from(cand_ref as u8) - 1] != 0 {
                        i_cand_mv
                    } else {
                        cand_mv
                    };
                same_count[2] += 1;
            }
            if same_count[3] < 2 {
                same[2 + same_count[3]].mv[1] =
                    if sign1 ^ sign_bias[usize::from(cand_ref as u8) - 1] != 0 {
                        i_cand_mv
                    } else {
                        cand_mv
                    };
                same_count[3] += 1;
            }
        }
    }
}

/// `add_single_extended_candidate` (`refmvs.c:290-320`).
fn add_single_extended_candidate(
    stack: &mut [Candidate; 8],
    cnt: &mut usize,
    b: RefBlock,
    sign: u8,
    sign_bias: &[u8; 7],
) {
    for n in 0..2 {
        let cand_ref = b.ref_pair[n];
        if cand_ref <= 0 {
            break;
        }
        let mut cand_mv = b.mv[n];
        if sign ^ sign_bias[usize::from(cand_ref as u8) - 1] != 0 {
            cand_mv.y = cand_mv.y.wrapping_neg();
            cand_mv.x = cand_mv.x.wrapping_neg();
        }
        let last = *cnt;
        let mut m = 0usize;
        while m < last {
            if cand_mv.n() == stack[m].mv[0].n() {
                break;
            }
            m += 1;
        }
        if m == last && last < 8 {
            stack[last].mv[0] = cand_mv;
            stack[last].weight = 2;
            *cnt = last + 1;
        }
    }
}

/// Zamansal hücreyi `y | x << 16 | ref << 32` olarak paketler; `INVALID_MV`
/// kanonik biçimde `ref = 0` yazılır (bkz. koşu taraması).
#[inline(always)]
fn paketle_hucre(b: TemporalBlock) -> u64 {
    let lo = u64::from(b.mv.y as u16) | (u64::from(b.mv.x as u16) << 16);
    if lo == 0x8000_8000 {
        lo
    } else {
        lo | (u64::from(b.ref_) << 32)
    }
}

/// `find` başına bir kez kurulan, zamansal adayların döngü değişmezleri.
struct TemporalParams {
    /// `rf->pocdiff[ref_pair[n] - 1]` (tek referansta `num[1]` kullanılmaz).
    num: [i32; 2],
    /// İki referans mı?
    comp: bool,
    /// `globalmv_ctx` için `tgmv[0]`.
    tgmv0: Mv,
    /// `fix_mv_precision` dalsız maskeleri: `v - ((v >> 15) & sign) + add) & and`.
    sign: i32,
    add: i32,
    and: i32,
}

impl TemporalParams {
    #[inline(always)]
    fn new(rf: &RefMvs, ref_pair: [i8; 2], tgmv0: Mv) -> Self {
        let comp = ref_pair[1] != -1;
        let (sign, add, and) = if rf.force_integer_mv {
            (-1, 3, !7)
        } else if !rf.hp {
            (-1, 0, !1)
        } else {
            (0, 0, -1)
        };
        Self {
            num: [
                i32::from(rf.pocdiff[usize::from(ref_pair[0] as u8) - 1]),
                if comp {
                    i32::from(rf.pocdiff[usize::from(ref_pair[1] as u8) - 1])
                } else {
                    0
                },
            ],
            comp,
            tgmv0,
            sign,
            add,
            and,
        }
    }

    /// `fix_mv_precision` (`env.h:467-474`) dalsız biçimde.
    #[inline(always)]
    fn duzelt(&self, mut mv: Mv) -> Mv {
        let f = |v: i16| {
            let v = i32::from(v);
            ((v - ((v >> 15) & self.sign) + self.add) & self.and) as i16
        };
        mv.y = f(mv.y);
        mv.x = f(mv.x);
        mv
    }
}

/// `add_temporal_candidate` (`refmvs.c:194-238`) — `p` paketli hücredir
/// ([`paketle_hucre`]). Aday eklenirse (geçerli hücre) 1, aksi halde 0 döner
/// (tanılama sayacı).
#[inline(never)]
fn add_temporal_candidate(
    tp: &TemporalParams,
    stack: &mut [Candidate; 8],
    cnt: &mut usize,
    p: u64,
    globalmv_ctx: Option<&mut usize>,
    weight: i32,
) -> u32 {
    // `ref` 1..=31 (kanonik geçersiz hücre `ref = 0` olduğundan elenir).
    let den = ((p >> 32) as u32).wrapping_sub(1);
    if den >= 31 {
        return 0;
    }
    let den = den as usize + 1;
    let mv = Mv {
        y: p as i16,
        x: (p >> 16) as i16,
    };
    let mv0 = tp.duzelt(mv_projection_aralikta(mv, tp.num[0], den));
    if !tp.comp {
        if let Some(ctx) = globalmv_ctx {
            *ctx = usize::from((mv0.x.abs_diff(tp.tgmv0.x) | mv0.y.abs_diff(tp.tgmv0.y)) >= 16);
        }
        let last = *cnt;
        for c in stack.iter_mut().take(last) {
            if c.mv[0].n() == mv0.n() {
                c.weight += weight;
                return 1;
            }
        }
        if last < 8 {
            stack[last].mv[0] = mv0;
            stack[last].weight = weight;
            *cnt = last + 1;
        }
    } else {
        let mv1 = tp.duzelt(mv_projection_aralikta(mv, tp.num[1], den));
        let last = *cnt;
        for c in stack.iter_mut().take(last) {
            if c.mv[0].n() == mv0.n() && c.mv[1].n() == mv1.n() {
                c.weight += weight;
                return 1;
            }
        }
        if last < 8 {
            stack[last].mv = [mv0, mv1];
            stack[last].weight = weight;
            *cnt = last + 1;
        }
    }
    1
}

/// Tanılama: `dav1d_refmvs_find` çağrı izi — **varsayılan kapalı**.
///
/// `AV1OXIDE_REFMVS_TRACE` ortam değişkeni yoksa hiçbir şey yazılmaz; varlığı
/// bir kez (`OnceLock`) okunur, çağrı başına maliyet tek atomik yüktür.
/// Biçim `scripts/oracle/refmvs_trace.c` `V`/`W` satırlarıyla aynıdır:
///
/// ```text
/// V <kare> <sıra> <by4> <bx4> <bs> <ref0> <ref1> <kenar> <n_mvs> <ctx> <trs> <tre> <tcs> <tce>
/// W <kare> <sıra> <i> <mvy> <mvx> <ağırlık>
/// ```
///
/// `W` satırları yığının **ilk iki** girdisini yazar (`decode.c:1279-1291`
/// yalnız `mvstack[0]`/`mvstack[1]` okur). dav1d `mv.mv[1]` alanını tek
/// referans yolunda yazmadığı için (başlatılmamış) karşılaştırılmaz.
mod trace {
    use super::{Candidate, Mv, RefBlock, TileBounds};
    #[cfg(feature = "std")]
    use std::sync::OnceLock;

    /// `<kare>:<by4>:<bx4>:<satır0>:<satır1>`
    #[cfg(feature = "std")]
    type GridFilter = (u32, usize, usize, usize, usize);

    #[cfg(feature = "std")]
    static ON: OnceLock<bool> = OnceLock::new();
    #[cfg(feature = "std")]
    static FRAME: OnceLock<Option<u32>> = OnceLock::new();
    #[cfg(feature = "std")]
    static GRID: OnceLock<Option<GridFilter>> = OnceLock::new();
    #[cfg(feature = "std")]
    static TMVS: OnceLock<Option<(usize, usize)>> = OnceLock::new();
    #[cfg(feature = "std")]
    static BY: OnceLock<Option<usize>> = OnceLock::new();
    #[cfg(feature = "std")]
    static REFS: OnceLock<Option<(usize, usize)>> = OnceLock::new();
    #[cfg(feature = "std")]
    static BX: OnceLock<Option<usize>> = OnceLock::new();

    /// İz açık mı? (`AV1OXIDE_REFMVS_TRACE`)
    #[must_use]
    pub(super) fn enabled() -> bool {
        #[cfg(feature = "std")]
        {
            *ON.get_or_init(|| std::env::var_os("AV1OXIDE_REFMVS_TRACE").is_some())
        }
        #[cfg(not(feature = "std"))]
        {
            false
        }
    }

    #[cfg(feature = "std")]
    fn frame_filter() -> Option<u32> {
        *FRAME.get_or_init(|| {
            std::env::var("AV1OXIDE_REFMVS_FRAME")
                .ok()
                .and_then(|v| v.parse().ok())
        })
    }

    #[cfg(feature = "std")]
    fn by_filter() -> Option<usize> {
        *BY.get_or_init(|| std::env::var("AV1OXIDE_REFMVS_BY").ok()?.parse().ok())
    }

    #[cfg(feature = "std")]
    fn bx_filter() -> Option<usize> {
        *BX.get_or_init(|| std::env::var("AV1OXIDE_REFMVS_BX").ok()?.parse().ok())
    }

    #[cfg(feature = "std")]
    fn grid_filter() -> Option<GridFilter> {
        *GRID.get_or_init(|| {
            let v = std::env::var("AV1OXIDE_REFMVS_GRID").ok()?;
            let mut it = v.split(':').map(|p| p.parse::<u32>().ok());
            let frame = it.next()??;
            let by4 = it.next()?? as usize;
            let bx4 = it.next()?? as usize;
            let row0 = it.next()?? as usize;
            let row1 = it.next()?? as usize;
            Some((frame, by4, bx4, row0, row1))
        })
    }

    #[cfg(feature = "std")]
    fn refs_filter() -> Option<(usize, usize)> {
        *REFS.get_or_init(|| {
            let v = std::env::var("AV1OXIDE_REFMVS_REFS").ok()?;
            let mut it = v.split(':').map(|p| p.parse::<usize>().ok());
            Some((it.next()??, it.next()??))
        })
    }

    /// Referans karelerin kaydedilmiş 8×8 MV ızgaraları
    /// (`AV1OXIDE_REFMVS_REFS=<satır0>:<satır1>`).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn maybe_dump_refs(
        call: u32,
        refs: &[Option<&[super::TemporalBlock]>; 7],
        stride: usize,
        iw8: usize,
    ) {
        #[cfg(feature = "std")]
        {
            let Some((row0, row1)) = refs_filter() else {
                return;
            };
            for (i, r) in refs.iter().enumerate() {
                let Some(r) = r else { continue };
                for row in row0..=row1 {
                    for x in 0..iw8 {
                        let Some(b) = r.get(row * stride + x) else {
                            continue;
                        };
                        crate::trace_eprintln!(
                            "S {call} {i} {row} {x} {} {} {}",
                            b.mv.y,
                            b.mv.x,
                            b.ref_
                        );
                    }
                }
            }
        }
        #[cfg(not(feature = "std"))]
        {
            let _ = (call, refs, stride, iw8);
        }
    }

    #[cfg(feature = "std")]
    fn tmvs_filter() -> Option<(usize, usize)> {
        *TMVS.get_or_init(|| {
            let v = std::env::var("AV1OXIDE_REFMVS_TMVS").ok()?;
            let mut it = v.split(':').map(|p| p.parse::<usize>().ok());
            Some((it.next()??, it.next()??))
        })
    }

    /// Temporal projeksiyon dökümü — `AV1OXIDE_REFMVS_TMVS=<satır0>:<satır1>`.
    ///
    /// `AV1OXIDE_REFMVS_FRAME`/`BY`/`BX` süzgeçleriyle aynı çağrıda yazılır;
    /// biçim `refmvs_trace.c` `T` satırıyla aynıdır:
    /// `T <satır> <x> <mvy> <mvx> <ref>`.
    pub(super) fn maybe_dump_tmvs(
        frame: u32,
        by4: usize,
        bx4: usize,
        rp_proj: &[super::TemporalBlock],
        stride: usize,
        taban: usize,
    ) {
        #[cfg(feature = "std")]
        {
            let Some((row0, row1)) = tmvs_filter() else {
                return;
            };
            if frame_filter().is_some_and(|f| f != frame) {
                return;
            }
            if by_filter().is_some_and(|y| y != by4) {
                return;
            }
            if bx_filter().is_some_and(|x| x != bx4) {
                return;
            }
            let rows = rp_proj.len() / stride.max(1);
            for row in row0.max(taban)..=row1.min((taban + rows).saturating_sub(1)) {
                for x in 0..stride {
                    let b = rp_proj[(row - taban) * stride + x];
                    crate::trace_eprintln!("T {row} {x} {} {} {}", b.mv.y, b.mv.x, b.ref_);
                }
            }
        }
        #[cfg(not(feature = "std"))]
        {
            let _ = (frame, by4, bx4, rp_proj, stride, taban);
        }
    }

    /// Mantıksal ızgara dökümü — `AV1OXIDE_REFMVS_GRID=<kare>:<by4>:<bx4>:<satır0>:<satır1>`.
    ///
    /// Biçim `refmvs_trace.c` `G` satırıyla aynıdır:
    /// `G <satır> <x> <mvy> <mvx> <ref0> <ref1> <bs> <mf>`. Yalnız filtre
    /// eşleştiğinde yazar; aksi hâlde hiçbir maliyeti yoktur (iki `OnceLock`
    /// yüklemesi).
    pub(super) fn maybe_dump_grid(
        frame: u32,
        by4: usize,
        bx4: usize,
        grid: &[RefBlock],
        iw4: usize,
    ) {
        #[cfg(feature = "std")]
        {
            let Some((gf, gby, gbx, row0, row1)) = grid_filter() else {
                return;
            };
            if frame_filter().is_some_and(|f| f != frame) {
                return;
            }
            if gf != frame || gby != by4 || gbx != bx4 {
                return;
            }
            for row in row0..=row1.min(grid.len() / iw4 - 1) {
                for x in 0..iw4 {
                    let b = grid[row * iw4 + x];
                    crate::trace_eprintln!(
                        "G {row} {x} {} {} {} {} {} {}",
                        b.mv[0].y,
                        b.mv[0].x,
                        b.ref_pair[0],
                        b.ref_pair[1],
                        b.bs,
                        b.mf
                    );
                }
            }
        }
        #[cfg(not(feature = "std"))]
        {
            let _ = (frame, by4, bx4, grid, iw4);
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn emit(
        frame: u32,
        seq: u32,
        by4: usize,
        bx4: usize,
        bs: u8,
        ref_pair: [i8; 2],
        edge_flags: u8,
        stack: &[Candidate; 8],
        cnt: usize,
        ctx: usize,
        tile: TileBounds,
    ) {
        #[cfg(feature = "std")]
        {
            if frame_filter().is_some_and(|f| f != frame) {
                return;
            }
            crate::trace_eprintln!(
                "V {frame} {seq} {by4} {bx4} {bs} {} {} {edge_flags} {cnt} {ctx} \
                 {} {} {} {}",
                ref_pair[0],
                ref_pair[1],
                tile.row_start,
                tile.row_end,
                tile.col_start,
                tile.col_end
            );
            for (i, c) in stack.iter().take(2).enumerate() {
                let mv: Mv = c.mv[0];
                // `mv[1]` dav1d'de tek referans yolunda yazılmaz; karşılaştırılmaz.
                crate::trace_eprintln!("W {frame} {seq} {i} {} {} {}", mv.y, mv.x, c.weight);
            }
        }
        #[cfg(not(feature = "std"))]
        {
            let _ = (
                frame, seq, by4, bx4, bs, ref_pair, edge_flags, stack, cnt, ctx, tile,
            );
            let _: Option<Mv> = None;
        }
    }
}

/// `iclip` (`common/intops.h`).
#[inline]
fn clip_i32(v: i32, min: i32, max: i32) -> i32 {
    if v < min {
        min
    } else if v > max {
        max
    } else {
        v
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `union mv.n` paketlemesi: `y` alt, `x` üst 16 bit.
    #[test]
    fn mv_paketleme_dav1d_ile_ayni() {
        assert_eq!(Mv { y: 0, x: 0 }.n(), 0);
        assert_eq!(Mv { y: -1, x: 2 }.n(), (2 << 16) | 0xffff);
        assert_eq!(Mv::INVALID.n(), 0x8000_8000u32 as i32);
        assert!(Mv::INVALID.is_invalid());
        assert!(!Mv::ZERO.is_invalid());
    }

    /// dav1d `fix_mv_precision` (`env.h:467-474`) — dalsız maskelerin referansı.
    fn fix_mv_precision_ref(force_int: bool, hp: bool, mv: Mv) -> Mv {
        let f = |v: i16, int: bool| {
            let v = i32::from(v);
            if int {
                ((v - (v >> 15) + 3) & !7) as i16
            } else {
                ((v - (v >> 15)) & !1) as i16
            }
        };
        if force_int {
            Mv {
                y: f(mv.y, true),
                x: f(mv.x, true),
            }
        } else if !hp {
            Mv {
                y: f(mv.y, false),
                x: f(mv.x, false),
            }
        } else {
            mv
        }
    }

    fn tp_kur(force_int: bool, hp: bool, num: [i32; 2], comp: bool, tgmv0: Mv) -> TemporalParams {
        let (sign, add, and) = if force_int {
            (-1, 3, !7)
        } else if !hp {
            (-1, 0, !1)
        } else {
            (0, 0, -1)
        };
        TemporalParams {
            num,
            comp,
            tgmv0,
            sign,
            add,
            and,
        }
    }

    /// `TemporalParams::new` maskeleri `force_integer_mv`/`hp` kiplerinin
    /// her birinde dav1d `fix_mv_precision` sonucunu verir (üretim yapıcısı).
    #[test]
    fn temporal_params_new_kipleri_referansla_ayni() {
        for (fi, hp) in [(true, false), (true, true), (false, false), (false, true)] {
            let mut rf = RefMvs::new_empty(64, 64, crate::dsp::refmvs::RefmvsDsp::SCALAR);
            rf.force_integer_mv = fi;
            rf.hp = hp;
            let tp = TemporalParams::new(&rf, [1, -1], Mv::ZERO);
            for v in (i16::MIN..=i16::MAX).step_by(3) {
                let mv = Mv { y: v, x: !v };
                assert_eq!(
                    tp.duzelt(mv),
                    fix_mv_precision_ref(fi, hp, mv),
                    "{fi} {hp} {v}"
                );
            }
        }
    }

    /// Dalsız MV hassasiyet düzeltmesi tüm i16 değerlerinde dav1d formülüyle aynıdır.
    #[test]
    fn zamansal_hassasiyet_duzeltmesi_referansla_ayni() {
        for (fi, hp) in [(true, false), (true, true), (false, false), (false, true)] {
            let tp = tp_kur(fi, hp, [0, 0], false, Mv::ZERO);
            for v in i16::MIN..=i16::MAX {
                let mv = Mv {
                    y: v,
                    x: v.wrapping_mul(7).wrapping_add(3),
                };
                assert_eq!(
                    tp.duzelt(mv),
                    fix_mv_precision_ref(fi, hp, mv),
                    "{fi} {hp} {v}"
                );
            }
        }
    }

    /// `add_temporal_candidate` (`refmvs.c:194-238`) doğrudan çevirisi; paketli
    /// hücre yerine `TemporalBlock` alır ve `mv_projection` (aralık denetimli) kullanır.
    #[allow(clippy::too_many_arguments)]
    fn add_temporal_ref(
        tp: &TemporalParams,
        fi: bool,
        hp: bool,
        stack: &mut [Candidate; 8],
        cnt: &mut usize,
        rb: TemporalBlock,
        ctx: Option<&mut usize>,
        weight: i32,
    ) -> u32 {
        use crate::decode::refmvs_tmvs::mv_projection;
        if rb.mv == Mv::INVALID || rb.ref_ == 0 || rb.ref_ > 31 {
            return 0;
        }
        let mv0 = fix_mv_precision_ref(fi, hp, mv_projection(rb.mv, tp.num[0], i32::from(rb.ref_)));
        if !tp.comp {
            if let Some(c) = ctx {
                *c = usize::from((mv0.x.abs_diff(tp.tgmv0.x) | mv0.y.abs_diff(tp.tgmv0.y)) >= 16);
            }
            let last = *cnt;
            for c in stack.iter_mut().take(last) {
                if c.mv[0].n() == mv0.n() {
                    c.weight += weight;
                    return 1;
                }
            }
            if last < 8 {
                stack[last].mv[0] = mv0;
                stack[last].weight = weight;
                *cnt = last + 1;
            }
        } else {
            let mv1 =
                fix_mv_precision_ref(fi, hp, mv_projection(rb.mv, tp.num[1], i32::from(rb.ref_)));
            let last = *cnt;
            for c in stack.iter_mut().take(last) {
                if c.mv[0].n() == mv0.n() && c.mv[1].n() == mv1.n() {
                    c.weight += weight;
                    return 1;
                }
            }
            if last < 8 {
                stack[last].mv = [mv0, mv1];
                stack[last].weight = weight;
                *cnt = last + 1;
            }
        }
        1
    }

    /// Paketli/dalsız `add_temporal_candidate`, ardışık rastgele hücrelerle
    /// (geçersiz, ref 0, ref > 31, yinelenen MV, tüm hassasiyet/tek-çift kipleri)
    /// referans çeviriyle aynı yığın, sayaç, bağlam ve dönüş değerini verir.
    #[test]
    fn add_temporal_candidate_referansla_ayni() {
        let mut durum = 0x1234_5678_9abc_def0u64;
        let mut rnd = move || {
            durum ^= durum << 13;
            durum ^= durum >> 7;
            durum ^= durum << 17;
            durum
        };
        for tur in 0..4000 {
            let fi = tur & 1 != 0;
            let hp = tur & 2 != 0;
            let comp = tur & 4 != 0;
            let num = [(rnd() % 63) as i32 - 31, (rnd() % 63) as i32 - 31];
            let tgmv0 = Mv {
                y: (rnd() % 64) as i16 - 32,
                x: (rnd() % 64) as i16 - 32,
            };
            let tp = tp_kur(fi, hp, num, comp, tgmv0);
            let mut s_a = [Candidate::default(); 8];
            let mut s_b = [Candidate::default(); 8];
            let (mut n_a, mut n_b) = (0usize, 0usize);
            let (mut c_a, mut c_b) = (7usize, 7usize);
            for k in 0..12 {
                let sec = rnd() % 8;
                let mv = match sec {
                    0 => Mv::INVALID,
                    1 => Mv { y: i16::MIN, x: 5 },
                    2 => Mv { y: 5, x: i16::MIN },
                    3 => Mv {
                        y: (rnd() % 8) as i16,
                        x: (rnd() % 8) as i16,
                    },
                    _ => Mv {
                        y: (rnd() % 4096) as i16 - 2048,
                        x: (rnd() % 4096) as i16 - 2048,
                    },
                };
                let ref_ = match rnd() % 6 {
                    0 => 0,
                    1 => 32 + (rnd() % 200) as u8,
                    _ => 1 + (rnd() % 31) as u8,
                };
                let rb = TemporalBlock { mv, ref_ };
                let weight = 2 * (1 + (rnd() % 4) as i32);
                let use_ctx = k == 0;
                let r_a = add_temporal_candidate(
                    &tp,
                    &mut s_a,
                    &mut n_a,
                    paketle_hucre(rb),
                    use_ctx.then_some(&mut c_a),
                    weight,
                );
                let r_b = add_temporal_ref(
                    &tp,
                    fi,
                    hp,
                    &mut s_b,
                    &mut n_b,
                    rb,
                    use_ctx.then_some(&mut c_b),
                    weight,
                );
                assert_eq!((r_a, n_a, c_a), (r_b, n_b, c_b), "tur {tur} k {k}");
                for i in 0..n_a {
                    assert_eq!(s_a[i].mv[0], s_b[i].mv[0]);
                    assert_eq!(s_a[i].weight, s_b[i].weight);
                    if comp {
                        assert_eq!(s_a[i].mv[1], s_b[i].mv[1]);
                    }
                }
            }
        }
    }

    /// `iclip` sınırları.
    #[test]
    fn kirpma_sinirlari() {
        assert_eq!(clip_i32(-10, -3, 7), -3);
        assert_eq!(clip_i32(10, -3, 7), 7);
        assert_eq!(clip_i32(5, -3, 7), 5);
    }

    /// `splat_intrabc_mv` yazılan blok aday olur; `splat_intraref` aday olmaz.
    #[test]
    fn splat_intrabc_aday_uretir_intraref_uretmez() {
        let mv = Mv { y: 8, x: -16 };
        let tile = TileBounds {
            row_start: 0,
            row_end: 8,
            col_start: 0,
            col_end: 8,
        };
        let mut rf = RefMvs::new(
            32,
            32,
            crate::dsp::refmvs::RefmvsDsp::SCALAR,
            &crate::frame::butce::Butce::sinirsiz(),
        )
        .expect("ızgara");
        // 8x8 (bs=4) intrabc bloğu (0,0)'a yazılır; (2,0)'daki 4x4 blok
        // sol komşusundan aday alır.
        rf.splat_intrabc(0, 0, 2, 2, 4, mv);
        let (stack, cnt, _ctx, _) = rf.find([0, -1], 21, 0, 0, 2, tile);
        assert_eq!(cnt, 1, "intrabc komşusu aday olmalı");
        assert_eq!(stack[0].mv[0], mv);
        // Aynı ızgaraya intraref yazılırsa aday kalmaz.
        rf.splat_intra(0, 0, 2, 2, 4);
        let (_, cnt, _, _) = rf.find([0, -1], 21, 0, 0, 2, tile);
        assert_eq!(cnt, 0, "intraref aday üretmemeli");
    }

    /// Sol-üst çapraz adayı **iki tarama da** yapıldığında eklenir
    /// (`refmvs.c:486`: `(n_rows | n_cols) != ~0U` — `~0U` ile OR her zaman
    /// `~0U` olduğu için bu "VE" demektir). Tile sütununun ilk bloğunda
    /// (`bx4 == tile_col.start`) sol tarama yoktur → çapraz **eklenmez**
    /// (T33'te `test10103` kare 0 · by4=16 · bx4=384'te `n_mvs` 0 ↔ 1 idi).
    #[test]
    fn capraz_aday_iki_tarama_da_gerekir() {
        let mv = Mv { y: 8, x: -16 };
        let mut rf = RefMvs::new(
            32,
            32,
            crate::dsp::refmvs::RefmvsDsp::SCALAR,
            &crate::frame::butce::Butce::sinirsiz(),
        )
        .expect("ızgara"); // iw4 = 8, ih4 = 8
        // Sol-üst çapraz: (by4-1, bx4-1) = (3, 3).
        rf.splat_intrabc(2, 2, 2, 2, 17, mv);
        // Tile sütunu bx4'te başlıyor: sol tarama yok.
        let tile = TileBounds {
            row_start: 0,
            row_end: 8,
            col_start: 4,
            col_end: 8,
        };
        let (_, cnt, _, _) = rf.find([0, -1], 17, 0, 4, 4, tile);
        assert_eq!(cnt, 0, "sol tarama yokken çapraz eklenmemeli");
        // Tile sütunu 0'dan başlarsa iki tarama da yapılır → çapraz eklenir.
        let tile0 = TileBounds {
            row_start: 0,
            row_end: 8,
            col_start: 0,
            col_end: 8,
        };
        let (stack, cnt, _, _) = rf.find([0, -1], 17, 0, 4, 4, tile0);
        assert_eq!(cnt, 1, "iki tarama varken çapraz eklenmeli");
        assert_eq!(stack[0].mv[0], mv);
    }

    /// Üst-sağ adayı `have_row_mvs`'i **yazar** (`refmvs.c:408`); Rust sahte
    /// sayaç kullandığı için `nearest_match` ve `ctx` kayıyordu
    /// (T33'te `test10103` kare 0 · by4=16 · bx4=1024: `ctx` 85 ↔ 51).
    #[test]
    fn ust_sag_aday_have_row_mvs_yazar() {
        let mv = Mv { y: -4, x: 12 };
        let mut rf = RefMvs::new(
            32,
            32,
            crate::dsp::refmvs::RefmvsDsp::SCALAR,
            &crate::frame::butce::Butce::sinirsiz(),
        )
        .expect("ızgara"); // iw4 = 8, ih4 = 8
        // Üst-sağ: (by4-1, bx4+bw4) = (3, 2).
        rf.splat_intrabc(2, 3, 2, 2, 17, mv);
        let tile = TileBounds {
            row_start: 0,
            row_end: 8,
            col_start: 0,
            col_end: 8,
        };
        // EDGE_I444_TOP_HAS_RIGHT = 1 << 0.
        let (stack, cnt, ctx, _) = rf.find([0, -1], 17, 1, 4, 0, tile);
        assert_eq!(cnt, 1, "üst-sağ aday eklenmeli");
        assert_eq!(stack[0].mv[0], mv);
        // nearest_match = have_col + have_row = 0 + 1 = 1;
        // ref_match_count = 1 → refmv_ctx = min(3,4) = 3, newmv_ctx = 3.
        assert_eq!(
            ctx,
            (3 << 4) | 3,
            "ctx üst-sağın have_row_mvs'i ile kurulur"
        );
    }

    /// İkincil satır taraması `by4 & 31 == 0` iken **`by4-3`** mantıksal
    /// satırını okur (`refmvs.c:493-499` + halka eşlemesi `:682-712`).
    /// Rust `.max(0)` ile kare başındaki 0. satıra kırpıyordu.
    #[test]
    fn ikincil_satir_halka_eslemesi() {
        // Kırpma sınırları (bx4=0, bw4=1): x ∈ [-160, 640], y ∈ [-1184, 128].
        let mv_row0 = Mv { y: 8, x: 16 };
        let mv_row29 = Mv { y: -8, x: -16 };
        let mut rf = RefMvs::new(
            64,
            128,
            crate::dsp::refmvs::RefmvsDsp::SCALAR,
            &crate::frame::butce::Butce::sinirsiz(),
        )
        .expect("ızgara"); // iw4 = 16, ih4 = 32
        rf.splat_intrabc(0, 0, 2, 2, 17, mv_row0);
        rf.splat_intrabc(0, 29, 2, 2, 17, mv_row29);
        let tile = TileBounds {
            row_start: 0,
            row_end: 32,
            col_start: 0,
            col_end: 16,
        };
        // 4x4 blok (by4=32, bx4=0): bw4 = bh4 = 1 → max_rows = 2,
        // üst tarama n_rows = 1 verir; n = 2 için ikincil satır = 32-3 = 29.
        let (stack, cnt, _, _) = rf.find([0, -1], 21, 0, 32, 0, tile);
        assert_eq!(cnt, 1, "ikincil satır adayı bulunmalı");
        assert_eq!(
            stack[0].mv[0], mv_row29,
            "by4=32 için ikincil satır 29 olmalı (0 değil)"
        );
    }

    /// Karo refmvs ızgarası kirli yeniden kullanılır (`fork_for_tile`, aynı boyutlu havuz ızgarası):
    /// karo tamamen örtüldükten sonra `save_tile_temporal` çıktısı, ızgara 0xA5/0x55/0xFF ile
    /// zehirlense de temiz (`INVALID_BLOCK`) ızgarayla aynıdır ve sağ dolgu (karo genişliği
    /// dışındaki sütunlar) yazılmaz. (`karo_temporal_haritasi_sag_dolguyu_korur` testinin
    /// gevşetilen "ızgara temiz" iddiasını telafi eder.)
    #[test]
    fn karo_izgarasi_zehirli_havuz_sag_dolgu_cikti_etkilemez() {
        let sentinel = TemporalBlock {
            mv: Mv { y: 123, x: -456 },
            ref_: 6,
        };
        let tile = TileBounds {
            row_start: 0,
            row_end: 8,
            col_start: 0,
            col_end: 8,
        };
        let kos = |grid: Vec<RefBlock>| {
            let mut base = RefMvs::new_empty(32, 32, crate::dsp::refmvs::RefmvsDsp::SCALAR);
            base.mfmv_sign = [1; 7];
            let mut t = base.fork_for_tile(tile, true, grid).expect("karo refmvs");
            // Karo (8x8 4x4-birimi) tamamen örtülür: inter, intra, farklı ref karışımı.
            t.splat_inter(0, 0, 4, 4, 17, Mv { y: 16, x: 24 }, 0, false, 3);
            t.splat_intra(4, 0, 4, 4, 17);
            t.splat_inter(0, 4, 4, 4, 17, Mv { y: -8, x: 40 }, 2, false, 1);
            t.splat_inter(4, 4, 4, 4, 17, Mv { y: 8, x: -8 }, 1, false, 3);
            let stride = 8usize;
            let mut out = alloc::vec![sentinel; stride * 4];
            t.save_tile_temporal(&mut out, stride, 0, tile.row_end, tile.col_end);
            (t.grid.len(), out)
        };
        let temiz_grid = alloc::vec![INVALID_BLOCK; 32 * 32];
        let (n, ref_out) = kos(temiz_grid);
        assert_eq!(n, 32 * 32);
        assert_eq!(ref_out[0].mv, Mv { y: 16, x: 24 });
        // Karo 4 sütun (8x8 birimi) genişliğinde; sonrası sağ dolgu: yazılmaz.
        assert!(ref_out[..4].iter().all(|b| *b != sentinel));
        assert_eq!(ref_out[4], sentinel, "sağ dolgu yazılmamalı");
        for z in [0xA5u8, 0x55, 0xFF] {
            let w = i16::from_ne_bytes([z, z]);
            let zehir = RefBlock {
                mv: [Mv { y: w, x: w }; 2],
                ref_pair: [z as i8; 2],
                bs: z,
                mf: z,
            };
            let (n, out) = kos(alloc::vec![zehir; 32 * 32]);
            assert_eq!(n, 32 * 32);
            assert_eq!(out, ref_out, "zehir {z:#x}: karo temporal çıktısı değişti");
        }
    }

    /// İlerlemeli referansla temporal yükleme (`load_temporal_ilerlemeli`): referansın 8×8
    /// satırları tek tek (gecikmeyle) yayınlanırken yapılan projeksiyon, tamamlanmış referansla
    /// yapılanla bayt bayt aynı olmalı. Pencere beklemesi bir satır eksik olursa (`end - 1`)
    /// okuyucu henüz yayınlanmamış son satırı varsayılan okur ve test düşer.
    #[cfg(feature = "std")]
    #[test]
    fn load_temporal_ilerlemeli_tam_referansla_ayni() {
        use crate::decode::progress::TmvsShared;
        use alloc::sync::Arc;
        use core::sync::atomic::AtomicBool;
        let (w, h) = (256usize, 256usize);
        let rp_stride = w / 8;
        let ih8 = h / 8;
        let kur = || {
            let mut r = RefMvs::new_empty(w, h, crate::dsp::refmvs::RefmvsDsp::SCALAR);
            r.use_ref_frame_mvs = true;
            r.rp_stride = rp_stride;
            r.rp_proj = Arc::new(alloc::vec![TemporalBlock::default(); rp_stride * ih8]);
            r.mfmv = MfmvPlan {
                n_mfmvs: 1,
                mfmv_ref: [4, 0, 0],
                mfmv_ref2cur: [1, 0, 0],
                mfmv_ref2ref: [[1; 7]; 3],
            };
            r
        };
        // Her hücre geçerli ve kendi satırına izdüşer (küçük mv): eksik satır varsayılan kalır.
        let ref_izgara: Vec<TemporalBlock> = (0..rp_stride * ih8)
            .map(|i| TemporalBlock {
                mv: Mv {
                    y: (i / rp_stride) as i16 % 5,
                    x: 3,
                },
                ref_: 1,
            })
            .collect();
        let mut tam = kur();
        {
            let mut refs: [Option<&[TemporalBlock]>; 7] = [None; 7];
            refs[4] = Some(&ref_izgara[..]);
            tam.load_temporal(&refs, None);
        }
        let t = Arc::new(TmvsShared::new_pending(
            alloc::vec![TemporalBlock::default(); rp_stride * ih8],
            rp_stride,
        ));
        let mut yazar = t.writer().expect("yazar");
        let kaynak = ref_izgara.clone();
        let th = std::thread::spawn(move || {
            for r in 0..ih8 {
                std::thread::sleep(core::time::Duration::from_millis(3));
                yazar.publish_rows(r, &kaynak[r * rp_stride..(r + 1) * rp_stride]);
            }
        });
        let mut il = kur();
        {
            let mut refs: [Option<&[TemporalBlock]>; 7] = [None; 7];
            refs[4] = Some(&[]);
            let mut pg: [Option<&TmvsShared>; 7] = [None; 7];
            pg[4] = Some(&t);
            il.load_temporal_ilerlemeli(&refs, &pg, &AtomicBool::new(false))
                .expect("yükleme");
        }
        th.join().expect("yazar iş parçacığı");
        assert_eq!(
            &**il.rp_proj, &**tam.rp_proj,
            "ilerlemeli yükleme tam referanstan farklı"
        );
        assert!(
            tam.rp_proj.iter().any(|b| b.ref_ != 0),
            "test projeksiyonu boş: veri içermiyor"
        );
    }

    /// Tembel pencere yükleme, pencere sırası karıştırılmış okumada bile istekli ilerlemeli yükleme
    /// ile aynı `rp_proj`'u verir (kısa son pencere dahil; kaynak satırları eşzamanlı yayınlanırken).
    #[cfg(feature = "std")]
    #[test]
    fn tembel_pencere_istekli_yuklemeyle_ayni() {
        use crate::decode::progress::TmvsShared;
        use alloc::sync::Arc;
        use core::sync::atomic::AtomicBool;
        let (w, h) = (256usize, 264usize);
        let rp_stride = w / 8;
        let ih8 = h.div_ceil(8);
        assert_eq!(ih8, 33, "son pencere 1 satır");
        let kur = || {
            let mut r = RefMvs::new_empty(w, h, crate::dsp::refmvs::RefmvsDsp::SCALAR);
            r.use_ref_frame_mvs = true;
            r.rp_stride = rp_stride;
            r.rp_proj = Arc::new(alloc::vec![TemporalBlock::default(); rp_stride * ih8]);
            r.mfmv = MfmvPlan {
                n_mfmvs: 1,
                mfmv_ref: [4, 0, 0],
                mfmv_ref2cur: [1, 0, 0],
                mfmv_ref2ref: [[1; 7]; 3],
            };
            r
        };
        let ref_izgara: Vec<TemporalBlock> = (0..rp_stride * ih8)
            .map(|i| TemporalBlock {
                mv: Mv {
                    y: (i / rp_stride) as i16 % 5,
                    x: (i % 7) as i16,
                },
                ref_: 1 + (i % 3) as u8,
            })
            .collect();
        let yeni_kaynak = || {
            let t = Arc::new(TmvsShared::new_pending(
                alloc::vec![TemporalBlock::default(); rp_stride * ih8],
                rp_stride,
            ));
            let mut yazar = t.writer().expect("yazar");
            let kaynak = ref_izgara.clone();
            let th = std::thread::spawn(move || {
                for r in 0..ih8 {
                    std::thread::sleep(core::time::Duration::from_millis(1));
                    yazar.publish_rows(r, &kaynak[r * rp_stride..(r + 1) * rp_stride]);
                }
            });
            (t, th)
        };
        // İstekli referans.
        let (t, th) = yeni_kaynak();
        let mut istekli = kur();
        {
            let mut refs: [Option<&[TemporalBlock]>; 7] = [None; 7];
            refs[4] = Some(&[]);
            let mut pg: [Option<&TmvsShared>; 7] = [None; 7];
            pg[4] = Some(&t);
            istekli
                .load_temporal_ilerlemeli(&refs, &pg, &AtomicBool::new(false))
                .expect("istekli yükleme");
        }
        th.join().expect("yazar");
        assert!(
            istekli.rp_proj.iter().any(|b| b.ref_ != 0),
            "test projeksiyonu boş"
        );
        // Tembel: pencereler son → ilk → ikinci sırayla, sonra hücre hücre okunarak karşılaştırılır.
        let (t, th) = yeni_kaynak();
        let mut tembel = kur();
        tembel.rp_proj = Arc::new(Vec::new());
        let mut kaynak: [Option<Arc<TmvsShared>>; 7] = [None, None, None, None, None, None, None];
        kaynak[4] = Some(Arc::clone(&t));
        let mut ilerlemeli = [false; 7];
        ilerlemeli[4] = true;
        tembel.tembel_kur(kaynak, ilerlemeli, Arc::new(AtomicBool::new(false)));
        assert!(tembel.rp_tembel.is_some());
        let pencere_say = ih8.div_ceil(16);
        for k in [pencere_say - 1, 0, 1] {
            tembel
                .rp_pencere_hazirla(k * 16, (k * 16 + 16).min(ih8))
                .expect("pencere");
        }
        for idx in 0..rp_stride * ih8 {
            assert_eq!(
                tembel.rp_hucre(idx),
                istekli.rp_proj[idx],
                "hücre {idx} istekli yüklemeden farklı"
            );
        }
        // Kare dışı indeks varsayılan.
        assert_eq!(
            tembel.rp_hucre(rp_stride * ih8 + 5),
            TemporalBlock::default()
        );
        assert!(!tembel.rp_basarisiz());
        th.join().expect("yazar");
        // İptal: yayınlanmayan kaynakta yükleme hata verir ve başarısızlığı işaretler.
        let bos = Arc::new(TmvsShared::new_pending(
            alloc::vec![TemporalBlock::default(); rp_stride * ih8],
            rp_stride,
        ));
        let mut iptalli = kur();
        iptalli.rp_proj = Arc::new(Vec::new());
        let mut kaynak: [Option<Arc<TmvsShared>>; 7] = [None, None, None, None, None, None, None];
        kaynak[4] = Some(bos);
        let mut ilerlemeli = [false; 7];
        ilerlemeli[4] = true;
        iptalli.tembel_kur(kaynak, ilerlemeli, Arc::new(AtomicBool::new(true)));
        assert!(iptalli.rp_pencere_hazirla(0, 16).is_err());
        assert!(iptalli.rp_basarisiz());
    }

    /// SB satırı başına kayıt ([`TmvsSatir`]: karo sütunu × SB satırı `kaydet` → `tamamla`) kare
    /// sonu `save_temporal` ile aynı haritayı üretir; eksik kayıtta `tamamla` tüm kareyi kaydeder.
    #[test]
    fn sb_satiri_kaydi_kare_sonu_kaydiyla_ayni() {
        use crate::{cpu::CpuFlags, dsp::DspDispatch};
        let algilanan = *DspDispatch::select(CpuFlags::detect()).refmvs();
        for dsp in [crate::dsp::refmvs::RefmvsDsp::SCALAR, algilanan] {
            // 168x136 piksel: iw4 = 42, ih4 = 34 (son SB satırı ve son sütun kısmi).
            let mut rf =
                RefMvs::new(168, 136, dsp, &crate::frame::butce::Butce::sinirsiz()).expect("rf");
            rf.mfmv_sign = [1, 0, 1, 1, 0, 1, 1];
            let mut durum = 0x2545_f491_4f6c_dd1du64;
            let mut sonraki = move || {
                durum ^= durum << 13;
                durum ^= durum >> 7;
                durum ^= durum << 17;
                durum
            };
            for by in (0..rf.ih4).step_by(2) {
                for bx in (0..rf.iw4).step_by(2) {
                    let mv = Mv {
                        y: (sonraki() % 9000) as i16 - 4500,
                        x: (sonraki() % 9000) as i16 - 4500,
                    };
                    if sonraki() % 5 == 0 {
                        rf.splat_intra(bx, by, 2, 2, 17);
                    } else {
                        rf.splat_inter(bx, by, 2, 2, 17, mv, (sonraki() % 8) as i8, false, 3);
                    }
                }
            }
            let stride = 32;
            let satir = (rf.ih4 >> 1).max(1);
            let mut beklenen = alloc::vec![TemporalBlock::default(); stride * satir];
            rf.save_temporal(&mut beklenen, stride);
            assert!(beklenen.iter().any(|t| !t.is_empty()), "test haritası boş");

            // İki karo sütunu (0..16, 16..42), SB64 satırları (8×8 satır 8): 2 x 3 kayıt.
            let mut out = alloc::vec![TemporalBlock::default(); stride * satir];
            let mut ts = TmvsSatir::new(None, Some((&mut out[..], stride)), 8);
            for sby in 0..rf.ih4.div_ceil(16) {
                for (c0, c1) in [(0, 16), (16, 42)] {
                    ts.kaydet(&rf, sby, c0, c1);
                }
            }
            assert_eq!(ts.kayit, 6, "kayıt sayısı");
            ts.tamamla(&rf, 6);
            assert_eq!(out, beklenen, "SB satırı kaydı");

            // Eksik kayıt: `tamamla` tüm kareyi kaydeder.
            let mut out = alloc::vec![TemporalBlock::default(); stride * satir];
            let mut ts = TmvsSatir::new(None, Some((&mut out[..], stride)), 8);
            ts.kaydet(&rf, 0, 0, 16);
            ts.tamamla(&rf, 6);
            assert_eq!(out, beklenen, "eksik kayıt");
        }
    }

    /// Kayan ızgara ([`RefMvs::izgara_kaydir`]) tam ızgarayla aynıdır: SB satırları sırayla
    /// yazılıp kaydedilirken geçerli satırlar ve üstteki 5 satır aynı okunur, kayıt haritası aynıdır.
    #[test]
    fn kayan_izgara_tam_izgarayla_ayni() {
        use crate::{cpu::CpuFlags, dsp::DspDispatch};
        let algilanan = *DspDispatch::select(CpuFlags::detect()).refmvs();
        for dsp in [crate::dsp::refmvs::RefmvsDsp::SCALAR, algilanan] {
            for (sb4, yukseklik) in [(16, 392), (32, 392), (16, 120), (32, 520)] {
                let kur = || {
                    let b = crate::frame::butce::Butce::sinirsiz();
                    let mut rf = RefMvs::new(168, yukseklik, dsp, &b).expect("rf");
                    rf.mfmv_sign = [1, 0, 1, 1, 0, 1, 1];
                    rf
                };
                let (mut tam, mut kayan) = (kur(), kur());
                let stride = 32;
                let satir = (tam.ih4 >> 1).max(1);
                let bos = alloc::vec![TemporalBlock::default(); stride * satir];
                let (mut out_t, mut out_k) = (bos.clone(), bos.clone());
                let mut ts_t = TmvsSatir::new(None, Some((&mut out_t[..], stride)), sb4 >> 1);
                let mut ts_k = TmvsSatir::new(None, Some((&mut out_k[..], stride)), sb4 >> 1);
                let mut durum = 0x9e37_79b9_7f4a_7c15u64;
                let mut sonraki = move || {
                    durum ^= durum << 13;
                    durum ^= durum >> 7;
                    durum ^= durum << 17;
                    durum
                };
                let n_sb = tam.ih4.div_ceil(sb4);
                for sby in 0..n_sb {
                    kayan.izgara_kaydir(sby * sb4);
                    let (y0, y1) = (sby * sb4, ((sby + 1) * sb4).min(tam.ih4));
                    for by in (y0..y1).step_by(4) {
                        for bx in (0..tam.iw4).step_by(4) {
                            let mv = Mv {
                                y: (sonraki() % 9000) as i16 - 4500,
                                x: (sonraki() % 9000) as i16 - 4500,
                            };
                            let r = (sonraki() % 8) as i8;
                            for rf in [&mut tam, &mut kayan] {
                                rf.splat_inter(bx, by, 4, 4, 14, mv, r, false, 3);
                            }
                        }
                    }
                    for y in y0.saturating_sub(5)..y1 {
                        for x in 0..tam.iw4 {
                            let b = tam.block_at(x, y);
                            assert_eq!(kayan.block_at(x, y), b, "sb4 {sb4} ({x}, {y})");
                            assert_eq!(kayan.block_in_tile(x, y), b);
                        }
                    }
                    ts_t.kaydet(&tam, sby, 0, tam.iw4);
                    ts_k.kaydet(&kayan, sby, 0, kayan.iw4);
                }
                ts_t.tamamla(&tam, n_sb);
                assert!(out_t.iter().any(|t| !t.is_empty()), "test haritası boş");
                assert_eq!(out_k, out_t, "sb4 {sb4} kayıt");
            }
        }
    }

    /// ST kare düzeninin küçük tamponları (kayan ızgara, tek pencerelik `rp_proj`,
    /// önceki kareden kalan içerikli MV haritası) tam kare tamponlarıyla aynı adayları, projeksiyonu ve
    /// haritayı verir. Yükseklikler son pencereyi / SB satırını kısa bırakır; genişlik 128'in katı
    /// değildir (haritanın sağ dolgusu).
    #[cfg(all(feature = "std", not(target_arch = "wasm32"), not(miri)))]
    #[test]
    fn st_kare_tamponlari_tam_kareyle_ayni() {
        use crate::{cpu::CpuFlags, dsp::DspDispatch};
        use alloc::sync::Arc;
        let algilanan = *DspDispatch::select(CpuFlags::detect()).refmvs();
        let bayat = TemporalBlock {
            mv: Mv { y: 77, x: -77 },
            ref_: 5,
        };
        // Alt köşe adayları yalnız iki kenarı da en az 8 piksel olan blokta okunur: boylar o yolu,
        // tek hücreli ince bloğu ve pencere altına dayanan büyük bloğu birlikte sınar.
        let boylar = [[4u8, 4], [2, 4], [4, 1], [8, 8]].map(|b| {
            (0..t::BLOCK_DIMENSIONS.len())
                .find(|&k| t::BLOCK_DIMENSIONS[k][..2] == b)
                .expect("blok boyu") as u8
        });
        let mut zamansal = 0u32;
        for dsp in [crate::dsp::refmvs::RefmvsDsp::SCALAR, algilanan] {
            for (sb4, yukseklik) in [(16usize, 392usize), (32, 392), (16, 200), (32, 520)] {
                let genislik = 424usize;
                let stride = ((genislik + 127) & !127) >> 3;
                let ih8 = yukseklik.div_ceil(8);
                let kur = |rp_satir: usize| {
                    let b = crate::frame::butce::Butce::sinirsiz();
                    let mut rf = RefMvs::new(genislik, yukseklik, dsp, &b).expect("rf");
                    rf.mfmv_sign = [1, 0, 1, 1, 0, 1, 1];
                    rf.pocdiff = [1, 2, 3, -1, -2, -3, 4];
                    rf.use_ref_frame_mvs = true;
                    rf.hdr_use_ref_frame_mvs = true;
                    rf.rp_stride = stride;
                    rf.rp_proj = Arc::new(alloc::vec![TemporalBlock::default(); stride * rp_satir]);
                    rf.mfmv = MfmvPlan {
                        n_mfmvs: 2,
                        mfmv_ref: [4, 0, 0],
                        mfmv_ref2cur: [1, -2, 0],
                        mfmv_ref2ref: [[1; 7], [2; 7], [0; 7]],
                    };
                    rf
                };
                let (mut tam, mut dar) = (kur(ih8), kur(0));
                dar.rp_pencere_kur().expect("pencere");
                assert_eq!(dar.rp_proj.len(), stride * RP_PENCERE);
                let mut durum = 0x9e37_79b9_7f4a_7c15u64;
                let mut sonraki = move || {
                    durum ^= durum << 13;
                    durum ^= durum >> 7;
                    durum ^= durum << 17;
                    durum
                };
                let kaynak: Vec<TemporalBlock> = (0..stride * ih8)
                    .map(|_| TemporalBlock {
                        mv: Mv {
                            y: (sonraki() % 200) as i16 - 100,
                            x: (sonraki() % 200) as i16 - 100,
                        },
                        ref_: (sonraki() % 8) as u8,
                    })
                    .collect();
                let mut refs: [Option<&[TemporalBlock]>; 7] = [None; 7];
                refs[0] = Some(&kaynak[..]);
                refs[4] = Some(&kaynak[..]);
                let mut out_t = alloc::vec![TemporalBlock::default(); stride * ih8];
                let mut out_d = alloc::vec![bayat; stride * ih8];
                let mut ts_t = TmvsSatir::new(Some(refs), Some((&mut out_t[..], stride)), sb4 >> 1);
                let mut ts_d = TmvsSatir::new(Some(refs), Some((&mut out_d[..], stride)), sb4 >> 1);
                let tile = TileBounds {
                    row_start: 0,
                    row_end: tam.ih4,
                    col_start: 0,
                    col_end: tam.iw4,
                };
                let iw4 = tam.iw4;
                let n_sb = tam.ih4.div_ceil(sb4);
                for sby in 0..n_sb {
                    dar.izgara_kaydir(sby * sb4);
                    ts_t.yukle(&mut tam, sby);
                    ts_d.yukle(&mut dar, sby);
                    let pencere = (sby * (sb4 >> 1)) & !(RP_PENCERE - 1);
                    for y8 in pencere..pencere + RP_PENCERE {
                        for x8 in 0..stride {
                            assert_eq!(
                                paketle_hucre(
                                    dar.rp_hucre((y8 - usize::from(dar.rp_taban)) * stride + x8)
                                ),
                                paketle_hucre(tam.rp_hucre(y8 * stride + x8)),
                                "sb4 {sb4} {yukseklik} projeksiyon ({x8}, {y8})"
                            );
                        }
                    }
                    let (y0, y1) = (sby * sb4, ((sby + 1) * sb4).min(tam.ih4));
                    // Çözüm sırası: 32 × 32'lik bölgeler satır satır, her biri dört 16 × 16. Bir blok
                    // yalnız çözülmüş hücreye bakar; satır satır 16 × 16 gezilseydi 32 × 32 blok sol
                    // sütunun henüz çözülmemiş alt yarısını okurdu.
                    let sira = (y0..y1).step_by(8).flat_map(|by| {
                        (0..iw4).step_by(8).flat_map(move |bx| {
                            [(0, 0), (4, 0), (0, 4), (4, 4)].map(|(x, y)| (bx + x, by + y))
                        })
                    });
                    for (bx, by) in sira.filter(|&(x, y)| x < iw4 && y < y1) {
                        let r0 = (sonraki() % 7) as i8 + 1;
                        let cift = [[r0, -1], [r0, r0 % 7 + 1]][(sonraki() & 1) as usize];
                        // Sağ alt 16 × 16'nın sağ üstü henüz çözülmemiştir.
                        let sag_alt = bx % 8 == 4 && by % 8 == 4;
                        let kenar = if sag_alt { 0 } else { (sonraki() & 3) as u8 };
                        // 32 × 32 blok yalnız kendi hizasında geçerlidir.
                        let boy = if bx % 8 == 0 && by % 8 == 0 { 4 } else { 3 };
                        let bs = boylar[(sonraki() % boy) as usize];
                        let a = tam.find(cift, bs, kenar, by, bx, tile);
                        let b = dar.find(cift, bs, kenar, by, bx, tile);
                        zamansal += a.3;
                        assert_eq!((a.1, a.2, a.3), (b.1, b.2, b.3), "sb4 {sb4} ({bx}, {by})");
                        for (p, q) in a.0.iter().zip(&b.0).take(a.1) {
                            assert_eq!((p.mv, p.weight), (q.mv, q.weight), "({bx}, {by})");
                        }
                        let mv = Mv {
                            y: (sonraki() % 9000) as i16 - 4500,
                            x: (sonraki() % 9000) as i16 - 4500,
                        };
                        // Referans −1 (intra) … 6.
                        let r = (sonraki() % 8) as i8 - 1;
                        for rf in [&mut tam, &mut dar] {
                            rf.splat_inter(bx, by, 4, 4, boylar[0], mv, r, false, 3);
                        }
                    }
                    // Son SB satırı kaydedilmez: yarıda kalan kayıtta bayat içerik görünmemeli.
                    if sby + 1 < n_sb {
                        ts_t.kaydet(&tam, sby, 0, tam.iw4);
                        ts_d.temizle(&dar, sby);
                        ts_d.kaydet(&dar, sby, 0, dar.iw4);
                    }
                }
                ts_d.kalani_temizle(n_sb);
                assert!(out_t.iter().any(|t| !t.is_empty()), "test haritası boş");
                assert_eq!(out_d, out_t, "sb4 {sb4} {yukseklik} harita");
            }
        }
        assert!(zamansal > 1000, "zamansal aday sınanmadı: {zamansal}");
    }

    /// M4-D ST kare düzeni: 16 satırlık pencerelerin sırayla yüklenmesi (`load_temporal_pencere`)
    /// tam kare yüklemesiyle aynı `rp_proj`'u üretmeli; yükseklik 16'nın katı değil (son pencere
    /// kısa) ve algılanan ISA'nın `load_tmvs`'i kullanılır (sözleşme denetimli SIMD yolu). Önceki
    /// 8 satır hizalı SB satırı yüklemesi son kısa pencerede sözleşmeyi bozup yüklemeyi atlıyordu.
    #[cfg(all(feature = "std", not(target_arch = "wasm32"), not(miri)))]
    #[test]
    fn load_temporal_pencere_tam_kareyle_ayni() {
        use crate::{cpu::CpuFlags, dsp::DspDispatch};
        use alloc::sync::Arc;
        let dsp = *DspDispatch::select(CpuFlags::detect()).refmvs();
        for (w, h) in [(432usize, 240usize), (256, 136), (128, 72)] {
            let rp_stride = ((w + 127) & !127) >> 3;
            let ih8 = h.div_ceil(8);
            let kur = || {
                let mut r = RefMvs::new_empty(w, h, dsp);
                r.use_ref_frame_mvs = true;
                r.rp_stride = rp_stride;
                r.rp_proj = Arc::new(alloc::vec![
                    TemporalBlock {
                        mv: Mv { y: 7, x: 7 },
                        ref_: 3,
                    };
                    rp_stride * ih8
                ]);
                r.mfmv = MfmvPlan {
                    n_mfmvs: 1,
                    mfmv_ref: [4, 0, 0],
                    mfmv_ref2cur: [1, 0, 0],
                    mfmv_ref2ref: [[1; 7]; 3],
                };
                r
            };
            let ref_izgara: Vec<TemporalBlock> = (0..rp_stride * ih8)
                .map(|i| TemporalBlock {
                    mv: Mv {
                        y: ((i / rp_stride) % 5) as i16 * 9,
                        x: ((i % rp_stride) % 3) as i16 * 11,
                    },
                    ref_: 1 + (i % 2) as u8,
                })
                .collect();
            let mut refs: [Option<&[TemporalBlock]>; 7] = [None; 7];
            refs[4] = Some(&ref_izgara[..]);
            let mut tam = kur();
            tam.load_temporal(&refs, None);
            let mut pen = kur();
            for p in 0..ih8.div_ceil(16) {
                pen.load_temporal_pencere(&refs, p);
            }
            assert_eq!(
                &**pen.rp_proj, &**tam.rp_proj,
                "{w}x{h}: pencere yüklemesi tam kareden farklı"
            );
            // Bayat başlangıç değeri hiçbir satırda kalmamalı (her satır geçersiz kılınır).
            let son = (ih8 - 1) * rp_stride;
            assert!(
                pen.rp_proj[son..son + w / 8]
                    .iter()
                    .all(|b| b.ref_ != 3 || b.mv != Mv { y: 7, x: 7 }),
                "{w}x{h}: son satır yüklenmedi"
            );
        }
    }

    #[test]
    fn karo_temporal_haritasi_sag_dolguyu_korur() {
        let sentinel = TemporalBlock {
            mv: Mv { y: 123, x: -456 },
            ref_: 6,
        };
        let tile = TileBounds {
            row_start: 0,
            row_end: 2,
            col_start: 0,
            col_end: 4,
        };
        let mut base = RefMvs::new_empty(32, 32, crate::dsp::refmvs::RefmvsDsp::SCALAR);
        base.mfmv_sign = [1; 7];
        let mut reused = alloc::vec![INVALID_BLOCK; 32 * 32];
        reused[0].mv[0] = Mv::ZERO;
        let mut tile_rmv = base.fork_for_tile(tile, true, reused).expect("tile refmvs");
        // Aynı boyutlu havuz ızgarası baştan doldurulmaz (kare ızgarası gibi): yalnız
        // boyut sözleşmesi denetlenir; okunan her hücre okunmadan önce yazılır.
        assert_eq!(tile_rmv.grid.len(), 32 * 32);
        tile_rmv.splat_inter(0, 0, 2, 2, 17, Mv { y: 16, x: 24 }, 0, false, 3);
        tile_rmv.splat_intra(2, 0, 2, 2, 17);

        let stride = 8usize;
        let mut out = alloc::vec![sentinel; stride * 4];
        tile_rmv.save_tile_temporal(&mut out, stride, 0, tile.row_end, tile.col_end);

        assert_eq!(out[0].mv, Mv { y: 16, x: 24 });
        assert_eq!(out[0].ref_, 1);
        assert!(out[1].is_empty());
        assert_eq!(
            out[2], sentinel,
            "karo genişliği dışındaki dolgu yazılmamalı"
        );
    }
}

#[cfg(test)]
mod tasma_testleri {
    use super::{Mv, get_gmv_2d};
    use crate::bitstream::frame_header::{WarpedMotionParams, WarpedMotionType};

    /// P38 taşma sınıfı: global hareket izdüşümü (`get_gmv_2d`, dav1d
    /// `refmvs.c` `get_gmv_2d`) AV1 sınırında `i32`'de taşmaz. Bit akışının
    /// verebildiği en uç matris (dav1d `read_gm_params`: `mat[2]−2^16`,
    /// `mat[3]` ∈ [−2^13, 2^13], öteleme ∈ [−2^22, 2^22]) ve 65 536 piksellik
    /// karenin son bloğu: |xc| ≤ 2·2^13·65 595 + 2^22 < 2^31. Robust profilde
    /// (`overflow-checks`) taşma panik olurdu.
    #[test]
    fn tasma_gmv_izdusumu_av1_sinirinda_tasmaz() {
        for isaret in [1i32, -1] {
            let gmv = WarpedMotionParams {
                kind: WarpedMotionType::Affine,
                matrix: [
                    isaret * (1 << 22),
                    isaret * (1 << 22),
                    (1 << 16) + isaret * (1 << 13),
                    isaret * (1 << 13),
                    isaret * (1 << 13),
                    (1 << 16) + isaret * (1 << 13),
                ],
            };
            for hp in [false, true] {
                let mv: Mv = get_gmv_2d(&gmv, 16_383, 16_383, 32, 32, hp, false);
                let _ = (mv.x, mv.y);
            }
        }
    }

    #[test]
    fn genisletilmis_aday_negasyonu_i16_min_bileseninde_paniklemez() {
        use super::{
            Candidate, Mv, RefBlock, add_compound_extended_candidate, add_single_extended_candidate,
        };

        let blk = RefBlock {
            mv: [
                Mv {
                    y: i16::MIN,
                    x: 123,
                },
                Mv {
                    y: -456,
                    x: i16::MIN,
                },
            ],
            ref_pair: [1, 2],
            bs: 0,
            mf: 0,
        };
        let sign_bias = [1u8, 1, 0, 0, 0, 0, 0];
        let mut stack = [Candidate::default(); 8];
        let mut cnt = 0usize;
        add_single_extended_candidate(&mut stack, &mut cnt, blk, 0, &sign_bias);
        assert_eq!(cnt, 2);
        assert_eq!(
            stack[0].mv[0],
            Mv {
                y: i16::MIN,
                x: -123
            }
        );
        assert_eq!(
            stack[1].mv[0],
            Mv {
                y: 456,
                x: i16::MIN
            }
        );

        let mut same = [Candidate::default(); 4];
        let mut same_count = [0usize; 4];
        add_compound_extended_candidate(&mut same, &mut same_count, blk, 0, 0, [3, 4], &sign_bias);
        assert_eq!(same_count[2], 2);
        assert_eq!(same_count[3], 2);
    }
}
