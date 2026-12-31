//! Intra kare çözme uçtan uca — S2b.3.
//!
//! Bu modül dav1d `src/decode.c` (tile/superblock/partition/intra blok
//! sözdizimi) ve `src/recon_tmpl.c` (`dav1d_recon_b_intra`, `decode_coefs`
//! çağrıları) C yolunun birebir karşılığıdır. Kapsam **yalnız intra
//! karelerdir** (KEY / INTRA_ONLY) ve seçim kuralı gereği filtreler kapalıdır.
//!
//! ## Kaynak eşlemesi (dav1d @ `99f3354`, salt-okunur)
//!
//! | Kural | dav1d satırı | AV1 § |
//! |---|---|---|
//! | kare boyutları, sb128, sbh | `decode.c` 3334-3528 | 5.9.1 |
//! | tile/sbrow döngüsü | `decode.c` 3203-3248, 2601-2756 | 5.10, 5.11 |
//! | `setup_tile`, CDF kopyası, MSAC | `decode.c` 2431-2516 | 5.10.1 |
//! | partition ağacı + bağlam | `decode.c` 2123-2395 | 5.11.4 |
//! | `decode_b` intra yolu | `decode.c` 683-1260 | 5.11.5-5.11.27 |
//! | segment id / skip / cdef / delta q-lf | `decode.c` 820-1000 | 5.11.8-5.11.11 |
//! | y/uv mod, açı deltası, CfL, palette | `decode.c` 1050-1215 | 5.11.12-5.11.20 |
//! | tx boyutu (implicit split) | `decode.c` 1218-1240, `recon_tmpl.c` 731-937 | 5.11.21 |
//! | `dav1d_recon_b_intra` | `recon_tmpl.c` 1176-1556 | 7.11.2, 7.11.3 |
//! | `read_pal_plane`/`read_pal_indices` | `recon_tmpl.c` 2172-2310 | 5.11.18 |
//! | `get_cur_frame_segid` | `env.h` 439-460 | 5.11.8 |
//! | kare çıkışı/yaşamı | `src/lib.c` 438-483, `decode.c` 3529-3555 | 7.20 |
//!
//! ## Bilinçli sınırlar
//!
//! - Araç reddi yoktur (S2d.1): inter tahmin, intrabc, deblocking, CDEF,
//!   LR, superres ve kuantizasyon matrisi çözülür. Film grain kare çözümünün
//!   parçası değildir; yalnız çıktı kopyasına uygulanır
//!   ([`crate::decode::filmgrain`]) ve referans grain'siz kalır.
//! - Kare çözümü **tek iş parçacıklı** ve **durumsuzdur**: intra kareler
//!   önceki kare piksellerine bağımlı değildir (primary_ref_frame = NONE).
//! - Loop filter kapalı olduğundan `ipred_edge` yedeği yerine doğrudan
//!   düzlem pikselleri okunur (dav1d `decode.c:2111-2135` ile eşdeğer).
//! - Pikseller 128'e hizalanmış geçici `PicBuf` üzerinde çözülür (dav1d
//!   `dav1d_default_picture_alloc`), görünür alan `Frame`'e kopyalanır.

#![forbid(unsafe_code)]

use crate::bitstream::SequenceHeader;
use crate::bitstream::frame_header::{FrameHeader, FrameType, SegmentationData, TxfmMode};
use crate::decode::cdef::cdef_idx_slot;
use crate::decode::coef::{CoefEnv, QM_YOK, decode_coefs};
use crate::decode::edge_tree::{
    EDGE_ALL_LEFT_HAS_BOTTOM, EDGE_ALL_TOP_HAS_RIGHT, EDGE_ALL_TR_AND_BL,
    EDGE_I444_LEFT_HAS_BOTTOM, EDGE_I444_TOP_HAS_RIGHT, EdgeTree, NodeId,
};
use crate::decode::ipred_prepare::{
    KenarSabit, chroma_edge_masks, prepare_intra_edges, prepare_intra_edges_ctx,
};
use crate::decode::loopfilter::LpfCtx;
use crate::decode::palet;
use crate::decode::probe;
use crate::decode::refmvs::{Candidate, Mv, RefBlock, RefMvs, TileBounds, TmvsSatir, get_gmv_2d};
use crate::decode::refmvs_tmvs::TemporalBlock;
use crate::decode::warpv;
use crate::dsp::ipred::Edge;
use crate::dsp::itx::{TxSize, TxType};
use crate::dsp::{BitDepthDsp, DspDispatch};
use crate::entropy::CdfContext;
use crate::entropy::cdf_layout as layout;
use crate::entropy::msac::{MsacContext, ulog2};
use crate::error::{Error, Result, SizeStage};
use crate::frame::butce::{Butce, dizi_bayti};
use crate::frame::{BitDepth, ChromaFormat};
use crate::kisa::fill_kisa;
use crate::sync::OnceLock;
use crate::tables::decode as t;
use alloc::format;
use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;

mod baglam;
#[cfg(all(feature = "std", not(target_arch = "wasm32")))]
mod gorev_karesi;
mod iki_gecis;
#[cfg(all(feature = "std", not(target_arch = "wasm32")))]
mod sb_dongusu;
#[cfg(all(test, feature = "std", not(target_arch = "wasm32")))]
pub(crate) use gorev_karesi::{D1_KARE_TEST, D1_ZORLA_TEST};
#[cfg(all(feature = "std", not(target_arch = "wasm32")))]
pub(crate) use gorev_karesi::{
    d1_agir_kare, m4d_kisma_olcumu, m4d_mt_ayarla, m4d_mt_kare_sayisi, m4d_rezervasyon_olcumu,
};
#[cfg(all(feature = "std", not(target_arch = "wasm32")))]
pub(crate) use sb_dongusu::{m4d_kare_sayisi, m4d_kipi_ayarla};

/// İki geçişli karo çözüm kipini ortam değişkeninden bağımsız ayarlar (test/tanılama).
#[cfg_attr(not(feature = "std"), allow(dead_code))]
pub(crate) fn iki_gecis_kipi_ayarla(kip: u8) {
    iki_gecis::KIP_ZORLA.store(kip, core::sync::atomic::Ordering::Relaxed);
}

/// Ayrık iki geçiş kipini ortam değişkeninden bağımsız ayarlar (`0` kapalı, `1` açık, `255` ortam).
#[cfg_attr(not(feature = "std"), allow(dead_code))]
pub(crate) fn ayrik_kipi_ayarla(kip: u8) {
    iki_gecis::AYRIK_ZORLA.store(kip, core::sync::atomic::Ordering::Relaxed);
}

/// Ayrık kipte çözülen kare sayısı (test/tanılama).
#[cfg_attr(not(feature = "std"), allow(dead_code))]
pub(crate) fn ayrik_kare_sayisi() -> usize {
    iki_gecis::AYRIK_KARE.load(core::sync::atomic::Ordering::Relaxed)
}

/// Geçiş 1 birleştirmesi bitince çağrılan yayın kancası (tmvs, segmap).
type P1Yayin<'k> = dyn FnMut(&mut Vec<TemporalBlock>, &mut Vec<u8>) -> Result<()> + 'k;

/// İki geçişli çözülen karo sayısı (test/tanılama).
#[cfg_attr(not(feature = "std"), allow(dead_code))]
pub(crate) fn iki_gecis_karo_sayisi() -> usize {
    iki_gecis::IKI_GECIS_KARO.load(core::sync::atomic::Ordering::Relaxed)
}

// --- kare düzeyi sabitler -------------------------------------------------

/// `BL_128X128`.
const BL_128X128: u8 = 0;
/// `BL_64X64`.
const BL_64X64: u8 = 1;
/// `BL_8X8`.
const BL_8X8: u8 = 4;

/// `BS_4x4`.
const BS_4X4: u8 = 21;

/// `TX_4X4`.
const TX_4X4: u8 = 0;
/// `TX_64X64`.
const TX_64X64: u8 = 4;

/// Inter tahmin modları (`enum InterPredMode`, `levels.h:200-206`).
const NEARESTMV: u8 = 0;
/// `NEARMV`.
const NEARMV: u8 = 1;
/// `GLOBALMV`.
const GLOBALMV: u8 = 2;
/// `NEWMV`.
const NEWMV: u8 = 3;

/// `enum DRL_PROXIMITY` (`levels.h:208-213`).
const NEAREST_DRL: u8 = 0;
/// `NEARER_DRL`.
const NEARER_DRL: u8 = 1;
/// `NEAR_DRL`.
const NEAR_DRL: u8 = 2;

/// `COMP_INTER_NONE`.
const COMP_INTER_NONE: u8 = 0;
/// `COMP_INTER_WEIGHTED_AVG`.
const COMP_INTER_WEIGHTED_AVG: u8 = 1;
/// `COMP_INTER_AVG`.
const COMP_INTER_AVG: u8 = 2;
/// `COMP_INTER_SEG`.
const COMP_INTER_SEG: u8 = 3;
/// `COMP_INTER_WEDGE`.
const COMP_INTER_WEDGE: u8 = 4;

/// `INTER_INTRA_BLEND` (`levels.h`).
const INTER_INTRA_BLEND: u8 = 1;
/// `INTER_INTRA_WEDGE`.
const INTER_INTRA_WEDGE: u8 = 2;
/// `II_SMOOTH_PRED`.
const II_SMOOTH_PRED: u8 = 3;
/// `SMOOTH_PRED` (`enum IntraPredMode`).
const SMOOTH_PRED: u8 = 9;

/// `enum CompInterPredMode` sırasıyla `dav1d_comp_inter_pred_modes`.
const COMP_INTER_PRED_MODES: [[u8; 2]; 8] = [
    [NEARESTMV, NEARESTMV],
    [NEARMV, NEARMV],
    [NEARESTMV, NEWMV],
    [NEWMV, NEARESTMV],
    [NEARMV, NEWMV],
    [NEWMV, NEARMV],
    [GLOBALMV, GLOBALMV],
    [NEWMV, NEWMV],
];

/// `enum MotionMode` (`levels.h`): öteleme.
const MM_TRANSLATION: u8 = 0;
/// OBMC.
const MM_OBMC: u8 = 1;
/// Yerel warp.
const MM_WARP: u8 = 2;

/// `N_SWITCHABLE_FILTERS` (`headers.h:71`).
const N_SWITCHABLE_FILTERS: u8 = 3;
/// `DAV1D_FILTER_8TAP_REGULAR`.
const FILTER_8TAP_REGULAR: u8 = 0;
/// `DAV1D_FILTER_8TAP_SMOOTH`.
const FILTER_8TAP_SMOOTH: u8 = 1;
/// `DAV1D_FILTER_8TAP_SHARP`.
const FILTER_8TAP_SHARP: u8 = 2;
/// `DAV1D_FILTER_BILINEAR` (`levels.h:72`).
const FILTER_BILINEAR: u8 = 3;

/// `DC_PRED`.
const DC_PRED: u8 = 0;
/// `VERT_PRED`.
const VERT_PRED: u8 = 1;
/// `VERT_LEFT_PRED`.
const VERT_LEFT_PRED: u8 = 8;
/// `FILTER_PRED`.
const FILTER_PRED: u8 = 13;
/// `CFL_PRED`.
const CFL_PRED: u8 = 13;

/// `cfl_allowed_mask` (`src/tables.h:70-84`): BS_32x32..BS_4x4.
// dav1d `src/tables.h:70-84`: BS_32x32..BS_4x4, ancak **BS_16x64 (bit 10)
// hariç**. `0x3fff80` bit 10'u da içerir; bu, 16x64 bloklarda CfL'e izin
// verip `uv_mode` CDF'sini 13 sembolle okur (dav1d 12) ve izi kaydırır.
const CFL_ALLOWED_MASK: u32 = 0x003f_fb80;

/// Kare içi renk önbelleği (3 düzlem × 8 renk).
type Palette = [[u16; 8]; 3];

/// 128'e hizalanmış geçici resim tamponu (dav1d varsayılan ayırıcısı).
///
/// Genişlik ve yükseklik 128'in katına yuvarlanır; böylece kenardaki bloklar
/// tam tx boyutunu görünür alanın dışına yazabilir (dav1d
/// `src/picture.c:46-78`).
#[allow(dead_code)]
#[derive(Clone)]
pub(crate) struct PicBuf {
    pub(crate) data: [Vec<u8>; 3],
    pub(crate) stride: [usize; 3],
    pub(crate) x_base: [usize; 3],
    pub(crate) y_base: [usize; 3],
    pub(crate) alloc_w: usize,
    pub(crate) alloc_h: usize,
    pub(crate) width: usize,
    pub(crate) height: usize,
    pub(crate) cw: usize,
    pub(crate) ch: usize,
    pub(crate) bpp: usize,
    pub(crate) has_chroma: bool,
    pub(crate) ss_hor: usize,
    pub(crate) ss_ver: usize,
}

#[allow(dead_code)]
impl PicBuf {
    pub(crate) fn new(
        width: usize,
        height: usize,
        chroma: ChromaFormat,
        bd: BitDepth,
        butce: &Butce,
    ) -> Result<Self> {
        Self::new_with_reuse(
            width,
            height,
            chroma,
            bd,
            [Vec::new(), Vec::new(), Vec::new()],
            butce,
        )
    }

    /// Havuzdan geri dönüştürülmüş düzlem tamponları (`old_data`) varsa kapasiteleri
    /// eşleştiğinde yeniden kullanarak `PicBuf` kurar (`F8b-1`).
    pub(crate) fn new_with_reuse(
        width: usize,
        height: usize,
        chroma: ChromaFormat,
        bd: BitDepth,
        old_data: [Vec<u8>; 3],
        butce: &Butce,
    ) -> Result<Self> {
        let bpp = bd.bytes_per_sample();
        let has_chroma = chroma.has_chroma();
        let (ss_hor, ss_ver) = chroma.chroma_shift();
        let (ss_hor, ss_ver) = (ss_hor as usize, ss_ver as usize);
        // P38 (taşma sınıfı): boyut zinciri denetimli; AV1 sınırında
        // (65 536², 16 bit) düzlem 8 590 065 680 bayttır — 32 bitlik `usize`'ı
        // aşar, 64 bitte sığar. Taşma `Error::SizeOverflow` döner.
        let tasma = |stage, lhs, rhs| Error::SizeOverflow { stage, lhs, rhs };
        let hizala = |v: usize| {
            v.checked_add(127)
                .map(|n| n & !127)
                .ok_or(tasma(SizeStage::Stride, v, 127))
        };
        let aligned_w = hizala(width)?;
        let aligned_h = hizala(height)?;
        // Adım 1024 baytın katıysa (8192 genişlik) L1/L2 küme çakışmasını önlemek
        // için dolgu eklenir (dav1d `picture.c`): LF/CDEF/LR sütun yürüyüşleri
        // aynı kümeye düşen satırlarla her sütunda yeniden getirme yapıyordu.
        let y_stride = crate::frame::kume_dolgulu_adim(
            aligned_w
                .checked_mul(bpp)
                .ok_or(tasma(SizeStage::RowBytes, aligned_w, bpp))?,
            64,
        )?;
        let uv_stride = if has_chroma {
            crate::frame::kume_dolgulu_adim((aligned_w >> ss_hor) * bpp, 64)?
        } else {
            0
        };
        // CDEF (S2c.2a): son satırdaki 8x8 bloğun `dst` dilimi `(h-1)*stride
        // + (w+2)*bpp` bayt gerektirir (çekirdek sözleşmesi; `HAVE_RIGHT` yokken
        // fazladan iki piksel **okunmaz** ama `debug_assert` uzunluğu ister).
        // Bir fazla satır bu sınırı her genişlikte karşılar; görünür alan
        // kopyası yalnız `height` satır okur, davranış değişmez.
        // P32: MC SIMD gövdeleri okuma bölgesinin sonundan sonra en çok
        // `MC_KUYRUK` bayt okur (kopyasız sözleşme); referans olarak okunan her
        // düzlemin kuyruğuna eklenir. (Fazladan satır bugün de yeterlidir; kuyruk
        // sözleşmeyi açık ve satır adımından bağımsız kılar.)
        let kuyruk = crate::dsp::mc::MC_KUYRUK;
        let duzlem = |stride: usize, satir: usize| {
            stride
                .checked_mul(satir + 1)
                .and_then(|n| n.checked_add(kuyruk))
                .ok_or(tasma(SizeStage::PlaneArea, stride, satir + 1))
        };
        let y_len = duzlem(y_stride, aligned_h)?;
        let uv_len = duzlem(uv_stride, aligned_h >> ss_ver)?;
        let (cw, ch) = if has_chroma {
            ((width + ss_hor) >> ss_hor, (height + ss_ver) >> ss_ver)
        } else {
            (0, 0)
        };
        let uv_len = if has_chroma { uv_len } else { 0 };
        let [old_y, old_u, old_v] = old_data;
        // Üç düzlemin defter kaydı tek işlemde ([`Butce::toplu`]).
        let parcalar = [
            dizi_bayti::<u8>(y_len),
            dizi_bayti::<u8>(uv_len),
            dizi_bayti::<u8>(uv_len),
        ];
        let ((y_buf, y_dirty), (u_buf, u_dirty), (v_buf, v_dirty)) =
            butce.toplu(&parcalar, || {
                Ok((
                    butce.reuse_vec_dirty_kayitsiz(old_y, y_len)?,
                    butce.reuse_vec_dirty_kayitsiz(old_u, uv_len)?,
                    butce.reuse_vec_dirty_kayitsiz(old_v, uv_len)?,
                ))
            })?;
        // P65: kirli yeniden kullanılan düzlemlerin dolgu sütunları ve kuyruk satırları
        // sıfırlanmaz (dav1d `picture.c` havuz tamponları gibi). Etkin bölge kodçözmeyle yazılır;
        // kare dışı baytları hiçbir okuyucu kullanmaz: inter MC kare dışını `emu_edge` ile,
        // intrabc 8'e hizalı kare içini okur, CDEF/LR kenar bayraklarıyla sınırlıdır, SIMD fazla
        // okumaları (`MC_KUYRUK`) atılır. Kanıt: test kancası [`PICBUF_ZEHIR`] kirli düzlemi
        // tümüyle zehirler (`mt_testleri::picbuf_zehiri_cikti_degistirmez`).
        #[cfg(test)]
        let (mut y_buf, mut u_buf, mut v_buf) = (y_buf, u_buf, v_buf);
        #[cfg(test)]
        picbuf_zehirle([
            (&mut y_buf, y_dirty),
            (&mut u_buf, u_dirty),
            (&mut v_buf, v_dirty),
        ]);
        #[cfg(not(test))]
        let _ = (y_dirty, u_dirty, v_dirty);
        Ok(Self {
            data: [y_buf, u_buf, v_buf],
            stride: [y_stride, uv_stride, uv_stride],
            x_base: [0; 3],
            y_base: [0; 3],
            alloc_w: aligned_w,
            alloc_h: aligned_h,
            width,
            height,
            cw,
            ch,
            bpp,
            has_chroma,
            ss_hor,
            ss_ver,
        })
    }

    /// Düzlem depolarının ayrı ayrı bayt uzunlukları (`[y_len, uv_len, uv_len]`).
    pub(crate) fn plane_byte_lens(
        width: usize,
        height: usize,
        chroma: ChromaFormat,
        bd: BitDepth,
    ) -> Result<[usize; 3]> {
        let bpp = bd.bytes_per_sample();
        let has_chroma = chroma.has_chroma();
        let (ss_hor, ss_ver) = chroma.chroma_shift();
        let (ss_hor, ss_ver) = (ss_hor as usize, ss_ver as usize);
        let tasma = |stage, lhs, rhs| Error::SizeOverflow { stage, lhs, rhs };
        let hizala = |v: usize| {
            v.checked_add(127)
                .map(|n| n & !127)
                .ok_or(tasma(SizeStage::Stride, v, 127))
        };
        let aligned_w = hizala(width)?;
        let aligned_h = hizala(height)?;
        let y_stride = crate::frame::kume_dolgulu_adim(
            aligned_w
                .checked_mul(bpp)
                .ok_or(tasma(SizeStage::RowBytes, aligned_w, bpp))?,
            64,
        )?;
        let uv_stride = if has_chroma {
            crate::frame::kume_dolgulu_adim((aligned_w >> ss_hor) * bpp, 64)?
        } else {
            0
        };
        let kuyruk = crate::dsp::mc::MC_KUYRUK;
        let duzlem = |stride: usize, satir: usize| {
            stride
                .checked_mul(satir + 1)
                .and_then(|n| n.checked_add(kuyruk))
                .ok_or(tasma(SizeStage::PlaneArea, stride, satir + 1))
        };
        let y_len = duzlem(y_stride, aligned_h)?;
        let uv_len = if has_chroma {
            duzlem(uv_stride, aligned_h >> ss_ver)?
        } else {
            0
        };
        Ok([y_len, uv_len, uv_len])
    }

    /// Yalnız geometri: `new_with_reuse` ile aynı adım ve boyutlar, düzlem depoları boş (görev
    /// grafiği rezervasyonu başlıktan hesaplanır; tahsis yok). Birim testi eşitliği denetler.
    #[cfg(all(feature = "std", not(target_arch = "wasm32")))]
    pub(crate) fn geometri(
        width: usize,
        height: usize,
        chroma: ChromaFormat,
        bd: BitDepth,
    ) -> Result<Self> {
        let bpp = bd.bytes_per_sample();
        let has_chroma = chroma.has_chroma();
        let (ss_hor, ss_ver) = chroma.chroma_shift();
        let (ss_hor, ss_ver) = (ss_hor as usize, ss_ver as usize);
        let tasma = |stage, lhs, rhs| Error::SizeOverflow { stage, lhs, rhs };
        let hizala = |v: usize| {
            v.checked_add(127)
                .map(|n| n & !127)
                .ok_or(tasma(SizeStage::Stride, v, 127))
        };
        let aligned_w = hizala(width)?;
        let aligned_h = hizala(height)?;
        let y_stride = crate::frame::kume_dolgulu_adim(
            aligned_w
                .checked_mul(bpp)
                .ok_or(tasma(SizeStage::RowBytes, aligned_w, bpp))?,
            64,
        )?;
        let uv_stride = if has_chroma {
            crate::frame::kume_dolgulu_adim((aligned_w >> ss_hor) * bpp, 64)?
        } else {
            0
        };
        let (cw, ch) = if has_chroma {
            ((width + ss_hor) >> ss_hor, (height + ss_ver) >> ss_ver)
        } else {
            (0, 0)
        };
        Ok(Self {
            data: [Vec::new(), Vec::new(), Vec::new()],
            stride: [y_stride, uv_stride, uv_stride],
            x_base: [0; 3],
            y_base: [0; 3],
            alloc_w: aligned_w,
            alloc_h: aligned_h,
            width,
            height,
            cw,
            ch,
            bpp,
            has_chroma,
            ss_hor,
            ss_ver,
        })
    }

    /// Düzlem depolarının toplam baytı (bütçe defteri).
    pub(crate) fn bayt(&self) -> usize {
        self.data.iter().map(Vec::len).sum()
    }

    /// Havuzdan geri dönüştürülmüş düzlem tamponlarıyla (`old_data`) düşebilir kopya (`F8b-1`).
    pub(crate) fn try_clone_with_reuse(
        &self,
        old_data: [Vec<u8>; 3],
        butce: &Butce,
    ) -> Result<Self> {
        let [old_y, old_u, old_v] = old_data;
        Ok(Self {
            data: [
                butce.reuse_kopya(old_y, &self.data[0])?,
                butce.reuse_kopya(old_u, &self.data[1])?,
                butce.reuse_kopya(old_v, &self.data[2])?,
            ],
            ..*self
        })
    }

    /// Paralel tile çözümü için yalnız tile dikdörtgeni (`[row_start_4..row_end_4) × [col_start_4..col_end_4)`)
    /// boyutunda (`allow_intrabc` ise + sol/üst 8 piksel IntraBC dolgu payı) geçici `PicBuf` oluşturur (`F8b-2`).
    pub(crate) fn fork_for_tile(
        &self,
        row_start_4: usize,
        row_end_4: usize,
        col_start_4: usize,
        col_end_4: usize,
        allow_intrabc: bool,
    ) -> Result<Self> {
        self.fork_for_tile_havuzlu(
            row_start_4,
            row_end_4,
            col_start_4,
            col_end_4,
            allow_intrabc,
            None,
        )
    }

    /// [`Self::fork_for_tile`]; `havuz` verilirse aynı uzunluktaki karo tamponları
    /// sıfırlanmadan yeniden kullanılır (karo her pikseli okumadan önce yazar;
    /// bellek bütçesiz ve büyük karelerde sayfa hatası + `memset` maliyetini kaldırır).
    pub(crate) fn fork_for_tile_havuzlu(
        &self,
        row_start_4: usize,
        row_end_4: usize,
        col_start_4: usize,
        col_end_4: usize,
        allow_intrabc: bool,
        havuz: Option<&DecodeBufPool>,
    ) -> Result<Self> {
        self.fork_for_tile_ic(
            row_start_4,
            row_end_4,
            col_start_4,
            col_end_4,
            allow_intrabc,
            havuz,
            false,
        )
    }

    /// [`Self::fork_for_tile_havuzlu`]'nun yalnız geometrisi (adımlar, tabanlar, tahsis boyutları)
    /// dolu, düzlem tamponları **boş** biçimi: iki geçişli çözümün geçiş 1'inde piksel yoktur;
    /// tamponlar geçiş 2'de tahsis edilir (M4c2).
    pub(crate) fn fork_for_tile_geometri(
        &self,
        row_start_4: usize,
        row_end_4: usize,
        col_start_4: usize,
        col_end_4: usize,
        allow_intrabc: bool,
    ) -> Result<Self> {
        self.fork_for_tile_ic(
            row_start_4,
            row_end_4,
            col_start_4,
            col_end_4,
            allow_intrabc,
            None,
            true,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn fork_for_tile_ic(
        &self,
        row_start_4: usize,
        row_end_4: usize,
        col_start_4: usize,
        col_end_4: usize,
        allow_intrabc: bool,
        havuz: Option<&DecodeBufPool>,
        bos: bool,
    ) -> Result<Self> {
        use crate::frame::butce::zeroed_vec;
        let tampon = |len: usize| -> Result<Vec<u8>> {
            if bos {
                return Ok(Vec::new());
            }
            if let Some(h) = havuz {
                let v = h.take_tile_px(len);
                if v.len() == len {
                    return Ok(v);
                }
            }
            zeroed_vec(len)
        };
        let pad = if allow_intrabc { 8 } else { 0 };
        let x0_y = (col_start_4 * 4).saturating_sub(pad);
        let y0_y = (row_start_4 * 4).saturating_sub(pad);
        let x0_uv = x0_y >> self.ss_hor;
        let y0_uv = y0_y >> self.ss_ver;
        let tile_w_luma = ((col_end_4 * 4).saturating_sub(x0_y).max(128) + 127) & !127;
        let tile_h_luma = ((row_end_4 * 4).saturating_sub(y0_y).max(128) + 127) & !127;
        // Adım 1024 baytın katıysa küme çakışması dolgusu (`PicBuf::new_with_reuse`
        // ile aynı kural): 2048/4096/8192 genişlikli karolar aksi hâlde 2'nin
        // kuvveti adımla L1/L2 kümelerine çakışır (dav1d `picture.c`).
        let y_stride = crate::frame::kume_dolgulu_adim(tile_w_luma * self.bpp, 64)?;
        let uv_stride = if self.has_chroma {
            crate::frame::kume_dolgulu_adim((tile_w_luma >> self.ss_hor) * self.bpp, 64)?
        } else {
            0
        };
        let kuyruk = crate::dsp::mc::MC_KUYRUK;
        let y_len = y_stride * (tile_h_luma + 1) + kuyruk;
        let uv_len = if self.has_chroma {
            uv_stride * ((tile_h_luma >> self.ss_ver) + 1) + kuyruk
        } else {
            0
        };
        Ok(Self {
            data: [tampon(y_len)?, tampon(uv_len)?, tampon(uv_len)?],
            stride: [y_stride, uv_stride, uv_stride],
            x_base: [x0_y, x0_uv, x0_uv],
            y_base: [y0_y, y0_uv, y0_uv],
            alloc_w: col_end_4 * 4,
            alloc_h: row_end_4 * 4,
            ..*self
        })
    }

    /// [`Self::serit`]in karo sütunu `[col_start_4, col_end_4)` şeridindeki luma ve kroma satır
    /// adımları (kroma yoksa `0`).
    #[cfg(all(feature = "std", not(target_arch = "wasm32")))]
    pub(crate) fn serit_adimlari(
        &self,
        col_start_4: usize,
        col_end_4: usize,
    ) -> Result<(usize, usize)> {
        let x0_y = col_start_4 * 4;
        let tile_w_luma = ((col_end_4 * 4).saturating_sub(x0_y).max(128) + 127) & !127;
        let y_stride = crate::frame::kume_dolgulu_adim(tile_w_luma * self.bpp, 64)?;
        let uv_stride = if self.has_chroma {
            crate::frame::kume_dolgulu_adim((tile_w_luma >> self.ss_hor) * self.bpp, 64)?
        } else {
            0
        };
        Ok((y_stride, uv_stride))
    }

    /// [`Self::serit`]in `h` luma satırlık şeridi için ayıracağı bayt (görev grafiğinin kare başı
    /// rezervasyonu; formül `serit` ile aynıdır).
    #[cfg(all(feature = "std", not(target_arch = "wasm32")))]
    pub(crate) fn serit_bayti(
        &self,
        h: usize,
        col_start_4: usize,
        col_end_4: usize,
    ) -> Result<usize> {
        let (y_stride, uv_stride) = self.serit_adimlari(col_start_4, col_end_4)?;
        let h_luma = (h + 7) & !7;
        let kuyruk = crate::dsp::mc::MC_KUYRUK;
        let mut bayt = y_stride * (h_luma + 1) + kuyruk;
        if self.has_chroma {
            bayt += 2 * (uv_stride * ((h_luma >> self.ss_ver) + 1) + kuyruk);
        }
        Ok(bayt)
    }

    /// Karo × SB satırı şeridi (M4-D K4 adım 2a): luma satırları `[y0, y1)`, sütunlar karonun
    /// `[col_start_4, col_end_4)` aralığı. [`Self::fork_for_tile_havuzlu`] ile aynı adım ve kuyruk
    /// kuralı; yükseklik 128'e değil 8'e yuvarlanır (şerit bir SB satırı + üst kenar satırlarıdır).
    #[cfg(all(feature = "std", not(target_arch = "wasm32")))]
    pub(crate) fn serit(
        &self,
        y0: usize,
        y1: usize,
        col_start_4: usize,
        col_end_4: usize,
        havuz: Option<&DecodeBufPool>,
    ) -> Result<Self> {
        use crate::frame::butce::zeroed_vec;
        let tampon = |len: usize| -> Result<Vec<u8>> {
            if let Some(h) = havuz {
                let v = h.take_tile_px(len);
                if v.len() == len {
                    return Ok(v);
                }
            }
            zeroed_vec(len)
        };
        let x0_y = col_start_4 * 4;
        let x0_uv = x0_y >> self.ss_hor;
        let y0_uv = y0 >> self.ss_ver;
        let tile_w_luma = ((col_end_4 * 4).saturating_sub(x0_y).max(128) + 127) & !127;
        let h_luma = (y1.saturating_sub(y0) + 7) & !7;
        let y_stride = crate::frame::kume_dolgulu_adim(tile_w_luma * self.bpp, 64)?;
        let uv_stride = if self.has_chroma {
            crate::frame::kume_dolgulu_adim((tile_w_luma >> self.ss_hor) * self.bpp, 64)?
        } else {
            0
        };
        let kuyruk = crate::dsp::mc::MC_KUYRUK;
        let y_len = y_stride * (h_luma + 1) + kuyruk;
        let uv_len = if self.has_chroma {
            uv_stride * ((h_luma >> self.ss_ver) + 1) + kuyruk
        } else {
            0
        };
        Ok(Self {
            data: [tampon(y_len)?, tampon(uv_len)?, tampon(uv_len)?],
            stride: [y_stride, uv_stride, uv_stride],
            x_base: [x0_y, x0_uv, x0_uv],
            y_base: [y0, y0_uv, y0_uv],
            alloc_w: col_end_4 * 4,
            alloc_h: y1,
            ..*self
        })
    }

    /// Tile yerel `other` düzlem piksellerinin `[row_start..row_end_sb) × [col_start..col_end_sb)`
    /// (4×4 blok biriminde, SB sınırlarına kadar) dikdörtgenini kare `PicBuf` içine birleştirir.
    pub(crate) fn merge_tile_from(
        &mut self,
        other: &Self,
        row_start_4: usize,
        row_end_4: usize,
        col_start_4: usize,
        col_end_4: usize,
    ) {
        let n_planes = if self.has_chroma { 3 } else { 1 };
        for p in 0..n_planes {
            let sh = if p == 0 { 0 } else { self.ss_hor };
            let sv = if p == 0 { 0 } else { self.ss_ver };
            let dst_stride = self.stride[p];
            let src_stride = other.stride[p];
            if dst_stride == 0 || src_stride == 0 {
                continue;
            }
            let max_rows = self.data[p].len() / dst_stride;
            let y0 = ((row_start_4 * 4) >> sv).min(max_rows);
            let y1 = (((row_end_4 * 4) + sv) >> sv).min(max_rows);
            let x0_px = (col_start_4 * 4) >> sh;
            let x1_px = ((col_end_4 * 4) + sh) >> sh;
            let dst_x0_bytes = (x0_px * self.bpp).min(dst_stride);
            let dst_x1_bytes = (x1_px * self.bpp).min(dst_stride);
            if dst_x0_bytes < dst_x1_bytes {
                let copy_bytes = dst_x1_bytes - dst_x0_bytes;
                let src_x0_bytes = (x0_px - other.x_base[p]) * self.bpp;
                for y in y0..y1 {
                    let dst_off = y * dst_stride + dst_x0_bytes;
                    let src_off = (y - other.y_base[p]) * src_stride + src_x0_bytes;
                    self.data[p][dst_off..dst_off + copy_bytes]
                        .copy_from_slice(&other.data[p][src_off..src_off + copy_bytes]);
                }
            }
        }
    }

    #[inline]
    fn off(&self, plane: usize, x: usize, y: usize) -> usize {
        (y - self.y_base[plane]) * self.stride[plane] + (x - self.x_base[plane]) * self.bpp
    }
}

/// Aynı düzlemde `h` satırlık, `genislik` baytlık bloğu `src`den `dst`ye kopyalar. Aralıklardan
/// biri tampona sığmıyorsa hiçbir şey yazmadan `false` döner. Bloklar çakışmamalıdır.
#[inline]
fn duzlem_ici_kopya(
    data: &mut [u8],
    src: usize,
    dst: usize,
    stride: usize,
    genislik: usize,
    h: usize,
) -> bool {
    let Some(son) = h.checked_sub(1).map(|n| n * stride + genislik) else {
        return false;
    };
    if src.max(dst) + son > data.len() {
        return false;
    }
    // Sabit boylar `memmove` çağrısı yerine yazmaç taşımasına derlenir.
    match genislik {
        4 => sabit_kopya::<4>(data, src, dst, stride, h),
        8 => sabit_kopya::<8>(data, src, dst, stride, h),
        16 => sabit_kopya::<16>(data, src, dst, stride, h),
        32 => sabit_kopya::<32>(data, src, dst, stride, h),
        _ => {
            for r in 0..h {
                let o = r * stride;
                data.copy_within(src + o..src + o + genislik, dst + o);
            }
        }
    }
    true
}

#[inline(always)]
fn sabit_kopya<const N: usize>(data: &mut [u8], src: usize, dst: usize, stride: usize, h: usize) {
    for i in 0..h {
        let o = i * stride;
        let Some(&satir) = data.get(src + o..).and_then(|s| s.first_chunk::<N>()) else {
            return;
        };
        let Some(hedef) = data
            .get_mut(dst + o..)
            .and_then(|d| d.first_chunk_mut::<N>())
        else {
            return;
        };
        *hedef = satir;
    }
}

/// Bir kare düzleminin **satır penceresi**: süzgeç ilkellerinin (LF/CDEF/LR satır akışı) çalıştığı
/// görünüm. `data[p]`, düzlemin `row0[p]` satırından başlar; süzgeç kodu **düzlem satırı** (mutlak)
/// ile adreslenir ve bayt ofsetinden `row0 * stride` düşer ([`Self::ofs`]). [`PicBuf::as_win`] tüm
/// düzlemi (`row0 == 0`), `PencereYazar::pencere_mut` paylaşılan düzlemin yayınlanmamış kuyruğunu verir.
#[cfg_attr(
    not(all(feature = "std", not(target_arch = "wasm32"))),
    allow(dead_code)
)]
pub(crate) struct PicWin<'a> {
    pub(crate) data: [&'a mut [u8]; 3],
    pub(crate) row0: [usize; 3],
    pub(crate) stride: [usize; 3],
    pub(crate) width: usize,
    pub(crate) height: usize,
    pub(crate) cw: usize,
    pub(crate) ch: usize,
    pub(crate) bpp: usize,
    pub(crate) has_chroma: bool,
    pub(crate) ss_ver: usize,
}

impl<'a> PicWin<'a> {
    /// Düzlem `p`de mutlak `(y, byte_x)` konumunun pencere içi bayt ofseti.
    #[inline(always)]
    pub(crate) fn ofs(&self, p: usize, y: usize, byte_x: usize) -> usize {
        (y - self.row0[p]) * self.stride[p] + byte_x
    }

    /// Paylaşılan düzlemden türeyen pencere: geometri `geo`dan, düzlem dilimleri `pencere`den.
    #[cfg_attr(
        not(all(feature = "std", not(target_arch = "wasm32"))),
        allow(dead_code)
    )]
    pub(crate) fn pencereden(
        pencere: crate::decode::progress::PencereMut<'a>,
        geo: &PicBuf,
    ) -> Self {
        Self {
            data: pencere.data,
            row0: pencere.row0,
            stride: geo.stride,
            width: geo.width,
            height: geo.height,
            cw: geo.cw,
            ch: geo.ch,
            bpp: geo.bpp,
            has_chroma: geo.has_chroma,
            ss_ver: geo.ss_ver,
        }
    }

    /// Birim penceresinden ([`crate::decode::progress::BirimPencereleri::al`]) türeyen pencere
    /// (pencere düşene dek ödünç).
    #[cfg(all(feature = "std", not(target_arch = "wasm32")))]
    pub(crate) fn birimden(
        w: &'a mut crate::decode::progress::BirimPenceresi<'_>,
        geo: &PicBuf,
    ) -> Self {
        let [y, u, v] = &mut w.data;
        Self {
            data: [&mut **y, &mut **u, &mut **v],
            row0: w.row0,
            stride: geo.stride,
            width: geo.width,
            height: geo.height,
            cw: geo.cw,
            ch: geo.ch,
            bpp: geo.bpp,
            has_chroma: geo.has_chroma,
            ss_ver: geo.ss_ver,
        }
    }
}

impl PicBuf {
    /// Aynı geometri (adım, boyut, alt örnekleme), **veri yok**: süzgeç tüketicisi paylaşılan düzlem
    /// pencerelerinde çalışırken geometri taşıyıcısı olarak kullanılır.
    #[cfg_attr(
        not(all(feature = "std", not(target_arch = "wasm32"))),
        allow(dead_code)
    )]
    pub(crate) fn geometri_bos(&self) -> Self {
        Self {
            data: [Vec::new(), Vec::new(), Vec::new()],
            stride: self.stride,
            x_base: self.x_base,
            y_base: self.y_base,
            alloc_w: self.alloc_w,
            alloc_h: self.alloc_h,
            width: self.width,
            height: self.height,
            cw: self.cw,
            ch: self.ch,
            bpp: self.bpp,
            has_chroma: self.has_chroma,
            ss_hor: self.ss_hor,
            ss_ver: self.ss_ver,
        }
    }

    /// Tüm düzlemleri kapsayan pencere (`row0 == 0`): mevcut tam kare yolları aynen çalışır.
    pub(crate) fn as_win(&mut self) -> PicWin<'_> {
        let [y, u, v] = &mut self.data;
        PicWin {
            data: [y.as_mut_slice(), u.as_mut_slice(), v.as_mut_slice()],
            row0: [0; 3],
            stride: self.stride,
            width: self.width,
            height: self.height,
            cw: self.cw,
            ch: self.ch,
            bpp: self.bpp,
            has_chroma: self.has_chroma,
            ss_ver: self.ss_ver,
        }
    }
}

/// Çözülmüş bir karenin **referans kopyası** (piksel + başlık + CDF + segment
/// haritası + temporal MV ızgarası).
///
/// dav1d `Dav1dThreadPicture` + `c->refs[i]` (piksel, `frame_hdr`, `cdf`,
/// `segmap`, `refmvs`, `refpoc`) alanlarının Rust karşılığıdır.
pub(crate) struct RefFrame {
    /// 128'e hizalanmış yeniden kurulum tamponu (MC ve `show_existing_frame` kaynağı);
    /// ilerlemeli paylaşılan düzlemler (bkz. [`crate::decode::progress`]).
    pub pic: Arc<crate::decode::progress::PixShared>,
    /// Kare başlığı (referans doğrulama, `svc`, `gmv`).
    pub hdr: FrameHeader,
    /// Kare sonu CDF'si (`refresh_context` güncellemesiyle); ilerlemeli karede geç yazılır.
    pub cdf: crate::decode::progress::Late<CdfContext>,
    /// Segment haritası (`segmentation.update_map` sonrası); ilerlemeli karede geç yazılır.
    pub segmap: crate::decode::progress::Late<Vec<u8>>,
    /// Kaydedilmiş 8×8 temporal MV ızgarası (`save_tmvs`); ilerlemeli karede satır satır yayınlanır.
    pub tmvs: Arc<crate::decode::progress::TmvsShared>,
    /// Temporal ızgara satır adımı.
    pub tmvs_stride: usize,
    /// Segment haritasının bayt uzunluğu (geç yazılan hücrede de başından bilinir).
    pub segmap_bayt: usize,
    /// Bu karenin 7 referansının `frame_offset`'ı (`refpoc`).
    pub refpoc: [u8; 7],
    /// Blok ızgarası yüksekliği (8 piksele yuvarlanmış 4×4 biriminde).
    /// Genişlik karşılığı `hdr.width[0]`'dan (`ref_coded_width`) türetilir;
    /// superres'li referansta `pic` büyütülmüş genişliktedir.
    pub bh: usize,
    /// Piksel düzeni.
    pub chroma: ChromaFormat,
    /// Bit derinliği.
    pub bd: BitDepth,
    /// Karenin dizi başlığında `mtrx == MC_IDENTITY` (film grain kroma
    /// kısıtlı aralığı; dav1d resmin kendi `seq_hdr`'ını kullanır,
    /// `src/fg_apply_tmpl.c:172`).
    pub mc_identity: bool,
    /// C-ABI özel `Dav1dPicAllocator` ön-tahsis kimliği (`0` = yok; `show_existing_frame` paylaşımı).
    pub capi_pic_id: u64,
    /// Kare ayrıldığında etkin olan C-ABI olay bayrakları (`dav1d` `src/picture.c:199` `p->flags`).
    pub event_flags: u32,
    /// Kare çözüldüğünde geçerli olan C-ABI dizi başlığı (`dav1d` `src/picture.c:190` `p->p.seq_hdr`).
    pub seq_hdr: Option<Arc<SequenceHeader>>,
    /// Bu `RefFrame`'i üreten uçuş görevinin kimliği (`0` = `n_fc == 1` senkron yol).
    pub origin_task_id: u64,
}

/// Kare çözülürken ilerlemeli referans iskeleti yayınlama isteği (görevden `decode_frame`e).
pub(crate) struct ErkenIstegi<'a> {
    /// İskeletin yayınlanacağı yuva (`Pending` → `Early`).
    pub slot: &'a crate::thread::FrameSlot,
    /// `RefFrame` meta alanları (`from_decoded` ile aynı).
    pub mc_identity: bool,
    pub capi_pic_id: u64,
    pub event_flags: u32,
    pub seq_hdr: Option<Arc<SequenceHeader>>,
    pub origin_task_id: u64,
}

/// İskelet yayınlandıktan sonra çözüm hatası/panik olursa bağımlıları serbest bırakır.
struct ErkenBekci(Arc<RefFrame>);

impl Drop for ErkenBekci {
    fn drop(&mut self) {
        // Tamamlanmış hücrelere dokunmaz; bitmemişleri hata ile uyandırır.
        self.0.fail_all();
    }
}

/// Boru hattı çözümünün erken yayın girdileri: paylaşılan iskelet ve tek yazar jetonları.
#[cfg_attr(
    not(all(feature = "std", not(target_arch = "wasm32"))),
    allow(dead_code)
)]
struct ErkenYayin {
    rf: Arc<RefFrame>,
    pix: Option<crate::decode::progress::PixWriter>,
    tmvs: Option<crate::decode::progress::TmvsWriter>,
}

/// SB satırı `sby` için (kare tamamlanınca ek olarak kalan satırlar) temporal ızgarayı yayınlar.
#[cfg_attr(
    not(all(feature = "std", not(target_arch = "wasm32"))),
    allow(dead_code)
)]
fn tmvs_satir_yayinla(
    tw: &mut crate::decode::progress::TmvsWriter,
    scratch: &mut Vec<TemporalBlock>,
    refmvs: &RefMvs,
    stride: usize,
    r1: usize,
) {
    let r0 = tw.published();
    let r1 = r1.min(tw.total_rows());
    if r0 >= r1 {
        return;
    }
    scratch.clear();
    scratch.resize((r1 - r0) * stride, TemporalBlock::default());
    refmvs.save_temporal_rows(scratch, stride, r0, r1);
    tw.publish_rows(r0, scratch);
}

/// Birincil referansın kare sonu CDF'si (ya da öntanımlı). Öteki yollar değeri `hazir_yap` ile kare
/// başında bekler ve tutar (ek tahsis yok: öntanımlı bağlam yığında, referansınki paylaşılan `Arc`
/// olarak, kopyasız); görev grafiği kurulumdan sonra ilk `al` çağrısında bekler: bekleme kurulum
/// işini CDF zincirine sokmaz.
pub(crate) struct CdfGirdisi<'a> {
    hdr: &'a FrameHeader,
    refs: &'a [Option<Arc<RefFrame>>; 8],
    qcat: u8,
    iptal: &'a core::sync::atomic::AtomicBool,
    hazir: Option<HazirCdf>,
    paylasilan: crate::sync::Mutex<Option<Arc<CdfContext>>>,
}

/// [`CdfGirdisi::hazir_yap`] değeri: öntanımlı bağlam yığında (yeni yığın tahsisi yok), birincil
/// referansınki paylaşılan `Arc` (kopyasız, tahsissiz). Büyük değişken bilinçli: `Box` yığın
/// tahsisi getirir ve ayırma bütçesi sınamasını aşar.
#[allow(clippy::large_enum_variant)]
enum HazirCdf {
    /// Öntanımlı bağlam (`primary_ref_frame == 7`): statik örnek, kopyasız.
    Varsayilan(&'static CdfContext),
    Pay(Arc<CdfContext>),
}

impl HazirCdf {
    fn deger(&self) -> &CdfContext {
        match self {
            Self::Varsayilan(c) => c,
            Self::Pay(a) => a,
        }
    }
}

/// [`CdfGirdisi::al`] sonucu: yığındaki değere ya da paylaşılan (`Arc`) değere referans.
pub(crate) enum CdfRef<'a> {
    Ham(&'a CdfContext),
    Paylasilan(Arc<CdfContext>),
}

impl core::ops::Deref for CdfRef<'_> {
    type Target = CdfContext;
    fn deref(&self) -> &CdfContext {
        match self {
            Self::Ham(c) => c,
            Self::Paylasilan(a) => a,
        }
    }
}

impl<'a> CdfGirdisi<'a> {
    fn yeni(
        hdr: &'a FrameHeader,
        refs: &'a [Option<Arc<RefFrame>>; 8],
        qcat: u8,
        iptal: &'a core::sync::atomic::AtomicBool,
    ) -> Self {
        Self {
            hdr,
            refs,
            qcat,
            iptal,
            hazir: None,
            paylasilan: crate::sync::Mutex::new(None),
        }
    }

    /// Birincil referansın CDF'si (bitene dek bekler); öntanımlıysa hemen.
    fn bekle(&self) -> Result<Arc<CdfContext>> {
        let pr = usize::from(self.hdr.primary_ref_frame);
        let slot = usize::from(self.hdr.refidx[pr] as u8);
        let r = self
            .refs
            .get(slot)
            .and_then(|r| r.as_ref())
            .ok_or(Error::Unsupported("referans çözülmedi: primary_ref_frame"))?;
        // İlerlemeli referansta CDF karenin son karosu bitince yazılır (dav1d `in_cdf.progress`).
        let t0 = crate::decode::zaman::simdi();
        let cdf = r
            .cdf
            .get(self.iptal)
            .map_err(|_| Error::Unsupported("referans çözülmedi: primary_ref_frame"))?;
        crate::decode::zaman::bekleme("bekle_cdf", r.origin_task_id, 0, t0);
        Ok(cdf)
    }

    /// Değeri şimdi alıp saklar (öteki yollar; öntanımlı CDF statik örneğe referansla tutulur).
    /// Referansın CDF'si kopyalanmaz, paylaşılan `Arc` tutulur (dav1d `in_cdf` referansı gibi).
    fn hazir_yap(&mut self) -> Result<()> {
        if self.hazir.is_some() {
            return Ok(());
        }
        self.hazir = Some(if self.hdr.primary_ref_frame == 7 {
            HazirCdf::Varsayilan(CdfContext::varsayilan(self.qcat))
        } else {
            HazirCdf::Pay(self.bekle()?)
        });
        Ok(())
    }

    pub(crate) fn al(&self) -> Result<CdfRef<'_>> {
        if let Some(h) = &self.hazir {
            return Ok(CdfRef::Ham(h.deger()));
        }
        if let Some(v) = self.paylasilan.lock().as_ref() {
            return Ok(CdfRef::Paylasilan(Arc::clone(v)));
        }
        let v = self.bekle()?;
        *self.paylasilan.lock() = Some(Arc::clone(&v));
        Ok(CdfRef::Paylasilan(v))
    }

    /// Giriş bağlamını kare sonu bağlamı olarak yeni bir `Arc`a kopyalar (`refresh_context`
    /// kapalı). Referansın `Arc`'ı doğrudan yeni ayırmaya kopyalanır (`make_mut`; ara değer yok).
    /// Girdi bundan sonra kullanılmaz.
    ///
    /// Referansın bağlamı kare sonunda bilerek kopyalanır (`Arc` paylaşılmaz): paylaşım kare
    /// başına bir yığın ayırmasını kaldırır, bu da çözücü bırakılırken glibc yığın tepesini kırpma
    /// eşiğinin üstüne taşıyıp sonraki çözücüye taze sayfa hatası olarak döndü (s11915:
    /// `brk` 12 → 308, sayfa hatası 1036 → 8274 / 100 çözüm). Kopya, paylaşımsız yolla aynı ayırma
    /// düzenini korur.
    fn devret_arc(&mut self) -> Result<Arc<CdfContext>> {
        let mut a = match self.hazir.take() {
            Some(HazirCdf::Varsayilan(c)) => return Ok(Arc::new(c.clone())),
            Some(HazirCdf::Pay(a)) => a,
            None => return Ok(Arc::new((*self.al()?).clone())),
        };
        // Referans karesi bağlamı elinde tuttuğundan paylaşımlıdır: yeni `Arc` ayrılır.
        Arc::make_mut(&mut a);
        Ok(a)
    }

    /// [`Self::devret_arc`]ın yerinde biçimi: giriş bağlamı `dst`'ye kopyalanır (havuzdan gelen
    /// kare sonu `Arc`'ı; ara değer yok). Girdi bundan sonra kullanılmaz.
    fn devret_icine(&mut self, dst: &mut CdfContext) -> Result<()> {
        match self.hazir.take() {
            Some(HazirCdf::Varsayilan(c)) => dst.copy_from(c),
            Some(HazirCdf::Pay(a)) => dst.copy_from(&a),
            None => dst.copy_from(&*self.al()?),
        }
        Ok(())
    }
}

#[cfg(all(test, feature = "std"))]
std::thread_local! {
    /// Test sayacı: [`kare_sonu_cdf_arc`]ın havuzdaki bağlamı kullandığı çağrı sayısı (iş
    /// parçacığına yerel; ayırıcının serbest bırakılan bloğu aynı adreste yeniden vermesi adres
    /// karşılaştırmasını yanıltabilir).
    static CDF_HAVUZ_ISABET: core::cell::Cell<usize> = const { core::cell::Cell::new(0) };
}

/// [`kare_sonu_cdf`]in sıralı kare sonu karşılığı, `Arc` biçiminde. Havuzdan benzersiz bir bağlam
/// geldiyse (dav1d `cdf_pool`) kare sonu CDF'si doğrudan onun içine yazılır: refresh_context'te
/// güncelleme karosunun bağlamı kopyalanıp girişle tamamlanır ([`CdfContext::tamamla`]: girişin
/// kopyası + `update` ile aynı), değilse giriş bağlamı kopyalanır. Böylece kare başına 13 KB'lık
/// bağlamın yığın ayırması kalkar; havuz boşsa (ya da `allocation_limit` açıkken) aynı değer yeni
/// `Arc`ta kurulur.
///
/// Yeni `Arc` ayrılmadan **önce** kare defterine (`butce`) yazılır: bu ayırma karo bağlamları ve
/// çalışma tamponları hâlâ canlıyken yapılır, sayılmazsa `allocation_limit` gerçek tepeyle aşılır
/// (bağlamın yaşam boyu sayımı [`RefFrame::bayt`]). Havuzdaki bağlam yeni ayırma değildir.
fn kare_sonu_cdf_arc(
    hdr: &FrameHeader,
    cdf_gir: &mut CdfGirdisi<'_>,
    tile_cdfs: &[CdfContext],
    havuz: Option<Arc<CdfContext>>,
    butce: &Butce,
) -> Result<Arc<CdfContext>> {
    if let Some(mut a) = havuz
        && let Some(dst) = Arc::get_mut(&mut a)
    {
        if hdr.refresh_context {
            let Some(son) = tile_cdfs.last() else {
                return Err(Error::InvalidData("karo bağlamı eksik"));
            };
            dst.copy_from(son);
            dst.tamamla(
                &*cdf_gir.al()?,
                crate::entropy::cdf::FrameKind::from_frame_type(hdr.frame_type.raw()),
            );
        } else {
            cdf_gir.devret_icine(dst)?;
        }
        #[cfg(all(test, feature = "std"))]
        CDF_HAVUZ_ISABET.with(|c| c.set(c.get() + 1));
        return Ok(a);
    }
    butce.ayir(crate::frame::butce::arc_alloc_bytes::<CdfContext>())?;
    if !hdr.refresh_context {
        return cdf_gir.devret_arc();
    }
    let Some(son) = tile_cdfs.last() else {
        return Err(Error::InvalidData("karo bağlamı eksik"));
    };
    // Karonun bağlamı doğrudan yeni ayırmaya kopyalanır ve yerinde tamamlanır.
    let mut a = Arc::new(son.clone());
    Arc::make_mut(&mut a).tamamla(
        &*cdf_gir.al()?,
        crate::entropy::cdf::FrameKind::from_frame_type(hdr.frame_type.raw()),
    );
    Ok(a)
}

#[cfg(test)]
mod cdf_havuz_testleri {
    use super::{CdfContext, CdfGirdisi, FrameHeader, HazirCdf, RefFrame};
    use super::{kare_sonu_cdf, kare_sonu_cdf_arc};
    use crate::bitstream::frame_header::FrameType;
    use crate::frame::butce::{Butce, arc_alloc_bytes};
    use alloc::sync::Arc;

    /// Yeni kurulan kare sonu bağlamı ayrılmadan önce kare defterine yazılır (sınır aşılırsa
    /// `BudgetExceeded`, ayırma yapılmaz); havuzdan gelen bağlam deftere yazılmaz.
    #[test]
    fn yeni_kare_sonu_baglami_deftere_yazilir() {
        let refs: [Option<Arc<RefFrame>>; 8] = Default::default();
        let iptal = core::sync::atomic::AtomicBool::new(false);
        let hdr = FrameHeader {
            frame_type: FrameType::Key,
            primary_ref_frame: 7,
            refresh_context: true,
            ..FrameHeader::default()
        };
        let karo = CdfContext::test_deseni(7);
        let arc_bayt = arc_alloc_bytes::<CdfContext>();
        let kur = || {
            let mut g = CdfGirdisi::yeni(&hdr, &refs, 0, &iptal);
            g.hazir_yap().expect("hazır");
            g
        };

        let butce = Butce::yeni(Some(10 * arc_bayt), 0);
        let yeni = kare_sonu_cdf_arc(&hdr, &mut kur(), core::slice::from_ref(&karo), None, &butce)
            .expect("yeni");
        assert_eq!(butce.canli(), arc_bayt, "yeni bağlam deftere yazılmalı");

        let havuzlu = kare_sonu_cdf_arc(
            &hdr,
            &mut kur(),
            core::slice::from_ref(&karo),
            Some(yeni),
            &butce,
        )
        .expect("havuzlu");
        assert_eq!(
            butce.canli(),
            arc_bayt,
            "havuzdaki bağlam yeniden sayılmamalı"
        );
        drop(havuzlu);

        let dar = Butce::yeni(Some(arc_bayt - 1), 0);
        let sonuc = kare_sonu_cdf_arc(&hdr, &mut kur(), core::slice::from_ref(&karo), None, &dar);
        assert!(
            matches!(sonuc, Err(crate::Error::BudgetExceeded { .. })),
            "sınır bağlama yetmiyorsa ayırmadan önce reddedilmeli"
        );
        assert_eq!(dar.canli(), 0);
    }

    /// Havuzdan gelen (kirli) bağlamın içine yazılan kare sonu CDF'si, yeni ayrılanla aynıdır;
    /// paylaşılan bağlam havuzdan alınmaz (yeni `Arc` kurulur, paylaşılan değişmez).
    #[test]
    fn havuzlu_kare_sonu_yeni_ayrilanla_ayni() {
        let refs: [Option<Arc<RefFrame>>; 8] = Default::default();
        let iptal = core::sync::atomic::AtomicBool::new(false);
        for (tur, yenile) in [
            (FrameType::Key, true),
            (FrameType::Inter, true),
            (FrameType::Intra, true),
            (FrameType::Inter, false),
        ] {
            let hdr = FrameHeader {
                frame_type: tur,
                primary_ref_frame: 7,
                refresh_context: yenile,
                ..FrameHeader::default()
            };
            // Güncelleme karosunun uyarlanmış bağlamı girişten (qcat 0) her bölgede farklı olsun.
            let karo = CdfContext::test_deseni(7);
            let mut gir_a = CdfGirdisi::yeni(&hdr, &refs, 0, &iptal);
            let mut gir_b = CdfGirdisi::yeni(&hdr, &refs, 0, &iptal);
            gir_a.hazir_yap().expect("a");
            gir_b.hazir_yap().expect("b");
            let beklenen =
                kare_sonu_cdf(&hdr, &gir_a.al().expect("a"), core::slice::from_ref(&karo))
                    .expect("a");
            let kirli = Arc::new(CdfContext::test_deseni(99));
            let kirli_adres = Arc::as_ptr(&kirli);
            #[cfg(feature = "std")]
            let isabet = super::CDF_HAVUZ_ISABET.with(core::cell::Cell::get);
            let havuzlu = kare_sonu_cdf_arc(
                &hdr,
                &mut gir_b,
                core::slice::from_ref(&karo),
                Some(kirli),
                &Butce::sinirsiz(),
            )
            .expect("b");
            assert_eq!(*havuzlu, beklenen, "{tur:?} yenile={yenile}");
            assert_eq!(
                Arc::as_ptr(&havuzlu),
                kirli_adres,
                "havuzdaki bağlam kullanılmalı"
            );
            #[cfg(feature = "std")]
            assert_eq!(
                super::CDF_HAVUZ_ISABET.with(core::cell::Cell::get),
                isabet + 1,
                "havuz yolu kullanılmalı"
            );

            let mut gir_c = CdfGirdisi::yeni(&hdr, &refs, 0, &iptal);
            gir_c.hazir_yap().expect("c");
            let paylasilan = Arc::new(CdfContext::from_default(2));
            let tutucu = Arc::clone(&paylasilan);
            let yeni = kare_sonu_cdf_arc(
                &hdr,
                &mut gir_c,
                core::slice::from_ref(&karo),
                Some(paylasilan),
                &Butce::sinirsiz(),
            )
            .expect("c");
            assert_eq!(*yeni, beklenen);
            assert_ne!(Arc::as_ptr(&yeni), Arc::as_ptr(&tutucu));
            #[cfg(feature = "std")]
            assert_eq!(
                super::CDF_HAVUZ_ISABET.with(core::cell::Cell::get),
                isabet + 1,
                "paylaşılan bağlam havuzdan alınmamalı"
            );
            assert_eq!(
                *tutucu,
                CdfContext::from_default(2),
                "paylaşılan bağlam değişmemeli"
            );
        }
    }

    /// Havuz boşken referanstan alınan giriş bağlamı: kare sonu CDF'si iki yolda da
    /// [`kare_sonu_cdf`] ile aynıdır, yeni bir `Arc`tadır ve referansın bağlamı değişmez.
    #[test]
    fn referans_girisli_kare_sonu_yeni_arc() {
        let refs: [Option<Arc<RefFrame>>; 8] = Default::default();
        let iptal = core::sync::atomic::AtomicBool::new(false);
        let karo = CdfContext::test_deseni(7);
        for (tur, yenile) in [
            (FrameType::Key, true),
            (FrameType::Inter, true),
            (FrameType::Inter, false),
        ] {
            let hdr = FrameHeader {
                frame_type: tur,
                primary_ref_frame: 0,
                refresh_context: yenile,
                ..FrameHeader::default()
            };
            let referans = Arc::new(CdfContext::test_deseni(41));
            let mut gir = CdfGirdisi::yeni(&hdr, &refs, 0, &iptal);
            gir.hazir = Some(HazirCdf::Pay(Arc::clone(&referans)));
            let butce = Butce::yeni(None, 0);
            let karolar = core::slice::from_ref(&karo);
            let yeni = kare_sonu_cdf_arc(&hdr, &mut gir, karolar, None, &butce).expect("yeni");
            let beklenen = kare_sonu_cdf(&hdr, &referans, karolar).expect("beklenen");
            assert_eq!(*yeni, beklenen, "{tur:?} yenile={yenile}");
            assert_ne!(Arc::as_ptr(&yeni), Arc::as_ptr(&referans));
            assert_eq!(*referans, CdfContext::test_deseni(41));
            assert_eq!(butce.canli(), arc_alloc_bytes::<CdfContext>());
        }
    }
}

/// Kare sonu CDF'si (`refresh_context` güncellemesiyle) — `decode.c:3317-3320`.
fn kare_sonu_cdf(
    hdr: &FrameHeader,
    cdf_in: &CdfContext,
    tile_cdfs: &[CdfContext],
) -> Result<CdfContext> {
    if hdr.refresh_context {
        let mut out = cdf_in.clone();
        let Some(upd_cdf) = tile_cdfs.last() else {
            return Err(Error::InvalidData("karo bağlamı eksik"));
        };
        out.update(
            upd_cdf,
            crate::entropy::cdf::FrameKind::from_frame_type(hdr.frame_type.raw()),
        );
        Ok(out)
    } else {
        Ok(cdf_in.clone())
    }
}

impl RefFrame {
    /// dav1d `dav1d_thread_picture_ref` + `c->refs[i]`: çözülen karenin
    /// durumu yuvaya **taşınır** (P38 / `4.A.1`: ikincil `Frame` kopyası yok).
    #[must_use]
    pub fn from_decoded(
        decoded: DecodedFrame,
        hdr: FrameHeader,
        mc_identity: bool,
        capi_pic_id: u64,
        event_flags: u32,
        seq_hdr: Option<Arc<SequenceHeader>>,
        origin_task_id: u64,
    ) -> Self {
        Self {
            pic: Arc::new(crate::decode::progress::PixShared::new(decoded.pic, true)),
            hdr,
            cdf: crate::decode::progress::Late::set_new_arc(decoded.cdf.expect(
                "tamamlanmış karede CDF bulunur (erken yayın karesi from_decoded kullanmaz)",
            )),
            segmap_bayt: decoded.segmap.len(),
            segmap: crate::decode::progress::Late::set_new(decoded.segmap),
            tmvs: Arc::new(crate::decode::progress::TmvsShared::new_done(
                decoded.tmvs,
                decoded.tmvs_stride,
            )),
            tmvs_stride: decoded.tmvs_stride,
            refpoc: decoded.refpoc,
            bh: decoded.bh,
            chroma: decoded.chroma,
            bd: decoded.bd,
            mc_identity,
            capi_pic_id,
            event_flags,
            seq_hdr,
            origin_task_id,
        }
    }

    /// Tüm ilerlemeli hücreler tamamlandı mı (tamamlanmış kare)?
    pub(crate) fn tamam_mi(&self) -> bool {
        self.pic.is_done() && self.tmvs.is_done() && self.cdf.is_set() && self.segmap.is_set()
    }

    /// İlerlemeli kareyi başarısız işaretler: bağımlı karelerin piksel/tmvs/CDF/segmap
    /// beklemelerini hata ile uyandırır (tamamlanmış hücrelere dokunmaz).
    pub(crate) fn fail_all(&self) {
        self.pic.fail();
        self.tmvs.fail();
        self.cdf.fail();
        self.segmap.fail();
    }

    /// Bütçe defterinde sayılan bayt: yapının kendisi (başlık dâhil, `Arc` ayırması), kare
    /// sonu CDF'sinin `Arc` ayırması ([`Late`](crate::decode::progress::Late) içinde, yapının
    /// boyutuna girmez) + piksel, segment ve temporal MV depoları.
    pub(crate) fn bayt(&self) -> usize {
        core::mem::size_of::<Self>()
            + crate::frame::butce::arc_alloc_bytes::<CdfContext>()
            + self.pic.bayt()
            + self.segmap_bayt
            + self.tmvs.bayt()
    }
}

impl DecodedFrame {
    /// Yuvaya taşınınca [`RefFrame::bayt`] ile aynı sayıyı verir.
    pub(crate) fn bayt(&self) -> usize {
        if let Some(rf) = &self.early {
            return rf.bayt();
        }
        core::mem::size_of::<RefFrame>()
            + crate::frame::butce::arc_alloc_bytes::<CdfContext>()
            + self.pic.bayt()
            + self.segmap.len()
            + core::mem::size_of_val(self.tmvs.as_slice())
    }
}

/// Bir karenin çözüm çıktısı: yeniden kurulum tamponu + referans durumu.
pub(crate) struct DecodedFrame {
    /// Yeniden kurulum tamponu (referans veya yerinde çıktı).
    pub pic: PicBuf,
    /// Piksel düzeni.
    pub chroma: ChromaFormat,
    /// Bit derinliği.
    pub bd: BitDepth,
    /// Kare sonu CDF'si, üretildiği anda `Arc`'ta: `DecodedFrame` (kare sonu → çıktı → yuva
    /// zinciri) her taşımada 13 KB'lık bağlamı kopyalamaz; `Arc` ayırması önceki gibi kare başına
    /// bir tanedir (yalnız [`RefFrame::from_decoded`] yerine kare sonunda yapılır).
    pub cdf: Option<Arc<CdfContext>>,
    /// Segment haritası.
    pub segmap: Vec<u8>,
    /// Temporal MV ızgarası (yalnız inter/switch karelerde dolu).
    pub tmvs: Vec<TemporalBlock>,
    /// Temporal ızgara satır adımı.
    pub tmvs_stride: usize,
    /// 7 referansın `frame_offset`'ı.
    pub refpoc: [u8; 7],
    /// Blok ızgarası yüksekliği.
    pub bh: usize,
    /// Araç sayaçları.
    pub tools: ToolCounts,
    /// Çıktı karesinin film grain şablonları (SB satırı boru hattının boşta
    /// tüketicisinde kare çözülürken üretildiyse; aksi hâlde `None`).
    pub grain_prep: Option<alloc::boxed::Box<crate::decode::filmgrain::GrainPrep>>,
    /// Erken yayınlanmış (ilerlemeli) referans karesi: piksel, tmvs, CDF ve segmap zaten
    /// buraya yazıldı; `pic`/`segmap`/`tmvs` boştur ve `cdf` `None`'dır.
    pub early: Option<Arc<RefFrame>>,
}

/// dav1d `BlockContext` — yalnız intra kare yolunda kullanılan alanlar.
#[derive(Clone, Copy, Debug)]
struct BlockContext {
    mode: [u8; 32],
    lcoef: [u8; 32],
    ccoef: [[u8; 32]; 2],
    seg_pred: [u8; 32],
    skip: [u8; 32],
    skip_mode: [u8; 32],
    intra: [u8; 32],
    tx_intra: [i8; 32],
    tx: [i8; 32],
    partition: [u8; 16],
    uvmode: [u8; 32],
    pal_sz: [u8; 32],
    /// `comp_type` (`COMP_INTER_NONE` = 0).
    comp_type: [u8; 32],
    /// `ref[0]`/`ref[1]` (−1 = intra).
    ref_pair: [[i8; 32]; 2],
    /// `filter[0]`/`filter[1]` (3 = atanmamış).
    filter: [[u8; 32]; 2],
    /// `tx_lpf_y`/`tx_lpf_uv` (`env.h:52-53`): sol/sağ kenar tx log2 boyu, bit kümeleri.
    lpf: LpfCtx,
}

impl Default for BlockContext {
    fn default() -> Self {
        Self {
            mode: [0; 32],
            lcoef: [0x40; 32],
            ccoef: [[0x40; 32]; 2],
            seg_pred: [0; 32],
            skip: [0; 32],
            skip_mode: [0; 32],
            intra: [0; 32],
            tx_intra: [-1; 32],
            tx: [TX_64X64 as i8; 32],
            partition: [0; 16],
            uvmode: [DC_PRED; 32],
            pal_sz: [0; 32],
            comp_type: [0; 32],
            ref_pair: [[-1; 32]; 2],
            filter: [[3; 32]; 2],
            lpf: LpfCtx::BASLANGIC,
        }
    }
}

/// `reset_context` (`decode.c:2396-2422`) — anahtar/intra kare dalı.
#[inline(always)]
fn splat_n<T: Copy, const N: usize>(slice: &mut [T], off: usize, val: T) {
    slice[off..off + N].copy_from_slice(&[val; N]);
}

/// 2'nin kuvveti boylu bağlam dolgusu: boy `1 << log2` (`0..=5`) için sabit `N`'li
/// tek saklama (dav1d `dav1d_memset_pow2[ulog2(n)]`); boy çağıranın bildiği
/// blok/tx boyutundan gelir (sayaçla eşleme yok).
#[inline(always)]
fn fill_pow2<T: Copy>(slice: &mut [T], off: usize, log2: usize, val: T) {
    match log2 {
        0 => splat_n::<T, 1>(slice, off, val),
        1 => splat_n::<T, 2>(slice, off, val),
        2 => splat_n::<T, 4>(slice, off, val),
        3 => splat_n::<T, 8>(slice, off, val),
        4 => splat_n::<T, 16>(slice, off, val),
        _ => splat_n::<T, 32>(slice, off, val),
    }
}

/// Küçük komşuluk bağlam dilimlerini (`1..=32` eleman) `_memset` kütüphane
/// çağrısına düşmeden sabit genişlikli yazmaç saklamalarıyla doldurur.
#[inline(always)]
fn fill_small<T: Copy>(slice: &mut [T], off: usize, count: usize, val: T) {
    let dst = &mut slice[off..off + count];
    match count {
        0 => {}
        1 => dst[0] = val,
        2 => dst.copy_from_slice(&[val; 2]),
        4 => dst.copy_from_slice(&[val; 4]),
        8 => dst.copy_from_slice(&[val; 8]),
        16 => dst.copy_from_slice(&[val; 16]),
        32 => dst.copy_from_slice(&[val; 32]),
        _ => {
            let mut i = 0;
            while i < dst.len() {
                dst[i] = val;
                i += 1;
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn fill_intra_side_n<const N: usize>(
    ctx: &mut BlockContext,
    pal_uv_sz: &mut [u8; 32],
    off: usize,
    lsz: i8,
    y_mode_nofilt: u8,
    pal_sz0: u8,
    seg_pred: u8,
    skip: u8,
    uv_pal_sz: u8,
    is_inter_frame: bool,
) {
    splat_n::<i8, N>(&mut ctx.tx_intra, off, lsz);
    splat_n::<i8, N>(&mut ctx.tx, off, lsz);
    splat_n::<u8, N>(&mut ctx.mode, off, y_mode_nofilt);
    splat_n::<u8, N>(&mut ctx.pal_sz, off, pal_sz0);
    splat_n::<u8, N>(&mut ctx.seg_pred, off, seg_pred);
    splat_n::<u8, N>(&mut ctx.skip_mode, off, 0);
    splat_n::<u8, N>(&mut ctx.intra, off, 1);
    splat_n::<u8, N>(&mut ctx.skip, off, skip);
    splat_n::<u8, N>(pal_uv_sz, off, uv_pal_sz);
    if is_inter_frame {
        splat_n::<u8, N>(&mut ctx.comp_type, off, 0);
        splat_n::<i8, N>(&mut ctx.ref_pair[0], off, -1);
        splat_n::<i8, N>(&mut ctx.ref_pair[1], off, -1);
        splat_n::<u8, N>(&mut ctx.filter[0], off, N_SWITCHABLE_FILTERS);
        splat_n::<u8, N>(&mut ctx.filter[1], off, N_SWITCHABLE_FILTERS);
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn fill_intra_side_ctx(
    ctx: &mut BlockContext,
    pal_uv_sz: &mut [u8; 32],
    off: usize,
    log2_sz: u8,
    lsz: i8,
    y_mode_nofilt: u8,
    pal_sz0: u8,
    seg_pred: u8,
    skip: u8,
    uv_pal_sz: u8,
    is_inter_frame: bool,
) {
    match log2_sz {
        0 => fill_intra_side_n::<1>(
            ctx,
            pal_uv_sz,
            off,
            lsz,
            y_mode_nofilt,
            pal_sz0,
            seg_pred,
            skip,
            uv_pal_sz,
            is_inter_frame,
        ),
        1 => fill_intra_side_n::<2>(
            ctx,
            pal_uv_sz,
            off,
            lsz,
            y_mode_nofilt,
            pal_sz0,
            seg_pred,
            skip,
            uv_pal_sz,
            is_inter_frame,
        ),
        2 => fill_intra_side_n::<4>(
            ctx,
            pal_uv_sz,
            off,
            lsz,
            y_mode_nofilt,
            pal_sz0,
            seg_pred,
            skip,
            uv_pal_sz,
            is_inter_frame,
        ),
        3 => fill_intra_side_n::<8>(
            ctx,
            pal_uv_sz,
            off,
            lsz,
            y_mode_nofilt,
            pal_sz0,
            seg_pred,
            skip,
            uv_pal_sz,
            is_inter_frame,
        ),
        4 => fill_intra_side_n::<16>(
            ctx,
            pal_uv_sz,
            off,
            lsz,
            y_mode_nofilt,
            pal_sz0,
            seg_pred,
            skip,
            uv_pal_sz,
            is_inter_frame,
        ),
        _ => fill_intra_side_n::<32>(
            ctx,
            pal_uv_sz,
            off,
            lsz,
            y_mode_nofilt,
            pal_sz0,
            seg_pred,
            skip,
            uv_pal_sz,
            is_inter_frame,
        ),
    }
}

#[inline(always)]
fn fill_inter_side_n<const N: usize>(
    ctx: &mut BlockContext,
    pal_uv_sz: &mut [u8; 32],
    off: usize,
    val: i8,
    seg_pred: u8,
    b: &Av1Block,
) {
    splat_n::<u8, N>(&mut ctx.seg_pred, off, seg_pred);
    splat_n::<u8, N>(&mut ctx.skip_mode, off, u8::from(b.skip_mode));
    splat_n::<u8, N>(&mut ctx.intra, off, 0);
    splat_n::<u8, N>(&mut ctx.skip, off, u8::from(b.skip));
    splat_n::<u8, N>(&mut ctx.pal_sz, off, 0);
    splat_n::<i8, N>(&mut ctx.tx_intra, off, val);
    splat_n::<u8, N>(&mut ctx.comp_type, off, b.comp_type);
    splat_n::<u8, N>(&mut ctx.filter[0], off, b.filter[0]);
    splat_n::<u8, N>(&mut ctx.filter[1], off, b.filter[1]);
    splat_n::<u8, N>(&mut ctx.mode, off, b.inter_mode);
    splat_n::<i8, N>(&mut ctx.ref_pair[0], off, b.ref0);
    splat_n::<i8, N>(&mut ctx.ref_pair[1], off, b.ref1);
    splat_n::<u8, N>(pal_uv_sz, off, 0);
}

#[inline]
fn fill_inter_side_ctx(
    ctx: &mut BlockContext,
    pal_uv_sz: &mut [u8; 32],
    off: usize,
    log2_sz: u8,
    seg_pred: u8,
    b: &Av1Block,
) {
    let val = log2_sz as i8;
    match log2_sz {
        0 => fill_inter_side_n::<1>(ctx, pal_uv_sz, off, val, seg_pred, b),
        1 => fill_inter_side_n::<2>(ctx, pal_uv_sz, off, val, seg_pred, b),
        2 => fill_inter_side_n::<4>(ctx, pal_uv_sz, off, val, seg_pred, b),
        3 => fill_inter_side_n::<8>(ctx, pal_uv_sz, off, val, seg_pred, b),
        4 => fill_inter_side_n::<16>(ctx, pal_uv_sz, off, val, seg_pred, b),
        _ => fill_inter_side_n::<32>(ctx, pal_uv_sz, off, val, seg_pred, b),
    }
}

fn reset_context(ctx: &mut BlockContext, keyframe: bool) {
    ctx.intra.fill(u8::from(keyframe));
    ctx.uvmode.fill(DC_PRED);
    if keyframe {
        ctx.mode.fill(DC_PRED);
    }
    ctx.partition.fill(0);
    ctx.skip.fill(0);
    ctx.skip_mode.fill(0);
    ctx.tx_intra.fill(-1);
    ctx.tx.fill(TX_64X64 as i8);
    ctx.lcoef.fill(0x40);
    ctx.ccoef[0].fill(0x40);
    ctx.ccoef[1].fill(0x40);
    ctx.seg_pred.fill(0);
    ctx.pal_sz.fill(0);
    ctx.filter[0].fill(N_SWITCHABLE_FILTERS);
    ctx.filter[1].fill(N_SWITCHABLE_FILTERS);
    ctx.lpf = LpfCtx::BASLANGIC;
    if !keyframe {
        ctx.ref_pair[0].fill(-1);
        ctx.ref_pair[1].fill(-1);
        ctx.comp_type.fill(0);
        ctx.mode.fill(NEARESTMV);
    }
}

/// [`Blocks`]un kareler arası yeniden kullanılan yığın tamponları. Sol bağlam dizileri her karo
/// satırında sıfırlandığından havuzda tutulmaz: kare başına ~2 KB'lık taşımalar yalnız üç `Vec`
/// başlığına iner.
#[derive(Default)]
struct BlokTamponlari {
    above: Vec<BlockContext>,
    above_pal: Vec<[Palette; 32]>,
    above_pal_uv_sz: Vec<[u8; 32]>,
}

/// Blok bağlamları + renk önbellekleri (dav1d `f->a`, `t->l`, `t->al_pal`).
struct Blocks {
    above: Vec<BlockContext>,
    above_pal: Vec<[Palette; 32]>,
    above_pal_uv_sz: Vec<[u8; 32]>,
    left: BlockContext,
    left_pal: [Palette; 32],
    left_pal_uv_sz: [u8; 32],
}

impl Blocks {
    #[cfg(test)]
    fn new(columns: usize, tile_rows: usize, butce: &Butce) -> Result<Self> {
        Self::new_with_reuse(columns, tile_rows, BlokTamponlari::default(), butce)
    }

    fn new_with_reuse(
        columns: usize,
        tile_rows: usize,
        old: BlokTamponlari,
        butce: &Butce,
    ) -> Result<Self> {
        // dav1d `decode.c:2794`: above bağlamı `sb128w * tiling.rows` kadardır —
        // **her tile satırı** ayrı above bağlamı bölgesi kullanır
        // (`decode.c:2651` `t->a = f->a + col_sb128_start + tile_row * f->sb128w`).
        let columns = columns.max(1) * tile_rows.max(1);
        let BlokTamponlari {
            above: old_above,
            above_pal: old_pal,
            above_pal_uv_sz: old_uv,
        } = old;
        // Üç tamponun defter kaydı tek işlemde ([`Butce::toplu`]).
        let parcalar = [
            dizi_bayti::<BlockContext>(columns),
            dizi_bayti::<[[[u16; 8]; 3]; 32]>(columns),
            dizi_bayti::<[u8; 32]>(columns),
        ];
        let (above, above_pal, above_pal_uv_sz) = butce.toplu(&parcalar, || {
            Ok((
                butce.reuse_vec_kayitsiz(old_above, columns, BlockContext::default())?,
                butce.reuse_vec_kayitsiz(old_pal, columns, [[[0u16; 8]; 3]; 32])?,
                butce.reuse_vec_kayitsiz(old_uv, columns, [0u8; 32])?,
            ))
        })?;
        Ok(Self {
            above,
            above_pal,
            above_pal_uv_sz,
            left: BlockContext::default(),
            left_pal: [[[0u16; 8]; 3]; 32],
            left_pal_uv_sz: [0u8; 32],
        })
    }

    /// Kareler arası yeniden kullanılacak tamponları çıkarır (geride boş `Vec`ler kalır).
    fn tamponlari_al(&mut self) -> BlokTamponlari {
        BlokTamponlari {
            above: core::mem::take(&mut self.above),
            above_pal: core::mem::take(&mut self.above_pal),
            above_pal_uv_sz: core::mem::take(&mut self.above_pal_uv_sz),
        }
    }

    fn new_empty() -> Self {
        Self {
            above: Vec::new(),
            above_pal: Vec::new(),
            above_pal_uv_sz: Vec::new(),
            left: BlockContext::default(),
            left_pal: [[[0u16; 8]; 3]; 32],
            left_pal_uv_sz: [0u8; 32],
        }
    }

    fn tile_byte_len(sb128w: usize) -> usize {
        let n = sb128w.max(1);
        n * (core::mem::size_of::<BlockContext>()
            + core::mem::size_of::<[Palette; 32]>()
            + core::mem::size_of::<[u8; 32]>())
    }

    fn fork_for_tile(sb128w: usize, keyframe: bool) -> Result<Self> {
        use crate::frame::butce::dolu_vec;
        let mut ctx = BlockContext::default();
        reset_context(&mut ctx, keyframe);
        let n = sb128w.max(1);
        Ok(Self {
            above: dolu_vec(n, ctx)?,
            above_pal: dolu_vec(n, [[[0u16; 8]; 3]; 32])?,
            above_pal_uv_sz: dolu_vec(n, [0u8; 32])?,
            left: BlockContext::default(),
            left_pal: [[[0u16; 8]; 3]; 32],
            left_pal_uv_sz: [0u8; 32],
        })
    }

    /// Geri dönüştürülen tile `Blocks` bağlamının yalnızca ilgili sütun aralığını sıfırlar.
    fn reset_for_tile(&mut self, col_start_sb128: usize, col_end_sb128: usize, keyframe: bool) {
        let mut ctx = BlockContext::default();
        reset_context(&mut ctx, keyframe);
        let lo = col_start_sb128.min(self.above.len());
        let hi = col_end_sb128.min(self.above.len());
        if lo < hi {
            self.above[lo..hi].fill(ctx);
            self.above_pal[lo..hi].fill([[[0u16; 8]; 3]; 32]);
            self.above_pal_uv_sz[lo..hi].fill([0u8; 32]);
        }
        self.left = BlockContext::default();
        self.left_pal = [[[0u16; 8]; 3]; 32];
        self.left_pal_uv_sz = [0u8; 32];
    }
}

/// `struct ScalableMotionParams` (`src/internal.h:236-241`) — ölçekli referans.
#[derive(Clone, Copy, Debug, Default)]
struct ScalableMotionParams {
    /// 14-bit sabit noktalı ölçek çarpanı (`0` = ölçek yok).
    scale: i32,
    /// Örnekleme adımı (`(scale + 8) >> 4`).
    step: i32,
}

/// Kare başına bir `(referans, düzlem)` çiftinin MC geometrisi ve piksel
/// dilimi: `mc_block` sık yolunun blok başına yeniden hesaplamadığı (ya da
/// `refs` → `Arc` → `PicBuf` → `Vec` zincirinden okumadığı) sabitler.
#[derive(Clone, Copy, Debug, Default)]
struct McGeo<'a> {
    /// Referans düzlem pikselleri.
    data: &'a [u8],
    /// Düzlem genişliği/yüksekliği (`(boyut + ss) >> ss`).
    w: i32,
    h: i32,
    /// Referans düzlem satır adımı (bayt).
    stride: usize,
    /// Kesir maskesi (`15 >> (ss == 0)`) ve `put` ölçeği için sol kaydırma.
    mmx: i32,
    mmy: i32,
    /// `put` ölçeği için sol kaydırmalar (`ss == 0`).
    shx: u32,
    shy: u32,
    /// Piksel başına 4 px'lik birimin genişliği/yüksekliği (`4 >> ss`) ve
    /// MV'yi piksele çeviren kaydırma (`3 + ss`).
    hm: usize,
    vm: usize,
    sx3: u32,
    sy3: u32,
    /// Piksel başına bayt.
    bpp: u8,
    /// Sık yol kullanılabilir: ölçeksiz, iz kapalı, düzlem verisi var.
    ok: bool,
    /// 8 bpc doğrudan çağrı için kaynak uzunluğu kanıtı: `bpp == 1`,
    /// `w <= stride` ve `data.len() >= h * stride + MC_KUYRUK`. Süzgeç penceresi
    /// düzlemin içindeyken (`dx >= 3`, `dy >= 3`, `dx + pw + 4 <= w`,
    /// `dy + ph + 4 <= h`) blok başına `(ph + 6) * stride + pw + 7 + MC_KUYRUK`
    /// denetimini gereksiz kılar.
    kaynak8: bool,
    /// `ok && kaynak8`: 8 bpc AVX512ICL OBMC komşu hızlı yolu tek bayrakla denetlenir.
    hizli8: bool,
    /// `ok && kaynak16`: 10/12 bpc AVX512ICL OBMC komşu hızlı yolu tek bayrakla denetlenir.
    hizli16: bool,
    /// 10/12 bpc doğrudan çağrı için aynı kanıt (`bpp == 2`, `2·w <= stride`,
    /// `data.len() >= h * stride + MC_KUYRUK`): süzgeç penceresi düzlemin
    /// içindeyken `simd16_sozlesmesi` kaynak koşulları blok başına denetim
    /// gerektirmez.
    kaynak16: bool,
    /// Yalnız düzlem 1 girdisinde anlamlı: düzlem 2 (V) ile geometri, bayrak ve
    /// kaynak kanıtları birebir aynı (veri dilimi hariç) -> `mc_sik_uv` ortak
    /// hesabı bir kez yapar.
    uv_ayni: bool,
    /// Ölçeksiz ve iz kapalı (düzlem verisi henüz yayınlanmamış olabilir).
    hizli: bool,
    /// Referans düzlemi tamamlandı (`data` tüm düzlem). Tamamlanmamış (ilerlemeli) referansta sık
    /// yol kapalıdır (`ok == false`): bloklar `mc_block_genel`e düşer ve orada satır beklenir.
    tam: bool,
}

impl McGeo<'_> {
    /// Sınır bloğunda (süzgeç penceresi düzlemin dışına taşıyor) referansın doğrudan okunabildiği
    /// durum: dav1d `mc()` koşulu (`recon_tmpl.c:966-990`; kesri sıfır eksende pay gerekmez) ve
    /// çekirdek sözleşmesinin satır adımı ile `veri` baytlık dilim uzunluğu. Dolgu hücresinin
    /// ofsetini döndürür; `None` ise `emu_edge` gerekir.
    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    fn kenar_dogrudan(
        &self,
        veri: usize,
        dx: i32,
        dy: i32,
        pw: usize,
        ph: usize,
        mxn: i32,
        myn: i32,
    ) -> Option<usize> {
        let (ss, bpp) = (self.stride, usize::from(self.bpp));
        let dolgu_ofs = (i64::from(dy) - 3) * ss as i64 + (i64::from(dx) - 3) * bpp as i64;
        let dogrudan = !((dx < 3 * mxn)
            | (dy < 3 * myn)
            | (dx + pw as i32 + 4 * mxn > self.w)
            | (dy + ph as i32 + 4 * myn > self.h))
            && dolgu_ofs >= 0
            && ss >= (pw + 7) * bpp
            && (ph + 6)
                .checked_mul(ss)
                .and_then(|v| v.checked_add((pw + 7) * bpp + crate::dsp::mc::MC_KUYRUK))
                .and_then(|v| v.checked_add(dolgu_ofs as usize))
                .is_some_and(|son| son <= veri);
        dogrudan.then_some(dolgu_ofs as usize)
    }

    /// Referans yok ([`Default`] ile aynı değer; sabit olduğundan kare kurulumunda ara kopya yok).
    const BOS: Self = Self {
        data: &[],
        w: 0,
        h: 0,
        stride: 0,
        mmx: 0,
        mmy: 0,
        shx: 0,
        shy: 0,
        hm: 0,
        vm: 0,
        sx3: 0,
        sy3: 0,
        bpp: 0,
        ok: false,
        kaynak8: false,
        hizli8: false,
        hizli16: false,
        kaynak16: false,
        uv_ayni: false,
        hizli: false,
        tam: false,
    };
}

/// Referanslardan biri tamamlanmamışsa (`mc_avail != i32::MAX`) `true`.
fn mc_avail_ilerlemeli(avail: &[[i32; 3]; 7]) -> bool {
    avail.iter().flatten().any(|&a| a != i32::MAX)
}

impl McGeo<'_> {
    /// `data` diliminin **şu anki uzunluğuna** göre sık yol bayrakları. Tamamlanmış
    /// referansta dilim tüm düzlemdir; ilerlemeli (henüz bitmemiş) referansta dilim
    /// yalnız yayınlanmış önektir ve `kaynak8`/`kaynak16` kanıtı (`h * stride + MC_KUYRUK`)
    /// doğal olarak sağlanmaz: o durumda denetimli yol kullanılır.
    fn bayraklar(&mut self) {
        let n = self.data.len();
        let tam = (self.h as usize)
            .checked_mul(self.stride)
            .and_then(|v| v.checked_add(crate::dsp::mc::MC_KUYRUK))
            .is_some_and(|v| v <= n);
        let w = self.w as usize;
        let kuyruk_tam = tam;
        self.ok = self.hizli && n != 0 && self.tam;
        self.kaynak8 = self.bpp == 1 && w <= self.stride && kuyruk_tam;
        self.kaynak16 = self.bpp == 2 && w * 2 <= self.stride && kuyruk_tam;
        self.hizli8 = self.ok && self.kaynak8;
        self.hizli16 = self.ok && self.kaynak16;
    }

    /// Bir referansın üç düzlemi için bayrakları ve `uv_ayni`yi yeniden hesaplar.
    fn satir_bayraklari(satir: &mut [McGeo<'_>; 3]) {
        for g in satir.iter_mut() {
            g.bayraklar();
        }
        let (u, v) = (satir[1], satir[2]);
        satir[1].uv_ayni = u.ok
            && v.ok
            && (u.w, u.h, u.stride, u.mmx, u.mmy, u.shx, u.shy)
                == (v.w, v.h, v.stride, v.mmx, v.mmy, v.shx, v.shy)
            && (u.hm, u.vm, u.sx3, u.sy3, u.bpp, u.kaynak8, u.kaynak16)
                == (v.hm, v.vm, v.sx3, v.sy3, v.bpp, v.kaynak8, v.kaynak16);
    }
}

/// [`McGeo`] tablosu: her `(referans, düzlem)` için geometri ve dilim.
fn mc_geo_kur<'a>(
    refs: &'a [Option<Arc<RefFrame>>; 8],
    refidx: &[i8],
    svc: &[[ScalableMotionParams; 2]; 7],
    ss_hor: usize,
    ss_ver: usize,
) -> ([[McGeo<'a>; 3]; 7], [[i32; 3]; 7]) {
    let mut geo = [[McGeo::default(); 3]; 7];
    let mut avail = [[i32::MAX; 3]; 7];
    mc_geo_yaz(&mut geo, &mut avail, refs, refidx, svc, ss_hor, ss_ver);
    (geo, avail)
}

/// [`mc_geo_kur`]ın yerinde biçimi: tabloyu `geo` / `avail` üzerine yazar (referansı olmayan
/// satırlar varsayılana döner). `Dec` içindeki tabloyu (~1,9 KB) geçici kopyasız kurar.
fn mc_geo_yaz<'a>(
    geo: &mut [[McGeo<'a>; 3]; 7],
    avail: &mut [[i32; 3]; 7],
    refs: &'a [Option<Arc<RefFrame>>; 8],
    refidx: &[i8],
    svc: &[[ScalableMotionParams; 2]; 7],
    ss_hor: usize,
    ss_ver: usize,
) {
    let iz_kapali = !dsp_trace().on;
    for (i, satir) in geo.iter_mut().enumerate() {
        let Some(r) = refs
            .get(usize::from(refidx[i] as u8))
            .and_then(|r| r.as_deref())
        else {
            *satir = [McGeo::default(); 3];
            avail[i] = [i32::MAX; 3];
            continue;
        };
        let hizli = iz_kapali && svc[i][0].scale == 0 && svc[i][1].scale == 0;
        for (p, g) in satir.iter_mut().enumerate() {
            let (sh, sv) = if p == 0 { (0, 0) } else { (ss_hor, ss_ver) };
            let (data, av) = r.pic.plane_snapshot(p);
            avail[i][p] = av;
            *g = McGeo {
                data,
                w: ((r.pic.width + sh) >> sh) as i32,
                h: ((r.pic.height + sv) >> sv) as i32,
                stride: r.pic.stride[p],
                mmx: 15 >> u32::from(sh == 0),
                mmy: 15 >> u32::from(sv == 0),
                shx: u32::from(sh == 0),
                shy: u32::from(sv == 0),
                hm: 4usize >> sh,
                vm: 4usize >> sv,
                sx3: 3 + sh as u32,
                sy3: 3 + sv as u32,
                bpp: r.pic.bpp as u8,
                ok: false,
                kaynak8: false,
                kaynak16: false,
                hizli8: false,
                hizli16: false,
                uv_ayni: false,
                hizli,
                tam: av == i32::MAX,
            };
        }
        McGeo::satir_bayraklari(satir);
    }
}

/// İptal bayrağı verilmeyen çağrılar için hiç kurulmayan bayrak.
static NEVER_IPTAL: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(false);

/// Bu karenin kullandığı referanslardan yalnız tamamlanınca yayınlanan (çok karolu, ilerlemeli
/// iskeletle yayınlanmış) olanların tamamlanmasını bekler. Çok karolu bağımlı karede karo
/// görevleri MC/tmvs okurken havuz işçisini bekleyerek tutar; karo sayısı havuzun yarısını
/// aşınca bu işçiler referansın kendi karo/süzgeç görevlerini aç bırakır (M4-R2: t25, 63-120
/// karo, duvar +%36..45). Bu durumda karo görevleri referans tamamlanınca kuyruğa girer. 4:4:4'te
/// beklerken hazır kare içi partilere yardım edilir (iskeletsiz klasik beklemeyle aynı davranış).
#[cfg_attr(
    not(all(feature = "std", not(target_arch = "wasm32"))),
    allow(dead_code)
)]
fn yalniz_done_referanslari_bekle(
    refs: &[Option<Arc<RefFrame>>; 8],
    hdr: &FrameHeader,
    pool: &crate::thread::WorkerPool,
    cancel: Option<&core::sync::atomic::AtomicBool>,
) -> Result<()> {
    let iptal = cancel.unwrap_or(&NEVER_IPTAL);
    let t0 = crate::decode::zaman::simdi();
    for &ri in hdr.refidx.iter().take(7) {
        let Some(r) = refs.get(usize::from(ri as u8)).and_then(|r| r.as_deref()) else {
            continue;
        };
        if !r.pic.yalniz_done() || r.pic.is_done() {
            continue;
        }
        if r.chroma == ChromaFormat::C444 {
            pool.help_batches_until(|| {
                iptal.load(core::sync::atomic::Ordering::Acquire) || r.pic.bitti_ya_da_hata()
            });
        }
        r.pic
            .wait_plane_rows(0, usize::MAX, iptal)
            .map_err(|_| Error::Unsupported("referans çözülmedi: inter referans"))?;
    }
    crate::decode::zaman::bekleme("bekle_ref_yd", 0, 0, t0);
    Ok(())
}

/// Bir MC okumasının ihtiyaç duyduğu referans düzlem satırı sınırı (dışlayıcı).
///
/// dav1d `mc_lowest_px`: `(by4 + bh4) * v_mul + (mvy >> (3 + ss_ver)) + 4 * (kesir != 0)`;
/// burada kesir için her zaman 4 (8 musluklu süzgeç son çıktı satırının 4 altını okur) ve
/// MC çekirdeklerinin `MC_KUYRUK` taşması için 1 satır pay bırakılır. Yayınlanan satırlar süzgeç
/// sonrası **kesin** olduğundan dav1d'nin `+ 8` süzgeç gecikmesi eklenmez.
#[inline]
fn mc_alt_satir(ss_ver: usize, by: usize, bh4: usize, mvy: i16) -> i32 {
    let vm = 4usize >> ss_ver;
    // En az 1 satır: pencere tamamen karenin üstünde kalsa bile kenar kopyası (`emu_edge`) satır 0'ı
    // okur; hiç satır yayınlanmamış bir referansta satır 0 beklenmeden okunursa dilim boştur.
    (((by + bh4) * vm) as i32)
        .saturating_add((i32::from(mvy) >> (3 + ss_ver)) + 5)
        .max(1)
}

/// Yerel/global warp okumasının ihtiyaç duyduğu referans düzlem satırı sınırı (dışlayıcı):
/// dav1d `affine_lowest_px`. En alt 8×8 alt bloğun en sol ve en sağ sütununun kaynak penceresi
/// (`dy - 3 .. dy + 12`, `dy = (mvy >> 16) - 4`) + 1 satır pay.
fn warp_alt_satir(
    mat: &[i32; 6],
    bx: usize,
    by: usize,
    bw4: usize,
    bh4: usize,
    ss_hor: usize,
    ss_ver: usize,
) -> i32 {
    let (h_mul, v_mul) = (4usize >> ss_hor, 4usize >> ss_ver);
    let wpx = bw4 * h_mul;
    let y_low = (bh4 * v_mul).saturating_sub(8);
    let src_y = by * 4 + ((y_low + 4) << ss_ver);
    let mat5_y = i64::from(mat[5]) * src_y as i64 + i64::from(mat[1]);
    let mut need = 0i32;
    let mut x = 0usize;
    while x < wpx {
        let src_x = bx * 4 + ((x + 4) << ss_hor);
        let mvy = (i64::from(mat[4]) * src_x as i64 + mat5_y) >> ss_ver;
        need = need.max(((mvy >> 16) as i32).saturating_add(8 + 1));
        x += 8.max(wpx.saturating_sub(8));
    }
    // En az 1 satır (bkz. `mc_alt_satir`): pencere kare dışında olsa da kenar kopyası satır 0'ı okur.
    need.max(1)
}

/// `mc.mc[f]` çağrısı; 8 bpc AVX512ICL'de işlev işaretçisi yerine doğrudan
/// `x86::mc::put_dogrudan_icl`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn mc_put_cagir(
    mc: &crate::dsp::mc::McDsp,
    dogrudan: Option<crate::cpu::Avx512IclToken>,
    f: usize,
    dst: &mut [u8],
    dst_stride: usize,
    src: &[u8],
    src_stride: usize,
    w: usize,
    h: usize,
    mx: u8,
    my: u8,
    bd: BitDepth,
    bmax: u16,
) {
    #[cfg(target_arch = "x86_64")]
    if let Some(t) = dogrudan {
        return crate::dsp::x86::mc_avx512::put_dogrudan_icl(
            t, f, dst, dst_stride, src, src_stride, w, h, mx, my,
        );
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = dogrudan;
    (mc.mc[f])(dst, dst_stride, src, src_stride, w, h, mx, my, bd, bmax);
}

/// Sınır bloğu dolgu penceresi (dav1d `mc()`, `recon_tmpl.c:966-990`): süzgeç payı yalnız
/// kesri sıfır olmayan eksende alınır (`bw + 7·!!mx`, `x − 3·!!mx`; dikeyde aynı). Pencere
/// `emu_edge` tamponuna dolgu hücresine göre `(3 − 3·!!my, 3 − 3·!!mx)` kaydırılmış yerden
/// yazılır; böylece çekirdeğin "kaynak (−3, −3) dolgu hücresinden başlar" sözleşmesi ve
/// tampon düzeni değişmez. Kesri sıfır eksendeki pay hücreleri bu çağrıda yazılmaz; o eksende
/// süzgeç uygulanmadığından (ya da katsayısı sıfır olduğundan) çıktıya katkıları yoktur.
#[derive(Clone, Copy)]
struct EmuPencere {
    bw: usize,
    bh: usize,
    x: i32,
    y: i32,
    /// Pencerenin tampondaki başlangıcı (bayt; adım `192 · bpp`).
    kayma: usize,
}

impl EmuPencere {
    #[inline(always)]
    fn yeni(pw: usize, ph: usize, dx: i32, dy: i32, mxn: i32, myn: i32, bpp: usize) -> Self {
        let (mxu, myu) = (mxn as usize, myn as usize);
        Self {
            bw: pw + 7 * mxu,
            bh: ph + 7 * myu,
            x: dx - 3 * mxn,
            y: dy - 3 * myn,
            kayma: (3 - 3 * myu) * 192 * bpp + (3 - 3 * mxu) * bpp,
        }
    }
}

/// `mc.mct[f]` çağrısı ([`mc_put_cagir`]'in `prep` karşılığı).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn mc_prep_cagir(
    mc: &crate::dsp::mc::McDsp,
    dogrudan: Option<crate::cpu::Avx512IclToken>,
    f: usize,
    tmp: &mut [i16],
    src: &[u8],
    src_stride: usize,
    w: usize,
    h: usize,
    mx: u8,
    my: u8,
    bd: BitDepth,
    bmax: u16,
) {
    #[cfg(target_arch = "x86_64")]
    if let Some(t) = dogrudan {
        return crate::dsp::x86::mc_avx512::prep_dogrudan_icl(
            t, f, tmp, src, src_stride, w, h, mx, my,
        );
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = dogrudan;
    (mc.mct[f])(tmp, src, src_stride, w, h, mx, my, bd, bmax);
}

/// Tam piksel `put` blok kopyası: `ph` satır × `N` bayt (sınır denetimi bir kez).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn tam_kopya<const N: usize>(
    dst: &mut [u8],
    doff: usize,
    ds: usize,
    src: &[u8],
    soff: usize,
    ss: usize,
    ph: usize,
) {
    #[cfg(target_arch = "x86_64")]
    crate::dsp::x86::mc_avx512::kopya_blok::<N>(dst, doff, ds, src, soff, ss, ph);
    #[cfg(not(target_arch = "x86_64"))]
    for r in 0..ph {
        dst[doff + r * ds..][..N].copy_from_slice(&src[soff + r * ss..][..N]);
    }
}

/// 8 bpc AVX512ICL doğrudan `put`: çağıran sözleşmeyi sağlamıştır
/// (`x86::mc::put_dogrudan_onayli`). x86 dışında erişilmez (`mc_paketli8` boş).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn mc_put_onayli(
    t: crate::cpu::Avx512IclToken,
    f: usize,
    dst: &mut [u8],
    dst_stride: usize,
    src: &[u8],
    src_stride: usize,
    w: usize,
    h: usize,
    mx: u8,
    my: u8,
) {
    #[cfg(target_arch = "x86_64")]
    crate::dsp::x86::mc_avx512::put_dogrudan_onayli(
        t, f, dst, dst_stride, src, src_stride, w, h, mx, my,
    );
    #[cfg(not(target_arch = "x86_64"))]
    let _ = (t, f, dst, dst_stride, src, src_stride, w, h, mx, my);
}

/// 10/12 bpc AVX512ICL doğrudan `put`: çağıran `simd16_sozlesmesi` koşullarını
/// sağlamıştır (`x86::mc16::put16_dogrudan_onayli`). x86 dışında erişilmez
/// (`mc_paketli16` boş).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn mc_put16_onayli(
    t: crate::cpu::Avx512IclToken,
    f: usize,
    dst: &mut [u8],
    dst_stride: usize,
    src: &[u8],
    src_stride: usize,
    w: usize,
    h: usize,
    mx: u8,
    my: u8,
    bmax: u16,
) {
    #[cfg(target_arch = "x86_64")]
    crate::dsp::x86::mc16::put16_dogrudan_onayli(
        t, f, dst, dst_stride, src, src_stride, w, h, mx, my, bmax,
    );
    #[cfg(not(target_arch = "x86_64"))]
    let _ = (t, f, dst, dst_stride, src, src_stride, w, h, mx, my, bmax);
}

/// [`mc_put16_onayli`]'nin `prep` karşılığı.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn mc_prep16_onayli(
    t: crate::cpu::Avx512IclToken,
    f: usize,
    tmp: &mut [i16],
    src: &[u8],
    src_stride: usize,
    w: usize,
    h: usize,
    mx: u8,
    my: u8,
    bmax: u16,
) {
    #[cfg(target_arch = "x86_64")]
    crate::dsp::x86::mc16::prep16_dogrudan_onayli(t, f, tmp, src, src_stride, w, h, mx, my, bmax);
    #[cfg(not(target_arch = "x86_64"))]
    let _ = (t, f, tmp, src, src_stride, w, h, mx, my, bmax);
}

/// [`mc_put_onayli`]'nin `prep` karşılığı.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn mc_prep_onayli(
    t: crate::cpu::Avx512IclToken,
    f: usize,
    tmp: &mut [i16],
    src: &[u8],
    src_stride: usize,
    w: usize,
    h: usize,
    mx: u8,
    my: u8,
) {
    #[cfg(target_arch = "x86_64")]
    crate::dsp::x86::mc_avx512::prep_dogrudan_onayli(t, f, tmp, src, src_stride, w, h, mx, my);
    #[cfg(not(target_arch = "x86_64"))]
    let _ = (t, f, tmp, src, src_stride, w, h, mx, my);
}

/// OBMC komşu tahmini + karışımı, 8 bpc AVX512ICL hızlı yolu (`NPL` düzlem: luma için 1,
/// `McGeo::uv_ayni` kroma çifti için 2). Çağıran blok boyutunun `bw4, bh4 >= 2` olduğunu
/// (OBMC'nin 8x8 alt sınırı) denetlemiştir; bu durumda komşu MC ve karışım boyutları
/// (`pw` ∈ 2…64 ve 2'nin kuvveti, `ph` çift, `bh` 2'nin kuvveti ≤ 32 / ≤ 64)
/// `mc_sik`/[`mc_blend_cagir`] şekil sözleşmesini her zaman sağlar; burada yalnız veriye
/// bağlı koşullar (süzgeç penceresi, hedef uzunluğu) denetlenir. Sağlanmazsa yan etki
/// olmaksızın `false` döner ve çağıran satır dışı yedeğe düşer.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn obmc_nb_hizli<const YATAY: bool, const NPL: usize, const B16: bool>(
    t: crate::cpu::Avx512IclToken,
    bmax: u16,
    geo: &[McGeo<'_>; 3],
    plane0: usize,
    lap: &mut [u8],
    mv: Mv,
    f: u8,
    bx: usize,
    by: usize,
    pw: usize,
    ph: usize,
    bh: usize,
    dsts: &mut [&mut [u8]; NPL],
    dst_off: usize,
    ds: usize,
) -> bool {
    let g = &geo[plane0];
    if !(if B16 { g.hizli16 } else { g.hizli8 }) | (f > 9) | ((NPL == 2) & !g.uv_ayni) {
        return false;
    }
    let (mvx, mvy) = (i32::from(mv.x), i32::from(mv.y));
    let dx = (bx * g.hm) as i32 + (mvx >> g.sx3);
    let dy = (by * g.vm) as i32 + (mvy >> g.sy3);
    if !((dx >= 3) & (dy >= 3) & (dx + pw as i32 + 4 <= g.w) & (dy + ph as i32 + 4 <= g.h)) {
        return false;
    }
    let satir = if YATAY { (bh * 3) >> 2 } else { bh };
    let bpp = 1 + usize::from(B16);
    let son = dst_off + (satir - 1) * ds + pw * bpp;
    for d in dsts.iter() {
        if son > d.len() {
            return false;
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        let mx_put = ((mvx & g.mmx) << g.shx) as u8;
        let my_put = ((mvy & g.mmy) << g.shy) as u8;
        let dolgu = (dy as usize - 3) * g.stride + (dx as usize - 3) * bpp;
        let fi = usize::from(f);
        for (p, d) in dsts.iter_mut().enumerate() {
            let src = &geo[plane0 + p].data[dolgu..];
            let d = &mut d[dst_off..];
            if B16 {
                mc_put16_onayli(
                    t,
                    fi,
                    lap,
                    pw * 2,
                    src,
                    g.stride,
                    pw,
                    ph,
                    mx_put,
                    my_put,
                    bmax,
                );
                if YATAY {
                    crate::dsp::x86::mc16_karisim::blend_h16_onayli(t, d, ds, lap, pw, bh);
                } else {
                    crate::dsp::x86::mc16_karisim::blend_v16_onayli(t, d, ds, lap, pw, bh);
                }
            } else {
                #[cfg(target_arch = "x86_64")]
                crate::dsp::x86::mc_avx512::put_dogrudan_onayli_sd(
                    t, fi, lap, pw, src, g.stride, pw, ph, mx_put, my_put,
                );
                if YATAY {
                    crate::dsp::x86::mc_avx512::blend_h_onayli(t, d, ds, lap, pw, bh);
                } else {
                    crate::dsp::x86::mc_avx512::blend_v_onayli(t, d, ds, lap, pw, bh);
                }
            }
        }
        true
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (t, mvx, mvy, dsts, dst_off, lap, ds, bmax, bpp);
        false
    }
}

/// OBMC karışımı (`blend_h` ya da `blend_v`): 8 bpc AVX512ICL'de çağıranın
/// değişmezleriyle (şekil, `tmp`/hedef uzunluğu) giriş denetimi atlanır; aksi
/// hâlde yuva işlevi. Çekirdekler dilim denetimlidir.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn mc_blend_cagir<const YATAY: bool>(
    mc: &crate::dsp::mc::McDsp,
    dogrudan: Option<crate::cpu::Avx512IclToken>,
    dst: &mut [u8],
    ds: usize,
    tmp: &[u8],
    w: usize,
    h: usize,
    bd: BitDepth,
) {
    #[cfg(target_arch = "x86_64")]
    if let Some(t) = dogrudan {
        let (w_ok, h_ok, satir) = if YATAY {
            (
                (w.wrapping_sub(2) < 127) & (w & w.wrapping_sub(1) == 0),
                (h.wrapping_sub(2) < 31) & (h & h.wrapping_sub(1) == 0),
                (h * 3) >> 2,
            )
        } else {
            (
                (w.wrapping_sub(2) < 31) & (w & w.wrapping_sub(1) == 0),
                (h.wrapping_sub(2) < 127) & (h & h.wrapping_sub(1) == 0),
                h,
            )
        };
        if w_ok
            & h_ok
            & (ds >= w)
            & (w * h <= tmp.len())
            & ((satir - 1).saturating_mul(ds) + w <= dst.len())
        {
            if YATAY {
                crate::dsp::x86::mc_avx512::blend_h_onayli(t, dst, ds, tmp, w, h);
            } else {
                crate::dsp::x86::mc_avx512::blend_v_onayli(t, dst, ds, tmp, w, h);
            }
            return;
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = dogrudan;
    let bmax = bd.max_sample() as u16;
    if YATAY {
        crate::dsp::profil_olc!(McBlendH, (mc.blend_h)(dst, ds, tmp, w, h, bd, bmax));
    } else {
        crate::dsp::profil_olc!(McBlendV, (mc.blend_v)(dst, ds, tmp, w, h, bd, bmax));
    }
}

/// MC çıktı hedefi (`mc()` C imzasındaki `dst8`/`dst16` ayrımı).
enum McOut<'a> {
    /// Geçerli kare düzlemine yaz (`x`, `y` piksel).
    Pic { plane: usize, x: usize, y: usize },
    /// Ham bayt dilimine yaz (OBMC `lap`).
    Bytes {
        dst: &'a mut [u8],
        stride: usize,
        off: usize,
    },
    /// `i16` ara tampona yaz (compound).
    Prep { tmp: &'a mut [i16] },
}

/// Warp için gereken türetilmiş parametreler (matris + shear).
#[derive(Clone, Copy, Debug, Default)]
struct WarpParams {
    /// 16.16 sabit noktalı 2x3 matris.
    matrix: [i32; 6],
    /// `u.p.alpha/beta/gamma/delta` (`u.abcd` ile aynı).
    abcd: [i16; 4],
}

/// Çözülen blok (`Av1Block`'un intra + intrabc alanları).
#[derive(Clone, Copy, Debug)]
struct Av1Block {
    skip: bool,
    /// `b->intra` (`allow_intrabc` karesinde blok başına okunur).
    intra: bool,
    /// `b->mv[0]` (intrabc dv'si) ve `b->mv[1]` (compound).
    mv: [Mv; 2],
    /// `b->max_ytx` (`read_vartx_tree`).
    max_ytx: u8,
    /// `b->tx_split0/1` — var-tx ağacı maskeleri.
    tx_split: [u16; 2],
    seg_id: u8,
    y_mode: u8,
    uv_mode: u8,
    y_angle: i32,
    uv_angle: i32,
    cfl_alpha: [i32; 2],
    pal_sz: [u8; 2],
    tx: u8,
    uvtx: u8,
    /// `b->ref[0]` (−1 = intra).
    ref0: i8,
    /// `b->ref[1]` (−1 = tek referans).
    ref1: i8,
    /// `b->skip_mode`.
    skip_mode: bool,
    /// `b->wedge_idx`.
    wedge_idx: u8,
    /// `b->mask_sign`.
    mask_sign: u8,
    /// `b->interintra_mode` (`II_DC_PRED` = 0).
    interintra_mode: u8,
    /// `b->comp_type`.
    comp_type: u8,
    /// `b->inter_mode` (`InterPredMode` / `CompInterPredMode`).
    inter_mode: u8,
    /// `b->drl_idx`.
    drl_idx: u8,
    /// `b->motion_mode`.
    motion_mode: u8,
    /// `b->interintra_type`.
    interintra_type: u8,
    /// `filter[0]` / `filter[1]`.
    filter: [u8; 2],
    /// `b->filter2d`.
    filter2d: u8,
    /// Yerel warp parametreleri (`t->warpmv`; yalnız `MM_WARP`).
    warp: Option<WarpParams>,
}

impl Default for Av1Block {
    fn default() -> Self {
        Self {
            skip: false,
            intra: true,
            mv: [Mv::ZERO, Mv::ZERO],
            max_ytx: TX_4X4,
            tx_split: [0; 2],
            seg_id: 0,
            y_mode: DC_PRED,
            uv_mode: DC_PRED,
            y_angle: 0,
            uv_angle: 0,
            cfl_alpha: [0; 2],
            pal_sz: [0; 2],
            tx: TX_4X4,
            uvtx: TX_4X4,
            ref0: -1,
            ref1: -1,
            skip_mode: false,
            wedge_idx: 0,
            mask_sign: 0,
            interintra_mode: 0,
            comp_type: 0,
            inter_mode: NEARESTMV,
            drl_idx: NEAREST_DRL,
            motion_mode: MM_TRANSLATION,
            interintra_type: 0,
            filter: [N_SWITCHABLE_FILTERS; 2],
            filter2d: 0,
            warp: None,
        }
    }
}

/// Geçici çözme tamponları (`t->scratch`).
struct Scratch {
    edge: Vec<u8>,
    levels: Vec<u8>,
    cf: Vec<i32>,
    ac: Vec<i16>,
    pal_tmp: Vec<u8>,
    pal_idx_y: Vec<u8>,
    pal_idx_uv: Vec<u8>,
    /// `t->scratch.emu_edge` — `192 * (128 + 7)` piksel.
    emu_edge: Vec<u8>,
    /// `t->scratch.txtp_map` — 32×32 luma tx türü haritası (inter kroma).
    txtp_map: Vec<u8>,
    /// `t->scratch.compinter` — compound ara tamponu (2 × 128×128, 16-bit).
    compinter: Vec<i16>,
    /// `t->scratch.seg_mask` — fark ağırlıklı compound maskesi (128×128).
    seg_mask: Vec<u8>,
    /// `t->scratch.interintra` — interintra tahmin tamponu (64×64).
    interintra: Vec<u8>,
    /// `t->scratch.lap` — OBMC ara tamponu (128×32).
    lap: Vec<u8>,
}

impl Scratch {
    fn new_with_reuse(bd: BitDepth, old: Option<Self>, butce: &Butce) -> Result<Self> {
        let bpp = bd.bytes_per_sample();
        let (
            old_edge,
            old_levels,
            old_cf,
            old_ac,
            old_pal_tmp,
            old_pal_idx_y,
            old_pal_idx_uv,
            old_emu_edge,
            old_txtp_map,
            old_compinter,
            old_seg_mask,
            old_interintra,
            old_lap,
        ) = match old {
            Some(o) => (
                o.edge,
                o.levels,
                o.cf,
                o.ac,
                o.pal_tmp,
                o.pal_idx_y,
                o.pal_idx_uv,
                o.emu_edge,
                o.txtp_map,
                o.compinter,
                o.seg_mask,
                o.interintra,
                o.lap,
            ),
            None => (
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
            ),
        };
        // `cf` her itx çağrısından sonra sıfırlanır (sözleşme); geri kalan tamponlar
        // kullanılmadan önce blok içinde yazılır, bu yüzden önceki karenin içeriği
        // korunur (dav1d tamponları da kare başında sıfırlanmaz). Yeni ayırma
        // tümüyle sıfırdır (`reuse_vec_kirli`).
        let n_edge = 257 * bpp;
        let n_levels = 32 * 34 + 64;
        let n_cf = 1024;
        let n_ac = 32 * 32;
        let n_pal = 64 * 64;
        // dav1d `src/internal.h:417-418`: 320 × (256 + 7) örnek; P32
        // kopyasız MC sözleşmesi için kuyruk (`MC_KUYRUK`).
        let n_emu = 320 * (256 + 7) * bpp + crate::dsp::mc::MC_KUYRUK;
        let n_txtp = 32 * 32;
        let n_compinter = 2 * 128 * 128;
        let n_seg = 128 * 128;
        let n_interintra = 64 * 64 * bpp;
        let n_lap = 128 * 32 * bpp;
        // Bütün tamponların defter kaydı tek işlemde ([`Butce::toplu`]).
        let parcalar = [
            dizi_bayti::<u8>(n_edge),
            dizi_bayti::<u8>(n_levels),
            dizi_bayti::<i32>(n_cf),
            dizi_bayti::<i16>(n_ac),
            dizi_bayti::<u8>(n_pal),
            dizi_bayti::<u8>(n_pal),
            dizi_bayti::<u8>(n_pal),
            dizi_bayti::<u8>(n_emu),
            dizi_bayti::<u8>(n_txtp),
            dizi_bayti::<i16>(n_compinter),
            dizi_bayti::<u8>(n_seg),
            dizi_bayti::<u8>(n_interintra),
            dizi_bayti::<u8>(n_lap),
        ];
        let sc = butce.toplu(&parcalar, || {
            Ok(Self {
                edge: butce.reuse_vec_kirli_kayitsiz(old_edge, n_edge, 0u8)?,
                levels: butce.reuse_vec_kirli_kayitsiz(old_levels, n_levels, 0u8)?,
                cf: butce.reuse_vec_kayitsiz(old_cf, n_cf, 0i32)?,
                ac: butce.reuse_vec_kirli_kayitsiz(old_ac, n_ac, 0i16)?,
                pal_tmp: butce.reuse_vec_kirli_kayitsiz(old_pal_tmp, n_pal, 0u8)?,
                pal_idx_y: butce.reuse_vec_kirli_kayitsiz(old_pal_idx_y, n_pal, 0u8)?,
                pal_idx_uv: butce.reuse_vec_kirli_kayitsiz(old_pal_idx_uv, n_pal, 0u8)?,
                emu_edge: butce.reuse_vec_kirli_kayitsiz(old_emu_edge, n_emu, 0u8)?,
                txtp_map: butce.reuse_vec_kirli_kayitsiz(old_txtp_map, n_txtp, 0u8)?,
                compinter: butce.reuse_vec_kirli_kayitsiz(old_compinter, n_compinter, 0i16)?,
                seg_mask: butce.reuse_vec_kirli_kayitsiz(old_seg_mask, n_seg, 0u8)?,
                interintra: butce.reuse_vec_kirli_kayitsiz(old_interintra, n_interintra, 0u8)?,
                lap: butce.reuse_vec_kirli_kayitsiz(old_lap, n_lap, 0u8)?,
            })
        })?;
        #[cfg(test)]
        {
            let zehir = tests::SCRATCH_ZEHIR.load(core::sync::atomic::Ordering::Relaxed);
            if zehir != 0 {
                let mut sc = sc;
                sc.zehirle(zehir);
                return Ok(sc);
            }
        }
        Ok(sc)
    }

    /// Test: kirli yeniden kullanılan tamponları (`cf` hariç) verilen bayt desenine
    /// doldurur; çıktı değişmiyorsa hiçbir okuma önceki içeriğe bağlı değildir.
    #[cfg(test)]
    fn zehirle(&mut self, b: u8) {
        self.edge.fill(b);
        self.levels.fill(b);
        self.ac.fill(i16::from_ne_bytes([b, b]));
        self.pal_tmp.fill(b);
        self.pal_idx_y.fill(b);
        self.pal_idx_uv.fill(b);
        self.emu_edge.fill(b);
        self.txtp_map.fill(b);
        self.compinter.fill(i16::from_ne_bytes([b, b]));
        self.seg_mask.fill(b);
        self.interintra.fill(b);
        self.lap.fill(b);
    }

    fn new_empty() -> Self {
        Self {
            edge: Vec::new(),
            levels: Vec::new(),
            cf: Vec::new(),
            ac: Vec::new(),
            pal_tmp: Vec::new(),
            pal_idx_y: Vec::new(),
            pal_idx_uv: Vec::new(),
            emu_edge: Vec::new(),
            txtp_map: Vec::new(),
            compinter: Vec::new(),
            seg_mask: Vec::new(),
            interintra: Vec::new(),
            lap: Vec::new(),
        }
    }

    fn tile_byte_len(bd: BitDepth) -> usize {
        let bpp = bd.bytes_per_sample();
        257 * bpp
            + (32 * 34 + 64)
            + 1024 * core::mem::size_of::<i32>()
            + 32 * 32 * core::mem::size_of::<i16>()
            + 64 * 64 * 3
            + (320 * (256 + 7) * bpp + crate::dsp::mc::MC_KUYRUK)
            + 32 * 32
            + 2 * 128 * 128 * core::mem::size_of::<i16>()
            + 128 * 128
            + 64 * 64 * bpp
            + 128 * 32 * bpp
    }

    fn fork_for_tile(bd: BitDepth) -> Result<Self> {
        use crate::frame::butce::dolu_vec;
        let bpp = bd.bytes_per_sample();
        Ok(Self {
            edge: dolu_vec(257 * bpp, 0u8)?,
            levels: dolu_vec(32 * 34 + 64, 0u8)?,
            cf: dolu_vec(1024, 0i32)?,
            ac: dolu_vec(32 * 32, 0i16)?,
            pal_tmp: dolu_vec(64 * 64, 0u8)?,
            pal_idx_y: dolu_vec(64 * 64, 0u8)?,
            pal_idx_uv: dolu_vec(64 * 64, 0u8)?,
            emu_edge: dolu_vec(320 * (256 + 7) * bpp + crate::dsp::mc::MC_KUYRUK, 0u8)?,
            txtp_map: dolu_vec(32 * 32, 0u8)?,
            compinter: dolu_vec(2 * 128 * 128, 0i16)?,
            seg_mask: dolu_vec(128 * 128, 0u8)?,
            interintra: dolu_vec(64 * 64 * bpp, 0u8)?,
            lap: dolu_vec(128 * 32 * bpp, 0u8)?,
        })
    }
}

/// Kareler arası geçici çalışma tamponları paketi (`F8b-1` / `4.A.1`). Yalnız yığın tamponlarının
/// başlıklarını tutar; karede yeniden kurulan satır içi diziler buraya taşınmaz.
#[derive(Default)]
struct WorkFrameBufs {
    lf: crate::decode::loopfilter::LfTamponlari,
    blocks: BlokTamponlari,
    cdef_state: Option<crate::decode::cdef::CdefState>,
    lr_mask: Vec<[[crate::decode::lr::LrUnit; 4]; 3]>,
    scratch: Option<Scratch>,
    /// Görev grafiği işçilerinin karo çözüm tamponları (ana `scratch` dışındakiler; kareler arası).
    #[cfg(all(feature = "std", not(target_arch = "wasm32")))]
    gorev_scratch: Vec<Scratch>,
    refmvs_grid: Vec<RefBlock>,
    refmvs_rp_proj: Vec<TemporalBlock>,
    lr_cdef_backup: Option<[Vec<u8>; 3]>,
}

struct BufPoolInner {
    work_bufs: Vec<WorkFrameBufs>,
    u8_vecs: Vec<Vec<u8>>,
    segmap_vecs: Vec<Vec<u8>>,
    tmvs_vecs: Vec<Vec<TemporalBlock>>,
    tile_mv_grids: Vec<Vec<RefBlock>>,
    /// Paralel karo çözümünün karo piksel tamponları (sıfırlanmadan yeniden kullanılır).
    tile_px: Vec<Vec<u8>>,
    /// D1/karo satır parçalarının LF seviye tamponları (satır başı malloc/free çalkalanmasını önler).
    lf_level: Vec<Vec<[u8; 4]>>,
    /// Satır sınır yedeklerinin bayt tamponları (suzgec'te ayrılır; kare sonunda toplu bırakılırdı;
    /// çapraz iş parçacığı malloc/free arena tutmasını önler).
    bayt_tamponlari: Vec<Vec<u8>>,
    lf_sbm: Vec<Vec<crate::decode::loopfilter::Av1Filter>>,
    lr_ops: Vec<Vec<crate::decode::lr::LrTileOp>>,
    /// Referans penceresinden düşen karelerin kare sonu CDF'leri (dav1d `cdf_pool`); sıralı kare
    /// sonu bunlardan birinin içine yazılır ([`kare_sonu_cdf_arc`]).
    cdf: Vec<Arc<CdfContext>>,
}

/// `h` içinden `len` öğeyi karşılayan en küçük (en çok 2x) kapasiteli tamponu çıkarır, yoksa boş.
#[cfg(all(feature = "std", not(target_arch = "wasm32")))]
fn en_uygun_al<T>(h: &mut Vec<Vec<T>>, len: usize) -> Vec<T> {
    let mut en: Option<(usize, usize)> = None;
    for (i, v) in h.iter().enumerate() {
        let c = v.capacity();
        if c >= len && c <= len.saturating_mul(2) && en.is_none_or(|(_, ec)| c < ec) {
            en = Some((i, c));
        }
    }
    match en {
        Some((i, _)) => h.swap_remove(i),
        None => Vec::new(),
    }
}

/// Test kancası: sıfırdan farklıysa kirli yeniden kullanılan kare düzlemleri
/// ([`PicBuf::new_with_reuse`]) tümüyle bu bayt desenine doldurulur (dolgu ve kuyruk
/// sıfırlanmadığından çıktının önceki içeriğe bağlı olmadığını kanıtlamak için).
#[cfg(test)]
pub(crate) static PICBUF_ZEHIR: core::sync::atomic::AtomicU8 = core::sync::atomic::AtomicU8::new(0);
/// Test sayacı: kirli yeniden kullanılan kare düzlemi sayısı (zehir testinin boşa gitmediğini gösterir).
#[cfg(test)]
pub(crate) static PICBUF_KIRLI_ISABET: core::sync::atomic::AtomicUsize =
    core::sync::atomic::AtomicUsize::new(0);

/// Kirli düzlemleri sayar ve [`PICBUF_ZEHIR`] ayarlıysa tümüyle zehirler.
#[cfg(test)]
fn picbuf_zehirle(duzlemler: [(&mut Vec<u8>, bool); 3]) {
    use core::sync::atomic::Ordering::Relaxed;
    for (v, kirli) in duzlemler {
        if kirli {
            PICBUF_KIRLI_ISABET.fetch_add(1, Relaxed);
            let z = PICBUF_ZEHIR.load(Relaxed);
            if z != 0 {
                v.fill(z);
            }
        }
    }
}

/// Test kancası: sıfırdan farklıysa havuza iade edilen karo tamponları bu bayt
/// desenine doldurulur (kirli yeniden kullanımın çıktıyı etkilemediğini kanıtlamak için).
#[cfg(test)]
pub(crate) static HAVUZ_ZEHIR: core::sync::atomic::AtomicU8 = core::sync::atomic::AtomicU8::new(0);
/// Test sayaçları: havuzdan gerçekten alınan karo piksel tamponu / refmvs ızgarası sayısı; [2] =
/// satır parçası havuzlarına (lf level/sbm, lr ops, bayt) eklenen tampon sayısı.
#[cfg(test)]
pub(crate) static HAVUZ_ISABET: [core::sync::atomic::AtomicUsize; 3] = [
    core::sync::atomic::AtomicUsize::new(0),
    core::sync::atomic::AtomicUsize::new(0),
    core::sync::atomic::AtomicUsize::new(0),
];

/// Kareler arası sınırlı tampon geri dönüşüm havuzu (`F8b-1` / `4.A.1`, `%100 #![forbid(unsafe_code)]`).
///
/// Kare çözümü sonunda düşen çalışma tamponlarını (`LfFrame`, `Blocks`, `CdefState`,
/// `LrState::mask`, `Scratch`, `RefMvs::grid` ve `rp_proj`, `LrCdefBackup`) ve referans
/// penceresinden düşen `RefFrame` düzlem/segmap/tmvs vektörlerini iş parçacığı sayısına
/// orantılı sabit kapasiteyle saklayarak işletim sistemine tekrar tekrar `mmap`/`munmap`
/// + sayfa sıfırlama çağrısı yapılmasını önler.
///
/// `Config::allocation_limit` (`butce.has_limit() == true`) etkin olduğunda havuz
/// devre dışı bırakılır; böylece boşta bekleyen hiçbir tampon bütçe sınırını
/// daraltmaz.
pub(crate) struct DecodeBufPool {
    max_work_bufs: usize,
    /// Boyuna bakılmadan tutulan kare düzlemi sayısı; fazlası için bkz. [`Self::duzlem_ekle`].
    max_u8_vecs: usize,
    max_segmap_vecs: usize,
    max_tmvs_vecs: usize,
    /// Karo MV ızgarası önbelleği: en çok öğe sayısı ve toplam hücre (kareler arası hatta uçuştaki
    /// bütün karelerin ızgaraları kare sonunda geri döner; sığmayan ızgara her karede yeniden
    /// ayrılır ve iş parçacığı arenaları arasında dolaşır).
    max_tile_grids: usize,
    max_cached_cells: usize,
    /// Bu çözücüde bir D1 (ağır) kare görüldü mü? Görüldüyse satır parçası havuzları sonraki bütün
    /// karelerde açıktır (ağır akışlarda hafif kareler de aynı arenaları paylaşır); hiç D1 karesi
    /// olmayan akışlar (itec, jellyfin) havuz maliyetini ödemez.
    #[cfg(all(feature = "std", not(target_arch = "wasm32")))]
    d1_goruldu: core::sync::atomic::AtomicBool,
    inner: crate::sync::Mutex<BufPoolInner>,
}

impl DecodeBufPool {
    /// Toplam boy sınırı altında tutulan en çok düzlem: (8 referans + çözülen + çıktı) × 3.
    const EK_DUZLEM_SAYISI: usize = 30;
    /// `max_u8_vecs`ten sonraki düzlemlerle birlikte havuzun toplam bayt sınırı.
    const EK_DUZLEM_BAYTI: usize = 16 << 20;

    /// `d1` ise bayrağı kurar; satır parçası havuzları bu karede açık mı (bayrak sonrası sonsuza dek)?
    #[cfg(all(feature = "std", not(target_arch = "wasm32")))]
    pub(crate) fn satir_havuzu_acik(&self, d1: bool) -> bool {
        use core::sync::atomic::Ordering::Relaxed;
        if d1 {
            self.d1_goruldu.store(true, Relaxed);
            true
        } else {
            self.d1_goruldu.load(Relaxed)
        }
    }

    pub(crate) fn new(n_threads: usize) -> Self {
        // Adres alanı sınırı çözücü açılışında bir kez okunur (kare başına değil).
        #[cfg(all(feature = "std", not(target_arch = "wasm32")))]
        let _ = iki_gecis::adres_siniri_var();
        let max_work_bufs = if n_threads <= 1 {
            2
        } else {
            (n_threads / 2).clamp(2, 8)
        };
        let max_u8_vecs = if n_threads <= 1 {
            6
        } else {
            (n_threads * 3 / 2).clamp(6, 24)
        };
        let max_segmap_vecs = if n_threads <= 1 {
            4
        } else {
            n_threads.clamp(4, 16)
        };
        let max_tmvs_vecs = if n_threads <= 1 {
            2
        } else {
            n_threads.clamp(2, 12)
        };
        Self {
            max_work_bufs,
            max_u8_vecs,
            max_segmap_vecs,
            max_tmvs_vecs,
            max_tile_grids: 4 * n_threads.div_ceil(4).clamp(1, 4) * 4,
            max_cached_cells: ((8192 / 4) * (4352 / 4)) * n_threads.div_ceil(4).clamp(1, 4),
            #[cfg(all(feature = "std", not(target_arch = "wasm32")))]
            d1_goruldu: core::sync::atomic::AtomicBool::new(false),
            inner: crate::sync::Mutex::new(BufPoolInner {
                work_bufs: Vec::new(),
                u8_vecs: Vec::new(),
                segmap_vecs: Vec::new(),
                tmvs_vecs: Vec::new(),
                tile_mv_grids: Vec::new(),
                tile_px: Vec::new(),
                lf_level: Vec::new(),
                bayt_tamponlari: Vec::new(),
                lf_sbm: Vec::new(),
                lr_ops: Vec::new(),
                cdf: Vec::new(),
            }),
        }
    }

    pub(crate) fn clear(&self) {
        let mut g = self.inner.lock();
        g.work_bufs.clear();
        // Kare düzlemleri dizi değişiminde de tutulur (toplam en çok `EK_DUZLEM_BAYTI`): kısa
        // dizilerden oluşan akışlar her dizide bütün düzlemleri yeniden ayırıyordu. Yeni boya
        // uymayanları `take_u8_triple` ilk ıskalarda bırakır.
        let mut toplam = 0usize;
        g.u8_vecs.retain(|v| {
            let yeni = toplam.saturating_add(v.capacity());
            let kalir = yeni <= Self::EK_DUZLEM_BAYTI;
            if kalir {
                toplam = yeni;
            }
            kalir
        });
        g.segmap_vecs.clear();
        g.tmvs_vecs.clear();
        g.tile_mv_grids.clear();
        g.tile_px.clear();
        g.lf_level.clear();
        g.bayt_tamponlari.clear();
        g.lf_sbm.clear();
        g.lr_ops.clear();
        // Kare sonu CDF bağlamları kare boyutundan bağımsızdır (en çok `max_work_bufs` adet): dizi
        // değişiminde de yeniden kullanılır. Boşaltmak, yeni dizinin ilk karelerinde taze ayırmaya
        // ve yığın tepesinin kırpılıp yeniden büyümesine (sayfa hatası) yol açıyordu.
    }

    /// Havuzdaki bir kare sonu CDF'si (içerik önemsiz, tamamı üzerine yazılır); yoksa `None`.
    pub(crate) fn take_cdf(&self, has_limit: bool) -> Option<Arc<CdfContext>> {
        if has_limit {
            return None;
        }
        self.inner.lock().cdf.pop()
    }

    /// `len` uzunluklu karo piksel tamponu: havuzda aynı uzunlukta bir tampon varsa
    /// **içeriği sıfırlanmadan** döner (çağıran tamamını yazmadan okumaz), yoksa boş.
    fn take_tile_px(&self, len: usize) -> Vec<u8> {
        if len == 0 {
            return Vec::new();
        }
        let mut g = self.inner.lock();
        if let Some(pos) = g.tile_px.iter().rposition(|v| v.len() == len) {
            #[cfg(test)]
            HAVUZ_ISABET[0].fetch_add(1, core::sync::atomic::Ordering::Relaxed);
            return g.tile_px.swap_remove(pos);
        }
        Vec::new()
    }

    /// En az `len` öğelik LF seviye tamponu (içeriği kirli; çağıran sıfırlar), yoksa boş.
    #[cfg(all(feature = "std", not(target_arch = "wasm32")))]
    pub(crate) fn take_lf_level(&self, len: usize) -> Vec<[u8; 4]> {
        let mut g = self.inner.lock();
        let mut en: Option<(usize, usize)> = None;
        for (i, v) in g.lf_level.iter().enumerate() {
            let c = v.capacity();
            if c >= len && c <= len.saturating_mul(2) && en.is_none_or(|(_, ec)| c < ec) {
                en = Some((i, c));
            }
        }
        match en {
            Some((i, _)) => g.lf_level.swap_remove(i),
            None => Vec::new(),
        }
    }

    /// En küçük yeterli (en çok 2x) kapasiteli bayt tamponu (boş döner), yoksa boş `Vec`.
    #[cfg(all(feature = "std", not(target_arch = "wasm32")))]
    fn bayt_al(&self, len: usize) -> Vec<u8> {
        let mut g = self.inner.lock();
        let mut en: Option<(usize, usize)> = None;
        for (i, v) in g.bayt_tamponlari.iter().enumerate() {
            let c = v.capacity();
            if c >= len && c <= len.saturating_mul(2) && en.is_none_or(|(_, ec)| c < ec) {
                en = Some((i, c));
            }
        }
        match en {
            Some((i, _)) => {
                let mut v = g.bayt_tamponlari.swap_remove(i);
                v.clear();
                v
            }
            None => Vec::new(),
        }
    }

    /// `len` bayt sıfır dolu tampon (havuzdan ya da yeni).
    #[cfg(all(feature = "std", not(target_arch = "wasm32")))]
    pub(crate) fn bayt_sifir(&self, len: usize) -> crate::error::Result<Vec<u8>> {
        let mut v = self.bayt_al(len);
        if v.capacity() >= len && len != 0 {
            v.resize(len, 0);
            Ok(v)
        } else {
            drop(v);
            crate::frame::butce::dolu_vec(len, 0u8)
        }
    }

    /// `kaynak` kopyası (havuzdan ya da yeni).
    #[cfg(all(feature = "std", not(target_arch = "wasm32")))]
    pub(crate) fn bayt_kopya(&self, kaynak: &[u8]) -> crate::error::Result<Vec<u8>> {
        let mut v = self.bayt_al(kaynak.len());
        if v.capacity() >= kaynak.len() && !kaynak.is_empty() {
            v.extend_from_slice(kaynak);
            Ok(v)
        } else {
            drop(v);
            crate::frame::butce::kopya_vec(kaynak)
        }
    }

    /// Bayt tamponunu havuza iade eder (toplam en çok `MAX_BAYT_TAMPON` bayt tutulur).
    #[cfg(all(feature = "std", not(target_arch = "wasm32")))]
    pub(crate) fn bayt_ver(&self, v: Vec<u8>) {
        const MAX_BAYT_TAMPON: usize = 96 << 20;
        if v.capacity() == 0 {
            return;
        }
        let mut g = self.inner.lock();
        let tutulan = g.bayt_tamponlari.iter().map(Vec::capacity).sum::<usize>();
        if tutulan + v.capacity() <= MAX_BAYT_TAMPON && g.bayt_tamponlari.try_reserve(1).is_ok() {
            g.bayt_tamponlari.push(v);
            #[cfg(test)]
            HAVUZ_ISABET[2].fetch_add(1, core::sync::atomic::Ordering::Relaxed);
        }
    }

    /// LF maske ızgarası tamponu (en çok 2x kapasite), yoksa boş.
    #[cfg(all(feature = "std", not(target_arch = "wasm32")))]
    pub(crate) fn take_lf_sbm(&self, len: usize) -> Vec<crate::decode::loopfilter::Av1Filter> {
        let mut g = self.inner.lock();
        en_uygun_al(&mut g.lf_sbm, len)
    }

    #[cfg(all(feature = "std", not(target_arch = "wasm32")))]
    pub(crate) fn put_lf_sbm(&self, v: Vec<crate::decode::loopfilter::Av1Filter>) {
        let mut g = self.inner.lock();
        if v.capacity() != 0 && g.lf_sbm.len() < 384 && g.lf_sbm.try_reserve(1).is_ok() {
            g.lf_sbm.push(v);
            #[cfg(test)]
            HAVUZ_ISABET[2].fetch_add(1, core::sync::atomic::Ordering::Relaxed);
        }
    }

    /// LR işlem günlüğü tamponu (en çok 2x kapasite), yoksa boş.
    #[cfg(all(feature = "std", not(target_arch = "wasm32")))]
    pub(crate) fn take_lr_ops(&self, len: usize) -> Vec<crate::decode::lr::LrTileOp> {
        let mut g = self.inner.lock();
        en_uygun_al(&mut g.lr_ops, len)
    }

    #[cfg(all(feature = "std", not(target_arch = "wasm32")))]
    pub(crate) fn put_lr_ops(&self, v: Vec<crate::decode::lr::LrTileOp>) {
        let mut g = self.inner.lock();
        if v.capacity() != 0 && g.lr_ops.len() < 384 && g.lr_ops.try_reserve(1).is_ok() {
            g.lr_ops.push(v);
            #[cfg(test)]
            HAVUZ_ISABET[2].fetch_add(1, core::sync::atomic::Ordering::Relaxed);
        }
    }

    /// LF seviye tamponunu havuza iade eder (en çok `MAX_LF_LEVEL` adet).
    #[cfg(all(feature = "std", not(target_arch = "wasm32")))]
    pub(crate) fn put_lf_level(&self, v: Vec<[u8; 4]>) {
        const MAX_LF_LEVEL: usize = 384;
        if v.capacity() == 0 {
            return;
        }
        let mut g = self.inner.lock();
        if g.lf_level.len() < MAX_LF_LEVEL && g.lf_level.try_reserve(1).is_ok() {
            g.lf_level.push(v);
            #[cfg(test)]
            HAVUZ_ISABET[2].fetch_add(1, core::sync::atomic::Ordering::Relaxed);
        }
    }

    /// Karo piksel tamponunu havuza iade eder (en çok `MAX_TILE_PX_BYTES` bayt tutulur).
    #[cfg_attr(
        not(all(feature = "std", not(target_arch = "wasm32"))),
        allow(dead_code)
    )]
    fn put_tile_px(&self, v: Vec<u8>) {
        #[cfg(test)]
        let v = {
            let mut v = v;
            let z = HAVUZ_ZEHIR.load(core::sync::atomic::Ordering::Relaxed);
            if z != 0 {
                v.fill(z);
            }
            v
        };
        const MAX_TILE_PX_BYTES: usize = 192 << 20;
        if v.is_empty() {
            return;
        }
        let mut g = self.inner.lock();
        let held = g.tile_px.iter().map(Vec::capacity).sum::<usize>();
        if held + v.capacity() <= MAX_TILE_PX_BYTES && g.tile_px.try_reserve(1).is_ok() {
            g.tile_px.push(v);
        }
    }

    /// Tam `len` öğelik (kapasite = uzunluk) karo MV ızgarası; yoksa boş. Görev grafiği yalnız
    /// tam boyutlu ızgarayı yeniden kullanır: yığın baytı kare başı rezervasyonun formülüyle aynıdır.
    #[cfg(all(feature = "std", not(target_arch = "wasm32")))]
    fn take_tile_mv_grid_tam(&self, len: usize) -> Vec<RefBlock> {
        let mut g = self.inner.lock();
        let Some(pos) = g
            .tile_mv_grids
            .iter()
            .rposition(|v| v.len() == len && v.capacity() == len)
        else {
            return Vec::new();
        };
        #[cfg(test)]
        HAVUZ_ISABET[1].fetch_add(1, core::sync::atomic::Ordering::Relaxed);
        g.tile_mv_grids.swap_remove(pos)
    }

    fn take_tile_mv_grid(&self) -> Vec<RefBlock> {
        let g = self.inner.lock().tile_mv_grids.pop().unwrap_or_default();
        #[cfg(test)]
        if !g.is_empty() {
            HAVUZ_ISABET[1].fetch_add(1, core::sync::atomic::Ordering::Relaxed);
        }
        g
    }

    fn put_tile_mv_grid(&self, grid: Vec<RefBlock>) {
        if grid.is_empty() {
            return;
        }
        #[cfg(test)]
        let grid = {
            let mut grid = grid;
            let z = HAVUZ_ZEHIR.load(core::sync::atomic::Ordering::Relaxed);
            if z != 0 {
                let b = z;
                let w = i16::from_ne_bytes([b, b]);
                grid.fill(RefBlock {
                    mv: [Mv { y: w, x: w }; 2],
                    ref_pair: [b as i8; 2],
                    bs: b,
                    mf: b,
                });
            }
            grid
        };
        // Önbellek, uçuştaki kare sayısı (iş parçacığı sayısından) kadar 8K kare 4×4 hücresine kadar.
        let mut g = self.inner.lock();
        let cached_cells = g.tile_mv_grids.iter().map(Vec::capacity).sum::<usize>();
        if g.tile_mv_grids.len() < self.max_tile_grids
            && grid.capacity() <= self.max_cached_cells.saturating_sub(cached_cells)
            && g.tile_mv_grids.try_reserve(1).is_ok()
        {
            g.tile_mv_grids.push(grid);
        }
    }

    fn take_work_bufs(&self, has_limit: bool) -> WorkFrameBufs {
        if has_limit {
            return WorkFrameBufs::default();
        }
        let mut g = self.inner.lock();
        g.work_bufs.pop().unwrap_or_default()
    }

    fn put_work_bufs(&self, entry: WorkFrameBufs, has_limit: bool) {
        if has_limit {
            return;
        }
        let mut g = self.inner.lock();
        if g.work_bufs.len() < self.max_work_bufs {
            g.work_bufs.push(entry);
        }
    }

    pub(crate) fn take_segmap_vec(&self, len: usize, has_limit: bool) -> Vec<u8> {
        if has_limit || len == 0 {
            return Vec::new();
        }
        let mut g = self.inner.lock();
        if let Some(pos) = g.segmap_vecs.iter().rposition(|v| v.capacity() == len) {
            return g.segmap_vecs.swap_remove(pos);
        }
        if let Some(pos) = g
            .segmap_vecs
            .iter()
            .rposition(|v| v.capacity() >= len && v.capacity() <= len.saturating_mul(2))
        {
            return g.segmap_vecs.swap_remove(pos);
        }
        Vec::new()
    }

    pub(crate) fn put_segmap_vec(&self, v: Vec<u8>, has_limit: bool) {
        if has_limit || v.capacity() == 0 {
            return;
        }
        let mut g = self.inner.lock();
        if g.segmap_vecs.len() < self.max_segmap_vecs {
            g.segmap_vecs.push(v);
        }
    }

    /// Üç düzlem için havuzdan en küçük yeterli (en çok 2 kat; eşitlikte en son dönen) tampon.
    ///
    /// Karşılanamayan düzlemler taze ayrılacağından, onların toplam boyu kadar bu kareye uymayan
    /// tampon bırakılır: boyu değişen akışta eski boylar yeni ayırmaların üstüne binmez, tutulan
    /// ve kullanılan bellek toplamı büyümez. Havuz [`Self::EK_DUZLEM_BAYTI`]nı aşmışsa bırakılmaz:
    /// büyük karede film grain çıktısının düzlemi çözülenden biraz küçüktür, bırakılsa hemen
    /// ardından yeniden ayrılır (8K'da 100 MB).
    pub(crate) fn take_u8_triple(&self, lens: [usize; 3], has_limit: bool) -> [Vec<u8>; 3] {
        if has_limit {
            return [Vec::new(), Vec::new(), Vec::new()];
        }
        let uyar = |c: usize, len: usize| c >= len && c <= len.saturating_mul(2);
        let mut g = self.inner.lock();
        let mut eksik = 0usize;
        let alinan = lens.map(|len| {
            if len == 0 {
                return Vec::new();
            }
            let en_kucuk = g
                .u8_vecs
                .iter()
                .enumerate()
                .rev()
                .filter(|(_, v)| uyar(v.capacity(), len))
                .min_by_key(|(_, v)| v.capacity())
                .map(|(pos, _)| pos);
            if let Some(pos) = en_kucuk {
                return g.u8_vecs.swap_remove(pos);
            }
            eksik = eksik.saturating_add(len);
            Vec::new()
        });
        let toplam = g
            .u8_vecs
            .iter()
            .fold(0usize, |t, v| t.saturating_add(v.capacity()));
        if eksik != 0 && toplam <= Self::EK_DUZLEM_BAYTI {
            let mut birakilan = 0usize;
            g.u8_vecs.retain(|v| {
                let c = v.capacity();
                let kalir = birakilan >= eksik || lens.iter().any(|&len| uyar(c, len));
                if !kalir {
                    birakilan = birakilan.saturating_add(c);
                }
                kalir
            });
        }
        alinan
    }

    /// Havuzdaki kare düzlemlerinin toplam baytı.
    #[cfg(all(test, feature = "std", not(target_arch = "wasm32")))]
    pub(crate) fn duzlem_bayti(&self) -> usize {
        self.inner.lock().u8_vecs.iter().map(Vec::capacity).sum()
    }

    /// Boşalan kare düzlemini havuza koyar ya da bırakır.
    ///
    /// Akış başa sarılınca (`reset`) bütün referansların düzlemleri birden döner. Yalnız
    /// `max_u8_vecs` düzlem tutulduğunda gerisi bırakılıyor, sonraki kareler taze bellek ayırıyor
    /// ve küçük karelerde yığın tepesi her geçişte kırpılıp yeniden büyüyordu (sayfa hatası).
    /// Bu yüzden toplamı [`Self::EK_DUZLEM_BAYTI`] aşmadıkça [`Self::EK_DUZLEM_SAYISI`] düzleme
    /// kadar tutulur; büyük karelerin bellek tepesi değişmez.
    fn duzlem_ekle(&self, havuz: &mut Vec<Vec<u8>>, v: Vec<u8>) {
        if v.capacity() == 0 {
            return;
        }
        let n = havuz.len();
        let yer_var = n < self.max_u8_vecs
            || (n < Self::EK_DUZLEM_SAYISI
                && havuz
                    .iter()
                    .fold(v.capacity(), |t, d| t.saturating_add(d.capacity()))
                    <= Self::EK_DUZLEM_BAYTI);
        if yer_var && havuz.try_reserve(1).is_ok() {
            havuz.push(v);
        }
    }

    pub(crate) fn put_u8_vec(&self, v: Vec<u8>, has_limit: bool) {
        if has_limit || v.capacity() == 0 {
            return;
        }
        self.duzlem_ekle(&mut self.inner.lock().u8_vecs, v);
    }

    pub(crate) fn take_tmvs_vec(&self, len: usize, has_limit: bool) -> Vec<TemporalBlock> {
        if has_limit || len == 0 {
            return Vec::new();
        }
        let mut g = self.inner.lock();
        if let Some(pos) = g
            .tmvs_vecs
            .iter()
            .rposition(|v| v.capacity() >= len && v.capacity() <= len.saturating_mul(2))
        {
            return g.tmvs_vecs.swap_remove(pos);
        }
        Vec::new()
    }

    pub(crate) fn recycle_segmap_tmvs(
        &self,
        segmap: Vec<u8>,
        tmvs: Vec<TemporalBlock>,
        has_limit: bool,
    ) {
        if has_limit {
            return;
        }
        let mut g = self.inner.lock();
        if segmap.capacity() > 0 && g.segmap_vecs.len() < self.max_segmap_vecs {
            g.segmap_vecs.push(segmap);
        }
        if tmvs.capacity() > 0 && g.tmvs_vecs.len() < self.max_tmvs_vecs {
            g.tmvs_vecs.push(tmvs);
        }
    }

    pub(crate) fn recycle_pic(&self, pic: PicBuf, has_limit: bool) {
        if has_limit {
            return;
        }
        let mut g = self.inner.lock();
        for v in pic.data {
            self.duzlem_ekle(&mut g.u8_vecs, v);
        }
    }

    pub(crate) fn recycle_ref_frame(&self, rf: RefFrame, has_limit: bool) {
        if has_limit {
            return;
        }
        // Yazar jetonları görev bitince düşer; paylaşım başka tutucuda kaldıysa geri dönüşüm atlanır.
        let pic = Arc::try_unwrap(rf.pic)
            .ok()
            .map(crate::decode::progress::PixShared::into_pic);
        let tmvs = Arc::try_unwrap(rf.tmvs)
            .ok()
            .map(crate::decode::progress::TmvsShared::into_vec);
        let segmap = rf.segmap.into_inner();
        // Başka tutucusu kalmayan CDF (`get_mut` alırken ayrıca doğrular).
        let cdf = rf.cdf.into_arc().filter(|a| Arc::strong_count(a) == 1);
        let mut g = self.inner.lock();
        if let Some(cdf) = cdf
            && g.cdf.len() < self.max_work_bufs
            && g.cdf.try_reserve(1).is_ok()
        {
            g.cdf.push(cdf);
        }
        if let Some(pic) = pic {
            for v in pic.data {
                self.duzlem_ekle(&mut g.u8_vecs, v);
            }
        }
        if let Some(segmap) = segmap
            && segmap.capacity() > 0
            && g.segmap_vecs.len() < self.max_segmap_vecs
        {
            g.segmap_vecs.push(segmap);
        }
        if let Some(tmvs) = tmvs
            && tmvs.capacity() > 0
            && g.tmvs_vecs.len() < self.max_tmvs_vecs
        {
            g.tmvs_vecs.push(tmvs);
        }
    }
}

/// Kare çözme durumu.
/// Araç kapsamı sayaçları (tanılama).
///
/// **Tanılama amaçlıdır**: sayaçlar çözme davranışını değiştirmez, üretim
/// crate'ine bağımlılık eklemez ve API'nin anlamını değiştirmez; yalnız
/// [`decode_frame`] dönüşüne eklenir. "Blok" sayıları çözülen blok
/// sayısıdır; "kare" bayrakları `ToolCounts::frame_flags` ile raporlanır.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ToolCounts {
    /// Palette (luma) kullanan blok sayısı.
    pub palette_y: u64,
    /// Palette (kroma) kullanan blok sayısı.
    pub palette_uv: u64,
    /// CfL tahmini kullanan kroma bloğu sayısı.
    pub cfl: u64,
    /// Filter intra kullanan blok sayısı.
    pub filter_intra: u64,
    /// Yönlü (Z1/Z2/Z3) tahmin kullanan blok sayısı.
    pub directional: u64,
    /// Sıfırdan farklı açı deltası taşıyan blok sayısı.
    pub angle_delta: u64,
    /// Kayıpsız segment (WHT) ile çözülen blok sayısı.
    pub lossless_wht: u64,
    /// Kuantizasyon matrisi (QM) etkinken çözülen blok sayısı.
    pub qmatrix: u64,
    /// Sıfırdan farklı delta q okuyan süperblok sayısı.
    pub delta_q: u64,
    /// Sıfırdan farklı delta lf okuyan süperblok sayısı.
    pub delta_lf: u64,
    /// `seg_id != 0` olan blok sayısı (segmentasyon fiilen kullanıldı).
    pub seg_block: u64,
    /// Tx boyutu blok için azami boyuttan **küçük** (örtük bölünme) blok sayısı.
    pub tx_split: u64,
    /// Intrabc (blok içi kopyalama) ile çözülen blok sayısı.
    pub intrabc: u64,
    /// Intrabc dv artık değeri okuyan blok sayısı.
    pub intrabc_residual: u64,
    /// Çözülen blok sayısı (payda).
    pub blocks: u64,
    /// Kare 128×128 superblock kullanıyor.
    pub sb128_frame: bool,
    /// Kare birden fazla tile içeriyor.
    pub multi_tile_frame: bool,
    /// Karede segmentasyon etkin.
    pub segmentation_frame: bool,
    /// Karede kuantizasyon matrisi etkin.
    pub qmatrix_frame: bool,
    /// Tek referanslı inter blok sayısı.
    pub inter_single_ref: u64,
    /// Temporal (mfmv) aday kullanan `refmvs` çağrısı sayısı.
    pub temporal_candidate: u64,
    /// NEWMV blok sayısı.
    pub newmv: u64,
    /// `dual_filter` ile okunan blok sayısı (ikinci filtre sembolü).
    pub dual_filter: u64,
    /// Alt-8×8 kroma türetimi yapan blok sayısı.
    pub sub8x8_chroma: u64,
    /// `primary_ref_frame`'den CDF yükleyen kare sayısı.
    pub cdf_load: u64,
    /// Skip mode kullanan blok sayısı.
    pub skip_mode: u64,
    /// Compound blok sayısı (bütün türler).
    pub compound: u64,
    /// Ortalama compound (`COMP_INTER_AVG`) blok sayısı.
    pub comp_avg: u64,
    /// Mesafe ağırlıklı compound (`COMP_INTER_WEIGHTED_AVG`) blok sayısı.
    pub comp_weighted: u64,
    /// Wedge compound (`COMP_INTER_WEDGE`) blok sayısı.
    pub comp_wedge: u64,
    /// Fark ağırlıklı compound (`COMP_INTER_SEG`) blok sayısı.
    pub comp_seg: u64,
    /// Interintra (smooth/blend) blok sayısı.
    pub interintra_blend: u64,
    /// Interintra wedge blok sayısı.
    pub interintra_wedge: u64,
    /// OBMC blok sayısı.
    pub obmc: u64,
    /// Yerel warp (MM_WARP) blok sayısı.
    pub warp_local: u64,
    /// GLOBALMV blok sayısı.
    pub globalmv: u64,
    /// NEARMV (tek referans) blok sayısı.
    pub nearmv: u64,
    /// Ölçekli referans (svc.scale != 0) kullanan blok sayısı.
    pub scaled_ref: u64,
    /// CDEF ile filtrelenen 8×8 blok sayısı (en az bir düzlem).
    pub cdef_8x8_filtered: u64,
    /// CDEF luma filtre çağrısı sayısı (`fb[0]`).
    pub cdef_luma_blocks: u64,
    /// CDEF kroma filtre çağrısı sayısı (`fb[1]`/`fb[2]`, U ve V ayrı).
    pub cdef_chroma_blocks: u64,
    /// `cdef_idx == -1` ya da iki güç de 0 olduğu için atlanan 64×64 sayısı.
    pub cdef_skipped64: u64,
    /// `noskip_mask` sıfır olduğu için atlanan 8×8 sayısı.
    pub cdef_skipped8: u64,
    /// `adjust_strength` sıfır döndürdüğü için luma filtresi atlanan 8×8.
    pub cdef_adj_zero: u64,
    /// 4:2:2 kroma birincil yön tablosu (`uv_dirs[1]`) kullanılan 8×8.
    pub cdef_uv422_pri: u64,
    /// `cdef_find_dir` yön dağılımı (0..7).
    pub cdef_dir_hist: [u64; 8],
    /// LR sözdizimi: okunan birim sayısı (`read_restoration_info`).
    pub lr_units: u64,
    /// LR sözdizimi: `SWITCHABLE` karede okunan birim sayısı.
    pub lr_switchable_units: u64,
    /// LR sözdizimi: türü `NONE` çıkan birim sayısı.
    pub lr_none_units: u64,
    /// LR sözdizimi: Wiener birimi sayısı.
    pub lr_wiener_units: u64,
    /// LR sözdizimi: SGR birimi sayısı.
    pub lr_sgr_units: u64,
    /// LR şerit çağrısı: Wiener 7 dokunuş (`lr.wiener[0]`).
    pub lr_wiener7: u64,
    /// LR şerit çağrısı: Wiener 5 dokunuş (`lr.wiener[1]`).
    pub lr_wiener5: u64,
    /// LR şerit çağrısı: SGR 5×5 (`lr.sgr[0]`).
    pub lr_sgr5x5: u64,
    /// LR şerit çağrısı: SGR 3×3 (`lr.sgr[1]`).
    pub lr_sgr3x3: u64,
    /// LR şerit çağrısı: SGR karma (`lr.sgr[2]`).
    pub lr_sgrmix: u64,
    /// LR luma birim boyutu (piksel; 0 = luma LR kapalı).
    pub lr_unit_y: u64,
    /// LR kroma birim boyutu (piksel; 0 = kroma LR kapalı).
    pub lr_unit_uv: u64,
    /// Superres karesi (1 = `width[0] != width[1]`, büyütme uygulandı).
    pub sr_frame: u64,
    /// Superres paydası (`width_scale_denominator`, 9..16; 0 = superres yok).
    pub sr_denom: u64,
    /// Superres + LR (büyütülmüş karede LR).
    pub sr_lr: u64,
    /// Superres'li (büyütülmüş) referanstan ölçekli MC yapan blok sayısı.
    pub sr_ref_scaled: u64,
    /// Film grain **bu çıktıya** uygulandı (1; `has_grain` ve
    /// `Config::apply_grain`). Kare çözümüne değil çıktıya bağlıdır:
    /// `show_existing` çıktısında da dolar (diğer sayaçlar orada sıfırdır).
    pub fg_applied: u64,
    /// Uygulanan grain parametreleri yuvadan yüklendi (`update = 0`).
    pub fg_update0: u64,
    /// Uygulanan grain'de örtüşme (`overlap_flag`).
    pub fg_overlap: u64,
    /// Uygulanan grain'de `chroma_scaling_from_luma`.
    pub fg_csfl: u64,
    /// Uygulanan grain'de kısıtlı aralık kırpması.
    pub fg_clip: u64,
    /// Uygulanan grain'in AR gecikmesi + 1 (0 = grain yok).
    pub fg_ar_lag1: u64,
    /// Uygulanan grain'de luma ölçekleme noktası var (`num_y_points != 0`).
    pub fg_y: u64,
    /// Uygulanan grain'de kroma ölçekleme noktası var.
    pub fg_uv: u64,
}

impl ToolCounts {
    /// Başka bir tile'ın blok/sözdizimi araç sayaçlarını bu sayaçlara ekler.
    pub(crate) fn merge_from(&mut self, other: &Self) {
        self.palette_y += other.palette_y;
        self.palette_uv += other.palette_uv;
        self.cfl += other.cfl;
        self.filter_intra += other.filter_intra;
        self.directional += other.directional;
        self.angle_delta += other.angle_delta;
        self.lossless_wht += other.lossless_wht;
        self.qmatrix += other.qmatrix;
        self.delta_q += other.delta_q;
        self.delta_lf += other.delta_lf;
        self.seg_block += other.seg_block;
        self.tx_split += other.tx_split;
        self.intrabc += other.intrabc;
        self.intrabc_residual += other.intrabc_residual;
        self.blocks += other.blocks;
        self.inter_single_ref += other.inter_single_ref;
        self.temporal_candidate += other.temporal_candidate;
        self.newmv += other.newmv;
        self.dual_filter += other.dual_filter;
        self.sub8x8_chroma += other.sub8x8_chroma;
        self.skip_mode += other.skip_mode;
        self.compound += other.compound;
        self.comp_avg += other.comp_avg;
        self.comp_weighted += other.comp_weighted;
        self.comp_wedge += other.comp_wedge;
        self.comp_seg += other.comp_seg;
        self.interintra_blend += other.interintra_blend;
        self.interintra_wedge += other.interintra_wedge;
        self.obmc += other.obmc;
        self.warp_local += other.warp_local;
        self.globalmv += other.globalmv;
        self.nearmv += other.nearmv;
        self.scaled_ref += other.scaled_ref;
        self.sr_ref_scaled += other.sr_ref_scaled;
    }
}

/// SB satırı bittiğinde çağrılan kanca (SB satırı boru hattı).
type SatirKancasi<'k, 'a> = Option<&'k mut dyn FnMut(&Dec<'a>, usize)>;

struct Dec<'a> {
    seq: &'a SequenceHeader,
    hdr: &'a FrameHeader,
    dsp: &'a DspDispatch,
    /// F3c: bu karenin bit derinliği tablosu — `Dec::new`'de **bir kez**
    /// seçilir; blok döngülerinde bit derinliği seçimi yoktur (DOG-05).
    bdsp: &'a BitDepthDsp,
    bd: BitDepth,
    chroma: ChromaFormat,
    ss_hor: usize,
    ss_ver: usize,
    has_chroma: bool,
    bw: usize,
    bh: usize,
    /// `f->w4` = (genişlik + 3) >> 2 (loop filter ızgarası).
    w4: usize,
    /// `f->h4` = (yükseklik + 3) >> 2.
    h4: usize,
    sb128: bool,
    sb_shift: u32,
    sb_step: usize,
    /// Bant tamponları sanal aşırı kapasiteli mi ayrılsın (yalnız bellek sınırı yokken)?
    bant_asiri: bool,
    pic: PicBuf,
    blocks: Blocks,
    above_base: usize,
    sb128w: usize,
    bx: usize,
    by: usize,
    col_start: usize,
    col_end: usize,
    row_start: usize,
    row_end: usize,
    last_qidx: i32,
    last_delta_lf: [i8; 4],
    /// Kare geneli LF seviye tablosu (`f->lf.lvl`).
    frame_lflvl: crate::decode::loopfilter::LfLvlAll,
    /// Süper blok için geçerli LF seviye tablosu (`ts->lflvl`).
    lflvl: crate::decode::loopfilter::LfLvlAll,
    /// Deblocking durumu (loop filter seviyesi sıfırsa `None`).
    lf: Option<crate::decode::loopfilter::LfFrame>,
    /// CDEF kare düzeyi girdileri (`noskip_mask` + `cdef_idx`).
    cdef_state: crate::decode::cdef::CdefState,
    /// Loop restoration birim ızgarası ve `lr_ref` (S2c.2b; LR kapalıysa `None`).
    lr: Option<crate::decode::lr::LrState>,
    /// LR sözdizimi sayaçları (tanılama).
    lr_counts: crate::decode::lr::LrSyntaxCounts,
    /// Geçerli kuantalama tablosu; yalnız [`Dec::dq_koy`] ile değişir (`katsayi_env` ondan türer).
    dq: [[[u16; 2]; 3]; 8],
    frame_dq: [[[u16; 2]; 3]; 8],
    /// `decode_coefs` sabitleri, `[seg_id][plane]`.
    katsayi_env: [[CoefEnv; 3]; 8],
    /// Intra kenar hazırlama sabitleri (`[luma, kroma]`); [`Dec::karo_sinir_koy`] kurar.
    kenar: [KenarSabit; 2],
    cdef_idx: [i32; 4],
    scratch: Scratch,
    segmap: Vec<u8>,
    segmap_stride: usize,
    segmap_x_base: usize,
    segmap_y_base: usize,
    frame_segmap_stride: usize,
    pal: Palette,
    /// Çözülen kare sırası (DSP izi; yalnız tanılama).
    frame_no: u32,
    /// Uzamsal MV ızgarası (`refmvs`).
    refmvs: RefMvs,
    /// Referans yuvaları (piksel + CDF + segment + tmvs).
    refs: &'a [Option<Arc<RefFrame>>; 8],
    /// `f->prev_segmap` (birincil referanstan, boyut uyuyorsa).
    prev_segmap: Option<Arc<Vec<u8>>>,
    /// `f->refpoc[7]` — 7 referansın `frame_offset`'ı.
    refpoc: [u8; 7],
    /// `f->refrefpoc[7][7]`.
    refrefpoc: [[u8; 7]; 7],
    /// `t->tl_4x4_filter` — önceki inter bloğun 2B filtresi.
    tl_4x4_filter: u8,
    /// İki geçişli çözüm: 0 = tek geçiş, 1 = ayrıştırma, 2 = geri çatım ([`iki_gecis`]).
    pass: u8,
    /// Geçiş 1 çıktısı / geçiş 2 girdisi (yalnız iki geçişli karolarda dolu).
    tape: Option<iki_gecis::TileTape>,
    /// `f->svc[7][2]` — ölçekli referans ölçek/adım çarpanları.
    svc: [[ScalableMotionParams; 2]; 7],
    /// Kare başına `[referans][düzlem]` MC geometrisi ([`McGeo`]).
    mc_geo: [[McGeo<'a>; 3]; 7],
    /// `[referans][düzlem]` için `mc_geo` diliminde okunabilir (kesinleşmiş) düzlem satırı
    /// (tamamlanmış referansta `i32::MAX`); ilerlemeli referans bekleme denetimi.
    mc_avail: [[i32; 3]; 7],
    /// Referanslardan en az biri tamamlanmamış (ilerlemeli); MC okumaları bekleme denetler.
    ilerlemeli_ref: bool,
    /// Çözücü iptal bayrağı (ilerleme beklemelerini keser).
    cancel: Option<&'a core::sync::atomic::AtomicBool>,
    /// `f->gmv_warp_allowed[7]`.
    gmv_warp_allowed: [bool; 7],
    /// Global motion shear parametreleri (`u.abcd`).
    gmv_warp: [[i16; 4]; 7],
    /// `f->jnt_weights[7][7]` — mesafe ağırlıklı compound ağırlıkları.
    jnt_weights: [[u8; 7]; 7],
    tools: ToolCounts,
    sb128_frame: bool,
    multi_tile_frame: bool,
    segmentation_frame: bool,
    qmatrix_frame: bool,
    strict_std_compliance: bool,
}

/// İki kenar ağacı (dav1d `dav1d_intra_edge_tree`) — süreçte bir kez kurulur.
static EDGE_TREES: OnceLock<[EdgeTree; 2]> = OnceLock::new();

fn edge_trees() -> &'static [EdgeTree; 2] {
    EDGE_TREES.get_or_init(|| [EdgeTree::build(BL_128X128), EdgeTree::build(BL_64X64)])
}

/// `iclip_u8`.
#[inline]
fn clip_u8(v: i32) -> u8 {
    v.clamp(0, 255) as u8
}

/// `init_quant_tables` (`decode.c:54-74`).
#[allow(clippy::too_many_arguments)]
fn init_quant_tables(hdr: &FrameHeader, qidx: i32, out: &mut [[[u16; 2]; 3]; 8], hbd: usize) {
    let n_seg = if hdr.segmentation.enabled { 8 } else { 1 };
    for (i, row) in out.iter_mut().take(n_seg).enumerate() {
        let yac = if hdr.segmentation.enabled {
            clip_u8(qidx + i32::from(hdr.segmentation.seg_data.d[i].delta_q))
        } else {
            clip_u8(qidx)
        };
        let ydc = clip_u8(i32::from(yac) + i32::from(hdr.quant.ydc_delta));
        let uac = clip_u8(i32::from(yac) + i32::from(hdr.quant.uac_delta));
        let udc = clip_u8(i32::from(yac) + i32::from(hdr.quant.udc_delta));
        let vac = clip_u8(i32::from(yac) + i32::from(hdr.quant.vac_delta));
        let vdc = clip_u8(i32::from(yac) + i32::from(hdr.quant.vdc_delta));
        row[0] = [
            t::DQ_TBL[hbd][usize::from(ydc)][0],
            t::DQ_TBL[hbd][usize::from(yac)][1],
        ];
        row[1] = [
            t::DQ_TBL[hbd][usize::from(udc)][0],
            t::DQ_TBL[hbd][usize::from(uac)][1],
        ];
        row[2] = [
            t::DQ_TBL[hbd][usize::from(vdc)][0],
            t::DQ_TBL[hbd][usize::from(vac)][1],
        ];
    }
}

/// Kroma katsayı bağlamı indeksi (dav1d `recon_tmpl.c:831`):
/// `cbx4 = bx4 >> ss_hor`, `cby4 = by4 >> ss_ver`.
#[inline]
fn chroma_ctx4(b4: usize, ss: usize) -> usize {
    b4 >> ss
}

/// `neg_deinterleave` (`decode.c:169-189`).
fn neg_deinterleave(diff: i32, reference: i32, max: i32) -> i32 {
    if reference == 0 {
        return diff;
    }
    if reference >= max - 1 {
        return max - diff - 1;
    }
    if 2 * reference < max {
        if diff <= 2 * reference {
            if diff & 1 != 0 {
                reference + ((diff + 1) >> 1)
            } else {
                reference - (diff >> 1)
            }
        } else {
            diff
        }
    } else if diff <= 2 * (max - reference - 1) {
        if diff & 1 != 0 {
            reference + ((diff + 1) >> 1)
        } else {
            reference - (diff >> 1)
        }
    } else {
        max - (diff + 1)
    }
}

/// Okunan `diff` sembolünden segment kimliği (`decode.c:897-902`,
/// `969-975`), dav1d'nin C tür dönüşümleriyle birebir.
///
/// `last_active_segid` `int8_t`'dir; dav1d onu `unsigned`'a çevirir. Hiçbir
/// segment özelliği etkin değilken (−1) üst sınır `0xFFFF_FFFF + 1 = 0`'a
/// sarar, `seg_id > last` karşılaştırması işaretsiz yapılır ve hiç tutmaz.
/// Sonuç `uint8_t`'ye kesilir ve yalnız `>= 8` sıfırlanır. Böylece tahmin 0
/// iken okunan değer korunur. İşaretli karşılaştırma her kimliği 0'a çeker,
/// segment haritası ve sonraki bağlamlar kayar.
fn segid_from_diff(diff: i32, pred: i32, last_active_segid: i8) -> u8 {
    let last = i32::from(last_active_segid) as u32;
    let mut id = neg_deinterleave(diff, pred, last.wrapping_add(1) as i32) as u8;
    if u32::from(id) > last {
        id = 0;
    }
    if id >= 8 {
        id = 0;
    }
    id
}

/// `get_cur_frame_segid` (`env.h:439-460`).
fn get_cur_frame_segid(
    segmap: &[u8],
    stride: usize,
    by: usize,
    bx: usize,
    have_top: bool,
    have_left: bool,
) -> (i32, u8) {
    let base = by * stride + bx;
    if have_left && have_top {
        let l = i32::from(segmap[base - 1]);
        let a = i32::from(segmap[base - stride]);
        let al = i32::from(segmap[base - stride - 1]);
        let ctx = if l == a && al == l {
            2u8
        } else if l == a || al == l || a == al {
            1
        } else {
            0
        };
        (if a == al { a } else { l }, ctx)
    } else {
        let value = if have_left {
            i32::from(segmap[base - 1])
        } else if have_top {
            i32::from(segmap[base - stride])
        } else {
            0
        };
        (value, 0)
    }
}

/// Tanılama: **kullanılan** kenar baytlarının özeti (varsayılan kapalı).
///
/// `prepare_intra_edges` yalnız modun gerektirdiği baytları yazar
/// (`ipred_prepare_tmpl.c:55-108`); kalan baytlar tamponda önceki bloktan
/// kalır ve iki tarafta farklı olabilir. Özet bu yüzden yalnız kullanılan
/// aralıkları kapsar (T42: VERT modunda sol kenar).
const IP_TOP: u8 = 1;
const IP_LEFT: u8 = 2;
const IP_TOPRIGHT: u8 = 4;
const IP_BOTTOMLEFT: u8 = 8;
const IP_TOPLEFT: u8 = 16;
const IPRED_EDGE_NEEDS: [u8; 14] = [
    IP_TOP | IP_LEFT,
    IP_TOP,
    IP_LEFT,
    IP_LEFT,
    IP_TOP,
    0,
    IP_TOP | IP_TOPRIGHT | IP_TOPLEFT,
    IP_LEFT | IP_TOP | IP_TOPLEFT,
    IP_LEFT | IP_BOTTOMLEFT | IP_TOPLEFT,
    IP_LEFT | IP_TOP,
    IP_LEFT | IP_TOP,
    IP_LEFT | IP_TOP,
    IP_LEFT | IP_TOP | IP_TOPLEFT,
    IP_LEFT | IP_TOP | IP_TOPLEFT,
];

fn edge_hash_used(
    bytes: &[u8],
    topleft: usize,
    w: usize,
    h: usize,
    mode: usize,
    bpp: usize,
) -> u64 {
    let needs = IPRED_EDGE_NEEDS
        .get(mode)
        .copied()
        .unwrap_or(IP_LEFT | IP_TOP | IP_TOPLEFT);
    let mut hash = 1_469_598_103_934_665_603u64;
    let mut mix = |i: isize| {
        let off = (topleft as isize + i * bpp as isize) as usize;
        let v = if bpp == 2 {
            u64::from(u16::from_le_bytes([bytes[off], bytes[off + 1]]))
        } else {
            u64::from(bytes[off])
        };
        hash ^= v;
        hash = hash.wrapping_mul(1_099_511_628_211);
    };
    if needs & IP_BOTTOMLEFT != 0 {
        for i in (h + 1..=2 * h).rev() {
            mix(-(i as isize));
        }
    }
    if needs & IP_LEFT != 0 {
        for i in (1..=h).rev() {
            mix(-(i as isize));
        }
    }
    if needs & IP_TOPLEFT != 0 {
        mix(0);
    }
    if needs & IP_TOP != 0 {
        for i in 1..=w {
            mix(i as isize);
        }
    }
    if needs & IP_TOPRIGHT != 0 {
        for i in w + 1..=2 * w {
            mix(i as isize);
        }
    }
    hash
}

/// Tanılama: 16-bit ara tampon (warp8x8t) özeti.
fn pred_hash_i16(data: &[i16], off: usize, stride: usize, w: usize, h: usize) -> u64 {
    let mut hash = 1_469_598_103_934_665_603u64;
    for y in 0..h {
        for x in 0..w {
            let v = u16::from_ne_bytes(data[off + y * stride + x].to_ne_bytes());
            hash ^= u64::from(v);
            hash = hash.wrapping_mul(1_099_511_628_211);
        }
    }
    hash
}

/// Tanılama: 16 bit ara tampon özeti (`mct`, `avg`, `mask`).
fn hash_i16(data: &[i16]) -> u64 {
    let mut hash = 1_469_598_103_934_665_603u64;
    for &v in data {
        hash ^= u64::from(v as u16);
        hash = hash.wrapping_mul(1_099_511_628_211);
    }
    hash
}

/// Tanılama: warp satırı (`dsp_trace.c` `W` biçimi).
#[allow(clippy::too_many_arguments)]
fn warp_trace_line(
    frame: u32,
    fname: &str,
    bx: usize,
    by: usize,
    hash: u64,
    x: i64,
    y: i64,
    plane: usize,
    mx: i32,
    my: i32,
    refslot: u32,
    sx: u32,
    sy: u32,
    abcd: [i16; 4],
    matrix: [i32; 6],
) {
    let _ = matrix;
    crate::trace_eprintln!(
        "W {frame} {fname} {bx} {by} {hash:016x} {x} {y} {plane} {mx} {my} {refslot} {sx} {sy} {} {} {} {}",
        abcd[0],
        abcd[1],
        abcd[2],
        abcd[3]
    );
}

/// Tanılama: OBMC blend satırı (`dsp_trace.c` `B` biçimi).
fn blend_trace_line(frame: u32, fname: &str, bx: usize, by: usize, w: usize, h: usize, hash: u64) {
    crate::trace_eprintln!("B {frame} {fname} {bx} {by} {w} {h} {hash:016x}");
}

/// Tanılama: MC çağrı satırı (`dsp_trace.c` `D` biçimi).
#[allow(clippy::too_many_arguments)]
fn mc_trace_line(
    frame: u32,
    fname: &str,
    filter: usize,
    bx: usize,
    by: usize,
    w: usize,
    h: usize,
    mx: i32,
    my: i32,
    p1: i32,
    p2: i32,
    refpoc: u32,
    sx: u32,
    sy: u32,
    hash: u64,
) {
    crate::trace_eprintln!(
        "D {frame} {fname} {filter} {bx} {by} {w} {h} {mx} {my} {p1} {p2} {refpoc} 0 {sx} {sy} {hash:016x}"
    );
}

/// Tanılama: tahmin edilen bloğun FNV-1a özeti (varsayılan kapalı).
fn pred_hash(data: &[u8], off: usize, stride: usize, w: usize, h: usize, bpp: usize) -> u64 {
    let mut hash = 1_469_598_103_934_665_603u64;
    for y in 0..h {
        for x in 0..w {
            let i = off + y * stride + x * bpp;
            let v = if bpp == 2 {
                u64::from(u16::from_le_bytes([data[i], data[i + 1]]))
            } else {
                u64::from(data[i])
            };
            hash ^= v;
            hash = hash.wrapping_mul(1_099_511_628_211);
        }
    }
    hash
}

/// dav1d `decode.c:281`: tek üst örnek özel yolu **yalnız alt 32 bite**
/// bakar; `masks[0]` bit 32 (sağ-üst örnek) özel yolu kapatmaz. İkinci
/// koşul sol-üst örneğin yokluğudur (`!(masks[1] >> 32)`).
fn warp_uses_single_top_sample(masks: &[u64; 2]) -> bool {
    masks[0] as u32 == 1 && (masks[1] >> 32) == 0
}

/// `derive_warpmv` örnek seçimi — dav1d `decode.c:315-329` birebir.
///
/// Eşik dışı örnekleri (`mvd[i] == -1`) dizinin sonundaki geçerli
/// örneklerle değiştirir. dav1d döngüsü her yer değiştirmeden sonra
/// **`i++`, `j--`** yapar (`for (…; k++, i++, j--)`); bu artırma/azaltma
/// eksikken aynı geçerli örnek iki kez kopyalanıyordu (iz: kare 1, blok
/// (1524, 560), `ret = 2` → dav1d `[(184,-72), (-72,56)]`, Rust
/// `[(184,-72), (184,-72)]`).
///
/// `assert(i != j)` ve `if (i > j) break;` sırası korunur. `i` daima
/// geçersiz (`-1`), `j` daima geçerli bir örneğe bakar; aynı indeks ikisi
/// olamaz, bu yüzden `debug_assert!` hiç düşmez. Kopyalama yalnız `i < j`
/// iken yapıldığından `j -= 1` öncesi `j >= 1`'dir; `usize` taşması
/// oluşmaz (`warp_ornek_secimi_dav1d_dongusu` testi bütün `mvd`
/// desenlerini dener).
fn select_warp_samples(pts: &mut [[[i32; 2]; 2]; 8], np: usize, ret: usize, mvd: &mut [i32; 8]) {
    let mut i = 0usize;
    let mut j = np - 1;
    for _ in 0..np - ret {
        while mvd[i] != -1 {
            i += 1;
        }
        while mvd[j] == -1 {
            j -= 1;
        }
        debug_assert!(i != j);
        if i > j {
            break;
        }
        // Eşik dışı örneğin yerine sonundaki geçerli örneği koy.
        mvd[i] = mvd[j];
        pts[i] = pts[j];
        i += 1;
        j -= 1;
    }
}

/// DSP çağrı izi ayarları — dav1d `DSP_TRACE`, `DSP_TRACE_FRAME`,
/// `DSP_TRACE_PLANE`, `DSP_TRACE_X/Y` karşılığı.
///
/// **Varsayılan kapalıdır**: `AV1OXIDE_DSP_TRACE` yoksa hiçbir satır yazılmaz.
/// Ayarlar bir kez (`OnceLock`) okunur; çağrı başına maliyet tek atomik yüktür.
/// Süzgeç adları Rust tarafında `AV1OXIDE_DSP_*`dir; `DSP_TRACE_*` de kabul
/// edilir, böylece iki taraf aynı ortam değişkenleriyle süzülebilir.
#[derive(Clone, Copy)]
struct DspTrace {
    on: bool,
    frame: i64,
    plane: i64,
    x: i64,
    y: i64,
    blk_trace: bool,
    lf_blk: bool,
    lf_dlf: bool,
    refmvs_trace: bool,
    lf_off: bool,
    cdef_off: bool,
    lr_off: bool,
}

#[cfg(feature = "std")]
fn dsp_trace_env(birincil: &str, ikincil: &str) -> i64 {
    std::env::var(birincil)
        .ok()
        .or_else(|| std::env::var(ikincil).ok())
        .and_then(|v| v.parse().ok())
        .unwrap_or(-1)
}

#[inline(always)]
fn dsp_trace() -> &'static DspTrace {
    #[cfg(feature = "std")]
    {
        static T: OnceLock<DspTrace> = OnceLock::new();
        T.get_or_init(|| DspTrace {
            on: std::env::var_os("AV1OXIDE_DSP_TRACE").is_some(),
            frame: dsp_trace_env("AV1OXIDE_DSP_FRAME", "DSP_TRACE_FRAME"),
            plane: dsp_trace_env("AV1OXIDE_DSP_PLANE", "DSP_TRACE_PLANE"),
            x: dsp_trace_env("AV1OXIDE_DSP_X", "DSP_TRACE_X"),
            y: dsp_trace_env("AV1OXIDE_DSP_Y", "DSP_TRACE_Y"),
            blk_trace: std::env::var_os("AV1OXIDE_TRACE").is_some(),
            lf_blk: std::env::var_os("AV1OXIDE_LF_BLK").is_some(),
            lf_dlf: std::env::var_os("AV1OXIDE_LF_DLF").is_some(),
            refmvs_trace: std::env::var_os("AV1OXIDE_REFMVS_TRACE").is_some(),
            lf_off: std::env::var_os("AV1OXIDE_LF_OFF").is_some(),
            cdef_off: std::env::var_os("AV1OXIDE_CDEF_OFF").is_some(),
            lr_off: std::env::var_os("AV1OXIDE_LR_OFF").is_some(),
        })
    }
    #[cfg(not(feature = "std"))]
    {
        static DEFAULT: DspTrace = DspTrace {
            on: false,
            frame: -1,
            plane: -1,
            x: -1,
            y: -1,
            blk_trace: false,
            lf_blk: false,
            lf_dlf: false,
            refmvs_trace: false,
            lf_off: false,
            cdef_off: false,
            lr_off: false,
        };
        &DEFAULT
    }
}

impl DspTrace {
    /// Kare süzgeci (`DSP_TRACE_FRAME`).
    fn frame_ok(&self, frame: u32) -> bool {
        self.on && (self.frame < 0 || self.frame == i64::from(frame))
    }

    /// Kare + düzlem + x/y süzgeci (`DSP_TRACE_PLANE`, `DSP_TRACE_X/Y`).
    fn pos_ok(&self, frame: u32, plane: usize, x: usize, y: usize) -> bool {
        self.frame_ok(frame)
            && (self.plane < 0 || self.plane == plane as i64)
            && (self.x < 0 || self.x == x as i64)
            && (self.y < 0 || self.y == y as i64)
    }
}

/// `mct` / `mct_scaled` satırı — `scripts/oracle/dsp_trace.c` `N` biçimi.
/// Çıktı **16 bit ara tampondur** (`prep`), özet `w*h` i16 üzerinden alınır.
#[allow(clippy::too_many_arguments)]
fn mct_trace_line(
    frame: u32,
    fname: &str,
    filter: usize,
    bx: usize,
    by: usize,
    w: usize,
    h: usize,
    mx: i32,
    my: i32,
    p1: i32,
    p2: i32,
    refpoc: u32,
    sx: u32,
    sy: u32,
    hash: u64,
) {
    crate::trace_eprintln!(
        "N {frame} {fname} {filter} {bx} {by} {w} {h} {mx} {my} {p1} {p2} {refpoc} 0 {sx} {sy} {hash:016x}"
    );
}

/// `avg` / `w_avg` satırı — `dsp_trace.c` `A` biçimi.
#[allow(clippy::too_many_arguments)]
fn avg_trace_line(
    frame: u32,
    fname: &str,
    bx: usize,
    by: usize,
    w: usize,
    h: usize,
    weight: i32,
    hash_dst: u64,
    hash_t1: u64,
    hash_t2: u64,
) {
    crate::trace_eprintln!(
        "A {frame} {fname} {bx} {by} {w} {h} {weight} {hash_dst:016x} {hash_t1:016x} {hash_t2:016x}"
    );
}

/// `mask` / `w_mask` satırı — `dsp_trace.c` `C` biçimi.
#[allow(clippy::too_many_arguments)]
fn mask_trace_line(
    frame: u32,
    fname: &str,
    idx: usize,
    sign: i32,
    bx: usize,
    by: usize,
    w: usize,
    h: usize,
    hash_dst: u64,
    hash_t1: u64,
    hash_t2: u64,
    hash_mask: u64,
) {
    crate::trace_eprintln!(
        "C {frame} {fname} {idx} {sign} {bx} {by} {w} {h} {hash_dst:016x} {hash_t1:016x} {hash_t2:016x} {hash_mask:016x}"
    );
}

/// `emu_edge` satırı — `dsp_trace.c` `E` biçimi.
#[allow(clippy::too_many_arguments)]
fn emu_trace_line(
    frame: u32,
    bx: usize,
    by: usize,
    bw: usize,
    bh: usize,
    iw: usize,
    ih: usize,
    x: i32,
    y: i32,
    hash: u64,
) {
    crate::trace_eprintln!("E {frame} {bx} {by} {bw} {bh} {iw} {ih} {x} {y} {hash:016x}");
}

/// itx satırı — `dsp_trace.c` `T` biçimi. Konum **gerçek hedef** (düzlem
/// pikseli) ve `DSP_TRACE_PLANE`/`DSP_TRACE_X/Y` süzgeçleri uygulanır.
#[allow(clippy::too_many_arguments)]
fn itx_trace_line(
    frame: u32,
    plane: usize,
    x: usize,
    y: usize,
    tx: u8,
    txtp: u8,
    eob: i32,
    bpc: u8,
    n: usize,
    bdmax: u32,
    cf: &[i32],
) {
    if !dsp_trace().pos_ok(frame, plane, x, y) {
        return;
    }
    let mut line = format!("T {frame} {plane} {x} {y} {tx} {txtp} {eob} {bpc} {n} {bdmax}");
    for (i, c) in cf.iter().take(n).enumerate() {
        if *c != 0 {
            let _ = core::fmt::Write::write_fmt(&mut line, format_args!(" {i}:{c}"));
        }
    }
    crate::trace_eprintln!("{line}");
}

/// Blok satırı — `dsp_trace.c` `K` biçimi.
fn block_trace_line(frame: u32, bx: usize, by: usize, bs: u8, b: &Av1Block) {
    crate::trace_eprintln!(
        "K {frame} {bx} {by} {bs} {} {} {} {} {} {} {} {} {} {} {}",
        u8::from(b.intra),
        if b.intra { 0 } else { b.comp_type },
        if b.intra { 0 } else { b.interintra_type },
        if b.intra || b.comp_type != 0 {
            0
        } else {
            b.motion_mode
        },
        if b.intra { 0 } else { b.filter2d },
        if b.intra { 0 } else { b.ref0 },
        if b.intra { 0 } else { b.ref1 },
        if b.intra { 0 } else { b.mv[0].x },
        if b.intra { 0 } else { b.mv[0].y },
        u8::from(b.skip_mode),
        u8::from(b.skip)
    );
}

/// Kare segment haritasının başlangıcı — dav1d `decode.c:3618-3672` üç dalı.
///
/// - Segmentasyon kapalı: dav1d `cur_segmap = NULL` saklar; Rust sıfır dolu
///   vektör saklar. Sonraki kare bunu önceki harita olarak görse bile
///   kopyalanan baytlar sıfırdır — dav1d'nin sıfırlanmış yeni haritasıyla
///   aynı sonucu verir.
/// - `update_map = 1`: yeni harita tahsis edilir (`:3644-3651`); içerik
///   `decode_b` sonunda blok blok yazılır. Rust sıfırla başlatır (dav1d
///   havuzdan gelen tamponu sıfırlamaz, ama her blok yazıldığı için fark
///   yoktur).
/// - `update_map = 0` ve önceki harita var: **önceki harita paylaşılır**
///   (`:3652-3657`). Rust referans sayımı yerine bayt kopyası kullanır;
///   referans yuvasına da bu harita kaydedilir (`:3690-3693`).
/// - `update_map = 0` ve önceki harita yok: sıfırlanmış yeni harita
///   (`:3658-3667`).
#[allow(dead_code)]
fn init_segmap(
    hdr: &FrameHeader,
    stride: usize,
    height: usize,
    prev: Option<&[u8]>,
    butce: &Butce,
) -> Result<Vec<u8>> {
    init_segmap_with_reuse(hdr, stride, height, prev, Vec::new(), butce)
}

fn init_segmap_with_reuse(
    hdr: &FrameHeader,
    stride: usize,
    height: usize,
    prev: Option<&[u8]>,
    old_map: Vec<u8>,
    butce: &Butce,
) -> Result<Vec<u8>> {
    let len = stride * height.max(1);
    let mut map = butce.reuse_vec(old_map, len, 0u8)?;
    if hdr.segmentation.enabled
        && !hdr.segmentation.update_map
        && let Some(prev) = prev
    {
        let n = prev.len().min(len);
        map[..n].copy_from_slice(&prev[..n]);
    }
    Ok(map)
}

/// `get_prev_frame_segid` (`decode.c:489-505`) — bloktaki en küçük segment
/// kimliği; sıfır görülünce erken çıkış, harita dışına taşma yok.
fn prev_segid_in_map(map: &[u8], stride: usize, by: usize, bx: usize, w4: usize, h4: usize) -> u8 {
    let mut seg_id = 8u8;
    for y in 0..h4.max(1) {
        let base = (by + y) * stride + bx;
        if base + w4 > map.len() {
            break;
        }
        for x in 0..w4 {
            seg_id = seg_id.min(map[base + x]);
        }
        if seg_id == 0 {
            break;
        }
    }
    if seg_id >= 8 { 0 } else { seg_id }
}

/// dav1d `decode.c:3592-3605`: `ref_mvs[i]` yalnız referans karenin **kendi refmvs'i varsa**
/// (inter/switch) ve boyutlar uyuşuyorsa dolar; `c->refs[].refmvs == NULL` olduğunda
/// (anahtar/intra referans) temporal aday yoktur. Yalnız boyuta bakmak intra referansın sıfır
/// dolu `tmvs` tamponunu "var" sayar, `mfmv` planına fazladan referans girer ve projeksiyon
/// kayar (T40: `test4331_4344` k9; ref 6 dav1d'de NULL). `ref_w` referansın kodlanan
/// genişliğinden (`ref_coded_width`, `decode.c:3595-3597`); superres'li referansın piksel
/// tamponu büyütülmüş genişliktedir.
fn ref_tmvs_uygun(r: &RefFrame, bw: usize, bh: usize) -> bool {
    let ref_has_mvs = matches!(
        r.hdr.frame_type,
        crate::bitstream::frame_header::FrameType::Inter
            | crate::bitstream::frame_header::FrameType::Switch
    );
    let ref_w = ((r.hdr.width[0] as usize + 7) >> 3) << 1;
    ref_has_mvs && ref_w == bw && r.bh == bh && r.tmvs.total_len() == r.tmvs_stride * (r.bh / 2)
}

impl<'a> Dec<'a> {
    /// Kare çözücüyü çağıranın `yer` yuvasında kurar (kare düzeyi tablolar + tamponlar) ve ona
    /// başvuru döndürür. `Dec` büyüktür (~8,7 KB): değerle döndürmek (`Result<Self>` + `?`) kare
    /// başına iki tam kopya demekti; yuvaya doğrudan kurulur, kurulumun geri kalanı yerinde yapılır.
    #[allow(clippy::too_many_arguments)]
    fn new<'y>(
        yer: &'y mut Option<Self>,
        seq: &'a SequenceHeader,
        hdr: &'a FrameHeader,
        dsp: &'a DspDispatch,
        refs: &'a [Option<Arc<RefFrame>>; 8],
        prev_segmap: Option<Arc<Vec<u8>>>,
        work_bufs: &mut WorkFrameBufs,
        buf_pool: &DecodeBufPool,
        butce: &'a Butce,
        parallel_tiles: bool,
        strict_std_compliance: bool,
        pool: Option<&crate::thread::WorkerPool>,
        cancel: Option<&'a core::sync::atomic::AtomicBool>,
        tmvs_satirli: bool,
        tmvs_tembel: Option<Arc<core::sync::atomic::AtomicBool>>,
    ) -> Result<&'y mut Self> {
        let bd = match seq.hbd {
            0 => BitDepth::Eight,
            1 => BitDepth::Ten,
            2 => BitDepth::Twelve,
            _ => return Err(Error::Unsupported("geçersiz seq hbd")),
        };
        let chroma = match seq.layout.raw() {
            0 => ChromaFormat::Monochrome,
            1 => ChromaFormat::C420,
            2 => ChromaFormat::C422,
            _ => ChromaFormat::C444,
        };
        let width = hdr.width[0] as usize;
        let height = hdr.height as usize;
        if width == 0 || height == 0 {
            return Err(Error::InvalidData("kare boyutu sıfır"));
        }
        let (ss_hor, ss_ver) = chroma.chroma_shift();
        let (ss_hor, ss_ver) = (ss_hor as usize, ss_ver as usize);
        // dav1d `decode.c:3561-3562`: blok gezinmesi ve blok bağlamı sınırları
        // 8 piksele yuvarlanmış `bw`/`bh` kullanır — 4 piksele yuvarlanmış
        // `w4`/`h4` **değil**. `w4`/`h4` yalnız loop filter maskesinde geçer.
        let bw = ((width + 7) >> 3) << 1;
        let bh = ((height + 7) >> 3) << 1;
        let sb128 = seq.sb128;
        let sb_shift = 4 + u32::from(sb128);
        let sb_step = 1usize << sb_shift;
        let sb128w = (bw + 31) >> 5;
        let w4 = (width + 3) >> 2;
        let h4 = (height + 3) >> 2;
        let segmap_stride = sb128w * 32;
        let segmap_height = ((bh + 31) >> 5) * 32;
        let hbd = usize::from(match bd {
            BitDepth::Eight => 0u8,
            BitDepth::Ten => 1,
            BitDepth::Twelve => 2,
        });
        let mut dq = [[[0u16; 2]; 3]; 8];
        init_quant_tables(hdr, i32::from(hdr.quant.yac), &mut dq, hbd);
        let has_limit = butce.has_limit();
        let pic_lens = PicBuf::plane_byte_lens(width, height, chroma, bd)?;
        let old_pic_data = buf_pool.take_u8_triple(pic_lens, has_limit);
        let pic = PicBuf::new_with_reuse(width, height, chroma, bd, old_pic_data, butce)?;
        let frame_lflvl = crate::decode::loopfilter::calc_lf_values(hdr, [0; 4]);
        let tiles_cover_frame = parallel_tiles
            && hdr.tiling.cols > 0
            && hdr.tiling.rows > 0
            && usize::from(hdr.tiling.col_start_sb[usize::from(hdr.tiling.cols)]) * sb_step >= bw
            && usize::from(hdr.tiling.row_start_sb[usize::from(hdr.tiling.rows)]) * sb_step >= bh;
        let need_refmvs =
            !matches!(hdr.frame_type, FrameType::Key | FrameType::Intra) || hdr.allow_intrabc;
        let old_lf = core::mem::take(&mut work_bufs.lf);
        let lf = if hdr.loopfilter.level_y[0] != 0 || hdr.loopfilter.level_y[1] != 0 {
            Some(crate::decode::loopfilter::LfFrame::new_with_reuse(
                hdr,
                w4,
                h4,
                ss_hor,
                ss_ver,
                sb128,
                old_lf,
                butce,
                tiles_cover_frame,
            )?)
        } else {
            work_bufs.lf = old_lf;
            None
        };
        let old_segmap = buf_pool.take_segmap_vec(segmap_stride * segmap_height.max(1), has_limit);
        crate::dsp::profil_bd!(bd);
        // Görev bağlamı ve hedefler (tahsis sırası eski kurulumla aynı: bütçe hatası aynı yerde).
        let blocks = if parallel_tiles {
            Blocks::new_empty()
        } else {
            Blocks::new_with_reuse(
                sb128w,
                usize::from(hdr.tiling.rows),
                core::mem::take(&mut work_bufs.blocks),
                butce,
            )?
        };
        let cdef_state = crate::decode::cdef::CdefState::new_with_reuse(
            bw,
            bh,
            work_bufs.cdef_state.take(),
            butce,
        )?;
        let lr = crate::decode::lr::LrState::new_with_reuse(
            hdr,
            chroma,
            core::mem::take(&mut work_bufs.lr_mask),
            butce,
        )?;
        let scratch = if parallel_tiles {
            Scratch::new_empty()
        } else {
            Scratch::new_with_reuse(bd, work_bufs.scratch.take(), butce)?
        };
        let segmap = init_segmap_with_reuse(
            hdr,
            segmap_stride,
            segmap_height,
            prev_segmap.as_ref().map(|m| m.as_slice()),
            old_segmap,
            butce,
        )?;
        let refmvs = if !need_refmvs || parallel_tiles {
            RefMvs::new_empty(width, height, *dsp.refmvs())
        } else {
            RefMvs::new_with_reuse(
                width,
                height,
                *dsp.refmvs(),
                core::mem::take(&mut work_bufs.refmvs_grid),
                butce,
            )?
        };
        let kare = baglam::KareBaglami {
            seq,
            hdr,
            dsp,
            refs,
            prev_segmap,
            cancel,
            sabit: baglam::KareSabit {
                bd,
                chroma,
                ss_hor,
                ss_ver,
                has_chroma: chroma.has_chroma(),
                bw,
                bh,
                w4,
                h4,
                sb128,
                sb_shift,
                sb_step,
                bant_asiri: !has_limit && iki_gecis::asiri_izinli(),
                sb128w,
                frame_lflvl,
                frame_dq: dq,
                frame_segmap_stride: segmap_stride,
                frame_no: 0,
                refpoc: [0; 7],
                refrefpoc: [[0; 7]; 7],
                svc: [[ScalableMotionParams::default(); 2]; 7],
                gmv_warp_allowed: [false; 7],
                gmv_warp: [[0; 4]; 7],
                jnt_weights: [[0; 7]; 7],
                sb128_frame: sb128,
                multi_tile_frame: usize::from(hdr.tiling.cols) * usize::from(hdr.tiling.rows) > 1,
                segmentation_frame: hdr.segmentation.enabled,
                qmatrix_frame: hdr.quant.qm,
                strict_std_compliance,
            },
        };
        let dec = yer.insert(Self::kur(
            kare,
            baglam::GorevBaglami { scratch },
            baglam::KareHedefleri {
                pic,
                blocks,
                lf,
                cdef_state,
                lr,
                lr_counts: crate::decode::lr::LrSyntaxCounts::default(),
                segmap,
                segmap_stride,
                segmap_x_base: 0,
                segmap_y_base: 0,
                refmvs,
                tools: ToolCounts::default(),
            },
            baglam::McDurum::BOS,
        ));
        // Above bağlamları kare başında sıfırlanır (`reset_context`).
        let keyframe = matches!(hdr.frame_type, FrameType::Key | FrameType::Intra);
        for ctx in &mut dec.blocks.above {
            reset_context(ctx, keyframe);
        }
        // Inter/switch karelerde referans türetilmiş durumu kur.
        if matches!(hdr.frame_type, FrameType::Inter | FrameType::Switch) {
            let mut refpoc = [0u8; 7];
            let mut refrefpoc = [[0u8; 7]; 7];
            let mut ref_tmvs: [Option<&[TemporalBlock]>; 7] = [None; 7];
            // İlerlemeli (henüz bitmemiş) referansların temporal ızgaraları: satırlar kesinleştikçe
            // 16 satırlık pencereler yüklenir (`load_temporal_ilerlemeli`).
            let mut ref_tmvs_pg: [Option<&crate::decode::progress::TmvsShared>; 7] = [None; 7];
            let mut ilerlemeli_tmvs = false;
            let mut tembel_kaynak: [Option<Arc<crate::decode::progress::TmvsShared>>; 7] =
                [None, None, None, None, None, None, None];
            let mut tembel_ilerlemeli = [false; 7];
            for i in 0..7 {
                let slot = usize::from(hdr.refidx[i] as u8);
                let Some(r) = refs.get(slot).and_then(|r| r.as_ref()) else {
                    return Err(Error::Unsupported("referans çözülmedi: inter referans"));
                };
                refpoc[i] = r.hdr.frame_offset;
                refrefpoc[i] = r.refpoc;
                // Uygunluk kuralı (`decode.c:3592-3605`): bkz. [`ref_tmvs_uygun`].
                if ref_tmvs_uygun(r, dec.bw, dec.bh) {
                    tembel_kaynak[i] = Some(Arc::clone(&r.tmvs));
                    tembel_ilerlemeli[i] = !r.tmvs.is_done();
                    if r.tmvs.is_done() {
                        ref_tmvs[i] = Some(r.tmvs.done_slice());
                    } else {
                        // Yer tutucu: `init_frame` yalnız varlığa bakar; gerçek dilimler
                        // pencere başına `load_temporal_ilerlemeli` içinde alınır.
                        ref_tmvs[i] = Some(&[]);
                        ref_tmvs_pg[i] = Some(&r.tmvs);
                        ilerlemeli_tmvs = true;
                    }
                }
            }
            dec.refpoc = refpoc;
            dec.refrefpoc = refrefpoc;
            // Ölçekli referans (`decode.c:3465-3495`).
            for i in 0..7 {
                let slot = usize::from(hdr.refidx[i] as u8);
                let Some(r) = refs.get(slot).and_then(|r| r.as_ref()) else {
                    return Err(Error::Unsupported("referans çözülmedi: inter referans"));
                };
                let cur_w = hdr.width[0] as usize;
                let cur_h = hdr.height as usize;
                if cur_w != r.pic.width || cur_h != r.pic.height {
                    // `scale_fac(ref_sz, this_sz) = ((ref_sz << 14) + (this_sz >> 1)) / this_sz`
                    let scale_fac = |ref_sz: usize, this_sz: usize| -> i32 {
                        (((ref_sz << 14) + (this_sz >> 1)) / this_sz) as i32
                    };
                    dec.svc[i][0].scale = scale_fac(r.pic.width, cur_w);
                    dec.svc[i][1].scale = scale_fac(r.pic.height, cur_h);
                    dec.svc[i][0].step = (dec.svc[i][0].scale + 8) >> 4;
                    dec.svc[i][1].step = (dec.svc[i][1].scale + 8) >> 4;
                }
                let wm = &hdr.gmv[i];
                let shear = if wm.kind.raw()
                    > crate::bitstream::frame_header::WarpedMotionType::Translation.raw()
                {
                    warpv::get_shear_params(wm)
                } else {
                    None
                };
                if let Some(p) = shear {
                    dec.gmv_warp[i] = p;
                }
                dec.gmv_warp_allowed[i] = wm.kind.raw()
                    > crate::bitstream::frame_header::WarpedMotionType::Translation.raw()
                    && !hdr.force_integer_mv
                    && shear.is_some()
                    && dec.svc[i][0].scale == 0;
            }
            mc_geo_yaz(
                &mut dec.mc_geo,
                &mut dec.mc_avail,
                refs,
                &hdr.refidx,
                &dec.svc,
                ss_hor,
                ss_ver,
            );
            dec.ilerlemeli_ref = mc_avail_ilerlemeli(&dec.mc_avail);
            // Mesafe ağırlıklı compound ağırlıkları (`decode.c:3098-3131`).
            if hdr.switchable_comp_refs {
                const QUANT_DIST_WEIGHT: [[i32; 2]; 3] = [[2, 3], [2, 5], [2, 7]];
                const QUANT_DIST_LOOKUP: [[u8; 2]; 4] = [[9, 7], [11, 5], [12, 4], [13, 3]];
                for i in 0..7 {
                    let ref0poc = i32::from(refpoc[i]);
                    for (j, &p1) in refpoc.iter().enumerate().skip(i + 1) {
                        let ref1poc = i32::from(p1);
                        let cur = i32::from(hdr.frame_offset);
                        let d1 = crate::bitstream::frame_header::get_poc_diff(
                            seq.order_hint_n_bits,
                            ref0poc,
                            cur,
                        )
                        .abs()
                        .min(31);
                        let d0 = crate::bitstream::frame_header::get_poc_diff(
                            seq.order_hint_n_bits,
                            ref1poc,
                            cur,
                        )
                        .abs()
                        .min(31);
                        let order = usize::from(d0 <= d1);
                        let mut k = 0usize;
                        while k < 3 {
                            let c0 = QUANT_DIST_WEIGHT[k][order];
                            let c1 = QUANT_DIST_WEIGHT[k][1 - order];
                            let d0_c0 = d0 * c0;
                            let d1_c1 = d1 * c1;
                            if (d0 > d1 && d0_c0 < d1_c1) || (d0 <= d1 && d0_c0 > d1_c1) {
                                break;
                            }
                            k += 1;
                        }
                        dec.jnt_weights[i][j] = QUANT_DIST_LOOKUP[k.min(3)][order];
                    }
                }
            }
            // Tembel projeksiyon: yalnız bitmemiş (ilerlemeli) referans varken; aksi hâlde istekli yükleme.
            let tembel = tmvs_tembel.is_some() && ilerlemeli_tmvs;
            dec.refmvs.init_frame(
                hdr,
                seq.order_hint_n_bits,
                &refpoc,
                &refrefpoc,
                &ref_tmvs,
                core::mem::take(&mut work_bufs.refmvs_rp_proj),
                // ST kare düzeni tek pencere kullanır ve onu kendisi kurar (`rp_pencere_kur`).
                tembel || (tmvs_satirli && !ilerlemeli_tmvs),
                butce,
            )?;
            if let Some(iptal) = tmvs_tembel.filter(|_| tembel) {
                dec.refmvs
                    .tembel_kur(tembel_kaynak, tembel_ilerlemeli, iptal);
            } else if ilerlemeli_tmvs {
                dec.refmvs
                    .load_temporal_ilerlemeli(
                        &ref_tmvs,
                        &ref_tmvs_pg,
                        cancel.unwrap_or(&NEVER_IPTAL),
                    )
                    .map_err(|_| Error::Unsupported("referans çözülmedi: inter referans"))?;
            } else if !tmvs_satirli {
                // `tmvs_satirli`: çağıran (ST kare düzeni) SB satırı başına yükler.
                dec.refmvs.load_temporal(&ref_tmvs, pool);
            }
        }
        Ok(dec)
    }

    /// `decode.c:1893-1900`: lossless segmentte maske tx boyları TX_4X4'e
    /// zorlanır (skip blokta bile; `read_vartx_tree` bunu yapmaz).
    fn lf_tx(&self, seg: usize, b: &Av1Block) -> (usize, usize) {
        if self.hdr.segmentation.lossless[seg] {
            (usize::from(TX_4X4), usize::from(TX_4X4))
        } else {
            (usize::from(b.max_ytx), usize::from(b.uvtx))
        }
    }

    /// `dav1d_create_lf_mask_intra/inter` çağrısı (`decode.c:1224,1893-1900`).
    ///
    /// Karede deblocking kapalıysa hiçbir şey yapmaz (dav1d de maskeyi yalnız
    /// `loopfilter.level_y` sıfırdan farklıysa üretir); aksi hâlde kenar
    /// maskelerini, 4×4 seviye önbelleğini ve `tx_lpf_*` bağlamlarını yazar.
    fn create_lf_mask(&mut self, bs: u8, b: &Av1Block, intra: bool) {
        if self.lf.is_none() {
            return;
        }
        let b_dim = t::BLOCK_DIMENSIONS[usize::from(bs)];
        let bw4 = usize::from(b_dim[0]);
        let bh4 = usize::from(b_dim[1]);
        let ss_hor = self.ss_hor;
        let ss_ver = self.ss_ver;
        let has_chroma = self.has_chroma
            && (bw4 > ss_hor || self.bx & 1 != 0)
            && (bh4 > ss_ver || self.by & 1 != 0);
        let seg = usize::from(b.seg_id);
        let t = &self.lflvl[seg];
        let lv = if intra {
            u32::from(t[0][0][0])
                | u32::from(t[1][0][0]) << 8
                | u32::from(t[2][0][0]) << 16
                | u32::from(t[3][0][0]) << 24
        } else {
            if !(0..7).contains(&b.ref0) {
                return;
            }
            let gmv = if b.comp_type != COMP_INTER_NONE {
                b.inter_mode == 6 // GLOBALMV_GLOBALMV
            } else {
                b.inter_mode == GLOBALMV
            };
            let r = usize::from(b.ref0 as u8) + 1;
            // dav1d `decode.c:1893-1900`: `[!is_globalmv]` — GLOBALMV **0**,
            // diğer inter kipler **1**.
            let g = usize::from(!gmv);
            u32::from(t[0][r][g])
                | u32::from(t[1][r][g]) << 8
                | u32::from(t[2][r][g]) << 16
                | u32::from(t[3][r][g]) << 24
        };
        if dsp_trace().lf_blk
            && self.by == 0
            && self.hdr.loopfilter.level_y[0] == 13
            && self.hdr.loopfilter.level_v == 61
        {
            crate::trace_eprintln!(
                "BLK bx={} by={} bs={} bw4={} bh4={} chroma={} intra={} seg={} lv={:?} ref0={} im={} ct={}",
                self.bx,
                self.by,
                bs,
                bw4,
                bh4,
                has_chroma,
                intra,
                b.seg_id,
                lv.to_le_bytes(),
                b.ref0,
                b.inter_mode,
                b.comp_type
            );
        }
        let ai = self.bx >> 5;
        let above_idx = self.above_base + ai;
        // Intra blok: bölünmemiş dönüşüm, iç kenarlar her zaman var.
        let ((ytx, uvtx), skip, tx_split) = if intra {
            ((usize::from(b.tx), usize::from(b.uvtx)), false, [0; 2])
        } else {
            (self.lf_tx(seg, b), b.skip, b.tx_split)
        };
        let lf = self.lf.as_mut().expect("lf");
        let above = &mut self.blocks.above[above_idx];
        let left = &mut self.blocks.left;
        lf.create_mask(
            self.bx,
            self.by,
            self.w4,
            self.h4,
            bs,
            skip,
            ytx,
            &tx_split,
            uvtx,
            lv,
            &mut above.lpf,
            &mut left.lpf,
            has_chroma,
        );
    }

    /// Bir karonun bütün süper blok satırlarını çözer.
    /// Karoları sırayla çözer; `satir_bitti` her SB satırı bitince çağrılır.
    fn decode_tiles_sirali(
        &mut self,
        hdr: &FrameHeader,
        tiles: &[&[u8]],
        cdf_in: &CdfContext,
        tile_cdfs: &mut Vec<CdfContext>,
        mut satir_bitti: SatirKancasi<'_, 'a>,
        iki_gecis: bool,
    ) -> Result<()> {
        let n_cols = usize::from(hdr.tiling.cols);
        let n_rows = usize::from(hdr.tiling.rows);
        let upd = usize::from(hdr.tiling.update).min((n_rows * n_cols).saturating_sub(1));
        // Güncelleme karosu (`upd`) doğrudan `tile_cdfs` yuvasında çözülür: kare sonu bağlamı için
        // ayrı kopya yok. Öteki karolar (çok karolu kare) tek bir çalışma bağlamını paylaşır; her
        // karo giriş bağlamından başlar.
        let mut calisma: Option<CdfContext> = None;
        for tile_row in 0..n_rows {
            for tile_col in 0..n_cols {
                let idx = tile_row * n_cols + tile_col;
                let cdf = if idx == upd {
                    tile_cdfs.extend_from_slice(core::slice::from_ref(cdf_in));
                    tile_cdfs
                        .last_mut()
                        .ok_or(Error::InvalidState("karo bağlamı yuvası yok"))?
                } else if let Some(c) = calisma.as_mut() {
                    c.copy_from(cdf_in);
                    c
                } else {
                    calisma.insert(cdf_in.clone())
                };
                if iki_gecis && satir_bitti.is_none() {
                    self.decode_tile_iki_gecis(tile_row, tile_col, tiles[idx], cdf, None)?;
                } else {
                    self.decode_tile(
                        tile_row,
                        tile_col,
                        tiles[idx],
                        cdf,
                        satir_bitti
                            .as_mut()
                            .map(|f| &mut **f as &mut dyn FnMut(&Self, usize)),
                    )?;
                }
            }
        }
        Ok(())
    }

    fn decode_tile(
        &mut self,
        tile_row: usize,
        tile_col: usize,
        data: &[u8],
        cdf: &mut CdfContext,
        mut satir_bitti: SatirKancasi<'_, 'a>,
    ) -> Result<()> {
        let mut msac =
            MsacContext::init_with_isa(data, self.hdr.disable_cdf_update, self.dsp.msac_isa());
        self.last_qidx = i32::from(self.hdr.quant.yac);
        self.last_delta_lf = [0; 4];
        self.dq_koy(self.frame_dq);
        let row_start_sb = usize::from(self.hdr.tiling.row_start_sb[tile_row]);
        let row_end_sb = usize::from(self.hdr.tiling.row_start_sb[tile_row + 1])
            .min((self.bh + self.sb_step - 1) >> self.sb_shift);
        let col_start = usize::from(self.hdr.tiling.col_start_sb[tile_col]) << self.sb_shift;
        let col_end =
            (usize::from(self.hdr.tiling.col_start_sb[tile_col + 1]) << self.sb_shift).min(self.bw);
        self.above_base = if self.blocks.above.len() <= self.sb128w {
            0
        } else {
            tile_row * self.sb128w
        };
        let row_start = row_start_sb << self.sb_shift;
        // dav1d `decode.c:2469`: `tiling.row_end = imin(row_sb_end << sb_shift,
        // f->bh)`. SB'ye yuvarlanmış uç, kare yüksekliğini aşarsa kırpılır;
        // aksi hâlde `prepare_intra_edges` görünür alan dışındaki dolgu
        // piksellerini "alt-sol komşu" sayar (dav1d saymaz).
        let row_end = (row_end_sb << self.sb_shift).min(self.bh);
        self.karo_sinir_koy(col_start, col_end, row_start, row_end);
        // Tile başında `lr_ref` varsayılanları (`decode.c:2470-2515`).
        if let Some(lr) = self.lr.as_mut() {
            lr.tile_init(self.row_start, self.col_start);
        }

        let root_bl = if self.sb128 { BL_128X128 } else { BL_64X64 };
        for sby in row_start_sb..row_end_sb {
            self.by = sby << self.sb_shift;
            // dav1d `decode.c:2657`: her SB satırında `reset_context(&t->l,
            // keyframe)`; `keyframe` yalnız KEY karede 1'dir. İnter karelerde
            // 0 verilmezse `comp_type`/`ref`/`mode` **bayat** kalır ve
            // compound/jnt bağlamları komşu tile'dan sızar.
            let keyframe = matches!(self.hdr.frame_type, FrameType::Key | FrameType::Intra);
            reset_context(&mut self.blocks.left, keyframe);
            self.blocks.left_pal = [[[0u16; 8]; 3]; 32];
            self.blocks.left_pal_uv_sz = [0u8; 32];
            let mut bx = col_start;
            while bx < col_end {
                self.bx = bx;
                self.reset_cdef();
                // SB başında LR birimleri (`decode.c:2669-2720`): `decode_sb`
                // öncesi, CDEF indeks sıfırlamasından sonra.
                if let Some(lr) = self.lr.as_mut() {
                    lr.read_sb(
                        &mut msac,
                        cdf,
                        self.bx,
                        self.by,
                        self.sb_step,
                        &mut self.lr_counts,
                    );
                }
                let node = edge_trees()[usize::from(!self.sb128)].root();
                self.decode_sb(&mut msac, cdf, root_bl, node)?;
                // dav1d `decode.c:948-963` + `2657-2678`: SB'nin `cdef_idx`
                // değerleri kare ızgarasına taşınır.
                self.cdef_state
                    .store_sb(self.bx, self.by, self.sb128, &self.cdef_idx);
                bx += self.sb_step;
            }
            if msac.cnt() <= -15 {
                return Err(Error::InvalidData("MSAC veri sonu aşıldı"));
            }
            // Sağ kenar tx bağlamı (`decode.c:2739-2747`).
            if let Some(lf) = self.lf.as_mut() {
                let by = self.by;
                let step = self.sb_step;
                let yoff = by & 16;
                let rel_by = by - lf.y_base;
                let dst = if lf.tile_local {
                    rel_by
                } else {
                    tile_col * lf.align_h + by
                };
                self.blocks
                    .left
                    .lpf
                    .y_bayt(yoff, &mut lf.tx_right_y[dst..dst + step]);
                let uvoff = yoff >> self.ss_ver;
                let uvn = step >> self.ss_ver;
                let uvdst = if lf.tile_local {
                    rel_by >> self.ss_ver
                } else {
                    tile_col * (lf.align_h >> self.ss_ver) + (by >> self.ss_ver)
                };
                self.blocks
                    .left
                    .lpf
                    .uv_bayt(uvoff, &mut lf.tx_right_uv[uvdst..uvdst + uvn]);
            }
            // Karo SB satırı bitti (süzgeç verisi dâhil): SB satırı boru hattı ya da tek iş
            // parçacıklı yolun temporal MV kaydı (`TmvsSatir`, dav1d `decode.c:2766`).
            if let Some(kanca) = satir_bitti.as_deref_mut() {
                kanca(&*self, sby);
            }
        }
        // dav1d `decode.c:2784-2792`: karo sonu MSAC izleyen bit + sıfır dolgu denetimi.
        if self.strict_std_compliance
            && row_start_sb < row_end_sb
            && row_end_sb >= usize::from(self.hdr.tiling.row_start_sb[tile_row + 1])
            && !msac.check_trailing_bits()
        {
            return Err(Error::InvalidData(
                "katı kip: karo sonunda MSAC trailing bit veya sıfır dolgusu geçersiz",
            ));
        }
        // Tile sonu: bu tile satırının bittiği alt kenardaki `above.tx_lpf_*`
        // bağlamını bir sonraki tile satırının (`tile_row + 1`) deblocking
        // okuması için bu tile'ın sütun aralığında (`[col_start..col_end)`)
        // `lf.row_lpf_{y,uv}` içine kaydet (`lf_apply_tmpl.c:374-`).
        if let Some(lf) = self
            .lf
            .as_mut()
            .filter(|lf| tile_row + 1 < lf.n_rows && col_start < col_end)
        {
            let src_base = self.above_base;
            let dst_base = if lf.tile_local {
                0
            } else {
                tile_row * self.sb128w
            };
            let sb_x0 = col_start >> 5;
            let sb_x1 = col_end.div_ceil(32).min(self.sb128w);
            for sbx in sb_x0..sb_x1 {
                let lx0 = col_start.saturating_sub(sbx * 32).min(32);
                let lx1 = col_end.saturating_sub(sbx * 32).min(32);
                if lx0 < lx1 {
                    self.blocks.above[src_base + sbx]
                        .lpf
                        .y_bayt(lx0, &mut lf.row_lpf_y[dst_base + sbx][lx0..lx1]);
                }
                let uv_step = 32 >> self.ss_hor;
                let uv_x0 = (col_start >> self.ss_hor)
                    .saturating_sub(sbx * uv_step)
                    .min(32);
                let uv_x1 = ((col_end + self.ss_hor) >> self.ss_hor)
                    .saturating_sub(sbx * uv_step)
                    .min(32);
                if uv_x0 < uv_x1 {
                    self.blocks.above[src_base + sbx]
                        .lpf
                        .uv_bayt(uv_x0, &mut lf.row_lpf_uv[dst_base + sbx][uv_x0..uv_x1]);
                }
            }
        }
        Ok(())
    }

    /// SB başına CDEF indeks bağlamını sıfırlar (`decode.c:2662-2678`).
    ///
    /// sb128'de dizinin dört kadranı da sıfırlanır; sb64'te dav1d işaretçiyi
    /// süper bloğun **kendi yuvasına** kaydırıp `ptr[0] = -1` yapar
    /// (`decode.c:2664-2668`); mutlak yuva [`cdef_idx_slot`]'tur. Okuma
    /// (`decode_b`) ve kare ızgarasına yazma (`CdefState::store_sb`) **aynı**
    /// yuvayı kullanır.
    fn reset_cdef(&mut self) {
        if self.sb128 {
            self.cdef_idx = [-1; 4];
        } else {
            let idx = cdef_idx_slot(self.bx, self.by);
            self.cdef_idx[idx] = -1;
        }
    }

    /// `decode_sb` (`decode.c:2123-2395`).
    fn decode_sb(
        &mut self,
        msac: &mut MsacContext<'_>,
        cdf: &mut CdfContext,
        bl: u8,
        node: NodeId,
    ) -> Result<()> {
        #[cfg(feature = "msac-trace")]
        crate::trace::mark(
            "sb",
            self.bx as i32,
            self.by as i32,
            i32::from(bl),
            i32::from(self.sb128),
        );
        if bl > BL_8X8 {
            return Err(Error::InvalidData("partition ağacı 8x8'in altına indi"));
        }
        let hsz = 16usize >> bl;
        let have_h_split = self.bw > self.bx + hsz;
        let have_v_split = self.bh > self.by + hsz;
        if !have_h_split && !have_v_split {
            if bl >= BL_8X8 {
                return Err(Error::InvalidData("8x8 bölünmesi kare dışında"));
            }
            let child = edge_trees()[usize::from(!self.sb128)].split_node(node, 0);
            return self.decode_sb(msac, cdf, bl + 1, child);
        }
        if have_h_split && have_v_split {
            let bx8 = (self.bx & 31) >> 1;
            let by8 = (self.by & 31) >> 1;
            let ai = self.bx >> 5;
            let part_a = self.blocks.above[self.above_base + ai].partition[bx8];
            let part_l = self.blocks.left.partition[by8];
            let ctx = ((part_a >> (4 - bl)) & 1) + (((part_l >> (4 - bl)) & 1) << 1);
            let row = layout::CDF_m
                + layout::MODE_partition
                + (usize::from(bl) * 4 + usize::from(ctx)) * 16;
            let n = usize::from(t::PARTITION_TYPE_COUNT[usize::from(bl)]);
            #[cfg(feature = "msac-trace")]
            crate::trace::mark(
                "partition",
                self.bx as i32,
                self.by as i32,
                i32::from(bl),
                ctx as i32,
            );
            let bp = msac.decode_symbol_adapt(&mut cdf.cells_mut()[row..], n) as u8;
            // 4:2:2'de dikey bölmeler geçersizdir (dav1d `decode.c:2161-2165`):
            // `PARTITION_V`(2), `PARTITION_V4`(9), `PARTITION_T_LEFT_SPLIT`(6),
            // `PARTITION_T_RIGHT_SPLIT`(7). Daha önce yanlışlıkla `T_TOP_SPLIT`
            // (4) kontrol ediliyordu ve `T_LEFT_SPLIT` (6) atlanıyordu.
            if self.chroma == ChromaFormat::C422 && matches!(bp, 2 | 6 | 7 | 9) {
                return Err(Error::InvalidData("4:2:2 dikey partition"));
            }
            let bs = t::BLOCK_SIZES[usize::from(bl)][usize::from(bp)];
            match bp {
                0 => {
                    self.decode_b(
                        msac,
                        cdf,
                        bl,
                        bs[0],
                        bp,
                        edge_trees()[usize::from(!self.sb128)].o(node),
                    )?;
                }
                1 => {
                    let h = edge_trees()[usize::from(!self.sb128)].h(node, 0);
                    self.decode_b(msac, cdf, bl, bs[0], bp, h)?;
                    self.by += hsz;
                    let h = edge_trees()[usize::from(!self.sb128)].h(node, 1);
                    self.decode_b(msac, cdf, bl, bs[0], bp, h)?;
                    self.by -= hsz;
                }
                2 => {
                    let v = edge_trees()[usize::from(!self.sb128)].v(node, 0);
                    self.decode_b(msac, cdf, bl, bs[0], bp, v)?;
                    self.bx += hsz;
                    let v = edge_trees()[usize::from(!self.sb128)].v(node, 1);
                    self.decode_b(msac, cdf, bl, bs[0], bp, v)?;
                    self.bx -= hsz;
                }
                3 => {
                    if bl == BL_8X8 {
                        let tree = &edge_trees()[usize::from(!self.sb128)];
                        self.decode_b(msac, cdf, bl, BS_4X4, bp, EDGE_ALL_TR_AND_BL)?;
                        // dav1d `src/decode.c:2197-2206`: 8×8 bölmenin dört
                        // 4×4 bloğunda sol-üst 2B filtresi **ilk bloktan
                        // sonra saklanır** ve **dördüncü bloktan önce geri
                        // yüklenir**. Dördüncü blok 4:2:0/4:2:2'de kromayı
                        // taşır; kromanın sol-üst parçası ilk bloğun mv'si ve
                        // filtresiyle üretilir (`src/recon_tmpl.c:1658-1670`).
                        let tl_filter = self.tl_4x4_filter;
                        self.bx += 1;
                        let s = tree.split_tip(node, 0);
                        self.decode_b(msac, cdf, bl, BS_4X4, bp, s)?;
                        self.bx -= 1;
                        self.by += 1;
                        let s = tree.split_tip(node, 1);
                        self.decode_b(msac, cdf, bl, BS_4X4, bp, s)?;
                        self.bx += 1;
                        self.tl_4x4_filter = tl_filter;
                        let s = tree.split_tip(node, 2);
                        self.decode_b(msac, cdf, bl, BS_4X4, bp, s)?;
                        self.bx -= 1;
                        self.by -= 1;
                    } else {
                        let tree = &edge_trees()[usize::from(!self.sb128)];
                        let c0 = tree.split_node(node, 0);
                        let c1 = tree.split_node(node, 1);
                        let c2 = tree.split_node(node, 2);
                        let c3 = tree.split_node(node, 3);
                        self.decode_sb(msac, cdf, bl + 1, c0)?;
                        self.bx += hsz;
                        self.decode_sb(msac, cdf, bl + 1, c1)?;
                        self.bx -= hsz;
                        self.by += hsz;
                        self.decode_sb(msac, cdf, bl + 1, c2)?;
                        self.bx += hsz;
                        self.decode_sb(msac, cdf, bl + 1, c3)?;
                        self.bx -= hsz;
                        self.by -= hsz;
                    }
                }
                4 => {
                    let tree = &edge_trees()[usize::from(!self.sb128)];
                    let (h0, v1) = (tree.h(node, 0), tree.v(node, 1));
                    self.decode_b(msac, cdf, bl, bs[0], bp, EDGE_ALL_TR_AND_BL)?;
                    self.bx += hsz;
                    self.decode_b(msac, cdf, bl, bs[0], bp, v1)?;
                    self.bx -= hsz;
                    self.by += hsz;
                    let h1 = tree.h(node, 1);
                    self.decode_b(msac, cdf, bl, bs[1], bp, h1)?;
                    self.by -= hsz;
                    let _ = h0;
                }
                5 => {
                    let tree = &edge_trees()[usize::from(!self.sb128)];
                    let (h0, v0) = (tree.h(node, 0), tree.v(node, 0));
                    self.decode_b(msac, cdf, bl, bs[0], bp, h0)?;
                    self.by += hsz;
                    self.decode_b(msac, cdf, bl, bs[1], bp, v0)?;
                    self.bx += hsz;
                    self.decode_b(msac, cdf, bl, bs[1], bp, 0)?;
                    self.bx -= hsz;
                    self.by -= hsz;
                }
                6 => {
                    let tree = &edge_trees()[usize::from(!self.sb128)];
                    let h1 = tree.h(node, 1);
                    let v1 = tree.v(node, 1);
                    self.decode_b(msac, cdf, bl, bs[0], bp, EDGE_ALL_TR_AND_BL)?;
                    self.by += hsz;
                    self.decode_b(msac, cdf, bl, bs[0], bp, h1)?;
                    self.by -= hsz;
                    self.bx += hsz;
                    self.decode_b(msac, cdf, bl, bs[1], bp, v1)?;
                    self.bx -= hsz;
                }
                7 => {
                    let tree = &edge_trees()[usize::from(!self.sb128)];
                    let v0 = tree.v(node, 0);
                    let h0 = tree.h(node, 0);
                    self.decode_b(msac, cdf, bl, bs[0], bp, v0)?;
                    self.bx += hsz;
                    self.decode_b(msac, cdf, bl, bs[1], bp, h0)?;
                    self.by += hsz;
                    self.decode_b(msac, cdf, bl, bs[1], bp, 0)?;
                    self.by -= hsz;
                    self.bx -= hsz;
                }
                8 => {
                    let tree = &edge_trees()[usize::from(!self.sb128)];
                    let (h0, h1) = (tree.h(node, 0), tree.h(node, 1));
                    let h4 = tree.h4(node);
                    self.decode_b(msac, cdf, bl, bs[0], bp, h0)?;
                    self.by += hsz >> 1;
                    self.decode_b(msac, cdf, bl, bs[0], bp, h4)?;
                    self.by += hsz >> 1;
                    self.decode_b(msac, cdf, bl, bs[0], bp, EDGE_ALL_LEFT_HAS_BOTTOM)?;
                    self.by += hsz >> 1;
                    if self.by < self.bh {
                        self.decode_b(msac, cdf, bl, bs[0], bp, h1)?;
                    }
                    self.by -= (hsz * 3) >> 1;
                }
                _ => {
                    let tree = &edge_trees()[usize::from(!self.sb128)];
                    let (v0, v1) = (tree.v(node, 0), tree.v(node, 1));
                    let v4 = tree.v4(node);
                    self.decode_b(msac, cdf, bl, bs[0], bp, v0)?;
                    self.bx += hsz >> 1;
                    self.decode_b(msac, cdf, bl, bs[0], bp, v4)?;
                    self.bx += hsz >> 1;
                    self.decode_b(msac, cdf, bl, bs[0], bp, EDGE_ALL_TOP_HAS_RIGHT)?;
                    self.bx += hsz >> 1;
                    if self.bx < self.bw {
                        self.decode_b(msac, cdf, bl, bs[0], bp, v1)?;
                    }
                    self.bx -= (hsz * 3) >> 1;
                }
            }
            // partition bağlamı (split hariç; 8x8'de split de yazılır)
            if bp != 3 || bl == BL_8X8 {
                let al = t::AL_PART_CTX[0][usize::from(bl)][usize::from(bp)];
                let al_left = t::AL_PART_CTX[1][usize::from(bl)][usize::from(bp)];
                let bx8 = (self.bx & 31) >> 1;
                let by8 = (self.by & 31) >> 1;
                let ai = self.bx >> 5;
                let l2 = 4 - usize::from(bl);
                fill_pow2(
                    &mut self.blocks.above[self.above_base + ai].partition,
                    bx8,
                    l2,
                    al,
                );
                fill_pow2(&mut self.blocks.left.partition, by8, l2, al_left);
            }
            return Ok(());
        }
        if have_h_split {
            let bx8 = (self.bx & 31) >> 1;
            let by8 = (self.by & 31) >> 1;
            let ai = self.bx >> 5;
            let part_a = self.blocks.above[self.above_base + ai].partition[bx8];
            let part_l = self.blocks.left.partition[by8];
            let ctx = ((part_a >> (4 - bl)) & 1) + (((part_l >> (4 - bl)) & 1) << 1);
            let row = layout::CDF_m
                + layout::MODE_partition
                + (usize::from(bl) * 4 + usize::from(ctx)) * 16;
            let f = gather_top_partition_prob(&cdf.cells()[row..], bl);
            #[cfg(feature = "msac-trace")]
            crate::trace::mark(
                "partition_split_h",
                self.bx as i32,
                self.by as i32,
                i32::from(bl),
                ctx as i32,
            );
            let is_split = msac.decode_bool(f) != 0;
            if is_split {
                let tree = &edge_trees()[usize::from(!self.sb128)];
                let c0 = tree.split_node(node, 0);
                let c1 = tree.split_node(node, 1);
                self.decode_sb(msac, cdf, bl + 1, c0)?;
                self.bx += hsz;
                self.decode_sb(msac, cdf, bl + 1, c1)?;
                self.bx -= hsz;
            } else {
                let bs = t::BLOCK_SIZES[usize::from(bl)][1][0];
                let h0 = edge_trees()[usize::from(!self.sb128)].h(node, 0);
                self.decode_b(msac, cdf, bl, bs, 1, h0)?;
            }
            let bp = if is_split { 3u8 } else { 1 };
            if bp != 3 || bl == BL_8X8 {
                let al = t::AL_PART_CTX[0][usize::from(bl)][usize::from(bp)];
                let al_left = t::AL_PART_CTX[1][usize::from(bl)][usize::from(bp)];
                let bx8 = (self.bx & 31) >> 1;
                let by8 = (self.by & 31) >> 1;
                let ai = self.bx >> 5;
                let l2 = 4 - usize::from(bl);
                fill_pow2(
                    &mut self.blocks.above[self.above_base + ai].partition,
                    bx8,
                    l2,
                    al,
                );
                fill_pow2(&mut self.blocks.left.partition, by8, l2, al_left);
            }
            return Ok(());
        }
        // Yalnız dikey bölme var.
        let bx8 = (self.bx & 31) >> 1;
        let by8 = (self.by & 31) >> 1;
        let ai = self.bx >> 5;
        let part_a = self.blocks.above[self.above_base + ai].partition[bx8];
        let part_l = self.blocks.left.partition[by8];
        let ctx = ((part_a >> (4 - bl)) & 1) + (((part_l >> (4 - bl)) & 1) << 1);
        let row =
            layout::CDF_m + layout::MODE_partition + (usize::from(bl) * 4 + usize::from(ctx)) * 16;
        let f = gather_left_partition_prob(&cdf.cells()[row..], bl);
        #[cfg(feature = "msac-trace")]
        crate::trace::mark(
            "partition_split_v",
            self.bx as i32,
            self.by as i32,
            i32::from(bl),
            ctx as i32,
        );
        let is_split = msac.decode_bool(f) != 0;
        if is_split {
            let tree = &edge_trees()[usize::from(!self.sb128)];
            let c0 = tree.split_node(node, 0);
            let c2 = tree.split_node(node, 2);
            self.decode_sb(msac, cdf, bl + 1, c0)?;
            self.by += hsz;
            self.decode_sb(msac, cdf, bl + 1, c2)?;
            self.by -= hsz;
        } else {
            if self.chroma == ChromaFormat::C422 {
                return Err(Error::InvalidData("4:2:2 dikey partition"));
            }
            let bs = t::BLOCK_SIZES[usize::from(bl)][2][0];
            let v0 = edge_trees()[usize::from(!self.sb128)].v(node, 0);
            self.decode_b(msac, cdf, bl, bs, 2, v0)?;
        }
        let bp = if is_split { 3u8 } else { 2 };
        if bp != 3 || bl == BL_8X8 {
            let al = t::AL_PART_CTX[0][usize::from(bl)][usize::from(bp)];
            let al_left = t::AL_PART_CTX[1][usize::from(bl)][usize::from(bp)];
            let bx8 = (self.bx & 31) >> 1;
            let by8 = (self.by & 31) >> 1;
            let ai = self.bx >> 5;
            let l2 = 4 - usize::from(bl);
            fill_pow2(
                &mut self.blocks.above[self.above_base + ai].partition,
                bx8,
                l2,
                al,
            );
            fill_pow2(&mut self.blocks.left.partition, by8, l2, al_left);
        }
        Ok(())
    }
}

/// `gather_top_partition_prob` (`env.h:120-132`).
fn gather_top_partition_prob(cdf: &[u16], bl: u8) -> u32 {
    let mut out = u32::from(cdf[1]).wrapping_sub(u32::from(cdf[4]));
    out = out.wrapping_add(u32::from(cdf[5]));
    if bl != BL_128X128 {
        out = out.wrapping_add(u32::from(cdf[8]).wrapping_sub(u32::from(cdf[7])));
    }
    out
}

/// `gather_left_partition_prob` (`env.h:104-117`).
fn gather_left_partition_prob(cdf: &[u16], bl: u8) -> u32 {
    let mut out = u32::from(cdf[0]).wrapping_sub(u32::from(cdf[1]));
    out = out.wrapping_add(u32::from(cdf[2]).wrapping_sub(u32::from(cdf[6])));
    if bl != BL_128X128 {
        out = out.wrapping_add(u32::from(cdf[7]).wrapping_sub(u32::from(cdf[8])));
    }
    out
}

impl<'a> Dec<'a> {
    /// Blok izi (AV1OXIDE_TRACE; varsayılan kapalı): intra blok özeti.
    #[cold]
    #[inline(never)]
    fn iz_blok_intra(&self, bs: u8, b: &Av1Block, cnt: i32) {
        crate::trace_eprintln!(
            "B bx={} by={} bs={} skip={} seg={} y={} uv={} tx={} cnt={} intra={} mv={} maxytx={} split={:x}/{:x}",
            self.bx,
            self.by,
            bs,
            b.skip,
            b.seg_id,
            b.y_mode,
            b.uv_mode,
            b.tx,
            cnt,
            u8::from(b.intra),
            ((b.mv[0].y as i32) << 16) | (b.mv[0].x as u16 as i32),
            b.max_ytx,
            b.tx_split[0],
            b.tx_split[1]
        );
    }

    /// Blok izi (AV1OXIDE_TRACE; varsayılan kapalı): kare, blok konumu, araç seçimleri.
    #[cold]
    #[inline(never)]
    fn iz_blok_son(&self, blk_bx: usize, blk_by: usize, bs: u8, b: &Av1Block) {
        crate::trace_eprintln!(
            "K {} {} {} {} {} {} {} {} {} {} {} {} {} {} {}",
            self.frame_no,
            blk_bx,
            blk_by,
            bs,
            u8::from(b.intra),
            b.comp_type,
            b.interintra_type,
            b.motion_mode,
            b.filter2d,
            b.ref0,
            b.ref1,
            b.mv[0].x,
            b.mv[0].y,
            u8::from(b.skip_mode),
            u8::from(b.skip)
        );
    }

    /// Ölçekli referans sayaçları (tanılama).
    #[cold]
    #[inline(never)]
    fn olcekli_ref_say(&mut self, ref0: i8, ref1: i8, is_comp: bool) {
        self.tools.scaled_ref += 1;
        // Superres'li (büyütülmüş) referanstan ölçekli MC (tanılama).
        let sr_ref = |r: i8| {
            usize::try_from(r)
                .ok()
                .and_then(|i| self.refs.get(usize::from(self.hdr.refidx[i] as u8)))
                .and_then(|r| r.as_ref())
                .is_some_and(|r| r.hdr.width[0] != r.hdr.width[1])
        };
        if sr_ref(ref0) || (is_comp && sr_ref(ref1)) {
            self.tools.sr_ref_scaled += 1;
        }
    }

    /// `decode_b` intra yolu (`decode.c:683-1260`, `else` inter dalları hariç).
    #[allow(clippy::too_many_lines)]
    fn decode_b(
        &mut self,
        msac: &mut MsacContext<'_>,
        cdf: &mut CdfContext,
        _bl: u8,
        bs: u8,
        _bp: u8,
        edge_flags: u8,
    ) -> Result<()> {
        #[cfg(feature = "msac-trace")]
        crate::trace::mark(
            "blok",
            self.bx as i32,
            self.by as i32,
            i32::from(bs),
            i32::from(_bl),
        );
        let blk_bx = self.bx;
        let blk_by = self.by;
        let b_dim = &t::BLOCK_DIMENSIONS[usize::from(bs)];
        let bw4 = usize::from(b_dim[0]);
        let bh4 = usize::from(b_dim[1]);
        let bx4 = self.bx & 31;
        let by4 = self.by & 31;
        let ai = self.bx >> 5;
        let w4 = bw4.min(self.bw - self.bx);
        let h4 = bh4.min(self.bh - self.by);
        let ss_hor = self.ss_hor;
        let ss_ver = self.ss_ver;
        let cbx4 = bx4 >> ss_hor;
        let cby4 = by4 >> ss_ver;
        let cbw4 = (bw4 + ss_hor) >> ss_hor;
        let cbh4 = (bh4 + ss_ver) >> ss_ver;
        let has_chroma = self.has_chroma
            && (bw4 > ss_hor || self.bx & 1 != 0)
            && (bh4 > ss_ver || self.by & 1 != 0);
        let have_left = self.bx > self.col_start;
        let have_top = self.by > self.row_start;

        let is_inter_frame = matches!(self.hdr.frame_type, FrameType::Inter | FrameType::Switch);
        let mut b = Av1Block::default();
        let mut seg: Option<SegmentationData> = None;
        let mut seg_pred = 0u8;

        // --- segment_id (preskip) -----------------------------------------
        if self.hdr.segmentation.enabled {
            if !self.hdr.segmentation.update_map {
                b.seg_id = if self.prev_segmap.is_some() {
                    self.prev_frame_segid(self.by, self.bx, w4, h4)
                } else {
                    0
                };
                seg = Some(self.hdr.segmentation.seg_data.d[usize::from(b.seg_id)]);
            } else if self.hdr.segmentation.seg_data.preskip {
                if self.hdr.segmentation.temporal
                    && self.pal_bool(
                        msac,
                        cdf,
                        layout::MODE_seg_pred,
                        self.seg_pred_ctx(bx4, by4),
                    )
                {
                    seg_pred = 1;
                    b.seg_id = if self.prev_segmap.is_some() {
                        self.prev_frame_segid(self.by, self.bx, w4, h4)
                    } else {
                        0
                    };
                } else {
                    let (pred, ctx) = get_cur_frame_segid(
                        &self.segmap,
                        self.segmap_stride,
                        self.by - self.segmap_y_base,
                        self.bx - self.segmap_x_base,
                        have_top,
                        have_left,
                    );
                    let diff = msac.decode_symbol_adapt(
                        &mut cdf.cells_mut()
                            [layout::CDF_m + layout::MODE_seg_id + usize::from(ctx) * 8..],
                        7,
                    ) as i32;
                    b.seg_id = segid_from_diff(
                        diff,
                        pred,
                        self.hdr.segmentation.seg_data.last_active_segid,
                    );
                }
                // dav1d `decode.c:869-871`: preskip yolunda da `seg` işaretçisi
                // seçilen segmente bağlanır. Bu olmadan aşağıdaki `seg->skip`
                // denetimi kaçar ve segment "skip" özelliği taşıdığında
                // dav1d'nin **okumadığı** skip sembolü okunur (sözdizimi kayar).
                seg = Some(self.hdr.segmentation.seg_data.d[usize::from(b.seg_id)]);
            }
        } else {
            b.seg_id = 0;
        }

        // --- skip_mode -----------------------------------------------------
        let seg_allows = seg.is_none_or(|s| !(s.globalmv || s.reference != -1 || s.skip));
        let mut skip_mode = false;
        if seg_allows && self.hdr.skip_mode_enabled && bw4.min(bh4) > 1 {
            let ctx = usize::from(self.blocks.above[self.above_base + ai].skip_mode[bx4])
                + usize::from(self.blocks.left.skip_mode[by4]);
            let row = layout::CDF_m + layout::MODE_skip_mode + ctx * 2;
            skip_mode = msac.decode_bool_adapt(&mut cdf.cells_mut()[row..]) != 0;
        }
        b.skip_mode = skip_mode;

        // --- skip ----------------------------------------------------------
        // dav1d `decode.c:907-916`: `skip_mode` ise `skip` **okunmaz**, 1'dir.
        if b.skip_mode || seg.is_some_and(|s| s.skip) {
            b.skip = true;
        } else {
            let sctx = usize::from(self.blocks.above[self.above_base + ai].skip[bx4])
                + usize::from(self.blocks.left.skip[by4]);
            let row = layout::CDF_m + layout::MODE_skip + sctx * 2;
            b.skip = msac.decode_bool_adapt(&mut cdf.cells_mut()[row..]) != 0;
        }

        // --- segment_id (postskip) -----------------------------------------
        if self.hdr.segmentation.enabled
            && self.hdr.segmentation.update_map
            && !self.hdr.segmentation.seg_data.preskip
        {
            let mut temporal_pred = false;
            if !b.skip && self.hdr.segmentation.temporal {
                let ctx = usize::from(self.blocks.above[self.above_base + ai].seg_pred[bx4])
                    + usize::from(self.blocks.left.seg_pred[by4]);
                let row = layout::CDF_m + layout::MODE_seg_pred + ctx * 2;
                temporal_pred = msac.decode_bool_adapt(&mut cdf.cells_mut()[row..]) != 0;
            }
            if temporal_pred {
                seg_pred = 1;
                b.seg_id = if self.prev_segmap.is_some() {
                    self.prev_frame_segid(self.by, self.bx, w4, h4)
                } else {
                    0
                };
            } else {
                let (pred, ctx) = get_cur_frame_segid(
                    &self.segmap,
                    self.segmap_stride,
                    self.by - self.segmap_y_base,
                    self.bx - self.segmap_x_base,
                    have_top,
                    have_left,
                );
                if b.skip {
                    b.seg_id = pred as u8;
                } else {
                    let diff = msac.decode_symbol_adapt(
                        &mut cdf.cells_mut()
                            [layout::CDF_m + layout::MODE_seg_id + usize::from(ctx) * 8..],
                        7,
                    ) as i32;
                    b.seg_id = segid_from_diff(
                        diff,
                        pred,
                        self.hdr.segmentation.seg_data.last_active_segid,
                    );
                }
            }
            if b.seg_id >= 8 {
                b.seg_id = 0;
            }
        }

        // --- cdef index ----------------------------------------------------
        if !b.skip {
            // dav1d `decode.c:948-963`: sb128'de `idx = ((bx & 16) >> 4) +
            // ((by & 16) >> 3)`, sb64'te `cur_sb_cdef_idx_ptr` bu yuvaya
            // kaydırılmıştır ve `ptr[0]` okunur — mutlak yuva ikisinde de
            // aynıdır ([`cdef_idx_slot`]). sb64'te `idx = 0` kullanmak
            // ikinci ve alt sıradaki 64×64'lerde önceki süper bloğun değerini
            // okumak (bitleri hiç okumamak) demekti.
            let idx = cdef_idx_slot(self.bx, self.by);
            if self.cdef_idx[idx] == -1 {
                let v = msac.decode_bools(u32::from(self.hdr.cdef.n_bits)) as i32;
                self.cdef_idx[idx] = v;
                if bw4 > 16 {
                    self.cdef_idx[idx + 1] = v;
                }
                if bh4 > 16 {
                    self.cdef_idx[idx + 2] = v;
                }
                if bw4 == 32 && bh4 == 32 {
                    self.cdef_idx[idx + 3] = v;
                }
            }
            // dav1d `decode.c:1952-1961`: `noskip_mask` — `!b->skip` olan
            // bloğun kapsadığı bütün 8x8'ler işaretlenir. Konum **kare
            // mutlak**tır (`bx4/by4` SB-göreli maske için 31'e maskelenir).
            self.cdef_state.mark_noskip(self.bx, self.by, w4, h4);
        }

        // --- delta q / delta lf -------------------------------------------
        let sb_mask = 31u32 >> u32::from(!self.sb128);
        if (self.bx as u32 | self.by as u32) & sb_mask == 0 {
            let prev_qidx = self.last_qidx;
            let sb_bs = if self.sb128 { 0 } else { 3 };
            let have_delta_q = self.hdr.delta.q_present && (bs != sb_bs || !b.skip);
            let prev_delta_lf = self.last_delta_lf;
            if have_delta_q {
                let mut delta_q = msac.decode_symbol_adapt(
                    &mut cdf.cells_mut()[layout::CDF_m + layout::MODE_delta_q..],
                    3,
                ) as i32;
                if delta_q == 3 {
                    let n_bits = 1 + msac.decode_bools(3) as i32;
                    delta_q = msac.decode_bools(n_bits as u32) as i32 + 1 + (1 << n_bits);
                }
                if delta_q != 0 {
                    if msac.decode_bool_equi() != 0 {
                        delta_q = -delta_q;
                    }
                    delta_q *= 1 << self.hdr.delta.q_res_log2;
                }
                self.last_qidx = (self.last_qidx + delta_q).clamp(1, 255);
                if self.hdr.delta.lf_present {
                    let n_lfs = if self.hdr.delta.lf_multi {
                        if self.has_chroma { 4 } else { 2 }
                    } else {
                        1
                    };
                    for i in 0..n_lfs {
                        let row = layout::CDF_m
                            + layout::MODE_delta_lf
                            + (i + usize::from(self.hdr.delta.lf_multi)) * 4;
                        let mut delta_lf =
                            msac.decode_symbol_adapt(&mut cdf.cells_mut()[row..], 3) as i32;
                        if delta_lf == 3 {
                            let n_bits = 1 + msac.decode_bools(3) as i32;
                            delta_lf = msac.decode_bools(n_bits as u32) as i32 + 1 + (1 << n_bits);
                        }
                        if delta_lf != 0 {
                            if msac.decode_bool_equi() != 0 {
                                delta_lf = -delta_lf;
                            }
                            delta_lf *= 1 << self.hdr.delta.lf_res_log2;
                        }
                        self.last_delta_lf[i] =
                            (i32::from(self.last_delta_lf[i]) + delta_lf).clamp(-63, 63) as i8;
                    }
                }
            }
            if self.last_qidx == i32::from(self.hdr.quant.yac) {
                self.dq_koy(self.frame_dq);
            } else if self.last_qidx != prev_qidx {
                let mut dq = self.dq;
                init_quant_tables(
                    self.hdr,
                    self.last_qidx,
                    &mut dq,
                    match self.bd {
                        BitDepth::Eight => 0,
                        BitDepth::Ten => 1,
                        BitDepth::Twelve => 2,
                    },
                );
                self.dq_koy(dq);
            }
            let _ = prev_delta_lf;
            if self.last_qidx != prev_qidx {
                self.tools.delta_q += 1;
            }
            if self.last_delta_lf != prev_delta_lf {
                self.tools.delta_lf += 1;
            }
            // `decode.c:1021-1030`: delta LF sıfırsa kare tablosu, değilse
            // süper blok tablosu.
            if self.last_delta_lf == [0; 4] {
                self.lflvl = self.frame_lflvl;
            } else if self.last_delta_lf != prev_delta_lf {
                self.lflvl =
                    crate::decode::loopfilter::calc_lf_values(self.hdr, self.last_delta_lf);
                if dsp_trace().lf_dlf {
                    crate::trace_eprintln!(
                        "DLF frame={} bx={} by={} d={:?} v={:?}",
                        self.frame_no,
                        self.bx,
                        self.by,
                        self.last_delta_lf,
                        [
                            self.lflvl[0][0][0][0],
                            self.lflvl[0][1][0][0],
                            self.lflvl[0][2][0][0],
                            self.lflvl[0][3][0][0]
                        ]
                    );
                }
            }
        }

        // --- intra / intrabc / inter bayrağı ------------------------------
        // dav1d `decode.c:1028-1052`: inter/switch karelerde segment referans
        // özelliği `b->intra`'yı zorlar; aksi hâlde `m.intra` CDF'si okunur.
        // Anahtar/intra karelerde `allow_intrabc` ise `m.intrabc` okunur.
        if is_inter_frame {
            // dav1d `decode.c:1028-1030`: `skip_mode` ise intra bayrağı
            // **okunmaz**, `b->intra = 0`.
            if b.skip_mode {
                b.intra = false;
            } else if seg.is_some_and(|s| s.reference >= 0 || s.globalmv) {
                b.intra = seg.is_some_and(|s| s.reference == 0);
            } else {
                let ictx = self.get_intra_ctx(bx4, by4, have_top, have_left);
                let row = layout::CDF_m + layout::MODE_intra + ictx * 2;
                b.intra = msac.decode_bool_adapt(&mut cdf.cells_mut()[row..]) == 0;
            }
            if b.intra {
                b.ref0 = -1;
            }
        } else if self.hdr.allow_intrabc {
            let row = layout::CDF_m + layout::MODE_intrabc;
            b.intra = msac.decode_bool_adapt(&mut cdf.cells_mut()[row..]) == 0;
        } else {
            b.intra = true;
        }
        if b.intra {
            // --- y mode --------------------------------------------------------
            let ymode_off = if is_inter_frame {
                // dav1d `decode.c:1055-1058`: inter karelerde `m.y_mode[sz]`.
                layout::CDF_m
                    + layout::MODE_y_mode
                    + usize::from(t::YMODE_SIZE_CONTEXT[usize::from(bs)]) * 16
            } else {
                let ymode_a = t::INTRA_MODE_CONTEXT
                    [usize::from(self.blocks.above[self.above_base + ai].mode[bx4])];
                let ymode_l = t::INTRA_MODE_CONTEXT[usize::from(self.blocks.left.mode[by4])];
                layout::CDF_kfym + (usize::from(ymode_a) * 5 + usize::from(ymode_l)) * 16
            };
            b.y_mode = msac.decode_symbol_adapt(&mut cdf.cells_mut()[ymode_off..], 12) as u8;
            // Yerelde tutulup bir kez yazılır: varsayılan değerin örtüşen iki 16 baytlık
            // sıfırlaması `b.y_angle`'ı böler, yazılmadan okunursa saklama iletilemez.
            let mut y_angle = 0i32;

            if b_dim[2] + b_dim[3] >= 2 && (VERT_PRED..=VERT_LEFT_PRED).contains(&b.y_mode) {
                let row = layout::CDF_m
                    + layout::MODE_angle_delta
                    + usize::from(b.y_mode - VERT_PRED) * 8;
                let angle = msac.decode_symbol_adapt(&mut cdf.cells_mut()[row..], 6) as i32;
                y_angle = angle - 3;
            }

            if has_chroma {
                let lossless_seg = self.hdr.segmentation.lossless[usize::from(b.seg_id)];
                let cfl_allowed = if lossless_seg {
                    cbw4 == 1 && cbh4 == 1
                } else {
                    CFL_ALLOWED_MASK & (1u32 << bs) != 0
                };
                let row = layout::CDF_m
                    + layout::MODE_uv_mode
                    + (usize::from(cfl_allowed) * 13 + usize::from(b.y_mode)) * 16;
                let n = 13 - usize::from(!cfl_allowed);
                b.uv_mode = msac.decode_symbol_adapt(&mut cdf.cells_mut()[row..], n) as u8;
                b.uv_angle = 0;
                if b.uv_mode == CFL_PRED {
                    let sign = msac.decode_symbol_adapt(
                        &mut cdf.cells_mut()[layout::CDF_m + layout::MODE_cfl_sign..],
                        7,
                    ) as i32
                        + 1;
                    let sign_u = (sign * 0x56) >> 8;
                    let sign_v = sign - sign_u * 3;
                    if sign_u != 0 {
                        let ctx = usize::from(sign_u == 2) * 3 + sign_v as usize;
                        let idx = msac.decode_symbol_adapt(
                            &mut cdf.cells_mut()
                                [layout::CDF_m + layout::MODE_cfl_alpha + ctx * 16..],
                            15,
                        ) as i32
                            + 1;
                        b.cfl_alpha[0] = if sign_u == 1 { -idx } else { idx };
                    }
                    if sign_v != 0 {
                        let ctx = usize::from(sign_v == 2) * 3 + sign_u as usize;
                        let idx = msac.decode_symbol_adapt(
                            &mut cdf.cells_mut()
                                [layout::CDF_m + layout::MODE_cfl_alpha + ctx * 16..],
                            15,
                        ) as i32
                            + 1;
                        b.cfl_alpha[1] = if sign_v == 1 { -idx } else { idx };
                    }
                } else if b_dim[2] + b_dim[3] >= 2
                    && (VERT_PRED..=VERT_LEFT_PRED).contains(&b.uv_mode)
                {
                    let row = layout::CDF_m
                        + layout::MODE_angle_delta
                        + usize::from(b.uv_mode - VERT_PRED) * 8;
                    let angle = msac.decode_symbol_adapt(&mut cdf.cells_mut()[row..], 6) as i32;
                    b.uv_angle = angle - 3;
                }
            }

            // --- palette / filter intra ---------------------------------------
            b.pal_sz = [0, 0];
            if self.hdr.allow_screen_content_tools && bw4.max(bh4) <= 16 && bw4 + bh4 >= 4 {
                let sz_ctx = usize::from(b_dim[2] + b_dim[3] - 2);
                if b.y_mode == DC_PRED {
                    let pal_ctx =
                        usize::from(self.blocks.above[self.above_base + ai].pal_sz[bx4] > 0)
                            + usize::from(self.blocks.left.pal_sz[by4] > 0);
                    let row = layout::CDF_m + layout::MODE_pal_y + (sz_ctx * 3 + pal_ctx) * 2;
                    if msac.decode_bool_adapt(&mut cdf.cells_mut()[row..]) != 0 {
                        self.read_pal_plane(msac, cdf, 0, sz_ctx, bx4, by4, &mut b)?;
                    }
                }
                if has_chroma && b.uv_mode == DC_PRED {
                    let pal_ctx = usize::from(b.pal_sz[0] > 0);
                    let row = layout::CDF_m + layout::MODE_pal_uv + pal_ctx * 2;
                    if msac.decode_bool_adapt(&mut cdf.cells_mut()[row..]) != 0 {
                        self.read_pal_uv(msac, cdf, sz_ctx, bx4, by4, &mut b)?;
                    }
                }
            }

            if b.y_mode == DC_PRED
                && b.pal_sz[0] == 0
                && b_dim[2].max(b_dim[3]) <= 3
                && self.seq.filter_intra
            {
                let row = layout::CDF_m + layout::MODE_use_filter_intra + usize::from(bs) * 2;
                if msac.decode_bool_adapt(&mut cdf.cells_mut()[row..]) != 0 {
                    b.y_mode = FILTER_PRED;
                    y_angle = msac.decode_symbol_adapt(
                        &mut cdf.cells_mut()[layout::CDF_m + layout::MODE_filter_intra..],
                        4,
                    ) as i32;
                }
            }
            b.y_angle = y_angle;

            if dsp_trace().blk_trace {
                self.iz_blok_intra(bs, &b, msac.cnt());
            }
            if b.pal_sz[0] != 0 {
                self.read_pal_indices(msac, cdf, b.pal_sz[0] as usize, 0, w4, h4, bw4, bh4)?;
            }
            if has_chroma && b.pal_sz[1] != 0 {
                let cw4 = (w4 + ss_hor) >> ss_hor;
                let ch4 = (h4 + ss_ver) >> ss_ver;
                self.read_pal_indices(msac, cdf, b.pal_sz[1] as usize, 1, cw4, ch4, cbw4, cbh4)?;
            }

            // --- tx size -------------------------------------------------------
            if self.hdr.segmentation.lossless[usize::from(b.seg_id)] {
                b.tx = TX_4X4;
                b.uvtx = TX_4X4;
            } else {
                b.tx = t::MAX_TXFM_SIZE_FOR_BS[usize::from(bs)][0];
                b.uvtx = t::MAX_TXFM_SIZE_FOR_BS[usize::from(bs)][match self.chroma {
                    ChromaFormat::C420 => 1,
                    ChromaFormat::C422 => 2,
                    _ => 3,
                }];
                let mut t_dim = t::TXFM_DIMENSIONS[usize::from(b.tx)];
                if self.hdr.txfm_mode == TxfmMode::Switchable && t_dim[5] > 0 {
                    let tctx = usize::from(self.blocks.left.tx_intra[by4] >= t_dim[3] as i8)
                        + usize::from(
                            self.blocks.above[self.above_base + ai].tx_intra[bx4] >= t_dim[2] as i8,
                        );
                    let row = layout::CDF_m
                        + layout::MODE_txsz
                        + (usize::from(t_dim[5] - 1) * 3 + tctx) * 4;
                    let mut depth = msac.decode_symbol_adapt(
                        &mut cdf.cells_mut()[row..],
                        usize::from(t_dim[5].min(2)),
                    );
                    while depth > 0 {
                        depth -= 1;
                        b.tx = t_dim[6];
                        t_dim = t::TXFM_DIMENSIONS[usize::from(b.tx)];
                    }
                }
            }

            // --- yeniden yapılandırma -----------------------------------------
            if self.pass == 1 {
                self.p1_kayit(iki_gecis::KIND_INTRA, bs, edge_flags, &b)?;
                self.intra_katsayi_p1(msac, cdf, bs, &b)?;
            } else {
                self.recon_b_intra(msac, cdf, bs, edge_flags, &b)?;
            }
            // dav1d `decode.c:1268-1270`: inter/switch karelerde ve intrabc'e
            // izin verilen karelerde intra bloklar da refmvs ızgarasına
            // `splat_intraref` ile yazılır.
            if self.hdr.allow_intrabc || is_inter_frame {
                self.refmvs.splat_intra(self.bx, self.by, bw4, bh4, bs);
            }
            self.create_lf_mask(bs, &b, true);
        } else if is_inter_frame {
            // --- tek referanslı inter blok (dav1d `decode.c:1390-1880`) ----
            self.decode_inter_block(msac, cdf, bs, edge_flags, &mut b, seg, seg_pred)?;
        } else {
            // --- intrabc (dav1d `decode.c:1271-1390`) ----------------------
            self.decode_intrabc(msac, cdf, bs, edge_flags, &mut b)?;
        }

        // --- araç kapsamı sayaçları (tanılama; davranışı değiştirmez) -------
        self.tools.blocks += 1;
        if b.intra {
            // Palet / CFL / filtre / yön kipleri yalnız intra bloklarda ayarlanır
            // (inter ve intrabc bloklarda varsayılan DC_PRED, palet 0'dır).
            if b.pal_sz[0] != 0 {
                self.tools.palette_y += 1;
            }
            if b.pal_sz[1] != 0 {
                self.tools.palette_uv += 1;
            }
            if has_chroma && b.uv_mode == CFL_PRED {
                self.tools.cfl += 1;
            }
            if b.y_mode == FILTER_PRED {
                self.tools.filter_intra += 1;
            }
            if (VERT_PRED..=VERT_LEFT_PRED).contains(&b.y_mode) {
                self.tools.directional += 1;
                if b.y_angle != 0 {
                    self.tools.angle_delta += 1;
                }
            }
            if b.tx != t::MAX_TXFM_SIZE_FOR_BS[usize::from(bs)][0] {
                self.tools.tx_split += 1;
            }
        } else if !is_inter_frame {
            self.tools.intrabc += 1;
        }
        if self.hdr.segmentation.lossless[usize::from(b.seg_id)] {
            self.tools.lossless_wht += 1;
        }
        if self.hdr.quant.qm {
            self.tools.qmatrix += 1;
        }
        if b.seg_id != 0 {
            self.tools.seg_block += 1;
        }

        // --- bağlam güncellemesi ------------------------------------------
        let t_dim = t::TXFM_DIMENSIONS[usize::from(b.tx)];
        let y_mode_nofilt = if b.y_mode == FILTER_PRED {
            DC_PRED
        } else {
            b.y_mode
        };
        let uv_mode = b.uv_mode;
        let pal_sz0 = b.pal_sz[0];
        let pal_sz1 = b.pal_sz[1];
        if b.intra {
            let above_idx = self.above_base + ai;
            let uv_pal_sz = if has_chroma { pal_sz1 } else { 0 };
            fill_intra_side_ctx(
                &mut self.blocks.above[above_idx],
                &mut self.blocks.above_pal_uv_sz[above_idx],
                bx4,
                b_dim[2],
                t_dim[2] as i8,
                y_mode_nofilt,
                pal_sz0,
                seg_pred,
                u8::from(b.skip),
                uv_pal_sz,
                is_inter_frame,
            );
            fill_intra_side_ctx(
                &mut self.blocks.left,
                &mut self.blocks.left_pal_uv_sz,
                by4,
                b_dim[3],
                t_dim[3] as i8,
                y_mode_nofilt,
                pal_sz0,
                seg_pred,
                u8::from(b.skip),
                uv_pal_sz,
                is_inter_frame,
            );
            if pal_sz0 != 0 {
                for x in 0..bw4 {
                    self.blocks.above_pal[above_idx][bx4 + x] = self.pal;
                }
                for y in 0..bh4 {
                    self.blocks.left_pal[by4 + y] = self.pal;
                }
            }
            if has_chroma {
                fill_small(
                    &mut self.blocks.above[above_idx].uvmode,
                    cbx4,
                    cbw4,
                    uv_mode,
                );
                fill_small(&mut self.blocks.left.uvmode, cby4, cbh4, uv_mode);
                if pal_sz1 != 0 {
                    for pl in 1..3 {
                        for x in 0..bw4 {
                            self.blocks.above_pal[above_idx][bx4 + x][pl] = self.pal[pl];
                        }
                        for y in 0..bh4 {
                            self.blocks.left_pal[by4 + y][pl] = self.pal[pl];
                        }
                    }
                }
            }
        } else if !is_inter_frame {
            // dav1d `decode.c:1366-1389`: intrabc bağlam güncellemesi.
            // `tx` **yazılmaz** (`read_vartx_tree` yazdı); `tx_intra` blok
            // boyutunun log2'sidir; mod DC_PRED, palet 0, intra 0.
            //
            // Yalnız **gerçek intrabc** blokları içindir (`!is_inter_frame`):
            // inter karelerin inter blokları bağlamı `decode_inter_block`
            // içinde dav1d `decode.c:1909-1926` ile **zaten** günceller. Bu
            // dalın onlar için de çalışması `skip_mode`/`tx_intra`/`mode`/
            // `pal_sz`/`seg_pred` alanlarını sıfırlıyordu (T39: test2136
            // kare 2'de skip_mode CDF bağlamı 1 yerine 0 → MSAC kayması).
            let above_idx = self.above_base + ai;
            for i in 0..2 {
                let (off, count, val) = if i == 0 {
                    (bx4, 1usize << b_dim[2], b_dim[2])
                } else {
                    (by4, 1usize << b_dim[3], b_dim[3])
                };
                let ctx = if i == 0 {
                    &mut self.blocks.above[above_idx]
                } else {
                    &mut self.blocks.left
                };
                fill_small(&mut ctx.tx_intra, off, count, val as i8);
                fill_small(&mut ctx.mode, off, count, DC_PRED);
                fill_small(&mut ctx.pal_sz, off, count, 0);
                fill_small(&mut ctx.seg_pred, off, count, seg_pred);
                fill_small(&mut ctx.skip_mode, off, count, 0);
                fill_small(&mut ctx.intra, off, count, 0);
                fill_small(&mut ctx.skip, off, count, u8::from(b.skip));
                if i == 0 {
                    fill_small(&mut self.blocks.above_pal_uv_sz[above_idx], off, count, 0);
                } else {
                    fill_small(&mut self.blocks.left_pal_uv_sz, off, count, 0);
                }
            }
            if has_chroma {
                fill_small(
                    &mut self.blocks.above[above_idx].uvmode,
                    cbx4,
                    cbw4,
                    DC_PRED,
                );
                fill_small(&mut self.blocks.left.uvmode, cby4, cbh4, DC_PRED);
            }
        }
        if self.hdr.segmentation.enabled && self.hdr.segmentation.update_map {
            let stride = self.segmap_stride;
            let rel_bx = self.bx - self.segmap_x_base;
            let rel_by = self.by - self.segmap_y_base;
            // Harita uzunluğu satır adımının katıdır (kare ve karo haritası `adım × yükseklik`
            // ayrılır); bu yüzden "satır haritanın içinde" koşulu "satır sonu uzunluğu aşmıyor"
            // koşuluna denktir ve blok başına bölme gerekmez. İlk taşan satırda durulur.
            debug_assert_eq!(self.segmap.len() % stride, 0);
            let mut base = rel_by * stride + rel_bx;
            for _ in 0..bh4 {
                let Some(dst) = self.segmap.get_mut(base..base + bw4) else {
                    break;
                };
                fill_kisa(dst, b.seg_id);
                base += stride;
            }
        }
        if dsp_trace().blk_trace {
            self.iz_blok_son(blk_bx, blk_by, bs, &b);
        }
        Ok(())
    }

    /// `seg_pred` CDF bağlamı.
    fn seg_pred_ctx(&self, bx4: usize, by4: usize) -> usize {
        let ai = self.bx >> 5;
        let _ = ai;
        // Çağrı yeri bağlamı kendisi hesaplar; bu yardımcı yalnız indeks verir.
        usize::from(self.blocks.above[self.above_base + (self.bx >> 5)].seg_pred[bx4])
            + usize::from(self.blocks.left.seg_pred[by4])
    }

    /// `seg_pred` boolean'ı (bağlam hazır).
    fn pal_bool(
        &self,
        msac: &mut MsacContext<'_>,
        cdf: &mut CdfContext,
        mode_off: usize,
        ctx: usize,
    ) -> bool {
        let row = layout::CDF_m + mode_off + ctx * 2;
        msac.decode_bool_adapt(&mut cdf.cells_mut()[row..]) != 0
    }
}

/// Bir düzlemin dönüşüm bloklarında ortak olan çağrı bağlamı.
///
/// Alanlar 32 bit tutulur: 4'e hizalı `u8` alanın yazılması 1 bayt, okunması (LLVM
/// genişletmesi) 4 baytlıktır; saklama okumaya iletilemez ve her dönüşüm bloğu
/// saklamanın önbelleğe inmesini bekler.
struct TxLoopCtx {
    seg_id: u32,
    bs: u32,
    /// Lumada `y_mode_nofilt`, kromada `uv_mode`.
    mode: u32,
    plane: u32,
    tx: u32,
}

impl<'a> Dec<'a> {
    /// `dsp_trace.c` `P` satırının bağlam alanları — dav1d `t->a`/`t->l`
    /// **güncel** blok konumundan (`t->bx`/`t->by`, recon sırasında parça
    /// kadar ilerler).
    fn ipred_ctx(&self) -> (u8, u8, u8, u8) {
        let ai = self.bx >> 5;
        let cbx4 = (self.bx >> self.ss_hor) & 31;
        let cby4 = (self.by >> self.ss_ver) & 31;
        (
            self.blocks.above[self.above_base + ai].uvmode[cbx4],
            self.blocks.left.uvmode[cby4],
            self.blocks.above[self.above_base + ai].intra[self.bx & 31],
            self.blocks.left.intra[self.by & 31],
        )
    }

    /// `dav1d_recon_b_intra` (`recon_tmpl.c:1176-1556`).
    ///
    /// Tanılama (iz/probe) kapalıyken `DIAG = false` gövdesi çalışır: iz,
    /// probe ve yavaş katsayı yolu derleme zamanında elenir, böylece blok
    /// başı hazırlık yığına taşmaz.
    #[inline(always)]
    fn recon_b_intra(
        &mut self,
        msac: &mut MsacContext<'_>,
        cdf: &mut CdfContext,
        bs: u8,
        intra_edge_flags: u8,
        b: &Av1Block,
    ) -> Result<()> {
        debug_assert!(b.intra, "katsayi_env intra yolu için kurulur");
        debug_assert_eq!(
            self.kenar,
            self.kenar_sabitleri(),
            "kenar sabitleri eskimiş"
        );
        if dsp_trace().frame_ok(self.frame_no) || probe::enabled() {
            self.recon_b_intra_tani(msac, cdf, bs, intra_edge_flags, b)
        } else {
            self.recon_b_intra_hizli(msac, cdf, bs, intra_edge_flags, b)
        }
    }

    /// Üretim yolu: tek parçalı, her düzlemde tek dönüşümlü, paletsiz intra blok
    /// için düz (döngüsüz) gövde; diğer bloklar genel `recon_b_intra_impl`'a düşer.
    ///
    /// Döngüsüz yazım, döngü değişmezi olarak öne çekilen türetilmiş boyutların
    /// (4*bw, txw*4, kaydırmalar) her blokta yığına yazılmasını önler.
    #[inline(always)]
    fn recon_b_intra_hizli(
        &mut self,
        msac: &mut MsacContext<'_>,
        cdf: &mut CdfContext,
        bs: u8,
        intra_edge_flags: u8,
        b: &Av1Block,
    ) -> Result<()> {
        let b_dim = &t::BLOCK_DIMENSIONS[usize::from(bs)];
        let bw4 = usize::from(b_dim[0]);
        let bh4 = usize::from(b_dim[1]);
        let bx0 = self.bx;
        let by0 = self.by;
        let w4 = bw4.min(self.bw - bx0);
        let h4 = bh4.min(self.bh - by0);
        let ss_hor = self.ss_hor;
        let ss_ver = self.ss_ver;
        let cw4 = (w4 + ss_hor) >> ss_hor;
        let ch4 = (h4 + ss_ver) >> ss_ver;
        let has_chroma =
            self.has_chroma && (bw4 > ss_hor || bx0 & 1 != 0) && (bh4 > ss_ver || by0 & 1 != 0);
        let t_dim = &t::TXFM_DIMENSIONS[usize::from(b.tx)];
        let uv_t_dim = &t::TXFM_DIMENSIONS[usize::from(b.uvtx)];
        let txw = usize::from(t_dim[0]);
        let txh = usize::from(t_dim[1]);
        let uv_txw = usize::from(uv_t_dim[0]);
        let uv_txh = usize::from(uv_t_dim[1]);
        if w4 > 16
            || h4 > 16
            || txw < w4
            || txh < h4
            || b.pal_sz[0] != 0
            || (has_chroma && (b.pal_sz[1] != 0 || uv_txw < cw4 || uv_txh < ch4))
        {
            return self.recon_b_intra_impl::<false>(msac, cdf, bs, intra_edge_flags, b);
        }
        let bx4 = bx0 & 31;
        let by4 = by0 & 31;
        let ai = bx0 >> 5;
        let bw = self.bw;
        let bh = self.bh;
        let bpp = self.bd.bytes_per_sample();
        let bd = self.bd;
        let bitdepth_max = bd.max_sample() as u16;
        let intra_edge_filter_flag = i32::from(self.seq.intra_edge_filter) << 10;
        let ipred = self.bdsp.ipred();
        let y_mode_nofilt = if b.y_mode == FILTER_PRED {
            t::FILTER_MODE_TO_Y_MODE[b.y_angle.clamp(0, 4) as usize]
        } else {
            b.y_mode
        };
        let fast_tx = !b.skip;

        // --- luma: tek dönüşüm ----------------------------------------------
        let y_stride = self.pic.stride[0];
        let intra_flags = sm_flag(&self.blocks.above[self.above_base + ai], bx4)
            | sm_flag(&self.blocks.left, by4)
            | intra_edge_filter_flag;
        let dst_off = self.pic.off(0, 4 * bx0, 4 * by0);
        let prepared = prepare_intra_edges_ctx(
            &self.kenar[0],
            &self.pic.data[0],
            bx0,
            by0,
            intra_edge_flags & (EDGE_I444_TOP_HAS_RIGHT | EDGE_I444_LEFT_HAS_BOTTOM),
            dst_off,
            &mut self.scratch.edge,
            b.y_mode,
            b.y_angle,
            t_dim,
        );
        ipred.intra_pred[usize::from(prepared.mode)](
            &mut self.pic.data[0][dst_off..],
            y_stride,
            Edge::new(&self.scratch.edge, 128 * bpp),
            txw * 4,
            txh * 4,
            (prepared.angle | intra_flags) as usize,
            4 * bw - 4 * bx0,
            4 * bh - 4 * by0,
            bd,
            bitdepth_max,
        );
        if fast_tx {
            let tx_ctx_y = TxLoopCtx {
                seg_id: u32::from(b.seg_id),
                bs: u32::from(bs),
                mode: u32::from(y_mode_nofilt),
                plane: 0,
                tx: u32::from(b.tx),
            };
            self.decode_tx_coefs_fast(msac, cdf, &tx_ctx_y, dst_off, bx0, by0)?;
        }

        // --- kroma: tek dönüşüm / düzlem --------------------------------------
        if has_chroma {
            if b.uv_mode == CFL_PRED {
                self.recon_uv_pre::<false>(
                    b,
                    bw,
                    bh,
                    txw,
                    txh,
                    uv_txw,
                    uv_txh,
                    cw4,
                    ch4,
                    (bw4 + ss_hor) >> ss_hor,
                    (bh4 + ss_ver) >> ss_ver,
                )?;
            }
            let (chroma_tr_mask, chroma_bl_mask) = chroma_edge_masks(self.seq.layout.raw());
            let uv_stride = self.pic.stride[1];
            let sm_uv = sm_uv_flag(&self.blocks.above[self.above_base + ai], bx4 >> ss_hor)
                | sm_uv_flag(&self.blocks.left, by4 >> ss_ver);
            let uv_edge_flags = (if intra_edge_flags & chroma_tr_mask == 0 {
                0
            } else {
                EDGE_I444_TOP_HAS_RIGHT
            }) | (if intra_edge_flags & chroma_bl_mask == 0 {
                0
            } else {
                EDGE_I444_LEFT_HAS_BOTTOM
            });
            let px = bx0 >> ss_hor;
            let py = by0 >> ss_ver;
            let uv_mode_kenar = if b.uv_mode == CFL_PRED {
                DC_PRED
            } else {
                b.uv_mode
            };
            let max_w = (4 * bw + ss_hor - 4 * (bx0 & !ss_hor)) >> ss_hor;
            let max_h = (4 * bh + ss_ver - 4 * (by0 & !ss_ver)) >> ss_ver;
            for pl in 0..2 {
                let has_pred = !(b.uv_mode == CFL_PRED && b.cfl_alpha[pl] != 0);
                if !has_pred && b.skip {
                    continue;
                }
                let dst_off = self.pic.off(1 + pl, 4 * px, 4 * py);
                if has_pred {
                    let prepared = prepare_intra_edges_ctx(
                        &self.kenar[1],
                        &self.pic.data[1 + pl],
                        px,
                        py,
                        uv_edge_flags,
                        dst_off,
                        &mut self.scratch.edge,
                        uv_mode_kenar,
                        b.uv_angle,
                        uv_t_dim,
                    );
                    ipred.intra_pred[usize::from(prepared.mode)](
                        &mut self.pic.data[1 + pl][dst_off..],
                        uv_stride,
                        Edge::new(&self.scratch.edge, 128 * bpp),
                        uv_txw * 4,
                        uv_txh * 4,
                        (prepared.angle | sm_uv | intra_edge_filter_flag) as usize,
                        max_w,
                        max_h,
                        bd,
                        bitdepth_max,
                    );
                }
                if fast_tx {
                    let tx_ctx_uv = TxLoopCtx {
                        seg_id: u32::from(b.seg_id),
                        bs: u32::from(bs),
                        mode: u32::from(b.uv_mode),
                        plane: 1 + pl as u32,
                        tx: u32::from(b.uvtx),
                    };
                    self.decode_tx_coefs_fast(msac, cdf, &tx_ctx_uv, dst_off, bx0, by0)?;
                }
            }
        }
        if b.skip {
            let above_idx = self.above_base + ai;
            fill_small(&mut self.blocks.above[above_idx].lcoef, bx4, w4, 0x40);
            fill_small(&mut self.blocks.left.lcoef, by4, h4, 0x40);
            if has_chroma {
                let cbx4 = bx4 >> ss_hor;
                let cby4 = by4 >> ss_ver;
                for pl in 0..2 {
                    fill_small(&mut self.blocks.above[above_idx].ccoef[pl], cbx4, cw4, 0x40);
                    fill_small(&mut self.blocks.left.ccoef[pl], cby4, ch4, 0x40);
                }
            }
        }
        Ok(())
    }

    /// Tanılama açık yol (soğuk).
    #[cold]
    #[inline(never)]
    fn recon_b_intra_tani(
        &mut self,
        msac: &mut MsacContext<'_>,
        cdf: &mut CdfContext,
        bs: u8,
        intra_edge_flags: u8,
        b: &Av1Block,
    ) -> Result<()> {
        self.recon_b_intra_impl::<true>(msac, cdf, bs, intra_edge_flags, b)
    }

    #[allow(clippy::too_many_lines)]
    #[inline(always)]
    fn recon_b_intra_impl<const DIAG: bool>(
        &mut self,
        msac: &mut MsacContext<'_>,
        cdf: &mut CdfContext,
        bs: u8,
        intra_edge_flags: u8,
        b: &Av1Block,
    ) -> Result<()> {
        let trace_frame_ok = DIAG && dsp_trace().frame_ok(self.frame_no);
        let probe_on = DIAG && probe::enabled();
        if trace_frame_ok {
            block_trace_line(self.frame_no, self.bx, self.by, bs, b);
        }
        let b_dim = &t::BLOCK_DIMENSIONS[usize::from(bs)];
        let bw4 = usize::from(b_dim[0]);
        let bh4 = usize::from(b_dim[1]);
        let bx4 = self.bx & 31;
        let by4 = self.by & 31;
        let ai = self.bx >> 5;
        let w4 = bw4.min(self.bw - self.bx);
        let h4 = bh4.min(self.bh - self.by);
        let ss_hor = self.ss_hor;
        let ss_ver = self.ss_ver;
        let cbx4 = bx4 >> ss_hor;
        let cby4 = by4 >> ss_ver;
        let cbw4 = (bw4 + ss_hor) >> ss_hor;
        let cbh4 = (bh4 + ss_ver) >> ss_ver;
        let cw4 = (w4 + ss_hor) >> ss_hor;
        let ch4 = (h4 + ss_ver) >> ss_ver;
        let has_chroma = self.has_chroma
            && (bw4 > ss_hor || self.bx & 1 != 0)
            && (bh4 > ss_ver || self.by & 1 != 0);
        let t_dim = &t::TXFM_DIMENSIONS[usize::from(b.tx)];
        let uv_t_dim = &t::TXFM_DIMENSIONS[usize::from(b.uvtx)];
        let txw = usize::from(t_dim[0]);
        let txh = usize::from(t_dim[1]);
        let uv_txw = usize::from(uv_t_dim[0]);
        let uv_txh = usize::from(uv_t_dim[1]);
        let bpp = self.bd.bytes_per_sample();
        let bitdepth_max = self.bd.max_sample() as u16;
        let intra_edge_filter_flag = i32::from(self.seq.intra_edge_filter) << 10;
        let (chroma_tr_mask, chroma_bl_mask) = chroma_edge_masks(self.seq.layout.raw());
        let ipred = self.bdsp.ipred();
        let bx0 = self.bx;
        let by0 = self.by;
        let bw = self.bw;
        let bh = self.bh;
        let bd = self.bd;
        let y_mode_nofilt = if b.y_mode == FILTER_PRED {
            t::FILTER_MODE_TO_Y_MODE[b.y_angle.clamp(0, 4) as usize]
        } else {
            b.y_mode
        };
        let fast_tx = !b.skip && !trace_frame_ok && !probe_on;

        // --- luma ----------------------------------------------------------
        // --- luma + kroma: dav1d parça (chunk) düzeni -----------------------
        // dav1d `recon_tmpl.c:1197-1556`: 64x64 px'lik parçalar `init_y` dış,
        // `init_x` iç döngüde; her parçada ÖNCE luma, SONRA kroma (U, V)
        // katsayıları çözülür. Önceki sürüm bütün luma'yı, sonra bütün
        // kroma'yı çözüyordu: bu, 64x64'ten büyük bloklarda MSAC sembol
        // sırasını (ve CDF uyarlamasını) dav1d'den kaydırıyordu.
        let y_stride = self.pic.stride[0];
        let uv_stride = self.pic.stride[1];
        let tx_ctx_y = TxLoopCtx {
            seg_id: u32::from(b.seg_id),
            bs: u32::from(bs),
            mode: u32::from(y_mode_nofilt),
            plane: 0,
            tx: u32::from(b.tx),
        };
        let sm_uv = sm_uv_flag(&self.blocks.above[self.above_base + ai], cbx4)
            | sm_uv_flag(&self.blocks.left, cby4);
        let mut init_y = 0usize;
        while init_y < h4 {
            let sub_h4 = h4.min(init_y + 16);
            let sub_ch4 = ch4.min((init_y + 16) >> ss_ver);
            let mut init_x = 0usize;
            while init_x < w4 {
                if b.pal_sz[0] != 0 {
                    let off = self.pic.off(0, 4 * self.bx, 4 * self.by);
                    let pal = self.pal_bytes(0);
                    let stride = self.pic.stride[0];
                    let dst = &mut self.pic.data[0];
                    crate::dsp::profil_olc!(
                        PalPred,
                        (ipred.pal_pred)(
                            &mut dst[off..],
                            stride,
                            &pal,
                            &self.scratch.pal_idx_y,
                            bw4 * 4,
                            bh4 * 4,
                            bd,
                        )
                    );
                    self.probe_pred(
                        2,
                        0,
                        4 * self.bx,
                        4 * self.by,
                        bw4 * 4,
                        bh4 * 4,
                        0,
                        0,
                        0,
                        (4 * bw) as i32,
                        (4 * bh) as i32,
                        0,
                    );
                }
                let sm = sm_flag(&self.blocks.above[self.above_base + ai], bx4)
                    | sm_flag(&self.blocks.left, by4);
                let intra_flags = sm | intra_edge_filter_flag;
                let sb_has_tr: u8 = if init_x + 16 < w4 {
                    1
                } else if init_y > 0 {
                    0
                } else {
                    intra_edge_flags & EDGE_I444_TOP_HAS_RIGHT
                };
                let sb_has_bl: u8 = if init_x > 0 {
                    0
                } else if init_y + 16 < h4 {
                    1
                } else {
                    intra_edge_flags & EDGE_I444_LEFT_HAS_BOTTOM
                };
                let sub_w4 = w4.min(init_x + 16);
                if b.pal_sz[0] == 0 || !b.skip || probe_on {
                    let mut y = init_y;
                    // `tbx`/`tby` = `self.bx`/`self.by` (yazmaçta): hızlı katsayı yoluna
                    // bunlar geçirilir. Alanlar hemen önce 8 baytlık saklamalarla
                    // güncellendiği için çağrının iki alanı tek 16 baytlık yüklemeyle
                    // kopyalaması saklamalardan iletilemiyor, yazılmalarını bekliyordu.
                    let mut tby = by0 + init_y;
                    self.by = tby;
                    let step_x_y = txw * 4 * bpp;
                    while y < sub_h4 {
                        let mut x = init_x;
                        let mut tbx = bx0 + init_x;
                        self.bx = tbx;
                        let mut dst_off = self.pic.off(0, 4 * self.bx, 4 * self.by);
                        while x < sub_w4 {
                            if b.pal_sz[0] == 0 {
                                let tr = if (y > init_y || sb_has_tr == 0) && x + txw >= sub_w4 {
                                    0
                                } else {
                                    EDGE_I444_TOP_HAS_RIGHT
                                };
                                let bl = if x > init_x || (sb_has_bl == 0 && y + txh >= sub_h4) {
                                    0
                                } else {
                                    EDGE_I444_LEFT_HAS_BOTTOM
                                };
                                let edge_flags2 = tr | bl;
                                let prepared = prepare_intra_edges_ctx(
                                    &self.kenar[0],
                                    &self.pic.data[0],
                                    self.bx,
                                    self.by,
                                    edge_flags2,
                                    dst_off,
                                    &mut self.scratch.edge,
                                    b.y_mode,
                                    b.y_angle,
                                    t_dim,
                                );
                                let angle = prepared.angle;
                                let dst = &mut self.pic.data[0];
                                let edge_bytes = &self.scratch.edge;
                                crate::dsp::profil_olc!(
                                    IntraPred,
                                    ipred.intra_pred[usize::from(prepared.mode)](
                                        &mut dst[dst_off..],
                                        y_stride,
                                        Edge::new(edge_bytes, 128 * bpp),
                                        txw * 4,
                                        txh * 4,
                                        (angle | intra_flags) as usize,
                                        4 * bw - 4 * self.bx,
                                        4 * bh - 4 * self.by,
                                        bd,
                                        bitdepth_max,
                                    )
                                );
                                if trace_frame_ok {
                                    let hash = pred_hash(
                                        &self.pic.data[0],
                                        dst_off,
                                        y_stride,
                                        txw * 4,
                                        txh * 4,
                                        bpp,
                                    );
                                    let (au, lu, ai_ctx, li) = self.ipred_ctx();
                                    crate::trace_eprintln!(
                                        "P {} {} {} {} {} {} {:016x} {:016x} {} {} {} {} {} {} {}",
                                        self.frame_no,
                                        prepared.mode,
                                        self.bx,
                                        self.by,
                                        txw * 4,
                                        txh * 4,
                                        hash,
                                        edge_hash_used(
                                            edge_bytes,
                                            128 * bpp,
                                            txw * 4,
                                            txh * 4,
                                            usize::from(prepared.mode),
                                            bpp
                                        ),
                                        (angle | intra_flags) as usize,
                                        4 * bw - 4 * self.bx,
                                        4 * bh - 4 * self.by,
                                        au,
                                        lu,
                                        ai_ctx,
                                        li
                                    );
                                }
                                if probe_on {
                                    self.probe_pred(
                                        0,
                                        0,
                                        4 * self.bx,
                                        4 * self.by,
                                        txw * 4,
                                        txh * 4,
                                        i32::from(prepared.mode),
                                        angle | intra_flags,
                                        intra_flags,
                                        (4 * bw - 4 * self.bx) as i32,
                                        (4 * bh - 4 * self.by) as i32,
                                        0,
                                    );
                                }
                            }
                            if fast_tx {
                                self.decode_tx_coefs_fast(msac, cdf, &tx_ctx_y, dst_off, tbx, tby)?;
                            } else if !b.skip || probe_on {
                                self.decode_tx_coefs(
                                    msac,
                                    cdf,
                                    bs,
                                    b,
                                    0,
                                    b.tx,
                                    dst_off,
                                    self.bx,
                                    self.by,
                                    trace_frame_ok,
                                    probe_on,
                                )?;
                            }
                            x += txw;
                            tbx += txw;
                            self.bx = tbx;
                            dst_off += step_x_y;
                        }
                        self.bx = bx0 + init_x;
                        y += txh;
                        tby += txh;
                        self.by = tby;
                    }
                    self.bx = bx0;
                    self.by = by0;
                }
                if has_chroma {
                    // CfL/palet tahmini parçadan önce yapılır (CFL ve palet
                    // yalnız tek parçalı bloklarda geçerlidir; dav1d de
                    // CFL için `assert(!init_x && !init_y)` yapar).
                    if init_x == 0 && init_y == 0 {
                        self.recon_uv_pre::<DIAG>(
                            b, bw, bh, txw, txh, uv_txw, uv_txh, cw4, ch4, cbw4, cbh4,
                        )?;
                    }
                    // dav1d `recon_tmpl.c:1428-1430`: üçlü koşul. `1 & ef & mask`
                    // yazımı önce `1 & ef` yapar ve yalnız bit0'ı bırakır;
                    // 4:2:2/4:2:0 maskesi (bit1/bit2) böylece **hep 0** olur ve
                    // kroma Z1/Z2/Z3 üst-sağ kenarı yanlış (doldurulmuş) olur.
                    let uv_sb_has_tr: u8 = if ((init_x + 16) >> ss_hor) < cw4 {
                        1
                    } else if init_y != 0 {
                        0
                    } else {
                        intra_edge_flags & chroma_tr_mask
                    };
                    let uv_sb_has_bl: u8 = if init_x > 0 {
                        0
                    } else {
                        let has_bl = ((init_y + 16) >> ss_ver) < ch4;
                        u8::from(has_bl) | (intra_edge_flags & chroma_bl_mask)
                    };
                    let sub_cw4 = cw4.min((init_x + 16) >> ss_hor);
                    let uv_mode_eff = if b.uv_mode == CFL_PRED {
                        DC_PRED
                    } else {
                        b.uv_mode
                    };
                    let step_x_uv = uv_txw * 4 * bpp;
                    for pl in 0..2 {
                        let has_pred =
                            !(b.uv_mode == CFL_PRED && b.cfl_alpha[pl] != 0) && b.pal_sz[1] == 0;
                        if !has_pred && b.skip && !probe_on {
                            continue;
                        }
                        let tx_ctx_uv = TxLoopCtx {
                            seg_id: u32::from(b.seg_id),
                            bs: u32::from(bs),
                            mode: u32::from(b.uv_mode),
                            plane: 1 + pl as u32,
                            tx: u32::from(b.uvtx),
                        };
                        let mut y = init_y >> ss_ver;
                        // `tbx`/`tby` = `self.bx`/`self.by` (bkz. luma döngüsü).
                        let mut tby = by0 + init_y;
                        self.by = tby;
                        self.bx = bx0;
                        while y < sub_ch4 {
                            let mut x = init_x >> ss_hor;
                            let mut tbx = bx0 + init_x;
                            self.bx = tbx;
                            let mut dst_off = self.pic.off(
                                1 + pl,
                                4 * (self.bx >> ss_hor),
                                4 * (self.by >> ss_ver),
                            );
                            while x < sub_cw4 {
                                if has_pred {
                                    let edge_flags2 = (if (y > (init_y >> ss_ver)
                                        || uv_sb_has_tr == 0)
                                        && (x + uv_txw >= sub_cw4)
                                    {
                                        0
                                    } else {
                                        EDGE_I444_TOP_HAS_RIGHT
                                    }) | (if x > (init_x >> ss_hor)
                                        || (uv_sb_has_bl == 0 && y + uv_txh >= sub_ch4)
                                    {
                                        0
                                    } else {
                                        EDGE_I444_LEFT_HAS_BOTTOM
                                    });
                                    let px = self.bx >> ss_hor;
                                    let py = self.by >> ss_ver;
                                    let prepared = prepare_intra_edges_ctx(
                                        &self.kenar[1],
                                        &self.pic.data[1 + pl],
                                        px,
                                        py,
                                        edge_flags2,
                                        dst_off,
                                        &mut self.scratch.edge,
                                        uv_mode_eff,
                                        b.uv_angle,
                                        uv_t_dim,
                                    );
                                    let angle = prepared.angle;
                                    let edge_bytes = &self.scratch.edge;
                                    let dst = &mut self.pic.data[1 + pl];
                                    crate::dsp::profil_olc!(
                                        IntraPred,
                                        ipred.intra_pred[usize::from(prepared.mode)](
                                            &mut dst[dst_off..],
                                            uv_stride,
                                            Edge::new(edge_bytes, 128 * bpp),
                                            uv_txw * 4,
                                            uv_txh * 4,
                                            (angle | sm_uv | intra_edge_filter_flag) as usize,
                                            (4 * bw + ss_hor - 4 * (self.bx & !ss_hor)) >> ss_hor,
                                            (4 * bh + ss_ver - 4 * (self.by & !ss_ver)) >> ss_ver,
                                            bd,
                                            bitdepth_max,
                                        )
                                    );
                                    if trace_frame_ok {
                                        let hash = pred_hash(
                                            &self.pic.data[1 + pl],
                                            dst_off,
                                            uv_stride,
                                            uv_txw * 4,
                                            uv_txh * 4,
                                            bpp,
                                        );
                                        let (au, lu, ai_ctx, li) = self.ipred_ctx();
                                        crate::trace_eprintln!(
                                            "P {} {} {} {} {} {} {:016x} {:016x} {} {} {} {} {} {} {}",
                                            self.frame_no,
                                            prepared.mode,
                                            self.bx,
                                            self.by,
                                            uv_txw * 4,
                                            uv_txh * 4,
                                            hash,
                                            edge_hash_used(
                                                edge_bytes,
                                                128 * bpp,
                                                uv_txw * 4,
                                                uv_txh * 4,
                                                usize::from(prepared.mode),
                                                bpp
                                            ),
                                            (angle | sm_uv | intra_edge_filter_flag) as usize,
                                            (4 * bw + ss_hor - 4 * (self.bx & !ss_hor)) >> ss_hor,
                                            (4 * bh + ss_ver - 4 * (self.by & !ss_ver)) >> ss_ver,
                                            au,
                                            lu,
                                            ai_ctx,
                                            li
                                        );
                                    }
                                    if probe_on {
                                        self.probe_pred(
                                            0,
                                            1 + pl,
                                            4 * px,
                                            4 * py,
                                            uv_txw * 4,
                                            uv_txh * 4,
                                            i32::from(prepared.mode),
                                            angle | sm_uv | intra_edge_filter_flag,
                                            sm_uv | intra_edge_filter_flag,
                                            ((4 * bw + ss_hor - 4 * (self.bx & !ss_hor)) >> ss_hor)
                                                as i32,
                                            ((4 * bh + ss_ver - 4 * (self.by & !ss_ver)) >> ss_ver)
                                                as i32,
                                            0,
                                        );
                                    }
                                }
                                if fast_tx {
                                    self.decode_tx_coefs_fast(
                                        msac, cdf, &tx_ctx_uv, dst_off, tbx, tby,
                                    )?;
                                } else if !b.skip || probe_on {
                                    self.decode_tx_coefs(
                                        msac,
                                        cdf,
                                        bs,
                                        b,
                                        1 + pl,
                                        b.uvtx,
                                        dst_off,
                                        self.bx,
                                        self.by,
                                        trace_frame_ok,
                                        probe_on,
                                    )?;
                                }
                                x += uv_txw;
                                tbx += uv_txw << ss_hor;
                                self.bx = tbx;
                                dst_off += step_x_uv;
                            }
                            self.bx = bx0 + init_x;
                            y += uv_txh;
                            tby += uv_txh << ss_ver;
                            self.by = tby;
                        }
                        self.by = by0;
                    }
                }
                init_x += 16;
            }
            init_y += 16;
        }
        if b.skip && !probe_on {
            let above_idx = self.above_base + ai;
            fill_small(&mut self.blocks.above[above_idx].lcoef, bx4, w4, 0x40);
            fill_small(&mut self.blocks.left.lcoef, by4, h4, 0x40);
            if has_chroma {
                for pl in 0..2 {
                    fill_small(&mut self.blocks.above[above_idx].ccoef[pl], cbx4, cw4, 0x40);
                    fill_small(&mut self.blocks.left.ccoef[pl], cby4, ch4, 0x40);
                }
            }
        }
        self.bx = bx0;
        self.by = by0;
        Ok(())
    }
    /// CfL/palet kroma ön tahmini (yalnız bloğun ilk parçasında; `recon_b_intra` parçası).
    #[allow(clippy::too_many_arguments)]
    #[inline(never)]
    fn recon_uv_pre<const DIAG: bool>(
        &mut self,
        b: &Av1Block,
        bw: usize,
        bh: usize,
        txw: usize,
        txh: usize,
        uv_txw: usize,
        uv_txh: usize,
        cw4: usize,
        ch4: usize,
        cbw4: usize,
        cbh4: usize,
    ) -> Result<()> {
        let probe_on = DIAG && probe::enabled();
        let _ = probe_on;
        let ss_hor = self.ss_hor;
        let ss_ver = self.ss_ver;
        let bpp = self.bd.bytes_per_sample();
        let bd = self.bd;
        let bitdepth_max = self.bd.max_sample() as u16;
        let ipred = self.bdsp.ipred();
        let col_start = self.col_start;
        let row_start = self.row_start;
        let col_end = self.col_end;
        let row_end = self.row_end;
        let uv_stride = self.pic.stride[1];
        if b.uv_mode == CFL_PRED {
            let y_src_off = self
                .pic
                .off(0, 4 * (self.bx & !ss_hor), 4 * (self.by & !ss_ver));
            let furthest_r = ((cw4 << ss_hor) + txw - 1) & !(txw - 1);
            let furthest_b = ((ch4 << ss_ver) + txh - 1) & !(txh - 1);
            // dav1d `recon_tmpl.c:1342-1357`: `y_src` bloğun luma sol-üst
            // köşesidir; çekirdek ofset almaz, dilim oradan başlamalıdır.
            crate::dsp::profil_olc!(
                CflAc,
                ipred.cfl_ac[match self.chroma {
                    ChromaFormat::C420 => 0,
                    ChromaFormat::C422 => 1,
                    _ => 2,
                }](
                    &mut self.scratch.ac,
                    &self.pic.data[0][y_src_off..],
                    self.pic.stride[0],
                    cbw4 - (furthest_r >> ss_hor),
                    cbh4 - (furthest_b >> ss_ver),
                    cbw4 * 4,
                    cbh4 * 4,
                    bd,
                )
            );
            for pl in 0..2 {
                if b.cfl_alpha[pl] == 0 {
                    continue;
                }
                let px = self.bx >> ss_hor;
                let py = self.by >> ss_ver;
                let uv_off = self.pic.off(1 + pl, px * 4, py * 4);
                let prepared = prepare_intra_edges(
                    px,
                    px > (col_start >> ss_hor),
                    py,
                    py > (row_start >> ss_ver),
                    col_end >> ss_hor,
                    row_end >> ss_ver,
                    0,
                    &self.pic.data[1 + pl],
                    uv_off,
                    uv_stride,
                    DC_PRED,
                    0,
                    uv_txw,
                    uv_txh,
                    false,
                    &mut self.scratch.edge,
                    128 * bpp,
                    bd,
                );
                let edge_bytes = &self.scratch.edge;
                let dst = &mut self.pic.data[1 + pl];
                let cfl_mode = match prepared.mode {
                    DC_PRED => 0,
                    3 => 1, // LEFT_DC_PRED
                    4 => 2, // TOP_DC_PRED
                    5 => 3, // DC_128_PRED
                    _ => {
                        return Err(Error::InvalidData("CFL için geçersiz DC modu"));
                    }
                };
                crate::dsp::profil_olc!(
                    CflPred,
                    ipred.cfl_pred[cfl_mode](
                        &mut dst[uv_off..],
                        uv_stride,
                        Edge::new(edge_bytes, 128 * bpp),
                        uv_txw * 4,
                        uv_txh * 4,
                        &self.scratch.ac,
                        b.cfl_alpha[pl],
                        bd,
                        bitdepth_max,
                    )
                );
                self.probe_pred(
                    1,
                    1 + pl,
                    px * 4,
                    py * 4,
                    uv_txw * 4,
                    uv_txh * 4,
                    cfl_mode as i32,
                    0,
                    0,
                    ((4 * bw + ss_hor - 4 * (self.bx & !ss_hor)) >> ss_hor) as i32,
                    ((4 * bh + ss_ver - 4 * (self.by & !ss_ver)) >> ss_ver) as i32,
                    b.cfl_alpha[pl],
                );
            }
        } else if b.pal_sz[1] != 0 {
            let uv_off = self
                .pic
                .off(1, 4 * (self.bx >> ss_hor), 4 * (self.by >> ss_ver));
            // dav1d `recon_tmpl.c:1412-1416`: U için `pal[1]`, V için `pal[2]`.
            // Düzlem başına ayrı 16 baytlık palet; `pal_bytes(1)` yalnız 1.
            // düzlemi doldurur, bu yüzden iki ayrı çağrı gerekir.
            let pal_u = self.pal_bytes(1);
            let pal_v = self.pal_bytes(2);
            for pl in 0..2 {
                let stride = self.pic.stride[1];
                let dst = &mut self.pic.data[1 + pl];
                let pal = if pl == 0 {
                    &pal_u[16..32]
                } else {
                    &pal_v[32..48]
                };
                crate::dsp::profil_olc!(
                    PalPred,
                    (ipred.pal_pred)(
                        &mut dst[uv_off..],
                        stride,
                        pal,
                        &self.scratch.pal_idx_uv,
                        cbw4 * 4,
                        cbh4 * 4,
                        bd,
                    )
                );
                self.probe_pred(
                    2,
                    1 + pl,
                    4 * (self.bx >> ss_hor),
                    4 * (self.by >> ss_ver),
                    cbw4 * 4,
                    cbh4 * 4,
                    0,
                    0,
                    0,
                    ((4 * bw + ss_hor - 4 * (self.bx & !ss_hor)) >> ss_hor) as i32,
                    ((4 * bh + ss_ver - 4 * (self.by & !ss_ver)) >> ss_ver) as i32,
                    0,
                );
            }
        }
        Ok(())
    }
}

/// `r` referansının komşu sayısı (`komsu_ref_sayilari` nibble'ı).
#[inline(always)]
fn nb(v: u32, r: u32) -> i32 {
    ((v >> (4 * r)) & 15) as i32
}

/// Üç durumlu karşılaştırma bağlamı: eşit 1, küçük 0, büyük 2 (`env.h`).
#[inline(always)]
fn ucdurum(a: i32, b: i32) -> usize {
    (1 + i32::from(a > b) - i32::from(a < b)) as usize
}

/// `av1_get_ref_ctx`: `r < 4` (ileri) ile `r >= 4` (geri) sayıları.
#[inline(always)]
fn ref_ctx_v(v: u32) -> usize {
    ucdurum(
        nb(v, 0) + nb(v, 1) + nb(v, 2) + nb(v, 3),
        nb(v, 4) + nb(v, 5) + nb(v, 6),
    )
}

/// `av1_get_fwd_ref_ctx`: {LAST,LAST2} ile {LAST3,GOLDEN}.
#[inline(always)]
fn fwd_ref_ctx_v(v: u32) -> usize {
    ucdurum(nb(v, 0) + nb(v, 1), nb(v, 2) + nb(v, 3))
}

/// `av1_get_fwd_ref_1_ctx`: LAST ile LAST2.
#[inline(always)]
fn fwd_ref_1_ctx_v(v: u32) -> usize {
    ucdurum(nb(v, 0), nb(v, 1))
}

/// `av1_get_fwd_ref_2_ctx`: LAST3 ile GOLDEN.
#[inline(always)]
fn fwd_ref_2_ctx_v(v: u32) -> usize {
    ucdurum(nb(v, 2), nb(v, 3))
}

/// `av1_get_bwd_ref_ctx`: {BWDREF,ALTREF2} ile ALTREF.
#[inline(always)]
fn bwd_ref_ctx_v(v: u32) -> usize {
    ucdurum(nb(v, 4) + nb(v, 5), nb(v, 6))
}

/// `av1_get_bwd_ref_1_ctx`: BWDREF ile ALTREF2.
#[inline(always)]
fn bwd_ref_1_ctx_v(v: u32) -> usize {
    ucdurum(nb(v, 4), nb(v, 5))
}

/// `av1_get_uni_p1_ctx`: LAST2 ile {LAST3,GOLDEN}.
#[inline(always)]
fn uni_p1_ctx_v(v: u32) -> usize {
    ucdurum(nb(v, 1), nb(v, 2) + nb(v, 3))
}

/// `sm_flag` (`ipred_prepare.h:95-100`).
fn sm_flag(ctx: &BlockContext, idx: usize) -> i32 {
    if ctx.intra[idx] == 0 {
        return 0;
    }
    match ctx.mode[idx] {
        9..=11 => 512,
        _ => 0,
    }
}

/// `sm_uv_flag` (`ipred_prepare.h:102-107`).
fn sm_uv_flag(ctx: &BlockContext, idx: usize) -> i32 {
    match ctx.uvmode[idx] {
        9..=11 => 512,
        _ => 0,
    }
}

/// `0..8` arasındaki bit kümesini artan sırayla bayt dizisine açan tablo
/// (`PAL_KALAN[m]` düşük bayttan başlayarak `m`'nin set bitlerinin indisleri).
#[cfg(test)]
const PAL_KALAN: [u64; 256] = {
    let mut t = [0u64; 256];
    let mut m = 0usize;
    while m < 256 {
        let mut v = 0u64;
        let mut n = 0u32;
        let mut b = 0u32;
        while b < 8 {
            if m & (1 << b) != 0 {
                v |= (b as u64) << (8 * n);
                n += 1;
            }
            b += 1;
        }
        t[m] = v;
        m += 1;
    }
    t
};

/// Eşitlik kümesi dizini (bit0: t==l, bit1: t==tl, bit2: l==tl) için seçici:
/// bit 0..2 `e0` kaynağı, 3..5 `e1` kaynağı (0:t 1:l 2:tl 3:min 4:max),
/// 6..7 baş uzunluğu `k`, 8.. bağlam. Olanaksız kümeler (3, 5, 6) `0` sayılır.
#[cfg(test)]
const PAL_SEC: [u32; 8] = {
    // (e0, e1, k, ctx)
    const fn p(e0: u32, e1: u32, k: u32, c: u32) -> u32 {
        e0 | (e1 << 3) | (k << 6) | (c << 8)
    }
    [
        p(3, 4, 3, 1), // hiçbiri eşit: min, max, tl
        p(0, 2, 2, 3), // yalnız t==l: t, tl
        p(2, 1, 2, 2), // yalnız t==tl: tl, l
        p(0, 0, 1, 4),
        p(2, 0, 2, 2), // yalnız l==tl: tl, t
        p(0, 0, 1, 4),
        p(0, 0, 1, 4),
        p(0, 0, 1, 4), // üçü de eşit: t
    ]
};

/// Tek konumun palet bağlamı ve sıralı renk satırı (`order_palette` gövdesi).
///
/// Bağlam ve baş sıra (en çok 3 renk) dalsız seçimlerle (`cmov`) hesaplanır;
/// kalan renkler `PAL_KALAN` tablosuyla tek `u64` kaydırmasıyla yerleşir.
/// Dönüş: (bağlam, satır): satırın `k`'ıncı baytı `k`'ıncı sıralı renktir;
/// `pal_sz` sonrası baytlar sıfırdır (yalnız `0..pal_sz` kullanılır).
#[cfg(test)]
fn palet_konum(
    pal_idx: &[u8],
    base: usize,
    stride: usize,
    have_left: bool,
    have_top: bool,
    palette_mask: u16,
) -> (u8, u64) {
    let (c, head, k, mask): (u8, u64, u32, u16);
    if !have_left {
        let v = pal_idx[base - stride];
        (c, head, k, mask) = (0, u64::from(v), 1, 1 << v);
    } else if !have_top {
        let v = pal_idx[base - 1];
        (c, head, k, mask) = (0, u64::from(v), 1, 1 << v);
    } else {
        let l = pal_idx[base - 1];
        let t = pal_idx[base - stride];
        let tl = pal_idx[base - stride - 1];
        // Eşitlik kümesi (t==l, t==tl, l==tl) 3 bitlik dizin; dallanmak yerine
        // tablodan seçici ve bayt çıkarımı (`PAL_SEC`).
        let idx = usize::from(t == l) | (usize::from(t == tl) << 1) | (usize::from(l == tl) << 2);
        let sec = PAL_SEC[idx];
        let vals = u64::from(t)
            | (u64::from(l) << 8)
            | (u64::from(tl) << 16)
            | (u64::from(t.min(l)) << 24)
            | (u64::from(t.max(l)) << 32);
        let e0 = (vals >> (8 * (sec & 7))) & 0xFF;
        let e1 = (vals >> (8 * ((sec >> 3) & 7))) & 0xFF;
        k = (sec >> 6) & 3;
        c = (sec >> 8) as u8;
        head = e0 | (e1 << 8) | (u64::from(tl) << 16);
        mask = (1u16 << e0) | (1u16 << e1) | (1u16 << tl);
    }
    let rest = PAL_KALAN[usize::from(palette_mask & !mask) & 0xFF];
    (c, (head & ((1u64 << (8 * k)) - 1)) | (rest << (8 * k)))
}

/// İkili palet (`pal_sz == 2`) için tek konumun bağlamı ve öncelikli rengi
/// (dav1d `decode.c:390-425`). Bağlam 1 olanaksızdır (üç ayrı komşu renk
/// gerekir); sembol 0 öncelikli rengi, 1 öteki rengi seçer (`bit ^ p0`).
#[cfg(test)]
fn palet_konum_ikili(
    pal_idx: &[u8],
    base: usize,
    stride: usize,
    have_left: bool,
    have_top: bool,
) -> (usize, u8) {
    if !have_left {
        (0, pal_idx[base - stride])
    } else if !have_top {
        (0, pal_idx[base - 1])
    } else {
        let l = pal_idx[base - 1];
        let t = pal_idx[base - stride];
        let tl = pal_idx[base - stride - 1];
        let same_t_l = t == l;
        let c = 2 + usize::from(same_t_l) + usize::from(same_t_l & (t == tl));
        (c, if same_t_l { t } else { tl })
    }
}

/// `order_palette` (`decode.c:353-412`): bir köşegenin tüm konumları için
/// bağlam ve sıralı renk satırları (testler ve karşılaştırma için).
#[cfg(test)]
fn order_palette(
    pal_idx: &[u8],
    stride: usize,
    i: usize,
    columns: core::ops::RangeInclusive<usize>,
    pal_sz: usize,
    order: &mut [[u8; 8]; 64],
    ctx: &mut [u8; 64],
) {
    let first = *columns.end();
    let palette_mask = (1u16 << pal_sz) - 1;
    let mut have_top = i > first;
    let mut base = first + (i - first) * stride;
    for (n, j) in columns.rev().enumerate() {
        let (c, row) = palet_konum(pal_idx, base, stride, j > 0, have_top, palette_mask);
        ctx[n] = c;
        order[n] = row.to_le_bytes();
        have_top = true;
        base = base + stride - 1;
    }
}

impl<'a> Dec<'a> {
    /// Paleti `pal_pred` bayt biçimine çevirir (düzlem başına 16 bayt).
    /// Yeniden oynatma probu (blok düzeyi tanılama) — tahmin kaydı.
    ///
    /// Yalnız `probe` alıcısı ve hedefi kuruluysa iş yapar; aksi hâlde tek bir
    /// `enabled()` denetimidir ve üretim davranışını **değiştirmez**.
    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    fn probe_pred(
        &self,
        kind: u8,
        plane: usize,
        x: usize,
        y: usize,
        w: usize,
        h: usize,
        mode: i32,
        angle: i32,
        flags: i32,
        max_width: i32,
        max_height: i32,
        alpha: i32,
    ) {
        if probe::enabled() {
            self.probe_pred_kayit(
                kind, plane, x, y, w, h, mode, angle, flags, max_width, max_height, alpha,
            );
        }
    }

    /// `probe_pred` kayıt gövdesi: soğuk, satır dışı (üretimde hiç çalışmaz;
    /// satır içi olursa `recon_b_intra` yazmaç baskısını artırır).
    #[allow(clippy::too_many_arguments)]
    #[cold]
    #[inline(never)]
    fn probe_pred_kayit(
        &self,
        kind: u8,
        plane: usize,
        x: usize,
        y: usize,
        w: usize,
        h: usize,
        mode: i32,
        angle: i32,
        flags: i32,
        max_width: i32,
        max_height: i32,
        alpha: i32,
    ) {
        let pred = self.probe_gather(plane, x, y, w, h);
        let edge: &[u8] = if kind < 2 {
            &self.scratch.edge
        } else {
            &[][..]
        };
        let ac: &[i16] = if kind == 1 {
            &self.scratch.ac[..(w * h).min(self.scratch.ac.len())]
        } else {
            &[][..]
        };
        let (idx, pal): (&[u8], &[u16]) = if kind == 2 {
            let src = if plane == 0 {
                &self.scratch.pal_idx_y
            } else {
                &self.scratch.pal_idx_uv
            };
            (&src[..(w / 2 * h).min(src.len())], &self.pal[plane])
        } else {
            (&[][..], &[0u16; 8])
        };
        let layout = match self.chroma {
            ChromaFormat::C420 => 1,
            ChromaFormat::C422 => 2,
            ChromaFormat::C444 => 3,
            ChromaFormat::Monochrome => 0,
        };
        let rec = probe::Pred {
            kind,
            mode,
            angle,
            flags,
            max_width,
            max_height,
            alpha,
            bitdepth_max: if self.bd.bits() == 8 {
                255
            } else {
                (1 << self.bd.bits()) - 1
            },
            tx: 0,
            txtp: 0,
            eob: -1,
            x: x as u32,
            y: y as u32,
            w: w as u32,
            h: h as u32,
        };
        probe::pred_record(
            rec,
            plane as u8,
            self.bd.bits() as u8,
            layout,
            edge,
            ac,
            idx,
            pal,
            &pred,
        );
    }

    /// Düzlemden blok anlık görüntüsü (bayt, satır satır).
    fn probe_gather(&self, plane: usize, x: usize, y: usize, w: usize, h: usize) -> Vec<u8> {
        let bpp = self.bd.bytes_per_sample();
        let data = &self.pic.data[plane];
        let mut out = Vec::with_capacity(w * h * bpp);
        for row in 0..h {
            let start = self.pic.off(plane, x, y + row);
            out.extend_from_slice(&data[start..start + w * bpp]);
        }
        out
    }

    fn pal_bytes(&self, plane: usize) -> [u8; 48] {
        let mut out = [0u8; 48];
        let bpp = self.bd.bytes_per_sample();
        for (i, &v) in self.pal[plane].iter().enumerate() {
            // 8-bit'te `pal_pred` paleti **bayt** olarak okur (`pal[i]`), 16-bit'te
            // `u16` (`ipred_tmpl.c:723-735`, `PIXEL`). Her düzlem 16 baytlık
            // yuvaya yazılır; 8-bit'te yalnız ilk 8 baytı doludur.
            let dst = plane * 16 + i * bpp;
            // `bpp` çalışma zamanı değeri: `copy_from_slice` her girdide `memcpy` çağrısıydı.
            if bpp == 1 {
                out[dst] = v.to_le_bytes()[0];
            } else {
                out[dst..dst + 2].copy_from_slice(&v.to_le_bytes());
            }
        }
        out
    }

    /// Hızlı intra katsayı çözüm yolu (`!b.skip && !trace && !probe`).
    #[allow(clippy::too_many_arguments)]
    fn decode_tx_coefs_fast(
        &mut self,
        msac: &mut MsacContext<'_>,
        cdf: &mut CdfContext,
        ctx: &TxLoopCtx,
        dst_off: usize,
        bx: usize,
        by: usize,
    ) -> Result<()> {
        if self.pass != 0 {
            return self.tx_coefs_fast_iki(msac, cdf, ctx, dst_off, bx, by);
        }
        let bx4 = bx & 31;
        let by4 = by & 31;
        let ai = bx >> 5;
        let plane = ctx.plane as usize;
        let chroma = plane != 0;
        let t_dim = &t::TXFM_DIMENSIONS[ctx.tx as usize];
        let (txw, txh) = (usize::from(t_dim[0]), usize::from(t_dim[1]));
        let (ctw, cth, cbx4, cby4) = if chroma {
            (
                txw.min((self.bw - bx + self.ss_hor) >> self.ss_hor),
                txh.min((self.bh - by + self.ss_ver) >> self.ss_ver),
                chroma_ctx4(bx4, self.ss_hor),
                chroma_ctx4(by4, self.ss_ver),
            )
        } else {
            (txw.min(self.bw - bx), txh.min(self.bh - by), bx4, by4)
        };
        let (a, l): (&[u8], &[u8]) = if chroma {
            let pl = plane - 1;
            (
                &self.blocks.above[self.above_base + ai].ccoef[pl][cbx4..],
                &self.blocks.left.ccoef[pl][cby4..],
            )
        } else {
            (
                &self.blocks.above[self.above_base + ai].lcoef[bx4..],
                &self.blocks.left.lcoef[by4..],
            )
        };
        #[cfg(feature = "msac-trace")]
        crate::trace::mark("tx", plane as i32, bx as i32, by as i32, ctx.tx as i32);
        debug_assert_eq!(
            self.katsayi_env[ctx.seg_id as usize][plane].dq, self.dq[ctx.seg_id as usize][plane],
            "katsayi_env eskimiş"
        );
        let result = crate::dsp::profil_olc!(
            KatsayiCozme,
            decode_coefs(
                msac,
                cdf,
                &self.katsayi_env[ctx.seg_id as usize][plane],
                ctx.tx as u8,
                ctx.bs as u8,
                ctx.mode as u8,
                chroma,
                a,
                l,
                &mut self.scratch.cf,
                &mut self.scratch.levels,
            )
        );
        let res_ctx = result.res_ctx;
        let eob = result.eob;
        if chroma {
            let pl = plane - 1;
            let above_idx = self.above_base + ai;
            fill_small(
                &mut self.blocks.above[above_idx].ccoef[pl],
                cbx4,
                ctw,
                res_ctx,
            );
            fill_small(&mut self.blocks.left.ccoef[pl], cby4, cth, res_ctx);
        } else {
            let above_idx = self.above_base + ai;
            fill_small(&mut self.blocks.above[above_idx].lcoef, bx4, ctw, res_ctx);
            fill_small(&mut self.blocks.left.lcoef, by4, cth, res_ctx);
        }
        if eob >= 0 {
            let Some(tx_size) = TxSize::from_index(ctx.tx as usize) else {
                return Err(Error::InvalidData("geçersiz tx boyutu"));
            };
            let Some(tx_type) = TxType::from_index(usize::from(result.txtp)) else {
                return Err(Error::InvalidData("geçersiz tx türü"));
            };
            let itx = self.bdsp.itx().itxfm_add[tx_size.index()][tx_type.index()];
            let stride = self.pic.stride[plane];
            let dst = &mut self.pic.data[plane];
            crate::dsp::profil_olc!(
                ItxfmAdd,
                itx(
                    &mut dst[dst_off..],
                    stride,
                    &mut self.scratch.cf,
                    eob as usize,
                    tx_size,
                    tx_type,
                    self.bd,
                )
            );
        }
        Ok(())
    }

    /// Karo sınırlarını (4 piksel birimi) ve onlardan türeyen kenar sabitlerini kurar.
    fn karo_sinir_koy(
        &mut self,
        col_start: usize,
        col_end: usize,
        row_start: usize,
        row_end: usize,
    ) {
        self.col_start = col_start;
        self.col_end = col_end;
        self.row_start = row_start;
        self.row_end = row_end;
        self.kenar = self.kenar_sabitleri();
    }

    /// Geçerli karo sınırlarının kenar hazırlama sabitleri (`[luma, kroma]`).
    fn kenar_sabitleri(&self) -> [KenarSabit; 2] {
        core::array::from_fn(|kroma| {
            let (sx, sy) = if kroma == 0 {
                (0, 0)
            } else {
                (self.ss_hor, self.ss_ver)
            };
            KenarSabit {
                col_start: self.col_start >> sx,
                row_start: self.row_start >> sy,
                col_end: self.col_end >> sx,
                row_end: self.row_end >> sy,
                stride: self.pic.stride[kroma],
                topleft_off: 128 * self.bd.bytes_per_sample(),
                filter_edge: self.seq.intra_edge_filter,
                bd: self.bd,
            }
        })
    }

    /// Kuantalama tablosunu değiştirir ve `katsayi_env`'in ondan türeyen alanını yeniler.
    fn dq_koy(&mut self, dq: [[[u16; 2]; 3]; 8]) {
        self.dq = dq;
        for (env, dq) in self.katsayi_env.iter_mut().zip(&dq) {
            for (env, dq) in env.iter_mut().zip(dq) {
                env.dq = *dq;
            }
        }
    }

    /// Tek bir tx bloğunun katsayılarını çözer, dequant eder ve itx uygular.
    #[allow(clippy::too_many_arguments)]
    #[cold]
    #[inline(never)]
    fn decode_tx_coefs(
        &mut self,
        msac: &mut MsacContext<'_>,
        cdf: &mut CdfContext,
        bs: u8,
        b: &Av1Block,
        plane: usize,
        tx: u8,
        dst_off: usize,
        bx: usize,
        by: usize,
        trace_on: bool,
        probe_on: bool,
    ) -> Result<()> {
        let bx4 = bx & 31;
        let by4 = by & 31;
        // Kroma bağlam indeksleri kroma 4x4 birimindedir (dav1d
        // `recon_tmpl.c:831` `cbx4 = bx4 >> ss_hor`).
        let cbx4 = chroma_ctx4(bx4, self.ss_hor);
        let cby4 = chroma_ctx4(by4, self.ss_ver);
        let ai = bx >> 5;
        let chroma = plane != 0;
        let t_dim = t::TXFM_DIMENSIONS[usize::from(tx)];
        let txw = usize::from(t_dim[0]);
        let txh = usize::from(t_dim[1]);
        let (ctw, cth) = if chroma {
            (
                txw.min((self.bw - bx + self.ss_hor) >> self.ss_hor),
                txh.min((self.bh - by + self.ss_ver) >> self.ss_ver),
            )
        } else {
            (txw.min(self.bw - bx), txh.min(self.bh - by))
        };
        if b.skip {
            if chroma {
                let pl = plane - 1;
                let a_c = &mut self.blocks.above[self.above_base + ai].ccoef[pl];
                let l_c = &mut self.blocks.left.ccoef[pl];
                if ctw == 1 {
                    a_c[cbx4] = 0x40;
                } else {
                    fill_kisa(&mut a_c[cbx4..cbx4 + ctw], 0x40);
                }
                if cth == 1 {
                    l_c[cby4] = 0x40;
                } else {
                    fill_kisa(&mut l_c[cby4..cby4 + cth], 0x40);
                }
            } else {
                let a_l = &mut self.blocks.above[self.above_base + ai].lcoef;
                let l_l = &mut self.blocks.left.lcoef;
                if ctw == 1 {
                    a_l[bx4] = 0x40;
                } else {
                    fill_kisa(&mut a_l[bx4..bx4 + ctw], 0x40);
                }
                if cth == 1 {
                    l_l[by4] = 0x40;
                } else {
                    fill_kisa(&mut l_l[by4..by4 + cth], 0x40);
                }
            }
            if probe_on {
                let (px, py) = if chroma {
                    ((bx >> self.ss_hor) * 4, (by >> self.ss_ver) * 4)
                } else {
                    (bx * 4, by * 4)
                };
                let (pw, ph) = (ctw * 4, cth * 4);
                if pw > 0 && ph > 0 {
                    let pixels = self.probe_gather(plane, px, py, pw, ph);
                    let coeffs = vec![0i32; 1024];
                    let layout = match self.chroma {
                        ChromaFormat::C420 => 1,
                        ChromaFormat::C422 => 2,
                        ChromaFormat::C444 => 3,
                        ChromaFormat::Monochrome => 0,
                    };
                    probe::tx_record(
                        plane as u8,
                        self.bd.bits() as u8,
                        layout,
                        px as u32,
                        py as u32,
                        pw as u32,
                        ph as u32,
                        tx,
                        0,
                        -1,
                        px as u32,
                        py as u32,
                        &pixels,
                        &coeffs,
                        &pixels,
                    );
                }
            }
            return Ok(());
        }
        let env = self.katsayi_env[usize::from(b.seg_id)][plane];
        let y_mode_nofilt = if b.y_mode == FILTER_PRED {
            t::FILTER_MODE_TO_Y_MODE[b.y_angle.clamp(0, 4) as usize]
        } else {
            b.y_mode
        };
        let (a, l): (&[u8], &[u8]) = if chroma {
            let pl = plane - 1;
            (
                &self.blocks.above[self.above_base + ai].ccoef[pl][cbx4..],
                &self.blocks.left.ccoef[pl][cby4..],
            )
        } else {
            (
                &self.blocks.above[self.above_base + ai].lcoef[bx4..],
                &self.blocks.left.lcoef[by4..],
            )
        };
        #[cfg(feature = "msac-trace")]
        crate::trace::mark("tx", plane as i32, bx as i32, by as i32, i32::from(tx));
        let result = crate::dsp::profil_olc!(
            KatsayiCozme,
            decode_coefs(
                msac,
                cdf,
                &env,
                tx,
                bs,
                if chroma { b.uv_mode } else { y_mode_nofilt },
                chroma,
                a,
                l,
                &mut self.scratch.cf,
                &mut self.scratch.levels,
            )
        );
        let res_ctx = result.res_ctx;
        let eob = result.eob;
        let txtp = result.txtp;
        if chroma {
            let pl = plane - 1;
            let above_idx = self.above_base + ai;
            fill_small(
                &mut self.blocks.above[above_idx].ccoef[pl],
                cbx4,
                ctw,
                res_ctx,
            );
            fill_small(&mut self.blocks.left.ccoef[pl], cby4, cth, res_ctx);
        } else {
            let above_idx = self.above_base + ai;
            fill_small(&mut self.blocks.above[above_idx].lcoef, bx4, ctw, res_ctx);
            fill_small(&mut self.blocks.left.lcoef, by4, cth, res_ctx);
        }
        if eob >= 0 {
            let Some(tx_size) = TxSize::from_index(usize::from(tx)) else {
                return Err(Error::InvalidData("geçersiz tx boyutu"));
            };
            let Some(tx_type) = TxType::from_index(usize::from(txtp)) else {
                return Err(Error::InvalidData("geçersiz tx türü"));
            };
            let itx = self.bdsp.itx().itxfm_add[tx_size.index()][tx_type.index()];
            if !trace_on && !probe_on {
                let stride = self.pic.stride[plane];
                let dst = &mut self.pic.data[plane];
                crate::dsp::profil_olc!(
                    ItxfmAdd,
                    itx(
                        &mut dst[dst_off..],
                        stride,
                        &mut self.scratch.cf,
                        eob as usize,
                        tx_size,
                        tx_type,
                        self.bd,
                    )
                );
                return Ok(());
            }
            let (px, py) = if chroma {
                ((bx >> self.ss_hor) * 4, (by >> self.ss_ver) * 4)
            } else {
                (bx * 4, by * 4)
            };
            let (pw, ph) = (ctw * 4, cth * 4);
            // Intra katsayı yolu da `T` satırı yazar (dav1d `itx` trambolini
            // bütün `itxfm_add` çağrılarını görür; Rust önceden yalnız inter
            // dalı izliyordu).
            if dsp_trace().on {
                let dim = &t::TXFM_DIMENSIONS[usize::from(tx)];
                let n = (usize::from(dim[0]) * 4).min(32) * (usize::from(dim[1]) * 4).min(32);
                itx_trace_line(
                    self.frame_no,
                    plane,
                    px,
                    py,
                    tx,
                    txtp,
                    eob,
                    if self.bd.bytes_per_sample() > 1 {
                        16
                    } else {
                        8
                    },
                    n,
                    self.bd.max_sample(),
                    &self.scratch.cf,
                );
            }
            // Yeniden oynatma probu: itx **öncesi** hedef ve katsayılar.
            let before = if probe::enabled() {
                Some(self.probe_gather(plane, px, py, pw, ph))
            } else {
                None
            };
            let coeffs = if probe::enabled() {
                Some(self.scratch.cf.clone())
            } else {
                None
            };
            let stride = self.pic.stride[plane];
            let dst = &mut self.pic.data[plane];
            crate::dsp::profil_olc!(
                ItxfmAdd,
                itx(
                    &mut dst[dst_off..],
                    stride,
                    &mut self.scratch.cf,
                    eob as usize,
                    tx_size,
                    tx_type,
                    self.bd,
                )
            );
            if let (Some(before), Some(coeffs)) = (before, coeffs) {
                let after = self.probe_gather(plane, px, py, pw, ph);
                let layout = match self.chroma {
                    ChromaFormat::C420 => 1,
                    ChromaFormat::C422 => 2,
                    ChromaFormat::C444 => 3,
                    ChromaFormat::Monochrome => 0,
                };
                probe::tx_record(
                    plane as u8,
                    self.bd.bits() as u8,
                    layout,
                    px as u32,
                    py as u32,
                    pw as u32,
                    ph as u32,
                    tx,
                    txtp,
                    eob,
                    ((dst_off % stride) / self.bd.bytes_per_sample()) as u32,
                    (dst_off / stride) as u32,
                    &before,
                    &coeffs,
                    &after,
                );
            }
        } else if probe_on {
            // Atlanan blok: itx yok, hedef = nihai piksel (eob = -1).
            let (px, py) = if chroma {
                ((bx >> self.ss_hor) * 4, (by >> self.ss_ver) * 4)
            } else {
                (bx * 4, by * 4)
            };
            let (pw, ph) = (ctw * 4, cth * 4);
            if pw > 0 && ph > 0 {
                let pixels = self.probe_gather(plane, px, py, pw, ph);
                let coeffs = vec![0i32; 1024];
                let layout = match self.chroma {
                    ChromaFormat::C420 => 1,
                    ChromaFormat::C422 => 2,
                    ChromaFormat::C444 => 3,
                    ChromaFormat::Monochrome => 0,
                };
                probe::tx_record(
                    plane as u8,
                    self.bd.bits() as u8,
                    layout,
                    px as u32,
                    py as u32,
                    pw as u32,
                    ph as u32,
                    tx,
                    txtp,
                    -1,
                    px as u32,
                    py as u32,
                    &pixels,
                    &coeffs,
                    &pixels,
                );
            }
        }
        Ok(())
    }

    /// `read_pal_plane` (`recon_tmpl.c:2172-2277`).
    #[allow(clippy::too_many_arguments, clippy::needless_range_loop)]
    fn read_pal_plane(
        &mut self,
        msac: &mut MsacContext<'_>,
        cdf: &mut CdfContext,
        pl: usize,
        sz_ctx: usize,
        bx4: usize,
        by4: usize,
        b: &mut Av1Block,
    ) -> Result<()> {
        let ai = self.bx >> 5;
        let row = layout::CDF_m + layout::MODE_pal_sz + (pl * 7 + sz_ctx) * 8;
        let pal_sz = msac.decode_symbol_adapt(&mut cdf.cells_mut()[row..], 6) + 2;
        b.pal_sz[pl] = pal_sz as u8;
        let l_cache = if pl > 0 {
            usize::from(self.blocks.left_pal_uv_sz[by4])
        } else {
            usize::from(self.blocks.left.pal_sz[by4])
        };
        let a_cache = if by4 & 15 != 0 {
            if pl > 0 {
                usize::from(self.blocks.above_pal_uv_sz[self.above_base + ai][bx4])
            } else {
                usize::from(self.blocks.above[self.above_base + ai].pal_sz[bx4])
            }
        } else {
            0
        };
        let l = self.blocks.left_pal[by4][pl];
        let a = self.blocks.above_pal[self.above_base + ai][bx4][pl];
        let mut cache = [0u16; 16];
        let mut n_cache = 0usize;
        let mut li = 0usize;
        let mut ai_x = 0usize;
        while li < l_cache && ai_x < a_cache {
            if l[li] < a[ai_x] {
                if n_cache == 0 || cache[n_cache - 1] != l[li] {
                    cache[n_cache] = l[li];
                    n_cache += 1;
                }
                li += 1;
            } else {
                if a[ai_x] == l[li] {
                    li += 1;
                }
                if n_cache == 0 || cache[n_cache - 1] != a[ai_x] {
                    cache[n_cache] = a[ai_x];
                    n_cache += 1;
                }
                ai_x += 1;
            }
        }
        while li < l_cache {
            if n_cache == 0 || cache[n_cache - 1] != l[li] {
                cache[n_cache] = l[li];
                n_cache += 1;
            }
            li += 1;
        }
        while ai_x < a_cache {
            if n_cache == 0 || cache[n_cache - 1] != a[ai_x] {
                cache[n_cache] = a[ai_x];
                n_cache += 1;
            }
            ai_x += 1;
        }
        let mut used_cache = [0u16; 8];
        let mut n_used = 0usize;
        for n in 0..n_cache {
            if n_used < pal_sz && msac.decode_bool_equi() != 0 {
                used_cache[n_used] = cache[n];
                n_used += 1;
            }
        }
        let mut pal = [0u16; 8];
        if n_used < pal_sz {
            let bpc = self.bd.bits();
            let mut idx = n_used;
            let mut prev = msac.decode_bools(bpc) as i32;
            pal[idx] = prev as u16;
            idx += 1;
            if idx < pal_sz {
                let mut bits = bpc as i32 - 3 + msac.decode_bools(2) as i32;
                let max = (1i32 << bpc) - 1;
                while idx < pal_sz {
                    let delta = msac.decode_bools(bits as u32) as i32;
                    let bump = i32::from(pl == 0);
                    prev = (prev + delta + bump).min(max);
                    pal[idx] = prev as u16;
                    idx += 1;
                    if prev + bump >= max {
                        while idx < pal_sz {
                            pal[idx] = max as u16;
                            idx += 1;
                        }
                        break;
                    }
                    bits = bits.min(1 + ulog2((max - prev - bump) as u32) as i32);
                }
            }
            let new_entries = pal;
            let mut n = 0usize;
            let mut m = n_used;
            for i in 0..pal_sz {
                if n < n_used && (m >= pal_sz || used_cache[n] <= new_entries[m]) {
                    pal[i] = used_cache[n];
                    n += 1;
                } else {
                    pal[i] = new_entries[m];
                    m += 1;
                }
            }
        } else {
            pal[..n_used].copy_from_slice(&used_cache[..n_used]);
        }
        self.pal[pl] = pal;
        Ok(())
    }

    /// `read_pal_uv` (`recon_tmpl.c:2278-2310`).
    #[allow(clippy::needless_range_loop)]
    fn read_pal_uv(
        &mut self,
        msac: &mut MsacContext<'_>,
        cdf: &mut CdfContext,
        sz_ctx: usize,
        bx4: usize,
        by4: usize,
        b: &mut Av1Block,
    ) -> Result<()> {
        self.read_pal_plane(msac, cdf, 1, sz_ctx, bx4, by4, b)?;
        let bpc = self.bd.bits();
        let pal_sz = usize::from(b.pal_sz[1]);
        let mut v = [0u16; 8];
        if msac.decode_bool_equi() != 0 {
            let bits = bpc as i32 - 4 + msac.decode_bools(2) as i32;
            let mut prev = msac.decode_bools(bpc) as i32;
            v[0] = prev as u16;
            let max = (1i32 << bpc) - 1;
            for i in 1..pal_sz {
                let mut delta = msac.decode_bools(bits as u32) as i32;
                if delta != 0 && msac.decode_bool_equi() != 0 {
                    delta = -delta;
                }
                prev = (prev + delta) & max;
                v[i] = prev as u16;
            }
        } else {
            for i in 0..pal_sz {
                v[i] = msac.decode_bools(bpc) as u16;
            }
        }
        self.pal[2] = v;
        Ok(())
    }

    /// `read_pal_indices` (`decode.c:414-443`).
    #[allow(clippy::too_many_arguments)]
    fn read_pal_indices(
        &mut self,
        msac: &mut MsacContext<'_>,
        cdf: &mut CdfContext,
        pal_sz: usize,
        pl: usize,
        w4: usize,
        h4: usize,
        bw4: usize,
        bh4: usize,
    ) -> Result<()> {
        let stride = bw4 * 4;
        let first = msac.decode_uniform(pal_sz as u32) as u8;
        let mut pal_tmp = core::mem::take(&mut self.scratch.pal_tmp);
        pal_tmp[0] = first;
        let cm_base = layout::CDF_m + layout::MODE_color_map + ((pl * 7 + pal_sz - 2) * 5) * 8;
        let cells = &mut cdf.cells_mut()[cm_base..cm_base + 5 * 8];
        palet::indeksleri_coz(msac, cells, &mut pal_tmp, pal_sz, w4 * 4, h4 * 4, stride);
        let pal_dsp = self.dsp.pal();
        let (bw, bh, w, h) = (bw4 * 4, bh4 * 4, w4 * 4, h4 * 4);
        if pl == 0 {
            let mut dst = core::mem::take(&mut self.scratch.pal_idx_y);
            crate::dsp::profil_olc!(
                PalIdxFinish,
                (pal_dsp.pal_idx_finish)(&mut dst, &pal_tmp, bw, bh, w, h)
            );
            self.scratch.pal_idx_y = dst;
        } else {
            let mut dst = core::mem::take(&mut self.scratch.pal_idx_uv);
            crate::dsp::profil_olc!(
                PalIdxFinish,
                (pal_dsp.pal_idx_finish)(&mut dst, &pal_tmp, bw, bh, w, h)
            );
            self.scratch.pal_idx_uv = dst;
        }
        self.scratch.pal_tmp = pal_tmp;
        Ok(())
    }
}

/// Intrabc + refmvs yolu — S2b.5.
///
/// ## Kaynak eşlemesi (dav1d @ `99f3354`, salt-okunur)
///
/// | Kural | dav1d satırı |
/// |---|---|
/// | intrabc bayrağı | `decode.c:1047-1048` |
/// | dv öngörüsü / varsayılan dv | `decode.c:1271-1291` |
/// | `read_mv_residual` (tamsayı hassasiyet) | `decode.c:78-120`, `:1293-1294` |
/// | dv kırpma (tile + SB) | `decode.c:1296-1348` |
/// | `read_vartx_tree` / `read_tx_tree` | `decode.c:120-200`, `:445-492`, `:1356` |
/// | `recon_b_inter` (bilinear MC) | `recon_tmpl.c:1557-1620`, `:1584-1593` |
/// | `mc()` (emu_edge + bilinear) | `recon_tmpl.c:938-1048` |
/// | `read_coef_tree` (inter) | `recon_tmpl.c:731-822` |
/// | `decode_coefs` inter tx türü | `recon_tmpl.c:321-412` |
/// | `splat_intrabc_mv` | `decode.c:530-543`, `:1366` |
impl<'a> Dec<'a> {
    /// `read_mv_component_diff` (`decode.c:69-111`) — `mv_prec = -1`
    /// (intrabc: tamsayı hassasiyet; `fp`/`hp` bitleri okunmaz).
    fn read_mv_component_diff(
        msac: &mut MsacContext<'_>,
        cdf: &mut CdfContext,
        comp_off: usize,
        mv_prec: i32,
    ) -> i32 {
        let base = crate::entropy::cdf::CDF_MV_OFFSET + comp_off;
        let sign = msac.decode_bool_adapt(&mut cdf.cells_mut()[base + layout::MVC_sign..]) as i32;
        let cl =
            msac.decode_symbol_adapt(&mut cdf.cells_mut()[base + layout::MVC_classes..], 10) as i32;
        let mut fp = 3i32;
        let mut hp = 1i32;
        let up: i32;
        if cl == 0 {
            up = msac.decode_bool_adapt(&mut cdf.cells_mut()[base + layout::MVC_class0..]) as i32;
            if mv_prec >= 0 {
                fp = msac.decode_symbol_adapt(
                    &mut cdf.cells_mut()[base + layout::MVC_class0_fp + up as usize * 4..],
                    3,
                ) as i32;
                if mv_prec > 0 {
                    hp = msac
                        .decode_bool_adapt(&mut cdf.cells_mut()[base + layout::MVC_class0_hp..])
                        as i32;
                }
            }
        } else {
            let mut u = 1i32 << cl;
            for n in 0..cl as usize {
                let bit = msac
                    .decode_bool_adapt(&mut cdf.cells_mut()[base + layout::MVC_classN + n * 2..])
                    as i32;
                u |= bit << n;
            }
            up = u;
            if mv_prec >= 0 {
                fp = msac
                    .decode_symbol_adapt(&mut cdf.cells_mut()[base + layout::MVC_classN_fp..], 3)
                    as i32;
                if mv_prec > 0 {
                    hp = msac
                        .decode_bool_adapt(&mut cdf.cells_mut()[base + layout::MVC_classN_hp..])
                        as i32;
                }
            }
        }
        let diff = ((up << 3) | (fp << 1) | hp) + 1;
        if sign != 0 { -diff } else { diff }
    }

    /// `read_mv_residual` (`decode.c:113-120`). Dönüş: `mv_joint` sembolü.
    fn read_mv_residual(
        msac: &mut MsacContext<'_>,
        cdf: &mut CdfContext,
        mv: &mut Mv,
        mv_prec: i32,
    ) -> i32 {
        let joint = msac.decode_symbol_adapt(
            &mut cdf.cells_mut()[crate::entropy::cdf::CDF_MV_OFFSET + layout::MV_joint..],
            3,
        ) as i32;
        // `enum MVJoint` (`src/levels.h:199-203`): 2 = V (y, `comp[0]`),
        // 1 = H (x, `comp[1]`). dav1d `decode.c:113-120` **önce** dikey
        // bileşeni okur; sembol sırası buna bağlıdır.
        if joint & 2 != 0 {
            let d = Self::read_mv_component_diff(msac, cdf, layout::MV_comp, mv_prec);
            mv.y = (i32::from(mv.y) + d) as i16;
        }
        if joint & 1 != 0 {
            let d = Self::read_mv_component_diff(msac, cdf, layout::MV_comp + 64, mv_prec);
            mv.x = (i32::from(mv.x) + d) as i16;
        }
        joint
    }

    /// Intrabc blok sözdizimi + yeniden yapılandırma (`decode.c:1271-1390`).
    fn decode_intrabc(
        &mut self,
        msac: &mut MsacContext<'_>,
        cdf: &mut CdfContext,
        bs: u8,
        edge_flags: u8,
        b: &mut Av1Block,
    ) -> Result<()> {
        if dsp_trace().frame_ok(self.frame_no) {
            block_trace_line(self.frame_no, self.bx, self.by, bs, b);
        }
        let b_dim = &t::BLOCK_DIMENSIONS[usize::from(bs)];
        let bw4 = usize::from(b_dim[0]);
        let bh4 = usize::from(b_dim[1]);
        let has_chroma = self.has_chroma
            && (bw4 > self.ss_hor || self.bx & 1 != 0)
            && (bh4 > self.ss_ver || self.by & 1 != 0);
        let tile = TileBounds {
            row_start: self.row_start,
            row_end: self.row_end,
            col_start: self.col_start,
            col_end: self.col_end,
        };
        let (stack, _ncnt, _nctx, _) =
            self.refmvs
                .find([0, -1], bs, edge_flags, self.by, self.bx, tile);
        let sb128 = u32::from(self.sb128);
        let mut mv = if stack[0].mv[0].n() != 0 {
            stack[0].mv[0]
        } else if stack[1].mv[0].n() != 0 {
            stack[1].mv[0]
        } else if (self.by as isize) - ((16usize << sb128) as isize) < self.row_start as isize {
            Mv {
                y: 0,
                x: (-((512i32 << sb128) + 2048)) as i16,
            }
        } else {
            Mv {
                y: (-(512i32 << sb128)) as i16,
                x: 0,
            }
        };
        let joint = Self::read_mv_residual(msac, cdf, &mut mv, -1);
        if joint != 0 {
            self.tools.intrabc_residual += 1;
        }

        // dv kırpma (`decode.c:1296-1348`)
        let mut border_left = self.col_start as i32 * 4;
        let mut border_top = self.row_start as i32 * 4;
        if has_chroma {
            if bw4 < 2 && self.ss_hor == 1 {
                border_left += 4;
            }
            if bh4 < 2 && self.ss_ver == 1 {
                border_top += 4;
            }
        }
        let bw4i = bw4 as i32;
        let bh4i = bh4 as i32;
        let mut src_left = self.bx as i32 * 4 + (i32::from(mv.x) >> 3);
        let mut src_top = self.by as i32 * 4 + (i32::from(mv.y) >> 3);
        let mut src_right = src_left + bw4i * 4;
        let mut src_bottom = src_top + bh4i * 4;
        let border_right = ((self.col_end as i32 + (bw4i - 1)) & !(bw4i - 1)).wrapping_mul(4);
        if src_left < border_left {
            src_right += border_left - src_left;
            src_left = border_left;
        } else if src_right > border_right {
            src_left -= src_right - border_right;
            src_right = border_right;
        }
        if src_top < border_top {
            src_bottom += border_top - src_top;
            src_top = border_top;
        }
        let sb_shift = 4 + sb128;
        let sbx = ((self.bx as i32) >> sb_shift) << (sb_shift + 2);
        let sby = ((self.by as i32) >> sb_shift) << (sb_shift + 2);
        let sb_size = 1i32 << (sb_shift + 2);
        if src_bottom > sby && src_right > sbx {
            if src_top - border_top >= src_bottom - sby {
                let d = src_bottom - sby;
                src_top -= d;
                src_bottom -= d;
            } else if src_left - border_left >= src_right - sbx {
                let d = src_right - sbx;
                src_left -= d;
                src_right -= d;
            }
        }
        if src_bottom > sby + sb_size {
            let d = src_bottom - (sby + sb_size);
            src_top -= d;
            src_bottom -= d;
        }
        if src_bottom > sby && src_right > sbx {
            return Err(Error::InvalidData(
                "intrabc dv geçerli superblock ile çakışıyor",
            ));
        }
        mv = Mv {
            y: ((src_top - self.by as i32 * 4) << 3) as i16,
            x: ((src_left - self.bx as i32 * 4) << 3) as i16,
        };
        b.mv[0] = mv;
        self.read_vartx_tree(msac, cdf, bs, b)?;
        self.recon_b_inter_intrabc(msac, cdf, bs, b, mv)?;
        self.refmvs
            .splat_intrabc(self.bx, self.by, bw4, bh4, bs, mv);
        Ok(())
    }

    /// `read_tx_tree` (`decode.c:120-200`).
    #[allow(clippy::too_many_arguments)]
    fn read_tx_tree(
        &mut self,
        msac: &mut MsacContext<'_>,
        cdf: &mut CdfContext,
        bx: usize,
        by: usize,
        from: u8,
        depth: usize,
        masks: &mut [u16; 2],
        x_off: usize,
        y_off: usize,
    ) {
        let dim = &t::TXFM_DIMENSIONS[usize::from(from)];
        let (txw, txh) = (dim[2], dim[3]);
        let bx4 = bx & 31;
        let by4 = by & 31;
        let ai = bx >> 5;
        let mut is_split = false;
        if depth < 2 && from > TX_4X4 {
            let cat = 2 * (usize::from(TX_64X64) - usize::from(dim[5])) - depth;
            let a = usize::from(self.blocks.above[self.above_base + ai].tx[bx4] < txw as i8);
            let l = usize::from(self.blocks.left.tx[by4] < txh as i8);
            let row = layout::CDF_m + layout::MODE_txpart + (cat * 3 + a + l) * 2;
            is_split = msac.decode_bool_adapt(&mut cdf.cells_mut()[row..]) != 0;
            if is_split {
                masks[depth] |= 1 << (y_off * 4 + x_off);
            }
        }
        if is_split && dim[5] > 1 {
            let sub = dim[6];
            let sub_dim = &t::TXFM_DIMENSIONS[usize::from(sub)];
            let txsw = usize::from(sub_dim[0]);
            let txsh = usize::from(sub_dim[1]);
            self.read_tx_tree(
                msac,
                cdf,
                bx,
                by,
                sub,
                depth + 1,
                masks,
                x_off * 2,
                y_off * 2,
            );
            if txw >= txh && bx + txsw < self.bw {
                self.read_tx_tree(
                    msac,
                    cdf,
                    bx + txsw,
                    by,
                    sub,
                    depth + 1,
                    masks,
                    x_off * 2 + 1,
                    y_off * 2,
                );
            }
            if txh >= txw && by + txsh < self.bh {
                self.read_tx_tree(
                    msac,
                    cdf,
                    bx,
                    by + txsh,
                    sub,
                    depth + 1,
                    masks,
                    x_off * 2,
                    y_off * 2 + 1,
                );
                if txw >= txh && bx + txsw < self.bw {
                    self.read_tx_tree(
                        msac,
                        cdf,
                        bx + txsw,
                        by + txsh,
                        sub,
                        depth + 1,
                        masks,
                        x_off * 2 + 1,
                        y_off * 2 + 1,
                    );
                }
            }
        } else {
            let valw = if is_split { TX_4X4 } else { txw };
            let valh = if is_split { TX_4X4 } else { txh };
            let nw = 1usize << dim[2];
            let nh = 1usize << dim[3];
            let above_idx = self.above_base + ai;
            fill_small(&mut self.blocks.above[above_idx].tx, bx4, nw, valw as i8);
            fill_small(&mut self.blocks.left.tx, by4, nh, valh as i8);
        }
    }

    /// `read_vartx_tree` (`decode.c:445-492`).
    fn read_vartx_tree(
        &mut self,
        msac: &mut MsacContext<'_>,
        cdf: &mut CdfContext,
        bs: u8,
        b: &mut Av1Block,
    ) -> Result<()> {
        let b_dim = &t::BLOCK_DIMENSIONS[usize::from(bs)];
        let bw4 = usize::from(b_dim[0]);
        let bh4 = usize::from(b_dim[1]);
        let bx4 = self.bx & 31;
        let by4 = self.by & 31;
        let ai = self.bx >> 5;
        let layout_idx = match self.chroma {
            ChromaFormat::C420 => 1,
            ChromaFormat::C422 => 2,
            ChromaFormat::C444 => 3,
            ChromaFormat::Monochrome => 0,
        };
        b.max_ytx = t::MAX_TXFM_SIZE_FOR_BS[usize::from(bs)][0];
        let switchable = self.hdr.txfm_mode == TxfmMode::Switchable;
        if !b.skip && (self.hdr.segmentation.lossless[usize::from(b.seg_id)] || b.max_ytx == TX_4X4)
        {
            b.max_ytx = TX_4X4;
            b.uvtx = TX_4X4;
            if switchable {
                let nw = 1usize << b_dim[2];
                let nh = 1usize << b_dim[3];
                let above_idx = self.above_base + ai;
                fill_small(&mut self.blocks.above[above_idx].tx, bx4, nw, TX_4X4 as i8);
                fill_small(&mut self.blocks.left.tx, by4, nh, TX_4X4 as i8);
            }
        } else if !switchable || b.skip {
            if switchable {
                let above_idx = self.above_base + ai;
                fill_pow2(
                    &mut self.blocks.above[above_idx].tx,
                    bx4,
                    usize::from(b_dim[2]),
                    b_dim[2] as i8,
                );
                fill_pow2(
                    &mut self.blocks.left.tx,
                    by4,
                    usize::from(b_dim[3]),
                    b_dim[3] as i8,
                );
            }
            b.uvtx = t::MAX_TXFM_SIZE_FOR_BS[usize::from(bs)][layout_idx];
        } else {
            let ytx = &t::TXFM_DIMENSIONS[usize::from(b.max_ytx)];
            let (step_w, step_h) = (usize::from(ytx[0]), usize::from(ytx[1]));
            let mut masks = [0u16; 2];
            let mut y = 0usize;
            let mut y_off = 0usize;
            while y < bh4 {
                let mut x = 0usize;
                let mut x_off = 0usize;
                while x < bw4 {
                    self.read_tx_tree(
                        msac,
                        cdf,
                        self.bx + x,
                        self.by + y,
                        b.max_ytx,
                        0,
                        &mut masks,
                        x_off,
                        y_off,
                    );
                    x += step_w;
                    x_off += 1;
                }
                y += step_h;
                y_off += 1;
            }
            b.tx_split = masks;
            b.uvtx = t::MAX_TXFM_SIZE_FOR_BS[usize::from(bs)][layout_idx];
        }
        Ok(())
    }

    /// `mc()` intrabc dalı (`recon_tmpl.c:938-1048`). Tam piksel ve pencere
    /// içindeyse düzlem içinde doğrudan, değilse `emu_edge` üzerinden kopyalanır.
    #[allow(clippy::too_many_arguments)]
    fn intrabc_mc_plane(
        &mut self,
        plane: usize,
        bw4: usize,
        bh4: usize,
        bx: usize,
        by: usize,
        mv: Mv,
    ) {
        let ss_hor = if plane != 0 { self.ss_hor } else { 0 };
        let ss_ver = if plane != 0 { self.ss_ver } else { 0 };
        let h_mul = 4 >> ss_hor;
        let v_mul = 4 >> ss_ver;
        let mx = i32::from(mv.x) & (15 >> u32::from(ss_hor == 0));
        let my = i32::from(mv.y) & (15 >> u32::from(ss_ver == 0));
        let dx = bx as i32 * h_mul as i32 + (i32::from(mv.x) >> (3 + ss_hor));
        let dy = by as i32 * v_mul as i32 + (i32::from(mv.y) >> (3 + ss_ver));
        let w = self.pic.alloc_w.min(self.bw * 4) >> ss_hor;
        let h = self.pic.alloc_h.min(self.bh * 4) >> ss_ver;
        let pw = bw4 * h_mul;
        let ph = bh4 * v_mul;
        let mxn = usize::from(mx != 0);
        let myn = usize::from(my != 0);
        let _ = (mxn, myn);
        let bpp = self.bd.bytes_per_sample();
        let stride = self.pic.stride[plane];
        let bd = self.bd;
        let bmax = bd.max_sample() as u16;
        let mc = self.bdsp.mc();
        let dst_off = self.pic.off(plane, bx * h_mul, by * v_mul);
        let trace_on = dsp_trace().frame_ok(self.frame_no);
        // dav1d `mc()` intrabc dalı (`recon_tmpl.c:974-990`): `emu_edge` yalnız
        // kaynak pencere kare dışına taşarken çağrılır. Tamponlu yol her
        // zaman emu kullanır; iz bu yüzden **dav1d koşulunu** izler.
        let mxn = i32::from(mx != 0);
        let myn = i32::from(my != 0);
        let emu_c = dx < 3 * mxn
            || dy < 3 * myn
            || dx + pw as i32 + 4 * mxn > w as i32
            || dy + ph as i32 + 4 * myn > h as i32;
        let (emu_bw, emu_bh) = (pw + 7 * mxn as usize, ph + 7 * myn as usize);
        let (emu_x, emu_y) = (dx - 3 * mxn, dy - 3 * myn);
        let (emu_hoff, emu_voff) = ((3 - 3 * mxn) as usize, (3 - 3 * myn) as usize);
        // İz açıkken tamponlu yol kalır: iz satırı emu tamponunu özetler.
        if mx == 0 && my == 0 && !emu_c && !trace_on {
            // `emu_c` yanlışken `dx`, `dy` eksi olamaz.
            let (sx, sy) = (dx as usize, dy as usize);
            let (x0, y0) = (bx * h_mul, by * v_mul);
            // Çakışmada tamponlu yol kaynağın tümünü yazmadan önce okur; satır sırası bunu vermez.
            let ayrik = sx + pw <= x0 || sx >= x0 + pw || sy + ph <= y0 || sy >= y0 + ph;
            if ayrik && sx >= self.pic.x_base[plane] && sy >= self.pic.y_base[plane] {
                let src_off = self.pic.off(plane, sx, sy);
                let data = &mut self.pic.data[plane];
                if duzlem_ici_kopya(data, src_off, dst_off, stride, pw * bpp, ph) {
                    return;
                }
            }
        }
        let mut buf = core::mem::take(&mut self.scratch.emu_edge);
        // Rust MC sözleşmesi (`dsp/scalar/mc.rs:150-157`, `:589`): `src`
        // **dolgu hücresini** (blok başlangıcının −3 satır/−3 sütunu)
        // gösterir. `emu_edge` tamponunun (0,0) hücresi tam olarak
        // `(dx-3, dy-3)`'tür, yani dolgu hücresidir: `ref_off` **0** olmalı.
        // T33'te burada `(192*3+3)*bpp` kullanılıyordu ve çekirdek kendi
        // −3'ünü eklediği için kaynak **(+3,+3) kayıyordu** (ilk intrabc
        // bloğu `test10103` kare 0: dav1d kaynağı (25,0), Rust (28,3)).
        let xb = self.pic.x_base[plane];
        let yb = self.pic.y_base[plane];
        crate::dsp::profil_olc!(
            McEmuEdge,
            (mc.emu_edge)(
                pw + 7,
                ph + 7,
                w - xb,
                h - yb,
                dx - 3 - xb as i32,
                dy - 3 - yb as i32,
                &mut buf,
                192 * bpp,
                &self.pic.data[plane],
                stride,
                bd,
                bmax,
            )
        );
        let ref_off = 0;
        let src_stride = 192 * bpp;
        let mxx = (mx << u32::from(ss_hor == 0)) as u8;
        let myy = (my << u32::from(ss_ver == 0)) as u8;
        let dst = &mut self.pic.data[plane];
        crate::dsp::profil_olc!(
            McMc,
            (mc.mc[9])(
                &mut dst[dst_off..],
                stride,
                &buf[ref_off..],
                src_stride,
                pw,
                ph,
                mxx,
                myy,
                bd,
                bmax,
            )
        );
        if trace_on {
            // dav1d intrabc'de `mc[FILTER_2D_BILINEAR]` çağrısını `D` satırıyla
            // izler; kaynak `cur`/emu olduğu için yuva 255'tir.
            let hash = pred_hash(&self.pic.data[plane], dst_off, stride, pw, ph, bpp);
            mc_trace_line(
                self.frame_no,
                "mc",
                9,
                self.bx,
                self.by,
                pw,
                ph,
                i32::from(mxx),
                i32::from(myy),
                0,
                0,
                255,
                0,
                0,
                hash,
            );
            if emu_c {
                let off = emu_hoff * bpp + emu_voff * src_stride;
                let hash = pred_hash(&buf, off, src_stride, emu_bw, emu_bh, bpp);
                emu_trace_line(
                    self.frame_no,
                    self.bx,
                    self.by,
                    emu_bw,
                    emu_bh,
                    w,
                    h,
                    emu_x,
                    emu_y,
                    hash,
                );
            }
        }
        self.scratch.emu_edge = buf;
    }

    /// `dav1d_recon_b_inter` intrabc dalı (`recon_tmpl.c:1557-1620`,
    /// `:1960-2180`).
    ///
    /// `mv` = `b.mv[0]`; değerle verilir: iki yarımı ayrı yazılan `b.mv[0]`'ın hemen
    /// 4 baytla geri okunması saklama iletimini bozar.
    fn recon_b_inter_intrabc(
        &mut self,
        msac: &mut MsacContext<'_>,
        cdf: &mut CdfContext,
        bs: u8,
        b: &mut Av1Block,
        mv: Mv,
    ) -> Result<()> {
        let b_dim = &t::BLOCK_DIMENSIONS[usize::from(bs)];
        let bw4 = usize::from(b_dim[0]);
        let bh4 = usize::from(b_dim[1]);
        let ss_hor = self.ss_hor;
        let ss_ver = self.ss_ver;
        let w4 = bw4.min(self.bw - self.bx);
        let h4 = bh4.min(self.bh - self.by);
        let cw4 = (w4 + ss_hor) >> ss_hor;
        let ch4 = (h4 + ss_ver) >> ss_ver;
        let _ = (cw4, ch4);
        let has_chroma = self.has_chroma
            && (bw4 > ss_hor || self.bx & 1 != 0)
            && (bh4 > ss_ver || self.by & 1 != 0);

        if self.pass == 1 {
            self.p1_kayit(iki_gecis::KIND_INTRABC, bs, 0, b)?;
            return self.recon_b_inter_coefs(msac, cdf, bs, b);
        }
        // --- tahmin -------------------------------------------------------
        self.intrabc_mc_plane(0, bw4, bh4, self.bx, self.by, mv);
        if has_chroma {
            let cbw4 = bw4 << usize::from(bw4 == ss_hor);
            let cbh4 = bh4 << usize::from(bh4 == ss_ver);
            for pl in 1..3 {
                self.intrabc_mc_plane(pl, cbw4, cbh4, self.bx & !ss_hor, self.by & !ss_ver, mv);
            }
        }
        self.recon_b_inter_coefs(msac, cdf, bs, b)
    }

    /// Inter blok katsayıları + itx (`recon_tmpl.c:1880-2040`).
    fn recon_b_inter_coefs(
        &mut self,
        msac: &mut MsacContext<'_>,
        cdf: &mut CdfContext,
        bs: u8,
        b: &Av1Block,
    ) -> Result<()> {
        let b_dim = &t::BLOCK_DIMENSIONS[usize::from(bs)];
        let bw4 = usize::from(b_dim[0]);
        let bh4 = usize::from(b_dim[1]);
        let ss_hor = self.ss_hor;
        let ss_ver = self.ss_ver;
        let w4 = bw4.min(self.bw - self.bx);
        let h4 = bh4.min(self.bh - self.by);
        let cw4 = (w4 + ss_hor) >> ss_hor;
        let ch4 = (h4 + ss_ver) >> ss_ver;
        let _ = (cw4, ch4);
        let has_chroma = self.has_chroma
            && (bw4 > ss_hor || self.bx & 1 != 0)
            && (bh4 > ss_ver || self.by & 1 != 0);
        if b.skip {
            let bx4 = self.bx & 31;
            let by4 = self.by & 31;
            let ai = self.bx >> 5;
            let above_idx = self.above_base + ai;
            fill_pow2(
                &mut self.blocks.above[above_idx].lcoef,
                bx4,
                usize::from(b_dim[2]),
                0x40,
            );
            fill_pow2(
                &mut self.blocks.left.lcoef,
                by4,
                usize::from(b_dim[3]),
                0x40,
            );
            if has_chroma {
                let cbx4 = bx4 >> ss_hor;
                let cby4 = by4 >> ss_ver;
                let cw2 = usize::from(b_dim[2]).saturating_sub(ss_hor);
                let ch2 = usize::from(b_dim[3]).saturating_sub(ss_ver);
                for pl in 0..2 {
                    fill_pow2(&mut self.blocks.above[above_idx].ccoef[pl], cbx4, cw2, 0x40);
                    fill_pow2(&mut self.blocks.left.ccoef[pl], cby4, ch2, 0x40);
                }
            }
            return Ok(());
        }

        let ytx = t::TXFM_DIMENSIONS[usize::from(b.max_ytx)];
        let uvtx = t::TXFM_DIMENSIONS[usize::from(b.uvtx)];
        let (ytx_w, ytx_h) = (usize::from(ytx[0]), usize::from(ytx[1]));
        let (uvtx_w, uvtx_h) = (usize::from(uvtx[0]), usize::from(uvtx[1]));
        let tx_split = b.tx_split;
        let bx0 = self.bx;
        let by0 = self.by;
        // Katsayı çevresi blok başına bir kez kopyalanır; yaprakta yalnız kroma `txtp_hint`
        // yamalanır.
        let mut envler = self.katsayi_env[usize::from(b.seg_id)];
        for env in &mut envler {
            env.inter = true;
        }

        // `txtp_map` yalnız kroma varken okunur (`recon_tmpl.c:795-801`);
        // her `[init_y..sub_h4, init_x..sub_w4]` alt-bloğunda luma `read_coef_tree`
        // ilgili hücreleri kroma döngüsünden hemen önce eksiksiz yazar.

        let mut init_y = 0usize;
        while init_y < bh4 {
            let sub_h4 = h4.min(init_y + 16);
            let mut init_x = 0usize;
            while init_x < bw4 {
                let sub_w4 = w4.min(init_x + 16);
                // --- luma katsayıları -------------------------------------
                let mut y_off = usize::from(init_y != 0);
                let mut y = init_y;
                while y < sub_h4 {
                    let mut x_off = usize::from(init_x != 0);
                    let mut x = init_x;
                    while x < sub_w4 {
                        let dst_off = self.pic.off(0, (bx0 + x) * 4, (by0 + y) * 4);
                        self.read_coef_tree(
                            msac,
                            cdf,
                            &mut envler[0],
                            bs,
                            b,
                            b.max_ytx,
                            0,
                            tx_split,
                            x_off,
                            y_off,
                            bx0 + x,
                            by0 + y,
                            dst_off,
                        )?;
                        x += ytx_w;
                        x_off += 1;
                    }
                    y += ytx_h;
                    y_off += 1;
                }
                // --- kroma katsayıları ------------------------------------
                if has_chroma {
                    for pl in 0..2 {
                        let plane = 1 + pl;
                        let mut y = init_y >> ss_ver;
                        let yend = ch4.min((init_y + 16) >> ss_ver);
                        while y < yend {
                            let mut x = init_x >> ss_hor;
                            let xend = cw4.min((init_x + 16) >> ss_hor);
                            while x < xend {
                                let luma_x = bx0 + (x << ss_hor);
                                let luma_y = by0 + (y << ss_ver);
                                let hint =
                                    self.scratch.txtp_map[(luma_y & 31) * 32 + (luma_x & 31)];
                                let dst_off = self.pic.off(
                                    plane,
                                    ((bx0 >> ss_hor) + x) * 4,
                                    ((by0 >> ss_ver) + y) * 4,
                                );
                                self.decode_inter_leaf(
                                    msac,
                                    cdf,
                                    &mut envler[plane],
                                    bs,
                                    b,
                                    plane,
                                    b.uvtx,
                                    dst_off,
                                    bx0 + (x << ss_hor),
                                    by0 + (y << ss_ver),
                                    hint,
                                )?;
                                x += uvtx_w;
                            }
                            y += uvtx_h;
                        }
                    }
                }
                init_x += 16;
            }
            init_y += 16;
        }
        Ok(())
    }

    /// `read_coef_tree` (`recon_tmpl.c:731-822`) — inter (intrabc) yol.
    #[allow(clippy::too_many_arguments)]
    fn read_coef_tree(
        &mut self,
        msac: &mut MsacContext<'_>,
        cdf: &mut CdfContext,
        env: &mut CoefEnv,
        bs: u8,
        b: &Av1Block,
        ytx: u8,
        depth: usize,
        tx_split: [u16; 2],
        x_off: usize,
        y_off: usize,
        bx: usize,
        by: usize,
        dst_off: usize,
    ) -> Result<()> {
        let dim = &t::TXFM_DIMENSIONS[usize::from(ytx)];
        let (txw, txh) = (dim[2], dim[3]);
        // dav1d `recon_tmpl.c:743-747`: kaydırma yalnız `tx_split[depth]`
        // sıfırdan farklıyken değerlendirilir; `y_off` 3'ü aşabilir
        // (kayıpsız bloklarda TX_4X4 bölünemez). Bit 0..5 dışı daima 0'dır.
        let bit = y_off * 4 + x_off;
        if depth < 2 && bit < 16 && tx_split[depth] & (1 << bit) != 0 {
            let sub = dim[6];
            let sub_dim = &t::TXFM_DIMENSIONS[usize::from(sub)];
            let txsw = usize::from(sub_dim[0]);
            let txsh = usize::from(sub_dim[1]);
            self.read_coef_tree(
                msac,
                cdf,
                env,
                bs,
                b,
                sub,
                depth + 1,
                tx_split,
                x_off * 2,
                y_off * 2,
                bx,
                by,
                dst_off,
            )?;
            if txw >= txh && bx + txsw < self.bw {
                self.read_coef_tree(
                    msac,
                    cdf,
                    env,
                    bs,
                    b,
                    sub,
                    depth + 1,
                    tx_split,
                    x_off * 2 + 1,
                    y_off * 2,
                    bx + txsw,
                    by,
                    dst_off + txsw * 4 * self.bd.bytes_per_sample(),
                )?;
            }
            if txh >= txw && by + txsh < self.bh {
                self.read_coef_tree(
                    msac,
                    cdf,
                    env,
                    bs,
                    b,
                    sub,
                    depth + 1,
                    tx_split,
                    x_off * 2,
                    y_off * 2 + 1,
                    bx,
                    by + txsh,
                    dst_off + txsh * 4 * self.pic.stride[0],
                )?;
                if txw >= txh && bx + txsw < self.bw {
                    self.read_coef_tree(
                        msac,
                        cdf,
                        env,
                        bs,
                        b,
                        sub,
                        depth + 1,
                        tx_split,
                        x_off * 2 + 1,
                        y_off * 2 + 1,
                        bx + txsw,
                        by + txsh,
                        dst_off
                            + txsw * 4 * self.bd.bytes_per_sample()
                            + txsh * 4 * self.pic.stride[0],
                    )?;
                }
            }
            return Ok(());
        }
        let (_eob, txtp) =
            self.decode_inter_leaf(msac, cdf, env, bs, b, 0, ytx, dst_off, bx, by, 0)?;
        // `txtp_map` (dav1d `recon_tmpl.c:795-801`): dav1d bunu `eob`'dan
        // **bağımsız** doldurur — `decode_coefs` atlanan blokta da `txtp`
        // yazar (`lossless ? WHT_WHT : DCT_DCT`). Kroma `txtp` ipucu bu
        // haritadan okunur; eob'a koşullamak 4:2:0/4:2:2 intrabc
        // karelerinde kroma tx türünü kaydırır (T33).
        if self.has_chroma {
            let bx4 = bx & 31;
            let by4 = by & 31;
            let tw = 1usize << dim[2];
            let th = 1usize << dim[3];
            if tw == 1 && th == 1 {
                self.scratch.txtp_map[by4 * 32 + bx4] = txtp;
            } else {
                for row in 0..th {
                    let base = (by4 + row) * 32 + bx4;
                    fill_kisa(&mut self.scratch.txtp_map[base..base + tw], txtp);
                }
            }
        }
        Ok(())
    }

    /// Tanılama/probe açıkken itx çağrısı (varsayılan kapalı; sık yoldan ayrı tutulur).
    #[allow(clippy::too_many_arguments)]
    #[cold]
    #[inline(never)]
    fn leaf_itx_tani(
        &mut self,
        plane: usize,
        tx: u8,
        dst_off: usize,
        bx: usize,
        by: usize,
        ctw: usize,
        cth: usize,
        eob: i32,
        txtp: u8,
        itx: crate::dsp::itx::ItxFn,
        stride: usize,
        tx_size: TxSize,
        tx_type: TxType,
    ) {
        let chroma = plane != 0;
        // Yeniden oynatma probu (intrabc/intra yol): itx öncesi hedef ve
        // katsayılar; çağrı sonrası hedef. Tanılama; varsayılan kapalı.
        let (px, py) = if chroma {
            ((bx >> self.ss_hor) * 4, (by >> self.ss_ver) * 4)
        } else {
            (bx * 4, by * 4)
        };
        if dsp_trace().on {
            let dim = &t::TXFM_DIMENSIONS[usize::from(tx)];
            let n = (usize::from(dim[0]) * 4).min(32) * (usize::from(dim[1]) * 4).min(32);
            itx_trace_line(
                self.frame_no,
                plane,
                px,
                py,
                tx,
                txtp,
                eob,
                if self.bd.bytes_per_sample() > 1 {
                    16
                } else {
                    8
                },
                n,
                self.bd.max_sample(),
                &self.scratch.cf,
            );
        }
        let (pw, ph) = (ctw * 4, cth * 4);
        let before = if probe::enabled() {
            Some(self.probe_gather(plane, px, py, pw, ph))
        } else {
            None
        };
        let coeffs = if probe::enabled() {
            Some(self.scratch.cf.clone())
        } else {
            None
        };
        let dst = &mut self.pic.data[plane];
        crate::dsp::profil_olc!(
            ItxfmAdd,
            itx(
                &mut dst[dst_off..],
                stride,
                &mut self.scratch.cf,
                eob as usize,
                tx_size,
                tx_type,
                self.bd,
            )
        );
        if let (Some(before), Some(coeffs)) = (before, coeffs) {
            let after = self.probe_gather(plane, px, py, pw, ph);
            let layout = match self.chroma {
                ChromaFormat::C420 => 1,
                ChromaFormat::C422 => 2,
                ChromaFormat::C444 => 3,
                ChromaFormat::Monochrome => 0,
            };
            probe::tx_record(
                plane as u8,
                self.bd.bits() as u8,
                layout,
                px as u32,
                py as u32,
                pw as u32,
                ph as u32,
                tx,
                txtp,
                eob,
                ((dst_off % stride) / self.bd.bytes_per_sample()) as u32,
                (dst_off / stride) as u32,
                &before,
                &coeffs,
                &after,
            );
        }
    }

    /// Inter katsayı bloğu çözümü + itx (`decode_coefs` inter dalı).
    #[allow(clippy::too_many_arguments)]
    fn decode_inter_leaf(
        &mut self,
        msac: &mut MsacContext<'_>,
        cdf: &mut CdfContext,
        env: &mut CoefEnv,
        bs: u8,
        b: &Av1Block,
        plane: usize,
        tx: u8,
        dst_off: usize,
        bx: usize,
        by: usize,
        txtp_hint: u8,
    ) -> Result<(i32, u8)> {
        if self.pass == 2 {
            return self.leaf_p2(plane, tx, dst_off);
        }
        let bx4 = bx & 31;
        let by4 = by & 31;
        let ai = bx >> 5;
        let chroma = plane != 0;
        let cbx4 = chroma_ctx4(bx4, self.ss_hor);
        let cby4 = chroma_ctx4(by4, self.ss_ver);
        let t_dim = &t::TXFM_DIMENSIONS[usize::from(tx)];
        let txw = usize::from(t_dim[0]);
        let txh = usize::from(t_dim[1]);
        env.txtp_hint = txtp_hint;
        let (a, l): (&[u8], &[u8]) = if chroma {
            let pl = plane - 1;
            (
                &self.blocks.above[self.above_base + ai].ccoef[pl][cbx4..],
                &self.blocks.left.ccoef[pl][cby4..],
            )
        } else {
            (
                &self.blocks.above[self.above_base + ai].lcoef[bx4..],
                &self.blocks.left.lcoef[by4..],
            )
        };
        let result = crate::dsp::profil_olc!(
            KatsayiCozme,
            decode_coefs(
                msac,
                cdf,
                env,
                tx,
                bs,
                if chroma { b.uv_mode } else { b.y_mode },
                chroma,
                a,
                l,
                &mut self.scratch.cf,
                &mut self.scratch.levels,
            )
        );
        let (ctw, cth) = if chroma {
            (
                txw.min((self.bw - bx + self.ss_hor) >> self.ss_hor),
                txh.min((self.bh - by + self.ss_ver) >> self.ss_ver),
            )
        } else {
            (txw.min(self.bw - bx), txh.min(self.bh - by))
        };
        let above_idx = self.above_base + ai;
        if chroma {
            let pl = plane - 1;
            fill_small(
                &mut self.blocks.above[above_idx].ccoef[pl],
                cbx4,
                ctw,
                result.res_ctx,
            );
            fill_small(&mut self.blocks.left.ccoef[pl], cby4, cth, result.res_ctx);
        } else {
            fill_small(
                &mut self.blocks.above[above_idx].lcoef,
                bx4,
                ctw,
                result.res_ctx,
            );
            fill_small(&mut self.blocks.left.lcoef, by4, cth, result.res_ctx);
        }
        if self.pass == 1 {
            self.leaf_p1_yaz(result.eob, result.txtp, tx)?;
            return Ok((result.eob, result.txtp));
        }
        if result.eob >= 0 {
            let Some(tx_size) = TxSize::from_index(usize::from(tx)) else {
                return Err(Error::InvalidData("geçersiz tx boyutu"));
            };
            let Some(tx_type) = TxType::from_index(usize::from(result.txtp)) else {
                return Err(Error::InvalidData("geçersiz tx türü"));
            };
            let itx = self.bdsp.itx().itxfm_add[tx_size.index()][tx_type.index()];
            let stride = self.pic.stride[plane];
            if !dsp_trace().on && !probe::enabled() {
                let dst = &mut self.pic.data[plane];
                crate::dsp::profil_olc!(
                    ItxfmAdd,
                    itx(
                        &mut dst[dst_off..],
                        stride,
                        &mut self.scratch.cf,
                        result.eob as usize,
                        tx_size,
                        tx_type,
                        self.bd,
                    )
                );
                return Ok((result.eob, result.txtp));
            }
            self.leaf_itx_tani(
                plane,
                tx,
                dst_off,
                bx,
                by,
                ctw,
                cth,
                result.eob,
                result.txtp,
                itx,
                stride,
                tx_size,
                tx_type,
            );
        }
        Ok((result.eob, result.txtp))
    }
}

/// Tek referanslı inter blok çözümü — dav1d `src/decode.c` 1390-2110 ve
/// `src/recon_tmpl.c` 1557-2040.
///
/// Kapsam: tek referans, çeviri hareketi (global motion yalnız öteleme),
/// NEWMV/NEARESTMV/NEARMV/GLOBALMV, uzamsal + temporal `refmvs` adayları,
/// interp filtresi, inter tx bölmesi, segment referans/skip/globalmv
/// özellikleri. P17 araçları (compound, skip mode, interintra, OBMC, yerel
/// warp, çeviri dışı global motion, ölçekli referans) **sembol okunduktan
/// hemen sonra** [`Error::Unsupported`] döner.
impl<'a> Dec<'a> {
    /// `get_intra_ctx` (`env.h:59-73`).
    fn get_intra_ctx(&self, bx4: usize, by4: usize, have_top: bool, have_left: bool) -> usize {
        let a = self.blocks.above[self.above_base + (self.bx >> 5)].intra[bx4];
        let l = self.blocks.left.intra[by4];
        match (have_left, have_top) {
            (true, true) => {
                let ctx = usize::from(l) + usize::from(a);
                ctx + usize::from(ctx == 2)
            }
            (true, false) => usize::from(l) * 2,
            (false, true) => usize::from(a) * 2,
            (false, false) => 0,
        }
    }

    /// `get_prev_frame_segid` (`decode.c:489-505`).
    fn prev_frame_segid(&self, by: usize, bx: usize, w4: usize, h4: usize) -> u8 {
        let Some(map) = self.prev_segmap.as_ref() else {
            return 0;
        };
        prev_segid_in_map(map, self.frame_segmap_stride, by, bx, w4, h4)
    }

    /// Komşu (üst/sol) inter bloklarının referans sayıları: nibble `r`,
    /// `r` referansının kaç kez kullanıldığıdır (en çok 4 referans). Bağlam
    /// işlevleri sayımı bir kez ister (`env.h` `av1_get_*_ref_ctx` döngüleri
    /// dalsız ve ortak).
    #[inline(always)]
    fn komsu_ref_sayilari(&self, bx4: usize, by4: usize, have_top: bool, have_left: bool) -> u32 {
        let a = &self.blocks.above[self.above_base + (self.bx >> 5)];
        let l = &self.blocks.left;
        let ta = have_top && a.intra[bx4] == 0;
        let tl = have_left && l.intra[by4] == 0;
        let nib = |c: bool, r: i8| u32::from(c) << (4 * (u32::from(r as u8) & 7));
        nib(ta, a.ref_pair[0][bx4])
            + nib(ta && a.comp_type[bx4] != 0, a.ref_pair[1][bx4])
            + nib(tl, l.ref_pair[0][by4])
            + nib(tl && l.comp_type[by4] != 0, l.ref_pair[1][by4])
    }

    /// `av1_get_ref_ctx` (`env.h:283-305`).
    #[inline(always)]
    fn av1_get_ref_ctx(&self, bx4: usize, by4: usize, have_top: bool, have_left: bool) -> usize {
        ref_ctx_v(self.komsu_ref_sayilari(bx4, by4, have_top, have_left))
    }

    /// `av1_get_fwd_ref_ctx` (`env.h:307-333`).
    #[inline(always)]
    fn av1_get_fwd_ref_ctx(
        &self,
        bx4: usize,
        by4: usize,
        have_top: bool,
        have_left: bool,
    ) -> usize {
        fwd_ref_ctx_v(self.komsu_ref_sayilari(bx4, by4, have_top, have_left))
    }

    /// `av1_get_fwd_ref_1_ctx` (`env.h:335-359`).
    #[inline(always)]
    fn av1_get_fwd_ref_1_ctx(
        &self,
        bx4: usize,
        by4: usize,
        have_top: bool,
        have_left: bool,
    ) -> usize {
        fwd_ref_1_ctx_v(self.komsu_ref_sayilari(bx4, by4, have_top, have_left))
    }

    /// `av1_get_fwd_ref_2_ctx` (`env.h:361-385`).
    #[inline(always)]
    fn av1_get_fwd_ref_2_ctx(
        &self,
        bx4: usize,
        by4: usize,
        have_top: bool,
        have_left: bool,
    ) -> usize {
        fwd_ref_2_ctx_v(self.komsu_ref_sayilari(bx4, by4, have_top, have_left))
    }

    /// `av1_get_bwd_ref_ctx` (`env.h:387-411`).
    #[inline(always)]
    fn av1_get_bwd_ref_ctx(
        &self,
        bx4: usize,
        by4: usize,
        have_top: bool,
        have_left: bool,
    ) -> usize {
        bwd_ref_ctx_v(self.komsu_ref_sayilari(bx4, by4, have_top, have_left))
    }

    /// `av1_get_bwd_ref_1_ctx` (`env.h:413-437`).
    #[inline(always)]
    fn av1_get_bwd_ref_1_ctx(
        &self,
        bx4: usize,
        by4: usize,
        have_top: bool,
        have_left: bool,
    ) -> usize {
        bwd_ref_1_ctx_v(self.komsu_ref_sayilari(bx4, by4, have_top, have_left))
    }

    /// `get_comp_ctx` (`env.h:156-184`).
    fn get_comp_ctx(&self, bx4: usize, by4: usize, have_top: bool, have_left: bool) -> usize {
        let a = &self.blocks.above[self.above_base + (self.bx >> 5)];
        let l = &self.blocks.left;
        if have_top {
            if have_left {
                if a.comp_type[bx4] != 0 {
                    if l.comp_type[by4] != 0 {
                        return 4;
                    }
                    return 2 + usize::from((l.ref_pair[0][by4] as u8) >= 4);
                } else if l.comp_type[by4] != 0 {
                    return 2 + usize::from((a.ref_pair[0][bx4] as u8) >= 4);
                }
                // dav1d `env.h:170`: burada karşılaştırma **işaretli**dir.
                let ab = usize::from(a.ref_pair[0][bx4] >= 4);
                let lb = usize::from(l.ref_pair[0][by4] >= 4);
                usize::from(ab != lb)
            } else if a.comp_type[bx4] != 0 {
                3
            } else {
                // dav1d `env.h:174`: işaretli karşılaştırma.
                usize::from(a.ref_pair[0][bx4] >= 4)
            }
        } else if have_left {
            if l.comp_type[by4] != 0 {
                3
            } else {
                // dav1d `env.h:177`: işaretli karşılaştırma.
                usize::from(l.ref_pair[0][by4] >= 4)
            }
        } else {
            1
        }
    }

    /// `has_uni_comp` (`env.h:190-193`) — kenar bloğu tek yönlü mü?
    fn has_uni_comp(&self, above: bool, off: usize) -> bool {
        let e = if above {
            &self.blocks.above[self.above_base + (self.bx >> 5)]
        } else {
            &self.blocks.left
        };
        // dav1d `env.h:190-193`: `ref` **int8_t**; karşılaştırma işaretli.
        // (intra -1 `< 4` doğrudur.)
        (e.ref_pair[0][off] < 4) == (e.ref_pair[1][off] < 4)
    }

    /// `get_comp_dir_ctx` (`env.h:186-238`).
    fn get_comp_dir_ctx(&self, bx4: usize, by4: usize, have_top: bool, have_left: bool) -> usize {
        let a = &self.blocks.above[self.above_base + (self.bx >> 5)];
        let l = &self.blocks.left;
        if have_top && have_left {
            let a_intra = a.intra[bx4] != 0;
            let l_intra = l.intra[by4] != 0;
            if a_intra && l_intra {
                return 2;
            }
            if a_intra || l_intra {
                let (edge, off) = if a_intra { (l, by4) } else { (a, bx4) };
                if edge.comp_type[off] == COMP_INTER_NONE {
                    return 2;
                }
                return 1 + 2 * usize::from(self.has_uni_comp(!a_intra, off));
            }
            let a_comp = a.comp_type[bx4] != COMP_INTER_NONE;
            let l_comp = l.comp_type[by4] != COMP_INTER_NONE;
            let a_ref0 = a.ref_pair[0][bx4];
            let l_ref0 = l.ref_pair[0][by4];
            if !a_comp && !l_comp {
                return 1 + 2 * usize::from((a_ref0 >= 4) == (l_ref0 >= 4));
            }
            if !a_comp || !l_comp {
                let (edge, off, is_a) = if a_comp {
                    (a, bx4, true)
                } else {
                    (l, by4, false)
                };
                let _ = edge;
                if !self.has_uni_comp(is_a, off) {
                    return 1;
                }
                return 3 + usize::from((a_ref0 >= 4) == (l_ref0 >= 4));
            }
            let a_uni = self.has_uni_comp(true, bx4);
            let l_uni = self.has_uni_comp(false, by4);
            if !a_uni && !l_uni {
                return 0;
            }
            if !a_uni || !l_uni {
                return 2;
            }
            return 3 + usize::from((a_ref0 == 4) == (l_ref0 == 4));
        }
        if have_top || have_left {
            let (edge, off, is_a) = if have_left {
                (l, by4, false)
            } else {
                (a, bx4, true)
            };
            let _ = edge;
            if if is_a {
                a.intra[off] != 0
            } else {
                l.intra[off] != 0
            } {
                return 2;
            }
            if if is_a {
                a.comp_type[off] == COMP_INTER_NONE
            } else {
                l.comp_type[off] == COMP_INTER_NONE
            } {
                return 2;
            }
            return 4 * usize::from(self.has_uni_comp(is_a, off));
        }
        2
    }

    /// `av1_get_uni_p1_ctx` (`env.h:413-437`).
    #[inline(always)]
    fn av1_get_uni_p1_ctx(&self, bx4: usize, by4: usize, have_top: bool, have_left: bool) -> usize {
        uni_p1_ctx_v(self.komsu_ref_sayilari(bx4, by4, have_top, have_left))
    }

    /// `get_jnt_comp_ctx` (`env.h:240-256`).
    fn get_jnt_comp_ctx(&self, bx4: usize, by4: usize, ref0: i8, ref1: i8) -> usize {
        let cur = i32::from(self.hdr.frame_offset);
        let ref0poc = i32::from(self.refpoc[usize::from(ref0 as u8)]);
        let ref1poc = i32::from(self.refpoc[usize::from(ref1 as u8)]);
        let d0 =
            crate::bitstream::frame_header::get_poc_diff(self.seq.order_hint_n_bits, ref0poc, cur)
                .abs();
        let d1 =
            crate::bitstream::frame_header::get_poc_diff(self.seq.order_hint_n_bits, cur, ref1poc)
                .abs();
        let offset = usize::from(d0 == d1);
        let a = &self.blocks.above[self.above_base + (self.bx >> 5)];
        let l = &self.blocks.left;
        let a_ctx = usize::from(a.comp_type[bx4] >= COMP_INTER_AVG || a.ref_pair[0][bx4] == 6);
        let l_ctx = usize::from(l.comp_type[by4] >= COMP_INTER_AVG || l.ref_pair[0][by4] == 6);
        3 * offset + a_ctx + l_ctx
    }

    /// `get_mask_comp_ctx` (`env.h:258-268`).
    fn get_mask_comp_ctx(&self, bx4: usize, by4: usize) -> usize {
        let a = &self.blocks.above[self.above_base + (self.bx >> 5)];
        let l = &self.blocks.left;
        let a_ctx = if a.comp_type[bx4] >= COMP_INTER_SEG {
            1
        } else if a.ref_pair[0][bx4] == 6 {
            3
        } else {
            0
        };
        let l_ctx = if l.comp_type[by4] >= COMP_INTER_SEG {
            1
        } else if l.ref_pair[0][by4] == 6 {
            3
        } else {
            0
        };
        (a_ctx + l_ctx).min(5)
    }

    /// `get_filter_ctx` (`env.h:135-154`).
    fn get_filter_ctx(
        &self,
        bx4: usize,
        by4: usize,
        comp: usize,
        dir: usize,
        reference: i8,
    ) -> usize {
        let a = &self.blocks.above[self.above_base + (self.bx >> 5)];
        let l = &self.blocks.left;
        let a_filter = if a.ref_pair[0][bx4] == reference || a.ref_pair[1][bx4] == reference {
            a.filter[dir][bx4]
        } else {
            N_SWITCHABLE_FILTERS
        };
        let l_filter = if l.ref_pair[0][by4] == reference || l.ref_pair[1][by4] == reference {
            l.filter[dir][by4]
        } else {
            N_SWITCHABLE_FILTERS
        };
        if a_filter == l_filter {
            comp * 4 + usize::from(a_filter)
        } else if a_filter == N_SWITCHABLE_FILTERS {
            comp * 4 + usize::from(l_filter)
        } else if l_filter == N_SWITCHABLE_FILTERS {
            comp * 4 + usize::from(a_filter)
        } else {
            comp * 4 + usize::from(N_SWITCHABLE_FILTERS)
        }
    }

    /// `find_matching_ref` (`decode.c:191-262`) — OBMC/warp aday maskesi.
    #[allow(clippy::too_many_arguments)]
    fn find_matching_ref<const ILK: bool>(
        &self,
        edge_flags: u8,
        bw4: usize,
        bh4: usize,
        w4: usize,
        h4: usize,
        have_left: bool,
        have_top: bool,
        reference: i8,
    ) -> [u64; 2] {
        let mut masks = [0u64; 2];
        let mut count = 0usize;
        let matches = |b: crate::decode::refmvs::RefBlock| {
            b.ref_pair[0] == reference + 1 && b.ref_pair[1] == -1
        };
        let mut have_topleft = have_top && have_left;
        let mut have_topright = bw4.max(bh4) < 32
            && have_top
            && self.bx + bw4 < self.col_end
            && edge_flags & EDGE_I444_TOP_HAS_RIGHT != 0;
        if have_top {
            let mut b = self.refmvs.block_in_tile(self.bx, self.by - 1);
            if matches(b) {
                masks[0] |= 1;
                count = 1;
                if ILK {
                    return masks;
                }
            }
            let mut aw4 = usize::from(t::BLOCK_DIMENSIONS[usize::from(b.bs)][0]);
            if aw4 >= bw4 {
                let off = self.bx & (aw4 - 1);
                if off != 0 {
                    have_topleft = false;
                }
                if aw4 - off > bw4 {
                    have_topright = false;
                }
            } else {
                let mut mask = 1u64 << aw4;
                let mut x = aw4;
                while x < w4 {
                    b = self.refmvs.block_in_tile(self.bx + x, self.by - 1);
                    if matches(b) {
                        masks[0] |= mask;
                        count += 1;
                        if ILK || count >= 8 {
                            return masks;
                        }
                    }
                    aw4 = usize::from(t::BLOCK_DIMENSIONS[usize::from(b.bs)][0]);
                    mask <<= aw4;
                    x += aw4;
                }
            }
        }
        if have_left {
            let mut b = self.refmvs.block_in_tile(self.bx - 1, self.by);
            if matches(b) {
                masks[1] |= 1;
                count += 1;
                if ILK || count >= 8 {
                    return masks;
                }
            }
            let mut lh4 = usize::from(t::BLOCK_DIMENSIONS[usize::from(b.bs)][1]);
            if lh4 >= bh4 {
                if self.by & (lh4 - 1) != 0 {
                    have_topleft = false;
                }
            } else {
                let mut mask = 1u64 << lh4;
                let mut y = lh4;
                while y < h4 {
                    b = self.refmvs.block_in_tile(self.bx - 1, self.by + y);
                    if matches(b) {
                        masks[1] |= mask;
                        count += 1;
                        if ILK || count >= 8 {
                            return masks;
                        }
                    }
                    lh4 = usize::from(t::BLOCK_DIMENSIONS[usize::from(b.bs)][1]);
                    mask <<= lh4;
                    y += lh4;
                }
            }
        }
        if have_topleft && matches(self.refmvs.block_in_tile(self.bx - 1, self.by - 1)) {
            masks[1] |= 1u64 << 32;
            count += 1;
            if ILK || count >= 8 {
                return masks;
            }
        }
        if have_topright && matches(self.refmvs.block_in_tile(self.bx + bw4, self.by - 1)) {
            masks[0] |= 1u64 << 32;
        }
        masks
    }

    /// `findoddzero` (`decode.c:185-189`) — `start` ofsetinden itibaren
    /// tek indeksli girdilerde sıfır arar.
    fn findoddzero(buf: &[u8], start: usize, len: usize) -> bool {
        (0..len).any(|n| buf.get(start + n * 2).copied().unwrap_or(1) == 0)
    }

    /// Tek referans seçimi (`decode.c:1620-1664`).
    fn read_single_ref(
        &self,
        msac: &mut MsacContext<'_>,
        cdf: &mut CdfContext,
        bx4: usize,
        by4: usize,
        have_top: bool,
        have_left: bool,
    ) -> i8 {
        let base = layout::CDF_m + layout::MODE_ref;
        // Komşu referans sayımı tek kez; tüm bağlamlar ondan türetilir.
        let v = self.komsu_ref_sayilari(bx4, by4, have_top, have_left);
        let b0 = msac.decode_bool_adapt(&mut cdf.cells_mut()[base + ref_ctx_v(v) * 2..]) != 0;
        if b0 {
            let b1 = msac
                .decode_bool_adapt(&mut cdf.cells_mut()[base + (3 + bwd_ref_ctx_v(v)) * 2..])
                != 0;
            if b1 {
                6
            } else {
                let b2 = msac.decode_bool_adapt(
                    &mut cdf.cells_mut()[base + (15 + bwd_ref_1_ctx_v(v)) * 2..],
                ) != 0;
                4 + i8::from(b2)
            }
        } else {
            let b1 = msac
                .decode_bool_adapt(&mut cdf.cells_mut()[base + (6 + fwd_ref_ctx_v(v)) * 2..])
                != 0;
            if b1 {
                let b2 = msac.decode_bool_adapt(
                    &mut cdf.cells_mut()[base + (12 + fwd_ref_2_ctx_v(v)) * 2..],
                ) != 0;
                2 + i8::from(b2)
            } else {
                let b2 = msac
                    .decode_bool_adapt(&mut cdf.cells_mut()[base + (9 + fwd_ref_1_ctx_v(v)) * 2..])
                    != 0;
                i8::from(b2)
            }
        }
    }

    /// skip_mode ve compound inter blok (`decode.c:1405-1619`): referans, mod, drl, mv ve
    /// karışım türü okumaları. Tek referanslı sık yoldan ayrı tutulur (kayıt baskısı).
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    #[inline(never)]
    fn decode_comp_modes(
        &mut self,
        msac: &mut MsacContext<'_>,
        cdf: &mut CdfContext,
        bs: u8,
        edge_flags: u8,
        b: &mut Av1Block,
        tile: TileBounds,
        bx4: usize,
        by4: usize,
        have_top: bool,
        have_left: bool,
    ) -> Result<bool> {
        let b_dim = &t::BLOCK_DIMENSIONS[usize::from(bs)];
        let bw4 = usize::from(b_dim[0]);
        let bh4 = usize::from(b_dim[1]);
        let mut has_subpel_filter: bool;
        if b.skip_mode {
            // `decode.c:1405-1428`
            b.ref0 = self.hdr.skip_mode_refs[0];
            b.ref1 = self.hdr.skip_mode_refs[1];
            b.comp_type = COMP_INTER_AVG;
            b.inter_mode = 0; // NEARESTMV_NEARESTMV
            b.drl_idx = NEAREST_DRL;
            has_subpel_filter = false;
            let (stack, _n_mvs, _ctx, hits) = self.refmvs.find(
                [b.ref0 + 1, b.ref1 + 1],
                bs,
                edge_flags,
                self.by,
                self.bx,
                tile,
            );
            b.mv[0] = stack[0].mv[0];
            b.mv[1] = stack[0].mv[1];
            fix_mv_precision(self.hdr, &mut b.mv[0]);
            fix_mv_precision(self.hdr, &mut b.mv[1]);
            self.tools.temporal_candidate += u64::from(hits);
            self.tools.skip_mode += 1;
        } else {
            // `decode.c:1429-1619`
            let base = layout::CDF_m;
            let dir_ctx = self.get_comp_dir_ctx(bx4, by4, have_top, have_left);
            let bidir = msac.decode_bool_adapt(
                &mut cdf.cells_mut()[base + layout::MODE_comp_dir + dir_ctx * 2..],
            ) != 0;
            if bidir {
                let ctx1 = self.av1_get_fwd_ref_ctx(bx4, by4, have_top, have_left);
                let fwd = msac.decode_bool_adapt(
                    &mut cdf.cells_mut()[base + layout::MODE_comp_fwd_ref + ctx1 * 2..],
                ) != 0;
                if fwd {
                    let ctx2 = self.av1_get_fwd_ref_2_ctx(bx4, by4, have_top, have_left);
                    b.ref0 = 2 + i8::from(
                        msac.decode_bool_adapt(
                            &mut cdf.cells_mut()
                                [base + layout::MODE_comp_fwd_ref + (6 + ctx2) * 2..],
                        ) != 0,
                    );
                } else {
                    let ctx2 = self.av1_get_fwd_ref_1_ctx(bx4, by4, have_top, have_left);
                    b.ref0 = i8::from(
                        msac.decode_bool_adapt(
                            &mut cdf.cells_mut()
                                [base + layout::MODE_comp_fwd_ref + (3 + ctx2) * 2..],
                        ) != 0,
                    );
                }
                let ctx3 = self.av1_get_bwd_ref_ctx(bx4, by4, have_top, have_left);
                let bwd = msac.decode_bool_adapt(
                    &mut cdf.cells_mut()[base + layout::MODE_comp_bwd_ref + ctx3 * 2..],
                ) != 0;
                if bwd {
                    b.ref1 = 6;
                } else {
                    let ctx4 = self.av1_get_bwd_ref_1_ctx(bx4, by4, have_top, have_left);
                    b.ref1 = 4 + i8::from(
                        msac.decode_bool_adapt(
                            &mut cdf.cells_mut()
                                [base + layout::MODE_comp_bwd_ref + (3 + ctx4) * 2..],
                        ) != 0,
                    );
                }
            } else {
                // tek yönlü compound referansları
                let uctx_p = self.av1_get_ref_ctx(bx4, by4, have_top, have_left);
                let uni = msac.decode_bool_adapt(
                    &mut cdf.cells_mut()[base + layout::MODE_comp_uni_ref + uctx_p * 2..],
                ) != 0;
                if uni {
                    b.ref0 = 4;
                    b.ref1 = 6;
                } else {
                    let uctx_p1 = self.av1_get_uni_p1_ctx(bx4, by4, have_top, have_left);
                    b.ref0 = 0;
                    b.ref1 = 1 + i8::from(
                        msac.decode_bool_adapt(
                            &mut cdf.cells_mut()
                                [base + layout::MODE_comp_uni_ref + (3 + uctx_p1) * 2..],
                        ) != 0,
                    );
                    if b.ref1 == 2 {
                        let uctx_p2 = self.av1_get_fwd_ref_2_ctx(bx4, by4, have_top, have_left);
                        b.ref1 += i8::from(
                            msac.decode_bool_adapt(
                                &mut cdf.cells_mut()
                                    [base + layout::MODE_comp_uni_ref + (6 + uctx_p2) * 2..],
                            ) != 0,
                        );
                    }
                }
            }

            let (stack, n_mvs, ctx, hits) = self.refmvs.find(
                [b.ref0 + 1, b.ref1 + 1],
                bs,
                edge_flags,
                self.by,
                self.bx,
                tile,
            );
            self.tools.temporal_candidate += u64::from(hits);
            b.inter_mode = msac.decode_symbol_adapt(
                &mut cdf.cells_mut()[base + layout::MODE_comp_inter_mode + ctx * 8..],
                7,
            ) as u8;
            let im = COMP_INTER_PRED_MODES[usize::from(b.inter_mode)];
            b.drl_idx = NEAREST_DRL;
            if b.inter_mode == 7 {
                // NEWMV_NEWMV
                if n_mvs > 1 {
                    let c = get_drl_context(&stack, 0);
                    b.drl_idx += u8::from(
                        msac.decode_bool_adapt(
                            &mut cdf.cells_mut()[base + layout::MODE_drl_bit + c * 2..],
                        ) != 0,
                    );
                    if b.drl_idx == NEARER_DRL && n_mvs > 2 {
                        let c = get_drl_context(&stack, 1);
                        b.drl_idx += u8::from(
                            msac.decode_bool_adapt(
                                &mut cdf.cells_mut()[base + layout::MODE_drl_bit + c * 2..],
                            ) != 0,
                        );
                    }
                }
            } else if im[0] == NEARMV || im[1] == NEARMV {
                b.drl_idx = NEARER_DRL;
                if n_mvs > 2 {
                    let c = get_drl_context(&stack, 1);
                    b.drl_idx += u8::from(
                        msac.decode_bool_adapt(
                            &mut cdf.cells_mut()[base + layout::MODE_drl_bit + c * 2..],
                        ) != 0,
                    );
                    if b.drl_idx == NEAR_DRL && n_mvs > 3 {
                        let c = get_drl_context(&stack, 2);
                        b.drl_idx += u8::from(
                            msac.decode_bool_adapt(
                                &mut cdf.cells_mut()[base + layout::MODE_drl_bit + c * 2..],
                            ) != 0,
                        );
                    }
                }
            }
            has_subpel_filter =
                bw4.min(bh4) == 1 || b.inter_mode != 6 /* GLOBALMV_GLOBALMV */;
            for (idx, &mode) in im.iter().enumerate() {
                let rref = if idx == 0 { b.ref0 } else { b.ref1 };
                if !(0..7).contains(&rref) {
                    return Err(Error::InvalidData("inter referans indeksi aralık dışında"));
                }
                match mode {
                    NEARMV | NEARESTMV => {
                        b.mv[idx] = stack[usize::from(b.drl_idx)].mv[idx];
                        fix_mv_precision(self.hdr, &mut b.mv[idx]);
                    }
                    GLOBALMV => {
                        let gmv_params = self.hdr.gmv[usize::from(rref as u8)];
                        if gmv_params.kind
                            == crate::bitstream::frame_header::WarpedMotionType::Translation
                        {
                            has_subpel_filter = true;
                        }
                        b.mv[idx] = get_gmv_2d(
                            &gmv_params,
                            self.bx,
                            self.by,
                            bw4,
                            bh4,
                            self.hdr.hp,
                            self.hdr.force_integer_mv,
                        );
                    }
                    NEWMV => {
                        b.mv[idx] = stack[usize::from(b.drl_idx)].mv[idx];
                        let mv_prec = i32::from(self.hdr.hp) - i32::from(self.hdr.force_integer_mv);
                        Self::read_mv_residual(msac, cdf, &mut b.mv[idx], mv_prec);
                    }
                    _ => return Err(Error::InvalidData("geçersiz compound inter modu")),
                }
            }

            // jnt_comp / seg / wedge seçimi (`decode.c:1588-1619`)
            let mut is_segwedge = false;
            if self.seq.masked_compound {
                let mask_ctx = self.get_mask_comp_ctx(bx4, by4);
                is_segwedge = msac.decode_bool_adapt(
                    &mut cdf.cells_mut()[base + layout::MODE_mask_comp + mask_ctx * 2..],
                ) != 0;
            }
            if !is_segwedge {
                if self.seq.jnt_comp {
                    let jnt_ctx = self.get_jnt_comp_ctx(bx4, by4, b.ref0, b.ref1);
                    let w = msac.decode_bool_adapt(
                        &mut cdf.cells_mut()[base + layout::MODE_jnt_comp + jnt_ctx * 2..],
                    ) != 0;
                    b.comp_type = COMP_INTER_WEIGHTED_AVG + u8::from(w);
                    self.tools.comp_weighted += u64::from(!w);
                    self.tools.comp_avg += u64::from(w);
                } else {
                    b.comp_type = COMP_INTER_AVG;
                    self.tools.comp_avg += 1;
                }
            } else {
                let wedge_ctx = usize::from(t::WEDGE_CTX_LUT[usize::from(bs)]);
                if t::WEDGE_ALLOWED_MASK & (1u32 << bs) != 0 {
                    let w = msac.decode_bool_adapt(
                        &mut cdf.cells_mut()[base + layout::MODE_wedge_comp + wedge_ctx * 2..],
                    ) != 0;
                    b.comp_type = COMP_INTER_WEDGE - u8::from(w);
                    if b.comp_type == COMP_INTER_WEDGE {
                        b.wedge_idx = msac.decode_symbol_adapt(
                            &mut cdf.cells_mut()[base + layout::MODE_wedge_idx + wedge_ctx * 16..],
                            15,
                        ) as u8;
                    }
                } else {
                    b.comp_type = COMP_INTER_SEG;
                }
                b.mask_sign = u8::from(msac.decode_bool_equi() != 0);
                if b.comp_type == COMP_INTER_WEDGE {
                    self.tools.comp_wedge += 1;
                } else {
                    self.tools.comp_seg += 1;
                }
            }
            self.tools.compound += 1;
        }
        Ok(has_subpel_filter)
    }

    /// Inter blok sözdizimi + yeniden yapılandırma (dav1d `decode.c:1388-1980`).
    ///
    /// Kapsam: tek/çift referans, skip mode, compound (ortalama, mesafe
    /// ağırlıklı, wedge, fark ağırlıklı), interintra (smooth/wedge), OBMC,
    /// yerel warp, çeviri dışı global motion ve ölçekli referans.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    fn decode_inter_block(
        &mut self,
        msac: &mut MsacContext<'_>,
        cdf: &mut CdfContext,
        bs: u8,
        edge_flags: u8,
        b: &mut Av1Block,
        seg: Option<SegmentationData>,
        seg_pred: u8,
    ) -> Result<()> {
        let b_dim = &t::BLOCK_DIMENSIONS[usize::from(bs)];
        let bw4 = usize::from(b_dim[0]);
        let bh4 = usize::from(b_dim[1]);
        let bx4 = self.bx & 31;
        let by4 = self.by & 31;
        let ai = self.bx >> 5;
        let w4 = bw4.min(self.bw - self.bx);
        let h4 = bh4.min(self.bh - self.by);
        let have_left = self.bx > self.col_start;
        let have_top = self.by > self.row_start;
        // dav1d `decode.c:702-704`: kroma **blok düzeyinde** var mı? 4:2:0'da
        // 4x4 luma bloğunun kroması yalnız tek (bx,by) konumunda taşınır.
        // Bağlam güncellemesi bu bayrağa bağlıdır (`decode.c:1934`); yalnız
        // kare düzeyi bayrağa bakmak, kromasız inter bloğun `uvmode` üst
        // bağlamını DC_PRED ile **ezmesine** yol açar (T41: test6158 k5).
        let has_chroma = self.has_chroma
            && (bw4 > self.ss_hor || self.bx & 1 != 0)
            && (bh4 > self.ss_ver || self.by & 1 != 0);

        let tile = TileBounds {
            row_start: self.row_start,
            row_end: self.row_end,
            col_start: self.col_start,
            col_end: self.col_end,
        };

        // --- compound bayrağı (`decode.c:1388-1403`) ----------------------
        let seg_allows = seg.is_none_or(|s| s.reference == -1 && !s.globalmv && !s.skip);
        let mut is_comp = b.skip_mode;
        if !b.skip_mode && seg_allows && self.hdr.switchable_comp_refs && bw4.min(bh4) > 1 {
            let ctx = self.get_comp_ctx(bx4, by4, have_top, have_left);
            is_comp = msac.decode_bool_adapt(
                &mut cdf.cells_mut()[layout::CDF_m + layout::MODE_comp + ctx * 2..],
            ) != 0;
        }
        b.comp_type = COMP_INTER_NONE;
        b.ref1 = -1;
        let mut has_subpel_filter: bool;

        if b.skip_mode || is_comp {
            has_subpel_filter = self.decode_comp_modes(
                msac, cdf, bs, edge_flags, b, tile, bx4, by4, have_top, have_left,
            )?;
        } else {
            // Tek referans (`decode.c:1620-1780`).
            b.comp_type = COMP_INTER_NONE;
            b.ref0 = match seg {
                Some(s) if s.reference > 0 => s.reference - 1,
                Some(s) if s.globalmv || s.skip => 0,
                _ => self.read_single_ref(msac, cdf, bx4, by4, have_top, have_left),
            };

            let (stack, n_mvs, ctx, hits) =
                self.refmvs
                    .find([b.ref0 + 1, -1], bs, edge_flags, self.by, self.bx, tile);
            self.tools.temporal_candidate += u64::from(hits);
            let seg_force = seg.is_some_and(|s| s.skip || s.globalmv);
            let gmv_params = self.hdr.gmv[usize::from(b.ref0 as u8)];

            let not_newmv = seg_force
                || msac.decode_bool_adapt(
                    &mut cdf.cells_mut()[layout::CDF_m + layout::MODE_newmv_mode + (ctx & 7) * 2..],
                ) != 0;
            if not_newmv {
                let not_globalmv = !seg_force
                    && msac.decode_bool_adapt(
                        &mut cdf.cells_mut()
                            [layout::CDF_m + layout::MODE_globalmv_mode + ((ctx >> 3) & 1) * 2..],
                    ) != 0;
                if !not_globalmv {
                    b.inter_mode = GLOBALMV;
                    b.mv[0] = get_gmv_2d(
                        &gmv_params,
                        self.bx,
                        self.by,
                        bw4,
                        bh4,
                        self.hdr.hp,
                        self.hdr.force_integer_mv,
                    );
                    has_subpel_filter = bw4.min(bh4) == 1
                        || gmv_params.kind
                            == crate::bitstream::frame_header::WarpedMotionType::Translation;
                    self.tools.globalmv += 1;
                } else {
                    has_subpel_filter = true;
                    let near = msac.decode_bool_adapt(
                        &mut cdf.cells_mut()
                            [layout::CDF_m + layout::MODE_refmv_mode + ((ctx >> 4) & 15) * 2..],
                    ) != 0;
                    if near {
                        b.inter_mode = NEARMV;
                        b.drl_idx = NEARER_DRL;
                        if n_mvs > 2 {
                            let c = get_drl_context(&stack, 1);
                            b.drl_idx += u8::from(
                                msac.decode_bool_adapt(
                                    &mut cdf.cells_mut()
                                        [layout::CDF_m + layout::MODE_drl_bit + c * 2..],
                                ) != 0,
                            );
                            if b.drl_idx == NEAR_DRL && n_mvs > 3 {
                                let c = get_drl_context(&stack, 2);
                                b.drl_idx += u8::from(
                                    msac.decode_bool_adapt(
                                        &mut cdf.cells_mut()
                                            [layout::CDF_m + layout::MODE_drl_bit + c * 2..],
                                    ) != 0,
                                );
                            }
                        }
                    } else {
                        b.inter_mode = NEARESTMV;
                        b.drl_idx = NEAREST_DRL;
                    }
                    b.mv[0] = stack[usize::from(b.drl_idx)].mv[0];
                    if b.drl_idx < NEAR_DRL {
                        fix_mv_precision(self.hdr, &mut b.mv[0]);
                    }
                    self.tools.nearmv += 1;
                }
            } else {
                has_subpel_filter = true;
                b.inter_mode = NEWMV;
                b.drl_idx = NEAREST_DRL;
                self.tools.newmv += 1;
                if n_mvs > 1 {
                    let c = get_drl_context(&stack, 0);
                    b.drl_idx += u8::from(
                        msac.decode_bool_adapt(
                            &mut cdf.cells_mut()[layout::CDF_m + layout::MODE_drl_bit + c * 2..],
                        ) != 0,
                    );
                    if b.drl_idx == NEARER_DRL && n_mvs > 2 {
                        let c = get_drl_context(&stack, 1);
                        b.drl_idx += u8::from(
                            msac.decode_bool_adapt(
                                &mut cdf.cells_mut()
                                    [layout::CDF_m + layout::MODE_drl_bit + c * 2..],
                            ) != 0,
                        );
                    }
                }
                if n_mvs > 1 {
                    b.mv[0] = stack[usize::from(b.drl_idx)].mv[0];
                } else {
                    b.mv[0] = stack[0].mv[0];
                    fix_mv_precision(self.hdr, &mut b.mv[0]);
                }
                let mv_prec = i32::from(self.hdr.hp) - i32::from(self.hdr.force_integer_mv);
                Self::read_mv_residual(msac, cdf, &mut b.mv[0], mv_prec);
            }

            // --- interintra bayrağı (`decode.c:1745-1776`) ----------------
            b.interintra_type = 0;
            if self.seq.inter_intra
                && t::INTERINTRA_ALLOWED_MASK & (1u32 << bs) != 0
                && msac.decode_bool_adapt(
                    &mut cdf.cells_mut()[layout::CDF_m
                        + layout::MODE_interintra
                        + usize::from(t::YMODE_SIZE_CONTEXT[usize::from(bs)]) * 2..],
                ) != 0
            {
                let grp = usize::from(t::YMODE_SIZE_CONTEXT[usize::from(bs)]);
                b.interintra_mode = msac.decode_symbol_adapt(
                    &mut cdf.cells_mut()[layout::CDF_m + layout::MODE_interintra_mode + grp * 4..],
                    3,
                ) as u8;
                let wedge_ctx = usize::from(t::WEDGE_CTX_LUT[usize::from(bs)]);
                let w = msac.decode_bool_adapt(
                    &mut cdf.cells_mut()
                        [layout::CDF_m + layout::MODE_interintra_wedge + wedge_ctx * 2..],
                ) != 0;
                b.interintra_type = INTER_INTRA_BLEND + u8::from(w);
                if b.interintra_type == INTER_INTRA_WEDGE {
                    b.wedge_idx = msac.decode_symbol_adapt(
                        &mut cdf.cells_mut()
                            [layout::CDF_m + layout::MODE_wedge_idx + wedge_ctx * 16..],
                        15,
                    ) as u8;
                }
                if b.interintra_type == INTER_INTRA_WEDGE {
                    self.tools.interintra_wedge += 1;
                } else {
                    self.tools.interintra_blend += 1;
                }
            }

            // --- hareket kipi (OBMC/warp) (`decode.c:1778-1832`) ----------
            b.motion_mode = MM_TRANSLATION;
            if self.hdr.switchable_motion_mode
                && b.interintra_type == 0
                && bw4.min(bh4) >= 2
                && !(!self.hdr.force_integer_mv
                    && b.inter_mode == GLOBALMV
                    && gmv_params.kind.raw()
                        > crate::bitstream::frame_header::WarpedMotionType::Translation.raw())
                && ((have_left && Self::findoddzero(&self.blocks.left.intra, by4 + 1, h4 >> 1))
                    || (have_top
                        && Self::findoddzero(
                            &self.blocks.above[self.above_base + ai].intra,
                            bx4 + 1,
                            w4 >> 1,
                        )))
            {
                // Warp izni yalnız "en az bir eşleşen komşu" ister: ilk eşleşmede dönen tarama
                // (`ILK`) yeter; tam maske yalnız `MM_WARP` seçilirse kurulur. Warp kapalı
                // karede (ya da ölçekli referansta) tarama hiç yapılmaz. `find_matching_ref` yan
                // etkisizdir; maske boş olmama koşulu iki taramada aynıdır.
                let allow_warp = self.svc[usize::from(b.ref0 as u8)][0].scale == 0
                    && !self.hdr.force_integer_mv
                    && self.hdr.warp_motion
                    && {
                        let m = self.find_matching_ref::<true>(
                            edge_flags, bw4, bh4, w4, h4, have_left, have_top, b.ref0,
                        );
                        (m[0] | m[1]) != 0
                    };
                let mode = if allow_warp {
                    msac.decode_symbol_adapt(
                        &mut cdf.cells_mut()
                            [layout::CDF_m + layout::MODE_motion_mode + usize::from(bs) * 4..],
                        2,
                    ) as u8
                } else {
                    if msac.decode_bool_adapt(
                        &mut cdf.cells_mut()
                            [layout::CDF_m + layout::MODE_obmc + usize::from(bs) * 2..],
                    ) != 0
                    {
                        MM_OBMC
                    } else {
                        MM_TRANSLATION
                    }
                };
                b.motion_mode = mode;
                match mode {
                    MM_WARP => {
                        has_subpel_filter = false;
                        self.tools.warp_local += 1;
                        let mask = self.find_matching_ref::<false>(
                            edge_flags, bw4, bh4, w4, h4, have_left, have_top, b.ref0,
                        );
                        let (wmp, ok) = self.derive_warpmv(bw4, bh4, &mask, b.mv[0]);
                        if ok {
                            let shear = warpv::get_shear_params(&wmp);
                            if let Some(abcd) = shear {
                                let mut wmp = wmp;
                                wmp.kind = crate::bitstream::frame_header::WarpedMotionType::Affine;
                                b.warp = Some(WarpParams {
                                    matrix: wmp.matrix,
                                    abcd,
                                });
                            }
                        }
                    }
                    MM_OBMC => self.tools.obmc += 1,
                    _ => {}
                }
            }
        }
        if b.ref0 < 0 || b.ref0 >= 7 || (is_comp && (b.ref1 < 0 || b.ref1 >= 7)) {
            return Err(Error::InvalidData("inter referans indeksi aralık dışında"));
        }
        if self.svc[usize::from(b.ref0 as u8)][0].scale != 0
            || (is_comp && self.svc[usize::from(b.ref1 as u8)][0].scale != 0)
        {
            self.olcekli_ref_say(b.ref0, b.ref1, is_comp);
        }

        // --- interp filtresi (`decode.c:1835-1874`) -----------------------
        use crate::bitstream::frame_header::FilterMode;
        if self.hdr.subpel_filter_mode == FilterMode::Switchable {
            if has_subpel_filter {
                let comp = usize::from(is_comp);
                let ctx1 = self.get_filter_ctx(bx4, by4, comp, 0, b.ref0);
                b.filter[0] = msac.decode_symbol_adapt(
                    &mut cdf.cells_mut()[layout::CDF_m + layout::MODE_filter + ctx1 * 4..],
                    2,
                ) as u8;
                if self.seq.dual_filter {
                    let ctx2 = self.get_filter_ctx(bx4, by4, comp, 1, b.ref0);
                    b.filter[1] = msac.decode_symbol_adapt(
                        &mut cdf.cells_mut()
                            [layout::CDF_m + layout::MODE_filter + (8 + ctx2) * 4..],
                        2,
                    ) as u8;
                    self.tools.dual_filter += 1;
                } else {
                    b.filter[1] = b.filter[0];
                }
            } else {
                b.filter = [FILTER_8TAP_REGULAR; 2];
            }
        } else {
            let f = match self.hdr.subpel_filter_mode {
                FilterMode::EightTapRegular => FILTER_8TAP_REGULAR,
                FilterMode::EightTapSmooth => FILTER_8TAP_SMOOTH,
                FilterMode::EightTapSharp => FILTER_8TAP_SHARP,
                // **Tuzak:** `FilterMode::Bilinear` (3) `_` dalına düşerse
                // 8-tap regular seçilir; bütün kare yanlış örneklenir
                // (T40: `test30` k5, `subpel_filter_mode = bilinear`).
                FilterMode::Bilinear => FILTER_BILINEAR,
                _ => FILTER_8TAP_REGULAR,
            };
            b.filter = [f, f];
        }
        b.filter2d = t::FILTER_2D[usize::from(b.filter[1])][usize::from(b.filter[0])];
        // --- tx ağacı (`decode.c:1876`) -----------------------------------
        self.read_vartx_tree(msac, cdf, bs, b)?;

        // --- yeniden yapılandırma (`recon_tmpl.c:1557-2040`) -------------
        if self.pass == 1 {
            self.p1_kayit(iki_gecis::KIND_INTER, bs, edge_flags, b)?;
        }
        self.recon_b_inter_real(msac, cdf, bs, b)?;
        self.create_lf_mask(bs, b, false);

        // --- bağlam güncellemesi (`decode.c:1927-1962`) ------------------
        if is_comp {
            self.refmvs.splat_tworef(
                self.bx,
                self.by,
                bw4,
                bh4,
                bs,
                b.mv,
                b.ref0,
                b.ref1,
                b.inter_mode,
            );
        } else {
            self.refmvs.splat_inter(
                self.bx,
                self.by,
                bw4,
                bh4,
                bs,
                b.mv[0],
                b.ref0,
                b.interintra_type != 0,
                b.inter_mode,
            );
        }
        let above_idx = self.above_base + ai;
        fill_inter_side_ctx(
            &mut self.blocks.above[above_idx],
            &mut self.blocks.above_pal_uv_sz[above_idx],
            bx4,
            b_dim[2],
            seg_pred,
            b,
        );
        fill_inter_side_ctx(
            &mut self.blocks.left,
            &mut self.blocks.left_pal_uv_sz,
            by4,
            b_dim[3],
            seg_pred,
            b,
        );
        if has_chroma {
            let cbx4 = bx4 >> self.ss_hor;
            let cby4 = by4 >> self.ss_ver;
            let cw2 = usize::from(b_dim[2]).saturating_sub(self.ss_hor);
            let ch2 = usize::from(b_dim[3]).saturating_sub(self.ss_ver);
            fill_pow2(&mut self.blocks.above[above_idx].uvmode, cbx4, cw2, DC_PRED);
            fill_pow2(&mut self.blocks.left.uvmode, cby4, ch2, DC_PRED);
        }
        self.tools.inter_single_ref += u64::from(!is_comp);
        Ok(())
    }

    /// [`Self::mc_block`] sık yolu: ölçeksiz referans, iz kapalı, süzgeç
    /// penceresi (blok − 3 .. + 4) referans düzleminin içinde. Düzlem
    /// geometrisi kare başına [`McGeo`] tablosundan gelir. Sıfır kesirli `put`
    /// (`McOut::Pic`) bloğun kendisi içerideyse doğrudan kopyalanır (dav1d
    /// `mc()` koşulu). İşi yaptıysa `true`; aksi hâlde yan etki yoktur ve
    /// çağıran genel yola düşer.
    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    fn mc_sik<const ICL: bool>(
        &mut self,
        plane: usize,
        ref_idx: usize,
        bx: usize,
        by: usize,
        bw4: usize,
        bh4: usize,
        mv: Mv,
        filter2d: u8,
        out: &mut McOut<'_>,
    ) -> bool {
        let g = &self.mc_geo[ref_idx][plane];
        if !g.ok | (filter2d > 9) {
            return false;
        }
        let (hm, vm) = (g.hm, g.vm);
        let (pw, ph) = (bw4 * hm, bh4 * vm);
        let (mvx, mvy) = (i32::from(mv.x), i32::from(mv.y));
        let mx_put = ((mvx & g.mmx) << g.shx) as u8;
        let my_put = ((mvy & g.mmy) << g.shy) as u8;
        let dx = (bx * hm) as i32 + (mvx >> g.sx3);
        let dy = (by * vm) as i32 + (mvy >> g.sy3);
        let (pwi, phi) = (pw as i32, ph as i32);
        let ss = g.stride;
        let data = g.data;
        // Geniş blokta kopyayı da aşağıdaki doğrudan AVX-512 çekirdeği yapar: buradaki kopya temel
        // hedefin 16 baytlık yazmaçlarıyla derlenir.
        let genis_cekirdek = ICL
            && pw >= 32
            && (g.kaynak8 | g.kaynak16)
            && ((dx >= 3) & (dy >= 3) & (dx + pwi + 4 <= g.w) & (dy + phi + 4 <= g.h));
        if let McOut::Pic { plane: dp, x, y } = *out
            && !genis_cekirdek
            && (mx_put | my_put) == 0
            && (g.bpp == 1 || g.bpp == 2)
            && (dx >= 0)
            && (dy >= 0)
            && (dx + pwi <= g.w)
            && (dy + phi <= g.h)
        {
            let bpp = usize::from(g.bpp);
            let so = dy as usize * ss + dx as usize * bpp;
            let off = self.pic.off(dp, x, y);
            let ds = self.pic.stride[dp];
            let dst = &mut self.pic.data[dp];
            macro_rules! satirlar {
                ($n:literal) => {
                    tam_kopya::<$n>(dst, off, ds, data, so, ss, ph)
                };
            }
            match pw * bpp {
                2 => satirlar!(2),
                4 => satirlar!(4),
                8 => satirlar!(8),
                16 => satirlar!(16),
                32 => satirlar!(32),
                64 => satirlar!(64),
                128 => satirlar!(128),
                256 => satirlar!(256),
                _ => return false,
            }
            return true;
        }
        if !((dx >= 3) & (dy >= 3) & (dx + pwi + 4 <= g.w) & (dy + phi + 4 <= g.h)) {
            // Sınır bloğu: `mc_block_genel`'in yeniden türetmesi yerine satır dışı kenar yolu
            // (dav1d penceresi + `emu_edge`): AVX512ICL'de doğrudan çekirdeklerle, diğer
            // profillerde denetimli yuvalarla.
            return if !ICL {
                self.mc_kenar_genel(plane, ref_idx, bx, by, bw4, bh4, mv, filter2d, out)
            } else if g.bpp == 2 {
                self.mc_kenar_icl::<true>(plane, ref_idx, bx, by, bw4, bh4, mv, filter2d, out)
            } else {
                self.mc_kenar_icl::<false>(plane, ref_idx, bx, by, bw4, bh4, mv, filter2d, out)
            };
        }
        let bpp = usize::from(g.bpp);
        let dolgu_ofs = (dy as usize - 3) * ss + (dx as usize - 3) * bpp;
        let src = &data[dolgu_ofs..];
        let f = usize::from(filter2d);
        // 8 bpc AVX512ICL doğrudan çağrı: sözleşme (şekil, kaynak ve hedef
        // uzunluğu) burada açıkça sağlanıyorsa çekirdeğin giriş denetimi
        // atlanır (çekirdekler dilim denetimlidir: ihlal panik, bellek dışı
        // erişim değil). Kaynak uzunluğu `g.kaynak8` ile kare başına kanıtlıdır
        // (yukarıdaki süzgeç penceresi içeride denetiminden sonra). Sağlanmıyorsa
        // `mc_sik_yedek` (tam denetimli yol).
        if ICL
            && let Some(t) = self.bdsp.mc_paketli8()
            && g.kaynak8
            && (pw.wrapping_sub(2) < 127)
            && (pw & pw.wrapping_sub(1) == 0)
            && (ph.wrapping_sub(2) < 127)
            && (ph & 1 == 0)
        {
            match out {
                McOut::Pic { plane, x, y } => {
                    let off = self.pic.off(*plane, *x, *y);
                    let ds = self.pic.stride[*plane];
                    let dst = &mut self.pic.data[*plane][off..];
                    if (ds >= pw) && (ph - 1).saturating_mul(ds) + pw <= dst.len() {
                        mc_put_onayli(t, f, dst, ds, src, ss, pw, ph, mx_put, my_put);
                        return true;
                    }
                }
                McOut::Bytes { dst, stride, off } => {
                    let dst = &mut dst[*off..];
                    if (*stride >= pw) && (ph - 1).saturating_mul(*stride) + pw <= dst.len() {
                        mc_put_onayli(t, f, dst, *stride, src, ss, pw, ph, mx_put, my_put);
                        return true;
                    }
                }
                McOut::Prep { tmp } => {
                    if pw * ph <= tmp.len() {
                        mc_prep_onayli(t, f, tmp, src, ss, pw, ph, mx_put, my_put);
                        return true;
                    }
                }
            }
        }
        // 10/12 bpc AVX512ICL doğrudan çağrı: aynı sözleşme mantığı (`g.kaynak16`;
        // hedef/`tmp` uzunluğu burada açıkça denetlenir); aksi hâlde yedek yol.
        if ICL
            && let Some(t) = self.bdsp.mc_paketli16()
            && g.kaynak16
            && (pw.wrapping_sub(2) < 127)
            && (pw & pw.wrapping_sub(1) == 0)
            && (ph.wrapping_sub(2) < 127)
            && (ph & 1 == 0)
        {
            let bmax = self.bd.max_sample() as u16;
            match out {
                McOut::Pic { plane, x, y } => {
                    let off = self.pic.off(*plane, *x, *y);
                    let ds = self.pic.stride[*plane];
                    let dst = &mut self.pic.data[*plane][off..];
                    if (ds >= 2 * pw) && (ph - 1).saturating_mul(ds) + 2 * pw <= dst.len() {
                        mc_put16_onayli(t, f, dst, ds, src, ss, pw, ph, mx_put, my_put, bmax);
                        return true;
                    }
                }
                McOut::Bytes { dst, stride, off } => {
                    let dst = &mut dst[*off..];
                    if (*stride >= 2 * pw) && (ph - 1).saturating_mul(*stride) + 2 * pw <= dst.len()
                    {
                        mc_put16_onayli(t, f, dst, *stride, src, ss, pw, ph, mx_put, my_put, bmax);
                        return true;
                    }
                }
                McOut::Prep { tmp } => {
                    if pw * ph <= tmp.len() {
                        mc_prep16_onayli(t, f, tmp, src, ss, pw, ph, mx_put, my_put, bmax);
                        return true;
                    }
                }
            }
        }
        if ICL {
            self.mc_sik_yedek(f, out, src, ss, pw, ph, mx_put, my_put);
        } else {
            self.mc_sik_yuva(f, out, src, ss, pw, ph, mx_put, my_put);
        }
        true
    }

    /// [`Self::mc_sik`] sınır bloğu yolu (AVX512ICL, ölçeksiz, iz kapalı; `B16` = 10/12 bpc):
    /// süzgeç penceresi referans düzleminin dışına taşıyorsa dav1d `mc()` koşuluyla
    /// (`recon_tmpl.c:966-990`; kesri sıfır eksende pay gerekmez) ya referansı doğrudan
    /// okur ya da `emu_edge` ile dolgu tamponu kurup çekirdeği ona uygular. Sonuç
    /// [`Self::mc_block_genel`] ile aynıdır; sağlanmayan koşulda yan etki (dolgu tamponu
    /// dışında) olmadan `false` döner ve çağıran genel yola düşer.
    #[allow(clippy::too_many_arguments)]
    #[inline(never)]
    fn mc_kenar_icl<const B16: bool>(
        &mut self,
        plane: usize,
        ref_idx: usize,
        bx: usize,
        by: usize,
        bw4: usize,
        bh4: usize,
        mv: Mv,
        filter2d: u8,
        out: &mut McOut<'_>,
    ) -> bool {
        let Some(t) = (if B16 {
            self.bdsp.mc_paketli16()
        } else {
            self.bdsp.mc_paketli8()
        }) else {
            return false;
        };
        let g = self.mc_geo[ref_idx][plane];
        if !(if B16 { g.hizli16 } else { g.hizli8 }) | (filter2d > 9) {
            return false;
        }
        let (pw, ph) = (bw4 * g.hm, bh4 * g.vm);
        if !((pw.wrapping_sub(2) < 127)
            & (pw & pw.wrapping_sub(1) == 0)
            & (ph.wrapping_sub(2) < 127)
            & (ph & 1 == 0))
        {
            return false;
        }
        let bpp = 1 + usize::from(B16);
        let (bd, bmax) = (self.bd, self.bd.max_sample() as u16);
        let (mvx, mvy) = (i32::from(mv.x), i32::from(mv.y));
        let mx_put = ((mvx & g.mmx) << g.shx) as u8;
        let my_put = ((mvy & g.mmy) << g.shy) as u8;
        let dx = (bx * g.hm) as i32 + (mvx >> g.sx3);
        let dy = (by * g.vm) as i32 + (mvy >> g.sy3);
        let (pwi, phi) = (pw as i32, ph as i32);
        let (mxn, myn) = (i32::from(mx_put != 0), i32::from(my_put != 0));
        let ss = g.stride;
        // Tam piksel (kesir yok) ve blok düzlemin içinde: süzgeç payı gerekmez
        // (dav1d `mc()` koşulu); dolgu tamponu yerine doğrudan kopya.
        if (mx_put | my_put) == 0
            && (dx >= 0)
            && (dy >= 0)
            && (dx + pwi <= g.w)
            && (dy + phi <= g.h)
        {
            let so = dy as usize * ss + dx as usize * bpp;
            let satir = pw * bpp;
            if ss >= satir && (ph - 1) * ss + satir <= g.data.len().saturating_sub(so) {
                match out {
                    McOut::Bytes { dst, stride, off } => {
                        if *stride >= satir && (ph - 1) * *stride + satir <= dst.len() - *off {
                            for r in 0..ph {
                                dst[*off + r * *stride..][..satir]
                                    .copy_from_slice(&g.data[so + r * ss..][..satir]);
                            }
                            return true;
                        }
                    }
                    McOut::Prep { tmp } => {
                        if pw * ph <= tmp.len() {
                            let ib = if bmax == 4095 { 2 } else { 4 };
                            for r in 0..ph {
                                let s = &g.data[so + r * ss..][..satir];
                                let d = &mut tmp[r * pw..][..pw];
                                if B16 {
                                    for (o, c) in d.iter_mut().zip(s.as_chunks::<2>().0) {
                                        let p = u16::from_le_bytes(*c);
                                        *o = ((p << ib) as i16).wrapping_sub(8192);
                                    }
                                } else {
                                    for (o, &p) in d.iter_mut().zip(s) {
                                        *o = i16::from(p) << 4;
                                    }
                                }
                            }
                            return true;
                        }
                    }
                    McOut::Pic { .. } => {}
                }
            }
        }
        let dolgu_ofs = (i64::from(dy) - 3) * ss as i64 + (i64::from(dx) - 3) * bpp as i64;
        let dogrudan = !((dx < 3 * mxn)
            | (dy < 3 * myn)
            | (dx + pwi + 4 * mxn > g.w)
            | (dy + phi + 4 * myn > g.h))
            && dolgu_ofs >= 0
            && ss >= (pw + 7) * bpp
            && (ph + 6)
                .checked_mul(ss)
                .and_then(|v| v.checked_add((pw + 7) * bpp + crate::dsp::mc::MC_KUYRUK))
                .and_then(|v| v.checked_add(dolgu_ofs as usize))
                .is_some_and(|son| son <= g.data.len());
        let f = usize::from(filter2d);
        let emu = self.bdsp.mc().emu_edge;
        let (src, sstride): (&[u8], usize) = if dogrudan {
            (&g.data[dolgu_ofs as usize..], ss)
        } else {
            let p = EmuPencere::yeni(pw, ph, dx, dy, mxn, myn, bpp);
            let buf = self.scratch.emu_edge.get_mut(p.kayma..).unwrap_or_default();
            // 8 bpc: işlev işaretçisi ve genel giriş denetimleri atlanır (aynı çıktı).
            #[cfg(target_arch = "x86_64")]
            if !B16 {
                crate::dsp::x86::mc_kenar::emu_edge_icl_dogrudan(
                    t,
                    p.bw,
                    p.bh,
                    g.w as usize,
                    g.h as usize,
                    p.x,
                    p.y,
                    buf,
                    192,
                    g.data,
                    ss,
                );
            } else {
                emu(
                    p.bw,
                    p.bh,
                    g.w as usize,
                    g.h as usize,
                    p.x,
                    p.y,
                    buf,
                    192 * bpp,
                    g.data,
                    ss,
                    bd,
                    bmax,
                );
            }
            #[cfg(not(target_arch = "x86_64"))]
            emu(
                p.bw,
                p.bh,
                g.w as usize,
                g.h as usize,
                p.x,
                p.y,
                buf,
                192 * bpp,
                g.data,
                ss,
                bd,
                bmax,
            );
            (&self.scratch.emu_edge, 192 * bpp)
        };
        match out {
            McOut::Pic { plane, x, y } => {
                let off = self.pic.off(*plane, *x, *y);
                let ds = self.pic.stride[*plane];
                let dst = &mut self.pic.data[*plane][off..];
                if (ds >= pw * bpp) && (ph - 1).saturating_mul(ds) + pw * bpp <= dst.len() {
                    if B16 {
                        mc_put16_onayli(t, f, dst, ds, src, sstride, pw, ph, mx_put, my_put, bmax);
                    } else {
                        mc_put_onayli(t, f, dst, ds, src, sstride, pw, ph, mx_put, my_put);
                    }
                    return true;
                }
            }
            McOut::Bytes { dst, stride, off } => {
                let dst = &mut dst[*off..];
                if (*stride >= pw * bpp) && (ph - 1).saturating_mul(*stride) + pw * bpp <= dst.len()
                {
                    if B16 {
                        mc_put16_onayli(
                            t, f, dst, *stride, src, sstride, pw, ph, mx_put, my_put, bmax,
                        );
                    } else {
                        mc_put_onayli(t, f, dst, *stride, src, sstride, pw, ph, mx_put, my_put);
                    }
                    return true;
                }
            }
            McOut::Prep { tmp } => {
                if pw * ph <= tmp.len() {
                    if B16 {
                        mc_prep16_onayli(t, f, tmp, src, sstride, pw, ph, mx_put, my_put, bmax);
                    } else {
                        mc_prep_onayli(t, f, tmp, src, sstride, pw, ph, mx_put, my_put);
                    }
                    return true;
                }
            }
        }
        false
    }

    /// [`Self::mc_sik`] sınır bloğu yolu, AVX512ICL dışı profiller (AVX2 / SSSE3 / NEON / skaler;
    /// her bit derinliği): süzgeç penceresi referans düzleminin dışına taşıyorsa dav1d `mc()`
    /// koşuluyla (`recon_tmpl.c:966-990`; kesri sıfır eksende pay gerekmez) ya referansı doğrudan
    /// okur ya da `emu_edge` yuvasıyla dolgu tamponu kurar; çekirdek çağrısı
    /// [`Self::mc_sik_yuva`] (denetimli yuvalar). Çağıran `g.ok`'u (ölçeksiz, iz kapalı,
    /// tamamlanmış referans) ve pencerenin içeride olmadığını sağlamıştır; çıktı
    /// [`Self::mc_block_genel`]'in aynı dalıyla birebir aynıdır (blok başına iz değişkenleri ve
    /// referans / geometri yeniden türetmesi yok). Blok dolgu tamponuna sığmıyorsa yan etkisiz
    /// `false`.
    #[allow(clippy::too_many_arguments)]
    #[inline(never)]
    fn mc_kenar_genel(
        &mut self,
        plane: usize,
        ref_idx: usize,
        bx: usize,
        by: usize,
        bw4: usize,
        bh4: usize,
        mv: Mv,
        filter2d: u8,
        out: &mut McOut<'_>,
    ) -> bool {
        let g = self.mc_geo[ref_idx][plane];
        let (pw, ph) = (bw4 * g.hm, bh4 * g.vm);
        // Dolgu tamponu satır adımı 192 örnek: `pw + 7 <= 192`; `mc_block_genel` ile aynı tampon.
        if (pw > 128) | (ph > 128) {
            return false;
        }
        let bpp = usize::from(g.bpp);
        let (mvx, mvy) = (i32::from(mv.x), i32::from(mv.y));
        let mx_put = ((mvx & g.mmx) << g.shx) as u8;
        let my_put = ((mvy & g.mmy) << g.shy) as u8;
        let dx = (bx * g.hm) as i32 + (mvx >> g.sx3);
        let dy = (by * g.vm) as i32 + (mvy >> g.sy3);
        let (mxn, myn) = (i32::from(mx_put != 0), i32::from(my_put != 0));
        let ss = g.stride;
        let f = usize::from(filter2d);
        if let Some(dolgu_ofs) = g.kenar_dogrudan(g.data.len(), dx, dy, pw, ph, mxn, myn) {
            self.mc_sik_yuva(f, out, &g.data[dolgu_ofs..], ss, pw, ph, mx_put, my_put);
            return true;
        }
        let mut buf = core::mem::take(&mut self.scratch.emu_edge);
        let p = EmuPencere::yeni(pw, ph, dx, dy, mxn, myn, bpp);
        (self.bdsp.mc().emu_edge)(
            p.bw,
            p.bh,
            g.w as usize,
            g.h as usize,
            p.x,
            p.y,
            buf.get_mut(p.kayma..).unwrap_or_default(),
            192 * bpp,
            g.data,
            ss,
            self.bd,
            self.bd.max_sample() as u16,
        );
        self.mc_sik_yuva(f, out, &buf, 192 * bpp, pw, ph, mx_put, my_put);
        self.scratch.emu_edge = buf;
        true
    }

    /// Tek referanslı, OBMC'siz kroma çifti (U ve V), AVX512ICL dışı profiller: iki düzlemin
    /// geometrisi aynıysa (`McGeo::uv_ayni`) vektör / ofset hesabı ve pencere denetimi bir kez
    /// yapılır, çekirdek iki düzlem için art arda çağrılır. Tam piksel kopya, içerideki pencere
    /// ve sınır bloğu ([`Self::mc_kenar_genel`] koşuluyla doğrudan okuma ya da `emu_edge`) burada
    /// biter; çıktı düzlem düzlem [`Self::mc_block`] ile aynıdır. Uygun değilse yan etkisiz
    /// `false`.
    #[allow(clippy::too_many_arguments)]
    #[inline(never)]
    fn mc_uv_genel(
        &mut self,
        ref_idx: usize,
        bx: usize,
        by: usize,
        bw4: usize,
        bh4: usize,
        mv: Mv,
        filter2d: u8,
        x: usize,
        y: usize,
    ) -> bool {
        let g = &self.mc_geo[ref_idx][1];
        let ds = self.pic.stride[1];
        let (pw, ph) = (bw4 * g.hm, bh4 * g.vm);
        // Dolgu tamponu satır adımı 192 örnek: `pw + 7 <= 192`.
        if !g.ok
            | !g.uv_ayni
            | (filter2d > 9)
            | (self.pic.stride[2] != ds)
            | (pw > 128)
            | (ph > 128)
        {
            return false;
        }
        let bpp = usize::from(g.bpp);
        let (mvx, mvy) = (i32::from(mv.x), i32::from(mv.y));
        let mx_put = ((mvx & g.mmx) << g.shx) as u8;
        let my_put = ((mvy & g.mmy) << g.shy) as u8;
        let dx = (bx * g.hm) as i32 + (mvx >> g.sx3);
        let dy = (by * g.vm) as i32 + (mvy >> g.sy3);
        let (pwi, phi) = (pw as i32, ph as i32);
        let ss = g.stride;
        let v = self.mc_geo[ref_idx][2].data;
        let cift = [
            (1usize, self.pic.off(1, x, y), g.data),
            (2usize, self.pic.off(2, x, y), v),
        ];
        if (mx_put | my_put) == 0 && ((dx >= 0) & (dy >= 0) & (dx + pwi <= g.w) & (dy + phi <= g.h))
        {
            let so = dy as usize * ss + dx as usize * bpp;
            macro_rules! satirlar {
                ($n:literal) => {
                    for (pl, off, data) in cift {
                        tam_kopya::<$n>(&mut self.pic.data[pl], off, ds, data, so, ss, ph);
                    }
                };
            }
            match pw * bpp {
                2 => satirlar!(2),
                4 => satirlar!(4),
                8 => satirlar!(8),
                16 => satirlar!(16),
                32 => satirlar!(32),
                64 => satirlar!(64),
                128 => satirlar!(128),
                256 => satirlar!(256),
                _ => return false,
            }
            return true;
        }
        let put = self.bdsp.mc().mc[usize::from(filter2d)];
        let (bd, bmax) = (self.bd, self.bd.max_sample() as u16);
        let (mxn, myn) = (i32::from(mx_put != 0), i32::from(my_put != 0));
        let icerde = (dx >= 3) & (dy >= 3) & (dx + pwi + 4 <= g.w) & (dy + phi + 4 <= g.h);
        let dolgu_ofs = if icerde {
            Some((dy as usize - 3) * ss + (dx as usize - 3) * bpp)
        } else {
            g.kenar_dogrudan(g.data.len().min(v.len()), dx, dy, pw, ph, mxn, myn)
        };
        if let Some(dolgu_ofs) = dolgu_ofs {
            for (pl, off, data) in cift {
                let dst = &mut self.pic.data[pl][off..];
                put(
                    dst,
                    ds,
                    &data[dolgu_ofs..],
                    ss,
                    pw,
                    ph,
                    mx_put,
                    my_put,
                    bd,
                    bmax,
                );
            }
            return true;
        }
        let emu = self.bdsp.mc().emu_edge;
        let p = EmuPencere::yeni(pw, ph, dx, dy, mxn, myn, bpp);
        let buf = &mut self.scratch.emu_edge[..];
        for (pl, off, data) in cift {
            emu(
                p.bw,
                p.bh,
                g.w as usize,
                g.h as usize,
                p.x,
                p.y,
                buf.get_mut(p.kayma..).unwrap_or_default(),
                192 * bpp,
                data,
                ss,
                bd,
                bmax,
            );
            let dst = &mut self.pic.data[pl][off..];
            put(dst, ds, buf, 192 * bpp, pw, ph, mx_put, my_put, bd, bmax);
        }
        true
    }

    /// Tek referanslı, OBMC'siz kroma çifti (U ve V) için [`Self::mc_sik`]:
    /// iki düzlemin geometrisi aynıysa (`McGeo::uv_ayni`) vektör/ofset hesabı,
    /// pencere ve sözleşme denetimleri bir kez yapılır; iki düzlem için çekirdek
    /// çağrısı ayrı ayrı yapılır. Her iki hedef de denetlendikten sonra yazılır;
    /// işi yaptıysa `true`, aksi hâlde yan etki yoktur ve çağıran düzlem düzlem
    /// [`Self::mc_block`]'a düşer.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    fn mc_sik_uv(
        &mut self,
        ref_idx: usize,
        bx: usize,
        by: usize,
        bw4: usize,
        bh4: usize,
        mv: Mv,
        filter2d: u8,
        x: usize,
        y: usize,
    ) -> bool {
        let g = &self.mc_geo[ref_idx][1];
        if !g.ok | !g.uv_ayni | (filter2d > 9) {
            return false;
        }
        let ds = self.pic.stride[1];
        if self.pic.stride[2] != ds {
            return false;
        }
        let (hm, vm) = (g.hm, g.vm);
        let (pw, ph) = (bw4 * hm, bh4 * vm);
        let (mvx, mvy) = (i32::from(mv.x), i32::from(mv.y));
        let mx_put = ((mvx & g.mmx) << g.shx) as u8;
        let my_put = ((mvy & g.mmy) << g.shy) as u8;
        let dx = (bx * hm) as i32 + (mvx >> g.sx3);
        let dy = (by * vm) as i32 + (mvy >> g.sy3);
        let (pwi, phi) = (pw as i32, ph as i32);
        let ss = g.stride;
        let (d1, d2) = (g.data, self.mc_geo[ref_idx][2].data);
        let (off1, off2) = (self.pic.off(1, x, y), self.pic.off(2, x, y));
        // Geniş blokta kopyayı da doğrudan AVX-512 çekirdeği yapar (bkz. [`Self::mc_sik`]).
        let genis_cekirdek = pw >= 32
            && ((self.bdsp.mc_paketli8().is_some() && g.kaynak8)
                || (self.bdsp.mc_paketli16().is_some() && g.kaynak16))
            && ((dx >= 3) & (dy >= 3) & (dx + pwi + 4 <= g.w) & (dy + phi + 4 <= g.h));
        if !genis_cekirdek
            && (mx_put | my_put) == 0
            && (g.bpp == 1 || g.bpp == 2)
            && (dx >= 0)
            && (dy >= 0)
            && (dx + pwi <= g.w)
            && (dy + phi <= g.h)
        {
            let bpp = usize::from(g.bpp);
            let so = dy as usize * ss + dx as usize * bpp;
            macro_rules! satirlar {
                ($n:literal) => {{
                    for (pl, off, data) in [(1usize, off1, d1), (2usize, off2, d2)] {
                        tam_kopya::<$n>(&mut self.pic.data[pl], off, ds, data, so, ss, ph);
                    }
                }};
            }
            match pw * bpp {
                2 => satirlar!(2),
                4 => satirlar!(4),
                8 => satirlar!(8),
                16 => satirlar!(16),
                32 => satirlar!(32),
                64 => satirlar!(64),
                128 => satirlar!(128),
                256 => satirlar!(256),
                _ => return false,
            }
            return true;
        }
        // Paketli (AVX512ICL) doğrudan çekirdek yoksa (AVX2/SSSE3/skaler) bu işlev
        // tam piksel kopyasından başka iş yapamaz: pencere, şekil ve hedef
        // denetimlerini yapıp sonunda `false` dönmek çağıranın düzlem düzlem
        // yolunda çift iş olur.
        if !((self.bdsp.mc_paketli8().is_some() && g.kaynak8)
            || (self.bdsp.mc_paketli16().is_some() && g.kaynak16))
        {
            return false;
        }
        if !((dx >= 3) & (dy >= 3) & (dx + pwi + 4 <= g.w) & (dy + phi + 4 <= g.h)) {
            return false;
        }
        let bpp = usize::from(g.bpp);
        let dolgu_ofs = (dy as usize - 3) * ss + (dx as usize - 3) * bpp;
        let (s1, s2) = (&d1[dolgu_ofs..], &d2[dolgu_ofs..]);
        let f = usize::from(filter2d);
        let sekil_ok = (pw.wrapping_sub(2) < 127)
            && (pw & pw.wrapping_sub(1) == 0)
            && (ph.wrapping_sub(2) < 127)
            && (ph & 1 == 0);
        if !sekil_ok {
            return false;
        }
        let bayt = pw * bpp;
        let hedef_ok = ds >= bayt
            && (ph - 1).saturating_mul(ds) + bayt <= self.pic.data[1][off1..].len()
            && (ph - 1).saturating_mul(ds) + bayt <= self.pic.data[2][off2..].len();
        if !hedef_ok {
            return false;
        }
        if let Some(t) = self.bdsp.mc_paketli8()
            && g.kaynak8
        {
            mc_put_onayli(
                t,
                f,
                &mut self.pic.data[1][off1..],
                ds,
                s1,
                ss,
                pw,
                ph,
                mx_put,
                my_put,
            );
            mc_put_onayli(
                t,
                f,
                &mut self.pic.data[2][off2..],
                ds,
                s2,
                ss,
                pw,
                ph,
                mx_put,
                my_put,
            );
            return true;
        }
        if let Some(t) = self.bdsp.mc_paketli16()
            && g.kaynak16
        {
            let bmax = self.bd.max_sample() as u16;
            mc_put16_onayli(
                t,
                f,
                &mut self.pic.data[1][off1..],
                ds,
                s1,
                ss,
                pw,
                ph,
                mx_put,
                my_put,
                bmax,
            );
            mc_put16_onayli(
                t,
                f,
                &mut self.pic.data[2][off2..],
                ds,
                s2,
                ss,
                pw,
                ph,
                mx_put,
                my_put,
                bmax,
            );
            return true;
        }
        false
    }

    /// AVX512ICL'de [`Self::mc_sik`]'in tam denetimli yedeği (onaysız doğrudan çağrı ya da
    /// işlev işaretçisi yuvası): sık yolun yazmaç baskısını artırmaması için
    /// satır dışıdır.
    #[allow(clippy::too_many_arguments)]
    #[inline(never)]
    #[cold]
    fn mc_sik_yedek(
        &mut self,
        f: usize,
        out: &mut McOut<'_>,
        src: &[u8],
        ss: usize,
        pw: usize,
        ph: usize,
        mx_put: u8,
        my_put: u8,
    ) {
        let mcd = self.bdsp.mc_paketli8();
        self.mc_yuva_cagir(mcd, f, out, src, ss, pw, ph, mx_put, my_put);
    }

    /// AVX512ICL dışı profillerde [`Self::mc_sik`]'in çekirdek çağrısı (işlev işaretçisi yuvası).
    /// Bu profillerde bütün içerideki bloklar buradan geçer, bu yüzden soğuk işaretli değildir.
    #[allow(clippy::too_many_arguments)]
    #[inline(never)]
    fn mc_sik_yuva(
        &mut self,
        f: usize,
        out: &mut McOut<'_>,
        src: &[u8],
        ss: usize,
        pw: usize,
        ph: usize,
        mx_put: u8,
        my_put: u8,
    ) {
        self.mc_yuva_cagir(None, f, out, src, ss, pw, ph, mx_put, my_put);
    }

    /// [`Self::mc_sik_yedek`] ve [`Self::mc_sik_yuva`] ortak gövdesi.
    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    fn mc_yuva_cagir(
        &mut self,
        mcd: Option<crate::cpu::Avx512IclToken>,
        f: usize,
        out: &mut McOut<'_>,
        src: &[u8],
        ss: usize,
        pw: usize,
        ph: usize,
        mx_put: u8,
        my_put: u8,
    ) {
        let (bd, bmax) = (self.bd, self.bd.max_sample() as u16);
        let mc = self.bdsp.mc();
        match out {
            McOut::Pic { plane, x, y } => {
                let off = self.pic.off(*plane, *x, *y);
                let ds = self.pic.stride[*plane];
                let dst = &mut self.pic.data[*plane][off..];
                mc_put_cagir(
                    mc, mcd, f, dst, ds, src, ss, pw, ph, mx_put, my_put, bd, bmax,
                );
            }
            McOut::Bytes { dst, stride, off } => {
                let dst = &mut dst[*off..];
                mc_put_cagir(
                    mc, mcd, f, dst, *stride, src, ss, pw, ph, mx_put, my_put, bd, bmax,
                );
            }
            McOut::Prep { tmp } => {
                mc_prep_cagir(mc, mcd, f, tmp, src, ss, pw, ph, mx_put, my_put, bd, bmax);
            }
        }
    }

    /// `mc()` (`recon_tmpl.c:938-1048`) — tek blok MC; ölçekli referans dâhil.
    ///
    /// `out` hedefi seçer: kare düzlemi (`dst8`), ham bayt dilimi (OBMC
    /// `lap`) ya da `i16` ara tampon (`tmp`, compound).
    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    fn mc_block<const ICL: bool>(
        &mut self,
        plane: usize,
        ref_idx: usize,
        bx: usize,
        by: usize,
        bw4: usize,
        bh4: usize,
        mv: Mv,
        filter2d: u8,
        mut out: McOut<'_>,
    ) -> Result<()> {
        // Sık yol yalnız tamamlanmış referansta açıktır (`McGeo::ok`); tamamlanmamış (ilerlemeli)
        // referansta blok `mc_block_genel`e düşer ve pencerenin en alt satırı kesinleşene dek
        // orada bekler (dav1d `mc_lowest_px` + `thread_picture_wait`). Böylece ST ve tamamlanmış
        // referanslarda sık yola hiçbir komut eklenmez.
        if self.mc_sik::<ICL>(plane, ref_idx, bx, by, bw4, bh4, mv, filter2d, &mut out) {
            return Ok(());
        }
        self.mc_block_genel(plane, ref_idx, bx, by, bw4, bh4, mv, filter2d, out)
    }

    /// Bu MC okumasının ihtiyaç duyduğu referans düzlem satırı sınırı (dışlayıcı).
    /// dav1d `mc_lowest_px`: `(by4 + bh4) * v_mul + (mvy >> (3 + ss_ver)) + 4 * (kesir != 0)`;
    /// burada kesir için her zaman 4 ve MC çekirdeklerinin `MC_KUYRUK` taşması için 1 satır pay.
    /// Ölçekli referansta tüm kare beklenir.
    #[inline]
    fn mc_lowest_row(&self, plane: usize, ref_idx: usize, by: usize, bh4: usize, mv: Mv) -> i32 {
        if (self.svc[ref_idx][0].scale | self.svc[ref_idx][1].scale) != 0 {
            return i32::MAX;
        }
        mc_alt_satir(if plane != 0 { self.ss_ver } else { 0 }, by, bh4, mv.y)
    }

    /// İlerlemeli referansta bu MC okumasının satırları kesinleşmemişse bekler (yalnız
    /// `mc_block_genel` çağırır; sık yolda yoktur).
    #[inline(always)]
    fn mc_bekle(
        &mut self,
        plane: usize,
        ref_idx: usize,
        by: usize,
        bh4: usize,
        mv: Mv,
    ) -> Result<()> {
        let need = self.mc_lowest_row(plane, ref_idx, by, bh4, mv);
        if need > self.mc_avail[ref_idx][plane] {
            self.ref_bekle(ref_idx, plane, need)?;
        }
        Ok(())
    }

    /// Referans düzleminde `need` satırı kesinleşene dek bekler ve `mc_geo` dilimlerini tazeler.
    #[cold]
    #[inline(never)]
    fn ref_bekle(&mut self, ref_idx: usize, plane: usize, need: i32) -> Result<()> {
        let refs: &'a [Option<Arc<RefFrame>>; 8] = self.refs;
        let slot = usize::from(self.hdr.refidx[ref_idx] as u8);
        let rf = refs
            .get(slot)
            .and_then(|r| r.as_deref())
            .ok_or(Error::Unsupported("referans çözülmedi: inter referans"))?;
        let cancel = self.cancel.unwrap_or(&NEVER_IPTAL);
        let t0 = crate::decode::zaman::simdi();
        rf.pic
            .wait_plane_rows(plane, need.max(0) as usize, cancel)
            .map_err(|_| Error::Unsupported("referans çözülmedi: inter referans"))?;
        crate::decode::zaman::bekleme("bekle_px", rf.origin_task_id, need.max(0) as u64, t0);
        for p in 0..3 {
            let (data, av) = rf.pic.plane_snapshot(p);
            self.mc_geo[ref_idx][p].data = data;
            self.mc_geo[ref_idx][p].tam = av == i32::MAX;
            self.mc_avail[ref_idx][p] = av;
        }
        McGeo::satir_bayraklari(&mut self.mc_geo[ref_idx]);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    #[inline(never)]
    fn mc_block_genel(
        &mut self,
        plane: usize,
        ref_idx: usize,
        bx: usize,
        by: usize,
        bw4: usize,
        bh4: usize,
        mv: Mv,
        filter2d: u8,
        out: McOut<'_>,
    ) -> Result<()> {
        if self.ilerlemeli_ref {
            self.mc_bekle(plane, ref_idx, by, bh4, mv)?;
        }
        let ref_slot = usize::from(self.hdr.refidx[ref_idx] as u8);
        let ref_frame = self
            .refs
            .get(ref_slot)
            .and_then(|r| r.as_deref())
            .ok_or(Error::Unsupported("referans çözülmedi: inter referans"))?;
        let refp = &ref_frame.pic;
        // Düzlem verisi `mc_geo` anlık görüntüsünden (ilerlemeli referansta yukarıdaki bekleme
        // tazelemiştir): blok başına atomik yükleme/önek hesabı yapılmaz (ST'de komut sıfır).
        let refdata: &[u8] = self.mc_geo[ref_idx][plane].data;
        let ss_hor = if plane != 0 { self.ss_hor } else { 0 };
        let ss_ver = if plane != 0 { self.ss_ver } else { 0 };
        let h_mul = 4 >> ss_hor;
        let v_mul = 4 >> ss_ver;
        let pw = bw4 * h_mul;
        let ph = bh4 * v_mul;
        let bpp = self.bd.bytes_per_sample();
        let bmax = self.bd.max_sample() as u16;
        let bd = self.bd;
        let mc = self.bdsp.mc();
        let mc_dogrudan = self.bdsp.mc_paketli8();
        let Some(f2d) = crate::dsp::mc::Filter2d::from_index(usize::from(filter2d)) else {
            return Err(Error::InvalidData("geçersiz interp filtresi"));
        };
        let trace_on = dsp_trace().frame_ok(self.frame_no);
        let scaled = self.svc[ref_idx][0].scale != 0 || self.svc[ref_idx][1].scale != 0;

        // `src` = filtre penceresinin sol-üstü (blok kaynağı − 3).
        let mut emu: Option<Vec<u8>> = None;
        let mut src_off = 0usize;
        let src_stride;
        let mut mx_put: u8 = 0;
        let mut my_put: u8 = 0;
        let mut mx_i = 0i32;
        let mut my_i = 0i32;
        let mut step_x = 0i32;
        let mut step_y = 0i32;
        // dav1d `mc()` (`recon_tmpl.c:966-990,1015-1040`) `emu_edge` koşulu ve
        // parametreleri. İz iki tarafta aynı satırları üretsin diye Rust'ın
        // (daha korumacı) koşulundan ayrı tutulur; Rust `src` sözleşmesi
        // dolgu hücresini gösterdiğinden gerçek emu kullanımı değişmez
        // (emu iç bölgede de birebir aynı pikselleri kopyalar).
        let emu_c;
        let emu_cbw;
        let emu_cbh;
        let emu_ciw;
        let emu_cih;
        let emu_cx;
        let emu_cy;
        let emu_hoff;
        let emu_voff;
        let emu_cstride;
        let trace_sx_c;
        let trace_sy_c;
        if !scaled {
            let mvx = i32::from(mv.x);
            let mvy = i32::from(mv.y);
            let mx = mvx & (15 >> u32::from(ss_hor == 0));
            let my = mvy & (15 >> u32::from(ss_ver == 0));
            let dx = bx as i32 * h_mul as i32 + (mvx >> (3 + ss_hor));
            let dy = by as i32 * v_mul as i32 + (mvy >> (3 + ss_ver));
            let w = ((refp.width + ss_hor) >> ss_hor) as i32;
            let h = ((refp.height + ss_ver) >> ss_ver) as i32;
            mx_put = (mx << u32::from(ss_hor == 0)) as u8;
            my_put = (my << u32::from(ss_ver == 0)) as u8;
            let interior = dx >= 3 && dy >= 3 && dx + pw as i32 + 4 <= w && dy + ph as i32 + 4 <= h;
            // dav1d koşulu (`recon_tmpl.c:966-990`): kesri sıfır olan eksende
            // süzgeç komşu okumaz, pay gerekmez. Dolgu hücresi (satır −3,
            // sütun −3) düzlem belleğinin içindeyse ve SIMD sözleşmesinin
            // uzunluğu karşılanıyorsa `emu_edge` atlanır: çekirdek o eksende
            // yalnız blok piksellerini (referansın içinde) kullanır.
            let ss = refp.stride[plane];
            let dolgu_ofs = (dy - 3) * ss as i32 + (dx - 3) * bpp as i32;
            let mxn0 = i32::from(mx_put != 0);
            let myn0 = i32::from(my_put != 0);
            let dav1d_ic = !(dx < 3 * mxn0
                || dy < 3 * myn0
                || dx + pw as i32 + 4 * mxn0 > w
                || dy + ph as i32 + 4 * myn0 > h);
            // SIMD `put`/`prep` sözleşmesi satır adımının `(pw + 7) · bpp` bayttan az olmamasını da
            // ister; kare genişliği bloğa yakın küçük karelerde (ör. 128 piksel genişliğinde kare ve
            // 128 genişliğinde blok) adım daha küçüktür ve doğrudan çağrı skaler devre düşerdi.
            // `interior` kısayolu yalnız tüm referanslar **tamamlandığında** geçerlidir: tam düzlemde
            // pencere içerideyse çekirdeğin ihtiyaç duyduğu uzunluk (kuyruk dâhil) zaten vardır.
            // İlerlemeli (henüz bitmemiş) referansta dilim yayınlanmış önektir; pencere önekin içinde
            // olsa da çekirdeğin `MC_KUYRUK` taşması önek sonunu aşabilir (çekirdek sözleşme dışı
            // girdide skalere düşer: doğru ama yavaş). Orada uzunluk denetimi her zaman yapılır,
            // yetmezse `emu_edge` yolu kullanılır. (`ilerlemeli_ref` ST'de hep `false`: komut farkı yok.)
            let dogrudan = (!self.ilerlemeli_ref && interior)
                || (dav1d_ic
                    && dolgu_ofs >= 0
                    && ss >= (pw + 7) * bpp
                    && (ph + 6)
                        .checked_mul(ss)
                        .and_then(|v| v.checked_add((pw + 7) * bpp + crate::dsp::mc::MC_KUYRUK))
                        .and_then(|v| v.checked_add(dolgu_ofs as usize))
                        .is_some_and(|son| son <= refdata.len()));
            // Filtre penceresi referansın içindeyse ve iz kapalıysa
            // doğrudan aynı DSP yuvasına geç.
            if dogrudan && !trace_on {
                let src = &refdata[dolgu_ofs as usize..];
                match out {
                    McOut::Pic { plane, x, y } => {
                        let off = self.pic.off(plane, x, y);
                        let ds = self.pic.stride[plane];
                        crate::dsp::profil_olc!(
                            McMc,
                            mc_put_cagir(
                                mc,
                                mc_dogrudan,
                                f2d.index(),
                                &mut self.pic.data[plane][off..],
                                ds,
                                src,
                                ss,
                                pw,
                                ph,
                                mx_put,
                                my_put,
                                bd,
                                bmax
                            )
                        );
                    }
                    McOut::Bytes { dst, stride, off } => {
                        crate::dsp::profil_olc!(
                            McMc,
                            mc_put_cagir(
                                mc,
                                mc_dogrudan,
                                f2d.index(),
                                &mut dst[off..],
                                stride,
                                src,
                                ss,
                                pw,
                                ph,
                                mx_put,
                                my_put,
                                bd,
                                bmax
                            )
                        );
                    }
                    McOut::Prep { tmp } => {
                        crate::dsp::profil_olc!(
                            McMct,
                            mc_prep_cagir(
                                mc,
                                mc_dogrudan,
                                f2d.index(),
                                tmp,
                                src,
                                ss,
                                pw,
                                ph,
                                mx_put,
                                my_put,
                                bd,
                                bmax
                            )
                        );
                    }
                }
                return Ok(());
            }
            trace_sx_c = dx;
            trace_sy_c = dy;
            let mxn = i32::from(mx_put != 0);
            let myn = i32::from(my_put != 0);
            emu_c = dx < 3 * mxn
                || dy < 3 * myn
                || dx + pw as i32 + 4 * mxn > w
                || dy + ph as i32 + 4 * myn > h;
            emu_cbw = pw + 7 * mxn as usize;
            emu_cbh = ph + 7 * myn as usize;
            emu_ciw = w as usize;
            emu_cih = h as usize;
            emu_cx = dx - 3 * mxn;
            emu_cy = dy - 3 * myn;
            emu_hoff = (3 - 3 * mxn) as usize;
            emu_voff = (3 - 3 * myn) as usize;
            emu_cstride = 192 * bpp;
            if !interior {
                let mut buf = core::mem::take(&mut self.scratch.emu_edge);
                crate::dsp::profil_olc!(
                    McEmuEdge,
                    (mc.emu_edge)(
                        pw + 7,
                        ph + 7,
                        w as usize,
                        h as usize,
                        dx - 3,
                        dy - 3,
                        &mut buf,
                        192 * bpp,
                        refdata,
                        refp.stride[plane],
                        bd,
                        bmax,
                    )
                );
                src_stride = 192 * bpp;
                emu = Some(buf);
            } else {
                src_stride = refp.stride[plane];
                src_off = (dy as usize - 3) * refp.stride[plane] + (dx as usize - 3) * bpp;
            }
        } else {
            // `scale_mv` (`recon_tmpl.c:1001-1009`).
            let smp_x = self.svc[ref_idx][0];
            let smp_y = self.svc[ref_idx][1];
            let mvx = i32::from(mv.x);
            let mvy = i32::from(mv.y);
            let orig_pos_y = ((by * v_mul) << 4) as i32 + mvy * (1 << u32::from(ss_ver == 0));
            let orig_pos_x = ((bx * h_mul) << 4) as i32 + mvx * (1 << u32::from(ss_hor == 0));
            let scale_mv = |val: i32, scale: i32| -> i32 {
                let tmp = i64::from(val) * i64::from(scale) + i64::from(scale - 0x4000) * 8;
                let mag = ((tmp.abs() + 128) >> 8) as i32;
                (if tmp < 0 { -mag } else { mag }) + 32
            };
            let pos_x = scale_mv(orig_pos_x, smp_x.scale);
            let pos_y = scale_mv(orig_pos_y, smp_y.scale);
            let left = pos_x >> 10;
            let top = pos_y >> 10;
            let right = ((pos_x + (pw as i32 - 1) * smp_x.step) >> 10) + 1;
            let bottom = ((pos_y + (ph as i32 - 1) * smp_y.step) >> 10) + 1;
            let w = ((refp.width + ss_hor) >> ss_hor) as i32;
            let h = ((refp.height + ss_ver) >> ss_ver) as i32;
            trace_sx_c = left;
            trace_sy_c = top;
            emu_c = left < 3 || top < 3 || right + 4 > w || bottom + 4 > h;
            emu_cbw = (right - left + 7) as usize;
            emu_cbh = (bottom - top + 7) as usize;
            emu_ciw = w as usize;
            emu_cih = h as usize;
            emu_cx = left - 3;
            emu_cy = top - 3;
            emu_hoff = 0;
            emu_voff = 0;
            emu_cstride = 320 * bpp;
            if left < 3 || top < 3 || right + 4 > w || bottom + 4 > h {
                let mut buf = core::mem::take(&mut self.scratch.emu_edge);
                crate::dsp::profil_olc!(
                    McEmuEdge,
                    (mc.emu_edge)(
                        (right - left + 7) as usize,
                        (bottom - top + 7) as usize,
                        w as usize,
                        h as usize,
                        left - 3,
                        top - 3,
                        &mut buf,
                        320 * bpp,
                        refdata,
                        refp.stride[plane],
                        bd,
                        bmax,
                    )
                );
                src_stride = 320 * bpp;
                emu = Some(buf);
            } else {
                src_stride = refp.stride[plane];
                src_off = (top as usize - 3) * refp.stride[plane] + (left as usize - 3) * bpp;
            }
            mx_i = pos_x & 0x3ff;
            my_i = pos_y & 0x3ff;
            step_x = smp_x.step;
            step_y = smp_y.step;
        }
        let src: &[u8] = match &emu {
            Some(buf) => buf,
            None => &refdata[src_off..],
        };
        // `scripts/oracle/dsp_trace.c` `D` satırıyla aynı alanlar: kare,
        // işlev, filtre, blok (4x4), w, h, subpel/ölçek parametreleri,
        // kaynak yuvası (255 = `emu_edge`), kaynak (x,y).
        let (trace_fname, trace_mx, trace_my, trace_p1, trace_p2, trace_refpoc, trace_sx, trace_sy) =
            if trace_on {
                let (mxv, myv, p1, p2, fname) = if scaled {
                    (mx_i, my_i, step_x, step_y, "mcs")
                } else {
                    (i32::from(mx_put), i32::from(my_put), 0, 0, "mc")
                };
                // dav1d `emu_edge` çağırmadıysa `src` referans yuvasındadır
                // ve `trace_ref_slot` kaynak konumunu **merkez** olarak verir
                // (Rust `src`'si dolgu hücresidir: +3 px).
                let (refpoc, sx, sy) = if emu_c {
                    (255u32, 0u32, 0u32)
                } else {
                    let poc = u32::from(ref_frame.hdr.frame_offset);
                    (
                        poc,
                        u32::try_from(trace_sx_c).unwrap_or(0),
                        u32::try_from(trace_sy_c).unwrap_or(0),
                    )
                };
                (fname, mxv, myv, p1, p2, refpoc, sx, sy)
            } else {
                ("", 0, 0, 0, 0, 255u32, 0u32, 0u32)
            };
        match out {
            McOut::Pic { plane, x, y } => {
                let dst_off = self.pic.off(plane, x, y);
                let stride = self.pic.stride[plane];
                let dst = &mut self.pic.data[plane][dst_off..];
                if scaled {
                    crate::dsp::profil_olc!(
                        McMcScaled,
                        (mc.mc_scaled[f2d.index()])(
                            dst, stride, src, src_stride, pw, ph, mx_i, my_i, step_x, step_y, bd,
                            bmax,
                        )
                    );
                } else {
                    crate::dsp::profil_olc!(
                        McMc,
                        mc_put_cagir(
                            mc,
                            mc_dogrudan,
                            f2d.index(),
                            dst,
                            stride,
                            src,
                            src_stride,
                            pw,
                            ph,
                            mx_put,
                            my_put,
                            bd,
                            bmax,
                        )
                    );
                }
                if trace_on {
                    let hash = pred_hash(&self.pic.data[plane], dst_off, stride, pw, ph, bpp);
                    mc_trace_line(
                        self.frame_no,
                        trace_fname,
                        f2d.index(),
                        self.bx,
                        self.by,
                        pw,
                        ph,
                        trace_mx,
                        trace_my,
                        trace_p1,
                        trace_p2,
                        trace_refpoc,
                        trace_sx,
                        trace_sy,
                        hash,
                    );
                }
            }
            McOut::Bytes { dst, stride, off } => {
                if scaled {
                    crate::dsp::profil_olc!(
                        McMcScaled,
                        (mc.mc_scaled[f2d.index()])(
                            &mut dst[off..],
                            stride,
                            src,
                            src_stride,
                            pw,
                            ph,
                            mx_i,
                            my_i,
                            step_x,
                            step_y,
                            bd,
                            bmax,
                        )
                    );
                } else {
                    crate::dsp::profil_olc!(
                        McMc,
                        mc_put_cagir(
                            mc,
                            mc_dogrudan,
                            f2d.index(),
                            &mut dst[off..],
                            stride,
                            src,
                            src_stride,
                            pw,
                            ph,
                            mx_put,
                            my_put,
                            bd,
                            bmax,
                        )
                    );
                }
                if trace_on {
                    let hash = pred_hash(dst, off, stride, pw, ph, bpp);
                    mc_trace_line(
                        self.frame_no,
                        trace_fname,
                        f2d.index(),
                        self.bx,
                        self.by,
                        pw,
                        ph,
                        trace_mx,
                        trace_my,
                        trace_p1,
                        trace_p2,
                        trace_refpoc,
                        trace_sx,
                        trace_sy,
                        hash,
                    );
                }
            }
            McOut::Prep { tmp } => {
                if scaled {
                    crate::dsp::profil_olc!(
                        McMctScaled,
                        (mc.mct_scaled[f2d.index()])(
                            tmp, src, src_stride, pw, ph, mx_i, my_i, step_x, step_y, bd, bmax,
                        )
                    );
                } else {
                    crate::dsp::profil_olc!(
                        McMct,
                        mc_prep_cagir(
                            mc,
                            mc_dogrudan,
                            f2d.index(),
                            tmp,
                            src,
                            src_stride,
                            pw,
                            ph,
                            mx_put,
                            my_put,
                            bd,
                            bmax
                        )
                    );
                }
                if trace_on {
                    let hash = hash_i16(&tmp[..pw * ph]);
                    mct_trace_line(
                        self.frame_no,
                        if scaled { "mcts" } else { "mct" },
                        f2d.index(),
                        self.bx,
                        self.by,
                        pw,
                        ph,
                        trace_mx,
                        trace_my,
                        trace_p1,
                        trace_p2,
                        trace_refpoc,
                        trace_sx,
                        trace_sy,
                        hash,
                    );
                }
            }
        }
        if let Some(buf) = emu.as_ref().filter(|_| trace_on && emu_c) {
            let off = emu_hoff * bpp + emu_voff * emu_cstride;
            let hash = pred_hash(buf, off, emu_cstride, emu_cbw, emu_cbh, bpp);
            emu_trace_line(
                self.frame_no,
                self.bx,
                self.by,
                emu_cbw,
                emu_cbh,
                emu_ciw,
                emu_cih,
                emu_cx,
                emu_cy,
                hash,
            );
        }
        if let Some(buf) = emu {
            self.scratch.emu_edge = buf;
        }
        Ok(())
    }

    /// Alt-8×8 kroma için komşu referanslı MC (`recon_tmpl.c:1636-1690`).
    #[allow(clippy::too_many_arguments)]
    fn mc_chroma_ref<const ICL: bool>(
        &mut self,
        plane: usize,
        ref_idx: i8,
        bx: usize,
        by: usize,
        bw4: usize,
        bh4: usize,
        mv: Mv,
        filter2d: u8,
        dst_x: usize,
        dst_y: usize,
    ) -> Result<()> {
        self.mc_block::<ICL>(
            plane,
            usize::from(ref_idx as u8),
            bx,
            by,
            bw4,
            bh4,
            mv,
            filter2d,
            McOut::Pic {
                plane,
                x: dst_x,
                y: dst_y,
            },
        )
    }

    /// `warp_affine()` (`recon_tmpl.c:1115-1180`).
    #[allow(clippy::too_many_arguments)]
    fn warp_affine_block(
        &mut self,
        plane: usize,
        ref_slot: usize,
        bx: usize,
        by: usize,
        bw4: usize,
        bh4: usize,
        wp: &WarpParams,
        mut out: McOut<'_>,
    ) -> Result<()> {
        let ref_frame = self
            .refs
            .get(ref_slot)
            .and_then(|r| r.as_deref())
            .ok_or(Error::Unsupported("referans çözülmedi: inter referans"))?;
        let refp = &ref_frame.pic;
        let ss_hor = if plane != 0 { self.ss_hor } else { 0 };
        let ss_ver = if plane != 0 { self.ss_ver } else { 0 };
        let h_mul = 4 >> ss_hor;
        let v_mul = 4 >> ss_ver;
        let width = (refp.width + ss_hor) >> ss_hor;
        let height = (refp.height + ss_ver) >> ss_ver;
        let bpp = self.bd.bytes_per_sample();
        let bmax = self.bd.max_sample() as u16;
        let bd = self.bd;
        let mc = self.bdsp.mc();
        let mat = &wp.matrix;
        // İlerlemeli referans: en alt 8×8 alt bloğun (en sol ve en sağ sütun) kaynak penceresine
        // kadar bekle (dav1d `affine_lowest_px`); pencere `dy - 3 .. dy + 12`, +1 satır pay.
        if self.ilerlemeli_ref {
            let need = warp_alt_satir(mat, bx, by, bw4, bh4, ss_hor, ss_ver);
            refp.wait_plane_rows(
                plane,
                need.max(0) as usize,
                self.cancel.unwrap_or(&NEVER_IPTAL),
            )
            .map_err(|_| Error::Unsupported("referans çözülmedi: inter referans"))?;
        }
        // Bekleme (varsa) bittikten sonra tek anlık görüntü: döngüler içinde atomik yükleme yok.
        // Referans tamamlanmadıysa dilim yayınlanmış önektir: `warp8x8` çekirdeğinin kuyruk taşması
        // önek sonunu aşabileceğinden doğrudan çağrı yerine her blokta `emu_edge` kopyası kullanılır.
        let (refdata, refav) = refp.plane_snapshot(plane);
        let ref_tam = refav == i32::MAX;
        let mut src_stride;
        let mut src_off = 0usize;
        let (alpha, beta, gamma, delta) = (
            i32::from(wp.abcd[0]),
            i32::from(wp.abcd[1]),
            i32::from(wp.abcd[2]),
            i32::from(wp.abcd[3]),
        );
        let mut emu: Option<Vec<u8>> = None;
        let mut y = 0usize;
        while y < bh4 * v_mul {
            let src_y = by * 4 + ((y + 4) << ss_ver);
            let mat3_y = i64::from(mat[3]) * src_y as i64 + i64::from(mat[0]);
            let mat5_y = i64::from(mat[5]) * src_y as i64 + i64::from(mat[1]);
            let mut x = 0usize;
            while x < bw4 * h_mul {
                let src_x = bx * 4 + ((x + 4) << ss_hor);
                let mvx = ((i64::from(mat[2]) * src_x as i64 + mat3_y) >> ss_hor) as i32;
                let mvy = ((i64::from(mat[4]) * src_x as i64 + mat5_y) >> ss_ver) as i32;
                let dx = (mvx >> 16) - 4;
                let mx = ((mvx & 0xffff) - alpha * 4 - beta * 7) & !0x3f;
                let dy = (mvy >> 16) - 4;
                let my = ((mvy & 0xffff) - gamma * 4 - delta * 4) & !0x3f;

                if !ref_tam || dx < 3 || dx + 12 > width as i32 || dy < 3 || dy + 12 > height as i32
                {
                    let mut buf = core::mem::take(&mut self.scratch.emu_edge);
                    crate::dsp::profil_olc!(
                        McEmuEdge,
                        (mc.emu_edge)(
                            15,
                            15,
                            width,
                            height,
                            dx - 3,
                            dy - 3,
                            &mut buf,
                            32 * bpp,
                            refdata,
                            refp.stride[plane],
                            bd,
                            bmax,
                        )
                    );
                    if dsp_trace().frame_ok(self.frame_no) {
                        let hash = pred_hash(&buf, 0, 32 * bpp, 15, 15, bpp);
                        emu_trace_line(
                            self.frame_no,
                            self.bx,
                            self.by,
                            15,
                            15,
                            width,
                            height,
                            dx - 3,
                            dy - 3,
                            hash,
                        );
                    }
                    src_stride = 32 * bpp;
                    emu = Some(buf);
                } else {
                    src_stride = refp.stride[plane];
                    src_off = (dy as usize - 3) * refp.stride[plane] + (dx as usize - 3) * bpp;
                }
                let src: &[u8] = match &emu {
                    Some(buf) => buf,
                    None => &refdata[src_off..],
                };
                // `dsp_trace.c` `W`: `trace_ref_slot` referans yuvasını ve
                // kaynak **merkez** konumunu yazar; emu tamponunda yuva 255.
                let (trace_refslot, trace_wsx, trace_wsy) = if emu.is_some() {
                    (255u32, 0u32, 0u32)
                } else {
                    // `trace_ref_slot`: `src` hangi `refp[]` yuvasındaysa o.
                    // (Aynı kare birden çok yuvada olabilir; dav1d ilk eşleşmeyi
                    // tutar.)
                    let slot = (0..8usize).find(|&i| {
                        self.refs
                            .get(i)
                            .and_then(|r| r.as_ref())
                            .is_some_and(|r| core::ptr::eq(refp, &r.pic))
                    });
                    (
                        slot.map_or(255u32, |i| i as u32),
                        u32::try_from(dx).unwrap_or(0),
                        u32::try_from(dy).unwrap_or(0),
                    )
                };
                match &mut out {
                    McOut::Pic {
                        plane,
                        x: px,
                        y: py,
                    } => {
                        let dst_off = self.pic.off(*plane, *px + x, *py + y);
                        let stride = self.pic.stride[*plane];
                        crate::dsp::profil_olc!(
                            McWarp8x8,
                            (mc.warp8x8)(
                                &mut self.pic.data[*plane][dst_off..],
                                stride,
                                src,
                                src_stride,
                                &wp.abcd,
                                mx,
                                my,
                                bd,
                                bmax,
                            )
                        );
                        if dsp_trace().frame_ok(self.frame_no) {
                            let hash =
                                pred_hash(&self.pic.data[*plane], dst_off, stride, 8, 8, bpp);
                            warp_trace_line(
                                self.frame_no,
                                "warp8x8",
                                self.bx,
                                self.by,
                                hash,
                                i64::try_from(*px + x).unwrap_or(-1),
                                i64::try_from(*py + y).unwrap_or(-1),
                                *plane,
                                mx,
                                my,
                                trace_refslot,
                                trace_wsx,
                                trace_wsy,
                                wp.abcd,
                                wp.matrix,
                            );
                        }
                    }
                    McOut::Prep { tmp } => {
                        let dstride = bw4 * h_mul;
                        crate::dsp::profil_olc!(
                            McWarp8x8t,
                            (mc.warp8x8t)(
                                &mut tmp[y * dstride + x..],
                                dstride,
                                src,
                                src_stride,
                                &wp.abcd,
                                mx,
                                my,
                                bd,
                                bmax,
                            )
                        );
                        if dsp_trace().frame_ok(self.frame_no) {
                            let hash = pred_hash_i16(tmp, y * dstride + x, dstride, 8, 8);
                            warp_trace_line(
                                self.frame_no,
                                "warpt8x8",
                                self.bx,
                                self.by,
                                hash,
                                -1,
                                -1,
                                0,
                                mx,
                                my,
                                trace_refslot,
                                trace_wsx,
                                trace_wsy,
                                wp.abcd,
                                wp.matrix,
                            );
                        }
                    }
                    McOut::Bytes { dst, stride, off } => {
                        let dstride = *stride;
                        crate::dsp::profil_olc!(
                            McWarp8x8,
                            (mc.warp8x8)(
                                &mut dst[*off + y * dstride + x * bpp..],
                                dstride,
                                src,
                                src_stride,
                                &wp.abcd,
                                mx,
                                my,
                                bd,
                                bmax,
                            )
                        );
                        if dsp_trace().frame_ok(self.frame_no) {
                            let hash =
                                pred_hash(dst, *off + y * dstride + x * bpp, dstride, 8, 8, bpp);
                            warp_trace_line(
                                self.frame_no,
                                "warp8x8",
                                self.bx,
                                self.by,
                                hash,
                                -1,
                                -1,
                                0,
                                mx,
                                my,
                                trace_refslot,
                                trace_wsx,
                                trace_wsy,
                                wp.abcd,
                                wp.matrix,
                            );
                        }
                    }
                }
                // Emu kenar tamponu her 8x8'den sonra iade edilir; aksi
                // hâlde sonraki 8x8 `take` ile boş tampon alır.
                if let Some(buf) = emu.take() {
                    self.scratch.emu_edge = buf;
                }
                x += 8;
            }
            y += 8;
        }
        Ok(())
    }

    /// `obmc()` (`recon_tmpl.c:1052-1113`).
    #[allow(clippy::too_many_arguments)]
    fn obmc_block<const ICL: bool>(
        &mut self,
        plane: usize,
        dst: &mut [u8],
        dst_stride: usize,
        bs: u8,
        bx4: usize,
        by4: usize,
        w4: usize,
        h4: usize,
    ) -> Result<()> {
        if ICL
            && t::BLOCK_DIMENSIONS[usize::from(bs)][0] >= 2
            && t::BLOCK_DIMENSIONS[usize::from(bs)][1] >= 2
        {
            if let Some(tok) = self.bdsp.mc_paketli8() {
                return self.obmc_icl8::<1, false>(
                    tok,
                    plane,
                    [dst],
                    dst_stride,
                    bs,
                    bx4,
                    by4,
                    w4,
                    h4,
                );
            }
            if let Some(tok) = self.bdsp.mc_paketli16() {
                return self.obmc_icl8::<1, true>(
                    tok,
                    plane,
                    [dst],
                    dst_stride,
                    bs,
                    bx4,
                    by4,
                    w4,
                    h4,
                );
            }
        }
        let b_dim = &t::BLOCK_DIMENSIONS[usize::from(bs)];
        let ss_hor = if plane != 0 { self.ss_hor } else { 0 };
        let ss_ver = if plane != 0 { self.ss_ver } else { 0 };
        let h_mul = 4 >> ss_hor;
        let v_mul = 4 >> ss_ver;
        let bpp = self.bd.bytes_per_sample();
        let mut lap = core::mem::take(&mut self.scratch.lap);
        let lw = 128usize;
        if self.by > self.row_start
            && (plane == 0 || usize::from(b_dim[0]) * h_mul + usize::from(b_dim[1]) * v_mul >= 16)
        {
            let mut x = 0usize;
            let mut i = 0usize;
            let max_i = usize::from(b_dim[2]).min(4);
            while x < w4 && i < max_i {
                let a_r = self.refmvs.block_at(self.bx + x + 1, self.by - 1);
                let a_dim = &t::BLOCK_DIMENSIONS[usize::from(a_r.bs)];
                let step4 = usize::from(a_dim[0]).clamp(2, 16);
                if a_r.ref_pair[0] > 0 {
                    let ow4 = step4.min(usize::from(b_dim[0]));
                    let oh4 = usize::from(b_dim[1]).min(16) >> 1;
                    let ai = self.bx >> 5;
                    let f2d = t::FILTER_2D[usize::from(
                        self.blocks.above[self.above_base + ai].filter[1][bx4 + x + 1],
                    )][usize::from(self.blocks.above[self.above_base + ai].filter[0][bx4 + x + 1])];
                    if let Err(e) = self.mc_block::<ICL>(
                        plane,
                        usize::from(a_r.ref_pair[0] as u8 - 1),
                        self.bx + x,
                        self.by,
                        ow4,
                        (oh4 * 3 + 3) >> 2,
                        a_r.mv[0],
                        f2d,
                        McOut::Bytes {
                            dst: &mut lap,
                            stride: ow4 * h_mul * bpp,
                            off: 0,
                        },
                    ) {
                        self.scratch.lap = lap;
                        return Err(e);
                    }
                    mc_blend_cagir::<true>(
                        self.bdsp.mc(),
                        self.bdsp.mc_paketli8(),
                        &mut dst[x * h_mul * bpp..],
                        dst_stride,
                        &lap,
                        h_mul * ow4,
                        v_mul * oh4,
                        self.bd,
                    );
                    if dsp_trace().frame_ok(self.frame_no) {
                        let hash = pred_hash(
                            dst,
                            x * h_mul * bpp,
                            dst_stride,
                            h_mul * ow4,
                            v_mul * oh4,
                            bpp,
                        );
                        blend_trace_line(
                            self.frame_no,
                            "blendh",
                            self.bx,
                            self.by,
                            h_mul * ow4,
                            v_mul * oh4,
                            hash,
                        );
                    }
                    i += 1;
                }
                x += step4;
            }
        }
        if self.bx > self.col_start {
            let mut y = 0usize;
            let mut i = 0usize;
            let max_i = usize::from(b_dim[3]).min(4);
            while y < h4 && i < max_i {
                // dav1d `recon_tmpl.c:1093`: `&r[y + 1][t->bx - 1]` — yalnız
                // tek (odd) bloklar örtüşme için dikkate alınır; komşu **bir
                // satır aşağıdan** okunur (`f2d` de `by4 + y + 1`'den gelir).
                let l_r = self.refmvs.block_at(self.bx - 1, self.by + y + 1);
                let l_dim = &t::BLOCK_DIMENSIONS[usize::from(l_r.bs)];
                let step4 = usize::from(l_dim[1]).clamp(2, 16);
                if l_r.ref_pair[0] > 0 {
                    let ow4 = usize::from(b_dim[0]).min(16) >> 1;
                    let oh4 = step4.min(usize::from(b_dim[1]));
                    let f2d = t::FILTER_2D[usize::from(self.blocks.left.filter[1][by4 + y + 1])]
                        [usize::from(self.blocks.left.filter[0][by4 + y + 1])];
                    if let Err(e) = self.mc_block::<ICL>(
                        plane,
                        usize::from(l_r.ref_pair[0] as u8 - 1),
                        self.bx,
                        self.by + y,
                        ow4,
                        oh4,
                        l_r.mv[0],
                        f2d,
                        McOut::Bytes {
                            dst: &mut lap,
                            stride: h_mul * ow4 * bpp,
                            off: 0,
                        },
                    ) {
                        self.scratch.lap = lap;
                        return Err(e);
                    }
                    mc_blend_cagir::<false>(
                        self.bdsp.mc(),
                        self.bdsp.mc_paketli8(),
                        &mut dst[y * v_mul * dst_stride..],
                        dst_stride,
                        &lap,
                        h_mul * ow4,
                        v_mul * oh4,
                        self.bd,
                    );
                    if dsp_trace().frame_ok(self.frame_no) {
                        let hash = pred_hash(
                            dst,
                            y * v_mul * dst_stride,
                            dst_stride,
                            h_mul * ow4,
                            v_mul * oh4,
                            bpp,
                        );
                        blend_trace_line(
                            self.frame_no,
                            "blendv",
                            self.bx,
                            self.by,
                            h_mul * ow4,
                            v_mul * oh4,
                            hash,
                        );
                    }
                    i += 1;
                }
                y += step4;
            }
        }
        self.scratch.lap = lap;
        let _ = (lw, bpp);
        Ok(())
    }

    /// OBMC, 8 bpc AVX512ICL (dav1d `obmc()`, `recon_tmpl.c:1052-1117`, ile aynı sıra ve
    /// çıktı): üst ve sol komşu döngüleri ayrı satır dışı işlevlerdedir (her birinin yazmaç
    /// baskısı kendi değişmezleriyle sınırlı kalır); kroma çiftinde (`NPL = 2`) komşu
    /// geometrisi U ve V için ortaktır.
    #[allow(clippy::too_many_arguments)]
    fn obmc_icl8<const NPL: usize, const B16: bool>(
        &mut self,
        tok: crate::cpu::Avx512IclToken,
        plane0: usize,
        mut dsts: [&mut [u8]; NPL],
        dst_stride: usize,
        bs: u8,
        bx4: usize,
        by4: usize,
        w4: usize,
        h4: usize,
    ) -> Result<()> {
        let b_dim = &t::BLOCK_DIMENSIONS[usize::from(bs)];
        let (bw, bh) = (usize::from(b_dim[0]), usize::from(b_dim[1]));
        let (ss_hor, ss_ver) = if plane0 != 0 {
            (self.ss_hor, self.ss_ver)
        } else {
            (0, 0)
        };
        let (h_mul, v_mul) = (4 >> ss_hor, 4 >> ss_ver);
        if self.by > self.row_start && (plane0 == 0 || bw * h_mul + bh * v_mul >= 16) {
            self.obmc_ust::<NPL, B16>(
                tok,
                plane0,
                &mut dsts,
                dst_stride,
                (bw, bh, usize::from(b_dim[2])),
                (h_mul, v_mul),
                bx4,
                w4,
            )?;
        }
        if self.bx > self.col_start {
            self.obmc_sol::<NPL, B16>(
                tok,
                plane0,
                &mut dsts,
                dst_stride,
                (bw, bh, usize::from(b_dim[3])),
                (h_mul, v_mul),
                by4,
                h4,
            )?;
        }
        Ok(())
    }

    /// [`Self::obmc_icl8`] üst komşular (`blend_h`).
    #[allow(clippy::too_many_arguments)]
    #[inline(never)]
    fn obmc_ust<const NPL: usize, const B16: bool>(
        &mut self,
        tok: crate::cpu::Avx512IclToken,
        plane0: usize,
        dsts: &mut [&mut [u8]; NPL],
        dst_stride: usize,
        (bw, bh, max_n): (usize, usize, usize),
        (h_mul, v_mul): (usize, usize),
        bx4: usize,
        w4: usize,
    ) -> Result<()> {
        let (sbx, sby) = (self.bx, self.by);
        let bpp = 1 + usize::from(B16);
        let bmax = self.bd.max_sample() as u16;
        let oh4 = bh.min(16) >> 1;
        let mc_h4 = (oh4 * 3 + 3) >> 2;
        let (ph, bhh) = (mc_h4 * v_mul, v_mul * oh4);
        let ai = self.above_base + (sbx >> 5);
        let (mut x, mut i, max_i) = (0usize, 0usize, max_n.min(4));
        while x < w4 && i < max_i {
            let a_r = self.refmvs.block_at(sbx + x + 1, sby - 1);
            let step4 = usize::from(t::BLOCK_DIMENSIONS[usize::from(a_r.bs)][0]).clamp(2, 16);
            if a_r.ref_pair[0] > 0 {
                let ow4 = step4.min(bw);
                let ab = &self.blocks.above[ai];
                let f2d = t::FILTER_2D[usize::from(ab.filter[1][bx4 + x + 1])]
                    [usize::from(ab.filter[0][bx4 + x + 1])];
                let ref_i = usize::from(a_r.ref_pair[0] as u8 - 1);
                if !obmc_nb_hizli::<true, NPL, B16>(
                    tok,
                    bmax,
                    &self.mc_geo[ref_i],
                    plane0,
                    &mut self.scratch.lap,
                    a_r.mv[0],
                    f2d,
                    sbx + x,
                    sby,
                    ow4 * h_mul,
                    ph,
                    bhh,
                    dsts,
                    x * h_mul * bpp,
                    dst_stride,
                ) {
                    for (p, d) in dsts.iter_mut().enumerate() {
                        self.obmc_nb_yedek::<true>(
                            plane0 + p,
                            ref_i,
                            sbx + x,
                            sby,
                            ow4,
                            mc_h4,
                            a_r.mv[0],
                            f2d,
                            &mut d[x * h_mul * bpp..],
                            dst_stride,
                            h_mul * ow4,
                            bhh,
                        )?;
                    }
                }
                i += 1;
            }
            x += step4;
        }
        Ok(())
    }

    /// [`Self::obmc_icl8`] sol komşular (`blend_v`); komşu bir satır aşağıdan okunur
    /// (dav1d `recon_tmpl.c:1093`; `f2d` de `by4 + y + 1`'den gelir).
    #[allow(clippy::too_many_arguments)]
    #[inline(never)]
    fn obmc_sol<const NPL: usize, const B16: bool>(
        &mut self,
        tok: crate::cpu::Avx512IclToken,
        plane0: usize,
        dsts: &mut [&mut [u8]; NPL],
        dst_stride: usize,
        (bw, bh, max_n): (usize, usize, usize),
        (h_mul, v_mul): (usize, usize),
        by4: usize,
        h4: usize,
    ) -> Result<()> {
        let (sbx, sby) = (self.bx, self.by);
        let bmax = self.bd.max_sample() as u16;
        let ow4 = bw.min(16) >> 1;
        let (pw, bw_px) = (ow4 * h_mul, h_mul * ow4);
        let (mut y, mut i, max_i) = (0usize, 0usize, max_n.min(4));
        while y < h4 && i < max_i {
            let l_r = self.refmvs.block_at(sbx - 1, sby + y + 1);
            let step4 = usize::from(t::BLOCK_DIMENSIONS[usize::from(l_r.bs)][1]).clamp(2, 16);
            if l_r.ref_pair[0] > 0 {
                let oh4 = step4.min(bh);
                let lf = &self.blocks.left;
                let f2d = t::FILTER_2D[usize::from(lf.filter[1][by4 + y + 1])]
                    [usize::from(lf.filter[0][by4 + y + 1])];
                let ref_i = usize::from(l_r.ref_pair[0] as u8 - 1);
                if !obmc_nb_hizli::<false, NPL, B16>(
                    tok,
                    bmax,
                    &self.mc_geo[ref_i],
                    plane0,
                    &mut self.scratch.lap,
                    l_r.mv[0],
                    f2d,
                    sbx,
                    sby + y,
                    pw,
                    oh4 * v_mul,
                    v_mul * oh4,
                    dsts,
                    y * v_mul * dst_stride,
                    dst_stride,
                ) {
                    for (p, d) in dsts.iter_mut().enumerate() {
                        self.obmc_nb_yedek::<false>(
                            plane0 + p,
                            ref_i,
                            sbx,
                            sby + y,
                            ow4,
                            oh4,
                            l_r.mv[0],
                            f2d,
                            &mut d[y * v_mul * dst_stride..],
                            dst_stride,
                            bw_px,
                            v_mul * oh4,
                        )?;
                    }
                }
                i += 1;
            }
            y += step4;
        }
        Ok(())
    }

    /// OBMC komşu yedeği: genel [`Self::mc_block`] + karışım (sınır dışı pencere /
    /// `emu_edge`, iz açık). Satır dışıdır; sık yolun yazmaç baskısını artırmaz.
    #[allow(clippy::too_many_arguments)]
    #[inline(never)]
    #[cold]
    fn obmc_nb_yedek<const YATAY: bool>(
        &mut self,
        plane: usize,
        ref_i: usize,
        bx: usize,
        by: usize,
        ow4: usize,
        mc_h4: usize,
        mv: Mv,
        f2d: u8,
        dst: &mut [u8],
        ds: usize,
        w: usize,
        h: usize,
    ) -> Result<()> {
        let h_mul = if plane != 0 { 4 >> self.ss_hor } else { 4 };
        let bpp = self.bd.bytes_per_sample();
        let mut lap = core::mem::take(&mut self.scratch.lap);
        let r = self.mc_block::<true>(
            plane,
            ref_i,
            bx,
            by,
            ow4,
            mc_h4,
            mv,
            f2d,
            McOut::Bytes {
                dst: &mut lap,
                stride: ow4 * h_mul * bpp,
                off: 0,
            },
        );
        if r.is_ok() {
            mc_blend_cagir::<YATAY>(
                self.bdsp.mc(),
                self.bdsp.mc_paketli8(),
                dst,
                ds,
                &lap,
                w,
                h,
                self.bd,
            );
            if dsp_trace().frame_ok(self.frame_no) {
                let hash = pred_hash(dst, 0, ds, w, h, bpp);
                blend_trace_line(
                    self.frame_no,
                    if YATAY { "blendh" } else { "blendv" },
                    self.bx,
                    self.by,
                    w,
                    h,
                    hash,
                );
            }
        }
        self.scratch.lap = lap;
        r
    }

    /// Kroma çifti OBMC (8 bpc AVX512ICL): U ve V tahminleri, ardından
    /// [`Self::obmc_icl8`]`::<2>` ile ortak karışım. Çağıran `bw4, bh4 >= 2` ve eşit
    /// U/V satır adımını doğrulamıştır.
    #[allow(clippy::too_many_arguments)]
    fn uv_obmc_icl8(
        &mut self,
        tok: crate::cpu::Avx512IclToken,
        b: &Av1Block,
        bs: u8,
        cbw4: usize,
        cbh4: usize,
        bx4: usize,
        by4: usize,
        w4: usize,
        h4: usize,
    ) -> Result<()> {
        let (ss_hor, ss_ver) = (self.ss_hor, self.ss_ver);
        let dst_x = (self.bx >> ss_hor) * 4;
        let dst_y = (self.by >> ss_ver) * 4;
        for pl in 1..3 {
            self.mc_block::<true>(
                pl,
                usize::from(b.ref0 as u8),
                self.bx & !ss_hor,
                self.by & !ss_ver,
                cbw4,
                cbh4,
                b.mv[0],
                b.filter2d,
                McOut::Pic {
                    plane: pl,
                    x: dst_x,
                    y: dst_y,
                },
            )?;
        }
        let (off1, off2) = (self.pic.off(1, dst_x, dst_y), self.pic.off(2, dst_x, dst_y));
        let stride = self.pic.stride[1];
        let mut d1 = core::mem::take(&mut self.pic.data[1]);
        let mut d2 = core::mem::take(&mut self.pic.data[2]);
        let dsts = [&mut d1[off1..], &mut d2[off2..]];
        let r = if self.pic.bpp == 1 {
            self.obmc_icl8::<2, false>(tok, 1, dsts, stride, bs, bx4, by4, w4, h4)
        } else {
            self.obmc_icl8::<2, true>(tok, 1, dsts, stride, bs, bx4, by4, w4, h4)
        };
        self.pic.data[1] = d1;
        self.pic.data[2] = d2;
        r
    }

    /// Tek referanslı blok, 8 bpc AVX512ICL hızlı gövdesi: warp, interintra, alt-8x8 kroma
    /// ve kromasız blok yok. [`Self::recon_b_inter_single`] ile aynı çıktı; o işlevin bu
    /// durumlar için taşıdığı kollar (ve yazmaç baskısı) burada yoktur. Koşullar
    /// sağlanmazsa yan etkisiz `Ok(false)`; çağıran genel gövdeye düşer.
    fn recon_single_icl8(
        &mut self,
        tok: crate::cpu::Avx512IclToken,
        bs: u8,
        b: &Av1Block,
    ) -> Result<bool> {
        let b_dim = &t::BLOCK_DIMENSIONS[usize::from(bs)];
        let (bw4, bh4) = (usize::from(b_dim[0]), usize::from(b_dim[1]));
        let (ss_hor, ss_ver) = (self.ss_hor, self.ss_ver);
        let ref0 = usize::from(b.ref0 as u8);
        if !self.has_chroma
            || bw4 <= ss_hor
            || bh4 <= ss_ver
            || b.interintra_type != 0
            || b.motion_mode == MM_WARP
            || (b.inter_mode == GLOBALMV && self.gmv_warp_allowed[ref0])
        {
            return Ok(false);
        }
        let (bx, by) = (self.bx, self.by);
        let obmc = b.motion_mode == MM_OBMC;
        self.mc_block::<true>(
            0,
            ref0,
            bx,
            by,
            bw4,
            bh4,
            b.mv[0],
            b.filter2d,
            McOut::Pic {
                plane: 0,
                x: bx * 4,
                y: by * 4,
            },
        )?;
        let (cx, cy) = ((bx >> ss_hor) * 4, (by >> ss_ver) * 4);
        if !obmc {
            if self.mc_sik_uv(
                ref0,
                bx & !ss_hor,
                by & !ss_ver,
                bw4,
                bh4,
                b.mv[0],
                b.filter2d,
                cx,
                cy,
            ) {
                return Ok(true);
            }
            self.uv_yedek(b, bs, bw4, bh4, false)?;
            return Ok(true);
        }
        let (bx4, by4) = (bx & 31, by & 31);
        let (w4, h4) = (bw4.min(self.bw - bx), bh4.min(self.bh - by));
        let off = self.pic.off(0, bx * 4, by * 4);
        let stride = self.pic.stride[0];
        let mut dst = core::mem::take(&mut self.pic.data[0]);
        let r = if self.pic.bpp == 1 {
            self.obmc_icl8::<1, false>(tok, 0, [&mut dst[off..]], stride, bs, bx4, by4, w4, h4)
        } else {
            self.obmc_icl8::<1, true>(tok, 0, [&mut dst[off..]], stride, bs, bx4, by4, w4, h4)
        };
        self.pic.data[0] = dst;
        r?;
        if self.pic.stride[1] == self.pic.stride[2] {
            self.uv_obmc_icl8(tok, b, bs, bw4, bh4, bx4, by4, w4, h4)?;
        } else {
            self.uv_yedek(b, bs, bw4, bh4, true)?;
        }
        Ok(true)
    }

    /// [`Self::recon_single_icl8`] kroma yedeği: düzlem düzlem [`Self::mc_block`] (+ OBMC).
    /// Satır dışı; sık yolun yazmaç baskısını artırmaz.
    #[inline(never)]
    #[cold]
    fn uv_yedek(
        &mut self,
        b: &Av1Block,
        bs: u8,
        cbw4: usize,
        cbh4: usize,
        obmc: bool,
    ) -> Result<()> {
        let (ss_hor, ss_ver) = (self.ss_hor, self.ss_ver);
        let b_dim = &t::BLOCK_DIMENSIONS[usize::from(bs)];
        let (bx4, by4) = (self.bx & 31, self.by & 31);
        let w4 = usize::from(b_dim[0]).min(self.bw - self.bx);
        let h4 = usize::from(b_dim[1]).min(self.bh - self.by);
        let (dst_x, dst_y) = ((self.bx >> ss_hor) * 4, (self.by >> ss_ver) * 4);
        for pl in 1..3 {
            self.mc_block::<true>(
                pl,
                usize::from(b.ref0 as u8),
                self.bx & !ss_hor,
                self.by & !ss_ver,
                cbw4,
                cbh4,
                b.mv[0],
                b.filter2d,
                McOut::Pic {
                    plane: pl,
                    x: dst_x,
                    y: dst_y,
                },
            )?;
            if obmc {
                let dst_off = self.pic.off(pl, dst_x, dst_y);
                let stride = self.pic.stride[pl];
                let mut dst = core::mem::take(&mut self.pic.data[pl]);
                let r =
                    self.obmc_block::<true>(pl, &mut dst[dst_off..], stride, bs, bx4, by4, w4, h4);
                self.pic.data[pl] = dst;
                r?;
            }
        }
        Ok(())
    }

    /// Interintra birleştirme (`recon_tmpl.c:1665-1703` / `1860-1900`).
    #[allow(clippy::too_many_arguments)]
    fn interintra_plane(
        &mut self,
        plane: usize,
        b: &Av1Block,
        bs: u8,
        x4: usize,
        y4: usize,
        bw4: usize,
        bh4: usize,
        dst_off: usize,
        dst_stride: usize,
    ) -> Result<()> {
        let bpp = self.bd.bytes_per_sample();
        let bd = self.bd;
        let bmax = bd.max_sample() as u16;
        let ss_hor = if plane != 0 { self.ss_hor } else { 0 };
        let ss_ver = if plane != 0 { self.ss_ver } else { 0 };
        let (tw, th) = (bw4, bh4);
        let mut edge = core::mem::take(&mut self.scratch.edge);
        let mode_in = if b.interintra_mode == II_SMOOTH_PRED {
            SMOOTH_PRED
        } else {
            b.interintra_mode
        };
        let prepared = prepare_intra_edges(
            x4,
            self.bx > self.col_start,
            y4,
            self.by > self.row_start,
            self.col_end >> ss_hor,
            self.row_end >> ss_ver,
            0,
            &self.pic.data[plane],
            dst_off,
            dst_stride,
            mode_in,
            0,
            tw,
            th,
            false,
            &mut edge,
            32 * bpp,
            bd,
        );
        let mut tmp = core::mem::take(&mut self.scratch.interintra);
        let ipred = self.bdsp.ipred();
        crate::dsp::profil_olc!(
            IntraPred,
            ipred.intra_pred[usize::from(prepared.mode)](
                &mut tmp,
                tw * 4 * bpp,
                Edge::new(&edge, 32 * bpp),
                tw * 4,
                th * 4,
                0,
                0,
                0,
                bd,
                bmax,
            )
        );
        if dsp_trace().frame_ok(self.frame_no) {
            let hash = pred_hash(&tmp, 0, tw * 4 * bpp, tw * 4, th * 4, bpp);
            let (au, lu, ai_ctx, li) = self.ipred_ctx();
            crate::trace_eprintln!(
                "P {} {} {} {} {} {} {:016x} {:016x} 0 0 0 {} {} {} {}",
                self.frame_no,
                prepared.mode,
                self.bx,
                self.by,
                tw * 4,
                th * 4,
                hash,
                edge_hash_used(
                    &edge,
                    32 * bpp,
                    tw * 4,
                    th * 4,
                    usize::from(prepared.mode),
                    bpp
                ),
                au,
                lu,
                ai_ctx,
                li
            );
        }
        let masks = crate::decode::wedge::Masks::get();
        let chroma_idx = if !self.has_chroma {
            0
        } else {
            match self.chroma {
                crate::frame::ChromaFormat::C420 => 2,
                crate::frame::ChromaFormat::C422 => 1,
                _ => 0,
            }
        };
        let cidx = if plane == 0 { 0 } else { chroma_idx };
        let mask = masks.interintra(
            cidx,
            usize::from(bs),
            b.interintra_type == INTER_INTRA_BLEND,
            usize::from(b.interintra_mode),
            usize::from(b.wedge_idx),
        );
        let mc = self.bdsp.mc();
        crate::dsp::profil_olc!(
            McBlend,
            (mc.blend)(
                &mut self.pic.data[plane][dst_off..],
                dst_stride,
                &tmp,
                tw * 4,
                th * 4,
                mask,
                bd,
                bmax,
            )
        );
        if dsp_trace().frame_ok(self.frame_no) {
            let hash = pred_hash(
                &self.pic.data[plane],
                dst_off,
                dst_stride,
                tw * 4,
                th * 4,
                bpp,
            );
            blend_trace_line(
                self.frame_no,
                "blend",
                self.bx,
                self.by,
                tw * 4,
                th * 4,
                hash,
            );
        }
        self.scratch.edge = edge;
        self.scratch.interintra = tmp;
        Ok(())
    }

    /// [`Self::recon_b_inter_real`]'in tahmin kısmı (compound ya da tek referans).
    #[inline(always)]
    fn recon_b_inter_tahmin<const ICL: bool>(&mut self, bs: u8, b: &Av1Block) -> Result<()> {
        if b.comp_type != COMP_INTER_NONE {
            if ICL
                && (b.comp_type == COMP_INTER_AVG || b.comp_type == COMP_INTER_WEIGHTED_AVG)
                && let Some(tok) = self.bdsp.mc_paketli8()
                && self.recon_compound_avg_icl8(tok, bs, b)?
            {
                return Ok(());
            }
            self.recon_b_inter_compound::<ICL>(bs, b)
        } else {
            let hizli =
                if ICL && let Some(tok) = self.bdsp.mc_paketli8().or(self.bdsp.mc_paketli16()) {
                    self.recon_single_icl8(tok, bs, b)?
                } else {
                    false
                };
            if !hizli {
                self.recon_b_inter_single::<ICL>(bs, b)?;
            }
            self.tl_4x4_filter = b.filter2d;
            Ok(())
        }
    }

    /// `recon_b_inter` (`recon_tmpl.c:1557-2040`) — tahmin + katsayılar.
    fn recon_b_inter_real(
        &mut self,
        msac: &mut MsacContext<'_>,
        cdf: &mut CdfContext,
        bs: u8,
        b: &Av1Block,
    ) -> Result<()> {
        if dsp_trace().frame_ok(self.frame_no) {
            block_trace_line(self.frame_no, self.bx, self.by, bs, b);
        }
        // ISA'ya göre ayrık tahmin gövdeleri: AVX512ICL doğrudan put/prep gövdeleri
        // yalnız `ICL = true` kopyalarına satır içi açılır; AVX2/SSSE3/skaler
        // yol onların yazmaç baskısını ve çerçeve büyümesini taşımaz.
        if self.pass == 1 {
            // Ayrıştırma geçişi: tahmin yok; yalnız `tl_4x4_filter` izlenir (geçiş 2 aynı değeri görsün).
            if b.comp_type == COMP_INTER_NONE {
                self.tl_4x4_filter = b.filter2d;
            }
        } else if self.bdsp.mc_icl() {
            self.recon_b_inter_tahmin::<true>(bs, b)?;
        } else {
            self.recon_b_inter_tahmin::<false>(bs, b)?;
        }
        self.recon_b_inter_coefs(msac, cdf, bs, b)
    }

    /// Bileşik `avg`ın kısa yolu: iki referans da ölçeksiz, warp'sız, MV'leri bu düzlemde kesirsiz ve
    /// blokları düzlemin içindeyse ara tampon kurulmadan doğrudan ortalama yazılır
    /// ([`crate::dsp::ortalama`]). İşi yaptıysa `true`; aksi hâlde hedefe dokunulmamıştır.
    #[inline(always)]
    fn tam_ortalama(&mut self, pl: usize, b: &Av1Block, bw4: usize, bh4: usize) -> Result<bool> {
        let r = [usize::from(b.ref0 as u8), usize::from(b.ref1 as u8)];
        let (g0, g1) = (&self.mc_geo[r[0]][pl], &self.mc_geo[r[1]][pl]);
        let kesir = (i32::from(b.mv[0].x | b.mv[1].x) & g0.mmx)
            | (i32::from(b.mv[0].y | b.mv[1].y) & g0.mmy);
        if kesir != 0
            || !(g0.hizli & g1.hizli)
            || (b.inter_mode == 6 && (self.gmv_warp_allowed[r[0]] | self.gmv_warp_allowed[r[1]]))
        {
            return Ok(false);
        }
        self.tam_ortalama_yaz(pl, r, b.mv, bw4, bh4)
    }

    /// [`Self::tam_ortalama`]'nın satır dışı gövdesi (kesir, ölçek ve warp koşulları sağlanmıştır).
    #[inline(never)]
    fn tam_ortalama_yaz(
        &mut self,
        pl: usize,
        r: [usize; 2],
        mv: [Mv; 2],
        bw4: usize,
        bh4: usize,
    ) -> Result<bool> {
        let (bx, by) = (self.bx, self.by);
        if self.ilerlemeli_ref {
            for i in 0..2 {
                self.mc_bekle(pl, r[i], by, bh4, mv[i])?;
            }
        }
        let (hm, vm) = (self.mc_geo[r[0]][pl].hm, self.mc_geo[r[0]][pl].vm);
        let bpp = self.bd.bytes_per_sample();
        let (n, ph) = (bw4 * hm * bpp, bh4 * vm);
        let mut kaynak: [(&[u8], usize); 2] = [(&[], 0); 2];
        for i in 0..2 {
            let g = &self.mc_geo[r[i]][pl];
            let dx = (bx * hm) as i32 + (i32::from(mv[i].x) >> g.sx3);
            let dy = (by * vm) as i32 + (i32::from(mv[i].y) >> g.sy3);
            if (dx < 0)
                | (dy < 0)
                | (dx + (bw4 * hm) as i32 > g.w)
                | (dy + ph as i32 > g.h)
                | (usize::from(g.bpp) != bpp)
            {
                return Ok(false);
            }
            let Some(d) = g.data.get(dy as usize * g.stride + dx as usize * bpp..) else {
                return Ok(false);
            };
            if d.len() < (ph - 1) * g.stride + n {
                return Ok(false);
            }
            kaynak[i] = (d, g.stride);
        }
        let off = self.pic.off(pl, bx * hm, by * vm);
        let ds = self.pic.stride[pl];
        let dst = &mut self.pic.data[pl][off..];
        let [a, b] = kaynak;
        #[cfg(target_arch = "x86_64")]
        if bpp == 1
            && let Some(t) = self.bdsp.mc_paketli8()
        {
            crate::dsp::x86::mc_avx512::ortala_dogrudan::<1>(t, dst, ds, a, b, n, ph);
            return Ok(true);
        } else if bpp == 2
            && let Some(t) = self.bdsp.mc_paketli16()
        {
            crate::dsp::x86::mc_avx512::ortala_dogrudan::<2>(t, dst, ds, a, b, n, ph);
            return Ok(true);
        }
        if bpp == 1 {
            crate::dsp::ortalama::ortala::<1>(dst, ds, a, b, n, ph);
        } else {
            crate::dsp::ortalama::ortala::<2>(dst, ds, a, b, n, ph);
        }
        Ok(true)
    }

    /// Compound `avg` / `w_avg`, 8 bpc AVX512ICL hızlı gövdesi: warp, iz ve profil
    /// kolu yok; çıktı [`Self::recon_b_inter_compound`] ile aynıdır. Koşullar
    /// sağlanmazsa yan etkisiz `Ok(false)`; çağıran genel gövdeye düşer.
    #[inline(never)]
    fn recon_compound_avg_icl8(
        &mut self,
        tok: crate::cpu::Avx512IclToken,
        bs: u8,
        b: &Av1Block,
    ) -> Result<bool> {
        #[cfg(not(target_arch = "x86_64"))]
        {
            let _ = (tok, bs, b);
            Ok(false)
        }
        #[cfg(target_arch = "x86_64")]
        {
            let (r0, r1) = (usize::from(b.ref0 as u8), usize::from(b.ref1 as u8));
            if (b.inter_mode == 6 && (self.gmv_warp_allowed[r0] | self.gmv_warp_allowed[r1]))
                || dsp_trace().frame_ok(self.frame_no)
            {
                return Ok(false);
            }
            let b_dim = &t::BLOCK_DIMENSIONS[usize::from(bs)];
            let (bw4, bh4) = (usize::from(b_dim[0]), usize::from(b_dim[1]));
            let (lw, lh) = (bw4 * 4, bh4 * 4);
            let wavg = b.comp_type == COMP_INTER_WEIGHTED_AVG;
            let w = i32::from(self.jnt_weights[r0][r1]);
            let planes = if self.has_chroma { 3 } else { 1 };
            let mut tmp = core::mem::take(&mut self.scratch.compinter);
            let avg = crate::dsp::x86::mc_bilesik_avx512::avg_fn(tok);
            let w_avg = crate::dsp::x86::mc_bilesik_avx512::w_avg_fn(tok);
            let bd = self.bd;
            for pl in 0..planes {
                let (pw, ph) = if pl == 0 {
                    (lw, lh)
                } else {
                    (lw >> self.ss_hor, lh >> self.ss_ver)
                };
                if !wavg {
                    match self.tam_ortalama(pl, b, bw4, bh4) {
                        Ok(true) => continue,
                        Ok(false) => {}
                        Err(e) => {
                            self.scratch.compinter = tmp;
                            return Err(e);
                        }
                    }
                }
                let n = pw * ph;
                if tmp.len() < 2 * n {
                    self.scratch.compinter = tmp;
                    return Ok(false);
                }
                for i in 0..2 {
                    let r = self.mc_block::<true>(
                        pl,
                        if i == 0 { r0 } else { r1 },
                        self.bx,
                        self.by,
                        bw4,
                        bh4,
                        b.mv[i],
                        b.filter2d,
                        McOut::Prep {
                            tmp: &mut tmp[i * n..(i + 1) * n],
                        },
                    );
                    if let Err(e) = r {
                        self.scratch.compinter = tmp;
                        return Err(e);
                    }
                }
                let (dx, dy) = if pl == 0 {
                    (self.bx * 4, self.by * 4)
                } else {
                    ((self.bx >> self.ss_hor) * 4, (self.by >> self.ss_ver) * 4)
                };
                let off = self.pic.off(pl, dx, dy);
                let stride = self.pic.stride[pl];
                let dst = &mut self.pic.data[pl][off..];
                let (t1, t2) = (&tmp[..n], &tmp[n..2 * n]);
                if wavg {
                    w_avg(dst, stride, t1, t2, pw, ph, w, bd, 255);
                } else {
                    avg(dst, stride, t1, t2, pw, ph, bd, 255);
                }
            }
            self.scratch.compinter = tmp;
            Ok(true)
        }
    }

    /// Compound tahmin (`recon_tmpl.c:1780-1905`).
    fn recon_b_inter_compound<const ICL: bool>(&mut self, bs: u8, b: &Av1Block) -> Result<()> {
        let b_dim = &t::BLOCK_DIMENSIONS[usize::from(bs)];
        let bw4 = usize::from(b_dim[0]);
        let bh4 = usize::from(b_dim[1]);
        let ss_hor = self.ss_hor;
        let ss_ver = self.ss_ver;
        let bmax = self.bd.max_sample() as u16;
        let bd = self.bd;
        let bpp = self.bd.bytes_per_sample();
        let has_chroma = self.has_chroma;
        let lw = bw4 * 4;
        let lh = bh4 * 4;
        let n = lw * lh;
        let ort = b.comp_type == COMP_INTER_AVG;
        let luma_bitti = ort && self.tam_ortalama(0, b, bw4, bh4)?;
        let mut tmp = core::mem::take(&mut self.scratch.compinter);
        let mc = self.bdsp.mc();

        // --- luma ---------------------------------------------------------
        for i in 0..if luma_bitti { 0 } else { 2 } {
            let ref_idx = if i == 0 { b.ref0 } else { b.ref1 };
            let slot = usize::from(self.hdr.refidx[usize::from(ref_idx as u8)] as u8);
            let use_warp = b.inter_mode == 6 && self.gmv_warp_allowed[usize::from(ref_idx as u8)];
            let step_res = if use_warp {
                let wp = WarpParams {
                    matrix: self.hdr.gmv[usize::from(ref_idx as u8)].matrix,
                    abcd: self.gmv_warp[usize::from(ref_idx as u8)],
                };
                self.warp_affine_block(
                    0,
                    slot,
                    self.bx,
                    self.by,
                    bw4,
                    bh4,
                    &wp,
                    McOut::Prep {
                        tmp: &mut tmp[i * n..(i + 1) * n],
                    },
                )
            } else {
                self.mc_block::<ICL>(
                    0,
                    usize::from(ref_idx as u8),
                    self.bx,
                    self.by,
                    bw4,
                    bh4,
                    b.mv[i],
                    b.filter2d,
                    McOut::Prep {
                        tmp: &mut tmp[i * n..(i + 1) * n],
                    },
                )
            };
            if let Err(e) = step_res {
                self.scratch.compinter = tmp;
                return Err(e);
            }
        }
        let dst_x = self.bx * 4;
        let dst_y = self.by * 4;
        let dst_off = self.pic.off(0, dst_x, dst_y);
        let stride = self.pic.stride[0];
        // dav1d `recon_tmpl.c:1843`: luma `w_mask` çağrısı **kroma düzen
        // indeksiyle** yapılır (`w_mask[chr_layout_idx]`) ve `ss_hor/ss_ver`
        // bayrakları maskeyi **kroma çözünürlüğünde** üretir
        // (`mc_tmpl.c:724-768`). Rust önce `w_mask[0]` + (false,false) ile
        // tam çözünürlüklü maske üretiyordu; kroma `mask` çağrısı bu luma
        // maskesinin ilk `cw*ch` baytını okuyunca **yalnız kroma** yanlış
        // çıkıyordu (T40: `test933` k1/k3, tümü COMP_INTER_SEG).
        let chroma_idx = match self.chroma {
            crate::frame::ChromaFormat::C420 => 2,
            crate::frame::ChromaFormat::C422 => 1,
            _ => 0,
        };
        let mut seg_mask_used = false;
        match b.comp_type {
            COMP_INTER_AVG if luma_bitti => {}
            COMP_INTER_AVG => {
                crate::dsp::profil_olc!(
                    McAvg,
                    (mc.avg)(
                        &mut self.pic.data[0][dst_off..],
                        stride,
                        &tmp[..n],
                        &tmp[n..2 * n],
                        lw,
                        lh,
                        bd,
                        bmax,
                    )
                );
                if dsp_trace().frame_ok(self.frame_no) {
                    avg_trace_line(
                        self.frame_no,
                        "avg",
                        self.bx,
                        self.by,
                        lw,
                        lh,
                        0,
                        pred_hash(&self.pic.data[0], dst_off, stride, lw, lh, bpp),
                        hash_i16(&tmp[..n]),
                        hash_i16(&tmp[n..2 * n]),
                    );
                }
            }
            COMP_INTER_WEIGHTED_AVG => {
                let w = self.jnt_weights[usize::from(b.ref0 as u8)][usize::from(b.ref1 as u8)];
                crate::dsp::profil_olc!(
                    McWAvg,
                    (mc.w_avg)(
                        &mut self.pic.data[0][dst_off..],
                        stride,
                        &tmp[..n],
                        &tmp[n..2 * n],
                        lw,
                        lh,
                        i32::from(w),
                        bd,
                        bmax,
                    )
                );
                if dsp_trace().frame_ok(self.frame_no) {
                    avg_trace_line(
                        self.frame_no,
                        "wavg",
                        self.bx,
                        self.by,
                        lw,
                        lh,
                        i32::from(w),
                        pred_hash(&self.pic.data[0], dst_off, stride, lw, lh, bpp),
                        hash_i16(&tmp[..n]),
                        hash_i16(&tmp[n..2 * n]),
                    );
                }
            }
            COMP_INTER_SEG => {
                let mut mask = core::mem::take(&mut self.scratch.seg_mask);
                let sign = i32::from(b.mask_sign);
                let (t1, t2) = if b.mask_sign != 0 {
                    (&tmp[n..2 * n], &tmp[..n])
                } else {
                    (&tmp[..n], &tmp[n..2 * n])
                };
                crate::dsp::profil_olc!(
                    McWMask,
                    (mc.w_mask[chroma_idx])(
                        &mut self.pic.data[0][dst_off..],
                        stride,
                        t1,
                        t2,
                        lw,
                        lh,
                        &mut mask,
                        sign,
                        ss_hor != 0,
                        ss_ver != 0,
                        bd,
                        bmax,
                    )
                );
                if dsp_trace().frame_ok(self.frame_no) {
                    let mn = (lw * lh) >> (usize::from(ss_hor != 0) + usize::from(ss_ver != 0));
                    mask_trace_line(
                        self.frame_no,
                        "wmask",
                        chroma_idx,
                        sign,
                        self.bx,
                        self.by,
                        lw,
                        lh,
                        pred_hash(&self.pic.data[0], dst_off, stride, lw, lh, bpp),
                        hash_i16(t1),
                        hash_i16(t2),
                        pred_hash(&mask, 0, mn, mn, 1, 1),
                    );
                }
                self.scratch.seg_mask = mask;
                seg_mask_used = true;
            }
            COMP_INTER_WEDGE => {
                let masks = crate::decode::wedge::Masks::get();
                let mask = masks.wedge(
                    0,
                    usize::from(bs),
                    usize::from(b.mask_sign),
                    usize::from(b.wedge_idx),
                );
                let (t1, t2) = if b.mask_sign != 0 {
                    (&tmp[n..2 * n], &tmp[..n])
                } else {
                    (&tmp[..n], &tmp[n..2 * n])
                };
                crate::dsp::profil_olc!(
                    McMask,
                    (mc.mask)(
                        &mut self.pic.data[0][dst_off..],
                        stride,
                        t1,
                        t2,
                        lw,
                        lh,
                        mask,
                        bd,
                        bmax,
                    )
                );
                if dsp_trace().frame_ok(self.frame_no) {
                    mask_trace_line(
                        self.frame_no,
                        "mask",
                        0,
                        0,
                        self.bx,
                        self.by,
                        lw,
                        lh,
                        pred_hash(&self.pic.data[0], dst_off, stride, lw, lh, bpp),
                        hash_i16(t1),
                        hash_i16(t2),
                        pred_hash(mask, 0, lw * lh, lw * lh, 1, 1),
                    );
                }
            }
            _ => {}
        }

        // --- kroma --------------------------------------------------------
        if has_chroma {
            let cw = lw >> ss_hor;
            let ch = lh >> ss_ver;
            let cn = cw * ch;
            let seg_mask = if seg_mask_used {
                Some(core::mem::take(&mut self.scratch.seg_mask))
            } else {
                None
            };
            for pl in 1..3 {
                if ort {
                    match self.tam_ortalama(pl, b, bw4, bh4) {
                        Ok(true) => continue,
                        Ok(false) => {}
                        Err(e) => {
                            self.scratch.compinter = tmp;
                            return Err(e);
                        }
                    }
                }
                for i in 0..2 {
                    let ref_idx = if i == 0 { b.ref0 } else { b.ref1 };
                    let slot = usize::from(self.hdr.refidx[usize::from(ref_idx as u8)] as u8);
                    // dav1d: `imin(cbw4, cbh4) > 1 && gmv_warp_allowed`
                    let use_warp = b.inter_mode == 6
                        && self.gmv_warp_allowed[usize::from(ref_idx as u8)]
                        && (cw / 4).min(ch / 4) > 1;
                    let step_res = if use_warp {
                        let wp = WarpParams {
                            matrix: self.hdr.gmv[usize::from(ref_idx as u8)].matrix,
                            abcd: self.gmv_warp[usize::from(ref_idx as u8)],
                        };
                        self.warp_affine_block(
                            pl,
                            slot,
                            self.bx,
                            self.by,
                            bw4,
                            bh4,
                            &wp,
                            McOut::Prep {
                                tmp: &mut tmp[i * cn..(i + 1) * cn],
                            },
                        )
                    } else {
                        self.mc_block::<ICL>(
                            pl,
                            usize::from(ref_idx as u8),
                            self.bx,
                            self.by,
                            bw4,
                            bh4,
                            b.mv[i],
                            b.filter2d,
                            McOut::Prep {
                                tmp: &mut tmp[i * cn..(i + 1) * cn],
                            },
                        )
                    };
                    if let Err(e) = step_res {
                        if let Some(m) = seg_mask {
                            self.scratch.seg_mask = m;
                        }
                        self.scratch.compinter = tmp;
                        return Err(e);
                    }
                }
                let dst_x = (self.bx >> ss_hor) * 4;
                let dst_y = (self.by >> ss_ver) * 4;
                let dst_off = self.pic.off(pl, dst_x, dst_y);
                let stride = self.pic.stride[pl];
                match b.comp_type {
                    COMP_INTER_AVG => {
                        crate::dsp::profil_olc!(
                            McAvg,
                            (mc.avg)(
                                &mut self.pic.data[pl][dst_off..],
                                stride,
                                &tmp[..cn],
                                &tmp[cn..2 * cn],
                                cw,
                                ch,
                                bd,
                                bmax,
                            )
                        );
                        if dsp_trace().frame_ok(self.frame_no) {
                            avg_trace_line(
                                self.frame_no,
                                "avg",
                                self.bx,
                                self.by,
                                cw,
                                ch,
                                0,
                                pred_hash(&self.pic.data[pl], dst_off, stride, cw, ch, bpp),
                                hash_i16(&tmp[..cn]),
                                hash_i16(&tmp[cn..2 * cn]),
                            );
                        }
                    }
                    COMP_INTER_WEIGHTED_AVG => {
                        let w =
                            self.jnt_weights[usize::from(b.ref0 as u8)][usize::from(b.ref1 as u8)];
                        crate::dsp::profil_olc!(
                            McWAvg,
                            (mc.w_avg)(
                                &mut self.pic.data[pl][dst_off..],
                                stride,
                                &tmp[..cn],
                                &tmp[cn..2 * cn],
                                cw,
                                ch,
                                i32::from(w),
                                bd,
                                bmax,
                            )
                        );
                        if dsp_trace().frame_ok(self.frame_no) {
                            avg_trace_line(
                                self.frame_no,
                                "wavg",
                                self.bx,
                                self.by,
                                cw,
                                ch,
                                i32::from(w),
                                pred_hash(&self.pic.data[pl], dst_off, stride, cw, ch, bpp),
                                hash_i16(&tmp[..cn]),
                                hash_i16(&tmp[cn..2 * cn]),
                            );
                        }
                    }
                    COMP_INTER_WEDGE => {
                        let masks = crate::decode::wedge::Masks::get();
                        let mask = masks.wedge(
                            chroma_idx,
                            usize::from(bs),
                            usize::from(b.mask_sign),
                            usize::from(b.wedge_idx),
                        );
                        let (t1, t2) = if b.mask_sign != 0 {
                            (&tmp[cn..2 * cn], &tmp[..cn])
                        } else {
                            (&tmp[..cn], &tmp[cn..2 * cn])
                        };
                        crate::dsp::profil_olc!(
                            McMask,
                            (mc.mask)(
                                &mut self.pic.data[pl][dst_off..],
                                stride,
                                t1,
                                t2,
                                cw,
                                ch,
                                mask,
                                bd,
                                bmax,
                            )
                        );
                        if dsp_trace().frame_ok(self.frame_no) {
                            mask_trace_line(
                                self.frame_no,
                                "mask",
                                0,
                                0,
                                self.bx,
                                self.by,
                                cw,
                                ch,
                                pred_hash(&self.pic.data[pl], dst_off, stride, cw, ch, bpp),
                                hash_i16(t1),
                                hash_i16(t2),
                                pred_hash(mask, 0, cw * ch, cw * ch, 1, 1),
                            );
                        }
                    }
                    COMP_INTER_SEG => {
                        let Some(mask) = seg_mask.as_deref() else {
                            self.scratch.compinter = tmp;
                            return Err(Error::InvalidData("fark ağırlıklı compound maskesi yok"));
                        };
                        let (t1, t2) = if b.mask_sign != 0 {
                            (&tmp[cn..2 * cn], &tmp[..cn])
                        } else {
                            (&tmp[..cn], &tmp[cn..2 * cn])
                        };
                        crate::dsp::profil_olc!(
                            McMask,
                            (mc.mask)(
                                &mut self.pic.data[pl][dst_off..],
                                stride,
                                t1,
                                t2,
                                cw,
                                ch,
                                mask,
                                bd,
                                bmax,
                            )
                        );
                        if dsp_trace().frame_ok(self.frame_no) {
                            mask_trace_line(
                                self.frame_no,
                                "mask",
                                0,
                                0,
                                self.bx,
                                self.by,
                                cw,
                                ch,
                                pred_hash(&self.pic.data[pl], dst_off, stride, cw, ch, bpp),
                                hash_i16(t1),
                                hash_i16(t2),
                                pred_hash(mask, 0, cw * ch, cw * ch, 1, 1),
                            );
                        }
                    }
                    _ => {}
                }
            }
            if let Some(m) = seg_mask {
                self.scratch.seg_mask = m;
            }
        }
        self.scratch.compinter = tmp;
        Ok(())
    }

    /// Tek referans tahmini + interintra/OBMC/warp (`recon_tmpl.c:1567-1780`).
    fn recon_b_inter_single<const ICL: bool>(&mut self, bs: u8, b: &Av1Block) -> Result<()> {
        let b_dim = &t::BLOCK_DIMENSIONS[usize::from(bs)];
        let bw4 = usize::from(b_dim[0]);
        let bh4 = usize::from(b_dim[1]);
        let bx4 = self.bx & 31;
        let by4 = self.by & 31;
        let ss_hor = self.ss_hor;
        let ss_ver = self.ss_ver;
        let bmax = self.bd.max_sample() as u16;
        let bd = self.bd;
        let has_chroma = self.has_chroma
            && (bw4 > ss_hor || self.bx & 1 != 0)
            && (bh4 > ss_ver || self.by & 1 != 0);
        let w4 = bw4.min(self.bw - self.bx);
        let h4 = bh4.min(self.bh - self.by);
        let ref_slot = usize::from(self.hdr.refidx[usize::from(b.ref0 as u8)] as u8);
        let warp_ok = bw4.min(bh4) > 1
            && ((b.inter_mode == GLOBALMV && self.gmv_warp_allowed[usize::from(b.ref0 as u8)])
                || (b.motion_mode == MM_WARP && b.warp.is_some()));
        let warp_params = if b.motion_mode == MM_WARP {
            b.warp
        } else if b.inter_mode == GLOBALMV && self.gmv_warp_allowed[usize::from(b.ref0 as u8)] {
            Some(WarpParams {
                matrix: self.hdr.gmv[usize::from(b.ref0 as u8)].matrix,
                abcd: self.gmv_warp[usize::from(b.ref0 as u8)],
            })
        } else {
            None
        };

        // --- luma ---------------------------------------------------------
        if warp_ok {
            let wp = warp_params.ok_or(Error::InvalidData("warp parametresi yok"))?;
            self.warp_affine_block(
                0,
                ref_slot,
                self.bx,
                self.by,
                bw4,
                bh4,
                &wp,
                McOut::Pic {
                    plane: 0,
                    x: self.bx * 4,
                    y: self.by * 4,
                },
            )?;
        } else {
            let dst_x = self.bx * 4;
            let dst_y = self.by * 4;
            self.mc_block::<ICL>(
                0,
                usize::from(b.ref0 as u8),
                self.bx,
                self.by,
                bw4,
                bh4,
                b.mv[0],
                b.filter2d,
                McOut::Pic {
                    plane: 0,
                    x: dst_x,
                    y: dst_y,
                },
            )?;
            if b.motion_mode == MM_OBMC {
                let dst_off = self.pic.off(0, dst_x, dst_y);
                let stride = self.pic.stride[0];
                let mut dst = core::mem::take(&mut self.pic.data[0]);
                let dst_slice = &mut dst[dst_off..];
                self.obmc_block::<ICL>(0, dst_slice, stride, bs, bx4, by4, w4, h4)?;
                self.pic.data[0] = dst;
            }
        }
        if b.interintra_type != 0 {
            let dst_off = self.pic.off(0, self.bx * 4, self.by * 4);
            let stride = self.pic.stride[0];
            self.interintra_plane(0, b, bs, self.bx, self.by, bw4, bh4, dst_off, stride)?;
        }

        if !has_chroma {
            return Ok(());
        }

        // --- kroma --------------------------------------------------------
        let mut is_sub8x8 = bw4 == ss_hor || bh4 == ss_ver;
        if is_sub8x8 {
            if bw4 == 1 {
                is_sub8x8 &= self.refmvs.block_at(self.bx - 1, self.by).ref_pair[0] > 0;
            }
            if bh4 == ss_ver {
                is_sub8x8 &= self.refmvs.block_at(self.bx, self.by - 1).ref_pair[0] > 0;
            }
            if bw4 == 1 && bh4 == ss_ver {
                is_sub8x8 &= self.refmvs.block_at(self.bx - 1, self.by - 1).ref_pair[0] > 0;
            }
        }
        if is_sub8x8 {
            // dav1d `recon_tmpl.c:1636-1712` — komşu MV'leriyle kroma.
            self.tools.sub8x8_chroma += 1;
            let mut h_off = 0usize;
            let mut v_off = 0usize;
            let base_x = (self.bx >> ss_hor) * 4;
            let base_y = (self.by >> ss_ver) * 4;
            if bw4 == 1 && bh4 == ss_ver {
                let nb = self.refmvs.block_at(self.bx - 1, self.by - 1);
                for pl in 1..3 {
                    self.mc_chroma_ref::<ICL>(
                        pl,
                        nb.ref_pair[0] - 1,
                        self.bx - 1,
                        self.by - 1,
                        bw4,
                        bh4,
                        nb.mv[0],
                        self.tl_4x4_filter,
                        base_x,
                        base_y,
                    )?;
                }
                v_off = 2;
                h_off = 2;
            }
            if bw4 == 1 {
                let nb = self.refmvs.block_at(self.bx - 1, self.by);
                let left_filter = t::FILTER_2D[usize::from(self.blocks.left.filter[1][by4])]
                    [usize::from(self.blocks.left.filter[0][by4])];
                for pl in 1..3 {
                    self.mc_chroma_ref::<ICL>(
                        pl,
                        nb.ref_pair[0] - 1,
                        self.bx - 1,
                        self.by,
                        bw4,
                        bh4,
                        nb.mv[0],
                        left_filter,
                        base_x,
                        base_y + v_off,
                    )?;
                }
                h_off = 2;
            }
            if bh4 == ss_ver {
                let nb = self.refmvs.block_at(self.bx, self.by - 1);
                let ai = self.bx >> 5;
                let top_filter = t::FILTER_2D
                    [usize::from(self.blocks.above[self.above_base + ai].filter[1][bx4])]
                    [usize::from(self.blocks.above[self.above_base + ai].filter[0][bx4])];
                for pl in 1..3 {
                    self.mc_chroma_ref::<ICL>(
                        pl,
                        nb.ref_pair[0] - 1,
                        self.bx,
                        self.by - 1,
                        bw4,
                        bh4,
                        nb.mv[0],
                        top_filter,
                        base_x + h_off,
                        base_y,
                    )?;
                }
                v_off = 2;
            }
            for pl in 1..3 {
                self.mc_block::<ICL>(
                    pl,
                    usize::from(b.ref0 as u8),
                    self.bx,
                    self.by,
                    bw4,
                    bh4,
                    b.mv[0],
                    b.filter2d,
                    McOut::Pic {
                        plane: pl,
                        x: base_x + h_off,
                        y: base_y + v_off,
                    },
                )?;
            }
        } else {
            let cbw4 = bw4 << usize::from(bw4 == ss_hor);
            let cbh4 = bh4 << usize::from(bh4 == ss_ver);
            // dav1d `recon_tmpl.c:1717`: kroma warp'ı yalnız
            // `imin(cbw4, cbh4) > 1` iken (yani ≥8 kroma pikseli) çağrılır;
            // `warp_affine` 8×8 bloklar yazar ve küçük kroma bloğunda
            // tampon sonunu aşar.
            let cbw4_ctx = (bw4 + ss_hor) >> ss_hor;
            let cbh4_ctx = (bh4 + ss_ver) >> ss_ver;
            let cwarp_ok = (bw4.min(bh4) > 1)
                && cbw4_ctx.min(cbh4_ctx) > 1
                && (((b.inter_mode == GLOBALMV)
                    && self.gmv_warp_allowed[usize::from(b.ref0 as u8)])
                    || (b.motion_mode == MM_WARP && b.warp.is_some()));
            // U ve V aynı vektör/süzgeç/geometriyle: OBMC ve warp yoksa ortak
            // hesaplı çift çağrı; sağlanmazsa düzlem düzlem yol.
            let uv_yapildi = if cwarp_ok || b.motion_mode == MM_OBMC {
                false
            } else {
                let ref_idx = usize::from(b.ref0 as u8);
                let (bx, by) = (self.bx & !ss_hor, self.by & !ss_ver);
                let (x, y) = ((self.bx >> ss_hor) * 4, (self.by >> ss_ver) * 4);
                let (mv, f) = (b.mv[0], b.filter2d);
                if ICL {
                    self.mc_sik_uv(ref_idx, bx, by, cbw4, cbh4, mv, f, x, y)
                } else {
                    self.mc_uv_genel(ref_idx, bx, by, cbw4, cbh4, mv, f, x, y)
                }
            };
            // 8 bpc AVX512ICL OBMC: U ve V tahminleri önce, karışım kroma çifti için
            // tek `obmc_icl8::<2>` çağrısıyla (komşu geometrisi ortak).
            let uv_tok = if !uv_yapildi
                && !cwarp_ok
                && b.motion_mode == MM_OBMC
                && ICL
                && b_dim[0] >= 2
                && b_dim[1] >= 2
                && self.pic.stride[1] == self.pic.stride[2]
            {
                self.bdsp.mc_paketli8().or(self.bdsp.mc_paketli16())
            } else {
                None
            };
            let uv_obmc = uv_tok.is_some();
            if let Some(tok) = uv_tok {
                self.uv_obmc_icl8(tok, b, bs, cbw4, cbh4, bx4, by4, w4, h4)?;
            }
            for pl in 1..3 {
                if uv_yapildi || uv_obmc {
                    break;
                }
                if cwarp_ok {
                    let wp = warp_params.ok_or(Error::InvalidData("warp parametresi yok"))?;
                    self.warp_affine_block(
                        pl,
                        ref_slot,
                        self.bx,
                        self.by,
                        bw4,
                        bh4,
                        &wp,
                        McOut::Pic {
                            plane: pl,
                            x: (self.bx >> ss_hor) * 4,
                            y: (self.by >> ss_ver) * 4,
                        },
                    )?;
                } else {
                    let dst_x = (self.bx >> ss_hor) * 4;
                    let dst_y = (self.by >> ss_ver) * 4;
                    self.mc_block::<ICL>(
                        pl,
                        usize::from(b.ref0 as u8),
                        self.bx & !ss_hor,
                        self.by & !ss_ver,
                        cbw4,
                        cbh4,
                        b.mv[0],
                        b.filter2d,
                        McOut::Pic {
                            plane: pl,
                            x: dst_x,
                            y: dst_y,
                        },
                    )?;
                    if b.motion_mode == MM_OBMC {
                        let dst_off = self.pic.off(pl, dst_x, dst_y);
                        let stride = self.pic.stride[pl];
                        let mut dst = core::mem::take(&mut self.pic.data[pl]);
                        let dst_slice = &mut dst[dst_off..];
                        self.obmc_block::<ICL>(pl, dst_slice, stride, bs, bx4, by4, w4, h4)?;
                        self.pic.data[pl] = dst;
                    }
                }
            }
            if b.interintra_type != 0 {
                let cbw4 = (bw4 + ss_hor) >> ss_hor;
                let cbh4 = (bh4 + ss_ver) >> ss_ver;
                for pl in 1..3 {
                    let dst_off =
                        self.pic
                            .off(pl, (self.bx >> ss_hor) * 4, (self.by >> ss_ver) * 4);
                    let stride = self.pic.stride[pl];
                    self.interintra_plane(
                        pl,
                        b,
                        bs,
                        self.bx >> ss_hor,
                        self.by >> ss_ver,
                        cbw4,
                        cbh4,
                        dst_off,
                        stride,
                    )?;
                }
            }
        }
        let _ = (bmax, bd);
        Ok(())
    }

    /// `derive_warpmv` (`decode.c:264-340`) — komşu eşleşen MV'lerden affine.
    fn derive_warpmv(
        &self,
        bw4: usize,
        bh4: usize,
        masks: &[u64; 2],
        mv: Mv,
    ) -> (crate::bitstream::frame_header::WarpedMotionParams, bool) {
        use crate::bitstream::frame_header::{DEFAULT_WM_PARAMS, WarpedMotionParams};
        let mut pts = [[[0i32; 2]; 2]; 8];
        let mut np = 0usize;
        let dim = |bs: u8| -> [u8; 4] { t::BLOCK_DIMENSIONS[usize::from(bs)] };
        let add_sample = |pts: &mut [[[i32; 2]; 2]; 8],
                          np: &mut usize,
                          dx: i32,
                          dy: i32,
                          sx: i32,
                          sy: i32,
                          b: crate::decode::refmvs::RefBlock| {
            let d = dim(b.bs);
            pts[*np][0][0] = 16 * (2 * dx + sx * i32::from(d[0])) - 8;
            pts[*np][0][1] = 16 * (2 * dy + sy * i32::from(d[1])) - 8;
            pts[*np][1][0] = pts[*np][0][0] + i32::from(b.mv[0].x);
            pts[*np][1][1] = pts[*np][0][1] + i32::from(b.mv[0].y);
            *np += 1;
        };
        // dav1d `decode.c:281`: tek üst örnek özel yolu **yalnız alt 32
        // bite** bakar (`(unsigned) masks[0] == 1`). Bit 32 sağ-üst
        // örnektir ve özel yolu kapatmaz. 64 bit karşılaştırma sağ-üst
        // bit set iken genel yola düşürüyordu (`off = 0` → örnek x = 248;
        // dav1d'de `off = bx & (aw4-1)` → x = -8).
        if warp_uses_single_top_sample(masks) {
            let b = self.refmvs.block_at(self.bx, self.by - 1);
            let off = (self.bx & (usize::from(dim(b.bs)[0]) - 1)) as i32;
            add_sample(&mut pts, &mut np, -off, 0, 1, -1, b);
        } else {
            let mut off = 0usize;
            let mut xmask = masks[0] as u32;
            while np < 8 && xmask != 0 {
                let tz = xmask.trailing_zeros() as usize;
                off += tz;
                xmask >>= tz;
                let b = self.refmvs.block_at(self.bx + off, self.by - 1);
                add_sample(&mut pts, &mut np, off as i32, 0, 1, -1, b);
                xmask &= !1;
            }
        }
        if np < 8 && masks[1] == 1 {
            let b = self.refmvs.block_at(self.bx - 1, self.by);
            let off = (self.by & (usize::from(dim(b.bs)[1]) - 1)) as i32;
            add_sample(&mut pts, &mut np, 0, -off, -1, 1, b);
        } else {
            let mut off = 0usize;
            let mut ymask = masks[1] as u32;
            while np < 8 && ymask != 0 {
                let tz = ymask.trailing_zeros() as usize;
                off += tz;
                ymask >>= tz;
                let b = self.refmvs.block_at(self.bx - 1, self.by + off);
                add_sample(&mut pts, &mut np, 0, off as i32, -1, 1, b);
                ymask &= !1;
            }
        }
        if np < 8 && (masks[1] >> 32) != 0 {
            let b = self.refmvs.block_at(self.bx - 1, self.by - 1);
            add_sample(&mut pts, &mut np, 0, 0, -1, -1, b);
        }
        if np < 8 && (masks[0] >> 32) != 0 {
            let b = self.refmvs.block_at(self.bx + bw4, self.by - 1);
            add_sample(&mut pts, &mut np, bw4 as i32, 0, 1, -1, b);
        }
        // MV farkı eşiğine göre örnek seçimi (`decode.c:315-338`).
        let thresh = 4 * (bw4.max(bh4) as i32).clamp(4, 28);
        let mut mvd = [0i32; 8];
        let mut ret = 0usize;
        for i in 0..np {
            mvd[i] = (pts[i][1][0] - pts[i][0][0] - i32::from(mv.x)).abs()
                + (pts[i][1][1] - pts[i][0][1] - i32::from(mv.y)).abs();
            if mvd[i] > thresh {
                mvd[i] = -1;
            } else {
                ret += 1;
            }
        }
        if ret == 0 {
            ret = 1;
        } else {
            select_warp_samples(&mut pts, np, ret, &mut mvd);
        }
        let mut wm: WarpedMotionParams = DEFAULT_WM_PARAMS;
        let ok = warpv::find_affine_int(
            &pts[..ret],
            ret,
            bw4,
            bh4,
            (i32::from(mv.x), i32::from(mv.y)),
            &mut wm,
            self.bx,
            self.by,
        );
        // dav1d `dsp_trace.c` `Q`: `ret` örnek + sonuç + `matrix[2,3,5]`
        // (seçimden **sonraki** ilk `ret` örnek; Rust önceden seçimden önceki
        // `np` örneği basıyordu).
        if dsp_trace().frame_ok(self.frame_no) {
            let mut line = format!(
                "Q {} {} {} {} {} {}",
                self.frame_no,
                self.bx,
                self.by,
                ret,
                i32::from(mv.x),
                i32::from(mv.y)
            );
            for p in pts.iter().take(ret) {
                let _ = core::fmt::Write::write_fmt(
                    &mut line,
                    format_args!(" {}:{}:{}:{}", p[0][0], p[0][1], p[1][0], p[1][1]),
                );
            }
            let _ = core::fmt::Write::write_fmt(
                &mut line,
                format_args!(
                    " {} {} {} {}",
                    i32::from(ok),
                    wm.matrix[2],
                    wm.matrix[3],
                    wm.matrix[5]
                ),
            );
            crate::trace_eprintln!("{line}");
        }
        if ok {
            (wm, true)
        } else {
            (DEFAULT_WM_PARAMS, false)
        }
    }
}

/// `get_drl_context` (`env.h:437-445`).
fn get_drl_context(stack: &[Candidate; 8], idx: usize) -> usize {
    if stack[idx].weight >= 640 {
        usize::from(stack[idx + 1].weight < 640)
    } else if stack[idx + 1].weight < 640 {
        2
    } else {
        0
    }
}

/// `fix_mv_precision` (`env.h:462-474`).
fn fix_mv_precision(hdr: &FrameHeader, mv: &mut Mv) {
    let fix_int = |mv: &mut Mv| {
        let x = i32::from(mv.x);
        let y = i32::from(mv.y);
        mv.x = ((x - (x >> 15) + 3) & !7) as i16;
        mv.y = ((y - (y >> 15) + 3) & !7) as i16;
    };
    if hdr.force_integer_mv {
        fix_int(mv);
    } else if !hdr.hp {
        let x = i32::from(mv.x);
        let y = i32::from(mv.y);
        mv.x = ((x - (x >> 15)) & !1) as i16;
        mv.y = ((y - (y >> 15)) & !1) as i16;
    }
}

/// `dav1d_submit_frame` erken denetimleri (`src/decode.c:3452-3478`): inter
/// karede `primary_ref_frame` ve 7 referansın varlığı, boyut oranı ([1/2, 16])
/// ve piksel biçimi. Bu hatalarda dav1d referans yuvalarını **yenilemez**
/// (yenileme `decode.c:3676-3699` sonrasıdır); çağıran başlık yuvalarını geri
/// yükler ([`crate::api::Decoder`]).
pub(crate) fn validate_frame_refs(
    hdr: &FrameHeader,
    chroma: ChromaFormat,
    bd: BitDepth,
    refs: &[Option<Arc<RefFrame>>; 8],
) -> Result<()> {
    let is_inter = matches!(hdr.frame_type, FrameType::Inter | FrameType::Switch);
    if is_inter {
        for i in 0..7 {
            let slot = usize::from(hdr.refidx[i] as u8);
            let Some(r) = refs.get(slot).and_then(|r| r.as_ref()) else {
                return Err(Error::Unsupported("referans çözülmedi: inter referans"));
            };
            // dav1d `decode.c:3459-3464`: ölçekli referans serbesttir; yalnız
            // boyut oranı [1/2, 16] aralığında olmalıdır (SVC ölçeği).
            let cur_w = hdr.width[0] as usize;
            let cur_h = hdr.height as usize;
            if cur_w * 2 < r.pic.width
                || cur_h * 2 < r.pic.height
                || cur_w > r.pic.width * 16
                || cur_h > r.pic.height * 16
            {
                return Err(Error::InvalidData("ölçekli referans oranı aralık dışında"));
            }
            if r.chroma != chroma || r.bd != bd {
                return Err(Error::InvalidData("referans piksel biçimi uyuşmuyor"));
            }
        }
        if hdr.primary_ref_frame != 7 {
            let pr = usize::from(hdr.primary_ref_frame);
            let slot = usize::from(hdr.refidx[pr] as u8);
            if refs.get(slot).and_then(|r| r.as_ref()).is_none() {
                return Err(Error::Unsupported("referans çözülmedi: primary_ref_frame"));
            }
        }
    }

    Ok(())
}

/// Kare çözme girişi: seçim kuralını sağlayan kareleri çözer.
///
/// `tiles`, karo indeksine göre (satır-major) ham tile verisidir. Intra
/// kareler olduğu gibi, inter/switch kareler **tek referanslı** yolla çözülür.
/// Film grain kare çözümünü etkilemez: grain yalnız çıktı kopyasına
/// uygulanır (`crate::decode::filmgrain`, `Decoder`). Araç reddi yoktur;
/// kalan [`Error::Unsupported`] gerekçeleri yalnız eksik referans
/// ("referans çözülmedi"), `show_existing_frame` (bu yola gelmez) ve geçersiz
/// `seq.hbd`'dir; bu durumda **hiçbir çıktı üretilmez**.
///
/// `kare_hatti`: kareler arası boru hattında (`n_fc >= 2`) çağrıldı. Hatta bellek sınırı
/// verildiğinde `erken` yoktur. Görev grafiği (`AV1OXIDE_M4E`) sınır varken de açıktır: kare başı
/// rezervasyonu kare başlığından hesaplanır (`gorev_karesi::graf_ust_siniri`, gönderimde `U`ya girenle
/// aynı). İki geçişli çözümün sabit boyutlu karo bantları kare başında bütçeden ayrılır.
#[allow(clippy::too_many_arguments)]
pub(crate) fn decode_frame(
    seq: &SequenceHeader,
    hdr: &FrameHeader,
    tiles: &[&[u8]],
    dsp: &DspDispatch,
    refs: &[Option<Arc<RefFrame>>; 8],
    butce: &Butce,
    pool: &crate::thread::WorkerPool,
    inloop_filters: crate::api::InloopFilters,
    strict_std_compliance: bool,
    grain_hazirla: bool,
    cancel: Option<&Arc<core::sync::atomic::AtomicBool>>,
    erken: Option<ErkenIstegi<'_>>,
    kare_hatti: bool,
) -> Result<DecodedFrame> {
    if hdr.show_existing_frame {
        return Err(Error::Unsupported("show_existing_frame"));
    }
    let n_tiles = usize::from(hdr.tiling.cols) * usize::from(hdr.tiling.rows);
    if tiles.len() != n_tiles {
        return Err(Error::InvalidData(
            "tile verisi sayısı karo sayısına eşit değil",
        ));
    }
    let is_inter = matches!(hdr.frame_type, FrameType::Inter | FrameType::Switch);
    let chroma = match seq.layout.raw() {
        0 => ChromaFormat::Monochrome,
        1 => ChromaFormat::C420,
        2 => ChromaFormat::C422,
        _ => ChromaFormat::C444,
    };
    let bd = match seq.hbd {
        0 => BitDepth::Eight,
        1 => BitDepth::Ten,
        2 => BitDepth::Twelve,
        _ => return Err(Error::Unsupported("geçersiz seq hbd")),
    };
    let bw = ((hdr.width[0] as usize + 7) >> 3) << 1;
    let bh = ((hdr.height as usize + 7) >> 3) << 1;

    // --- referans doğrulaması (dav1d `decode.c:3446-3478`) ----------------
    validate_frame_refs(hdr, chroma, bd, refs)?;

    // --- CDF girişi (dav1d `decode.c:3481-3490`) -------------------------
    let qcat = crate::entropy::cdf::qcat_for_qidx(hdr.quant.yac);
    let mut cdf_gir = CdfGirdisi::yeni(hdr, refs, qcat, cancel.map_or(&NEVER_IPTAL, |c| &**c));

    // --- önceki segment haritası (dav1d `decode.c:3617-3651`) -------------
    let has_limit = butce.has_limit();
    let buf_pool = pool.buf_pool();
    let mut work_bufs = buf_pool.take_work_bufs(has_limit);
    let mut prev_segmap: Option<Arc<Vec<u8>>> = None;
    if hdr.segmentation.enabled
        && (hdr.segmentation.temporal || !hdr.segmentation.update_map)
        && hdr.primary_ref_frame != 7
    {
        let pr = usize::from(hdr.primary_ref_frame);
        let slot = usize::from(hdr.refidx[pr] as u8);
        if let Some(r) = refs.get(slot).and_then(|r| r.as_ref()) {
            let stride = ((bw + 31) >> 5) * 32;
            let height = ((bh + 31) >> 5) * 32;
            // dav1d `decode.c:3629-3631`: uygunluk referansın **kodlanan**
            // genişliğiyle (`ref_coded_width`, superres öncesi) sınanır.
            let ref_w = ((r.hdr.width[0] as usize + 7) >> 3) << 1;
            if ref_w == bw && r.bh == bh && r.segmap_bayt >= stride * height {
                let seg = r
                    .segmap
                    .get(cancel.map_or(&NEVER_IPTAL, |c| &**c))
                    .map_err(|_| Error::Unsupported("referans çözülmedi: primary_ref_frame"))?;
                if seg.len() >= stride * height {
                    let old_prev = buf_pool.take_segmap_vec(stride * height, has_limit);
                    prev_segmap = Some(Arc::new(
                        butce.reuse_kopya(old_prev, &seg[..stride * height])?,
                    ));
                }
            }
        }
    }

    let dt = dsp_trace();
    let trace_active = dt.on || dt.refmvs_trace || dt.lf_blk || cfg!(feature = "msac-trace");
    let parallel_tiles = pool.is_parallel() && n_tiles > 1 && !trace_active;
    // İki geçişli çözüm (M4c1): ayrıştırma / geri çatım ayrımı. Tanılama izleri ve probe varken
    // kapalı; aksi hâlde ortam kipine göre (bant sabit boyutlu ve kare başında bütçeden ayrılır).
    // M4-E: kareler arası hatta görev grafiği (`AV1OXIDE_M4E=1`): iki geçiş ve karo paralel yol yerine.
    #[cfg(all(feature = "std", not(target_arch = "wasm32")))]
    let m4e_graf = kare_hatti
        && !trace_active
        && !probe::enabled()
        && gorev_karesi::m4e_graf_kosulu(
            hdr,
            seq.sb128,
            pool.n_threads(),
            pool.is_parallel(),
            erken.is_some(),
            true,
        );
    #[cfg(not(all(feature = "std", not(target_arch = "wasm32"))))]
    let m4e_graf = false;
    let iki_gecis = !trace_active
        && !m4e_graf
        && !probe::enabled()
        && match iki_gecis::kip() {
            iki_gecis::Kip::Kapali => false,
            iki_gecis::Kip::Zorla => true,
            // Otomatik: yalnız büyük (>= 16 M piksel) ve az karolu (<= 16) karelerde. Ölçüm: bu karelerde
            // (gerçek 8K 2x2) CDF erken yayını duvar süresini kısaltır; küçük kareler ve yüzlerce
            // karolu Argon akışlarında ek katsayı bandı CPU'su (+%4..8) kazançsız gerilemedir.
            iki_gecis::Kip::Otomatik => {
                parallel_tiles
                    && erken.is_some()
                    && n_tiles <= 16
                    // Karo sayısı havuzu aşarsa geçiş 1/2 örtüşemez; yalnız ek bant maliyeti kalır
                    // (M4-R2b: t25 t4, 8 karo / 4 iş parçacığı).
                    && n_tiles <= pool.n_threads()
                    && (hdr.width[0] as usize).saturating_mul(hdr.height as usize) >= 16_000_000
            }
        };

    // İki geçişli çözümün karo bantları sabit boyutludur (`iki_gecis::bant_ust_siniri`: kare
    // geometrisinden içerikten bağımsız en kötü durum); bütçeden kare başında bir kez ayrılır ve
    // kare sonunda bırakılır (bant belirlenimli sayılır; sınır varken de kullanılabilir).
    let _bant_bekcisi = if iki_gecis {
        let bayt = iki_gecis::bant_ust_siniri(hdr, chroma, seq.sb128);
        butce.ayir(bayt)?;
        Some(iki_gecis::BantBekcisi { butce, bayt })
    } else {
        None
    };

    // M4-D ST kare düzeni (büyük karede varsayılan): SB satırı dış, karo sütunu iç döngü; tmvs ve
    // süzgeçler SB satırı başına (bkz. `sb_dongusu`). Yalnız tek iş parçacıklı havuzda.
    #[cfg(all(feature = "std", not(target_arch = "wasm32")))]
    let st_kip = if !pool.is_parallel()
        && !parallel_tiles
        && !trace_active
        && !iki_gecis
        && !has_limit
        && !probe::enabled()
        && erken.is_none()
    {
        sb_dongusu::kip_sec(hdr, chroma, bd)
    } else {
        0
    };
    #[cfg(not(all(feature = "std", not(target_arch = "wasm32"))))]
    let st_kip = 0u8;
    // M4-D K4 adım 2 görev grafiği (varsayılan; `AV1OXIDE_M4D_MT=0` eski yol): paralel havuzda
    // karo × SB satırı görevleri (bkz. `gorev_karesi`). Yalnız `n_fc = 1` karelerinde (kareler arası
    // boru hattında değil: hatta erken yayın yalnız sınırsız koşuda olduğundan sınırlı koşu başka
    // yoldan giderdi); uygun olmayan kareler (intrabc, superres, düzensiz karo satırları, iz) eski
    // yolda.
    // Bellek sınırı verilmiş ve verilmemiş koşular aynı yoldan gider: görevlerin belleği kare
    // başında belirlenimli olarak defterden ayrılır (`gorev_karesi` modül belgesi, bellek bütçesi).
    #[cfg(all(feature = "std", not(target_arch = "wasm32")))]
    let gorevli = pool.is_parallel()
        && (m4e_graf || (!kare_hatti && erken.is_none()))
        && !trace_active
        && !iki_gecis
        && !probe::enabled()
        && gorev_karesi::uygun(hdr, seq.sb128);
    #[cfg(not(all(feature = "std", not(target_arch = "wasm32"))))]
    let gorevli = {
        let _ = kare_hatti;
        false
    };
    // Kareler arası hatta görev grafiğinde birincil referansın CDF'si kurulum bittikten sonra, grafik
    // çalışmadan hemen önce beklenir (iskelet yayını ve kurulum CDF zincirinin dışında kalır);
    // öteki yollar CDF'yi burada bekler.
    if !(gorevli && m4e_graf) || hdr.primary_ref_frame == 7 {
        cdf_gir.hazir_yap()?;
    }
    let mut dec_yeri = None;
    let dec = Dec::new(
        &mut dec_yeri,
        seq,
        hdr,
        dsp,
        refs,
        prev_segmap,
        &mut work_bufs,
        buf_pool,
        butce,
        parallel_tiles || gorevli,
        strict_std_compliance,
        Some(pool),
        cancel.map(|c| &**c),
        st_kip != 0,
        // Kareler arası hatta görev grafiğinde temporal MV pencereleri tembel yüklenir (kurulum ve
        // iskelet yayını referansın tmvs satırlarını beklemez).
        (gorevli && m4e_graf).then(|| {
            cancel.map_or_else(
                || Arc::new(core::sync::atomic::AtomicBool::new(false)),
                Arc::clone,
            )
        }),
    )?;
    if hdr.primary_ref_frame != 7 {
        dec.tools.cdf_load = 1;
    }
    // Yeniden oynatma probu: bu, çözülen kaçıncı karedir (tanılama).
    dec.frame_no = probe::frame_start(
        hdr.width[0] as u32,
        hdr.height as u32,
        [8u8, 10, 12][usize::from(seq.hbd.min(2))],
        match seq.layout.raw() {
            0 => 0,
            1 => 1,
            2 => 2,
            _ => 3,
        },
    );
    // Tanılama: refmvs çağrı izi kare sırası (`AV1OXIDE_REFMVS_TRACE`).
    dec.refmvs.set_frame(dec.frame_no);
    // dav1d `decode.c:2766, 3720-3742`: temporal MV haritası (`save_tmvs`) yalnız
    // referans yuvası yenileyen (`refresh_frame_flags != 0`) ve `seq.ref_frame_mvs`
    // açık olan INTER/SWITCH karelerde kaydedilir.
    let save_tmvs = is_inter && seq.ref_frame_mvs && hdr.refresh_frame_flags != 0;
    let tmvs_stride = ((hdr.width[0] as usize + 127) & !127) >> 3;
    let tmvs_len = tmvs_stride * (bh >> 1).max(1);
    let allocate_tmvs = || {
        let old_tmvs = buf_pool.take_tmvs_vec(tmvs_len, has_limit);
        butce.reuse_vec(old_tmvs, tmvs_len, TemporalBlock::default())
    };
    let mut tmvs = Vec::new();
    // Tmvs SB satırı başına kaydedildi mi (`TmvsSatir`: ST kare düzeni ya da karo sıralı yol)?
    let mut tmvs_satirli = st_kip != 0;
    let run_deblock = inloop_filters.contains(crate::api::InloopFilters::DEBLOCK) && !dt.lf_off;
    let run_cdef = inloop_filters.contains(crate::api::InloopFilters::CDEF) && !dt.cdef_off;
    let run_lr = inloop_filters.contains(crate::api::InloopFilters::RESTORATION) && !dt.lr_off;
    // SB satırı boru hattı: son süzgeçler giriş çözümüyle örtüşür (bkz. `decode::sbpipe`).
    let boru = if parallel_tiles || gorevli || n_tiles != 1 || trace_active || iki_gecis {
        None
    } else {
        boru_uygun(dec, hdr, pool, run_deblock, run_cdef, run_lr)
    };
    let (mut boru_lf, mut boru_cdef, mut boru_lr) = boru
        .as_ref()
        .map_or((false, false, false), |b| (b.lf, b.cdef, b.lr));
    // İlerlemeli (erken yayınlanan) referans: yalnız satır satır kesinleşen kareler (SB satırı
    // boru hattı) için; aksi hâlde kare tamamlanınca klasik yayın. Bütçe sınırı varken kapalı.
    let mut erken_bekci: Option<ErkenBekci> = None;
    let mut erken_yayin: Option<ErkenYayin> = None;
    if let (Some(istek), true) = (
        erken.as_ref(),
        (boru.is_some()
            || (gorevli && m4e_graf)
            || (parallel_tiles
                && hdr.width[0] == hdr.width[1]
                // Karo sayısı havuzun yarısını aşan karede bağımlı kare karo görevlerini yine de
                // referans tamamlanana dek başlatamaz (bkz. `yalniz_done_referanslari_bekle`):
                // iskelet kazanç getirmez (M4-R2: t25, 63-120 karo). Ayrık iki geçişe aday
                // (`iki_gecis`) karelerde geçiş 1 iskeletle örtüştüğünden korunur.
                && (iki_gecis || n_tiles.saturating_mul(2) <= pool.n_threads())))
            && hdr.refresh_frame_flags != 0
            && !has_limit
            && crate::decode::progress::erken_acik(),
    ) {
        // Çok karolu kare (akış kapalı): düzlemler/tmvs yalnız bitince `publish_adopt` ile gelir;
        // iskelet tahsissizdir (ikinci bir tam kare tahsisi ve ızgara doldurma yok; M4-R2).
        let graf_iskelet = gorevli && m4e_graf;
        let ertelenmis = boru.is_none() && !akis_acik() && !graf_iskelet;
        let pix_pic = if graf_iskelet {
            // Görev grafiği: çalışma düzlemi iskeletin kendisidir (ikinci tahsis yok).
            let bos = PicBuf {
                data: [Vec::new(), Vec::new(), Vec::new()],
                ..dec.pic
            };
            core::mem::replace(&mut dec.pic, bos)
        } else if ertelenmis {
            PicBuf {
                data: [Vec::new(), Vec::new(), Vec::new()],
                ..dec.pic
            }
        } else {
            let pic_lens = PicBuf::plane_byte_lens(dec.pic.width, dec.pic.height, chroma, bd)?;
            PicBuf::new_with_reuse(
                dec.pic.width,
                dec.pic.height,
                chroma,
                bd,
                buf_pool.take_u8_triple(pic_lens, has_limit),
                butce,
            )?
        };
        let pix_lens = [
            dec.pic.data[0].len(),
            dec.pic.data[1].len(),
            dec.pic.data[2].len(),
        ];
        #[cfg(all(feature = "std", not(target_arch = "wasm32")))]
        let tmvs_satir_acik = gorev_karesi::m4e_tmvs_satir();
        #[cfg(not(all(feature = "std", not(target_arch = "wasm32"))))]
        let tmvs_satir_acik = false;
        let (tmvs_cell, tmvs_w) = if save_tmvs {
            let t = Arc::new(if ertelenmis || (graf_iskelet && !tmvs_satir_acik) {
                crate::decode::progress::TmvsShared::new_pending_deferred(tmvs_len, tmvs_stride)
            } else {
                crate::decode::progress::TmvsShared::new_pending(allocate_tmvs()?, tmvs_stride)
            });
            let w = t.writer();
            (t, w)
        } else {
            (
                Arc::new(crate::decode::progress::TmvsShared::new_done(
                    Vec::new(),
                    tmvs_stride,
                )),
                None,
            )
        };
        let pix = if ertelenmis {
            // Çok karolu kare: düzlemler yalnız süzgeçler bitince (`publish_adopt`) yayınlanır.
            crate::decode::progress::PixShared::new_deferred(pix_pic, pix_lens)
                .yalniz_done_isaretle()
        } else {
            crate::decode::progress::PixShared::new(pix_pic, false)
        };
        let pix = Arc::new(pix);
        let pix_w = pix
            .writer()
            .ok_or(Error::InvalidState("piksel yazarı alınamadı"))?;
        let rf = Arc::new(RefFrame {
            pic: pix,
            hdr: hdr.clone(),
            cdf: crate::decode::progress::Late::empty(),
            segmap: crate::decode::progress::Late::empty(),
            tmvs: tmvs_cell,
            tmvs_stride,
            segmap_bayt: dec.segmap.len(),
            refpoc: dec.refpoc,
            bh: dec.bh,
            chroma,
            bd,
            mc_identity: istek.mc_identity,
            capi_pic_id: istek.capi_pic_id,
            event_flags: istek.event_flags,
            seq_hdr: istek.seq_hdr.clone(),
            origin_task_id: istek.origin_task_id,
        });
        // Bekçi yayından ÖNCE kurulur: bundan sonraki her hata/panik bağımlıları uyandırır.
        erken_bekci = Some(ErkenBekci(Arc::clone(&rf)));
        istek.slot.publish_early(Arc::clone(&rf));
        #[cfg(all(feature = "std", not(target_arch = "wasm32")))]
        crate::decode::sbpipe::erken_kare_say();
        crate::decode::zaman::olay("iskelet", 0, 0);
        erken_yayin = Some(ErkenYayin {
            rf,
            pix: Some(pix_w),
            tmvs: tmvs_w,
        });
    }
    let mut boru_pre: Option<crate::decode::lr::LrCdefBackup> = None;
    let mut grain_prep: Option<alloc::boxed::Box<crate::decode::filmgrain::GrainPrep>> = None;
    // Kare sonu bağlamı yalnız `tiling.update` karosundan türetilir; diğer
    // karoların bağlamı saklanmaz (dav1d `decode.c:3317-3320`).
    let mut tile_cdfs: Vec<CdfContext> = butce.kapasite(1)?;
    if gorevli {
        #[cfg(all(feature = "std", not(target_arch = "wasm32")))]
        {
            if save_tmvs {
                tmvs = allocate_tmvs()?;
            }
            let grain = grain_istegi(hdr, dec.bd, dec.chroma, dec.bdsp, grain_hazirla);
            let iskelet = erken_yayin
                .as_mut()
                .and_then(|e| e.pix.take().map(|w| (Arc::clone(&e.rf.pic), w)));
            let tmvs_m = crate::sync::Mutex::new(core::mem::take(&mut tmvs));
            let cdfs_m = crate::sync::Mutex::new(core::mem::take(&mut tile_cdfs));
            // M4-E: kare sonu yayınları (CDF, tmvs, segmap) görev grafiğinden, ilgili karolar bitince
            // yapılır (bkz. `gorev_karesi::Kancalar`); süzgeçler sürerken bağımlı kare bunları kullanır.
            struct Yayin<'y, 'z, F: Fn(&[CdfContext]) -> Result<CdfContext> + Sync> {
                ey: &'y crate::sync::Mutex<Option<ErkenYayin>>,
                tmvs: &'y crate::sync::Mutex<Vec<TemporalBlock>>,
                butce: &'y Butce,
                buf_pool: &'y DecodeBufPool,
                has_limit: bool,
                cdf_hesapla: F,
                _z: core::marker::PhantomData<&'z ()>,
            }
            impl<F: Fn(&[CdfContext]) -> Result<CdfContext> + Sync> gorev_karesi::Kancalar
                for Yayin<'_, '_, F>
            {
                fn cdf(&self, c: &[CdfContext]) {
                    let g = self.ey.lock();
                    let Some(ey) = g.as_ref() else { return };
                    match (self.cdf_hesapla)(c) {
                        Ok(x) => ey.rf.cdf.set(x),
                        Err(_) => ey.rf.fail_all(),
                    }
                }
                fn tmvs_satirlar(&self, grid: &[TemporalBlock], rows: usize) {
                    let mut g = self.ey.lock();
                    let Some(ey) = g.as_mut() else { return };
                    if let Some(tw) = ey.tmvs.as_mut() {
                        let stride = grid.len() / tw.total_rows().max(1);
                        let r0 = tw.published();
                        if rows > r0 && stride != 0 {
                            tw.publish_rows(r0, &grid[r0 * stride..rows * stride]);
                        }
                    }
                }
                fn karolar_bitti(&self, d: &mut Dec<'_>) {
                    let mut g = self.ey.lock();
                    let Some(ey) = g.as_mut() else { return };
                    if let Some(tw) = ey.tmvs.as_mut() {
                        let mut t = self.tmvs.lock();
                        if tw.published() == 0 {
                            tw.publish_adopt(&mut t);
                        } else {
                            let stride = t.len() / tw.total_rows().max(1);
                            let r0 = tw.published();
                            if r0 < tw.total_rows() && stride != 0 {
                                tw.publish_rows(r0, &t[r0 * stride..]);
                            }
                        }
                        self.butce
                            .birak(t.len() * core::mem::size_of::<TemporalBlock>());
                        self.buf_pool.recycle_segmap_tmvs(
                            Vec::new(),
                            core::mem::take(&mut *t),
                            self.has_limit,
                        );
                    }
                    ey.rf.segmap.set(core::mem::take(&mut d.segmap));
                }
                fn hata(&self) {
                    if let Some(ey) = self.ey.lock().as_ref() {
                        ey.rf.fail_all();
                    }
                }
            }
            let ey_var = erken_yayin.is_some();
            let ey_m = crate::sync::Mutex::new(erken_yayin.take());
            let yayin = Yayin {
                ey: &ey_m,
                tmvs: &tmvs_m,
                butce,
                buf_pool,
                has_limit,
                cdf_hesapla: |c: &[CdfContext]| kare_sonu_cdf(hdr, &*cdf_gir.al()?, c),
                _z: core::marker::PhantomData,
            };
            let sonuc = gorev_karesi::kare_coz(
                dec,
                hdr,
                tiles,
                &cdf_gir,
                &cdfs_m,
                &tmvs_m,
                tmvs_stride,
                butce,
                &mut work_bufs,
                (run_deblock, run_cdef, run_lr),
                pool,
                grain,
                iskelet,
                ey_var.then_some(&yayin as &dyn gorev_karesi::Kancalar),
                m4e_graf,
            );
            erken_yayin = ey_m.into_inner();
            tmvs = tmvs_m.into_inner();
            tile_cdfs = cdfs_m.into_inner();
            let sonuc = sonuc?;
            // Süzgeçler `Suzgec(s)` zincirinde bitti: kare sonu süzgeçleri atlanır.
            boru_pre = sonuc.pre;
            grain_prep = sonuc.grain;
            (boru_lf, boru_cdef, boru_lr) = (true, true, true);
        }
    } else if parallel_tiles {
        if save_tmvs {
            tmvs = allocate_tmvs()?;
        }
        let rf_arg = erken_yayin.as_ref().map(|e| Arc::clone(&e.rf));
        let mut tmvs_yayinlandi = false;
        // Çok karolu SB satırı akışı (M4b-2): ayrık iki geçişli karede süzgeçler ve satır yayını
        // geçiş 2 ile örtüşür. Paylaşılan düzlem yazarı akışa geçer; kullanılmazsa geri alınır.
        let mut akis_alani = (iki_gecis
            && !has_limit
            && hdr.width[0] == hdr.width[1]
            && akis_acik()
            && erken_yayin.as_ref().is_some_and(|e| e.pix.is_some()))
        .then(|| AkisAlani {
            work_bufs: &mut work_bufs,
            pix: erken_yayin.as_mut().and_then(|e| e.pix.take()),
            run_deblock,
            run_cdef,
            run_lr,
            sonuc: None,
        });
        {
            // Ayrık kipte tmvs/segmap geçiş 1 birleştirmesi biter bitmez (geçiş 2 ve süzgeçlerden
            // ÖNCE) yayınlanır; sonraki karenin geçiş 1'i bunlarla geçiş 2 sürerken başlar.
            let mut kanca =
                |tmvs_v: &mut Vec<TemporalBlock>, segmap_v: &mut Vec<u8>| -> Result<()> {
                    if let Some(ey) = erken_yayin.as_mut() {
                        if let Some(tw) = ey.tmvs.as_mut() {
                            tw.publish_adopt(tmvs_v);
                            butce.birak(tmvs_v.len() * core::mem::size_of::<TemporalBlock>());
                            buf_pool.recycle_segmap_tmvs(
                                Vec::new(),
                                core::mem::take(tmvs_v),
                                has_limit,
                            );
                        }
                        ey.rf.segmap.set(core::mem::take(segmap_v));
                        crate::decode::zaman::olay("p1_yayin", 0, 0);
                        tmvs_yayinlandi = true;
                    }
                    Ok(())
                };
            decode_tiles_parallel(
                dec,
                hdr,
                tiles,
                &*cdf_gir.al()?,
                &mut tile_cdfs,
                &mut tmvs,
                tmvs_stride,
                butce,
                pool,
                cancel.cloned(),
                rf_arg,
                iki_gecis,
                Some(&mut kanca),
                akis_alani.as_mut(),
            )?;
        }
        if let Some(a) = akis_alani.take() {
            // Akış kullanılmadıysa yazar yerinde döner (klasik yayın: kare sonunda benimseme).
            let AkisAlani { pix, sonuc, .. } = a;
            if let (Some(ey), Some(w)) = (erken_yayin.as_mut(), pix) {
                ey.pix = Some(w);
            }
            if let Some(sn) = sonuc {
                boru_lf = sn.lf;
                boru_cdef = sn.cdef;
                boru_lr = sn.lr;
                boru_pre = sn.pre;
            }
        }
        // Karo çözümü ve birleştirme bitti: tmvs ızgarası ve segment haritası kesinleşti (süzgeçler
        // sürerken bağımlı kare bunları hemen kullanabilir). Izgara sıfır kopyayla benimsenir.
        // (Ayrık kipte bunlar geçiş 1 sonunda zaten yayınlanmıştır.)
        if let Some(ey) = erken_yayin.as_mut() {
            if !tmvs_yayinlandi {
                if let Some(tw) = ey.tmvs.as_mut() {
                    tw.publish_adopt(&mut tmvs);
                    // Benimsemeden dönen çalışma tahsisi artık gereksiz (defterden düşülür, havuza döner).
                    butce.birak(tmvs.len() * core::mem::size_of::<TemporalBlock>());
                    buf_pool.recycle_segmap_tmvs(Vec::new(), core::mem::take(&mut tmvs), has_limit);
                }
                ey.rf.segmap.set(core::mem::take(&mut dec.segmap));
            }
            crate::decode::zaman::olay("cozum_bitti", 0, 0);
        }
    } else if let Some(boru) = boru {
        (boru_pre, grain_prep) = boru_hatti_coz(
            boru,
            dec,
            hdr,
            tiles,
            &*cdf_gir.al()?,
            &mut tile_cdfs,
            butce,
            pool,
            buf_pool,
            &mut work_bufs,
            grain_hazirla,
            erken_yayin.take(),
        )?;
    } else if st_kip != 0 {
        #[cfg(all(feature = "std", not(target_arch = "wasm32")))]
        {
            if save_tmvs {
                tmvs = sb_dongusu::tmvs_ayir(buf_pool, butce, tmvs_len, has_limit)?;
            }
            let sonuc = sb_dongusu::st_kare_coz(
                dec,
                hdr,
                tiles,
                &*cdf_gir.al()?,
                &mut tile_cdfs,
                butce,
                &mut work_bufs,
                (run_deblock, run_cdef, run_lr),
                save_tmvs.then_some((&mut tmvs[..], tmvs_stride)),
                st_kip,
            )?;
            boru_pre = sonuc.pre;
            // Süzgeçler SB satırı başına yapıldıysa kare sonu süzgeçleri atlanır.
            if sonuc.suzuldu {
                (boru_lf, boru_cdef, boru_lr) = (true, true, true);
            }
        }
    } else if save_tmvs && !iki_gecis {
        // dav1d `decode.c:2766`: karo SB satırının temporal MV'leri ızgara önbellekte sıcakken
        // kaydedilir (ST kare düzeniyle aynı mekanizma; iki geçişli yol kancayı çağırmaz).
        tmvs = allocate_tmvs()?;
        let mut tmvs_satir =
            TmvsSatir::new(None, Some((&mut tmvs[..], tmvs_stride)), dec.sb_step >> 1);
        let mut kanca = |d: &Dec<'_>, sby: usize| {
            tmvs_satir.kaydet(&d.refmvs, sby, d.col_start, d.col_end);
        };
        dec.decode_tiles_sirali(
            hdr,
            tiles,
            &*cdf_gir.al()?,
            &mut tile_cdfs,
            Some(&mut kanca),
            false,
        )?;
        let sb_satiri = (dec.bh + dec.sb_step - 1) >> dec.sb_shift;
        tmvs_satir.tamamla(&dec.refmvs, usize::from(hdr.tiling.cols) * sb_satiri);
        tmvs_satirli = true;
    } else {
        dec.decode_tiles_sirali(hdr, tiles, &*cdf_gir.al()?, &mut tile_cdfs, None, iki_gecis)?;
    }
    // --- deblocking (`recon_tmpl.c:1987-2020`): kare bittikten sonra,
    // SB satırı sırasıyla önce dikey sonra yatay kenarlar. Intra tahmin
    // filtrelenmemiş pikselleri kullandığı için sonuç dav1d ile aynıdır.
    if let Some(lf) = dec.lf.as_mut().filter(|_| run_deblock && !boru_lf) {
        lf.apply(&mut dec.pic, hdr, dec.frame_no, dec.bdsp.lf(), butce, pool)?;
    }
    // LR şerit sınırı satırları deblocking sonrası, CDEF öncesi piksellerdir
    // (`dav1d_copy_lpf`, `lf_apply_tmpl.c:104-`); tam kare yerine yalnız LR
    // açık düzlemlerin 4-satırlık şerit sınırları saklanır (`4.A.1`).
    // CDEF kapalı olsa dahi LR açıkken deblock-sonrası (veya ham) piksellerden alınır.
    let mut pre_cdef = match dec.lr.as_ref().filter(|_| run_lr) {
        Some(_) if boru_lr => boru_pre.take(),
        Some(lr) => {
            let old_pre = work_bufs
                .lr_cdef_backup
                .take()
                .unwrap_or_else(|| [Vec::new(), Vec::new(), Vec::new()]);
            Some(crate::decode::lr::LrCdefBackup::capture(
                &dec.pic,
                lr.restore_planes,
                old_pre,
                butce,
            )?)
        }
        None => None,
    };
    // --- CDEF (`recon_tmpl.c:2099-2106`): deblocking'den **sonra**.
    // Filtre girdileri deblocking sonrası, CDEF öncesi piksellerdir; CDEF
    // kare sonunda 8 satırlık bantlar hâlinde uygulanır (bkz. `decode::cdef`).
    {
        if run_cdef && !boru_cdef {
            let (chroma, bd, frame_no) = (dec.chroma, dec.bd, dec.frame_no);
            crate::decode::cdef::apply(
                &mut dec.pic,
                hdr,
                chroma,
                bd,
                dec.bdsp.cdef(),
                dec.bdsp.cdef_paketli8(),
                dec.bdsp.cdef_paketli16(),
                &dec.cdef_state,
                &mut dec.tools,
                frame_no,
                butce,
                pool,
            )?;
        }
    }
    // --- superres (`recon_tmpl.c:2103-2104`): CDEF'ten **sonra**, LR'den önce.
    // Kare yatayda `width[1]`'e büyütülür; LR büyütülmüş karede çalışır ve
    // şerit sınırı satırları da büyütülmüş CDEF öncesi satırlardan gelir
    // (`lf_apply_tmpl.c:64-77`). Referans yuvasına ve çıktıya büyütülmüş kare
    // gider (bkz. `decode::superres`).
    if hdr.width[0] != hdr.width[1] {
        let sr = crate::decode::superres::Superres::new(
            hdr.width[0] as usize,
            hdr.width[1] as usize,
            dec.chroma,
        );
        let kernel = dsp.for_bit_depth(bd).resize();
        let (chroma, bd, bw, height) = (dec.chroma, dec.bd, dec.bw, dec.pic.height);
        let coded_stride = dec.pic.stride;
        let up = crate::decode::superres::upscale_planes(
            &mut dec.pic.data,
            coded_stride,
            height,
            bw,
            &sr,
            chroma,
            bd,
            kernel,
            butce,
            pool,
        )?;
        let up_pre = pre_cdef
            .as_ref()
            .map(|pre| {
                crate::decode::superres::upscale_lr_backup(
                    pre, bw, &sr, chroma, bd, up.stride, kernel, butce,
                )
            })
            .transpose()?;
        crate::decode::superres::trace(
            dec.frame_no,
            &up,
            up_pre.as_ref(),
            dec.lr.as_ref().map_or(0, |l| l.restore_planes),
            height,
            bw,
            dec.sb128,
            &sr,
            chroma,
            bd.bytes_per_sample(),
        );
        // Kodlanan boyuttaki düzlemler burada serbest kalır (defterden düşülür).
        butce.birak(dec.pic.bayt());
        for v in core::mem::take(&mut dec.pic.data) {
            buf_pool.put_u8_vec(v, has_limit);
        }
        if let Some(pre) = pre_cdef.take() {
            butce.birak(pre.bayt());
            work_bufs.lr_cdef_backup = Some(pre.data);
        }
        dec.pic = up;
        pre_cdef = up_pre;
        dec.tools.sr_frame = 1;
        dec.tools.sr_denom = u64::from(hdr.super_res.width_scale_denominator);
        dec.tools.sr_lr = u64::from(dec.lr.is_some());
    }
    // --- loop restoration (`recon_tmpl.c:2105-2106`): CDEF'ten (ve superres
    // büyütmesinden) **sonra**. Referans yuvasına LR sonrası kare gider.
    if let (Some(lr), Some(pre)) = (dec.lr.as_ref(), pre_cdef.as_mut())
        && run_lr
        && !boru_lr
    {
        let kernels = crate::decode::lr::LrKernels {
            wiener: dsp.for_bit_depth(bd).lr().wiener,
            sgr: dsp.for_bit_depth(bd).lr().sgr,
        };
        crate::decode::lr::apply(
            &mut dec.pic,
            pre,
            lr,
            dec.sb128,
            dec.bd,
            &kernels,
            &mut dec.tools,
            dec.frame_no,
            butce,
            pool,
        )?;
    }
    if let Some(pre) = pre_cdef.take() {
        butce.birak(pre.bayt());
        if work_bufs.lr_cdef_backup.is_none() {
            work_bufs.lr_cdef_backup = Some(pre.data);
        }
    }
    // --- kare sonu CDF (dav1d `decode.c:3317-3320`) -----------------------
    let cdf_out = if erken_bekci.is_some() {
        None
    } else {
        Some(kare_sonu_cdf_arc(
            hdr,
            &mut cdf_gir,
            &tile_cdfs,
            buf_pool.take_cdf(has_limit),
            butce,
        )?)
    };
    // --- temporal MV ızgarası (dav1d `decode.c:2766, 3230-3236, 3720-3742`) --
    if save_tmvs && !parallel_tiles && !gorevli && erken_bekci.is_none() && !tmvs_satirli {
        tmvs = allocate_tmvs()?;
        dec.refmvs.save_temporal(&mut tmvs, tmvs_stride);
    }

    let bpp = dec.bd.bytes_per_sample();
    if probe::enabled() {
        let mut hash = 0xcbf2_9ce4_8422_2325u64;
        let mut bytes = 0u64;
        let n_planes = dec.frame_plane_count();
        for pl in 0..n_planes {
            let (pw, ph) = if pl == 0 {
                (dec.pic.width, dec.pic.height)
            } else {
                (dec.pic.cw, dec.pic.ch)
            };
            let row_bytes = pw * bpp;
            let stride = dec.pic.stride[pl];
            let plane_data = &dec.pic.data[pl];
            for y in 0..ph {
                let row = &plane_data[y * stride..y * stride + row_bytes];
                for &v in row {
                    hash ^= u64::from(v);
                    hash = hash.wrapping_mul(0x100_0000_01b3);
                }
                bytes += row_bytes as u64;
            }
        }
        probe::frame_end(hash, bytes);
    }
    let mut tools = dec.tools;
    tools.sb128_frame = dec.sb128_frame;
    tools.multi_tile_frame = dec.multi_tile_frame;
    tools.segmentation_frame = dec.segmentation_frame;
    tools.qmatrix_frame = dec.qmatrix_frame;
    tools.lr_units = dec.lr_counts.units;
    tools.lr_switchable_units = dec.lr_counts.switchable_units;
    tools.lr_none_units = dec.lr_counts.none_units;
    tools.lr_wiener_units = dec.lr_counts.wiener_units;
    tools.lr_sgr_units = dec.lr_counts.sgr_units;
    if let Some(arc) = dec.prev_segmap.take()
        && let Ok(v) = Arc::try_unwrap(arc)
    {
        buf_pool.put_segmap_vec(v, has_limit);
    }
    work_bufs.lf = dec
        .lf
        .as_mut()
        .map(crate::decode::loopfilter::LfFrame::tamponlari_al)
        .unwrap_or_default();
    if !dec.blocks.above.is_empty() {
        work_bufs.blocks = dec.blocks.tamponlari_al();
    }
    if let Some(lr) = dec.lr.take() {
        work_bufs.lr_mask = lr.mask;
    }
    // Çözücü sökülür: tamponlar yuvadan alan alan taşınır (bütün yapı kopyalanmaz).
    let Some(Dec {
        cdef_state,
        scratch,
        refmvs: RefMvs { grid, rp_proj, .. },
        segmap,
        refpoc,
        bh,
        mut pic,
        chroma,
        bd,
        ..
    }) = dec_yeri
    else {
        return Err(Error::InvalidState("kare çözücü yuvası boş"));
    };
    work_bufs.cdef_state = Some(cdef_state);
    if !scratch.emu_edge.is_empty() {
        work_bufs.scratch = Some(scratch);
    }
    if !grid.is_empty() {
        work_bufs.refmvs_grid = grid;
    }
    if let Ok(rp) = Arc::try_unwrap(rp_proj) {
        work_bufs.refmvs_rp_proj = rp;
    }
    buf_pool.put_work_bufs(work_bufs, has_limit);
    // Çok karolu ilerlemeli kare: süzgeçler bitti; kesin düzlemler sıfır kopyayla benimsenir ve
    // `DONE` yayınlanır (eski, yayınlanmamış tahsisler `pic`te kalır ve aşağıda geri verilir).
    if let Some(ey) = erken_yayin.as_mut()
        && let Some(w) = ey.pix.as_mut()
    {
        w.publish_adopt(&mut pic.data);
    }
    // İlerlemeli kare: her hücre tamamlanmış olmalı (aksi hâlde bağımlılar sonsuza dek beklerdi).
    let early = match erken_bekci.as_ref() {
        Some(b) => {
            let rf = &b.0;
            if !rf.tamam_mi() {
                return Err(Error::InvalidState("erken yayınlanan kare tamamlanmadı"));
            }
            // Çalışma düzlemi artık gereksiz (kesin pikseller paylaşılan düzlemlerde).
            butce.birak(pic.bayt());
            for v in &mut pic.data {
                buf_pool.put_u8_vec(core::mem::take(v), has_limit);
            }
            Some(Arc::clone(rf))
        }
        None => None,
    };
    Ok(DecodedFrame {
        pic,
        chroma,
        bd,
        cdf: cdf_out,
        segmap,
        tmvs,
        tmvs_stride,
        refpoc,
        bh,
        tools,
        grain_prep,
        early,
    })
}

/// SB satırı boru hattının en az kaç SB satırlı karede kullanılacağı: daha kısa
/// karelerde ardışık bariyer + doldurma/boşaltma gecikmesi kazancı aşar.
#[cfg(all(feature = "std", not(target_arch = "wasm32")))]
const BORU_EN_AZ_SB_SATIRI: usize = 3;

/// Film grain şablonlarının boşta işçide ön hazırlık isteği (SB satırı boru hattı ve görev grafiği):
/// kare grain taşıyorsa ve çıktı aşaması hazır şablon kabul ediyorsa (`grain_hazirla`).
#[cfg(all(feature = "std", not(target_arch = "wasm32")))]
fn grain_istegi<'a>(
    hdr: &'a FrameHeader,
    bd: BitDepth,
    chroma: crate::frame::ChromaFormat,
    bdsp: &'a BitDepthDsp,
    grain_hazirla: bool,
) -> Option<crate::decode::sbpipe::GrainIstegi<'a>> {
    (grain_hazirla
        && crate::decode::filmgrain::has_grain(&hdr.film_grain.data)
        && !crate::decode::filmgrain::iz_ayarli())
    .then(|| crate::decode::sbpipe::GrainIstegi {
        bd,
        chroma,
        data: &hdr.film_grain.data,
        dsp: bdsp.fg(),
    })
}

/// Kare `sbh` SB satırıyla boru hattına yetecek kadar yüksek mi?
#[cfg(all(feature = "std", not(target_arch = "wasm32")))]
fn boru_satiri_yeterli(sbh: usize) -> bool {
    sbh >= BORU_EN_AZ_SB_SATIRI
}

/// Süzgeç tüketicisinin sayaçlarını kare sayaçlarına ekler.
#[cfg(all(feature = "std", not(target_arch = "wasm32")))]
fn suzgec_sayaclari_birlestir(d: &mut ToolCounts, t: &ToolCounts) {
    d.cdef_8x8_filtered += t.cdef_8x8_filtered;
    d.cdef_luma_blocks += t.cdef_luma_blocks;
    d.cdef_chroma_blocks += t.cdef_chroma_blocks;
    d.cdef_skipped64 += t.cdef_skipped64;
    d.cdef_skipped8 += t.cdef_skipped8;
    d.cdef_adj_zero += t.cdef_adj_zero;
    d.cdef_uv422_pri += t.cdef_uv422_pri;
    for (a, b) in d
        .cdef_dir_hist
        .iter_mut()
        .zip(t.cdef_dir_hist.iter().copied())
    {
        *a += b;
    }
    d.lr_wiener7 += t.lr_wiener7;
    d.lr_wiener5 += t.lr_wiener5;
    d.lr_sgr5x5 += t.lr_sgr5x5;
    d.lr_sgr3x3 += t.lr_sgr3x3;
    d.lr_sgrmix += t.lr_sgrmix;
    if t.lr_unit_y != 0 {
        d.lr_unit_y = t.lr_unit_y;
    }
    if t.lr_unit_uv != 0 {
        d.lr_unit_uv = t.lr_unit_uv;
    }
}

/// Geçiş 2 görevlerinin SB satırı parçalarını bıraktığı gelen kutusu ve geometrisi (akış kapalıyken `None`).
#[cfg(all(feature = "std", not(target_arch = "wasm32")))]
type AkisHucre = Option<crate::decode::progress::ParcaYazar>;
#[cfg(not(all(feature = "std", not(target_arch = "wasm32"))))]
type AkisHucre = Option<Arc<()>>;

/// Çok karolu SB satırı akışı etkin mi (yalnız `std` hedeflerinde)?
#[cfg(all(feature = "std", not(target_arch = "wasm32")))]
fn akis_acik() -> bool {
    crate::decode::sbpipe::akis_acik()
}
#[cfg(not(all(feature = "std", not(target_arch = "wasm32"))))]
fn akis_acik() -> bool {
    false
}

/// Çok karolu SB satırı akışı (M4b-2): çağıranın verdiği kaynaklar ve akışın sonucu.
#[cfg_attr(
    not(all(feature = "std", not(target_arch = "wasm32"))),
    allow(dead_code)
)]
struct AkisAlani<'a> {
    work_bufs: &'a mut WorkFrameBufs,
    /// Paylaşılan düzlemlerin tek yazarı (akış kullanılırsa tüketiciye geçer).
    pix: Option<crate::decode::progress::PixWriter>,
    run_deblock: bool,
    run_cdef: bool,
    run_lr: bool,
    sonuc: Option<AkisSonuc>,
}

/// Akış kullanıldıysa süzgeç aşamalarının tüketicide yapıldığını ve LR yedeğini bildirir.
#[cfg_attr(
    not(all(feature = "std", not(target_arch = "wasm32"))),
    allow(dead_code)
)]
struct AkisSonuc {
    lf: bool,
    cdef: bool,
    lr: bool,
    pre: Option<crate::decode::lr::LrCdefBackup>,
}

/// SB satırı boru hattı için seçilen aşamalar ve ayrılan tüketici işçisi.
struct BoruIstegi<'p> {
    lf: bool,
    cdef: bool,
    lr: bool,
    #[cfg(all(feature = "std", not(target_arch = "wasm32")))]
    _isci: crate::thread::ScopeWorkersGuard<'p>,
    #[cfg(not(all(feature = "std", not(target_arch = "wasm32"))))]
    _p: core::marker::PhantomData<&'p ()>,
}

/// Kare SB satırı boru hattına uygun mu? Koşullar: çok iş parçacıklı havuz, tek
/// karo, superres yok, süzgeç izi kapalı, en az bir süzgeç etkin, yeterince SB
/// satırı ve boşta bir havuz işçisi.
#[cfg(all(feature = "std", not(target_arch = "wasm32")))]
fn boru_uygun<'p>(
    dec: &Dec<'_>,
    hdr: &FrameHeader,
    pool: &'p crate::thread::WorkerPool,
    run_deblock: bool,
    run_cdef: bool,
    run_lr: bool,
) -> Option<BoruIstegi<'p>> {
    if !pool.is_parallel() || hdr.width[0] != hdr.width[1] {
        return None;
    }
    let sbh = (dec.bh + dec.sb_step - 1) >> dec.sb_shift;
    if !boru_satiri_yeterli(sbh) {
        return None;
    }
    let lf = run_deblock && dec.lf.is_some();
    let cdef = run_cdef
        && (hdr.cdef.y_strength.iter().any(|&v| v != 0)
            || hdr.cdef.uv_strength.iter().any(|&v| v != 0));
    let lr = run_lr && dec.lr.is_some();
    if !(lf || cdef || lr)
        || (lf && crate::decode::loopfilter::trace_on())
        || (cdef && !crate::decode::cdef::iz_kapali())
        || (lr && !crate::decode::lr::iz_kapali())
    {
        return None;
    }
    let isci = pool.boru_isci()?;
    Some(BoruIstegi {
        lf,
        cdef,
        lr,
        _isci: isci,
    })
}

#[cfg(not(all(feature = "std", not(target_arch = "wasm32"))))]
fn boru_uygun<'p>(
    _dec: &Dec<'_>,
    _hdr: &FrameHeader,
    _pool: &'p crate::thread::WorkerPool,
    _run_deblock: bool,
    _run_cdef: bool,
    _run_lr: bool,
) -> Option<BoruIstegi<'p>> {
    None
}

/// Tek karolu kareyi SB satırı boru hattıyla çözer: giriş çözümü çağıran iş
/// parçacığında, süzgeçler (LF → CDEF → LR) satır satır gölge karede bir havuz
/// işçisinde koşar; bitince gölge düzlemler `dec.pic`'e takas edilir. Çıktı kare
/// sonu süzgeç sırasıyla bit düzeyinde aynıdır. LR yedeğini (geri dönüşüm için)
/// döndürür.
#[cfg(all(feature = "std", not(target_arch = "wasm32")))]
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn boru_hatti_coz(
    boru: BoruIstegi<'_>,
    dec: &mut Dec<'_>,
    hdr: &FrameHeader,
    tiles: &[&[u8]],
    cdf_in: &CdfContext,
    tile_cdfs: &mut Vec<CdfContext>,
    butce: &Butce,
    pool: &crate::thread::WorkerPool,
    buf_pool: &DecodeBufPool,
    work_bufs: &mut WorkFrameBufs,
    grain_hazirla: bool,
    erken: Option<ErkenYayin>,
) -> Result<(
    Option<crate::decode::lr::LrCdefBackup>,
    Option<alloc::boxed::Box<crate::decode::filmgrain::GrainPrep>>,
)> {
    use crate::decode::cdef::{CdefAkis, CdefState};
    use crate::decode::loopfilter::LfFrame;
    use crate::decode::lr::{LrCdefBackup, LrKernels, LrState};
    use crate::decode::sbpipe::{
        Cikti, Geo, Golge, Hat, KapatBekcisi, Tuketici, Uretici, paket_ayir,
    };

    let has_limit = butce.has_limit();
    let (bd, chroma) = (dec.bd, dec.chroma);
    let (ss_hor, ss_ver) = (dec.ss_hor, dec.ss_ver);
    // --- gölge durum (üretici tarafında, tüketici başlamadan) -------------
    let mut golge_bufs = buf_pool.take_work_bufs(has_limit);
    let pic_lens = PicBuf::plane_byte_lens(dec.pic.width, dec.pic.height, chroma, bd)?;
    let g_pic = PicBuf::new_with_reuse(
        dec.pic.width,
        dec.pic.height,
        chroma,
        bd,
        buf_pool.take_u8_triple(pic_lens, has_limit),
        butce,
    )?;
    let g_lf = if boru.lf {
        Some(LfFrame::new_with_reuse(
            hdr,
            dec.w4,
            dec.h4,
            ss_hor,
            ss_ver,
            dec.sb128,
            core::mem::take(&mut golge_bufs.lf),
            butce,
            true,
        )?)
    } else {
        None
    };
    let g_cdef = CdefState::new_with_reuse(dec.bw, dec.bh, golge_bufs.cdef_state.take(), butce)?;
    let g_lr = if boru.lr {
        LrState::new_with_reuse(hdr, chroma, core::mem::take(&mut golge_bufs.lr_mask), butce)?
    } else {
        None
    };
    let lf_baslari = match g_lf.as_ref() {
        Some(lf) => Some(lf.karo_satiri_baslari(hdr, butce)?),
        None => None,
    };
    let cdef_akis = if boru.cdef {
        CdefAkis::yeni(
            &g_pic,
            hdr,
            chroma,
            bd,
            dec.bdsp.cdef(),
            dec.bdsp.cdef_paketli8(),
            dec.bdsp.cdef_paketli16(),
            butce,
        )?
    } else {
        None
    };
    let pre = match g_lr.as_ref() {
        Some(lr) => {
            let old_pre = work_bufs
                .lr_cdef_backup
                .take()
                .unwrap_or_else(|| [Vec::new(), Vec::new(), Vec::new()]);
            Some(LrCdefBackup::ayir(
                &g_pic,
                lr.restore_planes,
                old_pre,
                butce,
            )?)
        }
        None => None,
    };
    let sb_px = 64usize << usize::from(dec.sb128);
    let geo = Geo {
        sb_px,
        sbh: (dec.bh + dec.sb_step - 1) >> dec.sb_shift,
        ss_ver,
        plane_len: [
            g_pic.data[0].len(),
            g_pic.data[1].len(),
            g_pic.data[2].len(),
        ],
        stride: g_pic.stride,
        n_planes: if dec.has_chroma { 3 } else { 1 },
    };
    let (paketler, _paket_bekcisi) =
        paket_ayir(&geo, g_lf.as_ref(), &g_cdef, g_lr.as_ref(), butce)?;
    let hat = Hat::yeni(paketler);
    let uretici = Uretici { hat: &hat, geo };
    let uv_lvl = hdr.loopfilter.level_u != 0 || hdr.loopfilter.level_v != 0;
    // Erken yayın: piksel yazarı tüketiciye, tmvs yazarı üreticiye gider; CDF/segmap hücreleri
    // üretici bitince (karo çözümü sonu) yazılır.
    let (erken_pix, erken_rf, mut erken_tmvs) = match erken {
        Some(e) => (e.pix, Some(e.rf), e.tmvs),
        None => (None, None, None),
    };
    let tmvs_stride = erken_rf.as_ref().map_or(0, |r| r.tmvs_stride);
    let sb8 = sb_px / 8;
    let mut tmvs_scratch: Vec<TemporalBlock> = Vec::new();
    let tuketici = Tuketici {
        hat: &hat,
        golge: Golge {
            pic: g_pic,
            lf: g_lf,
            cdef: g_cdef,
            lr: g_lr,
        },
        geo,
        hdr,
        frame_no: dec.frame_no,
        lf_dsp: dec.bdsp.lf(),
        lf_baslari,
        uv_lvl,
        cdef: cdef_akis,
        pre,
        lr_kernels: LrKernels {
            wiener: dec.bdsp.lr().wiener,
            sgr: dec.bdsp.lr().sgr,
        },
        bd,
        sb128: dec.sb128,
        butce,
        yayin: erken_pix,
        grain: grain_istegi(hdr, bd, chroma, dec.bdsp, grain_hazirla),
        pool: None,
    };
    // --- eşzamanlı çalıştırma ---------------------------------------------
    let cikti_yuvasi: crate::sync::Mutex<Option<std::thread::Result<Cikti>>> =
        crate::sync::Mutex::new(None);
    let cozum = pool.boru_calistir(
        || {
            let c = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| tuketici.calis()));
            *cikti_yuvasi.lock() = Some(c);
        },
        || {
            let _kapat = KapatBekcisi(&hat);
            let r = {
                let mut kanca = |d: &Dec<'_>, sby: usize| {
                    uretici.satir(&d.pic, d.lf.as_ref(), &d.cdef_state, d.lr.as_ref(), sby);
                    if let Some(tw) = erken_tmvs.as_mut() {
                        tmvs_satir_yayinla(
                            tw,
                            &mut tmvs_scratch,
                            &d.refmvs,
                            tmvs_stride,
                            (sby + 1) * sb8,
                        );
                    }
                };
                dec.decode_tiles_sirali(hdr, tiles, cdf_in, tile_cdfs, Some(&mut kanca), false)
            };
            // Karo çözümü bitti: tmvs'nin kalan satırları, kare sonu CDF'si ve segmap kesinleşti
            // (süzgeç kuyruğu sürerken bağımlı kare bunları hemen kullanabilir).
            if r.is_ok()
                && let Some(rf) = erken_rf.as_ref()
            {
                if let Some(tw) = erken_tmvs.as_mut() {
                    tmvs_satir_yayinla(tw, &mut tmvs_scratch, &dec.refmvs, tmvs_stride, usize::MAX);
                }
                crate::decode::zaman::olay("cozum_bitti", 0, 0);
                match kare_sonu_cdf(hdr, cdf_in, tile_cdfs) {
                    Ok(c) => {
                        rf.cdf.set(c);
                        rf.segmap.set(core::mem::take(&mut dec.segmap));
                    }
                    Err(e) => return Err(e),
                }
            }
            r
        },
    );
    let Some(cozum) = cozum else {
        return Err(Error::InvalidState("SB satırı havuzu kurulamadı"));
    };
    cozum?;
    let cikti = match cikti_yuvasi.into_inner() {
        Some(Ok(c)) => c,
        Some(Err(_)) => {
            return Err(Error::InvalidState("paralel işçi görevi panikledi"));
        }
        None => return Err(Error::InvalidState("SB satırı tüketicisi çalışmadı")),
    };
    if let Some(e) = cikti.hata {
        return Err(e);
    }
    crate::decode::sbpipe::kare_say();
    // --- süzülmüş gölge kareyi yerine al -----------------------------------
    let Cikti {
        golge: mut g,
        pre,
        tools: t,
        grain,
        ..
    } = cikti;
    core::mem::swap(&mut dec.pic.data, &mut g.pic.data);
    butce.birak(g.pic.bayt());
    for v in g.pic.data {
        buf_pool.put_u8_vec(v, has_limit);
    }
    golge_bufs.lf =
        g.lf.as_mut()
            .map(LfFrame::tamponlari_al)
            .unwrap_or_default();
    golge_bufs.cdef_state = Some(g.cdef);
    if let Some(l) = g.lr {
        golge_bufs.lr_mask = l.mask;
    }
    buf_pool.put_work_bufs(golge_bufs, has_limit);
    suzgec_sayaclari_birlestir(&mut dec.tools, &t);
    Ok((pre, grain))
}

#[cfg(not(all(feature = "std", not(target_arch = "wasm32"))))]
#[allow(clippy::too_many_arguments)]
fn boru_hatti_coz(
    _boru: BoruIstegi<'_>,
    _dec: &mut Dec<'_>,
    _hdr: &FrameHeader,
    _tiles: &[&[u8]],
    _cdf_in: &CdfContext,
    _tile_cdfs: &mut Vec<CdfContext>,
    _butce: &Butce,
    _pool: &crate::thread::WorkerPool,
    _buf_pool: &DecodeBufPool,
    _work_bufs: &mut WorkFrameBufs,
    _grain_hazirla: bool,
    _erken: Option<ErkenYayin>,
) -> Result<(
    Option<crate::decode::lr::LrCdefBackup>,
    Option<alloc::boxed::Box<crate::decode::filmgrain::GrainPrep>>,
)> {
    Err(Error::Unsupported("SB satırı boru hattı bu hedefte yok"))
}

/// Karo birleştirme görevlerinin satır dilimi boyutları (piksel, tmvs). Üretimde
/// sabit 128/32; birim testler küçük değer verip dilim sınırlarını zorlar.
#[cfg(test)]
pub(crate) static TEST_DILIM: [core::sync::atomic::AtomicUsize; 2] = [
    core::sync::atomic::AtomicUsize::new(0),
    core::sync::atomic::AtomicUsize::new(0),
];

#[inline]
#[cfg_attr(
    not(all(feature = "std", not(target_arch = "wasm32"))),
    allow(dead_code)
)]
fn birlestirme_dilimleri() -> (usize, usize) {
    #[cfg(test)]
    {
        use core::sync::atomic::Ordering::Relaxed;
        let (a, b) = (TEST_DILIM[0].load(Relaxed), TEST_DILIM[1].load(Relaxed));
        if a != 0 && b != 0 {
            return (a, b);
        }
    }
    (128, 32)
}

struct TileWork {
    tile_row: usize,
    tile_col: usize,
    row_start: usize,
    row_end_sb4: usize,
    row_end: usize,
    col_start: usize,
    col_end_sb4: usize,
    col_end: usize,
    tile_segmap_stride: usize,
    lr_ops_cap: usize,
    data: Vec<u8>,
    cdf: CdfContext,
    pic_data: [Vec<u8>; 3],
    pic_stride: [usize; 3],
    pic_x_base: [usize; 3],
    pic_y_base: [usize; 3],
    lf: Option<crate::decode::loopfilter::LfFrame>,
    cdef_state: Option<crate::decode::cdef::CdefState>,
    lr: Option<crate::decode::lr::LrState>,
    lr_counts: crate::decode::lr::LrSyntaxCounts,
    segmap: Vec<u8>,
    refmvs: Option<RefMvs>,
    tools: ToolCounts,
    /// Ayrık iki geçiş (M4c2): geçiş 1 bitti, geçiş 2 bu devir durumuyla sürer.
    p1: Option<P1Devir>,
}

/// Geçiş 1'den geçiş 2'ye geçen karo durumu (bant dahil; `Dec` kendine referanslı olmadığından
/// referans alanları geçiş 2'de yeniden kurulur).
struct P1Devir {
    above_base: usize,
    col_start: usize,
    col_end: usize,
    row_start: usize,
    row_end: usize,
    last_qidx: i32,
    last_delta_lf: [i8; 4],
    lflvl: crate::decode::loopfilter::LfLvlAll,
    dq: [[[u16; 2]; 3]; 8],
    cdef_idx: [i32; 4],
    pal: Palette,
    tape: Option<iki_gecis::TileTape>,
}

#[allow(dead_code)]
struct PicTileSrc {
    data: Vec<u8>,
    src_stride: usize,
    x_base: usize,
    y_base: usize,
    row_start: usize,
    row_end_sb4: usize,
    col_start: usize,
    col_end_sb4: usize,
}
#[allow(dead_code)]
struct TemporalTileSrc {
    rmv: RefMvs,
    work_idx: usize,
    row_end: usize,
    col_end: usize,
}
#[allow(dead_code)]
struct LfTileSrc {
    lf: crate::decode::loopfilter::LfFrame,
    tile_row: usize,
    tile_col: usize,
    row_start: usize,
    row_end: usize,
    col_start: usize,
    col_end: usize,
}
#[allow(dead_code)]
struct SegCdefTileSrc {
    segmap: Vec<u8>,
    tile_segmap_stride: usize,
    cdef_state: Option<crate::decode::cdef::CdefState>,
    row_start: usize,
    row_end: usize,
    col_start: usize,
    col_end: usize,
}
#[allow(dead_code)]
enum ScopedMergeTask<'a> {
    PicStrip {
        dst: &'a mut [u8],
        dst_y0: usize,
        dst_stride: usize,
        bpp: usize,
        sh: usize,
        sv: usize,
        tiles: &'a [PicTileSrc],
    },
    TemporalMvStrip {
        dst: &'a mut [TemporalBlock],
        dst_y0: usize,
        tiles: &'a [TemporalTileSrc],
    },
    Lf {
        lf: &'a mut crate::decode::loopfilter::LfFrame,
        w4: usize,
        h4: usize,
        tiles: Vec<LfTileSrc>,
    },
    SegmapAndCdef {
        segmap: &'a mut [u8],
        segmap_stride: usize,
        bh: usize,
        cdef_state: &'a mut crate::decode::cdef::CdefState,
        tiles: Vec<SegCdefTileSrc>,
    },
}
#[allow(clippy::large_enum_variant)]
enum MergeComponent {
    PicPlane {
        plane: usize,
        data: Vec<u8>,
        dst_stride: usize,
        bpp: usize,
        sh: usize,
        sv: usize,
    },
    TemporalMvs {
        data: Vec<TemporalBlock>,
    },
    Lf {
        lf: crate::decode::loopfilter::LfFrame,
        w4: usize,
        h4: usize,
    },
    SegmapAndCdef {
        segmap: Vec<u8>,
        segmap_stride: usize,
        bh: usize,
        cdef_state: crate::decode::cdef::CdefState,
    },
}

/// Çok karolu karenin (`decode_tiles_parallel`) karo dalgası bayt hesabının girdileri. Aynı
/// işlevler hem tahsiste hem kare rezervasyonunda (`Decoder::kare_rezervasyonu`, `U`) kullanılır:
/// hesap tek kaynaktır.
pub(crate) struct DalgaGirdi<'a> {
    pub(crate) hdr: &'a FrameHeader,
    pub(crate) n_threads: usize,
    pub(crate) n_tiles: usize,
    pub(crate) bd: BitDepth,
    pub(crate) chroma_var: bool,
    pub(crate) ss_hor: usize,
    pub(crate) ss_ver: usize,
    pub(crate) w4: usize,
    pub(crate) h4: usize,
    pub(crate) bh: usize,
    pub(crate) bw: usize,
    pub(crate) sb_shift: u32,
    pub(crate) sb_step: usize,
    pub(crate) sb128w: usize,
    pub(crate) pic_bayt: usize,
    #[cfg_attr(
        not(all(feature = "std", not(target_arch = "wasm32"))),
        allow(dead_code)
    )]
    pub(crate) y_len: usize,
    pub(crate) has_lf: bool,
    pub(crate) has_lr: bool,
    pub(crate) save_tmvs: bool,
    pub(crate) need_segmap: bool,
    pub(crate) need_refmvs: bool,
    pub(crate) iw4: usize,
    pub(crate) ih4: usize,
}

impl DalgaGirdi<'_> {
    fn satir_siniri(&self, tile_row: usize) -> (usize, usize, usize) {
        let max_sb_rows = (self.bh + self.sb_step - 1) >> self.sb_shift;
        let row_start_sb = usize::from(self.hdr.tiling.row_start_sb[tile_row]);
        let row_end_sb = usize::from(self.hdr.tiling.row_start_sb[tile_row + 1]).min(max_sb_rows);
        let row_start = row_start_sb << self.sb_shift;
        let row_end_sb4 = row_end_sb << self.sb_shift;
        let row_end = row_end_sb4.min(self.bh);
        (row_start, row_end_sb4, row_end)
    }

    /// Karo satırı sınırları bitişik ve sıralı mı (dalgalı çözüm için).
    #[cfg_attr(
        not(all(feature = "std", not(target_arch = "wasm32"))),
        allow(dead_code)
    )]
    pub(crate) fn monoton(&self) -> bool {
        let n_rows = usize::from(self.hdr.tiling.rows);
        n_rows >= 2
            && (0..n_rows - 1).all(|r| {
                let a = self.satir_siniri(r);
                let b = self.satir_siniri(r + 1);
                a.1 == b.0 && a.0 <= a.1 && a.2 == b.0
            })
    }

    /// `(worker_cap, wave_rows)`: karo çözümü işçi sayısı ve dalga başına karo satırı.
    pub(crate) fn plan(&self) -> (usize, usize) {
        let n_rows = usize::from(self.hdr.tiling.rows);
        #[cfg(all(feature = "std", not(target_arch = "wasm32")))]
        let n_cols = usize::from(self.hdr.tiling.cols);
        let scratch_per_worker =
            Scratch::tile_byte_len(self.bd).saturating_add(Blocks::tile_byte_len(self.sb128w));
        let worker_cap = self
            .n_threads
            .min((self.pic_bayt.saturating_mul(2) / scratch_per_worker).max(4));
        #[cfg(all(feature = "std", not(target_arch = "wasm32")))]
        let wave_rows = {
            if self.monoton() {
                if worker_cap <= 4 && self.y_len < 4 * 1024 * 1024 {
                    1
                } else {
                    let target_tiles = (worker_cap * 3 / 2).max(16);
                    target_tiles.div_ceil(n_cols.max(1)).clamp(1, n_rows)
                }
            } else {
                n_rows
            }
        };
        #[cfg(not(all(feature = "std", not(target_arch = "wasm32"))))]
        let wave_rows = n_rows;
        (worker_cap, wave_rows)
    }

    /// Eşzamanlı çözülen en çok karo işçisi sayısı.
    pub(crate) fn aktif_isci(&self, worker_cap: usize, wave_rows: usize) -> usize {
        let n_cols = usize::from(self.hdr.tiling.cols);
        let max_wave_tiles = wave_rows.saturating_mul(n_cols).max(1);
        worker_cap.min(max_wave_tiles).min(self.n_tiles).max(1)
    }

    /// Karo satırı dalgasının `[wave_r_start, wave_r_end)` geçici tampon baytı (ham karo verisi
    /// kopyaları `tile_len` ile verilir).
    pub(crate) fn dalga_bayti(
        &self,
        wave_r_start: usize,
        wave_r_end: usize,
        worker_cap: usize,
        active_tile_workers: usize,
        tile_len: &dyn Fn(usize) -> usize,
    ) -> Result<usize> {
        use crate::sync::Mutex;
        let hdr = self.hdr;
        let n_cols = usize::from(hdr.tiling.cols);
        let allow_intrabc = hdr.allow_intrabc;
        let bpp = self.bd.bytes_per_sample();
        let has_chroma = self.chroma_var;
        let (ss_hor, ss_ver, w4, h4, sb128w) =
            (self.ss_hor, self.ss_ver, self.w4, self.h4, self.sb128w);
        let (has_lf, has_lr, save_tmvs, need_segmap, need_refmvs) = (
            self.has_lf,
            self.has_lr,
            self.save_tmvs,
            self.need_segmap,
            self.need_refmvs,
        );
        let max_sb_cols = (self.bw + self.sb_step - 1) >> self.sb_shift;
        let sb_shift = self.sb_shift;
        let dec = self;
        let wave_r_count = wave_r_end - wave_r_start;
        let wave_tiles_count = wave_r_count * n_cols;
        let chunked_tiles = worker_cap < self.n_threads && wave_tiles_count > active_tile_workers;
        let plane_buckets = if has_chroma { 3usize } else { 1usize };
        let merge_tile_bytes = plane_buckets
            .saturating_mul(core::mem::size_of::<PicTileSrc>())
            .saturating_add(if save_tmvs {
                core::mem::size_of::<TemporalTileSrc>()
            } else {
                0
            })
            .saturating_add(if has_lf {
                core::mem::size_of::<LfTileSrc>()
            } else {
                0
            })
            .saturating_add(core::mem::size_of::<SegCdefTileSrc>())
            .saturating_add(core::mem::size_of::<
                Mutex<crate::frame::butce::Kutu<TileWork>>,
            >());
        let merge_row_bytes = plane_buckets
            .saturating_mul(core::mem::size_of::<Vec<PicTileSrc>>())
            .saturating_add(if save_tmvs {
                core::mem::size_of::<Vec<TemporalTileSrc>>()
            } else {
                0
            })
            .saturating_add(4 * core::mem::size_of::<ScopedMergeTask<'_>>())
            .saturating_add(256);

        let row_bounds_sb4: Vec<(usize, usize, usize)> = (0..usize::from(hdr.tiling.rows))
            .map(|r| self.satir_siniri(r))
            .collect();
        let mut wave_bytes = wave_tiles_count
            .saturating_mul(
                core::mem::size_of::<TileWork>()
                    + core::mem::size_of::<crate::frame::butce::Kutu<TileWork>>()
                    + core::mem::size_of::<
                        crate::sync::Mutex<Option<crate::frame::butce::Kutu<TileWork>>>,
                    >()
                    + merge_tile_bytes
                    + 256,
            )
            .saturating_add(wave_r_count.saturating_mul(merge_row_bytes))
            .saturating_add((2 * core::mem::size_of::<ScopedMergeTask<'_>>()).max(
                6 * (core::mem::size_of::<MergeComponent>()
                    + core::mem::size_of::<crate::sync::Mutex<Option<MergeComponent>>>()),
            ))
            .saturating_add(512);
        if chunked_tiles {
            wave_bytes = wave_bytes.saturating_add(
                (wave_tiles_count + active_tile_workers)
                    .saturating_mul(core::mem::size_of::<crate::frame::butce::Kutu<TileWork>>()),
            );
        }
        for (tile_row, &(row_start, row_end_sb4, row_end)) in row_bounds_sb4
            .iter()
            .enumerate()
            .take(wave_r_end)
            .skip(wave_r_start)
        {
            for tile_col in 0..n_cols {
                let col_start_sb = usize::from(hdr.tiling.col_start_sb[tile_col]);
                let col_end_sb =
                    usize::from(hdr.tiling.col_start_sb[tile_col + 1]).min(max_sb_cols);
                let col_start = col_start_sb << sb_shift;
                let col_end_sb4 = col_end_sb << sb_shift;
                let col_end = col_end_sb4.min(dec.bw);
                let idx = tile_row * n_cols + tile_col;
                wave_bytes = wave_bytes.saturating_add(tile_len(idx));
                let pad = if allow_intrabc { 8 } else { 0 };
                let x0_y = (col_start * 4).saturating_sub(pad);
                let y0_y = (row_start * 4).saturating_sub(pad);
                let tile_w_luma = ((col_end_sb4 * 4).saturating_sub(x0_y).max(128) + 127) & !127;
                let tile_h_luma = ((row_end_sb4 * 4).saturating_sub(y0_y).max(128) + 127) & !127;
                let y_stride = crate::frame::kume_dolgulu_adim(tile_w_luma * bpp, 64)?;
                let uv_stride = if has_chroma {
                    crate::frame::kume_dolgulu_adim((tile_w_luma >> ss_hor) * bpp, 64)?
                } else {
                    0
                };
                let kuyruk = crate::dsp::mc::MC_KUYRUK;
                let y_len = y_stride * (tile_h_luma + 1) + kuyruk;
                let uv_len = if has_chroma {
                    uv_stride * ((tile_h_luma >> ss_ver) + 1) + kuyruk
                } else {
                    0
                };
                wave_bytes = wave_bytes.saturating_add(y_len + 2 * uv_len);
                if has_lf {
                    let x_base = col_start.min(w4) & !1;
                    let y_base = row_start.min(h4) & !1;
                    let stride_y = col_end_sb4.min(w4).saturating_sub(x_base).max(32);
                    let rows_y =
                        ((row_end_sb4.min(h4).saturating_sub(y_base).max(32) + 31) & !31).max(32);
                    let stride_uv = (stride_y + ss_hor) >> ss_hor;
                    let rows_uv = ((rows_y + ss_ver) >> ss_ver).max(16);
                    let lf_bytes = stride_y
                        .checked_mul(rows_y)
                        .and_then(|v| v.checked_mul(6))
                        .and_then(|v| {
                            stride_uv
                                .checked_mul(rows_uv)
                                .and_then(|u| u.checked_mul(2))
                                .and_then(|u| v.checked_add(u))
                        })
                        .and_then(|v| v.checked_add(rows_y))
                        .and_then(|v| v.checked_add(rows_uv))
                        .and_then(|v| sb128w.checked_mul(64).and_then(|s| v.checked_add(s)))
                        .ok_or(Error::SizeOverflow {
                            stage: SizeStage::TotalAllocation,
                            lhs: stride_y,
                            rhs: rows_y,
                        })?;
                    wave_bytes = wave_bytes.saturating_add(lf_bytes);
                }
                let nx0 = col_start >> 1;
                let ny0 = row_start >> 1;
                let nx1 = (col_end_sb4 + 1) >> 1;
                let ny1 = (row_end_sb4 + 1) >> 1;
                let noskip_len = nx1.saturating_sub(nx0).max(1) * ny1.saturating_sub(ny0).max(1);
                let sx0 = col_start >> 4;
                let sy0 = row_start >> 4;
                let sx1 = (col_end_sb4 + 15) >> 4;
                let sy1 = (row_end_sb4 + 15) >> 4;
                let idx64_len = sx1.saturating_sub(sx0).max(1) * sy1.saturating_sub(sy0).max(1);
                let sr_mul = if hdr.width[0] != hdr.width[1] { 2 } else { 1 };
                let lr_ux_cols = sx1.saturating_sub(sx0).max(1).saturating_mul(sr_mul);
                let lr_units_len = lr_ux_cols.saturating_mul(sy1.saturating_sub(sy0).max(1));
                wave_bytes =
                    wave_bytes.saturating_add(noskip_len + idx64_len * core::mem::size_of::<i32>());
                if has_lr {
                    let lr_ops_cap = lr_units_len.saturating_mul(3).saturating_add(3);
                    wave_bytes = wave_bytes.saturating_add(
                        lr_ops_cap
                            .saturating_mul(core::mem::size_of::<crate::decode::lr::LrTileOp>()),
                    );
                }
                if need_segmap {
                    let tile_seg_w = col_end_sb4.saturating_sub(col_start).max(32);
                    let tile_seg_h = row_end_sb4.saturating_sub(row_start).max(32);
                    wave_bytes = wave_bytes.saturating_add(tile_seg_w * tile_seg_h);
                }
                if need_refmvs {
                    let rx0 = col_start.min(self.iw4);
                    let ry0 = row_start.min(self.ih4);
                    let rx1 = col_end.min(self.iw4);
                    let ry1 = row_end.min(self.ih4);
                    let rs = rx1.saturating_sub(rx0).max(32);
                    let rrows = ry1.saturating_sub(ry0).max(32);
                    wave_bytes = wave_bytes.saturating_add(
                        rs * rrows * core::mem::size_of::<crate::decode::refmvs::RefBlock>(),
                    );
                }
            }
        }
        Ok(wave_bytes)
    }
}

/// Kare başı rezervasyon `U` için görev grafiğinin ikinci tmvs ızgarası (bayt): SB satırı başına
/// tmvs yayını ([`gorev_karesi::m4e_tmvs_satir`]) bağımlı kareye giden paylaşılan ızgarayı çalışma
/// ızgarasından ayrı tahsis eder (`decode_frame`: `tmvs_len` öğe). Tahsisle aynı formül; yalnız görev
/// grafiği açıkken ve temporal MV kaydeden (yenileyen inter) karelerde sıfırdan farklıdır.
#[cfg(all(feature = "std", not(target_arch = "wasm32")))]
pub(crate) fn kare_tmvs_ikinci_kopya_bayti(hdr: &FrameHeader) -> usize {
    let is_inter = matches!(hdr.frame_type, FrameType::Inter | FrameType::Switch);
    if !(gorev_karesi::m4e_acik() && gorev_karesi::m4e_tmvs_satir())
        || !is_inter
        || hdr.refresh_frame_flags == 0
    {
        return 0;
    }
    let bh = ((hdr.height as usize + 7) >> 3) << 1;
    let stride = ((hdr.width[0] as usize + 127) & !127) >> 3;
    stride
        .saturating_mul((bh >> 1).max(1))
        .saturating_mul(core::mem::size_of::<TemporalBlock>())
}

/// Kare başı rezervasyon `U` için iki geçişli karo bantlarının üst sınırı (bayt): kare iki geçişli
/// çözülecekse ([`decode_frame`]'deki seçim kuralının başlık ve yapılandırmaya bağlı üst kümesi;
/// `erken`: kare erken yayın iskeleti taşır) kare geometrisinden içerikten bağımsız en kötü durum,
/// değilse `0`. Tahsisle aynı işlev: [`iki_gecis::bant_ust_siniri`].
#[cfg(all(feature = "std", not(target_arch = "wasm32")))]
pub(crate) fn kare_bant_ust_siniri(
    hdr: &FrameHeader,
    chroma: ChromaFormat,
    sb128: bool,
    n_threads: usize,
    erken: bool,
) -> usize {
    let n_tiles = usize::from(hdr.tiling.rows) * usize::from(hdr.tiling.cols);
    let uygun = match iki_gecis::kip() {
        iki_gecis::Kip::Kapali => false,
        iki_gecis::Kip::Zorla => true,
        iki_gecis::Kip::Otomatik => {
            n_threads > 1
                && n_tiles > 1
                && erken
                && n_tiles <= 16
                && n_tiles <= n_threads
                && (hdr.width[0] as usize).saturating_mul(hdr.height as usize) >= 16_000_000
        }
    };
    if uygun {
        iki_gecis::bant_ust_siniri(hdr, chroma, sb128)
    } else {
        0
    }
}

/// Kareler arası hatta görev grafiği bu kareyi çözecek mi (gönderimde `U` için; `decode_frame` ile
/// aynı koşul işlevi `gorev_karesi::m4e_graf_kosulu`; iz/probe kapalıyken).
#[cfg(all(feature = "std", not(target_arch = "wasm32")))]
pub(crate) fn graf_kosulu(
    hdr: &FrameHeader,
    sb128: bool,
    n_threads: usize,
    paralel: bool,
    erken_var: bool,
) -> bool {
    gorev_karesi::m4e_graf_kosulu(hdr, sb128, n_threads, paralel, erken_var, false)
}

/// Görev grafiği kare başı rezervasyonu üst sınırı (başlıktan; bkz. `gorev_karesi::graf_ust_siniri`).
#[cfg(all(feature = "std", not(target_arch = "wasm32")))]
pub(crate) fn graf_ust_siniri(
    hdr: &FrameHeader,
    chroma: ChromaFormat,
    bd: BitDepth,
    sb128: bool,
    n_threads: usize,
) -> Result<usize> {
    gorev_karesi::graf_ust_siniri(hdr, chroma, bd, sb128, n_threads)
}

/// Çok karolu karenin (`decode_tiles_parallel`) en büyük karo dalgası geçici tampon baytı:
/// kare rezervasyonu (`U`) terimi. Tahsisle aynı işlevleri (`DalgaGirdi`) kullanır; ham karo
/// verisi kopyaları (`grup_bayti`) çağıranda ayrıca sayılır.
pub(crate) fn karo_dalgasi_ust_siniri(
    hdr: &FrameHeader,
    chroma: ChromaFormat,
    bd: BitDepth,
    sb128: bool,
    n_threads: usize,
) -> Result<usize> {
    let n_rows = usize::from(hdr.tiling.rows);
    let n_cols = usize::from(hdr.tiling.cols);
    if n_threads <= 1 || n_rows * n_cols <= 1 {
        return Ok(0);
    }
    let width = hdr.width[0] as usize;
    let height = hdr.height as usize;
    let (ss_hor, ss_ver) = chroma.chroma_shift();
    let bw = ((width + 7) >> 3) << 1;
    let bh = ((height + 7) >> 3) << 1;
    let sb_shift = 4 + u32::from(sb128);
    let lens = PicBuf::plane_byte_lens(width, height, chroma, bd)?;
    let keyframe = matches!(hdr.frame_type, FrameType::Key | FrameType::Intra);
    let g = DalgaGirdi {
        hdr,
        n_threads,
        n_tiles: n_rows * n_cols,
        bd,
        chroma_var: !matches!(chroma, ChromaFormat::Monochrome),
        ss_hor: ss_hor as usize,
        ss_ver: ss_ver as usize,
        w4: (width + 3) >> 2,
        h4: (height + 3) >> 2,
        bh,
        bw,
        sb_shift,
        sb_step: 1usize << sb_shift,
        sb128w: (bw + 31) >> 5,
        pic_bayt: lens[0].saturating_add(lens[1]).saturating_add(lens[2]),
        y_len: lens[0],
        has_lf: hdr.loopfilter.level_y[0] != 0 || hdr.loopfilter.level_y[1] != 0,
        has_lr: hdr
            .restoration
            .kind
            .iter()
            .any(|k| *k != crate::bitstream::frame_header::RestorationType::None),
        save_tmvs: true,
        need_segmap: hdr.segmentation.enabled && hdr.segmentation.update_map,
        need_refmvs: !keyframe || hdr.allow_intrabc,
        iw4: bw,
        ih4: bh,
    };
    let (worker_cap, wave_rows) = g.plan();
    let aktif = g.aktif_isci(worker_cap, wave_rows);
    let mut en_buyuk = 0usize;
    let mut bas = 0usize;
    while bas < n_rows {
        let son = (bas + wave_rows).min(n_rows);
        en_buyuk = en_buyuk.max(g.dalga_bayti(bas, son, worker_cap, aktif, &|_| 0)?);
        bas = son;
    }
    Ok(en_buyuk)
}

/// Karedeki tüm `(tile_row, tile_col)` karolarını kalıcı `WorkerPool` üzerinde
/// paralel çözer ve sonuçları deterministik `(tile_row, tile_col)` sırasıyla
/// `dec`, `tile_cdfs` ve `tmvs` içine birleştirir (`ADR-0004` §3.1, `F8b-2`).
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn decode_tiles_parallel(
    dec: &mut Dec<'_>,
    hdr: &FrameHeader,
    tiles: &[&[u8]],
    cdf_in: &CdfContext,
    tile_cdfs: &mut Vec<CdfContext>,
    tmvs: &mut Vec<TemporalBlock>,
    tmvs_stride: usize,
    butce: &Butce,
    pool: &crate::thread::WorkerPool,
    cancel: Option<Arc<core::sync::atomic::AtomicBool>>,
    erken_rf: Option<Arc<RefFrame>>,
    iki_gecis: bool,
    #[cfg_attr(
        not(all(feature = "std", not(target_arch = "wasm32"))),
        allow(unused_variables, unused_mut)
    )]
    mut p1_yayin: Option<&mut P1Yayin<'_>>,
    #[cfg_attr(
        not(all(feature = "std", not(target_arch = "wasm32"))),
        allow(unused_variables, unused_mut)
    )]
    mut akis: Option<&mut AkisAlani<'_>>,
) -> Result<()> {
    use crate::sync::Mutex;
    let cdf_yayinlandi = Arc::new(core::sync::atomic::AtomicBool::new(false));
    let cdf_in_arc = Arc::new(cdf_in.clone());

    let upd_tile = usize::from(hdr.tiling.update)
        .min((usize::from(hdr.tiling.rows) * usize::from(hdr.tiling.cols)).saturating_sub(1));

    struct WaveButceGuard<'a> {
        butce: &'a Butce,
        bytes: usize,
    }

    impl Drop for WaveButceGuard<'_> {
        fn drop(&mut self) {
            if self.bytes > 0 {
                self.butce.birak(self.bytes);
            }
        }
    }

    /// Bir karo fazını (geçiş 1, geçiş 2 ya da klasik tek faz) havuzda çalıştırır.
    fn faz_calistir<F>(
        pool: &crate::thread::WorkerPool,
        works: &mut Vec<crate::frame::butce::Kutu<TileWork>>,
        chunked: bool,
        active_workers: usize,
        f: F,
    ) -> Result<()>
    where
        F: Fn(usize, usize, &mut crate::frame::butce::Kutu<TileWork>) -> Result<()>
            + Send
            + Sync
            + Clone
            + 'static,
    {
        if chunked {
            let mut pending_works = core::mem::take(works);
            works
                .try_reserve_exact(pending_works.len())
                .map_err(|_| Error::AllocationFailed {
                    requested: pending_works.len()
                        * core::mem::size_of::<crate::frame::butce::Kutu<TileWork>>(),
                })?;
            let mut work_chunk = Vec::new();
            work_chunk
                .try_reserve_exact(active_workers)
                .map_err(|_| Error::AllocationFailed {
                    requested: active_workers
                        * core::mem::size_of::<crate::frame::butce::Kutu<TileWork>>(),
                })?;
            while !pending_works.is_empty() {
                let take_n = active_workers.min(pending_works.len());
                work_chunk.extend(pending_works.drain(..take_n));
                pool.execute_tasks(&mut work_chunk, f.clone())?;
                works.append(&mut work_chunk);
            }
            Ok(())
        } else {
            // Havuz işçi sayısını zaten sınırlar. Bir fazın bütün karolarını dağıtarak erken biten
            // işçilerin sıradaki karoya geçmesini sağla.
            pool.execute_tasks(works, f)
        }
    }

    /// Karo yerel LR durumunu, LR sayaçlarını ve araç sayaçlarını kareye ekler.
    fn karo_durumlarini_birlestir(
        dec: &mut Dec<'_>,
        works: &mut [crate::frame::butce::Kutu<TileWork>],
    ) {
        for w in works.iter_mut() {
            if let (Some(dst_lr), Some(src_lr)) = (dec.lr.as_mut(), w.lr.take()) {
                dst_lr.merge_tile_from(&src_lr);
            }
            dec.lr_counts.units += w.lr_counts.units;
            dec.lr_counts.switchable_units += w.lr_counts.switchable_units;
            dec.lr_counts.none_units += w.lr_counts.none_units;
            dec.lr_counts.wiener_units += w.lr_counts.wiener_units;
            dec.lr_counts.sgr_units += w.lr_counts.sgr_units;
            dec.tools.merge_from(&w.tools);
        }
    }

    let n_rows = usize::from(hdr.tiling.rows);
    let n_cols = usize::from(hdr.tiling.cols);
    let keyframe = matches!(hdr.frame_type, FrameType::Key | FrameType::Intra);
    let allow_intrabc = hdr.allow_intrabc;
    let need_refmvs = !keyframe || allow_intrabc;
    let pixels = dec.pic.width.saturating_mul(dec.pic.height);
    let reuse_mv_grids = !butce.has_limit()
        && !keyframe
        && n_rows == 2
        && n_cols == 2
        && (7680 * 4320..=8192 * 4320).contains(&pixels);
    let reuse_tile_px = !butce.has_limit() && pixels >= 1920 * 1080;
    let save_tmvs = !tmvs.is_empty();
    let need_segmap = hdr.segmentation.enabled && hdr.segmentation.update_map;
    let max_sb_rows = (dec.bh + dec.sb_step - 1) >> dec.sb_shift;
    let max_sb_cols = (dec.bw + dec.sb_step - 1) >> dec.sb_shift;
    let scratch_per_worker =
        Scratch::tile_byte_len(dec.bd).saturating_add(Blocks::tile_byte_len(dec.sb128w));
    // Geçici tamponlar kareye göre küçükse havuzun tamamını kullan. Sınır
    // geometriden türetilir, böylece ölçülen allocation_peak bir sonraki
    // çözümde allocation_limit olarak doğrudan kullanılabilir.
    let dalga = DalgaGirdi {
        hdr,
        n_threads: pool.n_threads(),
        n_tiles: tiles.len(),
        bd: dec.bd,
        chroma_var: dec.has_chroma,
        ss_hor: dec.ss_hor,
        ss_ver: dec.ss_ver,
        w4: dec.w4,
        h4: dec.h4,
        bh: dec.bh,
        bw: dec.bw,
        sb_shift: dec.sb_shift,
        sb_step: dec.sb_step,
        sb128w: dec.sb128w,
        pic_bayt: dec.pic.bayt(),
        y_len: dec.pic.data[0].len(),
        has_lf: dec.lf.is_some(),
        has_lr: dec.lr.is_some(),
        save_tmvs,
        need_segmap,
        need_refmvs,
        iw4: dec.refmvs.iw4,
        ih4: dec.refmvs.ih4,
    };
    let (worker_cap, wave_rows) = dalga.plan();
    #[cfg(all(feature = "std", not(target_arch = "wasm32")))]
    let monotonic_rows = dalga.monoton();

    let row_bound_at = |tile_row: usize| -> (usize, usize, usize) {
        let row_start_sb = usize::from(hdr.tiling.row_start_sb[tile_row]);
        let row_end_sb = usize::from(hdr.tiling.row_start_sb[tile_row + 1]).min(max_sb_rows);
        let row_start = row_start_sb << dec.sb_shift;
        let row_end_sb4 = row_end_sb << dec.sb_shift;
        let row_end = row_end_sb4.min(dec.bh);
        (row_start, row_end_sb4, row_end)
    };

    // Çok-satırlı karelerde (`n_rows >= 2`) karoları `tile_row` dalgaları hâlinde
    // çözüp anında birleştir (`5.C.1`): geçici karo tamponlarının tamamını aynı
    // anda tutmak yerine dalga başına sınırlı sayıda karo tutarak tepe bellek/RSS
    // tüketimini belirgin biçimde düşürür.
    // Ayrık iki geçiş (M4c2): tek dalgalı (tüm karo satırları) iki geçişli kare; geçiş 1 görevleri
    // önce biter, tmvs/segmap/CDF bu noktada yayınlanır, geçiş 2 referanslar tamamlanınca koşar.
    #[cfg(all(feature = "std", not(target_arch = "wasm32")))]
    let ayrik = iki_gecis
        && monotonic_rows
        && wave_rows == n_rows
        && pool.n_threads() > 1
        && match iki_gecis::ayrik_kip() {
            0 => false,
            1 => true,
            _ => iki_gecis::ayrik_otomatik_uygun(
                tiles.iter().map(|t| t.len()).sum(),
                dec.pic.width.saturating_mul(dec.pic.height),
            ),
        };
    #[cfg(not(all(feature = "std", not(target_arch = "wasm32"))))]
    let ayrik = false;
    if ayrik {
        iki_gecis::AYRIK_KARE.fetch_add(1, core::sync::atomic::Ordering::Relaxed);
    } else if !keyframe {
        // Ayrık olmayan karede karo görevleri MC/tmvs okurken havuz işçisini bekleyerek tutar;
        // yalnız tamamlanınca yayınlanan (çok karolu) referanslar tamamlanmadan karo görevi
        // kuyruğa girmez (M4-R2: t25 +%36..45 duvar; bekleyen işçiler referansın kendi
        // karo/süzgeç görevlerini aç bırakıyordu).
        if (n_rows * n_cols).saturating_mul(2) > pool.n_threads() {
            yalniz_done_referanslari_bekle(dec.refs, hdr, pool, cancel.as_deref())?;
        }
    }

    // Faz 1 işçileri görev bağlamını (`Scratch`) ve karo blok bağlamlarını (`Blocks`) dalgalar
    // arasında yeniden kullanır.
    let active_tile_workers = dalga.aktif_isci(worker_cap, wave_rows);
    let shared_meta_bytes = n_rows
        .saturating_mul(core::mem::size_of::<(usize, usize, usize)>())
        .saturating_add(core::mem::size_of::<SequenceHeader>())
        .saturating_add(core::mem::size_of::<FrameHeader>())
        .saturating_add(core::mem::size_of::<DspDispatch>())
        .saturating_add(core::mem::size_of::<[Option<Arc<RefFrame>>; 8]>())
        .saturating_add(core::mem::size_of::<PicBuf>())
        .saturating_add(core::mem::size_of::<
            Option<crate::decode::loopfilter::LfFrame>,
        >())
        .saturating_add(core::mem::size_of::<crate::decode::cdef::CdefState>())
        .saturating_add(core::mem::size_of::<Option<crate::decode::lr::LrState>>())
        .saturating_add(core::mem::size_of::<RefMvs>())
        .saturating_add(
            active_tile_workers.saturating_mul(core::mem::size_of::<(Scratch, Blocks)>()),
        )
        .saturating_add(core::mem::size_of::<Mutex<Vec<(Scratch, Blocks)>>>())
        .saturating_add(10 * 64);
    let scratch_pool_bytes = active_tile_workers
        .saturating_mul(scratch_per_worker)
        .saturating_add(shared_meta_bytes);
    butce.ayir(scratch_pool_bytes)?;
    let _scratch_pool_guard = WaveButceGuard {
        butce,
        bytes: scratch_pool_bytes,
    };

    let mut row_bounds_sb4: Vec<(usize, usize, usize)> = Vec::new();
    row_bounds_sb4
        .try_reserve_exact(n_rows)
        .map_err(|_| Error::AllocationFailed {
            requested: n_rows * core::mem::size_of::<(usize, usize, usize)>(),
        })?;
    for tile_row in 0..n_rows {
        row_bounds_sb4.push(row_bound_at(tile_row));
    }

    // Kare bağlamı (K4 adım 2 §7.1): karo görevleri arasında tek `Arc` ile paylaşılır.
    let kare_ortak = Arc::new(baglam::KareOrtak {
        seq: dec.seq.clone(),
        hdr: dec.hdr.clone(),
        dsp: *dec.dsp,
        refs: dec.refs.clone(),
        prev_segmap: dec.prev_segmap.as_ref().map(Arc::clone),
        cancel: cancel.clone(),
        sabit: dec.kare_sabit(),
    });
    let pic_meta = Arc::new(PicBuf {
        data: [Vec::new(), Vec::new(), Vec::new()],
        ..dec.pic
    });
    let lf_meta = Arc::new(
        dec.lf
            .as_ref()
            .map(crate::decode::loopfilter::LfFrame::meta_template),
    );
    let cdef_meta = Arc::new(crate::decode::cdef::CdefState {
        noskip: Vec::new(),
        noskip_stride: dec.cdef_state.noskip_stride,
        noskip_h: dec.cdef_state.noskip_h,
        noskip_x_base: 0,
        noskip_y_base: 0,
        idx64: Vec::new(),
        sb64w: dec.cdef_state.sb64w,
        sb64_x_base: 0,
        sb64_y_base: 0,
    });
    let lr_meta = Arc::new(
        dec.lr
            .as_ref()
            .map(crate::decode::lr::LrState::fork_for_tile),
    );
    let refmvs_meta = Arc::new(dec.refmvs.fork_for_tile(
        TileBounds::default(),
        false,
        Vec::new(),
    )?);
    let bd = dec.bd;
    // Yalnız SB satırı akışı (`std`, wasm dışı) kullanır.
    #[cfg(all(feature = "std", not(target_arch = "wasm32")))]
    let chroma = dec.chroma;
    #[cfg(all(feature = "std", not(target_arch = "wasm32")))]
    let ss_ver = dec.ss_ver;
    let has_chroma = dec.has_chroma;
    #[cfg(all(feature = "std", not(target_arch = "wasm32")))]
    let sb128 = dec.sb128;
    let sb128w = dec.sb128w;
    let mut initial_scratch_vec: Vec<(Scratch, Blocks)> = Vec::new();
    initial_scratch_vec
        .try_reserve_exact(active_tile_workers)
        .map_err(|_| Error::AllocationFailed {
            requested: active_tile_workers * core::mem::size_of::<(Scratch, Blocks)>(),
        })?;
    let tile_scratch_pool: Arc<Mutex<Vec<(Scratch, Blocks)>>> =
        Arc::new(Mutex::new(initial_scratch_vec));

    let has_lr = dec.lr.is_some();
    let mut wave_r_start = 0usize;
    while wave_r_start < n_rows {
        let wave_r_end = (wave_r_start + wave_rows).min(n_rows);
        let wave_r_count = wave_r_end - wave_r_start;
        let wave_tiles_count = wave_r_count * n_cols;
        let chunked_tiles = worker_cap < pool.n_threads() && wave_tiles_count > active_tile_workers;
        let wave_bytes = dalga.dalga_bayti(
            wave_r_start,
            wave_r_end,
            worker_cap,
            active_tile_workers,
            &|i| tiles[i].len(),
        )?;
        butce.ayir(wave_bytes)?;
        let _wave_guard = WaveButceGuard {
            butce,
            bytes: wave_bytes,
        };
        let mut works: Vec<crate::frame::butce::Kutu<TileWork>> = Vec::new();
        works
            .try_reserve_exact(wave_tiles_count)
            .map_err(|_| Error::AllocationFailed {
                requested: wave_tiles_count
                    * core::mem::size_of::<crate::frame::butce::Kutu<TileWork>>(),
            })?;
        for (tile_row, &(row_start, row_end_sb4, row_end)) in row_bounds_sb4
            .iter()
            .enumerate()
            .take(wave_r_end)
            .skip(wave_r_start)
        {
            for tile_col in 0..n_cols {
                let col_start_sb = usize::from(hdr.tiling.col_start_sb[tile_col]);
                let col_end_sb =
                    usize::from(hdr.tiling.col_start_sb[tile_col + 1]).min(max_sb_cols);
                let col_start = col_start_sb << dec.sb_shift;
                let col_end_sb4 = col_end_sb << dec.sb_shift;
                let col_end = col_end_sb4.min(dec.bw);
                let idx = tile_row * n_cols + tile_col;
                let tile_segmap_stride = col_end_sb4.saturating_sub(col_start).max(32);
                let sx0 = col_start >> 4;
                let sy0 = row_start >> 4;
                let sx1 = (col_end_sb4 + 15) >> 4;
                let sy1 = (row_end_sb4 + 15) >> 4;
                let sr_mul = if hdr.width[0] != hdr.width[1] { 2 } else { 1 };
                let lr_ux_cols = sx1.saturating_sub(sx0).max(1).saturating_mul(sr_mul);
                let lr_units_len = lr_ux_cols.saturating_mul(sy1.saturating_sub(sy0).max(1));
                let lr_ops_cap = if has_lr {
                    lr_units_len.saturating_mul(3).saturating_add(3)
                } else {
                    0
                };
                works.push(crate::frame::butce::kutu(TileWork {
                    tile_row,
                    tile_col,
                    row_start,
                    row_end_sb4,
                    row_end,
                    col_start,
                    col_end_sb4,
                    col_end,
                    tile_segmap_stride,
                    lr_ops_cap,
                    data: crate::frame::butce::kopya_vec(tiles[idx])?,
                    cdf: cdf_in.clone(),
                    pic_data: [Vec::new(), Vec::new(), Vec::new()],
                    pic_stride: [0; 3],
                    pic_x_base: [0; 3],
                    pic_y_base: [0; 3],
                    lf: None,
                    cdef_state: None,
                    lr: None,
                    lr_counts: crate::decode::lr::LrSyntaxCounts::default(),
                    segmap: Vec::new(),
                    refmvs: None,
                    tools: ToolCounts::default(),
                    p1: None,
                })?);
            }
        }

        let ortak_w = Arc::clone(&kare_ortak);
        let pic_meta_w = Arc::clone(&pic_meta);
        let lf_meta_w = Arc::clone(&lf_meta);
        let cdef_meta_w = Arc::clone(&cdef_meta);
        let lr_meta_w = Arc::clone(&lr_meta);
        let refmvs_meta_w = Arc::clone(&refmvs_meta);
        let tile_scratch_pool_w = Arc::clone(&tile_scratch_pool);
        let mv_pool = reuse_mv_grids.then(|| pool.buf_pool_arc());
        let px_pool = reuse_tile_px.then(|| pool.buf_pool_arc());
        let zaman_gorev = crate::decode::zaman::gorev();
        let erken_rf_w = erken_rf.clone();
        let cdf_in_w = Arc::clone(&cdf_in_arc);
        let cdf_yayinlandi_w = Arc::clone(&cdf_yayinlandi);
        // Çok karolu satır akışı (M4b-2): geçiş 1 bitince kurulur; geçiş 2 görevleri SB satırı
        // parçalarını buraya bırakır.
        let akis_hucre: Arc<Mutex<AkisHucre>> = Arc::new(Mutex::new(None));
        let akis_hucre_w = Arc::clone(&akis_hucre);

        let decode_tile = move |_wid, _idx, w: &mut crate::frame::butce::Kutu<TileWork>| {
            let w: &mut TileWork = w;
            let kare = ortak_w.baglam();
            let hdr_w = kare.hdr;
            let (scratch, blocks) = match tile_scratch_pool_w.lock().pop() {
                Some((s, mut b)) => {
                    b.reset_for_tile(w.col_start >> 5, w.col_end_sb4.div_ceil(32), keyframe);
                    (s, b)
                }
                None => (
                    Scratch::fork_for_tile(bd)?,
                    Blocks::fork_for_tile(sb128w, keyframe)?,
                ),
            };
            let gorev = baglam::GorevBaglami { scratch };
            if let Some(c) = w.p1.take() {
                // --- Ayrık geçiş 2 (M4c2): referanslar tamamlandı; piksel tamponları burada tahsis edilir.
                let pic = pic_meta_w.fork_for_tile_havuzlu(
                    w.row_start,
                    w.row_end_sb4,
                    w.col_start,
                    w.col_end_sb4,
                    allow_intrabc,
                    px_pool.as_deref(),
                )?;
                let refmvs = w
                    .refmvs
                    .take()
                    .ok_or(Error::InvalidState("ayrık geçiş 2: refmvs yok"))?;
                let mc = baglam::McDurum::kur(&kare);
                let bos_cdef = crate::decode::cdef::CdefState {
                    noskip: Vec::new(),
                    noskip_stride: 1,
                    noskip_h: 1,
                    noskip_x_base: 0,
                    noskip_y_base: 0,
                    idx64: Vec::new(),
                    sb64w: 1,
                    sb64_x_base: 0,
                    sb64_y_base: 0,
                };
                let mut tdec = Dec::kur(
                    kare,
                    gorev,
                    baglam::KareHedefleri {
                        pic,
                        blocks,
                        lf: None,
                        cdef_state: bos_cdef,
                        lr: None,
                        lr_counts: crate::decode::lr::LrSyntaxCounts::default(),
                        segmap: Vec::new(),
                        segmap_stride: w.tile_segmap_stride,
                        segmap_x_base: w.col_start,
                        segmap_y_base: w.row_start,
                        refmvs,
                        tools: core::mem::take(&mut w.tools),
                    },
                    mc,
                );
                tdec.above_base = c.above_base;
                tdec.karo_sinir_koy(c.col_start, c.col_end, c.row_start, c.row_end);
                tdec.last_qidx = c.last_qidx;
                tdec.last_delta_lf = c.last_delta_lf;
                tdec.lflvl = c.lflvl;
                tdec.dq_koy(c.dq);
                tdec.cdef_idx = c.cdef_idx;
                tdec.pal = c.pal;
                tdec.tape = c.tape;
                crate::decode::zaman::gorev_ayarla(zaman_gorev);
                let akis_g = akis_hucre_w.lock().clone();
                #[cfg(all(feature = "std", not(target_arch = "wasm32")))]
                let res = {
                    let tile_col = w.tile_col;
                    match akis_g {
                        Some(yazar) => {
                            let mut k = |pic: &PicBuf, sby: usize| -> Result<()> {
                                let ks = |p: usize| crate::decode::progress::ParcaKaynak {
                                    data: &pic.data[p],
                                    stride: pic.stride[p],
                                    y_base: pic.y_base[p],
                                    x_base_bayt: pic.x_base[p] * pic.bpp,
                                };
                                yazar.yaz(sby, tile_col, [ks(0), ks(1), ks(2)]);
                                Ok(())
                            };
                            tdec.decode_tile_p2(w.tile_row, w.tile_col, &mut w.cdf, Some(&mut k))
                        }
                        None => tdec.decode_tile_p2(w.tile_row, w.tile_col, &mut w.cdf, None),
                    }
                };
                #[cfg(not(all(feature = "std", not(target_arch = "wasm32"))))]
                let res = {
                    let _ = &akis_g;
                    tdec.decode_tile_p2(w.tile_row, w.tile_col, &mut w.cdf, None)
                };
                let (
                    gorev,
                    baglam::KareHedefleri {
                        pic,
                        blocks,
                        refmvs,
                        tools,
                        ..
                    },
                ) = tdec.ayir();
                if res.is_ok() {
                    tile_scratch_pool_w.lock().push((gorev.scratch, blocks));
                }
                let [py, pu, pv] = pic.data;
                w.pic_stride = pic.stride;
                w.pic_x_base = pic.x_base;
                w.pic_y_base = pic.y_base;
                w.pic_data[0] = py;
                if has_chroma {
                    w.pic_data[1] = pu;
                    w.pic_data[2] = pv;
                }
                w.refmvs = Some(refmvs);
                w.tools = tools;
                return res;
            }
            // Ayrık kipte geçiş 1 piksele dokunmaz: yalnız geometri (tamponlar geçiş 2'de).
            let pic = if ayrik {
                pic_meta_w.fork_for_tile_geometri(
                    w.row_start,
                    w.row_end_sb4,
                    w.col_start,
                    w.col_end_sb4,
                    allow_intrabc,
                )?
            } else {
                pic_meta_w.fork_for_tile_havuzlu(
                    w.row_start,
                    w.row_end_sb4,
                    w.col_start,
                    w.col_end_sb4,
                    allow_intrabc,
                    px_pool.as_deref(),
                )?
            };
            let lf = lf_meta_w
                .as_ref()
                .as_ref()
                .map(|lf| lf.fork_for_tile(w.row_start, w.row_end_sb4, w.col_start, w.col_end_sb4))
                .transpose()?;
            let cdef_state = cdef_meta_w.fork_for_tile(
                w.row_start,
                w.row_end_sb4,
                w.col_start,
                w.col_end_sb4,
            )?;
            let lr = lr_meta_w
                .as_ref()
                .as_ref()
                .map(|lr| lr.fork_for_tile_with_cap(w.lr_ops_cap))
                .transpose()?;
            let segmap = if need_segmap {
                let tile_seg_h = w.row_end_sb4.saturating_sub(w.row_start).max(32);
                crate::frame::butce::dolu_vec(w.tile_segmap_stride * tile_seg_h, 0u8)?
            } else {
                Vec::new()
            };
            let old_grid = mv_pool
                .as_ref()
                .map_or_else(Vec::new, |p| p.take_tile_mv_grid());
            let refmvs = refmvs_meta_w.fork_for_tile(
                TileBounds {
                    row_start: w.row_start,
                    row_end: w.row_end,
                    col_start: w.col_start,
                    col_end: w.col_end,
                },
                need_refmvs,
                old_grid,
            )?;
            let mc = baglam::McDurum::kur(&kare);
            let mut tdec = Dec::kur(
                kare,
                gorev,
                baglam::KareHedefleri {
                    pic,
                    blocks,
                    lf,
                    cdef_state,
                    lr,
                    lr_counts: w.lr_counts,
                    segmap,
                    segmap_stride: w.tile_segmap_stride,
                    segmap_x_base: w.col_start,
                    segmap_y_base: w.row_start,
                    refmvs,
                    tools: ToolCounts::default(),
                },
                mc,
            );
            let res = if ayrik {
                crate::decode::zaman::gorev_ayarla(zaman_gorev);
                let tile_idx = w.tile_row * n_cols + w.tile_col;
                let mut kanca = |cdf: &CdfContext| -> Result<()> {
                    if tile_idx == upd_tile
                        && let Some(rf) = erken_rf_w.as_ref()
                        && !cdf_yayinlandi_w.swap(true, core::sync::atomic::Ordering::AcqRel)
                    {
                        rf.cdf
                            .set(kare_sonu_cdf(hdr_w, &cdf_in_w, core::slice::from_ref(cdf))?);
                        crate::decode::zaman::olay("cdf_yayin", 0, 1);
                    }
                    Ok(())
                };
                tdec.decode_tile_p1(
                    w.tile_row,
                    w.tile_col,
                    &w.data,
                    &mut w.cdf,
                    Some(&mut kanca),
                )
            } else if iki_gecis {
                crate::decode::zaman::gorev_ayarla(zaman_gorev);
                // Güncelleme karosunun ayrıştırması bitince (geri çatımdan ÖNCE) kare sonu CDF'si
                // yayınlanır: bağımlı karenin CDF beklemesi geri çatım süresi kadar kısalır.
                let tile_idx = w.tile_row * n_cols + w.tile_col;
                let mut kanca = |cdf: &CdfContext| -> Result<()> {
                    if tile_idx == upd_tile
                        && let Some(rf) = erken_rf_w.as_ref()
                        && !cdf_yayinlandi_w.swap(true, core::sync::atomic::Ordering::AcqRel)
                    {
                        rf.cdf
                            .set(kare_sonu_cdf(hdr_w, &cdf_in_w, core::slice::from_ref(cdf))?);
                        crate::decode::zaman::olay("cdf_yayin", 0, 1);
                    }
                    Ok(())
                };
                tdec.decode_tile_iki_gecis(
                    w.tile_row,
                    w.tile_col,
                    &w.data,
                    &mut w.cdf,
                    Some(&mut kanca),
                )
            } else {
                tdec.decode_tile(w.tile_row, w.tile_col, &w.data, &mut w.cdf, None)
            };
            w.data = Vec::new();
            if ayrik && res.is_ok() {
                w.p1 = Some(P1Devir {
                    above_base: tdec.above_base,
                    col_start: tdec.col_start,
                    col_end: tdec.col_end,
                    row_start: tdec.row_start,
                    row_end: tdec.row_end,
                    last_qidx: tdec.last_qidx,
                    last_delta_lf: tdec.last_delta_lf,
                    lflvl: tdec.lflvl,
                    dq: tdec.dq,
                    cdef_idx: tdec.cdef_idx,
                    pal: tdec.pal,
                    tape: tdec.tape.take(),
                });
            }
            let (
                gorev,
                baglam::KareHedefleri {
                    pic,
                    blocks,
                    lf,
                    cdef_state,
                    lr,
                    lr_counts,
                    segmap,
                    refmvs,
                    tools,
                    ..
                },
            ) = tdec.ayir();
            if res.is_ok() {
                tile_scratch_pool_w.lock().push((gorev.scratch, blocks));
            }
            let [py, pu, pv] = pic.data;
            w.pic_stride = pic.stride;
            w.pic_x_base = pic.x_base;
            w.pic_y_base = pic.y_base;
            w.pic_data[0] = py;
            if has_chroma {
                w.pic_data[1] = pu;
                w.pic_data[2] = pv;
            }
            w.lf = lf;
            w.cdef_state = Some(cdef_state);
            w.lr = lr;
            w.lr_counts = lr_counts;
            w.segmap = segmap;
            if save_tmvs || ayrik {
                w.refmvs = Some(refmvs);
            } else if res.is_ok()
                && let Some(pool) = &mv_pool
            {
                pool.put_tile_mv_grid(refmvs.grid);
            }
            w.tools = tools;
            res
        };
        // Yalnız ayrık kipte kurulur ve geçiş 2'ye verilince bırakılır: kapanışın kopyası
        // yakaladığı paylaşılan kaynakları (referans kareler, havuzlar, meta) işlev sonuna dek
        // tutmasın (M4-R: ayrık dışı karelerde referans/tampon serbest bırakma gecikmesi,
        // itec_t16 +%5 duvar).
        #[cfg_attr(
            not(all(feature = "std", not(target_arch = "wasm32"))),
            allow(unused_variables, unused_mut)
        )]
        let mut decode_tile_p2 = ayrik.then(|| decode_tile.clone());
        faz_calistir(
            pool,
            &mut works,
            chunked_tiles,
            active_tile_workers,
            decode_tile,
        )?;

        for w in &mut works {
            if w.tile_row * usize::from(hdr.tiling.cols) + w.tile_col == upd_tile {
                tile_cdfs.push(w.cdf.clone());
            }
        }
        // Güncelleme karosu bitti: kare sonu CDF'si birleştirme ve süzgeçler beklenmeden yayınlanır.
        if let Some(rf) = erken_rf.as_ref()
            && !cdf_yayinlandi.load(core::sync::atomic::Ordering::Acquire)
            && (!tile_cdfs.is_empty() || !hdr.refresh_context)
        {
            rf.cdf.set(kare_sonu_cdf(hdr, cdf_in, tile_cdfs)?);
            cdf_yayinlandi.store(true, core::sync::atomic::Ordering::Release);
            crate::decode::zaman::olay("cdf_yayin", 0, 0);
        }
        if !ayrik {
            karo_durumlarini_birlestir(dec, &mut works);
        }

        // Faz 2 (`5.C.1`): bu dalganın karolarını `tile_row` şeritlerine `split_at_mut`
        // ile bölerek sıfır-kopya paralel birleştir ve hemen serbest bırak.
        #[cfg_attr(
            not(all(feature = "std", not(target_arch = "wasm32"))),
            allow(unused_mut)
        )]
        let mut merged_scoped = false;
        #[cfg(all(feature = "std", not(target_arch = "wasm32")))]
        if monotonic_rows {
            // Ayrık kipte (M4c2) iki parça: geçiş 1 çıktılarının birleştirmesi (+ tmvs/segmap yayını),
            // sonra geçiş 2 ve piksel birleştirmesi. Klasik kipte tek parça (ikisi birden).
            let parts: &[(bool, bool)] = if ayrik {
                &[(true, false), (false, true)]
            } else {
                &[(true, true)]
            };
            for &(p1_part, pic_part) in parts {
                // Çok karolu SB satırı akışı (M4b-2): geçiş 2 karo satırı satırı (karo sütunları paralel)
                // koşar; her SB satırı bitince parçalar süzgeç tüketicisine gider, tüketici süzgeçleri
                // koşturup kesinleşen satırları referansa yayınlar. Karo birleştirmesi ve bariyerli
                // süzgeçler yoktur.
                if ayrik
                    && pic_part
                    && let Some(a) = akis.as_deref_mut()
                    && a.pix.is_some()
                    && let Some(istek) =
                        boru_uygun(&*dec, hdr, pool, a.run_deblock, a.run_cdef, a.run_lr)
                    && let Some((pencere, parca_yazar)) = {
                        // Karo sütunu başına düzlem bayt aralıkları (ayrık, sıralı): parça yazıcısı
                        // karoların SB satırı piksellerini bu aralıklara doğrudan yazar.
                        let bpp = dec.pic.bpp;
                        let n_pl = if dec.pic.has_chroma { 3 } else { 1 };
                        let mut kolonlar = alloc::vec![[(0usize, 0usize); 3]; n_cols];
                        let mut kapsam = alloc::vec![false; n_cols];
                        for w in works.iter() {
                            let c = w.tile_col;
                            if c < n_cols && !kapsam[c] {
                                kapsam[c] = true;
                                for (p, k) in kolonlar[c].iter_mut().enumerate().take(n_pl) {
                                    let sh = if p == 0 { 0 } else { dec.pic.ss_hor };
                                    let x0 =
                                        (((w.col_start * 4) >> sh) * bpp).min(dec.pic.stride[p]);
                                    let x1 = ((((w.col_end_sb4 * 4) + sh) >> sh) * bpp)
                                        .min(dec.pic.stride[p]);
                                    *k = (x0, x1);
                                }
                            }
                        }
                        let geo_p = crate::decode::progress::ParcaGeo {
                            sb_px: 64usize << usize::from(sb128),
                            sbh: max_sb_rows,
                        };
                        match a.pix.take() {
                            Some(wr) if kapsam.iter().all(|&k| k) => {
                                match wr.parcali(geo_p, kolonlar) {
                                    Ok(x) => Some(x),
                                    Err(wr) => {
                                        a.pix = Some(wr);
                                        None
                                    }
                                }
                            }
                            other => {
                                a.pix = other;
                                None
                            }
                        }
                    }
                {
                    use crate::decode::cdef::{CdefAkis, CdefState};
                    use crate::decode::lr::{LrCdefBackup, LrKernels};
                    use crate::decode::sbpipe::{
                        Cikti, Geo, Golge, Hat, ParcaKapatBekcisi, Tuketici,
                    };
                    // LR sözdizimi geçiş 1'de okundu: karo LR durumlarını tüketici başlamadan birleştir.
                    for w in works.iter_mut() {
                        if let (Some(dst_lr), Some(src_lr)) = (dec.lr.as_mut(), w.lr.take()) {
                            dst_lr.merge_tile_from(&src_lr);
                        }
                    }
                    // Kopyasız akış: süzgeçler paylaşılan düzlemin yayınlanmamış kuyruğunda çalışır;
                    // gölge kare yoktur, `g_pic` yalnız geometridir.
                    let g_pic = dec.pic.geometri_bos();
                    let bos_cdef = || CdefState {
                        noskip: Vec::new(),
                        noskip_stride: 1,
                        noskip_h: 1,
                        noskip_x_base: 0,
                        noskip_y_base: 0,
                        idx64: Vec::new(),
                        sb64w: 1,
                        sb64_x_base: 0,
                        sb64_y_base: 0,
                    };
                    let g_lf = if istek.lf { dec.lf.take() } else { None };
                    let g_lr = if istek.lr { dec.lr.take() } else { None };
                    let g_cdef = if istek.cdef {
                        core::mem::replace(&mut dec.cdef_state, bos_cdef())
                    } else {
                        bos_cdef()
                    };
                    let lf_baslari = match g_lf.as_ref() {
                        Some(lf) => Some(lf.karo_satiri_baslari(hdr, butce)?),
                        None => None,
                    };
                    let cdef_akis = if istek.cdef {
                        CdefAkis::yeni(
                            &g_pic,
                            hdr,
                            chroma,
                            bd,
                            dec.bdsp.cdef(),
                            dec.bdsp.cdef_paketli8(),
                            dec.bdsp.cdef_paketli16(),
                            butce,
                        )?
                    } else {
                        None
                    };
                    let pre = match g_lr.as_ref() {
                        Some(lr) => {
                            let old_pre = a
                                .work_bufs
                                .lr_cdef_backup
                                .take()
                                .unwrap_or_else(|| [Vec::new(), Vec::new(), Vec::new()]);
                            Some(LrCdefBackup::ayir(
                                &g_pic,
                                lr.restore_planes,
                                old_pre,
                                butce,
                            )?)
                        }
                        None => None,
                    };
                    let sb_px = 64usize << usize::from(sb128);
                    let sbh_n = max_sb_rows;
                    let geo = Geo {
                        sb_px,
                        sbh: sbh_n,
                        ss_ver,
                        plane_len: [
                            dec.pic.data[0].len(),
                            dec.pic.data[1].len(),
                            dec.pic.data[2].len(),
                        ],
                        stride: g_pic.stride,
                        n_planes: if has_chroma { 3 } else { 1 },
                    };
                    let uv_lvl = hdr.loopfilter.level_u != 0 || hdr.loopfilter.level_v != 0;
                    let hat = Hat::yeni(Vec::new());
                    let tuketici = Tuketici {
                        hat: &hat,
                        golge: Golge {
                            pic: g_pic,
                            lf: g_lf,
                            cdef: g_cdef,
                            lr: g_lr,
                        },
                        geo,
                        hdr,
                        frame_no: dec.frame_no,
                        lf_dsp: dec.bdsp.lf(),
                        lf_baslari,
                        uv_lvl,
                        cdef: cdef_akis,
                        pre,
                        lr_kernels: LrKernels {
                            wiener: dec.bdsp.lr().wiener,
                            sgr: dec.bdsp.lr().sgr,
                        },
                        bd,
                        sb128,
                        butce,
                        grain: None,
                        yayin: None,
                        pool: Some(pool),
                    };
                    // Karo satırları sırayla (satır içinde karo sütunları paralel): kesinleşen satırlar
                    // yukarıdan aşağıya aksın.
                    let mut by_row: Vec<Vec<crate::frame::butce::Kutu<TileWork>>> = Vec::new();
                    by_row.resize_with(n_rows, Vec::new);
                    for w in core::mem::take(&mut works) {
                        let r = w.tile_row;
                        by_row[r].push(w);
                    }
                    *akis_hucre.lock() = Some(parca_yazar.clone());
                    crate::decode::zaman::olay("akis_basla", 0, 0);
                    let cikti_yuvasi: Mutex<Option<std::thread::Result<Cikti>>> = Mutex::new(None);
                    let p2_fn = decode_tile_p2
                        .take()
                        .ok_or(Error::InvalidState("ayrık geçiş 2 görevi yok"))?;
                    let cozum = pool.akis_calistir(
                        || {
                            crate::decode::zaman::gorev_ayarla(zaman_gorev);
                            let c = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                                tuketici.cok_karo_calis(pencere, &NEVER_IPTAL)
                            }));
                            *cikti_yuvasi.lock() = Some(c);
                        },
                        || {
                            let _kapat = ParcaKapatBekcisi(&parca_yazar);
                            for row in by_row.iter_mut() {
                                faz_calistir(
                                    pool,
                                    row,
                                    chunked_tiles,
                                    active_tile_workers,
                                    p2_fn.clone(),
                                )?;
                            }
                            Ok::<(), Error>(())
                        },
                    );
                    *akis_hucre.lock() = None;
                    for row in by_row {
                        works.extend(row);
                    }
                    let Some(cozum) = cozum else {
                        return Err(Error::InvalidState("SB satırı havuzu kurulamadı"));
                    };
                    cozum?;
                    let cikti = match cikti_yuvasi.into_inner() {
                        Some(Ok(c)) => c,
                        Some(Err(_)) => {
                            return Err(Error::InvalidState("paralel işçi görevi panikledi"));
                        }
                        None => {
                            return Err(Error::InvalidState("SB satırı tüketicisi çalışmadı"));
                        }
                    };
                    if let Some(e) = cikti.hata {
                        return Err(e);
                    }
                    let Cikti {
                        golge: g,
                        pre,
                        tools: t,
                        ..
                    } = cikti;
                    if istek.lf {
                        dec.lf = g.lf;
                    }
                    if istek.cdef {
                        dec.cdef_state = g.cdef;
                    }
                    if istek.lr {
                        dec.lr = g.lr;
                    }
                    suzgec_sayaclari_birlestir(&mut dec.tools, &t);
                    a.sonuc = Some(AkisSonuc {
                        lf: istek.lf,
                        cdef: istek.cdef,
                        lr: istek.lr,
                        pre,
                    });
                    crate::decode::sbpipe::akis_kare_say();
                    karo_durumlarini_birlestir(dec, &mut works);
                    for w in &mut works {
                        if let Some(r) = w.refmvs.take()
                            && reuse_mv_grids
                        {
                            pool.buf_pool().put_tile_mv_grid(r.grid);
                        }
                        if reuse_tile_px {
                            for v in &mut w.pic_data {
                                pool.buf_pool().put_tile_px(core::mem::take(v));
                            }
                        }
                    }
                    works.clear();
                    merged_scoped = true;
                    continue;
                }
                if ayrik && pic_part {
                    // Geçiş 2 tahmini referans piksellerini okur: referanslar tamamlanana dek (geçiş 1'den
                    // bağımsız ilerleyen önceki kareler sürerken) bu kare iş parçacığı bekler; geçiş 2
                    // görevleri hiçbir zaman referans satırı beklemez (işçi tutmaz).
                    if !keyframe && iki_gecis::p2_onbekle() {
                        let t0 = crate::decode::zaman::simdi();
                        for &ri in hdr.refidx.iter().take(7) {
                            if let Some(r) = kare_ortak
                                .refs
                                .get(usize::from(ri as u8))
                                .and_then(|r| r.as_deref())
                            {
                                // Beklerken parti görevlerine YARDIM EDİLMEZ: yardım eden kare
                                // iş parçacığı, bu karenin tamamlanmasını bekleyen daha genç bir
                                // karenin (klasik kip) karo görevini alıp kendi beklediği
                                // referansa kilitlenebilir (ölçümde kilitlenme görüldü).
                                r.pic
                                    .wait_plane_rows(
                                        0,
                                        usize::MAX,
                                        cancel.as_deref().unwrap_or(&NEVER_IPTAL),
                                    )
                                    .map_err(|_| {
                                        Error::Unsupported("referans çözülmedi: inter referans")
                                    })?;
                            }
                        }
                        crate::decode::zaman::bekleme("bekle_ref_p2", 0, 0, t0);
                    }
                    faz_calistir(
                        pool,
                        &mut works,
                        chunked_tiles,
                        active_tile_workers,
                        decode_tile_p2
                            .take()
                            .ok_or(Error::InvalidState("ayrık geçiş 2 görevi yok"))?,
                    )?;
                    karo_durumlarini_birlestir(dec, &mut works);
                    for w in &mut works {
                        if let Some(r) = w.refmvs.take()
                            && reuse_mv_grids
                        {
                            pool.buf_pool().put_tile_mv_grid(r.grid);
                        }
                    }
                }
                let guard = pool.acquire_scope_workers(pool.n_threads().saturating_sub(1));
                if guard.total_threads() > 1 || ayrik {
                    merged_scoped = true;

                    let alloc_row_buckets =
                        |count: usize, cols: usize| -> Result<Vec<Vec<PicTileSrc>>> {
                            let mut rows = Vec::new();
                            rows.try_reserve_exact(count)
                                .map_err(|_| Error::AllocationFailed {
                                    requested: count * core::mem::size_of::<Vec<PicTileSrc>>(),
                                })?;
                            for _ in 0..count {
                                let mut v = Vec::new();
                                v.try_reserve_exact(cols)
                                    .map_err(|_| Error::AllocationFailed {
                                        requested: cols * core::mem::size_of::<PicTileSrc>(),
                                    })?;
                                rows.push(v);
                            }
                            Ok(rows)
                        };
                    let mut plane_row_tiles: [Vec<Vec<PicTileSrc>>; 3] = [
                        alloc_row_buckets(wave_r_count, n_cols)?,
                        if dec.pic.has_chroma {
                            alloc_row_buckets(wave_r_count, n_cols)?
                        } else {
                            Vec::new()
                        },
                        if dec.pic.has_chroma {
                            alloc_row_buckets(wave_r_count, n_cols)?
                        } else {
                            Vec::new()
                        },
                    ];
                    let mut temporal_row_tiles: Vec<Vec<TemporalTileSrc>> = if save_tmvs {
                        let mut rows = Vec::new();
                        rows.try_reserve_exact(wave_r_count).map_err(|_| {
                            Error::AllocationFailed {
                                requested: wave_r_count
                                    * core::mem::size_of::<Vec<TemporalTileSrc>>(),
                            }
                        })?;
                        for _ in 0..wave_r_count {
                            let mut v = Vec::new();
                            v.try_reserve_exact(n_cols)
                                .map_err(|_| Error::AllocationFailed {
                                    requested: n_cols * core::mem::size_of::<TemporalTileSrc>(),
                                })?;
                            rows.push(v);
                        }
                        rows
                    } else {
                        Vec::new()
                    };
                    let mut lf_tiles: Vec<LfTileSrc> = Vec::new();
                    if dec.lf.is_some() {
                        lf_tiles.try_reserve_exact(works.len()).map_err(|_| {
                            Error::AllocationFailed {
                                requested: works.len() * core::mem::size_of::<LfTileSrc>(),
                            }
                        })?;
                    }
                    let mut seg_cdef_tiles: Vec<SegCdefTileSrc> = Vec::new();
                    seg_cdef_tiles.try_reserve_exact(works.len()).map_err(|_| {
                        Error::AllocationFailed {
                            requested: works.len() * core::mem::size_of::<SegCdefTileSrc>(),
                        }
                    })?;

                    for (wi, w) in works.iter_mut().enumerate() {
                        let local_r = w.tile_row - wave_r_start;
                        if pic_part {
                            let [py, pu, pv] = core::mem::take(&mut w.pic_data);
                            plane_row_tiles[0][local_r].push(PicTileSrc {
                                data: py,
                                src_stride: w.pic_stride[0],
                                x_base: w.pic_x_base[0],
                                y_base: w.pic_y_base[0],
                                row_start: w.row_start,
                                row_end_sb4: w.row_end_sb4,
                                col_start: w.col_start,
                                col_end_sb4: w.col_end_sb4,
                            });
                            if dec.pic.has_chroma {
                                plane_row_tiles[1][local_r].push(PicTileSrc {
                                    data: pu,
                                    src_stride: w.pic_stride[1],
                                    x_base: w.pic_x_base[1],
                                    y_base: w.pic_y_base[1],
                                    row_start: w.row_start,
                                    row_end_sb4: w.row_end_sb4,
                                    col_start: w.col_start,
                                    col_end_sb4: w.col_end_sb4,
                                });
                                plane_row_tiles[2][local_r].push(PicTileSrc {
                                    data: pv,
                                    src_stride: w.pic_stride[2],
                                    x_base: w.pic_x_base[2],
                                    y_base: w.pic_y_base[2],
                                    row_start: w.row_start,
                                    row_end_sb4: w.row_end_sb4,
                                    col_start: w.col_start,
                                    col_end_sb4: w.col_end_sb4,
                                });
                            }
                        }
                        if p1_part {
                            if save_tmvs && let Some(rmv) = w.refmvs.take() {
                                temporal_row_tiles[local_r].push(TemporalTileSrc {
                                    rmv,
                                    work_idx: wi,
                                    row_end: w.row_end,
                                    col_end: w.col_end,
                                });
                            }
                            if let Some(lf) = w.lf.take() {
                                lf_tiles.push(LfTileSrc {
                                    lf,
                                    tile_row: w.tile_row,
                                    tile_col: w.tile_col,
                                    row_start: w.row_start,
                                    row_end: w.row_end,
                                    col_start: w.col_start,
                                    col_end: w.col_end,
                                });
                            }
                            seg_cdef_tiles.push(SegCdefTileSrc {
                                segmap: core::mem::take(&mut w.segmap),
                                tile_segmap_stride: w.tile_segmap_stride,
                                cdef_state: w.cdef_state.take(),
                                row_start: w.row_start,
                                row_end: w.row_end,
                                col_start: w.col_start,
                                col_end: w.col_end,
                            });
                        }
                    }
                    if !ayrik {
                        works.clear();
                    }

                    // Görevler satır dilimleri hâlinde bölünür: 16 iş parçacığına yayılan ince
                    // taneli birleştirme (karo satırı başına tek görev, en uzun görevin süresiyle
                    // sınırlıydı).
                    let (pic_dilim_satir, tmv_dilim_satir) = birlestirme_dilimleri();
                    let tasks_cap = wave_r_count * 4
                        + 2
                        + (dec.pic.height.div_ceil(pic_dilim_satir) + 2) * 2
                        + dec.bh.div_ceil(tmv_dilim_satir * 2) * usize::from(save_tmvs)
                        + 8;
                    let mut tasks: Vec<ScopedMergeTask<'_>> = Vec::new();
                    tasks
                        .try_reserve_exact(tasks_cap)
                        .map_err(|_| Error::AllocationFailed {
                            requested: tasks_cap * core::mem::size_of::<ScopedMergeTask<'_>>(),
                        })?;

                    if p1_part {
                        tasks.push(ScopedMergeTask::SegmapAndCdef {
                            segmap: dec.segmap.as_mut_slice(),
                            segmap_stride: dec.segmap_stride,
                            bh: dec.bh,
                            cdef_state: &mut dec.cdef_state,
                            tiles: seg_cdef_tiles,
                        });
                    }

                    if save_tmvs && p1_part {
                        let wave_y0 = row_bounds_sb4[wave_r_start].0.min(dec.bh) >> 1;
                        let start_elem = wave_y0.saturating_mul(tmvs_stride).min(tmvs.len());
                        let mut rem = &mut tmvs[start_elem..];
                        let mut cur_y = wave_y0;
                        for (local_r, row_tiles) in temporal_row_tiles.iter().enumerate() {
                            let r = wave_r_start + local_r;
                            let (_, _, r_end) = row_bounds_sb4[r];
                            let y1 = r_end.min(dec.bh) >> 1;
                            let take_elems = if r + 1 == n_rows {
                                rem.len()
                            } else {
                                y1.saturating_sub(cur_y)
                                    .saturating_mul(tmvs_stride)
                                    .min(rem.len())
                            };
                            let (mut band, rest) = rem.split_at_mut(take_elems);
                            rem = rest;
                            let mut y = cur_y;
                            while !band.is_empty() {
                                let take = (tmv_dilim_satir * tmvs_stride.max(1)).min(band.len());
                                let (chunk, tail) = band.split_at_mut(take);
                                band = tail;
                                tasks.push(ScopedMergeTask::TemporalMvStrip {
                                    dst: chunk,
                                    dst_y0: y,
                                    tiles: row_tiles,
                                });
                                y += tmv_dilim_satir;
                            }
                            cur_y = y1;
                        }
                    }

                    if pic_part {
                        let [y_plane, u_plane, v_plane] = &mut dec.pic.data;
                        let [y_tiles_by_row, u_tiles_by_row, v_tiles_by_row] = &plane_row_tiles;
                        let bpp = dec.pic.bpp;

                        if dec.pic.has_chroma {
                            let sh = dec.pic.ss_hor;
                            let sv = dec.pic.ss_ver;
                            for (plane_slice, row_buckets, dst_stride) in [
                                (u_plane.as_mut_slice(), u_tiles_by_row, dec.pic.stride[1]),
                                (v_plane.as_mut_slice(), v_tiles_by_row, dec.pic.stride[2]),
                            ] {
                                let max_rows =
                                    plane_slice.len().checked_div(dst_stride).unwrap_or(0);
                                let wave_y0 =
                                    ((row_bounds_sb4[wave_r_start].0 * 4) >> sv).min(max_rows);
                                let start_byte =
                                    wave_y0.saturating_mul(dst_stride).min(plane_slice.len());
                                let mut rem = &mut plane_slice[start_byte..];
                                let mut cur_y = wave_y0;
                                for (local_r, row_tiles) in row_buckets.iter().enumerate() {
                                    let r = wave_r_start + local_r;
                                    let (_, row_end_sb4, _) = row_bounds_sb4[r];
                                    let y1 = (((row_end_sb4 * 4) + sv) >> sv).min(max_rows);
                                    let take_bytes = if r + 1 == n_rows {
                                        rem.len()
                                    } else {
                                        y1.saturating_sub(cur_y)
                                            .saturating_mul(dst_stride)
                                            .min(rem.len())
                                    };
                                    let (mut band, rest) = rem.split_at_mut(take_bytes);
                                    rem = rest;
                                    let chunk_rows = (pic_dilim_satir >> sv).max(1);
                                    let mut y = cur_y;
                                    while !band.is_empty() {
                                        let take = (chunk_rows * dst_stride.max(1)).min(band.len());
                                        let (chunk, tail) = band.split_at_mut(take);
                                        band = tail;
                                        tasks.push(ScopedMergeTask::PicStrip {
                                            dst: chunk,
                                            dst_y0: y,
                                            dst_stride,
                                            bpp,
                                            sh,
                                            sv,
                                            tiles: row_tiles,
                                        });
                                        y += chunk_rows;
                                    }
                                    cur_y = y1;
                                }
                            }
                        }

                        {
                            let dst_stride = dec.pic.stride[0];
                            let max_rows = y_plane.len().checked_div(dst_stride).unwrap_or(0);
                            let wave_y0 = (row_bounds_sb4[wave_r_start].0 * 4).min(max_rows);
                            let start_byte = wave_y0.saturating_mul(dst_stride).min(y_plane.len());
                            let mut rem = &mut y_plane[start_byte..];
                            let mut cur_y = wave_y0;
                            for (local_r, row_tiles) in y_tiles_by_row.iter().enumerate() {
                                let r = wave_r_start + local_r;
                                let (_, row_end_sb4, _) = row_bounds_sb4[r];
                                let y1 = (row_end_sb4 * 4).min(max_rows);
                                let take_bytes = if r + 1 == n_rows {
                                    rem.len()
                                } else {
                                    y1.saturating_sub(cur_y)
                                        .saturating_mul(dst_stride)
                                        .min(rem.len())
                                };
                                let (mut band, rest) = rem.split_at_mut(take_bytes);
                                rem = rest;
                                let mut y = cur_y;
                                while !band.is_empty() {
                                    let take =
                                        (pic_dilim_satir * dst_stride.max(1)).min(band.len());
                                    let (chunk, tail) = band.split_at_mut(take);
                                    band = tail;
                                    tasks.push(ScopedMergeTask::PicStrip {
                                        dst: chunk,
                                        dst_y0: y,
                                        dst_stride,
                                        bpp,
                                        sh: 0,
                                        sv: 0,
                                        tiles: row_tiles,
                                    });
                                    y += pic_dilim_satir;
                                }
                                cur_y = y1;
                            }
                        }
                    }

                    if p1_part && let Some(lf) = dec.lf.as_mut() {
                        tasks.push(ScopedMergeTask::Lf {
                            lf,
                            w4: dec.w4,
                            h4: dec.h4,
                            tiles: lf_tiles,
                        });
                    }

                    let n_merge_tasks = tasks.len();
                    let queue = Mutex::new(tasks);
                    let run_merge = || loop {
                        let Some(task) = queue.lock().pop() else {
                            break;
                        };
                        match task {
                            ScopedMergeTask::PicStrip {
                                dst,
                                dst_y0,
                                dst_stride,
                                bpp,
                                sh,
                                sv,
                                tiles,
                            } => {
                                let strip_rows = dst.len().checked_div(dst_stride).unwrap_or(0);
                                let strip_y1 = dst_y0 + strip_rows;
                                for t in tiles {
                                    if t.src_stride == 0 {
                                        continue;
                                    }
                                    let y0 = ((t.row_start * 4) >> sv).max(dst_y0).min(strip_y1);
                                    let y1 = (((t.row_end_sb4 * 4) + sv) >> sv).min(strip_y1);
                                    let x0_px = (t.col_start * 4) >> sh;
                                    let x1_px = ((t.col_end_sb4 * 4) + sh) >> sh;
                                    let dst_x0_bytes = (x0_px * bpp).min(dst_stride);
                                    let dst_x1_bytes = (x1_px * bpp).min(dst_stride);
                                    if dst_x0_bytes < dst_x1_bytes {
                                        let copy_bytes = dst_x1_bytes - dst_x0_bytes;
                                        let src_x0_bytes = (x0_px - t.x_base) * bpp;
                                        for y in y0..y1 {
                                            let dst_off = (y - dst_y0) * dst_stride + dst_x0_bytes;
                                            let src_off =
                                                (y - t.y_base) * t.src_stride + src_x0_bytes;
                                            dst[dst_off..dst_off + copy_bytes].copy_from_slice(
                                                &t.data[src_off..src_off + copy_bytes],
                                            );
                                        }
                                    }
                                }
                            }
                            ScopedMergeTask::TemporalMvStrip { dst, dst_y0, tiles } => {
                                for t in tiles {
                                    t.rmv.save_tile_temporal_dilim(
                                        dst,
                                        tmvs_stride,
                                        dst_y0,
                                        t.row_end,
                                        t.col_end,
                                    );
                                }
                            }
                            ScopedMergeTask::Lf { lf, w4, h4, tiles } => {
                                for t in tiles {
                                    lf.merge_tile_from(
                                        &t.lf,
                                        t.tile_row,
                                        t.tile_col,
                                        t.row_start.min(h4),
                                        t.row_end.min(h4),
                                        t.col_start.min(w4),
                                        t.col_end.min(w4),
                                    );
                                }
                            }
                            ScopedMergeTask::SegmapAndCdef {
                                segmap,
                                segmap_stride,
                                bh,
                                cdef_state,
                                tiles,
                            } => {
                                for t in tiles {
                                    if !t.segmap.is_empty() {
                                        let sy0 = t.row_start.min(bh);
                                        let sy1 = t.row_end.min(bh);
                                        let sx0 = t.col_start.min(segmap_stride);
                                        let sx1 = t.col_end.min(segmap_stride);
                                        if sx0 < sx1 {
                                            let copy_w = sx1 - sx0;
                                            let src_stride = t.tile_segmap_stride;
                                            for y in sy0..sy1 {
                                                let dst_off = y * segmap_stride + sx0;
                                                let src_off = (y - t.row_start) * src_stride;
                                                if dst_off + copy_w <= segmap.len()
                                                    && src_off + copy_w <= t.segmap.len()
                                                {
                                                    segmap[dst_off..dst_off + copy_w]
                                                        .copy_from_slice(
                                                            &t.segmap[src_off..src_off + copy_w],
                                                        );
                                                }
                                            }
                                        }
                                    }
                                    if let Some(other_cdef) = t.cdef_state {
                                        cdef_state.merge_tile_from(
                                            &other_cdef,
                                            t.row_start,
                                            t.row_end,
                                            t.col_start,
                                            t.col_end,
                                        );
                                    }
                                }
                            }
                        }
                    };

                    // Havuz iş parçacığı bütçesi: atılan görev sayısı rezerve edilen `guard`ı aşmaz
                    // (bkz. `WorkerPool::scoped_run` ilerleme argümanı); `ayrik` kipi bütçe dolu olsa
                    // da fazladan görev atmaz, çağıran iş parçacığı tek başına da tamamlar.
                    let n_kullan = guard.total_threads();
                    let n_spawn = n_kullan.min(n_merge_tasks).saturating_sub(1);
                    let scope_failed = pool.scoped_run(n_spawn, &run_merge);
                    drop(queue);
                    drop(guard);
                    if scope_failed {
                        return Err(Error::InvalidState("paralel işçi görevi panikledi"));
                    }
                    // Karo tamponları havuza döner (sonraki karenin `fork_for_tile`ı için).
                    if reuse_tile_px {
                        for plane in &mut plane_row_tiles {
                            for row in plane.drain(..) {
                                for t in row {
                                    pool.buf_pool().put_tile_px(t.data);
                                }
                            }
                        }
                    }
                    if ayrik {
                        // Geçiş 2 aynı karo refmvs ızgarasını okur: birleştirme bitince karoya geri verilir.
                        for row in temporal_row_tiles.drain(..) {
                            for t in row {
                                works[t.work_idx].refmvs = Some(t.rmv);
                            }
                        }
                        if pic_part {
                            works.clear();
                        }
                    } else if reuse_mv_grids {
                        for row in temporal_row_tiles.drain(..) {
                            for t in row {
                                pool.buf_pool().put_tile_mv_grid(t.rmv.grid);
                            }
                        }
                    }
                }
                if ayrik && p1_part {
                    // Geçiş 1'in tüm çıktıları birleşti: temporal MV ızgarası, segment haritası (ve CDF)
                    // kesinleşti; sonraki karenin geçiş 1'i geçiş 2 ve süzgeçler sürerken başlayabilir.
                    if let Some(h) = p1_yayin.as_mut() {
                        h(&mut *tmvs, &mut dec.segmap)?;
                    }
                }
            }
        }

        if !merged_scoped {
            // Geri-düşüş yolu (küçük kareler, tek satırlı tile ızgaraları veya `no_std`/`wasm32`):
            // 6 bağımsız hedef bileşeni (`Pic Y`, `Pic U`, `Pic V`, `tmvs`, `LfFrame`,
            // `segmap + CdefState`) `WorkerPool` üzerinde paralel birleştir.
            let mut works_locked: Vec<Mutex<crate::frame::butce::Kutu<TileWork>>> = Vec::new();
            works_locked
                .try_reserve_exact(works.len())
                .map_err(|_| Error::AllocationFailed {
                    requested: works.len()
                        * core::mem::size_of::<Mutex<crate::frame::butce::Kutu<TileWork>>>(),
                })?;
            for w in works {
                works_locked.push(Mutex::new(w));
            }
            let works_arc: Arc<Vec<Mutex<crate::frame::butce::Kutu<TileWork>>>> =
                Arc::new(works_locked);
            let mut jobs: Vec<MergeComponent> = Vec::new();
            jobs.try_reserve_exact(6)
                .map_err(|_| Error::AllocationFailed {
                    requested: 6 * core::mem::size_of::<MergeComponent>(),
                })?;
            jobs.push(MergeComponent::PicPlane {
                plane: 0,
                data: core::mem::take(&mut dec.pic.data[0]),
                dst_stride: dec.pic.stride[0],
                bpp: dec.pic.bpp,
                sh: 0,
                sv: 0,
            });
            if dec.pic.has_chroma {
                jobs.push(MergeComponent::PicPlane {
                    plane: 1,
                    data: core::mem::take(&mut dec.pic.data[1]),
                    dst_stride: dec.pic.stride[1],
                    bpp: dec.pic.bpp,
                    sh: dec.pic.ss_hor,
                    sv: dec.pic.ss_ver,
                });
                jobs.push(MergeComponent::PicPlane {
                    plane: 2,
                    data: core::mem::take(&mut dec.pic.data[2]),
                    dst_stride: dec.pic.stride[2],
                    bpp: dec.pic.bpp,
                    sh: dec.pic.ss_hor,
                    sv: dec.pic.ss_ver,
                });
            }
            if save_tmvs {
                jobs.push(MergeComponent::TemporalMvs {
                    data: core::mem::take(tmvs),
                });
            }
            if let Some(lf) = dec.lf.take() {
                jobs.push(MergeComponent::Lf {
                    lf,
                    w4: dec.w4,
                    h4: dec.h4,
                });
            }
            jobs.push(MergeComponent::SegmapAndCdef {
                segmap: core::mem::take(&mut dec.segmap),
                segmap_stride: dec.segmap_stride,
                bh: dec.bh,
                cdef_state: core::mem::replace(
                    &mut dec.cdef_state,
                    crate::decode::cdef::CdefState {
                        noskip: Vec::new(),
                        noskip_stride: 1,
                        noskip_h: 1,
                        noskip_x_base: 0,
                        noskip_y_base: 0,
                        idx64: Vec::new(),
                        sb64w: 1,
                        sb64_x_base: 0,
                        sb64_y_base: 0,
                    },
                ),
            });

            let works_for_workers = Arc::clone(&works_arc);
            let mv_pool = reuse_mv_grids.then(|| pool.buf_pool_arc());
            let px_pool_birlestir = reuse_tile_px.then(|| pool.buf_pool_arc());
            pool.execute_tasks(&mut jobs, move |_wid, _jidx, job: &mut MergeComponent| {
                match job {
                    MergeComponent::PicPlane {
                        plane,
                        data,
                        dst_stride,
                        bpp,
                        sh,
                        sv,
                    } => {
                        let p = *plane;
                        let dst_stride = *dst_stride;
                        let bpp = *bpp;
                        let sh = *sh;
                        let sv = *sv;
                        if let Some(max_rows) = data.len().checked_div(dst_stride) {
                            for w_lock in works_for_workers.iter() {
                                let (
                                    src_data,
                                    src_stride,
                                    x_base,
                                    y_base,
                                    row_start,
                                    row_end_sb4,
                                    col_start,
                                    col_end_sb4,
                                ) = {
                                    let mut w = w_lock.lock();
                                    (
                                        core::mem::take(&mut w.pic_data[p]),
                                        w.pic_stride[p],
                                        w.pic_x_base[p],
                                        w.pic_y_base[p],
                                        w.row_start,
                                        w.row_end_sb4,
                                        w.col_start,
                                        w.col_end_sb4,
                                    )
                                };
                                if src_data.is_empty() || src_stride == 0 {
                                    continue;
                                }
                                let y0 = ((row_start * 4) >> sv).min(max_rows);
                                let y1 = (((row_end_sb4 * 4) + sv) >> sv).min(max_rows);
                                let x0_px = (col_start * 4) >> sh;
                                let x1_px = ((col_end_sb4 * 4) + sh) >> sh;
                                let dst_x0_bytes = (x0_px * bpp).min(dst_stride);
                                let dst_x1_bytes = (x1_px * bpp).min(dst_stride);
                                if dst_x0_bytes < dst_x1_bytes {
                                    let copy_bytes = dst_x1_bytes - dst_x0_bytes;
                                    let src_x0_bytes = (x0_px - x_base) * bpp;
                                    for y in y0..y1 {
                                        let dst_off = y * dst_stride + dst_x0_bytes;
                                        let src_off = (y - y_base) * src_stride + src_x0_bytes;
                                        data[dst_off..dst_off + copy_bytes].copy_from_slice(
                                            &src_data[src_off..src_off + copy_bytes],
                                        );
                                    }
                                }
                                // Kopyalanan karo tamponu havuza döner (sonraki karenin `fork_for_tile`ı).
                                if let Some(h) = &px_pool_birlestir {
                                    h.put_tile_px(src_data);
                                }
                            }
                        }
                    }
                    MergeComponent::TemporalMvs { data } => {
                        for w_lock in works_for_workers.iter() {
                            let (other_rmv, row_end, col_end) = {
                                let mut w = w_lock.lock();
                                let Some(r) = w.refmvs.take() else {
                                    continue;
                                };
                                (r, w.row_end, w.col_end)
                            };
                            other_rmv.save_tile_temporal(data, tmvs_stride, 0, row_end, col_end);
                            if let Some(pool) = &mv_pool {
                                pool.put_tile_mv_grid(other_rmv.grid);
                            }
                        }
                    }
                    MergeComponent::Lf { lf, w4, h4 } => {
                        let w4 = *w4;
                        let h4 = *h4;
                        for w_lock in works_for_workers.iter() {
                            let (
                                src_lf,
                                tile_row,
                                tile_col,
                                row_start,
                                row_end,
                                col_start,
                                col_end,
                            ) = {
                                let mut w = w_lock.lock();
                                let Some(l) = w.lf.take() else {
                                    continue;
                                };
                                (
                                    l,
                                    w.tile_row,
                                    w.tile_col,
                                    w.row_start,
                                    w.row_end,
                                    w.col_start,
                                    w.col_end,
                                )
                            };
                            lf.merge_tile_from(
                                &src_lf,
                                tile_row,
                                tile_col,
                                row_start.min(h4),
                                row_end.min(h4),
                                col_start.min(w4),
                                col_end.min(w4),
                            );
                        }
                    }
                    MergeComponent::SegmapAndCdef {
                        segmap,
                        segmap_stride,
                        bh,
                        cdef_state,
                    } => {
                        let segmap_stride = *segmap_stride;
                        let bh = *bh;
                        for w_lock in works_for_workers.iter() {
                            let (
                                other_seg,
                                other_cdef,
                                tile_segmap_stride,
                                row_start,
                                row_end,
                                col_start,
                                col_end,
                            ) = {
                                let mut w = w_lock.lock();
                                (
                                    core::mem::take(&mut w.segmap),
                                    w.cdef_state.take(),
                                    w.tile_segmap_stride,
                                    w.row_start,
                                    w.row_end,
                                    w.col_start,
                                    w.col_end,
                                )
                            };
                            if !other_seg.is_empty() {
                                let sy0 = row_start.min(bh);
                                let sy1 = row_end.min(bh);
                                let sx0 = col_start.min(segmap_stride);
                                let sx1 = col_end.min(segmap_stride);
                                if sx0 < sx1 {
                                    let copy_w = sx1 - sx0;
                                    let src_stride = tile_segmap_stride;
                                    for y in sy0..sy1 {
                                        let dst_off = y * segmap_stride + sx0;
                                        let src_off = (y - row_start) * src_stride;
                                        if dst_off + copy_w <= segmap.len()
                                            && src_off + copy_w <= other_seg.len()
                                        {
                                            segmap[dst_off..dst_off + copy_w].copy_from_slice(
                                                &other_seg[src_off..src_off + copy_w],
                                            );
                                        }
                                    }
                                }
                            }
                            if let Some(other_cdef) = other_cdef {
                                cdef_state.merge_tile_from(
                                    &other_cdef,
                                    row_start,
                                    row_end,
                                    col_start,
                                    col_end,
                                );
                            }
                        }
                    }
                }
                Ok(())
            })?;

            for job in jobs {
                match job {
                    MergeComponent::PicPlane { plane, data, .. } => {
                        dec.pic.data[plane] = data;
                    }
                    MergeComponent::TemporalMvs { data } => {
                        *tmvs = data;
                    }
                    MergeComponent::Lf { lf, .. } => {
                        dec.lf = Some(lf);
                    }
                    MergeComponent::SegmapAndCdef {
                        segmap, cdef_state, ..
                    } => {
                        dec.segmap = segmap;
                        dec.cdef_state = cdef_state;
                    }
                }
            }
        }

        wave_r_start = wave_r_end;
    }
    drop((
        tile_scratch_pool,
        row_bounds_sb4,
        kare_ortak,
        pic_meta,
        lf_meta,
        cdef_meta,
        lr_meta,
        refmvs_meta,
    ));
    Ok(())
}

impl Dec<'_> {
    fn frame_plane_count(&self) -> usize {
        if self.has_chroma { 3 } else { 1 }
    }
}

#[cfg(test)]
#[cfg(all(feature = "std", not(target_arch = "wasm32")))]
mod arena_havuz_testleri {
    use super::*;

    /// Küçük düzlemler sayı sınırına, orta boylular toplam bayt sınırına kadar tutulur; büyük
    /// düzlemlerde yalnız koşulsuz pay (tek iş parçacığında 6) kalır.
    #[test]
    fn duzlem_havuzu_sayi_ve_toplam_bayt_sinirinda_durur() {
        for (bayt, verilen, kalan) in [
            (100 << 10, 40, 30),
            (1 << 20, 20, 16),
            ((1 << 20) + 1, 20, 15),
            (4 << 20, 10, 6),
        ] {
            let havuz = DecodeBufPool::new(1);
            for _ in 0..verilen {
                havuz.put_u8_vec(Vec::with_capacity(bayt), false);
            }
            havuz.put_u8_vec(Vec::new(), false);
            assert_eq!(havuz.inner.lock().u8_vecs.len(), kalan, "{bayt} bayt");
        }
        // Yarım sınırı aşan iki büyük düzlemden biri, ardından sığan küçükler kalır.
        let havuz = DecodeBufPool::new(1);
        for bayt in [9 << 20, 9 << 20, 7 << 20, 1] {
            havuz.put_u8_vec(Vec::with_capacity(bayt), false);
        }
        havuz.clear();
        let boylar: Vec<usize> = havuz
            .inner
            .lock()
            .u8_vecs
            .iter()
            .map(Vec::capacity)
            .collect();
        assert_eq!(boylar, [9 << 20, 7 << 20], "dizi değişimi");
        let sinirli = DecodeBufPool::new(1);
        sinirli.put_u8_vec(vec![0; 64], true);
        assert!(sinirli.inner.lock().u8_vecs.is_empty());
    }

    /// En küçük yeterli düzlem verilir; karşılanamayan boy kadar, kareye uymayan tampon bırakılır.
    #[test]
    fn duzlem_havuzu_en_uygunu_verir_uymayani_birakir() {
        let kur = |boylar: &[usize]| {
            let havuz = DecodeBufPool::new(1);
            for &bayt in boylar {
                havuz.put_u8_vec(Vec::with_capacity(bayt), false);
            }
            havuz
        };
        let boylar = |h: &DecodeBufPool| {
            let mut b: Vec<usize> = h.inner.lock().u8_vecs.iter().map(Vec::capacity).collect();
            b.sort_unstable();
            b
        };
        let al =
            |h: &DecodeBufPool, l: [usize; 3]| h.take_u8_triple(l, false).map(|v| v.capacity());
        let havuz = kur(&[100, 190, 150, 160, 400, 90]);
        assert_eq!(al(&havuz, [160, 140, 0]), [160, 150, 0]);
        assert_eq!(boylar(&havuz), [90, 100, 190, 400]);
        // 195: 190 yetmez, 400 iki kattan büyük. Bırakılanlar (100 + 190) 195'e ulaşınca durur.
        assert_eq!(al(&havuz, [195, 0, 0]), [0, 0, 0]);
        assert_eq!(boylar(&havuz), [90, 400]);
        assert_eq!(al(&havuz, [200, 50, 10]), [400, 90, 0]);
        assert!(boylar(&havuz).is_empty());
        // Toplam sınırı aşan (büyük kareli) havuzda hiçbir tampon bırakılmaz.
        for (boy, kalan) in [(8 << 20, 0), ((8 << 20) + 1, 2)] {
            let havuz = kur(&[boy, boy]);
            assert_eq!(al(&havuz, [9 << 20, 9 << 20, 0]), [0, 0, 0]);
            assert_eq!(boylar(&havuz).len(), kalan, "{boy} bayt");
        }
        // Hepsi karşılanınca uymayanlar da kalır.
        let havuz = kur(&[100, 100, 500, 600]);
        assert_eq!(al(&havuz, [550, 60, 0]), [600, 100, 0]);
        assert_eq!(boylar(&havuz), [100, 500]);
        // Iskada, karenin başka düzlemine uyan tampon bırakılmaz.
        let havuz = kur(&[100, 100, 300]);
        assert_eq!(al(&havuz, [1000, 100, 0]), [0, 100, 0]);
        assert_eq!(boylar(&havuz), [100]);
    }

    #[test]
    fn en_uygun_al_en_kucuk_yeterli_kapasiteyi_secer_ve_iki_katini_asmaz() {
        let mut h: Vec<Vec<u8>> = vec![
            Vec::with_capacity(1000),
            Vec::with_capacity(200),
            Vec::with_capacity(150),
        ];
        let v = en_uygun_al(&mut h, 120);
        assert!(v.capacity() >= 150 && v.capacity() < 200 + 1);
        assert_eq!(h.len(), 2);
        // 2x sınırı: 90 öğe için 200 uygun değil (>180), 1000 hiç değil.
        let v = en_uygun_al(&mut h, 90);
        assert_eq!(v.capacity(), 0);
        assert_eq!(h.len(), 2);
    }

    #[test]
    fn bayt_havuzu_kirli_tamponu_sifirlar_ve_kopyayi_dogru_doldurur() {
        let havuz = DecodeBufPool::new(4);
        let mut kirli = vec![0xAAu8; 4096];
        kirli.truncate(64);
        havuz.bayt_ver(kirli);
        let z = havuz.bayt_sifir(100).expect("sifir");
        assert_eq!(z.len(), 100);
        assert!(z.iter().all(|&b| b == 0));
        havuz.bayt_ver(z);
        let kaynak: Vec<u8> = (0..90u8).collect();
        let k = havuz.bayt_kopya(&kaynak).expect("kopya");
        assert_eq!(k, kaynak);
        // Havuz boşken yeni ayırır.
        let bos = DecodeBufPool::new(4);
        assert_eq!(bos.bayt_kopya(&kaynak).expect("kopya"), kaynak);
        assert!(bos.bayt_sifir(0).expect("sifir").is_empty());
    }

    #[test]
    fn lf_ve_lr_havuzlari_kapasiteyi_geri_verir() {
        let havuz = DecodeBufPool::new(4);
        havuz.put_lf_level(vec![[0u8; 4]; 500]);
        assert!(havuz.take_lf_level(10_000).capacity() == 0);
        assert!(havuz.take_lf_level(400).capacity() >= 500);
        assert!(havuz.take_lf_level(400).capacity() == 0);
        havuz.put_lf_sbm(Vec::with_capacity(8));
        assert!(havuz.take_lf_sbm(6).capacity() >= 8);
        havuz.put_lr_ops(Vec::with_capacity(16));
        assert!(havuz.take_lr_ops(16).capacity() >= 16);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// MC bekleme formülü: gerçek okuma penceresinin son satırını (8 musluk: çıktı satırının 4
    /// altı) her zaman kapsar; mutasyonda (`+ 5` → `+ 3`) düşer.
    #[test]
    fn mc_alt_satir_okunan_son_satiri_kapsar() {
        for ss in 0..=1usize {
            let vm = 4usize >> ss;
            for by in (0..64usize).step_by(3) {
                for bh4 in [1usize, 2, 4, 8, 16, 32] {
                    for mvy in (-4096i16..4096).step_by(5) {
                        let dy = (by * vm) as i32 + (i32::from(mvy) >> (3 + ss));
                        let ph = (bh4 * vm) as i32;
                        // Son çıktı satırı `dy + ph - 1`; süzgeç 4 satır aşağıyı okur.
                        let son_okunan_dislayici = dy + ph + 4;
                        assert!(
                            mc_alt_satir(ss, by, bh4, mvy) >= son_okunan_dislayici,
                            "ss={ss} by={by} bh4={bh4} mvy={mvy}"
                        );
                        // Pencere karenin tamamen üstünde olsa da en az bir satır beklenir
                        // (kenar kopyası satır 0'ı okur).
                        assert!(mc_alt_satir(ss, by, bh4, mvy) >= 1);
                    }
                }
            }
        }
    }

    /// Warp bekleme formülü: gerçek 8×8 alt blok döngüsünün (`warp_affine_block`) okuduğu son
    /// satırı (`dy + 12`, `dy = (mvy >> 16) - 4`) her matriste kapsar.
    #[test]
    fn warp_alt_satir_alt_bloklarin_okudugu_son_satiri_kapsar() {
        let mut durum = 0x1234_5678_9abc_def0u64;
        let mut rnd = |lo: i32, hi: i32| -> i32 {
            durum = durum
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            lo + ((durum >> 33) as i32).rem_euclid(hi - lo + 1)
        };
        for _ in 0..4000 {
            let mat = [
                rnd(-(1 << 20), 1 << 20),
                rnd(-(1 << 20), 1 << 20),
                rnd(60000, 71000),
                rnd(-6000, 6000),
                rnd(-6000, 6000),
                rnd(60000, 71000),
            ];
            let (ss_hor, ss_ver) = [(0usize, 0usize), (1, 1), (1, 0)][rnd(0, 2) as usize];
            let bw4 = [2usize, 4, 8, 16][rnd(0, 3) as usize];
            let bh4 = [2usize, 4, 8, 16][rnd(0, 3) as usize];
            let (bx, by) = (rnd(0, 200) as usize * 2, rnd(0, 200) as usize * 2);
            let (h_mul, v_mul) = (4usize >> ss_hor, 4usize >> ss_ver);
            let mut en_cok = i32::MIN;
            let mut y = 0usize;
            while y < bh4 * v_mul {
                let src_y = by * 4 + ((y + 4) << ss_ver);
                let mat5_y = i64::from(mat[5]) * src_y as i64 + i64::from(mat[1]);
                let mut x = 0usize;
                while x < bw4 * h_mul {
                    let src_x = bx * 4 + ((x + 4) << ss_hor);
                    let mvy = (i64::from(mat[4]) * src_x as i64 + mat5_y) >> ss_ver;
                    let dy = ((mvy >> 16) as i32) - 4;
                    en_cok = en_cok.max(dy + 12);
                    x += 8;
                }
                y += 8;
            }
            assert!(warp_alt_satir(&mat, bx, by, bw4, bh4, ss_hor, ss_ver) >= 1);
            assert!(
                warp_alt_satir(&mat, bx, by, bw4, bh4, ss_hor, ss_ver) >= en_cok,
                "mat={mat:?} bx={bx} by={by} bw4={bw4} bh4={bh4} ss=({ss_hor},{ss_ver})"
            );
        }
    }

    /// Boru hattı eşiği: `BORU_EN_AZ_SB_SATIRI - 1` satırlı kare hatta girmez,
    /// eşikte ve üstünde girer (432x240, 128'lik SB = 2 satır → kapalı).
    #[cfg(all(feature = "std", not(target_arch = "wasm32")))]
    #[test]
    fn boru_hatti_esigin_iki_tarafi() {
        assert!(!boru_satiri_yeterli(0));
        assert!(!boru_satiri_yeterli(2));
        assert!(boru_satiri_yeterli(BORU_EN_AZ_SB_SATIRI));
        assert!(boru_satiri_yeterli(BORU_EN_AZ_SB_SATIRI + 1));
        assert!(!boru_satiri_yeterli(BORU_EN_AZ_SB_SATIRI - 1));
    }

    /// Sıfırdan farklıysa `Scratch::new_with_reuse` kirli tamponları bu bayt
    /// desenine doldurur (zehirleme); çıktının değişmemesi gerekir.
    pub(super) static SCRATCH_ZEHIR: core::sync::atomic::AtomicU8 =
        core::sync::atomic::AtomicU8::new(0);

    /// Kirli yeniden kullanılan `Scratch` tamponları kare başında sıfırlanmadığı
    /// için hiçbir okuma önceki içeriğe bağlı olmamalı: tamponlar üç farklı
    /// bayt deseniyle zehirlendiğinde çıktı özeti sıfırlı çalıştırmayla aynı kalır.
    #[cfg(feature = "std")]
    #[test]
    fn scratch_kirli_tamponlar_zehirleme_ile_cikti_degistirmez() {
        use crate::api::{Config, Decoder, Packet, PlaneType};
        use crate::container::ivf::IvfReader;
        use core::sync::atomic::Ordering;
        use std::hash::{DefaultHasher, Hash, Hasher};
        let kok = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/streams");
        let akislar = [
            "Syntax_AV1_mainb8ss420_432x240_001_vq_aom_ctest_4.2.stripped.ivf",
            "Syntax_AV1_mainb8ss420_432x240_002_vq_aom_ctest_4.2.stripped.ivf",
            "00001105.ivf",
            "multitile_intrabc.ivf",
        ];
        fn ozet(cozucu: &mut Decoder, h: &mut DefaultHasher, kare: &mut usize) {
            while let Some(f) = cozucu.receive_frame().expect("kare") {
                for pt in [PlaneType::Y, PlaneType::U, PlaneType::V] {
                    if let Some(p) = f.plane(pt) {
                        let satir_bayt = p.width() * f.bit_depth().bytes_per_sample();
                        for y in 0..p.height() {
                            p.row(y).expect("satır")[..satir_bayt].hash(h);
                        }
                    }
                }
                *kare += 1;
            }
        }
        let coz = |yol: &std::path::Path| -> (u64, usize) {
            let baytlar = std::fs::read(yol).expect("akış okunmalı");
            let mut okuyucu = IvfReader::new(baytlar.as_slice()).expect("IVF başlığı");
            let mut cozucu = Decoder::new(Config {
                n_threads: 1,
                max_frame_delay: 1,
                ..Config::default()
            })
            .expect("çözücü");
            let mut tampon = Vec::new();
            let mut h = DefaultHasher::new();
            let mut kare = 0usize;
            while let Some(pts) = okuyucu.read_packet_into(&mut tampon).expect("paket") {
                cozucu
                    .send_packet(&Packet::with_timestamp(&tampon, pts))
                    .expect("gönderim");
                ozet(&mut cozucu, &mut h, &mut kare);
            }
            cozucu.flush();
            ozet(&mut cozucu, &mut h, &mut kare);
            (h.finish(), kare)
        };
        for a in akislar {
            let yol = kok.join(a);
            if !crate::on_kosul::akis(
                "av1oxide::decode::intra::scratch_kirli_tamponlar_zehirleme_ile_cikti_degistirmez",
                &yol,
            ) {
                continue;
            }
            SCRATCH_ZEHIR.store(0, Ordering::Relaxed);
            let (temiz, kare) = coz(&yol);
            assert!(kare > 0, "{a}: kare çıkmadı");
            for desen in [0xA5u8, 0x55, 0xFF] {
                SCRATCH_ZEHIR.store(desen, Ordering::Relaxed);
                let (zehirli, _) = coz(&yol);
                SCRATCH_ZEHIR.store(0, Ordering::Relaxed);
                assert_eq!(temiz, zehirli, "{a}: desen {desen:#x} çıktıyı değiştirdi");
            }
        }
    }

    #[test]
    fn segid_etkin_segment_yokken_dav1d_isaretsiz_karsilastirmasini_izler() {
        // last_active_segid = -1: tahmin 0 iken okunan değer korunur, tahmin
        // sıfırdan farklıyken `max - diff - 1 < 0` `uint8_t`'de >= 8 olur ve 0.
        for diff in 0..8 {
            assert_eq!(segid_from_diff(diff, 0, -1), diff as u8);
            for pred in 1..8 {
                assert_eq!(segid_from_diff(diff, pred, -1), 0);
            }
        }
        // Olağan durum: üst sınır aşılırsa 0, sınır içinde neg_deinterleave.
        assert_eq!(segid_from_diff(3, 0, 2), 0);
        assert_eq!(segid_from_diff(2, 0, 2), 2);
        assert_eq!(segid_from_diff(1, 2, 7), 3);
        assert_eq!(segid_from_diff(7, 7, 7), 0);
        assert_eq!(segid_from_diff(0, 7, 7), 7);
    }

    /// Nibble sayımlı referans bağlamları, `env.h` döngülerinin (referans
    /// listesi üzerinde dolaşıp sayaç artıran) doğrudan karşılığıyla aynı.
    #[test]
    fn ref_baglamlari_dongu_tanimiyla_ayni() {
        fn karsilastir(a: i32, b: i32) -> usize {
            if a == b {
                1
            } else if a < b {
                0
            } else {
                2
            }
        }
        // 0..=4 komşu referansı (0..=6) tüm kombinasyonlar.
        let mut listeler: Vec<Vec<u8>> = vec![vec![]];
        for _ in 0..4 {
            let onceki = listeler.clone();
            for l in onceki {
                for r in 0..=6u8 {
                    let mut y = l.clone();
                    y.push(r);
                    if !listeler.contains(&y) {
                        listeler.push(y);
                    }
                }
            }
        }
        for refs in &listeler {
            let mut v = 0u32;
            for &r in refs {
                v += 1u32 << (4 * u32::from(r));
            }
            let say = |f: &dyn Fn(i8) -> Option<usize>, n: usize| {
                let mut c = vec![0i32; n];
                for &r in refs {
                    if let Some(i) = f(r as i8) {
                        c[i] += 1;
                    }
                }
                c
            };
            // av1_get_ref_ctx
            let c = say(&|r| Some(usize::from(r >= 4)), 2);
            assert_eq!(ref_ctx_v(v), karsilastir(c[0], c[1]), "ref {refs:?}");
            // fwd
            let mut c = say(&|r| (0..4).contains(&r).then_some(r as usize), 4);
            c[0] += c[1];
            c[2] += c[3];
            assert_eq!(fwd_ref_ctx_v(v), karsilastir(c[0], c[2]), "fwd {refs:?}");
            // fwd_1
            let c = say(&|r| (0..2).contains(&r).then_some(r as usize), 2);
            assert_eq!(fwd_ref_1_ctx_v(v), karsilastir(c[0], c[1]), "fwd1 {refs:?}");
            // fwd_2
            let c = say(&|r| (r == 2 || r == 3).then_some((r - 2) as usize), 2);
            assert_eq!(fwd_ref_2_ctx_v(v), karsilastir(c[0], c[1]), "fwd2 {refs:?}");
            // bwd
            let mut c = say(&|r| (r >= 4).then_some((r - 4) as usize), 3);
            c[1] += c[0];
            assert_eq!(bwd_ref_ctx_v(v), karsilastir(c[1], c[2]), "bwd {refs:?}");
            // bwd_1
            let c = say(&|r| (r >= 4).then_some((r - 4) as usize), 3);
            assert_eq!(bwd_ref_1_ctx_v(v), karsilastir(c[0], c[1]), "bwd1 {refs:?}");
            // uni_p1
            let mut c = say(&|r| (1..4).contains(&r).then_some((r - 1) as usize), 3);
            c[1] += c[2];
            assert_eq!(uni_p1_ctx_v(v), karsilastir(c[0], c[1]), "uni {refs:?}");
        }
    }

    /// İkili palet hızlı yolu genel sıralamayla aynı bağlam ve renkleri verir:
    /// sembol 0 -> genel sıranın 0. rengi, sembol 1 -> 1. rengi (`bit ^ p0`).
    #[test]
    fn palet_ikili_konum_genel_siralamayla_ayni() {
        let stride = 4usize;
        for t in 0..2u8 {
            for l in 0..2u8 {
                for tl in 0..2u8 {
                    // base = 1 + 1 * stride: sol, üst ve sol-üst komşu mevcut.
                    let mut idx = [0u8; 16];
                    idx[0] = tl;
                    idx[1] = t;
                    idx[4] = l;
                    for (have_left, have_top) in [(true, true), (false, true), (true, false)] {
                        let base = match (have_left, have_top) {
                            (true, true) => 5,
                            (false, _) => 4,
                            (true, false) => 1,
                        };
                        let (c2, p0) = palet_konum_ikili(&idx, base, stride, have_left, have_top);
                        let (c, row) = palet_konum(&idx, base, stride, have_left, have_top, 0b11);
                        let satir = row.to_le_bytes();
                        assert_eq!(c2, usize::from(c), "bağlam t={t} l={l} tl={tl}");
                        assert_eq!(p0, satir[0], "öncelikli renk t={t} l={l} tl={tl}");
                        assert_eq!(p0 ^ 1, satir[1], "öteki renk t={t} l={l} tl={tl}");
                    }
                }
            }
        }
    }

    /// [`palet::SIRA`] her komşu üçlüsünde ve kenarda `palet_konum` ile aynı bağlamı ve
    /// aynı ilk `pal_sz` rengi verir.
    #[test]
    fn palet_sira_tablosu_konum_hesabiyla_ayni() {
        let karsilastir = |dizin: usize, (c, row): (u8, u64), pal_sz: usize| {
            let sira = palet::SIRA[dizin];
            assert_eq!(
                sira >> 24,
                u32::from(c),
                "bağlam: dizin {dizin:#x} pal_sz {pal_sz}"
            );
            for k in 0..pal_sz {
                assert_eq!(
                    u64::from(sira >> (3 * k)) & 7,
                    (row >> (8 * k)) & 0xFF,
                    "renk {k}: dizin {dizin:#x} pal_sz {pal_sz}"
                );
            }
        };
        for pal_sz in 2..=8usize {
            let maske = (1u16 << pal_sz) - 1;
            let n = pal_sz as u8;
            for a in 0..n {
                // Kenarlar: üst satırda yalnız sol, ilk sütunda yalnız üst komşu.
                let ust_satir = palet_konum(&[a, 0], 1, 2, true, false, maske);
                karsilastir(512 | usize::from(a) << 3, ust_satir, pal_sz);
                let ilk_sutun = palet_konum(&[a, 0, 0], 2, 2, false, true, maske);
                karsilastir(512 | 64 | usize::from(a), ilk_sutun, pal_sz);
                for b in 0..n {
                    for c in 0..n {
                        let ic = palet_konum(&[a, b, c, 0], 3, 2, true, true, maske);
                        let dizin = usize::from(b) | usize::from(c) << 3 | usize::from(a) << 6;
                        karsilastir(dizin, ic, pal_sz);
                    }
                }
            }
        }
    }

    /// [`palet::indeksleri_coz`] (AVX2'de msac durumu yazmaçta): palet indeksleri,
    /// CDF güncellemeleri ve bit akışı durumu, komşuları tampondan okuyan konum konum
    /// çözümle (skaler ve algılanan ISA) birebir aynı.
    #[test]
    fn palet_dalga_cekirdegi_konum_konum_cozumle_ayni() {
        use crate::{cpu::CpuFlags, dsp::DspDispatch, entropy::msac::MsacIsa};

        fn konum_konum(
            msac: &mut MsacContext<'_>,
            cells: &mut [u16],
            pal_tmp: &mut [u8],
            pal_sz: usize,
            w4: usize,
            h4: usize,
            stride: usize,
        ) {
            let palette_mask = (1u16 << pal_sz) - 1;
            for i in 1..4 * (w4 + h4) - 1 {
                let first = i.min(w4 * 4 - 1);
                let last = i.saturating_sub(h4 * 4 - 1);
                let mut have_top = i > first;
                let mut base = first + (i - first) * stride;
                let mut j = first;
                loop {
                    let (ctx, row) =
                        palet_konum(pal_tmp, base, stride, j > 0, have_top, palette_mask);
                    let cdf_row = &mut cells[usize::from(ctx) * 8..];
                    let k = if pal_sz == 2 {
                        msac.decode_bool_adapt(cdf_row) as usize
                    } else if pal_sz <= 4 {
                        msac.decode_symbol_adapt4(cdf_row, pal_sz - 1)
                    } else {
                        msac.decode_symbol_adapt8(cdf_row, pal_sz - 1)
                    };
                    pal_tmp[base] = (row >> (8 * (k & 7))) as u8;
                    if j == last {
                        break;
                    }
                    j -= 1;
                    have_top = true;
                    base = base + stride - 1;
                }
            }
        }

        if cfg!(miri) {
            return;
        }
        let isa = DspDispatch::select(CpuFlags::detect()).msac_isa();
        // AVX2'li işlemcide SSE2 yolu da denenir.
        #[cfg(target_arch = "x86_64")]
        let sse2 = match isa {
            MsacIsa::Avx2(t, _) => MsacIsa::Sse2(t),
            _ => isa,
        };
        #[cfg(not(target_arch = "x86_64"))]
        let sse2 = isa;
        let isalar = [MsacIsa::Scalar, sse2, isa];
        let mut durum = 0x9e37_79b9_7f4a_7c15u64;
        let mut sonraki = move || {
            durum ^= durum << 13;
            durum ^= durum >> 7;
            durum ^= durum << 17;
            durum
        };
        for tur in 0..700 {
            let pal_sz = 2 + (sonraki() % 7) as usize;
            // Son turlar en büyük blokları (64 satır / sütun) da kapsar.
            let ust = if tur < 600 { 4 } else { 16 };
            let w4 = 1 + (sonraki() % ust) as usize;
            let h4 = 1 + (sonraki() % ust) as usize;
            let stride = (w4 + (sonraki() % 2) as usize) * 4;
            let veri: Vec<u8> = (0..(sonraki() % 600) as usize)
                .map(|_| sonraki() as u8)
                .collect();
            let mut cells = [0u16; 5 * 8];
            for satir in cells.as_chunks_mut::<8>().0 {
                let n = pal_sz - 1;
                for c in &mut satir[..n] {
                    *c = (1 + sonraki() % 32767) as u16;
                }
                satir[..n].sort_unstable_by(|a, b| b.cmp(a));
                satir[n] = (sonraki() % 33) as u16;
            }
            let mut pal = vec![0u8; stride * h4 * 4];
            pal[0] = (sonraki() % pal_sz as u64) as u8;
            let guncelleme_yok = tur % 7 == 0;

            let mut beklenen = (pal.clone(), cells);
            let mut ref_msac = MsacContext::init_with_isa(&veri, guncelleme_yok, MsacIsa::Scalar);
            konum_konum(
                &mut ref_msac,
                &mut beklenen.1,
                &mut beklenen.0,
                pal_sz,
                w4,
                h4,
                stride,
            );
            for &deneme_isa in &isalar {
                // AVX2 ve SSE2'de yazmaçlı çekirdek gerçekten kullanılır (yedek yola düşülmez).
                #[cfg(all(target_arch = "x86_64", not(feature = "msac-trace")))]
                if deneme_isa != MsacIsa::Scalar && pal_sz >= 3 {
                    let mut m = MsacContext::init_with_isa(&veri, guncelleme_yok, deneme_isa);
                    let (mut p, mut c) = (pal.clone(), cells);
                    let cdf = c.as_chunks_mut::<8>().0;
                    assert!(m.pal_dalga(cdf, &mut p, pal_sz, w4 * 4, h4 * 4, stride));
                    assert_eq!(p, beklenen.0, "tur {tur} {deneme_isa:?}: yazmaçlı çekirdek");
                }
                let mut m = MsacContext::init_with_isa(&veri, guncelleme_yok, deneme_isa);
                let (mut p, mut c) = (pal.clone(), cells);
                palet::indeksleri_coz(&mut m, &mut c, &mut p, pal_sz, w4 * 4, h4 * 4, stride);
                assert_eq!(p, beklenen.0, "tur {tur} {deneme_isa:?}: palet indeksleri");
                assert_eq!(c, beklenen.1, "tur {tur} {deneme_isa:?}: CDF");
                assert_eq!(
                    (m.dif(), m.rng(), m.cnt(), m.buf_pos()),
                    (
                        ref_msac.dif(),
                        ref_msac.rng(),
                        ref_msac.cnt(),
                        ref_msac.buf_pos()
                    ),
                    "tur {tur} {deneme_isa:?}: msac durumu"
                );
            }
        }
    }

    #[test]
    fn palet_siralama_yalniz_gecerli_renkleri_yazar() {
        for pal_sz in 2..=8 {
            let colors = 0..pal_sz as u8;
            for left in colors.clone() {
                for top in colors.clone() {
                    for top_left in colors.clone() {
                        let mut order = [[u8::MAX; 8]; 64];
                        let mut contexts = [0; 64];
                        order_palette(
                            &[top_left, top, left, 0],
                            2,
                            2,
                            1..=1,
                            pal_sz,
                            &mut order,
                            &mut contexts,
                        );

                        let mut expected = [0, 1, 2, 3, 4, 5, 6, 7];
                        expected[..pal_sz].sort_unstable_by_key(|&color| {
                            let score = 2 * u8::from(color == left)
                                + 2 * u8::from(color == top)
                                + u8::from(color == top_left);
                            (core::cmp::Reverse(score), color)
                        });
                        assert_eq!(order[0][..pal_sz], expected[..pal_sz]);
                        // `pal_sz` sonrası baytlar kullanılmaz (dalsız sürüm sıfır yazar).
                    }
                }
            }
        }
    }

    /// dav1d `recon_tmpl.c:831`: kroma bağlamı kroma 4x4 birimindedir.
    #[test]
    fn kroma_baglam_indeksi_kroma_biriminde() {
        assert_eq!(chroma_ctx4(5, 0), 5, "4:4:4'te kaydırma yok");
        assert_eq!(chroma_ctx4(5, 1), 2, "4:2:0/4:2:2 yatay yarı");
        assert_eq!(chroma_ctx4(0, 1), 0);
    }

    /// dav1d `recon_tmpl.c:1197-1200,1440`: 64x64 px parça (chunk) bölümlemesi
    /// bloğu **tam** örter ve parçalar çakışmaz; kroma parçaları aynı düzende
    /// `ss_hor`/`ss_ver` ile ölçeklenir (`sub_ch4`, `sub_cw4`).
    #[test]
    fn parca_bolumlemesi_luma_ve_kromayi_tam_orer() {
        let boyutlar = [
            (1usize, 1usize),
            (2, 2),
            (4, 4),
            (8, 8),
            (16, 16),
            (32, 32),
            (32, 16),
            (16, 32),
            (4, 16),
            (20, 7),
        ];
        let kromalar = [(0usize, 0usize), (1, 0), (1, 1)];
        for &(w4, h4) in &boyutlar {
            for &(ss_hor, ss_ver) in &kromalar {
                let cw4 = (w4 + ss_hor) >> ss_hor;
                let ch4 = (h4 + ss_ver) >> ss_ver;
                let mut luma = 0usize;
                let mut chroma = 0usize;
                let mut init_y = 0usize;
                while init_y < h4 {
                    let sub_h4 = h4.min(init_y + 16);
                    let sub_ch4 = ch4.min((init_y + 16) >> ss_ver);
                    let mut init_x = 0usize;
                    while init_x < w4 {
                        let sub_w4 = w4.min(init_x + 16);
                        let sub_cw4 = cw4.min((init_x + 16) >> ss_hor);
                        luma += (sub_h4 - init_y) * (sub_w4 - init_x);
                        let cy0 = init_y >> ss_ver;
                        let cx0 = init_x >> ss_hor;
                        if sub_ch4 > cy0 && sub_cw4 > cx0 {
                            chroma += (sub_ch4 - cy0) * (sub_cw4 - cx0);
                        }
                        init_x += 16;
                    }
                    init_y += 16;
                }
                assert_eq!(luma, w4 * h4, "luma kapsamı w4={w4} h4={h4}");
                assert_eq!(
                    chroma,
                    cw4 * ch4,
                    "kroma kapsamı w4={w4} h4={h4} ss=({ss_hor},{ss_ver})"
                );
            }
        }
    }

    /// dav1d `decode.c:2794,2651`: above bağlamı `sb128w * tiling.rows`
    /// kadardır; her tile satırı ayrı bölge kullanır.
    #[test]
    fn above_baglami_tile_satiri_basina_ayrilir() {
        let blocks = Blocks::new(3, 2, &Butce::sinirsiz()).expect("bağlam");
        assert_eq!(blocks.above.len(), 6);
        assert_eq!(blocks.above_pal.len(), 6);
        assert_eq!(blocks.above_pal_uv_sz.len(), 6);
    }

    /// P38 taşma sınıfı: AV1 sınırında (65 536², 16 bit, 4:4:4, 64 × 64 tile)
    /// kare düzeyi ayırma boyutları taşmadan hesaplanır. Dev kare ayrılmaz:
    /// 1 baytlık bütçe ilk düzlemde `BudgetExceeded` verir ve istenen bayt
    /// envanterdeki değere (`docs/baseline/kaynak-siniri.md`) eşittir.
    #[test]
    fn tasma_kare_ayirmalari_av1_sinirinda_dogru_boyutlu() {
        let b = Butce::yeni(Some(1), 0);
        let butce_hatasi = |requested: usize| Error::BudgetExceeded {
            requested,
            limit: 1,
        };
        let pic = PicBuf::new(65536, 65536, ChromaFormat::C444, BitDepth::Twelve, &b).err();
        #[cfg(target_pointer_width = "64")]
        // Adım 131 072 bayt 1024'ün katı: +128 küme dolgusu eklenir.
        assert_eq!(pic, Some(butce_hatasi((131_072 + 128) * 65_537 + 16)));
        #[cfg(not(target_pointer_width = "64"))]
        assert!(matches!(pic, Some(Error::SizeOverflow { .. })));
        let mut h = FrameHeader::default();
        h.tiling.cols = 64;
        h.tiling.rows = 64;
        let lf = crate::decode::loopfilter::LfFrame::new(&h, 16_384, 16_384, 0, 0, true, &b).err();
        assert_eq!(lf, Some(butce_hatasi(16_384 * 16_385 * 4)));
        let mv = RefMvs::new(65536, 65536, crate::dsp::refmvs::RefmvsDsp::SCALAR, &b).err();
        assert_eq!(mv, Some(butce_hatasi(16_384 * 16_384 * 12)));
        let bloklar = Blocks::new(512, 64, &b).err();
        assert_eq!(bloklar, Some(butce_hatasi(512 * 64 * 572)));
        // `usize` sınırında: taşma hatası, panik yok.
        for (w, h) in [
            (usize::MAX - 64, 64),
            (64, usize::MAX - 64),
            (usize::MAX / 2, 3),
        ] {
            assert!(
                matches!(
                    PicBuf::new(w, h, ChromaFormat::C420, BitDepth::Ten, &b),
                    Err(Error::SizeOverflow { .. })
                ),
                "{w}×{h}"
            );
        }
    }

    /// Toplu defter kaydı (`Butce::toplu`) kurulan tamponların gerçek baytlarına eşittir: parça
    /// listeleri tamponlarla aynı uzunluk ve öğe türündedir (Scratch, düzlemler, LF, blok
    /// bağlamı, CDEF durumu; taze kurulumda ve yeniden kullanımda).
    #[test]
    fn toplu_kayit_gercek_tampon_baytlarina_esit() {
        use crate::decode::cdef::CdefState;
        use crate::decode::loopfilter::LfFrame;
        use core::mem::size_of_val as bayt;
        for bd in [BitDepth::Eight, BitDepth::Ten] {
            let mut eski = None;
            for _ in 0..2 {
                let b = Butce::yeni(None, 0);
                let sc = Scratch::new_with_reuse(bd, eski.take(), &b).expect("Scratch");
                let gercek = bayt(&sc.edge[..])
                    + bayt(&sc.levels[..])
                    + bayt(&sc.cf[..])
                    + bayt(&sc.ac[..])
                    + bayt(&sc.pal_tmp[..])
                    + bayt(&sc.pal_idx_y[..])
                    + bayt(&sc.pal_idx_uv[..])
                    + bayt(&sc.emu_edge[..])
                    + bayt(&sc.txtp_map[..])
                    + bayt(&sc.compinter[..])
                    + bayt(&sc.seg_mask[..])
                    + bayt(&sc.interintra[..])
                    + bayt(&sc.lap[..]);
                assert_eq!(b.canli(), gercek, "Scratch {bd:?}");
                eski = Some(sc);
            }
            for chroma in [
                ChromaFormat::C420,
                ChromaFormat::Monochrome,
                ChromaFormat::C444,
            ] {
                let b = Butce::yeni(None, 0);
                let p = PicBuf::new(200, 72, chroma, bd, &b).expect("PicBuf");
                let gercek: usize = p.data.iter().map(|d| bayt(&d[..])).sum();
                assert_eq!(b.canli(), gercek, "PicBuf {bd:?} {chroma:?}");
            }
        }
        let mut h = FrameHeader::default();
        h.tiling.cols = 2;
        h.tiling.rows = 3;
        for skip_grid_fill in [false, true] {
            let b = Butce::yeni(None, 0);
            let eski = crate::decode::loopfilter::LfTamponlari::default();
            let lf = LfFrame::new_with_reuse(&h, 50, 18, 1, 1, false, eski, &b, skip_grid_fill)
                .expect("LfFrame");
            let gercek = bayt(&lf.level[..])
                + bayt(&lf.sbm[..])
                + bayt(&lf.tx_right_y[..])
                + bayt(&lf.tx_right_uv[..])
                + bayt(&lf.row_lpf_y[..])
                + bayt(&lf.row_lpf_uv[..]);
            assert_eq!(b.canli(), gercek, "LfFrame {skip_grid_fill}");
        }
        let b = Butce::yeni(None, 0);
        let bl = Blocks::new(7, 3, &b).expect("Blocks");
        let gercek = bayt(&bl.above[..]) + bayt(&bl.above_pal[..]) + bayt(&bl.above_pal_uv_sz[..]);
        assert_eq!(b.canli(), gercek, "Blocks");
        let b = Butce::yeni(None, 0);
        let cd = CdefState::new(37, 21, &b).expect("CdefState");
        assert_eq!(
            b.canli(),
            bayt(&cd.noskip[..]) + bayt(&cd.idx64[..]),
            "CdefState"
        );
    }

    /// Çalışma tamponunun (`PicBuf`) satır adımı 1024 baytın katı olmamalı
    /// (L1/L2 küme çakışması; dav1d `picture.c`): 8192 genişlik LF'de 4 kat
    /// yavaşlıyordu.
    #[test]
    fn picbuf_adimi_1024_kati_olmaz() {
        let b = Butce::yeni(None, 0);
        for (w, bd, ay, au) in [
            (8192, BitDepth::Eight, 8192 + 128, 4096 + 128),
            (4096, BitDepth::Eight, 4096 + 128, 2048 + 128),
            (512, BitDepth::Ten, 1024 + 128, 512),
            (7680, BitDepth::Eight, 7680, 3840),
            (1920, BitDepth::Eight, 1920, 960),
        ] {
            let p = PicBuf::new(w, 64, ChromaFormat::C420, bd, &b).expect("PicBuf");
            assert_eq!(p.stride[0], ay, "luma {w}");
            assert_eq!(p.stride[1], au, "kroma {w}");
            assert_ne!(p.stride[0] & 1023, 0);
            assert_ne!(p.stride[1] & 1023, 0);
            // Havuz/bütçe yardımcısı gerçek düzlem uzunluklarıyla aynı olmalı.
            let l = PicBuf::plane_byte_lens(w, 64, ChromaFormat::C420, bd).expect("uzunluk");
            for i in 0..3 {
                assert_eq!(p.data[i].len(), l[i], "düzlem {i} genişlik {w}");
            }
        }
    }

    /// Paralel karo tamponlarının (`PicBuf::fork_for_tile`) satır adımı da 1024
    /// baytın katı olmamalı: karo genişliği 1024/2048/4096/8192 olduğunda 2'nin
    /// kuvveti adım L1/L2 kümelerine çakışır (Alan W'nin çok karolu karşılığı).
    #[test]
    fn fork_for_tile_adimi_1024_kati_olmaz() {
        let b = Butce::yeni(None, 0);
        for bd in [BitDepth::Eight, BitDepth::Ten] {
            for (kol, ss) in [(ChromaFormat::C420, 1usize), (ChromaFormat::C444, 0)] {
                let p = PicBuf::new(8192, 64, kol, bd, &b).expect("PicBuf");
                for w in [1024usize, 2048, 4096, 8192] {
                    let t = p.fork_for_tile(0, 16, 0, w / 4, false).expect("karo");
                    assert_ne!(t.stride[0] & 1023, 0, "luma karo {w} bd {bd:?}");
                    assert_ne!(t.stride[1] & 1023, 0, "kroma karo {w} bd {bd:?} ss {ss}");
                    assert!(t.stride[0] >= w * bd.bytes_per_sample());
                    // Düzlem uzunluğu en son satırı (+ kuyruk) kapsar.
                    assert!(t.data[0].len() >= t.stride[0] * 128);
                }
            }
        }
    }

    /// dav1d `decode.c:281`: tek üst örnek özel yolu `(unsigned) masks[0] == 1`
    /// (yalnız alt 32 bit) ve `!(masks[1] >> 32)`. Sağ-üst örnek (bit 32)
    /// özel yolu **kapatmaz**; sol-üst örnek kapatır.
    #[test]
    fn warp_tek_ust_ornek_kontrolu_alt_32_bit() {
        // Sağ-üst bit set: dav1d özel yola girer.
        assert!(warp_uses_single_top_sample(&[0x1_0000_0001, 1]));
        // Yalnız alt örnek: özel yol.
        assert!(warp_uses_single_top_sample(&[1, 0]));
        // Sol-üst örnek var: özel yol değil.
        assert!(!warp_uses_single_top_sample(&[1, 1 << 32]));
        // Alt 32 bit 1 değil: genel yol.
        assert!(!warp_uses_single_top_sample(&[2, 0]));
        assert!(!warp_uses_single_top_sample(&[0, 0]));
        // Yalnız bit 32: alt 32 bit 0 → genel yol.
        assert!(!warp_uses_single_top_sample(&[1 << 32, 0]));
    }

    /// dav1d `decode.c:315-329` örnek seçim döngüsü. Uygulama notu:
    /// `np = 4`, `mvd = [-1, -1, geçerli, geçerli]` → dav1d sonucu
    /// `[p3, p2, …]` (her yer değiştirmeden sonra `i++`, `j--`).
    #[test]
    fn warp_ornek_secimi_dav1d_dongusu() {
        let mut pts = noktalar();
        let mut mvd = [-1, -1, 7, 9, 0, 0, 0, 0];
        select_warp_samples(&mut pts, 4, 2, &mut mvd);
        assert_eq!(pts[0], nokta(3), "ilk eşik dışı örnek p3 ile değişir");
        assert_eq!(pts[1], nokta(2), "ikinci eşik dışı örnek p2 ile değişir");
        assert!(mvd[0] != -1 && mvd[1] != -1);
    }

    /// Bütün `mvd` desenleri: `i`/`j` çakışmaz, `usize` taşmaz, seçilen
    /// `ret` örnek tam olarak geçerli örneklerin kümesidir.
    #[test]
    fn warp_ornek_secimi_butun_desenler() {
        for np in 1..=8usize {
            for bits in 0u32..(1u32 << np) {
                let mut pts = noktalar();
                let mut mvd = [0i32; 8];
                let mut gecerli = Vec::new();
                for (i, m) in mvd.iter_mut().enumerate().take(np) {
                    if bits & (1 << i) != 0 {
                        *m = -1;
                    } else {
                        *m = i as i32;
                        gecerli.push(nokta(i));
                    }
                }
                if gecerli.is_empty() {
                    continue;
                }
                select_warp_samples(&mut pts, np, gecerli.len(), &mut mvd);
                for (i, p) in pts.iter().take(gecerli.len()).enumerate() {
                    assert!(mvd[i] != -1, "np={np} bits={bits} i={i} geçersiz");
                    assert!(
                        gecerli.contains(p),
                        "np={np} bits={bits} i={i} seçilen örnek kaynak kümede değil"
                    );
                }
                let mut secilen: Vec<_> = pts.iter().take(gecerli.len()).copied().collect();
                secilen.sort_unstable();
                let mut beklenen = gecerli.clone();
                beklenen.sort_unstable();
                assert_eq!(secilen, beklenen, "np={np} bits={bits}");
            }
        }
    }

    fn nokta(i: usize) -> [[i32; 2]; 2] {
        [[i as i32, 10 + i as i32], [100 + i as i32, 200 + i as i32]]
    }

    /// dav1d `decode.c:3618-3672`: kare segment haritası başlangıcının üç
    /// dalı — güncelleme (sıfırdan yeni harita), **devir** (önceki harita
    /// paylaşılır) ve önceki harita yoksa sıfırlanmış yeni harita.
    ///
    /// Devir dalı aynı zamanda referans yuvasına yazılan haritayı belirler
    /// (`:3690-3693`): `Dec::new` bu baytları `DecodedFrame.segmap` ve
    /// `RefFrame.segmap` üzerinden sonraki kareye taşır.
    #[test]
    fn segment_haritasi_devri_dav1d_dallari() {
        let prev = [0u8, 1, 2, 3, 4, 5, 6, 0];

        // Dal 1: update_map=1 → önceki harita kullanılmaz; yeni harita sıfır
        // başlar ve `decode_b` doldurur.
        let mut guncelle = FrameHeader::default();
        guncelle.segmentation.enabled = true;
        guncelle.segmentation.update_map = true;
        let m = init_segmap(&guncelle, 4, 2, Some(&prev), &Butce::sinirsiz()).expect("harita");
        assert_eq!(m, [0u8; 8], "update_map=1: önceki harita devralınmaz");

        // Dal 2: update_map=0 ve önceki harita var → harita **paylaşılır**.
        let mut devir = FrameHeader::default();
        devir.segmentation.enabled = true;
        devir.segmentation.update_map = false;
        let m = init_segmap(&devir, 4, 2, Some(&prev), &Butce::sinirsiz()).expect("harita");
        assert_eq!(m, prev, "update_map=0: önceki harita birebir devralınır");

        // Dal 3: update_map=0 ve önceki harita yok → sıfırlanmış yeni harita.
        let m = init_segmap(&devir, 4, 2, None, &Butce::sinirsiz()).expect("harita");
        assert_eq!(m, [0u8; 8], "önceki harita yok: sıfır harita");

        // Segmentasyon kapalı: dav1d `cur_segmap = NULL`; Rust sıfır vektör
        // saklar (yuva boyut denetimi devri engeller).
        let mut kapali = FrameHeader::default();
        kapali.segmentation.enabled = false;
        let m = init_segmap(&kapali, 4, 2, Some(&prev), &Butce::sinirsiz()).expect("harita");
        assert_eq!(m, [0u8; 8], "segmentasyon kapalı: harita yok");

        // Kare yüksekliği dolgusu: devralınan bölgenin dışı sıfır kalır.
        let m = init_segmap(&devir, 4, 3, Some(&prev), &Butce::sinirsiz()).expect("harita");
        assert_eq!(&m[..8], &prev[..], "devralınan bölge");
        assert_eq!(&m[8..], &[0u8; 4], "dolgu sıfır");
    }

    /// `get_prev_frame_segid` (`decode.c:489-505`): blok üzerindeki en küçük
    /// segment kimliği; sıfır görüldüğünde erken çıkış, taşma yok.
    #[test]
    fn onceki_kare_segment_kimligi_blok_minimumu() {
        // Satır adımı 4; blok (0,0) 2×2 4x4 birim.
        let map: Vec<u8> = vec![
            7, 7, 7, 7, //
            7, 3, 7, 7, //
            7, 7, 7, 7, //
            7, 7, 7, 7,
        ];
        assert_eq!(
            prev_segid_in_map(&map, 4, 0, 0, 2, 2),
            3,
            "blok içi minimum"
        );
        assert_eq!(
            prev_segid_in_map(&map, 4, 0, 2, 2, 2),
            7,
            "blok sınırı dışına taşmaz"
        );
        assert_eq!(
            prev_segid_in_map(&[0; 16], 4, 0, 0, 4, 4),
            0,
            "sıfır kimlik"
        );
    }

    fn noktalar() -> [[[i32; 2]; 2]; 8] {
        let mut pts = [[[0i32; 2]; 2]; 8];
        for (i, p) in pts.iter_mut().enumerate() {
            *p = nokta(i);
        }
        pts
    }

    /// Intrabc doğrudan kopyası `emu_edge` + bilinear `put` yoluyla aynı düzlemi üretir; pencereyi
    /// aşan, hedefle çakışan ve kesirli konumlar tamponlu yola düşer.
    #[test]
    fn intrabc_dogrudan_kopya_tamponlu_yolla_ayni() {
        for hbd in [0u8, 1] {
            let butce = Butce::sinirsiz();
            let seq = SequenceHeader {
                layout: crate::bitstream::seq_header::PixelLayout::I420,
                hbd,
                ..SequenceHeader::default()
            };
            let mut hdr = FrameHeader {
                width: [512, 512],
                height: 512,
                allow_intrabc: true,
                ..FrameHeader::default()
            };
            hdr.tiling.cols = 2;
            hdr.tiling.rows = 2;
            hdr.tiling.col_start_sb[1] = 4;
            hdr.tiling.col_start_sb[2] = 8;
            hdr.tiling.row_start_sb[1] = 4;
            hdr.tiling.row_start_sb[2] = 8;
            let dsp = DspDispatch::select(crate::cpu::CpuFlags::NONE);
            let refs: [Option<Arc<RefFrame>>; 8] = Default::default();
            let mut work_bufs = WorkFrameBufs::default();
            let buf_pool = DecodeBufPool::new(1);
            let mut dec_yeri = None;
            let dec = Dec::new(
                &mut dec_yeri,
                &seq,
                &hdr,
                &dsp,
                &refs,
                None,
                &mut work_bufs,
                &buf_pool,
                &butce,
                false,
                false,
                None,
                None,
                false,
                None,
            )
            .expect("Dec::new");
            // Sağ-alt karo: pencerenin sol ve üst sınırı sıfır değildir.
            let karo = dec
                .pic
                .fork_for_tile(64, 128, 64, 128, true)
                .expect("fork_for_tile");
            dec.pic = karo;

            let bd = dec.bd;
            let bpp = bd.bytes_per_sample();
            let bmax = bd.max_sample() as u16;
            let mut durum = 0x1234_5678_9abc_def0u64;
            for duzlem in &mut dec.pic.data {
                for b in duzlem.chunks_exact_mut(bpp) {
                    durum = durum
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    let v = ((durum >> 33) as u16) & bmax;
                    b.copy_from_slice(&v.to_le_bytes()[..bpp]);
                }
            }

            // Luma 4×4 birimi; çift olduğundan kromada da aynı değer kullanılır.
            let blok = 94usize;
            for plane in 0..3 {
                let ss = usize::from(plane != 0);
                let mul = 4usize >> ss;
                let (x0, y0) = (blok * mul, blok * mul);
                let (xb, yb) = (dec.pic.x_base[plane], dec.pic.y_base[plane]);
                let (w, h) = (512usize >> ss, 512usize >> ss);
                for pw in [4usize, 8, 16, 32, 64] {
                    for ph in [4usize, 8, 16, 32, 64] {
                        let mut durumlar = vec![
                            (xb, yb, 0, 0),
                            (xb - 1, yb, 0, 0),
                            (xb, yb - 1, 0, 0),
                            (w - pw, yb, 0, 0),
                            (w - pw + 1, yb, 0, 0),
                            (xb, h - ph, 0, 0),
                            (xb, h - ph + 1, 0, 0),
                            (w - pw, h - ph, 0, 0),
                            (x0 - pw, y0, 0, 0),
                            (x0 - pw + 1, y0, 0, 0),
                            (x0, y0 - ph, 0, 0),
                            (x0, y0 - ph + 1, 0, 0),
                            (x0 + pw, y0, 0, 0),
                            (x0 + pw - 1, y0, 0, 0),
                            (x0, y0 + ph, 0, 0),
                            (x0, y0 + ph - 1, 0, 0),
                        ];
                        if plane != 0 {
                            durumlar.extend([(xb, yb, 8, 0), (xb, yb, 0, 8), (xb, yb, 8, 8)]);
                        }
                        for (sx, sy, kx, ky) in durumlar {
                            let ad = format!(
                                "hbd={hbd} düzlem={plane} {pw}x{ph} kaynak=({sx},{sy}) kesir=({kx},{ky})"
                            );
                            let ayrik =
                                sx + pw <= x0 || sx >= x0 + pw || sy + ph <= y0 || sy >= y0 + ph;
                            let dogrudan = kx == 0
                                && ky == 0
                                && ayrik
                                && sx >= xb
                                && sy >= yb
                                && sx + pw <= w
                                && sy + ph <= h;

                            let stride = dec.pic.stride[plane];
                            let dst_off = dec.pic.off(plane, x0, y0);
                            let mut beklenen = dec.pic.data[plane].clone();
                            let mut tampon = vec![0u8; dec.scratch.emu_edge.len()];
                            let mc = dec.bdsp.mc();
                            (mc.emu_edge)(
                                pw + 7,
                                ph + 7,
                                w - xb,
                                h - yb,
                                sx as i32 - 3 - xb as i32,
                                sy as i32 - 3 - yb as i32,
                                &mut tampon,
                                192 * bpp,
                                &dec.pic.data[plane],
                                stride,
                                bd,
                                bmax,
                            );
                            (mc.mc[9])(
                                &mut beklenen[dst_off..],
                                stride,
                                &tampon,
                                192 * bpp,
                                pw,
                                ph,
                                kx as u8,
                                ky as u8,
                                bd,
                                bmax,
                            );

                            let eski = dec.pic.data[plane].clone();
                            let mv = Mv {
                                x: (((sx as i32 - x0 as i32) << (3 + ss)) + kx) as i16,
                                y: (((sy as i32 - y0 as i32) << (3 + ss)) + ky) as i16,
                            };
                            dec.scratch.emu_edge.fill(0xEE);
                            dec.intrabc_mc_plane(plane, pw / mul, ph / mul, blok, blok, mv);
                            assert!(dec.pic.data[plane] == beklenen, "{ad}: çıktı farklı");
                            // Doğrudan yol emu tamponuna dokunmaz.
                            assert_eq!(
                                dec.scratch.emu_edge.iter().all(|&b| b == 0xEE),
                                dogrudan,
                                "{ad}: yanlış yol"
                            );
                            dec.pic.data[plane] = eski;
                        }
                    }
                }
            }
        }
    }

    /// Düzlem içi kopya tampona sığmayan aralıkta hiçbir şey yazmaz.
    #[test]
    fn duzlem_ici_kopya_sigmayan_aralikta_yazmaz() {
        let ilk: Vec<u8> = (0..=255u8).collect();
        for genislik in [4usize, 8, 12, 16, 32] {
            // Stride 64, 3 satır: son baytın hemen ardı tamponun sonu.
            let sinir = ilk.len() - (2 * 64 + genislik);
            for (src, dst) in [(sinir + 1, 0), (0, sinir + 1)] {
                let mut d = ilk.clone();
                assert!(!duzlem_ici_kopya(&mut d, src, dst, 64, genislik, 3));
                assert_eq!(d, ilk, "genişlik {genislik}");
            }
            let mut d = ilk.clone();
            assert!(duzlem_ici_kopya(&mut d, 0, sinir, 64, genislik, 3));
            let mut beklenen = ilk.clone();
            for r in 0..3 {
                beklenen.copy_within(r * 64..r * 64 + genislik, sinir + r * 64);
            }
            assert_eq!(d, beklenen, "genişlik {genislik}");
        }
    }

    #[test]
    fn cok_karolu_intrabc_ust_sol_karo_sinirinda_paniklemez() {
        let butce = Butce::sinirsiz();
        let seq = SequenceHeader::default();
        let mut hdr = FrameHeader {
            width: [256, 256],
            height: 256,
            allow_intrabc: true,
            ..FrameHeader::default()
        };
        hdr.tiling.cols = 2;
        hdr.tiling.rows = 2;
        hdr.tiling.col_start_sb[0] = 0;
        hdr.tiling.col_start_sb[1] = 2;
        hdr.tiling.col_start_sb[2] = 4;
        hdr.tiling.row_start_sb[0] = 0;
        hdr.tiling.row_start_sb[1] = 2;
        hdr.tiling.row_start_sb[2] = 4;
        let dsp = DspDispatch::select(crate::cpu::CpuFlags::NONE);
        let refs: [Option<Arc<RefFrame>>; 8] = Default::default();
        let mut work_bufs = WorkFrameBufs::default();
        let buf_pool = DecodeBufPool::new(1);

        let mut dec_yeri = None;
        let dec = Dec::new(
            &mut dec_yeri,
            &seq,
            &hdr,
            &dsp,
            &refs,
            None,
            &mut work_bufs,
            &buf_pool,
            &butce,
            false,
            false,
            None,
            None,
            false,
            None,
        )
        .expect("Dec::new");

        // Üst-sol karo: `[0..32) × [0..32)` 4×4 blok (`128 × 128` luma piksel, tam kare `256 × 256`).
        let mut tile_pic = dec
            .pic
            .fork_for_tile(0, 32, 0, 32, true)
            .expect("fork_for_tile");
        for (i, b) in tile_pic.data[0].iter_mut().enumerate() {
            *b = (i & 0xFF) as u8;
        }
        assert_eq!(tile_pic.alloc_w, 128);
        assert_eq!(tile_pic.alloc_h, 128);
        dec.pic = tile_pic;

        // Karonun sağ-alt sınırındaki (`bx = 28, by = 28`, `bw4 = 4, bh4 = 4` -> `x = 112..128, y = 112..128`)
        // bir blokta sol-üst komşudan (`mv = (-64, -64)` -> `(-8, -8)` piksel) IntraBC kopyası:
        // `alloc_w`/`alloc_h` düzeltmesi olmadan `emu_edge` tam kare boyutunu (`256×256`) varsayıp
        // `128×128` karo tamponunun dışına çıkarak paniklerdi.
        dec.bx = 28;
        dec.by = 28;
        dec.intrabc_mc_plane(0, 28, 28, 4, 4, Mv { x: -64, y: -64 });
        if dec.has_chroma {
            dec.intrabc_mc_plane(1, 28, 28, 4, 4, Mv { x: -64, y: -64 });
            dec.intrabc_mc_plane(2, 28, 28, 4, 4, Mv { x: -64, y: -64 });
        }
    }
}
