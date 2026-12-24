//! Kare bağlamı / görev bağlamı ayrımı (M4-D, K4 adım 2 §7.1).
//!
//! [`Dec`], bir karo × SB satırı görevini yürüten iş parçacığının çalışma görünümüdür ve dört
//! parçadan kurulur ([`Dec::kur`]), görev bitince parçalarına ayrılır ([`Dec::ayir`]):
//!
//! | parça | dav1d | ömür | paylaşım |
//! |---|---|---|---|
//! | [`KareBaglami`] (+ [`KareSabit`], sahipli biçimi [`KareOrtak`]) | `Dav1dFrameContext` salt okunur kısmı | kare | paylaşılan, salt okunur (`Sync`) |
//! | [`GorevBaglami`] | `Dav1dTaskContext` (`scratch`) | işçi (kareler arası yeniden kullanılır) | sahipli |
//! | [`KareHedefleri`] | `f->cur`, `f->a`, `f->lf`, `f->frame_thread`, `f->mvs` yazım hedefleri | karo / kare | adım 2'de jetonlu pencereler |
//! | [`McDurum`] | `f->refp`, `f->svc`, `t->frame_thread` bekleme durumu | görev | kopya |
//!
//! Blok düzeyi kod `Dec`'in düz alanlarına doğrudan erişir (`self.hdr`, `self.pic`, `self.bx`);
//! ayrım yalnız kurulum ve sökme noktalarındadır, gövdeler değişmez. Görev durumu (karo
//! sınırları, `last_qidx`/`dq`, `last_delta_lf`/`lflvl`, `lr_ref`) [`super::sb_dongusu`] içindeki
//! `KaroDurumu`'dan satır başında yüklenir; `kur` onları kare varsayılanlarıyla başlatır.

#![forbid(unsafe_code)]

use super::*;
use crate::decode::loopfilter::LfLvlAll;
use core::sync::atomic::AtomicBool;

/// `decode_coefs` sabitleri tablosu, `[seg_id][plane]`: başlık alanları ve karenin dequant
/// değerleri. Dequant karo içinde değişirse [`Dec::dq_koy`] yeniler.
fn katsayi_env_tablosu(hdr: &FrameHeader, s: &KareSabit) -> [[CoefEnv; 3]; 8] {
    let seg = &hdr.segmentation;
    let quant = &hdr.quant;
    let qm = if quant.qm {
        [quant.qm_y, quant.qm_u, quant.qm_v]
    } else {
        [QM_YOK; 3]
    };
    core::array::from_fn(|seg_id| {
        core::array::from_fn(|plane| CoefEnv {
            lossless: seg.lossless[seg_id],
            reduced_txtp: hdr.reduced_txtp_set,
            seg_qidx: seg.qidx[seg_id],
            bit_depth: s.bd,
            ss_ver: s.ss_ver != 0,
            ss_hor: s.ss_hor != 0,
            inter: false,
            txtp_hint: 0,
            dq: s.frame_dq[seg_id][plane],
            qm_level: qm[plane],
        })
    })
}

/// Kare boyunca değişmeyen türetilmiş değerler (dav1d `f->` sabitleri): kopyalanır, kilitsiz
/// paylaşılır.
#[derive(Clone, Copy)]
pub(super) struct KareSabit {
    pub(super) bd: BitDepth,
    pub(super) chroma: ChromaFormat,
    pub(super) ss_hor: usize,
    pub(super) ss_ver: usize,
    pub(super) has_chroma: bool,
    pub(super) bw: usize,
    pub(super) bh: usize,
    pub(super) w4: usize,
    pub(super) h4: usize,
    pub(super) sb128: bool,
    pub(super) sb_shift: u32,
    pub(super) sb_step: usize,
    /// Bellek sınırı yokken bant tamponları sanal aşırı kapasiteyle ayrılır ([`super::iki_gecis`]).
    pub(super) bant_asiri: bool,
    pub(super) sb128w: usize,
    pub(super) frame_lflvl: LfLvlAll,
    pub(super) frame_dq: [[[u16; 2]; 3]; 8],
    pub(super) frame_segmap_stride: usize,
    pub(super) frame_no: u32,
    pub(super) refpoc: [u8; 7],
    pub(super) refrefpoc: [[u8; 7]; 7],
    pub(super) svc: [[ScalableMotionParams; 2]; 7],
    pub(super) gmv_warp_allowed: [bool; 7],
    pub(super) gmv_warp: [[i16; 4]; 7],
    pub(super) jnt_weights: [[u8; 7]; 7],
    pub(super) sb128_frame: bool,
    pub(super) multi_tile_frame: bool,
    pub(super) segmentation_frame: bool,
    pub(super) qmatrix_frame: bool,
    pub(super) strict_std_compliance: bool,
}

/// Kare bağlamı: başlıklar, DSP tablosu, referanslar ve kare sabitleri (salt okunur görünüm).
#[derive(Clone)]
pub(super) struct KareBaglami<'a> {
    pub(super) seq: &'a SequenceHeader,
    pub(super) hdr: &'a FrameHeader,
    pub(super) dsp: &'a DspDispatch,
    pub(super) refs: &'a [Option<Arc<RefFrame>>; 8],
    /// `f->prev_segmap` (birincil referanstan, boyut uyuyorsa).
    pub(super) prev_segmap: Option<Arc<Vec<u8>>>,
    /// Çözücü iptal bayrağı.
    pub(super) cancel: Option<&'a AtomicBool>,
    pub(super) sabit: KareSabit,
}

/// [`KareBaglami`]'nın sahipli biçimi: iş parçacıkları arasında `Arc` ile paylaşılır (görev
/// kapanışları `'static`tir).
pub(super) struct KareOrtak {
    pub(super) seq: SequenceHeader,
    pub(super) hdr: FrameHeader,
    pub(super) dsp: DspDispatch,
    pub(super) refs: [Option<Arc<RefFrame>>; 8],
    pub(super) prev_segmap: Option<Arc<Vec<u8>>>,
    pub(super) cancel: Option<Arc<AtomicBool>>,
    pub(super) sabit: KareSabit,
}

impl KareOrtak {
    /// Ödünç görünüm.
    pub(super) fn baglam(&self) -> KareBaglami<'_> {
        KareBaglami {
            seq: &self.seq,
            hdr: &self.hdr,
            dsp: &self.dsp,
            refs: &self.refs,
            prev_segmap: self.prev_segmap.as_ref().map(Arc::clone),
            cancel: self.cancel.as_deref(),
            sabit: self.sabit,
        }
    }
}

/// Görev bağlamı: işçi başına sahipli karıştırma tamponları (dav1d `Dav1dTaskContext`);
/// kareler ve görevler arasında yeniden kullanılır.
pub(super) struct GorevBaglami {
    pub(super) scratch: Scratch,
}

/// Görevin yazdığı kare hedefleri (piksel düzlemleri, blok bağlamları, süzgeç girdileri, segment
/// haritası, MV ızgarası) ve görev sayaçları. Blok bağlamları karoyla gider: üst bağlam (`f->a`)
/// karonun sütunlarına aittir; sol bağlam (`t->l`) her SB satırı başında sıfırlanır.
pub(super) struct KareHedefleri {
    pub(super) pic: PicBuf,
    pub(super) blocks: Blocks,
    pub(super) lf: Option<crate::decode::loopfilter::LfFrame>,
    pub(super) cdef_state: crate::decode::cdef::CdefState,
    pub(super) lr: Option<crate::decode::lr::LrState>,
    pub(super) lr_counts: crate::decode::lr::LrSyntaxCounts,
    pub(super) segmap: Vec<u8>,
    pub(super) segmap_stride: usize,
    pub(super) segmap_x_base: usize,
    pub(super) segmap_y_base: usize,
    pub(super) refmvs: RefMvs,
    pub(super) tools: ToolCounts,
}

/// Referans MC geometrisi ve ilerlemeli referans bekleme durumu (görev başına kopya).
#[derive(Clone, Copy)]
pub(super) struct McDurum<'a> {
    pub(super) geo: [[McGeo<'a>; 3]; 7],
    pub(super) avail: [[i32; 3]; 7],
    pub(super) ilerlemeli: bool,
}

impl<'a> McDurum<'a> {
    /// Referans yok (intra kare).
    pub(super) const BOS: Self = Self {
        geo: [[McGeo::BOS; 3]; 7],
        avail: [[i32::MAX; 3]; 7],
        ilerlemeli: false,
    };

    /// Kare bağlamının referanslarından (şu anki yayın anlık görüntüsüyle).
    pub(super) fn kur(kare: &KareBaglami<'a>) -> Self {
        let (geo, avail) = mc_geo_kur(
            kare.refs,
            &kare.hdr.refidx,
            &kare.sabit.svc,
            kare.sabit.ss_hor,
            kare.sabit.ss_ver,
        );
        Self {
            geo,
            avail,
            ilerlemeli: mc_avail_ilerlemeli(&avail),
        }
    }
}

impl<'a> Dec<'a> {
    /// Görev görünümünü parçalarından kurar; görev durumu kare varsayılanlarıyla başlar.
    #[inline(always)]
    pub(super) fn kur(
        kare: KareBaglami<'a>,
        gorev: GorevBaglami,
        hedef: KareHedefleri,
        mc: McDurum<'a>,
    ) -> Self {
        let KareBaglami {
            seq,
            hdr,
            dsp,
            refs,
            prev_segmap,
            cancel,
            sabit: s,
        } = kare;
        let GorevBaglami { scratch } = gorev;
        let KareHedefleri {
            pic,
            blocks,
            lf,
            cdef_state,
            lr,
            lr_counts,
            segmap,
            segmap_stride,
            segmap_x_base,
            segmap_y_base,
            refmvs,
            tools,
        } = hedef;
        Self {
            seq,
            hdr,
            dsp,
            bdsp: dsp.for_bit_depth(s.bd),
            bd: s.bd,
            chroma: s.chroma,
            ss_hor: s.ss_hor,
            ss_ver: s.ss_ver,
            has_chroma: s.has_chroma,
            bw: s.bw,
            bh: s.bh,
            w4: s.w4,
            h4: s.h4,
            sb128: s.sb128,
            sb_shift: s.sb_shift,
            sb_step: s.sb_step,
            bant_asiri: s.bant_asiri,
            pic,
            blocks,
            above_base: 0,
            sb128w: s.sb128w,
            bx: 0,
            by: 0,
            col_start: 0,
            col_end: 0,
            row_start: 0,
            row_end: 0,
            last_qidx: i32::from(hdr.quant.yac),
            last_delta_lf: [0; 4],
            frame_lflvl: s.frame_lflvl,
            lflvl: s.frame_lflvl,
            lf,
            cdef_state,
            lr,
            lr_counts,
            dq: s.frame_dq,
            frame_dq: s.frame_dq,
            katsayi_env: katsayi_env_tablosu(hdr, &s),
            kenar: [KenarSabit::bos(s.bd); 2],
            cdef_idx: [-1; 4],
            scratch,
            segmap,
            segmap_stride,
            segmap_x_base,
            segmap_y_base,
            frame_segmap_stride: s.frame_segmap_stride,
            pal: [[0u16; 8]; 3],
            frame_no: s.frame_no,
            refmvs,
            refs,
            prev_segmap,
            refpoc: s.refpoc,
            refrefpoc: s.refrefpoc,
            tl_4x4_filter: 0,
            pass: 0,
            tape: None,
            svc: s.svc,
            mc_geo: mc.geo,
            mc_avail: mc.avail,
            ilerlemeli_ref: mc.ilerlemeli,
            cancel,
            gmv_warp_allowed: s.gmv_warp_allowed,
            gmv_warp: s.gmv_warp,
            jnt_weights: s.jnt_weights,
            tools,
            sb128_frame: s.sb128_frame,
            multi_tile_frame: s.multi_tile_frame,
            segmentation_frame: s.segmentation_frame,
            qmatrix_frame: s.qmatrix_frame,
            strict_std_compliance: s.strict_std_compliance,
        }
    }

    /// Kare sabitleri (kare kurulumu bittikten sonra; görevlere paylaştırmak için).
    pub(super) fn kare_sabit(&self) -> KareSabit {
        KareSabit {
            bd: self.bd,
            chroma: self.chroma,
            ss_hor: self.ss_hor,
            ss_ver: self.ss_ver,
            has_chroma: self.has_chroma,
            bw: self.bw,
            bh: self.bh,
            w4: self.w4,
            h4: self.h4,
            sb128: self.sb128,
            sb_shift: self.sb_shift,
            sb_step: self.sb_step,
            bant_asiri: self.bant_asiri,
            sb128w: self.sb128w,
            frame_lflvl: self.frame_lflvl,
            frame_dq: self.frame_dq,
            frame_segmap_stride: self.frame_segmap_stride,
            frame_no: self.frame_no,
            refpoc: self.refpoc,
            refrefpoc: self.refrefpoc,
            svc: self.svc,
            gmv_warp_allowed: self.gmv_warp_allowed,
            gmv_warp: self.gmv_warp,
            jnt_weights: self.jnt_weights,
            sb128_frame: self.sb128_frame,
            multi_tile_frame: self.multi_tile_frame,
            segmentation_frame: self.segmentation_frame,
            qmatrix_frame: self.qmatrix_frame,
            strict_std_compliance: self.strict_std_compliance,
        }
    }

    /// Görev görünümünü sökerek görev bağlamını ve hedefleri geri verir.
    pub(super) fn ayir(self) -> (GorevBaglami, KareHedefleri) {
        let Dec {
            pic,
            blocks,
            lf,
            cdef_state,
            lr,
            lr_counts,
            scratch,
            segmap,
            segmap_stride,
            segmap_x_base,
            segmap_y_base,
            refmvs,
            tools,
            ..
        } = self;
        (
            GorevBaglami { scratch },
            KareHedefleri {
                pic,
                blocks,
                lf,
                cdef_state,
                lr,
                lr_counts,
                segmap,
                segmap_stride,
                segmap_x_base,
                segmap_y_base,
                refmvs,
                tools,
            },
        )
    }
}

// Kare bağlamı iş parçacıkları arasında paylaşılır, görev bağlamı ve hedefler taşınır.
const _: fn() = || {
    fn sync<T: Sync + Send>() {}
    fn send<T: Send>() {}
    sync::<KareOrtak>();
    sync::<KareBaglami<'static>>();
    send::<GorevBaglami>();
    send::<KareHedefleri>();
    send::<McDurum<'static>>();
};
