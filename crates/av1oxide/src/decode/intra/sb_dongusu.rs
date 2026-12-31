//! Sürdürülebilir karo × SB satırı birimi ve tek iş parçacıklı kare düzeni (M4-D, K4 adım 1).
//!
//! ## Birim: [`KaroDurumu`] (dav1d `Dav1dTileState`)
//!
//! Bir karonun SB satırları arasında süren çözüm durumu (MSAC, CDF, `last_qidx`/`dq`,
//! `last_delta_lf`/`lflvl`, `lr_ref`, karo sınırları ve sıradaki SB satırı) yığından çıkarılıp
//! sahipli bir değere taşınmıştır. [`Dec`] görev bağlamıdır (dav1d `Dav1dTaskContext`): bir SB
//! satırı çözülürken karo durumu `Dec`'e yüklenir, satır sonunda geri yazılır; bir sonraki çağrı
//! kaldığı yerden sürer. Değer `Send`'dir: K4 adım 2'de görev kuyruğu karo × SB satırı
//! görevlerini iş parçacıkları arasında bununla taşıyacak.
//!
//! Satır başına yeniden kurulan durum (sol blok bağlamı, sol palet, `cdef_idx`, refmvs karo
//! satırı penceresi) dav1d'de de her `dav1d_decode_tile_sbrow` başında sıfırlanır; karo
//! durumuna girmez.
//!
//! ## ST kare düzeni (dav1d `dav1d_decode_frame_main`, `decode.c:3242`)
//!
//! ```text
//! her karo satırı r: her karo sütunu c için KaroDurumu(r, c) kurulur
//!   her SB satırı s:
//!     tmvs yükle(s)                         (load_tmvs: 16 satırlık pencere başında)
//!     her karo sütunu c: KaroDurumu(r, c) ile SB satırı s'yi çöz
//!     tmvs kaydet(s)                        (save_tmvs, yalnız kaydedilen inter karede)
//!     süzgeç adımı(s − 1)                   (LF → LR yedeği → CDEF → LR)
//!   karo sonu: izleyen bit denetimi, sonraki karo satırının LF üst bağlamı, kare sonu CDF'si
//! süzgeç adımı(sbh − 1)
//! ```
//!
//! Süzgeç adımı `k`, SB satırı boru hattı tüketicisinin (`decode::sbpipe`, `satir_suz_ve_sonrasi`)
//! sırasıyla aynıdır: `LF(k)` → şerit sınırı yedeği (`k`) → CDEF bantları `[8k − 1, 8k + 7)`
//! (son satırda kalan hepsi) → `LR(k)` (pencere `[64k − 8, 64k + 56)`). Kare sonu süzgeç
//! sırasıyla bit düzeyinde aynıdır (gerekçe `decode::sbpipe` başındaki doğruluk notlarında).
//!
//! ### Neden bir SB satırı gecikme
//!
//! `s` satırının intra tahmini `s − 1`in son piksel satırını **süzülmemiş** okur (üst, sol üst
//! ve sağ üst kenar). dav1d bunun için `backup_ipred_edge` yedeği tutar; burada tahmin kodu
//! düzlemden okumayı sürdürür ve süzgeç adımı bir satır geride koşar: adım(`s − 1`) yalnız
//! `s − 1` ve üstündeki satırları değiştirir (`LF(s − 1)`: `[64(s − 1) − 7, 64s)`, CDEF:
//! `[64(s − 1) − 8, 64s − 8)`, LR: `[64(s − 1) − 8, 64s − 8)`), `s`yi okumaz (CDEF bandının
//! altındaki iki satır ve LR şerit sınırı satırları `s − 1` içindedir). `s` çözülmüştür;
//! `s + 1`in okuyacağı `s`nin son satırına adım(`s`) dokunur ve o `s + 1` çözüldükten sonra
//! koşar.
//!
//! ### Süzgeç yerleşimi kipleri (`AV1OXIDE_M4D`)
//!
//! Varsayılan otomatiktir: kare [`IC_ICE_ESIK_BAYT`] ya da daha büyükse kip `1`, değilse kapalı
//! (`0`: karo karo çözüm, kare sonu süzgeçleri).
//!
//! * `1` gecikmeli (yukarıdaki düzen).
//! * `2` hemen: adım(`s`) satır `s`nin hemen ardından; `s`nin süzülmemiş son piksel satırı
//!   yedeklenir ve `s + 1` çözülürken düzlemde o durur, sonra süzülmüş hâli geri konur
//!   (dav1d `backup_ipred_edge` karşılığı, satır başına iki takas).
//! * `3` kare sonu: yalnız çözüm düzeni (karo × SB satırı, satır başına tmvs); süzgeçler eski
//!   kare sonu yolunda koşar. Ölçümler [`IC_ICE_ESIK_BAYT`]'ta.
//!
//! Kapsam (bu adım): havuz paralel değil (`n_threads == 1`), superres yok, bütçe sınırı yok,
//! tanılama izleri kapalı, iki geçiş kapalı. MT yolu değişmez.

#![forbid(unsafe_code)]

use super::*;
use crate::decode::cdef::CdefAkis;
use crate::decode::loopfilter::LfLvlAll;
use crate::decode::lr::{LrCdefBackup, LrKernels, LrUnit};
use crate::entropy::msac::MsacDurum;
use crate::frame::butce::Gecici;
use alloc::boxed::Box;
use core::sync::atomic::{AtomicU8, AtomicU64, Ordering};

/// Süzgeçlerin SB satırı başına koşması için en küçük kare boyutu (üç düzlem, bayt).
///
/// Kare son düzey önbelleğe sığmadığında kare sonu süzgeç geçişlerinin her biri düzlemi yeniden
/// bellekten okur; iç içe düzen satırı çözümden sıcakken süzer. Sığan karede ise çözüm ve süzgeç
/// aynı L2'yi paylaştığından iç içelik biraz kaybettirir. Ölçüm (9950X3D, tek iş parçacığı,
/// 41 akış, 96 MB / 32 MB L3'lü çekirdek): 8 bit 8K −%1,3..2,2 / −%2,6..8,2, 12 bit 8K −%21 /
/// −%22, 10 bit 4K −%1,1 / −%2,5; 8 bit 4K nötr ya da +%0,2, daha küçükte +%0,2..1,5.
/// Eşik 8 bit 4:2:0 4K (12,4–13,4 MB) ile 10 bit 4:2:0 3840 × 2160 (24,9 MB) arasındadır.
const IC_ICE_ESIK_BAYT: usize = 20_000_000;
/// Hedef satırlarının önceden getirildiği en küçük luma düzlemi (bayt): 8 bit 4K (8,3 MB) son düzey
/// önbellekte kaldığından getirme yalnız yüktür, 10 bit 4K (16,6 MB) ve 8K'da süreyi kısaltır.
/// Karo şeridine çözülen (çok iş parçacıklı) düzende şerit bu boya ulaşmaz.
#[cfg(target_arch = "x86_64")]
const HEDEF_GETIR_LUMA_BAYT: usize = 12_000_000;
/// Bundan az pikselli kare eşiğe hiçbir biçimde ulaşamaz: piksel başına en çok altı bayt vardır
/// (iki baytlık üç düzlem, 4:4:4).
const ON_ELEME_PIKSEL: usize = IC_ICE_ESIK_BAYT / 6;

/// Süzgeç yerleşimi ayarı: `0..=3` zorlanan kip, [`M4D_OTOMATIK`] kare boyutuna göre,
/// [`M4D_OKUNMADI`] ortam değişkeni henüz okunmadı.
static M4D_AYAR: AtomicU8 = AtomicU8::new(M4D_OKUNMADI);
const M4D_OTOMATIK: u8 = 254;
const M4D_OKUNMADI: u8 = 255;
/// ST kare düzeniyle çözülen kare sayısı (tanılama; testler yolun kullanıldığını doğrular).
static M4D_KARE: AtomicU64 = AtomicU64::new(0);

/// `AV1OXIDE_M4D=0..3` ortam değişkenini okuyup [`M4D_AYAR`]'a yazar: `0` kapalı, `1` süzgeç bir
/// SB satırı gecikmeli, `2` hemen (intra kenar satırı takasıyla), `3` kare sonunda (yalnız çözüm
/// düzeni); yoksa ya da tanınmıyorsa otomatik.
#[cold]
fn ortamdan_oku() -> u8 {
    let ayar = match std::env::var("AV1OXIDE_M4D").as_deref() {
        Ok("0") => 0,
        Ok("1") => 1,
        Ok("2") => 2,
        Ok("3") => 3,
        _ => M4D_OTOMATIK,
    };
    // Bu arada `m4d_kipi_ayarla` çağrıldıysa onun değeri kalır.
    match M4D_AYAR.compare_exchange(M4D_OKUNMADI, ayar, Ordering::Relaxed, Ordering::Relaxed) {
        Ok(_) => ayar,
        Err(zorlanan) => zorlanan,
    }
}

/// `w × h` karenin üç düzleminin bayt boyutu (dolgu hariç).
fn kare_bayti(w: usize, h: usize, chroma: ChromaFormat, bd: BitDepth) -> usize {
    let luma = w.saturating_mul(h);
    let kroma = if matches!(chroma, ChromaFormat::Monochrome) {
        0
    } else {
        let (ss_hor, ss_ver) = chroma.chroma_shift();
        (luma >> (ss_hor + ss_ver)).saturating_mul(2)
    };
    luma.saturating_add(kroma)
        .saturating_mul(bd.bytes_per_sample())
}

/// Kip zorlanmamışsa kare boyutuna göre seçilen kip.
fn otomatik_kip(w: usize, h: usize, chroma: ChromaFormat, bd: BitDepth) -> u8 {
    u8::from(kare_bayti(w, h, chroma, bd) >= IC_ICE_ESIK_BAYT)
}

/// Bayrağı ortam değişkeninden bağımsız ayarlar: `0` kapalı, `1..=3` kip, `255` ortama dön.
pub(crate) fn m4d_kipi_ayarla(kip: u8) {
    M4D_AYAR.store(kip, Ordering::Relaxed);
}

/// Süreç boyunca ST kare düzeniyle çözülen kare sayısı.
pub(crate) fn m4d_kare_sayisi() -> u64 {
    M4D_KARE.load(Ordering::Relaxed)
}

/// Karenin ST düzeni kipi; `0` eski düzen. (Çağıran: havuz paralel değil, karo paralelliği yok,
/// iz kapalı, iki geçiş kapalı, bütçe sınırı yok, erken yayın yok.)
///
/// Küçük karede yalnız bir atomik okuma ve bir karşılaştırmadır; gerisi satır dışında kalır.
#[inline(always)]
pub(super) fn kip_sec(hdr: &FrameHeader, chroma: ChromaFormat, bd: BitDepth) -> u8 {
    let ayar = M4D_AYAR.load(Ordering::Relaxed);
    let (w, h) = (hdr.width[0] as usize, hdr.height as usize);
    if ayar == M4D_OTOMATIK && w.saturating_mul(h) < ON_ELEME_PIKSEL {
        return 0;
    }
    kip_sec_buyuk(hdr, chroma, bd, ayar)
}

/// [`kip_sec`]'in büyük kare, zorlanan kip ve ilk okuma yolu.
#[cold]
#[inline(never)]
fn kip_sec_buyuk(hdr: &FrameHeader, chroma: ChromaFormat, bd: BitDepth, ayar: u8) -> u8 {
    let ayar = if ayar == M4D_OKUNMADI {
        ortamdan_oku()
    } else {
        ayar
    };
    let kip = if ayar == M4D_OTOMATIK {
        otomatik_kip(hdr.width[0] as usize, hdr.height as usize, chroma, bd)
    } else {
        ayar
    };
    let uygun = kip != 0
        && hdr.width[0] == hdr.width[1]
        && !crate::decode::loopfilter::trace_on()
        && crate::decode::cdef::iz_kapali()
        && crate::decode::lr::iz_kapali();
    if uygun { kip } else { 0 }
}

/// Bir karonun SB satırları arasında süren çözüm durumu (dav1d `Dav1dTileState`).
///
/// Sahipli ve taşınabilir (`Send`, ömürsüz): karo × SB satırı görevleri arasında el değiştirir.
/// Karo verisi her çağrıda ayrıca verilir; MSAC durumu tampon dışıdır ([`MsacDurum`]).
pub(super) struct KaroDurumu {
    tile_row: usize,
    tile_col: usize,
    msac: MsacDurum,
    cdf: Box<CdfContext>,
    /// Sıradaki SB satırı; karonun SB satırı aralığı `[row_start_sb, row_end_sb)`.
    sby: usize,
    row_start_sb: usize,
    row_end_sb: usize,
    /// `ts->tiling` (4×4 birimi).
    col_start: usize,
    col_end: usize,
    row_start: usize,
    row_end: usize,
    /// Karo satırının üst blok bağlamı tabanı (`f->a` + `tile_row * sb128w`).
    above_base: usize,
    last_qidx: i32,
    last_delta_lf: [i8; 4],
    dq: [[[u16; 2]; 3]; 8],
    lflvl: LfLvlAll,
    /// `ts->lr_ref` (LR kapalıysa `None`).
    lr_ref: Option<[LrUnit; 3]>,
}

// Görev kuyruğu (K4 adım 2) karo durumunu iş parçacıkları arasında taşır.
const _: fn() = || {
    fn send<T: Send>() {}
    send::<KaroDurumu>();
};

impl KaroDurumu {
    /// Karonun bütün SB satırları çözüldü mü?
    pub(super) fn bitti(&self) -> bool {
        self.sby >= self.row_end_sb
    }

    /// Karonun (son satırdan sonra kare sonu) CDF bağlamı.
    pub(super) fn cdf(&self) -> &CdfContext {
        &self.cdf
    }
}

/// ST kare düzeninin sonucu (çağıranın kare sonu süzgeçlerini atlaması için).
pub(super) struct StSonuc {
    /// LR şerit sınırı yedeği (yalnız geri dönüşüm için; LR uygulandı).
    pub(super) pre: Option<LrCdefBackup>,
    /// Süzgeçler SB satırı başına uygulandı mı (kip 3'te hayır: kare sonu yolu koşar).
    pub(super) suzuldu: bool,
}

/// Süzgeç adımının SB satırı çözümüne göre yerleşimi (kip).
#[derive(Clone, Copy, PartialEq, Eq)]
enum Yerlesim {
    /// Adım(`s − 1`), satır `s` çözüldükten sonra (kip 1).
    Gecikmeli,
    /// Adım(`s`) hemen; `s`nin son satırı süzülmemiş hâliyle takas edilir (kip 2).
    Hemen,
    /// Süzgeç yok; çağıran kare sonu süzgeçlerini koşar (kip 3).
    KareSonu,
}

impl<'a> Dec<'a> {
    /// Karo durumunu kurar (dav1d `setup_tile`, `decode.c:2468`). `cdf`, giriş bağlamıyla
    /// tazelenmiş karo bağlamıdır.
    pub(super) fn karo_durumu_kur(
        &mut self,
        tile_row: usize,
        tile_col: usize,
        data: &[u8],
        cdf: Box<CdfContext>,
    ) -> KaroDurumu {
        let row_start_sb = usize::from(self.hdr.tiling.row_start_sb[tile_row]);
        let row_end_sb = usize::from(self.hdr.tiling.row_start_sb[tile_row + 1])
            .min((self.bh + self.sb_step - 1) >> self.sb_shift);
        let col_start = usize::from(self.hdr.tiling.col_start_sb[tile_col]) << self.sb_shift;
        let col_end =
            (usize::from(self.hdr.tiling.col_start_sb[tile_col + 1]) << self.sb_shift).min(self.bw);
        let row_start = row_start_sb << self.sb_shift;
        // dav1d `decode.c:2506`: SB'ye yuvarlanmış uç kare yüksekliğine kırpılır.
        let row_end = (row_end_sb << self.sb_shift).min(self.bh);
        let above_base = if self.blocks.above.len() <= self.sb128w {
            0
        } else {
            tile_row * self.sb128w
        };
        // Karo başında `lr_ref` varsayılanları (`decode.c:2508-2531`).
        let lr_ref = self.lr.as_mut().map(|lr| {
            lr.tile_init(row_start, col_start);
            lr.lr_ref_al()
        });
        KaroDurumu {
            tile_row,
            tile_col,
            msac: MsacContext::init_with_isa(
                data,
                self.hdr.disable_cdf_update,
                self.dsp.msac_isa(),
            )
            .durum(),
            cdf,
            sby: row_start_sb,
            row_start_sb,
            row_end_sb,
            col_start,
            col_end,
            row_start,
            row_end,
            above_base,
            last_qidx: i32::from(self.hdr.quant.yac),
            last_delta_lf: [0; 4],
            dq: self.frame_dq,
            lflvl: self.frame_lflvl,
            lr_ref,
        }
    }

    /// Karo durumunu görev bağlamına yükler.
    #[inline]
    fn karo_yukle(&mut self, kd: &KaroDurumu) {
        self.karo_sinir_koy(kd.col_start, kd.col_end, kd.row_start, kd.row_end);
        self.above_base = kd.above_base;
        self.last_qidx = kd.last_qidx;
        self.last_delta_lf = kd.last_delta_lf;
        self.dq_koy(kd.dq);
        self.lflvl = kd.lflvl;
        if let (Some(lr), Some(r)) = (self.lr.as_mut(), kd.lr_ref) {
            lr.lr_ref_koy(r);
        }
    }

    /// Görev bağlamındaki karo durumunu geri yazar.
    #[inline]
    fn karo_sakla(&self, kd: &mut KaroDurumu) {
        kd.last_qidx = self.last_qidx;
        kd.last_delta_lf = self.last_delta_lf;
        kd.dq = self.dq;
        kd.lflvl = self.lflvl;
        if let Some(lr) = self.lr.as_ref() {
            kd.lr_ref = Some(lr.lr_ref_al());
        }
    }

    /// Karonun sıradaki SB satırını çözer (dav1d `dav1d_decode_tile_sbrow`); durum `kd`de
    /// kalır, sonraki çağrı kaldığı yerden sürer. `data`, karonun (her çağrıda aynı) verisidir.
    pub(super) fn karo_sb_satiri(&mut self, kd: &mut KaroDurumu, data: &[u8]) -> Result<()> {
        if kd.bitti() {
            return Err(Error::InvalidState("karo SB satırları bitti"));
        }
        self.karo_yukle(kd);
        let mut msac = MsacContext::surdur(data, kd.msac);
        let r = self.karo_sb_satiri_ic(kd, &mut msac);
        kd.msac = msac.durum();
        self.karo_sakla(kd);
        kd.sby += 1;
        r
    }

    /// Sıradaki süper bloğun hedef satırlarını (üç düzlem) L1'e önceden getirir: kare önbellekten
    /// büyükken yazılacak satırlar bellektedir ve kısa blokların ilk dokunuşları art arda beklenir.
    #[cfg(target_arch = "x86_64")]
    #[inline(never)]
    fn hedefi_getir(&self, col_end: usize) {
        let bx = self.bx + self.sb_step;
        if bx >= col_end {
            return;
        }
        let en = self.sb_step.min(col_end - bx) * 4;
        let boy = (self.sb_step * 4).min(self.pic.height.saturating_sub(self.by * 4));
        for p in 0..if self.pic.has_chroma { 3 } else { 1 } {
            let (sh, sv) = if p == 0 {
                (0, 0)
            } else {
                (self.pic.ss_hor, self.pic.ss_ver)
            };
            crate::dsp::x86::satirlari_getir(
                &self.pic.data[p],
                self.pic.off(p, (bx * 4) >> sh, (self.by * 4) >> sv),
                self.pic.stride[p],
                (en >> sh) * self.pic.bpp,
                boy >> sv,
            );
        }
    }

    fn karo_sb_satiri_ic(&mut self, kd: &mut KaroDurumu, msac: &mut MsacContext<'_>) -> Result<()> {
        let sby = kd.sby;
        let root_bl = if self.sb128 { BL_128X128 } else { BL_64X64 };
        self.by = sby << self.sb_shift;
        // dav1d `decode.c:2657`: her SB satırında `reset_context(&t->l, keyframe)`.
        let keyframe = matches!(self.hdr.frame_type, FrameType::Key | FrameType::Intra);
        reset_context(&mut self.blocks.left, keyframe);
        self.blocks.left_pal = [[[0u16; 8]; 3]; 32];
        self.blocks.left_pal_uv_sz = [0u8; 32];
        #[cfg(target_arch = "x86_64")]
        let buyuk = self.pic.data[0].len() >= HEDEF_GETIR_LUMA_BAYT;
        let mut bx = kd.col_start;
        while bx < kd.col_end {
            self.bx = bx;
            self.reset_cdef();
            // SB başında LR birimleri (`decode.c:2669-2720`).
            if let Some(lr) = self.lr.as_mut() {
                lr.read_sb(
                    msac,
                    &mut kd.cdf,
                    self.bx,
                    self.by,
                    self.sb_step,
                    &mut self.lr_counts,
                );
            }
            #[cfg(target_arch = "x86_64")]
            if buyuk {
                self.hedefi_getir(kd.col_end);
            }
            let node = edge_trees()[usize::from(!self.sb128)].root();
            self.decode_sb(msac, &mut kd.cdf, root_bl, node)?;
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
                kd.tile_col * lf.align_h + by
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
                kd.tile_col * (lf.align_h >> self.ss_ver) + (by >> self.ss_ver)
            };
            self.blocks
                .left
                .lpf
                .uv_bayt(uvoff, &mut lf.tx_right_uv[uvdst..uvdst + uvn]);
        }
        Ok(())
    }

    /// Karo sonu (dav1d `decode.c:2784-2792` ve `lf_apply_tmpl.c:374-`): katı kipte izleyen bit
    /// denetimi; sonraki karo satırının deblocking okuması için üst `tx_lpf` bağlamının saklanması.
    pub(super) fn karo_bitir(&mut self, kd: &KaroDurumu, data: &[u8]) -> Result<()> {
        self.karo_yukle(kd);
        let tile_row = kd.tile_row;
        if self.strict_std_compliance
            && kd.row_start_sb < kd.row_end_sb
            && kd.row_end_sb >= usize::from(self.hdr.tiling.row_start_sb[tile_row + 1])
            && !MsacContext::surdur(data, kd.msac).check_trailing_bits()
        {
            return Err(Error::InvalidData(
                "katı kip: karo sonunda MSAC trailing bit veya sıfır dolgusu geçersiz",
            ));
        }
        let (col_start, col_end) = (kd.col_start, kd.col_end);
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
}

/// SB satırı süzgeç zinciri (LF → LR yedeği → CDEF → LR), `dec.pic` üzerinde yerinde.
pub(super) struct StSuzgec<'s> {
    hdr: &'s FrameHeader,
    butce: &'s Butce,
    /// Deblocking açıksa karo satırı başlangıçları.
    lf_baslari: Option<Gecici<'s, u8>>,
    uv_lvl: bool,
    cdef: Option<CdefAkis<'s>>,
    /// LR açıksa şerit sınırı yedeği.
    pre: Option<LrCdefBackup>,
    lr_kernels: LrKernels,
    sbh: usize,
}

impl<'s> StSuzgec<'s> {
    /// Zinciri kare sonu yollarıyla aynı koşullarla kurar (`filtreler`: deblocking, CDEF, LR
    /// açık mı). LR açıksa araç sayaçları başlatılır ve şerit sınırı yedeği ayrılır.
    pub(super) fn kur(
        dec: &mut Dec<'_>,
        hdr: &'s FrameHeader,
        butce: &'s Butce,
        work_bufs: &mut WorkFrameBufs,
        (run_deblock, run_cdef, run_lr): (bool, bool, bool),
    ) -> Result<Self> {
        let sbh = (dec.bh + dec.sb_step - 1) >> dec.sb_shift;
        let lf_baslari = match dec.lf.as_ref().filter(|_| run_deblock) {
            Some(lf) => Some(lf.karo_satiri_baslari(hdr, butce)?),
            None => None,
        };
        let cdef = if run_cdef {
            CdefAkis::yeni(
                &dec.pic,
                hdr,
                dec.chroma,
                dec.bd,
                dec.bdsp.cdef(),
                dec.bdsp.cdef_paketli8(),
                dec.bdsp.cdef_paketli16(),
                butce,
            )?
        } else {
            None
        };
        let pre = match dec.lr.as_ref().filter(|_| run_lr) {
            Some(lr) => {
                let old_pre = work_bufs
                    .lr_cdef_backup
                    .take()
                    .unwrap_or_else(|| [Vec::new(), Vec::new(), Vec::new()]);
                lr.sayac_baslat(&mut dec.tools);
                Some(LrCdefBackup::ayir(
                    &dec.pic,
                    lr.restore_planes,
                    old_pre,
                    butce,
                )?)
            }
            None => None,
        };
        Ok(Self {
            hdr,
            butce,
            lf_baslari,
            uv_lvl: hdr.loopfilter.level_u != 0 || hdr.loopfilter.level_v != 0,
            cdef,
            pre,
            lr_kernels: LrKernels {
                wiener: dec.bdsp.lr().wiener,
                sgr: dec.bdsp.lr().sgr,
            },
            sbh,
        })
    }

    /// Şerit sınırı yedeği (kare sonu LR yoluna ya da çalışma tamponlarına döner).
    pub(super) fn yedek_al(self) -> Option<LrCdefBackup> {
        self.pre
    }

    /// Deblocking satırı `k`yi `win` penceresinde koşar (açıksa).
    pub(super) fn lf_satiri(&self, dec: &mut Dec<'_>, win: &mut PicWin<'_>, k: usize) {
        if let (Some(lf), Some(starts)) = (dec.lf.as_mut(), self.lf_baslari.as_ref())
            && k < lf.sbh
        {
            lf.satir_suz(
                win,
                self.hdr,
                dec.frame_no,
                dec.bdsp.lf(),
                k,
                starts,
                dec.has_chroma,
                self.uv_lvl,
            );
        }
    }

    /// Süzgeç adımı `k` (bkz. modül belgesi; `sbpipe::Tuketici::satir_suz_ve_sonrasi` sırası).
    pub(super) fn adim(&mut self, dec: &mut Dec<'_>, k: usize) -> Result<()> {
        let sb_px = 64usize << usize::from(dec.sb128);
        // Pencere `dec.pic`i ödünç alırken `dec`in diğer alanları da gerekir: düzlem geçici olarak
        // dışarı alınır (veri taşınmaz; yerinde geometri taşıyıcısı kalır).
        let geo = dec.pic.geometri_bos();
        let mut pic = core::mem::replace(&mut dec.pic, geo);
        let sonuc = self.adim_pencerede(dec, &mut pic.as_win(), k, sb_px);
        dec.pic = pic;
        sonuc
    }

    fn adim_pencerede(
        &mut self,
        dec: &mut Dec<'_>,
        win: &mut PicWin<'_>,
        k: usize,
        sb_px: usize,
    ) -> Result<()> {
        self.lf_satiri(dec, win, k);
        let son = k + 1 >= self.sbh;
        if let Some(pre) = self.pre.as_mut() {
            pre.yakala_pencere(win, k * sb_px, (k + 1) * sb_px);
        }
        if let Some(cdef) = self.cdef.as_mut() {
            let bant = sb_px / 8;
            let n = cdef.bant_sayisi();
            let b0 = if k == 0 { 0 } else { k * bant - 1 };
            let b1 = if son { n } else { (k + 1) * bant - 1 };
            cdef.bantlar(
                win,
                &dec.cdef_state,
                &mut dec.tools,
                dec.frame_no,
                b0.min(n)..b1.min(n),
            )?;
        }
        if let (Some(lr), Some(pre)) = (dec.lr.as_ref(), self.pre.as_ref())
            && k < crate::decode::lr::sb_satir_sayisi(lr, dec.sb128)
        {
            crate::decode::lr::sb_satiri(
                win,
                crate::decode::lr::SinirYedegi::Kare(pre),
                lr,
                dec.sb128,
                dec.bd,
                &self.lr_kernels,
                &mut dec.tools,
                dec.frame_no,
                self.butce,
                k,
            )?;
        }
        Ok(())
    }
}

/// Hemen yerleşimde (kip 2) SB satırının son piksel satırı (dav1d `backup_ipred_edge`): sonraki
/// satırın intra tahmini **süzülmemiş** değeri okur, süzgeç zinciri süzülmüş değeri. Düzlemde bir
/// anda biri durur, öteki burada.
struct KenarSatiri {
    yedek: [Vec<u8>; 3],
}

impl KenarSatiri {
    /// Düzlem `p`de SB satırı `sby`nin son piksel satırının bayt aralığı.
    fn aralik(pic: &PicBuf, p: usize, sby: usize, sb_px: usize) -> Option<(usize, usize)> {
        if p > 0 && !pic.has_chroma {
            return None;
        }
        let ss = if p == 0 { 0 } else { pic.ss_ver };
        let y = (((sby + 1) * sb_px) >> ss).checked_sub(1)?;
        let st = pic.stride[p];
        let a = y.checked_sub(pic.y_base[p])?.checked_mul(st)?;
        (a + st <= pic.data[p].len()).then_some((a, a + st))
    }

    /// Satırı yedeğe kopyalar.
    fn sakla(&mut self, pic: &PicBuf, sby: usize, sb_px: usize) {
        for p in 0..3 {
            if let Some((a, b)) = Self::aralik(pic, p, sby, sb_px) {
                self.yedek[p].clear();
                self.yedek[p].extend_from_slice(&pic.data[p][a..b]);
            }
        }
    }

    /// Düzlemdeki satırla yedeği takas eder.
    fn takas(&mut self, pic: &mut PicBuf, sby: usize, sb_px: usize) {
        for p in 0..3 {
            if let Some((a, b)) = Self::aralik(pic, p, sby, sb_px)
                && self.yedek[p].len() == b - a
            {
                pic.data[p][a..b].swap_with_slice(&mut self.yedek[p]);
            }
        }
    }
}

/// Tamamlanmış referansların temporal ızgaraları (SB satırı yüklemesi için); ilerlemeli
/// (henüz bitmemiş) bir referans varsa `None` (o karede `Dec::new` tam kare yüklemiştir).
fn ref_tmvs_tamam<'r>(
    refs: &'r [Option<Arc<RefFrame>>; 8],
    hdr: &FrameHeader,
    bw: usize,
    bh: usize,
) -> Option<[Option<&'r [TemporalBlock]>; 7]> {
    let mut out: [Option<&'r [TemporalBlock]>; 7] = [None; 7];
    for (i, o) in out.iter_mut().enumerate() {
        let slot = usize::from(hdr.refidx[i] as u8);
        let r = refs.get(slot)?.as_ref()?;
        if ref_tmvs_uygun(r, bw, bh) {
            if !r.tmvs.is_done() {
                return None;
            }
            *o = Some(r.tmvs.done_slice());
        }
    }
    Some(out)
}

/// Karenin kaydedilecek temporal MV haritası: önceki kareden kalan içeriğiyle verilir, SB satırları
/// kaydedilirken temizlenir (kare başında bütün haritayı doldurmak gerekmez).
#[inline(never)]
pub(super) fn tmvs_ayir(
    havuz: &DecodeBufPool,
    butce: &Butce,
    n: usize,
    has_limit: bool,
) -> Result<Vec<TemporalBlock>> {
    butce.reuse_vec_kirli(
        havuz.take_tmvs_vec(n, has_limit),
        n,
        TemporalBlock::default(),
    )
}

/// Kareyi ST kare düzeniyle çözer (bkz. modül belgesi). `tmvs`, kaydedilecekse kare temporal
/// ızgarası ve satır adımıdır ([`tmvs_ayir`]; içeriği önceki kareden kalmış olabilir). `kip`, [`kip_sec`] sonucudur (`1..=3`);
/// deblocking, CDEF ve LR kip 3 dışında burada biter.
#[allow(clippy::too_many_arguments)]
pub(super) fn st_kare_coz<'s>(
    dec: &mut Dec<'_>,
    hdr: &'s FrameHeader,
    tiles: &[&[u8]],
    cdf_in: &CdfContext,
    tile_cdfs: &mut Vec<CdfContext>,
    butce: &'s Butce,
    work_bufs: &mut WorkFrameBufs,
    filtreler: (bool, bool, bool),
    tmvs: Option<(&mut [TemporalBlock], usize)>,
    kip: u8,
) -> Result<StSonuc> {
    let yer = match kip {
        2 => Yerlesim::Hemen,
        3 => Yerlesim::KareSonu,
        _ => Yerlesim::Gecikmeli,
    };
    let (run_deblock, run_cdef, run_lr) = if yer == Yerlesim::KareSonu {
        (false, false, false)
    } else {
        filtreler
    };
    let n_cols = usize::from(hdr.tiling.cols);
    let n_rows = usize::from(hdr.tiling.rows);
    let upd = usize::from(hdr.tiling.update).min((n_rows * n_cols).saturating_sub(1));
    let sbh = (dec.bh + dec.sb_step - 1) >> dec.sb_shift;
    let sb_px = 64usize << usize::from(dec.sb128);

    // --- süzgeç zinciri kurulumu (kare sonu yollarıyla aynı koşullar) -------
    let mut suz = StSuzgec::kur(dec, hdr, butce, work_bufs, (run_deblock, run_cdef, run_lr))?;
    let refs = dec.refs;
    let kaynak = if matches!(hdr.frame_type, FrameType::Inter | FrameType::Switch) {
        ref_tmvs_tamam(refs, hdr, dec.bw, dec.bh)
    } else {
        None
    };
    if kaynak.is_some() {
        dec.refmvs.rp_pencere_kur()?;
    }
    let mut tmvs_satir = TmvsSatir::new(kaynak, tmvs, sb_px >> 3);

    // --- karo satırı → SB satırı → karo sütunu ------------------------------
    let mut kenar = KenarSatiri {
        yedek: [Vec::new(), Vec::new(), Vec::new()],
    };

    let mut kutular: Vec<Box<CdfContext>> = Vec::new();
    let mut karolar: Vec<KaroDurumu> = Vec::new();
    for tile_row in 0..n_rows {
        for tile_col in 0..n_cols {
            let cdf = match kutular.pop() {
                Some(mut k) => {
                    k.copy_from(cdf_in);
                    k
                }
                None => Box::new(cdf_in.clone()),
            };
            let idx = tile_row * n_cols + tile_col;
            karolar.push(dec.karo_durumu_kur(tile_row, tile_col, tiles[idx], cdf));
        }
        let (s0, s1) = karolar
            .first()
            .map_or((0, 0), |k| (k.row_start_sb, k.row_end_sb));
        for sby in s0..s1 {
            dec.refmvs.izgara_kaydir(sby << dec.sb_shift);
            tmvs_satir.yukle(&mut dec.refmvs, sby);
            for kd in &mut karolar {
                let idx = kd.tile_row * n_cols + kd.tile_col;
                dec.karo_sb_satiri(kd, tiles[idx])?;
            }
            // SB satırının bütün karo sütunları çözüldü: satır tek çağrıda kaydedilir.
            tmvs_satir.temizle(&dec.refmvs, sby);
            tmvs_satir.kaydet(&dec.refmvs, sby, 0, dec.bw);
            match yer {
                Yerlesim::Gecikmeli if sby > 0 => suz.adim(dec, sby - 1)?,
                Yerlesim::Hemen => {
                    // `sby − 1`in süzülmüş son satırı geri; `sby`nin süzülmemiş son satırı yedekte.
                    if sby > 0 {
                        kenar.takas(&mut dec.pic, sby - 1, sb_px);
                    }
                    let sonraki = sby + 1 < sbh;
                    if sonraki {
                        kenar.sakla(&dec.pic, sby, sb_px);
                    }
                    suz.adim(dec, sby)?;
                    if sonraki {
                        kenar.takas(&mut dec.pic, sby, sb_px);
                    }
                }
                Yerlesim::Gecikmeli | Yerlesim::KareSonu => {}
            }
        }
        for kd in karolar.drain(..) {
            dec.karo_bitir(&kd, tiles[kd.tile_row * n_cols + kd.tile_col])?;
            if kd.tile_row * n_cols + kd.tile_col == upd {
                tile_cdfs.push((*kd.cdf).clone());
            }
            kutular.push(kd.cdf);
        }
    }
    tmvs_satir.kalani_temizle(sbh);
    if sbh > 0 && yer == Yerlesim::Gecikmeli {
        suz.adim(dec, sbh - 1)?;
    }
    M4D_KARE.fetch_add(1, Ordering::Relaxed);
    Ok(StSonuc {
        pre: suz.pre,
        suzuldu: yer != Yerlesim::KareSonu,
    })
}

#[cfg(test)]
mod testler {
    use super::*;

    #[test]
    fn kare_bayti_duzlem_ve_derinlige_gore() {
        use BitDepth::{Eight, Ten, Twelve};
        use ChromaFormat::{C420, C422, C444, Monochrome};
        let l = 7680 * 4320;
        for (c, bd, beklenen) in [
            (Monochrome, Eight, l),
            (C420, Eight, l * 3 / 2),
            (C422, Eight, l * 2),
            (C444, Eight, l * 3),
            (C420, Ten, l * 3),
            (C444, Twelve, l * 6),
        ] {
            assert_eq!(kare_bayti(7680, 4320, c, bd), beklenen, "{c:?} {bd:?}");
        }
        // Taşma eşiğin üstünde kalır (sarmaz).
        assert_eq!(kare_bayti(usize::MAX, 2, C420, Ten), usize::MAX);
    }

    #[test]
    fn otomatik_kip_esigi() {
        // 4:2:0'da 8 bit 8K ile 10 bit 4K ve üstü iç içe düzende, 8 bit 4K ve altı eski düzendedir.
        use BitDepth::{Eight, Ten};
        for (w, h, bd, kip) in [
            (7680, 4320, Eight, 1),
            (3840, 2160, Ten, 1),
            (4096, 2176, Eight, 0),
            (2560, 1440, Ten, 0),
        ] {
            assert_eq!(
                otomatik_kip(w, h, ChromaFormat::C420, bd),
                kip,
                "{w}x{h} {bd:?}"
            );
        }
        // Ön elemenin attığı hiçbir kare eşiği geçemez: en ağır biçim 12 bit 4:4:4.
        for (piksel, kip) in [(ON_ELEME_PIKSEL - 1, 0), (ON_ELEME_PIKSEL + 1, 1)] {
            let secilen = otomatik_kip(piksel, 1, ChromaFormat::C444, BitDepth::Twelve);
            assert_eq!(secilen, kip, "{piksel} piksel");
        }
    }
}
