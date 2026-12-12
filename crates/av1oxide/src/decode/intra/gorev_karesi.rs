//! Kare içi görev grafiğiyle çok iş parçacıklı kare çözümü (M4-D K4 adım 2, `AV1OXIDE_M4D_MT=1`).
//!
//! Görevler (dav1d `thread_task.c`; kuyruk [`crate::decode::gorev::Zamanlayici`]):
//!
//! * `Karo(t, s)` (dav1d `TILE_RECONSTRUCTION`): karo `t`nin SB satırı `s`. Aynı karonun sıradaki
//!   satırı kilitsiz sürdürülür (dav1d `found_unlocked`).
//! * `Suzgec(s)` (dav1d `DEBLOCK_COLS → … → LR`, kaynaşık): satır `s`nin kareye birleştirilmemiş
//!   parçalarını birleştirir, ardından süzgeç adımı `s`yi (`StSuzgec::adim`: LF → LR yedeği → CDEF
//!   bantları → LR) kare düzleminde koşar. Hazırlık: satır `s`nin bütün karo parçaları geldi ve
//!   `Suzgec(s − 1)` bitti (zincir). `Karo` görevleri kare düzlemini okumadığından (intra kenarı
//!   şeritte) satır gecikmesi gerekmez: süzgeç adımı `s`, `s + 1`in çözümüyle eşzamanlıdır.
//! * `Yayin(s)` (dav1d `RECONSTRUCTION_PROGRESS`): ayrı görev değil, `Suzgec(s)` sonunda süzgeç
//!   ilerlemesinin atomik yayını (`max_frame_delay = 1`de bekleyen yoktur; D4 referans satırları).
//!
//! ## Veri akışı (sahiplik devri; `unsafe` yok)
//!
//! * Karo boyunca süren durum ([`KaroIsi`]): `KaroDurumu` (MSAC, CDF, `dq`, `lflvl`, `lr_ref`),
//!   blok bağlamları, refmvs karo ızgarası, segment haritası (komşu satır okunur), sayaçlar. Bir
//!   anda yalnız o karonun görevi tutar.
//! * Satır başına çatallanan hedefler ([`SatirParcasi`]): piksel şeridi (`PicBuf::serit`; intra
//!   kenarı için önceki şeridin süzülmemiş son 4 satırı kopyalanır), LF maskeleri, CDEF girdileri,
//!   LR işlem günlüğü.
//! * Kare hedefleri (düzlem, LF/CDEF/LR durumu, süzgeç zinciri) tek sahipte ([`Sahip`]) kilit
//!   altındadır. `Karo(t, s)` biter bitmez sahibi `try_lock` ile almayı dener: alırsa parçayı
//!   hemen (şerit L2'deyken) birleştirir; sahip meşgulse (süzgeç adımı ya da başka birleştirme)
//!   parçayı satırın yuvasına bırakır, `Suzgec(s)` kendisi birleştirir. Birleştirmeler satır ve
//!   karo sütunu bölgelerinde ayrıktır; LF bit maskeleri VEYA'lanır, LR işlem günlüğünün karo içi
//!   sırası (karo başı önce) karonun ilk satır parçasında korunur, bu yüzden satırlar arası
//!   birleştirme sırası sonucu değiştirmez.
//! * Kare sonunda (bütün görevler bitince) karo durumlarından segment haritası, temporal MV ızgarası,
//!   sayaçlar ve güncelleme karosunun CDF'si alınır.
//!
//! Tanılama: `AV1OXIDE_M4_ZAMAN=<dosya>` ile görev, birleştirme ve süzgeç adımı süreleri zaman
//! çizelgesine yazılır (`g_*` olayları; kapalıyken kanca başına tek `bool` okuması).
//!
//! Kapsam: havuz paralel, iz yok, iki geçiş yok, erken yayın yok (`max_frame_delay = 1`), bellek
//! bütçesi yok, superres yok, `allow_intrabc` yok (bu kareler eski yola düşer), karo satırları kareyi
//! boşluksuz örter.

#![forbid(unsafe_code)]

use super::baglam::{GorevBaglami, KareBaglami, KareHedefleri, McDurum};
use super::sb_dongusu::{KaroDurumu, StSuzgec};
use super::*;
use crate::decode::gorev::{Gorev, GorevTuru, Grafik, Zamanlayici};
use crate::decode::zaman;
use crate::sync::Mutex;
use alloc::boxed::Box;
use core::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, AtomicUsize, Ordering};

/// `AV1OXIDE_M4D_MT` zorlaması (`255` = ortam değişkeni).
static M4D_MT_ZORLA: AtomicU8 = AtomicU8::new(255);
/// Görev grafiğiyle çözülen kare sayısı (tanılama; testler yolun kullanıldığını doğrular).
static M4D_MT_KARE: AtomicU64 = AtomicU64::new(0);

/// Görev grafiği yolu açık mı (`AV1OXIDE_M4D_MT=1`)?
pub(crate) fn m4d_mt_acik() -> bool {
    match M4D_MT_ZORLA.load(Ordering::Relaxed) {
        255 => {}
        k => return k != 0,
    }
    static K: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *K.get_or_init(|| std::env::var("AV1OXIDE_M4D_MT").as_deref() == Ok("1"))
}

/// Bayrağı ortamdan bağımsız ayarlar: `0` kapalı, `1` açık, `255` ortama dön.
pub(crate) fn m4d_mt_ayarla(k: u8) {
    M4D_MT_ZORLA.store(k, Ordering::Relaxed);
}

/// Süreç boyunca görev grafiğiyle çözülen kare sayısı.
pub(crate) fn m4d_mt_kare_sayisi() -> u64 {
    M4D_MT_KARE.load(Ordering::Relaxed)
}

/// Kare görev grafiğine uygun mu? (Çağıran: havuz paralel, iz/iki geçiş/bütçe/erken yayın yok.)
/// Bayrak açıkken eski yola düşen kareler nedeniyle zaman çizelgesine yazılır (`g_eski`:
/// 1 `allow_intrabc`, 2 superres, 3 karo satırları, 4 süzgeç izi).
pub(super) fn uygun(hdr: &FrameHeader, sb128: bool) -> bool {
    if !m4d_mt_acik() {
        return false;
    }
    let neden = if hdr.allow_intrabc {
        1
    } else if hdr.width[0] != hdr.width[1] {
        2
    } else if !karo_satirlari_duzgun(hdr, sb128) {
        3
    } else if crate::decode::loopfilter::trace_on()
        || !crate::decode::cdef::iz_kapali()
        || !crate::decode::lr::iz_kapali()
    {
        4
    } else {
        0
    };
    if neden != 0 {
        crate::decode::zaman::olay("g_eski", 0, neden);
    }
    neden == 0
}

/// Karo satırları SB satırlarını boşluksuz ve çakışmasız örtüyor mu (her SB satırı tam bir karo
/// satırında)? `Suzgec(s)` hazırlığı satır başına karo sütunu sayısını bekler.
fn karo_satirlari_duzgun(hdr: &FrameHeader, sb128: bool) -> bool {
    let n_rows = usize::from(hdr.tiling.rows);
    let sb_shift = 4 + usize::from(sb128);
    let bh = ((hdr.height as usize + 7) >> 3) << 1;
    let sbh = (bh + (1 << sb_shift) - 1) >> sb_shift;
    if n_rows == 0 || usize::from(hdr.tiling.cols) == 0 {
        return false;
    }
    let mut onceki = 0usize;
    for r in 0..n_rows {
        let s0 = usize::from(hdr.tiling.row_start_sb[r]);
        let s1 = usize::from(hdr.tiling.row_start_sb[r + 1]).min(sbh);
        if s0 != onceki || s0 >= s1 {
            return false;
        }
        onceki = s1;
    }
    onceki == sbh
}

/// Kare içinde değişmeyen karo geometrisi (4×4 birimi; `*_sb4` SB'ye yuvarlanmış uç).
#[derive(Clone, Copy)]
struct KaroBilgi {
    tile_row: usize,
    tile_col: usize,
    row_start: usize,
    row_end_sb4: usize,
    row_end: usize,
    col_start: usize,
    col_end_sb4: usize,
    col_end: usize,
    /// SB satırı aralığı `[s0, s1)`.
    s0: usize,
    s1: usize,
    tile_segmap_stride: usize,
}

/// Bir SB satırının kareye devredilen hedefleri.
struct SatirParcasi {
    /// Satır aralığı (4×4): `[y0, y1_sb)` SB'ye yuvarlanmış, `y1` kare yüksekliğine kırpılmış.
    y0: usize,
    y1_sb: usize,
    y1: usize,
    /// Karonun son satırı (sonraki karo satırının LF üst bağlamını taşır).
    son: bool,
    pic: PicBuf,
    lf: Option<crate::decode::loopfilter::LfFrame>,
    cdef: crate::decode::cdef::CdefState,
    lr: Option<crate::decode::lr::LrState>,
}

/// Karo boyunca süren durum (bkz. modül belgesi).
struct KaroIsi {
    kd: Option<KaroDurumu>,
    blocks: Blocks,
    segmap: Vec<u8>,
    refmvs: RefMvs,
    lr_counts: crate::decode::lr::LrSyntaxCounts,
    tools: ToolCounts,
    /// Önceki şeridin son [`UST_SATIR`] luma satırı (düzlem başına tam adım satırları).
    ust: Option<[Vec<u8>; 3]>,
}

/// Şeride kopyalanan üst kenar luma satırı sayısı (intra kenarı 1 satır okur; kroma 4:2:0'da 2).
const UST_SATIR: usize = 4;

struct KaroYuvasi<'t> {
    bilgi: KaroBilgi,
    data: &'t [u8],
    is: Mutex<Option<KaroIsi>>,
}

/// SB satırı yuvası: gelen karo parçası sayısı ve sahip meşgulken bırakılan parçalar.
struct SatirYuvasi {
    gelen: AtomicU32,
    yatan: Mutex<Vec<(usize, SatirParcasi)>>,
}

/// Kare hedeflerinin tek sahibi (birleştirme ve süzgeç adımları bunun kilidi altında).
struct Sahip<'g, 'd> {
    dec: &'g mut Dec<'d>,
    suz: StSuzgec<'g>,
}

struct KareGrafigi<'g, 'd> {
    kare: KareBaglami<'g>,
    pic_meta: PicBuf,
    lf_meta: Option<crate::decode::loopfilter::LfFrame>,
    cdef_meta: crate::decode::cdef::CdefState,
    lr_meta: Option<crate::decode::lr::LrState>,
    refmvs_meta: RefMvs,
    karolar: Vec<KaroYuvasi<'g>>,
    satirlar: Vec<SatirYuvasi>,
    n_cols: u32,
    sbh: usize,
    /// Süzgeç zincirinin sıradaki satırı (`Yayin`: `Suzgec(s)` sonunda `s + 1`).
    suz_ilerleme: AtomicUsize,
    sahip: Mutex<Sahip<'g, 'd>>,
    cdf_in: &'g CdfContext,
    keyframe: bool,
    need_refmvs: bool,
    need_segmap: bool,
    sr_mul: usize,
    havuz: &'g DecodeBufPool,
    /// Herhangi bir hata: süzgeç zinciri boş geçer.
    hata_var: AtomicBool,
    /// Hata veren en küçük karo indeksi (`usize::MAX` = yok). Daha büyük indeksli karoların
    /// kalan satırları atlanır; en küçük hatalı karo hep sonuna dek koşar, dönen hata
    /// `n_threads = 1` ile aynıdır (eski yolun `first_error_idx` kuralı). Süzgeç hatası karo
    /// hatalarından sonra gelir (eski yolda süzgeçler kare sonunda).
    hata_ilk: AtomicUsize,
    hata: Mutex<Option<(usize, Error)>>,
}

/// Süzgeç zinciri hatasının sıra anahtarı (bütün karo indekslerinden büyük).
const SUZGEC_HATA: usize = usize::MAX - 1;

impl<'g> KareGrafigi<'g, '_> {
    fn hata_kaydet(&self, t: usize, e: Error) {
        let mut h = self.hata.lock();
        if h.as_ref().is_none_or(|(i, _)| t < *i) {
            *h = Some((t, e));
        }
        self.hata_ilk.fetch_min(t, Ordering::AcqRel);
        self.hata_var.store(true, Ordering::Release);
    }

    /// Karonun ilk görevinde karo durumunu kurar.
    fn karo_isi_kur(&self, b: &KaroBilgi) -> Result<KaroIsi> {
        let sabit = &self.kare.sabit;
        let segmap = if self.need_segmap {
            let tile_seg_h = b.row_end_sb4.saturating_sub(b.row_start).max(32);
            crate::frame::butce::dolu_vec(b.tile_segmap_stride * tile_seg_h, 0u8)?
        } else {
            Vec::new()
        };
        let refmvs = self.refmvs_meta.fork_for_tile(
            TileBounds {
                row_start: b.row_start,
                row_end: b.row_end,
                col_start: b.col_start,
                col_end: b.col_end,
            },
            self.need_refmvs,
            Vec::new(),
        )?;
        Ok(KaroIsi {
            kd: None,
            blocks: Blocks::fork_for_tile(sabit.sb128w, self.keyframe)?,
            segmap,
            refmvs,
            lr_counts: crate::decode::lr::LrSyntaxCounts::default(),
            tools: ToolCounts::default(),
            ust: None,
        })
    }

    /// `Karo(t, s)`: SB satırı `s`yi çözer. Dönüş: karo bitti mi ve satır parçası.
    fn karo_satiri(
        &self,
        t: usize,
        s: usize,
        isi: &mut KaroIsi,
        scratch: &mut Option<Scratch>,
    ) -> Result<(bool, SatirParcasi)> {
        let yuva = &self.karolar[t];
        let b = yuva.bilgi;
        let sabit = &self.kare.sabit;
        let sb_px = 64usize << usize::from(sabit.sb128);
        let y0 = (s << sabit.sb_shift).max(b.row_start);
        let y1_sb = ((s + 1) << sabit.sb_shift).min(b.row_end_sb4);
        let y1 = y1_sb.min(b.row_end);
        // Piksel şeridi: ilk satırda karo üst sınırından, sonra önceki şeridin son satırlarıyla.
        let ust = if s > b.s0 { UST_SATIR } else { 0 };
        let py0 = s * sb_px - ust;
        let py1 = y1_sb * 4;
        let mut pic =
            self.pic_meta
                .serit(py0, py1, b.col_start, b.col_end_sb4, Some(self.havuz))?;
        if let Some(u) = isi.ust.take() {
            for (d, k) in pic.data.iter_mut().zip(u.iter()) {
                if !k.is_empty() {
                    d[..k.len()].copy_from_slice(k);
                }
            }
        }
        let lf = self
            .lf_meta
            .as_ref()
            .map(|lf| lf.fork_for_tile(y0, y1_sb, b.col_start, b.col_end_sb4))
            .transpose()?;
        let cdef = self
            .cdef_meta
            .fork_for_tile(y0, y1_sb, b.col_start, b.col_end_sb4)?;
        let lr = match self.lr_meta.as_ref() {
            Some(lr) => {
                let sx = ((b.col_end_sb4 + 15) >> 4).saturating_sub(b.col_start >> 4) + 1;
                let sy = (y1_sb.saturating_sub(y0) >> 4) + 1;
                Some(lr.fork_for_tile_with_cap(sx * self.sr_mul * sy * 3 + 6)?)
            }
            None => None,
        };
        let kare = self.kare.clone();
        let mc = McDurum::kur(&kare);
        let scr = match scratch.take() {
            Some(x) => x,
            None => Scratch::fork_for_tile(sabit.bd)?,
        };
        let mut dec = Dec::kur(
            kare,
            GorevBaglami { scratch: scr },
            KareHedefleri {
                pic,
                blocks: core::mem::replace(&mut isi.blocks, Blocks::new_empty()),
                lf,
                cdef_state: cdef,
                lr,
                lr_counts: isi.lr_counts,
                segmap: core::mem::take(&mut isi.segmap),
                segmap_stride: b.tile_segmap_stride,
                segmap_x_base: b.col_start,
                segmap_y_base: b.row_start,
                refmvs: core::mem::replace(
                    &mut isi.refmvs,
                    RefMvs::new_empty(0, 0, *self.kare.dsp.refmvs()),
                ),
                tools: isi.tools,
            },
            mc,
        );
        if isi.kd.is_none() {
            let cdf = Box::new(self.cdf_in.clone());
            isi.kd = Some(dec.karo_durumu_kur(b.tile_row, b.tile_col, yuva.data, cdf));
        }
        let kd = isi
            .kd
            .as_mut()
            .ok_or(Error::InvalidState("karo durumu yok"))?;
        let mut sonuc = dec.karo_sb_satiri(kd, yuva.data);
        let son = kd.bitti();
        if sonuc.is_ok() && son {
            sonuc = dec.karo_bitir(kd, yuva.data);
        }
        let (gorev, hedef) = dec.ayir();
        *scratch = Some(gorev.scratch);
        let KareHedefleri {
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
        } = hedef;
        isi.blocks = blocks;
        isi.segmap = segmap;
        isi.refmvs = refmvs;
        isi.lr_counts = lr_counts;
        isi.tools = tools;
        sonuc?;
        if !son {
            // Sonraki satırın intra kenarı: şeridin süzülmemiş son `UST_SATIR` satırı.
            let mut u: [Vec<u8>; 3] = [Vec::new(), Vec::new(), Vec::new()];
            for (p, k) in u.iter_mut().enumerate() {
                if pic.stride[p] == 0 {
                    continue;
                }
                let sv = if p == 0 { 0 } else { pic.ss_ver };
                let r0 = ((py1 - UST_SATIR) >> sv) - pic.y_base[p];
                let r1 = (py1 >> sv) - pic.y_base[p];
                let st = pic.stride[p];
                *k = crate::frame::butce::kopya_vec(&pic.data[p][r0 * st..r1 * st])?;
            }
            isi.ust = Some(u);
        }
        Ok((
            son,
            SatirParcasi {
                y0,
                y1_sb,
                y1,
                son,
                pic,
                lf,
                cdef: cdef_state,
                lr,
            },
        ))
    }

    /// Satır parçasını kareye birleştirir (sahip kilidi altında) ve şeridi havuza iade eder.
    fn birlestir(&self, dec: &mut Dec<'_>, t: usize, p: SatirParcasi) {
        let b = self.karolar[t].bilgi;
        let (w4, h4) = (dec.w4, dec.h4);
        dec.pic
            .merge_tile_from(&p.pic, p.y0, p.y1_sb, b.col_start, b.col_end_sb4);
        if let (Some(dst), Some(src)) = (dec.lf.as_mut(), p.lf.as_ref()) {
            // Sonraki karo satırının LF üst bağlamı (`row_lpf`) yalnız son satır parçasında dolu;
            // diğer parçalarda bu kopya atlanır (geçersiz karo satırı indisi).
            let tr = if p.son { b.tile_row } else { usize::MAX >> 1 };
            dst.merge_tile_from(
                src,
                tr,
                b.tile_col,
                p.y0.min(h4),
                p.y1.min(h4),
                b.col_start.min(w4),
                b.col_end.min(w4),
            );
        }
        dec.cdef_state
            .merge_tile_from(&p.cdef, p.y0, p.y1, b.col_start, b.col_end);
        if let (Some(dst), Some(src)) = (dec.lr.as_mut(), p.lr.as_ref()) {
            dst.merge_tile_from(src);
        }
        let [py, pu, pv] = p.pic.data;
        self.havuz.put_tile_px(py);
        self.havuz.put_tile_px(pu);
        self.havuz.put_tile_px(pv);
    }

    /// Satır parçasını teslim eder: sahip boştaysa hemen birleştirir, değilse satır yuvasına
    /// bırakır. Satırın son parçası gelince `Suzgec(s)` hazır olabilir.
    fn teslim(&self, z: &Zamanlayici, s: usize, t: usize, p: SatirParcasi) {
        if let Some(mut sh) = self.sahip.try_lock() {
            let t0 = zaman::simdi();
            self.birlestir(sh.dec, t, p);
            zaman::bekleme("g_bir_s", t as u64, s as u64, t0);
        } else {
            self.satirlar[s].yatan.lock().push((t, p));
        }
        let n = self.satirlar[s].gelen.fetch_add(1, Ordering::AcqRel) + 1;
        if n == self.n_cols {
            z.uyandir_gerekirse();
        }
    }

    /// `Suzgec(s)`: satırın bırakılmış parçalarını birleştirir, süzgeç adımı `s`yi koşar.
    fn suzgec(&self, s: usize) -> Result<()> {
        let t0 = zaman::simdi();
        let mut sh = self.sahip.lock();
        zaman::bekleme("g_kilit_z", 0, s as u64, t0);
        let t1 = zaman::simdi();
        let yatan = core::mem::take(&mut *self.satirlar[s].yatan.lock());
        let n = yatan.len();
        for (t, p) in yatan {
            self.birlestir(sh.dec, t, p);
        }
        zaman::bekleme("g_bir_z", n as u64, s as u64, t1);
        let t2 = zaman::simdi();
        let Sahip { dec, suz } = &mut *sh;
        let sonuc = suz.adim(dec, s);
        zaman::bekleme("g_suz", 0, s as u64, t2);
        sonuc
    }
}

impl Grafik for KareGrafigi<'_, '_> {
    type Isci = Option<Scratch>;

    fn hazir(&self, g: &Gorev) -> bool {
        match g.tur {
            // n_fc = 1: karo kendi önceki satırına bağlıdır, o da zincirle sıralıdır.
            GorevTuru::Karo => true,
            GorevTuru::Suzgec => {
                let s = g.s as usize;
                self.hata_var.load(Ordering::Acquire)
                    || (self.suz_ilerleme.load(Ordering::Acquire) == s
                        && self.satirlar[s].gelen.load(Ordering::Acquire) == self.n_cols)
            }
        }
    }

    fn yurut(&self, g: Gorev, z: &Zamanlayici, isci: &mut Option<Scratch>) -> Option<Gorev> {
        let s = g.s as usize;
        match g.tur {
            GorevTuru::Karo => {
                let t = g.karo as usize;
                let kalan = self.karolar[t].bilgi.s1 - s;
                if self.hata_ilk.load(Ordering::Acquire) < t {
                    z.tamamla(kalan);
                    return None;
                }
                let t0 = zaman::simdi();
                let sonuc =
                    std::panic::catch_unwind(core::panic::AssertUnwindSafe(|| -> Result<_> {
                        let mut kilit = self.karolar[t].is.lock();
                        if kilit.is_none() {
                            *kilit = Some(self.karo_isi_kur(&self.karolar[t].bilgi)?);
                        }
                        let isi = kilit.as_mut().ok_or(Error::InvalidState("karo işi yok"))?;
                        self.karo_satiri(t, s, isi, isci)
                    }))
                    .unwrap_or(Err(Error::InvalidState("paralel işçi görevi panikledi")));
                zaman::bekleme("g_karo", t as u64, s as u64, t0);
                match sonuc {
                    Ok((son, parca)) => {
                        self.teslim(z, s, t, parca);
                        z.tamamla(1);
                        (!son).then_some(Gorev { s: g.s + 1, ..g })
                    }
                    Err(e) => {
                        self.hata_kaydet(t, e);
                        z.tamamla(kalan);
                        z.uyandir_gerekirse();
                        None
                    }
                }
            }
            GorevTuru::Suzgec => {
                let kalan = self.sbh - s;
                if self.hata_var.load(Ordering::Acquire) {
                    z.tamamla(kalan);
                    return None;
                }
                let sonuc =
                    std::panic::catch_unwind(core::panic::AssertUnwindSafe(|| self.suzgec(s)))
                        .unwrap_or(Err(Error::InvalidState("paralel işçi görevi panikledi")));
                if let Err(e) = sonuc {
                    self.hata_kaydet(SUZGEC_HATA, e);
                    z.tamamla(kalan);
                    z.uyandir_gerekirse();
                    return None;
                }
                // Yayin(s): süzgeç ilerlemesi.
                self.suz_ilerleme.store(s + 1, Ordering::Release);
                let sonraki = (s + 1 < self.sbh).then_some(Gorev { s: g.s + 1, ..g });
                let devam = match sonraki {
                    Some(n) if self.hazir(&n) => Some(n),
                    Some(n) => {
                        z.ekle(n);
                        None
                    }
                    None => None,
                };
                z.tamamla(1);
                devam
            }
        }
    }
}

/// Görev grafiği sonucu: LR şerit sınırı yedeği (çalışma tamponlarına döner) ve süzgeçler
/// satır başına yapıldı mı (kare sonu süzgeçleri atlanır).
pub(super) struct GorevSonuc {
    pub(super) pre: Option<crate::decode::lr::LrCdefBackup>,
}

/// Kareyi görev grafiğiyle çözer: karo × SB satırı görevleri ve süzgeç zinciri; deblocking,
/// CDEF ve LR burada biter. `tmvs` boş değilse kaydedilen temporal ızgaradır.
#[allow(clippy::too_many_arguments)]
pub(super) fn kare_coz<'g>(
    dec: &'g mut Dec<'_>,
    hdr: &'g FrameHeader,
    tiles: &'g [&'g [u8]],
    cdf_in: &'g CdfContext,
    tile_cdfs: &mut Vec<CdfContext>,
    tmvs: &mut [TemporalBlock],
    tmvs_stride: usize,
    butce: &'g Butce,
    work_bufs: &mut WorkFrameBufs,
    filtreler: (bool, bool, bool),
    pool: &'g crate::thread::WorkerPool,
) -> Result<GorevSonuc> {
    let t_kare = zaman::simdi();
    let n_rows = usize::from(hdr.tiling.rows);
    let n_cols = usize::from(hdr.tiling.cols);
    let keyframe = matches!(hdr.frame_type, FrameType::Key | FrameType::Intra);
    let sbh = (dec.bh + dec.sb_step - 1) >> dec.sb_shift;
    let max_sb_cols = (dec.bw + dec.sb_step - 1) >> dec.sb_shift;
    let mut karolar = Vec::new();
    karolar
        .try_reserve_exact(n_rows * n_cols)
        .map_err(|_| Error::AllocationFailed {
            requested: n_rows * n_cols * core::mem::size_of::<KaroYuvasi<'_>>(),
        })?;
    let mut ilk = Vec::new();
    let mut toplam = sbh;
    for tile_row in 0..n_rows {
        let s0 = usize::from(hdr.tiling.row_start_sb[tile_row]);
        let s1 = usize::from(hdr.tiling.row_start_sb[tile_row + 1]).min(sbh);
        let row_start = s0 << dec.sb_shift;
        let row_end_sb4 = s1 << dec.sb_shift;
        let row_end = row_end_sb4.min(dec.bh);
        for tile_col in 0..n_cols {
            let c0 = usize::from(hdr.tiling.col_start_sb[tile_col]);
            let c1 = usize::from(hdr.tiling.col_start_sb[tile_col + 1]).min(max_sb_cols);
            let col_start = c0 << dec.sb_shift;
            let col_end_sb4 = c1 << dec.sb_shift;
            let t = karolar.len();
            ilk.push(Gorev {
                s: s0 as u32,
                tur: GorevTuru::Karo,
                karo: t as u32,
            });
            toplam += s1 - s0;
            karolar.push(KaroYuvasi {
                bilgi: KaroBilgi {
                    tile_row,
                    tile_col,
                    row_start,
                    row_end_sb4,
                    row_end,
                    col_start,
                    col_end_sb4,
                    col_end: col_end_sb4.min(dec.bw),
                    s0,
                    s1,
                    tile_segmap_stride: col_end_sb4.saturating_sub(col_start).max(32),
                },
                data: tiles[t],
                is: Mutex::new(None),
            });
        }
    }
    if sbh > 0 {
        ilk.push(Gorev {
            s: 0,
            tur: GorevTuru::Suzgec,
            karo: 0,
        });
    }
    let mut satirlar = Vec::new();
    satirlar
        .try_reserve_exact(sbh)
        .map_err(|_| Error::AllocationFailed {
            requested: sbh * core::mem::size_of::<SatirYuvasi>(),
        })?;
    satirlar.extend((0..sbh).map(|_| SatirYuvasi {
        gelen: AtomicU32::new(0),
        yatan: Mutex::new(Vec::new()),
    }));
    let kare = KareBaglami {
        seq: dec.seq,
        hdr: dec.hdr,
        dsp: dec.dsp,
        refs: dec.refs,
        prev_segmap: dec.prev_segmap.as_ref().map(Arc::clone),
        cancel: dec.cancel,
        sabit: dec.kare_sabit(),
    };
    let pic_meta = PicBuf {
        data: [Vec::new(), Vec::new(), Vec::new()],
        ..dec.pic
    };
    let lf_meta = dec
        .lf
        .as_ref()
        .map(crate::decode::loopfilter::LfFrame::meta_template);
    let cdef_meta = crate::decode::cdef::CdefState {
        noskip: Vec::new(),
        noskip_stride: dec.cdef_state.noskip_stride,
        noskip_h: dec.cdef_state.noskip_h,
        noskip_x_base: 0,
        noskip_y_base: 0,
        idx64: Vec::new(),
        sb64w: dec.cdef_state.sb64w,
        sb64_x_base: 0,
        sb64_y_base: 0,
    };
    let lr_meta = dec
        .lr
        .as_ref()
        .map(crate::decode::lr::LrState::fork_for_tile);
    let refmvs_meta = dec
        .refmvs
        .fork_for_tile(TileBounds::default(), false, Vec::new())?;
    let suz = StSuzgec::kur(dec, hdr, butce, work_bufs, filtreler)?;
    let n_karo = karolar.len();
    let graf = KareGrafigi {
        kare,
        pic_meta,
        lf_meta,
        cdef_meta,
        lr_meta,
        refmvs_meta,
        karolar,
        satirlar,
        n_cols: n_cols as u32,
        sbh,
        suz_ilerleme: AtomicUsize::new(0),
        sahip: Mutex::new(Sahip { dec, suz }),
        cdf_in,
        keyframe,
        need_refmvs: !keyframe || hdr.allow_intrabc,
        need_segmap: hdr.segmentation.enabled && hdr.segmentation.update_map,
        sr_mul: if hdr.width[0] != hdr.width[1] { 2 } else { 1 },
        havuz: pool.buf_pool(),
        hata_var: AtomicBool::new(false),
        hata_ilk: AtomicUsize::new(usize::MAX),
        hata: Mutex::new(None),
    };
    let z = Zamanlayici::new(ilk, toplam);
    // Karo zincirleri + süzgeç zinciri kadar işçi (çağıran dahil; dav1d n_fc = 1).
    let n_isci = pool.n_threads().min(n_karo + 1).max(1);
    let guard = pool.acquire_scope_workers(n_isci - 1);
    let run = || {
        let mut scratch: Option<Scratch> = None;
        z.isci(&graf, &mut scratch);
    };
    let panikledi = pool.scoped_run(guard.total_threads() - 1, &run);
    drop(guard);
    let KareGrafigi {
        karolar,
        sahip,
        hata,
        ..
    } = graf;
    let Sahip { dec, suz } = sahip.into_inner();
    let pre = suz.yedek_al();
    if let Some((_, e)) = hata.into_inner() {
        return Err(e);
    }
    if panikledi {
        return Err(Error::InvalidState("paralel işçi görevi panikledi"));
    }
    if !z.bitti() {
        return Err(Error::InvalidState("görev grafiği tamamlanmadı"));
    }
    kare_sonu(dec, hdr, &karolar, tile_cdfs, tmvs, tmvs_stride);
    M4D_MT_KARE.fetch_add(1, Ordering::Relaxed);
    zaman::bekleme("g_kare", n_karo as u64, sbh as u64, t_kare);
    Ok(GorevSonuc { pre })
}

/// Karo durumlarından kare sonu verileri: segment haritası, temporal MV ızgarası, sayaçlar,
/// güncelleme karosunun CDF'si.
fn kare_sonu(
    dec: &mut Dec<'_>,
    hdr: &FrameHeader,
    karolar: &[KaroYuvasi<'_>],
    tile_cdfs: &mut Vec<CdfContext>,
    tmvs: &mut [TemporalBlock],
    tmvs_stride: usize,
) {
    let upd = usize::from(hdr.tiling.update).min(karolar.len().saturating_sub(1));
    for (t, yuva) in karolar.iter().enumerate() {
        let b = yuva.bilgi;
        let Some(isi) = yuva.is.lock().take() else {
            continue;
        };
        if !isi.segmap.is_empty() {
            let segmap_stride = dec.segmap_stride;
            let sy0 = b.row_start.min(dec.bh);
            let sy1 = b.row_end.min(dec.bh);
            let sx0 = b.col_start.min(segmap_stride);
            let sx1 = b.col_end.min(segmap_stride);
            if sx0 < sx1 {
                let w = sx1 - sx0;
                for y in sy0..sy1 {
                    let d = y * segmap_stride + sx0;
                    let s = (y - b.row_start) * b.tile_segmap_stride;
                    if d + w <= dec.segmap.len() && s + w <= isi.segmap.len() {
                        dec.segmap[d..d + w].copy_from_slice(&isi.segmap[s..s + w]);
                    }
                }
            }
        }
        if !tmvs.is_empty() {
            isi.refmvs
                .save_tile_temporal(tmvs, tmvs_stride, 0, b.row_end, b.col_end);
        }
        dec.lr_counts.units += isi.lr_counts.units;
        dec.lr_counts.switchable_units += isi.lr_counts.switchable_units;
        dec.lr_counts.none_units += isi.lr_counts.none_units;
        dec.lr_counts.wiener_units += isi.lr_counts.wiener_units;
        dec.lr_counts.sgr_units += isi.lr_counts.sgr_units;
        dec.tools.merge_from(&isi.tools);
        if t == upd
            && let Some(kd) = isi.kd.as_ref()
        {
            tile_cdfs.push(kd.cdf().clone());
        }
    }
}
