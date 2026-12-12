//! SB satırı boru hattı: son süzgeçleri (deblocking, CDEF, LR) giriş çözümüyle
//! örtüştürür (dav1d `thread_task.c` sbrow görevlerinin güvenli karşılığı).
//!
//! ## Düzen
//!
//! Üretici (çağıran iş parçacığı) entropi çözümü + geri çatımı sürer; her SB
//! satırı bitince o satırın **piksellerini ve süzgeç üst verisini** (deblocking
//! seviye/maskeleri, CDEF `noskip`/`idx64`, LR birimleri) sabit sayıda geri
//! dönüşümlü pakete kopyalar. Tüketici (kalıcı havuzdaki bir işçi) paketleri
//! kendi **gölge** durumuna yükler ve süzgeçleri SB satırı sırasıyla koşturur:
//!
//! ```text
//! paket k:  LF(k) → LR yedeği(k−1) → CDEF(k−1) → LR(k−1)     (son satır: ardından k için de)
//! ```
//!
//! Üreticinin `dec.pic` düzlemi süzülmemiş kalır (intra tahmin için), süzülmüş
//! kare gölgededir; kare bitince gölge düzlemler `dec.pic`'e takas edilir.
//! Böylece iki iş parçacığı **hiçbir ortak değişebilir durum paylaşmaz**: veri
//! yalnız `Mutex` ile korunan paket kuyruğundan geçer (yeni `unsafe` yok).
//!
//! ## Doğruluk ve belirlenimlilik
//!
//! * Çıktı, kare sonu süzgeç sırasıyla (`LF → CDEF → LR`) bit düzeyinde aynıdır:
//!   `LF(k)` yalnız `k` satırını ve `k−1`in alt altı pikselini değiştirir;
//!   `CDEF(k−1)` altındaki iki satır `LF(k)` sonrası kesindir; LR şerit penceresi
//!   dışındaki destek satırları `CDEF` öncesi yedekten okunur.
//! * Bütçe defterindeki bütün ayırmalar (gölge durum, paketler, CDEF/LR geçici
//!   tamponları) tüketici başlamadan **üretici tarafında** yapılır; tüketicideki
//!   LR geçici tamponları da kendi dizisini sabit sırada ayırdığından tepe
//!   bütçe zamanlamadan bağımsızdır.

#![forbid(unsafe_code)]

use alloc::collections::VecDeque;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use crate::bitstream::frame_header::FrameHeader;
use crate::decode::cdef::{CdefAkis, CdefState};
use crate::decode::intra::{PicBuf, ToolCounts};
use crate::decode::loopfilter::{LfFrame, LfSatir};
use crate::decode::lr::{LrCdefBackup, LrKernels, LrState, LrUnit};
use crate::dsp::lf::LoopFilterDsp;
use crate::error::{Error, Result};
use crate::frame::BitDepth;
use crate::frame::butce::{Butce, Gecici};
use crate::sync::{Condvar, Mutex};

/// Boru hattıyla çözülen kare sayısı (tanılama; testler hattın gerçekten
/// kullanıldığını bununla doğrular).
static KARE_SAYISI: core::sync::atomic::AtomicU64 = core::sync::atomic::AtomicU64::new(0);

/// Süreç boyunca SB satırı boru hattıyla çözülmüş kare sayısı (tanılama).
#[doc(hidden)]
#[must_use]
pub fn kare_sayisi() -> u64 {
    KARE_SAYISI.load(Ordering::Relaxed)
}

/// Erken yayınlanan (ilerlemeli iskeletle çözülen) kare sayısı (tanılama).
static ERKEN_KARE_SAYISI: core::sync::atomic::AtomicU64 = core::sync::atomic::AtomicU64::new(0);

/// Süreç boyunca erken yayınlanmış (ilerlemeli referans iskeletiyle çözülmüş) kare sayısı
/// (tanılama; testler bağımlı karelerin gerçekten ilerlemeli referansı kullandığını bununla doğrular).
#[doc(hidden)]
#[must_use]
pub fn erken_kare_sayisi() -> u64 {
    ERKEN_KARE_SAYISI.load(Ordering::Relaxed)
}

/// Erken yayınlanan satırların kare bitince kesin sonuçla karşılaştırılmasını açar (test/tanılama;
/// `AV1OXIDE_M4_DOGRULA` ortam değişkeniyle eşdeğer). Kesinleşme hesabı yanlışsa panik olur.
#[doc(hidden)]
pub fn erken_dogrulama_ac() {
    crate::decode::progress::dogrulama_zorla();
}

/// İki geçişli karo çözümünü ortam değişkeninden bağımsız ayarlar (test/tanılama): `0` kapalı,
/// `1` her yolda zorla, `2` otomatik, `255` ortam değişkenine dön.
#[doc(hidden)]
pub fn iki_gecis_kipi_ayarla(kip: u8) {
    crate::decode::intra::iki_gecis_kipi_ayarla(kip);
}

/// Ayrık iki geçiş kipini ortam değişkeninden bağımsız ayarlar (test/tanılama): `0` kapalı,
/// `1` açık, `255` ortam değişkenine dön.
#[doc(hidden)]
pub fn ayrik_kipi_ayarla(kip: u8) {
    crate::decode::intra::ayrik_kipi_ayarla(kip);
}

/// Şimdiye dek ayrık iki geçişle çözülen kare sayısı (test/tanılama).
#[doc(hidden)]
pub fn ayrik_kare_sayisi() -> usize {
    crate::decode::intra::ayrik_kare_sayisi()
}

/// Şimdiye dek iki geçişli çözülen karo sayısı (test/tanılama).
#[doc(hidden)]
pub fn iki_gecis_karo_sayisi() -> usize {
    crate::decode::intra::iki_gecis_karo_sayisi()
}

/// M4-D tek iş parçacıklı kare düzenini (karo × SB satırı birimi, SB satırı başına süzgeç)
/// ortam değişkeninden (`AV1OXIDE_M4D`) bağımsız ayarlar (test/tanılama): `0` kapalı, `1` açık,
/// `255` ortam değişkenine dön.
#[doc(hidden)]
pub fn m4d_kipi_ayarla(kip: u8) {
    crate::decode::intra::m4d_kipi_ayarla(kip);
}

/// Şimdiye dek M4-D tek iş parçacıklı kare düzeniyle çözülen kare sayısı (test/tanılama).
#[doc(hidden)]
#[must_use]
pub fn m4d_kare_sayisi() -> u64 {
    crate::decode::intra::m4d_kare_sayisi()
}

/// M4-D K4 adım 2 görev grafiği yolunu (`AV1OXIDE_M4D_MT`) ortam değişkeninden bağımsız ayarlar
/// (test/tanılama): `0` kapalı, `1` açık, `255` ortam değişkenine dön.
#[doc(hidden)]
pub fn m4d_mt_ayarla(k: u8) {
    crate::decode::intra::m4d_mt_ayarla(k);
}

/// Şimdiye dek görev grafiğiyle çözülen kare sayısı (test/tanılama).
#[doc(hidden)]
#[must_use]
pub fn m4d_mt_kare_sayisi() -> u64 {
    crate::decode::intra::m4d_mt_kare_sayisi()
}

/// Çok karolu SB satırı akışı (M4b-2) etkin mi? Varsayılan KAPALI: gölge kareye yerleştirme ve yayın
/// kopyaları CPU'yu ~%30 artırır ve ölçülen 8K fps kazancı yoktur (bkz. `ajan_kayit.md` M4b-2);
/// `AV1OXIDE_M4_AKIS=1` açar. Testler [`akis_kipi_ayarla`] ile ortam değişkeninden bağımsız ayarlar.
pub(crate) fn akis_acik() -> bool {
    match AKIS_ZORLA.load(Ordering::Relaxed) {
        0 => return false,
        1 => return true,
        _ => {}
    }
    #[cfg(feature = "std")]
    {
        static K: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *K.get_or_init(|| std::env::var("AV1OXIDE_M4_AKIS").as_deref() == Ok("1"))
    }
    #[cfg(not(feature = "std"))]
    {
        false
    }
}

static AKIS_ZORLA: core::sync::atomic::AtomicU8 = core::sync::atomic::AtomicU8::new(255);

/// Çok karolu SB satırı akışını ortam değişkeninden bağımsız ayarlar (test/tanılama): `0` kapalı,
/// `1` açık, `255` ortam değişkenine dön.
#[doc(hidden)]
pub fn akis_kipi_ayarla(kip: u8) {
    AKIS_ZORLA.store(kip, Ordering::Relaxed);
}

/// Şimdiye dek çok karolu SB satırı akışıyla çözülen kare sayısı (test/tanılama).
#[doc(hidden)]
#[must_use]
pub fn akis_kare_sayisi() -> u64 {
    AKIS_KARE.load(Ordering::Relaxed)
}

static AKIS_KARE: core::sync::atomic::AtomicU64 = core::sync::atomic::AtomicU64::new(0);

/// Bir karenin çok karolu akışla çözüldüğünü kaydeder.
pub(crate) fn akis_kare_say() {
    AKIS_KARE.fetch_add(1, Ordering::Relaxed);
}

/// Bir karenin erken yayınlandığını kaydeder.
pub(crate) fn erken_kare_say() {
    ERKEN_KARE_SAYISI.fetch_add(1, Ordering::Relaxed);
}

/// Bir karenin boru hattıyla çözüldüğünü kaydeder.
pub(crate) fn kare_say() {
    KARE_SAYISI.fetch_add(1, Ordering::Relaxed);
}

/// Çok karolu akışta bir seferde birlikte işlenen en çok SB satırı (gölgeye yerleştirme ve yayın
/// kopyalarının paralel yapılabilmesi için; hazır satır yoksa tek satırla ilerlenir).
pub(crate) const GRUP_SATIRI: usize = 4;

/// Paralel kopyanın başlayacağı en küçük toplam bayt (altında eşzamanlama maliyeti kazancı aşar).
const PARALEL_KOPYA_ESIGI: usize = 512 * 1024;

/// Hatta aynı anda bulunabilecek en çok paket (geri dönüşümlü).
pub(crate) const PAKET_SAYISI: usize = 4;

/// Boru hattının kare geometrisi.
#[derive(Clone, Copy)]
pub(crate) struct Geo {
    /// Süper blok yüksekliği (luma satırı: 64 ya da 128).
    pub(crate) sb_px: usize,
    /// Kare SB satırı sayısı.
    pub(crate) sbh: usize,
    /// Kroma dikey alt örnekleme.
    pub(crate) ss_ver: usize,
    /// Düzlem uzunlukları (bayt) ve satır adımları.
    pub(crate) plane_len: [usize; 3],
    pub(crate) stride: [usize; 3],
    pub(crate) n_planes: usize,
}

impl Geo {
    /// Düzlem `p`de SB satırı `s`nin satır aralığı (düzlem satırı); son satır düzlem sonuna uzanır.
    pub(crate) fn satir_araligi(&self, p: usize, s: usize) -> (usize, usize) {
        let st = self.stride[p].max(1);
        let (a, b) = self.bayt_araligi(p, s);
        (a / st, b / st)
    }
    /// Düzlem `p`de SB satırı `s`nin bayt aralığı; son satır düzlem sonuna
    /// (kuyruk dolgusu dâhil) uzanır, böylece gölge düzlem bayt bayt aynı olur.
    fn bayt_araligi(&self, p: usize, s: usize) -> (usize, usize) {
        let ss = if p == 0 { 0 } else { self.ss_ver };
        let r0 = (s * self.sb_px) >> ss;
        let a = (r0 * self.stride[p]).min(self.plane_len[p]);
        let b = if s + 1 >= self.sbh {
            self.plane_len[p]
        } else {
            ((((s + 1) * self.sb_px) >> ss) * self.stride[p]).min(self.plane_len[p])
        };
        (a, b.max(a))
    }
}

/// Üreticiden tüketiciye bir SB satırı.
#[derive(Default)]
pub(crate) struct Paket {
    sby: usize,
    px: [Vec<u8>; 3],
    px_ofs: [usize; 3],
    lf: LfSatir,
    noskip: Vec<u8>,
    idx64: Vec<i32>,
    lr: Vec<[[LrUnit; 4]; 3]>,
}

struct Kuyruk {
    dolu: VecDeque<Paket>,
    bos: Vec<Paket>,
    kapali: bool,
}

/// Paket kuyruğu: bounded, geri dönüşümlü; iki Condvar (dolu / boş).
pub(crate) struct Hat {
    m: Mutex<Kuyruk>,
    cv_dolu: Condvar,
    cv_bos: Condvar,
    /// Gönderilen toplam paket sayısı (tüketicinin kilitsiz kısa beklemesi için).
    gonderilen: AtomicUsize,
    kapali_bayrak: AtomicBool,
    /// Tüketicinin art arda kaç kilitsiz beklemesinin süresi dolduğu (paket
    /// gelmeden uykuya geçti). Üretici SB satırı başına [`KISA_BEKLEME`]'den
    /// uzun sürüyorsa tam süreyi yakmak yalnız CPU harcar; sonraki bekleme kısalır.
    ard_basarisiz: AtomicUsize,
}

/// Tüketicinin uykuya dalmadan önce kilitsiz bekleyeceği en uzun süre. Paketler
/// bir SB satırı aralığıyla (onlarca µs) geldiğinden kısa bir bekleme, uyandırma
/// sistem çağrısını (üreticide ~2-3 µs) ve uyuyan çekirdeğin geç uyanmasını
/// önler. Ölçüm (ccvb_t8, 8 iş parçacığı): 0 µs → 25 µs toplam CPU +%10, duvar
/// süresi -1,2 ms; 150 µs toplam CPU +%40 için ek -1,7 ms. 8K 12 bit akışta
/// 25 µs 150 µs ile aynı kazancı verir (t25_12b_t16 -9 ms).
const KISA_BEKLEME: core::time::Duration = core::time::Duration::from_micros(25);

/// Art arda [`ARD_BASARISIZ_ESIK`] beklemenin süresi dolduktan sonra kullanılan
/// kısa kilitsiz bekleme: üretici hızlanırsa (paket erken gelirse) tam süre
/// yeniden açılır, yine de uyanma gecikmesinin kazancı korunur.
const KISA_BEKLEME_YAVAS: core::time::Duration = core::time::Duration::from_micros(5);
const ARD_BASARISIZ_ESIK: usize = 2;

impl Hat {
    pub(crate) fn yeni(bos: Vec<Paket>) -> Self {
        Self {
            m: Mutex::new(Kuyruk {
                dolu: VecDeque::new(),
                bos,
                kapali: false,
            }),
            cv_dolu: Condvar::new(),
            cv_bos: Condvar::new(),
            gonderilen: AtomicUsize::new(0),
            kapali_bayrak: AtomicBool::new(false),
            ard_basarisiz: AtomicUsize::new(0),
        }
    }

    /// Üretici: boş paket bekler; hat kapandıysa (tüketici öldü) `None`.
    fn bos_al(&self) -> Option<Paket> {
        let mut g = self.m.lock();
        loop {
            if let Some(p) = g.bos.pop() {
                return Some(p);
            }
            if g.kapali {
                return None;
            }
            g = self.cv_bos.wait(g);
        }
    }

    fn gonder(&self, p: Paket) {
        let mut g = self.m.lock();
        g.dolu.push_back(p);
        self.gonderilen.fetch_add(1, Ordering::Release);
        self.cv_dolu.notify_one();
    }

    /// Tüketici: dolu paket bekler; üretici bitti ve kuyruk boşsa `None`.
    fn al(&self, okunan: usize) -> Option<Paket> {
        // Kilitsiz kısa bekleme: yeni paket ya da kapanış gelene kadar.
        let sure = if self.ard_basarisiz.load(Ordering::Relaxed) >= ARD_BASARISIZ_ESIK {
            KISA_BEKLEME_YAVAS
        } else {
            KISA_BEKLEME
        };
        let baslangic = std::time::Instant::now();
        let mut tur = 0u32;
        let mut zaman_asimi = false;
        while self.gonderilen.load(Ordering::Acquire) <= okunan
            && !self.kapali_bayrak.load(Ordering::Acquire)
        {
            core::hint::spin_loop();
            tur += 1;
            if tur.is_multiple_of(256) && baslangic.elapsed() > sure {
                zaman_asimi = true;
                break;
            }
        }
        if zaman_asimi {
            self.ard_basarisiz.fetch_add(1, Ordering::Relaxed);
        } else if tur != 0 {
            self.ard_basarisiz.store(0, Ordering::Relaxed);
        }
        let mut g = self.m.lock();
        loop {
            if let Some(p) = g.dolu.pop_front() {
                return Some(p);
            }
            if g.kapali {
                return None;
            }
            g = self.cv_dolu.wait(g);
        }
    }

    fn iade(&self, p: Paket) {
        let mut g = self.m.lock();
        g.bos.push(p);
        self.cv_bos.notify_one();
    }

    /// Üretici bitti (ya da hata/panik): bekleyenleri uyandırır.
    pub(crate) fn kapat(&self) {
        let mut g = self.m.lock();
        g.kapali = true;
        self.kapali_bayrak.store(true, Ordering::Release);
        self.cv_dolu.notify_all();
        self.cv_bos.notify_all();
    }
}

/// Paket tamponlarının bütçe defteri bekçisi (düşünce iade eder).
pub(crate) struct PaketBekcisi<'b> {
    butce: &'b Butce,
    bayt: usize,
}

impl Drop for PaketBekcisi<'_> {
    fn drop(&mut self) {
        if self.bayt > 0 {
            self.butce.birak(self.bayt);
        }
    }
}

/// `PAKET_SAYISI` paketin tamponlarını kapasiteyle (sıfırlamadan) ayırır; her
/// ayırma defterden geçer, böylece tepe bütçe zamanlamadan bağımsızdır.
pub(crate) fn paket_ayir<'b>(
    geo: &Geo,
    lf: Option<&LfFrame>,
    cdef: &CdefState,
    lr: Option<&LrState>,
    butce: &'b Butce,
) -> Result<(Vec<Paket>, PaketBekcisi<'b>)> {
    let mut bekci = PaketBekcisi { butce, bayt: 0 };
    let mut kap = |n: usize, bayt_boy: usize| -> Result<()> {
        butce.ayir(n.saturating_mul(bayt_boy))?;
        bekci.bayt += n.saturating_mul(bayt_boy);
        Ok(())
    };
    let mut px_kap = [0usize; 3];
    for (pl, k) in px_kap.iter_mut().enumerate().take(geo.n_planes) {
        *k = (0..geo.sbh)
            .map(|s| {
                let (a, b) = geo.bayt_araligi(pl, s);
                b - a
            })
            .max()
            .unwrap_or(0);
    }
    let (lf_l, lf_c, lf_b) = lf.map_or((0, 0, 0), LfFrame::satir_hucre_sayilari);
    let (n_noskip, n_idx) = cdef.satir_sayilari(geo.sb_px);
    let n_lr = lr.map_or(0, LrState::satir_birim_sayisi);
    let mut paketler = Vec::new();
    paketler
        .try_reserve_exact(PAKET_SAYISI)
        .map_err(|_| Error::AllocationFailed {
            requested: PAKET_SAYISI * core::mem::size_of::<Paket>(),
        })?;
    for _ in 0..PAKET_SAYISI {
        let mut p = Paket::default();
        for pl in 0..geo.n_planes {
            kap(px_kap[pl], 1)?;
            p.px[pl] = tampon(px_kap[pl])?;
        }
        kap(lf_l, 2)?;
        kap(lf_c, 2)?;
        kap(lf_b, core::mem::size_of::<crate::dsp::lf::Av1Filter>())?;
        p.lf.level_y = tampon(lf_l)?;
        p.lf.level_uv = tampon(lf_c)?;
        p.lf.sbm = tampon(lf_b)?;
        kap(n_noskip, 1)?;
        kap(n_idx, core::mem::size_of::<i32>())?;
        kap(n_lr, core::mem::size_of::<[[LrUnit; 4]; 3]>())?;
        p.noskip = tampon(n_noskip)?;
        p.idx64 = tampon(n_idx)?;
        p.lr = tampon(n_lr)?;
        paketler.push(p);
    }
    Ok((paketler, bekci))
}

/// `n` öğe kapasiteli boş vektör (düşebilir ayırma).
fn tampon<T>(n: usize) -> Result<Vec<T>> {
    let mut v = Vec::new();
    v.try_reserve_exact(n)
        .map_err(|_| Error::AllocationFailed {
            requested: n.saturating_mul(core::mem::size_of::<T>()),
        })?;
    Ok(v)
}

/// Düşünce hattı kapatan bekçi (üretici panik/erken dönüşte tüketiciyi serbest bırakır).
pub(crate) struct KapatBekcisi<'h>(pub(crate) &'h Hat);

impl Drop for KapatBekcisi<'_> {
    fn drop(&mut self) {
        self.0.kapat();
    }
}

/// Üretici tarafı: SB satırı bitince paketi doldurup hatta gönderir.
pub(crate) struct Uretici<'h> {
    pub(crate) hat: &'h Hat,
    pub(crate) geo: Geo,
}

impl Uretici<'_> {
    /// SB satırı `sby` bitti: pikselleri ve süzgeç üst verisini kopyalayıp gönderir.
    pub(crate) fn satir(
        &self,
        pic: &PicBuf,
        lf: Option<&LfFrame>,
        cdef: &CdefState,
        lr: Option<&LrState>,
        sby: usize,
    ) {
        let Some(mut p) = self.hat.bos_al() else {
            return;
        };
        p.sby = sby;
        for pl in 0..self.geo.n_planes {
            let (a, b) = self.geo.bayt_araligi(pl, sby);
            p.px_ofs[pl] = a;
            p.px[pl].clear();
            p.px[pl].extend_from_slice(&pic.data[pl][a..b]);
        }
        if let Some(lf) = lf {
            lf.satir_al(sby, &mut p.lf);
        }
        cdef.satir_al(sby, self.geo.sb_px, &mut p.noskip, &mut p.idx64);
        if let Some(lr) = lr {
            lr.satir_al(sby, self.geo.sb_px, &mut p.lr);
        }
        self.hat.gonder(p);
    }
}

/// Çok karolu akış: bir karo sütununun bir SB satırına ait piksel parçası (kompakt satırlar).
pub(crate) struct Parca {
    /// Düzlem başına parçanın sol kenarı (bayt) ve genişliği (bayt).
    x0: [usize; 3],
    w: [usize; 3],
    /// Düzlem başına kompakt satırlar (`w[p]` bayt aralıksız), `sb_rows[p]` satır.
    px: [Vec<u8>; 3],
}

struct GirdiSt {
    /// SB satırı başına gelen parçalar.
    satirlar: Vec<Vec<Parca>>,
    /// Üretici tarafı bitti ya da hata verdi: eksik satırlar artık gelmeyecek.
    kapali: bool,
    /// Geri dönüşümlü piksel tamponları.
    bos: Vec<Vec<u8>>,
}

/// Çok karolu geri çatım ile süzgeç tüketicisi arasındaki satır gelen kutusu: karo görevleri (geçiş 2)
/// SB satırı bitince parçalarını bırakır; tüketici bir SB satırının tüm karo sütunu parçaları
/// gelince onu alır. Yalnız `Mutex` ile korunan sahiplik devri; ortak değişebilir piksel yok.
pub(crate) struct Girdi {
    m: Mutex<GirdiSt>,
    cv: Condvar,
    n_parca: usize,
}

impl Girdi {
    pub(crate) fn yeni(sbh: usize, n_parca: usize) -> Self {
        let mut satirlar = Vec::new();
        satirlar.resize_with(sbh, Vec::new);
        Self {
            m: Mutex::new(GirdiSt {
                satirlar,
                kapali: false,
                bos: Vec::new(),
            }),
            cv: Condvar::new(),
            n_parca,
        }
    }

    /// Üretici tarafı bitti (başarıyla ya da hatayla): bekleyen tüketiciyi uyandırır.
    pub(crate) fn kapat(&self) {
        let mut g = self.m.lock();
        g.kapali = true;
        self.cv.notify_all();
    }

    fn tampon(&self, n: usize) -> Vec<u8> {
        let mut v = self.m.lock().bos.pop().unwrap_or_default();
        v.clear();
        v.reserve(n);
        v
    }

    /// Karo sütunu parçasını SB satırı `sby` için bırakır: karonun yerel düzlemlerinden
    /// (`tile`, `x_base`/`y_base` ile adreslenir) SB satırının satırlarını ve `[col_start, col_end)`
    /// 4×4 sütun aralığını kopyalar.
    pub(crate) fn ver(
        &self,
        geo: &Geo,
        tile: &PicBuf,
        sby: usize,
        col_start4: usize,
        col_end4: usize,
    ) {
        let mut parca = Parca {
            x0: [0; 3],
            w: [0; 3],
            px: [Vec::new(), Vec::new(), Vec::new()],
        };
        for pl in 0..geo.n_planes {
            let ss_h = if pl == 0 { 0 } else { tile.ss_hor };
            let bpp = tile.bpp;
            let (a, b) = geo.satir_araligi(pl, sby);
            let dst_stride = geo.stride[pl];
            let x0_px = (col_start4 * 4) >> ss_h;
            let x1_px = ((col_end4 * 4) + ss_h) >> ss_h;
            let x0 = (x0_px * bpp).min(dst_stride);
            let x1 = (x1_px * bpp).min(dst_stride);
            let src_stride = tile.stride[pl];
            let src_rows = tile.data[pl].len().checked_div(src_stride).unwrap_or(0);
            // Karo yerel düzlemin satır aralığı: `y_base .. y_base + src_rows`.
            let y0 = a.max(tile.y_base[pl]);
            let y1 = b.min(tile.y_base[pl] + src_rows);
            parca.x0[pl] = x0;
            parca.w[pl] = x1.saturating_sub(x0);
            if x0 >= x1 || y0 >= y1 {
                parca.w[pl] = 0;
                continue;
            }
            let w = x1 - x0;
            let src_x0 = x0 - tile.x_base[pl] * bpp;
            let mut v = self.tampon((b - a) * w);
            v.resize((b - a) * w, 0);
            for y in y0..y1 {
                let so = (y - tile.y_base[pl]) * src_stride + src_x0;
                let d = (y - a) * w;
                v[d..d + w].copy_from_slice(&tile.data[pl][so..so + w]);
            }
            parca.px[pl] = v;
        }
        let mut g = self.m.lock();
        if sby < g.satirlar.len() {
            g.satirlar[sby].push(parca);
        }
        if g.satirlar.get(sby).is_some_and(|s| s.len() >= self.n_parca) {
            self.cv.notify_all();
        }
    }

    /// SB satırı `sby` ve (beklemeden) ardışık, tamamlanmış sonraki satırlar (en çok `en_cok`).
    fn bekle_grup(&self, sby: usize, en_cok: usize) -> Option<Vec<(usize, Vec<Parca>)>> {
        let mut g = self.m.lock();
        loop {
            if g.satirlar[sby].len() >= self.n_parca {
                break;
            }
            if g.kapali {
                return None;
            }
            g = self.cv.wait(g);
        }
        let mut cikti = Vec::new();
        let mut r = sby;
        while r < g.satirlar.len() && cikti.len() < en_cok && g.satirlar[r].len() >= self.n_parca {
            cikti.push((r, core::mem::take(&mut g.satirlar[r])));
            r += 1;
        }
        Some(cikti)
    }

    fn iade(&self, parcalar: Vec<Parca>) {
        let mut g = self.m.lock();
        for p in parcalar {
            for v in p.px {
                if v.capacity() != 0 {
                    g.bos.push(v);
                }
            }
        }
    }
}

/// Hat kapandığında (düşünce) gelen kutusunu kapatan bekçi.
pub(crate) struct GirdiKapatBekcisi<'g>(pub(crate) &'g Girdi);

impl Drop for GirdiKapatBekcisi<'_> {
    fn drop(&mut self) {
        self.0.kapat();
    }
}

/// Tüketicinin sahip olduğu gölge durum.
pub(crate) struct Golge {
    pub(crate) pic: PicBuf,
    pub(crate) lf: Option<LfFrame>,
    pub(crate) cdef: CdefState,
    pub(crate) lr: Option<LrState>,
}

/// Boşta tüketicide üretilecek film grain şablonları isteği.
pub(crate) struct GrainIstegi<'a> {
    pub(crate) bd: BitDepth,
    pub(crate) chroma: crate::frame::ChromaFormat,
    pub(crate) data: &'a crate::bitstream::frame_header::FilmGrainData,
    pub(crate) dsp: &'a crate::dsp::fg::FgDsp,
}

/// Tüketici parametreleri (kare başına sabit).
pub(crate) struct Tuketici<'a> {
    pub(crate) hat: &'a Hat,
    pub(crate) golge: Golge,
    pub(crate) geo: Geo,
    pub(crate) hdr: &'a FrameHeader,
    pub(crate) frame_no: u32,
    pub(crate) lf_dsp: &'a LoopFilterDsp,
    /// Deblocking açıksa karo satırı başlangıçları (tek karoda sıfırlar).
    pub(crate) lf_baslari: Option<Gecici<'a, u8>>,
    pub(crate) uv_lvl: bool,
    pub(crate) cdef: Option<CdefAkis<'a>>,
    pub(crate) pre: Option<LrCdefBackup>,
    pub(crate) lr_kernels: LrKernels,
    pub(crate) bd: BitDepth,
    pub(crate) sb128: bool,
    pub(crate) butce: &'a Butce,
    /// Film grain şablonları: kare başında, ilk paket gelmeden önce üretilir.
    pub(crate) grain: Option<GrainIstegi<'a>>,
    /// İlerlemeli (erken yayınlanmış) referans karesi: kesinleşen satırlar bu yazarla paylaşılan
    /// düzlemlere kopyalanıp yayınlanır (`None`: kare tamamlanınca klasik yayın).
    pub(crate) yayin: Option<crate::decode::progress::PixWriter>,
    /// Çok karolu akışta büyük kopyaları (gölgeye yerleştirme, yayın) paralel yapmak için havuz.
    pub(crate) pool: Option<&'a crate::thread::WorkerPool>,
}

/// `f(0..n)` indekslerini havuzdaki boş işçilerle paralel (en az çağıran iş parçacığıyla) çalıştırır.
pub(crate) fn paralel_calistir(
    pool: Option<&crate::thread::WorkerPool>,
    n: usize,
    f: &(dyn Fn(usize) + Sync),
) {
    let sayac = AtomicUsize::new(0);
    let run = || {
        loop {
            let i = sayac.fetch_add(1, Ordering::Relaxed);
            if i >= n {
                break;
            }
            f(i);
        }
    };
    match pool {
        Some(pool) if n > 1 => {
            let guard = pool.acquire_scope_workers(n - 1);
            let n_spawn = guard.total_threads().min(n).saturating_sub(1);
            let panikledi = pool.scoped_run(n_spawn, &run);
            drop(guard);
            assert!(!panikledi, "paralel kopya görevi panikledi");
        }
        _ => run(),
    }
}

/// Tüketicinin çıktısı.
pub(crate) struct Cikti {
    pub(crate) golge: Golge,
    pub(crate) pre: Option<LrCdefBackup>,
    pub(crate) tools: ToolCounts,
    pub(crate) hata: Option<Error>,
    pub(crate) grain: Option<alloc::boxed::Box<crate::decode::filmgrain::GrainPrep>>,
}

impl Tuketici<'_> {
    /// Hat kapanana kadar paketleri işler.
    pub(crate) fn calis(mut self) -> Cikti {
        let mut tools = ToolCounts::default();
        if let Some(lr) = self.golge.lr.as_ref().filter(|_| self.pre.is_some()) {
            lr.sayac_baslat(&mut tools);
        }
        let mut hata: Option<Error> = None;
        // İlk SB satırı çözülürken boşta olan bu iş parçacığı grain şablonlarını üretir.
        let grain = self
            .grain
            .take()
            .map(|g| crate::decode::filmgrain::on_hazirla(g.bd, g.chroma, g.data, g.dsp));
        let mut okunan = 0usize;
        while let Some(p) = self.hat.al(okunan) {
            okunan += 1;
            if hata.is_none() {
                match self.paket_isle(&p, &mut tools) {
                    Ok(()) => self.yayinla(p.sby),
                    Err(e) => hata = Some(e),
                }
            }
            self.hat.iade(p);
        }
        if hata.is_none() {
            // Hiç paket gelmediyse bile kare burada tamamlanır (yazar düşerse bağımlılar hata alır).
            self.yayinla(self.geo.sbh.saturating_sub(1));
        }
        // Hata varsa yazar burada düşer ve bağımlı kareleri hata ile uyandırır.
        self.yayin = None;
        Cikti {
            golge: self.golge,
            pre: self.pre,
            tools,
            hata,
            grain,
        }
    }

    /// Çok karolu akış: SB satırlarını sırayla gelen kutusundan alır (bir satırın tüm karo sütunu
    /// parçaları gelince), gölge kareye yerleştirir ve süzgeçleri koşturur. Gölge karenin süzgeç
    /// üst verisi (`golge.lf/cdef/lr`) çağıranın birleştirdiği kare düzeyi durumdur. Hazır olan
    /// ardışık satırlar (en çok [`GRUP_SATIRI`]) birlikte alınır: gölgeye yerleştirme ve yayın kopyaları
    /// paralel yapılır, süzgeçler satır sırasıyla sürer.
    pub(crate) fn cok_karo_calis(mut self, girdi: &Girdi) -> Cikti {
        let mut tools = ToolCounts::default();
        if let Some(lr) = self.golge.lr.as_ref().filter(|_| self.pre.is_some()) {
            lr.sayac_baslat(&mut tools);
        }
        let mut hata: Option<Error> = None;
        let mut s = 0usize;
        while s < self.geo.sbh {
            let Some(grup) = girdi.bekle_grup(s, GRUP_SATIRI) else {
                hata = Some(Error::InvalidState("karo parçası eksik (üretici bitti)"));
                break;
            };
            let t_kopya = crate::decode::zaman::simdi();
            self.grup_yerlestir(&grup);
            crate::decode::zaman::bekleme("s_kopya", 0, s as u64, t_kopya);
            let son_satir = grup.last().map_or(s, |g| g.0);
            for (r, _) in &grup {
                if let Err(e) = self.satir_suz_ve_sonrasi(*r, &mut tools) {
                    hata = Some(e);
                    break;
                }
            }
            if hata.is_none() {
                let t_y = crate::decode::zaman::simdi();
                self.yayinla(son_satir);
                crate::decode::zaman::bekleme("s_yay", 0, son_satir as u64, t_y);
            }
            for (_, p) in grup {
                girdi.iade(p);
            }
            if hata.is_some() {
                break;
            }
            s = son_satir + 1;
        }
        // Hata varsa yazar burada düşer ve bağımlı kareleri hata ile uyandırır.
        self.yayin = None;
        Cikti {
            golge: self.golge,
            pre: self.pre,
            tools,
            hata,
            grain: None,
        }
    }

    /// Bir grup ardışık SB satırının karo parçalarını gölge kareye yerleştirir (satır aralıkları
    /// ayrık dilimlere bölünüp paralel).
    fn grup_yerlestir(&mut self, grup: &[(usize, Vec<Parca>)]) {
        let (Some(&(ilk, _)), Some(&(son, _))) = (grup.first(), grup.last()) else {
            return;
        };
        struct Is<'a> {
            pl: usize,
            y0: usize,
            dst: &'a mut [u8],
        }
        let geo = self.geo;
        let n_th = self.pool.map_or(1, |p| p.n_threads()).max(1);
        let mut isler: Vec<Is<'_>> = Vec::new();
        let [dy, du, dv] = &mut self.golge.pic.data;
        for (pl, plane) in [dy, du, dv].into_iter().enumerate().take(geo.n_planes) {
            let stride = geo.stride[pl];
            let (a0, _) = geo.satir_araligi(pl, ilk);
            let (_, b1) = geo.satir_araligi(pl, son);
            let toplam = b1.saturating_sub(a0);
            if toplam == 0 || stride == 0 {
                continue;
            }
            let a_bayt = a0 * stride;
            let b_bayt = (b1 * stride).min(plane.len());
            let win = &mut plane[a_bayt..b_bayt];
            let dilim = (toplam / (2 * n_th)).clamp(4, 64);
            let mut y = a0;
            for c in win.chunks_mut(dilim * stride) {
                let rows = c.len() / stride;
                isler.push(Is { pl, y0: y, dst: c });
                y += rows;
            }
        }
        let kuyruk = Mutex::new(isler);
        let n = kuyruk.lock().len();
        let calistir = |_i: usize| {
            let Some(is) = kuyruk.lock().pop() else {
                return;
            };
            let stride = geo.stride[is.pl];
            let rows = is.dst.len() / stride;
            for (r, parcalar) in grup {
                let (a, b) = geo.satir_araligi(is.pl, *r);
                let (lo, hi) = (a.max(is.y0), b.min(is.y0 + rows));
                if lo >= hi {
                    continue;
                }
                for p in parcalar {
                    let w = p.w[is.pl];
                    if w == 0 {
                        continue;
                    }
                    for y in lo..hi {
                        let d = (y - is.y0) * stride + p.x0[is.pl];
                        let so = (y - a) * w;
                        is.dst[d..d + w].copy_from_slice(&p.px[is.pl][so..so + w]);
                    }
                }
            }
        };
        // Küçük gruplarda (ya da havuz yokken) sıralı: eşzamanlama maliyeti kazancı aşar.
        let boy: usize = (0..geo.n_planes)
            .map(|pl| {
                let (a0, _) = geo.satir_araligi(pl, ilk);
                let (_, b1) = geo.satir_araligi(pl, son);
                b1.saturating_sub(a0) * geo.stride[pl]
            })
            .sum();
        let pool = self.pool.filter(|_| boy >= PARALEL_KOPYA_ESIGI);
        paralel_calistir(pool, n, &calistir);
    }

    /// SB satırı `s` işlendikten sonra kesinleşen satırları paylaşılan düzlemlere yayınlar.
    ///
    /// Kesinleşme: LF(`s`) `s − 1`in alt altı pikselini, CDEF bandı `s`nin son bandının altındaki
    /// iki satırı bir sonraki satıra bırakır; LR(`s`) penceresi `[sb_px·s − 8, sb_px·(s + 1) − 8)`.
    /// Üç durumda da `sb_px·(s + 1) − 8` luma satırı (kroma: `>> ss_ver`) kesindir; son satırda
    /// kare tamamen kesinleşir. Doğrulama kipinde (`AV1OXIDE_M4_DOGRULA`) erken yayınlanan önek
    /// son gölge kareyle bayt bayt karşılaştırılır.
    fn yayinla(&mut self, s: usize) {
        let Some(w) = self.yayin.as_mut() else {
            return;
        };
        let son = s + 1 >= self.geo.sbh;
        let rows = if son {
            self.golge.pic.height
        } else {
            ((s + 1) * self.geo.sb_px).saturating_sub(8)
        };
        let rows = u32::try_from(rows).unwrap_or(u32::MAX);
        if son || rows > w.published() {
            let pic = &self.golge.pic;
            let src = [&pic.data[0][..], &pic.data[1][..], &pic.data[2][..]];
            if son && crate::decode::progress::dogrulama_acik() {
                assert!(
                    w.onek_ayni_mi(src),
                    "erken yayınlanan satırlar süzgeç sonrası değişti (kesinleşme hesabı yanlış)"
                );
            }
            match self.pool {
                Some(pool) => {
                    let kos = |n: usize, f: &(dyn Fn(usize) + Sync)| {
                        paralel_calistir(Some(pool), n, f);
                    };
                    w.publish_rows_par(src, rows, 256 * 1024, &kos);
                }
                None => w.publish_rows(src, rows),
            }
        }
    }

    fn paket_isle(&mut self, p: &Paket, tools: &mut ToolCounts) -> Result<()> {
        let k = p.sby;
        for pl in 0..self.geo.n_planes {
            let a = p.px_ofs[pl];
            self.golge.pic.data[pl][a..a + p.px[pl].len()].copy_from_slice(&p.px[pl]);
        }
        if let Some(lf) = self.golge.lf.as_mut() {
            lf.satir_koy(k, &p.lf);
        }
        self.golge
            .cdef
            .satir_koy(k, self.geo.sb_px, &p.noskip, &p.idx64);
        if let Some(lr) = self.golge.lr.as_mut() {
            lr.satir_koy(k, self.geo.sb_px, &p.lr);
        }
        self.satir_suz_ve_sonrasi(k, tools)
    }

    /// SB satırı `k` gölge karede yüklüyken (pikseller ve süzgeç üst verisi hazır) deblocking(`k`) ve
    /// sonraki aşamaları koşturur.
    fn satir_suz_ve_sonrasi(&mut self, k: usize, tools: &mut ToolCounts) -> Result<()> {
        // Deblocking(k): `k − 1`in alt altı pikselini de kesinleştirir.
        if let (Some(lf), Some(starts)) = (self.golge.lf.as_mut(), self.lf_baslari.as_ref())
            && k < lf.sbh
        {
            let t0 = crate::decode::zaman::simdi();
            lf.satir_suz(
                &mut self.golge.pic,
                self.hdr,
                self.frame_no,
                self.lf_dsp,
                k,
                starts,
                self.geo.n_planes > 1,
                self.uv_lvl,
            );
            crate::decode::zaman::bekleme("s_lf", 0, k as u64, t0);
        }
        self.satir_sonrasi(k, tools)
    }

    /// SB satırı `s` yüklenip deblocking'i bittikten sonraki aşamalar.
    ///
    /// * LR sınır yedeği: şerit sınırı satırları (`b − 2 .. b + 1`, SB satırı içinde)
    ///   `LF(s)` sonrası kesindir ve CDEF onları değiştirmeden **önce** alınır.
    /// * CDEF: `s`nin son bandı altındaki iki satır `LF(s + 1)` ile kesinleşir,
    ///   bu yüzden o bant bir sonraki satırla birlikte süzülür; diğer bantlar
    ///   hemen. Son satırda kalan bütün bantlar süzülür.
    /// * LR(`s`): şerit penceresi `[64·s − 8, 64·(s + 1) − 8)`; ilk satır dışında
    ///   `s − 1`in son bandı ile `s`nin son bant dışı bantları CDEF sonrasıdır.
    ///   Son satırın penceresi kare sonuna kadar uzandığından tüm CDEF'ten sonra.
    fn satir_sonrasi(&mut self, s: usize, tools: &mut ToolCounts) -> Result<()> {
        let sb_px = self.geo.sb_px;
        let son = s + 1 >= self.geo.sbh;
        if let Some(pre) = self.pre.as_mut() {
            pre.yakala(&self.golge.pic, s * sb_px, (s + 1) * sb_px);
        }
        let t_cdef = crate::decode::zaman::simdi();
        if let Some(cdef) = self.cdef.as_mut() {
            let bant = sb_px / 8;
            let n = cdef.bant_sayisi();
            let b0 = if s == 0 { 0 } else { s * bant - 1 };
            let b1 = if son { n } else { (s + 1) * bant - 1 };
            cdef.bantlar(
                &mut self.golge.pic,
                &self.golge.cdef,
                tools,
                self.frame_no,
                b0.min(n)..b1.min(n),
            )?;
        }
        crate::decode::zaman::bekleme("s_cdef", 0, s as u64, t_cdef);
        let t_lr = crate::decode::zaman::simdi();
        if let (Some(lr), Some(pre)) = (self.golge.lr.as_ref(), self.pre.as_ref())
            && s < crate::decode::lr::sb_satir_sayisi(lr, self.sb128)
        {
            crate::decode::lr::sb_satiri(
                &mut self.golge.pic,
                pre,
                lr,
                self.sb128,
                self.bd,
                &self.lr_kernels,
                tools,
                self.frame_no,
                self.butce,
                s,
            )?;
        }
        crate::decode::zaman::bekleme("s_lr", 0, s as u64, t_lr);
        Ok(())
    }
}
