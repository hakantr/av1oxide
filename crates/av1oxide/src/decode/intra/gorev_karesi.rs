//! Kare içi görev grafiğiyle çok iş parçacıklı kare çözümü (M4-D K4 adım 2). Varsayılan yol:
//! uygun her MT karesi (`max_frame_delay = 1`) bununla çözülür; `AV1OXIDE_M4D_MT=0` geçiş dönemi
//! boyunca eski yola (SB satırı boru hattı / karo paralel birleştirme) döner.
//!
//! Görevler (dav1d `thread_task.c`; kuyruk [`crate::decode::gorev::Zamanlayici`]):
//!
//! * `Karo(t, s)` (dav1d `TILE_RECONSTRUCTION`): karo `t`nin SB satırı `s`. Pikseller karo yerel
//!   şeritte çözülür ve satır biter bitmez [`ParcaYazar`] ile paylaşılan kare düzleminin karo sütunu
//!   aralığına yazılır (kilitsiz; satır aralıklı birleştirme kopyası yok). Aynı karonun sıradaki
//!   satırı kilitsiz sürdürülür (dav1d `found_unlocked`). Kareler arası hatta sıradaki satır referans
//!   karelerin ilerlemesini bekliyorsa zincir askıya alınır: görev kuyruğa döner, işçi bloklanmaz
//!   ([`KareGrafigi::surdur`]).
//! * `Suzgec(s)` (dav1d `DEBLOCK_COLS/ROWS`, satırlar arası **sıralı**): satır `s`nin bırakılmış
//!   metaveri parçalarını kareye birleştirir, deblocking satırı `s`yi koşar, satırın CDEF / LR
//!   sınır yedeklerini (deblocking sonrası, CDEF öncesi; dav1d `copy_lpf`) ve süzgeç görevlerinin
//!   okuyacağı metaveri kopyasını çıkarır. Hazırlık: satır `s`nin bütün karo parçaları geldi ve
//!   `Suzgec(s − 1)` bitti.
//! * `Cdef(s)` (dav1d `CDEF` → `LOOP_RESTORATION` düşüşü, satırlar arası **paralel**): bölge
//!   `R(s) = [S·s − 8, S·s + S − 8)` (son satırda düzlem sonuna) üzerinde CDEF ve ardından LR. Komşu
//!   bölgelerin satırları yalnız yedeklerden okunur, bu yüzden tek bağımlılık `Suzgec(s)`dir.
//!   (Ayrı `Lr(s)` görevi denendi, deneme 4: ölçüde fark yok; tek görev daha az kuyruk işi.)
//! * `Yayin(s)` (dav1d `RECONSTRUCTION_PROGRESS`): ayrı görev değil; `max_frame_delay = 1`de bekleyen
//!   yoktur, kare sonunda tek yayın (D4 referans satırları).
//!
//! ## Piksel sahipliği (jeton pencereleri)
//!
//! Kare düzlemi görev boyunca [`PixShared`]dedir. Karo parçaları SB satırının karo sütunu bayt
//! aralığına yazılır (parça başına tek talep, [`ParcaYazar`]). Süzgeçler düzlemi kurulumda sabit,
//! ayrık **birimlere** bölünmüş biçimde görür ([`BirimPencereleri`]): `A(s) = [S·s − 8, S·s)`,
//! `B(s) = [S·s, S·s + S − 8)`. `Suzgec(s)` `A(s) + B(s) + A(s + 1)`i (deblocking `S·s − 7`den okur,
//! `S·s + S`ye dek yazar), `Cdef(s)` `A(s) + B(s)`yi talep eder. Bağımlılıklar talepleri
//! ayrık kılar (`Suzgec(s + 1)` ile `Cdef(s)` ayrık birimlerdedir); çakışan talep `panic!` verir.
//!
//! ## Metaveri akışı (sahiplik devri; `unsafe` yok)
//!
//! * Karo boyunca süren durum ([`KaroIsi`]): `KaroDurumu` (MSAC, CDF, `dq`, `lflvl`, `lr_ref`),
//!   blok bağlamları, refmvs karo ızgarası, segment haritası, sayaçlar ve önceki şeridin süzülmemiş
//!   son satırları (intra kenarı; karolar kare düzlemini okumaz).
//! * Satır başına çatallanan metaveri ([`SatirParcasi`]): LF maskeleri, CDEF girdileri, LR işlem
//!   günlüğü. Kare metaverisi (LF/CDEF/LR durumu) tek sahipte ([`Sahip`]) kilit altındadır.
//!   `Karo(t, s)` sahibi `try_lock` ile alabilirse parçayı (ve bekleyenleri) hemen birleştirir; sahip
//!   meşgulse parçayı bekleyenler listesine bırakır, sahibi sonra alan ya da `Suzgec(s)` birleştirir.
//!   Bekleyen sayısı sınırlıdır ([`YATAN_SINIRI`]); dolunca teslim eden sahibi bekler. Birleştirmeler
//!   satır ve karo sütunu bölgelerinde ayrıktır; LR işlem günlüğünün karo içi sırası korunur.
//! * `Cdef(s)` / `Lr(s)` kare metaverisini okumaz: `Suzgec(s)` bölgenin okuduğu satırları
//!   ([`CdefState::satir_kopyasi`], [`LrState::satir_kopyasi`]) ve sınır yedeklerini satırın
//!   yuvasına bırakır.
//! * Kare sonunda (bütün görevler bitince) karo durumlarından segment haritası, temporal MV ızgarası,
//!   sayaçlar ve güncelleme karosunun CDF'si alınır; düzlem `PixShared`den geri alınır.
//!
//!
//! ## Bellek bütçesi (belirlenimli rezervasyon)
//!
//! Görevlerde açılan tamponların ayrılma sırası iş parçacığı zamanlamasına bağlıdır. Bütçe defterine
//! (`Config::allocation_limit`, `Decoder::allocation_peak`) bu yüzden görevlerden yazılmaz: kare
//! başında, tek iş parçacığında, görevlerin aynı anda tutabileceği bütün tamponların üst sınırı `U`
//! ([`Rezervasyon`]) defterden ayrılır ve kare sonunda bırakılır. `U` yalnız başlık, karo
//! geometrisi, `n_threads` ve kare başı canlı deftere bağlıdır; aynı girdi ve yapılandırmayla tepe
//! her koşuda aynıdır.
//! Görevlerin gerçek ayırmaları ayrı, sınırsız bir ölçüm defterine yazılır; kare sonunda tepesi
//! `U` ile karşılaştırılır ([`m4d_rezervasyon_olcumu`]). Üst sınırı belirlenimli kılan yapısal
//! sınırlar: bir karo zincirini aynı anda tek işçi sürer (koşan zincir ≤ `min(n_isci, n_karo)`);
//! kareler arası hatta askıya alınabilen açık zincir sayısı da sınırlıdır ([`acik_zincir_sayisi`]);
//! ertelenen yazım ve bekleyen parça sayıları zincir başına sınırlıdır ([`YAZ_BEKLEME_SINIRI`],
//! [`YATAN_SINIRI`]). Sınır verilmişken düzlem şeridi ve MV ızgarası havuzları kullanılmaz (eski
//! yolun havuz kuralı).
//!
//! Bellek kısması: `U`, kare başındaki canlı defter (kalıcı taban + bu karenin tamponları) ile tek
//! işçili `U(1)` toplamını aşarsa işçi sayısı buna sığana dek azaltılır (en az bir işçi). Karenin
//! tepesi böylece tek işçili grafiğin kare tepesinin iki katını aşmaz; karar sınırdan bağımsızdır
//! ([`m4d_kisma_olcumu`]).
//!
//! Tanılama: `AV1OXIDE_M4_ZAMAN=<dosya>` ile görev, birleştirme ve süzgeç adımı süreleri zaman
//! çizelgesine yazılır (`g_*` olayları; kapalıyken kanca başına tek `bool` okuması).
//! `AV1OXIDE_M4D_U_IZ=1` her karenin rezervasyon bileşenlerini ve ölçülen tepeyi stderr'e yazar.
//!
//! Kapsam: havuz paralel, iz yok, iki geçiş yok, erken yayın yok (`max_frame_delay = 1`), superres
//! yok, `allow_intrabc` yok (bu kareler eski yola düşer), karo satırları kareyi boşluksuz örter.

#![forbid(unsafe_code)]

use super::baglam::{GorevBaglami, KareBaglami, KareHedefleri, McDurum};
use super::sb_dongusu::{KaroDurumu, StSuzgec};
use super::*;
use crate::decode::cdef::{CdefAkis, CdefKaynak, CdefState};
use crate::decode::gorev::{Gorev, GorevTuru, Grafik, Zamanlayici};
use crate::decode::lr::{LrCdefBackup, LrKernels, LrState, SinirYedegi};
use crate::decode::progress::{
    BirimPencereleri, Dinleyen, ParcaGeo, ParcaKaynak, ParcaYazar, PixShared, PixWriter,
};
use crate::decode::zaman;
use crate::sync::Mutex;
use alloc::boxed::Box;
use core::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::OnceLock;

/// Görev grafiği yolu zorlaması (`255` = ortam değişkeni `AV1OXIDE_M4D_MT`).
static M4D_MT_ZORLA: AtomicU8 = AtomicU8::new(255);
/// Görev grafiğiyle çözülen kare sayısı (tanılama; testler yolun kullanıldığını doğrular).
static M4D_MT_KARE: AtomicU64 = AtomicU64::new(0);
/// Test sayacı: D1 ile çözülen kare sayısı.
#[cfg(test)]
pub(crate) static D1_KARE_TEST: AtomicU64 = AtomicU64::new(0);
/// Test kancası: `true` iken D1 eşiği `0`dır (`AV1OXIDE_D1_ESIK=0` gibi; kareler arası hattın
/// uygun her karesinde D1). Önbellekteki akışların hiçbiri eşiği varsayılan ayarda geçmez.
#[cfg(test)]
pub(crate) static D1_ZORLA_TEST: AtomicBool = AtomicBool::new(false);
/// Rezervasyon ölçümü (tanılama): kareler boyunca `U` toplamı, ölçülen görev tepesi toplamı ve
/// tepenin `U`yu aştığı kare sayısı.
static M4D_U_TOPLAM: AtomicU64 = AtomicU64::new(0);
static M4D_GERCEK_TOPLAM: AtomicU64 = AtomicU64::new(0);
static M4D_U_ASIM: AtomicU64 = AtomicU64::new(0);
/// Bellek kısması (tanılama): işçi sayısı azaltılan kare sayısı ve azaltılan işçi toplamı.
static M4D_KISMA_KARE: AtomicU64 = AtomicU64::new(0);
static M4D_KISMA_ISCI: AtomicU64 = AtomicU64::new(0);

/// Rezervasyon ölçümü: (`U` toplamı, ölçülen görev tepesi toplamı, tepenin `U`yu aştığı kare
/// sayısı). Süreç başından beri biriken değerlerdir; testler fark alır.
#[must_use]
pub(crate) fn m4d_rezervasyon_olcumu() -> (u64, u64, u64) {
    (
        M4D_U_TOPLAM.load(Ordering::Relaxed),
        M4D_GERCEK_TOPLAM.load(Ordering::Relaxed),
        M4D_U_ASIM.load(Ordering::Relaxed),
    )
}

/// Bellek kısması ölçümü: (işçi sayısı azaltılan kare sayısı, azaltılan işçi toplamı). Süreç
/// başından beri biriken değerlerdir; testler fark alır.
#[must_use]
pub(crate) fn m4d_kisma_olcumu() -> (u64, u64) {
    (
        M4D_KISMA_KARE.load(Ordering::Relaxed),
        M4D_KISMA_ISCI.load(Ordering::Relaxed),
    )
}

/// `AV1OXIDE_M4D_U_IZ=1`: kare başına rezervasyon izi (stderr).
fn rezervasyon_izi() -> bool {
    static K: OnceLock<bool> = OnceLock::new();
    *K.get_or_init(|| std::env::var("AV1OXIDE_M4D_U_IZ").as_deref() == Ok("1"))
}

/// Görev grafiği yolu açık mı? Varsayılan açık; `AV1OXIDE_M4D_MT=0` eski yola dönüş anahtarıdır
/// (zorlama [`m4d_mt_ayarla`]).
pub(crate) fn m4d_mt_acik() -> bool {
    match M4D_MT_ZORLA.load(Ordering::Relaxed) {
        255 => {}
        k => return k != 0,
    }
    static K: OnceLock<bool> = OnceLock::new();
    *K.get_or_init(|| std::env::var("AV1OXIDE_M4D_MT").as_deref() != Ok("0"))
}

/// Yolu ortamdan bağımsız ayarlar: `0` kapalı, `1` açık, `255` ortama dön.
pub(crate) fn m4d_mt_ayarla(k: u8) {
    M4D_MT_ZORLA.store(k, Ordering::Relaxed);
}

/// Süreç boyunca görev grafiğiyle çözülen kare sayısı.
pub(crate) fn m4d_mt_kare_sayisi() -> u64 {
    M4D_MT_KARE.load(Ordering::Relaxed)
}

/// M4-E kipi (`AV1OXIDE_M4E`): ayarsızken `2` (varsayılan açık); `0` kapatır (eski yol: iki geçiş /
/// karo paralel). `1`: yalnız CDF'si kare başında bilinen kareler grafikte; `3`: CDF zinciri üreten
/// büyük, az karolu kareler eski yolun iki geçişli bölünmesinde. Tanınmayan değer `0`dır.
fn m4e_kip() -> u8 {
    static K: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *K.get_or_init(|| match std::env::var("AV1OXIDE_M4E").as_deref() {
        Err(_) | Ok("2") => 2,
        Ok("1") => 1,
        Ok("3") => 3,
        Ok(_) => 0,
    })
}

/// Kareler arası hatta (`n_fc > 1`) kare görev grafiği açık mı (varsayılan açık; `AV1OXIDE_M4E=0` kapatır).
pub(crate) fn m4e_acik() -> bool {
    m4e_kip() != 0
}

/// Kip `2`: kare sonu CDF'si karo çözümüne bağlı (`refresh_context`) kareler de grafikte
/// (kip `1`: yalnız CDF'si kare başında bilinen kareler; ötekiler iki geçişli eski yolda).
pub(crate) fn m4e_hepsi() -> bool {
    m4e_kip() == 2
}

/// M4-E: tmvs ızgarası SB satırı başına yayınlanır (`AV1OXIDE_M4E_TMVS=0` kapatır; dav1d `entropy_progress`).
pub(crate) fn m4e_tmvs_satir() -> bool {
    static K: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *K.get_or_init(|| std::env::var("AV1OXIDE_M4E_TMVS").as_deref() != Ok("0"))
}

/// M4-E: CDF zinciri kareleri için güncelleme karosunun yalnız ayrıştırma ön geçişi (varsayılan açık;
/// `AV1OXIDE_M4E_ONPASS=0` kapatır). Kare sonu CDF'si bağımlı kareye karo çözümünü beklemeden gider.
pub(crate) fn m4e_on_gecis() -> bool {
    static K: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *K.get_or_init(|| std::env::var("AV1OXIDE_M4E_ONPASS").as_deref() != Ok("0"))
}

/// D1: ayrıştırma (geçiş 1) ile yeniden yapılandırma (geçiş 2) ayrı görevler (`AV1OXIDE_D1=0` kapatır).
/// Adres alanı sınırı (`ulimit -v`) varsa D1 kapalıdır: karo başına en kötü durum bant kapasitesi
/// (sanal) yüzlerce MB adres alanı ister; ölçüm: sepe t16'da D1 açıkken VmPeak 5,7 GB, kapalıyken
/// 4,3 GB, ve sınırlı adres alanında D1'li çözüm 5,4 GB'ta `AllocationFailed` veriyordu.
pub(crate) fn d1_acik() -> bool {
    static K: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *K.get_or_init(|| {
        std::env::var("AV1OXIDE_D1").as_deref() != Ok("0")
            && super::iki_gecis::adres_siniri_var() != Some(true)
    })
}

/// Karo satırları referans ilerlemesini işçi bloklamadan beklesin mi (`AV1OXIDE_BEKLEMESIZ=0` kapatır)?
fn beklemesiz() -> bool {
    static K: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *K.get_or_init(|| std::env::var("AV1OXIDE_BEKLEMESIZ").as_deref() != Ok("0"))
}

/// Karo zinciri, süzgecin en çok bu kadar satır önünde öncelik aramadan sürer (8K ölçümünde 1–8 arası
/// eş değer).
const ILERI_SATIR: usize = 4;

/// D1 eşiği: sıkıştırılmış kare baytı (karo verilerinin toplamı) x bölen >= kare pikseli (genişlik x
/// yükseklik) ise D1 (`AV1OXIDE_D1_ESIK`, `0` = hep). Bölen 96 (8K karede yaklaşık 345 KB) ölçümle
/// seçildi (8K, ort. ms; D1 kapalı / 256 / 128 / 96): sepe 1523 / 1209 / 1229 / 1350, itec 715 / 724 /
/// 722 / 712, jellyfin sdr 793 / 809 / 802 / 794, hdr 691 / 695 / 695 / 688. 96'dan büyük bölenler
/// itec ve jellyfin'de D1 kapalıya göre anlamlı yavaşlar (hafif karelerde ayrı ayrıştırma görevi
/// kritik yolu uzatır); 96 bu akışlarda nötr kalır ve ayrıştırma ağır karelerde (sepe) kazandırır.
fn d1_esik() -> usize {
    #[cfg(test)]
    if D1_ZORLA_TEST.load(Ordering::Relaxed) {
        return 0;
    }
    static K: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *K.get_or_init(|| {
        std::env::var("AV1OXIDE_D1_ESIK")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(96)
    })
}

/// D1'in açıldığı en küçük kare (piksel; 3840 x 2160).
const D1_ASGARI_PX: usize = 3840 * 2160;

/// D1 kuralı (ortam anahtarından bağımsız): `bolen == 0` her karede D1 (tanı ve test zorlaması);
/// aksi hâlde ayrıştırma ağırlıklı (`bayt x bolen >= px`), büyük (`px >= 3840 x 2160`) ve az karolu
/// (`2 x karo <= n_threads`) kare. D1'in kazancı tek karonun uzun ayrıştırma zincirini satır
/// yeniden yapılandırmasıyla örtüştürmekten gelir; bedeli ayrıştırma şeridinin yazılıp
/// okunmasıdır. Ölçüm (898544d, D1 açık / kapalı, duvar ms; görev süresi toplamı):
/// - sepe 8K t16 (kare başına 1-2 karo): 1351 / 1515; görev 29,5 / 31,8 s.
/// - test25 8K 4:4:4 (11-39 karo; karolar iş parçacıklarını zaten doldurur): t4 253 / 234, t8 164 /
///   145, 12 bit t16 173 / 154; görev +%9..+%22.
/// - test10103 6144 x 384 (1-3 karo, 6 SB satırı): t16 147 / 141; görev 154 / 108 ms.
fn d1_kurali(bayt: usize, px: usize, karo: usize, n_threads: usize, bolen: usize) -> bool {
    bolen == 0
        || (bayt.saturating_mul(bolen) >= px
            && px >= D1_ASGARI_PX
            && karo.saturating_mul(2) <= n_threads)
}

/// D1'e uygun kare mi (`bayt` sıkıştırılmış kare verisi, `px` kare pikseli, `karo` karo sayısı,
/// `n_threads` havuz iş parçacığı sayısı; ortam anahtarı ve eşik, [`d1_kurali`])? Kare kabulünde
/// (`decoder`) uçuştaki kare sınırı için de kullanılır.
pub(crate) fn d1_agir_kare(bayt: usize, px: usize, karo: usize, n_threads: usize) -> bool {
    d1_acik() && d1_kurali(bayt, px, karo, n_threads, d1_esik())
}

/// Kip `3`: CDF zinciri üreten kareler yalnız eski yolun iki geçişli bölünmesi (büyük, az karolu
/// kareler) devredeyse eski yolda; ötekiler grafikte.
pub(crate) fn m4e_iki_gecise_birak() -> bool {
    m4e_kip() == 3
}

/// Kare görev grafiğine uygun mu? (Çağıran: havuz paralel, iz/iki geçiş/erken yayın yok.)
/// Bayrak açıkken eski yola düşen kareler nedeniyle zaman çizelgesine yazılır (`g_eski`:
/// 1 `allow_intrabc`, 2 superres, 3 karo satırları, 4 süzgeç izi).
pub(super) fn uygun(hdr: &FrameHeader, sb128: bool) -> bool {
    let neden = uygun_neden(hdr, sb128);
    if neden != 0 && neden != 99 {
        crate::decode::zaman::olay("g_eski", 0, neden);
    }
    neden == 0
}

/// [`uygun`]un yan etkisiz hâli: `0` uygun, değilse `g_eski` nedeni.
fn uygun_neden(hdr: &FrameHeader, sb128: bool) -> u64 {
    if !m4d_mt_acik() {
        return 99;
    }
    if hdr.allow_intrabc {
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
    }
}

/// Kareler arası hatta (`n_fc >= 2`) görev grafiği (`AV1OXIDE_M4E`) bu kareyi çözecek mi?
/// `decode_frame` (çözüm yolu) ve `Decoder::kare_rezervasyonu` (gönderimde `U`) aynı işlevi
/// kullanır (`izle`: uygunsuzluk nedeni zaman çizelgesine yazılır). İz/probe kapalıdır varsayılır
/// (açıkken çağıran grafiği ayrıca kapatır).
pub(crate) fn m4e_graf_kosulu(
    hdr: &FrameHeader,
    sb128: bool,
    n_threads: usize,
    paralel: bool,
    erken_var: bool,
    izle: bool,
) -> bool {
    let n_tiles = usize::from(hdr.tiling.rows) * usize::from(hdr.tiling.cols);
    let parallel_tiles = paralel && n_tiles > 1;
    m4e_acik()
        // Zorlanmış iki geçişli çözüm (testler, `AV1OXIDE_M4_IKIGECIS=1`) eski yolu sınar.
        && !matches!(super::iki_gecis::kip(), super::iki_gecis::Kip::Zorla)
        // Tek karolu karede paralellik yalnız süzgeçlerdedir; SB satırı boru hattı (eski yol) daha iyi.
        && n_tiles >= 2
        && (!(hdr.refresh_context && hdr.refresh_frame_flags != 0)
            || m4e_hepsi()
            || (m4e_iki_gecise_birak()
                && !(parallel_tiles
                    && erken_var
                    && n_tiles <= 16
                    && n_tiles <= n_threads
                    && (hdr.width[0] as usize).saturating_mul(hdr.height as usize) >= 16_000_000)))
        && paralel
        && if izle {
            uygun(hdr, sb128)
        } else {
            uygun_neden(hdr, sb128) == 0
        }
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

/// Bir SB satırının kareye devredilen metaverisi (pikseller [`ParcaYazar`] ile doğrudan düzlemde).
struct SatirParcasi {
    /// Satır aralığı (4×4): `[y0, y1)`, `y1` kare yüksekliğine kırpılmış.
    y0: usize,
    y1: usize,
    /// Karonun son satırı (sonraki karo satırının LF üst bağlamını taşır).
    son: bool,
    lf: Option<crate::decode::loopfilter::LfFrame>,
    cdef: CdefState,
    lr: Option<LrState>,
    /// Ölçüm defterine yazılan yığın baytı (birleştirilince düşülür).
    bayt: usize,
}

/// `Suzgec(s)`nin satırın süzgeç görevlerine bıraktığı sınır yedekleri (deblocking sonrası, CDEF
/// öncesi; dav1d `copy_lpf`). `Cdef(s)` ve `Cdef(s + 1)` okur.
struct SatirYedegi {
    /// Satıra düşen LR şerit sınırları (`b_k ∈ [S·s, S·s + S)`).
    lr: Option<LrCdefBackup>,
    /// CDEF dikişi: bölge sonu `b = (S·s + S − 8) >> ss_ver` için `b − 2 .. b + 1` (düzlem başına
    /// dört satır; son satırda boş). İlk iki satır `Cdef(s + 1)`in üst, son ikisi `Cdef(s)`in alt
    /// komşusudur.
    cdef: [Vec<u8>; 3],
}

/// `Suzgec(s)`nin satırın süzgeç görevlerine bıraktığı metaveri kopyaları.
#[derive(Default)]
struct SatirMeta {
    cdef: Option<CdefState>,
    lr: Option<LrState>,
    /// Ölçüm defterine yazılan yığın baytı (`Cdef(s)` bitince düşülür).
    bayt: usize,
}

/// Süzgeç görevlerinin paylaştığı değişmez bağlam.
struct Suzgecler<'g> {
    cdef: Option<CdefAkis<'g>>,
    /// LR açık (kare durumu var ve süzgeç isteniyor).
    lr: bool,
    restore_planes: u8,
    lr_kernels: LrKernels,
    sb128: bool,
    bd: BitDepth,
    frame_no: u32,
    /// Görev içi ölçüm defteri (sınırsız; bkz. modül belgesi, bellek bütçesi).
    butce: &'g Butce,
}

impl Suzgecler<'_> {
    /// Satır başına süzgeç görevi sayısı (`Suzgec` hariç).
    fn satir_gorevi(&self) -> usize {
        usize::from(self.cdef.is_some() || self.lr)
    }

    /// `Suzgec(s)` bitince kuyruğa giren ilk süzgeç görevi.
    fn ilk_gorev(&self, s: u32) -> Option<Gorev> {
        (self.satir_gorevi() != 0).then_some(Gorev {
            s,
            tur: GorevTuru::Cdef,
            karo: 0,
        })
    }
}

/// İşçi başına bağlam (dav1d `Dav1dTaskContext`): karo çözüm tamponları, süzgeç sayaçları ve CDEF
/// çalışma tamponları.
pub(super) struct Isci<'g> {
    scratch: Option<Scratch>,
    tools: ToolCounts,
    cdef: Option<CdefKaynak<'g>>,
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
    /// `ust`ün ölçüm defterine yazılan baytı.
    ust_bayt: usize,
    /// D1: ayrıştırma bandı (karo boyunca; yalnız D1 karelerinde).
    tape: Option<super::iki_gecis::TileTape>,
}

/// D1: karonun yeniden yapılandırma (geçiş 2) durumu. Ayrıştırma bitince ayrıştırma durumundan
/// (`KaroIsi`) devralınır: refmvs ızgarası (OBMC komşu MV), bant ve araç sayaçları.
struct RekIsi {
    blocks: Blocks,
    refmvs: RefMvs,
    tape: Option<super::iki_gecis::TileTape>,
    tools: ToolCounts,
    ust: Option<[Vec<u8>; 3]>,
    ust_bayt: usize,
    /// Geçiş 2 çağrılarının `cdf` bağımsız değişkeni (sembol okunmaz).
    cdf: Box<CdfContext>,
    ilk: bool,
}

/// Şeride kopyalanan üst kenar luma satırı sayısı (intra kenarı 1 satır okur; kroma 4:2:0'da 2).
const UST_SATIR: usize = 4;

struct KaroYuvasi<'t> {
    bilgi: KaroBilgi,
    data: &'t [u8],
    is: Mutex<Option<KaroIsi>>,
    /// `Yaz(t, s)` görevini bekleyen çözülmüş satırlar.
    yazilacak: Mutex<Vec<(usize, YazIsi)>>,
    /// Ertelenmiş (bekleyen ya da yazılmakta) şerit sayısı (en çok [`YAZ_BEKLEME_SINIRI`]).
    askida: AtomicUsize,
    /// D1: ayrıştırmanın ürettiği satır parçaları (yeniden yapılandırma satırı alır), yeniden
    /// yapılandırma durumu (yalnız D1 karesinde ayrılır: her yuvada yer tutmaz) ve ayrıştırma
    /// bitiş/hata bayrakları.
    ayr_parca: Mutex<Vec<Option<SatirParcasi>>>,
    rek: Mutex<Option<Box<RekIsi>>>,
    ayr_bitti: AtomicBool,
    ayr_hata: AtomicBool,
}

/// Kare düzlemine yazımı `Yaz(t, s)` görevine bırakılan satır: karo şeridi ve metaveri parçası.
struct YazIsi {
    pic: PicBuf,
    parca: SatirParcasi,
    /// Şeridin ölçüm defterine yazılan baytı (yazım bitince düşülür).
    bayt: usize,
}

/// Karo başına en çok kaç satırın kopyası bekleyebilir: aşılırsa (işçiler karo zincirleriyle
/// doluyken) kopya karo görevinde yapılır; bekleyen şerit belleği kare boyuna büyümez. Bütün
/// karolarda ertelenmiş (kuyrukta ya da yazılmakta) şerit sayısı ayrıca eşzamanlı zincir başına bu
/// kadardır (kare başı rezervasyonun şerit sınırı).
const YAZ_BEKLEME_SINIRI: usize = 2;

/// Sahip meşgulken bekleyen (henüz birleştirilmemiş) satır parçası sayısı, eşzamanlı karo zinciri
/// başına: dolunca teslim eden sahibi bekler (kare başı rezervasyonun parça sınırı).
const YATAN_SINIRI: usize = 2;

/// SB satırı yuvası: gelen karo parçası sayısı.
struct SatirYuvasi {
    gelen: AtomicU32,
}

/// Kare hedeflerinin tek sahibi (birleştirme ve süzgeç adımları bunun kilidi altında).
struct Sahip<'g, 'd> {
    dec: &'g mut Dec<'d>,
    suz: StSuzgec<'g>,
}

struct KareGrafigi<'g, 'd> {
    kare: KareBaglami<'g>,
    /// Düzlem geometrisi (veri yok; pencerelerin taşıyıcısı).
    geo: PicBuf,
    sb_px: usize,
    parca: ParcaYazar,
    birimler: BirimPencereleri,
    yedekler: Vec<OnceLock<SatirYedegi>>,
    meta: Vec<Mutex<SatirMeta>>,
    suzgecler: Suzgecler<'g>,
    /// Süzgeç görevlerinin sayaçları (işçi bitince eklenir).
    araclar: Mutex<ToolCounts>,
    pic_meta: PicBuf,
    lf_meta: Option<crate::decode::loopfilter::LfFrame>,
    cdef_meta: crate::decode::cdef::CdefState,
    lr_meta: Option<crate::decode::lr::LrState>,
    refmvs_meta: RefMvs,
    karolar: Vec<KaroYuvasi<'g>>,
    satirlar: Vec<SatirYuvasi>,
    n_cols: u32,
    sbh: usize,
    /// Süzgeç zincirinin sıradaki satırı (`Suzgec(s)` sonunda `s + 1`).
    suz_ilerleme: AtomicUsize,
    sahip: Mutex<Sahip<'g, 'd>>,
    cdf_in: &'g super::CdfGirdisi<'g>,
    keyframe: bool,
    /// Kare sonu CDF'sinin alındığı karo (`tiling.update`).
    upd: usize,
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
    /// Boştaki karo çözüm tamponları (kareler arası yeniden kullanılır; işçi ilk `Karo` görevinde alır,
    /// bitince geri bırakır).
    scratchlar: Mutex<Vec<Scratch>>,
    /// Film grain şablonları isteği (`Grain` görevi) ve sonucu (çıktı aşamasına).
    grain: Option<crate::decode::sbpipe::GrainIstegi<'g>>,
    grain_sonuc: Mutex<Option<alloc::boxed::Box<crate::decode::filmgrain::GrainPrep>>>,
    /// Görev içi ölçüm defteri (sınırsız): görevlerin gerçek ayırmaları; tepesi kare sonunda
    /// rezervasyonla karşılaştırılır.
    ic: &'g Butce,
    /// Bellek sınırı verildi: şerit ve MV ızgarası havuzları kullanılmaz.
    sinirli: bool,
    /// Satır parçası havuzları (lf/lr/bayt) kullanılsın mı: bellek sınırı yok ve kare D1 (ağır kare).
    /// Hafif karelerde havuz maliyeti (itec +%2,4) RSS kazancından ağır basar; RSS sorunu yalnız D1
    /// karelerinde (karo bandı + çok sayıda uçuştaki satır parçası) ortaya çıkar.
    satir_havuzu: bool,
    /// Ertelenmiş (kuyrukta ya da yazılmakta) şerit sayısı ve tavanı.
    yaz_askida: AtomicUsize,
    yaz_tavan: usize,
    /// Ertelenmiş şerit ve bekleyen parça sayılarının kare içindeki en büyüğü (tanılama izi).
    yaz_tepe: AtomicUsize,
    yatan_tepe: AtomicUsize,
    /// Sahip meşgulken bırakılan satır parçaları, birleştirilmemiş parça sayısı (birleştirme
    /// bitince düşer) ve tavanı.
    yatan: Mutex<Vec<(usize, SatirParcasi)>>,
    yatan_sayi: AtomicUsize,
    yatan_tavan: usize,
    /// M4-E kareler arası hat: kancalar, kare sonu girdileri ve satır yayını.
    kanca: Option<&'g dyn Kancalar>,
    tile_cdfs: &'g Mutex<Vec<CdfContext>>,
    tmvs_m: &'g Mutex<Vec<TemporalBlock>>,
    tmvs_stride: usize,
    karo_biten: AtomicUsize,
    /// Ön geçiş (yalnız ayrıştırma) durumu: güncelleme karosunun ayrı karo işi, etkin mi, CDF yayınlandı mı.
    on_is: Mutex<Option<KaroIsi>>,
    on_bitti: AtomicBool,
    /// Karo başına kesinleşen 8×8 satır sınırı (mutlak) ve yayınlanan önek (tmvs satır yayını).
    tmvs_il: Mutex<(Vec<usize>, usize)>,
    tmvs_satirli: bool,
    karo_sonu_yapildi: AtomicBool,
    pix_yayin: Option<Arc<PixShared>>,
    satir_ok: Vec<AtomicBool>,
    yayin_sonraki: Mutex<usize>,
    /// D1: ayrıştırma ve yeniden yapılandırma ayrı görevler.
    d1: bool,
    /// Bitmemiş referans kareler (karo görevlerinin beklediği piksel ilerlemeleri).
    bekle_ref: [Option<&'g PixShared>; 7],
    /// Referans ilerlemesi izleniyor: hazır olmayan karo satırı işçiyi bloklamaz, kuyruğa döner.
    askida: AtomicBool,
    /// Referans tmvs / piksel ilerlemesi yeten SB satırı sayısı (önbellek; tekdüze artar).
    hazir_tmvs: AtomicUsize,
    hazir_pix: AtomicUsize,
    /// Başlamış, bitmemiş karo zinciri sayısı ve tavanı ([`acik_zincir_sayisi`]): kuyrukta askıda duran
    /// zincirler de karo durumu tuttuğundan sayılır.
    acik_zincir: AtomicUsize,
    zincir_tavani: usize,
}

/// Kareler arası hat kancaları (M4-E): karo çözümü bitişlerinde tmvs / segmap / CDF yayını, kare düzlemi
/// satır ilerlemesi. Çağıran (`decode_frame`) uygular.
pub(crate) trait Kancalar: Sync {
    /// Güncelleme karosu bitti: kare sonu CDF'sinin girdisi (`tile_cdfs`) hazır.
    fn cdf(&self, c: &[CdfContext]);
    /// Bütün karolar bitti ve `kare_sonu` yapıldı (tmvs ızgarası, segment haritası kesinleşti).
    fn karolar_bitti(&self, d: &mut Dec<'_>);
    /// Kare tmvs ızgarasının ilk `rows` 8×8 satırı kesinleşti (`grid`, kare ızgarasının tamamıdır).
    fn tmvs_satirlar(&self, grid: &[TemporalBlock], rows: usize);
    /// Kare hatayla bitti: bağımlıları serbest bırak.
    fn hata(&self);
}

/// Süzgeç zinciri hatasının sıra anahtarı (bütün karo indekslerinden büyük).
const SUZGEC_HATA: usize = usize::MAX - 1;

impl<'g> KareGrafigi<'g, '_> {
    /// SB satırı `s` referans ilerlemesi beklemeden çözülebilir mi? tmvs koşulu kesindir (satır başında
    /// beklenirdi). Piksel koşulu (`piksel`) kestirimdir: satırın en alt bloğu sıfır hareketle okunabilir;
    /// daha aşağıya bakan blok yine [`Dec::ref_bekle`]de bekler.
    fn satir_hazir(&self, s: usize, tmvs: bool, piksel: bool) -> bool {
        if !self.askida.load(Ordering::Acquire) {
            return true;
        }
        let alt = (s + 1) * self.sb_px;
        if tmvs && self.hazir_tmvs.load(Ordering::Relaxed) <= s {
            if self
                .refmvs_meta
                .tembel()
                .is_some_and(|t| !t.hazir(alt >> 3))
            {
                return self.birakildi();
            }
            self.hazir_tmvs.fetch_max(s + 1, Ordering::Relaxed);
        }
        if piksel && self.hazir_pix.load(Ordering::Relaxed) <= s {
            if !self
                .bekle_ref
                .iter()
                .flatten()
                .all(|r| r.satir_beklemez(alt))
            {
                return self.birakildi();
            }
            self.hazir_pix.fetch_max(s + 1, Ordering::Relaxed);
        }
        true
    }

    /// Kare hata verdi ya da iptal edildi: görevler beklemeden boşalır.
    fn birakildi(&self) -> bool {
        self.hata_var.load(Ordering::Acquire)
            || self.kare.cancel.is_some_and(|c| c.load(Ordering::Acquire))
    }

    /// Karo görevi `g`nin kareler arası koşulu.
    fn dis_hazir(&self, g: &Gorev) -> bool {
        match g.tur {
            GorevTuru::Karo => self.satir_hazir(g.s as usize, !self.d1, true),
            GorevTuru::OnCdf => self.satir_hazir(g.s as usize, true, false),
            GorevTuru::Ayr => {
                let s0 = self.karolar[g.karo as usize].bilgi.s0;
                self.satir_hazir((g.s as usize).max(s0), true, false)
            }
            _ => true,
        }
    }

    /// `g` karosunun zincirini başlatan görev mi?
    fn zincir_basi(&self, g: &Gorev) -> bool {
        matches!(g.tur, GorevTuru::Karo | GorevTuru::Ayr)
            && g.s as usize <= self.karolar[g.karo as usize].bilgi.s0
    }

    /// Yeni zincir için yer ayırır; tavan doluysa `false`.
    fn zincir_ac(&self) -> bool {
        if self.acik_zincir.fetch_add(1, Ordering::AcqRel) < self.zincir_tavani {
            return true;
        }
        self.acik_zincir.fetch_sub(1, Ordering::AcqRel);
        false
    }

    fn zincir_kapat(&self) {
        self.acik_zincir.fetch_sub(1, Ordering::AcqRel);
    }

    /// Zincirin sıradaki görevi `n`: referans ilerlemesi yetiyorsa bu işçide sürer; yetmiyorsa kuyruğa
    /// döner, işçi hazır başka işe geçer (dav1d `check_tile` + `add_pending`).
    fn surdur(&self, n: Gorev, z: &Zamanlayici, isci: &mut Isci<'g>) -> Option<Gorev> {
        if self.dis_hazir(&n) {
            // Satır satır yayın: bağımlı kare bütün karo sütunları bitmiş satırı bekler. Zincir süzgecin
            // çok önüne geçtiyse geride kalan sütun ya da süzgeç satırı önce koşar.
            let ileride = n.s as usize
                >= self
                    .suz_ilerleme
                    .load(Ordering::Relaxed)
                    .saturating_add(ILERI_SATIR);
            if !(ileride && self.askida.load(Ordering::Relaxed)) {
                return Some(n);
            }
            let g = z.oncelikli(self, n);
            if !matches!(g.tur, GorevTuru::Karo | GorevTuru::Ayr | GorevTuru::OnCdf) {
                self.scratch_birak(isci);
            }
            return Some(g);
        }
        self.scratch_birak(isci);
        z.ekle(n);
        None
    }

    /// Çözüm tamponunu geri bırakır: tamponlar yalnız koşan zincirlerindir (rezervasyondaki `scratch`).
    /// Ölçüm defterinden düşülür; yeniden alan ([`Self::scratch_al`]) yeniden yazar.
    fn scratch_birak(&self, isci: &mut Isci<'g>) {
        if let Some(x) = isci.scratch.take() {
            self.olc_dus(Scratch::tile_byte_len(self.kare.sabit.bd));
            self.scratchlar.lock().push(x);
        }
    }

    /// D1 ayrıştırma zinciri durdu: askıya alınıyorsa tampon, bittiyse zincir yeri geri verilir.
    fn askiya_al_ya_da_kapat(&self, askida: bool, isci: &mut Isci<'g>) {
        if !askida {
            self.zincir_kapat();
        } else {
            self.scratch_birak(isci);
        }
    }

    fn hata_kaydet(&self, t: usize, e: Error) {
        let mut h = self.hata.lock();
        if h.as_ref().is_none_or(|(i, _)| t < *i) {
            *h = Some((t, e));
        }
        self.hata_ilk.fetch_min(t, Ordering::AcqRel);
        self.hata_var.store(true, Ordering::Release);
    }

    /// Ölçüm defterine `bayt` yazar (sınırsız defter; taşma yok sayılır, yalnız ölçümdür).
    fn olc(&self, bayt: usize) {
        let _ = self.ic.ayir(bayt);
    }

    /// Ölçüm defterinden `bayt` düşer.
    fn olc_dus(&self, bayt: usize) {
        self.ic.birak(bayt);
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
        let sinirlar = TileBounds {
            row_start: b.row_start,
            row_end: b.row_end,
            col_start: b.col_start,
            col_end: b.col_end,
        };
        let refmvs = self.refmvs_meta.fork_for_tile(
            sinirlar,
            self.need_refmvs,
            // Kareler arası karo MV ızgarası havuzu (eski paralel karo yolu gibi; kirli yeniden
            // kullanım; yalnız tam boyutlu ızgara; bellek sınırı verilmişken kullanılmaz).
            if self.need_refmvs && !self.sinirli {
                self.havuz.take_tile_mv_grid_tam(
                    RefMvs::karo_izgara_bayti_geo(
                        self.refmvs_meta.iw4,
                        self.refmvs_meta.ih4,
                        sinirlar,
                    ) / core::mem::size_of::<crate::decode::refmvs::RefBlock>(),
                )
            } else {
                Vec::new()
            },
        )?;
        let blocks = Blocks::fork_for_tile(sabit.sb128w, self.keyframe)?;
        self.olc(
            segmap.capacity()
                + refmvs.grid.capacity() * core::mem::size_of::<crate::decode::refmvs::RefBlock>()
                + Blocks::tile_byte_len(sabit.sb128w)
                + core::mem::size_of::<CdfContext>(),
        );
        Ok(KaroIsi {
            kd: None,
            blocks,
            segmap,
            refmvs,
            lr_counts: crate::decode::lr::LrSyntaxCounts::default(),
            tools: ToolCounts::default(),
            ust: None,
            ust_bayt: 0,
            tape: None,
        })
    }

    /// `Karo(t, s)`: SB satırı `s`yi çözer. Dönüş: karo bitti mi ve satır parçası.
    fn karo_satiri(
        &self,
        t: usize,
        s: usize,
        isi: &mut KaroIsi,
        scratch: &mut Option<Scratch>,
        on_gecis: bool,
    ) -> Result<(bool, YazIsi)> {
        let yuva = &self.karolar[t];
        let b = yuva.bilgi;
        let sabit = &self.kare.sabit;
        let sb_px = 64usize << usize::from(sabit.sb128);
        // Tembel temporal MV projeksiyonu: bu SB satırının 8×8 satır pencereleri (referansın tmvs
        // satırları kesinleşmişse) şimdi yüklenir; kurulum ve öteki karolar beklemez.
        isi.refmvs
            .rp_pencere_hazirla((s * sb_px) >> 3, ((s + 1) * sb_px) >> 3)
            .map_err(|_| Error::Unsupported("referans çözülmedi: inter referans"))?;
        let y0 = (s << sabit.sb_shift).max(b.row_start);
        let y1_sb = ((s + 1) << sabit.sb_shift).min(b.row_end_sb4);
        let y1 = y1_sb.min(b.row_end);
        // Piksel şeridi: ilk satırda karo üst sınırından, sonra önceki şeridin son satırlarıyla.
        let ust = if s > b.s0 { UST_SATIR } else { 0 };
        let py0 = s * sb_px - ust;
        let py1 = y1_sb * 4;
        let mut pic = self.pic_meta.serit(
            py0,
            py1,
            b.col_start,
            b.col_end_sb4,
            (!self.sinirli).then_some(self.havuz),
        )?;
        let serit_bayt = pic.data.iter().map(Vec::capacity).sum();
        self.olc(serit_bayt);
        if let Some(u) = isi.ust.take() {
            for (d, k) in pic.data.iter_mut().zip(u.iter()) {
                if !k.is_empty() {
                    d[..k.len()].copy_from_slice(k);
                }
            }
            if self.satir_havuzu {
                for k in u {
                    self.havuz.bayt_ver(k);
                }
            }
        }
        self.olc_dus(core::mem::take(&mut isi.ust_bayt));
        let lf = self
            .lf_meta
            .as_ref()
            .map(|lf| self.lf_satiri(lf, y0, y1_sb, b.col_start, b.col_end_sb4))
            .transpose()?;
        let cdef = self
            .cdef_meta
            .fork_for_tile(y0, y1_sb, b.col_start, b.col_end_sb4)?;
        let lr = match self.lr_meta.as_ref() {
            Some(lr) => {
                let sx = ((b.col_end_sb4 + 15) >> 4).saturating_sub(b.col_start >> 4) + 1;
                let sy = (y1_sb.saturating_sub(y0) >> 4) + 1;
                let cap = sx * self.sr_mul * sy * 3 + 6;
                let ops = if !self.satir_havuzu {
                    Vec::new()
                } else {
                    self.havuz.take_lr_ops(cap)
                };
                Some(lr.fork_for_tile_with_cap_ops(cap, ops)?)
            }
            None => None,
        };
        let kare = self.kare.clone();
        let mc = McDurum::kur(&kare);
        let scr = match scratch.take() {
            Some(x) => x,
            None => {
                let bos = self.scratchlar.lock().pop();
                match bos {
                    // Kirli yeniden kullanım (eski yolun kareler arası sözleşmesi; boyut bit derinliğine göre).
                    Some(x) => Scratch::new_with_reuse(sabit.bd, Some(x), self.ic)?,
                    None => {
                        let x = Scratch::fork_for_tile(sabit.bd)?;
                        self.olc(Scratch::tile_byte_len(sabit.bd));
                        x
                    }
                }
            }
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
        if on_gecis {
            dec.on_gecis_baslat();
        }
        if isi.kd.is_none() {
            let cdf = Box::new((*self.cdf_in.al()?).clone());
            isi.kd = Some(dec.karo_durumu_kur(b.tile_row, b.tile_col, yuva.data, cdf));
        }
        let kd = isi
            .kd
            .as_mut()
            .ok_or(Error::InvalidState("karo durumu yok"))?;
        let mut sonuc = dec.karo_sb_satiri(kd, yuva.data);
        if on_gecis {
            dec.on_gecis_bitir();
        }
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
        if son {
            // Biten karonun blok bağlamı ve (güncelleme karosu değilse) karo durumu kare sonuna dek
            // tutulmaz: eşzamanlı yalnız süren zincirlerinki yaşar.
            isi.blocks = Blocks::new_empty();
            let mut bayt = Blocks::tile_byte_len(sabit.sb128w);
            if t != self.upd {
                isi.kd = None;
                bayt += core::mem::size_of::<CdfContext>();
            }
            self.olc_dus(bayt);
        } else if !on_gecis {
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
                let kaynak = &pic.data[p][r0 * st..r1 * st];
                *k = match self.satir_havuzu.then_some(self.havuz) {
                    Some(h) => h.bayt_kopya(kaynak)?,
                    None => crate::frame::butce::kopya_vec(kaynak)?,
                };
            }
            isi.ust_bayt = u.iter().map(Vec::capacity).sum();
            self.olc(isi.ust_bayt);
            isi.ust = Some(u);
        }
        let parca_bayt = lf
            .as_ref()
            .map_or(0, crate::decode::loopfilter::LfFrame::yigin_bayti)
            + cdef_state.yigin_bayti()
            + lr.as_ref().map_or(0, LrState::yigin_bayti);
        self.olc(parca_bayt);
        Ok((
            son,
            YazIsi {
                pic,
                parca: SatirParcasi {
                    y0,
                    y1,
                    son,
                    lf,
                    cdef: cdef_state,
                    lr,
                    bayt: parca_bayt,
                },
                bayt: serit_bayt,
            },
        ))
    }

    /// D1: karo `t`nin SB satırı `s`nin yalnız ayrıştırması (geçiş 1; piksele ve referans pikseline
    /// dokunmaz). Satır parçası (LF/CDEF/LR metaverisi) yeniden yapılandırma satırına bırakılır.
    fn ayr_satiri(
        &self,
        t: usize,
        s: usize,
        isi: &mut KaroIsi,
        scratch: &mut Option<Scratch>,
    ) -> Result<()> {
        let yuva = &self.karolar[t];
        let b = yuva.bilgi;
        let sabit = &self.kare.sabit;
        let sb_px = 64usize << usize::from(sabit.sb128);
        isi.refmvs
            .rp_pencere_hazirla((s * sb_px) >> 3, ((s + 1) * sb_px) >> 3)
            .map_err(|_| Error::Unsupported("referans çözülmedi: inter referans"))?;
        let y0 = (s << sabit.sb_shift).max(b.row_start);
        let y1_sb = ((s + 1) << sabit.sb_shift).min(b.row_end_sb4);
        let y1 = y1_sb.min(b.row_end);
        let pic = PicBuf {
            data: [Vec::new(), Vec::new(), Vec::new()],
            ..self.pic_meta
        };
        let lf = self
            .lf_meta
            .as_ref()
            .map(|lf| self.lf_satiri(lf, y0, y1_sb, b.col_start, b.col_end_sb4))
            .transpose()?;
        let cdef = self
            .cdef_meta
            .fork_for_tile(y0, y1_sb, b.col_start, b.col_end_sb4)?;
        let lr = match self.lr_meta.as_ref() {
            Some(lr) => {
                let sx = ((b.col_end_sb4 + 15) >> 4).saturating_sub(b.col_start >> 4) + 1;
                let sy = (y1_sb.saturating_sub(y0) >> 4) + 1;
                let cap = sx * self.sr_mul * sy * 3 + 6;
                let ops = if !self.satir_havuzu {
                    Vec::new()
                } else {
                    self.havuz.take_lr_ops(cap)
                };
                Some(lr.fork_for_tile_with_cap_ops(cap, ops)?)
            }
            None => None,
        };
        let kare = self.kare.clone();
        let scr = self.scratch_al(scratch)?;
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
            McDurum::BOS,
        );
        if isi.kd.is_none() {
            let cdf = Box::new((*self.cdf_in.al()?).clone());
            isi.kd = Some(dec.karo_durumu_kur(b.tile_row, b.tile_col, yuva.data, cdf));
        }
        let tape = match isi.tape.take() {
            Some(x) => Ok(x),
            None => super::iki_gecis::TileTape::sabit(
                dec.bant_kapasitesi(b.tile_row, b.tile_col),
                dec.bant_asiri,
            ),
        };
        let kd = isi
            .kd
            .as_mut()
            .ok_or(Error::InvalidState("karo durumu yok"))?;
        let mut sonuc = match tape {
            Ok(x) => {
                dec.p1_band_ver(Some(x), 1);
                dec.karo_sb_satiri(kd, yuva.data)
            }
            Err(e) => Err(e),
        };
        isi.tape = dec.p1_band_al();
        let son = kd.bitti();
        if sonuc.is_ok() && son {
            sonuc = dec.karo_bitir(kd, yuva.data);
        }
        let (gorev, hedef) = dec.ayir();
        *scratch = Some(gorev.scratch);
        let KareHedefleri {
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
        if son {
            isi.blocks = Blocks::new_empty();
            let mut bayt = Blocks::tile_byte_len(sabit.sb128w);
            if t != self.upd {
                isi.kd = None;
                bayt += core::mem::size_of::<CdfContext>();
            }
            self.olc_dus(bayt);
        }
        let parca_bayt = lf
            .as_ref()
            .map_or(0, crate::decode::loopfilter::LfFrame::yigin_bayti)
            + cdef_state.yigin_bayti()
            + lr.as_ref().map_or(0, LrState::yigin_bayti);
        self.olc(parca_bayt);
        let parca = SatirParcasi {
            y0,
            y1,
            son,
            lf,
            cdef: cdef_state,
            lr,
            bayt: parca_bayt,
        };
        let mut v = yuva.ayr_parca.lock();
        if v.is_empty() {
            v.resize_with(b.s1 - b.s0, || None);
        }
        v[s - b.s0] = Some(parca);
        Ok(())
    }

    /// D1: ayrıştırma bitti; karonun yeniden yapılandırma durumu kurulur (refmvs ızgarası ve bant
    /// ayrıştırma durumundan devralınır).
    fn ayr_bitir(&self, t: usize) -> Result<()> {
        let yuva = &self.karolar[t];
        let cdf = Box::new((*self.cdf_in.al()?).clone());
        let sabit = &self.kare.sabit;
        let (refmvs, tape) = {
            let mut kilit = yuva.is.lock();
            let isi = kilit
                .as_mut()
                .ok_or(Error::InvalidState("ayrıştırma durumu yok"))?;
            (
                core::mem::replace(
                    &mut isi.refmvs,
                    RefMvs::new_empty(0, 0, *self.kare.dsp.refmvs()),
                ),
                isi.tape.take(),
            )
        };
        let blocks = Blocks::fork_for_tile(sabit.sb128w, self.keyframe)?;
        self.olc(Blocks::tile_byte_len(sabit.sb128w) + core::mem::size_of::<CdfContext>());
        *yuva.rek.lock() = Some(Box::new(RekIsi {
            blocks,
            refmvs,
            tape,
            tools: ToolCounts::default(),
            ust: None,
            ust_bayt: 0,
            cdf,
            ilk: true,
        }));
        Ok(())
    }

    /// D1: `Karo(t, s)` = yeniden yapılandırma (geçiş 2): bandın SB satırı `s` kayıtlarını oynatır.
    fn rek_satiri(
        &self,
        t: usize,
        s: usize,
        scratch: &mut Option<Scratch>,
    ) -> Result<(bool, YazIsi)> {
        let yuva = &self.karolar[t];
        let b = yuva.bilgi;
        let sabit = &self.kare.sabit;
        let sb_px = 64usize << usize::from(sabit.sb128);
        let mut kilit = yuva.rek.lock();
        let rek = kilit
            .as_mut()
            .ok_or(Error::InvalidState("yeniden yapılandırma durumu yok"))?;
        let y1_sb = ((s + 1) << sabit.sb_shift).min(b.row_end_sb4);
        let ust = if s > b.s0 { UST_SATIR } else { 0 };
        let py0 = s * sb_px - ust;
        let py1 = y1_sb * 4;
        let mut pic = self.pic_meta.serit(
            py0,
            py1,
            b.col_start,
            b.col_end_sb4,
            (!self.sinirli).then_some(self.havuz),
        )?;
        let serit_bayt = pic.data.iter().map(Vec::capacity).sum();
        self.olc(serit_bayt);
        if let Some(u) = rek.ust.take() {
            for (d, k) in pic.data.iter_mut().zip(u.iter()) {
                if !k.is_empty() {
                    d[..k.len()].copy_from_slice(k);
                }
            }
            if self.satir_havuzu {
                for k in u {
                    self.havuz.bayt_ver(k);
                }
            }
        }
        self.olc_dus(core::mem::take(&mut rek.ust_bayt));
        let kare = self.kare.clone();
        let mc = McDurum::kur(&kare);
        let scr = self.scratch_al(scratch)?;
        let cdef_bos = CdefState {
            noskip: Vec::new(),
            noskip_stride: self.cdef_meta.noskip_stride,
            noskip_h: self.cdef_meta.noskip_h,
            noskip_x_base: 0,
            noskip_y_base: 0,
            idx64: Vec::new(),
            sb64w: self.cdef_meta.sb64w,
            sb64_x_base: 0,
            sb64_y_base: 0,
        };
        let mut dec = Dec::kur(
            kare,
            GorevBaglami { scratch: scr },
            KareHedefleri {
                pic,
                blocks: core::mem::replace(&mut rek.blocks, Blocks::new_empty()),
                lf: None,
                cdef_state: cdef_bos,
                lr: None,
                lr_counts: crate::decode::lr::LrSyntaxCounts::default(),
                segmap: Vec::new(),
                segmap_stride: b.tile_segmap_stride,
                segmap_x_base: b.col_start,
                segmap_y_base: b.row_start,
                refmvs: core::mem::replace(
                    &mut rek.refmvs,
                    RefMvs::new_empty(0, 0, *self.kare.dsp.refmvs()),
                ),
                tools: core::mem::take(&mut rek.tools),
            },
            mc,
        );
        dec.p2_karo_kur(b.tile_row, b.tile_col, rek.ilk);
        rek.ilk = false;
        dec.p1_band_ver(rek.tape.take(), 2);
        let sonuc = dec.p2_satiri(s, &mut rek.cdf);
        rek.tape = dec.p1_band_al();
        let (gorev, hedef) = dec.ayir();
        *scratch = Some(gorev.scratch);
        let KareHedefleri {
            pic,
            blocks,
            refmvs,
            tools,
            ..
        } = hedef;
        rek.blocks = blocks;
        rek.refmvs = refmvs;
        rek.tools = tools;
        sonuc?;
        let son = s + 1 >= b.s1;
        if son {
            let bayt = Blocks::tile_byte_len(sabit.sb128w) + core::mem::size_of::<CdfContext>();
            self.olc_dus(bayt);
            self.araclar.lock().merge_from(&rek.tools);
            if let Some(mut r) = kilit.take() {
                let g = core::mem::take(&mut r.refmvs.grid);
                if !self.sinirli {
                    self.havuz.put_tile_mv_grid(g);
                }
            }
        } else {
            let mut u: [Vec<u8>; 3] = [Vec::new(), Vec::new(), Vec::new()];
            for (p, k) in u.iter_mut().enumerate() {
                if pic.stride[p] == 0 {
                    continue;
                }
                let sv = if p == 0 { 0 } else { pic.ss_ver };
                let r0 = ((py1 - UST_SATIR) >> sv) - pic.y_base[p];
                let r1 = (py1 >> sv) - pic.y_base[p];
                let st = pic.stride[p];
                let kaynak = &pic.data[p][r0 * st..r1 * st];
                *k = match self.satir_havuzu.then_some(self.havuz) {
                    Some(h) => h.bayt_kopya(kaynak)?,
                    None => crate::frame::butce::kopya_vec(kaynak)?,
                };
            }
            rek.ust_bayt = u.iter().map(Vec::capacity).sum();
            self.olc(rek.ust_bayt);
            rek.ust = Some(u);
        }
        drop(kilit);
        let parca = yuva
            .ayr_parca
            .lock()
            .get_mut(s - b.s0)
            .and_then(Option::take)
            .ok_or(Error::InvalidState("ayrıştırma parçası yok"))?;
        Ok((
            son,
            YazIsi {
                pic,
                parca,
                bayt: serit_bayt,
            },
        ))
    }

    /// İşçi çözüm tamponu: işçide varsa o, yoksa kare havuzundan ya da yeni.
    fn scratch_al(&self, scratch: &mut Option<Scratch>) -> Result<Scratch> {
        let sabit = &self.kare.sabit;
        Ok(match scratch.take() {
            Some(x) => x,
            None => {
                let bos = self.scratchlar.lock().pop();
                match bos {
                    Some(x) => Scratch::new_with_reuse(sabit.bd, Some(x), self.ic)?,
                    None => {
                        let x = Scratch::fork_for_tile(sabit.bd)?;
                        self.olc(Scratch::tile_byte_len(sabit.bd));
                        x
                    }
                }
            }
        })
    }

    /// `Yaz(t, s)`: satır şeridini paylaşılan düzlemin karo sütunu aralığına yazar, şerit
    /// tamponlarını havuza döndürür ve satır parçasını teslim eder (`Suzgec(s)` satırın bütün
    /// parçaları teslim edilince hazırdır).
    fn satir_yaz(&self, z: &Zamanlayici, t: usize, s: usize, y: YazIsi) {
        let YazIsi { pic, parca, bayt } = y;
        let ks = |p: usize| ParcaKaynak {
            data: &pic.data[p],
            stride: pic.stride[p],
            y_base: pic.y_base[p],
            x_base_bayt: pic.x_base[p] * pic.bpp,
        };
        let t_yaz = zaman::simdi();
        self.parca
            .yaz(s, self.karolar[t].bilgi.tile_col, [ks(0), ks(1), ks(2)]);
        zaman::bekleme("g_yaz", t as u64, s as u64, t_yaz);
        if !self.sinirli {
            let [py, pu, pv] = pic.data;
            self.havuz.put_tile_px(py);
            self.havuz.put_tile_px(pu);
            self.havuz.put_tile_px(pv);
        } else {
            drop(pic);
        }
        self.olc_dus(bayt);
        self.teslim(z, s, t, parca);
    }

    /// [`Self::satir_yaz`]; panik (parça sözleşmesi ihlali) karo hatası olarak kaydedilir.
    fn satir_yaz_korumali(&self, z: &Zamanlayici, t: usize, s: usize, y: YazIsi) {
        let sonuc =
            std::panic::catch_unwind(core::panic::AssertUnwindSafe(|| self.satir_yaz(z, t, s, y)));
        if sonuc.is_err() {
            self.hata_kaydet(t, Error::InvalidState("paralel işçi görevi panikledi"));
            z.uyandir_gerekirse();
        }
    }

    /// Satır parçasının LF çatalı: seviye ve maske tamponları havuzdan alınır (bellek sınırı yokken).
    fn lf_satiri(
        &self,
        lf: &crate::decode::loopfilter::LfFrame,
        y0: usize,
        y1_sb: usize,
        col_start: usize,
        col_end_sb4: usize,
    ) -> Result<crate::decode::loopfilter::LfFrame> {
        if !self.satir_havuzu {
            return lf.fork_for_tile(y0, y1_sb, col_start, col_end_sb4);
        }
        let (n_seviye, n_maske) = lf.fork_uzunluklari(y0, y1_sb, col_start, col_end_sb4);
        lf.fork_for_tile_seviyeli(
            y0,
            y1_sb,
            col_start,
            col_end_sb4,
            self.havuz.take_lf_level(n_seviye),
            self.havuz.take_lf_sbm(n_maske),
        )
    }

    /// Satır parçasının metaverisini kareye birleştirir (sahip kilidi altında).
    fn birlestir(&self, dec: &mut Dec<'_>, t: usize, p: SatirParcasi) {
        let b = self.karolar[t].bilgi;
        let (w4, h4) = (dec.w4, dec.h4);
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
        let bayt = p.bayt;
        let mut p = p;
        if self.satir_havuzu
            && let Some(lf) = p.lf.as_mut()
        {
            self.havuz.put_lf_level(core::mem::take(&mut lf.level));
            self.havuz.put_lf_sbm(core::mem::take(&mut lf.sbm));
        }
        if self.satir_havuzu
            && let Some(lr) = p.lr.as_mut()
        {
            self.havuz.put_lr_ops(lr.tile_ops_al());
        }
        drop(p);
        self.olc_dus(bayt);
    }

    /// Sahip meşgulken bırakılmış bütün parçaları birleştirir (sahip kilidi altında). Dönüş:
    /// birleştirilen parça sayısı.
    fn yatanlari_birlestir(&self, dec: &mut Dec<'_>) -> usize {
        let yatan = core::mem::take(&mut *self.yatan.lock());
        let n = yatan.len();
        for (t, p) in yatan {
            self.birlestir(dec, t, p);
            self.yatan_sayi.fetch_sub(1, Ordering::AcqRel);
        }
        n
    }

    /// Satır parçasını (metaveri; pikseller [`ParcaYazar`] ile yazıldı) teslim eder: sahip boştaysa
    /// parçayı ve bekleyenleri hemen birleştirir; sahip meşgulse parçayı bekleyenlere bırakır,
    /// bekleyenler tavandaysa ([`YATAN_SINIRI`]) sahibi bekler. Satırın son parçası gelince
    /// `Suzgec(s)` hazır olabilir.
    fn teslim(&self, z: &Zamanlayici, s: usize, t: usize, p: SatirParcasi) {
        let mut sh = self.sahip.try_lock();
        let mut p = Some(p);
        if sh.is_none() {
            let n = self.yatan_sayi.fetch_add(1, Ordering::AcqRel);
            if n < self.yatan_tavan {
                self.yatan_tepe.fetch_max(n + 1, Ordering::Relaxed);
                if let Some(p) = p.take() {
                    self.yatan.lock().push((t, p));
                }
            } else {
                self.yatan_sayi.fetch_sub(1, Ordering::AcqRel);
                let t0 = zaman::simdi();
                sh = Some(self.sahip.lock());
                zaman::bekleme("g_kilit_t", t as u64, s as u64, t0);
            }
        }
        if let (Some(mut sh), Some(p)) = (sh, p) {
            let t0 = zaman::simdi();
            self.birlestir(sh.dec, t, p);
            self.yatanlari_birlestir(sh.dec);
            zaman::bekleme("g_bir_s", t as u64, s as u64, t0);
        }
        let n = self.satirlar[s].gelen.fetch_add(1, Ordering::AcqRel) + 1;
        if n == self.n_cols {
            z.uyandir_gerekirse();
        }
    }

    /// `Suzgec(s)`nin birimleri `A(s) + B(s) + A(s + 1)` (bkz. modül belgesi; birim `2s − 1` =
    /// `A(s)`, `2s` = `B(s)`).
    fn suzgec_birimleri(&self, s: usize) -> (usize, usize) {
        (
            (2 * s).saturating_sub(1),
            (2 * s + 2).min(self.birimler.birim_sayisi()),
        )
    }

    /// `Cdef(s)` bölgesinin birimleri `A(s) + B(s)`.
    fn bolge_birimleri(&self, s: usize) -> (usize, usize) {
        ((2 * s).saturating_sub(1), 2 * s + 1)
    }

    /// `Suzgec(s)`: satırın bırakılmış metaveri parçalarını birleştirir, deblocking satırı `s`yi
    /// koşar, satırın sınır yedeklerini ve bölge metaverisi kopyasını yuvasına bırakır.
    fn suzgec(&self, s: usize) -> Result<()> {
        let t0 = zaman::simdi();
        let mut sh = self.sahip.lock();
        zaman::bekleme("g_kilit_z", 0, s as u64, t0);
        let t1 = zaman::simdi();
        let n = self.yatanlari_birlestir(sh.dec);
        zaman::bekleme("g_bir_z", n as u64, s as u64, t1);
        let t2 = zaman::simdi();
        let Sahip { dec, suz } = &mut *sh;
        let (i0, i1) = self.suzgec_birimleri(s);
        let yedek = {
            let mut w = self.birimler.al(i0, i1);
            let mut win = PicWin::birimden(&mut w, &self.geo);
            suz.lf_satiri(dec, &mut win, s);
            zaman::bekleme("g_lf", 0, s as u64, t2);
            self.yedek_al(&win, s)?
        };
        let f = &self.suzgecler;
        let mut meta = SatirMeta {
            cdef: match f.cdef {
                Some(_) => Some(dec.cdef_state.satir_kopyasi(s, self.sb_px)?),
                None => None,
            },
            lr: match dec.lr.as_ref().filter(|_| f.lr) {
                Some(lr) => Some(lr.satir_kopyasi(s, f.sb128)?),
                None => None,
            },
            bayt: 0,
        };
        meta.bayt = meta.cdef.as_ref().map_or(0, CdefState::yigin_bayti)
            + meta.lr.as_ref().map_or(0, LrState::yigin_bayti);
        self.olc(meta.bayt);
        drop(sh);
        let _ = self.yedekler[s].set(yedek);
        *self.meta[s].lock() = meta;
        zaman::bekleme("g_suz", 0, s as u64, t2);
        Ok(())
    }

    /// Satır `s`nin sınır yedekleri (`win`: `Suzgec(s)` penceresi, deblocking bitti).
    fn yedek_al(&self, win: &PicWin<'_>, s: usize) -> Result<SatirYedegi> {
        let f = &self.suzgecler;
        let sb = self.sb_px;
        let lr = if f.lr {
            Some(LrCdefBackup::satir_yakala(
                win,
                f.restore_planes,
                s * sb,
                (s + 1) * sb,
                self.satir_havuzu.then_some(self.havuz),
            )?)
        } else {
            None
        };
        let mut cdef = [Vec::new(), Vec::new(), Vec::new()];
        if f.cdef.is_some() && s + 1 < self.sbh {
            let n_planes = if win.has_chroma { 3 } else { 1 };
            for (p, d) in cdef.iter_mut().enumerate().take(n_planes) {
                let ss = if p == 0 { 0 } else { win.ss_ver };
                let b = ((s + 1) * sb - 8) >> ss;
                let st = win.stride[p];
                let a = (b - 2 - win.row0[p]) * st;
                let kaynak = &win.data[p][a..a + 4 * st];
                *d = match self.satir_havuzu.then_some(self.havuz) {
                    Some(h) => h.bayt_kopya(kaynak)?,
                    None => crate::frame::butce::kopya_vec(kaynak)?,
                };
            }
        }
        self.olc(
            lr.as_ref().map_or(0, LrCdefBackup::yigin_bayti)
                + cdef.iter().map(Vec::capacity).sum::<usize>(),
        );
        Ok(SatirYedegi { lr, cdef })
    }

    /// `Cdef(s)`: bölge `R(s)` üzerinde CDEF ve ardından LR (açık olanlar).
    fn bolge(&self, s: usize, isci: &mut Isci<'g>) -> Result<()> {
        let f = &self.suzgecler;
        let t0 = zaman::simdi();
        let (i0, i1) = self.bolge_birimleri(s);
        let mut w = self.birimler.al(i0, i1);
        let mut win = PicWin::birimden(&mut w, &self.geo);
        let yedek = |k: usize| {
            self.yedekler[k]
                .get()
                .ok_or(Error::InvalidState("süzgeç yedeği yok"))
        };
        let son = s + 1 >= self.sbh;
        if let Some(akis) = f.cdef.as_ref() {
            let state = self.meta[s]
                .lock()
                .cdef
                .take()
                .ok_or(Error::InvalidState("CDEF satır girdisi yok"))?;
            if isci.cdef.is_none() {
                isci.cdef = Some(akis.kaynak_ayir(f.butce)?);
            }
            let k = isci
                .cdef
                .as_mut()
                .ok_or(Error::InvalidState("CDEF tamponu yok"))?;
            let bant = self.sb_px / 8;
            let n = akis.bant_sayisi();
            let b0 = if s == 0 { 0 } else { s * bant - 1 };
            let b1 = if son { n } else { (s + 1) * bant - 1 };
            let ust = if s > 0 {
                let y = yedek(s - 1)?;
                Some([&y.cdef[0][..], &y.cdef[1][..], &y.cdef[2][..]])
            } else {
                None
            };
            let alt = if son {
                None
            } else {
                let y = yedek(s)?;
                let a = |p: usize| y.cdef[p].get(2 * self.geo.stride[p]..).unwrap_or(&[]);
                Some([a(0), a(1), a(2)])
            };
            akis.bolge(
                &mut win,
                &state,
                &mut isci.tools,
                f.frame_no,
                b0.min(n)..b1.min(n),
                ust,
                alt,
                k,
            )?;
            zaman::bekleme("g_cdef", 0, s as u64, t0);
        }
        if f.lr {
            let t1 = zaman::simdi();
            let st = self.meta[s]
                .lock()
                .lr
                .take()
                .ok_or(Error::InvalidState("LR satır girdisi yok"))?;
            let alt = yedek(s)?
                .lr
                .as_ref()
                .ok_or(Error::InvalidState("LR yedeği yok"))?;
            let ust = match s {
                0 => None,
                _ => yedek(s - 1)?.lr.as_ref(),
            };
            let dizi: [&LrCdefBackup; 2] = [ust.unwrap_or(alt), alt];
            let sinirlar = &dizi[usize::from(ust.is_none())..];
            if s < crate::decode::lr::sb_satir_sayisi(&st, f.sb128) {
                crate::decode::lr::sb_satiri(
                    &mut win,
                    SinirYedegi::Satirlar(sinirlar),
                    &st,
                    f.sb128,
                    f.bd,
                    &f.lr_kernels,
                    &mut isci.tools,
                    f.frame_no,
                    f.butce,
                    s,
                )?;
            }
            zaman::bekleme("g_lr", 0, s as u64, t1);
        }
        let bayt = core::mem::take(&mut self.meta[s].lock().bayt);
        self.olc_dus(bayt);
        Ok(())
    }
}

impl<'g> KareGrafigi<'g, '_> {
    /// Karo `t`nin bütün SB satırları çözüldü (M4-E): güncelleme karosunda kare sonu CDF'si, son karoda
    /// kare sonu işleri (segmap, tmvs, sayaçlar) kancalara yayınlanır; süzgeçler sürerken bağımlı kare
    /// bunları hemen kullanabilir.
    fn karo_bitti(&self, t: usize) {
        let Some(kanca) = self.kanca else { return };
        if t == self.upd && self.kare.hdr.refresh_context && !self.on_bitti.load(Ordering::Acquire)
        {
            let c = self.karolar[t]
                .is
                .lock()
                .as_ref()
                .and_then(|i| i.kd.as_ref().map(|kd| kd.cdf().clone()));
            if let Some(c) = c {
                let mut v = self.tile_cdfs.lock();
                v.push(c);
                kanca.cdf(&v);
            }
        }
        if self.karo_biten.fetch_add(1, Ordering::AcqRel) + 1 == self.karolar.len() {
            let mut sh = self.sahip.lock();
            kare_sonu(
                &mut *sh.dec,
                self.kare.hdr,
                &self.karolar,
                &mut self.tile_cdfs.lock(),
                &mut self.tmvs_m.lock(),
                self.tmvs_stride,
                (!self.sinirli).then_some(self.havuz),
                true,
                self.tmvs_satirli,
            );
            kanca.karolar_bitti(&mut *sh.dec);
            self.karo_sonu_yapildi.store(true, Ordering::Release);
        }
    }

    /// Karo `t`nin SB satırı `s` çözüldü: tmvs satırları kare ızgarasına yazılır; bütün karoların
    /// kesinleştirdiği önek (dav1d `entropy_progress`) bağımlı kareye yayınlanır.
    fn tmvs_satiri(&self, t: usize, s: usize, isi: &KaroIsi) {
        if !self.tmvs_satirli {
            return;
        }
        let Some(kanca) = self.kanca else { return };
        let b = self.karolar[t].bilgi;
        let sb4 = 1usize << self.kare.sabit.sb_shift;
        let y0 = (s * sb4).max(b.row_start);
        let y1 = ((s + 1) * sb4).min(b.row_end);
        let lo = y0 >> 1;
        let hi = y1 >> 1;
        let stride = self.tmvs_stride;
        let mut g = self.tmvs_m.lock();
        let toplam = g.len() / stride.max(1);
        if hi > lo && hi <= toplam {
            isi.refmvs.save_tile_temporal_dilim(
                &mut g[lo * stride..hi * stride],
                stride,
                lo,
                b.row_end,
                b.col_end,
            );
        }
        let mut il = self.tmvs_il.lock();
        il.0[t] = il.0[t].max(hi);
        let mut r = toplam;
        for (k, y) in self.karolar.iter().zip(il.0.iter()) {
            let uc = k.bilgi.row_end >> 1;
            if *y < uc.min(toplam) {
                r = r.min(*y);
            }
        }
        if r > il.1 && r < toplam {
            il.1 = r;
            kanca.tmvs_satirlar(&g, r);
        }
    }

    /// SB satırı `s` süzgeçlerden çıktı (`Cdef(s)` ya da süzgeç görevi yoksa `Suzgec(s)`): ardışık biten
    /// önek için kesinleşen luma satırları `[0, S·(k + 1) − 8)` iskelete yayınlanır.
    fn satir_bitti(&self, s: usize) {
        let Some(pix) = self.pix_yayin.as_ref() else {
            return;
        };
        self.satir_ok[s].store(true, Ordering::Release);
        let mut k = self.yayin_sonraki.lock();
        let eski = *k;
        while *k < self.sbh && self.satir_ok[*k].load(Ordering::Acquire) {
            *k += 1;
        }
        if *k > eski && *k < self.sbh {
            pix.satir_yayinla((self.sb_px * *k - 8) as u32);
        }
    }

    /// Karo `t`nin ve bütün karelerin ertelenmiş şerit sayısı tavanların altındaysa bir yer ayırır
    /// (yazım bitince düşülür). Karo sayacını yalnız karonun zinciri artırır.
    fn yaz_erteleyebilir(&self, t: usize) -> bool {
        let karo = &self.karolar[t].askida;
        if karo.load(Ordering::Acquire) >= YAZ_BEKLEME_SINIRI {
            return false;
        }
        let n = self.yaz_askida.fetch_add(1, Ordering::AcqRel);
        if n >= self.yaz_tavan {
            self.yaz_askida.fetch_sub(1, Ordering::AcqRel);
            return false;
        }
        karo.fetch_add(1, Ordering::AcqRel);
        self.yaz_tepe.fetch_max(n + 1, Ordering::Relaxed);
        true
    }

    /// `Suzgec(s)` hatada ya da atlanınca bitmiş sayılan görevler: kalan `Suzgec` zinciri ve henüz
    /// kuyruğa girmemiş satır süzgeç görevleri.
    fn suzgec_kalan(&self, s: usize) -> usize {
        (self.sbh - s) * (1 + self.suzgecler.satir_gorevi())
    }
}

impl<'g> Grafik for KareGrafigi<'g, '_> {
    type Isci = Isci<'g>;

    fn hazir(&self, g: &Gorev) -> bool {
        match g.tur {
            GorevTuru::Yaz | GorevTuru::Grain => true,
            // Karo kendi önceki satırına bağlıdır, o da zincirle sıralıdır; başka karelere bağımlılık
            // `dis_hazir`dedir. D1: yeniden yapılandırma karonun ayrıştırması bitince başlar.
            GorevTuru::Ayr | GorevTuru::OnCdf | GorevTuru::Karo => {
                (!self.d1
                    || g.tur == GorevTuru::Ayr
                    || self.karolar[g.karo as usize]
                        .ayr_bitti
                        .load(Ordering::Acquire))
                    && (!self.zincir_basi(g)
                        || self.acik_zincir.load(Ordering::Acquire) < self.zincir_tavani)
                    && self.dis_hazir(g)
            }
            GorevTuru::Suzgec => {
                let s = g.s as usize;
                self.hata_var.load(Ordering::Acquire)
                    || (self.suz_ilerleme.load(Ordering::Acquire) == s
                        && self.satirlar[s].gelen.load(Ordering::Acquire) == self.n_cols)
            }
            // Bağımlılıkları bitince kuyruğa girerler.
            GorevTuru::Cdef => true,
        }
    }

    fn yurut(&self, g: Gorev, z: &Zamanlayici, isci: &mut Isci<'g>) -> Option<Gorev> {
        let s = g.s as usize;
        if self.zincir_basi(&g) && !self.zincir_ac() {
            z.ekle(g);
            return None;
        }
        match g.tur {
            GorevTuru::Karo => {
                let t = g.karo as usize;
                // Kalan satırların karo ve yazım görevleri.
                let kalan = 2 * (self.karolar[t].bilgi.s1 - s);
                if self.hata_ilk.load(Ordering::Acquire) < t {
                    self.zincir_kapat();
                    z.tamamla(kalan);
                    return None;
                }
                if self.d1 && self.karolar[t].ayr_hata.load(Ordering::Acquire) {
                    // Ayrıştırma hatayı kaydetti; kalan görevler bitmiş sayılır.
                    self.zincir_kapat();
                    z.tamamla(kalan);
                    z.uyandir_gerekirse();
                    return None;
                }
                let t0 = zaman::simdi();
                let sonuc =
                    std::panic::catch_unwind(core::panic::AssertUnwindSafe(|| -> Result<_> {
                        if self.d1 {
                            return self.rek_satiri(t, s, &mut isci.scratch);
                        }
                        let mut kilit = self.karolar[t].is.lock();
                        if kilit.is_none() {
                            *kilit = Some(self.karo_isi_kur(&self.karolar[t].bilgi)?);
                        }
                        let isi = kilit.as_mut().ok_or(Error::InvalidState("karo işi yok"))?;
                        let r = self.karo_satiri(t, s, isi, &mut isci.scratch, false)?;
                        self.tmvs_satiri(t, s, isi);
                        Ok(r)
                    }))
                    .unwrap_or(Err(Error::InvalidState("paralel işçi görevi panikledi")));
                zaman::bekleme("g_karo", t as u64, s as u64, t0);
                match sonuc {
                    Ok((son, y)) => {
                        // Kopya kritik yoldan çıkar: boşta işçi varsa `Yaz(t, s)` kuyruğa girer, işçi
                        // `Karo(t, s + 1)` ile sürer. Son satırda (sürecek karo görevi yok), boşta işçi
                        // yokken (işçiler karo zincirleriyle dolu: ertelenen kopya süzgeç zincirini
                        // geciktirir) ya da yazım birikmişken (karoda ya da bütün karelerde tavan)
                        // kopya burada yapılır.
                        let yerinde = if son || !z.bosta_isci_var() || !self.yaz_erteleyebilir(t) {
                            Some(y)
                        } else {
                            let mut bek = self.karolar[t].yazilacak.lock();
                            // Uzunluk `askida`yla sınırlıdır; tek ayırma rezervasyondaki boydur.
                            if bek.capacity() == 0 {
                                bek.reserve_exact(YAZ_BEKLEME_SINIRI);
                            }
                            bek.push((s, y));
                            None
                        };
                        match yerinde {
                            None => {
                                z.ekle(Gorev {
                                    tur: GorevTuru::Yaz,
                                    ..g
                                });
                                z.tamamla(1);
                            }
                            Some(y) => {
                                self.satir_yaz_korumali(z, t, s, y);
                                z.tamamla(2);
                            }
                        }
                        if son && !self.d1 {
                            self.karo_bitti(t);
                        }
                        if son {
                            self.zincir_kapat();
                            return None;
                        }
                        self.surdur(Gorev { s: g.s + 1, ..g }, z, isci)
                    }
                    Err(e) => {
                        self.zincir_kapat();
                        self.hata_kaydet(t, e);
                        z.tamamla(kalan);
                        z.uyandir_gerekirse();
                        None
                    }
                }
            }
            GorevTuru::Ayr => {
                let t = g.karo as usize;
                let yuva = &self.karolar[t];
                if self.hata_ilk.load(Ordering::Acquire) < t {
                    self.zincir_kapat();
                    yuva.ayr_hata.store(true, Ordering::Release);
                    yuva.ayr_bitti.store(true, Ordering::Release);
                    z.tamamla(1);
                    z.uyandir_gerekirse();
                    return None;
                }
                let bilgi = yuva.bilgi;
                let t0 = zaman::simdi();
                let sonuc =
                    std::panic::catch_unwind(core::panic::AssertUnwindSafe(|| -> Result<_> {
                        let s0 = s.max(bilgi.s0);
                        for sr in s0..bilgi.s1 {
                            let g = Gorev { s: sr as u32, ..g };
                            if sr > s0 && !self.dis_hazir(&g) {
                                return Ok(Some(g));
                            }
                            let mut kilit = yuva.is.lock();
                            if kilit.is_none() {
                                *kilit = Some(self.karo_isi_kur(&bilgi)?);
                            }
                            let isi = kilit.as_mut().ok_or(Error::InvalidState("karo işi yok"))?;
                            self.ayr_satiri(t, sr, isi, &mut isci.scratch)?;
                            self.tmvs_satiri(t, sr, isi);
                        }
                        self.ayr_bitir(t)?;
                        Ok(None)
                    }))
                    .unwrap_or(Err(Error::InvalidState("paralel işçi görevi panikledi")));
                zaman::bekleme("g_ayr", t as u64, 0, t0);
                self.askiya_al_ya_da_kapat(matches!(sonuc, Ok(Some(_))), isci);
                match sonuc {
                    Ok(Some(n)) => {
                        z.ekle(n);
                        return None;
                    }
                    Ok(None) => {
                        yuva.ayr_bitti.store(true, Ordering::Release);
                        z.uyandir_gerekirse();
                        self.karo_bitti(t);
                    }
                    Err(e) => {
                        self.hata_kaydet(t, e);
                        yuva.ayr_hata.store(true, Ordering::Release);
                        yuva.ayr_bitti.store(true, Ordering::Release);
                        z.uyandir_gerekirse();
                    }
                }
                z.tamamla(1);
                None
            }
            GorevTuru::OnCdf => {
                let t = g.karo as usize;
                let kalan = self.karolar[t].bilgi.s1 - s;
                if self.hata_var.load(Ordering::Acquire) {
                    z.tamamla(kalan);
                    return None;
                }
                let sonuc =
                    std::panic::catch_unwind(core::panic::AssertUnwindSafe(|| -> Result<bool> {
                        let mut kilit = self.on_is.lock();
                        if kilit.is_none() {
                            *kilit = Some(self.karo_isi_kur(&self.karolar[t].bilgi)?);
                        }
                        let isi = kilit
                            .as_mut()
                            .ok_or(Error::InvalidState("ön geçiş işi yok"))?;
                        let (son, y) = self.karo_satiri(t, s, isi, &mut isci.scratch, true)?;
                        self.olc_dus(y.parca.bayt + y.bayt);
                        if son {
                            let c = isi.kd.as_ref().map(|kd| kd.cdf().clone());
                            if let (Some(c), Some(kanca)) = (c, self.kanca) {
                                let mut v = self.tile_cdfs.lock();
                                v.push(c);
                                kanca.cdf(&v);
                                self.on_bitti.store(true, Ordering::Release);
                            }
                            // Ön geçiş durumu biter: MV ızgarası havuza döner (kare başına yeniden ayrılmaz).
                            if let Some(bitmis) = kilit.take()
                                && !self.sinirli
                            {
                                self.havuz.put_tile_mv_grid(bitmis.refmvs.grid);
                            }
                        }
                        Ok(son)
                    }))
                    .unwrap_or(Err(Error::InvalidState("ön geçiş görevi panikledi")));
                match sonuc {
                    Ok(son) => {
                        z.tamamla(1);
                        if son {
                            return None;
                        }
                        self.surdur(Gorev { s: g.s + 1, ..g }, z, isci)
                    }
                    // Hata: yayın yok; normal karo zinciri aynı hatayı raporlar (ya da CDF'yi kendisi yayınlar).
                    Err(_) => {
                        z.tamamla(kalan);
                        None
                    }
                }
            }
            GorevTuru::Yaz => {
                let t = g.karo as usize;
                let y = {
                    let mut bek = self.karolar[t].yazilacak.lock();
                    bek.iter()
                        .position(|(r, _)| *r == s)
                        .map(|i| bek.swap_remove(i).1)
                };
                if let Some(y) = y {
                    self.satir_yaz_korumali(z, t, s, y);
                    self.karolar[t].askida.fetch_sub(1, Ordering::AcqRel);
                    self.yaz_askida.fetch_sub(1, Ordering::AcqRel);
                }
                z.tamamla(1);
                None
            }
            GorevTuru::Suzgec => {
                if self.hata_var.load(Ordering::Acquire) {
                    z.tamamla(self.suzgec_kalan(s));
                    return None;
                }
                let sonuc =
                    std::panic::catch_unwind(core::panic::AssertUnwindSafe(|| self.suzgec(s)))
                        .unwrap_or(Err(Error::InvalidState("paralel işçi görevi panikledi")));
                if let Err(e) = sonuc {
                    self.hata_kaydet(SUZGEC_HATA, e);
                    z.tamamla(self.suzgec_kalan(s));
                    z.uyandir_gerekirse();
                    return None;
                }
                self.suz_ilerleme.store(s + 1, Ordering::Release);
                if self.suzgecler.satir_gorevi() == 0 {
                    self.satir_bitti(s);
                }
                // Zincir kritik yoldadır: hazırsa `Suzgec(s + 1)` bu işçide sürer, satırın süzgeç
                // görevi kuyruğa girer; değilse işçi süzgeç görevini sürer.
                let bolge = self.suzgecler.ilk_gorev(g.s);
                let sonraki = (s + 1 < self.sbh).then_some(Gorev { s: g.s + 1, ..g });
                let devam = match sonraki {
                    Some(n) if self.hazir(&n) => {
                        if let Some(b) = bolge {
                            z.ekle(b);
                        }
                        Some(n)
                    }
                    Some(n) => {
                        z.ekle(n);
                        bolge
                    }
                    None => bolge,
                };
                z.tamamla(1);
                devam
            }
            GorevTuru::Grain => {
                if let Some(gi) = self.grain.as_ref() {
                    let t0 = zaman::simdi();
                    // Panik (olmamalı) yalnız ön hazırlığı düşürür: çıktı aşaması şablonları kendisi üretir.
                    if let Ok(p) = std::panic::catch_unwind(core::panic::AssertUnwindSafe(|| {
                        crate::decode::filmgrain::on_hazirla(gi.bd, gi.chroma, gi.data, gi.dsp)
                    })) {
                        self.olc(crate::decode::filmgrain::on_hazirla_bayti());
                        *self.grain_sonuc.lock() = Some(p);
                    }
                    zaman::bekleme("g_grain", 0, 0, t0);
                }
                z.tamamla(1);
                None
            }
            GorevTuru::Cdef => {
                if self.hata_var.load(Ordering::Acquire) {
                    z.tamamla(1);
                    return None;
                }
                let sonuc =
                    std::panic::catch_unwind(core::panic::AssertUnwindSafe(|| self.bolge(s, isci)))
                        .unwrap_or(Err(Error::InvalidState("paralel işçi görevi panikledi")));
                if let Err(e) = sonuc {
                    self.hata_kaydet(SUZGEC_HATA, e);
                    z.tamamla(1);
                    z.uyandir_gerekirse();
                    return None;
                }
                self.satir_bitti(s);
                z.tamamla(1);
                None
            }
        }
    }
}

/// Görev grafiğinin kare başı bellek rezervasyonu `U` (bkz. modül belgesi, bellek bütçesi): görevlerin
/// aynı anda tutabileceği tamponların bileşen bileşen üst sınırı (bayt). `zincir = min(n_isci,
/// n_karo)` eşzamanlı karo zinciri, `bolge = min(n_isci, sbh)` eşzamanlı süzgeç bölgesidir.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Rezervasyon {
    /// Karo çözüm tamponları: zincir başına bir `Scratch` (işçi tutar, kare sonunda havuza döner).
    scratch: usize,
    /// Karo durumları (kare sonuna dek, bütün karolar): segment haritası, MV ızgarası, blok
    /// bağlamı, CDF.
    karo: usize,
    /// Düzlem şeritleri: zincir başına çözülen bir şerit + ertelenmiş en çok
    /// [`YAZ_BEKLEME_SINIRI`] şerit (en geniş karo sütunu, SB satırı + üst kenar).
    serit: usize,
    /// Önceki şeridin üst kenar kopyası: zincir başına bir.
    ust: usize,
    /// Satır parçaları (LF/CDEF/LR çatalları): zincir başına çözülen ve ertelenmiş şeritlerdeki,
    /// artı bekleyen en çok `zincir · YATAN_SINIRI` parça.
    parca: usize,
    /// Satır sınır yedekleri (kare sonuna dek, bütün satırlar; kesin).
    yedek: usize,
    /// Süzgeç görevlerinin metaveri kopyaları (en kötü durumda bütün satırlar).
    meta: usize,
    /// CDEF işçi tamponları: bölge başına bir.
    cdef: usize,
    /// LR geçici tamponları: bölge başına bir çağrının en büyüğü.
    lr: usize,
    /// Film grain şablonları.
    grain: usize,
    /// Grafik yapıları (karo ve satır yuvaları, jetonlar, kuyruk).
    kurulum: usize,
    /// Güncelleme karosunun ayrıştırma ön geçişi (`OnCdf`; kareler arası hat): kendi karo durumu,
    /// şeridi, parçası ve çözüm tamponu.
    on_gecis: usize,
}

impl Rezervasyon {
    fn toplam(&self) -> usize {
        [
            self.scratch,
            self.karo,
            self.serit,
            self.ust,
            self.parca,
            self.yedek,
            self.meta,
            self.cdef,
            self.lr,
            self.grain,
            self.kurulum,
            self.on_gecis,
        ]
        .iter()
        .fold(0usize, |a, &b| a.saturating_add(b))
    }
}

/// Aynı anda koşan karo zinciri üst sınırı: bir zinciri aynı anda en çok bir işçi sürer.
fn zincir_sayisi(n_isci: usize, n_karo: usize) -> usize {
    n_isci.min(n_karo).max(1)
}

/// Aynı anda açık (başlamış, bitmemiş) karo zinciri üst sınırı. Kareler arası hatta zincirler askıya
/// alınıp başka işçide sürebilir: koşanlara ek olarak bir karo satırının bütün sütunları açık kalabilir.
fn acik_zincir_sayisi(zincir: usize, n_karo: usize, n_cols: usize, elastik: bool) -> usize {
    if elastik {
        (zincir + n_cols).min(n_karo).max(1)
    } else {
        zincir
    }
}

/// Bütün karolarda ertelenmiş şerit tavanı: ertelenen yazım boştaki işçi içindir; her işçi bir
/// zincirdeyse (`n_isci = zincir`) erteleme yoktur. Karo başına ayrıca [`YAZ_BEKLEME_SINIRI`].
fn yaz_tavani(n_isci: usize, zincir: usize) -> usize {
    (zincir * YAZ_BEKLEME_SINIRI).min(n_isci.saturating_sub(zincir))
}

/// Azalan sıralı `v`nin her öğesi en çok `tekrar` kez alınarak en büyük `k` öğenin toplamı.
fn en_buyukler(v: &[usize], tekrar: usize, k: usize) -> usize {
    let mut kalan = k;
    let mut toplam = 0usize;
    for &x in v {
        let n = tekrar.min(kalan);
        toplam = toplam.saturating_add(n.saturating_mul(x));
        kalan -= n;
        if kalan == 0 {
            break;
        }
    }
    toplam
}

/// Kare başlığından karo geometrisi (satır-major): görev grafiği ([`kare_coz`]) ve başlıktan
/// hesaplanan rezervasyon ([`RezervasyonTabani::basliktan`]) aynı işlevi kullanır. `bw`/`bh`
/// 8 piksele yuvarlanmış 4×4 birimi sayısıdır.
fn karo_geometrisi(
    hdr: &FrameHeader,
    bw: usize,
    bh: usize,
    sb_shift: u32,
) -> Result<Vec<KaroBilgi>> {
    let n_rows = usize::from(hdr.tiling.rows);
    let n_cols = usize::from(hdr.tiling.cols);
    let sb_step = 1usize << sb_shift;
    let sbh = (bh + sb_step - 1) >> sb_shift;
    let max_sb_cols = (bw + sb_step - 1) >> sb_shift;
    let mut v = Vec::new();
    v.try_reserve_exact(n_rows * n_cols)
        .map_err(|_| Error::AllocationFailed {
            requested: n_rows * n_cols * core::mem::size_of::<KaroBilgi>(),
        })?;
    for tile_row in 0..n_rows {
        let s0 = usize::from(hdr.tiling.row_start_sb[tile_row]);
        let s1 = usize::from(hdr.tiling.row_start_sb[tile_row + 1]).min(sbh);
        let row_start = s0 << sb_shift;
        let row_end_sb4 = s1 << sb_shift;
        let row_end = row_end_sb4.min(bh);
        for tile_col in 0..n_cols {
            let c0 = usize::from(hdr.tiling.col_start_sb[tile_col]);
            let c1 = usize::from(hdr.tiling.col_start_sb[tile_col + 1]).min(max_sb_cols);
            let col_start = c0 << sb_shift;
            let col_end_sb4 = c1 << sb_shift;
            v.push(KaroBilgi {
                tile_row,
                tile_col,
                row_start,
                row_end_sb4,
                row_end,
                col_start,
                col_end_sb4,
                col_end: col_end_sb4.min(bw),
                s0,
                s1,
                tile_segmap_stride: col_end_sb4.saturating_sub(col_start).max(32),
            });
        }
    }
    Ok(v)
}

/// Görev grafiğinin kare başı bellek rezervasyonu `U_graf` (bayt): yalnız kare başlığı ve dizi
/// özelliklerinden hesaplanan en kötü durum üst sınırı, `n_threads` işçide (kare başı kısma yok).
/// `Decoder::kare_rezervasyonu` (gönderimde `U`) ve [`kare_coz`] (tahsis yeri) aynı işlevi
/// kullanır; ikisi de canlı deftere ya da `Dec` yapılarına bakmaz, dolayısıyla belirlenimlidir.
pub(crate) fn graf_ust_siniri(
    hdr: &FrameHeader,
    chroma: crate::frame::ChromaFormat,
    bd: BitDepth,
    sb128: bool,
    n_threads: usize,
) -> Result<usize> {
    let taban = RezervasyonTabani::basliktan(
        hdr,
        chroma,
        bd,
        sb128,
        crate::decode::filmgrain::has_grain(&hdr.film_grain.data),
        (true, true),
    )?;
    Ok(taban.rezervasyon(taban.isci_tam(n_threads), true).toplam())
}

/// Rezervasyonun işçi sayısından bağımsız ölçümleri (kare başında bir kez, tek iş parçacığında,
/// görevler başlamadan); [`Self::rezervasyon`] işçi sayısına göre yalnız toplar.
struct RezervasyonTabani {
    /// Zincir başına `Scratch`.
    scratch_zincir: usize,
    /// Zincir başına süren karonun blok bağlamı ve CDF'si.
    karo_zincir: usize,
    /// Biten karolardan güncelleme karosunun CDF'si + bütün karoların segment haritası ve MV
    /// ızgarası.
    karo_sabit: usize,
    /// Karo başına şerit, üst kenar ve satır parçası baytı (azalan sıralı).
    serit: Vec<usize>,
    ust: Vec<usize>,
    parca: Vec<usize>,
    yedek: usize,
    meta: usize,
    /// Bölge başına CDEF kaynak satırları ve LR geçici tamponu.
    cdef_bolge: usize,
    lr_bolge: usize,
    grain: usize,
    /// Ön geçiş (`OnCdf`) karosunun bütün tamponları; yoksa 0.
    on_gecis: usize,
    /// Grafik yapılarının işçi sayısından bağımsız kısmı.
    kurulum_sabit: usize,
    n_karo: usize,
    n_cols: usize,
    sbh: usize,
}

impl RezervasyonTabani {
    /// İşçi sayısının en çok kullanılacağı değer (çağıran dahil): karo başına bir çözücü, süzgeç
    /// zinciri için bir ve her dört SB satırı için bir bölge işçisi, en çok `n_threads`.
    fn isci_tam(&self, n_threads: usize) -> usize {
        n_threads.min(self.n_karo + 1 + self.sbh / 4).max(1)
    }

    /// Kare başlığından hesaplanan rezervasyon tabanı (`Dec` yapılarına bakmaz): geometri,
    /// süzgeç açıklığı (`cdef`/`lr`: CDEF ve LR bu karede çalıştırılacaksa) ve film grain
    /// şablonu (`grain`). `kare_coz` ve [`graf_ust_siniri`] ortak kullanır.
    fn basliktan(
        hdr: &FrameHeader,
        chroma: crate::frame::ChromaFormat,
        bd: BitDepth,
        sb128: bool,
        grain: bool,
        (run_cdef, run_lr): (bool, bool),
    ) -> Result<Self> {
        use core::mem::size_of;
        let width = hdr.width[0] as usize;
        let height = hdr.height as usize;
        let pic = PicBuf::geometri(width, height, chroma, bd)?;
        let bw = ((width + 7) >> 3) << 1;
        let bh = ((height + 7) >> 3) << 1;
        let sb_shift = 4 + u32::from(sb128);
        let sb_step = 1usize << sb_shift;
        let sb_px = 64usize << usize::from(sb128);
        let sb128w = (bw + 31) >> 5;
        let sbh = (bh + sb_step - 1) >> sb_shift;
        let n_cols = usize::from(hdr.tiling.cols);
        let karolar = karo_geometrisi(hdr, bw, bh, sb_shift)?;
        let n_karo = karolar.len();
        let keyframe = matches!(hdr.frame_type, FrameType::Key | FrameType::Intra);
        let need_refmvs = !keyframe || hdr.allow_intrabc;
        let need_segmap = hdr.segmentation.enabled && hdr.segmentation.update_map;
        let sr_mul = if hdr.width[0] != hdr.width[1] { 2 } else { 1 };
        let ss_ver = pic.ss_ver;
        let (w4, h4) = ((width + 3) >> 2, (height + 3) >> 2);
        let lf_geo = (hdr.loopfilter.level_y[0] != 0 || hdr.loopfilter.level_y[1] != 0)
            .then(|| (w4, h4, ss_ver, (w4 + 31) >> 5));
        let lr_geo = LrState::geometri(hdr, chroma);
        let lr_acik = run_lr && lr_geo.is_some();
        let restore_planes = lr_geo.as_ref().map_or(0, |(l, _)| l.restore_planes);
        let cdef_acik = run_cdef
            && (hdr.cdef.y_strength.iter().any(|&v| v != 0)
                || hdr.cdef.uv_strength.iter().any(|&v| v != 0));
        let cdef_geo = CdefState::kare_geometrisi(bw, bh);
        let (iw4, ih4) = (bw, bh);
        let guncel = (m4e_on_gecis() && hdr.refresh_context && hdr.refresh_frame_flags != 0)
            .then(|| usize::from(hdr.tiling.update).min(n_karo.saturating_sub(1)));
        let karo_zincir = Blocks::tile_byte_len(sb128w) + size_of::<CdfContext>();
        let mut on_gecis = 0usize;
        let mut karo_sabit = size_of::<CdfContext>();
        let mut serit = Vec::with_capacity(n_karo);
        let mut ust = Vec::with_capacity(n_karo);
        let mut parca = Vec::with_capacity(n_karo);
        for (t, b) in karolar.iter().enumerate() {
            let sabit0 = karo_sabit;
            if need_segmap {
                karo_sabit +=
                    b.tile_segmap_stride * b.row_end_sb4.saturating_sub(b.row_start).max(32);
            }
            if need_refmvs {
                karo_sabit += RefMvs::karo_izgara_bayti_geo(
                    iw4,
                    ih4,
                    TileBounds {
                        row_start: b.row_start,
                        row_end: b.row_end,
                        col_start: b.col_start,
                        col_end: b.col_end,
                    },
                );
            }
            serit.push(pic.serit_bayti(sb_px + UST_SATIR, b.col_start, b.col_end_sb4)?);
            let (y_st, uv_st) = pic.serit_adimlari(b.col_start, b.col_end_sb4)?;
            ust.push(UST_SATIR * y_st + 2 * (UST_SATIR >> pic.ss_ver) * uv_st);
            // Satır parçası: LF maske tabanı 32 satıra hizalı olduğundan tek ve çift SB satırları
            // (64 piksel SB'de) farklı boyutludur; karonun ilk iki satırının büyüğü.
            let mut p_max = 0usize;
            for s in b.s0..b.s1.min(b.s0 + 2) {
                let (y0, y1) = (s * sb_step, (s + 1) * sb_step);
                let lf = lf_geo.map_or(0, |g| {
                    crate::decode::loopfilter::LfFrame::fork_bayti_geo(
                        g,
                        y0,
                        y1,
                        b.col_start,
                        b.col_end_sb4,
                    )
                });
                let cdef = CdefState::fork_bayti(y0, y1, b.col_start, b.col_end_sb4);
                let lr = if lr_geo.is_some() {
                    let sx = ((b.col_end_sb4 + 15) >> 4).saturating_sub(b.col_start >> 4) + 1;
                    let sy = ((y1 - y0) >> 4) + 1;
                    LrState::fork_bayti(sx * sr_mul * sy * 3 + 6)
                } else {
                    0
                };
                p_max = p_max.max(lf + cdef + lr);
            }
            parca.push(p_max);
            if guncel == Some(t) {
                on_gecis = karo_zincir
                    + (karo_sabit - sabit0)
                    + serit.last().copied().unwrap_or(0)
                    + ust.last().copied().unwrap_or(0)
                    + p_max
                    + Scratch::tile_byte_len(bd);
            }
        }
        for v in [&mut serit, &mut ust, &mut parca] {
            v.sort_unstable_by(|a, b| b.cmp(a));
        }
        let n_planes = if pic.has_chroma { 3 } else { 1 };
        let dikis = 4 * pic.stride[..n_planes].iter().sum::<usize>();
        let (mut yedek, mut meta) = (0usize, 0usize);
        for s in 0..sbh {
            if lr_acik {
                yedek += LrCdefBackup::satir_yakala_bayti(
                    &pic,
                    restore_planes,
                    s * sb_px,
                    (s + 1) * sb_px,
                );
                if let Some((lr, birim)) = lr_geo.as_ref() {
                    meta += lr.satir_kopyasi_bayti_satirli(birim / lr.sb128w.max(1), s, sb128);
                }
            }
            if cdef_acik {
                if s + 1 < sbh {
                    yedek += dikis;
                }
                meta += CdefState::satir_kopyasi_bayti_geo(cdef_geo, s, sb_px);
            }
        }
        // Görev sayısı üst sınırı (`kare_coz` `toplam`ı; ön CDF görevi en kötü durumda sayılır).
        let satir_gorevi = usize::from(cdef_acik || lr_acik);
        let mut gorev_sayisi = sbh + usize::from(grain) + sbh * satir_gorevi;
        for b in &karolar {
            gorev_sayisi += 2 * (b.s1 - b.s0);
        }
        if let Some(b) = guncel.and_then(|t| karolar.get(t)) {
            gorev_sayisi += b.s1 - b.s0;
        }
        let kurulum_sabit = n_karo
            * (size_of::<KaroYuvasi<'_>>()
                + YAZ_BEKLEME_SINIRI * size_of::<(usize, YazIsi)>()
                + size_of::<Gorev>())
            + sbh
                * (size_of::<SatirYuvasi>()
                    + size_of::<OnceLock<SatirYedegi>>()
                    + size_of::<Mutex<SatirMeta>>()
                    + 2 * size_of::<usize>()
                    + n_cols
                    + 4 * size_of::<u32>())
            + n_cols * size_of::<[(usize, usize); 3]>()
            + 2 * gorev_sayisi * size_of::<Gorev>()
            + 1024;
        Ok(Self {
            scratch_zincir: Scratch::tile_byte_len(bd),
            karo_zincir,
            on_gecis,
            karo_sabit,
            serit,
            ust,
            parca,
            yedek,
            meta,
            cdef_bolge: if cdef_acik {
                CdefAkis::kaynak_bayti_geo(pic.bpp, ss_ver, pic.stride[0], pic.stride[1])
            } else {
                0
            },
            lr_bolge: if lr_acik {
                crate::decode::lr::sb_satiri_gecici_bayti(pic.stride[0], pic.bpp, sb128)
            } else {
                0
            },
            grain: if grain {
                crate::decode::filmgrain::on_hazirla_bayti()
            } else {
                0
            },
            kurulum_sabit,
            n_karo,
            n_cols: usize::from(hdr.tiling.cols),
            sbh,
        })
    }

    /// `n_isci` işçili rezervasyon (yalnız toplamalar).
    fn rezervasyon(&self, n_isci: usize, elastik: bool) -> Rezervasyon {
        let zincir = zincir_sayisi(n_isci, self.n_karo);
        let acik = acik_zincir_sayisi(zincir, self.n_karo, self.n_cols, elastik);
        let yaz_tavan = yaz_tavani(n_isci, zincir);
        let bolge = n_isci.min(self.sbh).max(1);
        // Zincir başına çözülen bir şerit ve parça, ertelenmiş en çok `yaz_tavan` şerit ve parça
        // (karo başına en çok `YAZ_BEKLEME_SINIRI`), bekleyen en çok `zincir · YATAN_SINIRI` parça.
        Rezervasyon {
            scratch: zincir * self.scratch_zincir,
            karo: acik * self.karo_zincir + self.karo_sabit,
            serit: en_buyukler(&self.serit, 1, zincir)
                + en_buyukler(&self.serit, YAZ_BEKLEME_SINIRI, yaz_tavan),
            ust: en_buyukler(&self.ust, 1, acik),
            parca: en_buyukler(&self.parca, 1, zincir)
                + en_buyukler(&self.parca, YAZ_BEKLEME_SINIRI, yaz_tavan)
                + zincir * YATAN_SINIRI * self.parca.first().copied().unwrap_or(0),
            yedek: self.yedek,
            meta: self.meta,
            cdef: bolge * self.cdef_bolge,
            lr: bolge * self.lr_bolge,
            grain: self.grain,
            kurulum: self.kurulum_sabit
                + 2 * zincir * YATAN_SINIRI * core::mem::size_of::<(usize, SatirParcasi)>(),
            on_gecis: if elastik { self.on_gecis } else { 0 },
        }
    }
}

/// Rezervasyonu kare sonunda (her çıkış yolunda) defterden düşer.
struct RezervasyonBekcisi<'b> {
    butce: &'b Butce,
    bayt: usize,
}

impl Drop for RezervasyonBekcisi<'_> {
    fn drop(&mut self) {
        self.butce.birak(self.bayt);
    }
}

/// Görev grafiği sonucu: LR şerit sınırı yedeği (çalışma tamponlarına döner) ve süzgeçler
/// satır başına yapıldı mı (kare sonu süzgeçleri atlanır).
pub(super) struct GorevSonuc {
    pub(super) pre: Option<crate::decode::lr::LrCdefBackup>,
    /// Kare başında hazırlanan film grain şablonları (istenmediyse ya da hazırlanamadıysa `None`).
    pub(super) grain: Option<alloc::boxed::Box<crate::decode::filmgrain::GrainPrep>>,
}

/// Karenin kullandığı, henüz bitmemiş referans düzlemleri (yinelenmesiz). Boyutu farklı (ölçekli)
/// referans atlanır: satır kestirimi ona uymaz, okuyucu bloklu bekler.
fn bitmemis_referanslar<'g>(
    hdr: &FrameHeader,
    refs: &'g [Option<Arc<RefFrame>>; 8],
) -> [Option<&'g PixShared>; 7] {
    let mut v: [Option<&'g PixShared>; 7] = [None; 7];
    let mut n = 0;
    for &i in &hdr.refidx {
        let Some(p) = refs
            .get(usize::from(i as u8))
            .and_then(|r| r.as_deref())
            .map(|r| &*r.pic)
        else {
            continue;
        };
        let ayni_boy = p.height == hdr.height as usize && p.width == hdr.width[0] as usize;
        if ayni_boy && !p.is_done() && !v[..n].iter().flatten().any(|q| core::ptr::eq(*q, p)) {
            v[n] = Some(p);
            n += 1;
        }
    }
    v
}

/// Kareyi görev grafiğiyle çözer: karo × SB satırı görevleri ve süzgeç zinciri; deblocking,
/// CDEF ve LR burada biter. `tmvs` boş değilse kaydedilen temporal ızgaradır.
#[allow(clippy::too_many_arguments)]
pub(super) fn kare_coz<'g>(
    dec: &'g mut Dec<'_>,
    hdr: &'g FrameHeader,
    tiles: &'g [&'g [u8]],
    cdf_in: &'g super::CdfGirdisi<'g>,
    tile_cdfs: &Mutex<Vec<CdfContext>>,
    tmvs: &Mutex<Vec<TemporalBlock>>,
    tmvs_stride: usize,
    butce: &'g Butce,
    work_bufs: &mut WorkFrameBufs,
    filtreler: (bool, bool, bool),
    pool: &'g crate::thread::WorkerPool,
    grain: Option<crate::decode::sbpipe::GrainIstegi<'g>>,
    iskelet: Option<(Arc<PixShared>, PixWriter)>,
    kanca: Option<&'g dyn Kancalar>,
    elastik: bool,
) -> Result<GorevSonuc> {
    let t_kare = zaman::simdi();
    let n_cols = usize::from(hdr.tiling.cols);
    let keyframe = matches!(hdr.frame_type, FrameType::Key | FrameType::Intra);
    let sbh = (dec.bh + dec.sb_step - 1) >> dec.sb_shift;
    let bilgiler = karo_geometrisi(hdr, dec.bw, dec.bh, dec.sb_shift)?;
    let mut karolar = Vec::new();
    karolar
        .try_reserve_exact(bilgiler.len())
        .map_err(|_| Error::AllocationFailed {
            requested: bilgiler.len() * core::mem::size_of::<KaroYuvasi<'_>>(),
        })?;
    let mut ilk = Vec::new();
    let mut toplam = sbh;
    // D1: kareler arası hatta, bütçe sınırı yokken ve tmvs satır yayını varken ayrıştırma ayrı görev.
    let d1 = d1_acik()
        && elastik
        && kanca.is_some()
        && !butce.has_limit()
        && m4e_tmvs_satir()
        && !tmvs.lock().is_empty()
        && d1_agir_kare(
            tiles.iter().map(|t| t.len()).sum(),
            (hdr.width[0] as usize).saturating_mul(hdr.height as usize),
            tiles.len(),
            pool.n_threads(),
        );
    #[cfg(test)]
    if d1 {
        D1_KARE_TEST.fetch_add(1, Ordering::Relaxed);
    }
    for (t, bilgi) in bilgiler.into_iter().enumerate() {
        if d1 {
            ilk.push(Gorev {
                s: 0,
                tur: GorevTuru::Ayr,
                karo: t as u32,
            });
            toplam += 1;
        }
        ilk.push(Gorev {
            s: bilgi.s0 as u32,
            tur: GorevTuru::Karo,
            karo: t as u32,
        });
        // Satır başına karo ve yazım görevi.
        toplam += 2 * (bilgi.s1 - bilgi.s0);
        karolar.push(KaroYuvasi {
            bilgi,
            data: tiles[t],
            is: Mutex::new(None),
            yazilacak: Mutex::new(Vec::new()),
            askida: AtomicUsize::new(0),
            ayr_parca: Mutex::new(Vec::new()),
            rek: Mutex::new(None),
            ayr_bitti: AtomicBool::new(false),
            ayr_hata: AtomicBool::new(false),
        });
    }
    let upd_t = usize::from(hdr.tiling.update).min(karolar.len().saturating_sub(1));
    if !d1
        && kanca.is_some()
        && m4e_on_gecis()
        && hdr.refresh_context
        && hdr.refresh_frame_flags != 0
    {
        let b = &karolar[upd_t].bilgi;
        ilk.push(Gorev {
            s: b.s0 as u32,
            tur: GorevTuru::OnCdf,
            karo: upd_t as u32,
        });
        toplam += b.s1 - b.s0;
    }
    if sbh > 0 {
        ilk.push(Gorev {
            s: 0,
            tur: GorevTuru::Suzgec,
            karo: 0,
        });
    }
    // sbpipe tüketicisi gibi: film grain şablonları ilk SB satırı çözülürken boştaki işçide hazırlanır,
    // çıktı aşaması kritik yolda üretmez.
    if grain.is_some() {
        ilk.push(Gorev {
            s: 0,
            tur: GorevTuru::Grain,
            karo: 0,
        });
        toplam += 1;
    }
    let mut satirlar = Vec::new();
    satirlar
        .try_reserve_exact(sbh)
        .map_err(|_| Error::AllocationFailed {
            requested: sbh * core::mem::size_of::<SatirYuvasi>(),
        })?;
    satirlar.extend((0..sbh).map(|_| SatirYuvasi {
        gelen: AtomicU32::new(0),
    }));
    let kare_refs = dec.refs;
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
    // Süzgeçler: deblocking `Suzgec(s)` zincirinde (`StSuzgec`), CDEF / LR satır görevlerinde.
    let (run_deblock, run_cdef, run_lr) = filtreler;
    let suz = StSuzgec::kur(dec, hdr, butce, work_bufs, (run_deblock, false, false))?;
    let mut cdef = if run_cdef {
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
    // Bölgeler işçi tamponlarıyla süzer: kare başı sıralı durum gereksiz.
    if let Some(c) = cdef.as_mut() {
        c.sirali_durumu_birak();
    }
    // Görev içi ölçüm defteri (bkz. modül belgesi, bellek bütçesi).
    let ic = Butce::sinirsiz();
    let lr_acik = run_lr && dec.lr.is_some();
    let restore_planes = dec.lr.as_ref().map_or(0, |lr| lr.restore_planes);
    if lr_acik && let Some(lr) = dec.lr.as_ref() {
        lr.sayac_baslat(&mut dec.tools);
    }
    let suzgecler = Suzgecler {
        cdef,
        lr: lr_acik,
        restore_planes,
        lr_kernels: LrKernels {
            wiener: dec.bdsp.lr().wiener,
            sgr: dec.bdsp.lr().sgr,
        },
        sb128: dec.sb128,
        bd: dec.bd,
        frame_no: dec.frame_no,
        butce: &ic,
    };
    toplam += sbh * suzgecler.satir_gorevi();
    let n_karo = karolar.len();
    // İşçi sayısı (çağıran dahil; dav1d n_fc = 1): karo başına bir çözücü, süzgeç zinciri için bir ve
    // her dört SB satırı için bir bölge işçisi, en çok `n_threads` (bölgeler karo sayısından bağımsız
    // paralellik verir). Fazlası iş bulamaz ama kare başında uyanıp kare sonunda birleşir: küçük tek
    // karolu karelerde (ccvb, fg10: 1 karo, 4–5 satır) `n_threads` işçi t16'da %15–22 gerilemeydi;
    // 8K'da (4 karo, 34–68 satır) sınır `n_threads`tir (ölçüm: M4-D (b) işçi sınırı deneyi).
    let need_refmvs = !keyframe || hdr.allow_intrabc;
    let need_segmap = hdr.segmentation.enabled && hdr.segmentation.update_map;
    let sr_mul = if hdr.width[0] != hdr.width[1] { 2 } else { 1 };
    // Kare başı rezervasyon (tek iş parçacığında, belirlenimli): görevler deftere yazmaz. Kareler
    // arası hatta (`elastik`, n_fc > 1) yalnız kare başlığından hesaplanan en kötü durum üst
    // sınırıdır ([`graf_ust_siniri`]; gönderimde `U`ya girenle aynı) ve işçi sayısı kısılmaz.
    let (cdef_calisir, lr_calisir) = (filtreler.1, filtreler.2);
    let taban = if elastik {
        RezervasyonTabani::basliktan(
            hdr,
            dec.chroma,
            dec.bd,
            dec.sb128,
            crate::decode::filmgrain::has_grain(&hdr.film_grain.data),
            (true, true),
        )?
    } else {
        RezervasyonTabani::basliktan(
            hdr,
            dec.chroma,
            dec.bd,
            dec.sb128,
            grain.is_some(),
            (cdef_calisir, lr_calisir),
        )?
    };
    let n_isci_tam = taban.isci_tam(pool.n_threads());
    let mut n_isci = n_isci_tam;
    let mut rez = taban.rezervasyon(n_isci, elastik);
    if !elastik {
        // Bellek kısması (yalnız `n_fc = 1`): `U`, kare başındaki canlı defter (kalıcı taban + bu
        // karenin tamponları) ile tek işçili rezervasyonun toplamını aşıyorsa işçi sayısı buna
        // sığana dek azaltılır (en az bir işçi, bir zincir). Böylece karenin tepesi (canlı + `U`)
        // tek işçili grafiğin kare tepesinin (canlı + `U(1)`) iki katını aşmaz: küçük, çok karolu
        // karelerde zincir başı tamponlar düzlemlerden büyüktür. Eşik yalnız canlı defter olsaydı
        // referanssız anahtar karelerde (canlı küçük) akış tepesinden uzakken de kısılırdı (fg10 /
        // t10103 t8 duvar süresi +%3 / +%5). Karar bütçe sınırından bağımsızdır (P / P − 1
        // sözleşmesi korunur) ve tek kare uçuştayken belirlenimlidir. `U` işçi sayısıyla
        // azalmayan olduğundan ilk uyan en büyük işçi sayısıdır. Kareler arası hatta (n_fc > 1)
        // canlı defter eşzamanlı karelere bağlı olduğundan kısma yoktur (belirlenim).
        let esik = butce
            .ust_canli()
            .saturating_add(taban.rezervasyon(1, false).toplam());
        while rez.toplam() > esik && n_isci > 1 {
            n_isci -= 1;
            rez = taban.rezervasyon(n_isci, false);
        }
    }
    drop(taban);
    if n_isci < n_isci_tam {
        M4D_KISMA_KARE.fetch_add(1, Ordering::Relaxed);
        M4D_KISMA_ISCI.fetch_add((n_isci_tam - n_isci) as u64, Ordering::Relaxed);
    }
    let zincir = zincir_sayisi(n_isci, n_karo);
    let u = rez.toplam();
    butce.ayir(u)?;
    let _rezervasyon = RezervasyonBekcisi { butce, bayt: u };
    let _ = ic.ayir(rez.kurulum);
    // Kare düzlemi görev boyunca paylaşılan düzlemde: karo parçaları ve süzgeç birimleri jetonlarla.
    let sb_px = 64usize << usize::from(dec.sb128);
    let geo = dec.pic.geometri_bos();
    // İskelet (kareler arası hat): düzlem çağıranın kurduğu paylaşılan iskelette; sonuç orada kalır.
    let (pix, iskelet_yazar) = match iskelet {
        Some((p, w)) => (p, Some(w)),
        None => {
            let pic = core::mem::replace(&mut dec.pic, geo.geometri_bos());
            (Arc::new(PixShared::new(pic, false)), None)
        }
    };
    let iskeletli = iskelet_yazar.is_some();
    let jetonlar = {
        let n_pl = if geo.has_chroma { 3 } else { 1 };
        let kolonlar: Vec<[(usize, usize); 3]> = karolar[..n_cols.min(karolar.len())]
            .iter()
            .map(|k| {
                let mut c = [(0usize, 0usize); 3];
                for (p, x) in c.iter_mut().enumerate().take(n_pl) {
                    let sh = if p == 0 { 0 } else { geo.ss_hor };
                    let x0 = (((k.bilgi.col_start * 4) >> sh) * geo.bpp).min(geo.stride[p]);
                    let x1 =
                        ((((k.bilgi.col_end_sb4 * 4) + sh) >> sh) * geo.bpp).min(geo.stride[p]);
                    *x = (x0, x1);
                }
                c
            })
            .collect();
        // Birim sınırları: `B(0) = [0, S − 8)`, `A(s) = [S·s − 8, S·s)`, `B(s) = [S·s, S·s + S − 8)`.
        let mut sinir = alloc::vec![0usize];
        for s in 1..sbh {
            sinir.push(s * sb_px - 8);
            sinir.push(s * sb_px);
        }
        sinir.push(geo.height);
        iskelet_yazar
            .map_or_else(|| pix.writer(), Some)
            .and_then(|w| w.parcali(ParcaGeo { sb_px, sbh }, kolonlar).ok())
            .and_then(|(pen, parca)| pen.birimlere_bol(sinir).ok().map(|b| (b, parca)))
    };
    let Some((birimler, parca)) = jetonlar else {
        if !iskeletli {
            dec.pic = Arc::try_unwrap(pix)
                .map_err(|_| Error::InvalidState("kare düzlemi paylaşımda kaldı"))?
                .into_pic();
        }
        return Err(Error::InvalidState(
            "görev grafiği: düzlem jetonları kurulamadı",
        ));
    };
    // Karo çözüm tamponları: ana `Dec`inki (tek karolu karelerde kurulmuştur) ve önceki karelerin
    // işçi tamponları; kare sonunda geri bırakılır.
    let mut scratchlar = core::mem::take(&mut work_bufs.gorev_scratch);
    scratchlar.extend(work_bufs.scratch.take());
    if !dec.scratch.emu_edge.is_empty() {
        scratchlar.push(core::mem::replace(&mut dec.scratch, Scratch::new_empty()));
    }
    let tmvs_baslangic: Vec<usize> = karolar.iter().map(|k| k.bilgi.row_start >> 1).collect();
    let graf = KareGrafigi {
        kare,
        geo,
        sb_px,
        parca,
        birimler,
        yedekler: (0..sbh).map(|_| OnceLock::new()).collect(),
        meta: (0..sbh).map(|_| Mutex::new(SatirMeta::default())).collect(),
        suzgecler,
        araclar: Mutex::new(ToolCounts::default()),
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
        upd: usize::from(hdr.tiling.update).min(n_karo.saturating_sub(1)),
        need_refmvs,
        need_segmap,
        sr_mul,
        havuz: pool.buf_pool(),
        hata_var: AtomicBool::new(false),
        hata_ilk: AtomicUsize::new(usize::MAX),
        hata: Mutex::new(None),
        scratchlar: Mutex::new(scratchlar),
        grain,
        grain_sonuc: Mutex::new(None),
        ic: &ic,
        sinirli: butce.has_limit(),
        satir_havuzu: !butce.has_limit() && pool.buf_pool().satir_havuzu_acik(d1),
        yaz_askida: AtomicUsize::new(0),
        yaz_tavan: yaz_tavani(n_isci, zincir),
        yaz_tepe: AtomicUsize::new(0),
        yatan_tepe: AtomicUsize::new(0),
        yatan: Mutex::new(Vec::new()),
        yatan_sayi: AtomicUsize::new(0),
        yatan_tavan: zincir * YATAN_SINIRI,
        kanca,
        tile_cdfs,
        tmvs_m: tmvs,
        tmvs_stride,
        karo_biten: AtomicUsize::new(0),
        on_is: Mutex::new(None),
        on_bitti: AtomicBool::new(false),
        tmvs_il: Mutex::new((tmvs_baslangic, 0)),
        tmvs_satirli: kanca.is_some() && m4e_tmvs_satir() && !tmvs.lock().is_empty(),
        karo_sonu_yapildi: AtomicBool::new(false),
        pix_yayin: iskeletli.then(|| Arc::clone(&pix)),
        satir_ok: (0..sbh).map(|_| AtomicBool::new(false)).collect(),
        yayin_sonraki: Mutex::new(0),
        d1,
        bekle_ref: if elastik && !keyframe {
            bitmemis_referanslar(hdr, kare_refs)
        } else {
            [None; 7]
        },
        askida: AtomicBool::new(false),
        hazir_tmvs: AtomicUsize::new(0),
        hazir_pix: AtomicUsize::new(0),
        acik_zincir: AtomicUsize::new(0),
        zincir_tavani: acik_zincir_sayisi(zincir, n_karo, n_cols, elastik),
    };
    // CDF'si kare başında bilinen kare (`refresh_context` kapalı: kare sonu CDF'si = girdi): bağımlı kare
    // hemen başlayabilir.
    if let Some(k) = graf.kanca
        && !hdr.refresh_context
    {
        k.cdf(&[]);
    }
    // Birincil referansın CDF'si kurulum bittikten sonra beklenir (kare sahibi iş parçacığında); hata
    // olursa karo görevleri başlamadan hata olarak kaydedilir ve grafik kendini boşaltır.
    if let Err(e) = graf.cdf_in.al() {
        graf.hata_kaydet(0, e);
    }
    let z = Arc::new(Zamanlayici::new(ilk, toplam));
    // Başka karelerin ilerlemesi: izleme kurulunca hazır olmayan karo satırları işçi bloklamaz.
    // İzleme bir referansta bile kurulamazsa bütün satırlar eskisi gibi bloklu bekler.
    if elastik && beklemesiz() {
        let d: Arc<dyn Dinleyen> = z.clone();
        let kuruldu = graf.refmvs_meta.tembel().is_none_or(|t| t.dinle(&d))
            && graf.bekle_ref.iter().flatten().all(|r| r.dinle(&d));
        graf.askida.store(kuruldu, Ordering::Release);
    }
    let isci_kos = |at: Option<&dyn Fn()>, yardimci: bool| {
        let mut isci = Isci {
            scratch: None,
            tools: ToolCounts::default(),
            cdef: None,
        };
        match (yardimci, at) {
            (true, Some(at)) => z.yardimci(&graf, &mut isci, at),
            (false, Some(at)) => z.isci_at(&graf, &mut isci, at),
            _ => z.isci(&graf, &mut isci),
        }
        graf.araclar.lock().merge_from(&isci.tools);
        graf.scratch_birak(&mut isci);
    };
    let panikledi = if elastik {
        // M4-E: elastik yardımcılar (kareler arası hat; iş parçacıkları kareler arası dinamik paylaşılır).
        z.yardimci_tavani_ayarla(n_isci - 1);
        // Kare sahibi döngüsü bitince, kapsam (scope) çıkışından ÖNCE kare sonu işleri ve yayın yapılır:
        // kuyrukta henüz başlamamış yardımcı görevler (iş parçacığı bulamadıkları için) kapsam çıkışını
        // bekletir; bağımlı karelerin bekleyenleri yayını görmeden o iş parçacıkları serbest kalmaz.
        let sahip = |at: &(dyn Fn() + Sync)| {
            isci_kos(Some(at), false);
            if !iskeletli {
                return;
            }
            let ok = z.bitti() && graf.hata.lock().is_none();
            if ok {
                pix.tamamla_yayinla();
            } else {
                pix.fail();
                if let Some(k) = graf.kanca {
                    k.hata();
                }
            }
        };
        let yard = |at: &(dyn Fn() + Sync)| isci_kos(Some(at), true);
        pool.elastik_kos(&sahip, &yard)
    } else {
        let guard = pool.acquire_scope_workers(n_isci - 1);
        let run = || isci_kos(None, false);
        let p = pool.scoped_run(guard.total_threads() - 1, &run);
        drop(guard);
        p
    };
    zaman::olay("g_yardimci_atma", z.yeniden_atilan() as u64, n_isci as u64);
    let KareGrafigi {
        karolar,
        sahip,
        hata,
        birimler,
        parca,
        araclar,
        scratchlar,
        grain_sonuc,
        yaz_tepe,
        yatan_tepe,
        karo_sonu_yapildi,
        on_is,
        yedekler,
        satir_havuzu,
        ..
    } = graf;
    // Güncelleme karosunun ayrıştırma ön geçişi durumu (`on_is`): ızgarası kare başına yeniden
    // ayrılmasın diye havuza döner.
    if let Some(isi) = on_is.into_inner()
        && !butce.has_limit()
    {
        pool.buf_pool().put_tile_mv_grid(isi.refmvs.grid);
    }
    if satir_havuzu {
        // Satır sınır yedeklerinin bayt tamponları sahip iş parçacığında toplu serbest kalmasın.
        for y in yedekler {
            if let Some(y) = y.into_inner() {
                if let Some(lr) = y.lr {
                    for v in lr.data {
                        pool.buf_pool().bayt_ver(v);
                    }
                }
                for v in y.cdef {
                    pool.buf_pool().bayt_ver(v);
                }
            }
        }
    }
    let Sahip { dec, suz } = sahip.into_inner();
    let (yaz_tepe, yatan_tepe) = (yaz_tepe.into_inner(), yatan_tepe.into_inner());
    let karo_sonu_yapildi = karo_sonu_yapildi.into_inner();
    let gercek = ic.tepe();
    M4D_U_TOPLAM.fetch_add(u as u64, Ordering::Relaxed);
    M4D_GERCEK_TOPLAM.fetch_add(gercek as u64, Ordering::Relaxed);
    if gercek > u {
        M4D_U_ASIM.fetch_add(1, Ordering::Relaxed);
    }
    if rezervasyon_izi() {
        std::eprintln!(
            "m4d_u kare={} {}x{} n_isci={n_isci} n_karo={n_karo} sbh={sbh} sinirli={} canli={} \
             kisma={n_isci_tam}->{n_isci} U={u} gercek={gercek} yaz_tepe={yaz_tepe} yatan_tepe={yatan_tepe} {rez:?}",
            dec.frame_no,
            dec.pic.width,
            dec.pic.height,
            butce.has_limit(),
            butce.canli(),
        );
    }
    // Karo çözüm tamponları kareler arası: biri ana `Dec`e (eski yolun `work_bufs.scratch`ı), kalanı
    // (en çok `n_threads`; bellek sınırı verilmişse hiçbiri: defter dışı bellek tutulmaz) işçi
    // havuzuna.
    let mut scratchlar = scratchlar.into_inner();
    if let Some(x) = scratchlar.pop() {
        dec.scratch = x;
    }
    scratchlar.truncate(if butce.has_limit() {
        0
    } else {
        pool.n_threads()
    });
    work_bufs.gorev_scratch = scratchlar;
    let pre = suz.yedek_al();
    // Düzlem geri: işçiler bitti, bütün pencereler bırakıldı; jetonlar düşünce düzlem tek sahiplidir.
    let yazar = birimler.bitir();
    drop(parca);
    if iskeletli {
        // Kesin düzlem iskelette; DONE kapsam çıkışından önce yayınlandı (sahip döngüsü).
        drop(yazar);
    } else {
        drop(yazar);
        dec.pic = Arc::try_unwrap(pix)
            .map_err(|_| Error::InvalidState("kare düzlemi paylaşımda kaldı"))?
            .into_pic();
    }
    dec.tools.merge_from(&araclar.into_inner());
    if let Some((_, e)) = hata.into_inner() {
        return Err(e);
    }
    if panikledi {
        return Err(Error::InvalidState("paralel işçi görevi panikledi"));
    }
    if !z.bitti() {
        return Err(Error::InvalidState("görev grafiği tamamlanmadı"));
    }
    // Tembel temporal MV penceresi yüklenemediyse (iptal / referans hatası) kare başarısızdır.
    if dec.refmvs.rp_basarisiz() {
        return Err(Error::Unsupported("referans çözülmedi: inter referans"));
    }
    if !karo_sonu_yapildi {
        kare_sonu(
            dec,
            hdr,
            &karolar,
            &mut tile_cdfs.lock(),
            &mut tmvs.lock(),
            tmvs_stride,
            (!butce.has_limit()).then(|| pool.buf_pool()),
            false,
            false,
        );
    }
    M4D_MT_KARE.fetch_add(1, Ordering::Relaxed);
    zaman::bekleme("g_kare", n_karo as u64, sbh as u64, t_kare);
    Ok(GorevSonuc {
        pre,
        grain: grain_sonuc.into_inner(),
    })
}

/// Karo durumlarından kare sonu verileri: segment haritası, temporal MV ızgarası, sayaçlar,
/// güncelleme karosunun CDF'si.
#[allow(clippy::too_many_arguments)]
fn kare_sonu(
    dec: &mut Dec<'_>,
    hdr: &FrameHeader,
    karolar: &[KaroYuvasi<'_>],
    tile_cdfs: &mut Vec<CdfContext>,
    tmvs: &mut [TemporalBlock],
    tmvs_stride: usize,
    havuz: Option<&DecodeBufPool>,
    cdf_erken: bool,
    tmvs_erken: bool,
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
        if !tmvs.is_empty() && !tmvs_erken {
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
            && !cdf_erken
            && let Some(kd) = isi.kd.as_ref()
        {
            tile_cdfs.push(kd.cdf().clone());
        }
        if let Some(h) = havuz {
            h.put_tile_mv_grid(isi.refmvs.grid);
        }
    }
}

#[cfg(test)]
mod d1_kural_testleri {
    use super::d1_kurali;

    const PX_8K: usize = 7680 * 4320;

    #[test]
    fn d1_yalniz_buyuk_az_karolu_agir_karede() {
        // sepe benzeri: 8K, tek karo, ağır (bayt x 96 >= px), 16 iş parçacığı.
        assert!(d1_kurali(400_000, PX_8K, 1, 16, 96));
        // Sınırlar: 2 x karo == n_threads açık, bir fazlası kapalı.
        assert!(d1_kurali(400_000, PX_8K, 4, 8, 96));
        assert!(!d1_kurali(400_000, PX_8K, 5, 8, 96));
        // test25 benzeri: 8K, 19 karo, 8 iş parçacığı -> kapalı.
        assert!(!d1_kurali(527_000, PX_8K, 19, 8, 96));
        // test10103 benzeri: 6144 x 384 (4K altı), tek karo -> kapalı.
        assert!(!d1_kurali(80_000, 6144 * 384, 1, 16, 96));
        // Piksel sınırı: tam 3840 x 2160 açık, bir satır eksiği kapalı.
        assert!(d1_kurali(1 << 20, 3840 * 2160, 1, 16, 96));
        assert!(!d1_kurali(1 << 20, 3840 * 2159, 1, 16, 96));
        // Hafif kare (bayt x 96 < px) -> kapalı.
        assert!(!d1_kurali(100_000, PX_8K, 1, 16, 96));
        // Bölen 0 (`AV1OXIDE_D1_ESIK=0`): her karede D1 (tanı / test zorlaması).
        assert!(d1_kurali(0, 64 * 64, 64, 1, 0));
    }
}
