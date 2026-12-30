//! İlerlemeli referans verisi (dav1d `Dav1dThreadPicture::progress` karşılığı).
//!
//! Çok iş parçacıklı çözümde bir kare, bitmeden önce **bağımlı karelere** yayınlanır:
//! kesinleşen (süzgeçler dâhil, LR sonrası) üst piksel satırları ve kaydedilmiş temporal
//! MV satırları okunabilir, alt satırlar henüz yazılmaktadır. Kare sonu CDF'si ve segment
//! haritası bir kez, bitince yayınlanır. Paylaşılan bellek yalnız bu modülde bulunur;
//! çözücünün geri kalanı güvenli kodla yazılmıştır (süzgeç tüketicisi gölge karelerde
//! çalışır ve kesinleşen satırları buraya **kopyalar**).
//!
//! ## Parçalar
//!
//! * [`RowGate`]: atomik satır sayacı + bloklayan bekleme (Release/Acquire).
//! * [`Late`]: bir kez yazılan değer hücresi (CDF, segmap); `Mutex`+`Condvar`, `unsafe` yok.
//! * [`PixShared`] / [`PixWriter`]: üç piksel düzlemi, luma satırı ilerlemesi.
//! * [`TmvsShared`] / [`TmvsWriter`]: 8×8 temporal MV ızgarası, 8×8 satır ilerlemesi.
//!
//! ## SAFETY sözleşmesi (modülün tüm `unsafe` blokları buna dayanır)
//!
//! 1. **Tek yazar.** [`PixWriter`] ve [`TmvsWriter`] benzersiz birer jetondur (`Clone`
//!    değil, yazma `&mut self` ister); bir veri için yalnız bir kez alınabilir. Jeton sahibi bir
//!    yayın çağrısında yazılacak bölgeyi **ayrık parçalara** bölüp farklı iş parçacıklarında
//!    yazdırabilir (`publish_rows_par`): parçalar tek `[a, b)` aralığının ardışık dilimleridir
//!    (örtüşme yok) ve çağrı, `kos` döndüğünde (tüm parçalar bitince) yayın yapar. Satır parçalı
//!    kipte ([`PixWriter::parcali`]) jeton ikiye bölünür: [`ParcaYazar`] (karo iş parçacıkları; her
//!    `(SB satırı, karo sütunu)` parçası **bir kez** talep edilir ve her karo sütununun bayt aralığı
//!    kurulumda ayrık doğrulanır) ve [`PencereYazar`] (tüketici; yalnız **tamamlanmış** SB
//!    satırlarında, yayınlanmamış bölgede, `&mut self` ile tek pencere). Süzgeç görevleri paralel
//!    koşacaksa [`PencereYazar`] [`BirimPencereleri`]ne dönüşür (`&mut self` yerine birim
//!    talepleri): düzlem satırları kurulumda ayrık, ardışık **birimlere** bölünür; bir pencere
//!    ardışık birimlerin birleşimidir ve yalnız (i) pencereye değen tüm SB satırları tamamken
//!    (artık parça yazılamaz) ve (ii) pencerenin bütün birimleri boştayken verilir (talep
//!    `swap(1, Acquire)`, bırakma `store(0, Release)`; ikinci talep `panic!`). Eşzamanlı
//!    pencereler bu yüzden ayrık bayt aralıklarıdır. Bu kipte satır yayını yoktur: tek pencereli
//!    jeton yalnız bütün pencereler bırakılınca ([`BirimPencereleri::bitir`] `self` tüketir) geri döner.
//! 2. **Yalnız yayınlanmamış bölgeye yazım.** Yazılan öğe aralığı daima
//!    `>= yayınlanan_satır * adım` ve `publish` yazımdan **sonra** (Release) gelir; ihlal
//!    çalışma zamanında `assert!` ile reddedilir.
//! 3. **Yazım ham işaretçiyle**, hiçbir `&mut`/`&` oluşturulmadan
//!    (`ptr::copy_nonoverlapping`); tahsis yalnız `Vec`'in kendi işaretçisinden
//!    türetilir ve `Vec`'ler yapının ömrü boyunca dokunulmadan tutulur; tek istisna `adopt`
//!    (çok karolu kareler): hiçbir satır yayınlanmamışken (okuyucu işaretçiyi hiç yüklemedi)
//!    tamamlanmış tahsis sıfır kopyayla benimsenir ve ardından `DONE` Release ile yayınlanır.
//! 4. **Okuyucu yalnız önek okur.** Okuyucu ilerleme sayacını Acquire yükler; döndürülen
//!    dilim `[0, yayınlanan_satır * adım)` önekidir (tamamlanınca tüm tampon). O bölgeye
//!    bir daha yazılmaz (madde 2).
//! 5. **Serbest bırakma** yalnız benzersiz sahiplikte (`into_*` `self` tüketir; `Drop`
//!    `Vec`'leri düşürür).
//!
//! `Send`/`Sync` otomatik gelir: ham işaretçiler `AtomicPtr` içindedir, `unsafe impl` yoktur.
//!
//! ## İlerleme protokolü
//!
//! Sayaç (`AtomicU32`): kesinleşen satır sayısı; [`DONE`] = tamamı yazıldı. Hata/iptal ayrı bir
//! bayraktır (`err`): yayınlanmış satırlar okunabilir kalır, bekleyenler uyandırılır ve `wait`
//! `Err` döner. Beklemeler `Mutex`+`Condvar` üzerindedir (dönmeli bekleme yok); hızlı yol iki
//! Acquire yüklemesidir.
//!
//! ## Model denetimi
//!
//! `RUSTFLAGS="--cfg loom" cargo test -p av1oxide --lib progress::loom_modeli` protokolü
//! (yazar yayınla, okuyucu bekle/oku, hata/iptal) tüm serileştirmelerde dener; `cfg(loom)`
//! altında `Mutex`/`Condvar`/atomikler `loom` karşılıklarına bağlanır.

#![allow(unsafe_code)]
// `std`siz (no_std/wasm) derlemede satır akışı yayını (SB satırı boru hattı) yoktur: yazar tarafı kullanılmaz.
#![cfg_attr(
    not(all(feature = "std", not(target_arch = "wasm32"))),
    allow(dead_code)
)]

use alloc::boxed::Box;
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::sync::atomic::AtomicPtr;

use crate::decode::intra::PicBuf;
use crate::decode::refmvs_tmvs::TemporalBlock;

// İptal bayrağı ve `yazar` çözücünün geri kalanıyla paylaşılan gerçek atomiklerdir
// (`loom` altında da); yalnız ilerleme sayacı ve kilit/koşul değişkeni `loom` ilkelleridir.
use core::sync::atomic::AtomicBool;

#[cfg(not(loom))]
use crate::sync::{Condvar, Mutex};
#[cfg(not(loom))]
use core::sync::atomic::{AtomicU32, Ordering};

#[cfg(loom)]
use loom::sync::atomic::{AtomicU32, Ordering};
#[cfg(loom)]
use loom_sarmal::{Condvar, Mutex};

/// `loom` karşılıklarını `crate::sync` API'siyle (`lock()`/`wait(guard)` doğrudan bekçi
/// döndürür) uyumlu sarar.
#[cfg(loom)]
mod loom_sarmal {
    pub(super) struct Mutex<T>(loom::sync::Mutex<T>);
    impl<T> Mutex<T> {
        pub(super) fn new(v: T) -> Self {
            Self(loom::sync::Mutex::new(v))
        }
        pub(super) fn lock(&self) -> loom::sync::MutexGuard<'_, T> {
            self.0.lock().unwrap()
        }
        #[allow(dead_code)]
        pub(super) fn into_inner(self) -> T {
            self.0.into_inner().unwrap()
        }
    }
    pub(super) struct Condvar(loom::sync::Condvar);
    impl Condvar {
        pub(super) fn new() -> Self {
            Self(loom::sync::Condvar::new())
        }
        pub(super) fn wait<'a, T>(
            &self,
            g: loom::sync::MutexGuard<'a, T>,
        ) -> loom::sync::MutexGuard<'a, T> {
            self.0.wait(g).unwrap()
        }
        pub(super) fn notify_all(&self) {
            self.0.notify_all();
        }
    }
}

/// Doğrulama kipi (`AV1OXIDE_M4_DOGRULA` ortam değişkeni, süreçte bir kez okunur): erken
/// yayınlanan satırlar kare bitince kesin sonuçla karşılaştırılır (tanılama; üretimde kapalı).
#[cfg(feature = "std")]
pub(crate) fn dogrulama_acik() -> bool {
    use std::sync::OnceLock;
    static ACIK: OnceLock<bool> = OnceLock::new();
    DOGRULA_ZORLA.load(Ordering::Relaxed)
        || *ACIK.get_or_init(|| std::env::var_os("AV1OXIDE_M4_DOGRULA").is_some())
}

/// Testler doğrulama kipini ortam değişkenine (güvenli olmayan `set_var`) başvurmadan açar.
#[cfg(feature = "std")]
static DOGRULA_ZORLA: AtomicBool = AtomicBool::new(false);

/// Doğrulama kipini açar (tanılama/test; süreç boyunca kalır).
#[cfg(feature = "std")]
pub(crate) fn dogrulama_zorla() {
    DOGRULA_ZORLA.store(true, Ordering::Relaxed);
}

/// Erken yayın (ilerlemeli iskelet) etkin mi? Varsayılan açık; `AV1OXIDE_M4_ERKEN=0` kapatır
/// (A/B ölçümü ve tanılama için; süreçte bir kez okunur).
#[cfg(feature = "std")]
pub(crate) fn erken_acik() -> bool {
    use std::sync::OnceLock;
    static ACIK: OnceLock<bool> = OnceLock::new();
    *ACIK.get_or_init(|| std::env::var("AV1OXIDE_M4_ERKEN").map_or(true, |v| v != "0"))
}

/// `std` dışında (ya da `loom`) erken yayın yoktur.
#[cfg(not(feature = "std"))]
pub(crate) fn erken_acik() -> bool {
    false
}

/// `std` dışında (ya da `loom`) doğrulama kipi yoktur.
#[cfg(not(feature = "std"))]
pub(crate) fn dogrulama_acik() -> bool {
    false
}

/// Veri tamamen yazıldı.
pub(crate) const DONE: u32 = u32::MAX;

/// Bekleme sonucu: üretici başarısız oldu ya da çağıran iptal etti.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Iptal;

/// Satır ilerleme kapısı: atomik sayaç + hata bayrağı + bloklayan bekleme.
///
/// Hata (`fail`) sayacı **ezmez**: o ana dek yayınlanmış satırlar bellekte geçerli kalır ve
/// okunabilir (okuyucu hatayı bir sonraki beklemede görür). Böylece bir referans yarıda bozulduğunda
/// bağımlı kare, daha önce yayınlanmış satırları okurken boş dilim görüp panik etmez; hata her
/// zaman `wait` üzerinden ve deterministik biçimde `Err` olarak gelir.
pub(crate) struct RowGate {
    rows: AtomicU32,
    err: AtomicBool,
    /// Kapının tek yazarı alındı mı ([`Self::yazar_al`])? Kapıyı taşıyan yapının bayrağıdır; burada
    /// durması yapıyı büyütmez (bkz. `paylasilan_yapilar_boy_sinifini_asmaz`).
    yazar: AtomicBool,
    /// Bloklamadan izleyenler ([`Self::dinle`]); kapı kapanınca (`DONE` ya da hata) boşalır.
    m: Mutex<Option<Box<Izleyenler>>>,
    cv: Condvar,
}

/// Kapı izleyicileri. Kapıda tek işaretçi tutulur: kapılar kare başına ayrılan küçük yapılardadır,
/// listenin kendisi yalnız kareler arası hatta ayrılır. Tek öğeli dizi, kutunun yerini denenebilir
/// ayırmak içindir ([`izleyen_kutusu`]).
type Izleyenler = [Vec<Arc<dyn Dinleyen>>; 1];

/// Boş izleyici listesi; yer ayrılamazsa `None` (`Box::new` süreci sonlandırırdı).
fn izleyen_kutusu() -> Option<Box<Izleyenler>> {
    let mut v = Vec::new();
    v.try_reserve_exact(1).ok()?;
    v.push(Vec::new());
    v.into_boxed_slice().try_into().ok()
}

/// Bir kapının ilerlemesini bloklamadan izleyen (kareler arası görev zamanlayıcısı).
pub(crate) trait Dinleyen: Send + Sync {
    /// Kapı ilerledi, bitti, bozuldu ya da iptal edildi. Kapı kilidi altında çağrılır: bloklamamalı
    /// ve kapıya geri dönmemelidir.
    fn ilerledi(&self);
}

impl RowGate {
    pub(crate) fn new(rows: u32) -> Self {
        Self {
            rows: AtomicU32::new(rows),
            err: AtomicBool::new(false),
            yazar: AtomicBool::new(false),
            m: Mutex::new(None),
            cv: Condvar::new(),
        }
    }

    /// `d`yi kapının sonraki her ilerlemesinden haberdar eder; kapı kapanmışsa kaydetmez. `false`: yer
    /// ayrılamadı (çağıran bloklu beklemelidir). Kayıttan **sonra** [`Self::load`] eden, kayıttan
    /// önceki bütün yayınları görür: yayın, sayacı kilitten önce ilerletir ve aynı kilitte bildirir.
    pub(crate) fn dinle(&self, d: &Arc<dyn Dinleyen>) -> bool {
        let mut g = self.m.lock();
        if self.bitti_ya_da_hata() {
            return true;
        }
        if g.is_none() {
            *g = izleyen_kutusu();
        }
        let Some([l]) = g.as_deref_mut() else {
            return false;
        };
        if l.try_reserve(1).is_err() {
            return false;
        }
        l.push(Arc::clone(d));
        true
    }

    /// Kapının yazarını alır; daha önce alınmışsa `false`.
    fn yazar_al(&self) -> bool {
        !self.yazar.swap(true, Ordering::AcqRel)
    }

    /// `need` satırı beklemeden okunabilir mi, ya da bekleme hemen hatayla mı döner? (Bloklamaz.)
    #[inline]
    pub(crate) fn beklemez(&self, need: u32) -> bool {
        self.load() >= need || self.err.load(Ordering::Acquire)
    }

    /// Kare tamamlandı (`DONE`) ya da hata/iptal ile bozuldu mu? (Bloklamaz.)
    #[inline]
    pub(crate) fn bitti_ya_da_hata(&self) -> bool {
        self.rows.load(Ordering::Acquire) == DONE || self.err.load(Ordering::Acquire)
    }

    /// Şu anki ilerleme (Acquire): yayınlanan satır sayısı ya da [`DONE`].
    #[inline]
    pub(crate) fn load(&self) -> u32 {
        self.rows.load(Ordering::Acquire)
    }

    /// İlerlemeyi ilerletir (yalnız ileri; `DONE` sonrası değişmez) ve bekleyenleri uyandırır.
    pub(crate) fn publish(&self, rows: u32) {
        // Release: bu satırlara dair tüm yazımlar, Acquire ile `rows`'u gören okuyucuya görünür.
        let mut cur = self.rows.load(Ordering::Relaxed);
        loop {
            if cur == DONE || (rows != DONE && rows <= cur) {
                break;
            }
            match self
                .rows
                .compare_exchange_weak(cur, rows, Ordering::Release, Ordering::Relaxed)
            {
                Ok(_) => break,
                Err(c) => cur = c,
            }
        }
        self.uyandir();
    }

    /// Başarısız olarak işaretler (bekleyenleri uyandırır). `DONE` sonrası etkisizdir.
    pub(crate) fn fail(&self) {
        if self.rows.load(Ordering::Acquire) != DONE {
            self.err.store(true, Ordering::Release);
        }
        self.uyandir();
    }

    /// Bekleyenleri uyandırır (kilit altında bildirim: bekleyen kilit altında sayaç, hata ve iptali
    /// yeniden okuduğundan uyandırma kaybolmaz). İptal bayrağı kurulduktan sonra da çağrılır.
    pub(crate) fn uyandir(&self) {
        let mut g = self.m.lock();
        self.cv.notify_all();
        if let Some([l]) = g.as_deref() {
            for d in l {
                d.ilerledi();
            }
            if self.bitti_ya_da_hata() {
                *g = None;
            }
        }
    }

    /// İlerleme `>= need` (ya da `DONE`) olana dek bekler. Hata ya da iptal: `Err`.
    pub(crate) fn wait(&self, need: u32, cancelled: &AtomicBool) -> Result<(), Iptal> {
        let r = self.rows.load(Ordering::Acquire);
        if self.err.load(Ordering::Acquire) {
            return Err(Iptal);
        }
        if r >= need {
            return Ok(());
        }
        let mut g = self.m.lock();
        loop {
            if self.err.load(Ordering::Acquire) || cancelled.load(Ordering::Acquire) {
                return Err(Iptal);
            }
            if self.rows.load(Ordering::Acquire) >= need {
                return Ok(());
            }
            g = self.cv.wait(g);
        }
    }
}

enum LateSt<T> {
    Empty,
    Set(Arc<T>),
    Failed,
}

/// Bir kez yazılan değer hücresi (kare sonu CDF'si, segment haritası). `unsafe` yoktur.
pub(crate) struct Late<T> {
    st: Mutex<LateSt<T>>,
    cv: Condvar,
}

impl<T> Late<T> {
    /// Henüz yazılmamış hücre.
    pub(crate) fn empty() -> Self {
        Self {
            st: Mutex::new(LateSt::Empty),
            cv: Condvar::new(),
        }
    }

    /// Değeri yazılmış hücre (tamamlanmış kare).
    pub(crate) fn set_new(v: T) -> Self {
        Self {
            st: Mutex::new(LateSt::Set(Arc::new(v))),
            cv: Condvar::new(),
        }
    }

    /// [`Self::set_new`], değer önceden `Arc`'a konmuş (büyük değerin `Arc::new`e ikinci kez
    /// taşınması yok; kare sonu CDF'si).
    pub(crate) fn set_new_arc(v: Arc<T>) -> Self {
        Self {
            st: Mutex::new(LateSt::Set(v)),
            cv: Condvar::new(),
        }
    }

    /// Değeri yazar ve bekleyenleri uyandırır (ikinci yazım ve `fail` sonrası yazım etkisizdir).
    pub(crate) fn set(&self, v: T) {
        let mut g = self.st.lock();
        if matches!(*g, LateSt::Empty) {
            *g = LateSt::Set(Arc::new(v));
            self.cv.notify_all();
        }
    }

    /// Yazılmamışsa başarısız işaretler ve bekleyenleri uyandırır.
    pub(crate) fn fail(&self) {
        let mut g = self.st.lock();
        if matches!(*g, LateSt::Empty) {
            *g = LateSt::Failed;
            self.cv.notify_all();
        }
    }

    /// Bekleyenleri uyandırır (iptal bayrağı kurulduktan sonra).
    #[cfg(any(test, loom))]
    pub(crate) fn uyandir(&self) {
        let _g = self.st.lock();
        self.cv.notify_all();
    }

    /// Değer yazılana dek bekler; `fail` ya da iptal: `Err`.
    pub(crate) fn get(&self, cancelled: &AtomicBool) -> Result<Arc<T>, Iptal> {
        let mut g = self.st.lock();
        loop {
            match &*g {
                LateSt::Set(v) => return Ok(Arc::clone(v)),
                LateSt::Failed => return Err(Iptal),
                LateSt::Empty => {
                    if cancelled.load(Ordering::Acquire) {
                        return Err(Iptal);
                    }
                    g = self.cv.wait(g);
                }
            }
        }
    }

    /// Bloklamadan: değer yazılmışsa.
    #[cfg(test)]
    pub(crate) fn peek(&self) -> Option<Arc<T>> {
        match &*self.st.lock() {
            LateSt::Set(v) => Some(Arc::clone(v)),
            _ => None,
        }
    }

    /// Değer yazıldı mı?
    pub(crate) fn is_set(&self) -> bool {
        matches!(*self.st.lock(), LateSt::Set(_))
    }

    /// Hücreyi tüketip yazılmış değerin `Arc`'ını verir (paylaşım sayısı değişmez; geri dönüşüm).
    pub(crate) fn into_arc(self) -> Option<Arc<T>> {
        match self.st.into_inner() {
            LateSt::Set(a) => Some(a),
            _ => None,
        }
    }

    /// Hücreyi tüketip benzersiz sahiplikte değeri verir (geri dönüşüm).
    pub(crate) fn into_inner(self) -> Option<T> {
        match self.st.into_inner() {
            LateSt::Set(a) => Arc::try_unwrap(a).ok(),
            _ => None,
        }
    }
}

/// Tek tahsisli ilerlemeli arabellek: ham işaretçiyle yazma ve önek dilimi. Sözleşme:
/// modül başındaki SAFETY maddeleri; ilerleme sayacını sarmalayan türler uygular.
struct ProgBuf<T: Copy> {
    len: usize,
    base: AtomicPtr<T>,
    /// Tahsisin sahibi; işaretçi buradan türer. Yalnız hiçbir satır yayınlanmamışken
    /// (`adopt`) başka bir tahsisle değiştirilebilir, aksi hâlde yapı ömrü boyunca dokunulmaz.
    keep: Mutex<Vec<T>>,
}

impl<T: Copy> ProgBuf<T> {
    fn new(mut v: Vec<T>) -> Self {
        Self {
            len: v.len(),
            base: AtomicPtr::new(v.as_mut_ptr()),
            keep: Mutex::new(v),
        }
    }

    /// Tahsissiz ertelenmiş arabellek: yalnız `len` bilinir; veri `adopt` ile gelir. Yayın
    /// kapısı `DONE` olmadan okunamaz (önek her zaman boştur), yazım yapılamaz.
    fn new_deferred(len: usize) -> Self {
        Self {
            len,
            base: AtomicPtr::new(core::ptr::null_mut()),
            keep: Mutex::new(Vec::new()),
        }
    }

    fn into_vec(self) -> Vec<T> {
        self.keep.into_inner()
    }

    /// Tahsisi dışarı alır (yerinde boş vektör bırakır). Yalnız yapı düşerken ya da benzersiz
    /// sahiplikte çağrılır; sonrasında tamponun hiçbir okuması/yazması yapılmaz.
    fn tahsisi_al(&self) -> Vec<T> {
        core::mem::take(&mut *self.keep.lock())
    }

    /// Tamamlanmış `v` tahsisini benimser (sıfır kopya); önceki tahsis `v`'ye geri verilir.
    /// Çağıran, hiçbir satırın yayınlanmadığını (okuyucunun işaretçiyi hiç yüklemediğini) ve
    /// ardından `Release` ile `DONE` yayınlayacağını garanti eder; uzunluklar eşit olmalıdır.
    fn adopt(&self, v: &mut Vec<T>) {
        assert_eq!(
            v.len(),
            self.len,
            "ilerlemeli arabellek: benimsenen uzunluk farklı"
        );
        if self.len == 0 {
            return;
        }
        let mut k = self.keep.lock();
        core::mem::swap(&mut *k, v);
        self.base.store(k.as_mut_ptr(), Ordering::Relaxed);
    }

    /// `[at, at + src.len())` öğelerini kopyalar. Çağıran, bölgenin yayınlanmamış ve kendisinin
    /// tek yazar olduğunu garanti eder (yazar jetonu + sayaç denetimi).
    fn write(&self, at: usize, src: &[T]) {
        assert!(
            at.checked_add(src.len()).is_some_and(|e| e <= self.len),
            "ilerlemeli arabellek: yazma sınırı aşıldı"
        );
        if src.is_empty() {
            return;
        }
        let dst = self.base.load(Ordering::Relaxed);
        // SAFETY: (1) ISA koşulu yoktur (taşınabilir öğe kopyası; hedef yayınlanmış önekin ötesindedir, okuyucu oraya erişmez).
        // (2) sınır: `dst`, `len` öğelik tahsisin başıdır; `at + src.len() <= len` yukarıda `assert!` ile denetlenir ve `src` ayrı bir tahsistir (örtüşme yok).
        // (3) hizalama/takma ad: `dst` `Vec<T>`'nin kendi işaretçisidir (hizalı); yazım ya tek yazar jetonundandır (`&mut self`) ya da `ParcaYazar`dan gelir (parça başına tek talep + ayrık karo sütunu aralıkları, eşzamanlı yazımlar ayrık baytlara düşer) ve ham işaretçi kullanıldığından `&mut` oluşmaz.
        unsafe {
            core::ptr::copy_nonoverlapping(src.as_ptr(), dst.add(at), src.len());
        }
    }

    /// `[a, b)` öğelerinin **ayrıcalıklı** (`&mut`) penceresi. Çağıran: (i) aralığın yayınlanmamış
    /// (hiçbir okuyucu diliminin içinde olmayan) bölgede kaldığını, (ii) aralığa yazan tüm parça
    /// yazımlarının bittiğini (Acquire ile görüldü) ve artık yazım talep edilemeyeceğini, (iii) dönen
    /// pencere yaşadıkça aynı aralıktan başka dilim/yazım olmadığını (`&mut` kaynağı) garanti eder
    /// (`&mut PencereYazar` ya da [`BirimPencereleri`] birim talebi).
    #[allow(clippy::mut_from_ref)]
    fn window_mut(&self, a: usize, b: usize) -> &mut [T] {
        assert!(
            a <= b && b <= self.len,
            "ilerlemeli arabellek: pencere sınırı aşıldı"
        );
        if a == b {
            return &mut [];
        }
        let ptr = self.base.load(Ordering::Relaxed);
        assert!(!ptr.is_null(), "ilerlemeli arabellek: tahsissiz pencere");
        // SAFETY: (1) ISA koşulu yoktur (taşınabilir dilim oluşturma; `ptr`, `keep` tahsisinin başıdır ve `self` yaşadıkça geçerlidir).
        // (2) sınır: `a <= b <= len` yukarıda `assert!` ile denetlenir ve `ptr` boş değildir; çağıran aralığın yayınlanmamış, tüm parça yazımlarının bittiği (Acquire) ve artık yazılamayan bölge olduğunu garanti eder.
        // (3) hizalama/takma ad: `ptr` `Vec<T>`'nin kendi işaretçisidir (hizalı; `u8`); dönen `&mut` yalnız çağıranın tek yazar jetonundan (`&mut PencereYazar`) ya da `BirimPencereleri`nin birim talebinden (ayrık birimler, birim başına tek tutucu) türer, aynı aralık için başka dilim ya da yazım yoktur.
        unsafe { core::slice::from_raw_parts_mut(ptr.add(a), b - a) }
    }

    /// İlk `n` öğelik önek (çağıran, `n`'in Acquire ile görülen yayınlanmış sınır olduğunu garanti eder).
    fn prefix(&self, n: usize) -> &[T] {
        let n = n.min(self.len);
        if n == 0 {
            return &[];
        }
        let ptr = self.base.load(Ordering::Relaxed);
        // SAFETY: (1) ISA koşulu yoktur (taşınabilir dilim oluşturma; `ptr`, `keep` tahsisinin başıdır ve `self` yaşadıkça geçerlidir).
        // (2) sınır: `n <= len` yukarıda kırpılır ve `n`, Acquire ile görülen yayınlanmış önektir; o bölgeye yazım tamamlanmıştır.
        // (3) hizalama/takma ad: `ptr` `Vec<T>`'nin kendi işaretçisidir (hizalı); bu önek için hiçbir `&mut` yoktur ve bir daha yazılmaz (yazar yalnız ham işaretçiyle yayınlanmamış bölgeye yazar).
        unsafe { core::slice::from_raw_parts(ptr, n) }
    }
}

/// Paralel yayın yürütücüsü: `kos(n, f)` `f(0..n)`'i (eşzamanlı) tam bir kez çağırıp hepsi bitince döner.
pub(crate) type ParalelKos<'a> = dyn Fn(usize, &(dyn Fn(usize) + Sync)) + 'a;

/// Paylaşılan kare düzlemleri (ilerlemeli).
pub(crate) struct PixShared {
    pub(crate) width: usize,
    pub(crate) height: usize,
    pub(crate) cw: usize,
    pub(crate) ch: usize,
    pub(crate) stride: [usize; 3],
    pub(crate) bpp: usize,
    pub(crate) has_chroma: bool,
    pub(crate) ss_hor: u8,
    pub(crate) ss_ver: u8,
    alloc_w: usize,
    alloc_h: usize,
    planes: [ProgBuf<u8>; 3],
    gate: RowGate,
    /// Satır satır değil, yalnız tamamlanınca (`publish_adopt`) yayınlanan çok karolu kare.
    yalniz_done: bool,
    /// Son sahip bırakınca düzlem tamponlarının döneceği kareler arası havuz (M4-F2).
    havuz: Mutex<alloc::sync::Weak<crate::decode::intra::DecodeBufPool>>,
}

impl Drop for PixShared {
    /// Son sahip (referans yuvası, uçuş görevi, çıktı karesi; hangisi son bırakırsa) düzlemleri
    /// havuza iade eder: kare başına büyük tahsis/serbest bırakma (mmap/munmap + sayfa hatası) kalkar.
    fn drop(&mut self) {
        let Some(havuz) = self.havuz.lock().upgrade() else {
            return;
        };
        for p in &self.planes {
            havuz.put_u8_vec(p.tahsisi_al(), false);
        }
    }
}

impl PixShared {
    /// `pic`'i paylaşılan düzlemlere taşır. `done` ise kare tamamlanmış sayılır.
    pub(crate) fn new(pic: PicBuf, done: bool) -> Self {
        Self::from_parts(pic, done, None)
    }

    /// Tahsissiz (ertelenmiş) düzlemler: `pic`'in verisi yok sayılır, `lens` düzlem uzunluklarıdır.
    /// Düzlemler yalnız `publish_adopt` ile (eşit uzunlukta) gelir; satır yayını kullanılamaz.
    pub(crate) fn new_deferred(pic: PicBuf, lens: [usize; 3]) -> Self {
        Self::from_parts(pic, false, Some(lens))
    }

    fn from_parts(pic: PicBuf, done: bool, deferred: Option<[usize; 3]>) -> Self {
        let PicBuf {
            data: [y, u, v],
            stride,
            alloc_w,
            alloc_h,
            width,
            height,
            cw,
            ch,
            bpp,
            has_chroma,
            ss_hor,
            ss_ver,
            ..
        } = pic;
        Self {
            width,
            height,
            cw,
            ch,
            stride,
            bpp,
            has_chroma,
            // Alt örnekleme kaydırması (0 ya da 1).
            ss_hor: ss_hor as u8,
            ss_ver: ss_ver as u8,
            alloc_w,
            alloc_h,
            planes: match deferred {
                None => [ProgBuf::new(y), ProgBuf::new(u), ProgBuf::new(v)],
                Some(l) => [
                    ProgBuf::new_deferred(l[0]),
                    ProgBuf::new_deferred(l[1]),
                    ProgBuf::new_deferred(l[2]),
                ],
            },
            gate: RowGate::new(if done { DONE } else { 0 }),
            yalniz_done: false,
            havuz: Mutex::new(alloc::sync::Weak::new()),
        }
    }

    /// Düzlemlerin son sahip bırakınca döneceği havuzu bağlar (bütçe sınırı yokken çağrılır).
    pub(crate) fn havuz_bagla(
        &self,
        havuz: alloc::sync::Weak<crate::decode::intra::DecodeBufPool>,
    ) {
        *self.havuz.lock() = havuz;
    }

    /// Düzlemlerin yalnız kare tamamlanınca yayınlanacağını işaretler (çok karolu kareler).
    pub(crate) fn yalniz_done_isaretle(mut self) -> Self {
        self.yalniz_done = true;
        self
    }

    /// Düzlemler yalnız kare tamamlanınca mı yayınlanır? Bu durumda okuyucu satır beklemekle
    /// havuz işçisini tutmamalı; bağımlı kare karo görevlerini başlatmadan tamamlanmayı bekler.
    pub(crate) fn yalniz_done(&self) -> bool {
        self.yalniz_done
    }

    /// Kare tamamlandı ya da hata aldı mı? (Bloklamaz.)
    pub(crate) fn bitti_ya_da_hata(&self) -> bool {
        self.gate.bitti_ya_da_hata()
    }

    /// Düzlemleri geri çevirir (yalnız benzersiz sahiplikte; geri dönüşüm).
    pub(crate) fn into_pic(self) -> PicBuf {
        let [y, u, v] = &self.planes;
        PicBuf {
            data: [y.tahsisi_al(), u.tahsisi_al(), v.tahsisi_al()],
            stride: self.stride,
            x_base: [0; 3],
            y_base: [0; 3],
            alloc_w: self.alloc_w,
            alloc_h: self.alloc_h,
            width: self.width,
            height: self.height,
            cw: self.cw,
            ch: self.ch,
            bpp: self.bpp,
            has_chroma: self.has_chroma,
            ss_hor: usize::from(self.ss_hor),
            ss_ver: usize::from(self.ss_ver),
        }
    }

    /// Bütçe defteri için düzlem baytları.
    pub(crate) fn bayt(&self) -> usize {
        self.planes.iter().map(|p| p.len).sum()
    }

    /// Kare tamamlandı mı?
    #[inline]
    pub(crate) fn is_done(&self) -> bool {
        self.gate.load() == DONE
    }

    /// Düzlem `p`de `need_rows` (düzlem satırı, **dışlayıcı sınır**) okunabilsin diye bekler.
    /// Sınır görünür yüksekliği aşıyorsa tüm kareyi (`DONE`) bekler.
    pub(crate) fn wait_plane_rows(
        &self,
        p: usize,
        need_rows: usize,
        cancelled: &AtomicBool,
    ) -> Result<(), Iptal> {
        let ss = if p == 0 { 0 } else { self.ss_ver };
        let ph = if p == 0 { self.height } else { self.ch };
        let need = if need_rows >= ph {
            DONE
        } else {
            // Luma satırı `R` yayınlandıysa kroma satırı `R >> ss` kesindir; `need_rows` için
            // gereken luma sınırı `need_rows << ss`.
            u32::try_from(need_rows << ss).unwrap_or(DONE)
        };
        self.gate.wait(need, cancelled)
    }

    /// Luma satırları `[0, satir)` beklemeden okunabilir mi (yüksekliği aşan sınır: kare bitti mi)?
    #[inline]
    pub(crate) fn satir_beklemez(&self, satir: usize) -> bool {
        self.gate.beklemez(if satir >= self.height {
            DONE
        } else {
            u32::try_from(satir).unwrap_or(DONE)
        })
    }

    /// Satır ilerlemesini izler ([`RowGate::dinle`]).
    pub(crate) fn dinle(&self, d: &Arc<dyn Dinleyen>) -> bool {
        self.gate.dinle(d)
    }

    /// Düzlem `p`nin şu anda **okunabilir ön eki** (bkz. SAFETY madde 4). Önek boşsa `&[]`.
    pub(crate) fn plane(&self, p: usize) -> &[u8] {
        self.plane_snapshot(p).0
    }

    /// Önek dilimi ve aynı Acquire yüklemesinden türeyen **kesinleşen düzlem satırı**
    /// (tamamlanmışsa `i32::MAX`): dilim ile sayaç birbiriyle tutarlıdır.
    pub(crate) fn plane_snapshot(&self, p: usize) -> (&[u8], i32) {
        let r = self.gate.load();
        let ss = if p == 0 { 0 } else { self.ss_ver };
        let (n, avail) = if r == DONE {
            (self.planes[p].len, i32::MAX)
        } else {
            let rows = (r as usize) >> ss;
            (rows.saturating_mul(self.stride[p]), rows as i32)
        };
        (self.planes[p].prefix(n), avail)
    }

    /// Tamamlanmış karenin düzlemi; tamamlanmadıysa `&[]` (çıktı/FG yolları için).
    pub(crate) fn plane_done(&self, p: usize) -> &[u8] {
        if self.is_done() { self.plane(p) } else { &[] }
    }

    /// Luma satırları `[0, rows)` kesinleşti (kesinleşmiş satırlara artık yazan yok): ilerlemeyi yayınlar.
    pub(crate) fn satir_yayinla(&self, rows: u32) {
        self.gate.publish(rows);
    }

    /// Kareyi tamamlandı (`DONE`) yayınlar: bütün yazımlar bitmiş ve bütün pencereler bırakılmış olmalı
    /// (görev grafiği: bütün görevler tamam).
    pub(crate) fn tamamla_yayinla(&self) {
        self.gate.publish(DONE);
    }

    /// Başarısız olarak işaretler (bağımlı kareleri uyandırır).
    pub(crate) fn fail(&self) {
        self.gate.fail();
    }

    /// Bekleyenleri uyandırır (iptal bayrağı kurulduktan sonra).
    #[cfg(any(test, loom))]
    pub(crate) fn uyandir(&self) {
        self.gate.uyandir();
    }

    /// Benzersiz yazar jetonu (kare başına bir kez).
    pub(crate) fn writer(self: &Arc<Self>) -> Option<PixWriter> {
        if !self.gate.yazar_al() {
            return None;
        }
        Some(PixWriter {
            pix: Arc::clone(self),
            next: 0,
        })
    }
}

/// Benzersiz yazar jetonu: kesinleşen satırları kopyalar ve yayınlar.
pub(crate) struct PixWriter {
    pix: Arc<PixShared>,
    /// Şimdiye kadar yayınlanan luma satırı.
    next: u32,
}

impl PixWriter {
    /// Yayınlanan luma satırı sayısı.
    pub(crate) fn published(&self) -> u32 {
        self.next
    }

    /// Kaynak düzlemlerden (`src`, aynı adımlı gölge kare) luma satırları `[next, rows)`
    /// (ve kroma karşılıkları) kopyalar, ardından `rows`'u yayınlar. `rows == height` ise
    /// kuyruk dolgusu dâhil kalan tüm bayt kopyalanır ve kare `DONE` olur.
    pub(crate) fn publish_rows(&mut self, src: [&[u8]; 3], rows: u32) {
        let pix = &*self.pix;
        let last = rows as usize >= pix.height;
        let rows = if last { pix.height as u32 } else { rows };
        assert!(rows >= self.next, "ilerleme geri alınamaz");
        let n_planes = if pix.has_chroma { 3 } else { 1 };
        for (p, s) in src.iter().enumerate().take(n_planes) {
            let ss = if p == 0 { 0 } else { pix.ss_ver };
            let a = ((self.next as usize) >> ss) * pix.stride[p];
            let b = if last {
                pix.planes[p].len
            } else {
                (((rows as usize) >> ss) * pix.stride[p]).min(pix.planes[p].len)
            };
            let a = a.min(b);
            if a == b {
                continue;
            }
            assert!(s.len() >= b, "kaynak düzlem kısa");
            pix.planes[p].write(a, &s[a..b]);
        }
        self.next = rows;
        pix.gate.publish(if last { DONE } else { rows });
    }

    /// [`Self::publish_rows`]'un paralel biçimi: kopyalanacak bayt aralıkları `chunk` baytlık ayrık
    /// parçalara bölünür ve parçalar `kos` ile (çağıranın seçtiği iş parçacıklarında) yazılır; `kos(n, f)`
    /// `f(0..n)`'in her indeksini tam bir kez, herhangi bir sırada ve eşzamanlı çağırıp hepsi bitince
    /// dönmelidir. Parçalar ayrık aralıklardır ve hepsi yayınlanmamış bölgededir (tek yazar jetonu
    /// bu çağrıyla parçaları dağıtır), yayın `kos` döndükten sonra yapılır.
    pub(crate) fn publish_rows_par(
        &mut self,
        src: [&[u8]; 3],
        rows: u32,
        chunk: usize,
        kos: &ParalelKos<'_>,
    ) {
        let pix = &*self.pix;
        let last = rows as usize >= pix.height;
        let rows = if last { pix.height as u32 } else { rows };
        assert!(rows >= self.next, "ilerleme geri alınamaz");
        let n_planes = if pix.has_chroma { 3 } else { 1 };
        let chunk = chunk.max(1);
        let mut jobs: Vec<(usize, usize, usize)> = Vec::new();
        for (p, s) in src.iter().enumerate().take(n_planes) {
            let ss = if p == 0 { 0 } else { pix.ss_ver };
            let a = ((self.next as usize) >> ss) * pix.stride[p];
            let b = if last {
                pix.planes[p].len
            } else {
                (((rows as usize) >> ss) * pix.stride[p]).min(pix.planes[p].len)
            };
            let a = a.min(b);
            if a == b {
                continue;
            }
            assert!(s.len() >= b, "kaynak düzlem kısa");
            let mut at = a;
            while at < b {
                let e = (at + chunk).min(b);
                jobs.push((p, at, e));
                at = e;
            }
        }
        if jobs.len() <= 1 {
            for &(p, at, e) in &jobs {
                pix.planes[p].write(at, &src[p][at..e]);
            }
        } else {
            let jobs_ref = &jobs;
            kos(jobs.len(), &|i| {
                let (p, at, e) = jobs_ref[i];
                pix.planes[p].write(at, &src[p][at..e]);
            });
        }
        self.next = rows;
        pix.gate.publish(if last { DONE } else { rows });
    }

    /// Hiçbir satır yayınlanmamışken **tamamlanmış** çalışma düzlemlerini sıfır kopyayla benimser
    /// ve kareyi `DONE` yayınlar (çok karolu kareler: süzgeçler biter bitmez; kopya yok). Eski
    /// (yayınlanmamış) tahsisler `data`'ya geri döner. Düzlem uzunlukları eşit olmalıdır.
    pub(crate) fn publish_adopt(&mut self, data: &mut [Vec<u8>; 3]) {
        let pix = &*self.pix;
        assert_eq!(self.next, 0, "benimseme yalnız hiç satır yayınlanmamışken");
        let n_planes = if pix.has_chroma { 3 } else { 1 };
        for (p, d) in data.iter_mut().enumerate().take(n_planes) {
            pix.planes[p].adopt(d);
        }
        self.next = pix.height as u32;
        pix.gate.publish(DONE);
    }

    /// Doğrulama (tanılama): şu ana dek **yayınlanmış** önek, `src`'nin aynı önekiyle bayt
    /// bayt aynı mı? Kesinleşme hesabının (süzgeç gecikmesi) erken yayınladığı satırı yakalar.
    pub(crate) fn onek_ayni_mi(&self, src: [&[u8]; 3]) -> bool {
        let pix = &*self.pix;
        let n_planes = if pix.has_chroma { 3 } else { 1 };
        (0..n_planes).all(|p| {
            let ss = if p == 0 { 0 } else { pix.ss_ver };
            let n = ((self.next as usize) >> ss) * pix.stride[p];
            let n = n.min(pix.planes[p].len).min(src[p].len());
            pix.planes[p].prefix(n) == &src[p][..n]
        })
    }
}

impl Drop for PixWriter {
    fn drop(&mut self) {
        // Yazar kare bitmeden düşerse (hata/panik) bağımlıları serbest bırak.
        if self.pix.gate.load() != DONE {
            self.pix.gate.fail();
        }
    }
}

/// Satır parçalı yazımın protokolü: her (SB satırı, karo sütunu) parçası **bir kez** talep edilir
/// (`AtomicBool::swap`), yazılır ve bitirilir (`fetch_add`, Release); bir SB satırı, tüm karo sütunu
/// parçaları bitince **tamam**dır (Acquire). Veri yolundan bağımsızdır (yalnız sayaç/bekleme), bu yüzden
/// `loom` ile tüm serileştirmelerde denenir.
pub(crate) struct SatirKapisi {
    n_cols: usize,
    talep: Vec<AtomicBool>,
    biten: Vec<AtomicU32>,
    kapali: AtomicBool,
    m: Mutex<()>,
    cv: Condvar,
}

impl SatirKapisi {
    pub(crate) fn new(sbh: usize, n_cols: usize) -> Self {
        let mut talep = Vec::new();
        talep.resize_with(sbh * n_cols, || AtomicBool::new(false));
        let mut biten = Vec::new();
        biten.resize_with(sbh, || AtomicU32::new(0));
        Self {
            n_cols,
            talep,
            biten,
            kapali: AtomicBool::new(false),
            m: Mutex::new(()),
            cv: Condvar::new(),
        }
    }

    /// `(sby, col)` parçasını talep eder; daha önce talep edildiyse `false` (ikinci yazım reddedilir).
    pub(crate) fn talep_et(&self, sby: usize, col: usize) -> bool {
        assert!(sby < self.biten.len() && col < self.n_cols, "parça indeksi");
        !self.talep[sby * self.n_cols + col].swap(true, Ordering::AcqRel)
    }

    /// Talep edilen parçanın yazımı bitti: yazımlar sonraki `tamam`/`bekle` okuyucusuna görünür (Release).
    pub(crate) fn bitir(&self, sby: usize) {
        let onceki = self.biten[sby].fetch_add(1, Ordering::Release);
        debug_assert!((onceki as usize) < self.n_cols);
        // Bildirim kilit altında: bekleyen kilit altında sayacı yeniden okuduğundan uyandırma kaybolmaz.
        let _g = self.m.lock();
        self.cv.notify_all();
    }

    /// SB satırının tüm parçaları bitti mi? (Acquire.)
    pub(crate) fn tamam(&self, sby: usize) -> bool {
        self.biten
            .get(sby)
            .is_some_and(|b| b.load(Ordering::Acquire) as usize == self.n_cols)
    }

    /// Üretici taraf bitti ya da hata verdi: bekleyenleri uyandırır (eksik satırlar artık gelmez).
    pub(crate) fn kapat(&self) {
        self.kapali.store(true, Ordering::Release);
        let _g = self.m.lock();
        self.cv.notify_all();
    }

    /// SB satırı `sby` tamam olana dek bekler; kapandıysa ve tamam değilse ya da iptalde `Err`.
    pub(crate) fn bekle(&self, sby: usize, iptal: &AtomicBool) -> Result<(), Iptal> {
        if self.tamam(sby) {
            return Ok(());
        }
        let mut g = self.m.lock();
        loop {
            if self.tamam(sby) {
                return Ok(());
            }
            if self.kapali.load(Ordering::Acquire) || iptal.load(Ordering::Acquire) {
                return Err(Iptal);
            }
            g = self.cv.wait(g);
        }
    }
}

/// Satır parçalı yazımın geometrisi: SB satırı yüksekliği (luma) ve SB satırı sayısı.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ParcaGeo {
    pub(crate) sb_px: usize,
    pub(crate) sbh: usize,
}

/// Parçalı yazımın tüm sahiplerince paylaşılan durum.
struct ParcaOrtak {
    pix: Arc<PixShared>,
    geo: ParcaGeo,
    /// Karo sütunu başına düzlem bayt aralıkları `[x0, x1)` (sıralı, ayrık; kurulumda denetlenir).
    kolonlar: Vec<[(usize, usize); 3]>,
    kapi: SatirKapisi,
}

impl ParcaOrtak {
    /// Düzlem `p`de SB satırı `s`nin bayt aralığı; son satır düzlem sonuna (kuyruk dolgusu dâhil) uzanır.
    fn sb_bayt(&self, p: usize, s: usize) -> (usize, usize) {
        let pix = &*self.pix;
        let ss = if p == 0 { 0 } else { pix.ss_ver };
        let len = pix.planes[p].len;
        let a = (((s * self.geo.sb_px) >> ss) * pix.stride[p]).min(len);
        let b = if s + 1 >= self.geo.sbh {
            len
        } else {
            ((((s + 1) * self.geo.sb_px) >> ss) * pix.stride[p]).min(len)
        };
        (a, b.max(a))
    }
}

/// Bir karonun düzlem kaynağı: satır adımlı yerel tampon.
#[derive(Clone, Copy)]
pub(crate) struct ParcaKaynak<'a> {
    pub(crate) data: &'a [u8],
    pub(crate) stride: usize,
    /// Kaynağın ilk satırının düzlem satırı (karo yerel düzlem tabanı).
    pub(crate) y_base: usize,
    /// Kaynağın ilk baytının düzlem bayt sütunu.
    pub(crate) x_base_bayt: usize,
}

/// Karo iş parçacıklarının kullandığı, çoğaltılabilir (`Clone`) **parça yazıcısı**: karonun bir SB satırına
/// ait piksellerini paylaşılan düzlemin yayınlanmamış, ayrık sütun aralığına doğrudan (ham işaretçiyle)
/// yazar. Ayrıklık tasarımla (her karo sütunu kendi bayt aralığı) ve çalışma zamanında (parça başına
/// tek talep, satır aralığı denetimi) sağlanır.
#[derive(Clone)]
pub(crate) struct ParcaYazar {
    o: Arc<ParcaOrtak>,
}

impl ParcaYazar {
    /// Karo sütunu `col`un SB satırı `sby` parçasını yazar ve bitirir. Her `(sby, col)` yalnız bir kez
    /// yazılabilir (ikincisi `panic!`); yazılan satırlar yayınlanmamış bölgede olmalıdır (ihlalde `panic!`).
    pub(crate) fn yaz(&self, sby: usize, col: usize, kaynak: [ParcaKaynak<'_>; 3]) {
        let o = &*self.o;
        let pix = &*o.pix;
        assert!(sby < o.geo.sbh && col < o.kolonlar.len(), "parça indeksi");
        assert!(
            o.kapi.talep_et(sby, col),
            "karo parçası ikinci kez yazılamaz"
        );
        let yayinlanan = pix.gate.load();
        let n_planes = if pix.has_chroma { 3 } else { 1 };
        for (p, k) in kaynak.iter().enumerate().take(n_planes) {
            let (x0, x1) = o.kolonlar[col][p];
            let stride = pix.stride[p];
            let (a, b) = o.sb_bayt(p, sby);
            if x0 >= x1 || stride == 0 || k.stride == 0 {
                continue;
            }
            // Yayınlanmış satıra yazılamaz.
            let ss = if p == 0 { 0 } else { pix.ss_ver };
            assert!(
                yayinlanan != DONE && a >= ((yayinlanan as usize) >> ss) * stride,
                "yayınlanmış satıra parça yazılamaz"
            );
            let w = x1 - x0;
            // Yalnız tam satırlar: düzlem kuyruğu (son satırdan sonraki dolgu) satır değildir.
            let (r0, r1) = (a / stride, b / stride);
            let src_rows = k.data.len() / k.stride;
            let y0 = r0.max(k.y_base);
            let y1 = r1.min(k.y_base + src_rows);
            if y0 >= y1 || x0 < k.x_base_bayt {
                continue;
            }
            let sx = x0 - k.x_base_bayt;
            for y in y0..y1 {
                let so = (y - k.y_base) * k.stride + sx;
                let Some(src) = k.data.get(so..so + w) else {
                    break;
                };
                pix.planes[p].write(y * stride + x0, src);
            }
        }
        o.kapi.bitir(sby);
    }

    /// Üretici taraf bitti ya da hata verdi: bekleyen tüketiciyi uyandırır.
    pub(crate) fn kapat(&self) {
        self.o.kapi.kapat();
    }
}

/// Süzgeç tüketicisinin **ayrıcalıklı** pencereleri: tamamlanmış (tüm karo parçaları gelmiş) ama henüz
/// yayınlanmamış satırlar üzerinde yerinde çalışır; kesinleşen satırları kopyasız yayınlar.
pub(crate) struct PencereYazar {
    w: PixWriter,
    o: Arc<ParcaOrtak>,
}

/// Bir düzlem penceresi kümesi: üç düzlemin tamamlanmış, yayınlanmamış satır aralıkları.
pub(crate) struct PencereMut<'a> {
    pub(crate) data: [&'a mut [u8]; 3],
    /// Düzlem başına penceredeki ilk satırın düzlem satırı.
    pub(crate) row0: [usize; 3],
}

impl PixWriter {
    /// Yazar jetonunu **satır parçalı** kipe böler: karo iş parçacıkları [`ParcaYazar`] ile
    /// (ayrık sütun aralıkları), tüketici [`PencereYazar`] ile çalışır. Hiçbir satır yayınlanmamış,
    /// düzlemler tahsisli ve `kolonlar` düzlem başına sıralı/ayrık/adım içinde olmalıdır (aksi hâlde
    /// yazar geri döner).
    pub(crate) fn parcali(
        self,
        geo: ParcaGeo,
        kolonlar: Vec<[(usize, usize); 3]>,
    ) -> Result<(PencereYazar, ParcaYazar), PixWriter> {
        let pix = Arc::clone(&self.pix);
        let n_planes = if pix.has_chroma { 3 } else { 1 };
        let gecerli = self.next == 0
            && geo.sbh > 0
            && geo.sb_px > 0
            && !kolonlar.is_empty()
            && pix.planes.iter().take(n_planes).all(|b| b.len > 0)
            && (0..n_planes).all(|p| {
                let mut onceki = 0usize;
                kolonlar.iter().all(|c| {
                    let (x0, x1) = c[p];
                    let ok = x0 >= onceki && x0 <= x1 && x1 <= pix.stride[p];
                    onceki = x1;
                    ok
                })
            });
        if !gecerli || pix.yalniz_done {
            return Err(self);
        }
        let o = Arc::new(ParcaOrtak {
            pix,
            geo,
            kapi: SatirKapisi::new(geo.sbh, kolonlar.len()),
            kolonlar,
        });
        Ok((
            PencereYazar {
                w: self,
                o: Arc::clone(&o),
            },
            ParcaYazar { o },
        ))
    }
}

impl PencereYazar {
    /// Yayınlanan luma satırı sayısı.
    pub(crate) fn published(&self) -> u32 {
        self.w.next
    }

    /// SB satırı `sby` tamam olana dek bekler (bkz. [`SatirKapisi::bekle`]).
    pub(crate) fn bekle(&self, sby: usize, iptal: &AtomicBool) -> Result<(), Iptal> {
        self.o.kapi.bekle(sby, iptal)
    }

    /// Luma satırı `r0`dan SB satırı `s_son`un sonuna (son satırda düzlem sonuna) kadar ayrıcalıklı
    /// pencere. Denetimler (ihlalde `panic!`): `r0` yayınlanan satırdan geride olamaz ve kroma alt
    /// örneklemesine hizalıdır; pencereye değen tüm SB satırları tamamdır (tüm karo parçaları bitti,
    /// artık talep edilemez). Pencere yaşadıkça yayın yapılamaz (`&mut self`).
    pub(crate) fn pencere_mut(&mut self, r0: usize, s_son: usize) -> PencereMut<'_> {
        let o = &*self.o;
        let pix = &*o.pix;
        assert!(s_son < o.geo.sbh, "pencere: SB satırı sınırı");
        assert!(
            r0 >= self.w.next as usize,
            "pencere: yayınlanmış satıra erişilemez"
        );
        assert!(
            r0 & ((1usize << pix.ss_ver) - 1) == 0,
            "pencere: başlangıç kroma satırına hizalı değil"
        );
        let s_ilk = (r0 / o.geo.sb_px).min(s_son);
        for s in s_ilk..=s_son {
            assert!(o.kapi.tamam(s), "pencere: SB satırı tamamlanmadı");
        }
        let n_planes = if pix.has_chroma { 3 } else { 1 };
        let mut row0 = [0usize; 3];
        let mut aralik = [(0usize, 0usize); 3];
        for p in 0..n_planes {
            let ss = if p == 0 { 0 } else { pix.ss_ver };
            let a = ((r0 >> ss) * pix.stride[p]).min(pix.planes[p].len);
            let b = o.sb_bayt(p, s_son).1.max(a);
            row0[p] = r0 >> ss;
            aralik[p] = (a, b);
        }
        let [y, u, v] = aralik;
        let pencere = |p: usize, (a, b): (usize, usize)| -> &mut [u8] {
            if p < n_planes {
                pix.planes[p].window_mut(a, b)
            } else {
                &mut []
            }
        };
        PencereMut {
            data: [pencere(0, y), pencere(1, u), pencere(2, v)],
            row0,
        }
    }

    /// Luma satırlarını `[0, rows)` yayınlar (kopyasız: veri pencerelerde yerinde kesinleşmiştir);
    /// `rows >= height` kareyi tamamlar (`DONE`). Yayınlanan satırlara değen tüm SB satırları tamam olmalıdır.
    pub(crate) fn yayinla(&mut self, rows: u32) {
        let pix = &*self.o.pix;
        let son = rows as usize >= pix.height;
        let rows = if son { pix.height as u32 } else { rows };
        assert!(rows >= self.w.next, "ilerleme geri alınamaz");
        let sb_son = if son {
            self.o.geo.sbh - 1
        } else {
            ((rows as usize).saturating_sub(1) / self.o.geo.sb_px).min(self.o.geo.sbh - 1)
        };
        for s in 0..=sb_son {
            assert!(
                self.o.kapi.tamam(s),
                "yayın: SB satırı tamamlanmadı (kesinleşmemiş satır yayınlanamaz)"
            );
        }
        self.w.next = rows;
        pix.gate.publish(if son { DONE } else { rows });
    }
}

/// Birim talep protokolü: birim başına `0` boş / `1` tutuluyor. Talep `swap(1, Acquire)` (önceki
/// tutanın yazımlarını görür), bırakma `store(0, Release)`. Veri yolundan bağımsızdır, `loom` ile
/// tüm serileştirmelerde denenir.
pub(crate) struct BirimKilidi {
    tutulan: Vec<AtomicU32>,
}

impl BirimKilidi {
    pub(crate) fn new(n: usize) -> Self {
        let mut tutulan = Vec::new();
        tutulan.resize_with(n, || AtomicU32::new(0));
        Self { tutulan }
    }

    pub(crate) fn len(&self) -> usize {
        self.tutulan.len()
    }

    /// `[i0, i1)` birimlerini talep eder; birim tutuluyorsa bu çağrıda alınanlar geri bırakılır ve
    /// `false` döner (hiçbir birim alınmamış olur).
    pub(crate) fn al(&self, i0: usize, i1: usize) -> bool {
        assert!(i0 < i1 && i1 <= self.tutulan.len(), "birim aralığı");
        for (i, b) in self.tutulan[i0..i1].iter().enumerate() {
            if b.swap(1, Ordering::Acquire) != 0 {
                for a in &self.tutulan[i0..i0 + i] {
                    a.store(0, Ordering::Release);
                }
                return false;
            }
        }
        true
    }

    /// `[i0, i1)` birimlerini bırakır (yalnız [`Self::al`] ile alınmışken).
    pub(crate) fn birak(&self, i0: usize, i1: usize) {
        for b in &self.tutulan[i0..i1] {
            let onceki = b.swap(0, Ordering::Release);
            debug_assert_eq!(onceki, 1, "tutulmayan birim bırakıldı");
        }
    }
}

/// [`PencereYazar`]ın paralel süzgeç görevleri için birimlere bölünmüş biçimi (bkz. SAFETY madde 1):
/// düzlem luma satırı sınırlarıyla `[sinir[i], sinir[i + 1])` birimlerine ayrılır (son birim düzlem
/// sonuna, kuyruk dolgusu dâhil, uzanır). [`Self::al`] ardışık birimlerin **ayrıcalıklı** penceresini
/// verir; pencere düşünce birimler bırakılır. Satır yayını yoktur.
pub(crate) struct BirimPencereleri {
    w: PixWriter,
    o: Arc<ParcaOrtak>,
    /// `n + 1` luma satırı sınırı: `sinir[0] == 0`, kesin artan, kroma alt örneklemesine hizalı.
    sinir: Vec<usize>,
    kilit: BirimKilidi,
}

/// Ardışık birimlerin ayrıcalıklı penceresi (düştüğünde birimler bırakılır).
pub(crate) struct BirimPenceresi<'a> {
    b: &'a BirimPencereleri,
    birimler: (usize, usize),
    /// Düzlem başına pencere dilimi ve ilk satırın düzlem satırı.
    pub(crate) data: [&'a mut [u8]; 3],
    pub(crate) row0: [usize; 3],
}

impl Drop for BirimPenceresi<'_> {
    fn drop(&mut self) {
        // Dilimler birimler bırakılmadan önce düşer: bırakmadan sonra aynı baytlara yeni bir
        // pencere verilebilir.
        self.data = [&mut [], &mut [], &mut []];
        self.b.kilit.birak(self.birimler.0, self.birimler.1);
    }
}

impl PencereYazar {
    /// Satır birimlerine böler (hiçbir satır yayınlanmamış olmalı). `sinir`: `n + 1` luma satırı,
    /// `sinir[0] == 0`, kesin artan, son değer görünür yükseklik, kroma alt örneklemesine hizalı;
    /// aksi hâlde jeton geri döner.
    pub(crate) fn birimlere_bol(self, sinir: Vec<usize>) -> Result<BirimPencereleri, Self> {
        let pix = &*self.o.pix;
        let hiza = (1usize << pix.ss_ver) - 1;
        let gecerli = self.w.next == 0
            && sinir.len() >= 2
            && sinir[0] == 0
            && sinir.windows(2).all(|w| w[0] < w[1])
            && sinir.last() == Some(&pix.height)
            && sinir[..sinir.len() - 1].iter().all(|&r| r & hiza == 0);
        if !gecerli {
            return Err(self);
        }
        let kilit = BirimKilidi::new(sinir.len() - 1);
        Ok(BirimPencereleri {
            w: self.w,
            o: self.o,
            sinir,
            kilit,
        })
    }
}

impl BirimPencereleri {
    /// Birim sayısı.
    pub(crate) fn birim_sayisi(&self) -> usize {
        self.kilit.len()
    }

    /// `[i0, i1)` birimlerinin ayrıcalıklı penceresi. Denetimler (ihlalde `panic!`): pencereye değen
    /// tüm SB satırları tamamdır (tüm karo parçaları bitti, artık talep edilemez) ve birimlerin hiçbiri
    /// başka bir pencerede değildir.
    pub(crate) fn al(&self, i0: usize, i1: usize) -> BirimPenceresi<'_> {
        let o = &*self.o;
        let pix = &*o.pix;
        assert!(i0 < i1 && i1 <= self.kilit.len(), "birim aralığı");
        let (r0, r1) = (self.sinir[i0], self.sinir[i1]);
        let s_ilk = r0 / o.geo.sb_px;
        let s_son = ((r1 - 1) / o.geo.sb_px).min(o.geo.sbh - 1);
        for s in s_ilk..=s_son {
            assert!(o.kapi.tamam(s), "birim penceresi: SB satırı tamamlanmadı");
        }
        assert!(
            self.kilit.al(i0, i1),
            "birim penceresi: birim başka pencerede"
        );
        let son = i1 == self.kilit.len();
        let n_planes = if pix.has_chroma { 3 } else { 1 };
        let mut row0 = [0usize; 3];
        let mut aralik = [(0usize, 0usize); 3];
        for p in 0..n_planes {
            let ss = if p == 0 { 0 } else { pix.ss_ver };
            let len = pix.planes[p].len;
            let a = ((r0 >> ss) * pix.stride[p]).min(len);
            let b = if son {
                len
            } else {
                ((r1 >> ss) * pix.stride[p]).min(len)
            };
            row0[p] = r0 >> ss;
            aralik[p] = (a, b.max(a));
        }
        let [y, u, v] = aralik;
        let pencere = |p: usize, (a, b): (usize, usize)| -> &mut [u8] {
            if p < n_planes {
                pix.planes[p].window_mut(a, b)
            } else {
                &mut []
            }
        };
        BirimPenceresi {
            b: self,
            birimler: (i0, i1),
            data: [pencere(0, y), pencere(1, u), pencere(2, v)],
            row0,
        }
    }

    /// Bütün pencereler bırakıldı (`self` tüketilir): tek pencereli tüketici jetonu geri döner
    /// (yerinde yayın [`PencereYazar::yayinla`] ile).
    pub(crate) fn bitir(self) -> PencereYazar {
        PencereYazar {
            w: self.w,
            o: self.o,
        }
    }
}

/// Paylaşılan 8×8 temporal MV ızgarası (ilerlemeli; sayaç 8×8 satır cinsindendir).
pub(crate) struct TmvsShared {
    stride: u32,
    /// Toplam 8×8 satır (`len / stride`); ızgara yoksa 0.
    rows: u32,
    buf: ProgBuf<TemporalBlock>,
    gate: RowGate,
}

/// Izgara boyutunun (8×8 birim; AV1'de en çok 8192) dar saklanışı.
fn boyut_u32(v: usize) -> u32 {
    u32::try_from(v).unwrap_or(u32::MAX)
}

impl TmvsShared {
    /// Tamamlanmış ızgara (ya da ızgarasız kare: boş `Vec`).
    pub(crate) fn new_done(v: Vec<TemporalBlock>, stride: usize) -> Self {
        let rows = v.len().checked_div(stride).unwrap_or(0);
        Self {
            stride: boyut_u32(stride),
            rows: boyut_u32(rows),
            buf: ProgBuf::new(v),
            gate: RowGate::new(DONE),
        }
    }

    /// Satır satır yazılacak ızgara (`len == stride * rows`; içerik yazılana dek okunamaz).
    /// Tahsissiz ızgara: `total_len` öğe, veri yalnız `publish_adopt` ile gelir.
    pub(crate) fn new_pending_deferred(total_len: usize, stride: usize) -> Self {
        Self {
            stride: boyut_u32(stride),
            rows: boyut_u32(total_len.checked_div(stride).unwrap_or(0)),
            buf: ProgBuf::new_deferred(total_len),
            gate: RowGate::new(0),
        }
    }

    pub(crate) fn new_pending(v: Vec<TemporalBlock>, stride: usize) -> Self {
        let rows = v.len().checked_div(stride).unwrap_or(0);
        Self {
            stride: boyut_u32(stride),
            rows: boyut_u32(rows),
            buf: ProgBuf::new(v),
            gate: RowGate::new(0),
        }
    }

    /// Izgaranın toplam öğe sayısı (`stride * rows`).
    pub(crate) fn total_len(&self) -> usize {
        self.buf.len
    }

    /// Bellek baytı (bütçe defteri).
    pub(crate) fn bayt(&self) -> usize {
        self.buf.len * core::mem::size_of::<TemporalBlock>()
    }

    /// Tamamlandı mı?
    pub(crate) fn is_done(&self) -> bool {
        self.gate.load() == DONE
    }

    /// Kesinleşen 8×8 satır sayısı (`DONE` ise tüm satırlar).
    #[cfg(test)]
    pub(crate) fn rows_ready(&self) -> usize {
        match self.gate.load() {
            DONE => self.rows as usize,
            r => (r as usize).min(self.rows as usize),
        }
    }

    /// En az `rows` 8×8 satır kesinleşene dek bekler (`rows` toplamı aşarsa tamamını bekler).
    pub(crate) fn wait_rows(&self, rows: usize, cancelled: &AtomicBool) -> Result<(), Iptal> {
        self.gate.wait(self.sinir(rows), cancelled)
    }

    /// [`Self::wait_rows`] beklemeden döner mi?
    pub(crate) fn satir_beklemez(&self, rows: usize) -> bool {
        self.gate.beklemez(self.sinir(rows))
    }

    /// Satır ilerlemesini izler ([`RowGate::dinle`]).
    pub(crate) fn dinle(&self, d: &Arc<dyn Dinleyen>) -> bool {
        self.gate.dinle(d)
    }

    fn sinir(&self, rows: usize) -> u32 {
        if rows >= self.rows as usize {
            DONE
        } else {
            u32::try_from(rows).unwrap_or(DONE)
        }
    }

    /// Kesinleşmiş önek (`rows_ready() * stride` öğe). Tamamlanmışsa tüm ızgara.
    pub(crate) fn prefix(&self) -> &[TemporalBlock] {
        let r = self.gate.load();
        let n = match r {
            DONE => self.buf.len,
            r => (r as usize)
                .saturating_mul(self.stride as usize)
                .min(self.buf.len),
        };
        self.buf.prefix(n)
    }

    /// Tamamlanmış ızgara; tamamlanmadıysa `&[]`.
    pub(crate) fn done_slice(&self) -> &[TemporalBlock] {
        if self.is_done() { self.prefix() } else { &[] }
    }

    /// Başarısız olarak işaretler.
    pub(crate) fn fail(&self) {
        self.gate.fail();
    }

    /// Benzersiz yazar jetonu.
    pub(crate) fn writer(self: &Arc<Self>) -> Option<TmvsWriter> {
        if !self.gate.yazar_al() {
            return None;
        }
        Some(TmvsWriter {
            t: Arc::clone(self),
            next: 0,
        })
    }

    /// Geri dönüşüm için tamponu verir (benzersiz sahiplik).
    pub(crate) fn into_vec(self) -> Vec<TemporalBlock> {
        self.buf.into_vec()
    }
}

/// Benzersiz yazar jetonu: 8×8 satırları kopyalar ve yayınlar.
pub(crate) struct TmvsWriter {
    t: Arc<TmvsShared>,
    next: usize,
}

impl TmvsWriter {
    /// Yayınlanan 8×8 satır sayısı.
    pub(crate) fn published(&self) -> usize {
        self.next
    }

    /// Izgaranın toplam 8×8 satırı.
    pub(crate) fn total_rows(&self) -> usize {
        self.t.rows as usize
    }

    /// Hiç satır yayınlanmamışken tamamlanmış ızgarayı sıfır kopyayla benimser ve `DONE` yayınlar
    /// (eski tahsis `v`'ye geri döner; uzunluk eşit olmalıdır).
    pub(crate) fn publish_adopt(&mut self, v: &mut Vec<TemporalBlock>) {
        let t = &*self.t;
        assert_eq!(self.next, 0, "benimseme yalnız hiç satır yayınlanmamışken");
        t.buf.adopt(v);
        self.next = t.rows as usize;
        t.gate.publish(DONE);
    }

    /// `row0 == published()` olmak üzere `src.len() / stride` satırı yazar ve yayınlar. Son satır
    /// yazılınca ızgara `DONE` olur.
    pub(crate) fn publish_rows(&mut self, row0: usize, src: &[TemporalBlock]) {
        let t = &*self.t;
        let (stride, rows) = (t.stride as usize, t.rows as usize);
        assert_eq!(row0, self.next, "tmvs satırları sırayla yayınlanmalı");
        assert!(
            stride != 0 && src.len().is_multiple_of(stride),
            "tmvs parçası tam satırlardan oluşmalı"
        );
        let n = src.len() / stride;
        assert!(row0 + n <= rows, "tmvs satır sınırı aşıldı");
        t.buf.write(row0 * stride, src);
        self.next = row0 + n;
        t.gate.publish(if self.next >= rows {
            DONE
        } else {
            self.next as u32
        });
    }
}

impl Drop for TmvsWriter {
    fn drop(&mut self) {
        if self.t.gate.load() != DONE {
            self.t.gate.fail();
        }
    }
}

#[cfg(all(test, not(loom), feature = "std"))]
mod tests {
    use super::*;
    use crate::frame::butce::Butce;
    use crate::frame::{BitDepth, ChromaFormat};
    use alloc::sync::Arc;

    fn pic(w: usize, h: usize) -> PicBuf {
        let butce = Butce::yeni(None, 0);
        PicBuf::new(w, h, ChromaFormat::C420, BitDepth::Eight, &butce).unwrap()
    }

    fn dolu(pic: &mut PicBuf) {
        for (p, v) in pic.data.iter_mut().enumerate() {
            for (i, b) in v.iter_mut().enumerate() {
                *b = (i as u8).wrapping_mul(31).wrapping_add(p as u8);
            }
        }
    }

    /// Kare başına ayrılan paylaşılan yapılar glibc boy sınıflarının (112 / 304 bayt öbek) sınırındadır;
    /// büyürlerse komşu sınıfın önbelleği taşar ve küçük karelerde her çözüm yavaş ayırma yoluna girer.
    #[cfg(all(target_os = "linux", target_pointer_width = "64", feature = "std"))]
    #[test]
    fn paylasilan_yapilar_boy_sinifini_asmaz() {
        const ARC: usize = 16;
        let (t, p) = (
            core::mem::size_of::<TmvsShared>(),
            core::mem::size_of::<PixShared>(),
        );
        assert!(ARC + t <= 104, "TmvsShared {t}");
        assert!(ARC + p <= 296, "PixShared {p}");
    }

    #[test]
    fn yayinlanmayan_bolge_okunamaz_yayinlanan_okunur() {
        let mut src = pic(256, 128);
        dolu(&mut src);
        let exp = src.data.clone();
        let stride = src.stride;
        let pix = Arc::new(PixShared::new(pic(256, 128), false));
        assert!(pix.plane(0).is_empty());
        let mut w = pix.writer().unwrap();
        assert!(pix.writer().is_none(), "ikinci yazar reddedilmeli");
        w.publish_rows([&src.data[0], &src.data[1], &src.data[2]], 64);
        assert_eq!(pix.plane(0).len(), 64 * stride[0]);
        assert_eq!(pix.plane(1).len(), 32 * stride[1]);
        // Dilim ve kesinleşen satır sayısı aynı yüklemeden türer ve birbiriyle tutarlıdır.
        let (d0, a0) = pix.plane_snapshot(0);
        let (d1, a1) = pix.plane_snapshot(1);
        assert_eq!((d0.len(), a0), (64 * stride[0], 64));
        assert_eq!((d1.len(), a1), (32 * stride[1], 32));
        assert_eq!(pix.plane(0), &exp[0][..64 * stride[0]]);
        assert!(w.onek_ayni_mi([&src.data[0], &src.data[1], &src.data[2]]));
        w.publish_rows([&src.data[0], &src.data[1], &src.data[2]], 128);
        assert!(pix.is_done());
        for (p, e) in exp.iter().enumerate() {
            assert_eq!(pix.plane(p), &e[..]);
        }
    }

    /// Parçalı paralel yayın, sıralı yayınla bayt bayt aynıdır (parça boyutları ve iş parçacığı
    /// sayıları değişse de); art arda yayınlar ilerleme sayacını bozmaz.
    #[test]
    fn paralel_yayin_sirali_yayinla_ayni() {
        let mut src = pic(256, 128);
        dolu(&mut src);
        let exp = src.data.clone();
        let stride = src.stride;
        for chunk in [1usize, 7, 1000, 64 * 1024] {
            for n_th in [1usize, 3] {
                let pix = Arc::new(PixShared::new(pic(256, 128), false));
                let mut w = pix.writer().unwrap();
                let kos = |n: usize, f: &(dyn Fn(usize) + Sync)| {
                    let sayac = core::sync::atomic::AtomicUsize::new(0);
                    let run = || {
                        loop {
                            let i = sayac.fetch_add(1, core::sync::atomic::Ordering::Relaxed);
                            if i >= n {
                                break;
                            }
                            f(i);
                        }
                    };
                    std::thread::scope(|sc| {
                        for _ in 1..n_th {
                            sc.spawn(run);
                        }
                        run();
                    });
                };
                let s3 = [&src.data[0][..], &src.data[1][..], &src.data[2][..]];
                w.publish_rows_par(s3, 40, chunk, &kos);
                assert_eq!(pix.plane(0).len(), 40 * stride[0]);
                assert_eq!(pix.plane(0), &exp[0][..40 * stride[0]]);
                assert_eq!(pix.plane(2), &exp[2][..20 * stride[2]]);
                w.publish_rows_par(s3, 128, chunk, &kos);
                assert!(pix.is_done());
                for (p, e) in exp.iter().enumerate() {
                    assert_eq!(
                        pix.plane(p),
                        &e[..],
                        "düzlem {p} chunk {chunk} iş parçacığı {n_th}"
                    );
                }
            }
        }
    }

    /// Çok karolu yol: hiç satır yayınlanmadan tamamlanmış düzlemler kopyasız benimsenir; okuyucu
    /// beklemesi `DONE` ile açılır ve benimsenen içeriği görür, eski tahsis geri döner.
    #[test]
    fn benimseme_sifir_kopya_done_yayinlar_ve_eski_tahsisi_geri_verir() {
        let mut src = pic(256, 128);
        dolu(&mut src);
        let exp = src.data.clone();
        let eski_ptr = pic(256, 128);
        let pix = Arc::new(PixShared::new(eski_ptr, false));
        let mut w = pix.writer().unwrap();
        let iptal = AtomicBool::new(false);
        let yeni_ptr = src.data[0].as_ptr();
        w.publish_adopt(&mut src.data);
        assert!(pix.is_done());
        assert_eq!(pix.wait_plane_rows(0, 128, &iptal), Ok(()));
        for (p, e) in exp.iter().enumerate() {
            assert_eq!(pix.plane(p), &e[..]);
        }
        assert_eq!(pix.plane(0).as_ptr(), yeni_ptr, "kopya yapılmamalı");
        assert!(
            src.data[0].iter().all(|&b| b == 0),
            "eski tahsis geri verilir"
        );
    }

    /// Ertelenmiş (tahsissiz) iskelet: yayından önce önek boş, benimsemeden sonra içerik görünür;
    /// geri verilen tahsis boştur (havuza boş vektör girmez).
    #[test]
    fn ertelenmis_iskelet_benimseme_sonrasi_okunur() {
        let mut src = pic(256, 128);
        dolu(&mut src);
        let exp = src.data.clone();
        let lens = [src.data[0].len(), src.data[1].len(), src.data[2].len()];
        let meta = PicBuf {
            data: [Vec::new(), Vec::new(), Vec::new()],
            ..pic(256, 128)
        };
        let pix = Arc::new(PixShared::new_deferred(meta, lens).yalniz_done_isaretle());
        assert!(pix.yalniz_done());
        assert!(pix.plane(0).is_empty());
        assert_eq!(pix.bayt(), lens.iter().sum::<usize>());
        let mut w = pix.writer().unwrap();
        let yeni_ptr = src.data[0].as_ptr();
        w.publish_adopt(&mut src.data);
        assert!(pix.is_done() && pix.bitti_ya_da_hata());
        for (p, e) in exp.iter().enumerate() {
            assert_eq!(pix.plane(p), &e[..]);
        }
        assert_eq!(pix.plane(0).as_ptr(), yeni_ptr, "kopya yapılmamalı");
        assert!(
            src.data.iter().all(Vec::is_empty),
            "geri verilen tahsis boş"
        );
        let t = Arc::new(TmvsShared::new_pending_deferred(48, 8));
        assert!(t.prefix().is_empty());
        let mut tw = t.writer().unwrap();
        let mut v = alloc::vec![TemporalBlock::default(); 48];
        tw.publish_adopt(&mut v);
        assert!(t.is_done() && v.is_empty());
        assert_eq!(t.done_slice().len(), 48);
    }

    #[test]
    #[should_panic(expected = "benimseme yalnız hiç satır yayınlanmamışken")]
    fn benimseme_yayinlanmis_satirlarla_reddedilir() {
        let mut src = pic(128, 128);
        let pix = Arc::new(PixShared::new(pic(128, 128), false));
        let mut w = pix.writer().unwrap();
        w.publish_rows([&src.data[0], &src.data[1], &src.data[2]], 64);
        w.publish_adopt(&mut src.data);
    }

    #[test]
    fn tmvs_benimseme_done_yayinlar() {
        let t = Arc::new(TmvsShared::new_pending(
            alloc::vec![TemporalBlock::default(); 8 * 6],
            8,
        ));
        let mut tw = t.writer().unwrap();
        let mut v = alloc::vec![TemporalBlock::default(); 8 * 6];
        tw.publish_adopt(&mut v);
        assert!(t.is_done());
        assert_eq!(t.done_slice().len(), 48);
    }

    #[test]
    fn onek_ayni_mi_degisen_satiri_yakalar() {
        let mut src = pic(128, 128);
        dolu(&mut src);
        let pix = Arc::new(PixShared::new(pic(128, 128), false));
        let mut w = pix.writer().unwrap();
        w.publish_rows([&src.data[0], &src.data[1], &src.data[2]], 64);
        // Yayınlandıktan sonra kaynak (süzgeçle) değişirse doğrulama bunu görmeli.
        src.data[0][3 * src.stride[0]] ^= 0x55;
        assert!(!w.onek_ayni_mi([&src.data[0], &src.data[1], &src.data[2]]));
    }

    #[test]
    #[should_panic(expected = "ilerleme geri alınamaz")]
    fn ilerleme_geri_alinamaz() {
        let src = pic(128, 128);
        let pix = Arc::new(PixShared::new(pic(128, 128), false));
        let mut w = pix.writer().unwrap();
        w.publish_rows([&src.data[0], &src.data[1], &src.data[2]], 64);
        w.publish_rows([&src.data[0], &src.data[1], &src.data[2]], 32);
    }

    #[test]
    fn yazar_dusunce_bekleyen_hata_alir() {
        let pix = Arc::new(PixShared::new(pic(128, 128), false));
        let w = pix.writer().unwrap();
        let iptal = AtomicBool::new(false);
        drop(w);
        assert_eq!(pix.wait_plane_rows(0, 8, &iptal), Err(Iptal));
    }

    /// Hata sayacı ezmez: yarıda düşen yazarın yayınladığı satırlar okunabilir kalır (bağımlı
    /// kare boş dilim görüp panik etmez), beklemeler ise deterministik olarak `Err` döner.
    #[test]
    fn hatadan_sonra_yayinlanmis_satirlar_okunur_bekleme_hata_verir() {
        let mut src = pic(128, 128);
        dolu(&mut src);
        let stride = src.stride;
        let pix = Arc::new(PixShared::new(pic(128, 128), false));
        let mut w = pix.writer().unwrap();
        w.publish_rows([&src.data[0], &src.data[1], &src.data[2]], 64);
        drop(w);
        let (d0, a0) = pix.plane_snapshot(0);
        assert_eq!(
            (d0.len(), a0),
            (64 * stride[0], 64),
            "yayınlanmış önek korunur"
        );
        assert_eq!(d0, &src.data[0][..64 * stride[0]]);
        let iptal = AtomicBool::new(false);
        assert_eq!(pix.wait_plane_rows(0, 8, &iptal), Err(Iptal));
        assert_eq!(pix.wait_plane_rows(0, 100, &iptal), Err(Iptal));

        let t = Arc::new(TmvsShared::new_pending(
            alloc::vec![TemporalBlock::default(); 8 * 6],
            8,
        ));
        let mut tw = t.writer().unwrap();
        tw.publish_rows(0, &alloc::vec![TemporalBlock::default(); 8 * 2]);
        drop(tw);
        assert_eq!(
            t.prefix().len(),
            2 * 8,
            "yayınlanmış tmvs satırları korunur"
        );
        assert_eq!(t.wait_rows(1, &iptal), Err(Iptal));
    }

    #[test]
    fn bekleyen_okuyucu_yayinla_uyanir_ve_veriyi_gorur() {
        let mut src = pic(256, 256);
        dolu(&mut src);
        let exp0 = src.data[0].clone();
        let stride0 = src.stride[0];
        let pix = Arc::new(PixShared::new(pic(256, 256), false));
        let mut w = pix.writer().unwrap();
        let iptal = Arc::new(AtomicBool::new(false));
        let okuyucular: Vec<_> = (0..4)
            .map(|k| {
                let pix = Arc::clone(&pix);
                let iptal = Arc::clone(&iptal);
                let exp0 = exp0.clone();
                std::thread::spawn(move || {
                    let need = 64 * (k + 1);
                    pix.wait_plane_rows(0, need, &iptal).unwrap();
                    let pl = pix.plane(0);
                    assert!(pl.len() >= need * stride0);
                    assert_eq!(&pl[..need * stride0], &exp0[..need * stride0]);
                })
            })
            .collect();
        for r in [64u32, 128, 192, 256] {
            std::thread::sleep(core::time::Duration::from_millis(5));
            w.publish_rows([&src.data[0], &src.data[1], &src.data[2]], r);
        }
        for o in okuyucular {
            o.join().unwrap();
        }
    }

    #[test]
    fn iptal_bayragi_beklemeyi_keser() {
        let pix = Arc::new(PixShared::new(pic(128, 128), false));
        let iptal = Arc::new(AtomicBool::new(false));
        let (p2, i2) = (Arc::clone(&pix), Arc::clone(&iptal));
        let t = std::thread::spawn(move || p2.wait_plane_rows(0, 8, &i2));
        std::thread::sleep(core::time::Duration::from_millis(20));
        iptal.store(true, Ordering::Release);
        // Uyandırma: iptal bayrağı kurulduktan sonra `uyandir` çağrılır.
        pix.uyandir();
        assert_eq!(t.join().unwrap(), Err(Iptal));
    }

    /// Parçalı kip kurulumu: 256x128 4:2:0, SB satırı 64, iki karo sütunu (x = 128'de bölünür).
    fn parcali_kur(
        sbh: usize,
        bolme: usize,
    ) -> (Arc<PixShared>, PencereYazar, ParcaYazar, PicBuf, ParcaGeo) {
        let mut src = pic(256, 128);
        dolu(&mut src);
        let pix = Arc::new(PixShared::new(pic(256, 128), false));
        let w = pix.writer().unwrap();
        let st = src.stride;
        let geo = ParcaGeo { sb_px: 64, sbh };
        let kolonlar = alloc::vec![
            [(0, bolme), (0, bolme / 2), (0, bolme / 2)],
            [(bolme, st[0]), (bolme / 2, st[1]), (bolme / 2, st[2])],
        ];
        let (pen, yaz) = w.parcali(geo, kolonlar).ok().expect("parçalı kip");
        (pix, pen, yaz, src, geo)
    }

    fn kaynak(src: &PicBuf) -> [ParcaKaynak<'_>; 3] {
        let k = |p: usize| ParcaKaynak {
            data: &src.data[p],
            stride: src.stride[p],
            y_base: 0,
            x_base_bayt: 0,
        };
        [k(0), k(1), k(2)]
    }

    /// Karo iş parçacıkları parçaları ayrık sütunlara yazar, tüketici pencerede yerinde değiştirir ve
    /// kopyasız yayınlar: okuyucu yalnız değiştirilmiş (kesinleşmiş) önek bayt baytı görür.
    #[test]
    fn parca_yaz_pencere_yerinde_yayin() {
        let (pix, mut pen, yaz, src, geo) = parcali_kur(2, 128);
        let exp = src.data.clone();
        let iptal = AtomicBool::new(false);
        std::thread::scope(|sc| {
            for col in 0..2usize {
                let yaz = yaz.clone();
                let src = &src;
                sc.spawn(move || {
                    for sby in 0..geo.sbh {
                        yaz.yaz(sby, col, kaynak(src));
                    }
                });
            }
            for s in 0..geo.sbh {
                pen.bekle(s, &iptal).unwrap();
                let r0 = pen.published() as usize;
                let mut pm = pen.pencere_mut(r0, s);
                for (p, d) in pm.data.iter_mut().enumerate() {
                    // Önceki pencereyle örtüşen (henüz yayınlanmamış) satırlar zaten işaretlidir.
                    let ss = if p == 0 { 0 } else { 1 };
                    let ilk_yeni = ((64 * s) >> ss) * src.stride[p] - pm.row0[p] * src.stride[p];
                    let ofs = pm.row0[p] * src.stride[p];
                    // Kuyruk dolgusu (görünür satırların ötesi) karolar tarafından yazılmaz.
                    let gorunur = ((128 >> ss) * src.stride[p]).saturating_sub(ofs);
                    for (i, b) in d.iter_mut().enumerate() {
                        let e = exp[p][ofs + i];
                        if i >= gorunur {
                            *b |= 0x80;
                        } else if i >= ilk_yeni || s == 0 {
                            assert_eq!(*b, e, "düzlem {p} satır {s} bayt {i}");
                        } else {
                            assert_eq!(*b, e | 0x80, "düzlem {p} örtüşen satır {s} bayt {i}");
                        }
                        *b |= 0x80;
                    }
                }
                pen.yayinla(if s + 1 == geo.sbh { 128 } else { 56 });
            }
        });
        assert!(pix.is_done());
        for (p, e) in exp.iter().enumerate() {
            let ss = if p == 0 { 0 } else { 1 };
            let n = (128 >> ss) * src.stride[p];
            let beklenen: Vec<u8> = e[..n].iter().map(|b| b | 0x80).collect();
            assert_eq!(&pix.plane(p)[..n], &beklenen[..], "düzlem {p}");
        }
    }

    #[test]
    #[should_panic(expected = "ikinci kez")]
    fn parca_ikinci_kez_yazilamaz() {
        let (_pix, _pen, yaz, src, _geo) = parcali_kur(2, 128);
        yaz.yaz(0, 0, kaynak(&src));
        yaz.yaz(0, 0, kaynak(&src));
    }

    #[test]
    #[should_panic(expected = "tamamlanmadı")]
    fn pencere_tamamlanmamis_satirda_reddedilir() {
        let (_pix, mut pen, yaz, src, _geo) = parcali_kur(2, 128);
        yaz.yaz(0, 0, kaynak(&src)); // yalnız bir sütun geldi
        let _ = pen.pencere_mut(0, 0);
    }

    /// Birim kipi: 256x128 4:2:0, SB satırı 64; birimler `[0, 56)`, `[56, 64)`, `[64, 120)`,
    /// `[120, 128)` (M4-D görev grafiğinin A/B birimleri).
    fn birimler_kur() -> (Arc<PixShared>, BirimPencereleri, ParcaYazar, PicBuf) {
        let (pix, pen, yaz, src, _geo) = parcali_kur(2, 128);
        let b = pen
            .birimlere_bol(alloc::vec![0, 56, 64, 120, 128])
            .ok()
            .expect("birim kipi");
        (pix, b, yaz, src)
    }

    /// Karo parçaları yazılır; dört iş parçacığı ayrık birim pencerelerini eşzamanlı değiştirir; jeton
    /// geri dönünce yerinde yayınlanan kare, her birimin kendi işaretini taşır.
    #[test]
    fn birim_pencereleri_eszamanli_ayrik() {
        let (pix, b, yaz, src) = birimler_kur();
        let exp = src.data.clone();
        std::thread::scope(|sc| {
            for col in 0..2usize {
                let yaz = yaz.clone();
                let src = &src;
                sc.spawn(move || {
                    for sby in 0..2 {
                        yaz.yaz(sby, col, kaynak(src));
                    }
                });
            }
        });
        std::thread::scope(|sc| {
            for i in 0..4usize {
                let b = &b;
                sc.spawn(move || {
                    let mut w = b.al(i, i + 1);
                    for d in &mut w.data {
                        for x in d.iter_mut() {
                            *x = x.wrapping_add(1 + i as u8);
                        }
                    }
                });
            }
        });
        let mut pen = b.bitir();
        pen.yayinla(128);
        assert!(pix.is_done());
        let sinir = [0usize, 56, 64, 120, 128];
        for (p, e) in exp.iter().enumerate() {
            let ss = if p == 0 { 0 } else { 1 };
            let st = src.stride[p];
            let pl = pix.plane(p);
            let gorunur = (128 >> ss) * st;
            for i in 0..4 {
                let a = (sinir[i] >> ss) * st;
                let z = if i == 3 {
                    pl.len()
                } else {
                    (sinir[i + 1] >> ss) * st
                };
                // Kuyruk dolgusu (görünür satırların ötesi) denetlenmez.
                for k in a..z.min(gorunur) {
                    assert_eq!(pl[k], e[k].wrapping_add(1 + i as u8), "düzlem {p} bayt {k}");
                }
            }
        }
    }

    #[test]
    #[should_panic(expected = "başka pencerede")]
    fn birim_ikinci_pencere_reddedilir() {
        let (_pix, b, yaz, src) = birimler_kur();
        for sby in 0..2 {
            for c in 0..2 {
                yaz.yaz(sby, c, kaynak(&src));
            }
        }
        let w = b.al(0, 2);
        drop(b.al(2, 4));
        let _ = b.al(1, 3);
        drop(w);
    }

    #[test]
    fn birim_birakilinca_yeniden_alinir() {
        let (_pix, b, yaz, src) = birimler_kur();
        for sby in 0..2 {
            for c in 0..2 {
                yaz.yaz(sby, c, kaynak(&src));
            }
        }
        let w = b.al(1, 3);
        assert_eq!(w.row0, [56, 28, 28]);
        assert_eq!(w.data[0].len(), (120 - 56) * src.stride[0]);
        drop(w);
        let w = b.al(0, 4);
        assert_eq!(w.data[1].len(), src.data[1].len());
    }

    #[test]
    #[should_panic(expected = "tamamlanmadı")]
    fn birim_tamamlanmamis_satirda_reddedilir() {
        let (_pix, b, yaz, src) = birimler_kur();
        for c in 0..2 {
            yaz.yaz(0, c, kaynak(&src));
        }
        // SB satırı 0'ın birimleri hazır; `[56, 64)` yalnız satır 0'dandır.
        drop(b.al(0, 2));
        // `[64, 120)` satır 1'dendir: henüz gelmedi.
        let _ = b.al(2, 3);
    }

    #[test]
    fn birim_sinirlari_dogrulanir() {
        let (_pix, pen, _yaz, _src, _geo) = parcali_kur(2, 128);
        // Kroma 4:2:0'da tek satır sınırı hizasız.
        let pen = pen
            .birimlere_bol(alloc::vec![0, 55, 128])
            .err()
            .expect("hizasız");
        // Görünür yükseklikte bitmeli.
        let pen = pen
            .birimlere_bol(alloc::vec![0, 64, 120])
            .err()
            .expect("eksik");
        // Kesin artan.
        let pen = pen
            .birimlere_bol(alloc::vec![0, 64, 64, 128])
            .err()
            .expect("boş birim");
        assert!(pen.birimlere_bol(alloc::vec![0, 64, 128]).is_ok());
    }

    #[test]
    #[should_panic(expected = "yayınlanmış satıra")]
    fn pencere_yayinlanmis_satira_reddedilir() {
        let (_pix, mut pen, yaz, src, _geo) = parcali_kur(2, 128);
        for c in 0..2 {
            yaz.yaz(0, c, kaynak(&src));
        }
        pen.yayinla(56);
        let _ = pen.pencere_mut(8, 0);
    }

    #[test]
    #[should_panic(expected = "kesinleşmemiş satır yayınlanamaz")]
    fn yayin_tamamlanmamis_satirla_reddedilir() {
        let (_pix, mut pen, yaz, src, _geo) = parcali_kur(2, 128);
        for c in 0..2 {
            yaz.yaz(0, c, kaynak(&src));
        }
        pen.yayinla(100); // satır 1 gelmedi
    }

    #[test]
    fn ortusen_kolonlar_reddedilir() {
        let pix = Arc::new(PixShared::new(pic(256, 128), false));
        let w = pix.writer().unwrap();
        let st = pix.stride;
        let geo = ParcaGeo { sb_px: 64, sbh: 2 };
        let ortusen = alloc::vec![
            [(0, 130), (0, 65), (0, 65)],
            [(128, st[0]), (64, st[1]), (64, st[2])],
        ];
        assert!(w.parcali(geo, ortusen).is_err());
        let w = pix.writer();
        // Yazar ilk denemede geri döndü ve düşünce hata bayrağı kurulmadı (hâlâ alınmış jeton).
        assert!(w.is_none());
    }

    #[test]
    fn kapat_bekleyen_tuketiciyi_uyandirir() {
        let (_pix, pen, yaz, _src, _geo) = parcali_kur(2, 128);
        let iptal = AtomicBool::new(false);
        std::thread::scope(|sc| {
            let t = sc.spawn(|| pen.bekle(1, &iptal));
            std::thread::sleep(std::time::Duration::from_millis(20));
            yaz.kapat();
            assert_eq!(t.join().unwrap(), Err(Iptal));
        });
    }

    #[test]
    fn yazar_dusunce_parcali_kipte_bekleyen_hata_alir() {
        let (pix, pen, _yaz, _src, _geo) = parcali_kur(2, 128);
        drop(pen);
        let iptal = AtomicBool::new(false);
        assert_eq!(pix.wait_plane_rows(0, 10, &iptal), Err(Iptal));
    }

    #[test]
    fn tmvs_satir_ilerlemesi_ve_onek() {
        let stride = 16usize;
        let rows = 10usize;
        let v: Vec<TemporalBlock> = alloc::vec![TemporalBlock::default(); stride * rows];
        let t = Arc::new(TmvsShared::new_pending(v, stride));
        assert_eq!(t.total_len(), rows * stride);
        assert!(t.prefix().is_empty());
        let mut w = t.writer().unwrap();
        assert!(t.writer().is_none());
        let mk = |r0: usize, n: usize| -> Vec<TemporalBlock> {
            (0..n * stride)
                .map(|i| TemporalBlock {
                    mv: crate::decode::refmvs::Mv::ZERO,
                    ref_: ((r0 * stride + i) % 7 + 1) as u8,
                })
                .collect()
        };
        w.publish_rows(0, &mk(0, 4));
        assert_eq!(t.rows_ready(), 4);
        assert_eq!(t.prefix().len(), 4 * stride);
        assert_eq!(t.prefix()[5].ref_, 6);
        let iptal = AtomicBool::new(false);
        t.wait_rows(3, &iptal).unwrap();
        w.publish_rows(4, &mk(4, 6));
        assert!(t.is_done());
        assert_eq!(t.prefix().len(), rows * stride);
        assert_eq!(t.prefix()[9 * stride].ref_, ((9 * stride) % 7 + 1) as u8);
    }

    #[test]
    fn tmvs_yazar_dusunce_bekleyen_hata_alir() {
        let t = Arc::new(TmvsShared::new_pending(
            alloc::vec![TemporalBlock::default(); 8 * 4],
            8,
        ));
        let w = t.writer().unwrap();
        drop(w);
        assert_eq!(t.wait_rows(1, &AtomicBool::new(false)), Err(Iptal));
        assert!(t.prefix().is_empty());
    }

    #[test]
    fn late_bekler_yazilinca_uyanir_ve_hata_yayilir() {
        let l = Arc::new(Late::<u32>::empty());
        let iptal = Arc::new(AtomicBool::new(false));
        let (l2, i2) = (Arc::clone(&l), Arc::clone(&iptal));
        let t = std::thread::spawn(move || l2.get(&i2).map(|v| *v));
        std::thread::sleep(core::time::Duration::from_millis(10));
        l.set(7);
        assert_eq!(t.join().unwrap(), Ok(7));
        l.set(9);
        assert_eq!(*l.peek().unwrap(), 7, "ikinci yazım etkisiz");
        let f = Late::<u32>::empty();
        f.fail();
        assert_eq!(f.get(&iptal).map(|v| *v), Err(Iptal));
    }

    #[test]
    fn late_iptal_bayragi_beklemeyi_keser() {
        let l = Arc::new(Late::<u32>::empty());
        let iptal = Arc::new(AtomicBool::new(false));
        let (l2, i2) = (Arc::clone(&l), Arc::clone(&iptal));
        let t = std::thread::spawn(move || l2.get(&i2).map(|v| *v));
        std::thread::sleep(core::time::Duration::from_millis(10));
        iptal.store(true, Ordering::Release);
        l.uyandir();
        assert_eq!(t.join().unwrap(), Err(Iptal));
    }
}

/// `loom` protokol modeli: gerçek [`RowGate`]/[`Late`] kodu, `loom` ilkelleriyle, tüm
/// serileştirmelerde. "Veri" `Relaxed` bir atomiktir: `loom` happens-before'u modeller, yayınla
/// (Release) ile bekle (Acquire) arasındaki ilişki eksikse okuyucu bayat (0) değeri görebilir
/// ve kontrol düşer (`unsafe` gerektirmez; denetim betiği yalnız gerçek `unsafe` bloklarını sayar).
#[cfg(all(test, loom))]
mod loom_modeli {
    use super::*;
    use loom::sync::Arc as LArc;
    use loom::thread;

    struct Veri {
        hucre: [AtomicU32; 2],
        gate: RowGate,
    }

    #[test]
    fn yazar_yayinla_okuyucu_bekle_oku() {
        loom::model(|| {
            let v = LArc::new(Veri {
                hucre: [AtomicU32::new(0), AtomicU32::new(0)],
                gate: RowGate::new(0),
            });
            let v2 = LArc::clone(&v);
            let yazar = thread::spawn(move || {
                v2.hucre[0].store(11, Ordering::Relaxed);
                v2.gate.publish(1);
                v2.hucre[1].store(22, Ordering::Relaxed);
                v2.gate.publish(DONE);
            });
            let iptal = AtomicBool::new(false);
            v.gate.wait(1, &iptal).unwrap();
            assert_eq!(v.hucre[0].load(Ordering::Relaxed), 11);
            v.gate.wait(DONE, &iptal).unwrap();
            assert_eq!(v.hucre[1].load(Ordering::Relaxed), 22);
            yazar.join().unwrap();
        });
    }

    #[test]
    fn hata_bekleyeni_uyandirir() {
        loom::model(|| {
            let g = LArc::new(RowGate::new(0));
            let g2 = LArc::clone(&g);
            let t = thread::spawn(move || g2.fail());
            let iptal = AtomicBool::new(false);
            assert_eq!(g.wait(5, &iptal), Err(Iptal));
            t.join().unwrap();
        });
    }

    #[test]
    fn iptal_bayragi_ve_uyandir() {
        loom::model(|| {
            let g = LArc::new(RowGate::new(0));
            let iptal = LArc::new(AtomicBool::new(false));
            let (g2, i2) = (LArc::clone(&g), LArc::clone(&iptal));
            let t = thread::spawn(move || {
                i2.store(true, Ordering::Release);
                g2.uyandir();
            });
            assert_eq!(g.wait(5, &iptal), Err(Iptal));
            t.join().unwrap();
        });
    }

    /// Satır parçalı yazım protokolü: iki karo iş parçacığı (satır, sütun) parçalarını yazıp bitirir;
    /// tüketici `bekle` sonrası iki hücreyi de görür (Release/Acquire); aynı parça ikinci kez talep edilemez.
    #[test]
    fn satir_kapisi_parca_yaz_bekle_oku() {
        loom::model(|| {
            struct K {
                hucre: [AtomicU32; 2],
                kapi: SatirKapisi,
            }
            let k = LArc::new(K {
                hucre: [AtomicU32::new(0), AtomicU32::new(0)],
                kapi: SatirKapisi::new(1, 2),
            });
            let ts: alloc::vec::Vec<_> = (0..2usize)
                .map(|c| {
                    let k = LArc::clone(&k);
                    thread::spawn(move || {
                        assert!(k.kapi.talep_et(0, c));
                        k.hucre[c].store(10 + c as u32, Ordering::Relaxed);
                        k.kapi.bitir(0);
                    })
                })
                .collect();
            let iptal = AtomicBool::new(false);
            k.kapi.bekle(0, &iptal).unwrap();
            assert_eq!(k.hucre[0].load(Ordering::Relaxed), 10);
            assert_eq!(k.hucre[1].load(Ordering::Relaxed), 11);
            assert!(!k.kapi.talep_et(0, 0), "ikinci talep reddedilmeli");
            for t in ts {
                t.join().unwrap();
            }
        });
    }

    /// Birim talebi karşılıklı dışlamadır ve devirde yazımlar görünür: iki iş parçacığı örtüşen birim
    /// aralıklarını (`[0, 2)`, `[1, 3)`) talep eder; tutarken sayaca (Relaxed) ekler. İçeride aynı anda
    /// en çok bir tutucu olur, başarılı girişler kaybolmaz (bırakma Release → talep Acquire).
    #[test]
    fn birim_kilidi_karsilikli_dislama() {
        loom::model(|| {
            struct K {
                kilit: BirimKilidi,
                icerde: AtomicU32,
                sayac: AtomicU32,
                giris: AtomicU32,
            }
            let k = LArc::new(K {
                kilit: BirimKilidi::new(3),
                icerde: AtomicU32::new(0),
                sayac: AtomicU32::new(0),
                giris: AtomicU32::new(0),
            });
            let is = |k: &K, i0: usize| {
                if k.kilit.al(i0, i0 + 2) {
                    assert_eq!(k.icerde.fetch_add(1, Ordering::Relaxed), 0, "iki tutucu");
                    let v = k.sayac.load(Ordering::Relaxed);
                    k.sayac.store(v + 1, Ordering::Relaxed);
                    k.icerde.fetch_sub(1, Ordering::Relaxed);
                    k.giris.fetch_add(1, Ordering::Relaxed);
                    k.kilit.birak(i0, i0 + 2);
                }
            };
            let k2 = LArc::clone(&k);
            let t = thread::spawn(move || is(&k2, 1));
            is(&k, 0);
            t.join().unwrap();
            // Her iki taraf da bittikten sonra bütün birimler boştur.
            assert!(k.kilit.al(0, 3));
            assert_eq!(
                k.sayac.load(Ordering::Relaxed),
                k.giris.load(Ordering::Relaxed)
            );
        });
    }

    #[test]
    fn satir_kapisi_kapat_bekleyeni_uyandirir() {
        loom::model(|| {
            let kapi = LArc::new(SatirKapisi::new(2, 2));
            let k2 = LArc::clone(&kapi);
            let t = thread::spawn(move || k2.kapat());
            let iptal = AtomicBool::new(false);
            assert_eq!(kapi.bekle(1, &iptal), Err(Iptal));
            t.join().unwrap();
        });
    }

    #[test]
    fn late_yaz_bekle() {
        loom::model(|| {
            let l = LArc::new(Late::<u32>::empty());
            let l2 = LArc::clone(&l);
            let t = thread::spawn(move || l2.set(3));
            let iptal = AtomicBool::new(false);
            assert_eq!(*l.get(&iptal).unwrap(), 3);
            t.join().unwrap();
        });
    }
}
