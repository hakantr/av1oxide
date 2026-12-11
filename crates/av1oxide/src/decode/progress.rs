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
//!    (örtüşme yok) ve çağrı, `kos` döndüğünde (tüm parçalar bitince) yayın yapar.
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

use alloc::sync::Arc;
use alloc::vec::Vec;
use core::sync::atomic::AtomicPtr;

use crate::decode::intra::PicBuf;
use crate::decode::refmvs_tmvs::TemporalBlock;

// İptal bayrağı ve `writer_taken` çözücünün geri kalanıyla paylaşılan gerçek atomiklerdir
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
    m: Mutex<()>,
    cv: Condvar,
}

impl RowGate {
    pub(crate) fn new(rows: u32) -> Self {
        Self {
            rows: AtomicU32::new(rows),
            err: AtomicBool::new(false),
            m: Mutex::new(()),
            cv: Condvar::new(),
        }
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
        let _g = self.m.lock();
        self.cv.notify_all();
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
        // (3) hizalama/takma ad: `dst` `Vec<T>`'nin kendi işaretçisidir (hizalı); tek yazar jetonu (`&mut self`) eşzamanlı yazımı dışlar ve ham işaretçi kullanıldığından `&mut` oluşmaz.
        unsafe {
            core::ptr::copy_nonoverlapping(src.as_ptr(), dst.add(at), src.len());
        }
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
    pub(crate) ss_hor: usize,
    pub(crate) ss_ver: usize,
    alloc_w: usize,
    alloc_h: usize,
    planes: [ProgBuf<u8>; 3],
    gate: RowGate,
    writer_taken: AtomicBool,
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
            ss_hor,
            ss_ver,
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
            writer_taken: AtomicBool::new(false),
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
            ss_hor: self.ss_hor,
            ss_ver: self.ss_ver,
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
        if self.writer_taken.swap(true, Ordering::AcqRel) {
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

/// Paylaşılan 8×8 temporal MV ızgarası (ilerlemeli; sayaç 8×8 satır cinsindendir).
pub(crate) struct TmvsShared {
    stride: usize,
    /// Toplam 8×8 satır (`len / stride`); ızgara yoksa 0.
    rows: usize,
    buf: ProgBuf<TemporalBlock>,
    gate: RowGate,
    writer_taken: AtomicBool,
}

impl TmvsShared {
    /// Tamamlanmış ızgara (ya da ızgarasız kare: boş `Vec`).
    pub(crate) fn new_done(v: Vec<TemporalBlock>, stride: usize) -> Self {
        let rows = v.len().checked_div(stride).unwrap_or(0);
        Self {
            stride,
            rows,
            buf: ProgBuf::new(v),
            gate: RowGate::new(DONE),
            writer_taken: AtomicBool::new(false),
        }
    }

    /// Satır satır yazılacak ızgara (`len == stride * rows`; içerik yazılana dek okunamaz).
    /// Tahsissiz ızgara: `total_len` öğe, veri yalnız `publish_adopt` ile gelir.
    pub(crate) fn new_pending_deferred(total_len: usize, stride: usize) -> Self {
        Self {
            stride,
            rows: total_len.checked_div(stride).unwrap_or(0),
            buf: ProgBuf::new_deferred(total_len),
            gate: RowGate::new(0),
            writer_taken: AtomicBool::new(false),
        }
    }

    pub(crate) fn new_pending(v: Vec<TemporalBlock>, stride: usize) -> Self {
        let rows = v.len().checked_div(stride).unwrap_or(0);
        Self {
            stride,
            rows,
            buf: ProgBuf::new(v),
            gate: RowGate::new(0),
            writer_taken: AtomicBool::new(false),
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
            DONE => self.rows,
            r => (r as usize).min(self.rows),
        }
    }

    /// En az `rows` 8×8 satır kesinleşene dek bekler (`rows` toplamı aşarsa tamamını bekler).
    pub(crate) fn wait_rows(&self, rows: usize, cancelled: &AtomicBool) -> Result<(), Iptal> {
        let need = if rows >= self.rows {
            DONE
        } else {
            u32::try_from(rows).unwrap_or(DONE)
        };
        self.gate.wait(need, cancelled)
    }

    /// Kesinleşmiş önek (`rows_ready() * stride` öğe). Tamamlanmışsa tüm ızgara.
    pub(crate) fn prefix(&self) -> &[TemporalBlock] {
        let r = self.gate.load();
        let n = match r {
            DONE => self.buf.len,
            r => (r as usize).saturating_mul(self.stride).min(self.buf.len),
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
        if self.writer_taken.swap(true, Ordering::AcqRel) {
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
        self.t.rows
    }

    /// Hiç satır yayınlanmamışken tamamlanmış ızgarayı sıfır kopyayla benimser ve `DONE` yayınlar
    /// (eski tahsis `v`'ye geri döner; uzunluk eşit olmalıdır).
    pub(crate) fn publish_adopt(&mut self, v: &mut Vec<TemporalBlock>) {
        let t = &*self.t;
        assert_eq!(self.next, 0, "benimseme yalnız hiç satır yayınlanmamışken");
        t.buf.adopt(v);
        self.next = t.rows;
        t.gate.publish(DONE);
    }

    /// `row0 == published()` olmak üzere `src.len() / stride` satırı yazar ve yayınlar. Son satır
    /// yazılınca ızgara `DONE` olur.
    pub(crate) fn publish_rows(&mut self, row0: usize, src: &[TemporalBlock]) {
        let t = &*self.t;
        assert_eq!(row0, self.next, "tmvs satırları sırayla yayınlanmalı");
        assert!(
            t.stride != 0 && src.len().is_multiple_of(t.stride),
            "tmvs parçası tam satırlardan oluşmalı"
        );
        let n = src.len() / t.stride;
        assert!(row0 + n <= t.rows, "tmvs satır sınırı aşıldı");
        t.buf.write(row0 * t.stride, src);
        self.next = row0 + n;
        t.gate.publish(if self.next >= t.rows {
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
