//! Tahsis bütçesi defteri (BLK-07, P38 / GUV-09).
//!
//! [`Config::allocation_limit`](crate::api::Config::allocation_limit) çözücünün
//! **canlı büyük ayırmalarının** toplamına uygulanır. Defter iki parçadan
//! oluşur:
//!
//! - **taban:** kare dışında yaşayan ayırmalar — referans yuvaları (benzersiz
//!   kareler), çıktı kuyruğu, bekleyen tile verisi ve tanılama kuyrukları.
//!   Çözücü bunları her denetim noktasında gerçek uzunluklardan yeniden sayar
//!   (`Decoder::kalici_bayt`).
//! - **kare içi:** çözme sırasında ayrılan kare/tile/blok tamponları ve filtre
//!   tamponları. Kare boyunca yaşayanlar [`Butce::vec`] ile eklenir; bir işlev
//!   içinde açılıp kapanan geçici tamponlar [`Butce::gecici`] ile alınır ve
//!   düşürülünce defterden çıkar.
//!
//! Her ayırmadan **önce** `canlı + istenen ≤ sınır` denetlenir; aşımda
//! [`Error::BudgetExceeded`] döner ve ayırma yapılmaz. Bütçe içindeki ayırma
//! da düşebilirdir (`try_reserve_exact`): ayırıcı başarısız olursa
//! [`Error::AllocationFailed`] döner, panik/abort yoktur. Doldurma değeri
//! `vec![değer; n]` ile aynıdır (sıfır doldurma anlamı korunur).
//!
//! Sayılmayan küçük yapılar (başlıklar, CDF kopyaları yığında, tanılama
//! izleri, DSP içi sabit ara tamponlar) `docs/baseline/kaynak-siniri.md`'de
//! üst sınırlarıyla listelenir.

#![forbid(unsafe_code)]

use crate::error::{Error, Result, SizeStage};
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::ops::{Deref, DerefMut};
use core::sync::atomic::{AtomicUsize, Ordering};
use crossbeam_utils::{Backoff, CachePadded};

/// Kare rezervasyonunun (`U`) aşıldığı ayırma sayısı (süreç boyunca; test ve tanılama).
static KARE_ASIM: AtomicUsize = AtomicUsize::new(0);

/// Kare rezervasyonu (`U`) aşım sayacı: formül yeterliyse `0` kalır.
pub(crate) fn kare_butce_asimlari() -> usize {
    KARE_ASIM.load(Ordering::Relaxed)
}

/// Canlı ayırma defteri (atomik sayaçlarla iş parçacıkları arasında `&Butce` veya `Arc<Butce>` ile paylaşılır; BLK-08).
#[derive(Debug)]
pub(crate) struct Butce {
    sinir: Option<usize>,
    canli: CachePadded<AtomicUsize>,
    tepe: AtomicUsize,
    taban: AtomicUsize,
    ust: Option<Arc<Butce>>,
    /// Kare rezervasyon kipi (`Some`): kök defterde bu kare için `rez` bayt önceden ayrılmıştır;
    /// kare içi ayırma/bırakma rezervasyon içinde kök deftere yansımaz, yalnız aşan kısım yansır.
    rez: Option<AtomicUsize>,
}

/// Paylaşılan kök `Arc<Butce>` üzerinde tutulan ve düşürüldüğünde (`Drop`)
/// `bayt` miktarını otomatik olarak serbest bırakan RAII bütçe bekçisi (`F7b`).
#[derive(Debug)]
pub(crate) struct ButceTutucu {
    ust: Arc<Butce>,
    bayt: usize,
}

impl ButceTutucu {
    /// `0` bayt tutan boş bekçi oluşturur.
    pub(crate) fn bos(ust: &Arc<Butce>) -> Self {
        Self {
            ust: Arc::clone(ust),
            bayt: 0,
        }
    }

    /// Bekçiye ek `ek_bayt` bütçe ayırıp ekler; aşımda mevcut durum değişmez.
    pub(crate) fn ekle(&mut self, ek_bayt: usize) -> Result<()> {
        if ek_bayt > 0 {
            self.ust.ayir(ek_bayt)?;
            self.bayt = self.bayt.saturating_add(ek_bayt);
        }
        Ok(())
    }

    /// Bekçiden `dusulen` baytı serbest bırakır.
    pub(crate) fn dusur(&mut self, dusulen: usize) {
        let d = dusulen.min(self.bayt);
        if d > 0 {
            self.bayt -= d;
            self.ust.birak(d);
        }
    }

    /// Aynı kök `Arc<Butce>` üzerindeki başka bir bekçinin sahipliğini devralır.
    pub(crate) fn birlestir(&mut self, mut diger: Self) {
        if Arc::ptr_eq(&self.ust, &diger.ust) {
            self.bayt = self.bayt.saturating_add(diger.bayt);
            diger.bayt = 0;
        }
    }

    /// Bu bekçinin şu an tuttuğu bayt miktarı.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) const fn bayt(&self) -> usize {
        self.bayt
    }

    /// `ArcInner<ButceTutucu>` yığın maliyetini tahsisten **önce** bekçiye ekleyip
    /// `Arc<ButceTutucu>` içine sarar; bekçi düşürüldüğünde `Arc` maliyeti de iade edilir.
    #[cfg_attr(not(feature = "std"), allow(dead_code))]
    pub(crate) fn into_arc(mut self) -> Result<Arc<Self>> {
        self.ekle(arc_alloc_bytes::<Self>())?;
        Ok(Arc::new(self))
    }
}

/// `Arc::new(val)` çağrısının yığında ayırdığı `ArcInner<T>` bayt boyutu.
#[inline]
pub(crate) const fn arc_alloc_bytes<T>() -> usize {
    let align = if core::mem::align_of::<T>() > core::mem::align_of::<usize>() {
        core::mem::align_of::<T>()
    } else {
        core::mem::align_of::<usize>()
    };
    let two_usize = 2 * core::mem::size_of::<usize>();
    let data_offset = if align > two_usize { align } else { two_usize };
    let raw = data_offset.saturating_add(core::mem::size_of::<T>());
    raw.saturating_add(align - 1) & !(align - 1)
}

impl Drop for ButceTutucu {
    fn drop(&mut self) {
        if self.bayt > 0 {
            self.ust.birak(self.bayt);
        }
    }
}

impl Drop for Butce {
    fn drop(&mut self) {
        if let Some(ref ust) = self.ust {
            // ORDERING: Alt defterin ömrü bittiğinde üzerinde kalan kare-içi
            // canlı baytları üst (paylaşılan boru hattı) defterinden düşer.
            let kalan = self.canli.swap(0, Ordering::Acquire);
            let katki = self
                .rez
                .as_ref()
                .map_or(kalan, |r| kalan.max(r.load(Ordering::Acquire)));
            if katki > 0 {
                ust.birak(katki);
            }
        }
    }
}

impl Butce {
    /// `taban` bayt canlıyken yeni defter.
    pub(crate) fn yeni(sinir: Option<usize>, taban: usize) -> Self {
        Self {
            sinir,
            canli: CachePadded::new(AtomicUsize::new(taban)),
            tepe: AtomicUsize::new(0),
            taban: AtomicUsize::new(taban),
            ust: None,
            rez: None,
        }
    }

    /// Kök `Arc<Butce>` öz-maliyetini (`ArcInner<Butce>`) ve `ek_taban` baytını
    /// yığın tahsisinden **önce** `sinir` ile karşılaştırarak yeni `Arc<Butce>` oluşturur.
    #[allow(dead_code)]
    pub(crate) fn yeni_arc(sinir: Option<usize>, ek_taban: usize) -> Result<Arc<Self>> {
        let arc_bytes = arc_alloc_bytes::<Self>();
        let toplam = arc_bytes.checked_add(ek_taban).ok_or(Error::SizeOverflow {
            stage: SizeStage::TotalAllocation,
            lhs: arc_bytes,
            rhs: ek_taban,
        })?;
        if let Some(lim) = sinir
            && toplam > lim
        {
            return Err(Error::BudgetExceeded {
                requested: toplam,
                limit: lim,
            });
        }
        let b = Self::yeni(sinir, toplam);
        b.tepe.store(toplam, Ordering::Relaxed);
        Ok(Arc::new(b))
    }

    /// Paylaşılan `ust` boru hattı defterine bağlı kare-içi alt defter oluşturur (`F7b`).
    ///
    /// Alt defter üzerinden yapılan tüm `ayir`/`birak` çağrıları atomik olarak
    /// hem alt deftere hem `ust` deftere yansır; alt defter düşürüldüğünde
    /// (`Drop`) `devret` ile aktarılmamış tüm kare-içi geçici baytlar `ust`
    /// defterden otomatik olarak düşülür.
    pub(crate) fn alt_defter(ust: &Arc<Self>) -> Self {
        Self {
            sinir: ust.sinir,
            canli: CachePadded::new(AtomicUsize::new(0)),
            tepe: AtomicUsize::new(0),
            taban: AtomicUsize::new(0),
            ust: Some(Arc::clone(ust)),
            rez: None,
        }
    }

    /// Kare rezervasyonlu alt defter: `tutucu`nun kök defterde ayırdığı `U` bayt bu karenin
    /// rezervasyonudur (gönderimde, kök defter üzerinde belirlenimli sırada ayrılmıştır). Kare içi
    /// ayırmalar `U` içinde kök deftere yansımaz; kök defterin katkısı her an `max(canlı, U)`dur.
    /// Aşan kısım kök deftere taşar (sınır asla delinmez) ve [`kare_butce_asimlari`] sayacı artar.
    pub(crate) fn kare_defteri(mut tutucu: ButceTutucu) -> Self {
        let u = core::mem::take(&mut tutucu.bayt);
        let ust = Arc::clone(&tutucu.ust);
        Self {
            sinir: ust.sinir,
            canli: CachePadded::new(AtomicUsize::new(0)),
            tepe: AtomicUsize::new(0),
            taban: AtomicUsize::new(0),
            ust: Some(ust),
            rez: Some(AtomicUsize::new(u)),
        }
    }

    /// `ust` defterine `ek_taban` baytlık geçici taban ekleyerek alt defter oluşturur.
    ///
    /// Alt defter düşürüldüğünde `ek_taban` dâhil tüm kalan baytlar `ust` deftere iade edilir.
    pub(crate) fn alt_defter_tabanla(ust: &Arc<Self>, ek_taban: usize) -> Self {
        if ek_taban > 0 {
            ust.ekle_taban(ek_taban);
        }
        Self {
            sinir: ust.sinir,
            canli: CachePadded::new(AtomicUsize::new(ek_taban)),
            tepe: AtomicUsize::new(ek_taban),
            taban: AtomicUsize::new(0),
            ust: Some(Arc::clone(ust)),
            rez: None,
        }
    }

    /// `fark` baytlık taban artışını bu deftere ve varsa üst defter zincirine atomik ekler.
    fn ekle_taban(&self, fark: usize) {
        if fark == 0 {
            return;
        }
        if let Some(ref ust) = self.ust {
            ust.ekle_taban(fark);
            // ORDERING: Taban artışını canlı toplama atomik ekler. Alt defterin tepesi tutulmaz
            // ([`Butce::tepe`] köke devreder).
            self.canli.fetch_add(fark, Ordering::AcqRel);
            return;
        }
        // ORDERING: Taban artışını canlı toplama atomik ekler.
        let yeni_canli = self
            .canli
            .fetch_add(fark, Ordering::AcqRel)
            .saturating_add(fark);
        self.tepe.fetch_max(yeni_canli, Ordering::Relaxed);
    }

    /// Kök defterin kalıcı taban baytını (`Decoder::kalici_bayt`) günceller (`F7b`).
    pub(crate) fn taban_guncelle(&self, yeni_taban: usize) {
        // ORDERING: Ana iş parçacığı tarafından kalıcı referans/çıktı kuyruğu
        // değiştiğinde çağrılır.
        let eski = self.taban.swap(yeni_taban, Ordering::AcqRel);
        if yeni_taban > eski {
            self.ekle_taban(yeni_taban - eski);
        } else if eski > yeni_taban {
            self.birak(eski - yeni_taban);
        }
    }

    /// Uçuş görevinden kalıcı referans/çıktı kuyruğuna devredilen [`ButceTutucu`]
    /// bekçilerini ve yeni kalıcı tabanı (`yeni_taban`) tek bir net fark olarak
    /// uygular; böylece `canli` sayacında anlık çukur veya çift sayım tepesi oluşmaz.
    pub(crate) fn taban_guncelle_ve_tutuculari_birak(
        &self,
        yeni_taban: usize,
        mut tutucular: Vec<ButceTutucu>,
    ) {
        let mut birakilan = 0usize;
        for t in &mut tutucular {
            birakilan = birakilan.saturating_add(t.bayt);
            t.bayt = 0;
        }
        drop(tutucular);
        let eski = self.taban.swap(yeni_taban, Ordering::AcqRel);
        let artis = yeni_taban.saturating_sub(eski);
        let azalis = eski.saturating_sub(yeni_taban).saturating_add(birakilan);
        if artis > azalis {
            self.ekle_taban(artis - azalis);
        } else if azalis > artis {
            self.birak(azalis - artis);
        }
    }

    /// Defterin üst sınırı (bayt).
    #[inline]
    pub(crate) fn sinir(&self) -> Option<usize> {
        if let Some(ref ust) = self.ust {
            ust.sinir()
        } else {
            self.sinir
        }
    }

    /// Etkin sınır altında şu an kalan kullanılabilir bayt (`None` = sınırsız).
    #[cfg(feature = "std")]
    #[inline]
    pub(crate) fn kalan(&self) -> Option<usize> {
        if let Some(ref ust) = self.ust {
            ust.kalan()
        } else {
            self.sinir
                .map(|lim| lim.saturating_sub(self.canli.load(Ordering::Acquire)))
        }
    }

    /// Kök `ust` defterinde `bayt` ayırıp RAII [`ButceTutucu`] döndürür.
    pub(crate) fn tut(ust: &Arc<Self>, bayt: usize) -> Result<ButceTutucu> {
        if bayt > 0 {
            ust.ayir(bayt)?;
        }
        Ok(ButceTutucu {
            ust: Arc::clone(ust),
            bayt,
        })
    }

    /// Alt defterde zaten ayrılmış olan `bayt` miktarının sahipliğini (`ust`
    /// üzerinde yeniden ayırma/bırakma yapmadan) [`ButceTutucu`]'ya devreder.
    pub(crate) fn devret(&self, bayt: usize) -> Option<ButceTutucu> {
        let ust = self.ust.as_ref()?;
        let backoff = Backoff::new();
        let mut canli = self.canli.load(Ordering::Relaxed);
        let aktarilan = loop {
            let a = bayt.min(canli);
            let yeni = canli - a;
            match self
                .canli
                .compare_exchange_weak(canli, yeni, Ordering::AcqRel, Ordering::Relaxed)
            {
                Ok(_) => break a,
                Err(guncel) => {
                    canli = guncel;
                    backoff.spin();
                }
            }
        };
        if let Some(ref rez) = self.rez {
            // Kök katkısı değişmez: devredilen bayt rezervasyondan düşer (`max(canlı, U)` korunur).
            let r = rez.load(Ordering::Acquire);
            rez.store(r.saturating_sub(aktarilan), Ordering::Release);
        }
        Some(ButceTutucu {
            ust: Arc::clone(ust),
            bayt: aktarilan,
        })
    }

    /// Rezervasyonlu kare defterini bitirir: kök katkısı `max(canlı, kalan U)` serbest bırakılmaz,
    /// çağıran bekçiye (kare emekliye ayrılana dek) devredilir. Böylece kök defter, işçinin bitiş
    /// zamanından bağımsız olarak karenin devrine kadar aynı baytı sayar.
    pub(crate) fn kare_bitir(self) -> Option<ButceTutucu> {
        let rez = self.rez.as_ref()?;
        let ust = self.ust.as_ref()?;
        let kalan = self.canli.swap(0, Ordering::AcqRel);
        let katki = kalan.max(rez.swap(0, Ordering::AcqRel));
        Some(ButceTutucu {
            ust: Arc::clone(ust),
            bayt: katki,
        })
    }

    /// Sınırsız, boş defter (birim testleri; görev grafiğinin görev içi ölçüm defteri).
    #[cfg(any(test, all(feature = "std", not(target_arch = "wasm32"))))]
    pub(crate) fn sinirsiz() -> Self {
        Self::yeni(None, 0)
    }

    /// Bağlı olduğu boru hattı defterinin (alt defter değilse kendisinin) canlı baytı: kalıcı
    /// taban + uçuştaki karelerin kare içi tamponları (görev grafiğinin bellek kısması).
    #[cfg(all(feature = "std", not(target_arch = "wasm32")))]
    pub(crate) fn ust_canli(&self) -> usize {
        self.ust
            .as_ref()
            .map_or_else(|| self.canli(), |u| u.canli())
    }

    /// Şu an sayılan canlı bayt.
    pub(crate) fn canli(&self) -> usize {
        // ORDERING: Önceki `ayir`/`birak` atomik yazımlarının
        // en son değerini aynı atomik değişken üzerinde okur.
        self.canli.load(Ordering::Acquire)
    }

    /// Başarılı denetimlerde görülen en büyük `canlı + istenen` bayt: bu
    /// defterle aynı ayırma dizisini geçiren en küçük sınır.
    pub(crate) fn tepe(&self) -> usize {
        if let Some(ref ust) = self.ust {
            return ust.tepe();
        }
        // ORDERING: Bariyer sonrası `Decoder::tepe_kat` okumasında tüm işçi
        // `fetch_max(..., Relaxed)` güncellemelerinin birleşik sonucunu okur.
        self.tepe.load(Ordering::Acquire)
    }

    /// `bayt` kadar yeni ayırmayı denetleyip deftere yazar.
    ///
    /// # Hatalar
    ///
    /// [`Error::BudgetExceeded`]: `canlı + bayt` sınırı aşıyor;
    /// [`Error::SizeOverflow`]: toplam `usize` aralığını aşıyor.
    pub(crate) fn ayir(&self, bayt: usize) -> Result<()> {
        if let Some(ref rez) = self.rez {
            return self.ayir_rezervli(bayt, rez.load(Ordering::Acquire));
        }
        if let Some(ref ust) = self.ust {
            ust.ayir(bayt)?;
            // Alt defter: sınır ve tepe kökte denetlenir/tutulur ([`Butce::tepe`] köke devreder);
            // burada yalnız `Drop`ta köke iade edilecek kare içi canlı toplam güncellenir. Alt
            // defterin canlısı kökünkünü aşamaz (kök her ayırmayı içerir), taşma denetimi savunmadır.
            // ORDERING: CAS yolundaki başarılı `compare_exchange_weak` ile aynı (`AcqRel`).
            let onceki = self.canli.fetch_add(bayt, Ordering::AcqRel);
            if onceki.checked_add(bayt).is_none() {
                self.canli.fetch_sub(bayt, Ordering::AcqRel);
                ust.birak(bayt);
                return Err(Error::SizeOverflow {
                    stage: SizeStage::TotalAllocation,
                    lhs: onceki,
                    rhs: bayt,
                });
            }
            return Ok(());
        }
        // ORDERING: CAS döngüsünün başlangıç okuması; doğrulama CAS adımında
        // atomik olarak yapılır.
        let backoff = Backoff::new();
        let mut canli = self.canli.load(Ordering::Relaxed);
        loop {
            let Some(istenen) = canli.checked_add(bayt) else {
                if let Some(ref ust) = self.ust {
                    ust.birak(bayt);
                }
                return Err(Error::SizeOverflow {
                    stage: SizeStage::TotalAllocation,
                    lhs: canli,
                    rhs: bayt,
                });
            };
            if self.ust.is_none()
                && let Some(sinir) = self.sinir
                && istenen > sinir
            {
                return Err(Error::BudgetExceeded {
                    requested: istenen,
                    limit: sinir,
                });
            }
            // ORDERING: Başarılı `compare_exchange_weak` diğer iş parçacıklarının
            // önceki `birak` (`Release`) işlemlerini görür ve yeni canlı toplamı
            // yayınlar (`AcqRel`), böylece `canli <= sinir` değişmezi hiçbir
            // yarışta delinmez (ADR-0004 §4, BLK-08).
            match self.canli.compare_exchange_weak(
                canli,
                istenen,
                Ordering::AcqRel,
                Ordering::Relaxed,
            ) {
                Ok(_) => {
                    // ORDERING: `tepe` monoton artan bir istatistiktir;
                    // `fetch_max` atomik olarak en büyük `istenen` değerini korur.
                    // `tepe` yalnız arttığından `istenen <= tepe` iken `fetch_max`
                    // etkisizdir; atlanması paylaşılan defterde (ör. paralel grid
                    // karoları) gereksiz okuma-değiştirme-yazma trafiğini önler.
                    if istenen > self.tepe.load(Ordering::Relaxed) {
                        self.tepe.fetch_max(istenen, Ordering::Relaxed);
                    }
                    return Ok(());
                }
                Err(guncel) => {
                    canli = guncel;
                    backoff.spin();
                }
            }
        }
    }

    /// Rezervasyon kipinde ayırma: yerel sayaç artar; kök deftere yalnız `max(canlı, U)` artışı
    /// yansır (rezervasyon içinde sıfır).
    fn ayir_rezervli(&self, bayt: usize, rez: usize) -> Result<()> {
        let Some(ust) = self.ust.as_ref() else {
            return Ok(());
        };
        let backoff = Backoff::new();
        let mut canli = self.canli.load(Ordering::Relaxed);
        let istenen = loop {
            let Some(istenen) = canli.checked_add(bayt) else {
                return Err(Error::SizeOverflow {
                    stage: SizeStage::TotalAllocation,
                    lhs: canli,
                    rhs: bayt,
                });
            };
            match self.canli.compare_exchange_weak(
                canli,
                istenen,
                Ordering::AcqRel,
                Ordering::Relaxed,
            ) {
                Ok(_) => break istenen,
                Err(guncel) => {
                    canli = guncel;
                    backoff.spin();
                }
            }
        };
        let delta = istenen.max(rez) - canli.max(rez);
        if delta > 0 {
            if let Err(e) = ust.ayir(delta) {
                self.canli.fetch_sub(bayt, Ordering::AcqRel);
                return Err(e);
            }
            KARE_ASIM.fetch_add(1, Ordering::Relaxed);
            debug_assert!(
                false,
                "kare rezervasyonu (U) aşıldı: canlı {istenen} > U {rez}"
            );
        }
        // Rezervasyonlu defter her zaman alt defterdir: tepesi tutulmaz ([`Butce::tepe`] köke devreder).
        Ok(())
    }

    /// Daha önce [`Butce::ayir`] ile yazılmış `bayt`'ı defterden düşer.
    pub(crate) fn birak(&self, bayt: usize) {
        if let Some(ref rez) = self.rez {
            let rez = rez.load(Ordering::Acquire);
            let backoff = Backoff::new();
            let mut canli = self.canli.load(Ordering::Relaxed);
            let (eski, yeni) = loop {
                let yeni = canli - bayt.min(canli);
                match self.canli.compare_exchange_weak(
                    canli,
                    yeni,
                    Ordering::Release,
                    Ordering::Relaxed,
                ) {
                    Ok(_) => break (canli, yeni),
                    Err(guncel) => {
                        canli = guncel;
                        backoff.spin();
                    }
                }
            };
            let delta = eski.max(rez) - yeni.max(rez);
            if delta > 0
                && let Some(ref ust) = self.ust
            {
                ust.birak(delta);
            }
            return;
        }
        // ORDERING: Bırakılan bütçenin sonraki `ayir` CAS okumalarına
        // görünür olmasını sağlar (`Release`).
        let backoff = Backoff::new();
        let mut canli = self.canli.load(Ordering::Relaxed);
        let dusulen = loop {
            let d = bayt.min(canli);
            let yeni = canli - d;
            match self.canli.compare_exchange_weak(
                canli,
                yeni,
                Ordering::Release,
                Ordering::Relaxed,
            ) {
                Ok(_) => break d,
                Err(guncel) => {
                    canli = guncel;
                    backoff.spin();
                }
            }
        };
        if let Some(ref ust) = self.ust
            && dusulen > 0
        {
            ust.birak(dusulen);
        }
    }

    /// Defterde etkin bir bütçe sınırı (`Config::allocation_limit`) var mı?
    #[inline]
    pub(crate) const fn has_limit(&self) -> bool {
        self.sinir.is_some()
    }

    /// `n` öğelik, `deger` ile dolu vektör (`vec![deger; n]` eşdeğeri);
    /// defterde kalır (kare boyunca yaşayan tamponlar).
    #[allow(dead_code)]
    pub(crate) fn vec<T: Clone>(&self, n: usize, deger: T) -> Result<Vec<T>> {
        let bayt = dizi_bayti::<T>(n)?;
        self.ayir(bayt)?;
        dolu_vec(n, deger).inspect_err(|_| self.birak(bayt))
    }

    /// `old` vektörünün kapasitesi `[n, 2*n]` aralığındaysa (ve `allocation_limit`
    /// kapalıysa) belleği işletim sistemine geri vermeden `deger` ile sıfırlayıp
    /// yeniden kullanır; aksi hâlde `old` düşürülüp yeni `Vec<T>` ayrılır.
    pub(crate) fn reuse_vec<T: Clone>(&self, old: Vec<T>, n: usize, deger: T) -> Result<Vec<T>> {
        let bayt = dizi_bayti::<T>(n)?;
        self.ayir(bayt)?;
        self.reuse_vec_kayitsiz(old, n, deger)
            .inspect_err(|_| self.birak(bayt))
    }

    /// [`Self::reuse_vec`]in defter kaydı yapmayan gövdesi: yalnız [`Self::toplu`] içinde,
    /// baytları önceden kaydedilmiş tamponlar için.
    pub(crate) fn reuse_vec_kayitsiz<T: Clone>(
        &self,
        mut old: Vec<T>,
        n: usize,
        deger: T,
    ) -> Result<Vec<T>> {
        if n == 0 {
            drop(old);
            return Ok(Vec::new());
        }
        if !self.has_limit() && old.capacity() >= n && old.capacity() <= n.saturating_mul(2) {
            if old.len() == n {
                old.fill(deger);
            } else {
                old.clear();
                old.resize(n, deger);
            }
            Ok(old)
        } else {
            drop(old);
            dolu_vec(n, deger)
        }
    }

    /// Bir kurucunun bütün tamponlarının defter kaydı tek işlemde: `parcalar` tamponların
    /// kurulum sırasındaki [`dizi_bayti`] sonuçlarıdır; toplamları önce kaydedilir, `f`
    /// başarısızsa tamamı geri bırakılır. `f` tamponları `*_kayitsiz` biçimleriyle kurar. Tampon
    /// başına kayıt (bir ya da iki kilitli atomik işlem) kurucu başına bire iner.
    ///
    /// Başarıda defterin son durumu ve tepesi tampon başına kayıtla aynıdır. Toplu kayıt
    /// başarısızsa (sınır, taşma ya da bir parçanın boyut hatası) kayıt [`Self::sirayla_kaydet`]
    /// ile tampon tampon yinelenir: dönen hata (`BudgetExceeded::requested` dahil), hatadan önceki
    /// tepe ve hata sırası tampon başına kayıtla birebir aynıdır.
    pub(crate) fn toplu<R>(
        &self,
        parcalar: &[Result<usize>],
        f: impl FnOnce() -> Result<R>,
    ) -> Result<R> {
        let mut toplam = Some(0usize);
        for p in parcalar {
            toplam = match (toplam, p) {
                (Some(t), Ok(b)) => t.checked_add(*b),
                _ => None,
            };
        }
        let kayitli = match toplam {
            Some(t) if self.ayir(t).is_ok() => t,
            _ => self.sirayla_kaydet(parcalar)?,
        };
        f().inspect_err(|_| self.birak(kayitli))
    }

    /// [`Self::toplu`]in hata yolu: parçalar tampon başına kayıttaki sırayla tek tek kaydedilir;
    /// ilk hatada o ana kadarki kayıt bırakılıp hata döner. Hepsi kaydedilirse (eşzamanlı bir
    /// `birak` arada yer açtıysa) kaydedilen toplam döner ve kurulum sürer.
    #[cold]
    #[inline(never)]
    fn sirayla_kaydet(&self, parcalar: &[Result<usize>]) -> Result<usize> {
        let mut kayitli = 0usize;
        for p in parcalar {
            let sonuc = match p {
                Ok(b) => self.ayir(*b).map(|()| *b),
                Err(e) => Err(e.clone()),
            };
            match sonuc {
                // Her parça defterde kayıtlıdır; toplamları canlı sayacı aşamaz.
                Ok(b) => kayitli = kayitli.saturating_add(b),
                Err(e) => {
                    self.birak(kayitli);
                    return Err(e);
                }
            }
        }
        Ok(kayitli)
    }

    /// [`Self::reuse_vec`] gibi, ama kapasite uygunsa eski içerik **korunur**:
    /// yalnız eksik kuyruk `deger` ile doldurulur (taze ayırma tümüyle
    /// `deger`'dir). Çağıran, okuduğu her öğeyi bu kullanımda önce yazmalıdır.
    pub(crate) fn reuse_vec_kirli<T: Clone>(
        &self,
        old: Vec<T>,
        n: usize,
        deger: T,
    ) -> Result<Vec<T>> {
        let bayt = dizi_bayti::<T>(n)?;
        self.ayir(bayt)?;
        self.reuse_vec_kirli_kayitsiz(old, n, deger)
            .inspect_err(|_| self.birak(bayt))
    }

    /// [`Self::reuse_vec_kirli`]nin defter kaydı yapmayan gövdesi ([`Self::toplu`] içinde).
    pub(crate) fn reuse_vec_kirli_kayitsiz<T: Clone>(
        &self,
        mut old: Vec<T>,
        n: usize,
        deger: T,
    ) -> Result<Vec<T>> {
        if n == 0 {
            drop(old);
            return Ok(Vec::new());
        }
        if !self.has_limit() && old.capacity() >= n && old.capacity() <= n.saturating_mul(2) {
            if old.len() >= n {
                old.truncate(n);
            } else {
                old.resize(n, deger);
            }
            Ok(old)
        } else {
            drop(old);
            dolu_vec(n, deger)
        }
    }

    /// `old` vektörünün kapasitesi `[n, 2*n]` aralığındaysa (`allocation_limit`
    /// kapalıyken) içeriği sıfırlamadan `n` uzunluğa getirip geri döndürür
    /// (`(_, true)`; kısa tamponda yalnız eksik kuyruk sıfırlanır). Aksi hâlde sıfır dolu taze vektör döner
    /// (`(_, false)`).
    ///
    /// Yalnızca çağıranın etkin alanın tamamını üzerine yazacağı ve hizalama/kuyruk
    /// dolgusunu ayrıca temizleyeceği durumlar içindir (`5.C.1`).
    ///
    /// Defter kaydı yapmaz: yalnız [`Self::toplu`] içinde, baytları önceden kaydedilmiş tampon için.
    pub(crate) fn reuse_vec_dirty_kayitsiz<T: bytemuck::Zeroable + Clone>(
        &self,
        mut old: Vec<T>,
        n: usize,
    ) -> Result<(Vec<T>, bool)> {
        if n == 0 {
            drop(old);
            return Ok((Vec::new(), false));
        }
        if !self.has_limit() && old.capacity() >= n && old.capacity() <= n.saturating_mul(2) {
            // Kısa tampon (ör. çıktı karesine kısaltılmış) yalnız eksik kuyruğu
            // sıfırlanarak uzatılır; kapasite yeterli olduğundan yeniden ayırma yok.
            if old.len() >= n {
                old.truncate(n);
            } else {
                old.resize(n, T::zeroed());
            }
            Ok((old, true))
        } else {
            drop(old);
            Ok((zeroed_vec(n)?, false))
        }
    }

    /// Dilimin düşebilir kopyası (`to_vec` eşdeğeri); defterde kalır.
    pub(crate) fn kopya<T: Clone>(&self, kaynak: &[T]) -> Result<Vec<T>> {
        let bayt = dizi_bayti::<T>(kaynak.len())?;
        self.ayir(bayt)?;
        kopya_vec(kaynak).inspect_err(|_| self.birak(bayt))
    }

    /// `old` vektörünün kapasitesi `[kaynak.len(), 2*kaynak.len()]` aralığındaysa
    /// belleği işletim sistemine geri vermeden `kaynak` dilimini kopyalar; aksi
    /// hâlde `old` düşürülüp yeni `Vec<T>` ayrılır.
    pub(crate) fn reuse_kopya<T: Clone>(&self, mut old: Vec<T>, kaynak: &[T]) -> Result<Vec<T>> {
        let n = kaynak.len();
        let bayt = dizi_bayti::<T>(n)?;
        self.ayir(bayt)?;
        if n == 0 {
            drop(old);
            return Ok(Vec::new());
        }
        if !self.has_limit() && old.capacity() >= n && old.capacity() <= n.saturating_mul(2) {
            old.clear();
            old.extend_from_slice(kaynak);
            Ok(old)
        } else {
            drop(old);
            kopya_vec(kaynak).inspect_err(|_| self.birak(bayt))
        }
    }

    /// `n` öğe kapasiteli boş vektör (`Vec::with_capacity` eşdeğeri);
    /// kapasite defterde kalır.
    pub(crate) fn kapasite<T>(&self, n: usize) -> Result<Vec<T>> {
        let bayt = dizi_bayti::<T>(n)?;
        self.ayir(bayt)?;
        let mut v = Vec::new();
        if v.try_reserve_exact(n).is_err() {
            self.birak(bayt);
            return Err(Error::AllocationFailed { requested: bayt });
        }
        Ok(v)
    }

    /// İşlev içi geçici tampon: düşürülünce defterden çıkar.
    pub(crate) fn gecici<T: Clone>(&self, n: usize, deger: T) -> Result<Gecici<'_, T>> {
        let bayt = dizi_bayti::<T>(n)?;
        self.ayir(bayt)?;
        match dolu_vec(n, deger) {
            Ok(v) => Ok(Gecici {
                v,
                bayt,
                butce: self,
            }),
            Err(err) => {
                self.birak(bayt);
                Err(err)
            }
        }
    }
}

/// [`Butce::gecici`] tamponu; `Vec<T>` gibi kullanılır.
pub(crate) struct Gecici<'b, T> {
    v: Vec<T>,
    bayt: usize,
    butce: &'b Butce,
}

impl<T> Deref for Gecici<'_, T> {
    type Target = Vec<T>;
    fn deref(&self) -> &Vec<T> {
        &self.v
    }
}

impl<T> DerefMut for Gecici<'_, T> {
    fn deref_mut(&mut self) -> &mut Vec<T> {
        &mut self.v
    }
}

impl<T> Drop for Gecici<'_, T> {
    fn drop(&mut self) {
        self.butce.birak(self.bayt);
    }
}

/// `n` öğenin bayt sayısı (taşma denetimli).
pub(crate) fn dizi_bayti<T>(n: usize) -> Result<usize> {
    n.checked_mul(core::mem::size_of::<T>())
        .ok_or(Error::SizeOverflow {
            stage: SizeStage::TotalAllocation,
            lhs: n,
            rhs: core::mem::size_of::<T>(),
        })
}

/// Sıfır dolu vektörü doğrudan ayırıcıdan alır. Büyük tamponları ayırdıktan
/// hemen sonra ayrı bir sıfırlama geçişi yapmayı önler.
pub(crate) fn zeroed_vec<T: bytemuck::Zeroable>(n: usize) -> Result<Vec<T>> {
    let requested = dizi_bayti::<T>(n)?;
    bytemuck::allocation::try_zeroed_vec(n).map_err(|_| Error::AllocationFailed { requested })
}

/// Düşebilir `vec![deger; n]` (deftere yazmaz; bütçesi önceden denetlenen
/// ayırmalar için).
pub(crate) fn dolu_vec<T: Clone>(n: usize, deger: T) -> Result<Vec<T>> {
    let mut v = Vec::new();
    v.try_reserve_exact(n)
        .map_err(|_| Error::AllocationFailed {
            requested: n.saturating_mul(core::mem::size_of::<T>()),
        })?;
    v.resize(n, deger);
    Ok(v)
}

/// Tek elemanlı düşebilir (`try_reserve_exact(1)`) yığın kutusu (`8` bayt).
pub(crate) struct Kutu<T>(alloc::boxed::Box<[T; 1]>);

impl<T> core::ops::Deref for Kutu<T> {
    type Target = T;

    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.0[0]
    }
}

impl<T> core::ops::DerefMut for Kutu<T> {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0[0]
    }
}

/// `Box::new` yerine düşebilir (`try_reserve_exact(1)`) tek elemanlı kutu tahsisi.
pub(crate) fn kutu<T>(val: T) -> Result<Kutu<T>> {
    let mut v = Vec::new();
    v.try_reserve_exact(1)
        .map_err(|_| Error::AllocationFailed {
            requested: core::mem::size_of::<T>(),
        })?;
    v.push(val);
    let boxed = alloc::boxed::Box::<[T; 1]>::try_from(v.into_boxed_slice()).map_err(|_| {
        Error::AllocationFailed {
            requested: core::mem::size_of::<T>(),
        }
    })?;
    Ok(Kutu(boxed))
}

/// Düşebilir `kaynak.to_vec()` (deftere yazmaz).
pub(crate) fn kopya_vec<T: Clone>(kaynak: &[T]) -> Result<Vec<T>> {
    let mut v = Vec::new();
    v.try_reserve_exact(kaynak.len())
        .map_err(|_| Error::AllocationFailed {
            requested: core::mem::size_of_val(kaynak),
        })?;
    v.extend_from_slice(kaynak);
    Ok(v)
}

#[cfg(test)]
mod tests {
    use alloc::vec;
    #[cfg(feature = "std")]
    use alloc::vec::Vec;

    use super::Butce;
    use crate::error::Error;

    #[test]
    fn sinir_canli_toplama_uygulanir_ve_tepe_basarili_denetimdir() {
        let b = Butce::yeni(Some(100), 40);
        let v = b.vec(50, 0u8).expect("40 + 50 ≤ 100");
        assert_eq!(v, vec![0u8; 50]);
        assert_eq!(b.canli(), 90);
        // 90 + 11 > 100: ayırma yapılmaz, defter değişmez.
        assert_eq!(
            b.vec(11, 7u8),
            Err(Error::BudgetExceeded {
                requested: 101,
                limit: 100
            })
        );
        assert_eq!(b.canli(), 90);
        assert_eq!(b.tepe(), 90);
        // `gecici` 20 bayt ister (u16): 110 > 100.
        assert!(matches!(
            b.gecici(10, 1u16),
            Err(Error::BudgetExceeded {
                requested: 110,
                limit: 100
            })
        ));
        assert_eq!(b.canli(), 90);
        let g = b.gecici(5, 1u16).expect("90 + 10 ≤ 100");
        assert_eq!(g.len(), 5);
        assert_eq!(b.canli(), 100);
        drop(g);
        assert_eq!(b.canli(), 90);
        assert_eq!(b.tepe(), 100);
    }

    /// `toplu` + `*_kayitsiz`: tampon başına kayıtla aynı canlı toplam, tepe ve içerik; her
    /// sınırda (hiçbir tamponun sığmadığı, ortadaki tamponun aşan, tepenin bir altı) aynı hata ve
    /// aynı tepe; hatada defter tabana döner; boyut hatası sırası korunur; `f` başarısızsa kayıt
    /// tamamen geri alınır.
    #[test]
    fn toplu_kayit_tampon_basina_kayitla_ayni() {
        use super::dizi_bayti;
        use crate::error::{Result, SizeStage};
        use alloc::vec::Vec;
        type Uclu = (Vec<u8>, Vec<i32>, (Vec<u16>, bool));
        // Eski kurucu düzeni: tampon başına kayıt, kurulum sırasıyla.
        let parca = |b: &Butce| -> Result<Uclu> {
            let x = b.reuse_vec_kirli(vec![9u8; 3], 40, 0u8)?;
            let y = b.reuse_vec(vec![5i32; 8], 8, -1)?;
            b.ayir(12)?;
            let z = b.reuse_vec_dirty_kayitsiz(Vec::new(), 6)?;
            Ok((x, y, z))
        };
        let toplu = |b: &Butce| -> Result<Uclu> {
            b.toplu(
                &[
                    dizi_bayti::<u8>(40),
                    dizi_bayti::<i32>(8),
                    dizi_bayti::<u16>(6),
                ],
                || {
                    Ok((
                        b.reuse_vec_kirli_kayitsiz(vec![9u8; 3], 40, 0u8)?,
                        b.reuse_vec_kayitsiz(vec![5i32; 8], 8, -1)?,
                        b.reuse_vec_dirty_kayitsiz(Vec::new(), 6)?,
                    ))
                },
            )
        };
        // Tepe P = 10 + 40 + 32 + 12 = 94. Sınırlar: hiçbiri sığmaz (49), ikinci tampon aşar
        // (81), son tampon aşar (93), tam sığar (94), sınırsız.
        for sinir in [Some(49), Some(81), Some(93), Some(94), Some(1000), None] {
            let a = Butce::yeni(sinir, 10);
            let b = Butce::yeni(sinir, 10);
            let ra = parca(&a);
            let rb = toplu(&b);
            match (&ra, &rb) {
                (Ok(va), Ok(vb)) => {
                    assert_eq!(va, vb, "{sinir:?}");
                    assert_eq!(b.canli(), 94, "{sinir:?}");
                }
                (Err(ea), Err(eb)) => {
                    assert_eq!(ea, eb, "{sinir:?}");
                    // Toplu yol hatada defteri tabana döndürür. (Tampon başına yolda hatadan önce
                    // kurulan düz `Vec`'lerin kaydı düşüşte geri verilmez; o baytlar ancak defter
                    // bütünüyle bırakılınca dönerdi.)
                    assert_eq!(b.canli(), 10, "{sinir:?}");
                    assert!(a.canli() >= b.canli(), "{sinir:?}");
                }
                _ => panic!("{sinir:?}: {ra:?} / {rb:?}"),
            }
            if ra.is_ok() {
                assert_eq!(a.canli(), b.canli(), "{sinir:?}");
            }
            assert_eq!(a.tepe(), b.tepe(), "{sinir:?}");
        }
        let b = Butce::yeni(Some(81), 10);
        assert_eq!(
            toplu(&b).expect_err("81"),
            Error::BudgetExceeded {
                requested: 82,
                limit: 81
            }
        );
        // Boyut hatası sırası: önceki parça sınırı aşıyorsa bütçe hatası, aşmıyorsa boyut hatası.
        let tasma = dizi_bayti::<u64>(usize::MAX);
        assert!(matches!(tasma, Err(Error::SizeOverflow { .. })));
        let b = Butce::yeni(Some(30), 10);
        let r: Result<()> = b.toplu(&[Ok(25), tasma.clone()], || Ok(()));
        assert_eq!(
            r,
            Err(Error::BudgetExceeded {
                requested: 35,
                limit: 30
            })
        );
        let r: Result<()> = b.toplu(&[Ok(5), tasma.clone()], || Ok(()));
        assert_eq!(r, tasma.map(|_| ()));
        assert_eq!(b.canli(), 10);
        // Parçaların toplamı taşarsa tampon başına kaydın defter taşma hatası döner.
        let c = Butce::yeni(None, 10);
        let r: Result<()> = c.toplu(&[Ok(usize::MAX - 20), Ok(30)], || Ok(()));
        assert!(matches!(
            r,
            Err(Error::SizeOverflow {
                stage: SizeStage::TotalAllocation,
                ..
            })
        ));
        assert_eq!(c.canli(), 10);
        // Gövde hatası: kayıt geri bırakılır.
        let r: Result<()> = c.toplu(&[Ok(50)], || Err(Error::InvalidData("deneme")));
        assert!(r.is_err());
        assert_eq!(c.canli(), 10);
    }

    #[test]
    fn tasan_boyut_ve_ayirici_hatasi_panik_degildir() {
        let b = Butce::sinirsiz();
        assert!(matches!(
            b.vec(usize::MAX, 0u64),
            Err(Error::SizeOverflow { .. })
        ));
        // `isize::MAX` baytı aşan istek ayırıcıya ulaşmadan hata verir; defter
        // geri alınır.
        assert!(matches!(
            b.vec(usize::MAX / 2, 0u16),
            Err(Error::AllocationFailed { .. })
        ));
        assert_eq!(b.canli(), 0);
        assert_eq!(b.kopya(&[1u8, 2, 3]).expect("küçük kopya"), vec![1, 2, 3]);
        assert_eq!(b.kapasite::<u32>(4).expect("kapasite").capacity(), 4);
    }

    #[cfg(feature = "std")]
    #[test]
    fn eszamanli_ayir_ve_birak_siniri_asmaz_ve_sizdirmaz() {
        use std::sync::{Arc, Barrier};
        let taban = 128usize;
        let sinir = 1024usize;
        let butce = Arc::new(Butce::yeni(Some(sinir), taban));
        let n_threads = 8usize;
        let barrier = Arc::new(Barrier::new(n_threads));
        let mut handles = Vec::with_capacity(n_threads);
        for tid in 0..n_threads {
            let b = Arc::clone(&butce);
            let bar = Arc::clone(&barrier);
            handles.push(std::thread::spawn(move || {
                bar.wait();
                for step in 0..256usize {
                    let req = ((tid + step) % 16 + 1) * 16;
                    match b.gecici(req, 0u8) {
                        Ok(g) => {
                            assert_eq!(g.len(), req);
                            assert!(b.canli() <= sinir);
                        }
                        Err(Error::BudgetExceeded { limit, .. }) => {
                            assert_eq!(limit, sinir);
                        }
                        Err(other) => panic!("beklenmeyen hata: {other:?}"),
                    }
                }
            }));
        }
        for h in handles {
            h.join().expect("iş parçacığı paniklememeli");
        }
        assert_eq!(butce.canli(), taban);
        assert!(butce.tepe() <= sinir);
        assert!(butce.tepe() > taban);
    }
}
