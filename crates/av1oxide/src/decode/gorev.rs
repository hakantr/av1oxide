//! Kare içi görev zamanlayıcısı (M4-D K4 adım 2 §1.2–1.5; dav1d `thread_task.c`).
//!
//! * **Tek kuyruk** (dav1d `ttd->lock` + `f->task_thread.task_head`): bekleyen görevler anahtar
//!   sırasıyla (`s`, tür, karo) tutulur. İşçi kilit altında ilk **hazır** görevi çıkarır; hazırlık
//!   denetimi ([`Grafik::hazir`]) yalnız atomik yükleme yapar. Hazır olmayan görev yerinde kalır
//!   (yeniden kuyruk), işçi bloklanmaz; görev gövdesinde bekleme yoktur.
//! * **Kareler arası bağımlılık:** zamanlayıcı, beklenen karelerin ilerleme kapılarını izler
//!   ([`crate::decode::progress::Dinleyen`]); kapı ilerleyince [`Zamanlayici::uyandir_gerekirse`]
//!   çağrılır. Hazırlık denetimi aynı kapıları atomik okur; kayıp uyandırma yokluğu aşağıdakiyle aynıdır.
//! * **Kilitsiz devam** (dav1d `goto found_unlocked`): [`Grafik::yurut`] aynı zincirin sıradaki
//!   görevini döndürürse işçi kuyruğa dönmeden onu sürer.
//! * **Tek uyandırma** (dav1d `cond_signaled`): bir anda en çok bir uyandırma yoldadır. Görevi alan
//!   işçi başka hazır görev görürse bir sonrakini uyandırır (zincir); kilit dışı ilerleme yayını
//!   [`Zamanlayici::uyandir_gerekirse`] çağırır. `notify_all` yalnız kare bitişindedir.
//!
//! ## Kayıp uyandırma yok
//!
//! Uyandıran: ilerleme yayını → `fence(SeqCst)` → `uyandiriliyor.swap(true)`; `false` gördüyse
//! kilidi alıp bırakır (tarayan işçiyle sıralanır) ve `notify_one`. Park eden işçi (kilit altında):
//! `uyandiriliyor = false` → `fence(SeqCst)` → yeniden tarama → yoksa `wait`; uyanınca bayrağı
//! yine temizler ve çitten sonra tarar. İki çit `SeqCst` toplam sırasında sıralanır: işçinin çiti
//! önceyse uyandıran `false` görür ve bildirir (işçi ya bekliyordur ya kilidi bırakınca bekler);
//! uyandıranın çiti önceyse işçinin taraması yayını görür. `loom` modeli (`loom_modeli`) iki işçi,
//! iki karo × iki satır ve süzgeç zinciriyle bütün serpiştirmeleri dener.

#![forbid(unsafe_code)]

use alloc::vec::Vec;

#[cfg(not(loom))]
use crate::sync::{Condvar, Mutex};
#[cfg(not(loom))]
use core::sync::atomic::{AtomicBool, AtomicUsize, Ordering, fence};

#[cfg(loom)]
use loom::sync::atomic::{AtomicBool, AtomicUsize, Ordering, fence};
#[cfg(loom)]
use loom_sarmal::{Condvar, Mutex};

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
        pub(super) fn notify_one(&self) {
            self.0.notify_one();
        }
        pub(super) fn notify_all(&self) {
            self.0.notify_all();
        }
    }
}

/// Görev türü; anahtar sırasında aynı `s`'de `Karo` (kritik yol) `Suzgec`'ten, o da satır içi
/// süzgeç görevlerinden (`Cdef`, `Lr`) önce gelir (dav1d `insert_tasks` sırası).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum GorevTuru {
    /// Karo `karo`'nun bütün SB satırlarının yalnız ayrıştırması (D1; ref pikseli beklemez; en önce gelir).
    Ayr,
    /// Güncelleme karosunun yalnız ayrıştırma ön geçişi satırı `s` (M4-E; kare sonu CDF'sini erken verir;
    /// sıralama gereği aynı satırda `Karo`dan önce gelir).
    OnCdf,
    /// Karo `karo`'nun SB satırı `s` (dav1d `TILE_RECONSTRUCTION`).
    Karo,
    /// Karo `karo`'nun çözülmüş SB satırı `s` şeridinin kare düzlemine yazımı (kopya kritik yol dışında).
    Yaz,
    /// SB satırı `s`'nin satırlar arası sıralı süzgeç zinciri (dav1d `DEBLOCK_COLS/ROWS`).
    Suzgec,
    /// SB satırı `s`'nin satırlar arası paralel süzgeç bölgesi: CDEF + LR (dav1d `CDEF` → `LOOP_RESTORATION`).
    Cdef,
    /// Film grain şablonlarının kare başı hazırlığı (ilk SB satırı çözülürken boştaki işçide).
    Grain,
}

/// Görev; alan sırası kuyruk önceliğidir (dav1d `insert_tasks`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct Gorev {
    pub(crate) s: u32,
    pub(crate) tur: GorevTuru,
    pub(crate) karo: u32,
}

/// Görev grafiği: hazırlık denetimi ve yürütme.
pub(crate) trait Grafik: Sync {
    /// İşçi başına sahipli bağlam (dav1d `Dav1dTaskContext`).
    type Isci;
    /// Görev hazır mı? Kilit altında çağrılır; yalnız atomik yükleme yapmalıdır.
    fn hazir(&self, g: &Gorev) -> bool;
    /// Görevi kilitsiz yürütür. Dönüş: aynı zincirde kilitsiz sürdürülecek sıradaki görev.
    /// Tamamlanan her görev için tam bir kez [`Zamanlayici::tamamla`] çağrılmalıdır.
    fn yurut(&self, g: Gorev, z: &Zamanlayici, isci: &mut Self::Isci) -> Option<Gorev>;
}

struct Durum {
    /// Anahtar sırasıyla bekleyen görevler (karo sayısı + süzgeç yuvası kadar küçük).
    bekleyen: Vec<Gorev>,
    bitti: bool,
}

/// Bir karenin görev kuyruğu (n_fc = 1; D4'te kareler dizisi).
pub(crate) struct Zamanlayici {
    kilit: Mutex<Durum>,
    cv: Condvar,
    uyandiriliyor: AtomicBool,
    /// Tamamlanmamış görev sayısı; sıfıra inince kare biter.
    kalan: AtomicUsize,
    /// Koşul değişkeninde bekleyen (iş bulamamış) işçi sayısı.
    bosta: AtomicUsize,
    /// Elastik yardımcılar (M4-E): etkin yardımcı sayısı (kilit altında değişir) ve tavanı.
    yardimci_aktif: AtomicUsize,
    yardimci_tavan: AtomicUsize,
    /// Tanılama: yeniden atılan yardımcı sayısı.
    yeniden_atilan: AtomicUsize,
}

/// Başka karenin ilerlemesi: bekleyen görevler hazır olmuş olabilir.
impl crate::decode::progress::Dinleyen for Zamanlayici {
    fn ilerledi(&self) {
        self.uyandir_gerekirse();
    }
}

impl Zamanlayici {
    /// `gorevler` başlangıç kuyruğu (sıralanır), `kalan` toplam görev sayısı.
    pub(crate) fn new(mut gorevler: Vec<Gorev>, kalan: usize) -> Self {
        gorevler.sort_unstable();
        Self {
            kilit: Mutex::new(Durum {
                bekleyen: gorevler,
                bitti: kalan == 0,
            }),
            cv: Condvar::new(),
            uyandiriliyor: AtomicBool::new(false),
            kalan: AtomicUsize::new(kalan),
            bosta: AtomicUsize::new(0),
            yardimci_aktif: AtomicUsize::new(0),
            yardimci_tavan: AtomicUsize::new(0),
            yeniden_atilan: AtomicUsize::new(0),
        }
    }

    /// Elastik yardımcı tavanı (kare başına eşzamanlı yardımcı işçi üst sınırı; çağıran hariç).
    pub(crate) fn yardimci_tavani_ayarla(&self, n: usize) {
        self.yardimci_tavan.store(n, Ordering::Relaxed);
    }

    /// Tanılama: yardımcı atma sayısı.
    pub(crate) fn yeniden_atilan(&self) -> usize {
        self.yeniden_atilan.load(Ordering::Relaxed)
    }

    /// Görevi kuyruğa ekler (dav1d `add_pending`) ve gerekirse bir işçi uyandırır.
    pub(crate) fn ekle(&self, g: Gorev) {
        {
            let mut k = self.kilit.lock();
            let i = k.bekleyen.partition_point(|x| *x < g);
            k.bekleyen.insert(i, g);
        }
        self.uyandir_gerekirse();
    }

    /// `n` görev tamamlandı; son görevde kare biter ve bütün işçiler serbest kalır.
    pub(crate) fn tamamla(&self, n: usize) {
        if n == 0 {
            return;
        }
        if self.kalan.fetch_sub(n, Ordering::AcqRel) == n {
            self.kilit.lock().bitti = true;
            self.cv.notify_all();
        }
    }

    /// İş bekleyen (parkta) işçi var mı? Kuyruğa eklenen görevi hemen alacak işçi olup olmadığının
    /// ipucudur (kesin değil: işçi uyanırken ya da parka girerken değişir).
    pub(crate) fn bosta_isci_var(&self) -> bool {
        self.bosta.load(Ordering::Relaxed) > 0
    }

    /// Kare bitti mi (bütün görevler tamamlandı)?
    pub(crate) fn bitti(&self) -> bool {
        self.kalan.load(Ordering::Acquire) == 0
    }

    /// Kilit dışı ilerleme yayınından sonra (dav1d `signal_if_ready`).
    pub(crate) fn uyandir_gerekirse(&self) {
        fence(Ordering::SeqCst);
        if !self.uyandiriliyor.swap(true, Ordering::SeqCst) {
            drop(self.kilit.lock());
            self.cv.notify_one();
        }
    }

    /// Zincir sırası öne geçmişken: kuyrukta `n`den önce gelen hazır görev varsa onu alır, `n`yi kuyruğa
    /// bırakır; yoksa `n`yi döndürür. Hazır görev sayısı değişmez, uyandırma gerekmez.
    pub(crate) fn oncelikli<G: Grafik>(&self, graf: &G, n: Gorev) -> Gorev {
        let mut k = self.kilit.lock();
        let once = k.bekleyen.partition_point(|g| *g < n);
        match k.bekleyen[..once].iter().position(|g| graf.hazir(g)) {
            Some(i) => {
                // `n`nin yeri `once`dir; `i < once` çıkınca bir sola kayar.
                let g = k.bekleyen.remove(i);
                k.bekleyen.insert(once - 1, n);
                g
            }
            None => n,
        }
    }

    /// Zincir sürerken, parkta işçi yokken gelmiş uyandırmayı karşılar: hazır görevler için yardımcı
    /// atar. Aksi hâlde başka karenin yayınıyla hazır olan görevler zincirin bitmesini beklerdi.
    fn cagriya_bak<G: Grafik>(&self, graf: &G, at: &dyn Fn()) {
        if !self.uyandiriliyor.load(Ordering::Relaxed)
            || self.bosta.load(Ordering::Relaxed) > 0
            || self.yardimci_aktif.load(Ordering::Relaxed)
                >= self.yardimci_tavan.load(Ordering::Relaxed)
        {
            return;
        }
        let k = self.kilit.lock();
        self.uyandiriliyor.store(false, Ordering::SeqCst);
        fence(Ordering::SeqCst);
        let n = self.yardimci_gerek(&k, graf);
        drop(k);
        for _ in 0..n {
            at();
        }
    }

    /// Kilit altında: kalan hazır görev sayısı kadar (tavana dek) yardımcı atılması gerekir; atılacak
    /// sayıyı döndürür ve etkin sayısını artırır.
    fn yardimci_gerek<G: Grafik>(&self, k: &Durum, graf: &G) -> usize {
        let a = self.yardimci_aktif.load(Ordering::Relaxed);
        let tavan = self.yardimci_tavan.load(Ordering::Relaxed);
        if a >= tavan || k.bitti {
            return 0;
        }
        let hazir = k.bekleyen.iter().filter(|g| graf.hazir(g)).count();
        let n = hazir.min(tavan - a);
        if n > 0 {
            self.yardimci_aktif.store(a + n, Ordering::Relaxed);
            self.yeniden_atilan.fetch_add(n, Ordering::Relaxed);
        }
        n
    }

    /// Elastik yardımcı (M4-E): hazır görev kalmayınca çıkar; iş parçacığı başka karenin hazır işine
    /// geçer. Beklemek (park) eşzamanlılığı düşürür: karo satırları başka karenin ilerlemesini de
    /// kuyrukta beklediğinden, beklenen kareyi ilerletecek işçi parkta kalırdı (8K, t = 16: −%5).
    /// Kare sahibinin [`Self::isci`] döngüsü yeni hazır iş çıkınca `at` ile yeni yardımcı atar. `at`
    /// atılmış yardımcı sayısını [`Self::yardimci_gerek`] ile artırmıştır.
    pub(crate) fn yardimci<G: Grafik>(&self, graf: &G, isci: &mut G::Isci, at: &dyn Fn()) {
        let mut k = self.kilit.lock();
        loop {
            if k.bitti {
                break;
            }
            let Some(i) = k.bekleyen.iter().position(|g| graf.hazir(g)) else {
                break;
            };
            let g = k.bekleyen.remove(i);
            let daha = self.yardimci_gerek(&k, graf);
            drop(k);
            for _ in 0..daha {
                at();
            }
            let mut sira = Some(g);
            while let Some(g) = sira {
                sira = graf.yurut(g, self, isci);
                self.cagriya_bak(graf, at);
            }
            k = self.kilit.lock();
        }
        let a = self.yardimci_aktif.load(Ordering::Relaxed);
        self.yardimci_aktif
            .store(a.saturating_sub(1), Ordering::Relaxed);
    }

    /// İşçi döngüsü (dav1d `dav1d_worker_task`): kare bitene dek hazır görevleri yürütür.
    pub(crate) fn isci<G: Grafik>(&self, graf: &G, isci: &mut G::Isci) {
        self.isci_at(graf, isci, &|| {});
    }

    /// [`Self::isci`] + elastik yardımcı atma (`at`): kare sahibi döngüsü.
    ///
    /// **İlerleme:** kare sahibi hiçbir yardımcıya bağlı değildir; hazır görevleri kendisi koşturur
    /// (yardımcılar yalnız hızlandırır). Yardımcılar (`av1oxide-e*`) bloklu bir beklemede (daha eski
    /// karenin tmvs/piksel/CDF ilerlemesi) kalsa da sahibin ilerlemesi bozulmaz: testler
    /// `elastik_yardimcilar_tamamlar_ve_tavani_asmaz` (`tavan = 0`: yardımcısız tamamlanır) ve
    /// `sahip_yardimcilar_bloklu_iken_tamamlar` (bütün yardımcılar bloklu).
    pub(crate) fn isci_at<G: Grafik>(&self, graf: &G, isci: &mut G::Isci, at: &dyn Fn()) {
        let mut k = self.kilit.lock();
        loop {
            if k.bitti {
                return;
            }
            if let Some(i) = k.bekleyen.iter().position(|g| graf.hazir(g)) {
                let g = k.bekleyen.remove(i);
                let daha = self.yardimci_gerek(&k, graf);
                for _ in 0..daha {
                    at();
                }
                // dav1d `unlock_and_signal`: başka hazır görev varsa bir işçi daha uyandır.
                let sinyal = k.bekleyen.iter().any(|g| graf.hazir(g))
                    && !self.uyandiriliyor.swap(true, Ordering::SeqCst);
                drop(k);
                if sinyal {
                    self.cv.notify_one();
                }
                let mut sira = Some(g);
                while let Some(g) = sira {
                    sira = graf.yurut(g, self, isci);
                    self.cagriya_bak(graf, at);
                }
                k = self.kilit.lock();
                continue;
            }
            // Park: bayrağı temizle, çitten sonra yeniden tara; yoksa bekle.
            self.uyandiriliyor.store(false, Ordering::SeqCst);
            fence(Ordering::SeqCst);
            if k.bitti || k.bekleyen.iter().any(|g| graf.hazir(g)) {
                continue;
            }
            self.bosta.fetch_add(1, Ordering::Relaxed);
            k = self.cv.wait(k);
            self.bosta.fetch_sub(1, Ordering::Relaxed);
            self.uyandiriliyor.store(false, Ordering::SeqCst);
            fence(Ordering::SeqCst);
        }
    }
}

#[cfg(all(test, not(loom), feature = "std", not(target_arch = "wasm32")))]
mod testler {
    use super::*;
    use alloc::sync::Arc;
    use core::sync::atomic::AtomicU32;

    /// Oyuncak grafik: `n_karo` karo × `n_s` satır zinciri + süzgeç zinciri (`Suzgec(s)` bütün
    /// karolar `s`yi bitirince ve `Suzgec(s − 1)`den sonra). Sıra ihlali paniğe yol açar.
    struct Oyuncak {
        n_s: u32,
        ilerleme: Vec<AtomicU32>,
        suz: AtomicU32,
        sira: crate::sync::Mutex<Vec<Gorev>>,
    }

    impl Grafik for Oyuncak {
        type Isci = ();
        fn hazir(&self, g: &Gorev) -> bool {
            match g.tur {
                GorevTuru::Ayr | GorevTuru::Karo | GorevTuru::OnCdf => true,
                GorevTuru::Yaz | GorevTuru::Suzgec | GorevTuru::Cdef | GorevTuru::Grain => {
                    self.suz.load(Ordering::Acquire) == g.s
                        && self
                            .ilerleme
                            .iter()
                            .all(|p| p.load(Ordering::Acquire) > g.s)
                }
            }
        }
        fn yurut(&self, g: Gorev, z: &Zamanlayici, _: &mut ()) -> Option<Gorev> {
            self.sira.lock().push(g);
            match g.tur {
                GorevTuru::Ayr | GorevTuru::Karo | GorevTuru::OnCdf => {
                    let p = &self.ilerleme[g.karo as usize];
                    assert_eq!(p.load(Ordering::Relaxed), g.s);
                    p.store(g.s + 1, Ordering::Release);
                    z.tamamla(1);
                    z.uyandir_gerekirse();
                    (g.s + 1 < self.n_s).then_some(Gorev { s: g.s + 1, ..g })
                }
                GorevTuru::Yaz | GorevTuru::Suzgec | GorevTuru::Cdef | GorevTuru::Grain => {
                    assert!(
                        self.ilerleme
                            .iter()
                            .all(|p| p.load(Ordering::Acquire) > g.s)
                    );
                    self.suz.store(g.s + 1, Ordering::Release);
                    if g.s + 1 < self.n_s {
                        z.ekle(Gorev { s: g.s + 1, ..g });
                    }
                    z.tamamla(1);
                    None
                }
            }
        }
    }

    fn kos(n_karo: u32, n_s: u32, n_isci: usize) {
        let graf = Arc::new(Oyuncak {
            n_s,
            ilerleme: (0..n_karo).map(|_| AtomicU32::new(0)).collect(),
            suz: AtomicU32::new(0),
            sira: crate::sync::Mutex::new(Vec::new()),
        });
        let mut ilk: Vec<Gorev> = (0..n_karo)
            .map(|k| Gorev {
                s: 0,
                tur: GorevTuru::Karo,
                karo: k,
            })
            .collect();
        ilk.push(Gorev {
            s: 0,
            tur: GorevTuru::Suzgec,
            karo: 0,
        });
        let z = Arc::new(Zamanlayici::new(ilk, (n_karo * n_s + n_s) as usize));
        std::thread::scope(|sc| {
            for _ in 0..n_isci {
                let (g, z) = (Arc::clone(&graf), Arc::clone(&z));
                sc.spawn(move || z.isci(&*g, &mut ()));
            }
        });
        assert!(z.bitti());
        let sira = graf.sira.lock();
        assert_eq!(sira.len(), (n_karo * n_s + n_s) as usize);
        assert_eq!(graf.suz.load(Ordering::Relaxed), n_s);
    }

    #[test]
    fn grafik_tamamlanir_ve_bagimliliklar_korunur() {
        for n_isci in [1, 2, 3, 8] {
            for _ in 0..50 {
                kos(3, 7, n_isci);
            }
        }
        kos(1, 1, 4);
    }

    /// Elastik kip (M4-E): sahip `isci_at` ile, yardımcılar `yardimci` ile (park etmeden çıkar, hazır iş
    /// çıkınca yeniden atılır); tavan aşılmaz, kare biter.
    fn kos_elastik(n_karo: u32, n_s: u32, tavan: usize) {
        let graf = Oyuncak {
            n_s,
            ilerleme: (0..n_karo).map(|_| AtomicU32::new(0)).collect(),
            suz: AtomicU32::new(0),
            sira: crate::sync::Mutex::new(Vec::new()),
        };
        let mut ilk: Vec<Gorev> = (0..n_karo)
            .map(|k| Gorev {
                s: 0,
                tur: GorevTuru::Karo,
                karo: k,
            })
            .collect();
        ilk.push(Gorev {
            s: 0,
            tur: GorevTuru::Suzgec,
            karo: 0,
        });
        let z = Zamanlayici::new(ilk, (n_karo * n_s + n_s) as usize);
        z.yardimci_tavani_ayarla(tavan);
        fn at<'s, 'e>(sc: &'s std::thread::Scope<'s, 'e>, z: &'e Zamanlayici, g: &'e Oyuncak) {
            sc.spawn(move || z.yardimci(g, &mut (), &|| at(sc, z, g)));
        }
        std::thread::scope(|sc| {
            z.isci_at(&graf, &mut (), &|| at(sc, &z, &graf));
        });
        assert!(z.bitti());
        assert_eq!(graf.sira.lock().len(), (n_karo * n_s + n_s) as usize);
        assert!(z.yeniden_atilan() <= (n_karo * n_s + n_s) as usize);
        assert_eq!(z.yardimci_aktif.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn elastik_yardimcilar_tamamlar_ve_tavani_asmaz() {
        for tavan in [0, 1, 3, 7] {
            for _ in 0..50 {
                kos_elastik(3, 7, tavan);
            }
        }
        kos_elastik(1, 1, 4);
    }

    /// Yardımcıların hepsi bloklu iken (daha eski bir karenin ilerlemesini bekleyen görevler) sahip
    /// kendi koşturduğu görevle beklemeyi çözer ve kare biter: sahibin ilerlemesi yardımcıya bağlı değil.
    struct Bloklu {
        acik: core::sync::atomic::AtomicBool,
    }

    impl Grafik for Bloklu {
        type Isci = ();
        fn hazir(&self, _g: &Gorev) -> bool {
            true
        }
        fn yurut(&self, g: Gorev, z: &Zamanlayici, _: &mut ()) -> Option<Gorev> {
            if g.karo == 0 {
                std::thread::sleep(std::time::Duration::from_millis(5));
                self.acik.store(true, Ordering::Release);
            } else {
                let t0 = std::time::Instant::now();
                while !self.acik.load(Ordering::Acquire) {
                    assert!(
                        t0.elapsed() < std::time::Duration::from_secs(30),
                        "bloklu görev açılmadı"
                    );
                    std::thread::yield_now();
                }
            }
            z.tamamla(1);
            None
        }
    }

    #[test]
    fn sahip_yardimcilar_bloklu_iken_tamamlar() {
        for _ in 0..50 {
            let n = 8u32;
            let graf = Bloklu {
                acik: core::sync::atomic::AtomicBool::new(false),
            };
            let ilk: Vec<Gorev> = (0..n)
                .map(|k| Gorev {
                    s: 0,
                    tur: GorevTuru::Karo,
                    karo: k,
                })
                .collect();
            let z = Zamanlayici::new(ilk, n as usize);
            z.yardimci_tavani_ayarla(7);
            fn at<'s, 'e>(sc: &'s std::thread::Scope<'s, 'e>, z: &'e Zamanlayici, g: &'e Bloklu) {
                sc.spawn(move || z.yardimci(g, &mut (), &|| at(sc, z, g)));
            }
            std::thread::scope(|sc| {
                z.isci_at(&graf, &mut (), &|| at(sc, &z, &graf));
            });
            assert!(z.bitti());
        }
    }

    /// Öncelik değişimi: `n`den önce gelen ilk **hazır** görev alınır, `n` sıradaki yerine konur.
    #[test]
    fn oncelikli_ilk_hazir_gorevi_alir() {
        struct Secili(&'static [u32]);
        impl Grafik for Secili {
            type Isci = ();
            fn hazir(&self, g: &Gorev) -> bool {
                self.0.contains(&g.s)
            }
            fn yurut(&self, _: Gorev, _: &Zamanlayici, _: &mut ()) -> Option<Gorev> {
                None
            }
        }
        let g = |s| Gorev {
            s,
            tur: GorevTuru::Karo,
            karo: 0,
        };
        let sira =
            |z: &Zamanlayici| -> Vec<u32> { z.kilit.lock().bekleyen.iter().map(|g| g.s).collect() };
        for (hazir, alinan, kalan) in [
            (&[2u32, 3, 6][..], 2, [1, 3, 4, 6]),
            (&[1, 2][..], 1, [2, 3, 4, 6]),
            (&[3][..], 3, [1, 2, 4, 6]),
        ] {
            let z = Zamanlayici::new([6, 1, 3, 2].map(g).to_vec(), 5);
            assert_eq!(z.oncelikli(&Secili(hazir), g(4)), g(alinan));
            assert_eq!(sira(&z), kalan);
        }
        // Yalnız `n`den sonraki görev hazır: `n` sürer, kuyruk değişmez.
        let z = Zamanlayici::new([6, 1, 3, 2].map(g).to_vec(), 5);
        assert_eq!(z.oncelikli(&Secili(&[6]), g(4)), g(4));
        assert_eq!(sira(&z), [1, 2, 3, 6]);
    }

    /// Başka karenin satır ilerlemesine bağlı karo zincirleri: ilerleme yetmeyince işçi bloklanmaz,
    /// görev kuyruğa döner; kapının yayını park eden sahibi uyandırır.
    struct DisBagimli {
        kapi: crate::decode::progress::RowGate,
        n_s: u32,
        kosan: AtomicU32,
    }

    impl Grafik for DisBagimli {
        type Isci = ();
        fn hazir(&self, g: &Gorev) -> bool {
            self.kapi.beklemez(g.s + 1)
        }
        fn yurut(&self, g: Gorev, z: &Zamanlayici, _: &mut ()) -> Option<Gorev> {
            assert!(self.kapi.load() > g.s, "hazır olmayan görev koştu");
            self.kosan.fetch_add(1, Ordering::Relaxed);
            z.tamamla(1);
            if g.s + 1 == self.n_s {
                return None;
            }
            let n = Gorev { s: g.s + 1, ..g };
            if self.hazir(&n) {
                return Some(n);
            }
            z.ekle(n);
            None
        }
    }

    #[test]
    fn dis_ilerleme_bekleyen_zincir_isci_bloklamaz() {
        use crate::decode::progress::{Dinleyen, RowGate};
        const N_KARO: u32 = 5;
        for tavan in [0usize, 1, 7] {
            for tur in 0..200u32 {
                let n_s = 6;
                let graf = DisBagimli {
                    kapi: RowGate::new(0),
                    n_s,
                    kosan: AtomicU32::new(0),
                };
                let ilk: Vec<Gorev> = (0..N_KARO)
                    .map(|k| Gorev {
                        s: 0,
                        tur: GorevTuru::Karo,
                        karo: k,
                    })
                    .collect();
                let z = Arc::new(Zamanlayici::new(ilk, (N_KARO * n_s) as usize));
                z.yardimci_tavani_ayarla(tavan);
                let d: Arc<dyn Dinleyen> = z.clone();
                assert!(graf.kapi.dinle(&d));
                fn at<'s, 'e>(
                    sc: &'s std::thread::Scope<'s, 'e>,
                    z: &'e Zamanlayici,
                    g: &'e DisBagimli,
                ) {
                    sc.spawn(move || z.yardimci(g, &mut (), &|| at(sc, z, g)));
                }
                std::thread::scope(|sc| {
                    let kapi = &graf.kapi;
                    sc.spawn(move || {
                        for s in 1..=n_s {
                            if (tur + s) % 3 == 0 {
                                std::thread::yield_now();
                            }
                            kapi.publish(s);
                        }
                        kapi.publish(crate::decode::progress::DONE);
                    });
                    z.isci_at(&graf, &mut (), &|| at(sc, &z, &graf));
                });
                assert!(z.bitti());
                assert_eq!(graf.kosan.load(Ordering::Relaxed), N_KARO * n_s);
                // Kapanan kapı izleyicileri bırakır: yalnız `z` ve `d` kalır.
                assert_eq!(Arc::strong_count(&z), 2);
            }
        }
    }

    #[test]
    fn bos_kare_hemen_biter() {
        let z = Zamanlayici::new(Vec::new(), 0);
        let graf = Oyuncak {
            n_s: 0,
            ilerleme: Vec::new(),
            suz: AtomicU32::new(0),
            sira: crate::sync::Mutex::new(Vec::new()),
        };
        z.isci(&graf, &mut ());
        assert!(z.bitti());
    }
}

#[cfg(all(test, loom))]
mod loom_modeli {
    use super::*;
    use loom::sync::Arc;
    use loom::sync::atomic::AtomicU32;

    struct Oyuncak {
        ilerleme: [AtomicU32; 2],
        suz: AtomicU32,
    }

    const N_S: u32 = 2;

    impl Grafik for Oyuncak {
        type Isci = ();
        fn hazir(&self, g: &Gorev) -> bool {
            match g.tur {
                GorevTuru::Ayr | GorevTuru::Karo | GorevTuru::OnCdf => true,
                GorevTuru::Yaz | GorevTuru::Suzgec | GorevTuru::Cdef | GorevTuru::Grain => {
                    self.suz.load(Ordering::Acquire) == g.s
                        && self
                            .ilerleme
                            .iter()
                            .all(|p| p.load(Ordering::Acquire) > g.s)
                }
            }
        }
        fn yurut(&self, g: Gorev, z: &Zamanlayici, _: &mut ()) -> Option<Gorev> {
            match g.tur {
                GorevTuru::Karo | GorevTuru::Ayr | GorevTuru::OnCdf => {
                    self.ilerleme[g.karo as usize].store(g.s + 1, Ordering::Release);
                    z.tamamla(1);
                    z.uyandir_gerekirse();
                    (g.s + 1 < N_S).then_some(Gorev { s: g.s + 1, ..g })
                }
                GorevTuru::Yaz | GorevTuru::Suzgec | GorevTuru::Cdef | GorevTuru::Grain => {
                    assert!(
                        self.ilerleme
                            .iter()
                            .all(|p| p.load(Ordering::Acquire) > g.s)
                    );
                    self.suz.store(g.s + 1, Ordering::Release);
                    if g.s + 1 < N_S {
                        z.ekle(Gorev { s: g.s + 1, ..g });
                    }
                    z.tamamla(1);
                    None
                }
            }
        }
    }

    /// Görevi başka karenin kapısını bekleyen grafik.
    struct DisKapi {
        kapi: crate::decode::progress::RowGate,
    }

    impl Grafik for DisKapi {
        type Isci = ();
        fn hazir(&self, g: &Gorev) -> bool {
            self.kapi.beklemez(g.s + 1)
        }
        fn yurut(&self, g: Gorev, z: &Zamanlayici, _: &mut ()) -> Option<Gorev> {
            assert!(self.kapi.beklemez(g.s + 1));
            z.tamamla(1);
            if g.s + 1 < N_S {
                z.ekle(Gorev { s: g.s + 1, ..g });
            }
            None
        }
    }

    /// Kapı yayını (ve hata) park eden işçiyi uyandırır; izleme kaydı yayınla yarışsa da kaybolmaz.
    fn dis_kapi(hata: bool) {
        loom::model(move || {
            let graf = Arc::new(DisKapi {
                kapi: crate::decode::progress::RowGate::new(0),
            });
            let ilk = alloc::vec![Gorev {
                s: 0,
                tur: GorevTuru::Karo,
                karo: 0
            }];
            let z = alloc::sync::Arc::new(Zamanlayici::new(ilk, N_S as usize));
            let g2 = Arc::clone(&graf);
            let t = loom::thread::spawn(move || {
                g2.kapi.publish(1);
                if hata {
                    g2.kapi.fail();
                } else {
                    g2.kapi.publish(crate::decode::progress::DONE);
                }
            });
            let d: alloc::sync::Arc<dyn crate::decode::progress::Dinleyen> = z.clone();
            assert!(graf.kapi.dinle(&d));
            z.isci(&*graf, &mut ());
            t.join().unwrap();
            assert!(z.bitti());
        });
    }

    #[test]
    fn dis_kapi_yayini_isciyi_uyandirir() {
        dis_kapi(false);
    }

    #[test]
    fn dis_kapi_hatasi_isciyi_uyandirir() {
        dis_kapi(true);
    }

    /// İki işçi, iki karo × iki satır, süzgeç zinciri: kilitlenme ve kayıp uyandırma yok.
    #[test]
    fn iki_isci_iki_karo_suzgec_zinciri() {
        loom::model(|| {
            let graf = Arc::new(Oyuncak {
                ilerleme: [AtomicU32::new(0), AtomicU32::new(0)],
                suz: AtomicU32::new(0),
            });
            let ilk = alloc::vec![
                Gorev {
                    s: 0,
                    tur: GorevTuru::Karo,
                    karo: 0
                },
                Gorev {
                    s: 0,
                    tur: GorevTuru::Karo,
                    karo: 1
                },
                Gorev {
                    s: 0,
                    tur: GorevTuru::Suzgec,
                    karo: 0
                },
            ];
            let z = Arc::new(Zamanlayici::new(ilk, (2 * N_S + N_S) as usize));
            let (g2, z2) = (Arc::clone(&graf), Arc::clone(&z));
            let t = loom::thread::spawn(move || z2.isci(&*g2, &mut ()));
            z.isci(&*graf, &mut ());
            t.join().unwrap();
            assert!(z.bitti());
            assert_eq!(graf.suz.load(Ordering::Relaxed), N_S);
        });
    }
}
