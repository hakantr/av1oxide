//! Kare örtüşme zaman çizelgesi (tanılama): kare görevi başına başlama/iskelet/bitiş ve
//! bekleme olayları.
//!
//! Yalnız `AV1OXIDE_M4_ZAMAN=<dosya>` ortam değişkeni verildiğinde etkindir; kapalıyken her
//! kanca tek `bool` okumasıdır. Olaylar bellekte toplanır ve çözücü düşerken dosyaya eklenir
//! (`t_ns görev tür referans_görev yardımcı süre_ns` satırları). Çözümleme: `zaman_coz.py`.

#![forbid(unsafe_code)]

#[cfg(all(feature = "std", not(target_arch = "wasm32")))]
mod imp {
    use std::cell::Cell;
    use std::sync::{Mutex, OnceLock};
    use std::time::Instant;

    struct Olay {
        t_ns: u64,
        gorev: u64,
        tur: &'static str,
        ref_gorev: u64,
        yardimci: u64,
        sure_ns: u64,
    }

    struct Durum {
        dosya: Option<String>,
        t0: Instant,
    }

    static DURUM: OnceLock<Durum> = OnceLock::new();
    static OLAYLAR: Mutex<Vec<Olay>> = Mutex::new(Vec::new());

    thread_local! {
        static GOREV: Cell<u64> = const { Cell::new(0) };
    }

    fn durum() -> &'static Durum {
        DURUM.get_or_init(|| Durum {
            dosya: std::env::var("AV1OXIDE_M4_ZAMAN").ok(),
            t0: Instant::now(),
        })
    }

    /// Zaman çizelgesi etkin mi?
    #[inline]
    pub(crate) fn acik() -> bool {
        durum().dosya.is_some()
    }

    /// Bu iş parçacığında çalışan kare görevinin kimliğini ayarlar (bekleme olayları bunu kullanır).
    pub(crate) fn gorev_ayarla(id: u64) {
        GOREV.with(|g| g.set(id));
    }

    /// Bu iş parçacığının geçerli kare görevi kimliği (karo işçilerine aktarmak için).
    pub(crate) fn gorev() -> u64 {
        GOREV.with(Cell::get)
    }

    /// Şu anki zaman (ns, süreç başından); kapalıyken 0.
    pub(crate) fn simdi() -> u64 {
        if acik() {
            durum().t0.elapsed().as_nanos() as u64
        } else {
            0
        }
    }

    /// Anlık olay.
    pub(crate) fn olay(tur: &'static str, ref_gorev: u64, yardimci: u64) {
        if !acik() {
            return;
        }
        let t = simdi();
        let gorev = GOREV.with(Cell::get);
        if let Ok(mut v) = OLAYLAR.lock() {
            v.push(Olay {
                t_ns: t,
                gorev,
                tur,
                ref_gorev,
                yardimci,
                sure_ns: 0,
            });
        }
    }

    /// Bekleme olayı: `baslangic` (`simdi()` değeri) ile şimdi arası.
    pub(crate) fn bekleme(tur: &'static str, ref_gorev: u64, yardimci: u64, baslangic: u64) {
        if !acik() {
            return;
        }
        let t = simdi();
        let gorev = GOREV.with(Cell::get);
        if let Ok(mut v) = OLAYLAR.lock() {
            v.push(Olay {
                t_ns: baslangic,
                gorev,
                tur,
                ref_gorev,
                yardimci,
                sure_ns: t.saturating_sub(baslangic),
            });
        }
    }

    /// Toplanan olayları dosyaya ekler ve belleği boşaltır.
    pub(crate) fn bosalt() {
        let Some(yol) = durum().dosya.as_deref() else {
            return;
        };
        let Ok(mut v) = OLAYLAR.lock() else {
            return;
        };
        if v.is_empty() {
            return;
        }
        let mut metin = String::new();
        for o in v.drain(..) {
            use core::fmt::Write;
            let _ = writeln!(
                metin,
                "{} {} {} {} {} {}",
                o.t_ns, o.gorev, o.tur, o.ref_gorev, o.yardimci, o.sure_ns
            );
        }
        if let Ok(mut f) = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(yol)
        {
            use std::io::Write;
            let _ = f.write_all(metin.as_bytes());
        }
    }
}

#[cfg(not(all(feature = "std", not(target_arch = "wasm32"))))]
mod imp {
    pub(crate) fn gorev_ayarla(_id: u64) {}
    pub(crate) fn gorev() -> u64 {
        0
    }
    pub(crate) fn simdi() -> u64 {
        0
    }
    pub(crate) fn olay(_tur: &'static str, _ref_gorev: u64, _yardimci: u64) {}
    pub(crate) fn bekleme(_tur: &'static str, _ref_gorev: u64, _yardimci: u64, _baslangic: u64) {}
    pub(crate) fn bosalt() {}
}

pub(crate) use imp::{bekleme, bosalt, gorev, gorev_ayarla, olay, simdi};
