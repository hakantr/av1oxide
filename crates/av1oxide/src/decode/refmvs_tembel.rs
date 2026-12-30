//! Temporal MV projeksiyonunun (`rp_proj`) pencere pencere **tembel** yüklenmesi (kareler arası hat).
//!
//! `load_temporal_ilerlemeli` bütün pencereleri `Dec::new` içinde ilerlemeli referansın tmvs satırları
//! kesinleşene dek bekleyerek yükler: kare N'nin kurulumu, iskelet yayını ve karo çözümü, kare N-1'in
//! tmvs ızgarasının tamamı (karo çözümünün sonu) yayınlanana dek başlayamaz ve kareler arası örtüşme
//! kare süresine kilitlenir. dav1d `load_tmvs`'ı SB satırı başına çağırır; burada aynısı yapılır:
//! her 16 satırlık (8×8 satırlar) pencere, ilk gereken anda (karo satırı görevi ya da okuyucu) bir
//! kez yüklenir ve `OnceLock`ta yayınlanır. Yüklenmemiş pencere **okunamaz**: okuyucu pencereyi
//! kendisi yükler (ya da yükleyen bitene dek bekler); sessiz sıfır okuma yoktur.
//!
//! Toplam bellek baytı istekli yüklemeyle aynıdır (kare başında deftere tamamı bir kez yazılır;
//! pencereler deftere ayrıca yazılmaz).

#![forbid(unsafe_code)]

use alloc::boxed::Box;
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, Ordering};

use crate::decode::progress::{Dinleyen, Iptal, TmvsShared};
use crate::decode::refmvs_tmvs::{MfmvPlan, TemporalBlock};
use crate::dsp::refmvs::LoadTmvsFn;
use crate::sync::OnceLock;

/// Pencere yüksekliği (8×8 satır): `load_tmvs` sözleşmesi 16 satırlık pencere ister.
pub(crate) const PENCERE_SATIR: usize = 16;

/// Biten karelerin pencere tamponları (arena tutmasını önlemek için kare arası yeniden kullanım:
/// pencereleri farklı iş parçacıkları üretir, kare sonunda tek iş parçacığı bırakırdı).
#[cfg(all(feature = "std", not(target_arch = "wasm32")))]
static PENCERE_HAVUZU: crate::sync::Mutex<Vec<Box<[TemporalBlock]>>> =
    crate::sync::Mutex::new(Vec::new());

/// Havuzun tutacağı en çok pencere sayısı (≈ 98 KB x 256 = 25 MB tavan).
#[cfg(all(feature = "std", not(target_arch = "wasm32")))]
const PENCERE_HAVUZ_TAVANI: usize = 256;

/// Tembel `rp_proj`: kare boyunca paylaşılır (`Arc`); karo çözümleri okur, ilk gereken yükler.
pub(crate) struct RpTembel {
    stride: usize,
    iw8: usize,
    ih8: usize,
    yukle_fn: LoadTmvsFn,
    mfmv: MfmvPlan,
    /// Referans `i`nin tmvs ızgarası (`None`: kullanılmaz); `ilerlemeli[i]`: kurulum anında bitmemişti.
    kaynak: [Option<Arc<TmvsShared>>; 7],
    ilerlemeli: [bool; 7],
    iptal: Arc<AtomicBool>,
    /// `None` değeri: yükleme başarısız (iptal / referans hatası); okuma `Err(Iptal)` döner.
    pencere: Vec<OnceLock<Option<Box<[TemporalBlock]>>>>,
    basarisiz: AtomicBool,
}

#[cfg(all(feature = "std", not(target_arch = "wasm32")))]
impl Drop for RpTembel {
    fn drop(&mut self) {
        let mut g = PENCERE_HAVUZU.lock();
        for p in &mut self.pencere {
            if let Some(Some(w)) = p.take()
                && g.len() < PENCERE_HAVUZ_TAVANI
                && g.try_reserve(1).is_ok()
            {
                g.push(w);
            }
        }
    }
}

impl RpTembel {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn yeni(
        stride: usize,
        iw8: usize,
        ih8: usize,
        yukle_fn: LoadTmvsFn,
        mfmv: MfmvPlan,
        kaynak: [Option<Arc<TmvsShared>>; 7],
        ilerlemeli: [bool; 7],
        iptal: Arc<AtomicBool>,
    ) -> Self {
        let n = ih8.max(1).div_ceil(PENCERE_SATIR);
        Self {
            stride,
            iw8,
            ih8,
            yukle_fn,
            mfmv,
            kaynak,
            ilerlemeli,
            iptal,
            pencere: (0..n).map(|_| OnceLock::new()).collect(),
            basarisiz: AtomicBool::new(false),
        }
    }

    /// Pencere `k`yi (`[16k, 16k + 16)` 8×8 satırları) istekli yüklemeyle aynı çağrıyla üretir.
    fn uret(&self, k: usize) -> Option<Box<[TemporalBlock]>> {
        let row0 = k * PENCERE_SATIR;
        let end = (row0 + PENCERE_SATIR).min(self.ih8);
        let mut win_refs: [Option<&[TemporalBlock]>; 7] = [None; 7];
        for (i, kay) in self.kaynak.iter().enumerate() {
            if let Some(t) = kay {
                win_refs[i] = Some(if self.ilerlemeli[i] {
                    &[][..]
                } else {
                    t.done_slice()
                });
            }
        }
        for &mref in self.mfmv.mfmv_ref.iter().take(self.mfmv.n_mfmvs.min(3)) {
            let r = usize::from(mref);
            if self.ilerlemeli[r]
                && let Some(t) = self.kaynak[r].as_ref()
            {
                let t0 = crate::decode::zaman::simdi();
                t.wait_rows(end, &self.iptal).ok()?;
                crate::decode::zaman::bekleme("bekle_tmvs", 0, end as u64, t0);
                win_refs[r] = Some(t.prefix());
            }
        }
        let n_hucre = (end - row0) * self.stride;
        #[cfg(all(feature = "std", not(target_arch = "wasm32")))]
        let havuzdan = {
            let mut g = PENCERE_HAVUZU.lock();
            g.iter()
                .rposition(|w| w.len() == n_hucre)
                .map(|i| g.swap_remove(i))
        };
        #[cfg(not(all(feature = "std", not(target_arch = "wasm32"))))]
        let havuzdan: Option<Box<[TemporalBlock]>> = None;
        let mut win = match havuzdan {
            Some(w) => {
                let mut v = w.into_vec();
                v.fill(TemporalBlock::default());
                v
            }
            None => crate::frame::butce::dolu_vec(n_hucre, TemporalBlock::default()).ok()?,
        };
        crate::dsp::profil_olc!(
            RefmvsLoadTmvs,
            (self.yukle_fn)(
                &mut win,
                self.stride,
                self.iw8,
                self.ih8.max(1),
                &self.mfmv,
                &win_refs,
                0,
                0,
                self.iw8,
                row0,
                end,
            )
        );
        Some(win.into_boxed_slice())
    }

    /// Bu bekleme kare sahibini ya da elastik yardımcıyı (`av1oxide-e*`) bloklar; `av1oxide-s*`
    /// (zorunlu şerit) görevleri tmvs beklemez. Sahibin ilerlemesi yardımcıya bağlı değildir
    /// (`decode/gorev.rs`: `sahip_yardimcilar_bloklu_iken_tamamlar`).
    /// Pencere `k`: yüklenmemişse bu çağrı yükler (eşzamanlı çağrılar yükleyenin bitmesini bekler).
    fn pencere(&self, k: usize) -> Result<&[TemporalBlock], Iptal> {
        let Some(h) = self.pencere.get(k) else {
            return Err(Iptal);
        };
        match h.get_or_init(|| self.uret(k)) {
            Some(w) => Ok(w),
            None => {
                self.basarisiz.store(true, Ordering::Release);
                Err(Iptal)
            }
        }
    }

    /// Pencere üretiminin beklediği (bitmemiş) referans ızgaraları.
    #[cfg_attr(
        not(all(feature = "std", not(target_arch = "wasm32"))),
        allow(dead_code)
    )]
    fn beklenen(&self) -> impl Iterator<Item = &Arc<TmvsShared>> {
        self.mfmv
            .mfmv_ref
            .iter()
            .take(self.mfmv.n_mfmvs.min(3))
            .filter_map(|&r| {
                let r = usize::from(r);
                self.kaynak[r].as_ref().filter(|_| self.ilerlemeli[r])
            })
    }

    /// [`Self::hazirla`]`(_, b)` referans ilerlemesi beklemeden döner mi? `b`de tekdüzedir.
    #[cfg_attr(
        not(all(feature = "std", not(target_arch = "wasm32"))),
        allow(dead_code)
    )]
    pub(crate) fn hazir(&self, b: usize) -> bool {
        let son = b
            .min(self.ih8)
            .next_multiple_of(PENCERE_SATIR)
            .min(self.ih8);
        self.iptal.load(Ordering::Acquire) || self.beklenen().all(|t| t.satir_beklemez(son))
    }

    /// Beklenen referans ızgaralarının ilerlemesini izler; `false`: kayıt yapılamadı.
    #[cfg_attr(
        not(all(feature = "std", not(target_arch = "wasm32"))),
        allow(dead_code)
    )]
    pub(crate) fn dinle(&self, d: &Arc<dyn Dinleyen>) -> bool {
        self.beklenen().all(|t| t.dinle(d))
    }

    /// 8×8 satırlar `[a, b)` için gereken pencereleri yükler (karo satırı görevi başında).
    #[cfg_attr(
        not(all(feature = "std", not(target_arch = "wasm32"))),
        allow(dead_code)
    )]
    pub(crate) fn hazirla(&self, a: usize, b: usize) -> Result<(), Iptal> {
        let b = b.min(self.ih8);
        if a >= b {
            return Ok(());
        }
        for k in (a / PENCERE_SATIR)..=((b - 1) / PENCERE_SATIR) {
            self.pencere(k)?;
        }
        Ok(())
    }

    /// Düzleştirilmiş `rp_proj[idx]` (istekli yüklemedeki `get(idx).copied().unwrap_or_default()`
    /// ile aynı değer; kare dışı indeks varsayılandır).
    #[inline(never)]
    pub(crate) fn hucre(&self, idx: usize) -> TemporalBlock {
        if self.stride == 0 {
            return TemporalBlock::default();
        }
        let row = idx / self.stride;
        if row >= self.ih8 {
            return TemporalBlock::default();
        }
        let k = row / PENCERE_SATIR;
        match self.pencere(k) {
            Ok(w) => w
                .get(idx - k * PENCERE_SATIR * self.stride)
                .copied()
                .unwrap_or_default(),
            // İptal ya da referans hatası: kare başarısız olur (`basarisiz`), değer kullanılmaz.
            Err(_) => TemporalBlock::default(),
        }
    }

    /// Bir pencere yüklenemedi mi (iptal / referans hatası)?
    #[cfg_attr(
        not(all(feature = "std", not(target_arch = "wasm32"))),
        allow(dead_code)
    )]
    pub(crate) fn basarisiz(&self) -> bool {
        self.basarisiz.load(Ordering::Acquire)
    }
}
