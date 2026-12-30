//! Threading: kare-içi görev grafiği, `WorkerPool` ve `ScratchPool` (F7a / ADR-0004, BLK-08, BLK-09).
//!
//! ## Tasarım Özeti (`ADR-0004-threading-ve-kaynak-yonetimi.md`)
//!
//! - `%100 #![forbid(unsafe_code)]`, sıfır üçüncü taraf medya/kodek bağımlılığı
//!   (`std::thread`, `std::sync::Arc`, `crate::sync::{Mutex, Condvar}`,
//!   `core::sync::atomic`, `crossbeam_utils::CachePadded`).
//! - `effective_threads == 1` (`Config::default()`): **0** yardımcı iş parçacığı
//!   açılır; görevler çağıran iş parçacığında sırayla ve sıfır senkronizasyon
//!   yüküyle çalışır.
//! - `effective_threads >= 2`: `Decoder::new` sırasında `n - 1` kalıcı yardımcı
//!   iş parçacığı (`2 MiB` yığın boyutlu) bir kez başlatılır; çağıran iş
//!   parçacığı (`worker_id = 0`) her paralel aşamada (`execute_tasks`) kendi
//!   payına düşen görevleri bizzat yürüterek toplam `n` yürütücüyü tamamlar.
//! - Boşta bekleyen yardımcı iş parçacıkları `Condvar::wait` üzerinde uyur
//!   (spin-wait yoktur, `%0` CPU tüketimi).
//! - Deterministik hata ve erken iptal (`first_error_idx: AtomicUsize`):
//!   `k` indeksli görev hata ürettiğinde `first_error_idx.fetch_min(k, AcqRel)`
//!   güncellenir. `idx > first_error_idx` olan başlamamış görevler atlanır;
//!   `idx < k` olan görevler tamamlanır ve bariyer sonunda **en küçük indeksli**
//!   görevin hatası döndürülür (`n_threads = 1` ile %100 aynı `Err`).
//! - Panik güvenliği (`TaskDoneGuard`): bir görev beklenmedik biçimde
//!   unwind etse bile RAII bekçisi `remaining` sayacını düşürür ve bariyer
//!   `Condvar`'ını uyandırır; hiçbir durumda sonsuz bekleme (deadlock) oluşmaz.

#![forbid(unsafe_code)]

use crate::decode::intra::{DecodeBufPool, RefFrame};
use crate::error::{Error, Result};
use crate::frame::{BitDepth, ChromaFormat};
use crate::sync::{Condvar, Mutex};
use alloc::boxed::Box;
use alloc::collections::VecDeque;
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use crossbeam_utils::CachePadded;
#[cfg(all(feature = "std", not(target_arch = "wasm32")))]
use std::thread;
#[cfg(feature = "std")]
use std::thread::JoinHandle;

/// Yardımcı iş parçacığı yığın boyutu (`2 MiB`; derin özyinelemeli
/// `decode_sb` + 128×128 blok yığın çerçeveleri için güvenli sınır).
pub const WORKER_STACK_SIZE: usize = 2 * 1024 * 1024;

/// İşçi başına yeniden kullanılan geçici çalışma tamponu (`ScratchPool` yuvası).
#[derive(Clone, Debug, Default)]
pub struct WorkerScratch {
    /// Genel amaçlı geçici `u8` çalışma tamponu (ör. paralel CDEF şerit kopyası).
    pub bytes: Vec<u8>,
}

impl WorkerScratch {
    /// En az `len` baytlık sıfırlanmış veya yeniden boyutlandırılmış dilim verir.
    pub fn ensure_bytes(&mut self, len: usize) -> Result<&mut [u8]> {
        if self.bytes.len() < len {
            let add = len - self.bytes.len();
            self.bytes
                .try_reserve_exact(add)
                .map_err(|_| Error::AllocationFailed { requested: len })?;
            self.bytes.resize(len, 0);
        }
        Ok(&mut self.bytes[..len])
    }
}

/// İşçi iş parçacığı başına bir adet `WorkerScratch` tutan havuz (BLK-07).
#[derive(Debug)]
pub struct ScratchPool {
    slots: Vec<CachePadded<Mutex<WorkerScratch>>>,
}

impl ScratchPool {
    /// `n_workers` işçi için boş `ScratchPool` oluşturur.
    #[must_use]
    pub fn new(n_workers: usize) -> Self {
        let count = n_workers.clamp(1, crate::api::MAX_THREADS);
        let mut slots = Vec::with_capacity(count);
        for _ in 0..count {
            slots.push(CachePadded::new(Mutex::new(WorkerScratch::default())));
        }
        Self { slots }
    }

    /// İşçi sayısı.
    #[must_use]
    pub fn len(&self) -> usize {
        self.slots.len()
    }

    /// Havuz boş mu?
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.slots.is_empty()
    }

    /// `worker_id` yuvasındaki geçici tamponla `f` kapanışını çalıştırır.
    pub fn with_scratch<R, F>(&self, worker_id: usize, f: F) -> R
    where
        F: FnOnce(&mut WorkerScratch) -> R,
    {
        let idx = worker_id % self.slots.len().max(1);
        let mut guard = self.slots[idx].lock();
        f(&mut guard)
    }

    /// Tüm işçi geçici tamponlarının bellek kapasitelerini serbest bırakır.
    pub fn clear(&self) {
        for slot in &self.slots {
            slot.lock().bytes = Vec::new();
        }
    }
}

type TaskRunnerFn = Box<dyn Fn(usize, usize, &TaskBatch) + Send + Sync>;
type TaskSlotList<T> = Arc<Vec<Mutex<Option<T>>>>;
type FirstErrorSlot = Arc<Mutex<Option<(usize, Error)>>>;
type AsyncTaskFn = Box<dyn FnOnce() + Send + 'static>;

#[inline]
fn record_first_error(
    slot: &Mutex<Option<(usize, Error)>>,
    batch_ref: &TaskBatch,
    idx: usize,
    err: Error,
) {
    // ORDERING: Hata veren en küçük görev indeksini atomik olarak kaydeder;
    // `AcqRel` ile diğer işçilerin erken iptal (`Acquire`) okumasını sıralar.
    // Yalnızca bu görev mevcut en küçük hata indeksini iyileştirdiğinde kilit
    // alınır; mutlu yolda (hata yokken) kilit hiç alınmaz.
    let prev = batch_ref.first_error_idx.fetch_min(idx, Ordering::AcqRel);
    if idx < prev {
        let mut guard = slot.lock();
        let replace = match &*guard {
            Some((cur_idx, _)) => idx < *cur_idx,
            None => true,
        };
        if replace {
            *guard = Some((idx, err));
        }
    }
}

/// `std::thread::scope` tabanlı sıfır-kopya paralel şerit aşamaları için
/// eşzamanlı ek iş parçacığı bütçesi tutan RAII bekçisi (`5.C.1`).
///
/// Birden çok kare `max_frame_delay > 1` altında eşzamanlı çözüldüğünde
/// toplam aktif ek iş parçacığı sayısını `n_threads - 1` sınırında tutarak
/// aşırı abonelik (`oversubscription`) ve bağlam değiştirme maliyetini önler.
#[cfg(all(feature = "std", not(target_arch = "wasm32")))]
pub(crate) struct ScopeWorkersGuard<'a> {
    counter: Option<&'a AtomicUsize>,
    extra_workers: usize,
}

#[cfg(all(feature = "std", not(target_arch = "wasm32")))]
impl ScopeWorkersGuard<'_> {
    /// Çağıran iş parçacığı dâhil toplam paralel yürütücü sayısı (`>= 1`).
    #[inline]
    pub(crate) const fn total_threads(&self) -> usize {
        1 + self.extra_workers
    }
}

#[cfg(all(feature = "std", not(target_arch = "wasm32")))]
struct SpawnSayac<'a> {
    sayac: Option<&'a AtomicUsize>,
    n: usize,
}

#[cfg(all(feature = "std", not(target_arch = "wasm32")))]
impl Drop for SpawnSayac<'_> {
    fn drop(&mut self) {
        if let Some(s) = self.sayac {
            s.fetch_sub(self.n, Ordering::AcqRel);
        }
    }
}

#[cfg(all(feature = "std", not(target_arch = "wasm32")))]
impl Drop for ScopeWorkersGuard<'_> {
    fn drop(&mut self) {
        if let Some(counter) = self.counter
            && self.extra_workers > 0
        {
            // ORDERING: Serbest bırakılan işçi bütçesini diğer karelere yayınlar.
            counter.fetch_sub(self.extra_workers, Ordering::Release);
        }
    }
}

/// Parti tamamlanma ve etkin işçi referansı (`Arc<TaskBatch>`) bırakma bariyeri.
struct BatchBarrier {
    /// Henüz tamamlanmamış görev sayısı.
    remaining: CachePadded<AtomicUsize>,
    /// Şu anda `Arc<TaskBatch>` referansı tutmakta olan işçi/yardımcı sayısı.
    active_holders: CachePadded<AtomicUsize>,
    /// Parti tamamlanma koşul değişkeni kilidi.
    done_lock: Mutex<bool>,
    /// Parti tamamlandığında ve son `Arc<TaskBatch>` bırakıldığında uyandıran koşul değişkeni.
    done_cv: Condvar,
}

impl BatchBarrier {
    fn finish_tasks(&self, count: usize) {
        // ORDERING: Son görev önceki tüm tamamlamaları Acquire ile birleştirir
        // ve çıktı yazımlarını Release ile çağıran iş parçacığına yayınlar.
        if count != 0 && self.remaining.fetch_sub(count, Ordering::AcqRel) == count {
            let mut done = self.done_lock.lock();
            *done = true;
            self.done_cv.notify_all();
        }
    }
}

/// Tek bir `execute_tasks` / `execute_indexed` çağrısına (kuşağına) özel,
/// diğer kuşaklardan tamamen yalıtılmış görev partisi durumu.
///
/// Kuşaklar arası atomik sayaç (`next_task`, `remaining`, `first_error_idx`)
/// paylaşımı yapılmaz; böylece önceki kuşaktan geç uyanan bir işçi hiçbir
/// koşulda yeni kuşağın sayaçlarını eksiltemez (`underflow` imkânsızdır).
struct TaskBatch {
    /// Bu partideki toplam görev sayısı.
    n_tasks: usize,
    /// Sıradaki görev indeksi (`0..n_tasks`).
    next_task: CachePadded<AtomicUsize>,
    /// Şimdiye kadar hata veren en küçük görev indeksi (`usize::MAX` = hata yok).
    first_error_idx: CachePadded<AtomicUsize>,
    /// En küçük indeksli hatayı (veya panik hatasını) tutan paylaşılan yuva.
    first_error: FirstErrorSlot,
    /// Görev çalıştırıcısı (`(worker_id, task_idx, &TaskBatch)`).
    runner: TaskRunnerFn,
    /// Tamamlanma ve `Arc<TaskBatch>` bırakma bariyeri.
    barrier: Arc<BatchBarrier>,
}

/// İşçi veya yardımcı iş parçacığının `Arc<TaskBatch>` referansını tuttuğu süreyi
/// izleyen RAII bekçisi: `Drop` sırasında **önce** `batch = None` ile `Arc<TaskBatch>`
/// düşürülür, **sonra** `active_holders` azaltılıp `0` olduğunda `done_cv` uyandırılır.
struct BatchHolderGuard {
    batch: Option<Arc<TaskBatch>>,
    barrier: Arc<BatchBarrier>,
}

impl Drop for BatchHolderGuard {
    fn drop(&mut self) {
        self.batch = None;
        if self.barrier.active_holders.fetch_sub(1, Ordering::AcqRel) == 1 {
            let _done = self.barrier.done_lock.lock();
            self.barrier.done_cv.notify_all();
        }
    }
}

/// Görev tamamlandığında (veya panikle unwind ettiğinde) `batch.barrier.remaining`
/// sayacını düşüren ve son görevse çağıran iş parçacığını uyandıran RAII bekçisi.
struct TaskDoneGuard<'a> {
    batch: &'a TaskBatch,
    idx: usize,
    completed: bool,
}

impl Drop for TaskDoneGuard<'_> {
    fn drop(&mut self) {
        if !self.completed {
            record_first_error(
                &self.batch.first_error,
                self.batch,
                self.idx,
                Error::InvalidState("paralel işçi görevi panikledi"),
            );
        }
        self.batch.barrier.finish_tasks(1);
    }
}

impl TaskBatch {
    /// Bu partideki görevleri atomik sayaçtan çekerek çalıştırır.
    fn drain_tasks(&self, worker_id: usize) {
        // ORDERING: Her görevi bir işçiye atar ve sayaç parti sınırına
        // ulaştığında artışı durdurur.
        while let Ok(idx) = self
            .next_task
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |idx| {
                (idx < self.n_tasks).then(|| idx + 1)
            })
        {
            let mut done_guard = TaskDoneGuard {
                batch: self,
                idx,
                completed: false,
            };
            // ORDERING: Daha küçük indeksli bir görev zaten hata verdiyse,
            // deterministik ilk-hata sonucu (`first_error_idx`) değişmeyeceği
            // için bu görevi ve henüz alınmamış kuyruğu atla (ADR-0004 §4-5).
            if idx > self.first_error_idx.load(Ordering::Acquire) {
                let next = self.next_task.swap(self.n_tasks, Ordering::Relaxed);
                self.barrier.finish_tasks(self.n_tasks - next);
                done_guard.completed = true;
                break;
            }
            #[cfg(feature = "std")]
            {
                let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    (self.runner)(worker_id, idx, self);
                }));
                if res.is_ok() {
                    done_guard.completed = true;
                }
            }
            #[cfg(not(feature = "std"))]
            {
                (self.runner)(worker_id, idx, self);
                done_guard.completed = true;
            }
        }
    }
}

/// Yardımcı iş parçacıkları arasında paylaşılan kuyruk durumu.
struct SharedQueue {
    state: Mutex<QueueState>,
    work_cv: Condvar,
    /// Bekleyen çözücülere hazır parti veya kare durumu değişikliğini bildirir.
    progress_cv: Condvar,
    /// Etkin `std::thread::scope` şerit aşamalarının tuttuğu ek iş parçacığı sayısı.
    #[cfg(all(feature = "std", not(target_arch = "wasm32")))]
    scoped_active: CachePadded<AtomicUsize>,
    /// `scoped_pool`a atılmış ve bitmemiş zorunlu görev sayısı ile tepesi (değişmez denetimi:
    /// `<= n_threads - 1`, bkz. `WorkerPool::scoped_run`).
    #[cfg(all(feature = "std", not(target_arch = "wasm32")))]
    spawn_aktif: AtomicUsize,
    #[cfg(all(feature = "std", not(target_arch = "wasm32")))]
    spawn_tepe: AtomicUsize,
    /// Şerit aşamaları için kalıcı (tembel kurulan) `rayon-core` havuzu: aşama başına
    /// `std::thread::scope` ile iş parçacığı açma (kare başına onlarca `clone`) yerine
    /// ödünç veriyle çalışan, kalıcı iş parçacıkları.
    #[cfg(all(feature = "std", not(target_arch = "wasm32")))]
    scoped_pool: std::sync::OnceLock<Option<rayon_core::ThreadPool>>,
    /// Elastik yardımcı havuzu (M4-E): yardımcılar referans beklerken bloklanabilir; zorunlu işleri taşıyan
    /// `scoped_pool` ile ayrıdır (yoksa bloklu yardımcılar eski yol karesinin görevlerini aç bırakır).
    #[cfg(all(feature = "std", not(target_arch = "wasm32")))]
    elastik_pool: std::sync::OnceLock<Option<rayon_core::ThreadPool>>,
}

struct QueueState {
    /// Havuz kapanıyor mu (`Drop`).
    #[cfg(feature = "std")]
    shutdown: bool,
    /// Etkin paralel alt-görev partileri (`execute_tasks` / `execute_indexed`).
    active_batches: Vec<Arc<TaskBatch>>,
    /// Kareler arası boru hattının (`FramePipeline`) FIFO asenkron kare görev kuyruğu.
    async_tasks: VecDeque<AsyncTaskFn>,
}

impl QueueState {
    fn acquire_active_batch(&self) -> Option<BatchHolderGuard> {
        let batch = self
            .active_batches
            .iter()
            .find(|b| b.next_task.load(Ordering::Relaxed) < b.n_tasks)?;
        batch.barrier.active_holders.fetch_add(1, Ordering::AcqRel);
        Some(BatchHolderGuard {
            barrier: Arc::clone(&batch.barrier),
            batch: Some(Arc::clone(batch)),
        })
    }
}

/// Kareler arası boru hattında (`F7b`, `max_frame_delay > 1`) bir referans
/// yuvasının durumunu temsil eden eşzamanlı vaat (`Promise`) yapısı (`ADR-0004`).
enum SlotState {
    /// Kare henüz uçuştadır (`in_flight`).
    Pending,
    /// Kare çözülüyor ama referans iskeleti yayınlandı: başlık, boyutlar ve ilerlemeli
    /// hücreler (piksel/tmvs satır sayaçları, CDF, segmap) okunabilir; kare tamamlanmadı
    /// (dav1d `thread_picture` + `progress[]`). `wait`/`is_done_nonblocking` bunu hâlâ bekleyen sayar.
    Early(Arc<RefFrame>),
    /// Kare `Loop Restoration` adımını tamamlamış ve grain'siz `RefFrame`'i yayınlamıştır.
    Ready(Arc<RefFrame>),
    /// Kare geç hata üretmiş veya `reset()` / `drop()` ile iptal edilmiştir.
    Failed,
}

/// Referans yuvası vaadi (`pixel_refs` / `slot_promises` elemanı).
pub(crate) struct FrameSlot {
    /// Başlık zamanında bilinen superres-sonrası genişlik (`hdr.width[1]`).
    pub width: usize,
    /// Başlık zamanında bilinen yükseklik (`hdr.height`).
    pub height: usize,
    /// Başlık zamanında bilinen kroma düzeni.
    pub chroma: ChromaFormat,
    /// Başlık zamanında bilinen bit derinliği.
    pub bd: BitDepth,
    /// C-ABI özel `Dav1dPicAllocator` ön-tahsis kimliği (`0` = yok).
    capi_pic_id: u64,
    state: Mutex<SlotState>,
    cv: Condvar,
}

impl FrameSlot {
    /// Zaten tamamlanmış bir `Arc<RefFrame>` için hazır `FrameSlot` oluşturur.
    pub(crate) fn ready(rf: Arc<RefFrame>) -> Arc<Self> {
        let width = rf.pic.width;
        let height = rf.pic.height;
        let chroma = rf.chroma;
        let bd = rf.bd;
        let capi_pic_id = rf.capi_pic_id;
        Arc::new(Self {
            width,
            height,
            chroma,
            bd,
            capi_pic_id,
            state: Mutex::new(SlotState::Ready(rf)),
            cv: Condvar::new(),
        })
    }

    /// Uçuşa yeni gönderilen bir kare için `Pending` durumunda `FrameSlot` oluşturur.
    pub(crate) fn pending(
        width: usize,
        height: usize,
        chroma: ChromaFormat,
        bd: BitDepth,
        capi_pic_id: u64,
    ) -> Arc<Self> {
        Arc::new(Self {
            width,
            height,
            chroma,
            bd,
            capi_pic_id,
            state: Mutex::new(SlotState::Pending),
            cv: Condvar::new(),
        })
    }

    /// Bu yuva için C-ABI ön-tahsis kimliğini döndürür (`0` = yok).
    #[cfg_attr(not(feature = "std"), allow(dead_code))]
    pub(crate) const fn capi_pic_id(&self) -> u64 {
        self.capi_pic_id
    }

    /// Bekleyen veya hazır vaat, aynı kimlikteki C-ABI tamponunu canlı tutar.
    #[cfg_attr(not(feature = "std"), allow(dead_code))]
    pub(crate) fn has_live_capi_pic_id(&self, id: u64) -> bool {
        self.capi_pic_id == id && !matches!(*self.state.lock(), SlotState::Failed)
    }

    /// `Loop Restoration` biter bitmez (gecikmeli Film Grain'den **önce**)
    /// grain'siz `Arc<RefFrame>`'i yayınlar ve bekleyen bağımlı kareleri uyandırır.
    pub(crate) fn publish_ready(&self, rf: Arc<RefFrame>) {
        let mut st = self.state.lock();
        if matches!(*st, SlotState::Pending | SlotState::Early(_)) {
            *st = SlotState::Ready(rf);
            self.cv.notify_all();
        }
    }

    /// Kare çözülürken ilerlemeli `RefFrame` iskeletini yayınlar: bağımlı kareler
    /// [`Self::wait_early`] ile hemen alır, ilerlemeli hücrelerde satır bazında bekler.
    pub(crate) fn publish_early(&self, rf: Arc<RefFrame>) {
        let mut st = self.state.lock();
        if matches!(*st, SlotState::Pending) {
            *st = SlotState::Early(rf);
            self.cv.notify_all();
        }
    }

    /// Geç hata veya iptal durumunda yuvayı `Failed` olarak işaretler ve
    /// bekleyen bağımlı kareleri kilitlenmeden uyandırır.
    pub(crate) fn mark_failed(&self) {
        let mut st = self.state.lock();
        match &*st {
            SlotState::Pending => {
                *st = SlotState::Failed;
                self.cv.notify_all();
            }
            SlotState::Early(rf) => {
                // İskeleti bekleyen bağımlı kareler piksel/tmvs/CDF hücrelerinde takılı olabilir.
                rf.fail_all();
                *st = SlotState::Failed;
                self.cv.notify_all();
            }
            _ => {}
        }
    }

    /// Yuvadaki `Ready(Arc<RefFrame>)` referansını serbest bırakır (`F8b-1`:
    /// `slot_promises` içinde artık tutulmayan yuvaların `RefFrame` tamponlarının
    /// `Arc::try_unwrap` ile havuza geri dönüştürülebilmesi için).
    pub(crate) fn clear_ready(&self) {
        let mut st = self.state.lock();
        if matches!(*st, SlotState::Ready(_)) {
            *st = SlotState::Failed;
        }
    }

    /// Bloklamadan yuvanın `Ready` veya `Failed` (yani `Pending` dışı) olup olmadığını döndürür.
    pub(crate) fn is_done_nonblocking(&self) -> bool {
        let st = self.state.lock();
        !matches!(*st, SlotState::Pending | SlotState::Early(_))
    }

    /// Bloklamadan yuvadaki hazır `Arc<RefFrame>` referansını (varsa) döndürür. Yalnız hata
    /// ayıklama derlemesindeki gölge bütçe denetiminde kullanılır.
    #[cfg(debug_assertions)]
    pub(crate) fn peek_ready(&self) -> Option<Arc<RefFrame>> {
        let st = self.state.lock();
        match &*st {
            SlotState::Ready(rf) => Some(Arc::clone(rf)),
            _ => None,
        }
    }

    /// `peek_ready` gibi bloklamaz, ama `Arc` kopyalamaz: hazır referansı kilit altında
    /// `f`ye verir. Bayt sayımı gibi yalnız okuyan yollar içindir (`Arc` sayacına iki atomik
    /// dokunuş daha az; `f` kilit tutulurken çalışır, başka kilit almamalıdır).
    pub(crate) fn ready_ile<R>(&self, f: impl FnOnce(&Arc<RefFrame>) -> R) -> Option<R> {
        let st = self.state.lock();
        match &*st {
            SlotState::Ready(rf) => Some(f(rf)),
            _ => None,
        }
    }

    /// Yuvadaki `RefFrame` tamamlanana (veya hata/iptal olana) kadar `Condvar`
    /// üzerinde bekler (`spin-wait = 0`).
    pub(crate) fn wait(&self, cancelled: &AtomicBool) -> Option<Arc<RefFrame>> {
        let mut st = self.state.lock();
        loop {
            // ORDERING: İptal bayrağı (`Release`) gözlemi.
            if cancelled.load(Ordering::Acquire) {
                return None;
            }
            match &*st {
                SlotState::Ready(rf) => return Some(Arc::clone(rf)),
                SlotState::Failed => return None,
                SlotState::Pending | SlotState::Early(_) => {
                    st = self.cv.wait(st);
                }
            }
        }
    }

    /// Referans iskeleti (ya da tamamlanmış kare) yayınlanana dek bekler; `Early` ve `Ready`
    /// ikisi de döner. Dönen `RefFrame`in piksel/tmvs/CDF/segmap hücreleri ilerlemelidir;
    /// okuyucular onların kendi satır beklemelerini kullanır.
    ///
    /// İkinci değer karenin kesinleşip kesinleşmediğidir (`Ready`). Referansla **aynı kilitte** okunur:
    /// ayrı bir sorguda referans arada hata verip `Failed` olabilir ve `false` alan çağıran, sonucunu
    /// bekleyeceği yuvayı bitmiş sanırdı. `false` ise çağıran kendi sonunda [`Self::wait`] ile bakar.
    pub(crate) fn wait_early(&self, cancelled: &AtomicBool) -> Option<(Arc<RefFrame>, bool)> {
        let mut st = self.state.lock();
        loop {
            // ORDERING: İptal bayrağı (`Release`) gözlemi.
            if cancelled.load(Ordering::Acquire) {
                return None;
            }
            match &*st {
                SlotState::Ready(rf) => return Some((Arc::clone(rf), true)),
                SlotState::Early(rf) => return Some((Arc::clone(rf), false)),
                SlotState::Failed => return None,
                SlotState::Pending => {
                    st = self.cv.wait(st);
                }
            }
        }
    }

    /// [`Self::wait_early`]'nin 4:4:4 için hazır işlere yardım eden biçimi.
    pub(crate) fn wait_early_with_help(
        &self,
        cancelled: &AtomicBool,
        pool: &WorkerPool,
    ) -> Option<(Arc<RefFrame>, bool)> {
        if self.chroma == ChromaFormat::C444 {
            let hazir = || {
                matches!(
                    *self.state.lock(),
                    SlotState::Early(_) | SlotState::Ready(_) | SlotState::Failed
                )
            };
            if !hazir() {
                pool.help_batches_until(|| cancelled.load(Ordering::Acquire) || hazir());
            }
        }
        self.wait_early(cancelled)
    }
}

/// Kare-içi paralel görev havuzu (`ADR-0004`).
///
/// - `n_threads == 1` iken işletim sistemi iş parçacığı açmaz (`workers` boştur).
/// - `n_threads >= 2` iken `n_threads - 1` yardımcı iş parçacığı açar; çağıran
///   iş parçacığı (`worker_id = 0`) görevlere katılır.
/// - `Clone` **yoktur**: havuz işletim sistemi iş parçacıklarının sahibidir ve kopyalamak
///   15 yeni iş parçacığı açmak demektir (M4-F1: görev kapanışlarının `f.clone()` çağrısı her
///   karo fazında yeni havuz kuruyordu). Bağımsız havuz için [`WorkerPool::new`], iş
///   parçacığı açmayan paylaşım için `handle()`, yalnız tampon havuzu için
///   `buf_pool_arc()` kullanılır.
pub struct WorkerPool {
    n_threads: usize,
    scratch: Arc<ScratchPool>,
    buf_pool: Arc<DecodeBufPool>,
    shared: Option<Arc<SharedQueue>>,
    #[cfg(feature = "std")]
    workers: Vec<JoinHandle<()>>,
}

impl core::fmt::Debug for WorkerPool {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("WorkerPool")
            .field("n_threads", &self.n_threads)
            .field("spawned_workers", &self.spawned_workers())
            .finish()
    }
}

impl Drop for WorkerPool {
    fn drop(&mut self) {
        #[cfg(feature = "std")]
        {
            if !self.workers.is_empty()
                && let Some(shared) = &self.shared
            {
                {
                    let mut st = shared.state.lock();
                    st.shutdown = true;
                    st.active_batches.clear();
                    st.async_tasks.clear();
                }
                shared.work_cv.notify_all();
            }
            for handle in self.workers.drain(..) {
                let _ = handle.join();
            }
        }
    }
}

impl WorkerPool {
    /// `n_threads` (`Config::effective_threads()`) için iş parçacığı havuzu kurar.
    ///
    /// `n_threads <= 1` ise (veya `target_arch = "wasm32"` / `not(feature = "std")`
    /// altında) hiçbir işletim sistemi iş parçacığı başlatılmaz. İşletim sistemi yeni
    /// iş parçacığı açamazsa havuz güvenli biçimde daha az yardımcı iş parçacığına
    /// (en kötü durumda tek iş parçacığına) düşer; panik üretmez.
    #[must_use]
    pub fn new(n_threads: usize) -> Self {
        #[cfg(any(not(feature = "std"), target_arch = "wasm32"))]
        {
            let _ = n_threads;
            let scratch = Arc::new(ScratchPool::new(1));
            let buf_pool = Arc::new(DecodeBufPool::new(1));
            Self {
                n_threads: 1,
                scratch,
                buf_pool,
                shared: None,
                #[cfg(feature = "std")]
                workers: Vec::new(),
            }
        }
        #[cfg(all(feature = "std", not(target_arch = "wasm32")))]
        {
            let n_threads = n_threads.clamp(1, crate::api::MAX_THREADS);
            let scratch = Arc::new(ScratchPool::new(n_threads));
            let buf_pool = Arc::new(DecodeBufPool::new(n_threads));
            if n_threads == 1 {
                return Self {
                    n_threads: 1,
                    scratch,
                    buf_pool,
                    shared: None,
                    workers: Vec::new(),
                };
            }
            let shared = Arc::new(SharedQueue {
                state: Mutex::new(QueueState {
                    shutdown: false,
                    active_batches: Vec::new(),
                    async_tasks: VecDeque::new(),
                }),
                work_cv: Condvar::new(),
                progress_cv: Condvar::new(),
                scoped_active: CachePadded::new(AtomicUsize::new(0)),
                spawn_aktif: AtomicUsize::new(0),
                spawn_tepe: AtomicUsize::new(0),
                scoped_pool: std::sync::OnceLock::new(),
                elastik_pool: std::sync::OnceLock::new(),
            });
            let mut workers = Vec::with_capacity(n_threads - 1);
            for worker_id in 1..n_threads {
                let q = Arc::clone(&shared);
                let spawn_res = thread::Builder::new()
                    .name(alloc::format!("av1oxide-w{worker_id}"))
                    .stack_size(WORKER_STACK_SIZE)
                    .spawn(move || worker_loop(worker_id, &q));
                match spawn_res {
                    Ok(handle) => workers.push(handle),
                    Err(_) => break,
                }
            }
            if workers.is_empty() {
                return Self {
                    n_threads: 1,
                    scratch: Arc::new(ScratchPool::new(1)),
                    buf_pool,
                    shared: None,
                    workers: Vec::new(),
                };
            }
            let active_threads = workers.len() + 1;
            Self {
                n_threads: active_threads,
                scratch,
                buf_pool,
                shared: Some(shared),
                workers,
            }
        }
    }

    /// Havuzdaki etkin iş parçacığı sayısı (`1` = tek iş parçacığı).
    #[must_use]
    pub const fn n_threads(&self) -> usize {
        self.n_threads
    }

    /// Havuzda başlatılmış yardımcı iş parçacığı sayısı (`n_threads == 1` için `0`).
    #[must_use]
    pub fn spawned_workers(&self) -> usize {
        #[cfg(feature = "std")]
        {
            self.workers.len()
        }
        #[cfg(not(feature = "std"))]
        {
            0
        }
    }

    /// Paralel yürütme etkin mi (`n_threads > 1`)?
    #[must_use]
    pub const fn is_parallel(&self) -> bool {
        self.n_threads > 1
    }

    /// İşçi başına geçici tampon havuzuna erişim.
    #[must_use]
    pub fn scratch(&self) -> &ScratchPool {
        &self.scratch
    }

    /// Kareler arası çalışma ve referans tamponu yeniden kullanım havuzuna erişim (`F8b-1`).
    #[must_use]
    pub(crate) fn buf_pool(&self) -> &DecodeBufPool {
        &self.buf_pool
    }

    /// Kareler arası tampon havuzunun sahipli tutamağı (kapanışlara ucuz `Arc` kopyası olarak
    /// yakalanır; iş parçacığı açmaz, `WorkerPool` kopyalamaz).
    pub(crate) fn buf_pool_arc(&self) -> Arc<DecodeBufPool> {
        Arc::clone(&self.buf_pool)
    }

    /// Havuzun zayıf tutamağı (paylaşılan çıktı karelerinin geri dönüşü için).
    pub(crate) fn buf_pool_weak(&self) -> alloc::sync::Weak<DecodeBufPool> {
        Arc::downgrade(&self.buf_pool)
    }

    /// Dizi başlığı değişince kareler arası tampon havuzunu (sınırlı toplam boyla tutulan kare
    /// düzlemleri dışında) ve işçi geçici tamponlarını boşaltır (`F8b-1`).
    pub(crate) fn clear_buf_pool(&self) {
        self.buf_pool.clear();
        self.scratch.clear();
    }

    /// Aynı `SharedQueue` ve `ScratchPool` örneğini paylaşan, yeni işletim
    /// sistemi iş parçacığı açmayan ve düşürüldüğünde havuzu kapatmayan hafif
    /// tutamak döndürür (asenkron kare görevlerinin kare-içi `execute_tasks`
    /// çağrıları için).
    pub(crate) fn handle(&self) -> Self {
        Self {
            n_threads: self.n_threads,
            scratch: Arc::clone(&self.scratch),
            buf_pool: Arc::clone(&self.buf_pool),
            shared: self.shared.as_ref().map(Arc::clone),
            #[cfg(feature = "std")]
            workers: Vec::new(),
        }
    }

    /// Aynı `ScratchPool` örneğini paylaşan ancak görev dağıtımı yapmayan
    /// (`n_threads == 1`, `shared == None`) hafif tutamak döndürür.
    ///
    /// Kareler arası paralel boru hattında (`n_fc >= 2`), bir işçi iş parçacığı
    /// gecikmeli `apply_grain`'i kendi üzerinde yerinde (`in-place`) yürütürken
    /// diğer işçi iş parçacıklarının sonraki kareyi çekişmesiz çözebilmesi için
    /// kullanılır.
    pub(crate) fn single_thread_handle(&self) -> Self {
        Self {
            n_threads: 1,
            scratch: Arc::clone(&self.scratch),
            buf_pool: Arc::clone(&self.buf_pool),
            shared: None,
            #[cfg(feature = "std")]
            workers: Vec::new(),
        }
    }

    /// Kareler arası boru hattı (`FramePipeline`) için FIFO sırasıyla asenkron
    /// görev ekler.
    pub(crate) fn spawn_async<F>(&self, task: F)
    where
        F: FnOnce() + Send + 'static,
    {
        if let Some(shared) = &self.shared {
            shared.state.lock().async_tasks.push_back(Box::new(task));
            shared.work_cv.notify_one();
        } else {
            task();
        }
    }

    /// FIFO asenkron görev kuyruğunun başındaki görevi (henüz bir işçi tarafından
    /// alınmamışsa) çekip döndürür.
    pub(crate) fn try_pop_async_task(&self) -> Option<AsyncTaskFn> {
        let shared = self.shared.as_ref()?;
        let mut st = shared.state.lock();
        st.async_tasks.pop_front()
    }

    /// Etkin bir alt partinin hazır görevlerini yürütür ve parti bulduysa `true` döner.
    pub(crate) fn help_active_batch(&self) -> bool {
        let Some(shared) = self.shared.as_ref() else {
            return false;
        };
        let guard = shared.state.lock().acquire_active_batch();
        if let Some(g) = guard {
            if let Some(ref b) = g.batch {
                b.drain_tasks(0);
            }
            true
        } else {
            false
        }
    }

    /// Kare durumu beklenirken hazır olan kare içi partileri çalıştırır.
    pub(crate) fn help_batches_until(&self, is_done: impl Fn() -> bool) {
        let Some(shared) = &self.shared else {
            return;
        };
        loop {
            let guard = {
                let mut state = shared.state.lock();
                loop {
                    if is_done() {
                        return;
                    }
                    if let Some(guard) = state.acquire_active_batch() {
                        break guard;
                    }
                    state = shared.progress_cv.wait(state);
                }
            };
            if let Some(batch) = &guard.batch {
                batch.drain_tasks(0);
            }
        }
    }

    /// Kare durumu güncellendikten ve ilgili kilit bırakıldıktan sonra çağrılır.
    /// Kuyruk kilidi, bildirimle `help_batches_until` içindeki durum denetimini eşler.
    pub(crate) fn notify_frame_progress(&self) {
        if let Some(shared) = &self.shared {
            let _state = shared.state.lock();
            shared.progress_cv.notify_all();
        }
    }

    /// `std::thread::scope` şerit aşaması için en çok `max_extra` ek iş parçacığı
    /// rezerve eder; toplam eşzamanlı ek işçi sayısını `n_threads - 1` sınırında tutar.
    #[cfg(all(feature = "std", not(target_arch = "wasm32")))]
    pub(crate) fn acquire_scope_workers(&self, max_extra: usize) -> ScopeWorkersGuard<'_> {
        let budget = self.n_threads.saturating_sub(1);
        let cap = max_extra.min(budget);
        if cap == 0 {
            return ScopeWorkersGuard {
                counter: None,
                extra_workers: 0,
            };
        }
        let Some(shared) = &self.shared else {
            return ScopeWorkersGuard {
                counter: None,
                extra_workers: 0,
            };
        };
        let counter = &*shared.scoped_active;
        let mut cur = counter.load(Ordering::Relaxed);
        loop {
            let avail = budget.saturating_sub(cur);
            let take = avail.min(cap);
            if take == 0 {
                return ScopeWorkersGuard {
                    counter: None,
                    extra_workers: 0,
                };
            }
            match counter.compare_exchange_weak(
                cur,
                cur + take,
                Ordering::AcqRel,
                Ordering::Relaxed,
            ) {
                Ok(_) => {
                    return ScopeWorkersGuard {
                        counter: Some(counter),
                        extra_workers: take,
                    };
                }
                Err(actual) => cur = actual,
            }
        }
    }

    /// Kalıcı şerit havuzu (`n_threads - 1` iş parçacığı); kurulamazsa `None`.
    #[cfg(all(feature = "std", not(target_arch = "wasm32")))]
    fn scoped_pool(&self) -> Option<&rayon_core::ThreadPool> {
        let shared = self.shared.as_ref()?;
        shared
            .scoped_pool
            .get_or_init(|| {
                rayon_core::ThreadPoolBuilder::new()
                    .num_threads(self.n_threads.saturating_sub(1).max(1))
                    .stack_size(WORKER_STACK_SIZE)
                    .thread_name(|i| alloc::format!("av1oxide-s{i}"))
                    .build()
                    .ok()
            })
            .as_ref()
    }

    /// `n` zorunlu görevin `scoped_pool`a atıldığını sayar (kapsam bitince düşer) ve havuz boyutunu
    /// aşmadığını doğrular (`debug_assert`). Bütçe (`acquire_scope_workers`) doğru kullanılıyorsa aşılamaz.
    #[cfg(all(feature = "std", not(target_arch = "wasm32")))]
    fn spawn_say(&self, n: usize) -> SpawnSayac<'_> {
        let Some(shared) = &self.shared else {
            return SpawnSayac { sayac: None, n: 0 };
        };
        let simdi = shared.spawn_aktif.fetch_add(n, Ordering::AcqRel) + n;
        shared.spawn_tepe.fetch_max(simdi, Ordering::Relaxed);
        debug_assert!(
            simdi <= self.n_threads.saturating_sub(1).max(1),
            "şerit havuzu bütçesi aşıldı: {simdi} görev, havuz {}",
            self.n_threads.saturating_sub(1).max(1)
        );
        SpawnSayac {
            sayac: Some(&shared.spawn_aktif),
            n,
        }
    }

    /// Elastik yardımcı havuzu (`n_threads - 1` iş parçacığı); kurulamazsa `None`.
    #[cfg(all(feature = "std", not(target_arch = "wasm32")))]
    fn elastik_havuz(&self) -> Option<&rayon_core::ThreadPool> {
        let shared = self.shared.as_ref()?;
        shared
            .elastik_pool
            .get_or_init(|| {
                rayon_core::ThreadPoolBuilder::new()
                    .num_threads(self.n_threads.saturating_sub(1).max(1))
                    .stack_size(WORKER_STACK_SIZE)
                    .thread_name(|i| alloc::format!("av1oxide-e{i}"))
                    .build()
                    .ok()
            })
            .as_ref()
    }

    /// `run`'u çağıran iş parçacığında bir kez ve `n_spawn` yardımcıda çalıştırır
    /// (borçlu veriyle; kalıcı havuz yoksa `std::thread::scope`'a düşer). Dönüş:
    /// bir çalıştırma panikledi mi.
    ///
    /// **İlerleme argümanı (kilitlenmesizlik).** `scoped_pool` (`av1oxide-s*`, `n_threads - 1` iş
    /// parçacığı) yalnız bu işlevin, [`Self::scoped_run_each`]'in ve [`Self::boru_calistir`]'in
    /// zorunlu görevlerini taşır (elastik yardımcılar ayrı `elastik_pool`'dadır). Her çağıran, atacağı
    /// görev sayısını önce [`Self::acquire_scope_workers`] bekçisiyle rezerve eder; bekçi kapsam
    /// bitene dek tutulur ve toplam `n_threads - 1` ile sınırlıdır. Dolayısıyla havuzda aynı anda
    /// bekleyen/koşan görev sayısı iş parçacığı sayısını aşmaz: atılan her görev başka bir görevin
    /// bitmesini beklemeden bir iş parçacığı bulur. Kapsamın sahibi (çağıran iş parçacığı) `run`'u
    /// kendisi de koşturur; kare içi görevler yalnız daha eski karelerin (piksel, tmvs, CDF)
    /// ilerlemesini bekler, en eski uçuştaki kare hiçbir uçuştaki kareyi beklemez, bu yüzden bekleme
    /// zinciri döngüsüzdür ve her kare sahibi + başlayabilen görevleriyle ilerler.
    ///
    /// Kapsam sahibi hiçbir zaman `av1oxide-s*` iş parçacığı değildir: çağıranlar kare sahibi `w*`
    /// iş parçacığı, ana iş parçacığı ya da `akis_calistir`'in özel iş parçacığıdır. `boru_calistir`'in
    /// tüketici görevi (`s*` üzerinde koşar) `pool: None` ile kurulur ve iç içe kapsam açmaz
    /// (decode/intra.rs, `boru_calistir` çağrısındaki `SbPipe` kurulumu); kendi yuvası `boru_isci`
    /// bekçisiyle sayılır. Elastik grafik görevleri (`e*`, `decode/intra/gorev_karesi.rs`) `s*`a
    /// görev atmaz (yalnız `n_isci - 1` kipi, gorev_karesi.rs, `scoped_run` çağırır).
    /// Değişmez, `spawn_say` içindeki `debug_assert` ile denetlenir. Kanıtın kapsamadığı tek durum,
    /// bir `s*` görevinin içinde iç içe kapsam açıp bütçe beklemesi olurdu; böyle bir çağrı yoktur.
    #[cfg(all(feature = "std", not(target_arch = "wasm32")))]
    pub(crate) fn scoped_run(&self, n_spawn: usize, run: &(dyn Fn() + Sync)) -> bool {
        let _say = self.spawn_say(if self.scoped_pool().is_some() {
            n_spawn
        } else {
            0
        });
        let panicked = AtomicBool::new(false);
        let go = || {
            if std::panic::catch_unwind(std::panic::AssertUnwindSafe(run)).is_err() {
                panicked.store(true, Ordering::Release);
            }
        };
        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            if let Some(tp) = self.scoped_pool() {
                tp.in_place_scope(|s| {
                    for _ in 0..n_spawn {
                        s.spawn(|_| go());
                    }
                    go();
                });
            } else {
                thread::scope(|s| {
                    for _ in 0..n_spawn {
                        // Açılamayan işçi atlanır; kuyruğu çağıran iş parçacığı boşaltır.
                        if thread::Builder::new().spawn_scoped(s, go).is_err() {
                            break;
                        }
                    }
                    go();
                });
            }
        }));
        res.is_err() || panicked.load(Ordering::Acquire)
    }

    /// Elastik çalıştırma (M4-E): `sahip` çağıran iş parçacığında koşar ve `at` ile kalıcı havuza yardımcı
    /// görevi atar; yardımcı görevi `yardimci`yı çalıştırır (o da `at` çağırabilir). Yardımcılar FIFO
    /// sırasıyla alınır (eski karenin yardımcıları önce). Dönüş: panik oldu mu. Kalıcı havuz yoksa
    /// yalnız `sahip` koşar (`at` işlevsizdir).
    #[cfg(all(feature = "std", not(target_arch = "wasm32")))]
    pub(crate) fn elastik_kos(
        &self,
        sahip: &(dyn Fn(&(dyn Fn() + Sync)) + Sync),
        yardimci: &(dyn Fn(&(dyn Fn() + Sync)) + Sync),
    ) -> bool {
        fn at<'s>(
            s: &rayon_core::ScopeFifo<'s>,
            yardimci: &'s (dyn Fn(&(dyn Fn() + Sync)) + Sync),
        ) {
            s.spawn_fifo(move |s2| {
                let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    yardimci(&|| at(s2, yardimci));
                }));
            });
        }
        let panikledi = AtomicBool::new(false);
        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            if let Some(tp) = self.elastik_havuz() {
                tp.in_place_scope_fifo(|s| {
                    if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        sahip(&|| at(s, yardimci));
                    }))
                    .is_err()
                    {
                        panikledi.store(true, Ordering::Release);
                    }
                });
            } else {
                sahip(&|| {});
            }
        }));
        res.is_err() || panikledi.load(Ordering::Acquire)
    }

    /// SB satırı boru hattı için bir kalıcı işçi rezerve eder (tüketici iş parçacığı):
    /// havuz kurulamadıysa ya da işçi bütçesi doluysa `None`. Bekçi düşünce bütçe iade edilir.
    #[cfg(all(feature = "std", not(target_arch = "wasm32")))]
    pub(crate) fn boru_isci(&self) -> Option<ScopeWorkersGuard<'_>> {
        self.scoped_pool()?;
        let guard = self.acquire_scope_workers(1);
        (guard.extra_workers >= 1).then_some(guard)
    }

    /// `tuketici`yi kalıcı havuzdaki bir işçide, `uretici`yi çağıran iş parçacığında
    /// eşzamanlı çalıştırır ve ikisi de bitince `uretici`nin sonucunu döndürür.
    /// Çağıran, [`Self::boru_isci`] bekçisini çalışma boyunca tutmalıdır; havuz yoksa `None`.
    #[cfg(all(feature = "std", not(target_arch = "wasm32")))]
    pub(crate) fn boru_calistir<R>(
        &self,
        tuketici: impl FnOnce() + Send,
        uretici: impl FnOnce() -> R,
    ) -> Option<R> {
        let tp = self.scoped_pool()?;
        let _say = self.spawn_say(1);
        Some(tp.in_place_scope(|s| {
            s.spawn(move |_| tuketici());
            uretici()
        }))
    }

    /// [`Self::boru_calistir`]'ın özel iş parçacıklı biçimi: `tuketici` kalıcı havuzda değil, bu çağrı
    /// için açılan ayrı bir iş parçacığında koşar. Tüketici kendi içinde [`Self::scoped_run`] ile
    /// kopya/süzgeç işlerini paralel yapabilir: havuz iş parçacıkları bu işleri beklerken tüketicilerin
    /// (bloklayan) görevlerini çalmaz, böylece kare tüketicileri arasında kilitlenme olmaz.
    /// İş parçacığı açılamazsa `None` (tüketici hiç koşmaz).
    #[cfg(all(feature = "std", not(target_arch = "wasm32")))]
    pub(crate) fn akis_calistir<R>(
        &self,
        tuketici: impl FnOnce() + Send,
        uretici: impl FnOnce() -> R,
    ) -> Option<R> {
        std::thread::scope(|s| {
            let h = thread::Builder::new()
                .name(alloc::string::String::from("av1oxide-akis"))
                .stack_size(WORKER_STACK_SIZE)
                .spawn_scoped(s, tuketici)
                .ok()?;
            let r = uretici();
            // Tüketici bir panik sonucunu çağıranın yuvasına kendisi yazar; join hatası yoksayılır.
            let _ = h.join();
            Some(r)
        })
    }

    /// [`Self::scoped_run`]'ın işçi başına değiştirilebilir durumlu biçimi: `rest`'teki her
    /// öğe bir yardımcıda, `first` çağıranda `run`'a verilir.
    #[cfg(all(feature = "std", not(target_arch = "wasm32")))]
    pub(crate) fn scoped_run_each<W: Send>(
        &self,
        first: &mut W,
        rest: &mut [W],
        run: &(dyn Fn(&mut W) + Sync),
    ) -> bool {
        let _say = self.spawn_say(if self.scoped_pool().is_some() {
            rest.len()
        } else {
            0
        });
        let panicked = AtomicBool::new(false);
        let go = |w: &mut W| {
            if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| run(w))).is_err() {
                panicked.store(true, Ordering::Release);
            }
        };
        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            if let Some(tp) = self.scoped_pool() {
                tp.in_place_scope(|s| {
                    for w in rest.iter_mut() {
                        s.spawn(|_| go(w));
                    }
                    go(first);
                });
            } else {
                thread::scope(|s| {
                    for w in rest.iter_mut() {
                        if thread::Builder::new().spawn_scoped(s, || go(w)).is_err() {
                            break;
                        }
                    }
                    go(first);
                });
            }
        }));
        res.is_err() || panicked.load(Ordering::Acquire)
    }

    /// `tasks` vektöründeki her `&mut T` öğesini kalıcı `WorkerPool` iş
    /// parçacıkları üzerinde paralel (veya `n_threads == 1` / `tasks.len() <= 1`
    /// iken doğrudan çağıran iş parçacığında) `op(worker_id, task_idx, &mut T)`
    /// ile işler.
    ///
    /// ## Deterministik Hata Sözleşmesi (`BLK-08`)
    ///
    /// Birden çok görev `Err` döndürse bile her zaman **en küçük `task_idx`**
    /// indeksli görevin hatası döner (`n_threads = 1` sırasıyla %100 özdeş).
    pub fn execute_tasks<T, F>(&self, tasks: &mut Vec<T>, op: F) -> Result<()>
    where
        T: Send + 'static,
        F: Fn(usize, usize, &mut T) -> Result<()> + Send + Sync + 'static,
    {
        let n_tasks = tasks.len();
        if n_tasks == 0 {
            return Ok(());
        }
        if n_tasks == 1 || self.n_threads <= 1 {
            for (idx, item) in tasks.iter_mut().enumerate() {
                op(0, idx, item)?;
            }
            return Ok(());
        }
        let Some(shared) = &self.shared else {
            for (idx, item) in tasks.iter_mut().enumerate() {
                op(0, idx, item)?;
            }
            return Ok(());
        };

        let mut slots_vec: Vec<Mutex<Option<T>>> = Vec::new();
        slots_vec
            .try_reserve_exact(n_tasks)
            .map_err(|_| Error::AllocationFailed {
                requested: n_tasks.saturating_mul(core::mem::size_of::<Mutex<Option<T>>>()),
            })?;
        for item in tasks.drain(..) {
            slots_vec.push(Mutex::new(Some(item)));
        }
        let slots: TaskSlotList<T> = Arc::new(slots_vec);
        let slots_worker = Arc::clone(&slots);
        let first_error: FirstErrorSlot = Arc::new(Mutex::new(None));
        let first_error_worker = Arc::clone(&first_error);
        let barrier = Arc::new(BatchBarrier {
            remaining: CachePadded::new(AtomicUsize::new(n_tasks)),
            active_holders: CachePadded::new(AtomicUsize::new(0)),
            done_lock: Mutex::new(false),
            done_cv: Condvar::new(),
        });

        let batch = Arc::new(TaskBatch {
            n_tasks,
            next_task: CachePadded::new(AtomicUsize::new(0)),
            first_error_idx: CachePadded::new(AtomicUsize::new(usize::MAX)),
            first_error: Arc::clone(&first_error),
            runner: Box::new(move |worker_id: usize, idx: usize, batch_ref: &TaskBatch| {
                let mut guard = slots_worker[idx].lock();
                if let Some(ref mut item) = *guard
                    && let Err(err) = op(worker_id, idx, item)
                {
                    record_first_error(&first_error_worker, batch_ref, idx, err);
                }
            }),
            barrier: Arc::clone(&barrier),
        });

        self.dispatch_and_wait(shared, batch, &barrier);
        let had_error = first_error.lock().is_some();

        // Bariyer tamamlandı: öğeleri orijinal sırada `tasks` vektörüne geri
        // koy; tek sahip isek (`Arc::try_unwrap`) hiç kilit almadan taşı.
        match Arc::try_unwrap(slots) {
            Ok(slot_vec) => {
                for slot in slot_vec {
                    if let Some(item) = slot.into_inner() {
                        tasks.push(item);
                    }
                }
            }
            Err(slots_arc) => {
                for slot in slots_arc.iter() {
                    if let Some(item) = slot.lock().take() {
                        tasks.push(item);
                    }
                }
            }
        }
        if had_error && let Some((_, err)) = first_error.lock().take() {
            return Err(err);
        }
        Ok(())
    }

    /// Statik ömürlü (`'static`) veya `Arc` ile paylaşılan veriler üzerinde
    /// `0..n_tasks` indeksli görevleri kalıcı `WorkerPool` üzerinde paralel çalıştırır.
    pub fn execute_indexed<F>(&self, n_tasks: usize, op: F) -> Result<()>
    where
        F: Fn(usize, usize) -> Result<()> + Send + Sync + 'static,
    {
        if n_tasks == 0 {
            return Ok(());
        }
        if n_tasks == 1 || self.n_threads <= 1 {
            for idx in 0..n_tasks {
                op(0, idx)?;
            }
            return Ok(());
        }
        let Some(shared) = &self.shared else {
            for idx in 0..n_tasks {
                op(0, idx)?;
            }
            return Ok(());
        };

        let first_error: FirstErrorSlot = Arc::new(Mutex::new(None));
        let first_error_worker = Arc::clone(&first_error);
        let barrier = Arc::new(BatchBarrier {
            remaining: CachePadded::new(AtomicUsize::new(n_tasks)),
            active_holders: CachePadded::new(AtomicUsize::new(0)),
            done_lock: Mutex::new(false),
            done_cv: Condvar::new(),
        });

        let batch = Arc::new(TaskBatch {
            n_tasks,
            next_task: CachePadded::new(AtomicUsize::new(0)),
            first_error_idx: CachePadded::new(AtomicUsize::new(usize::MAX)),
            first_error: Arc::clone(&first_error),
            runner: Box::new(move |worker_id: usize, idx: usize, batch_ref: &TaskBatch| {
                if let Err(err) = op(worker_id, idx) {
                    record_first_error(&first_error_worker, batch_ref, idx, err);
                }
            }),
            barrier: Arc::clone(&barrier),
        });

        self.dispatch_and_wait(shared, batch, &barrier);
        if let Some((_, err)) = first_error.lock().take() {
            return Err(err);
        }
        Ok(())
    }

    fn dispatch_and_wait(
        &self,
        shared: &Arc<SharedQueue>,
        batch: Arc<TaskBatch>,
        barrier: &Arc<BatchBarrier>,
    ) {
        shared.state.lock().active_batches.push(Arc::clone(&batch));
        shared.work_cv.notify_all();
        shared.progress_cv.notify_all();

        // Çağıran iş parçacığı (`worker_id = 0`) kendi partisinin görevlerine
        // doğrudan katılır; böylece havuzdaki diğer tüm işçiler başka karelerle
        // meşgul olsa bile alt parti asla açlıktan kilitlenmez (deadlock = 0).
        batch.drain_tasks(0);

        // Bu partideki tüm görevlerin bitmesini bekle.
        if barrier.remaining.load(Ordering::Acquire) != 0 {
            let mut done = barrier.done_lock.lock();
            while !*done && barrier.remaining.load(Ordering::Acquire) != 0 {
                done = barrier.done_cv.wait(done);
            }
        }

        {
            let mut st = shared.state.lock();
            st.active_batches.retain(|b| !Arc::ptr_eq(b, &batch));
        }
        drop(batch);

        // Tüm işçi/yardımcı iş parçacıklarının kendi `Arc<TaskBatch>` klonlarını
        // (`BatchHolderGuard`) tamamen düşürmesini bekle; bu nokta geçildiğinde
        // `runner` kapanışının yakaladığı tüm `Arc` referansları tek-sahiplidir.
        if barrier.active_holders.load(Ordering::Acquire) != 0 {
            let mut done = barrier.done_lock.lock();
            while barrier.active_holders.load(Ordering::Acquire) != 0 {
                done = barrier.done_cv.wait(done);
            }
        }
    }
}

#[cfg(all(feature = "std", not(target_arch = "wasm32")))]
fn worker_loop(worker_id: usize, shared: &SharedQueue) {
    enum WorkItem {
        Batch(BatchHolderGuard),
        Async(AsyncTaskFn),
    }
    loop {
        let item = {
            let mut st = shared.state.lock();
            loop {
                if st.shutdown {
                    return;
                }
                if let Some(guard) = st.acquire_active_batch() {
                    break WorkItem::Batch(guard);
                }
                if let Some(task) = st.async_tasks.pop_front() {
                    break WorkItem::Async(task);
                }
                st = shared.work_cv.wait(st);
            }
        };
        match item {
            WorkItem::Batch(guard) => {
                if let Some(ref batch) = guard.batch {
                    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        batch.drain_tasks(worker_id);
                    }));
                }
                drop(guard);
            }
            WorkItem::Async(task) => {
                let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(task));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use alloc::vec;
    #[cfg(feature = "std")]
    use alloc::vec::Vec;

    use super::WorkerPool;
    #[cfg(feature = "std")]
    use crate::error::Error;

    #[test]
    fn tek_thread_havuzu_yardimci_thread_acmaz() {
        let pool = WorkerPool::new(1);
        assert_eq!(pool.n_threads(), 1);
        assert_eq!(pool.spawned_workers(), 0);
        assert!(!pool.is_parallel());
        let mut items = vec![1usize, 2, 3, 4];
        pool.execute_tasks(&mut items, |_wid, idx, val| {
            *val += idx * 10;
            Ok(())
        })
        .expect("tek thread çalışmalı");
        assert_eq!(items, vec![1, 12, 23, 34]);
    }

    #[test]
    fn gorev_sayaci_son_indekste_tasmaz() {
        use super::{BatchBarrier, Condvar, Mutex, TaskBatch};
        use alloc::{boxed::Box, sync::Arc};
        use core::sync::atomic::{AtomicUsize, Ordering};
        use crossbeam_utils::CachePadded;

        for (first_error_idx, expected_calls) in [(usize::MAX, 2), (0, 0)] {
            let calls = Arc::new(AtomicUsize::new(0));
            let worker_calls = Arc::clone(&calls);
            let batch = TaskBatch {
                n_tasks: usize::MAX,
                next_task: CachePadded::new(AtomicUsize::new(usize::MAX - 2)),
                first_error_idx: CachePadded::new(AtomicUsize::new(first_error_idx)),
                first_error: Arc::new(Mutex::new(None)),
                runner: Box::new(move |_, idx, _| {
                    assert!(idx >= usize::MAX - 2);
                    worker_calls.fetch_add(1, Ordering::Relaxed);
                }),
                barrier: Arc::new(BatchBarrier {
                    remaining: CachePadded::new(AtomicUsize::new(2)),
                    active_holders: CachePadded::new(AtomicUsize::new(0)),
                    done_lock: Mutex::new(false),
                    done_cv: Condvar::new(),
                }),
            };
            batch.drain_tasks(0);
            assert_eq!(batch.next_task.load(Ordering::Relaxed), usize::MAX);
            assert_eq!(batch.barrier.remaining.load(Ordering::Relaxed), 0);
            assert_eq!(calls.load(Ordering::Relaxed), expected_calls);
        }
    }

    #[cfg(feature = "std")]
    #[test]
    fn cok_thread_havuzu_tum_gorevleri_ve_en_kucuk_indeksli_hatayi_belirlenimli_dondurur() {
        let pool = WorkerPool::new(4);
        assert_eq!(pool.n_threads(), 4);
        assert_eq!(pool.spawned_workers(), 3);
        assert!(pool.is_parallel());

        let mut items: Vec<usize> = (0..32).collect();
        pool.execute_tasks(&mut items, |wid, idx, val| {
            assert!(wid < 4);
            *val = idx * 3 + 1;
            Ok(())
        })
        .expect("paralel görevler tamamlanmalı");
        for (idx, &v) in items.iter().enumerate() {
            assert_eq!(v, idx * 3 + 1);
        }

        // Birden fazla görev hata verdiğinde her zaman en küçük indeksli (idx=3)
        // görevin hatası dönmelidir.
        let tekrar = if cfg!(miri) { 4 } else { 16 };
        for _ in 0..tekrar {
            let mut err_items: Vec<usize> = (0..24).collect();
            let res = pool.execute_tasks(&mut err_items, |_wid, idx, _val| {
                if idx == 7 {
                    return Err(Error::InvalidData("hata-7"));
                }
                if idx == 3 {
                    return Err(Error::InvalidData("hata-3"));
                }
                if idx == 15 {
                    return Err(Error::InvalidData("hata-15"));
                }
                Ok(())
            });
            assert_eq!(res, Err(Error::InvalidData("hata-3")));
            assert_eq!(err_items.len(), 24);
        }
    }

    #[cfg(feature = "std")]
    #[test]
    fn ardisik_hizli_kucuk_parti_kusaklar_arasi_yaris_ve_underflow_uretmez() {
        let pool = WorkerPool::new(if cfg!(miri) { 4 } else { 8 });
        let turlar = if cfg!(miri) { 32usize } else { 5_000usize };
        for round in 0..turlar {
            let n_tasks = 2 + (round % 16);
            let mut items: Vec<usize> = (0..n_tasks).collect();
            pool.execute_tasks(&mut items, move |_wid, idx, val| {
                *val = round.wrapping_mul(31).wrapping_add(idx);
                Ok(())
            })
            .expect("ardışık küçük parti tamamlanmalı");
            assert_eq!(items.len(), n_tasks);
            for (idx, &v) in items.iter().enumerate() {
                assert_eq!(v, round.wrapping_mul(31).wrapping_add(idx));
            }
        }
    }

    #[cfg(feature = "std")]
    #[test]
    fn ic_ice_paralel_kare_ve_alt_parti_gorevleri_kilitlenmeden_tamamlanir() {
        use std::sync::{Arc, Condvar, Mutex};
        let thread_list: &[usize] = if cfg!(miri) { &[2, 4] } else { &[2, 4, 8] };
        let n_frames = if cfg!(miri) { 8usize } else { 32usize };
        for &n_threads in thread_list {
            let pool = WorkerPool::new(n_threads);
            let done_count = Arc::new((Mutex::new(0usize), Condvar::new()));
            let sums = Arc::new(Mutex::new(vec![0usize; n_frames]));
            for f_idx in 0..n_frames {
                let sub_pool = pool.handle();
                let dc = Arc::clone(&done_count);
                let sums_ref = Arc::clone(&sums);
                pool.spawn_async(move || {
                    let mut tiles: Vec<usize> = (0..12).collect();
                    sub_pool
                        .execute_tasks(&mut tiles, move |_wid, t_idx, val| {
                            *val = (f_idx + 1) * 100 + t_idx;
                            Ok(())
                        })
                        .expect("iç içe alt parti çalışmalı");
                    let total: usize = tiles.into_iter().sum();
                    sums_ref.lock().unwrap()[f_idx] = total;
                    let mut c = dc.0.lock().unwrap();
                    *c += 1;
                    dc.1.notify_all();
                });
            }
            let mut c = done_count.0.lock().unwrap();
            while *c < n_frames {
                c = done_count.1.wait(c).unwrap();
            }
            let results = sums.lock().unwrap();
            for (f_idx, &total) in results.iter().enumerate() {
                let expected: usize = (0..12).map(|t| (f_idx + 1) * 100 + t).sum();
                assert_eq!(total, expected);
            }
        }
    }

    #[cfg(all(feature = "std", not(target_arch = "wasm32")))]
    #[test]
    fn kare_bekleyeni_sonradan_hazir_olan_partiye_katilir() {
        use core::cell::Cell;
        use core::sync::atomic::{AtomicBool, Ordering};
        use std::sync::{Arc, Condvar, Mutex, mpsc};
        use std::time::Duration;

        let pool = WorkerPool::new(2);
        assert_eq!(pool.spawned_workers(), 1);
        let (start_tx, start_rx) = mpsc::channel();
        let (result_tx, result_rx) = mpsc::channel();
        let done = Arc::new(AtomicBool::new(false));
        let worker_done = Arc::clone(&done);
        let worker_pool = pool.handle();
        pool.spawn_async(move || {
            start_rx.recv().expect("kare bekleyeni başlamalı");
            let barrier = (Mutex::new(0), Condvar::new());
            let result = worker_pool.execute_indexed(2, move |_, _| {
                let (entered, ready) = &barrier;
                let mut entered = entered.lock().unwrap();
                *entered += 1;
                ready.notify_all();
                let (entered, _) = ready
                    .wait_timeout_while(entered, Duration::from_secs(5), |n| *n < 2)
                    .unwrap();
                if *entered < 2 {
                    return Err(Error::InvalidState("kare bekleyeni partiye katılmadı"));
                }
                Ok(())
            });
            result_tx.send(result).unwrap();
            worker_done.store(true, Ordering::Release);
            worker_pool.notify_frame_progress();
        });

        let start = Cell::new(Some(start_tx));
        pool.help_batches_until(|| {
            if let Some(tx) = start.take() {
                tx.send(()).unwrap();
            }
            done.load(Ordering::Acquire)
        });
        assert_eq!(result_rx.recv().unwrap(), Ok(()));
    }

    #[cfg(feature = "std")]
    #[test]
    fn execute_indexed_en_kucuk_indeksli_hatayi_belirlenimli_dondurur() {
        let pool = WorkerPool::new(4);
        let tekrar = if cfg!(miri) { 4 } else { 16 };
        for _ in 0..tekrar {
            let res = pool.execute_indexed(24, |_wid, idx| {
                if idx == 11 {
                    return Err(Error::InvalidData("idx-11"));
                }
                if idx == 4 {
                    return Err(Error::InvalidData("idx-4"));
                }
                if idx == 19 {
                    return Err(Error::InvalidData("idx-19"));
                }
                Ok(())
            });
            assert_eq!(res, Err(Error::InvalidData("idx-4")));
        }
    }

    #[cfg(all(feature = "std", not(target_arch = "wasm32")))]
    #[test]
    fn scope_workers_butcesi_n_threads_sinirini_asmaz_ve_drop_ile_iade_edilir() {
        let pool = WorkerPool::new(4);
        let g1 = pool.acquire_scope_workers(2);
        assert_eq!(g1.total_threads(), 3);
        let g2 = pool.acquire_scope_workers(3);
        assert_eq!(g2.total_threads(), 2);
        let g3 = pool.acquire_scope_workers(2);
        assert_eq!(g3.total_threads(), 1);
        drop(g2);
        let g4 = pool.acquire_scope_workers(2);
        assert_eq!(g4.total_threads(), 2);
        drop(g1);
        drop(g3);
        drop(g4);
        let g_full = pool.acquire_scope_workers(8);
        assert_eq!(g_full.total_threads(), 4);
    }

    /// Şerit havuzu değişmezi: bekçiyle atılan görev sayısı havuz boyutunu aşmaz ve eşzamanlı çok
    /// sayıda kare sahibi (küçük havuz, `n_fc` > 1 benzeri) zaman aşımına uğramadan tamamlanır.
    #[cfg(all(feature = "std", not(target_arch = "wasm32")))]
    #[test]
    fn serit_havuzu_degismezi_kucuk_havuzda_kilitlenmez() {
        use core::sync::atomic::{AtomicUsize, Ordering};
        for n_threads in [2usize, 3] {
            let pool = WorkerPool::new(n_threads);
            let (tx, rx) = std::sync::mpsc::channel();
            let pool_ref = &pool;
            std::thread::scope(|sc| {
                for sahip in 0..4usize {
                    let tx = tx.clone();
                    sc.spawn(move || {
                        let sayac = AtomicUsize::new(0);
                        for _ in 0..200 {
                            let g = pool_ref.acquire_scope_workers(n_threads - 1);
                            let run = || {
                                // Koşan görev kısa süre bloklanır (başka kare beklemesini taklit eder).
                                sayac.fetch_add(1, Ordering::Relaxed);
                                std::thread::yield_now();
                            };
                            let panik = pool_ref.scoped_run(g.total_threads() - 1, &run);
                            assert!(!panik);
                            drop(g);
                        }
                        tx.send(sahip).unwrap();
                    });
                }
                for _ in 0..4 {
                    rx.recv_timeout(std::time::Duration::from_secs(120))
                        .expect("şerit havuzu kilitlendi (zaman aşımı)");
                }
            });
            let tepe = pool
                .shared
                .as_ref()
                .map_or(0, |s| s.spawn_tepe.load(Ordering::Relaxed));
            assert!(tepe < n_threads, "tepe {tepe} > havuz {}", n_threads - 1);
        }
    }

    /// Bütçesiz (rezervasyonsuz) fazla görev atmak hata ayıklama derlemesinde yakalanır.
    #[cfg(all(feature = "std", not(target_arch = "wasm32"), debug_assertions))]
    #[test]
    #[should_panic(expected = "şerit havuzu bütçesi aşıldı")]
    fn serit_havuzu_butce_asimi_yakalanir() {
        let pool = WorkerPool::new(3);
        let _ = pool.scoped_run(5, &|| {});
    }

    #[cfg(feature = "std")]
    #[test]
    fn panikleyen_paralel_gorev_hata_dondurur_ve_havuzu_saglam_birakir() {
        let pool = WorkerPool::new(2);
        let mut items = vec![10usize, 20usize];
        let res = pool.execute_tasks(&mut items, |_wid, idx, val| {
            if idx == 1 {
                panic!("test-paralel-panik");
            }
            *val += 1;
            Ok(())
        });
        assert_eq!(
            res,
            Err(Error::InvalidState("paralel işçi görevi panikledi"))
        );

        let res_idx = pool.execute_indexed(2, |_wid, idx| {
            if idx == 0 {
                panic!("test-indexed-panik");
            }
            Ok(())
        });
        assert_eq!(
            res_idx,
            Err(Error::InvalidState("paralel işçi görevi panikledi"))
        );

        // Panik sonrasında havuz işçileri canlı kalmalı ve sonraki partiyi normal çözmelidir.
        let mut healthy = vec![1usize, 2, 3, 4];
        pool.execute_tasks(&mut healthy, |_wid, idx, val| {
            *val = idx + 100;
            Ok(())
        })
        .expect("panik sonrası havuz sağlıklı çalışmalı");
        assert_eq!(healthy, vec![100, 101, 102, 103]);
    }
}
