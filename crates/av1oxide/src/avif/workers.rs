//! AVIF grid karoları için yeniden kullanılabilen yardımcı işçiler.

#![forbid(unsafe_code)]

use alloc::sync::Arc;
use rayon_core::{ThreadPool, ThreadPoolBuilder};
use std::sync::Mutex;

pub(super) const MAX_GRID_PIXELS: u64 = 128 * 128;

const MAX_HELPERS: usize = 31;
static POOL: Mutex<Option<Arc<ThreadPool>>> = Mutex::new(None);

pub(super) fn get_pool(helpers: usize) -> Option<Arc<ThreadPool>> {
    // Rayon işçisinde kapsamın bekleyişi başka Rayon görevlerini yürütebilir.
    if !(1..=MAX_HELPERS).contains(&helpers) || rayon_core::current_thread_index().is_some() {
        return None;
    }
    let mut cached = POOL.try_lock().ok()?;
    if let Some(pool) = cached.as_ref() {
        // Kullanımdaki havuzu beklemektense bu çağrı için standart işçileri kullan.
        if Arc::strong_count(pool) != 1 {
            return None;
        }
        if pool.current_num_threads() >= helpers {
            return Some(Arc::clone(pool));
        }
    }
    let pool = Arc::new(
        ThreadPoolBuilder::new()
            .num_threads(helpers)
            .stack_size(crate::thread::WORKER_STACK_SIZE)
            .thread_name(|index| alloc::format!("av1oxide-avif-{index}"))
            .build()
            .ok()?,
    );
    *cached = Some(Arc::clone(&pool));
    Some(pool)
}
