//! Platforma ve özellik kipine duyarlı senkronizasyon sarmalayıcısı
//! (`Mutex`, `MutexGuard`, `Condvar`, `OnceLock`).
//!
//! - `feature = "std"` + `not(target_arch = "wasm32")`: `parking_lot` (`0.12`,
//!   `default-features = false`) ve `std::sync::OnceLock`.
//! - `feature = "std"` + `target_arch = "wasm32"`: `std::sync` ilkelleri.
//! - `not(feature = "std")` (`#![no_std] + alloc`): `%100 #![forbid(unsafe_code)]`
//!   `crossbeam_utils::atomic::AtomicCell` + `Backoff` tabanlı `Send + Sync` kilit ve
//!   tek seferlik kurulum hücresi.

#![forbid(unsafe_code)]

#[cfg(all(feature = "std", not(target_arch = "wasm32"), miri))]
use parking_lot as _;

#[cfg(all(feature = "std", not(target_arch = "wasm32"), not(miri)))]
mod imp {
    pub(crate) use std::sync::OnceLock;

    /// Karşılıklı dışlama kilidi (`parking_lot::Mutex` sarmalayıcısı).
    #[derive(Debug, Default)]
    pub(crate) struct Mutex<T>(parking_lot::Mutex<T>);

    /// Kilit bekçisi (`parking_lot::MutexGuard`).
    pub(crate) type MutexGuard<'a, T> = parking_lot::MutexGuard<'a, T>;

    impl<T> Mutex<T> {
        /// Yeni bir `Mutex` oluşturur.
        #[inline]
        pub(crate) const fn new(val: T) -> Self {
            Self(parking_lot::Mutex::new(val))
        }

        /// Kilidi alır ve zehirlenme sarmalaması olmadan bekçi döndürür.
        #[inline]
        pub(crate) fn lock(&self) -> MutexGuard<'_, T> {
            self.0.lock()
        }

        /// Kilit boştaysa alır; doluysa beklemeden `None` döner.
        #[inline]
        pub(crate) fn try_lock(&self) -> Option<MutexGuard<'_, T>> {
            self.0.try_lock()
        }

        /// Kilidi tüketerek iç değeri kilitsiz biçimde döndürür.
        #[inline]
        pub(crate) fn into_inner(self) -> T {
            self.0.into_inner()
        }
    }

    /// Koşul değişkeni (`parking_lot::Condvar` sarmalayıcısı).
    #[derive(Debug, Default)]
    pub(crate) struct Condvar(parking_lot::Condvar);

    impl Condvar {
        /// Yeni bir `Condvar` oluşturur.
        #[inline]
        pub(crate) const fn new() -> Self {
            Self(parking_lot::Condvar::new())
        }

        /// Bildirim gelene kadar bekçiyi serbest bırakıp uyur ve yeniden kilitler.
        #[inline]
        pub(crate) fn wait<'a, T>(&self, mut guard: MutexGuard<'a, T>) -> MutexGuard<'a, T> {
            self.0.wait(&mut guard);
            guard
        }

        /// Bekleyen tek bir iş parçacığını uyandırır.
        #[inline]
        #[allow(dead_code)]
        pub(crate) fn notify_one(&self) {
            self.0.notify_one();
        }

        /// Bekleyen tüm iş parçacıklarını uyandırır.
        #[inline]
        pub(crate) fn notify_all(&self) {
            self.0.notify_all();
        }
    }
}

#[cfg(all(feature = "std", any(target_arch = "wasm32", miri)))]
mod imp {
    pub(crate) use std::sync::OnceLock;

    /// Karşılıklı dışlama kilidi (`std::sync::Mutex` sarmalayıcısı).
    #[derive(Debug, Default)]
    pub(crate) struct Mutex<T>(std::sync::Mutex<T>);

    /// Kilit bekçisi (`std::sync::MutexGuard`).
    pub(crate) type MutexGuard<'a, T> = std::sync::MutexGuard<'a, T>;

    impl<T> Mutex<T> {
        /// Yeni bir `Mutex` oluşturur.
        #[inline]
        pub(crate) const fn new(val: T) -> Self {
            Self(std::sync::Mutex::new(val))
        }

        /// Kilidi alır ve zehirlenme durumunda iç veriyi kurtararak bekçi döndürür.
        #[inline]
        pub(crate) fn lock(&self) -> MutexGuard<'_, T> {
            self.0
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
        }

        /// Kilit boştaysa alır (zehirlenmişse iç veriyi kurtarır); doluysa `None` döner.
        #[inline]
        #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
        pub(crate) fn try_lock(&self) -> Option<MutexGuard<'_, T>> {
            match self.0.try_lock() {
                Ok(g) => Some(g),
                Err(std::sync::TryLockError::Poisoned(e)) => Some(e.into_inner()),
                Err(std::sync::TryLockError::WouldBlock) => None,
            }
        }

        /// Kilidi tüketerek iç değeri döndürür.
        #[inline]
        pub(crate) fn into_inner(self) -> T {
            self.0
                .into_inner()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
        }
    }

    /// Koşul değişkeni (`std::sync::Condvar` sarmalayıcısı).
    #[derive(Debug, Default)]
    pub(crate) struct Condvar(std::sync::Condvar);

    impl Condvar {
        /// Yeni bir `Condvar` oluşturur.
        #[inline]
        pub(crate) const fn new() -> Self {
            Self(std::sync::Condvar::new())
        }

        /// Bildirim gelene kadar bekçiyi serbest bırakıp uyur ve yeniden kilitler.
        #[inline]
        pub(crate) fn wait<'a, T>(&self, guard: MutexGuard<'a, T>) -> MutexGuard<'a, T> {
            self.0
                .wait(guard)
                .unwrap_or_else(std::sync::PoisonError::into_inner)
        }

        /// Bekleyen tek bir iş parçacığını uyandırır.
        #[inline]
        #[allow(dead_code)]
        pub(crate) fn notify_one(&self) {
            self.0.notify_one();
        }

        /// Bekleyen tüm iş parçacıklarını uyandırır.
        #[inline]
        pub(crate) fn notify_all(&self) {
            self.0.notify_all();
        }
    }
}

#[cfg(not(feature = "std"))]
mod imp {
    use alloc::boxed::Box;
    use core::fmt;
    use core::ops::{Deref, DerefMut};
    use core::sync::atomic::{AtomicBool, Ordering};
    use crossbeam_utils::Backoff;
    use crossbeam_utils::atomic::AtomicCell;

    /// `%100 #![forbid(unsafe_code)]`, `Send + Sync` `no_std` karşılıklı dışlama kilidi.
    ///
    /// `[usize; 2]` dolgusu `AtomicCell` boyutunu `> size_of::<usize>()` tutarak
    /// `crossbeam_utils`'in tamsayı `transmute_copy` yolunu devre dışı bırakır ve
    /// işaretçi/referans türlerinde Strict Provenance bilgisini korur.
    pub(crate) struct Mutex<T> {
        cell: AtomicCell<Option<(T, [usize; 2])>>,
    }

    impl<T: Default> Default for Mutex<T> {
        fn default() -> Self {
            Self::new(T::default())
        }
    }

    impl<T: fmt::Debug> fmt::Debug for Mutex<T> {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.debug_struct("Mutex").finish_non_exhaustive()
        }
    }

    /// `no_std` [`Mutex`] kilit bekçisi; düşürüldüğünde değeri atomik olarak geri bırakır.
    pub(crate) struct MutexGuard<'a, T> {
        mutex: &'a Mutex<T>,
        val: Option<T>,
    }

    impl<T> Deref for MutexGuard<'_, T> {
        type Target = T;

        #[inline]
        fn deref(&self) -> &Self::Target {
            self.val.as_ref().expect("MutexGuard invariant")
        }
    }

    impl<T> DerefMut for MutexGuard<'_, T> {
        #[inline]
        fn deref_mut(&mut self) -> &mut Self::Target {
            self.val.as_mut().expect("MutexGuard invariant")
        }
    }

    impl<T> Drop for MutexGuard<'_, T> {
        #[inline]
        fn drop(&mut self) {
            if let Some(val) = self.val.take() {
                self.mutex.cell.store(Some((val, [0; 2])));
            }
        }
    }

    impl<T> Mutex<T> {
        /// Yeni bir `Mutex` oluşturur.
        #[inline]
        pub(crate) const fn new(val: T) -> Self {
            Self {
                cell: AtomicCell::new(Some((val, [0; 2]))),
            }
        }

        /// Kilidi alır ve RAII bekçisi döndürür.
        #[inline]
        pub(crate) fn lock(&self) -> MutexGuard<'_, T> {
            let backoff = Backoff::new();
            loop {
                if let Some((val, _)) = self.cell.take() {
                    return MutexGuard {
                        mutex: self,
                        val: Some(val),
                    };
                }
                backoff.snooze();
            }
        }

        /// Kilidi tüketerek iç değeri döndürür.
        #[inline]
        pub(crate) fn into_inner(self) -> T {
            self.cell.into_inner().expect("Mutex invariant").0
        }
    }

    /// Tek iş parçacıklı `no_std` koşul değişkeni geri-düşüşü.
    #[derive(Debug, Default)]
    pub(crate) struct Condvar;

    impl Condvar {
        /// Yeni bir `Condvar` oluşturur.
        #[inline]
        pub(crate) const fn new() -> Self {
            Self
        }

        /// Tek iş parçacıklı kipte uyuma olmaksızın bekçiyi geri döndürür.
        #[inline]
        pub(crate) fn wait<'a, T>(&self, guard: MutexGuard<'a, T>) -> MutexGuard<'a, T> {
            guard
        }

        /// Tek iş parçacıklı kipte boş işlemdir.
        #[inline]
        #[allow(dead_code)]
        pub(crate) fn notify_one(&self) {}

        /// Tek iş parçacıklı kipte boş işlemdir.
        #[inline]
        pub(crate) fn notify_all(&self) {}
    }

    /// `%100 #![forbid(unsafe_code)]`, kilitsiz hızlı yollu `no_std` tek seferlik hücre.
    ///
    /// `[usize; 2]` dolgusu `AtomicCell` boyutunu `> size_of::<usize>()` tutarak
    /// `&'static T` referansının Strict Provenance bilgisini korur.
    pub(crate) struct OnceLock<T: 'static> {
        cell: AtomicCell<(Option<&'static T>, [usize; 2])>,
        ready: AtomicBool,
        init_lock: AtomicBool,
    }

    impl<T: 'static> OnceLock<T> {
        /// Boş `OnceLock` oluşturur.
        #[inline]
        pub(crate) const fn new() -> Self {
            Self {
                cell: AtomicCell::new((None, [0; 2])),
                ready: AtomicBool::new(false),
                init_lock: AtomicBool::new(false),
            }
        }

        /// Hücre başlatılmışsa `'static` referansını, değilse `None` döndürür
        /// (`std::sync::OnceLock::get` ile aynı anlam).
        #[inline]
        pub(crate) fn get(&self) -> Option<&'static T> {
            if self.ready.load(Ordering::Acquire) {
                self.cell.load().0
            } else {
                None
            }
        }

        /// Hücre boşsa `f` ile tek seferlik başlatır ve `'static` referansını döndürür.
        pub(crate) fn get_or_init<F: FnOnce() -> T>(&self, f: F) -> &'static T {
            if self.ready.load(Ordering::Acquire)
                && let Some(val) = self.cell.load().0
            {
                return val;
            }
            let backoff = Backoff::new();
            while self
                .init_lock
                .compare_exchange_weak(false, true, Ordering::Acquire, Ordering::Relaxed)
                .is_err()
            {
                if self.ready.load(Ordering::Acquire)
                    && let Some(val) = self.cell.load().0
                {
                    return val;
                }
                backoff.snooze();
            }
            struct Unlock<'a>(&'a AtomicBool);
            impl Drop for Unlock<'_> {
                fn drop(&mut self) {
                    self.0.store(false, Ordering::Release);
                }
            }
            let _unlock = Unlock(&self.init_lock);
            if self.ready.load(Ordering::Acquire)
                && let Some(val) = self.cell.load().0
            {
                return val;
            }
            let leaked: &'static T = Box::leak(Box::new(f()));
            self.cell.store((Some(leaked), [0; 2]));
            self.ready.store(true, Ordering::Release);
            leaked
        }
    }
}

#[allow(unused_imports)]
pub(crate) use imp::{Condvar, Mutex, MutexGuard, OnceLock};

#[cfg(test)]
mod tests {
    use super::{Condvar, Mutex, OnceLock};
    use alloc::format;

    #[test]
    fn mutex_lock_deref_drop_into_inner_ve_debug() {
        let m: Mutex<u32> = Mutex::default();
        assert_eq!(*m.lock(), 0);
        {
            let mut g = m.lock();
            *g = 42;
            assert_eq!(*g, 42);
        }
        {
            let mut g = m.lock();
            *g += 8;
        }
        let dbg = format!("{m:?}");
        assert!(dbg.contains("Mutex"));
        assert_eq!(m.into_inner(), 50);
    }

    #[test]
    fn condvar_wait_ve_notify() {
        let cv = Condvar::new();
        let dbg = format!("{cv:?}");
        assert!(dbg.contains("Condvar"));

        #[cfg(feature = "std")]
        {
            use alloc::sync::Arc;
            let pair = Arc::new((Mutex::new(false), Condvar::new()));
            let pair_w = Arc::clone(&pair);
            let handle = std::thread::spawn(move || {
                let (lock, cvar) = &*pair_w;
                let mut started = lock.lock();
                *started = true;
                drop(started);
                cvar.notify_one();
                cvar.notify_all();
            });
            let (lock, cvar) = &*pair;
            let mut started = lock.lock();
            while !*started {
                started = cvar.wait(started);
            }
            assert!(*started);
            handle.join().unwrap();
        }

        #[cfg(not(feature = "std"))]
        {
            let m = Mutex::new(false);
            let mut g = m.lock();
            *g = true;
            let g = cv.wait(g);
            assert!(*g);
            drop(g);
            cv.notify_one();
            cv.notify_all();
        }
    }

    #[test]
    fn oncelock_get_or_init_tek_seferlik_kurulum() {
        static CELL: OnceLock<u64> = OnceLock::new();
        #[cfg(feature = "std")]
        {
            let panic_res = std::panic::catch_unwind(|| {
                CELL.get_or_init(|| panic!("oncelock test panic"));
            });
            assert!(panic_res.is_err());
        }
        assert!(CELL.get().is_none());
        let v1 = CELL.get_or_init(|| 0xDEAD_BEEF);
        let v2 = CELL.get_or_init(|| 0x1234_5678);
        assert_eq!(*v1, 0xDEAD_BEEF);
        assert_eq!(*v2, 0xDEAD_BEEF);
        assert!(core::ptr::eq(v1, v2));
        assert!(CELL.get().is_some_and(|v| core::ptr::eq(v, v1)));
    }
}
