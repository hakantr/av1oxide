//! Derlenen mimarinin CPU düzeyleri: "her düzeyde aynı sonuç" testlerinin tek listesi.
//!
//! `CpuLevel::ALL` yalnız x86 düzeyleridir. `aarch64`'te bu düzeylerin hepsi NEON bitini
//! kapatır; o listeyle dönen test aynı skaler yolu altı kez koşar, NEON'a hiç girmez.
//!
//! Dosya hem entegrasyon testlerine (`common::cpu_duzeyi`) hem kütüphane içi testlere
//! (`crate::cpu::test_duzeyi`) derlenir; tipler üst modülden gelir.

#![forbid(unsafe_code)]

use super::{CpuFlags, CpuLevel};

/// Bu mimarinin düzeyleri, düşükten yükseğe (`none`, `neon`, `dotprod`).
#[cfg(target_arch = "aarch64")]
pub const MIMARI_DUZEYLERI: &[CpuLevel] = &CpuLevel::ALL_ARM;

/// Bu mimarinin düzeyleri, düşükten yükseğe (`none` … `avx512icl`).
#[cfg(not(target_arch = "aarch64"))]
pub const MIMARI_DUZEYLERI: &[CpuLevel] = &CpuLevel::ALL;

/// Bu mimarinin dav1d bayrak değerinden küme; tanımsız bitler atılır.
#[must_use]
pub const fn mimari_bayraklari(bits: u32) -> CpuFlags {
    if cfg!(target_arch = "aarch64") {
        CpuFlags::from_dav1d_arm_bits(bits)
    } else {
        CpuFlags::from_dav1d_x86_bits(bits)
    }
}
