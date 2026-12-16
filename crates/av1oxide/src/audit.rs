//! Denetim (audit) defteri: `unsafe` muafiyetleri ve doğrulama izleri (F1.5 / S15.2).
//!
//! ## Neden gerekli?
//!
//! - **GUV-02:** Mümkün olan modüllerde `#![forbid(unsafe_code)]`; SIMD/FFI ve
//!   özel tampon modülleri için **ayrı `unsafe` sınırı** tanımlanır. Hangi
//!   modülün muaf olduğu ve **neden** olduğu yazılı olmadan hiçbir modül muaf
//!   sayılmaz.
//! - **GUV-04:** `unsafe` sınırı küçük, tek yönlü ve gerekçeli olur; her
//!   `unsafe` bloğu `// SAFETY:` yorumu taşır.
//! - **GUV-08 (dürüstlük):** "kendi kodumuzda `unsafe` yok" demek, "binary'de
//!   hiç `unsafe` yok" demek **değildir** (`std` içindeki `unsafe` kullanımı
//!   bu defterin kapsamı dışındadır, ama raporda ayrıca belirtilir).
//!
//! ## F1.5 durumu
//!
//! **S15.2**'de kayıt boştu (hiç `unsafe` yoktu). **S15.4** ile x86_64 CDEF AVX2
//! pilotu eklendi ve deftere **tek** kayıt girdi; **S15.5** MC'yi ekledi.
//! **F3b (P25):** Rust 1.99.1'de işaretçisiz intrinsic'ler güvenli
//! `#[target_feature]` bağlamında güvenlidir (target_feature 1.1); `unsafe`
//! yalnız işaretçi alan yükleme/saklama intrinsic'lerinde (`dsp/x86/mem.rs`)
//! ve belirteçli girişlerdeki tek `#[target_feature]` çağrısında
//! (`dsp/x86/cdef.rs`, `dsp/x86/mc.rs`) kalır. Kayıt gerekçe + faz taşır
//! (GUV-03). Testler, `src/` altındaki her dosyanın bir `unsafe` politikası
//! (yasak ya da kayıtlı muafiyet) bildirdiğini ve her bloğun üç cümleli
//! `// SAFETY:` şablonunu (ADR-0003 §2.4) taşıdığını **ölçer**.

#![forbid(unsafe_code)]

/// Envanter belgesi ile kaynak ağacını senkron tutan denetim (S15.6).
#[cfg(all(test, feature = "std"))]
mod envanter;

/// `unsafe` kullanımına izin verilen modülün kaydı.
///
/// Kayıt, "izin var" demekle kalmaz; **gerekçeyi** ve **hangi fazda** verildiğini
/// de taşır (GUV-03: gerekçe "daha hızlı olabilir" olamaz — profil sonucu veya
/// donanım zorunluluğu olmalıdır).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UnsafeExemption {
    /// Crate'e göre modül yolu (ör. `dsp/x86.rs`).
    pub module: &'static str,
    /// Muafiyetin gerekçesi (profil sonucu veya donanım zorunluluğu).
    pub reason: &'static str,
    /// Muafiyetin verildiği adım/faz (ör. `S15.6`, `F4`).
    pub phase: &'static str,
}

/// `unsafe` muafiyet defteri.
///
/// **S15.4:** x86_64 CDEF AVX2 pilotu. **S15.5:** aynı sınır içinde MC
/// (`put_8tap_regular`, 8-bit AVX2) eklendi. **F3b (P25):** gerekçeler Rust
/// 1.99.1'e göre yenilendi ve işaretçili yükleme/saklama `dsp/x86/mem.rs`'te
/// toplandı. **F3d (P27):** yalnız test derlemesine giren x86 sözlük lane
/// testleri (`dsp/x86/sozluk.rs`, `cfg(test)`) eklendi. Kapsam bilinçli olarak
/// dardır: `unsafe` yalnız bu dört dosyadadır;
/// kardeş modüller (`dsp/x86.rs`, `dsp.rs`, `dsp/cdef.rs`,
/// `dsp/mc.rs`, `dsp/scalar/*`) ve diğer tüm modüller
/// `#![forbid(unsafe_code)]` (ya da `deny`) taşır.
pub const UNSAFE_EXEMPTIONS: &[UnsafeExemption] = &[
    UnsafeExemption {
        module: "decode/progress.rs",
        reason: "Alan M4: ilerlemeli paylaşılan referans verisi (dav1d `Dav1dThreadPicture::progress`): piksel düzlemleri ve 8x8 temporal MV ızgarası. \
                 Bir kare bitmeden bağımlı karelere yayınlanır; yazar benzersiz jetonla yalnız yayınlanmamış bölgeye ham işaretçiyle yazar, okuyucu \
                 Acquire ile gördüğü yayınlanmış öneki dilim olarak okur. Tek `ProgBuf<T>` içinde 2 `unsafe` blok (yazma kopyası, önek dilimi); \
                 `unsafe impl`/`extern` yoktur, `Send`/`Sync` `AtomicPtr` ile otomatiktir. Protokol `loom`, `miri` ve TSan ile denetlenir. \
                 Gerekçe: MC çekirdekleri sürekli düzlem + adım bekler; bant başına sahiplik (`split_at_mut`) 8-tap pencere sınırını aşan okuma ve \
                 `Arc<RefFrame>` ömrü nedeniyle uygulanamaz (tasarım belgesi `mt_yeniden_tasarim.md` §4.2).",
        phase: "M4",
    },
    UnsafeExemption {
        module: "capi/ffi.rs",
        reason: "libdav1d (7.0.0) C-ABI uyumluluk katmanı FFI sınır dosyası: 19 adet `#[cfg_attr(feature = \"capi\", unsafe(no_mangle))]` \
                 ile dışa aktarılan `pub unsafe extern \"C\" fn` C giriş noktası + 1 adet `unsafe extern \"C\" fn` VaList köprüsü \
                 (`20` `unsafe extern \"C\" fn`, `1` `unsafe extern \"C\" fn(...)` geri çağrı tipi) ve `35` adet `// SAFETY:` belgeli \
                 `unsafe` blokta C çağıranı tarafından verilen ham işaretçilerin null/boyut doğrulaması sonrası okunması/yazılması ve \
                 düşebilir tahsis ile `Box::into_raw`/`Box::from_raw` tabanlı atomik `Dav1dRef` referans sayımı; \
                 kardeş modüller (`capi.rs`, `capi/types.rs`, `capi/convert.rs`) `%100 #![forbid(unsafe_code)]` altındadır.",
        phase: "v0.2.0",
    },
    UnsafeExemption {
        module: "dsp/arm/mem.rs",
        reason: "ARM64 NEON (`aarch64`) sabit boyutlu dizi yükleme/saklama yardımcıları (`vld1*`/`vst1*` üzerinde `&[T; N]` / `&mut [T; N]`) \
                 ve `NeonToken`-kapılı `fn(...)` yuva giriş köprüleri (`cdef`, `cdef16`, `pal`, `refmvs` çekirdekleri `%100 #![forbid(unsafe_code)]` \
                 ile derlenir; `dsp/arm/` altındaki tek `unsafe` sınır dosyasıdır, P51 / F5a).",
        phase: "P51",
    },
    UnsafeExemption {
        module: "dsp/arm/giris.rs",
        reason: "ARM64 NEON / DOTPROD (`aarch64`) yuva giriş köprüleri ve sabit boyutlu dizi saklama yardımcıları (F5b–F5d): \
                 her köprü güvenli kodla O(1) sözleşmeyi denetler (dışı skalere devreder), sonra `%100 #![forbid(unsafe_code)]` \
                 `#[target_feature]` gövdesini çağırır; adresler yalnız `NeonToken` / `DotprodToken` ile verilir (P52+).",
        phase: "P52",
    },
    UnsafeExemption {
        module: "dsp/x86/buyutme.rs",
        reason: "AVX2 superres büyütme girişi (buyut_giris): güvenli #[target_feature(enable = \"avx2\")] \
                 gövdesini AVX2'siz bağlamdan çağırmak Rust 1.99.1'de unsafe gerektirir; tek çağrı yalnız Avx2Token ile verilen \
                 girişlerdedir, gövde unsafe içermez (P33). P36: AVX512ICL girişleri (buyut_giris_icl) de bu modüldedir (paylaşılan AVX2 gövdelerinin iç bağlantısı için); \
                 tek çağrı yalnız Avx512IclToken ile verilen girişlerdedir.",
        phase: "P33/P36",
    },
    UnsafeExemption {
        module: "dsp/x86/buyutme_ssse3.rs",
        reason: "SSSE3 superres büyütme girişi (buyut_giris): \
                 güvenli #[target_feature(enable = \"ssse3\")] gövdesini SSSE3'süz bağlamdan çağırmak Rust 1.99.1'de unsafe \
                 gerektirir; tek çağrı yalnız Ssse3Token ile verilen girişlerdedir, gövde unsafe içermez (P35).",
        phase: "P35",
    },
    UnsafeExemption {
        module: "dsp/x86/buyutme16.rs",
        reason: "AVX2 MC 16 bpc girişleri (buyut16_giris): güvenli #[target_feature(enable = \"avx2\")] \
                 gövdesini AVX2'siz bağlamdan çağırmak Rust 1.99.1'de unsafe gerektirir; tek çağrı yalnız Avx2Token \
                 ile verilen girişlerdedir, gövdeler unsafe içermez (P34). P36: AVX512ICL girişleri (buyut16_giris_icl) de bu modüldedir (paylaşılan AVX2 gövdelerinin iç bağlantısı için); \
                 tek çağrı yalnız Avx512IclToken ile verilen girişlerdedir.",
        phase: "P34/P36",
    },
    UnsafeExemption {
        module: "dsp/x86/buyutme16_ssse3.rs",
        reason: "SSSE3 16 bpc superres büyütme girişi (buyut16_giris): \
                 güvenli #[target_feature(enable = \"ssse3\")] gövdesini SSSE3'süz bağlamdan çağırmak Rust 1.99.1'de unsafe \
                 gerektirir; tek çağrı yalnız Ssse3Token ile verilen girişlerdedir, gövde unsafe içermez (P35).",
        phase: "P35",
    },
    UnsafeExemption {
        module: "dsp/x86/cdef.rs",
        reason: "AVX2 CDEF girişleri (find_dir_entry, filter_entry, süper blok döngüsü sb8): \
                 güvenli #[target_feature(enable = \"avx2\")] çekirdeğini AVX2'siz bağlamdan çağırmak \
                 Rust 1.99.1'de unsafe gerektirir (target_feature 1.1); bu tek çağrı yalnız \
                 Avx2Token ile verilen girişlerdedir, çekirdek ve döngü gövdeleri unsafe içermez \
                 (S15.4 pilotu, F3b; sb8: Aşama 2 CDEF-V0).",
        phase: "S15.4/P25",
    },
    UnsafeExemption {
        module: "dsp/x86/cdef_avx512.rs",
        reason: "AVX512ICL CDEF yön ve filtre girişleri: hedef özellikli güvenli \
                 çekirdekler yalnız Avx512IclToken ile verilen girişlerden çağrılır. \
                 Yön aramasında hizasız satır okumalarından önce sekiz satırın \
                 okuma aralığı denetlenir.",
        phase: "P30",
    },
    UnsafeExemption {
        module: "dsp/x86/cdef_sse.rs",
        reason: "SSSE3 ve SSE4.1 CDEF girişleri (find_dir/find_dir16/filter/filter16 \
                 *_ssse3_entry, *_sse41_entry, SSSE3 süper blok döngüsü sb8): güvenli \
                 #[target_feature(enable = \"ssse3\" | \"sse4.1\")] çekirdeğini o özellik \
                 olmadan çağırmak Rust 1.99.1'de unsafe gerektirir; tek çağrı yalnız Ssse3Token / \
                 Sse41Token ile verilen girişlerdedir, çekirdek ve döngü gövdeleri unsafe içermez \
                 (F4-CDEF c; sb8: Aşama 2 CDEF-S3).",
        phase: "P30",
    },
    UnsafeExemption {
        module: "dsp/x86/fg.rs",
        reason: "AVX2 film grain girişleri (grain_y_giris, grain_uv_*_giris, fgy_giris, fguv_*_giris): \
                 güvenli #[target_feature(enable = \"avx2\")] gövdelerini AVX2'siz bağlamdan çağırmak Rust 1.99.1'de \
                 unsafe gerektirir; tek çağrı yalnız Avx2Token ile verilen girişlerdedir, gövdeler unsafe içermez (P39).",
        phase: "P39",
    },
    UnsafeExemption {
        module: "dsp/x86/fg16.rs",
        reason: "AVX2 film grain 16 bpc (10/12 bit) girişleri (grain_y_giris, grain_uv_*_giris, fgy_giris, fguv_*_giris): \
                 güvenli #[target_feature(enable = \"avx2\")] gövdelerini AVX2'siz bağlamdan çağırmak Rust 1.99.1'de \
                 unsafe gerektirir; tek çağrı yalnız Avx2Token ile verilen girişlerdedir, gövdeler unsafe içermez (P42).",
        phase: "P42",
    },
    UnsafeExemption {
        module: "dsp/x86/fg16_avx512.rs",
        reason: "AVX512ICL film grain 16 bpc (10/12 bit) girişleri (fgy_giris, fguv_*_giris): \
                 güvenli #[target_feature(enable = \"avx512f,avx512bw,avx512vl,avx512vbmi\")] gövdelerini AVX-512'siz bağlamdan çağırmak Rust 1.99.1'de \
                 unsafe gerektirir; tek çağrı yalnız Avx512IclToken ile verilen girişlerdedir, gövdeler unsafe içermez (P42).",
        phase: "P42",
    },
    UnsafeExemption {
        module: "dsp/x86/fg16_ssse3.rs",
        reason: "SSSE3 film grain 16 bpc (10/12 bit) girişleri (grain_y_giris, grain_uv_*_giris, fgy_giris, fguv_*_giris): \
                 güvenli #[target_feature(enable = \"ssse3\")] gövdelerini SSSE3'süz bağlamdan çağırmak Rust 1.99.1'de \
                 unsafe gerektirir; tek çağrı yalnız Ssse3Token ile verilen girişlerdedir, gövdeler unsafe içermez (P42).",
        phase: "P42",
    },
    UnsafeExemption {
        module: "dsp/x86/fg_avx512.rs",
        reason: "AVX512ICL film grain 8 bpc girişleri (fgy_giris, fguv_*_giris): \
                 güvenli #[target_feature(enable = \"avx512f,avx512bw,avx512vl,avx512vbmi\")] gövdelerini AVX-512'siz bağlamdan çağırmak Rust 1.99.1'de \
                 unsafe gerektirir; tek çağrı yalnız Avx512IclToken ile verilen girişlerdedir, gövdeler unsafe içermez (P41).",
        phase: "P41",
    },
    UnsafeExemption {
        module: "dsp/x86/fg_ssse3.rs",
        reason: "SSSE3 film grain girişleri (grain_y_giris, grain_uv_*_giris, fgy_giris, fguv_*_giris): \
                 güvenli #[target_feature(enable = \"ssse3\")] gövdelerini SSSE3'süz bağlamdan çağırmak Rust 1.99.1'de \
                 unsafe gerektirir; tek çağrı yalnız Ssse3Token ile verilen girişlerdedir, gövdeler unsafe içermez (P41).",
        phase: "P41",
    },
    UnsafeExemption {
        module: "dsp/x86/ipred.rs",
        reason: "AVX2 8 bpc intra tahmin girişleri (intra_pred[14], cfl_ac[3], cfl_pred[4], pal_pred; 22 kayıt): \
                 güvenli #[target_feature(enable = \"avx2\")] gövdelerini AVX2'siz bağlamdan çağırmak Rust 1.100.0'da \
                 unsafe gerektirir; tek çağrı yalnız Avx2Token ile verilen girişlerdedir, gövdeler unsafe içermez (P45).",
        phase: "P45",
    },
    UnsafeExemption {
        module: "dsp/x86/ipred16.rs",
        reason: "AVX2 16 bpc (10/12 bit ortak) intra tahmin girişleri (intra_pred[14], cfl_ac[3], cfl_pred[4], pal_pred; 22 kayıt / 44 yuva): \
                 güvenli #[target_feature(enable = \"avx2\")] gövdelerini AVX2'siz bağlamdan çağırmak Rust 1.100.0'da \
                 unsafe gerektirir; tek çağrı yalnız Avx2Token ile verilen girişlerdedir, gövdeler unsafe içermez (P45).",
        phase: "P45",
    },
    UnsafeExemption {
        module: "dsp/x86/ipred16_avx512.rs",
        reason: "AVX512ICL 16 bpc (10/12 bit ortak) intra tahmin girişleri (Paeth, Smooth, SmoothH, SmoothV, Z1, Z2, Z3, Filter + pal_pred; 9 kayıt / 18 yuva): \
                 güvenli #[target_feature(enable = \"avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni\")] gövdelerini AVX-512'siz bağlamdan çağırmak Rust 1.100.0'da \
                 unsafe gerektirir; tek çağrı yalnız Avx512IclToken ile verilen girişlerdedir, gövdeler unsafe içermez (P45).",
        phase: "P45",
    },
    UnsafeExemption {
        module: "dsp/x86/ipred16_ssse3.rs",
        reason: "SSSE3 16 bpc (10/12 bit ortak) intra tahmin girişleri (intra_pred[14], cfl_ac[3], cfl_pred[4], pal_pred; 22 kayıt / 44 yuva): \
                 güvenli #[target_feature(enable = \"ssse3\")] gövdelerini SSSE3'süz bağlamdan çağırmak Rust 1.100.0'da \
                 unsafe gerektirir; tek çağrı yalnız Ssse3Token ile verilen girişlerdedir, gövdeler unsafe içermez (P45).",
        phase: "P45",
    },
    UnsafeExemption {
        module: "dsp/x86/ipred_avx512.rs",
        reason: "AVX512ICL 8 bpc intra tahmin girişleri (intra_pred[14] + pal_pred; 15 kayıt): \
                 güvenli #[target_feature(enable = \"avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni\")] gövdelerini AVX-512'siz bağlamdan çağırmak Rust 1.100.0'da \
                 unsafe gerektirir; tek çağrı yalnız Avx512IclToken ile verilen girişlerdedir, gövdeler unsafe içermez (P45).",
        phase: "P45",
    },
    UnsafeExemption {
        module: "dsp/x86/ipred_ssse3.rs",
        reason: "SSSE3 8 bpc intra tahmin girişleri (intra_pred[14], cfl_ac[3], cfl_pred[4], pal_pred; 22 kayıt): \
                 güvenli #[target_feature(enable = \"ssse3\")] gövdelerini SSSE3'süz bağlamdan çağırmak Rust 1.100.0'da \
                 unsafe gerektirir; tek çağrı yalnız Ssse3Token ile verilen girişlerdedir, gövdeler unsafe içermez (P45).",
        phase: "P45",
    },
    UnsafeExemption {
        module: "dsp/x86/itx.rs",
        reason: "AVX2 8 bpc w, h <= 16 WHT-dışı ters dönüşüm girişleri (itx8_avx2_giris): \
                 güvenli #[target_feature(enable = \"avx2\")] gövdesini AVX2'siz bağlamdan çağırmak Rust 1.100.0'da \
                 unsafe gerektirir; tek çağrı yalnız Avx2Token ile verilen girişlerdedir, gövdeler unsafe içermez (P43).",
        phase: "P43",
    },
    UnsafeExemption {
        module: "dsp/x86/itx16_10.rs",
        reason: "AVX2 10 bpc WHT-dışı (w, h <= 16, 140 kayıt) ters dönüşüm girişi (itx10_avx2_giris): \
                 güvenli #[target_feature(enable = \"avx2\")] gövdesini AVX2'siz bağlamdan çağırmak Rust 1.100.0'da \
                 unsafe gerektirir; tek çağrı yalnız Avx2Token ile verilen girişlerdedir, gövdeler unsafe içermez (P44).",
        phase: "P44",
    },
    UnsafeExemption {
        module: "dsp/x86/itx16_10_buyuk.rs",
        reason: "AVX2 10 bpc büyük boyutlu (32/64 nokta, 15 kayıt) ters dönüşüm girişi (itx10_buyuk_avx2_giris): \
                 güvenli #[target_feature(enable = \"avx2\")] gövdesini AVX2'siz bağlamdan çağırmak Rust 1.100.0'da \
                 unsafe gerektirir; tek çağrı yalnız Avx2Token ile verilen girişlerdedir, gövdeler unsafe içermez (P44).",
        phase: "P44",
    },
    UnsafeExemption {
        module: "dsp/x86/itx16_12.rs",
        reason: "AVX2 12 bpc WHT-dışı (w, h <= 16, 140 kayıt) ters dönüşüm girişi (itx12_avx2_giris): \
                 güvenli #[target_feature(enable = \"avx2\")] gövdesini AVX2'siz bağlamdan çağırmak Rust 1.100.0'da \
                 unsafe gerektirir; tek çağrı yalnız Avx2Token ile verilen girişlerdedir, gövdeler unsafe içermez (P44).",
        phase: "P44",
    },
    UnsafeExemption {
        module: "dsp/x86/itx16_12_buyuk.rs",
        reason: "AVX2 12 bpc büyük boyutlu (32/64 nokta, 15 kayıt) ters dönüşüm girişi (itx12_buyuk_avx2_giris): \
                 güvenli #[target_feature(enable = \"avx2\")] gövdesini AVX2'siz bağlamdan çağırmak Rust 1.100.0'da \
                 unsafe gerektirir; tek çağrı yalnız Avx2Token ile verilen girişlerdedir, gövdeler unsafe içermez (P44).",
        phase: "P44",
    },
    UnsafeExemption {
        module: "dsp/x86/itx16_avx512.rs",
        reason: "AVX512ICL 10 bpc WHT-dışı (8 <= w, h <= 16, 60 kayıt) ters dönüşüm girişi (itx10_avx512_giris): \
                 güvenli #[target_feature(enable = \"avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni\")] gövdesini AVX-512'siz bağlamdan çağırmak Rust 1.100.0'da \
                 unsafe gerektirir; tek çağrı yalnız Avx512IclToken ile verilen girişlerdedir, gövdeler unsafe içermez (P44).",
        phase: "P44",
    },
    UnsafeExemption {
        module: "dsp/x86/itx16_buyuk_avx512.rs",
        reason: "AVX512ICL 10 bpc büyük boyutlu (32/64 nokta, 15 kayıt) ve 12 bpc DCT_DCT (16x32, 32x16, 32x32, 3 kayıt) ters dönüşüm girişleri (itx10_buyuk_avx512_giris, itx12::itx12_avx512_giris): \
                 güvenli #[target_feature(enable = \"avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni\")] gövdesini AVX-512'siz bağlamdan çağırmak Rust 1.100.0'da \
                 unsafe gerektirir; tek çağrı yalnız Avx512IclToken ile verilen girişlerdedir, gövdeler unsafe içermez (P44).",
        phase: "P44",
    },
    UnsafeExemption {
        module: "dsp/x86/itx16_buyuk_sse4.rs",
        reason: "SSE4.1 10 bpc büyük boyutlu (32/64 nokta, 15 kayıt) ters dönüşüm girişi (itx10_buyuk_sse4_giris): \
                 güvenli #[target_feature(enable = \"sse4.1\")] gövdesini SSE4.1'siz bağlamdan çağırmak Rust 1.100.0'da \
                 unsafe gerektirir; tek çağrı yalnız Sse41Token ile verilen girişlerdedir, gövdeler unsafe içermez (P43).",
        phase: "P43",
    },
    UnsafeExemption {
        module: "dsp/x86/itx16_sse4.rs",
        reason: "SSE4.1 10 bpc WHT-dışı (w, h <= 16, 140 kayıt) ters dönüşüm girişi (itx10_sse4_giris): \
                 güvenli #[target_feature(enable = \"sse4.1\")] gövdesini SSE4.1'siz bağlamdan çağırmak Rust 1.100.0'da \
                 unsafe gerektirir; tek çağrı yalnız Sse41Token ile verilen girişlerdedir, gövdeler unsafe içermez (P43).",
        phase: "P43",
    },
    UnsafeExemption {
        module: "dsp/x86/itx_avx512.rs",
        reason: "AVX512ICL 8 bpc w, h <= 16 WHT-dışı ters dönüşüm girişleri (itx8_avx512_giris, 140 kayıt): \
                 güvenli #[target_feature(enable = \"avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni\")] gövdesini AVX-512'siz bağlamdan çağırmak Rust 1.100.0'da \
                 unsafe gerektirir; tek çağrı yalnız Avx512IclToken ile verilen girişlerdedir, gövdeler unsafe içermez (P43).",
        phase: "P43",
    },
    UnsafeExemption {
        module: "dsp/x86/itx_buyuk.rs",
        reason: "AVX2 8 bpc max(w, h) in {32, 64} büyük ters dönüşüm girişleri (itx8_buyuk_avx2_giris): \
                 güvenli #[target_feature(enable = \"avx2\")] gövdesini AVX2'siz bağlamdan çağırmak Rust 1.100.0'da \
                 unsafe gerektirir; tek çağrı yalnız Avx2Token ile verilen girişlerdedir, gövdeler unsafe içermez (P43).",
        phase: "P43",
    },
    UnsafeExemption {
        module: "dsp/x86/itx_buyuk_avx512.rs",
        reason: "AVX512ICL 8 bpc max(w, h) in {32, 64} büyük ters dönüşüm girişleri (itx8_buyuk_avx512_giris, 15 kayıt): \
                 güvenli #[target_feature(enable = \"avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni\")] gövdesini AVX-512'siz bağlamdan çağırmak Rust 1.100.0'da \
                 unsafe gerektirir; tek çağrı yalnız Avx512IclToken ile verilen girişlerdedir, gövdeler unsafe içermez (P43).",
        phase: "P43",
    },
    UnsafeExemption {
        module: "dsp/x86/itx_buyuk_ssse3.rs",
        reason: "SSSE3 8 bpc büyük boyutlu (32/64 nokta, 15 kayıt) ters dönüşüm girişi (itx8_buyuk_ssse3_giris): \
                 güvenli #[target_feature(enable = \"ssse3\")] gövdesini SSSE3'süz bağlamdan çağırmak Rust 1.100.0'da \
                 unsafe gerektirir; tek çağrı yalnız Ssse3Token ile verilen girişlerdedir, gövdeler unsafe içermez (P43).",
        phase: "P43",
    },
    UnsafeExemption {
        module: "dsp/x86/itx_ssse3.rs",
        reason: "SSSE3 8 bpc WHT-dışı (w, h <= 16, 140 kayıt) ters dönüşüm girişi (itx8_ssse3_giris): \
                 güvenli #[target_feature(enable = \"ssse3\")] gövdesini SSSE3'süz bağlamdan çağırmak Rust 1.100.0'da \
                 unsafe gerektirir; tek çağrı yalnız Ssse3Token ile verilen girişlerdedir, gövdeler unsafe içermez (P43).",
        phase: "P43",
    },
    UnsafeExemption {
        module: "dsp/x86/itx_wht.rs",
        reason: "SSE2 ve AVX2 kayıpsız TX_4X4 × WHT_WHT ters dönüşüm girişleri (wht8_sse2_giris, wht16_sse2_giris, wht8_avx2_giris, wht16_avx2_giris): \
                 güvenli #[target_feature(enable = \"sse2\" | \"avx2\")] gövdelerini o özellikler olmadan çağırmak Rust 1.99.1'de \
                 unsafe gerektirir; tek çağrı yalnız Sse2Token / Avx2Token ile verilen girişlerdedir, gövdeler unsafe içermez (P43).",
        phase: "P43",
    },
    UnsafeExemption {
        module: "dsp/x86/lf.rs",
        reason: "AVX2 8 bpc loop_filter_sb girişi (lpf_sb_8bpc_avx2, 4 kayıt): güvenli #[target_feature(enable = \"avx2\")] \
                 gövdesini AVX2'siz bağlamdan çağırmak Rust 1.100.0'da unsafe gerektirir; tek çağrı yalnız Avx2Token \
                 ile verilen girişlerdedir, gövde unsafe içermez (P46).",
        phase: "P46",
    },
    UnsafeExemption {
        module: "dsp/x86/lf16.rs",
        reason: "AVX2 16 bpc loop_filter_sb girişleri (lpf_{h,v}_sb_{y,uv}_16bpc_avx2, 4 kayıt / 8 yuva @10+@12): güvenli #[target_feature(enable = \"avx2\")] \
                 gövdelerini AVX2'siz bağlamdan çağırmak Rust 1.100.0'da unsafe gerektirir; tek çağrı yalnız Avx2Token \
                 ile verilen girişlerdedir, gövdeler unsafe içermez (P46).",
        phase: "P46",
    },
    UnsafeExemption {
        module: "dsp/x86/lf16_avx512.rs",
        reason: "AVX512ICL 16 bpc loop_filter_sb girişleri (lpf_{h,v}_sb_{y,uv}_16bpc_avx512icl, 4 kayıt / 8 yuva @10+@12): güvenli #[target_feature(enable = \"avx512f,avx512bw,avx512vl,avx512vbmi\")] \
                 gövdelerini AVX-512'siz bağlamdan çağırmak Rust 1.100.0'da unsafe gerektirir; tek çağrı yalnız Avx512IclToken \
                 ile verilen girişlerdedir, gövdeler unsafe içermez (P46).",
        phase: "P46",
    },
    UnsafeExemption {
        module: "dsp/x86/lf16_ssse3.rs",
        reason: "SSSE3 16 bpc loop_filter_sb girişleri (lpf_{h,v}_sb_{y,uv}_16bpc_ssse3, 4 kayıt / 8 yuva @10+@12): güvenli #[target_feature(enable = \"ssse3\")] \
                 gövdelerini SSSE3'süz bağlamdan çağırmak Rust 1.100.0'da unsafe gerektirir; tek çağrı yalnız Ssse3Token \
                 ile verilen girişlerdedir, gövdeler unsafe içermez (P46).",
        phase: "P46",
    },
    UnsafeExemption {
        module: "dsp/x86/lf_avx512.rs",
        reason: "AVX512ICL 8 bpc loop_filter_sb girişi (lpf_sb_8bpc_avx512icl, 4 kayıt): güvenli #[target_feature(enable = \"avx512f,avx512bw,avx512vl,avx512vbmi\")] \
                 gövdesini AVX-512'siz bağlamdan çağırmak Rust 1.100.0'da unsafe gerektirir; tek çağrı yalnız Avx512IclToken \
                 ile verilen girişlerdedir, gövde unsafe içermez (P46).",
        phase: "P46",
    },
    UnsafeExemption {
        module: "dsp/x86/lf_ssse3.rs",
        reason: "SSSE3 8 bpc loop_filter_sb girişi (lpf_sb_8bpc_ssse3, 4 kayıt): güvenli #[target_feature(enable = \"ssse3\")] \
                 gövdesini SSSE3'süz bağlamdan çağırmak Rust 1.100.0'da unsafe gerektirir; tek çağrı yalnız Ssse3Token \
                 ile verilen girişlerdedir, gövde unsafe içermez (P46).",
        phase: "P46",
    },
    UnsafeExemption {
        module: "dsp/x86/lr.rs",
        reason: "AVX2 8 bpc loop restoration girişleri (wiener_8bpc_avx2, sgr_8bpc_avx2, 5 kayıt): güvenli #[target_feature(enable = \"avx2\")] \
                 gövdelerini AVX2'siz bağlamdan çağırmak Rust 1.100.0'da unsafe gerektirir; tek çağrı yalnız Avx2Token \
                 ile verilen girişlerdedir, gövdeler unsafe içermez (P46).",
        phase: "P46",
    },
    UnsafeExemption {
        module: "dsp/x86/lr16.rs",
        reason: "AVX2 16 bpc loop restoration girişleri (wiener_16bpc_avx2, sgr_*_16bpc_avx2, 5 kayıt / 7 yuva): güvenli #[target_feature(enable = \"avx2\")] \
                 gövdelerini AVX2'siz bağlamdan çağırmak Rust 1.100.0'da unsafe gerektirir; tek çağrı yalnız Avx2Token \
                 ile verilen girişlerdedir, gövdeler unsafe içermez (P46).",
        phase: "P46",
    },
    UnsafeExemption {
        module: "dsp/x86/lr16_avx512.rs",
        reason: "AVX512ICL 16 bpc loop restoration girişleri (wiener_16bpc_avx512icl, sgr_*_16bpc_avx512icl, 5 kayıt / 7 yuva): güvenli #[target_feature(enable = \"avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni\")] \
                 gövdelerini AVX-512'siz bağlamdan çağırmak Rust 1.100.0'da unsafe gerektirir; tek çağrı yalnız Avx512IclToken \
                 ile verilen girişlerdedir, gövdeler unsafe içermez (P46).",
        phase: "P46",
    },
    UnsafeExemption {
        module: "dsp/x86/lr16_ssse3.rs",
        reason: "SSSE3 16 bpc loop restoration girişleri (wiener_16bpc_ssse3, sgr_*_16bpc_ssse3, 5 kayıt / 7 yuva): güvenli #[target_feature(enable = \"ssse3\")] \
                 gövdelerini SSSE3'süz bağlamdan çağırmak Rust 1.100.0'da unsafe gerektirir; tek çağrı yalnız Ssse3Token \
                 ile verilen girişlerdedir, gövdeler unsafe içermez (P46).",
        phase: "P46",
    },
    UnsafeExemption {
        module: "dsp/x86/lr_avx512.rs",
        reason: "AVX512ICL 8 bpc loop restoration girişleri (wiener_filter7_8bpc_avx512icl, sgr_8bpc_avx512, 4 kayıt / 5 yuva): güvenli #[target_feature(enable = \"avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni\")] \
                 gövdelerini AVX-512'siz bağlamdan çağırmak Rust 1.100.0'da unsafe gerektirir; tek çağrı yalnız Avx512IclToken \
                 ile verilen girişlerdedir, gövdeler unsafe içermez (P46).",
        phase: "P46",
    },
    UnsafeExemption {
        module: "dsp/x86/lr_sse2.rs",
        reason: "SSE2 8 bpc loop restoration Wiener girişi (wiener_8bpc_sse2, 2 kayıt): güvenli #[target_feature(enable = \"sse2\")] \
                 gövdesini SSE2'siz bağlamdan çağırmak Rust 1.100.0'da unsafe gerektirir; tek çağrı yalnız Sse2Token \
                 ile verilen girişlerdedir, gövde unsafe içermez (P46).",
        phase: "P46",
    },
    UnsafeExemption {
        module: "dsp/x86/lr_ssse3.rs",
        reason: "SSSE3 8 bpc loop restoration girişleri (wiener_8bpc_ssse3, sgr_8bpc_ssse3, 5 kayıt): güvenli #[target_feature(enable = \"ssse3\")] \
                 gövdelerini SSSE3'süz bağlamdan çağırmak Rust 1.100.0'da unsafe gerektirir; tek çağrı yalnız Ssse3Token \
                 ile verilen girişlerdedir, gövdeler unsafe içermez (P46).",
        phase: "P46",
    },
    UnsafeExemption {
        module: "dsp/x86/mc.rs",
        reason: "AVX2 MC girişleri (put_giris, prep_giris, put_8tap_regular_prepared): \
                 güvenli #[target_feature(enable = \"avx2\")] çekirdeğini AVX2'siz bağlamdan \
                 çağırmak Rust 1.99.1'de unsafe gerektirir; tek çağrı yalnız Avx2Token ile \
                 verilen girişlerdedir, gövdeler unsafe içermez (S15.5 pilotu, F3b; P32 \
                 kopyasız 8 bpc put/prep). P36: AVX512ICL girişleri (put_giris_icl, prep_giris_icl) de bu modüldedir (paylaşılan AVX2 gövdelerinin iç bağlantısı için); \
                 tek çağrı yalnız Avx512IclToken ile verilen girişlerdedir.",
        phase: "S15.5/P25/P32/P36",
    },
    UnsafeExemption {
        module: "dsp/x86/mc16.rs",
        reason: "AVX2 MC 16 bpc girişleri (put16_giris, prep16_giris): güvenli #[target_feature(enable = \"avx2\")] \
                 gövdesini AVX2'siz bağlamdan çağırmak Rust 1.99.1'de unsafe gerektirir; tek çağrı yalnız Avx2Token ile verilen \
                 girişlerdedir, gövdeler unsafe içermez (P34). P36: AVX512ICL girişleri (put16_giris_icl, prep16_giris_icl) de bu modüldedir (paylaşılan AVX2 gövdelerinin iç bağlantısı için); \
                 tek çağrı yalnız Avx512IclToken ile verilen girişlerdedir.",
        phase: "P34/P36",
    },
    UnsafeExemption {
        module: "dsp/x86/mc16_bilesik.rs",
        reason: "AVX2 MC 16 bpc bileşik girişleri (avg16_giris, w_avg16_giris, mask16_giris, w_mask16_giris): \
                 güvenli #[target_feature(enable = \"avx2\")] gövdesini AVX2'siz bağlamdan çağırmak Rust 1.99.1'de unsafe \
                 gerektirir; tek çağrı yalnız Avx2Token ile verilen girişlerdedir, gövdeler unsafe içermez (P34). P36: AVX512ICL girişleri (avg16_giris_icl, w_avg16_giris_icl, mask16_giris_icl, w_mask16_giris_icl) de bu modüldedir (paylaşılan AVX2 gövdelerinin iç bağlantısı için); \
                 tek çağrı yalnız Avx512IclToken ile verilen girişlerdedir.",
        phase: "P34/P36",
    },
    UnsafeExemption {
        module: "dsp/x86/mc16_bilesik_ssse3.rs",
        reason: "SSSE3 MC 16 bpc bileşik girişleri (avg16_giris, w_avg16_giris, mask16_giris, w_mask16_giris): \
                 güvenli #[target_feature(enable = \"ssse3\")] gövdesini SSSE3'süz bağlamdan çağırmak Rust 1.99.1'de unsafe \
                 gerektirir; tek çağrı yalnız Ssse3Token ile verilen girişlerdedir, gövdeler unsafe içermez (P35).",
        phase: "P35",
    },
    UnsafeExemption {
        module: "dsp/x86/mc16_karisim.rs",
        reason: "AVX2 MC 16 bpc karışım girişleri (blend16_giris, blend_v16_giris, blend_h16_giris): \
                 güvenli #[target_feature(enable = \"avx2\")] gövdesini AVX2'siz bağlamdan çağırmak Rust 1.99.1'de unsafe \
                 gerektirir; tek çağrı yalnız Avx2Token ile verilen girişlerdedir, gövdeler unsafe içermez (P34). P36: AVX512ICL girişleri (blend16_giris_icl, blend_v16_giris_icl, blend_h16_giris_icl) de bu modüldedir (paylaşılan AVX2 gövdelerinin iç bağlantısı için); \
                 tek çağrı yalnız Avx512IclToken ile verilen girişlerdedir.",
        phase: "P34/P36",
    },
    UnsafeExemption {
        module: "dsp/x86/mc16_karisim_ssse3.rs",
        reason: "SSSE3 MC 16 bpc karışım girişleri (blend16_giris, blend_v16_giris, blend_h16_giris): \
                 güvenli #[target_feature(enable = \"ssse3\")] gövdesini SSSE3'süz bağlamdan çağırmak Rust 1.99.1'de unsafe \
                 gerektirir; tek çağrı yalnız Ssse3Token ile verilen girişlerdedir, gövdeler unsafe içermez (P35).",
        phase: "P35",
    },
    UnsafeExemption {
        module: "dsp/x86/mc16_kenar.rs",
        reason: "AVX2 MC 16 bpc girişleri (emu_edge16_giris): güvenli #[target_feature(enable = \"avx2\")] \
                 gövdesini AVX2'siz bağlamdan çağırmak Rust 1.99.1'de unsafe gerektirir; tek çağrı yalnız Avx2Token \
                 ile verilen girişlerdedir, gövdeler unsafe içermez (P34).",
        phase: "P34",
    },
    UnsafeExemption {
        module: "dsp/x86/mc16_kenar_ssse3.rs",
        reason: "SSSE3 MC 16 bpc emu_edge girişi (emu_edge16_giris): \
                 güvenli #[target_feature(enable = \"ssse3\")] gövdesini SSSE3'süz bağlamdan çağırmak Rust 1.99.1'de unsafe \
                 gerektirir; tek çağrı yalnız Ssse3Token ile verilen girişlerdedir, gövde unsafe içermez (P35).",
        phase: "P35",
    },
    UnsafeExemption {
        module: "dsp/x86/mc16_olcekli.rs",
        reason: "AVX2 MC 16 bpc girişleri (put16_giris, prep16_giris): güvenli #[target_feature(enable = \"avx2\")] \
                 gövdesini AVX2'siz bağlamdan çağırmak Rust 1.99.1'de unsafe gerektirir; tek çağrı yalnız Avx2Token \
                 ile verilen girişlerdedir, gövdeler unsafe içermez (P34).",
        phase: "P34",
    },
    UnsafeExemption {
        module: "dsp/x86/mc16_olcekli_ssse3.rs",
        reason: "SSSE3 MC 16 bpc ölçekli girişleri (put16_giris, prep16_giris; 8-tap ve bilinear): \
                 güvenli #[target_feature(enable = \"ssse3\")] gövdesini SSSE3'süz bağlamdan çağırmak Rust 1.99.1'de unsafe \
                 gerektirir; tek çağrı yalnız Ssse3Token ile verilen girişlerdedir, gövdeler unsafe içermez (P35).",
        phase: "P35",
    },
    UnsafeExemption {
        module: "dsp/x86/mc16_ssse3.rs",
        reason: "SSSE3 MC 16 bpc girişleri (put16_giris, prep16_giris): güvenli #[target_feature(enable = \"ssse3\")] \
                 gövdesini SSSE3'süz bağlamdan çağırmak Rust 1.99.1'de unsafe gerektirir; tek çağrı yalnız Ssse3Token \
                 ile verilen girişlerdedir, gövdeler unsafe içermez (P35).",
        phase: "P35",
    },
    UnsafeExemption {
        module: "dsp/x86/mc16_warp.rs",
        reason: "AVX2 MC 16 bpc girişleri (warp8x8_16_giris, warp8x8t_16_giris): güvenli #[target_feature(enable = \"avx2\")] \
                 gövdesini AVX2'siz bağlamdan çağırmak Rust 1.99.1'de unsafe gerektirir; tek çağrı yalnız Avx2Token \
                 ile verilen girişlerdedir, gövdeler unsafe içermez (P34).",
        phase: "P34",
    },
    UnsafeExemption {
        module: "dsp/x86/mc16_warp_avx512.rs",
        reason: "AVX512ICL MC 16 bpc warp girişleri (warp8x8_16_giris, warp8x8t_16_giris): güvenli #[target_feature(enable = \"avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni\")] \
                 gövdesini AVX-512'siz bağlamdan çağırmak Rust 1.99.1'de unsafe gerektirir; tek çağrı yalnız \
                 Avx512IclToken ile verilen girişlerdedir, gövdeler unsafe içermez (P36).",
        phase: "P36",
    },
    UnsafeExemption {
        module: "dsp/x86/mc16_warp_ssse3.rs",
        reason: "SSSE3 MC 16 bpc warp girişleri (warp8x8_16_giris, warp8x8t_16_giris): \
                 güvenli #[target_feature(enable = \"ssse3\")] gövdesini SSSE3'süz bağlamdan çağırmak Rust 1.99.1'de unsafe \
                 gerektirir; tek çağrı yalnız Ssse3Token ile verilen girişlerdedir, gövdeler unsafe içermez (P35).",
        phase: "P35",
    },
    UnsafeExemption {
        module: "dsp/x86/mc_bilesik.rs",
        reason: "AVX2 MC bileşik girişleri (avg_giris, w_avg_giris, mask_giris, w_mask_giris): \
                 güvenli #[target_feature(enable = \"avx2\")] gövdesini AVX2'siz bağlamdan \
                 çağırmak Rust 1.99.1'de unsafe gerektirir; tek çağrı yalnız Avx2Token ile \
                 verilen girişlerdedir, gövdeler unsafe içermez (P33). P36: AVX512ICL girişleri (avg_giris_icl, w_avg_giris_icl, mask_giris_icl, w_mask_giris_icl) de bu modüldedir (paylaşılan AVX2 gövdelerinin iç bağlantısı için); \
                 tek çağrı yalnız Avx512IclToken ile verilen girişlerdedir.",
        phase: "P33/P36",
    },
    UnsafeExemption {
        module: "dsp/x86/mc_bilesik_ssse3.rs",
        reason: "SSSE3 MC bileşik girişleri (avg_giris, w_avg_giris, mask_giris, w_mask_giris): \
                 güvenli #[target_feature(enable = \"ssse3\")] gövdesini SSSE3'süz bağlamdan çağırmak Rust 1.99.1'de unsafe \
                 gerektirir; tek çağrı yalnız Ssse3Token ile verilen girişlerdedir, gövdeler unsafe içermez (P35).",
        phase: "P35",
    },
    UnsafeExemption {
        module: "dsp/x86/mc_karisim.rs",
        reason: "AVX2 MC karışım girişleri (blend_giris, blend_v_giris, blend_h_giris): \
                 güvenli #[target_feature(enable = \"avx2\")] gövdesini AVX2'siz bağlamdan \
                 çağırmak Rust 1.99.1'de unsafe gerektirir; tek çağrı yalnız Avx2Token ile \
                 verilen girişlerdedir, gövdeler unsafe içermez (P33). P36: AVX512ICL girişleri (blend_giris_icl, blend_v_giris_icl, blend_h_giris_icl) de bu modüldedir (paylaşılan AVX2 gövdelerinin iç bağlantısı için); \
                 tek çağrı yalnız Avx512IclToken ile verilen girişlerdedir.",
        phase: "P33/P36",
    },
    UnsafeExemption {
        module: "dsp/x86/mc_karisim_ssse3.rs",
        reason: "SSSE3 MC karışım girişleri (blend_giris, blend_v_giris, blend_h_giris): \
                 güvenli #[target_feature(enable = \"ssse3\")] gövdesini SSSE3'süz bağlamdan çağırmak Rust 1.99.1'de unsafe \
                 gerektirir; tek çağrı yalnız Ssse3Token ile verilen girişlerdedir, gövdeler unsafe içermez (P35).",
        phase: "P35",
    },
    UnsafeExemption {
        module: "dsp/x86/mc_kenar.rs",
        reason: "AVX2 MC emu_edge girişi (emu_edge_giris): güvenli #[target_feature(enable = \"avx2\")] \
                 gövdesini AVX2'siz bağlamdan çağırmak Rust 1.99.1'de unsafe gerektirir; tek çağrı yalnız Avx2Token ile verilen \
                 girişlerdedir, gövde unsafe içermez (P33).",
        phase: "P33",
    },
    UnsafeExemption {
        module: "dsp/x86/mc_kenar_ssse3.rs",
        reason: "SSSE3 MC emu_edge girişi (emu_edge_giris): \
                 güvenli #[target_feature(enable = \"ssse3\")] gövdesini SSSE3'süz bağlamdan çağırmak Rust 1.99.1'de unsafe \
                 gerektirir; tek çağrı yalnız Ssse3Token ile verilen girişlerdedir, gövde unsafe içermez (P35).",
        phase: "P35",
    },
    UnsafeExemption {
        module: "dsp/x86/mc_olcekli.rs",
        reason: "AVX2 MC ölçekli girişleri (put_giris, prep_giris; 8-tap ve bilinear): güvenli #[target_feature(enable = \"avx2\")] \
                 gövdesini AVX2'siz bağlamdan çağırmak Rust 1.99.1'de unsafe gerektirir; tek çağrı yalnız Avx2Token ile verilen \
                 girişlerdedir, gövdeler unsafe içermez (P33).",
        phase: "P33",
    },
    UnsafeExemption {
        module: "dsp/x86/mc_olcekli_ssse3.rs",
        reason: "SSSE3 MC ölçekli girişleri (put_giris, prep_giris; 8-tap ve bilinear): \
                 güvenli #[target_feature(enable = \"ssse3\")] gövdesini SSSE3'süz bağlamdan çağırmak Rust 1.99.1'de unsafe \
                 gerektirir; tek çağrı yalnız Ssse3Token ile verilen girişlerdedir, gövdeler unsafe içermez (P35).",
        phase: "P35",
    },
    UnsafeExemption {
        module: "dsp/x86/mc_ssse3.rs",
        reason: "SSSE3 MC 8 bpc girişleri (put_giris, prep_giris): güvenli #[target_feature(enable = \"ssse3\")] \
                 gövdesini SSSE3'süz bağlamdan çağırmak Rust 1.99.1'de unsafe gerektirir; tek çağrı yalnız Ssse3Token \
                 ile verilen girişlerdedir, gövdeler unsafe içermez (P35).",
        phase: "P35",
    },
    UnsafeExemption {
        module: "dsp/x86/mc_warp.rs",
        reason: "AVX2 MC warp girişleri (warp8x8_giris, warp8x8t_giris): güvenli #[target_feature(enable = \"avx2\")] \
                 gövdesini AVX2'siz bağlamdan çağırmak Rust 1.99.1'de unsafe gerektirir; tek çağrı yalnız Avx2Token ile verilen \
                 girişlerdedir, gövdeler unsafe içermez (P33).",
        phase: "P33",
    },
    UnsafeExemption {
        module: "dsp/x86/mc_warp_avx512.rs",
        reason: "AVX512ICL MC warp girişleri (warp8x8_giris, warp8x8t_giris): güvenli #[target_feature(enable = \"avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni\")] \
                 gövdesini AVX-512'siz bağlamdan çağırmak Rust 1.99.1'de unsafe gerektirir; tek çağrı yalnız \
                 Avx512IclToken ile verilen girişlerdedir, gövdeler unsafe içermez (P36).",
        phase: "P36",
    },
    UnsafeExemption {
        module: "dsp/x86/mc_warp_sse41.rs",
        reason: "SSE4.1 MC warp girişleri (warp8x8_giris, warp8x8t_giris): \
                 güvenli #[target_feature(enable = \"sse4.1\")] gövdesini SSE4.1'süz bağlamdan çağırmak Rust 1.99.1'de unsafe \
                 gerektirir; tek çağrı yalnız Sse41Token ile verilen girişlerdedir, gövdeler unsafe içermez (P35).",
        phase: "P35",
    },
    UnsafeExemption {
        module: "dsp/x86/mc_warp_ssse3.rs",
        reason: "SSSE3 MC warp girişleri (warp8x8_giris, warp8x8t_giris): \
                 güvenli #[target_feature(enable = \"ssse3\")] gövdesini SSSE3'süz bağlamdan çağırmak Rust 1.99.1'de unsafe \
                 gerektirir; tek çağrı yalnız Ssse3Token ile verilen girişlerdedir, gövdeler unsafe içermez (P35).",
        phase: "P35",
    },
    UnsafeExemption {
        module: "dsp/x86/mem.rs",
        reason: "İşaretçi alan yükleme/saklama intrinsic'leri (loadu/storeu/storel/\
                 storeu_si32, 128 ve 256 bit; AVX-512 maskeli saklama): Rust 1.99.1'de target_feature \
                 bağlamında bile unsafe'tir (ham işaretçi). Her yardımcı sabit boyutlu dizi \
                 referansı alır; erişilen baytlar tür düzeyinde dizinin içindedir (F3b).",
        phase: "P25",
    },
    UnsafeExemption {
        module: "dsp/x86/msac.rs",
        reason: "SSE2 MSAC entropi çözücü girişleri (decode_symbol_adapt4_sse2, decode_symbol_adapt8_sse2, \
                 decode_symbol_adapt16_sse2, decode_hi_tok_sse2, decode_bool_adapt_sse2, decode_bool_equi_sse2, \
                 decode_bool_sse2): güvenli #[target_feature(enable = \"sse2\")] gövdelerini SSE2'siz bağlamdan \
                 çağırmak Rust 1.100.0'da unsafe gerektirir; tek çağrı yalnız Sse2Token ile verilen \
                 girişlerdedir, gövdeler unsafe içermez (P47).",
        phase: "P47",
    },
    UnsafeExemption {
        module: "dsp/x86/msac_avx2.rs",
        reason: "AVX2 MSAC 16-simgeli entropi çözücü ve hi_tok girişleri (decode_symbol_adapt16_avx2, decode_hi_tok_avx2): \
                 güvenli #[target_feature(enable = \"avx2,bmi1,bmi2\")] gövdelerini AVX2'siz bağlamdan çağırmak \
                 Rust 1.100.0'da unsafe gerektirir; tek çağrı yalnız Avx2Token ile verilen \
                 girişlerdedir, gövdeler unsafe içermez (P47).",
        phase: "P47",
    },
    UnsafeExemption {
        module: "dsp/x86/pal.rs",
        reason: "AVX2 pal_idx_finish girişi (pal_idx_finish_avx2): güvenli #[target_feature(enable = \"avx2\")] \
                 gövdesini AVX2'siz bağlamdan çağırmak Rust 1.99.1'de unsafe gerektirir; tek çağrı yalnız Avx2Token \
                 ile verilen giriştedir, gövde unsafe içermez (P45).",
        phase: "P45",
    },
    UnsafeExemption {
        module: "dsp/x86/pal_avx512.rs",
        reason: "AVX512ICL pal_idx_finish girişi (pal_idx_finish_avx512icl): güvenli #[target_feature(enable = \"avx512f,avx512bw,avx512vl,avx512vbmi\")] \
                 gövdesini AVX-512'siz bağlamdan çağırmak Rust 1.99.1'de unsafe gerektirir; tek çağrı yalnız Avx512IclToken \
                 ile verilen giriştedir, gövde unsafe içermez (P45).",
        phase: "P45",
    },
    UnsafeExemption {
        module: "dsp/x86/pal_ssse3.rs",
        reason: "SSSE3 pal_idx_finish girişi (pal_idx_finish_ssse3): güvenli #[target_feature(enable = \"ssse3\")] \
                 gövdesini SSSE3'süz bağlamdan çağırmak Rust 1.99.1'de unsafe gerektirir; tek çağrı yalnız Ssse3Token \
                 ile verilen giriştedir, gövde unsafe içermez (P45).",
        phase: "P45",
    },
    UnsafeExemption {
        module: "dsp/x86/refmvs.rs",
        reason: "AVX2 save_tmvs ve splat_mv girişleri (save_tmvs_avx2, splat_mv_avx2): güvenli #[target_feature(enable = \"avx2\")] \
                 gövdelerini AVX2'siz bağlamdan çağırmak Rust 1.100.0'da unsafe gerektirir; tek çağrı yalnız Avx2Token \
                 ile verilen girişlerdedir, gövdeler unsafe içermez (P46).",
        phase: "P46",
    },
    UnsafeExemption {
        module: "dsp/x86/refmvs_avx512.rs",
        reason: "AVX512ICL save_tmvs ve splat_mv girişleri (save_tmvs_avx512icl, splat_mv_avx512icl): güvenli #[target_feature(enable = \"avx512f,avx512bw,avx512vl,avx512vbmi\")] \
                 gövdelerini AVX-512'siz bağlamdan çağırmak Rust 1.100.0'da unsafe gerektirir; tek çağrı yalnız Avx512IclToken \
                 ile verilen girişlerdedir, gövdeler unsafe içermez (P46).",
        phase: "P46",
    },
    UnsafeExemption {
        module: "dsp/x86/refmvs_sse2.rs",
        reason: "SSE2 splat_mv girişi (splat_mv_sse2): güvenli #[target_feature(enable = \"sse2\")] \
                 gövdesini SSE2'siz bağlamdan çağırmak Rust 1.100.0'da unsafe gerektirir; tek çağrı yalnız Sse2Token \
                 ile verilen giriştedir, gövde unsafe içermez (P46).",
        phase: "P46",
    },
    UnsafeExemption {
        module: "dsp/x86/refmvs_sse41.rs",
        reason: "SSE4.1 load_tmvs girişi (load_tmvs_sse41): güvenli #[target_feature(enable = \"sse4.1\")] \
                 gövdesini SSE4.1'siz bağlamdan çağırmak Rust 1.100.0'da unsafe gerektirir; tek çağrı yalnız Sse41Token \
                 ile verilen giriştedir, gövde unsafe içermez (P46).",
        phase: "P46",
    },
    UnsafeExemption {
        module: "dsp/x86/refmvs_ssse3.rs",
        reason: "SSSE3 save_tmvs girişi (save_tmvs_ssse3): güvenli #[target_feature(enable = \"ssse3\")] \
                 gövdesini SSSE3'süz bağlamdan çağırmak Rust 1.100.0'da unsafe gerektirir; tek çağrı yalnız Ssse3Token \
                 ile verilen giriştedir, gövde unsafe içermez (P46).",
        phase: "P46",
    },
    UnsafeExemption {
        module: "dsp/x86/sozluk.rs",
        reason: "Yalnız cfg(test): x86 SIMD sözlüğünün lane davranış testleri (SMD-03). \
                 Güvenli #[target_feature(enable = \"avx2\")] test gövdesini AVX2'siz test \
                 bağlamından çağırmak Rust 1.99.1'de unsafe gerektirir; tek çağrı Avx2Token \
                 isteyen avx2_ile girişindedir, gövde bellek erişimli intrinsic kullanmaz \
                 ve üretim ikilisine girmez (F3d).",
        phase: "P27",
    },
];

#[cfg(all(test, feature = "std"))]
mod tests {
    use super::UNSAFE_EXEMPTIONS;
    use std::fs;
    use std::path::{Path, PathBuf};

    /// `src/` altındaki tüm kaynak dosyalarını (`.rs` ve `.in`) toplar; beklenmeyen uzantıyı reddeder.
    fn kaynak_dosyalari(dir: &Path, out: &mut Vec<PathBuf>) {
        let entries = fs::read_dir(dir).expect("kaynak dizini okunmalı");
        for entry in entries {
            let path = entry.expect("dizin girdisi okunmalı").path();
            if path.is_dir() {
                kaynak_dosyalari(&path, out);
            } else {
                let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("");
                assert!(
                    matches!(ext, "rs" | "in"),
                    "src/ altında beklenmeyen dosya uzantısı: {}",
                    path.display()
                );
                out.push(path);
            }
        }
    }

    #[test]
    fn muafiyet_defteri_kayitli_ve_gerekceli() {
        // Yalnız capi/ffi.rs ile dsp/x86/ ve dsp/arm/ ISA backend'i muaf; her kayıt gerekçe + faz taşır.
        assert_eq!(
            UNSAFE_EXEMPTIONS.len(),
            90,
            "doksan muafiyet beklenir (capi/ffi.rs + decode/progress.rs + dsp/arm/mem + dsp/arm/giris + 86 dsp/x86/*)"
        );
        for exemption in UNSAFE_EXEMPTIONS {
            assert!(
                exemption.module == "capi/ffi.rs"
                    || exemption.module == "decode/progress.rs"
                    || exemption.module.starts_with("dsp/x86/")
                    || exemption.module.starts_with("dsp/arm/"),
                "unsafe yalnız capi/ffi.rs, decode/progress.rs veya dsp/<isa>/ altında: {}",
                exemption.module
            );
        }
        for exemption in UNSAFE_EXEMPTIONS {
            assert!(
                std::path::Path::new(exemption.module).exists()
                    || std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                        .join("src")
                        .join(exemption.module)
                        .exists(),
                "muafiyet kaydı var olmayan modülü gösteriyor: {}",
                exemption.module
            );
            assert!(
                exemption.reason.len() > 30,
                "gerekçe anlamlı uzunlukta olmalı (GUV-03): {}",
                exemption.module
            );
            assert!(!exemption.phase.is_empty(), "faz boş olamaz");
        }
    }

    /// Her `unsafe` bloğu `// SAFETY:` gerekçesi taşımalıdır (GUV-04).
    #[test]
    fn her_unsafe_blokta_safety_gerekcesi_var() {
        let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
        let mut files = Vec::new();
        kaynak_dosyalari(&src, &mut files);
        let mut bloksuz: Vec<(String, usize, usize)> = Vec::new();
        for file in files {
            let rel = file
                .strip_prefix(&src)
                .expect("src altında olmalı")
                .to_string_lossy()
                .replace('\\', "/");
            // Bu dosya (audit.rs) politikayı **tanımlar** ve anahtar
            // sözcüğü zorunlu olarak adlandırır; kendi metnini taramak yanlış
            // pozitif üretir. Orada yaptırım `#![forbid(...)]`tir — derleyici
            // kesin kaynaktır.
            if rel == "audit.rs" || rel.starts_with("audit/") {
                continue;
            }
            let text = fs::read_to_string(&file).expect("kaynak okunmalı");
            let kayitlar = super::envanter::metin_envanteri(&text);
            let blok_satirlari: std::collections::BTreeSet<usize> = kayitlar
                .iter()
                .filter(|&&(tur, _, _)| tur == super::envanter::Tur::Blok)
                .map(|&(_, s, _)| s)
                .collect();
            let lines: Vec<&str> = text.lines().collect();
            for (tur, satir, sutun) in kayitlar {
                if tur != super::envanter::Tur::Blok {
                    continue;
                }
                let index = satir - 1;
                // Aynı satırda veya geriye doğru en çok 12 satırda `// SAFETY:` ara:
                // araya başka bir `unsafe` bloğu girerse arama durur.
                let mut bulundu = lines[index].contains("// SAFETY:");
                for earlier_line_no in (satir.saturating_sub(12)..satir).rev() {
                    if bulundu || earlier_line_no == 0 {
                        break;
                    }
                    if blok_satirlari.contains(&earlier_line_no) {
                        break;
                    }
                    if lines[earlier_line_no - 1].contains("// SAFETY:") {
                        bulundu = true;
                        break;
                    }
                }
                if !bulundu {
                    bloksuz.push((rel.clone(), satir, sutun));
                }
            }
        }
        assert!(
            bloksuz.is_empty(),
            "// SAFETY: gerekçesi olmayan blok(lar) (dosya, satır, sütun): {bloksuz:?}"
        );
    }

    /// F3b (P25): her `// SAFETY:` gerekçesi ADR-0003 §2.4'ün üç cümlesini
    /// taşır — `(1) ISA`, `(2) sınır`, `(3) hizalama/takma ad`. Gerekçe, bloğun
    /// önündeki kesintisiz yorum satırlarıdır.
    #[test]
    fn her_safety_gerekcesi_uc_cumle_sablonunda() {
        let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
        let mut files = Vec::new();
        kaynak_dosyalari(&src, &mut files);
        let mut eksik: Vec<(String, usize, usize, &str)> = Vec::new();
        let mut sayac = 0usize;
        for file in files {
            let rel = file
                .strip_prefix(&src)
                .expect("src altında olmalı")
                .to_string_lossy()
                .replace('\\', "/");
            if rel == "audit.rs" || rel.starts_with("audit/") {
                continue;
            }
            let text = fs::read_to_string(&file).expect("kaynak okunmalı");
            let lines: Vec<&str> = text.lines().collect();
            for (tur, satir, sutun) in super::envanter::metin_envanteri(&text) {
                if tur != super::envanter::Tur::Blok {
                    continue;
                }
                let index = satir - 1;
                // Bloğun önündeki kesintisiz `//` yorum satırları.
                let mut start = index;
                while start > 0 && lines[start - 1].trim_start().starts_with("//") {
                    start -= 1;
                }
                let mut yorum: String = lines[start..index]
                    .iter()
                    .map(|l| l.trim_start().trim_start_matches('/').trim())
                    .collect::<Vec<_>>()
                    .join(" ");
                if let Some((_, inline_comment)) = lines[index].split_once("//") {
                    if !yorum.is_empty() {
                        yorum.push(' ');
                    }
                    yorum.push_str(inline_comment.trim());
                }
                sayac += 1;
                for parca in ["SAFETY:", "(1) ISA", "(2) sınır", "(3) hizalama/takma ad"] {
                    if !yorum.contains(parca) {
                        eksik.push((rel.clone(), satir, sutun, parca));
                    }
                }
            }
        }
        assert!(sayac > 0, "denetlenecek blok bulunamadı");
        assert!(
            eksik.is_empty(),
            "üç cümle şablonu eksik (dosya, satır, sütun, eksik parça): {eksik:?}"
        );
    }

    /// Denetlenen anahtar sözcük: parçalardan kurulur, böylece denetim kendi
    /// metnini yakalamaz (`scripts/kabul/channel_check.py` ile aynı teknik).
    pub(super) fn denetlenen_kelime() -> String {
        ["uns", "afe"].concat()
    }

    #[inline]
    fn on_ek_engeli_mi(c: u8) -> bool {
        c.is_ascii_alphanumeric() || c == b'_' || c == b'\'' || c >= 0x80
    }

    /// `//` satır yorumlarını, iç içe `/* … */` blok yorumlarını, normal/bayt/C dizge
    /// literallerini (`"..."`, `b"..."`, `c"..."`), ham dizge literallerini (`r#"..."#`,
    /// `br#"..."#`, `cr#"..."#`) ve karakter literallerini (`'x'`, `'\''`) satır
    /// numaralarını birebir koruyarak boşlukla (`' '`) maskeler.
    pub(super) fn yorumsuz_kod(text: &str) -> String {
        let b = text.as_bytes();
        let mut out = Vec::with_capacity(b.len());
        let mut i = 0usize;

        while i < b.len() {
            // 1. Satır yorumu: `// ...`
            if i + 1 < b.len() && b[i] == b'/' && b[i + 1] == b'/' {
                out.push(b' ');
                out.push(b' ');
                i += 2;
                while i < b.len() && b[i] != b'\n' {
                    out.push(b' ');
                    i += 1;
                }
                continue;
            }

            // 2. İç içe blok yorumu: `/* ... */`
            if i + 1 < b.len() && b[i] == b'/' && b[i + 1] == b'*' {
                out.push(b' ');
                out.push(b' ');
                i += 2;
                let mut derinlik = 1usize;
                while i < b.len() && derinlik > 0 {
                    if i + 1 < b.len() && b[i] == b'/' && b[i + 1] == b'*' {
                        derinlik += 1;
                        out.push(b' ');
                        out.push(b' ');
                        i += 2;
                    } else if i + 1 < b.len() && b[i] == b'*' && b[i + 1] == b'/' {
                        derinlik -= 1;
                        out.push(b' ');
                        out.push(b' ');
                        i += 2;
                    } else {
                        out.push(if b[i] == b'\n' { b'\n' } else { b' ' });
                        i += 1;
                    }
                }
                continue;
            }

            // 3. Ham dizge literali: `r"..."`, `r#"..."#`, `br#"..."#`, `cr#"..."#`
            // `out` üzerinden kontrol edilir: karakter literalleri (`'x'`) `out` içinde
            // boşluğa çevrilmişken yaşam süreleri (`'r`, `'br`, `'cr`) `'` olarak kalır.
            if b[i] == b'r' {
                let tek_r = i == 0 || !on_ek_engeli_mi(out[i - 1]);
                let cift_br_cr = i >= 1
                    && (out[i - 1] == b'b' || out[i - 1] == b'c')
                    && (i == 1 || !on_ek_engeli_mi(out[i - 2]));
                let on_ek_uygun = tek_r || cift_br_cr;
                if on_ek_uygun {
                    let mut j = i + 1;
                    while j < b.len() && b[j] == b'#' {
                        j += 1;
                    }
                    if j < b.len() && b[j] == b'"' {
                        let diyez_sayisi = j - (i + 1);
                        if cift_br_cr && let Some(son) = out.last_mut() {
                            *son = b' ';
                        }
                        out.resize(out.len() + (j - i + 1), b' ');
                        i = j + 1;
                        while i < b.len() {
                            if b[i] == b'"'
                                && i + 1 + diyez_sayisi <= b.len()
                                && b[i + 1..i + 1 + diyez_sayisi].iter().all(|&c| c == b'#')
                            {
                                out.resize(out.len() + 1 + diyez_sayisi, b' ');
                                i += 1 + diyez_sayisi;
                                break;
                            }
                            out.push(if b[i] == b'\n' { b'\n' } else { b' ' });
                            i += 1;
                        }
                        continue;
                    }
                    // Ham kimlik (`r#ident`, ör. `r#r`, `r#br`, `r#cr`): `#` baytını `_` ile
                    // değiştirerek hemen ardından gelen `r`/`br`/`cr` sonekinin yeni bir ham dizge
                    // öneki sanılmasını önle (`out.len() == i` değişmezi korunur).
                    if tek_r
                        && i + 2 < b.len()
                        && b[i + 1] == b'#'
                        && (b[i + 2].is_ascii_alphabetic() || b[i + 2] == b'_' || b[i + 2] >= 0x80)
                    {
                        out.extend_from_slice(b"r_");
                        i += 2;
                        continue;
                    }
                }
            }

            // 4. Normal / bayt / C dizge literali: `"..."`, `b"..."`, `c"..."`
            if b[i] == b'"' {
                if i > 0
                    && (out[i - 1] == b'b' || out[i - 1] == b'c')
                    && (i == 1 || !on_ek_engeli_mi(out[i - 2]))
                    && let Some(son) = out.last_mut()
                {
                    *son = b' ';
                }
                out.push(b' ');
                i += 1;
                while i < b.len() {
                    if b[i] == b'\\' {
                        out.push(b' ');
                        i += 1;
                        if i < b.len() {
                            out.push(if b[i] == b'\n' { b'\n' } else { b' ' });
                            i += 1;
                        }
                    } else if b[i] == b'"' {
                        out.push(b' ');
                        i += 1;
                        break;
                    } else {
                        out.push(if b[i] == b'\n' { b'\n' } else { b' ' });
                        i += 1;
                    }
                }
                continue;
            }

            // 5. Karakter literali (`'x'`, `'ğ'`, `'🦀'`, `'\''`, `'\n'`) vs yaşam süresi (`'a`, `'static`)
            if b[i] == b'\'' {
                if let Some(ch) = text[i + 1..].chars().next()
                    && ch != '\\'
                    && ch != '\''
                    && ch != '\n'
                    && ch != '\r'
                {
                    let clen = ch.len_utf8();
                    if b.get(i + 1 + clen) == Some(&b'\'') {
                        let span = 1 + clen + 1;
                        out.resize(out.len() + span, b' ');
                        i += span;
                        continue;
                    }
                }
                if i + 3 < b.len() && b[i + 1] == b'\\' {
                    let mut k = i + 3;
                    while k < b.len() && b[k] != b'\n' && b[k] != b'\'' {
                        k += 1;
                    }
                    if k < b.len() && b[k] == b'\'' {
                        out.resize(out.len() + (k - i + 1), b' ');
                        i = k + 1;
                        continue;
                    }
                }
                // Ham yaşam süresi (`'r#ident`, ör. `'r#r`, `'r#br`, `'r#cr`): `#` baytını `_`
                // ile değiştirerek `'r#r"\""` içindeki `r` sonekinin ham dizge sanılmasını önle.
                if i + 3 < b.len()
                    && b[i + 1] == b'r'
                    && b[i + 2] == b'#'
                    && (b[i + 3].is_ascii_alphabetic() || b[i + 3] == b'_' || b[i + 3] >= 0x80)
                {
                    out.extend_from_slice(b"'r_");
                    i += 3;
                    continue;
                }
                out.push(b'\'');
                i += 1;
                continue;
            }

            out.push(b[i]);
            i += 1;
        }

        String::from_utf8(out).expect("yorumsuz_kod geçerli UTF-8 üretmeli")
    }

    #[test]
    fn her_kaynak_dosyasi_politika_bildirir() {
        let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
        let mut files = Vec::new();
        kaynak_dosyalari(&src, &mut files);
        assert!(
            files.len() > 10,
            "kaynak ağacı beklenenden küçük: {files:?}"
        );

        let kelime = denetlenen_kelime();
        for file in files {
            let rel = file
                .strip_prefix(&src)
                .expect("src altında olmalı")
                .to_string_lossy()
                .replace('\\', "/");
            // Bu dosya (audit.rs) politikayı **tanımlar** ve anahtar
            // sözcüğü zorunlu olarak adlandırır; kendi metnini taramak yanlış
            // pozitif üretir.
            if rel == "audit.rs" {
                continue;
            }
            let text = fs::read_to_string(&file).expect("kaynak okunmalı");
            let temiz = yorumsuz_kod(&text);
            let politika_eki = format!("{kelime}_code");

            if file.extension().is_some_and(|ext| ext == "in") {
                let kod = temiz.replace(&politika_eki, "");
                assert!(
                    !kod.contains(&kelime),
                    "{rel}: include! edilen .in dosyasında `{kelime}` bulunamaz (GUV-02/GUV-04)"
                );
                continue;
            }

            // Politikayı `#[forbid(...)]`/`#[deny(...)]` özniteliği (yorum/dizge dışında)
            // bildirir; öznitelik metni aşağıdaki "çıplak kullanım" taramasından ayıklanır.
            let politikali = temiz.contains(&format!("#![forbid({politika_eki})]"))
                || temiz.contains(&format!("#![deny({politika_eki})]"));
            let kayitli = UNSAFE_EXEMPTIONS.iter().any(|e| e.module == rel);
            assert!(
                politikali || kayitli,
                "{rel}: `#![forbid({politika_eki})]` yok ve muafiyet defterinde kaydı yok (GUV-02)"
            );

            // Yorumlar ve politika özniteliği ayıklandıktan sonra kalan çıplak kelime
            // gerçek kullanımdır (blok/fn/impl/trait) ve defterde kayıtlı olmalıdır.
            let kod = temiz.replace(&politika_eki, "");
            if kod.contains(&kelime) {
                assert!(
                    kayitli,
                    "{rel}: muafiyet defterinde kaydı olmayan `{kelime}` kullanımı var (GUV-04)"
                );
            }
        }
    }

    #[test]
    fn yorumsuz_kod_cok_baytli_utf8_karakter_literalinde_dizge_baslatmaz() {
        let k = denetlenen_kelime();
        let girdi = format!("let _ = ['ğ', '\"'];\n{k} {{ let _ = 1; }}\n");
        let temiz = yorumsuz_kod(&girdi);
        assert!(
            temiz.contains(&format!("{k} {{")),
            "çok baytlı UTF-8 karakter literali sonraki bloğu gizlememeli: {temiz:?}"
        );
        let kayitlar = super::envanter::metin_envanteri(&girdi);
        assert_eq!(kayitlar, vec![(super::envanter::Tur::Blok, 2, 1)]);
    }

    #[test]
    fn yorumsuz_kod_yasam_suresi_r_br_cr_ardindan_gelen_dizgeyi_ham_dizge_sanmaz() {
        let k = denetlenen_kelime();
        let girdi = format!(
            "fn f<'r, 'br, 'cr>(_: &'r\"\\\"\", _: &'br\"\\\"\", _: &'cr\"\\\"\") {{\n\
             {k} {{ let _ = 1; }}\n\
             // \"\n\
             }}\n"
        );
        let temiz = yorumsuz_kod(&girdi);
        assert!(
            temiz.contains(&format!("{k} {{")),
            "yaşam süresi 'r/'br/'cr ardından gelen dizge ham dizge sanılıp bloğu gizlememeli: {temiz:?}"
        );
        let kayitlar = super::envanter::metin_envanteri(&girdi);
        assert_eq!(kayitlar, vec![(super::envanter::Tur::Blok, 2, 1)]);

        // Ham yaşam süresi ('r#r) ve ham kimlik (r#r, r#br, r#cr) ardından gelen dizge de
        // ham dizge sanılmamalı.
        let girdi_ham = format!(
            "fn g<'r#r>(_: &'r#r\"\\\"\") {{\n\
             let _ = (r#r\"\\\"\", r#br\"\\\"\", r#cr\"\\\"\");\n\
             {k} {{ let _ = 1; }}\n\
             // \"\n\
             }}\n"
        );
        let temiz_ham = yorumsuz_kod(&girdi_ham);
        assert!(
            temiz_ham.contains(&format!("{k} {{")),
            "ham yaşam süresi/kimlik ardından gelen dizge ham dizge sanılıp bloğu gizlememeli: {temiz_ham:?}"
        );
        let kayitlar_ham = super::envanter::metin_envanteri(&girdi_ham);
        assert_eq!(kayitlar_ham, vec![(super::envanter::Tur::Blok, 3, 1)]);
    }
}
