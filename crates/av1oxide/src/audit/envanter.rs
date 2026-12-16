//! Kaynak ağacındaki tüm güvensiz anahtar sözcük kullanım biçimlerini (blok, işlev, extern fn,
//! extern fn işaretçi tipi, öznitelik, impl, trait ve extern blok) yorum/dizge ayıklamalı olarak
//! denetleyen birim testleri.
//!
//! Anahtar sözcük kendi kaynak taramasını tetiklememek için `["uns", "afe"].concat()`
//! ile çalışma zamanında oluşturulur.

#![forbid(unsafe_code)]

use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum Tur {
    /// Güvensiz `{ ... }` bloğu.
    Blok,
    /// C-ABI olmayan güvensiz Rust işlevi.
    RustIslev,
    /// FFI `extern "C" fn isim(...)` işlev tanımı.
    ExternIslev,
    /// FFI `extern "C" fn(...)` işlev işaretçisi tipi.
    ExternIslevTipi,
    /// `#[...(no_mangle)]` veya `#[cfg_attr(..., ...(no_mangle))]` özniteliği.
    Oznitelik,
    /// Güvensiz `impl`, `trait` veya `extern { ... }` bloğu.
    Diger,
}

fn kelime() -> String {
    super::tests::denetlenen_kelime()
}

fn kaynak_koku() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("src")
}

fn kaynak_dosyalari(dir: &Path, out: &mut Vec<PathBuf>) {
    let entries = fs::read_dir(dir).expect("kaynak dizini okunmalı");
    for entry in entries {
        let path = entry.expect("dizin girdisi okunmalı").path();
        if path.is_dir() {
            kaynak_dosyalari(&path, out);
        } else if path
            .extension()
            .is_some_and(|ext| ext == "rs" || ext == "in")
        {
            out.push(path);
        }
    }
}

#[inline]
fn kimlik_karakteri_mi(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_' || b >= 0x80
}

#[inline]
fn bosluk_atla(b: &[u8], mut i: usize) -> usize {
    while i < b.len() && matches!(b[i], b' ' | b'\t' | b'\r' | b'\n') {
        i += 1;
    }
    i
}

#[inline]
fn kelime_eslesir_mi(b: &[u8], i: usize, aranan: &[u8]) -> bool {
    let son = i + aranan.len();
    if son > b.len() || &b[i..son] != aranan {
        return false;
    }
    son == b.len() || !kimlik_karakteri_mi(b[son])
}

/// Verilen kaynak metindeki yorum ve dizge literalleri dışındaki tüm bağımsız anahtar
/// sözcük kullanımlarını `(Tur, satir_no, sutun_bayt)` olarak döndürür.
pub(super) fn metin_envanteri(metin: &str) -> Vec<(Tur, usize, usize)> {
    let temiz = super::tests::yorumsuz_kod(metin);
    let b = temiz.as_bytes();
    let anahtar = kelime();
    let ab = anahtar.as_bytes();
    let n = ab.len();

    let mut kayitlar = Vec::new();
    let mut i = 0usize;
    while i + n <= b.len() {
        if &b[i..i + n] == ab
            && (i == 0 || !kimlik_karakteri_mi(b[i - 1]))
            && (i + n == b.len() || !kimlik_karakteri_mi(b[i + n]))
        {
            let j = bosluk_atla(b, i + n);
            let tur = if j < b.len() && b[j] == b'{' {
                Tur::Blok
            } else if j < b.len() && b[j] == b'(' {
                Tur::Oznitelik
            } else if kelime_eslesir_mi(b, j, b"fn") {
                Tur::RustIslev
            } else if kelime_eslesir_mi(b, j, b"extern") {
                let k = bosluk_atla(b, j + 6);
                if kelime_eslesir_mi(b, k, b"fn") {
                    let m = bosluk_atla(b, k + 2);
                    if m < b.len() && b[m] == b'(' {
                        Tur::ExternIslevTipi
                    } else {
                        Tur::ExternIslev
                    }
                } else {
                    Tur::Diger
                }
            } else {
                Tur::Diger
            };
            let satir = 1 + b[..i].iter().filter(|&&c| c == b'\n').count();
            let satir_basi = b[..i]
                .iter()
                .rposition(|&c| c == b'\n')
                .map_or(0, |pos| pos + 1);
            let sutun = i - satir_basi + 1;
            kayitlar.push((tur, satir, sutun));
            i += n;
        } else {
            i += 1;
        }
    }
    kayitlar
}

fn kaynak_kumesi(hedef_tur: Tur) -> BTreeSet<(String, usize, usize)> {
    let src = kaynak_koku();
    let mut dosyalar = Vec::new();
    kaynak_dosyalari(&src, &mut dosyalar);
    assert!(!dosyalar.is_empty(), "kaynak ağacı boş olamaz");

    let mut kayitlar = BTreeSet::new();
    for dosya in dosyalar {
        let rel = dosya
            .strip_prefix(&src)
            .expect("kaynak kökü altında olmalı")
            .to_string_lossy()
            .replace('\\', "/");
        if rel == "audit.rs" {
            continue;
        }
        let metin = fs::read_to_string(&dosya).expect("kaynak okunmalı");
        for (tur, satir, sutun) in metin_envanteri(&metin) {
            if tur == hedef_tur {
                kayitlar.insert((rel.clone(), satir, sutun));
            }
        }
    }
    kayitlar
}

#[test]
fn envanter_bloklari_kaynakla_uyumlu() {
    let bloklar = kaynak_kumesi(Tur::Blok);
    let dsp_blok = bloklar
        .iter()
        .filter(|(rel, _, _)| rel.starts_with("dsp/"))
        .count();
    let capi_blok = bloklar
        .iter()
        .filter(|(rel, _, _)| rel == "capi/ffi.rs")
        .count();
    let progress_blok = bloklar
        .iter()
        .filter(|(rel, _, _)| rel == "decode/progress.rs")
        .count();
    assert_eq!(dsp_blok, 434, "SIMD dsp/ altında 434 blok beklenir");
    assert_eq!(
        progress_blok, 3,
        "decode/progress.rs altında 3 blok (yazma kopyası + önek dilimi + ayrıcalıklı pencere) beklenir"
    );
    assert_eq!(capi_blok, 37, "capi/ffi.rs altında 37 blok beklenir");
    assert_eq!(
        bloklar.len(),
        474,
        "beklenen SIMD + C-ABI + ilerlemeli düzlem sınır bloğu sayısı 474 olmalı"
    );
}

#[test]
fn envanter_fnleri_kaynakla_uyumlu() {
    let rust_islevler = kaynak_kumesi(Tur::RustIslev);
    assert!(
        rust_islevler.is_empty(),
        "kaynak ağacında C-ABI dışı güvensiz Rust işlev imzası bulunmamalı: {rust_islevler:?}"
    );

    let extern_islevler = kaynak_kumesi(Tur::ExternIslev);
    assert_eq!(
        extern_islevler.len(),
        21,
        "capi/ffi.rs içinde 19 C-ABI giriş noktası + 1 VaList köprüsü + 1 varsayılan günlük geri çağrısı olmak üzere 21 extern fn beklenir: {extern_islevler:?}"
    );
    assert!(
        extern_islevler
            .iter()
            .all(|(rel, _, _)| rel == "capi/ffi.rs"),
        "tüm extern C-ABI işlevleri yalnızca capi/ffi.rs içinde olmalıdır: {extern_islevler:?}"
    );

    let extern_islev_tipleri = kaynak_kumesi(Tur::ExternIslevTipi);
    assert_eq!(
        extern_islev_tipleri.len(),
        1,
        "capi/ffi.rs içinde yalnız 1 extern fn işaretçi tipi (Dav1dLoggerCallback) beklenir: {extern_islev_tipleri:?}"
    );
    assert!(
        extern_islev_tipleri
            .iter()
            .all(|(rel, _, _)| rel == "capi/ffi.rs"),
        "extern fn işaretçi tipi yalnızca capi/ffi.rs içinde olmalıdır: {extern_islev_tipleri:?}"
    );

    let oznitelikler = kaynak_kumesi(Tur::Oznitelik);
    assert_eq!(
        oznitelikler.len(),
        19,
        "capi/ffi.rs içinde tam 19 adet no_mangle özniteliği beklenir: {oznitelikler:?}"
    );
    assert!(
        oznitelikler.iter().all(|(rel, _, _)| rel == "capi/ffi.rs"),
        "tüm no_mangle öznitelikleri yalnızca capi/ffi.rs içinde olmalıdır: {oznitelikler:?}"
    );

    let diger = kaynak_kumesi(Tur::Diger);
    assert!(
        diger.is_empty(),
        "kaynak ağacında impl/trait/extern blok bulunmamalı: {diger:?}"
    );
}

#[test]
fn envanter_yorum_ve_dizge_ayiklamasi_tum_bicimleri_siniflandirir() {
    let k = kelime();
    let ornek = format!(
        "// {k} fn yorum_satiri() {{}}\n\
         /* {k} {{ blok_yorum(); }} /* ic ice {k} impl Send for X {{}} */ */\n\
         let s = \"{k} fn dizge_icinde() {{}}\";\n\
         let r = r#\"{k} extern \"C\" fn ham_dizge_icinde() {{}}\"#;\n\
         #[cfg_attr(feature = \"capi\", {k}(no_mangle))]\n\
         pub {k}\n\
         extern \"C\" fn ffi_giris() {{\n\
             {k}\n\
             {{\n\
                 let _ = 1;\n\
             }}\n\
         }}\n\
         {k} fn ic_islev() {{}}\n\
         {k} impl Send for Foo {{}}\n\
         {k} trait Bar {{}}\n\
         {k} extern \"C\" {{ fn c_ext(); }}\n"
    );
    let bulunan: Vec<(Tur, usize)> = metin_envanteri(&ornek)
        .into_iter()
        .map(|(t, s, _)| (t, s))
        .collect();
    assert_eq!(
        bulunan,
        vec![
            (Tur::Oznitelik, 5),
            (Tur::ExternIslev, 6),
            (Tur::Blok, 8),
            (Tur::RustIslev, 13),
            (Tur::Diger, 14),
            (Tur::Diger, 15),
            (Tur::Diger, 16),
        ]
    );
}
