//! M4c1: iki geçişli karo çözümü (ayrıştırma / geri çatım ayrımı) doğruluk testi.
//!
//! `iki_gecis_kipi_ayarla` ile kapalı (tek geçiş) / zorla (her yolda iki geçiş) / otomatik kipler
//! aynı akışları `n_threads x mfd` matrisinde çözer; kare özetleri tek iş parçacıklı tek geçiş
//! referansla **bit düzeyinde aynı** olmalıdır. Zorla kipte iki geçişli karo sayacının artması
//! beklenir (yolun gerçekten denendiğini kanıtlar). Bozuk akışta (karo verisi bozuk) iki geçişli
//! çözüm tek geçişle aynı kare çıktısını ve hata görünürlüğünü vermelidir.
//!
//! Gerçek 8K akışlar için `AV1OXIDE_MT_IVF` (`:` ile ayrılmış yollar, `AV1OXIDE_MT_KARE`).

#![forbid(unsafe_code)]
#![cfg(all(feature = "std", not(target_arch = "wasm32")))]

#[allow(dead_code)]
#[path = "common/on_kosul.rs"]
mod on_kosul;

use av1oxide::api::{Config, Decoder, Packet};
use av1oxide::decode::sbpipe::{
    akis_kare_sayisi, akis_kipi_ayarla, ayrik_kare_sayisi, ayrik_kipi_ayarla,
    iki_gecis_karo_sayisi, iki_gecis_kipi_ayarla,
};
use av1oxide::frame::{Frame, PlaneType};
use std::path::{Path, PathBuf};
use std::sync::mpsc;
use std::time::Duration;

/// Kip genel olduğundan testler birbirini beklemeli.
static SIRA: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn kok() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("depo kökü")
        .to_path_buf()
}

fn paketler(path: &Path) -> Vec<Vec<u8>> {
    let data = std::fs::read(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    if data.len() >= 32 && &data[0..4] == b"DKIF" {
        let mut out = Vec::new();
        let mut pos = 32usize;
        while pos + 12 <= data.len() {
            let size = u32::from_le_bytes([data[pos], data[pos + 1], data[pos + 2], data[pos + 3]])
                as usize;
            pos += 12;
            if size > data.len() - pos {
                break;
            }
            out.push(data[pos..pos + size].to_vec());
            pos += size;
        }
        return out;
    }
    // Section 5 `.obu`: tüm dosya tek paket (TD'ler çözücüde ayrılır).
    vec![data]
}

fn ozet(frame: &Frame) -> [u64; 3] {
    let bpp = frame.bit_depth().bytes_per_sample();
    let mut out = [0u64; 3];
    for (idx, pt) in [PlaneType::Y, PlaneType::U, PlaneType::V]
        .into_iter()
        .enumerate()
    {
        let Some(plane) = frame.plane(pt) else {
            continue;
        };
        let row_bytes = plane.width() * bpp;
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        for y in 0..plane.height() {
            for &b in &plane.row(y).expect("satır")[..row_bytes] {
                h ^= u64::from(b);
                h = h.wrapping_mul(0x100_0000_01b3);
            }
        }
        out[idx] = h;
    }
    out
}

fn coz(paketler: &[Vec<u8>], n_threads: usize, mfd: usize) -> Vec<[u64; 3]> {
    let mut dec = Decoder::new(Config {
        n_threads,
        max_frame_delay: mfd,
        apply_grain: true,
        output_invisible_frames: true,
        ..Config::default()
    })
    .expect("çözücü");
    let mut out = Vec::new();
    for p in paketler {
        if dec.send_packet(&Packet::new(p)).is_err() {
            break;
        }
        while let Ok(Some(f)) = dec.receive_frame() {
            out.push(ozet(&f));
        }
    }
    dec.flush();
    while let Ok(Some(f)) = dec.receive_frame() {
        out.push(ozet(&f));
    }
    out
}

/// Hata toleranslı çözüm: paket/kare hataları yok sayılır, çözüm sonraki paketlerle sürer
/// (gerçek uygulama davranışı); başarıyla alınan karelerin özetleri ve hata sayısı döner.
fn coz_toleransli(paketler: &[Vec<u8>], n_threads: usize, mfd: usize) -> (Vec<[u64; 3]>, usize) {
    let mut dec = Decoder::new(Config {
        n_threads,
        max_frame_delay: mfd,
        apply_grain: true,
        output_invisible_frames: true,
        ..Config::default()
    })
    .expect("çözücü");
    let mut out = Vec::new();
    let mut hata = 0usize;
    let al = |dec: &mut Decoder, out: &mut Vec<[u64; 3]>, hata: &mut usize| loop {
        match dec.receive_frame() {
            Ok(Some(f)) => out.push(ozet(&f)),
            Ok(None) => break,
            Err(_) => *hata += 1,
        }
    };
    for p in paketler {
        if dec.send_packet(&Packet::new(p)).is_err() {
            hata += 1;
        }
        al(&mut dec, &mut out, &mut hata);
    }
    dec.flush();
    al(&mut dec, &mut out, &mut hata);
    (out, hata)
}

fn coz_toleransli_zamanli(
    paketler: &std::sync::Arc<Vec<Vec<u8>>>,
    n_threads: usize,
    mfd: usize,
) -> (Vec<[u64; 3]>, usize) {
    let (tx, rx) = mpsc::channel();
    let p = std::sync::Arc::clone(paketler);
    std::thread::spawn(move || {
        let _ = tx.send(coz_toleransli(&p, n_threads, mfd));
    });
    rx.recv_timeout(Duration::from_secs(120))
        .unwrap_or_else(|_| {
            panic!("ZAMAN AŞIMI (bozuk akış, kilitlenme?): t={n_threads} mfd={mfd}")
        })
}

/// `coz`u zaman aşımlı bir iş parçacığında koşar (kilitlenme ⇒ test başarısız).
fn coz_zamanli(
    paketler: &std::sync::Arc<Vec<Vec<u8>>>,
    n_threads: usize,
    mfd: usize,
    sn: u64,
) -> Vec<[u64; 3]> {
    let (tx, rx) = mpsc::channel();
    let p = std::sync::Arc::clone(paketler);
    std::thread::spawn(move || {
        let _ = tx.send(coz(&p, n_threads, mfd));
    });
    rx.recv_timeout(Duration::from_secs(sn))
        .unwrap_or_else(|_| panic!("ZAMAN AŞIMI (kilitlenme?): n_threads={n_threads} mfd={mfd}"))
}

fn akislar() -> Vec<(String, Vec<Vec<u8>>)> {
    let td = kok().join(".cache/dav1d-test-data");
    let adaylar: Vec<(&str, PathBuf, usize)> = vec![
        ("ccvb", td.join("8-bit/features/ccvb_film_grain.ivf"), 24),
        (
            "fg10",
            td.join("10-bit/film_grain/av1-1-b10-23-film_grain-50.ivf"),
            24,
        ),
        // 432x240 (4 SB satırı): referansın ilk satırlarına çok erken bakan (üst kenara taşan
        // MV'li) bloklar ve kısa önek dilimi; önceki sürümde bu akışlar bozuk çıktı verdi.
        (
            "vq006",
            td.join("8-bit/vq_suite/Syntax_AV1_mainb8ss420_432x240_006_vq_aom_ctest_4.2.stripped.ivf"),
            40,
        ),
        (
            "vq007",
            td.join("8-bit/vq_suite/Syntax_AV1_mainb8ss420_432x240_007_vq_aom_ctest_4.2.stripped.ivf"),
            40,
        ),
        (
            "vq011",
            td.join("8-bit/vq_suite/Syntax_AV1_mainb8ss420_432x240_011_vq_aom_ctest_4.2.stripped.ivf"),
            40,
        ),
        // Palet + 4:2:2 (palet bandı, kroma yerleşimi) ve çok karolu (karo başına ayrı bant).
        (
            "422_8b",
            td.join("8-bit/film_grain/422_oddheight.ivf"),
            12,
        ),
        (
            "422_10b",
            td.join("10-bit/film_grain/422_oddheight.ivf"),
            12,
        ),
        (
            "tiling",
            td.join("8-bit/features/non_uniform_tiling.ivf"),
            24,
        ),
        (
            "vq002",
            kok().join("crates/av1oxide/tests/fixtures/streams/Syntax_AV1_mainb8ss420_432x240_002_vq_aom_ctest_4.2.stripped.ivf"),
            24,
        ),
    ];
    let mut v = Vec::new();
    for (ad, yol, n) in adaylar {
        if on_kosul::akis("m4c_iki_gecis::akislar", &yol) {
            let mut p = paketler(&yol);
            p.truncate(n);
            v.push((ad.to_string(), p));
        }
    }
    if let Ok(l) = std::env::var("AV1OXIDE_MT_IVF") {
        let n = std::env::var("AV1OXIDE_MT_KARE")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(16usize);
        for y in l.split(':').filter(|s| !s.is_empty()) {
            let mut p = paketler(Path::new(y));
            p.truncate(n);
            v.push((y.to_string(), p));
        }
    }
    v
}

#[test]
fn iki_gecis_kipleri_bit_ayni() {
    let _k = SIRA.lock().unwrap_or_else(|e| e.into_inner());
    av1oxide::decode::sbpipe::erken_dogrulama_ac();
    let yapilandirmalar = [
        (1usize, 1usize),
        (1, 0),
        (4, 1),
        (4, 0),
        (4, 2),
        (8, 4),
        (16, 4),
    ];
    let mut zorla_karo = 0usize;
    let mut gordu = false;
    for (ad, p) in akislar() {
        gordu = true;
        let p = std::sync::Arc::new(p);
        iki_gecis_kipi_ayarla(0);
        let ref_ozet = coz_zamanli(&p, 1, 1, 120);
        assert!(!ref_ozet.is_empty(), "{ad}: referans kare üretmedi");
        // (kip, ayrık, çok karolu SB satırı akışı)
        for (kip, ay, ak) in [
            (1u8, 0u8, 0u8),
            (2, 0, 0),
            (1, 1, 0),
            (2, 1, 0),
            (1, 1, 1),
            (2, 1, 1),
        ] {
            for &(t, m) in &yapilandirmalar {
                iki_gecis_kipi_ayarla(kip);
                ayrik_kipi_ayarla(ay);
                akis_kipi_ayarla(ak);
                let once = iki_gecis_karo_sayisi();
                let o = coz_zamanli(&p, t, m, 120);
                let yeni = iki_gecis_karo_sayisi() - once;
                if kip == 1 {
                    zorla_karo += yeni;
                }
                assert_eq!(
                    o, ref_ozet,
                    "{ad}: kip={kip} ayrik={ay} akis={ak} n_threads={t} mfd={m} çıktısı farklı"
                );
                if std::env::var_os("AV1OXIDE_M4_RAPOR").is_some() {
                    eprintln!(
                        "{ad} kip={kip} t={t} mfd={m}: {} kare, iki geçişli karo {yeni}",
                        o.len()
                    );
                }
            }
        }
    }
    iki_gecis_kipi_ayarla(255);
    ayrik_kipi_ayarla(255);
    akis_kipi_ayarla(255);
    if std::env::var_os("AV1OXIDE_MT_IVF").is_some() && !cfg!(feature = "msac-trace") {
        assert!(
            ayrik_kare_sayisi() > 0,
            "ayrık kip hiçbir karede denenmedi (8K akışlar verildi)"
        );
        assert!(
            akis_kare_sayisi() > 0,
            "çok karolu SB satırı akışı hiçbir karede denenmedi (8K akışlar verildi)"
        );
    }
    // `msac-trace` (all-features) iki geçişi kapatır (iz sıralaması tek geçiştir).
    if gordu && !cfg!(feature = "msac-trace") {
        assert!(
            zorla_karo > 0,
            "zorla kipte hiçbir karo iki geçişli çözülmedi: yol denenmedi"
        );
    }
}

/// Bozuk akış: iki geçişli çözümün kare çıktısı ve hata görünürlüğü tek geçişle aynı olmalı.
#[test]
fn bozuk_akista_iki_gecis_tek_gecisle_ayni() {
    let _k = SIRA.lock().unwrap_or_else(|e| e.into_inner());
    let td = kok().join(".cache/dav1d-test-data/8-bit/features/ccvb_film_grain.ivf");
    if !on_kosul::akis(
        "m4c_iki_gecis::bozuk_akista_iki_gecis_tek_gecisle_ayni",
        &td,
    ) {
        return;
    }
    let mut temiz = paketler(&td);
    temiz.truncate(16);
    let mut durum = 0x9e37_79b9_7f4a_7c15u64;
    let mut rnd = move |n: usize| -> usize {
        durum = durum
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((durum >> 33) as usize) % n
    };
    for _ in 0..40 {
        let mut p = temiz.clone();
        let k = 2 + rnd(p.len() - 3);
        let uzun = p[k].len();
        if uzun < 40 {
            continue;
        }
        for _ in 0..3 {
            let o = uzun / 2 + rnd(uzun / 2);
            p[k][o] ^= 1 << rnd(8);
        }
        let p = std::sync::Arc::new(p);
        for (t, m) in [(1usize, 1usize), (4, 1), (8, 4)] {
            iki_gecis_kipi_ayarla(0);
            let (o0, h0) = coz_toleransli_zamanli(&p, t, m);
            iki_gecis_kipi_ayarla(1);
            ayrik_kipi_ayarla(1);
            akis_kipi_ayarla(1);
            let (o1, h1) = coz_toleransli_zamanli(&p, t, m);
            assert_eq!(
                o0, o1,
                "bozuk kare {k}: t={t} mfd={m} iki geçişli çıktı farklı"
            );
            assert_eq!(
                h0 > 0,
                h1 > 0,
                "bozuk kare {k}: t={t} mfd={m} hata görünürlüğü farklı"
            );
        }
    }
    iki_gecis_kipi_ayarla(255);
    ayrik_kipi_ayarla(255);
    akis_kipi_ayarla(255);
}

/// Bütçe ayarlı çözüm (`allocation_limit = sinir`): kare özetleri, ilk hata ve `allocation_peak`.
/// `TryAgain` işlenir (önce kareler alınır, sonra paket yeniden gönderilir).
fn coz_sinirli(
    paketler: &[Vec<u8>],
    n_threads: usize,
    mfd: usize,
    sinir: usize,
) -> (Vec<[u64; 3]>, Option<av1oxide::error::Error>, usize) {
    let mut dec = Decoder::new(Config {
        n_threads,
        max_frame_delay: mfd,
        allocation_limit: Some(sinir),
        apply_grain: true,
        output_invisible_frames: true,
        ..Config::default()
    })
    .expect("çözücü");
    let mut out = Vec::new();
    let mut hata = None;
    'dis: for p in paketler {
        loop {
            match dec.send_packet(&Packet::new(p)) {
                Ok(()) => break,
                Err(av1oxide::error::Error::TryAgain) => {
                    while let Some(f) = dec.receive_frame().expect("kare") {
                        out.push(ozet(&f));
                    }
                }
                Err(e) => {
                    hata = Some(e);
                    break 'dis;
                }
            }
        }
        loop {
            match dec.receive_frame() {
                Ok(Some(f)) => out.push(ozet(&f)),
                Ok(None) => break,
                Err(e) => {
                    hata = Some(e);
                    break 'dis;
                }
            }
        }
    }
    if hata.is_none() {
        dec.flush();
        loop {
            match dec.receive_frame() {
                Ok(Some(f)) => out.push(ozet(&f)),
                Ok(None) => break,
                Err(e) => {
                    hata = Some(e);
                    break;
                }
            }
        }
    }
    (out, hata, dec.allocation_peak())
}

/// İki geçişli karo bantları sabit boyutludur ve kare başı bütçeden ayrılır: zorlanmış iki geçişli
/// çözümde (bütçe sınırı varken de) `P` (bütçe ayarlı koşuda ölçülür) belirlenimlidir, `Some(P)` aynı
/// çıktıyı hatasız verir, `Some(P - 1)` `BudgetExceeded { requested: P }` verir ve kare rezervasyonu
/// (`U`) bandı kapsar (`kare_butce_asimlari` artmaz).
#[test]
fn iki_gecis_sabit_bant_butcede_belirlenimli() {
    let _k = SIRA.lock().unwrap_or_else(|e| e.into_inner());
    let yapilandirmalar = [(1usize, 1usize), (4, 1), (4, 2), (8, 4)];
    let mut zorla_karo = 0usize;
    let mut gordu = false;
    for (ad, p) in akislar() {
        gordu = true;
        iki_gecis_kipi_ayarla(0);
        let ref_ozet = coz(&p, 1, 1);
        for &(t, m) in &yapilandirmalar {
            iki_gecis_kipi_ayarla(1);
            let asim0 = av1oxide::kare_butce_asimlari();
            let once = iki_gecis_karo_sayisi();
            let (o, h, tepe) = coz_sinirli(&p, t, m, 1usize << 40);
            zorla_karo += iki_gecis_karo_sayisi() - once;
            assert!(h.is_none(), "{ad} t={t} mfd={m}: geniş sınırda hata: {h:?}");
            assert_eq!(o, ref_ozet, "{ad} t={t} mfd={m}: çıktı referanstan farklı");
            let (o2, h2, tepe2) = coz_sinirli(&p, t, m, 1usize << 40);
            assert!(
                h2.is_none() && o2 == o,
                "{ad} t={t} mfd={m}: ikinci koşu farklı"
            );
            assert_eq!(tepe2, tepe, "{ad} t={t} mfd={m}: P belirlenimli değil");
            let (o3, h3, _) = coz_sinirli(&p, t, m, tepe);
            assert!(
                h3.is_none(),
                "{ad} t={t} mfd={m}: sınır = P hata verdi: {h3:?}"
            );
            assert_eq!(o3, ref_ozet, "{ad} t={t} mfd={m}: sınır = P çıktısı farklı");
            let (_, h4, _) = coz_sinirli(&p, t, m, tepe - 1);
            match h4 {
                Some(av1oxide::error::Error::BudgetExceeded { requested, limit }) => {
                    assert_eq!(requested, tepe, "{ad} t={t} mfd={m}: P − 1 isteği");
                    assert_eq!(limit, tepe - 1);
                }
                other => panic!("{ad} t={t} mfd={m}: P − 1 BudgetExceeded vermedi: {other:?}"),
            }
            assert_eq!(
                av1oxide::kare_butce_asimlari(),
                asim0,
                "{ad} t={t} mfd={m}: kare rezervasyonu (U) bandı kapsamadı"
            );
        }
    }
    iki_gecis_kipi_ayarla(255);
    if gordu && !cfg!(feature = "msac-trace") {
        assert!(
            zorla_karo > 0,
            "zorla kipte hiçbir karo iki geçişli çözülmedi: yol denenmedi"
        );
    }
}
