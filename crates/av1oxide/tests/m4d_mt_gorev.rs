//! M4-D K4 adım 2: kare içi görev grafiği (varsayılan yol; `AV1OXIDE_M4D_MT=0` kapatır) doğruluk testi.
//!
//! `m4d_mt_ayarla` ile kapalıyken `n_threads = 1` referans çıktı alınır; açıkken aynı akışlar
//! `n_threads = 2, 3, 4, 8` ile (`max_frame_delay = 1`) çözülür, kare özetleri **bit düzeyinde
//! aynı** olmalıdır. Görev grafiği sayacının artması beklenir (yolun gerçekten denendiğini
//! kanıtlar). Bozuk akışta kare çıktısı ve hata görünürlüğü de aynı olmalıdır. Bellek bütçesi:
//! görev grafiğinde `allocation_peak` belirlenimlidir, `allocation_limit = Some(P)` aynı çıktıyla
//! geçer, `P − 1` tam `P` istekli `BudgetExceeded` verir; görevlerin ölçülen tepesi kare başı
//! rezervasyonu aşmaz.

#![forbid(unsafe_code)]
#![cfg(all(feature = "std", not(target_arch = "wasm32")))]

#[allow(dead_code)]
#[path = "common/on_kosul.rs"]
mod on_kosul;

use av1oxide::api::{Config, Decoder, Packet};
use av1oxide::decode::sbpipe::{
    m4d_kisma_olcumu, m4d_mt_ayarla, m4d_mt_kare_sayisi, m4d_rezervasyon_olcumu,
};
use av1oxide::error::Error;
use av1oxide::frame::{Frame, PlaneType};
use std::path::{Path, PathBuf};

/// Bayrak genel olduğundan testler birbirini beklemeli.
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

/// Hata toleranslı çözüm: paket/kare hataları sayılır, çözüm sonraki paketlerle sürer.
fn coz(paketler: &[Vec<u8>], n_threads: usize, strict: bool) -> (Vec<[u64; 3]>, usize) {
    let mut dec = Decoder::new(Config {
        n_threads,
        max_frame_delay: 1,
        apply_grain: true,
        output_invisible_frames: true,
        strict_std_compliance: strict,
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

fn akislar() -> Vec<(&'static str, Vec<Vec<u8>>)> {
    let td = kok().join(".cache/dav1d-test-data");
    let adaylar: Vec<(&str, PathBuf, usize)> = vec![
        // Çok karo sütunu ve satırı (karo satırı sınırı `row_lpf`, karo sütunu `tx_right`).
        (
            "tiling",
            td.join("8-bit/features/non_uniform_tiling.ivf"),
            24,
        ),
        // Film grain + CDEF + LR (tek karo: tek görev zinciri).
        ("ccvb", td.join("8-bit/features/ccvb_film_grain.ivf"), 12),
        (
            "fg10",
            td.join("10-bit/film_grain/av1-1-b10-23-film_grain-50.ivf"),
            12,
        ),
        // 4:2:2, tek yükseklik (son SB satırı şeridi, kroma kenar satırları).
        ("422_8b", td.join("8-bit/film_grain/422_oddheight.ivf"), 12),
        (
            "422_10b",
            td.join("10-bit/film_grain/422_oddheight.ivf"),
            12,
        ),
        // Tüm intra (şeritler arası intra kenar satırı kopyası).
        ("allintra", td.join("8-bit/intra/av1-1-b8-02-allintra.ivf"), 12),
        // Temporal MV kaydı (karo ızgarasından tmvs).
        ("mfmv", td.join("8-bit/mfmv/av1-1-b8-06-mfmv.ivf"), 24),
        ("lossless12", td.join("12-bit/features/lossless.ivf"), 8),
        (
            "vq006",
            td.join("8-bit/vq_suite/Syntax_AV1_mainb8ss420_432x240_006_vq_aom_ctest_4.2.stripped.ivf"),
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
        if on_kosul::akis("m4d_mt_gorev::akislar", &yol) {
            let mut p = paketler(&yol);
            p.truncate(n);
            v.push((ad, p));
        }
    }
    v
}

#[test]
fn gorev_grafigi_tek_is_parcacigiyla_bit_ayni() {
    let _k = SIRA.lock().unwrap_or_else(|e| e.into_inner());
    let mut gordu = false;
    let mut kullanildi = 0u64;
    for (ad, p) in akislar() {
        gordu = true;
        for strict in [false, true] {
            m4d_mt_ayarla(0);
            let eski = coz(&p, 1, strict);
            assert!(!eski.0.is_empty(), "{ad}: referans kare üretmedi");
            m4d_mt_ayarla(1);
            for n in [2usize, 3, 4, 8] {
                let once = m4d_mt_kare_sayisi();
                let yeni = coz(&p, n, strict);
                kullanildi += m4d_mt_kare_sayisi() - once;
                assert_eq!(
                    yeni, eski,
                    "{ad}: strict={strict} n_threads={n} görev grafiği çıktısı farklı"
                );
            }
            // Tek iş parçacığında görev grafiği kullanılmaz.
            let once = m4d_mt_kare_sayisi();
            let st = coz(&p, 1, strict);
            assert_eq!(
                m4d_mt_kare_sayisi(),
                once,
                "{ad}: n_threads=1 görev grafiğini kullandı"
            );
            assert_eq!(st, eski, "{ad}: n_threads=1 çıktısı farklı");
        }
    }
    m4d_mt_ayarla(255);
    if gordu && !cfg!(feature = "msac-trace") {
        assert!(kullanildi > 0, "görev grafiği hiçbir karede denenmedi");
    }
}

/// Bozuk akış: kare çıktısı ve hata görünürlüğü tek iş parçacıklı çözümle aynı olmalı.
#[test]
fn bozuk_akista_gorev_grafigi_tek_is_parcacigiyla_ayni() {
    let _k = SIRA.lock().unwrap_or_else(|e| e.into_inner());
    let td = kok().join(".cache/dav1d-test-data/8-bit/features");
    for (ad, n) in [
        ("non_uniform_tiling.ivf", 16usize),
        ("ccvb_film_grain.ivf", 8),
    ] {
        let yol = td.join(ad);
        if !on_kosul::akis(
            "m4d_mt_gorev::bozuk_akista_gorev_grafigi_tek_is_parcacigiyla_ayni",
            &yol,
        ) {
            continue;
        }
        let mut temiz = paketler(&yol);
        temiz.truncate(n);
        let mut durum = 0x9e37_79b9_7f4a_7c15u64;
        let mut rnd = move |n: usize| -> usize {
            durum = durum
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((durum >> 33) as usize) % n
        };
        for _ in 0..24 {
            let mut p = temiz.clone();
            let k = 1 + rnd(p.len() - 1);
            let len = p[k].len();
            for _ in 0..1 + rnd(8) {
                let i = rnd(len);
                p[k][i] ^= 1 << rnd(8);
            }
            m4d_mt_ayarla(0);
            let eski = coz(&p, 1, false);
            m4d_mt_ayarla(1);
            for n in [2usize, 4, 8] {
                let yeni = coz(&p, n, false);
                assert_eq!(
                    yeni, eski,
                    "{ad}: bozuk paket {k}: n_threads={n} görev grafiği farklı"
                );
            }
        }
    }
    m4d_mt_ayarla(255);
}

/// Bütçe sınırıyla çözüm: kare özetleri, ilk hata ve `allocation_peak`.
fn coz_sinirli(
    paketler: &[Vec<u8>],
    n_threads: usize,
    sinir: Option<usize>,
) -> (Vec<[u64; 3]>, Option<Error>, usize) {
    let mut dec = Decoder::new(Config {
        n_threads,
        max_frame_delay: 1,
        allocation_limit: sinir,
        apply_grain: true,
        output_invisible_frames: true,
        ..Config::default()
    })
    .expect("çözücü");
    let mut out = Vec::new();
    let mut hata = None;
    'dis: for p in paketler {
        if let Err(e) = dec.send_packet(&Packet::new(p)) {
            hata = Some(e);
            break;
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

/// Görev grafiği bellek bütçesi sözleşmesi: tepe belirlenimli, `P` geçer, `P − 1` tam `P` istekli
/// `BudgetExceeded`; sınır altında da görev grafiği kullanılır; görevlerin ölçülen tepesi kare
/// başı rezervasyonu aşmaz.
#[test]
fn gorev_grafigi_butce_tepesi_belirlenimli_ve_rezervasyon_yeterli() {
    let _k = SIRA.lock().unwrap_or_else(|e| e.into_inner());
    m4d_mt_ayarla(1);
    let (_, _, asim0) = m4d_rezervasyon_olcumu();
    let mut gordu = false;
    for (ad, p) in akislar() {
        if !matches!(ad, "tiling" | "ccvb" | "422_10b" | "mfmv" | "vq006") {
            continue;
        }
        gordu = true;
        for n in [2usize, 4, 8] {
            let (cikti, hata, tepe) = coz_sinirli(&p, n, None);
            assert!(
                hata.is_none(),
                "{ad}: n_threads={n} sınırsız hata: {hata:?}"
            );
            for _ in 0..2 {
                let (_, _, t) = coz_sinirli(&p, n, None);
                assert_eq!(
                    t, tepe,
                    "{ad}: n_threads={n} allocation_peak belirlenimli değil"
                );
            }
            let once = m4d_mt_kare_sayisi();
            let (c, h, t) = coz_sinirli(&p, n, Some(tepe));
            assert!(
                h.is_none(),
                "{ad}: n_threads={n} sınır = P hata verdi: {h:?}"
            );
            assert_eq!(c, cikti, "{ad}: n_threads={n} sınır = P çıktısı farklı");
            assert_eq!(t, tepe, "{ad}: n_threads={n} sınır = P tepesi farklı");
            if !cfg!(feature = "msac-trace") {
                assert!(
                    m4d_mt_kare_sayisi() > once,
                    "{ad}: n_threads={n} sınır altında görev grafiği kullanılmadı"
                );
            }
            let (_, h, _) = coz_sinirli(&p, n, Some(tepe - 1));
            match h {
                Some(Error::BudgetExceeded { requested, limit }) => {
                    assert_eq!(requested, tepe, "{ad}: n_threads={n} P − 1 isteği");
                    assert_eq!(limit, tepe - 1);
                }
                other => panic!("{ad}: n_threads={n} P − 1 BudgetExceeded vermedi: {other:?}"),
            }
        }
    }
    m4d_mt_ayarla(255);
    let (u, gercek, asim) = m4d_rezervasyon_olcumu();
    assert_eq!(asim, asim0, "görevlerin ölçülen tepesi rezervasyonu aştı");
    if gordu && !cfg!(feature = "msac-trace") {
        assert!(
            u >= gercek && gercek > 0,
            "rezervasyon ölçümü: U {u}, gerçek {gercek}"
        );
    }
}

/// Görev grafiği yalnız `n_fc = 1`de: kareler arası boru hattında (`max_frame_delay = 2`) bellek
/// sınırı verilince erken yayın kapanır ama kareler yine eski yoldan gider. `n_fc > 1`de
/// `allocation_peak` bütçe ayarlı koşuda (`Some(büyük)`) ölçülür: `Some(P)` aynı çıktıyı hatasız
/// verir, `Some(P − 1)` `BudgetExceeded { requested: P }` verir; döngü `TryAgain`'i işler
/// (önce kareler alınır, sonra paket yeniden gönderilir).
#[test]
fn kareler_arasi_boru_hattinda_gorev_grafigi_kullanilmaz() {
    let yol = kok().join(".cache/dav1d-test-data/8-bit/features/ccvb_film_grain.ivf");
    if !on_kosul::akis(
        "m4d_mt_gorev::kareler_arasi_boru_hattinda_gorev_grafigi_kullanilmaz",
        &yol,
    ) {
        return;
    }
    let _k = SIRA.lock().unwrap_or_else(|e| e.into_inner());
    let mut p = paketler(&yol);
    p.truncate(8);
    m4d_mt_ayarla(1);
    let coz_hat = |sinir: Option<usize>| -> (Vec<[u64; 3]>, Option<Error>, usize) {
        let mut dec = Decoder::new(Config {
            n_threads: 4,
            max_frame_delay: 2,
            allocation_limit: sinir,
            apply_grain: true,
            output_invisible_frames: true,
            ..Config::default()
        })
        .expect("çözücü");
        let mut out = Vec::new();
        let mut hata = None;
        'dis: for q in &p {
            loop {
                match dec.send_packet(&Packet::new(q)) {
                    Ok(()) => break,
                    Err(Error::TryAgain) => {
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
    };
    let once = m4d_mt_kare_sayisi();
    let (cikti, h0, _) = coz_hat(None);
    assert!(h0.is_none(), "sınırsız koşu hata verdi: {h0:?}");
    let (c0, h1, tepe) = coz_hat(Some(1 << 40));
    assert!(h1.is_none(), "geniş sınırlı koşu hata verdi: {h1:?}");
    assert_eq!(c0, cikti, "Some(1 << 40) çıktısı sınırsızdan farklı");
    let (c, h2, tepe2) = coz_hat(Some(tepe));
    assert!(h2.is_none(), "sınır = P hata verdi: {h2:?}");
    assert_eq!(c, cikti, "sınır = P çıktısı farklı");
    assert_eq!(tepe2, tepe, "P belirlenimli değil");
    let (_, h3, _) = coz_hat(Some(tepe - 1));
    match h3 {
        Some(Error::BudgetExceeded { requested, limit }) => {
            assert_eq!(requested, tepe, "P − 1 isteği");
            assert_eq!(limit, tepe - 1);
        }
        other => panic!("P − 1 BudgetExceeded vermedi: {other:?}"),
    }
    assert_eq!(
        m4d_mt_kare_sayisi(),
        once,
        "kareler arası boru hattında görev grafiği kullanıldı"
    );
    m4d_mt_ayarla(255);
}

/// Bellek kısması: küçük, çok karolu karede (240×100, 8 karo) zincir başı tamponlar düzlemlerden
/// büyüktür; işçi sayısı kare başı canlı defter + tek işçili rezervasyona göre azaltılır, çıktı
/// `n_threads = 1` ile aynı kalır ve tepe onun iki katını aşmaz (kısmasız t8'de ~3,5 kat).
#[test]
fn gorev_grafigi_kucuk_karede_bellek_kismasi() {
    let yol = kok().join(".cache/dav1d-test-data/8-bit/features/redundant_frame_header.ivf");
    if !on_kosul::akis(
        "m4d_mt_gorev::gorev_grafigi_kucuk_karede_bellek_kismasi",
        &yol,
    ) {
        return;
    }
    let _k = SIRA.lock().unwrap_or_else(|e| e.into_inner());
    let p = paketler(&yol);
    m4d_mt_ayarla(1);
    let (ref_cikti, h, ref_tepe) = coz_sinirli(&p, 1, None);
    assert!(h.is_none(), "n_threads=1 hata: {h:?}");
    for n in [2usize, 4, 8] {
        let (kare0, isci0) = m4d_kisma_olcumu();
        let (cikti, h, tepe) = coz_sinirli(&p, n, None);
        assert!(h.is_none(), "n_threads={n} hata: {h:?}");
        assert_eq!(cikti, ref_cikti, "n_threads={n} çıktı farklı");
        assert!(
            tepe <= ref_tepe.saturating_mul(2),
            "n_threads={n} allocation_peak {tepe} > 2 × {ref_tepe}"
        );
        if !cfg!(feature = "msac-trace") {
            let (kare1, isci1) = m4d_kisma_olcumu();
            assert!(
                kare1 > kare0 && isci1 > isci0,
                "n_threads={n}: bellek kısması uygulanmadı"
            );
        }
    }
    m4d_mt_ayarla(255);
}
