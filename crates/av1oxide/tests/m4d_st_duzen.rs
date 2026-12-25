//! M4-D K4 adım 1: tek iş parçacıklı kare düzeni (karo × SB satırı birimi, SB satırı başına
//! tmvs ve süzgeç) doğruluk testi.
//!
//! `m4d_kipi_ayarla` ile kapalı (eski düzen: karo karo çözüm, kare sonu süzgeçler) ve açık
//! düzen (kip 1: süzgeç bir SB satırı gecikmeli, kip 2: hemen + intra kenar satırı takası, kip 3:
//! süzgeçler kare sonunda) aynı akışları `n_threads = 1` ile çözer; kare özetleri **bit düzeyinde aynı** olmalıdır.
//! Açık kipte düzenle çözülen kare sayacının artması beklenir (yolun gerçekten denendiğini
//! kanıtlar); çok iş parçacıklı çözümde sayaç artmamalıdır (MT yolu değişmez). Bozuk akışta
//! kare çıktısı ve hata görünürlüğü iki düzende aynı olmalıdır.

#![forbid(unsafe_code)]
#![cfg(all(feature = "std", not(target_arch = "wasm32")))]

#[allow(dead_code)]
#[path = "common/on_kosul.rs"]
mod on_kosul;

use av1oxide::api::{Config, Decoder, Packet};
use av1oxide::decode::sbpipe::{m4d_kare_sayisi, m4d_kipi_ayarla};
use av1oxide::frame::{Frame, PlaneType};
use std::path::{Path, PathBuf};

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
        // Film grain + CDEF + LR (tek karo).
        ("ccvb", td.join("8-bit/features/ccvb_film_grain.ivf"), 12),
        (
            "fg10",
            td.join("10-bit/film_grain/av1-1-b10-23-film_grain-50.ivf"),
            12,
        ),
        // Çok karo sütunu ve satırı (karo × SB satırı sırası, karo sınırı LF düzeltmeleri).
        (
            "tiling",
            td.join("8-bit/features/non_uniform_tiling.ivf"),
            24,
        ),
        // 4:2:2, tek yükseklik (son SB satırı, kroma süzgeç sınırları).
        ("422_8b", td.join("8-bit/film_grain/422_oddheight.ivf"), 12),
        (
            "422_10b",
            td.join("10-bit/film_grain/422_oddheight.ivf"),
            12,
        ),
        // Tüm intra (intra kenarının süzülmemiş üst satırı).
        ("allintra", td.join("8-bit/intra/av1-1-b8-02-allintra.ivf"), 12),
        // Temporal MV projeksiyonu (SB satırı başına load/save tmvs).
        ("mfmv", td.join("8-bit/mfmv/av1-1-b8-06-mfmv.ivf"), 24),
        // 12 bit kayıpsız (süzgeçler kapalı).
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
        if on_kosul::akis("m4d_st_duzen::akislar", &yol) {
            let mut p = paketler(&yol);
            p.truncate(n);
            v.push((ad, p));
        }
    }
    v
}

#[test]
fn st_duzeni_eski_duzenle_bit_ayni() {
    let _k = SIRA.lock().unwrap_or_else(|e| e.into_inner());
    let mut gordu = false;
    let mut kullanildi = 0u64;
    for (ad, p) in akislar() {
        gordu = true;
        for strict in [false, true] {
            m4d_kipi_ayarla(0);
            let eski = coz(&p, 1, strict);
            assert!(!eski.0.is_empty(), "{ad}: referans kare üretmedi");
            // Kip 1: süzgeç bir SB satırı gecikmeli; kip 2: hemen (intra kenar satırı takası);
            // kip 3: yalnız çözüm düzeni, süzgeçler kare sonunda.
            for kip in [1u8, 2, 3] {
                m4d_kipi_ayarla(kip);
                let once = m4d_kare_sayisi();
                let yeni = coz(&p, 1, strict);
                kullanildi += m4d_kare_sayisi() - once;
                assert_eq!(
                    yeni, eski,
                    "{ad}: strict={strict} kip={kip} ST düzeni çıktısı farklı"
                );
                // Çok iş parçacıklı çözüm düzeni kullanmaz (MT yolu bu adımda değişmez).
                let once = m4d_kare_sayisi();
                let mt = coz(&p, 4, strict);
                assert_eq!(
                    m4d_kare_sayisi(),
                    once,
                    "{ad}: n_threads=4 ST düzenini kullandı"
                );
                assert_eq!(mt, eski, "{ad}: strict={strict} n_threads=4 çıktısı farklı");
            }
        }
    }
    m4d_kipi_ayarla(255);
    // `msac-trace` sembol izi karo sırasına bağlıdır: iz açıkken ST düzeni kapalıdır (eski düzen).
    if gordu && !cfg!(feature = "msac-trace") {
        assert!(kullanildi > 0, "ST düzeni hiçbir karede denenmedi");
    }
}

/// Otomatik kip (varsayılan) küçük karelerde eski düzeni seçer; çıktı aynıdır.
#[test]
fn otomatik_kip_kucuk_karede_kapali() {
    if std::env::var_os("AV1OXIDE_M4D").is_some() {
        return;
    }
    let _k = SIRA.lock().unwrap_or_else(|e| e.into_inner());
    for (ad, p) in akislar().into_iter().take(3) {
        m4d_kipi_ayarla(0);
        let eski = coz(&p, 1, false);
        m4d_kipi_ayarla(255);
        let once = m4d_kare_sayisi();
        assert_eq!(coz(&p, 1, false), eski, "{ad}: otomatik kip çıktısı farklı");
        assert_eq!(
            m4d_kare_sayisi(),
            once,
            "{ad}: küçük karede ST düzeni kullanıldı"
        );
    }
}

/// Bozuk akış: iki düzenin kare çıktısı ve hata görünürlüğü aynı olmalı.
#[test]
fn bozuk_akista_st_duzeni_eski_duzenle_ayni() {
    let _k = SIRA.lock().unwrap_or_else(|e| e.into_inner());
    let td = kok().join(".cache/dav1d-test-data/8-bit/features");
    for (ad, n) in [
        ("non_uniform_tiling.ivf", 16usize),
        ("ccvb_film_grain.ivf", 8),
    ] {
        let yol = td.join(ad);
        if !on_kosul::akis(
            "m4d_st_duzen::bozuk_akista_st_duzeni_eski_duzenle_ayni",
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
            m4d_kipi_ayarla(0);
            let eski = coz(&p, 1, false);
            for kip in [1u8, 2, 3] {
                m4d_kipi_ayarla(kip);
                let yeni = coz(&p, 1, false);
                assert_eq!(
                    yeni, eski,
                    "{ad}: bozuk paket {k}: kip={kip} ST düzeni farklı"
                );
            }
        }
    }
    m4d_kipi_ayarla(255);
}
