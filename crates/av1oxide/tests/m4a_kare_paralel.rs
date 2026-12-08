//! M4a: ilerlemeli referans (erken yayın) + kare paralelliği doğruluk matrisi.
//!
//! Her akış `n_threads ∈ {1,2,3,4,8,16}` × `max_frame_delay ∈ {0,1,2,4,8}` ile çözülür; kare
//! özetleri tek iş parçacıklı/`mfd = 1` referansla **bit düzeyinde aynı** olmalıdır. Her çözüm
//! zaman aşımlı bir izleyicide koşar (kilitlenme testi). Erken yayın sayacı (`erken_kare_sayisi`)
//! bağımlı karelerin gerçekten ilerlemeli referans kullandığını doğrular.
//!
//! Akışlar `.cache` altındadır; yoksa ilgili akış atlanır. Gerçek 8K dosyalar için
//! `AV1OXIDE_MT_IVF` (`:` ile ayrılmış yollar, `AV1OXIDE_MT_KARE` kare sayısı) kullanılır.
//! Doğrulama kipi (`AV1OXIDE_M4_DOGRULA=1`): erken yayınlanan satırlar kare bitince kesin
//! sonuçla karşılaştırılır (süzgeç gecikmesi hesabını denetler).

#![forbid(unsafe_code)]
#![cfg(all(feature = "std", not(target_arch = "wasm32")))]

use av1oxide::api::{Config, Decoder, Packet};
use av1oxide::frame::{Frame, PlaneType};
use std::path::{Path, PathBuf};
use std::sync::mpsc;
use std::time::Duration;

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
        (
            "vq002",
            kok().join("crates/av1oxide/tests/fixtures/streams/Syntax_AV1_mainb8ss420_432x240_002_vq_aom_ctest_4.2.stripped.ivf"),
            24,
        ),
    ];
    let mut v = Vec::new();
    for (ad, yol, n) in adaylar {
        if yol.exists() {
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
fn kare_paralelligi_matrisi_bit_ayni_ve_kilitlenmez() {
    let iplikler = [1usize, 2, 3, 4, 8, 16];
    let mfdler = [0usize, 1, 2, 4, 8];
    let mut toplam_erken = 0u64;
    let mut gordu = false;
    for (ad, p) in akislar() {
        gordu = true;
        let p = std::sync::Arc::new(p);
        let ref_ozet = coz_zamanli(&p, 1, 1, 120);
        assert!(!ref_ozet.is_empty(), "{ad}: referans kare üretmedi");
        for &t in &iplikler {
            for &m in &mfdler {
                let once = av1oxide::decode::sbpipe::erken_kare_sayisi();
                let o = coz_zamanli(&p, t, m, 120);
                let erken = av1oxide::decode::sbpipe::erken_kare_sayisi() - once;
                toplam_erken += erken;
                assert_eq!(
                    o, ref_ozet,
                    "{ad}: n_threads={t} mfd={m} çıktısı referanstan farklı"
                );
                if std::env::var_os("AV1OXIDE_M4_RAPOR").is_some() {
                    eprintln!("{ad} t={t} mfd={m}: {} kare, erken yayın {erken}", o.len());
                }
            }
        }
    }
    // `msac-trace` (all-features) SB satırı boru hattını kapatır; erken yayın yalnız boru hattında vardır.
    if gordu && !cfg!(feature = "msac-trace") {
        assert!(
            toplam_erken > 0,
            "hiçbir karede erken yayın (ilerlemeli referans) kullanılmadı: matris yolu denenmedi"
        );
    }
}

/// İptal/boşaltma: uçuştaki karelerle `reset` ve `drop` bekleyenleri serbest bırakmalı.
#[test]
fn ucustaki_karelerle_reset_ve_drop_kilitlenmez() {
    let td = kok().join(".cache/dav1d-test-data/8-bit/features/ccvb_film_grain.ivf");
    if !td.exists() {
        return;
    }
    let mut p = paketler(&td);
    p.truncate(24);
    let p = std::sync::Arc::new(p);
    for (t, m) in [(4usize, 4usize), (8, 2), (16, 8)] {
        for kes in [3usize, 7, 12] {
            let (tx, rx) = mpsc::channel();
            let pp = std::sync::Arc::clone(&p);
            std::thread::spawn(move || {
                let mut dec = Decoder::new(Config {
                    n_threads: t,
                    max_frame_delay: m,
                    apply_grain: true,
                    ..Config::default()
                })
                .expect("çözücü");
                for pk in pp.iter().take(kes) {
                    let _ = dec.send_packet(&Packet::new(pk));
                }
                // Uçuşta karelerle sıfırla, sonra yeniden çöz; sonunda çözücüyü uçuşta düşür.
                dec.reset();
                for pk in pp.iter().take(kes) {
                    let _ = dec.send_packet(&Packet::new(pk));
                    while let Ok(Some(_)) = dec.receive_frame() {}
                }
                for pk in pp.iter().skip(kes).take(4) {
                    let _ = dec.send_packet(&Packet::new(pk));
                }
                drop(dec);
                let _ = tx.send(());
            });
            rx.recv_timeout(Duration::from_secs(120))
                .unwrap_or_else(|_| panic!("ZAMAN AŞIMI: reset/drop t={t} mfd={m} kes={kes}"));
        }
    }
}
