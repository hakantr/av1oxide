//! Aşama 2 F0.8: iptal sınamaları (çözümün başında, ortasında, sonunda; görevler
//! uçuştayken).
//!
//! Rust API'de iptal iki yoldan olur: [`Decoder::reset`] (dav1d `dav1d_flush`
//! karşılığı) ve `drop`. Her iş parçacığı × kare gecikmesi bileşiminde:
//!
//! 1. kilitlenme yok (zaman aşımı), panik yok;
//! 2. iptalden sonra **aynı** çözücüyle baştan çözüm, başvuru çözümüyle bit
//!    düzeyinde aynı kare dizisini verir (iptal durum sızdırmaz);
//! 3. Başvurunun `allocation_peak` değeri sınır olarak verildiğinde iptal deseni
//!    de `BudgetExceeded` almadan geçer (tepe iptal anından bağımsız). `n_fc = 1`'de
//!    başvuru bütçesiz koşunun tepesidir; `n_fc > 1`'de P bütçe ayarlı koşuda
//!    (`Some(1 << 40)`) ölçülür (bütçesiz kipte kare hattı tepesi tüketim zamanına bağlı
//!    olabilir; bkz. `Decoder::allocation_peak`). `n_fc > 1` her iptal deseni hem bütçesiz
//!    hem bütçeli koşar; debug derlemede bütçe gölgesi değişmezi bu yollarda da denetlenir.

#![forbid(unsafe_code)]
#![cfg(all(feature = "std", not(target_arch = "wasm32")))]

#[allow(dead_code)]
#[path = "common/on_kosul.rs"]
mod on_kosul;

use av1oxide::api::{Config, Decoder, Packet};
use av1oxide::error::Error;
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
    assert!(data.len() >= 32 && &data[0..4] == b"DKIF", "IVF bekleniyor");
    let mut out = Vec::new();
    let mut pos = 32usize;
    while pos + 12 <= data.len() {
        let size =
            u32::from_le_bytes([data[pos], data[pos + 1], data[pos + 2], data[pos + 3]]) as usize;
        pos += 12;
        if size > data.len() - pos {
            break;
        }
        out.push(data[pos..pos + size].to_vec());
        pos += size;
    }
    out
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

fn yapilandirma(n_threads: usize, mfd: usize, sinir: Option<usize>) -> Config {
    Config {
        n_threads,
        max_frame_delay: mfd,
        apply_grain: true,
        output_invisible_frames: true,
        allocation_limit: sinir,
        ..Config::default()
    }
}

/// Akışı baştan sona çözer; kare özetlerini ve ilk hatayı döndürür.
fn tam_coz(dec: &mut Decoder, p: &[Vec<u8>]) -> (Vec<[u64; 3]>, Option<Error>) {
    let mut out = Vec::new();
    let mut hata = None;
    let al = |dec: &mut Decoder, out: &mut Vec<[u64; 3]>, hata: &mut Option<Error>| loop {
        match dec.receive_frame() {
            Ok(Some(f)) => out.push(ozet(&f)),
            Ok(None) => break,
            Err(e) => {
                hata.get_or_insert(e);
            }
        }
    };
    for pk in p {
        if let Err(e) = dec.send_packet(&Packet::new(pk)) {
            hata.get_or_insert(e);
        }
        al(dec, &mut out, &mut hata);
    }
    dec.flush();
    al(dec, &mut out, &mut hata);
    (out, hata)
}

#[derive(Clone, Copy, Debug)]
enum Iptal {
    /// Hiç paket gönderilmeden.
    Bas,
    /// `k` paket gönderildikten sonra, kareler alınmadan (görevler uçuşta).
    Orta(usize),
    /// Bütün paketler gönderildi ve `flush` çağrıldı, kareler alınmadı.
    Son,
}

/// İptal senaryosu: paketleri gönder, iptal et (`reset`), sonra aynı çözücüyle
/// baştan çöz; `drop_sonu` ise ikinci çözümün ortasında çözücüyü düşür.
fn senaryo(
    p: &[Vec<u8>],
    cfg: Config,
    iptal: Iptal,
    drop_sonu: bool,
) -> (Vec<[u64; 3]>, Option<Error>) {
    let mut dec = Decoder::new(cfg).expect("çözücü");
    match iptal {
        Iptal::Bas => {}
        Iptal::Orta(k) => {
            for pk in p.iter().take(k) {
                let _ = dec.send_packet(&Packet::new(pk));
            }
        }
        Iptal::Son => {
            for pk in p {
                let _ = dec.send_packet(&Packet::new(pk));
            }
            dec.flush();
        }
    }
    dec.reset();
    let sonuc = tam_coz(&mut dec, p);
    if drop_sonu {
        // İkinci iptal: yarıda kalan çözümü uçuştaki görevlerle düşür.
        for pk in p.iter().take(p.len() / 2) {
            let _ = dec.send_packet(&Packet::new(pk));
        }
    }
    drop(dec);
    sonuc
}

#[test]
fn iptal_matrisi_kilitlenmez_durum_sizdirmaz_ve_tepeyi_asmaz() {
    let yol = kok().join(".cache/dav1d-test-data/8-bit/features/ccvb_film_grain.ivf");
    if !on_kosul::akis(
        "iptal_matrisi::iptal_matrisi_kilitlenmez_durum_sizdirmaz_ve_tepeyi_asmaz",
        &yol,
    ) {
        return;
    }
    let mut p = paketler(&yol);
    p.truncate(24);
    let p = std::sync::Arc::new(p);
    for (t, m) in [
        (1usize, 1usize),
        (2, 1),
        (4, 1),
        (8, 1),
        (2, 2),
        (4, 4),
        (8, 2),
        (8, 8),
    ] {
        // Başvuru: kesintisiz çözüm ve (n_fc = 1'de) bütçe tepesi.
        let mut ref_dec = Decoder::new(yapilandirma(t, m, None)).expect("çözücü");
        let (ref_cikti, ref_hata) = tam_coz(&mut ref_dec, &p);
        assert!(
            ref_hata.is_none(),
            "t={t} mfd={m}: başvuru hata {ref_hata:?}"
        );
        assert!(
            !ref_cikti.is_empty(),
            "t={t} mfd={m}: başvuru kare üretmedi"
        );
        let tepe = ref_dec.allocation_peak();
        let n_fc = yapilandirma(t, m, None).effective_frame_delay();
        // `n_fc > 1`: P bütçe ayarlı koşuda ölçülür.
        let tepe_b = if n_fc > 1 {
            let mut d = Decoder::new(yapilandirma(t, m, Some(1 << 40))).expect("çözücü");
            let (c, h) = tam_coz(&mut d, &p);
            assert!(h.is_none(), "t={t} mfd={m}: bütçeli başvuru hata {h:?}");
            assert_eq!(
                c, ref_cikti,
                "t={t} mfd={m}: bütçeli başvuru çıktısı farklı"
            );
            Some(d.allocation_peak())
        } else {
            None
        };
        drop(ref_dec);
        for iptal in [
            Iptal::Bas,
            Iptal::Orta(1),
            Iptal::Orta(5),
            Iptal::Orta(13),
            Iptal::Son,
        ] {
            for (drop_sonu, sinir) in [false, true].into_iter().flat_map(|d| {
                // Bütçesiz; n_fc = 1: sınır = başvuru tepesi; n_fc > 1: bütçeli P.
                let mut v = vec![(d, None)];
                if n_fc == 1 {
                    v.push((d, Some(tepe)));
                } else {
                    v.push((d, tepe_b));
                }
                v
            }) {
                let (tx, rx) = mpsc::channel();
                let pp = std::sync::Arc::clone(&p);
                std::thread::spawn(move || {
                    let _ = tx.send(senaryo(&pp, yapilandirma(t, m, sinir), iptal, drop_sonu));
                });
                let (cikti, hata) =
                    rx.recv_timeout(Duration::from_secs(120))
                        .unwrap_or_else(|_| {
                            panic!(
                                "ZAMAN AŞIMI ya da panik: t={t} mfd={m} {iptal:?} drop={drop_sonu}"
                            )
                        });
                assert!(
                    hata.is_none(),
                    "t={t} mfd={m} {iptal:?} drop={drop_sonu} sınır={sinir:?}: hata {hata:?}"
                );
                assert_eq!(
                    cikti, ref_cikti,
                    "t={t} mfd={m} {iptal:?} drop={drop_sonu}: iptal sonrası çıktı başvurudan farklı"
                );
            }
        }
    }
}
