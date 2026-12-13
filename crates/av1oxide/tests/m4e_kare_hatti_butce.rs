//! M4-E: kareler arası hat (`n_fc > 1`, varsayılan `max_frame_delay`) bellek bütçesi sözleşmesi.
//!
//! `m4d_mt_gorev` ve `threading_intra_frame` bütçe testleri `max_frame_delay = 1` ile koşar; kare
//! hattının (n_fc > 1) bütçe davranışı bu dosyada sınanır: `allocation_peak` koşular arasında
//! belirlenimlidir, `allocation_limit = Some(P)` aynı çıktıyla geçer, `P - 1` tam `P` istekli
//! `BudgetExceeded` verir (sınırlı ve sınırsız koşu aynı yoldan gider) ve tepe, tek iş parçacıklı
//! referans tepesinin `2 * n_fc` katını aşmaz (`n_fc` kare eşzamanlı; her biri kare başı
//! rezervasyonunu tutar).

#![forbid(unsafe_code)]
#![cfg(all(feature = "std", not(target_arch = "wasm32")))]

use av1oxide::api::{Config, Decoder, Packet};
use av1oxide::error::Error;
use av1oxide::frame::{Frame, PlaneType};
use std::path::{Path, PathBuf};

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

fn akislar() -> Vec<(&'static str, Vec<Vec<u8>>)> {
    let td = kok().join(".cache/dav1d-test-data");
    let adaylar: Vec<(&str, PathBuf, usize)> = vec![
        ("tiling", td.join("8-bit/features/non_uniform_tiling.ivf"), 24),
        ("ccvb", td.join("8-bit/features/ccvb_film_grain.ivf"), 12),
        ("mfmv", td.join("8-bit/mfmv/av1-1-b8-06-mfmv.ivf"), 24),
        ("redundant", td.join("8-bit/features/redundant_frame_header.ivf"), 24),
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
            v.push((ad, p));
        }
    }
    v
}

fn coz(
    paketler: &[Vec<u8>],
    n_threads: usize,
    max_frame_delay: usize,
    sinir: Option<usize>,
) -> (Vec<[u64; 3]>, Option<Error>, usize) {
    let mut dec = Decoder::new(Config {
        n_threads,
        max_frame_delay,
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

/// `(n_threads, max_frame_delay)` çiftleri: varsayılan (0) ve açık kare gecikmeleri.
const CIFTLER: [(usize, usize); 6] = [(2, 2), (4, 0), (4, 2), (8, 0), (8, 4), (8, 8)];

fn n_fc(n_threads: usize, mfd: usize) -> usize {
    Config {
        n_threads,
        max_frame_delay: mfd,
        ..Config::default()
    }
    .effective_frame_delay()
}

#[test]
fn kare_hatti_butce_tepesi_belirlenimli_ve_p_p_eksi_1() {
    let mut sorunlar: Vec<String> = Vec::new();
    for (ad, p) in akislar() {
        let (ref_cikti, h, _) = coz(&p, 1, 1, None);
        assert!(h.is_none(), "{ad}: referans hata {h:?}");
        for (nt, mfd) in CIFTLER {
            let et = format!("{ad} t{nt} fd{mfd}");
            let (cikti, h, tepe) = coz(&p, nt, mfd, None);
            if h.is_some() || cikti != ref_cikti {
                sorunlar.push(format!("{et}: çıktı/hata farklı ({h:?})"));
                continue;
            }
            let tekrar: Vec<usize> = (0..3).map(|_| coz(&p, nt, mfd, None).2).collect();
            if tekrar.iter().any(|&t| t != tepe) {
                sorunlar.push(format!("{et}: tepe değişken {tepe} {tekrar:?}"));
                continue;
            }
            let (c, h, _) = coz(&p, nt, mfd, Some(tepe));
            if h.is_some() || c != ref_cikti {
                sorunlar.push(format!("{et}: P bütçe başarısız ({h:?})"));
            }
            let (_, h, _) = coz(&p, nt, mfd, Some(tepe - 1));
            if h != Some(Error::BudgetExceeded {
                requested: tepe,
                limit: tepe - 1,
            }) {
                sorunlar.push(format!("{et}: P-1 beklenen hata değil ({h:?})"));
            }
        }
    }
    assert!(sorunlar.is_empty(), "{}", sorunlar.join("\n"));
}

#[test]
fn kare_hatti_tepe_n_fc_kati_sinirli() {
    for (ad, p) in akislar() {
        let (_, _, ref_tepe) = coz(&p, 1, 1, None);
        for (nt, mfd) in CIFTLER {
            let (_, _, tepe) = coz(&p, nt, mfd, None);
            let nfc = n_fc(nt, mfd);
            eprintln!(
                "TEPE {ad} t{nt} fd{mfd} n_fc={nfc} ref={ref_tepe} tepe={tepe} oran={:.2}",
                tepe as f64 / ref_tepe as f64
            );
            assert!(
                tepe <= ref_tepe.saturating_mul(2 * nfc),
                "{ad} t{nt} fd{mfd}: tepe {tepe} > 2 * {nfc} * {ref_tepe}"
            );
        }
    }
}
