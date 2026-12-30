//! M4-E: görev grafiği (`AV1OXIDE_M4E=2`) kareler arası hatta (`n_fc > 1`) bellek bütçesi
//! sözleşmesi. Grafiğin kare başı rezervasyonu kare başlığından hesaplanan en kötü durum üst
//! sınırıdır (`U`ya gönderimde girer; canlı deftere bağlı işçi kısması yoktur), bu yüzden bütçeli
//! koşu belirlenimlidir: `allocation_peak` (`P`, `Some(1 << 40)` koşusunda ölçülür) tekrarlarda
//! ve tüketim desenlerinde aynıdır, `Some(P)` aynı çıktıyı verir, `Some(P - 1)` tam `P` istekli
//! `BudgetExceeded` verir ve kare rezervasyonu aşımı (`kare_butce_asimlari`) artmaz.
//!
//! Ortam değişkeni süreç başında okunur (testler `unsafe` kullanamaz): test kendini
//! `AV1OXIDE_M4E=2` (grafik) ve `AV1OXIDE_M4E=0` (eski yol) ile alt süreçte yeniden çalıştırır.

#![forbid(unsafe_code)]
#![cfg(all(feature = "std", not(target_arch = "wasm32")))]

use av1oxide::api::{Config, Decoder, Packet};
use av1oxide::error::Error;
use av1oxide::frame::{Frame, PlaneType};
use std::path::{Path, PathBuf};

#[path = "common/on_kosul.rs"]
#[allow(dead_code)]
mod on_kosul;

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
    let argon =
        kok().join(".cache/argon/extracted/argon_coveragetool_av1_base_and_extended_profiles_v2.1");
    let adaylar: Vec<(&str, PathBuf, usize)> = vec![
        (
            "tiling",
            td.join("8-bit/features/non_uniform_tiling.ivf"),
            24,
        ),
        (
            "argon_7174",
            argon.join("profile1_core/streams/test7174.obu"),
            usize::MAX,
        ),
        (
            "argon_7175",
            argon.join("profile1_core/streams/test7175.obu"),
            usize::MAX,
        ),
    ];
    let mut v = Vec::new();
    for (ad, yol, n) in adaylar {
        if on_kosul::akis("m4e_graf_butce::akislar", &yol) {
            let mut p = if ad.starts_with("argon_") {
                let veri = std::fs::read(&yol).unwrap();
                if veri.len() > 2 && (veri[0] >> 3) & 0xF == 2 {
                    vec![veri]
                } else {
                    av1oxide::container::AnnexBDemuxer::demux_all(&veri).expect("Annex B")
                }
            } else {
                paketler(&yol)
            };
            p.truncate(n);
            v.push((ad, p));
        }
    }
    v
}

/// `(çıktı özetleri, ilk hata, allocation_peak)`; `TryAgain` işlenir (önce kareler alınır, sonra
/// paket yeniden gönderilir). `desen`: 0 her paketten sonra al, 1 yalnız geri basınçta / sonda al.
fn coz(
    paketler: &[Vec<u8>],
    n_threads: usize,
    max_frame_delay: usize,
    sinir: Option<usize>,
    desen: u8,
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
        loop {
            match dec.send_packet(&Packet::new(p)) {
                Ok(()) => break,
                Err(Error::TryAgain) => {
                    let mut aldi = false;
                    while let Ok(Some(f)) = dec.receive_frame() {
                        out.push(ozet(&f));
                        aldi = true;
                    }
                    if !aldi {
                        hata = Some(Error::TryAgain);
                        break 'dis;
                    }
                }
                Err(e) => {
                    hata = Some(e);
                    break 'dis;
                }
            }
        }
        if desen == 0 {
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

const COCUK: &str = "AV1OXIDE_M4E_GRAF_BUTCE_COCUK";

#[test]
fn m4e_graf_sinirli_kosu_belirlenimli() {
    let Some(kip) = std::env::var_os(COCUK) else {
        // İki yol da yaşar: grafik (varsayılan, `AV1OXIDE_M4E=2`) ve eski yol (`AV1OXIDE_M4E=0`).
        let exe = std::env::current_exe().expect("test ikilisi");
        for kip in ["2", "0"] {
            let durum = std::process::Command::new(&exe)
                .args([
                    "--exact",
                    "m4e_graf_sinirli_kosu_belirlenimli",
                    "--nocapture",
                ])
                .env("AV1OXIDE_M4E", kip)
                .env(COCUK, kip)
                .status()
                .expect("alt süreç");
            assert!(
                durum.success(),
                "AV1OXIDE_M4E={kip} alt süreci başarısız: {durum:?}"
            );
        }
        return;
    };
    let graf_beklenir = kip == "2";
    let mut sorunlar: Vec<String> = Vec::new();
    let mut graf_kare = 0u64;
    let asim0 = av1oxide::kare_butce_asimlari();
    let (_, _, gorev_asim0) = av1oxide::decode::sbpipe::m4d_rezervasyon_olcumu();
    let akislar = akislar();
    for (ad, p) in &akislar {
        let (ref_cikti, h, _) = coz(p, 1, 1, None, 0);
        assert!(h.is_none(), "{ad}: referans hata {h:?}");
        for (nt, mfd) in [(4usize, 2usize), (8, 4), (8, 8)] {
            let et = format!("{ad} t{nt} fd{mfd}");
            // Sınırsız koşu: çıktı n_fc = 1 ile aynı, kare rezervasyonu aşılmaz.
            let a0 = av1oxide::kare_butce_asimlari();
            let k0 = av1oxide::decode::sbpipe::m4d_mt_kare_sayisi();
            let (c, h, _) = coz(p, nt, mfd, None, 0);
            graf_kare += av1oxide::decode::sbpipe::m4d_mt_kare_sayisi() - k0;
            if h.is_some() || c != ref_cikti {
                sorunlar.push(format!("{et}: sınırsız çıktı/hata farklı ({h:?})"));
                continue;
            }
            if av1oxide::kare_butce_asimlari() != a0 {
                sorunlar.push(format!("{et}: sınırsız koşuda U aşıldı"));
            }
            // Sınırlı koşu: tepe tekrarlarda ve tüketim desenlerinde aynı; grafik açık.
            let k1 = av1oxide::decode::sbpipe::m4d_mt_kare_sayisi();
            let (c, h, tepe) = coz(p, nt, mfd, Some(1 << 40), 0);
            if h.is_some() || c != ref_cikti {
                sorunlar.push(format!("{et}: sınırlı çıktı/hata farklı ({h:?})"));
                continue;
            }
            let sinirli_graf = av1oxide::decode::sbpipe::m4d_mt_kare_sayisi() - k1;
            graf_kare += sinirli_graf;
            eprintln!("GRAFBUTCE {et} P={tepe} graf_kare(sinirli)={sinirli_graf}");
            let mut bozuk = false;
            for desen in [0u8, 1, 0] {
                let (c, h, t1) = coz(p, nt, mfd, Some(1 << 40), desen);
                if h.is_some() || c != ref_cikti || t1 != tepe {
                    sorunlar.push(format!(
                        "{et}: desen {desen}: tepe {t1} != {tepe} ya da çıktı/hata farklı ({h:?})"
                    ));
                    bozuk = true;
                }
            }
            if bozuk {
                continue;
            }
            let (c, h, _) = coz(p, nt, mfd, Some(tepe), 0);
            if h.is_some() || c != ref_cikti {
                sorunlar.push(format!("{et}: P bütçe başarısız ({h:?})"));
            }
            let (_, h, _) = coz(p, nt, mfd, Some(tepe - 1), 0);
            if h != Some(Error::BudgetExceeded {
                requested: tepe,
                limit: tepe - 1,
            }) {
                sorunlar.push(format!("{et}: P-1 beklenen hata değil ({h:?})"));
            }
        }
    }
    if av1oxide::kare_butce_asimlari() != asim0 {
        sorunlar.push("kare rezervasyonu (U) aşıldı".to_string());
    }
    // Grafiğin kendi rezervasyonu: görevlerin ölçülen tepesi (askıya alınan karo zincirleri dahil)
    // kare başında ayrılan üst sınırı aşmaz.
    let (_, _, gorev_asim) = av1oxide::decode::sbpipe::m4d_rezervasyon_olcumu();
    if gorev_asim != gorev_asim0 {
        sorunlar.push(format!(
            "görev tepesi rezervasyonu {} karede aştı",
            gorev_asim - gorev_asim0
        ));
    }
    // `msac-trace` özelliği açıkken izleme etkindir ve grafik hiç kullanılmaz (`trace_active`).
    // Hiç akış yoksa (taze klon) olumlu denetim yapılamaz; eksikliği `akislar` bildirdi.
    if graf_beklenir {
        assert!(
            cfg!(feature = "msac-trace") || akislar.is_empty() || graf_kare > 0,
            "görev grafiği hiç kullanılmadı"
        );
    } else {
        assert_eq!(graf_kare, 0, "AV1OXIDE_M4E=0: grafik kullanılmamalı");
    }
    assert!(sorunlar.is_empty(), "{}", sorunlar.join("\n"));
}
