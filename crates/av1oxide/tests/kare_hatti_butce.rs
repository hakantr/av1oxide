//! M4-E: kareler arası hat (`n_fc > 1`, varsayılan `max_frame_delay`) bellek bütçesi sözleşmesi.
//!
//! `m4d_mt_gorev` ve `threading_intra_frame` bütçe testleri `max_frame_delay = 1` ile koşar; kare
//! hattının (n_fc > 1) bütçe davranışı bu dosyada sınanır. `P`, bütçe ayarlı koşuda
//! (`Some(1 << 40)`) ölçülür: sınırlı kipte çıktı kuyruğu sınırlıdır (`Error::TryAgain`), bu
//! yüzden tepe tüketim zamanından bağımsızdır. Sınananlar: `allocation_peak` koşular ve tüketim
//! desenleri arasında belirlenimlidir, `Some(P)` aynı çıktıyla geçer, `Some(P - 1)` tam `P`
//! istekli `BudgetExceeded` verir ve kare rezervasyonu aşımı (`kare_butce_asimlari`) sıfırdır.
//! Tepe sınırı çözücü terimlerinden türetilir (gevşetilmez): `n_fc = 1` referans tepesi +
//! `n_fc * U_max` (kare başı en kötü durum rezervasyonu) + en büyük çıktı penceresi baytı.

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
    // Kare rezervasyonu (U) aşımlarını bulan Argon akışları (Annex B): 4:4:4 tek karolu SB hattı
    // + erken yayın (test7451, test24, test7280, test7229), çok karolu dalga (test7174) ve 7175.
    // (test7192, test6037_7206_6811, test8824, test15547 Rust Annex B ayrıştırıcısında açılmaz;
    // onlar C-ABI korpus taramasıyla doğrulanır.)
    let argon =
        kok().join(".cache/argon/extracted/argon_coveragetool_av1_base_and_extended_profiles_v2.1");
    let mut adaylar = adaylar;
    // `AV1OXIDE_KH_ARGON=0`: Argon akışlarını atla (TSan gibi çok yavaş ortamlar için).
    let argon_acik = std::env::var("AV1OXIDE_KH_ARGON").map_or(true, |v| v != "0");
    for (ad, alt) in [
        ("argon_7451", "profile1_core/streams/test7451.obu"),
        ("argon_24", "profile1_core_special/streams/test24.obu"),
        ("argon_7280", "profile1_core/streams/test7280.obu"),
        ("argon_7174", "profile1_core/streams/test7174.obu"),
        ("argon_7229", "profile1_core/streams/test7229.obu"),
        ("argon_7175", "profile1_core/streams/test7175.obu"),
    ] {
        if argon_acik {
            adaylar.push((ad, argon.join(alt), usize::MAX));
        }
    }
    let mut v = Vec::new();
    for (ad, yol, n) in adaylar {
        if yol.exists() {
            let mut p = if ad.starts_with("argon_") {
                // Section 5 (ilk OBU geçici sınırlayıcı) ya da Annex B; ayrıştırılamazsa tek paket.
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
        } else if std::env::var_os("AV1OXIDE_TEST_AKIS_GEREKLI").is_some() {
            panic!("akış yok: {}", yol.display());
        } else {
            eprintln!("ATLANDI: {}", yol.display());
        }
    }
    v
}

/// Tüketim deseni: 0 = her paketten sonra boşalana dek al, 1 = hepsini sonda al, 2 = rastgele aralıklarla al.
fn coz_desenli(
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
    let mut rng = 0x9e37_79b9_7f4a_7c15u64;
    let mut tryagain = 0usize;
    'dis: for p in paketler {
        // Bütçeli çözümde çıktı kuyruğu dolunca `TryAgain`: paket tüketilmemiştir; kare alıp yeniden gönder.
        loop {
            match dec.send_packet(&Packet::new(p)) {
                Ok(()) => break,
                Err(Error::TryAgain) => {
                    tryagain += 1;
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
        let al = match desen {
            0 => true,
            1 => false,
            _ => {
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                rng & 3 == 0
            }
        };
        if al {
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
    let _ = tryagain;
    ISTAT.set((
        dec.kare_rezervasyon_en_buyuk(),
        dec.cikti_penceresi_en_buyuk(),
    ));
    (out, hata, dec.allocation_peak())
}

// Son `coz_desenli` koşusunun tanı değerleri: `(U_max, çıktı penceresi en büyük bayt)`.
// Test iş parçacığına özeldir (testler paralel koşar).
thread_local! {
    static ISTAT: std::cell::Cell<(usize, usize)> = const { std::cell::Cell::new((0, 0)) };
}

fn coz(
    paketler: &[Vec<u8>],
    n_threads: usize,
    max_frame_delay: usize,
    sinir: Option<usize>,
) -> (Vec<[u64; 3]>, Option<Error>, usize) {
    coz_desenli(paketler, n_threads, max_frame_delay, sinir, 0)
}

/// `(n_threads, max_frame_delay)` çiftleri: varsayılan (0) ve açık kare gecikmeleri.
const CIFTLER: [(usize, usize); 6] = [(2, 2), (4, 0), (4, 2), (8, 0), (8, 4), (8, 8)];

/// Argon akışları (büyük kareler, 4:4:4, çok karolu, SB satırı boru hattı) yalnız `n_fc` 2 / 4 / 8.
const CIFTLER_ARGON: [(usize, usize); 3] = [(2, 2), (4, 4), (8, 8)];

fn ciftler_of(ad: &str) -> &'static [(usize, usize)] {
    if ad.starts_with("argon_") {
        &CIFTLER_ARGON
    } else {
        &CIFTLER
    }
}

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
        for &(nt, mfd) in ciftler_of(ad) {
            let et = format!("{ad} t{nt} fd{mfd}");
            let (cikti, h, _) = coz(&p, nt, mfd, None);
            if h.is_some() || cikti != ref_cikti {
                sorunlar.push(format!("{et}: çıktı/hata farklı ({h:?})"));
                continue;
            }
            // Tepe, bütçeli (sınır ayarlı) yapılandırmada ölçülür: yalnız o kipte tepe sözleşmesi
            // ve geri basınç vardır.
            let (_, _, tepe) = coz(&p, nt, mfd, Some(1 << 40));
            let tekrar: Vec<usize> = (0..3).map(|_| coz(&p, nt, mfd, Some(1 << 40)).2).collect();
            if tekrar.iter().any(|&t| t != tepe) {
                sorunlar.push(format!("{et}: tepe değişken {tepe} {tekrar:?}"));
                continue;
            }
            // Bütçeli çözümde (sınır ayarlı) çıktı payı sabit pencerede sayılır ve kuyruk dolunca
            // `TryAgain` geri basıncı vardır: tüketim deseni (her paketten sonra / yalnız
            // geri basınçta / rastgele) tepeyi değiştirmemelidir ve tepe desenden bağımsızdır.
            for desen in [0u8, 1, 2] {
                let (c, h, t1) = coz_desenli(&p, nt, mfd, Some(1 << 40), desen);
                if h.is_some() || c != ref_cikti {
                    sorunlar.push(format!(
                        "{et}: tüketim deseni {desen}: çıktı/hata farklı ({h:?})"
                    ));
                    continue;
                }
                if t1 != tepe {
                    sorunlar.push(format!("{et}: tüketim deseni {desen}: tepe {t1} != {tepe}"));
                }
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
    let asim = av1oxide::kare_butce_asimlari();
    if asim != 0 {
        sorunlar.push(format!("kare rezervasyonu (U) {asim} kez aşıldı"));
    }
    assert!(sorunlar.is_empty(), "{}", sorunlar.join("\n"));
}

#[test]
fn kare_hatti_tepe_n_fc_kati_sinirli() {
    for (ad, p) in akislar() {
        let (_, _, ref_tepe) = coz(&p, 1, 1, None);
        for &(nt, mfd) in ciftler_of(ad) {
            let (_, _, tepe) = coz(&p, nt, mfd, Some(1 << 40));
            let nfc = n_fc(nt, mfd);
            eprintln!(
                "TEPE {ad} t{nt} fd{mfd} n_fc={nfc} ref={ref_tepe} tepe={tepe} oran={:.2}",
                tepe as f64 / ref_tepe as f64
            );
            // Sınır çözücünün kendi terimlerinden türetilir: referans payı + `n_fc` kare
            // rezervasyonu + çıktı penceresi. `ref_tepe` (n_fc = 1 tepesi) yuvalardaki referansları
            // ve tek karenin geçici ayırmasını içerir; hat bu referans payına `n_fc` eşzamanlı
            // kare için `U_max` (kare başına rezervasyon, her karenin üst sınırı) ve çıktı
            // penceresini (son `2 * n_fc` emeklilik) ekler. Sabit bir gözlenmiş oran yoktur;
            // `U` formülü değişirse sınır da değişir.
            let (u_max, pencere) = ISTAT.get();
            let sinir = ref_tepe + nfc * u_max + pencere;
            eprintln!(
                "SINIR {ad} t{nt} fd{mfd}: tepe={tepe} sinir={sinir} oran={:.2}",
                tepe as f64 / sinir as f64
            );
            assert!(
                tepe <= sinir,
                "{ad} t{nt} fd{mfd}: tepe {tepe} > ref {ref_tepe} + {nfc} * U_max {u_max} + pencere {pencere}"
            );
        }
    }
}
