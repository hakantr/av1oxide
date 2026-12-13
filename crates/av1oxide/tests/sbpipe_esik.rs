//! SB satırı boru hattı (`decode::sbpipe`) eşiği: kare yeterince SB satırı
//! içermiyorsa hat kullanılmaz (küçük karede bariyer ve doldurma/boşaltma
//! gecikmesi kazancı aşar; vq002_t8 ölçümü), eşiğin üstünde kullanılır.
//!
//! Kare sayacı süreç geneli olduğundan bu dosyada tek test vardır (ayrı süreç;
//! başka bir testin hattı sayacı oynatamaz).
//!
//! Hat eski yoldadır (`AV1OXIDE_M4D_MT=0`; varsayılan görev grafiği hattın
//! yerini alır): test eski yola sabitlenir.

#![forbid(unsafe_code)]
#![cfg(all(
    feature = "std",
    not(target_arch = "wasm32"),
    not(feature = "msac-trace")
))]

#[allow(dead_code)]
#[path = "common/on_kosul.rs"]
mod on_kosul;

use av1oxide::api::{Config, Decoder, Packet};
use std::path::{Path, PathBuf};

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("depo kökü")
        .to_path_buf()
}

fn paketler(path: &Path) -> Vec<Vec<u8>> {
    let data = std::fs::read(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    assert!(data.len() >= 32 && &data[0..4] == b"DKIF", "IVF değil");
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

fn coz(paketler: &[Vec<u8>], n_threads: usize) {
    let mut d = Decoder::new(Config {
        n_threads,
        max_frame_delay: 1,
        ..Config::default()
    })
    .expect("çözücü");
    for p in paketler {
        d.send_packet(&Packet::new(p)).expect("paket");
        while d.receive_frame().expect("kare").is_some() {}
    }
    d.flush();
    while d.receive_frame().expect("kare").is_some() {}
}

#[test]
fn boru_hatti_kucuk_karede_kapali_buyuk_karede_acik() {
    av1oxide::decode::sbpipe::m4d_mt_ayarla(0);
    let root = repo_root();
    let kucuk = root.join(
        "crates/av1oxide/tests/fixtures/streams/Syntax_AV1_mainb8ss420_432x240_002_vq_aom_ctest_4.2.stripped.ivf",
    );
    let mut p = paketler(&kucuk);
    p.truncate(40);
    // 432x240 (128'lik SB ile 2 satır < eşik): hat hiç devreye girmemeli.
    for n in [2usize, 4, 8] {
        let once = av1oxide::decode::sbpipe::kare_sayisi();
        coz(&p, n);
        assert_eq!(
            av1oxide::decode::sbpipe::kare_sayisi(),
            once,
            "n_threads={n}: eşik altı karede boru hattı kullanıldı"
        );
    }
    // 480p ccvb (4 SB satırı >= eşik): hat devreye girmeli (akış önbellekte yoksa atlanır).
    let buyuk = root.join(".cache/dav1d-test-data/8-bit/features/ccvb_film_grain.ivf");
    if on_kosul::akis(
        "sbpipe_esik::boru_hatti_kucuk_karede_kapali_buyuk_karede_acik",
        &buyuk,
    ) {
        let mut p = paketler(&buyuk);
        p.truncate(40);
        let once = av1oxide::decode::sbpipe::kare_sayisi();
        coz(&p, 4);
        assert!(
            av1oxide::decode::sbpipe::kare_sayisi() > once,
            "eşik üstü karede boru hattı kullanılmadı"
        );
    }
    av1oxide::decode::sbpipe::m4d_mt_ayarla(255);
}
