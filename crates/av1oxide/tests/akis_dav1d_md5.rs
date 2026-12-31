//! X-T — akış düzeyinde dav1d MD5 doğrulaması (derlenen mimarinin bütün CPU düzeylerinde).
//!
//! Birim düzeyindeki MC/OBMC testleri çözücünün **çağıran** mantığını (OBMC komşu geometrisi,
//! `obmc_ust` / `obmc_sol` döngüleri, hedef ofsetleri, kroma çifti ortak geometri) örtmez; bu
//! mantık yalnız gerçek akışlarda çalışır. Bu test depodaki akışları her CPU düzeyinde
//! (`Config::cpu_mask`; x86'da `none` … `avx512icl`, `aarch64`'te `none`, `neon`, `dotprod`)
//! çözer ve dav1d `--muxer md5` özetiyle (`.cache/dav1d-test-data/**/meson.build` değerleri)
//! karşılaştırır: ISA yolları ile skaler yol arasında ve dav1d ile bit düzeyinde fark yok.

#![forbid(unsafe_code)]
#![cfg(feature = "std")]

#[path = "common/helpers.rs"]
mod common;

use av1oxide::api::{Config, Decoder, Packet};
use av1oxide::cpu::CpuLevel;
use av1oxide::frame::PlaneType;
use common::cpu_duzeyi::MIMARI_DUZEYLERI;
use common::md5::Md5;
use std::path::{Path, PathBuf};

fn kok() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

/// dav1d `md5` muxer'ı: her kare için Y, U, V satırları (görünür genişlik, 8 bpc bayt,
/// yüksek bit derinliğinde 16 bit LE).
pub fn ozet(yol: &Path, seviye: CpuLevel) -> (String, usize) {
    let baytlar = std::fs::read(yol).unwrap_or_else(|e| panic!("{}: {e}", yol.display()));
    let mut okuyucu =
        av1oxide::container::ivf::IvfReader::new(baytlar.as_slice()).expect("IVF başlığı");
    let mut cozucu = Decoder::new(Config {
        n_threads: 1,
        max_frame_delay: 1,
        cpu_mask: seviye.cpu_mask(),
        ..Config::default()
    })
    .expect("çözücü");
    let mut md5 = Md5::new();
    let mut kare = 0usize;
    let mut tampon = Vec::new();
    let al = |c: &mut Decoder, md5: &mut Md5, kare: &mut usize| {
        while let Some(f) = c.receive_frame().expect("kare") {
            for pt in [PlaneType::Y, PlaneType::U, PlaneType::V] {
                if let Some(p) = f.plane(pt) {
                    let b = f.bit_depth().bytes_per_sample();
                    for y in 0..p.height() {
                        md5.ekle(&p.row(y).expect("satır")[..p.width() * b]);
                    }
                }
            }
            *kare += 1;
        }
    };
    while let Some(pts) = okuyucu.read_packet_into(&mut tampon).expect("paket") {
        cozucu
            .send_packet(&Packet::with_timestamp(&tampon, pts))
            .expect("gönderim");
        al(&mut cozucu, &mut md5, &mut kare);
    }
    cozucu.flush();
    al(&mut cozucu, &mut md5, &mut kare);
    (md5.hex(), kare)
}

/// (dosya, dav1d md5) — depodaki akışlar (`tests/fixtures/streams`).
const DEPO_AKISLARI: [(&str, &str); 2] = [
    (
        "Syntax_AV1_mainb8ss420_432x240_001_vq_aom_ctest_4.2.stripped.ivf",
        "74cd1c55dc974ee2d13bf6b2a38aeecb",
    ),
    (
        "Syntax_AV1_mainb8ss420_432x240_002_vq_aom_ctest_4.2.stripped.ivf",
        "a9249d720bf9a7dcddce9e358e9aa967",
    ),
];

/// (göreli yol, dav1d md5): `.cache/dav1d-test-data` altındaki 10/12 bpc akışlar, süzgeç
/// penceresi kroma düzleminin sol kenarına bir sütun taşan üç küçük akış ve bileşik ortalamanın
/// doğrudan yazılamadığı iki küçük akış (son ikisi). Üçüncü taraf test vektörleri depoya
/// kopyalanmaz; önbellek yoksa test atlanır (ATLANDI iletisi).
const ONBELLEK_AKISLARI: [(&str, &str); 11] = [
    (
        "10-bit/data/00000671.ivf",
        "827a458a97061dfcdb8b05039ca1e531",
    ),
    (
        "10-bit/data/00000672.ivf",
        "c26f65fd2594013867d137cd6faa6bd0",
    ),
    (
        "10-bit/data/00000716.ivf",
        "73be89ae15e0f938d7d3d7f1f6d3dd0d",
    ),
    (
        "12-bit/data/00000731.ivf",
        "d5d8ccb6fbbc38e23e0e4bdae55814ba",
    ),
    (
        "12-bit/data/00000732.ivf",
        "6c4f29604973c01832fe508294ff4aca",
    ),
    (
        "12-bit/data/00000776.ivf",
        "8bae3bd0632dc1e0ec8289afc1991cd5",
    ),
    (
        "8-bit/issues/309_odd_width.ivf",
        "30d31f7c74575e58366898534a87841d",
    ),
    (
        "10-bit/data/00000729.ivf",
        "2893cc6059329cd01fe0e4bbbbd76d69",
    ),
    (
        "12-bit/data/00000742.ivf",
        "87eb4452241a401392fd9071cecd811e",
    ),
    // İki MV'si tam piksel bileşik blok, ölçekli referansla.
    (
        "8-bit/data/00001131.ivf",
        "d4ac430b5d47793078bb8d7e7957380f",
    ),
    // İki MV'si tam piksel bileşik blok, küresel warp ile.
    (
        "8-bit/data/00000793.ivf",
        "0b3c096328894978ca244eeece51fbcc",
    ),
];

#[test]
fn md5_sabit_vektor() {
    let mut m = Md5::new();
    m.ekle(b"The quick brown fox jumps over the lazy dog");
    assert_eq!(m.hex(), "9e107d9d372bb6826bd81d3542a419d6");
    assert_eq!(Md5::new().hex(), "d41d8cd98f00b204e9800998ecf8427e");
}

#[test]
fn depo_akislari_her_cpu_duzeyinde_dav1d_md5() {
    let dizin = kok().join("tests/fixtures/streams");
    for (ad, beklenen) in DEPO_AKISLARI {
        let yol = dizin.join(ad);
        for &seviye in MIMARI_DUZEYLERI {
            let (got, kare) = ozet(&yol, seviye);
            assert!(kare > 0, "{ad}: kare yok");
            assert_eq!(got, beklenen, "{ad} {seviye:?}: dav1d md5 ile fark");
        }
    }
}

#[test]
fn onbellek_akislari_her_cpu_duzeyinde_dav1d_md5() {
    // `.cache` depo kökündedir (crate dizininin iki üstü).
    let dizin = kok().join("../../.cache/dav1d-test-data");
    if !common::on_kosul::akis(
        "akis_dav1d_md5::onbellek_akislari_her_cpu_duzeyinde_dav1d_md5",
        &dizin,
    ) {
        return;
    }
    for (ad, beklenen) in ONBELLEK_AKISLARI {
        let yol = dizin.join(ad);
        if !common::on_kosul::akis(
            "akis_dav1d_md5::onbellek_akislari_her_cpu_duzeyinde_dav1d_md5",
            &yol,
        ) {
            continue;
        }
        for &seviye in MIMARI_DUZEYLERI {
            let (got, kare) = ozet(&yol, seviye);
            assert!(kare > 0, "{ad}: kare yok");
            assert_eq!(got, beklenen, "{ad} {seviye:?}: dav1d md5 ile fark");
        }
    }
}
