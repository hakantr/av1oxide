//! Alan O2 — dar kare (kare genişliği bloğa yakın) akışlarında `put`/`prep` skaler devri.
//!
//! Kök neden: `mc_block_genel` içinde süzgeç penceresi referansın içindeyken (kesri sıfır olan
//! eksende pay gerekmez) doğrudan çağrı yapılır; ancak SIMD `put`/`prep` sözleşmesi kaynak satır
//! adımının `(w + 7) · bpp` bayttan az olmamasını da ister. Genişliği 128 piksel olan karede 128
//! genişliğinde blok bu koşulu bozar ve çağrı skaler devre düşerdi (x86_64 AVX512ICL, AVX2 ve
//! aarch64 NEON aynı sözleşmeyi paylaşır; çıktı doğruydu, yalnız hız ve `skaler_devir_sayisi`
//! etkilenirdi). Düzeltme: bu durumda `emu_edge` yoluna düşülür.
//!
//! Test, devir sayacının sıfır kaldığını ve kare sayısını denetler. Argon akışları yoksa ön koşul
//! ilkesiyle atlanır.

#![forbid(unsafe_code)]

#[path = "common/helpers.rs"]
mod common;

use av1oxide::api::{Config, Decoder, Packet};
use av1oxide::dsp::mc::skaler_devir_sayisi;
use common::on_kosul::{self, Neden};
use std::path::{Path, PathBuf};

const ARGON: &str = ".cache/argon/extracted/argon_coveragetool_av1_base_and_extended_profiles_v2.1";

const AKISLAR: [&str; 5] = [
    "profile0_core/streams/test10373_10136.obu",
    "profile0_core/streams/test6935_9448_10117.obu",
    "profile1_core/streams/test7170.obu",
    "profile2_core/streams/test9148_15478_738.obu",
    "profile1_core/streams/test7216_3587.obu",
];

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("workspace kök dizini")
        .to_path_buf()
}

fn leb128(dilim: &[u8]) -> Option<(usize, usize)> {
    let mut deger = 0usize;
    for (i, &b) in dilim.iter().take(8).enumerate() {
        deger |= usize::from(b & 0x7f) << (i * 7);
        if b & 0x80 == 0 {
            return Some((deger, i + 1));
        }
    }
    None
}

/// Section 5 (`has_size_field`) ya da Annex-B `.obu` dosyasını zaman birimi paketlerine ayırır.
fn paketler(veri: &[u8]) -> Vec<Vec<u8>> {
    if veri.len() >= 2 && ((veri[0] >> 3) & 0x0f) == 2 && (veri[0] & 0x02) != 0 {
        let mut paketler = Vec::new();
        let mut cur = Vec::new();
        let mut pos = 0usize;
        let mut ok = true;
        while pos < veri.len() {
            let hdr = veri[pos];
            let ext = usize::from((hdr & 0x04) != 0);
            if hdr & 0x02 == 0 || pos + 1 + ext > veri.len() {
                ok = false;
                break;
            }
            let Some((boy, n)) = leb128(&veri[pos + 1 + ext..]) else {
                ok = false;
                break;
            };
            let toplam = 1 + ext + n + boy;
            if pos + toplam > veri.len() {
                ok = false;
                break;
            }
            if ((hdr >> 3) & 0x0f) == 2 && !cur.is_empty() {
                paketler.push(core::mem::take(&mut cur));
            }
            cur.extend_from_slice(&veri[pos..pos + toplam]);
            pos += toplam;
        }
        if ok && !cur.is_empty() {
            paketler.push(cur);
            return paketler;
        }
    }
    let mut paketler = Vec::new();
    let mut pos = 0usize;
    while pos < veri.len() {
        let Some((tu, n1)) = leb128(&veri[pos..]) else {
            break;
        };
        pos += n1;
        let tu_son = (pos + tu).min(veri.len());
        let mut pkt = Vec::new();
        while pos < tu_son {
            let Some((kare, n2)) = leb128(&veri[pos..tu_son]) else {
                break;
            };
            pos += n2;
            let kare_son = (pos + kare).min(tu_son);
            while pos < kare_son {
                let Some((obu, n3)) = leb128(&veri[pos..kare_son]) else {
                    break;
                };
                pos += n3;
                if obu == 0 || pos + obu > kare_son {
                    break;
                }
                let hdr = veri[pos];
                let ext = usize::from((hdr & 0x04) != 0);
                if hdr & 0x02 != 0 {
                    pkt.extend_from_slice(&veri[pos..pos + obu]);
                } else {
                    let hdr_boy = (1 + ext).min(obu);
                    pkt.push(hdr | 0x02);
                    if ext == 1 && hdr_boy == 2 {
                        pkt.push(veri[pos + 1]);
                    }
                    let mut kalan = obu - hdr_boy;
                    loop {
                        let mut b = (kalan & 0x7f) as u8;
                        kalan >>= 7;
                        if kalan != 0 {
                            b |= 0x80;
                        }
                        pkt.push(b);
                        if kalan == 0 {
                            break;
                        }
                    }
                    pkt.extend_from_slice(&veri[pos + hdr_boy..pos + obu]);
                }
                pos += obu;
            }
        }
        if !pkt.is_empty() {
            paketler.push(pkt);
        }
        pos = tu_son;
    }
    paketler
}

fn coz(yol: &Path) -> usize {
    let veri = std::fs::read(yol).expect("akış okunamadı");
    let mut dec = Decoder::new(Config {
        n_threads: 1,
        max_frame_delay: 1,
        apply_grain: true,
        ..Config::default()
    })
    .expect("çözücü");
    let mut kareler = 0usize;
    for p in paketler(&veri) {
        dec.send_packet(&Packet::new(&p)).expect("paket");
        while dec.receive_frame().expect("kare").is_some() {
            kareler += 1;
        }
    }
    dec.flush();
    while dec.receive_frame().expect("kare").is_some() {
        kareler += 1;
    }
    kareler
}

#[test]
fn dar_kare_akislarinda_mc_skaler_devri_olmaz() {
    let kok = repo_root().join(ARGON);
    let mut kosan = 0;
    for rel in AKISLAR {
        let yol = kok.join(rel);
        if !yol.is_file() {
            on_kosul::eksik(
                "mc_devir_dar_kare::dar_kare_akislarinda_mc_skaler_devri_olmaz",
                Neden::OracleVerisiYok,
                &format!("Argon akışı yok: {rel}"),
            );
            continue;
        }
        let once = skaler_devir_sayisi();
        let kareler = coz(&yol);
        assert!(kareler > 0, "{rel}: kare çıkmadı");
        assert_eq!(
            skaler_devir_sayisi(),
            once,
            "{rel}: MC skaler devri (kare genişliğine yakın blok, kaynak adımı < (w + 7) · bpp)"
        );
        kosan += 1;
    }
    println!("mc_devir_dar_kare: {kosan}/{} akış koştu", AKISLAR.len());
}
