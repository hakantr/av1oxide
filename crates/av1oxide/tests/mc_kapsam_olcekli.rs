//! X-T — ölçekli `put`/`prep` (8 ve 10/12 bpc; SSSE3 ve AVX2) **kapsamlı** tarama.
//!
//! Eski testler (`mc_olcekli_*`, `mc16_olcekli_*`) her `(w, h, süzgeç)` hücresinde yalnız 2–6
//! rastgele parametre kümesi örnekler; `dy` hiç 512'nin altına inmez (adım başına 0 yeni ara
//! satır kolları), `dx` ve `dy`'nin 1024 çevresindeki değerleri (1023/1025, 2047) ve alt
//! piksel başlangıç fazlarının (`mx`, `my`) süzgeç dizinini değiştiren sınırları (15/16,
//! 63/64 …) rastgele örneklenir. Bu dosya sözleşmedeki (`1 ≤ dx, dy ≤ 2048`, `0 ≤ mx, my <
//! 1024`) kenar değerlerini sistematik tarar.
//!
//! Yatay ve dikey eksenler ayrık işlendiğinden tarama iki ızgaradır: (`dx` × `mx`) tam
//! ızgarası üç sabit (`dy`, `my`) ile; (`dy` × `my`) tam ızgarası üç sabit (`dx`, `mx`) ile.
//! `w` ∈ {2, 4, 8, 16} × `h` ∈ {1…32 temsilcileri, 6/12/24 dahil} × 10 süzgeç birleşimi
//! (süzgeç tablosu `w ≤ 4` / `h ≤ 4` ayrımı 4 ve 5/8 sınırlarında); w ≥ 32'de temsilciler.
//! Hedefe koruyucu bayt konur; kaynak dilimi okuma bölgesinin son baytında biter.
#![cfg(target_arch = "x86_64")]
#![forbid(unsafe_code)]

#[path = "common/helpers.rs"]
mod common;

use av1oxide::dsp::mc::{Filter2d, McDsp, McPrepScaledFn, McPutScaledFn, skaler_devir_sayisi};
use av1oxide::frame::BitDepth;
use common::mc_kapsam::{DESEN_SAYISI, Rng, dolu8, dolu16, jetonlar};
use common::on_kosul::{self, Neden};

const NOBETCI: u8 = 0xA5;
const NOBETCI16: i16 = 0x5A5A;

struct Tablo {
    put: [McPutScaledFn; 10],
    prep: [McPrepScaledFn; 10],
}

fn tablo(isa: &str, b16: bool, test: &str) -> Option<Tablo> {
    #[cfg(target_arch = "x86_64")]
    {
        let j = jetonlar();
        if isa == "ssse3" {
            if let Some(t) = j.ssse3 {
                return Some(if b16 {
                    use av1oxide::dsp::x86::mc16_olcekli_ssse3 as o;
                    Tablo {
                        put: Filter2d::ALL.map(|f| o::put_scaled_fn(t, f)),
                        prep: Filter2d::ALL.map(|f| o::prep_scaled_fn(t, f)),
                    }
                } else {
                    use av1oxide::dsp::x86::mc_olcekli_ssse3 as o;
                    Tablo {
                        put: Filter2d::ALL.map(|f| o::put_scaled_fn(t, f)),
                        prep: Filter2d::ALL.map(|f| o::prep_scaled_fn(t, f)),
                    }
                });
            }
        } else if let Some(t) = j.avx2 {
            return Some(if b16 {
                use av1oxide::dsp::x86::mc16_olcekli as o;
                Tablo {
                    put: Filter2d::ALL.map(|f| o::put_scaled_fn(t, f)),
                    prep: Filter2d::ALL.map(|f| o::prep_scaled_fn(t, f)),
                }
            } else {
                use av1oxide::dsp::x86::mc_olcekli as o;
                Tablo {
                    put: Filter2d::ALL.map(|f| o::put_scaled_fn(t, f)),
                    prep: Filter2d::ALL.map(|f| o::prep_scaled_fn(t, f)),
                }
            });
        }
    }
    on_kosul::eksik(
        test,
        Neden::isa(),
        "[X-T] ölçekli MC kapsam taraması ISA düzeyi ister",
    );
    None
}

/// Adım değerleri: sözleşme uçları (1, 2048), 1024 çevresi, süzgeç dizini sınırları.
const ADIMLAR: [i32; 14] = [
    1, 64, 65, 255, 511, 512, 1023, 1024, 1025, 1536, 1999, 2047, 2048, 777,
];
/// Başlangıç fazları: 0, süzgeç dizini sınırları (64'ün katları ± 1), 1023.
const FAZLAR: [i32; 9] = [0, 1, 63, 64, 65, 513, 960, 1008, 1023];

type Param = (i32, i32, i32, i32); // (mx, my, dx, dy)

fn parametreler() -> Vec<Param> {
    let mut v = Vec::new();
    let sabit_dikey = [(0, 1024), (1023, 2048), (517, 1537)]; // (my, dy)
    let sabit_yatay = [(0, 1024), (1023, 2048), (333, 1539)]; // (mx, dx)
    for &dx in &ADIMLAR {
        for &mx in &FAZLAR {
            for &(my, dy) in &sabit_dikey {
                v.push((mx, my, dx, dy));
            }
        }
    }
    for &dy in &ADIMLAR {
        for &my in &FAZLAR {
            for &(mx, dx) in &sabit_yatay {
                v.push((mx, my, dx, dy));
            }
        }
    }
    v
}

fn boyutlar() -> Vec<(usize, usize)> {
    let mut v = Vec::new();
    for w in [2usize, 4, 8, 16, 32, 64, 128] {
        let hler: &[usize] = match w {
            2 | 4 | 8 | 16 => &[1, 2, 3, 4, 5, 6, 8, 12, 16, 24, 32],
            32 => &[1, 3, 4, 6, 8, 24, 32],
            _ => &[2, 6],
        };
        for &h in hler {
            v.push((w, h));
        }
    }
    v
}

fn tara(t: &Tablo, b16: bool) -> Result<usize, String> {
    let params = parametreler();
    let mut n = 0usize;
    let derinlikler: &[(BitDepth, u16)] = if b16 {
        &[(BitDepth::Ten, 1023), (BitDepth::Twelve, 4095)]
    } else {
        &[(BitDepth::Eight, 255)]
    };
    for &(bd, max) in derinlikler {
        let sk = McDsp::scalar_for(bd);
        let bpp = if b16 { 2 } else { 1 };
        for (w, h) in boyutlar() {
            // Büyük bloklarda parametre kümesi seyreltilir (süre).
            let adim = if w * h > 512 {
                7
            } else if w * h > 128 {
                3
            } else {
                1
            };
            for f in 0..10usize {
                let mut rng = Rng(0x0057_5ca1 ^ ((w * 997 + h) as u64) << 12 ^ f as u64);
                for (k, &(mx, my, dx, dy)) in params.iter().enumerate().step_by(adim) {
                    let son_y = ((my + dy * (h as i32 - 1)) >> 10) as usize;
                    let son_x = ((mx + dx * (w as i32 - 1)) >> 10) as usize;
                    // Bilinear de dav1d gibi 8-tap şerit gövdesiyle çalıştığından okuma bölgesi 8-tap ile aynı.
                    let ek = 7;
                    let ss = bpp * (son_x + 8 + [0usize, 5, 31][k % 3]);
                    let nb = if b16 {
                        (son_y + ek) * ss + 2 * (son_x + ek) + 2
                    } else {
                        (son_y + ek) * ss + son_x + ek + 1
                    };
                    let desen = (k + f) % DESEN_SAYISI;
                    let src = if b16 {
                        dolu16(&mut rng, desen, nb, ss, max)
                    } else {
                        dolu8(&mut rng, desen, nb, ss)
                    };
                    let ctx = format!(
                        "{bd:?} f={f} {w}x{h} mx={mx} my={my} dx={dx} dy={dy} ss={ss} desen={desen}"
                    );
                    let ds = bpp * w + [0usize, 3, 32][(k / 3) % 3] * bpp;
                    let dn = (h - 1) * ds + bpp * w + 16;
                    let (mut a, mut b) = (vec![NOBETCI; dn], vec![NOBETCI; dn]);
                    (t.put[f])(&mut a, ds, &src, ss, w, h, mx, my, dx, dy, bd, max);
                    (sk.mc_scaled[f])(&mut b, ds, &src, ss, w, h, mx, my, dx, dy, bd, max);
                    if a != b {
                        let p = a.iter().zip(&b).position(|(x, y)| x != y).unwrap_or(0);
                        return Err(format!(
                            "mc_scaled {ctx}: skaler farkı ya da w ötesine yazma (bayt {p}: {} != {})",
                            a[p], b[p]
                        ));
                    }
                    let (mut a, mut b) = (vec![NOBETCI16; w * h + 8], vec![NOBETCI16; w * h + 8]);
                    (t.prep[f])(&mut a, &src, ss, w, h, mx, my, dx, dy, bd, max);
                    (sk.mct_scaled[f])(&mut b, &src, ss, w, h, mx, my, dx, dy, bd, max);
                    if a != b {
                        let p = a.iter().zip(&b).position(|(x, y)| x != y).unwrap_or(0);
                        return Err(format!(
                            "mct_scaled {ctx}: skaler farkı ya da w·h ötesine yazma (öğe {p}: {} != {})",
                            a[p], b[p]
                        ));
                    }
                    n += 2;
                }
            }
        }
    }
    Ok(n)
}

fn kos(isa: &str, b16: bool, ad: &str) {
    let Some(t) = tablo(isa, b16, ad) else {
        return;
    };
    let devir0 = skaler_devir_sayisi();
    let n = tara(&t, b16).unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(
        skaler_devir_sayisi(),
        devir0,
        "sözleşmedeki çağrılar skalere devretmemeli"
    );
    println!(
        "[X-T] {} {isa} ölçekli put/prep: {n} çağrı skalerle bit-exact",
        if b16 { "10/12 bpc" } else { "8 bpc" }
    );
}

#[test]
fn xt_olcekli_8bpc_ssse3_kenar_degerleri() {
    kos(
        "ssse3",
        false,
        "mc_kapsam_olcekli::xt_olcekli_8bpc_ssse3_kenar_degerleri",
    );
}

#[test]
fn xt_olcekli_8bpc_avx2_kenar_degerleri() {
    kos(
        "avx2",
        false,
        "mc_kapsam_olcekli::xt_olcekli_8bpc_avx2_kenar_degerleri",
    );
}

#[test]
fn xt_olcekli_16bpc_ssse3_kenar_degerleri() {
    kos(
        "ssse3",
        true,
        "mc_kapsam_olcekli::xt_olcekli_16bpc_ssse3_kenar_degerleri",
    );
}

#[test]
fn xt_olcekli_16bpc_avx2_kenar_degerleri() {
    kos(
        "avx2",
        true,
        "mc_kapsam_olcekli::xt_olcekli_16bpc_avx2_kenar_degerleri",
    );
}
