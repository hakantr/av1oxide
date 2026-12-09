//! X-T — `emu_edge` (8 ve 10/12 bpc; SSSE3, AVX2, AVX512ICL) **kapsamlı** tarama.
//!
//! Eski testlerde (`mc_kenar_*`, `mc16_kenar_*`) her `bw` için tek bir `bh` seçilir ve beş
//! sabit konum örneklenir. Burada her `(bw, bh)` çifti için sol/sağ uzantının **her** değeri
//! (`x` ∈ [−bw−2, iw+2]; uzantı 0…bw−1, merkez genişliği 1…bw) üç ek yüksekliğe karşı, üst/alt
//! uzantının **her** değeri (`y` tüm aralık) temsilci `x`'lere karşı taranır (köşeler dahil).
//! Hedefe koruyucu bayt konur; kaynak dilimi kırpılmış okuma penceresinin son baytında biter.
//! Kenar yolunun kolları (merkez genişlik sınıfı 1/4/8/16/32, yatay uzantı yokken düz kopya,
//! yalnız üst/alt dikey kopya) her uzantı büyüklüğünde çalışır.
#![cfg(target_arch = "x86_64")]
#![forbid(unsafe_code)]

#[path = "common/helpers.rs"]
mod common;

use av1oxide::dsp::mc::{EmuEdgeFn, McDsp, skaler_devir_sayisi};
use av1oxide::frame::BitDepth;
use common::mc_kapsam::{Rng, dolu8, dolu16, jetonlar};
use common::on_kosul::{self, Neden};

const NOBETCI: u8 = 0xA5;

fn fonksiyon(isa: &str, b16: bool, test: &str) -> Option<EmuEdgeFn> {
    #[cfg(target_arch = "x86_64")]
    {
        let j = jetonlar();
        match isa {
            "ssse3" => {
                if let Some(t) = j.ssse3 {
                    return Some(if b16 {
                        av1oxide::dsp::x86::mc16_kenar_ssse3::emu_edge_fn(t)
                    } else {
                        av1oxide::dsp::x86::mc_kenar_ssse3::emu_edge_fn(t)
                    });
                }
            }
            "avx2" => {
                if let Some(t) = j.avx2 {
                    return Some(if b16 {
                        av1oxide::dsp::x86::mc16_kenar::emu_edge_fn(t)
                    } else {
                        av1oxide::dsp::x86::mc_kenar::emu_edge_fn(t)
                    });
                }
            }
            _ => {
                if let Some(t) = j.avx512 {
                    return Some(if b16 {
                        av1oxide::dsp::x86::mc16_kenar::emu_edge_icl_fn(t)
                    } else {
                        av1oxide::dsp::x86::mc_kenar::emu_edge_icl_fn(t)
                    });
                }
            }
        }
    }
    on_kosul::eksik(
        test,
        Neden::isa(),
        "[X-T] emu_edge kapsam taraması ISA düzeyi ister",
    );
    None
}

/// Kırpılmış okuma penceresinin son baytından sonraki ofset (`ss` bayt, `bpp` bayt/piksel);
/// sözleşme dışı (merkez boş) ise `None`.
#[allow(clippy::too_many_arguments)]
fn pencere_sonu(
    bw: usize,
    bh: usize,
    iw: usize,
    ih: usize,
    x: i32,
    y: i32,
    ss: usize,
    bpp: usize,
) -> Option<usize> {
    let [bw, bh, iw, ih] = [bw, bh, iw, ih].map(|v| v as i64);
    let (x, y) = (i64::from(x), i64::from(y));
    let sol = (-x).clamp(0, bw - 1);
    let sag = (x + bw - iw).clamp(0, bw - 1);
    let ust = (-y).clamp(0, bh - 1);
    let alt = (y + bh - ih).clamp(0, bh - 1);
    if bw - sol - sag < 1 || bh - ust - alt < 1 {
        return None;
    }
    let (cx, cy) = (x.clamp(0, iw - 1), y.clamp(0, ih - 1));
    Some(((cy + bh - ust - alt - 1) * ss as i64 + bpp as i64 * (cx + bw - sol - sag)) as usize)
}

const BW: [usize; 25] = [
    1, 2, 3, 4, 5, 7, 8, 9, 12, 15, 16, 17, 24, 31, 32, 33, 48, 63, 64, 65, 71, 96, 127, 128, 135,
];
const BH: [usize; 11] = [1, 2, 3, 4, 7, 8, 16, 17, 33, 64, 135];
const RESIMLER: [(usize, usize); 4] = [(160, 160), (40, 160), (160, 40), (24, 24)];

fn y_temsilcileri(b: i32, i: i32) -> [i32; 10] {
    [
        -b - 2,
        1 - b,
        -(b / 2),
        -1,
        0,
        (i - b).max(0) / 2,
        i - b,
        i - b + 1,
        i - 1,
        i + 2,
    ]
}

fn tara(f: EmuEdgeFn, b16: bool) -> Result<usize, String> {
    let mut n = 0usize;
    let derinlikler: &[(BitDepth, u16)] = if b16 {
        &[(BitDepth::Ten, 1023), (BitDepth::Twelve, 4095)]
    } else {
        &[(BitDepth::Eight, 255)]
    };
    let bpp = if b16 { 2 } else { 1 };
    for &(bd, max) in derinlikler {
        let sk = McDsp::scalar_for(bd);
        let mut rng = Rng(0x0058_ed9e ^ u64::from(max));
        for (bi, &bw) in BW.iter().enumerate() {
            for (hi, &bh) in BH.iter().enumerate() {
                let (iw, ih) = RESIMLER[(bi + hi) % RESIMLER.len()];
                let ss = bpp * (iw + 3 + (bi + hi) % 5);
                let nb = ss * ih;
                let goruntu = if b16 {
                    dolu16(&mut rng, 0, nb, ss, max)
                } else {
                    dolu8(&mut rng, 0, nb, ss)
                };
                // Yatay: her x, üç y; dikey: her y, üç x.
                let xs: Vec<i32> = (-(bw as i32) - 2..=iw as i32 + 2).collect();
                let ys: Vec<i32> = (-(bh as i32) - 2..=ih as i32 + 2).collect();
                let mut cift: Vec<(i32, i32)> = Vec::new();
                let yt = y_temsilcileri(bh as i32, ih as i32);
                let xt = y_temsilcileri(bw as i32, iw as i32);
                for (k, &x) in xs.iter().enumerate() {
                    for j in 0..3 {
                        cift.push((x, yt[(k * 3 + j) % yt.len()]));
                    }
                }
                for (k, &y) in ys.iter().enumerate() {
                    for j in 0..3 {
                        cift.push((xt[(k * 3 + j + 1) % xt.len()], y));
                    }
                }
                for (k, &(x, y)) in cift.iter().enumerate() {
                    let Some(son) = pencere_sonu(bw, bh, iw, ih, x, y, ss, bpp) else {
                        continue;
                    };
                    let src = &goruntu[..son];
                    let ds = bpp * bw + [0usize, 9, 40][k % 3] * bpp;
                    let dn = (bh - 1) * ds + bpp * bw + 32;
                    let (mut a, mut b) = (vec![NOBETCI; dn], vec![NOBETCI; dn]);
                    f(bw, bh, iw, ih, x, y, &mut a, ds, src, ss, bd, max);
                    (sk.emu_edge)(bw, bh, iw, ih, x, y, &mut b, ds, src, ss, bd, max);
                    if a != b {
                        let p = a.iter().zip(&b).position(|(u, v)| u != v).unwrap_or(0);
                        return Err(format!(
                            "emu_edge {bd:?} {bw}x{bh} görüntü {iw}x{ih} konum ({x},{y}) ds={ds}: \
                             skaler farkı ya da bw ötesine yazma (bayt {p}: {} != {})",
                            a[p], b[p]
                        ));
                    }
                    n += 1;
                }
            }
        }
    }
    Ok(n)
}

fn kos(isa: &str, b16: bool, ad: &str) {
    let Some(f) = fonksiyon(isa, b16, ad) else {
        return;
    };
    let devir0 = skaler_devir_sayisi();
    let n = tara(f, b16).unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(
        skaler_devir_sayisi(),
        devir0,
        "sözleşmedeki çağrılar skalere devretmemeli"
    );
    println!(
        "[X-T] {} {isa} emu_edge: {n} çağrı skalerle bit-exact",
        if b16 { "10/12 bpc" } else { "8 bpc" }
    );
}

#[test]
fn xt_emu_edge_8bpc_ssse3_tam_uzay() {
    kos(
        "ssse3",
        false,
        "mc_kapsam_kenar::xt_emu_edge_8bpc_ssse3_tam_uzay",
    );
}

#[test]
fn xt_emu_edge_8bpc_avx2_tam_uzay() {
    kos(
        "avx2",
        false,
        "mc_kapsam_kenar::xt_emu_edge_8bpc_avx2_tam_uzay",
    );
}

#[test]
fn xt_emu_edge_8bpc_avx512_tam_uzay() {
    kos(
        "avx512",
        false,
        "mc_kapsam_kenar::xt_emu_edge_8bpc_avx512_tam_uzay",
    );
}

#[test]
fn xt_emu_edge_16bpc_ssse3_tam_uzay() {
    kos(
        "ssse3",
        true,
        "mc_kapsam_kenar::xt_emu_edge_16bpc_ssse3_tam_uzay",
    );
}

#[test]
fn xt_emu_edge_16bpc_avx2_tam_uzay() {
    kos(
        "avx2",
        true,
        "mc_kapsam_kenar::xt_emu_edge_16bpc_avx2_tam_uzay",
    );
}

#[test]
fn xt_emu_edge_16bpc_avx512_tam_uzay() {
    kos(
        "avx512",
        true,
        "mc_kapsam_kenar::xt_emu_edge_16bpc_avx512_tam_uzay",
    );
}
