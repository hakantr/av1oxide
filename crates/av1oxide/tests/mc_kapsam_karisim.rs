//! X-T — OBMC / karışım (`blend`, `blend_v`, `blend_h`; 8 ve 10/12 bpc; SSSE3, AVX2,
//! AVX512ICL) **kapsamlı** tarama.
//!
//! Sözleşmedeki **her** `(w, h)` çifti (2'nin kuvvetleri: `blend` 4…32 kare; `blend_v` `w`
//! 2…32 × `h` 2…128; `blend_h` `w` 2…128 × `h` 2…32) × üç hedef satır adımı × 8 piksel deseni
//! (rastgele ×4, `{0, max}` rastgele, hepsi `max`, dama, seyrek uç) × maske deseni (`blend`:
//! rastgele 0…64, hepsi 0, hepsi 64, dama, rastgele iki seviye) için çıktı skalerle bit düzeyinde
//! aynı olmalı; hedefte koruyucu bayt satır aralarında ve yazılan satırların ötesinde bozulmaz
//! (`blend_h` yalnız ilk `(h·3) >> 2` satıra, `blend_v` her satırın ilk `(w·3) >> 2` sütununa
//! yazar). 16 bpc'de doğrudan (`*_onayli`, AVX512ICL) gövdeler de taranır.
#![cfg(target_arch = "x86_64")]
#![forbid(unsafe_code)]

#[path = "common/helpers.rs"]
mod common;

use av1oxide::dsp::mc::{BlendDirFn, BlendFn, McDsp, skaler_devir_sayisi};
use av1oxide::frame::BitDepth;
use common::mc_kapsam::{DESEN_SAYISI, Rng, jetonlar, piksel};
use common::on_kosul::{self, Neden};

const NOBETCI: u8 = 0xA5;

struct Tablo {
    blend: BlendFn,
    blend_v: BlendDirFn,
    blend_h: BlendDirFn,
}

fn tablo(isa: &str, b16: bool, test: &str) -> Option<Tablo> {
    #[cfg(target_arch = "x86_64")]
    {
        let j = jetonlar();
        macro_rules! t {
            ($m:path, $tok:expr) => {{
                use $m as k;
                Some(Tablo {
                    blend: k::blend_fn($tok),
                    blend_v: k::blend_v_fn($tok),
                    blend_h: k::blend_h_fn($tok),
                })
            }};
        }
        match (isa, b16) {
            ("ssse3", false) => {
                if let Some(t) = j.ssse3 {
                    return t!(av1oxide::dsp::x86::mc_karisim_ssse3, t);
                }
            }
            ("ssse3", true) => {
                if let Some(t) = j.ssse3 {
                    return t!(av1oxide::dsp::x86::mc16_karisim_ssse3, t);
                }
            }
            ("avx2", false) => {
                if let Some(t) = j.avx2 {
                    return t!(av1oxide::dsp::x86::mc_karisim, t);
                }
            }
            ("avx2", true) => {
                if let Some(t) = j.avx2 {
                    return t!(av1oxide::dsp::x86::mc16_karisim, t);
                }
            }
            (_, false) => {
                if let Some(t) = j.avx512 {
                    return t!(av1oxide::dsp::x86::mc_karisim_avx512, t);
                }
            }
            (_, true) => {
                if let Some(t) = j.avx512 {
                    return t!(av1oxide::dsp::x86::mc16_karisim_avx512, t);
                }
            }
        }
    }
    on_kosul::eksik(
        test,
        Neden::isa(),
        "[X-T] karışım kapsam taraması ISA düzeyi ister",
    );
    None
}

/// `n` piksellik dilim (8 bpc: bayt; 16 bpc: `u16` LE), desenle dolu.
fn pikseller(rng: &mut Rng, desen: usize, n: usize, w: usize, b16: bool, max: u16) -> Vec<u8> {
    let mut v = Vec::with_capacity(n * (1 + usize::from(b16)));
    for i in 0..n {
        let p = piksel(rng, desen, max, i / w, i % w);
        if b16 {
            v.extend_from_slice(&p.to_le_bytes());
        } else {
            v.push(p as u8);
        }
    }
    v
}

fn maske(rng: &mut Rng, desen: usize, n: usize) -> Vec<u8> {
    (0..n)
        .map(|i| match desen {
            0 => rng.alt(65) as u8,
            1 => 0,
            2 => 64,
            3 => {
                if i % 2 == 0 {
                    0
                } else {
                    64
                }
            }
            _ => {
                if rng.alt(2) == 0 {
                    0
                } else {
                    64
                }
            }
        })
        .collect()
}

/// Hedef: `h` satır, adım `ds` (bayt), satır aralarında ve sonda koruyucu bayt.
fn hedef(
    rng: &mut Rng,
    desen: usize,
    w: usize,
    h: usize,
    ds: usize,
    b16: bool,
    max: u16,
) -> Vec<u8> {
    let bpp = 1 + usize::from(b16);
    let mut d = vec![NOBETCI; (h - 1) * ds + w * bpp + 32];
    let p = pikseller(rng, desen, w * h, w, b16, max);
    for y in 0..h {
        d[y * ds..y * ds + w * bpp].copy_from_slice(&p[y * w * bpp..(y + 1) * w * bpp]);
    }
    d
}

fn tara(t: &Tablo, b16: bool) -> Result<usize, String> {
    let derinlikler: &[(BitDepth, u16)] = if b16 {
        &[(BitDepth::Ten, 1023), (BitDepth::Twelve, 4095)]
    } else {
        &[(BitDepth::Eight, 255)]
    };
    let bpp = 1 + usize::from(b16);
    let mut n = 0usize;
    for &(bd, max) in derinlikler {
        let sk = McDsp::scalar_for(bd);
        let mut rng = Rng(0x0058_b1e0 ^ u64::from(max));
        // (işlev, w aralığı, h aralığı): 0 blend, 1 blend_v, 2 blend_h.
        let araliklar = [((4, 32), (4, 32)), ((2, 32), (2, 128)), ((2, 128), (2, 32))];
        for (islev, (wa, ha)) in araliklar.into_iter().enumerate() {
            let mut w = wa.0;
            while w <= wa.1 {
                let mut h = ha.0;
                while h <= ha.1 {
                    let sayi = w * h;
                    for (si, ds) in [w * bpp, w * bpp + 10, w * bpp + 64]
                        .into_iter()
                        .enumerate()
                    {
                        for desen in 0..DESEN_SAYISI {
                            let tmp =
                                pikseller(&mut rng, (desen + 3) % DESEN_SAYISI, sayi, w, b16, max);
                            let d0 = hedef(&mut rng, desen, w, h, ds, b16, max);
                            let maskeler: Vec<Vec<u8>> = if islev == 0 {
                                (0..5).map(|md| maske(&mut rng, md, sayi)).collect()
                            } else {
                                vec![Vec::new()]
                            };
                            for m in &maskeler {
                                let (mut a, mut b) = (d0.clone(), d0.clone());
                                match islev {
                                    0 => {
                                        (t.blend)(&mut a, ds, &tmp, w, h, m, bd, max);
                                        (sk.blend)(&mut b, ds, &tmp, w, h, m, bd, max);
                                    }
                                    1 => {
                                        (t.blend_v)(&mut a, ds, &tmp, w, h, bd, max);
                                        (sk.blend_v)(&mut b, ds, &tmp, w, h, bd, max);
                                    }
                                    _ => {
                                        (t.blend_h)(&mut a, ds, &tmp, w, h, bd, max);
                                        (sk.blend_h)(&mut b, ds, &tmp, w, h, bd, max);
                                    }
                                }
                                if a != b {
                                    let p = a.iter().zip(&b).position(|(x, y)| x != y).unwrap_or(0);
                                    return Err(format!(
                                        "{bd:?} işlev {islev} {w}x{h} ds={ds} (adım {si}) desen={desen}: \
                                         skaler farkı ya da taşma (bayt {p}: {} != {})",
                                        a[p], b[p]
                                    ));
                                }
                                n += 1;
                            }
                        }
                    }
                    h *= 2;
                }
                w *= 2;
            }
        }
    }
    Ok(n)
}

/// 16 bpc doğrudan (onaylı) OBMC karışımı, AVX512ICL: sözleşmedeki her şekil.
#[cfg(target_arch = "x86_64")]
fn tara_dogrudan16() -> Result<usize, String> {
    use av1oxide::dsp::x86::mc16_karisim::{blend_h16_onayli, blend_v16_onayli};
    let Some(t) = jetonlar().avx512 else {
        return Ok(0);
    };
    let mut n = 0usize;
    for (bd, max) in [(BitDepth::Ten, 1023u16), (BitDepth::Twelve, 4095)] {
        let sk = McDsp::scalar_for(bd);
        let mut rng = Rng(0x0058_d160 ^ u64::from(max));
        for yatay in [false, true] {
            let (wa, ha) = if yatay {
                ((2, 128), (2, 32))
            } else {
                ((2, 32), (2, 128))
            };
            let mut w = wa.0;
            while w <= wa.1 {
                let mut h = ha.0;
                while h <= ha.1 {
                    for ds in [2 * w, 2 * w + 10, 2 * w + 64] {
                        for desen in 0..DESEN_SAYISI {
                            let tmp = pikseller(
                                &mut rng,
                                (desen + 3) % DESEN_SAYISI,
                                w * h,
                                w,
                                true,
                                max,
                            );
                            let d0 = hedef(&mut rng, desen, w, h, ds, true, max);
                            let (mut a, mut b) = (d0.clone(), d0);
                            if yatay {
                                blend_h16_onayli(t, &mut a, ds, &tmp, w, h);
                                (sk.blend_h)(&mut b, ds, &tmp, w, h, bd, max);
                            } else {
                                blend_v16_onayli(t, &mut a, ds, &tmp, w, h);
                                (sk.blend_v)(&mut b, ds, &tmp, w, h, bd, max);
                            }
                            if a != b {
                                return Err(format!(
                                    "{bd:?} doğrudan yatay={yatay} {w}x{h} ds={ds} desen={desen}: \
                                     skaler farkı ya da taşma"
                                ));
                            }
                            n += 1;
                        }
                    }
                    h *= 2;
                }
                w *= 2;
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
    let mut n = tara(&t, b16).unwrap_or_else(|e| panic!("{e}"));
    #[cfg(target_arch = "x86_64")]
    if b16 && isa == "avx512" {
        n += tara_dogrudan16().unwrap_or_else(|e| panic!("{e}"));
    }
    assert_eq!(
        skaler_devir_sayisi(),
        devir0,
        "sözleşmedeki çağrılar skalere devretmemeli"
    );
    println!(
        "[X-T] {} {isa} karışım: {n} çağrı skalerle bit-exact",
        if b16 { "10/12 bpc" } else { "8 bpc" }
    );
}

#[test]
fn xt_karisim_8bpc_ssse3_tam_uzay() {
    kos(
        "ssse3",
        false,
        "mc_kapsam_karisim::xt_karisim_8bpc_ssse3_tam_uzay",
    );
}

#[test]
fn xt_karisim_8bpc_avx2_tam_uzay() {
    kos(
        "avx2",
        false,
        "mc_kapsam_karisim::xt_karisim_8bpc_avx2_tam_uzay",
    );
}

#[test]
fn xt_karisim_8bpc_avx512_tam_uzay() {
    kos(
        "avx512",
        false,
        "mc_kapsam_karisim::xt_karisim_8bpc_avx512_tam_uzay",
    );
}

#[test]
fn xt_karisim_16bpc_ssse3_tam_uzay() {
    kos(
        "ssse3",
        true,
        "mc_kapsam_karisim::xt_karisim_16bpc_ssse3_tam_uzay",
    );
}

#[test]
fn xt_karisim_16bpc_avx2_tam_uzay() {
    kos(
        "avx2",
        true,
        "mc_kapsam_karisim::xt_karisim_16bpc_avx2_tam_uzay",
    );
}

#[test]
fn xt_karisim_16bpc_avx512_tam_uzay() {
    kos(
        "avx512",
        true,
        "mc_kapsam_karisim::xt_karisim_16bpc_avx512_tam_uzay",
    );
}
