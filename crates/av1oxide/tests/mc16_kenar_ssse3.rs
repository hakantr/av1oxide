//! P35 (F4-MC d) — 16 bpc (10/12 bit) SSSE3 `emu_edge` gövdesi.
//!
//! - **Eşitlik:** 10 ve 12 bitte `bw`, `bh` 1…135 (2'nin kuvvetleri ve
//!   `w + 7` biçimli tek değerler) × konum (içeride, kısmi ve tamamen
//!   sol/sağ/üst/alt taşma, köşeler) × görüntü boyu (`bw`'den büyük ve küçük)
//!   × satır adımı (bayt) için SSSE3 çıktısı skaler gövdeyle bit-exact.
//! - **Sentinel:** kaynak dilimi kırpılmış okuma penceresinin son baytında
//!   biter (pencere dışı okuma panik olurdu); hedefte satır aralarına ve sona
//!   nöbetçi konur (`2·bw` ötesine yazma 0).
//! - **Devir sayacı:** sözleşmedeki çağrılarda skaler devir 0; sözleşme dışı
//!   girdi (hedef satır adımı `< 2·bw`) skalere devreder ve sayılır.
//!
//! SSSE3 yoksa testler ön koşul ilkesiyle atlanır.

#![forbid(unsafe_code)]

#[path = "common/helpers.rs"]
mod common;

use av1oxide::dsp::mc::{EmuEdgeFn, McDsp, skaler_devir_sayisi};
use av1oxide::frame::BitDepth;
use common::on_kosul::{self, Neden};

const NOBETCI: u8 = 0xA5;

static SAYAC: std::sync::Mutex<()> = std::sync::Mutex::new(());

struct Rng(u64);

impl Rng {
    fn u64(&mut self) -> u64 {
        let mut s = self.0;
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        self.0 = s;
        s.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
}

fn ssse3_yuvasi(test: &str) -> Option<EmuEdgeFn> {
    #[cfg(target_arch = "x86_64")]
    if let Some(t) =
        av1oxide::dsp::DspDispatch::select(av1oxide::cpu::CpuFlags::detect()).ssse3_token()
    {
        return Some(av1oxide::dsp::x86::mc16_kenar_ssse3::emu_edge_fn(t));
    }
    on_kosul::eksik(
        test,
        Neden::isa(),
        "[P35] 16 bpc SSSE3 emu_edge gövdesi SSSE3 ister",
    );
    None
}

/// Konum: 0 içeride, 1 kısmi sol/üst, 2 tamamen sol/üst, 3 kısmi sağ/alt,
/// 4 tamamen sağ/alt.
fn konum(k: usize, b: usize, i: usize) -> i32 {
    let (b, i) = (b as i32, i as i32);
    match k {
        0 => (i - b).max(0) / 2,
        1 => -(b / 2),
        2 => -b - 3,
        3 => i - b / 2,
        _ => i + 3,
    }
}

/// Kırpılmış okuma penceresinin son baytından sonraki ofset (`ss` bayt).
fn pencere_sonu(bw: usize, bh: usize, iw: usize, ih: usize, x: i32, y: i32, ss: usize) -> usize {
    let [bw, bh, iw, ih] = [bw, bh, iw, ih].map(|v| v as i64);
    let (x, y) = (i64::from(x), i64::from(y));
    let sol = (-x).clamp(0, bw - 1);
    let sag = (x + bw - iw).clamp(0, bw - 1);
    let ust = (-y).clamp(0, bh - 1);
    let alt = (y + bh - ih).clamp(0, bh - 1);
    let (cx, cy) = (x.clamp(0, iw - 1), y.clamp(0, ih - 1));
    ((cy + bh - ust - alt - 1) * ss as i64 + 2 * (cx + bw - sol - sag)) as usize
}

#[test]
fn p35_emu_edge16_ssse3_skalerle_bit_exact_ve_sentinel() {
    let Some(f) =
        ssse3_yuvasi("mc16_kenar_ssse3::p35_emu_edge16_ssse3_skalerle_bit_exact_ve_sentinel")
    else {
        return;
    };
    let _kilit = SAYAC
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let devir0 = skaler_devir_sayisi();
    let mut rng = Rng(0x00e3_ed9e_0005_ee34);
    let boylar = [1usize, 2, 4, 7, 8, 11, 15, 16, 23, 32, 39, 64, 71, 128, 135];
    let mut cagri = 0usize;
    for (bd, max) in [(BitDepth::Ten, 1023u16), (BitDepth::Twelve, 4095)] {
        let sk = McDsp::scalar_for(bd);
        for (bi, &bw) in boylar.iter().enumerate() {
            let bh = boylar[(bi + 5) % boylar.len()];
            for &(iw, ih) in &[(160usize, 160usize), (40, 160), (160, 40), (24, 24)] {
                let ss = 2 * (iw + 3 + bi % 5);
                let goruntu: Vec<u8> = (0..ss / 2 * ih)
                    .flat_map(|_| ((rng.u64() >> 40) as u16 % (max + 1)).to_ne_bytes())
                    .collect();
                for xk in 0..5 {
                    for yk in 0..5 {
                        let (x, y) = (konum(xk, bw, iw), konum(yk, bh, ih));
                        // Kaynak dilimi pencerenin son baytında biter.
                        let src = &goruntu[..pencere_sonu(bw, bh, iw, ih, x, y, ss)];
                        for &ds in &[2 * bw, 2 * bw + 18] {
                            let n = (bh - 1) * ds + 2 * bw + 32;
                            let (mut a, mut b) = (vec![NOBETCI; n], vec![NOBETCI; n]);
                            f(bw, bh, iw, ih, x, y, &mut a, ds, src, ss, bd, max);
                            (sk.emu_edge)(bw, bh, iw, ih, x, y, &mut b, ds, src, ss, bd, max);
                            let ctx = format!(
                                "{bd:?} emu_edge {bw}x{bh} görüntü {iw}x{ih} konum ({x},{y}) ds={ds}"
                            );
                            assert_eq!(a, b, "{ctx}");
                            for r in 0..bh {
                                let son = if r + 1 < bh { (r + 1) * ds } else { n };
                                assert!(
                                    a[r * ds + 2 * bw..son].iter().all(|&v| v == NOBETCI),
                                    "nöbetçi {ctx}"
                                );
                            }
                            cagri += 1;
                        }
                    }
                }
            }
        }
    }
    assert_eq!(
        skaler_devir_sayisi(),
        devir0,
        "sözleşmedeki çağrılar skalere devretmemeli"
    );
    println!("[P35] 16 bpc SSSE3 emu_edge: {cagri} çağrı skalerle bit-exact (10/12 bit)");
}

#[test]
fn p35_emu_edge16_ssse3_sozlesme_disi_skalere_devreder() {
    let Some(f) =
        ssse3_yuvasi("mc16_kenar_ssse3::p35_emu_edge16_ssse3_sozlesme_disi_skalere_devreder")
    else {
        return;
    };
    let _kilit = SAYAC
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let (bd, max) = (BitDepth::Ten, 1023u16);
    let sk = McDsp::scalar_for(bd);
    let (bw, bh, iw, ih) = (8usize, 8usize, 32usize, 32usize);
    let goruntu: Vec<u8> = (0..32 * 32)
        .flat_map(|i| ((i * 7) as u16 % (max + 1)).to_ne_bytes())
        .collect();
    let d0 = skaler_devir_sayisi();
    // Hedef satır adımı `2·bw`'den küçük: sözleşme dışı (skaler gövde aynı
    // sonucu kendi düzeniyle üretir; satırlar örtüşür, karşılaştırma bayt bayt).
    let ds = 8usize;
    let n = (bh - 1) * ds + 2 * bw;
    let (mut a, mut b) = (vec![0u8; n], vec![0u8; n]);
    f(bw, bh, iw, ih, 3, 3, &mut a, ds, &goruntu, 64, bd, max);
    (sk.emu_edge)(bw, bh, iw, ih, 3, 3, &mut b, ds, &goruntu, 64, bd, max);
    assert_eq!(a, b);
    assert_eq!(
        skaler_devir_sayisi(),
        d0 + 1,
        "sözleşme dışı çağrı sayılmalı"
    );
    // Hedef dilimi son satırın sonuna bir bayt eksik: sözleşme dışı, skalere devreder; skaler
    // gövde hiçbir şey yazmadan döner (vektör gövdeye girilseydi yazıp paniklerdi).
    let ds = 2 * bw;
    let mut a = vec![0x5Au8; (bh - 1) * ds + 2 * bw - 1];
    let d1 = skaler_devir_sayisi();
    f(bw, bh, iw, ih, 3, 3, &mut a, ds, &goruntu, 64, bd, max);
    assert!(a.iter().all(|&v| v == 0x5A), "kısa hedefe yazılmamalı");
    assert_eq!(
        skaler_devir_sayisi(),
        d1 + 1,
        "kısa hedef skalere devretmeli"
    );
    // Bit derinliği ile `bdmax` tutarsız (10 bit, 4095): sözleşme dışı, skalere devreder;
    // skaler gövde hiçbir şey yazmadan döner.
    let mut a = vec![0x5Au8; (bh - 1) * ds + 2 * bw];
    let d2 = skaler_devir_sayisi();
    f(bw, bh, iw, ih, 3, 3, &mut a, ds, &goruntu, 64, bd, 4095);
    assert!(
        a.iter().all(|&v| v == 0x5A),
        "tutarsız bit derinliğinde yazılmamalı"
    );
    assert_eq!(
        skaler_devir_sayisi(),
        d2 + 1,
        "tutarsız bit derinliği skalere devretmeli"
    );
}

/// Satır kurucu yolu (`2 ≤ bw ≤ 16`, satır `2·bw` bayt): kaynak dilimi kırpılmış pencerenin son
/// baytından tam 14 bayt sonra biter (yolun okuyabildiği en uzak yer; bir bayt eksik okuma
/// payı panik olurdu) ya da 13 bayt sonra (kurucu kullanılamaz, parça yolu). Diğer genişlikler
/// parça yolunu sınar. Sabit sınıf konumlarına ek olarak rastgele konumlar.
#[test]
fn emu_edge16_ssse3_satir_kurucu_skalerle_bit_exact() {
    let Some(f) =
        ssse3_yuvasi("mc16_kenar_ssse3::emu_edge16_ssse3_satir_kurucu_skalerle_bit_exact")
    else {
        return;
    };
    let _kilit = SAYAC
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let devir0 = skaler_devir_sayisi();
    let mut rng = Rng(0x5a71_4b0c_0e3d_8e16);
    let genislikler = [
        1usize, 2, 3, 4, 5, 7, 8, 9, 12, 15, 16, 17, 23, 24, 31, 32, 33, 39, 47, 64, 71, 100, 128,
        135, 160, 191, 192, 193,
    ];
    let yukseklikler = [1usize, 2, 4, 7, 8, 15, 16, 23, 39, 71];
    let mut cagri = 0usize;
    for (bd, max) in [(BitDepth::Ten, 1023u16), (BitDepth::Twelve, 4095)] {
        let sk = McDsp::scalar_for(bd);
        for (bi, &bw) in genislikler.iter().enumerate() {
            let bh = yukseklikler[bi % yukseklikler.len()];
            for &(iw, ih) in &[(200usize, 160usize), (40, 160), (200, 40), (24, 24), (3, 3)] {
                let ss = 2 * (iw + 1 + bi % 7);
                let goruntu: Vec<u8> = (0..ss / 2 * ih + 8)
                    .flat_map(|_| ((rng.u64() >> 40) as u16 % (max + 1)).to_ne_bytes())
                    .collect();
                let mut konumlar: Vec<(i32, i32)> = (0..25)
                    .map(|k| (konum(k % 5, bw, iw), konum(k / 5, bh, ih)))
                    .collect();
                for _ in 0..8 {
                    let (xa, ya) = (iw + 2 * bw + 6, ih + 2 * bh + 6);
                    konumlar.push((
                        (rng.u64() % xa as u64) as i32 - bw as i32 - 3,
                        (rng.u64() % ya as u64) as i32 - bh as i32 - 3,
                    ));
                }
                for ((x, y), pay) in konumlar.into_iter().flat_map(|k| [(k, 13), (k, 14)]) {
                    let src = &goruntu[..pencere_sonu(bw, bh, iw, ih, x, y, ss) + pay];
                    for &ds in &[2 * bw, 2 * bw + 18] {
                        let n = (bh - 1) * ds + 2 * bw + 32;
                        let (mut a, mut b) = (vec![NOBETCI; n], vec![NOBETCI; n]);
                        f(bw, bh, iw, ih, x, y, &mut a, ds, src, ss, bd, max);
                        (sk.emu_edge)(bw, bh, iw, ih, x, y, &mut b, ds, src, ss, bd, max);
                        let ctx = format!(
                            "{bd:?} emu_edge {bw}x{bh} görüntü {iw}x{ih} konum ({x},{y}) ds={ds} pay={pay}"
                        );
                        assert_eq!(a, b, "{ctx}");
                        for r in 0..bh {
                            let son = if r + 1 < bh { (r + 1) * ds } else { n };
                            assert!(
                                a[r * ds + 2 * bw..son].iter().all(|&v| v == NOBETCI),
                                "nöbetçi {ctx}"
                            );
                        }
                        cagri += 1;
                    }
                }
            }
        }
    }
    assert_eq!(
        skaler_devir_sayisi(),
        devir0,
        "sözleşmedeki çağrılar skalere devretmemeli"
    );
    println!("16 bpc SSSE3 emu_edge satır kurucu: {cagri} çağrı skalerle bit-exact (10/12 bit)");
}
