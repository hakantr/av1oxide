//! X-T — `put`/`prep` (8 ve 10/12 bpc) **kapsamlı** tarama: SSSE3, AVX2, AVX512ICL.
//!
//! Eski testlerin boşluğu: 8 bpc'de tam `(mx, my)` uzayı yalnız `w·h ≤ 256`, 16 bpc'de
//! `w·h ≤ 128` bloklarda taranır; geniş-ara bloklarda (`16×16`, `32×8`, `8×32` …) ve
//! sözleşmedeki 3·2^k yüksekliklerde (6, 10, 12, 14, 18, 24 …) konumlar seyrektir. ARM
//! çalışmasında (ARM6 S4j) bu tür bir seyrek örnekleme `::<6>` → `::<7>` musluk
//! mutantını sağ bırakmıştı.
//!
//! Bu dosya:
//! - `w` ∈ {2, 4, 8, 16, 32} × sözleşmedeki **her** çift `h` (2…40, 48, 64) × 10 süzgeç
//!   birleşimi × `mx` 0..16 × `my` 0..16 için `put` ve `prep` çıktısını skalerle **bit
//!   düzeyinde** karşılaştırır (tam piksel kopyası `mx = my = 0` ve yalnız-yatay /
//!   yalnız-dikey kısa yollar dahil);
//! - `w` ∈ {64, 128} için temsilci yüksekliklerde aynı tam konum uzayını tarar;
//! - hedefe **koruyucu bayt** koyar (satır boşlukları ve sonrası): `w` ötesine yazma çıktıyı
//!   skalerden ayırır; kaynak dilimi sözleşmenin en kısa uzunluğundadır (fazla okuma panik);
//! - satır adımını (kaynak ve hedef) konuma göre döndürür, piksel desenini (rastgele, uç
//!   değer, dama) döndürür;
//! - tarayıcının kendisini negatif kontrolle sınar (kasıtlı bozuk çekirdek yakalanmalı).
//!
//! Çekirdekler her ISA düzeyi için doğrudan tablolardan (`put_fn`, `prep_fn`, `put16_fn`,
//! `prep16_fn`) alınır; tespit edilmeyen düzey ön koşul ilkesiyle atlanır.
#![cfg(target_arch = "x86_64")]
#![forbid(unsafe_code)]

#[path = "common/helpers.rs"]
mod common;

use av1oxide::dsp::mc::{Filter2d, McDsp, McPrepFn, McPutFn, skaler_devir_sayisi};
use av1oxide::frame::BitDepth;
use common::mc_kapsam::{
    DESEN_SAYISI, GENISLIKLER, Rng, adim_eki, jetonlar, kaynak8, kaynak16, yukseklikler,
};
use common::on_kosul::{self, Neden};

const NOBETCI: u8 = 0xA5;
const NOBETCI16: i16 = 0x5A5A;
// Skaler devir sayacı süreç geneldir; bu dosyadaki bütün çağrılar sözleşme içindedir ve
// kasıtlı devir yapan test yoktur: sayaç hangi testin penceresinde artarsa artsın bir
// çekirdeğin sözleşmeyi bozduğunu gösterir (kilitsiz, testler paralel koşar).

/// Tek ISA düzeyinin tabloları.
struct Tablo {
    put: [McPutFn; 10],
    prep: [McPrepFn; 10],
}

fn tablo8(isa: &str, test: &str) -> Option<Tablo> {
    #[cfg(target_arch = "x86_64")]
    {
        let j = jetonlar();
        match isa {
            "ssse3" => {
                if let Some(t) = j.ssse3 {
                    use av1oxide::dsp::x86::mc_ssse3::{prep_fn, put_fn};
                    return Some(Tablo {
                        put: Filter2d::ALL.map(|f| put_fn(t, f)),
                        prep: Filter2d::ALL.map(|f| prep_fn(t, f)),
                    });
                }
            }
            "avx2" => {
                if let Some(t) = j.avx2 {
                    use av1oxide::dsp::x86::mc::{prep_fn, put_fn};
                    return Some(Tablo {
                        put: Filter2d::ALL.map(|f| put_fn(t, f)),
                        prep: Filter2d::ALL.map(|f| prep_fn(t, f)),
                    });
                }
            }
            _ => {
                if let Some(t) = j.avx512 {
                    use av1oxide::dsp::x86::mc_avx512::{prep_fn, put_fn};
                    return Some(Tablo {
                        put: Filter2d::ALL.map(|f| put_fn(t, f)),
                        prep: Filter2d::ALL.map(|f| prep_fn(t, f)),
                    });
                }
            }
        }
    }
    on_kosul::eksik(
        test,
        Neden::isa(),
        "[X-T] 8 bpc MC kapsam taraması ISA düzeyi ister",
    );
    None
}

fn tablo16(isa: &str, test: &str) -> Option<Tablo> {
    #[cfg(target_arch = "x86_64")]
    {
        let j = jetonlar();
        match isa {
            "ssse3" => {
                if let Some(t) = j.ssse3 {
                    use av1oxide::dsp::x86::mc16_ssse3::{prep16_fn, put16_fn};
                    return Some(Tablo {
                        put: Filter2d::ALL.map(|f| put16_fn(t, f)),
                        prep: Filter2d::ALL.map(|f| prep16_fn(t, f)),
                    });
                }
            }
            "avx2" => {
                if let Some(t) = j.avx2 {
                    use av1oxide::dsp::x86::mc16::{prep16_fn, put16_fn};
                    return Some(Tablo {
                        put: Filter2d::ALL.map(|f| put16_fn(t, f)),
                        prep: Filter2d::ALL.map(|f| prep16_fn(t, f)),
                    });
                }
            }
            _ => {
                if let Some(t) = j.avx512 {
                    use av1oxide::dsp::x86::mc16_avx512::{prep16_fn, put16_fn};
                    return Some(Tablo {
                        put: Filter2d::ALL.map(|f| put16_fn(t, f)),
                        prep: Filter2d::ALL.map(|f| prep16_fn(t, f)),
                    });
                }
            }
        }
    }
    on_kosul::eksik(
        test,
        Neden::isa(),
        "[X-T] 16 bpc MC kapsam taraması ISA düzeyi ister",
    );
    None
}

/// `(mx, my)` kümesi: dar/orta bloklarda 0..16'nın tamamı; `h ≥ 48`'de kenar ve ara konumlar.
fn konumlar(h: usize) -> Vec<(u8, u8)> {
    if h >= 48 {
        let k = [0u8, 1, 4, 8, 11, 15];
        k.iter()
            .flat_map(|&mx| k.iter().map(move |&my| (mx, my)))
            .collect()
    } else {
        (0..16u8)
            .flat_map(|mx| (0..16u8).map(move |my| (mx, my)))
            .collect()
    }
}

/// 8 bpc taraması; ilk uyuşmazlıkta bağlamı döndürür.
fn tara8(t: &Tablo) -> Result<usize, String> {
    let sk = McDsp::scalar::<8>();
    let mut n = 0usize;
    for &w in &GENISLIKLER {
        for h in yukseklikler(w) {
            let konum = konumlar(h);
            for f in Filter2d::ALL {
                let i = f.index();
                let mut rng = Rng(0x0058_5400 ^ ((w * 1000 + h) as u64) << 8 ^ i as u64);
                for (k, &(mx, my)) in konum.iter().enumerate() {
                    // Kaynak her 16 konumda (her `mx`) yeniden üretilir; desen konumla döner.
                    let desen = (k / 16 + i + usize::from(my)) % DESEN_SAYISI;
                    let ss = w + 7 + adim_eki(k + i, false);
                    let ds = w + adim_eki(k / 3 + i, false).min(33);
                    let src = kaynak8(&mut rng, desen, w, h, ss);
                    let ctx =
                        format!("8bpc {f:?} {w}x{h} mx={mx} my={my} ss={ss} ds={ds} desen={desen}");
                    let dlen = (h - 1) * ds + w + 16;
                    let mut b = vec![NOBETCI; dlen];
                    (sk.mc[i])(&mut b, ds, &src, ss, w, h, mx, my, BitDepth::Eight, 255);
                    let mut d = vec![NOBETCI; dlen];
                    (t.put[i])(&mut d, ds, &src, ss, w, h, mx, my, BitDepth::Eight, 255);
                    if d != b {
                        let p = d.iter().zip(&b).position(|(a, b)| a != b).unwrap_or(0);
                        return Err(format!(
                            "put {ctx}: skaler farkı ya da w ötesine yazma (bayt {p}: {} != {})",
                            d[p], b[p]
                        ));
                    }
                    let mut tb = vec![NOBETCI16; w * h + 16];
                    (sk.mct[i])(&mut tb, &src, ss, w, h, mx, my, BitDepth::Eight, 255);
                    let mut tt = vec![NOBETCI16; w * h + 16];
                    (t.prep[i])(&mut tt, &src, ss, w, h, mx, my, BitDepth::Eight, 255);
                    if tt != tb {
                        let p = tt.iter().zip(&tb).position(|(a, b)| a != b).unwrap_or(0);
                        return Err(format!(
                            "prep {ctx}: skaler farkı ya da w·h ötesine yazma (öğe {p}: {} != {})",
                            tt[p], tb[p]
                        ));
                    }
                    n += 2;
                }
            }
        }
    }
    Ok(n)
}

/// 10/12 bpc taraması.
fn tara16(t: &Tablo) -> Result<usize, String> {
    let mut n = 0usize;
    for (bd, max, sk) in [
        (BitDepth::Ten, 1023u16, McDsp::scalar::<10>()),
        (BitDepth::Twelve, 4095u16, McDsp::scalar::<12>()),
    ] {
        for &w in &GENISLIKLER {
            for h in yukseklikler(w) {
                let konum = konumlar(h);
                for f in Filter2d::ALL {
                    let i = f.index();
                    let mut rng = Rng(0x0058_5416
                        ^ ((w * 1000 + h) as u64) << 8
                        ^ (i as u64)
                        ^ u64::from(max));
                    for (k, &(mx, my)) in konum.iter().enumerate() {
                        let desen = (k / 16 + i + usize::from(my)) % DESEN_SAYISI;
                        let ss = (w + 7) * 2 + adim_eki(k + i, true);
                        let ds = 2 * w + adim_eki(k / 3 + i, true).min(34);
                        let src = kaynak16(&mut rng, desen, w, h, ss, max);
                        let ctx = format!(
                            "{bd:?} {f:?} {w}x{h} mx={mx} my={my} ss={ss} ds={ds} desen={desen}"
                        );
                        let dlen = (h - 1) * ds + 2 * w + 32;
                        let mut b = vec![NOBETCI; dlen];
                        (sk.mc[i])(&mut b, ds, &src, ss, w, h, mx, my, bd, max);
                        let mut d = vec![NOBETCI; dlen];
                        (t.put[i])(&mut d, ds, &src, ss, w, h, mx, my, bd, max);
                        if d != b {
                            let p = d.iter().zip(&b).position(|(a, b)| a != b).unwrap_or(0);
                            return Err(format!(
                                "put {ctx}: skaler farkı ya da 2w ötesine yazma (bayt {p}: {} != {})",
                                d[p], b[p]
                            ));
                        }
                        let mut tb = vec![NOBETCI16; w * h + 16];
                        (sk.mct[i])(&mut tb, &src, ss, w, h, mx, my, bd, max);
                        let mut tt = vec![NOBETCI16; w * h + 16];
                        (t.prep[i])(&mut tt, &src, ss, w, h, mx, my, bd, max);
                        if tt != tb {
                            let p = tt.iter().zip(&tb).position(|(a, b)| a != b).unwrap_or(0);
                            return Err(format!(
                                "prep {ctx}: skaler farkı ya da w·h ötesine yazma (öğe {p}: {} != {})",
                                tt[p], tb[p]
                            ));
                        }
                        n += 2;
                    }
                }
            }
        }
    }
    Ok(n)
}

fn kos8(isa: &str, ad: &str) {
    let Some(t) = tablo8(isa, ad) else {
        return;
    };
    let devir0 = skaler_devir_sayisi();
    let n = tara8(&t).unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(
        skaler_devir_sayisi(),
        devir0,
        "sözleşmedeki çağrılar skalere devretmemeli"
    );
    println!("[X-T] 8 bpc {isa} put/prep: {n} çağrı skalerle bit-exact");
}

fn kos16(isa: &str, ad: &str) {
    let Some(t) = tablo16(isa, ad) else {
        return;
    };
    let devir0 = skaler_devir_sayisi();
    let n = tara16(&t).unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(
        skaler_devir_sayisi(),
        devir0,
        "sözleşmedeki çağrılar skalere devretmemeli"
    );
    println!("[X-T] 10/12 bpc {isa} put/prep: {n} çağrı skalerle bit-exact");
}

#[test]
fn xt_put_prep_8bpc_ssse3_tam_uzay() {
    kos8(
        "ssse3",
        "mc_kapsam_put_prep::xt_put_prep_8bpc_ssse3_tam_uzay",
    );
}

#[test]
fn xt_put_prep_8bpc_avx2_tam_uzay() {
    kos8("avx2", "mc_kapsam_put_prep::xt_put_prep_8bpc_avx2_tam_uzay");
}

#[test]
fn xt_put_prep_8bpc_avx512_tam_uzay() {
    kos8(
        "avx512",
        "mc_kapsam_put_prep::xt_put_prep_8bpc_avx512_tam_uzay",
    );
}

#[test]
fn xt_put_prep_16bpc_ssse3_tam_uzay() {
    kos16(
        "ssse3",
        "mc_kapsam_put_prep::xt_put_prep_16bpc_ssse3_tam_uzay",
    );
}

#[test]
fn xt_put_prep_16bpc_avx2_tam_uzay() {
    kos16(
        "avx2",
        "mc_kapsam_put_prep::xt_put_prep_16bpc_avx2_tam_uzay",
    );
}

#[test]
fn xt_put_prep_16bpc_avx512_tam_uzay() {
    kos16(
        "avx512",
        "mc_kapsam_put_prep::xt_put_prep_16bpc_avx512_tam_uzay",
    );
}

// ---- Negatif kontrol: tarayıcı bozuk çekirdeği yakalamalı ----

#[allow(clippy::too_many_arguments)]
fn bozuk_put_tasan(
    dst: &mut [u8],
    ds: usize,
    src: &[u8],
    ss: usize,
    w: usize,
    h: usize,
    mx: u8,
    my: u8,
    bd: BitDepth,
    max: u16,
) {
    (McDsp::scalar::<8>().mc[0])(dst, ds, src, ss, w, h, mx, my, bd, max);
    // Kasıtlı w ötesine tek bayt yazımı (ilk satır).
    dst[w] = 0;
}

#[allow(clippy::too_many_arguments)]
fn bozuk_put_yuvarlama(
    dst: &mut [u8],
    ds: usize,
    src: &[u8],
    ss: usize,
    w: usize,
    h: usize,
    mx: u8,
    my: u8,
    bd: BitDepth,
    max: u16,
) {
    (McDsp::scalar::<8>().mc[0])(dst, ds, src, ss, w, h, mx, my, bd, max);
    // Yalnız (mx, my) = (13, 7), w = 4, son satırın son pikselinde 1 fark.
    if (mx, my, w) == (13, 7, 4) {
        dst[(h - 1) * ds + w - 1] ^= 1;
    }
}

#[test]
fn xt_tarayici_negatif_kontrol() {
    let sk = McDsp::scalar::<8>();
    let mut put = sk.mc;
    put[0] = bozuk_put_tasan;
    let t = Tablo { put, prep: sk.mct };
    assert!(
        tara8(&t).is_err_and(|e| e.contains("w ötesine")),
        "w ötesine yazan çekirdek yakalanmalı"
    );
    let mut put = sk.mc;
    put[0] = bozuk_put_yuvarlama;
    let t = Tablo { put, prep: sk.mct };
    assert!(
        tara8(&t).is_err_and(|e| e.contains("mx=13 my=7")),
        "tek (mx, my) noktasındaki 1 bitlik fark yakalanmalı"
    );
}
