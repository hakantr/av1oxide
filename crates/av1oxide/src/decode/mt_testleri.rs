//! Çok iş parçacıklı karo birleştirme ve havuz yollarının testleri.
//!
//! * Zehirleme: havuza dönen karo piksel tamponları ve refmvs ızgaraları 0xA5 / 0x55 / 0xFF
//!   desenine doldurulur (sıfırlamasız yeniden kullanım); çıktı özeti desene bağlı olmamalıdır.
//! * Dilim: birleştirme görevlerinin satır dilimi boyutları küçültülür (satır 1, 2, 8, 16...);
//!   çıktı tek görevli (çok büyük dilim) ve tek iş parçacıklı referansla bit düzeyinde aynı olmalıdır.
//!
//! Akışlar `.cache/argon` altındadır; yoksa atlama [`on_kosul::akis`] ile bildirilir. Gerçek 8K dosyalar için
//! `AV1OXIDE_MT_IVF` (`:` ile ayrılmış yollar) kullanılır.

#![forbid(unsafe_code)]

use alloc::vec::Vec;
use core::sync::atomic::Ordering::Relaxed;
use std::path::{Path, PathBuf};

use crate::api::{Config, Decoder, Packet};
use crate::decode::intra::{
    D1_KARE_TEST, D1_ZORLA_TEST, HAVUZ_ISABET, HAVUZ_ZEHIR, PICBUF_KIRLI_ISABET, PICBUF_ZEHIR,
    TEST_DILIM,
};
use crate::frame::{Frame, PlaneType};
use crate::on_kosul;

/// Küresel test kancalarını kullanan testler birbirini beklemeli.
static KILIT: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn kok() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("depo kökü")
        .to_path_buf()
}

pub(crate) fn argon() -> PathBuf {
    kok().join(".cache/argon/extracted/argon_coveragetool_av1_base_and_extended_profiles_v2.1")
}

pub(crate) fn paketler(path: &Path) -> Vec<Vec<u8>> {
    let data = std::fs::read(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    paketler_bayt(&data)
}

fn paketler_bayt(data: &[u8]) -> Vec<Vec<u8>> {
    if data.len() >= 32 && &data[0..4] == b"DKIF" && &data[8..12] == b"AV01" {
        let mut packets = Vec::new();
        let mut pos = 32usize;
        while pos + 12 <= data.len() {
            let size = u32::from_le_bytes([data[pos], data[pos + 1], data[pos + 2], data[pos + 3]])
                as usize;
            pos += 12;
            if size > data.len() - pos {
                break;
            }
            packets.push(data[pos..pos + size].to_vec());
            pos += size;
        }
        return packets;
    }
    // Section 5 (TD ile başlayan OBU dizisi, ör. `profile2_not_annexb_special/streams/test25.obu`).
    if data.len() >= 2 && ((data[0] >> 3) & 0x0f) == 2 && (data[0] & 0x02) != 0 {
        let mut packets = Vec::new();
        let mut pos = 0usize;
        while pos < data.len() {
            let start = pos;
            let mut first = true;
            while pos < data.len() {
                let byte = data[pos];
                let obu_type = (byte >> 3) & 0x0f;
                if !first && obu_type == 2 {
                    break;
                }
                if byte & 0x02 == 0 {
                    pos = data.len();
                    break;
                }
                let has_ext = usize::from(byte & 0x04 != 0);
                let mut hdr_pos = pos + 1 + has_ext;
                let mut len = 0u64;
                let mut i = 0usize;
                while hdr_pos + i < data.len() && i < 8 {
                    let b = data[hdr_pos + i];
                    i += 1;
                    len |= u64::from(b & 0x7f) << (7 * (i - 1));
                    if b & 0x80 == 0 {
                        break;
                    }
                }
                hdr_pos += i;
                pos = (hdr_pos + len as usize).min(data.len());
                first = false;
            }
            if pos > start {
                packets.push(data[start..pos].to_vec());
            } else {
                break;
            }
        }
        if !packets.is_empty() {
            return packets;
        }
    }
    // Annex B okuyucu (Argon `.obu` akışları).
    fn leb(data: &[u8], pos: usize) -> Option<(u64, usize)> {
        let mut value = 0u64;
        let mut i = 0usize;
        loop {
            let b = *data.get(pos + i)?;
            i += 1;
            value |= u64::from(b & 0x7f) << (7 * (i - 1));
            if b & 0x80 == 0 {
                break;
            }
            if i == 8 {
                return None;
            }
        }
        Some((value, i))
    }
    let mut packets = Vec::new();
    let mut pos = 0usize;
    let mut tu = 0u64;
    let mut fu = 0u64;
    while pos < data.len() {
        if tu == 0 {
            let Some((v, c)) = leb(data, pos) else { break };
            pos += c;
            tu = v;
        }
        if fu == 0 {
            let Some((v, c)) = leb(data, pos) else { break };
            if v + c as u64 > tu {
                break;
            }
            pos += c;
            tu -= c as u64;
            fu = v;
        }
        if let Some((len, c)) = leb(data, pos) {
            if len + c as u64 > fu {
                break;
            }
            pos += c;
            let end = pos + len as usize;
            if end > data.len() {
                break;
            }
            packets.push(data[pos..end].to_vec());
            pos = end;
            fu -= len + c as u64;
            tu = tu.saturating_sub(len + c as u64);
        } else {
            break;
        }
    }
    packets
}

/// Karenin görünür düzlem piksellerinin FNV-1a 64 özetini hesaplar.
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

fn coz(packets: &[Vec<u8>], n_threads: usize, mfd: usize) -> Vec<[u64; 3]> {
    // Sonda süreç boyunca açık kalır; açıkken paralel yollar kapanır ve bu testler boşa geçer.
    assert!(!crate::decode::probe::enabled(), "tanılama sondası açık");
    let mut dec = Decoder::new(Config {
        n_threads,
        max_frame_delay: mfd,
        apply_grain: true,
        output_invisible_frames: true,
        ..Config::default()
    })
    .expect("çözücü");
    let mut out = Vec::new();
    for p in packets {
        if dec.send_packet(&Packet::new(p)).is_err() {
            break;
        }
        while let Ok(Some(f)) = dec.receive_frame() {
            out.push(ozet(&f));
        }
    }
    dec.flush();
    while let Ok(Some(f)) = dec.receive_frame() {
        out.push(ozet(&f));
    }
    out
}

/// (en çok karo satırı, bit derinliği, düzen) — akışın ilk birkaç karesinden.
fn bilgi(packets: &[Vec<u8>]) -> (u8, u8, u8) {
    let mut dec = Decoder::new(Config::default()).expect("çözücü");
    dec.set_collect_diagnostics(true);
    let mut rows = 0u8;
    for p in packets.iter().take(4) {
        let _ = dec.send_packet(&Packet::new(p));
        while let Ok(Some(_)) = dec.receive_frame() {}
        for h in dec.drain_frame_headers() {
            rows = rows.max(h.tiling.rows);
        }
    }
    let (hbd, lay) = dec
        .sequence_header()
        .map_or((0, 0), |s| (s.hbd, s.layout.raw()));
    (rows, hbd, lay)
}

fn gercek_8k() -> Vec<PathBuf> {
    std::env::var("AV1OXIDE_MT_IVF")
        .map(|v| {
            v.split(':')
                .filter(|s| !s.is_empty())
                .map(PathBuf::from)
                .collect()
        })
        .unwrap_or_default()
}

/// Ayrıştırmanın ayrı görev olduğu yolu (D1) kareler arası hattın uygun her karesinde açar;
/// düşünce kapanır. Karo piksel tamponu ve satır parçası havuzlarını görev grafiğinde yalnız bu
/// yol kullanır. [`KILIT`] altında kurulur.
struct D1Zorla;

impl D1Zorla {
    fn ac() -> Self {
        D1_ZORLA_TEST.store(true, Relaxed);
        Self
    }
}

impl Drop for D1Zorla {
    fn drop(&mut self) {
        D1_ZORLA_TEST.store(false, Relaxed);
    }
}

fn buyuk_akislar(test: &str) -> Vec<(String, Vec<Vec<u8>>)> {
    let mut v = Vec::new();
    let t25 = argon().join("profile2_not_annexb_special/streams/test25.obu");
    if on_kosul::akis(test, &t25) {
        v.push(("test25".to_string(), paketler(&t25)));
    }
    let t54 = argon().join("profile0_not_annexb_special/streams/test54.obu");
    if on_kosul::akis(test, &t54) {
        let mut p = paketler(&t54);
        p.truncate(4);
        v.push(("test54".to_string(), p));
    }
    // Az karolu ve tmvs'li kareler: D1 zorlanınca karo pikseli ve satır parçası havuzlarını kullanır.
    let t10103 = argon().join("profile0_core/streams/test10103.obu");
    if on_kosul::akis(test, &t10103) {
        let mut p = paketler(&t10103);
        p.truncate(40);
        v.push(("test10103".to_string(), p));
    }
    for p in gercek_8k() {
        let mut pk = paketler(&p);
        let n = std::env::var("AV1OXIDE_MT_KARE")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(24usize);
        pk.truncate(n);
        v.push((p.display().to_string(), pk));
    }
    v
}

#[test]
#[ignore = "akış keşfi: AV1OXIDE_MT_TARA=1 ile çalıştırılır"]
fn akis_tara() {
    let dir = argon();
    for prof in ["profile0_core", "profile1_core", "profile2_core"] {
        let d = dir.join(prof).join("streams");
        let Ok(rd) = std::fs::read_dir(&d) else {
            continue;
        };
        let mut names: Vec<_> = rd.flatten().map(|e| e.path()).collect();
        names.sort();
        for p in names {
            let pk = paketler(&p);
            let (rows, hbd, lay) = bilgi(&pk);
            if rows >= 2 {
                std::eprintln!(
                    "TARA {} rows={rows} hbd={hbd} layout={lay} pk={}",
                    p.display(),
                    pk.len()
                );
            }
        }
    }
}

/// Kirli yeniden kullanılan kare düzlemleri (P65: dolgu sütunları ve kuyruk satırları
/// sıfırlanmaz) tümüyle zehirlenince çıktı değişmemeli: tek iş parçacıklı, karo/satır
/// iş parçacıklı ve kare hatlı çözümde; süper çözünürlük + film grain (test15240), 12 bit
/// (test10625), 8 bit 4:2:0 (test1497), 4:4:4 (test1563), intrabc ve çok karolu akışlar.
#[test]
fn picbuf_zehiri_cikti_degistirmez() {
    let _k = KILIT.lock().unwrap_or_else(|e| e.into_inner());
    let mut akislar: Vec<(String, Vec<Vec<u8>>)> = Vec::new();
    for ad in [
        "profile2_core/streams/test15240.obu",
        "profile2_core/streams/test10625_9039.obu",
        "profile0_core/streams/test1497.obu",
        "profile1_core/streams/test1563.obu",
        "profile1_core/streams/test3616_1699_5771.obu",
        // superres: büyütülen kare de havuzdan
        "profile0_core_special/streams/test3.obu",
        "profile2_core/streams/test15514.obu",
    ] {
        let yol = argon().join(ad);
        if on_kosul::akis(
            "av1oxide::decode::mt_testleri::picbuf_zehiri_cikti_degistirmez",
            &yol,
        ) {
            akislar.push((ad.to_string(), paketler(&yol)));
        }
    }
    let fix = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/streams");
    for ad in ["multitile_intrabc.ivf", "00001105.ivf"] {
        akislar.push((ad.to_string(), paketler(&fix.join(ad))));
    }
    let mut isabet = 0usize;
    for (ad, pk) in &akislar {
        for &(thr, mfd) in &[(1usize, 1usize), (4, 1), (4, 0)] {
            PICBUF_ZEHIR.store(0, Relaxed);
            let temiz = coz(pk, thr, mfd);
            assert!(!temiz.is_empty(), "{ad}: çıktı yok");
            for z in [0xA5u8, 0x55, 0xFF] {
                PICBUF_ZEHIR.store(z, Relaxed);
                let isabet0 = PICBUF_KIRLI_ISABET.load(Relaxed);
                let out = coz(pk, thr, mfd);
                isabet += PICBUF_KIRLI_ISABET.load(Relaxed) - isabet0;
                PICBUF_ZEHIR.store(0, Relaxed);
                assert_eq!(
                    out, temiz,
                    "{ad} t={thr} mfd={mfd} zehir={z:#x}: çıktı değişti"
                );
            }
        }
    }
    // Kısa ya da referanssız akışlarda (ör. `multitile_intrabc`) kirli düzlem olmayabilir.
    assert!(
        isabet > 0,
        "hiçbir akışta kirli kare düzlemi yok (test boşa)"
    );
}

/// Başa sarılan akışta ([`Decoder::reset`]) kare düzlemleri havuzdan karşılanır: zehirli yeniden
/// kullanım çıktıyı değiştirmez, havuzdaki düzlemler geçişten geçişe büyümez (test3 ve test15514
/// superres'li: büyütülen kare havuzdan alınmazsa her geçişte birikir). `en_az`, üçüncü geçişte
/// ayrılan bütün düzlemlerin sayısıdır: hiçbiri taze ayrılmamalı.
#[test]
fn basa_sarilan_akis_duzlemleri_havuzdan_alir() {
    let _k = KILIT.lock().unwrap_or_else(|e| e.into_inner());
    for (ad, en_az) in [
        ("profile1_core/streams/test3616_1699_5771.obu", 66),
        ("profile0_core_special/streams/test3.obu", 12),
        ("profile2_core/streams/test15514.obu", 30),
    ] {
        let yol = argon().join(ad);
        if !yol.exists() {
            continue;
        }
        let pk = paketler(&yol);
        let mut dec = Decoder::new(Config {
            n_threads: 1,
            max_frame_delay: 1,
            ..Config::default()
        })
        .expect("çözücü");
        let mut gecis = |zehir: u8| {
            PICBUF_ZEHIR.store(zehir, Relaxed);
            let once = PICBUF_KIRLI_ISABET.load(Relaxed);
            let mut out = Vec::new();
            for p in &pk {
                dec.send_packet(&Packet::new(p)).expect("paket");
                while let Ok(Some(f)) = dec.receive_frame() {
                    out.push(ozet(&f));
                }
            }
            dec.flush();
            while let Ok(Some(f)) = dec.receive_frame() {
                out.push(ozet(&f));
            }
            dec.reset();
            PICBUF_ZEHIR.store(0, Relaxed);
            let isabet = PICBUF_KIRLI_ISABET.load(Relaxed) - once;
            (out, isabet, dec.havuz_duzlem_bayti())
        };
        let (ilk, _, _) = gecis(0);
        assert!(!ilk.is_empty(), "{ad}: çıktı yok");
        let (ikinci, _, _) = gecis(0xA5);
        let (ucuncu, isabet, bayt) = gecis(0x55);
        assert!(ikinci == ilk && ucuncu == ilk, "{ad}: çıktı değişti");
        assert!(isabet >= en_az, "{ad}: yalnız {isabet} düzlem havuzdan");
        for _ in 0..4 {
            assert_eq!(gecis(0).2, bayt, "{ad}: havuz büyüyor");
        }
    }
}

/// Havuzdan dönen karo piksel tamponları ve karo refmvs ızgaraları zehirlenince çıktı değişmemeli.
#[test]
fn havuz_zehiri_cikti_degistirmez() {
    let _k = KILIT.lock().unwrap_or_else(|e| e.into_inner());
    let akislar = buyuk_akislar("av1oxide::decode::mt_testleri::havuz_zehiri_cikti_degistirmez");
    if akislar.is_empty() {
        return;
    }
    // `msac-trace` (all-features) izleme kipidir: paralel yollar kapalıdır.
    let paralel = !cfg!(feature = "msac-trace");
    let d1_0 = D1_KARE_TEST.load(Relaxed);
    for (ad, pk) in &akislar {
        for &(thr, mfd, d1) in &[
            (8usize, 1usize, false),
            (8, 0, false),
            (16, 0, false),
            (8, 0, true),
            (16, 0, true),
        ] {
            let _d1 = d1.then(D1Zorla::ac);
            HAVUZ_ZEHIR.store(0, Relaxed);
            let ref_out = coz(pk, thr, mfd);
            assert!(!ref_out.is_empty(), "{ad}: çıktı yok");
            for z in [0xA5u8, 0x55, 0xFF] {
                HAVUZ_ZEHIR.store(z, Relaxed);
                let isabet0 = HAVUZ_ISABET[0].load(Relaxed);
                let out = coz(pk, thr, mfd);
                HAVUZ_ZEHIR.store(0, Relaxed);
                assert_eq!(
                    out, ref_out,
                    "{ad} t={thr} mfd={mfd} d1={d1} zehir={z:#x}: çıktı değişti"
                );
                // test10103'te şerit sayısı iş parçacığı sayısı kadardır: hepsi birden alınabilir,
                // yeniden kullanım yalnız büyük akışlarda aranır.
                if paralel && ad != "test10103" {
                    assert!(
                        HAVUZ_ISABET[0].load(Relaxed) > isabet0,
                        "{ad} t={thr} mfd={mfd} d1={d1}: karo piksel havuzu hiç kullanılmadı (test boşa)"
                    );
                }
            }
        }
    }
    assert!(
        !paralel || D1_KARE_TEST.load(Relaxed) > d1_0,
        "hiç D1 karesi çözülmedi (test boşa)"
    );
    if !gercek_8k().is_empty() {
        assert!(
            HAVUZ_ISABET[1].load(Relaxed) > 0,
            "gerçek 8K akışta refmvs ızgara havuzu hiç kullanılmadı"
        );
    }
}

/// Birleştirme dilimleri: küçük/büyük dilim ve tek iş parçacığı aynı çıktıyı verir.
#[test]
fn birlestirme_dilimleri_tek_gorev_referansla_ayni() {
    let _k = KILIT.lock().unwrap_or_else(|e| e.into_inner());
    const TEST: &str =
        "av1oxide::decode::mt_testleri::birlestirme_dilimleri_tek_gorev_referansla_ayni";
    let mut adaylar: Vec<(String, Vec<Vec<u8>>)> = buyuk_akislar(TEST);
    for ad in DILIM_AKISLARI {
        let p = argon().join(ad);
        if on_kosul::akis(TEST, &p) {
            let mut pk = paketler(&p);
            pk.truncate(12);
            adaylar.push((ad.to_string(), pk));
        }
    }
    for (ad, pk) in &adaylar {
        TEST_DILIM[0].store(0, Relaxed);
        TEST_DILIM[1].store(0, Relaxed);
        let ref1 = coz(pk, 1, 1);
        // Tek görev: dilim bütün şeridi kapsar (eski davranış).
        TEST_DILIM[0].store(1 << 20, Relaxed);
        TEST_DILIM[1].store(1 << 20, Relaxed);
        let tek = coz(pk, 4, 1);
        assert_eq!(tek, ref1, "{ad}: tek görevli birleştirme t1'den farklı");
        for &(a, b) in &[
            (1usize, 1usize),
            (2, 3),
            (8, 16),
            (16, 16),
            (17, 5),
            (64, 32),
        ] {
            TEST_DILIM[0].store(a, Relaxed);
            TEST_DILIM[1].store(b, Relaxed);
            for &thr in &[2usize, 8] {
                let out = coz(pk, thr, 1);
                assert_eq!(out, ref1, "{ad} dilim=({a},{b}) t={thr}: çıktı farklı");
            }
        }
    }
    TEST_DILIM[0].store(0, Relaxed);
    TEST_DILIM[1].store(0, Relaxed);
}

/// Keşfedilen çok karo satırlı akışlar (Argon core; farklı boyut/alt örnekleme/bit derinliği).
const DILIM_AKISLARI: &[&str] = &[
    "profile0_core/streams/test10054_5951.obu", // 4:0:0 8 bit
    "profile0_core/streams/test10062.obu",      // 4:2:0 8 bit
    "profile0_core/streams/test1010.obu",       // 4:2:0 10 bit
    "profile0_core/streams/test10241.obu",      // 4:0:0 10 bit
    "profile1_core/streams/test1823_2335_271.obu", // 4:4:4 8 bit
    "profile1_core/streams/test1852.obu",       // 4:4:4 10 bit
    "profile1_core/streams/test1861.obu",       // 4:4:4 10 bit, 8 karo satırı
    "profile2_core/streams/test10341.obu",      // 4:4:4 12 bit
    "profile2_core/streams/test10631.obu",      // 4:0:0 12 bit
    "profile2_core/streams/test10972.obu",      // 4:2:0 12 bit
    "profile2_core/streams/test11115_3608_13210.obu", // 4:2:2 12 bit
    "profile2_core/streams/test11412.obu",      // 4:2:2 8 bit
    "profile2_core/streams/test13964_9357_3973.obu", // 4:2:2 10 bit
    "profile2_core/streams/test16199.obu",      // 4:2:2 10 bit, 52 karo satırı
];

/// Bellek sınırı (`allocation_limit`) varken satır parçası havuzları kapalı kalır; yokken kullanılır.
#[test]
fn satir_parcasi_havuzlari_bellek_sinirinda_kapali() {
    let _k = KILIT.lock().unwrap_or_else(|e| e.into_inner());
    let mut adaylar = buyuk_akislar(
        "av1oxide::decode::mt_testleri::satir_parcasi_havuzlari_bellek_sinirinda_kapali",
    );
    let buyuk_akis_var = !adaylar.is_empty();
    let fix = kok().join("crates/av1oxide/tests/fixtures/streams");
    for ad in [
        "multitile_intrabc.ivf",
        "00001105.ivf",
        "Syntax_AV1_mainb8ss420_432x240_001_vq_aom_ctest_4.2.stripped.ivf",
        "Syntax_AV1_mainb8ss420_432x240_002_vq_aom_ctest_4.2.stripped.ivf",
    ] {
        let p = fix.join(ad);
        assert!(p.exists(), "{}: depo içi akış yok", p.display());
        adaylar.push((ad.to_string(), paketler(&p)));
    }
    let coz_sinirli = |pk: &[Vec<u8>], sinir: Option<usize>| {
        let mut dec = Decoder::new(Config {
            n_threads: 8,
            max_frame_delay: 0,
            allocation_limit: sinir,
            apply_grain: true,
            output_invisible_frames: true,
            ..Config::default()
        })
        .expect("çözücü");
        let mut n = 0usize;
        for p in pk {
            while dec.send_packet(&Packet::new(p)).is_err() {
                while let Ok(Some(_)) = dec.receive_frame() {
                    n += 1;
                }
            }
            while let Ok(Some(_)) = dec.receive_frame() {
                n += 1;
            }
        }
        dec.flush();
        while let Ok(Some(_)) = dec.receive_frame() {
            n += 1;
        }
        n
    };
    let _d1 = D1Zorla::ac();
    let d1_0 = D1_KARE_TEST.load(Relaxed);
    let mut serbest_kullanim = 0usize;
    for (ad, pk) in &adaylar {
        let once = HAVUZ_ISABET[2].load(Relaxed);
        let n_sinirli = coz_sinirli(pk, Some(usize::MAX / 4));
        assert_eq!(
            HAVUZ_ISABET[2].load(Relaxed),
            once,
            "{ad}: bellek sınırı varken satır parçası havuzu doldu"
        );
        let n_serbest = coz_sinirli(pk, None);
        assert_eq!(n_serbest, n_sinirli, "{ad}: kare sayısı farklı");
        serbest_kullanim += HAVUZ_ISABET[2].load(Relaxed) - once;
    }
    // `msac-trace` (all-features) izleme kipidir: paralel yollar kapalıdır.
    // Depo içi akışlar D1'e girmez (tek karolu ya da `allow_intrabc`): önbellek akışı yoksa olumlu
    // denetim yapılamaz; eksikliği `buyuk_akislar` bildirdi.
    if cfg!(feature = "msac-trace") || !buyuk_akis_var {
        return;
    }
    // Olumlu denetim: havuzlar yalnız D1 karelerinde açıktır; hiç D1 karesi çözülmediyse ya da
    // havuz dolmadıysa yukarıdaki denetim boşa geçmiştir.
    assert!(
        D1_KARE_TEST.load(Relaxed) > d1_0,
        "hiç D1 karesi çözülmedi (test boşa)"
    );
    assert!(
        serbest_kullanim > 0,
        "D1 karesi çözüldü ama satır parçası havuzu hiç kullanılmadı (test boşa)"
    );
}
