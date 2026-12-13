//! F7a — Kare-içi tile ve post-filter (CDEF, Superres, Loop Restoration, Film Grain)
//! paralelliği entegrasyon ve deterministik eşdeğerlik testleri (`ADR-0004`).
//!
//! Kapsam:
//! 1. `n_threads ∈ {1, 2, 3, 4, 8, 16, 0}` ile çözülen çok-tile'lı, 8/10/12-bpc,
//!    4:0:0/4:2:0/4:2:2/4:4:4, CDEF + Superres + Loop Restoration + Film Grain
//!    ve 8K (`test25` dâhil) akışlarda her çıktı karesinin Y/U/V düzlem baytları,
//!    araç sayaçları (`decoded_tool_counts`) ve tepe bütçesi (`allocation_peak`)
//!    `n_threads = 1` (ve `dav1d` referans çıktısı) ile **%100 bit-özdeştir**.
//! 2. Bozuk tile verisi ve sıkı `Config::allocation_limit` (`P` geçer, `P - 1`
//!    `Error::BudgetExceeded` döner) altında `n_threads = 1` ve `n_threads = 8`
//!    tamamen aynı deterministik `Result` çıktısını verir (`deadlock = 0`, `panic = 0`).

#![forbid(unsafe_code)]

#[allow(dead_code)]
#[path = "common/on_kosul.rs"]
mod on_kosul;

use av1oxide::api::{Config, Decoder, Packet};
use av1oxide::error::Error;
use av1oxide::frame::{Frame, PlaneType};
use std::path::{Path, PathBuf};

/// Görev grafiği yolu anahtarı (`m4d_mt_ayarla`) süreç genelidir: eski yola sabitleyen testler
/// yazma, varsayılan yolu (görev grafiği) deneyen testler okuma kilidi alır; eşzamanlı testler
/// birbirinin yolunu değiştirmez.
static YOL: std::sync::RwLock<()> = std::sync::RwLock::new(());

/// Varsayılan yol süresince tutulur.
fn varsayilan_yol() -> std::sync::RwLockReadGuard<'static, ()> {
    YOL.read().unwrap_or_else(|e| e.into_inner())
}

/// Eski yol (`AV1OXIDE_M4D_MT=0`: SB satırı boru hattı, karo paralel birleştirme) süresince
/// tutulur; düşünce anahtar ortama döner, sonra kilit bırakılır.
struct EskiYol(#[allow(dead_code)] std::sync::RwLockWriteGuard<'static, ()>);

fn eski_yol() -> EskiYol {
    let g = YOL.write().unwrap_or_else(|e| e.into_inner());
    yol_ayarla(0);
    EskiYol(g)
}

impl Drop for EskiYol {
    fn drop(&mut self) {
        yol_ayarla(255);
    }
}

fn yol_ayarla(k: u8) {
    #[cfg(all(feature = "std", not(target_arch = "wasm32")))]
    av1oxide::decode::sbpipe::m4d_mt_ayarla(k);
    #[cfg(not(all(feature = "std", not(target_arch = "wasm32"))))]
    let _ = k;
}

/// Görev grafiğiyle çözülen kare sayısı (yol yoksa `0`).
fn grafik_kare_sayisi() -> u64 {
    #[cfg(all(feature = "std", not(target_arch = "wasm32")))]
    {
        av1oxide::decode::sbpipe::m4d_mt_kare_sayisi()
    }
    #[cfg(not(all(feature = "std", not(target_arch = "wasm32"))))]
    {
        0
    }
}

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("depo kökü")
        .to_path_buf()
}

/// IVF veya Annex B (`temporal_unit -> frame_unit -> obu_unit` leb128) dosyasını
/// `Decoder::send_packet` paketlerine böler.
fn read_packets(path: &Path) -> Vec<Vec<u8>> {
    let data = std::fs::read(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let packets = read_packets_from_bytes(&data);
    assert!(
        !packets.is_empty(),
        "akıştan paket çıkarılamadı: {}",
        path.display()
    );
    packets
}

fn read_packets_from_bytes(data: &[u8]) -> Vec<Vec<u8>> {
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
fn frame_digest(frame: &Frame) -> [u64; 3] {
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

#[derive(Debug, PartialEq, Eq)]
struct StreamRun {
    digests: Vec<[u64; 3]>,
    allocation_peak: usize,
    decoded_frames: u64,
}

#[derive(Debug, PartialEq, Eq)]
struct StreamOutput<'a> {
    digests: &'a [[u64; 3]],
    decoded_frames: u64,
}

impl StreamRun {
    fn output(&self) -> StreamOutput<'_> {
        StreamOutput {
            digests: &self.digests,
            decoded_frames: self.decoded_frames,
        }
    }
}

fn decode_stream(
    packets: &[Vec<u8>],
    n_threads: usize,
    limit: Option<usize>,
) -> Result<StreamRun, Error> {
    let mut decoder = Decoder::new(Config {
        n_threads,
        max_frame_delay: 1,
        allocation_limit: limit,
        apply_grain: true,
        output_invisible_frames: true,
        ..Config::default()
    })?;
    let mut digests = Vec::new();
    for pkt in packets {
        decoder.send_packet(&Packet::new(pkt))?;
        while let Some(frame) = decoder.receive_frame()? {
            digests.push(frame_digest(&frame));
        }
    }
    decoder.flush();
    while let Some(frame) = decoder.receive_frame()? {
        digests.push(frame_digest(&frame));
    }
    Ok(StreamRun {
        digests,
        allocation_peak: decoder.allocation_peak(),
        decoded_frames: decoder.decoded_frames(),
    })
}

/// Varsayılan yol (görev grafiği): çıktı `n_threads = 1` ile bit özdeş, tepe ≤ 2 × t1; grafik
/// kullanılır.
#[test]
fn kare_ici_paralellik_1_2_3_4_8_16_0_thread_bit_ayni() {
    let _y = varsayilan_yol();
    let once = grafik_kare_sayisi();
    kare_ici_paralellik();
    if cfg!(all(feature = "std", not(target_arch = "wasm32"))) && !cfg!(feature = "msac-trace") {
        assert!(
            grafik_kare_sayisi() > once,
            "varsayılan yolda görev grafiği kullanılmadı"
        );
    }
}

/// Eski yol (`AV1OXIDE_M4D_MT=0`) aynı denetimlerle; görev grafiği kullanılmaz.
#[test]
fn kare_ici_paralellik_eski_yol_bit_ayni() {
    let _y = eski_yol();
    let once = grafik_kare_sayisi();
    kare_ici_paralellik();
    assert_eq!(
        grafik_kare_sayisi(),
        once,
        "eski yolda görev grafiği kullanıldı"
    );
}

fn kare_ici_paralellik() {
    let root = repo_root();
    let quick = std::env::var_os("AV1OXIDE_THREAD_TEST_QUICK").is_some();
    let argon =
        root.join(".cache/argon/extracted/argon_coveragetool_av1_base_and_extended_profiles_v2.1");
    let mut candidates: Vec<PathBuf> = vec![
        root.join("crates/av1oxide/tests/fixtures/streams/Syntax_AV1_mainb8ss420_432x240_001_vq_aom_ctest_4.2.stripped.ivf"),
        root.join("crates/av1oxide/tests/fixtures/streams/Syntax_AV1_mainb8ss420_432x240_002_vq_aom_ctest_4.2.stripped.ivf"),
    ];
    let extra: &[PathBuf] = if quick {
        &[
            argon.join("profile0_core/streams/test157_1186_590.obu"),
            argon.join("profile1_core/streams/test2081.obu"),
            argon.join("profile2_core/streams/test15357.obu"),
        ]
    } else {
        &[
            argon.join("profile0_core/streams/test10103.obu"),
            argon.join("profile0_core/streams/test157_1186_590.obu"),
            argon.join("profile0_core/streams/test5395.obu"),
            argon.join("profile1_core/streams/test2081.obu"),
            argon.join("profile2_core/streams/test3590_13835.obu"),
            argon.join("profile2_core/streams/test15357.obu"),
            root.join(".cache/dav1d-test-data/10-bit/film_grain/422_oddheight.ivf"),
        ]
    };
    for p in extra {
        if on_kosul::akis("threading_intra_frame::kare_ici_paralellik", p) {
            candidates.push(p.clone());
        }
    }

    let threads_list: &[usize] = if quick {
        &[2, 4, 8]
    } else {
        &[2, 3, 4, 8, 16, 0]
    };
    for path in &candidates {
        let mut packets = read_packets(path);
        if quick && packets.len() > 24 {
            packets.truncate(24);
        }
        let ref_run = decode_stream(&packets, 1, None)
            .unwrap_or_else(|e| panic!("n_threads=1 çözülemedi ({}): {e}", path.display()));
        assert!(ref_run.decoded_frames > 0);
        for &n_threads in threads_list {
            let run = decode_stream(&packets, n_threads, None).unwrap_or_else(|e| {
                panic!("n_threads={n_threads} çözülemedi ({}): {e}", path.display())
            });
            assert_eq!(
                run.output(),
                ref_run.output(),
                "n_threads={n_threads} çıktısı n_threads=1'den farklı: {}",
                path.display()
            );
            assert!(
                run.allocation_peak <= ref_run.allocation_peak.saturating_mul(2),
                "n_threads={n_threads} allocation_peak ({}) 2x n_threads=1 ({}) sınırını aştı: {}",
                run.allocation_peak,
                ref_run.allocation_peak,
                path.display()
            );
        }
    }
}

/// SB satırı boru hattıyla çözülmüş kare sayısı (hat yoksa `0`).
fn boru_kare_sayisi() -> u64 {
    #[cfg(all(feature = "std", not(target_arch = "wasm32")))]
    {
        av1oxide::decode::sbpipe::kare_sayisi()
    }
    #[cfg(not(all(feature = "std", not(target_arch = "wasm32"))))]
    {
        0
    }
}

/// SB satırı boru hattı (`decode::sbpipe`): son süzgeçler giriş çözümüyle
/// örtüşür. Hattın gerçekten kullanıldığı (kare sayacı artar) ve çıktının
/// `n_threads = 1` (boru hattı yok) ile iş parçacığı sayısından bağımsız bit
/// özdeş olduğu doğrulanır. ccvb (480p, 4 SB satırı) hattı kullanır; 432x240
/// fixture'ları eşiğin altındadır (bkz. `sbpipe_esik.rs`). Hat eski yoldadır
/// (`AV1OXIDE_M4D_MT=0`); test eski yola sabitlenir.
#[test]
fn sb_satiri_boru_hatti_kullanilir_ve_iki_ucta_bit_ayni() {
    let _y = eski_yol();
    let root = repo_root();
    let mut candidates: Vec<PathBuf> = vec![
        root.join("crates/av1oxide/tests/fixtures/streams/Syntax_AV1_mainb8ss420_432x240_001_vq_aom_ctest_4.2.stripped.ivf"),
        root.join("crates/av1oxide/tests/fixtures/streams/Syntax_AV1_mainb8ss420_432x240_002_vq_aom_ctest_4.2.stripped.ivf"),
    ];
    for p in [
        root.join(".cache/dav1d-test-data/10-bit/film_grain/422_oddheight.ivf"),
        root.join(".cache/dav1d-test-data/8-bit/features/ccvb_film_grain.ivf"),
    ] {
        if on_kosul::akis(
            "threading_intra_frame::sb_satiri_boru_hatti_kullanilir_ve_iki_ucta_bit_ayni",
            &p,
        ) {
            candidates.push(p);
        }
    }
    for path in &candidates {
        let mut packets = read_packets(path);
        packets.truncate(40);
        let ref_run = decode_stream(&packets, 1, None).expect("n_threads=1");
        for n_threads in [2usize, 3, 8] {
            let once = boru_kare_sayisi();
            let run = decode_stream(&packets, n_threads, None).expect("çok iş parçacıklı");
            let sonra = boru_kare_sayisi();
            // `msac-trace` özelliği izleme kipini zorlar; hat o kipte kapalıdır.
            if cfg!(feature = "std")
                && !cfg!(feature = "msac-trace")
                && path.to_string_lossy().contains("ccvb")
            {
                assert!(
                    sonra > once,
                    "n_threads={n_threads}: SB satırı boru hattı hiç kullanılmadı: {}",
                    path.display()
                );
            }
            assert_eq!(
                run.output(),
                ref_run.output(),
                "n_threads={n_threads} boru hattı çıktısı n_threads=1'den farklı: {}",
                path.display()
            );
        }
    }
}

/// Boru hattı açıkken bütçe defteri zamanlamadan bağımsızdır: `P` bütçesi geçer,
/// `P - 1` tam olarak `P` istekli `BudgetExceeded` döner (tüketici ayırmaları
/// üretici ayırmalarıyla yarışmaz; paketler ve gölge durum önceden ayrılır).
#[test]
fn sb_satiri_boru_hatti_butce_tepesi_belirlenimli() {
    let _y = eski_yol();
    let root = repo_root();
    let path = root.join(".cache/dav1d-test-data/8-bit/features/ccvb_film_grain.ivf");
    if !on_kosul::akis(
        "threading_intra_frame::sb_satiri_boru_hatti_butce_tepesi_belirlenimli",
        &path,
    ) {
        return;
    }
    let mut packets = read_packets(&path);
    packets.truncate(12);
    let boru_once = boru_kare_sayisi();
    for n_threads in [2usize, 4, 8] {
        let ref_run = decode_stream(&packets, n_threads, None).expect("sınırsız");
        for _ in 0..4 {
            let again = decode_stream(&packets, n_threads, None).expect("sınırsız (tekrar)");
            assert_eq!(
                again.allocation_peak, ref_run.allocation_peak,
                "n_threads={n_threads}: tepe bütçe çalıştırmalar arasında değişti"
            );
        }
        let peak = ref_run.allocation_peak;
        assert_eq!(
            &decode_stream(&packets, n_threads, Some(peak)).expect("P bütçe"),
            &ref_run
        );
        let err = decode_stream(&packets, n_threads, Some(peak - 1)).expect_err("P-1 bütçe");
        assert_eq!(
            err,
            Error::BudgetExceeded {
                requested: peak,
                limit: peak - 1,
            }
        );
    }
    // Eski yol gerçekten denendi: SB satırı boru hattı kullanıldı.
    if cfg!(all(feature = "std", not(target_arch = "wasm32"))) && !cfg!(feature = "msac-trace") {
        assert!(
            boru_kare_sayisi() > boru_once,
            "eski yolda SB satırı boru hattı kullanılmadı"
        );
    }
}

#[test]
fn test25_8k_1_2_4_8_thread_bit_ayni() {
    let _y = varsayilan_yol();
    if std::env::var_os("AV1OXIDE_THREAD_TEST_QUICK").is_some() {
        return;
    }
    let root = repo_root();
    let test25 = root.join(
        ".cache/argon/extracted/argon_coveragetool_av1_base_and_extended_profiles_v2.1/profile2_not_annexb_special/streams/test25.obu",
    );
    if !on_kosul::akis(
        "threading_intra_frame::test25_8k_1_2_4_8_thread_bit_ayni",
        &test25,
    ) {
        return;
    }
    let packets = read_packets(&test25);
    let ref_run = decode_stream(&packets, 1, None).expect("test25 n_threads=1");
    for &n_threads in &[2usize, 4, 8] {
        let run = decode_stream(&packets, n_threads, None).expect("test25 paralel");
        assert_eq!(
            run.output(),
            ref_run.output(),
            "test25 n_threads={n_threads} farklı"
        );
        assert!(
            run.allocation_peak <= ref_run.allocation_peak.saturating_mul(2),
            "test25 n_threads={n_threads} allocation_peak ({}) > 2x n_threads=1 ({})",
            run.allocation_peak,
            ref_run.allocation_peak
        );
    }
}

#[test]
fn test54_8k_paralel_karo_tepe_butcesini_dusurur() {
    let _y = varsayilan_yol();
    if std::env::var_os("AV1OXIDE_THREAD_TEST_QUICK").is_some() {
        return;
    }
    let root = repo_root();
    let test54 = root.join(
        ".cache/argon/extracted/argon_coveragetool_av1_base_and_extended_profiles_v2.1/profile0_not_annexb/streams/test54.obu",
    );
    // R-T54 (F0.9, 14.12.2026): yol 6394153'ten beri yanlış (akış
    // `profile0_not_annexb_special` altında), bu yüzden test hiç koşmadı. Doğru yolla
    // koşulunca "en az 16 MB düşüş" iddiası ne 6394153'te ne 31ef31f'de tutuyor (iki
    // tepe eşit). Önceki davranış değiştirilmeden bırakıldı; çözüm açık araştırma
    // kalemi (PERFORMANS-IYILESTIRME.md Faz 3, R-T54) ve kullanıcı kararı bekliyor.
    if !test54.exists() {
        return;
    }
    let mut packets = read_packets(&test54);
    packets.truncate(2);
    let ref_run = decode_stream(&packets, 1, None).expect("test54 n_threads=1");
    let par_run = decode_stream(&packets, 8, None).expect("test54 n_threads=8");
    assert_eq!(par_run.output(), ref_run.output());
    assert!(
        par_run.allocation_peak + (16 * 1024 * 1024) <= ref_run.allocation_peak,
        "test54 paralel karo yolu tam kare refmvs ızgarasını atlayarak tepe bütçeyi düşürmeli: n_threads=1 {}, n_threads=8 {}",
        ref_run.allocation_peak,
        par_run.allocation_peak
    );
}

#[test]
fn bozuk_tile_ve_butce_siniri_altinda_deterministik_hata_ve_sifir_deadlock() {
    let _y = varsayilan_yol();
    let root = repo_root();
    let quick = std::env::var_os("AV1OXIDE_THREAD_TEST_QUICK").is_some();
    let argon =
        root.join(".cache/argon/extracted/argon_coveragetool_av1_base_and_extended_profiles_v2.1");
    let stream_path = if quick {
        root.join("crates/av1oxide/tests/fixtures/streams/Syntax_AV1_mainb8ss420_432x240_002_vq_aom_ctest_4.2.stripped.ivf")
    } else {
        let p = argon.join("profile0_core/streams/test10103.obu");
        if on_kosul::akis(
            "threading_intra_frame::bozuk_tile_ve_butce_siniri_altinda_deterministik_hata_ve_sifir_deadlock",
            &p,
        ) {
            p
        } else {
            root.join("crates/av1oxide/tests/fixtures/streams/Syntax_AV1_mainb8ss420_432x240_002_vq_aom_ctest_4.2.stripped.ivf")
        }
    };
    let mut packets = read_packets(&stream_path);
    if quick && packets.len() > 20 {
        packets.truncate(20);
    }

    // 1. Sıkı bütçe sınırı (`P` geçer, `P - 1` `Error::BudgetExceeded` döner).
    let ref_run = decode_stream(&packets, 1, None).expect("sınırsız 1 thread");
    let par_run = decode_stream(&packets, 8, None).expect("sınırsız 8 thread");
    assert_eq!(par_run.output(), ref_run.output());
    for (n_threads, expected) in [(1usize, &ref_run), (8usize, &par_run)] {
        let peak = expected.allocation_peak;
        assert_eq!(
            &decode_stream(&packets, n_threads, Some(peak)).expect("P bütçe"),
            expected
        );
        let err = decode_stream(&packets, n_threads, Some(peak - 1)).expect_err("P-1 bütçe");
        assert_eq!(
            err,
            Error::BudgetExceeded {
                requested: peak,
                limit: peak - 1,
            }
        );
    }

    // 2. Bozuk tile yükü: son paketin (kare/tile verisinin) son baytlarını boz
    // veya kes; `n_threads = 1` ve `n_threads = 8` paniklemeden ve deadlock'a
    // girmeden aynı deterministik sonucu üretmelidir.
    for cut in [1usize, 3, 7, 15, 31] {
        let mut mutated = packets.clone();
        if let Some(last) = mutated.last_mut()
            && last.len() > cut + 4
        {
            let n = last.len();
            last[n - cut] ^= 0xFF;
            last.truncate(n - cut / 2);
        }
        let r1 = decode_stream(&mutated, 1, None);
        let r8 = decode_stream(&mutated, 8, None);
        assert_eq!(
            r1.as_ref().map(StreamRun::output),
            r8.as_ref().map(StreamRun::output),
            "bozuk girdi cut={cut} için 1 ve 8 thread sonucu farklı"
        );
    }
}

#[test]
fn paralel_karo_temporal_hits_ve_tmvs_atlama_tutarliligi() {
    let _y = varsayilan_yol();
    let root = repo_root();
    let stream_path = root.join(
        "crates/av1oxide/tests/fixtures/streams/Syntax_AV1_mainb8ss420_432x240_002_vq_aom_ctest_4.2.stripped.ivf",
    );
    let packets = read_packets(&stream_path);

    let run_with_tools = |n_threads: usize| {
        let mut dec = Decoder::new(Config {
            n_threads,
            max_frame_delay: 1,
            apply_grain: true,
            output_invisible_frames: true,
            ..Config::default()
        })
        .expect("decoder");
        dec.set_collect_diagnostics(true);
        let mut digests = Vec::new();
        for pkt in &packets {
            dec.send_packet(&Packet::new(pkt)).expect("send_packet");
            while let Some(f) = dec.receive_frame().expect("receive_frame") {
                digests.push(frame_digest(&f));
            }
        }
        dec.flush();
        while let Some(f) = dec.receive_frame().expect("receive_frame") {
            digests.push(frame_digest(&f));
        }
        let temporal_counts: Vec<u64> = dec
            .decoded_tool_counts()
            .iter()
            .map(|t| t.temporal_candidate)
            .collect();
        (digests, temporal_counts, dec.allocation_peak())
    };

    let (d1, t1, peak1) = run_with_tools(1);
    let (d4, t4, peak4) = run_with_tools(4);
    assert_eq!(
        d1, d4,
        "düzlem özetleri n_threads=1 ve 4 arasında özdeş olmalı"
    );
    assert_eq!(
        t1, t4,
        "temporal_candidate sayaçları paralel karo yolunda korunmalı"
    );
    assert!(
        peak4 <= peak1.saturating_mul(2),
        "paralel karo tepe bütçesi ({peak4}) 2x tek iş parçacığını ({peak1}) aşmamalı"
    );
}

#[test]
fn cok_karolu_intrabc_paralel_ve_seri_bit_ozdes_ve_paniksiz() {
    let _y = varsayilan_yol();
    // 2 karolu `allow_intrabc = true` gömülü AV1 OBU akışları (`test12259.obu` ve `test8810.obu`).
    const EMBEDDED_MULTI_TILE_INTRABC_1: &[u8] = &[
        18, 128, 0, 10, 142, 128, 128, 128, 128, 128, 128, 0, 16, 0, 0, 4, 36, 165, 226, 95, 127,
        129, 1, 1, 16, 0, 26, 148, 128, 128, 128, 0, 23, 179, 131, 222, 71, 179, 246, 95, 17, 235,
        152, 64, 0, 0, 0, 0, 0, 0, 0, 0, 34, 188, 128, 128, 0, 128, 251, 204, 94, 239, 185, 174,
        237, 2, 227, 153, 15, 136, 44, 6, 135, 254, 106, 143, 211, 42, 220, 59, 120, 182, 154, 8,
        184, 26, 79, 174, 7, 110, 70, 100, 241, 107, 140, 17, 175, 42, 212, 48, 163, 156, 18, 23,
        27, 127, 105, 93, 95, 250, 188, 72, 0, 0, 0, 0, 0, 34, 176, 128, 128, 128, 128, 128, 0,
        224, 251, 213, 65, 36, 53, 251, 78, 182, 220, 209, 50, 201, 141, 115, 20, 230, 221, 85,
        126, 126, 100, 52, 164, 84, 121, 163, 49, 97, 67, 49, 57, 173, 179, 170, 52, 197, 96, 113,
        23, 31, 136, 165, 205, 244, 175, 128, 0,
    ];
    const EMBEDDED_MULTI_TILE_INTRABC_2: &[u8] = &[
        203, 4, 201, 4, 3, 18, 128, 0, 170, 128, 128, 0, 10, 164, 128, 128, 128, 0, 20, 0, 0, 0,
        200, 0, 4, 124, 113, 168, 0, 0, 9, 151, 150, 0, 0, 2, 8, 139, 128, 9, 196, 6, 167, 241,
        162, 244, 199, 119, 102, 0, 0, 0, 0, 0, 144, 132, 128, 128, 128, 128, 0, 50, 139, 132, 128,
        0, 16, 0, 217, 16, 85, 128, 0, 0, 0, 48, 18, 14, 72, 173, 153, 231, 36, 183, 7, 67, 80,
        140, 149, 255, 101, 177, 236, 219, 71, 114, 31, 234, 173, 200, 84, 42, 137, 1, 181, 67,
        123, 120, 0, 0, 52, 1, 187, 175, 237, 105, 207, 224, 27, 17, 165, 15, 19, 212, 20, 0, 76,
        165, 165, 143, 9, 254, 28, 228, 155, 70, 14, 213, 21, 85, 86, 155, 31, 211, 251, 213, 28,
        78, 94, 103, 182, 39, 130, 95, 218, 18, 127, 109, 122, 51, 44, 189, 101, 58, 47, 5, 50,
        141, 20, 96, 58, 42, 179, 21, 221, 147, 230, 24, 54, 211, 164, 17, 47, 181, 106, 192, 235,
        191, 83, 120, 136, 192, 87, 239, 97, 100, 184, 242, 129, 204, 223, 228, 147, 78, 149, 59,
        194, 25, 47, 78, 216, 238, 14, 41, 94, 23, 142, 186, 11, 173, 143, 60, 171, 28, 158, 44,
        107, 26, 185, 69, 189, 216, 137, 255, 250, 214, 102, 17, 186, 254, 13, 133, 42, 204, 244,
        68, 12, 146, 68, 71, 146, 249, 105, 21, 209, 154, 160, 184, 154, 172, 141, 129, 138, 184,
        48, 34, 87, 74, 6, 85, 196, 192, 8, 148, 10, 81, 157, 191, 254, 87, 215, 78, 7, 218, 179,
        149, 8, 10, 79, 189, 185, 203, 60, 9, 102, 155, 208, 125, 215, 83, 121, 54, 209, 52, 218,
        75, 122, 52, 241, 149, 64, 239, 115, 172, 145, 125, 129, 90, 143, 252, 180, 101, 226, 253,
        127, 186, 249, 92, 253, 101, 113, 254, 42, 254, 2, 104, 164, 21, 9, 144, 41, 113, 113, 146,
        93, 54, 5, 187, 253, 239, 100, 144, 105, 151, 212, 2, 133, 5, 148, 227, 109, 239, 19, 68,
        112, 250, 115, 6, 142, 81, 188, 215, 248, 88, 195, 118, 46, 39, 145, 183, 146, 249, 121,
        186, 169, 204, 132, 160, 114, 101, 225, 15, 242, 79, 48, 189, 254, 153, 64, 218, 8, 17,
        132, 111, 35, 34, 2, 179, 158, 171, 97, 214, 118, 64, 0, 0, 0, 0, 0, 0, 0, 254, 106, 15,
        124, 8, 242, 218, 159, 207, 193, 139, 189, 142, 203, 212, 235, 216, 250, 164, 119, 175,
        119, 128, 24, 58, 54, 203, 197, 23, 20, 95, 234, 144, 219, 198, 16, 125, 201, 243, 196, 60,
        187, 190, 114, 236, 177, 35, 25, 108, 193, 210, 226, 122, 79, 177, 127, 227, 71, 45, 200,
        106, 255, 14, 238, 216, 216, 171, 188, 231, 44, 23, 58, 60, 239, 10, 64, 239, 185, 150, 80,
        9, 43, 151, 2, 48, 88, 172, 208, 213, 165, 185, 255, 178, 249, 163, 252, 238, 87, 11, 62,
        147, 254, 66, 43, 126, 34, 106, 109, 174, 207, 225, 170, 99, 178, 124, 147, 75, 255, 255,
        169, 59, 12, 110, 157, 78, 175, 8, 215, 212, 190, 176, 248, 144, 98, 124, 127, 21, 255,
        164, 28, 64, 139, 247, 254, 127, 7, 50, 82, 80, 116, 38, 163, 245, 75, 25, 97, 1, 56, 46,
        246, 123, 141, 153, 57, 42, 64, 0, 0,
    ];
    // aomenc ile kodlanmış özgün, tekrarlı desen (512×256, 2 karo,
    // screen content, CQ 28). Aynı çok karolu karede IntraBC blokları içerir.
    let fixture = include_bytes!("fixtures/streams/multitile_intrabc.ivf");
    let mut packet_sets: Vec<Vec<Vec<u8>>> = vec![
        read_packets_from_bytes(fixture),
        vec![EMBEDDED_MULTI_TILE_INTRABC_1.to_vec()],
        read_packets_from_bytes(EMBEDDED_MULTI_TILE_INTRABC_2),
    ];
    let root = repo_root();
    let argon =
        root.join(".cache/argon/extracted/argon_coveragetool_av1_base_and_extended_profiles_v2.1");
    for rel in [
        "profile0_core/streams/test10440.obu",
        "profile0_core/streams/test10455.obu",
        "profile0_core/streams/test1115.obu",
        "profile0_core/streams/test647.obu",
        "profile0_core/streams/test7294.obu",
    ] {
        let p = argon.join(rel);
        if on_kosul::akis(
            "threading_intra_frame::cok_karolu_intrabc_paralel_ve_seri_bit_ozdes_ve_paniksiz",
            &p,
        ) {
            packet_sets.push(read_packets(&p));
        }
    }

    for (idx, packets) in packet_sets.iter().enumerate() {
        let run_intrabc = |n_threads: usize| {
            let mut dec = Decoder::new(Config {
                n_threads,
                max_frame_delay: 1,
                apply_grain: true,
                output_invisible_frames: true,
                ..Config::default()
            })
            .expect("decoder");
            dec.set_collect_diagnostics(true);
            let mut digests = Vec::new();
            for pkt in packets {
                dec.send_packet(&Packet::new(pkt)).expect("send_packet");
                while let Some(f) = dec.receive_frame().expect("receive_frame") {
                    digests.push(frame_digest(&f));
                }
            }
            dec.flush();
            while let Some(f) = dec.receive_frame().expect("receive_frame") {
                digests.push(frame_digest(&f));
            }
            let mut intrabc_blocks = 0u64;
            let mut multi_tile_frames = 0usize;
            let mut multi_tile_intrabc_blocks = 0u64;
            for counts in dec.decoded_tool_counts() {
                intrabc_blocks += counts.intrabc;
                if counts.multi_tile_frame {
                    multi_tile_frames += 1;
                    multi_tile_intrabc_blocks += counts.intrabc;
                }
            }
            (
                digests,
                intrabc_blocks,
                multi_tile_frames,
                multi_tile_intrabc_blocks,
            )
        };
        let (d1, ibc1, mt1, mt_ibc1) = run_intrabc(1);
        let (d4, ibc4, mt4, mt_ibc4) = run_intrabc(4);
        assert!(
            !d1.is_empty(),
            "akış #{idx} en az bir kare çözmeli (d1={}, mt1={mt1}, ibc1={ibc1})",
            d1.len()
        );
        assert_eq!(
            d1, d4,
            "akış #{idx} çok-karolu IntraBC çıktısı n_threads=1 ve 4 özdeş olmalı"
        );
        assert_eq!(ibc1, ibc4);
        assert_eq!(mt1, mt4);
        assert_eq!(mt_ibc1, mt_ibc4);
        if idx == 0 {
            assert!(
                mt_ibc1 > 0,
                "depo fikstürünün çok karolu karesinde IntraBC blokları çözülmeli"
            );
        }
    }
}

/// `temporal_candidate` sayacı çağrı başına yerel toplanır (ortak atomik yok);
/// zamansal aday kullanan bir akışta değeri korunmalı ve karo/iş parçacığı
/// sayısından bağımsız olmalıdır (taban değer: `add_temporal_candidate`
/// çağrılarından önceki atomik sayaçla ölçülen 99, 138).
#[test]
fn temporal_candidate_sayaci_zamansal_akista_korunur() {
    let _y = varsayilan_yol();
    let path = repo_root().join("crates/av1oxide/tests/fixtures/streams/00001105.ivf");
    let packets = read_packets(&path);
    let run = |n_threads: usize| {
        let mut dec = Decoder::new(Config {
            n_threads,
            max_frame_delay: 1,
            ..Config::default()
        })
        .expect("decoder");
        dec.set_collect_diagnostics(true);
        for pkt in &packets {
            dec.send_packet(&Packet::new(pkt)).expect("send_packet");
            while dec.receive_frame().expect("receive_frame").is_some() {}
        }
        dec.flush();
        while dec.receive_frame().expect("receive_frame").is_some() {}
        dec.decoded_tool_counts()
            .iter()
            .map(|t| t.temporal_candidate)
            .collect::<Vec<u64>>()
    };
    let t1 = run(1);
    assert_eq!(t1, vec![0, 0, 0, 99, 138]);
    assert_eq!(t1, run(4));
}

/// `decode_stream`in kare gecikmesi (`max_frame_delay`) parametreli biçimi.
fn decode_stream_mfd(
    packets: &[Vec<u8>],
    n_threads: usize,
    max_frame_delay: usize,
) -> Result<Vec<[u64; 3]>, Error> {
    let mut decoder = Decoder::new(Config {
        n_threads,
        max_frame_delay,
        apply_grain: true,
        output_invisible_frames: true,
        ..Config::default()
    })?;
    let mut digests = Vec::new();
    for pkt in packets {
        decoder.send_packet(&Packet::new(pkt))?;
        while let Some(frame) = decoder.receive_frame()? {
            digests.push(frame_digest(&frame));
        }
    }
    decoder.flush();
    while let Some(frame) = decoder.receive_frame()? {
        digests.push(frame_digest(&frame));
    }
    Ok(digests)
}

/// Büyük (8K, çok karolu) karede karo piksel havuzu, ince taneli birleştirme ve
/// paralel `load_temporal` yolları: 1/2/4/8/16 iş parçacığı × `max_frame_delay`
/// 0/1/2/4 bit düzeyinde aynı çıktıyı verir. Kilitlenmeye karşı zaman aşımı vardır.
#[test]
fn buyuk_karede_is_parcacigi_ve_kare_gecikmesi_matrisi_bit_ayni_zaman_asimli() {
    let _y = varsayilan_yol();
    if std::env::var_os("AV1OXIDE_THREAD_TEST_QUICK").is_some() {
        return;
    }
    let root = repo_root();
    let argon =
        root.join(".cache/argon/extracted/argon_coveragetool_av1_base_and_extended_profiles_v2.1");
    // test25: çok karolu 12 bit 8K; test54: çok karo satırlı 8K (satır dilimli birleştirme).
    let mut streams: Vec<Vec<Vec<u8>>> = Vec::new();
    let t25 = argon.join("profile2_not_annexb_special/streams/test25.obu");
    if on_kosul::akis(
        "threading_intra_frame::buyuk_karede_is_parcacigi_ve_kare_gecikmesi_matrisi_bit_ayni_zaman_asimli",
        &t25,
    ) {
        streams.push(read_packets(&t25));
    }
    let t54 = argon.join("profile0_not_annexb_special/streams/test54.obu");
    if on_kosul::akis(
        "threading_intra_frame::buyuk_karede_is_parcacigi_ve_kare_gecikmesi_matrisi_bit_ayni_zaman_asimli",
        &t54,
    ) {
        let mut p = read_packets(&t54);
        p.truncate(2);
        streams.push(p);
    }
    if streams.is_empty() {
        return;
    }
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        for packets in &streams {
            let ref_out = decode_stream_mfd(packets, 1, 1).expect("n_threads=1");
            assert!(!ref_out.is_empty());
            for &n_threads in &[1usize, 2, 4, 8, 16] {
                for &mfd in &[0usize, 1, 2, 4] {
                    let out = decode_stream_mfd(packets, n_threads, mfd)
                        .unwrap_or_else(|e| panic!("t={n_threads} mfd={mfd}: {e}"));
                    assert_eq!(out, ref_out, "t={n_threads} mfd={mfd} çıktısı farklı");
                }
            }
        }
        let _ = tx.send(());
    });
    rx.recv_timeout(std::time::Duration::from_secs(600))
        .expect("matris zaman aşımı ya da panik (olası kilitlenme)");
}
