//! Blok yeniden oynatma sondasının kaydı.
//!
//! Alıcı ve hedef süreçte bir kez kurulur ve kapatılamaz; sonda açıkken çözücünün paralel yolları
//! kapalıdır. Bu yüzden birim testleriyle aynı süreçte koşmaz.

#![cfg(feature = "std")]

use av1oxide::decode::probe::{Pred, Target, pred_record, set_sink, set_target, tx_record};
use std::sync::Mutex;

static CAPTURED: Mutex<Vec<Vec<u8>>> = Mutex::new(Vec::new());

fn capture(data: &[u8]) {
    CAPTURED.lock().unwrap().push(data.to_vec());
}

/// `RPL2` kaydı itx'in **gerçekten** yazdığı konumu (`dst_x`, `dst_y`) taşır; yeniden oynatma
/// aracı hedef kaymasını bununla ayırır.
#[test]
fn tx_record_hedef_konumunu_yazar() {
    assert!(set_sink(capture));
    assert!(set_target(Target {
        frame: u32::MAX,
        plane: 0,
        x: 99_992,
        y: 99_993,
    }));
    let before = vec![0u8; 4 * 4 * 2];
    let coeffs = vec![0i32; 1024];
    let after = vec![7u8; 4 * 4 * 2];
    tx_record(
        0, 10, 0, 99_992, 99_993, 4, 4, 0, 9, 12, 6, 7, &before, &coeffs, &after,
    );
    let records = CAPTURED.lock().unwrap().clone();
    let data = records
        .into_iter()
        .find(|r| r.starts_with(b"RPL2"))
        .expect("RPL2 kaydı yakalanmalı");
    assert_eq!(data[4], 0, "düzlem");
    assert_eq!(data[5], 10, "bpc");
    assert_eq!(&data[36..40], &6u32.to_le_bytes(), "dst_x");
    assert_eq!(&data[40..44], &7u32.to_le_bytes(), "dst_y");

    // `plane >= 3` paniksiz ve kayıtsız dönmeli.
    let once = CAPTURED.lock().unwrap().len();
    pred_record(Pred::default(), 3, 8, 0, &[], &[], &[], &[], &[]);
    tx_record(
        3,
        8,
        0,
        u32::MAX,
        u32::MAX,
        4,
        4,
        0,
        0,
        0,
        0,
        0,
        &before,
        &coeffs,
        &after,
    );
    assert_eq!(CAPTURED.lock().unwrap().len(), once);
}
