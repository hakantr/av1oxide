//! P53 (`F5c` — `F5-ITX`) `aarch64` NEON ters dönüşüm (`3 × 156 = 468` yuva) bit-birebir
//! doğruluk, C oracle (`small` `2 808` + `large` `468 000` + `extreme` `468 000` blok),
//! `SentinelBuffer`, `OverReadProbe` ve sözleşme dışı devir testleri.

#![forbid(unsafe_code)]

#[cfg(target_arch = "aarch64")]
#[path = "common/helpers.rs"]
mod common;

use av1oxide::dsp::ARM_ISA_CANDIDATES;

#[test]
fn p53_arm64_itx_aday_sayilari() {
    let n = ARM_ISA_CANDIDATES
        .iter()
        .filter(|c| c.family == "itx" && c.implementation == "neon")
        .count();
    assert_eq!(n, 468, "itx neon adayı: 3 bit derinliği × 156 alan");
}

#[cfg(target_arch = "aarch64")]
mod arm {
    use super::common::on_kosul::{self, Neden};
    use super::common::sentinel::{OverReadProbe, SentinelBuffer};
    use av1oxide::cpu::CpuFlags;
    use av1oxide::dsp::DspDispatch;
    use av1oxide::dsp::arm::itx::i16_yuvasi;
    use av1oxide::dsp::arm::itx_alanlari::ITX_NEON_ALANLARI;
    use av1oxide::dsp::itx::{
        ItxDsp, TX_SIZES, TX_TYPES, TxSize, TxType, is_supported, itx_skaler_devir_sayisi,
    };
    use av1oxide::dsp::scalar::itx_1d::Tx1dType;
    use av1oxide::frame::BitDepth;
    use std::fs::File;
    use std::io::{BufReader, Read};
    use std::path::{Path, PathBuf};
    use std::sync::Mutex;

    static DEVRI_KILIT: Mutex<()> = Mutex::new(());

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
        fn aralik(&mut self, lo: i64, hi: i64) -> i64 {
            lo + (self.next() % ((hi - lo + 1) as u64)) as i64
        }
    }

    fn hucreler() -> Vec<(TxSize, TxType)> {
        ITX_NEON_ALANLARI
            .iter()
            .map(|f| {
                let ic = f
                    .strip_prefix("itxfm_add[")
                    .unwrap()
                    .strip_suffix(']')
                    .unwrap();
                let (a, b) = ic.split_once("][").unwrap();
                let tx = *TX_SIZES.iter().find(|t| t.dav1d_name() == a).unwrap();
                let tt = TX_TYPES
                    .iter()
                    .copied()
                    .chain(core::iter::once(TxType::WhtWht))
                    .find(|t| t.dav1d_name() == b)
                    .unwrap();
                (tx, tt)
            })
            .collect()
    }

    fn cf_max(bd: BitDepth) -> i64 {
        (1i64
            << (if bd == BitDepth::Eight {
                15
            } else {
                7 + bd.bits()
            }))
            - 1
    }

    fn read_u8<R: Read>(r: &mut R) -> u8 {
        let mut b = [0u8; 1];
        r.read_exact(&mut b).expect("u8 okuma");
        b[0]
    }

    fn read_u16<R: Read>(r: &mut R) -> u16 {
        let mut b = [0u8; 2];
        r.read_exact(&mut b).expect("u16 okuma");
        u16::from_le_bytes(b)
    }

    fn read_u32<R: Read>(r: &mut R) -> u32 {
        let mut b = [0u8; 4];
        r.read_exact(&mut b).expect("u32 okuma");
        u32::from_le_bytes(b)
    }

    fn read_i16<R: Read>(r: &mut R) -> i16 {
        i16::from_le_bytes([read_u8(r), read_u8(r)])
    }

    fn read_i32<R: Read>(r: &mut R) -> i32 {
        i32::from_le_bytes([read_u8(r), read_u8(r), read_u8(r), read_u8(r)])
    }

    fn pix_seed(record_index: u64, bpc: u8) -> u64 {
        0x9E37_79B9_7F4A_7C15u64.wrapping_mul(record_index + 1) ^ (u64::from(bpc) << 51)
    }

    fn pix_next(state: &mut u64) -> u32 {
        *state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (*state >> 33) as u32
    }

    fn tail_value(index: usize, record_index: u64, bpc: u8) -> i32 {
        let x = (index as u32)
            .wrapping_mul(2_654_435_761)
            .wrapping_add((record_index as u32).wrapping_mul(40_503))
            .wrapping_add(u32::from(bpc) * 97);
        let v = if bpc == 8 {
            i32::from(x as i16)
        } else {
            x as i32
        };
        if v == 0 { 13_579 } else { v }
    }

    /// `asm`: 8 ve 10 bpc asm düzenli yuvaların (`i16_yuvasi`) beklenen çıktısı dav1d ARM asm
    /// oracle'ı `itx-{profile}-{8,10}-asm-expect.bin`'den okunur (uyumsuz uç küme; C ile farkı
    /// dav1d'nin kendi asm'inde de vardır). dav1d ARM64 16 bpc asm'i yalnız 10 bpc'dir; 12 bpc C'ye
    /// düşer, orada C ile birebirlik sürer. Dosya yoksa o yuvaların piksel karşılaştırması ATLANDI
    /// olarak geçilir (katsayı sözleşmesi yine denetlenir).
    fn dogrula_c_oracle_kumesi(
        dir: &Path,
        profile_name: &str,
        neon: &DspDispatch,
        asm: bool,
    ) -> Option<usize> {
        let mut toplam_kayit = 0usize;
        for (bpc, bd) in [
            (8u8, BitDepth::Eight),
            (10u8, BitDepth::Ten),
            (12u8, BitDepth::Twelve),
        ] {
            let in_path = dir.join(format!("itx-{profile_name}-{bpc}-input.bin"));
            let exp_path = dir.join(format!("itx-{profile_name}-{bpc}-expect.bin"));
            let (Ok(in_f), Ok(exp_f)) = (File::open(&in_path), File::open(&exp_path)) else {
                return None;
            };
            let mut inp = BufReader::new(in_f);
            let mut exp = BufReader::new(exp_f);

            let mut magic = [0u8; 4];
            inp.read_exact(&mut magic).expect("ITXI magic");
            assert_eq!(&magic, b"ITXI");
            assert_eq!(read_u32(&mut inp), 1);
            assert_eq!(read_u8(&mut inp), bpc);
            let profile = read_u8(&mut inp);
            assert_eq!(read_u16(&mut inp), 0);
            let count = read_u32(&mut inp);

            exp.read_exact(&mut magic).expect("ITXE magic");
            assert_eq!(&magic, b"ITXE");
            assert_eq!(read_u32(&mut exp), 1);
            assert_eq!(read_u8(&mut exp), bpc);
            let _ = read_u8(&mut exp);
            assert_eq!(read_u16(&mut exp), 0);
            assert_eq!(read_u32(&mut exp), count);

            let asm_yol = dir.join(format!("itx-{profile_name}-{bpc}-asm-expect.bin"));
            let asm_bpc = asm && bpc != 12;
            let mut asm = if asm_bpc {
                if let Ok(f) = File::open(&asm_yol) {
                    let mut a = BufReader::new(f);
                    a.read_exact(&mut magic).expect("ITXE magic (asm)");
                    assert_eq!(&magic, b"ITXE");
                    assert_eq!(read_u32(&mut a), 1);
                    assert_eq!(read_u8(&mut a), bpc);
                    let _ = read_u8(&mut a);
                    assert_eq!(read_u16(&mut a), 0);
                    assert_eq!(read_u32(&mut a), count);
                    Some(a)
                } else {
                    on_kosul::eksik(
                        "itx_arm64::dogrula_c_oracle_kumesi(asm)",
                        Neden::OracleVerisiYok,
                        &format!(
                            "{} yok: {bpc} bpc asm düzenli yuvaların piksel karşılaştırması atlandı",
                            asm_yol.display()
                        ),
                    );
                    None
                }
            } else {
                None
            };
            let asm_yok = asm_bpc && asm.is_none();

            let tablo = neon.for_bit_depth(bd).itx().itxfm_add;
            let bpp = if bpc == 8 { 1 } else { 2 };
            let max_sample = (1u32 << bpc) - 1;
            let mut dst = vec![0u8; 64 * 64 * 2];

            for rec in 0..u64::from(count) {
                let tx_u8 = read_u8(&mut inp);
                let txtp_u8 = read_u8(&mut inp);
                let rec_bpc = read_u8(&mut inp);
                let _ = read_u8(&mut inp);
                let eob = usize::from(read_u16(&mut inp));
                let _ = read_u16(&mut inp);
                assert_eq!(rec_bpc, bpc);

                let tx = TxSize::from_index(usize::from(tx_u8)).expect("tx");
                let txtp = TxType::from_index(usize::from(txtp_u8)).expect("txtp");
                assert!(is_supported(tx, txtp));
                let w = tx.width();
                let h = tx.height();
                let sw = w.min(32);
                let sh = h.min(32);
                let stride = w * bpp;

                let mut coeff_in = [0i32; 1024];
                for v in coeff_in.iter_mut().take(sw * sh) {
                    *v = if bpc == 8 {
                        i32::from(read_i16(&mut inp))
                    } else {
                        read_i32(&mut inp)
                    };
                }
                for (idx, v) in coeff_in.iter_mut().enumerate().skip(sw * sh) {
                    *v = tail_value(idx, rec, bpc);
                }

                let is_dconly = txtp == TxType::DctDct && eob == 0;
                if is_dconly {
                    for (idx, v) in coeff_in.iter_mut().enumerate().skip(1) {
                        *v = tail_value(idx, rec, bpc);
                    }
                }

                let e_tx = read_u8(&mut exp);
                let e_txtp = read_u8(&mut exp);
                let e_bpc = read_u8(&mut exp);
                let _ = read_u8(&mut exp);
                let e_eob = usize::from(read_u16(&mut exp));
                let _ = read_u16(&mut exp);
                assert_eq!((e_tx, e_txtp, e_bpc, e_eob), (tx_u8, txtp_u8, bpc, eob));
                if let Some(a) = asm.as_mut() {
                    let b = [read_u8(a), read_u8(a), read_u8(a)];
                    let _ = read_u8(a);
                    let e = usize::from(read_u16(a));
                    let _ = read_u16(a);
                    assert_eq!((b[0], b[1], b[2], e), (tx_u8, txtp_u8, bpc, eob));
                }
                let i16_yuva = asm_bpc && i16_yuvasi(u32::from(bpc), tx, txtp);

                let mut st = pix_seed(rec, bpc);
                let variant = if profile == 0 { (rec % 6) as u8 } else { 0xff };
                let d_slice = &mut dst[..w * h * bpp];
                for p in 0..w * h {
                    let v = pix_next(&mut st) & max_sample;
                    let val = if profile == 0 && (variant == 1 || variant == 5) {
                        max_sample
                    } else if profile == 0 && (variant == 0 || variant == 2) {
                        0
                    } else {
                        v
                    };
                    if bpc == 8 {
                        d_slice[p] = val as u8;
                    } else {
                        d_slice[2 * p..2 * p + 2].copy_from_slice(&(val as u16).to_le_bytes());
                    }
                }

                let mut coeff = coeff_in;
                let f = tablo[tx.index()][txtp.index()];
                f(d_slice, stride, &mut coeff, eob, tx, txtp, bd);

                for p in 0..w * h {
                    let want_c = read_u16(&mut exp);
                    let want_asm = asm.as_mut().map(read_u16);
                    let want = match (i16_yuva, want_asm) {
                        (true, Some(v)) => v,
                        (true, None) if asm_yok => continue,
                        _ => want_c,
                    };
                    let got = if bpc == 8 {
                        u16::from(d_slice[p])
                    } else {
                        u16::from_le_bytes([d_slice[2 * p], d_slice[2 * p + 1]])
                    };
                    assert_eq!(
                        got, want,
                        "{profile_name} bpc={bpc} rec={rec} {tx:?}/{txtp:?} eob={eob} piksel {p} (i16/asm={i16_yuva})"
                    );
                }

                if is_dconly {
                    assert_eq!(coeff[0], 0, "{profile_name} rec={rec} DC coeff[0] != 0");
                    assert_eq!(
                        &coeff[1..],
                        &coeff_in[1..],
                        "{profile_name} rec={rec} DC-only coeff[1..1024] değişti"
                    );
                } else {
                    assert!(
                        coeff[..sw * sh].iter().all(|&c| c == 0),
                        "{profile_name} rec={rec} {tx:?}/{txtp:?} coeff[..{}] sıfırlanmadı",
                        sw * sh
                    );
                    assert_eq!(
                        &coeff[sw * sh..],
                        &coeff_in[sw * sh..],
                        "{profile_name} rec={rec} {tx:?}/{txtp:?} kuyruk bozuldu"
                    );
                }
                toplam_kayit += 1;
            }
        }
        Some(toplam_kayit)
    }

    #[test]
    fn p53_itx_yuva_kurulumu() {
        let neon = DspDispatch::select(CpuFlags::detect());
        let skaler = DspDispatch::select(CpuFlags::NONE);
        let n = neon
            .slot_states()
            .iter()
            .filter(|s| s.key.family == "itx" && s.implementation == "neon")
            .count();
        assert_eq!(n, 468);
        for bd in [BitDepth::Eight, BitDepth::Ten, BitDepth::Twelve] {
            assert_eq!(
                neon.slot_implementation(bd, "itx", "itxfm_add[TX_4X4][WHT_WHT]"),
                "neon"
            );
            assert_eq!(
                skaler.slot_implementation(bd, "itx", "itxfm_add[TX_64X64][DCT_DCT]"),
                "skaler"
            );
        }
    }

    #[test]
    fn p53_itx_8_10_12bpc_neon_skaler_bit_exact_sentinel() {
        let _g = DEVRI_KILIT
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let neon = DspDispatch::select(CpuFlags::detect());
        let skaler = DspDispatch::select(CpuFlags::NONE);
        let devir0 = itx_skaler_devir_sayisi();
        let mut r = Rng(0x1357_9BDF_2468_ACE0);
        let mut sayac = 0usize;
        for bd in [BitDepth::Eight, BitDepth::Ten, BitDepth::Twelve] {
            let bpp = if bd == BitDepth::Eight { 1 } else { 2 };
            let maxp = (1i64 << bd.bits()) - 1;
            let cm = cf_max(bd);
            let tn = neon.for_bit_depth(bd).itx().itxfm_add;
            let ts = skaler.for_bit_depth(bd).itx().itxfm_add;
            for (tx, tt) in hucreler() {
                let (w, h) = (tx.width(), tx.height());
                let n = w.min(32) * h.min(32);
                let fn_n = tn[tx.index()][tt.index()];
                let fn_s = ts[tx.index()][tt.index()];
                let tur_sayisi = if tt == TxType::WhtWht { 8 } else { 14 };
                for kip in 0..tur_sayisi {
                    let mut c = [0i32; 1024];
                    let (lo, hi) = if tt == TxType::WhtWht {
                        (-(1 << 15), (1 << 15) - 1)
                    } else {
                        (-cm - 1, cm)
                    };
                    for (i, v) in c.iter_mut().enumerate() {
                        *v = if i < n {
                            match kip {
                                0 => hi as i32,
                                1 => lo as i32,
                                2 => {
                                    if i & 1 == 0 {
                                        hi as i32
                                    } else {
                                        lo as i32
                                    }
                                }
                                3 => {
                                    if i % 3 == 0 {
                                        hi as i32
                                    } else {
                                        (lo / 3) as i32
                                    }
                                }
                                4..=7 => r.aralik(lo / 64, hi / 64) as i32,
                                _ => r.aralik(lo, hi) as i32,
                            }
                        } else {
                            0x2121_4343
                        };
                    }
                    let eob = match kip {
                        0..=3 => n - 1,
                        8 if tt == TxType::DctDct => 0,
                        _ => r.aralik(0, n as i64 - 1) as usize,
                    };
                    let ds = w * bpp + bpp * (r.next() % 4) as usize;
                    let dlen = (h - 1) * ds + w * bpp;
                    let mut taban = vec![0xA5u8; dlen];
                    for y in 0..h {
                        for x in 0..w {
                            let p = match (x + y + kip) & 3 {
                                0 => 0,
                                1 => maxp,
                                _ => r.aralik(0, maxp),
                            };
                            let o = y * ds + x * bpp;
                            if bpp == 1 {
                                taban[o] = p as u8;
                            } else {
                                taban[o..o + 2].copy_from_slice(&(p as u16).to_le_bytes());
                            }
                        }
                    }
                    let mut c_ref = c;
                    let mut d_ref = taban.clone();
                    fn_s(&mut d_ref, ds, &mut c_ref, eob, tx, tt, bd);
                    let mut sb = SentinelBuffer::with_defaults(dlen);
                    sb.write_data(&taban);
                    fn_n(sb.data_mut(), ds, &mut c, eob, tx, tt, bd);
                    sb.verify().expect("itx sentinel");
                    // 8 bpc `i16` yuvaları: bu desenler (±cf_max, eob ötesinde katsayı) uyumsuz
                    // girdidir; piksel birebirliği yalnız geçerli girdide istenir
                    // (`p53_itx8_gecerli_katsayi_skaler_bit_exact`) ve uç kümede dav1d ARM asm
                    // oracle'ıyla denetlenir. Sentinel, katsayı sözleşmesi ve devir yokluğu burada.
                    if !i16_yuvasi(bd.bits(), tx, tt) {
                        assert_eq!(
                            sb.data(),
                            &d_ref[..],
                            "itx bd={bd:?} {tx:?}/{tt:?} kip={kip} eob={eob}"
                        );
                    }
                    assert_eq!(
                        c[..],
                        c_ref[..],
                        "itx katsayı tamponu bd={bd:?} {tx:?}/{tt:?} kip={kip}"
                    );
                    sayac += 1;
                }
            }
        }
        assert_eq!(
            itx_skaler_devir_sayisi(),
            devir0,
            "sözleşme içi çağrıda skaler devir olmamalı"
        );
        assert!(sayac > 3 * 155 * 14);
    }

    // --- Geçerli katsayı üreteci (checkasm `ftx` + `copy_subcoefs` düzeni; tamsayı ileri dönüşüm) ---

    const COS128: [i64; 65] = [
        4096, 4095, 4091, 4085, 4076, 4065, 4052, 4036, 4017, 3996, 3973, 3948, 3920, 3889, 3857,
        3822, 3784, 3745, 3703, 3659, 3612, 3564, 3513, 3461, 3406, 3349, 3290, 3229, 3166, 3102,
        3035, 2967, 2896, 2824, 2751, 2675, 2598, 2520, 2440, 2359, 2276, 2191, 2106, 2019, 1931,
        1842, 1751, 1660, 1567, 1474, 1380, 1285, 1189, 1092, 995, 897, 799, 700, 601, 501, 401,
        301, 201, 101, 0,
    ];
    const SIN9: [i64; 9] = [0, 1401, 2633, 3547, 4034, 4034, 3547, 2633, 1401];
    const SCALE4096: [i64; 9] = [16384, 11585, 8192, 5793, 4096, 1448, 1024, 362, 256];

    fn cos128(k: usize) -> i64 {
        let m = k & 255;
        if m <= 64 {
            COS128[m]
        } else if m <= 128 {
            -COS128[128 - m]
        } else if m <= 192 {
            -COS128[m - 128]
        } else {
            COS128[256 - m]
        }
    }

    fn sin9(k: usize) -> i64 {
        let m = k % 18;
        if m < 9 { SIN9[m] } else { -SIN9[m - 9] }
    }

    fn fwd_1d(kind: Tx1dType, out: &mut [i64], inp: &[i64], sz: usize) {
        match kind {
            Tx1dType::Dct => {
                let step = 64 / sz;
                for (i, o) in out[..sz].iter_mut().enumerate() {
                    let mut t: i64 = (0..sz)
                        .map(|j| inp[j] * cos128((2 * j + 1) * i * step))
                        .sum();
                    if i == 0 {
                        t = (t * 2896 + 2048) >> 12;
                    }
                    *o = (t + 2048) >> 12;
                }
            }
            Tx1dType::Adst | Tx1dType::FlipAdst => {
                for (i, o) in out[..sz].iter_mut().enumerate() {
                    let t: i64 = if sz == 4 {
                        (0..4).map(|j| inp[j] * sin9((j + 1) * (2 * i + 1))).sum()
                    } else {
                        let step = 32 / sz;
                        (0..sz)
                            .map(|j| inp[j] * cos128((2 * j + 1) * (2 * i + 1) * step + 192))
                            .sum()
                    };
                    *o = (t + 2048) >> 12;
                }
            }
            Tx1dType::Identity => out[..sz].copy_from_slice(&inp[..sz]),
        }
    }

    /// dav1d tarama sırası (`tables::decode::SCAN_*`, `SCAN_INDEX`): tarama dizini `n` → `rc`
    /// (katsayı tamponu dizini `x·sh + y`). Sınıf: 2D tarama, H (`rc = n`), V (devrik).
    fn rc_of(tx: TxSize, tt: TxType, n: usize) -> usize {
        use av1oxide::tables::decode as t;
        let (sw, sh) = (tx.width().min(32), tx.height().min(32));
        let (yatay, dikey) = tt.tx1d();
        if dikey == Tx1dType::Identity && yatay != Tx1dType::Identity {
            n
        } else if yatay == Tx1dType::Identity && dikey != Tx1dType::Identity {
            let (rcx, rcy) = (n / sw, n % sw);
            rcy * sh + rcx
        } else {
            let tablolar: [&[u16]; 14] = [
                &t::SCAN_4X4,
                &t::SCAN_4X8,
                &t::SCAN_4X16,
                &t::SCAN_8X4,
                &t::SCAN_8X8,
                &t::SCAN_8X16,
                &t::SCAN_8X32,
                &t::SCAN_16X4,
                &t::SCAN_16X8,
                &t::SCAN_16X16,
                &t::SCAN_16X32,
                &t::SCAN_32X8,
                &t::SCAN_32X16,
                &t::SCAN_32X32,
            ];
            usize::from(tablolar[usize::from(t::SCAN_INDEX[tx.index()])][n])
        }
    }

    /// Kalıntı `[−(2^bpc − 1), 2^bpc − 1]` → iki boyutlu ileri dönüşüm (checkasm `ftx` ölçeği) →
    /// sol üst `sw × sh` katsayı (`[−cf_max − 1, cf_max]`'a kırpılmış); tarama dizini `eob`'dan
    /// sonrası sıfır (çözücünün ürettiği düzen).
    fn gecerli_katsayi(tx: TxSize, tt: TxType, eob: usize, bpc: u32, r: &mut Rng) -> [i32; 1024] {
        let pmax = (1i64 << bpc) - 1;
        let cf_max = (1i64 << (7 + bpc)) - 1;
        let (w, h) = (tx.width(), tx.height());
        let (sw, sh) = (w.min(32), h.min(32));
        let scale = SCALE4096[(w * h).trailing_zeros() as usize - 4];
        let (yatay, dikey) = tt.tx1d();
        let mut temp = vec![0i64; w * h];
        let mut out = vec![0i64; w * h];
        for i in 0..h {
            let inp: Vec<i64> = (0..w).map(|_| r.aralik(-pmax, pmax)).collect();
            let mut t = vec![0i64; w];
            fwd_1d(yatay, &mut t, &inp, w);
            for (j, &tj) in t.iter().enumerate() {
                temp[j * h + i] = (tj * scale + 2048) >> 12;
            }
        }
        for i in 0..w {
            fwd_1d(
                dikey,
                &mut out[i * h..i * h + h],
                &temp[i * h..i * h + h],
                h,
            );
        }
        let mut c = [0i32; 1024];
        for x in 0..sw {
            for y in 0..sh {
                c[x * sh + y] = out[x * h + y].clamp(-cf_max - 1, cf_max) as i32;
            }
        }
        for n in eob + 1..sw * sh {
            c[rc_of(tx, tt, n)] = 0;
        }
        c
    }

    /// 8 / 10 bpc: uyumlu girdide (ileri dönüşümle üretilmiş katsayı, tarama sırasına göre eob
    /// kesimi) bütün 156 yuva skalerle **bit-birebir** (asm düzenli yollar dahil; AV1 §7.13.3
    /// kanıtı `dsp/arm/itx8.rs` / `itx10.rs`). eob adayları: 0, 1, dav1d eob eşiklerinin
    /// (`itx.S` / `itx16.S` `eob_*`, `eob_half`) ±1'i, rastgele, `sw·sh − 1`. Ek: DC-only
    /// `±cf_max`.
    fn gecerli_katsayi_skaler_bit_exact(bpc: u32, bd: BitDepth, tohum: u64) {
        let _g = DEVRI_KILIT
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let neon = DspDispatch::select(CpuFlags::detect());
        let skaler = DspDispatch::select(CpuFlags::NONE);
        let devir0 = itx_skaler_devir_sayisi();
        let tn = neon.for_bit_depth(bd).itx().itxfm_add;
        let ts = skaler.for_bit_depth(bd).itx().itxfm_add;
        let mut r = Rng(tohum);
        let mut sayac = 0usize;
        let (bpp, pmax, cf_max) = (
            if bpc == 8 { 1 } else { 2 },
            (1i64 << bpc) - 1,
            (1i32 << (7 + bpc)) - 1,
        );
        const ESIKLER: [usize; 22] = [
            4, 8, 10, 12, 13, 16, 29, 32, 36, 43, 45, 48, 64, 75, 78, 96, 107, 136, 151, 171, 279,
            300,
        ];
        for (tx, tt) in hucreler() {
            if tt == TxType::WhtWht {
                continue;
            }
            let (w, h) = (tx.width(), tx.height());
            let n = w.min(32) * h.min(32);
            let mut eoblar = vec![0usize, 1, n - 1, r.aralik(0, n as i64 - 1) as usize];
            for e in ESIKLER {
                for d in [e.wrapping_sub(1), e, e + 1] {
                    if d < n {
                        eoblar.push(d);
                    }
                }
            }
            for &eob in &eoblar {
                for tekrar in 0..3 {
                    let mut c = gecerli_katsayi(tx, tt, eob, bpc, &mut r);
                    if eob == 0 && tt == TxType::DctDct && tekrar < 2 {
                        c[0] = if tekrar == 0 { cf_max } else { -cf_max - 1 };
                    }
                    let ds = (w + (r.next() % 4) as usize) * bpp;
                    let dlen = (h - 1) * ds + w * bpp;
                    let mut taban = vec![0xA5u8; dlen];
                    for y in 0..h {
                        for x in 0..w {
                            let p = match (x + y + tekrar) & 3 {
                                0 => 0,
                                1 => pmax,
                                _ => r.aralik(0, pmax),
                            };
                            let o = y * ds + x * bpp;
                            if bpp == 1 {
                                taban[o] = p as u8;
                            } else {
                                taban[o..o + 2].copy_from_slice(&(p as u16).to_le_bytes());
                            }
                        }
                    }
                    let (mut c_ref, mut d_ref) = (c, taban.clone());
                    ts[tx.index()][tt.index()](&mut d_ref, ds, &mut c_ref, eob, tx, tt, bd);
                    let mut sb = SentinelBuffer::with_defaults(dlen);
                    sb.write_data(&taban);
                    tn[tx.index()][tt.index()](sb.data_mut(), ds, &mut c, eob, tx, tt, bd);
                    sb.verify().expect("itx geçerli sentinel");
                    assert_eq!(
                        sb.data(),
                        &d_ref[..],
                        "itx{bpc} geçerli {tx:?}/{tt:?} eob={eob} tekrar={tekrar} (asm düzeni={})",
                        i16_yuvasi(bpc, tx, tt)
                    );
                    assert_eq!(
                        c[..],
                        c_ref[..],
                        "itx{bpc} geçerli katsayı tamponu {tx:?}/{tt:?} eob={eob}"
                    );
                    sayac += 1;
                }
            }
        }
        assert_eq!(
            itx_skaler_devir_sayisi(),
            devir0,
            "geçerli girdide skaler devir olmamalı"
        );
        assert!(sayac > 155 * 3 * 4, "sayaç {sayac}");
    }

    #[test]
    fn p53_itx8_gecerli_katsayi_skaler_bit_exact() {
        gecerli_katsayi_skaler_bit_exact(8, BitDepth::Eight, 0x5EED_17A8_0C0F_FEE5);
    }

    #[test]
    fn p53_itx10_gecerli_katsayi_skaler_bit_exact() {
        gecerli_katsayi_skaler_bit_exact(10, BitDepth::Ten, 0x5EED_17A1_0C0F_FEE5);
    }

    /// ARM giriş köprüsünün satır içi dalsız sözleşmesi (`giris::itx_sozlesme_hizli`) ortak
    /// `itx8_sozlesmesi` / `itx16_sozlesmesi` + bit derinliği denetimiyle her girdide aynı.
    #[test]
    fn p53_itx_satir_ici_sozlesme_ortak_ile_ayni() {
        use av1oxide::dsp::arm::giris::itx_sozlesme_hizli;
        use av1oxide::dsp::itx::{itx8_sozlesmesi, itx16_sozlesmesi};
        let mut r = Rng(0xC0DE_5A3E_9911_7733);
        let mut n = 0usize;
        for tx in TX_SIZES {
            for tt in TX_TYPES
                .iter()
                .copied()
                .chain(core::iter::once(TxType::WhtWht))
            {
                let (w, h) = (tx.width(), tx.height());
                let swsh = w.min(32) * h.min(32);
                for _ in 0..400 {
                    let eob = match r.next() % 5 {
                        0 => 0,
                        1 => swsh - 1,
                        2 => swsh,
                        3 => swsh + (r.next() % 3) as usize,
                        _ => (r.next() % (swsh as u64 + 2)) as usize,
                    };
                    let ds = match r.next() % 6 {
                        0 => w,
                        1 => 2 * w,
                        2 => 2 * w - 1,
                        3 => (1 << 30) + (r.next() % 2) as usize,
                        4 => w.saturating_sub(1),
                        _ => w + (r.next() % 70) as usize,
                    };
                    let cl = [1023usize, 1024, 4096][(r.next() % 3) as usize];
                    for bpp in [1usize, 2] {
                        let gerek = (h - 1).wrapping_mul(ds).wrapping_add(w * bpp);
                        let dl = match r.next() % 4 {
                            0 => gerek,
                            1 => gerek.wrapping_sub(1),
                            2 => gerek.wrapping_add(5),
                            _ => (r.next() % 9000) as usize,
                        };
                        for bd in [BitDepth::Eight, BitDepth::Ten, BitDepth::Twelve] {
                            let (hiz, ortak) = if bpp == 1 {
                                (
                                    itx_sozlesme_hizli::<8>(dl, ds, cl, eob, tx, tt, bd),
                                    bd == BitDepth::Eight
                                        && itx8_sozlesmesi(dl, ds, cl, eob, tx, tt),
                                )
                            } else {
                                (
                                    itx_sozlesme_hizli::<10>(dl, ds, cl, eob, tx, tt, bd),
                                    bd == BitDepth::Ten
                                        && itx16_sozlesmesi(dl, ds, cl, eob, tx, tt),
                                )
                            };
                            assert_eq!(
                                hiz, ortak,
                                "{tx:?}/{tt:?} dl={dl} ds={ds} cl={cl} eob={eob} {bd:?}"
                            );
                            n += 1;
                        }
                    }
                }
            }
        }
        assert_eq!(n, 19 * 17 * 400 * 6);
    }

    /// Her yuvada (3 bpc × 156 hücre) sözleşme sınırları: en küçük geçerli `dst` boyu sözleşme
    /// içidir (devir yok), bir bayt eksiği / `eob = sw·sh` / `coeff.len() = 1023` paniksiz
    /// skalere devreder (sayaç +1). Ayrıca yuvaya başka `tx` verilirse sonuç skalerle aynıdır.
    #[test]
    fn p53_itx_yuva_basina_sozlesme_sinirlari() {
        let _g = DEVRI_KILIT
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let neon = DspDispatch::select(CpuFlags::detect());
        let skaler = DspDispatch::select(CpuFlags::NONE);
        for bd in [BitDepth::Eight, BitDepth::Ten, BitDepth::Twelve] {
            let bpp = if bd == BitDepth::Eight { 1 } else { 2 };
            let tn = neon.for_bit_depth(bd).itx().itxfm_add;
            let ts = skaler.for_bit_depth(bd).itx().itxfm_add;
            for (tx, tt) in hucreler() {
                let (w, h) = (tx.width(), tx.height());
                let n = w.min(32) * h.min(32);
                let f = tn[tx.index()][tt.index()];
                let ds = w * bpp + 2 * bpp;
                let gerek = (h - 1) * ds + w * bpp;
                let mut c = [0i32; 1024];
                c[0] = 64;
                let eob_ic = if tt == TxType::WhtWht { 0 } else { n - 1 };

                let d0 = itx_skaler_devir_sayisi();
                let mut dst = vec![128u8; gerek];
                f(&mut dst, ds, &mut c.clone(), eob_ic, tx, tt, bd);
                assert_eq!(
                    itx_skaler_devir_sayisi(),
                    d0,
                    "en küçük boy {bd:?} {tx:?}/{tt:?}"
                );

                let mut kisa = vec![128u8; gerek - 1];
                f(&mut kisa, ds, &mut c.clone(), eob_ic, tx, tt, bd);
                assert_eq!(
                    itx_skaler_devir_sayisi(),
                    d0 + 1,
                    "boy − 1 {bd:?} {tx:?}/{tt:?}"
                );

                let mut kc = vec![0i32; 1023];
                kc[0] = 64;
                f(&mut dst, ds, &mut kc, eob_ic, tx, tt, bd);
                assert_eq!(
                    itx_skaler_devir_sayisi(),
                    d0 + 2,
                    "coeff 1023 {bd:?} {tx:?}/{tt:?}"
                );

                if tt != TxType::WhtWht {
                    f(&mut dst, ds, &mut c.clone(), n, tx, tt, bd);
                    assert_eq!(
                        itx_skaler_devir_sayisi(),
                        d0 + 3,
                        "eob = sw·sh {bd:?} {tx:?}/{tt:?}"
                    );
                }

                // Yuvaya başka boyut: 4×4 yuvası 8×8 DCT_DCT ile çağrılırsa genel yola düşer.
                if tx == TxSize::Tx4x4 && tt != TxType::WhtWht {
                    let (tx2, tt2) = (TxSize::Tx8x8, TxType::DctDct);
                    let ds2 = 8 * bpp;
                    let mut c2 = [0i32; 1024];
                    c2[..8].copy_from_slice(&[90, -40, 33, 0, 7, -5, 2, 1]);
                    let (mut cr, mut dr) = (c2, vec![100u8; 8 * ds2]);
                    let mut dn = dr.clone();
                    ts[tx2.index()][tt2.index()](&mut dr, ds2, &mut cr, 9, tx2, tt2, bd);
                    f(&mut dn, ds2, &mut c2, 9, tx2, tt2, bd);
                    assert_eq!(dn, dr, "4×4 yuvası 8×8 çağrısı {bd:?} {tt:?}");
                    assert_eq!(c2[..], cr[..]);
                }
            }
        }
    }

    /// 8 bpc `i16` yuvaları: `int16` dışı katsayı, `int16`'ya kırpılmış katsayıyla aynı sonucu
    /// verir (`sqxtn` yükleme = dav1d'nin `int16_t` katsayı depolaması). Çözücü bu değerleri
    /// üretmez (`cf_max` kırpması); bu test yükleme anlamını sabitler.
    #[test]
    fn p53_itx8_i16_yukleme_doyurmali() {
        let _g = DEVRI_KILIT
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let neon = DspDispatch::select(CpuFlags::detect());
        let tn = neon.for_bit_depth(BitDepth::Eight).itx().itxfm_add;
        let mut r = Rng(0x0D0D_1616_A5A5_3C3C);
        let mut sayac = 0usize;
        for (tx, tt) in hucreler() {
            if !i16_yuvasi(8, tx, tt) {
                continue;
            }
            let (w, h) = (tx.width(), tx.height());
            let n = w.min(32) * h.min(32);
            for kip in 0..8 {
                let mut genis = [0i32; 1024];
                for v in genis.iter_mut().take(n) {
                    *v = match (kip + r.next() as usize) % 4 {
                        0 => r.aralik(32768, i64::from(i32::MAX)) as i32,
                        1 => r.aralik(i64::from(i32::MIN), -32769) as i32,
                        _ => r.aralik(-32768, 32767) as i32,
                    };
                }
                let dar = genis.map(|v| v.clamp(-32768, 32767));
                let eob = if kip == 0 && tt == TxType::DctDct {
                    0
                } else {
                    n - 1
                };
                let taban: Vec<u8> = (0..h * w).map(|_| r.aralik(0, 255) as u8).collect();
                let (mut d1, mut d2) = (taban.clone(), taban);
                let (mut c1, mut c2) = (genis, dar);
                tn[tx.index()][tt.index()](&mut d1, w, &mut c1, eob, tx, tt, BitDepth::Eight);
                tn[tx.index()][tt.index()](&mut d2, w, &mut c2, eob, tx, tt, BitDepth::Eight);
                assert_eq!(d1, d2, "{tx:?}/{tt:?} kip={kip}");
                // DC-only (`eob == 0`) yalnız `coeff[0]`'ı sıfırlar (dav1d `idct_dc`); genel yol `sw·sh`.
                let m = if eob == 0 && tt == TxType::DctDct {
                    1
                } else {
                    n
                };
                assert!(
                    c1[..m].iter().chain(&c2[..m]).all(|&v| v == 0),
                    "{tx:?}/{tt:?}"
                );
                sayac += 1;
            }
        }
        assert!(sayac >= 17 * 8, "sayaç {sayac}");
    }

    /// dav1d `itx.S` `eob_half` (`def_fn_16x16` / `def_fn_416` / `def_fn_816`): 8 bpc `i16`
    /// yuvalarında `eob < eob_half` iken ikinci satır yarısı (`y ≥ 8`) okunmaz (dav1d ARM asm
    /// davranışı; uyumlu akışta orası zaten sıfırdır). Eşiğin bir altında oradaki çöp çıktıyı
    /// değiştirmez; eşikte değiştirir. Katsayı tamponu her iki durumda sıfırlanır.
    #[test]
    fn p53_itx8_eob_yarim_atlamasi_asm_gibi() {
        let _g = DEVRI_KILIT
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let neon = DspDispatch::select(CpuFlags::detect());
        let tn = neon.for_bit_depth(BitDepth::Eight).itx().itxfm_add;
        let mut r = Rng(0xE0B_4A1F_0000_1616);
        let mut sayac = 0usize;
        for (tx, tt) in hucreler() {
            if !i16_yuvasi(8, tx, tt) {
                continue;
            }
            // 10 = V_DCT (identity_dct), 12 / 14 = V_(FLIP)ADST; 11 / 13 / 15 = H_*.
            let ti = tt.index();
            let eh = match tx {
                TxSize::Tx16x16 if matches!(ti, 10 | 11) => 8,
                TxSize::Tx16x16 => 36,
                TxSize::Rtx4x16 if matches!(ti, 11 | 13 | 15) => 8,
                TxSize::Rtx4x16 if matches!(ti, 10 | 12 | 14) => 32,
                TxSize::Rtx4x16 => 29,
                TxSize::Rtx8x16 if matches!(ti, 11 | 13 | 15) => 8,
                TxSize::Rtx8x16 if matches!(ti, 10 | 12 | 14) => 64,
                TxSize::Rtx8x16 => 43,
                _ => continue,
            };
            let (w, h) = (tx.width(), tx.height());
            let n = w * h;
            for tekrar in 0..4 {
                let mut tam = [0i32; 1024];
                for v in tam.iter_mut().take(n) {
                    *v = r.aralik(-300, 300) as i32;
                }
                let mut yarim = tam;
                for (i, v) in yarim.iter_mut().take(n).enumerate() {
                    if i % h >= 8 {
                        *v = 0;
                    }
                }
                let taban: Vec<u8> = (0..w * h).map(|_| r.aralik(0, 255) as u8).collect();
                let kos = |c: &[i32; 1024], eob: usize| {
                    let (mut d, mut c) = (taban.clone(), *c);
                    tn[tx.index()][ti](&mut d, w, &mut c, eob, tx, tt, BitDepth::Eight);
                    assert!(c[..n].iter().all(|&v| v == 0), "{tx:?}/{tt:?} eob={eob}");
                    d
                };
                assert_eq!(
                    kos(&tam, eh - 1),
                    kos(&yarim, eh - 1),
                    "{tx:?}/{tt:?} eob_half={eh} tekrar={tekrar}: eşiğin altında ikinci yarı okunmamalı"
                );
                assert_ne!(
                    kos(&tam, eh),
                    kos(&yarim, eh),
                    "{tx:?}/{tt:?} eob_half={eh} tekrar={tekrar}: eşikte ikinci yarı okunmalı"
                );
                sayac += 1;
            }
        }
        assert!(sayac >= (12 + 16 + 16) * 4, "sayaç {sayac}");
    }

    /// dav1d `itx.S` 32'lik ve 64'lük aile `eob` dilimleri (`eob_32x32` / `eob_16x32` /
    /// `eob_16x32_shortside` / `eob_8x32`): 8 bpc `i16` yuvalarında `eob < esik[m − 1]` iken
    /// `m`. ve sonraki 8'lik gruplar okunmaz (DCT: satır grupları; IDTX: `max(r, c) ≥ m`
    /// blokları). Eşiğin bir altında oradaki çöp çıktıyı değiştirmez; eşikte değiştirir.
    #[test]
    fn p53_itx8_eob_dilimleri_32_64_asm_gibi() {
        let _g = DEVRI_KILIT
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let neon = DspDispatch::select(CpuFlags::detect());
        let tn = neon.for_bit_depth(BitDepth::Eight).itx().itxfm_add;
        let mut r = Rng(0xE0B_3232_0000_0032);
        let mut sayac = 0usize;
        for (tx, tt) in hucreler() {
            if !i16_yuvasi(8, tx, tt) {
                continue;
            }
            let iden = tt == TxType::Idtx;
            let esik: &[usize] = match (tx, iden) {
                (TxSize::Tx32x32, _) => &[36, 136, 300],
                (TxSize::Rtx16x32, _) | (TxSize::Rtx32x16, true) => &[36, 151, 279],
                (TxSize::Rtx32x16, false) => &[36],
                (TxSize::Rtx8x32, _) | (TxSize::Rtx32x8, true) => &[43, 107, 171],
                (TxSize::Tx64x64 | TxSize::Rtx64x32 | TxSize::Rtx32x64, _) => &[36, 136, 300],
                (TxSize::Rtx16x64, _) => &[36, 151, 279],
                (TxSize::Rtx64x16, _) => &[36],
                _ => continue,
            };
            let (w, h) = (tx.width(), tx.height());
            // Katsayılar en çok 32×32 (`coeff[x·sh + y]`).
            let (sw, sh) = (w.min(32), h.min(32));
            let n = sw * sh;
            let sinir = if iden { sw.max(sh) } else { sh };
            for (m1, &e) in esik.iter().enumerate() {
                let m = m1 + 1;
                if 8 * m >= sinir {
                    continue;
                }
                for tekrar in 0..3 {
                    let mut tam = [0i32; 1024];
                    for v in tam.iter_mut().take(n) {
                        *v = r.aralik(-200, 200) as i32;
                    }
                    let mut kesik = tam;
                    for (i, v) in kesik.iter_mut().take(n).enumerate() {
                        let (x, y) = (i / sh, i % sh);
                        if y >= 8 * m || (iden && x >= 8 * m) {
                            *v = 0;
                        }
                    }
                    let taban: Vec<u8> = (0..w * h).map(|_| r.aralik(0, 255) as u8).collect();
                    let kos = |c: &[i32; 1024], eob: usize| {
                        let (mut d, mut c) = (taban.clone(), *c);
                        tn[tx.index()][tt.index()](&mut d, w, &mut c, eob, tx, tt, BitDepth::Eight);
                        assert!(c[..n].iter().all(|&v| v == 0), "{tx:?}/{tt:?} eob={eob}");
                        d
                    };
                    assert_eq!(
                        kos(&tam, e - 1),
                        kos(&kesik, e - 1),
                        "{tx:?}/{tt:?} esik={e} tekrar={tekrar}: eşiğin altında dilim okunmamalı"
                    );
                    assert_ne!(
                        kos(&tam, e),
                        kos(&kesik, e),
                        "{tx:?}/{tt:?} esik={e} tekrar={tekrar}: eşikte dilim okunmalı"
                    );
                    sayac += 1;
                }
            }
        }
        // DCT 32: 3 + 3 + 1 + 3; DCT 64: 3 + 3 + 3 + 3 + 1; IDTX: 5 × 3 dilim; her biri 3 tekrar.
        assert_eq!(sayac, (10 + 13 + 15) * 3, "sayaç {sayac}");
    }

    /// dav1d `itx16.S` `eob` dilimleri (`eob_16x16` / `eob_8x16` / `eob_4x16` ve `_identity`
    /// varyantları; 16x8 yalnız ilki; 8x8 / 4x8 `eob_half`): 10 bpc asm düzenli yuvalarda
    /// `eob < esik[m − 1]` iken `m`. ve sonraki 4 satırlık gruplar okunmaz. Eşiğin bir altında
    /// oradaki çöp çıktıyı değiştirmez; eşikte değiştirir. Katsayı tamponu her iki durumda sıfır.
    #[test]
    fn p53_itx10_eob_dilimleri_asm_gibi() {
        let _g = DEVRI_KILIT
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let neon = DspDispatch::select(CpuFlags::detect());
        let tn = neon.for_bit_depth(BitDepth::Ten).itx().itxfm_add;
        let mut r = Rng(0xE0B_1010_0000_0016);
        let mut sayac = 0usize;
        for (tx, tt) in hucreler() {
            if !i16_yuvasi(10, tx, tt) {
                continue;
            }
            // 10 / 12 / 14 = identity_* (satır özdeş); 11 / 13 / 15 = *_identity.
            let ti = tt.index();
            let (s1, s2) = (matches!(ti, 10 | 12 | 14), matches!(ti, 11 | 13 | 15));
            // 32'lik aile `IDTX`: 8×8 bloklar, `max(r, c)` düzeyi (eşik tablosunun tek indisleri).
            let blok8 = ti == 9 && tx.width().max(tx.height()) == 32;
            let esik: &[usize] = match tx {
                TxSize::Tx64x64 | TxSize::Rtx64x32 | TxSize::Rtx32x64 => {
                    &[10, 36, 78, 136, 210, 300, 406]
                }
                TxSize::Rtx16x64 => &[10, 36, 78, 151, 215, 279, 343],
                TxSize::Rtx64x16 => &[10, 36, 78],
                TxSize::Tx32x32 if blok8 => &[36, 136, 300],
                TxSize::Tx32x32 => &[10, 36, 78, 136, 210, 300, 406],
                TxSize::Rtx16x32 | TxSize::Rtx32x16 if blok8 => &[36, 151, 279],
                TxSize::Rtx16x32 => &[10, 36, 78, 151, 215, 279, 343],
                TxSize::Rtx32x16 => &[10, 36, 78],
                TxSize::Rtx8x32 | TxSize::Rtx32x8 if blok8 => &[43, 107, 171],
                TxSize::Rtx8x32 => &[10, 43, 75, 107, 139, 171, 203],
                TxSize::Rtx32x8 => &[10],
                TxSize::Tx16x16 if s1 || s2 => &[4, 8, 12],
                TxSize::Tx16x16 => &[10, 36, 78],
                TxSize::Rtx8x16 if s1 => &[4, 64, 96],
                TxSize::Rtx8x16 if s2 => &[4, 8, 12],
                TxSize::Rtx8x16 => &[10, 43, 75],
                TxSize::Rtx16x8 if s1 || s2 => &[4],
                TxSize::Rtx16x8 => &[10],
                TxSize::Rtx4x16 if s1 => &[16, 32, 48],
                TxSize::Rtx4x16 if s2 => &[4, 8, 12],
                TxSize::Rtx4x16 => &[13, 29, 45],
                TxSize::Tx8x8 if s1 || s2 => &[4],
                TxSize::Tx8x8 => &[10],
                TxSize::Rtx4x8 if s1 => &[16],
                TxSize::Rtx4x8 if s2 => &[4],
                TxSize::Rtx4x8 => &[13],
                _ => continue,
            };
            // Katsayılar en çok 32 × 32 (`coeff[x·sh + y]`, `sh = min(h, 32)`).
            let (w, h) = (tx.width(), tx.height());
            let sh = h.min(32);
            let n = w.min(32) * sh;
            for (m1, &e) in esik.iter().enumerate() {
                let m = m1 + 1;
                for tekrar in 0..3 {
                    let mut tam = [0i32; 1024];
                    for v in tam.iter_mut().take(n) {
                        *v = r.aralik(-1000, 1000) as i32;
                    }
                    let mut kesik = tam;
                    for (i, v) in kesik.iter_mut().take(n).enumerate() {
                        let (x, y) = (i / sh, i % sh);
                        if (blok8 && (x / 8).max(y / 8) >= m) || (!blok8 && y >= 4 * m) {
                            *v = 0;
                        }
                    }
                    let taban: Vec<u8> = (0..w * h)
                        .flat_map(|_| (r.aralik(0, 1023) as u16).to_le_bytes())
                        .collect();
                    let kos = |c: &[i32; 1024], eob: usize| {
                        let (mut d, mut c) = (taban.clone(), *c);
                        tn[tx.index()][ti](&mut d, 2 * w, &mut c, eob, tx, tt, BitDepth::Ten);
                        assert!(c[..n].iter().all(|&v| v == 0), "{tx:?}/{tt:?} eob={eob}");
                        d
                    };
                    assert_eq!(
                        kos(&tam, e - 1),
                        kos(&kesik, e - 1),
                        "{tx:?}/{tt:?} esik={e} tekrar={tekrar}: eşiğin altında grup okunmamalı"
                    );
                    assert_ne!(
                        kos(&tam, e),
                        kos(&kesik, e),
                        "{tx:?}/{tt:?} esik={e} tekrar={tekrar}: eşikte grup okunmalı"
                    );
                    sayac += 1;
                }
            }
        }
        // 16x16: 12 tür × 3 eşik; 8x16, 4x16: 16 tür × 3; 16x8, 8x8, 4x8: 16 tür × 1 (`eob_half`);
        // 32'lik aile `DCT_DCT` 7 + 7 + 3 + 7 + 1, `IDTX` 5 × 3; 64'lük aile 7 + 7 + 7 + 7 + 3;
        // her biri 3 tekrar.
        assert_eq!(
            sayac,
            (12 * 3 + 2 * 16 * 3 + 3 * 16 + 25 + 15 + 31) * 3,
            "sayaç {sayac}"
        );
    }

    /// 10 bpc asm düzenli yuvalarda `.4s` ilk geçiş doyurmalıdır (`sqadd` / `sqsub`, dav1d
    /// `itx16.S`): `IDTX`'te `coeff[0] = ±2^30` iken `2x` ve `2x + sqrdmulh` `int32` sınırını
    /// aşar. dav1d ARM asm (`itx_asm_oracle16`, on dört boyut) çıktısı: `+2^30`, `dst = 0` → ilk
    /// piksel `1023`, diğerleri `0`; `−2^30`, `dst = 1023` → ilk piksel `0`, diğerleri `1023`.
    /// Sarmalı toplamada işaret döner ve sonuç tersine çıkar.
    #[test]
    fn p53_itx10_ilk_gecis_doyurmali_asm_gibi() {
        let neon = DspDispatch::select(CpuFlags::detect());
        let tn = neon.for_bit_depth(BitDepth::Ten).itx().itxfm_add;
        let mut sayac = 0usize;
        for tx in [
            TxSize::Tx4x4,
            TxSize::Tx8x8,
            TxSize::Rtx4x8,
            TxSize::Rtx8x4,
            TxSize::Tx16x16,
            TxSize::Rtx16x8,
            TxSize::Rtx8x16,
            TxSize::Rtx16x4,
            TxSize::Rtx4x16,
            TxSize::Tx32x32,
            TxSize::Rtx16x32,
            TxSize::Rtx32x16,
            TxSize::Rtx8x32,
            TxSize::Rtx32x8,
        ] {
            assert!(i16_yuvasi(10, tx, TxType::Idtx), "{tx:?}");
            let (w, h) = (tx.width(), tx.height());
            for (c0, taban, ilk) in [(1i32 << 30, 0u16, 1023u16), (-(1i32 << 30), 1023, 0)] {
                let mut c = [0i32; 1024];
                c[0] = c0;
                let mut d: Vec<u8> = (0..w * h).flat_map(|_| taban.to_le_bytes()).collect();
                tn[tx.index()][TxType::Idtx.index()](
                    &mut d,
                    2 * w,
                    &mut c,
                    0,
                    tx,
                    TxType::Idtx,
                    BitDepth::Ten,
                );
                let px: Vec<u16> = d
                    .chunks(2)
                    .map(|b| u16::from_le_bytes([b[0], b[1]]))
                    .collect();
                assert_eq!(px[0], ilk, "{tx:?} c0={c0}");
                assert!(px[1..].iter().all(|&p| p == taban), "{tx:?} c0={c0}");
                assert!(c.iter().all(|&v| v == 0), "{tx:?} katsayı tamponu");
                sayac += 1;
            }
        }
        assert_eq!(sayac, 28);
    }

    #[test]
    fn p53_itx_c_oracle_small_bit_exact() {
        let _g = DEVRI_KILIT
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let neon = DspDispatch::select(CpuFlags::detect());
        let devir0 = itx_skaler_devir_sayisi();

        let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let small_dir = manifest.join("tests/fixtures/itx");
        let small_n = dogrula_c_oracle_kumesi(&small_dir, "small", &neon, false)
            .expect("tests/fixtures/itx small kümesi bulunmalı");
        assert_eq!(small_n, 2_808, "small kümesi 3 × 936 = 2 808 blok olmalı");
        assert_eq!(
            itx_skaler_devir_sayisi(),
            devir0,
            "small C oracle bloklarında skaler devir 0 olmalı"
        );
    }

    #[test]
    fn p53_itx_c_oracle_large_ve_extreme_bit_exact() {
        let _g = DEVRI_KILIT
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let neon = DspDispatch::select(CpuFlags::detect());
        let devir0 = itx_skaler_devir_sayisi();

        let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let cache_dir = std::env::var_os("ITX_ORACLE_DIR")
            .or_else(|| std::env::var_os("AV1OXIDE_ITX_ORACLE_DIR"))
            .map(PathBuf::from)
            .unwrap_or_else(|| manifest.join("../../.cache/itx-oracle"));

        let Some(large_n) = dogrula_c_oracle_kumesi(&cache_dir, "large", &neon, false) else {
            on_kosul::eksik(
                "itx_arm64::p53_itx_c_oracle_large_ve_extreme_bit_exact",
                Neden::OracleVerisiYok,
                "itx-large-{8,10,12}-{input,expect}.bin yok (.cache/itx-oracle)",
            );
            return;
        };
        assert_eq!(large_n, 468_000, "large kümesi 468 000 blok olmalı");

        let Some(ext_n) = dogrula_c_oracle_kumesi(&cache_dir, "extreme", &neon, true) else {
            on_kosul::eksik(
                "itx_arm64::p53_itx_c_oracle_large_ve_extreme_bit_exact",
                Neden::OracleVerisiYok,
                "itx-extreme-{8,10,12}-{input,expect}.bin yok (.cache/itx-oracle)",
            );
            return;
        };
        assert_eq!(ext_n, 468_000, "extreme kümesi 468 000 blok olmalı");

        assert_eq!(
            itx_skaler_devir_sayisi(),
            devir0,
            "large/extreme C oracle bloklarında skaler devir 0 olmalı"
        );
    }

    #[test]
    fn p53_itx_overread_probe_ve_sozlesme_disi_devir() {
        let _g = DEVRI_KILIT
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let neon = DspDispatch::select(CpuFlags::detect());
        let devir0 = itx_skaler_devir_sayisi();

        // 1) OverReadProbe: 468 yuvanın tamamında hem hedef satır sonu dolgusu hem de
        //    katsayı kuyruğu (`sw·sh..1024`) `0x00` vs `0xFF` dolgu deseniyle sınanır.
        for bd in [BitDepth::Eight, BitDepth::Ten, BitDepth::Twelve] {
            let bpp = if bd == BitDepth::Eight { 1 } else { 2 };
            let maskp = ((1u32 << bd.bits()) - 1) as u16;
            let tn = neon.for_bit_depth(bd).itx().itxfm_add;
            for (tx, tt) in hucreler() {
                let (w, h) = (tx.width(), tx.height());
                let (sw, sh) = (w.min(32), h.min(32));
                let eob = if tt == TxType::WhtWht { 0 } else { sw * sh - 1 };
                let fn_n = tn[tx.index()][tt.index()];
                let ds = w * bpp + 7 * bpp;
                let dlen = (h - 1) * ds + w * bpp;
                let probe = OverReadProbe::new(sw * sh * 4, 64, h * w * bpp);

                let sonuc = probe.run_pair(
                    &mut vec![0u8; h * w * bpp],
                    &mut vec![0u8; h * w * bpp],
                    |inp, out_px| {
                        let pad = inp[0];
                        let mut sb = SentinelBuffer::with_defaults(dlen);
                        sb.data_mut().fill(pad);
                        for y in 0..h {
                            for x in 0..w {
                                let v = (((x * 37 + y * 13 + 5) as u16) & maskp).to_le_bytes();
                                let o = y * ds + x * bpp;
                                if bpp == 1 {
                                    sb.data_mut()[o] = v[0];
                                } else {
                                    sb.data_mut()[o..o + 2].copy_from_slice(&v);
                                }
                            }
                        }
                        let mut coeff = [i32::from_le_bytes([pad; 4]); 1024];
                        let veri =
                            &inp[probe.data_offset()..probe.data_offset() + probe.data_len()];
                        for (i, slot) in coeff.iter_mut().take(sw * sh).enumerate() {
                            let raw = i16::from_le_bytes([veri[4 * i], veri[4 * i + 1]]);
                            *slot = i32::from(raw >> 2);
                        }
                        fn_n(sb.data_mut(), ds, &mut coeff, eob, tx, tt, bd);
                        sb.verify().expect("OverReadProbe sentinel");
                        for y in 0..h - 1 {
                            for b in w * bpp..ds {
                                assert_eq!(
                                    sb.data()[y * ds + b],
                                    pad,
                                    "stride dolgusu yazıldı: bd={bd:?} {tx:?}/{tt:?}"
                                );
                            }
                        }
                        for y in 0..h {
                            out_px[y * w * bpp..(y + 1) * w * bpp]
                                .copy_from_slice(&sb.data()[y * ds..y * ds + w * bpp]);
                        }
                    },
                );
                assert!(
                    sonuc.is_ok(),
                    "OverReadProbe fark yakaladı: bd={bd:?} {tx:?}/{tt:?} -> {sonuc:?}"
                );
            }
        }
        assert_eq!(
            itx_skaler_devir_sayisi(),
            devir0,
            "OverReadProbe sözleşme içi çağrılarında skaler devir 0 olmalı"
        );

        // 2) Sözleşme dışı girdilerde paniklemeden skaler devir sayacı artışı.
        for bd in [BitDepth::Eight, BitDepth::Ten, BitDepth::Twelve] {
            let bpp = if bd == BitDepth::Eight { 1 } else { 2 };
            let diger_bd = if bd == BitDepth::Eight {
                BitDepth::Ten
            } else {
                BitDepth::Eight
            };
            let f = neon.for_bit_depth(bd).itx().itxfm_add[TxSize::Tx8x8.index()]
                [TxType::DctDct.index()];
            let f_sk =
                ItxDsp::scalar_for(bd).itxfm_add[TxSize::Tx8x8.index()][TxType::DctDct.index()];
            let mut dst = vec![64u8; 8 * 8 * bpp];
            let mut dst_ref = dst.clone();
            let mut c = [0i32; 1024];
            c[0] = 120;
            let mut c_ref = c;

            // Yanlış BitDepth → skaler monomorfa devreder + sayaç +1.
            let d0 = itx_skaler_devir_sayisi();
            f(
                &mut dst,
                8 * bpp,
                &mut c,
                0,
                TxSize::Tx8x8,
                TxType::DctDct,
                diger_bd,
            );
            f_sk(
                &mut dst_ref,
                8 * bpp,
                &mut c_ref,
                0,
                TxSize::Tx8x8,
                TxType::DctDct,
                bd,
            );
            assert_eq!(itx_skaler_devir_sayisi(), d0 + 1);
            assert_eq!(dst, dst_ref);

            // eob >= sw * sh → sayaç +1, panik yok.
            let d1 = itx_skaler_devir_sayisi();
            f(
                &mut dst,
                8 * bpp,
                &mut c,
                64,
                TxSize::Tx8x8,
                TxType::DctDct,
                bd,
            );
            assert_eq!(itx_skaler_devir_sayisi(), d1 + 1);

            // Kısa stride → sayaç +1, panik yok.
            let d2 = itx_skaler_devir_sayisi();
            f(
                &mut dst,
                8 * bpp - 1,
                &mut c,
                0,
                TxSize::Tx8x8,
                TxType::DctDct,
                bd,
            );
            assert_eq!(itx_skaler_devir_sayisi(), d2 + 1);

            // Kısa dst → sayaç +1, panik yok.
            let mut kisa_dst = vec![0u8; 8 * 8 * bpp - 1];
            let d3 = itx_skaler_devir_sayisi();
            f(
                &mut kisa_dst,
                8 * bpp,
                &mut c,
                0,
                TxSize::Tx8x8,
                TxType::DctDct,
                bd,
            );
            assert_eq!(itx_skaler_devir_sayisi(), d3 + 1);

            // Kısa coeff (< 1024) → sayaç +1, panik yok.
            let mut kisa_c = [0i32; 512];
            let d4 = itx_skaler_devir_sayisi();
            f(
                &mut dst,
                8 * bpp,
                &mut kisa_c,
                0,
                TxSize::Tx8x8,
                TxType::DctDct,
                bd,
            );
            assert_eq!(itx_skaler_devir_sayisi(), d4 + 1);

            // Desteklenmeyen (Tx64x64, AdstAdst) → sayaç +1, panik yok.
            let mut dst64 = vec![0u8; 64 * 64 * bpp];
            let d5 = itx_skaler_devir_sayisi();
            f(
                &mut dst64,
                64 * bpp,
                &mut c,
                0,
                TxSize::Tx64x64,
                TxType::AdstAdst,
                bd,
            );
            assert_eq!(itx_skaler_devir_sayisi(), d5 + 1);
        }
    }
}
