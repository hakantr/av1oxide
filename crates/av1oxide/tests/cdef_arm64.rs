//! P51 (`F5a` — `F5-CDEF`) `aarch64` NEON CDEF (`8 / 8` matris kaydı = `12` yuva:
//! `dir` + `fb[0..2]` @ `8 / 10 / 12` bpc) bit-birebir doğruluk, `SentinelBuffer` ve
//! `OverReadProbe` testleri.

#![forbid(unsafe_code)]

#[cfg(target_arch = "aarch64")]
#[path = "common/helpers.rs"]
mod common;

use av1oxide::cpu::{ArmCpuId, CpuFlags, CpuLevel};
use av1oxide::dsp::{ARM_ISA_CANDIDATES, DspDispatch};

#[cfg(target_arch = "aarch64")]
use av1oxide::dsp::cdef::{CdefBitDepth, CdefBlockSize, CdefEdgeFlags, CdefFilterParams};
#[cfg(target_arch = "aarch64")]
use av1oxide::frame::BitDepth;
#[cfg(target_arch = "aarch64")]
use common::sentinel::{OverReadProbe, SentinelBuffer};

#[test]
fn f5a_arm64_cdef_aday_ve_yetki_sozlesmesi() {
    let cdef_adaylar: Vec<_> = ARM_ISA_CANDIDATES
        .iter()
        .filter(|c| c.family == "cdef")
        .collect();
    assert_eq!(cdef_adaylar.len(), 12);
    for bd in [8u8, 10, 12] {
        for field in ["dir", "fb[0]", "fb[1]", "fb[2]"] {
            assert!(
                cdef_adaylar.iter().any(|c| c.bit_depth == bd
                    && c.field == field
                    && c.implementation == "neon"
                    && c.requires == CpuFlags::NEON
                    && c.default),
                "eksik ARM64 CDEF adayı: cdef/{field}@{bd}"
            );
        }
    }

    let arm_id = ArmCpuId {
        neon: true,
        dotprod: true,
        ..ArmCpuId::default()
    };
    assert_eq!(arm_id.flags().dav1d_arm_bits(), 0x03);
    assert_eq!(CpuLevel::from_name("neon"), Some(CpuLevel::Neon));
    assert_eq!(CpuLevel::from_name("dotprod"), Some(CpuLevel::Dotprod));

    let skaler = DspDispatch::select(CpuLevel::None.allowed());
    assert_eq!(skaler.assigned_count(), 0);
    assert!(skaler.neon_token().is_none());

    #[cfg(target_arch = "aarch64")]
    {
        let neon = DspDispatch::select(CpuFlags::detect());
        assert!(neon.neon_token().is_some());
        // P52: atanan yuva sayısı, `ARM_ISA_CANDIDATES`'teki farklı (aile, alan,
        // bit derinliği) yuvalarının sayısıdır (F5 aileleri eklendikçe büyür).
        let mut yuvalar: Vec<_> = ARM_ISA_CANDIDATES
            .iter()
            .map(|c| (c.family, c.field, c.bit_depth))
            .collect();
        yuvalar.sort_unstable();
        yuvalar.dedup();
        assert_eq!(neon.assigned_count(), yuvalar.len());
        for bd in [BitDepth::Eight, BitDepth::Ten, BitDepth::Twelve] {
            for field in ["dir", "fb[0]", "fb[1]", "fb[2]"] {
                assert_eq!(skaler.slot_implementation(bd, "cdef", field), "skaler");
                assert_eq!(neon.slot_implementation(bd, "cdef", field), "neon");
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[test]
fn f5a_cdef_dir_8_10_12bpc_neon_skaler_bit_exact_ve_overread() {
    let d_neon = DspDispatch::select(CpuFlags::detect());
    let d_skaler = DspDispatch::select(CpuFlags::NONE);

    // 8-bpc find_dir + OverReadProbe
    {
        let neon_fn = d_neon.for_bit_depth(BitDepth::Eight).cdef().dir;
        let skaler_fn = d_skaler.for_bit_depth(BitDepth::Eight).cdef().dir;
        for stride in [8usize, 16, 31] {
            let len = 7 * stride + 8;
            let probe = OverReadProbe::new(len, 64, 8);
            let off = probe.data_offset();
            let res = probe
                .run(|inp, out| {
                    let slice = &inp[off..off + len];
                    let r = neon_fn(slice, stride, CdefBitDepth::B8);
                    out[0..4].copy_from_slice(&u32::from(r.dir).to_le_bytes());
                    out[4..8].copy_from_slice(&r.var.to_le_bytes());
                })
                .expect("8-bpc cdef/dir OverReadProbe taşması");
            let payload = probe.payload();
            let ref_r = skaler_fn(&payload, stride, CdefBitDepth::B8);
            assert_eq!(
                u32::from_le_bytes([res[0], res[1], res[2], res[3]]) as u8,
                ref_r.dir
            );
            assert_eq!(
                u32::from_le_bytes([res[4], res[5], res[6], res[7]]),
                ref_r.var
            );
        }
    }

    // 10/12-bpc find_dir + OverReadProbe
    for (bd, cbd, max_val) in [
        (BitDepth::Ten, CdefBitDepth::B10, 1023u16),
        (BitDepth::Twelve, CdefBitDepth::B12, 4095u16),
    ] {
        let neon_fn = d_neon.for_bit_depth(bd).cdef().dir;
        let skaler_fn = d_skaler.for_bit_depth(bd).cdef().dir;
        for stride in [16usize, 32, 48] {
            let len = 7 * stride + 16;
            let mut buf = vec![0u8; len];
            for (i, chunk2) in buf.as_chunks_mut::<2>().0.iter_mut().enumerate() {
                let v = ((i as u32 * 251 + 73) % u32::from(max_val + 1)) as u16;
                *chunk2 = v.to_le_bytes();
            }
            let r_neon = neon_fn(&buf, stride, cbd);
            let r_skaler = skaler_fn(&buf, stride, cbd);
            assert_eq!(
                r_neon, r_skaler,
                "16-bpc cdef/dir farkı ({bd:?}, stride={stride})"
            );
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[test]
fn f5a_cdef_filter_8_10_12bpc_neon_skaler_bit_exact_ve_sentinel() {
    let d_neon = DspDispatch::select(CpuFlags::detect());
    let d_skaler = DspDispatch::select(CpuFlags::NONE);

    let sizes = [
        (0usize, CdefBlockSize::W8H8),
        (1usize, CdefBlockSize::W4H8),
        (2usize, CdefBlockSize::W4H4),
    ];

    for (bd, cbd, bpp, max_val) in [
        (BitDepth::Eight, CdefBitDepth::B8, 1usize, 255u16),
        (BitDepth::Ten, CdefBitDepth::B10, 2usize, 1023u16),
        (BitDepth::Twelve, CdefBitDepth::B12, 2usize, 4095u16),
    ] {
        for &(slot_idx, size) in &sizes {
            let neon_fn = d_neon.for_bit_depth(bd).cdef().fb[slot_idx];
            let skaler_fn = d_skaler.for_bit_depth(bd).cdef().fb[slot_idx];
            let w = size.w();
            let h = size.h();
            let stride = (w + 8) * bpp;
            let dst_len = (h - 1) * stride + (w + 2) * bpp;
            let left_len = 2 * h * bpp;
            let tb_len = stride + (w + 4) * bpp;

            let mut left = vec![0u8; left_len];
            let mut top = vec![0u8; tb_len];
            let mut bottom = vec![0u8; tb_len];
            let mut init_dst = vec![0u8; dst_len];

            for (i, b) in init_dst
                .iter_mut()
                .chain(left.iter_mut())
                .chain(top.iter_mut())
                .chain(bottom.iter_mut())
                .enumerate()
            {
                *b = ((i * 79 + 19) & 0xFF) as u8;
            }
            if bpp == 2 {
                for buf in [&mut init_dst, &mut left, &mut top, &mut bottom] {
                    for c2 in buf.as_chunks_mut::<2>().0 {
                        let v = u16::from_le_bytes(*c2) & max_val;
                        *c2 = v.to_le_bytes();
                    }
                }
            }

            for edge_bits in 0u8..16 {
                let edges = CdefEdgeFlags::from_bits(edge_bits).expect("geçerli kenar bayrağı");
                for dir in 0u8..8 {
                    let shift = cbd.min_8();
                    let params = CdefFilterParams {
                        pri_strength: 5 << shift,
                        sec_strength: 2 << shift,
                        dir,
                        damping: 4 + shift as u8,
                        size,
                        edges,
                        bit_depth: cbd,
                    };
                    let mut sb_neon = SentinelBuffer::with_defaults(dst_len);
                    let mut sb_skaler = SentinelBuffer::with_defaults(dst_len);
                    sb_neon.write_data(&init_dst);
                    sb_skaler.write_data(&init_dst);

                    neon_fn(sb_neon.data_mut(), stride, &left, &top, &bottom, params);
                    skaler_fn(sb_skaler.data_mut(), stride, &left, &top, &bottom, params);

                    sb_neon.verify().expect("NEON cdef filter sentinel ihlali");
                    sb_skaler
                        .verify()
                        .expect("skaler cdef filter sentinel ihlali");
                    assert_eq!(
                        sb_neon.data(),
                        sb_skaler.data(),
                        "cdef filter farkı: bd={bd:?} size={size:?} edges={edge_bits:#x} dir={dir}"
                    );
                }
            }
        }
    }
}

/// 8 bpc tüm süzgeç parametreleri: 3 boyut × 16 kenar × pri 0..=15 × sec {0, 1, 2, 4} ×
/// damping 2..=6 × 8 yön × 4 desen (tam aralık, düşük genlik, 0/255 uçları, düz + tek
/// sıçrama). NEON ↔ skaler bit-birebir; dst sentinel'li, sol / üst / alt dilimler tam boyda
/// (aşırı okuma dilim sınırında yakalanır).
#[cfg(target_arch = "aarch64")]
#[test]
fn cdef8_tum_parametreler_ve_desenler_neon_skaler_bit_exact() {
    let d_neon = DspDispatch::select(CpuFlags::detect());
    let d_skaler = DspDispatch::select(CpuFlags::NONE);
    let mut s = 0x5EED_CDEF_08B0_C4D4u64;
    let mut rnd = || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        s
    };
    let mut toplam = 0usize;
    for (slot, size) in [
        (0usize, CdefBlockSize::W8H8),
        (1, CdefBlockSize::W4H8),
        (2, CdefBlockSize::W4H4),
    ] {
        let neon_fn = d_neon.for_bit_depth(BitDepth::Eight).cdef().fb[slot];
        let skaler_fn = d_skaler.for_bit_depth(BitDepth::Eight).cdef().fb[slot];
        let (w, h) = (size.w(), size.h());
        let stride = w + 4;
        let dst_len = (h - 1) * stride + w + 2;
        let tb_len = stride + w + 4;
        for desen in 0..4u8 {
            let px = |r: u64| -> u8 {
                match desen {
                    0 => r as u8,
                    1 => 112u8.wrapping_add((r as u8) & 31),
                    2 => {
                        if r & 1 == 0 {
                            0
                        } else {
                            255
                        }
                    }
                    _ => {
                        if r & 31 == 0 {
                            (r >> 8) as u8
                        } else {
                            128
                        }
                    }
                }
            };
            for edge_bits in 0u8..16 {
                let edges = CdefEdgeFlags::from_bits(edge_bits).expect("geçerli kenar bayrağı");
                for pri in 0u8..16 {
                    for sec in [0u8, 1, 2, 4] {
                        for damping in 2u8..=6 {
                            for dir in 0u8..8 {
                                let left: Vec<u8> = (0..2 * h).map(|_| px(rnd())).collect();
                                let top: Vec<u8> = (0..tb_len).map(|_| px(rnd())).collect();
                                let bottom: Vec<u8> = (0..tb_len).map(|_| px(rnd())).collect();
                                let init: Vec<u8> = (0..dst_len).map(|_| px(rnd())).collect();
                                let params = CdefFilterParams {
                                    pri_strength: pri,
                                    sec_strength: sec,
                                    dir,
                                    damping,
                                    size,
                                    edges,
                                    bit_depth: CdefBitDepth::B8,
                                };
                                let mut a = SentinelBuffer::with_defaults(dst_len);
                                let mut b = SentinelBuffer::with_defaults(dst_len);
                                a.write_data(&init);
                                b.write_data(&init);
                                neon_fn(a.data_mut(), stride, &left, &top, &bottom, params);
                                skaler_fn(b.data_mut(), stride, &left, &top, &bottom, params);
                                a.verify().expect("NEON cdef sentinel ihlali");
                                assert_eq!(
                                    a.data(),
                                    b.data(),
                                    "cdef8 farkı: {size:?} kenar={edge_bits:#x} pri={pri} sec={sec} \
                                     damping={damping} dir={dir} desen={desen}"
                                );
                                toplam += 1;
                            }
                        }
                    }
                }
            }
        }
    }
    assert_eq!(toplam, 3 * 4 * 16 * 16 * 4 * 5 * 8);
}

/// Tam kenar hızlı yolunun sınırı: sözleşme dışı girişler (`damping = 7`, yuva / boyut
/// uyuşmazlığı, dar `stride`, bir bayt kısa sol / üst / alt / dst dilimi, 8 bpc yuvasına
/// 10 bpc parametresi, `dir = 8`) genel yola düşer.
/// NEON sonucu skalerle aynıdır; skaler panikliyorsa NEON da paniklemelidir.
#[cfg(target_arch = "aarch64")]
#[test]
fn cdef8_tam_kenar_sozlesme_disi_girisler_skalerle_ayni() {
    use std::panic::{AssertUnwindSafe, catch_unwind};
    let d_neon = DspDispatch::select(CpuFlags::detect());
    let d_skaler = DspDispatch::select(CpuFlags::NONE);
    let boyutlar = [
        CdefBlockSize::W8H8,
        CdefBlockSize::W4H8,
        CdefBlockSize::W4H4,
    ];
    let mut s = 0x00DD_BA11_u64;
    let mut rnd = move || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        s as u8
    };
    let onceki = std::panic::take_hook();
    std::panic::set_hook(Box::new(|_| {}));
    let mut paniksiz = 0usize;
    for slot in 0..3usize {
        for (b, &size) in boyutlar.iter().enumerate() {
            let (w, h) = (size.w(), size.h());
            // durum: 0 tam sözleşme (yuva ≠ boyut ise genel yol), 1 damping 7, 2 dar stride,
            // 3–6 bir bayt kısa sol / üst / alt / dst, 7 bit derinliği B10, 8 `dir = 8`.
            for durum in 0..9 {
                let stride = if durum == 2 { w + 3 } else { w + 4 };
                let kisa = |k: usize| usize::from(durum == k);
                let dst_len = (h - 1) * stride + w + 2 - kisa(6);
                let tb_len = stride + w + 4;
                let left: Vec<u8> = (0..2 * h - kisa(3)).map(|_| rnd()).collect();
                let top: Vec<u8> = (0..tb_len - kisa(4)).map(|_| rnd()).collect();
                let bottom: Vec<u8> = (0..tb_len - kisa(5)).map(|_| rnd()).collect();
                let init: Vec<u8> = (0..dst_len).map(|_| rnd()).collect();
                let params = CdefFilterParams {
                    pri_strength: 9,
                    sec_strength: 2,
                    dir: if durum == 8 { 8 } else { 3 },
                    damping: if durum == 1 { 7 } else { 5 },
                    size,
                    edges: CdefEdgeFlags::ALL,
                    bit_depth: if durum == 7 {
                        CdefBitDepth::B10
                    } else {
                        CdefBitDepth::B8
                    },
                };
                let calistir = |d: &DspDispatch| {
                    let f = d.for_bit_depth(BitDepth::Eight).cdef().fb[slot];
                    let mut v = init.clone();
                    catch_unwind(AssertUnwindSafe(|| {
                        f(&mut v, stride, &left, &top, &bottom, params);
                    }))
                    .map(|()| v)
                };
                let (a, k) = (calistir(&d_neon), calistir(&d_skaler));
                assert_eq!(
                    a.as_ref().ok(),
                    k.as_ref().ok(),
                    "yuva={slot} boyut={b} durum={durum}: NEON ile skaler ayrıştı"
                );
                paniksiz += usize::from(k.is_ok());
            }
        }
    }
    std::panic::set_hook(onceki);
    assert!(
        paniksiz >= 9 * 3,
        "sözleşme içi / genel yol durumları koşulmalı"
    );
}

/// 10 / 12 bpc tüm süzgeç parametreleri: 3 boyut × 16 kenar × pri `0..=15 << s` ×
/// sec `{0, 1, 2, 4} << s` × damping `2 + s..=6 + s` × 8 yön × 3 desen (tam aralık, düşük
/// genlik, 0 / en büyük uçları); `s = bpc − 8`. NEON ↔ skaler bit-birebir, dst sentinel'li.
#[cfg(target_arch = "aarch64")]
#[test]
fn cdef16_tum_parametreler_ve_desenler_neon_skaler_bit_exact() {
    let d_neon = DspDispatch::select(CpuFlags::detect());
    let d_skaler = DspDispatch::select(CpuFlags::NONE);
    let mut s = 0x5EED_CDEF_16B0_C4D4u64;
    let mut rnd = || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        s
    };
    let mut toplam = 0usize;
    for (bd, cbd, en_buyuk) in [
        (BitDepth::Ten, CdefBitDepth::B10, 1023u16),
        (BitDepth::Twelve, CdefBitDepth::B12, 4095u16),
    ] {
        let kay = cbd.min_8();
        for (slot, size) in [
            (0usize, CdefBlockSize::W8H8),
            (1, CdefBlockSize::W4H8),
            (2, CdefBlockSize::W4H4),
        ] {
            let neon_fn = d_neon.for_bit_depth(bd).cdef().fb[slot];
            let skaler_fn = d_skaler.for_bit_depth(bd).cdef().fb[slot];
            let (w, h) = (size.w(), size.h());
            let stride = (w + 4) * 2;
            let dst_len = (h - 1) * stride + (w + 2) * 2;
            let tb_len = stride + (w + 4) * 2;
            for desen in 0..3u8 {
                let px = |r: u64| -> u16 {
                    match desen {
                        0 => (r as u16) & en_buyuk,
                        1 => (en_buyuk / 2 - 16) + ((r as u16) & 31),
                        _ => {
                            if r & 1 == 0 {
                                0
                            } else {
                                en_buyuk
                            }
                        }
                    }
                };
                let mut uret = |n: usize| -> Vec<u8> {
                    (0..n / 2).flat_map(|_| px(rnd()).to_le_bytes()).collect()
                };
                for edge_bits in 0u8..16 {
                    let edges = CdefEdgeFlags::from_bits(edge_bits).expect("geçerli kenar bayrağı");
                    for pri in 0u8..16 {
                        for sec in [0u8, 1, 2, 4] {
                            for damping in 2u8..=6 {
                                for dir in 0u8..8 {
                                    let left = uret(2 * h * 2);
                                    let top = uret(tb_len);
                                    let bottom = uret(tb_len);
                                    let init = uret(dst_len);
                                    let params = CdefFilterParams {
                                        pri_strength: pri << kay,
                                        sec_strength: sec << kay,
                                        dir,
                                        damping: damping + kay as u8,
                                        size,
                                        edges,
                                        bit_depth: cbd,
                                    };
                                    let mut a = SentinelBuffer::with_defaults(dst_len);
                                    let mut b = SentinelBuffer::with_defaults(dst_len);
                                    a.write_data(&init);
                                    b.write_data(&init);
                                    neon_fn(a.data_mut(), stride, &left, &top, &bottom, params);
                                    skaler_fn(b.data_mut(), stride, &left, &top, &bottom, params);
                                    a.verify().expect("NEON cdef16 sentinel ihlali");
                                    assert_eq!(
                                        a.data(),
                                        b.data(),
                                        "cdef16 farkı: {cbd:?} {size:?} kenar={edge_bits:#x} pri={pri} \
                                         sec={sec} damping={damping} dir={dir} desen={desen}"
                                    );
                                    toplam += 1;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    assert_eq!(toplam, 2 * 3 * 3 * 16 * 16 * 4 * 5 * 8);
}
