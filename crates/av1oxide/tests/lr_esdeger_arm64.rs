//! LR NEON ↔ skaler eşdeğerliği (ARM LR çalışması): uç süzgeç katsayıları, uç piksel desenleri
//! (hepsi 0, hepsi en büyük, dama, sütun şeridi, rastgele), 16 kenar birleşimi, dar / geniş `w`,
//! 8 / 10 / 12 bpc, beş çekirdek (`wiener` 7 / 5, `sgr` 5x5 / 3x3 / karma, 16 `sgr` parametresi).
//! Tamponlar bellek sözleşmesinin en dar hâlindedir (son satır `w + reach` piksel).

#![cfg_attr(
    not(target_arch = "aarch64"),
    allow(unused_imports, dead_code, unused_variables, unused_mut)
)]
#![forbid(unsafe_code)]

use av1oxide::cpu::CpuFlags;
use av1oxide::dsp::DspDispatch;
use av1oxide::dsp::lr::{LrBitDepth, LrDsp, LrEdgeFlags, LrFilterFn, LrParams};
use av1oxide::dsp::lr_tables::SGR_PARAMS;
use av1oxide::frame::BitDepth;

fn sm64(s: &mut u64) -> u64 {
    *s = s.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *s;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// Desen: 0 hepsi 0, 1 hepsi en büyük, 2 dama (piksel), 3 dama (4x4 blok), 4 sütun şeridi
/// (0 / en büyük, 1 piksel), 5 rastgele, 6 en büyük zeminde tek 0 sütun (7'de bir), 7 tersi.
/// 6 / 7, 8 bpc 16 bit yatay toplamın uç değerlerini (`a = 0`, `b_k = 510` ve tersi) üretir.
fn desen(d: u8, x: i32, y: i32, r: u64, max: i32) -> i32 {
    match d {
        0 => 0,
        1 => max,
        2 => {
            if (x + y) & 1 != 0 {
                max
            } else {
                0
            }
        }
        3 => {
            if ((x >> 2) + (y >> 2)) & 1 != 0 {
                max
            } else {
                0
            }
        }
        4 => {
            if x & 1 != 0 {
                max
            } else {
                0
            }
        }
        6 => {
            if x.rem_euclid(7) == 3 {
                0
            } else {
                max
            }
        }
        7 => {
            if x.rem_euclid(7) == 3 {
                max
            } else {
                0
            }
        }
        _ => ((r >> 32) % (max as u64 + 1)) as i32,
    }
}

fn yaz(buf: &mut [u8], off: usize, bpp: usize, v: i32) {
    buf[off] = v as u8;
    if bpp == 2 {
        buf[off + 1] = (v >> 8) as u8;
    }
}

struct Durum {
    dst: Vec<u8>,
    left: Vec<u8>,
    lpf: Vec<u8>,
    stride: usize,
    lpf_stride: usize,
    lpf_x: usize,
}

/// Sözleşmenin en dar tamponları: `dst_len = (h - 1) * stride + (w + right) * bpp`.
fn kur(bpc: u32, d: u8, w: usize, h: usize, reach: usize, edges: LrEdgeFlags, tohum: u64) -> Durum {
    let bpp = if bpc == 8 { 1 } else { 2 };
    let max = (1i32 << bpc) - 1;
    let right = if edges.contains(LrEdgeFlags::HAVE_RIGHT) {
        reach
    } else {
        0
    };
    let sp = w + right + 5;
    let stride = sp * bpp;
    let mut s = tohum;
    let mut dst = vec![0u8; (h - 1) * stride + (w + right) * bpp];
    for y in 0..h {
        for x in 0..sp {
            let off = (y * sp + x) * bpp;
            if off + bpp <= dst.len() {
                let r = sm64(&mut s);
                yaz(&mut dst, off, bpp, desen(d, x as i32, y as i32, r, max));
            }
        }
    }
    let mut left = vec![0u8; h * 4 * bpp];
    for y in 0..h {
        for k in 0..4 {
            let r = sm64(&mut s);
            yaz(
                &mut left,
                (y * 4 + k) * bpp,
                bpp,
                desen(d, k as i32 - 4, y as i32, r, max),
            );
        }
    }
    let lpf_x = 3;
    let lsp = lpf_x + w + right;
    let mut lpf = vec![0u8; 8 * lsp * bpp];
    for row in 0..8 {
        let ly = if row < 2 {
            row as i32 - 2
        } else {
            h as i32 + row as i32 - 6
        };
        for x in 0..lsp {
            let r = sm64(&mut s);
            yaz(
                &mut lpf,
                (row * lsp + x) * bpp,
                bpp,
                desen(d, x as i32 - 3, ly, r, max),
            );
        }
    }
    Durum {
        dst,
        left,
        lpf,
        stride,
        lpf_stride: lsp * bpp,
        lpf_x,
    }
}

fn kosu(
    f: LrFilterFn,
    u: &Durum,
    w: usize,
    h: usize,
    p: &LrParams,
    e: LrEdgeFlags,
    bd: LrBitDepth,
) -> Vec<u8> {
    let mut dst = u.dst.clone();
    f(
        &mut dst,
        u.stride,
        &u.left,
        &u.lpf,
        u.lpf_stride,
        u.lpf_x,
        w,
        h,
        p,
        e,
        bd,
    );
    dst
}

// 64 / 65: dar birim kapasite kopyasının (`w <= 64`, satır `64 + 16`) sınırı; 80: kopya daha
// geniş birimde seçilirse yetmediği bir genişlik (73 ..).
const GENISLIK: [usize; 27] = [
    1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 13, 15, 16, 17, 23, 24, 26, 27, 31, 40, 43, 63, 64, 65, 80, 255,
    384,
];
const YUKSEKLIK: [usize; 6] = [1, 2, 3, 4, 9, 64];

fn bd_of(bpc: u32) -> (BitDepth, LrBitDepth) {
    match bpc {
        10 => (BitDepth::Ten, LrBitDepth::B10),
        12 => (BitDepth::Twelve, LrBitDepth::B12),
        _ => (BitDepth::Eight, LrBitDepth::B8),
    }
}

/// Uç Wiener katsayıları (AV1 aralığı: `f0 ∈ [-5, 10]`, `f1 ∈ [-23, 8]`, `f2 ∈ [-17, 46]`);
/// merkez dav1d `lr_stripe` kuralıyla (yatay `-2Σ`, 8 bpc dışı `+128`; dikey `128 - 2Σ`).
fn wiener_suzgec(bpc: u32, bes: bool, kh: usize, kv: usize) -> [[i16; 8]; 2] {
    let uc = |k: usize| -> [i16; 3] {
        [
            if bes {
                0
            } else if k & 1 != 0 {
                10
            } else {
                -5
            },
            if k & 2 != 0 { 8 } else { -23 },
            if k & 4 != 0 { 46 } else { -17 },
        ]
    };
    let mut f = [[0i16; 8]; 2];
    for (i, k) in [kh, kv].into_iter().enumerate() {
        let t = uc(k);
        f[i][0] = t[0];
        f[i][6] = t[0];
        f[i][1] = t[1];
        f[i][5] = t[1];
        f[i][2] = t[2];
        f[i][4] = t[2];
        let s = t[0] + t[1] + t[2];
        f[i][3] = if i == 0 {
            -2 * s + if bpc == 8 { 0 } else { 128 }
        } else {
            128 - 2 * s
        };
    }
    f
}

#[cfg(target_arch = "aarch64")]
fn tara(cekirdek: impl Fn(&LrDsp) -> LrFilterFn, reach: usize, params: &[LrParams], bpcs: &[u32]) {
    let neon = DspDispatch::select(CpuFlags::detect());
    let mut n = 0usize;
    for &bpc in bpcs {
        let (bd, lbd) = bd_of(bpc);
        let fn_neon = cekirdek(neon.for_bit_depth(bd).lr());
        let fn_sk = cekirdek(&LrDsp::scalar_for(lbd));
        for (pi, p) in params.iter().enumerate() {
            for e in 0..16u8 {
                let edges = LrEdgeFlags::from_bits(e);
                for (wi, &w) in GENISLIK.iter().enumerate() {
                    let h = YUKSEKLIK[(wi + pi + usize::from(e)) % YUKSEKLIK.len()];
                    for d in 0..8u8 {
                        let tohum = (u64::from(bpc) << 40)
                            ^ ((pi as u64) << 24)
                            ^ (u64::from(e) << 16)
                            ^ ((w as u64) << 4)
                            ^ u64::from(d);
                        let u = kur(bpc, d, w, h, reach, edges, tohum);
                        let a = kosu(fn_sk, &u, w, h, p, edges, lbd);
                        let b = kosu(fn_neon, &u, w, h, p, edges, lbd);
                        assert!(
                            a == b,
                            "NEON ≠ skaler: bpc {bpc} param {pi} {p:?} kenar {e:04b} w {w} h {h} desen {d}"
                        );
                        n += 1;
                    }
                }
            }
        }
    }
    assert!(n > 0);
}

/// Tek test (skaler devir sayacı süreç geneli; koşut testler sayacı karıştırmasın):
/// Wiener + SGR sözleşme içi taramada devir olmamalı; ardından kural dışı Wiener katsayıları
/// (simetrisiz / aralık dışı / `Σf` bozuk) skalere devretmeli ve yine skalerle aynı olmalı.
#[cfg(target_arch = "aarch64")]
#[test]
fn lr_uc_katsayi_ve_desen_neon_skalerle_ayni() {
    wiener_uc_katsayi();
    sgr_uc_agirlik();
    assert_eq!(
        av1oxide::dsp::lr::lr_skaler_devir_sayisi(),
        0,
        "NEON girişi skalere devretti (sözleşme içi girdide)"
    );
    wiener_kural_disi();
    assert!(av1oxide::dsp::lr::lr_skaler_devir_sayisi() > 0);
}

#[cfg(target_arch = "aarch64")]
fn wiener_kural_disi() {
    for (tap, bes) in [(0usize, false), (1usize, true)] {
        for bpc in [8u32, 10, 12] {
            let mut params = Vec::new();
            // Yatay simetrisiz.
            let mut f = wiener_suzgec(bpc, bes, 7, 0);
            f[0][1] += 1;
            f[0][3] -= 1;
            params.push(LrParams::Wiener { filter: f });
            // 8 bpc: 16 bit yatay toplamın yalnız üst ucu taşar (f2 = 66, merkez -128:
            // `510·84 > 2^15`, alt uç `-255·128` sınır içinde).
            let mut f = wiener_suzgec(bpc, bes, 7, 7);
            f[0][2] += 20;
            f[0][4] += 20;
            params.push(LrParams::Wiener { filter: f });
            // 8 bpc: yalnız alt uç merkez katsayıdan taşar (merkez -200: `-255·200 < -2^15`).
            let mut f = wiener_suzgec(bpc, bes, 7, 7);
            f[0][3] = -200;
            params.push(LrParams::Wiener { filter: f });
            // 8 bpc: dikey Σf ≠ 128 (halka kayması sadeleşmez).
            let mut f = wiener_suzgec(bpc, bes, 2, 5);
            f[1][3] += 2;
            params.push(LrParams::Wiener { filter: f });
            // 8 bpc: dikey simetrisiz.
            let mut f = wiener_suzgec(bpc, bes, 4, 1);
            f[1][2] += 1;
            f[1][4] -= 1;
            f[1][5] += 3;
            f[1][1] -= 3;
            params.push(LrParams::Wiener { filter: f });
            tara(move |d| d.wiener[tap], 3, &params, &[bpc]);
        }
    }
}

#[cfg(target_arch = "aarch64")]
fn wiener_uc_katsayi() {
    for (tap, bes) in [(0usize, false), (1usize, true)] {
        for bpc in [8u32, 10, 12] {
            let params: Vec<LrParams> = (0..8)
                .map(|k| LrParams::Wiener {
                    filter: wiener_suzgec(bpc, bes, k, (k * 5 + 3) & 7),
                })
                .collect();
            tara(move |d| d.wiener[tap], 3, &params, &[bpc]);
        }
    }
}

#[cfg(target_arch = "aarch64")]
fn sgr_uc_agirlik() {
    // sgr_weights[0] ∈ [-96, 31], [1] ∈ [-32, 95]; w1 = 128 - (w0 + sgr_weights[1]).
    let agirlik = [(-96i32, -32i32), (31, 95), (-96, 95), (31, -32), (0, 0)];
    for (idx, sp) in SGR_PARAMS.iter().enumerate() {
        let (s0, s1) = (u32::from(sp[0]), u32::from(sp[1]));
        let cek = if s0 != 0 && s1 != 0 {
            2
        } else if s0 != 0 {
            0
        } else {
            1
        };
        let reach = if cek == 1 { 2 } else { 3 };
        let params: Vec<LrParams> = agirlik
            .iter()
            .map(|&(a, b)| {
                let w0 = if s0 != 0 { a } else { 0 };
                let r1 = if s1 != 0 { b } else { 95 };
                LrParams::Sgr {
                    s0,
                    s1,
                    w0,
                    w1: 128 - (w0 + r1),
                }
            })
            .collect();
        // Parametre başına tam tarama pahalı: her sgr_idx'te iki ağırlık (dönüşümlü).
        let sec: Vec<LrParams> = params
            .iter()
            .enumerate()
            .filter(|(i, _)| (i + idx) % 2 == 0 || *i == 4)
            .map(|(_, p)| *p)
            .collect();
        tara(move |d| d.sgr[cek], reach, &sec, &[8, 10, 12]);
    }
}
