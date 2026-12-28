//! dav1d bit maskeli (`Av1Filter`) giriş yolu: `LoopFilterDsp::run`.
//!
//! Rastgele sınıf ızgaralarından hem bayt maskesi (skaler çekirdek, referans) hem bit
//! maskesi (`LfMask`) kurulur; her ISA tablosunda (`skaler`, `ssse3`, `avx2`,
//! `avx512icl`) bit maskeli giriş, bayt maskeli skaler çekirdekle **bit düzeyinde aynı**
//! pikselleri üretmelidir. 8/10/12 bpc, luma/kroma (4:2:0), sütun/satır kenarları,
//! SB satırı benzeri (`y0`, `count`) pencereleri.

#![cfg_attr(
    not(target_arch = "x86_64"),
    allow(unused_imports, dead_code, unused_variables, unused_mut)
)]
#![forbid(unsafe_code)]
#![allow(clippy::needless_range_loop, clippy::too_many_arguments)]

use av1oxide::cpu::{CpuFlags, CpuLevel};
use av1oxide::dsp::DspDispatch;
use av1oxide::dsp::lf::{Av1Filter, LfMask, LoopFilterDsp, calc_eih};
use av1oxide::frame::BitDepth;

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

    fn aralik(&mut self, n: u64) -> u64 {
        (self.u64() >> 33) % n
    }
}

/// Sınıf ızgaralarından (0 = kenar yok, `k + 1` = sınıf `k`) bit maskeleri.
struct Maskeler {
    luma: Vec<Av1Filter>,
    kroma: Vec<Av1Filter>,
    /// `[yön]` luma / kroma bayt maskeleri.
    luma_bayt: [Vec<u8>; 2],
    kroma_bayt: [Vec<u8>; 2],
    nrx: usize,
}

/// Bir satır/sütun boyunca ardışık dönüşüm blokları (1/2/4/8/16 birim): her blok sınırında
/// iki bloğun küçüğüne göre sınıf (`yogun`: küçük blokları ağırlıklandırır). `0` = kenar yok.
fn kenar_dizisi(rng: &mut Rng, n: usize, kroma: bool, yogun: u64) -> Vec<u8> {
    let mut o = vec![0u8; n];
    let sinif = |w: usize| -> u8 {
        if kroma {
            u8::from(w >= 2)
        } else {
            match w {
                1 => 0,
                2 => 1,
                _ => 2,
            }
        }
    };
    let mut x = 0usize;
    let mut onceki = 1usize << rng.aralik(5);
    while x < n {
        let w = if rng.aralik(yogun + 1) == 0 {
            1
        } else {
            1usize << rng.aralik(5)
        };
        let w = if kroma { w.min(8) } else { w };
        o[x] = 1 + sinif(w).min(sinif(onceki));
        x += w;
        onceki = w;
    }
    o
}

fn maske_kur(rng: &mut Rng, w4: usize, h4: usize, yogun: u64, ssx: u32, ssy: u32) -> Maskeler {
    let (cw, ch) = (w4.div_ceil(1 << ssx), h4.div_ceil(1 << ssy));
    let (rw, rh) = (32usize >> ssx, 32usize >> ssy);
    let nrx = w4.div_ceil(32);
    let nry = h4.div_ceil(32);
    let mut luma = vec![Av1Filter::SIFIR; nrx * nry];
    let mut kroma = vec![Av1Filter::SIFIR; nrx * nry];
    let mut luma_bayt = [vec![0u8; w4 * h4], vec![0u8; w4 * h4]];
    let mut kroma_bayt = [vec![0u8; cw * ch], vec![0u8; cw * ch]];
    for dir in 0..2 {
        // luma: dir 0 -> her satır boyunca sütun kenarları; dir 1 -> her sütun boyunca satır kenarları.
        let (dis, ic) = if dir == 0 { (h4, w4) } else { (w4, h4) };
        for d in 0..dis {
            let dz = kenar_dizisi(rng, ic, false, yogun);
            for i in 0..ic {
                if dz[i] == 0 {
                    continue;
                }
                let (gx, gy) = if dir == 0 { (i, d) } else { (d, i) };
                let c = dz[i];
                luma_bayt[dir][gy * w4 + gx] = c;
                let r = &mut luma[(gy >> 5) * nrx + (gx >> 5)];
                let (pos, bit) = if dir == 0 {
                    (gx & 31, gy & 31)
                } else {
                    (gy & 31, gx & 31)
                };
                r.y[dir][usize::from(c - 1)][pos] |= 1 << bit;
            }
        }
        let (dis, ic) = if dir == 0 { (ch, cw) } else { (cw, ch) };
        for d in 0..dis {
            let dz = kenar_dizisi(rng, ic, true, yogun);
            for i in 0..ic {
                if dz[i] == 0 {
                    continue;
                }
                let (cx, cy) = if dir == 0 { (i, d) } else { (d, i) };
                let c = dz[i];
                kroma_bayt[dir][cy * cw + cx] = c;
                let r = &mut kroma[(cy / rh) * nrx + (cx / rw)];
                let (pos, bit) = if dir == 0 {
                    (cx % rw, cy % rh)
                } else {
                    (cy % rh, cx % rw)
                };
                r.uv[dir][usize::from(c - 1)][pos] |= 1 << bit;
            }
        }
    }
    Maskeler {
        luma,
        kroma,
        luma_bayt,
        kroma_bayt,
        nrx,
    }
}

fn tablolar() -> Vec<(&'static str, [LoopFilterDsp; 3])> {
    let detected = CpuFlags::detect().difference(CpuFlags::SLOW_GATHER);
    let mut out = Vec::new();
    for (ad, seviye) in [
        ("skaler", None),
        ("ssse3", Some(CpuLevel::Ssse3)),
        ("avx2", Some(CpuLevel::Avx2)),
        ("avx512icl", None),
    ] {
        let d = match (ad, seviye) {
            ("skaler", _) => DspDispatch::select(CpuFlags::from_dav1d_x86_bits(0)),
            ("avx512icl", _) => DspDispatch::select(detected),
            (_, Some(l)) => DspDispatch::select(detected.intersection(l.allowed())),
            _ => unreachable!(),
        };
        out.push((
            ad,
            [
                *d.for_bit_depth(BitDepth::Eight).lf(),
                *d.for_bit_depth(BitDepth::Ten).lf(),
                *d.for_bit_depth(BitDepth::Twelve).lf(),
            ],
        ));
    }
    out
}

#[test]
fn bit_maskeli_giris_bayt_maskeli_skalerle_ayni() {
    let tablolar = tablolar();
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    let (w4, h4) = (72usize, 70usize);
    for deneme in 0..64u64 {
        // Kroma düzeni: 4:2:0, 4:2:2, 4:4:4, 4:4:0.
        let (ssx, ssy) = [(1u32, 1u32), (1, 0), (0, 0), (0, 1)][(deneme / 4 % 4) as usize];
        let (cw, ch) = (w4.div_ceil(1 << ssx), h4.div_ceil(1 << ssy));
        for (bi, bpc) in [8u32, 10, 12].into_iter().enumerate() {
            let bpp = if bpc == 8 { 1 } else { 2 };
            let yogun = [1, 2, 3, 6][(deneme % 4) as usize];
            let m = maske_kur(&mut rng, w4, h4, yogun, ssx, ssy);
            // Seviye ızgarası: luma [y_dikey, y_yatay] baytları 0/1, kroma baytları 2/3
            // (kroma konumları luma ızgarasının sol üst köşesinde). Son on altı denemede aralık
            // dışı seviyeler de vardır: `level ≥ 64` kenarı hiçbir yolda süzülmez.
            let mut level = vec![[0u8; 4]; w4 * (h4 + 1)];
            for e in level.iter_mut() {
                for b in e.iter_mut() {
                    *b = if rng.aralik(5) == 0 {
                        0
                    } else if deneme >= 48 && rng.aralik(8) == 0 {
                        [64, 65, 80, 127, 128, 192, 255][rng.aralik(7) as usize]
                    } else {
                        1 + rng.aralik(63) as u8
                    };
                }
            }
            let lut = calc_eih((rng.aralik(8)) as u8);
            let stride = (w4 * 4 + 16) * bpp;
            let rows = h4 * 4 + 16;
            let mut dst0 = vec![0u8; stride * rows];
            let taban = 1i32 << (bpc - 1);
            let genlik = 1 + rng.aralik(6) as i32 * (1 << (bpc - 8));
            for px in 0..dst0.len() / bpp {
                let v = (taban + rng.aralik(2 * genlik as u64 + 1) as i32 - genlik)
                    .clamp(0, (1 << bpc) - 1);
                if bpp == 1 {
                    dst0[px] = v as u8;
                } else {
                    dst0[2 * px..2 * px + 2].copy_from_slice(&(v as u16).to_le_bytes());
                }
            }
            for plane in 0..2usize {
                for dir in 0..2usize {
                    let (wv, hv, mask_bayt, lvl_idx, maske) = if plane == 0 {
                        (w4, h4, &m.luma_bayt[dir], dir, LfMask::luma(&m.luma, m.nrx))
                    } else {
                        (
                            cw,
                            ch,
                            &m.kroma_bayt[dir],
                            2 + (deneme % 2) as usize,
                            LfMask::kroma(&m.kroma, m.nrx, ssx, ssy),
                        )
                    };
                    let birim = if plane == 0 { 16 } else { 16 >> ssy };
                    let mut y0 = 0usize;
                    while y0 < hv {
                        let count = (hv - y0).min(birim);
                        let mut ref_dst = dst0.clone();
                        let f = LoopFilterDsp::scalar_for(match bpc {
                            8 => BitDepth::Eight,
                            10 => BitDepth::Ten,
                            _ => BitDepth::Twelve,
                        })
                        .loop_filter_sb[plane][dir];
                        f(
                            &mut ref_dst,
                            stride,
                            mask_bayt,
                            wv,
                            &level,
                            w4,
                            lvl_idx,
                            &lut,
                            wv,
                            y0,
                            count,
                        );
                        for (ad, t) in &tablolar {
                            if *ad == "avx512icl"
                                && DspDispatch::select(
                                    CpuFlags::detect().difference(CpuFlags::SLOW_GATHER),
                                )
                                .avx512icl_token()
                                .is_some()
                            {
                                assert!(
                                    t[bi].bits.is_some(),
                                    "AVX512ICL bit maskeli yerel giriş kurulu olmalı"
                                );
                            }
                            if *ad == "avx2" || *ad == "ssse3" {
                                let flag = if *ad == "avx2" {
                                    CpuFlags::AVX2
                                } else {
                                    CpuFlags::SSSE3
                                };
                                if CpuFlags::detect().contains(flag) {
                                    assert!(
                                        t[bi].bits.is_some(),
                                        "{ad} bit maskeli yerel giriş kurulu olmalı"
                                    );
                                }
                            }
                            let mut bk = dst0.clone();
                            (t[bi].loop_filter_sb[plane][dir])(
                                &mut bk, stride, mask_bayt, wv, &level, w4, lvl_idx, &lut, wv, y0,
                                count,
                            );
                            let bayt_ayni = bk == ref_dst;
                            let mut got = dst0.clone();
                            t[bi].run(
                                plane, dir, &mut got, stride, maske, &level, w4, lvl_idx, &lut, wv,
                                y0, count,
                            );
                            assert!(
                                got == ref_dst,
                                "{ad} bpc={bpc} plane={plane} dir={dir} y0={y0} count={count} deneme={deneme} bayt_cekirdek_ayni={bayt_ayni}"
                            );
                        }
                        // Şerit (paralel işleme) yeniden tabanlaması: `y0` satırından başlayan, 3 birimlik
                        // bant; satır kenarlarında üstteki 2 satır bandın dışındadır (`skip`).
                        if y0 > 0 {
                            let cnt = (hv - y0).min(3 * birim);
                            let skip = if dir == 1 { 2 } else { 0 };
                            if cnt > skip {
                                let mut ref2 = dst0.clone();
                                let f = LoopFilterDsp::scalar_for(match bpc {
                                    8 => BitDepth::Eight,
                                    10 => BitDepth::Ten,
                                    _ => BitDepth::Twelve,
                                })
                                .loop_filter_sb[plane][dir];
                                f(
                                    &mut ref2,
                                    stride,
                                    mask_bayt,
                                    wv,
                                    &level,
                                    w4,
                                    lvl_idx,
                                    &lut,
                                    wv,
                                    y0 + skip,
                                    cnt - skip,
                                );
                                // Kroma bandı: dst satır birimi kroma 4×4 satırıdır (stride aynı).
                                let satir_px = 4 * stride;
                                for (ad, t) in &tablolar {
                                    let mut got = dst0.clone();
                                    t[bi].run(
                                        plane,
                                        dir,
                                        &mut got[y0 * satir_px..],
                                        stride,
                                        maske.tabanli(y0),
                                        &level[y0 * w4..],
                                        w4,
                                        lvl_idx,
                                        &lut,
                                        wv,
                                        skip,
                                        cnt - skip,
                                    );
                                    assert!(
                                        got == ref2,
                                        "şerit {ad} bpc={bpc} plane={plane} dir={dir} y0={y0} cnt={cnt} deneme={deneme}"
                                    );
                                }
                            }
                        }
                        y0 += birim;
                    }
                }
            }
        }
    }
}
