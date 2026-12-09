//! X-T — çözücünün doğrudan (işlev işaretçisiz, sözleşme denetimsiz) MC gövdeleri için
//! kapsamlı birim testi (yalnız `cfg(test)`).
//!
//! `put_dogrudan_icl` / `put_dogrudan_onayli` / `prep_dogrudan_*` (8 bpc), `put16_dogrudan_onayli`
//! / `prep16_dogrudan_onayli` (10/12 bpc) ve OBMC karışımının 8 bpc doğrudan gövdeleri
//! (`blend_h_onayli`, `blend_v_onayli`) yalnız `pub(crate)`'tir; dış `tests/` dizininden
//! çağrılamadıklarından yuva tablosu testleri onları örtmez (kopya kolları, `w`'ye göre dal
//! seçimi, `mx`/`my` sıfır kısa yolları burada ayrıca çalışır). Her gövde, sözleşmedeki her
//! `w` × çift `h` × 10 süzgeç birleşimi × `mx` 0..16 × `my` 0..16 için skalerle bit düzeyinde
//! karşılaştırılır; hedefte koruyucu bayt satır aralarında ve sonda bozulmamalıdır.

#![forbid(unsafe_code)]
#![allow(clippy::chunks_exact_to_as_chunks)]

use crate::cpu::CpuFlags;
use crate::dsp::DspDispatch;
use crate::dsp::mc::{Filter2d, MC_KUYRUK, McDsp};
use crate::frame::BitDepth;

const NOBETCI: u8 = 0xA5;
const NOBETCI16: i16 = 0x5A5A;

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

/// Piksel deseni (8 desen): rastgele ×4, `{0, max}`, hepsi `max`, dama, seyrek uç.
fn piksel(rng: &mut Rng, desen: usize, max: u16, i: usize) -> u16 {
    match desen {
        0..=3 => (rng.u64() >> 40) as u16 % (max + 1),
        4 => {
            if rng.u64() >> 63 == 0 {
                0
            } else {
                max
            }
        }
        5 => max,
        6 => {
            if i.is_multiple_of(2) {
                0
            } else {
                max
            }
        }
        _ => {
            if (rng.u64() >> 40).is_multiple_of(5) {
                max
            } else {
                0
            }
        }
    }
}

fn kaynak8(rng: &mut Rng, desen: usize, w: usize, h: usize, ss: usize) -> Vec<u8> {
    let n = (h + 6) * ss + w + 7 + MC_KUYRUK;
    (0..n).map(|i| piksel(rng, desen, 255, i) as u8).collect()
}

fn kaynak16(rng: &mut Rng, desen: usize, w: usize, h: usize, ss: usize, max: u16) -> Vec<u8> {
    let n = (h + 6) * ss + (w + 7) * 2 + MC_KUYRUK;
    let mut v = vec![0u8; n];
    for (i, p) in v.chunks_exact_mut(2).enumerate() {
        p.copy_from_slice(&piksel(rng, desen, max, i).to_le_bytes());
    }
    v
}

fn yukseklikler(w: usize) -> Vec<usize> {
    if w <= 32 {
        let mut v: Vec<usize> = (2..=40).step_by(2).collect();
        v.extend([48, 64]);
        v
    } else {
        vec![2, 4, 6, 10, 16]
    }
}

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

const GENISLIKLER: [usize; 7] = [2, 4, 8, 16, 32, 64, 128];

fn icl() -> Option<crate::cpu::Avx512IclToken> {
    DspDispatch::select(CpuFlags::detect()).avx512icl_token()
}

/// 8 bpc doğrudan `put`/`prep` (hem sözleşme denetimli `*_icl` hem denetimsiz `*_onayli`).
#[test]
fn dogrudan_put_prep_8bpc_skalerle_bit_exact() {
    let Some(t) = icl() else {
        return;
    };
    use super::mc::{
        prep_dogrudan_icl, prep_dogrudan_onayli, put_dogrudan_icl, put_dogrudan_onayli,
    };
    let sk = McDsp::scalar::<8>();
    let mut n = 0usize;
    for &w in &GENISLIKLER {
        for h in yukseklikler(w) {
            for f in Filter2d::ALL {
                let i = f.index();
                let mut rng = Rng(0x58d0_8000 ^ ((w * 1000 + h) as u64) << 8 ^ i as u64);
                for (k, &(mx, my)) in konumlar(h).iter().enumerate() {
                    let desen = (k / 16 + i + usize::from(my)) % 8;
                    let ss = w + 7 + [0usize, 1, 9, 64][(k + i) % 4];
                    let ds = w + [0usize, 1, 3, 32][(k / 3 + i) % 4];
                    let src = kaynak8(&mut rng, desen, w, h, ss);
                    let ctx =
                        format!("{f:?} {w}x{h} mx={mx} my={my} ss={ss} ds={ds} desen={desen}");
                    let dlen = (h - 1) * ds + w + 16;
                    let mut b = vec![NOBETCI; dlen];
                    (sk.mc[i])(&mut b, ds, &src, ss, w, h, mx, my, BitDepth::Eight, 255);
                    for onayli in [false, true] {
                        let mut d = vec![NOBETCI; dlen];
                        if onayli {
                            put_dogrudan_onayli(t, i, &mut d, ds, &src, ss, w, h, mx, my);
                        } else {
                            put_dogrudan_icl(t, i, &mut d, ds, &src, ss, w, h, mx, my);
                        }
                        assert_eq!(d, b, "put onayli={onayli} {ctx}");
                    }
                    let mut tb = vec![NOBETCI16; w * h + 16];
                    (sk.mct[i])(&mut tb, &src, ss, w, h, mx, my, BitDepth::Eight, 255);
                    for onayli in [false, true] {
                        let mut tt = vec![NOBETCI16; w * h + 16];
                        if onayli {
                            prep_dogrudan_onayli(t, i, &mut tt, &src, ss, w, h, mx, my);
                        } else {
                            prep_dogrudan_icl(t, i, &mut tt, &src, ss, w, h, mx, my);
                        }
                        assert_eq!(tt, tb, "prep onayli={onayli} {ctx}");
                    }
                    n += 4;
                }
            }
        }
    }
    std::println!("[X-T] 8 bpc doğrudan put/prep: {n} çağrı skalerle bit-exact");
}

/// 10/12 bpc doğrudan `put`/`prep` (`bitdepth_max` ayrı bağımsız değişken).
#[test]
fn dogrudan_put_prep_16bpc_skalerle_bit_exact() {
    let Some(t) = icl() else {
        return;
    };
    use super::mc16::{prep16_dogrudan_onayli, put16_dogrudan_onayli};
    let mut n = 0usize;
    for (bd, max, sk) in [
        (BitDepth::Ten, 1023u16, McDsp::scalar::<10>()),
        (BitDepth::Twelve, 4095u16, McDsp::scalar::<12>()),
    ] {
        for &w in &GENISLIKLER {
            for h in yukseklikler(w) {
                for f in Filter2d::ALL {
                    let i = f.index();
                    let mut rng =
                        Rng(0x58d0_1600 ^ ((w * 1000 + h) as u64) << 8 ^ i as u64 ^ u64::from(max));
                    for (k, &(mx, my)) in konumlar(h).iter().enumerate() {
                        let desen = (k / 16 + i + usize::from(my)) % 8;
                        let ss = (w + 7) * 2 + [0usize, 2, 8, 64][(k + i) % 4];
                        let ds = 2 * w + [0usize, 2, 6, 34][(k / 3 + i) % 4];
                        let src = kaynak16(&mut rng, desen, w, h, ss, max);
                        let ctx = format!(
                            "{bd:?} {f:?} {w}x{h} mx={mx} my={my} ss={ss} ds={ds} desen={desen}"
                        );
                        let dlen = (h - 1) * ds + 2 * w + 32;
                        let mut b = vec![NOBETCI; dlen];
                        (sk.mc[i])(&mut b, ds, &src, ss, w, h, mx, my, bd, max);
                        let mut d = vec![NOBETCI; dlen];
                        put16_dogrudan_onayli(t, i, &mut d, ds, &src, ss, w, h, mx, my, max);
                        assert_eq!(d, b, "put16 {ctx}");
                        let mut tb = vec![NOBETCI16; w * h + 16];
                        (sk.mct[i])(&mut tb, &src, ss, w, h, mx, my, bd, max);
                        let mut tt = vec![NOBETCI16; w * h + 16];
                        prep16_dogrudan_onayli(t, i, &mut tt, &src, ss, w, h, mx, my, max);
                        assert_eq!(tt, tb, "prep16 {ctx}");
                        n += 2;
                    }
                }
            }
        }
    }
    std::println!("[X-T] 10/12 bpc doğrudan put/prep: {n} çağrı skalerle bit-exact");
}

/// OBMC karışımının 8 bpc doğrudan gövdeleri: sözleşmedeki her şekil.
#[test]
fn dogrudan_blend_8bpc_skalerle_bit_exact() {
    let Some(t) = icl() else {
        return;
    };
    use super::mc_karisim::{blend_h_onayli, blend_v_onayli};
    let sk = McDsp::scalar::<8>();
    let mut rng = Rng(0x58d0_b1e8);
    let mut n = 0usize;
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
                for ds in [w, w + 5, w + 64] {
                    for desen in 0..8usize {
                        let tmp: Vec<u8> = (0..w * h)
                            .map(|i| piksel(&mut rng, (desen + 3) % 8, 255, i) as u8)
                            .collect();
                        let mut d0 = vec![NOBETCI; (h - 1) * ds + w + 16];
                        for y in 0..h {
                            for x in 0..w {
                                d0[y * ds + x] = piksel(&mut rng, desen, 255, x + y) as u8;
                            }
                        }
                        let (mut a, mut b) = (d0.clone(), d0);
                        if yatay {
                            blend_h_onayli(t, &mut a, ds, &tmp, w, h);
                            (sk.blend_h)(&mut b, ds, &tmp, w, h, BitDepth::Eight, 255);
                        } else {
                            blend_v_onayli(t, &mut a, ds, &tmp, w, h);
                            (sk.blend_v)(&mut b, ds, &tmp, w, h, BitDepth::Eight, 255);
                        }
                        assert_eq!(a, b, "yatay={yatay} {w}x{h} ds={ds} desen={desen}");
                        n += 1;
                    }
                }
                h *= 2;
            }
            w *= 2;
        }
    }
    std::println!("[X-T] 8 bpc doğrudan blend_h/blend_v: {n} çağrı skalerle bit-exact");
}
