//! A alanı (MC, aşama 2) — 8 bpc AVX512ICL **yalnız-yatay** (`w` = 8, 16: VNNI çekirdeği)
//! ve **yalnız-dikey** (`w` = 16: `vpermb` çekirdeği) yolları: skalerle bit düzeyinde
//! karşılaştırma, doyum (0/255 desenleri), tüm alt piksel konumları ve filtre türleri,
//! hedef/`prep` ötesinde nöbetçi.

#![cfg_attr(
    not(target_arch = "x86_64"),
    allow(unused_imports, dead_code, unused_variables)
)]
#![forbid(unsafe_code)]

#[path = "common/helpers.rs"]
mod common;

use av1oxide::dsp::mc::{Filter2d, MC_KUYRUK, McDsp};
use av1oxide::frame::BitDepth;
use common::on_kosul::{self, Neden};

const NOBETCI: u8 = 0xA5;
const NOBETCI16: i16 = 0x5A5A;

struct Rng(u64);

impl Rng {
    fn byte(&mut self) -> u8 {
        let mut s = self.0;
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        self.0 = s;
        (s.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 32) as u8
    }
}

fn kaynak(rng: &mut Rng, desen: u8, w: usize, h: usize, ss: usize) -> Vec<u8> {
    let n = (h + 6) * ss + w + 7 + MC_KUYRUK;
    (0..n)
        .map(|i| {
            let (r, c) = (i / ss, i % ss);
            match desen {
                0 => rng.byte(),
                1 => 0,
                2 => 255,
                // Satır ve sütunda 0/255 dönüşümlü: filtre doyumunu zorlar.
                3 => {
                    if (r + c) % 2 == 0 {
                        0
                    } else {
                        255
                    }
                }
                _ => {
                    if c % 3 == 0 {
                        255
                    } else {
                        0
                    }
                }
            }
        })
        .collect()
}

#[test]
fn a2_yalniz_yatay_ve_dikey_avx512_skalerle_bit_exact() {
    #[cfg(target_arch = "x86_64")]
    let Some(t) =
        av1oxide::dsp::DspDispatch::select(av1oxide::cpu::CpuFlags::detect()).avx512icl_token()
    else {
        on_kosul::eksik(
            "mc_yatay_dikey_avx512",
            Neden::isa(),
            "8 bpc AVX512ICL MC gövdeleri AVX512ICL ister",
        );
        return;
    };
    #[cfg(not(target_arch = "x86_64"))]
    {
        on_kosul::eksik("mc_yatay_dikey_avx512", Neden::isa(), "x86_64 gerekir");
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        use av1oxide::dsp::x86::mc_avx512::{prep_fn, put_fn};
        let skaler = McDsp::scalar::<8>();
        let mut rng = Rng(0xA2_5EED);
        let mut n = 0usize;
        for f in Filter2d::ALL {
            let i = f.index();
            let (put, prep) = (put_fn(t, f), prep_fn(t, f));
            for (w, hler) in [
                (8usize, &[2usize, 4, 6, 8, 16, 32][..]),
                (16, &[2, 4, 6, 8, 12, 16, 24, 32, 64][..]),
            ] {
                for &h in hler {
                    for yon in 0..2 {
                        for m in 1..16u8 {
                            let (mx, my) = if yon == 0 { (m, 0) } else { (0, m) };
                            for desen in 0..5u8 {
                                let ss = w + 7 + [0usize, 9][usize::from(desen) % 2];
                                let ds = w + [0usize, 5][usize::from(m) % 2];
                                let src = kaynak(&mut rng, desen, w, h, ss);
                                let ctx = format!(
                                    "{f:?} {w}x{h} mx={mx} my={my} ss={ss} ds={ds} desen={desen}"
                                );
                                let dlen = (h - 1) * ds + w + 16;
                                let mut b = vec![NOBETCI; dlen];
                                (skaler.mc[i])(
                                    &mut b,
                                    ds,
                                    &src,
                                    ss,
                                    w,
                                    h,
                                    mx,
                                    my,
                                    BitDepth::Eight,
                                    255,
                                );
                                let mut d = vec![NOBETCI; dlen];
                                put(&mut d, ds, &src, ss, w, h, mx, my, BitDepth::Eight, 255);
                                assert_eq!(d, b, "put {ctx}");
                                let mut tb = vec![NOBETCI16; w * h + 16];
                                (skaler.mct[i])(
                                    &mut tb,
                                    &src,
                                    ss,
                                    w,
                                    h,
                                    mx,
                                    my,
                                    BitDepth::Eight,
                                    255,
                                );
                                let mut tt = vec![NOBETCI16; w * h + 16];
                                prep(&mut tt, &src, ss, w, h, mx, my, BitDepth::Eight, 255);
                                assert_eq!(tt, tb, "prep {ctx}");
                                n += 2;
                            }
                        }
                    }
                }
            }
        }
        println!("[A2] yalnız yatay/dikey AVX512ICL: {n} çağrı skalerle bit-exact");
    }
}
