//! LF AVX512ICL, AVX2 ve SSSE3 giriş işlevleri ile skaler yolun rastgele (düz bölgeli)
//! girdilerde bit düzeyinde eşitliği: 8/10/12 bpc, luma/kroma, h/v. Dikey kenar saklama
//! aralığı, geniş süzgeç satırları ve maske kodu dağılımı oracle dosyalarına
//! bağlı kalmadan her zaman denenir.

#![forbid(unsafe_code)]
#![allow(clippy::too_many_arguments)]

use av1oxide::cpu::{CpuFlags, CpuLevel};
use av1oxide::dsp::DspDispatch;
use av1oxide::dsp::lf::{LimLut, LoopFilterDsp};
use av1oxide::frame::BitDepth;

struct Rng(u64);
impl Rng {
    fn u32(&mut self) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 16) as u32
    }
}

fn lut(sharp: i32) -> LimLut {
    let mut l = LimLut::default();
    for level in 0..64i32 {
        let mut limit = level;
        if sharp > 0 {
            limit >>= (sharp + 3) >> 2;
            limit = limit.min(9 - sharp);
        }
        limit = limit.max(1);
        l.i[level as usize] = limit;
        l.e[level as usize] = 2 * (level + 2) + limit;
    }
    l.sharp = [
        ((sharp + 3) >> 2) as u8,
        if sharp != 0 { (9 - sharp) as u8 } else { 0xff },
    ];
    l
}

/// Sınanan yuva düzeyi.
#[derive(Clone, Copy)]
enum Duzey {
    Avx512,
    Avx2,
    Ssse3,
}

fn calistir(bd: BitDepth, bpc: u32) {
    calistir_duzey(bd, bpc, Duzey::Avx512);
}

fn calistir_duzey(bd: BitDepth, bpc: u32, duzey: Duzey) {
    let detected = CpuFlags::detect();
    let d = match duzey {
        Duzey::Avx512 => DspDispatch::select(detected),
        Duzey::Avx2 => DspDispatch::select(detected.intersection(CpuLevel::Avx2.allowed())),
        Duzey::Ssse3 => DspDispatch::select(detected.intersection(CpuLevel::Ssse3.allowed())),
    };
    let var = match duzey {
        Duzey::Avx512 => d.avx512icl_token().is_some(),
        Duzey::Avx2 => d.avx2_token().is_some(),
        Duzey::Ssse3 => d.ssse3_token().is_some(),
    };
    if !var {
        return;
    }
    let simd = *d.for_bit_depth(bd).lf();
    let skaler = LoopFilterDsp::scalar_for(bd);
    let bpp = if bpc == 8 { 1 } else { 2 };
    let maxv = (1u32 << bpc) - 1;
    let mut rng = Rng(0x1F2E_3D4C_5B6A_7988 ^ u64::from(bpc));
    for tur in 0..400 {
        for plane in 0..2usize {
            for dir in 0..2usize {
                let w4 = 18 + (rng.u32() % 30) as usize;
                let rows4 = 20 + (rng.u32() % 24) as usize;
                let y0 = (rng.u32() % 4) as usize;
                let count = (rows4 - y0 - 2).min(1 + (rng.u32() % 40) as usize);
                let stride = (w4 * 4 + 16) * bpp;
                let h_px = rows4 * 4 + 8;
                let mut px = vec![0u8; stride * h_px];
                // düz bölgeler + küçük gürültü: flat8/flat16 yolları çalışsın
                let set = |x: usize, y: usize, v: u32, px: &mut [u8]| {
                    let o = y * stride + x * bpp;
                    if bpp == 1 {
                        px[o] = v as u8;
                    } else {
                        px[o..o + 2].copy_from_slice(&(v as u16).to_le_bytes());
                    }
                };
                let wpx = stride / bpp;
                let amp = [1u32, 2, 3, 8, 255][(rng.u32() % 5) as usize] << (bpc - 8);
                let mut base = rng.u32() & maxv;
                for y in 0..h_px {
                    if rng.u32().is_multiple_of(16) {
                        base = rng.u32() & maxv;
                    }
                    for x in 0..wpx {
                        if x % 16 == 0 && rng.u32().is_multiple_of(4) {
                            base = rng.u32() & maxv;
                        }
                        let n = (rng.u32() % (amp.max(1) + 1)) as i64 - i64::from(amp / 2);
                        let v = (i64::from(base) + n).clamp(0, i64::from(maxv)) as u32;
                        set(x, y, v, &mut px);
                    }
                }
                let mut mask = vec![0u8; (y0 + count + 1) * w4];
                let mx = if plane == 0 { 4 } else { 3 };
                // Gerçek maskelerin değişmezi: geniş süzgeç kenarı kendi hizasındadır
                // (wd16 16 pikselde, wd8/wd6 8 pikselde hizalı ve düzlem kenarından
                // uzak); aksi girdiler dav1d'de oluşmaz, çekirdekler farklı davranabilir.
                for (i, m) in mask.iter_mut().enumerate() {
                    let pos = if dir == 0 { i % w4 } else { i / w4 };
                    let mut v = match rng.u32() % 6 {
                        0 | 1 => 0,
                        _ => (rng.u32() % mx) as u8,
                    };
                    if v == 3 && (pos % 4 != 0 || pos < 4) {
                        v = 2;
                    }
                    if v == 2 && (pos % 2 != 0 || pos < 2) {
                        v = 1;
                    }
                    *m = v;
                }
                let mut level = vec![[0u8; 4]; (y0 + count + 1) * w4];
                for l in level.iter_mut() {
                    for v in l.iter_mut() {
                        *v = if rng.u32().is_multiple_of(5) {
                            0
                        } else {
                            (rng.u32() % 64) as u8
                        };
                    }
                }
                let lvl_idx = if plane == 0 {
                    dir
                } else {
                    2 + (rng.u32() % 2) as usize
                };
                let l = lut((rng.u32() % 8) as i32);
                let mut a = px.clone();
                let mut b = px.clone();
                skaler.loop_filter_sb[plane][dir](
                    &mut a, stride, &mask, w4, &level, w4, lvl_idx, &l, w4, y0, count,
                );
                simd.loop_filter_sb[plane][dir](
                    &mut b, stride, &mask, w4, &level, w4, lvl_idx, &l, w4, y0, count,
                );
                if a != b {
                    let q = (0..a.len()).find(|&q| a[q] != b[q]).unwrap();
                    eprintln!(
                        "ilk fark bayt {q}: satir {} sutun {} skaler {} simd {} stride {stride}",
                        q / stride,
                        (q % stride) / bpp,
                        a[q],
                        b[q]
                    );
                }
                assert!(
                    a == b,
                    "bpc={bpc} plane={plane} dir={dir} tur={tur} w4={w4} y0={y0} count={count}"
                );
            }
        }
    }
}

#[test]
fn lf_avx512_rastgele_skaler_8bpc() {
    calistir(BitDepth::Eight, 8);
}

#[test]
fn lf_avx512_rastgele_skaler_10bpc() {
    calistir(BitDepth::Ten, 10);
}

#[test]
fn lf_avx512_rastgele_skaler_12bpc() {
    calistir(BitDepth::Twelve, 12);
}

#[test]
fn lf_avx2_rastgele_skaler_8bpc() {
    calistir_duzey(BitDepth::Eight, 8, Duzey::Avx2);
}

#[test]
fn lf_avx2_rastgele_skaler_10bpc() {
    calistir_duzey(BitDepth::Ten, 10, Duzey::Avx2);
}

#[test]
fn lf_avx2_rastgele_skaler_12bpc() {
    calistir_duzey(BitDepth::Twelve, 12, Duzey::Avx2);
}

#[test]
fn lf_ssse3_rastgele_skaler_8bpc() {
    calistir_duzey(BitDepth::Eight, 8, Duzey::Ssse3);
}

#[test]
fn lf_ssse3_rastgele_skaler_10bpc() {
    calistir_duzey(BitDepth::Ten, 10, Duzey::Ssse3);
}

#[test]
fn lf_ssse3_rastgele_skaler_12bpc() {
    calistir_duzey(BitDepth::Twelve, 12, Duzey::Ssse3);
}
