//! Alan O — 8 bpc kare başına `i8` tahıl yolu (`Fg8Dsp`: `uret` + `fgy` + `fguv[3]`) skalerle
//! bit düzeyinde aynı olmalı. Mimariden bağımsızdır: ana makinenin `DspDispatch` tablosundaki
//! `fg8` yuvalarını (x86_64 AVX512ICL ve AVX2, aarch64 NEON, wasm32 simd128) sınar; yuva yoksa ön koşul
//! ilkesiyle atlanır.
//!
//! - **`uret`:** her satırın ilk 80 sütunu `i16` tablonun `i8` karşılığıdır.
//! - **Eşitlik:** `pw` küçük (8'in altı), 8/16/32 sınırları, çok bloklu kenar sütunları (blok sınırı
//!   örtüşmesi), geniş düzlem (`pw ≥ 2048`, 4096 civarı) × `bh` × `row_num` (0, 1, 2, 7) × örtüşme ×
//!   kırpma × `chroma_scaling_from_luma` × `uv` × `is_id` × üç kroma düzeni; rastgele ve uç girdiler
//!   (piksel 0/255, ölçekleme 0/255, tahıl −128/127, `uv_*mult` −128/127, `uv_offset` −256/255).
//! - **Sentinel:** `src`/`dst`/`luma` dilimleri kesin uzunlukta biter; `dst` satır arası baytları
//!   nöbetçi kalır.
//! - **Devir:** ölçekleme tablosu 256 bayttan kısa ya da `uv_mult` sözleşme dışıysa skalere devir
//!   sayılır ve çıktı skalerle aynıdır.

#![forbid(unsafe_code)]

#[path = "common/helpers.rs"]
mod common;

use av1oxide::bitstream::frame_header::FilmGrainData;
use av1oxide::cpu::CpuFlags;
use av1oxide::dsp::DspDispatch;
use av1oxide::dsp::fg::{
    EMPTY_LUT, Fg8Dsp, FgBitDepth, FgDsp, GrainLut, LUT8_SATIR, fg_skaler_devir_sayisi,
};
use av1oxide::frame::BitDepth;
use common::on_kosul::{self, Neden};

const NOBETCI: u8 = 0xA5;
const BD: FgBitDepth = FgBitDepth::B8;

/// Sayaç denetimleri aynı süreçte koşan testlerden yalıtılır.
static SAYAC: std::sync::Mutex<()> = std::sync::Mutex::new(());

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
    fn aralik(&mut self, lo: i32, hi: i32) -> i32 {
        lo + ((self.u64() >> 33) % (hi - lo + 1) as u64) as i32
    }
    fn sec<T: Copy>(&mut self, v: &[T]) -> T {
        v[(self.u64() >> 33) as usize % v.len()]
    }
}

/// Ana makinede kurulabilen bütün `fg8` yuvaları: varsayılan seçim ve (x86_64) her CPU düzeyi
/// sınırının kazananı; aynı yuva bir kez. Hiçbiri yoksa ön koşul ilkesiyle boş.
fn fg8_yuvalari(test: &str) -> Vec<Fg8Dsp> {
    let mut v: Vec<Fg8Dsp> = Vec::new();
    let mut ekle = |d: DspDispatch| {
        if let Some(f) = d.for_bit_depth(BitDepth::Eight).fg().fg8
            && !v.iter().any(|g| std::ptr::fn_addr_eq(g.fgy, f.fgy))
        {
            v.push(f);
        }
    };
    ekle(DspDispatch::select(CpuFlags::detect()));
    #[cfg(target_arch = "x86_64")]
    for seviye in av1oxide::cpu::CpuLevel::ALL {
        ekle(DspDispatch::select(
            CpuFlags::detect().intersection(seviye.allowed()),
        ));
    }
    if v.is_empty() {
        on_kosul::eksik(
            test,
            Neden::isa(),
            "[Alan O] 8 bpc kare başına i8 tahıl yolu bu makinede kurulmuyor",
        );
    }
    v
}

/// Rastgele film grain parametreleri (`uc`: uç değerler ağırlıklı).
fn veri(r: &mut Rng, ov: bool, clip: bool, csfl: bool, uc: bool) -> FilmGrainData {
    let rastgele = r.aralik(0, 0xFFFF) as u32;
    let mut d = FilmGrainData {
        seed: r.sec(&[0, 0xFFFF, rastgele]),
        num_y_points: r.aralik(1, 14),
        chroma_scaling_from_luma: csfl,
        scaling_shift: r.aralik(8, 11),
        ar_coeff_lag: r.aralik(0, 3),
        ar_coeff_shift: r.aralik(6, 9) as u64,
        grain_scale_shift: r.aralik(0, 3),
        overlap_flag: ov,
        clip_to_restricted_range: clip,
        ..FilmGrainData::default()
    };
    for p in 0..2 {
        d.uv_mult[p] = if uc {
            r.sec(&[-128, 127])
        } else {
            r.aralik(-128, 127)
        };
        d.uv_luma_mult[p] = if uc {
            r.sec(&[-128, 127])
        } else {
            r.aralik(-128, 127)
        };
        d.uv_offset[p] = if uc {
            r.sec(&[-256, 255])
        } else {
            r.aralik(-256, 255)
        };
    }
    d
}

fn lut(r: &mut Rng, uc: bool) -> GrainLut {
    let mut l = EMPTY_LUT;
    for v in l.iter_mut().flatten() {
        *v = if uc {
            r.sec(&[-128, 127])
        } else {
            r.aralik(-128, 127) as i16
        };
    }
    l
}

fn baytlar(r: &mut Rng, n: usize, kip: u32) -> Vec<u8> {
    (0..n)
        .map(|_| match kip {
            0 => 0,
            1 => 255,
            2 => r.sec(&[0, 255, 16, 235, 240]),
            _ => r.aralik(0, 255) as u8,
        })
        .collect()
}

/// `dst` (nöbetçi dolu) ve kesin uzunluklu `src`: `(bh − 1)·stride + pw`.
fn tampon(r: &mut Rng, pw: usize, bh: usize, stride: usize, kip: u32) -> (Vec<u8>, Vec<u8>) {
    let n = (bh - 1) * stride + pw;
    (baytlar(r, n, kip), vec![NOBETCI; n])
}

#[test]
fn fg8_uret_ilk_80_sutun_i8_karsiligi() {
    for f8 in fg8_yuvalari("fg8_isa::fg8_uret_ilk_80_sutun_i8_karsiligi") {
        let mut r = Rng(0x4F30_0001);
        for uc in [false, true, false, true] {
            let l = lut(&mut r, uc);
            let l8 = (f8.uret)(&l);
            for (satir, (a, b)) in l8.iter().zip(l.iter()).enumerate() {
                for c in 0..LUT8_SATIR {
                    assert_eq!(a[c], b[c] as i8 as u8, "i8 tablo satır {satir} sütun {c}");
                }
            }
        }
    }
}

fn fgy_dene(f8: &Fg8Dsp, r: &mut Rng, vaka: usize, pw: usize) {
    let sk = FgDsp::scalar_for(BD);
    let uc = vaka.is_multiple_of(5);
    let kip = (vaka % 7) as u32;
    let (ov, clip) = (vaka % 2 == 1, vaka % 3 == 1);
    let row_num = r.sec(&[0, 1, 2, 7]);
    let stride = pw + r.sec(&[0, 1, 9]);
    let scaling = baytlar(r, 256, kip);
    let l = lut(r, uc);
    let l8 = (f8.uret)(&l);
    let bh = r.sec(&[1, 2, 3, 15, 16, 31, 32]);
    let d = veri(r, ov, clip, false, uc);
    let (src, mut dst_s) = tampon(r, pw, bh, stride, kip);
    let mut dst_a = dst_s.clone();
    (sk.fgy_32x32xn)(
        &mut dst_s, &src, stride, &d, pw, &scaling, &l, bh, row_num, BD,
    );
    (f8.fgy)(
        &mut dst_a, &src, stride, &d, pw, &scaling, &l, &l8, bh, row_num, BD,
    );
    assert_eq!(
        dst_a, dst_s,
        "fgy8 vaka {vaka}: pw {pw} bh {bh} stride {stride} row {row_num} ov {ov}"
    );
    // Üç kroma düzeni (aynı tablo; kroma `uv` için `l8` ayrı tablodur: burada yalnız bir tablo).
    for duzen in 0..3 {
        let (sx, sy) = [(1, 1), (1, 0), (0, 0)][duzen];
        let bh = (r.sec(&[1usize, 2, 3, 15, 16, 31, 32]) >> sy).max(1);
        let csfl = r.u64() & 1 == 1;
        let d = veri(r, ov, clip, csfl, uc);
        let (uv, is_id) = ((r.u64() & 1) as usize, r.u64() & 1 == 1);
        let (src, mut dst_s) = tampon(r, pw, bh, stride, kip);
        let mut dst_a = dst_s.clone();
        let luma_son = ((pw - 1) << sx) + sx + 1;
        let ls = luma_son + r.sec(&[0, 1, 13]);
        let luma = baytlar(r, ((bh - 1) << sy) * ls + luma_son, kip);
        (sk.fguv_32x32xn[duzen])(
            &mut dst_s, &src, stride, &d, pw, &scaling, &l, bh, row_num, &luma, ls, uv, is_id, BD,
        );
        (f8.fguv[duzen])(
            &mut dst_a, &src, stride, &d, pw, &scaling, &l, &l8, bh, row_num, &luma, ls, uv, is_id,
            BD,
        );
        assert_eq!(
            dst_a, dst_s,
            "fguv8[{duzen}] vaka {vaka}: pw {pw} bh {bh} stride {stride} ls {ls} row {row_num} csfl {csfl} ov {ov}"
        );
    }
}

/// Küçük ve kenar genişlikler: 8'in altı, 8/16/32 sınırları ve çok bloklu (örtüşme) kenar sütunları.
#[test]
fn fg8_kenar_sutunlari_ve_ortusme_skalerle_bit_exact() {
    for f8 in fg8_yuvalari("fg8_isa::fg8_kenar_sutunlari_ve_ortusme_skalerle_bit_exact") {
        let _kilit = SAYAC
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let devir0 = fg_skaler_devir_sayisi();
        const PW: [usize; 28] = [
            1, 2, 3, 7, 8, 9, 15, 16, 17, 23, 24, 25, 31, 32, 33, 40, 47, 48, 49, 63, 64, 65, 95,
            96, 97, 127, 129, 255,
        ];
        let mut r = Rng(0x4F30_0002);
        for vaka in 0..1400usize {
            fgy_dene(&f8, &mut r, vaka, PW[vaka % PW.len()]);
        }
        assert_eq!(
            fg_skaler_devir_sayisi(),
            devir0,
            "sözleşmedeki çağrıda skaler devir olmamalı"
        );
    }
}

/// Geniş düzlemler (`pw ≥ 2048`) skalerle bit düzeyinde aynı olmalı.
#[test]
fn fg8_genis_duzlem_skalerle_bit_exact() {
    for f8 in fg8_yuvalari("fg8_isa::fg8_genis_duzlem_skalerle_bit_exact") {
        let _kilit = SAYAC
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let devir0 = fg_skaler_devir_sayisi();
        const GENIS: [usize; 8] = [1023, 2047, 2048, 2049, 4095, 4096, 4097, 4352];
        let mut r = Rng(0x4F30_0003);
        for vaka in 0..64usize {
            fgy_dene(&f8, &mut r, vaka, GENIS[vaka % GENIS.len()]);
        }
        assert_eq!(fg_skaler_devir_sayisi(), devir0);
    }
}

#[test]
fn fg8_sozlesme_disi_skalere_devreder_ve_sayilir() {
    for f8 in fg8_yuvalari("fg8_isa::fg8_sozlesme_disi_skalere_devreder_ve_sayilir") {
        let _kilit = SAYAC
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let sk = FgDsp::scalar_for(BD);
        let mut r = Rng(0x4F30_0004);
        let l = lut(&mut r, false);
        let l8 = (f8.uret)(&l);
        let (pw, bh, stride) = (40usize, 16usize, 40usize);

        // `uv_mult` > 127: 8 bit sözleşme aralığı dışında.
        let mut d = veri(&mut r, true, false, false, false);
        d.uv_mult[0] = 200;
        let (src, mut dst_s) = tampon(&mut r, pw, bh, stride, 3);
        let mut dst_a = dst_s.clone();
        let luma = baytlar(&mut r, 15 * 128 + 80, 3);
        let scaling = baytlar(&mut r, 256, 3);
        let devir0 = fg_skaler_devir_sayisi();
        (sk.fguv_32x32xn[0])(
            &mut dst_s, &src, stride, &d, pw, &scaling, &l, bh, 1, &luma, 128, 0, false, BD,
        );
        (f8.fguv[0])(
            &mut dst_a, &src, stride, &d, pw, &scaling, &l, &l8, bh, 1, &luma, 128, 0, false, BD,
        );
        assert_eq!(dst_a, dst_s);
        assert_eq!(fg_skaler_devir_sayisi(), devir0 + 1);

        // Ölçekleme tablosu 256 bayttan kısa (fgy).
        let d = veri(&mut r, true, false, false, false);
        let kisa = baytlar(&mut r, 255, 3);
        // Piksel hep 0: skaler gövde yalnız `kisa[0]`'ı okur.
        let (src, mut dst_s) = tampon(&mut r, pw, bh, stride, 0);
        let mut dst_a = dst_s.clone();
        let devir1 = fg_skaler_devir_sayisi();
        (sk.fgy_32x32xn)(&mut dst_s, &src, stride, &d, pw, &kisa, &l, bh, 1, BD);
        (f8.fgy)(&mut dst_a, &src, stride, &d, pw, &kisa, &l, &l8, bh, 1, BD);
        assert_eq!(dst_a, dst_s);
        assert_eq!(fg_skaler_devir_sayisi(), devir1 + 1);
    }
}

/// Tahıl üretimi (`generate_grain_y` / `generate_grain_uv[3]`, 8/10/12 bpc: Gauss doldurma + AR
/// süzgeci) ana makinenin yuvalarıyla skalerle bit düzeyinde aynı olmalı.
#[test]
fn fg8_tahil_uretimi_gauss_ve_ar_skalerle_bit_exact() {
    let _kilit = SAYAC
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let d = DspDispatch::select(CpuFlags::detect());
    let mut r = Rng(0x4F30_0005);
    for (bi, bd) in [FgBitDepth::B8, FgBitDepth::B10, FgBitDepth::B12]
        .into_iter()
        .enumerate()
    {
        let bdd = [BitDepth::Eight, BitDepth::Ten, BitDepth::Twelve][bi];
        let dsp = *d.for_bit_depth(bdd).fg();
        let sk = FgDsp::scalar_for(bd);
        for vaka in 0..160usize {
            let mut data = veri(&mut r, true, false, false, vaka % 5 == 0);
            data.ar_coeff_lag = (vaka % 4) as i32;
            data.grain_scale_shift = ((vaka / 4) % 4) as i32;
            data.num_y_points = if vaka % 3 == 0 { 0 } else { 2 };
            for c in &mut data.ar_coeffs_y {
                *c = r.aralik(-128, 127) as i8;
            }
            for coeffs in &mut data.ar_coeffs_uv {
                for c in coeffs {
                    *c = r.aralik(-128, 127) as i8;
                }
            }
            let mut a = Box::new(EMPTY_LUT);
            let mut b = Box::new(EMPTY_LUT);
            (dsp.generate_grain_y)(&mut a, &data, bd);
            (sk.generate_grain_y)(&mut b, &data, bd);
            assert_eq!(a, b, "generate_grain_y {bd:?} vaka {vaka}");
            for duzen in 0..3 {
                for uv in 0..2 {
                    let mut ua = Box::new(EMPTY_LUT);
                    let mut ub = Box::new(EMPTY_LUT);
                    (dsp.generate_grain_uv[duzen])(&mut ua, &a, &data, uv, bd);
                    (sk.generate_grain_uv[duzen])(&mut ub, &b, &data, uv, bd);
                    assert_eq!(
                        ua, ub,
                        "generate_grain_uv[{duzen}] {bd:?} uv {uv} vaka {vaka}"
                    );
                }
            }
        }
    }
}
