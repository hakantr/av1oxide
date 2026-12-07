//! 8 bpc yönlü (Z1/Z2/Z3) 4x4 tahmin: etkin ISA gövdesi (AVX512ICL'de yazmaç
//! tabanlı 4x4 çekirdekleri) skaler gövdeyle bit düzeyinde aynı sonucu verir.
//!
//! Girdiler: tüm yönlü açılar (`mod açısı + 3·delta`), kenar süzgeci/yukarı
//! örnekleme bayrakları (`enable`, `is_sm`), `max_width`/`max_height` kırpmaları
//! ve düzgün, ikili uç (0/255) ve kayan-uç dağılımlı rastgele kenarlar: kenar
//! yukarı örneklemenin 0..255 kıstırması ve süzgeç yuvarlaması uçlarda sınanır.

use av1oxide::cpu::CpuFlags;
use av1oxide::dsp::DspDispatch;
use av1oxide::dsp::ipred::Edge;
use av1oxide::frame::BitDepth;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

fn kenar_doldur(rng: &mut Rng, e: &mut [u8], dagilim: u64) {
    for b in e.iter_mut() {
        *b = match dagilim {
            0 => rng.below(256) as u8,
            // Uç değerler: 0 / 255 ağırlıklı.
            1 => [0u8, 255, 255, 0, 254, 1][rng.below(6) as usize],
            // Yüksek parlak bölge (yukarı örnekleme taşması).
            2 => 230 + rng.below(26) as u8,
            // Düşük bölge (alttan kıstırma).
            _ => rng.below(26) as u8,
        };
    }
}

#[test]
fn z1_z2_z3_4x4_skalerle_bit_ayni() {
    let skaler = DspDispatch::select(CpuFlags::NONE);
    let aktif = DspDispatch::select(CpuFlags::detect());
    let bd = BitDepth::Eight;
    let (sk, ak) = (
        skaler.for_bit_depth(bd).ipred(),
        aktif.for_bit_depth(bd).ipred(),
    );
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    let mut sinanan = 0usize;
    // (mod yuvası, mod açısı listesi)
    let modlar: [(usize, &[i32]); 3] = [(6, &[45, 67]), (7, &[113, 135, 157]), (8, &[157, 203])];
    for (slot, acilar) in modlar {
        for &taban in acilar {
            for delta in -3i32..=3 {
                let a = taban + 3 * delta;
                // Yuva için geçerli açı aralığı.
                let gecerli = match slot {
                    6 => a < 90,
                    7 => a > 90 && a < 180,
                    _ => a > 180,
                };
                if !gecerli {
                    continue;
                }
                for bayrak in [0usize, 1 << 10, (1 << 10) | (1 << 9), 1 << 9] {
                    let aci = a as usize | bayrak;
                    for tur in 0..120 {
                        let mut edge = vec![0u8; 257];
                        kenar_doldur(&mut rng, &mut edge, tur as u64 % 4);
                        let (mw, mh) = [(4usize, 4usize), (2, 2), (1, 3), (100, 100)][tur % 4];
                        let stride = 4 + rng.below(12) as usize;
                        let mut d1 = vec![0x5Au8; 4 * stride + 8];
                        let mut d2 = d1.clone();
                        (sk.intra_pred[slot])(
                            &mut d1,
                            stride,
                            Edge::new(&edge, 128),
                            4,
                            4,
                            aci,
                            mw,
                            mh,
                            bd,
                            255,
                        );
                        (ak.intra_pred[slot])(
                            &mut d2,
                            stride,
                            Edge::new(&edge, 128),
                            4,
                            4,
                            aci,
                            mw,
                            mh,
                            bd,
                            255,
                        );
                        assert_eq!(
                            d1, d2,
                            "slot={slot} açı={a} bayrak={bayrak:#x} mw={mw} mh={mh} tur={tur}"
                        );
                        sinanan += 1;
                    }
                }
            }
        }
    }
    assert!(sinanan > 5000, "yetersiz vaka: {sinanan}");
}
