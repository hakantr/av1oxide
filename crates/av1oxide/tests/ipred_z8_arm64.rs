//! aarch64 NEON 8 bpc yönlü tahmin (`Z1` / `Z2` / `Z3`, `u8x16` şerit
//! çekirdekleri): tüm blok boyutları ve açılar, kenar süzgeci / yukarı
//! örnekleme bayrakları (`enable`, `is_sm`), `max_width` / `max_height`
//! kırpmaları, tekil stride ve iki tür kenar tamponu ile skaler gövdeyle bit
//! düzeyinde aynı sonuç (blok dışı baytlar dahil). Kenar tamponu ya tam sığar
//! (genel yol) ya da iki yanı rastgele baytlarla genişletilir (4x4 gövdelerinin
//! tek `16` baytlık yükleme yolu, Z3 orta blokların `32` baytlık tablo yüklemesi;
//! okuma aralığı dışı baytlar sonucu etkilememeli).
//!
//! Kenar dağılımları: düzgün, ikili uç (0/255), yüksek / düşük bölge (yukarı
//! örneklemenin 0..255 kıstırması), sert basamak ve rampa (süzgeç yuvarlaması).

#![cfg(target_arch = "aarch64")]

use av1oxide::cpu::CpuFlags;
use av1oxide::dsp::DspDispatch;
use av1oxide::dsp::ipred::{Edge, IntraPredMode, kenar_okuma_araligi};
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
    let n = e.len();
    match dagilim {
        0 => e.iter_mut().for_each(|b| *b = rng.below(256) as u8),
        1 => e
            .iter_mut()
            .for_each(|b| *b = [0u8, 255, 255, 0, 254, 1][rng.below(6) as usize]),
        2 => e.iter_mut().for_each(|b| *b = 230 + rng.below(26) as u8),
        3 => e.iter_mut().for_each(|b| *b = rng.below(26) as u8),
        4 => {
            // Sert basamaklar: 1..8 piksellik bloklar 0 / 255 arasında.
            let mut i = 0;
            while i < n {
                let v = if rng.below(2) == 0 { 0 } else { 255 };
                let l = 1 + rng.below(8) as usize;
                for b in e.iter_mut().skip(i).take(l) {
                    *b = v;
                }
                i += l;
            }
        }
        _ => {
            // Rampa + gürültü.
            let a = rng.below(256) as i32;
            let s = rng.below(9) as i32 - 4;
            for (i, b) in e.iter_mut().enumerate() {
                *b = (a + s * i as i32 + rng.below(5) as i32 - 2).clamp(0, 255) as u8;
            }
        }
    }
}

#[test]
fn z1_z2_z3_8bpc_tum_boyut_ve_acilar_skalerle_bit_ayni() {
    let skaler = DspDispatch::select(CpuFlags::NONE);
    let aktif = DspDispatch::select(CpuFlags::detect());
    let bd = BitDepth::Eight;
    let (sk, ak) = (
        skaler.for_bit_depth(bd).ipred(),
        aktif.for_bit_depth(bd).ipred(),
    );
    let mut rng = Rng(0x2545_F491_4F6C_DD1D);
    let mut sinanan = 0usize;
    let boyutlar = [4usize, 8, 16, 32, 64];
    for (slot, mode, acilar) in [
        (6usize, IntraPredMode::Z1, 3..90usize),
        (7, IntraPredMode::Z2, 93..180),
        (8, IntraPredMode::Z3, 183..270),
    ] {
        // Tüm açılar (1'er adım): süzgeç gücü / yukarı örnekleme eşikleri dahil.
        for a in acilar.clone() {
            for &w in &boyutlar {
                for &h in &boyutlar {
                    if w > 4 * h || h > 4 * w {
                        continue;
                    }
                    for bayrak in [0usize, 1 << 10, (1 << 10) | (1 << 9), 1 << 9] {
                        let aci = a | bayrak;
                        let Some((back, front)) = kenar_okuma_araligi(mode, w, h, aci) else {
                            continue;
                        };
                        for tur in 0..12u64 {
                            // Tam sığan kenar: [topleft − back, topleft + front].
                            let mut ic = vec![0u8; back + front + 1];
                            kenar_doldur(&mut rng, &mut ic, tur);
                            // Tek turlarda kenarın iki yanı rastgele baytlarla
                            // genişletilir (geniş yükleme yolları; okuma aralığı
                            // dışındaki baytlar sonucu etkilememeli). `tur % 4 == 3`:
                            // `topleft ≥ 32` (Z3 orta blok yazmaç gövdesinin tablo
                            // yüklemesi).
                            let pay = match tur % 4 {
                                1 => 16 + rng.below(9) as usize,
                                3 => 32 + rng.below(9) as usize,
                                _ => 0,
                            };
                            let mut edge: Vec<u8> =
                                (0..pay).map(|_| rng.below(256) as u8).collect();
                            edge.extend_from_slice(&ic);
                            edge.extend((0..pay).map(|_| rng.below(256) as u8));
                            let back = back + pay;
                            let (mw, mh) = match tur % 3 {
                                0 => (w, h),
                                1 => (
                                    1 + rng.below(w as u64) as usize,
                                    1 + rng.below(h as u64) as usize,
                                ),
                                _ => (100, 100),
                            };
                            let stride = w + rng.below(9) as usize;
                            let mut d1 = vec![0x5Au8; (h - 1) * stride + w + 5];
                            let mut d2 = d1.clone();
                            let e = Edge::new(&edge, back);
                            (sk.intra_pred[slot])(&mut d1, stride, e, w, h, aci, mw, mh, bd, 255);
                            (ak.intra_pred[slot])(&mut d2, stride, e, w, h, aci, mw, mh, bd, 255);
                            assert_eq!(
                                d1, d2,
                                "slot={slot} açı={a} bayrak={bayrak:#x} {w}x{h} mw={mw} mh={mh} tur={tur}"
                            );
                            sinanan += 1;
                        }
                    }
                }
            }
        }
    }
    assert!(sinanan > 40_000, "yetersiz vaka: {sinanan}");
}
