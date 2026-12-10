//! aarch64 NEON 10 / 12 bpc yönlü tahmin (`Z1` / `Z2` / `Z3`): tüm blok
//! boyutları ve açılar, kenar süzgeci / yukarı örnekleme bayrakları (`enable`,
//! `is_sm`), `max_width` / `max_height` kırpmaları, tekil stride ve iki tür kenar
//! tamponu ile skaler gövdeyle bit düzeyinde aynı sonuç (blok dışı baytlar dahil).
//! Kenar tamponu ya tam sığar (genel yol) ya da iki yanı rastgele piksellerle
//! genişletilir (4x4 gövdelerinin geniş yükleme yolu; okuma aralığı dışı
//! pikseller sonucu etkilememeli).
//!
//! Kenar dağılımları (`bitdepth_max` ile): düzgün, ikili uç (0 / max), yüksek /
//! düşük bölge (yukarı örneklemenin 0..max kıstırması), sert basamak, rampa ve
//! en büyük fark (`0` ile `max` dönüşümlü: kesir çarpımının en büyük terimi).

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

fn kenar_doldur(rng: &mut Rng, e: &mut [u16], dagilim: u64, mx: u16) {
    let n = e.len();
    let m = u64::from(mx);
    match dagilim {
        0 => e.iter_mut().for_each(|b| *b = rng.below(m + 1) as u16),
        1 => e
            .iter_mut()
            .for_each(|b| *b = [0, mx, mx, 0, mx - 1, 1][rng.below(6) as usize]),
        2 => e
            .iter_mut()
            .for_each(|b| *b = mx - rng.below(m / 10 + 1) as u16),
        3 => e.iter_mut().for_each(|b| *b = rng.below(m / 10 + 1) as u16),
        4 => {
            // Sert basamaklar: 1..8 piksellik bloklar 0 / max arasında.
            let mut i = 0;
            while i < n {
                let v = if rng.below(2) == 0 { 0 } else { mx };
                let l = 1 + rng.below(8) as usize;
                for b in e.iter_mut().skip(i).take(l) {
                    *b = v;
                }
                i += l;
            }
        }
        5 => {
            // 0 / max dönüşümlü: komşu fark en büyük (±max).
            let s = rng.below(2) as usize;
            for (i, b) in e.iter_mut().enumerate() {
                *b = if (i + s).is_multiple_of(2) { 0 } else { mx };
            }
        }
        _ => {
            // Rampa + gürültü.
            let a = rng.below(m + 1) as i64;
            let s = (rng.below(9) as i64 - 4) * (i64::from(mx) / 255).max(1);
            for (i, b) in e.iter_mut().enumerate() {
                *b = (a + s * i as i64 + rng.below(5) as i64 - 2).clamp(0, i64::from(mx)) as u16;
            }
        }
    }
}

fn bayt(p: &[u16]) -> Vec<u8> {
    p.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn z_tum_boyut_ve_acilar(bd: BitDepth, mx: u16, tohum: u64) {
    let skaler = DspDispatch::select(CpuFlags::NONE);
    let aktif = DspDispatch::select(CpuFlags::detect());
    let (sk, ak) = (
        skaler.for_bit_depth(bd).ipred(),
        aktif.for_bit_depth(bd).ipred(),
    );
    let mut rng = Rng(tohum);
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
                    // Küçük bloklar (4x4 gövdeleri, kenar süzgecinin skaler eşikleri) daha sık.
                    let turlar = if w * h <= 64 { 14u64 } else { 7 };
                    for bayrak in [0usize, 1 << 10, (1 << 10) | (1 << 9), 1 << 9] {
                        let aci = a | bayrak;
                        let Some((back, front)) = kenar_okuma_araligi(mode, w, h, aci) else {
                            continue;
                        };
                        for tur in 0..turlar {
                            // Tam sığan kenar: [topleft − back, topleft + front].
                            let mut ic = vec![0u16; back + front + 1];
                            kenar_doldur(&mut rng, &mut ic, tur % 7, mx);
                            // Tek turlarda iki yan rastgele piksellerle genişletilir.
                            let pay = if tur % 2 == 1 {
                                16 + rng.below(9) as usize
                            } else {
                                0
                            };
                            let mut px: Vec<u16> = (0..pay)
                                .map(|_| rng.below(u64::from(mx) + 1) as u16)
                                .collect();
                            px.extend_from_slice(&ic);
                            px.extend((0..pay).map(|_| rng.below(u64::from(mx) + 1) as u16));
                            let edge = bayt(&px);
                            let back = back + pay;
                            let (mw, mh) = match tur % 3 {
                                0 => (w, h),
                                1 => (
                                    1 + rng.below(w as u64) as usize,
                                    1 + rng.below(h as u64) as usize,
                                ),
                                _ => (100, 100),
                            };
                            let stride = 2 * (w + rng.below(9) as usize);
                            let mut d1 = vec![0x5Au8; (h - 1) * stride + 2 * w + 6];
                            let mut d2 = d1.clone();
                            let e = Edge::new(&edge, 2 * back);
                            (sk.intra_pred[slot])(&mut d1, stride, e, w, h, aci, mw, mh, bd, mx);
                            (ak.intra_pred[slot])(&mut d2, stride, e, w, h, aci, mw, mh, bd, mx);
                            assert_eq!(
                                d1, d2,
                                "bd={mx:#x} slot={slot} açı={a} bayrak={bayrak:#x} {w}x{h} mw={mw} mh={mh} tur={tur}"
                            );
                            sinanan += 1;
                        }
                    }
                }
            }
        }
    }
    assert!(sinanan > 60_000, "yetersiz vaka: {sinanan}");
}

#[test]
fn z1_z2_z3_10bpc_tum_boyut_ve_acilar_skalerle_bit_ayni() {
    z_tum_boyut_ve_acilar(BitDepth::Ten, 0x3ff, 0x2545_F491_4F6C_DD1D);
}

#[test]
fn z1_z2_z3_12bpc_tum_boyut_ve_acilar_skalerle_bit_ayni() {
    z_tum_boyut_ve_acilar(BitDepth::Twelve, 0xfff, 0x9E37_79B9_7F4A_7C15);
}
