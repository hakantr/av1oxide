//! X-T — x86 MC kapsam testlerinin ortak parçaları (tohumlu üreteç, ISA belirteçleri,
//! kaynak desenleri, boyut ve satır adımı kümeleri).
//!
//! Amaç: eski testlerin (`mc_*_8bpc.rs`, `mc16_*.rs`) örneklediği alt piksel uzayını
//! (`mx`, `my`, süzgeç birleşimi, `w`, `h`, satır adımı) **seyrek bırakmadan** taramak.
//! Dar blokların (w ≤ 16) musluk kolları, h ≤ 4 kısa yolları ve 6/8 musluk ayrımı yalnız
//! her `(mx, my)` çifti çalıştırılırsa kapsanır.

#![allow(dead_code, clippy::chunks_exact_to_as_chunks)]

use av1oxide::cpu::{Avx2Token, Avx512IclToken, Ssse3Token};

/// xorshift64* üreteci (sabit tohum, yeniden üretilebilir).
pub struct Rng(pub u64);

impl Rng {
    pub fn u64(&mut self) -> u64 {
        let mut s = self.0;
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        self.0 = s;
        s.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    pub fn byte(&mut self) -> u8 {
        (self.u64() >> 32) as u8
    }
    /// `[0, n)` aralığında.
    pub fn alt(&mut self, n: u64) -> u64 {
        (self.u64() >> 24) % n
    }
    /// `[lo, hi]` kapalı aralığında.
    pub fn aralik(&mut self, lo: i32, hi: i32) -> i32 {
        lo + self.alt((hi - lo + 1) as u64) as i32
    }
}

/// Kurulumda üretilen ISA belirteçleri (`None`: işlemci ya da maske kapatıyor).
#[derive(Clone, Copy)]
pub struct Jetonlar {
    pub ssse3: Option<Ssse3Token>,
    pub avx2: Option<Avx2Token>,
    pub avx512: Option<Avx512IclToken>,
}

/// Bu makinede tespit edilen ISA düzeyleri.
#[must_use]
pub fn jetonlar() -> Jetonlar {
    let d = av1oxide::dsp::DspDispatch::select(av1oxide::cpu::CpuFlags::detect());
    Jetonlar {
        ssse3: d.ssse3_token(),
        avx2: d.avx2_token(),
        avx512: d.avx512icl_token(),
    }
}

/// Piksel deseni: `0..=3` rastgele (tam aralık), `4` yalnız `{0, max}`, `5` hepsi `max`,
/// `6` 0/`max` dama, `7` seyrek uç değerler (çoğu 0, bir kısmı `max`).
pub const DESEN_SAYISI: usize = 8;

/// Desene göre `i` konumundaki piksel.
pub fn piksel(rng: &mut Rng, desen: usize, max: u16, r: usize, c: usize) -> u16 {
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
            if (r + c).is_multiple_of(2) {
                0
            } else {
                max
            }
        }
        _ => {
            if rng.alt(5) == 0 {
                max
            } else {
                0
            }
        }
    }
}

/// 8 bpc kaynak: **bütün** dilim (satır boşlukları ve kuyruk dahil) desenle doldurulur;
/// uzunluk `(h+6)·ss + w + 7 + kuyruk` (sözleşmenin en kısa dilimi).
#[must_use]
pub fn kaynak8(rng: &mut Rng, desen: usize, w: usize, h: usize, ss: usize) -> Vec<u8> {
    let n = (h + 6) * ss + w + 7 + av1oxide::dsp::mc::MC_KUYRUK;
    (0..n)
        .map(|i| piksel(rng, desen, 255, i / ss, i % ss) as u8)
        .collect()
}

/// 16 bpc kaynak (bayt dilimi, küçük sonlu `u16`); uzunluk
/// `(h+6)·ss + (w+7)·2 + kuyruk`.
#[must_use]
pub fn kaynak16(rng: &mut Rng, desen: usize, w: usize, h: usize, ss: usize, max: u16) -> Vec<u8> {
    let n = (h + 6) * ss + (w + 7) * 2 + av1oxide::dsp::mc::MC_KUYRUK;
    let mut v = vec![0u8; n];
    for (i, p) in v.chunks_exact_mut(2).enumerate() {
        let b = (i * 2) / ss;
        let c = ((i * 2) % ss) / 2;
        p.copy_from_slice(&piksel(rng, desen, max, b, c).to_le_bytes());
    }
    // Tek sayıda bayt kalırsa son bayt rastgele.
    if n % 2 == 1 {
        v[n - 1] = rng.byte();
    }
    v
}

/// Genişlikler (`put`/`prep` SIMD sözleşmesi: 2'nin kuvveti).
pub const GENISLIKLER: [usize; 7] = [2, 4, 8, 16, 32, 64, 128];

/// Genişliğe göre sınanan yükseklikler: dar ve orta bloklarda sözleşmedeki **her** çift
/// yükseklik (2…40, ardından 48 ve 64; OBMC'nin 3·2^k yükseklikleri 6/12/24 dahil);
/// w ≥ 64'te temsilci yükseklikler.
#[must_use]
pub fn yukseklikler(w: usize) -> Vec<usize> {
    if w <= 32 {
        let mut v: Vec<usize> = (2..=40).step_by(2).collect();
        v.extend([48, 64]);
        v
    } else {
        vec![2, 4, 6, 10, 16]
    }
}

/// Satır adımı eki (8 bpc: bayt = piksel; 16 bpc: çift bayt): minimum, tek/hizasız,
/// küçük boşluk, büyük boşluk.
#[must_use]
pub fn adim_eki(i: usize, cift: bool) -> usize {
    let e = [0usize, 1, 9, 64][i % 4];
    if cift { e & !1 } else { e }
}

/// `n` baytlık 8 bpc dilim (satır adımı `ss`), desenle dolu.
#[must_use]
pub fn dolu8(rng: &mut Rng, desen: usize, n: usize, ss: usize) -> Vec<u8> {
    (0..n)
        .map(|i| piksel(rng, desen, 255, i / ss, i % ss) as u8)
        .collect()
}

/// `n` baytlık (çift) 16 bpc dilim (satır adımı `ss` bayt), desenle dolu.
#[must_use]
pub fn dolu16(rng: &mut Rng, desen: usize, n: usize, ss: usize, max: u16) -> Vec<u8> {
    let mut v = vec![0u8; n];
    for (i, p) in v.chunks_exact_mut(2).enumerate() {
        p.copy_from_slice(&piksel(rng, desen, max, (2 * i) / ss, ((2 * i) % ss) / 2).to_le_bytes());
    }
    if n % 2 == 1 {
        v[n - 1] = rng.byte();
    }
    v
}
