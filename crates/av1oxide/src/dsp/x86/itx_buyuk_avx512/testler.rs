//! 8 bpc büyük blok (`max(w, h) = 32`) ITX yolları için tarama-önekli skaler karşılaştırma testleri (S1-ITX).
//!
//! Geçerli (uyumlu) akış katsayıları yalnız tarama tablosunun ilk `eob + 1` konumundadır; paketli
//! dav1d tarzı çekirdekler (`dct_dct_16x32_yarim`, `dct_dct_32x32_ceyrek`, ...) bu yapıya dayanır.
//! Test, her kare/dikdörtgen boyutun dav1d eşiklerinin iki yanında (ve rastgele) eob'larında bu
//! konumlara rastgele değer yazar, AVX512ICL tablosunu skaler gövdeyle bit düzeyinde karşılaştırır ve
//! katsayı tamponunun sıfırlandığını denetler.

#![forbid(unsafe_code)]

use alloc::vec;
use alloc::vec::Vec;

use crate::cpu::CpuFlags;
use crate::dsp::DspDispatch;
use crate::dsp::itx::{ItxDsp, TxSize, TxType};
use crate::frame::BitDepth;
use crate::tables::decode as t;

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
}

/// `src/decode/coef.rs::scan_table` ile aynı eşleme (14 benzersiz tarama).
fn tarama(tx: TxSize) -> &'static [u16] {
    match t::SCAN_INDEX[tx.index()] {
        0 => &t::SCAN_4X4,
        1 => &t::SCAN_4X8,
        2 => &t::SCAN_4X16,
        3 => &t::SCAN_8X4,
        4 => &t::SCAN_8X8,
        5 => &t::SCAN_8X16,
        6 => &t::SCAN_8X32,
        7 => &t::SCAN_16X4,
        8 => &t::SCAN_16X8,
        9 => &t::SCAN_16X16,
        10 => &t::SCAN_16X32,
        11 => &t::SCAN_32X8,
        12 => &t::SCAN_32X16,
        _ => &t::SCAN_32X32,
    }
}

/// Paketli yolların kapsadığı boyutlar ve dav1d eob eşikleri (iki yanı sınanır).
const PAKETLI: [(TxSize, &[usize]); 5] = [
    (
        TxSize::Rtx16x32,
        &[1, 2, 9, 35, 100, 149, 150, 151, 152, 300, 511],
    ),
    (
        TxSize::Rtx32x16,
        &[1, 2, 9, 35, 100, 149, 150, 151, 152, 300, 511],
    ),
    (TxSize::Rtx8x32, &[1, 2, 9, 35, 42, 43, 44, 100, 150, 255]),
    (TxSize::Rtx32x8, &[1, 2, 9, 35, 106, 107, 108, 150, 255]),
    (
        TxSize::Tx32x32,
        &[1, 2, 9, 35, 36, 100, 134, 135, 136, 137, 300, 1023],
    ),
];

#[test]
fn buyuk_bloklar_tarama_oneki_skaler_bit_duzeyi() {
    let dsp = DspDispatch::select(CpuFlags::detect());
    if dsp.avx512icl_token().is_none() {
        return;
    }
    let simd = dsp.for_bit_depth(BitDepth::Eight).itx().itxfm_add;
    let skaler = ItxDsp::scalar_for(BitDepth::Eight).itxfm_add;
    let mut rng = Rng(0x5331_0001_2026_1204);
    for (tx, eobler) in PAKETLI {
        let (w, h) = (tx.width(), tx.height());
        let (sw, sh) = (w.min(32), h.min(32));
        let sc = tarama(tx);
        let f = simd[tx.index()][TxType::DctDct.index()];
        let g = skaler[tx.index()][TxType::DctDct.index()];
        let mut liste: Vec<usize> = eobler.iter().copied().filter(|&e| e < sw * sh).collect();
        for _ in 0..24 {
            liste.push(rng.u64() as usize % (sw * sh));
        }
        for eob in liste {
            for tur in 0..3 {
                // Taşma olmasın: genlik eob ile ters orantılı (ara değerler i16'ya sığar).
                let genlik = (24_000 / (eob as i32 + 8)).clamp(3, 1500);
                let mut c = [0i32; 1024];
                for &rc in &sc[..=eob] {
                    let v = rng.aralik(-genlik, genlik);
                    c[usize::from(rc) & 0x3ff] = if tur == 1 && v == 0 { 1 } else { v };
                }
                let stride = if tur == 2 { w + 7 } else { w };
                let mut ref_dst = vec![0u8; (h - 1) * stride + w];
                for v in &mut ref_dst {
                    *v = rng.u64() as u8;
                }
                let mut simd_dst = ref_dst.clone();
                let mut c_ref = c;
                let mut c_simd = c;
                g(
                    &mut ref_dst,
                    stride,
                    &mut c_ref,
                    eob,
                    tx,
                    TxType::DctDct,
                    BitDepth::Eight,
                );
                f(
                    &mut simd_dst,
                    stride,
                    &mut c_simd,
                    eob,
                    tx,
                    TxType::DctDct,
                    BitDepth::Eight,
                );
                assert_eq!(
                    simd_dst, ref_dst,
                    "{tx:?} eob={eob} tur={tur}: piksel != skaler"
                );
                assert!(
                    c_simd[..sw * sh].iter().all(|&v| v == 0),
                    "{tx:?} eob={eob} tur={tur}: katsayılar sıfırlanmadı"
                );
            }
        }
    }
}
