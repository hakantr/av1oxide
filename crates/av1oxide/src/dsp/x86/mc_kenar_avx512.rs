//! MC `emu_edge` AVX512ICL çekirdeği (8 bpc).
//!
//! ## Sözleşme
//!
//! AVX2 gövdesiyle ([`super::mc_kenar`]) aynı: okuma yalnız kırpılmış pencere,
//! yazma yalnız hedefin `bh` satır × `bw` baytı; girişte
//! [`crate::dsp::mc::kenar_sozlesmesi`] denetlenir (giriş AVX2 modülündedir:
//! [`super::mc_kenar::emu_edge_icl_giris`]). Bu modülde `unsafe` yoktur.
//!
//! ## Yöntem
//!
//! Her çıkış satırı (`bw ≤ 192`) en çok üç 64 baytlık parçadır. Çıkış baytı
//! `i`, kaynak satırın `clamp(i - sol, 0, mw - 1)`. baytıdır (sol/sağ
//! uzantı kenar baytının yayını, merkez kopya); bu dizin her parça için blok
//! başına **bir kez** kurulur. Satır başına: maskeli yükleme (yalnız merkez
//! baytları), tek `vpermb`, maskeli saklama. Üst/alt satırlar aynı yolla,
//! kırpılmış kaynak satırından üretilir (ilk/son merkez satırın kopyası).

#![forbid(unsafe_code)]
#![allow(clippy::too_many_arguments)]

use super::mem::{load_u8_kn, load_u8x64, store_u8x64_kn};
use core::arch::x86_64::{
    _mm512_adds_epu8, _mm512_min_epu8, _mm512_permutexvar_epi8, _mm512_set1_epi8,
    _mm512_setzero_si512, _mm512_sub_epi8, _mm512_subs_epu8,
};

/// `[0, 1, …, 63]`.
const fn iota() -> [u8; 64] {
    let mut v = [0u8; 64];
    let mut i = 0;
    while i < 64 {
        v[i] = i as u8;
        i += 1;
    }
    v
}

static IOTA: [u8; 64] = iota();

/// `NCH` (1–3) parçalık `emu_edge` gövdesi; çağıran `bw ≤ 64 · NCH` ve
/// [`crate::dsp::mc::kenar_sozlesmesi`]'ni doğrulamıştır.
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi")]
pub(super) fn emu_govde_icl<const NCH: usize>(
    bw: usize,
    bh: usize,
    iw: usize,
    ih: usize,
    x: i32,
    y: i32,
    dst: &mut [u8],
    ds: usize,
    src: &[u8],
    ss: usize,
) {
    let [bw_i, bh_i, iw_i, ih_i] = [bw, bh, iw, ih].map(|v| v as i64);
    let (x64, y64) = (i64::from(x), i64::from(y));
    let sol = (-x64).clamp(0, bw_i - 1);
    let sag = (x64 + bw_i - iw_i).clamp(0, bw_i - 1);
    let ust = (-y64).clamp(0, bh_i - 1);
    let alt = (y64 + bh_i - ih_i).clamp(0, bh_i - 1);
    let (mw, mh) = (bw_i - sol - sag, bh_i - ust - alt);
    let ref_row = y64.clamp(0, ih_i - 1) as usize * ss + x64.clamp(0, iw_i - 1) as usize;
    let iota = load_u8x64(&IOTA);
    let z = _mm512_setzero_si512();
    let top = _mm512_set1_epi8((mw - 1) as i8);
    let mut idx = [z; NCH];
    let mut taban = [0usize; NCH];
    let mut n_in = [0usize; NCH];
    let mut n_out = [0usize; NCH];
    for j in 0..NCH {
        // Çıkış baytı `i` → kaynak `clamp(i + a, 0, mw - 1)`.
        let a = 64 * j as i64 - sol;
        let t = if a >= 0 {
            _mm512_adds_epu8(iota, _mm512_set1_epi8(a as u8 as i8))
        } else {
            _mm512_subs_epu8(iota, _mm512_set1_epi8((-a) as u8 as i8))
        };
        let b = a.clamp(0, mw - 1);
        idx[j] = _mm512_sub_epi8(_mm512_min_epu8(t, top), _mm512_set1_epi8(b as u8 as i8));
        taban[j] = b as usize;
        n_in[j] = (mw - b).min(64) as usize;
        n_out[j] = (bw - 64 * j).min(64);
    }
    // Satır parçaları: `v` = bir kaynak satırından üretilen çıkış satırı.
    macro_rules! uret {
        ($satir:expr) => {{
            let satir: &[u8] = $satir;
            let mut v = [z; NCH];
            for j in 0..NCH {
                let w = load_u8_kn(&satir[taban[j]..], n_in[j]);
                v[j] = _mm512_permutexvar_epi8(idx[j], w);
            }
            v
        }};
    }
    macro_rules! yaz {
        ($drow:expr, $v:expr) => {{
            let drow: &mut [u8] = $drow;
            for j in 0..NCH {
                store_u8x64_kn(&mut drow[64 * j..], $v[j], n_out[j]);
            }
        }};
    }
    let mut dsat = dst.chunks_mut(ds);
    let mut ksat = src[ref_row..].chunks(ss);
    let (ust, mh, alt) = (ust as usize, mh as usize, alt as usize);
    // Üst satırlar: ilk merkez satırın kopyası (bir kez üretilir).
    let mut son = uret!(ksat.next().expect("kaynak satırı"));
    for _ in 0..ust {
        yaz!(dsat.next().expect("hedef satırı"), son);
    }
    yaz!(dsat.next().expect("hedef satırı"), son);
    for _ in 1..mh {
        son = uret!(ksat.next().expect("kaynak satırı"));
        yaz!(dsat.next().expect("hedef satırı"), son);
    }
    // Alt satırlar: son merkez satırın kopyası.
    for _ in 0..alt {
        yaz!(dsat.next().expect("hedef satırı"), son);
    }
}
