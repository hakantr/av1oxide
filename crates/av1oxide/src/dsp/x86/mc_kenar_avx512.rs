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
use crate::dsp::mc::KenarGeo;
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
/// [`crate::dsp::mc::kenar_geo`] ile `g` geometrisini doğrulamıştır (merkez
/// pencere kaynakta, `bh` satır × `bw` bayt hedefte). Satır adresleri açık
/// ofsetlerle ilerler (dilim yineleyicisi yok); parça dizinleri ve maske
/// uzunlukları blok başına bir kez kurulur.
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi")]
pub(super) fn emu_govde_icl<const NCH: usize>(
    bw: usize,
    g: KenarGeo,
    dst: &mut [u8],
    ds: usize,
    src: &[u8],
    ss: usize,
) {
    let (sol, mw) = (g.sol as i64, g.mw as i64);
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
    // Bir kaynak satırından üretilen çıkış satırı parçaları.
    // Yatay uzantı yoksa (`sol = sağ = 0`) çıkış satırı kaynağın düz kopyasıdır:
    // `vpermb` atlanır.
    let duz = g.sol == 0 && g.mw == bw;
    macro_rules! uret {
        ($so:expr) => {{
            let so: usize = $so;
            let mut v = [z; NCH];
            for j in 0..NCH {
                let w = load_u8_kn(&src[so + taban[j]..], n_in[j]);
                v[j] = if duz {
                    w
                } else {
                    _mm512_permutexvar_epi8(idx[j], w)
                };
            }
            v
        }};
    }
    macro_rules! yaz {
        ($do:expr, $v:expr) => {{
            let dof: usize = $do;
            for j in 0..NCH {
                store_u8x64_kn(&mut dst[dof + 64 * j..], $v[j], n_out[j]);
            }
        }};
    }
    let (ust, mh, alt) = (g.ust, g.mh, g.alt);
    let (mut so, mut dof) = (g.ref_row, 0usize);
    // Üst satırlar: ilk merkez satırın kopyası (bir kez üretilir).
    let mut son = uret!(so);
    for _ in 0..=ust {
        yaz!(dof, son);
        dof += ds;
    }
    for _ in 1..mh {
        so += ss;
        son = uret!(so);
        yaz!(dof, son);
        dof += ds;
    }
    // Alt satırlar: son merkez satırın kopyası.
    for _ in 0..alt {
        yaz!(dof, son);
        dof += ds;
    }
}
