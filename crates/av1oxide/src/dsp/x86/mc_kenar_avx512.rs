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

use super::mem::{load_i16x32, load_u8_kn, load_u8x64, store_u8x64_kn};
use crate::dsp::mc::KenarGeo;
use core::arch::x86_64::{
    _mm512_add_epi16, _mm512_adds_epu8, _mm512_and_si512, _mm512_castsi256_si512,
    _mm512_cvtepi16_epi8, _mm512_inserti64x4, _mm512_max_epi16, _mm512_min_epi16, _mm512_min_epu8,
    _mm512_permutexvar_epi8, _mm512_set1_epi8, _mm512_set1_epi16, _mm512_setzero_si512,
    _mm512_sub_epi8, _mm512_sub_epi16, _mm512_subs_epu8,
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
pub(super) fn emu_govde_icl<const NCH: usize, const HIZLI: bool>(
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
                let w = if HIZLI {
                    // Kaynak satırından 64 baytın tamamı okunabilir (blok başına denetlendi).
                    let a: &[u8; 64] = src[so + taban[j]..][..64].try_into().unwrap();
                    load_u8x64(a)
                } else {
                    load_u8_kn(&src[so + taban[j]..], n_in[j])
                };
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

/// `bw ≤ 64` (tek parça) `emu_edge` gövdesi: [`emu_govde_icl`]`::<1, _>`'in dizi/döngü kurulumu
/// atılmış hâli (blok başına sabit iş: bir dizin vektörü + iki maske). Çağıran `g` geometrisini
/// [`crate::dsp::mc::kenar_geo`] ile ya da eşdeğer denetimle doğrulamıştır.
/// `HIZLI`: kaynak satırından 64 baytın tamamı okunabilir (maskesiz yükleme).
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi")]
pub(super) fn emu_govde_1<const HIZLI: bool>(
    bw: usize,
    g: KenarGeo,
    dst: &mut [u8],
    ds: usize,
    src: &[u8],
    ss: usize,
) {
    let mw = g.mw;
    // Çıkış baytı `i` → kaynak `clamp(i - sol, 0, mw - 1)`.
    let t = _mm512_subs_epu8(load_u8x64(&IOTA), _mm512_set1_epi8(g.sol as i8));
    let idx = _mm512_min_epu8(t, _mm512_set1_epi8((mw - 1) as i8));
    let duz = g.sol == 0 && mw == bw;
    macro_rules! uret {
        ($so:expr) => {{
            let so: usize = $so;
            let w = if HIZLI {
                let a: &[u8; 64] = src[so..][..64].try_into().unwrap();
                load_u8x64(a)
            } else {
                load_u8_kn(&src[so..], mw)
            };
            if duz {
                w
            } else {
                _mm512_permutexvar_epi8(idx, w)
            }
        }};
    }
    macro_rules! yaz {
        ($do:expr, $v:expr) => {
            store_u8x64_kn(&mut dst[$do..], $v, bw)
        };
    }
    let (mut so, mut dof) = (g.ref_row, 0usize);
    let mut son = uret!(so);
    for _ in 0..=g.ust {
        yaz!(dof, son);
        dof += ds;
    }
    for _ in 1..g.mh {
        so += ss;
        son = uret!(so);
        yaz!(dof, son);
        dof += ds;
    }
    for _ in 0..g.alt {
        yaz!(dof, son);
        dof += ds;
    }
}

/// `[0, 1, …, 31]` ve `[32, …, 63]` (`i16`).
const fn iota16(taban: i16) -> [i16; 32] {
    let mut v = [0i16; 32];
    let mut i = 0;
    while i < 32 {
        v[i] = taban + i as i16;
        i += 1;
    }
    v
}

static IOTA16_ALT: [i16; 32] = iota16(0);
static IOTA16_UST: [i16; 32] = iota16(32);

/// 16 bpc (`u16` piksel) `NCH` (1–5) parçalık `emu_edge` gövdesi: 8 bpc
/// gövdesiyle ([`emu_govde_icl`]) aynı yöntem, bayt biriminde. Sol/sağ uzantı
/// kenar **pikselinin** (2 bayt) yayınıdır: çıkış baytı `g` için kaynak bayt
/// `t = g − sol` (bayt) `max(t, g & 1)` ile alttan, `min(t, (mw − 2) + (g & 1))`
/// ile üstten kırpılır; bayt eşliği korunur. Bayt dizinleri 255'i aşabildiğinden
/// `i16` kayarda hesaplanıp `vpmovwb` ile baytlara indirilir (blok başına bir
/// kez). Çağıran `bw ≤ 160` ve [`crate::dsp::mc::kenar_geo16`] ile `g`
/// geometrisini doğrulamıştır (`g.sol`, `g.mw` piksel; `g.ref_row` bayt).
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi")]
pub(super) fn emu_govde_icl16<const NCH: usize>(
    bw: usize,
    g: KenarGeo,
    dst: &mut [u8],
    ds: usize,
    src: &[u8],
    ss: usize,
) {
    let (sol, mw) = (2 * g.sol as i64, 2 * g.mw as i64);
    let bw_b = 2 * bw;
    let z = _mm512_setzero_si512();
    let alt = load_i16x32(&IOTA16_ALT);
    let ust = load_i16x32(&IOTA16_UST);
    let bir = _mm512_set1_epi16(1);
    let (par_a, par_u) = (_mm512_and_si512(alt, bir), _mm512_and_si512(ust, bir));
    let ust_sinir = _mm512_set1_epi16((mw - 2) as i16);
    let (top_a, top_u) = (
        _mm512_add_epi16(ust_sinir, par_a),
        _mm512_add_epi16(ust_sinir, par_u),
    );
    let mut idx = [z; NCH];
    let mut taban = [0usize; NCH];
    let mut n_in = [0usize; NCH];
    let mut n_out = [0usize; NCH];
    for j in 0..NCH {
        // Çıkış baytı `i` (parça içi) → kaynak `clamp(i + a, …)` (bayt eşliği korunur).
        let a = 64 * j as i64 - sol;
        let b = a.clamp(0, mw - 2);
        let ta = _mm512_add_epi16(alt, _mm512_set1_epi16(a as i16));
        let tu = _mm512_add_epi16(ust, _mm512_set1_epi16(a as i16));
        let fark = _mm512_set1_epi16(b as i16);
        let ra = _mm512_sub_epi16(_mm512_min_epi16(_mm512_max_epi16(ta, par_a), top_a), fark);
        let ru = _mm512_sub_epi16(_mm512_min_epi16(_mm512_max_epi16(tu, par_u), top_u), fark);
        idx[j] = _mm512_inserti64x4::<1>(
            _mm512_castsi256_si512(_mm512_cvtepi16_epi8(ra)),
            _mm512_cvtepi16_epi8(ru),
        );
        taban[j] = b as usize;
        n_in[j] = (mw - b).min(64) as usize;
        n_out[j] = (bw_b - 64 * j).min(64);
    }
    // Yatay uzantı yoksa (`sol = sağ = 0`) çıkış satırı kaynağın düz kopyasıdır.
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
    let (ust_n, mh, alt_n) = (g.ust, g.mh, g.alt);
    let (mut so, mut dof) = (g.ref_row, 0usize);
    let mut son = uret!(so);
    for _ in 0..=ust_n {
        yaz!(dof, son);
        dof += ds;
    }
    for _ in 1..mh {
        so += ss;
        son = uret!(so);
        yaz!(dof, son);
        dof += ds;
    }
    for _ in 0..alt_n {
        yaz!(dof, son);
        dof += ds;
    }
}
