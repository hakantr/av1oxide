//! MC `emu_edge` AVX2 çekirdeği (8 bpc) — F4-MC b (P33).
//!
//! ## Sözleşme
//!
//! `src` referans düzleminin sol üstü, `(x, y)` bloğun düzlemdeki konumu
//! (negatif olabilir). Kullanılan değerler yalnız kırpılmış pencere `iclip(y, 0, ih−1) ..
//! +merkez_h` × `iclip(x, 0, iw−1) .. +merkez_w`'den gelir (skalerle aynı). Satır kurucu
//! ([`satir_kurucu`]) kaynak dilimi yetiyorsa merkez satırın sonundan 15 bayta kadar
//! fazlasını okur ve atar; yetmiyorsa pencere dışına okumayan parça yolu kullanılır. Yazma
//! yalnız hedefin `bh` satır × `bw` baytıdır. Girişte O(1) denetim: önce çözücünün değer
//! aralığı için kısa yol ([`hizli_bolum`], geometriyi de verir), olmazsa
//! [`crate::dsp::mc::kenar_sozlesmesi`]:
//! boyutlar ≥ 1, `dst_stride ≥ bw`, hedef `(bh−1)·ds + bw` bayt, pencere
//! kaynak diliminin içinde, kenar uzantıları blok içinde (skaler gövdenin
//! `debug_assert`leri). Sözleşme dışı girdi skalere devreder ve sayılır.
//!
//! ## Yöntem
//!
//! **Satır kurucu** (`4 ≤ bw ≤ 32`): çıktı satırı iki örtüşen `K` ∈ {4, 8, 16} baytlık
//! parçadır (`0` ve `bw − K`). Her parça kaynak satırdan tek 16 baytlık yükleme ve `pshufb`
//! ile kurulur; dizin `kırp(konum − sol, 0, mw − 1)` blok başına bir kez hesaplanır, böylece
//! sol/sağ uzantı ve merkez aynı komutla çıkar. Üst satırlar ilk, alt satırlar son merkez
//! satırın yazmaçtaki kopyasıdır (yalnız saklama).
//!
//! **Parça yolu** (dav1d `mc_avx2.asm` `emu_edge` yaklaşımı: önce merkez, sonra kenarlar;
//! diğer genişlikler): merkez satırlar 32/16 baytlık parçalarla kopyalanır; `n` baytlık bir
//! kopyanın ya da doldurmanın son parçası `n − 32` (`n − 16`, …) konumundan
//! **örtüşerek** yazılır — okuma ve yazma bölgenin içinde kalır. Sol/sağ
//! uzantı kenar baytının yayınıyla, üst/alt satırlar ilk/son görünür satırın
//! kopyasıyla doldurulur.

#![allow(unsafe_code)]
#![allow(clippy::too_many_arguments)]

use super::mem::{chunk, chunk_mut, load_u8x16, store_u8x4, store_u8x8, store_u8x16, store_u8x32};
use crate::cpu::{Avx2Token, Avx512IclToken};
use crate::dsp::mc::{EmuEdgeFn, kenar_geo, kenar_sozlesmesi, skaler_devri_say};
use crate::dsp::scalar::mc as scalar;
use crate::frame::BitDepth;
use core::arch::x86_64::{
    __m128i, _mm_add_epi8, _mm_min_epu8, _mm_set1_epi8, _mm_setr_epi8, _mm_shuffle_epi8,
    _mm_sub_epi8, _mm_subs_epu8, _mm256_set_m128i, _mm256_set1_epi8,
};

/// Kopya sınıfı: `n` baytı bir döngüyle (32) ya da iki örtüşen parçayla
/// (16/8/4) kapsayan parça boyu; `n < 4` için 1 (bayt bayt).
const fn sinif(n: usize) -> usize {
    if n >= 32 {
        32
    } else if n >= 16 {
        16
    } else if n >= 8 {
        8
    } else if n >= 4 {
        4
    } else {
        1
    }
}

/// `d` ← `s` (eşit uzunluk `n`, `sinif(n) == K`). `K = 32`'de 32 baytlık
/// parçalar, son parça **örtüşerek** `n − 32`'den; `K` 16/8/4'te iki örtüşen
/// parça (`0` ve `n − K`); `K = 1`'de (`n` 1–3) bayt bayt. Okuma ve yazma dilimlerin
/// içinde kalır. Sınıf blok başına bir kez seçilir (satır döngüsünde dal yok).
#[target_feature(enable = "avx2")]
#[inline]
fn kopyala<const K: usize>(d: &mut [u8], s: &[u8]) {
    let n = d.len();
    match K {
        32 => {
            let y32 =
                |k: usize| _mm256_set_m128i(load_u8x16(chunk(s, k + 16)), load_u8x16(chunk(s, k)));
            let mut k = 0;
            while k + 32 < n {
                store_u8x32(chunk_mut(d, k), y32(k));
                k += 32;
            }
            store_u8x32(chunk_mut(d, n - 32), y32(n - 32));
        }
        16 => {
            let (a, b) = (load_u8x16(chunk(s, 0)), load_u8x16(chunk(s, n - 16)));
            store_u8x16(chunk_mut(d, 0), a);
            store_u8x16(chunk_mut(d, n - 16), b);
        }
        8 => {
            let (a, b) = (*chunk::<u8, 8>(s, 0), *chunk::<u8, 8>(s, n - 8));
            *chunk_mut::<u8, 8>(d, 0) = a;
            *chunk_mut::<u8, 8>(d, n - 8) = b;
        }
        4 => {
            let (a, b) = (*chunk::<u8, 4>(s, 0), *chunk::<u8, 4>(s, n - 4));
            *chunk_mut::<u8, 4>(d, 0) = a;
            *chunk_mut::<u8, 4>(d, n - 4) = b;
        }
        _ => {
            // 1–3 bayt: açık koşullu yazma (döngü kütüphane `memcpy`
            // çağrısına dönüşüyordu).
            d[0] = s[0];
            if n > 1 {
                d[1] = s[1];
            }
            if n > 2 {
                d[2] = s[2];
            }
        }
    }
}

/// `d` ← `b` (yayın); `n = d.len() ≥ 1`, son parça örtüşür.
#[target_feature(enable = "avx2")]
#[inline]
fn doldur(d: &mut [u8], b: u8) {
    let n = d.len();
    if n >= 32 {
        let v = _mm256_set1_epi8(b as i8);
        let mut k = 0;
        while k + 32 < n {
            store_u8x32(chunk_mut(d, k), v);
            k += 32;
        }
        store_u8x32(chunk_mut(d, n - 32), v);
    } else if n >= 16 {
        let v = _mm_set1_epi8(b as i8);
        store_u8x16(chunk_mut(d, 0), v);
        store_u8x16(chunk_mut(d, n - 16), v);
    } else if n >= 8 {
        let v = _mm_set1_epi8(b as i8);
        store_u8x8(chunk_mut(d, 0), v);
        store_u8x8(chunk_mut(d, n - 8), v);
    } else if n >= 4 {
        let v = _mm_set1_epi8(b as i8);
        store_u8x4(chunk_mut(d, 0), v);
        store_u8x4(chunk_mut(d, n - 4), v);
    } else {
        d[0] = b;
        if n > 1 {
            d[1] = b;
        }
        if n > 2 {
            d[2] = b;
        }
    }
}

/// Bloğun bölümleri (skaler gövdeyle aynı kırpma).
#[derive(Clone, Copy)]
struct Bolum {
    bw: usize,
    ust: usize,
    mh: usize,
    alt: usize,
    sol: usize,
    sag: usize,
    mw: usize,
    ref_row: usize,
}

/// Kenar dolgusunun yazılacağı uzunluk: `n` tek parçaya (4/8/16/32) genişler,
/// ama merkezin karşı ucunu (`sinir`) aşmaz; taşan baytları merkez kopyası ezer.
const fn genis(n: usize, sinir: usize) -> usize {
    let k = if n <= 4 {
        4
    } else if n <= 8 {
        8
    } else if n <= 16 {
        16
    } else if n <= 32 {
        32
    } else {
        n
    };
    if k < sinir { k } else { sinir }
}

/// Merkez satırlar (`M = sinif(mw)`): önce sol/sağ dolgu, sonra merkez kopyası.
#[target_feature(enable = "avx2")]
fn merkez<const M: usize>(b: Bolum, dst: &mut [u8], ds: usize, src: &[u8], ss: usize) {
    let (k_sol, k_sag) = (genis(b.sol, b.sol + b.mw), genis(b.sag, b.sag + b.mw));
    for r in 0..b.mh {
        let s0 = b.ref_row + r * ss;
        let satir = &mut dst[(b.ust + r) * ds..(b.ust + r) * ds + b.bw];
        let kaynak = &src[s0..s0 + b.mw];
        if b.sol > 0 {
            doldur(&mut satir[..k_sol], kaynak[0]);
        }
        if b.sag > 0 {
            doldur(&mut satir[b.bw - k_sag..], kaynak[b.mw - 1]);
        }
        kopyala::<M>(&mut satir[b.sol..b.sol + b.mw], kaynak);
    }
}

/// Üst/alt satırlar (`B = sinif(bw)`): ilk/son görünür satırın kopyası.
#[target_feature(enable = "avx2")]
fn dikey<const B: usize>(b: Bolum, dst: &mut [u8], ds: usize) {
    let bw = b.bw;
    // Üst: hedef satırlar kaynaktan önce.
    if b.ust > 0 {
        let (once, sonra) = dst.split_at_mut(b.ust * ds);
        let kaynak = &sonra[..bw];
        for r in 0..b.ust {
            kopyala::<B>(&mut once[r * ds..r * ds + bw], kaynak);
        }
    }
    // Alt: hedef satırlar kaynaktan sonra.
    if b.alt > 0 {
        let son = (b.ust + b.mh - 1) * ds;
        let (once, sonra) = dst.split_at_mut(son + ds);
        let kaynak = &once[son..son + bw];
        for r in 0..b.alt {
            kopyala::<B>(&mut sonra[r * ds..r * ds + bw], kaynak);
        }
    }
}

/// Satır kurucu parçasının karışım dizini ve kaynak tabanı: `poz`'daki 16 çıktı baytı için
/// `kaynak[taban + dizin[i]] = kaynak[kırp(poz + i − sol, 0, mw − 1)]`,
/// `taban = kırp(poz − sol, 0, mw − 1)`; kırpma tekdüze olduğundan dizin `0..=15`.
/// `bw ≤ 32`: `poz + 15`, `sol`, `mw − 1` bayta sığar (işaretsiz bayt aritmetiği taşmaz).
#[target_feature(enable = "avx2")]
#[inline]
fn parca_dizini(b: &Bolum, poz: usize) -> (__m128i, usize) {
    let taban = poz.saturating_sub(b.sol).min(b.mw - 1);
    let rampa = _mm_setr_epi8(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
    let v = _mm_add_epi8(rampa, _mm_set1_epi8(poz as u8 as i8));
    let v = _mm_subs_epu8(v, _mm_set1_epi8(b.sol as u8 as i8));
    let v = _mm_min_epu8(v, _mm_set1_epi8((b.mw - 1) as u8 as i8));
    (_mm_sub_epi8(v, _mm_set1_epi8(taban as u8 as i8)), taban)
}

/// Satır kurucu (`K` ∈ {4, 8, 16}, `K ≤ bw ≤ 2K ≤ 32`): satır `y`'nin kaynağı merkez satır
/// `kırp(y − üst, 0, mh − 1)`; iki parça (`0` ve `bw − K`) yazmaçta kurulur. Üst ve alt
/// satırlar yazmaçtaki ilk/son satırın saklamasıdır. Çağıran
/// `ref_row + (mh − 1)·ss + mw + 15 ≤ src.len()` olduğunu denetlemiştir (yükleme
/// `taban + 16 ≤ mw + 15`).
#[target_feature(enable = "avx2")]
#[inline]
fn satir_kurucu<const K: usize>(b: Bolum, dst: &mut [u8], ds: usize, src: &[u8], ss: usize) {
    let (d0, t0) = parca_dizini(&b, 0);
    let p1 = b.bw - K;
    let (d1, t1) = parca_dizini(&b, p1);
    macro_rules! kur {
        ($s:expr) => {
            (
                _mm_shuffle_epi8(load_u8x16(chunk(src, $s + t0)), d0),
                _mm_shuffle_epi8(load_u8x16(chunk(src, $s + t1)), d1),
            )
        };
    }
    macro_rules! yaz {
        ($satir:expr, $v:expr) => {
            match K {
                16 => {
                    store_u8x16(chunk_mut($satir, 0), $v.0);
                    store_u8x16(chunk_mut($satir, p1), $v.1);
                }
                8 => {
                    store_u8x8(chunk_mut($satir, 0), $v.0);
                    store_u8x8(chunk_mut($satir, p1), $v.1);
                }
                _ => {
                    store_u8x4(chunk_mut($satir, 0), $v.0);
                    store_u8x4(chunk_mut($satir, p1), $v.1);
                }
            }
        };
    }
    let mut satirlar = dst.chunks_mut(ds);
    let ilk = kur!(b.ref_row);
    for satir in satirlar.by_ref().take(b.ust) {
        yaz!(satir, ilk);
    }
    let mut v = ilk;
    let mut s = b.ref_row;
    for satir in satirlar.by_ref().take(b.mh) {
        v = kur!(s);
        yaz!(satir, v);
        s += ss;
    }
    for satir in satirlar.take(b.alt) {
        yaz!(satir, v);
    }
}

/// Kısa yol ön denetimi ve geometri: çözücünün değer aralığında (`bw ≤ 192`, `bh ≤ 255`,
/// düzlem boyutları 1..=65536, adımlar < 2^32) [`kenar_sozlesmesi`] ile aynı koşullar,
/// taşmasız tek geçişte. `Some` ise sözleşme sağlanır; `None` genel denetime düşer (sonuç
/// aynı).
#[inline(always)]
fn hizli_bolum(
    bw: usize,
    bh: usize,
    iw: usize,
    ih: usize,
    x: i32,
    y: i32,
    dst_len: usize,
    ds: usize,
    src_len: usize,
    ss: usize,
) -> Option<Bolum> {
    let kucuk = (bw.wrapping_sub(1) < 192)
        & (bh.wrapping_sub(1) < 255)
        & (iw.wrapping_sub(1) < 65_536)
        & (ih.wrapping_sub(1) < 65_536)
        & ((ds | ss) >> 32 == 0);
    if !kucuk {
        return None;
    }
    let [bw_i, bh_i, iw_i, ih_i] = [bw, bh, iw, ih].map(|v| v as i64);
    let (x, y) = (i64::from(x), i64::from(y));
    let sol = (-x).clamp(0, bw_i - 1);
    let sag = (x + bw_i - iw_i).clamp(0, bw_i - 1);
    let ust = (-y).clamp(0, bh_i - 1);
    let alt = (y + bh_i - ih_i).clamp(0, bh_i - 1);
    let (mw, mh) = (bw_i - sol - sag, bh_i - ust - alt);
    if mw < 1 || mh < 1 || ds < bw || dst_len < (bh - 1) * ds + bw {
        return None;
    }
    let (mw, mh) = (mw as usize, mh as usize);
    let ref_row = y.clamp(0, ih_i - 1) as usize * ss + x.clamp(0, iw_i - 1) as usize;
    if src_len < ref_row + (mh - 1) * ss + mw {
        return None;
    }
    Some(Bolum {
        bw,
        ust: ust as usize,
        mh,
        alt: alt as usize,
        sol: sol as usize,
        sag: sag as usize,
        mw,
        ref_row,
    })
}

/// Gövde (geometri hazır): `4 ≤ bw ≤ 32` ve kaynak dilimi satır kurucunun fazla okumasına
/// yetiyorsa [`satir_kurucu`], değilse parça yolu.
#[target_feature(enable = "avx2")]
fn emu_govde_b(b: Bolum, dst: &mut [u8], ds: usize, src: &[u8], ss: usize) {
    let kurucu = (4..=32).contains(&b.bw)
        && (b.ref_row + (b.mh - 1) * ss)
            .checked_add(b.mw + 15)
            .is_some_and(|v| v <= src.len());
    if kurucu {
        return if b.bw >= 16 {
            satir_kurucu::<16>(b, dst, ds, src, ss)
        } else if b.bw >= 8 {
            satir_kurucu::<8>(b, dst, ds, src, ss)
        } else {
            satir_kurucu::<4>(b, dst, ds, src, ss)
        };
    }
    let (ust, alt) = (b.ust, b.alt);
    match sinif(b.mw) {
        32 => merkez::<32>(b, dst, ds, src, ss),
        16 => merkez::<16>(b, dst, ds, src, ss),
        8 => merkez::<8>(b, dst, ds, src, ss),
        4 => merkez::<4>(b, dst, ds, src, ss),
        _ => merkez::<1>(b, dst, ds, src, ss),
    }
    if ust + alt > 0 {
        match sinif(b.bw) {
            32 => dikey::<32>(b, dst, ds),
            16 => dikey::<16>(b, dst, ds),
            8 => dikey::<8>(b, dst, ds),
            4 => dikey::<4>(b, dst, ds),
            _ => dikey::<1>(b, dst, ds),
        }
    }
}

/// Genel denetimden ([`kenar_sozlesmesi`]) geçmiş girdinin geometrisi.
#[inline]
fn bolum_genel(bw: usize, bh: usize, iw: usize, ih: usize, x: i32, y: i32, ss: usize) -> Bolum {
    let [bw_i, bh_i, iw_i, ih_i] = [bw, bh, iw, ih].map(|v| v as i64);
    let (x64, y64) = (i64::from(x), i64::from(y));
    let sol = (-x64).clamp(0, bw_i - 1) as usize;
    let sag = (x64 + bw_i - iw_i).clamp(0, bw_i - 1) as usize;
    let ust = (-y64).clamp(0, bh_i - 1) as usize;
    let alt = (y64 + bh_i - ih_i).clamp(0, bh_i - 1) as usize;
    Bolum {
        bw,
        ust,
        mh: bh - ust - alt,
        alt,
        sol,
        sag,
        mw: bw - sol - sag,
        ref_row: y64.clamp(0, ih_i - 1) as usize * ss + x64.clamp(0, iw_i - 1) as usize,
    }
}

fn emu_edge_giris(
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
    bd: BitDepth,
    bdmax: u16,
) {
    // Önce çözücünün değer aralığı için kısa yol (geometri birlikte), olmazsa genel denetim.
    let hizli = if bd == BitDepth::Eight {
        hizli_bolum(bw, bh, iw, ih, x, y, dst.len(), ds, src.len(), ss)
    } else {
        None
    };
    let b = match hizli {
        Some(b) => b,
        None if bd == BitDepth::Eight
            && kenar_sozlesmesi(bw, bh, iw, ih, x, y, dst.len(), ds, src.len(), ss) =>
        {
            bolum_genel(bw, bh, iw, ih, x, y, ss)
        }
        None => {
            skaler_devri_say();
            return match bd {
                BitDepth::Eight => {
                    scalar::emu_edge::<8>(bw, bh, iw, ih, x, y, dst, ds, src, ss, bd, bdmax)
                }
                BitDepth::Ten => {
                    scalar::emu_edge::<10>(bw, bh, iw, ih, x, y, dst, ds, src, ss, bd, bdmax)
                }
                BitDepth::Twelve => {
                    scalar::emu_edge::<12>(bw, bh, iw, ih, x, y, dst, ds, src, ss, bd, bdmax)
                }
            };
        }
    };
    // SAFETY: (1) ISA: bu işlevin adresi yalnız `Avx2Token` ile verilir
    // (`emu_edge_fn`); belirteç AVX2 tespiti + maske izninin kanıtıdır. (2) sınır:
    // `hizli_bolum` ya da `kenar_sozlesmesi` kırpılmış okuma penceresini kaynak diliminde ve
    // hedefte `bh` satır × `bw` baytı kapsar; erişimler denetimlidir. (3) hizalama/takma
    // ad: `dst` tek `&mut`, `src` `&`; ödünç kuralları çakışmayı dışlar.
    unsafe { emu_govde_b(b, dst, ds, src, ss) }
}

/// `emu_edge` AVX2 yuvası (yalnız belirteçle).
#[must_use]
pub fn emu_edge_fn(_avx2: Avx2Token) -> EmuEdgeFn {
    emu_edge_giris
}

/// AVX512ICL `emu_edge` girişi: [`emu_edge_giris`] ile aynı sözleşme denetimi;
/// `bw ≤ 192` bloklar [`super::mc_kenar_avx512`] gövdesine (parça sayısı sabit),
/// daha genişler AVX2 gövdesine gider.
fn emu_edge_icl_giris(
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
    bd: BitDepth,
    bdmax: u16,
) {
    let geo = if bd == BitDepth::Eight && bw <= 192 {
        kenar_geo(bw, bh, iw, ih, x, y, dst.len(), ds, src.len(), ss)
    } else {
        None
    };
    let Some(g) = geo else {
        return emu_edge_giris(bw, bh, iw, ih, x, y, dst, ds, src, ss, bd, bdmax);
    };
    // SAFETY: (1) ISA: bu işlevin adresi yalnız `Avx512IclToken` ile verilir
    // (`emu_edge_icl_fn`); belirteç AVX512ICL (VBMI dahil) tespiti + maske
    // izninin kanıtıdır. (2) sınır: `kenar_geo` (= `kenar_sozlesmesi`) kırpılmış
    // okuma penceresini kaynak diliminde ve hedefte `bh` satır × `bw` baytı
    // kapsar; erişimler maskeli yükleme/saklama yardımcılarıyla ve dilim
    // denetimlidir. (3) hizalama/takma ad: hizasız erişim; `dst` tek `&mut`,
    // `src` `&`.
    unsafe {
        use super::mc_kenar_avx512::emu_govde_icl;
        // En kötü satır okuması: son merkez satırın `mw + 64` baytı (maskesiz 64 baytlık yükleme).
        let hizli = g
            .ref_row
            .checked_add((g.mh - 1) * ss)
            .and_then(|v| v.checked_add(g.mw + 64))
            .is_some_and(|v| v <= src.len());
        macro_rules! cagir {
            ($n:literal) => {
                if hizli {
                    emu_govde_icl::<$n, true>(bw, g, dst, ds, src, ss)
                } else {
                    emu_govde_icl::<$n, false>(bw, g, dst, ds, src, ss)
                }
            };
        }
        if bw <= 64 {
            if hizli {
                super::mc_kenar_avx512::emu_govde_1::<true>(bw, g, dst, ds, src, ss)
            } else {
                super::mc_kenar_avx512::emu_govde_1::<false>(bw, g, dst, ds, src, ss)
            }
        } else if bw <= 128 {
            cagir!(2)
        } else {
            cagir!(3)
        }
    }
}

/// Çözücünün doğrudan `emu_edge` girişi (`decode::intra::mc_kenar_icl`, 8 bpc): işlev işaretçisini,
/// bit derinliği denetimini ve genel [`kenar_geo`] taşma denetimlerini atlar. Girdiler çözücünün
/// kendi sınırlı değerleridir (`bw ≤ 192`, `bh ≤ 255`, düzlem boyutları 1..=65536, adımlar < 2^32);
/// bunlardan biri sağlanmazsa genel girişe düşer. Çıktı [`emu_edge_icl_giris`] ile birebir aynıdır.
#[inline(never)]
pub(crate) fn emu_edge_icl_dogrudan(
    _avx512: Avx512IclToken,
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
    let kucuk = (bw.wrapping_sub(1) < 192)
        & (bh.wrapping_sub(1) < 255)
        & (iw.wrapping_sub(1) < 65_536)
        & (ih.wrapping_sub(1) < 65_536)
        & ((ds | ss) >> 32 == 0);
    if !kucuk {
        return emu_edge_icl_giris(bw, bh, iw, ih, x, y, dst, ds, src, ss, BitDepth::Eight, 255);
    }
    let [bw_i, bh_i, iw_i, ih_i] = [bw, bh, iw, ih].map(|v| v as i64);
    let (x, y) = (i64::from(x), i64::from(y));
    let sol = (-x).clamp(0, bw_i - 1);
    let sag = (x + bw_i - iw_i).clamp(0, bw_i - 1);
    let ust = (-y).clamp(0, bh_i - 1);
    let alt = (y + bh_i - ih_i).clamp(0, bh_i - 1);
    let (mw, mh) = (bw_i - sol - sag, bh_i - ust - alt);
    let (cx, cy) = (x.clamp(0, iw_i - 1) as usize, y.clamp(0, ih_i - 1) as usize);
    let (mw_u, mh_u) = (mw as usize, mh as usize);
    let ref_row = cy * ss + cx;
    if mw < 1
        || mh < 1
        || ds < bw
        || dst.len() < (bh - 1) * ds + bw
        || src.len() < (cy + mh_u - 1) * ss + cx + mw_u
    {
        return emu_edge_icl_giris(
            bw,
            bh,
            iw,
            ih,
            x as i32,
            y as i32,
            dst,
            ds,
            src,
            ss,
            BitDepth::Eight,
            255,
        );
    }
    let g = crate::dsp::mc::KenarGeo {
        sol: sol as usize,
        ust: ust as usize,
        alt: alt as usize,
        mw: mw_u,
        mh: mh_u,
        ref_row,
    };
    // En kötü satır okuması: son merkez satırın `mw + 64` baytı (maskesiz 64 baytlık yükleme).
    let hizli = ref_row + (mh_u - 1) * ss + mw_u + 64 <= src.len();
    // SAFETY: (1) ISA: `_avx512` (`Avx512IclToken`) AVX512ICL (VBMI dahil) tespiti + maske
    // izninin kanıtıdır. (2) sınır: yukarıdaki denetimler `kenar_geo` ile aynı geometriyi kurar:
    // kırpılmış okuma penceresi kaynak diliminde, hedefte `bh` satır × `bw` bayt vardır;
    // erişimler maskeli yükleme/saklama yardımcılarıyla ve dilim denetimlidir. (3) hizalama/takma
    // ad: hizasız erişim; `dst` tek `&mut`, `src` `&`.
    unsafe {
        use super::mc_kenar_avx512::{emu_govde_1, emu_govde_icl};
        if bw <= 64 {
            if hizli {
                emu_govde_1::<true>(bw, g, dst, ds, src, ss)
            } else {
                emu_govde_1::<false>(bw, g, dst, ds, src, ss)
            }
        } else if bw <= 128 {
            if hizli {
                emu_govde_icl::<2, true>(bw, g, dst, ds, src, ss)
            } else {
                emu_govde_icl::<2, false>(bw, g, dst, ds, src, ss)
            }
        } else if hizli {
            emu_govde_icl::<3, true>(bw, g, dst, ds, src, ss)
        } else {
            emu_govde_icl::<3, false>(bw, g, dst, ds, src, ss)
        }
    }
}

/// `emu_edge` AVX512ICL yuvası (yalnız belirteçle).
#[must_use]
pub fn emu_edge_icl_fn(_avx512: Avx512IclToken) -> EmuEdgeFn {
    emu_edge_icl_giris
}
