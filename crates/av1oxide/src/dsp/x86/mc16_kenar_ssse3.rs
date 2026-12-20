//! MC `emu_edge` SSSE3 çekirdeği (16 bpc, 10/12 bit) — F4-MC d (P35).
//!
//! ## Sözleşme
//!
//! AVX2 gövdesiyle ([`super::mc16_kenar`]) aynı: kullanılan değerler yalnız kırpılmış
//! pencereden (skalerle aynı); satır kurucu ([`satir_kurucu16`]) kaynak dilimi yetiyorsa merkez
//! satırın sonundan 14 bayta kadar fazlasını okur ve atar. Yazma yalnız hedefin `bh` satır ×
//! `2·bw` baytı. Girişte O(1) denetim: kısa yol ([`hizli_bolum16`]), olmazsa
//! [`crate::dsp::mc::kenar16_sozlesmesi`]. Sözleşme dışı girdi skalere devreder ve sayılır.
//!
//! ## Yöntem
//!
//! **Satır kurucu** (satır `4 ≤ 2·bw ≤ 32` bayt): AVX2 gövdesindeki gibi piksel dizini bayt
//! şeritlerinde kırpılıp bayt çiftine açılır; parça başına tek yükleme + `pshufb` (SSSE3).
//!
//! **Parça yolu** (diğer genişlikler): AVX2 gövdesinin yolu (önce merkez, sonra kenarlar) 128 bit yazmaçla: merkez
//! satırlar 16 baytlık parçalarla kopyalanır; `n` baytlık bir kopyanın ya da
//! doldurmanın son parçası `n − 16` (`n − 8`, …) konumundan **örtüşerek**
//! yazılır — okuma ve yazma bölgenin içinde kalır. Sol/sağ uzantı kenar
//! pikselinin `u16` yayınıyla (parça uzunlukları ve örtüşen son parça
//! konumları çift), üst/alt satırlar ilk/son görünür satırın kopyasıyla
//! doldurulur. SSE4.1 ve üstü komut yoktur.

#![allow(unsafe_code)]
#![allow(clippy::too_many_arguments)]

use super::mem::{chunk, chunk_mut, load_u8x16, store_u8x4, store_u8x8, store_u8x16};
use crate::cpu::Ssse3Token;
use crate::dsp::mc::{EmuEdgeFn, bd16_tutarli, kenar16_sozlesmesi, skaler_devri_say};
use crate::dsp::scalar::mc as scalar;
use crate::frame::BitDepth;
use core::arch::x86_64::{
    __m128i, _mm_add_epi8, _mm_min_epu8, _mm_set1_epi8, _mm_set1_epi16, _mm_setr_epi8,
    _mm_shuffle_epi8, _mm_sub_epi8, _mm_subs_epu8,
};

// 8 bpc SSSE3 `mc_kenar_ssse3` gövdesinin bayt tabanlı yardımcıları (aynı kod;
// AVX2 gövdelerindeki gibi her bit derinliği kendi kopyasını kullanır).

/// Kopya sınıfı: `n` baytı bir döngüyle (16) ya da iki örtüşen parçayla
/// (8/4) kapsayan parça boyu; `n < 4` için 1 (bayt bayt).
const fn sinif(n: usize) -> usize {
    if n >= 16 {
        16
    } else if n >= 8 {
        8
    } else if n >= 4 {
        4
    } else {
        1
    }
}

/// `d` ← `s` (eşit uzunluk `n`, `sinif(n) == K`). `K = 16`'da 16 baytlık
/// parçalar, son parça **örtüşerek** `n − 16`'dan; `K` 8/4'te iki örtüşen
/// parça (`0` ve `n − K`); `K = 1`'de (`n` 1–3) bayt bayt. Okuma ve yazma dilimlerin
/// içinde kalır. Sınıf blok başına bir kez seçilir (satır döngüsünde dal yok).
#[target_feature(enable = "ssse3")]
#[inline]
fn kopyala<const K: usize>(d: &mut [u8], s: &[u8]) {
    let n = d.len();
    match K {
        16 => {
            let mut k = 0;
            while k + 16 < n {
                store_u8x16(chunk_mut(d, k), load_u8x16(chunk(s, k)));
                k += 16;
            }
            store_u8x16(chunk_mut(d, n - 16), load_u8x16(chunk(s, n - 16)));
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

/// Bloğun bölümleri (skaler gövdeyle aynı kırpma); yatay alanlar **bayt**.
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

/// Kenar dolgusunun yazılacağı uzunluk: `n` tek parçaya (4/8/16) genişler,
/// ama merkezin karşı ucunu (`sinir`) aşmaz; taşan baytları merkez kopyası ezer.
const fn genis(n: usize, sinir: usize) -> usize {
    let k = if n <= 4 {
        4
    } else if n <= 8 {
        8
    } else if n <= 16 {
        16
    } else {
        n
    };
    if k < sinir { k } else { sinir }
}

/// Üst/alt satırlar (`B = sinif(bw)`): ilk/son görünür satırın kopyası.
#[target_feature(enable = "ssse3")]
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

/// `d` ← `v` yayını (`u16`, yerel bayt sırası); `n = d.len()` çift ve ≥ 2,
/// son parça örtüşür (konumu çift).
#[target_feature(enable = "ssse3")]
#[inline]
fn doldur16(d: &mut [u8], v: u16) {
    let n = d.len();
    if n >= 16 {
        let x = _mm_set1_epi16(v as i16);
        let mut k = 0;
        while k + 16 < n {
            store_u8x16(chunk_mut(d, k), x);
            k += 16;
        }
        store_u8x16(chunk_mut(d, n - 16), x);
    } else if n >= 8 {
        let x = _mm_set1_epi16(v as i16);
        store_u8x8(chunk_mut(d, 0), x);
        store_u8x8(chunk_mut(d, n - 8), x);
    } else if n >= 4 {
        let x = _mm_set1_epi16(v as i16);
        store_u8x4(chunk_mut(d, 0), x);
        store_u8x4(chunk_mut(d, n - 4), x);
    } else {
        *chunk_mut::<u8, 2>(d, 0) = v.to_ne_bytes();
    }
}

/// Merkez satırlar (`M = sinif(merkez baytı)`): önce sol/sağ dolgu, sonra
/// merkez kopyası. `b`'nin yatay alanları bayt.
#[target_feature(enable = "ssse3")]
fn merkez16<const M: usize>(b: Bolum, dst: &mut [u8], ds: usize, src: &[u8], ss: usize) {
    let (k_sol, k_sag) = (genis(b.sol, b.sol + b.mw), genis(b.sag, b.sag + b.mw));
    for r in 0..b.mh {
        let s0 = b.ref_row + r * ss;
        let satir = &mut dst[(b.ust + r) * ds..(b.ust + r) * ds + b.bw];
        let kaynak = &src[s0..s0 + b.mw];
        if b.sol > 0 {
            doldur16(
                &mut satir[..k_sol],
                u16::from_ne_bytes([kaynak[0], kaynak[1]]),
            );
        }
        if b.sag > 0 {
            let v = u16::from_ne_bytes([kaynak[b.mw - 2], kaynak[b.mw - 1]]);
            doldur16(&mut satir[b.bw - k_sag..], v);
        }
        kopyala::<M>(&mut satir[b.sol..b.sol + b.mw], kaynak);
    }
}

/// Satır kurucu parçasının karışım dizini ve kaynak bayt tabanı (`b` yatay alanları bayt,
/// `poz` çift): `poz`'daki 16 çıktı baytı (8 piksel) için piksel `kırp(poz/2 + i − sol, 0,
/// mw − 1)`'in bayt çifti, tabana göre; kırpma tekdüze olduğundan dizin `0..=15`. Satır
/// `≤ 32` bayt: piksel konumları bayta sığar (işaretsiz bayt aritmetiği taşmaz).
#[target_feature(enable = "ssse3")]
#[inline]
fn parca_dizini16(b: &Bolum, poz: usize) -> (__m128i, usize) {
    let (sol, mw, p) = (b.sol / 2, b.mw / 2, poz / 2);
    let taban = p.saturating_sub(sol).min(mw - 1);
    let rampa = _mm_setr_epi8(0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7);
    let v = _mm_add_epi8(rampa, _mm_set1_epi8(p as u8 as i8));
    let v = _mm_subs_epu8(v, _mm_set1_epi8(sol as u8 as i8));
    let v = _mm_min_epu8(v, _mm_set1_epi8((mw - 1) as u8 as i8));
    let v = _mm_sub_epi8(v, _mm_set1_epi8(taban as u8 as i8));
    let cift = _mm_setr_epi8(0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1);
    (_mm_add_epi8(_mm_add_epi8(v, v), cift), 2 * taban)
}

/// Satır kurucu (`K` ∈ {4, 8, 16} bayt, `K ≤ 2·bw ≤ 2K ≤ 32`): satır `y`'nin kaynağı merkez
/// satır `kırp(y − üst, 0, mh − 1)`; iki parça (`0` ve `2·bw − K`, çift) yazmaçta kurulur. Üst
/// ve alt satırlar yazmaçtaki ilk/son satırın saklamasıdır. Çağıran
/// `ref_row + (mh − 1)·ss + 2·mw + 14 ≤ src.len()` olduğunu denetlemiştir (yükleme
/// `taban + 16 ≤ 2·mw + 14`).
#[target_feature(enable = "ssse3")]
#[inline]
fn satir_kurucu16<const K: usize>(b: Bolum, dst: &mut [u8], ds: usize, src: &[u8], ss: usize) {
    let (d0, t0) = parca_dizini16(&b, 0);
    let p1 = b.bw - K;
    let (d1, t1) = parca_dizini16(&b, p1);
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

/// Kısa yol ön denetimi ve geometri (bit derinliği ayrıca denetlenir): çözücünün değer
/// aralığında (`bw ≤ 192`, `bh ≤ 255`, düzlem boyutları 1..=65536, adımlar < 2^32)
/// [`kenar16_sozlesmesi`]'nin boyut koşulları, taşmasız tek geçişte. `Some` ise sözleşme
/// sağlanır; `None` genel denetime düşer (sonuç aynı). Yatay alanlar bayt.
#[inline(always)]
fn hizli_bolum16(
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
    if mw < 1 || mh < 1 || ds < 2 * bw || dst_len < (bh - 1) * ds + 2 * bw {
        return None;
    }
    let (mw, mh) = (mw as usize, mh as usize);
    let ref_row = y.clamp(0, ih_i - 1) as usize * ss + 2 * x.clamp(0, iw_i - 1) as usize;
    if src_len < ref_row + (mh - 1) * ss + 2 * mw {
        return None;
    }
    Some(Bolum {
        bw: 2 * bw,
        ust: ust as usize,
        mh,
        alt: alt as usize,
        sol: 2 * sol as usize,
        sag: 2 * sag as usize,
        mw: 2 * mw,
        ref_row,
    })
}

/// Genel denetimden ([`kenar16_sozlesmesi`]) geçmiş girdinin geometrisi (yatay alanlar bayt).
#[inline]
fn bolum_genel16(bw: usize, bh: usize, iw: usize, ih: usize, x: i32, y: i32, ss: usize) -> Bolum {
    let [bw_i, bh_i, iw_i, ih_i] = [bw, bh, iw, ih].map(|v| v as i64);
    let (x64, y64) = (i64::from(x), i64::from(y));
    let sol = (-x64).clamp(0, bw_i - 1) as usize;
    let sag = (x64 + bw_i - iw_i).clamp(0, bw_i - 1) as usize;
    let ust = (-y64).clamp(0, bh_i - 1) as usize;
    let alt = (y64 + bh_i - ih_i).clamp(0, bh_i - 1) as usize;
    Bolum {
        bw: 2 * bw,
        ust,
        mh: bh - ust - alt,
        alt,
        sol: 2 * sol,
        sag: 2 * sag,
        mw: 2 * (bw - sol - sag),
        ref_row: y64.clamp(0, ih_i - 1) as usize * ss + 2 * x64.clamp(0, iw_i - 1) as usize,
    }
}

/// Gövde (geometri hazır): satır `4 ≤ 2·bw ≤ 32` bayt ve kaynak dilimi satır kurucunun fazla
/// okumasına yetiyorsa [`satir_kurucu16`], değilse parça yolu.
#[target_feature(enable = "ssse3")]
fn emu16_govde_b(b: Bolum, dst: &mut [u8], ds: usize, src: &[u8], ss: usize) {
    let kurucu = (4..=32).contains(&b.bw)
        && (b.ref_row + (b.mh - 1) * ss)
            .checked_add(b.mw + 14)
            .is_some_and(|v| v <= src.len());
    if kurucu {
        return if b.bw >= 16 {
            satir_kurucu16::<16>(b, dst, ds, src, ss)
        } else if b.bw >= 8 {
            satir_kurucu16::<8>(b, dst, ds, src, ss)
        } else {
            satir_kurucu16::<4>(b, dst, ds, src, ss)
        };
    }
    let (ust, alt) = (b.ust, b.alt);
    match sinif(b.mw) {
        16 => merkez16::<16>(b, dst, ds, src, ss),
        8 => merkez16::<8>(b, dst, ds, src, ss),
        4 => merkez16::<4>(b, dst, ds, src, ss),
        _ => merkez16::<1>(b, dst, ds, src, ss),
    }
    if ust + alt > 0 {
        match sinif(b.bw) {
            16 => dikey::<16>(b, dst, ds),
            8 => dikey::<8>(b, dst, ds),
            4 => dikey::<4>(b, dst, ds),
            _ => dikey::<1>(b, dst, ds),
        }
    }
}

fn emu_edge16_giris(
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
    let hizli = if bd16_tutarli(bd, bdmax) {
        hizli_bolum16(bw, bh, iw, ih, x, y, dst.len(), ds, src.len(), ss)
    } else {
        None
    };
    let b = match hizli {
        Some(b) => b,
        None if kenar16_sozlesmesi(
            bw,
            bh,
            iw,
            ih,
            x,
            y,
            dst.len(),
            ds,
            src.len(),
            ss,
            bd,
            bdmax,
        ) =>
        {
            bolum_genel16(bw, bh, iw, ih, x, y, ss)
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
    // SAFETY: (1) ISA: bu işlevin adresi yalnız `Ssse3Token` ile verilir
    // (`emu_edge_fn`); belirteç SSSE3
    // tespiti + maske izninin kanıtıdır. (2) sınır: `hizli_bolum16` ya da `kenar16_sozlesmesi`
    // kırpılmış okuma penceresini kaynak diliminde ve hedefte `bh` satır × `2·bw` baytı
    // kapsar; erişimler denetimlidir. (3) hizalama/takma ad: `dst` tek `&mut`, `src` `&`;
    // ödünç kuralları çakışmayı dışlar.
    unsafe { emu16_govde_b(b, dst, ds, src, ss) }
}

/// 16 bpc `emu_edge` SSSE3 yuvası (yalnız belirteçle).
#[must_use]
pub fn emu_edge_fn(_ssse3: Ssse3Token) -> EmuEdgeFn {
    emu_edge16_giris
}
