//! 8 bpc loop restoration (Wiener / SGRPROJ) x86_64 SSSE3 çekirdekleri (`D02750`,
//! `D02756`, `D02731`, `D02737`, `D02743`; P46 Adım 3 / Paket A).
//!
//! ## Kaynak eşlemesi (`dav1d` @ `99f3354`, salt-okunur)
//!
//! | Kayıt | Yuva | Sembol | Kaynak |
//! |---|---|---|---|
//! | `D02750` | `wiener[0]` | `dav1d_wiener_filter7_8bpc_ssse3` | `src/x86/looprestoration_sse.asm:257-579`, `src/x86/looprestoration.h:54` |
//! | `D02756` | `wiener[1]` | `dav1d_wiener_filter5_8bpc_ssse3` | `src/x86/looprestoration_sse.asm:257-579`, `src/x86/looprestoration.h:55` |
//! | `D02731` | `sgr[0]` | `dav1d_sgr_filter_5x5_8bpc_ssse3` | `src/x86/looprestoration_sse.asm:581-1565`, `src/x86/looprestoration.h:56-67` |
//! | `D02737` | `sgr[1]` | `dav1d_sgr_filter_3x3_8bpc_ssse3` | `src/x86/looprestoration_sse.asm:581-1565`, `src/x86/looprestoration.h:56-67` |
//! | `D02743` | `sgr[2]` | `dav1d_sgr_filter_mix_8bpc_ssse3` | `src/x86/looprestoration_sse.asm:581-1565`, `src/x86/looprestoration.h:56-67` |
//!
//! ## Yalıtım ve güvenlik (P34 / GUV-02 / GUV-04)
//!
//! - Bu modülde tüm SIMD işlevleri yalnız `#[target_feature(enable = "ssse3")]`
//!   taşır; SSE4.1+, VEX ve EVEX yönergesi üretilmez (`0` SSE4.1+/VEX/EVEX).
//! - Kopyasız O(1) sözleşme: girişte [`wiener_sozlesmesi::<8>`] veya
//!   [`sgr_sozlesmesi::<8>`] ve `Ssse3Token::new(CpuFlags::detect())`
//!   denetlenir; sözleşme dışı girdide ilgili skaler devir yardımcısıyla
//!   skaler gövdeye devredilir.
//! - Sınır-güvenli (`SentinelBuffer` / `OverReadProbe`): Wiener'de kaynak satırları sınır
//!   denetimli dilimlerden okunur (dilim sonunu aşan yüklemeler sıfırla doldurulmuş yığın
//!   kopyasından); izin verilmeyen sağ pikseller yazmaçta son pikselle değiştirilir; çıktı
//!   yalnız `[0, w)` sütunlarına yazılır.
//! - SGR çekirdekleri [`super::lr_ssse3_sgr`] modülündedir (`#![forbid(unsafe_code)]`,
//!   AVX2/AVX-512 SGR tasarımının 8 piksellik karşılığı); bu modül yalnız sözleşme
//!   denetimini ve girişi taşır.

#![allow(unsafe_code)]
#![allow(clippy::needless_range_loop, clippy::too_many_arguments)]

use core::arch::x86_64::{
    __m128i, _mm_add_epi8, _mm_add_epi16, _mm_add_epi32, _mm_adds_epi16, _mm_alignr_epi8,
    _mm_and_si128, _mm_cvtsi32_si128, _mm_cvtsi128_si32, _mm_madd_epi16, _mm_maddubs_epi16,
    _mm_min_epu8, _mm_or_si128, _mm_packus_epi16, _mm_set1_epi8, _mm_set1_epi16, _mm_set1_epi32,
    _mm_setzero_si128, _mm_shuffle_epi8, _mm_slli_si128, _mm_srai_epi16, _mm_srli_epi16,
    _mm_unpackhi_epi16, _mm_unpacklo_epi16,
};
use core::cell::Cell;

use crate::cpu::Ssse3Token;
use crate::dsp::lr::{
    LrBitDepth, LrEdgeFlags, LrFilterFn, LrParams, sgr_skaler_devret, sgr_sozlesmesi,
    wiener_skaler_devret, wiener_sozlesmesi,
};
use crate::dsp::x86::lr_avx512_wiener::Yuvalar;
use crate::dsp::x86::lr_sse2::LrCtx;
use crate::dsp::x86::{lr_ssse3_sgr, mem};

/// 8 bpc `wiener[tap_idx]` SSSE3 kurucusu (`D02750`, `D02756`).
#[must_use]
pub const fn wiener_filter_fn(_token: Ssse3Token, tap_idx: usize) -> Option<LrFilterFn> {
    match tap_idx {
        0 => Some(wiener_filter7_8bpc_ssse3),
        1 => Some(wiener_filter5_8bpc_ssse3),
        _ => None,
    }
}

/// 8 bpc `sgr[sgr_idx]` SSSE3 kurucusu (`D02731`, `D02737`, `D02743`).
#[must_use]
pub const fn sgr_filter_fn(_token: Ssse3Token, sgr_idx: usize) -> Option<LrFilterFn> {
    match sgr_idx {
        0 => Some(sgr_filter_5x5_8bpc_ssse3),
        1 => Some(sgr_filter_3x3_8bpc_ssse3),
        2 => Some(sgr_filter_mix_8bpc_ssse3),
        _ => None,
    }
}

/// 8 bpc 7-dokunuşlu Wiener filtresi — SSSE3 (`D02750`, `wiener[0]`).
fn wiener_filter7_8bpc_ssse3(
    dst: &mut [u8],
    stride: usize,
    left: &[u8],
    lpf: &[u8],
    lpf_stride: usize,
    lpf_x: usize,
    w: usize,
    h: usize,
    params: &LrParams,
    edges: LrEdgeFlags,
    bd: LrBitDepth,
) {
    wiener_8bpc_ssse3::<false>(
        0, dst, stride, left, lpf, lpf_stride, lpf_x, w, h, params, edges, bd,
    );
}

/// 8 bpc 5-dokunuşlu Wiener filtresi — SSSE3 (`D02756`, `wiener[1]`).
fn wiener_filter5_8bpc_ssse3(
    dst: &mut [u8],
    stride: usize,
    left: &[u8],
    lpf: &[u8],
    lpf_stride: usize,
    lpf_x: usize,
    w: usize,
    h: usize,
    params: &LrParams,
    edges: LrEdgeFlags,
    bd: LrBitDepth,
) {
    wiener_8bpc_ssse3::<true>(
        1, dst, stride, left, lpf, lpf_stride, lpf_x, w, h, params, edges, bd,
    );
}

/// 8 bpc SGR 5×5 filtresi — SSSE3 (`D02731`, `sgr[0]`).
fn sgr_filter_5x5_8bpc_ssse3(
    dst: &mut [u8],
    stride: usize,
    left: &[u8],
    lpf: &[u8],
    lpf_stride: usize,
    lpf_x: usize,
    w: usize,
    h: usize,
    params: &LrParams,
    edges: LrEdgeFlags,
    bd: LrBitDepth,
) {
    sgr_8bpc_ssse3::<0>(
        dst, stride, left, lpf, lpf_stride, lpf_x, w, h, params, edges, bd,
    );
}

/// 8 bpc SGR 3×3 filtresi — SSSE3 (`D02737`, `sgr[1]`).
fn sgr_filter_3x3_8bpc_ssse3(
    dst: &mut [u8],
    stride: usize,
    left: &[u8],
    lpf: &[u8],
    lpf_stride: usize,
    lpf_x: usize,
    w: usize,
    h: usize,
    params: &LrParams,
    edges: LrEdgeFlags,
    bd: LrBitDepth,
) {
    sgr_8bpc_ssse3::<1>(
        dst, stride, left, lpf, lpf_stride, lpf_x, w, h, params, edges, bd,
    );
}

/// 8 bpc SGR karma (5×5 + 3×3) filtresi — SSSE3 (`D02743`, `sgr[2]`).
fn sgr_filter_mix_8bpc_ssse3(
    dst: &mut [u8],
    stride: usize,
    left: &[u8],
    lpf: &[u8],
    lpf_stride: usize,
    lpf_x: usize,
    w: usize,
    h: usize,
    params: &LrParams,
    edges: LrEdgeFlags,
    bd: LrBitDepth,
) {
    sgr_8bpc_ssse3::<2>(
        dst, stride, left, lpf, lpf_stride, lpf_x, w, h, params, edges, bd,
    );
}

#[inline(always)]
fn wiener_8bpc_ssse3<const FIVE_TAP: bool>(
    tap_idx: usize,
    dst: &mut [u8],
    stride: usize,
    left: &[u8],
    lpf: &[u8],
    lpf_stride: usize,
    lpf_x: usize,
    w: usize,
    h: usize,
    params: &LrParams,
    edges: LrEdgeFlags,
    bd: LrBitDepth,
) {
    if !wiener_sozlesmesi::<8>(
        tap_idx,
        dst.len(),
        stride,
        left.len(),
        lpf.len(),
        lpf_stride,
        lpf_x,
        w,
        h,
        params,
        edges,
        bd,
    ) {
        wiener_skaler_devret::<8>(
            tap_idx, dst, stride, left, lpf, lpf_stride, lpf_x, w, h, params, edges, bd,
        );
        return;
    }
    let LrParams::Wiener { filter } = params else {
        return;
    };
    let c = LrCtx {
        left,
        lpf,
        stride,
        lpf_stride,
        lpf_x,
        w,
        edges,
    };
    // SAFETY: (1) ISA: bu işlevin adresi yalnız `Ssse3Token` ile verilir (`wiener_filter_fn`);
    // belirteç SSSE3 tespiti + maske izninin kanıtıdır. (2) sınır: `wiener_sozlesmesi::<8>` `dst`,
    // `left` ve `lpf` dilimlerinin sınırlarını O(1) doğruladı; kaynak satırları sınır
    // denetimli dilimlerden okunur ve çıktı yalnız `[0, w)` aralığına yazılır. (3)
    // hizalama/takma ad: tüm vektör yükleme ve saklamaları `mem` içindeki hizasız sabit
    // boyutlu dizi yardımcılarıyla yapılır.
    unsafe {
        if !FIVE_TAP || genis_merkez(filter) {
            wiener_ssse3_giris::<FIVE_TAP, true>(dst, &c, h, filter);
        } else {
            wiener_ssse3_giris::<FIVE_TAP, false>(dst, &c, h, filter);
        }
    }
}

#[inline(always)]
fn sgr_8bpc_ssse3<const SGR_IDX: usize>(
    dst: &mut [u8],
    stride: usize,
    left: &[u8],
    lpf: &[u8],
    lpf_stride: usize,
    lpf_x: usize,
    w: usize,
    h: usize,
    params: &LrParams,
    edges: LrEdgeFlags,
    bd: LrBitDepth,
) {
    if !sgr_sozlesmesi::<8>(
        SGR_IDX,
        dst.len(),
        stride,
        left.len(),
        lpf.len(),
        lpf_stride,
        lpf_x,
        w,
        h,
        params,
        edges,
        bd,
    ) {
        sgr_skaler_devret::<8>(
            SGR_IDX, dst, stride, left, lpf, lpf_stride, lpf_x, w, h, params, edges, bd,
        );
        return;
    }
    let LrParams::Sgr { s0, s1, w0, w1 } = *params else {
        return;
    };
    let c = LrCtx {
        left,
        lpf,
        stride,
        lpf_stride,
        lpf_x,
        w,
        edges,
    };
    // SAFETY: (1) ISA: bu işlevin adresi yalnız `Ssse3Token` ile verilir (`sgr_filter_fn`);
    // belirteç SSSE3 tespiti + maske izninin kanıtıdır. (2) sınır: `sgr_sozlesmesi::<8>` `dst`,
    // `left` ve `lpf` dilimlerinin sınırlarını O(1) doğruladı; çekirdekler (`lr_ssse3_sgr`,
    // `#![forbid(unsafe_code)]`) kaynak satırları sınır denetimli dilimlerden okur ve çıktıyı
    // yalnız `[0, w)` aralığına yazar. (3) hizalama/takma ad: tüm vektör yükleme ve
    // saklamaları `mem` içindeki hizasız sabit boyutlu dizi yardımcılarıyla yapılır.
    unsafe {
        match SGR_IDX {
            0 => lr_ssse3_sgr::sgr_5x5_ssse3_giris(dst, &c, h, s0, w0),
            1 => lr_ssse3_sgr::sgr_3x3_ssse3_giris(dst, &c, h, s1, w1),
            _ => lr_ssse3_sgr::sgr_mix_ssse3_giris(dst, &c, h, s0, s1, w0, w1),
        }
    }
}

// ---------------------------------------------------------------------------
// Wiener SSSE3 (128 bit, 16 piksel / adım)
// ---------------------------------------------------------------------------

// Yatay geçiş bayt alanında `pmaddubsw` iledir ve bayt karıştırması yoktur: çift ve tek sütunlar
// ayrı yazmaçlardadır, komşu dokunuş çiftleri `P[x − 3 + j ..]` yüklemelerinde zaten yan yanadır.
// Ara satırlar da bu düzende saklanır (16 sütun: önce 8 çift, sonra 8 tek); dikey geçiş sütun
// sırasından bağımsızdır ve sonuçta çift sütunlar düşük, tek sütunlar yüksek baytta birleşir.
//
// Dikey geçişte `Σ f1 = 128` olduğundan ofset ve yuvarlama sadeleşir:
// `v = clip((Σ f1[k] · hor'_k) >> 11, 0, 255)`, simetrik satırlar önce toplanır. Yeni satırın yatay
// ve dikey geçişi tek döngüdedir: ara değer yazmaçtan kullanılır, halkadaki yuvasına da yazılır.
// Dolgu tamponu yok: satır kaynaktan doğrudan yüklenir, kenarlar yazmaçta kurulur.
//
// Yatay toplamda `c = 128 + f3 = 128 − 2(f0 + f1 + f2) ∈ [0, 218]` merkez katsayısıdır. Toplamın
// doyması C'nin `[0, 8191]` kırpmasıdır; doyma yalnız son `paddsw`'de olmalı, iki terimi de `i16`'ya
// sığmalıdır.
// - Dört çift (`DORT`; 7 dokunuş): `(f0, f1) (f2, c/2) | (c/2, f2) (f1, f0)`. Her yarı
//   `[−255 · 45, 255 · 109]` aralığındadır, `−16380` ofsetiyle de sığar.
// - Üç çift (5 dokunuş, `c ≤ 127`): `(f1, f2) + (f2, f1)` ve tek başına `(c, 0)`. `c` `i8`'e
//   sığmazsa 5 dokunuş da `f0 = 0` ile dört çifti kullanır.
//
// Ara değer 7 dokunuşta `hor' = hor − 2040` (`(t >> 3) + 2056`), 5 dokunuşta `hor'' = t >> 3`'tür;
// oradaki `Σ f1 · 2056` sabiti dikey geçişte `pmaddwd`'nin boş kalan dördüncü teriminden eklenir.

/// `0, 1, …, 15`.
const SIRA16: [u8; 16] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15];

/// `src[o..o + 16]`; dilim sonunu aşan kısım (yalnız düzlem sonundaki satırlarda) sıfırdır.
#[target_feature(enable = "ssse3")]
#[inline]
fn yukle16(src: &[u8], o: usize) -> __m128i {
    if let Some(p) = src.get(o..o + 16) {
        mem::load_u8x16(mem::chunk::<u8, 16>(p, 0))
    } else {
        let mut t = [0u8; 16];
        let kalan = src.get(o..).unwrap_or(&[]);
        let n = kalan.len().min(16);
        t[..n].copy_from_slice(&kalan[..n]);
        mem::load_u8x16(&t)
    }
}

/// Çağrı başına bir kez kurulan sabitler.
struct WienerSabit {
    /// Yatay katsayı çiftleri, `i8` (`f0 ∈ [−5, 10]`, `f1 ∈ [−23, 8]`, `f2 ∈ [−17, 46]`).
    kat: [__m128i; 4],
    ofs: __m128i,
    /// 7 dokunuşta ara değere eklenen `2056`; 5 dokunuşta dikey dördüncü terim (`512`).
    ek: __m128i,
    /// Dikey katsayı çiftleri, 32 ile ölçekli: sonuç her dword'ün üst sözcüğündedir.
    ka: __m128i,
    kb: __m128i,
}

/// `512 · 16448 = 32 · 128 · 2056`: 5 dokunuşta ara değerden çıkarılmış ofsetin dikey karşılığı.
pub(super) const OFS_TERIM: i16 = 512;
pub(super) const OFS_KATSAYI: i16 = 16448;

/// 5 dokunuşta merkez katsayısı `128 + f3` `i8`'e sığmıyor.
#[inline(always)]
pub(super) fn genis_merkez(filter: &[[i16; 8]; 2]) -> bool {
    filter[0][3] >= 0
}

#[target_feature(enable = "ssse3")]
#[inline]
fn wiener_sabit<const FIVE_TAP: bool, const DORT: bool>(filter: &[[i16; 8]; 2]) -> WienerSabit {
    let [fh, fv] = filter;
    let cift = |a: i16, b: i16| _mm_set1_epi32(i32::from(a as u16) | (i32::from(b) << 16));
    let k32 = |a: i16| a.wrapping_mul(32);
    let (ka, kb) = if FIVE_TAP {
        (cift(k32(fv[1]), k32(fv[2])), cift(k32(fv[3]), OFS_KATSAYI))
    } else {
        (cift(k32(fv[0]), k32(fv[1])), cift(k32(fv[2]), k32(fv[3])))
    };
    let bayt = |a: i16, b: i16| _mm_set1_epi16(i16::from_le_bytes([a as i8 as u8, b as i8 as u8]));
    let c = fh[3].wrapping_add(128);
    WienerSabit {
        kat: if DORT {
            [
                bayt(fh[0], fh[1]),
                bayt(fh[2], c >> 1),
                bayt(c >> 1, fh[2]),
                bayt(fh[1], fh[0]),
            ]
        } else {
            [
                bayt(fh[1], fh[2]),
                bayt(c, 0),
                bayt(fh[2], fh[1]),
                bayt(0, 0),
            ]
        },
        ofs: _mm_set1_epi16(-16380),
        ek: _mm_set1_epi16(if FIVE_TAP { OFS_TERIM } else { 2056 }),
        ka,
        kb,
    }
}

/// Ara satırın 16'lık parçası: çift ve tek 8 sütun.
type Parca = Cell<[__m128i; 2]>;
/// Bir ara satır (`w ≤ 384`; 26 parça).
type AraSatir = [Parca; 26];

/// Bir kaynak satırı: `p[k]` satırın `k`. pikseli, `sol`'un son üç baytı `P[−3..0]`.
struct Satir<'a> {
    p: &'a [u8],
    sol: __m128i,
}

/// Çağrı başına bir kez kurulan satır sonu düzeni.
struct Son {
    w: usize,
    sag_var: bool,
    /// Ana döngüden sonraki en çok iki parçanın kırpma dizinleri: `[P[x − 3 ..], P[x + 13 ..]]`
    /// yüklemeleri için (`x = 0`'da ilki `P[0 ..]`). Sağ komşu varsa birim dizindir.
    kirp: [[__m128i; 2]; 2],
    /// Kısmi son parçada ikinci saklamanın bayt dizini ([`kismi_yaz`]).
    kismi: __m128i,
}

/// `[bas, bas + 16)` piksellerinin yükleme yeri: sağ komşu yoksa yükleme satırı aşmaz.
#[inline(always)]
fn yukleme_yeri(bas: usize, w: usize, sag_var: bool) -> usize {
    if sag_var {
        bas
    } else {
        bas.min(w.saturating_sub(16))
    }
}

#[target_feature(enable = "ssse3")]
#[inline]
fn son_kur(w: usize, sag_var: bool) -> Son {
    let sira = mem::load_u8x16(&SIRA16);
    let ilk = w.saturating_sub(3) / 16;
    // `P[k ≥ w]` = `P[w − 1]`: `min(bas + j, w − 1)` pikselinin yüklemedeki yeri.
    let dizin = |bas: usize| {
        if sag_var {
            return sira;
        }
        let yer = yukleme_yeri(bas, w, false);
        let sinir = (w - 1 - yer).min(127);
        _mm_min_epu8(
            _mm_add_epi8(sira, _mm_set1_epi8((bas - yer) as i8)),
            _mm_set1_epi8(sinir as i8),
        )
    };
    let parca = |k: usize| [dizin((16 * k).saturating_sub(3)), dizin(16 * k + 13)];
    let n = w % 16;
    Son {
        w,
        sag_var,
        kirp: [parca(ilk), parca(ilk + 1)],
        kismi: _mm_add_epi8(
            sira,
            _mm_set1_epi8(n.saturating_sub(if n >= 8 { 8 } else { 4 }) as i8),
        ),
    }
}

/// `v`'nin ilk `d.len()` baytı (`1..=16`). 4..=15 baytta iki saklama örtüşür: ikincisi son 8 (ya da
/// 4) bayttır, `kismi` onu `v`'nin başına taşır.
#[target_feature(enable = "ssse3")]
#[inline]
fn kismi_yaz(d: &mut [u8], v: __m128i, kismi: __m128i) {
    let n = d.len();
    if n >= 16 {
        mem::store_u8x16(mem::chunk_mut::<u8, 16>(d, 0), v);
    } else if n >= 8 {
        mem::store_u8x8(mem::chunk_mut::<u8, 8>(d, 0), v);
        mem::store_u8x8(
            mem::chunk_mut::<u8, 8>(d, n - 8),
            _mm_shuffle_epi8(v, kismi),
        );
    } else if n >= 4 {
        mem::store_u8x4(mem::chunk_mut::<u8, 4>(d, 0), v);
        mem::store_u8x4(
            mem::chunk_mut::<u8, 4>(d, n - 4),
            _mm_shuffle_epi8(v, kismi),
        );
    } else {
        let b = _mm_cvtsi128_si32(v).to_le_bytes();
        for (d, b) in d.iter_mut().zip(b) {
            *d = b;
        }
    }
}

/// 16 sütunun kaynak pencereleri: `[j] = P[x − 3 + j .. x + 13 + j]`.
type Pencere = [__m128i; 7];

/// `TEK = 0` ise çift, 1 ise tek 8 sütunun ara değeri.
#[target_feature(enable = "ssse3")]
#[inline]
fn yatay8<const FIVE_TAP: bool, const DORT: bool, const TEK: usize>(
    p: &Pencere,
    s: &WienerSabit,
) -> __m128i {
    let k = |j: usize, i: usize| _mm_maddubs_epi16(p[j + TEK], s.kat[i]);
    let (sol, sag) = if DORT {
        (
            _mm_add_epi16(k(0, 0), k(2, 1)),
            _mm_add_epi16(k(3, 2), k(5, 3)),
        )
    } else {
        (k(3, 1), _mm_add_epi16(k(1, 0), k(4, 2)))
    };
    let t = _mm_srai_epi16::<3>(_mm_adds_epi16(_mm_add_epi16(sol, s.ofs), sag));
    if FIVE_TAP { t } else { _mm_add_epi16(t, s.ek) }
}

/// Dikey geçiş, 8 piksel: `e` önceki altı satırın aynı sütunları (eskiden yeniye), `y` en yeni
/// satır. 5 dokunuş `e[2..6]` ve `y`'yi kullanır. Sonuç her sözcüğün yüksek baytındadır.
#[target_feature(enable = "ssse3")]
#[inline]
fn dikey8<const FIVE_TAP: bool>(e: [__m128i; 6], y: __m128i, s: &WienerSabit) -> __m128i {
    let l = |j: usize| e[j];
    let (a, b, c, d) = if FIVE_TAP {
        (
            _mm_add_epi16(y, l(2)),
            _mm_add_epi16(l(3), l(5)),
            l(4),
            s.ek,
        )
    } else {
        (
            _mm_add_epi16(y, l(0)),
            _mm_add_epi16(l(1), l(5)),
            _mm_add_epi16(l(2), l(4)),
            l(3),
        )
    };
    let lo = _mm_add_epi32(
        _mm_madd_epi16(_mm_unpacklo_epi16(a, b), s.ka),
        _mm_madd_epi16(_mm_unpacklo_epi16(c, d), s.kb),
    );
    let hi = _mm_add_epi32(
        _mm_madd_epi16(_mm_unpackhi_epi16(a, b), s.ka),
        _mm_madd_epi16(_mm_unpackhi_epi16(c, d), s.kb),
    );
    // `packuswb` üst sözcüğü `[0, 255]`'e doyurur; alt sözcükten gelen düşük bayt çöptür.
    _mm_packus_epi16(lo, hi)
}

/// Çift ve tek sütunların dikey sonuçlarından 16 piksel.
#[target_feature(enable = "ssse3")]
#[inline]
fn birlestir(cift: __m128i, tek: __m128i) -> __m128i {
    _mm_or_si128(
        _mm_srli_epi16::<8>(cift),
        _mm_and_si128(tek, _mm_set1_epi16(-256)),
    )
}

/// 16 piksel: ara değerler `o`'ya yazılır; `DIKEY` ise çıktı pikselleri döner.
#[target_feature(enable = "ssse3")]
#[inline]
fn blok16<const FIVE_TAP: bool, const DORT: bool, const DIKEY: bool>(
    o: &Parca,
    e: [&Parca; 6],
    p: &Pencere,
    s: &WienerSabit,
) -> __m128i {
    let y0 = yatay8::<FIVE_TAP, DORT, 0>(p, s);
    let [o0, o1] = o.as_array_of_cells();
    o0.set(y0);
    if !DIKEY {
        o1.set(yatay8::<FIVE_TAP, DORT, 1>(p, s));
        return y0;
    }
    let v0 = dikey8::<FIVE_TAP>(e.map(|r| r.as_array_of_cells()[0].get()), y0, s);
    let y1 = yatay8::<FIVE_TAP, DORT, 1>(p, s);
    o1.set(y1);
    let v1 = dikey8::<FIVE_TAP>(e.map(|r| r.as_array_of_cells()[1].get()), y1, s);
    birlestir(v0, v1)
}

/// Satırın `orta`. parçasından sonrası, kenar kurallarıyla: satır başı, dilimin ya da satırın
/// sonuna taşan yüklemeler ve kısmi çıktı.
#[target_feature(enable = "ssse3")]
#[inline(never)]
fn satir_sonu<const FIVE_TAP: bool, const DORT: bool, const DIKEY: bool>(
    orta: usize,
    yeni: &AraSatir,
    cikti: &mut [u8],
    e: &[&AraSatir; 6],
    satir: &Satir<'_>,
    son: &Son,
    s: &WienerSabit,
) {
    let yukle = |bas: usize, dizin: __m128i| {
        let v = yukle16(satir.p, yukleme_yeri(bas, son.w, son.sag_var));
        _mm_shuffle_epi8(v, dizin)
    };
    for (k, kirp) in (orta..son.w.div_ceil(16)).zip(&son.kirp) {
        let x = 16 * k;
        let a = if k == 0 {
            _mm_alignr_epi8::<13>(yukle(0, kirp[0]), satir.sol)
        } else {
            yukle(x - 3, kirp[0])
        };
        // `P[x + 13 .. x + 19]` ile `a`dan yedi pencere.
        let u = yukle(x + 13, kirp[1]);
        let pencere = [
            a,
            _mm_alignr_epi8::<1>(u, a),
            _mm_alignr_epi8::<2>(u, a),
            _mm_alignr_epi8::<3>(u, a),
            _mm_alignr_epi8::<4>(u, a),
            _mm_alignr_epi8::<5>(u, a),
            _mm_alignr_epi8::<6>(u, a),
        ];
        let v = blok16::<FIVE_TAP, DORT, DIKEY>(&yeni[k], e.map(|r| &r[k]), &pencere, s);
        if DIKEY {
            let n = (son.w - x).min(16);
            kismi_yaz(&mut cikti[x..x + n], v, son.kismi);
        }
    }
}

/// Bir kaynak satırının yatay geçişi; `DIKEY` ise aynı döngüde `cikti` satırı da üretilir.
#[target_feature(enable = "ssse3")]
#[inline]
fn satir_yatay<const FIVE_TAP: bool, const DORT: bool, const DIKEY: bool>(
    yeni: &AraSatir,
    cikti: &mut [u8],
    e: &[&AraSatir; 6],
    satir: &Satir<'_>,
    son: &Son,
    s: &WienerSabit,
) {
    // `[0, orta)`: bütün yüklemeler (`P[x − 3 .. x + 19]`) izinli piksellerde, çıktı tam 16.
    // İlk parçanın satır başından önceki üç pikseli `sol`'dan gelir.
    let w = son.w;
    let sinir = if son.sag_var { satir.p.len() } else { w };
    let orta = (w / 16).min(sinir.saturating_sub(3) / 16);
    if orta > 0 {
        let y = |j: usize| mem::load_u8x16(mem::chunk::<u8, 16>(satir.p, j));
        let v = y(0);
        let pencere = [
            _mm_alignr_epi8::<13>(v, satir.sol),
            _mm_alignr_epi8::<14>(v, satir.sol),
            _mm_alignr_epi8::<15>(v, satir.sol),
            v,
            y(1),
            y(2),
            y(3),
        ];
        let v = blok16::<FIVE_TAP, DORT, DIKEY>(&yeni[0], e.map(|r| &r[0]), &pencere, s);
        if DIKEY {
            mem::store_u8x16(mem::chunk_mut::<u8, 16>(cikti, 0), v);
        }
    }
    if orta > 1 {
        let n = orta - 1;
        let p: [&[[u8; 16]]; 7] =
            core::array::from_fn(|j| &satir.p[13 + j..].as_chunks::<16>().0[..n]);
        let o = &yeni[1..=n];
        let [e0, e1, e2, e3, e4, e5] = e.map(|r| &r[1..=n]);
        let d: &mut [[u8; 16]] = if DIKEY {
            &mut cikti[16..].as_chunks_mut::<16>().0[..n]
        } else {
            &mut []
        };
        for k in 0..n {
            let v = blok16::<FIVE_TAP, DORT, DIKEY>(
                &o[k],
                [&e0[k], &e1[k], &e2[k], &e3[k], &e4[k], &e5[k]],
                &p.map(|q| mem::load_u8x16(&q[k])),
                s,
            );
            if DIKEY {
                mem::store_u8x16(&mut d[k], v);
            }
        }
    }
    if 16 * orta < w {
        satir_sonu::<FIVE_TAP, DORT, DIKEY>(orta, yeni, cikti, e, satir, son, s);
    }
}

/// Yeni satırı olmayan (altta en yakın satırın yinelendiği) çıktı satırı.
#[target_feature(enable = "ssse3")]
#[inline(never)]
fn satir_dikey<const FIVE_TAP: bool>(
    cikti: &mut [u8],
    e: &[&AraSatir; 6],
    son: &Son,
    s: &WienerSabit,
) {
    for (k, d) in cikti.chunks_mut(16).take(26).enumerate() {
        let blok = |j: usize| {
            let e = e.map(|r| r[k].as_array_of_cells()[j].get());
            dikey8::<FIVE_TAP>(e, e[5], s)
        };
        let v = birlestir(blok(0), blok(1));
        kismi_yaz(d, v, son.kismi);
    }
}

/// Satır sırası `i`: 0 ve 1 üst destek (`Lpf(0)`, `Lpf(1)`), `2..h + 2` bloğun satırları, sonraki
/// ikisi alt destek (`Lpf(6)`, `Lpf(7)`). Üstte ve altta eksik satırların yerine en yakın satır
/// geçer. Yeni satır halkada `i mod 8` yuvasına yazılır: önceki altı satırın yuvalarından ayrıdır.
/// `i`. satırla birlikte `i − GECIKME`. çıktı satırı tamamlanır.
#[target_feature(enable = "ssse3")]
fn wiener_ssse3_giris<const FIVE_TAP: bool, const DORT: bool>(
    dst: &mut [u8],
    c: &LrCtx<'_>,
    h: usize,
    filter: &[[i16; 8]; 2],
) {
    let gecikme = if FIVE_TAP { 4 } else { 5 };
    let s = wiener_sabit::<FIVE_TAP, DORT>(filter);
    let w = c.w;
    let ust = c.edges.contains(LrEdgeFlags::HAVE_TOP);
    let have_left = c.edges.contains(LrEdgeFlags::HAVE_LEFT);
    let sag_var = c.edges.contains(LrEdgeFlags::HAVE_RIGHT);
    // Kısa bloklarda alt destek kullanılmaz (dav1d `.v1` / `.v2` / `.v3` çıkışları).
    let alt = c.edges.contains(LrEdgeFlags::HAVE_BOTTOM) && h >= if ust { 4 } else { 6 };
    let son = son_kur(w, sag_var);
    let mut hor = [[[_mm_setzero_si128(); 2]; 26]; 8];
    let hor: [&AraSatir; 8] = Cell::from_mut(&mut hor)
        .as_array_of_cells()
        .each_ref()
        .map(Cell::as_array_of_cells);
    let ilk = if ust { 0 } else { 2 };
    let mut yuva = Yuvalar::dizi(&[ilk; 6]);
    for i in ilk..h + gecikme {
        let lpf = if i < 2 {
            Some(i)
        } else if alt && (h + 2..h + 4).contains(&i) {
            Some(i + 4 - h)
        } else {
            None
        };
        // Çıktı satırı kaynak satırından önce gelir: `dst` kaynak satırının başında bölünür.
        let (once, p, sol) = if let Some(k) = lpf {
            let taban = k * c.lpf_stride + c.lpf_x;
            let sol = have_left.then(|| {
                i32::from_le_bytes([0, c.lpf[taban - 3], c.lpf[taban - 2], c.lpf[taban - 1]])
            });
            (&mut *dst, &c.lpf[taban..], sol)
        } else if i < h + 2 {
            let r = i - 2;
            let sol = have_left.then(|| i32::from_le_bytes(*mem::chunk::<u8, 4>(c.left, 4 * r)));
            let (once, p) = dst.split_at_mut(r * c.stride);
            (once, &*p, sol)
        } else {
            // Kısa blokta (`h ≤ 2`) yinelenen satır ilk çıktıdan önce de gelebilir.
            if i >= gecikme {
                let e = core::array::from_fn(|j| hor[yuva.al(j)]);
                let taban = (i - gecikme) * c.stride;
                satir_dikey::<FIVE_TAP>(&mut dst[taban..taban + w], &e, &son, &s);
            }
            yuva.ekle(yuva.al(5));
            continue;
        };
        // `P[−3..0]` 13..16. baytlarda.
        let sol = match sol {
            Some(d) => _mm_slli_si128::<12>(_mm_cvtsi32_si128(d)),
            None => _mm_set1_epi8(p[0] as i8),
        };
        let satir = Satir { p, sol };
        let yer = i & 7;
        let e = core::array::from_fn(|j| hor[yuva.al(j)]);
        if i < gecikme {
            satir_yatay::<FIVE_TAP, DORT, false>(hor[yer], &mut [], &e, &satir, &son, &s);
        } else {
            let taban = (i - gecikme) * c.stride;
            let cikti = &mut once[taban..taban + w];
            satir_yatay::<FIVE_TAP, DORT, true>(hor[yer], cikti, &e, &satir, &son, &s);
        }
        yuva.ekle(yer);
    }
}
