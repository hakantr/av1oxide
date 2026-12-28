//! 8 bpc loop restoration (Wiener / SGRPROJ) x86_64 AVX2 çekirdekleri (`D02745`,
//! `D02752`, `D02727`, `D02733`, `D02739`; P46 Adım 3 / Paket A).
//!
//! ## Kaynak eşlemesi (`dav1d` @ `99f3354`, salt-okunur)
//!
//! | Kayıt | Yuva | Sembol | Kaynak |
//! |---|---|---|---|
//! | `D02745` | `wiener[0]` | `dav1d_wiener_filter7_8bpc_avx2` | `src/x86/looprestoration_avx2.asm:252-558`, `src/x86/looprestoration.h:73` |
//! | `D02752` | `wiener[1]` | `dav1d_wiener_filter5_8bpc_avx2` | `src/x86/looprestoration_avx2.asm:252-558`, `src/x86/looprestoration.h:74` |
//! | `D02727` | `sgr[0]` | `dav1d_sgr_filter_5x5_8bpc_avx2` | `src/x86/looprestoration_avx2.asm:560-1565`, `src/x86/looprestoration.h:75-77` |
//! | `D02733` | `sgr[1]` | `dav1d_sgr_filter_3x3_8bpc_avx2` | `src/x86/looprestoration_avx2.asm:560-1565`, `src/x86/looprestoration.h:75-77` |
//! | `D02739` | `sgr[2]` | `dav1d_sgr_filter_mix_8bpc_avx2` | `src/x86/looprestoration_avx2.asm:560-1565`, `src/x86/looprestoration.h:75-77` |
//!
//! ## Yalıtım ve güvenlik (P34 / GUV-02 / GUV-04)
//!
//! - Bu modülde tüm SIMD işlevleri yalnız `#[target_feature(enable = "avx2")]`
//!   taşır; EVEX yönergesi üretilmez (`0` EVEX).
//! - Kopyasız O(1) sözleşme: girişte [`wiener_sozlesmesi::<8>`] veya
//!   [`sgr_sozlesmesi::<8>`] ve `Avx2Token::new(CpuFlags::detect())`
//!   denetlenir; sözleşme dışı girdide ilgili skaler devir yardımcısıyla
//!   skaler gövdeye devredilir.
//! - Sınır-güvenli (`SentinelBuffer` / `OverReadProbe`): her kaynak satırı
//!   yalnız sözleşmenin izin verdiği pikseller okunarak yığın üzerindeki
//!   dolgulu `[u8; 420]` tamponuna hazırlanır; çıktı da yalnız `[0, w)`
//!   sütunlarına yazılır.

#![allow(unsafe_code)]
#![allow(clippy::needless_range_loop, clippy::too_many_arguments)]

use core::arch::x86_64::{
    __m256i, _mm256_add_epi16, _mm256_add_epi32, _mm256_adds_epi16, _mm256_alignr_epi8,
    _mm256_and_si256, _mm256_blendv_epi8, _mm256_cmpgt_epi8, _mm256_madd_epi16,
    _mm256_maddubs_epi16, _mm256_or_si256, _mm256_packus_epi16, _mm256_permute2x128_si256,
    _mm256_set1_epi8, _mm256_set1_epi16, _mm256_set1_epi32, _mm256_setzero_si256,
    _mm256_srai_epi16, _mm256_srli_epi16, _mm256_unpackhi_epi16, _mm256_unpacklo_epi16,
};
use core::cell::Cell;

use crate::cpu::Avx2Token;
use crate::dsp::lr::{
    LrBitDepth, LrEdgeFlags, LrFilterFn, LrParams, sgr_skaler_devret, sgr_sozlesmesi,
    wiener_skaler_devret, wiener_sozlesmesi,
};
use crate::dsp::x86::lr_avx2_sgr;
use crate::dsp::x86::lr_avx512_wiener::Yuvalar;
use crate::dsp::x86::lr_sse2::LrCtx;
use crate::dsp::x86::lr_ssse3::{OFS_KATSAYI, OFS_TERIM, genis_merkez};
use crate::dsp::x86::mem;

/// 8 bpc `wiener[tap_idx]` AVX2 kurucusu (`D02745`, `D02752`).
#[must_use]
pub const fn wiener_filter_fn(_token: Avx2Token, tap_idx: usize) -> Option<LrFilterFn> {
    match tap_idx {
        0 => Some(wiener_filter7_8bpc_avx2),
        1 => Some(wiener_filter5_8bpc_avx2),
        _ => None,
    }
}

/// 8 bpc `sgr[sgr_idx]` AVX2 kurucusu (`D02727`, `D02733`, `D02739`).
#[must_use]
pub const fn sgr_filter_fn(_token: Avx2Token, sgr_idx: usize) -> Option<LrFilterFn> {
    match sgr_idx {
        0 => Some(sgr_filter_5x5_8bpc_avx2),
        1 => Some(sgr_filter_3x3_8bpc_avx2),
        2 => Some(sgr_filter_mix_8bpc_avx2),
        _ => None,
    }
}

/// 8 bpc 7-dokunuşlu Wiener filtresi — AVX2 (`D02745`, `wiener[0]`).
fn wiener_filter7_8bpc_avx2(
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
    wiener_8bpc_avx2::<false>(
        0, dst, stride, left, lpf, lpf_stride, lpf_x, w, h, params, edges, bd,
    );
}

/// 8 bpc 5-dokunuşlu Wiener filtresi — AVX2 (`D02752`, `wiener[1]`).
fn wiener_filter5_8bpc_avx2(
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
    wiener_8bpc_avx2::<true>(
        1, dst, stride, left, lpf, lpf_stride, lpf_x, w, h, params, edges, bd,
    );
}

/// 8 bpc SGR 5×5 filtresi — AVX2 (`D02727`, `sgr[0]`).
fn sgr_filter_5x5_8bpc_avx2(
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
    sgr_8bpc_avx2::<0>(
        dst, stride, left, lpf, lpf_stride, lpf_x, w, h, params, edges, bd,
    );
}

/// 8 bpc SGR 3×3 filtresi — AVX2 (`D02733`, `sgr[1]`).
fn sgr_filter_3x3_8bpc_avx2(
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
    sgr_8bpc_avx2::<1>(
        dst, stride, left, lpf, lpf_stride, lpf_x, w, h, params, edges, bd,
    );
}

/// 8 bpc SGR karma (5×5 + 3×3) filtresi — AVX2 (`D02739`, `sgr[2]`).
fn sgr_filter_mix_8bpc_avx2(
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
    sgr_8bpc_avx2::<2>(
        dst, stride, left, lpf, lpf_stride, lpf_x, w, h, params, edges, bd,
    );
}

#[inline(always)]
fn wiener_8bpc_avx2<const FIVE_TAP: bool>(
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
    // SAFETY: (1) ISA: bu işlevin adresi yalnız `Avx2Token` ile verilir (`wiener_filter_fn`);
    // belirteç AVX2 tespiti + maske izninin kanıtıdır. (2) sınır: `wiener_sozlesmesi::<8>` `dst`,
    // `left` ve `lpf` dilimlerinin sınırlarını O(1) doğruladı; yatay geçiş kaynak satırları
    // sınır denetimli dilimlerden (`yukle32`) yükler, `w + 3` ötesindeki baytlar
    // yalnız kullanılmayan çıktı sütunlarına karışır ve çıktı yalnız `[0, w)` aralığına
    // yazılır. (3) hizalama/takma ad: tüm vektör yükleme ve saklamaları `mem`
    // içindeki hizasız sabit boyutlu dizi yardımcılarıyla yapılır.
    unsafe {
        if !FIVE_TAP || genis_merkez(filter) {
            wiener_avx2_giris::<FIVE_TAP, true>(dst, &c, h, filter);
        } else {
            wiener_avx2_giris::<FIVE_TAP, false>(dst, &c, h, filter);
        }
    }
}

#[inline(always)]
fn sgr_8bpc_avx2<const SGR_IDX: usize>(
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
    // SAFETY: (1) ISA: bu işlevin adresi yalnız `Avx2Token` ile verilir (`sgr_filter_fn`);
    // belirteç AVX2 tespiti + maske izninin kanıtıdır. (2) sınır: `sgr_sozlesmesi::<8>` `dst`,
    // `left` ve `lpf` dilimlerinin sınırlarını O(1) doğruladı; çekirdekler (`lr_avx2_sgr`,
    // `#![forbid(unsafe_code)]`) kaynak satırları sınır denetimli dilimlerden okur ve çıktıyı
    // yalnız `[0, w)` aralığına yazar. (3) hizalama/takma ad: tüm vektör yükleme ve
    // saklamaları `mem` içindeki hizasız sabit boyutlu dizi yardımcılarıyla yapılır.
    unsafe {
        match SGR_IDX {
            0 => lr_avx2_sgr::sgr_5x5_avx2_giris(dst, &c, h, s0, w0),
            1 => lr_avx2_sgr::sgr_3x3_avx2_giris(dst, &c, h, s1, w1),
            _ => lr_avx2_sgr::sgr_mix_avx2_giris(dst, &c, h, s0, s1, w0, w1),
        }
    }
}

// ---------------------------------------------------------------------------
// Wiener AVX2 (256-bit, 32 piksel / adım)
// ---------------------------------------------------------------------------
//
// Yöntem ve sayı aralıkları `lr_ssse3`'teki Wiener ile aynıdır: çift ve tek sütunlar ayrı
// yazmaçtadır, `P[x − 3 + j]` pencereleri kaydırılmış yüklemelerle gelir (`pshufb` yok) ve yeni
// satırın yatay ve dikey geçişi tek döngüdedir. Ara değer yazmaçtan kullanılır, halkadaki yuvasına
// da yazılır. Satır kaynaktan doğrudan yüklenir, kenarlar yazmaçta kurulur.

/// `0, 1, …, 31`.
const SIRA32: [u8; 32] = {
    let mut t = [0u8; 32];
    let mut i = 0;
    while i < 32 {
        t[i] = i as u8;
        i += 1;
    }
    t
};

/// `src[o..o + 32]`; dilim sonunu aşan kısım (yalnız düzlem sonundaki satırlarda) sıfırdır.
/// Aşan baytlar `w + 3` ötesindedir ve geçerli çıktıya karışmaz.
#[target_feature(enable = "avx2")]
#[inline]
fn yukle32(src: &[u8], o: usize) -> __m256i {
    if let Some(p) = src.get(o..o + 32) {
        mem::load_u8x32(mem::chunk::<u8, 32>(p, 0))
    } else {
        let mut t = [0u8; 32];
        let kalan = src.get(o..).unwrap_or(&[]);
        let n = kalan.len().min(32);
        t[..n].copy_from_slice(&kalan[..n]);
        mem::load_u8x32(&t)
    }
}

/// Çağrı başına bir kez kurulan sabitler (`lr_ssse3::WienerSabit`'in 256 bit karşılığı).
struct WienerSabit {
    /// Yatay katsayı çiftleri, `i8`.
    kat: [__m256i; 4],
    ofs: __m256i,
    /// 7 dokunuşta ara değere eklenen `2056`; 5 dokunuşta dikey dördüncü terim.
    ek: __m256i,
    /// Dikey katsayı çiftleri, 32 ile ölçekli: sonuç her dword'ün üst sözcüğündedir.
    ka: __m256i,
    kb: __m256i,
}

#[target_feature(enable = "avx2")]
#[inline]
fn wiener_sabit<const FIVE_TAP: bool, const DORT: bool>(filter: &[[i16; 8]; 2]) -> WienerSabit {
    let [fh, fv] = filter;
    let cift = |a: i16, b: i16| _mm256_set1_epi32(i32::from(a as u16) | (i32::from(b) << 16));
    let k32 = |a: i16| a.wrapping_mul(32);
    let (ka, kb) = if FIVE_TAP {
        (cift(k32(fv[1]), k32(fv[2])), cift(k32(fv[3]), OFS_KATSAYI))
    } else {
        (cift(k32(fv[0]), k32(fv[1])), cift(k32(fv[2]), k32(fv[3])))
    };
    let bayt =
        |a: i16, b: i16| _mm256_set1_epi16(i16::from_le_bytes([a as i8 as u8, b as i8 as u8]));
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
        ofs: _mm256_set1_epi16(-16380),
        ek: _mm256_set1_epi16(if FIVE_TAP { OFS_TERIM } else { 2056 }),
        ka,
        kb,
    }
}

/// Ara satırın 32'lik parçası: çift ve tek 16 sütun.
type Parca = Cell<[__m256i; 2]>;
/// Bir ara satır (`w ≤ 384` ve kısmi son parça).
type AraSatir = [Parca; 13];
/// 32 sütunun kaynak pencereleri: `[j] = P[x − 3 + j .. x + 29 + j]`.
type Pencere = [__m256i; 7];

/// Bir kaynak satırı: `p[k]` satırın `k`. pikseli, `sol`'un her şeridinin son üç baytı `P[−3..0]`.
/// `sol` 256 bittir: 128 bit yığına yazılıp 256 bit geri okunursa saklama iletilemez. `sag_var`
/// değilse `P[k ≥ w]` = `P[w − 1]`.
struct Satir<'a> {
    p: &'a [u8],
    sol: __m256i,
    w: usize,
    sag_var: bool,
}

/// `v`'nin ilk `d.len()` baytı (`1..=32`); kısmi yazmada iki sabit boylu saklama örtüşür.
#[target_feature(enable = "avx2")]
#[inline]
fn kismi_yaz(d: &mut [u8], v: __m256i) {
    #[inline(always)]
    fn iki<const N: usize>(d: &mut [u8], t: &[u8; 32]) {
        let bas = d.len() - N;
        *mem::chunk_mut::<u8, N>(d, 0) = *mem::chunk::<u8, N>(t, 0);
        *mem::chunk_mut::<u8, N>(d, bas) = *mem::chunk::<u8, N>(t, bas);
    }
    let n = d.len();
    if n >= 32 {
        mem::store_u8x32(mem::chunk_mut::<u8, 32>(d, 0), v);
        return;
    }
    let mut t = [0u8; 32];
    mem::store_u8x32(&mut t, v);
    if n >= 16 {
        iki::<16>(d, &t);
    } else if n >= 8 {
        iki::<8>(d, &t);
    } else if n >= 4 {
        iki::<4>(d, &t);
    } else {
        for (d, t) in d.iter_mut().zip(t) {
            *d = t;
        }
    }
}

/// `TEK = 0` ise çift, 1 ise tek 16 sütunun ara değeri.
#[target_feature(enable = "avx2")]
#[inline]
fn yatay16<const FIVE_TAP: bool, const DORT: bool, const TEK: usize>(
    p: &Pencere,
    s: &WienerSabit,
) -> __m256i {
    let k = |j: usize, i: usize| _mm256_maddubs_epi16(p[j + TEK], s.kat[i]);
    let (sol, sag) = if DORT {
        (
            _mm256_add_epi16(k(0, 0), k(2, 1)),
            _mm256_add_epi16(k(3, 2), k(5, 3)),
        )
    } else {
        (k(3, 1), _mm256_add_epi16(k(1, 0), k(4, 2)))
    };
    let t = _mm256_srai_epi16::<3>(_mm256_adds_epi16(_mm256_add_epi16(sol, s.ofs), sag));
    if FIVE_TAP {
        t
    } else {
        _mm256_add_epi16(t, s.ek)
    }
}

/// Dikey geçiş, 16 piksel: `e` önceki altı satırın aynı sütunları (eskiden yeniye), `y` en yeni
/// satır. 5 dokunuş `e[2..6]` ve `y`'yi kullanır. Sonuç her sözcüğün yüksek baytındadır.
#[target_feature(enable = "avx2")]
#[inline]
fn dikey16<const FIVE_TAP: bool>(e: [__m256i; 6], y: __m256i, s: &WienerSabit) -> __m256i {
    let l = |j: usize| e[j];
    let (a, b, c, d) = if FIVE_TAP {
        (
            _mm256_add_epi16(y, l(2)),
            _mm256_add_epi16(l(3), l(5)),
            l(4),
            s.ek,
        )
    } else {
        (
            _mm256_add_epi16(y, l(0)),
            _mm256_add_epi16(l(1), l(5)),
            _mm256_add_epi16(l(2), l(4)),
            l(3),
        )
    };
    let lo = _mm256_add_epi32(
        _mm256_madd_epi16(_mm256_unpacklo_epi16(a, b), s.ka),
        _mm256_madd_epi16(_mm256_unpacklo_epi16(c, d), s.kb),
    );
    let hi = _mm256_add_epi32(
        _mm256_madd_epi16(_mm256_unpackhi_epi16(a, b), s.ka),
        _mm256_madd_epi16(_mm256_unpackhi_epi16(c, d), s.kb),
    );
    // `packuswb` üst sözcüğü `[0, 255]`'e doyurur; alt sözcükten gelen düşük bayt çöptür.
    _mm256_packus_epi16(lo, hi)
}

/// Çift ve tek sütunların dikey sonuçlarından 32 piksel.
#[target_feature(enable = "avx2")]
#[inline]
fn birlestir(cift: __m256i, tek: __m256i) -> __m256i {
    _mm256_or_si256(
        _mm256_srli_epi16::<8>(cift),
        _mm256_and_si256(tek, _mm256_set1_epi16(-256)),
    )
}

/// 32 piksel: ara değerler `o`'ya yazılır; `DIKEY` ise çıktı pikselleri döner.
#[target_feature(enable = "avx2")]
#[inline]
fn blok32<const FIVE_TAP: bool, const DORT: bool, const DIKEY: bool>(
    o: &Parca,
    e: [&Parca; 6],
    p: &Pencere,
    s: &WienerSabit,
) -> __m256i {
    let y0 = yatay16::<FIVE_TAP, DORT, 0>(p, s);
    let [o0, o1] = o.as_array_of_cells();
    o0.set(y0);
    if !DIKEY {
        o1.set(yatay16::<FIVE_TAP, DORT, 1>(p, s));
        return y0;
    }
    let v0 = dikey16::<FIVE_TAP>(e.map(|r| r.as_array_of_cells()[0].get()), y0, s);
    let y1 = yatay16::<FIVE_TAP, DORT, 1>(p, s);
    o1.set(y1);
    let v1 = dikey16::<FIVE_TAP>(e.map(|r| r.as_array_of_cells()[1].get()), y1, s);
    birlestir(v0, v1)
}

/// `[sol | P[0..16]]`: `P[0..32]` ile `alignr` satır başından önceki pencereleri verir.
#[target_feature(enable = "avx2")]
#[inline]
fn sol_ekle(sol: __m256i, v: __m256i) -> __m256i {
    _mm256_permute2x128_si256::<0x02>(v, sol)
}

/// Satırın `orta`. parçasından sonrası (en çok iki parça), kenar kurallarıyla: satır başı,
/// dilimin ya da satırın sonuna taşan yüklemeler ve kısmi çıktı.
#[target_feature(enable = "avx2")]
#[inline(never)]
fn satir_sonu<const FIVE_TAP: bool, const DORT: bool, const DIKEY: bool>(
    orta: usize,
    yeni: &AraSatir,
    cikti: &mut [u8],
    e: &[&AraSatir; 6],
    satir: &Satir<'_>,
    s: &WienerSabit,
) {
    let w = satir.w;
    // `ilk`: vektörün 0. baytının `P` dizini.
    let sag = |v: __m256i, ilk: isize| {
        if satir.sag_var {
            return v;
        }
        let lim = (w as isize - 1 - ilk).clamp(-1, 127) as i8;
        let disari = _mm256_cmpgt_epi8(mem::load_u8x32(&SIRA32), _mm256_set1_epi8(lim));
        _mm256_blendv_epi8(v, _mm256_set1_epi8(satir.p[w - 1] as i8), disari)
    };
    for k in orta..w.div_ceil(32).min(13) {
        let x = 32 * k;
        let a = if k == 0 {
            let v = yukle32(satir.p, 0);
            _mm256_alignr_epi8::<13>(v, sol_ekle(satir.sol, v))
        } else {
            yukle32(satir.p, x - 3)
        };
        let a = sag(a, x as isize - 3);
        // `P[x + 13 .. x + 45]` ile `a`dan yedi pencere, şerit şerit.
        let u = sag(yukle32(satir.p, x + 13), x as isize + 13);
        let pencere = [
            a,
            _mm256_alignr_epi8::<1>(u, a),
            _mm256_alignr_epi8::<2>(u, a),
            _mm256_alignr_epi8::<3>(u, a),
            _mm256_alignr_epi8::<4>(u, a),
            _mm256_alignr_epi8::<5>(u, a),
            _mm256_alignr_epi8::<6>(u, a),
        ];
        let v = blok32::<FIVE_TAP, DORT, DIKEY>(&yeni[k], e.map(|r| &r[k]), &pencere, s);
        if DIKEY {
            let n = (w - x).min(32);
            kismi_yaz(&mut cikti[x..x + n], v);
        }
    }
}

/// Bir kaynak satırının yatay geçişi; `DIKEY` ise aynı döngüde `cikti` satırı da üretilir.
#[target_feature(enable = "avx2")]
#[inline]
fn satir_yatay<const FIVE_TAP: bool, const DORT: bool, const DIKEY: bool>(
    yeni: &AraSatir,
    cikti: &mut [u8],
    e: &[&AraSatir; 6],
    satir: &Satir<'_>,
    s: &WienerSabit,
) {
    // `[0, orta)`: bütün yüklemeler (`P[x − 3 .. x + 35]`) izinli piksellerde, çıktı tam 32.
    // İlk parçanın satır başından önceki üç pikseli `sol`'dan gelir.
    let w = satir.w;
    let sinir = if satir.sag_var { satir.p.len() } else { w };
    let orta = (w / 32).min(sinir.saturating_sub(3) / 32);
    if orta > 0 {
        let y = |j: usize| mem::load_u8x32(mem::chunk::<u8, 32>(satir.p, j));
        let v = y(0);
        let t = sol_ekle(satir.sol, v);
        let pencere = [
            _mm256_alignr_epi8::<13>(v, t),
            _mm256_alignr_epi8::<14>(v, t),
            _mm256_alignr_epi8::<15>(v, t),
            v,
            y(1),
            y(2),
            y(3),
        ];
        let v = blok32::<FIVE_TAP, DORT, DIKEY>(&yeni[0], e.map(|r| &r[0]), &pencere, s);
        if DIKEY {
            mem::store_u8x32(mem::chunk_mut::<u8, 32>(cikti, 0), v);
        }
    }
    if orta > 1 {
        let n = orta - 1;
        let p: [&[[u8; 32]]; 7] =
            core::array::from_fn(|j| &satir.p[29 + j..].as_chunks::<32>().0[..n]);
        let o = &yeni[1..=n];
        let [e0, e1, e2, e3, e4, e5] = e.map(|r| &r[1..=n]);
        let d: &mut [[u8; 32]] = if DIKEY {
            &mut cikti[32..].as_chunks_mut::<32>().0[..n]
        } else {
            &mut []
        };
        for k in 0..n {
            let v = blok32::<FIVE_TAP, DORT, DIKEY>(
                &o[k],
                [&e0[k], &e1[k], &e2[k], &e3[k], &e4[k], &e5[k]],
                &p.map(|q| mem::load_u8x32(&q[k])),
                s,
            );
            if DIKEY {
                mem::store_u8x32(&mut d[k], v);
            }
        }
    }
    if 32 * orta < w {
        satir_sonu::<FIVE_TAP, DORT, DIKEY>(orta, yeni, cikti, e, satir, s);
    }
}

/// Yeni satırı olmayan (altta en yakın satırın yinelendiği) çıktı satırı.
#[target_feature(enable = "avx2")]
#[inline(never)]
fn satir_dikey<const FIVE_TAP: bool>(cikti: &mut [u8], e: &[&AraSatir; 6], s: &WienerSabit) {
    for (k, d) in cikti.chunks_mut(32).take(13).enumerate() {
        let blok = |j: usize| {
            let e = e.map(|r| r[k].as_array_of_cells()[j].get());
            dikey16::<FIVE_TAP>(e, e[5], s)
        };
        kismi_yaz(d, birlestir(blok(0), blok(1)));
    }
}

/// Satır sırası `i`: 0 ve 1 üst destek (`Lpf(0)`, `Lpf(1)`), `2..h + 2` bloğun satırları, sonraki
/// ikisi alt destek (`Lpf(6)`, `Lpf(7)`). Üstte ve altta eksik satırların yerine en yakın satır
/// geçer. Yeni satır halkada `i mod 8` yuvasına yazılır: önceki altı satırın yuvalarından ayrıdır.
/// `i`. satırla birlikte `i − gecikme`. çıktı satırı tamamlanır.
#[target_feature(enable = "avx2")]
fn wiener_avx2_giris<const FIVE_TAP: bool, const DORT: bool>(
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
    let mut hor = [[[_mm256_setzero_si256(); 2]; 13]; 8];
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
                satir_dikey::<FIVE_TAP>(&mut dst[taban..taban + w], &e, &s);
            }
            yuva.ekle(yuva.al(5));
            continue;
        };
        let sol = match sol {
            Some(d) => _mm256_set1_epi32(d),
            None => _mm256_set1_epi8(p[0] as i8),
        };
        let satir = Satir { p, sol, w, sag_var };
        let yer = i & 7;
        let e = core::array::from_fn(|j| hor[yuva.al(j)]);
        if i < gecikme {
            satir_yatay::<FIVE_TAP, DORT, false>(hor[yer], &mut [], &e, &satir, &s);
        } else {
            let taban = (i - gecikme) * c.stride;
            let cikti = &mut once[taban..taban + w];
            satir_yatay::<FIVE_TAP, DORT, true>(hor[yer], cikti, &e, &satir, &s);
        }
        yuva.ekle(yer);
    }
}
