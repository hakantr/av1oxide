//! 8 bpc loop restoration (Wiener / SGRPROJ) x86_64 AVX-512ICL çekirdekleri
//! (`D02747` + `wiener[1]@8` takma adı, `D02729`, `D02735`, `D02741`; P46 Adım 3 / Paket A).
//!
//! ## Kaynak eşlemesi (`dav1d` @ `99f3354`, salt-okunur)
//!
//! | Kayıt | Yuva | Sembol | Kaynak |
//! |---|---|---|---|
//! | `D02747` | `wiener[0]`, `wiener[1]` | `dav1d_wiener_filter7_8bpc_avx512icl` | `src/x86/looprestoration_avx512.asm:212-502`, `src/x86/looprestoration.h:82-83` |
//! | `D02729` | `sgr[0]` | `dav1d_sgr_filter_5x5_8bpc_avx512icl` | `src/x86/looprestoration_avx512.asm:504-1219`, `src/x86/looprestoration.h:84-86` |
//! | `D02735` | `sgr[1]` | `dav1d_sgr_filter_3x3_8bpc_avx512icl` | `src/x86/looprestoration_avx512.asm:504-1219`, `src/x86/looprestoration.h:84-86` |
//! | `D02741` | `sgr[2]` | `dav1d_sgr_filter_mix_8bpc_avx512icl` | `src/x86/looprestoration_avx512.asm:504-1219`, `src/x86/looprestoration.h:84-86` |
//!
//! ## Yalıtım ve güvenlik (P34 / GUV-02 / GUV-04)
//!
//! - Bu modülde tüm SIMD işlevleri
//!   `#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]`
//!   taşır; `vpgather*` / `vpscatter*` yönergesi üretilmez (`0` gather/scatter,
//!   `SLOW_GATHER` engeli yoktur).
//! - Kopyasız O(1) sözleşme: girişte [`wiener_sozlesmesi::<8>`] veya
//!   [`sgr_sozlesmesi::<8>`] ve `Avx512IclToken::new(CpuFlags::detect())`
//!   denetlenir; sözleşme dışı girdide ilgili skaler devir yardımcısıyla
//!   skaler gövdeye devredilir.
//! - Sınır-güvenli (`SentinelBuffer` / `OverReadProbe`): her kaynak satırı
//!   yalnız sözleşmenin izin verdiği pikseller okunarak yığın üzerindeki
//!   dolgulu `[u8; 420]` tamponuna hazırlanır; çıktı da yalnız `[0, w)`
//!   sütunlarına yazılır.

#![allow(unsafe_code)]
#![allow(clippy::needless_range_loop, clippy::too_many_arguments)]

use core::arch::x86_64::{
    __m512i, _mm512_add_epi32, _mm512_castsi128_si512, _mm512_cvtepu8_epi16,
    _mm512_cvtusepi16_epi8, _mm512_madd_epi16, _mm512_mask_blend_epi8, _mm512_max_epi32,
    _mm512_min_epi32, _mm512_packs_epi32, _mm512_permutex2var_epi8, _mm512_permutexvar_epi64,
    _mm512_set1_epi8, _mm512_set1_epi16, _mm512_set1_epi32, _mm512_setr_epi64,
    _mm512_setzero_si512, _mm512_srai_epi32, _mm512_unpackhi_epi16, _mm512_unpacklo_epi16,
};
use core::arch::x86_64::{
    _MM_HINT_T0, _mm_cvtsi32_si128, _mm_prefetch, _mm512_add_epi16, _mm512_castsi512_si256,
    _mm512_dpbusd_epi32, _mm512_dpwssds_epi32, _mm512_max_epi16, _mm512_min_epi16,
    _mm512_packus_epi16, _mm512_permutexvar_epi8,
};

use crate::cpu::Avx512IclToken;
use crate::dsp::lr::{
    LrBitDepth, LrEdgeFlags, LrFilterFn, LrParams, sgr_skaler_devret, sgr_sozlesmesi,
    wiener_skaler_devret, wiener_sozlesmesi,
};
use crate::dsp::x86::lr_avx512_sgr::{
    SgrAra, fin_mix_n_m, fin3n, fin3n_m, fin5n, fin5n_m, h3_satir_m, h5_satir_m, h35_satir_m,
    prep3, prep5, row8, sgr_ara_ile, vert3_m, vert5_m,
};
use crate::dsp::x86::lr_avx512_wiener::{SERIT_H_MAX, WienerK, wiener_hizli_giris};
use crate::dsp::x86::lr_sse2::{HOR_STRIDE, LrCtx, PAD_ROW_LEN, RowRef, pad_row_8bpc};
use crate::dsp::x86::mem;

/// 8 bpc `wiener[0]` ve `wiener[1]` AVX512ICL kurucusu (`D02747`;
/// `src/x86/looprestoration.h:82-83`: iki yuva da `wiener_filter7_8bpc_avx512icl`'e bağlanır).
#[must_use]
pub const fn wiener_filter_fn(_token: Avx512IclToken, tap_idx: usize) -> Option<LrFilterFn> {
    match tap_idx {
        0 | 1 => Some(wiener_filter7_8bpc_avx512icl),
        _ => None,
    }
}

/// 8 bpc `sgr[sgr_idx]` AVX512ICL kurucusu (`D02729`, `D02735`, `D02741`).
#[must_use]
pub const fn sgr_filter_fn(_token: Avx512IclToken, sgr_idx: usize) -> Option<LrFilterFn> {
    match sgr_idx {
        0 => Some(sgr_filter_5x5_8bpc_avx512icl),
        1 => Some(sgr_filter_3x3_8bpc_avx512icl),
        2 => Some(sgr_filter_mix_8bpc_avx512icl),
        _ => None,
    }
}

/// 8 bpc 7-dokunuşlu (ve 5-dokunuşlu) Wiener filtresi — AVX512ICL (`D02747`, `wiener[0..2]`).
fn wiener_filter7_8bpc_avx512icl(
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
        0,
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
            0, dst, stride, left, lpf, lpf_stride, lpf_x, w, h, params, edges, bd,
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
    // SAFETY: (1) ISA: bu işlevin adresi yalnız `Avx512IclToken` ile verilir (`wiener_filter_fn`);
    // belirteç AVX512ICL tespiti + maske izninin kanıtıdır. (2) sınır: `wiener_sozlesmesi::<8>` `dst`,
    // `left` ve `lpf` dilimlerinin sınırlarını O(1) doğruladı; `pad_row_8bpc` yalnız
    // izinli pikselleri yığın tamponuna kopyalar ve çıktı yalnız `[0, w)` aralığına
    // yazılır. (3) hizalama/takma ad: tüm vektör yükleme ve saklamaları `mem`
    // içindeki hizasız sabit boyutlu dizi yardımcılarıyla yapılır.
    unsafe {
        wiener_avx512_giris(dst, &c, h, filter);
    }
}

/// 8 bpc SGR 5×5 filtresi — AVX512ICL (`D02729`, `sgr[0]`).
fn sgr_filter_5x5_8bpc_avx512icl(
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
    sgr_8bpc_avx512::<0>(
        dst, stride, left, lpf, lpf_stride, lpf_x, w, h, params, edges, bd,
    );
}

/// 8 bpc SGR 3×3 filtresi — AVX512ICL (`D02735`, `sgr[1]`).
fn sgr_filter_3x3_8bpc_avx512icl(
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
    sgr_8bpc_avx512::<1>(
        dst, stride, left, lpf, lpf_stride, lpf_x, w, h, params, edges, bd,
    );
}

/// 8 bpc SGR karma (5×5 + 3×3) filtresi — AVX512ICL (`D02741`, `sgr[2]`).
fn sgr_filter_mix_8bpc_avx512icl(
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
    sgr_8bpc_avx512::<2>(
        dst, stride, left, lpf, lpf_stride, lpf_x, w, h, params, edges, bd,
    );
}

#[inline(always)]
fn sgr_8bpc_avx512<const SGR_IDX: usize>(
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
    // SAFETY: (1) ISA: bu işlevin adresi yalnız `Avx512IclToken` ile verilir (`sgr_filter_fn`);
    // belirteç AVX512ICL tespiti + maske izninin kanıtıdır. (2) sınır: `sgr_sozlesmesi::<8>` `dst`,
    // `left` ve `lpf` dilimlerinin sınırlarını O(1) doğruladı; `pad_row_8bpc` yalnız
    // izinli pikselleri yığın tamponuna kopyalar ve çıktı yalnız `[0, w)` aralığına
    // yazılır. (3) hizalama/takma ad: tüm vektör yükleme ve saklamaları `mem`
    // içindeki hizasız sabit boyutlu dizi yardımcılarıyla yapılır.
    unsafe {
        match SGR_IDX {
            0 => sgr_5x5_avx512_giris(dst, &c, h, s0, w0),
            1 => sgr_3x3_avx512_giris(dst, &c, h, s1, w1),
            _ => sgr_mix_avx512_giris(dst, &c, h, s0, s1, w0, w1),
        }
    }
}

// ---------------------------------------------------------------------------
// Wiener AVX512ICL (512-bit, 32 piksel / adım)
// ---------------------------------------------------------------------------

/// Yatay geçişin `vpdpbusd` dizinleri: grup `g`, 128 bitlik lane `L`, dword
/// `j` → piksel `q = 8L + 4g + j` (`packssdw` lane içi birleşince doğal
/// sıra çıkar); `A`: `[q, q+1, q+2, q+3]`, `B`: `[q+4, q+5, q+6, q+3]`.
static WIENER_H_IDX: [[u8; 64]; 4] = {
    let mut t = [[0u8; 64]; 4];
    let mut g = 0;
    while g < 2 {
        let mut i = 0;
        while i < 16 {
            let q = 8 * (i / 4) + 4 * g + i % 4;
            t[2 * g][4 * i] = q as u8;
            t[2 * g][4 * i + 1] = (q + 1) as u8;
            t[2 * g][4 * i + 2] = (q + 2) as u8;
            t[2 * g][4 * i + 3] = (q + 3) as u8;
            t[2 * g + 1][4 * i] = (q + 4) as u8;
            t[2 * g + 1][4 * i + 1] = (q + 5) as u8;
            t[2 * g + 1][4 * i + 2] = (q + 6) as u8;
            t[2 * g + 1][4 * i + 3] = (q + 3) as u8;
            i += 1;
        }
        g += 1;
    }
    t
};

/// `vpermt2b` dizini: bayt `j < 3` ← ikinci kaynağın `j`. baytı (sol
/// sütunlar), aksi hâlde birinci kaynağın `j − 3`. baytı.
static KAYDIR3: [u8; 64] = {
    let mut t = [0u8; 64];
    let mut j = 0;
    while j < 64 {
        t[j] = if j < 3 { (64 + j) as u8 } else { (j - 3) as u8 };
        j += 1;
    }
    t
};

/// Yatay geçiş (dav1d `wiener_filter7` `.h` yöntemi): 64 baytlık pencereden
/// `vpermb` ile her `i32` şeridine dört komşu bayt dizilir, `vpdpbusd` dört
/// dokunuşu birden uygular. Merkez ağırlığı `f3 + 128` i8'e sığmadığından
/// iki dörtlüğe `127` ve `f3 + 1` olarak bölünür (AV1'de `f3 ∈ [−128, 90]`).
/// Dokunuşlar i8 aralığında değilse genel (`pmaddwd`) yola düşer.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
#[inline]
fn wiener_filter_h_avx512(
    out: &mut [i16; HOR_STRIDE],
    c: &LrCtx<'_>,
    dst: &[u8],
    row: RowRef,
    fh: &[i16; 8],
) {
    let i8e = |v: i16| i8::try_from(v).ok();
    let (Some(t0), Some(t1), Some(t2), Some(t4), Some(t5), Some(t6), Some(t3)) = (
        i8e(fh[0]),
        i8e(fh[1]),
        i8e(fh[2]),
        i8e(fh[4]),
        i8e(fh[5]),
        i8e(fh[6]),
        i8e(fh[3].wrapping_add(1)),
    ) else {
        return wiener_filter_h_avx512_genel(out, c, dst, row, fh);
    };
    let w = c.w;
    let have_left = c.edges.contains(LrEdgeFlags::HAVE_LEFT);
    let rreach = if c.edges.contains(LrEdgeFlags::HAVE_RIGHT) {
        3
    } else {
        0
    };
    // Pencere `x` = sütun `x − 3 .. x + 61` (dolgu tamponu yok: tampona
    // yazıp kaymış 64 baytlık pencerelerle geri okumak store-forwarding
    // takılmasıydı). `sol_icinde`: satır dilimi sütun −3'ten başlar.
    let (satir, sol_icinde, sol): (&[u8], bool, [u8; 3]) = match row {
        RowRef::Main(r) => {
            let base = r * c.stride;
            let satir = &dst[base..base + w + rreach];
            let sol = if have_left {
                let l = r * 4;
                [c.left[l + 1], c.left[l + 2], c.left[l + 3]]
            } else {
                [satir[0]; 3]
            };
            (satir, false, sol)
        }
        RowRef::Lpf(k) => {
            let base = k * c.lpf_stride + c.lpf_x;
            if have_left {
                (&c.lpf[base - 3..base + w + rreach], true, [0; 3])
            } else {
                let satir = &c.lpf[base..base + w + rreach];
                (satir, false, [satir[0]; 3])
            }
        }
    };
    let p_last = if sol_icinde {
        satir[3 + w - 1]
    } else {
        satir[w - 1]
    };
    let son = _mm512_set1_epi8(p_last as i8);
    let sol_v = _mm512_castsi128_si512(_mm_cvtsi32_si128(i32::from_le_bytes([
        sol[0], sol[1], sol[2], 0,
    ])));
    let kaydir3 = mem::load_u8x64(&KAYDIR3);
    let pencere = |x: usize| -> __m512i {
        let v = if sol_icinde {
            mem::load_u8_kn(&satir[x..], (satir.len() - x).min(64))
        } else if x == 0 {
            let v0 = mem::load_u8_kn(satir, satir.len().min(61));
            _mm512_permutex2var_epi8(v0, kaydir3, sol_v)
        } else {
            mem::load_u8_kn(&satir[x - 3..], (satir.len() + 3 - x).min(64))
        };
        // Sütun `w + rreach` ve ötesi son piksel (özgün dolgu kuyruğu).
        let sinir = w + rreach + 3 - x;
        if sinir < 64 {
            _mm512_mask_blend_epi8(!0u64 << sinir, v, son)
        } else {
            v
        }
    };
    let ka = _mm512_set1_epi32(i32::from_le_bytes([t0 as u8, t1 as u8, t2 as u8, 127]));
    let kb = _mm512_set1_epi32(i32::from_le_bytes([t4 as u8, t5 as u8, t6 as u8, t3 as u8]));
    let bias = _mm512_set1_epi32(16388);
    let z = _mm512_setzero_si512();
    let max_h = _mm512_set1_epi16(8191);
    let idx: [__m512i; 4] = core::array::from_fn(|k| mem::load_u8x64(&WIENER_H_IDX[k]));
    let grup = |v: __m512i, g: usize| {
        let a = _mm512_permutexvar_epi8(idx[2 * g], v);
        let b = _mm512_permutexvar_epi8(idx[2 * g + 1], v);
        _mm512_srai_epi32::<3>(_mm512_dpbusd_epi32(_mm512_dpbusd_epi32(bias, a, ka), b, kb))
    };
    let mut x = 0usize;
    while x < c.w {
        let v = pencere(x);
        // `packssdw` doğal sırayı kurar; doygunluk sonrası [0, 8191] kırpması
        // doğrudan kırpmayla aynıdır.
        let r = _mm512_packs_epi32(grup(v, 0), grup(v, 1));
        let r = _mm512_min_epi16(_mm512_max_epi16(r, z), max_h);
        mem::store_i16x32(mem::chunk_mut::<i16, 32>(out, x), r);
        x += 32;
    }
}

/// Genel yatay geçiş (`pmaddwd`, dokunuş aralığı sınırsız).
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
#[inline(never)]
fn wiener_filter_h_avx512_genel(
    out: &mut [i16; HOR_STRIDE],
    c: &LrCtx<'_>,
    dst: &[u8],
    row: RowRef,
    fh: &[i16; 8],
) {
    let mut pad = [0u8; PAD_ROW_LEN];
    pad_row_8bpc::<3>(&mut pad, c, dst, row);

    let z = _mm512_setzero_si512();
    let c06 = _mm512_set1_epi32((i32::from(fh[0]) & 0xffff) | ((i32::from(fh[6]) & 0xffff) << 16));
    let c15 = _mm512_set1_epi32((i32::from(fh[1]) & 0xffff) | ((i32::from(fh[5]) & 0xffff) << 16));
    let c24 = _mm512_set1_epi32((i32::from(fh[2]) & 0xffff) | ((i32::from(fh[4]) & 0xffff) << 16));
    let c3 = _mm512_set1_epi32(((i32::from(fh[3]) + 128) & 0xffff) | (16388 << 16));
    let one16 = _mm512_set1_epi16(1);
    let max_h = _mm512_set1_epi32(8191);

    let mut x = 0usize;
    while x < c.w {
        let p0 = _mm512_cvtepu8_epi16(mem::load_u8x32(mem::chunk::<u8, 32>(&pad, x)));
        let p1 = _mm512_cvtepu8_epi16(mem::load_u8x32(mem::chunk::<u8, 32>(&pad, x + 1)));
        let p2 = _mm512_cvtepu8_epi16(mem::load_u8x32(mem::chunk::<u8, 32>(&pad, x + 2)));
        let p3 = _mm512_cvtepu8_epi16(mem::load_u8x32(mem::chunk::<u8, 32>(&pad, x + 3)));
        let p4 = _mm512_cvtepu8_epi16(mem::load_u8x32(mem::chunk::<u8, 32>(&pad, x + 4)));
        let p5 = _mm512_cvtepu8_epi16(mem::load_u8x32(mem::chunk::<u8, 32>(&pad, x + 5)));
        let p6 = _mm512_cvtepu8_epi16(mem::load_u8x32(mem::chunk::<u8, 32>(&pad, x + 6)));

        let s_lo = _mm512_srai_epi32::<3>(_mm512_add_epi32(
            _mm512_add_epi32(
                _mm512_madd_epi16(_mm512_unpacklo_epi16(p0, p6), c06),
                _mm512_madd_epi16(_mm512_unpacklo_epi16(p1, p5), c15),
            ),
            _mm512_add_epi32(
                _mm512_madd_epi16(_mm512_unpacklo_epi16(p2, p4), c24),
                _mm512_madd_epi16(_mm512_unpacklo_epi16(p3, one16), c3),
            ),
        ));
        let s_hi = _mm512_srai_epi32::<3>(_mm512_add_epi32(
            _mm512_add_epi32(
                _mm512_madd_epi16(_mm512_unpackhi_epi16(p0, p6), c06),
                _mm512_madd_epi16(_mm512_unpackhi_epi16(p1, p5), c15),
            ),
            _mm512_add_epi32(
                _mm512_madd_epi16(_mm512_unpackhi_epi16(p2, p4), c24),
                _mm512_madd_epi16(_mm512_unpackhi_epi16(p3, one16), c3),
            ),
        ));

        let s_lo = _mm512_min_epi32(_mm512_max_epi32(s_lo, z), max_h);
        let s_hi = _mm512_min_epi32(_mm512_max_epi32(s_hi, z), max_h);
        let r = _mm512_packs_epi32(s_lo, s_hi);
        mem::store_i16x32(mem::chunk_mut::<i16, 32>(out, x), r);
        x += 32;
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
#[inline]
fn wiener_filter_v_row_avx512(
    dst: &mut [u8],
    c: &LrCtx<'_>,
    p_row: usize,
    r0: &[i16; HOR_STRIDE],
    r1: &[i16; HOR_STRIDE],
    r2: &[i16; HOR_STRIDE],
    r3: &[i16; HOR_STRIDE],
    r4: &[i16; HOR_STRIDE],
    r5: &[i16; HOR_STRIDE],
    r6: &[i16; HOR_STRIDE],
    fv: &[i16; 8],
) {
    if fv[0] == fv[6] && fv[1] == fv[5] && fv[2] == fv[4] {
        return wiener_filter_v_row_simetrik(dst, c, p_row, [r0, r1, r2, r3, r4, r5, r6], fv);
    }
    let z = _mm512_setzero_si512();
    let c06 = _mm512_set1_epi32((i32::from(fv[0]) & 0xffff) | ((i32::from(fv[6]) & 0xffff) << 16));
    let c15 = _mm512_set1_epi32((i32::from(fv[1]) & 0xffff) | ((i32::from(fv[5]) & 0xffff) << 16));
    let c24 = _mm512_set1_epi32((i32::from(fv[2]) & 0xffff) | ((i32::from(fv[4]) & 0xffff) << 16));
    let c3 = _mm512_set1_epi32(i32::from(fv[3]) & 0xffff);
    let bias = _mm512_set1_epi32(-261120);

    let p = p_row * c.stride;
    let satir = &mut dst[p..p + c.w];
    let mut x = 0usize;
    while x < c.w {
        let v0 = mem::load_i16x32(mem::chunk::<i16, 32>(r0, x));
        let v1 = mem::load_i16x32(mem::chunk::<i16, 32>(r1, x));
        let v2 = mem::load_i16x32(mem::chunk::<i16, 32>(r2, x));
        let v3 = mem::load_i16x32(mem::chunk::<i16, 32>(r3, x));
        let v4 = mem::load_i16x32(mem::chunk::<i16, 32>(r4, x));
        let v5 = mem::load_i16x32(mem::chunk::<i16, 32>(r5, x));
        let v6 = mem::load_i16x32(mem::chunk::<i16, 32>(r6, x));

        let s_lo = _mm512_srai_epi32::<11>(_mm512_add_epi32(
            _mm512_add_epi32(
                bias,
                _mm512_add_epi32(
                    _mm512_madd_epi16(_mm512_unpacklo_epi16(v0, v6), c06),
                    _mm512_madd_epi16(_mm512_unpacklo_epi16(v1, v5), c15),
                ),
            ),
            _mm512_add_epi32(
                _mm512_madd_epi16(_mm512_unpacklo_epi16(v2, v4), c24),
                _mm512_madd_epi16(_mm512_unpacklo_epi16(v3, z), c3),
            ),
        ));
        let s_hi = _mm512_srai_epi32::<11>(_mm512_add_epi32(
            _mm512_add_epi32(
                bias,
                _mm512_add_epi32(
                    _mm512_madd_epi16(_mm512_unpackhi_epi16(v0, v6), c06),
                    _mm512_madd_epi16(_mm512_unpackhi_epi16(v1, v5), c15),
                ),
            ),
            _mm512_add_epi32(
                _mm512_madd_epi16(_mm512_unpackhi_epi16(v2, v4), c24),
                _mm512_madd_epi16(_mm512_unpackhi_epi16(v3, z), c3),
            ),
        ));

        let max_v = _mm512_set1_epi32(255);
        let s_lo = _mm512_min_epi32(_mm512_max_epi32(s_lo, z), max_v);
        let s_hi = _mm512_min_epi32(_mm512_max_epi32(s_hi, z), max_v);
        let packed16 = _mm512_packs_epi32(s_lo, s_hi);
        let bytes = _mm512_cvtusepi16_epi8(packed16);
        // Doğrudan hedef satıra; kuyrukta yalnız `w − x` bayt yazılır (ara
        // satır tamponu ve satır başına kopya yok).
        if x + 32 <= c.w {
            mem::store_u8x32(mem::chunk_mut::<u8, 32>(satir, x), bytes);
        } else {
            mem::store_u8x32_kn(&mut satir[x..], bytes, c.w - x);
        }
        x += 32;
    }
}

/// Simetrik dikey süzgeç (AV1'de her zaman; dav1d `.hv` yöntemi): simetrik
/// satır çiftleri önce toplanır (`r0 + r6`, `r1 + r5`, `r2 + r4`; ara değerler
/// `[0, 8191]` olduğundan i16'ya sığar), her iki dokunuş tek `vpdpwssds`.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
#[inline]
fn wiener_filter_v_row_simetrik(
    dst: &mut [u8],
    c: &LrCtx<'_>,
    p_row: usize,
    r: [&[i16; HOR_STRIDE]; 7],
    fv: &[i16; 8],
) {
    let k01 = _mm512_set1_epi32((i32::from(fv[0]) & 0xffff) | ((i32::from(fv[1]) & 0xffff) << 16));
    let k23 = _mm512_set1_epi32((i32::from(fv[2]) & 0xffff) | ((i32::from(fv[3]) & 0xffff) << 16));
    let bias = _mm512_set1_epi32(-261120);
    let p = p_row * c.stride;
    let satir = &mut dst[p..p + c.w];
    let mut x = 0usize;
    while x < c.w {
        let ld = |k: usize| mem::load_i16x32(mem::chunk::<i16, 32>(r[k], x));
        let s06 = _mm512_add_epi16(ld(0), ld(6));
        let s15 = _mm512_add_epi16(ld(1), ld(5));
        let s24 = _mm512_add_epi16(ld(2), ld(4));
        let v3 = ld(3);
        let lo = _mm512_dpwssds_epi32(
            _mm512_dpwssds_epi32(bias, _mm512_unpacklo_epi16(s06, s15), k01),
            _mm512_unpacklo_epi16(s24, v3),
            k23,
        );
        let hi = _mm512_dpwssds_epi32(
            _mm512_dpwssds_epi32(bias, _mm512_unpackhi_epi16(s06, s15), k01),
            _mm512_unpackhi_epi16(s24, v3),
            k23,
        );
        // i32 → i16 → u8 doygun paketleme [0, 255] kırpmasıdır; `packuswb`
        // lane içi olduğundan qword'ler sıraya dizilir.
        let w16 = _mm512_packs_epi32(_mm512_srai_epi32::<11>(lo), _mm512_srai_epi32::<11>(hi));
        let b8 = _mm512_packus_epi16(w16, w16);
        let bytes = _mm512_castsi512_si256(_mm512_permutexvar_epi64(
            _mm512_setr_epi64(0, 2, 4, 6, 1, 3, 5, 7),
            b8,
        ));
        if x + 32 <= c.w {
            mem::store_u8x32(mem::chunk_mut::<u8, 32>(satir, x), bytes);
        } else {
            mem::store_u8x32_kn(&mut satir[x..], bytes, c.w - x);
        }
        x += 32;
    }
}

struct WienerAvx512State {
    /// Altı canlı halka satırı ve yeni yatay satır için bir boş yuva.
    hor: [[i16; HOR_STRIDE]; 7],
    ptrs: [usize; 7],
}

impl WienerAvx512State {
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
    #[inline]
    fn filter_h(&mut self, c: &LrCtx<'_>, dst: &[u8], row: RowRef, r: usize, fh: &[i16; 8]) {
        wiener_filter_h_avx512(&mut self.hor[r], c, dst, row, fh);
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
    #[inline]
    fn filter_v(&mut self, dst: &mut [u8], c: &LrCtx<'_>, p_row: usize, fv: &[i16; 8]) {
        wiener_filter_v_row_avx512(
            dst,
            c,
            p_row,
            &self.hor[self.ptrs[0]],
            &self.hor[self.ptrs[1]],
            &self.hor[self.ptrs[2]],
            &self.hor[self.ptrs[3]],
            &self.hor[self.ptrs[4]],
            &self.hor[self.ptrs[5]],
            &self.hor[self.ptrs[5]],
            fv,
        );
        self.ptrs.copy_within(1..6, 0);
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
    #[inline]
    fn filter_hv(
        &mut self,
        dst: &mut [u8],
        c: &LrCtx<'_>,
        p_row: usize,
        row: RowRef,
        filter: &[[i16; 8]; 2],
    ) {
        // Yatay sonuç, dikey geçişin okuduğu altı canlı satırın dışındaki bir
        // yuvaya yazılır (yedi yuvadan en az biri boştur) ve yeni satır olarak
        // halkaya girer: satır başına 2·w baytlık geçici kopya yok.
        let canli = self.ptrs[..6].iter().fold(0u8, |m, &p| m | (1 << p));
        let dst_row = (!canli).trailing_zeros() as usize;
        wiener_filter_h_avx512(&mut self.hor[dst_row], c, dst, row, &filter[0]);
        wiener_filter_v_row_avx512(
            dst,
            c,
            p_row,
            &self.hor[self.ptrs[0]],
            &self.hor[self.ptrs[1]],
            &self.hor[self.ptrs[2]],
            &self.hor[self.ptrs[3]],
            &self.hor[self.ptrs[4]],
            &self.hor[self.ptrs[5]],
            &self.hor[dst_row],
            &filter[1],
        );
        self.ptrs[6] = dst_row;
        self.ptrs.copy_within(1..7, 0);
        self.ptrs[6] = self.ptrs[0];
    }
}

/// Şeridin `h` satırını (sütun `0..w`) L1'e önceden getirir. 8K genişlikli
/// karelerde süzgeç aşamaları kare boyunca ayrı ayrı yürür ve şerit verisi
/// önbellekte değildir; satır başına ilk satır ıskaları art arda
/// beklenir. Getirme, ıskaları örtüştürür.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
#[inline]
fn serit_onceden_getir(dst: &[u8], stride: usize, w: usize, h: usize) {
    let p = dst.as_ptr();
    for r in 0..h {
        let mut x = 0usize;
        while x < w {
            _mm_prefetch::<{ _MM_HINT_T0 }>(p.wrapping_add(r * stride + x).cast());
            x += 64;
        }
    }
}

/// [`serit_onceden_getir`]'in sütun sıralı eşi: Wiener şeritleri sütun sırasıyla yürür, ilk
/// şeridin satır başı çizgileri önce gelmelidir.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
#[inline]
fn serit_onceden_getir_sutun(dst: &[u8], stride: usize, w: usize, h: usize) {
    let p = dst.as_ptr();
    let mut x = 0usize;
    while x < w {
        for r in 0..h {
            _mm_prefetch::<{ _MM_HINT_T0 }>(p.wrapping_add(r * stride + x).cast());
        }
        x += 64;
    }
    // Sonraki birimin (sağdaki `w` sütun) satır başı çizgileri: sütun sıralı yürüyüş donanım
    // akış önceden getiricisini kullanamaz; getirme bir çağrı öncesinden başlar.
    for r in 0..h {
        let mut x = w;
        while x < 2 * w {
            _mm_prefetch::<{ _MM_HINT_T0 }>(p.wrapping_add(r * stride + x).cast());
            x += 64;
        }
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
fn wiener_avx512_giris(dst: &mut [u8], c: &LrCtx<'_>, h: usize, filter: &[[i16; 8]; 2]) {
    if let Some(k) = WienerK::yeni(filter).filter(|_| h <= SERIT_H_MAX) {
        serit_onceden_getir_sutun(dst, c.stride, c.w, h);
        return wiener_hizli_giris(dst, c, h, &k);
    }
    serit_onceden_getir(dst, c.stride, c.w, h);
    let fh = &filter[0];
    let fv = &filter[1];
    let mut st = WienerAvx512State {
        hor: [[0; HOR_STRIDE]; 7],
        ptrs: [0; 7],
    };
    let mut h = h;
    let mut src_row = 0usize;
    let mut p_row = 0usize;

    let tail: usize = 'akis: {
        if c.edges.contains(LrEdgeFlags::HAVE_TOP) {
            st.ptrs[..6].copy_from_slice(&[0, 0, 1, 2, 2, 2]);
            st.filter_h(c, dst, RowRef::Lpf(0), 0, fh);
            st.filter_h(c, dst, RowRef::Lpf(1), 1, fh);
            st.filter_h(c, dst, RowRef::Main(src_row), 2, fh);
            src_row += 1;
            h -= 1;
            if h == 0 {
                break 'akis 1;
            }
            st.ptrs[4] = 3;
            st.ptrs[5] = 3;
            st.filter_h(c, dst, RowRef::Main(src_row), 3, fh);
            src_row += 1;
            h -= 1;
            if h == 0 {
                break 'akis 2;
            }
            st.ptrs[5] = 4;
            st.filter_h(c, dst, RowRef::Main(src_row), 4, fh);
            src_row += 1;
            h -= 1;
            if h == 0 {
                break 'akis 3;
            }
        } else {
            st.ptrs[..6].copy_from_slice(&[0; 6]);
            st.filter_h(c, dst, RowRef::Main(src_row), 0, fh);
            src_row += 1;
            h -= 1;
            if h == 0 {
                break 'akis 1;
            }
            st.ptrs[4] = 1;
            st.ptrs[5] = 1;
            st.filter_h(c, dst, RowRef::Main(src_row), 1, fh);
            src_row += 1;
            h -= 1;
            if h == 0 {
                break 'akis 2;
            }
            st.ptrs[5] = 2;
            st.filter_h(c, dst, RowRef::Main(src_row), 2, fh);
            src_row += 1;
            h -= 1;
            if h == 0 {
                break 'akis 3;
            }
            st.ptrs[6] = 3;
            st.filter_hv(dst, c, p_row, RowRef::Main(src_row), filter);
            src_row += 1;
            p_row += 1;
            h -= 1;
            if h == 0 {
                break 'akis 3;
            }
            st.ptrs[6] = 4;
            st.filter_hv(dst, c, p_row, RowRef::Main(src_row), filter);
            src_row += 1;
            p_row += 1;
            h -= 1;
            if h == 0 {
                break 'akis 3;
            }
        }

        st.ptrs[6] = st.ptrs[5] + 1;
        loop {
            st.filter_hv(dst, c, p_row, RowRef::Main(src_row), filter);
            src_row += 1;
            p_row += 1;
            h -= 1;
            if h == 0 {
                break;
            }
        }

        if !c.edges.contains(LrEdgeFlags::HAVE_BOTTOM) {
            break 'akis 3;
        }
        st.filter_hv(dst, c, p_row, RowRef::Lpf(6), filter);
        p_row += 1;
        st.filter_hv(dst, c, p_row, RowRef::Lpf(7), filter);
        p_row += 1;
        1
    };

    for _ in 0..tail {
        st.filter_v(dst, c, p_row, fv);
        p_row += 1;
    }
}
// ---------------------------------------------------------------------------
// SGR AVX512ICL (dav1d yöntemi; çekirdekler `lr_avx512_sgr.rs`)
// ---------------------------------------------------------------------------

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
fn sgr_3x3_avx512_giris(dst: &mut [u8], c: &LrCtx<'_>, h: usize, s1: u32, w1: i32) {
    serit_onceden_getir(dst, c.stride, c.w, h);
    sgr_ara_ile(|ara| sgr_3x3_govde(dst, c, h, s1, w1, ara));
}

#[allow(unused_assignments)]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
fn sgr_3x3_govde(dst: &mut [u8], c: &LrCtx<'_>, h: usize, s1: u32, w1: i32, ara: &mut SgrAra) {
    enum Kuyruk {
        Bitti,
        Vert2,
        Vert1,
    }
    let w = c.w;
    let sums = &mut ara.sums3;
    let ab = &mut ara.ab3;
    let nb = &mut ara.nb3;
    let mut cur = 0usize;
    let mut sp: [usize; 3];
    let mut h = h;
    let mut sr = 0usize;
    let mut dr = 0usize;
    // Çıktı bir satır geciktirilir: `fin3n`in kaymış `a|b` yüklemeleri, `vert3`ün az önce
    // sakladığı satıra değil bir önceki satıra gider (yazma→yükleme iletim hatası yok).
    let mut ob = 0usize;
    let mut bek: Option<usize> = None;

    macro_rules! row_h {
        ($row:expr, $r:expr) => {{
            let rw = row8::<2>(c, dst, $row);
            h3_satir_m!(&mut *sums, $r, &rw, w);
        }};
    }
    // Akışın ilk `a|b` satırı (`ab[-1]`).
    macro_rules! e0 {
        () => {{
            vert3_m!(&*sums, &mut sp, &mut *ab, 0, w, s1);
        }};
    }
    // İkinci satır (`ab[0]`): komşu durumu kurulur.
    macro_rules! e1 {
        () => {{
            vert3_m!(&*sums, &mut sp, &mut *ab, 1, w, s1);
            prep3(nb, &ab.p[0], &ab.p[1], w);
        }};
    }
    // Sonraki her satır (`ab[y+1]`): çıktı satırı `y`.
    macro_rules! ef {
        () => {{
            vert3_m!(&*sums, &mut sp, &mut *ab, ob, w, s1);
            if let Some(t) = bek {
                fin3n_m!(&mut *dst, dr * c.stride, &mut *nb, cur, &ab.p[t], w, w1);
                dr += 1;
                cur ^= 1;
            }
            bek = Some(ob);
            ob ^= 1;
        }};
    }
    macro_rules! bosalt {
        () => {{
            if let Some(t) = bek {
                fin3n(dst, dr * c.stride, nb, cur, &ab.p[t], w, w1);
            }
        }};
    }

    let kuyruk = 'akis: {
        if c.edges.contains(LrEdgeFlags::HAVE_TOP) {
            sp = [0, 1, 2];
            row_h!(RowRef::Lpf(0), 0);
            row_h!(RowRef::Lpf(1), 1);
            row_h!(RowRef::Main(sr), sp[2]);
            e0!();
            sr += 1;
            h -= 1;
            if h == 0 {
                break 'akis Kuyruk::Vert1;
            }
            row_h!(RowRef::Main(sr), sp[2]);
            e1!();
            sr += 1;
            h -= 1;
            if h == 0 {
                break 'akis Kuyruk::Vert2;
            }
        } else {
            sp = [0, 0, 0];
            row_h!(RowRef::Main(sr), 0);
            sr += 1;
            e0!();
            h -= 1;
            if h == 0 {
                break 'akis Kuyruk::Vert1;
            }
            sp[2] = 1;
            row_h!(RowRef::Main(sr), sp[2]);
            e1!();
            sr += 1;
            h -= 1;
            if h == 0 {
                break 'akis Kuyruk::Vert2;
            }
            sp[2] = 2;
        }

        loop {
            row_h!(RowRef::Main(sr), sp[2]);
            ef!();
            sr += 1;
            h -= 1;
            if h == 0 {
                break;
            }
        }

        if !c.edges.contains(LrEdgeFlags::HAVE_BOTTOM) {
            break 'akis Kuyruk::Vert2;
        }
        row_h!(RowRef::Lpf(6), sp[2]);
        ef!();
        row_h!(RowRef::Lpf(7), sp[2]);
        ef!();
        Kuyruk::Bitti
    };

    match kuyruk {
        Kuyruk::Bitti => {
            bosalt!();
            return;
        }
        Kuyruk::Vert2 => {
            sp[2] = sp[1];
            ef!();
        }
        Kuyruk::Vert1 => {
            sp[2] = sp[1];
            e1!();
        }
    }
    sp[2] = sp[1];
    ef!();
    bosalt!();
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
fn sgr_5x5_avx512_giris(dst: &mut [u8], c: &LrCtx<'_>, h: usize, s0: u32, w0: i32) {
    serit_onceden_getir(dst, c.stride, c.w, h);
    sgr_ara_ile(|ara| sgr_5x5_govde(dst, c, h, s0, w0, ara));
}

#[allow(unused_assignments)]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
fn sgr_5x5_govde(dst: &mut [u8], c: &LrCtx<'_>, h: usize, s0: u32, w0: i32, ara: &mut SgrAra) {
    enum Kuyruk {
        Output2,
        Vert2,
        Odd,
        Vert1,
    }
    let w = c.w;
    let sums = &mut ara.sums5;
    let ab = &mut ara.ab5;
    let nb = &mut ara.nb5;
    let mut sp: [usize; 5];
    let mut h = h;
    let mut sr = 0usize;
    let mut dr = 0usize;
    // Çıktı bir adım geciktirilir (bkz. `sgr_3x3_govde`): `fin5n` az önce saklanan satırı değil
    // bir öncekini yükler. `bek` = (`ab` yuvası, çıktı satırı sayısı).
    let mut ob = 0usize;
    let mut bek: Option<(usize, usize)> = None;

    macro_rules! row_h {
        ($row:expr, $r:expr) => {{
            let rw = row8::<3>(c, dst, $row);
            h5_satir_m!(&mut *sums, $r, &rw, w);
        }};
    }

    // Akışın ilk `a|b` satırı: `565` durumu kurulur.
    macro_rules! e0 {
        () => {{
            vert5_m!(&*sums, &mut sp, &mut *ab, 0, w, s0);
            prep5(nb, &ab.p[0], w);
        }};
    }
    // Sonraki satır: çıktı satırları (`h` = 2 ya da 1).
    macro_rules! ef {
        ($h:expr) => {{
            vert5_m!(&*sums, &mut sp, &mut *ab, ob, w, s0);
            if let Some((t, n)) = bek {
                fin5n_m!(
                    &mut *dst,
                    dr * c.stride,
                    c.stride,
                    &mut *nb,
                    &ab.p[t],
                    w,
                    n,
                    w0
                );
                dr += n;
            }
            bek = Some((ob, $h));
            ob ^= 1;
        }};
    }
    macro_rules! bosalt {
        () => {{
            if let Some((t, n)) = bek {
                fin5n(dst, dr * c.stride, c.stride, nb, &ab.p[t], w, n, w0);
            }
        }};
    }

    let kuyruk = 'akis: {
        if c.edges.contains(LrEdgeFlags::HAVE_TOP) {
            sp = [0, 0, 1, 2, 3];
            row_h!(RowRef::Lpf(0), 0);
            row_h!(RowRef::Lpf(1), 1);
            row_h!(RowRef::Main(sr), 2);
            sr += 1;
            h -= 1;
            if h == 0 {
                break 'akis Kuyruk::Vert1;
            }
            row_h!(RowRef::Main(sr), 3);
            sr += 1;
            e0!();
            h -= 1;
            if h == 0 {
                break 'akis Kuyruk::Vert2;
            }
            sp[3] = 4;
        } else {
            sp = [0; 5];
            row_h!(RowRef::Main(sr), 0);
            sr += 1;
            h -= 1;
            if h == 0 {
                break 'akis Kuyruk::Vert1;
            }
            sp[4] = 1;
            row_h!(RowRef::Main(sr), 1);
            sr += 1;
            e0!();
            h -= 1;
            if h == 0 {
                break 'akis Kuyruk::Vert2;
            }
            sp[3] = 2;
            sp[4] = 3;
            row_h!(RowRef::Main(sr), 2);
            sr += 1;
            h -= 1;
            if h == 0 {
                break 'akis Kuyruk::Odd;
            }
            row_h!(RowRef::Main(sr), 3);
            sr += 1;
            ef!(2);
            h -= 1;
            if h == 0 {
                break 'akis Kuyruk::Vert2;
            }
            sp[3] = 4;
        }

        loop {
            row_h!(RowRef::Main(sr), sp[3]);
            sr += 1;
            h -= 1;
            if h == 0 {
                break 'akis Kuyruk::Odd;
            }
            row_h!(RowRef::Main(sr), sp[4]);
            sr += 1;
            ef!(2);
            h -= 1;
            if h == 0 {
                break;
            }
        }

        if !c.edges.contains(LrEdgeFlags::HAVE_BOTTOM) {
            break 'akis Kuyruk::Vert2;
        }
        row_h!(RowRef::Lpf(6), sp[3]);
        row_h!(RowRef::Lpf(7), sp[4]);
        Kuyruk::Output2
    };

    let output_1 = match kuyruk {
        Kuyruk::Output2 => false,
        Kuyruk::Vert2 => {
            sp[3] = sp[2];
            sp[4] = sp[2];
            false
        }
        Kuyruk::Odd => {
            sp[4] = sp[3];
            ef!(2);
            true
        }
        Kuyruk::Vert1 => {
            sp[4] = sp[3];
            e0!();
            true
        }
    };
    if output_1 {
        sp[3] = sp[2];
        sp[4] = sp[2];
        ef!(1);
    } else {
        ef!(2);
    }
    bosalt!();
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
fn sgr_mix_avx512_giris(
    dst: &mut [u8],
    c: &LrCtx<'_>,
    h: usize,
    s0: u32,
    s1: u32,
    w0: i32,
    w1: i32,
) {
    serit_onceden_getir(dst, c.stride, c.w, h);
    sgr_ara_ile(|ara| sgr_mix_govde(dst, c, h, s0, s1, w0, w1, ara));
}

#[allow(unused_assignments)]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
fn sgr_mix_govde(
    dst: &mut [u8],
    c: &LrCtx<'_>,
    h: usize,
    s0: u32,
    s1: u32,
    w0: i32,
    w1: i32,
    ara: &mut SgrAra,
) {
    enum Kuyruk {
        Output2,
        Vert2,
        Odd,
        Vert1,
    }
    let w = c.w;
    let SgrAra {
        sums5,
        sums3,
        ab5,
        ab3,
        nb5,
        nb3,
    } = ara;
    let cur = 0usize;
    let mut n3 = 0usize;
    let mut sp5: [usize; 5];
    let mut sp3: [usize; 3];
    let mut h = h;
    let mut sr = 0usize;
    let mut dr = 0usize;

    macro_rules! row_h35 {
        ($row:expr, $r3:expr, $r5:expr) => {{
            let rw = row8::<3>(c, dst, $row);
            h35_satir_m!(&mut *sums3, $r3, &mut *sums5, $r5, &rw, w);
        }};
    }

    // 3×3 akışının ilk iki `a|b` satırı komşu durumunu kurar; sonrakiler çıktı
    // grubunun ilk yeni satırıdır (yuva 0).
    macro_rules! p1 {
        () => {{
            let sl = usize::from(n3 == 1);
            vert3_m!(&*sums3, &mut sp3, &mut *ab3, sl, w, s1);
            if n3 == 1 {
                prep3(nb3, &ab3.p[0], &ab3.p[1], w);
            }
            n3 += 1;
        }};
    }
    // 5×5 akışının ilk satırı: `565` durumu.
    macro_rules! e5 {
        () => {{
            vert5_m!(&*sums5, &mut sp5, &mut *ab5, 0, w, s0);
            prep5(nb5, &ab5.p[0], w);
        }};
    }
    // İki çıktı satırı: yeni 5×5 satırı + ikinci yeni 3×3 satırı (yuva 1).
    // İki çıktı satırı: yeni 5×5 satırı + ikinci yeni 3×3 satırı (yuva 1).
    macro_rules! g2 {
        () => {{
            vert5_m!(&*sums5, &mut sp5, &mut *ab5, 0, w, s0);
            vert3_m!(&*sums3, &mut sp3, &mut *ab3, 1, w, s1);
            fin_mix_n_m!(
                &mut *dst,
                dr * c.stride,
                c.stride,
                &mut *nb5,
                &ab5.p[0],
                &mut *nb3,
                cur,
                &ab3.p[0],
                &ab3.p[1],
                w,
                2,
                w0,
                w1,
            );
            dr += 2;
        }};
    }
    // Tek çıktı satırı: yeni 5×5 ve 3×3 satırları (yuva 0).
    macro_rules! g1 {
        () => {{
            vert5_m!(&*sums5, &mut sp5, &mut *ab5, 0, w, s0);
            vert3_m!(&*sums3, &mut sp3, &mut *ab3, 0, w, s1);
            fin_mix_n_m!(
                &mut *dst,
                dr * c.stride,
                c.stride,
                &mut *nb5,
                &ab5.p[0],
                &mut *nb3,
                cur,
                &ab3.p[0],
                &ab3.p[0],
                w,
                1,
                w0,
                w1,
            );
            dr += 1;
        }};
    }

    let kuyruk = 'akis: {
        if c.edges.contains(LrEdgeFlags::HAVE_TOP) {
            sp5 = [0, 0, 1, 2, 3];
            sp3 = [0, 1, 2];
            row_h35!(RowRef::Lpf(0), 0, 0);
            row_h35!(RowRef::Lpf(1), 1, 1);
            row_h35!(RowRef::Main(sr), 2, 2);
            sr += 1;
            p1!();
            h -= 1;
            if h == 0 {
                break 'akis Kuyruk::Vert1;
            }
            row_h35!(RowRef::Main(sr), sp3[2], 3);
            sr += 1;
            e5!();
            p1!();
            h -= 1;
            if h == 0 {
                break 'akis Kuyruk::Vert2;
            }
            sp5[3] = 4;
        } else {
            sp5 = [0; 5];
            sp3 = [0; 3];
            row_h35!(RowRef::Main(sr), 0, 0);
            sr += 1;
            p1!();
            h -= 1;
            if h == 0 {
                break 'akis Kuyruk::Vert1;
            }
            sp5[4] = 1;
            sp3[2] = 1;
            row_h35!(RowRef::Main(sr), 1, 1);
            sr += 1;
            e5!();
            p1!();
            h -= 1;
            if h == 0 {
                break 'akis Kuyruk::Vert2;
            }
            sp5[3] = 2;
            sp5[4] = 3;
            sp3[2] = 2;
            row_h35!(RowRef::Main(sr), 2, 2);
            sr += 1;
            p1!();
            h -= 1;
            if h == 0 {
                break 'akis Kuyruk::Odd;
            }
            row_h35!(RowRef::Main(sr), sp3[2], 3);
            sr += 1;
            g2!();
            h -= 1;
            if h == 0 {
                break 'akis Kuyruk::Vert2;
            }
            sp5[3] = 4;
        }

        loop {
            row_h35!(RowRef::Main(sr), sp3[2], sp5[3]);
            sr += 1;
            p1!();
            h -= 1;
            if h == 0 {
                break 'akis Kuyruk::Odd;
            }
            row_h35!(RowRef::Main(sr), sp3[2], sp5[4]);
            sr += 1;
            g2!();
            h -= 1;
            if h == 0 {
                break;
            }
        }

        if !c.edges.contains(LrEdgeFlags::HAVE_BOTTOM) {
            break 'akis Kuyruk::Vert2;
        }
        row_h35!(RowRef::Lpf(6), sp3[2], sp5[3]);
        p1!();
        row_h35!(RowRef::Lpf(7), sp3[2], sp5[4]);
        Kuyruk::Output2
    };

    let output_1 = match kuyruk {
        Kuyruk::Output2 => false,
        Kuyruk::Vert2 => {
            sp5[3] = sp5[2];
            sp5[4] = sp5[2];
            sp3[2] = sp3[1];
            p1!();
            sp3[2] = sp3[1];
            false
        }
        Kuyruk::Odd => {
            sp5[4] = sp5[3];
            sp3[2] = sp3[1];
            g2!();
            true
        }
        Kuyruk::Vert1 => {
            sp5[4] = sp5[3];
            sp3[2] = sp3[1];
            e5!();
            p1!();
            true
        }
    };
    if output_1 {
        sp5[3] = sp5[2];
        sp5[4] = sp5[2];
        sp3[2] = sp3[1];
        g1!();
    } else {
        g2!();
    }
}
