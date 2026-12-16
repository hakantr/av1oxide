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
//! - Sınır-güvenli (`SentinelBuffer` / `OverReadProbe`): Wiener'de her kaynak satırı
//!   yalnız sözleşmenin izin verdiği pikseller okunarak yığın üzerindeki
//!   dolgulu `[u8; 420]` tamponuna hazırlanır; çıktı da yalnız `[0, w)`
//!   sütunlarına yazılır.
//! - SGR çekirdekleri [`super::lr_ssse3_sgr`] modülündedir (`#![forbid(unsafe_code)]`,
//!   AVX2/AVX-512 SGR tasarımının 8 piksellik karşılığı); bu modül yalnız sözleşme
//!   denetimini ve girişi taşır.

#![allow(unsafe_code)]
#![allow(clippy::needless_range_loop, clippy::too_many_arguments)]

use core::arch::x86_64::{
    __m128i, _mm_add_epi32, _mm_madd_epi16, _mm_set1_epi16, _mm_set1_epi32, _mm_setzero_si128,
    _mm_srai_epi32, _mm_unpackhi_epi8, _mm_unpackhi_epi16, _mm_unpacklo_epi8, _mm_unpacklo_epi16,
};

use crate::cpu::Ssse3Token;
use crate::dsp::lr::{
    LrBitDepth, LrEdgeFlags, LrFilterFn, LrParams, sgr_skaler_devret, sgr_sozlesmesi,
    wiener_skaler_devret, wiener_sozlesmesi,
};
use crate::dsp::x86::lr_sse2::{
    HOR_STRIDE, LrCtx, PAD_ROW_LEN, RowRef, pack32_to_14b_sse2, pack32_to_u8x16_sse2, pad_row_8bpc,
};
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
    // `left` ve `lpf` dilimlerinin sınırlarını O(1) doğruladı; `pad_row_8bpc` yalnız
    // izinli pikselleri yığın tamponuna kopyalar ve çıktı yalnız `[0, w)` aralığına
    // yazılır. (3) hizalama/takma ad: tüm vektör yükleme ve saklamaları `mem`
    // içindeki hizasız sabit boyutlu dizi yardımcılarıyla yapılır.
    unsafe {
        wiener_ssse3_giris::<FIVE_TAP>(dst, &c, h, filter);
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
// Wiener SSSE3 (`_mm_maddubs_epi16` + `_mm_madd_epi16`)
// ---------------------------------------------------------------------------

#[target_feature(enable = "ssse3")]
#[inline]
fn wiener_filter_h_ssse3<const FIVE_TAP: bool>(
    out: &mut [i16; HOR_STRIDE],
    c: &LrCtx<'_>,
    dst: &[u8],
    row: RowRef,
    fh: &[i16; 8],
) {
    let mut pad = [0u8; PAD_ROW_LEN];
    pad_row_8bpc::<3>(&mut pad, c, dst, row);

    let z = _mm_setzero_si128();
    let c06 = _mm_set1_epi32((i32::from(fh[0]) & 0xffff) | ((i32::from(fh[6]) & 0xffff) << 16));
    let c15 = _mm_set1_epi32((i32::from(fh[1]) & 0xffff) | ((i32::from(fh[5]) & 0xffff) << 16));
    let c24 = _mm_set1_epi32((i32::from(fh[2]) & 0xffff) | ((i32::from(fh[4]) & 0xffff) << 16));
    let c3 = _mm_set1_epi32(((i32::from(fh[3]) + 128) & 0xffff) | (16388 << 16));
    let one16 = _mm_set1_epi16(1);

    let mut x = 0usize;
    while x < c.w {
        let p0 = mem::load_u8x16(mem::chunk::<u8, 16>(&pad, x));
        let p1 = mem::load_u8x16(mem::chunk::<u8, 16>(&pad, x + 1));
        let p2 = mem::load_u8x16(mem::chunk::<u8, 16>(&pad, x + 2));
        let p3 = mem::load_u8x16(mem::chunk::<u8, 16>(&pad, x + 3));
        let p4 = mem::load_u8x16(mem::chunk::<u8, 16>(&pad, x + 4));
        let p5 = mem::load_u8x16(mem::chunk::<u8, 16>(&pad, x + 5));
        let p6 = mem::load_u8x16(mem::chunk::<u8, 16>(&pad, x + 6));

        let p1_lo = _mm_unpacklo_epi8(p1, z);
        let p1_hi = _mm_unpackhi_epi8(p1, z);
        let p2_lo = _mm_unpacklo_epi8(p2, z);
        let p2_hi = _mm_unpackhi_epi8(p2, z);
        let p3_lo = _mm_unpacklo_epi8(p3, z);
        let p3_hi = _mm_unpackhi_epi8(p3, z);
        let p4_lo = _mm_unpacklo_epi8(p4, z);
        let p4_hi = _mm_unpackhi_epi8(p4, z);
        let p5_lo = _mm_unpacklo_epi8(p5, z);
        let p5_hi = _mm_unpackhi_epi8(p5, z);

        let mut s0 = _mm_add_epi32(
            _mm_add_epi32(
                _mm_madd_epi16(_mm_unpacklo_epi16(p1_lo, p5_lo), c15),
                _mm_madd_epi16(_mm_unpacklo_epi16(p2_lo, p4_lo), c24),
            ),
            _mm_madd_epi16(_mm_unpacklo_epi16(p3_lo, one16), c3),
        );
        let mut s1 = _mm_add_epi32(
            _mm_add_epi32(
                _mm_madd_epi16(_mm_unpackhi_epi16(p1_lo, p5_lo), c15),
                _mm_madd_epi16(_mm_unpackhi_epi16(p2_lo, p4_lo), c24),
            ),
            _mm_madd_epi16(_mm_unpackhi_epi16(p3_lo, one16), c3),
        );
        let mut s2 = _mm_add_epi32(
            _mm_add_epi32(
                _mm_madd_epi16(_mm_unpacklo_epi16(p1_hi, p5_hi), c15),
                _mm_madd_epi16(_mm_unpacklo_epi16(p2_hi, p4_hi), c24),
            ),
            _mm_madd_epi16(_mm_unpacklo_epi16(p3_hi, one16), c3),
        );
        let mut s3 = _mm_add_epi32(
            _mm_add_epi32(
                _mm_madd_epi16(_mm_unpackhi_epi16(p1_hi, p5_hi), c15),
                _mm_madd_epi16(_mm_unpackhi_epi16(p2_hi, p4_hi), c24),
            ),
            _mm_madd_epi16(_mm_unpackhi_epi16(p3_hi, one16), c3),
        );

        if !FIVE_TAP {
            let p0_lo = _mm_unpacklo_epi8(p0, z);
            let p0_hi = _mm_unpackhi_epi8(p0, z);
            let p6_lo = _mm_unpacklo_epi8(p6, z);
            let p6_hi = _mm_unpackhi_epi8(p6, z);
            s0 = _mm_add_epi32(s0, _mm_madd_epi16(_mm_unpacklo_epi16(p0_lo, p6_lo), c06));
            s1 = _mm_add_epi32(s1, _mm_madd_epi16(_mm_unpackhi_epi16(p0_lo, p6_lo), c06));
            s2 = _mm_add_epi32(s2, _mm_madd_epi16(_mm_unpacklo_epi16(p0_hi, p6_hi), c06));
            s3 = _mm_add_epi32(s3, _mm_madd_epi16(_mm_unpackhi_epi16(p0_hi, p6_hi), c06));
        }

        s0 = _mm_srai_epi32::<3>(s0);
        s1 = _mm_srai_epi32::<3>(s1);
        s2 = _mm_srai_epi32::<3>(s2);
        s3 = _mm_srai_epi32::<3>(s3);

        let r_lo = pack32_to_14b_sse2(s0, s1);
        let r_hi = pack32_to_14b_sse2(s2, s3);

        mem::store_i16x8(mem::chunk_mut::<i16, 8>(out, x), r_lo);
        mem::store_i16x8(mem::chunk_mut::<i16, 8>(out, x + 8), r_hi);
        x += 16;
    }
}

#[target_feature(enable = "ssse3")]
#[inline]
fn wiener_filter_v_row_ssse3<const FIVE_TAP: bool>(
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
    let z = _mm_setzero_si128();
    let c06 = _mm_set1_epi32((i32::from(fv[0]) & 0xffff) | ((i32::from(fv[6]) & 0xffff) << 16));
    let c15 = _mm_set1_epi32((i32::from(fv[1]) & 0xffff) | ((i32::from(fv[5]) & 0xffff) << 16));
    let c24 = _mm_set1_epi32((i32::from(fv[2]) & 0xffff) | ((i32::from(fv[4]) & 0xffff) << 16));
    let c3 = _mm_set1_epi32(i32::from(fv[3]) & 0xffff);
    let bias = _mm_set1_epi32(-261120);

    let mut out_row = [0u8; HOR_STRIDE];
    let mut x = 0usize;
    while x < c.w {
        let sum_8 = |off: usize| -> (__m128i, __m128i) {
            let v1 = mem::load_i16x8(mem::chunk::<i16, 8>(r1, off));
            let v2 = mem::load_i16x8(mem::chunk::<i16, 8>(r2, off));
            let v3 = mem::load_i16x8(mem::chunk::<i16, 8>(r3, off));
            let v4 = mem::load_i16x8(mem::chunk::<i16, 8>(r4, off));
            let v5 = mem::load_i16x8(mem::chunk::<i16, 8>(r5, off));

            let mut s_lo = _mm_add_epi32(
                _mm_add_epi32(bias, _mm_madd_epi16(_mm_unpacklo_epi16(v1, v5), c15)),
                _mm_add_epi32(
                    _mm_madd_epi16(_mm_unpacklo_epi16(v2, v4), c24),
                    _mm_madd_epi16(_mm_unpacklo_epi16(v3, z), c3),
                ),
            );
            let mut s_hi = _mm_add_epi32(
                _mm_add_epi32(bias, _mm_madd_epi16(_mm_unpackhi_epi16(v1, v5), c15)),
                _mm_add_epi32(
                    _mm_madd_epi16(_mm_unpackhi_epi16(v2, v4), c24),
                    _mm_madd_epi16(_mm_unpackhi_epi16(v3, z), c3),
                ),
            );

            if !FIVE_TAP {
                let v0 = mem::load_i16x8(mem::chunk::<i16, 8>(r0, off));
                let v6 = mem::load_i16x8(mem::chunk::<i16, 8>(r6, off));
                s_lo = _mm_add_epi32(s_lo, _mm_madd_epi16(_mm_unpacklo_epi16(v0, v6), c06));
                s_hi = _mm_add_epi32(s_hi, _mm_madd_epi16(_mm_unpackhi_epi16(v0, v6), c06));
            }

            (_mm_srai_epi32::<11>(s_lo), _mm_srai_epi32::<11>(s_hi))
        };

        let (s0, s1) = sum_8(x);
        let (s2, s3) = sum_8(x + 8);
        let bytes = pack32_to_u8x16_sse2(s0, s1, s2, s3);
        mem::store_u8x16(mem::chunk_mut::<u8, 16>(&mut out_row, x), bytes);
        x += 16;
    }

    let p = p_row * c.stride;
    dst[p..p + c.w].copy_from_slice(&out_row[..c.w]);
}

struct WienerSsse3State {
    hor: [[i16; HOR_STRIDE]; 6],
    tmp: [i16; HOR_STRIDE],
    ptrs: [usize; 7],
}

impl WienerSsse3State {
    #[target_feature(enable = "ssse3")]
    #[inline]
    fn filter_h<const FIVE_TAP: bool>(
        &mut self,
        c: &LrCtx<'_>,
        dst: &[u8],
        row: RowRef,
        r: usize,
        fh: &[i16; 8],
    ) {
        wiener_filter_h_ssse3::<FIVE_TAP>(&mut self.hor[r], c, dst, row, fh);
    }

    #[target_feature(enable = "ssse3")]
    #[inline]
    fn filter_v<const FIVE_TAP: bool>(
        &mut self,
        dst: &mut [u8],
        c: &LrCtx<'_>,
        p_row: usize,
        fv: &[i16; 8],
    ) {
        wiener_filter_v_row_ssse3::<FIVE_TAP>(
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

    #[target_feature(enable = "ssse3")]
    #[inline]
    fn filter_hv<const FIVE_TAP: bool>(
        &mut self,
        dst: &mut [u8],
        c: &LrCtx<'_>,
        p_row: usize,
        row: RowRef,
        filter: &[[i16; 8]; 2],
    ) {
        wiener_filter_h_ssse3::<FIVE_TAP>(&mut self.tmp, c, dst, row, &filter[0]);
        wiener_filter_v_row_ssse3::<FIVE_TAP>(
            dst,
            c,
            p_row,
            &self.hor[self.ptrs[0]],
            &self.hor[self.ptrs[1]],
            &self.hor[self.ptrs[2]],
            &self.hor[self.ptrs[3]],
            &self.hor[self.ptrs[4]],
            &self.hor[self.ptrs[5]],
            &self.tmp,
            &filter[1],
        );
        let dst_row = self.ptrs[6];
        let w = c.w;
        self.hor[dst_row][..w].copy_from_slice(&self.tmp[..w]);
        self.ptrs.copy_within(1..7, 0);
        self.ptrs[6] = self.ptrs[0];
    }
}

#[target_feature(enable = "ssse3")]
fn wiener_ssse3_giris<const FIVE_TAP: bool>(
    dst: &mut [u8],
    c: &LrCtx<'_>,
    h: usize,
    filter: &[[i16; 8]; 2],
) {
    let fh = &filter[0];
    let fv = &filter[1];
    let mut st = WienerSsse3State {
        hor: [[0; HOR_STRIDE]; 6],
        tmp: [0; HOR_STRIDE],
        ptrs: [0; 7],
    };
    let mut h = h;
    let mut src_row = 0usize;
    let mut p_row = 0usize;

    let tail: usize = 'akis: {
        if c.edges.contains(LrEdgeFlags::HAVE_TOP) {
            st.ptrs[..6].copy_from_slice(&[0, 0, 1, 2, 2, 2]);
            st.filter_h::<FIVE_TAP>(c, dst, RowRef::Lpf(0), 0, fh);
            st.filter_h::<FIVE_TAP>(c, dst, RowRef::Lpf(1), 1, fh);
            st.filter_h::<FIVE_TAP>(c, dst, RowRef::Main(src_row), 2, fh);
            src_row += 1;
            h -= 1;
            if h == 0 {
                break 'akis 1;
            }
            st.ptrs[4] = 3;
            st.ptrs[5] = 3;
            st.filter_h::<FIVE_TAP>(c, dst, RowRef::Main(src_row), 3, fh);
            src_row += 1;
            h -= 1;
            if h == 0 {
                break 'akis 2;
            }
            st.ptrs[5] = 4;
            st.filter_h::<FIVE_TAP>(c, dst, RowRef::Main(src_row), 4, fh);
            src_row += 1;
            h -= 1;
            if h == 0 {
                break 'akis 3;
            }
        } else {
            st.ptrs[..6].copy_from_slice(&[0; 6]);
            st.filter_h::<FIVE_TAP>(c, dst, RowRef::Main(src_row), 0, fh);
            src_row += 1;
            h -= 1;
            if h == 0 {
                break 'akis 1;
            }
            st.ptrs[4] = 1;
            st.ptrs[5] = 1;
            st.filter_h::<FIVE_TAP>(c, dst, RowRef::Main(src_row), 1, fh);
            src_row += 1;
            h -= 1;
            if h == 0 {
                break 'akis 2;
            }
            st.ptrs[5] = 2;
            st.filter_h::<FIVE_TAP>(c, dst, RowRef::Main(src_row), 2, fh);
            src_row += 1;
            h -= 1;
            if h == 0 {
                break 'akis 3;
            }
            st.ptrs[6] = 3;
            st.filter_hv::<FIVE_TAP>(dst, c, p_row, RowRef::Main(src_row), filter);
            src_row += 1;
            p_row += 1;
            h -= 1;
            if h == 0 {
                break 'akis 3;
            }
            st.ptrs[6] = 4;
            st.filter_hv::<FIVE_TAP>(dst, c, p_row, RowRef::Main(src_row), filter);
            src_row += 1;
            p_row += 1;
            h -= 1;
            if h == 0 {
                break 'akis 3;
            }
        }

        st.ptrs[6] = st.ptrs[5] + 1;
        loop {
            st.filter_hv::<FIVE_TAP>(dst, c, p_row, RowRef::Main(src_row), filter);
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
        st.filter_hv::<FIVE_TAP>(dst, c, p_row, RowRef::Lpf(6), filter);
        p_row += 1;
        st.filter_hv::<FIVE_TAP>(dst, c, p_row, RowRef::Lpf(7), filter);
        p_row += 1;
        1
    };

    for _ in 0..tail {
        st.filter_v::<FIVE_TAP>(dst, c, p_row, fv);
        p_row += 1;
    }
}
