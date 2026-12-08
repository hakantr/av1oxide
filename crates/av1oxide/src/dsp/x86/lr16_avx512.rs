//! AVX512ICL 16-bpc (`10/12` bit) Loop Restoration (Wiener 7/5 dokunuş ve 10-bpc SGRPROJ 5×5 / 3×3 / karma)
//! çekirdekleri (`5` matris kaydı / `7` yuva adayı; P46 Adım 3 / Paket B).
//!
//! ## Kaynak eşlemesi (`dav1d` @ `99f3354`, salt-okunur)
//!
//! | Matris kaydı | Yuva | Bit derinliği | Sembol | Kaynak |
//! |---|---|---|---|---|
//! | `D02748` | `wiener[0]` | `10` + `12` | `dav1d_wiener_filter7_16bpc_avx512icl` | `src/x86/looprestoration16_avx512.asm:62-310`, `src/x86/looprestoration.h:56` |
//! | `D02754` | `wiener[1]` | `10` + `12` | `dav1d_wiener_filter5_16bpc_avx512icl` | `src/x86/looprestoration16_avx512.asm:62-310`, `src/x86/looprestoration.h:61` |
//! | `D02730` | `sgr[0]` | yalnız `10` | `dav1d_sgr_filter_5x5_16bpc_avx512icl` | `src/x86/looprestoration16_avx512.asm:315-920`, `src/x86/looprestoration.h:64` |
//! | `D02736` | `sgr[1]` | yalnız `10` | `dav1d_sgr_filter_3x3_16bpc_avx512icl` | `src/x86/looprestoration16_avx512.asm:315-920`, `src/x86/looprestoration.h:65` |
//! | `D02742` | `sgr[2]` | yalnız `10` | `dav1d_sgr_filter_mix_16bpc_avx512icl` | `src/x86/looprestoration16_avx512.asm:315-920`, `src/x86/looprestoration.h:66` |
//!
//! ## Yalıtım ve güvenlik (P34 / GUV-02 / GUV-04)
//!
//! - Bütün SIMD işlevleri `#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]`
//!   taşır; `vpgather*` / `vpscatter*` yönergesi üretilmez (`0` gather/scatter,
//!   `SLOW_GATHER` engeli yoktur).
//! - O(1) sözleşme: girişlerde [`wiener_sozlesmesi`] / [`sgr_sozlesmesi`] ve
//!   [`Avx512IclToken`] denetlenir; sözleşme dışı girdide [`wiener_skaler_devret`] /
//!   [`sgr_skaler_devret`] ile skaler gövdeye devredilir.
//! - Sınır-güvenli erişim (`0` over-read, `0` over-write): her kaynak satır yalnız
//!   sözleşmenin izin verdiği pikseller okunarak yığın üzerindeki dolgulu
//!   `[i16; 432]` tamponuna hazırlanır; çıktı yalnız `[0, w * 2)` bayt aralığına yazılır.

#![allow(unsafe_code)]
#![allow(clippy::needless_range_loop, clippy::too_many_arguments)]

use crate::cpu::Avx512IclToken;
use crate::dsp::lr::{
    LrBitDepth, LrEdgeFlags, LrFilterFn, LrParams, sgr_skaler_devret, sgr_sozlesmesi,
    wiener_skaler_devret, wiener_sozlesmesi,
};
use crate::dsp::x86::lr_sse2::{LrCtx, RowRef};
use crate::dsp::x86::lr16_avx512_sgr::{
    SgrAra16, fin_mix_n_m, fin3n_m, fin5n_m, h3_satir_m, h5_satir_m, h35_satir_m, prep3, prep5,
    row16, sgr_ara16_ile, vert3_m, vert5_m,
};
use crate::dsp::x86::lr16_avx512_wiener::{Wiener16K, wiener16_hizli_giris};

/// `wiener[0]` (7-tap, 10/12-bpc) AVX512ICL yuva kurucusu (`D02748`).
#[must_use]
pub const fn wiener_filter7_16bpc_avx512icl_fn(_token: Avx512IclToken) -> LrFilterFn {
    wiener_filter7_16bpc_avx512icl
}

/// `wiener[1]` (5-tap, 10/12-bpc) AVX512ICL yuva kurucusu (`D02754`).
#[must_use]
pub const fn wiener_filter5_16bpc_avx512icl_fn(_token: Avx512IclToken) -> LrFilterFn {
    wiener_filter5_16bpc_avx512icl
}

/// `sgr[0]` (5×5, yalnız 10-bpc) AVX512ICL yuva kurucusu (`D02730`).
#[must_use]
pub const fn sgr_filter_5x5_16bpc_avx512icl_fn(_token: Avx512IclToken) -> LrFilterFn {
    sgr_filter_5x5_16bpc_avx512icl
}

/// `sgr[1]` (3×3, yalnız 10-bpc) AVX512ICL yuva kurucusu (`D02736`).
#[must_use]
pub const fn sgr_filter_3x3_16bpc_avx512icl_fn(_token: Avx512IclToken) -> LrFilterFn {
    sgr_filter_3x3_16bpc_avx512icl
}

/// `sgr[2]` (mix, yalnız 10-bpc) AVX512ICL yuva kurucusu (`D02742`).
#[must_use]
pub const fn sgr_filter_mix_16bpc_avx512icl_fn(_token: Avx512IclToken) -> LrFilterFn {
    sgr_filter_mix_16bpc_avx512icl
}

/// `wiener[tap_idx]` (10/12-bpc) AVX512ICL yuva kurucusu (`D02748`, `D02754`).
#[must_use]
pub const fn wiener_16bpc_avx512icl_fn(
    _token: Avx512IclToken,
    tap_idx: usize,
) -> Option<LrFilterFn> {
    match tap_idx {
        0 => Some(wiener_filter7_16bpc_avx512icl),
        1 => Some(wiener_filter5_16bpc_avx512icl),
        _ => None,
    }
}

/// `sgr[sgr_idx]` (yalnız 10-bpc) AVX512ICL yuva kurucusu (`D02730`, `D02736`, `D02742`).
#[must_use]
pub const fn sgr_10bpc_avx512icl_fn(_token: Avx512IclToken, sgr_idx: usize) -> Option<LrFilterFn> {
    match sgr_idx {
        0 => Some(sgr_filter_5x5_16bpc_avx512icl),
        1 => Some(sgr_filter_3x3_16bpc_avx512icl),
        2 => Some(sgr_filter_mix_16bpc_avx512icl),
        _ => None,
    }
}

/// `dav1d_wiener_filter7_16bpc_avx512icl` (`D02748`, 10-bpc ve 12-bpc).
fn wiener_filter7_16bpc_avx512icl(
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
    wiener_dispatch_avx512icl::<0>(
        dst, stride, left, lpf, lpf_stride, lpf_x, w, h, params, edges, bd,
    );
}

/// `dav1d_wiener_filter5_16bpc_avx512icl` (`D02754`, 10-bpc ve 12-bpc).
fn wiener_filter5_16bpc_avx512icl(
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
    wiener_dispatch_avx512icl::<1>(
        dst, stride, left, lpf, lpf_stride, lpf_x, w, h, params, edges, bd,
    );
}

#[inline(always)]
fn wiener_dispatch_avx512icl<const TAP_IDX: usize>(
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
    match bd {
        LrBitDepth::B10 => {
            if !wiener_sozlesmesi::<10>(
                TAP_IDX,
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
                wiener_skaler_devret::<10>(
                    TAP_IDX, dst, stride, left, lpf, lpf_stride, lpf_x, w, h, params, edges, bd,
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
            // SAFETY: (1) ISA: bu işlevin adresi yalnız `Avx512IclToken` ile verilir (`wiener_*_fn`); belirteç AVX512ICL tespitinin kanıtıdır.
            // (2) sınır: `wiener_sozlesmesi::<10>` `dst`, `left` ve `lpf` dilim sınırlarını O(1) doğruladı.
            // (3) hizalama/takma ad: tüm SIMD yükleme/saklamalar yığın üzerindeki sabit boyutlu dizilerde `mem` yardımcılarıyla hizasız yapılır; `dst` tek `&mut` referanstır.
            unsafe {
                wiener16_hizli_giris(dst, &c, h, &Wiener16K::yeni(filter, TAP_IDX == 1, false))
            }
        }
        LrBitDepth::B12 => {
            if !wiener_sozlesmesi::<12>(
                TAP_IDX,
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
                wiener_skaler_devret::<12>(
                    TAP_IDX, dst, stride, left, lpf, lpf_stride, lpf_x, w, h, params, edges, bd,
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
            // SAFETY: (1) ISA: bu işlevin adresi yalnız `Avx512IclToken` ile verilir (`wiener_*_fn`); belirteç AVX512ICL tespitinin kanıtıdır.
            // (2) sınır: `wiener_sozlesmesi::<12>` `dst`, `left` ve `lpf` dilim sınırlarını O(1) doğruladı.
            // (3) hizalama/takma ad: tüm SIMD yükleme/saklamalar yığın üzerindeki sabit boyutlu dizilerde `mem` yardımcılarıyla hizasız yapılır; `dst` tek `&mut` referanstır.
            unsafe {
                wiener16_hizli_giris(dst, &c, h, &Wiener16K::yeni(filter, TAP_IDX == 1, true))
            }
        }
        LrBitDepth::B8 => {
            wiener_skaler_devret::<10>(
                TAP_IDX, dst, stride, left, lpf, lpf_stride, lpf_x, w, h, params, edges, bd,
            );
        }
    }
}

/// `dav1d_sgr_filter_5x5_16bpc_avx512icl` (`D02730`, 10 ve 12 bpc).
fn sgr_filter_5x5_16bpc_avx512icl(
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
    let b12 = bd == LrBitDepth::B12;
    let uygun = if b12 {
        sgr_sozlesmesi::<12>(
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
        )
    } else {
        sgr_sozlesmesi::<10>(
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
        )
    };
    if !uygun {
        if bd == LrBitDepth::B12 {
            sgr_skaler_devret::<12>(
                0, dst, stride, left, lpf, lpf_stride, lpf_x, w, h, params, edges, bd,
            );
        } else {
            sgr_skaler_devret::<10>(
                0, dst, stride, left, lpf, lpf_stride, lpf_x, w, h, params, edges, bd,
            );
        }
        return;
    }
    let LrParams::Sgr { s0, w0, .. } = *params else {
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
    // SAFETY: (1) ISA: bu işlevin adresi yalnız `Avx512IclToken` ile verilir (`sgr_*_fn`); belirteç AVX512ICL tespitinin kanıtıdır.
    // (2) sınır: `sgr_sozlesmesi` `dst`, `left` ve `lpf` dilim sınırlarını O(1) doğruladı.
    // (3) hizalama/takma ad: tüm SIMD yükleme/saklamalar yığın üzerindeki sabit boyutlu dizilerde `mem` yardımcılarıyla hizasız yapılır; `dst` tek `&mut` referanstır.
    unsafe {
        if b12 {
            sgr_5x5_16bpc_avx512icl_giris::<true>(dst, &c, h, s0, w0)
        } else {
            sgr_5x5_16bpc_avx512icl_giris::<false>(dst, &c, h, s0, w0)
        }
    }
}

/// `dav1d_sgr_filter_3x3_16bpc_avx512icl` (`D02736`, 10 ve 12 bpc).
fn sgr_filter_3x3_16bpc_avx512icl(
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
    let b12 = bd == LrBitDepth::B12;
    let uygun = if b12 {
        sgr_sozlesmesi::<12>(
            1,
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
        )
    } else {
        sgr_sozlesmesi::<10>(
            1,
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
        )
    };
    if !uygun {
        if bd == LrBitDepth::B12 {
            sgr_skaler_devret::<12>(
                1, dst, stride, left, lpf, lpf_stride, lpf_x, w, h, params, edges, bd,
            );
        } else {
            sgr_skaler_devret::<10>(
                1, dst, stride, left, lpf, lpf_stride, lpf_x, w, h, params, edges, bd,
            );
        }
        return;
    }
    let LrParams::Sgr { s1, w1, .. } = *params else {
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
    // SAFETY: (1) ISA: bu işlevin adresi yalnız `Avx512IclToken` ile verilir (`sgr_*_fn`); belirteç AVX512ICL tespitinin kanıtıdır.
    // (2) sınır: `sgr_sozlesmesi` `dst`, `left` ve `lpf` dilim sınırlarını O(1) doğruladı.
    // (3) hizalama/takma ad: tüm SIMD yükleme/saklamalar yığın üzerindeki sabit boyutlu dizilerde `mem` yardımcılarıyla hizasız yapılır; `dst` tek `&mut` referanstır.
    unsafe {
        if b12 {
            sgr_3x3_16bpc_avx512icl_giris::<true>(dst, &c, h, s1, w1)
        } else {
            sgr_3x3_16bpc_avx512icl_giris::<false>(dst, &c, h, s1, w1)
        }
    }
}

/// `dav1d_sgr_filter_mix_16bpc_avx512icl` (`D02742`, yalnız 10-bpc).
fn sgr_filter_mix_16bpc_avx512icl(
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
    let b12 = bd == LrBitDepth::B12;
    let uygun = if b12 {
        sgr_sozlesmesi::<12>(
            2,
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
        )
    } else {
        sgr_sozlesmesi::<10>(
            2,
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
        )
    };
    if !uygun {
        if bd == LrBitDepth::B12 {
            sgr_skaler_devret::<12>(
                2, dst, stride, left, lpf, lpf_stride, lpf_x, w, h, params, edges, bd,
            );
        } else {
            sgr_skaler_devret::<10>(
                2, dst, stride, left, lpf, lpf_stride, lpf_x, w, h, params, edges, bd,
            );
        }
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
    // SAFETY: (1) ISA: bu işlevin adresi yalnız `Avx512IclToken` ile verilir (`sgr_*_fn`); belirteç AVX512ICL tespitinin kanıtıdır.
    // (2) sınır: `sgr_sozlesmesi` `dst`, `left` ve `lpf` dilim sınırlarını O(1) doğruladı.
    // (3) hizalama/takma ad: tüm SIMD yükleme/saklamalar yığın üzerindeki sabit boyutlu dizilerde `mem` yardımcılarıyla hizasız yapılır; `dst` tek `&mut` referanstır.
    unsafe {
        if b12 {
            sgr_mix_16bpc_avx512icl_giris::<true>(dst, &c, h, s0, s1, w0, w1)
        } else {
            sgr_mix_16bpc_avx512icl_giris::<false>(dst, &c, h, s0, s1, w0, w1)
        }
    }
}

// ---------------------------------------------------------------------------
// SGR 10-bpc AVX512ICL (dav1d yöntemi; çekirdekler `lr16_avx512_sgr.rs`)
// ---------------------------------------------------------------------------

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
fn sgr_3x3_16bpc_avx512icl_giris<const B12: bool>(
    dst: &mut [u8],
    c: &LrCtx<'_>,
    h: usize,
    s1: u32,
    w1: i32,
) {
    sgr_ara16_ile(|ara| sgr_3x3_16bpc_govde::<B12>(dst, c, h, s1, w1, ara));
}

#[allow(unused_assignments)]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
fn sgr_3x3_16bpc_govde<const B12: bool>(
    dst: &mut [u8],
    c: &LrCtx<'_>,
    h: usize,
    s1: u32,
    w1: i32,
    ara: &mut SgrAra16,
) {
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
    // Çıktı bir satır geciktirilir: `fin3n`in kaymış `a|b` yüklemeleri `vert3`ün az önce
    // sakladığı satıra değil bir öncekine gider (yazma→yükleme iletim hatası yok).
    let mut ob = 0usize;
    let mut bek: Option<usize> = None;

    macro_rules! row_h {
        ($row:expr, $r:expr) => {{
            let rw = row16::<2>(c, dst, $row);
            h3_satir_m!(&mut *sums, $r, &rw, w);
        }};
    }
    // Akışın ilk `a|b` satırı (`ab[-1]`).
    macro_rules! e0 {
        () => {{
            vert3_m!(&*sums, &mut sp, &mut *ab, 0, w, s1, B12);
        }};
    }
    // İkinci satır (`ab[0]`): komşu durumu kurulur.
    macro_rules! e1 {
        () => {{
            vert3_m!(&*sums, &mut sp, &mut *ab, 1, w, s1, B12);
            prep3(nb, &ab, w);
        }};
    }
    // Sonraki her satır (`ab[y+1]`): çıktı satırı `y`.
    macro_rules! ef {
        () => {{
            vert3_m!(&*sums, &mut sp, &mut *ab, ob, w, s1, B12);
            if let Some(t) = bek {
                fin3n_m!(&mut *dst, dr * c.stride, &mut *nb, cur, &*ab, t, w, w1, B12);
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
                fin3n_m!(&mut *dst, dr * c.stride, &mut *nb, cur, &*ab, t, w, w1, B12);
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
fn sgr_5x5_16bpc_avx512icl_giris<const B12: bool>(
    dst: &mut [u8],
    c: &LrCtx<'_>,
    h: usize,
    s0: u32,
    w0: i32,
) {
    sgr_ara16_ile(|ara| sgr_5x5_16bpc_govde::<B12>(dst, c, h, s0, w0, ara));
}

#[allow(unused_assignments)]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
fn sgr_5x5_16bpc_govde<const B12: bool>(
    dst: &mut [u8],
    c: &LrCtx<'_>,
    h: usize,
    s0: u32,
    w0: i32,
    ara: &mut SgrAra16,
) {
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
    // Çıktı bir adım geciktirilir (bkz. `sgr_3x3_16bpc_govde`); `bek` = (`ab` yuvası, satır sayısı).
    let mut ob = 0usize;
    let mut bek: Option<(usize, usize)> = None;

    macro_rules! row_h {
        ($row:expr, $r:expr) => {{
            let rw = row16::<3>(c, dst, $row);
            h5_satir_m!(&mut *sums, $r, &rw, w);
        }};
    }

    // Akışın ilk `a|b` satırı: `565` durumu kurulur.
    macro_rules! e0 {
        () => {{
            vert5_m!(&*sums, &mut sp, &mut *ab, 0, w, s0, B12);
            prep5(nb, &ab, w);
        }};
    }
    // Sonraki satır: çıktı satırları (`h` = 2 ya da 1).
    macro_rules! ef {
        ($h:expr) => {{
            vert5_m!(&*sums, &mut sp, &mut *ab, ob, w, s0, B12);
            if let Some((t, n)) = bek {
                fin5n_m!(
                    &mut *dst,
                    dr * c.stride,
                    c.stride,
                    &mut *nb,
                    &*ab,
                    t,
                    w,
                    n,
                    w0,
                    B12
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
                fin5n_m!(
                    &mut *dst,
                    dr * c.stride,
                    c.stride,
                    &mut *nb,
                    &*ab,
                    t,
                    w,
                    n,
                    w0,
                    B12
                );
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
fn sgr_mix_16bpc_avx512icl_giris<const B12: bool>(
    dst: &mut [u8],
    c: &LrCtx<'_>,
    h: usize,
    s0: u32,
    s1: u32,
    w0: i32,
    w1: i32,
) {
    sgr_ara16_ile(|ara| sgr_mix_16bpc_govde::<B12>(dst, c, h, s0, s1, w0, w1, ara));
}

#[allow(unused_assignments)]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
fn sgr_mix_16bpc_govde<const B12: bool>(
    dst: &mut [u8],
    c: &LrCtx<'_>,
    h: usize,
    s0: u32,
    s1: u32,
    w0: i32,
    w1: i32,
    ara: &mut SgrAra16,
) {
    enum Kuyruk {
        Output2,
        Vert2,
        Odd,
        Vert1,
    }
    let w = c.w;
    let SgrAra16 {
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
            let rw = row16::<3>(c, dst, $row);
            h35_satir_m!(&mut *sums3, $r3, &mut *sums5, $r5, &rw, w);
        }};
    }

    // 3×3 akışının ilk iki `a|b` satırı komşu durumunu kurar; sonrakiler çıktı
    // grubunun ilk yeni satırıdır (yuva 0).
    macro_rules! p1 {
        () => {{
            let sl = usize::from(n3 == 1);
            vert3_m!(&*sums3, &mut sp3, &mut *ab3, sl, w, s1, B12);
            if n3 == 1 {
                prep3(nb3, &ab3, w);
            }
            n3 += 1;
        }};
    }
    // 5×5 akışının ilk satırı: `565` durumu.
    macro_rules! e5 {
        () => {{
            vert5_m!(&*sums5, &mut sp5, &mut *ab5, 0, w, s0, B12);
            prep5(nb5, &ab5, w);
        }};
    }
    // İki çıktı satırı: yeni 5×5 satırı + ikinci yeni 3×3 satırı (yuva 1).
    macro_rules! g2 {
        () => {{
            vert5_m!(&*sums5, &mut sp5, &mut *ab5, 0, w, s0, B12);
            vert3_m!(&*sums3, &mut sp3, &mut *ab3, 1, w, s1, B12);
            fin_mix_n_m!(
                &mut *dst,
                dr * c.stride,
                c.stride,
                &mut *nb5,
                &*ab5,
                &mut *nb3,
                cur,
                &*ab3,
                w,
                2,
                w0,
                w1,
                B12,
            );
            dr += 2;
        }};
    }
    // Tek çıktı satırı: yeni 5×5 ve 3×3 satırları (yuva 0).
    macro_rules! g1 {
        () => {{
            vert5_m!(&*sums5, &mut sp5, &mut *ab5, 0, w, s0, B12);
            vert3_m!(&*sums3, &mut sp3, &mut *ab3, 0, w, s1, B12);
            fin_mix_n_m!(
                &mut *dst,
                dr * c.stride,
                c.stride,
                &mut *nb5,
                &*ab5,
                &mut *nb3,
                cur,
                &*ab3,
                w,
                1,
                w0,
                w1,
                B12,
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
