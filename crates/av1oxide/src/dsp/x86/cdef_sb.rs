//! x86 CDEF süper blok döngüsü dağıtımı (`decode::cdef`): belirtece göre AVX512ICL paketli
//! döngüleri (`cdef_avx512::sb420` / `sb422` / `sb444` / `sb16`), AVX2 tam kenarlı 8 bpc
//! döngüsü ya da SSSE3 karşılığı (`cdef::sb`, `cdef_sse::sb`). Sözleşme `arm::cdef_sb` ile aynıdır: pencereleri yetmeyen ya da kenar
//! bayrağı eksik ilk blokta hiçbir şey yazmadan o bloğun `bx`'i döner, çağıran o bloğu genel
//! yolla işler.
//!
//! 10/12 bpc süper blok döngüsü (`sb16`) üç düzeyde de vardır, yalnız 4:2:0 ve tek renk içindir.

#![forbid(unsafe_code)]

use super::cdef::SbPar;
pub(crate) use super::cdef_avx512::{Sb16Par, Sb420Durum, Sb420Par, Sb420Say};
use crate::dsp::CdefSbToken;
use crate::dsp::cdef::CdefFilterParams;

/// 8 bpc 4:2:0 süper blok döngüsü.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn sb420(
    t: CdefSbToken,
    data: &mut [&mut [u8]; 3],
    tops: &[&[u8]; 3],
    lr: &mut [[[u8; 32]; 3]; 2],
    durum: &mut Sb420Durum,
    p: &Sb420Par,
    say: &mut Sb420Say,
    noskip: u8,
    yonler: &[(u8, u32); 8],
    bx: usize,
    bx_end: usize,
    bx0: usize,
) -> usize {
    match t {
        CdefSbToken::Icl(i) => super::cdef_avx512::sb420(
            i, data, tops, lr, durum, p, say, noskip, yonler, bx, bx_end, bx0,
        ),
        CdefSbToken::Avx2(a) => super::cdef::sb(
            a,
            data,
            tops,
            lr,
            durum,
            SbPar::B8Y420(p),
            say,
            noskip,
            yonler,
            bx,
            bx_end,
            bx0,
        ),
        CdefSbToken::Ssse3(s) => super::cdef_sse::sb(
            s,
            data,
            tops,
            lr,
            durum,
            SbPar::B8Y420(p),
            say,
            noskip,
            yonler,
            bx,
            bx_end,
            bx0,
        ),
    }
}

/// 8 bpc 4:2:2 süper blok döngüsü.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn sb422(
    t: CdefSbToken,
    data: &mut [&mut [u8]; 3],
    tops: &[&[u8]; 3],
    lr: &mut [[[u8; 32]; 3]; 2],
    durum: &mut Sb420Durum,
    p: &Sb420Par,
    say: &mut Sb420Say,
    noskip: u8,
    yonler: &[(u8, u32); 8],
    bx: usize,
    bx_end: usize,
    bx0: usize,
) -> usize {
    match t {
        CdefSbToken::Icl(i) => super::cdef_avx512::sb422(
            i, data, tops, lr, durum, p, say, noskip, yonler, bx, bx_end, bx0,
        ),
        CdefSbToken::Avx2(a) => super::cdef::sb(
            a,
            data,
            tops,
            lr,
            durum,
            SbPar::B8Y422(p),
            say,
            noskip,
            yonler,
            bx,
            bx_end,
            bx0,
        ),
        CdefSbToken::Ssse3(s) => super::cdef_sse::sb(
            s,
            data,
            tops,
            lr,
            durum,
            SbPar::B8Y422(p),
            say,
            noskip,
            yonler,
            bx,
            bx_end,
            bx0,
        ),
    }
}

/// 8 bpc 4:4:4 süper blok döngüsü.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn sb444(
    t: CdefSbToken,
    data: &mut [&mut [u8]; 3],
    tops: &[&[u8]; 3],
    lr: &mut [[[u8; 32]; 3]; 2],
    durum: &mut Sb420Durum,
    p: &Sb420Par,
    say: &mut Sb420Say,
    noskip: u8,
    yonler: &[(u8, u32); 8],
    bx: usize,
    bx_end: usize,
    bx0: usize,
) -> usize {
    match t {
        CdefSbToken::Icl(i) => super::cdef_avx512::sb444(
            i, data, tops, lr, durum, p, say, noskip, yonler, bx, bx_end, bx0,
        ),
        CdefSbToken::Avx2(a) => super::cdef::sb(
            a,
            data,
            tops,
            lr,
            durum,
            SbPar::B8Y444(p),
            say,
            noskip,
            yonler,
            bx,
            bx_end,
            bx0,
        ),
        CdefSbToken::Ssse3(s) => super::cdef_sse::sb(
            s,
            data,
            tops,
            lr,
            durum,
            SbPar::B8Y444(p),
            say,
            noskip,
            yonler,
            bx,
            bx_end,
            bx0,
        ),
    }
}

/// 10 / 12 bpc 4:2:0 ya da tek renk süper blok döngüsü.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn sb16(
    t: CdefSbToken,
    data: &mut [&mut [u8]; 3],
    tops: &[&[u8]; 3],
    lr: &mut [[[u8; 32]; 3]; 2],
    durum: &mut Sb420Durum,
    p: &Sb16Par,
    say: &mut Sb420Say,
    noskip: u8,
    yonler: &[(u8, u32); 8],
    bx: usize,
    bx_end: usize,
    bx0: usize,
) -> usize {
    match t {
        CdefSbToken::Icl(i) => super::cdef_avx512::sb16(
            i, data, tops, lr, durum, p, say, noskip, yonler, bx, bx_end, bx0,
        ),
        CdefSbToken::Avx2(a) => super::cdef::sb(
            a,
            data,
            tops,
            lr,
            durum,
            SbPar::B16(p),
            say,
            noskip,
            yonler,
            bx,
            bx_end,
            bx0,
        ),
        CdefSbToken::Ssse3(s) => super::cdef_sse::sb(
            s,
            data,
            tops,
            lr,
            durum,
            SbPar::B16(p),
            say,
            noskip,
            yonler,
            bx,
            bx_end,
            bx0,
        ),
    }
}

/// Genel yolun 8 bpc doğrudan çağrısı: AVX512ICL'de paketli çekirdek, AVX2 ve SSSE3'te
/// belirteçli sözleşmeli giriş (işlev işaretçisi yok).
#[inline(always)]
pub(crate) fn suz_dogrudan(
    t: CdefSbToken,
    dst: &mut [u8],
    stride: usize,
    left: &[u8],
    top: &[u8],
    bottom: &[u8],
    params: CdefFilterParams,
) {
    match t {
        CdefSbToken::Icl(i) => {
            super::cdef_avx512::suz_dogrudan(i, dst, stride, left, top, bottom, params);
        }
        CdefSbToken::Avx2(a) => super::cdef::filter(a, dst, stride, left, top, bottom, params),
        CdefSbToken::Ssse3(s) => {
            super::cdef_sse::filter(s, dst, stride, left, top, bottom, params);
        }
    }
}
