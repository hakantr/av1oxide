//! x86 CDEF süper blok döngüsü dağıtımı (`decode::cdef`): belirtece göre AVX512ICL paketli
//! döngüleri (`cdef_avx512::sb420` / `sb422` / `sb444` / `sb16`), AVX2 tam kenarlı 8 bpc
//! döngüsü (`cdef::sb8`) ya da SSSE3 karşılığı (`cdef_sse::sb8`). Sözleşme `arm::cdef_sb` ile aynıdır: pencereleri yetmeyen ya da kenar
//! bayrağı eksik ilk blokta hiçbir şey yazmadan o bloğun `bx`'i döner, çağıran o bloğu genel
//! yolla işler.
//!
//! AVX2 ve SSSE3'ün 10/12 bpc süper blok döngüsü yoktur (`sb16` bu belirteçlerle hemen döner);
//! bu belirteçler yalnız 8 bpc tablosuna kurulur.

#![forbid(unsafe_code)]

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
        CdefSbToken::Avx2(a) => super::cdef::sb8::<1, 1>(
            a, data, tops, lr, durum, p, say, noskip, yonler, bx, bx_end, bx0,
        ),
        CdefSbToken::Ssse3(s) => super::cdef_sse::sb8::<1, 1>(
            s, data, tops, lr, durum, p, say, noskip, yonler, bx, bx_end, bx0,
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
        CdefSbToken::Avx2(a) => super::cdef::sb8::<1, 0>(
            a, data, tops, lr, durum, p, say, noskip, yonler, bx, bx_end, bx0,
        ),
        CdefSbToken::Ssse3(s) => super::cdef_sse::sb8::<1, 0>(
            s, data, tops, lr, durum, p, say, noskip, yonler, bx, bx_end, bx0,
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
        CdefSbToken::Avx2(a) => super::cdef::sb8::<0, 0>(
            a, data, tops, lr, durum, p, say, noskip, yonler, bx, bx_end, bx0,
        ),
        CdefSbToken::Ssse3(s) => super::cdef_sse::sb8::<0, 0>(
            s, data, tops, lr, durum, p, say, noskip, yonler, bx, bx_end, bx0,
        ),
    }
}

/// 10 / 12 bpc 4:2:0 ya da tek renk süper blok döngüsü (yalnız AVX512ICL; AVX2 ve SSSE3
/// belirteçleriyle hiçbir şey yapmadan `bx` döner).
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
        CdefSbToken::Avx2(_) | CdefSbToken::Ssse3(_) => bx,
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
