//! `aarch64` NEON CDEF süper blok döngüsü (dav1d `cdef_brow` blok döngüsü; `x86::cdef_avx512`
//! `sb420` / `sb422` / `sb444` / `sb16` sözleşmesinin ARM eşi).
//!
//! Çözücü (`decode::cdef`) bir süper bloğun 8×8 bloklarını buraya verir: her süzülen blokta
//! luma ve iki kroma doğrudan tam kenarlı çekirdeğe gider (8 bpc u8 yolu `cdef::tam8_dagit`,
//! 10 / 12 bpc `cdef16::cdef_filter_16bpc_neon`); düzlem
//! kurulumu (`filter_plane`), parametre paketi, işlev işaretçisi ve giriş sözleşmesi katmanı
//! yoktur. Sol / sağ iki sütun yedekleri (dav1d `lr_bak`) sabit boylu kopyalarla tutulur.
//!
//! Dört kenarı mevcut olmayan (kare kenarındaki) ya da pencereleri yetmeyen ilk blokta **hiçbir
//! şey yazmadan** o bloğun `bx`'i döner; çağıran o bloğu genel yolla işler ve döngüyü sonrasından
//! sürdürür. `bx_end`'e ulaşılırsa `bx_end` döner.

#![forbid(unsafe_code)]

use alloc::vec::Vec;

use crate::cpu::NeonToken;
use crate::dsp::arm::cdef::tam8_dagit;
use crate::dsp::arm::cdef16::cdef_filter_16bpc_neon;
use crate::dsp::arm::mem;
use crate::dsp::cdef::{
    CdefBitDepth, CdefBlockSize, CdefEdgeFlags, CdefFilterParams, adjust_strength,
};

/// SB başına sabit girdiler (`x86::cdef_avx512::Sb420Par` ile aynı alanlar).
#[derive(Clone, Copy)]
pub(crate) struct Sb420Par {
    /// Luma ve kroma satır adımı (bayt).
    pub ys: usize,
    pub uvs: usize,
    /// Bandın ilk satırının düzlem içindeki bayt ofseti (`plane_y * stride`).
    pub y_row: usize,
    pub uv_row: usize,
    /// Kare genişliği (4 piksellik birim) ve bandın üst ve alt komşusu var mı.
    pub bw: usize,
    pub have_top: bool,
    pub have_bottom: bool,
    /// Luma birincil/ikincil, kroma birincil/ikincil güç; sönümleme (luma).
    pub y_pri: u8,
    pub y_sec: u8,
    pub uv_pri: u8,
    pub uv_sec: u8,
    pub damping: u8,
    /// Kroma gücü sıfırdan farklı mı (`uv_lvl != 0`).
    pub chroma: bool,
    /// Yön/varyans geçerli mi (`y_pri != 0 || uv_pri != 0`).
    pub dir_var: bool,
}

/// Bloklar arası durum: yedek çift tamponunun seçici biti ve "önceki blok sağ yedeğini yazdı"
/// bayrakları (luma, kroma).
pub(crate) struct Sb420Durum {
    pub bit: usize,
    pub prev_saved: [bool; 2],
}

/// Döngünün sayaçları (`ToolCounts` alanlarına eklenir).
#[derive(Default)]
pub(crate) struct Sb420Say {
    pub luma: u64,
    pub chroma: u64,
    pub adj_zero: u64,
    pub skipped8: u64,
    pub filtered8: u64,
    pub dir_hist: [u64; 8],
    /// 4:2:2 kromada birincil güç sıfırdan farklı bloklar (`cdef_uv422_pri`).
    pub uv422_pri: u64,
}

/// 4:2:2 kroma yönü (`decode::cdef::UV_DIRS[1]`, `cdef_apply_tmpl.c:120-121`).
const UV_DIR422: [u8; 8] = [7, 0, 2, 4, 5, 6, 6, 6];

/// 8 bpc 4:2:0 süper blok döngüsü.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn sb420(
    t: NeonToken,
    data: &mut [Vec<u8>; 3],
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
    let _ = t;
    mem::cdef_sb_entry::<1, 1, 8, 1, 2>(
        data, tops, lr, durum, p, say, noskip, yonler, bx, bx_end, bx0,
    )
}

/// 8 bpc 4:2:2 süper blok döngüsü.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn sb422(
    t: NeonToken,
    data: &mut [Vec<u8>; 3],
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
    let _ = t;
    mem::cdef_sb_entry::<1, 0, 8, 1, 2>(
        data, tops, lr, durum, p, say, noskip, yonler, bx, bx_end, bx0,
    )
}

/// 8 bpc 4:4:4 süper blok döngüsü.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn sb444(
    t: NeonToken,
    data: &mut [Vec<u8>; 3],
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
    let _ = t;
    mem::cdef_sb_entry::<0, 0, 8, 1, 2>(
        data, tops, lr, durum, p, say, noskip, yonler, bx, bx_end, bx0,
    )
}

/// SB başına sabit girdiler (`x86::cdef_avx512::Sb16Par` ile aynı alanlar; 10/12 bit 4:2:0
/// ya da tek renk).
#[derive(Clone, Copy)]
pub(crate) struct Sb16Par {
    pub bit_depth: CdefBitDepth,
    /// Luma ve kroma satır adımı (bayt).
    pub ys: usize,
    pub uvs: usize,
    /// Bandın ilk satırının düzlem içindeki bayt ofseti (`plane_y * stride`).
    pub y_row: usize,
    pub uv_row: usize,
    /// Kare genişliği (4 piksellik birim) ve bandın üst ve alt komşusu var mı.
    pub bw: usize,
    pub have_top: bool,
    pub have_bottom: bool,
    /// Bit derinliğine ölçeklenmiş luma/kroma birincil ve ikincil güçleri
    /// (`<< bitdepth_min_8`); sönümleme (luma, kroma `damping - 1`).
    pub y_pri: u8,
    pub y_sec: u8,
    pub uv_pri: u8,
    pub uv_sec: u8,
    pub damping: u8,
    /// Kroma süzülecek mi (4:2:0 ve `uv_lvl != 0`).
    pub chroma: bool,
    /// Yön/varyans geçerli mi (`y_pri != 0 || uv_pri != 0`).
    pub dir_var: bool,
}

/// 10 / 12 bpc 4:2:0 ya da tek renk süper blok döngüsü (tek renkte `chroma` yanlıştır).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn sb16(
    t: NeonToken,
    data: &mut [Vec<u8>; 3],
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
    let _ = t;
    let q = Sb420Par {
        ys: p.ys,
        uvs: p.uvs,
        y_row: p.y_row,
        uv_row: p.uv_row,
        bw: p.bw,
        have_top: p.have_top,
        have_bottom: p.have_bottom,
        y_pri: p.y_pri,
        y_sec: p.y_sec,
        uv_pri: p.uv_pri,
        uv_sec: p.uv_sec,
        damping: p.damping,
        chroma: p.chroma,
        dir_var: p.dir_var,
    };
    match p.bit_depth {
        CdefBitDepth::B10 => mem::cdef_sb_entry::<1, 1, 10, 2, 4>(
            data, tops, lr, durum, &q, say, noskip, yonler, bx, bx_end, bx0,
        ),
        CdefBitDepth::B12 => mem::cdef_sb_entry::<1, 1, 12, 2, 4>(
            data, tops, lr, durum, &q, say, noskip, yonler, bx, bx_end, bx0,
        ),
        CdefBitDepth::B8 => bx,
    }
}

/// İki piksellik sütun yedeği (`H` satır, `B = 2 · bpp` bayt): `src[o + r·stride ..][..B]` →
/// `dst[B·r ..][..B]`.
#[inline(always)]
fn yedek2<const H: usize, const B: usize>(dst: &mut [u8; 32], src: &[u8], o: usize, stride: usize) {
    for r in 0..H {
        *mem::chunk_mut::<u8, B>(dst, B * r) = *mem::chunk::<u8, B>(src, o + r * stride);
    }
}

/// Bir düzlem bloğunun pencereleri yetiyor mu (`filter_8bpc_dispatch_neon` sözleşmesi;
/// `off` = blok sol üst pikseli, `alt` = bloğun altındaki ilk satırın ofseti).
#[inline(always)]
fn pencere_tamam<const W: usize, const BPP: usize>(
    duzlem: usize,
    top: usize,
    stride: usize,
    x: usize,
    alt: usize,
) -> bool {
    // Bayt cinsinden (`x` blok sol sütununun bayt ofseti). Blok sağ yedeği ve süzgeç
    // `x + (W + 2)·bpp` baytına kadar okur: bir satırda kalmalı (alt satırlar `alt`'tan
    // bölünür). Alt iki satır `x − 2·bpp .. x + (W + 2)·bpp`, üst iki satır (önekli tampon,
    // dizin `x`'ten) `(W + 4)·bpp` bayt.
    x >= 2 * BPP
        && x + (W + 2) * BPP <= stride
        && alt
            .checked_add(stride + x + (W + 2) * BPP)
            .is_some_and(|v| v <= duzlem)
        && x + stride + (W + 4) * BPP <= top
}

/// Tam kenarlı tek düzlem bloğu: 8 bpc u8 yolu ya da 10 / 12 bpc i16 yolu.
#[inline]
#[target_feature(enable = "neon")]
fn suz<const BPC: u32, const W: usize, const H: usize>(
    dst: &mut [u8],
    stride: usize,
    left: &[u8],
    top: &[u8],
    bottom: &[u8],
    params: CdefFilterParams,
) {
    if BPC == 8 {
        tam8_dagit::<W, H>(dst, stride, left, top, bottom, params);
    } else {
        cdef_filter_16bpc_neon::<BPC, W, H>(dst, stride, left, top, bottom, params);
    }
}

/// Süper blok döngüsü gövdesi (`SSH`, `SSV` kroma alt örnekleme; `BPC` 8 / 10 / 12, `BPP` bayt /
/// piksel, `B2 = 2 · BPP`).
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
#[inline(never)]
#[target_feature(enable = "neon")]
pub(super) fn sb_govde<
    const SSH: usize,
    const SSV: usize,
    const BPC: u32,
    const BPP: usize,
    const B2: usize,
>(
    data: &mut [Vec<u8>; 3],
    tops: &[&[u8]; 3],
    lr: &mut [[[u8; 32]; 3]; 2],
    durum: &mut Sb420Durum,
    p: &Sb420Par,
    say: &mut Sb420Say,
    noskip: u8,
    yonler: &[(u8, u32); 8],
    mut bx: usize,
    bx_end: usize,
    bx0: usize,
) -> usize {
    let (ys, uvs) = (p.ys, p.uvs);
    debug_assert!(BPP == 1 + usize::from(BPC > 8) && B2 == 2 * BPP);
    let bd = match BPC {
        8 => CdefBitDepth::B8,
        10 => CdefBitDepth::B10,
        _ => CdefBitDepth::B12,
    };
    let chroma = p.chroma;
    let mut bit = durum.bit & 1;
    let mut prev = durum.prev_saved;
    let [dy, du, dv] = data;
    let (uh, uw) = (8 >> SSV, 8 >> SSH);
    let uv_size = match (SSH, SSV) {
        (1, 1) => CdefBlockSize::W4H4,
        (1, _) => CdefBlockSize::W4H8,
        _ => CdefBlockSize::W8H8,
    };
    let ust_alt = p.have_top && p.have_bottom;
    let y_alt = p.y_row + 8 * ys;
    let uv_alt = p.uv_row + uh * uvs;
    while bx < bx_end {
        let i = ((bx - bx0) >> 1) & 7;
        if (noskip >> i) & 1 == 0 {
            say.skipped8 += 1;
            prev = [false; 2];
            bx += 2;
            continue;
        }
        let (dir, var) = yonler[i];
        let (luma, ypri) = if p.y_pri != 0 {
            let adj = adjust_strength(i32::from(p.y_pri), var) as u8;
            (adj != 0 || p.y_sec != 0, adj)
        } else {
            (p.y_sec != 0, 0)
        };
        if !luma && !chroma {
            if p.dir_var {
                say.dir_hist[usize::from(dir & 7)] += 1;
            }
            if p.y_pri != 0 {
                say.adj_zero += 1;
            }
            prev = [false; 2];
            bit ^= 1;
            bx += 2;
            continue;
        }
        // Kenar blokları (`edges != ALL`) ve pencereleri yetmeyen bloklar genel yola.
        // Bayt ofsetleri (`bpp = 1 + (BPC > 8)`).
        let (x, xuv) = (bx * 4 * BPP, ((bx * 4) >> SSH) * BPP);
        let tam = ust_alt && bx > 0 && bx + 2 < p.bw;
        let y_ok = !luma || pencere_tamam::<8, BPP>(dy.len(), tops[0].len(), ys, x, y_alt);
        let uv_ok = !chroma
            || if SSH == 1 {
                pencere_tamam::<4, BPP>(du.len(), tops[1].len(), uvs, xuv, uv_alt)
                    && pencere_tamam::<4, BPP>(dv.len(), tops[2].len(), uvs, xuv, uv_alt)
            } else {
                pencere_tamam::<8, BPP>(du.len(), tops[1].len(), uvs, xuv, uv_alt)
                    && pencere_tamam::<8, BPP>(dv.len(), tops[2].len(), uvs, xuv, uv_alt)
            };
        if !(tam && y_ok && uv_ok) {
            break;
        }
        let (lb, rb) = if bit == 0 {
            let (a, b) = lr.split_at_mut(1);
            (&mut a[0], &mut b[0])
        } else {
            let (a, b) = lr.split_at_mut(1);
            (&mut b[0], &mut a[0])
        };
        if luma {
            let ydir = if p.y_pri != 0 { dir & 7 } else { 0 };
            let off = p.y_row + x;
            if !prev[0] {
                yedek2::<8, B2>(&mut lb[0], dy, off - B2, ys);
            }
            yedek2::<8, B2>(&mut rb[0], dy, off + 6 * BPP, ys);
            let (ust, alt) = dy.split_at_mut(y_alt);
            let params = CdefFilterParams {
                bit_depth: bd,
                size: CdefBlockSize::W8H8,
                pri_strength: ypri,
                sec_strength: p.y_sec,
                dir: ydir,
                damping: p.damping,
                edges: CdefEdgeFlags::ALL,
            };
            suz::<BPC, 8, 8>(
                &mut ust[off..],
                ys,
                &lb[0],
                &tops[0][x..],
                &alt[x - B2..],
                params,
            );
        }
        if chroma {
            let udir = match (p.uv_pri != 0, SSH == 1 && SSV == 0) {
                (false, _) => 0,
                (true, false) => dir & 7,
                (true, true) => UV_DIR422[usize::from(dir & 7)],
            };
            let params = CdefFilterParams {
                bit_depth: bd,
                size: uv_size,
                pri_strength: p.uv_pri,
                sec_strength: p.uv_sec,
                dir: udir,
                damping: p.damping - 1,
                edges: CdefEdgeFlags::ALL,
            };
            let off = p.uv_row + xuv;
            for (k, d) in [&mut *du, &mut *dv].into_iter().enumerate() {
                let pl = k + 1;
                if uh == 4 {
                    if !prev[1] {
                        yedek2::<4, B2>(&mut lb[pl], d, off - B2, uvs);
                    }
                    yedek2::<4, B2>(&mut rb[pl], d, off + (uw - 2) * BPP, uvs);
                } else {
                    if !prev[1] {
                        yedek2::<8, B2>(&mut lb[pl], d, off - B2, uvs);
                    }
                    yedek2::<8, B2>(&mut rb[pl], d, off + (uw - 2) * BPP, uvs);
                }
                let (ust, alt) = d.split_at_mut(uv_alt);
                let (dst, top, bot) = (&mut ust[off..], &tops[pl][xuv..], &alt[xuv - B2..]);
                match (SSH, SSV) {
                    (1, 1) => suz::<BPC, 4, 4>(dst, uvs, &lb[pl], top, bot, params),
                    (1, _) => suz::<BPC, 4, 8>(dst, uvs, &lb[pl], top, bot, params),
                    _ => suz::<BPC, 8, 8>(dst, uvs, &lb[pl], top, bot, params),
                }
            }
        }
        if p.dir_var {
            say.dir_hist[usize::from(dir & 7)] += 1;
        }
        if luma {
            say.luma += 1;
        } else if p.y_pri != 0 {
            say.adj_zero += 1;
        }
        if chroma {
            say.chroma += 2;
            if SSH == 1 && SSV == 0 && p.uv_pri != 0 {
                say.uv422_pri += 1;
            }
        }
        say.filtered8 += 1;
        prev = [luma, chroma];
        bit ^= 1;
        bx += 2;
    }
    durum.bit = bit;
    durum.prev_saved = prev;
    bx
}
