//! `aarch64` NEON CDEF süper blok döngüsü (dav1d `cdef_brow` blok döngüsü; `x86::cdef_avx512`
//! `sb420` / `sb422` / `sb444` / `sb16` sözleşmesinin ARM eşi).
//!
//! Çözücü (`decode::cdef`) bir süper bloğun 8×8 bloklarını buraya verir: her süzülen blokta
//! luma ve iki kroma doğrudan tam kenarlı çekirdeğe gider (8 bpc u8 yolu `cdef::tam8_guc`,
//! 10 / 12 bpc `cdef16::cdef_filter_16bpc_neon`); düzlem
//! kurulumu (`filter_plane`), parametre paketi, işlev işaretçisi ve giriş sözleşmesi katmanı
//! yoktur. Sol / sağ iki sütun yedekleri (dav1d `lr_bak`) sabit boylu kopyalarla tutulur.
//!
//! Dört kenarı mevcut olmayan (kare kenarındaki) ya da pencereleri yetmeyen ilk blokta **hiçbir
//! şey yazmadan** o bloğun `bx`'i döner; çağıran o bloğu genel yolla işler ve döngüyü sonrasından
//! sürdürür. `bx_end`'e ulaşılırsa `bx_end` döner.

#![forbid(unsafe_code)]

use crate::cpu::NeonToken;
use crate::dsp::arm::cdef::{T8Guc, tam8_guc};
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

/// Süper blok döngüsü gövdesi (`SSH`, `SSV` kroma alt örnekleme; `BPC` 8 / 10 / 12, `BPP` bayt /
/// piksel, `B2 = 2 · BPP`).
#[allow(clippy::too_many_arguments)]
#[inline]
#[target_feature(enable = "neon")]
pub(super) fn sb_govde<
    const SSH: usize,
    const SSV: usize,
    const BPC: u32,
    const BPP: usize,
    const B2: usize,
>(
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
    if BPC == 8 {
        sb_govde8::<SSH, SSV>(
            data, tops, lr, durum, p, say, noskip, yonler, bx, bx_end, bx0,
        )
    } else {
        sb_govde16::<SSH, SSV, BPC, BPP, B2>(
            data, tops, lr, durum, p, say, noskip, yonler, bx, bx_end, bx0,
        )
    }
}

/// 8 bpc süper blok döngüsü (`SSH`, `SSV` kroma alt örnekleme): blok boyunca sabit olan güç
/// paketleri ve düzlem bölmeleri döngüden önce bir kez kurulur.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
#[inline(never)]
#[target_feature(enable = "neon")]
fn sb_govde8<const SSH: usize, const SSV: usize>(
    data: &mut [&mut [u8]; 3],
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
    const BPP: usize = 1;
    const B2: usize = 2;
    let (ys, uvs) = (p.ys, p.uvs);
    let chroma = p.chroma;
    let mut bit = durum.bit & 1;
    let mut prev = durum.prev_saved;
    let [dy, du, dv] = data;
    let (uh, uw) = (8 >> SSV, 8 >> SSH);
    let ust_alt = p.have_top && p.have_bottom;
    let y_alt = p.y_row + 8 * ys;
    let uv_alt = p.uv_row + uh * uvs;
    // Düzlem ve üst tampon boyları döngü boyunca sabit.
    let boy = [dy.len(), du.len(), dv.len()];
    let ust_boy = [tops[0].len(), tops[1].len(), tops[2].len()];
    let y_pencere = |x: usize| pencere_tamam::<8, BPP>(boy[0], ust_boy[0], ys, x, y_alt);
    let uv_pencere = |xuv: usize| {
        if SSH == 1 {
            pencere_tamam::<4, BPP>(boy[1], ust_boy[1], uvs, xuv, uv_alt)
                && pencere_tamam::<4, BPP>(boy[2], ust_boy[2], uvs, xuv, uv_alt)
        } else {
            pencere_tamam::<8, BPP>(boy[1], ust_boy[1], uvs, xuv, uv_alt)
                && pencere_tamam::<8, BPP>(boy[2], ust_boy[2], uvs, xuv, uv_alt)
        }
    };
    // SB düzeyi pencere denetimi: blok koşulları `bx`'te tekdüzedir (alt sınır `x ≥ 2·bpp`
    // ilk blokta, üst sınırlar son blokta en sıkı), ilk ve son blok yeterse aradakiler de
    // yeter; o zaman blok başına denetim atlanır. Yetmezse blok başına denetim sürer.
    let pencere = |b: usize| y_pencere(b * 4 * BPP) && uv_pencere(((b * 4) >> SSH) * BPP);
    let hepsi = bx < bx_end && {
        let son = bx + ((bx_end - bx - 1) & !1);
        ust_alt && bx > 0 && son + 2 < p.bw && pencere(bx) && pencere(son)
    };
    // SB boyunca sabit olanlar bir kez: güç paketleri (blok başına yalnız yön ve luma
    // birincil gücü değişir) ve düzlemlerin blok satırları / alt satırlar bölmesi. Bölme
    // noktası kırpılır: kısa düzlemde panik yok, o blok zaten pencere denetiminde durur.
    let y_guc = T8Guc::yeni(0, p.y_sec, p.damping);
    let uv_guc = T8Guc::yeni(p.uv_pri, p.uv_sec, p.damping.saturating_sub(1));
    let (y_ust, y_altlar) = dy.split_at_mut(y_alt.min(boy[0]));
    let mut kroma = [
        du.split_at_mut(uv_alt.min(boy[1])),
        dv.split_at_mut(uv_alt.min(boy[2])),
    ];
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
        let (x, xuv) = (bx * 4 * BPP, ((bx * 4) >> SSH) * BPP);
        if !hepsi {
            let tam = ust_alt && bx > 0 && bx + 2 < p.bw;
            let y_ok = !luma || y_pencere(x);
            let uv_ok = !chroma || uv_pencere(xuv);
            if !(tam && y_ok && uv_ok) {
                break;
            }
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
                yedek2::<8, B2>(&mut lb[0], y_ust, off - B2, ys);
            }
            yedek2::<8, B2>(&mut rb[0], y_ust, off + 6 * BPP, ys);
            tam8_guc::<8, 8>(
                &mut y_ust[off..],
                ys,
                &lb[0],
                &tops[0][x..],
                &y_altlar[x - B2..],
                y_guc.pri_ile(ypri).yonlu(ydir),
            );
        }
        if chroma {
            let udir = match (p.uv_pri != 0, SSH == 1 && SSV == 0) {
                (false, _) => 0,
                (true, false) => dir & 7,
                (true, true) => UV_DIR422[usize::from(dir & 7)],
            };
            let g = uv_guc.yonlu(udir);
            let off = p.uv_row + xuv;
            for (k, (d, alt)) in kroma.iter_mut().enumerate() {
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
                let (dst, top, bot) = (&mut d[off..], &tops[pl][xuv..], &alt[xuv - B2..]);
                match (SSH, SSV) {
                    (1, 1) => tam8_guc::<4, 4>(dst, uvs, &lb[pl], top, bot, g),
                    (1, _) => tam8_guc::<4, 8>(dst, uvs, &lb[pl], top, bot, g),
                    _ => tam8_guc::<8, 8>(dst, uvs, &lb[pl], top, bot, g),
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

/// 10 / 12 bpc süper blok döngüsü (`BPP = 2`, `B2 = 4`). 8 bpc'deki döngü öncesi kurulum burada
/// yavaşlatıyor (ölçüm: 10 bit akışlarda %1), parametre paketi blok başına kurulur.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
#[inline(never)]
#[target_feature(enable = "neon")]
fn sb_govde16<
    const SSH: usize,
    const SSV: usize,
    const BPC: u32,
    const BPP: usize,
    const B2: usize,
>(
    data: &mut [&mut [u8]; 3],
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
    let bd = if BPC == 10 {
        CdefBitDepth::B10
    } else {
        CdefBitDepth::B12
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
    // SB düzeyi pencere denetimi: blok koşulları `bx`'te tekdüzedir (alt sınır `x ≥ 2·bpp`
    // ilk blokta, üst sınırlar son blokta en sıkı), ilk ve son blok yeterse aradakiler de
    // yeter; o zaman blok başına denetim atlanır. Yetmezse blok başına denetim sürer.
    let pencere = |b: usize| {
        let (x, xuv) = (b * 4 * BPP, ((b * 4) >> SSH) * BPP);
        pencere_tamam::<8, BPP>(dy.len(), tops[0].len(), ys, x, y_alt)
            && if SSH == 1 {
                pencere_tamam::<4, BPP>(du.len(), tops[1].len(), uvs, xuv, uv_alt)
                    && pencere_tamam::<4, BPP>(dv.len(), tops[2].len(), uvs, xuv, uv_alt)
            } else {
                pencere_tamam::<8, BPP>(du.len(), tops[1].len(), uvs, xuv, uv_alt)
                    && pencere_tamam::<8, BPP>(dv.len(), tops[2].len(), uvs, xuv, uv_alt)
            }
    };
    let hepsi = bx < bx_end && {
        let son = bx + ((bx_end - bx - 1) & !1);
        ust_alt && bx > 0 && son + 2 < p.bw && pencere(bx) && pencere(son)
    };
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
        if !hepsi {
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
            cdef_filter_16bpc_neon::<BPC, 8, 8>(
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
                    (1, 1) => {
                        cdef_filter_16bpc_neon::<BPC, 4, 4>(dst, uvs, &lb[pl], top, bot, params)
                    }
                    (1, _) => {
                        cdef_filter_16bpc_neon::<BPC, 4, 8>(dst, uvs, &lb[pl], top, bot, params)
                    }
                    _ => cdef_filter_16bpc_neon::<BPC, 8, 8>(dst, uvs, &lb[pl], top, bot, params),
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cpu::CpuFlags;
    use alloc::vec;
    use alloc::vec::Vec;

    /// SB düzeyi pencere denetimi: ilk bloğun penceresi yeter, sonrakilerinki yetmez (luma
    /// düzlemi kısa). Döngü ilk bloğu süzmeli, pencere yetmeyen ilk blokta (`bx = 4`) hiçbir
    /// şey okumadan durmalı. Yalnız ilk bloğa bakan bir denetim taşan okumayla panikler.
    #[test]
    fn sb_pencere_son_blok_yetmezse_blok_basina_denetim() {
        let Some(t) = NeonToken::new(CpuFlags::detect()) else {
            return;
        };
        let (ys, uvs) = (64usize, 32usize);
        // Luma alt satırları `8·ys` baytında başlar; bx = 2 (x = 8) için 594 bayt yeter,
        // bx = 4 (x = 16) için 602 bayt gerekir.
        let mut dy = vec![128u8; 600];
        let mut du = vec![128u8; 256];
        let mut dv = vec![128u8; 256];
        for (i, b) in dy.iter_mut().enumerate() {
            *b = (i * 37 % 251) as u8;
        }
        let ty = vec![100u8; 128];
        let tu = vec![90u8; 64];
        let tv = vec![80u8; 64];
        let mut data: [&mut [u8]; 3] = [&mut dy, &mut du, &mut dv];
        let tops: [&[u8]; 3] = [&ty, &tu, &tv];
        let mut lr = [[[0u8; 32]; 3]; 2];
        let mut durum = Sb420Durum {
            bit: 0,
            prev_saved: [false; 2],
        };
        let p = Sb420Par {
            ys,
            uvs,
            y_row: 0,
            uv_row: 0,
            bw: 16,
            have_top: true,
            have_bottom: true,
            y_pri: 4,
            y_sec: 2,
            uv_pri: 3,
            uv_sec: 1,
            damping: 4,
            chroma: true,
            dir_var: true,
        };
        let mut say = Sb420Say::default();
        let yonler = [(3u8, 1000u32); 8];
        let son = sb420(
            t, &mut data, &tops, &mut lr, &mut durum, &p, &mut say, 0xff, &yonler, 2, 14, 0,
        );
        assert_eq!(son, 4);
        assert_eq!(say.filtered8, 1);
    }

    /// Sınama girdisi: güçler (`y_pri`, `y_sec`, `uv_pri`, `uv_sec`, `damping`).
    const GUCLER: [[u8; 5]; 5] = [
        [4, 2, 3, 1, 4],
        [15, 4, 15, 4, 6],
        [0, 4, 0, 2, 5],
        [12, 0, 9, 0, 6],
        [0, 0, 7, 4, 3],
    ];

    /// Döngünün çıktısını ve son sağ yedeği blok blok skaler süzgeçle karşılaştırır
    /// (yedek her zaman süzme öncesi piksel). `bx_end = 14` SB düzeyi pencere denetimi
    /// yolunu, `bx_end = 16` (son blok kare kenarında) blok başına denetim yolunu koşar.
    #[test]
    #[cfg_attr(miri, ignore)]
    #[allow(clippy::too_many_lines, clippy::needless_range_loop)]
    fn sb_dongusu_skaler_suzgecle_ve_yedekle_ayni() {
        const S: usize = 80;
        const NOSKIP: u8 = !(1 << 3);
        let t = NeonToken::new(CpuFlags::detect()).expect("aarch64 üzerinde NeonToken olmalı");
        let fb = crate::dsp::cdef::CdefDsp::scalar_for(CdefBitDepth::B8).fb;
        let yonler: [(u8, u32); 8] = [
            (0, 0),
            (1, 40),
            (2, 200),
            (3, 1000),
            (4, 70_000),
            (5, 0),
            (6, 5000),
            (7, 90),
        ];
        let mut tohum = 0x9e37_79b9_u32;
        let mut uret = |boy: usize, dar: bool| -> Vec<u8> {
            (0..boy)
                .map(|_| {
                    tohum ^= tohum << 13;
                    tohum ^= tohum >> 17;
                    tohum ^= tohum << 5;
                    let v = (tohum >> 8) as u8;
                    if dar { 125 + v % 7 } else { v }
                })
                .collect()
        };
        for (ssh, ssv) in [(1usize, 1usize), (1, 0), (0, 0)] {
            for dar in [false, true] {
                for [y_pri, y_sec, uv_pri, uv_sec, damping] in GUCLER {
                    for bx_end in [14usize, 16] {
                        let asil: [Vec<u8>; 3] = core::array::from_fn(|_| uret(16 * S, dar));
                        let ust: [Vec<u8>; 3] = core::array::from_fn(|_| uret(2 * S + 16, dar));
                        let mut cikti = asil.clone();
                        let mut lr = [[[0u8; 32]; 3]; 2];
                        let mut durum = Sb420Durum {
                            bit: 0,
                            prev_saved: [false; 2],
                        };
                        let p = Sb420Par {
                            ys: S,
                            uvs: S,
                            y_row: 0,
                            uv_row: 0,
                            bw: 16,
                            have_top: true,
                            have_bottom: true,
                            y_pri,
                            y_sec,
                            uv_pri,
                            uv_sec,
                            damping,
                            chroma: true,
                            dir_var: y_pri != 0 || uv_pri != 0,
                        };
                        let mut say = Sb420Say::default();
                        let son = {
                            let [a, b, c] = &mut cikti;
                            let mut data: [&mut [u8]; 3] = [a, b, c];
                            let tops: [&[u8]; 3] = [&ust[0], &ust[1], &ust[2]];
                            let f = match (ssh, ssv) {
                                (1, 1) => sb420,
                                (1, _) => sb422,
                                _ => sb444,
                            };
                            f(
                                t, &mut data, &tops, &mut lr, &mut durum, &p, &mut say, NOSKIP,
                                &yonler, 2, bx_end, 0,
                            )
                        };
                        assert_eq!(son, 14);

                        let mut bek = asil.clone();
                        let mut son_luma = false;
                        for bx in (2..14).step_by(2) {
                            let i = bx >> 1;
                            if (NOSKIP >> i) & 1 == 0 {
                                continue;
                            }
                            let (dir, var) = yonler[i];
                            let adj = adjust_strength(i32::from(y_pri), var) as u8;
                            son_luma = adj != 0 || y_sec != 0;
                            for pl in 0..3 {
                                let (sh, sv) = if pl == 0 { (0, 0) } else { (ssh, ssv) };
                                let (w, h) = (8usize >> sh, 8usize >> sv);
                                let x = (bx * 4) >> sh;
                                let (pri, sec, yon, damp) = if pl == 0 {
                                    let yon = if y_pri != 0 { dir } else { 0 };
                                    (adj, y_sec, yon, damping)
                                } else {
                                    let yon = match (uv_pri != 0, ssh == 1 && ssv == 0) {
                                        (false, _) => 0,
                                        (true, false) => dir,
                                        (true, true) => UV_DIR422[usize::from(dir)],
                                    };
                                    (uv_pri, uv_sec, yon, damping - 1)
                                };
                                if pri == 0 && sec == 0 {
                                    continue;
                                }
                                let size = match (w, h) {
                                    (8, _) => CdefBlockSize::W8H8,
                                    (_, 8) => CdefBlockSize::W4H8,
                                    _ => CdefBlockSize::W4H4,
                                };
                                let mut sol = [0u8; 32];
                                for r in 0..h {
                                    sol[2 * r..2 * r + 2]
                                        .copy_from_slice(&asil[pl][r * S + x - 2..r * S + x]);
                                }
                                let params = CdefFilterParams {
                                    bit_depth: CdefBitDepth::B8,
                                    size,
                                    pri_strength: pri,
                                    sec_strength: sec,
                                    dir: yon,
                                    damping: damp,
                                    edges: CdefEdgeFlags::ALL,
                                };
                                fb[size.index()](
                                    &mut bek[pl][x..],
                                    S,
                                    &sol[..2 * h],
                                    &ust[pl][x..],
                                    &asil[pl][h * S + x - 2..],
                                    params,
                                );
                            }
                        }
                        let ad = (ssh, ssv, dar, y_pri, y_sec, uv_pri, uv_sec, bx_end);
                        for pl in 0..3 {
                            assert_eq!(cikti[pl], bek[pl], "düzlem {pl} {ad:?}");
                            // Tam aralıklı rastgele veride küçük eşikler hiçbir pikseli
                            // değiştirmeyebilir; etkinlik yalnız dar aralıklı veride aranır.
                            if dar && (pl != 0 || y_pri != 0 || y_sec != 0) {
                                assert_ne!(cikti[pl], asil[pl], "süzgeç etkisiz {pl} {ad:?}");
                            }
                        }
                        // Son süzülen blok `bx = 12`; beş blok süzüldü (seçici bit 1).
                        assert_eq!(durum.bit, 1);
                        assert_eq!(durum.prev_saved, [son_luma, true]);
                        for pl in usize::from(!son_luma)..3 {
                            let (sh, sv) = if pl == 0 { (0, 0) } else { (ssh, ssv) };
                            let sag = (12 * 4 + 8) >> sh;
                            for r in 0..8usize >> sv {
                                assert_eq!(
                                    lr[durum.bit][pl][2 * r..2 * r + 2],
                                    asil[pl][r * S + sag - 2..r * S + sag],
                                    "yedek {pl} satır {r} {ad:?}"
                                );
                            }
                        }
                    }
                }
            }
        }
    }
}
