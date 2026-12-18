//! MC skaler (referans) çekirdekleri — S2b.4: `Dav1dMCDSPContext`'in tamamı
//! (`resize` hariç).
//!
//! dav1d `src/mc_tmpl.c`'nin (`99f3354`, asm yok) portudur; her kuralın kaynak
//! satırı aşağıdaki tabloda ve kodun yanındadır. Amaç **bit-exact** davranıştır:
//! C'nin işaretli kaydırması (`>>` negatif değerde de aritmetiktir), `int16_t`
//! ara tamponu, yuvarlama sabitleri ve kırpmalar birebir taşınır.
//!
//! ## Bit derinliği monomorfizasyonu (dav1d `BITDEPTH`)
//!
//! Gövde `const BPC: u32` (8/10/12) ile **üç kez** monomorfize edilir; dav1d'de
//! 8-bit ve 16bpc olmak üzere iki derleme vardır ve 10/12 ayrımı yalnız
//! `bitdepth_max` ile yapılır. Bu portta 10/12 de ayrı monomorfize edilir, ama
//! sabitler dav1d'nin `bitdepth_max` türevleriyle **aynı**dır:
//!
//! | Büyüklük | 8-bit | 10-bit | 12-bit | Kaynak |
//! |---|---|---|---|---|
//! | `bpp` (bayt/piksel) | 1 | 2 | 2 | `include/common/bitdepth.h:31-79` |
//! | `intermediate_bits` (`ib`) | 4 | 4 | 2 | `src/mc_tmpl.c:40-45` |
//! | `PREP_BIAS` | 0 | 8192 | 8192 | `src/mc_tmpl.c:39-48` |
//! | `bitdepth_max` | 255 | 1023 | 4095 | `bitdepth_from_max` |
//!
//! ## Kaynak okuma aralıkları (test (b) — sentinel/over-read sözleşmesi)
//!
//! `src` **dolgu hücresinin** (blok satırı −3 / sütunu −3) başlangıcıdır:
//! dav1d `put_8tap_c` `src -= 3·src_stride` yapar ve 8-tap çekirdekleri
//! sütunda `x−3..x+4` okur; bu port aynı ofsetleri doğrudan uygular.
//! Tek istisna [`emu_edge`]'dir: orada `src` **referans düzleminin** sol
//! üstüdür (dav1d `emu_edge_c` sözleşmesi).
//!
//! | Çekirdek | Okunan kaynak (dolgu hücresi koordinatları) | Yazılan hedef |
//! |---|---|---|
//! | `put_8tap` / `prep_8tap` | satır `0..h+6`, sütun `0..w+6` (`h+7`×`w+7`) → dilim uzunluğu `(h+6)·src_stride + (w+7)·bpp` | `h` satır × `w` piksel |
//! | `put_8tap_scaled` / `prep_8tap_scaled` | satır `0 .. ((my+(h−1)·dy)>>10)+7`, sütun `0 .. ((mx+(w−1)·dx)>>10)+8` | `h` satır × `w` piksel |
//! | `put_bilin` / `prep_bilin` | satır `0..h+7`, sütun `0..w+7` | `h` satır × `w` piksel |
//! | `put_bilin_scaled` / `prep_bilin_scaled` | satır `0 .. ((my+(h−1)·dy)>>10)+4`, sütun `0 .. ((mx+(w−1)·dx)>>10)+5` | `h` satır × `w` piksel |
//! | `warp8x8` / `warp8x8t` | 15×15 pencere (dolgu hücresi `0..14`) | 8×8 (`t`: 8×8 `i16`) |
//! | `emu_edge` | `iclip(y,0,ih−1) .. +center_h`, `iclip(x,0,iw−1) .. +center_w` (düzlem koordinatı) | `bw`×`bh` |
//! | `avg` / `w_avg` / `mask` / `w_mask` | `w·h` `i16` (tmp1, tmp2), maske `w·h` bayt | `h`×`w` piksel (+ maske) |
//! | `blend` | `dst` `w·h`, `tmp` `w·h`, maske `w·h` | `h`×`w` piksel |
//! | `blend_v` | `dst`, `tmp`, `OBMC_MASKS[w..]` (`(w·3)>>2` bayt) | sol `(w·3)>>2` sütun |
//! | `blend_h` | `dst`, `tmp`, `OBMC_MASKS[h..]` (`(h·3)>>2` bayt) | üst `(h·3)>>2` satır |
//!
//! Sözleşme dışı girdi **panikler** (güvenli indeksleme).
//!
//! ## Tanımlı aritmetik (S2b.3 dersi)
//!
//! - dav1d'nin **işaretsiz/sarmalı** işlemleri burada açıkça `wrapping_*` ile
//!   yazılır (`abs` yerine `unsigned_abs`, `iclip` yerine `clamp`).
//! - Ara değerlerin `i16`'ya sığdığı **aralık yorumuyla** belgelenir ve
//!   `debug_assert` ile denetlenir: dav1d `src/mc_tmpl.c:41-48` yorumu 16bpc
//!   çıktının `[−20588, 36956]` (10-bit) / `[−20602, 36983]` (12-bit)
//!   aralığında olduğunu, `PREP_BIAS = 8192` çıkarınca `i16`'ya sığdığını
//!   söyler. 8-bit'te ara değerler `[−2140, 4100]` aralığındadır.
//! - `>>` negatif değerlerde Rust'ta da aritmetiktir (C ile aynı).
//!
//! ## Kapsam dışı
//!
//! `resize` (superres, P16) bu modülde **yoktur**.

#![forbid(unsafe_code)]

use crate::dsp::mc::{Filter2d, MC_MAX_H, MC_MAX_W, McBitDepth};
use crate::dsp::mc_tables::{
    MC_SUBPEL_FILTERS, MC_TAPS, MC_WARP_FILTER, N_WARP_FILTERS, OBMC_MASKS,
};
use crate::frame::BitDepth;

/// Piksel başına bayt (8-bit → 1, 16bpc → 2).
#[inline(always)]
const fn bpp_of(bits: u32) -> usize {
    if bits == 8 { 1 } else { 2 }
}

/// dav1d `get_intermediate_bits`: 8-bit → 4, 16bpc → `14 − bitdepth`.
#[inline(always)]
const fn intermediate_bits_of(bits: u32) -> u32 {
    if bits == 8 { 4 } else { 14 - bits }
}

/// dav1d `PREP_BIAS`: 8-bit → 0, 16bpc → 8192.
#[inline(always)]
const fn prep_bias_of(bits: u32) -> i32 {
    if bits == 8 { 0 } else { 8192 }
}

/// Piksel baytı → `i32` (16bpc'de **yerel** bayt sırası; dav1d `pixel`).
#[inline(always)]
fn load<const BPC: u32>(buf: &[u8], off: usize) -> i32 {
    if BPC == 8 {
        i32::from(buf[off])
    } else {
        i32::from(u16::from_ne_bytes([buf[off], buf[off + 1]]))
    }
}

/// `i32` → piksel baytı (değer önce kırpılır; dav1d `iclip_pixel`).
#[inline(always)]
fn store<const BPC: u32>(buf: &mut [u8], off: usize, value: i32) {
    if BPC == 8 {
        buf[off] = value as u8;
    } else {
        buf[off..off + 2].copy_from_slice(&(value as u16).to_ne_bytes());
    }
}

/// dav1d `iclip_pixel`.
#[inline(always)]
fn iclip_pixel(value: i32, max: i32) -> i32 {
    value.clamp(0, max)
}

/// MCB: bir piksel satırına (`d`, `w·bpp` bayt) değer dizisini yazar ([`store`] gibi
/// kırpmasız; 16 bpc yerel bayt sırası). Satır dilimi ve sabit boylu parçalarla öğe başına
/// dizin denetimi yoktur; skaler profilde (`S1`) döngü vektörleşebilir.
#[inline(always)]
fn satir_yaz<const BPC: u32>(d: &mut [u8], degerler: impl Iterator<Item = i32>) {
    if BPC == 8 {
        for (o, v) in d.iter_mut().zip(degerler) {
            *o = v as u8;
        }
    } else {
        for (o, v) in d.as_chunks_mut::<2>().0.iter_mut().zip(degerler) {
            *o = (v as u16).to_ne_bytes();
        }
    }
}

/// MCB: `d` satırını `t` satırıyla piksel başına [`blend_px`] ile harmanlar; `m` piksel
/// başına maske değeri (satır başına sabit maske için `repeat`).
#[inline(always)]
fn satir_harmanla<const BPC: u32>(d: &mut [u8], t: &[u8], m: impl Iterator<Item = i32>) {
    if BPC == 8 {
        for ((o, &b), m) in d.iter_mut().zip(t).zip(m) {
            *o = blend_px(i32::from(*o), i32::from(b), m) as u8;
        }
    } else {
        for ((o, b), m) in d
            .as_chunks_mut::<2>()
            .0
            .iter_mut()
            .zip(t.as_chunks::<2>().0)
            .zip(m)
        {
            let a = i32::from(u16::from_ne_bytes(*o));
            *o = (blend_px(a, i32::from(u16::from_ne_bytes(*b)), m) as u16).to_ne_bytes();
        }
    }
}

/// `DAV1D_FILTER_8TAP_RND(src,x,F,stride,sh) = (sum + ((1<<sh)>>1)) >> sh`.
#[inline(always)]
fn rnd_shift(sum: i32, shift: u32) -> i32 {
    (sum.wrapping_add((1i32 << shift) >> 1)) >> shift
}

/// `DAV1D_FILTER_8TAP_RND2 = (sum + rnd) >> sh` (açık yuvarlama sabiti).
#[inline(always)]
fn rnd2_shift(sum: i32, rnd: i32, shift: u32) -> i32 {
    sum.wrapping_add(rnd) >> shift
}

/// dav1d `GET_H_FILTER(mx)` (`src/mc_tmpl.c:115-118`).
#[inline]
fn h_filter(filter: Filter2d, w: usize, mx: u8) -> Option<&'static [i8; MC_TAPS]> {
    if mx == 0 {
        return None;
    }
    let k = filter.horizontal_table();
    let table = if w > 4 { k } else { 3 + (k & 1) };
    Some(&MC_SUBPEL_FILTERS[table][usize::from(mx) - 1])
}

/// [`h_filter`]in tablo seçimi (`w`ye bağlı; çağrı başına bir kez hesaplanır).
#[inline]
fn h_tablo(filter: Filter2d, w: usize) -> usize {
    let k = filter.horizontal_table();
    if w > 4 { k } else { 3 + (k & 1) }
}

/// dav1d `GET_V_FILTER(my)` (`src/mc_tmpl.c:120-123`).
#[inline]
fn v_filter(filter: Filter2d, h: usize, my: u8) -> Option<&'static [i8; MC_TAPS]> {
    if my == 0 {
        return None;
    }
    let k = filter.vertical_table();
    let table = if h > 4 { k } else { 3 + (k & 1) };
    Some(&MC_SUBPEL_FILTERS[table][usize::from(my) - 1])
}

/// `FILTER_8TAP(src, x, F, 1)` — `off` tap 0'ın (blok sütunu `x−3`) ofsetidir.
///
/// Tap'ler tek bir sabit boylu bayt penceresinden okunur ([`bayt_penceresi`]): sınır bir kez
/// denetlenir, okunan baytlar tap başına okumayla aynıdır (`off .. off + 8·bpp`).
#[inline(always)]
fn filter_h<const BPC: u32>(src: &[u8], off: usize, f: &[i8; MC_TAPS]) -> i32 {
    let mut sum = 0i32;
    if BPC == 8 {
        let p = bayt_penceresi::<MC_TAPS>(src, off);
        for (&c, &v) in f.iter().zip(p) {
            sum = sum.wrapping_add(i32::from(c).wrapping_mul(i32::from(v)));
        }
    } else {
        let p = bayt_penceresi::<{ 2 * MC_TAPS }>(src, off);
        for (&c, &v) in f.iter().zip(p.as_chunks::<2>().0) {
            sum = sum.wrapping_add(i32::from(c).wrapping_mul(i32::from(u16::from_ne_bytes(v))));
        }
    }
    sum
}

/// `src[off .. off + N]` sabit boylu pencere olarak: tek sınır denetimi (taşarsa dilim
/// dizinlemesi gibi panik); pencere içi erişimler denetimsizdir.
#[inline(always)]
fn bayt_penceresi<const N: usize>(src: &[u8], off: usize) -> &[u8; N] {
    match src[off..off + N].try_into() {
        Ok(p) => p,
        // Uzunluk her zaman `N`; dal derleyicide kaybolur.
        Err(_) => unreachable!(),
    }
}

/// `FILTER_8TAP(src, x, F, stride)` — tap 0 `off`, satır adımı `stride`.
#[inline(always)]
fn filter_v<const BPC: u32>(src: &[u8], off: usize, stride: usize, f: &[i8; MC_TAPS]) -> i32 {
    let mut sum = 0i32;
    for (k, &coef) in f.iter().enumerate() {
        sum = sum.wrapping_add(i32::from(coef).wrapping_mul(load::<BPC>(src, off + k * stride)));
    }
    sum
}

/// `mid` halkası: 8 satır (dav1d `int16_t mid[128*135]`'in kayan penceresi).
const MID_RING: usize = 8;

/// `mid` halkasının bir satırını üretir — dav1d `src/mc_tmpl.c:149-151,262-264`.
///
/// `row` **dolgu hücresi** satırıdır (0 = blok satırı −3). Yatay tap'ler
/// dolgu sütunu `x..x+7`'dir (blok sütunu `x−3..x+4`).
#[allow(clippy::too_many_arguments)]
#[inline]
fn fill_mid_row<const BPC: u32>(
    mid: &mut [i16; MID_RING * MC_MAX_W],
    row: usize,
    src: &[u8],
    src_stride: usize,
    w: usize,
    filter: &[i8; MC_TAPS],
    rnd: i32,
    shift: u32,
) {
    let slot = row & (MID_RING - 1);
    let base = row * src_stride;
    for x in 0..w {
        let value = rnd2_shift(
            filter_h::<BPC>(src, base + x * bpp_of(BPC), filter),
            rnd,
            shift,
        );
        mid[slot * MC_MAX_W + x] = value as i16;
    }
}

/// `put_8tap_c` — dav1d `src/mc_tmpl.c:129-187`.
#[allow(clippy::too_many_arguments)]
fn put_8tap_bpc<const BPC: u32>(
    dst: &mut [u8],
    dst_stride: usize,
    src: &[u8],
    src_stride: usize,
    w: usize,
    h: usize,
    mx: u8,
    my: u8,
    filter: Filter2d,
) {
    if w == 0 || h == 0 || w > MC_MAX_W || h > MC_MAX_H || mx >= 16 || my >= 16 {
        return;
    }
    let ib = intermediate_bits_of(BPC);
    let shift_mid = 6 - ib;
    let rnd_mid = (1i32 << shift_mid) >> 1;
    let shift_vert = 6 + ib;
    let rnd_vert = (1i32 << shift_vert) >> 1;
    let rnd_h_only = 32 + ((1i32 << shift_mid) >> 1);
    let max_pixel = (1i32 << BPC) - 1;
    let bpp = bpp_of(BPC);

    let fh = h_filter(filter, w, mx);
    let fv = v_filter(filter, h, my);
    let last_src_row = if fv.is_some() { h + 6 } else { h + 2 };
    let row_src_bytes = (if fh.is_some() { w + 7 } else { w + 3 }) * bpp;
    let dst_ok = (h - 1)
        .checked_mul(dst_stride)
        .and_then(|v| v.checked_add(w * bpp))
        .is_some_and(|need| dst.len() >= need);
    let src_ok = last_src_row
        .checked_mul(src_stride)
        .and_then(|v| v.checked_add(row_src_bytes))
        .is_some_and(|need| src.len() >= need);
    if !dst_ok || !src_ok {
        return;
    }
    if BPC == 8 && sekiz::put(dst, dst_stride, src, src_stride, w, h, fh, fv) {
        return;
    }
    if BPC != 8
        && onalti::put(
            dst,
            dst_stride,
            src,
            src_stride,
            (w, h),
            (fh, fv),
            intermediate_bits_of(BPC),
            (1i32 << BPC) - 1,
        )
    {
        return;
    }

    match (fh, fv) {
        // ---- iki boyutlu: yatay ara tampon + dikey ----
        // dav1d `src/mc_tmpl.c:144-172`.
        (Some(fh), Some(fv)) => {
            let mut mid = [0i16; MID_RING * MC_MAX_W];
            for row in 0..MID_RING {
                fill_mid_row::<BPC>(&mut mid, row, src, src_stride, w, fh, rnd_mid, shift_mid);
            }
            for y in 0..h {
                let drow = y * dst_stride;
                for x in 0..w {
                    let mut sum = 0i32;
                    for k in 0..MID_RING {
                        let m = i32::from(mid[((y + k) & (MID_RING - 1)) * MC_MAX_W + x]);
                        sum = sum.wrapping_add(i32::from(fv[k]).wrapping_mul(m));
                    }
                    let value = rnd2_shift(sum, rnd_vert, shift_vert);
                    store::<BPC>(dst, drow + x * bpp, iclip_pixel(value, max_pixel));
                }
                let next = y + MID_RING;
                if next < h + 7 {
                    fill_mid_row::<BPC>(&mut mid, next, src, src_stride, w, fh, rnd_mid, shift_mid);
                }
            }
        }
        // ---- yalnız yatay: `(sum + intermediate_rnd) >> 6` ----
        // dav1d `src/mc_tmpl.c:173-181`.
        (Some(fh), None) => {
            for y in 0..h {
                let srow = (y + 3) * src_stride;
                let drow = y * dst_stride;
                for x in 0..w {
                    let value = rnd2_shift(filter_h::<BPC>(src, srow + x * bpp, fh), rnd_h_only, 6);
                    store::<BPC>(dst, drow + x * bpp, value.clamp(0, max_pixel));
                }
            }
        }
        // ---- yalnız dikey: `(sum + 32) >> 6` ----
        // dav1d `src/mc_tmpl.c:182-185`.
        (None, Some(fv)) => {
            for y in 0..h {
                let drow = y * dst_stride;
                for x in 0..w {
                    let base = y * src_stride + (x + 3) * bpp;
                    let value = rnd_shift(filter_v::<BPC>(src, base, src_stride, fv), 6);
                    store::<BPC>(dst, drow + x * bpp, value.clamp(0, max_pixel));
                }
            }
        }
        // ---- kopya: dav1d `put_c` ----
        // dav1d `src/mc_tmpl.c:51-60,186`.
        (None, None) => {
            let row = w * bpp;
            for y in 0..h {
                let s = (y + 3) * src_stride + 3 * bpp;
                let d = y * dst_stride;
                dst[d..d + row].copy_from_slice(&src[s..s + row]);
            }
        }
    }
}

/// `prep_8tap_c` — dav1d `src/mc_tmpl.c:246-305`.
#[allow(clippy::too_many_arguments)]
fn prep_8tap_bpc<const BPC: u32>(
    tmp: &mut [i16],
    src: &[u8],
    src_stride: usize,
    w: usize,
    h: usize,
    mx: u8,
    my: u8,
    filter: Filter2d,
) {
    if w == 0 || h == 0 || w > MC_MAX_W || h > MC_MAX_H || mx >= 16 || my >= 16 || tmp.len() < w * h
    {
        return;
    }
    let ib = intermediate_bits_of(BPC);
    let shift_mid = 6 - ib;
    let rnd_mid = (1i32 << shift_mid) >> 1;
    let bias = prep_bias_of(BPC);
    let bpp = bpp_of(BPC);

    let fh = h_filter(filter, w, mx);
    let fv = v_filter(filter, h, my);
    let last_src_row = if fv.is_some() { h + 6 } else { h + 2 };
    let row_src_bytes = (if fh.is_some() { w + 7 } else { w + 3 }) * bpp;
    let src_ok = last_src_row
        .checked_mul(src_stride)
        .and_then(|v| v.checked_add(row_src_bytes))
        .is_some_and(|need| src.len() >= need);
    if !src_ok {
        return;
    }
    if BPC == 8 && sekiz::prep(tmp, src, src_stride, w, h, fh, fv) {
        return;
    }
    if BPC != 8
        && onalti::prep(
            tmp,
            src,
            src_stride,
            (w, h),
            (fh, fv),
            intermediate_bits_of(BPC),
        )
    {
        return;
    }

    match (fh, fv) {
        (Some(fh), Some(fv)) => {
            let mut mid = [0i16; MID_RING * MC_MAX_W];
            for row in 0..MID_RING {
                fill_mid_row::<BPC>(&mut mid, row, src, src_stride, w, fh, rnd_mid, shift_mid);
            }
            for y in 0..h {
                for x in 0..w {
                    let mut sum = 0i32;
                    for k in 0..MID_RING {
                        let m = i32::from(mid[((y + k) & (MID_RING - 1)) * MC_MAX_W + x]);
                        sum = sum.wrapping_add(i32::from(fv[k]).wrapping_mul(m));
                    }
                    let value = rnd2_shift(sum, 32, 6).wrapping_sub(bias);
                    store_tmp(tmp, y * w + x, value);
                }
                let next = y + MID_RING;
                if next < h + 7 {
                    fill_mid_row::<BPC>(&mut mid, next, src, src_stride, w, fh, rnd_mid, shift_mid);
                }
            }
        }
        (Some(fh), None) => {
            for y in 0..h {
                let srow = (y + 3) * src_stride;
                for x in 0..w {
                    let value =
                        rnd2_shift(filter_h::<BPC>(src, srow + x * bpp, fh), rnd_mid, shift_mid)
                            .wrapping_sub(bias);
                    store_tmp(tmp, y * w + x, value);
                }
            }
        }
        (None, Some(fv)) => {
            for y in 0..h {
                for x in 0..w {
                    let base = y * src_stride + (x + 3) * bpp;
                    let value = rnd2_shift(
                        filter_v::<BPC>(src, base, src_stride, fv),
                        rnd_mid,
                        shift_mid,
                    )
                    .wrapping_sub(bias);
                    store_tmp(tmp, y * w + x, value);
                }
            }
        }
        (None, None) => {
            // `prep_c`: `tmp = (src << ib) - PREP_BIAS` (8-bit'te bias 0).
            for y in 0..h {
                let srow = (y + 3) * src_stride + 3 * bpp;
                for x in 0..w {
                    let p = load::<BPC>(src, srow + x * bpp);
                    store_tmp(tmp, y * w + x, (p << ib) - bias);
                }
            }
        }
    }
}

/// 8 bpc `put_8tap` / `prep_8tap` gövdesi `i16` şeritlerde.
///
/// Süzgeç katsayıları toplamı 64 olan yarım tablodur; pozitif katsayıların toplamı en çok 92,
/// negatiflerinki en az −28 ([`MC_SUBPEL_FILTERS`]). Bu yüzden 8 bpc pikseller üzerindeki
/// her kısmi toplam `[−28·255, 92·255] = [−7140, 23460]` aralığındadır ve `i16`ya sığar:
/// yatay geçiş ile yalnız dikey geçiş `i16` çarpma/toplamayla (SSE2 `pmullw`/`paddw`)
/// bit düzeyinde aynıdır. Ara (`mid`) satırlar üzerindeki dikey geçiş `i32` toplar; çarpanlar
/// iki `i16` olduğundan `pmullw`/`pmulhw` ile genişletilir (`i32` çarpma öykünmesi yok).
/// Parçalar sabit boylu dizilerdir; dizin denetimi parça başına bire iner.
mod sekiz {
    use super::{MC_MAX_W, MC_TAPS, MID_RING};

    /// `N` çıktılık yatay süzgeç toplamı; `src` en az `N + 7` bayt.
    #[inline(always)]
    fn yatay<const N: usize>(src: &[u8], f: &[i16; MC_TAPS]) -> [i16; N] {
        let mut acc = [0i16; N];
        for (k, &c) in f.iter().enumerate() {
            let s = &src[k..k + N];
            for x in 0..N {
                acc[x] = acc[x].wrapping_add(c.wrapping_mul(i16::from(s[x])));
            }
        }
        acc
    }

    /// `N` çıktılık dikey süzgeç toplamı (8 bpc pikseller); `src` tap 0'ın ilk baytından.
    #[inline(always)]
    fn dikey<const N: usize>(src: &[u8], stride: usize, f: &[i16; MC_TAPS]) -> [i16; N] {
        let mut acc = [0i16; N];
        for (k, &c) in f.iter().enumerate() {
            let s = &src[k * stride..k * stride + N];
            for x in 0..N {
                acc[x] = acc[x].wrapping_add(c.wrapping_mul(i16::from(s[x])));
            }
        }
        acc
    }

    /// `mid` halkası üzerinde `N` çıktılık dikey toplam (`i32`).
    #[inline(always)]
    fn ara_dikey<const N: usize, const MW: usize>(
        mid: &[[i16; MW]; MID_RING],
        y: usize,
        x0: usize,
        f: &[i16; MC_TAPS],
    ) -> [i32; N] {
        let mut acc = [0i32; N];
        for (k, &c) in f.iter().enumerate() {
            let r = &mid[(y + k) & (MID_RING - 1)][x0..x0 + N];
            for x in 0..N {
                acc[x] = acc[x].wrapping_add(i32::from(c) * i32::from(r[x]));
            }
        }
        acc
    }

    /// `mid` halkasının `row` satırı: `(toplam + 2) >> 2`.
    #[inline(always)]
    fn ara_satir<const N: usize, const MW: usize>(
        mid: &mut [[i16; MW]; MID_RING],
        row: usize,
        src: &[u8],
        stride: usize,
        w: usize,
        f: &[i16; MC_TAPS],
    ) {
        let s = &src[row * stride..];
        let m = &mut mid[row & (MID_RING - 1)];
        for x0 in (0..w).step_by(N) {
            let a = yatay::<N>(&s[x0..x0 + N + 7], f);
            let o = &mut m[x0..x0 + N];
            for x in 0..N {
                o[x] = a[x].wrapping_add(2) >> 2;
            }
        }
    }

    fn genislet(f: &[i8; MC_TAPS]) -> [i16; MC_TAPS] {
        f.map(i16::from)
    }

    /// Parça genişliği: `w` 2, 4 ya da 8'in katı olmalı; değilse `None` (genel gövde).
    #[inline(always)]
    fn parca(w: usize) -> Option<usize> {
        match w {
            2 | 4 | 8 => Some(w),
            _ if w.is_multiple_of(16) => Some(16),
            _ => None,
        }
    }

    /// `put_8tap` 8 bpc; çağıran boyut ve dilim sınırlarını denetlemiştir. `false`:
    /// genişlik desteklenmiyor, genel gövde kullanılır.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn put(
        dst: &mut [u8],
        dst_stride: usize,
        src: &[u8],
        src_stride: usize,
        w: usize,
        h: usize,
        fh: Option<&[i8; MC_TAPS]>,
        fv: Option<&[i8; MC_TAPS]>,
    ) -> bool {
        match parca(w) {
            Some(2) => put_n::<2, 2>(dst, dst_stride, src, src_stride, w, h, fh, fv),
            Some(4) => put_n::<4, 4>(dst, dst_stride, src, src_stride, w, h, fh, fv),
            Some(8) => put_n::<8, 8>(dst, dst_stride, src, src_stride, w, h, fh, fv),
            Some(_) => match w {
                16 => put_n::<16, 16>(dst, dst_stride, src, src_stride, w, h, fh, fv),
                32 => put_n::<16, 32>(dst, dst_stride, src, src_stride, w, h, fh, fv),
                _ => put_n::<16, MC_MAX_W>(dst, dst_stride, src, src_stride, w, h, fh, fv),
            },
            None => return false,
        }
        true
    }

    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    fn put_n<const N: usize, const MW: usize>(
        dst: &mut [u8],
        dst_stride: usize,
        src: &[u8],
        src_stride: usize,
        w: usize,
        h: usize,
        fh: Option<&[i8; MC_TAPS]>,
        fv: Option<&[i8; MC_TAPS]>,
    ) {
        match (fh, fv) {
            (Some(fh), Some(fv)) => {
                let (fh, fv) = (genislet(fh), genislet(fv));
                let mut mid = [[0i16; MW]; MID_RING];
                for row in 0..MID_RING {
                    ara_satir::<N, MW>(&mut mid, row, src, src_stride, w, &fh);
                }
                for y in 0..h {
                    let d = &mut dst[y * dst_stride..];
                    for x0 in (0..w).step_by(N) {
                        let a = ara_dikey::<N, MW>(&mid, y, x0, &fv);
                        let o = &mut d[x0..x0 + N];
                        for x in 0..N {
                            o[x] = (a[x].wrapping_add(512) >> 10).clamp(0, 255) as u8;
                        }
                    }
                    if y + MID_RING < h + 7 {
                        ara_satir::<N, MW>(&mut mid, y + MID_RING, src, src_stride, w, &fh);
                    }
                }
            }
            (Some(fh), None) => {
                let fh = genislet(fh);
                for y in 0..h {
                    let s = &src[(y + 3) * src_stride..];
                    let d = &mut dst[y * dst_stride..];
                    for x0 in (0..w).step_by(N) {
                        let a = yatay::<N>(&s[x0..x0 + N + 7], &fh);
                        let o = &mut d[x0..x0 + N];
                        for x in 0..N {
                            o[x] = (a[x].wrapping_add(34) >> 6).clamp(0, 255) as u8;
                        }
                    }
                }
            }
            (None, Some(fv)) => {
                let fv = genislet(fv);
                for y in 0..h {
                    let s = &src[y * src_stride + 3..];
                    let d = &mut dst[y * dst_stride..];
                    for x0 in (0..w).step_by(N) {
                        let a = dikey::<N>(&s[x0..], src_stride, &fv);
                        let o = &mut d[x0..x0 + N];
                        for x in 0..N {
                            o[x] = (a[x].wrapping_add(32) >> 6).clamp(0, 255) as u8;
                        }
                    }
                }
            }
            (None, None) => {
                for y in 0..h {
                    let s = (y + 3) * src_stride + 3;
                    let d = y * dst_stride;
                    dst[d..d + w].copy_from_slice(&src[s..s + w]);
                }
            }
        }
    }

    /// `prep_8tap` 8 bpc; `false`: genişlik desteklenmiyor.
    pub(super) fn prep(
        tmp: &mut [i16],
        src: &[u8],
        src_stride: usize,
        w: usize,
        h: usize,
        fh: Option<&[i8; MC_TAPS]>,
        fv: Option<&[i8; MC_TAPS]>,
    ) -> bool {
        match parca(w) {
            Some(2) => prep_n::<2, 2>(tmp, src, src_stride, w, h, fh, fv),
            Some(4) => prep_n::<4, 4>(tmp, src, src_stride, w, h, fh, fv),
            Some(8) => prep_n::<8, 8>(tmp, src, src_stride, w, h, fh, fv),
            Some(_) => match w {
                16 => prep_n::<16, 16>(tmp, src, src_stride, w, h, fh, fv),
                32 => prep_n::<16, 32>(tmp, src, src_stride, w, h, fh, fv),
                _ => prep_n::<16, MC_MAX_W>(tmp, src, src_stride, w, h, fh, fv),
            },
            None => return false,
        }
        true
    }

    #[inline(always)]
    fn prep_n<const N: usize, const MW: usize>(
        tmp: &mut [i16],
        src: &[u8],
        src_stride: usize,
        w: usize,
        h: usize,
        fh: Option<&[i8; MC_TAPS]>,
        fv: Option<&[i8; MC_TAPS]>,
    ) {
        let tmp = &mut tmp[..w * h];
        match (fh, fv) {
            (Some(fh), Some(fv)) => {
                let (fh, fv) = (genislet(fh), genislet(fv));
                let mut mid = [[0i16; MW]; MID_RING];
                for row in 0..MID_RING {
                    ara_satir::<N, MW>(&mut mid, row, src, src_stride, w, &fh);
                }
                for (y, t) in tmp.chunks_exact_mut(w).enumerate() {
                    for x0 in (0..w).step_by(N) {
                        let a = ara_dikey::<N, MW>(&mid, y, x0, &fv);
                        let o = &mut t[x0..x0 + N];
                        for x in 0..N {
                            o[x] = (a[x].wrapping_add(32) >> 6) as i16;
                        }
                    }
                    if y + MID_RING < h + 7 {
                        ara_satir::<N, MW>(&mut mid, y + MID_RING, src, src_stride, w, &fh);
                    }
                }
            }
            (Some(fh), None) => {
                let fh = genislet(fh);
                for (y, t) in tmp.chunks_exact_mut(w).enumerate() {
                    let s = &src[(y + 3) * src_stride..];
                    for x0 in (0..w).step_by(N) {
                        let a = yatay::<N>(&s[x0..x0 + N + 7], &fh);
                        let o = &mut t[x0..x0 + N];
                        for x in 0..N {
                            o[x] = a[x].wrapping_add(2) >> 2;
                        }
                    }
                }
            }
            (None, Some(fv)) => {
                let fv = genislet(fv);
                for (y, t) in tmp.chunks_exact_mut(w).enumerate() {
                    let s = &src[y * src_stride + 3..];
                    for x0 in (0..w).step_by(N) {
                        let a = dikey::<N>(&s[x0..], src_stride, &fv);
                        let o = &mut t[x0..x0 + N];
                        for x in 0..N {
                            o[x] = a[x].wrapping_add(2) >> 2;
                        }
                    }
                }
            }
            (None, None) => {
                for (y, t) in tmp.chunks_exact_mut(w).enumerate() {
                    let s = &src[(y + 3) * src_stride + 3..][..w];
                    for (o, &p) in t.iter_mut().zip(s) {
                        *o = i16::from(p) << 4;
                    }
                }
            }
        }
    }
}

/// 10/12 bpc `put_8tap` / `prep_8tap` gövdesi: pikseller `i16`, toplamlar `i32`.
///
/// Pikseller `[0, 4095]` aralığında olduğundan `i16`ya kayıpsız sığar; katsayılar da `i16`.
/// Çarpımlar böylece iki `i16`nın `i32` çarpımıdır (SSE2 `pmullw`/`pmulhw`; `i32` çarpma
/// öykünmesi yok). Ara (`mid`) satırlar `(toplam + yuv) >> (6 − ib)` ile `[−7166, 23546]`
/// aralığında kalır ve `i16`ya sığar (genel gövdedeki `as i16` ile aynı). 10 ve 12 bpc tek
/// gövdeyi paylaşır: ara bit sayısı ve piksel üst sınırı çalışma anında verilir (kod boyutu).
#[allow(clippy::needless_range_loop)]
mod onalti {
    use super::{MC_MAX_W, MC_TAPS, MID_RING};

    /// Bayt dilimindeki `i`. piksel (yerel bayt sırası; `[0, 4095]` ⊂ `i16`).
    #[inline(always)]
    fn px(s: &[u8], i: usize) -> i16 {
        i16::from_ne_bytes([s[2 * i], s[2 * i + 1]])
    }

    /// `N` çıktılık yatay toplam; `src` en az `2 · M` bayt, `M = N + 7`.
    #[inline(always)]
    fn yatay<const N: usize, const M: usize>(src: &[u8], f: &[i16; MC_TAPS]) -> [i32; N] {
        const { assert!(M == N + 7) };
        let s = &src[..2 * M];
        let mut p = [0i16; M];
        for (i, o) in p.iter_mut().enumerate() {
            *o = px(s, i);
        }
        let mut acc = [0i32; N];
        for (k, &c) in f.iter().enumerate() {
            for x in 0..N {
                acc[x] += i32::from(c) * i32::from(p[x + k]);
            }
        }
        acc
    }

    /// `N` çıktılık dikey toplam (pikseller); `src` tap 0 satırının `x0` baytından.
    #[inline(always)]
    fn dikey<const N: usize>(src: &[u8], stride: usize, f: &[i16; MC_TAPS]) -> [i32; N] {
        let mut acc = [0i32; N];
        for (k, &c) in f.iter().enumerate() {
            let s = &src[k * stride..k * stride + 2 * N];
            for x in 0..N {
                acc[x] += i32::from(c) * i32::from(px(s, x));
            }
        }
        acc
    }

    /// `mid` halkası üzerinde `N` çıktılık dikey toplam.
    #[inline(always)]
    fn ara_dikey<const N: usize>(
        mid: &[[i16; MC_MAX_W]; MID_RING],
        y: usize,
        x0: usize,
        f: &[i16; MC_TAPS],
    ) -> [i32; N] {
        let mut acc = [0i32; N];
        for (k, &c) in f.iter().enumerate() {
            let r = &mid[(y + k) & (MID_RING - 1)][x0..x0 + N];
            for x in 0..N {
                acc[x] += i32::from(c) * i32::from(r[x]);
            }
        }
        acc
    }

    /// `mid` halkasının `row` satırı: `(toplam + yuv) >> kay`.
    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    fn ara_satir<const N: usize, const M: usize>(
        mid: &mut [[i16; MC_MAX_W]; MID_RING],
        row: usize,
        src: &[u8],
        stride: usize,
        w: usize,
        f: &[i16; MC_TAPS],
        yuv: i32,
        kay: u32,
    ) {
        let s = &src[row * stride..];
        let m = &mut mid[row & (MID_RING - 1)];
        for x0 in (0..w).step_by(N) {
            let a = yatay::<N, M>(&s[2 * x0..], f);
            let o = &mut m[x0..x0 + N];
            for x in 0..N {
                o[x] = ((a[x] + yuv) >> kay) as i16;
            }
        }
    }

    fn genislet(f: &[i8; MC_TAPS]) -> [i16; MC_TAPS] {
        f.map(i16::from)
    }

    #[inline(always)]
    fn yaz(d: &mut [u8], x: usize, v: i32) {
        d[2 * x..2 * x + 2].copy_from_slice(&(v as u16).to_ne_bytes());
    }

    type Suzgec<'a> = (Option<&'a [i8; MC_TAPS]>, Option<&'a [i8; MC_TAPS]>);

    /// `put_8tap` 10/12 bpc; çağıran boyut ve dilim sınırlarını denetlemiştir. `false`:
    /// genişlik desteklenmiyor (2, 4 ya da 8'in katı değil), genel gövde kullanılır.
    #[allow(clippy::too_many_arguments)]
    #[inline(never)]
    pub(super) fn put(
        dst: &mut [u8],
        dst_stride: usize,
        src: &[u8],
        src_stride: usize,
        (w, h): (usize, usize),
        f: Suzgec<'_>,
        ib: u32,
        max: i32,
    ) -> bool {
        match w {
            2 => put_n::<2, 9>(dst, dst_stride, src, src_stride, (w, h), f, ib, max),
            4 => put_n::<4, 11>(dst, dst_stride, src, src_stride, (w, h), f, ib, max),
            8 => put_n::<8, 15>(dst, dst_stride, src, src_stride, (w, h), f, ib, max),
            _ if w.is_multiple_of(16) => {
                put_n::<16, 23>(dst, dst_stride, src, src_stride, (w, h), f, ib, max);
            }
            _ => return false,
        }
        true
    }

    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    fn put_n<const N: usize, const M: usize>(
        dst: &mut [u8],
        dst_stride: usize,
        src: &[u8],
        src_stride: usize,
        (w, h): (usize, usize),
        (fh, fv): Suzgec<'_>,
        ib: u32,
        max: i32,
    ) {
        let kay_ara = 6 - ib;
        let yuv_ara = (1i32 << kay_ara) >> 1;
        match (fh, fv) {
            (Some(fh), Some(fv)) => {
                let (fh, fv) = (genislet(fh), genislet(fv));
                let kay = 6 + ib;
                let yuv = (1i32 << kay) >> 1;
                let mut mid = [[0i16; MC_MAX_W]; MID_RING];
                for row in 0..MID_RING {
                    ara_satir::<N, M>(&mut mid, row, src, src_stride, w, &fh, yuv_ara, kay_ara);
                }
                for y in 0..h {
                    let d = &mut dst[y * dst_stride..];
                    for x0 in (0..w).step_by(N) {
                        let a = ara_dikey::<N>(&mid, y, x0, &fv);
                        let o = &mut d[2 * x0..2 * (x0 + N)];
                        for x in 0..N {
                            yaz(o, x, ((a[x] + yuv) >> kay).clamp(0, max));
                        }
                    }
                    if y + MID_RING < h + 7 {
                        ara_satir::<N, M>(
                            &mut mid,
                            y + MID_RING,
                            src,
                            src_stride,
                            w,
                            &fh,
                            yuv_ara,
                            kay_ara,
                        );
                    }
                }
            }
            (Some(fh), None) => {
                let fh = genislet(fh);
                let yuv = 32 + yuv_ara;
                for y in 0..h {
                    let s = &src[(y + 3) * src_stride..];
                    let d = &mut dst[y * dst_stride..];
                    for x0 in (0..w).step_by(N) {
                        let a = yatay::<N, M>(&s[2 * x0..], &fh);
                        let o = &mut d[2 * x0..2 * (x0 + N)];
                        for x in 0..N {
                            yaz(o, x, ((a[x] + yuv) >> 6).clamp(0, max));
                        }
                    }
                }
            }
            (None, Some(fv)) => {
                let fv = genislet(fv);
                for y in 0..h {
                    let s = &src[y * src_stride + 6..];
                    let d = &mut dst[y * dst_stride..];
                    for x0 in (0..w).step_by(N) {
                        let a = dikey::<N>(&s[2 * x0..], src_stride, &fv);
                        let o = &mut d[2 * x0..2 * (x0 + N)];
                        for x in 0..N {
                            yaz(o, x, ((a[x] + 32) >> 6).clamp(0, max));
                        }
                    }
                }
            }
            (None, None) => {
                for y in 0..h {
                    let s = (y + 3) * src_stride + 6;
                    let d = y * dst_stride;
                    dst[d..d + 2 * w].copy_from_slice(&src[s..s + 2 * w]);
                }
            }
        }
    }

    /// `prep_8tap` 10/12 bpc; `false`: genişlik desteklenmiyor.
    #[inline(never)]
    pub(super) fn prep(
        tmp: &mut [i16],
        src: &[u8],
        src_stride: usize,
        (w, h): (usize, usize),
        f: Suzgec<'_>,
        ib: u32,
    ) -> bool {
        match w {
            2 => prep_n::<2, 9>(tmp, src, src_stride, (w, h), f, ib),
            4 => prep_n::<4, 11>(tmp, src, src_stride, (w, h), f, ib),
            8 => prep_n::<8, 15>(tmp, src, src_stride, (w, h), f, ib),
            _ if w.is_multiple_of(16) => prep_n::<16, 23>(tmp, src, src_stride, (w, h), f, ib),
            _ => return false,
        }
        true
    }

    #[inline(always)]
    fn prep_n<const N: usize, const M: usize>(
        tmp: &mut [i16],
        src: &[u8],
        src_stride: usize,
        (w, h): (usize, usize),
        (fh, fv): Suzgec<'_>,
        ib: u32,
    ) {
        const BIAS: i32 = 8192;
        let kay_ara = 6 - ib;
        let yuv_ara = (1i32 << kay_ara) >> 1;
        let tmp = &mut tmp[..w * h];
        match (fh, fv) {
            (Some(fh), Some(fv)) => {
                let (fh, fv) = (genislet(fh), genislet(fv));
                let mut mid = [[0i16; MC_MAX_W]; MID_RING];
                for row in 0..MID_RING {
                    ara_satir::<N, M>(&mut mid, row, src, src_stride, w, &fh, yuv_ara, kay_ara);
                }
                for (y, t) in tmp.chunks_exact_mut(w).enumerate() {
                    for x0 in (0..w).step_by(N) {
                        let a = ara_dikey::<N>(&mid, y, x0, &fv);
                        let o = &mut t[x0..x0 + N];
                        for x in 0..N {
                            o[x] = (((a[x] + 32) >> 6) - BIAS) as i16;
                        }
                    }
                    if y + MID_RING < h + 7 {
                        ara_satir::<N, M>(
                            &mut mid,
                            y + MID_RING,
                            src,
                            src_stride,
                            w,
                            &fh,
                            yuv_ara,
                            kay_ara,
                        );
                    }
                }
            }
            (Some(fh), None) => {
                let fh = genislet(fh);
                for (y, t) in tmp.chunks_exact_mut(w).enumerate() {
                    let s = &src[(y + 3) * src_stride..];
                    for x0 in (0..w).step_by(N) {
                        let a = yatay::<N, M>(&s[2 * x0..], &fh);
                        let o = &mut t[x0..x0 + N];
                        for x in 0..N {
                            o[x] = (((a[x] + yuv_ara) >> kay_ara) - BIAS) as i16;
                        }
                    }
                }
            }
            (None, Some(fv)) => {
                let fv = genislet(fv);
                for (y, t) in tmp.chunks_exact_mut(w).enumerate() {
                    let s = &src[y * src_stride + 6..];
                    for x0 in (0..w).step_by(N) {
                        let a = dikey::<N>(&s[2 * x0..], src_stride, &fv);
                        let o = &mut t[x0..x0 + N];
                        for x in 0..N {
                            o[x] = (((a[x] + yuv_ara) >> kay_ara) - BIAS) as i16;
                        }
                    }
                }
            }
            (None, None) => {
                for (y, t) in tmp.chunks_exact_mut(w).enumerate() {
                    let s = &src[(y + 3) * src_stride + 6..][..2 * w];
                    for (x, o) in t.iter_mut().enumerate() {
                        *o = ((i32::from(px(s, x)) << ib) - BIAS) as i16;
                    }
                }
            }
        }
    }
}

/// Geçici `i16` yazımı.
#[inline(always)]
fn store_tmp(tmp: &mut [i16], index: usize, value: i32) {
    tmp[index] = value as i16;
}

const SCALED_STEP_MAX: i32 = 1 << 16;

/// Ölçekli MC `mid` halkasının mantıksal `0..8` satırları (`start` en eski), her biri ilk `w`
/// sütunu: dikey geçişte satır başına bir kez seçilir.
#[inline(always)]
fn halka_satirlari(
    mid: &[[i16; MC_MAX_W]; MID_RING],
    start: usize,
    w: usize,
) -> [&[i16]; MID_RING] {
    core::array::from_fn(|k| &mid[(start + k) % MID_RING][..w])
}

/// `put_8tap_scaled_c` — dav1d `src/mc_tmpl.c:189-244`.
#[allow(clippy::too_many_arguments)]
#[allow(clippy::needless_range_loop)] // x = piksel sütunu (dav1d döngüsü birebir)
fn put_8tap_scaled_bpc<const BPC: u32>(
    dst: &mut [u8],
    dst_stride: usize,
    src: &[u8],
    src_stride: usize,
    w: usize,
    h: usize,
    mx: i32,
    my: i32,
    dx: i32,
    dy: i32,
    filter: Filter2d,
) {
    if w == 0
        || h == 0
        || w > MC_MAX_W
        || h > MC_MAX_H
        || !(0..=1023).contains(&mx)
        || !(0..=1023).contains(&my)
        || !(1..=SCALED_STEP_MAX).contains(&dx)
        || !(1..=SCALED_STEP_MAX).contains(&dy)
    {
        return;
    }
    let ib = intermediate_bits_of(BPC);
    let shift_mid = 6 - ib;
    let rnd_mid = (1i32 << shift_mid) >> 1;
    let shift_vert = 6 + ib;
    let rnd_vert = (1i32 << shift_vert) >> 1;
    let intermediate_rnd = (1i32 << ib) >> 1;
    let max_pixel = (1i32 << BPC) - 1;
    let bpp = bpp_of(BPC);
    let (mx, mut my) = (i64::from(mx), i64::from(my));
    let (dx, dy) = (i64::from(dx), i64::from(dy));
    let max_x = ((mx + (w as i64 - 1) * dx) >> 10) as usize;
    let max_y = ((my + (h as i64 - 1) * dy) >> 10) as usize;
    let dst_ok = (h - 1)
        .checked_mul(dst_stride)
        .and_then(|v| v.checked_add(w * bpp))
        .is_some_and(|need| dst.len() >= need);
    let src_ok = (max_y + 7)
        .checked_mul(src_stride)
        .and_then(|v| (max_x + 8).checked_mul(bpp).and_then(|r| v.checked_add(r)))
        .is_some_and(|need| src.len() >= need);
    if !dst_ok || !src_ok {
        return;
    }
    let mut mid = [[0i16; MC_MAX_W]; MID_RING];
    let mut start = 0usize;
    let mut in_y = -8i64;
    let ht = h_tablo(filter, w);

    for y in 0..h {
        let src_y = my >> 10;
        let fv = v_filter(filter, h, ((my & 0x3ff) >> 6) as u8);
        while in_y < src_y {
            let mut gen_x = mx;
            let mut ioff = 0i64;
            // Yeni satır, eski mantıksal 0'ın (en eski) yerine yazılır
            // (dav1d `mid_ptrs[7] = mid_ptr` döndürmesi).
            let slot = start;
            // Üretim satırı `in_y` → dolgu satırı `in_y + 8` (dav1d
            // `src -= 3*src_stride` sonrası blok satırı `in_y + 5`).
            let base = (in_y + 8) as usize * src_stride;
            for x in 0..w {
                // `h_filter(filter, w, gen_x >> 6)`; tablo döngü dışında seçildi.
                let alt = (gen_x >> 6) as usize;
                let fh = alt.checked_sub(1).map(|i| &MC_SUBPEL_FILTERS[ht][i]);
                let value = match fh {
                    // `FILTER_8TAP(src, ioff, fh, 1)`: tap'ler dolgu sütunu
                    // `ioff .. ioff+7` (blok sütunu `ioff−3 .. ioff+4`).
                    Some(f) => rnd2_shift(
                        filter_h::<BPC>(src, base + ioff as usize * bpp, f),
                        rnd_mid,
                        shift_mid,
                    ),
                    // Filtre yok (alt piksel 0): `src[ioff]` = blok sütunu
                    // `ioff` = dolgu sütunu `ioff + 3`.
                    None => load::<BPC>(src, base + (ioff as usize + 3) * bpp) << ib,
                };
                mid[slot][x] = value as i16;
                gen_x += dx;
                ioff += gen_x >> 10;
                gen_x &= 0x3ff;
            }
            start = (start + 1) % MID_RING;
            in_y += 1;
        }
        // Halka satırları (mantıksal 0..7) satır başına bir kez seçilir; çıkış satırı tek
        // dilimle yazılır (piksel başına dizin denetimi yok; S1'de döngü vektörleşebilir).
        let r = halka_satirlari(&mid, start, w);
        let d = &mut dst[y * dst_stride..][..w * bpp];
        match fv {
            Some(f) => {
                let degerler = (0..w).map(|x| {
                    let mut sum = 0i32;
                    for (&coef, satir) in f.iter().zip(&r) {
                        sum = sum.wrapping_add(i32::from(coef).wrapping_mul(i32::from(satir[x])));
                    }
                    iclip_pixel(rnd2_shift(sum, rnd_vert, shift_vert), max_pixel)
                });
                satir_yaz::<BPC>(d, degerler);
            }
            None => {
                let degerler = r[3].iter().map(|&m| {
                    iclip_pixel(
                        (i32::from(m).wrapping_add(intermediate_rnd)) >> ib,
                        max_pixel,
                    )
                });
                satir_yaz::<BPC>(d, degerler);
            }
        }
        my += dy;
    }
}

/// `prep_8tap_scaled_c` — dav1d `src/mc_tmpl.c:307-358`.
#[allow(clippy::too_many_arguments)]
#[allow(clippy::needless_range_loop)] // x = piksel sütunu (dav1d döngüsü birebir)
fn prep_8tap_scaled_bpc<const BPC: u32>(
    tmp: &mut [i16],
    src: &[u8],
    src_stride: usize,
    w: usize,
    h: usize,
    mx: i32,
    my: i32,
    dx: i32,
    dy: i32,
    filter: Filter2d,
) {
    if w == 0
        || h == 0
        || w > MC_MAX_W
        || h > MC_MAX_H
        || !(0..=1023).contains(&mx)
        || !(0..=1023).contains(&my)
        || !(1..=SCALED_STEP_MAX).contains(&dx)
        || !(1..=SCALED_STEP_MAX).contains(&dy)
        || tmp.len() < w * h
    {
        return;
    }
    let ib = intermediate_bits_of(BPC);
    let shift_mid = 6 - ib;
    let rnd_mid = (1i32 << shift_mid) >> 1;
    let bias = prep_bias_of(BPC);
    let bpp = bpp_of(BPC);
    let (mx, mut my) = (i64::from(mx), i64::from(my));
    let (dx, dy) = (i64::from(dx), i64::from(dy));
    let max_x = ((mx + (w as i64 - 1) * dx) >> 10) as usize;
    let max_y = ((my + (h as i64 - 1) * dy) >> 10) as usize;
    let src_ok = (max_y + 7)
        .checked_mul(src_stride)
        .and_then(|v| (max_x + 8).checked_mul(bpp).and_then(|r| v.checked_add(r)))
        .is_some_and(|need| src.len() >= need);
    if !src_ok {
        return;
    }
    let mut mid = [[0i16; MC_MAX_W]; MID_RING];
    let mut start = 0usize;
    let mut in_y = -8i64;
    let ht = h_tablo(filter, w);

    for y in 0..h {
        let src_y = my >> 10;
        let fv = v_filter(filter, h, ((my & 0x3ff) >> 6) as u8);
        while in_y < src_y {
            let mut gen_x = mx;
            let mut ioff = 0i64;
            let slot = start;
            let base = (in_y + 8) as usize * src_stride;
            for x in 0..w {
                // `h_filter(filter, w, gen_x >> 6)`; tablo döngü dışında seçildi.
                let alt = (gen_x >> 6) as usize;
                let fh = alt.checked_sub(1).map(|i| &MC_SUBPEL_FILTERS[ht][i]);
                let value = match fh {
                    Some(f) => rnd2_shift(
                        filter_h::<BPC>(src, base + ioff as usize * bpp, f),
                        rnd_mid,
                        shift_mid,
                    ),
                    // Filtre yok (alt piksel 0): `src[ioff]` = blok sütunu
                    // `ioff` = dolgu sütunu `ioff + 3`.
                    None => load::<BPC>(src, base + (ioff as usize + 3) * bpp) << ib,
                };
                mid[slot][x] = value as i16;
                gen_x += dx;
                ioff += gen_x >> 10;
                gen_x &= 0x3ff;
            }
            start = (start + 1) % MID_RING;
            in_y += 1;
        }
        // Halka satırları satır başına bir kez seçilir; `tmp` satırı tek dilimle yazılır.
        let r = halka_satirlari(&mid, start, w);
        let t = &mut tmp[y * w..][..w];
        match fv {
            Some(f) => {
                for (x, o) in t.iter_mut().enumerate() {
                    let mut sum = 0i32;
                    for (&coef, satir) in f.iter().zip(&r) {
                        sum = sum.wrapping_add(i32::from(coef).wrapping_mul(i32::from(satir[x])));
                    }
                    *o = rnd2_shift(sum, 32, 6).wrapping_sub(bias) as i16;
                }
            }
            None => {
                for (o, &m) in t.iter_mut().zip(r[3]) {
                    *o = i32::from(m).wrapping_sub(bias) as i16;
                }
            }
        }
        my += dy;
    }
}

/// `FILTER_BILIN_RND(src,x,mxy,stride,sh)` — `16·a + m·(b−a)`, yuvarlanmış.
#[inline(always)]
fn bilin_rnd(a: i32, b: i32, m: i32, shift: u32) -> i32 {
    let v = 16 * a + m * (b - a);
    (v.wrapping_add((1i32 << shift) >> 1)) >> shift
}

/// `put_bilin_c` — dav1d `src/mc_tmpl.c:434-489`.
#[allow(clippy::too_many_arguments)]
fn put_bilin_bpc<const BPC: u32>(
    dst: &mut [u8],
    dst_stride: usize,
    src: &[u8],
    src_stride: usize,
    w: usize,
    h: usize,
    mx: u8,
    my: u8,
) {
    if w == 0 || h == 0 || w > MC_MAX_W || h > MC_MAX_H || mx >= 16 || my >= 16 {
        return;
    }
    let ib = intermediate_bits_of(BPC);
    let intermediate_rnd = (1i32 << ib) >> 1;
    let max_pixel = (1i32 << BPC) - 1;
    let bpp = bpp_of(BPC);
    let last_src_row = if my != 0 { h + 3 } else { h + 2 };
    let row_src_bytes = (if mx != 0 { w + 4 } else { w + 3 }) * bpp;
    let dst_ok = (h - 1)
        .checked_mul(dst_stride)
        .and_then(|v| v.checked_add(w * bpp))
        .is_some_and(|need| dst.len() >= need);
    let src_ok = last_src_row
        .checked_mul(src_stride)
        .and_then(|v| v.checked_add(row_src_bytes))
        .is_some_and(|need| src.len() >= need);
    if !dst_ok || !src_ok {
        return;
    }

    if mx != 0 {
        let mxv = i32::from(mx);
        if my != 0 {
            let myv = i32::from(my);
            // dav1d `int16_t mid[128*129]`: `h+1` ara satır.
            let mut mid = [0i16; (MC_MAX_H + 1) * MC_MAX_W];
            for row in 0..=h {
                let base = (row + 3) * src_stride + 3 * bpp;
                for x in 0..w {
                    let p0 = load::<BPC>(src, base + x * bpp);
                    let p1 = load::<BPC>(src, base + (x + 1) * bpp);
                    mid[row * w + x] = bilin_rnd(p0, p1, mxv, 4 - ib) as i16;
                }
            }
            for y in 0..h {
                let drow = y * dst_stride;
                for x in 0..w {
                    let p0 = i32::from(mid[y * w + x]);
                    let p1 = i32::from(mid[(y + 1) * w + x]);
                    let value = bilin_rnd(p0, p1, myv, 4 + ib);
                    store::<BPC>(dst, drow + x * bpp, iclip_pixel(value, max_pixel));
                }
            }
        } else {
            for y in 0..h {
                let srow = (y + 3) * src_stride + 3 * bpp;
                let drow = y * dst_stride;
                for x in 0..w {
                    let p0 = load::<BPC>(src, srow + x * bpp);
                    let p1 = load::<BPC>(src, srow + (x + 1) * bpp);
                    let px = bilin_rnd(p0, p1, mxv, 4 - ib);
                    let value = (px.wrapping_add(intermediate_rnd)) >> ib;
                    store::<BPC>(dst, drow + x * bpp, iclip_pixel(value, max_pixel));
                }
            }
        }
    } else if my != 0 {
        let myv = i32::from(my);
        for y in 0..h {
            let drow = y * dst_stride;
            for x in 0..w {
                let base = (y + 3) * src_stride + (x + 3) * bpp;
                let p0 = load::<BPC>(src, base);
                let p1 = load::<BPC>(src, base + src_stride);
                let value = bilin_rnd(p0, p1, myv, 4);
                store::<BPC>(dst, drow + x * bpp, iclip_pixel(value, max_pixel));
            }
        }
    } else {
        let row = w * bpp;
        for y in 0..h {
            let s = (y + 3) * src_stride + 3 * bpp;
            let d = y * dst_stride;
            dst[d..d + row].copy_from_slice(&src[s..s + row]);
        }
    }
}

/// `prep_bilin_c` — dav1d `src/mc_tmpl.c:533-586`.
#[allow(clippy::too_many_arguments)]
fn prep_bilin_bpc<const BPC: u32>(
    tmp: &mut [i16],
    src: &[u8],
    src_stride: usize,
    w: usize,
    h: usize,
    mx: u8,
    my: u8,
) {
    if w == 0 || h == 0 || w > MC_MAX_W || h > MC_MAX_H || mx >= 16 || my >= 16 || tmp.len() < w * h
    {
        return;
    }
    let ib = intermediate_bits_of(BPC);
    let bias = prep_bias_of(BPC);
    let bpp = bpp_of(BPC);
    let last_src_row = if my != 0 { h + 3 } else { h + 2 };
    let row_src_bytes = (if mx != 0 { w + 4 } else { w + 3 }) * bpp;
    let src_ok = last_src_row
        .checked_mul(src_stride)
        .and_then(|v| v.checked_add(row_src_bytes))
        .is_some_and(|need| src.len() >= need);
    if !src_ok {
        return;
    }

    if mx != 0 {
        let mxv = i32::from(mx);
        if my != 0 {
            let myv = i32::from(my);
            let mut mid = [0i16; (MC_MAX_H + 1) * MC_MAX_W];
            for row in 0..=h {
                let base = (row + 3) * src_stride + 3 * bpp;
                for x in 0..w {
                    let p0 = load::<BPC>(src, base + x * bpp);
                    let p1 = load::<BPC>(src, base + (x + 1) * bpp);
                    mid[row * w + x] = bilin_rnd(p0, p1, mxv, 4 - ib) as i16;
                }
            }
            for y in 0..h {
                for x in 0..w {
                    let p0 = i32::from(mid[y * w + x]);
                    let p1 = i32::from(mid[(y + 1) * w + x]);
                    let value = bilin_rnd(p0, p1, myv, 4).wrapping_sub(bias);
                    store_tmp(tmp, y * w + x, value);
                }
            }
        } else {
            for y in 0..h {
                let srow = (y + 3) * src_stride + 3 * bpp;
                for x in 0..w {
                    let p0 = load::<BPC>(src, srow + x * bpp);
                    let p1 = load::<BPC>(src, srow + (x + 1) * bpp);
                    let value = bilin_rnd(p0, p1, mxv, 4 - ib).wrapping_sub(bias);
                    store_tmp(tmp, y * w + x, value);
                }
            }
        }
    } else if my != 0 {
        let myv = i32::from(my);
        for y in 0..h {
            for x in 0..w {
                let base = (y + 3) * src_stride + (x + 3) * bpp;
                let p0 = load::<BPC>(src, base);
                let p1 = load::<BPC>(src, base + src_stride);
                let value = bilin_rnd(p0, p1, myv, 4 - ib).wrapping_sub(bias);
                store_tmp(tmp, y * w + x, value);
            }
        }
    } else {
        for y in 0..h {
            let srow = (y + 3) * src_stride + 3 * bpp;
            for x in 0..w {
                let p = load::<BPC>(src, srow + x * bpp);
                store_tmp(tmp, y * w + x, (p << ib) - bias);
            }
        }
    }
}

/// `put_bilin_scaled_c` — dav1d `src/mc_tmpl.c:491-531`.
#[allow(clippy::too_many_arguments)]
#[allow(clippy::needless_range_loop)] // x = piksel sütunu (dav1d döngüsü birebir)
fn put_bilin_scaled_bpc<const BPC: u32>(
    dst: &mut [u8],
    dst_stride: usize,
    src: &[u8],
    src_stride: usize,
    w: usize,
    h: usize,
    mx: i32,
    my: i32,
    dx: i32,
    dy: i32,
) {
    if w == 0
        || h == 0
        || w > MC_MAX_W
        || h > MC_MAX_H
        || !(0..=1023).contains(&mx)
        || !(0..=1023).contains(&my)
        || !(1..=SCALED_STEP_MAX).contains(&dx)
        || !(1..=SCALED_STEP_MAX).contains(&dy)
    {
        return;
    }
    let ib = intermediate_bits_of(BPC);
    let max_pixel = (1i32 << BPC) - 1;
    let bpp = bpp_of(BPC);
    let (mx, mut my) = (i64::from(mx), i64::from(my));
    let (dx, dy) = (i64::from(dx), i64::from(dy));
    let max_x = ((mx + (w as i64 - 1) * dx) >> 10) as usize;
    let max_y = ((my + (h as i64 - 1) * dy) >> 10) as usize;
    let dst_ok = (h - 1)
        .checked_mul(dst_stride)
        .and_then(|v| v.checked_add(w * bpp))
        .is_some_and(|need| dst.len() >= need);
    let src_ok = (max_y + 4)
        .checked_mul(src_stride)
        .and_then(|v| (max_x + 5).checked_mul(bpp).and_then(|r| v.checked_add(r)))
        .is_some_and(|need| src.len() >= need);
    if !dst_ok || !src_ok {
        return;
    }
    let mut mid = [[0i16; MC_MAX_W]; 2];
    let mut in_y = -2i64;

    for y in 0..h {
        let src_y = my >> 10;
        let dmy = (my & 0x3ff) as i32;
        while in_y < src_y {
            let slot = (in_y & 1) as usize;
            let mut gen_x = mx;
            let mut ioff = 0i64;
            // Üretim satırı `in_y` → dolgu satırı `in_y + 5` (dav1d bu yolda
            // `src`'yi geri almaz; blok satırı `in_y + 2`).
            let base = (in_y + 5) as usize * src_stride + 3 * bpp;
            for x in 0..w {
                let p0 = load::<BPC>(src, base + ioff as usize * bpp);
                let p1 = load::<BPC>(src, base + (ioff as usize + 1) * bpp);
                mid[slot][x] = bilin_rnd(p0, p1, (gen_x >> 6) as i32, 4 - ib) as i16;
                gen_x += dx;
                ioff += gen_x >> 10;
                gen_x &= 0x3ff;
            }
            in_y += 1;
        }
        let drow = y * dst_stride;
        for x in 0..w {
            let p0 = i32::from(mid[(src_y & 1) as usize][x]);
            let p1 = i32::from(mid[((src_y + 1) & 1) as usize][x]);
            let value = bilin_rnd(p0, p1, dmy >> 6, 4 + ib);
            store::<BPC>(dst, drow + x * bpp, iclip_pixel(value, max_pixel));
        }
        my += dy;
    }
}

/// `prep_bilin_scaled_c` — dav1d `src/mc_tmpl.c:588-626`.
#[allow(clippy::too_many_arguments)]
#[allow(clippy::needless_range_loop)] // x = piksel sütunu (dav1d döngüsü birebir)
fn prep_bilin_scaled_bpc<const BPC: u32>(
    tmp: &mut [i16],
    src: &[u8],
    src_stride: usize,
    w: usize,
    h: usize,
    mx: i32,
    my: i32,
    dx: i32,
    dy: i32,
) {
    if w == 0
        || h == 0
        || w > MC_MAX_W
        || h > MC_MAX_H
        || !(0..=1023).contains(&mx)
        || !(0..=1023).contains(&my)
        || !(1..=SCALED_STEP_MAX).contains(&dx)
        || !(1..=SCALED_STEP_MAX).contains(&dy)
        || tmp.len() < w * h
    {
        return;
    }
    let ib = intermediate_bits_of(BPC);
    let bias = prep_bias_of(BPC);
    let bpp = bpp_of(BPC);
    let (mx, mut my) = (i64::from(mx), i64::from(my));
    let (dx, dy) = (i64::from(dx), i64::from(dy));
    let max_x = ((mx + (w as i64 - 1) * dx) >> 10) as usize;
    let max_y = ((my + (h as i64 - 1) * dy) >> 10) as usize;
    let src_ok = (max_y + 4)
        .checked_mul(src_stride)
        .and_then(|v| (max_x + 5).checked_mul(bpp).and_then(|r| v.checked_add(r)))
        .is_some_and(|need| src.len() >= need);
    if !src_ok {
        return;
    }
    let mut mid = [[0i16; MC_MAX_W]; 2];
    let mut in_y = -2i64;

    for y in 0..h {
        let src_y = my >> 10;
        let dmy = (my & 0x3ff) as i32;
        while in_y < src_y {
            let slot = (in_y & 1) as usize;
            let mut gen_x = mx;
            let mut ioff = 0i64;
            let base = (in_y + 5) as usize * src_stride + 3 * bpp;
            for x in 0..w {
                let p0 = load::<BPC>(src, base + ioff as usize * bpp);
                let p1 = load::<BPC>(src, base + (ioff as usize + 1) * bpp);
                mid[slot][x] = bilin_rnd(p0, p1, (gen_x >> 6) as i32, 4 - ib) as i16;
                gen_x += dx;
                ioff += gen_x >> 10;
                gen_x &= 0x3ff;
            }
            in_y += 1;
        }
        for x in 0..w {
            let p0 = i32::from(mid[(src_y & 1) as usize][x]);
            let p1 = i32::from(mid[((src_y + 1) & 1) as usize][x]);
            let value = bilin_rnd(p0, p1, dmy >> 6, 4).wrapping_sub(bias);
            store_tmp(tmp, y * w + x, value);
        }
        my += dy;
    }
}

/// `avg_c` — dav1d `src/mc_tmpl.c:628-643`.
fn avg_bpc<const BPC: u32>(
    dst: &mut [u8],
    dst_stride: usize,
    tmp1: &[i16],
    tmp2: &[i16],
    w: usize,
    h: usize,
) {
    let bpp = bpp_of(BPC);
    if w == 0
        || h == 0
        || w > MC_MAX_W
        || h > MC_MAX_H
        || tmp1.len() < w * h
        || tmp2.len() < w * h
        || (h - 1)
            .checked_mul(dst_stride)
            .and_then(|v| v.checked_add(w * bpp))
            .is_none_or(|need| dst.len() < need)
    {
        return;
    }
    let ib = intermediate_bits_of(BPC);
    let shift = ib + 1;
    let rnd = (1i32 << ib) + prep_bias_of(BPC) * 2;
    let max_pixel = (1i32 << BPC) - 1;
    let satirlar = tmp1[..w * h]
        .chunks_exact(w)
        .zip(tmp2[..w * h].chunks_exact(w));
    for (y, (t1, t2)) in satirlar.enumerate() {
        let degerler = t1.iter().zip(t2).map(|(&a, &b)| {
            let value = (i32::from(a).wrapping_add(i32::from(b)).wrapping_add(rnd)) >> shift;
            iclip_pixel(value, max_pixel)
        });
        satir_yaz::<BPC>(&mut dst[y * dst_stride..][..w * bpp], degerler);
    }
}

/// `w_avg_c` — dav1d `src/mc_tmpl.c:645-661`.
fn w_avg_bpc<const BPC: u32>(
    dst: &mut [u8],
    dst_stride: usize,
    tmp1: &[i16],
    tmp2: &[i16],
    w: usize,
    h: usize,
    weight: i32,
) {
    let bpp = bpp_of(BPC);
    if w == 0
        || h == 0
        || w > MC_MAX_W
        || h > MC_MAX_H
        || tmp1.len() < w * h
        || tmp2.len() < w * h
        || (h - 1)
            .checked_mul(dst_stride)
            .and_then(|v| v.checked_add(w * bpp))
            .is_none_or(|need| dst.len() < need)
    {
        return;
    }
    let ib = intermediate_bits_of(BPC);
    let shift = ib + 4;
    let rnd = (8i32 << ib) + prep_bias_of(BPC) * 16;
    let max_pixel = (1i32 << BPC) - 1;
    let inverse_weight = 16i32.wrapping_sub(weight);
    let satirlar = tmp1[..w * h]
        .chunks_exact(w)
        .zip(tmp2[..w * h].chunks_exact(w));
    for (y, (t1, t2)) in satirlar.enumerate() {
        let degerler = t1.iter().zip(t2).map(|(&a, &b)| {
            let value = (i32::from(a)
                .wrapping_mul(weight)
                .wrapping_add(i32::from(b).wrapping_mul(inverse_weight))
                .wrapping_add(rnd))
                >> shift;
            iclip_pixel(value, max_pixel)
        });
        satir_yaz::<BPC>(&mut dst[y * dst_stride..][..w * bpp], degerler);
    }
}

/// `mask_c` — dav1d `src/mc_tmpl.c:663-680`.
#[allow(clippy::too_many_arguments)]
fn mask_bpc<const BPC: u32>(
    dst: &mut [u8],
    dst_stride: usize,
    tmp1: &[i16],
    tmp2: &[i16],
    w: usize,
    h: usize,
    mask: &[u8],
) {
    let bpp = bpp_of(BPC);
    if w == 0
        || h == 0
        || w > MC_MAX_W
        || h > MC_MAX_H
        || tmp1.len() < w * h
        || tmp2.len() < w * h
        || mask.len() < w * h
        || (h - 1)
            .checked_mul(dst_stride)
            .and_then(|v| v.checked_add(w * bpp))
            .is_none_or(|need| dst.len() < need)
    {
        return;
    }
    let ib = intermediate_bits_of(BPC);
    let shift = ib + 6;
    let rnd = (32i32 << ib) + prep_bias_of(BPC) * 64;
    let max_pixel = (1i32 << BPC) - 1;
    let satirlar = tmp1[..w * h]
        .chunks_exact(w)
        .zip(tmp2[..w * h].chunks_exact(w))
        .zip(mask[..w * h].chunks_exact(w));
    for (y, ((t1, t2), mr)) in satirlar.enumerate() {
        let degerler = t1.iter().zip(t2).zip(mr).map(|((&a, &b), &m)| {
            let m = i32::from(m);
            let value = (i32::from(a)
                .wrapping_mul(m)
                .wrapping_add(i32::from(b).wrapping_mul(64 - m))
                .wrapping_add(rnd))
                >> shift;
            iclip_pixel(value, max_pixel)
        });
        satir_yaz::<BPC>(&mut dst[y * dst_stride..][..w * bpp], degerler);
    }
}

/// `w_mask_c` — dav1d `src/mc_tmpl.c:724-767`.
///
/// `ss_hor` / `ss_ver`: 4:4:4 → (0,0), 4:2:2 → (1,0), 4:2:0 → (1,1).
/// Maske tamponu **sıfırlanmış** olmalıdır (dav1d çağıranı da öyle verir).
#[allow(clippy::too_many_arguments)]
fn w_mask_bpc<const BPC: u32>(
    dst: &mut [u8],
    dst_stride: usize,
    tmp1: &[i16],
    tmp2: &[i16],
    w: usize,
    h: usize,
    mask: &mut [u8],
    sign: i32,
    ss_hor: bool,
    ss_ver: bool,
) {
    let bpp = bpp_of(BPC);
    if w == 0
        || h == 0
        || w > MC_MAX_W
        || h > MC_MAX_H
        || (!ss_hor && ss_ver)
        || (ss_hor && !w.is_multiple_of(2))
        || (ss_ver && !h.is_multiple_of(2))
    {
        return;
    }
    let mask_need = (w >> usize::from(ss_hor)) * (h >> usize::from(ss_ver));
    if tmp1.len() < w * h
        || tmp2.len() < w * h
        || mask.len() < mask_need
        || (h - 1)
            .checked_mul(dst_stride)
            .and_then(|v| v.checked_add(w * bpp))
            .is_none_or(|need| dst.len() < need)
    {
        return;
    }
    let ib = intermediate_bits_of(BPC);
    let shift = ib + 6;
    let rnd = (32i32 << ib) + prep_bias_of(BPC) * 64;
    let max_pixel = (1i32 << BPC) - 1;
    let mask_sh = BPC + ib - 4;
    let mask_rnd = 1i32 << (mask_sh - 5);
    let mask_row = w >> usize::from(ss_hor);
    let mut mask_off = 0usize;
    let mut rows = h;
    while rows > 0 {
        let y = h - rows;
        let drow = y * dst_stride;
        let mut x = 0;
        while x < w {
            let t1 = i32::from(tmp1[y * w + x]);
            let t2 = i32::from(tmp2[y * w + x]);
            let tmpdiff = t1 - t2;
            let m = (38 + ((tmpdiff.unsigned_abs() as i32 + mask_rnd) >> mask_sh)).min(64);
            let value = (tmpdiff
                .wrapping_mul(m)
                .wrapping_add(t2.wrapping_mul(64))
                .wrapping_add(rnd))
                >> shift;
            store::<BPC>(dst, drow + x * bpp, iclip_pixel(value, max_pixel));

            if ss_hor {
                x += 1;
                let t1b = i32::from(tmp1[y * w + x]);
                let t2b = i32::from(tmp2[y * w + x]);
                let diff_b = t1b - t2b;
                let n = (38 + ((diff_b.unsigned_abs() as i32 + mask_rnd) >> mask_sh)).min(64);
                let value_b = (diff_b
                    .wrapping_mul(n)
                    .wrapping_add(t2b.wrapping_mul(64))
                    .wrapping_add(rnd))
                    >> shift;
                store::<BPC>(dst, drow + x * bpp, iclip_pixel(value_b, max_pixel));

                // dav1d `if (h & ss_ver)` — `ss_ver == 0` iken **her zaman**
                // yanlıştır (h'nin tekliği tek başına yetmez).
                if ss_ver && rows & 1 != 0 {
                    let idx = mask_off + (x >> 1);
                    mask[idx] = ((m + n + i32::from(mask[idx]) + 2).wrapping_sub(sign) >> 2) as u8;
                } else if ss_ver {
                    mask[mask_off + (x >> 1)] = (m + n) as u8;
                } else {
                    mask[mask_off + (x >> 1)] = ((m + n + 1).wrapping_sub(sign) >> 1) as u8;
                }
            } else {
                mask[mask_off + x] = m as u8;
            }
            x += 1;
        }
        if !ss_ver || rows & 1 != 0 {
            mask_off += mask_row;
        }
        rows -= 1;
    }
}

/// `blend_px` — dav1d `src/mc_tmpl.c:682`.
#[inline(always)]
fn blend_px(a: i32, b: i32, m: i32) -> i32 {
    (a * (64 - m) + b * m + 32) >> 6
}

/// `blend_c` — dav1d `src/mc_tmpl.c:683-694`.
#[allow(clippy::too_many_arguments)]
fn blend_bpc<const BPC: u32>(
    dst: &mut [u8],
    dst_stride: usize,
    tmp: &[u8],
    w: usize,
    h: usize,
    mask: &[u8],
) {
    let bpp = bpp_of(BPC);
    if w == 0
        || h == 0
        || w > MC_MAX_W
        || h > MC_MAX_H
        || tmp.len() < w * h * bpp
        || mask.len() < w * h
        || (h - 1)
            .checked_mul(dst_stride)
            .and_then(|v| v.checked_add(w * bpp))
            .is_none_or(|need| dst.len() < need)
    {
        return;
    }
    let satirlar = tmp[..w * h * bpp]
        .chunks_exact(w * bpp)
        .zip(mask[..w * h].chunks_exact(w));
    for (y, (t, mr)) in satirlar.enumerate() {
        let m = mr.iter().map(|&m| i32::from(m));
        satir_harmanla::<BPC>(&mut dst[y * dst_stride..][..w * bpp], t, m);
    }
}

/// `blend_v_c` — dav1d `src/mc_tmpl.c:696-707` (sol `(w·3)>>2` sütun).
#[allow(clippy::too_many_arguments, clippy::needless_range_loop)]
fn blend_v_bpc<const BPC: u32>(dst: &mut [u8], dst_stride: usize, tmp: &[u8], w: usize, h: usize) {
    let bpp = bpp_of(BPC);
    if !(2..=32).contains(&w) || !w.is_power_of_two() || h == 0 || h > MC_MAX_H {
        return;
    }
    let mask = &OBMC_MASKS[w..];
    let cols = (w * 3) >> 2;
    let tmp_need = ((h - 1) * w + cols) * bpp;
    let dst_ok = (h - 1)
        .checked_mul(dst_stride)
        .and_then(|v| v.checked_add(cols * bpp))
        .is_some_and(|need| dst.len() >= need);
    if tmp.len() < tmp_need || !dst_ok {
        return;
    }
    let mask = &mask[..cols];
    for y in 0..h {
        satir_harmanla::<BPC>(
            &mut dst[y * dst_stride..][..cols * bpp],
            &tmp[y * w * bpp..][..cols * bpp],
            mask.iter().map(|&m| i32::from(m)),
        );
    }
}

/// `blend_h_c` — dav1d `src/mc_tmpl.c:709-722` (üst `(h·3)>>2` satır).
#[allow(clippy::too_many_arguments, clippy::needless_range_loop)]
fn blend_h_bpc<const BPC: u32>(dst: &mut [u8], dst_stride: usize, tmp: &[u8], w: usize, h: usize) {
    let bpp = bpp_of(BPC);
    if !(2..=32).contains(&h) || !h.is_power_of_two() || w == 0 || w > MC_MAX_W {
        return;
    }
    let mask = &OBMC_MASKS[h..];
    let rows = (h * 3) >> 2;
    let tmp_need = rows * w * bpp;
    let dst_ok = (rows - 1)
        .checked_mul(dst_stride)
        .and_then(|v| v.checked_add(w * bpp))
        .is_some_and(|need| dst.len() >= need);
    if tmp.len() < tmp_need || !dst_ok {
        return;
    }
    for (y, t) in tmp[..rows * w * bpp].chunks_exact(w * bpp).enumerate() {
        let m = core::iter::repeat(i32::from(mask[y]));
        satir_harmanla::<BPC>(&mut dst[y * dst_stride..][..w * bpp], t, m);
    }
}

/// Warp yatay geçişi — dav1d `src/mc_tmpl.c:808-816` (`FILTER_WARP_RND`, `mc_tmpl.c:785-794`):
/// `mid` 15 × 8, dolgu satırı `y` (blok satırı `y − 3`), tap'ler dolgu sütunu `x..x + 7`.
///
/// MCB: satır başına 15 piksellik pencere bir kez dilimlenir; her pikselin tap penceresi bu
/// sabit boylu dilimin içindedir (tap başına dizin denetimi yok). Çağıran `src`'nin
/// `14·src_stride + 15·bpp` bayt olduğunu doğrulamıştır.
#[inline(always)]
fn warp_yatay<const BPC: u32>(
    mid: &mut [i16; 15 * 8],
    src: &[u8],
    src_stride: usize,
    abcd: &[i16; 4],
    mut mx: i32,
    shift: u32,
) {
    let bpp = bpp_of(BPC);
    let rnd = (1i32 << shift) >> 1;
    for (y, m) in mid.as_chunks_mut::<8>().0.iter_mut().enumerate() {
        let satir = &src[y * src_stride..][..15 * bpp];
        let mut tmx = mx;
        for (x, o) in m.iter_mut().enumerate() {
            let f = &MC_WARP_FILTER[warp_filter_index(tmx)];
            let mut sum = 0i32;
            if BPC == 8 {
                for (&c, &p) in f.iter().zip(&satir[x..x + 8]) {
                    sum = sum.wrapping_add(i32::from(c).wrapping_mul(i32::from(p)));
                }
            } else {
                for (&c, p) in f.iter().zip(satir[2 * x..2 * x + 16].as_chunks::<2>().0) {
                    let p = i32::from(u16::from_ne_bytes(*p));
                    sum = sum.wrapping_add(i32::from(c).wrapping_mul(p));
                }
            }
            *o = (sum.wrapping_add(rnd) >> shift) as i16;
            tmx = tmx.wrapping_add(i32::from(abcd[0]));
        }
        mx = mx.wrapping_add(i32::from(abcd[1]));
    }
}

/// `FILTER_WARP_RND(mid_ptr, x, F, 8, sh)` — `i16` ara satırlarda dikey.
#[inline(always)]
fn warp_filter_v(mid: &[i16; 15 * 8], row: usize, x: usize, f: &[i8; 8], shift: u32) -> i32 {
    let mut sum = 0i32;
    for (k, &coef) in f.iter().enumerate() {
        sum = sum.wrapping_add(i32::from(coef).wrapping_mul(i32::from(mid[(row + k) * 8 + x])));
    }
    (sum.wrapping_add((1i32 << shift) >> 1)) >> shift
}

/// Warp filtre indeksi: `64 + ((tmx + 512) >> 10)`, `[0, 192]` sözleşmesi.
#[inline(always)]
fn warp_filter_index(tmx: i32) -> usize {
    let idx = 64 + ((i64::from(tmx) + 512) >> 10);
    idx.clamp(0, N_WARP_FILTERS as i64 - 1) as usize
}

/// `warp_affine_8x8_c` — dav1d `src/mc_tmpl.c:799-832`.
#[allow(clippy::too_many_arguments)]
fn warp8x8_bpc<const BPC: u32>(
    dst: &mut [u8],
    dst_stride: usize,
    src: &[u8],
    src_stride: usize,
    abcd: &[i16; 4],
    mx: i32,
    my: i32,
) {
    let bpp = bpp_of(BPC);
    let dst_ok = 7usize
        .checked_mul(dst_stride)
        .and_then(|v| v.checked_add(8 * bpp))
        .is_some_and(|need| dst.len() >= need);
    let src_ok = 14usize
        .checked_mul(src_stride)
        .and_then(|v| v.checked_add(15 * bpp))
        .is_some_and(|need| src.len() >= need);
    if !dst_ok || !src_ok {
        return;
    }
    let ib = intermediate_bits_of(BPC);
    let max_pixel = (1i32 << BPC) - 1;
    let mut mid = [0i16; 15 * 8];
    warp_yatay::<BPC>(&mut mid, src, src_stride, abcd, mx, 7 - ib);
    let mut my = my;
    for y in 0..8 {
        let mut tmy = my;
        let degerler = (0..8).map(|x| {
            let f = &MC_WARP_FILTER[warp_filter_index(tmy)];
            tmy = tmy.wrapping_add(i32::from(abcd[2]));
            iclip_pixel(warp_filter_v(&mid, y, x, f, 7 + ib), max_pixel)
        });
        satir_yaz::<BPC>(&mut dst[y * dst_stride..][..8 * bpp], degerler);
        my = my.wrapping_add(i32::from(abcd[3]));
    }
}

/// `warp_affine_8x8t_c` — dav1d `src/mc_tmpl.c:834-866`.
#[allow(clippy::too_many_arguments)]
fn warp8x8t_bpc<const BPC: u32>(
    tmp: &mut [i16],
    tmp_stride: usize,
    src: &[u8],
    src_stride: usize,
    abcd: &[i16; 4],
    mx: i32,
    my: i32,
) {
    let bpp = bpp_of(BPC);
    let tmp_ok = 7usize
        .checked_mul(tmp_stride)
        .and_then(|v| v.checked_add(8))
        .is_some_and(|need| tmp.len() >= need);
    let src_ok = 14usize
        .checked_mul(src_stride)
        .and_then(|v| v.checked_add(15 * bpp))
        .is_some_and(|need| src.len() >= need);
    if !tmp_ok || !src_ok {
        return;
    }
    let ib = intermediate_bits_of(BPC);
    let bias = prep_bias_of(BPC);
    let mut mid = [0i16; 15 * 8];
    warp_yatay::<BPC>(&mut mid, src, src_stride, abcd, mx, 7 - ib);
    let mut my = my;
    for y in 0..8 {
        let mut tmy = my;
        for x in 0..8 {
            let f = &MC_WARP_FILTER[warp_filter_index(tmy)];
            let value = warp_filter_v(&mid, y, x, f, 7).wrapping_sub(bias);
            store_tmp(tmp, y * tmp_stride + x, value);
            tmy = tmy.wrapping_add(i32::from(abcd[2]));
        }
        my = my.wrapping_add(i32::from(abcd[3]));
    }
}

/// `emu_edge_c` — dav1d `src/mc_tmpl.c:868-916`.
///
/// **Kaynak sözleşmesi farklıdır:** `src` referans düzleminin sol üstüdür
/// (dolgu hücresi değil); `(x, y)` bloğun düzlemdeki konumudur ve negatif
/// olabilir. Okuma penceresi
/// `iclip(y,0,ih−1) .. +center_h` × `iclip(x,0,iw−1) .. +center_w`'dir;
/// bu pencerenin dışına **okunmaz** (test (b)).
#[allow(clippy::too_many_arguments)]
fn emu_edge_bpc<const BPC: u32>(
    bw: usize,
    bh: usize,
    iw: usize,
    ih: usize,
    x: i32,
    y: i32,
    dst: &mut [u8],
    dst_stride: usize,
    src: &[u8],
    src_stride: usize,
) {
    let bpp = bpp_of(BPC);
    let sinir = 1..=65_536usize;
    if !(sinir.contains(&bw) && sinir.contains(&bh) && sinir.contains(&iw) && sinir.contains(&ih)) {
        return;
    }
    let [bw_i, bh_i, iw_i, ih_i] = [bw, bh, iw, ih].map(|v| v as i64);
    let (x64, y64) = (i64::from(x), i64::from(y));
    let left_ext = (-x64).clamp(0, bw_i - 1) as usize;
    let right_ext = (x64 + bw_i - iw_i).clamp(0, bw_i - 1) as usize;
    debug_assert!(left_ext + right_ext < bw);
    let top_ext = (-y64).clamp(0, bh_i - 1) as usize;
    let bottom_ext = (y64 + bh_i - ih_i).clamp(0, bh_i - 1) as usize;
    debug_assert!(top_ext + bottom_ext < bh);
    if left_ext + right_ext >= bw || top_ext + bottom_ext >= bh || dst_stride < bw * bpp {
        return;
    }

    let center_w = bw - left_ext - right_ext;
    let center_h = bh - top_ext - bottom_ext;
    let cx = x64.clamp(0, iw_i - 1) as usize;
    let cy = y64.clamp(0, ih_i - 1) as usize;
    let Some(dst_need) = (bh - 1)
        .checked_mul(dst_stride)
        .and_then(|v| v.checked_add(bw * bpp))
    else {
        return;
    };
    let Some(src_need) = (cy + center_h - 1)
        .checked_mul(src_stride)
        .and_then(|v| v.checked_add((cx + center_w) * bpp))
    else {
        return;
    };
    if dst.len() < dst_need || src.len() < src_need {
        return;
    }
    // `ref += iclip(y,0,ih-1)*stride + iclip(x,0,iw-1)`.
    let ref_row = cy * src_stride + cx * bpp;
    for row in 0..center_h {
        let s = ref_row + row * src_stride;
        let d = (top_ext + row) * dst_stride;
        dst[d + left_ext * bpp..d + (left_ext + center_w) * bpp]
            .copy_from_slice(&src[s..s + center_w * bpp]);
        // Sol kenar: `pixel_set(blk, blk[left_ext], left_ext)`.
        let mut edge_left = [0u8; 2];
        edge_left[..bpp].copy_from_slice(&dst[d + left_ext * bpp..d + (left_ext + 1) * bpp]);
        for k in 0..left_ext {
            dst[d + k * bpp..d + (k + 1) * bpp].copy_from_slice(&edge_left[..bpp]);
        }
        // Sağ kenar: `pixel_set(blk + left_ext + center_w, blk[...−1], right_ext)`.
        let mut edge_right = [0u8; 2];
        let r_src = d + (left_ext + center_w - 1) * bpp;
        edge_right[..bpp].copy_from_slice(&dst[r_src..r_src + bpp]);
        for k in 0..right_ext {
            let r_dst = d + (left_ext + center_w + k) * bpp;
            dst[r_dst..r_dst + bpp].copy_from_slice(&edge_right[..bpp]);
        }
    }
    let row_bytes = bw * bpp;
    // Üst: görünür bloğun ilk satırını `top_ext` kez kopyala.
    let first_vis = top_ext * dst_stride;
    for row in 0..top_ext {
        let d = row * dst_stride;
        dst.copy_within(first_vis..first_vis + row_bytes, d);
    }
    // Alt: son görünür satırı `bottom_ext` kez kopyala.
    let last = (top_ext + center_h - 1) * dst_stride;
    for row in 0..bottom_ext {
        let d = (top_ext + center_h + row) * dst_stride;
        dst.copy_within(last..last + row_bytes, d);
    }
}

// ---------------------------------------------------------------------------
// Bit derinliğine göre ince sarmalayıcılar (dav1d `bitfn` deseni).
// ---------------------------------------------------------------------------

/// F3c: giriş `BPC` ile monomorftur; çağrı başına bit derinliği seçimi yoktur.
/// `bit_depth` parametresi imzada kalır (ADR-0003 §2.2) ve yalnız yuva ile
/// çağıranın uyumu `debug_assert` ile denetlenir.
macro_rules! bpc_dispatch {
    ($bit_depth:expr, $bitdepth_max:expr, $f:ident $(, $arg:expr)*) => {{
        if $bit_depth.bits() != BPC || u32::from($bitdepth_max) != (1u32 << BPC) - 1 {
            return;
        }
        $f::<BPC>($($arg),*)
    }};
}

/// `put_8tap` — dav1d `put_8tap_*_c` (10 filtre birleşimi).
#[allow(clippy::too_many_arguments)]
pub fn put_8tap<const BPC: u32>(
    dst: &mut [u8],
    dst_stride: usize,
    src: &[u8],
    src_stride: usize,
    w: usize,
    h: usize,
    mx: u8,
    my: u8,
    filter: Filter2d,
    bit_depth: BitDepth,
    bitdepth_max: u16,
) {
    bpc_dispatch!(
        bit_depth,
        bitdepth_max,
        put_8tap_bpc,
        dst,
        dst_stride,
        src,
        src_stride,
        w,
        h,
        mx,
        my,
        filter
    );
}

/// `prep_8tap` — dav1d `prep_8tap_*_c`.
#[allow(clippy::too_many_arguments)]
pub fn prep_8tap<const BPC: u32>(
    tmp: &mut [i16],
    src: &[u8],
    src_stride: usize,
    w: usize,
    h: usize,
    mx: u8,
    my: u8,
    filter: Filter2d,
    bit_depth: BitDepth,
    bitdepth_max: u16,
) {
    bpc_dispatch!(
        bit_depth,
        bitdepth_max,
        prep_8tap_bpc,
        tmp,
        src,
        src_stride,
        w,
        h,
        mx,
        my,
        filter
    );
}

/// `put_8tap_scaled` — dav1d `put_8tap_*_scaled_c`.
#[allow(clippy::too_many_arguments)]
pub fn put_8tap_scaled<const BPC: u32>(
    dst: &mut [u8],
    dst_stride: usize,
    src: &[u8],
    src_stride: usize,
    w: usize,
    h: usize,
    mx: i32,
    my: i32,
    dx: i32,
    dy: i32,
    filter: Filter2d,
    bit_depth: BitDepth,
    bitdepth_max: u16,
) {
    bpc_dispatch!(
        bit_depth,
        bitdepth_max,
        put_8tap_scaled_bpc,
        dst,
        dst_stride,
        src,
        src_stride,
        w,
        h,
        mx,
        my,
        dx,
        dy,
        filter
    );
}

/// `prep_8tap_scaled` — dav1d `prep_8tap_*_scaled_c`.
#[allow(clippy::too_many_arguments)]
pub fn prep_8tap_scaled<const BPC: u32>(
    tmp: &mut [i16],
    src: &[u8],
    src_stride: usize,
    w: usize,
    h: usize,
    mx: i32,
    my: i32,
    dx: i32,
    dy: i32,
    filter: Filter2d,
    bit_depth: BitDepth,
    bitdepth_max: u16,
) {
    bpc_dispatch!(
        bit_depth,
        bitdepth_max,
        prep_8tap_scaled_bpc,
        tmp,
        src,
        src_stride,
        w,
        h,
        mx,
        my,
        dx,
        dy,
        filter
    );
}

/// `put_bilin` — dav1d `put_bilin_c`.
#[allow(clippy::too_many_arguments)]
pub fn put_bilin<const BPC: u32>(
    dst: &mut [u8],
    dst_stride: usize,
    src: &[u8],
    src_stride: usize,
    w: usize,
    h: usize,
    mx: u8,
    my: u8,
    bit_depth: BitDepth,
    bitdepth_max: u16,
) {
    bpc_dispatch!(
        bit_depth,
        bitdepth_max,
        put_bilin_bpc,
        dst,
        dst_stride,
        src,
        src_stride,
        w,
        h,
        mx,
        my
    );
}

/// `prep_bilin` — dav1d `prep_bilin_c`.
#[allow(clippy::too_many_arguments)]
pub fn prep_bilin<const BPC: u32>(
    tmp: &mut [i16],
    src: &[u8],
    src_stride: usize,
    w: usize,
    h: usize,
    mx: u8,
    my: u8,
    bit_depth: BitDepth,
    bitdepth_max: u16,
) {
    bpc_dispatch!(
        bit_depth,
        bitdepth_max,
        prep_bilin_bpc,
        tmp,
        src,
        src_stride,
        w,
        h,
        mx,
        my
    );
}

/// `put_bilin_scaled` — dav1d `put_bilin_scaled_c`.
#[allow(clippy::too_many_arguments)]
pub fn put_bilin_scaled<const BPC: u32>(
    dst: &mut [u8],
    dst_stride: usize,
    src: &[u8],
    src_stride: usize,
    w: usize,
    h: usize,
    mx: i32,
    my: i32,
    dx: i32,
    dy: i32,
    bit_depth: BitDepth,
    bitdepth_max: u16,
) {
    bpc_dispatch!(
        bit_depth,
        bitdepth_max,
        put_bilin_scaled_bpc,
        dst,
        dst_stride,
        src,
        src_stride,
        w,
        h,
        mx,
        my,
        dx,
        dy
    );
}

/// `prep_bilin_scaled` — dav1d `prep_bilin_scaled_c`.
#[allow(clippy::too_many_arguments)]
pub fn prep_bilin_scaled<const BPC: u32>(
    tmp: &mut [i16],
    src: &[u8],
    src_stride: usize,
    w: usize,
    h: usize,
    mx: i32,
    my: i32,
    dx: i32,
    dy: i32,
    bit_depth: BitDepth,
    bitdepth_max: u16,
) {
    bpc_dispatch!(
        bit_depth,
        bitdepth_max,
        prep_bilin_scaled_bpc,
        tmp,
        src,
        src_stride,
        w,
        h,
        mx,
        my,
        dx,
        dy
    );
}

/// `avg` — dav1d `avg_c`.
#[allow(clippy::too_many_arguments)]
pub fn avg<const BPC: u32>(
    dst: &mut [u8],
    dst_stride: usize,
    tmp1: &[i16],
    tmp2: &[i16],
    w: usize,
    h: usize,
    bit_depth: BitDepth,
    bitdepth_max: u16,
) {
    bpc_dispatch!(
        bit_depth,
        bitdepth_max,
        avg_bpc,
        dst,
        dst_stride,
        tmp1,
        tmp2,
        w,
        h
    );
}

/// `w_avg` — dav1d `w_avg_c`.
#[allow(clippy::too_many_arguments)]
pub fn w_avg<const BPC: u32>(
    dst: &mut [u8],
    dst_stride: usize,
    tmp1: &[i16],
    tmp2: &[i16],
    w: usize,
    h: usize,
    weight: i32,
    bit_depth: BitDepth,
    bitdepth_max: u16,
) {
    bpc_dispatch!(
        bit_depth,
        bitdepth_max,
        w_avg_bpc,
        dst,
        dst_stride,
        tmp1,
        tmp2,
        w,
        h,
        weight
    );
}

/// `mask` — dav1d `mask_c`.
#[allow(clippy::too_many_arguments)]
pub fn mask<const BPC: u32>(
    dst: &mut [u8],
    dst_stride: usize,
    tmp1: &[i16],
    tmp2: &[i16],
    w: usize,
    h: usize,
    mask: &[u8],
    bit_depth: BitDepth,
    bitdepth_max: u16,
) {
    bpc_dispatch!(
        bit_depth,
        bitdepth_max,
        mask_bpc,
        dst,
        dst_stride,
        tmp1,
        tmp2,
        w,
        h,
        mask
    );
}

/// `w_mask` — dav1d `w_mask_{444,422,420}_c`.
#[allow(clippy::too_many_arguments)]
pub fn w_mask<const BPC: u32>(
    dst: &mut [u8],
    dst_stride: usize,
    tmp1: &[i16],
    tmp2: &[i16],
    w: usize,
    h: usize,
    mask: &mut [u8],
    sign: i32,
    ss_hor: bool,
    ss_ver: bool,
    bit_depth: BitDepth,
    bitdepth_max: u16,
) {
    bpc_dispatch!(
        bit_depth,
        bitdepth_max,
        w_mask_bpc,
        dst,
        dst_stride,
        tmp1,
        tmp2,
        w,
        h,
        mask,
        sign,
        ss_hor,
        ss_ver
    );
}

/// `blend` — dav1d `blend_c`.
#[allow(clippy::too_many_arguments)]
pub fn blend<const BPC: u32>(
    dst: &mut [u8],
    dst_stride: usize,
    tmp: &[u8],
    w: usize,
    h: usize,
    mask: &[u8],
    bit_depth: BitDepth,
    bitdepth_max: u16,
) {
    bpc_dispatch!(
        bit_depth,
        bitdepth_max,
        blend_bpc,
        dst,
        dst_stride,
        tmp,
        w,
        h,
        mask
    );
}

/// `blend_v` — dav1d `blend_v_c` (OBMC dikey kenar).
#[allow(clippy::too_many_arguments)]
pub fn blend_v<const BPC: u32>(
    dst: &mut [u8],
    dst_stride: usize,
    tmp: &[u8],
    w: usize,
    h: usize,
    bit_depth: BitDepth,
    bitdepth_max: u16,
) {
    bpc_dispatch!(
        bit_depth,
        bitdepth_max,
        blend_v_bpc,
        dst,
        dst_stride,
        tmp,
        w,
        h
    );
}

/// `blend_h` — dav1d `blend_h_c` (OBMC yatay kenar).
#[allow(clippy::too_many_arguments)]
pub fn blend_h<const BPC: u32>(
    dst: &mut [u8],
    dst_stride: usize,
    tmp: &[u8],
    w: usize,
    h: usize,
    bit_depth: BitDepth,
    bitdepth_max: u16,
) {
    bpc_dispatch!(
        bit_depth,
        bitdepth_max,
        blend_h_bpc,
        dst,
        dst_stride,
        tmp,
        w,
        h
    );
}

/// `warp8x8` — dav1d `warp_affine_8x8_c`.
#[allow(clippy::too_many_arguments)]
pub fn warp8x8<const BPC: u32>(
    dst: &mut [u8],
    dst_stride: usize,
    src: &[u8],
    src_stride: usize,
    abcd: &[i16; 4],
    mx: i32,
    my: i32,
    bit_depth: BitDepth,
    bitdepth_max: u16,
) {
    bpc_dispatch!(
        bit_depth,
        bitdepth_max,
        warp8x8_bpc,
        dst,
        dst_stride,
        src,
        src_stride,
        abcd,
        mx,
        my
    );
}

/// `warp8x8t` — dav1d `warp_affine_8x8t_c`.
#[allow(clippy::too_many_arguments)]
pub fn warp8x8t<const BPC: u32>(
    tmp: &mut [i16],
    tmp_stride: usize,
    src: &[u8],
    src_stride: usize,
    abcd: &[i16; 4],
    mx: i32,
    my: i32,
    bit_depth: BitDepth,
    bitdepth_max: u16,
) {
    bpc_dispatch!(
        bit_depth,
        bitdepth_max,
        warp8x8t_bpc,
        tmp,
        tmp_stride,
        src,
        src_stride,
        abcd,
        mx,
        my
    );
}

/// `emu_edge` — dav1d `emu_edge_c`.
#[allow(clippy::too_many_arguments)]
pub fn emu_edge<const BPC: u32>(
    bw: usize,
    bh: usize,
    iw: usize,
    ih: usize,
    x: i32,
    y: i32,
    dst: &mut [u8],
    dst_stride: usize,
    src: &[u8],
    src_stride: usize,
    bit_depth: BitDepth,
    bitdepth_max: u16,
) {
    if bit_depth.bits() != BPC || u32::from(bitdepth_max) != (1u32 << BPC) - 1 {
        return;
    }
    emu_edge_bpc::<BPC>(bw, bh, iw, ih, x, y, dst, dst_stride, src, src_stride);
}

/// S15.5 pilotunun giriş noktası — yeni genel skaler çekirdekle **tutarlıdır**.
///
/// `put_8tap_regular` artık [`put_8tap`]'in `FILTER_2D_8TAP_REGULAR` için ince
/// bir sarmalayıcısıdır; davranış (bit-exact) değişmemiştir ve AVX2 yuvası
/// (`crate::dsp::x86::mc`) aynı işlevi kullanmaya devam eder. Sözleşme
/// S15.5'teki gibidir: `src` dolgu hücresinden (satır −3, sütun −3) başlar.
#[allow(clippy::too_many_arguments)]
pub fn put_8tap_regular(
    dst: &mut [u8],
    dst_stride: usize,
    src: &[u8],
    src_stride: usize,
    w: usize,
    h: usize,
    mx: u8,
    my: u8,
    bit_depth: McBitDepth,
) {
    let (bd, max) = (bit_depth.to_bit_depth(), bit_depth.max_pixel() as u16);
    let f = Filter2d::Regular;
    match bit_depth {
        McBitDepth::B8 => put_8tap::<8>(dst, dst_stride, src, src_stride, w, h, mx, my, f, bd, max),
        McBitDepth::B10 => {
            put_8tap::<10>(dst, dst_stride, src, src_stride, w, h, mx, my, f, bd, max)
        }
        McBitDepth::B12 => {
            put_8tap::<12>(dst, dst_stride, src, src_stride, w, h, mx, my, f, bd, max)
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::dsp::mc::{Filter2d, McDsp};
    use crate::frame::BitDepth;

    #[test]
    fn olcekli_mc_adim_ust_siniri() {
        let src = [5u8; 72 * 72];
        let depth = BitDepth::Eight;
        let dsp = McDsp::scalar_for(depth);
        for filter in [Filter2d::Regular, Filter2d::Bilinear] {
            let slot = filter as usize;
            for (dx, dy, expected_dst, expected_tmp) in [
                (65_536, 65_536, [5; 4], [80; 4]),
                (65_537, 65_536, [9; 4], [99; 4]),
                (65_536, 65_537, [9; 4], [99; 4]),
            ] {
                let mut dst = [9u8; 4];
                let mut tmp = [99i16; 4];
                (dsp.mc_scaled[slot])(&mut dst, 2, &src, 72, 2, 2, 0, 0, dx, dy, depth, 255);
                (dsp.mct_scaled[slot])(&mut tmp, &src, 72, 2, 2, 0, 0, dx, dy, depth, 255);
                assert_eq!(dst, expected_dst, "{filter:?}: {dx}x{dy}");
                assert_eq!(tmp, expected_tmp, "{filter:?}: {dx}x{dy}");
            }
        }
    }

    #[test]
    fn w_avg_en_kucuk_agirlikla_sarmali_hesaplanir() {
        let depth = BitDepth::Eight;
        let dsp = McDsp::scalar_for(depth);
        let mut dst = [99u8; 2];
        (dsp.w_avg)(
            &mut dst,
            2,
            &[320, 320],
            &[640, 641],
            2,
            1,
            i32::MIN,
            depth,
            255,
        );
        assert_eq!(dst, [40, 0]);
    }
}

/// 8 bpc `i16` şeritli gövdenin (`sekiz`) bağımsız `i32` başvurusuyla (dav1d `mc_tmpl.c`
/// formülleri, tam `mid` tamponu) bit düzeyinde eşitliği: tüm süzgeç birleşimleri, tüm
/// alt piksel konumları, tüm genişlikler; rastgele ve uç (katsayı işaretine göre 0/255) girdiler.
#[cfg(test)]
mod sekiz_testi {
    use super::{h_filter, prep_8tap_bpc, put_8tap_bpc, v_filter};
    use crate::dsp::mc::Filter2d;
    use alloc::vec;
    use alloc::vec::Vec;

    fn tap(src: &[u8], off: usize, step: usize, f: &[i8; 8]) -> i32 {
        (0..8)
            .map(|k| i32::from(f[k]) * i32::from(src[off + k * step]))
            .sum()
    }

    /// `(put, prep)` başvuru çıktısı.
    #[allow(clippy::too_many_arguments)]
    fn basvuru(
        src: &[u8],
        ss: usize,
        w: usize,
        h: usize,
        mx: u8,
        my: u8,
        filter: Filter2d,
    ) -> (Vec<u8>, Vec<i16>) {
        let fh = h_filter(filter, w, mx);
        let fv = v_filter(filter, h, my);
        let mut put = vec![0u8; w * h];
        let mut prep = vec![0i16; w * h];
        match (fh, fv) {
            (Some(fh), Some(fv)) => {
                let mut mid = vec![0i32; (h + 7) * w];
                for y in 0..h + 7 {
                    for x in 0..w {
                        mid[y * w + x] = (tap(src, y * ss + x, 1, fh) + 2) >> 2;
                    }
                }
                for y in 0..h {
                    for x in 0..w {
                        let s: i32 = (0..8)
                            .map(|k| i32::from(fv[k]) * mid[(y + k) * w + x])
                            .sum();
                        put[y * w + x] = ((s + 512) >> 10).clamp(0, 255) as u8;
                        prep[y * w + x] = ((s + 32) >> 6) as i16;
                    }
                }
            }
            (Some(fh), None) => {
                for y in 0..h {
                    for x in 0..w {
                        let s = tap(src, (y + 3) * ss + x, 1, fh);
                        put[y * w + x] = ((s + 34) >> 6).clamp(0, 255) as u8;
                        prep[y * w + x] = ((s + 2) >> 2) as i16;
                    }
                }
            }
            (None, Some(fv)) => {
                for y in 0..h {
                    for x in 0..w {
                        let s = tap(src, y * ss + x + 3, ss, fv);
                        put[y * w + x] = ((s + 32) >> 6).clamp(0, 255) as u8;
                        prep[y * w + x] = ((s + 2) >> 2) as i16;
                    }
                }
            }
            (None, None) => {
                for y in 0..h {
                    for x in 0..w {
                        let p = src[(y + 3) * ss + x + 3];
                        put[y * w + x] = p;
                        prep[y * w + x] = i16::from(p) << 4;
                    }
                }
            }
        }
        (put, prep)
    }

    #[test]
    fn sekiz_bpc_govdesi_basvuruyla_ayni() {
        let mut tohum = 0x2545_f491_4f6c_dd1du64;
        let mut rast = move || {
            tohum ^= tohum << 13;
            tohum ^= tohum >> 7;
            tohum ^= tohum << 17;
            tohum
        };
        for &(w, h) in &[
            (2, 2),
            (2, 4),
            (2, 8),
            (4, 2),
            (4, 4),
            (4, 16),
            (8, 4),
            (8, 8),
            (8, 32),
            (16, 4),
            (16, 16),
            (32, 8),
            (32, 32),
            (64, 16),
            (128, 128),
            (128, 4),
        ] {
            let ss = w + 7 + (rast() % 5) as usize;
            let n = (h + 7) * ss;
            for filter in Filter2d::ALL {
                if filter == Filter2d::Bilinear {
                    continue;
                }
                // Küçük bloklarda tüm alt piksel konumları; büyüklerde uçlar ve ortalar.
                let konum: &[u8] = if w * h <= 256 {
                    &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]
                } else {
                    &[0, 1, 8, 15]
                };
                for &mx in konum {
                    for &my in konum {
                        // 0: rastgele; 1/2: yatay süzgecin en büyük / en küçük toplamı
                        // (katsayı işaretine göre 255/0 deseni); 3/4: dikey süzgeç için aynısı.
                        let kip = (rast() % 5) as usize;
                        let fh = h_filter(filter, w, mx);
                        let fv = v_filter(filter, h, my);
                        let src: Vec<u8> = (0..n)
                            .map(|i| {
                                let (x, y) = (i % ss, i / ss);
                                let uc = |f: Option<&[i8; 8]>, j: usize, ters: bool| {
                                    let c = f.map_or(0, |f| f[j % 8]);
                                    if (c > 0) != ters { 255 } else { 0 }
                                };
                                match kip {
                                    1 => uc(fh, x, false),
                                    2 => uc(fh, x, true),
                                    3 => uc(fv, y, false),
                                    4 => uc(fv, y, true),
                                    _ => rast() as u8,
                                }
                            })
                            .collect();
                        let (bput, bprep) = basvuru(&src, ss, w, h, mx, my, filter);
                        let mut put = vec![0u8; w * h];
                        put_8tap_bpc::<8>(&mut put, w, &src, ss, w, h, mx, my, filter);
                        assert_eq!(
                            put, bput,
                            "put w={w} h={h} {filter:?} mx={mx} my={my} kip={kip}"
                        );
                        let mut prep = vec![0i16; w * h];
                        prep_8tap_bpc::<8>(&mut prep, &src, ss, w, h, mx, my, filter);
                        assert_eq!(
                            prep, bprep,
                            "prep w={w} h={h} {filter:?} mx={mx} my={my} kip={kip}"
                        );
                    }
                }
            }
        }
    }
}

/// 10/12 bpc gövdesinin (`onalti`) bağımsız `i32` başvurusuyla (dav1d `mc_tmpl.c` formülleri,
/// tam `mid` tamponu) bit düzeyinde eşitliği: tüm süzgeç birleşimleri, alt piksel konumları,
/// genişlikler; rastgele ve uç (katsayı işaretine göre 0 / en büyük piksel) girdiler.
#[cfg(test)]
mod onalti_testi {
    use super::{h_filter, prep_8tap_bpc, put_8tap_bpc, v_filter};
    use crate::dsp::mc::Filter2d;
    use alloc::vec;
    use alloc::vec::Vec;

    fn px(src: &[u16], off: usize) -> i32 {
        i32::from(src[off])
    }

    fn tap(src: &[u16], off: usize, step: usize, f: &[i8; 8]) -> i32 {
        (0..8)
            .map(|k| i32::from(f[k]) * px(src, off + k * step))
            .sum()
    }

    /// `(put, prep)` başvuru çıktısı; `src` piksel dizisi, `ss` piksel cinsinden adım.
    #[allow(clippy::too_many_arguments)]
    fn basvuru(
        bpc: u32,
        src: &[u16],
        ss: usize,
        w: usize,
        h: usize,
        mx: u8,
        my: u8,
        filter: Filter2d,
    ) -> (Vec<u16>, Vec<i16>) {
        let ib = 14 - bpc;
        let max = (1i32 << bpc) - 1;
        let (sm, rm) = (6 - ib, (1i32 << (6 - ib)) >> 1);
        let (sv, rv) = (6 + ib, (1i32 << (6 + ib)) >> 1);
        let fh = h_filter(filter, w, mx);
        let fv = v_filter(filter, h, my);
        let mut put = vec![0u16; w * h];
        let mut prep = vec![0i16; w * h];
        for y in 0..h {
            for x in 0..w {
                let i = y * w + x;
                let (p, q) = match (fh, fv) {
                    (Some(fh), Some(fv)) => {
                        let s: i32 = (0..8)
                            .map(|k| {
                                let m = ((tap(src, (y + k) * ss + x, 1, fh) + rm) >> sm) as i16;
                                i32::from(fv[k]) * i32::from(m)
                            })
                            .sum();
                        (((s + rv) >> sv).clamp(0, max), ((s + 32) >> 6) - 8192)
                    }
                    (Some(fh), None) => {
                        let s = tap(src, (y + 3) * ss + x, 1, fh);
                        (((s + 32 + rm) >> 6).clamp(0, max), ((s + rm) >> sm) - 8192)
                    }
                    (None, Some(fv)) => {
                        let s = tap(src, y * ss + x + 3, ss, fv);
                        (((s + 32) >> 6).clamp(0, max), ((s + rm) >> sm) - 8192)
                    }
                    (None, None) => {
                        let p = px(src, (y + 3) * ss + x + 3);
                        (p, (p << ib) - 8192)
                    }
                };
                put[i] = p as u16;
                prep[i] = q as i16;
            }
        }
        (put, prep)
    }

    fn tara<const BPC: u32>(tohum: u64) {
        let mut tohum = tohum;
        let mut rast = move || {
            tohum ^= tohum << 13;
            tohum ^= tohum >> 7;
            tohum ^= tohum << 17;
            tohum
        };
        let max = (1u16 << BPC) - 1;
        for &(w, h) in &[
            (2, 2),
            (2, 8),
            (4, 4),
            (4, 16),
            (8, 4),
            (8, 32),
            (16, 16),
            (32, 8),
            (64, 16),
            (128, 128),
        ] {
            let ss = w + 7 + (rast() % 5) as usize;
            let n = (h + 7) * ss;
            for filter in Filter2d::ALL {
                if filter == Filter2d::Bilinear {
                    continue;
                }
                let konum: &[u8] = if w * h <= 256 {
                    &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]
                } else {
                    &[0, 1, 8, 15]
                };
                for &mx in konum {
                    for &my in konum {
                        let kip = (rast() % 5) as usize;
                        let fh = h_filter(filter, w, mx);
                        let fv = v_filter(filter, h, my);
                        let src: Vec<u16> = (0..n)
                            .map(|i| {
                                let (x, y) = (i % ss, i / ss);
                                let uc = |f: Option<&[i8; 8]>, j: usize, ters: bool| {
                                    let c = f.map_or(0, |f| f[j % 8]);
                                    if (c > 0) != ters { max } else { 0 }
                                };
                                match kip {
                                    1 => uc(fh, x, false),
                                    2 => uc(fh, x, true),
                                    3 => uc(fv, y, false),
                                    4 => uc(fv, y, true),
                                    _ => (rast() as u16) & max,
                                }
                            })
                            .collect();
                        let bayt: Vec<u8> = src.iter().flat_map(|v| v.to_ne_bytes()).collect();
                        let (bput, bprep) = basvuru(BPC, &src, ss, w, h, mx, my, filter);
                        let mut put = vec![0u8; 2 * w * h];
                        put_8tap_bpc::<BPC>(&mut put, 2 * w, &bayt, 2 * ss, w, h, mx, my, filter);
                        let put: Vec<u16> = put
                            .as_chunks::<2>()
                            .0
                            .iter()
                            .map(|c| u16::from_ne_bytes(*c))
                            .collect();
                        assert_eq!(
                            put, bput,
                            "put {BPC} w={w} h={h} {filter:?} mx={mx} my={my} kip={kip}"
                        );
                        let mut prep = vec![0i16; w * h];
                        prep_8tap_bpc::<BPC>(&mut prep, &bayt, 2 * ss, w, h, mx, my, filter);
                        assert_eq!(
                            prep, bprep,
                            "prep {BPC} w={w} h={h} {filter:?} mx={mx} my={my} kip={kip}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn on_bpc_govdesi_basvuruyla_ayni() {
        tara::<10>(0x9e37_79b9_7f4a_7c15);
    }

    #[test]
    fn oniki_bpc_govdesi_basvuruyla_ayni() {
        tara::<12>(0xd1b5_4a32_d192_ed03);
    }
}
