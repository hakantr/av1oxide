//! `aarch64` NEON (+ 8-bpc DOTPROD) motion compensation çekirdekleri (`F5b` / `P52` — `F5-MC`).
//!
//! ## Kapsam (`docs/dispatch-slot-map-arm64.csv`, `algorithm = mc`)
//!
//! - `neon` (`8 / 10 / 12` bpc, `32 + 32` kayıt = `96` yuva): `mc[0..9]`, `mct[0..9]`
//!   (8-tap regular/smooth/sharp birleşimleri + bilinear), `avg`, `w_avg`, `mask`,
//!   `w_mask[0..2]`, `blend`, `blend_v`, `blend_h`, `warp8x8`, `warp8x8t`, `emu_edge`
//!   (dav1d `src/arm/mc.h:71-124`, `src/arm/64/{mc.S,mc16.S}`).
//! - `neon_dotprod` (`8` bpc, `18` kayıt): `mc[0..8]`, `mct[0..8]` 8-tap birleşimleri;
//!   yatay geçiş `sdot` (`vdotq_s32`) ile: pikseller `p ^ 0x80 = p − 128` işaretli
//!   bayta çevrilir ve toplamaya `128 · Σc = 8192` sapması eklenir (dav1d
//!   `src/arm/64/mc_dotprod.S` yöntemi; asm kopyalanmadı).
//! - dav1d `src/arm/mc.h` ARM64'te `mc_scaled`, `mct_scaled` ve `resize` için NEON
//!   gövdesi **tanımlamaz**; bu yuvalar ARM64'te skaler kalır (parite).
//!
//! ## Bellek sözleşmesi (kopyasız, [`crate::dsp::mc`] ile aynı)
//!
//! `put`/`prep` kaynağı dolgu hücresinden (blok satırı −3, sütunu −3) başlar; giriş
//! [`crate::dsp::mc::simd_sozlesmesi`] / [`crate::dsp::mc::simd16_sozlesmesi`] ile
//! O(1) denetlenir (bölge sonu + [`crate::dsp::mc::MC_KUYRUK`] bayt). Çekirdekler 8
//! sütunluk şeritler hâlinde çalışır; dar bloklarda (`w < 8`) yüklemeler bölgenin en
//! çok 16 bayt ötesine (kuyruk) uzanır, saklamalar yalnız `w` pikseldir (yerel dizi +
//! dilim kopyası). Bütün erişimler dilim/dizi denetimlidir: sözleşme dışı bir okuma
//! paniğe yol açar, bellek dışına erişim olmaz. Sözleşme dışı girdi skaler gövdeye
//! devreder ve [`crate::dsp::mc::skaler_devir_sayisi`] ile sayılır.
//!
//! ## Aritmetik (SMD-01/SMD-02; dav1d `src/mc_tmpl.c`)
//!
//! - 8 bpc yatay/dikey 8-tap toplamı `i16`'ya sığar: `Σc = 64`, pozitif katsayı
//!   toplamı en çok 92 → `255 · 92 = 23 460`, negatif en çok `−7 140` (birim testi
//!   `sekiz_bpc_i16_toplam_siniri`). Ara (`mid`) değer `(Σ + 2) >> 2` (`srshr #2`),
//!   dikey geçiş `i32` (`smull`/`smlal`).
//! - 10/12 bpc yatay toplamı `i32`; `mid = (Σ + r) >> (BPC − 8)` `i16`'ya sığar.
//! - Yuvarlamalı kaydırmalar `srshl`/`srshr`/`sqrshrun` ile **taşmasız** yapılır;
//!   kırpma `sqxtun` + `umin` (`iclip_pixel`) ile. Bileşik işlevler (`avg`, `w_avg`,
//!   `mask`, `w_mask`) her bit derinliğinde `i32` ara genişlikle çalışır.
//!
//! `%100 #![forbid(unsafe_code)]`: `#[target_feature]` gövdelerine giriş yalnız
//! [`super::giris`] köprüleri üzerinden ve yalnız [`NeonToken`] / [`DotprodToken`]
//! ile alınan işlev işaretçileriyle olur.

#![forbid(unsafe_code)]
#![allow(clippy::too_many_arguments)]

use core::arch::aarch64::*;

use crate::cpu::{DotprodToken, NeonToken};
use crate::dsp::arm::giris::{self, store_i16x8};
use crate::dsp::arm::mem::{load_i16x8, load_u8x8, load_u8x16, store_u8x8, store_u8x16};
use crate::dsp::mc::{
    AvgFn, BlendDirFn, BlendFn, EmuEdgeFn, Filter2d, MaskFn, McDsp, McPrepFn, McPutFn, WAvgFn,
    WMaskFn, Warp8x8Fn, Warp8x8tFn, bilesik_sozlesmesi, bilesik16_sozlesmesi, karisim_sozlesmesi,
    karisim16_sozlesmesi, kenar_sozlesmesi, kenar16_sozlesmesi, simd_sozlesmesi, simd16_sozlesmesi,
    skaler_devri_say, warp_sozlesmesi, warp16_sozlesmesi,
};
use crate::dsp::mc_tables::{MC_SUBPEL_FILTERS, MC_WARP_FILTER, N_WARP_FILTERS, OBMC_MASKS};
use crate::frame::BitDepth;

/// `s[at .. at + N]` sabit boyutlu dizi referansı; aşımda panik ([`crate::dsp::arm::mem`]
/// biçimiyle aynı anlam). Sınır tek karşılaştırmayla yazılır: `len >= N` dilim döngüde
/// değişmediğinde bir kez kalır, erişim başına yalnız `at <= len - N` denetlenir
/// (`s[at..]` ve `first_chunk` denetimleri bundan türer ve düşer). Güvenliği ikinci
/// denetim (`first_chunk`) taşır; ilki yalnız kod üretimi ipucudur (ARM6 S1b: put v 4x4
/// döngüsü 48 → 34 instr, `len >= N` döngü dışında).
#[inline(always)]
#[must_use]
fn chunk<T, const N: usize>(s: &[T], at: usize) -> &[T; N] {
    match s.len().checked_sub(N) {
        Some(son) if at <= son => {}
        _ => yukleme_siniri(),
    }
    s[at..]
        .first_chunk::<N>()
        .unwrap_or_else(|| yukleme_siniri())
}

/// [`chunk`]'ın değiştirilebilir eşi.
#[inline(always)]
#[must_use]
fn chunk_mut<T, const N: usize>(s: &mut [T], at: usize) -> &mut [T; N] {
    match s.len().checked_sub(N) {
        Some(son) if at <= son => {}
        _ => saklama_siniri(),
    }
    s[at..]
        .first_chunk_mut::<N>()
        .unwrap_or_else(|| saklama_siniri())
}

#[cold]
#[inline(never)]
fn yukleme_siniri() -> ! {
    panic!("ARM64 NEON yüklemesi dilim sınırını aşıyor")
}

#[cold]
#[inline(never)]
fn saklama_siniri() -> ! {
    panic!("ARM64 NEON saklaması dilim sınırını aşıyor")
}

/// Bilinear yuvasının filtre dizini (`FILTER_2D_BILINEAR`).
pub(super) const BILIN: usize = 9;

/// `mc[fi]` / `mct[fi]` dizini → [`Filter2d`].
const fn filtre(fi: usize) -> Filter2d {
    match Filter2d::from_index(fi) {
        Some(f) => f,
        None => Filter2d::Bilinear,
    }
}

/// Dikey katsayılar tek `int16x8` yazmaçta: 8 baytlık `i8` satırı tek yükleme + `sxtl`
/// (öğe öğe skaler çıkarma ve 8 ayrı yazmaç yok).
#[target_feature(enable = "neon")]
#[inline]
fn katsayi_v(tablo: usize, boyut: usize, m: u8) -> int16x8_t {
    satir_katsayi(suzgec_satiri(tablo, boyut, m))
}

/// dav1d `GET_H_FILTER` / `GET_V_FILTER` süzgeç satırı (boyut ≤ 4'te 4-tap tablosu).
/// Girişte sabit `FI` ile çağrılır: tablo seçimi derlemede çözülür, `m` sınırı girişin
/// sözleşme denetiminden bilinir; gövdeye tek yazmaçta satır başvurusu geçer.
#[inline(always)]
fn suzgec_satiri(tablo: usize, boyut: usize, m: u8) -> &'static [i8; 8] {
    let t = if boyut > 4 { tablo } else { 3 + (tablo & 1) };
    &MC_SUBPEL_FILTERS[t][usize::from(m) - 1]
}

/// Süzgeç satırı tek `int16x8` yazmaçta (tek 8 bayt yükleme + `sxtl`).
#[target_feature(enable = "neon")]
#[inline]
fn satir_katsayi(k: &[i8; 8]) -> int16x8_t {
    vmovl_s8(vcreate_s8(u64::from_ne_bytes(k.map(|x| x as u8))))
}

/// Yuvanın bit derinliği ile çağrının uyumu (10 ve 12 bit farklı kaydırma kullanır).
#[inline]
fn bd_uyumlu<const BPC: u32>(bd: BitDepth, bdmax: u16) -> bool {
    bd.bits() == BPC && u32::from(bdmax) == (1u32 << BPC) - 1
}

// ---------------------------------------------------------------------------
// Yükleme / saklama yardımcıları
// ---------------------------------------------------------------------------

/// 8 baytı `i16`'ya genişleterek okur (8 bpc pikseller).
#[target_feature(enable = "neon")]
#[inline]
fn oku_p8(s: &[u8], off: usize) -> int16x8_t {
    vreinterpretq_s16_u16(vmovl_u8(load_u8x8(chunk(s, off))))
}

/// 8 adet 16 bpc pikseli (16 bayt, yerel bayt sırası) `i16` olarak okur (değerler ≤ 4095).
#[target_feature(enable = "neon")]
#[inline]
fn oku_p16(s: &[u8], off: usize) -> int16x8_t {
    vreinterpretq_s16_u8(load_u8x16(chunk(s, off)))
}

/// 8 adet 16 bpc pikseli `u16` olarak okur.
#[target_feature(enable = "neon")]
#[inline]
fn oku_u16(s: &[u8], off: usize) -> uint16x8_t {
    vreinterpretq_u16_u8(load_u8x16(chunk(s, off)))
}

/// `n ≤ 8` adet 8 bpc pikseli yazar (`_memcpy` çağrısız sabit boyutlu kollar).
#[target_feature(enable = "neon")]
#[inline]
fn yaz_u8(dst: &mut [u8], off: usize, v: uint8x8_t, n: usize) {
    // Tam vektör, `n == 4` ve `n == 2` (w = 4 / w = 2 bloklar) kolları satır içi kalır; diğer kısa kollar ayrı
    // (çağıranın gövdesi küçük kalsın).
    if n >= 8 {
        store_u8x8(chunk_mut(dst, off), v);
    } else if n == 4 {
        let w = vget_lane_u32::<0>(vreinterpret_u32_u8(v));
        *chunk_mut::<u8, 4>(dst, off) = w.to_ne_bytes();
    } else if n == 2 {
        let w = vget_lane_u16::<0>(vreinterpret_u16_u8(v));
        *chunk_mut::<u8, 2>(dst, off) = w.to_ne_bytes();
    } else {
        yaz_u8_kisa(dst, off, v, n);
    }
}

/// [`yaz_u8`]'in `n < 8` kolları.
#[target_feature(enable = "neon")]
#[inline(never)]
fn yaz_u8_kisa(dst: &mut [u8], off: usize, v: uint8x8_t, n: usize) {
    let w = vget_lane_u64::<0>(vreinterpret_u64_u8(v));
    match n {
        6 => {
            *chunk_mut::<u8, 4>(dst, off) = (w as u32).to_ne_bytes();
            *chunk_mut::<u8, 2>(dst, off + 4) = ((w >> 32) as u16).to_ne_bytes();
        }
        3 => {
            *chunk_mut::<u8, 2>(dst, off) = (w as u16).to_ne_bytes();
            dst[off + 2] = (w >> 16) as u8;
        }
        2 => {
            *chunk_mut::<u8, 2>(dst, off) = (w as u16).to_ne_bytes();
        }
        1 => {
            dst[off] = w as u8;
        }
        _ => {
            let t = w.to_ne_bytes();
            dst[off..off + n].copy_from_slice(&t[..n]);
        }
    }
}

/// `n ≤ 8` adet 16 bpc pikseli (`2n` bayt) yazar. Tam vektör, `n == 4` ve `n == 2`
/// (w = 4 / w = 2 bloklar) kolları satır içi kalır; diğer kısa kollar ayrı (çağıranın
/// gövdesi küçük kalsın, sıcak döngüde çağrı olmasın).
#[target_feature(enable = "neon")]
#[inline]
fn yaz_u16(dst: &mut [u8], off: usize, v: uint16x8_t, n: usize) {
    if n >= 8 {
        store_u8x16(chunk_mut(dst, off), vreinterpretq_u8_u16(v));
    } else if n == 4 {
        let lo = vgetq_lane_u64::<0>(vreinterpretq_u64_u16(v));
        *chunk_mut::<u8, 8>(dst, off) = lo.to_ne_bytes();
    } else if n == 2 {
        let lo = vgetq_lane_u32::<0>(vreinterpretq_u32_u16(v));
        *chunk_mut::<u8, 4>(dst, off) = lo.to_ne_bytes();
    } else {
        yaz_u16_kisa(dst, off, v, n);
    }
}

/// [`yaz_u16`]'nın `n ∉ {2, 4, ≥ 8}` kolları (sözleşme içi MC'de yalnız karışım kalan sütunları).
#[target_feature(enable = "neon")]
#[inline(never)]
fn yaz_u16_kisa(dst: &mut [u8], off: usize, v: uint16x8_t, n: usize) {
    let lo = vget_lane_u64::<0>(vreinterpret_u64_u16(vget_low_u16(v)));
    match n {
        6 => {
            let hi = vget_lane_u64::<0>(vreinterpret_u64_u16(vget_high_u16(v)));
            *chunk_mut::<u8, 8>(dst, off) = lo.to_ne_bytes();
            *chunk_mut::<u8, 4>(dst, off + 8) = (hi as u32).to_ne_bytes();
        }
        3 => {
            *chunk_mut::<u8, 4>(dst, off) = (lo as u32).to_ne_bytes();
            *chunk_mut::<u8, 2>(dst, off + 4) = ((lo >> 32) as u16).to_ne_bytes();
        }
        1 => {
            *chunk_mut::<u8, 2>(dst, off) = (lo as u16).to_ne_bytes();
        }
        _ => {
            let mut t = [0u8; 16];
            store_u8x16(&mut t, vreinterpretq_u8_u16(v));
            dst[off..off + 2 * n].copy_from_slice(&t[..2 * n]);
        }
    }
}

/// `n ≤ 8` adet `i16` ara değeri yazar.
#[target_feature(enable = "neon")]
#[inline]
fn yaz_i16(tmp: &mut [i16], off: usize, v: int16x8_t, n: usize) {
    // Tam vektör, `n == 4` ve `n == 2` kolları satır içi kalır; diğer kısa kollar ayrı.
    if n >= 8 {
        store_i16x8(chunk_mut(tmp, off), v);
    } else if n == 4 {
        let lo = vget_lane_u64::<0>(vreinterpret_u64_u16(vreinterpret_u16_s16(vget_low_s16(v))));
        let d = chunk_mut::<i16, 4>(tmp, off);
        d[0] = lo as i16;
        d[1] = (lo >> 16) as i16;
        d[2] = (lo >> 32) as i16;
        d[3] = (lo >> 48) as i16;
    } else if n == 2 {
        let lo = vget_lane_u32::<0>(vreinterpret_u32_s16(vget_low_s16(v)));
        let d = chunk_mut::<i16, 2>(tmp, off);
        d[0] = lo as i16;
        d[1] = (lo >> 16) as i16;
    } else {
        yaz_i16_kisa(tmp, off, v, n);
    }
}

/// [`yaz_i16`]'nın `n < 8` kolları.
#[target_feature(enable = "neon")]
#[inline(never)]
fn yaz_i16_kisa(tmp: &mut [i16], off: usize, v: int16x8_t, n: usize) {
    let mut t = [0i16; 8];
    store_i16x8(&mut t, v);
    tmp[off..off + n].copy_from_slice(&t[..n]);
}

// ---------------------------------------------------------------------------
// 8-tap filtre yardımcıları
// ---------------------------------------------------------------------------

/// `u8 → i16` genişletme sıfırla `zip1` ile (küçük sonlu: bayt, `u16`'nın alt yarısı). LLVM
/// `uxtl` / `umull ×1`'i zext olarak görüp ardından gelen `ext` karıştırmalarının içine
/// itiyor, musluk başına ayrı `ushll` üretiyordu (8 piksel başına +7 komut); `zip`
/// karıştırması bu birleştirmeye kapalı.
#[target_feature(enable = "neon")]
#[inline]
fn genislet_lo(v: uint8x16_t) -> int16x8_t {
    vreinterpretq_s16_u8(vzip1q_u8(v, vdupq_n_u8(0)))
}

/// [`genislet_lo`]'nun yüksek yarı eşi (`zip2`).
#[target_feature(enable = "neon")]
#[inline]
fn genislet_hi(v: uint8x16_t) -> int16x8_t {
    vreinterpretq_s16_u8(vzip2q_u8(v, vdupq_n_u8(0)))
}

/// NEON 8-tap yatay toplam: `a` = pikseller `0..8`, `b` = `8..16`; katsayılar tek
/// yazmaçta (`mla` by-lane), toplam `bas` ile başlar.
#[target_feature(enable = "neon")]
#[inline]
fn yatay8_ab(a: int16x8_t, b: int16x8_t, f: int16x8_t, bas: int16x8_t) -> int16x8_t {
    let mut t = vmlaq_laneq_s16::<0>(bas, a, f);
    t = vmlaq_laneq_s16::<1>(t, vextq_s16::<1>(a, b), f);
    t = vmlaq_laneq_s16::<2>(t, vextq_s16::<2>(a, b), f);
    t = vmlaq_laneq_s16::<3>(t, vextq_s16::<3>(a, b), f);
    t = vmlaq_laneq_s16::<4>(t, vextq_s16::<4>(a, b), f);
    t = vmlaq_laneq_s16::<5>(t, vextq_s16::<5>(a, b), f);
    t = vmlaq_laneq_s16::<6>(t, vextq_s16::<6>(a, b), f);
    vmlaq_laneq_s16::<7>(t, vextq_s16::<7>(a, b), f)
}

/// 8 bpc yatay 8-tap: `off` 0. çıktının 0. tap'idir; 8 çıktı (`i16`, taşmasız).
#[target_feature(enable = "neon")]
#[inline]
fn yatay8(s: &[u8], off: usize, f: int16x8_t) -> int16x8_t {
    let v = load_u8x16(chunk(s, off));
    yatay8_ab(genislet_lo(v), genislet_hi(v), f, vdupq_n_s16(0))
}

/// 8 bpc yalnız-yatay, w >= 8, NEON: [`yatay8_yalniz_dot`] düzeni (16 piksel / adım).
/// dav1d `put_8tap_h` NEON düzeni: 16 piksel için 24 bayt (16 + 8) okunur, üç `i16x8`
/// iki çıktı arasında paylaşılır; katsayılar tek yazmaçta.
#[target_feature(enable = "neon")]
#[inline(never)]
fn yatay8_yalniz<T: Hedef8>(
    out: &mut [T],
    os: T::Adim,
    src: &[u8],
    ss: usize,
    w: usize,
    h: usize,
    mx: u8,
    filt: Filter2d,
) {
    let os = T::adim(os);
    let f = satir_katsayi(suzgec_satiri(filt.horizontal_table(), w, mx));
    // prep'te + 2 sapma ve sshr #2 (DOTPROD yolu gibi) burada ölçüldü: mul → mla ile
    // komut +2,7%, cyc +4%; NEON yolu vrshr #2'de kalır.
    let bas = vdupq_n_s16(if T::PREP { 0 } else { 2 });
    for y in 0..h {
        let so = (y + 3) * ss;
        if w == 8 {
            let v = load_u8x16(chunk(src, so));
            let t = yatay8_ab(genislet_lo(v), genislet_hi(v), f, bas);
            if T::PREP {
                store_i16x8(chunk_mut(T::ara(out), y * 8), vrshrq_n_s16::<2>(t));
            } else {
                store_u8x8(chunk_mut(T::piksel(out), y * os), vqrshrun_n_s16::<6>(t));
            }
            continue;
        }
        let mut x = 0;
        while x < w {
            let v = load_u8x16(chunk(src, so + x));
            let u = load_u8x8(chunk(src, so + x + 16));
            let (a, b) = (genislet_lo(v), genislet_hi(v));
            let c = genislet_lo(vcombine_u8(u, u));
            let t0 = yatay8_ab(a, b, f, bas);
            let t1 = yatay8_ab(b, c, f, bas);
            if T::PREP {
                let o = y * w + x;
                store_i16x8(chunk_mut(T::ara(out), o), vrshrq_n_s16::<2>(t0));
                store_i16x8(chunk_mut(T::ara(out), o + 8), vrshrq_n_s16::<2>(t1));
            } else {
                let r = vcombine_u8(vqrshrun_n_s16::<6>(t0), vqrshrun_n_s16::<6>(t1));
                store_u8x16(chunk_mut(T::piksel(out), y * os + x), r);
            }
            x += 16;
        }
    }
}

/// Dikey 8-tap (`i16` toplam; 8 bpc piksel penceresi). Pencere değerle, katsayılar
/// tek yazmaçta (`f` şeridi `k` = musluk `k`): sabit indeksler, yığın kopyası yok.
#[target_feature(enable = "neon")]
#[inline]
fn dikey_i16_y(p: [int16x8_t; 8], f: int16x8_t) -> int16x8_t {
    let mut t = vmulq_laneq_s16::<0>(p[0], f);
    t = vmlaq_laneq_s16::<1>(t, p[1], f);
    t = vmlaq_laneq_s16::<2>(t, p[2], f);
    t = vmlaq_laneq_s16::<3>(t, p[3], f);
    t = vmlaq_laneq_s16::<4>(t, p[4], f);
    t = vmlaq_laneq_s16::<5>(t, p[5], f);
    t = vmlaq_laneq_s16::<6>(t, p[6], f);
    vmlaq_laneq_s16::<7>(t, p[7], f)
}

/// Dikey 8-tap (`i32` toplam; `i16` ara satır penceresi), [`dikey_i16_y`] düzeninde.
#[target_feature(enable = "neon")]
#[inline]
fn dikey_i32_y(p: [int16x8_t; 8], f: int16x8_t) -> (int32x4_t, int32x4_t) {
    let mut lo = vmull_laneq_s16::<0>(vget_low_s16(p[0]), f);
    let mut hi = vmull_high_laneq_s16::<0>(p[0], f);
    lo = vmlal_laneq_s16::<1>(lo, vget_low_s16(p[1]), f);
    hi = vmlal_high_laneq_s16::<1>(hi, p[1], f);
    lo = vmlal_laneq_s16::<2>(lo, vget_low_s16(p[2]), f);
    hi = vmlal_high_laneq_s16::<2>(hi, p[2], f);
    lo = vmlal_laneq_s16::<3>(lo, vget_low_s16(p[3]), f);
    hi = vmlal_high_laneq_s16::<3>(hi, p[3], f);
    lo = vmlal_laneq_s16::<4>(lo, vget_low_s16(p[4]), f);
    hi = vmlal_high_laneq_s16::<4>(hi, p[4], f);
    lo = vmlal_laneq_s16::<5>(lo, vget_low_s16(p[5]), f);
    hi = vmlal_high_laneq_s16::<5>(hi, p[5], f);
    lo = vmlal_laneq_s16::<6>(lo, vget_low_s16(p[6]), f);
    hi = vmlal_high_laneq_s16::<6>(hi, p[6], f);
    lo = vmlal_laneq_s16::<7>(lo, vget_low_s16(p[7]), f);
    hi = vmlal_high_laneq_s16::<7>(hi, p[7], f);
    (lo, hi)
}

/// Dikey 6 musluk (1..6; dış musluklar sıfır olan tablolar), `i32` (dav1d `6tap`).
#[target_feature(enable = "neon")]
#[inline]
fn dikey_i32_y6(p: [int16x8_t; 6], f: int16x8_t) -> (int32x4_t, int32x4_t) {
    let mut lo = vmull_laneq_s16::<1>(vget_low_s16(p[0]), f);
    let mut hi = vmull_high_laneq_s16::<1>(p[0], f);
    lo = vmlal_laneq_s16::<2>(lo, vget_low_s16(p[1]), f);
    hi = vmlal_high_laneq_s16::<2>(hi, p[1], f);
    lo = vmlal_laneq_s16::<3>(lo, vget_low_s16(p[2]), f);
    hi = vmlal_high_laneq_s16::<3>(hi, p[2], f);
    lo = vmlal_laneq_s16::<4>(lo, vget_low_s16(p[3]), f);
    hi = vmlal_high_laneq_s16::<4>(hi, p[3], f);
    lo = vmlal_laneq_s16::<5>(lo, vget_low_s16(p[4]), f);
    hi = vmlal_high_laneq_s16::<5>(hi, p[4], f);
    lo = vmlal_laneq_s16::<6>(lo, vget_low_s16(p[5]), f);
    hi = vmlal_high_laneq_s16::<6>(hi, p[5], f);
    (lo, hi)
}

/// Dikey tablo dış muslukları (0, 7) sıfır mı: sharp dışı ya da h <= 4 (4 musluk tablosu).
#[inline]
const fn dikey_alti(filt: Filter2d, h: usize) -> bool {
    filt.vertical_table() != 2 || h <= 4
}

/// Pencereyi değerle bir satır kaydırır, `yeni` en alta girer (sabit indeksler).
#[inline(always)]
fn kaydir_y(p: [int16x8_t; 8], yeni: int16x8_t) -> [int16x8_t; 8] {
    [p[1], p[2], p[3], p[4], p[5], p[6], p[7], yeni]
}

/// `put` kopyası (dav1d `put_neon`): `h` satır × `w·BPP` bayt; satır genişliğine
/// göre sabit boyutlu kollar (satır başı `memcpy` çağrısı ve çağrı çerçevesi yok).
#[inline]
fn kopya<const BPP: usize>(dst: &mut [u8], ds: usize, src: &[u8], ss: usize, w: usize, h: usize) {
    let s0 = 3 * ss + 3 * BPP;
    match w * BPP {
        2 => kopya_n::<2>(dst, ds, src, ss, s0, h),
        4 => kopya_n::<4>(dst, ds, src, ss, s0, h),
        8 => kopya_n::<8>(dst, ds, src, ss, s0, h),
        16 => kopya_n::<16>(dst, ds, src, ss, s0, h),
        32 => kopya_n::<32>(dst, ds, src, ss, s0, h),
        64 => kopya_n::<64>(dst, ds, src, ss, s0, h),
        128 => kopya_n::<128>(dst, ds, src, ss, s0, h),
        256 => kopya_n::<256>(dst, ds, src, ss, s0, h),
        n => kopya_genel(dst, ds, src, ss, s0, h, n),
    }
}

/// [`kopya`] kolu: satır başı `N` bayt (derleme zamanı boyutu; yükleme/saklama çiftleri).
/// dav1d `put_neon` düzeni: satır çifti başına bir yineleme (sözleşme `h`'yi çift tutar),
/// satırlar konumla ([`chunk`]: erişim başına tek karşılaştırma).
#[inline(always)]
fn kopya_n<const N: usize>(dst: &mut [u8], ds: usize, src: &[u8], ss: usize, s0: usize, h: usize) {
    debug_assert!(h.is_multiple_of(2));
    let (mut d, mut o) = (0, s0);
    for _ in 0..h / 2 {
        *chunk_mut::<u8, N>(dst, d) = *chunk::<u8, N>(src, o);
        *chunk_mut::<u8, N>(dst, d + ds) = *chunk::<u8, N>(src, o + ss);
        d += 2 * ds;
        o += 2 * ss;
    }
}

/// [`kopya`]'nın sözleşme dışı genişlik yolu (sözleşme `w·bpp`'yi 2'nin kuvveti
/// `2..=256` tutar; soğuk ve ayrı tutulur ki sıcak yolda çerçeve kurulmasın).
#[cold]
#[inline(never)]
fn kopya_genel(dst: &mut [u8], ds: usize, src: &[u8], ss: usize, s0: usize, h: usize, n: usize) {
    for y in 0..h {
        let s = s0 + y * ss;
        let d = y * ds;
        dst[d..d + n].copy_from_slice(&src[s..s + n]);
    }
}

/// [`prep_kopya8`] / [`prep_kopya16`] iskeleti (dav1d `prep_neon` düzeni): satır çifti başına
/// bir yineleme (sözleşme `h`'yi çift tutar). `tmp` `T = 2·w`'lik parçalarla gezilir
/// (denetimsiz), kaynak satırları `o` ve `o + ss`'den `B` bayt, tek karşılaştırmalı
/// [`chunk`] ile.
#[inline(always)]
fn prep_cift<const B: usize, const T: usize>(
    tmp: &mut [i16],
    src: &[u8],
    ss: usize,
    s0: usize,
    n: usize,
    mut cift: impl FnMut(&mut [i16; T], &[u8; B], &[u8; B]),
) {
    let mut o = s0;
    for t in tmp[..n].as_chunks_mut::<T>().0 {
        cift(t, chunk::<u8, B>(src, o), chunk::<u8, B>(src, o + ss));
        o += 2 * ss;
    }
}

/// 8 bpc `prep` satırı: `B` piksel `<< 4`, `t[o..o + B]`'ye (16 piksel / adım).
#[target_feature(enable = "neon")]
#[inline]
fn prep8_satir<const B: usize, const T: usize>(t: &mut [i16; T], o: usize, s: &[u8; B]) {
    let mut k = 0;
    while k < B {
        let v = load_u8x16(chunk(s, k));
        store_i16x8(
            chunk_mut(t, o + k),
            vreinterpretq_s16_u16(vshll_n_u8::<4>(vget_low_u8(v))),
        );
        store_i16x8(
            chunk_mut(t, o + k + 8),
            vreinterpretq_s16_u16(vshll_high_n_u8::<4>(v)),
        );
        k += 16;
    }
}

/// 8 bpc `prep` kopyası (dav1d `prep_neon`): `tmp = p << 4`, genişliğe göre sabit
/// boyutlu kollar ([`prep_cift`]; w = 4'te iki satır tek vektörde).
#[target_feature(enable = "neon")]
fn prep_kopya8(tmp: &mut [i16], src: &[u8], ss: usize, w: usize, h: usize) {
    debug_assert!(h.is_multiple_of(2));
    let (s0, n) = (3 * ss + 3, w * h);
    let p8 = |v: uint8x8_t| vreinterpretq_s16_u16(vshll_n_u8::<4>(v));
    match w {
        2 => prep_cift::<2, 4>(tmp, src, ss, s0, n, |t, a, b| {
            *t = [a[0], a[1], b[0], b[1]].map(|p| i16::from(p) << 4);
        }),
        4 => prep_cift::<4, 8>(tmp, src, ss, s0, n, |t, a, b| {
            let v = u64::from(u32::from_ne_bytes(*a)) | (u64::from(u32::from_ne_bytes(*b)) << 32);
            store_i16x8(t, p8(vcreate_u8(v)));
        }),
        8 => prep_cift::<8, 16>(tmp, src, ss, s0, n, |t, a, b| {
            store_i16x8(chunk_mut(t, 0), p8(load_u8x8(a)));
            store_i16x8(chunk_mut(t, 8), p8(load_u8x8(b)));
        }),
        16 => prep_cift::<16, 32>(tmp, src, ss, s0, n, |t, a, b| {
            prep8_satir(t, 0, a);
            prep8_satir(t, 16, b);
        }),
        32 => prep_cift::<32, 64>(tmp, src, ss, s0, n, |t, a, b| {
            prep8_satir(t, 0, a);
            prep8_satir(t, 32, b);
        }),
        64 => prep_cift::<64, 128>(tmp, src, ss, s0, n, |t, a, b| {
            prep8_satir(t, 0, a);
            prep8_satir(t, 64, b);
        }),
        128 => prep_cift::<128, 256>(tmp, src, ss, s0, n, |t, a, b| {
            prep8_satir(t, 0, a);
            prep8_satir(t, 128, b);
        }),
        _ => prep_kopya_genel(tmp, src, ss, s0, w, h, |p, _| i16::from(p[0]) << 4, 1),
    }
}

/// [`prep_kopya8`] / [`prep_kopya16`]'nın sözleşme dışı genişlik yolu (sözleşme `w`'yi 2'nin
/// kuvveti `2..=128` tutar; soğuk ve ayrı).
#[cold]
#[inline(never)]
fn prep_kopya_genel(
    tmp: &mut [i16],
    src: &[u8],
    ss: usize,
    s0: usize,
    w: usize,
    h: usize,
    donus: impl Fn(&[u8], usize) -> i16,
    bpp: usize,
) {
    for y in 0..h {
        for x in 0..w {
            let o = s0 + y * ss + x * bpp;
            tmp[y * w + x] = donus(&src[o..o + bpp], 0);
        }
    }
}

/// `i32` alt/üst yarıyı 10/12 bpc piksele kırpar (`sqxtun` + `umin`).
#[target_feature(enable = "neon")]
#[inline]
fn kirp16(lo: int32x4_t, hi: int32x4_t, maxv: uint16x8_t) -> uint16x8_t {
    vminq_u16(vcombine_u16(vqmovun_s32(lo), vqmovun_s32(hi)), maxv)
}

/// `i32` alt/üst yarıyı `i16`'ya daraltır (`xtn`, değer aralığı sözleşmeli).
#[target_feature(enable = "neon")]
#[inline]
fn dar16(lo: int32x4_t, hi: int32x4_t) -> int16x8_t {
    vcombine_s16(vmovn_s32(lo), vmovn_s32(hi))
}

// ---------------------------------------------------------------------------
// DOTPROD yatay 8-tap (8 bpc)
// ---------------------------------------------------------------------------

/// `sdot` dizin tabloları: çıktı `j` için tap `0..3` / `4..7` baytları.
const DOT_IDX: [[u8; 16]; 3] = [
    [0, 1, 2, 3, 1, 2, 3, 4, 2, 3, 4, 5, 3, 4, 5, 6],
    [4, 5, 6, 7, 5, 6, 7, 8, 6, 7, 8, 9, 7, 8, 9, 10],
    [8, 9, 10, 11, 9, 10, 11, 12, 10, 11, 12, 13, 11, 12, 13, 14],
];

/// DOTPROD yatay süzgeç ve dizin kümesi (dav1d `ldr d26, [mx]` + `sdot v.4b[0/1]`): süzgeç
/// satırı tek `d` yazmacında, `sdot` öğe dizinli (musluk 0..3: şerit 0, 4..7: şerit 1).
#[derive(Clone, Copy)]
struct DotFiltre {
    f: int8x8_t,
    ia: uint8x16_t,
    ib: uint8x16_t,
    ic: uint8x16_t,
}

#[target_feature(enable = "neon")]
#[inline]
fn dot_filtre(k: &[i8; 8]) -> DotFiltre {
    DotFiltre {
        f: vcreate_s8(u64::from_ne_bytes(k.map(|x| x as u8))),
        ia: load_u8x16(&DOT_IDX[0]),
        ib: load_u8x16(&DOT_IDX[1]),
        ic: load_u8x16(&DOT_IDX[2]),
    }
}

/// 8 bpc yatay 8-tap, `sdot` ile (sonuç [`yatay8`] ile bit-birebir aynı).
#[target_feature(enable = "neon,dotprod")]
#[inline]
fn yatay8_dot(s: &[u8], off: usize, d: &DotFiltre) -> int16x8_t {
    yatay8_dot_s(s, off, d, vdupq_n_s32(8192))
}

/// [`yatay8_dot`], akümülatör başlangıcı `sapma` (8192 + ek yuvarlama sabiti).
#[target_feature(enable = "neon,dotprod")]
#[inline]
fn yatay8_dot_s(s: &[u8], off: usize, d: &DotFiltre, sapma: int32x4_t) -> int16x8_t {
    let v = vreinterpretq_s8_u8(veorq_u8(load_u8x16(chunk(s, off)), vdupq_n_u8(0x80)));
    let pa = vqtbl1q_s8(v, d.ia);
    let pb = vqtbl1q_s8(v, d.ib);
    let pc = vqtbl1q_s8(v, d.ic);
    let lo = vdotq_lane_s32::<1>(vdotq_lane_s32::<0>(sapma, pa, d.f), pb, d.f);
    let hi = vdotq_lane_s32::<1>(vdotq_lane_s32::<0>(sapma, pb, d.f), pc, d.f);
    dar16(lo, hi)
}

/// `i32` çiftinden `x >> 8`'in `i16` baytları (dav1d `OFFSET_CVT_32_8`).
const KES_32_8: [u8; 16] = [1, 2, 5, 6, 9, 10, 13, 14, 17, 18, 21, 22, 25, 26, 29, 30];

/// 8 bpc hv şeritleri (dav1d `hv6` / `hv8`: 8 sütunluk şeritler, dikey pencere yazmaçta),
/// satır çifti açılımı (sözleşme `h`'yi çift tutar). `TAM`: w >= 8, satır başı tam 8 piksel
/// saklama (kısmi genişlik dağıtımı yok); değilse w = 2 (`w` sabit 2 geçilir). `ALTI`: dış
/// musluklar sıfır, 6 musluk (1..6). `yatay`: ISA'ya göre 8 piksellik yatay ara değer
/// (süzgeç + `>> 2` yuvarlaması; DOTPROD'da yuvarlama sapmada, NEON'da `vrshr`).
#[target_feature(enable = "neon")]
#[inline]
fn hv_seritler<const PREP: bool, const TAM: bool, const ALTI: bool, const CIFT: bool>(
    dst: &mut [u8],
    ds: usize,
    tmp: &mut [i16],
    src: &[u8],
    ss: usize,
    w: usize,
    h: usize,
    fv: int16x8_t,
    yatay: impl Fn(&[u8], usize) -> int16x8_t,
) {
    debug_assert!(h.is_multiple_of(2));
    let ara = |o: usize| yatay(src, o);
    let kes = load_u8x16(&KES_32_8);
    let mut yaz = |y: usize, x: usize, (lo, hi): (int32x4_t, int32x4_t)| {
        if PREP {
            let t = vcombine_s16(vrshrn_n_s32::<6>(lo), vrshrn_n_s32::<6>(hi));
            if TAM {
                store_i16x8(chunk_mut(tmp, y * w + x), t);
            } else {
                yaz_i16(tmp, y * w + x, t, w - x);
            }
        } else {
            // dav1d `OFFSET_CVT_32_8`: `tbl` her `i32`'nin 8..23. bitlerini (`x >> 8`; dikey
            // toplam |x| ≤ 589 560 < 2^23, `i16`'ya sığar) alır, `sqrshrun #2` ile
            // `(x + 512) >> 10` doygun `u8` (`⌊(⌊x / 256⌋ + 2) / 4⌋ = ⌊(x + 512) / 1024⌋`);
            // 3 yerine 2 NEON işlemi (w >= 8).
            if TAM {
                let u = vqrshrun_n_s16::<2>(vreinterpretq_s16_u8(vqtbl2q_u8(
                    uint8x16x2_t(vreinterpretq_u8_s32(lo), vreinterpretq_u8_s32(hi)),
                    kes,
                )));
                store_u8x8(chunk_mut(dst, y * ds + x), u);
            } else {
                // w = 2: çağrı başı `tbl` dizin yüklemesi kazancı aşar; doğrudan daraltma.
                let u = vqmovn_u16(vcombine_u16(
                    vqrshrun_n_s32::<10>(lo),
                    vqrshrun_n_s32::<10>(hi),
                ));
                yaz_u8(dst, y * ds + x, u, w - x);
            }
        }
    };
    let mut x = 0;
    while x < w {
        if ALTI {
            // Durum: yatay satırlar y+1..y+5.
            let mut p = [ss, 2 * ss, 3 * ss, 4 * ss, 5 * ss].map(|o| ara(o + x));
            let mut y = 0;
            while y < h {
                let a = ara((y + 6) * ss + x);
                yaz(y, x, dikey_i32_y6([p[0], p[1], p[2], p[3], p[4], a], fv));
                if CIFT {
                    let b = ara((y + 7) * ss + x);
                    yaz(y + 1, x, dikey_i32_y6([p[1], p[2], p[3], p[4], a, b], fv));
                    p = [p[2], p[3], p[4], a, b];
                    y += 2;
                } else {
                    p = [p[1], p[2], p[3], p[4], a];
                    y += 1;
                }
            }
        } else {
            // Durum: yatay satırlar y..y+6.
            let mut p = [0, ss, 2 * ss, 3 * ss, 4 * ss, 5 * ss, 6 * ss].map(|o| ara(o + x));
            let mut y = 0;
            while y < h {
                let a = ara((y + 7) * ss + x);
                let t = dikey_i32_y([p[0], p[1], p[2], p[3], p[4], p[5], p[6], a], fv);
                yaz(y, x, t);
                if CIFT {
                    let b = ara((y + 8) * ss + x);
                    let t = dikey_i32_y([p[1], p[2], p[3], p[4], p[5], p[6], a, b], fv);
                    yaz(y + 1, x, t);
                    p = [p[2], p[3], p[4], p[5], p[6], a, b];
                    y += 2;
                } else {
                    p = [p[1], p[2], p[3], p[4], p[5], p[6], a];
                    y += 1;
                }
            }
        }
        x += 8;
    }
}

/// [`hv_seritler`] dağıtımı: w = 2 / w >= 8 ve 6 / 8 musluk. `yatay2`: w = 2'nin yatay
/// ara değeri. DOTPROD'da w >= 8 `0x2002` sapması + `sshr #2` kullanır; `0x2002` `movi`
/// ile kodlanamaz (`mov` + `dup`, genel yazmaçtan aktarım) ve w = 2'nin kısa bloklarında
/// gecikmesi kritik yolda kalır (2x4 +0,5…1,5 cyc). w = 2 bu yüzden 8192 (`movi`) +
/// `vrshr #2`'de kalır; h'ye göre ayrı dal ise girişe karşılaştırma ekleyip 2x4'ü yine
/// geriletiyordu.
#[target_feature(enable = "neon")]
#[inline]
fn hv_dagit<const PREP: bool>(
    dst: &mut [u8],
    ds: usize,
    tmp: &mut [i16],
    src: &[u8],
    ss: usize,
    w: usize,
    h: usize,
    fv: int16x8_t,
    alti: bool,
    yatay: impl Fn(&[u8], usize) -> int16x8_t,
    yatay2: impl Fn(&[u8], usize) -> int16x8_t,
) {
    match (w == 2, alti) {
        (true, true) => {
            hv_seritler::<PREP, false, true, true>(dst, ds, tmp, src, ss, 2, h, fv, yatay2)
        }
        (true, false) => {
            hv_seritler::<PREP, false, false, true>(dst, ds, tmp, src, ss, 2, h, fv, yatay2)
        }
        (false, true) => {
            hv_seritler::<PREP, true, true, false>(dst, ds, tmp, src, ss, w, h, fv, yatay)
        }
        (false, false) => {
            hv_seritler::<PREP, true, false, false>(dst, ds, tmp, src, ss, w, h, fv, yatay)
        }
    }
}

/// 8 bpc yatay 8-tap 16 piksel, DOTPROD (dav1d `put_8tap_h` 16xN): ikinci yükleme
/// `x + 12`'den, böylece 5 `tbl` (6 yerine) — `x + 12` vektörünün ilk dizini 8..11 ve
/// 12..15 çıktılarında ortak. Satır dilimi `r`'de `x + 28` bayta kadar okunur.
#[target_feature(enable = "neon,dotprod")]
#[inline]
fn yatay16_dot(r: &[u8], x: usize, d: &DotFiltre, sapma: int32x4_t) -> (int16x8_t, int16x8_t) {
    let k = vdupq_n_u8(0x80);
    let a = vreinterpretq_s8_u8(veorq_u8(load_u8x16(chunk(r, x)), k));
    let b = vreinterpretq_s8_u8(veorq_u8(load_u8x16(chunk(r, x + 12)), k));
    let p0 = vqtbl1q_s8(a, d.ia);
    let p1 = vqtbl1q_s8(a, d.ib);
    let p2 = vqtbl1q_s8(a, d.ic);
    let p3 = vqtbl1q_s8(b, d.ia);
    let p4 = vqtbl1q_s8(b, d.ib);
    let s0 = vdotq_lane_s32::<1>(vdotq_lane_s32::<0>(sapma, p0, d.f), p1, d.f);
    let s1 = vdotq_lane_s32::<1>(vdotq_lane_s32::<0>(sapma, p1, d.f), p2, d.f);
    let s2 = vdotq_lane_s32::<1>(vdotq_lane_s32::<0>(sapma, p2, d.f), p3, d.f);
    let s3 = vdotq_lane_s32::<1>(vdotq_lane_s32::<0>(sapma, p3, d.f), p4, d.f);
    (dar16(s0, s1), dar16(s2, s3))
}

/// [`yatay8_yalniz_dot`]'un w >= 16 sabit genişlik kolu: satır başı tek kaynak (`R = W + 12`
/// bayt) ve tek hedef (`W` öğe) dilimi; döngü içi sınır denetimi yok.
#[target_feature(enable = "neon,dotprod")]
#[inline]
fn yatay_satirlar_dot<T: Hedef8, const W: usize, const R: usize>(
    out: &mut [T],
    os: usize,
    src: &[u8],
    ss: usize,
    h: usize,
    d: &DotFiltre,
    sapma: int32x4_t,
) {
    for y in 0..h {
        let r = chunk::<u8, R>(src, (y + 3) * ss);
        if T::PREP {
            let t = chunk_mut::<i16, W>(T::ara(out), y * W);
            let mut x = 0;
            while x < W {
                let (a, b) = yatay16_dot(r, x, d, sapma);
                store_i16x8(chunk_mut(t, x), vshrq_n_s16::<2>(a));
                store_i16x8(chunk_mut(t, x + 8), vshrq_n_s16::<2>(b));
                x += 16;
            }
        } else {
            let t = chunk_mut::<u8, W>(T::piksel(out), y * os);
            let mut x = 0;
            while x < W {
                let (a, b) = yatay16_dot(r, x, d, sapma);
                let u = vcombine_u8(vqrshrun_n_s16::<6>(a), vqrshrun_n_s16::<6>(b));
                store_u8x16(chunk_mut(t, x), u);
                x += 16;
            }
        }
    }
}

/// 8 bpc yalnız-yatay, w >= 8, DOTPROD (dav1d `put_8tap_h` 16 piksel düzeni): satır başı
/// 16 piksel / adım, tek 16 bayt yazım; put'un `+ 2` yuvarlaması akümülatör başlangıcında.
#[target_feature(enable = "neon,dotprod")]
#[inline(never)]
fn yatay8_yalniz_dot<T: Hedef8>(
    out: &mut [T],
    os: T::Adim,
    src: &[u8],
    ss: usize,
    w: usize,
    h: usize,
    mx: u8,
    filt: Filter2d,
) {
    let os = T::adim(os);
    let d = &dot_filtre(suzgec_satiri(filt.horizontal_table(), w, mx));
    // 8192 (eor 0x80 düzeltmesi) + 2: put'ta sqrshrun #6'nın üstüne yuvarlama, prep'te
    // vrshr #2 yerine sshr #2'nin yuvarlaması (Apple'da yuvarlamalı kaydırma pahalı).
    // Toplam [-7140, 23460] (katsayı toplamı 64, u8 girdi): + 2 i16 daraltmada taşmaz.
    let sapma = vdupq_n_s32(8194);
    // w = 8 (bu yolda w >= 8) eşleşmeden önce tek karşılaştırmayla: `w == 8` yazılırsa LLVM
    // onu 2'nin kuvveti `match`'ine katıp `ctz` + karşılaştırma zincirine indirir; en kısa
    // (ve en sık) kola sabit maliyet eklenmesin.
    if w <= 8 {
        for y in 0..h {
            let t = yatay8_dot_s(src, (y + 3) * ss, d, sapma);
            if T::PREP {
                store_i16x8(chunk_mut(T::ara(out), y * 8), vshrq_n_s16::<2>(t));
            } else {
                store_u8x8(chunk_mut(T::piksel(out), y * os), vqrshrun_n_s16::<6>(t));
            }
        }
        return;
    }
    match w {
        16 => return yatay_satirlar_dot::<T, 16, 28>(out, os, src, ss, h, d, sapma),
        32 => return yatay_satirlar_dot::<T, 32, 44>(out, os, src, ss, h, d, sapma),
        64 => return yatay_satirlar_dot::<T, 64, 76>(out, os, src, ss, h, d, sapma),
        128 => return yatay_satirlar_dot::<T, 128, 140>(out, os, src, ss, h, d, sapma),
        _ => {}
    }
    for y in 0..h {
        let so = (y + 3) * ss;
        // Sözleşme dışı genişlik (sözleşme w'yi 2'nin kuvveti tutar; buraya gelinmez).
        let mut x = 0;
        while x < w {
            let t0 = yatay8_dot_s(src, so + x, d, sapma);
            let t1 = yatay8_dot_s(src, so + x + 8, d, sapma);
            if T::PREP {
                let o = y * w + x;
                store_i16x8(chunk_mut(T::ara(out), o), vshrq_n_s16::<2>(t0));
                store_i16x8(chunk_mut(T::ara(out), o + 8), vshrq_n_s16::<2>(t1));
            } else {
                let r = vcombine_u8(vqrshrun_n_s16::<6>(t0), vqrshrun_n_s16::<6>(t1));
                store_u8x16(chunk_mut(T::piksel(out), y * os + x), r);
            }
            x += 16;
        }
    }
}

// ---------------------------------------------------------------------------
// 8 bpc `put` / `prep` (8-tap)
// ---------------------------------------------------------------------------

/// 8 bpc 8-tap `put`/`prep` DOTPROD gövdesi (`PREP`: `tmp`'ye): yatay geçiş `sdot`,
/// dikey geçiş NEON `smlal` (dav1d `mc_dotprod.S` ile aynı iş bölümü).
#[target_feature(enable = "neon,dotprod")]
fn sekiz_tap8_dot<const PREP: bool>(
    dst: &mut [u8],
    ds: usize,
    tmp: &mut [i16],
    src: &[u8],
    ss: usize,
    w: usize,
    h: usize,
    mx: u8,
    my: u8,
    filt: Filter2d,
) {
    debug_assert!(mx != 0, "yalnız-dikey yol girişte dağıtılır");
    let d = dot_filtre(suzgec_satiri(filt.horizontal_table(), w, mx));
    if my == 0 {
        for y in 0..h {
            let so = (y + 3) * ss;
            let mut x = 0;
            while x < w {
                let t = yatay8_dot(src, so + x, &d);
                if PREP {
                    yaz_i16(tmp, y * w + x, vrshrq_n_s16::<2>(t), w - x);
                } else {
                    let r = vqrshrun_n_s16::<6>(vaddq_s16(t, vdupq_n_s16(2)));
                    yaz_u8(dst, y * ds + x, r, w - x);
                }
                x += 8;
            }
        }
        return;
    }
    let fv = katsayi_v(filt.vertical_table(), h, my);
    hv_dagit::<PREP>(
        dst,
        ds,
        tmp,
        src,
        ss,
        w,
        h,
        fv,
        dikey_alti(filt, h),
        // + 2 yuvarlaması sapmada (8192 + 2), sshr #2 (dav1d hv `0x2002`); Apple'da
        // yuvarlamalı kaydırma pahalı. Toplam [-7140, 23460] (katsayı toplamı 64, u8
        // girdi): + 2 i16 daraltmada taşmaz, ara değer `vrshr #2` ile bit-birebir.
        |s, o| vshrq_n_s16::<2>(yatay8_dot_s(s, o, &d, vdupq_n_s32(8194))),
        |s, o| vrshrq_n_s16::<2>(yatay8_dot(s, o, &d)),
    );
}

/// 8 bpc yalnız-dikey ve kopya yolları (DOTPROD ve NEON ortak; `sdot` kullanmaz).
#[target_feature(enable = "neon")]
fn sekiz_tap8_dikey_kopya<const PREP: bool>(
    dst: &mut [u8],
    ds: usize,
    tmp: &mut [i16],
    src: &[u8],
    ss: usize,
    w: usize,
    h: usize,
    my: u8,
    filt: Filter2d,
) {
    if my == 0 {
        if PREP {
            prep_kopya8(tmp, src, ss, w, h);
        } else {
            kopya::<1>(dst, ds, src, ss, w, h);
        }
        return;
    }
    let f = katsayi_v(filt.vertical_table(), h, my);
    let mut x = 0;
    while x < w {
        // Pencere yazmaçta: 7 önek satır, satır başı bir yeni satır.
        let mut p = [
            vdupq_n_s16(0),
            oku_p8(src, x + 3),
            oku_p8(src, ss + x + 3),
            oku_p8(src, 2 * ss + x + 3),
            oku_p8(src, 3 * ss + x + 3),
            oku_p8(src, 4 * ss + x + 3),
            oku_p8(src, 5 * ss + x + 3),
            oku_p8(src, 6 * ss + x + 3),
        ];
        for y in 0..h {
            p = kaydir_y(p, oku_p8(src, (y + 7) * ss + x + 3));
            let t = dikey_i16_y(p, f);
            if PREP {
                yaz_i16(tmp, y * w + x, vrshrq_n_s16::<2>(t), w - x);
            } else {
                yaz_u8(dst, y * ds + x, vqrshrun_n_s16::<6>(t), w - x);
            }
        }
        x += 8;
    }
}

/// 8 bpc yalnız-dikey dağıtımı (`mx == 0`, `my != 0`), giriş gövdelerinde açılır: yatay /
/// hv gövdesinin yığın çerçevesi bu yolda kurulmaz. İşlev değil makro: prep'te ayrı işlev
/// kalınca w = 8 gövdesini içine alıp w = 4 / w >= 16 yollarına 12 yazmaç kaydı ve büyük
/// çerçeve taşıyordu (`#[inline(always)]` `target_feature` ile kullanılamıyor).
macro_rules! dikey8 {
    (put, $dst:expr, $ds:expr, $tmp:expr, $src:expr, $ss:expr, $w:expr, $h:expr, $my:expr, $filt:expr) => {
        if $w == 4 {
            let fv = suzgec_satiri($filt.vertical_table(), $h, $my);
            if $filt.vertical_table() != 2 {
                dikey8_w4::<u8, true>($dst, $ds, $src, $ss, $h, fv)
            } else {
                dikey8_w4::<u8, false>($dst, $ds, $src, $ss, $h, fv)
            }
        } else if $w >= 16 {
            dikey8_16px::<u8>($dst, $ds, $src, $ss, $w, $h, $my, $filt)
        } else if $w == 8 {
            let fv = suzgec_satiri($filt.vertical_table(), $h, $my);
            if $filt.vertical_table() != 2 {
                dikey8_w8::<u8, true>($dst, $ds, $src, $ss, $h, fv)
            } else {
                dikey8_w8::<u8, false>($dst, $ds, $src, $ss, $h, fv)
            }
        } else {
            sekiz_tap8_dikey_kopya::<false>($dst, $ds, $tmp, $src, $ss, $w, $h, $my, $filt)
        }
    };
    (prep, $dst:expr, $tmp:expr, $src:expr, $ss:expr, $w:expr, $h:expr, $my:expr, $filt:expr) => {
        if $w == 4 {
            let fv = suzgec_satiri($filt.vertical_table(), $h, $my);
            if $filt.vertical_table() != 2 {
                dikey8_w4::<i16, true>($tmp, (), $src, $ss, $h, fv)
            } else {
                dikey8_w4::<i16, false>($tmp, (), $src, $ss, $h, fv)
            }
        } else if $w >= 16 {
            dikey8_16px::<i16>($tmp, (), $src, $ss, $w, $h, $my, $filt)
        } else if $w == 8 {
            let fv = suzgec_satiri($filt.vertical_table(), $h, $my);
            if $filt.vertical_table() != 2 {
                dikey8_w8::<i16, true>($tmp, (), $src, $ss, $h, fv)
            } else {
                dikey8_w8::<i16, false>($tmp, (), $src, $ss, $h, fv)
            }
        } else {
            sekiz_tap8_dikey_kopya::<true>($dst, 0, $tmp, $src, $ss, $w, $h, $my, $filt)
        }
    };
}

/// 16 piksel 8 bpc okur, iki `i16` yarıya genişletir.
#[target_feature(enable = "neon")]
#[inline]
fn oku_p8x16(s: &[u8], off: usize) -> (int16x8_t, int16x8_t) {
    let v = load_u8x16(chunk(s, off));
    (
        vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(v))),
        vreinterpretq_s16_u16(vmovl_high_u8(v)),
    )
}

/// 8 bpc yalnız-dikey, `w >= 16` (dav1d `put_8tap_v` neon 16 piksel düzeni): adım başı
/// 16 piksel, iki yarı pencere (8 + 8 satır) yazmaçta, satır başı tek 16 bayt yükleme.
#[target_feature(enable = "neon")]
#[inline(never)]
fn dikey8_16px<T: Hedef8>(
    out: &mut [T],
    os: T::Adim,
    src: &[u8],
    ss: usize,
    w: usize,
    h: usize,
    my: u8,
    filt: Filter2d,
) {
    let os = T::adim(os);
    let f = katsayi_v(filt.vertical_table(), h, my);
    let mut x = 0;
    while x < w {
        let (a1, b1) = oku_p8x16(src, x + 3);
        let (a2, b2) = oku_p8x16(src, ss + x + 3);
        let (a3, b3) = oku_p8x16(src, 2 * ss + x + 3);
        let (a4, b4) = oku_p8x16(src, 3 * ss + x + 3);
        let (a5, b5) = oku_p8x16(src, 4 * ss + x + 3);
        let (a6, b6) = oku_p8x16(src, 5 * ss + x + 3);
        let (a7, b7) = oku_p8x16(src, 6 * ss + x + 3);
        let s0 = vdupq_n_s16(0);
        let mut lo = [s0, a1, a2, a3, a4, a5, a6, a7];
        let mut hi = [s0, b1, b2, b3, b4, b5, b6, b7];
        for y in 0..h {
            let (yl, yh) = oku_p8x16(src, (y + 7) * ss + x + 3);
            lo = kaydir_y(lo, yl);
            hi = kaydir_y(hi, yh);
            let tl = dikey_i16_y(lo, f);
            let th = dikey_i16_y(hi, f);
            if T::PREP {
                let o = y * w + x;
                store_i16x8(chunk_mut(T::ara(out), o), vrshrq_n_s16::<2>(tl));
                store_i16x8(chunk_mut(T::ara(out), o + 8), vrshrq_n_s16::<2>(th));
            } else {
                let r = vcombine_u8(vqrshrun_n_s16::<6>(tl), vqrshrun_n_s16::<6>(th));
                store_u8x16(chunk_mut(T::piksel(out), y * os + x), r);
            }
        }
        x += 16;
    }
}

// ---------------------------------------------------------------------------
// 8 bpc w = 4 gövdeleri (dav1d 4xN düzeni): yatay 4 musluk (w <= 4 tabloları 3 / 4,
// dış musluklar sıfır), iki satır bir vektörde; dikey h <= 4'te 4 musluk.
// ---------------------------------------------------------------------------

/// 8 bpc gövde hedefi: `put` için `u8` pikseller (satır adımı `ds`), `prep` için
/// `i16` ara değerler (satır adımı blok genişliği, gövdede sabit / `w`). Gövdeye tek
/// dilim + adım geçer: boş karşı dilim iki yazmaç tutmaz, argümanlar 8 yazmaca sığar
/// ve giriş köprüsü gövdeye yığın argümansız (kuyruk çağrısıyla, çerçevesiz) geçer.
/// `prep`'in adımı sıfır boyutlu (`()`): yazmaç tutmaz, `prep` köprüsünün argüman
/// sırası (`tmp, src, ss, w, h, …`) gövdeye kaydırmasız geçer.
trait Hedef8: Sized {
    /// `prep` (`i16` ara değer) hedefi mi.
    const PREP: bool;
    /// Hedef satır adımı türü (`put`: `usize`, `prep`: `()`).
    type Adim: Copy;
    /// `put` satır adımı (`prep`'te 0; yalnız `!PREP` dalında kullanılır).
    fn adim(os: Self::Adim) -> usize;
    /// `put` hedefinin piksel dilimi (`prep`'te boş; yalnız `!PREP` dalında çağrılır).
    fn piksel(s: &mut [Self]) -> &mut [u8];
    /// `prep` hedefinin ara değer dilimi (`put`'ta boş; yalnız `PREP` dalında çağrılır).
    fn ara(s: &mut [Self]) -> &mut [i16];
}

impl Hedef8 for u8 {
    const PREP: bool = false;
    type Adim = usize;
    #[inline(always)]
    fn adim(os: usize) -> usize {
        os
    }
    #[inline(always)]
    fn piksel(s: &mut [u8]) -> &mut [u8] {
        s
    }
    #[inline(always)]
    fn ara(_: &mut [u8]) -> &mut [i16] {
        &mut []
    }
}

impl Hedef8 for i16 {
    const PREP: bool = true;
    type Adim = ();
    #[inline(always)]
    fn adim((): ()) -> usize {
        0
    }
    #[inline(always)]
    fn piksel(_: &mut [i16]) -> &mut [u8] {
        &mut []
    }
    #[inline(always)]
    fn ara(s: &mut [i16]) -> &mut [i16] {
        s
    }
}

/// Bir satırın 4 baytı (`u32`).
#[inline]
fn satir4(s: &[u8], off: usize) -> u32 {
    u32::from_ne_bytes(*chunk::<u8, 4>(s, off))
}

/// İki satırın 4'er pikseli bir `i16x8`'de: alt yarı `a`, üst yarı `b`.
#[target_feature(enable = "neon")]
#[inline]
fn cift4(a: u32, b: u32) -> int16x8_t {
    vreinterpretq_s16_u16(vmovl_u8(vcreate_u8(u64::from(a) | (u64::from(b) << 32))))
}

/// `u8x8`'in alt 4 baytı `o0`'a, üst 4 baytı `o1`'e (iki satır × 4 piksel).
#[target_feature(enable = "neon")]
#[inline]
fn yaz_4x2(dst: &mut [u8], o0: usize, o1: usize, v: uint8x8_t) {
    let u = vreinterpret_u32_u8(v);
    *chunk_mut::<u8, 4>(dst, o0) = vget_lane_u32::<0>(u).to_ne_bytes();
    *chunk_mut::<u8, 4>(dst, o1) = vget_lane_u32::<1>(u).to_ne_bytes();
}

/// Dikey 8 musluk, 4 piksel (`i32`).
#[target_feature(enable = "neon")]
#[inline]
fn dikey_x4_8(p: [int16x4_t; 8], f: int16x8_t) -> int32x4_t {
    let mut s = vmull_laneq_s16::<0>(p[0], f);
    s = vmlal_laneq_s16::<1>(s, p[1], f);
    s = vmlal_laneq_s16::<2>(s, p[2], f);
    s = vmlal_laneq_s16::<3>(s, p[3], f);
    s = vmlal_laneq_s16::<4>(s, p[4], f);
    s = vmlal_laneq_s16::<5>(s, p[5], f);
    s = vmlal_laneq_s16::<6>(s, p[6], f);
    vmlal_laneq_s16::<7>(s, p[7], f)
}

/// Dikey 6 musluk (1..6), 4 piksel (`i32`).
#[target_feature(enable = "neon")]
#[inline]
fn dikey_x4_6(p: [int16x4_t; 6], f: int16x8_t) -> int32x4_t {
    let mut s = vmull_laneq_s16::<1>(p[0], f);
    s = vmlal_laneq_s16::<2>(s, p[1], f);
    s = vmlal_laneq_s16::<3>(s, p[2], f);
    s = vmlal_laneq_s16::<4>(s, p[3], f);
    s = vmlal_laneq_s16::<5>(s, p[4], f);
    vmlal_laneq_s16::<6>(s, p[5], f)
}

/// Dikey 4 musluk (2..5), 4 piksel (`i32`).
#[target_feature(enable = "neon")]
#[inline]
fn dikey_x4_4(p: [int16x4_t; 4], f: int16x8_t) -> int32x4_t {
    let mut s = vmull_laneq_s16::<2>(p[0], f);
    s = vmlal_laneq_s16::<3>(s, p[1], f);
    s = vmlal_laneq_s16::<4>(s, p[2], f);
    vmlal_laneq_s16::<5>(s, p[3], f)
}

/// 8 bpc yalnız-dikey, w = 4: iki satır bir `i16x8`'de (alt = y, üst = y + 1), satır
/// başı 4 baytlık skaler yükleme; h <= 4'te 4 musluk (2..5); h > 4'te `ALTI` (sharp dışı
/// dikey tablo, [`dikey8_w8`] gibi derlemede çözülür) ise 6 musluk (1..6; dav1d `6tap`),
/// değilse 8 musluk.
#[target_feature(enable = "neon")]
#[inline(never)]
fn dikey8_w4<T: Hedef8, const ALTI: bool>(
    out: &mut [T],
    os: T::Adim,
    src: &[u8],
    ss: usize,
    h: usize,
    fv: &'static [i8; 8],
) {
    let os = T::adim(os);
    let f = satir_katsayi(fv);
    let mut y = 0;
    if h <= 4 {
        // Durum: P(y+2), P(y+3), r(y+4); P(j) = [r(j), r(j+1)].
        let r3 = satir4(src, 3 * ss + 3);
        let mut r = satir4(src, 4 * ss + 3);
        let mut p2 = cift4(satir4(src, 2 * ss + 3), r3);
        let mut p3 = cift4(r3, r);
        while y < h {
            let r5 = satir4(src, (y + 5) * ss + 3);
            let r6 = satir4(src, (y + 6) * ss + 3);
            let p4 = cift4(r, r5);
            let p5 = cift4(r5, r6);
            let mut t = vmulq_laneq_s16::<2>(p2, f);
            t = vmlaq_laneq_s16::<3>(t, p3, f);
            t = vmlaq_laneq_s16::<4>(t, p4, f);
            t = vmlaq_laneq_s16::<5>(t, p5, f);
            if T::PREP {
                store_i16x8(chunk_mut(T::ara(out), y * 4), vrshrq_n_s16::<2>(t));
            } else {
                yaz_4x2(T::piksel(out), y * os, (y + 1) * os, vqrshrun_n_s16::<6>(t));
            }
            (p2, p3, r) = (p4, p5, r6);
            y += 2;
        }
        return;
    }
    if ALTI {
        // Durum: P(y+1)..P(y+4), r(y+5).
        let r2 = satir4(src, 2 * ss + 3);
        let r3 = satir4(src, 3 * ss + 3);
        let r4 = satir4(src, 4 * ss + 3);
        let mut r = satir4(src, 5 * ss + 3);
        let mut p = [
            cift4(satir4(src, ss + 3), r2),
            cift4(r2, r3),
            cift4(r3, r4),
            cift4(r4, r),
        ];
        while y < h {
            let r6 = satir4(src, (y + 6) * ss + 3);
            let r7 = satir4(src, (y + 7) * ss + 3);
            let p5 = cift4(r, r6);
            let p6 = cift4(r6, r7);
            let mut t = vmulq_laneq_s16::<1>(p[0], f);
            t = vmlaq_laneq_s16::<2>(t, p[1], f);
            t = vmlaq_laneq_s16::<3>(t, p[2], f);
            t = vmlaq_laneq_s16::<4>(t, p[3], f);
            t = vmlaq_laneq_s16::<5>(t, p5, f);
            t = vmlaq_laneq_s16::<6>(t, p6, f);
            if T::PREP {
                store_i16x8(chunk_mut(T::ara(out), y * 4), vrshrq_n_s16::<2>(t));
            } else {
                yaz_4x2(T::piksel(out), y * os, (y + 1) * os, vqrshrun_n_s16::<6>(t));
            }
            p = [p[2], p[3], p5, p6];
            r = r7;
            y += 2;
        }
        return;
    }
    // Durum: P(y)..P(y+5), r(y+6).
    let r1 = satir4(src, ss + 3);
    let r2 = satir4(src, 2 * ss + 3);
    let r3 = satir4(src, 3 * ss + 3);
    let r4 = satir4(src, 4 * ss + 3);
    let r5 = satir4(src, 5 * ss + 3);
    let mut r = satir4(src, 6 * ss + 3);
    let mut p = [
        cift4(satir4(src, 3), r1),
        cift4(r1, r2),
        cift4(r2, r3),
        cift4(r3, r4),
        cift4(r4, r5),
        cift4(r5, r),
    ];
    while y < h {
        let r7 = satir4(src, (y + 7) * ss + 3);
        let r8 = satir4(src, (y + 8) * ss + 3);
        let p6 = cift4(r, r7);
        let p7 = cift4(r7, r8);
        let t = dikey_i16_y([p[0], p[1], p[2], p[3], p[4], p[5], p6, p7], f);
        if T::PREP {
            store_i16x8(chunk_mut(T::ara(out), y * 4), vrshrq_n_s16::<2>(t));
        } else {
            yaz_4x2(T::piksel(out), y * os, (y + 1) * os, vqrshrun_n_s16::<6>(t));
        }
        p = [p[2], p[3], p[4], p[5], p6, p7];
        r = r8;
        y += 2;
    }
}

/// 8 bpc yalnız-dikey, w = 8 (dav1d `put_8tap_v` 8xN düzeni): satır başı tek 8 baytlık
/// yükleme, pencere yazmaçta, tam 8 öğe saklama (kısmi genişlik dağıtımı yok); h <= 4'te
/// 4 musluk (2..5; 4 musluk tablosu); h > 4'te `ALTI` (sharp dışı dikey tablo; girişte
/// sabit `FI` ile derlemede çözülür, h'ye bağlı değil: sharp kodu tek kopya kalır) ise
/// 6 musluk (1..6; dav1d `6tap`), değilse 8 musluk.
#[target_feature(enable = "neon")]
#[inline(never)]
fn dikey8_w8<T: Hedef8, const ALTI: bool>(
    out: &mut [T],
    os: T::Adim,
    src: &[u8],
    ss: usize,
    h: usize,
    fv: &'static [i8; 8],
) {
    let os = T::adim(os);
    let f = satir_katsayi(fv);
    let oku = |o: usize| vreinterpretq_s16_u16(vmovl_u8(load_u8x8(chunk(src, o))));
    let mut yaz = |y: usize, t: int16x8_t| {
        if T::PREP {
            store_i16x8(chunk_mut(T::ara(out), y * 8), vrshrq_n_s16::<2>(t));
        } else {
            store_u8x8(chunk_mut(T::piksel(out), y * os), vqrshrun_n_s16::<6>(t));
        }
    };
    if h <= 4 {
        // Durum: satırlar y+2, y+3, y+4.
        let mut p = [oku(2 * ss + 3), oku(3 * ss + 3), oku(4 * ss + 3)];
        for y in 0..h {
            let n = oku((y + 5) * ss + 3);
            let mut t = vmulq_laneq_s16::<2>(p[0], f);
            t = vmlaq_laneq_s16::<3>(t, p[1], f);
            t = vmlaq_laneq_s16::<4>(t, p[2], f);
            t = vmlaq_laneq_s16::<5>(t, n, f);
            yaz(y, t);
            p = [p[1], p[2], n];
        }
        return;
    }
    if ALTI {
        // Durum: satırlar y+1..y+5.
        let mut p = [
            oku(ss + 3),
            oku(2 * ss + 3),
            oku(3 * ss + 3),
            oku(4 * ss + 3),
            oku(5 * ss + 3),
        ];
        for y in 0..h {
            let n = oku((y + 6) * ss + 3);
            let mut t = vmulq_laneq_s16::<1>(p[0], f);
            t = vmlaq_laneq_s16::<2>(t, p[1], f);
            t = vmlaq_laneq_s16::<3>(t, p[2], f);
            t = vmlaq_laneq_s16::<4>(t, p[3], f);
            t = vmlaq_laneq_s16::<5>(t, p[4], f);
            t = vmlaq_laneq_s16::<6>(t, n, f);
            yaz(y, t);
            p = [p[1], p[2], p[3], p[4], n];
        }
        return;
    }
    // Durum: satırlar y..y+6.
    let mut p = [
        oku(3),
        oku(ss + 3),
        oku(2 * ss + 3),
        oku(3 * ss + 3),
        oku(4 * ss + 3),
        oku(5 * ss + 3),
        oku(6 * ss + 3),
    ];
    for y in 0..h {
        let n = oku((y + 7) * ss + 3);
        yaz(
            y,
            dikey_i16_y([p[0], p[1], p[2], p[3], p[4], p[5], p[6], n], f),
        );
        p = [p[1], p[2], p[3], p[4], p[5], p[6], n];
    }
}

/// `sdot` 4 musluk dizinleri: çıktı `j` için baytlar `j..j + 4`.
const DOT4_IDX: [u8; 16] = [0, 1, 2, 3, 1, 2, 3, 4, 2, 3, 4, 5, 3, 4, 5, 6];

/// DOTPROD 4 musluk yatay katsayı / dizin kümesi (w = 4).
#[derive(Clone, Copy)]
struct Dot4 {
    f: int8x16_t,
    i0: uint8x16_t,
    i1: uint8x16_t,
}

/// w = 4 yatay katsayılar (4 musluklu tablo, 2..5): `sdot` için 4 kez yinelenmiş.
#[target_feature(enable = "neon")]
#[inline]
fn dot4_hazirla(k: &[i8; 8]) -> Dot4 {
    let b = u32::from_ne_bytes([k[2] as u8, k[3] as u8, k[4] as u8, k[5] as u8]);
    let i0 = load_u8x16(&DOT4_IDX);
    Dot4 {
        f: vreinterpretq_s8_u32(vdupq_n_u32(b)),
        i0,
        i1: vaddq_u8(i0, vdupq_n_u8(8)),
    }
}

/// İki satırın 4'er çıktısı, 4 musluk `sdot` (alt yarı `o0` satırı, üst yarı `o1`;
/// `o*` 0. çıktının 2. musluk baytı; akümülatör başlangıcı `sapma`: 8192 + ek yuvarlama).
#[target_feature(enable = "neon,dotprod")]
#[inline]
fn yatay4x2_dot(s: &[u8], o0: usize, o1: usize, d: &Dot4, sapma: int32x4_t) -> int16x8_t {
    let a = vcombine_u8(load_u8x8(chunk(s, o0)), load_u8x8(chunk(s, o1)));
    let v = vreinterpretq_s8_u8(veorq_u8(a, vdupq_n_u8(0x80)));
    let lo = vdotq_s32(sapma, vqtbl1q_s8(v, d.i0), d.f);
    let hi = vdotq_s32(sapma, vqtbl1q_s8(v, d.i1), d.f);
    dar16(lo, hi)
}

/// w = 4 ara değer (iki satır), DOTPROD: `+ 2` yuvarlaması sapmada (8192 + 2), `sshr #2`
/// (Apple'da yuvarlamalı kaydırma pahalı; toplam [-7140, 23460], + 2 i16'da taşmaz).
#[target_feature(enable = "neon,dotprod")]
#[inline]
fn ara4x2_dot(s: &[u8], o0: usize, o1: usize, d: &Dot4) -> int16x8_t {
    vshrq_n_s16::<2>(yatay4x2_dot(s, o0, o1, d, vdupq_n_s32(8194)))
}

/// [`ara4x2_dot`]'ın kısa blok (h <= 4) biçimi: 8192 sapması tek `movi`, `vrshr #2`.
/// `0x2002` `movi` ile kodlanamaz (`mov` + `dup`, genel yazmaçtan aktarım); gecikmesi
/// birkaç satırlık blokta kritik yolda kalıyor (put hv 4x4 +1,3 cyc).
#[target_feature(enable = "neon,dotprod")]
#[inline]
fn ara4x2_dot_kisa(s: &[u8], o0: usize, o1: usize, d: &Dot4) -> int16x8_t {
    vrshrq_n_s16::<2>(yatay4x2_dot(s, o0, o1, d, vdupq_n_s32(8192)))
}

/// w = 4 yalnız-yatay put (iki satır), DOTPROD: `+ 2` sapmada, `sqrshrun #6`.
#[target_feature(enable = "neon,dotprod")]
#[inline]
fn put4x2_dot(s: &[u8], o0: usize, o1: usize, d: &Dot4) -> uint8x8_t {
    vqrshrun_n_s16::<6>(yatay4x2_dot(s, o0, o1, d, vdupq_n_s32(8194)))
}

/// NEON 4 musluk dizinleri: musluk `k` için iki satırın 4'er baytı.
const N4_IDX: [[u8; 8]; 4] = [
    [0, 1, 2, 3, 8, 9, 10, 11],
    [1, 2, 3, 4, 9, 10, 11, 12],
    [2, 3, 4, 5, 10, 11, 12, 13],
    [3, 4, 5, 6, 11, 12, 13, 14],
];

/// w = 4 yatay katsayılar (NEON; `i16` şeritleri 2..5).
#[target_feature(enable = "neon")]
#[inline]
fn n4_hazirla(k: &[i8; 8]) -> int16x8_t {
    satir_katsayi(k)
}

/// İki satırın 4'er çıktısı, 4 musluk `i16` `mla` (NEON; [`yatay8`] ile aynı sonuç).
#[target_feature(enable = "neon")]
#[inline]
fn yatay4x2(s: &[u8], o0: usize, o1: usize, f: &int16x8_t) -> int16x8_t {
    let a = vcombine_u8(load_u8x8(chunk(s, o0)), load_u8x8(chunk(s, o1)));
    let s0 = vreinterpretq_s16_u16(vmovl_u8(vqtbl1_u8(a, load_u8x8(&N4_IDX[0]))));
    let s1 = vreinterpretq_s16_u16(vmovl_u8(vqtbl1_u8(a, load_u8x8(&N4_IDX[1]))));
    let s2 = vreinterpretq_s16_u16(vmovl_u8(vqtbl1_u8(a, load_u8x8(&N4_IDX[2]))));
    let s3 = vreinterpretq_s16_u16(vmovl_u8(vqtbl1_u8(a, load_u8x8(&N4_IDX[3]))));
    let mut t = vmulq_laneq_s16::<2>(s0, *f);
    t = vmlaq_laneq_s16::<3>(t, s1, *f);
    t = vmlaq_laneq_s16::<4>(t, s2, *f);
    vmlaq_laneq_s16::<5>(t, s3, *f)
}

/// w = 4 ara değer (iki satır), NEON: `vrshr #2` (sapmalı `mla` başlangıcı NEON'da
/// `mul`'u `mla`'ya çevirip yavaşlatır; bkz. [`yatay8_yalniz`]).
#[target_feature(enable = "neon")]
#[inline]
fn ara4x2(s: &[u8], o0: usize, o1: usize, f: &int16x8_t) -> int16x8_t {
    vrshrq_n_s16::<2>(yatay4x2(s, o0, o1, f))
}

/// w = 4 yalnız-yatay put (iki satır), NEON.
#[target_feature(enable = "neon")]
#[inline]
fn put4x2(s: &[u8], o0: usize, o1: usize, f: &int16x8_t) -> uint8x8_t {
    vqrshrun_n_s16::<6>(vaddq_s16(yatay4x2(s, o0, o1, f), vdupq_n_s16(2)))
}

/// w = 4 gövdesinin süzgeç satırları tek yazmaçta: düz [`MC_SUBPEL_FILTERS`] satır
/// dizinleri, bit 0..8 yatay, bit 8..16 dikey + 1 (0: yalnız yatay). İki satır başvurusu
/// put'ta 9. argümanı yığına itip girişe çerçeve ve `bl` getiriyordu.
#[derive(Clone, Copy)]
struct W4Suzgec(u32);

impl W4Suzgec {
    /// `tablo` / `m` ([`suzgec_satiri`] düzeni); `my == 0` ise yalnız yatay.
    #[inline(always)]
    fn yeni(yatay_tablo: usize, mx: u8, dikey_tablo: usize, h: usize, my: u8) -> Self {
        let yatay = W4Suzgec::dizin(yatay_tablo, 4, mx);
        let dikey = if my == 0 {
            0
        } else {
            W4Suzgec::dizin(dikey_tablo, h, my) + 1
        };
        Self(yatay | (dikey << 8))
    }

    #[inline(always)]
    fn dizin(tablo: usize, boyut: usize, m: u8) -> u32 {
        let t = if boyut > 4 { tablo } else { 3 + (tablo & 1) };
        (t * 15 + usize::from(m) - 1) as u32
    }

    #[inline(always)]
    fn yatay(self) -> &'static [i8; 8] {
        &MC_SUBPEL_FILTERS.as_flattened()[(self.0 & 0xFF) as usize]
    }

    #[inline(always)]
    fn dikey(self) -> Option<&'static [i8; 8]> {
        match (self.0 >> 8) & 0xFF {
            0 => None,
            d => Some(&MC_SUBPEL_FILTERS.as_flattened()[d as usize - 1]),
        }
    }
}

/// w = 4 yatay ve yatay + dikey gövdesi (`mx != 0`); yatay işlem ISA'ya göre.
macro_rules! w4_govdesi {
    ($ad:ident, $tf:tt, $hazirla:ident, $ara:ident, $ara_kisa:ident, $put:ident) => {
        /// 8 bpc w = 4, `mx != 0`: yatay iki satır / vektör; hv dikeyi satır başı
        /// `int16x4` penceresi (h <= 4'te 4 musluk, diğerlerinde 8).
        #[target_feature(enable = $tf)]
        #[inline(never)]
        fn $ad<T: Hedef8>(
            out: &mut [T],
            os: T::Adim,
            src: &[u8],
            ss: usize,
            h: usize,
            suzgec: W4Suzgec,
        ) {
            let os = T::adim(os);
            let k = $hazirla(suzgec.yatay());
            let mut y = 0;
            let Some(fv_satir) = suzgec.dikey() else {
                while y < h {
                    let (o0, o1) = ((y + 3) * ss + 2, (y + 4) * ss + 2);
                    if T::PREP {
                        store_i16x8(chunk_mut(T::ara(out), y * 4), $ara(src, o0, o1, &k));
                    } else {
                        let r = $put(src, o0, o1, &k);
                        yaz_4x2(T::piksel(out), y * os, (y + 1) * os, r);
                    }
                    y += 2;
                }
                return;
            };
            let fv = satir_katsayi(fv_satir);
            if h <= 4 {
                // Durum: yatay satırlar y+2, y+3, y+4.
                let a = $ara_kisa(src, 2 * ss + 2, 3 * ss + 2, &k);
                let b = $ara_kisa(src, 4 * ss + 2, 5 * ss + 2, &k);
                let mut q = [vget_low_s16(a), vget_high_s16(a), vget_low_s16(b)];
                while y < h {
                    let n = $ara_kisa(src, (y + 5) * ss + 2, (y + 6) * ss + 2, &k);
                    let (r5, r6) = (vget_low_s16(n), vget_high_s16(n));
                    let a = dikey_x4_4([q[0], q[1], q[2], r5], fv);
                    let b = dikey_x4_4([q[1], q[2], r5, r6], fv);
                    w4_yaz::<T>(out, os, y, a, b);
                    q = [q[2], r5, r6];
                    y += 2;
                }
                return;
            }
            if fv_satir[0] == 0 && fv_satir[7] == 0 {
                // 6 musluk (1..6; dış musluklar sıfır: sharp dışı tablolar ve sharp'ın
                // dış muslukları sıfır satırları, sonuç 8 muslukla aynı). Durum: yatay
                // satırlar y+1..y+5.
                let a = $ara(src, ss + 2, 2 * ss + 2, &k);
                let b = $ara(src, 3 * ss + 2, 4 * ss + 2, &k);
                let c = $ara(src, 5 * ss + 2, 6 * ss + 2, &k);
                let mut p = [
                    vget_low_s16(a),
                    vget_high_s16(a),
                    vget_low_s16(b),
                    vget_high_s16(b),
                    vget_low_s16(c),
                ];
                while y < h {
                    let n = $ara(src, (y + 6) * ss + 2, (y + 7) * ss + 2, &k);
                    let (r6, r7) = (vget_low_s16(n), vget_high_s16(n));
                    let a = dikey_x4_6([p[0], p[1], p[2], p[3], p[4], r6], fv);
                    let b = dikey_x4_6([p[1], p[2], p[3], p[4], r6, r7], fv);
                    w4_yaz::<T>(out, os, y, a, b);
                    p = [p[2], p[3], p[4], r6, r7];
                    y += 2;
                }
                return;
            }
            // Durum: yatay satırlar y..y+6 (h >= 8: 6. çiftin 7. satırı aralıkta).
            let a = $ara(src, 2, ss + 2, &k);
            let b = $ara(src, 2 * ss + 2, 3 * ss + 2, &k);
            let c = $ara(src, 4 * ss + 2, 5 * ss + 2, &k);
            let d = $ara(src, 6 * ss + 2, 7 * ss + 2, &k);
            let mut p = [
                vget_low_s16(a),
                vget_high_s16(a),
                vget_low_s16(b),
                vget_high_s16(b),
                vget_low_s16(c),
                vget_high_s16(c),
                vget_low_s16(d),
            ];
            while y < h {
                let n = $ara(src, (y + 7) * ss + 2, (y + 8) * ss + 2, &k);
                let (r7, r8) = (vget_low_s16(n), vget_high_s16(n));
                let a = dikey_x4_8([p[0], p[1], p[2], p[3], p[4], p[5], p[6], r7], fv);
                let b = dikey_x4_8([p[1], p[2], p[3], p[4], p[5], p[6], r7, r8], fv);
                w4_yaz::<T>(out, os, y, a, b);
                p = [p[2], p[3], p[4], p[5], p[6], r7, r8];
                y += 2;
            }
        }
    };
}

/// hv w = 4 iki satır yazımı (`a` = y, `b` = y + 1; `i32` dikey toplamlar).
#[target_feature(enable = "neon")]
#[inline]
fn w4_yaz<T: Hedef8>(out: &mut [T], os: usize, y: usize, a: int32x4_t, b: int32x4_t) {
    if T::PREP {
        let t = vcombine_s16(vrshrn_n_s32::<6>(a), vrshrn_n_s32::<6>(b));
        store_i16x8(chunk_mut(T::ara(out), y * 4), t);
    } else {
        let u = vcombine_u16(vqrshrun_n_s32::<10>(a), vqrshrun_n_s32::<10>(b));
        yaz_4x2(T::piksel(out), y * os, (y + 1) * os, vqmovn_u16(u));
    }
}

w4_govdesi!(
    w4_dot,
    "neon,dotprod",
    dot4_hazirla,
    ara4x2_dot,
    ara4x2_dot_kisa,
    put4x2_dot
);
w4_govdesi!(w4_neon, "neon", n4_hazirla, ara4x2, ara4x2, put4x2);

/// 8 bpc 8-tap gövdesi (yalnız NEON).
#[target_feature(enable = "neon")]
fn sekiz_tap8<const PREP: bool>(
    dst: &mut [u8],
    ds: usize,
    tmp: &mut [i16],
    src: &[u8],
    ss: usize,
    w: usize,
    h: usize,
    mx: u8,
    my: u8,
    filt: Filter2d,
) {
    debug_assert!(mx != 0, "yalnız-dikey yol girişte dağıtılır");
    let fh = satir_katsayi(suzgec_satiri(filt.horizontal_table(), w, mx));
    if my == 0 {
        for y in 0..h {
            let so = (y + 3) * ss;
            let mut x = 0;
            while x < w {
                let t = yatay8(src, so + x, fh);
                if PREP {
                    yaz_i16(tmp, y * w + x, vrshrq_n_s16::<2>(t), w - x);
                } else {
                    let r = vqrshrun_n_s16::<6>(vaddq_s16(t, vdupq_n_s16(2)));
                    yaz_u8(dst, y * ds + x, r, w - x);
                }
                x += 8;
            }
        }
        return;
    }
    let fv = katsayi_v(filt.vertical_table(), h, my);
    hv_dagit::<PREP>(
        dst,
        ds,
        tmp,
        src,
        ss,
        w,
        h,
        fv,
        dikey_alti(filt, h),
        |s, o| vrshrq_n_s16::<2>(yatay8(s, o, fh)),
        |s, o| vrshrq_n_s16::<2>(yatay8(s, o, fh)),
    );
}

// ---------------------------------------------------------------------------
// 8 bpc bilinear
// ---------------------------------------------------------------------------

/// `(16 − m)·a + m·b` (8 piksel, `u16`; `a` = `off`, `b` = `off + 1`).
#[target_feature(enable = "neon")]
#[inline]
fn bilin_yatay8(s: &[u8], off: usize, m: u8) -> uint16x8_t {
    let v = load_u8x16(chunk(s, off));
    let a = vget_low_u8(v);
    let b = vget_low_u8(vextq_u8::<1>(v, v));
    vmlal_u8(vmull_u8(a, vdup_n_u8(16 - m)), b, vdup_n_u8(m))
}

/// `(16 − m)·a + m·b` (16 piksel, iki `u16x8`; `a` = `off`, `b` = `off + 1`; `ka` / `kb`
/// = `16 − m` / `m` yayımı). İki örtüşen yükleme (dav1d `ext` yerine; Apple'da yükleme ucuz).
#[target_feature(enable = "neon")]
#[inline]
fn bilin8_yatay16(
    s: &[u8],
    off: usize,
    ka: uint8x16_t,
    kb: uint8x16_t,
) -> (uint16x8_t, uint16x8_t) {
    let a = load_u8x16(chunk(s, off));
    let b = load_u8x16(chunk(s, off + 1));
    (
        vmlal_u8(
            vmull_u8(vget_low_u8(a), vget_low_u8(ka)),
            vget_low_u8(b),
            vget_low_u8(kb),
        ),
        vmlal_high_u8(vmull_high_u8(a, ka), b, kb),
    )
}

/// Bilinear 16 piksel sonucu yazar. Yalnız-yatay / yalnız-dikey (`HV = false`): `prep`
/// kaydırmasız, `put` `rshrn #4`; hv: `prep` `rshr #4`, `put` `rshrn #8` (dav1d düzeni).
#[target_feature(enable = "neon")]
#[inline]
fn bilin8_yaz16<const PREP: bool, const HV: bool>(
    dst: &mut [u8],
    tmp: &mut [i16],
    d: usize,
    t: usize,
    (lo, hi): (uint16x8_t, uint16x8_t),
) {
    if PREP {
        let (lo, hi) = if HV {
            (vrshrq_n_u16::<4>(lo), vrshrq_n_u16::<4>(hi))
        } else {
            (lo, hi)
        };
        store_i16x8(chunk_mut(tmp, t), vreinterpretq_s16_u16(lo));
        store_i16x8(chunk_mut(tmp, t + 8), vreinterpretq_s16_u16(hi));
    } else {
        let r = if HV {
            vrshrn_high_n_u16::<8>(vrshrn_n_u16::<8>(lo), hi)
        } else {
            vrshrn_high_n_u16::<4>(vrshrn_n_u16::<4>(lo), hi)
        };
        store_u8x16(chunk_mut(dst, d), r);
    }
}

/// Bilinear 8 piksel sonucu tam yazar ([`bilin8_yaz16`] düzeni; `hv` çağrı yerinde sabit).
#[target_feature(enable = "neon")]
#[inline]
fn bilin8_yaz8<const PREP: bool>(
    dst: &mut [u8],
    tmp: &mut [i16],
    d: usize,
    t: usize,
    v: uint16x8_t,
    hv: bool,
) {
    if PREP {
        let v = if hv { vrshrq_n_u16::<4>(v) } else { v };
        store_i16x8(chunk_mut(tmp, t), vreinterpretq_s16_u16(v));
    } else {
        let r = if hv {
            vrshrn_n_u16::<8>(v)
        } else {
            vrshrn_n_u16::<4>(v)
        };
        store_u8x8(chunk_mut(dst, d), r);
    }
}

/// 8 bpc bilinear `put`/`prep` (dav1d `put_bilin_c` / `prep_bilin_c`). Her yol ayrı
/// işlevde: yazmaç ayırımı yollar arasında paylaşılmaz (iç döngüler yığına taşmaz).
#[target_feature(enable = "neon")]
fn bilin8<const PREP: bool>(
    dst: &mut [u8],
    ds: usize,
    tmp: &mut [i16],
    src: &[u8],
    ss: usize,
    w: usize,
    h: usize,
    mx: u8,
    my: u8,
) {
    match (mx != 0, my != 0) {
        (false, false) => {
            sekiz_tap8_dikey_kopya::<PREP>(dst, ds, tmp, src, ss, w, h, 0, Filter2d::Regular)
        }
        (true, false) => bilin8_h::<PREP>(dst, ds, tmp, src, ss, w, h, mx),
        (false, true) => bilin8_v::<PREP>(dst, ds, tmp, src, ss, w, h, my),
        (true, true) => bilin8_hv::<PREP>(dst, ds, tmp, src, ss, w, h, mx, my),
    }
}

/// 8 bpc bilinear yalnız-yatay.
#[target_feature(enable = "neon")]
#[inline(never)]
fn bilin8_h<const PREP: bool>(
    dst: &mut [u8],
    ds: usize,
    tmp: &mut [i16],
    src: &[u8],
    ss: usize,
    w: usize,
    h: usize,
    mx: u8,
) {
    if w >= 16 {
        // 16 piksel şerit, tam saklama (dav1d `bilin_h` 16+ düzeni).
        let (ka, kb) = (vdupq_n_u8(16 - mx), vdupq_n_u8(mx));
        let mut x = 0;
        while x < w {
            for y in 0..h {
                let v = bilin8_yatay16(src, (y + 3) * ss + 3 + x, ka, kb);
                bilin8_yaz16::<PREP, false>(dst, tmp, y * ds + x, y * w + x, v);
            }
            x += 16;
        }
        return;
    }
    if w == 8 {
        // Tam 8 öğe saklama (kısmi genişlik dağıtımı yok).
        for y in 0..h {
            let v = bilin_yatay8(src, (y + 3) * ss + 3, mx);
            bilin8_yaz8::<PREP>(dst, tmp, y * ds, y * 8, v, false);
        }
        return;
    }
    // Sütun şeridi dışta, satır içte (hv düzeni): iç döngü yazmaçta kalır.
    let mut x = 0;
    while x < w {
        for y in 0..h {
            let v = bilin_yatay8(src, (y + 3) * ss + 3 + x, mx);
            if PREP {
                yaz_i16(tmp, y * w + x, vreinterpretq_s16_u16(v), w - x);
            } else {
                yaz_u8(dst, y * ds + x, vrshrn_n_u16::<4>(v), w - x);
            }
        }
        x += 8;
    }
}

/// 8 bpc bilinear yalnız-dikey.
#[target_feature(enable = "neon")]
#[inline(never)]
fn bilin8_v<const PREP: bool>(
    dst: &mut [u8],
    ds: usize,
    tmp: &mut [i16],
    src: &[u8],
    ss: usize,
    w: usize,
    h: usize,
    my: u8,
) {
    if w >= 16 {
        // 16 piksel şerit, önceki satır yazmaçta, tam saklama.
        let (ka, kb) = (vdupq_n_u8(16 - my), vdupq_n_u8(my));
        let mut x = 0;
        while x < w {
            let mut r0 = load_u8x16(chunk(src, 3 * ss + 3 + x));
            for y in 0..h {
                let r1 = load_u8x16(chunk(src, (y + 4) * ss + 3 + x));
                let lo = vmlal_u8(
                    vmull_u8(vget_low_u8(r0), vget_low_u8(ka)),
                    vget_low_u8(r1),
                    vget_low_u8(kb),
                );
                let hi = vmlal_high_u8(vmull_high_u8(r0, ka), r1, kb);
                bilin8_yaz16::<PREP, false>(dst, tmp, y * ds + x, y * w + x, (lo, hi));
                r0 = r1;
            }
            x += 16;
        }
        return;
    }
    // Sütun şeridi dışta; önceki satır yazmaçta taşınır (satır başı tek yükleme).
    let (a, b) = (vdup_n_u8(16 - my), vdup_n_u8(my));
    if w == 8 {
        // Tam 8 öğe saklama.
        let mut r0 = load_u8x8(chunk(src, 3 * ss + 3));
        for y in 0..h {
            let r1 = load_u8x8(chunk(src, (y + 4) * ss + 3));
            let v = vmlal_u8(vmull_u8(r0, a), r1, b);
            bilin8_yaz8::<PREP>(dst, tmp, y * ds, y * 8, v, false);
            r0 = r1;
        }
        return;
    }
    let mut x = 0;
    while x < w {
        let mut r0 = load_u8x8(chunk(src, 3 * ss + 3 + x));
        for y in 0..h {
            let r1 = load_u8x8(chunk(src, (y + 4) * ss + 3 + x));
            let v = vmlal_u8(vmull_u8(r0, a), r1, b);
            if PREP {
                yaz_i16(tmp, y * w + x, vreinterpretq_s16_u16(v), w - x);
            } else {
                yaz_u8(dst, y * ds + x, vrshrn_n_u16::<4>(v), w - x);
            }
            r0 = r1;
        }
        x += 8;
    }
}

/// 8 bpc bilinear yatay + dikey (sık yol; [`bilin8`] içine açılır).
#[target_feature(enable = "neon")]
#[inline]
fn bilin8_hv<const PREP: bool>(
    dst: &mut [u8],
    ds: usize,
    tmp: &mut [i16],
    src: &[u8],
    ss: usize,
    w: usize,
    h: usize,
    mx: u8,
    my: u8,
) {
    let (a, b) = (u16::from(16 - my), u16::from(my));
    if w >= 16 {
        // 16 piksel şerit; önceki satırın yatay ara değeri yazmaçta, tam saklama. Dikey
        // toplam ≤ 16·16·255 = 65 280 (u16'ya sığar).
        let (ka, kb) = (vdupq_n_u8(16 - mx), vdupq_n_u8(mx));
        let mut x = 0;
        while x < w {
            let mut m0 = bilin8_yatay16(src, 3 * ss + 3 + x, ka, kb);
            for y in 0..h {
                let m1 = bilin8_yatay16(src, (y + 4) * ss + 3 + x, ka, kb);
                let v = (
                    vmlaq_n_u16(vmulq_n_u16(m0.0, a), m1.0, b),
                    vmlaq_n_u16(vmulq_n_u16(m0.1, a), m1.1, b),
                );
                bilin8_yaz16::<PREP, true>(dst, tmp, y * ds + x, y * w + x, v);
                m0 = m1;
            }
            x += 16;
        }
        return;
    }
    if w == 8 {
        // Tam 8 öğe saklama.
        let mut m0 = bilin_yatay8(src, 3 * ss + 3, mx);
        for y in 0..h {
            let m1 = bilin_yatay8(src, (y + 4) * ss + 3, mx);
            let v = vmlaq_n_u16(vmulq_n_u16(m0, a), m1, b);
            bilin8_yaz8::<PREP>(dst, tmp, y * ds, y * 8, v, true);
            m0 = m1;
        }
        return;
    }
    let mut x = 0;
    while x < w {
        let mut m0 = bilin_yatay8(src, 3 * ss + 3 + x, mx);
        for y in 0..h {
            let m1 = bilin_yatay8(src, (y + 4) * ss + 3 + x, mx);
            let v = vmlaq_n_u16(vmulq_n_u16(m0, a), m1, b);
            if PREP {
                yaz_i16(
                    tmp,
                    y * w + x,
                    vreinterpretq_s16_u16(vrshrq_n_u16::<4>(v)),
                    w - x,
                );
            } else {
                yaz_u8(dst, y * ds + x, vrshrn_n_u16::<8>(v), w - x);
            }
            m0 = m1;
        }
        x += 8;
    }
}

// ---------------------------------------------------------------------------
// 10/12 bpc `put` / `prep` (8-tap + bilinear)
// ---------------------------------------------------------------------------

/// 10/12 bpc 8-tap `put`/`prep` dağıtımı (giriş gövdelerinden satır içi): her yol ayrı
/// işlevde, böylece yığın çerçevesi ve yazmaç ayırımı yollar arasında paylaşılmaz.
#[target_feature(enable = "neon")]
#[inline]
fn sekiz_tap16<const BPC: u32, const PREP: bool>(
    dst: &mut [u8],
    ds: usize,
    tmp: &mut [i16],
    src: &[u8],
    ss: usize,
    w: usize,
    h: usize,
    mx: u8,
    my: u8,
    filt: Filter2d,
) {
    match (mx != 0, my != 0) {
        (false, false) => {
            if PREP {
                prep_kopya16::<BPC>(tmp, src, ss, w, h);
            } else {
                kopya::<2>(dst, ds, src, ss, w, h);
            }
        }
        (true, false) => yatay16_yol::<BPC, PREP>(dst, ds, tmp, src, ss, w, h, mx, filt),
        (false, true) => dikey16_yol::<BPC, PREP>(dst, ds, tmp, src, ss, w, h, my, filt),
        (true, true) => hv16_yol::<BPC, PREP>(dst, ds, tmp, src, ss, w, h, mx, my, filt),
    }
}

/// 10/12 bpc `prep` kopyası (dav1d `prep_neon`): `tmp = (p << ib) − 8192`, genişliğe göre
/// sabit boyutlu kollar ([`prep_cift`] düzeni; w = 2 / w = 4'te iki satır tek vektörde).
#[target_feature(enable = "neon")]
#[inline(never)]
fn prep_kopya16<const BPC: u32>(tmp: &mut [i16], src: &[u8], ss: usize, w: usize, h: usize) {
    debug_assert!(h.is_multiple_of(2));
    let ib = vdupq_n_s16(14 - BPC as i16);
    let b16 = vdupq_n_s16(8192);
    let donus = |p: int16x8_t| vsubq_s16(vshlq_s16(p, ib), b16);
    let (s0, n) = (3 * ss + 6, w * h);
    match w {
        2 => prep_cift::<4, 4>(tmp, src, ss, s0, n, |t, a, b| {
            let p = vcreate_s16(
                u64::from(u32::from_ne_bytes(*a)) | (u64::from(u32::from_ne_bytes(*b)) << 32),
            );
            let v = vsub_s16(vshl_s16(p, vget_low_s16(ib)), vget_low_s16(b16));
            let u = vget_lane_u64::<0>(vreinterpret_u64_s16(v));
            *t = [
                u as i16,
                (u >> 16) as i16,
                (u >> 32) as i16,
                (u >> 48) as i16,
            ];
        }),
        4 => prep_cift::<8, 8>(tmp, src, ss, s0, n, |t, a, b| {
            let p = vcombine_s16(
                vcreate_s16(u64::from_ne_bytes(*a)),
                vcreate_s16(u64::from_ne_bytes(*b)),
            );
            store_i16x8(t, donus(p));
        }),
        8 => prep_cift::<16, 16>(tmp, src, ss, s0, n, |t, a, b| {
            store_i16x8(chunk_mut(t, 0), donus(oku_p16(a, 0)));
            store_i16x8(chunk_mut(t, 8), donus(oku_p16(b, 0)));
        }),
        16 => prep_cift::<32, 32>(tmp, src, ss, s0, n, |t, a, b| {
            prep16_satir(t, 0, a, donus);
            prep16_satir(t, 16, b, donus);
        }),
        32 => prep_cift::<64, 64>(tmp, src, ss, s0, n, |t, a, b| {
            prep16_satir(t, 0, a, donus);
            prep16_satir(t, 32, b, donus);
        }),
        64 => prep_cift::<128, 128>(tmp, src, ss, s0, n, |t, a, b| {
            prep16_satir(t, 0, a, donus);
            prep16_satir(t, 64, b, donus);
        }),
        128 => prep_cift::<256, 256>(tmp, src, ss, s0, n, |t, a, b| {
            prep16_satir(t, 0, a, donus);
            prep16_satir(t, 128, b, donus);
        }),
        _ => prep_kopya_genel(
            tmp,
            src,
            ss,
            s0,
            w,
            h,
            |p, _| ((i32::from(u16::from_ne_bytes([p[0], p[1]])) << (14 - BPC)) - 8192) as i16,
            2,
        ),
    }
}

/// 10/12 bpc `prep` satırı: `B` bayt (`B / 2` piksel) dönüşümle `t[o..o + B / 2]`'ye.
#[target_feature(enable = "neon")]
#[inline]
fn prep16_satir<const B: usize, const T: usize>(
    t: &mut [i16; T],
    o: usize,
    s: &[u8; B],
    donus: impl Fn(int16x8_t) -> int16x8_t,
) {
    let mut k = 0;
    while k < B {
        store_i16x8(chunk_mut(t, o + k / 2), donus(oku_p16(s, k)));
        k += 16;
    }
}

/// [`yatay16`] katsayıları tek yazmaçta (`laneq`; satır başı skaler katsayı yüklemesi yok).
macro_rules! yatay_adim16_y {
    ($lo:ident, $hi:ident, $a:ident, $b:ident, $f:ident, $($k:literal)*) => {
        $(
            let e = vextq_s16::<$k>($a, $b);
            $lo = vmlal_laneq_s16::<$k>($lo, vget_low_s16(e), $f);
            $hi = vmlal_high_laneq_s16::<$k>($hi, e, $f);
        )*
    };
}

/// 10/12 bpc yatay 8-tap, katsayılar tek `int16x8` yazmaçta: 8 çıktı, `i32` (alt 4, üst 4).
#[target_feature(enable = "neon")]
#[inline]
fn yatay16_y(s: &[u8], off: usize, f: int16x8_t) -> (int32x4_t, int32x4_t) {
    yatay16_ab8(oku_p16(s, off), oku_p16(s, off + 16), f)
}

/// [`yatay16_y`] çekirdeği: `a` = pikseller 0..7, `b` = 8..15.
#[target_feature(enable = "neon")]
#[inline]
fn yatay16_ab8(a: int16x8_t, b: int16x8_t, f: int16x8_t) -> (int32x4_t, int32x4_t) {
    let mut lo = vmull_laneq_s16::<0>(vget_low_s16(a), f);
    let mut hi = vmull_high_laneq_s16::<0>(a, f);
    yatay_adim16_y!(lo, hi, a, b, f, 1 2 3 4 5 6 7);
    (lo, hi)
}

/// 10/12 bpc yatay 6 musluk (1..6; dış muslukları sıfır olan tablolar), katsayılar tek
/// yazmaçta.
#[target_feature(enable = "neon")]
#[inline]
fn yatay16_y6(s: &[u8], off: usize, f: int16x8_t) -> (int32x4_t, int32x4_t) {
    yatay16_ab6(oku_p16(s, off), oku_p16(s, off + 16), f)
}

/// [`yatay16_y6`] çekirdeği: `a` = pikseller 0..7, `b` = 8..15.
#[target_feature(enable = "neon")]
#[inline]
fn yatay16_ab6(a: int16x8_t, b: int16x8_t, f: int16x8_t) -> (int32x4_t, int32x4_t) {
    let e = vextq_s16::<1>(a, b);
    let mut lo = vmull_laneq_s16::<1>(vget_low_s16(e), f);
    let mut hi = vmull_high_laneq_s16::<1>(e, f);
    yatay_adim16_y!(lo, hi, a, b, f, 2 3 4 5 6);
    (lo, hi)
}

/// Yatay 8 ya da 6 musluk (`H6`: dış musluklar sıfır).
#[target_feature(enable = "neon")]
#[inline]
fn yatay16_s<const H6: bool>(s: &[u8], off: usize, f: int16x8_t) -> (int32x4_t, int32x4_t) {
    if H6 {
        yatay16_y6(s, off, f)
    } else {
        yatay16_y(s, off, f)
    }
}

/// [`yatay16_s`] çekirdeği (yüklenmiş iki vektör).
#[target_feature(enable = "neon")]
#[inline]
fn yatay16_ab<const H6: bool>(a: int16x8_t, b: int16x8_t, f: int16x8_t) -> (int32x4_t, int32x4_t) {
    if H6 {
        yatay16_ab6(a, b, f)
    } else {
        yatay16_ab8(a, b, f)
    }
}

/// Yatay süzgeç 6 musluklu mu (sharp dışı tablolar ya da `w ≤ 4`'teki 4 musluk tablosu)?
#[inline]
const fn yatay_alti(filt: Filter2d, w: usize) -> bool {
    filt.horizontal_table() != 2 || w <= 4
}

/// 10/12 bpc yalnız-yatay dağıtımı (musluk sayısı derleme zamanına taşınır).
#[target_feature(enable = "neon")]
#[inline]
fn yatay16_yol<const BPC: u32, const PREP: bool>(
    dst: &mut [u8],
    ds: usize,
    tmp: &mut [i16],
    src: &[u8],
    ss: usize,
    w: usize,
    h: usize,
    mx: u8,
    filt: Filter2d,
) {
    if yatay_alti(filt, w) {
        yatay16_govde::<BPC, PREP, true>(dst, ds, tmp, src, ss, w, h, mx, filt);
    } else {
        yatay16_govde::<BPC, PREP, false>(dst, ds, tmp, src, ss, w, h, mx, filt);
    }
}

/// 10/12 bpc yalnız-yatay gövdesi (w ≥ 8): satır dilimleri bir kez ayrılır, kaynak 16
/// baytlık parçalar (`windows(2)` ile ardışık çift), hedef 8 piksellik sabit parçalar;
/// iç döngüde sınır denetimi ve kısmi yazım dalı yok.
#[target_feature(enable = "neon")]
#[inline(never)]
fn yatay16_govde<const BPC: u32, const PREP: bool, const H6: bool>(
    dst: &mut [u8],
    ds: usize,
    tmp: &mut [i16],
    src: &[u8],
    ss: usize,
    w: usize,
    h: usize,
    mx: u8,
    filt: Filter2d,
) {
    let sh = BPC as i32 - 8; // 6 − intermediate_bits
    let maxv = vdupq_n_u16(((1u32 << BPC) - 1) as u16);
    let bias = vdupq_n_s32(8192);
    let nsh = vdupq_n_s32(-sh);
    let f = katsayi_v(filt.horizontal_table(), w, mx);
    let c = vdupq_n_s32(32 + ((1 << sh) >> 1));
    debug_assert!(
        w >= 8 && w.is_multiple_of(8),
        "w <= 4 girişte dar yola dağıtılır"
    );
    for y in 0..h {
        let so = (y + 3) * ss;
        let r = src[so..so + 2 * w + 16].as_chunks::<16>().0;
        if PREP {
            let t = tmp[y * w..y * w + w].as_chunks_mut::<8>().0;
            for (t8, ab) in t.iter_mut().zip(r.windows(2)) {
                let (lo, hi) = yatay16_ab::<H6>(oku_p16(&ab[0], 0), oku_p16(&ab[1], 0), f);
                let lo = vsubq_s32(vrshlq_s32(lo, nsh), bias);
                let hi = vsubq_s32(vrshlq_s32(hi, nsh), bias);
                store_i16x8(t8, dar16(lo, hi));
            }
        } else {
            let d = dst[y * ds..y * ds + 2 * w].as_chunks_mut::<16>().0;
            for (d16, ab) in d.iter_mut().zip(r.windows(2)) {
                let (lo, hi) = yatay16_ab::<H6>(oku_p16(&ab[0], 0), oku_p16(&ab[1], 0), f);
                let lo = vshrq_n_s32::<6>(vaddq_s32(lo, c));
                let hi = vshrq_n_s32::<6>(vaddq_s32(hi, c));
                store_u8x16(d16, vreinterpretq_u8_u16(kirp16(lo, hi, maxv)));
            }
        }
    }
}

/// 10/12 bpc yalnız-dikey dağıtımı.
#[target_feature(enable = "neon")]
#[inline]
fn dikey16_yol<const BPC: u32, const PREP: bool>(
    dst: &mut [u8],
    ds: usize,
    tmp: &mut [i16],
    src: &[u8],
    ss: usize,
    w: usize,
    h: usize,
    my: u8,
    filt: Filter2d,
) {
    if dikey_alti(filt, h) {
        dikey16_govde::<BPC, PREP, true>(dst, ds, tmp, src, ss, w, h, my, filt);
    } else {
        dikey16_govde::<BPC, PREP, false>(dst, ds, tmp, src, ss, w, h, my, filt);
    }
}

/// 10/12 bpc yalnız-dikey çıktı dönüşümü (`put`: kırpılmış piksel; `prep`: ara değer
/// bitleri `u16` olarak).
#[target_feature(enable = "neon")]
#[inline]
fn dikey16_cikti<const BPC: u32, const PREP: bool>(lo: int32x4_t, hi: int32x4_t) -> uint16x8_t {
    if PREP {
        let nsh = vdupq_n_s32(8 - BPC as i32);
        let bias = vdupq_n_s32(8192);
        let lo = vsubq_s32(vrshlq_s32(lo, nsh), bias);
        let hi = vsubq_s32(vrshlq_s32(hi, nsh), bias);
        vreinterpretq_u16_s16(dar16(lo, hi))
    } else {
        let maxv = vdupq_n_u16(((1u32 << BPC) - 1) as u16);
        kirp16(vrshrq_n_s32::<6>(lo), vrshrq_n_s32::<6>(hi), maxv)
    }
}

/// 8 çıktıyı (`put`: `dst` bayt konumu `d`; `prep`: `tmp` öğe konumu `t`) yazar.
#[target_feature(enable = "neon")]
#[inline]
fn yaz16_8<const PREP: bool>(dst: &mut [u8], d: usize, tmp: &mut [i16], t: usize, v: uint16x8_t) {
    if PREP {
        store_i16x8(chunk_mut(tmp, t), vreinterpretq_s16_u16(v));
    } else {
        store_u8x16(chunk_mut(dst, d), vreinterpretq_u8_u16(v));
    }
}

/// 16 çıktıyı tek parça denetimiyle yazar (`a` = ilk 8, `b` = sonraki 8).
#[target_feature(enable = "neon")]
#[inline]
fn yaz16_16<const PREP: bool>(
    dst: &mut [u8],
    d: usize,
    tmp: &mut [i16],
    t: usize,
    a: uint16x8_t,
    b: uint16x8_t,
) {
    if PREP {
        let t = chunk_mut::<i16, 16>(tmp, t);
        store_i16x8(chunk_mut(t, 0), vreinterpretq_s16_u16(a));
        store_i16x8(chunk_mut(t, 8), vreinterpretq_s16_u16(b));
    } else {
        let d = chunk_mut::<u8, 32>(dst, d);
        store_u8x16(chunk_mut(d, 0), vreinterpretq_u8_u16(a));
        store_u8x16(chunk_mut(d, 16), vreinterpretq_u8_u16(b));
    }
}

/// Dikey 8 ya da 6 musluk (`V6`: pencerenin ilk 6 öğesi, musluklar 1..6).
#[target_feature(enable = "neon")]
#[inline]
fn dikey16_s<const V6: bool>(p: [int16x8_t; 8], f: int16x8_t) -> (int32x4_t, int32x4_t) {
    if V6 {
        dikey_i32_y6([p[0], p[1], p[2], p[3], p[4], p[5]], f)
    } else {
        dikey_i32_y(p, f)
    }
}

/// Pencereye bir satır ekler (`V6`: 6 satırlık pencere, son iki öğe kullanılmaz).
#[inline(always)]
fn kaydir16<const V6: bool>(p: [int16x8_t; 8], yeni: int16x8_t) -> [int16x8_t; 8] {
    if V6 {
        [p[1], p[2], p[3], p[4], p[5], yeni, p[7], p[7]]
    } else {
        kaydir_y(p, yeni)
    }
}

/// 10/12 bpc yalnız-dikey gövdesi (w ≥ 8): piksel pencereleri yazmaçta, katsayılar tek
/// yazmaçta, adım başı iki satır (`h` çift; pencere iki satırda bir kayar). w ≥ 16'da 16
/// piksellik şeritler (satır başı tek 32 baytlık yükleme ve yazım denetimi, iki pencere),
/// w = 8'de tek şerit. `V6`'da 6 musluk (pencere 6 satır, 1..6).
#[target_feature(enable = "neon")]
#[inline(never)]
fn dikey16_govde<const BPC: u32, const PREP: bool, const V6: bool>(
    dst: &mut [u8],
    ds: usize,
    tmp: &mut [i16],
    src: &[u8],
    ss: usize,
    w: usize,
    h: usize,
    my: u8,
    filt: Filter2d,
) {
    debug_assert!(
        w >= 8 && w.is_multiple_of(8),
        "w <= 4 girişte dar yola dağıtılır"
    );
    let f = katsayi_v(filt.vertical_table(), h, my);
    // Pencerenin ilk satırı: V6'da satır 1 (musluk 1), değilse satır 0; `n` satır önyüklenir.
    let (ilk, n) = if V6 { (1, 5) } else { (0, 7) };
    let z = vdupq_n_s16(0);
    let mut x = 0;
    while x + 16 <= w {
        let o = 2 * (x + 3);
        let mut a = [z; 8];
        let mut b = [z; 8];
        for k in 0..n {
            let r = chunk::<u8, 32>(src, (ilk + k) * ss + o);
            a[k + 1] = oku_p16(r, 0);
            b[k + 1] = oku_p16(r, 16);
        }
        let mut y = 0;
        while y < h {
            for yy in [y, y + 1] {
                let r = chunk::<u8, 32>(src, (yy + ilk + n) * ss + o);
                a = kaydir16::<V6>(a, oku_p16(r, 0));
                b = kaydir16::<V6>(b, oku_p16(r, 16));
                let (lo, hi) = dikey16_s::<V6>(a, f);
                let va = dikey16_cikti::<BPC, PREP>(lo, hi);
                let (lo, hi) = dikey16_s::<V6>(b, f);
                let vb = dikey16_cikti::<BPC, PREP>(lo, hi);
                yaz16_16::<PREP>(dst, yy * ds + 2 * x, tmp, yy * w + x, va, vb);
            }
            y += 2;
        }
        x += 16;
    }
    if x < w {
        let o = 2 * (x + 3);
        let mut a = [z; 8];
        for k in 0..n {
            a[k + 1] = oku_p16(src, (ilk + k) * ss + o);
        }
        for y in 0..h {
            a = kaydir16::<V6>(a, oku_p16(src, (y + ilk + n) * ss + o));
            let (lo, hi) = dikey16_s::<V6>(a, f);
            let v = dikey16_cikti::<BPC, PREP>(lo, hi);
            yaz16_8::<PREP>(dst, y * ds + 2 * x, tmp, y * w + x, v);
        }
    }
}

/// 10/12 bpc yatay + dikey dağıtımı (iki geçişin musluk sayısı derleme zamanına taşınır).
#[target_feature(enable = "neon")]
#[inline]
fn hv16_yol<const BPC: u32, const PREP: bool>(
    dst: &mut [u8],
    ds: usize,
    tmp: &mut [i16],
    src: &[u8],
    ss: usize,
    w: usize,
    h: usize,
    mx: u8,
    my: u8,
    filt: Filter2d,
) {
    match (yatay_alti(filt, w), dikey_alti(filt, h)) {
        (true, true) => {
            hv16_govde::<BPC, PREP, true, true>(dst, ds, tmp, src, ss, w, h, mx, my, filt)
        }
        (true, false) => {
            hv16_govde::<BPC, PREP, true, false>(dst, ds, tmp, src, ss, w, h, mx, my, filt)
        }
        (false, true) => {
            hv16_govde::<BPC, PREP, false, true>(dst, ds, tmp, src, ss, w, h, mx, my, filt)
        }
        (false, false) => {
            hv16_govde::<BPC, PREP, false, false>(dst, ds, tmp, src, ss, w, h, mx, my, filt)
        }
    }
}

/// 10/12 bpc hv çıktı dönüşümü (`put`: kırpılmış piksel; `prep`: ara değer bitleri).
#[target_feature(enable = "neon")]
#[inline]
fn hv16_cikti<const BPC: u32, const PREP: bool>(lo: int32x4_t, hi: int32x4_t) -> uint16x8_t {
    if PREP {
        let bias = vdupq_n_s32(8192);
        let lo = vsubq_s32(vrshrq_n_s32::<6>(lo), bias);
        let hi = vsubq_s32(vrshrq_n_s32::<6>(hi), bias);
        vreinterpretq_u16_s16(dar16(lo, hi))
    } else {
        let maxv = vdupq_n_u16(((1u32 << BPC) - 1) as u16);
        let nsv = vdupq_n_s32(-(6 + 14 - BPC as i32));
        kirp16(vrshlq_s32(lo, nsv), vrshlq_s32(hi, nsv), maxv)
    }
}

/// 10/12 bpc yatay + dikey gövdesi (w ≥ 8): ara satır pencereleri (`i16`) yazmaçta, satır
/// başı bir yeni yatay satır; w ≥ 16'da 16 piksellik şeritler (satır başı tek 48 baytlık
/// yükleme denetimi, iki pencere, adım başı iki satır), w = 8'de tek şerit. `H6` / `V6`'da
/// yatay / dikey 6 musluk (dav1d `6tap_hv`).
#[target_feature(enable = "neon")]
#[inline(never)]
fn hv16_govde<const BPC: u32, const PREP: bool, const H6: bool, const V6: bool>(
    dst: &mut [u8],
    ds: usize,
    tmp: &mut [i16],
    src: &[u8],
    ss: usize,
    w: usize,
    h: usize,
    mx: u8,
    my: u8,
    filt: Filter2d,
) {
    debug_assert!(
        w >= 8 && w.is_multiple_of(8),
        "w <= 4 girişte dar yola dağıtılır"
    );
    let nsh = vdupq_n_s32(8 - BPC as i32);
    let fh = katsayi_v(filt.horizontal_table(), w, mx);
    let fv = katsayi_v(filt.vertical_table(), h, my);
    let ara = |lo: int32x4_t, hi: int32x4_t| dar16(vrshlq_s32(lo, nsh), vrshlq_s32(hi, nsh));
    // 16 piksellik ara satır (iki vektör) `j` satırından.
    let ara16 = |j: usize, x: usize| {
        let r = chunk::<u8, 48>(src, j * ss + 2 * x);
        let (va, vb, vc) = (oku_p16(r, 0), oku_p16(r, 16), oku_p16(r, 32));
        let (lo, hi) = yatay16_ab::<H6>(va, vb, fh);
        let a = ara(lo, hi);
        let (lo, hi) = yatay16_ab::<H6>(vb, vc, fh);
        (a, ara(lo, hi))
    };
    let ara8 = |j: usize, x: usize| {
        let (lo, hi) = yatay16_s::<H6>(src, j * ss + 2 * x, fh);
        ara(lo, hi)
    };
    let (ilk, n) = if V6 { (1, 5) } else { (0, 7) };
    let z = vdupq_n_s16(0);
    let mut x = 0;
    while x + 16 <= w {
        let mut a = [z; 8];
        let mut b = [z; 8];
        for k in 0..n {
            (a[k + 1], b[k + 1]) = ara16(ilk + k, x);
        }
        let mut y = 0;
        while y < h {
            for yy in [y, y + 1] {
                let (na, nb) = ara16(yy + ilk + n, x);
                a = kaydir16::<V6>(a, na);
                b = kaydir16::<V6>(b, nb);
                let (lo, hi) = dikey16_s::<V6>(a, fv);
                let va = hv16_cikti::<BPC, PREP>(lo, hi);
                let (lo, hi) = dikey16_s::<V6>(b, fv);
                let vb = hv16_cikti::<BPC, PREP>(lo, hi);
                yaz16_16::<PREP>(dst, yy * ds + 2 * x, tmp, yy * w + x, va, vb);
            }
            y += 2;
        }
        x += 16;
    }
    if x < w {
        let mut a = [z; 8];
        for k in 0..n {
            a[k + 1] = ara8(ilk + k, x);
        }
        for y in 0..h {
            a = kaydir16::<V6>(a, ara8(y + ilk + n, x));
            let (lo, hi) = dikey16_s::<V6>(a, fv);
            let v = hv16_cikti::<BPC, PREP>(lo, hi);
            yaz16_8::<PREP>(dst, y * ds + 2 * x, tmp, y * w + x, v);
        }
    }
}

// ---------------------------------------------------------------------------
// 10/12 bpc w <= 4: iki satır bir vektörde
// ---------------------------------------------------------------------------

/// 4 adet 16 bpc piksel (8 bayt) `i16x4` olarak.
#[target_feature(enable = "neon")]
#[inline]
fn oku_p16x4(s: &[u8], off: usize) -> int16x4_t {
    vreinterpret_s16_u8(load_u8x8(chunk(s, off)))
}

/// İki satırın 4'er yatay 4 musluk (2..5) toplamı, `i32` (alt = `o0` satırı, üst = `o1`;
/// `o*` 0. çıktının 0. musluk pikselinin bayt konumu).
#[target_feature(enable = "neon")]
#[inline]
fn yatay16_4x2(s: &[u8], o0: usize, o1: usize, f: int16x8_t) -> (int32x4_t, int32x4_t) {
    let a = oku_p16(s, o0 + 4);
    let b = oku_p16(s, o1 + 4);
    let (al, ah) = (vget_low_s16(a), vget_high_s16(a));
    let (bl, bh) = (vget_low_s16(b), vget_high_s16(b));
    let mut lo = vmull_laneq_s16::<2>(al, f);
    let mut hi = vmull_laneq_s16::<2>(bl, f);
    lo = vmlal_laneq_s16::<3>(lo, vext_s16::<1>(al, ah), f);
    hi = vmlal_laneq_s16::<3>(hi, vext_s16::<1>(bl, bh), f);
    lo = vmlal_laneq_s16::<4>(lo, vext_s16::<2>(al, ah), f);
    hi = vmlal_laneq_s16::<4>(hi, vext_s16::<2>(bl, bh), f);
    lo = vmlal_laneq_s16::<5>(lo, vext_s16::<3>(al, ah), f);
    hi = vmlal_laneq_s16::<5>(hi, vext_s16::<3>(bl, bh), f);
    (lo, hi)
}

/// İki satırı yazar (`put`): alt yarı `y` satırına, üst yarı `y + 1`'e; `w` = 4 ya da 2.
#[target_feature(enable = "neon")]
#[inline]
fn yaz_u16_x2(dst: &mut [u8], ds: usize, y: usize, v: uint16x8_t, w: usize) {
    if w == 4 {
        let q = vreinterpretq_u64_u16(v);
        *chunk_mut::<u8, 8>(dst, y * ds) = vgetq_lane_u64::<0>(q).to_ne_bytes();
        *chunk_mut::<u8, 8>(dst, (y + 1) * ds) = vgetq_lane_u64::<1>(q).to_ne_bytes();
    } else {
        let q = vreinterpretq_u32_u16(v);
        *chunk_mut::<u8, 4>(dst, y * ds) = vgetq_lane_u32::<0>(q).to_ne_bytes();
        *chunk_mut::<u8, 4>(dst, (y + 1) * ds) = vgetq_lane_u32::<2>(q).to_ne_bytes();
    }
}

/// İki satırı yazar (`prep`, `tmp` satırları bitişik): alt yarı `y`, üst yarı `y + 1`.
#[target_feature(enable = "neon")]
#[inline]
fn yaz_i16_x2(tmp: &mut [i16], y: usize, v: int16x8_t, w: usize) {
    if w == 4 {
        store_i16x8(chunk_mut(tmp, y * 4), v);
    } else {
        let q = vreinterpretq_u32_s16(v);
        let u = vgetq_lane_u64::<0>(vreinterpretq_u64_u32(vuzp1q_u32(q, q)));
        let d = chunk_mut::<i16, 4>(tmp, y * 2);
        d[0] = u as i16;
        d[1] = (u >> 16) as i16;
        d[2] = (u >> 32) as i16;
        d[3] = (u >> 48) as i16;
    }
}

/// 10/12 bpc w <= 4 dağıtımı (`mx | my != 0`; girişte [`sekiz_tap16`]'dan önce seçilir):
/// üç yol tek ayrı işlevde, böylece [`sekiz_tap16`] girişlere satır içi alınacak kadar
/// küçük kalır.
#[target_feature(enable = "neon")]
#[inline]
fn dar16_yol<const BPC: u32, const PREP: bool>(
    dst: &mut [u8],
    ds: usize,
    tmp: &mut [i16],
    src: &[u8],
    ss: usize,
    w: usize,
    h: usize,
    mx: u8,
    my: u8,
    filt: Filter2d,
) {
    if my == 0 {
        yatay16_w4::<BPC, PREP>(dst, ds, tmp, src, ss, w, h, mx, filt)
    } else if mx == 0 {
        dikey16_w4::<BPC, PREP>(dst, ds, tmp, src, ss, w, h, my, filt)
    } else {
        hv16_w4::<BPC, PREP>(dst, ds, tmp, src, ss, w, h, mx, my, filt)
    }
}

/// 10/12 bpc w <= 4 yalnız-yatay: iki satır / vektör, 4 musluk.
#[target_feature(enable = "neon")]
#[inline]
fn yatay16_w4<const BPC: u32, const PREP: bool>(
    dst: &mut [u8],
    ds: usize,
    tmp: &mut [i16],
    src: &[u8],
    ss: usize,
    w: usize,
    h: usize,
    mx: u8,
    filt: Filter2d,
) {
    let sh = BPC as i32 - 8;
    let f = katsayi_v(filt.horizontal_table(), w, mx);
    let mut y = 0;
    while y < h {
        let (lo, hi) = yatay16_4x2(src, (y + 3) * ss, (y + 4) * ss, f);
        if PREP {
            let nsh = vdupq_n_s32(-sh);
            let bias = vdupq_n_s32(8192);
            let lo = vsubq_s32(vrshlq_s32(lo, nsh), bias);
            let hi = vsubq_s32(vrshlq_s32(hi, nsh), bias);
            yaz_i16_x2(tmp, y, dar16(lo, hi), w);
        } else {
            let maxv = vdupq_n_u16(((1u32 << BPC) - 1) as u16);
            let c = vdupq_n_s32(32 + ((1 << sh) >> 1));
            let lo = vshrq_n_s32::<6>(vaddq_s32(lo, c));
            let hi = vshrq_n_s32::<6>(vaddq_s32(hi, c));
            yaz_u16_x2(dst, ds, y, kirp16(lo, hi, maxv), w);
        }
        y += 2;
    }
}

/// w <= 4 yalnız-dikey iki satır çıktısı (`a` = y, `b` = y + 1).
#[target_feature(enable = "neon")]
#[inline]
fn dikey16_yaz_x2<const BPC: u32, const PREP: bool>(
    dst: &mut [u8],
    ds: usize,
    tmp: &mut [i16],
    w: usize,
    y: usize,
    a: int32x4_t,
    b: int32x4_t,
) {
    if PREP {
        let nsh = vdupq_n_s32(8 - BPC as i32);
        let bias = vdupq_n_s32(8192);
        let a = vsubq_s32(vrshlq_s32(a, nsh), bias);
        let b = vsubq_s32(vrshlq_s32(b, nsh), bias);
        yaz_i16_x2(tmp, y, dar16(a, b), w);
    } else {
        let maxv = vdupq_n_u16(((1u32 << BPC) - 1) as u16);
        let v = kirp16(vrshrq_n_s32::<6>(a), vrshrq_n_s32::<6>(b), maxv);
        yaz_u16_x2(dst, ds, y, v, w);
    }
}

/// 10/12 bpc w <= 4 yalnız-dikey: satır başı 8 baytlık yükleme (`i16x4` penceresi), iki
/// satır / adım; h <= 4'te 4 musluk (2..5), sharp dışında 6 (1..6), diğerlerinde 8.
#[target_feature(enable = "neon")]
#[inline]
fn dikey16_w4<const BPC: u32, const PREP: bool>(
    dst: &mut [u8],
    ds: usize,
    tmp: &mut [i16],
    src: &[u8],
    ss: usize,
    w: usize,
    h: usize,
    my: u8,
    filt: Filter2d,
) {
    let f = katsayi_v(filt.vertical_table(), h, my);
    let r = |j: usize| oku_p16x4(src, j * ss + 6);
    let mut y = 0;
    if h <= 4 {
        let mut q = [r(2), r(3), r(4)];
        while y < h {
            let (r5, r6) = (r(y + 5), r(y + 6));
            let a = dikey_x4_4([q[0], q[1], q[2], r5], f);
            let b = dikey_x4_4([q[1], q[2], r5, r6], f);
            dikey16_yaz_x2::<BPC, PREP>(dst, ds, tmp, w, y, a, b);
            q = [q[2], r5, r6];
            y += 2;
        }
        return;
    }
    if dikey_alti(filt, h) {
        let mut p = [r(1), r(2), r(3), r(4), r(5)];
        while y < h {
            let (r6, r7) = (r(y + 6), r(y + 7));
            let a = dikey_x4_6([p[0], p[1], p[2], p[3], p[4], r6], f);
            let b = dikey_x4_6([p[1], p[2], p[3], p[4], r6, r7], f);
            dikey16_yaz_x2::<BPC, PREP>(dst, ds, tmp, w, y, a, b);
            p = [p[2], p[3], p[4], r6, r7];
            y += 2;
        }
        return;
    }
    let mut p = [r(0), r(1), r(2), r(3), r(4), r(5), r(6)];
    while y < h {
        let (r7, r8) = (r(y + 7), r(y + 8));
        let a = dikey_x4_8([p[0], p[1], p[2], p[3], p[4], p[5], p[6], r7], f);
        let b = dikey_x4_8([p[1], p[2], p[3], p[4], p[5], p[6], r7, r8], f);
        dikey16_yaz_x2::<BPC, PREP>(dst, ds, tmp, w, y, a, b);
        p = [p[2], p[3], p[4], p[5], p[6], r7, r8];
        y += 2;
    }
}

/// w <= 4 hv iki satır çıktısı (`a` = y, `b` = y + 1).
#[target_feature(enable = "neon")]
#[inline]
fn hv16_yaz_x2<const BPC: u32, const PREP: bool>(
    dst: &mut [u8],
    ds: usize,
    tmp: &mut [i16],
    w: usize,
    y: usize,
    a: int32x4_t,
    b: int32x4_t,
) {
    if PREP {
        let bias = vdupq_n_s32(8192);
        let a = vsubq_s32(vrshrq_n_s32::<6>(a), bias);
        let b = vsubq_s32(vrshrq_n_s32::<6>(b), bias);
        yaz_i16_x2(tmp, y, dar16(a, b), w);
    } else {
        let maxv = vdupq_n_u16(((1u32 << BPC) - 1) as u16);
        let nsv = vdupq_n_s32(-(6 + 14 - BPC as i32));
        let v = kirp16(vrshlq_s32(a, nsv), vrshlq_s32(b, nsv), maxv);
        yaz_u16_x2(dst, ds, y, v, w);
    }
}

/// 10/12 bpc w <= 4 yatay + dikey: yatay iki satır / vektör (4 musluk), dikey satır başı
/// `i16x4` penceresi (h <= 4'te 4 musluk, sharp dışında 6, diğerlerinde 8).
#[target_feature(enable = "neon")]
#[inline]
fn hv16_w4<const BPC: u32, const PREP: bool>(
    dst: &mut [u8],
    ds: usize,
    tmp: &mut [i16],
    src: &[u8],
    ss: usize,
    w: usize,
    h: usize,
    mx: u8,
    my: u8,
    filt: Filter2d,
) {
    let nsh = vdupq_n_s32(8 - BPC as i32);
    let fh = katsayi_v(filt.horizontal_table(), w, mx);
    let fv = katsayi_v(filt.vertical_table(), h, my);
    // Ara satırlar `j` ve `j + 1` (alt / üst yarı).
    let ara = |j: usize| {
        let (lo, hi) = yatay16_4x2(src, j * ss, (j + 1) * ss, fh);
        let t = dar16(vrshlq_s32(lo, nsh), vrshlq_s32(hi, nsh));
        (vget_low_s16(t), vget_high_s16(t))
    };
    let mut y = 0;
    if h <= 4 {
        let (r2, r3) = ara(2);
        let (r4, _) = ara(4);
        let mut q = [r2, r3, r4];
        while y < h {
            let (r5, r6) = ara(y + 5);
            let a = dikey_x4_4([q[0], q[1], q[2], r5], fv);
            let b = dikey_x4_4([q[1], q[2], r5, r6], fv);
            hv16_yaz_x2::<BPC, PREP>(dst, ds, tmp, w, y, a, b);
            q = [q[2], r5, r6];
            y += 2;
        }
        return;
    }
    if dikey_alti(filt, h) {
        let (r1, r2) = ara(1);
        let (r3, r4) = ara(3);
        let (r5, _) = ara(5);
        let mut p = [r1, r2, r3, r4, r5];
        while y < h {
            let (r6, r7) = ara(y + 6);
            let a = dikey_x4_6([p[0], p[1], p[2], p[3], p[4], r6], fv);
            let b = dikey_x4_6([p[1], p[2], p[3], p[4], r6, r7], fv);
            hv16_yaz_x2::<BPC, PREP>(dst, ds, tmp, w, y, a, b);
            p = [p[2], p[3], p[4], r6, r7];
            y += 2;
        }
        return;
    }
    let (r0, r1) = ara(0);
    let (r2, r3) = ara(2);
    let (r4, r5) = ara(4);
    let (r6, _) = ara(6);
    let mut p = [r0, r1, r2, r3, r4, r5, r6];
    while y < h {
        let (r7, r8) = ara(y + 7);
        let a = dikey_x4_8([p[0], p[1], p[2], p[3], p[4], p[5], p[6], r7], fv);
        let b = dikey_x4_8([p[1], p[2], p[3], p[4], p[5], p[6], r7, r8], fv);
        hv16_yaz_x2::<BPC, PREP>(dst, ds, tmp, w, y, a, b);
        p = [p[2], p[3], p[4], p[5], p[6], r7, r8];
        y += 2;
    }
}

/// `(16 − m)·a + m·b` (8 adet 16 bpc piksel, `u16`; `16·4095 < 2¹⁶`).
#[target_feature(enable = "neon")]
#[inline]
fn bilin_yatay16(s: &[u8], off: usize, m: u8) -> uint16x8_t {
    let a = oku_u16(s, off);
    let b = vextq_u16::<1>(a, oku_u16(s, off + 16));
    vmlaq_n_u16(vmulq_n_u16(a, u16::from(16 - m)), b, u16::from(m))
}

/// 10/12 bpc bilinear `put`/`prep`.
#[target_feature(enable = "neon")]
fn bilin16<const BPC: u32, const PREP: bool>(
    dst: &mut [u8],
    ds: usize,
    tmp: &mut [i16],
    src: &[u8],
    ss: usize,
    w: usize,
    h: usize,
    mx: u8,
    my: u8,
) {
    let ib = 14 - BPC as i16;
    let hs = vdupq_n_s16(-(4 - ib)); // ara kaydırma `4 − ib`
    let maxv = vdupq_n_u16(((1u32 << BPC) - 1) as u16);
    let b16 = vdupq_n_s16(8192);
    match (mx != 0, my != 0) {
        (false, false) => {
            sekiz_tap16::<BPC, PREP>(dst, ds, tmp, src, ss, w, h, 0, 0, Filter2d::Regular)
        }
        (true, false) => {
            let ibn = vdupq_n_s16(-ib);
            for y in 0..h {
                let so = (y + 3) * ss + 6;
                let mut x = 0;
                while x < w {
                    let px = vrshlq_u16(bilin_yatay16(src, so + 2 * x, mx), hs);
                    if PREP {
                        yaz_i16(
                            tmp,
                            y * w + x,
                            vsubq_s16(vreinterpretq_s16_u16(px), b16),
                            w - x,
                        );
                    } else {
                        yaz_u16(
                            dst,
                            y * ds + 2 * x,
                            vminq_u16(vrshlq_u16(px, ibn), maxv),
                            w - x,
                        );
                    }
                    x += 8;
                }
            }
        }
        (false, true) => {
            let (a, b) = (u16::from(16 - my), u16::from(my));
            for y in 0..h {
                let so = (y + 3) * ss + 6;
                let mut x = 0;
                while x < w {
                    let p0 = oku_u16(src, so + 2 * x);
                    let p1 = oku_u16(src, so + ss + 2 * x);
                    let v = vmlaq_n_u16(vmulq_n_u16(p0, a), p1, b);
                    if PREP {
                        let t = vreinterpretq_s16_u16(vrshlq_u16(v, hs));
                        yaz_i16(tmp, y * w + x, vsubq_s16(t, b16), w - x);
                    } else {
                        yaz_u16(
                            dst,
                            y * ds + 2 * x,
                            vminq_u16(vrshrq_n_u16::<4>(v), maxv),
                            w - x,
                        );
                    }
                    x += 8;
                }
            }
        }
        (true, true) => {
            let (a, b) = (u16::from(16 - my), u16::from(my));
            let nsv = vdupq_n_s32(-(4 + i32::from(ib)));
            let bias = vdupq_n_s32(8192);
            let mut x = 0;
            while x < w {
                let mut m0 = vrshlq_u16(bilin_yatay16(src, 3 * ss + 6 + 2 * x, mx), hs);
                for y in 0..h {
                    let m1 = vrshlq_u16(bilin_yatay16(src, (y + 4) * ss + 6 + 2 * x, mx), hs);
                    let lo = vmlal_n_u16(vmull_n_u16(vget_low_u16(m0), a), vget_low_u16(m1), b);
                    let hi = vmlal_high_n_u16(vmull_high_n_u16(m0, a), m1, b);
                    if PREP {
                        let lo = vsubq_s32(vreinterpretq_s32_u32(vrshrq_n_u32::<4>(lo)), bias);
                        let hi = vsubq_s32(vreinterpretq_s32_u32(vrshrq_n_u32::<4>(hi)), bias);
                        yaz_i16(tmp, y * w + x, dar16(lo, hi), w - x);
                    } else {
                        let v = vcombine_u16(
                            vqmovn_u32(vrshlq_u32(lo, nsv)),
                            vqmovn_u32(vrshlq_u32(hi, nsv)),
                        );
                        yaz_u16(dst, y * ds + 2 * x, vminq_u16(v, maxv), w - x);
                    }
                    m0 = m1;
                }
                x += 8;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// `put` / `prep` girişleri (köprüler [`giris`] içinde)
// ---------------------------------------------------------------------------

/// `put` sözleşmesi (8 / 10 / 12 bpc).
///
/// Hedef sınırı bilerek taşma denetimli (`checked_mul`): bu biçimden çıkan değer
/// bilgisi gövdelere taşınır; [`crate::dsp::mc::bolge_sigar`] biçimi put hv 16x16'da +45 instr
/// getirdi (ARM6 S1 ölçümü).
#[inline]
pub(super) fn put_kabul<const BPC: u32>(
    dst_len: usize,
    ds: usize,
    src_len: usize,
    ss: usize,
    w: usize,
    h: usize,
    mx: u8,
    my: u8,
    bd: BitDepth,
    bdmax: u16,
) -> bool {
    let bpp = if BPC == 8 { 1 } else { 2 };
    bd_uyumlu::<BPC>(bd, bdmax)
        && h >= 1
        && w.checked_mul(bpp).is_some_and(|wb| {
            ds >= wb
                && (h - 1)
                    .checked_mul(ds)
                    .and_then(|v| v.checked_add(wb))
                    .is_some_and(|son| {
                        if BPC == 8 {
                            simd_sozlesmesi(src_len, ss, w, h, mx, my, dst_len, son)
                        } else {
                            simd16_sozlesmesi(src_len, ss, w, h, mx, my, bd, bdmax, dst_len, son)
                        }
                    })
        })
}

/// `prep` sözleşmesi (8 / 10 / 12 bpc). `w·h` sarmalı çarpılır: taşarsa `w` ya da
/// `h` 128'i aşar ve boyut koşulu yüklemi zaten yanlış yapar (eski biçimdeki
/// `checked_mul` ile aynı sonuç; test `kabul_esdegerlik`).
#[inline]
pub(super) fn prep_kabul<const BPC: u32>(
    tmp_len: usize,
    src_len: usize,
    ss: usize,
    w: usize,
    h: usize,
    mx: u8,
    my: u8,
    bd: BitDepth,
    bdmax: u16,
) -> bool {
    let wh = w.wrapping_mul(h);
    bd_uyumlu::<BPC>(bd, bdmax)
        && if BPC == 8 {
            simd_sozlesmesi(src_len, ss, w, h, mx, my, tmp_len, wh)
        } else {
            simd16_sozlesmesi(src_len, ss, w, h, mx, my, bd, bdmax, tmp_len, wh)
        }
}

/// Sözleşme dışı `put`: skaler devir. Satır içine alınmaz: giriş köprüsü çerçevesiz
/// kalır ve gövdeye kuyruk çağrısıyla geçer.
#[cold]
#[inline(never)]
pub(super) fn put_skaler<const FI: usize>(
    dst: &mut [u8],
    ds: usize,
    src: &[u8],
    ss: usize,
    w: usize,
    h: usize,
    mx: u8,
    my: u8,
    bd: BitDepth,
    bdmax: u16,
) {
    skaler_devri_say();
    (McDsp::scalar_for(bd).mc[FI])(dst, ds, src, ss, w, h, mx, my, bd, bdmax);
}

/// Sözleşme dışı `prep`: skaler devir. Satır içine alınmaz: giriş köprüsü çerçevesiz
/// kalır ve gövdeye kuyruk çağrısıyla geçer.
#[cold]
#[inline(never)]
pub(super) fn prep_skaler<const FI: usize>(
    tmp: &mut [i16],
    src: &[u8],
    ss: usize,
    w: usize,
    h: usize,
    mx: u8,
    my: u8,
    bd: BitDepth,
    bdmax: u16,
) {
    skaler_devri_say();
    (McDsp::scalar_for(bd).mct[FI])(tmp, src, ss, w, h, mx, my, bd, bdmax);
}

/// NEON `put` gövdesi (sözleşme girişte denetlendi).
#[target_feature(enable = "neon")]
pub(super) fn put_neon<const BPC: u32, const FI: usize>(
    dst: &mut [u8],
    ds: usize,
    src: &[u8],
    ss: usize,
    w: usize,
    h: usize,
    mx: u8,
    my: u8,
) {
    let mut bos: [i16; 0] = [];
    if BPC == 8 {
        // dav1d `put_8tap`: `mx == my == 0` ise çekirdeğe girmeden kopya.
        if mx == 0 && my == 0 {
            return kopya::<1>(dst, ds, src, ss, w, h);
        }
        if FI == BILIN {
            bilin8::<false>(dst, ds, &mut bos, src, ss, w, h, mx, my);
        } else {
            if mx == 0 {
                return dikey8!(put, dst, ds, &mut bos, src, ss, w, h, my, filtre(FI));
            }
            if my == 0 && w >= 8 {
                return yatay8_yalniz::<u8>(dst, ds, src, ss, w, h, mx, filtre(FI));
            }
            if w == 4 {
                return w4_neon::<u8>(
                    dst,
                    ds,
                    src,
                    ss,
                    h,
                    W4Suzgec::yeni(
                        filtre(FI).horizontal_table(),
                        mx,
                        filtre(FI).vertical_table(),
                        h,
                        my,
                    ),
                );
            }
            sekiz_tap8::<false>(dst, ds, &mut bos, src, ss, w, h, mx, my, filtre(FI));
        }
    } else if FI == BILIN {
        bilin16::<BPC, false>(dst, ds, &mut bos, src, ss, w, h, mx, my);
    } else if w <= 4 && (mx | my) != 0 {
        dar16_yol::<BPC, false>(dst, ds, &mut bos, src, ss, w, h, mx, my, filtre(FI));
    } else {
        sekiz_tap16::<BPC, false>(dst, ds, &mut bos, src, ss, w, h, mx, my, filtre(FI));
    }
}

/// NEON `prep` gövdesi (sözleşme girişte denetlendi).
#[target_feature(enable = "neon")]
pub(super) fn prep_neon<const BPC: u32, const FI: usize>(
    tmp: &mut [i16],
    src: &[u8],
    ss: usize,
    w: usize,
    h: usize,
    mx: u8,
    my: u8,
) {
    let mut bos: [u8; 0] = [];
    if BPC == 8 {
        if mx == 0 && my == 0 {
            return prep_kopya8(tmp, src, ss, w, h);
        }
        if FI == BILIN {
            bilin8::<true>(&mut bos, 0, tmp, src, ss, w, h, mx, my);
        } else {
            if mx == 0 {
                return dikey8!(prep, &mut bos, tmp, src, ss, w, h, my, filtre(FI));
            }
            if my == 0 && w >= 8 {
                return yatay8_yalniz::<i16>(tmp, (), src, ss, w, h, mx, filtre(FI));
            }
            if w == 4 {
                return w4_neon::<i16>(
                    tmp,
                    (),
                    src,
                    ss,
                    h,
                    W4Suzgec::yeni(
                        filtre(FI).horizontal_table(),
                        mx,
                        filtre(FI).vertical_table(),
                        h,
                        my,
                    ),
                );
            }
            sekiz_tap8::<true>(&mut bos, 0, tmp, src, ss, w, h, mx, my, filtre(FI));
        }
    } else if FI == BILIN {
        bilin16::<BPC, true>(&mut bos, 0, tmp, src, ss, w, h, mx, my);
    } else if w <= 4 && (mx | my) != 0 {
        dar16_yol::<BPC, true>(&mut bos, 0, tmp, src, ss, w, h, mx, my, filtre(FI));
    } else {
        sekiz_tap16::<BPC, true>(&mut bos, 0, tmp, src, ss, w, h, mx, my, filtre(FI));
    }
}

/// DOTPROD `put` gövdesi (8 bpc, 8-tap; sözleşme girişte denetlendi).
#[target_feature(enable = "neon,dotprod")]
pub(super) fn put_dot<const FI: usize>(
    dst: &mut [u8],
    ds: usize,
    src: &[u8],
    ss: usize,
    w: usize,
    h: usize,
    mx: u8,
    my: u8,
) {
    if mx == 0 && my == 0 {
        return kopya::<1>(dst, ds, src, ss, w, h);
    }
    let mut bos: [i16; 0] = [];
    if mx == 0 {
        return dikey8!(put, dst, ds, &mut bos, src, ss, w, h, my, filtre(FI));
    }
    if my == 0 && w >= 8 {
        return yatay8_yalniz_dot::<u8>(dst, ds, src, ss, w, h, mx, filtre(FI));
    }
    if w == 4 {
        return w4_dot::<u8>(
            dst,
            ds,
            src,
            ss,
            h,
            W4Suzgec::yeni(
                filtre(FI).horizontal_table(),
                mx,
                filtre(FI).vertical_table(),
                h,
                my,
            ),
        );
    }
    sekiz_tap8_dot::<false>(dst, ds, &mut bos, src, ss, w, h, mx, my, filtre(FI));
}

/// DOTPROD `prep` gövdesi (8 bpc, 8-tap; sözleşme girişte denetlendi).
#[target_feature(enable = "neon,dotprod")]
pub(super) fn prep_dot<const FI: usize>(
    tmp: &mut [i16],
    src: &[u8],
    ss: usize,
    w: usize,
    h: usize,
    mx: u8,
    my: u8,
) {
    if mx == 0 && my == 0 {
        return prep_kopya8(tmp, src, ss, w, h);
    }
    let mut bos: [u8; 0] = [];
    if mx == 0 {
        return dikey8!(prep, &mut bos, tmp, src, ss, w, h, my, filtre(FI));
    }
    if my == 0 && w >= 8 {
        return yatay8_yalniz_dot::<i16>(tmp, (), src, ss, w, h, mx, filtre(FI));
    }
    if w == 4 {
        return w4_dot::<i16>(
            tmp,
            (),
            src,
            ss,
            h,
            W4Suzgec::yeni(
                filtre(FI).horizontal_table(),
                mx,
                filtre(FI).vertical_table(),
                h,
                my,
            ),
        );
    }
    sekiz_tap8_dot::<true>(&mut bos, 0, tmp, src, ss, w, h, mx, my, filtre(FI));
}

macro_rules! fi_tablosu {
    ($fi:expr, $f:ident, [$($g:ident),*]) => {
        match $fi {
            0 => giris::$f::<$($g,)* 0>,
            1 => giris::$f::<$($g,)* 1>,
            2 => giris::$f::<$($g,)* 2>,
            3 => giris::$f::<$($g,)* 3>,
            4 => giris::$f::<$($g,)* 4>,
            5 => giris::$f::<$($g,)* 5>,
            6 => giris::$f::<$($g,)* 6>,
            7 => giris::$f::<$($g,)* 7>,
            8 => giris::$f::<$($g,)* 8>,
            _ => giris::$f::<$($g,)* 9>,
        }
    };
}

/// `mc[fi]` NEON yuvası (`BPC` = 8 / 10 / 12); yalnız [`NeonToken`] ile.
#[must_use]
pub const fn put_fn<const BPC: u32>(_neon: NeonToken, fi: usize) -> McPutFn {
    fi_tablosu!(fi, mc_put, [BPC])
}

/// `mct[fi]` NEON yuvası; yalnız [`NeonToken`] ile.
#[must_use]
pub const fn prep_fn<const BPC: u32>(_neon: NeonToken, fi: usize) -> McPrepFn {
    fi_tablosu!(fi, mc_prep, [BPC])
}

/// `mc[fi]` 8 bpc DOTPROD yuvası (`fi < 9`); yalnız [`DotprodToken`] ile.
#[must_use]
pub const fn put_dot_fn(_dot: DotprodToken, fi: usize) -> McPutFn {
    fi_tablosu!(fi, mc_put_dot, [])
}

/// `mct[fi]` 8 bpc DOTPROD yuvası (`fi < 9`); yalnız [`DotprodToken`] ile.
#[must_use]
pub const fn prep_dot_fn(_dot: DotprodToken, fi: usize) -> McPrepFn {
    fi_tablosu!(fi, mc_prep_dot, [])
}

// ---------------------------------------------------------------------------
// Bileşik: `avg`, `w_avg`, `mask`, `w_mask`
// ---------------------------------------------------------------------------

/// Bileşik işlev türü (`avg` / `w_avg` / `mask`).
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Bilesik {
    Avg,
    WAvg,
    Mask,
}

/// 8 öğelik bileşik toplamı (`i32` alt/üst; yuvarlama sabiti ve kaydırmadan önce).
#[target_feature(enable = "neon")]
#[inline]
fn bilesik_toplam(
    tur: Bilesik,
    a: int16x8_t,
    b: int16x8_t,
    weight: i16,
    m: int16x8_t,
) -> (int32x4_t, int32x4_t) {
    match tur {
        Bilesik::Avg => (
            vaddl_s16(vget_low_s16(a), vget_low_s16(b)),
            vaddl_high_s16(a, b),
        ),
        Bilesik::WAvg => {
            let wb = 16 - weight;
            (
                vmlal_n_s16(vmull_n_s16(vget_low_s16(a), weight), vget_low_s16(b), wb),
                vmlal_high_n_s16(vmull_high_n_s16(a, weight), b, wb),
            )
        }
        Bilesik::Mask => {
            let mb = vsubq_s16(vdupq_n_s16(64), m);
            (
                vmlal_s16(
                    vmull_s16(vget_low_s16(a), vget_low_s16(m)),
                    vget_low_s16(b),
                    vget_low_s16(mb),
                ),
                vmlal_high_s16(vmull_high_s16(a, m), b, mb),
            )
        }
    }
}

/// [`bilesik_neon`] tür sabitleri (`TUR`).
pub(super) const B_AVG: u8 = 0;
pub(super) const B_WAVG: u8 = 1;
pub(super) const B_MASK: u8 = 2;

/// `TUR` sabitinden [`Bilesik`] türü.
#[inline(always)]
const fn bilesik_turu(tur: u8) -> Bilesik {
    match tur {
        B_AVG => Bilesik::Avg,
        B_WAVG => Bilesik::WAvg,
        _ => Bilesik::Mask,
    }
}

/// `tmp1`/`tmp2` (ve `mask`) `i`. öğesinden 8 bileşik piksel (`u16`, kırpılmış).
#[target_feature(enable = "neon")]
#[inline]
fn bilesik8<const BPC: u32, const TUR: u8>(
    tmp1: &[i16],
    tmp2: &[i16],
    mask: &[u8],
    i: usize,
    weight: i16,
    nk: int32x4_t,
    sap: int32x4_t,
    maxv: uint16x8_t,
) -> uint16x8_t {
    let tur = bilesik_turu(TUR);
    let a = load_i16x8(chunk(tmp1, i));
    let b = load_i16x8(chunk(tmp2, i));
    let m = if TUR == B_MASK {
        vreinterpretq_s16_u16(vmovl_u8(load_u8x8(chunk(mask, i))))
    } else {
        vdupq_n_s16(0)
    };
    let (lo, hi) = bilesik_toplam(tur, a, b, weight, m);
    // `(x + sapma + (1 << (k−1))) >> k` = `srshl(x + sapma, −k)` (taşmasız).
    let lo = vrshlq_s32(vaddq_s32(lo, sap), nk);
    let hi = vrshlq_s32(vaddq_s32(hi, sap), nk);
    kirp16(lo, hi, maxv)
}

/// 8 bpc: `tmp1`/`tmp2` (ve `mask`) `i`. öğesinden 8 bileşik ara değer, `i16` aritmetiğiyle
/// (dav1d yöntemi); [`bilesik8_dar`] ile piksele daraltılır. 8 bpc ara değerleri
/// `|x| < 2^14` olduğundan:
/// - `avg`: `sqadd` taşmaz; `sqrshrun #5` = `(a + b + 16) >> 5` kırpılmış.
/// - `w_avg`: `d = sqdmulh(b − a, −(w << 11)) = ⌊(a − b)·w / 16⌋` (`w = 16`'da sabit
///   `−32768`; doyma yalnız `b − a = −32768`'de, olanaksız); `sqrshrun(b + d, #4)` =
///   `⌊(⌊(a−b)w/16⌋ + b + 8) / 16⌋ = ⌊(a·w + b·(16−w) + 128) / 256⌋`.
/// - `mask`: `d = sqdmulh(b − a, −(m << 9)) = ⌊(a − b)·m / 64⌋` (`m = 64`'te `−32768`);
///   `sqrshrun(b + d, #4)` = `⌊(a·m + b·(64−m) + 512) / 1024⌋`.
#[target_feature(enable = "neon")]
#[inline]
fn bilesik8_u8<const TUR: u8>(
    tmp1: &[i16],
    tmp2: &[i16],
    mask: &[u8],
    i: usize,
    wc: int16x8_t,
) -> int16x8_t {
    let a = load_i16x8(chunk(tmp1, i));
    let b = load_i16x8(chunk(tmp2, i));
    match TUR {
        B_AVG => vqaddq_s16(a, b),
        B_WAVG => vaddq_s16(b, vqdmulhq_s16(vsubq_s16(b, a), wc)),
        _ => {
            let m = vreinterpretq_s16_u16(vmovl_u8(load_u8x8(chunk(mask, i))));
            let c = vshlq_n_s16::<9>(vnegq_s16(m));
            vaddq_s16(b, vqdmulhq_s16(vsubq_s16(b, a), c))
        }
    }
}

/// [`bilesik8_u8`] ara sonucunu 8 bpc piksele daraltır (`avg` `#5`, diğerleri `#4`).
#[target_feature(enable = "neon")]
#[inline]
fn bilesik8_dar<const TUR: u8>(t: int16x8_t) -> uint8x8_t {
    if TUR == B_AVG {
        vqrshrun_n_s16::<5>(t)
    } else {
        vqrshrun_n_s16::<4>(t)
    }
}

/// 8 bpc 16 piksellik bileşik öbek ([`bilesik8_u8`] × 2, daraltılmış).
#[target_feature(enable = "neon")]
#[inline]
fn bilesik8_16<const TUR: u8>(
    tmp1: &[i16],
    tmp2: &[i16],
    mask: &[u8],
    i: usize,
    wc: int16x8_t,
) -> uint8x16_t {
    let t0 = bilesik8_u8::<TUR>(tmp1, tmp2, mask, i, wc);
    let t1 = bilesik8_u8::<TUR>(tmp1, tmp2, mask, i + 8, wc);
    vcombine_u8(bilesik8_dar::<TUR>(t0), bilesik8_dar::<TUR>(t1))
}

/// 8 bpc bileşik gövdesi, genişliğe göre monomorf (`W` ∈ {4, 8, 16, 32, 64, 128}; satır içi
/// 16'lık öbekler derleme zamanında açılır; w = 8 iki, w = 4 dört satır birlikte).
#[target_feature(enable = "neon")]
#[inline(never)]
fn bilesik8_w<const TUR: u8, const W: usize>(
    dst: &mut [u8],
    ds: usize,
    tmp1: &[i16],
    tmp2: &[i16],
    mask: &[u8],
    h: usize,
    wc: int16x8_t,
) {
    if W >= 16 {
        for y in 0..h {
            let mut x = 0;
            while x < W {
                store_u8x16(
                    chunk_mut(dst, y * ds + x),
                    bilesik8_16::<TUR>(tmp1, tmp2, mask, y * W + x, wc),
                );
                x += 16;
            }
        }
    } else if W == 8 {
        let mut y = 0;
        while y < h {
            let v = vreinterpretq_u64_u8(bilesik8_16::<TUR>(tmp1, tmp2, mask, y * 8, wc));
            *chunk_mut::<u8, 8>(dst, y * ds) = vgetq_lane_u64::<0>(v).to_ne_bytes();
            *chunk_mut::<u8, 8>(dst, (y + 1) * ds) = vgetq_lane_u64::<1>(v).to_ne_bytes();
            y += 2;
        }
    } else {
        let mut y = 0;
        while y < h {
            let v = vreinterpretq_u32_u8(bilesik8_16::<TUR>(tmp1, tmp2, mask, y * 4, wc));
            *chunk_mut::<u8, 4>(dst, y * ds) = vgetq_lane_u32::<0>(v).to_ne_bytes();
            *chunk_mut::<u8, 4>(dst, (y + 1) * ds) = vgetq_lane_u32::<1>(v).to_ne_bytes();
            *chunk_mut::<u8, 4>(dst, (y + 2) * ds) = vgetq_lane_u32::<2>(v).to_ne_bytes();
            *chunk_mut::<u8, 4>(dst, (y + 3) * ds) = vgetq_lane_u32::<3>(v).to_ne_bytes();
            y += 4;
        }
    }
}

/// `avg` / `w_avg` / `mask` gövdesi (sözleşme girişte denetlendi; `TUR` = [`B_AVG`] /
/// [`B_WAVG`] / [`B_MASK`], tür başına ayrı gövde). `tmp` satırları bitişiktir; `w >= 8`'de
/// satır başına 8'lik öbekler, `w = 4`'te iki satırlık 8'lik öbekler (bölme yok).
#[target_feature(enable = "neon")]
pub(super) fn bilesik_neon<const BPC: u32, const TUR: u8>(
    dst: &mut [u8],
    ds: usize,
    tmp1: &[i16],
    tmp2: &[i16],
    w: usize,
    h: usize,
    weight: i32,
    mask: &[u8],
) {
    let ib = if BPC == 8 { 4 } else { 14 - BPC as i32 };
    let (kaydirma, sapma) = match bilesik_turu(TUR) {
        Bilesik::Avg => (ib + 1, if BPC == 8 { 0 } else { 8192 * 2 }),
        Bilesik::WAvg => (ib + 4, if BPC == 8 { 0 } else { 8192 * 16 }),
        Bilesik::Mask => (ib + 6, if BPC == 8 { 0 } else { 8192 * 64 }),
    };
    let nk = vdupq_n_s32(-kaydirma);
    let sap = vdupq_n_s32(sapma);
    let maxv = vdupq_n_u16(((1u32 << BPC) - 1) as u16);
    let wt = weight as i16;
    if BPC == 8 {
        let wc = vdupq_n_s16((-weight * 2048) as i16);
        match w {
            4 => bilesik8_w::<TUR, 4>(dst, ds, tmp1, tmp2, mask, h, wc),
            8 => bilesik8_w::<TUR, 8>(dst, ds, tmp1, tmp2, mask, h, wc),
            16 => bilesik8_w::<TUR, 16>(dst, ds, tmp1, tmp2, mask, h, wc),
            32 => bilesik8_w::<TUR, 32>(dst, ds, tmp1, tmp2, mask, h, wc),
            64 => bilesik8_w::<TUR, 64>(dst, ds, tmp1, tmp2, mask, h, wc),
            _ => bilesik8_w::<TUR, 128>(dst, ds, tmp1, tmp2, mask, h, wc),
        }
        return;
    }
    if w >= 8 {
        for y in 0..h {
            let mut x = 0;
            while x < w {
                let px = bilesik8::<BPC, TUR>(tmp1, tmp2, mask, y * w + x, wt, nk, sap, maxv);
                if BPC == 8 {
                    store_u8x8(chunk_mut(dst, y * ds + x), vmovn_u16(px));
                } else {
                    store_u8x16(chunk_mut(dst, y * ds + 2 * x), vreinterpretq_u8_u16(px));
                }
                x += 8;
            }
        }
    } else {
        let mut y = 0;
        while y < h {
            let px = bilesik8::<BPC, TUR>(tmp1, tmp2, mask, y * 4, wt, nk, sap, maxv);
            if BPC == 8 {
                let v = vreinterpret_u32_u8(vmovn_u16(px));
                *chunk_mut::<u8, 4>(dst, y * ds) = vget_lane_u32::<0>(v).to_ne_bytes();
                *chunk_mut::<u8, 4>(dst, (y + 1) * ds) = vget_lane_u32::<1>(v).to_ne_bytes();
            } else {
                let v = vreinterpretq_u64_u16(px);
                *chunk_mut::<u8, 8>(dst, y * ds) = vgetq_lane_u64::<0>(v).to_ne_bytes();
                *chunk_mut::<u8, 8>(dst, (y + 1) * ds) = vgetq_lane_u64::<1>(v).to_ne_bytes();
            }
            y += 2;
        }
    }
}

/// `avg`/`w_avg`/`mask` sözleşmesi.
#[inline]
pub(super) fn bilesik_kabul<const BPC: u32>(
    tur: Bilesik,
    dst_len: usize,
    ds: usize,
    t1: usize,
    t2: usize,
    w: usize,
    h: usize,
    weight: i32,
    mask_len: usize,
    bd: BitDepth,
    bdmax: u16,
) -> bool {
    bd_uyumlu::<BPC>(bd, bdmax)
        && w.checked_mul(h).is_some_and(|wh| {
            let ek = match tur {
                Bilesik::Avg => true,
                Bilesik::WAvg => (0..=16).contains(&weight),
                Bilesik::Mask => mask_len >= wh,
            };
            ek && if BPC == 8 {
                bilesik_sozlesmesi(w, h, 4, t1, t2, wh, dst_len, ds)
            } else {
                bilesik16_sozlesmesi(w, h, 4, t1, t2, dst_len, ds, bd, bdmax)
            }
        })
}

/// `w_mask[SUB]` gövdesi (dav1d `w_mask_c`; `SUB` 0 = 4:4:4, 1 = 4:2:2, 2 = 4:2:0).
#[target_feature(enable = "neon")]
pub(super) fn w_mask_neon<const BPC: u32, const SUB: usize>(
    dst: &mut [u8],
    ds: usize,
    tmp1: &[i16],
    tmp2: &[i16],
    w: usize,
    h: usize,
    mask: &mut [u8],
    sign: i32,
) {
    let ib = if BPC == 8 { 4 } else { 14 - BPC as i32 };
    let kaydirma = ib + 6;
    let sapma = if BPC == 8 { 0 } else { 8192 * 64 };
    let mask_sh = BPC as i32 + ib - 4;
    let mask_rnd = vdupq_n_s32(1 << (mask_sh - 5));
    let nms = vdupq_n_s32(-mask_sh);
    let nk = vdupq_n_s32(-kaydirma);
    let sap = vdupq_n_s32(sapma);
    let c38 = vdupq_n_s32(38);
    let c64 = vdupq_n_s32(64);
    let maxv = vdupq_n_u16(((1u32 << BPC) - 1) as u16);
    let ss_hor = SUB != 0;
    let ss_ver = SUB == 2;
    let mask_row = w >> usize::from(ss_hor);
    let mut mask_off = 0usize;
    for y in 0..h {
        let rows_tek = (h - y) & 1 != 0;
        let mut x = 0;
        while x < w {
            let i = y * w + x;
            let t1 = load_i16x8(chunk(tmp1, i));
            let t2 = load_i16x8(chunk(tmp2, i));
            let dlo = vsubl_s16(vget_low_s16(t1), vget_low_s16(t2));
            let dhi = vsubl_high_s16(t1, t2);
            let mlo = vminq_s32(
                vaddq_s32(vshlq_s32(vaddq_s32(vabsq_s32(dlo), mask_rnd), nms), c38),
                c64,
            );
            let mhi = vminq_s32(
                vaddq_s32(vshlq_s32(vaddq_s32(vabsq_s32(dhi), mask_rnd), nms), c38),
                c64,
            );
            let vlo = vaddq_s32(
                vmulq_s32(dlo, mlo),
                vshlq_n_s32::<6>(vmovl_s16(vget_low_s16(t2))),
            );
            let vhi = vaddq_s32(vmulq_s32(dhi, mhi), vshlq_n_s32::<6>(vmovl_high_s16(t2)));
            let vlo = vrshlq_s32(vaddq_s32(vlo, sap), nk);
            let vhi = vrshlq_s32(vaddq_s32(vhi, sap), nk);
            let px = kirp16(vlo, vhi, maxv);
            if BPC == 8 {
                store_u8x8(chunk_mut(dst, y * ds + x), vmovn_u16(px));
            } else {
                yaz_u16(dst, y * ds + 2 * x, px, 8);
            }
            // m ∈ [38, 64] → u16.
            let m16 = vcombine_u16(
                vmovn_u32(vreinterpretq_u32_s32(mlo)),
                vmovn_u32(vreinterpretq_u32_s32(mhi)),
            );
            if !ss_hor {
                store_u8x8(chunk_mut(mask, mask_off + x), vmovn_u16(m16));
            } else {
                let cift = vpaddq_u16(m16, m16); // ilk 4 şerit: m₀+m₁, m₂+m₃, …
                let idx = mask_off + (x >> 1);
                let deger = if !ss_ver {
                    vshrq_n_u16::<1>(vaddq_u16(cift, vdupq_n_u16((1 - sign) as u16)))
                } else if rows_tek {
                    let mut onceki = [0u8; 8];
                    onceki[..4].copy_from_slice(&mask[idx..idx + 4]);
                    let p = vmovl_u8(load_u8x8(&onceki));
                    vshrq_n_u16::<2>(vaddq_u16(
                        vaddq_u16(cift, p),
                        vdupq_n_u16((2 - sign) as u16),
                    ))
                } else {
                    cift
                };
                let mut t = [0u8; 8];
                store_u8x8(&mut t, vmovn_u16(deger));
                mask[idx..idx + 4].copy_from_slice(&t[..4]);
            }
            x += 8;
        }
        if !ss_ver || rows_tek {
            mask_off += mask_row;
        }
    }
}

/// `w_mask[SUB]` sözleşmesi.
#[inline]
pub(super) fn w_mask_kabul<const BPC: u32, const SUB: usize>(
    dst_len: usize,
    ds: usize,
    t1: usize,
    t2: usize,
    w: usize,
    h: usize,
    mask_len: usize,
    sign: i32,
    ss_hor: bool,
    ss_ver: bool,
    bd: BitDepth,
    bdmax: u16,
) -> bool {
    (ss_hor, ss_ver) == (SUB != 0, SUB == 2)
        && (0..=1).contains(&sign)
        && bd_uyumlu::<BPC>(bd, bdmax)
        && w.checked_mul(h).is_some_and(|wh| {
            let sozlesme_ok = if BPC == 8 {
                bilesik_sozlesmesi(w, h, 8, t1, t2, wh, dst_len, ds)
            } else {
                bilesik16_sozlesmesi(w, h, 8, t1, t2, dst_len, ds, bd, bdmax)
            };
            sozlesme_ok && mask_len >= (w >> usize::from(ss_hor)) * (h >> usize::from(ss_ver))
        })
}

/// `avg` NEON yuvası; yalnız [`NeonToken`] ile.
#[must_use]
pub const fn avg_fn<const BPC: u32>(_neon: NeonToken) -> AvgFn {
    giris::mc_avg::<BPC>
}

/// `w_avg` NEON yuvası; yalnız [`NeonToken`] ile.
#[must_use]
pub const fn w_avg_fn<const BPC: u32>(_neon: NeonToken) -> WAvgFn {
    giris::mc_w_avg::<BPC>
}

/// `mask` NEON yuvası; yalnız [`NeonToken`] ile.
#[must_use]
pub const fn mask_fn<const BPC: u32>(_neon: NeonToken) -> MaskFn {
    giris::mc_mask::<BPC>
}

/// `w_mask[sub]` NEON yuvası; yalnız [`NeonToken`] ile.
#[must_use]
pub const fn w_mask_fn<const BPC: u32>(_neon: NeonToken, sub: usize) -> WMaskFn {
    match sub {
        0 => giris::mc_w_mask::<BPC, 0>,
        1 => giris::mc_w_mask::<BPC, 1>,
        _ => giris::mc_w_mask::<BPC, 2>,
    }
}

// ---------------------------------------------------------------------------
// Karışım: `blend`, `blend_v`, `blend_h`
// ---------------------------------------------------------------------------

/// Karışım türü.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Karisim {
    Blend,
    V,
    H,
}

/// 8 piksel: `(a·(64 − m) + b·m + 32) >> 6`.
#[target_feature(enable = "neon")]
#[inline]
fn karis8(a: uint8x8_t, b: uint8x8_t, m: uint8x8_t) -> uint8x8_t {
    vrshrn_n_u16::<6>(vmlal_u8(vmull_u8(a, vsub_u8(vdup_n_u8(64), m)), b, m))
}

/// 8 adet 16 bpc piksel: `(a·(64 − m) + b·m + 32) >> 6` (`u32`).
#[target_feature(enable = "neon")]
#[inline]
fn karis16(a: uint16x8_t, b: uint16x8_t, m: uint16x8_t) -> uint16x8_t {
    let mb = vsubq_u16(vdupq_n_u16(64), m);
    let lo = vmlal_u16(
        vmull_u16(vget_low_u16(a), vget_low_u16(mb)),
        vget_low_u16(b),
        vget_low_u16(m),
    );
    let hi = vmlal_high_u16(vmull_high_u16(a, mb), b, m);
    vcombine_u16(vrshrn_n_u32::<6>(lo), vrshrn_n_u32::<6>(hi))
}

/// Dar karışım (`w` = 2 / 4) okuması: `w` bayt, kalan şeritler 0.
#[target_feature(enable = "neon")]
#[inline]
fn oku_dar_u8(s: &[u8], off: usize, w: usize) -> uint8x8_t {
    let v = if w == 4 {
        u64::from(u32::from_ne_bytes(*chunk::<u8, 4>(s, off)))
    } else {
        u64::from(u16::from_ne_bytes(*chunk::<u8, 2>(s, off)))
    };
    vcreate_u8(v)
}

/// Dar karışım (`w` = 2 / 4) yazması.
#[target_feature(enable = "neon")]
#[inline]
fn yaz_dar_u8(d: &mut [u8], off: usize, v: uint8x8_t, w: usize) {
    let x = vget_lane_u64::<0>(vreinterpret_u64_u8(v));
    if w == 4 {
        *chunk_mut::<u8, 4>(d, off) = (x as u32).to_ne_bytes();
    } else {
        *chunk_mut::<u8, 2>(d, off) = (x as u16).to_ne_bytes();
    }
}

/// 16 bpc dar karışım (`w` = 2 / 4) okuması: `2w` bayt.
#[target_feature(enable = "neon")]
#[inline]
fn oku_dar_u16(s: &[u8], off: usize, w: usize) -> uint16x8_t {
    let v = if w == 4 {
        u64::from_ne_bytes(*chunk::<u8, 8>(s, off))
    } else {
        u64::from(u32::from_ne_bytes(*chunk::<u8, 4>(s, off)))
    };
    vreinterpretq_u16_u64(vcombine_u64(vcreate_u64(v), vcreate_u64(0)))
}

/// 16 bpc dar karışım (`w` = 2 / 4) yazması.
#[target_feature(enable = "neon")]
#[inline]
fn yaz_dar_u16(d: &mut [u8], off: usize, v: uint16x8_t, w: usize) {
    let x = vgetq_lane_u64::<0>(vreinterpretq_u64_u16(v));
    if w == 4 {
        *chunk_mut::<u8, 8>(d, off) = x.to_ne_bytes();
    } else {
        *chunk_mut::<u8, 4>(d, off) = (x as u32).to_ne_bytes();
    }
}

/// `blend` / `blend_v` / `blend_h` gövdesi (sözleşme girişte denetlendi).
#[target_feature(enable = "neon")]
pub(super) fn karisim_neon<const BPC: u32>(
    tur: Karisim,
    dst: &mut [u8],
    ds: usize,
    tmp: &[u8],
    w: usize,
    h: usize,
    mask: &[u8],
) {
    match tur {
        Karisim::V => {
            // OBMC_MASKS'ta 3w/4'ten sonraki değerler 0'dır: m = 0'da `karis` sonucu `dst`'nin
            // kendisidir ((64·a + 32) >> 6 = a). Bu yüzden kısmi okuma/yazma yerine maskesi
            // sıfır olmayan 8'lik öbekler tam genişlikte işlenir (w = 2 / 4 tek dar öbek).
            if w <= 4 {
                let m8 = oku_dar_u8(&OBMC_MASKS, w, w);
                let m16 = vmovl_u8(m8);
                for y in 0..h {
                    if BPC == 8 {
                        let a = oku_dar_u8(dst, y * ds, w);
                        let b = oku_dar_u8(tmp, y * w, w);
                        yaz_dar_u8(dst, y * ds, karis8(a, b, m8), w);
                    } else {
                        let a = oku_dar_u16(dst, y * ds, w);
                        let b = oku_dar_u16(tmp, 2 * y * w, w);
                        yaz_dar_u16(dst, y * ds, karis16(a, b, m16), w);
                    }
                }
            } else {
                let obek = ((w * 3) >> 2).div_ceil(8);
                let mut mv = [vdup_n_u8(0); 3];
                for (k, m) in mv.iter_mut().enumerate().take(obek) {
                    *m = load_u8x8(chunk(&OBMC_MASKS, w + 8 * k));
                }
                for y in 0..h {
                    for (k, &m8) in mv.iter().enumerate().take(obek) {
                        let x = 8 * k;
                        if BPC == 8 {
                            let a = load_u8x8(chunk(dst, y * ds + x));
                            let b = load_u8x8(chunk(tmp, y * w + x));
                            store_u8x8(chunk_mut(dst, y * ds + x), karis8(a, b, m8));
                        } else {
                            let a = oku_u16(dst, y * ds + 2 * x);
                            let b = oku_u16(tmp, 2 * (y * w + x));
                            store_u8x16(
                                chunk_mut(dst, y * ds + 2 * x),
                                vreinterpretq_u8_u16(karis16(a, b, vmovl_u8(m8))),
                            );
                        }
                    }
                }
            }
        }
        Karisim::H => {
            let satir = (h * 3) >> 2;
            if BPC == 8 && w >= 16 {
                for y in 0..satir {
                    let m8 = vdup_n_u8(OBMC_MASKS[h + y]);
                    let mut x = 0;
                    while x < w {
                        let a = load_u8x16(chunk(dst, y * ds + x));
                        let b = load_u8x16(chunk(tmp, y * w + x));
                        let out = vcombine_u8(
                            karis8(vget_low_u8(a), vget_low_u8(b), m8),
                            karis8(vget_high_u8(a), vget_high_u8(b), m8),
                        );
                        store_u8x16(chunk_mut(dst, y * ds + x), out);
                        x += 16;
                    }
                }
            } else if w >= 8 {
                for y in 0..satir {
                    let m8 = vdup_n_u8(OBMC_MASKS[h + y]);
                    let m16 = vmovl_u8(m8);
                    let mut x = 0;
                    while x < w {
                        if BPC == 8 {
                            let a = load_u8x8(chunk(dst, y * ds + x));
                            let b = load_u8x8(chunk(tmp, y * w + x));
                            store_u8x8(chunk_mut(dst, y * ds + x), karis8(a, b, m8));
                        } else {
                            let a = oku_u16(dst, y * ds + 2 * x);
                            let b = oku_u16(tmp, 2 * (y * w + x));
                            store_u8x16(
                                chunk_mut(dst, y * ds + 2 * x),
                                vreinterpretq_u8_u16(karis16(a, b, m16)),
                            );
                        }
                        x += 8;
                    }
                }
            } else {
                for y in 0..satir {
                    let m8 = vdup_n_u8(OBMC_MASKS[h + y]);
                    let m16 = vmovl_u8(m8);
                    if BPC == 8 {
                        let a = oku_dar_u8(dst, y * ds, w);
                        let b = oku_dar_u8(tmp, y * w, w);
                        yaz_dar_u8(dst, y * ds, karis8(a, b, m8), w);
                    } else {
                        let a = oku_dar_u16(dst, y * ds, w);
                        let b = oku_dar_u16(tmp, 2 * y * w, w);
                        yaz_dar_u16(dst, y * ds, karis16(a, b, m16), w);
                    }
                }
            }
        }
        Karisim::Blend => {
            if BPC == 8 && w >= 16 {
                for y in 0..h {
                    let mut x = 0;
                    while x < w {
                        let a = load_u8x16(chunk(dst, y * ds + x));
                        let b = load_u8x16(chunk(tmp, y * w + x));
                        let m = load_u8x16(chunk(mask, y * w + x));
                        let out = vcombine_u8(
                            karis8(vget_low_u8(a), vget_low_u8(b), vget_low_u8(m)),
                            karis8(vget_high_u8(a), vget_high_u8(b), vget_high_u8(m)),
                        );
                        store_u8x16(chunk_mut(dst, y * ds + x), out);
                        x += 16;
                    }
                }
            } else if w >= 8 {
                for y in 0..h {
                    let mut x = 0;
                    while x < w {
                        let m8 = load_u8x8(chunk(mask, y * w + x));
                        if BPC == 8 {
                            let a = load_u8x8(chunk(dst, y * ds + x));
                            let b = load_u8x8(chunk(tmp, y * w + x));
                            store_u8x8(chunk_mut(dst, y * ds + x), karis8(a, b, m8));
                        } else {
                            let a = oku_u16(dst, y * ds + 2 * x);
                            let b = oku_u16(tmp, 2 * (y * w + x));
                            store_u8x16(
                                chunk_mut(dst, y * ds + 2 * x),
                                vreinterpretq_u8_u16(karis16(a, b, vmovl_u8(m8))),
                            );
                        }
                        x += 8;
                    }
                }
            } else {
                for y in 0..h {
                    let m8 = oku_dar_u8(mask, y * w, w);
                    if BPC == 8 {
                        let a = oku_dar_u8(dst, y * ds, w);
                        let b = oku_dar_u8(tmp, y * w, w);
                        yaz_dar_u8(dst, y * ds, karis8(a, b, m8), w);
                    } else {
                        let a = oku_dar_u16(dst, y * ds, w);
                        let b = oku_dar_u16(tmp, 2 * y * w, w);
                        yaz_dar_u16(dst, y * ds, karis16(a, b, vmovl_u8(m8)), w);
                    }
                }
            }
        }
    }
}

/// `blend*` sözleşmesi (x86 girişleriyle aynı aralıklar).
#[inline]
pub(super) fn karisim_kabul<const BPC: u32>(
    tur: Karisim,
    dst_len: usize,
    ds: usize,
    tmp_len: usize,
    w: usize,
    h: usize,
    mask_len: usize,
    bd: BitDepth,
    bdmax: u16,
) -> bool {
    let Some(h3) = h.checked_mul(3) else {
        return false;
    };
    let (wa, ha, yazilan) = match tur {
        Karisim::Blend => ((4, 32), (4, 32), h),
        Karisim::V => ((2, 32), (2, 128), h),
        Karisim::H => ((2, 128), (2, 32), h3 >> 2),
    };
    bd_uyumlu::<BPC>(bd, bdmax)
        && if BPC == 8 {
            karisim_sozlesmesi(w, wa, h, ha, yazilan, tmp_len, dst_len, ds)
        } else {
            karisim16_sozlesmesi(w, wa, h, ha, yazilan, tmp_len, dst_len, ds, bd, bdmax)
        }
        && (tur != Karisim::Blend || mask_len >= w * h)
}

/// `blend` NEON yuvası; yalnız [`NeonToken`] ile.
#[must_use]
pub const fn blend_fn<const BPC: u32>(_neon: NeonToken) -> BlendFn {
    giris::mc_blend::<BPC>
}

/// `blend_v` NEON yuvası; yalnız [`NeonToken`] ile.
#[must_use]
pub const fn blend_v_fn<const BPC: u32>(_neon: NeonToken) -> BlendDirFn {
    giris::mc_blend_v::<BPC>
}

/// `blend_h` NEON yuvası; yalnız [`NeonToken`] ile.
#[must_use]
pub const fn blend_h_fn<const BPC: u32>(_neon: NeonToken) -> BlendDirFn {
    giris::mc_blend_h::<BPC>
}

// ---------------------------------------------------------------------------
// Warp: `warp8x8`, `warp8x8t`
// ---------------------------------------------------------------------------

/// İki `MC_WARP_FILTER` satırını (`[i8; 8]`) işaretli `int16x8_t` çiftine genişletir:
/// `(b ^ 0x80) − 128 == b` (`i8 ∈ [-128, 127]` için taşmasız özdeşlik).
macro_rules! warp_iki_satir_s16 {
    ($i0:expr, $i1:expr, $c80:expr, $c128:expr) => {{
        let f0 = MC_WARP_FILTER[$i0].map(|b| b as u8);
        let f1 = MC_WARP_FILTER[$i1].map(|b| b as u8);
        let raw = vcombine_u8(load_u8x8(&f0), load_u8x8(&f1));
        let biased = veorq_u8(raw, $c80);
        (
            vreinterpretq_s16_u16(vsubl_u8(vget_low_u8(biased), $c128)),
            vreinterpretq_s16_u16(vsubl_u8(vget_high_u8(biased), $c128)),
        )
    }};
}

/// 8 sütunun filtre katsayılarını yazmaç içi `8×8` `vuzp1q_s16`/`vuzp2q_s16` devriğiyle dizer
/// (ikili yerleşiminden bağımsız kesin satır içi açılım için makro).
macro_rules! warp_katsayi_vec {
    ($t:expr, $a:expr, $c80:expr, $c128:expr) => {{
        let t_val: i32 = $t;
        let a_val: i32 = $a;
        if a_val == 0 {
            let f = &MC_WARP_FILTER[(64 + ((t_val + 512) >> 10)) as usize];
            [
                vdupq_n_s16(i16::from(f[0])),
                vdupq_n_s16(i16::from(f[1])),
                vdupq_n_s16(i16::from(f[2])),
                vdupq_n_s16(i16::from(f[3])),
                vdupq_n_s16(i16::from(f[4])),
                vdupq_n_s16(i16::from(f[5])),
                vdupq_n_s16(i16::from(f[6])),
                vdupq_n_s16(i16::from(f[7])),
            ]
        } else {
            let idx0 = (64 + ((t_val + 512) >> 10)) as usize;
            let idx1 = (64 + ((t_val + a_val + 512) >> 10)) as usize;
            let idx2 = (64 + ((t_val + 2 * a_val + 512) >> 10)) as usize;
            let idx3 = (64 + ((t_val + 3 * a_val + 512) >> 10)) as usize;
            let idx4 = (64 + ((t_val + 4 * a_val + 512) >> 10)) as usize;
            let idx5 = (64 + ((t_val + 5 * a_val + 512) >> 10)) as usize;
            let idx6 = (64 + ((t_val + 6 * a_val + 512) >> 10)) as usize;
            let idx7 = (64 + ((t_val + 7 * a_val + 512) >> 10)) as usize;
            let (s0, s1) = warp_iki_satir_s16!(idx0, idx1, $c80, $c128);
            let (s2, s3) = warp_iki_satir_s16!(idx2, idx3, $c80, $c128);
            let (s4, s5) = warp_iki_satir_s16!(idx4, idx5, $c80, $c128);
            let (s6, s7) = warp_iki_satir_s16!(idx6, idx7, $c80, $c128);

            let u0 = vuzp1q_s16(s0, s1);
            let u1 = vuzp2q_s16(s0, s1);
            let u2 = vuzp1q_s16(s2, s3);
            let u3 = vuzp2q_s16(s2, s3);
            let u4 = vuzp1q_s16(s4, s5);
            let u5 = vuzp2q_s16(s4, s5);
            let u6 = vuzp1q_s16(s6, s7);
            let u7 = vuzp2q_s16(s6, s7);

            let v0 = vuzp1q_s16(u0, u2);
            let v2 = vuzp2q_s16(u0, u2);
            let v4 = vuzp1q_s16(u4, u6);
            let v6 = vuzp2q_s16(u4, u6);
            let v1 = vuzp1q_s16(u1, u3);
            let v3 = vuzp2q_s16(u1, u3);
            let v5 = vuzp1q_s16(u5, u7);
            let v7 = vuzp2q_s16(u5, u7);

            [
                vuzp1q_s16(v0, v4),
                vuzp1q_s16(v1, v5),
                vuzp1q_s16(v2, v6),
                vuzp1q_s16(v3, v7),
                vuzp2q_s16(v0, v4),
                vuzp2q_s16(v1, v5),
                vuzp2q_s16(v2, v6),
                vuzp2q_s16(v3, v7),
            ]
        }
    }};
}

/// `MC_WARP_FILTER` satırlarının bayt kopyası (`vld1_u8` + `vreinterpret_s8_u8` ile `i8x8`).
static WARP_FILTRE_U8: [[u8; 8]; N_WARP_FILTERS] = warp_filtre_u8();

const fn warp_filtre_u8() -> [[u8; 8]; N_WARP_FILTERS] {
    let mut t = [[0u8; 8]; N_WARP_FILTERS];
    let mut i = 0;
    while i < N_WARP_FILTERS {
        let mut j = 0;
        while j < 8 {
            t[i][j] = MC_WARP_FILTER[i][j] as u8;
            j += 1;
        }
        i += 1;
    }
    t
}

/// 8 sütunun warp filtre satırları (`f_x`, `x = 0..8`; `t + x·a` ile seçilir) işaretli bayt olarak.
#[target_feature(enable = "neon")]
#[inline(always)]
fn warp_filtre8_i8(t: i32, a: i32) -> [int8x8_t; 8] {
    // Açık dizi: `from_fn` kapanışı ayrı simge kalıp her satırda çağrılıyordu.
    macro_rules! r {
        ($x:literal) => {
            vreinterpret_s8_u8(load_u8x8(
                &WARP_FILTRE_U8[(64 + ((t + $x * a + 512) >> 10)) as usize],
            ))
        };
    }
    [r!(0), r!(1), r!(2), r!(3), r!(4), r!(5), r!(6), r!(7)]
}

/// 8 bpc warp yatay satırı: `(Σ p·f + 4) >> 3`, 8 çıktı, sütun başına ayrı filtre (`f[x]`).
///
/// Piksel `p − 128` işaretli bayta indirgenir (`p ^ 0x80`); her çıktı için o sütunun filtresiyle
/// `vmull_s8` (8 × `i16` çarpım), ardından `vpaddq_s16` ağacı (4 + 2 + 1). `Σ f = 128` olduğundan
/// `Σ p·f = Σ (p − 128)·f + 16384`; `|Σ (p − 128)·f| ≤ 28369` ve ara ikili/dörtlü toplamlar
/// `≤ 22766` (tablo taraması) `i16`'ya sığar. `(s + 16384 + 4) >> 3 = ((s + 4) >> 3) + 2048`.
#[target_feature(enable = "neon")]
#[inline]
fn warp_yatay8_i8(src: &[u8], off: usize, f: &[int8x8_t; 8], c80: uint8x16_t) -> int16x8_t {
    let s = vreinterpretq_s8_u8(veorq_u8(load_u8x16(chunk(src, off)), c80));
    let (lo, hi) = (vget_low_s8(s), vget_high_s8(s));
    let p0 = vmull_s8(lo, f[0]);
    let p1 = vmull_s8(vext_s8::<1>(lo, hi), f[1]);
    let p2 = vmull_s8(vext_s8::<2>(lo, hi), f[2]);
    let p3 = vmull_s8(vext_s8::<3>(lo, hi), f[3]);
    let p4 = vmull_s8(vext_s8::<4>(lo, hi), f[4]);
    let p5 = vmull_s8(vext_s8::<5>(lo, hi), f[5]);
    let p6 = vmull_s8(vext_s8::<6>(lo, hi), f[6]);
    let p7 = vmull_s8(vext_s8::<7>(lo, hi), f[7]);
    let r0 = vpaddq_s16(vpaddq_s16(p0, p1), vpaddq_s16(p2, p3));
    let r1 = vpaddq_s16(vpaddq_s16(p4, p5), vpaddq_s16(p6, p7));
    vaddq_s16(vrshrq_n_s16::<3>(vpaddq_s16(r0, r1)), vdupq_n_s16(2048))
}

/// sdot için hazırlanmış warp sütun filtreleri: `lo03 = [f0[0..4], f1[0..4], f2[0..4], f3[0..4]]`,
/// `hi03` aynı sütunların `4..8` baytları; `lo47` / `hi47` sütun 4..7.
#[derive(Clone, Copy)]
struct WarpDot {
    lo03: int8x16_t,
    hi03: int8x16_t,
    lo47: int8x16_t,
    hi47: int8x16_t,
}

#[target_feature(enable = "neon")]
#[inline(always)]
fn warp_dot_filtre(t: i32, a: i32) -> WarpDot {
    macro_rules! r {
        ($x:literal) => {
            load_u8x8(&WARP_FILTRE_U8[(64 + ((t + $x * a + 512) >> 10)) as usize])
        };
    }
    let q01 = vreinterpretq_u32_u8(vcombine_u8(r!(0), r!(1)));
    let q23 = vreinterpretq_u32_u8(vcombine_u8(r!(2), r!(3)));
    let q45 = vreinterpretq_u32_u8(vcombine_u8(r!(4), r!(5)));
    let q67 = vreinterpretq_u32_u8(vcombine_u8(r!(6), r!(7)));
    WarpDot {
        lo03: vreinterpretq_s8_u32(vuzp1q_u32(q01, q23)),
        hi03: vreinterpretq_s8_u32(vuzp2q_u32(q01, q23)),
        lo47: vreinterpretq_s8_u32(vuzp1q_u32(q45, q67)),
        hi47: vreinterpretq_s8_u32(vuzp2q_u32(q45, q67)),
    }
}

/// 8 bpc warp yatay satırı, `sdot` ile (sütun başına filtre; [`warp_yatay8_i8`] ile aynı sonuç).
/// Kaynak `p ^ 0x80` işaretli bayt; `DOT_IDX` pencereleri; toplam `i32`'de (taşma yok).
#[target_feature(enable = "neon,dotprod")]
#[inline]
fn warp_yatay8_sdot(
    src: &[u8],
    off: usize,
    f: &WarpDot,
    c80: uint8x16_t,
    idx: &[uint8x16_t; 3],
) -> int16x8_t {
    let s = vreinterpretq_s8_u8(veorq_u8(load_u8x16(chunk(src, off)), c80));
    let wa = vqtbl1q_s8(s, idx[0]);
    let wb = vqtbl1q_s8(s, idx[1]);
    let wc = vqtbl1q_s8(s, idx[2]);
    let z = vdupq_n_s32(0);
    let a03 = vdotq_s32(vdotq_s32(z, wa, f.lo03), wb, f.hi03);
    let a47 = vdotq_s32(vdotq_s32(z, wb, f.lo47), wc, f.hi47);
    let s16 = vcombine_s16(vmovn_s32(a03), vmovn_s32(a47));
    vaddq_s16(vrshrq_n_s16::<3>(s16), vdupq_n_s16(2048))
}

/// 8 bpc warp yatay satırı, `a == 0` (bütün sütunlar aynı filtre `f`): `vmull_s8` / `vmlal_s8`
/// birikimi (tap başına yayılmış katsayı). Ara toplamlar `Σ|f|·128 ≤ 28416` ile sınırlı.
#[target_feature(enable = "neon")]
#[inline]
fn warp_yatay8_tek(src: &[u8], off: usize, f: int8x8_t, c80: uint8x16_t) -> int16x8_t {
    let s = vreinterpretq_s8_u8(veorq_u8(load_u8x16(chunk(src, off)), c80));
    let (lo, hi) = (vget_low_s8(s), vget_high_s8(s));
    let mut acc = vmull_s8(lo, vdup_lane_s8::<0>(f));
    acc = vmlal_s8(acc, vext_s8::<1>(lo, hi), vdup_lane_s8::<1>(f));
    acc = vmlal_s8(acc, vext_s8::<2>(lo, hi), vdup_lane_s8::<2>(f));
    acc = vmlal_s8(acc, vext_s8::<3>(lo, hi), vdup_lane_s8::<3>(f));
    acc = vmlal_s8(acc, vext_s8::<4>(lo, hi), vdup_lane_s8::<4>(f));
    acc = vmlal_s8(acc, vext_s8::<5>(lo, hi), vdup_lane_s8::<5>(f));
    acc = vmlal_s8(acc, vext_s8::<6>(lo, hi), vdup_lane_s8::<6>(f));
    acc = vmlal_s8(acc, vext_s8::<7>(lo, hi), vdup_lane_s8::<7>(f));
    vaddq_s16(vrshrq_n_s16::<3>(acc), vdupq_n_s16(2048))
}

/// 8 bpc warp yatay geçişi, `a == 0` (satırdaki bütün sütunlar aynı filtre; `b == 0`'da bütün
/// satırlar da aynı filtre, bir kez yüklenir).
#[target_feature(enable = "neon")]
#[inline]
fn warp_yatay8_a0(src: &[u8], ss: usize, mx: i32, b: i32, mid: &mut [int16x8_t; 15]) {
    let c80 = vdupq_n_u8(0x80);
    let tek = |t: i32| {
        vreinterpret_s8_u8(load_u8x8(
            &WARP_FILTRE_U8[(64 + ((t + 512) >> 10)) as usize],
        ))
    };
    if b == 0 {
        let f = tek(mx);
        for (r, m) in mid.iter_mut().enumerate() {
            *m = warp_yatay8_tek(src, r * ss, f, c80);
        }
    } else {
        for (r, m) in mid.iter_mut().enumerate() {
            *m = warp_yatay8_tek(src, r * ss, tek(mx + r as i32 * b), c80);
        }
    }
}

/// 8 bpc warp yatay geçişi (NEON): `a == 0` → [`warp_yatay8_a0`]; aksi halde sütun başına
/// `vmull_s8` + toplama ağacı, `b == 0`'da sütun filtreleri bir kez yüklenir.
#[target_feature(enable = "neon")]
#[inline]
fn warp_yatay8_neon(src: &[u8], ss: usize, mx: i32, a: i32, b: i32, mid: &mut [int16x8_t; 15]) {
    if a == 0 {
        return warp_yatay8_a0(src, ss, mx, b, mid);
    }
    let c80 = vdupq_n_u8(0x80);
    if b == 0 {
        let f = warp_filtre8_i8(mx, a);
        for (r, m) in mid.iter_mut().enumerate() {
            *m = warp_yatay8_i8(src, r * ss, &f, c80);
        }
    } else {
        for (r, m) in mid.iter_mut().enumerate() {
            let f = warp_filtre8_i8(mx + r as i32 * b, a);
            *m = warp_yatay8_i8(src, r * ss, &f, c80);
        }
    }
}

/// 8 bpc warp yatay geçişi (DOTPROD): `a == 0` → [`warp_yatay8_a0`]; aksi halde `sdot`
/// ([`warp_yatay8_sdot`]), `b == 0`'da sütun filtreleri bir kez hazırlanır.
#[target_feature(enable = "neon,dotprod")]
#[inline]
fn warp_yatay8_dot(src: &[u8], ss: usize, mx: i32, a: i32, b: i32, mid: &mut [int16x8_t; 15]) {
    if a == 0 {
        return warp_yatay8_a0(src, ss, mx, b, mid);
    }
    let c80 = vdupq_n_u8(0x80);
    let idx = [
        load_u8x16(&DOT_IDX[0]),
        load_u8x16(&DOT_IDX[1]),
        load_u8x16(&DOT_IDX[2]),
    ];
    if b == 0 {
        let f = warp_dot_filtre(mx, a);
        for (r, m) in mid.iter_mut().enumerate() {
            *m = warp_yatay8_sdot(src, r * ss, &f, c80, &idx);
        }
    } else {
        for (r, m) in mid.iter_mut().enumerate() {
            let f = warp_dot_filtre(mx + r as i32 * b, a);
            *m = warp_yatay8_sdot(src, r * ss, &f, c80, &idx);
        }
    }
}

/// 10 / 12 bpc warp yatay geçişi (`i16` piksel, 32 bit birikim).
#[target_feature(enable = "neon")]
#[inline]
fn warp_yatay16<const BPC: u32>(
    src: &[u8],
    ss: usize,
    mx: i32,
    a: i32,
    b: i32,
    mid: &mut [int16x8_t; 15],
) {
    let ib = 14 - BPC as i32;
    let nh = vdupq_n_s32(-(7 - ib));
    let c80 = vdupq_n_u8(0x80);
    let c128 = vdup_n_u8(128);
    for (r, m) in mid.iter_mut().enumerate() {
        let k = warp_katsayi_vec!(mx + r as i32 * b, a, c80, c128);
        let (pa, pb) = (oku_p16(src, r * ss), oku_p16(src, r * ss + 16));
        let mut lo = vmull_s16(vget_low_s16(pa), vget_low_s16(k[0]));
        let mut hi = vmull_high_s16(pa, k[0]);
        macro_rules! adim {
            ($($j:literal)*) => {$(
                let e = vextq_s16::<$j>(pa, pb);
                lo = vmlal_s16(lo, vget_low_s16(e), vget_low_s16(k[$j]));
                hi = vmlal_high_s16(hi, e, k[$j]);
            )*};
        }
        adim!(1 2 3 4 5 6 7);
        *m = dar16(vrshlq_s32(lo, nh), vrshlq_s32(hi, nh));
    }
}

/// Warp dikey geçişi ve yazım (`T`: `warp8x8t`, `i16` çıktı). `d == 0`'da sütun katsayıları bir
/// kez hesaplanır.
#[target_feature(enable = "neon")]
#[inline]
fn warp_dikey<const BPC: u32, const T: bool>(
    dst: &mut [u8],
    tmp: &mut [i16],
    ds: usize,
    mid: &[int16x8_t; 15],
    c: i32,
    d: i32,
    my: i32,
) {
    let ib = if BPC == 8 { 4 } else { 14 - BPC as i32 };
    let c80 = vdupq_n_u8(0x80);
    let c128 = vdup_n_u8(128);
    let maxv = vdupq_n_u16(((1u32 << BPC) - 1) as u16);
    let nv = vdupq_n_s32(-(7 + ib));
    let bias = vdupq_n_s32(if BPC == 8 { 0 } else { 8192 });
    let k_sabit = if d == 0 {
        Some(warp_katsayi_vec!(my, c, c80, c128))
    } else {
        None
    };
    for y in 0..8 {
        let k = match k_sabit {
            Some(k) => k,
            None => warp_katsayi_vec!(my + y as i32 * d, c, c80, c128),
        };
        let mut lo = vmull_s16(vget_low_s16(mid[y]), vget_low_s16(k[0]));
        let mut hi = vmull_high_s16(mid[y], k[0]);
        for j in 1..8 {
            lo = vmlal_s16(lo, vget_low_s16(mid[y + j]), vget_low_s16(k[j]));
            hi = vmlal_high_s16(hi, mid[y + j], k[j]);
        }
        if T {
            let lo = vsubq_s32(vrshrq_n_s32::<7>(lo), bias);
            let hi = vsubq_s32(vrshrq_n_s32::<7>(hi), bias);
            store_i16x8(chunk_mut(tmp, y * ds), dar16(lo, hi));
        } else if BPC == 8 {
            let u = vcombine_u16(vqrshrun_n_s32::<11>(lo), vqrshrun_n_s32::<11>(hi));
            store_u8x8(chunk_mut(dst, y * ds), vqmovn_u16(u));
        } else {
            let v = kirp16(vrshlq_s32(lo, nv), vrshlq_s32(hi, nv), maxv);
            yaz_u16(dst, y * ds, v, 8);
        }
    }
}

/// Warp gövdesi, NEON (`T`: `warp8x8t`, `i16` çıktı). Sözleşme girişte denetlendi.
#[target_feature(enable = "neon")]
pub(super) fn warp_neon<const BPC: u32, const T: bool>(
    dst: &mut [u8],
    tmp: &mut [i16],
    ds: usize,
    src: &[u8],
    ss: usize,
    abcd: &[i16; 4],
    mx: i32,
    my: i32,
) {
    let [a, b, c, d] = abcd.map(i32::from);
    let mut mid = [vdupq_n_s16(0); 15];
    if BPC == 8 {
        warp_yatay8_neon(src, ss, mx, a, b, &mut mid);
    } else {
        warp_yatay16::<BPC>(src, ss, mx, a, b, &mut mid);
    }
    warp_dikey::<BPC, T>(dst, tmp, ds, &mid, c, d, my);
}

/// Warp gövdesi, 8 bpc DOTPROD (yatay geçiş `sdot`; dikey geçiş [`warp_neon`] ile ortak).
#[target_feature(enable = "neon,dotprod")]
pub(super) fn warp_dot<const T: bool>(
    dst: &mut [u8],
    tmp: &mut [i16],
    ds: usize,
    src: &[u8],
    ss: usize,
    abcd: &[i16; 4],
    mx: i32,
    my: i32,
) {
    let [a, b, c, d] = abcd.map(i32::from);
    let mut mid = [vdupq_n_s16(0); 15];
    warp_yatay8_dot(src, ss, mx, a, b, &mut mid);
    warp_dikey::<8, T>(dst, tmp, ds, &mid, c, d, my);
}

/// `warp8x8` / `warp8x8t` sözleşmesi (`oge_bayt`: `warp8x8` 16 bpc'de 2, `warp8x8t` 1).
#[inline]
pub(super) fn warp_kabul<const BPC: u32, const T: bool>(
    src_len: usize,
    ss: usize,
    abcd: &[i16; 4],
    mx: i32,
    my: i32,
    dst_len: usize,
    ds: usize,
    bd: BitDepth,
    bdmax: u16,
) -> bool {
    bd_uyumlu::<BPC>(bd, bdmax)
        && if BPC == 8 {
            warp_sozlesmesi(src_len, ss, abcd, mx, my, dst_len, ds)
        } else {
            warp16_sozlesmesi(
                src_len,
                ss,
                abcd,
                mx,
                my,
                dst_len,
                ds,
                if T { 1 } else { 2 },
                bd,
                bdmax,
            )
        }
}

/// `warp8x8` NEON yuvası; yalnız [`NeonToken`] ile.
#[must_use]
pub const fn warp_fn<const BPC: u32>(_neon: NeonToken) -> Warp8x8Fn {
    giris::mc_warp::<BPC>
}

/// `warp8x8t` NEON yuvası; yalnız [`NeonToken`] ile.
#[must_use]
pub const fn warp_t_fn<const BPC: u32>(_neon: NeonToken) -> Warp8x8tFn {
    giris::mc_warp_t::<BPC>
}

/// `warp8x8` 8 bpc DOTPROD yuvası; yalnız [`DotprodToken`] ile.
#[must_use]
pub const fn warp_dot_fn(_dot: DotprodToken) -> Warp8x8Fn {
    giris::mc_warp_dot
}

/// `warp8x8t` 8 bpc DOTPROD yuvası; yalnız [`DotprodToken`] ile.
#[must_use]
pub const fn warp_t_dot_fn(_dot: DotprodToken) -> Warp8x8tFn {
    giris::mc_warp_t_dot
}

// ---------------------------------------------------------------------------
// `emu_edge`
// ---------------------------------------------------------------------------

/// `_memcpy` çağrısız NEON bayt kopyası (`dst[d_off..d_off+len] <- src[s_off..s_off+len]`).
/// Kuyruk çakışan son yüklemeyle (`len - 16` / `len - 8` / ...): dal zinciri yerine tek
/// ek kopya; `dst` ile `src` ayrı dilimler olduğundan çakışan yazım aynı veriyi yazar.
#[target_feature(enable = "neon")]
#[inline(always)]
fn kopyala_bayt_neon(dst: &mut [u8], d_off: usize, src: &[u8], s_off: usize, len: usize) {
    if len >= 16 {
        let mut i = 0usize;
        while i + 16 <= len {
            store_u8x16(chunk_mut(dst, d_off + i), load_u8x16(chunk(src, s_off + i)));
            i += 16;
        }
        if i < len {
            let k = len - 16;
            store_u8x16(chunk_mut(dst, d_off + k), load_u8x16(chunk(src, s_off + k)));
        }
    } else if len >= 8 {
        let (a, b) = (
            load_u8x8(chunk(src, s_off)),
            load_u8x8(chunk(src, s_off + len - 8)),
        );
        store_u8x8(chunk_mut(dst, d_off), a);
        store_u8x8(chunk_mut(dst, d_off + len - 8), b);
    } else if len >= 4 {
        let (a, b) = (
            *chunk::<u8, 4>(src, s_off),
            *chunk::<u8, 4>(src, s_off + len - 4),
        );
        *chunk_mut::<u8, 4>(dst, d_off) = a;
        *chunk_mut::<u8, 4>(dst, d_off + len - 4) = b;
    } else if len >= 2 {
        let (a, b) = (
            *chunk::<u8, 2>(src, s_off),
            *chunk::<u8, 2>(src, s_off + len - 2),
        );
        *chunk_mut::<u8, 2>(dst, d_off) = a;
        *chunk_mut::<u8, 2>(dst, d_off + len - 2) = b;
    } else if len == 1 {
        dst[d_off] = src[s_off];
    }
}

/// Referans satırı `[src_row .. src_row + n)` bloğunu `dst` içinde `rows` ardışık satıra çoğaltır.
#[target_feature(enable = "neon")]
#[inline]
fn cogalt_satirlar_neon(
    dst: &mut [u8],
    src_row: usize,
    dst_first_row: usize,
    ds: usize,
    n: usize,
    rows: usize,
) {
    if rows == 0 {
        return;
    }
    if n <= 32 {
        // Sık karşılaşılan `bw * bpp <= 32` durumunda referans satırı yazmaçlarda tut (`0` `memmove`).
        let mut buf = [0u8; 32];
        kopyala_bayt_neon(&mut buf, 0, dst, src_row, n);
        let v0 = load_u8x16(chunk(&buf, 0));
        let v1 = load_u8x16(chunk(&buf, 16));
        for r in 0..rows {
            let d = dst_first_row + r * ds;
            if n >= 16 {
                store_u8x16(chunk_mut(dst, d), v0);
            }
            if n == 32 {
                store_u8x16(chunk_mut(dst, d + 16), v1);
            } else {
                let rem_i = n & !15;
                let mut i = rem_i;
                if i + 8 <= n {
                    store_u8x8(chunk_mut(dst, d + i), load_u8x8(chunk(&buf, i)));
                    i += 8;
                }
                if i + 4 <= n {
                    *chunk_mut::<u8, 4>(dst, d + i) = *chunk::<u8, 4>(&buf, i);
                    i += 4;
                }
                if i + 2 <= n {
                    *chunk_mut::<u8, 2>(dst, d + i) = *chunk::<u8, 2>(&buf, i);
                    i += 2;
                }
                if i < n {
                    dst[d + i] = buf[i];
                }
            }
        }
        return;
    }
    for r in 0..rows {
        let d = dst_first_row + r * ds;
        let mut i = 0usize;
        while i + 16 <= n {
            let v = load_u8x16(chunk(dst, src_row + i));
            store_u8x16(chunk_mut(dst, d + i), v);
            i += 16;
        }
        while i < n {
            dst[d + i] = dst[src_row + i];
            i += 1;
        }
    }
}

/// Bir satırın `[bas, bas + n)` piksellerini `p` ile doldurur (`_memcpy` çağrısız NEON saklamaları).
#[target_feature(enable = "neon")]
#[inline(always)]
fn doldur<const BPC: u32>(dst: &mut [u8], bas: usize, n: usize, p: u16) {
    let bpp = if BPC == 8 { 1 } else { 2 };
    let v = if BPC == 8 {
        vdupq_n_u8(p as u8)
    } else {
        vreinterpretq_u8_u16(vdupq_n_u16(p))
    };
    let w64 = vget_lane_u64::<0>(vreinterpret_u64_u8(vget_low_u8(v)));
    // Kuyruk çakışan son saklamayla (aynı değer yazılır); 16 bpc'de `len` çifttir, çakışan
    // saklama başlangıçları da çift kalır (piksel hizası korunur).
    let len = n * bpp;
    let son = bas + len;
    if len >= 16 {
        let mut o = bas;
        while o + 16 <= son {
            store_u8x16(chunk_mut(dst, o), v);
            o += 16;
        }
        if o < son {
            store_u8x16(chunk_mut(dst, son - 16), v);
        }
    } else if len >= 8 {
        *chunk_mut::<u8, 8>(dst, bas) = w64.to_ne_bytes();
        *chunk_mut::<u8, 8>(dst, son - 8) = w64.to_ne_bytes();
    } else if len >= 4 {
        *chunk_mut::<u8, 4>(dst, bas) = (w64 as u32).to_ne_bytes();
        *chunk_mut::<u8, 4>(dst, son - 4) = (w64 as u32).to_ne_bytes();
    } else if len >= 2 {
        *chunk_mut::<u8, 2>(dst, bas) = (w64 as u16).to_ne_bytes();
        *chunk_mut::<u8, 2>(dst, son - 2) = (w64 as u16).to_ne_bytes();
    } else if len == 1 {
        dst[bas] = w64 as u8;
    }
}

/// [`emu_satirlar`] geometrisi.
struct EmuSatir {
    ref_row: usize,
    ss: usize,
    ds: usize,
    ust: usize,
    ch: usize,
    sol: usize,
    sag: usize,
    cw: usize,
}

/// `emu_edge` orta satırları: `kopya(dst, d, s)` satırın iç kısmını kopyalar (uzunluğa göre
/// monomorf), kenarlar [`doldur`] ile.
#[target_feature(enable = "neon")]
#[inline]
fn emu_satirlar<const BPC: u32>(
    dst: &mut [u8],
    g: &EmuSatir,
    kopya: impl Fn(&mut [u8], usize, usize),
) {
    let bpp = if BPC == 8 { 1 } else { 2 };
    let piksel = |s: &[u8], o: usize| -> u16 {
        if BPC == 8 {
            u16::from(s[o])
        } else {
            u16::from_ne_bytes([s[o], s[o + 1]])
        }
    };
    for row in 0..g.ch {
        let s = g.ref_row + row * g.ss;
        let d = (g.ust + row) * g.ds;
        kopya(dst, d + g.sol * bpp, s);
        if g.sol > 0 {
            let p = piksel(dst, d + g.sol * bpp);
            doldur::<BPC>(dst, d, g.sol, p);
        }
        if g.sag > 0 {
            let p = piksel(dst, d + (g.sol + g.cw - 1) * bpp);
            doldur::<BPC>(dst, d + (g.sol + g.cw) * bpp, g.sag, p);
        }
    }
}

/// `emu_edge` gövdesi (`_memcpy` / `_memmove` çağrısız NEON satır kopyalama ve çoğaltma).
#[target_feature(enable = "neon")]
pub(super) fn emu_edge_neon<const BPC: u32>(
    bw: usize,
    bh: usize,
    iw: usize,
    ih: usize,
    x: i32,
    y: i32,
    dst: &mut [u8],
    ds: usize,
    src: &[u8],
    ss: usize,
) {
    let bpp = if BPC == 8 { 1 } else { 2 };
    let [bw_i, bh_i, iw_i, ih_i] = [bw, bh, iw, ih].map(|v| v as i64);
    let (x64, y64) = (i64::from(x), i64::from(y));
    let ref_row = y64.clamp(0, ih_i - 1) as usize * ss + x64.clamp(0, iw_i - 1) as usize * bpp;
    let sol = (-x64).clamp(0, bw_i - 1) as usize;
    let sag = (x64 + bw_i - iw_i).clamp(0, bw_i - 1) as usize;
    let ust = (-y64).clamp(0, bh_i - 1) as usize;
    let alt = (y64 + bh_i - ih_i).clamp(0, bh_i - 1) as usize;
    let cw = bw - sol - sag;
    let ch = bh - ust - alt;
    // Satır kopyası uzunluk sınıfına göre bir kez seçilir (satır döngüsünde uzunluk dalı yok):
    // 16..=32 ve 33..=64 bayt iki çakışan sabit boyutlu kopya (`dst` / `src` ayrı dilimler).
    let n = cw * bpp;
    let g = EmuSatir {
        ref_row,
        ss,
        ds,
        ust,
        ch,
        sol,
        sag,
        cw,
    };
    match n {
        16..=32 => emu_satirlar::<BPC>(dst, &g, |dst, d, s| {
            let (a, b) = (
                load_u8x16(chunk(src, s)),
                load_u8x16(chunk(src, s + n - 16)),
            );
            store_u8x16(chunk_mut(dst, d), a);
            store_u8x16(chunk_mut(dst, d + n - 16), b);
        }),
        33..=64 => emu_satirlar::<BPC>(dst, &g, |dst, d, s| {
            let (a, b) = (*chunk::<u8, 32>(src, s), *chunk::<u8, 32>(src, s + n - 32));
            *chunk_mut::<u8, 32>(dst, d) = a;
            *chunk_mut::<u8, 32>(dst, d + n - 32) = b;
        }),
        _ => emu_satirlar::<BPC>(dst, &g, |dst, d, s| kopyala_bayt_neon(dst, d, src, s, n)),
    }
    let n = bw * bpp;
    cogalt_satirlar_neon(dst, ust * ds, 0, ds, n, ust);
    let last = (ust + ch - 1) * ds;
    cogalt_satirlar_neon(dst, last, (ust + ch) * ds, ds, n, alt);
}

/// `emu_edge` sözleşmesi.
#[inline]
pub(super) fn emu_edge_kabul<const BPC: u32>(
    bw: usize,
    bh: usize,
    iw: usize,
    ih: usize,
    x: i32,
    y: i32,
    dst_len: usize,
    ds: usize,
    src_len: usize,
    ss: usize,
    bd: BitDepth,
    bdmax: u16,
) -> bool {
    bd_uyumlu::<BPC>(bd, bdmax)
        && if BPC == 8 {
            kenar_sozlesmesi(bw, bh, iw, ih, x, y, dst_len, ds, src_len, ss)
        } else {
            kenar16_sozlesmesi(bw, bh, iw, ih, x, y, dst_len, ds, src_len, ss, bd, bdmax)
        }
}

/// `emu_edge` NEON yuvası; yalnız [`NeonToken`] ile.
#[must_use]
pub const fn emu_edge_fn<const BPC: u32>(_neon: NeonToken) -> EmuEdgeFn {
    giris::mc_emu_edge::<BPC>
}

/// Giriş sözleşmesi kodlamasının eski biçimle eşdeğerliği (ARM6 S1).
#[cfg(test)]
mod kabul_esdegerlik {
    use super::{bd_uyumlu, prep_kabul, put_kabul};
    use crate::dsp::mc::{MC_KUYRUK, simd_sozlesmesi, simd16_sozlesmesi};
    use crate::frame::BitDepth;

    /// `put` sözleşmesi (8 / 10 / 12 bpc).
    pub(super) fn put_kabul_eski<const BPC: u32>(
        dst_len: usize,
        ds: usize,
        src_len: usize,
        ss: usize,
        w: usize,
        h: usize,
        mx: u8,
        my: u8,
        bd: BitDepth,
        bdmax: u16,
    ) -> bool {
        let bpp = if BPC == 8 { 1 } else { 2 };
        bd_uyumlu::<BPC>(bd, bdmax)
            && h >= 1
            && w.checked_mul(bpp).is_some_and(|wb| {
                ds >= wb
                    && (h - 1)
                        .checked_mul(ds)
                        .and_then(|v| v.checked_add(wb))
                        .is_some_and(|son| {
                            if BPC == 8 {
                                simd_sozlesmesi(src_len, ss, w, h, mx, my, dst_len, son)
                            } else {
                                simd16_sozlesmesi(
                                    src_len, ss, w, h, mx, my, bd, bdmax, dst_len, son,
                                )
                            }
                        })
            })
    }

    /// `prep` sözleşmesi (8 / 10 / 12 bpc).
    pub(super) fn prep_kabul_eski<const BPC: u32>(
        tmp_len: usize,
        src_len: usize,
        ss: usize,
        w: usize,
        h: usize,
        mx: u8,
        my: u8,
        bd: BitDepth,
        bdmax: u16,
    ) -> bool {
        bd_uyumlu::<BPC>(bd, bdmax)
            && w.checked_mul(h).is_some_and(|wh| {
                if BPC == 8 {
                    simd_sozlesmesi(src_len, ss, w, h, mx, my, tmp_len, wh)
                } else {
                    simd16_sozlesmesi(src_len, ss, w, h, mx, my, bd, bdmax, tmp_len, wh)
                }
            })
    }

    const BDLER: [(BitDepth, u16); 5] = [
        (BitDepth::Eight, 255),
        (BitDepth::Ten, 1023),
        (BitDepth::Twelve, 4095),
        (BitDepth::Ten, 255),
        (BitDepth::Eight, 1023),
    ];

    /// Bir vakayı üç bit derinliği yuvasında karşılaştırır.
    fn karsilastir(dl: usize, ds: usize, sl: usize, ss: usize, w: usize, h: usize, mx: u8, my: u8) {
        for (bd, bdmax) in BDLER {
            assert_eq!(
                put_kabul::<8>(dl, ds, sl, ss, w, h, mx, my, bd, bdmax),
                put_kabul_eski::<8>(dl, ds, sl, ss, w, h, mx, my, bd, bdmax),
                "put 8 dl={dl} ds={ds} sl={sl} ss={ss} w={w} h={h} mx={mx} my={my} {bd:?}/{bdmax}"
            );
            assert_eq!(
                put_kabul::<10>(dl, ds, sl, ss, w, h, mx, my, bd, bdmax),
                put_kabul_eski::<10>(dl, ds, sl, ss, w, h, mx, my, bd, bdmax),
                "put 10 dl={dl} ds={ds} sl={sl} ss={ss} w={w} h={h} {bd:?}/{bdmax}"
            );
            assert_eq!(
                put_kabul::<12>(dl, ds, sl, ss, w, h, mx, my, bd, bdmax),
                put_kabul_eski::<12>(dl, ds, sl, ss, w, h, mx, my, bd, bdmax),
                "put 12 dl={dl} ds={ds} sl={sl} ss={ss} w={w} h={h} {bd:?}/{bdmax}"
            );
            assert_eq!(
                prep_kabul::<8>(dl, sl, ss, w, h, mx, my, bd, bdmax),
                prep_kabul_eski::<8>(dl, sl, ss, w, h, mx, my, bd, bdmax),
                "prep 8 dl={dl} sl={sl} ss={ss} w={w} h={h} {bd:?}/{bdmax}"
            );
            assert_eq!(
                prep_kabul::<10>(dl, sl, ss, w, h, mx, my, bd, bdmax),
                prep_kabul_eski::<10>(dl, sl, ss, w, h, mx, my, bd, bdmax),
                "prep 10 dl={dl} sl={sl} ss={ss} w={w} h={h} {bd:?}/{bdmax}"
            );
        }
    }

    /// Hedef adımı / uzunluğu uç değerleri: `w`, `h` ∈ 0..=256 tamamı.
    #[test]
    fn put_prep_kabul_uc_degerler() {
        let ust8 = !(usize::MAX >> 8);
        for w in 0..=256usize {
            for h in 0..=256usize {
                let ss = (w + 7) * 2;
                let sl = (h + 6) * ss + ss + MC_KUYRUK;
                let wb = 2 * w;
                let mut adimlar =
                    alloc::vec![0, 1, w.wrapping_sub(1), w, wb.wrapping_sub(1), wb, wb + 1];
                adimlar.extend([ust8 - 1, ust8, ust8 + 1, usize::MAX >> 1, usize::MAX]);
                if let Some(e) = usize::MAX.checked_div(h.wrapping_sub(1)) {
                    adimlar.extend([e - 1, e, e.saturating_add(1)]);
                }
                for ds in adimlar {
                    let mut uz = alloc::vec![0usize, 1, usize::MAX >> 1, usize::MAX];
                    for b in [w, wb] {
                        let g = h.wrapping_sub(1) as u128 * ds as u128 + b as u128;
                        if let Ok(g) = usize::try_from(g) {
                            uz.extend([g.wrapping_sub(1), g, g.saturating_add(1)]);
                        }
                    }
                    uz.extend([w * h, (w * h).wrapping_sub(1)]);
                    for dl in uz {
                        karsilastir(dl, ds, sl, ss, w, h, 3, 9);
                    }
                }
            }
        }
    }

    /// Rastgele 2 M vaka × 5 bit derinliği × 5 yuva = 50 M karşılaştırma (sınır komşuluklarına çekilmiş).
    #[test]
    fn put_prep_kabul_rastgele() {
        let mut s = 0x2545_f491_4f6c_dd1du64;
        let mut r = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        for _ in 0..2_000_000u32 {
            let a = r();
            let w = (a & 0x1ff) as usize;
            let h = ((a >> 9) & 0x1ff) as usize;
            let mx = ((a >> 18) % 20) as u8;
            let my = ((a >> 23) % 20) as u8;
            let b = r();
            let ss = match b & 3 {
                0 => r() as usize,
                _ => ((w + 7) * 2)
                    .wrapping_add((b >> 2 & 0x1f) as usize)
                    .wrapping_sub(0x14),
            };
            let sl = match b >> 8 & 3 {
                0 => r() as usize,
                _ => (h + 6)
                    .wrapping_mul(ss)
                    .wrapping_add((w + 7) * 2 + MC_KUYRUK)
                    .wrapping_add((b >> 10 & 7) as usize)
                    .wrapping_sub(4),
            };
            let ds = match b >> 13 & 3 {
                0 => r() as usize,
                1 => (!(usize::MAX >> 8))
                    .wrapping_add((b >> 15 & 0xff) as usize)
                    .wrapping_sub(0x80),
                _ => (2 * w)
                    .wrapping_add((b >> 15 & 0x1f) as usize)
                    .wrapping_sub(0x10),
            };
            let dl = match b >> 20 & 3 {
                0 => r() as usize,
                1 => (w * h).wrapping_add((b >> 22 & 3) as usize).wrapping_sub(2),
                _ => h
                    .wrapping_sub(1)
                    .wrapping_mul(ds)
                    .wrapping_add(w << (b >> 22 & 1))
                    .wrapping_add((b >> 23 & 3) as usize)
                    .wrapping_sub(2),
            };
            karsilastir(dl, ds, sl, ss, w, h, mx, my);
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::dsp::mc_tables::MC_SUBPEL_FILTERS;

    /// 8 bpc 8-tap toplamının `i16`'ya sığdığının kanıtı (modül belgesi, SMD-02).
    #[test]
    fn sekiz_bpc_i16_toplam_siniri() {
        for tablo in &MC_SUBPEL_FILTERS {
            for f in tablo {
                let pozitif: i32 = f.iter().map(|&c| i32::from(c).max(0)).sum();
                let negatif: i32 = f.iter().map(|&c| i32::from(c).min(0)).sum();
                assert_eq!(f.iter().map(|&c| i32::from(c)).sum::<i32>(), 64);
                assert!(255 * pozitif + 34 <= i32::from(i16::MAX), "{f:?}");
                assert!(255 * negatif >= i32::from(i16::MIN), "{f:?}");
            }
        }
    }
}

/// Yerel tek karşılaştırmalı [`chunk`] / [`chunk_mut`]'ın sınır anlamı
/// [`crate::dsp::arm::mem`] biçimiyle aynı: içerideyse doğru dilim, dışarıdaysa panik.
/// `catch_unwind` `std` ister; `--no-default-features` (no_std) test derlemesinde bu modül yoktur.
#[cfg(all(test, feature = "std"))]
mod chunk_sinir {
    use super::{chunk, chunk_mut};
    use crate::dsp::arm::mem;

    fn ayni_mi(len: usize, at: usize) -> bool {
        let v: Vec<u8> = (0..len).map(|i| i as u8).collect();
        let yeni = std::panic::catch_unwind(|| *chunk::<u8, 4>(&v, at));
        let eski = std::panic::catch_unwind(|| *mem::chunk::<u8, 4>(&v, at));
        let mut a = v.clone();
        let mut b = v.clone();
        let yeni_m = std::panic::catch_unwind(move || {
            *chunk_mut::<u8, 4>(&mut a, at) = [9; 4];
            a
        });
        let eski_m = std::panic::catch_unwind(move || {
            *mem::chunk_mut::<u8, 4>(&mut b, at) = [9; 4];
            b
        });
        yeni.ok() == eski.ok() && yeni_m.ok() == eski_m.ok()
    }

    #[test]
    fn eski_chunk_ile_ayni_sinir() {
        let onceki = std::panic::take_hook();
        std::panic::set_hook(Box::new(|_| {}));
        let mut hepsi = true;
        for len in 0..12 {
            for at in (0..16).chain([usize::MAX - 4, usize::MAX - 3, usize::MAX]) {
                hepsi &= ayni_mi(len, at);
            }
        }
        std::panic::set_hook(onceki);
        assert!(hepsi);
    }

    #[test]
    fn sinirda_icerde_bir_otesi_panik() {
        let v = [1u8, 2, 3, 4, 5, 6];
        assert_eq!(*chunk::<u8, 4>(&v, 2), [3, 4, 5, 6]);
        assert!(std::panic::catch_unwind(|| *chunk::<u8, 4>(&v, 3)).is_err());
        assert!(std::panic::catch_unwind(|| *chunk::<u8, 4>(&v[..3], 0)).is_err());
        let mut w = [0u8; 6];
        *chunk_mut::<u8, 4>(&mut w, 2) = [7; 4];
        assert_eq!(w, [0, 0, 7, 7, 7, 7]);
        assert!(std::panic::catch_unwind(move || *chunk_mut::<u8, 4>(&mut w, 3) = [0; 4]).is_err());
    }
}

/// `emu_edge` NEON girişinin sözleşme dışı girdide skalere devri: hedef dilimi son satırın sonuna
/// bir bayt eksik (8 ve 16 bpc) ve `bdmax` bit derinliğiyle tutarsız (16 bpc: 10 bit + 4095;
/// 8 bpc: 1023). NEON gövdesine girilmez, nöbetçi baytlar değişmez (skaler gövde de bu girdilerde
/// yazmadan döner), devir sayılır. Sayaç süreç geneli ve testler paralel koştuğu için artış
/// `≥ 1` olarak denetlenir. 16 bpc tutarsız `bdmax`'ı `kenar16_sozlesmesi` de reddeder; 8 bpc
/// durumunu yalnız `bd_uyumlu` yakalar.
#[cfg(test)]
mod emu_edge_devir {
    use super::emu_edge_fn;
    use crate::cpu::{CpuFlags, NeonToken};
    use crate::dsp::mc::{EmuEdgeFn, skaler_devir_sayisi};
    use crate::frame::BitDepth;
    use alloc::{vec, vec::Vec};

    const NOBETCI: u8 = 0x5A;
    const BW: usize = 8;
    const BH: usize = 8;
    const IW: usize = 32;
    const IH: usize = 32;

    fn yuva<const BPC: u32>() -> Option<EmuEdgeFn> {
        NeonToken::new(CpuFlags::NEON).map(emu_edge_fn::<BPC>)
    }

    /// Kaynak görüntü (piksel başına `pb` bayt) ve hedef satır adımı (bayt).
    fn girdi(pb: usize) -> (Vec<u8>, usize, usize) {
        let ss = IW * pb;
        let goruntu = (0..ss * IH).map(|i| (i * 7 + 1) as u8).collect();
        (goruntu, ss, BW * pb)
    }

    /// Önce tam boy hedefle NEON'un yazdığı doğrulanır (test anlamlı), sonra kısa hedefle
    /// yazılmadığı ve devrin sayıldığı.
    fn kisa_hedef<const BPC: u32>(bd: BitDepth, bdmax: u16, pb: usize) {
        let Some(f) = yuva::<BPC>() else {
            return;
        };
        let (goruntu, ss, ds) = girdi(pb);
        let tam_boy = (BH - 1) * ds + BW * pb;
        let mut tam = vec![NOBETCI; tam_boy];
        f(BW, BH, IW, IH, 3, 3, &mut tam, ds, &goruntu, ss, bd, bdmax);
        assert!(
            tam.iter().any(|&v| v != NOBETCI),
            "tam boy hedefe yazılmalı"
        );
        let mut a = vec![NOBETCI; tam_boy - 1];
        let d0 = skaler_devir_sayisi();
        f(BW, BH, IW, IH, 3, 3, &mut a, ds, &goruntu, ss, bd, bdmax);
        assert!(a.iter().all(|&v| v == NOBETCI), "kısa hedefe yazılmamalı");
        assert!(skaler_devir_sayisi() > d0, "kısa hedef skalere devretmeli");
    }

    fn tutarsiz_bdmax<const BPC: u32>(bd: BitDepth, bdmax: u16, pb: usize) {
        let Some(f) = yuva::<BPC>() else {
            return;
        };
        let (goruntu, ss, ds) = girdi(pb);
        let mut a = vec![NOBETCI; (BH - 1) * ds + BW * pb];
        let d0 = skaler_devir_sayisi();
        f(BW, BH, IW, IH, 3, 3, &mut a, ds, &goruntu, ss, bd, bdmax);
        assert!(
            a.iter().all(|&v| v == NOBETCI),
            "tutarsız bit derinliğinde yazılmamalı"
        );
        assert!(
            skaler_devir_sayisi() > d0,
            "tutarsız bit derinliği skalere devretmeli"
        );
    }

    #[test]
    fn kisa_hedef_skalere_devreder() {
        kisa_hedef::<8>(BitDepth::Eight, 255, 1);
        kisa_hedef::<10>(BitDepth::Ten, 1023, 2);
        kisa_hedef::<12>(BitDepth::Twelve, 4095, 2);
    }

    #[test]
    fn tutarsiz_bdmax_skalere_devreder() {
        tutarsiz_bdmax::<10>(BitDepth::Ten, 4095, 2);
        tutarsiz_bdmax::<12>(BitDepth::Twelve, 1023, 2);
        tutarsiz_bdmax::<8>(BitDepth::Eight, 1023, 1);
    }
}
