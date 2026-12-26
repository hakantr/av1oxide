//! 10/12 bpc Wiener (7 ve 5 dokunuşlu) AVX512ICL hızlı yolu — dav1d
//! `wiener_filter7_16bpc` yöntemi (`src/x86/looprestoration16_avx512.asm:61-360`).
//!
//! 8 bpc kardeşiyle ([`super::lr_avx512_wiener`]) aynı akış: satır başına tek
//! geçiş (yeni yatay satır yazmaçta üretilir, halkadaki altı satırla birlikte
//! dikey süzgece girer), halka yuva dizinleri yazmaçta, kaynak satır `pad`
//! tamponuna kopyalanmadan doğrudan (yedi hizasız yükleme), kenarlar maskeli
//! yükleme + `vpermt2w` ile. 5 dokunuşlu süzgeç `f0 = f6 = 0` olan 7 dokunuşludur.
//!
//! `vpdpwssds`: bölünmeyen çarpım-toplam (bkz. [`super::lr_avx512_wiener`]). Ağırlıkların
//! mutlak toplamı en çok 308, girdiler `i16`: `|toplam| < 2²⁴`, doygunluğa ulaşılmaz.

#![forbid(unsafe_code)]
#![allow(clippy::too_many_arguments, clippy::needless_range_loop)]

use core::arch::x86_64::{
    __m512i, _mm512_add_epi16, _mm512_add_epi32, _mm512_dpwssds_epi32, _mm512_madd_epi16,
    _mm512_max_epi16, _mm512_min_epi16, _mm512_packs_epi32, _mm512_set1_epi16, _mm512_set1_epi32,
    _mm512_setzero_si512, _mm512_srai_epi16, _mm512_srai_epi32, _mm512_unpackhi_epi16,
    _mm512_unpacklo_epi16,
};

use crate::dsp::lr::LrEdgeFlags;
use crate::dsp::x86::lr_avx512_wiener::{HSatir, Yuvalar, nch};
use crate::dsp::x86::lr_sse2::{LrCtx, RowRef};
use crate::dsp::x86::lr16_avx512_sgr::{Row16, row16_at, taps16_7};
use crate::dsp::x86::mem;

/// Çağrı başına sabitler.
#[derive(Clone, Copy)]
pub(crate) struct Wiener16K {
    f01: i32,
    f23: i32,
    f45: i32,
    f6z: i32,
    g01: i32,
    g23: i32,
    g45: i32,
    g6z: i32,
    bd12: bool,
    /// Yatay / dikey süzgeç simetrik (`f0 = f6`, `f1 = f5`, `f2 = f4`): simetrik çiftler önce toplanır.
    simh: bool,
    simv: bool,
}

fn cift(a: i16, b: i16) -> i32 {
    (i32::from(a) & 0xffff) | (i32::from(b) << 16)
}

impl Wiener16K {
    /// `tap5` ise `f0 = f6 = 0` (5 dokunuşlu: ilk/son dokunuş yok sayılır).
    #[inline]
    pub(crate) fn yeni(filter: &[[i16; 8]; 2], tap5: bool, bd12: bool) -> Self {
        let (mut fh, mut fv) = (filter[0], filter[1]);
        if tap5 {
            fh[0] = 0;
            fh[6] = 0;
            fv[0] = 0;
            fv[6] = 0;
        }
        Self {
            f01: cift(fh[0], fh[1]),
            f23: cift(fh[2], fh[3]),
            f45: cift(fh[4], fh[5]),
            f6z: cift(fh[6], 0),
            g01: cift(fv[0], fv[1]),
            g23: cift(fv[2], fv[3]),
            g45: cift(fv[4], fv[5]),
            g6z: cift(fv[6], 0),
            bd12,
            simh: fh[0] == fh[6] && fh[1] == fh[5] && fh[2] == fh[4],
            simv: fv[0] == fv[6] && fv[1] == fv[5] && fv[2] == fv[4],
        }
    }
}

struct Sabit {
    f01: __m512i,
    f23: __m512i,
    f45: __m512i,
    f6z: __m512i,
    g01: __m512i,
    g23: __m512i,
    g45: __m512i,
    g6z: __m512i,
    hbase: __m512i,
    vbase: __m512i,
    maxpx: __m512i,
    bd12: bool,
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
#[inline]
fn sabit(k: &Wiener16K) -> Sabit {
    let bd12 = k.bd12;
    let bpc: i32 = if bd12 { 12 } else { 10 };
    let round_bits_v: i32 = if bd12 { 9 } else { 11 };
    let const_off = -(1i32 << (bpc + round_bits_v - 1)) + (1i32 << (round_bits_v - 1));
    Sabit {
        f01: _mm512_set1_epi32(k.f01),
        f23: _mm512_set1_epi32(k.f23),
        f45: _mm512_set1_epi32(k.f45),
        f6z: _mm512_set1_epi32(k.f6z),
        g01: _mm512_set1_epi32(k.g01),
        g23: _mm512_set1_epi32(k.g23),
        g45: _mm512_set1_epi32(k.g45),
        g6z: _mm512_set1_epi32(k.g6z),
        // Ara satırlar `h − 16384` olarak saklanır ([−16384, 16383]): taban bu kaydırmayı
        // yatay aşağı kaydırmayla ölçekli çıkarır (dikey taban dengeler).
        hbase: _mm512_set1_epi32(if bd12 { -262_128 } else { -65_532 }),
        vbase: _mm512_set1_epi32(const_off + (16384 << 7)),
        maxpx: _mm512_set1_epi16(((1i32 << bpc) - 1) as i16),
        bd12,
    }
}

/// 32 çıktı pikseli için yatay süzgeç (yedi pencere `t[0..7]`): `i16` `[0, 32767]`.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
#[inline]
fn yatay32<const SIM: bool>(t: &[__m512i; 7], c: &Sabit) -> __m512i {
    let z = _mm512_setzero_si512();
    let (lo, hi) = if SIM {
        // `Σ f_k t_k` = `f0 (t0 + t6) + f1 (t1 + t5) + f2 (t2 + t4) + f3 t3`.
        let s06 = _mm512_add_epi16(t[0], t[6]);
        let s15 = _mm512_add_epi16(t[1], t[5]);
        let s24 = _mm512_add_epi16(t[2], t[4]);
        (
            _mm512_dpwssds_epi32(
                _mm512_dpwssds_epi32(c.hbase, _mm512_unpacklo_epi16(s06, s15), c.f01),
                _mm512_unpacklo_epi16(s24, t[3]),
                c.f23,
            ),
            _mm512_dpwssds_epi32(
                _mm512_dpwssds_epi32(c.hbase, _mm512_unpackhi_epi16(s06, s15), c.f01),
                _mm512_unpackhi_epi16(s24, t[3]),
                c.f23,
            ),
        )
    } else {
        let a_lo = _mm512_dpwssds_epi32(
            _mm512_dpwssds_epi32(c.hbase, _mm512_unpacklo_epi16(t[2], t[3]), c.f23),
            _mm512_unpacklo_epi16(t[4], t[5]),
            c.f45,
        );
        let b_lo = _mm512_dpwssds_epi32(
            _mm512_madd_epi16(_mm512_unpacklo_epi16(t[0], t[1]), c.f01),
            _mm512_unpacklo_epi16(t[6], z),
            c.f6z,
        );
        let a_hi = _mm512_dpwssds_epi32(
            _mm512_dpwssds_epi32(c.hbase, _mm512_unpackhi_epi16(t[2], t[3]), c.f23),
            _mm512_unpackhi_epi16(t[4], t[5]),
            c.f45,
        );
        let b_hi = _mm512_dpwssds_epi32(
            _mm512_madd_epi16(_mm512_unpackhi_epi16(t[0], t[1]), c.f01),
            _mm512_unpackhi_epi16(t[6], z),
            c.f6z,
        );
        (_mm512_add_epi32(a_lo, b_lo), _mm512_add_epi32(a_hi, b_hi))
    };
    // `packssdw` doygunluğu `[−16384, 16383]` kırpmasını verecek şekilde son kaydırma
    // paketlemeden sonra yapılır.
    let (lo, hi) = if c.bd12 {
        (_mm512_srai_epi32::<4>(lo), _mm512_srai_epi32::<4>(hi))
    } else {
        (_mm512_srai_epi32::<2>(lo), _mm512_srai_epi32::<2>(hi))
    };
    _mm512_srai_epi16::<1>(_mm512_packs_epi32(lo, hi))
}

/// Yedi `i16` satırından 32 çıktı pikseli (`[0, bitdepth_max]`, 64 bayt).
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
#[inline]
fn dikey32<const SIM: bool>(r: [__m512i; 7], c: &Sabit) -> __m512i {
    let z = _mm512_setzero_si512();
    let (lo, hi) = if SIM {
        // Ara satırlar `[−16384, 16383]`: simetrik çift toplamları `i16`'ya sığar.
        let s06 = _mm512_add_epi16(r[0], r[6]);
        let s15 = _mm512_add_epi16(r[1], r[5]);
        let s24 = _mm512_add_epi16(r[2], r[4]);
        (
            _mm512_dpwssds_epi32(
                _mm512_dpwssds_epi32(c.vbase, _mm512_unpacklo_epi16(s06, s15), c.g01),
                _mm512_unpacklo_epi16(s24, r[3]),
                c.g23,
            ),
            _mm512_dpwssds_epi32(
                _mm512_dpwssds_epi32(c.vbase, _mm512_unpackhi_epi16(s06, s15), c.g01),
                _mm512_unpackhi_epi16(s24, r[3]),
                c.g23,
            ),
        )
    } else {
        let a_lo = _mm512_dpwssds_epi32(
            _mm512_dpwssds_epi32(c.vbase, _mm512_unpacklo_epi16(r[2], r[3]), c.g23),
            _mm512_unpacklo_epi16(r[4], r[5]),
            c.g45,
        );
        let b_lo = _mm512_dpwssds_epi32(
            _mm512_madd_epi16(_mm512_unpacklo_epi16(r[0], r[1]), c.g01),
            _mm512_unpacklo_epi16(r[6], z),
            c.g6z,
        );
        let a_hi = _mm512_dpwssds_epi32(
            _mm512_dpwssds_epi32(c.vbase, _mm512_unpackhi_epi16(r[2], r[3]), c.g23),
            _mm512_unpackhi_epi16(r[4], r[5]),
            c.g45,
        );
        let b_hi = _mm512_dpwssds_epi32(
            _mm512_madd_epi16(_mm512_unpackhi_epi16(r[0], r[1]), c.g01),
            _mm512_unpackhi_epi16(r[6], z),
            c.g6z,
        );
        (_mm512_add_epi32(a_lo, b_lo), _mm512_add_epi32(a_hi, b_hi))
    };
    let (lo, hi) = if c.bd12 {
        (_mm512_srai_epi32::<9>(lo), _mm512_srai_epi32::<9>(hi))
    } else {
        (_mm512_srai_epi32::<11>(lo), _mm512_srai_epi32::<11>(hi))
    };
    _mm512_min_epi16(_mm512_max_epi16(_mm512_packs_epi32(lo, hi), z), c.maxpx)
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
#[inline]
fn yaz(out: &mut [u8], kk: usize, w: usize, v: __m512i) {
    let x = 32 * kk;
    if x + 32 <= w {
        mem::store_u8x64(mem::chunk_mut::<u8, 64>(out, 2 * x), v);
    } else {
        mem::store_u8x64_kn(&mut out[2 * x..], v, 2 * (w - x));
    }
}

/// Yedi yuvalı yatay satır halkası.
pub(crate) struct Halka<const SIM: bool> {
    hor: [HSatir; 7],
    ptrs: Yuvalar,
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
#[inline]
fn yatay_satir<const SIM: bool>(
    hor: &mut [HSatir; 7],
    yuva: usize,
    row: &Row16<'_>,
    w: usize,
    k: &Sabit,
) {
    let o = &mut hor[yuva];
    for kk in 0..nch(w) {
        let r = yatay32::<SIM>(&taps16_7::<3>(row, kk), k);
        mem::store_i16x32(&mut o.0[kk], r);
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
#[inline]
fn dikey_satir<const SIM: bool>(
    out: &mut [u8],
    hor: &[HSatir; 7],
    p: [usize; 6],
    w: usize,
    k: &Sabit,
) {
    let r = p.map(|i| &hor[i]);
    for kk in 0..nch(w) {
        let v = [
            mem::load_i16x32(&r[0].0[kk]),
            mem::load_i16x32(&r[1].0[kk]),
            mem::load_i16x32(&r[2].0[kk]),
            mem::load_i16x32(&r[3].0[kk]),
            mem::load_i16x32(&r[4].0[kk]),
            mem::load_i16x32(&r[5].0[kk]),
            mem::load_i16x32(&r[5].0[kk]),
        ];
        yaz(out, kk, w, dikey32::<SIM>(v, k));
    }
}

/// Yatay + dikey tek geçiş (makro: satır içi genişler): yeni yatay satır `o`ya yazılır ve
/// yedinci (en yeni) satır olarak kullanılır; `r` = altı canlı satır (paylaşılan).
macro_rules! hv_satir {
    ($out:expr, $o:expr, $r:expr, $row:expr, $w:expr, $c:expr) => {{
        let (out, o, r, row, w, c): (
            &mut [u8],
            &mut HSatir,
            [&HSatir; 6],
            &Row16<'_>,
            usize,
            &Sabit,
        ) = ($out, $o, $r, $row, $w, $c);
        for kk in 0..nch(w) {
            let h = yatay32::<SIM>(&taps16_7::<3>(row, kk), c);
            let v = [
                mem::load_i16x32(&r[0].0[kk]),
                mem::load_i16x32(&r[1].0[kk]),
                mem::load_i16x32(&r[2].0[kk]),
                mem::load_i16x32(&r[3].0[kk]),
                mem::load_i16x32(&r[4].0[kk]),
                mem::load_i16x32(&r[5].0[kk]),
                h,
            ];
            mem::store_i16x32(&mut o.0[kk], h);
            yaz(out, kk, w, dikey32::<SIM>(v, c));
        }
    }};
}

impl<const SIM: bool> Halka<SIM> {
    #[inline(always)]
    fn yeni() -> Self {
        Self {
            hor: [HSatir([[0; 32]; 13]); 7],
            ptrs: Yuvalar(0),
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
    #[inline]
    fn h(&mut self, c: &LrCtx<'_>, dst: &[u8], row: RowRef, r: usize, k: &Sabit) {
        let rw = row16_at::<3>(c, dst, row, 0);
        yatay_satir::<SIM>(&mut self.hor, r, &rw, c.w, k);
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
    #[inline]
    fn v(&mut self, dst: &mut [u8], c: &LrCtx<'_>, p_row: usize, k: &Sabit) {
        let p = [
            self.ptrs.al(0),
            self.ptrs.al(1),
            self.ptrs.al(2),
            self.ptrs.al(3),
            self.ptrs.al(4),
            self.ptrs.al(5),
        ];
        let off = p_row * c.stride;
        dikey_satir::<SIM>(&mut dst[off..off + 2 * c.w], &self.hor, p, c.w, k);
        self.ptrs.v_kaydir();
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
    #[inline]
    fn hv(&mut self, dst: &mut [u8], c: &LrCtx<'_>, p_row: usize, row: RowRef, k: &Sabit) {
        self.hv_n(dst, c, p_row, row, 1, k);
    }

    /// `n` ardışık satır için `hv`; altı canlı satır ayrık yuvalardaysa halka işaretçileri
    /// bir kez kurulur ve satır başına yerel değişkenlerle döndürülür (8 bpc kardeşi gibi).
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
    #[inline]
    fn hv_n(
        &mut self,
        dst: &mut [u8],
        c: &LrCtx<'_>,
        p_row: usize,
        row: RowRef,
        n: usize,
        k: &Sabit,
    ) {
        let mut i = 0usize;
        while i < n {
            let canli = self.ptrs.canli_maske();
            if canli.count_ones() == 6 {
                let kalan = n - i;
                let r = match row {
                    RowRef::Main(r0) => RowRef::Main(r0 + i),
                    l => l,
                };
                self.hv_kararli(dst, c, p_row + i, r, kalan, k);
                return;
            }
            self.hv_genel(dst, c, p_row + i, row, i, k);
            i += 1;
        }
    }

    /// Altı canlı satır ayrık: `n` satır halka döndürmesiyle.
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
    #[inline]
    fn hv_kararli(
        &mut self,
        dst: &mut [u8],
        c: &LrCtx<'_>,
        p_row: usize,
        row: RowRef,
        n: usize,
        k: &Sabit,
    ) {
        let canli = self.ptrs.canli_maske();
        let bos = (!canli).trailing_zeros() as usize;
        let sira = [
            self.ptrs.al(0),
            self.ptrs.al(1),
            self.ptrs.al(2),
            self.ptrs.al(3),
            self.ptrs.al(4),
            self.ptrs.al(5),
            bos,
        ];
        let mut tut: [Option<&mut HSatir>; 7] = self.hor.each_mut().map(Some);
        let [mut r0, mut r1, mut r2, mut r3, mut r4, mut r5, mut o] =
            core::array::from_fn::<&mut HSatir, 7, _>(|j| match tut[sira[j]].take() {
                Some(x) => x,
                None => unreachable!(),
            });
        let w = c.w;
        for i in 0..n {
            let off = (p_row + i) * c.stride;
            let r = [&*r0, &*r1, &*r2, &*r3, &*r4, &*r5];
            match row {
                RowRef::Main(r0s) => {
                    // Çıktı satırı kaynak satırdan önce biter: dilimi böl.
                    let kes = (r0s + i) * c.stride;
                    let (bas, kuyruk) = dst.split_at_mut(kes);
                    let rw = row16_at::<3>(c, kuyruk, RowRef::Main(r0s + i), kes);
                    hv_satir!(&mut bas[off..off + 2 * w], &mut *o, r, &rw, w, k);
                }
                RowRef::Lpf(_) => {
                    let rw = row16_at::<3>(c, &[], row, 0);
                    hv_satir!(&mut dst[off..off + 2 * w], &mut *o, r, &rw, w, k);
                }
            }
            let t = r0;
            r0 = r1;
            r1 = r2;
            r2 = r3;
            r3 = r4;
            r4 = r5;
            r5 = o;
            o = t;
        }
        let mut son = sira;
        son.rotate_left(n % 7);
        for j in 0..6 {
            self.ptrs.koy(j, son[j]);
        }
        self.ptrs.koy(6, son[6]);
    }

    /// Genel yol: tek satır (kopya satırlar olabilir).
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
    #[inline]
    fn hv_genel(
        &mut self,
        dst: &mut [u8],
        c: &LrCtx<'_>,
        p_row: usize,
        row: RowRef,
        i: usize,
        k: &Sabit,
    ) {
        let canli = self.ptrs.canli_maske();
        let yuva = (!canli).trailing_zeros() as usize;
        let off = p_row * c.stride;
        let w = c.w;
        let p = [
            self.ptrs.al(0),
            self.ptrs.al(1),
            self.ptrs.al(2),
            self.ptrs.al(3),
            self.ptrs.al(4),
            self.ptrs.al(5),
        ];
        let mut halka: [Option<&mut HSatir>; 7] = self.hor.each_mut().map(Some);
        let Some(o) = halka[yuva].take() else {
            unreachable!()
        };
        let ok = |j: usize| -> &HSatir {
            match halka[j].as_deref() {
                Some(s) => s,
                None => &HSatir([[0; 32]; 13]),
            }
        };
        let r = p.map(ok);
        match row {
            RowRef::Main(r0s) => {
                let kes = (r0s + i) * c.stride;
                let (bas, kuyruk) = dst.split_at_mut(kes);
                let rw = row16_at::<3>(c, kuyruk, RowRef::Main(r0s + i), kes);
                hv_satir!(&mut bas[off..off + 2 * w], o, r, &rw, w, k);
            }
            RowRef::Lpf(_) => {
                let rw = row16_at::<3>(c, &[], row, 0);
                hv_satir!(&mut dst[off..off + 2 * w], o, r, &rw, w, k);
            }
        }
        self.ptrs.hv_kaydir(yuva);
    }
}

/// Hızlı 10/12 bpc Wiener girişi (8 bpc ile aynı akış).
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
fn wiener16_giris<const SIM: bool>(dst: &mut [u8], c: &LrCtx<'_>, h: usize, kw: &Wiener16K) {
    let sb = sabit(kw);
    let k = &sb;
    let mut st = Halka::<SIM>::yeni();
    let mut h = h;
    let mut src_row = 0usize;
    let mut p_row = 0usize;

    let tail: usize = 'akis: {
        if c.edges.contains(LrEdgeFlags::HAVE_TOP) {
            st.ptrs = Yuvalar::dizi(&[0, 0, 1, 2, 2, 2]);
            st.h(c, dst, RowRef::Lpf(0), 0, k);
            st.h(c, dst, RowRef::Lpf(1), 1, k);
            st.h(c, dst, RowRef::Main(src_row), 2, k);
            src_row += 1;
            h -= 1;
            if h == 0 {
                break 'akis 1;
            }
            st.ptrs.koy(4, 3);
            st.ptrs.koy(5, 3);
            st.h(c, dst, RowRef::Main(src_row), 3, k);
            src_row += 1;
            h -= 1;
            if h == 0 {
                break 'akis 2;
            }
            st.ptrs.koy(5, 4);
            st.h(c, dst, RowRef::Main(src_row), 4, k);
            src_row += 1;
            h -= 1;
            if h == 0 {
                break 'akis 3;
            }
        } else {
            st.ptrs = Yuvalar::dizi(&[0; 6]);
            st.h(c, dst, RowRef::Main(src_row), 0, k);
            src_row += 1;
            h -= 1;
            if h == 0 {
                break 'akis 1;
            }
            st.ptrs.koy(4, 1);
            st.ptrs.koy(5, 1);
            st.h(c, dst, RowRef::Main(src_row), 1, k);
            src_row += 1;
            h -= 1;
            if h == 0 {
                break 'akis 2;
            }
            st.ptrs.koy(5, 2);
            st.h(c, dst, RowRef::Main(src_row), 2, k);
            src_row += 1;
            h -= 1;
            if h == 0 {
                break 'akis 3;
            }
            st.ptrs.koy(6, 3);
            st.hv(dst, c, p_row, RowRef::Main(src_row), k);
            src_row += 1;
            p_row += 1;
            h -= 1;
            if h == 0 {
                break 'akis 3;
            }
            st.ptrs.koy(6, 4);
            st.hv(dst, c, p_row, RowRef::Main(src_row), k);
            src_row += 1;
            p_row += 1;
            h -= 1;
            if h == 0 {
                break 'akis 3;
            }
        }

        st.ptrs.koy(6, st.ptrs.al(5) + 1);
        st.hv_n(dst, c, p_row, RowRef::Main(src_row), h, k);
        p_row += h;

        if !c.edges.contains(LrEdgeFlags::HAVE_BOTTOM) {
            break 'akis 3;
        }
        st.hv(dst, c, p_row, RowRef::Lpf(6), k);
        p_row += 1;
        st.hv(dst, c, p_row, RowRef::Lpf(7), k);
        p_row += 1;
        1
    };

    for _ in 0..tail {
        st.v(dst, c, p_row, k);
        p_row += 1;
    }
}

/// Şerit kipinin en çok satırı; daha yüksek çağrılar eski satır halkası yoluna düşer.
const SERIT_H_MAX: usize = 64;

/// Bir 32 sütunluk şeridin çıktısı: satır başına 64 bayt (şerit tamamlanana kadar `dst`ye
/// yazılmaz: sonraki şerit sol üç komşusunu özgün hâliyle okur).
#[repr(align(64))]
struct Cikti([[i16; 32]; SERIT_H_MAX]);

/// Üst (`Lpf(0)`, `Lpf(1)`) ve alt (`Lpf(6)`, `Lpf(7)`) destek satırları.
type LpfCifti<'a> = Option<[Row16<'a>; 2]>;

/// Tek 32 sütunluk şerit `k`: kaynak satırlar yukarıdan aşağıya yatay süzülüp yedi
/// yazmaçlık pencerede dikey süzgece girer (halka belleği yok). Çıktı `buf`a yazılır.
///
/// `ARA`: şerit tamamen satır içi, sol/sağ kenar yok (yedi hizasız yükleme doğrudan `dst`den);
/// aksi hâlde kenarlar [`taps16_7`] ile kurulur.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
#[allow(unused_assignments)]
#[inline(never)]
fn serit16<const SIM: bool, const ARA: bool>(
    dst: &[u8],
    c: &LrCtx<'_>,
    h: usize,
    k: usize,
    sab: &Sabit,
    ust: &LpfCifti<'_>,
    alt: &LpfCifti<'_>,
    buf: &mut Cikti,
) {
    // Ana satır `r` için yatay süzgeç (32 çıktı sütunu).
    macro_rules! besle {
        ($r:expr) => {{
            let r: usize = $r;
            if ARA {
                let off = r * c.stride + 2 * (32 * k - 3);
                let win = mem::chunk::<u8, 76>(dst, off);
                let ld =
                    |j: usize| -> __m512i { mem::load_u8x64(mem::chunk::<u8, 64>(win, 2 * j)) };
                yatay32::<SIM>(&[ld(0), ld(1), ld(2), ld(3), ld(4), ld(5), ld(6)], sab)
            } else {
                let rw = row16_at::<3>(c, dst, RowRef::Main(r), 0);
                yatay32::<SIM>(&taps16_7::<3>(&rw, k), sab)
            }
        }};
    }
    macro_rules! besle_lpf {
        ($row:expr) => {
            yatay32::<SIM>(&taps16_7::<3>($row, k), sab)
        };
    }
    macro_rules! cikis {
        ($y:expr, $o:expr) => {{
            mem::store_i16x32(&mut buf.0[$y], $o);
        }};
    }

    let bottom_etkin = alt.is_some() && h >= if ust.is_some() { 4 } else { 6 };
    // Başlangıç penceresi: `E(-3 ..= 2)`.
    let (mut w0, mut w1, mut w2, mut w3, mut w4, mut w5);
    {
        let m0 = besle!(0);
        let e1 = if h > 1 { besle!(1) } else { m0 };
        let e2 = if h > 2 { besle!(2) } else { e1 };
        match ust {
            Some([l0, l1]) => {
                let a = besle_lpf!(l0);
                let b = besle_lpf!(l1);
                (w0, w1, w2) = (a, a, b);
            }
            None => (w0, w1, w2) = (m0, m0, m0),
        }
        (w3, w4, w5) = (m0, e1, e2);
    }
    let mut w6 = _mm512_setzero_si512();

    macro_rules! adim {
        ($y:ident, $a0:ident, $a1:ident, $a2:ident, $a3:ident, $a4:ident, $a5:ident, $a6:ident) => {{
            $a6 = besle!($y + 3);
            let o = dikey32::<SIM>([$a0, $a1, $a2, $a3, $a4, $a5, $a6], sab);
            cikis!($y, o);
            $y += 1;
        }};
    }
    macro_rules! alt_adim {
        ($y:ident, $yeni:expr, $a0:ident, $a1:ident, $a2:ident, $a3:ident, $a4:ident, $a5:ident, $a6:ident) => {{
            $a6 = $yeni;
            let o = dikey32::<SIM>([$a0, $a1, $a2, $a3, $a4, $a5, $a6], sab);
            cikis!($y, o);
            $y += 1;
        }};
    }
    // Alt satırlar `E(h)`, `E(h+1)`, `E(h+2)`: etkinse `Lpf(6)`, `Lpf(7)`, `Lpf(7)`; değilse
    // son satırın yinelenmesi. Yazmaç adları aşama başına sabittir.
    macro_rules! alt_satirlar {
        ($y:ident, $n:expr, $a0:ident, $a1:ident, $a2:ident, $a3:ident, $a4:ident, $a5:ident, $a6:ident) => {{
            let n: usize = $n;
            let (e0, e1) = match alt {
                Some([l6, l7]) if bottom_etkin => (Some(besle_lpf!(l6)), Some(besle_lpf!(l7))),
                _ => (None, None),
            };
            if n >= 1 {
                alt_adim!($y, e0.unwrap_or($a5), $a0, $a1, $a2, $a3, $a4, $a5, $a6);
            }
            if n >= 2 {
                alt_adim!($y, e1.unwrap_or($a6), $a1, $a2, $a3, $a4, $a5, $a6, $a0);
            }
            if n >= 3 {
                alt_adim!($y, e1.unwrap_or($a0), $a2, $a3, $a4, $a5, $a6, $a0, $a1);
            }
        }};
    }

    let sicak = h.saturating_sub(3);
    let nalt = h - sicak;
    let mut y = 0usize;
    macro_rules! cik {
        ($($a:ident),*) => {{ alt_satirlar!(y, nalt, $($a),*); return; }};
    }
    loop {
        if y >= sicak {
            cik!(w0, w1, w2, w3, w4, w5, w6);
        }
        adim!(y, w0, w1, w2, w3, w4, w5, w6);
        if y >= sicak {
            cik!(w1, w2, w3, w4, w5, w6, w0);
        }
        adim!(y, w1, w2, w3, w4, w5, w6, w0);
        if y >= sicak {
            cik!(w2, w3, w4, w5, w6, w0, w1);
        }
        adim!(y, w2, w3, w4, w5, w6, w0, w1);
        if y >= sicak {
            cik!(w3, w4, w5, w6, w0, w1, w2);
        }
        adim!(y, w3, w4, w5, w6, w0, w1, w2);
        if y >= sicak {
            cik!(w4, w5, w6, w0, w1, w2, w3);
        }
        adim!(y, w4, w5, w6, w0, w1, w2, w3);
        if y >= sicak {
            cik!(w5, w6, w0, w1, w2, w3, w4);
        }
        adim!(y, w5, w6, w0, w1, w2, w3, w4);
        if y >= sicak {
            cik!(w6, w0, w1, w2, w3, w4, w5);
        }
        adim!(y, w6, w0, w1, w2, w3, w4, w5);
    }
}

/// `buf`taki `h` satırlık şerit çıktısını `dst`nin `x` sütunundan (`n` piksel) başlayarak yazar.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
#[inline]
fn bosalt(dst: &mut [u8], stride: usize, h: usize, x: usize, n: usize, buf: &Cikti) {
    for y in 0..h {
        let v = mem::load_i16x32(&buf.0[y]);
        let o = y * stride + 2 * x;
        if n >= 32 {
            mem::store_u8x64(mem::chunk_mut::<u8, 64>(dst, o), v);
        } else {
            mem::store_u8x64_kn(&mut dst[o..], v, 2 * n);
        }
    }
}

/// Şerit düzeni (`h ≤ SERIT_H_MAX`): şeritler soldan sağa; şerit `k` tamamlanınca bir önceki
/// şeridin çıktısı yazılır (sol komşu üç piksel `k` tarafından özgün hâliyle okunmuş olur).
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
fn wiener16_serit_giris<const SIM: bool>(dst: &mut [u8], c: &LrCtx<'_>, h: usize, kw: &Wiener16K) {
    let sb = sabit(kw);
    let have_top = c.edges.contains(LrEdgeFlags::HAVE_TOP);
    let have_bottom = c.edges.contains(LrEdgeFlags::HAVE_BOTTOM);
    let ust: LpfCifti<'_> = have_top.then(|| {
        [
            row16_at::<3>(c, &[], RowRef::Lpf(0), 0),
            row16_at::<3>(c, &[], RowRef::Lpf(1), 0),
        ]
    });
    let alt: LpfCifti<'_> = have_bottom.then(|| {
        [
            row16_at::<3>(c, &[], RowRef::Lpf(6), 0),
            row16_at::<3>(c, &[], RowRef::Lpf(7), 0),
        ]
    });
    let rowlen = c.w
        + if c.edges.contains(LrEdgeFlags::HAVE_RIGHT) {
            3
        } else {
            0
        };
    let mut tampon = [Cikti([[0; 32]; SERIT_H_MAX]), Cikti([[0; 32]; SERIT_H_MAX])];
    let nsrt = c.w.div_ceil(32);
    for k in 0..nsrt {
        let ara = k > 0 && 32 * k - 3 + 38 <= rowlen;
        let buf = &mut tampon[k & 1];
        if ara {
            serit16::<SIM, true>(dst, c, h, k, &sb, &ust, &alt, buf);
        } else {
            serit16::<SIM, false>(dst, c, h, k, &sb, &ust, &alt, buf);
        }
        if k > 0 {
            bosalt(dst, c.stride, h, 32 * (k - 1), 32, &tampon[(k - 1) & 1]);
        }
    }
    let k = nsrt - 1;
    bosalt(dst, c.stride, h, 32 * k, c.w - 32 * k, &tampon[k & 1]);
}

/// Hızlı 10/12 bpc Wiener girişi: simetrik süzgeçler çift toplama yolunu kullanır.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
pub(crate) fn wiener16_hizli_giris(dst: &mut [u8], c: &LrCtx<'_>, h: usize, kw: &Wiener16K) {
    match (kw.simh && kw.simv, h <= SERIT_H_MAX) {
        (true, true) => wiener16_serit_giris::<true>(dst, c, h, kw),
        (false, true) => wiener16_serit_giris::<false>(dst, c, h, kw),
        (true, false) => wiener16_giris::<true>(dst, c, h, kw),
        (false, false) => wiener16_giris::<false>(dst, c, h, kw),
    }
}
