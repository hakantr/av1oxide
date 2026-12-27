//! 8 bpc Wiener (7 ve 5 dokunuşlu) AVX512ICL hızlı yolu.
//!
//! **Şerit düzeni:** blok 32 sütunluk şeritlere bölünür; her şerit yukarıdan aşağıya
//! yürür. Yeni kaynak satırın yatay süzgeci (`vpermb` + `vpdpbusd`) yazmaçta üretilir,
//! yedi yazmaçlık pencere (adlar yedi adımda döner; bellek halkası yok) ile dikey
//! süzgece girer (`vpdpwssds`, ağırlıklar 32 ile ölçekli: sonuç dword'ün üst sözcüğü,
//! `vpackuswb` + `vpsrlw` + `vpmovwb`). Çıktı yerinde yazıldığından şeridin son üç
//! kaynak piksel sütunu (sonraki şeridin sol komşuları) yazılmadan önce `carry`ye saklanır.
//! Sol/sağ kenar parçaları maskeli yükleme, `vpermt2b` ve `vpblendmb` ile kurulur.
//!
//! Çarpım-toplam doygunluklu biçimle (`vpdpwssds`) yazılır: genel x86-64 hedefinde LLVM
//! doygunluksuz `vpdpwssd` zincirini `vpmaddwd` + `vpaddd` çiftine böler. Doygunluğa
//! hiç ulaşılmaz: `WienerK::yeni`nin kabul ettiği her ağırlıkta `|toplam| < 2³⁰`.
//!
//! Yatay dokunuşlar `i8`'e sığmazsa, dikey süzgeç simetrik değilse ya da `h` şerit
//! sınırını aşarsa çağıran eski genel yola düşer ([`WienerK::yeni`] `None`).

#![forbid(unsafe_code)]
#![allow(clippy::too_many_arguments, clippy::needless_range_loop)]

use core::arch::x86_64::{
    __m256i, __m512i, _mm512_add_epi16, _mm512_cvtepi16_epi8, _mm512_dpbusd_epi32,
    _mm512_dpwssds_epi32, _mm512_mask_blend_epi8, _mm512_packs_epi32, _mm512_packus_epi16,
    _mm512_permutex2var_epi8, _mm512_permutexvar_epi8, _mm512_set1_epi8, _mm512_set1_epi32,
    _mm512_setzero_si512, _mm512_srai_epi16, _mm512_srli_epi16, _mm512_unpackhi_epi16,
    _mm512_unpacklo_epi16,
};

use crate::dsp::lr::LrEdgeFlags;
use crate::dsp::x86::lr_avx512_sgr::{KAYDIR3, Row8, pencere64, row8_at};
use crate::dsp::x86::lr_sse2::{LrCtx, RowRef};
use crate::dsp::x86::mem;

/// Çağrı başına sabitler (skaler kısım).
#[derive(Clone, Copy)]
pub(crate) struct WienerK {
    /// `vpdpbusd` dokunuş dword'leri: `[t0, t1, t2, 127]` ve `[t4, t5, t6, t3 + 1]`.
    ka: i32,
    kb: i32,
    /// Dikey çiftler: `(f0, f1)` ve `(f2, f3)` sözcük çiftleri.
    k01: i32,
    k23: i32,
}

impl WienerK {
    /// Yatay dokunuşlar `i8`'e sığıyor ve dikey süzgeç simetrikse hızlı yolun sabitleri.
    #[inline]
    pub(crate) fn yeni(filter: &[[i16; 8]; 2]) -> Option<Self> {
        let (fh, fv) = (&filter[0], &filter[1]);
        let i8e = |v: i16| i8::try_from(v).ok();
        let (t0, t1, t2, t4, t5, t6, t3) = (
            i8e(fh[0])?,
            i8e(fh[1])?,
            i8e(fh[2])?,
            i8e(fh[4])?,
            i8e(fh[5])?,
            i8e(fh[6])?,
            i8e(fh[3].wrapping_add(1))?,
        );
        if !(fv[0] == fv[6] && fv[1] == fv[5] && fv[2] == fv[4]) {
            return None;
        }
        // Dikey ağırlıklar 32 ile ölçeklenir (dav1d `psllw 5`): sonuç bayt, her 32 bitlik
        // toplamın üst sözcüğündedir (`X >> 16 = toplam >> 11`).
        let v = |i: usize| i16::try_from(i32::from(fv[i]) * 32).ok();
        let (v0, v1, v2, v3) = (v(0)?, v(1)?, v(2)?, v(3)?);
        Some(Self {
            ka: i32::from_le_bytes([t0 as u8, t1 as u8, t2 as u8, 127]),
            kb: i32::from_le_bytes([t4 as u8, t5 as u8, t6 as u8, t3 as u8]),
            k01: (i32::from(v0) & 0xffff) | (i32::from(v1) << 16),
            k23: (i32::from(v2) & 0xffff) | (i32::from(v3) << 16),
        })
    }
}

/// Yatay `vpermb` dizinleri: grup `g`, 128 bitlik şerit `L`, dword `j` → piksel
/// `q = 8L + 4g + j`; `A`: `[q, q+1, q+2, q+3]`, `B`: `[q+4, q+5, q+6, q+3]`.
static YATAY_IDX: [[u8; 64]; 4] = {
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

/// Satır başına yazmaçta tutulan sabitler.
struct Sabit {
    ka: __m512i,
    kb: __m512i,
    bias: __m512i,
    idx: [__m512i; 4],
    k01: __m512i,
    k23: __m512i,
    vbias: __m512i,
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
#[inline]
fn sabit(k: &WienerK) -> Sabit {
    Sabit {
        ka: _mm512_set1_epi32(k.ka),
        kb: _mm512_set1_epi32(k.kb),
        bias: _mm512_set1_epi32(-16380),
        idx: core::array::from_fn(|i| mem::load_u8x64(&YATAY_IDX[i])),
        k01: _mm512_set1_epi32(k.k01),
        k23: _mm512_set1_epi32(k.k23),
        vbias: _mm512_set1_epi32(8421376),
    }
}

/// 32 çıktı pikseli için yatay süzgeç: `v` = pencere (`piksel 32·k − 3 ..`);
/// sonuç `[−4096, 4095]` kırpılmış 32 `i16` (`h − 4096`, doğal sıra).
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
#[inline]
fn yatay32(v: __m512i, c: &Sabit) -> __m512i {
    let a0 = _mm512_permutexvar_epi8(c.idx[0], v);
    let b0 = _mm512_permutexvar_epi8(c.idx[1], v);
    let a1 = _mm512_permutexvar_epi8(c.idx[2], v);
    let b1 = _mm512_permutexvar_epi8(c.idx[3], v);
    let g0 = _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(c.bias, a0, c.ka), b0, c.kb);
    let g1 = _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(c.bias, a1, c.ka), b1, c.kb);
    // `packssdw` ±32768 doygunluğu, `[0, 8191]` kırpmasının `−4096` kaydırılmış hâlidir
    // (bias −32768 daha düşük): ara satırlar `h − 4096` olarak saklanır; dikey bias bunu
    // dengeler (süzgeç ağırlıkları toplamı 128).
    _mm512_srai_epi16::<3>(_mm512_packs_epi32(g0, g1))
}

/// Yedi `i16` satırından 32 çıktı baytı (`[0, 255]`, doğal sıra) — simetrik çiftler
/// önce toplanır (ara değerler `[0, 8191]`, toplam `i16`'ya sığar).
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
#[inline]
fn dikey32(r: [__m512i; 7], c: &Sabit) -> core::arch::x86_64::__m256i {
    let s06 = _mm512_add_epi16(r[0], r[6]);
    let s15 = _mm512_add_epi16(r[1], r[5]);
    let s24 = _mm512_add_epi16(r[2], r[4]);
    let lo = _mm512_dpwssds_epi32(
        _mm512_dpwssds_epi32(c.vbias, _mm512_unpacklo_epi16(s24, r[3]), c.k23),
        _mm512_unpacklo_epi16(s06, s15),
        c.k01,
    );
    let hi = _mm512_dpwssds_epi32(
        _mm512_dpwssds_epi32(c.vbias, _mm512_unpackhi_epi16(s24, r[3]), c.k23),
        _mm512_unpackhi_epi16(s06, s15),
        c.k01,
    );
    // Sonuç her dword'ün üst sözcüğündedir; `packuswb` iki sözcüğü de doyurur (alt sözcük
    // çöp), tek baytlar (`>> 8`) sonuçtur.
    let w = _mm512_srli_epi16::<8>(_mm512_packus_epi16(lo, hi));
    _mm512_cvtepi16_epi8(w)
}

/// Halka yuva dizinleri: 7 girdi × 3 bit tek `u32`da (bellek yok: yazma→yükleme
/// iletim hatası ve sınır denetimi yok).
#[derive(Clone, Copy)]
pub(crate) struct Yuvalar(pub(crate) u32);

impl Yuvalar {
    #[inline(always)]
    pub(crate) fn al(self, i: usize) -> usize {
        ((self.0 >> (3 * i)) & 7) as usize
    }

    #[inline(always)]
    pub(crate) fn koy(&mut self, i: usize, v: usize) {
        self.0 = (self.0 & !(7 << (3 * i))) | ((v as u32 & 7) << (3 * i));
    }

    /// `copy_within(1..6, 0)`: girdi 5 ve 6 yerinde kalır.
    #[inline(always)]
    pub(crate) fn v_kaydir(&mut self) {
        self.0 = ((self.0 >> 3) & 0x7fff) | (self.0 & (0x3f << 15));
    }

    /// `ptrs[6] = yuva; copy_within(1..7, 0); ptrs[6] = ptrs[0]`.
    #[inline(always)]
    pub(crate) fn hv_kaydir(&mut self, yuva: usize) {
        self.koy(6, yuva);
        let yeni = (self.0 >> 3) & 0x3ffff;
        self.0 = yeni | ((yeni & 7) << 18);
    }

    /// `copy_within(1..6, 0); ptrs[5] = yuva`.
    #[inline(always)]
    pub(crate) fn ekle(&mut self, yuva: usize) {
        self.0 = ((self.0 >> 3) & 0x7fff) | ((yuva as u32 & 7) << 15);
    }

    /// İlk altı girdinin göstermediği en küçük yuva (7 yuvada her zaman vardır).
    #[inline(always)]
    pub(crate) fn bos(self) -> usize {
        (!self.canli_maske()).trailing_zeros() as usize
    }

    #[inline(always)]
    pub(crate) fn dizi(a: &[usize; 6]) -> Self {
        let mut y = Yuvalar(0);
        for (i, &v) in a.iter().enumerate() {
            y.koy(i, v);
        }
        y
    }

    #[inline(always)]
    pub(crate) fn canli_maske(self) -> u8 {
        let mut m = 0u8;
        for i in 0..6 {
            m |= 1 << self.al(i);
        }
        m
    }
}

/// Bir yatay satır: 13 yığın × 32 `i16` (`w ≤ 384`).
#[repr(align(64))]
#[derive(Clone, Copy)]
pub(crate) struct HSatir(pub(crate) [[i16; 32]; 13]);

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
#[inline]
pub(crate) fn nch(w: usize) -> usize {
    w.div_ceil(32).min(13)
}

/// Şerit kipinin en çok satırı (`carry` dizisi boyu); daha yüksek çağrılar genel yola düşer.
pub(crate) const SERIT_H_MAX: usize = 64;

/// Üst (`Lpf(0)`, `Lpf(1)`) ve alt (`Lpf(6)`, `Lpf(7)`) destek satırları.
type LpfCifti<'a> = Option<[Row8<'a>; 2]>;

/// Tek 32 sütunluk şerit (`k`): kaynak satırlar yukarıdan aşağıya yatay süzülüp yedi
/// yazmaçlık pencerede dikey süzgece girer (satır başına tek yatay + tek dikey, ara
/// satır belleği yok). Şerit çıktısı ilk üç sütunu sonraki şeridin sol komşusu olan
/// piksellerin üzerine yazar; bu üç piksel yazılmadan önce `carry`ye saklanır.
///
/// `FIRST`: sol komşular `left`/yineleme ile kurulur; `FILL`: satır sonunu aşan
/// pencere son pikselle doldurulur; `LAST`: son şerit (kısmi çıktı, `carry` yok).
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
#[allow(unused_assignments)]
#[inline(never)]
fn serit<const FIRST: bool, const FILL: bool, const LAST: bool>(
    pen: &mut mem::PencereRw<'_>,
    c: &LrCtx<'_>,
    h: usize,
    k: usize,
    sab: &Sabit,
    carry: &mut [u32; SERIT_H_MAX],
    ust: &LpfCifti<'_>,
    alt: &LpfCifti<'_>,
) {
    let w = c.w;
    let have_left = c.edges.contains(LrEdgeFlags::HAVE_LEFT);
    let x = 32 * k;
    let kay3 = mem::load_u8x64(&KAYDIR3);
    // `FIRST` için pencere 0. sütundan, diğerlerinde `x - 3`ten başlar.
    let off = if FIRST { 0 } else { x - 3 };

    // Ana satır `r` için yatay süzgeç (32 çıktı sütunu, `i16`).
    macro_rules! besle {
        ($r:expr) => {{
            let r: usize = $r;
            let (raw, cn) = if FILL {
                let s = pen.satir(r);
                let cn = if LAST {
                    0
                } else {
                    u32::from_le_bytes(*mem::chunk::<u8, 4>(s, x + 29))
                };
                (
                    mem::load_u8x64_fill(s, off, _mm512_set1_epi8(s[w - 1] as i8)),
                    cn,
                )
            } else {
                let a = pen.oku::<64>(r, off);
                let i = x + 29 - off;
                (
                    mem::load_u8x64(a),
                    u32::from_le_bytes([a[i], a[i + 1], a[i + 2], a[i + 3]]),
                )
            };
            let win = if FIRST {
                let ext: u32 = if have_left {
                    u32::from_le_bytes(*mem::chunk::<u8, 4>(c.left, 4 * r)) >> 8
                } else {
                    u32::from(pen.oku::<1>(r, 0)[0]) * 0x0001_0101
                };
                _mm512_permutex2var_epi8(raw, kay3, _mm512_set1_epi32(ext as i32))
            } else {
                _mm512_mask_blend_epi8(7, raw, _mm512_set1_epi32(carry[r & 63] as i32))
            };
            if !LAST {
                carry[r & 63] = cn;
            }
            yatay32(win, sab)
        }};
    }
    // Destek satırı (şerit başına en çok dört kez).
    macro_rules! besle_lpf {
        ($row:expr) => {
            yatay32(pencere64::<3>($row, k), sab)
        };
    }
    macro_rules! cikis {
        ($y:expr, $o:expr) => {{
            let (y, o): (usize, __m256i) = ($y, $o);
            if LAST {
                mem::store_u8x32_kn(pen.yaz_dilim(y, x, w - x), o, w - x);
            } else {
                mem::store_u8x32(pen.yaz::<32>(y, x), o);
            }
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
            let o = dikey32([$a0, $a1, $a2, $a3, $a4, $a5, $a6], sab);
            cikis!($y, o);
            $y += 1;
        }};
    }
    // Alt satır adımı: yeni satır `$yeni` (destek satırı ya da son satırın yinelenmesi).
    macro_rules! alt_adim {
        ($y:ident, $yeni:expr, $a0:ident, $a1:ident, $a2:ident, $a3:ident, $a4:ident, $a5:ident, $a6:ident) => {{
            $a6 = $yeni;
            let o = dikey32([$a0, $a1, $a2, $a3, $a4, $a5, $a6], sab);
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

/// Hızlı Wiener girişi: 32 sütunluk şeritler soldan sağa; `h ≤` [`SERIT_H_MAX`].
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
pub(crate) fn wiener_hizli_giris(dst: &mut [u8], c: &LrCtx<'_>, h: usize, kw: &WienerK) {
    let sb = sabit(kw);
    let have_top = c.edges.contains(LrEdgeFlags::HAVE_TOP);
    let have_bottom = c.edges.contains(LrEdgeFlags::HAVE_BOTTOM);
    let ust: LpfCifti<'_> = have_top.then(|| {
        [
            row8_at::<3>(c, &[], RowRef::Lpf(0), 0),
            row8_at::<3>(c, &[], RowRef::Lpf(1), 0),
        ]
    });
    let alt: LpfCifti<'_> = have_bottom.then(|| {
        [
            row8_at::<3>(c, &[], RowRef::Lpf(6), 0),
            row8_at::<3>(c, &[], RowRef::Lpf(7), 0),
        ]
    });
    let mut carry = [0u32; SERIT_H_MAX];
    let rowlen = c.w
        + if c.edges.contains(LrEdgeFlags::HAVE_RIGHT) {
            3
        } else {
            0
        };
    let Some(mut pen) = mem::PencereRw::yeni(dst, c.stride, h, rowlen) else {
        return;
    };
    let nsrt = c.w.div_ceil(32);
    for k in 0..nsrt {
        let off = if k == 0 { 0 } else { 32 * k - 3 };
        let last = k + 1 == nsrt;
        let fill = last || off + 64 > rowlen;
        let (p, c, sb, cr, u, a) = (&mut pen, c, &sb, &mut carry, &ust, &alt);
        match (k == 0, fill, last) {
            (true, false, _) => serit::<true, false, false>(p, c, h, k, sb, cr, u, a),
            (true, true, false) => serit::<true, true, false>(p, c, h, k, sb, cr, u, a),
            (true, true, true) => serit::<true, true, true>(p, c, h, k, sb, cr, u, a),
            (false, false, _) => serit::<false, false, false>(p, c, h, k, sb, cr, u, a),
            (false, true, false) => serit::<false, true, false>(p, c, h, k, sb, cr, u, a),
            (false, true, true) => serit::<false, true, true>(p, c, h, k, sb, cr, u, a),
        }
    }
}
