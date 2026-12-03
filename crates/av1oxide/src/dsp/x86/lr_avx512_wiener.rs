//! 8 bpc Wiener (7 ve 5 dokunuşlu) AVX512ICL hızlı yolu — dav1d `wiener_filter7`
//! yöntemi (`src/x86/looprestoration_avx512.asm:212-502`).
//!
//! Satır başına tek geçiş: yeni yatay satır (`vpermb` + `vpdpbusd`) yazmaçta
//! üretilir, halkadaki altı satırla birlikte dikey süzgece girer (`hv`); ara
//! satır belleğe yalnız sonraki satırlar için bir kez yazılır. Sabitler
//! (`vpdpbusd` dokunuşları, `vpermb` dizinleri) çağrı başına bir kez kurulur.
//! Yatay dokunuşlar `i8`'e sığmaz ya da dikey süzgeç simetrik değilse çağıran
//! eski genel yola düşer ([`WienerK::yeni`] `None`).
//!
//! Kaynak satır `pad` tamponuna kopyalanmaz: iç parçalar doğrudan satırdan
//! (64 baytlık yükleme), sol/sağ kenar parçaları maskeli yükleme ve `vpermt2b`
//! ile kurulur ([`pencere64`]).

#![forbid(unsafe_code)]
#![allow(clippy::too_many_arguments, clippy::needless_range_loop)]

use core::arch::x86_64::{
    __m512i, _mm512_add_epi16, _mm512_cvtusepi16_epi8, _mm512_dpbusd_epi32, _mm512_dpwssd_epi32,
    _mm512_max_epi16, _mm512_packs_epi32, _mm512_permutexvar_epi8, _mm512_set1_epi32,
    _mm512_setzero_si512, _mm512_srai_epi16, _mm512_srai_epi32, _mm512_unpackhi_epi16,
    _mm512_unpacklo_epi16,
};

use crate::dsp::lr::LrEdgeFlags;
use crate::dsp::x86::lr_avx512_sgr::{Row8, pencere64, row8_at};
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
        Some(Self {
            ka: i32::from_le_bytes([t0 as u8, t1 as u8, t2 as u8, 127]),
            kb: i32::from_le_bytes([t4 as u8, t5 as u8, t6 as u8, t3 as u8]),
            k01: (i32::from(fv[0]) & 0xffff) | (i32::from(fv[1]) << 16),
            k23: (i32::from(fv[2]) & 0xffff) | (i32::from(fv[3]) << 16),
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
        vbias: _mm512_set1_epi32(263168),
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
    let lo = _mm512_dpwssd_epi32(
        _mm512_dpwssd_epi32(c.vbias, _mm512_unpacklo_epi16(s06, s15), c.k01),
        _mm512_unpacklo_epi16(s24, r[3]),
        c.k23,
    );
    let hi = _mm512_dpwssd_epi32(
        _mm512_dpwssd_epi32(c.vbias, _mm512_unpackhi_epi16(s06, s15), c.k01),
        _mm512_unpackhi_epi16(s24, r[3]),
        c.k23,
    );
    let w16 = _mm512_packs_epi32(_mm512_srai_epi32::<11>(lo), _mm512_srai_epi32::<11>(hi));
    _mm512_cvtusepi16_epi8(_mm512_max_epi16(w16, _mm512_setzero_si512()))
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

/// Yedi yuvalı yatay satır halkası.
pub(crate) struct Halka {
    hor: [HSatir; 7],
    /// Canlı altı satırın yuvaları + yeni satır için boş yuva.
    ptrs: Yuvalar,
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
#[inline]
pub(crate) fn nch(w: usize) -> usize {
    w.div_ceil(32).min(13)
}

/// Yalnız yatay satır: sonucu `yuva`ya yazar.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
#[inline]
fn yatay_satir(hor: &mut [HSatir; 7], yuva: usize, row: &Row8<'_>, w: usize, k: &Sabit) {
    let c = k;
    let o = &mut hor[yuva];
    for kk in 0..nch(w) {
        let r = yatay32(pencere64::<3>(row, kk), c);
        mem::store_i16x32(&mut o.0[kk], r);
    }
}

/// Yalnız dikey: altı canlı satır (`p`) ve son satır tekrar (`p[5]`).
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
#[inline]
fn dikey_satir(out: &mut [u8], hor: &[HSatir; 7], p: [usize; 6], w: usize, k: &Sabit) {
    let c = k;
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
        yaz(out, 32 * kk, w, dikey32(v, c));
    }
}

/// Yatay + dikey tek geçiş (makro: çağrı yükü ve yığın taşıması olmasın diye satır içi
/// genişler): yeni yatay satır `o`ya yazılır ve yedinci (en yeni) satır olarak
/// kullanılır; `r` = altı canlı satır (paylaşılan).
macro_rules! hv_satir {
    ($out:expr, $o:expr, $r:expr, $row:expr, $w:expr, $c:expr) => {{
        let (out, o, r, row, w, c): (
            &mut [u8],
            &mut HSatir,
            [&HSatir; 6],
            &Row8<'_>,
            usize,
            &Sabit,
        ) = ($out, $o, $r, $row, $w, $c);
        for kk in 0..nch(w) {
            let h = yatay32(pencere64::<3>(row, kk), c);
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
            yaz(out, 32 * kk, w, dikey32(v, c));
        }
    }};
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
#[inline]
fn yaz(out: &mut [u8], x: usize, w: usize, bytes: core::arch::x86_64::__m256i) {
    if x + 32 <= w {
        mem::store_u8x32(mem::chunk_mut::<u8, 32>(out, x), bytes);
    } else {
        mem::store_u8x32_kn(&mut out[x..], bytes, w - x);
    }
}

impl Halka {
    #[inline(always)]
    fn yeni() -> Self {
        Self {
            hor: [HSatir([[0; 32]; 13]); 7],
            ptrs: Yuvalar(0),
        }
    }

    /// Kaynak satırı yatay süzüp `r` yuvasına yazar.
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
    #[inline]
    fn h(&mut self, c: &LrCtx<'_>, dst: &[u8], row: RowRef, r: usize, k: &Sabit) {
        let rw = row8_at::<3>(c, dst, row, 0);
        yatay_satir(&mut self.hor, r, &rw, c.w, k);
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
        dikey_satir(&mut dst[off..off + c.w], &self.hor, p, c.w, k);
        self.ptrs.v_kaydir();
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
    #[inline]
    fn hv(&mut self, dst: &mut [u8], c: &LrCtx<'_>, p_row: usize, row: RowRef, k: &Sabit) {
        self.hv_n(dst, c, p_row, row, 1, k);
    }

    /// `n` ardışık satır için `hv`; kaynak satır `row`dan başlar (`Main(r)` ise `r, r+1, ..`;
    /// `Lpf` ise yalnız `n = 1`). Altı canlı satır ayrık yuvalardaysa (kararlı durum)
    /// halka işaretçileri bir kez kurulur ve satır başına yalnız döndürülür (dav1d
    /// `t0..t6` işaretçi döndürmesi); aksi hâlde (üstteki kopya satırlar) tek satır
    /// genel yolla işlenir.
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
                    // Çıktı satırı (`p_row ≤ r − 3`) kaynak satırdan önce biter: dilimi böl.
                    let kes = (r0s + i) * c.stride;
                    let (bas, kuyruk) = dst.split_at_mut(kes);
                    let rw = row8_at::<3>(c, kuyruk, RowRef::Main(r0s + i), kes);
                    hv_satir!(&mut bas[off..off + w], &mut *o, r, &rw, w, k);
                }
                RowRef::Lpf(_) => {
                    let rw = row8_at::<3>(c, &[], row, 0);
                    hv_satir!(&mut dst[off..off + w], &mut *o, r, &rw, w, k);
                }
            }
            // Halka döndürmesi: en eski satır boşalır, yeni satır en yeni olur.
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
                let rw = row8_at::<3>(c, kuyruk, RowRef::Main(r0s + i), kes);
                hv_satir!(&mut bas[off..off + w], o, r, &rw, w, k);
            }
            RowRef::Lpf(_) => {
                let rw = row8_at::<3>(c, &[], row, 0);
                hv_satir!(&mut dst[off..off + w], o, r, &rw, w, k);
            }
        }
        self.ptrs.hv_kaydir(yuva);
    }
}

/// Hızlı Wiener girişi (eski `wiener_avx512_giris` ile aynı akış).
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
pub(crate) fn wiener_hizli_giris(dst: &mut [u8], c: &LrCtx<'_>, h: usize, kw: &WienerK) {
    let sb = sabit(kw);
    let k = &sb;
    let mut st = Halka::yeni();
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
