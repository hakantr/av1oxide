//! 10 bpc SGRPROJ (5×5 / 3×3 / karma) AVX512ICL çekirdekleri — dav1d yöntemi
//! (`src/x86/looprestoration16_avx512.asm:615-2200`).
//!
//! 8 bpc kardeşinden ([`super::lr_avx512_sgr`]) farkı: `b'` değeri 19 bit
//! olduğundan `a`/`b` paketlenemez; `x` (≤ 255) 16 bit sözcük, `b'` 32 bit
//! dword satırlarında doğal sütun sırasında saklanır. Komşu ağırlıklandırma
//! `x` için sözcük (32 piksel), `b'` için dword (16 piksel) toplamlarıyla
//! yapılır. `b'` içindeki `+8` (2¹⁵ >> 12) ağırlık toplamıyla yuvarlama
//! sabitini (`1<<8` / `1<<7`) verir.
//!
//! Kaynak satır `pad` tamponuna kopyalanmaz: iç parçalar doğrudan satırdan
//! (5 hizasız 64 baytlık yükleme), sol/sağ kenar parçaları maskeli yükleme ve
//! `vpermt2w` ile kurulur.
//!
//! `vpdpwssds`: bölünmeyen çarpım-toplam (bkz. [`super::lr_avx512_wiener`]). En büyük
//! toplam `25·4095²` < 2²⁹, doygunluğa ulaşılmaz.

#![forbid(unsafe_code)]
#![allow(clippy::too_many_arguments, clippy::needless_range_loop)]

use core::arch::x86_64::{
    __m512i, _mm512_add_epi16, _mm512_add_epi32, _mm512_adds_epu16, _mm512_andnot_si512,
    _mm512_avg_epu16, _mm512_castsi256_si512, _mm512_castsi512_si256, _mm512_cvtepu16_epi32,
    _mm512_cvtsepi32_epi16, _mm512_dpwssds_epi32, _mm512_extracti64x4_epi64, _mm512_inserti64x4,
    _mm512_madd_epi16, _mm512_mask_alignr_epi8, _mm512_mask_blend_epi8, _mm512_max_epi16,
    _mm512_min_epi16, _mm512_min_epi32, _mm512_movepi8_mask, _mm512_mulhrs_epi16,
    _mm512_mullo_epi32, _mm512_packs_epi32, _mm512_permutex2var_epi8, _mm512_permutex2var_epi16,
    _mm512_permutex2var_epi32, _mm512_set1_epi16, _mm512_set1_epi32, _mm512_setzero_si512,
    _mm512_slli_epi16, _mm512_slli_epi32, _mm512_srai_epi16, _mm512_srai_epi32, _mm512_srli_epi16,
    _mm512_srli_epi32, _mm512_sub_epi16, _mm512_sub_epi32, _mm512_unpackhi_epi16,
    _mm512_unpacklo_epi16,
};

use crate::dsp::lr::LrEdgeFlags;
use crate::dsp::x86::lr_avx512_sgr::{A32, COLS, Sums, XByX};
use crate::dsp::x86::lr_sse2::{LrCtx, RowRef};
use crate::dsp::x86::mem;

/// `a|b` satır uzunluğu: sütun tamponu + komşu (`+2`) yüklemeleri için pay.
pub(crate) const ABL: usize = COLS + 32;

/// `N` satırlık `x` (16 bit) / `b'` (32 bit) halkası; doğal sütun sırası, `c = x + 1`.
pub(crate) struct Ab16<const N: usize> {
    pub(crate) x: [X16; N],
    pub(crate) b: [A32; N],
}

#[repr(align(64))]
#[derive(Clone, Copy)]
pub(crate) struct X16(pub(crate) [i16; ABL]);

impl<const N: usize> Ab16<N> {
    #[inline(always)]
    pub(crate) const fn new() -> Self {
        Self {
            x: [X16([0; ABL]); N],
            b: [A32([0; ABL]); N],
        }
    }
}

/// 16 bit kaynak satırının yatay görünümü: `s` bayt dilimi, piksel `x` =
/// `s[2·(lead + x) ..]`; `lead = 0` ise sol komşular `ext` sözcüklerindedir.
#[derive(Clone, Copy)]
pub(crate) struct Row16<'a> {
    s: &'a [u8],
    lead: usize,
    ext: u64,
    plast: u16,
}

pub(crate) fn px16(b: &[u8], i: usize) -> u16 {
    u16::from_le_bytes([b[2 * i], b[2 * i + 1]])
}

#[inline(always)]
pub(crate) fn row16<'a, const R: usize>(c: &LrCtx<'a>, dst: &'a [u8], row: RowRef) -> Row16<'a> {
    row16_at::<R>(c, dst, row, 0)
}

/// [`row16`]; `dst`, tam hedef diliminin `dst_taban`. baytından başlayan alt dilimdir.
#[inline(always)]
pub(crate) fn row16_at<'a, const R: usize>(
    c: &LrCtx<'a>,
    dst: &'a [u8],
    row: RowRef,
    dst_taban: usize,
) -> Row16<'a> {
    let w = c.w;
    let have_left = c.edges.contains(LrEdgeFlags::HAVE_LEFT);
    let rreach = if c.edges.contains(LrEdgeFlags::HAVE_RIGHT) {
        R
    } else {
        0
    };
    match row {
        RowRef::Main(r) => {
            let base = r * c.stride - dst_taban;
            let s = &dst[base..base + 2 * (w + rreach)];
            let ext = if have_left {
                let mut e = 0u64;
                for j in 0..R {
                    e |= u64::from(px16(c.left, r * 4 + 4 - R + j)) << (16 * j);
                }
                e
            } else {
                u64::from(px16(s, 0)) * 0x0001_0001_0001
            };
            Row16 {
                s,
                lead: 0,
                ext,
                plast: px16(s, w - 1),
            }
        }
        RowRef::Lpf(k) => {
            let base = k * c.lpf_stride + 2 * c.lpf_x;
            let lead = if have_left { R } else { 0 };
            let s = &c.lpf[base - 2 * lead..base + 2 * (w + rreach)];
            let ext = u64::from(px16(s, 0)) * 0x0001_0001_0001;
            Row16 {
                s,
                lead,
                ext,
                plast: px16(s, lead + w - 1),
            }
        }
    }
}

/// `vpermt2w` dizinleri: sözcük `j < R` ← ikinci kaynağın `j`. sözcüğü (sol
/// komşular), aksi hâlde birinci kaynağın `j − R`. sözcüğü.
static KAYDIR16_2: [i16; 32] = kaydir16(2);
static KAYDIR16_3: [i16; 32] = kaydir16(3);

const fn kaydir16(r: usize) -> [i16; 32] {
    let mut t = [0i16; 32];
    let mut j = 0;
    while j < 32 {
        t[j] = if j < r {
            (32 + j) as i16
        } else {
            (j - r) as i16
        };
        j += 1;
    }
    t
}

/// `vpermt2w` dizinleri: `KAY_J[j][i] = i + j`.
static KAY_J: [[i16; 32]; 7] = {
    let mut t = [[0i16; 32]; 7];
    let mut j = 0;
    while j < 7 {
        let mut i = 0;
        while i < 32 {
            t[j][i] = (i + j) as i16;
            i += 1;
        }
        j += 1;
    }
    t
};

/// İkinci pencere: `V1[i] = ham[32 − R + i]` (`ham` = ilk yüklenen 64 sözcük).
static V1_IDX_2: [i16; 32] = v1_idx(2);
static V1_IDX_3: [i16; 32] = v1_idx(3);

const fn v1_idx(r: usize) -> [i16; 32] {
    let mut t = [0i16; 32];
    let mut i = 0;
    while i < 32 {
        t[i] = (32 - r + i) as i16;
        i += 1;
    }
    t
}

static DOGAL: [[i32; 16]; 2] = [
    [0, 1, 2, 3, 16, 17, 18, 19, 4, 5, 6, 7, 20, 21, 22, 23],
    [8, 9, 10, 11, 24, 25, 26, 27, 12, 13, 14, 15, 28, 29, 30, 31],
];

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
#[inline]
pub(crate) fn yukle_i16(t: &[i16; 32]) -> __m512i {
    mem::load_i16x32(t)
}

/// Yığın `k` için beş kaymış sözcük vektörü: `t[j][i]` = piksel `32·k − R + j + i`.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
#[inline]
pub(crate) fn taps16<const R: usize>(row: &Row16<'_>, k: usize) -> [__m512i; 5] {
    let s = row.s;
    let plast = _mm512_set1_epi16(row.plast as i16);
    let (v0, v1): (__m512i, __m512i) = if row.lead == R || k > 0 {
        let off = 2 * (32 * k + row.lead - R);
        if off + 72 <= s.len() {
            let win = mem::chunk::<u8, 72>(s, off);
            let ld = |j: usize| -> __m512i { mem::load_u8x64(mem::chunk::<u8, 64>(win, 2 * j)) };
            return [ld(0), ld(1), ld(2), ld(3), ld(4)];
        }
        (
            mem::load_u16x32_fill(s, off, plast),
            mem::load_u16x32_fill(s, off + 64, plast),
        )
    } else {
        let ham0 = mem::load_u16x32_fill(s, 0, plast);
        let ham1 = mem::load_u16x32_fill(s, 64, plast);
        let kay = yukle_i16(if R == 3 { &KAYDIR16_3 } else { &KAYDIR16_2 });
        let ext = core::arch::x86_64::_mm512_set1_epi64(row.ext as i64);
        (
            _mm512_permutex2var_epi16(ham0, kay, ext),
            _mm512_permutex2var_epi16(
                ham0,
                yukle_i16(if R == 3 { &V1_IDX_3 } else { &V1_IDX_2 }),
                ham1,
            ),
        )
    };
    let sh = |j: usize| _mm512_permutex2var_epi16(v0, yukle_i16(&KAY_J[j]), v1);
    [v0, sh(1), sh(2), sh(3), sh(4)]
}

/// Yığın `k` için yedi kaymış sözcük vektörü: `t[j][i]` = piksel `32·k − R + j + i`.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
#[inline]
pub(crate) fn taps16_7<const R: usize>(row: &Row16<'_>, k: usize) -> [__m512i; 7] {
    let s = row.s;
    let plast = _mm512_set1_epi16(row.plast as i16);
    let (v0, v1): (__m512i, __m512i) = if row.lead == R || k > 0 {
        let off = 2 * (32 * k + row.lead - R);
        if off + 76 <= s.len() {
            let win = mem::chunk::<u8, 76>(s, off);
            let ld = |j: usize| -> __m512i { mem::load_u8x64(mem::chunk::<u8, 64>(win, 2 * j)) };
            return [ld(0), ld(1), ld(2), ld(3), ld(4), ld(5), ld(6)];
        }
        (
            mem::load_u16x32_fill(s, off, plast),
            mem::load_u16x32_fill(s, off + 64, plast),
        )
    } else {
        let ham0 = mem::load_u16x32_fill(s, 0, plast);
        let ham1 = mem::load_u16x32_fill(s, 64, plast);
        let kay = yukle_i16(if R == 3 { &KAYDIR16_3 } else { &KAYDIR16_2 });
        let ext = core::arch::x86_64::_mm512_set1_epi64(row.ext as i64);
        (
            _mm512_permutex2var_epi16(ham0, kay, ext),
            _mm512_permutex2var_epi16(
                ham0,
                yukle_i16(if R == 3 { &V1_IDX_3 } else { &V1_IDX_2 }),
                ham1,
            ),
        )
    };
    let sh = |j: usize| _mm512_permutex2var_epi16(v0, yukle_i16(&KAY_J[j]), v1);
    [v0, sh(1), sh(2), sh(3), sh(4), sh(5), sh(6)]
}

/// Üç/beş dokunuşlu yatay toplam ve kareler toplamı (kareler `lo`/`hi` serpiştirilmiş).
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
#[inline]
pub(crate) fn kare_orta(c: __m512i) -> (__m512i, __m512i) {
    let z = _mm512_setzero_si512();
    let lo = _mm512_unpacklo_epi16(c, z);
    let hi = _mm512_unpackhi_epi16(c, z);
    (_mm512_madd_epi16(lo, lo), _mm512_madd_epi16(hi, hi))
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
#[inline]
pub(crate) fn kare_cift(q: (__m512i, __m512i), a: __m512i, b: __m512i) -> (__m512i, __m512i) {
    let lo = _mm512_unpacklo_epi16(a, b);
    let hi = _mm512_unpackhi_epi16(a, b);
    (
        _mm512_dpwssds_epi32(q.0, lo, lo),
        _mm512_dpwssds_epi32(q.1, hi, hi),
    )
}

#[allow(unused_macros)]
macro_rules! h3_satir_m {
    ($sums:expr, $r:expr, $row:expr, $w:expr $(,)?) => {{
        #[allow(unused_imports)]
        use ::core::arch::x86_64::*;
        #[allow(unused_imports)]
        use $crate::dsp::x86::lr_avx512_sgr::{COLS, XByX};
        #[allow(unused_imports)]
        use $crate::dsp::x86::lr16_avx512_sgr::*;
        #[allow(unused_imports)]
        use $crate::dsp::x86::mem;
        let (sums, r, row, w) = ($sums, $r, $row, $w);

        let nch = (w + 2).div_ceil(32);
        let (sr, qr) = (&mut sums.s[r].0, &mut sums.q[r].0);
        for k in 0..nch {
            let t = taps16::<2>(row, k);
            let s = _mm512_add_epi16(_mm512_add_epi16(t[0], t[1]), t[2]);
            let q = kare_cift(kare_orta(t[1]), t[0], t[2]);
            mem::store_i16x32(mem::chunk_mut::<i16, 32>(sr, 32 * k), s);
            mem::store_i32x16(mem::chunk_mut::<i32, 16>(qr, 32 * k), q.0);
            mem::store_i32x16(mem::chunk_mut::<i32, 16>(qr, 32 * k + 16), q.1);
        }
    }};
}
#[allow(unused_imports)]
pub(crate) use h3_satir_m;

#[allow(unused_macros)]
macro_rules! h5_satir_m {
    ($sums:expr, $r:expr, $row:expr, $w:expr $(,)?) => {{
        #[allow(unused_imports)]
        use ::core::arch::x86_64::*;
        #[allow(unused_imports)]
        use $crate::dsp::x86::lr_avx512_sgr::{COLS, XByX};
        #[allow(unused_imports)]
        use $crate::dsp::x86::lr16_avx512_sgr::*;
        #[allow(unused_imports)]
        use $crate::dsp::x86::mem;
        let (sums, r, row, w) = ($sums, $r, $row, $w);

        let nch = (w + 2).div_ceil(32);
        let (sr, qr) = (&mut sums.s[r].0, &mut sums.q[r].0);
        for k in 0..nch {
            let t = taps16::<3>(row, k);
            let s = _mm512_add_epi16(
                _mm512_add_epi16(_mm512_add_epi16(t[0], t[1]), _mm512_add_epi16(t[2], t[3])),
                t[4],
            );
            let q = kare_cift(kare_cift(kare_orta(t[2]), t[1], t[3]), t[0], t[4]);
            mem::store_i16x32(mem::chunk_mut::<i16, 32>(sr, 32 * k), s);
            mem::store_i32x16(mem::chunk_mut::<i32, 16>(qr, 32 * k), q.0);
            mem::store_i32x16(mem::chunk_mut::<i32, 16>(qr, 32 * k + 16), q.1);
        }
    }};
}
#[allow(unused_imports)]
pub(crate) use h5_satir_m;

#[allow(unused_macros)]
macro_rules! h35_satir_m {
    ($s3:expr, $r3:expr, $s5:expr, $r5:expr, $row:expr, $w:expr $(,)?) => {{
        #[allow(unused_imports)]
        use ::core::arch::x86_64::*;
        #[allow(unused_imports)]
        use $crate::dsp::x86::lr_avx512_sgr::{COLS, XByX};
        #[allow(unused_imports)]
        use $crate::dsp::x86::lr16_avx512_sgr::*;
        #[allow(unused_imports)]
        use $crate::dsp::x86::mem;
        let (s3, r3, s5, r5, row, w) = ($s3, $r3, $s5, $r5, $row, $w);

        let nch = (w + 2).div_ceil(32);
        for k in 0..nch {
            let t = taps16::<3>(row, k);
            let sum3 = _mm512_add_epi16(_mm512_add_epi16(t[1], t[2]), t[3]);
            let sum5 = _mm512_add_epi16(sum3, _mm512_add_epi16(t[0], t[4]));
            let q3 = kare_cift(kare_orta(t[2]), t[1], t[3]);
            let q5 = kare_cift(q3, t[0], t[4]);
            mem::store_i16x32(mem::chunk_mut::<i16, 32>(&mut s3.s[r3].0, 32 * k), sum3);
            mem::store_i32x16(mem::chunk_mut::<i32, 16>(&mut s3.q[r3].0, 32 * k), q3.0);
            mem::store_i32x16(
                mem::chunk_mut::<i32, 16>(&mut s3.q[r3].0, 32 * k + 16),
                q3.1,
            );
            mem::store_i16x32(mem::chunk_mut::<i16, 32>(&mut s5.s[r5].0, 32 * k), sum5);
            mem::store_i32x16(mem::chunk_mut::<i32, 16>(&mut s5.q[r5].0, 32 * k), q5.0);
            mem::store_i32x16(
                mem::chunk_mut::<i32, 16>(&mut s5.q[r5].0, 32 * k + 16),
                q5.1,
            );
        }
    }};
}
#[allow(unused_imports)]
pub(crate) use h35_satir_m;

/// dav1d `.hv` ab hesabı (10 bpc): `b16` = kutu toplamı (16 bit sözcükler),
/// `q_*` = kareler toplamı (`punpcklwd`/`punpckhwd` şerit sırası), `nsv` = `−s`.
/// `p = max(a·n − b², 0)`; `p·s` üst yarıları `vpalignr` ile tek sözcük
/// vektöründe birleşir, `paddusw` + `psraw` `min(z, 255) − 256` dizinini verir
/// (u32 `p·s` sarma davranışı korunur). Çıktı: doğal sütun sırasında `x`
/// sözcükleri ve `b'` dword'ları.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
#[inline]
pub(crate) fn ab_hesapla2<const N: i32, const OBX: i32>(
    b16: __m512i,
    q_lo: __m512i,
    q_hi: __m512i,
    nsv: __m512i,
    tab: &XByX,
) -> (__m512i, __m512i, __m512i) {
    let z = _mm512_setzero_si512();
    // `(b + 2) >> 2` = `((b >> 1) + 1) >> 1`
    let bs = _mm512_avg_epu16(_mm512_srli_epi16::<1>(b16), z);
    let (bs_lo, bs_hi) = (_mm512_unpacklo_epi16(bs, z), _mm512_unpackhi_epi16(bs, z));
    let r8 = _mm512_set1_epi32(8);
    let nn = _mm512_set1_epi32(-N);
    let a_lo = _mm512_srli_epi32::<4>(_mm512_add_epi32(q_lo, r8));
    let a_hi = _mm512_srli_epi32::<4>(_mm512_add_epi32(q_hi, r8));
    // −p = b² − a·n (p ≥ 0 için ≤ 0): p'nin sıfıra kırpılması −p'nin 0 ile en küçüğü.
    let np_lo = _mm512_min_epi32(
        _mm512_dpwssds_epi32(_mm512_mullo_epi32(a_lo, nn), bs_lo, bs_lo),
        z,
    );
    let np_hi = _mm512_min_epi32(
        _mm512_dpwssds_epi32(_mm512_mullo_epi32(a_hi, nn), bs_hi, bs_hi),
        z,
    );
    let ps_lo = _mm512_mullo_epi32(np_lo, nsv);
    let ps_hi = _mm512_mullo_epi32(np_hi, nsv);
    let m = _mm512_mask_alignr_epi8::<2>(ps_hi, 0x3333_3333_3333_3333, ps_lo, ps_lo);
    let idx = _mm512_srai_epi16::<4>(_mm512_adds_epu16(
        m,
        _mm512_set1_epi32(61448 | (61448 << 16)),
    ));
    let lo = _mm512_permutex2var_epi8(tab.t(0), idx, tab.t(1));
    let hi = _mm512_permutex2var_epi8(tab.t(2), idx, tab.t(3));
    let xb = _mm512_mask_blend_epi8(_mm512_movepi8_mask(idx), lo, hi);
    let mask = _mm512_set1_epi32(-4096);
    let x_lo = _mm512_andnot_si512(mask, xb);
    let x_hi = _mm512_srli_epi32::<16>(xb);
    let obx = _mm512_set1_epi32(OBX);
    let rnd = _mm512_set1_epi32(34816);
    let bl = _mm512_unpacklo_epi16(b16, z);
    let bh = _mm512_unpackhi_epi16(b16, z);
    let t_lo = _mm512_srli_epi32::<12>(_mm512_add_epi32(
        _mm512_mullo_epi32(_mm512_madd_epi16(bl, obx), x_lo),
        rnd,
    ));
    let t_hi = _mm512_srli_epi32::<12>(_mm512_add_epi32(
        _mm512_mullo_epi32(_mm512_madd_epi16(bh, obx), x_hi),
        rnd,
    ));
    let i0 = mem::load_i32x16(&DOGAL[0]);
    let i1 = mem::load_i32x16(&DOGAL[1]);
    (
        // x_lo/x_hi şerit içinde 0..4 / 4..8 sütunlardır: `packssdw` doğal sıradır.
        _mm512_packs_epi32(x_lo, x_hi),
        _mm512_permutex2var_epi32(t_lo, i0, t_hi),
        _mm512_permutex2var_epi32(t_lo, i1, t_hi),
    )
}

/// 12 bpc `ab` hesabı: kutu toplamı `b_*` dword (5×5 için 17 bit), `a = (Σ² + 128) >> 8`,
/// `b = (Σ + 8) >> 4`; sonrası [`ab_hesapla2`] ile aynıdır. `Σ·obx·x` u32'ye sığar
/// (`≤ 4,29·10⁹`); çarpımlar `vpmulld` (düşük 32 bit), kaydırma mantıksaldır.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
#[inline]
pub(crate) fn ab_hesapla12<const N: i32, const OBX: i32>(
    b_lo: __m512i,
    b_hi: __m512i,
    q_lo: __m512i,
    q_hi: __m512i,
    nsv: __m512i,
    tab: &XByX,
) -> (__m512i, __m512i, __m512i) {
    let z = _mm512_setzero_si512();
    let r8 = _mm512_set1_epi32(8);
    let r128 = _mm512_set1_epi32(128);
    let nn = _mm512_set1_epi32(-N);
    let bs_lo = _mm512_srli_epi32::<4>(_mm512_add_epi32(b_lo, r8));
    let bs_hi = _mm512_srli_epi32::<4>(_mm512_add_epi32(b_hi, r8));
    let a_lo = _mm512_srli_epi32::<8>(_mm512_add_epi32(q_lo, r128));
    let a_hi = _mm512_srli_epi32::<8>(_mm512_add_epi32(q_hi, r128));
    let np_lo = _mm512_min_epi32(
        _mm512_dpwssds_epi32(_mm512_mullo_epi32(a_lo, nn), bs_lo, bs_lo),
        z,
    );
    let np_hi = _mm512_min_epi32(
        _mm512_dpwssds_epi32(_mm512_mullo_epi32(a_hi, nn), bs_hi, bs_hi),
        z,
    );
    let ps_lo = _mm512_mullo_epi32(np_lo, nsv);
    let ps_hi = _mm512_mullo_epi32(np_hi, nsv);
    let m = _mm512_mask_alignr_epi8::<2>(ps_hi, 0x3333_3333_3333_3333, ps_lo, ps_lo);
    let idx = _mm512_srai_epi16::<4>(_mm512_adds_epu16(
        m,
        _mm512_set1_epi32(61448 | (61448 << 16)),
    ));
    let lo = _mm512_permutex2var_epi8(tab.t(0), idx, tab.t(1));
    let hi = _mm512_permutex2var_epi8(tab.t(2), idx, tab.t(3));
    let xb = _mm512_mask_blend_epi8(_mm512_movepi8_mask(idx), lo, hi);
    let mask = _mm512_set1_epi32(-4096);
    let x_lo = _mm512_andnot_si512(mask, xb);
    let x_hi = _mm512_srli_epi32::<16>(xb);
    let obx = _mm512_set1_epi32(OBX);
    let rnd = _mm512_set1_epi32(34816);
    let t_lo = _mm512_srli_epi32::<12>(_mm512_add_epi32(
        _mm512_mullo_epi32(_mm512_mullo_epi32(b_lo, obx), x_lo),
        rnd,
    ));
    let t_hi = _mm512_srli_epi32::<12>(_mm512_add_epi32(
        _mm512_mullo_epi32(_mm512_mullo_epi32(b_hi, obx), x_hi),
        rnd,
    ));
    let i0 = mem::load_i32x16(&DOGAL[0]);
    let i1 = mem::load_i32x16(&DOGAL[1]);
    (
        _mm512_packs_epi32(x_lo, x_hi),
        _mm512_permutex2var_epi32(t_lo, i0, t_hi),
        _mm512_permutex2var_epi32(t_lo, i1, t_hi),
    )
}

#[allow(unused_macros)]
macro_rules! vert3_m {
    ($sums:expr, $sp:expr, $ab:expr, $out:expr, $w:expr, $s:expr, $b12:tt $(,)?) => {{
        #[allow(unused_imports)]
        use ::core::arch::x86_64::*;
        #[allow(unused_imports)]
        use $crate::dsp::x86::lr16_avx512_sgr::*;
        #[allow(unused_imports)]
        use $crate::dsp::x86::lr_avx512_sgr::{COLS, XByX};
        #[allow(unused_imports)]
        use $crate::dsp::x86::mem;
        let (sums, sp, ab, out, w, s) = ($sums, $sp, $ab, $out, $w, $s);

    let tab = XByX::yukle();
    let nsv = _mm512_set1_epi32((s as i32).wrapping_neg());
    let nch = (w + 2).div_ceil(32);
    let (ox, ob) = (&mut ab.x[out].0, &mut ab.b[out].0);
    let (s0, s1, s2) = (&sums.s[sp[0]].0, &sums.s[sp[1]].0, &sums.s[sp[2]].0);
    let (q0, q1, q2) = (&sums.q[sp[0]].0, &sums.q[sp[1]].0, &sums.q[sp[2]].0);
    for k in 0..nch {
        let x = 32 * k;
        let b = _mm512_add_epi16(
            _mm512_add_epi16(
                mem::load_i16x32(mem::chunk::<i16, 32>(s0, x)),
                mem::load_i16x32(mem::chunk::<i16, 32>(s1, x)),
            ),
            mem::load_i16x32(mem::chunk::<i16, 32>(s2, x)),
        );
        let ql = |q: &[i32; COLS], o: usize| mem::load_i32x16(mem::chunk::<i32, 16>(q, x + o));
        let q_lo = _mm512_add_epi32(_mm512_add_epi32(ql(q0, 0), ql(q1, 0)), ql(q2, 0));
        let q_hi = _mm512_add_epi32(_mm512_add_epi32(ql(q0, 16), ql(q1, 16)), ql(q2, 16));
        let (xw, b0, b1) = if $b12 {
            // 3 × 12285 = 36855 < 65536: 16 bit toplam işaretsiz, dword'e sıfır genişletilir.
            ab_hesapla12::<9, 455>(
                _mm512_unpacklo_epi16(b, _mm512_setzero_si512()),
                _mm512_unpackhi_epi16(b, _mm512_setzero_si512()),
                q_lo,
                q_hi,
                nsv,
                &tab,
            )
        } else {
            ab_hesapla2::<9, 455>(b, q_lo, q_hi, nsv, &tab)
        };
        mem::store_i16x32(mem::chunk_mut::<i16, 32>(ox, x), xw);
        mem::store_i32x16(mem::chunk_mut::<i32, 16>(ob, x), b0);
        mem::store_i32x16(mem::chunk_mut::<i32, 16>(ob, x + 16), b1);
    }
    sp.rotate_left(1);
    }};
}
#[allow(unused_imports)]
pub(crate) use vert3_m;

#[allow(unused_macros)]
macro_rules! vert5_m {
    ($sums:expr, $sp:expr, $ab:expr, $out:expr, $w:expr, $s:expr, $b12:tt $(,)?) => {{
        #[allow(unused_imports)]
        use ::core::arch::x86_64::*;
        #[allow(unused_imports)]
        use $crate::dsp::x86::lr16_avx512_sgr::*;
        #[allow(unused_imports)]
        use $crate::dsp::x86::lr_avx512_sgr::{COLS, XByX};
        #[allow(unused_imports)]
        use $crate::dsp::x86::mem;
        let (sums, sp, ab, out, w, s) = ($sums, $sp, $ab, $out, $w, $s);

    let tab = XByX::yukle();
    let nsv = _mm512_set1_epi32((s as i32).wrapping_neg());
    let nch = (w + 2).div_ceil(32);
    let (ox, ob) = (&mut ab.x[out].0, &mut ab.b[out].0);
    let sr = [
        &sums.s[sp[0]].0,
        &sums.s[sp[1]].0,
        &sums.s[sp[2]].0,
        &sums.s[sp[3]].0,
        &sums.s[sp[4]].0,
    ];
    let qr = [
        &sums.q[sp[0]].0,
        &sums.q[sp[1]].0,
        &sums.q[sp[2]].0,
        &sums.q[sp[3]].0,
        &sums.q[sp[4]].0,
    ];
    for k in 0..nch {
        let x = 32 * k;
        let sl = |r: usize| mem::load_i16x32(mem::chunk::<i16, 32>(sr[r], x));
        let b = _mm512_add_epi16(
            _mm512_add_epi16(
                _mm512_add_epi16(sl(0), sl(1)),
                _mm512_add_epi16(sl(2), sl(3)),
            ),
            sl(4),
        );
        let ql = |r: usize, o: usize| mem::load_i32x16(mem::chunk::<i32, 16>(qr[r], x + o));
        let q_lo = _mm512_add_epi32(
            _mm512_add_epi32(
                _mm512_add_epi32(ql(0, 0), ql(1, 0)),
                _mm512_add_epi32(ql(2, 0), ql(3, 0)),
            ),
            ql(4, 0),
        );
        let q_hi = _mm512_add_epi32(
            _mm512_add_epi32(
                _mm512_add_epi32(ql(0, 16), ql(1, 16)),
                _mm512_add_epi32(ql(2, 16), ql(3, 16)),
            ),
            ql(4, 16),
        );
        let (xw, b0, b1) = if $b12 {
            // 5 × 20475 > 65535: iki çift 16 bit (≤ 40950, işaretsiz) toplanır, dword'de birleşir.
            let z = _mm512_setzero_si512();
            let (p01, p23, p4) = (
                _mm512_add_epi16(sl(0), sl(1)),
                _mm512_add_epi16(sl(2), sl(3)),
                sl(4),
            );
            let b_lo = _mm512_add_epi32(
                _mm512_add_epi32(_mm512_unpacklo_epi16(p01, z), _mm512_unpacklo_epi16(p23, z)),
                _mm512_unpacklo_epi16(p4, z),
            );
            let b_hi = _mm512_add_epi32(
                _mm512_add_epi32(_mm512_unpackhi_epi16(p01, z), _mm512_unpackhi_epi16(p23, z)),
                _mm512_unpackhi_epi16(p4, z),
            );
            ab_hesapla12::<25, 164>(b_lo, b_hi, q_lo, q_hi, nsv, &tab)
        } else {
            ab_hesapla2::<25, 164>(b, q_lo, q_hi, nsv, &tab)
        };
        mem::store_i16x32(mem::chunk_mut::<i16, 32>(ox, x), xw);
        mem::store_i32x16(mem::chunk_mut::<i32, 16>(ob, x), b0);
        mem::store_i32x16(mem::chunk_mut::<i32, 16>(ob, x + 16), b1);
    }
    sp.rotate_left(2);
    }};
}
#[allow(unused_imports)]
pub(crate) use vert5_m;

// ---------------------------------------------------------------------------
// Komşu ağırlıklandırma + çıktı
// ---------------------------------------------------------------------------

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
#[inline]
pub(crate) fn lw<const J: usize>(w: &[i16; 34]) -> __m512i {
    mem::load_i16x32(mem::chunk::<i16, 32>(w, J))
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
#[inline]
pub(crate) fn ld<const J: usize>(w: &[i32; 34]) -> __m512i {
    mem::load_i32x16(mem::chunk::<i32, 16>(w, J))
}

/// 565 ağırlığı (`5·S + orta`): `x` (sözcük).
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
#[inline]
pub(crate) fn x565(w: &[i16; 34]) -> __m512i {
    let (a, c, e) = (lw::<0>(w), lw::<1>(w), lw::<2>(w));
    let s = _mm512_add_epi16(_mm512_add_epi16(a, c), e);
    _mm512_add_epi16(_mm512_add_epi16(_mm512_slli_epi16::<2>(s), s), c)
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
#[inline]
pub(crate) fn b565<const O: usize, const O1: usize, const O2: usize>(w: &[i32; 34]) -> __m512i {
    let (a, c, e) = (ld::<O>(w), ld::<O1>(w), ld::<O2>(w));
    let s = _mm512_add_epi32(_mm512_add_epi32(a, c), e);
    _mm512_add_epi32(_mm512_add_epi32(_mm512_slli_epi32::<2>(s), s), c)
}

/// 32 kaynak pikseli (sözcük): `(words, dw_lo, dw_hi)`.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
#[inline]
pub(crate) fn kaynak32(dst: &[u8], off: usize, n: usize) -> (__m512i, __m512i, __m512i) {
    let words = if n >= 32 {
        mem::load_u8x64(mem::chunk::<u8, 64>(dst, off))
    } else {
        mem::load_u8_kn(&dst[off..], 2 * n)
    };
    (
        words,
        _mm512_cvtepu16_epi32(_mm512_castsi512_si256(words)),
        _mm512_cvtepu16_epi32(_mm512_extracti64x4_epi64::<1>(words)),
    )
}

/// `(B − A·src) >> SH` (iki 16'lık yarı), `i16`'ya doyurulmuş doğal sözcükler.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
#[inline]
pub(crate) fn sureklilik<const SH: u32>(
    a: __m512i,
    b0: __m512i,
    b1: __m512i,
    s0: __m512i,
    s1: __m512i,
) -> __m512i {
    let a0 = _mm512_cvtepu16_epi32(_mm512_castsi512_si256(a));
    let a1 = _mm512_cvtepu16_epi32(_mm512_extracti64x4_epi64::<1>(a));
    let v0 = _mm512_srai_epi32::<SH>(_mm512_sub_epi32(b0, _mm512_madd_epi16(a0, s0)));
    let v1 = _mm512_srai_epi32::<SH>(_mm512_sub_epi32(b1, _mm512_madd_epi16(a1, s1)));
    _mm512_inserti64x4::<1>(
        _mm512_castsi256_si512(_mm512_cvtsepi32_epi16(v0)),
        _mm512_cvtsepi32_epi16(v1),
    )
}

/// 12 bpc: `(B − A·src) >> SH` dword çiftleri (doyurma yok; 10 bpc'de `i16` yeter, 12 bpc'de
/// fark `i16` dışına çıkabilir).
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
#[inline]
pub(crate) fn sureklilik12<const SH: u32>(
    a: __m512i,
    b0: __m512i,
    b1: __m512i,
    s0: __m512i,
    s1: __m512i,
) -> (__m512i, __m512i) {
    let a0 = _mm512_cvtepu16_epi32(_mm512_castsi512_si256(a));
    let a1 = _mm512_cvtepu16_epi32(_mm512_extracti64x4_epi64::<1>(a));
    (
        _mm512_srai_epi32::<SH>(_mm512_sub_epi32(b0, _mm512_madd_epi16(a0, s0))),
        _mm512_srai_epi32::<SH>(_mm512_sub_epi32(b1, _mm512_madd_epi16(a1, s1))),
    )
}

/// İki dword yarısını (doğal sıra) tek sözcük vektörüne doyurarak paketler.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
#[inline]
pub(crate) fn paketle32(d0: __m512i, d1: __m512i) -> __m512i {
    _mm512_inserti64x4::<1>(
        _mm512_castsi256_si512(_mm512_cvtsepi32_epi16(d0)),
        _mm512_cvtsepi32_epi16(d1),
    )
}

/// Tek ağırlıklı fark: sözcük `(w·((B − A·src) >> SH) + 2¹⁰) >> 11` (12 bpc'de dword).
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
#[inline]
pub(crate) fn delta1<const B12: bool, const SH: u32>(
    a: __m512i,
    b0: __m512i,
    b1: __m512i,
    s0: __m512i,
    s1: __m512i,
    w: i32,
) -> __m512i {
    if B12 {
        let (v0, v1) = sureklilik12::<SH>(a, b0, b1, s0, s1);
        let (wv, r) = (_mm512_set1_epi32(w), _mm512_set1_epi32(1 << 10));
        paketle32(
            _mm512_srai_epi32::<11>(_mm512_add_epi32(_mm512_mullo_epi32(v0, wv), r)),
            _mm512_srai_epi32::<11>(_mm512_add_epi32(_mm512_mullo_epi32(v1, wv), r)),
        )
    } else {
        _mm512_mulhrs_epi16(
            sureklilik::<SH>(a, b0, b1, s0, s1),
            _mm512_set1_epi16((w << 4) as i16),
        )
    }
}

/// Karma fark: 5×5 (`SH5`) ve 3×3 farkları `(w0·t5 + w1·t3 + 2¹⁰) >> 11` ile birleşir.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
#[inline]
pub(crate) fn delta_mix<const B12: bool, const SH5: u32>(
    a5: __m512i,
    b50: __m512i,
    b51: __m512i,
    a3: __m512i,
    b30: __m512i,
    b31: __m512i,
    s0: __m512i,
    s1: __m512i,
    wp: __m512i,
    rnd: __m512i,
    w0: i32,
    w1: i32,
) -> __m512i {
    if B12 {
        let (u0, u1) = sureklilik12::<SH5>(a5, b50, b51, s0, s1);
        let (v0, v1) = sureklilik12::<9>(a3, b30, b31, s0, s1);
        let (c0, c1) = (_mm512_set1_epi32(w0), _mm512_set1_epi32(w1));
        let f = |u: __m512i, v: __m512i| {
            _mm512_srai_epi32::<11>(_mm512_add_epi32(
                _mm512_add_epi32(_mm512_mullo_epi32(u, c0), _mm512_mullo_epi32(v, c1)),
                rnd,
            ))
        };
        paketle32(f(u0, v0), f(u1, v1))
    } else {
        karma_birlestir(
            sureklilik::<SH5>(a5, b50, b51, s0, s1),
            sureklilik::<9>(a3, b30, b31, s0, s1),
            wp,
            rnd,
        )
    }
}

/// `src + v` sözcüklerini `[0, 1023]` (12 bpc: `[0, 4095]`) aralığına kırpıp `2n` bayt olarak yazar.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
#[inline]
pub(crate) fn yaz32<const B12: bool>(
    dst: &mut [u8],
    off: usize,
    n: usize,
    srcw: __m512i,
    v: __m512i,
) {
    let d = _mm512_min_epi16(
        _mm512_max_epi16(_mm512_add_epi16(srcw, v), _mm512_setzero_si512()),
        _mm512_set1_epi16(if B12 { 4095 } else { 1023 }),
    );
    if n >= 32 {
        mem::store_u8x64(mem::chunk_mut::<u8, 64>(dst, off), d);
    } else {
        mem::store_u8x64_kn(&mut dst[off..], d, 2 * n);
    }
}

/// 3×3 komşu ağırlıklandırmasının satırlar arası durumu (dav1d `.n`): `222`
/// (geçerli satır) ve `343` (önceki satır, `cur` yuvası) toplamları; `x` sözcük,
/// `b'` dword satırlarında, sütun `x` dizin `x`te.
pub(crate) struct Nb3 {
    pub(crate) x222: X16,
    pub(crate) x343: [X16; 2],
    pub(crate) b222: A32,
    pub(crate) b343: [A32; 2],
}

impl Nb3 {
    #[inline(always)]
    pub(crate) const fn new() -> Self {
        Self {
            x222: X16([0; ABL]),
            x343: [X16([0; ABL]); 2],
            b222: A32([0; ABL]),
            b343: [A32([0; ABL]); 2],
        }
    }
}

/// 5×5 durumu: önceki `a|b` satırının `565` toplamı (`x` sözcük, `b'` dword).
pub(crate) struct Nb5 {
    pub(crate) x: X16,
    pub(crate) b: A32,
}

impl Nb5 {
    #[inline(always)]
    pub(crate) const fn new() -> Self {
        Self {
            x: X16([0; ABL]),
            b: A32([0; ABL]),
        }
    }
}

/// 10/12 bpc SGR çalışma alanı (bkz. [`crate::dsp::x86::lr_avx512_sgr::SgrAra`]): iş
/// parçacığı başına bir kez ayrılır, çağrılar arasında kirli yeniden kullanılır.
pub(crate) struct SgrAra16 {
    pub(crate) sums5: Sums<5>,
    pub(crate) sums3: Sums<3>,
    pub(crate) ab5: Ab16<2>,
    pub(crate) ab3: Ab16<2>,
    pub(crate) nb5: Nb5,
    pub(crate) nb3: Nb3,
}

impl SgrAra16 {
    pub(crate) const fn new() -> Self {
        Self {
            sums5: Sums::<5>::new(),
            sums3: Sums::<3>::new(),
            ab5: Ab16::<2>::new(),
            ab3: Ab16::<2>::new(),
            nb5: Nb5::new(),
            nb3: Nb3::new(),
        }
    }
}

/// Test: sıfırdan farklıysa her çağrıda çalışma alanı bu bayt desenine zehirlenir.
#[cfg(all(test, feature = "std"))]
pub(crate) static SGR_ARA16_ZEHIR: core::sync::atomic::AtomicU8 =
    core::sync::atomic::AtomicU8::new(0);

#[cfg(all(test, feature = "std"))]
impl SgrAra16 {
    pub(crate) fn zehirle(&mut self, b: u8) {
        let w16 = i16::from_ne_bytes([b, b]);
        let w32 = i32::from_ne_bytes([b, b, b, b]);
        for s in self.sums5.s.iter_mut().chain(self.sums3.s.iter_mut()) {
            s.0.fill(w16);
        }
        for q in self.sums5.q.iter_mut().chain(self.sums3.q.iter_mut()) {
            q.0.fill(w32);
        }
        for a in self.ab5.x.iter_mut().chain(self.ab3.x.iter_mut()) {
            a.0.fill(w16);
        }
        for a in self.ab5.b.iter_mut().chain(self.ab3.b.iter_mut()) {
            a.0.fill(w32);
        }
        self.nb5.x.0.fill(w16);
        self.nb5.b.0.fill(w32);
        self.nb3.x222.0.fill(w16);
        for a in &mut self.nb3.x343 {
            a.0.fill(w16);
        }
        self.nb3.b222.0.fill(w32);
        for a in &mut self.nb3.b343 {
            a.0.fill(w32);
        }
    }
}

#[cfg(feature = "std")]
std::thread_local! {
    static SGR_ARA16: core::cell::RefCell<SgrAra16> = const { core::cell::RefCell::new(SgrAra16::new()) };
}

/// Çalışma alanını ödünç verir (`std`: iş parçacığı yerel, kirli; `no_std`: yığın, sıfır).
#[cfg_attr(feature = "std", inline)]
#[cfg_attr(not(feature = "std"), inline(never))]
pub(crate) fn sgr_ara16_ile(f: impl FnOnce(&mut SgrAra16)) {
    #[cfg(feature = "std")]
    {
        SGR_ARA16.with_borrow_mut(|a| {
            #[cfg(test)]
            {
                let z = SGR_ARA16_ZEHIR.load(core::sync::atomic::Ordering::Relaxed);
                if z != 0 {
                    a.zehirle(z);
                }
            }
            f(a);
        });
    }
    #[cfg(not(feature = "std"))]
    {
        let mut ara = SgrAra16::new();
        f(&mut ara);
    }
}

/// `(222, 343)` sözcük: `(2S, 4·2S − (x0 + x2))`, `S = x0 + x1 + x2`.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
#[inline]
pub(crate) fn nx(w: &[i16; 34]) -> (__m512i, __m512i) {
    let (x0, x1, x2) = (lw::<0>(w), lw::<1>(w), lw::<2>(w));
    let e = _mm512_add_epi16(x0, x2);
    let s = _mm512_add_epi16(e, x1);
    let n222 = _mm512_add_epi16(s, s);
    (n222, _mm512_sub_epi16(_mm512_add_epi16(n222, n222), e))
}

/// Aynısı dword (16 piksel; `O` ∈ {0, 16}).
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
#[inline]
pub(crate) fn nb_dw<const O: usize, const O1: usize, const O2: usize>(
    w: &[i32; 34],
) -> (__m512i, __m512i) {
    let (x0, x1, x2) = (ld::<O>(w), ld::<O1>(w), ld::<O2>(w));
    let e = _mm512_add_epi32(x0, x2);
    let s = _mm512_add_epi32(e, x1);
    let n222 = _mm512_add_epi32(s, s);
    (n222, _mm512_sub_epi32(_mm512_add_epi32(n222, n222), e))
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
#[inline]
pub(crate) fn ldx(a: &[i16; ABL], x: usize) -> __m512i {
    mem::load_i16x32(mem::chunk::<i16, 32>(a, x))
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
#[inline]
pub(crate) fn ldb(a: &[i32; ABL], x: usize) -> __m512i {
    mem::load_i32x16(mem::chunk::<i32, 16>(a, x))
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
#[inline]
pub(crate) fn stx(a: &mut [i16; ABL], x: usize, v: __m512i) {
    mem::store_i16x32(mem::chunk_mut::<i16, 32>(a, x), v);
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
#[inline]
pub(crate) fn stb(a: &mut [i32; ABL], x: usize, v: __m512i) {
    mem::store_i32x16(mem::chunk_mut::<i32, 16>(a, x), v);
}

/// İlk iki `a|b` satırından (`ab[-1]` = yuva 0, `ab[0]` = yuva 1) 3×3 durumu.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
#[inline]
pub(crate) fn prep3(nb3: &mut Nb3, ab: &Ab16<2>, w: usize) {
    let mut x = 0usize;
    while x < w {
        let (_, mx) = nx(mem::chunk::<i16, 34>(&ab.x[0].0, x));
        let (dx, ex) = nx(mem::chunk::<i16, 34>(&ab.x[1].0, x));
        stx(&mut nb3.x343[0].0, x, mx);
        stx(&mut nb3.x343[1].0, x, ex);
        stx(&mut nb3.x222.0, x, dx);
        let (wm, w0) = (
            mem::chunk::<i32, 34>(&ab.b[0].0, x),
            mem::chunk::<i32, 34>(&ab.b[1].0, x),
        );
        let (_, m_lo) = nb_dw::<0, 1, 2>(wm);
        let (_, m_hi) = nb_dw::<16, 17, 18>(wm);
        let (d_lo, e_lo) = nb_dw::<0, 1, 2>(w0);
        let (d_hi, e_hi) = nb_dw::<16, 17, 18>(w0);
        stb(&mut nb3.b343[0].0, x, m_lo);
        stb(&mut nb3.b343[0].0, x + 16, m_hi);
        stb(&mut nb3.b343[1].0, x, e_lo);
        stb(&mut nb3.b343[1].0, x + 16, e_hi);
        stb(&mut nb3.b222.0, x, d_lo);
        stb(&mut nb3.b222.0, x + 16, d_hi);
        x += 32;
    }
}

/// İlk `a|b` satırının (yuva 0) `565` durumunu kurar.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
#[inline]
pub(crate) fn prep5<const K: usize>(nb5: &mut Nb5, ab: &Ab16<K>, w: usize) {
    let mut x = 0usize;
    while x < w {
        stx(&mut nb5.x.0, x, x565(mem::chunk::<i16, 34>(&ab.x[0].0, x)));
        let wb = mem::chunk::<i32, 34>(&ab.b[0].0, x);
        stb(&mut nb5.b.0, x, b565::<0, 1, 2>(wb));
        stb(&mut nb5.b.0, x + 16, b565::<16, 17, 18>(wb));
        x += 32;
    }
}

/// Yeni `a|b` satırı (`ab` yuva `s`, = `ab[y+1]`) ile çıktı satırı `y`; durumu
/// günceller. Çağıran sonra `cur`u çevirir.
#[allow(unused_macros)]
macro_rules! fin3n_m {
    ($dst:expr, $row_off:expr, $nb3:expr, $cur:expr, $ab:expr, $s:expr, $w:expr, $w1:expr, $b12:tt $(,)?) => {{
        #[allow(unused_imports)]
        use ::core::arch::x86_64::*;
        #[allow(unused_imports)]
        use $crate::dsp::x86::lr_avx512_sgr::{COLS, XByX};
        #[allow(unused_imports)]
        use $crate::dsp::x86::lr16_avx512_sgr::*;
        #[allow(unused_imports)]
        use $crate::dsp::x86::mem;
        let (dst, row_off, nb3, cur, ab, s, w, w1) = ($dst, $row_off, $nb3, $cur, $ab, $s, $w, $w1);

        let mut x = 0usize;
        while x + 32 <= w {
            {
                let n: usize = 32;
                let (nx222, nx343) = nx(mem::chunk::<i16, 34>(&ab.x[s].0, x));
                let (ox222, ox343) = (ldx(&nb3.x222.0, x), ldx(&nb3.x343[cur].0, x));
                stx(&mut nb3.x222.0, x, nx222);
                stx(&mut nb3.x343[cur].0, x, nx343);
                let a = _mm512_add_epi16(
                    _mm512_add_epi16(ox222, ox343),
                    _mm512_add_epi16(ox222, nx343),
                );
                let wb = mem::chunk::<i32, 34>(&ab.b[s].0, x);
                let (n222_0, n343_0) = nb_dw::<0, 1, 2>(wb);
                let (n222_1, n343_1) = nb_dw::<16, 17, 18>(wb);
                let (o222_0, o222_1) = (ldb(&nb3.b222.0, x), ldb(&nb3.b222.0, x + 16));
                let (o343_0, o343_1) = (ldb(&nb3.b343[cur].0, x), ldb(&nb3.b343[cur].0, x + 16));
                stb(&mut nb3.b222.0, x, n222_0);
                stb(&mut nb3.b222.0, x + 16, n222_1);
                stb(&mut nb3.b343[cur].0, x, n343_0);
                stb(&mut nb3.b343[cur].0, x + 16, n343_1);
                let bl = _mm512_add_epi32(
                    _mm512_add_epi32(o222_0, o343_0),
                    _mm512_add_epi32(o222_0, n343_0),
                );
                let bh = _mm512_add_epi32(
                    _mm512_add_epi32(o222_1, o343_1),
                    _mm512_add_epi32(o222_1, n343_1),
                );
                let (srcw, s0, s1) = kaynak32(dst, row_off + 2 * x, n);
                yaz32::<{ $b12 }>(
                    dst,
                    row_off + 2 * x,
                    n,
                    srcw,
                    delta1::<{ $b12 }, 9>(a, bl, bh, s0, s1, w1),
                );
            }
            x += 32;
        }
        if x < w {
            {
                let n: usize = w - x;
                let (nx222, nx343) = nx(mem::chunk::<i16, 34>(&ab.x[s].0, x));
                let (ox222, ox343) = (ldx(&nb3.x222.0, x), ldx(&nb3.x343[cur].0, x));
                stx(&mut nb3.x222.0, x, nx222);
                stx(&mut nb3.x343[cur].0, x, nx343);
                let a = _mm512_add_epi16(
                    _mm512_add_epi16(ox222, ox343),
                    _mm512_add_epi16(ox222, nx343),
                );
                let wb = mem::chunk::<i32, 34>(&ab.b[s].0, x);
                let (n222_0, n343_0) = nb_dw::<0, 1, 2>(wb);
                let (n222_1, n343_1) = nb_dw::<16, 17, 18>(wb);
                let (o222_0, o222_1) = (ldb(&nb3.b222.0, x), ldb(&nb3.b222.0, x + 16));
                let (o343_0, o343_1) = (ldb(&nb3.b343[cur].0, x), ldb(&nb3.b343[cur].0, x + 16));
                stb(&mut nb3.b222.0, x, n222_0);
                stb(&mut nb3.b222.0, x + 16, n222_1);
                stb(&mut nb3.b343[cur].0, x, n343_0);
                stb(&mut nb3.b343[cur].0, x + 16, n343_1);
                let bl = _mm512_add_epi32(
                    _mm512_add_epi32(o222_0, o343_0),
                    _mm512_add_epi32(o222_0, n343_0),
                );
                let bh = _mm512_add_epi32(
                    _mm512_add_epi32(o222_1, o343_1),
                    _mm512_add_epi32(o222_1, n343_1),
                );
                let (srcw, s0, s1) = kaynak32(dst, row_off + 2 * x, n);
                yaz32::<{ $b12 }>(
                    dst,
                    row_off + 2 * x,
                    n,
                    srcw,
                    delta1::<{ $b12 }, 9>(a, bl, bh, s0, s1, w1),
                );
            }
        }
    }};
}
#[allow(unused_imports)]
pub(crate) use fin3n_m;

/// 5×5: yeni `a|b` satırı (yuva 0) ile çift satır (önceki + yeni `565`),
/// `h` = 2 ise ardından tek satır (yeni `565`); durum yeni `565`e ilerler.
#[allow(unused_macros)]
macro_rules! fin5n_m {
    ($dst:expr, $row_off:expr, $stride:expr, $nb5:expr, $ab:expr, $s:expr, $w:expr, $h:expr, $w0:expr, $b12:tt $(,)?) => {{
        #[allow(unused_imports)]
        use ::core::arch::x86_64::*;
        #[allow(unused_imports)]
        use $crate::dsp::x86::lr_avx512_sgr::{COLS, XByX};
        #[allow(unused_imports)]
        use $crate::dsp::x86::lr16_avx512_sgr::*;
        #[allow(unused_imports)]
        use $crate::dsp::x86::mem;
        let (dst, row_off, stride, nb5, ab, s, w, h, w0) =
            ($dst, $row_off, $stride, $nb5, $ab, $s, $w, $h, $w0);

        let mut x = 0usize;
        while x + 32 <= w {
            {
                let n: usize = 32;
                let pb = x565(mem::chunk::<i16, 34>(&ab.x[s].0, x));
                let wb = mem::chunk::<i32, 34>(&ab.b[s].0, x);
                let (eb0, eb1) = (b565::<0, 1, 2>(wb), b565::<16, 17, 18>(wb));
                let (pa, ea0, ea1) = (ldx(&nb5.x.0, x), ldb(&nb5.b.0, x), ldb(&nb5.b.0, x + 16));
                stx(&mut nb5.x.0, x, pb);
                stb(&mut nb5.b.0, x, eb0);
                stb(&mut nb5.b.0, x + 16, eb1);
                let (srcw, s0, s1) = kaynak32(dst, row_off + 2 * x, n);
                yaz32::<{ $b12 }>(
                    dst,
                    row_off + 2 * x,
                    n,
                    srcw,
                    delta1::<{ $b12 }, 9>(
                        _mm512_add_epi16(pa, pb),
                        _mm512_add_epi32(ea0, eb0),
                        _mm512_add_epi32(ea1, eb1),
                        s0,
                        s1,
                        w0,
                    ),
                );
                if h > 1 {
                    let o1 = row_off + stride + 2 * x;
                    let (srcw, s0, s1) = kaynak32(dst, o1, n);
                    yaz32::<{ $b12 }>(
                        dst,
                        o1,
                        n,
                        srcw,
                        delta1::<{ $b12 }, 8>(pb, eb0, eb1, s0, s1, w0),
                    );
                }
            }
            x += 32;
        }
        if x < w {
            {
                let n: usize = w - x;
                let pb = x565(mem::chunk::<i16, 34>(&ab.x[s].0, x));
                let wb = mem::chunk::<i32, 34>(&ab.b[s].0, x);
                let (eb0, eb1) = (b565::<0, 1, 2>(wb), b565::<16, 17, 18>(wb));
                let (pa, ea0, ea1) = (ldx(&nb5.x.0, x), ldb(&nb5.b.0, x), ldb(&nb5.b.0, x + 16));
                stx(&mut nb5.x.0, x, pb);
                stb(&mut nb5.b.0, x, eb0);
                stb(&mut nb5.b.0, x + 16, eb1);
                let (srcw, s0, s1) = kaynak32(dst, row_off + 2 * x, n);
                yaz32::<{ $b12 }>(
                    dst,
                    row_off + 2 * x,
                    n,
                    srcw,
                    delta1::<{ $b12 }, 9>(
                        _mm512_add_epi16(pa, pb),
                        _mm512_add_epi32(ea0, eb0),
                        _mm512_add_epi32(ea1, eb1),
                        s0,
                        s1,
                        w0,
                    ),
                );
                if h > 1 {
                    let o1 = row_off + stride + 2 * x;
                    let (srcw, s0, s1) = kaynak32(dst, o1, n);
                    yaz32::<{ $b12 }>(
                        dst,
                        o1,
                        n,
                        srcw,
                        delta1::<{ $b12 }, 8>(pb, eb0, eb1, s0, s1, w0),
                    );
                }
            }
        }
    }};
}
#[allow(unused_imports)]
pub(crate) use fin5n_m;

/// Karma, durumlu: 5×5 yeni satırı (`ab5` yuva 0) ve 3×3 yeni satırları (`ab3`
/// yuva 0, `h` = 2 ise yuva 1); `h` = 2 sonrası `cur` aynı kalır.
#[allow(unused_macros)]
macro_rules! fin_mix_n_m {
    ($dst:expr, $row_off:expr, $stride:expr, $nb5:expr, $ab5:expr, $nb3:expr, $cur:expr, $ab3:expr, $w:expr, $h:expr, $w0:expr, $w1:expr, $b12:tt $(,)?) => {{
        #[allow(unused_imports)]
        use ::core::arch::x86_64::*;
        #[allow(unused_imports)]
        use $crate::dsp::x86::lr_avx512_sgr::{COLS, XByX};
        #[allow(unused_imports)]
        use $crate::dsp::x86::lr16_avx512_sgr::*;
        #[allow(unused_imports)]
        use $crate::dsp::x86::mem;
        let (dst, row_off, stride, nb5, ab5, nb3, cur, ab3, w, h, w0, w1) = (
            $dst, $row_off, $stride, $nb5, $ab5, $nb3, $cur, $ab3, $w, $h, $w0, $w1,
        );

        let wp = _mm512_set1_epi32((w0 & 0xffff) | (w1 << 16));
        let rnd = _mm512_set1_epi32(1 << 10);
        let mut x = 0usize;
        while x + 32 <= w {
            {
                let n: usize = 32;
                // 5×5
                let pb = x565(mem::chunk::<i16, 34>(&ab5.x[0].0, x));
                let wb5 = mem::chunk::<i32, 34>(&ab5.b[0].0, x);
                let (eb0, eb1) = (b565::<0, 1, 2>(wb5), b565::<16, 17, 18>(wb5));
                let (pa, ea0, ea1) = (ldx(&nb5.x.0, x), ldb(&nb5.b.0, x), ldb(&nb5.b.0, x + 16));
                stx(&mut nb5.x.0, x, pb);
                stb(&mut nb5.b.0, x, eb0);
                stb(&mut nb5.b.0, x + 16, eb1);
                // 3×3 ilk yeni satır
                let (nx222, nx343) = nx(mem::chunk::<i16, 34>(&ab3.x[0].0, x));
                let (ox222, ox343) = (ldx(&nb3.x222.0, x), ldx(&nb3.x343[cur].0, x));
                stx(&mut nb3.x343[cur].0, x, nx343);
                let a3 = _mm512_add_epi16(
                    _mm512_add_epi16(ox222, ox343),
                    _mm512_add_epi16(ox222, nx343),
                );
                let wb3 = mem::chunk::<i32, 34>(&ab3.b[0].0, x);
                let (n222_0, n343_0) = nb_dw::<0, 1, 2>(wb3);
                let (n222_1, n343_1) = nb_dw::<16, 17, 18>(wb3);
                let (o222_0, o222_1) = (ldb(&nb3.b222.0, x), ldb(&nb3.b222.0, x + 16));
                let (o343_0, o343_1) = (ldb(&nb3.b343[cur].0, x), ldb(&nb3.b343[cur].0, x + 16));
                stb(&mut nb3.b343[cur].0, x, n343_0);
                stb(&mut nb3.b343[cur].0, x + 16, n343_1);
                let bl = _mm512_add_epi32(
                    _mm512_add_epi32(o222_0, o343_0),
                    _mm512_add_epi32(o222_0, n343_0),
                );
                let bh = _mm512_add_epi32(
                    _mm512_add_epi32(o222_1, o343_1),
                    _mm512_add_epi32(o222_1, n343_1),
                );
                let (srcw, s0, s1) = kaynak32(dst, row_off + 2 * x, n);
                yaz32::<{ $b12 }>(
                    dst,
                    row_off + 2 * x,
                    n,
                    srcw,
                    delta_mix::<{ $b12 }, 9>(
                        _mm512_add_epi16(pa, pb),
                        _mm512_add_epi32(ea0, eb0),
                        _mm512_add_epi32(ea1, eb1),
                        a3,
                        bl,
                        bh,
                        s0,
                        s1,
                        wp,
                        rnd,
                        w0,
                        w1,
                    ),
                );
                if h > 1 {
                    let (mx222, mx343) = nx(mem::chunk::<i16, 34>(&ab3.x[1].0, x));
                    let px343 = ldx(&nb3.x343[cur ^ 1].0, x);
                    stx(&mut nb3.x343[cur ^ 1].0, x, mx343);
                    stx(&mut nb3.x222.0, x, mx222);
                    let a3 = _mm512_add_epi16(
                        _mm512_add_epi16(nx222, px343),
                        _mm512_add_epi16(nx222, mx343),
                    );
                    let wb3 = mem::chunk::<i32, 34>(&ab3.b[1].0, x);
                    let (m222_0, m343_0) = nb_dw::<0, 1, 2>(wb3);
                    let (m222_1, m343_1) = nb_dw::<16, 17, 18>(wb3);
                    let (p343_0, p343_1) = (
                        ldb(&nb3.b343[cur ^ 1].0, x),
                        ldb(&nb3.b343[cur ^ 1].0, x + 16),
                    );
                    stb(&mut nb3.b343[cur ^ 1].0, x, m343_0);
                    stb(&mut nb3.b343[cur ^ 1].0, x + 16, m343_1);
                    stb(&mut nb3.b222.0, x, m222_0);
                    stb(&mut nb3.b222.0, x + 16, m222_1);
                    let bl = _mm512_add_epi32(
                        _mm512_add_epi32(n222_0, p343_0),
                        _mm512_add_epi32(n222_0, m343_0),
                    );
                    let bh = _mm512_add_epi32(
                        _mm512_add_epi32(n222_1, p343_1),
                        _mm512_add_epi32(n222_1, m343_1),
                    );
                    let o1 = row_off + stride + 2 * x;
                    let (srcw, s0, s1) = kaynak32(dst, o1, n);
                    yaz32::<{ $b12 }>(
                        dst,
                        o1,
                        n,
                        srcw,
                        delta_mix::<{ $b12 }, 8>(pb, eb0, eb1, a3, bl, bh, s0, s1, wp, rnd, w0, w1),
                    );
                } else {
                    stx(&mut nb3.x222.0, x, nx222);
                    stb(&mut nb3.b222.0, x, n222_0);
                    stb(&mut nb3.b222.0, x + 16, n222_1);
                }
            }
            x += 32;
        }
        if x < w {
            {
                let n: usize = w - x;
                // 5×5
                let pb = x565(mem::chunk::<i16, 34>(&ab5.x[0].0, x));
                let wb5 = mem::chunk::<i32, 34>(&ab5.b[0].0, x);
                let (eb0, eb1) = (b565::<0, 1, 2>(wb5), b565::<16, 17, 18>(wb5));
                let (pa, ea0, ea1) = (ldx(&nb5.x.0, x), ldb(&nb5.b.0, x), ldb(&nb5.b.0, x + 16));
                stx(&mut nb5.x.0, x, pb);
                stb(&mut nb5.b.0, x, eb0);
                stb(&mut nb5.b.0, x + 16, eb1);
                // 3×3 ilk yeni satır
                let (nx222, nx343) = nx(mem::chunk::<i16, 34>(&ab3.x[0].0, x));
                let (ox222, ox343) = (ldx(&nb3.x222.0, x), ldx(&nb3.x343[cur].0, x));
                stx(&mut nb3.x343[cur].0, x, nx343);
                let a3 = _mm512_add_epi16(
                    _mm512_add_epi16(ox222, ox343),
                    _mm512_add_epi16(ox222, nx343),
                );
                let wb3 = mem::chunk::<i32, 34>(&ab3.b[0].0, x);
                let (n222_0, n343_0) = nb_dw::<0, 1, 2>(wb3);
                let (n222_1, n343_1) = nb_dw::<16, 17, 18>(wb3);
                let (o222_0, o222_1) = (ldb(&nb3.b222.0, x), ldb(&nb3.b222.0, x + 16));
                let (o343_0, o343_1) = (ldb(&nb3.b343[cur].0, x), ldb(&nb3.b343[cur].0, x + 16));
                stb(&mut nb3.b343[cur].0, x, n343_0);
                stb(&mut nb3.b343[cur].0, x + 16, n343_1);
                let bl = _mm512_add_epi32(
                    _mm512_add_epi32(o222_0, o343_0),
                    _mm512_add_epi32(o222_0, n343_0),
                );
                let bh = _mm512_add_epi32(
                    _mm512_add_epi32(o222_1, o343_1),
                    _mm512_add_epi32(o222_1, n343_1),
                );
                let (srcw, s0, s1) = kaynak32(dst, row_off + 2 * x, n);
                yaz32::<{ $b12 }>(
                    dst,
                    row_off + 2 * x,
                    n,
                    srcw,
                    delta_mix::<{ $b12 }, 9>(
                        _mm512_add_epi16(pa, pb),
                        _mm512_add_epi32(ea0, eb0),
                        _mm512_add_epi32(ea1, eb1),
                        a3,
                        bl,
                        bh,
                        s0,
                        s1,
                        wp,
                        rnd,
                        w0,
                        w1,
                    ),
                );
                if h > 1 {
                    let (mx222, mx343) = nx(mem::chunk::<i16, 34>(&ab3.x[1].0, x));
                    let px343 = ldx(&nb3.x343[cur ^ 1].0, x);
                    stx(&mut nb3.x343[cur ^ 1].0, x, mx343);
                    stx(&mut nb3.x222.0, x, mx222);
                    let a3 = _mm512_add_epi16(
                        _mm512_add_epi16(nx222, px343),
                        _mm512_add_epi16(nx222, mx343),
                    );
                    let wb3 = mem::chunk::<i32, 34>(&ab3.b[1].0, x);
                    let (m222_0, m343_0) = nb_dw::<0, 1, 2>(wb3);
                    let (m222_1, m343_1) = nb_dw::<16, 17, 18>(wb3);
                    let (p343_0, p343_1) = (
                        ldb(&nb3.b343[cur ^ 1].0, x),
                        ldb(&nb3.b343[cur ^ 1].0, x + 16),
                    );
                    stb(&mut nb3.b343[cur ^ 1].0, x, m343_0);
                    stb(&mut nb3.b343[cur ^ 1].0, x + 16, m343_1);
                    stb(&mut nb3.b222.0, x, m222_0);
                    stb(&mut nb3.b222.0, x + 16, m222_1);
                    let bl = _mm512_add_epi32(
                        _mm512_add_epi32(n222_0, p343_0),
                        _mm512_add_epi32(n222_0, m343_0),
                    );
                    let bh = _mm512_add_epi32(
                        _mm512_add_epi32(n222_1, p343_1),
                        _mm512_add_epi32(n222_1, m343_1),
                    );
                    let o1 = row_off + stride + 2 * x;
                    let (srcw, s0, s1) = kaynak32(dst, o1, n);
                    yaz32::<{ $b12 }>(
                        dst,
                        o1,
                        n,
                        srcw,
                        delta_mix::<{ $b12 }, 8>(pb, eb0, eb1, a3, bl, bh, s0, s1, wp, rnd, w0, w1),
                    );
                } else {
                    stx(&mut nb3.x222.0, x, nx222);
                    stb(&mut nb3.b222.0, x, n222_0);
                    stb(&mut nb3.b222.0, x + 16, n222_1);
                }
            }
        }
    }};
}
#[allow(unused_imports)]
pub(crate) use fin_mix_n_m;

/// `(w0·t5 + w1·t3 + 2¹⁰) >> 11` sözcük başına (32 sözcük, doğal sıra).
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
#[inline]
pub(crate) fn karma_birlestir(t5: __m512i, t3: __m512i, wp: __m512i, rnd: __m512i) -> __m512i {
    let lo = _mm512_srai_epi32::<11>(_mm512_add_epi32(
        _mm512_madd_epi16(_mm512_unpacklo_epi16(t5, t3), wp),
        rnd,
    ));
    let hi = _mm512_srai_epi32::<11>(_mm512_add_epi32(
        _mm512_madd_epi16(_mm512_unpackhi_epi16(t5, t3), wp),
        rnd,
    ));
    _mm512_packs_epi32(lo, hi)
}

#[cfg(all(test, feature = "std"))]
mod tests {
    use super::SGR_ARA16_ZEHIR;
    use crate::cpu::CpuFlags;
    use crate::dsp::DspDispatch;
    use crate::dsp::lr::{LrBitDepth, LrDsp, LrEdgeFlags, LrParams};
    use crate::dsp::lr_tables::SGR_PARAMS;
    use crate::frame::BitDepth;
    use core::sync::atomic::Ordering;

    /// 10/12 bpc: kirli yeniden kullanılan SGR çalışma alanı üç bayt desenine zehirlendiğinde
    /// çekirdekler skaler gövdeyle bit düzeyinde aynı kalır.
    #[test]
    fn sgr_ara16_kirli_tampon_zehirleme_ile_cikti_degistirmez() {
        let d = DspDispatch::select(CpuFlags::detect());
        if d.avx512icl_token().is_none() {
            return;
        }
        let mut x: u64 = 0x2026_1204_16b1;
        let mut rnd = move || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };
        for (bd, lbd, bits) in [
            (BitDepth::Ten, LrBitDepth::B10, 10u32),
            (BitDepth::Twelve, LrBitDepth::B12, 12),
        ] {
            let skaler = match bits {
                10 => LrDsp::scalar::<10>(),
                _ => LrDsp::scalar::<12>(),
            };
            let yeni = *d.for_bit_depth(bd).lr();
            let mask = (1u64 << bits) - 1;
            for zehir in [0xA5u8, 0x55, 0xFF] {
                SGR_ARA16_ZEHIR.store(zehir, Ordering::Relaxed);
                for func in 0..3usize {
                    for &w in &[1usize, 2, 31, 33, 64, 97, 129, 256, 384] {
                        for &h in &[1usize, 2, 3, 6, 17, 64] {
                            let e_bits = (rnd() & 15) as u8;
                            let edges = LrEdgeFlags::from_bits(e_bits);
                            let reach = if func == 1 { 2 } else { 3 };
                            let rr = if edges.contains(LrEdgeFlags::HAVE_RIGHT) {
                                reach
                            } else {
                                0
                            };
                            let lr = if edges.contains(LrEdgeFlags::HAVE_LEFT) {
                                reach
                            } else {
                                0
                            };
                            let stride = 2 * (w + rr + 1);
                            let mut px = |n: usize| -> Vec<u8> {
                                (0..n)
                                    .flat_map(|_| ((rnd() & mask) as u16).to_le_bytes())
                                    .collect()
                            };
                            let orig = px((h - 1) * (w + rr + 1) + w + rr);
                            let left = px(h * 4);
                            let lpf_stride = 2 * (lr + w + rr + 2);
                            let lpf = px(8 * (lr + w + rr + 2));
                            let idx = match func {
                                0 => 14 + (rnd() & 1) as usize,
                                1 => 10 + (rnd() & 3) as usize,
                                _ => (rnd() % 10) as usize,
                            };
                            let (s0, s1) =
                                (u32::from(SGR_PARAMS[idx][0]), u32::from(SGR_PARAMS[idx][1]));
                            let params = LrParams::Sgr {
                                s0,
                                s1,
                                w0: if s0 != 0 { -20 } else { 0 },
                                w1: if s1 != 0 { 60 } else { 128 },
                            };
                            let mut a = orig.clone();
                            (skaler.sgr[func])(
                                &mut a, stride, &left, &lpf, lpf_stride, lr, w, h, &params, edges,
                                lbd,
                            );
                            let mut b = orig.clone();
                            (yeni.sgr[func])(
                                &mut b, stride, &left, &lpf, lpf_stride, lr, w, h, &params, edges,
                                lbd,
                            );
                            assert_eq!(
                                a, b,
                                "bd={bits} zehir={zehir:#x} func={func} w={w} h={h} edges={e_bits:04b}"
                            );
                        }
                    }
                }
            }
            SGR_ARA16_ZEHIR.store(0, Ordering::Relaxed);
        }
    }
}
