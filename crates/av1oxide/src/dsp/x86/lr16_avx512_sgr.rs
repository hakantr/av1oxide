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

#![forbid(unsafe_code)]
#![allow(clippy::too_many_arguments, clippy::needless_range_loop)]

use core::arch::x86_64::{
    __m512i, _mm512_add_epi16, _mm512_add_epi32, _mm512_avg_epu16, _mm512_castsi128_si512,
    _mm512_castsi256_si512, _mm512_castsi512_si128, _mm512_castsi512_si256, _mm512_cvtepu8_epi16,
    _mm512_cvtepu8_epi32, _mm512_cvtepu16_epi32, _mm512_cvtsepi32_epi16, _mm512_cvtusepi32_epi8,
    _mm512_dpwssd_epi32, _mm512_extracti32x4_epi32, _mm512_extracti64x4_epi64, _mm512_inserti32x4,
    _mm512_inserti64x4, _mm512_madd_epi16, _mm512_mask_blend_epi8, _mm512_max_epi16,
    _mm512_max_epi32, _mm512_min_epi16, _mm512_movepi8_mask, _mm512_mulhrs_epi16,
    _mm512_mullo_epi32, _mm512_packs_epi32, _mm512_permutex2var_epi8, _mm512_permutex2var_epi16,
    _mm512_permutex2var_epi32, _mm512_permutexvar_epi32, _mm512_set1_epi16, _mm512_set1_epi32,
    _mm512_setzero_si512, _mm512_slli_epi16, _mm512_slli_epi32, _mm512_srai_epi32,
    _mm512_srli_epi16, _mm512_srli_epi32, _mm512_sub_epi32, _mm512_unpackhi_epi16,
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
    pub(crate) fn new() -> Self {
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

fn px16(b: &[u8], i: usize) -> u16 {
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

/// Bayt dizinleri doğal sıraya: dword `[0, 4, 1, 5, 2, 6, 3, 7]` (alt 8 dword).
static BAYT_DOGAL: [i32; 16] = [0, 4, 1, 5, 2, 6, 3, 7, 0, 0, 0, 0, 0, 0, 0, 0];
static DOGAL: [[i32; 16]; 2] = [
    [0, 1, 2, 3, 16, 17, 18, 19, 4, 5, 6, 7, 20, 21, 22, 23],
    [8, 9, 10, 11, 24, 25, 26, 27, 12, 13, 14, 15, 28, 29, 30, 31],
];

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
#[inline]
fn yukle_i16(t: &[i16; 32]) -> __m512i {
    mem::load_i16x32(t)
}

/// Yığın `k` için beş kaymış sözcük vektörü: `t[j][i]` = piksel `32·k − R + j + i`.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
#[inline]
fn taps16<const R: usize>(row: &Row16<'_>, k: usize) -> [__m512i; 5] {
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
fn kare_orta(c: __m512i) -> (__m512i, __m512i) {
    let z = _mm512_setzero_si512();
    let lo = _mm512_unpacklo_epi16(c, z);
    let hi = _mm512_unpackhi_epi16(c, z);
    (_mm512_madd_epi16(lo, lo), _mm512_madd_epi16(hi, hi))
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
#[inline]
fn kare_cift(q: (__m512i, __m512i), a: __m512i, b: __m512i) -> (__m512i, __m512i) {
    let lo = _mm512_unpacklo_epi16(a, b);
    let hi = _mm512_unpackhi_epi16(a, b);
    (
        _mm512_dpwssd_epi32(q.0, lo, lo),
        _mm512_dpwssd_epi32(q.1, hi, hi),
    )
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
#[inline]
pub(crate) fn h3_satir<const N: usize>(sums: &mut Sums<N>, r: usize, row: &Row16<'_>, w: usize) {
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
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
#[inline]
pub(crate) fn h5_satir<const N: usize>(sums: &mut Sums<N>, r: usize, row: &Row16<'_>, w: usize) {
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
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
#[inline]
pub(crate) fn h35_satir<const N3: usize, const N5: usize>(
    s3: &mut Sums<N3>,
    r3: usize,
    s5: &mut Sums<N5>,
    r5: usize,
    row: &Row16<'_>,
    w: usize,
) {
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
}

/// `z = min((p·s + 2¹⁹) >> 20, 255)` dizinleri (16 bayt); `p = max(a·n − b², 0)`,
/// `a = (Σ² + 8) >> 4`, `b = (Σ + 2) >> 2` (10 bpc ölçekleme).
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
#[inline]
fn z16<const N: i32>(q: __m512i, bs: __m512i, sv: __m512i) -> core::arch::x86_64::__m128i {
    let a = _mm512_srli_epi32::<4>(_mm512_add_epi32(q, _mm512_set1_epi32(8)));
    let p = _mm512_max_epi32(
        _mm512_sub_epi32(
            _mm512_mullo_epi32(a, _mm512_set1_epi32(N)),
            _mm512_madd_epi16(bs, bs),
        ),
        _mm512_setzero_si512(),
    );
    let z = _mm512_srli_epi32::<20>(_mm512_add_epi32(
        _mm512_mullo_epi32(p, sv),
        _mm512_set1_epi32(1 << 19),
    ));
    _mm512_cvtusepi32_epi8(z)
}

/// Dikey toplamlardan (`b16` 16 bit toplam, `q_*` kareler toplamı) `x` sözcükleri
/// ve `b'` dword'larını (doğal sütun sırası) üretir.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
#[inline]
fn ab_hesapla<const N: i32, const OBX: i32>(
    b16: __m512i,
    q_lo: __m512i,
    q_hi: __m512i,
    sv: __m512i,
    tab: &XByX,
) -> (__m512i, __m512i, __m512i) {
    let z = _mm512_setzero_si512();
    // `(b + 2) >> 2` = `((b >> 1) + 1) >> 1`
    let bs = _mm512_avg_epu16(_mm512_srli_epi16::<1>(b16), z);
    let zl = z16::<N>(q_lo, _mm512_unpacklo_epi16(bs, z), sv);
    let zh = z16::<N>(q_hi, _mm512_unpackhi_epi16(bs, z), sv);
    let idx = _mm512_inserti32x4::<1>(_mm512_castsi128_si512(zl), zh);
    let lo = _mm512_permutex2var_epi8(tab.t(0), idx, tab.t(1));
    let hi = _mm512_permutex2var_epi8(tab.t(2), idx, tab.t(3));
    let xb = _mm512_mask_blend_epi8(_mm512_movepi8_mask(idx), lo, hi);
    let x_lo = _mm512_cvtepu8_epi32(_mm512_castsi512_si128(xb));
    let x_hi = _mm512_cvtepu8_epi32(_mm512_extracti32x4_epi32::<1>(xb));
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
    // `x` baytları doğal sıraya (4'lü gruplar), sonra 32 sözcük.
    let xn = _mm512_permutexvar_epi32(mem::load_i32x16(&BAYT_DOGAL), xb);
    let xw = _mm512_cvtepu8_epi16(_mm512_castsi512_si256(xn));
    (
        xw,
        _mm512_permutex2var_epi32(t_lo, i0, t_hi),
        _mm512_permutex2var_epi32(t_lo, i1, t_hi),
    )
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
#[inline]
pub(crate) fn vert3<const K: usize>(
    sums: &Sums<3>,
    sp: &mut [usize; 3],
    ab: &mut Ab16<K>,
    out: usize,
    w: usize,
    s: u32,
) {
    let tab = XByX::yukle();
    let sv = _mm512_set1_epi32(s as i32);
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
        let (xw, b0, b1) = ab_hesapla::<9, 455>(b, q_lo, q_hi, sv, &tab);
        mem::store_i16x32(mem::chunk_mut::<i16, 32>(ox, x), xw);
        mem::store_i32x16(mem::chunk_mut::<i32, 16>(ob, x), b0);
        mem::store_i32x16(mem::chunk_mut::<i32, 16>(ob, x + 16), b1);
    }
    sp.rotate_left(1);
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
#[inline]
pub(crate) fn vert5(
    sums: &Sums<5>,
    sp: &mut [usize; 5],
    ab: &mut Ab16<2>,
    out: usize,
    w: usize,
    s: u32,
) {
    let tab = XByX::yukle();
    let sv = _mm512_set1_epi32(s as i32);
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
        let (xw, b0, b1) = ab_hesapla::<25, 164>(b, q_lo, q_hi, sv, &tab);
        mem::store_i16x32(mem::chunk_mut::<i16, 32>(ox, x), xw);
        mem::store_i32x16(mem::chunk_mut::<i32, 16>(ob, x), b0);
        mem::store_i32x16(mem::chunk_mut::<i32, 16>(ob, x + 16), b1);
    }
    sp.rotate_left(2);
}

// ---------------------------------------------------------------------------
// Komşu ağırlıklandırma + çıktı
// ---------------------------------------------------------------------------

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
#[inline]
fn lw<const J: usize>(w: &[i16; 34]) -> __m512i {
    mem::load_i16x32(mem::chunk::<i16, 32>(w, J))
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
#[inline]
fn ld<const J: usize>(w: &[i32; 34]) -> __m512i {
    mem::load_i32x16(mem::chunk::<i32, 16>(w, J))
}

/// `[3 4 3; 4 4 4; 3 4 3]` ağırlıklı toplam (sözcük): `x` için.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
#[inline]
fn x3_toplam(w0: &[i16; 34], w1: &[i16; 34], w2: &[i16; 34]) -> __m512i {
    let (a0, c0, e0) = (lw::<0>(w0), lw::<1>(w0), lw::<2>(w0));
    let (a1, c1, e1) = (lw::<0>(w1), lw::<1>(w1), lw::<2>(w1));
    let (a2, c2, e2) = (lw::<0>(w2), lw::<1>(w2), lw::<2>(w2));
    let s0 = _mm512_add_epi16(_mm512_add_epi16(a0, c0), e0);
    let s1 = _mm512_add_epi16(_mm512_add_epi16(a1, c1), e1);
    let s2 = _mm512_add_epi16(_mm512_add_epi16(a2, c2), e2);
    let t = _mm512_add_epi16(s0, s2);
    _mm512_add_epi16(
        _mm512_add_epi16(
            _mm512_add_epi16(_mm512_slli_epi16::<1>(t), t),
            _mm512_add_epi16(c0, c2),
        ),
        _mm512_slli_epi16::<2>(s1),
    )
}

/// Aynı ağırlıklar, dword (16 piksel; `O` ∈ {0, 16}).
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
#[inline]
fn b3_toplam<const O: usize, const O1: usize, const O2: usize>(
    w0: &[i32; 34],
    w1: &[i32; 34],
    w2: &[i32; 34],
) -> __m512i {
    let (a0, c0, e0) = (ld::<O>(w0), ld::<O1>(w0), ld::<O2>(w0));
    let (a1, c1, e1) = (ld::<O>(w1), ld::<O1>(w1), ld::<O2>(w1));
    let (a2, c2, e2) = (ld::<O>(w2), ld::<O1>(w2), ld::<O2>(w2));
    let s0 = _mm512_add_epi32(_mm512_add_epi32(a0, c0), e0);
    let s1 = _mm512_add_epi32(_mm512_add_epi32(a1, c1), e1);
    let s2 = _mm512_add_epi32(_mm512_add_epi32(a2, c2), e2);
    let t = _mm512_add_epi32(s0, s2);
    _mm512_add_epi32(
        _mm512_add_epi32(
            _mm512_add_epi32(_mm512_slli_epi32::<1>(t), t),
            _mm512_add_epi32(c0, c2),
        ),
        _mm512_slli_epi32::<2>(s1),
    )
}

/// 565 ağırlığı (`5·S + orta`): `x` (sözcük).
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
#[inline]
fn x565(w: &[i16; 34]) -> __m512i {
    let (a, c, e) = (lw::<0>(w), lw::<1>(w), lw::<2>(w));
    let s = _mm512_add_epi16(_mm512_add_epi16(a, c), e);
    _mm512_add_epi16(_mm512_add_epi16(_mm512_slli_epi16::<2>(s), s), c)
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
#[inline]
fn b565<const O: usize, const O1: usize, const O2: usize>(w: &[i32; 34]) -> __m512i {
    let (a, c, e) = (ld::<O>(w), ld::<O1>(w), ld::<O2>(w));
    let s = _mm512_add_epi32(_mm512_add_epi32(a, c), e);
    _mm512_add_epi32(_mm512_add_epi32(_mm512_slli_epi32::<2>(s), s), c)
}

/// 32 kaynak pikseli (sözcük): `(words, dw_lo, dw_hi)`.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
#[inline]
fn kaynak32(dst: &[u8], off: usize, n: usize) -> (__m512i, __m512i, __m512i) {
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
fn sureklilik<const SH: u32>(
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

/// `src + v` sözcüklerini `[0, 1023]`'e kırpıp `2n` bayt olarak yazar.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
#[inline]
fn yaz32(dst: &mut [u8], off: usize, n: usize, srcw: __m512i, v: __m512i) {
    let d = _mm512_min_epi16(
        _mm512_max_epi16(_mm512_add_epi16(srcw, v), _mm512_setzero_si512()),
        _mm512_set1_epi16(1023),
    );
    if n >= 32 {
        mem::store_u8x64(mem::chunk_mut::<u8, 64>(dst, off), d);
    } else {
        mem::store_u8x64_kn(&mut dst[off..], d, 2 * n);
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
#[inline]
pub(crate) fn fin3<const K: usize>(
    dst: &mut [u8],
    row_off: usize,
    ab: &Ab16<K>,
    ap: [usize; 3],
    w: usize,
    w1: i32,
) {
    let wv = _mm512_set1_epi16((w1 << 4) as i16);
    let (x0, x1, x2) = (&ab.x[ap[0]].0, &ab.x[ap[1]].0, &ab.x[ap[2]].0);
    let (b0, b1, b2) = (&ab.b[ap[0]].0, &ab.b[ap[1]].0, &ab.b[ap[2]].0);
    let mut x = 0usize;
    while x < w {
        let n = w - x;
        let a = x3_toplam(
            mem::chunk::<i16, 34>(x0, x),
            mem::chunk::<i16, 34>(x1, x),
            mem::chunk::<i16, 34>(x2, x),
        );
        let (wb0, wb1, wb2) = (
            mem::chunk::<i32, 34>(b0, x),
            mem::chunk::<i32, 34>(b1, x),
            mem::chunk::<i32, 34>(b2, x),
        );
        let bl = b3_toplam::<0, 1, 2>(wb0, wb1, wb2);
        let bh = b3_toplam::<16, 17, 18>(wb0, wb1, wb2);
        let (srcw, s0, s1) = kaynak32(dst, row_off + 2 * x, n);
        let t = sureklilik::<9>(a, bl, bh, s0, s1);
        yaz32(dst, row_off + 2 * x, n, srcw, _mm512_mulhrs_epi16(t, wv));
        x += 32;
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
#[inline]
pub(crate) fn fin5(
    dst: &mut [u8],
    row_off: usize,
    stride: usize,
    ab: &Ab16<2>,
    ap: [usize; 2],
    w: usize,
    h: usize,
    w0: i32,
) {
    let wv = _mm512_set1_epi16((w0 << 4) as i16);
    let (xa, xb) = (&ab.x[ap[0]].0, &ab.x[ap[1]].0);
    let (ba, bb) = (&ab.b[ap[0]].0, &ab.b[ap[1]].0);
    let mut x = 0usize;
    while x < w {
        let n = w - x;
        let pa = x565(mem::chunk::<i16, 34>(xa, x));
        let pb = x565(mem::chunk::<i16, 34>(xb, x));
        let (wa, wb) = (mem::chunk::<i32, 34>(ba, x), mem::chunk::<i32, 34>(bb, x));
        let (ea0, eb0) = (b565::<0, 1, 2>(wa), b565::<0, 1, 2>(wb));
        let (ea1, eb1) = (b565::<16, 17, 18>(wa), b565::<16, 17, 18>(wb));
        let (srcw, s0, s1) = kaynak32(dst, row_off + 2 * x, n);
        let t = sureklilik::<9>(
            _mm512_add_epi16(pa, pb),
            _mm512_add_epi32(ea0, eb0),
            _mm512_add_epi32(ea1, eb1),
            s0,
            s1,
        );
        yaz32(dst, row_off + 2 * x, n, srcw, _mm512_mulhrs_epi16(t, wv));
        if h > 1 {
            let o1 = row_off + stride + 2 * x;
            let (srcw, s0, s1) = kaynak32(dst, o1, n);
            let t = sureklilik::<8>(pb, eb0, eb1, s0, s1);
            yaz32(dst, o1, n, srcw, _mm512_mulhrs_epi16(t, wv));
        }
        x += 32;
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
#[inline]
pub(crate) fn fin_mix(
    dst: &mut [u8],
    row_off: usize,
    stride: usize,
    ab5: &Ab16<2>,
    ap5: [usize; 2],
    ab3: &Ab16<4>,
    ap3: [usize; 4],
    w: usize,
    h: usize,
    w0: i32,
    w1: i32,
) {
    let wp = _mm512_set1_epi32((w0 & 0xffff) | (w1 << 16));
    let rnd = _mm512_set1_epi32(1 << 10);
    let (xa, xb) = (&ab5.x[ap5[0]].0, &ab5.x[ap5[1]].0);
    let (ba, bb) = (&ab5.b[ap5[0]].0, &ab5.b[ap5[1]].0);
    let (r3x, r3b) = (
        [
            &ab3.x[ap3[0]].0,
            &ab3.x[ap3[1]].0,
            &ab3.x[ap3[2]].0,
            &ab3.x[ap3[3]].0,
        ],
        [
            &ab3.b[ap3[0]].0,
            &ab3.b[ap3[1]].0,
            &ab3.b[ap3[2]].0,
            &ab3.b[ap3[3]].0,
        ],
    );
    let mut x = 0usize;
    while x < w {
        let n = w - x;
        let pa = x565(mem::chunk::<i16, 34>(xa, x));
        let pb = x565(mem::chunk::<i16, 34>(xb, x));
        let (wa, wb) = (mem::chunk::<i32, 34>(ba, x), mem::chunk::<i32, 34>(bb, x));
        let (ea0, eb0) = (b565::<0, 1, 2>(wa), b565::<0, 1, 2>(wb));
        let (ea1, eb1) = (b565::<16, 17, 18>(wa), b565::<16, 17, 18>(wb));
        let (srcw, s0, s1) = kaynak32(dst, row_off + 2 * x, n);
        let t5 = sureklilik::<9>(
            _mm512_add_epi16(pa, pb),
            _mm512_add_epi32(ea0, eb0),
            _mm512_add_epi32(ea1, eb1),
            s0,
            s1,
        );
        let wx = [
            mem::chunk::<i16, 34>(r3x[0], x),
            mem::chunk::<i16, 34>(r3x[1], x),
            mem::chunk::<i16, 34>(r3x[2], x),
            mem::chunk::<i16, 34>(r3x[3], x),
        ];
        let wbv = [
            mem::chunk::<i32, 34>(r3b[0], x),
            mem::chunk::<i32, 34>(r3b[1], x),
            mem::chunk::<i32, 34>(r3b[2], x),
            mem::chunk::<i32, 34>(r3b[3], x),
        ];
        let a3 = x3_toplam(wx[0], wx[1], wx[2]);
        let bl = b3_toplam::<0, 1, 2>(wbv[0], wbv[1], wbv[2]);
        let bh = b3_toplam::<16, 17, 18>(wbv[0], wbv[1], wbv[2]);
        let t3 = sureklilik::<9>(a3, bl, bh, s0, s1);
        yaz32(
            dst,
            row_off + 2 * x,
            n,
            srcw,
            karma_birlestir(t5, t3, wp, rnd),
        );
        if h > 1 {
            let o1 = row_off + stride + 2 * x;
            let (srcw, s0, s1) = kaynak32(dst, o1, n);
            let t5 = sureklilik::<8>(pb, eb0, eb1, s0, s1);
            let a3 = x3_toplam(wx[1], wx[2], wx[3]);
            let bl = b3_toplam::<0, 1, 2>(wbv[1], wbv[2], wbv[3]);
            let bh = b3_toplam::<16, 17, 18>(wbv[1], wbv[2], wbv[3]);
            let t3 = sureklilik::<9>(a3, bl, bh, s0, s1);
            yaz32(dst, o1, n, srcw, karma_birlestir(t5, t3, wp, rnd));
        }
        x += 32;
    }
}

/// `(w0·t5 + w1·t3 + 2¹⁰) >> 11` sözcük başına (32 sözcük, doğal sıra).
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
#[inline]
fn karma_birlestir(t5: __m512i, t3: __m512i, wp: __m512i, rnd: __m512i) -> __m512i {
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
