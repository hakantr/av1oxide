//! 8 bpc SGRPROJ (5×5 / 3×3 / karma) AVX512ICL çekirdekleri — dav1d yöntemi
//! (`src/x86/looprestoration_avx512.asm:504-1219`).
//!
//! Eski yapıya göre farklar:
//! - Kutu toplamları 16 bit (`sum`) ve 32 bit (`sumsq`) satır tamponlarındadır;
//!   32 piksel / adım (eskiden 16 `i32` şeridi).
//! - `a`/`b` çifti tek `dword`ta paketlidir: düşük 12 bit `x`, üst 20 bit
//!   `(x·b·one_by_x + 2¹¹ + 2¹⁵) >> 12` (2¹⁵ terimi komşu toplamlarında
//!   yuvarlama sabitini ağırlık toplamıyla birlikte verir). Komşu
//!   ağırlıklandırma tek `dword` toplamıyla yapılır; ağırlık toplamı 16'yı
//!   aşan toplamlar önce ikiye bölünür.
//! - Kaynak satır `pad` tamponuna kopyalanmaz (yazma→yükleme iletim hatası);
//!   iç parçalar doğrudan satırdan okunur, yalnız sol/sağ kenar parçaları
//!   maskeli yükleme ve `vpermb` ile kurulur.
//!
//! `vpdpwssds`: bölünmeyen çarpım-toplam (bkz. [`super::lr_avx512_wiener`]). En büyük
//! toplam `25·25·255²` < 2²⁶, doygunluğa ulaşılmaz.
//!
//! Bellek güvenliği: tüm yükleme/saklamalar `mem` sarmalayıcılarıyla yapılır;
//! `lr_sozlesmesi` dışındaki girdi bu çekirdeklere hiç ulaşmaz.

#![forbid(unsafe_code)]
#![allow(clippy::too_many_arguments, clippy::needless_range_loop)]

use core::arch::x86_64::{
    __m256i, __m512i, _mm256_extracti128_si256, _mm512_add_epi16, _mm512_add_epi32,
    _mm512_adds_epu16, _mm512_and_si512, _mm512_andnot_si512, _mm512_castsi256_si512,
    _mm512_castsi512_si256, _mm512_cvtepu8_epi16, _mm512_cvtepu8_epi32, _mm512_cvtsepi32_epi16,
    _mm512_cvtusepi16_epi8, _mm512_dpwssds_epi32, _mm512_inserti64x4, _mm512_madd_epi16,
    _mm512_mask_alignr_epi8, _mm512_mask_blend_epi8, _mm512_max_epi16, _mm512_movepi8_mask,
    _mm512_mullo_epi16, _mm512_mullo_epi32, _mm512_permutex2var_epi8, _mm512_permutex2var_epi32,
    _mm512_permutexvar_epi8, _mm512_set1_epi8, _mm512_set1_epi32, _mm512_setzero_si512,
    _mm512_slli_epi32, _mm512_srai_epi16, _mm512_srai_epi32, _mm512_srli_epi32, _mm512_sub_epi32,
    _mm512_ternarylogic_epi32, _mm512_unpackhi_epi16, _mm512_unpacklo_epi16,
};

use crate::dsp::lr::LrEdgeFlags;
use crate::dsp::x86::lr_sse2::{LrCtx, RowRef};
use crate::dsp::x86::mem;

/// 32 piksellik yığın sayısı (`w ≤ 384` için `w + 2 ≤ 386 ≤ 13·32`).
pub(crate) const NCH: usize = 13;
/// Sütun tamponu uzunluğu.
pub(crate) const COLS: usize = NCH * 32;
/// Paketli `a|b` satırı: komşu (`+2`) yüklemeleri için 32 öğe pay.
pub(crate) const ABL: usize = COLS + 32;

/// `N` satırlık yatay kutu toplamı halkası: `s` = 16 bit toplam (doğal sıra),
/// `q` = 32 bit kareler toplamı (her 32 sütunluk yığında önce `punpcklwd`
/// yarısı, sonra `punpckhwd` yarısı: şerit içi serpiştirilmiş sıra).
pub(crate) struct Sums<const N: usize> {
    pub(crate) s: [S16; N],
    pub(crate) q: [S32; N],
}

/// 64 bayta hizalı satırlar: 64 baytlık yükleme/saklamalar önbellek çizgisi bölmez
/// (çizgi bölen saklamadan yükleme iletimi başarısız olur).
#[repr(align(64))]
#[derive(Clone, Copy)]
pub(crate) struct S16(pub(crate) [i16; COLS]);
#[repr(align(64))]
#[derive(Clone, Copy)]
pub(crate) struct S32(pub(crate) [i32; COLS]);
#[repr(align(64))]
#[derive(Clone, Copy)]
pub(crate) struct A32(pub(crate) [i32; ABL]);

impl<const N: usize> Sums<N> {
    #[inline(always)]
    pub(crate) const fn new() -> Self {
        Self {
            s: [S16([0; COLS]); N],
            q: [S32([0; COLS]); N],
        }
    }
}

/// `N` satırlık paketli `a|b` halkası (doğal sütun sırası; sütun `c = x + 1`).
pub(crate) struct Ab<const N: usize> {
    pub(crate) p: [A32; N],
}

impl<const N: usize> Ab<N> {
    #[inline(always)]
    pub(crate) const fn new() -> Self {
        Self {
            p: [A32([0; ABL]); N],
        }
    }
}

/// Kaynak satırın yatay görünümü: `s[lead + x]` = piksel `x` (`lead` kadar
/// sol komşu `s` içinde). `lead = 0` ise sol komşular `ext` baytlarındadır.
#[derive(Clone, Copy)]
pub(crate) struct Row8<'a> {
    pub(crate) s: &'a [u8],
    pub(crate) lead: usize,
    pub(crate) ext: u32,
    pub(crate) plast: u8,
}

/// `row` için [`Row8`] kurar (`R` = sol/sağ erişim: 3×3 için 2, diğerleri 3).
#[inline(always)]
pub(crate) fn row8<'a, const R: usize>(c: &LrCtx<'a>, dst: &'a [u8], row: RowRef) -> Row8<'a> {
    row8_at::<R>(c, dst, row, 0)
}

/// [`row8`]; `dst`, tam hedef diliminin `dst_taban`. baytından başlayan alt
/// dilimdir (`Main(r)` satırı `r·stride − dst_taban` ofsetindedir).
#[inline(always)]
pub(crate) fn row8_at<'a, const R: usize>(
    c: &LrCtx<'a>,
    dst: &'a [u8],
    row: RowRef,
    dst_taban: usize,
) -> Row8<'a> {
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
            let s = &dst[base..base + w + rreach];
            let ext = if have_left {
                let l = r * 4 + 4 - R;
                let mut b = [0u8; 4];
                b[..R].copy_from_slice(&c.left[l..l + R]);
                u32::from_le_bytes(b)
            } else {
                u32::from_le_bytes([s[0], s[0], s[0], 0])
            };
            Row8 {
                s,
                lead: 0,
                ext,
                plast: s[w - 1],
            }
        }
        RowRef::Lpf(k) => {
            let base = k * c.lpf_stride + c.lpf_x;
            let lead = if have_left { R } else { 0 };
            let s = &c.lpf[base - lead..base + w + rreach];
            let ext = u32::from_le_bytes([s[0], s[0], s[0], 0]);
            Row8 {
                s,
                lead,
                ext,
                plast: s[lead + w - 1],
            }
        }
    }
}

/// Yığın `k` için 64 baytlık pencere: bayt `i` = piksel `32·k − R + i`
/// (sol komşular `ext`, sağ taraf `plast`).
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
#[inline]
pub(crate) fn pencere64<const R: usize>(row: &Row8<'_>, k: usize) -> __m512i {
    let s = row.s;
    if row.lead == R || k > 0 {
        let off = 32 * k + row.lead - R;
        if off + 64 <= s.len() {
            return mem::load_u8x64(mem::chunk::<u8, 64>(s, off));
        }
        mem::load_u8x64_fill(s, off, _mm512_set1_epi8(row.plast as i8))
    } else {
        let v0 = mem::load_u8x64_fill(s, 0, _mm512_set1_epi8(row.plast as i8));
        let kay = mem::load_u8x64(if R == 3 { &KAYDIR3 } else { &KAYDIR2 });
        _mm512_permutex2var_epi8(v0, kay, _mm512_set1_epi32(row.ext as i32))
    }
}

/// `vpermt2b` dizini: bayt `j < R` ← ikinci kaynağın `j`. baytı (sol komşular),
/// aksi hâlde birinci kaynağın `j − R`. baytı.
static KAYDIR2: [u8; 64] = kaydir_tablosu(2);
pub(crate) static KAYDIR3: [u8; 64] = kaydir_tablosu(3);

const fn kaydir_tablosu(r: usize) -> [u8; 64] {
    let mut t = [0u8; 64];
    let mut j = 0;
    while j < 64 {
        t[j] = if j < r { (64 + j) as u8 } else { (j - r) as u8 };
        j += 1;
    }
    t
}

/// `vpermb` dizinleri: `KAYDIR_J[j][i] = min(i + j, 63)`.
pub(crate) static KAY_J: [[u8; 64]; 5] = {
    let mut t = [[0u8; 64]; 5];
    let mut j = 0;
    while j < 5 {
        let mut i = 0;
        while i < 64 {
            let v = i + j;
            t[j][i] = if v > 63 { 63 } else { v as u8 };
            i += 1;
        }
        j += 1;
    }
    t
};

/// Paketli (`lo`, `hi`) dword yarılarını doğal sütun sırasına dizen `vpermt2d`
/// dizinleri (`lo`: `punpcklwd` yarısı, `hi`: `punpckhwd` yarısı).
pub(crate) static DOGAL: [[i32; 16]; 2] = [
    [0, 1, 2, 3, 16, 17, 18, 19, 4, 5, 6, 7, 20, 21, 22, 23],
    [8, 9, 10, 11, 24, 25, 26, 27, 12, 13, 14, 15, 28, 29, 30, 31],
];

/// Yığın `k` için beş kaymış sözcük vektörü: `t[j][i]` = piksel
/// `32·k − R + j + i` (`j = 0 .. 2R − 2` geçerli). Sınır dışı pikseller:
/// sol → `ext`, sağ → `plast`.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
#[inline]
pub(crate) fn taps8<const R: usize>(row: &Row8<'_>, k: usize) -> [__m512i; 5] {
    let s = row.s;
    let q = 32 * k;
    let plast = _mm512_set1_epi8(row.plast as i8);
    let v: __m512i = if row.lead == R || k > 0 {
        let off = q + row.lead - R;
        if off + 36 <= s.len() {
            let win = mem::chunk::<u8, 36>(s, off);
            let ld = |j: usize| -> __m512i {
                _mm512_cvtepu8_epi16(mem::load_u8x32(mem::chunk::<u8, 32>(win, j)))
            };
            return [ld(0), ld(1), ld(2), ld(3), ld(4)];
        }
        mem::load_u8x64_fill(s, off, plast)
    } else {
        let v0 = mem::load_u8x64_fill(s, 0, plast);
        let kay = mem::load_u8x64(if R == 3 { &KAYDIR3 } else { &KAYDIR2 });
        _mm512_permutex2var_epi8(v0, kay, _mm512_set1_epi32(row.ext as i32))
    };
    let sh = |j: usize| -> __m512i {
        let idx = mem::load_u8x64(&KAY_J[j]);
        _mm512_cvtepu8_epi16(_mm512_castsi512_si256(_mm512_permutexvar_epi8(idx, v)))
    };
    [
        _mm512_cvtepu8_epi16(_mm512_castsi512_si256(v)),
        sh(1),
        sh(2),
        sh(3),
        sh(4),
    ]
}

/// 3'lü kutu toplamı (`a + b + c`) ve kareler toplamı (`a² + b² + c²`; ikinci
/// çıktı çifti `punpcklwd` / `punpckhwd` şerit sırasındadır).
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
#[inline]
pub(crate) fn box3_h(a: __m512i, b: __m512i, c: __m512i) -> (__m512i, __m512i, __m512i) {
    let z = _mm512_setzero_si512();
    let s = _mm512_add_epi16(_mm512_add_epi16(a, b), c);
    let m = _mm512_mullo_epi16(b, b);
    let ac_lo = _mm512_unpacklo_epi16(a, c);
    let ac_hi = _mm512_unpackhi_epi16(a, c);
    let q_lo = _mm512_dpwssds_epi32(_mm512_unpacklo_epi16(m, z), ac_lo, ac_lo);
    let q_hi = _mm512_dpwssds_epi32(_mm512_unpackhi_epi16(m, z), ac_hi, ac_hi);
    (s, q_lo, q_hi)
}

/// Satırı `Sums` halkasının `r`. yuvasına yazar (3×3 çekirdeği).
#[allow(unused_macros)]
macro_rules! h3_satir_m {
    ($sums:expr, $r:expr, $row:expr, $w:expr $(,)?) => {{
        #[allow(unused_imports)]
        use ::core::arch::x86_64::*;
        #[allow(unused_imports)]
        use $crate::dsp::x86::lr_avx512_sgr::*;
        #[allow(unused_imports)]
        use $crate::dsp::x86::mem;
        let (sums, r, row, w) = ($sums, $r, $row, $w);

        let nch = (w + 2).div_ceil(32);
        let (sr, qr) = (&mut sums.s[r].0, &mut sums.q[r].0);
        for k in 0..nch {
            let t = taps8::<2>(row, k);
            let (s, q_lo, q_hi) = box3_h(t[0], t[1], t[2]);
            mem::store_i16x32(mem::chunk_mut::<i16, 32>(sr, 32 * k), s);
            mem::store_i32x16(mem::chunk_mut::<i32, 16>(qr, 32 * k), q_lo);
            mem::store_i32x16(mem::chunk_mut::<i32, 16>(qr, 32 * k + 16), q_hi);
        }
    }};
}
#[allow(unused_imports)]
pub(crate) use h3_satir_m;

/// 5'li kutu toplamı: (`s`, `q_lo`, `q_hi`).
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
#[inline]
pub(crate) fn box5_h(t: &[__m512i; 5]) -> (__m512i, __m512i, __m512i) {
    let z = _mm512_setzero_si512();
    let s = _mm512_add_epi16(
        _mm512_add_epi16(_mm512_add_epi16(t[0], t[1]), _mm512_add_epi16(t[2], t[3])),
        t[4],
    );
    let m = _mm512_mullo_epi16(t[2], t[2]);
    let a_lo = _mm512_unpacklo_epi16(t[0], t[4]);
    let a_hi = _mm512_unpackhi_epi16(t[0], t[4]);
    let b_lo = _mm512_unpacklo_epi16(t[1], t[3]);
    let b_hi = _mm512_unpackhi_epi16(t[1], t[3]);
    let q_lo = _mm512_dpwssds_epi32(
        _mm512_dpwssds_epi32(_mm512_unpacklo_epi16(m, z), a_lo, a_lo),
        b_lo,
        b_lo,
    );
    let q_hi = _mm512_dpwssds_epi32(
        _mm512_dpwssds_epi32(_mm512_unpackhi_epi16(m, z), a_hi, a_hi),
        b_hi,
        b_hi,
    );
    (s, q_lo, q_hi)
}

#[allow(unused_macros)]
macro_rules! h5_satir_m {
    ($sums:expr, $r:expr, $row:expr, $w:expr $(,)?) => {{
        #[allow(unused_imports)]
        use ::core::arch::x86_64::*;
        #[allow(unused_imports)]
        use $crate::dsp::x86::lr_avx512_sgr::*;
        #[allow(unused_imports)]
        use $crate::dsp::x86::mem;
        let (sums, r, row, w) = ($sums, $r, $row, $w);

        let nch = (w + 2).div_ceil(32);
        let (sr, qr) = (&mut sums.s[r].0, &mut sums.q[r].0);
        for k in 0..nch {
            let t = taps8::<3>(row, k);
            let (s, q_lo, q_hi) = box5_h(&t);
            mem::store_i16x32(mem::chunk_mut::<i16, 32>(sr, 32 * k), s);
            mem::store_i32x16(mem::chunk_mut::<i32, 16>(qr, 32 * k), q_lo);
            mem::store_i32x16(mem::chunk_mut::<i32, 16>(qr, 32 * k + 16), q_hi);
        }
    }};
}
#[allow(unused_imports)]
pub(crate) use h5_satir_m;

/// Karma: tek geçişte hem 3×3 hem 5×5 yatay toplamları.
#[allow(unused_macros)]
macro_rules! h35_satir_m {
    ($s3:expr, $r3:expr, $s5:expr, $r5:expr, $row:expr, $w:expr $(,)?) => {{
        #[allow(unused_imports)]
        use ::core::arch::x86_64::*;
        #[allow(unused_imports)]
        use $crate::dsp::x86::lr_avx512_sgr::*;
        #[allow(unused_imports)]
        use $crate::dsp::x86::mem;
        let (s3, r3, s5, r5, row, w) = ($s3, $r3, $s5, $r5, $row, $w);

        let nch = (w + 2).div_ceil(32);
        let z = _mm512_setzero_si512();
        for k in 0..nch {
            let t = taps8::<3>(row, k);
            let sum3 = _mm512_add_epi16(_mm512_add_epi16(t[1], t[2]), t[3]);
            let sum5 = _mm512_add_epi16(sum3, _mm512_add_epi16(t[0], t[4]));
            let m = _mm512_mullo_epi16(t[2], t[2]);
            let a13_lo = _mm512_unpacklo_epi16(t[1], t[3]);
            let a13_hi = _mm512_unpackhi_epi16(t[1], t[3]);
            let a04_lo = _mm512_unpacklo_epi16(t[0], t[4]);
            let a04_hi = _mm512_unpackhi_epi16(t[0], t[4]);
            let q3_lo = _mm512_dpwssds_epi32(_mm512_unpacklo_epi16(m, z), a13_lo, a13_lo);
            let q3_hi = _mm512_dpwssds_epi32(_mm512_unpackhi_epi16(m, z), a13_hi, a13_hi);
            let q5_lo = _mm512_dpwssds_epi32(q3_lo, a04_lo, a04_lo);
            let q5_hi = _mm512_dpwssds_epi32(q3_hi, a04_hi, a04_hi);
            mem::store_i16x32(mem::chunk_mut::<i16, 32>(&mut s3.s[r3].0, 32 * k), sum3);
            mem::store_i32x16(mem::chunk_mut::<i32, 16>(&mut s3.q[r3].0, 32 * k), q3_lo);
            mem::store_i32x16(
                mem::chunk_mut::<i32, 16>(&mut s3.q[r3].0, 32 * k + 16),
                q3_hi,
            );
            mem::store_i16x32(mem::chunk_mut::<i16, 32>(&mut s5.s[r5].0, 32 * k), sum5);
            mem::store_i32x16(mem::chunk_mut::<i32, 16>(&mut s5.q[r5].0, 32 * k), q5_lo);
            mem::store_i32x16(
                mem::chunk_mut::<i32, 16>(&mut s5.q[r5].0, 32 * k + 16),
                q5_hi,
            );
        }
    }};
}
#[allow(unused_imports)]
pub(crate) use h35_satir_m;

/// `SGR_X_BY_X` tablosu dört 64 baytlık yazmaçta.
pub(crate) struct XByX {
    t: [__m512i; 4],
}

impl XByX {
    #[inline(always)]
    pub(crate) fn t(&self, i: usize) -> __m512i {
        self.t[i]
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
    #[inline]
    pub(crate) fn yukle() -> Self {
        let tab = &crate::dsp::lr_tables::SGR_X_BY_X;
        Self {
            t: [
                mem::load_u8x64(mem::chunk::<u8, 64>(tab, 0)),
                mem::load_u8x64(mem::chunk::<u8, 64>(tab, 64)),
                mem::load_u8x64(mem::chunk::<u8, 64>(tab, 128)),
                mem::load_u8x64(mem::chunk::<u8, 64>(tab, 192)),
            ],
        }
    }
}

/// dav1d `.hv` ab hesabı: `b` = kutu toplamı (16 bit sözcükler), `q_lo`/`q_hi` =
/// kareler toplamı (`punpcklwd`/`punpckhwd` şerit sırası), `nsv` = `−s` (dword).
/// `p·s` değerinin üst 16 biti iki yarıdan tek sözcük vektöründe birleştirilir
/// (`vpalignr`), `paddusw` + `psraw` ile `min(z, 255) − 256` elde edilir; `x`
/// tablodan okunup `a | b' << 12` olarak paketlenir. `BHI` = `b` sözcüğü dword'ün
/// üst yarısındadır (3×3: `b·455`), aksi hâlde alt yarısındadır (5×5: `b·164`).
/// Çıktı: doğal sütun sırasında `[0..16)` ve `[16..32)` paketli dword'ler.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
#[inline]
pub(crate) fn ab_paketle2<const N: i32, const BHI: bool>(
    b: __m512i,
    q_lo: __m512i,
    q_hi: __m512i,
    nsv: __m512i,
    tab: &XByX,
) -> (__m512i, __m512i) {
    let z = _mm512_setzero_si512();
    let (b_lo, b_hi) = if BHI {
        (_mm512_unpacklo_epi16(z, b), _mm512_unpackhi_epi16(z, b))
    } else {
        (_mm512_unpacklo_epi16(b, z), _mm512_unpackhi_epi16(b, z))
    };
    let nn = _mm512_set1_epi32(-N);
    let ps_lo = _mm512_mullo_epi32(
        _mm512_dpwssds_epi32(_mm512_mullo_epi32(q_lo, nn), b_lo, b_lo),
        nsv,
    );
    let ps_hi = _mm512_mullo_epi32(
        _mm512_dpwssds_epi32(_mm512_mullo_epi32(q_hi, nn), b_hi, b_hi),
        nsv,
    );
    let m = _mm512_mask_alignr_epi8::<2>(ps_hi, 0x3333_3333_3333_3333, ps_lo, ps_lo);
    let idx = _mm512_srai_epi16::<4>(_mm512_adds_epu16(
        m,
        _mm512_set1_epi32(61448 | (61448 << 16)),
    ));
    let lo = _mm512_permutex2var_epi8(tab.t[0], idx, tab.t[1]);
    let hi = _mm512_permutex2var_epi8(tab.t[2], idx, tab.t[3]);
    let xb = _mm512_mask_blend_epi8(_mm512_movepi8_mask(idx), lo, hi);
    let mask = _mm512_set1_epi32(-4096);
    let x_lo = _mm512_andnot_si512(mask, xb);
    let x_hi = _mm512_srli_epi32::<16>(xb);
    let obx = _mm512_set1_epi32((455 << 16) | 164);
    let rnd = _mm512_set1_epi32(34816);
    let t_lo = _mm512_add_epi32(_mm512_mullo_epi32(_mm512_madd_epi16(b_lo, obx), x_lo), rnd);
    let t_hi = _mm512_add_epi32(_mm512_mullo_epi32(_mm512_madd_epi16(b_hi, obx), x_hi), rnd);
    let p_lo = _mm512_ternarylogic_epi32::<0xd8>(x_lo, t_lo, mask);
    let p_hi = _mm512_ternarylogic_epi32::<0xd8>(x_hi, t_hi, mask);
    let i0 = mem::load_i32x16(&DOGAL[0]);
    let i1 = mem::load_i32x16(&DOGAL[1]);
    (
        _mm512_permutex2var_epi32(p_lo, i0, p_hi),
        _mm512_permutex2var_epi32(p_lo, i1, p_hi),
    )
}

/// Üç satırlık dikey toplam + `a|b` (3×3 çekirdeği). `sp` halka dizinleridir;
/// çağrı sonunda bir kaydırılır.
#[allow(unused_macros)]
macro_rules! vert3_m {
    ($sums:expr, $sp:expr, $ab:expr, $out:expr, $w:expr, $s:expr $(,)?) => {{
        #[allow(unused_imports)]
        use ::core::arch::x86_64::*;
        #[allow(unused_imports)]
        use $crate::dsp::x86::lr_avx512_sgr::*;
        #[allow(unused_imports)]
        use $crate::dsp::x86::mem;
        let (sums, sp, ab, out, w, s) = ($sums, $sp, $ab, $out, $w, $s);

        let tab = XByX::yukle();
        let nsv = _mm512_set1_epi32((s as i32).wrapping_neg());
        let nch = (w + 2).div_ceil(32);
        let o = &mut ab.p[out].0;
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
            let (n0, n1) = ab_paketle2::<9, true>(b, q_lo, q_hi, nsv, &tab);
            mem::store_i32x16(mem::chunk_mut::<i32, 16>(o, x), n0);
            mem::store_i32x16(mem::chunk_mut::<i32, 16>(o, x + 16), n1);
        }
        sp.rotate_left(1);
    }};
}
#[allow(unused_imports)]
pub(crate) use vert3_m;

/// Beş satırlık dikey toplam + `a|b` (5×5 çekirdeği); `sp` iki kaydırılır.
#[allow(unused_macros)]
macro_rules! vert5_m {
    ($sums:expr, $sp:expr, $ab:expr, $out:expr, $w:expr, $s:expr $(,)?) => {{
        #[allow(unused_imports)]
        use ::core::arch::x86_64::*;
        #[allow(unused_imports)]
        use $crate::dsp::x86::lr_avx512_sgr::*;
        #[allow(unused_imports)]
        use $crate::dsp::x86::mem;
        let (sums, sp, ab, out, w, s) = ($sums, $sp, $ab, $out, $w, $s);

        let tab = XByX::yukle();
        let nsv = _mm512_set1_epi32((s as i32).wrapping_neg());
        let nch = (w + 2).div_ceil(32);
        let o = &mut ab.p[out].0;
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
            let (n0, n1) = ab_paketle2::<25, false>(b, q_lo, q_hi, nsv, &tab);
            mem::store_i32x16(mem::chunk_mut::<i32, 16>(o, x), n0);
            mem::store_i32x16(mem::chunk_mut::<i32, 16>(o, x + 16), n1);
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
pub(crate) fn ld16<const J: usize>(w: &[i32; 34]) -> __m512i {
    mem::load_i32x16(mem::chunk::<i32, 16>(w, J))
}

/// 5×5 satır başına 565 ağırlığı (`5·S + orta`): `(a, b)` ayrık alanlar.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
#[inline]
pub(crate) fn ab565<const O: usize, const O1: usize, const O2: usize>(
    w: &[i32; 34],
) -> (__m512i, __m512i) {
    let (a, c, e) = (ld16::<O>(w), ld16::<O1>(w), ld16::<O2>(w));
    let s = _mm512_add_epi32(_mm512_add_epi32(a, c), e);
    let p = _mm512_add_epi32(_mm512_add_epi32(_mm512_slli_epi32::<2>(s), s), c);
    (
        _mm512_and_si512(p, _mm512_set1_epi32(0xfff)),
        _mm512_srli_epi32::<12>(p),
    )
}

/// 32 kaynak pikseli: (`words` doğal sözcükler, `dw_lo`/`dw_hi` 16'şar dword).
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
#[inline]
pub(crate) fn kaynak32(dst: &[u8], off: usize, n: usize) -> (__m512i, __m512i, __m512i) {
    let px: __m256i = if n >= 32 {
        mem::load_u8x32(mem::chunk::<u8, 32>(dst, off))
    } else {
        _mm512_castsi512_si256(mem::load_u8_kn(&dst[off..], n))
    };
    (
        _mm512_cvtepu8_epi16(px),
        _mm512_cvtepu8_epi32(_mm256_extracti128_si256::<0>(px)),
        _mm512_cvtepu8_epi32(_mm256_extracti128_si256::<1>(px)),
    )
}

/// `(B − A·src) >> SH`, `i16`'ya doyurulmuş, iki yarı tek sözcük vektöründe.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
#[inline]
pub(crate) fn sureklilik<const SH: u32>(
    a0: __m512i,
    b0: __m512i,
    a1: __m512i,
    b1: __m512i,
    s0: __m512i,
    s1: __m512i,
) -> __m512i {
    let v0 = _mm512_srai_epi32::<SH>(_mm512_sub_epi32(b0, _mm512_madd_epi16(a0, s0)));
    let v1 = _mm512_srai_epi32::<SH>(_mm512_sub_epi32(b1, _mm512_madd_epi16(a1, s1)));
    _mm512_inserti64x4::<1>(
        _mm512_castsi256_si512(_mm512_cvtsepi32_epi16(v0)),
        _mm512_cvtsepi32_epi16(v1),
    )
}

/// `dst + v` sözcüklerini `[0, 255]`'e kırpıp 32 bayt olarak yazar.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
#[inline]
pub(crate) fn yaz32(dst: &mut [u8], off: usize, n: usize, srcw: __m512i, v: __m512i) {
    let d = _mm512_max_epi16(_mm512_add_epi16(srcw, v), _mm512_setzero_si512());
    let o = _mm512_cvtusepi16_epi8(d);
    if n >= 32 {
        mem::store_u8x32(mem::chunk_mut::<u8, 32>(dst, off), o);
    } else {
        mem::store_u8x32_kn(&mut dst[off..], o, n);
    }
}

/// 3×3 komşu ağırlıklandırmasının satırlar arası durumu (dav1d `.n`): `a222` =
/// geçerli satırın `222` ağırlıklı `a|b` toplamı, `a343[cur]` = bir önceki
/// satırın `343` toplamı. Sütun `x` dizin `x`tedir (`a|b` satırı dizin `x + 1`
/// merkezlidir; komşu pencere `x .. x + 2`).
pub(crate) struct Nb3 {
    pub(crate) a222: A32,
    pub(crate) a343: [A32; 2],
}

impl Nb3 {
    #[inline(always)]
    pub(crate) const fn new() -> Self {
        Self {
            a222: A32([0; ABL]),
            a343: [A32([0; ABL]); 2],
        }
    }
}

/// `(222, 343)` = `(2S, 4·2S − (x0 + x2))` üç komşunun paketli toplamından.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
#[inline]
pub(crate) fn n222_343<const O: usize, const O1: usize, const O2: usize>(
    w: &[i32; 34],
) -> (__m512i, __m512i) {
    let (x0, x1, x2) = (ld16::<O>(w), ld16::<O1>(w), ld16::<O2>(w));
    let e = _mm512_add_epi32(x0, x2);
    let s = _mm512_add_epi32(e, x1);
    let n222 = _mm512_add_epi32(s, s);
    let n343 = _mm512_sub_epi32(_mm512_add_epi32(n222, n222), e);
    (n222, n343)
}

/// İlk iki `a|b` satırından (`ab[-1]`, `ab[0]`) başlangıç durumu: `a343[0]` =
/// `343(ab[-1])`, `a343[1]` = `343(ab[0])`, `a222` = `222(ab[0])`.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
#[inline]
pub(crate) fn prep3(nb: &mut Nb3, abm: &A32, ab0: &A32, w: usize) {
    let mut x = 0usize;
    while x < w {
        let (wm, w0) = (
            mem::chunk::<i32, 34>(&abm.0, x),
            mem::chunk::<i32, 34>(&ab0.0, x),
        );
        let (_, m_lo) = n222_343::<0, 1, 2>(wm);
        let (_, m_hi) = n222_343::<16, 17, 18>(wm);
        let (d_lo, e_lo) = n222_343::<0, 1, 2>(w0);
        let (d_hi, e_hi) = n222_343::<16, 17, 18>(w0);
        mem::store_i32x16(mem::chunk_mut::<i32, 16>(&mut nb.a343[0].0, x), m_lo);
        mem::store_i32x16(mem::chunk_mut::<i32, 16>(&mut nb.a343[0].0, x + 16), m_hi);
        mem::store_i32x16(mem::chunk_mut::<i32, 16>(&mut nb.a343[1].0, x), e_lo);
        mem::store_i32x16(mem::chunk_mut::<i32, 16>(&mut nb.a343[1].0, x + 16), e_hi);
        mem::store_i32x16(mem::chunk_mut::<i32, 16>(&mut nb.a222.0, x), d_lo);
        mem::store_i32x16(mem::chunk_mut::<i32, 16>(&mut nb.a222.0, x + 16), d_hi);
        x += 32;
    }
}

#[allow(unused_macros)]
macro_rules! fin3n_m {
    ($dst:expr, $row_off:expr, $nb:expr, $cur:expr, $abn:expr, $w:expr, $w1:expr $(,)?) => {{
        #[allow(unused_imports)]
        use ::core::arch::x86_64::*;
        #[allow(unused_imports)]
        use $crate::dsp::x86::lr_avx512_sgr::*;
        #[allow(unused_imports)]
        use $crate::dsp::x86::mem;
        let (dst, row_off, nb, cur, abn, w, w1) = ($dst, $row_off, $nb, $cur, $abn, $w, $w1);

        let wv = _mm512_set1_epi16((w1 << 4) as i16);
        let m = _mm512_set1_epi32(0xfff);
        let mut x = 0usize;
        while x + 32 <= w {
            let n: usize = 32;
            let win = mem::chunk::<i32, 34>(&abn.0, x);
            // yarı 0: sütun x..x+16, yarı 1: x+16..x+32
            let (n222_0, n343_0) = n222_343::<0, 1, 2>(win);
            let (n222_1, n343_1) = n222_343::<16, 17, 18>(win);
            let o222_0 = mem::load_i32x16(mem::chunk::<i32, 16>(&nb.a222.0, x));
            let o222_1 = mem::load_i32x16(mem::chunk::<i32, 16>(&nb.a222.0, x + 16));
            let o343_0 = mem::load_i32x16(mem::chunk::<i32, 16>(&nb.a343[cur].0, x));
            let o343_1 = mem::load_i32x16(mem::chunk::<i32, 16>(&nb.a343[cur].0, x + 16));
            mem::store_i32x16(mem::chunk_mut::<i32, 16>(&mut nb.a222.0, x), n222_0);
            mem::store_i32x16(mem::chunk_mut::<i32, 16>(&mut nb.a222.0, x + 16), n222_1);
            mem::store_i32x16(mem::chunk_mut::<i32, 16>(&mut nb.a343[cur].0, x), n343_0);
            mem::store_i32x16(
                mem::chunk_mut::<i32, 16>(&mut nb.a343[cur].0, x + 16),
                n343_1,
            );
            let comb = |o222: __m512i, o343: __m512i, n343: __m512i| {
                let m0 = _mm512_add_epi32(o222, o343);
                let m2 = _mm512_add_epi32(o222, n343);
                (
                    _mm512_add_epi32(_mm512_and_si512(m0, m), _mm512_and_si512(m2, m)),
                    _mm512_add_epi32(_mm512_srli_epi32::<12>(m0), _mm512_srli_epi32::<12>(m2)),
                )
            };
            let (a0, b0) = comb(o222_0, o343_0, n343_0);
            let (a1, b1) = comb(o222_1, o343_1, n343_1);
            let (srcw, s0, s1) = kaynak32(dst, row_off + x, n);
            let t = sureklilik::<9>(a0, b0, a1, b1, s0, s1);
            let v = _mm512_mulhrs_epi16(t, wv);
            yaz32(dst, row_off + x, n, srcw, v);
            x += 32;
        }
        if x < w {
            let n: usize = w - x;
            let win = mem::chunk::<i32, 34>(&abn.0, x);
            // yarı 0: sütun x..x+16, yarı 1: x+16..x+32
            let (n222_0, n343_0) = n222_343::<0, 1, 2>(win);
            let (n222_1, n343_1) = n222_343::<16, 17, 18>(win);
            let o222_0 = mem::load_i32x16(mem::chunk::<i32, 16>(&nb.a222.0, x));
            let o222_1 = mem::load_i32x16(mem::chunk::<i32, 16>(&nb.a222.0, x + 16));
            let o343_0 = mem::load_i32x16(mem::chunk::<i32, 16>(&nb.a343[cur].0, x));
            let o343_1 = mem::load_i32x16(mem::chunk::<i32, 16>(&nb.a343[cur].0, x + 16));
            mem::store_i32x16(mem::chunk_mut::<i32, 16>(&mut nb.a222.0, x), n222_0);
            mem::store_i32x16(mem::chunk_mut::<i32, 16>(&mut nb.a222.0, x + 16), n222_1);
            mem::store_i32x16(mem::chunk_mut::<i32, 16>(&mut nb.a343[cur].0, x), n343_0);
            mem::store_i32x16(
                mem::chunk_mut::<i32, 16>(&mut nb.a343[cur].0, x + 16),
                n343_1,
            );
            let comb = |o222: __m512i, o343: __m512i, n343: __m512i| {
                let m0 = _mm512_add_epi32(o222, o343);
                let m2 = _mm512_add_epi32(o222, n343);
                (
                    _mm512_add_epi32(_mm512_and_si512(m0, m), _mm512_and_si512(m2, m)),
                    _mm512_add_epi32(_mm512_srli_epi32::<12>(m0), _mm512_srli_epi32::<12>(m2)),
                )
            };
            let (a0, b0) = comb(o222_0, o343_0, n343_0);
            let (a1, b1) = comb(o222_1, o343_1, n343_1);
            let (srcw, s0, s1) = kaynak32(dst, row_off + x, n);
            let t = sureklilik::<9>(a0, b0, a1, b1, s0, s1);
            let v = _mm512_mulhrs_epi16(t, wv);
            yaz32(dst, row_off + x, n, srcw, v);
        }
    }};
}
#[allow(unused_imports)]
pub(crate) use fin3n_m;

/// Yeni `a|b` satırı `abn` (= `ab[y+1]`) ile çıktı satırı `y`; durumu günceller
/// (`a222` ← `222(ab[y+1])`, `a343[cur]` ← `343(ab[y+1])`). Çağıran sonra `cur`u çevirir.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
#[inline]
pub(crate) fn fin3n(
    dst: &mut [u8],
    row_off: usize,
    nb: &mut Nb3,
    cur: usize,
    abn: &A32,
    w: usize,
    w1: i32,
) {
    fin3n_m!(dst, row_off, nb, cur, abn, w, w1)
}

/// 5×5 komşu ağırlıklandırmasının satırlar arası durumu (dav1d `.n0/.n1`):
/// bir önceki `a|b` satırının `565` toplamı, `a` ve `b` ayrı (sütun `x` dizin `x`).
pub(crate) struct Nb5 {
    pub(crate) a: A32,
    pub(crate) b: A32,
}

impl Nb5 {
    #[inline(always)]
    pub(crate) const fn new() -> Self {
        Self {
            a: A32([0; ABL]),
            b: A32([0; ABL]),
        }
    }
}

/// 8 bpc SGR çalışma alanı: üç çekirdeğin (5×5, 3×3, karma) yığın dizilerinin birleşimi.
/// `std` kipinde iş parçacığı başına bir kez ayrılır ve çağrılar arasında **kirli** yeniden
/// kullanılır: her çekirdek okuduğu her sütunu önce yazar (zehirleme testi), bu yüzden çağrı
/// başına ~28 KB sıfırlama yoktur. `no_std` kipinde çağrı başına yığında sıfırlanır.
pub(crate) struct SgrAra {
    pub(crate) sums5: Sums<5>,
    pub(crate) sums3: Sums<3>,
    pub(crate) ab5: Ab<2>,
    pub(crate) ab3: Ab<2>,
    pub(crate) nb5: Nb5,
    pub(crate) nb3: Nb3,
}

impl SgrAra {
    pub(crate) const fn new() -> Self {
        Self {
            sums5: Sums::<5>::new(),
            sums3: Sums::<3>::new(),
            ab5: Ab::<2>::new(),
            ab3: Ab::<2>::new(),
            nb5: Nb5::new(),
            nb3: Nb3::new(),
        }
    }
}

/// Test: sıfırdan farklıysa her çağrıda çalışma alanı bu bayt desenine zehirlenir.
#[cfg(all(test, feature = "std"))]
pub(crate) static SGR_ARA_ZEHIR: core::sync::atomic::AtomicU8 =
    core::sync::atomic::AtomicU8::new(0);

#[cfg(all(test, feature = "std"))]
impl SgrAra {
    fn zehirle(&mut self, b: u8) {
        let w16 = i16::from_ne_bytes([b, b]);
        let w32 = i32::from_ne_bytes([b, b, b, b]);
        for s in self.sums5.s.iter_mut().chain(self.sums3.s.iter_mut()) {
            s.0.fill(w16);
        }
        for q in self.sums5.q.iter_mut().chain(self.sums3.q.iter_mut()) {
            q.0.fill(w32);
        }
        for a in self.ab5.p.iter_mut().chain(self.ab3.p.iter_mut()) {
            a.0.fill(w32);
        }
        for a in [&mut self.nb5.a, &mut self.nb5.b, &mut self.nb3.a222] {
            a.0.fill(w32);
        }
        for a in &mut self.nb3.a343 {
            a.0.fill(w32);
        }
    }
}

#[cfg(feature = "std")]
std::thread_local! {
    static SGR_ARA: core::cell::RefCell<SgrAra> = const { core::cell::RefCell::new(SgrAra::new()) };
}

/// Çalışma alanını ödünç verir (`std`: iş parçacığı yerel, kirli; `no_std`: yığın, sıfır).
#[cfg_attr(feature = "std", inline)]
#[cfg_attr(not(feature = "std"), inline(never))]
pub(crate) fn sgr_ara_ile(f: impl FnOnce(&mut SgrAra)) {
    #[cfg(feature = "std")]
    {
        SGR_ARA.with_borrow_mut(|a| {
            #[cfg(test)]
            {
                let z = SGR_ARA_ZEHIR.load(core::sync::atomic::Ordering::Relaxed);
                if z != 0 {
                    a.zehirle(z);
                }
            }
            f(a);
        });
    }
    #[cfg(not(feature = "std"))]
    {
        let mut ara = SgrAra::new();
        f(&mut ara);
    }
}

/// İlk `a|b` satırının `565` durumunu kurar.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
#[inline]
pub(crate) fn prep5(nb: &mut Nb5, ab0: &A32, w: usize) {
    let mut x = 0usize;
    while x < w {
        let win = mem::chunk::<i32, 34>(&ab0.0, x);
        let (a0, b0) = ab565::<0, 1, 2>(win);
        let (a1, b1) = ab565::<16, 17, 18>(win);
        mem::store_i32x16(mem::chunk_mut::<i32, 16>(&mut nb.a.0, x), a0);
        mem::store_i32x16(mem::chunk_mut::<i32, 16>(&mut nb.a.0, x + 16), a1);
        mem::store_i32x16(mem::chunk_mut::<i32, 16>(&mut nb.b.0, x), b0);
        mem::store_i32x16(mem::chunk_mut::<i32, 16>(&mut nb.b.0, x + 16), b1);
        x += 32;
    }
}

#[allow(unused_macros)]
macro_rules! fin5n_m {
    ($dst:expr, $row_off:expr, $stride:expr, $nb:expr, $abn:expr, $w:expr, $h:expr, $w0:expr $(,)?) => {{
        #[allow(unused_imports)]
        use ::core::arch::x86_64::*;
        #[allow(unused_imports)]
        use $crate::dsp::x86::lr_avx512_sgr::*;
        #[allow(unused_imports)]
        use $crate::dsp::x86::mem;
        let (dst, row_off, stride, nb, abn, w, h, w0) =
            ($dst, $row_off, $stride, $nb, $abn, $w, $h, $w0);

        let wv = _mm512_set1_epi16((w0 << 4) as i16);
        let mut x = 0usize;
        while x + 32 <= w {
            let n: usize = 32;
            let win = mem::chunk::<i32, 34>(&abn.0, x);
            let (e1a, e1b) = ab565::<0, 1, 2>(win);
            let (f1a, f1b) = ab565::<16, 17, 18>(win);
            let (e0a, f0a, e0b, f0b) = (
                mem::load_i32x16(mem::chunk::<i32, 16>(&nb.a.0, x)),
                mem::load_i32x16(mem::chunk::<i32, 16>(&nb.a.0, x + 16)),
                mem::load_i32x16(mem::chunk::<i32, 16>(&nb.b.0, x)),
                mem::load_i32x16(mem::chunk::<i32, 16>(&nb.b.0, x + 16)),
            );
            mem::store_i32x16(mem::chunk_mut::<i32, 16>(&mut nb.a.0, x), e1a);
            mem::store_i32x16(mem::chunk_mut::<i32, 16>(&mut nb.a.0, x + 16), f1a);
            mem::store_i32x16(mem::chunk_mut::<i32, 16>(&mut nb.b.0, x), e1b);
            mem::store_i32x16(mem::chunk_mut::<i32, 16>(&mut nb.b.0, x + 16), f1b);
            let (srcw, s0, s1) = kaynak32(dst, row_off + x, n);
            let t = sureklilik::<9>(
                _mm512_add_epi32(e0a, e1a),
                _mm512_add_epi32(e0b, e1b),
                _mm512_add_epi32(f0a, f1a),
                _mm512_add_epi32(f0b, f1b),
                s0,
                s1,
            );
            yaz32(dst, row_off + x, n, srcw, _mm512_mulhrs_epi16(t, wv));
            if h > 1 {
                let o1 = row_off + stride + x;
                let (srcw, s0, s1) = kaynak32(dst, o1, n);
                let t = sureklilik::<8>(e1a, e1b, f1a, f1b, s0, s1);
                yaz32(dst, o1, n, srcw, _mm512_mulhrs_epi16(t, wv));
            }
            x += 32;
        }
        if x < w {
            let n: usize = w - x;
            let win = mem::chunk::<i32, 34>(&abn.0, x);
            let (e1a, e1b) = ab565::<0, 1, 2>(win);
            let (f1a, f1b) = ab565::<16, 17, 18>(win);
            let (e0a, f0a, e0b, f0b) = (
                mem::load_i32x16(mem::chunk::<i32, 16>(&nb.a.0, x)),
                mem::load_i32x16(mem::chunk::<i32, 16>(&nb.a.0, x + 16)),
                mem::load_i32x16(mem::chunk::<i32, 16>(&nb.b.0, x)),
                mem::load_i32x16(mem::chunk::<i32, 16>(&nb.b.0, x + 16)),
            );
            mem::store_i32x16(mem::chunk_mut::<i32, 16>(&mut nb.a.0, x), e1a);
            mem::store_i32x16(mem::chunk_mut::<i32, 16>(&mut nb.a.0, x + 16), f1a);
            mem::store_i32x16(mem::chunk_mut::<i32, 16>(&mut nb.b.0, x), e1b);
            mem::store_i32x16(mem::chunk_mut::<i32, 16>(&mut nb.b.0, x + 16), f1b);
            let (srcw, s0, s1) = kaynak32(dst, row_off + x, n);
            let t = sureklilik::<9>(
                _mm512_add_epi32(e0a, e1a),
                _mm512_add_epi32(e0b, e1b),
                _mm512_add_epi32(f0a, f1a),
                _mm512_add_epi32(f0b, f1b),
                s0,
                s1,
            );
            yaz32(dst, row_off + x, n, srcw, _mm512_mulhrs_epi16(t, wv));
            if h > 1 {
                let o1 = row_off + stride + x;
                let (srcw, s0, s1) = kaynak32(dst, o1, n);
                let t = sureklilik::<8>(e1a, e1b, f1a, f1b, s0, s1);
                yaz32(dst, o1, n, srcw, _mm512_mulhrs_epi16(t, wv));
            }
        }
    }};
}
#[allow(unused_imports)]
pub(crate) use fin5n_m;

/// 5×5: yeni `a|b` satırı `abn` ile çift satır (önceki + yeni `565`), `h` = 2
/// ise ardından tek satır (yeni `565`); durum yeni `565`e ilerler.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
#[inline]
pub(crate) fn fin5n(
    dst: &mut [u8],
    row_off: usize,
    stride: usize,
    nb: &mut Nb5,
    abn: &A32,
    w: usize,
    h: usize,
    w0: i32,
) {
    fin5n_m!(dst, row_off, stride, nb, abn, w, h, w0)
}

/// Karma, durumlu: 5×5 yeni `a|b` satırı `ab5n` ve 3×3 yeni satırlar `ab3_0`
/// (+ `h` = 2 ise `ab3_1`); `h` = 2 → iki çıktı satırı, `h` = 1 → bir.
/// 3×3 durumu: `h` = 2 sonrası `cur` aynı kalır, `h` = 1 sonrası çevrilmelidir.
#[allow(unused_macros)]
macro_rules! fin_mix_n_m {
    ($dst:expr, $row_off:expr, $stride:expr, $nb5:expr, $ab5n:expr, $nb3:expr, $cur:expr, $ab3_0:expr, $ab3_1:expr, $w:expr, $h:expr, $w0:expr, $w1:expr $(,)?) => {{
        #[allow(unused_imports)]
        use ::core::arch::x86_64::*;
        #[allow(unused_imports)]
        use $crate::dsp::x86::lr_avx512_sgr::*;
        #[allow(unused_imports)]
        use $crate::dsp::x86::mem;
        let (dst, row_off, stride, nb5, ab5n, nb3, cur, ab3_0, ab3_1, w, h, w0, w1) = (
            $dst, $row_off, $stride, $nb5, $ab5n, $nb3, $cur, $ab3_0, $ab3_1, $w, $h, $w0, $w1,
        );

        let wp = _mm512_set1_epi32((w0 & 0xffff) | (w1 << 16));
        let rnd = _mm512_set1_epi32(1 << 10);
        let m = _mm512_set1_epi32(0xfff);
        let comb = |o222: __m512i, o343: __m512i, n343: __m512i| {
            let m0 = _mm512_add_epi32(o222, o343);
            let m2 = _mm512_add_epi32(o222, n343);
            (
                _mm512_add_epi32(_mm512_and_si512(m0, m), _mm512_and_si512(m2, m)),
                _mm512_add_epi32(_mm512_srli_epi32::<12>(m0), _mm512_srli_epi32::<12>(m2)),
            )
        };
        let mut x = 0usize;
        while x + 32 <= w {
            let n: usize = 32;
            // 5×5: yeni 565, önceki 565 durumu
            let win5 = mem::chunk::<i32, 34>(&ab5n.0, x);
            let (e1a, e1b) = ab565::<0, 1, 2>(win5);
            let (f1a, f1b) = ab565::<16, 17, 18>(win5);
            let (e0a, f0a, e0b, f0b) = (
                mem::load_i32x16(mem::chunk::<i32, 16>(&nb5.a.0, x)),
                mem::load_i32x16(mem::chunk::<i32, 16>(&nb5.a.0, x + 16)),
                mem::load_i32x16(mem::chunk::<i32, 16>(&nb5.b.0, x)),
                mem::load_i32x16(mem::chunk::<i32, 16>(&nb5.b.0, x + 16)),
            );
            mem::store_i32x16(mem::chunk_mut::<i32, 16>(&mut nb5.a.0, x), e1a);
            mem::store_i32x16(mem::chunk_mut::<i32, 16>(&mut nb5.a.0, x + 16), f1a);
            mem::store_i32x16(mem::chunk_mut::<i32, 16>(&mut nb5.b.0, x), e1b);
            mem::store_i32x16(mem::chunk_mut::<i32, 16>(&mut nb5.b.0, x + 16), f1b);
            // 3×3: ilk yeni satır
            let win3 = mem::chunk::<i32, 34>(&ab3_0.0, x);
            let (n222_0, n343_0) = n222_343::<0, 1, 2>(win3);
            let (n222_1, n343_1) = n222_343::<16, 17, 18>(win3);
            let o222_0 = mem::load_i32x16(mem::chunk::<i32, 16>(&nb3.a222.0, x));
            let o222_1 = mem::load_i32x16(mem::chunk::<i32, 16>(&nb3.a222.0, x + 16));
            let o343_0 = mem::load_i32x16(mem::chunk::<i32, 16>(&nb3.a343[cur].0, x));
            let o343_1 = mem::load_i32x16(mem::chunk::<i32, 16>(&nb3.a343[cur].0, x + 16));
            mem::store_i32x16(mem::chunk_mut::<i32, 16>(&mut nb3.a343[cur].0, x), n343_0);
            mem::store_i32x16(
                mem::chunk_mut::<i32, 16>(&mut nb3.a343[cur].0, x + 16),
                n343_1,
            );
            let (a0, b0) = comb(o222_0, o343_0, n343_0);
            let (a1, b1) = comb(o222_1, o343_1, n343_1);
            let (srcw, s0, s1) = kaynak32(dst, row_off + x, n);
            let t5 = sureklilik::<9>(
                _mm512_add_epi32(e0a, e1a),
                _mm512_add_epi32(e0b, e1b),
                _mm512_add_epi32(f0a, f1a),
                _mm512_add_epi32(f0b, f1b),
                s0,
                s1,
            );
            let t3 = sureklilik::<9>(a0, b0, a1, b1, s0, s1);
            yaz32(dst, row_off + x, n, srcw, karma_birlestir(t5, t3, wp, rnd));
            if h > 1 {
                let win3 = mem::chunk::<i32, 34>(&ab3_1.0, x);
                let (m222_0, m343_0) = n222_343::<0, 1, 2>(win3);
                let (m222_1, m343_1) = n222_343::<16, 17, 18>(win3);
                let p343_0 = mem::load_i32x16(mem::chunk::<i32, 16>(&nb3.a343[cur ^ 1].0, x));
                let p343_1 = mem::load_i32x16(mem::chunk::<i32, 16>(&nb3.a343[cur ^ 1].0, x + 16));
                mem::store_i32x16(
                    mem::chunk_mut::<i32, 16>(&mut nb3.a343[cur ^ 1].0, x),
                    m343_0,
                );
                mem::store_i32x16(
                    mem::chunk_mut::<i32, 16>(&mut nb3.a343[cur ^ 1].0, x + 16),
                    m343_1,
                );
                mem::store_i32x16(mem::chunk_mut::<i32, 16>(&mut nb3.a222.0, x), m222_0);
                mem::store_i32x16(mem::chunk_mut::<i32, 16>(&mut nb3.a222.0, x + 16), m222_1);
                let (a0, b0) = comb(n222_0, p343_0, m343_0);
                let (a1, b1) = comb(n222_1, p343_1, m343_1);
                let o1 = row_off + stride + x;
                let (srcw, s0, s1) = kaynak32(dst, o1, n);
                let t5 = sureklilik::<8>(e1a, e1b, f1a, f1b, s0, s1);
                let t3 = sureklilik::<9>(a0, b0, a1, b1, s0, s1);
                yaz32(dst, o1, n, srcw, karma_birlestir(t5, t3, wp, rnd));
            } else {
                mem::store_i32x16(mem::chunk_mut::<i32, 16>(&mut nb3.a222.0, x), n222_0);
                mem::store_i32x16(mem::chunk_mut::<i32, 16>(&mut nb3.a222.0, x + 16), n222_1);
            }
            x += 32;
        }
        if x < w {
            let n: usize = w - x;
            // 5×5: yeni 565, önceki 565 durumu
            let win5 = mem::chunk::<i32, 34>(&ab5n.0, x);
            let (e1a, e1b) = ab565::<0, 1, 2>(win5);
            let (f1a, f1b) = ab565::<16, 17, 18>(win5);
            let (e0a, f0a, e0b, f0b) = (
                mem::load_i32x16(mem::chunk::<i32, 16>(&nb5.a.0, x)),
                mem::load_i32x16(mem::chunk::<i32, 16>(&nb5.a.0, x + 16)),
                mem::load_i32x16(mem::chunk::<i32, 16>(&nb5.b.0, x)),
                mem::load_i32x16(mem::chunk::<i32, 16>(&nb5.b.0, x + 16)),
            );
            mem::store_i32x16(mem::chunk_mut::<i32, 16>(&mut nb5.a.0, x), e1a);
            mem::store_i32x16(mem::chunk_mut::<i32, 16>(&mut nb5.a.0, x + 16), f1a);
            mem::store_i32x16(mem::chunk_mut::<i32, 16>(&mut nb5.b.0, x), e1b);
            mem::store_i32x16(mem::chunk_mut::<i32, 16>(&mut nb5.b.0, x + 16), f1b);
            // 3×3: ilk yeni satır
            let win3 = mem::chunk::<i32, 34>(&ab3_0.0, x);
            let (n222_0, n343_0) = n222_343::<0, 1, 2>(win3);
            let (n222_1, n343_1) = n222_343::<16, 17, 18>(win3);
            let o222_0 = mem::load_i32x16(mem::chunk::<i32, 16>(&nb3.a222.0, x));
            let o222_1 = mem::load_i32x16(mem::chunk::<i32, 16>(&nb3.a222.0, x + 16));
            let o343_0 = mem::load_i32x16(mem::chunk::<i32, 16>(&nb3.a343[cur].0, x));
            let o343_1 = mem::load_i32x16(mem::chunk::<i32, 16>(&nb3.a343[cur].0, x + 16));
            mem::store_i32x16(mem::chunk_mut::<i32, 16>(&mut nb3.a343[cur].0, x), n343_0);
            mem::store_i32x16(
                mem::chunk_mut::<i32, 16>(&mut nb3.a343[cur].0, x + 16),
                n343_1,
            );
            let (a0, b0) = comb(o222_0, o343_0, n343_0);
            let (a1, b1) = comb(o222_1, o343_1, n343_1);
            let (srcw, s0, s1) = kaynak32(dst, row_off + x, n);
            let t5 = sureklilik::<9>(
                _mm512_add_epi32(e0a, e1a),
                _mm512_add_epi32(e0b, e1b),
                _mm512_add_epi32(f0a, f1a),
                _mm512_add_epi32(f0b, f1b),
                s0,
                s1,
            );
            let t3 = sureklilik::<9>(a0, b0, a1, b1, s0, s1);
            yaz32(dst, row_off + x, n, srcw, karma_birlestir(t5, t3, wp, rnd));
            if h > 1 {
                let win3 = mem::chunk::<i32, 34>(&ab3_1.0, x);
                let (m222_0, m343_0) = n222_343::<0, 1, 2>(win3);
                let (m222_1, m343_1) = n222_343::<16, 17, 18>(win3);
                let p343_0 = mem::load_i32x16(mem::chunk::<i32, 16>(&nb3.a343[cur ^ 1].0, x));
                let p343_1 = mem::load_i32x16(mem::chunk::<i32, 16>(&nb3.a343[cur ^ 1].0, x + 16));
                mem::store_i32x16(
                    mem::chunk_mut::<i32, 16>(&mut nb3.a343[cur ^ 1].0, x),
                    m343_0,
                );
                mem::store_i32x16(
                    mem::chunk_mut::<i32, 16>(&mut nb3.a343[cur ^ 1].0, x + 16),
                    m343_1,
                );
                mem::store_i32x16(mem::chunk_mut::<i32, 16>(&mut nb3.a222.0, x), m222_0);
                mem::store_i32x16(mem::chunk_mut::<i32, 16>(&mut nb3.a222.0, x + 16), m222_1);
                let (a0, b0) = comb(n222_0, p343_0, m343_0);
                let (a1, b1) = comb(n222_1, p343_1, m343_1);
                let o1 = row_off + stride + x;
                let (srcw, s0, s1) = kaynak32(dst, o1, n);
                let t5 = sureklilik::<8>(e1a, e1b, f1a, f1b, s0, s1);
                let t3 = sureklilik::<9>(a0, b0, a1, b1, s0, s1);
                yaz32(dst, o1, n, srcw, karma_birlestir(t5, t3, wp, rnd));
            } else {
                mem::store_i32x16(mem::chunk_mut::<i32, 16>(&mut nb3.a222.0, x), n222_0);
                mem::store_i32x16(mem::chunk_mut::<i32, 16>(&mut nb3.a222.0, x + 16), n222_1);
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
    core::arch::x86_64::_mm512_packs_epi32(lo, hi)
}

#[cfg(all(test, feature = "std"))]
mod tests {
    use super::SGR_ARA_ZEHIR;
    use crate::cpu::CpuFlags;
    use crate::dsp::DspDispatch;
    use crate::dsp::lr::{LrBitDepth, LrDsp, LrEdgeFlags, LrParams};
    use crate::dsp::lr_tables::SGR_PARAMS;
    use crate::frame::BitDepth;
    use core::sync::atomic::Ordering;

    /// Kirli yeniden kullanılan SGR çalışma alanı: her çağrıda üç farklı bayt desenine
    /// zehirlendiğinde 5×5 / 3×3 / karma çekirdekler skaler gövdeyle bit düzeyinde aynı kalır
    /// (hiçbir okuma önceki çağrının ya da sıfırlanmamış içeriğe bağlı değildir).
    #[test]
    fn sgr_ara_kirli_tampon_zehirleme_ile_cikti_degistirmez() {
        let d = DspDispatch::select(CpuFlags::detect());
        if d.avx512icl_token().is_none() {
            return;
        }
        let skaler = LrDsp::scalar::<8>();
        let yeni = *d.for_bit_depth(BitDepth::Eight).lr();
        let mut x: u64 = 0x2026_1204_5eed;
        let mut rnd = move || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };
        for zehir in [0xA5u8, 0x55, 0xFF] {
            SGR_ARA_ZEHIR.store(zehir, Ordering::Relaxed);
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
                        let stride = w + rr + 1;
                        let orig: Vec<u8> = (0..(h - 1) * stride + w + rr)
                            .map(|_| rnd() as u8)
                            .collect();
                        let left: Vec<u8> = (0..h * 4).map(|_| rnd() as u8).collect();
                        let lpf_stride = lr + w + rr + 2;
                        let lpf: Vec<u8> = (0..8 * lpf_stride).map(|_| rnd() as u8).collect();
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
                            &mut a,
                            stride,
                            &left,
                            &lpf,
                            lpf_stride,
                            lr,
                            w,
                            h,
                            &params,
                            edges,
                            LrBitDepth::B8,
                        );
                        let mut b = orig.clone();
                        (yeni.sgr[func])(
                            &mut b,
                            stride,
                            &left,
                            &lpf,
                            lpf_stride,
                            lr,
                            w,
                            h,
                            &params,
                            edges,
                            LrBitDepth::B8,
                        );
                        assert_eq!(
                            a, b,
                            "zehir={zehir:#x} func={func} w={w} h={h} edges={e_bits:04b}"
                        );
                    }
                }
            }
        }
        SGR_ARA_ZEHIR.store(0, Ordering::Relaxed);
    }
}
