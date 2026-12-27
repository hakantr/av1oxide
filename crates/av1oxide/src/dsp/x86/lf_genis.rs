//! 8 bpc geniş (32 şeritli, bayt aritmetikli) loop filter çekirdeği, AVX2.
//!
//! AVX512ICL geniş yolunun ([`super::lf_avx512`]; dav1d `lpf_{h,v}_sb_*_8bpc`
//! yöntemi) AVX2 karşılığı: bir kenar satırının ya da sütununun 8 birimi
//! (32 piksel) tek geçişte süzülür, süzgeç genişliği şerit (bayt) maskeleriyle
//! seçilir. Maske yazmaçları yerine `0x00`/`0xFF` bayt vektörleri ve `vpblendvb`
//! kullanılır; seviye tablosu aramaları birim başına skaler yapılıp `vpshufb`
//! ile piksellere yayılır.
//!
//! Sınır-güvenli: satırlar sabit boyutlu dizi sarmalayıcılarıyla (`mem`) ve
//! sınır denetimli dilimlerle okunur/yazılır; erişim sınırı aşacaksa işlev
//! `false` döner ve çağıran parçayı kenar başına yoldan işler.

#![forbid(unsafe_code)]
#![allow(clippy::too_many_arguments, clippy::needless_range_loop)]

use core::arch::x86_64::{
    __m128i, __m256i, _mm_add_epi8, _mm_and_si128, _mm_andnot_si128, _mm_cmpeq_epi8,
    _mm_cvtsi64_si128, _mm_cvtsi128_si64, _mm_min_epu8, _mm_or_si128, _mm_set_epi64x,
    _mm_set1_epi8, _mm_set1_epi64x, _mm_setr_epi8, _mm_setzero_si128, _mm_shuffle_epi8,
    _mm_srli_epi16, _mm_unpackhi_epi64, _mm_unpacklo_epi16, _mm_unpacklo_epi32, _mm256_add_epi16,
    _mm256_adds_epi8, _mm256_adds_epu8, _mm256_and_si256, _mm256_andnot_si256, _mm256_avg_epu8,
    _mm256_blendv_epi8, _mm256_broadcastsi128_si256, _mm256_castsi128_si256,
    _mm256_castsi256_si128, _mm256_cmpeq_epi8, _mm256_extracti128_si256, _mm256_inserti128_si256,
    _mm256_maddubs_epi16, _mm256_max_epu8, _mm256_min_epu8, _mm256_mulhrs_epi16, _mm256_or_si256,
    _mm256_packus_epi16, _mm256_set1_epi8, _mm256_set1_epi16, _mm256_setr_epi8,
    _mm256_setzero_si256, _mm256_shuffle_epi8, _mm256_slli_epi16, _mm256_srli_epi16,
    _mm256_sub_epi8, _mm256_sub_epi16, _mm256_subs_epi8, _mm256_subs_epu8, _mm256_testz_si256,
    _mm256_unpackhi_epi8, _mm256_unpackhi_epi16, _mm256_unpackhi_epi32, _mm256_unpackhi_epi64,
    _mm256_unpacklo_epi8, _mm256_unpacklo_epi16, _mm256_unpacklo_epi32, _mm256_unpacklo_epi64,
    _mm256_xor_si256,
};

use crate::dsp::lf::LimLut;
use crate::dsp::x86::mem;

/// Birim değerleri yazmaçta (alt 8 bayt, birim başına bir bayt) ve en büyük kod.
#[derive(Clone, Copy)]
pub(super) struct BirimVek {
    pub(super) kod: __m128i,
    pub(super) e: __m128i,
    pub(super) i: __m128i,
    pub(super) h: __m128i,
    pub(super) en: u8,
}

/// Seviye → `E`/`I` bayt tabloları (seviye `< 64`); `pshufb` aramaları için.
pub(super) struct SeviyeTablo {
    e: [u8; 64],
    i: [u8; 64],
}

impl SeviyeTablo {
    /// `lut`'tan (değerler `0..=255`'e kırpılır).
    pub(super) fn yeni(lut: &LimLut) -> Self {
        let mut e = [0u8; 64];
        let mut i = [0u8; 64];
        for l in 0..64 {
            e[l] = lut.e[l].clamp(0, 255) as u8;
            i[l] = lut.i[l].clamp(0, 255) as u8;
        }
        Self { e, i }
    }

    /// `E` tablosu (SSSE3 birim kurulumu için).
    pub(super) fn e_tablo(&self) -> &[u8; 64] {
        &self.e
    }

    /// `I` tablosu (SSSE3 birim kurulumu için).
    pub(super) fn i_tablo(&self) -> &[u8; 64] {
        &self.i
    }
}

/// SIMD birim kurulumu (dav1d `lpf_*_sb` giriş yöntemi): `w` parçanın sınıf bitleri
/// (bit `u` = birim `u < 8`), `lc`/`lp` birimlerin kendi ve komşu seviyeleri (alt 8 bayt).
/// Kenar başına yolla aynı süzme: kod `1..=max_v`, seviye `l = lc ≠ 0 ? lc : lp`,
/// `0 < l < 64`; `wd16_yok` ise luma wd16 (kod 3) birimleri atlanır.
#[target_feature(enable = "avx2")]
#[inline]
pub(super) fn birim_kur<const PLANE: usize>(
    w: [u32; 3],
    lc: __m128i,
    lp: __m128i,
    wd16_yok: bool,
    t: &SeviyeTablo,
) -> BirimVek {
    let z = _mm_setzero_si128();
    // Üst sekiz bayt alt sekizin kopyasıdır (kullanılmaz).
    let sec = _mm_set1_epi64x(0x8040_2010_0804_0201_u64 as i64);
    let bit = |b: u32| _mm_cmpeq_epi8(_mm_and_si128(_mm_set1_epi8(b as u8 as i8), sec), sec);
    let k = _mm_or_si128(
        _mm_or_si128(
            _mm_and_si128(bit(w[0]), _mm_set1_epi8(1)),
            _mm_and_si128(bit(w[1]), _mm_set1_epi8(2)),
        ),
        _mm_and_si128(bit(w[2]), _mm_set1_epi8(3)),
    );
    let max_v: i8 = if PLANE == 0 { 3 } else { 2 };
    let l = _mm_or_si128(lc, _mm_and_si128(lp, _mm_cmpeq_epi8(lc, z)));
    let l_gecerli = _mm_andnot_si128(
        _mm_cmpeq_epi8(l, z),
        _mm_cmpeq_epi8(_mm_min_epu8(l, _mm_set1_epi8(63)), l),
    );
    let mut gecerli = _mm_and_si128(
        l_gecerli,
        _mm_cmpeq_epi8(_mm_min_epu8(k, _mm_set1_epi8(max_v)), k),
    );
    if PLANE == 0 && wd16_yok {
        gecerli = _mm_andnot_si128(_mm_cmpeq_epi8(k, _mm_set1_epi8(3)), gecerli);
    }
    let kod = _mm_and_si128(k, gecerli);
    let hi = _mm_and_si128(_mm_srli_epi16::<4>(l), _mm_set1_epi8(0x0F));
    // 64 baytlık tabloda arama, dört 16 baytlık dilim iki ymm'de: `l ^ 16·q` yalnız `q`.
    // dilimde `< 16`'dır; doymalı `+ 0x70` ötekilerde bit 7'yi kurar ve `vpshufb` sıfır verir.
    let ll = _mm256_broadcastsi128_si256(l);
    let dizin = |a: i8, b: i8| {
        let q = _mm256_inserti128_si256::<1>(
            _mm256_castsi128_si256(_mm_set1_epi8(a)),
            _mm_set1_epi8(b),
        );
        _mm256_adds_epu8(_mm256_xor_si256(ll, q), _mm256_set1_epi8(0x70))
    };
    let (d01, d23) = (dizin(0, 16), dizin(32, 48));
    let ara = |tab: &[u8; 64]| {
        let t01 = mem::load_u8x32(mem::chunk::<u8, 32>(tab, 0));
        let t23 = mem::load_u8x32(mem::chunk::<u8, 32>(tab, 32));
        _mm256_or_si256(_mm256_shuffle_epi8(t01, d01), _mm256_shuffle_epi8(t23, d23))
    };
    // Şerit başına `[E, I]` (sekizer bayt); iki şeridin birleşimi sonuçtur.
    let ei = _mm256_unpacklo_epi64(ara(&t.e), ara(&t.i));
    let ei = _mm_or_si128(
        _mm256_castsi256_si128(ei),
        _mm256_extracti128_si256::<1>(ei),
    );
    // Kod baytları `0..=3`: bit 0 ve bit 1 → kod 3, bit 1 → kod 2.
    let kb = _mm_cvtsi128_si64(kod) as u64;
    let en = if kb & (kb >> 1) & 0x0101_0101_0101_0101 != 0 {
        3
    } else if kb & 0x0202_0202_0202_0202 != 0 {
        2
    } else {
        u8::from(kb != 0)
    };
    BirimVek {
        kod,
        e: ei,
        i: _mm_unpackhi_epi64(ei, ei),
        h: hi,
        en,
    }
}

/// Bir satırdaki 8 ardışık birimin seviyeleri (`level[at + u][idx]`, alt 8 bayt): sınır
/// içindeyse iki 16 baytlık yükleme ve `pshufb`, değilse skaler.
#[target_feature(enable = "avx2")]
#[inline]
pub(super) fn seviye8_satir(level: &[[u8; 4]], at: usize, idx: usize) -> __m128i {
    let idx = idx & 3;
    let flat = level.as_flattened();
    if at * 4 + 32 <= flat.len() {
        let sec = _mm_add_epi8(
            _mm_setr_epi8(
                0, 4, 8, 12, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128,
            ),
            _mm_set1_epi8(idx as i8),
        );
        let a = _mm_shuffle_epi8(mem::load_u8x16(mem::chunk::<u8, 16>(flat, at * 4)), sec);
        let b = _mm_shuffle_epi8(
            mem::load_u8x16(mem::chunk::<u8, 16>(flat, at * 4 + 16)),
            sec,
        );
        _mm_unpacklo_epi32(a, b)
    } else {
        let mut t = [0u8; 8];
        for (u, v) in t.iter_mut().enumerate() {
            if let Some(e) = level.get(at + u) {
                *v = e[idx];
            }
        }
        _mm_cvtsi64_si128(i64::from_le_bytes(t))
    }
}

/// Bir sütundaki `nu` (`≤ 8`) birimin kendi (`level[at + u·adim][idx]`) ve sol komşu
/// (`level[at − 1 + u·adim][idx]`) seviyeleri, `(lc, lp)`, alt 8 bayt; `at ≥ 1`. Sekiz satır
/// sınır içindeyse iki hücre satır başına tek 8 baytlık yüklemeyle okunur (`nu`'dan sonraki
/// birimlerin değeri anlamsızdır, kodları 0'dır), değilse skaler.
#[target_feature(enable = "avx2")]
#[inline]
pub(super) fn seviye8_sutun_cift(
    level: &[[u8; 4]],
    at: usize,
    adim: usize,
    idx: usize,
    nu: usize,
) -> (__m128i, __m128i) {
    let Some(s) = mem::Satirlar::<8, 8>::yeni(level.as_flattened(), 4 * (at - 1), 4 * adim) else {
        return (
            seviye8_sutun(level, at, adim, idx, nu),
            seviye8_sutun(level, at - 1, adim, idx, nu),
        );
    };
    // İki satır `[sol, kendi | sol, kendi]` → bayt `[sol, sol, kendi, kendi, …]`.
    let sec = _mm_add_epi8(
        _mm_setr_epi8(0, 8, 4, 12, 0, 8, 4, 12, 0, 8, 4, 12, 0, 8, 4, 12),
        _mm_set1_epi8((idx & 3) as i8),
    );
    let iki = |u: usize| {
        let (a, b) = (s.satir::<8>(u), s.satir::<8>(u + 1));
        _mm_shuffle_epi8(
            _mm_set_epi64x(i64::from_le_bytes(*b), i64::from_le_bytes(*a)),
            sec,
        )
    };
    let a = _mm_unpacklo_epi16(iki(0), iki(2));
    let b = _mm_unpacklo_epi16(iki(4), iki(6));
    let lplc = _mm_unpacklo_epi32(a, b);
    (_mm_unpackhi_epi64(lplc, lplc), lplc)
}

/// Bir sütundaki `nu` (`≤ 8`) birimin seviyeleri (`level[at + u·adim][idx]`, alt 8 bayt): düzlemin
/// son satırlarında sekiz satırlık pencerenin sığmadığı parça.
#[target_feature(enable = "avx2")]
#[inline(never)]
fn seviye8_sutun(level: &[[u8; 4]], at: usize, adim: usize, idx: usize, nu: usize) -> __m128i {
    let idx = idx & 3;
    let mut t = [0u8; 8];
    for (u, v) in t.iter_mut().enumerate().take(nu) {
        if let Some(e) = level.get(at + u * adim) {
            *v = e[idx];
        }
    }
    _mm_cvtsi64_si128(i64::from_le_bytes(t))
}

/// `[u0×4, u1×4, u2×4, u3×4 | u4×4, …, u7×4]`: birim değerini dört piksel şeridine yayar.
#[target_feature(enable = "avx2")]
#[inline]
fn yay(x: __m128i) -> __m256i {
    let idx = _mm256_setr_epi8(
        0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 6, 6, 6, 6, 7, 7,
        7, 7,
    );
    _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(x), idx)
}

#[target_feature(enable = "avx2")]
#[inline]
fn fark_u8(a: __m256i, b: __m256i) -> __m256i {
    _mm256_or_si256(_mm256_subs_epu8(a, b), _mm256_subs_epu8(b, a))
}

/// İşaretsiz `a ≤ b` bayt maskesi.
#[target_feature(enable = "avx2")]
#[inline]
fn le(a: __m256i, b: __m256i) -> __m256i {
    _mm256_cmpeq_epi8(_mm256_min_epu8(a, b), a)
}

#[target_feature(enable = "avx2")]
#[inline]
fn hic(m: __m256i) -> bool {
    _mm256_testz_si256(m, m) != 0
}

/// `m` şeritlerinde `b`, diğerlerinde `a`.
#[target_feature(enable = "avx2")]
#[inline]
fn sec(m: __m256i, a: __m256i, b: __m256i) -> __m256i {
    _mm256_blendv_epi8(a, b, m)
}

/// İşaretli bayt `>> 3` (dav1d yöntemi): üst beş bit `(x & 0xF8) >> 3` (16 bitlik kaydırma
/// alt üç biti temizlenmiş komşu bayttan sıfır taşır), beş bitten işaret uzatma `^ 16 − 16`.
#[target_feature(enable = "avx2")]
#[inline]
fn sra3_i8(x: __m256i) -> __m256i {
    let s = _mm256_set1_epi8(16);
    _mm256_sub_epi8(
        _mm256_xor_si256(
            _mm256_srli_epi16::<3>(_mm256_and_si256(x, _mm256_set1_epi8(0xF8u8 as i8))),
            s,
        ),
        s,
    )
}

#[target_feature(enable = "avx2")]
#[inline]
fn t16(a: __m256i, b: __m256i) -> __m256i {
    _mm256_add_epi16(a, b)
}

#[target_feature(enable = "avx2")]
#[inline]
fn k2(a: __m256i) -> __m256i {
    _mm256_slli_epi16::<1>(a)
}

/// `s + a + b − c − d` (16 bit kayan toplam adımı).
#[target_feature(enable = "avx2")]
#[inline]
fn kaydir16(s: __m256i, a: __m256i, b: __m256i, c: __m256i, d: __m256i) -> __m256i {
    _mm256_sub_epi16(
        _mm256_add_epi16(s, _mm256_add_epi16(a, b)),
        _mm256_add_epi16(c, d),
    )
}

// Süzgeç parçaları makrodur (AVX512 yolundaki gerekçeyle): `fn` olarak ayrı
// kalınca 14 ymm'lik dizi çağrı sınırında yığına iniyordu.

/// Dar süzgeç (dav1d `loop_filter` wd4 dalı; dav1d `FILTER 4` yöntemi): `f` `use4` ile
/// maskelenir, `use4` dışındaki şeritlerde `f = f1 = f2 = f3 = 0` olduğundan çıktılar
/// girdiye eşittir (seçim yok). `$a10`/`$aq` = `|p1 − p0|`, `|q1 − q0|` ([`g_suz`]'dan).
macro_rules! g_dar {
    ($o:expr, $h:expr, $use4:expr, $a10:expr, $aq:expr) => {{
        let o: &mut [__m256i; 14] = $o;
        let (h, use4) = ($h, $use4);
        let (p1, p0, q0, q1) = (o[5], o[6], o[7], o[8]);
        // !hev: `max(|p1 − p0|, |q1 − q0|) ≤ H`.
        let dusuk = le(_mm256_max_epu8($a10, $aq), h);
        let sb = _mm256_set1_epi8(-128);
        let (ps1, ps0) = (_mm256_xor_si256(p1, sb), _mm256_xor_si256(p0, sb));
        let (qs0, qs1) = (_mm256_xor_si256(q0, sb), _mm256_xor_si256(q1, sb));
        let mut f = _mm256_andnot_si256(dusuk, _mm256_subs_epi8(ps1, qs1));
        let t = _mm256_subs_epi8(qs0, ps0);
        f = _mm256_adds_epi8(f, t);
        f = _mm256_adds_epi8(f, t);
        f = _mm256_adds_epi8(f, t);
        let f = _mm256_and_si256(f, use4);
        let f1 = sra3_i8(_mm256_adds_epi8(f, _mm256_set1_epi8(4)));
        let f2 = sra3_i8(_mm256_adds_epi8(f, _mm256_set1_epi8(3)));
        o[6] = _mm256_xor_si256(_mm256_adds_epi8(ps0, f2), sb);
        o[7] = _mm256_xor_si256(_mm256_subs_epi8(qs0, f1), sb);
        // `(f1 + 1) >> 1` (işaretli, f1 ∈ [−16, 15]): `pavgb(f1 + 128, 0) − 64`; hev'de 0.
        let f3 = _mm256_and_si256(
            dusuk,
            _mm256_sub_epi8(
                _mm256_avg_epu8(_mm256_xor_si256(f1, sb), _mm256_setzero_si256()),
                _mm256_set1_epi8(64),
            ),
        );
        o[5] = _mm256_xor_si256(_mm256_adds_epi8(ps1, f3), sb);
        o[8] = _mm256_xor_si256(_mm256_subs_epi8(qs1, f3), sb);
    }};
}

/// Bir yarıda wd8 çıktıları (`p2..q2`): kayan toplam.
macro_rules! g_duz8_yari {
    ($x:expr) => {{
        let x: &[__m256i; 14] = $x;
        let (p3, p2, p1, p0, q0, q1, q2, q3) = (x[3], x[4], x[5], x[6], x[7], x[8], x[9], x[10]);
        let sh = |v: __m256i| _mm256_srli_epi16::<3>(v);
        // 3·p3 + 2·p2 + p1 + p0 + q0 + 4
        let mut s = t16(
            t16(t16(k2(p3), p3), k2(p2)),
            t16(t16(p1, p0), t16(q0, _mm256_set1_epi16(4))),
        );
        let mut o = [s; 6];
        o[0] = sh(s);
        s = kaydir16(s, p1, q1, p3, p2);
        o[1] = sh(s);
        s = kaydir16(s, p0, q2, p3, p1);
        o[2] = sh(s);
        s = kaydir16(s, q0, q3, p3, p0);
        o[3] = sh(s);
        s = kaydir16(s, q1, q3, p2, q0);
        o[4] = sh(s);
        s = kaydir16(s, q2, q3, p1, q1);
        o[5] = sh(s);
        o
    }};
}

/// Bir yarıda wd6 çıktıları (`p1..q1`): kayan toplam.
macro_rules! g_duz6_yari {
    ($x:expr) => {{
        let x: &[__m256i; 14] = $x;
        let (p2, p1, p0, q0, q1, q2) = (x[4], x[5], x[6], x[7], x[8], x[9]);
        let sh = |v: __m256i| _mm256_srli_epi16::<3>(v);
        // 3·p2 + 2·p1 + 2·p0 + q0 + 4
        let mut s = t16(
            t16(t16(k2(p2), p2), t16(k2(p1), k2(p0))),
            t16(q0, _mm256_set1_epi16(4)),
        );
        let mut o = [s; 4];
        o[0] = sh(s);
        s = kaydir16(s, q0, q1, p2, p2);
        o[1] = sh(s);
        s = kaydir16(s, q1, q2, p2, p1);
        o[2] = sh(s);
        s = kaydir16(s, q2, q2, p1, p0);
        o[3] = sh(s);
        o
    }};
}

/// Luma wd8 düz süzgeci: `m` şeritlerinde `p2..q2`.
macro_rules! g_duz8 {
    ($o:expr, $m:expr) => {{
        let o: &mut [__m256i; 14] = $o;
        let m: __m256i = $m;
        let z = _mm256_setzero_si256();
        let (mut lo, mut hi) = ([z; 14], [z; 14]);
        for k in 3..11 {
            lo[k] = _mm256_unpacklo_epi8(o[k], z);
            hi[k] = _mm256_unpackhi_epi8(o[k], z);
        }
        let a = g_duz8_yari!(&lo);
        let b = g_duz8_yari!(&hi);
        for j in 0..6 {
            o[4 + j] = sec(m, o[4 + j], _mm256_packus_epi16(a[j], b[j]));
        }
    }};
}

/// Kroma wd6 düz süzgeci: `m` şeritlerinde `p1..q1`.
macro_rules! g_duz6 {
    ($o:expr, $m:expr) => {{
        let o: &mut [__m256i; 14] = $o;
        let m: __m256i = $m;
        let z = _mm256_setzero_si256();
        let (mut lo, mut hi) = ([z; 14], [z; 14]);
        for k in 4..10 {
            lo[k] = _mm256_unpacklo_epi8(o[k], z);
            hi[k] = _mm256_unpackhi_epi8(o[k], z);
        }
        let a = g_duz6_yari!(&lo);
        let b = g_duz6_yari!(&hi);
        for j in 0..4 {
            o[5 + j] = sec(m, o[5 + j], _mm256_packus_epi16(a[j], b[j]));
        }
    }};
}

/// Luma wd16 düz süzgeci: `m` şeritlerinde `p5..q5` (bayt çifti `pmaddubsw`, kayan toplam
/// iki 16 bit yazmaçta, çıktı `pmulhrsw` ile `(s + 8) >> 4`).
macro_rules! g_duz16 {
    ($o:expr, $m:expr) => {{
        let o: &mut [__m256i; 14] = $o;
        let m: __m256i = $m;
        let (p6, p5, p4, p3, p2, p1, p0) = (o[0], o[1], o[2], o[3], o[4], o[5], o[6]);
        let (q0, q1, q2, q3, q4, q5, q6) = (o[7], o[8], o[9], o[10], o[11], o[12], o[13]);
        let w71 = _mm256_set1_epi16(0x0107);
        let w22 = _mm256_set1_epi16(0x0202);
        let w11 = _mm256_set1_epi16(0x0101);
        let wm1 = _mm256_set1_epi16(0x01FF); // (-1, +1)
        let r2048 = _mm256_set1_epi16(2048);
        macro_rules! cift {
            ($a:expr, $b:expr) => {{
                let (a, b) = ($a, $b);
                (_mm256_unpacklo_epi8(a, b), _mm256_unpackhi_epi8(a, b))
            }};
        }
        macro_rules! topla {
            ($s:expr, $c:expr, $w:expr) => {{
                let (c, w) = ($c, $w);
                (
                    _mm256_add_epi16($s.0, _mm256_maddubs_epi16(c.0, w)),
                    _mm256_add_epi16($s.1, _mm256_maddubs_epi16(c.1, w)),
                )
            }};
        }
        macro_rules! cikti {
            ($s:expr) => {{
                let s = $s;
                _mm256_packus_epi16(
                    _mm256_mulhrs_epi16(s.0, r2048),
                    _mm256_mulhrs_epi16(s.1, r2048),
                )
            }};
        }
        // p6·7 + p5·2 + p4·2 + p3 + p2 + p1 + p0 + q0
        let c63 = cift!(p6, p3);
        let mut s = (
            _mm256_maddubs_epi16(c63.0, w71),
            _mm256_maddubs_epi16(c63.1, w71),
        );
        s = topla!(s, cift!(p5, p4), w22);
        s = topla!(s, cift!(p2, p1), w11);
        s = topla!(s, cift!(p0, q0), w11);
        let mut r = [p5; 12];
        r[0] = cikti!(s);
        s = topla!(s, c63, wm1);
        let c61 = cift!(p6, q1);
        s = topla!(s, c61, wm1);
        r[1] = cikti!(s);
        s = topla!(s, cift!(p6, p2), wm1);
        let c52 = cift!(p5, q2);
        s = topla!(s, c52, wm1);
        r[2] = cikti!(s);
        s = topla!(s, cift!(p6, p1), wm1);
        let c43 = cift!(p4, q3);
        s = topla!(s, c43, wm1);
        r[3] = cikti!(s);
        s = topla!(s, cift!(p6, p0), wm1);
        let c34 = cift!(p3, q4);
        s = topla!(s, c34, wm1);
        r[4] = cikti!(s);
        s = topla!(s, cift!(p6, q0), wm1);
        let c25 = cift!(p2, q5);
        s = topla!(s, c25, wm1);
        r[5] = cikti!(s);
        let c16 = cift!(p1, q6);
        s = topla!(s, c61, wm1);
        s = topla!(s, c16, wm1);
        r[6] = cikti!(s);
        s = topla!(s, c52, wm1);
        s = topla!(s, cift!(p0, q6), wm1);
        r[7] = cikti!(s);
        s = topla!(s, c43, wm1);
        s = topla!(s, cift!(q0, q6), wm1);
        r[8] = cikti!(s);
        s = topla!(s, c34, wm1);
        s = topla!(s, cift!(q1, q6), wm1);
        r[9] = cikti!(s);
        s = topla!(s, c25, wm1);
        s = topla!(s, cift!(q2, q6), wm1);
        r[10] = cikti!(s);
        s = topla!(s, c16, wm1);
        s = topla!(s, cift!(q3, q6), wm1);
        r[11] = cikti!(s);
        for j in 0..12 {
            o[1 + j] = sec(m, o[1 + j], r[j]);
        }
    }};
}

/// Ortak süzgeç gövdesi: `$o` (`0 = p6 … 13 = q6`) yerinde süzülür; değişen aralık
/// `(w0, w1)` döner (`w0 >= w1`: değişiklik yok).
macro_rules! g_suz {
    ($plane:expr, $o:expr, $e:expr, $iv:expr, $h:expr, $act:expr, $wide:expr, $w16:expr) => {{
        let (e, iv, h, act, wide, w16) = ($e, $iv, $h, $act, $wide, $w16);
        let o: &mut [__m256i; 14] = $o;
        'suz: {
            let r = &*o;
            let (p3, p2, p1, p0) = (r[3], r[4], r[5], r[6]);
            let (q0, q1, q2, q3) = (r[7], r[8], r[9], r[10]);
            let (p6, p5, p4, q4, q5, q6) = (r[0], r[1], r[2], r[11], r[12], r[13]);
            let one = _mm256_set1_epi8(1);
            let ap1p0 = fark_u8(p1, p0);
            let aq1q0 = fark_u8(q1, q0);
            let ap0q0 = fark_u8(p0, q0);
            let ap1q1 = fark_u8(p1, q1);
            let half = _mm256_and_si256(_mm256_srli_epi16::<1>(ap1q1), _mm256_set1_epi8(0x7F));
            // Aynı eşikle karşılaştırılan farklar önce `max` ile birleşir (dav1d yöntemi):
            // `a ≤ t ∧ b ≤ t ⇔ max(a, b) ≤ t`.
            let mut fm = _mm256_and_si256(
                _mm256_and_si256(le(_mm256_max_epu8(ap1p0, aq1q0), iv), act),
                le(_mm256_adds_epu8(_mm256_adds_epu8(ap0q0, ap0q0), half), e),
            );
            let mut flat8in = _mm256_setzero_si256();
            if !hic(wide) {
                let mut mi = _mm256_max_epu8(fark_u8(p2, p1), fark_u8(q2, q1));
                let mut m1 = _mm256_max_epu8(
                    _mm256_max_epu8(fark_u8(p2, p0), fark_u8(q2, q0)),
                    _mm256_max_epu8(ap1p0, aq1q0),
                );
                if $plane == 0 {
                    m1 = _mm256_max_epu8(m1, _mm256_max_epu8(fark_u8(p3, p0), fark_u8(q3, q0)));
                    mi = _mm256_max_epu8(mi, _mm256_max_epu8(fark_u8(p3, p2), fark_u8(q3, q2)));
                }
                // fm &= !wide | c
                fm = _mm256_andnot_si256(_mm256_andnot_si256(le(mi, iv), wide), fm);
                flat8in = _mm256_and_si256(le(m1, one), wide);
            }
            if hic(fm) {
                break 'suz (0usize, 0usize);
            }
            let mut use16 = _mm256_setzero_si256();
            if !hic(w16) {
                let f_out = le(
                    _mm256_max_epu8(
                        _mm256_max_epu8(
                            _mm256_max_epu8(fark_u8(p6, p0), fark_u8(p5, p0)),
                            fark_u8(p4, p0),
                        ),
                        _mm256_max_epu8(
                            _mm256_max_epu8(fark_u8(q4, q0), fark_u8(q5, q0)),
                            fark_u8(q6, q0),
                        ),
                    ),
                    one,
                );
                use16 = _mm256_and_si256(
                    _mm256_and_si256(fm, w16),
                    _mm256_and_si256(flat8in, f_out),
                );
            }
            let use_flat = _mm256_andnot_si256(
                use16,
                _mm256_and_si256(_mm256_and_si256(fm, wide), flat8in),
            );
            let use4 = _mm256_andnot_si256(use_flat, _mm256_andnot_si256(use16, fm));
            if !hic(use4) {
                g_dar!(o, h, use4, ap1p0, aq1q0);
            }
            let flat_var = !hic(use_flat);
            if flat_var {
                if $plane == 0 {
                    g_duz8!(o, use_flat);
                } else {
                    g_duz6!(o, use_flat);
                }
            }
            if !hic(use16) {
                g_duz16!(o, use16);
                (1, 13)
            } else if flat_var {
                if $plane == 0 { (4, 10) } else { (5, 9) }
            } else {
                (5, 9)
            }
        }
    }};
}

/// Kod vektöründen etkin / geniş / wd16 şerit maskeleri.
#[target_feature(enable = "avx2")]
#[inline]
fn maskeler<const PLANE: usize>(code: __m256i) -> (__m256i, __m256i, __m256i) {
    let z = _mm256_setzero_si256();
    let sifir = _mm256_cmpeq_epi8(code, z);
    let act = _mm256_xor_si256(sifir, _mm256_cmpeq_epi8(z, z));
    let wide = le(_mm256_set1_epi8(2), code);
    let w16 = if PLANE == 0 {
        _mm256_cmpeq_epi8(code, _mm256_set1_epi8(3))
    } else {
        z
    };
    (act, wide, w16)
}

/// Yatay kenar (dav1d `lpf_v_sb`): `row` (= 4·gy) satırının üstündeki kenarı
/// `x0..x0 + 4·n_units` (`n_units ≤ 8`) pikselleri boyunca süzer. Erişim sınırı
/// aşacaksa `false` (çağıran kenar başına yola düşer).
#[target_feature(enable = "avx2")]
pub(super) fn lpf_v_genis_avx2<const PLANE: usize>(
    dst: &mut [u8],
    stride: usize,
    row: usize,
    x0: usize,
    b: &BirimVek,
    n_units: usize,
) -> bool {
    let en = b.en;
    if en == 0 {
        return true;
    }
    let n_px = 4 * n_units;
    let (back, fwd) = match (PLANE, en) {
        (0, 3) => (7usize, 6usize),
        (0, 2) => (4, 3),
        (_, 2) => (3, 2),
        _ => (2, 1),
    };
    if n_units == 0 || n_units > 8 || row < back || stride > (1 << 40) {
        return false;
    }
    let Some(son) = (row + fwd)
        .checked_mul(stride)
        .and_then(|v| v.checked_add(x0 + n_px))
    else {
        return false;
    };
    if son > dst.len() {
        return false;
    }
    let e = yay(b.e);
    let iv = yay(b.i);
    let h = yay(b.h);
    let (act, wide, w16) = maskeler::<PLANE>(yay(b.kod));
    let z = _mm256_setzero_si256();
    let first = 7 - back;
    let last = 8 + fwd;
    let mut r = [z; 14];
    // Tam parça (32 piksel): satır kümesi `en`'e göre sabittir; `k` satırları (`row + k − 7`)
    // tek denetimli pencereden açık sırayla okunur / yazılır (döngü ve satır başına denetim yok).
    // `$ilk`: pencerenin ilk `k`'sı, `$n`: satır sayısı.
    macro_rules! tam_oku {
        ($ilk:literal, $n:literal; $($k:literal)*) => {{
            let Some(w) =
                mem::Satirlar::<$n, 32>::yeni(dst, (row + $ilk - 7) * stride + x0, stride)
            else {
                return false;
            };
            $(r[$k] = mem::load_u8x32(w.satir::<32>($k - $ilk));)*
        }};
    }
    if n_px == 32 {
        match (PLANE, en) {
            (0, 3) => tam_oku!(0, 14; 0 1 2 3 4 5 6 7 8 9 10 11 12 13),
            (0, 2) => tam_oku!(3, 8; 3 4 5 6 7 8 9 10),
            (_, 2) => tam_oku!(4, 6; 4 5 6 7 8 9),
            _ => tam_oku!(5, 4; 5 6 7 8),
        }
    } else {
        for k in first..last {
            let o = (row + k - 7) * stride + x0;
            let mut t = [0u8; 32];
            t[..n_px].copy_from_slice(&dst[o..o + n_px]);
            r[k] = mem::load_u8x32(&t);
        }
    }
    let (w0, w1) = g_suz!(PLANE, &mut r, e, iv, h, act, wide, w16);
    macro_rules! tam_yaz {
        ($ilk:literal, $n:literal; $($k:literal)*) => {{
            let Some(mut w) =
                mem::SatirlarMut::<$n, 32>::yeni(dst, (row + $ilk - 7) * stride + x0, stride)
            else {
                return false;
            };
            $(mem::store_u8x32(w.satir_mut::<32>($k - $ilk), r[$k]);)*
        }};
    }
    if n_px == 32 {
        // `g_suz` aralıkları: (1, 13) wd16, (4, 10) luma düz 8, (5, 9) dar / kroma düz 6.
        match (w0, w1) {
            (1, 13) => {
                tam_yaz!(1, 12; 1 2 3 4 5 6 7 8 9 10 11 12);
                return true;
            }
            (4, 10) => {
                tam_yaz!(4, 6; 4 5 6 7 8 9);
                return true;
            }
            (5, 9) => {
                tam_yaz!(5, 4; 5 6 7 8);
                return true;
            }
            _ => {}
        }
        for k in w0..w1 {
            mem::store_u8x32(
                mem::chunk_mut::<u8, 32>(dst, (row + k - 7) * stride + x0),
                r[k],
            );
        }
    } else {
        for k in w0..w1 {
            let o = (row + k - 7) * stride + x0;
            let mut t = [0u8; 32];
            mem::store_u8x32(&mut t, r[k]);
            dst[o..o + n_px].copy_from_slice(&t[..n_px]);
        }
    }
    true
}

/// İki 128 bit şeritte aynı anda 16×16 bayt devrik (şerit içi; iki kez uygulanınca kimlik).
macro_rules! g_devrik16 {
    ($z:expr) => {{
        let z: &mut [__m256i; 16] = $z;
        let mut s1 = *z;
        for i in 0..8 {
            s1[i] = _mm256_unpacklo_epi8(z[2 * i], z[2 * i + 1]);
            s1[i + 8] = _mm256_unpackhi_epi8(z[2 * i], z[2 * i + 1]);
        }
        g_devrik16_kalan!(&s1, z);
    }};
}

/// [`g_devrik16`]'nın 1. aşamadan (`punpck*bw`) sonraki aşamaları: `s1` → `z`.
macro_rules! g_devrik16_kalan {
    ($s1:expr, $z:expr) => {{
        let s1: &[__m256i; 16] = $s1;
        let z: &mut [__m256i; 16] = $z;
        let mut s2 = *s1;
        for g in 0..2 {
            for j in 0..4 {
                let (a, b) = (s1[8 * g + 2 * j], s1[8 * g + 2 * j + 1]);
                s2[8 * g + j] = _mm256_unpacklo_epi16(a, b);
                s2[8 * g + 4 + j] = _mm256_unpackhi_epi16(a, b);
            }
        }
        let mut s3 = s2;
        for q in 0..4 {
            for k in 0..2 {
                let (a, b) = (s2[4 * q + 2 * k], s2[4 * q + 2 * k + 1]);
                s3[4 * q + k] = _mm256_unpacklo_epi32(a, b);
                s3[4 * q + 2 + k] = _mm256_unpackhi_epi32(a, b);
            }
        }
        for p in 0..8 {
            let (a, b) = (s3[2 * p], s3[2 * p + 1]);
            z[2 * p] = _mm256_unpacklo_epi64(a, b);
            z[2 * p + 1] = _mm256_unpackhi_epi64(a, b);
        }
    }};
}

/// Dikey kenar (dav1d `lpf_h_sb`): `x` (= 4·gx, `≥ 8`) sütununun solundaki kenarı
/// `row0..row0 + 4·n_units` (`n_units ≤ 8`) satırları boyunca süzer: satırlar 16 bayt
/// (`x − 8 .. x + 8`) okunur, şerit içi devrikle sütun vektörlerine çevrilir (şerit 0:
/// satır 0–15, şerit 1: satır 16–31), ortak gövdeyle süzülüp geri devrilerek yazılır.
/// Erişim sınırı aşacaksa `false`.
#[target_feature(enable = "avx2")]
pub(super) fn lpf_h_genis_avx2<const PLANE: usize>(
    dst: &mut [u8],
    stride: usize,
    x: usize,
    row0: usize,
    b: &BirimVek,
    n_units: usize,
) -> bool {
    let en = b.en;
    if en == 0 {
        return true;
    }
    let n_rows = 4 * n_units;
    if n_units == 0 || n_units > 8 || x < 8 || stride > (1 << 40) {
        return false;
    }
    if en <= 2 {
        // wd ≤ 8: `p3..q3` yeter; satır başına 8 bayt ve 8×32 devrik.
        return lpf_h_dar_avx2::<PLANE>(dst, stride, x, row0, b, n_rows);
    }
    let Some(son) = (row0 + n_rows - 1)
        .checked_mul(stride)
        .and_then(|v| v.checked_add(x + 8))
    else {
        return false;
    };
    if son > dst.len() {
        return false;
    }
    let e = yay(b.e);
    let iv = yay(b.i);
    let h = yay(b.h);
    let (act, wide, w16) = maskeler::<PLANE>(yay(b.kod));
    let base = row0 * stride + x - 8;
    let z = _mm256_setzero_si256();
    let mut zr = [z; 16];
    let tam = n_rows == 32;
    // Devriğin 1. aşaması (`punpck*bw`) yüklemeyle birlikte: iki yarıdan kurulan satır
    // vektörleri hemen tüketilir. Önce 16'sı birden kurulduğunda yazmaç baskısıyla yığına
    // yarı yarıya (iki 16 baytlık saklama) dökülüyor, 32 baytlık geri yükleme saklamalardan
    // iletilemeyip bekliyordu.
    let mut s1 = [z; 16];
    if tam {
        // Tam parça (en sık): 32 satırlık pencere bir kez denetlenir, satırlar açık sırayla
        // yüklenir (döngü ve satır başına sınır denetimi yok; iki yarı yazmaçta birleşir).
        let Some(w) = mem::Satirlar::<32, 16>::yeni(dst, base, stride) else {
            return false;
        };
        macro_rules! yukle {
            ($($i:literal)*) => {$(
                let a = _mm256_inserti128_si256::<1>(
                    _mm256_castsi128_si256(mem::load_u8x16(w.satir::<16>(2 * $i))),
                    mem::load_u8x16(w.satir::<16>(16 + 2 * $i)),
                );
                let c = _mm256_inserti128_si256::<1>(
                    _mm256_castsi128_si256(mem::load_u8x16(w.satir::<16>(2 * $i + 1))),
                    mem::load_u8x16(w.satir::<16>(17 + 2 * $i)),
                );
                s1[$i] = _mm256_unpacklo_epi8(a, c);
                s1[$i + 8] = _mm256_unpackhi_epi8(a, c);
            )*};
        }
        yukle!(0 1 2 3 4 5 6 7);
    } else {
        macro_rules! satir {
            ($j:expr) => {{
                let j: usize = $j;
                if j < n_rows {
                    mem::load_u8x16(mem::chunk::<u8, 16>(dst, base + j * stride))
                } else {
                    _mm_setzero_si128()
                }
            }};
        }
        for i in 0..8 {
            let a = _mm256_inserti128_si256::<1>(
                _mm256_castsi128_si256(satir!(2 * i)),
                satir!(16 + 2 * i),
            );
            let c = _mm256_inserti128_si256::<1>(
                _mm256_castsi128_si256(satir!(2 * i + 1)),
                satir!(17 + 2 * i),
            );
            s1[i] = _mm256_unpacklo_epi8(a, c);
            s1[i + 8] = _mm256_unpackhi_epi8(a, c);
        }
    }
    g_devrik16_kalan!(&s1, &mut zr);
    let Ok(sutun) = <&mut [__m256i; 14]>::try_from(&mut zr[1..15]) else {
        return false;
    };
    let (w0, w1) = g_suz!(PLANE, sutun, e, iv, h, act, wide, w16);
    if w0 >= w1 {
        return true;
    }
    g_devrik16!(&mut zr);
    if tam {
        let Some(mut w) = mem::SatirlarMut::<32, 16>::yeni(dst, base, stride) else {
            return false;
        };
        macro_rules! sakla {
            ($($r:literal)*) => {$(
                mem::store_u8x16(w.satir_mut::<16>($r), _mm256_castsi256_si128(zr[$r]));
                mem::store_u8x16(
                    w.satir_mut::<16>(16 + $r),
                    _mm256_extracti128_si256::<1>(zr[$r]),
                );
            )*};
        }
        sakla!(0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15);
        return true;
    }
    for (r, v) in zr.iter().enumerate() {
        if r < n_rows {
            mem::store_u8x16(
                mem::chunk_mut::<u8, 16>(dst, base + r * stride),
                _mm256_castsi256_si128(*v),
            );
        }
        if 16 + r < n_rows {
            mem::store_u8x16(
                mem::chunk_mut::<u8, 16>(dst, base + (16 + r) * stride),
                _mm256_extracti128_si256::<1>(*v),
            );
        }
    }
    true
}

/// 8 baytlık satır (`x − 4 .. x + 4`), `i64` olarak (`movq`).
#[target_feature(enable = "avx2")]
#[inline]
fn satir8(s: &[u8; 8]) -> __m128i {
    _mm_cvtsi64_si128(i64::from_le_bytes(*s))
}

/// [`satir8`], dilimde `at` konumundan.
#[target_feature(enable = "avx2")]
#[inline]
fn yukle8(dst: &[u8], at: usize) -> __m128i {
    satir8(mem::chunk::<u8, 8>(dst, at))
}

/// Dikey kenar, wd ≤ 8 (dav1d `lpf_h_sb` `FILTER 4/6/8`): satır başına yalnız
/// `x − 4 .. x + 4` okunur; 32 satır × 8 bayt üç aşamalı şerit içi devrikle sekiz
/// sütun vektörüne (`p3..q3`) çevrilir, ortak gövdeyle süzülüp geri devrilir.
/// `n_rows` = `4 · n_units` (`≤ 32`); çağıran `x ≥ 8` ve `en ≤ 2`'yi denetledi.
#[target_feature(enable = "avx2")]
fn lpf_h_dar_avx2<const PLANE: usize>(
    dst: &mut [u8],
    stride: usize,
    x: usize,
    row0: usize,
    b: &BirimVek,
    n_rows: usize,
) -> bool {
    let Some(son) = (row0 + n_rows - 1)
        .checked_mul(stride)
        .and_then(|v| v.checked_add(x + 4))
    else {
        return false;
    };
    if son > dst.len() || n_rows == 0 || n_rows > 32 {
        return false;
    }
    let e = yay(b.e);
    let iv = yay(b.i);
    let h = yay(b.h);
    let (act, wide, _) = maskeler::<PLANE>(yay(b.kod));
    let base = row0 * stride + x - 4;
    let z = _mm256_setzero_si256();
    // Satır `r` şerit 0'ın alt 8 baytında, satır `16 + r` şerit 1'in alt 8 baytında.
    // 1: satır çiftleri (16 bit: sütun c, satır 2i/2i+1), yüklemeyle birlikte (bkz.
    // `lpf_h_genis_avx2`: iki yarıdan kurulan satır vektörleri hemen tüketilir).
    let mut s1 = [z; 8];
    let tam = n_rows == 32;
    if tam {
        // Tam parça: pencere bir kez denetlenir, satırlar açık sırayla (bkz. `lpf_h_genis_avx2`).
        let Some(w) = mem::Satirlar::<32, 8>::yeni(dst, base, stride) else {
            return false;
        };
        macro_rules! yukle {
            ($($i:literal)*) => {$(
                let a = _mm256_inserti128_si256::<1>(
                    _mm256_castsi128_si256(satir8(w.satir::<8>(2 * $i))),
                    satir8(w.satir::<8>(16 + 2 * $i)),
                );
                let c = _mm256_inserti128_si256::<1>(
                    _mm256_castsi128_si256(satir8(w.satir::<8>(2 * $i + 1))),
                    satir8(w.satir::<8>(17 + 2 * $i)),
                );
                s1[$i] = _mm256_unpacklo_epi8(a, c);
            )*};
        }
        yukle!(0 1 2 3 4 5 6 7);
    } else {
        macro_rules! satir {
            ($j:expr) => {{
                let j: usize = $j;
                if j < n_rows {
                    yukle8(dst, base + j * stride)
                } else {
                    _mm_setzero_si128()
                }
            }};
        }
        for (i, v) in s1.iter_mut().enumerate() {
            let a = _mm256_inserti128_si256::<1>(
                _mm256_castsi128_si256(satir!(2 * i)),
                satir!(16 + 2 * i),
            );
            let c = _mm256_inserti128_si256::<1>(
                _mm256_castsi128_si256(satir!(2 * i + 1)),
                satir!(17 + 2 * i),
            );
            *v = _mm256_unpacklo_epi8(a, c);
        }
    }
    // 2: dört satırlık gruplar (32 bit): t[2g] sütun 0–3, t[2g+1] sütun 4–7.
    let mut t = [z; 8];
    for g in 0..4 {
        t[2 * g] = _mm256_unpacklo_epi16(s1[2 * g], s1[2 * g + 1]);
        t[2 * g + 1] = _mm256_unpackhi_epi16(s1[2 * g], s1[2 * g + 1]);
    }
    // 3: sekiz satırlık gruplar (64 bit): u[4h + 2k + j] = sütun 4h + 2j (+1), satır 8k..8k+7.
    let mut u = [z; 8];
    for hh in 0..2 {
        for k in 0..2 {
            let (a, c) = (t[2 * (2 * k) + hh], t[2 * (2 * k + 1) + hh]);
            u[4 * hh + 2 * k] = _mm256_unpacklo_epi32(a, c);
            u[4 * hh + 2 * k + 1] = _mm256_unpackhi_epi32(a, c);
        }
    }
    // 4: sütun vektörleri; `o[3 + c]` = sütun c (`p3..q3`).
    let mut o = [z; 14];
    for hh in 0..2 {
        for j in 0..2 {
            let (lo, hi) = (u[4 * hh + j], u[4 * hh + 2 + j]);
            o[3 + 4 * hh + 2 * j] = _mm256_unpacklo_epi64(lo, hi);
            o[3 + 4 * hh + 2 * j + 1] = _mm256_unpackhi_epi64(lo, hi);
        }
    }
    let (w0, w1) = g_suz!(PLANE, &mut o, e, iv, h, act, wide, z);
    if w0 >= w1 {
        return true;
    }
    // Geri devrik: 1) sütun çiftleri (16 bit: satır r), 2) dört sütun (32 bit),
    // 3) satır başına 8 bayt (64 bit: her yazmaçta şerit başına iki satır).
    let mut a = [z; 8];
    for k in 0..4 {
        a[k] = _mm256_unpacklo_epi8(o[3 + 2 * k], o[3 + 2 * k + 1]);
        a[4 + k] = _mm256_unpackhi_epi8(o[3 + 2 * k], o[3 + 2 * k + 1]);
    }
    let mut bb = [z; 8];
    for yarim in 0..2 {
        for m in 0..2 {
            let (p, q) = (a[4 * yarim + 2 * m], a[4 * yarim + 2 * m + 1]);
            bb[4 * yarim + m] = _mm256_unpacklo_epi16(p, q);
            bb[4 * yarim + 2 + m] = _mm256_unpackhi_epi16(p, q);
        }
    }
    // `yaz!(r, v)`: `v` şerit 0'ında satır `r`, `r + 1` (alt / üst 8 bayt), şerit 1'inde
    // `16 + r`, `17 + r`.
    macro_rules! sakla {
        ($yaz:ident) => {{
            for yarim in 0..2 {
                for q in 0..2 {
                    let (p0, p1) = (bb[4 * yarim + 2 * q], bb[4 * yarim + 2 * q + 1]);
                    let r0 = 8 * yarim + 4 * q;
                    $yaz!(r0, _mm256_unpacklo_epi32(p0, p1));
                    $yaz!(r0 + 2, _mm256_unpackhi_epi32(p0, p1));
                }
            }
        }};
    }
    if tam {
        let Some(mut w) = mem::SatirlarMut::<32, 8>::yeni(dst, base, stride) else {
            return false;
        };
        macro_rules! yaz32 {
            ($r:expr, $v:expr) => {{
                let (r, v): (usize, __m256i) = ($r, $v);
                let alt = _mm256_castsi256_si128(v);
                let ust = _mm256_extracti128_si256::<1>(v);
                mem::store_u8x8(w.satir_mut::<8>(r), alt);
                mem::store_u8x8(w.satir_mut::<8>(r + 1), _mm_unpackhi_epi64(alt, alt));
                mem::store_u8x8(w.satir_mut::<8>(16 + r), ust);
                mem::store_u8x8(w.satir_mut::<8>(17 + r), _mm_unpackhi_epi64(ust, ust));
            }};
        }
        sakla!(yaz32);
    } else {
        let n = n_rows;
        macro_rules! yaz_n {
            ($r:expr, $v:expr) => {{
                let (r, v): (usize, __m256i) = ($r, $v);
                let alt = _mm256_castsi256_si128(v);
                let ust = _mm256_extracti128_si256::<1>(v);
                for (rr, w) in [
                    (r, alt),
                    (r + 1, _mm_unpackhi_epi64(alt, alt)),
                    (16 + r, ust),
                    (17 + r, _mm_unpackhi_epi64(ust, ust)),
                ] {
                    if rr < n {
                        mem::store_u8x8(mem::chunk_mut::<u8, 8>(dst, base + rr * stride), w);
                    }
                }
            }};
        }
        sakla!(yaz_n);
    }
    true
}
