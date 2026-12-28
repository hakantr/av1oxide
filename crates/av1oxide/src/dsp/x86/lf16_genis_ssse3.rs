//! 16 bpc geniş (8 şeritli, `u16` aritmetikli) loop filter çekirdeği, SSSE3.
//!
//! [`super::lf16_genis`] AVX2 yolunun 128 bit karşılığı (dav1d `lpf_{h,v}_sb_*_16bpc_ssse3`
//! yöntemi): bir kenar satırının ya da sütununun iki birimi (8 piksel) tek xmm yazmacında
//! süzülür; süzgeç genişliği şerit (`0x0000`/`0xFFFF`) maskeleriyle seçilir. Birim kurulumu
//! 8 bpc SSSE3 yolundan ([`super::lf_genis_ssse3::birim_kur4`], dört birim) gelir; seçilen
//! yarının (iki birim) baytları `pshufb` ile `u16` şeritlerine yayılır, `E`/`I`/`H` bit
//! derinliğine kaydırılır. `pblendvb` (SSE4.1) yerine and/andnot/or, `ptest` yerine
//! `pmovmskb` kullanılır.
//!
//! Aynı eşikle karşılaştırılan farklar önce `pmaxsw` ile birleşir (`a ≤ t ∧ b ≤ t ⇔
//! max(a, b) ≤ t`; geniş olmayan şeritlerde iç basamak farkları sıfırlanır). Dar süzgeçte
//! (dav1d FILTER 4) `f` kullanım maskesiyle sıfırlanır: maske dışındaki şeritlerde
//! `f1 = f2 = (f1 + 1) >> 1 = 0` olur ve çıktı `[0, 2^BPC − 1]`'e kırpılmış girdidir
//! (çözücü pikselleri bu aralıktadır).
//!
//! Dikey kenarda (`lpf_h_sb`) sekiz satır 8×8 `u16` devrikle sütun vektörlerine çevrilir
//! (her vektörde sekiz satır, sırayla); wd16'da sol (`x − 8 .. x`) ve sağ (`x .. x + 8`)
//! yarılar ayrı devrilir. İki birimin ikisi de dar (wd4) ise yalnız `p1..q1` okunur, süzülür
//! ve yazılır ([`lpf_h_dar16_ssse3`], [`lpf_v_dar16_ssse3`]).
//!
//! Sınır-güvenli: satırlar sabit boyutlu pencere sarmalayıcılarıyla (`mem`) okunur ve
//! yazılır; erişim sınırı aşacaksa işlev `false` döner ve çağıran birimleri kenar başına
//! yoldan işler.

#![forbid(unsafe_code)]
#![allow(clippy::too_many_arguments, clippy::needless_range_loop)]

use core::arch::x86_64::{
    __m128i, _mm_abs_epi16, _mm_add_epi16, _mm_and_si128, _mm_andnot_si128, _mm_cmpeq_epi16,
    _mm_cmpgt_epi16, _mm_cvtsi128_si32, _mm_max_epi16, _mm_min_epi16, _mm_movemask_epi8,
    _mm_or_si128, _mm_set_epi64x, _mm_set1_epi16, _mm_setr_epi8, _mm_setzero_si128,
    _mm_shuffle_epi8, _mm_slli_epi16, _mm_srai_epi16, _mm_srli_epi16, _mm_srli_si128,
    _mm_sub_epi16, _mm_unpackhi_epi16, _mm_unpackhi_epi32, _mm_unpackhi_epi64, _mm_unpacklo_epi16,
    _mm_unpacklo_epi32, _mm_unpacklo_epi64,
};

use super::lf_genis_ssse3::BirimVek4;
use crate::dsp::x86::mem;

/// İki birimin (dörtte bir parça) şerit değerleri: maskeler ve bit derinliğine kaydırılmış
/// `E`/`I`/`H`; `en` iki birimdeki en büyük kod (2 veya 3).
#[derive(Clone, Copy)]
struct Birim8 {
    act: __m128i,
    wide: __m128i,
    w16: __m128i,
    e: __m128i,
    iv: __m128i,
    h: __m128i,
    en: u8,
}

/// `[b0×4, b1×4]` (alt iki bayt) baytlarını 8 `u16` şeride yayar.
#[target_feature(enable = "ssse3")]
#[inline]
fn yay8(x: __m128i) -> __m128i {
    _mm_shuffle_epi8(
        x,
        _mm_setr_epi8(
            0, -128, 0, -128, 0, -128, 0, -128, 1, -128, 1, -128, 1, -128, 1, -128,
        ),
    )
}

/// `BPC − 8` bit sola kaydırma (`BPC ∈ {10, 12}`).
#[target_feature(enable = "ssse3")]
#[inline]
fn kaydir_bd<const BPC: u32>(x: __m128i) -> __m128i {
    if BPC == 10 {
        _mm_slli_epi16::<2>(x)
    } else {
        _mm_slli_epi16::<4>(x)
    }
}

/// `x`'in `yari` (0: birim 0–1, 1: birim 2–3) iki baytı (alt 2 bayt).
#[target_feature(enable = "ssse3")]
#[inline]
fn ikili(x: __m128i, yari: usize) -> __m128i {
    if yari == 0 { x } else { _mm_srli_si128::<2>(x) }
}

/// `b`'nin `yari` iki biriminin kod baytları (`0..=3`): bit 1 → kod ≥ 2, bit 0 ve bit 1 →
/// kod 3.
#[target_feature(enable = "ssse3")]
#[inline]
fn kod2(b: &BirimVek4, yari: usize) -> u32 {
    (_mm_cvtsi128_si32(b.kod) as u32 >> (16 * yari)) & 0xFFFF
}

/// `b`'nin `yari` iki birimi; `kb` = [`kod2`], en az bir birimin kodu ≥ 2'dir.
#[target_feature(enable = "ssse3")]
#[inline]
fn birim8<const BPC: u32, const PLANE: usize>(b: &BirimVek4, yari: usize, kb: u32) -> Birim8 {
    let sec = |x: __m128i| ikili(x, yari);
    let en = if kb & (kb >> 1) & 0x0101 != 0 { 3 } else { 2 };
    let kod = yay8(sec(b.kod));
    let z = _mm_setzero_si128();
    let w16 = if PLANE == 0 {
        _mm_cmpeq_epi16(kod, _mm_set1_epi16(3))
    } else {
        z
    };
    Birim8 {
        act: _mm_cmpgt_epi16(kod, z),
        wide: _mm_cmpgt_epi16(kod, _mm_set1_epi16(1)),
        w16,
        e: kaydir_bd::<BPC>(yay8(sec(b.e))),
        iv: kaydir_bd::<BPC>(yay8(sec(b.i))),
        h: kaydir_bd::<BPC>(yay8(sec(b.h))),
        en,
    }
}

#[target_feature(enable = "ssse3")]
#[inline]
fn fark16(a: __m128i, b: __m128i) -> __m128i {
    _mm_abs_epi16(_mm_sub_epi16(a, b))
}

#[target_feature(enable = "ssse3")]
#[inline]
fn hic(m: __m128i) -> bool {
    _mm_movemask_epi8(m) == 0
}

/// `m` şeritlerinde `b`, diğerlerinde `a`.
#[target_feature(enable = "ssse3")]
#[inline]
fn sec(m: __m128i, a: __m128i, b: __m128i) -> __m128i {
    _mm_or_si128(_mm_and_si128(m, b), _mm_andnot_si128(m, a))
}

/// `s + a + b − c − d` (kayan toplam adımı; `u16` sarmalı, sonuç `< 2^16`).
#[target_feature(enable = "ssse3")]
#[inline]
fn kaydir(s: __m128i, a: __m128i, b: __m128i, c: __m128i, d: __m128i) -> __m128i {
    _mm_sub_epi16(_mm_add_epi16(s, _mm_add_epi16(a, b)), _mm_add_epi16(c, d))
}

#[target_feature(enable = "ssse3")]
#[inline]
fn t16(a: __m128i, b: __m128i) -> __m128i {
    _mm_add_epi16(a, b)
}

// Süzgeç parçaları makrodur: `fn` olarak satır dışı kalınca 14 xmm'lik dizi çağrı
// sınırında yığına iner (bkz. `lf_genis`).

/// Dar süzgeç (dav1d `loop_filter` wd4 dalı, FILTER 4 yöntemi): `[p1, p0, q0, q1]` → süzülmüş
/// dörtlü. `f` `use4` ile maskelenir, çıktı her şeritte `[0, 2^BPC − 1]`'e kırpılır; `m10` =
/// `max(|p1 − p0|, |q1 − q0|)`.
macro_rules! s_dar {
    ($bpc:expr, $p:expr, $m10:expr, $h:expr, $use4:expr) => {{
        let [p1, p0, q0, q1]: [__m128i; 4] = $p;
        let (m10, h, use4): (__m128i, __m128i, __m128i) = ($m10, $h, $use4);
        let s = $bpc - 8;
        let hev = _mm_cmpgt_epi16(m10, h);
        let z = _mm_setzero_si128();
        let cmin = _mm_set1_epi16((-128i32 << s) as i16);
        let cmax = _mm_set1_epi16(((128i32 << s) - 1) as i16);
        let pmax = _mm_set1_epi16(((1i32 << $bpc) - 1) as i16);
        let kirp = |v: __m128i| _mm_min_epi16(_mm_max_epi16(v, cmin), cmax);
        let px = |v: __m128i| _mm_min_epi16(_mm_max_epi16(v, z), pmax);
        let f = _mm_and_si128(kirp(_mm_sub_epi16(p1, q1)), hev);
        let d = _mm_sub_epi16(q0, p0);
        let f = _mm_and_si128(
            kirp(_mm_add_epi16(_mm_add_epi16(d, d), _mm_add_epi16(d, f))),
            use4,
        );
        let f1 = _mm_srai_epi16::<3>(_mm_min_epi16(_mm_add_epi16(f, _mm_set1_epi16(4)), cmax));
        let f2 = _mm_srai_epi16::<3>(_mm_min_epi16(_mm_add_epi16(f, _mm_set1_epi16(3)), cmax));
        let fo = _mm_andnot_si128(
            hev,
            _mm_srai_epi16::<1>(_mm_add_epi16(f1, _mm_set1_epi16(1))),
        );
        [
            px(_mm_add_epi16(p1, fo)),
            px(_mm_add_epi16(p0, f2)),
            px(_mm_sub_epi16(q0, f1)),
            px(_mm_sub_epi16(q1, fo)),
        ]
    }};
}

/// Dar (wd4) kenarın tamamı: `[p1, p0, q0, q1]` ve birimler → süzülmüş dörtlü; süzülecek şerit
/// yoksa `None`.
#[target_feature(enable = "ssse3")]
#[inline]
fn dar4<const BPC: u32>(p: [__m128i; 4], b: &BirimVek4, yari: usize) -> Option<[__m128i; 4]> {
    let [p1, p0, q0, q1] = p;
    let u = |x: __m128i| yay8(ikili(x, yari));
    let m10 = _mm_max_epi16(fark16(p1, p0), fark16(q1, q0));
    let a00 = fark16(p0, q0);
    let kenar = _mm_add_epi16(_mm_add_epi16(a00, a00), _mm_srli_epi16::<1>(fark16(p1, q1)));
    let kotu = _mm_or_si128(
        _mm_cmpgt_epi16(m10, kaydir_bd::<BPC>(u(b.i))),
        _mm_cmpgt_epi16(kenar, kaydir_bd::<BPC>(u(b.e))),
    );
    let act = _mm_cmpgt_epi16(u(b.kod), _mm_setzero_si128());
    let fm = _mm_andnot_si128(kotu, act);
    if hic(fm) {
        return None;
    }
    let h = kaydir_bd::<BPC>(u(b.h));
    Some(s_dar!(BPC, [p1, p0, q0, q1], m10, h, fm))
}

/// Luma wd8 düz süzgeci: `m` şeritlerinde `p2..q2` (kayan toplam).
macro_rules! s_duz8 {
    ($o:expr, $m:expr) => {{
        let o: &mut [__m128i; 14] = $o;
        let m: __m128i = $m;
        let (p3, p2, p1, p0) = (o[3], o[4], o[5], o[6]);
        let (q0, q1, q2, q3) = (o[7], o[8], o[9], o[10]);
        let sh = |v: __m128i| _mm_srli_epi16::<3>(v);
        // 3·p3 + 2·p2 + p1 + p0 + q0 + 4
        let mut s = t16(
            t16(t16(t16(p3, p3), p3), t16(p2, p2)),
            t16(t16(p1, p0), t16(q0, _mm_set1_epi16(4))),
        );
        let r0 = sh(s);
        s = kaydir(s, p1, q1, p3, p2);
        let r1 = sh(s);
        s = kaydir(s, p0, q2, p3, p1);
        let r2 = sh(s);
        s = kaydir(s, q0, q3, p3, p0);
        let r3 = sh(s);
        s = kaydir(s, q1, q3, p2, q0);
        let r4 = sh(s);
        s = kaydir(s, q2, q3, p1, q1);
        let r5 = sh(s);
        o[4] = sec(m, o[4], r0);
        o[5] = sec(m, o[5], r1);
        o[6] = sec(m, o[6], r2);
        o[7] = sec(m, o[7], r3);
        o[8] = sec(m, o[8], r4);
        o[9] = sec(m, o[9], r5);
    }};
}

/// Kroma wd6 düz süzgeci: `m` şeritlerinde `p1..q1` (kayan toplam).
macro_rules! s_duz6 {
    ($o:expr, $m:expr) => {{
        let o: &mut [__m128i; 14] = $o;
        let m: __m128i = $m;
        let (p2, p1, p0, q0, q1, q2) = (o[4], o[5], o[6], o[7], o[8], o[9]);
        let sh = |v: __m128i| _mm_srli_epi16::<3>(v);
        // 3·p2 + 2·p1 + 2·p0 + q0 + 4
        let p10 = t16(p1, p0);
        let mut s = t16(
            t16(t16(t16(p2, p2), p2), t16(p10, p10)),
            t16(q0, _mm_set1_epi16(4)),
        );
        let r0 = sh(s);
        s = kaydir(s, q0, q1, p2, p2);
        let r1 = sh(s);
        s = kaydir(s, q1, q2, p2, p1);
        let r2 = sh(s);
        s = kaydir(s, q2, q2, p1, p0);
        let r3 = sh(s);
        o[5] = sec(m, o[5], r0);
        o[6] = sec(m, o[6], r1);
        o[7] = sec(m, o[7], r2);
        o[8] = sec(m, o[8], r3);
    }};
}

/// Luma wd16 düz süzgeci: `m` şeritlerinde `p5..q5` (kayan toplam; en büyük ara
/// toplam `16 · 4095 + 8 < 2^16`, `u16` sarmalı ve mantıksal kaydırma).
macro_rules! s_duz16 {
    ($o:expr, $m:expr) => {{
        let o: &mut [__m128i; 14] = $o;
        let m: __m128i = $m;
        let (p6, p5, p4, p3, p2, p1, p0) = (o[0], o[1], o[2], o[3], o[4], o[5], o[6]);
        let (q0, q1, q2, q3, q4, q5, q6) = (o[7], o[8], o[9], o[10], o[11], o[12], o[13]);
        let sh = |v: __m128i| _mm_srli_epi16::<4>(v);
        // 7·p6 + 2·p5 + 2·p4 + p3 + p2 + p1 + p0 + q0 + 8
        let p6x2 = t16(p6, p6);
        let p6x4 = t16(p6x2, p6x2);
        let p54 = t16(p5, p4);
        let mut s = t16(
            t16(
                t16(_mm_sub_epi16(t16(p6x4, p6x4), p6), t16(p54, p54)),
                t16(p3, p2),
            ),
            t16(t16(p1, p0), t16(q0, _mm_set1_epi16(8))),
        );
        let mut r = [p5; 12];
        r[0] = sh(s);
        s = _mm_sub_epi16(t16(s, t16(p3, q1)), p6x2);
        r[1] = sh(s);
        s = kaydir(s, p2, q2, p6, p5);
        r[2] = sh(s);
        s = kaydir(s, p1, q3, p6, p4);
        r[3] = sh(s);
        s = kaydir(s, p0, q4, p6, p3);
        r[4] = sh(s);
        s = kaydir(s, q0, q5, p6, p2);
        r[5] = sh(s);
        s = kaydir(s, q1, q6, p6, p1);
        r[6] = sh(s);
        s = kaydir(s, q2, q6, p5, p0);
        r[7] = sh(s);
        s = kaydir(s, q3, q6, p4, q0);
        r[8] = sh(s);
        s = kaydir(s, q4, q6, p3, q1);
        r[9] = sh(s);
        s = kaydir(s, q5, q6, p2, q2);
        r[10] = sh(s);
        s = kaydir(s, q6, q6, p1, q3);
        r[11] = sh(s);
        for j in 0..12 {
            o[1 + j] = sec(m, o[1 + j], r[j]);
        }
    }};
}

/// Ortak süzgeç gövdesi: `$o` (`0 = p6 … 13 = q6`) yerinde süzülür; değişen aralık
/// `(w0, w1)` döner (`w0 >= w1`: değişiklik yok).
macro_rules! s_suz {
    ($bpc:expr, $plane:expr, $o:expr, $u:expr) => {{
        let u: Birim8 = $u;
        let o: &mut [__m128i; 14] = $o;
        'suz: {
            let r = &*o;
            let (p3, p2, p1, p0) = (r[3], r[4], r[5], r[6]);
            let (q0, q1, q2, q3) = (r[7], r[8], r[9], r[10]);
            let z = _mm_setzero_si128();
            let f = _mm_set1_epi16(1i16 << ($bpc - 8));
            let m10 = _mm_max_epi16(fark16(p1, p0), fark16(q1, q0));
            let a00 = fark16(p0, q0);
            let kenar = _mm_add_epi16(_mm_add_epi16(a00, a00), _mm_srli_epi16::<1>(fark16(p1, q1)));
            // fm: etkin ve |p1 − p0|, |q1 − q0| ≤ I, 2|p0 − q0| + |p1 − q1|/2 ≤ E
            // (geniş şeritlerde ayrıca iç basamaklar ≤ I; geniş olmayanlarda sıfırlanır).
            let mut m21 = _mm_max_epi16(fark16(p2, p1), fark16(q2, q1));
            let mut mf = _mm_max_epi16(m10, _mm_max_epi16(fark16(p2, p0), fark16(q2, q0)));
            if $plane == 0 {
                m21 = _mm_max_epi16(m21, _mm_max_epi16(fark16(p3, p2), fark16(q3, q2)));
                mf = _mm_max_epi16(mf, _mm_max_epi16(fark16(p3, p0), fark16(q3, q0)));
            }
            let mi = _mm_max_epi16(m10, _mm_and_si128(m21, u.wide));
            let flat8in = _mm_andnot_si128(_mm_cmpgt_epi16(mf, f), u.wide);
            let kotu = _mm_or_si128(_mm_cmpgt_epi16(mi, u.iv), _mm_cmpgt_epi16(kenar, u.e));
            let fm = _mm_andnot_si128(kotu, u.act);
            if hic(fm) {
                break 'suz (0usize, 0usize);
            }
            let mut use16 = z;
            if $plane == 0 && u.en > 2 {
                let (p6, p5, p4) = (r[0], r[1], r[2]);
                let (q4, q5, q6) = (r[11], r[12], r[13]);
                let mo = _mm_max_epi16(
                    _mm_max_epi16(
                        _mm_max_epi16(fark16(p6, p0), fark16(p5, p0)),
                        fark16(p4, p0),
                    ),
                    _mm_max_epi16(
                        _mm_max_epi16(fark16(q4, q0), fark16(q5, q0)),
                        fark16(q6, q0),
                    ),
                );
                use16 = _mm_andnot_si128(
                    _mm_cmpgt_epi16(mo, f),
                    _mm_and_si128(_mm_and_si128(fm, u.w16), flat8in),
                );
            }
            let use_flat = _mm_andnot_si128(use16, _mm_and_si128(fm, flat8in));
            let use4 = _mm_andnot_si128(_mm_or_si128(use_flat, use16), fm);
            if !hic(use4) {
                let y = s_dar!($bpc, [p1, p0, q0, q1], m10, u.h, use4);
                o[5..9].copy_from_slice(&y);
            }
            let flat_var = !hic(use_flat);
            if flat_var {
                if $plane == 0 {
                    s_duz8!(o, use_flat);
                } else {
                    s_duz6!(o, use_flat);
                }
            }
            if !hic(use16) {
                s_duz16!(o, use16);
                (1, 13)
            } else if flat_var && $plane == 0 {
                (4, 10)
            } else {
                (5, 9)
            }
        }
    }};
}

/// Yatay kenar (dav1d `lpf_v_sb`): `row` (= 4·gy) satırının üstündeki kenarı
/// `x0..x0 + 8` pikselleri boyunca süzer (`b`'nin `yari` iki birimi). Erişim sınırı
/// aşacaksa `false` (çağıran kenar başına yola düşer).
#[target_feature(enable = "ssse3")]
pub(super) fn lpf_v_genis16_ssse3<const BPC: u32, const PLANE: usize>(
    dst: &mut [u8],
    stride: usize,
    row: usize,
    x0: usize,
    b: &BirimVek4,
    yari: usize,
) -> bool {
    const { assert!(BPC == 10 || BPC == 12) };
    let kb = kod2(b, yari);
    if kb & 0x0202 == 0 {
        return kb == 0 || lpf_v_dar16_ssse3::<BPC>(dst, stride, row, x0, b, yari);
    }
    let u = birim8::<BPC, PLANE>(b, yari, kb);
    let back = match (PLANE, u.en) {
        (0, 3) => 7usize,
        (0, _) => 4,
        _ => 3,
    };
    if row < back || stride > (1 << 40) || x0 > (1 << 40) {
        return false;
    }
    let bx = 2 * x0;
    let mut r = [_mm_setzero_si128(); 14];
    // Satır kümesi `en`'e göre sabittir; `k` satırları (`row + k − 7`) tek denetimli
    // pencereden açık sırayla okunur / yazılır. `$ilk`: pencerenin ilk `k`'sı, `$n`: satır sayısı.
    macro_rules! oku {
        ($ilk:literal, $n:literal; $($k:literal)*) => {{
            let Some(w) =
                mem::Satirlar::<$n, 16>::yeni(dst, (row + $ilk - 7) * stride + bx, stride)
            else {
                return false;
            };
            $(r[$k] = mem::load_u8x16(w.satir::<16>($k - $ilk));)*
        }};
    }
    match (PLANE, u.en) {
        (0, 3) => oku!(0, 14; 0 1 2 3 4 5 6 7 8 9 10 11 12 13),
        (0, _) => oku!(3, 8; 3 4 5 6 7 8 9 10),
        _ => oku!(4, 6; 4 5 6 7 8 9),
    }
    let (w0, w1) = s_suz!(BPC, PLANE, &mut r, u);
    macro_rules! yaz {
        ($ilk:literal, $n:literal; $($k:literal)*) => {{
            let Some(mut w) =
                mem::SatirlarMut::<$n, 16>::yeni(dst, (row + $ilk - 7) * stride + bx, stride)
            else {
                return false;
            };
            $(mem::store_u8x16(w.satir_mut::<16>($k - $ilk), r[$k]);)*
        }};
    }
    // `s_suz` aralıkları: (1, 13) wd16, (4, 10) luma düz 8, (5, 9) dar / kroma düz 6.
    match (w0, w1) {
        (1, 13) => yaz!(1, 12; 1 2 3 4 5 6 7 8 9 10 11 12),
        (4, 10) => yaz!(4, 6; 4 5 6 7 8 9),
        (5, 9) => yaz!(5, 4; 5 6 7 8),
        _ => {}
    }
    true
}

/// İki dar (wd4) birimin yatay kenarı: yalnız `row − 2 .. row + 2` satırları okunur ve yazılır.
/// Erişim sınırı aşacaksa `false`.
#[target_feature(enable = "ssse3")]
fn lpf_v_dar16_ssse3<const BPC: u32>(
    dst: &mut [u8],
    stride: usize,
    row: usize,
    x0: usize,
    b: &BirimVek4,
    yari: usize,
) -> bool {
    if row < 2 || stride > (1 << 40) || x0 > (1 << 40) {
        return false;
    }
    let Some(mut w) = mem::SatirlarMut::<4, 16>::yeni(dst, (row - 2) * stride + 2 * x0, stride)
    else {
        return false;
    };
    let mut p = [_mm_setzero_si128(); 4];
    for (k, v) in p.iter_mut().enumerate() {
        *v = mem::load_u8x16(w.satir_mut::<16>(k));
    }
    if let Some(y) = dar4::<BPC>(p, b, yari) {
        for (k, v) in y.into_iter().enumerate() {
            mem::store_u8x16(w.satir_mut::<16>(k), v);
        }
    }
    true
}

/// İki dar (wd4) birimin dikey kenarı: satır başına yalnız `x − 2 .. x + 2` (8 bayt) okunur ve
/// yazılır; sekiz satırın dört sütunu, 8×8 yerine 8×4 devrikle vektörlere alınır. Erişim sınırı
/// aşacaksa `false`.
#[target_feature(enable = "ssse3")]
fn lpf_h_dar16_ssse3<const BPC: u32>(
    dst: &mut [u8],
    stride: usize,
    x: usize,
    row0: usize,
    b: &BirimVek4,
    yari: usize,
) -> bool {
    if x < 2 || stride > (1 << 40) || x > (1 << 40) || row0 > (1 << 40) {
        return false;
    }
    let Some(mut w) = mem::SatirlarMut::<8, 8>::yeni(dst, row0 * stride + 2 * (x - 2), stride)
    else {
        return false;
    };
    // `a[k]` = satır `[k, k + 4]`, satır başına `p1 p0 q0 q1`.
    let mut a = [_mm_setzero_si128(); 4];
    for (k, v) in a.iter_mut().enumerate() {
        let mut r = |y: usize| i64::from_le_bytes(*w.satir_mut::<8>(y));
        let (r0, r1) = (r(k), r(k + 4));
        *v = _mm_set_epi64x(r1, r0);
    }
    let (l0, h0) = (
        _mm_unpacklo_epi16(a[0], a[1]),
        _mm_unpackhi_epi16(a[0], a[1]),
    );
    let (l1, h1) = (
        _mm_unpacklo_epi16(a[2], a[3]),
        _mm_unpackhi_epi16(a[2], a[3]),
    );
    let (p_u, p_a) = (_mm_unpacklo_epi32(l0, l1), _mm_unpacklo_epi32(h0, h1));
    let (q_u, q_a) = (_mm_unpackhi_epi32(l0, l1), _mm_unpackhi_epi32(h0, h1));
    let p = [
        _mm_unpacklo_epi64(p_u, p_a),
        _mm_unpackhi_epi64(p_u, p_a),
        _mm_unpacklo_epi64(q_u, q_a),
        _mm_unpackhi_epi64(q_u, q_a),
    ];
    let Some([p1, p0, q0, q1]) = dar4::<BPC>(p, b, yari) else {
        return true;
    };
    let (pl, ph) = (_mm_unpacklo_epi16(p1, p0), _mm_unpackhi_epi16(p1, p0));
    let (ql, qh) = (_mm_unpacklo_epi16(q0, q1), _mm_unpackhi_epi16(q0, q1));
    // `y[k]` = satır `[2k, 2k + 1]`.
    let y = [
        _mm_unpacklo_epi32(pl, ql),
        _mm_unpackhi_epi32(pl, ql),
        _mm_unpacklo_epi32(ph, qh),
        _mm_unpackhi_epi32(ph, qh),
    ];
    for (k, v) in y.into_iter().enumerate() {
        mem::store_u8x8(w.satir_mut::<8>(2 * k), v);
        mem::store_u8x8(w.satir_mut::<8>(2 * k + 1), _mm_unpackhi_epi64(v, v));
    }
    true
}

/// 8×8 `u16` devrik (iki kez uygulanınca kimlik).
macro_rules! d8x8 {
    ($a:expr) => {{
        let a: [__m128i; 8] = $a;
        let l0 = _mm_unpacklo_epi16(a[0], a[1]);
        let l1 = _mm_unpacklo_epi16(a[2], a[3]);
        let l2 = _mm_unpacklo_epi16(a[4], a[5]);
        let l3 = _mm_unpacklo_epi16(a[6], a[7]);
        let h0 = _mm_unpackhi_epi16(a[0], a[1]);
        let h1 = _mm_unpackhi_epi16(a[2], a[3]);
        let h2 = _mm_unpackhi_epi16(a[4], a[5]);
        let h3 = _mm_unpackhi_epi16(a[6], a[7]);
        let la = _mm_unpacklo_epi32(l0, l1);
        let lb = _mm_unpackhi_epi32(l0, l1);
        let lc = _mm_unpacklo_epi32(l2, l3);
        let ld = _mm_unpackhi_epi32(l2, l3);
        let ha = _mm_unpacklo_epi32(h0, h1);
        let hb = _mm_unpackhi_epi32(h0, h1);
        let hc = _mm_unpacklo_epi32(h2, h3);
        let hd = _mm_unpackhi_epi32(h2, h3);
        [
            _mm_unpacklo_epi64(la, lc),
            _mm_unpackhi_epi64(la, lc),
            _mm_unpacklo_epi64(lb, ld),
            _mm_unpackhi_epi64(lb, ld),
            _mm_unpacklo_epi64(ha, hc),
            _mm_unpackhi_epi64(ha, hc),
            _mm_unpacklo_epi64(hb, hd),
            _mm_unpackhi_epi64(hb, hd),
        ]
    }};
}

/// Dikey kenar (dav1d `lpf_h_sb`): `x` (= 4·gx, `≥ 4`) sütununun solundaki kenarı
/// `row0..row0 + 8` satırları boyunca süzer (`b`'nin `yari` iki birimi). wd ≤ 8'de
/// satır başına `x − 4 .. x + 4` (16 bayt), wd16'da `x − 8 .. x + 8` (32 bayt) okunur.
/// Erişim sınırı aşacaksa `false`.
#[target_feature(enable = "ssse3")]
pub(super) fn lpf_h_genis16_ssse3<const BPC: u32, const PLANE: usize>(
    dst: &mut [u8],
    stride: usize,
    x: usize,
    row0: usize,
    b: &BirimVek4,
    yari: usize,
) -> bool {
    const { assert!(BPC == 10 || BPC == 12) };
    let kb = kod2(b, yari);
    if kb & 0x0202 == 0 {
        return kb == 0 || lpf_h_dar16_ssse3::<BPC>(dst, stride, x, row0, b, yari);
    }
    let u = birim8::<BPC, PLANE>(b, yari, kb);
    // wd ≤ 8 (`en = 2`) x − 4'ten, wd16 x − 8'den okur.
    if x < 4 || (u.en > 2 && x < 8) || stride > (1 << 40) || x > (1 << 40) || row0 > (1 << 40) {
        return false;
    }
    let z = _mm_setzero_si128();
    // Dar kenarda `o[3..11]` dolu, kenar sütunları sıfır; wd16 dalı kapalı olduğundan
    // süzgeç onlara dokunmaz.
    let genis = u.en > 2;
    let base = row0 * stride + 2 * (x - if genis { 8 } else { 4 });
    let mut o = [z; 14];
    let (mut p7, mut q7) = (z, z);
    if genis {
        let Some(w) = mem::Satirlar::<8, 32>::yeni(dst, base, stride) else {
            return false;
        };
        let mut sol = [z; 8];
        let mut sag = [z; 8];
        for r in 0..8 {
            let s = w.satir::<32>(r);
            sol[r] = mem::load_u8x16(mem::chunk::<u8, 16>(s, 0));
            sag[r] = mem::load_u8x16(mem::chunk::<u8, 16>(s, 16));
        }
        // sol sütunları: p7, p6..p0; sağ sütunları: q0..q6, q7.
        let cl = d8x8!(sol);
        let cr = d8x8!(sag);
        o[..7].copy_from_slice(&cl[1..]);
        o[7..].copy_from_slice(&cr[..7]);
        (p7, q7) = (cl[0], cr[7]);
    } else {
        let Some(w) = mem::Satirlar::<8, 16>::yeni(dst, base, stride) else {
            return false;
        };
        let mut a = [z; 8];
        for (r, v) in a.iter_mut().enumerate() {
            *v = mem::load_u8x16(w.satir::<16>(r));
        }
        let c = d8x8!(a);
        o[3..11].copy_from_slice(&c);
    }
    let (w0, w1) = s_suz!(BPC, PLANE, &mut o, u);
    if w0 >= w1 {
        return true;
    }
    if genis {
        let mut ol = [p7; 8];
        ol[1..].copy_from_slice(&o[..7]);
        let mut or = [q7; 8];
        or[..7].copy_from_slice(&o[7..]);
        let yl = d8x8!(ol);
        let yr = d8x8!(or);
        let Some(mut w) = mem::SatirlarMut::<8, 32>::yeni(dst, base, stride) else {
            return false;
        };
        for r in 0..8 {
            let s = w.satir_mut::<32>(r);
            mem::store_u8x16(mem::chunk_mut::<u8, 16>(s, 0), yl[r]);
            mem::store_u8x16(mem::chunk_mut::<u8, 16>(s, 16), yr[r]);
        }
    } else {
        let mut c2 = [z; 8];
        c2.copy_from_slice(&o[3..11]);
        let y = d8x8!(c2);
        let Some(mut w) = mem::SatirlarMut::<8, 16>::yeni(dst, base, stride) else {
            return false;
        };
        for (r, v) in y.iter().enumerate() {
            mem::store_u8x16(w.satir_mut::<16>(r), *v);
        }
    }
    true
}
