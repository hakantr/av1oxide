//! 8 bpc SGRPROJ (5×5 / 3×3 / karma) SSSE3 çekirdekleri: [`super::lr_avx2_sgr`] tasarımının
//! 8 piksellik (`xmm`) karşılığı (dav1d `looprestoration_sse.asm` yöntemi).
//!
//! Eski SSSE3 yapısına göre farklar:
//! - Kutu toplamları 16 bit (`sum`) ve 32 bit (`sumsq`) satır tamponlarındadır; 8 piksel / adım
//!   (eskiden 4'lük `i32` şeritleri, ayrı `A`/`B` dizileri).
//! - `a`/`b` çifti tek `dword`ta paketlidir; komşu ağırlıklandırma satırlar arası durumla
//!   (`222`/`343`, `565`) tek geçişte yapılır, ara tampon ve ikinci geçiş yoktur.
//! - Kaynak satır dolgu tamponuna, çıktı satırı yığın tamponuna kopyalanmaz: iç parçalar
//!   doğrudan satırdan okunur ve satıra yazılır; kenar parçaları `palignr`/`pshufb` ile kurulur.
//!
//! SSE4.1 olmadan:
//! - 32 bit çarpım (`pmulld`) yerine, çarpanın 16 bitlik olduğu yerlerde iki 16 bitlik yarı
//!   çarpımı (`pmullw` + `pmulhuw` + kaydırma) — [`mulld16`]; `9·q` / `25·q` kaydır-topla.
//! - `max(·, 0)` işaret maskesiyle; küçük negatif olmayan `dword`larda `min` yerine `pminsw`
//!   (üst sözcükler sıfır).
//! - `pmovzx` yerine sıfırla `punpckl*`.
//!
//! Satır tamponları, `a|b` halkaları, komşu durumları ve iş parçacığı yerel çalışma alanı
//! [`super::lr_avx512_sgr`] ile ortaktır (aynı düzen; 8'lik yığınlar 32'lik tamponlara sığar).
//! Tamponlardaki `sumsq` yarıları doğal sütun sırasındadır (bu modülün kendi düzeni; AVX2/AVX-512
//! çekirdekleri aynı çağrı içinde bu satırları okumaz).
//!
//! Bellek güvenliği: tüm yükleme/saklamalar `mem` sarmalayıcılarıyla yapılır; `lr_sozlesmesi`
//! dışındaki girdi bu çekirdeklere hiç ulaşmaz.

#![forbid(unsafe_code)]
#![allow(clippy::too_many_arguments, clippy::needless_range_loop)]

use core::arch::x86_64::{
    __m128i, _mm_add_epi8, _mm_add_epi16, _mm_add_epi32, _mm_alignr_epi8, _mm_and_si128,
    _mm_andnot_si128, _mm_cmpeq_epi32, _mm_cvtepi32_ps, _mm_cvtps_epi32, _mm_cvtsi32_si128,
    _mm_madd_epi16, _mm_min_epi16, _mm_min_epu8, _mm_mul_ps, _mm_mulhi_epu16, _mm_mulhrs_epi16,
    _mm_mullo_epi16, _mm_or_si128, _mm_packs_epi32, _mm_packus_epi16, _mm_rcp_ps, _mm_set1_epi8,
    _mm_set1_epi16, _mm_set1_epi32, _mm_set1_ps, _mm_setr_epi8, _mm_setzero_si128,
    _mm_shuffle_epi8, _mm_slli_epi32, _mm_slli_si128, _mm_srai_epi32, _mm_srli_epi32,
    _mm_srli_si128, _mm_sub_epi32, _mm_unpackhi_epi16, _mm_unpacklo_epi8, _mm_unpacklo_epi16,
};

use crate::dsp::lr::LrEdgeFlags;
use crate::dsp::x86::lr_avx512_sgr::{A32, Ab, Nb3, Nb5, Row8, SgrAra, Sums, row8, sgr_ara_ile};
use crate::dsp::x86::lr_sse2::{LrCtx, RowRef};
use crate::dsp::x86::mem;

// ---------------------------------------------------------------------------
// Kaynak pencereleri
// ---------------------------------------------------------------------------

/// `s[off ..]`'dan 16 bayt. Dilim sonunu aşan baytlar dilimin son baytının kopyasıdır
/// (dilim ≥ 16 bayt: son 16 bayt yüklenip `pshufb` ile kaydırılır, yığın tamponu yok);
/// dilim 16 bayttan kısaysa `dolgu`. Sağ kenarı olmayan satırda son bayt `plast`'tır; sağ
/// kenarı olan satırda dilim sonrası pikseller hiçbir çıktıya ulaşmaz.
#[target_feature(enable = "ssse3")]
#[inline]
fn yukle16_kenar(s: &[u8], off: usize, dolgu: u8) -> __m128i {
    let n = s.len();
    if off + 16 <= n {
        return mem::load_u8x16(mem::chunk::<u8, 16>(s, off));
    }
    if n >= 16 {
        let v = mem::load_u8x16(mem::chunk::<u8, 16>(s, n - 16));
        let d = (off + 16 - n).min(16) as i8;
        let iota = _mm_setr_epi8(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
        let idx = _mm_min_epu8(_mm_add_epi8(iota, _mm_set1_epi8(d)), _mm_set1_epi8(15));
        return _mm_shuffle_epi8(v, idx);
    }
    let mut b = [dolgu; 16];
    for (i, e) in b.iter_mut().enumerate() {
        if let Some(&p) = s.get(off + i) {
            *e = p;
        }
    }
    mem::load_u8x16(&b)
}

/// Yığın `k` (8 piksel) için kaymış sözcük vektörleri: `t[j][i]` = piksel `8·k − R + j + i`
/// (`j = 0 .. 2R − 2` geçerli; 3×3 için üç, diğerleri için beş). Pencere en çok 12 bayttır,
/// tek 16 baytlık yüklemeden `psrldq` ile kurulur. Sınır dışı pikseller: sol → `ext`, sağ →
/// satırın son pikseli.
#[target_feature(enable = "ssse3")]
#[inline]
fn taps8<const R: usize>(row: &Row8<'_>, k: usize) -> [__m128i; 5] {
    let s = row.s;
    // İç yığın tek 16 baytlık yüklemedir; kenar yığınları (sol `ext`, sağ satır sonu) soğuk
    // [`taps8_kenar`]'da. Gövde küçük kaldığından çağıran döngüye satır içi alınır (önceden
    // `taps8::<3>` ayrı işlevdi: yığın başına çağrı + beş yazmacın bellekten dönüşü).
    let v = if (row.lead == R || k > 0) && 8 * k + row.lead - R + 16 <= s.len() {
        mem::load_u8x16(mem::chunk::<u8, 16>(s, 8 * k + row.lead - R))
    } else {
        taps8_kenar::<R>(row, k)
    };
    let z = _mm_setzero_si128();
    let mut t = [z; 5];
    t[0] = _mm_unpacklo_epi8(v, z);
    t[1] = _mm_unpacklo_epi8(_mm_srli_si128::<1>(v), z);
    t[2] = _mm_unpacklo_epi8(_mm_srli_si128::<2>(v), z);
    if R == 3 {
        t[3] = _mm_unpacklo_epi8(_mm_srli_si128::<3>(v), z);
        t[4] = _mm_unpacklo_epi8(_mm_srli_si128::<4>(v), z);
    }
    t
}

/// [`taps8`]'in kenar yığını penceresi: sol komşular `ext`te (`k = 0`, satırda sol komşu yok) ya
/// da pencere dilim sonunu aşıyor (sağdaki pikseller `plast`). Satır başına en çok birkaç kez.
#[cold]
#[inline(never)]
#[target_feature(enable = "ssse3")]
fn taps8_kenar<const R: usize>(row: &Row8<'_>, k: usize) -> __m128i {
    let s = row.s;
    if row.lead == R || k > 0 {
        yukle16_kenar(s, 8 * k + row.lead - R, row.plast)
    } else {
        // `k = 0`, sol komşular `ext`te: pencere = `ext[0..R]` + satırın ilk baytları.
        let v0 = yukle16_kenar(s, 0, row.plast);
        let e = _mm_cvtsi32_si128(row.ext as i32);
        if R == 3 {
            _mm_alignr_epi8::<13>(v0, _mm_slli_si128::<13>(e))
        } else {
            _mm_alignr_epi8::<14>(v0, _mm_slli_si128::<14>(e))
        }
    }
}

// ---------------------------------------------------------------------------
// Yatay kutu toplamları
// ---------------------------------------------------------------------------

/// 16 bitlik toplamı ve 32 bitlik kareler toplamının iki yarısını (doğal sütun sırası:
/// `q_lo` = sütun 0..4, `q_hi` = 4..8) yığının `8·k` sütununa yazar.
#[target_feature(enable = "ssse3")]
#[inline]
fn sakla_toplam(
    s: &mut [i16],
    q: &mut [i32],
    k: usize,
    sum: __m128i,
    q_lo: __m128i,
    q_hi: __m128i,
) {
    mem::store_i16x8(mem::chunk_mut::<i16, 8>(s, 8 * k), sum);
    mem::store_i32x4(mem::chunk_mut::<i32, 4>(q, 8 * k), q_lo);
    mem::store_i32x4(mem::chunk_mut::<i32, 4>(q, 8 * k + 4), q_hi);
}

/// Satırı 3×3 `Sums` halkasının `r`. yuvasına yazar.
#[target_feature(enable = "ssse3")]
#[inline]
fn h3_satir(sums: &mut Sums<3>, r: usize, row: &Row8<'_>, w: usize) {
    let z = _mm_setzero_si128();
    let nch = (w + 2).div_ceil(8);
    let (sr, qr) = (&mut sums.s[r].0, &mut sums.q[r].0);
    for k in 0..nch {
        let t = taps8::<2>(row, k);
        let s = _mm_add_epi16(_mm_add_epi16(t[0], t[1]), t[2]);
        // `t[1]²` ≤ 65025: düşük 16 bit kesin, sıfırla genişletme `u16` olarak okur.
        let m = _mm_mullo_epi16(t[1], t[1]);
        let ac_lo = _mm_unpacklo_epi16(t[0], t[2]);
        let ac_hi = _mm_unpackhi_epi16(t[0], t[2]);
        let q_lo = _mm_add_epi32(_mm_unpacklo_epi16(m, z), _mm_madd_epi16(ac_lo, ac_lo));
        let q_hi = _mm_add_epi32(_mm_unpackhi_epi16(m, z), _mm_madd_epi16(ac_hi, ac_hi));
        sakla_toplam(sr, qr, k, s, q_lo, q_hi);
    }
}

/// Satırı 5×5 `Sums` halkasının `r`. yuvasına yazar.
#[target_feature(enable = "ssse3")]
#[inline]
fn h5_satir(sums: &mut Sums<5>, r: usize, row: &Row8<'_>, w: usize) {
    let z = _mm_setzero_si128();
    let nch = (w + 2).div_ceil(8);
    let (sr, qr) = (&mut sums.s[r].0, &mut sums.q[r].0);
    for k in 0..nch {
        let t = taps8::<3>(row, k);
        let s = _mm_add_epi16(
            _mm_add_epi16(_mm_add_epi16(t[0], t[1]), _mm_add_epi16(t[2], t[3])),
            t[4],
        );
        let m = _mm_mullo_epi16(t[2], t[2]);
        let a_lo = _mm_unpacklo_epi16(t[0], t[4]);
        let a_hi = _mm_unpackhi_epi16(t[0], t[4]);
        let b_lo = _mm_unpacklo_epi16(t[1], t[3]);
        let b_hi = _mm_unpackhi_epi16(t[1], t[3]);
        let q_lo = _mm_add_epi32(
            _mm_add_epi32(_mm_unpacklo_epi16(m, z), _mm_madd_epi16(a_lo, a_lo)),
            _mm_madd_epi16(b_lo, b_lo),
        );
        let q_hi = _mm_add_epi32(
            _mm_add_epi32(_mm_unpackhi_epi16(m, z), _mm_madd_epi16(a_hi, a_hi)),
            _mm_madd_epi16(b_hi, b_hi),
        );
        sakla_toplam(sr, qr, k, s, q_lo, q_hi);
    }
}

/// Karma: tek geçişte hem 3×3 hem 5×5 yatay toplamları.
#[target_feature(enable = "ssse3")]
#[inline]
fn h35_satir(s3: &mut Sums<3>, r3: usize, s5: &mut Sums<5>, r5: usize, row: &Row8<'_>, w: usize) {
    let z = _mm_setzero_si128();
    let nch = (w + 2).div_ceil(8);
    for k in 0..nch {
        let t = taps8::<3>(row, k);
        let sum3 = _mm_add_epi16(_mm_add_epi16(t[1], t[2]), t[3]);
        let sum5 = _mm_add_epi16(sum3, _mm_add_epi16(t[0], t[4]));
        let m = _mm_mullo_epi16(t[2], t[2]);
        let a13_lo = _mm_unpacklo_epi16(t[1], t[3]);
        let a13_hi = _mm_unpackhi_epi16(t[1], t[3]);
        let a04_lo = _mm_unpacklo_epi16(t[0], t[4]);
        let a04_hi = _mm_unpackhi_epi16(t[0], t[4]);
        let q3_lo = _mm_add_epi32(_mm_unpacklo_epi16(m, z), _mm_madd_epi16(a13_lo, a13_lo));
        let q3_hi = _mm_add_epi32(_mm_unpackhi_epi16(m, z), _mm_madd_epi16(a13_hi, a13_hi));
        let q5_lo = _mm_add_epi32(q3_lo, _mm_madd_epi16(a04_lo, a04_lo));
        let q5_hi = _mm_add_epi32(q3_hi, _mm_madd_epi16(a04_hi, a04_hi));
        sakla_toplam(&mut s3.s[r3].0, &mut s3.q[r3].0, k, sum3, q3_lo, q3_hi);
        sakla_toplam(&mut s5.s[r5].0, &mut s5.q[r5].0, k, sum5, q5_lo, q5_hi);
    }
}

// ---------------------------------------------------------------------------
// Dikey toplam + `a|b`
// ---------------------------------------------------------------------------

/// `u32` şeritlerde `a · m` çarpımının düşük 32 biti; `m16`'nın her `dword`ünün iki sözcüğü de
/// aynı çarpan `m < 2¹⁶`'dır. `a = aₕ·2¹⁶ + aₗ` için `a·m ≡ aₗ·m + 2¹⁶·aₕ·m (mod 2³²)`:
/// `pmullw` düşük sözcükte `aₗ·m mod 2¹⁶`, üst sözcükte `aₕ·m mod 2¹⁶` verir; `pmulhuw`'nun
/// düşük sözcüğü `⌊aₗ·m / 2¹⁶⌋` üst sözcüğe kaydırılıp sözcük toplamıyla eklenir
/// (taşma `2³²` modunda zaten atılır).
#[target_feature(enable = "ssse3")]
#[inline]
pub(super) fn mulld16(a: __m128i, m16: __m128i) -> __m128i {
    let lo = _mm_mullo_epi16(a, m16);
    let hi = _mm_mulhi_epu16(a, m16);
    _mm_add_epi16(lo, _mm_slli_epi32::<16>(hi))
}

/// Küçük negatif olmayan `dword`larda (`< 2¹⁵`, üst sözcük sıfır) `min(v, 255)`: sözcük
/// `pminsw` ile aynıdır (üst sözcüklerde `min(0, 0)`).
#[target_feature(enable = "ssse3")]
#[inline]
fn min255(v: __m128i) -> __m128i {
    _mm_min_epi16(v, _mm_set1_epi32(255))
}

/// `x = X_BY_X[min(z, 255)]`, `z = (max(N·q − b², 0)·s + 2¹⁹) >> 20` (`u32` sarmalı) dört
/// şeritte. Tablo bölmesiz, [`x_tablo4`] ile.
/// `z ≤ 2¹²` (32 bitlik değerin 20 bit sağa kaydırılmışı) olduğundan `min` sözcük
/// karşılaştırmasıyla yapılır; `s16` = `s` her iki sözcükte (`s ≤ 3236`).
#[target_feature(enable = "ssse3")]
#[inline]
pub(super) fn x_by_x4<const N: i32>(q: __m128i, bb: __m128i, s16: __m128i) -> __m128i {
    // `N·q` (`N` = 9 ya da 25) kaydır-topla ile; `q ≤ 25·255²` → `N·q < 2³¹`.
    let q8 = _mm_slli_epi32::<3>(q);
    let nq = if N == 9 {
        _mm_add_epi32(q8, q)
    } else {
        _mm_add_epi32(_mm_add_epi32(_mm_slli_epi32::<4>(q), q8), q)
    };
    let d = _mm_sub_epi32(nq, bb);
    let p = _mm_andnot_si128(_mm_srai_epi32::<31>(d), d);
    let z = _mm_srli_epi32::<20>(_mm_add_epi32(mulld16(p, s16), _mm_set1_epi32(1 << 19)));
    x_tablo4(min255(z))
}

/// `X_BY_X[zc]` (`zc ≤ 255`) dört şeritte, bölmesiz: `n = zc + 1` için `256 / n`'in yaklaşık
/// tersle (`rcpps`) hesaplanıp en yakın tamsayıya yuvarlanması (dav1d `SGR_CALC_X` yöntemi).
///
/// Kesinlik: `1 ≤ n ≤ 256`'da `256 / n` hiçbir zaman yarım tamsayı değildir (`512 / n` tek
/// tamsayı olsaydı `n`, 512'nin tek bölenli bir katı, yani 512 olurdu); en yakın yarım tamsayıya
/// uzaklığı `≥ 1 / (2n)`'dir. `rcpps` göreli hatası `≤ 1,5·2⁻¹²`'dir (Intel ve AMD aynı sınır),
/// 256 ile çarpım kesindir, mutlak hata `≤ 0,094 / n < 1 / (2n)`. `cvtps2dq` (varsayılan
/// MXCSR, en yakına yuvarlama) bu yüzden `256 / n`'e en yakın tamsayıyı verir; `256 / n` yarım
/// tamsayı olmadığından bu tablo değeri `⌊(256 + ⌊n / 2⌋) / n⌋`'dir. `n = 1` → 256 → `min` 255;
/// `zc = 255` → 0. Hata payının sayısal denetimi `testler::x_tablo_rcp_hata_payi`'de.
#[target_feature(enable = "ssse3")]
#[inline]
fn x_tablo4(zc: __m128i) -> __m128i {
    let n = _mm_cvtepi32_ps(_mm_add_epi32(zc, _mm_set1_epi32(1)));
    let x = _mm_cvtps_epi32(_mm_mul_ps(_mm_rcp_ps(n), _mm_set1_ps(256.0)));
    // `1 ≤ x ≤ 256`.
    _mm_andnot_si128(_mm_cmpeq_epi32(zc, _mm_set1_epi32(255)), min255(x))
}

/// `b` = kutu toplamı (8 sözcük, doğal sıra), `q_lo`/`q_hi` = kareler toplamı (doğal sıra).
/// Paketli `x | t & !0xfff`, `t = x·b·one_by_x + 2¹¹ + 2¹⁵` (bkz. [`super::lr_avx2_sgr`]).
/// `BHI` = `b` sözcüğü dword'ün üst yarısında (3×3: `b·455`), aksi hâlde alt yarısında
/// (5×5: `b·164`). Çıktı: doğal sütun sırasında `[0..4)` ve `[4..8)`.
#[target_feature(enable = "ssse3")]
#[inline]
fn ab_paketle8<const N: i32, const BHI: bool>(
    b: __m128i,
    q_lo: __m128i,
    q_hi: __m128i,
    s16: __m128i,
) -> (__m128i, __m128i) {
    let z = _mm_setzero_si128();
    let (b_lo, b_hi) = if BHI {
        (_mm_unpacklo_epi16(z, b), _mm_unpackhi_epi16(z, b))
    } else {
        (_mm_unpacklo_epi16(b, z), _mm_unpackhi_epi16(b, z))
    };
    // `b²`: dword'ün diğer yarısı sıfır olduğundan `pmaddwd(b, b)` her iki yerleşimde de `b²`.
    let x_lo = x_by_x4::<N>(q_lo, _mm_madd_epi16(b_lo, b_lo), s16);
    let x_hi = x_by_x4::<N>(q_hi, _mm_madd_epi16(b_hi, b_hi), s16);
    let obx = _mm_set1_epi32((455 << 16) | 164);
    let rnd = _mm_set1_epi32(34816);
    let m = _mm_set1_epi32(0xfff);
    // `b·one_by_x ≤ 2295·455 < 2²¹`, `x ≤ 255` → çarpım `< 2²⁹`; `x` her iki sözcüğe yayılır.
    let x16_lo = _mm_or_si128(x_lo, _mm_slli_epi32::<16>(x_lo));
    let x16_hi = _mm_or_si128(x_hi, _mm_slli_epi32::<16>(x_hi));
    let t_lo = _mm_add_epi32(mulld16(_mm_madd_epi16(b_lo, obx), x16_lo), rnd);
    let t_hi = _mm_add_epi32(mulld16(_mm_madd_epi16(b_hi, obx), x16_hi), rnd);
    (
        _mm_or_si128(_mm_andnot_si128(m, t_lo), x_lo),
        _mm_or_si128(_mm_andnot_si128(m, t_hi), x_hi),
    )
}

/// Üç satırlık dikey toplam + `a|b` (3×3). `sp` halka dizinleridir; sonunda bir kaydırılır.
#[target_feature(enable = "ssse3")]
#[inline]
fn vert3(sums: &Sums<3>, sp: &mut [usize; 3], ab: &mut Ab<2>, out: usize, w: usize, s: u32) {
    let s16 = _mm_set1_epi16(s as i16);
    let nch = (w + 2).div_ceil(8);
    let o = &mut ab.p[out].0;
    let (s0, s1, s2) = (&sums.s[sp[0]].0, &sums.s[sp[1]].0, &sums.s[sp[2]].0);
    let (q0, q1, q2) = (&sums.q[sp[0]].0, &sums.q[sp[1]].0, &sums.q[sp[2]].0);
    for k in 0..nch {
        let x = 8 * k;
        let sl = |r: &[i16]| mem::load_i16x8(mem::chunk::<i16, 8>(r, x));
        let b = _mm_add_epi16(_mm_add_epi16(sl(s0), sl(s1)), sl(s2));
        let ql = |q: &[i32], o: usize| mem::load_i32x4(mem::chunk::<i32, 4>(q, x + o));
        let q_lo = _mm_add_epi32(_mm_add_epi32(ql(q0, 0), ql(q1, 0)), ql(q2, 0));
        let q_hi = _mm_add_epi32(_mm_add_epi32(ql(q0, 4), ql(q1, 4)), ql(q2, 4));
        let (n0, n1) = ab_paketle8::<9, true>(b, q_lo, q_hi, s16);
        mem::store_i32x4(mem::chunk_mut::<i32, 4>(o, x), n0);
        mem::store_i32x4(mem::chunk_mut::<i32, 4>(o, x + 4), n1);
    }
    sp.rotate_left(1);
}

/// Beş satırlık dikey toplam + `a|b` (5×5); `sp` iki kaydırılır.
#[target_feature(enable = "ssse3")]
#[inline]
fn vert5(sums: &Sums<5>, sp: &mut [usize; 5], ab: &mut Ab<2>, out: usize, w: usize, s: u32) {
    let s16 = _mm_set1_epi16(s as i16);
    let nch = (w + 2).div_ceil(8);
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
        let x = 8 * k;
        let sl = |r: usize| mem::load_i16x8(mem::chunk::<i16, 8>(sr[r], x));
        let b = _mm_add_epi16(
            _mm_add_epi16(_mm_add_epi16(sl(0), sl(1)), _mm_add_epi16(sl(2), sl(3))),
            sl(4),
        );
        let ql = |r: usize, o: usize| mem::load_i32x4(mem::chunk::<i32, 4>(qr[r], x + o));
        let q_lo = _mm_add_epi32(
            _mm_add_epi32(
                _mm_add_epi32(ql(0, 0), ql(1, 0)),
                _mm_add_epi32(ql(2, 0), ql(3, 0)),
            ),
            ql(4, 0),
        );
        let q_hi = _mm_add_epi32(
            _mm_add_epi32(
                _mm_add_epi32(ql(0, 4), ql(1, 4)),
                _mm_add_epi32(ql(2, 4), ql(3, 4)),
            ),
            ql(4, 4),
        );
        let (n0, n1) = ab_paketle8::<25, false>(b, q_lo, q_hi, s16);
        mem::store_i32x4(mem::chunk_mut::<i32, 4>(o, x), n0);
        mem::store_i32x4(mem::chunk_mut::<i32, 4>(o, x + 4), n1);
    }
    sp.rotate_left(2);
}

// ---------------------------------------------------------------------------
// Komşu ağırlıklandırma + çıktı
// ---------------------------------------------------------------------------

#[target_feature(enable = "ssse3")]
#[inline]
fn ld4<const J: usize>(w: &[i32; 10]) -> __m128i {
    mem::load_i32x4(mem::chunk::<i32, 4>(w, J))
}

/// `a|b` satırının `x` sütunundan başlayan 10 öğelik penceresi (iki 4'lük yarı + 2 komşu).
#[inline(always)]
fn pencere10(a: &A32, x: usize) -> &[i32; 10] {
    mem::chunk::<i32, 10>(&a.0, x)
}

#[target_feature(enable = "ssse3")]
#[inline]
fn yukle4(a: &A32, x: usize) -> __m128i {
    mem::load_i32x4(mem::chunk::<i32, 4>(&a.0, x))
}

#[target_feature(enable = "ssse3")]
#[inline]
fn sakla4(a: &mut A32, x: usize, v: __m128i) {
    mem::store_i32x4(mem::chunk_mut::<i32, 4>(&mut a.0, x), v);
}

/// 5×5 satır başına 565 ağırlığı (`5·S + orta`): `(a, b)` ayrık alanlar.
#[target_feature(enable = "ssse3")]
#[inline]
fn ab565<const O: usize, const O1: usize, const O2: usize>(w: &[i32; 10]) -> (__m128i, __m128i) {
    let (a, c, e) = (ld4::<O>(w), ld4::<O1>(w), ld4::<O2>(w));
    let s = _mm_add_epi32(_mm_add_epi32(a, c), e);
    let p = _mm_add_epi32(_mm_add_epi32(_mm_slli_epi32::<2>(s), s), c);
    (
        _mm_and_si128(p, _mm_set1_epi32(0xfff)),
        _mm_srli_epi32::<12>(p),
    )
}

/// `(222, 343)` = `(2S, 4·2S − (x0 + x2))` üç komşunun paketli toplamından.
#[target_feature(enable = "ssse3")]
#[inline]
fn n222_343<const O: usize, const O1: usize, const O2: usize>(w: &[i32; 10]) -> (__m128i, __m128i) {
    let (x0, x1, x2) = (ld4::<O>(w), ld4::<O1>(w), ld4::<O2>(w));
    let e = _mm_add_epi32(x0, x2);
    let s = _mm_add_epi32(e, x1);
    let n222 = _mm_add_epi32(s, s);
    let n343 = _mm_sub_epi32(_mm_add_epi32(n222, n222), e);
    (n222, n343)
}

/// İki komşu toplamından (`o222 + o343`, `o222 + n343`) `a` ve `b` alanları.
#[target_feature(enable = "ssse3")]
#[inline]
fn comb(o222: __m128i, o343: __m128i, n343: __m128i) -> (__m128i, __m128i) {
    let m = _mm_set1_epi32(0xfff);
    let m0 = _mm_add_epi32(o222, o343);
    let m2 = _mm_add_epi32(o222, n343);
    (
        _mm_add_epi32(_mm_and_si128(m0, m), _mm_and_si128(m2, m)),
        _mm_add_epi32(_mm_srli_epi32::<12>(m0), _mm_srli_epi32::<12>(m2)),
    )
}

/// İlk iki `a|b` satırından (`ab[-1]`, `ab[0]`) başlangıç durumu: `a343[0]` =
/// `343(ab[-1])`, `a343[1]` = `343(ab[0])`, `a222` = `222(ab[0])`.
#[target_feature(enable = "ssse3")]
#[inline]
fn prep3(nb: &mut Nb3, abm: &A32, ab0: &A32, w: usize) {
    let mut x = 0usize;
    while x < w {
        let (wm, w0) = (pencere10(abm, x), pencere10(ab0, x));
        let (_, m_lo) = n222_343::<0, 1, 2>(wm);
        let (_, m_hi) = n222_343::<4, 5, 6>(wm);
        let (d_lo, e_lo) = n222_343::<0, 1, 2>(w0);
        let (d_hi, e_hi) = n222_343::<4, 5, 6>(w0);
        sakla4(&mut nb.a343[0], x, m_lo);
        sakla4(&mut nb.a343[0], x + 4, m_hi);
        sakla4(&mut nb.a343[1], x, e_lo);
        sakla4(&mut nb.a343[1], x + 4, e_hi);
        sakla4(&mut nb.a222, x, d_lo);
        sakla4(&mut nb.a222, x + 4, d_hi);
        x += 8;
    }
}

/// İlk `a|b` satırının `565` durumunu kurar.
#[target_feature(enable = "ssse3")]
#[inline]
fn prep5(nb: &mut Nb5, ab0: &A32, w: usize) {
    let mut x = 0usize;
    while x < w {
        let win = pencere10(ab0, x);
        let (a0, b0) = ab565::<0, 1, 2>(win);
        let (a1, b1) = ab565::<4, 5, 6>(win);
        sakla4(&mut nb.a, x, a0);
        sakla4(&mut nb.a, x + 4, a1);
        sakla4(&mut nb.b, x, b0);
        sakla4(&mut nb.b, x + 4, b1);
        x += 8;
    }
}

/// 8 kaynak pikseli: (`words` doğal sözcükler, `dw_lo`/`dw_hi` 4'er dword).
#[target_feature(enable = "ssse3")]
#[inline]
fn kaynak8(dst: &[u8], off: usize) -> (__m128i, __m128i, __m128i) {
    let z = _mm_setzero_si128();
    let w = _mm_unpacklo_epi8(yukle16_kenar(dst, off, 0), z);
    (w, _mm_unpacklo_epi16(w, z), _mm_unpackhi_epi16(w, z))
}

/// `(B − A·src) >> SH`, `i16`'ya doyurulmuş, iki yarı tek sözcük vektöründe (doğal sıra).
#[target_feature(enable = "ssse3")]
#[inline]
fn sureklilik<const SH: i32>(
    a0: __m128i,
    b0: __m128i,
    a1: __m128i,
    b1: __m128i,
    s0: __m128i,
    s1: __m128i,
) -> __m128i {
    let v0 = _mm_srai_epi32::<SH>(_mm_sub_epi32(b0, _mm_madd_epi16(a0, s0)));
    let v1 = _mm_srai_epi32::<SH>(_mm_sub_epi32(b1, _mm_madd_epi16(a1, s1)));
    _mm_packs_epi32(v0, v1)
}

/// `dst + v` sözcüklerini `[0, 255]`'e kırpıp ilk `n ≤ 8` baytı yazar.
#[target_feature(enable = "ssse3")]
#[inline]
fn yaz8(dst: &mut [u8], off: usize, n: usize, srcw: __m128i, v: __m128i) {
    let d = _mm_add_epi16(srcw, v);
    let o = _mm_packus_epi16(d, d);
    if n >= 8 {
        mem::store_u8x8(mem::chunk_mut::<u8, 8>(dst, off), o);
    } else {
        mem::store_u8_kismi(dst, off, o, n);
    }
}

/// `(w0·t5 + w1·t3 + 2¹⁰) >> 11` sözcük başına (8 sözcük, doğal sıra).
#[target_feature(enable = "ssse3")]
#[inline]
fn karma_birlestir(t5: __m128i, t3: __m128i, wp: __m128i, rnd: __m128i) -> __m128i {
    let lo = _mm_srai_epi32::<11>(_mm_add_epi32(
        _mm_madd_epi16(_mm_unpacklo_epi16(t5, t3), wp),
        rnd,
    ));
    let hi = _mm_srai_epi32::<11>(_mm_add_epi32(
        _mm_madd_epi16(_mm_unpackhi_epi16(t5, t3), wp),
        rnd,
    ));
    _mm_packs_epi32(lo, hi)
}

/// 3×3: yeni `a|b` satırı `abn` (= `ab[y+1]`) ile çıktı satırı `y`; durumu günceller
/// (`a222` ← `222(ab[y+1])`, `a343[cur]` ← `343(ab[y+1])`). Çağıran sonra `cur`u çevirir.
#[target_feature(enable = "ssse3")]
#[inline]
fn fin3n(dst: &mut [u8], row_off: usize, nb: &mut Nb3, cur: usize, abn: &A32, w: usize, w1: i32) {
    let wv = _mm_set1_epi16((w1 << 4) as i16);
    let mut x = 0usize;
    while x < w {
        let n = (w - x).min(8);
        let win = pencere10(abn, x);
        let (n222_0, n343_0) = n222_343::<0, 1, 2>(win);
        let (n222_1, n343_1) = n222_343::<4, 5, 6>(win);
        let (o222_0, o222_1) = (yukle4(&nb.a222, x), yukle4(&nb.a222, x + 4));
        let (o343_0, o343_1) = (yukle4(&nb.a343[cur], x), yukle4(&nb.a343[cur], x + 4));
        sakla4(&mut nb.a222, x, n222_0);
        sakla4(&mut nb.a222, x + 4, n222_1);
        sakla4(&mut nb.a343[cur], x, n343_0);
        sakla4(&mut nb.a343[cur], x + 4, n343_1);
        let (a0, b0) = comb(o222_0, o343_0, n343_0);
        let (a1, b1) = comb(o222_1, o343_1, n343_1);
        let (srcw, s0, s1) = kaynak8(dst, row_off + x);
        let t = sureklilik::<9>(a0, b0, a1, b1, s0, s1);
        yaz8(dst, row_off + x, n, srcw, _mm_mulhrs_epi16(t, wv));
        x += 8;
    }
}

/// 5×5: yeni `a|b` satırı `abn` ile çift satır (önceki + yeni `565`), `h` = 2 ise ardından
/// tek satır (yeni `565`); durum yeni `565`e ilerler.
#[target_feature(enable = "ssse3")]
#[inline]
fn fin5n(
    dst: &mut [u8],
    row_off: usize,
    stride: usize,
    nb: &mut Nb5,
    abn: &A32,
    w: usize,
    h: usize,
    w0: i32,
) {
    let wv = _mm_set1_epi16((w0 << 4) as i16);
    let mut x = 0usize;
    while x < w {
        let n = (w - x).min(8);
        let win = pencere10(abn, x);
        let (e1a, e1b) = ab565::<0, 1, 2>(win);
        let (f1a, f1b) = ab565::<4, 5, 6>(win);
        let (e0a, f0a, e0b, f0b) = (
            yukle4(&nb.a, x),
            yukle4(&nb.a, x + 4),
            yukle4(&nb.b, x),
            yukle4(&nb.b, x + 4),
        );
        sakla4(&mut nb.a, x, e1a);
        sakla4(&mut nb.a, x + 4, f1a);
        sakla4(&mut nb.b, x, e1b);
        sakla4(&mut nb.b, x + 4, f1b);
        let (srcw, s0, s1) = kaynak8(dst, row_off + x);
        let t = sureklilik::<9>(
            _mm_add_epi32(e0a, e1a),
            _mm_add_epi32(e0b, e1b),
            _mm_add_epi32(f0a, f1a),
            _mm_add_epi32(f0b, f1b),
            s0,
            s1,
        );
        yaz8(dst, row_off + x, n, srcw, _mm_mulhrs_epi16(t, wv));
        if h > 1 {
            let o1 = row_off + stride + x;
            let (srcw, s0, s1) = kaynak8(dst, o1);
            let t = sureklilik::<8>(e1a, e1b, f1a, f1b, s0, s1);
            yaz8(dst, o1, n, srcw, _mm_mulhrs_epi16(t, wv));
        }
        x += 8;
    }
}

/// Karma, durumlu: 5×5 yeni `a|b` satırı `ab5n` ve 3×3 yeni satırlar `ab3_0` (+ `h` = 2 ise
/// `ab3_1`); `h` = 2 → iki çıktı satırı, `h` = 1 → bir. 3×3 durumu: `h` = 2 sonrası `cur` aynı
/// kalır, `h` = 1 sonrası çevrilmelidir.
#[target_feature(enable = "ssse3")]
#[inline]
fn fin_mix_n(
    dst: &mut [u8],
    row_off: usize,
    stride: usize,
    nb5: &mut Nb5,
    ab5n: &A32,
    nb3: &mut Nb3,
    cur: usize,
    ab3_0: &A32,
    ab3_1: &A32,
    w: usize,
    h: usize,
    w0: i32,
    w1: i32,
) {
    let wp = _mm_set1_epi32((w0 & 0xffff) | (w1 << 16));
    let rnd = _mm_set1_epi32(1 << 10);
    let mut x = 0usize;
    while x < w {
        let n = (w - x).min(8);
        // 5×5: yeni 565, önceki 565 durumu
        let win5 = pencere10(ab5n, x);
        let (e1a, e1b) = ab565::<0, 1, 2>(win5);
        let (f1a, f1b) = ab565::<4, 5, 6>(win5);
        let (e0a, f0a, e0b, f0b) = (
            yukle4(&nb5.a, x),
            yukle4(&nb5.a, x + 4),
            yukle4(&nb5.b, x),
            yukle4(&nb5.b, x + 4),
        );
        sakla4(&mut nb5.a, x, e1a);
        sakla4(&mut nb5.a, x + 4, f1a);
        sakla4(&mut nb5.b, x, e1b);
        sakla4(&mut nb5.b, x + 4, f1b);
        // 3×3: ilk yeni satır
        let win3 = pencere10(ab3_0, x);
        let (n222_0, n343_0) = n222_343::<0, 1, 2>(win3);
        let (n222_1, n343_1) = n222_343::<4, 5, 6>(win3);
        let (o222_0, o222_1) = (yukle4(&nb3.a222, x), yukle4(&nb3.a222, x + 4));
        let (o343_0, o343_1) = (yukle4(&nb3.a343[cur], x), yukle4(&nb3.a343[cur], x + 4));
        sakla4(&mut nb3.a343[cur], x, n343_0);
        sakla4(&mut nb3.a343[cur], x + 4, n343_1);
        let (a0, b0) = comb(o222_0, o343_0, n343_0);
        let (a1, b1) = comb(o222_1, o343_1, n343_1);
        let (srcw, s0, s1) = kaynak8(dst, row_off + x);
        let t5 = sureklilik::<9>(
            _mm_add_epi32(e0a, e1a),
            _mm_add_epi32(e0b, e1b),
            _mm_add_epi32(f0a, f1a),
            _mm_add_epi32(f0b, f1b),
            s0,
            s1,
        );
        let t3 = sureklilik::<9>(a0, b0, a1, b1, s0, s1);
        yaz8(dst, row_off + x, n, srcw, karma_birlestir(t5, t3, wp, rnd));
        if h > 1 {
            let win3 = pencere10(ab3_1, x);
            let (m222_0, m343_0) = n222_343::<0, 1, 2>(win3);
            let (m222_1, m343_1) = n222_343::<4, 5, 6>(win3);
            let p343_0 = yukle4(&nb3.a343[cur ^ 1], x);
            let p343_1 = yukle4(&nb3.a343[cur ^ 1], x + 4);
            sakla4(&mut nb3.a343[cur ^ 1], x, m343_0);
            sakla4(&mut nb3.a343[cur ^ 1], x + 4, m343_1);
            sakla4(&mut nb3.a222, x, m222_0);
            sakla4(&mut nb3.a222, x + 4, m222_1);
            let (a0, b0) = comb(n222_0, p343_0, m343_0);
            let (a1, b1) = comb(n222_1, p343_1, m343_1);
            let o1 = row_off + stride + x;
            let (srcw, s0, s1) = kaynak8(dst, o1);
            let t5 = sureklilik::<8>(e1a, e1b, f1a, f1b, s0, s1);
            let t3 = sureklilik::<9>(a0, b0, a1, b1, s0, s1);
            yaz8(dst, o1, n, srcw, karma_birlestir(t5, t3, wp, rnd));
        } else {
            sakla4(&mut nb3.a222, x, n222_0);
            sakla4(&mut nb3.a222, x + 4, n222_1);
        }
        x += 8;
    }
}

// ---------------------------------------------------------------------------
// Sürücüler (satır akışı `lr_avx512.rs` gövdeleriyle aynı)
// ---------------------------------------------------------------------------

/// 3×3 SGR, SSSE3.
#[target_feature(enable = "ssse3")]
pub(crate) fn sgr_3x3_ssse3_giris(dst: &mut [u8], c: &LrCtx<'_>, h: usize, s1: u32, w1: i32) {
    sgr_ara_ile(|ara| sgr_3x3_govde(dst, c, h, s1, w1, ara));
}

#[allow(unused_assignments)]
#[target_feature(enable = "ssse3")]
fn sgr_3x3_govde(dst: &mut [u8], c: &LrCtx<'_>, h: usize, s1: u32, w1: i32, ara: &mut SgrAra) {
    enum Kuyruk {
        Bitti,
        Vert2,
        Vert1,
    }
    let w = c.w;
    let sums = &mut ara.sums3;
    let ab = &mut ara.ab3;
    let nb = &mut ara.nb3;
    let mut cur = 0usize;
    let mut sp: [usize; 3];
    let mut h = h;
    let mut sr = 0usize;
    let mut dr = 0usize;
    // Çıktı bir satır geciktirilir: `fin3n`in kaymış `a|b` yüklemeleri, `vert3`ün az önce
    // sakladığı satıra değil bir önceki satıra gider (yazma→yükleme iletim hatası yok).
    let mut ob = 0usize;
    let mut bek: Option<usize> = None;

    macro_rules! row_h {
        ($row:expr, $r:expr) => {{
            let rw = row8::<2>(c, dst, $row);
            h3_satir(&mut *sums, $r, &rw, w);
        }};
    }
    // Akışın ilk `a|b` satırı (`ab[-1]`).
    macro_rules! e0 {
        () => {{
            vert3(&*sums, &mut sp, &mut *ab, 0, w, s1);
        }};
    }
    // İkinci satır (`ab[0]`): komşu durumu kurulur.
    macro_rules! e1 {
        () => {{
            vert3(&*sums, &mut sp, &mut *ab, 1, w, s1);
            prep3(nb, &ab.p[0], &ab.p[1], w);
        }};
    }
    // Sonraki her satır (`ab[y+1]`): çıktı satırı `y`.
    macro_rules! ef {
        () => {{
            vert3(&*sums, &mut sp, &mut *ab, ob, w, s1);
            if let Some(t) = bek {
                fin3n(&mut *dst, dr * c.stride, &mut *nb, cur, &ab.p[t], w, w1);
                dr += 1;
                cur ^= 1;
            }
            bek = Some(ob);
            ob ^= 1;
        }};
    }
    macro_rules! bosalt {
        () => {{
            if let Some(t) = bek {
                fin3n(dst, dr * c.stride, nb, cur, &ab.p[t], w, w1);
            }
        }};
    }

    let kuyruk = 'akis: {
        if c.edges.contains(LrEdgeFlags::HAVE_TOP) {
            sp = [0, 1, 2];
            row_h!(RowRef::Lpf(0), 0);
            row_h!(RowRef::Lpf(1), 1);
            row_h!(RowRef::Main(sr), sp[2]);
            e0!();
            sr += 1;
            h -= 1;
            if h == 0 {
                break 'akis Kuyruk::Vert1;
            }
            row_h!(RowRef::Main(sr), sp[2]);
            e1!();
            sr += 1;
            h -= 1;
            if h == 0 {
                break 'akis Kuyruk::Vert2;
            }
        } else {
            sp = [0, 0, 0];
            row_h!(RowRef::Main(sr), 0);
            sr += 1;
            e0!();
            h -= 1;
            if h == 0 {
                break 'akis Kuyruk::Vert1;
            }
            sp[2] = 1;
            row_h!(RowRef::Main(sr), sp[2]);
            e1!();
            sr += 1;
            h -= 1;
            if h == 0 {
                break 'akis Kuyruk::Vert2;
            }
            sp[2] = 2;
        }

        loop {
            row_h!(RowRef::Main(sr), sp[2]);
            ef!();
            sr += 1;
            h -= 1;
            if h == 0 {
                break;
            }
        }

        if !c.edges.contains(LrEdgeFlags::HAVE_BOTTOM) {
            break 'akis Kuyruk::Vert2;
        }
        row_h!(RowRef::Lpf(6), sp[2]);
        ef!();
        row_h!(RowRef::Lpf(7), sp[2]);
        ef!();
        Kuyruk::Bitti
    };

    match kuyruk {
        Kuyruk::Bitti => {
            bosalt!();
            return;
        }
        Kuyruk::Vert2 => {
            sp[2] = sp[1];
            ef!();
        }
        Kuyruk::Vert1 => {
            sp[2] = sp[1];
            e1!();
        }
    }
    sp[2] = sp[1];
    ef!();
    bosalt!();
}

/// 5×5 SGR, SSSE3.
#[target_feature(enable = "ssse3")]
pub(crate) fn sgr_5x5_ssse3_giris(dst: &mut [u8], c: &LrCtx<'_>, h: usize, s0: u32, w0: i32) {
    sgr_ara_ile(|ara| sgr_5x5_govde(dst, c, h, s0, w0, ara));
}

#[allow(unused_assignments)]
#[target_feature(enable = "ssse3")]
fn sgr_5x5_govde(dst: &mut [u8], c: &LrCtx<'_>, h: usize, s0: u32, w0: i32, ara: &mut SgrAra) {
    enum Kuyruk {
        Output2,
        Vert2,
        Odd,
        Vert1,
    }
    let w = c.w;
    let sums = &mut ara.sums5;
    let ab = &mut ara.ab5;
    let nb = &mut ara.nb5;
    let mut sp: [usize; 5];
    let mut h = h;
    let mut sr = 0usize;
    let mut dr = 0usize;
    // Çıktı bir adım geciktirilir (bkz. `sgr_3x3_govde`): `fin5n` az önce saklanan satırı değil
    // bir öncekini yükler. `bek` = (`ab` yuvası, çıktı satırı sayısı).
    let mut ob = 0usize;
    let mut bek: Option<(usize, usize)> = None;

    macro_rules! row_h {
        ($row:expr, $r:expr) => {{
            let rw = row8::<3>(c, dst, $row);
            h5_satir(&mut *sums, $r, &rw, w);
        }};
    }

    // Akışın ilk `a|b` satırı: `565` durumu kurulur.
    macro_rules! e0 {
        () => {{
            vert5(&*sums, &mut sp, &mut *ab, 0, w, s0);
            prep5(nb, &ab.p[0], w);
        }};
    }
    // Sonraki satır: çıktı satırları (`h` = 2 ya da 1).
    macro_rules! ef {
        ($h:expr) => {{
            vert5(&*sums, &mut sp, &mut *ab, ob, w, s0);
            if let Some((t, n)) = bek {
                fin5n(
                    &mut *dst,
                    dr * c.stride,
                    c.stride,
                    &mut *nb,
                    &ab.p[t],
                    w,
                    n,
                    w0,
                );
                dr += n;
            }
            bek = Some((ob, $h));
            ob ^= 1;
        }};
    }
    macro_rules! bosalt {
        () => {{
            if let Some((t, n)) = bek {
                fin5n(dst, dr * c.stride, c.stride, nb, &ab.p[t], w, n, w0);
            }
        }};
    }

    let kuyruk = 'akis: {
        if c.edges.contains(LrEdgeFlags::HAVE_TOP) {
            sp = [0, 0, 1, 2, 3];
            row_h!(RowRef::Lpf(0), 0);
            row_h!(RowRef::Lpf(1), 1);
            row_h!(RowRef::Main(sr), 2);
            sr += 1;
            h -= 1;
            if h == 0 {
                break 'akis Kuyruk::Vert1;
            }
            row_h!(RowRef::Main(sr), 3);
            sr += 1;
            e0!();
            h -= 1;
            if h == 0 {
                break 'akis Kuyruk::Vert2;
            }
            sp[3] = 4;
        } else {
            sp = [0; 5];
            row_h!(RowRef::Main(sr), 0);
            sr += 1;
            h -= 1;
            if h == 0 {
                break 'akis Kuyruk::Vert1;
            }
            sp[4] = 1;
            row_h!(RowRef::Main(sr), 1);
            sr += 1;
            e0!();
            h -= 1;
            if h == 0 {
                break 'akis Kuyruk::Vert2;
            }
            sp[3] = 2;
            sp[4] = 3;
            row_h!(RowRef::Main(sr), 2);
            sr += 1;
            h -= 1;
            if h == 0 {
                break 'akis Kuyruk::Odd;
            }
            row_h!(RowRef::Main(sr), 3);
            sr += 1;
            ef!(2);
            h -= 1;
            if h == 0 {
                break 'akis Kuyruk::Vert2;
            }
            sp[3] = 4;
        }

        loop {
            row_h!(RowRef::Main(sr), sp[3]);
            sr += 1;
            h -= 1;
            if h == 0 {
                break 'akis Kuyruk::Odd;
            }
            row_h!(RowRef::Main(sr), sp[4]);
            sr += 1;
            ef!(2);
            h -= 1;
            if h == 0 {
                break;
            }
        }

        if !c.edges.contains(LrEdgeFlags::HAVE_BOTTOM) {
            break 'akis Kuyruk::Vert2;
        }
        row_h!(RowRef::Lpf(6), sp[3]);
        row_h!(RowRef::Lpf(7), sp[4]);
        Kuyruk::Output2
    };

    let output_1 = match kuyruk {
        Kuyruk::Output2 => false,
        Kuyruk::Vert2 => {
            sp[3] = sp[2];
            sp[4] = sp[2];
            false
        }
        Kuyruk::Odd => {
            sp[4] = sp[3];
            ef!(2);
            true
        }
        Kuyruk::Vert1 => {
            sp[4] = sp[3];
            e0!();
            true
        }
    };
    if output_1 {
        sp[3] = sp[2];
        sp[4] = sp[2];
        ef!(1);
    } else {
        ef!(2);
    }
    bosalt!();
}

/// Karma (5×5 + 3×3) SGR, SSSE3.
#[target_feature(enable = "ssse3")]
pub(crate) fn sgr_mix_ssse3_giris(
    dst: &mut [u8],
    c: &LrCtx<'_>,
    h: usize,
    s0: u32,
    s1: u32,
    w0: i32,
    w1: i32,
) {
    sgr_ara_ile(|ara| sgr_mix_govde(dst, c, h, s0, s1, w0, w1, ara));
}

#[allow(unused_assignments)]
#[target_feature(enable = "ssse3")]
fn sgr_mix_govde(
    dst: &mut [u8],
    c: &LrCtx<'_>,
    h: usize,
    s0: u32,
    s1: u32,
    w0: i32,
    w1: i32,
    ara: &mut SgrAra,
) {
    enum Kuyruk {
        Output2,
        Vert2,
        Odd,
        Vert1,
    }
    let w = c.w;
    let SgrAra {
        sums5,
        sums3,
        ab5,
        ab3,
        nb5,
        nb3,
    } = ara;
    let cur = 0usize;
    let mut n3 = 0usize;
    let mut sp5: [usize; 5];
    let mut sp3: [usize; 3];
    let mut h = h;
    let mut sr = 0usize;
    let mut dr = 0usize;

    macro_rules! row_h35 {
        ($row:expr, $r3:expr, $r5:expr) => {{
            let rw = row8::<3>(c, dst, $row);
            h35_satir(&mut *sums3, $r3, &mut *sums5, $r5, &rw, w);
        }};
    }

    // 3×3 akışının ilk iki `a|b` satırı komşu durumunu kurar; sonrakiler çıktı
    // grubunun ilk yeni satırıdır (yuva 0).
    macro_rules! p1 {
        () => {{
            let sl = usize::from(n3 == 1);
            vert3(&*sums3, &mut sp3, &mut *ab3, sl, w, s1);
            if n3 == 1 {
                prep3(nb3, &ab3.p[0], &ab3.p[1], w);
            }
            n3 += 1;
        }};
    }
    // 5×5 akışının ilk satırı: `565` durumu.
    macro_rules! e5 {
        () => {{
            vert5(&*sums5, &mut sp5, &mut *ab5, 0, w, s0);
            prep5(nb5, &ab5.p[0], w);
        }};
    }
    // İki çıktı satırı: yeni 5×5 satırı + ikinci yeni 3×3 satırı (yuva 1).
    macro_rules! g2 {
        () => {{
            vert5(&*sums5, &mut sp5, &mut *ab5, 0, w, s0);
            vert3(&*sums3, &mut sp3, &mut *ab3, 1, w, s1);
            fin_mix_n(
                &mut *dst,
                dr * c.stride,
                c.stride,
                &mut *nb5,
                &ab5.p[0],
                &mut *nb3,
                cur,
                &ab3.p[0],
                &ab3.p[1],
                w,
                2,
                w0,
                w1,
            );
            dr += 2;
        }};
    }
    // Tek çıktı satırı: yeni 5×5 ve 3×3 satırları (yuva 0).
    macro_rules! g1 {
        () => {{
            vert5(&*sums5, &mut sp5, &mut *ab5, 0, w, s0);
            vert3(&*sums3, &mut sp3, &mut *ab3, 0, w, s1);
            fin_mix_n(
                &mut *dst,
                dr * c.stride,
                c.stride,
                &mut *nb5,
                &ab5.p[0],
                &mut *nb3,
                cur,
                &ab3.p[0],
                &ab3.p[0],
                w,
                1,
                w0,
                w1,
            );
            dr += 1;
        }};
    }

    let kuyruk = 'akis: {
        if c.edges.contains(LrEdgeFlags::HAVE_TOP) {
            sp5 = [0, 0, 1, 2, 3];
            sp3 = [0, 1, 2];
            row_h35!(RowRef::Lpf(0), 0, 0);
            row_h35!(RowRef::Lpf(1), 1, 1);
            row_h35!(RowRef::Main(sr), 2, 2);
            sr += 1;
            p1!();
            h -= 1;
            if h == 0 {
                break 'akis Kuyruk::Vert1;
            }
            row_h35!(RowRef::Main(sr), sp3[2], 3);
            sr += 1;
            e5!();
            p1!();
            h -= 1;
            if h == 0 {
                break 'akis Kuyruk::Vert2;
            }
            sp5[3] = 4;
        } else {
            sp5 = [0; 5];
            sp3 = [0; 3];
            row_h35!(RowRef::Main(sr), 0, 0);
            sr += 1;
            p1!();
            h -= 1;
            if h == 0 {
                break 'akis Kuyruk::Vert1;
            }
            sp5[4] = 1;
            sp3[2] = 1;
            row_h35!(RowRef::Main(sr), 1, 1);
            sr += 1;
            e5!();
            p1!();
            h -= 1;
            if h == 0 {
                break 'akis Kuyruk::Vert2;
            }
            sp5[3] = 2;
            sp5[4] = 3;
            sp3[2] = 2;
            row_h35!(RowRef::Main(sr), 2, 2);
            sr += 1;
            p1!();
            h -= 1;
            if h == 0 {
                break 'akis Kuyruk::Odd;
            }
            row_h35!(RowRef::Main(sr), sp3[2], 3);
            sr += 1;
            g2!();
            h -= 1;
            if h == 0 {
                break 'akis Kuyruk::Vert2;
            }
            sp5[3] = 4;
        }

        loop {
            row_h35!(RowRef::Main(sr), sp3[2], sp5[3]);
            sr += 1;
            p1!();
            h -= 1;
            if h == 0 {
                break 'akis Kuyruk::Odd;
            }
            row_h35!(RowRef::Main(sr), sp3[2], sp5[4]);
            sr += 1;
            g2!();
            h -= 1;
            if h == 0 {
                break;
            }
        }

        if !c.edges.contains(LrEdgeFlags::HAVE_BOTTOM) {
            break 'akis Kuyruk::Vert2;
        }
        row_h35!(RowRef::Lpf(6), sp3[2], sp5[3]);
        p1!();
        row_h35!(RowRef::Lpf(7), sp3[2], sp5[4]);
        Kuyruk::Output2
    };

    let output_1 = match kuyruk {
        Kuyruk::Output2 => false,
        Kuyruk::Vert2 => {
            sp5[3] = sp5[2];
            sp5[4] = sp5[2];
            sp3[2] = sp3[1];
            p1!();
            sp3[2] = sp3[1];
            false
        }
        Kuyruk::Odd => {
            sp5[4] = sp5[3];
            sp3[2] = sp3[1];
            g2!();
            true
        }
        Kuyruk::Vert1 => {
            sp5[4] = sp5[3];
            sp3[2] = sp3[1];
            e5!();
            p1!();
            true
        }
    };
    if output_1 {
        sp5[3] = sp5[2];
        sp5[4] = sp5[2];
        sp3[2] = sp3[1];
        g1!();
    } else {
        g2!();
    }
}

#[cfg(all(test, feature = "std"))]
mod tests {
    use crate::cpu::{CpuFlags, CpuLevel};
    use crate::dsp::DspDispatch;
    use crate::dsp::lr::{LrBitDepth, LrDsp, LrEdgeFlags, LrParams};
    use crate::dsp::lr_tables::SGR_PARAMS;
    use crate::dsp::x86::lr_avx512_sgr::SGR_ARA_ZEHIR;
    use crate::frame::BitDepth;
    use core::sync::atomic::Ordering;

    /// SSSE3 yolu, ortak kirli çalışma alanıyla: her çağrıda üç farklı bayt desenine
    /// zehirlendiğinde 5×5 / 3×3 / karma çekirdekler skaler gövdeyle bit düzeyinde aynı kalır
    /// (hiçbir okuma önceki çağrının ya da sıfırlanmamış içeriğe bağlı değildir).
    #[test]
    fn sgr_ssse3_kirli_tampon_zehirleme_ile_cikti_degistirmez() {
        let d = DspDispatch::select(CpuFlags::detect().intersection(CpuLevel::Ssse3.allowed()));
        if d.ssse3_token().is_none() {
            return;
        }
        let skaler = LrDsp::scalar::<8>();
        let yeni = *d.for_bit_depth(BitDepth::Eight).lr();
        let mut x: u64 = 0x2026_1216_5553;
        let mut rnd = move || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };
        for zehir in [0xA5u8, 0x55, 0xFF] {
            SGR_ARA_ZEHIR.store(zehir, Ordering::Relaxed);
            for func in 0..3usize {
                for &w in &[
                    1usize, 2, 7, 8, 9, 13, 15, 16, 17, 23, 24, 25, 31, 33, 64, 97, 129, 256, 383,
                    384,
                ] {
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

#[cfg(test)]
mod testler {
    use crate::dsp::lr_tables::SGR_X_BY_X;

    /// [`super::x_tablo4`] (ve AVX2 `x_tablo8`) kesinlik kanıtının sayısal denetimi: `rcpps`
    /// göreli hata sınırının (`1,5·2⁻¹²`) iki ucunda `256·r` en yakın tamsayıya yuvarlandığında
    /// bütün `n = zc + 1` için tablo değeri çıkar. Yuvarlama tekdüze olduğundan iki uç aralığın
    /// tamamını kapsar; sonuç işlemciden bağımsızdır. SIMD yolunun kendisi skaler kehanetle
    /// (`lr_8bpc_x86`, `lr_scalar_oracle`) ve akış md5'leriyle sınanır.
    #[test]
    fn x_tablo_rcp_hata_payi() {
        let eps = 1.5 / 4096.0;
        for zc in 0..255usize {
            let n = (zc + 1) as f64;
            let bek = i64::from(SGR_X_BY_X[zc]);
            for r in [(1.0 - eps) / n, (1.0 + eps) / n] {
                let v = 256.0 * r;
                // Pozitif `v` için `(v + 0,5)` kesmesi en yakına yuvarlamadır; `v` hiçbir zaman
                // yarım tamsayıya `0,1 / n`'den yakın değildir (kanıt `x_tablo4`'te).
                let x = (v + 0.5) as i64;
                // `no_std`: `floor` / `abs` yok; pozitif `v`de kesme `floor`dur.
                let d = v - (v as i64) as f64 - 0.5;
                assert!(d > 0.1 / n || d < -0.1 / n, "zc={zc} yarıma yakın");
                assert_eq!(x.min(255), bek, "zc={zc}");
            }
        }
        // `zc = 255` maskeyle 0.
        assert_eq!(SGR_X_BY_X[255], 0);
    }
}
