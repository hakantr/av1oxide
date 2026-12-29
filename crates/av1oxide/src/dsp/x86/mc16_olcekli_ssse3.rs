//! MC ölçekli SSSE3 çekirdekleri (16 bpc, 10/12 bit) — F4-MC d (P35):
//! `mc_scaled[0..9]` (`put`), `mct_scaled[0..9]` (`prep`); 9 adet 8-tap
//! birleşimi + bilinear.
//!
//! ## Sözleşme
//!
//! AVX2 gövdeleriyle ([`super::mc16_olcekli`]) aynı: okuma bölgesi 8 bpc
//! gövdesiyle aynı pikseller (8-tap penceresinin fazla pikselleri maskeyle atılır,
//! dilim sınırına taşan satır dolgulu yerel tampondan okunur; aşım yok),
//! girişte O(1) denetim ([`crate::dsp::mc::olcekli16_sozlesmesi`]). Sözleşme
//! dışı girdi skalere devreder ve sayılır.
//!
//! ## Yöntem
//!
//! Aritmetik ve yapı AVX2 gövdesiyle aynıdır; yazmaç 128 bittir.
//!
//! - **Yatay** (8-tap): sütun dörtlüsü başına sabit bayt karıştırma maskesi ve
//!   dokunuş ikilisi başına sabit katsayılar ([`Dortlu`], AVX2 gövdesinin yöntemi;
//!   filtre tablosu ortak, alt piksel 0'da birim): dolu ikili başına yükleme +
//!   `pshufb` + `pmaddwd`, `phaddd` yok; `(Σ + r) >> (6−ib)` (kaydırma yazmaçta).
//!   Bilinear: sütun başına piksel ikilisi `(p, p+1)` × `(16−m, m)` `pmaddwd`,
//!   `(Σ + r) >> (4−ib)`; `w ≤ 8` dar yolu, halka yazmaçta.
//! - **Dikey**: 8-tap 8 yuvalık halka satır çiftlerini iç içe geçmiş tutar (yeni satır
//!   başına bir kez `punpck*wd`), çıktı satırı dolu ikili başına `pmaddwd`, 8 sütunluk
//!   parçalar; bilinear 2 satırlık halka. `w` 2 / 4 dar gövdededir
//!   ([`olcekli16_8_dar`]): yalnız `w` sütun, yuva başına tek yazmaç. `put` kırpması
//!   `packssdw` + `pmaxsw(0)` + `pminsw(bitdepth_max)` (`packusdw`/`pminuw` SSE4.1
//!   yerine; `i32` sonuç `> 32767` iken iki yol da `bitdepth_max`, `< 0` iken 0
//!   verir); `prep` `− 8192`, `packssdw`.
//!
//! Yatay ve dikey adım makroyla döngüye açılır (satır başına çağrı yok). SSE4.1
//! ve üstü komut yoktur.

#![allow(unsafe_code)]
#![allow(clippy::too_many_arguments)]

use super::mc_olcekli::{prep_skaler, put_skaler, tablolar};
use super::mc16_olcekli::{CIFT, FILTRE16, dolgulu_satir, ikili};
use super::mem::{chunk, chunk_mut, load_i16x8, load_u8x16, store_i16x8, store_u8x8, store_u8x16};
use crate::cpu::Ssse3Token;
use crate::dsp::mc::{
    Filter2d, McPrepScaledFn, McPutScaledFn, olcekli16_sozlesmesi, skaler_devri_say,
};
use crate::frame::BitDepth;
use core::arch::x86_64::{
    __m128i, _mm_add_epi32, _mm_cvtsi32_si128, _mm_cvtsi128_si32, _mm_cvtsi128_si64,
    _mm_madd_epi16, _mm_max_epi16, _mm_min_epi16, _mm_packs_epi32, _mm_set1_epi16, _mm_set1_epi32,
    _mm_setr_epi32, _mm_setzero_si128, _mm_shuffle_epi8, _mm_sra_epi32, _mm_sub_epi32,
    _mm_unpackhi_epi16, _mm_unpackhi_epi32, _mm_unpackhi_epi64, _mm_unpacklo_epi16,
    _mm_unpacklo_epi32, _mm_unpacklo_epi64,
};

/// Bilinear yuva indeksi.
const BILIN: usize = 9;
/// `prep` ara değerinden çıkarılan sabit (dav1d `PREP_BIAS`, 16 bpc).
const PREP_BIAS: i32 = 8192;

/// Çıktı hedefi: `put` (`dst`, adım bayt) ya da `prep` (`tmp`, adım `w`).
struct Hedef<'a> {
    dst: &'a mut [u8],
    tmp: &'a mut [i16],
    ds: usize,
}

/// Çağrı sabitleri: yatay ve dikey yuvarlama/kaydırma, `prep` sapması,
/// `put` üst sınırı.
struct Sabit {
    yuv_h: __m128i,
    sh_h: __m128i,
    yuv_v: __m128i,
    sh_v: __m128i,
    bias: __m128i,
    max: __m128i,
}

impl Sabit {
    /// `sh_h`/`sh_v` kaydırma, yuvarlama `(1 << sh) >> 1`.
    #[target_feature(enable = "ssse3")]
    fn yeni(sh_h: i32, sh_v: i32, bitdepth_max: u16) -> Self {
        Sabit {
            yuv_h: _mm_set1_epi32((1 << sh_h) >> 1),
            sh_h: _mm_cvtsi32_si128(sh_h),
            yuv_v: _mm_set1_epi32((1 << sh_v) >> 1),
            sh_v: _mm_cvtsi32_si128(sh_v),
            bias: _mm_set1_epi32(PREP_BIAS),
            max: _mm_set1_epi16(bitdepth_max as i16),
        }
    }
}

/// Bir çıktı satırının 8 sütununu (`i32` iki yarı, sıralı; yuvarlanmış ve
/// kaydırılmış) yazar: `x` sütun başı, `w` blok genişliği.
#[target_feature(enable = "ssse3")]
#[inline]
fn sakla8<const PREP: bool>(
    hd: &mut Hedef<'_>,
    y: usize,
    x: usize,
    w: usize,
    lo: __m128i,
    hi: __m128i,
    s: &Sabit,
) {
    let n = (w - x).min(8);
    if PREP {
        let v = _mm_packs_epi32(_mm_sub_epi32(lo, s.bias), _mm_sub_epi32(hi, s.bias));
        let o = y * w + x;
        match n {
            8 => store_i16x8(chunk_mut(hd.tmp, o), v),
            4 => {
                let b = _mm_cvtsi128_si64(v).to_le_bytes();
                for (k, t) in hd.tmp[o..o + 4].iter_mut().enumerate() {
                    *t = i16::from_le_bytes([b[2 * k], b[2 * k + 1]]);
                }
            }
            _ => {
                let b = _mm_cvtsi128_si32(v).to_le_bytes();
                hd.tmp[o] = i16::from_le_bytes([b[0], b[1]]);
                hd.tmp[o + 1] = i16::from_le_bytes([b[2], b[3]]);
            }
        }
    } else {
        let v = _mm_max_epi16(_mm_packs_epi32(lo, hi), _mm_setzero_si128());
        let v = _mm_min_epi16(v, s.max);
        let o = y * hd.ds + 2 * x;
        match n {
            8 => store_u8x16(chunk_mut(hd.dst, o), v),
            4 => store_u8x8(chunk_mut(hd.dst, o), v),
            _ => *chunk_mut::<u8, 4>(hd.dst, o) = _mm_cvtsi128_si32(v).to_le_bytes(),
        }
    }
}

/// Yatay 8-tap için bir sütun dörtlüsünün satırdan bağımsız okuma düzeni (`dx ≤ 2048`:
/// ofsetler en çok 6 piksel açılır, her dokunuş ikilisi 8 piksellik tek penceredir).
#[derive(Clone, Copy)]
struct Dortlu {
    /// İlk sütunun ilk dolu dokunuşunun kaynak ofseti (bayt).
    ofs: usize,
    /// Dört sütunun piksel ikilileri: ikili `k` için pencere `ofs + 4k`tan başlar.
    maske: __m128i,
    /// İkili başına dört sütunun katsayı ikilileri (ilk [`CIFT`]`[th]` tanesi dolu).
    kat: [__m128i; 4],
}

impl Dortlu {
    /// `x .. x + 4` sütunları.
    #[target_feature(enable = "ssse3")]
    #[inline]
    fn yeni(th: usize, mx: i32, dx: i32, x: usize) -> Self {
        let t = |j: usize| mx + (x + j) as i32 * dx;
        let o0 = t(0) >> 10;
        let m = |j: usize| ((t(j) >> 10) - o0) * 0x0202_0202 + 0x0302_0100;
        let f = |j: usize| load_u8x16(&FILTRE16[th][((t(j) & 1023) >> 6) as usize]);
        let (f0, f1, f2, f3) = (f(0), f(1), f(2), f(3));
        let (a, b) = (_mm_unpacklo_epi32(f0, f1), _mm_unpacklo_epi32(f2, f3));
        let (c, d) = (_mm_unpackhi_epi32(f0, f1), _mm_unpackhi_epi32(f2, f3));
        Self {
            ofs: 2 * (o0 as usize + 4 - CIFT[th]),
            maske: _mm_setr_epi32(m(0), m(1), m(2), m(3)),
            kat: [
                _mm_unpacklo_epi64(a, b),
                _mm_unpackhi_epi64(a, b),
                _mm_unpacklo_epi64(c, d),
                _mm_unpackhi_epi64(c, d),
            ],
        }
    }
}

/// Bir satırda dört sütunun `$n` ikililik toplamı (yuvarlanmış, kaydırılmış `i32`). **Makro:**
/// gövde çağıranın döngüsüne açılır (AVX2 gövdesi gibi).
macro_rules! yatay4 {
    ($n:tt, $src:expr, $taban:expr, $d:expr, $yuv:expr, $sh:expr) => {{
        let d: &Dortlu = $d;
        let p = chunk::<u8, { 4 * $n + 12 }>($src, $taban + d.ofs);
        let mut t = $yuv;
        for (k, kat) in d.kat[..$n].iter().enumerate() {
            let v = _mm_shuffle_epi8(load_u8x16(chunk(p, 4 * k)), d.maske);
            t = _mm_add_epi32(t, _mm_madd_epi16(v, *kat));
        }
        _mm_sra_epi32(t, $sh)
    }};
}

/// Penceresi dilim sınırını aşan satırda `src` / `taban`ı dolgulu kopyaya çevirir. **Makro**.
macro_rules! pencere_sigdir {
    ($src:ident, $taban:ident, $kap:expr, $dolgulu:ident) => {
        let $dolgulu;
        if $taban + $kap > $src.len() {
            $dolgulu = dolgulu_satir($src, $taban);
            ($src, $taban) = (&$dolgulu, 0);
        }
    };
}

/// Çıktı satırının `$j`'nci dokunuş ikilisi: halkada `bas`'tan önceki yuva en yeni satır çiftidir
/// (yuva: satır ile bir öncesi), `$n` ikili ikişer satır arayla geriye gider. **Makro**.
macro_rules! cift {
    ($halka:expr, $bas:expr, $n:expr, $j:expr) => {
        &$halka[($bas + 9 - 2 * ($n - $j)) & 7]
    };
}

/// 8-tap ölçekli gövde (`w = 8 · C ≥ 8`; `C` sekizli sütun sayısı).
///
/// Halka satır değil **satır çifti** tutar: yeni ara satır bir öncekiyle bir kez iç içe geçirilir
/// (`punpck*wd`) ve iki yarısı saklanır. Çıktı satırı çiftleri bellekten doğrudan `pmaddwd` ile
/// çarpar; aynı satırlar sonraki çıktı satırlarında yeniden yüklenip eşlenmez. İki yönde de yalnız
/// süzgecin dolu ikilileri ([`CIFT`]) işlenir; dikeyde kullanılmayan baş ve son satırlar üretilmez.
#[target_feature(enable = "ssse3")]
fn olcekli16_8<const PREP: bool, const C: usize>(
    hd: &mut Hedef<'_>,
    src: &[u8],
    ss: usize,
    h: usize,
    mx: i32,
    my: i32,
    dx: i32,
    dy: i32,
    f: Filter2d,
    bitdepth_max: u16,
) {
    let w = 8 * C;
    let ib = if bitdepth_max == 4095 { 2 } else { 4 };
    let s = Sabit::yeni(6 - ib, if PREP { 6 } else { 6 + ib }, bitdepth_max);
    let (th, tv) = tablolar(f, w, h);
    let (nh, nv) = (CIFT[th], CIFT[tv]);
    let sifir = _mm_setzero_si128();
    let bos = Dortlu {
        ofs: 0,
        maske: sifir,
        kat: [sifir; 4],
    };
    let mut grup = [[bos; 2]; C];
    for (g, x) in grup.iter_mut().zip((0..).step_by(8)) {
        *g = [Dortlu::yeni(th, mx, dx, x), Dortlu::yeni(th, mx, dx, x + 4)];
    }
    // Son dörtlünün pencere sonu (bayt): dilimi aşan satır dolgulu kopyadan okunur.
    let kap = grup[C - 1][1].ofs + 4 * nh + 12;
    let mut halka = [[[sifir; 2]; C]; 8];
    let mut onceki = [sifir; C];
    let mut bas = 0usize;
    // Sıradaki ara satır (dolgu hücresinin satırı); süzgecin ilk dolu dokunuşundan başlar.
    let mut satir = 4 - nv;
    let mut my = my;
    for y in 0..h {
        // Bu çıktı satırının son dolu dokunuşuna kadar olan ara satırlar, sonra satır filtresi.
        let hedef = (my >> 10) as usize + 4 + nv;
        let kat = &FILTRE16[tv][((my & 1023) >> 6) as usize];
        while satir < hedef {
            let (mut kay, mut at): (&[u8], usize) = (src, satir * ss);
            pencere_sigdir!(kay, at, kap, dolgulu);
            macro_rules! yatay {
                ($n:tt) => {
                    for ((g, cift), once) in grup.iter().zip(&mut halka[bas]).zip(&mut onceki) {
                        let lo = yatay4!($n, kay, at, &g[0], s.yuv_h, s.sh_h);
                        let hi = yatay4!($n, kay, at, &g[1], s.yuv_h, s.sh_h);
                        let t = _mm_packs_epi32(lo, hi);
                        let a = core::mem::replace(once, t);
                        *cift = [_mm_unpacklo_epi16(a, t), _mm_unpackhi_epi16(a, t)];
                    }
                };
            }
            if nh == 4 {
                yatay!(4);
            } else {
                yatay!(3);
            }
            bas = (bas + 1) & 7;
            satir += 1;
        }
        macro_rules! dikey {
            ($n:tt) => {{
                let cift: [_; $n] = core::array::from_fn(|j| cift!(halka, bas, $n, j));
                let mut k = [sifir; $n];
                for (j, k) in k.iter_mut().enumerate() {
                    *k = _mm_set1_epi32(ikili(kat, j));
                }
                for c in 0..C {
                    let mut t = [s.yuv_v; 2];
                    for (k, cift) in k.iter().zip(cift) {
                        t[0] = _mm_add_epi32(t[0], _mm_madd_epi16(*k, cift[c][0]));
                        t[1] = _mm_add_epi32(t[1], _mm_madd_epi16(*k, cift[c][1]));
                    }
                    let lo = _mm_sra_epi32(t[0], s.sh_v);
                    let hi = _mm_sra_epi32(t[1], s.sh_v);
                    sakla8::<PREP>(hd, y, 8 * c, w, lo, hi, &s);
                }
            }};
        }
        match nv {
            2 => dikey!(2),
            3 => dikey!(3),
            _ => dikey!(4),
        }
        my += dy;
    }
}

/// 8-tap dar gövde (`w = N` ∈ {2, 4}): yalnız `N` sütun, yatay süzgeç dört dokunuşludur (tek
/// [`Dortlu`], iki ikili). Halka geniş gövdedeki ([`olcekli16_8`]) gibi satır çifti tutar (yuva
/// başına tek xmm, ilk `N` ikili geçerli). Satır sırası, yuvarlama ve doyma aynı.
#[target_feature(enable = "ssse3")]
fn olcekli16_8_dar<const PREP: bool, const N: usize>(
    hd: &mut Hedef<'_>,
    src: &[u8],
    ss: usize,
    h: usize,
    mx: i32,
    my: i32,
    dx: i32,
    dy: i32,
    f: Filter2d,
    bitdepth_max: u16,
) {
    const { assert!(N == 2 || N == 4) };
    let ib = if bitdepth_max == 4095 { 2 } else { 4 };
    let s = Sabit::yeni(6 - ib, if PREP { 6 } else { 6 + ib }, bitdepth_max);
    let (th, tv) = tablolar(f, N, h);
    let nv = CIFT[tv];
    let d = Dortlu::yeni(th, mx, dx, 0);
    let kap = d.ofs + 20;
    let mut halka = [_mm_setzero_si128(); 8];
    let mut onceki = _mm_setzero_si128();
    let mut bas = 0usize;
    let mut satir = 4 - nv;
    let mut my = my;
    for y in 0..h {
        // Bu çıktı satırının son dolu dokunuşuna kadar olan ara satırlar, sonra satır filtresi.
        let hedef = (my >> 10) as usize + 4 + nv;
        let kat = &FILTRE16[tv][((my & 1023) >> 6) as usize];
        while satir < hedef {
            let (mut kay, mut at): (&[u8], usize) = (src, satir * ss);
            pencere_sigdir!(kay, at, kap, dolgulu);
            let t = yatay4!(2, kay, at, &d, s.yuv_h, s.sh_h);
            let t = _mm_packs_epi32(t, t);
            halka[bas] = _mm_unpacklo_epi16(core::mem::replace(&mut onceki, t), t);
            bas = (bas + 1) & 7;
            satir += 1;
        }
        macro_rules! dikey {
            ($n:tt) => {{
                let mut t = s.yuv_v;
                for j in 0..$n {
                    let k = _mm_set1_epi32(ikili(kat, j));
                    t = _mm_add_epi32(t, _mm_madd_epi16(k, *cift!(halka, bas, $n, j)));
                }
                _mm_sra_epi32(t, s.sh_v)
            }};
        }
        let v = match nv {
            2 => dikey!(2),
            3 => dikey!(3),
            _ => dikey!(4),
        };
        sakla8::<PREP>(hd, y, 0, N, v, v, &s);
        my += dy;
    }
}

/// Bilinear ölçekli gövde (`w ≥ 16`). `G` sütun kapasitesi ve ara satır
/// uzunluğu (`w`).
#[target_feature(enable = "ssse3")]
fn olcekli16_2<const PREP: bool, const G: usize>(
    hd: &mut Hedef<'_>,
    src: &[u8],
    ss: usize,
    w: usize,
    h: usize,
    mx: i32,
    my: i32,
    dx: i32,
    dy: i32,
    bitdepth_max: u16,
) {
    let ib = if bitdepth_max == 4095 { 2 } else { 4 };
    let s = Sabit::yeni(4 - ib, if PREP { 4 } else { 4 + ib }, bitdepth_max);
    let gw = w;
    let mut ofs = [0usize; G];
    // `(16 − m, m)`: `pmaddwd` ağırlık ikilisi (sütun başına iki `i16`; en çok 128 sütun).
    let mut agr = [0i16; 2 * 128];
    for x in 0..gw {
        let t = mx + x as i32 * dx;
        ofs[x] = (t >> 10) as usize;
        let m = ((t & 1023) >> 6) as i16;
        agr[2 * x] = 16 - m;
        agr[2 * x + 1] = m;
    }
    let mut halka = [[0i16; G]; 2];
    let mut in_y: i32 = -2;
    let mut my = my;
    for y in 0..h {
        let src_y = my >> 10;
        while in_y < src_y {
            // Ara satır `in_y` → dolgu satırı `in_y + 5`, sütun `ofs + 3`.
            let ara = &mut halka[(in_y & 1) as usize];
            let taban = (in_y + 5) as usize * ss + 6;
            let p = |x: usize| i32::from_le_bytes(*chunk(src, taban + 2 * ofs[x]));
            let mut g = 0;
            while g < gw {
                let v0 = _mm_setr_epi32(p(g), p(g + 1), p(g + 2), p(g + 3));
                let v1 = _mm_setr_epi32(p(g + 4), p(g + 5), p(g + 6), p(g + 7));
                let lo = _mm_madd_epi16(v0, load_i16x8(chunk(&agr, 2 * g)));
                let hi = _mm_madd_epi16(v1, load_i16x8(chunk(&agr, 2 * g + 8)));
                let lo = _mm_sra_epi32(_mm_add_epi32(lo, s.yuv_h), s.sh_h);
                let hi = _mm_sra_epi32(_mm_add_epi32(hi, s.yuv_h), s.sh_h);
                store_i16x8(chunk_mut(ara, g), _mm_packs_epi32(lo, hi));
                g += 8;
            }
            in_y += 1;
        }
        let m = (my & 1023) >> 6;
        let k = _mm_set1_epi32((16 - m) | (m << 16));
        let (ra, rb) = (
            &halka[(src_y & 1) as usize],
            &halka[((src_y + 1) & 1) as usize],
        );
        let mut x = 0;
        while x < w {
            let a = load_i16x8(chunk(ra, x));
            let b = load_i16x8(chunk(rb, x));
            let lo = _mm_add_epi32(_mm_madd_epi16(_mm_unpacklo_epi16(a, b), k), s.yuv_v);
            let hi = _mm_add_epi32(_mm_madd_epi16(_mm_unpackhi_epi16(a, b), k), s.yuv_v);
            let lo = _mm_sra_epi32(lo, s.sh_v);
            let hi = _mm_sra_epi32(hi, s.sh_v);
            sakla8::<PREP>(hd, y, x, w, lo, hi, &s);
            x += 8;
        }
        my += dy;
    }
}

/// Bilinear dar yol (`w = N` ∈ {2, 4, 8}): sütun başına piksel ikilisi
/// `(p, p+1)` (4 bayt, `u32`) `_mm_setr_epi32` ile toplanır (`N` sütun, fazlası
/// yok), ağırlık `(16−m, m)` `pmaddwd`; 2 satırlık halka yazmaçta, dikey
/// `pmaddwd`. AVX2 gövdesinin dar yoluyla aynı.
#[target_feature(enable = "ssse3")]
fn olcekli16_2_dar<const PREP: bool, const N: usize>(
    hd: &mut Hedef<'_>,
    src: &[u8],
    ss: usize,
    h: usize,
    mx: i32,
    my: i32,
    dx: i32,
    dy: i32,
    bitdepth_max: u16,
) {
    let ib = if bitdepth_max == 4095 { 2 } else { 4 };
    let s = Sabit::yeni(4 - ib, if PREP { 4 } else { 4 + ib }, bitdepth_max);
    let mut ofs = [0usize; 8];
    let mut agr = [0i32; 8];
    for x in 0..N {
        let t = mx + x as i32 * dx;
        ofs[x] = (t >> 10) as usize;
        let m = (t & 1023) >> 6;
        agr[x] = (16 - m) | (m << 16);
    }
    let a0 = _mm_setr_epi32(agr[0], agr[1], agr[2], agr[3]);
    let a1 = _mm_setr_epi32(agr[4], agr[5], agr[6], agr[7]);
    // Ara satır: dolgu satırı tabanından `N` sütunun ikilileri → 8 `i16` (ilk `N`'si geçerli).
    let yatay = |taban: usize| -> __m128i {
        let p = |x: usize| {
            if x < N {
                i32::from_le_bytes(*chunk(src, taban + 2 * ofs[x]))
            } else {
                0
            }
        };
        let lo = _mm_madd_epi16(_mm_setr_epi32(p(0), p(1), p(2), p(3)), a0);
        let lo = _mm_sra_epi32(_mm_add_epi32(lo, s.yuv_h), s.sh_h);
        if N == 8 {
            let hi = _mm_madd_epi16(_mm_setr_epi32(p(4), p(5), p(6), p(7)), a1);
            let hi = _mm_sra_epi32(_mm_add_epi32(hi, s.yuv_h), s.sh_h);
            _mm_packs_epi32(lo, hi)
        } else {
            _mm_packs_epi32(lo, lo)
        }
    };
    let mut halka = [_mm_setzero_si128(); 2];
    let mut in_y: i32 = -2;
    let mut my = my;
    for y in 0..h {
        let src_y = my >> 10;
        while in_y < src_y {
            // Ara satır `in_y` → dolgu satırı `in_y + 5`, sütun `ofs + 3`.
            halka[(in_y & 1) as usize] = yatay((in_y + 5) as usize * ss + 6);
            in_y += 1;
        }
        let m = (my & 1023) >> 6;
        let k = _mm_set1_epi32((16 - m) | (m << 16));
        let (ra, rb) = (
            halka[(src_y & 1) as usize],
            halka[((src_y + 1) & 1) as usize],
        );
        let lo = _mm_madd_epi16(_mm_unpacklo_epi16(ra, rb), k);
        let lo = _mm_sra_epi32(_mm_add_epi32(lo, s.yuv_v), s.sh_v);
        let hi = if N == 8 {
            let hi = _mm_madd_epi16(_mm_unpackhi_epi16(ra, rb), k);
            _mm_sra_epi32(_mm_add_epi32(hi, s.yuv_v), s.sh_v)
        } else {
            lo
        };
        sakla8::<PREP>(hd, y, 0, N, lo, hi, &s);
        my += dy;
    }
}

/// Genişlik sınıfı seçimi (8-tap ya da bilinear).
#[target_feature(enable = "ssse3")]
fn olcekli16_w<const PREP: bool>(
    hd: &mut Hedef<'_>,
    src: &[u8],
    ss: usize,
    w: usize,
    h: usize,
    mx: i32,
    my: i32,
    dx: i32,
    dy: i32,
    f: Filter2d,
    bitdepth_max: u16,
) {
    let bm = bitdepth_max;
    if f.is_bilinear() {
        match w {
            ..=2 => olcekli16_2_dar::<PREP, 2>(hd, src, ss, h, mx, my, dx, dy, bm),
            4 => olcekli16_2_dar::<PREP, 4>(hd, src, ss, h, mx, my, dx, dy, bm),
            8 => olcekli16_2_dar::<PREP, 8>(hd, src, ss, h, mx, my, dx, dy, bm),
            16 => olcekli16_2::<PREP, 16>(hd, src, ss, w, h, mx, my, dx, dy, bm),
            32 => olcekli16_2::<PREP, 32>(hd, src, ss, w, h, mx, my, dx, dy, bm),
            64 => olcekli16_2::<PREP, 64>(hd, src, ss, w, h, mx, my, dx, dy, bm),
            _ => olcekli16_2::<PREP, 128>(hd, src, ss, w, h, mx, my, dx, dy, bm),
        }
    } else {
        match w {
            ..=2 => olcekli16_8_dar::<PREP, 2>(hd, src, ss, h, mx, my, dx, dy, f, bm),
            4 => olcekli16_8_dar::<PREP, 4>(hd, src, ss, h, mx, my, dx, dy, f, bm),
            8 => olcekli16_8::<PREP, 1>(hd, src, ss, h, mx, my, dx, dy, f, bm),
            16 => olcekli16_8::<PREP, 2>(hd, src, ss, h, mx, my, dx, dy, f, bm),
            32 => olcekli16_8::<PREP, 4>(hd, src, ss, h, mx, my, dx, dy, f, bm),
            64 => olcekli16_8::<PREP, 8>(hd, src, ss, h, mx, my, dx, dy, f, bm),
            _ => olcekli16_8::<PREP, 16>(hd, src, ss, h, mx, my, dx, dy, f, bm),
        }
    }
}

fn put16_giris<const F: usize>(
    dst: &mut [u8],
    ds: usize,
    src: &[u8],
    ss: usize,
    w: usize,
    h: usize,
    mx: i32,
    my: i32,
    dx: i32,
    dy: i32,
    bd: BitDepth,
    bdmax: u16,
) {
    let ok = olcekli16_sozlesmesi(F == BILIN, src.len(), ss, w, h, mx, my, dx, dy, bd, bdmax)
        && ds >= 2 * w
        && (h - 1)
            .checked_mul(ds)
            .and_then(|v| v.checked_add(2 * w))
            .is_some_and(|need| dst.len() >= need);
    if !ok {
        skaler_devri_say();
        return put_skaler::<F>(dst, ds, src, ss, w, h, mx, my, dx, dy, bd, bdmax);
    }
    let mut hd = Hedef {
        dst,
        tmp: &mut [],
        ds,
    };
    let f = Filter2d::from_index(F).unwrap_or(Filter2d::Regular);
    // SAFETY: (1) ISA: bu işlevin adresi yalnız `Ssse3Token` ile verilir
    // (`put_scaled_fn`); belirteç SSSE3 tespiti + maske izninin kanıtıdır. (2) sınır:
    // `olcekli16_sozlesmesi` okuma bölgesinin son pikselini kaynak diliminde, hedef
    // denetimi `h` satır × `2w` baytı kapsar; erişimler denetimlidir. (3)
    // hizalama/takma ad: `dst` tek `&mut`, `src` `&`.
    unsafe { olcekli16_w::<false>(&mut hd, src, ss, w, h, mx, my, dx, dy, f, bdmax) }
}

fn prep16_giris<const F: usize>(
    tmp: &mut [i16],
    src: &[u8],
    ss: usize,
    w: usize,
    h: usize,
    mx: i32,
    my: i32,
    dx: i32,
    dy: i32,
    bd: BitDepth,
    bdmax: u16,
) {
    let ok = olcekli16_sozlesmesi(F == BILIN, src.len(), ss, w, h, mx, my, dx, dy, bd, bdmax)
        && tmp.len() >= w * h;
    if !ok {
        skaler_devri_say();
        return prep_skaler::<F>(tmp, src, ss, w, h, mx, my, dx, dy, bd, bdmax);
    }
    let mut hd = Hedef {
        dst: &mut [],
        tmp,
        ds: w,
    };
    let f = Filter2d::from_index(F).unwrap_or(Filter2d::Regular);
    // SAFETY: (1) ISA: bu işlevin adresi yalnız `Ssse3Token` ile verilir
    // (`prep_scaled_fn`); belirteç SSSE3 tespitinin kanıtıdır. (2) sınır:
    // `olcekli16_sozlesmesi` okuma bölgesini, `tmp.len() ≥ w·h` çıktıyı kapsar;
    // erişimler denetimlidir. (3) hizalama/takma ad: `tmp` tek `&mut`, `src` `&`.
    unsafe { olcekli16_w::<true>(&mut hd, src, ss, w, h, mx, my, dx, dy, f, bdmax) }
}

/// 16 bpc `mc_scaled[filtre]` SSSE3 yuvası (yalnız belirteçle).
#[must_use]
pub fn put_scaled_fn(_ssse3: Ssse3Token, f: Filter2d) -> McPutScaledFn {
    match f.index() {
        0 => put16_giris::<0>,
        1 => put16_giris::<1>,
        2 => put16_giris::<2>,
        3 => put16_giris::<3>,
        4 => put16_giris::<4>,
        5 => put16_giris::<5>,
        6 => put16_giris::<6>,
        7 => put16_giris::<7>,
        8 => put16_giris::<8>,
        _ => put16_giris::<BILIN>,
    }
}

/// 16 bpc `mct_scaled[filtre]` SSSE3 yuvası (yalnız belirteçle).
#[must_use]
pub fn prep_scaled_fn(_ssse3: Ssse3Token, f: Filter2d) -> McPrepScaledFn {
    match f.index() {
        0 => prep16_giris::<0>,
        1 => prep16_giris::<1>,
        2 => prep16_giris::<2>,
        3 => prep16_giris::<3>,
        4 => prep16_giris::<4>,
        5 => prep16_giris::<5>,
        6 => prep16_giris::<6>,
        7 => prep16_giris::<7>,
        8 => prep16_giris::<8>,
        _ => prep16_giris::<BILIN>,
    }
}
