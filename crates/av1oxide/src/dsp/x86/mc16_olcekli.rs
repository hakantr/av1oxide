//! MC ölçekli AVX2 çekirdekleri (16 bpc, 10/12 bit) — F4-MC c (P34):
//! `mc_scaled[0..9]` (`put`), `mct_scaled[0..9]` (`prep`); 9 adet 8-tap
//! birleşimi + bilinear.
//!
//! ## Sözleşme
//!
//! Kaynak dolgu hücresi (blok satırı −3, sütunu −3); pikseller `u16`, satır
//! adımları bayt. Çıktı sütunu `x`'in kaynak ofseti `(mx + x·dx) >> 10`, alt
//! piksel `((mx + x·dx) & 1023) >> 6`; çıktı satırı `y` için
//! `(my + y·dy) >> 10` ve `((my + y·dy) & 1023) >> 6`. **Okuma bölgesi** 8 bpc
//! gövdesiyle aynı piksellerdir (8-tap satır/sütun `son + 7`, bilinear
//! `3 ..= son + 4`; aşım yok): 8-tap penceresi son sütunun en çok 6 piksel
//! ötesine uzanabilir, bu pikseller maskeyle sonuca girmez ve dilim sınırına
//! taşan satır dolgulu yerel tampondan okunur ([`dolgulu_satir`]). Girişte
//! O(1) denetim ([`crate::dsp::mc::olcekli16_sozlesmesi`]): bit derinliği
//! 10/12 ve `bitdepth_max` tutarlı, `w` 2'nin kuvveti 2…128, `h` 1…128, `mx`,
//! `my` 0…1023, `dx`, `dy` 1…2048, bölgenin son pikseli kaynak diliminde,
//! hedef `h` satır × `2w` bayt (`prep` `w·h`). Sözleşme dışı girdi skalere
//! devreder ve sayılır.
//!
//! ## Yöntem
//!
//! - **Süzgeç ikilileri** ([`CIFT`]): 8-tap ailesinin normal ve yumuşak süzgeçlerinde yalnız
//!   dokunuş 1…6, 4 ve altı boyutlu yönde yalnız 2…5 doludur; iki yönde de yalnız dolu
//!   ikililer işlenir (4 / 3 / 2). Tablo ([`FILTRE16`], `i16` × 8, derleme zamanı) ilk dolu
//!   dokunuştan başlar; alt piksel 0'da birim filtre: `(64·p + r) >> (6−ib) = p << ib`,
//!   skaler "filtre yok" yoluyla aynı.
//! - **Yatay** (8-tap): sütun konumları bütün satırlarda aynıdır ve `dx ≤ 2048`
//!   olduğundan dört ardışık sütunun ofsetleri en çok 6 piksel açılır; aynı
//!   dokunuş ikilisi (`2k`, `2k + 1`) dört sütun için 8 piksellik tek pencerededir.
//!   Sütun dörtlüsü başına bir bayt karıştırma maskesi ve ikili başına katsayılar
//!   çağrı başında kurulur ([`Dortlu`]); satırda ikili başına yükleme + `pshufb` +
//!   `pmaddwd`, dört toplam doğrudan toplanır (`phaddd` yok), dörtlü başına tek
//!   sınır denetimi vardır. `(Σ + r) >> (6−ib)` (`ib` 10 bitte 4, 12 bitte 2;
//!   kaydırma yazmaçta). Bilinear: sütun başına piksel ikilisi `(p, p+1)` (4 bayt) ×
//!   `(16−m, m)` `pmaddwd`, `(Σ + r) >> (4−ib)`; `w ≤ 8` xmm dar yolu, halka
//!   yazmaçta.
//! - **Dikey**: 8-tap 8 yuvalık halka satır çiftlerini iç içe geçmiş tutar (yeni ara satır
//!   başına bir kez `punpck*wd`), çıktı satırı dolu ikili başına `pmaddwd`; satır
//!   filtresi alt piksel 0'da birim (`put` `(64·m + r) >> (6+ib) =
//!   (m + 2^(ib−1)) >> ib`, `prep` `m`). Bilinear 2 satırlık halka. `put`
//!   `(Σ + r) >> (6+ib)` (bilinear `>> (4+ib)`), `packusdw` +
//!   `pminuw(bitdepth_max)`; `prep` `(Σ + 32) >> 6` (bilinear `(Σ + 8) >> 4`)
//!   `− 8192`, `packssdw`.
//! - **8-tap dar yol** (`w` 2 / 4): yalnız `w` sütun, xmm; tek sütun dörtlüsü, iki ikili.
//! - Yatay ve dikey adım makroyla döngüye açılır (satır başına çağrı yok).
//!
//! `unsafe` yalnız belirteçli girişlerdeki `#[target_feature]` çağrısıdır;
//! dosya `audit::UNSAFE_EXEMPTIONS` defterinde kayıtlıdır. Yükleme/saklama
//! [`super::mem`] yardımcılarıyla yapılır.

#![allow(unsafe_code)]
#![allow(clippy::too_many_arguments)]

use super::mc_olcekli::{prep_skaler, put_skaler, tablolar};
use super::mem::{
    chunk, chunk_mut, load_i16x16, load_u8x16, store_i16x8, store_i16x16, store_u8x8, store_u8x16,
    store_u8x32,
};
use crate::cpu::Avx2Token;
use crate::dsp::mc::{
    Filter2d, McPrepScaledFn, McPutScaledFn, olcekli16_sozlesmesi, skaler_devri_say,
};
use crate::dsp::mc_tables::MC_SUBPEL_FILTERS;
use crate::frame::BitDepth;
use core::arch::x86_64::{
    __m128i, __m256i, _mm_add_epi32, _mm_cvtsi32_si128, _mm_cvtsi128_si32, _mm_cvtsi128_si64,
    _mm_madd_epi16, _mm_min_epu16, _mm_packs_epi32, _mm_packus_epi32, _mm_set1_epi16,
    _mm_set1_epi32, _mm_setr_epi32, _mm_setzero_si128, _mm_shuffle_epi8, _mm_sra_epi32,
    _mm_sub_epi32, _mm_unpackhi_epi16, _mm_unpackhi_epi32, _mm_unpackhi_epi64, _mm_unpacklo_epi16,
    _mm_unpacklo_epi32, _mm_unpacklo_epi64, _mm256_add_epi32, _mm256_castsi256_si128,
    _mm256_extracti128_si256, _mm256_madd_epi16, _mm256_min_epu16, _mm256_packs_epi32,
    _mm256_packus_epi32, _mm256_set_m128i, _mm256_set1_epi16, _mm256_set1_epi32, _mm256_setr_epi32,
    _mm256_setzero_si256, _mm256_shuffle_epi8, _mm256_sra_epi32, _mm256_sub_epi32,
    _mm256_unpackhi_epi16, _mm256_unpacklo_epi16,
};

/// Bilinear yuva indeksi.
const BILIN: usize = 9;
/// `prep` ara değerinden çıkarılan sabit (dav1d `PREP_BIAS`, 16 bpc).
const PREP_BIAS: i32 = 8192;

/// Filtre tablosu başına dolu dokunuş ikilisi sayısı `n`: 8-tap 4, 6-tap (dokunuş 1…6) 3, 4-tap
/// (dokunuş 2…5; genişliği ya da yüksekliği ≤ 4 olan yön) 2. İlk dolu dokunuş `4 − n`'dir.
pub(super) const CIFT: [usize; 6] = [3, 3, 4, 2, 2, 2];

/// Bütün alt piksel filtrelerinin dolu dokunuşları, baştan (`i16` × 8, küçük sonlu 16 bayt):
/// `[tablo][p]`, `p` 0…15 (0 → birim filtre, dokunuş 3 = 64). Dolu olmayan dokunuşların sıfır
/// olduğu derleme zamanında denetlenir.
pub(super) static FILTRE16: [[[u8; 16]; 16]; 6] = filtre16_tablosu();

const fn filtre16_tablosu() -> [[[u8; 16]; 16]; 6] {
    let mut t = [[[0u8; 16]; 16]; 6];
    let mut k = 0;
    while k < 6 {
        let bas = 4 - CIFT[k];
        let mut p = 0;
        while p < 16 {
            let mut i = 0;
            while i < 8 {
                let c: i16 = if p == 0 {
                    if i == 3 { 64 } else { 0 }
                } else {
                    MC_SUBPEL_FILTERS[k][p - 1][i] as i16
                };
                if i >= bas && i < 8 - bas {
                    let b = c.to_le_bytes();
                    t[k][p][2 * (i - bas)] = b[0];
                    t[k][p][2 * (i - bas) + 1] = b[1];
                } else {
                    assert!(c == 0);
                }
                i += 1;
            }
            p += 1;
        }
        k += 1;
    }
    t
}

/// Filtrenin `j`'nci dolu dokunuş ikilisi (`pmaddwd` dword'ü).
#[inline]
pub(super) fn ikili(f: &[u8; 16], j: usize) -> i32 {
    i32::from_le_bytes(f.as_chunks::<4>().0[j])
}

/// Çıktı hedefi: `put` (`dst`, adım bayt) ya da `prep` (`tmp`, adım `w`).
struct Hedef<'a> {
    dst: &'a mut [u8],
    tmp: &'a mut [i16],
    ds: usize,
}

/// Çağrı sabitleri: yatay ve dikey yuvarlama/kaydırma, `prep` sapması,
/// `put` üst sınırı.
struct Sabit {
    yuv_h: __m256i,
    sh_h: __m128i,
    yuv_v: __m256i,
    sh_v: __m128i,
    bias: __m256i,
    max: __m256i,
}

impl Sabit {
    /// `sh_h`/`sh_v` kaydırma, yuvarlama `(1 << sh) >> 1`.
    #[target_feature(enable = "avx2")]
    fn yeni(sh_h: i32, sh_v: i32, bitdepth_max: u16) -> Self {
        Sabit {
            yuv_h: _mm256_set1_epi32((1 << sh_h) >> 1),
            sh_h: _mm_cvtsi32_si128(sh_h),
            yuv_v: _mm256_set1_epi32((1 << sh_v) >> 1),
            sh_v: _mm_cvtsi32_si128(sh_v),
            bias: _mm256_set1_epi32(PREP_BIAS),
            max: _mm256_set1_epi16(bitdepth_max as i16),
        }
    }
}

/// Bir çıktı satırının `8 · Y` sütununu (yuvarlanmış ve kaydırılmış `i32`) yazar: `x` sütun başı.
/// `Y = 2`: şerit düzeni `[0..3 | 8..11]`, `[4..7 | 12..15]`; `Y = 1`: `[0..3 | 4..7]`.
#[target_feature(enable = "avx2")]
#[inline]
fn sakla<const PREP: bool, const Y: usize>(
    hd: &mut Hedef<'_>,
    y: usize,
    x: usize,
    w: usize,
    t: [__m256i; Y],
    s: &Sabit,
) {
    let (lo, hi) = (t[0], t[Y - 1]);
    if PREP {
        let o = y * w + x;
        let (lo, hi) = (_mm256_sub_epi32(lo, s.bias), _mm256_sub_epi32(hi, s.bias));
        if Y == 2 {
            store_i16x16(chunk_mut(hd.tmp, o), _mm256_packs_epi32(lo, hi));
        } else {
            store_i16x8(chunk_mut(hd.tmp, o), sirala8(lo));
        }
    } else {
        let o = y * hd.ds + 2 * x;
        if Y == 2 {
            let v = _mm256_min_epu16(_mm256_packus_epi32(lo, hi), s.max);
            store_u8x32(chunk_mut(hd.dst, o), v);
        } else {
            let v = _mm_packus_epi32(
                _mm256_castsi256_si128(lo),
                _mm256_extracti128_si256::<1>(lo),
            );
            let v = _mm_min_epu16(v, _mm256_castsi256_si128(s.max));
            store_u8x16(chunk_mut(hd.dst, o), v);
        }
    }
}

/// 8 sıralı `i32` → 8 sıralı `i16` (`[x0..x3 | x4..x7]` şerit düzeninden).
#[target_feature(enable = "avx2")]
#[inline]
fn sirala8(t: __m256i) -> __m128i {
    _mm_packs_epi32(_mm256_castsi256_si128(t), _mm256_extracti128_si256::<1>(t))
}

/// Bir sütun dörtlüsünün satırdan okuduğu en çok bayt: 4 ikili × 4 bayt adım + 16 baytlık son
/// pencere (`n` ikilide `4n + 12`).
pub(super) const PENCERE: usize = 28;
/// [`dolgulu_satir`] tamponu: en geniş satır (`2 · 127 + 8` piksel) + pencere payı.
pub(super) const DOLGULU: usize = 2 * (2 * 128 + 8) + PENCERE;

/// Yatay 8-tap için bir sütun dörtlüsünün satırdan bağımsız okuma düzeni.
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
    /// `x .. x + 4` sütunları; `dx ≤ 2048` (ofsetler en çok 6 piksel açılır).
    #[target_feature(enable = "avx2")]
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

/// İki sütun dörtlüsü bir ymm'in iki şeridinde.
#[derive(Clone, Copy)]
struct Sekizli {
    ofs: [usize; 2],
    maske: __m256i,
    kat: [__m256i; 4],
}

impl Sekizli {
    #[target_feature(enable = "avx2")]
    #[inline]
    fn yeni(a: Dortlu, b: Dortlu) -> Self {
        Self {
            ofs: [a.ofs, b.ofs],
            maske: _mm256_set_m128i(b.maske, a.maske),
            kat: [
                _mm256_set_m128i(b.kat[0], a.kat[0]),
                _mm256_set_m128i(b.kat[1], a.kat[1]),
                _mm256_set_m128i(b.kat[2], a.kat[2]),
                _mm256_set_m128i(b.kat[3], a.kat[3]),
            ],
        }
    }
}

/// Penceresi dilim sınırına taşan kaynak satırının (yalnız bölgenin son satırları) sıfır dolgulu
/// kopyası; dolgu pikselleri maskeyle sonuca girmez.
#[cold]
#[inline(never)]
pub(super) fn dolgulu_satir(src: &[u8], taban: usize) -> [u8; DOLGULU] {
    let mut t = [0u8; DOLGULU];
    let kalan = &src[taban..];
    let n = kalan.len().min(DOLGULU);
    t[..n].copy_from_slice(&kalan[..n]);
    t
}

/// Bir satırda sekiz sütunun `$n` ikililik toplamı (yuvarlanmış, kaydırılmış `i32`). **Makro:**
/// gövde çağıranın döngüsüne açılır (`#[target_feature]` işlevi `#[inline(always)]` olamaz).
macro_rules! yatay8 {
    ($n:tt, $src:expr, $taban:expr, $g:expr, $s:expr) => {{
        let (src, taban, g, s) = ($src, $taban, $g, $s);
        let a = chunk::<u8, { 4 * $n + 12 }>(src, taban + g.ofs[0]);
        let b = chunk::<u8, { 4 * $n + 12 }>(src, taban + g.ofs[1]);
        let mut t = s.yuv_h;
        for (k, kat) in g.kat[..$n].iter().enumerate() {
            let p = _mm256_set_m128i(load_u8x16(chunk(b, 4 * k)), load_u8x16(chunk(a, 4 * k)));
            t = _mm256_add_epi32(t, _mm256_madd_epi16(_mm256_shuffle_epi8(p, g.maske), *kat));
        }
        _mm256_sra_epi32(t, s.sh_h)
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

/// 8-tap ölçekli gövde (`w = 8 · Y · C ≥ 8`): `C` sütun grubu, grup başına `Y` ymm (`w = 8`'de 1,
/// üstünde 2).
///
/// Tek döngü (8 bpc gövdesiyle aynı yapı): çıktı satırı `y` için gereken ara satırlar halkaya
/// üretilir, sonra dikey satır yazılır.
///
/// Halka satır değil **satır çifti** tutar: yeni ara satır bir öncekiyle bir kez iç içe geçirilir
/// (`vpunpck*wd`) ve saklanır. Çıktı satırı çiftleri bellekten doğrudan `vpmaddwd` ile çarpar;
/// aynı satırlar sonraki çıktı satırlarında yeniden yüklenip eşlenmez. `Y = 1`'de iki sütun
/// dörtlüsü iki şerittedir ve bütün satır tek ymm'dir. İki yönde de yalnız süzgecin dolu
/// ikilileri ([`CIFT`]) işlenir; dikeyde kullanılmayan baş ve son satırlar üretilmez.
#[target_feature(enable = "avx2")]
fn olcekli16_8<const PREP: bool, const Y: usize, const C: usize>(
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
    const { assert!(Y == 1 || Y == 2) };
    let w = 8 * Y * C;
    let ib = if bitdepth_max == 4095 { 2 } else { 4 };
    let s = Sabit::yeni(6 - ib, if PREP { 6 } else { 6 + ib }, bitdepth_max);
    let (th, tv) = tablolar(f, w, h);
    let (nh, nv) = (CIFT[th], CIFT[tv]);
    let sifir = _mm256_setzero_si256();
    let bos = Sekizli {
        ofs: [0; 2],
        maske: sifir,
        kat: [sifir; 4],
    };
    // Grubun `i`'nci ymm'i: sütun dörtlüleri `i` ile `i + Y` (iki şerit).
    let mut grup = [[bos; Y]; C];
    for (g, x) in grup.iter_mut().zip((0..).step_by(8 * Y)) {
        for (g, x) in g.iter_mut().zip((x..).step_by(4)) {
            *g = Sekizli::yeni(
                Dortlu::yeni(th, mx, dx, x),
                Dortlu::yeni(th, mx, dx, x + 4 * Y),
            );
        }
    }
    // Son dörtlünün pencere sonu (bayt): dilimi aşan satır dolgulu kopyadan okunur.
    let kap = grup[C - 1][Y - 1].ofs[1] + 4 * nh + 12;
    let mut halka = [[[sifir; Y]; C]; 8];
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
                        let lo = yatay8!($n, kay, at, &g[0], &s);
                        let hi = if Y == 2 {
                            yatay8!($n, kay, at, &g[Y - 1], &s)
                        } else {
                            lo
                        };
                        let t = _mm256_packs_epi32(lo, hi);
                        let a = core::mem::replace(once, t);
                        cift[0] = _mm256_unpacklo_epi16(a, t);
                        if Y == 2 {
                            cift[Y - 1] = _mm256_unpackhi_epi16(a, t);
                        }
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
                    *k = _mm256_set1_epi32(ikili(kat, j));
                }
                for c in 0..C {
                    let mut t = [s.yuv_v; Y];
                    for (k, cift) in k.iter().zip(cift) {
                        for (t, cift) in t.iter_mut().zip(&cift[c]) {
                            *t = _mm256_add_epi32(*t, _mm256_madd_epi16(*k, *cift));
                        }
                    }
                    for t in &mut t {
                        *t = _mm256_sra_epi32(*t, s.sh_v);
                    }
                    sakla::<PREP, Y>(hd, y, 8 * Y * c, w, t, &s);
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

/// 8-tap dar gövde (`w = N` ∈ {2, 4}): yalnız `N` sütun, xmm; yatay süzgeç dört dokunuşludur (tek
/// [`Dortlu`], iki ikili). Halka geniş gövdedeki ([`olcekli16_8`]) gibi satır çifti tutar (yuva
/// başına tek xmm, ilk `N` ikili geçerli). Satır sırası, yuvarlama ve doyma aynı.
#[target_feature(enable = "avx2")]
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
    let (sh_h, sh_v) = (6 - ib, if PREP { 6 } else { 6 + ib });
    let (yuv_h, shh) = (_mm_set1_epi32((1 << sh_h) >> 1), _mm_cvtsi32_si128(sh_h));
    let (yuv_v, shv) = (_mm_set1_epi32((1 << sh_v) >> 1), _mm_cvtsi32_si128(sh_v));
    let (th, tv) = tablolar(f, N, h);
    let nv = CIFT[tv];
    let g = Dortlu::yeni(th, mx, dx, 0);
    let kap = g.ofs + 20;
    let bias = _mm_set1_epi32(PREP_BIAS);
    let max = _mm_set1_epi16(bitdepth_max as i16);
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
            let p = chunk::<u8, 20>(kay, at + g.ofs);
            let mut t = yuv_h;
            for (k, kat) in g.kat[..2].iter().enumerate() {
                let v = _mm_shuffle_epi8(load_u8x16(chunk(p, 4 * k)), g.maske);
                t = _mm_add_epi32(t, _mm_madd_epi16(v, *kat));
            }
            let t = _mm_sra_epi32(t, shh);
            let t = _mm_packs_epi32(t, t);
            halka[bas] = _mm_unpacklo_epi16(core::mem::replace(&mut onceki, t), t);
            bas = (bas + 1) & 7;
            satir += 1;
        }
        macro_rules! dikey {
            ($n:tt) => {{
                let mut t = yuv_v;
                for j in 0..$n {
                    let k = _mm_set1_epi32(ikili(kat, j));
                    t = _mm_add_epi32(t, _mm_madd_epi16(k, *cift!(halka, bas, $n, j)));
                }
                _mm_sra_epi32(t, shv)
            }};
        }
        let v = match nv {
            2 => dikey!(2),
            3 => dikey!(3),
            _ => dikey!(4),
        };
        if PREP {
            let p = _mm_packs_epi32(_mm_sub_epi32(v, bias), v);
            let o = y * N;
            if N == 4 {
                let b = _mm_cvtsi128_si64(p).to_le_bytes();
                for (k, t) in hd.tmp[o..o + 4].iter_mut().enumerate() {
                    *t = i16::from_le_bytes([b[2 * k], b[2 * k + 1]]);
                }
            } else {
                let b = _mm_cvtsi128_si32(p).to_le_bytes();
                hd.tmp[o] = i16::from_le_bytes([b[0], b[1]]);
                hd.tmp[o + 1] = i16::from_le_bytes([b[2], b[3]]);
            }
        } else {
            let p = _mm_min_epu16(_mm_packus_epi32(v, v), max);
            let o = y * hd.ds;
            if N == 4 {
                store_u8x8(chunk_mut(hd.dst, o), p);
            } else {
                *chunk_mut::<u8, 4>(hd.dst, o) = _mm_cvtsi128_si32(p).to_le_bytes();
            }
        }
        my += dy;
    }
}

/// Bilinear ölçekli gövde. `G` sütun kapasitesi (`w.max(8)`), `R = G + 16`.
#[target_feature(enable = "avx2")]
fn olcekli16_2<const PREP: bool, const G: usize, const R: usize>(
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
    let gw = w.max(8);
    let mut ofs = [0usize; G];
    // `(16 − m, m)`: `pmaddwd` ağırlık ikilisi (sütun başına iki `i16`; en çok 128 sütun).
    let mut agr = [0i16; 2 * 128];
    for x in 0..gw {
        if x < w {
            let t = mx + x as i32 * dx;
            ofs[x] = (t >> 10) as usize;
            let m = ((t & 1023) >> 6) as i16;
            agr[2 * x] = 16 - m;
            agr[2 * x + 1] = m;
        } else {
            ofs[x] = ofs[w - 1];
        }
    }
    let mut halka = [[0i16; R]; 2];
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
                let v = _mm256_setr_epi32(
                    p(g),
                    p(g + 1),
                    p(g + 2),
                    p(g + 3),
                    p(g + 4),
                    p(g + 5),
                    p(g + 6),
                    p(g + 7),
                );
                let t = _mm256_madd_epi16(v, load_i16x16(chunk(&agr, 2 * g)));
                let t = _mm256_sra_epi32(_mm256_add_epi32(t, s.yuv_h), s.sh_h);
                store_i16x8(chunk_mut(ara, g), sirala8(t));
                g += 8;
            }
            in_y += 1;
        }
        let m = (my & 1023) >> 6;
        let k = _mm256_set1_epi32((16 - m) | (m << 16));
        let (ra, rb) = (
            &halka[(src_y & 1) as usize],
            &halka[((src_y + 1) & 1) as usize],
        );
        let mut x = 0;
        while x < w {
            let a = load_i16x16(chunk(ra, x));
            let b = load_i16x16(chunk(rb, x));
            let lo = _mm256_add_epi32(_mm256_madd_epi16(_mm256_unpacklo_epi16(a, b), k), s.yuv_v);
            let hi = _mm256_add_epi32(_mm256_madd_epi16(_mm256_unpackhi_epi16(a, b), k), s.yuv_v);
            let lo = _mm256_sra_epi32(lo, s.sh_v);
            let hi = _mm256_sra_epi32(hi, s.sh_v);
            sakla::<PREP, 2>(hd, y, x, w, [lo, hi], &s);
            x += 16;
        }
        my += dy;
    }
}

/// Bilinear dar yol (`w = N` ∈ {2, 4, 8}): xmm; sütun başına piksel ikilisi
/// `(p, p+1)` (4 bayt, `u32`) `_mm_setr_epi32` ile toplanır (`N` sütun, fazlası
/// yok), ağırlık `(16−m, m)` `pmaddwd`; 2 satırlık halka yazmaçta, dikey
/// `pmaddwd`. Aritmetik geniş yolla aynı.
#[target_feature(enable = "avx2")]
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
    let (sh_h, sh_v) = (4 - ib, if PREP { 4 } else { 4 + ib });
    let (yuv_h, shh) = (_mm_set1_epi32((1 << sh_h) >> 1), _mm_cvtsi32_si128(sh_h));
    let (yuv_v, shv) = (_mm_set1_epi32((1 << sh_v) >> 1), _mm_cvtsi32_si128(sh_v));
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
        let lo = _mm_sra_epi32(_mm_add_epi32(lo, yuv_h), shh);
        if N == 8 {
            let hi = _mm_madd_epi16(_mm_setr_epi32(p(4), p(5), p(6), p(7)), a1);
            let hi = _mm_sra_epi32(_mm_add_epi32(hi, yuv_h), shh);
            _mm_packs_epi32(lo, hi)
        } else {
            _mm_packs_epi32(lo, lo)
        }
    };
    let bias = _mm_set1_epi32(PREP_BIAS);
    let max = _mm_set1_epi16(bitdepth_max as i16);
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
        let lo = _mm_sra_epi32(_mm_add_epi32(lo, yuv_v), shv);
        let hi = if N == 8 {
            let hi = _mm_madd_epi16(_mm_unpackhi_epi16(ra, rb), k);
            _mm_sra_epi32(_mm_add_epi32(hi, yuv_v), shv)
        } else {
            lo
        };
        if PREP {
            let v = _mm_packs_epi32(_mm_sub_epi32(lo, bias), _mm_sub_epi32(hi, bias));
            let o = y * N;
            match N {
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
            let v = _mm_min_epu16(_mm_packus_epi32(lo, hi), max);
            let o = y * hd.ds;
            match N {
                8 => store_u8x16(chunk_mut(hd.dst, o), v),
                4 => store_u8x8(chunk_mut(hd.dst, o), v),
                _ => *chunk_mut::<u8, 4>(hd.dst, o) = _mm_cvtsi128_si32(v).to_le_bytes(),
            }
        }
        my += dy;
    }
}

/// Genişlik sınıfı seçimi (8-tap ya da bilinear).
#[target_feature(enable = "avx2")]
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
            16 => olcekli16_2::<PREP, 16, 32>(hd, src, ss, w, h, mx, my, dx, dy, bm),
            32 => olcekli16_2::<PREP, 32, 48>(hd, src, ss, w, h, mx, my, dx, dy, bm),
            64 => olcekli16_2::<PREP, 64, 80>(hd, src, ss, w, h, mx, my, dx, dy, bm),
            _ => olcekli16_2::<PREP, 128, 144>(hd, src, ss, w, h, mx, my, dx, dy, bm),
        }
    } else {
        match w {
            ..=2 => olcekli16_8_dar::<PREP, 2>(hd, src, ss, h, mx, my, dx, dy, f, bm),
            4 => olcekli16_8_dar::<PREP, 4>(hd, src, ss, h, mx, my, dx, dy, f, bm),
            8 => olcekli16_8::<PREP, 1, 1>(hd, src, ss, h, mx, my, dx, dy, f, bm),
            16 => olcekli16_8::<PREP, 2, 1>(hd, src, ss, h, mx, my, dx, dy, f, bm),
            32 => olcekli16_8::<PREP, 2, 2>(hd, src, ss, h, mx, my, dx, dy, f, bm),
            64 => olcekli16_8::<PREP, 2, 4>(hd, src, ss, h, mx, my, dx, dy, f, bm),
            _ => olcekli16_8::<PREP, 2, 8>(hd, src, ss, h, mx, my, dx, dy, f, bm),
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
    // SAFETY: (1) ISA: bu işlevin adresi yalnız `Avx2Token` ile verilir
    // (`put_scaled_fn`); belirteç AVX2 tespiti + maske izninin kanıtıdır. (2) sınır:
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
    // SAFETY: (1) ISA: bu işlevin adresi yalnız `Avx2Token` ile verilir
    // (`prep_scaled_fn`); belirteç AVX2 tespitinin kanıtıdır. (2) sınır:
    // `olcekli16_sozlesmesi` okuma bölgesini, `tmp.len() ≥ w·h` çıktıyı kapsar;
    // erişimler denetimlidir. (3) hizalama/takma ad: `tmp` tek `&mut`, `src` `&`.
    unsafe { olcekli16_w::<true>(&mut hd, src, ss, w, h, mx, my, dx, dy, f, bdmax) }
}

/// 16 bpc `mc_scaled[filtre]` AVX2 yuvası (yalnız belirteçle).
#[must_use]
pub fn put_scaled_fn(_avx2: Avx2Token, f: Filter2d) -> McPutScaledFn {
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

/// 16 bpc `mct_scaled[filtre]` AVX2 yuvası (yalnız belirteçle).
#[must_use]
pub fn prep_scaled_fn(_avx2: Avx2Token, f: Filter2d) -> McPrepScaledFn {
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
