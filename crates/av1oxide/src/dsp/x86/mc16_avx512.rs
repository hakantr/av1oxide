//! MC 16 bpc (10/12 bit) AVX512ICL `put`/`prep` çekirdekleri — F4-MC e (P36):
//! `mc[0..9]`, `mct[0..9]`.
//!
//! ## Sözleşme
//!
//! AVX2 gövdesinin sözleşmesi ([`super::mc16`]): girişte O(1)
//! [`crate::dsp::mc::simd16_sozlesmesi`]; sözleşme dışı girdi skalere devreder
//! ve sayılır. Aynı giriş, aynı denetimden sonra `w < 16` bloklarını ve `w = 16` kopyalarını
//! AVX2 gövdesine verir. `w ≥ 16` şeritleri satır başına 24 piksel okur
//! (bölgeden bir piksel fazla: 2 bayt ≤ `MC_KUYRUK`; çıktıya karışmaz); yazma yalnız `h` satır
//! × `w` piksel.
//!
//! ## Yöntem
//!
//! AVX2 gövdesinin yöntemi 512 bitte: şerit 16 sütun × 2 satır, satır başına bir 256 bitlik yarı.
//! Süzgeç tap sınıfına göre 2, 4, 6 ya da 8 tap koşar; dikey geçişte satır ikilisi bir kez açılıp
//! katıldığı bütün çıktı satır çiftlerine birikir, ara satır belleğe yazılmaz. Çarpma ve toplama
//! `vpdpwssds` ile birleşiktir (toplamlar `i32`'den çok küçük, doygunluk oluşmaz; doygunluksuz biçimi
//! LLVM genel hedefte çarpma ve toplamaya böler). Yuvarlama AVX2 gövdesiyle aynıdır; katsayılar
//! kaydırma 8 ya da 16 bit olacak biçimde ölçeklenir, böylece çift ve tek sütun toplamlarının
//! kaydırılıp birleştirilmesi ve çıktı satırlarının paketlenmesi birer `vpermt2b`dir. Ara satırlar
//! sütun başına `(a, b)` ikilisi olarak tutulur; bir satır yukarıdaki ikili `vpshrdd` ile çıkar.

#![forbid(unsafe_code)]
#![allow(clippy::too_many_arguments)]

use super::mc::BILIN;
use super::mc16::{self as avx2, Hedef, Is, Tap, katsayi, satir_cifti};
use super::mem::{
    PencereMut, chunk, chunk_mut, load_u8x32, load_u8x64, store_i16x16, store_i16x32, store_u8x32,
    store_u8x64,
};
use crate::cpu::Avx512IclToken;
use crate::dsp::mc::{Filter2d, McPrepFn, McPutFn};
use core::arch::x86_64::{
    __m256i, __m512i, _mm_set1_epi16, _mm256_castsi256_si128, _mm256_setzero_si256,
    _mm512_alignr_epi8, _mm512_broadcast_i32x4, _mm512_castsi256_si512, _mm512_castsi512_si256,
    _mm512_dpwssds_epi32, _mm512_extracti64x4_epi64, _mm512_inserti64x4, _mm512_max_epi16,
    _mm512_min_epi16, _mm512_mullo_epi16, _mm512_permutex2var_epi8, _mm512_permutexvar_epi16,
    _mm512_set1_epi16, _mm512_set1_epi32, _mm512_setzero_si512, _mm512_shrdi_epi32,
    _mm512_shuffle_epi32, _mm512_sub_epi16,
};

/// `prep` ara değerinden çıkarılan sabit (dav1d `PREP_BIAS`, 16 bpc).
const PREP_BIAS: i32 = 8192;

// ---------------------------------------------------------------------------
// Giriş
// ---------------------------------------------------------------------------

/// Yol seçimi (`w ≥ 16`; ölçek ve yuvarlama türetimi AVX2 gövdesiyle aynı). Süzgeç türleri (`fh`,
/// `fv`) değerdir: her çekirdek ikilide `PREP` başına bir kez bulunur.
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi,avx512vnni,avx512vbmi2")]
#[inline(never)]
pub(super) fn govde<const PREP: bool>(
    hd: &mut Hedef<'_>,
    src: &[u8],
    ss: usize,
    w: usize,
    h: usize,
    fh: usize,
    fv: usize,
    mx: u8,
    my: u8,
    bitdepth_max: u16,
) {
    let on_iki = bitdepth_max == 4095;
    let ib = if on_iki { 2 } else { 4 };
    if mx == 0 && my == 0 {
        return kopya::<PREP>(hd, src, ss, w, h, ib);
    }
    // Katsayılar kaydırmayı bayt sınırına getirecek biçimde ölçeklenir: ara geçiş ve tek boyutlu yollar
    // `>> 8`, iki boyutlu `put` `>> 16`. Kaydırma, birleştirme ve paketleme böylece tek `vpermt2b`dir.
    let kat_ara = if on_iki { 16 } else { 64 };
    let bias = PREP_BIAS << 8;
    let mut d = Is {
        ss: u32::try_from(ss).expect("satır adımı"),
        w,
        h,
        kh: _mm256_setzero_si256(),
        kv: _mm256_setzero_si256(),
        rh: 0,
        rv: 0,
        max: bitdepth_max as i16,
    };
    if my == 0 {
        // `put`: (Σ + r_ara + (r_ib << sh_ara)) >> 6 ; `prep`: (Σ + r_ara) >> sh_ara − bias.
        let (kat, r) = match (PREP, on_iki) {
            (true, _) => (kat_ara, 128 - bias),
            (_, true) => (4, 160),
            _ => (4, 136),
        };
        let tap;
        (tap, d.kh) = katsayi(fh, w, mx, _mm_set1_epi16(kat));
        d.rh = r;
        return match tap {
            Tap::Iki => yol_h::<PREP, 1, 3>(hd, src, &d),
            Tap::Dort | Tap::Alti => yol_h::<PREP, 3, 1>(hd, src, &d),
            Tap::Sekiz => yol_h::<PREP, 4, 0>(hd, src, &d),
        };
    }
    if mx == 0 {
        // `put`: (Σ + 32) >> 6 ; `prep`: (Σ + r_ara) >> sh_ara − bias.
        let (kat, r) = if PREP {
            (kat_ara, 128 - bias)
        } else {
            (4, 128)
        };
        let tap;
        (tap, d.kv) = katsayi(fv, h, my, _mm_set1_epi16(kat));
        d.rv = r;
        return match tap {
            Tap::Iki => yol_v::<PREP, 1, 3>(hd, src, &d),
            Tap::Dort => yol_v::<PREP, 2, 2>(hd, src, &d),
            Tap::Alti => yol_v::<PREP, 3, 1>(hd, src, &d),
            Tap::Sekiz => yol_v::<PREP, 4, 0>(hd, src, &d),
        };
    }
    // `put`: (Σ + r) >> (6 + ib), `prep`: (Σ + 32) >> 6 − bias. Tap toplamı 64 olduğundan `put`
    // yuvarlaması ve `prep` payı yatay geçişin yuvarlamasına katılır.
    let (th, tv);
    (th, d.kh) = katsayi(fh, w, mx, _mm_set1_epi16(kat_ara));
    // İkinci geçiş: `prep` `·4 >> 8`; `put` `>> (6 + ib)` yerine 10 bitte `·64`, 12 bitte `·256`, `>> 16`.
    let kat_son = match (PREP, on_iki) {
        (true, _) => 4,
        (_, true) => 256,
        _ => 64,
    };
    (tv, d.kv) = katsayi(fv, h, my, _mm_set1_epi16(kat_son));
    if PREP {
        (d.rh, d.rv) = (128 - bias, 128);
    } else {
        d.rh = 128 + ((1 << (ib - 1)) << 8);
    }
    match (th, tv) {
        (Tap::Iki, _) => yol_hv::<PREP, 1, 3, 1, 3>(hd, src, &d),
        (Tap::Sekiz, Tap::Dort) => yol_hv::<PREP, 4, 0, 2, 2>(hd, src, &d),
        (Tap::Sekiz, Tap::Sekiz) => yol_hv::<PREP, 4, 0, 4, 0>(hd, src, &d),
        (Tap::Sekiz, _) => yol_hv::<PREP, 4, 0, 3, 1>(hd, src, &d),
        (_, Tap::Dort) => yol_hv::<PREP, 3, 1, 2, 2>(hd, src, &d),
        (_, Tap::Sekiz) => yol_hv::<PREP, 3, 1, 4, 0>(hd, src, &d),
        _ => yol_hv::<PREP, 3, 1, 3, 1>(hd, src, &d),
    }
}

// ---------------------------------------------------------------------------
// Ortak yardımcılar
// ---------------------------------------------------------------------------

/// Bir satırın şeritte okunan bölgesi: 24 piksel (16 çıktı × 8 tap = 23; son piksel çıktıya karışmaz).
const PENCERE16: usize = 48;

/// İki satırın aynı sütunundan 16'şar piksel: `[a | b]`.
#[target_feature(enable = "avx512f,avx512bw")]
#[inline]
fn yukle2(a: &[u8; 32], b: &[u8; 32]) -> __m512i {
    _mm512_inserti64x4::<1>(_mm512_castsi256_si512(load_u8x32(a)), load_u8x32(b))
}

/// Tap ikilileri ayrı ayrı bütün dword'lere yayılmış.
#[target_feature(enable = "avx512f,avx512bw")]
#[inline]
fn kat512(k: __m256i) -> [__m512i; 4] {
    let k = _mm512_broadcast_i32x4(_mm256_castsi256_si128(k));
    [
        _mm512_shuffle_epi32::<0x00>(k),
        _mm512_shuffle_epi32::<0x55>(k),
        _mm512_shuffle_epi32::<0xAA>(k),
        _mm512_shuffle_epi32::<0xFF>(k),
    ]
}

/// `B / 2` piksel sağa kayık pencere: `v0` şerit `L`'de piksel `8L..8L + 7`, `v1` `8L + 8..8L + 15`.
#[target_feature(enable = "avx512f,avx512bw")]
#[inline]
fn kayik(v0: __m512i, v1: __m512i, b: usize) -> __m512i {
    match b {
        0 => v0,
        2 => _mm512_alignr_epi8::<2>(v1, v0),
        4 => _mm512_alignr_epi8::<4>(v1, v0),
        6 => _mm512_alignr_epi8::<6>(v1, v0),
        8 => _mm512_alignr_epi8::<8>(v1, v0),
        10 => _mm512_alignr_epi8::<10>(v1, v0),
        12 => _mm512_alignr_epi8::<12>(v1, v0),
        _ => _mm512_alignr_epi8::<14>(v1, v0),
    }
}

/// İki satırın 16'şar çıktısının yatay tap toplamları + `r`: çift çıktılar `x + S + 2i`, tek
/// çıktılar `x + S + 2i + 1` piksel ofsetinden (`dword j` = çıktı `2j` / `2j + 1`). Pencereler satır
/// başına iki yüklemeden kaydırılarak türetilir (her ofsetten yükleme önbellek satırını kesiyordu).
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi,avx512vnni,avx512vbmi2")]
#[inline]
fn yatay_toplam<const P: usize, const S: usize>(
    a: &[u8; PENCERE16],
    b: &[u8; PENCERE16],
    k: &[__m512i; 4],
    r: __m512i,
) -> (__m512i, __m512i) {
    let (v0, v1) = (
        yukle2(chunk(a, 0), chunk(b, 0)),
        yukle2(chunk(a, 16), chunk(b, 16)),
    );
    let (mut cift, mut tek) = (r, r);
    for (i, ki) in k.iter().enumerate().take(P) {
        let o = 2 * (S + 2 * i);
        cift = _mm512_dpwssds_epi32(cift, kayik(v0, v1, o), *ki);
        tek = _mm512_dpwssds_epi32(tek, kayik(v0, v1, o + 2), *ki);
    }
    (cift, tek)
}

/// Dikey süzgecin birikimi: satır ikilisi `q` (çıktı satırı `y`'nin son tap ikilisi) `P` çıktı satır
/// çiftine katılır; dönen değer `y` (ve üst yarıda `y + 1`) için tamamlanmış toplamdır. `b[i]`:
/// `y + 2(i + 1)` çıktısının şimdiye kadarki toplamı; `r` yuvarlaması toplamın başlangıcıdır.
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi,avx512vnni,avx512vbmi2")]
#[inline]
fn biriktir<const P: usize>(
    b: &mut [__m512i; 3],
    q: __m512i,
    k: &[__m512i; 4],
    r: __m512i,
) -> __m512i {
    if P == 1 {
        return _mm512_dpwssds_epi32(r, q, k[0]);
    }
    let cikti = _mm512_dpwssds_epi32(b[0], q, k[P - 1]);
    for i in 0..P - 2 {
        b[i] = _mm512_dpwssds_epi32(b[i + 1], q, k[P - 2 - i]);
    }
    b[P - 2] = _mm512_dpwssds_epi32(r, q, k[0]);
    cikti
}

/// `vpermt2b` dizini: `(cift, tek)` toplamlarının 8..23. bitleri → `[a satırı | b satırı]`, sıralı.
static SATIRLAR: [u8; 64] = dizin(false, 1);
/// `vpermt2b` dizini: `(cift, tek)` toplamlarının 8..23. bitleri → `dword c = (a[c], b[c])`.
static CIFTLER: [u8; 64] = dizin(true, 1);
/// `vpermt2b` dizini: iki çıktı satırının toplamlarının 8..23. bitleri → `[y | y + 1]`.
static CIKTI8: [u8; 64] = cikti(1);
/// `vpermt2b` dizini: iki çıktı satırının toplamlarının 16..31. bitleri → `[y | y + 1]`.
static CIKTI16: [u8; 64] = cikti(2);
/// `vpermw` dizini: `[a | b]` satırları → `dword c = (a[c], b[c])`.
static IKILE: [u8; 64] = {
    let mut d = [0; 64];
    let mut c = 0;
    while c < 16 {
        d[4 * c] = c as u8;
        d[4 * c + 2] = 16 + c as u8;
        c += 1;
    }
    d
};

/// Çift toplam yazmacının `dword j`si sütun `2j`, tek toplamınki `2j + 1`dir (satır `b` üst yarıda);
/// her sonuç sözcüğü ilgili `dword`ün `bayt` ve `bayt + 1` baytlarıdır.
const fn dizin(ciftle: bool, bayt: u8) -> [u8; 64] {
    let mut d = [0; 64];
    let mut c = 0;
    while c < 16 {
        let mut satir = 0;
        while satir < 2 {
            let kaynak = 64 * (c % 2) as u8 + 4 * (8 * satir + c / 2) as u8 + bayt;
            let hedef = if ciftle {
                4 * c + 2 * satir
            } else {
                32 * satir + 2 * c
            };
            d[hedef] = kaynak;
            d[hedef + 1] = kaynak + 1;
            satir += 1;
        }
        c += 1;
    }
    d
}

/// Satır `y`nin 16 toplamı ilk, `y + 1`inki ikinci yazmaçta.
const fn cikti(bayt: u8) -> [u8; 64] {
    let mut d = [0; 64];
    let mut c = 0;
    while c < 32 {
        d[2 * c] = 4 * c as u8 + bayt;
        d[2 * c + 1] = 4 * c as u8 + bayt + 1;
        c += 1;
    }
    d
}

/// `[önceki çiftin b satırı, bu çiftin a satırı]` ikilileri: `dword c = (onceki.b[c], v.a[c])`.
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi2")]
#[inline]
fn bir_ust(onceki: __m512i, v: __m512i) -> __m512i {
    _mm512_shrdi_epi32::<16>(onceki, v)
}

/// `put` kırpması: `[0, max]` (toplamların kaydırılmış değeri `i16`'ya sığar).
#[target_feature(enable = "avx512f,avx512bw")]
#[inline]
fn kirp<const PREP: bool>(v: __m512i, max: __m512i) -> __m512i {
    if PREP {
        v
    } else {
        _mm512_min_epi16(_mm512_max_epi16(v, _mm512_setzero_si512()), max)
    }
}

/// `v`'nin iki yarısını `y` ve `y + 1` satırlarının `x..x + 16` çıktılarına yazar.
#[target_feature(enable = "avx512f,avx512bw")]
#[inline]
fn yaz16<const PREP: bool>(hd: &mut Hedef<'_>, w: usize, x: usize, y: usize, v: __m512i) {
    let (a, b) = (_mm512_castsi512_si256(v), _mm512_extracti64x4_epi64::<1>(v));
    if PREP {
        let t = &mut hd.tmp[y * w + x..][..w + 16];
        store_i16x16(chunk_mut(t, 0), a);
        store_i16x16(chunk_mut(t, w), b);
    } else {
        let t = &mut hd.dst[y * hd.ds + 2 * x..][..hd.ds + 32];
        store_u8x32(chunk_mut(t, 0), a);
        store_u8x32(chunk_mut(t, hd.ds), b);
    }
}

// ---------------------------------------------------------------------------
// Yollar (`w ≥ 16`)
// ---------------------------------------------------------------------------

/// Kopya (`w ≥ 32`): `put` olduğu gibi, `prep` `(p << ib) − 8192`; genişlik dalı satır döngüsünün
/// dışında.
#[target_feature(enable = "avx512f,avx512bw")]
#[inline(never)]
fn kopya<const PREP: bool>(hd: &mut Hedef<'_>, src: &[u8], ss: usize, w: usize, h: usize, ib: u32) {
    match w {
        32 => kopya_w::<PREP, 32, 64>(hd, src, ss, h, ib),
        64 => kopya_w::<PREP, 64, 128>(hd, src, ss, h, ib),
        _ => kopya_w::<PREP, 128, 256>(hd, src, ss, h, ib),
    }
}

/// `W` sütun (`B = 2·W` bayt) × 2 satır adımı. Döngü belleğe bağlıdır: sınır denetimi satır çiftinde
/// birdir ve her yükleme komutunun adımı sabittir (`2·ss`); araya giren adres ve denetim komutları
/// aynı anda bekleyen önbellek ıskası sayısını düşürüyordu.
#[target_feature(enable = "avx512f,avx512bw")]
#[inline]
fn kopya_w<const PREP: bool, const W: usize, const B: usize>(
    hd: &mut Hedef<'_>,
    src: &[u8],
    ss: usize,
    h: usize,
    ib: u32,
) {
    let mut o = 3 * ss + 6;
    if !PREP {
        let mut dw = PencereMut::yeni(hd.dst, 0, hd.ds, h, B).expect("kopya: hedef dışında");
        let mut im = dw.imlec::<B>(0);
        for _ in (0..h).step_by(2) {
            let (a, b) = satir_cifti::<B>(src, o, ss);
            let [da, db] = im.satirlar_mut::<2, B>();
            for (d, s) in [(da, a), (db, b)] {
                for x in (0..B).step_by(64) {
                    store_u8x64(chunk_mut(d, x), load_u8x64(chunk(s, x)));
                }
            }
            o += 2 * ss;
        }
        return;
    }
    let kat = _mm512_set1_epi16(1 << ib);
    let bias = _mm512_set1_epi16(PREP_BIAS as i16);
    for t in hd.tmp[..W * h].chunks_exact_mut(2 * W) {
        let (a, b) = satir_cifti::<B>(src, o, ss);
        let (ta, tb) = t.split_at_mut(W);
        for (t, s) in [(ta, a), (tb, b)] {
            for x in (0..W).step_by(32) {
                let v = _mm512_mullo_epi16(load_u8x64(chunk(s, 2 * x)), kat);
                store_i16x32(chunk_mut(t, x), _mm512_sub_epi16(v, bias));
            }
        }
        o += 2 * ss;
    }
}

/// Yalnız yatay: 16 sütunluk şerit × 2 satır; dolgu satırı `y + 3`.
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi,avx512vnni,avx512vbmi2")]
#[inline(never)]
fn yol_h<const PREP: bool, const P: usize, const S: usize>(hd: &mut Hedef<'_>, src: &[u8], d: &Is) {
    let (ss, w, h) = (d.ss as usize, d.w, d.h);
    let k = kat512(d.kh);
    let (r, max) = (_mm512_set1_epi32(d.rh), _mm512_set1_epi16(d.max));
    let dizin = load_u8x64(&SATIRLAR);
    for y in (0..h).step_by(2) {
        let o = (y + 3) * ss;
        for x in (0..w).step_by(16) {
            let (a, b) = satir_cifti(src, o + 2 * x, ss);
            let (cift, tek) = yatay_toplam::<P, S>(a, b, &k, r);
            let v = _mm512_permutex2var_epi8(cift, dizin, tek);
            yaz16::<PREP>(hd, w, x, y, kirp::<PREP>(v, max));
        }
    }
}

/// Yalnız dikey: dolgu sütunu `x + 3`; 16 sütunluk şeritler aşağı doğru ikişer satır yürür, satır
/// ikilileri bir kez kurulup [`biriktir`] ile `P` çıktıya katılır.
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi,avx512vnni,avx512vbmi2")]
#[inline(never)]
fn yol_v<const PREP: bool, const P: usize, const S: usize>(hd: &mut Hedef<'_>, src: &[u8], d: &Is) {
    let (ss, w, h) = (d.ss as usize, d.w, d.h);
    let k = kat512(d.kv);
    let (r, max) = (_mm512_set1_epi32(d.rv), _mm512_set1_epi16(d.max));
    let (ikile, cikti) = (load_u8x64(&IKILE), load_u8x64(&CIKTI8));
    for x in (0..w).step_by(16) {
        let mut o = S * ss + 2 * (x + 3);
        let ilk = yukle2(chunk(src, o), chunk(src, o));
        let mut onceki = _mm512_permutexvar_epi16(ikile, ilk);
        o += ss;
        let (mut ba, mut bb) = ([r; 3], [r; 3]);
        for _ in 1..P {
            let (a, b) = satir_cifti(src, o, ss);
            let v = _mm512_permutexvar_epi16(ikile, yukle2(a, b));
            o += 2 * ss;
            biriktir::<P>(&mut ba, bir_ust(onceki, v), &k, r);
            biriktir::<P>(&mut bb, v, &k, r);
            onceki = v;
        }
        for y in (0..h).step_by(2) {
            let (a, b) = satir_cifti(src, o, ss);
            let v = _mm512_permutexvar_epi16(ikile, yukle2(a, b));
            o += 2 * ss;
            let ya = biriktir::<P>(&mut ba, bir_ust(onceki, v), &k, r);
            let yb = biriktir::<P>(&mut bb, v, &k, r);
            onceki = v;
            let v = _mm512_permutex2var_epi8(ya, cikti, yb);
            yaz16::<PREP>(hd, w, x, y, kirp::<PREP>(v, max));
        }
    }
}

/// İki boyutlu: 16 sütunluk şeritler aşağı doğru ikişer satır yürür. Yatay ara satır çifti belleğe
/// yazılmadan, sütun başına `(a, b)` ikilisi olarak dikey birikime girer (ara satır halkası yok).
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi,avx512vnni,avx512vbmi2")]
#[inline(never)]
fn yol_hv<const PREP: bool, const P: usize, const S: usize, const PV: usize, const SV: usize>(
    hd: &mut Hedef<'_>,
    src: &[u8],
    d: &Is,
) {
    let (ss, w, h) = (d.ss as usize, d.w, d.h);
    let (kh, kv) = (kat512(d.kh), kat512(d.kv));
    let rh = _mm512_set1_epi32(d.rh);
    let (rv, max) = (_mm512_set1_epi32(d.rv), _mm512_set1_epi16(d.max));
    let ciftler = load_u8x64(&CIFTLER);
    let cikti = load_u8x64(if PREP { &CIKTI8 } else { &CIKTI16 });
    for x in (0..w).step_by(16) {
        let mut o = SV * ss + 2 * x;
        let (cift, tek) = yatay_toplam::<P, S>(chunk(src, o), chunk(src, o), &kh, rh);
        let mut onceki = _mm512_permutex2var_epi8(cift, ciftler, tek);
        o += ss;
        let (mut ba, mut bb) = ([rv; 3], [rv; 3]);
        for _ in 1..PV {
            let (a, b) = satir_cifti(src, o, ss);
            let (cift, tek) = yatay_toplam::<P, S>(a, b, &kh, rh);
            let v = _mm512_permutex2var_epi8(cift, ciftler, tek);
            o += 2 * ss;
            biriktir::<PV>(&mut ba, bir_ust(onceki, v), &kv, rv);
            biriktir::<PV>(&mut bb, v, &kv, rv);
            onceki = v;
        }
        for y in (0..h).step_by(2) {
            let (a, b) = satir_cifti(src, o, ss);
            let (cift, tek) = yatay_toplam::<P, S>(a, b, &kh, rh);
            let v = _mm512_permutex2var_epi8(cift, ciftler, tek);
            o += 2 * ss;
            let ya = biriktir::<PV>(&mut ba, bir_ust(onceki, v), &kv, rv);
            let yb = biriktir::<PV>(&mut bb, v, &kv, rv);
            onceki = v;
            let v = _mm512_permutex2var_epi8(ya, cikti, yb);
            yaz16::<PREP>(hd, w, x, y, kirp::<PREP>(v, max));
        }
    }
}

// ---------------------------------------------------------------------------
// Yuvalar
// ---------------------------------------------------------------------------

/// 16 bpc `mc[f]` AVX512ICL yuvası (yalnız belirteçle).
#[must_use]
pub fn put16_fn(_avx512: Avx512IclToken, f: Filter2d) -> McPutFn {
    use Filter2d as F;
    match f {
        F::Regular => avx2::put16_giris_icl::<0, 0>,
        F::RegularSmooth => avx2::put16_giris_icl::<0, 1>,
        F::RegularSharp => avx2::put16_giris_icl::<0, 2>,
        F::SharpRegular => avx2::put16_giris_icl::<2, 0>,
        F::SharpSmooth => avx2::put16_giris_icl::<2, 1>,
        F::Sharp => avx2::put16_giris_icl::<2, 2>,
        F::SmoothRegular => avx2::put16_giris_icl::<1, 0>,
        F::Smooth => avx2::put16_giris_icl::<1, 1>,
        F::SmoothSharp => avx2::put16_giris_icl::<1, 2>,
        F::Bilinear => avx2::put16_giris_icl::<BILIN, BILIN>,
    }
}

/// 16 bpc `mct[f]` AVX512ICL yuvası (yalnız belirteçle).
#[must_use]
pub fn prep16_fn(_avx512: Avx512IclToken, f: Filter2d) -> McPrepFn {
    use Filter2d as F;
    match f {
        F::Regular => avx2::prep16_giris_icl::<0, 0>,
        F::RegularSmooth => avx2::prep16_giris_icl::<0, 1>,
        F::RegularSharp => avx2::prep16_giris_icl::<0, 2>,
        F::SharpRegular => avx2::prep16_giris_icl::<2, 0>,
        F::SharpSmooth => avx2::prep16_giris_icl::<2, 1>,
        F::Sharp => avx2::prep16_giris_icl::<2, 2>,
        F::SmoothRegular => avx2::prep16_giris_icl::<1, 0>,
        F::Smooth => avx2::prep16_giris_icl::<1, 1>,
        F::SmoothSharp => avx2::prep16_giris_icl::<1, 2>,
        F::Bilinear => avx2::prep16_giris_icl::<BILIN, BILIN>,
    }
}
