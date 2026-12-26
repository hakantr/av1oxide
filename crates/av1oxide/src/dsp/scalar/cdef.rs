//! CDEF skaler (referans) çekirdekleri — S15.4 pilotu.
//!
//! Sonuçlar dav1d `src/cdef_tmpl.c` ile bit düzeyinde aynıdır; satır referansları
//! ilgili kodun yanındadır. `dir` çekirdeği C'nin satır satır portudur. `filter`
//! çekirdeği aynı sonucu farklı bir düzenle hesaplar: dokunuşlar blok başına bir kez
//! çıkarılır, her satır `W` şeritlik dizilerde süzülür (bkz. `filter_bpc`). Eski
//! piksel kipi gövde testte başvuru olarak durur. C'nin tanımsız davranışı (negatif
//! kaydırma, `ulog2(0)`) **taşınmaz**, yerine tanımlı ve belgelenmiş davranış konur;
//! geri kalan her aritmetik açık genişletme (`i32`) ile tanımlıdır.
//!
//! ## Bit derinliği monomorfizasyonu
//!
//! Gövdeler `const BPC: u32` ile tek yazılır; `8`/`10`/`12` için üç ayrı
//! örnekleme üretilir. Böylece piksel erişimi ([`px_at`] ve satır kopyaları) ve
//! `bitdepth_min_8` dalları derleme zamanında kaybolur.
//!
//! ## Sözleşme dışı girdiler
//!
//! | Girdi | dav1d C | Bu port |
//! |---|---|---|
//! | `pri_strength == 0 && sec_strength == 0` | `assert` düşer; `NDEBUG`'da `ulog2(0)` + negatif kaydırma → **UB** | `dst` **değişmeden** bırakılır (tanımlı) |
//! | `sec_shift < 0` (`damping < ulog2(sec)`) | negatif kaydırma → **UB** | 0'a kırpılır (tanımlı) |
//! | `dir > 7`, güçler aralık dışı | tanımsız | hata ayıklamada `debug_assert`, serbest'te maskelenir/kırpılır |

// Döngüler dav1d kaynağındaki indekslemeyi **birebir** yansıtır
// (`partial_sum_*[n]`, `cdef_dirs[k]`); denetim izi bu yüzden korunur.
#![allow(clippy::needless_range_loop)]
#![forbid(unsafe_code)]

use core::hint::select_unpredictable;

#[cfg(test)]
use crate::dsp::cdef::px_put;
use crate::dsp::cdef::{
    CDEF_DIRECTIONS, CdefBitDepth, CdefDirResult, CdefEdgeFlags, CdefFilterParams,
    DIR_CENTER_WEIGHT, DIV_TABLE, TMP_BASE, TMP_BUF_LEN, TMP_FILL, TMP_STRIDE, clamped_shift,
    constrain, px_at, tmp_index, ulog2,
};

/// `apply_sign`in `umin`/`imax`/`iclip` yardımcıları (dav1d `include/common/intops.h:35-53`).
///
/// `umin` C'de **unsigned** parametre alır; `INT16_MIN` dolgusunun "unsigned'da
/// büyük" davranışı buna dayanır (`src/cdef_tmpl.c:47-48`), bu yüzden burada da
/// bit deseni `u32` üzerinden karşılaştırılır.
#[cfg(test)]
#[inline]
fn umin(a: i32, b: i32) -> i32 {
    if (a as u32) < (b as u32) { a } else { b }
}

#[cfg(test)]
#[inline]
fn imax(a: i32, b: i32) -> i32 {
    if a > b { a } else { b }
}

#[inline]
fn iclip(v: i32, min: i32, max: i32) -> i32 {
    if v < min {
        min
    } else if v > max {
        max
    } else {
        v
    }
}

/// Skaler `dir` çekirdeği — dav1d `cdef_find_dir_c`; `BPC` (8/10/12) ile
/// monomorfize yuva girişi (F3c). `bit_depth` imzada kalır ve yalnız yuva ile
/// çağıranın uyumu `debug_assert` ile denetlenir.
pub fn find_dir<const BPC: u32>(
    img: &[u8],
    stride: usize,
    bit_depth: CdefBitDepth,
) -> CdefDirResult {
    if bit_depth.bits() != BPC {
        return CdefDirResult { dir: 0, var: 0 };
    }
    find_dir_bpc::<BPC>(img, stride)
}

/// `dir` gövdesi — dav1d `src/cdef_tmpl.c:239-305`.
fn find_dir_bpc<const BPC: u32>(img: &[u8], stride: usize) -> CdefDirResult {
    let bpp = if BPC == 8 { 1usize } else { 2 };
    let bd_min_8 = BPC - 8;
    let Some(need) = 7usize
        .checked_mul(stride)
        .and_then(|v| v.checked_add(8 * bpp))
    else {
        return CdefDirResult { dir: 0, var: 0 };
    };
    if img.len() < need {
        return CdefDirResult { dir: 0, var: 0 };
    }

    // Kısmi toplamlar (dav1d `src/cdef_tmpl.c:243-245`).
    let mut partial_sum_hv = [[0i32; 8]; 2];
    let mut partial_sum_diag = [[0i32; 15]; 2];
    let mut partial_sum_alt = [[0i32; 11]; 4];

    for y in 0..8usize {
        for x in 0..8usize {
            // dav1d `src/cdef_tmpl.c:249`
            let px = (i32::from(px_at::<BPC>(img, y * stride + x * bpp)) >> bd_min_8) - 128;

            partial_sum_diag[0][y + x] = partial_sum_diag[0][y + x].wrapping_add(px);
            partial_sum_alt[0][y + (x >> 1)] = partial_sum_alt[0][y + (x >> 1)].wrapping_add(px);
            partial_sum_hv[0][y] = partial_sum_hv[0][y].wrapping_add(px);
            partial_sum_alt[1][3 + y - (x >> 1)] =
                partial_sum_alt[1][3 + y - (x >> 1)].wrapping_add(px);
            partial_sum_diag[1][7 + y - x] = partial_sum_diag[1][7 + y - x].wrapping_add(px);
            partial_sum_alt[2][3 - (y >> 1) + x] =
                partial_sum_alt[2][3 - (y >> 1) + x].wrapping_add(px);
            partial_sum_hv[1][x] = partial_sum_hv[1][x].wrapping_add(px);
            partial_sum_alt[3][(y >> 1) + x] = partial_sum_alt[3][(y >> 1) + x].wrapping_add(px);
        }
    }

    // Maliyetler (dav1d `src/cdef_tmpl.c:263-292`). `unsigned` semantiği:
    // `(int * int) as u32` + `wrapping_*` — C'de taşma tanımlıdır (mod 2^32).
    let mut cost = [0u32; 8];

    for n in 0..8usize {
        let hv0 = partial_sum_hv[0][n];
        let hv1 = partial_sum_hv[1][n];
        cost[2] = cost[2].wrapping_add(hv0.wrapping_mul(hv0) as u32);
        cost[6] = cost[6].wrapping_add(hv1.wrapping_mul(hv1) as u32);
    }
    cost[2] = cost[2].wrapping_mul(DIR_CENTER_WEIGHT);
    cost[6] = cost[6].wrapping_mul(DIR_CENTER_WEIGHT);

    for n in 0..7usize {
        let d = DIV_TABLE[n];
        let a = partial_sum_diag[0][n];
        let b = partial_sum_diag[0][14 - n];
        cost[0] = cost[0].wrapping_add(
            (a.wrapping_mul(a).wrapping_add(b.wrapping_mul(b)) as u32).wrapping_mul(d),
        );
        let a = partial_sum_diag[1][n];
        let b = partial_sum_diag[1][14 - n];
        cost[4] = cost[4].wrapping_add(
            (a.wrapping_mul(a).wrapping_add(b.wrapping_mul(b)) as u32).wrapping_mul(d),
        );
    }
    let c0 = partial_sum_diag[0][7];
    let c1 = partial_sum_diag[1][7];
    cost[0] = cost[0].wrapping_add((c0.wrapping_mul(c0) as u32).wrapping_mul(DIR_CENTER_WEIGHT));
    cost[4] = cost[4].wrapping_add((c1.wrapping_mul(c1) as u32).wrapping_mul(DIR_CENTER_WEIGHT));

    for n in 0..4usize {
        let mut acc = 0u32;
        for m in 0..5usize {
            let v = partial_sum_alt[n][3 + m];
            acc = acc.wrapping_add(v.wrapping_mul(v) as u32);
        }
        acc = acc.wrapping_mul(DIR_CENTER_WEIGHT);
        for m in 0..3usize {
            let d = DIV_TABLE[2 * m + 1];
            let a = partial_sum_alt[n][m];
            let b = partial_sum_alt[n][10 - m];
            acc = acc.wrapping_add(
                (a.wrapping_mul(a).wrapping_add(b.wrapping_mul(b)) as u32).wrapping_mul(d),
            );
        }
        cost[n * 2 + 1] = acc;
    }

    // En iyi yön: **katı** `>` (dav1d `src/cdef_tmpl.c:294-301`).
    let mut best_dir = 0usize;
    let mut best_cost = cost[0];
    for n in 1..8usize {
        if cost[n] > best_cost {
            best_cost = cost[n];
            best_dir = n;
        }
    }

    // dav1d `src/cdef_tmpl.c:303`
    CdefDirResult {
        dir: best_dir as u8,
        var: best_cost.wrapping_sub(cost[best_dir ^ 4]) >> 10,
    }
}

/// Skaler `filter` çekirdeği — dav1d `cdef_filter_block_c`; `BPC` ile
/// monomorfize yuva girişi (F3c). Blok boyutu (`fb[0..2]`) `params.size`
/// içindedir; `params.bit_depth` yalnız `debug_assert` ile denetlenir.
pub fn filter<const BPC: u32>(
    dst: &mut [u8],
    stride: usize,
    left: &[u8],
    top: &[u8],
    bottom: &[u8],
    params: CdefFilterParams,
) {
    if params.bit_depth.bits() != BPC {
        return;
    }
    filter_bpc::<BPC>(dst, stride, left, top, bottom, params);
}

/// `filter` gövdesi: satır kipinde süzgeç (S profilleri ve SIMD'siz işlemciler).
///
/// Sonuç dav1d `src/cdef_tmpl.c:104-216` ile bit düzeyinde aynıdır; hesap düzeni farklıdır:
/// - Dolgu tamponu satır dilimleriyle doldurulur (piksel başına denetim yok).
/// - Bloğun 4, 8 ya da 12 dokunuşunun göreli konumu bir kez çıkarılır ([`Dokunus`]).
/// - Her satırda dokunuş başına tek bir `[i16; W]` penceresi alınır, toplam ve sınırlar
///   `W` şeritlik dizilerde birikir. İç döngüde dilim denetimi yoktur; derleyici
///   vektörleştirebiliyorsa (S1) şeritleri paketler, S0'da düz döngü kalır.
///
/// Eşdeğerlik notları:
/// - Merkez piksel `tmp`ten okunur; `tmp` gövdesi `dst`nin süzülmemiş kopyasıdır ve
///   dokunuşlar yalnız `tmp`i okur.
/// - dav1d'nin `umin`'i (işaretsiz karşılaştırma) `u16` alt sınırla yapılır: dolgu
///   `i16::MIN` `u16`'da 32768'dir, 12 bitlik pikselden büyüktür; bu yüzden alt sınıra
///   hiçbir zaman girmez. Üst sınır işaretli `i16` ile alınır, dolgu ona da girmez.
/// - Tamsayı toplamı ve sınırlar sıradan bağımsızdır; ara değerler taşmaz.
fn filter_bpc<const BPC: u32>(
    dst: &mut [u8],
    stride: usize,
    left: &[u8],
    top: &[u8],
    bottom: &[u8],
    params: CdefFilterParams,
) {
    let bpp = if BPC == 8 { 1usize } else { 2 };
    let w = params.size.w();
    let h = params.size.h();
    if u32::from(params.pri_strength) > (15 << (BPC - 8))
        || u32::from(params.sec_strength) > (4 << (BPC - 8))
    {
        return;
    }
    let pri_strength = i32::from(params.pri_strength);
    let sec_strength = i32::from(params.sec_strength);
    // dav1d `src/cdef_tmpl.c:190-191`: ikisi de sıfırsa sonuç "değişiklik yok"tur.
    if pri_strength == 0 && sec_strength == 0 {
        return;
    }

    let has_left = params.edges.contains(CdefEdgeFlags::HAVE_LEFT);
    let has_right = params.edges.contains(CdefEdgeFlags::HAVE_RIGHT);
    let has_top = params.edges.contains(CdefEdgeFlags::HAVE_TOP);
    let has_bottom = params.edges.contains(CdefEdgeFlags::HAVE_BOTTOM);

    // dav1d `src/cdef_tmpl.c:63-79` — okuma penceresinin sınırları.
    let x_start: i32 = if has_left { -2 } else { 0 };
    let x_end: i32 = if has_right { w as i32 + 2 } else { w as i32 };
    let dst_row_bytes = (x_end as usize) * bpp;
    let tb_row_bytes = ((x_end + 2) as usize) * bpp;
    let dst_ok = (h - 1)
        .checked_mul(stride)
        .and_then(|v| v.checked_add(dst_row_bytes))
        .is_some_and(|need| dst.len() >= need);
    let left_ok = !has_left || left.len() >= h * 2 * bpp;
    let top_ok = !has_top
        || stride
            .checked_add(tb_row_bytes)
            .is_some_and(|need| top.len() >= need);
    let bottom_ok = !has_bottom
        || stride
            .checked_add(tb_row_bytes)
            .is_some_and(|need| bottom.len() >= need);
    if !dst_ok || !left_ok || !top_ok || !bottom_ok {
        return;
    }

    // Dokunuşlar (dav1d `src/cdef_tmpl.c:121-164`): öncelikli yön `dir`, ikincil `dir ± 2`.
    let dir = usize::from(params.dir & 7);
    let mut dokunus = [Dokunus::BOS; 12];
    let mut n = 0usize;
    if pri_strength != 0 {
        let pri_tap = 4 - ((u32::from(params.pri_strength) >> (BPC - 8)) & 1) as i32;
        let kayma =
            clamped_shift(i32::from(params.damping) - ulog2(u32::from(params.pri_strength)) as i32);
        for k in 0..2usize {
            // dav1d `src/cdef_tmpl.c:138-139`: ikinci halkada 4 → 2, 3 → 3.
            let agirlik = if k == 0 { pri_tap } else { (pri_tap & 3) | 2 };
            let o = isize::from(CDEF_DIRECTIONS[dir + 2][k]);
            for konum in [o, -o] {
                dokunus[n] = Dokunus {
                    konum,
                    agirlik,
                    esik: pri_strength,
                    kayma,
                };
                n += 1;
            }
        }
    }
    if sec_strength != 0 {
        let kayma =
            clamped_shift(i32::from(params.damping) - ulog2(u32::from(params.sec_strength)) as i32);
        for k in 0..2usize {
            let agirlik = 2 - k as i32; // dav1d `src/cdef_tmpl.c:151`
            let o2 = isize::from(CDEF_DIRECTIONS[dir + 4][k]); // dir + 2
            let o3 = isize::from(CDEF_DIRECTIONS[dir][k]); // dir - 2
            for konum in [o2, -o2, o3, -o3] {
                dokunus[n] = Dokunus {
                    konum,
                    agirlik,
                    esik: sec_strength,
                    kayma,
                };
                n += 1;
            }
        }
    }
    let dokunus = &dokunus[..n];

    // `i16` şeritli gövde ([`satirlar16`]) her dokunuşta `16384 >> kayma ≥ esik` ise bit düzeyinde
    // aynıdır (gerçek akışlarda 8 ve 10 bpc'de her zaman); o zaman dolgu `DOLGU16` olur.
    let kisa = dokunus.iter().all(|d| (16384i32 >> d.kayma) >= d.esik);
    // Dolgu: tampon önce baştan sona dolgu değeri; okunabilen bölgeler satır satır kopyalanır.
    // Yukarıdaki denetimler her satır diliminin sınır içinde olduğunu gösterir. `DOLGU16`nın iki
    // baytı eşit olduğundan ilk doldurma derleyicide bayt doldurmaya (memset) iner; vektörsüz
    // derlemede 144 tek tek 16 bitlik yazma döngüsü kalkar.
    let mut tmp = [DOLGU16; TMP_BUF_LEN];
    if !kisa {
        tmp.fill(TMP_FILL);
    }
    let kenar = (x_start + 2) as usize * bpp;
    if has_top {
        for row in 0..2usize {
            satir_kopyala::<BPC>(
                &mut tmp,
                row as i32 - 2,
                x_start,
                x_end,
                &top[row * stride + kenar..],
            );
        }
    }
    if has_left {
        for y in 0..h {
            satir_kopyala::<BPC>(&mut tmp, y as i32, -2, 0, &left[y * 2 * bpp..]);
        }
    }
    for y in 0..h {
        satir_kopyala::<BPC>(&mut tmp, y as i32, 0, x_end, &dst[y * stride..]);
    }
    if has_bottom {
        for row in 0..2usize {
            let y = h as i32 + row as i32;
            satir_kopyala::<BPC>(&mut tmp, y, x_start, x_end, &bottom[row * stride + kenar..]);
        }
    }

    // Yalnız iki güç birlikte sıfırdan farklıyken sonuç komşuların [min, max] aralığına
    // kırpılır (dav1d `src/cdef_tmpl.c:165`); tek güçlü kiplerde kırpma yoktur.
    let kirp = pri_strength != 0 && sec_strength != 0;
    if kisa {
        // Dokunuş kümeleri yukarıdaki sırayla: öncelikli 4 (`±o0`, `±o1`), ardından ikincil 8.
        // Küme içinde eşik ve kayma ortaktır.
        let (oncelik, ikincil) = (pri_strength != 0, sec_strength != 0);
        let pk = Kume16::<4>::yeni(if oncelik { &dokunus[..4] } else { &[] });
        let sk = Kume16::<8>::yeni(if oncelik { &dokunus[4..] } else { dokunus });
        match (w == 8, oncelik, ikincil) {
            (_, false, false) => {}
            (true, true, true) => satirlar16::<BPC, 8, true, true>(dst, stride, &tmp, h, &pk, &sk),
            (true, true, false) => {
                satirlar16::<BPC, 8, true, false>(dst, stride, &tmp, h, &pk, &sk)
            }
            (true, false, true) => {
                satirlar16::<BPC, 8, false, true>(dst, stride, &tmp, h, &pk, &sk)
            }
            (false, true, true) => satirlar16::<BPC, 4, true, true>(dst, stride, &tmp, h, &pk, &sk),
            (false, true, false) => {
                satirlar16::<BPC, 4, true, false>(dst, stride, &tmp, h, &pk, &sk);
            }
            (false, false, true) => {
                satirlar16::<BPC, 4, false, true>(dst, stride, &tmp, h, &pk, &sk);
            }
        }
        return;
    }
    match (w, kirp) {
        (8, true) => satirlar::<BPC, 8, true>(dst, stride, &tmp, h, dokunus),
        (8, false) => satirlar::<BPC, 8, false>(dst, stride, &tmp, h, dokunus),
        (_, true) => satirlar::<BPC, 4, true>(dst, stride, &tmp, h, dokunus),
        (_, false) => satirlar::<BPC, 4, false>(dst, stride, &tmp, h, dokunus),
    }
}

/// Bir süzgeç dokunuşu: `tmp` içindeki göreli konum, ağırlık, eşik (güç) ve kayma.
#[derive(Clone, Copy)]
struct Dokunus {
    konum: isize,
    agirlik: i32,
    esik: i32,
    kayma: u32,
}

impl Dokunus {
    const BOS: Self = Self {
        konum: 0,
        agirlik: 0,
        esik: 0,
        kayma: 0,
    };
}

/// [`satirlar16`] için dolgu değeri (bkz. eşdeğerlik koşulu): `0xBFBF` = −16449. İki baytı eşit
/// (tampon doldurma bayt doldurmasına iner) ve `|dolgu| ≥ 16384`.
const DOLGU16: i16 = i16::from_ne_bytes([0xBF, 0xBF]);

/// [`satirlar16`] için sabit boylu dokunuş kümesi (öncelikli 4 ya da ikincil 8): konumlar,
/// ağırlıklar ve kümenin ortak eşiği ile kayması (`i16` biçiminde).
struct Kume16<const N: usize> {
    konum: [isize; N],
    agirlik: [i16; N],
    esik: i16,
    kayma: u32,
}

impl<const N: usize> Kume16<N> {
    /// `d` boşsa küme kullanılmaz (konumlar 0, ağırlıklar 0); değilse `N` öğelidir.
    fn yeni(d: &[Dokunus]) -> Self {
        let mut k = Self {
            konum: [0; N],
            agirlik: [0; N],
            esik: 0,
            kayma: 0,
        };
        for (j, d) in d.iter().take(N).enumerate() {
            k.konum[j] = d.konum;
            k.agirlik[j] = d.agirlik as i16;
            k.esik = d.esik as i16;
            k.kayma = d.kayma;
        }
        k
    }
}

/// `src` piksellerini `tmp`in `y` satırına, `[x0, x1)` sütunlarına yazar (16 bitte yerel
/// bayt sırası, `px_at` ile aynı yorum).
#[inline(always)]
fn satir_kopyala<const BPC: u32>(
    tmp: &mut [i16; TMP_BUF_LEN],
    y: i32,
    x0: i32,
    x1: i32,
    src: &[u8],
) {
    let n = (x1 - x0) as usize;
    let hedef = &mut tmp[tmp_index(x0, y)..][..n];
    if BPC == 8 {
        for (o, &s) in hedef.iter_mut().zip(&src[..n]) {
            *o = i16::from(s);
        }
    } else {
        for (o, s) in hedef.iter_mut().zip(src[..2 * n].as_chunks::<2>().0) {
            *o = u16::from_ne_bytes(*s) as i16;
        }
    }
}

/// `tmp`te `taban + konum` konumundan başlayan `W` öğelik pencere (tek dilim denetimi).
#[inline(always)]
fn pencere<const W: usize>(tmp: &[i16; TMP_BUF_LEN], taban: usize, konum: isize) -> &[i16; W] {
    let bas = taban.wrapping_add_signed(konum);
    match tmp[bas..bas + W].try_into() {
        Ok(p) => p,
        // Uzunluk her zaman `W`; dal derleyicide kaybolur.
        Err(_) => unreachable!(),
    }
}

/// Satır kipinde süzgeç çekirdeği: `h` satırın her birinde `W` şerit.
#[inline(always)]
fn satirlar<const BPC: u32, const W: usize, const KIRP: bool>(
    dst: &mut [u8],
    stride: usize,
    tmp: &[i16; TMP_BUF_LEN],
    h: usize,
    dokunus: &[Dokunus],
) {
    let bpp = if BPC == 8 { 1usize } else { 2 };
    for y in 0..h {
        let taban = TMP_BASE + y * TMP_STRIDE;
        let merkez: &[i16; W] = pencere(tmp, taban, 0);
        let mut toplam = [0i32; W];
        let mut alt = [0u16; W];
        let mut ust = [0i16; W];
        if KIRP {
            for x in 0..W {
                alt[x] = merkez[x] as u16;
                ust[x] = merkez[x];
            }
        }
        for d in dokunus {
            let p: &[i16; W] = pencere(tmp, taban, d.konum);
            for x in 0..W {
                let fark = i32::from(p[x]) - i32::from(merkez[x]);
                toplam[x] += d.agirlik * constrain(fark, d.esik, d.kayma);
                if KIRP {
                    alt[x] = alt[x].min(p[x] as u16);
                    ust[x] = ust[x].max(p[x]);
                }
            }
        }
        let satir = &mut dst[y * stride..][..W * bpp];
        let mut deger = [0i32; W];
        for x in 0..W {
            let v = i32::from(merkez[x]) + round_shift(toplam[x]);
            deger[x] = if KIRP {
                iclip(v, i32::from(alt[x]), i32::from(ust[x]))
            } else {
                v
            };
        }
        // Yazım `px_put` ile aynı: 8 bitte `v` mod 256 (kırpmasız kipte taşma tanımlıdır).
        if BPC == 8 {
            for (o, &v) in satir.iter_mut().zip(&deger) {
                *o = v as u8;
            }
        } else {
            for (o, &v) in satir.as_chunks_mut::<2>().0.iter_mut().zip(&deger) {
                *o = (v as u16).to_ne_bytes();
            }
        }
    }
}

/// [`satirlar`]ın `i16` biçimi, **piksel öncelikli** (dav1d `cdef_filter_block_c` sırası):
/// her pikselde bütün dokunuşlar biriktirilir; birikeç, alt ve üst sınır yazmaçta kalır.
/// Dokunuş kümeleri derleme zamanında sabittir (`PRI`: 4, `SEC`: 8), iç döngüler açılır ve
/// `x` döngüsü en içte kalır. Vektörsüz derlemede (S0) dokunuş öncelikli eski düzenin
/// `W × 3` birikeci yığına taşıyordu; vektörlü derlemede `x` döngüsü şerit boyunca
/// vektörleşir. `i16` çarpma ve min/maks (SSE2'de doğrudan komutlar); doygun işlem yok.
///
/// Bit düzeyinde eşdeğerlik (çağıran her dokunuşta `16384 >> kayma ≥ esik` denetler ve
/// dolguyu `DOLGU16 = −16449` yazar):
/// - Piksel `[0, 4095]`, dolgu −16449: her fark `[−20544, 4095]`, taşmaz. Gerçek piksel
///   farkı eski gövdeyle aynıdır.
/// - Dolgu farkı `|fark| ≥ 16449 ≥ 16384`; `|fark| >> kayma ≥ 16384 >> kayma ≥ esik` olduğundan
///   sınır 0'a, kısıtlanmış değer 0'a iner. Eski gövdede de (dolgu `i16::MIN`, `i32` fark) aynı.
/// - Kırpmada dolgu `u16` olarak 49087 (en küçükten), `i16` olarak −16449 (en büyükten)
///   dışarıda kalır; eski dolgu da öyleydi.
/// - Toplam `≤ 12 · 4 · esik` (`esik ≤ 15 << 4`) `i16`ya sığar; merkez + yuvarlanmış toplam da.
///   Sarmalı toplama sıradan bağımsızdır; dokunuş sırası sonucu değiştirmez.
/// - `kayma < 15` (koşuldan, `esik ≥ 1`): `i16` kaydırma tanımlı.
#[inline(always)]
fn satirlar16<const BPC: u32, const W: usize, const PRI: bool, const SEC: bool>(
    dst: &mut [u8],
    stride: usize,
    tmp: &[i16; TMP_BUF_LEN],
    h: usize,
    pk: &Kume16<4>,
    sk: &Kume16<8>,
) {
    let bpp = if BPC == 8 { 1usize } else { 2 };
    for y in 0..h {
        let taban = TMP_BASE + y * TMP_STRIDE;
        let merkez: &[i16; W] = pencere(tmp, taban, 0);
        let pp: [&[i16; W]; 4] = if PRI {
            core::array::from_fn(|j| pencere(tmp, taban, pk.konum[j]))
        } else {
            [merkez; 4]
        };
        let ss: [&[i16; W]; 8] = if SEC {
            core::array::from_fn(|j| pencere(tmp, taban, sk.konum[j]))
        } else {
            [merkez; 8]
        };
        let mut deger = [0i16; W];
        let mut alt = [0i16; W];
        let mut ust = [0i16; W];
        for x in 0..W {
            let c = merkez[x];
            // Dokunuşlar döngüsüz yazılır; toplam ağırlık gruplarıyla, kırpma sınırları ağaç
            // biçiminde indirgenir. Ardışık 12 öğelik min/maks zinciri vektörsüz x86 derlemesinde
            // cmov dönüştürücüsünce dallara çevriliyordu (gürültülü içerikte ~%35 yanlış tahmin).
            // Sarmalı `i16` toplamada gruplama sonucu değiştirmez.
            let mut t = 0i16;
            let mut vp = [c; 4];
            if PRI {
                vp = [pp[0][x], pp[1][x], pp[2][x], pp[3][x]];
                let k = |j: usize| kisit16::<W>(vp[j], c, pk.esik, pk.kayma);
                t = pk.agirlik[0]
                    .wrapping_mul(k(0).wrapping_add(k(1)))
                    .wrapping_add(pk.agirlik[2].wrapping_mul(k(2).wrapping_add(k(3))));
            }
            let mut vs = [c; 8];
            if SEC {
                vs = [
                    ss[0][x], ss[1][x], ss[2][x], ss[3][x], ss[4][x], ss[5][x], ss[6][x], ss[7][x],
                ];
                let k = |j: usize| kisit16::<W>(vs[j], c, sk.esik, sk.kayma);
                // İkincil ağırlıklar sabit: ilk halka 2, ikinci halka 1.
                let ilk = k(0)
                    .wrapping_add(k(1))
                    .wrapping_add(k(2).wrapping_add(k(3)));
                let ikinci = k(4)
                    .wrapping_add(k(5))
                    .wrapping_add(k(6).wrapping_add(k(7)));
                t = t.wrapping_add(ilk.wrapping_mul(2)).wrapping_add(ikinci);
            }
            deger[x] = c + ((t - i16::from(t < 0) + 8) >> 4);
            if PRI && SEC {
                let (a, u) = kirpma_siniri(c, &vp, &vs);
                (alt[x], ust[x]) = (a as i16, u);
            }
        }
        // Yalnız iki güç birlikte sıfırdan farklıyken komşuların [min, max] aralığına kırpılır.
        // Kırpma ayrı döngüdedir: değer sınırlardan çok daha derin bir bağımlılık zincirinin
        // sonundadır; aynı döngüde x86 cmov dönüştürücüsü iki seçimi de dala çeviriyor, dallar
        // gürültülü içerikte yanılıyordu (S0 test36876: süzgeçteki yanlış tahminlerin %95'i).
        // Burada üç işlenen de bellekten gelir, derinlikleri eşittir. Vektörlü derlemede diziler
        // yazmaçta kalır, iki döngü aynı koda iner.
        if PRI && SEC {
            for ((d, &a), &u) in deger.iter_mut().zip(&alt).zip(&ust) {
                *d = (*d).max(a).min(u);
            }
        }
        let satir = &mut dst[y * stride..][..W * bpp];
        if BPC == 8 {
            for (o, &v) in satir.iter_mut().zip(&deger) {
                *o = v as u8;
            }
        } else {
            for (o, &v) in satir.as_chunks_mut::<2>().0.iter_mut().zip(&deger) {
                *o = (v as u16).to_ne_bytes();
            }
        }
    }
}

/// Kırpma sınırları: merkez + 4 birincil + 8 ikincil öğenin en küçüğü (`u16` olarak: dolgu
/// büyük kalır) ve en büyüğü (`i16`: dolgu küçük kalır). 13 öğe tek dengeli ağaçla indirgenir; her
/// düğümün iki işleneni aynı (en çok bir düzey farklı) derinliktedir. Sığ merkezin derin bir
/// alt ağaçla birleştiği seri biçim vektörsüz x86 derlemesinde cmov dönüştürücüsünce dala
/// çevriliyordu (S0 t17'de iki sitede ~%95 yanlış tahmin).
#[inline(always)]
fn kirpma_siniri(c: i16, vp: &[i16; 4], vs: &[i16; 8]) -> (u16, i16) {
    let u = |a: i16| a as u16;
    let a = [
        u(c).min(u(vp[0])),
        u(vp[1]).min(u(vp[2])),
        u(vp[3]).min(u(vs[0])),
        u(vs[1]).min(u(vs[2])),
        u(vs[3]).min(u(vs[4])),
        u(vs[5]).min(u(vs[6])),
    ];
    let alt = (a[0].min(a[1]))
        .min(a[2].min(a[3]))
        .min(a[4].min(a[5].min(u(vs[7]))));
    let b = [
        c.max(vp[0]),
        vp[1].max(vp[2]),
        vp[3].max(vs[0]),
        vs[1].max(vs[2]),
        vs[3].max(vs[4]),
        vs[5].max(vs[6]),
    ];
    let ust = (b[0].max(b[1]))
        .max(b[2].max(b[3]))
        .max(b[4].max(b[5].max(vs[7])));
    (alt, ust)
}

/// Bir dokunuşun kısıtlanmış farkı (`i16`, dav1d `constrain`).
///
/// `min(ad, max(0, s0)) = s0 > 0 ? min(ad, s0) : 0` (`ad ≥ 0`), sonra farkın işareti geri konur.
/// Vektörsüz x86 derlemesinde cmov dönüştürücüsü (LLVM X86CmovConversion, değer derinliklerini
/// 3:1 ağırlıkla ortalar) sabit 0 işlenenli seçimi dala çeviriyor, gürültülü içerikte yanlış
/// tahmin ediliyordu (S0 t17 +79 ms … +1,3 s). İki yazım da bunu önler, sonuçları aynıdır:
///
/// - `W = 8`: iki seçim [`select_unpredictable`] ile yazılır; dönüştürücü işaretli seçime
///   dokunmaz. Dokunuş başına en az komut budur; vektörlü derlemede maske ve koşullu eksiye iner.
/// - `W = 4`: 4 şeritli vektörde koşullu eksi kalıbı tanınmıyor (üç mantık işlemine iniyor); işaret
///   maskeyle uygulanır, 0 yerine `ad >> 15` konur (`ad ≤ 20544 < 2^15`; derleyici bunu
///   kanıtlayamaz). İki işlenenin derinliği böylece yakın kalır.
#[inline(always)]
fn kisit16<const W: usize>(p: i16, c: i16, esik: i16, kayma: u32) -> i16 {
    let fark = p.wrapping_sub(c);
    let ad = fark.wrapping_abs();
    let s0 = esik - ad.wrapping_shr(kayma);
    if W == 8 {
        let kisit = select_unpredictable(s0 > 0, ad.min(s0), 0);
        select_unpredictable(fark < 0, -kisit, kisit)
    } else {
        let kisit = ad.min(s0).max(ad >> 15);
        let isaret = fark >> 15;
        (kisit ^ isaret) - isaret
    }
}

/// Eski (piksel başına, her dokunuşta dilim denetimli) gövde — dav1d `src/cdef_tmpl.c:104-216`
/// satır satır portu. Yalnız testte, yeni satır gövdesinin bit düzeyinde başvurusu olarak kalır.
#[cfg(test)]
fn filter_bpc_eski<const BPC: u32>(
    dst: &mut [u8],
    stride: usize,
    left: &[u8],
    top: &[u8],
    bottom: &[u8],
    params: CdefFilterParams,
) {
    let bpp = if BPC == 8 { 1usize } else { 2 };
    let w = params.size.w();
    let h = params.size.h();
    if u32::from(params.pri_strength) > (15 << (BPC - 8))
        || u32::from(params.sec_strength) > (4 << (BPC - 8))
    {
        return;
    }

    let has_left = params.edges.contains(CdefEdgeFlags::HAVE_LEFT);
    let has_right = params.edges.contains(CdefEdgeFlags::HAVE_RIGHT);
    let has_top = params.edges.contains(CdefEdgeFlags::HAVE_TOP);
    let has_bottom = params.edges.contains(CdefEdgeFlags::HAVE_BOTTOM);

    // dav1d `src/cdef_tmpl.c:63-79` — sınırlar.
    let x_start: i32 = if has_left { -2 } else { 0 };
    let x_end: i32 = if has_right { w as i32 + 2 } else { w as i32 };
    let dst_row_bytes = (x_end as usize) * bpp;
    let tb_row_bytes = ((x_end + 2) as usize) * bpp;
    let dst_ok = (h - 1)
        .checked_mul(stride)
        .and_then(|v| v.checked_add(dst_row_bytes))
        .is_some_and(|need| dst.len() >= need);
    let left_ok = !has_left || left.len() >= h * 2 * bpp;
    let top_ok = !has_top
        || stride
            .checked_add(tb_row_bytes)
            .is_some_and(|need| top.len() >= need);
    let bottom_ok = !has_bottom
        || stride
            .checked_add(tb_row_bytes)
            .is_some_and(|need| bottom.len() >= need);
    if !dst_ok || !left_ok || !top_ok || !bottom_ok {
        return;
    }

    // Padding (dav1d `src/cdef_tmpl.c:44-102`).
    //
    // C'deki dört `fill()` çağrısı yerine **tamponun tamamı** `TMP_FILL` ile
    // başlatılır: kopyalama döngüleri okuma penceresi dışında kalan her konumu
    // zaten doldurur, dolgu bölgeleri ise tanım gereği kopyalanmaz. Bu yüzden
    // "tümü dolgu" ile C'nin "seçili bölgeyi dolgu" davranışı **aynıdır**.
    let mut tmp = [TMP_FILL; TMP_BUF_LEN];
    let top_rows = if has_top { 2usize } else { 0 };
    let bottom_rows = if has_bottom { 2usize } else { 0 };

    for row in 0..top_rows {
        // dav1d `src/cdef_tmpl.c:81-85`
        let y = -2 + row as i32;
        for x in x_start..x_end {
            let v = px_at::<BPC>(top, row * stride + (x + 2) as usize * bpp);
            tmp[tmp_index(x, y)] = v as i16;
        }
    }
    if has_left {
        // dav1d `src/cdef_tmpl.c:86-88` — `left[y][2 + x]`
        for y in 0..h {
            for x in -2i32..0 {
                let v = px_at::<BPC>(left, y * 2 * bpp + (x + 2) as usize * bpp);
                tmp[tmp_index(x, y as i32)] = v as i16;
            }
        }
    }
    for y in 0..h {
        // dav1d `src/cdef_tmpl.c:89-94` — `tmp[x] = src[x]`, x ∈ [0, x_end)
        for x in 0..x_end {
            let v = px_at::<BPC>(dst, y * stride + x as usize * bpp);
            tmp[tmp_index(x, y as i32)] = v as i16;
        }
    }
    for row in 0..bottom_rows {
        // dav1d `src/cdef_tmpl.c:95-100`
        let y = h as i32 + row as i32;
        for x in x_start..x_end {
            let v = px_at::<BPC>(bottom, row * stride + (x + 2) as usize * bpp);
            tmp[tmp_index(x, y)] = v as i16;
        }
    }

    let dir = usize::from(params.dir & 7);
    let pri_strength = i32::from(params.pri_strength);
    let sec_strength = i32::from(params.sec_strength);

    // dav1d `src/cdef_tmpl.c:190-191`: `pri == 0 && sec == 0` sözleşme dışıdır
    // (C'de `assert` + `NDEBUG`'da UB). Matematiksel sonuç "değişiklik yok"
    // olduğu için burada tanımlı biçimde erken dönülür.
    if pri_strength == 0 && sec_strength == 0 {
        return;
    }

    /// `tmp` üzerinden tap okuması: `tmp[x + off]`, taban `(x, y)` satırında.
    #[inline(always)]
    fn tap(tmp: &[i16; TMP_BUF_LEN], x: i32, y: i32, off: i32) -> i32 {
        let index = tmp_index(x, y) as i32 + off;
        i32::from(tmp[index as usize])
    }

    if pri_strength != 0 {
        // dav1d `src/cdef_tmpl.c:121-123`
        let bd_min_8 = BPC - 8;
        let pri_tap = 4 - (((params.pri_strength as u32) >> bd_min_8) & 1) as i32;
        let pri_shift =
            clamped_shift(params.damping as i32 - ulog2(params.pri_strength as u32) as i32);

        if sec_strength != 0 {
            // dav1d `src/cdef_tmpl.c:124-169` — öncelikli + ikincil (kırpmalı dal)
            let sec_shift =
                clamped_shift(params.damping as i32 - ulog2(params.sec_strength as u32) as i32);
            for y in 0..h {
                for x in 0..w {
                    let px = i32::from(px_at::<BPC>(dst, y * stride + x * bpp));
                    let mut sum = 0i32;
                    let (mut min, mut max) = (px, px);
                    let mut pri_tap_k = pri_tap;
                    for k in 0..2usize {
                        let off1 = i32::from(CDEF_DIRECTIONS[dir + 2][k]); // dir
                        let p0 = tap(&tmp, x as i32, y as i32, off1);
                        let p1 = tap(&tmp, x as i32, y as i32, -off1);
                        sum = sum.wrapping_add(pri_tap_k.wrapping_mul(constrain(
                            p0 - px,
                            pri_strength,
                            pri_shift,
                        )));
                        sum = sum.wrapping_add(pri_tap_k.wrapping_mul(constrain(
                            p1 - px,
                            pri_strength,
                            pri_shift,
                        )));
                        // dav1d `src/cdef_tmpl.c:138-139`: pri_tap_k == 4 ise 2, değilse 3
                        pri_tap_k = (pri_tap_k & 3) | 2;
                        min = umin(p0, min);
                        max = imax(p0, max);
                        min = umin(p1, min);
                        max = imax(p1, max);

                        let off2 = i32::from(CDEF_DIRECTIONS[dir + 4][k]); // dir + 2
                        let off3 = i32::from(CDEF_DIRECTIONS[dir][k]); // dir - 2
                        let s0 = tap(&tmp, x as i32, y as i32, off2);
                        let s1 = tap(&tmp, x as i32, y as i32, -off2);
                        let s2 = tap(&tmp, x as i32, y as i32, off3);
                        let s3 = tap(&tmp, x as i32, y as i32, -off3);
                        let sec_tap = 2 - k as i32; // dav1d `src/cdef_tmpl.c:151`
                        sum = sum.wrapping_add(sec_tap.wrapping_mul(constrain(
                            s0 - px,
                            sec_strength,
                            sec_shift,
                        )));
                        sum = sum.wrapping_add(sec_tap.wrapping_mul(constrain(
                            s1 - px,
                            sec_strength,
                            sec_shift,
                        )));
                        sum = sum.wrapping_add(sec_tap.wrapping_mul(constrain(
                            s2 - px,
                            sec_strength,
                            sec_shift,
                        )));
                        sum = sum.wrapping_add(sec_tap.wrapping_mul(constrain(
                            s3 - px,
                            sec_strength,
                            sec_shift,
                        )));
                        min = umin(s0, min);
                        max = imax(s0, max);
                        min = umin(s1, min);
                        max = imax(s1, max);
                        min = umin(s2, min);
                        max = imax(s2, max);
                        min = umin(s3, min);
                        max = imax(s3, max);
                    }
                    // dav1d `src/cdef_tmpl.c:165`
                    let v = px.wrapping_add(round_shift(sum));
                    let v = iclip(v, min, max);
                    px_put::<BPC>(dst, y * stride + x * bpp, v as u16);
                }
            }
        } else {
            // dav1d `src/cdef_tmpl.c:170-189` — yalnız öncelikli (**kırpma yok**)
            for y in 0..h {
                for x in 0..w {
                    let px = i32::from(px_at::<BPC>(dst, y * stride + x * bpp));
                    let mut sum = 0i32;
                    let mut pri_tap_k = pri_tap;
                    for k in 0..2usize {
                        let off = i32::from(CDEF_DIRECTIONS[dir + 2][k]);
                        let p0 = tap(&tmp, x as i32, y as i32, off);
                        let p1 = tap(&tmp, x as i32, y as i32, -off);
                        sum = sum.wrapping_add(pri_tap_k.wrapping_mul(constrain(
                            p0 - px,
                            pri_strength,
                            pri_shift,
                        )));
                        sum = sum.wrapping_add(pri_tap_k.wrapping_mul(constrain(
                            p1 - px,
                            pri_strength,
                            pri_shift,
                        )));
                        pri_tap_k = (pri_tap_k & 3) | 2;
                    }
                    // Kırpma yok: `pixel` tipine dönüşüm (8-bit'te mod 256).
                    let v = px.wrapping_add(round_shift(sum));
                    px_put::<BPC>(dst, y * stride + x * bpp, v as u16);
                }
            }
        }
    } else {
        // dav1d `src/cdef_tmpl.c:190-215` — yalnız ikincil (**kırpma yok**)
        let sec_shift =
            clamped_shift(params.damping as i32 - ulog2(params.sec_strength as u32) as i32);
        for y in 0..h {
            for x in 0..w {
                let px = i32::from(px_at::<BPC>(dst, y * stride + x * bpp));
                let mut sum = 0i32;
                for k in 0..2usize {
                    let off1 = i32::from(CDEF_DIRECTIONS[dir + 4][k]); // dir + 2
                    let off2 = i32::from(CDEF_DIRECTIONS[dir][k]); // dir - 2
                    let s0 = tap(&tmp, x as i32, y as i32, off1);
                    let s1 = tap(&tmp, x as i32, y as i32, -off1);
                    let s2 = tap(&tmp, x as i32, y as i32, off2);
                    let s3 = tap(&tmp, x as i32, y as i32, -off2);
                    let sec_tap = 2 - k as i32;
                    sum = sum.wrapping_add(sec_tap.wrapping_mul(constrain(
                        s0 - px,
                        sec_strength,
                        sec_shift,
                    )));
                    sum = sum.wrapping_add(sec_tap.wrapping_mul(constrain(
                        s1 - px,
                        sec_strength,
                        sec_shift,
                    )));
                    sum = sum.wrapping_add(sec_tap.wrapping_mul(constrain(
                        s2 - px,
                        sec_strength,
                        sec_shift,
                    )));
                    sum = sum.wrapping_add(sec_tap.wrapping_mul(constrain(
                        s3 - px,
                        sec_strength,
                        sec_shift,
                    )));
                }
                let v = px.wrapping_add(round_shift(sum));
                px_put::<BPC>(dst, y * stride + x * bpp, v as u16);
            }
        }
    }
}

/// `(sum - (sum < 0) + 8) >> 4` — dav1d `src/cdef_tmpl.c:165,184,210`.
///
/// `sum < 0` iken bir çıkarılır, sonra 8 eklenip **aritmetik** 4 bit kaydırılır
/// (C'de `>>` negatifte implementation-defined; gcc/clang aritmetik uygular,
/// Rust `>>` de aritmetiktir).
#[inline(always)]
fn round_shift(sum: i32) -> i32 {
    (sum - i32::from(sum < 0) + 8) >> 4
}

/// Satır kipindeki gövde, eski piksel kipi gövdeyle bit düzeyinde aynı mı? Rastgele
/// girdiler: üç blok boyu, 16 kenar birleşimi, sıfır/sınır/aralık dışı güçler, bütün
/// `dir` baytları, geniş sönümleme aralığı, düz ve gürültülü pikseller, kısa tamponlar.
#[cfg(test)]
mod satir_testi {
    use super::{filter_bpc, filter_bpc_eski};
    use crate::dsp::cdef::{CdefBitDepth, CdefBlockSize, CdefEdgeFlags, CdefFilterParams};

    struct Xs(u64);

    impl Xs {
        fn s(&mut self) -> u32 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 >> 32) as u32
        }
    }

    fn doldur(r: &mut Xs, buf: &mut [u8], bpp: usize, azami: u32, zemin: u32) {
        for px in buf.chunks_exact_mut(bpp) {
            let v = if r.s().is_multiple_of(4) {
                r.s() % (azami + 1)
            } else {
                (zemin + r.s() % 9).saturating_sub(4).min(azami)
            };
            if bpp == 1 {
                px[0] = v as u8;
            } else {
                px.copy_from_slice(&(v as u16).to_ne_bytes());
            }
        }
    }

    fn tara<const BPC: u32>(bit_depth: CdefBitDepth, tur: usize, tohum: u64) {
        let mut r = Xs(tohum);
        let bpp = bit_depth.bytes();
        let m = BPC - 8;
        let azami = (1u32 << BPC) - 1;
        let stride = (16 + (r.s() % 4) as usize) * bpp;
        for i in 0..tur {
            let params = CdefFilterParams {
                bit_depth,
                size: CdefBlockSize::ALL[(r.s() % 3) as usize],
                pri_strength: (r.s() % ((15 << m) + 3)) as u8,
                sec_strength: if r.s().is_multiple_of(5) {
                    0
                } else {
                    (r.s() % ((4 << m) + 2)) as u8
                },
                dir: r.s() as u8,
                damping: (r.s() % (8 + m)) as u8,
                edges: CdefEdgeFlags::from_bits((r.s() & 15) as u8).unwrap_or(CdefEdgeFlags::NONE),
            };
            let zemin = r.s() % (azami + 1);
            let mut dst = alloc::vec![0u8; 8 * stride];
            let mut left = alloc::vec![0u8; 16 * bpp];
            let mut top = alloc::vec![0u8; 2 * stride];
            let mut bottom = alloc::vec![0u8; 2 * stride];
            doldur(&mut r, &mut dst, bpp, azami, zemin);
            doldur(&mut r, &mut left, bpp, azami, zemin);
            doldur(&mut r, &mut top, bpp, azami, zemin);
            doldur(&mut r, &mut bottom, bpp, azami, zemin);
            // Ara sıra kısa tampon: iki gövde de dokunmadan dönmeli.
            if r.s().is_multiple_of(64) {
                let kes = (r.s() as usize) % dst.len();
                dst.truncate(kes);
            }
            let mut eski = dst.clone();
            filter_bpc::<BPC>(&mut dst, stride, &left, &top, &bottom, params);
            filter_bpc_eski::<BPC>(&mut eski, stride, &left, &top, &bottom, params);
            assert_eq!(dst, eski, "{BPC} bit, tur {i}: {params:?}");
        }
    }

    #[test]
    fn satir_govdesi_eski_govdeyle_ayni() {
        tara::<8>(CdefBitDepth::B8, 40_000, 0x9e37_79b9_7f4a_7c15);
        tara::<10>(CdefBitDepth::B10, 40_000, 0xd1b5_4a32_d192_ed03);
        tara::<12>(CdefBitDepth::B12, 40_000, 0x8cb9_2ba7_2f3d_8dd7);
    }
}
