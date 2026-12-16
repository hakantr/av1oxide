//! Deblocking (loop filter) çekirdek sözleşmesi — dav1d
//! `Dav1dLoopFilterDSPContext` (`src/loopfilter.h:47-58`).
//!
//! Yuva: `loop_filter_sb[2][2]` — `[0]` luma, `[1]` kroma; `[..][0]` dikey
//! kenarlar (yatay süzme, `h`), `[..][1]` yatay kenarlar (dikey süzme, `v`).
//! Gövdeler [`crate::dsp::scalar::lf`] içindedir; her bit derinliğinin kendi
//! tablosu vardır (F3c).
//!
//! ## İmza (F3c)
//!
//! Kayıtlı `loop_filter_sb` çekirdekleri **bayt** maskesi alır (filtre indeksi + 1,
//! 0 = kenar yok); çözücü ise dav1d düzeninde bit maskeleri ([`Av1Filter`]) üretir ve
//! [`LoopFilterDsp::run`] ile çağırır: AVX512ICL'de bitleri doğrudan okuyan yerel
//! girişler ([`LoopFilterBitsFn`]), diğer ISA'larda satırların bayt maskesine açılması
//! ve kayıtlı çekirdeğin çağrılması. Giriş bir düzlemin bir yöndeki
//! kenarlarını `y0..y0+count` 4×4 satırı ve `w4` 4×4 sütunu için işler:
//!
//! - `dst`/`stride`: düzlem dilimi ve bayt satır adımı;
//! - `mask`/`mask_stride`: düzlemin 4×4 ızgarasında kenar maskesi;
//! - `level`/`lvl_stride`/`lvl_idx`: seviye ızgarası (`[y_dikey, y_yatay, u, v]`)
//!   ve kullanılacak bileşen;
//! - `lut`: `Av1FilterLUT` (`e`/`i` sınırları; `h = seviye >> 4`).
//!
//! Sözleşme dışı girdide (kısa dilim) güvenli indeksleme panikler.

#![forbid(unsafe_code)]

use crate::dsp::scalar::lf as scalar;

/// `Av1FilterLUT` (`src/lf_mask.h:36-40`).
#[derive(Clone, Copy, Debug)]
pub struct LimLut {
    /// `i[level]`.
    pub i: [i32; 64],
    /// `e[level]`.
    pub e: [i32; 64],
    /// `sharp[0] = (sharp + 3) >> 2`, `sharp[1] = if sharp != 0 { 9 - sharp } else { 0xff }`.
    pub sharp: [u8; 2],
}

impl Default for LimLut {
    fn default() -> Self {
        Self {
            i: [0; 64],
            e: [0; 64],
            sharp: [0, 0xff],
        }
    }
}

/// `dav1d_calc_eih` (`src/lf_mask.c:382-399`).
#[must_use]
pub fn calc_eih(sharp: u8) -> LimLut {
    let s = i32::from(sharp);
    let mut lut = LimLut {
        i: [0; 64],
        e: [0; 64],
        sharp: [
            ((sharp + 3) >> 2),
            if sharp != 0 { 9 - sharp } else { 0xff },
        ],
    };
    let mut level = 0usize;
    while level < 64 {
        let mut limit = level as i32;
        if s > 0 {
            limit >>= (s + 3) >> 2;
            if limit > 9 - s {
                limit = 9 - s;
            }
        }
        if limit < 1 {
            limit = 1;
        }
        lut.i[level] = limit;
        lut.e[level] = 2 * (level as i32 + 2) + limit;
        level += 1;
    }
    lut
}

/// dav1d `Av1Filter` (`src/lf_mask.h`): 128×128 piksellik bölge başına kenar bit
/// maskeleri. `y[yön][sınıf][konum]`: yön 0 = sütun (dikey) kenarlar, konum = 4×4
/// sütun `x`, bit `i` = bölge içi 4×4 satır `i`; yön 1 = satır kenarlar, konum =
/// satır `y`, bit `i` = sütun `i`. Sınıf = süzgeç indeksi (0: 4, 1: 8/6, 2: 16).
/// Kroma (`uv`) iki sınıflıdır; konum/bit kroma 4×4 birimidir. Sınıf öncelikli düzen,
/// ardışık konumların (16 sütun) bir sınıftaki bitlerini bitişik tutar.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Av1Filter {
    /// Luma: `[yön][sınıf][konum]` bit kümeleri.
    pub y: [[[u32; 32]; 3]; 2],
    /// Kroma: `[yön][sınıf][konum]` bit kümeleri.
    pub uv: [[[u32; 32]; 2]; 2],
}

impl Av1Filter {
    /// Hiç kenar yok.
    pub const SIFIR: Self = Self {
        y: [[[0; 32]; 3]; 2],
        uv: [[[0; 32]; 2]; 2],
    };
}

/// Bit maskesi görünümü: kare (ya da karo) bölgeleri üzerinde `Av1Filter` dizisi.
///
/// `gy`/`gx` kerneldeki 4×4 (kroma için kroma 4×4) konumlarıdır; `y_ofs` kernel
/// yerel satırını bölge ızgarasına taşır (paralel şeritlerde yeniden tabanlama).
#[derive(Clone, Copy, Debug)]
pub struct LfMask<'a> {
    /// Bölgeler (satır öncelikli, `w` bölge sütunu).
    pub sb: &'a [Av1Filter],
    /// Bölge sütunu sayısı.
    pub w: usize,
    /// Kroma maskesi (`Av1Filter::uv`) mi?
    pub uv: bool,
    /// Bölge içi sütun konumu için log2 genişlik (luma 5; kroma 5 - `ss_hor`).
    pub shx: u32,
    /// Bölge içi satır konumu için log2 yükseklik (luma 5; kroma 5 - `ss_ver`).
    pub shy: u32,
    /// Kernel yerel satırına eklenen tabanlama (4×4 satır).
    pub y_ofs: usize,
}

impl<'a> LfMask<'a> {
    /// Luma görünümü.
    #[must_use]
    pub const fn luma(sb: &'a [Av1Filter], w: usize) -> Self {
        Self {
            sb,
            w,
            uv: false,
            shx: 5,
            shy: 5,
            y_ofs: 0,
        }
    }

    /// Kroma görünümü (`ss_hor`/`ss_ver` ∈ {0, 1}).
    #[must_use]
    pub const fn kroma(sb: &'a [Av1Filter], w: usize, ss_hor: u32, ss_ver: u32) -> Self {
        Self {
            sb,
            w,
            uv: true,
            shx: 5 - ss_hor,
            shy: 5 - ss_ver,
            y_ofs: 0,
        }
    }

    /// Satır tabanlı görünüm (`y` 4×4 satırı yeni sıfır olur).
    #[must_use]
    pub const fn tabanli(self, y: usize) -> Self {
        Self {
            y_ofs: self.y_ofs + y,
            ..self
        }
    }

    /// Kernel yerel `gy` satırı için `y_end` (hariç) satırına kadar bölgeler var mı?
    #[must_use]
    pub fn kapsar(&self, w4: usize, y_end: usize) -> bool {
        if w4 == 0 || y_end == 0 {
            return true;
        }
        let ry = (y_end - 1 + self.y_ofs) >> self.shy;
        let rx = (w4 - 1) >> self.shx;
        rx < self.w && ry * self.w + rx < self.sb.len()
    }

    /// Bölge `(gy, gx)` ve bölge içi konumları: (bölge, sütun konumu, satır konumu).
    #[inline(always)]
    fn bolge(&self, gy: usize, gx: usize) -> Option<(&'a Av1Filter, usize, usize)> {
        let gy = gy + self.y_ofs;
        let (mx, my) = ((1usize << self.shx) - 1, (1usize << self.shy) - 1);
        self.sb
            .get((gy >> self.shy) * self.w + (gx >> self.shx))
            .map(|r| (r, gx & mx, gy & my))
    }

    /// Kenar kodu (0 = yok, `k + 1` = sınıf `k`): `dir` 0 sütun, 1 satır kenarı.
    /// Kapsam dışı konum 0 döner (güvenli).
    #[inline]
    #[must_use]
    pub fn code(&self, dir: usize, gy: usize, gx: usize) -> u8 {
        let Some((r, px, py)) = self.bolge(gy, gx) else {
            return 0;
        };
        let (pos, bit) = if dir == 0 { (px, py) } else { (py, px) };
        let nc = if self.uv { 2 } else { 3 };
        for k in 0..nc {
            let w = if self.uv {
                r.uv[dir][k][pos]
            } else {
                r.y[dir][k][pos]
            };
            if (w >> bit) & 1 != 0 {
                return k as u8 + 1;
            }
        }
        0
    }

    /// Sütun (dikey) kenarları: `gx` sütununda `gy0..gy0 + n` satırlarının sınıf bit
    /// kümeleri (`bit i` = satır `gy0 + i`, `n <= 32`).
    #[inline]
    #[must_use]
    pub fn sutun_bitleri(&self, gx: usize, gy0: usize, n: usize) -> [u32; 3] {
        let Some((r, px, py)) = self.bolge(gy0, gx) else {
            return [0; 3];
        };
        if py + n > (1usize << self.shy) {
            // Bölge sınırını aşan parça (yalnız sözleşme dışı çağrılar): bit bit.
            let mut o = [0u32; 3];
            for i in 0..n {
                let c = self.code(0, gy0 + i, gx);
                if c != 0 {
                    o[usize::from(c - 1)] |= 1 << i;
                }
            }
            return o;
        }
        let valid = if n >= 32 { u32::MAX } else { (1u32 << n) - 1 };
        if self.uv {
            [
                (r.uv[0][0][px] >> py) & valid,
                (r.uv[0][1][px] >> py) & valid,
                0,
            ]
        } else {
            [
                (r.y[0][0][px] >> py) & valid,
                (r.y[0][1][px] >> py) & valid,
                (r.y[0][2][px] >> py) & valid,
            ]
        }
    }

    /// `gx0` sütunundan başlayan 16 sütunun (tek bölge içinde: `gx0 & mx <= 16`)
    /// `gy0..gy0 + n` satırlarındaki sütun kenarı bitlerini sınıf başına `out[k][c]`ye
    /// yazar ve sütunu kenar taşıyanların maskesini (bit `c`) döndürür. Bölge sınırını
    /// aşan çağrılar sözleşme dışıdır (yanlış kodlar; bellek güvenliği bozulmaz).
    #[inline]
    pub fn sutun_karo(&self, gx0: usize, gy0: usize, n: usize, out: &mut [[u32; 16]; 3]) -> u32 {
        let Some((r, px, py)) = self.bolge(gy0, gx0) else {
            *out = [[0; 16]; 3];
            return 0;
        };
        if py + n > (1usize << self.shy) || px > 16 {
            // Bölge satır sınırını aşan parça (ör. kroma şeridinde 8. satırdan 16 satır): sütun sütun.
            let mut nz = 0u32;
            for c in 0..16 {
                let w = self.sutun_bitleri(gx0 + c, gy0, n);
                out[0][c] = w[0];
                out[1][c] = w[1];
                out[2][c] = w[2];
                nz |= u32::from((w[0] | w[1] | w[2]) != 0) << c;
            }
            return nz;
        }
        let valid = if n >= 32 { u32::MAX } else { (1u32 << n) - 1 };
        let mut nz = 0u32;
        if self.uv {
            let (a0, a1) = (&r.uv[0][0][px..px + 16], &r.uv[0][1][px..px + 16]);
            for c in 0..16 {
                let (w0, w1) = ((a0[c] >> py) & valid, (a1[c] >> py) & valid);
                out[0][c] = w0;
                out[1][c] = w1;
                out[2][c] = 0;
                nz |= u32::from((w0 | w1) != 0) << c;
            }
        } else {
            let (a0, a1, a2) = (
                &r.y[0][0][px..px + 16],
                &r.y[0][1][px..px + 16],
                &r.y[0][2][px..px + 16],
            );
            for c in 0..16 {
                let (w0, w1, w2) = (
                    (a0[c] >> py) & valid,
                    (a1[c] >> py) & valid,
                    (a2[c] >> py) & valid,
                );
                out[0][c] = w0;
                out[1][c] = w1;
                out[2][c] = w2;
                nz |= u32::from((w0 | w1 | w2) != 0) << c;
            }
        }
        nz
    }

    /// Satır (yatay) kenarları: `gy` satırının bölge sütunu `rx`teki sınıf başına tüm
    /// sütun bitleri (bölgenin genişliği kadar bit).
    #[inline(always)]
    #[must_use]
    pub fn satir_bolge(&self, gy: usize, rx: usize) -> [u32; 3] {
        let gy = gy + self.y_ofs;
        let my = (1usize << self.shy) - 1;
        let Some(r) = self.sb.get((gy >> self.shy) * self.w + rx) else {
            return [0; 3];
        };
        let py = gy & my;
        if self.uv {
            [r.uv[1][0][py], r.uv[1][1][py], 0]
        } else {
            [r.y[1][0][py], r.y[1][1][py], r.y[1][2][py]]
        }
    }

    /// Satır (yatay) kenarları: `gy` satırında `gx0..gx0 + n` sütunlarının sınıf bit
    /// kümeleri (`bit i` = sütun `gx0 + i`, `n <= 32`).
    #[inline]
    #[must_use]
    pub fn satir_bitleri(&self, gy: usize, gx0: usize, n: usize) -> [u32; 3] {
        let Some((r, px, py)) = self.bolge(gy, gx0) else {
            return [0; 3];
        };
        if px + n > (1usize << self.shx) {
            let mut o = [0u32; 3];
            for i in 0..n {
                let c = self.code(1, gy, gx0 + i);
                if c != 0 {
                    o[usize::from(c - 1)] |= 1 << i;
                }
            }
            return o;
        }
        let valid = if n >= 32 { u32::MAX } else { (1u32 << n) - 1 };
        if self.uv {
            [
                (r.uv[1][0][py] >> px) & valid,
                (r.uv[1][1][py] >> px) & valid,
                0,
            ]
        } else {
            [
                (r.y[1][0][py] >> px) & valid,
                (r.y[1][1][py] >> px) & valid,
                (r.y[1][2][py] >> px) & valid,
            ]
        }
    }

    /// Bit maskesini bayt maskesine açar: `rows` satırlık (`satır r` = kernel yerel
    /// `y_ofs`'tan `r`) `w4` sütunlu, `stride` adımlı çıktı. Çıktı önceden sıfırlanmış
    /// olmalıdır; yalnız kurulu bitler yazılır.
    pub fn bayta_ac(
        &self,
        dir: usize,
        row0: usize,
        rows: usize,
        w4: usize,
        out: &mut [u8],
        stride: usize,
    ) {
        if dir == 1 {
            for r in row0..row0 + rows {
                for gx0 in (0..w4).step_by(1 << self.shx) {
                    let nw = (w4 - gx0).min(1 << self.shx);
                    let w = self.satir_bitleri(r, gx0, nw);
                    for (k, mut b) in w.into_iter().enumerate() {
                        while b != 0 {
                            let x = b.trailing_zeros() as usize;
                            b &= b - 1;
                            out[r * stride + gx0 + x] = k as u8 + 1;
                        }
                    }
                }
            }
        } else {
            for gx in 0..w4 {
                let mut rs = row0;
                while rs < row0 + rows {
                    let Some((_, _, py)) = self.bolge(rs, gx) else {
                        rs += 1;
                        continue;
                    };
                    let n = (row0 + rows - rs).min((1usize << self.shy) - py);
                    let w = self.sutun_bitleri(gx, rs, n);
                    for (k, mut b) in w.into_iter().enumerate() {
                        while b != 0 {
                            let y = b.trailing_zeros() as usize;
                            b &= b - 1;
                            out[(rs + y) * stride + gx] = k as u8 + 1;
                        }
                    }
                    rs += n;
                }
            }
        }
    }
}

/// Bir sütun ya da satır parçasının hücre kodları: sınıf başına bit kümesi
/// (`bit i` = parçadaki `i`. hücre). Sınıf kümeleri ayrıktır; kod 1/2/3 = sınıf 0/1/2.
#[derive(Clone, Copy, Debug)]
pub struct Kodlar(pub [u32; 3]);

impl Kodlar {
    /// Kenarı olan hücrelerin bit kümesi.
    #[inline(always)]
    #[must_use]
    pub const fn hepsi(self) -> u32 {
        self.0[0] | self.0[1] | self.0[2]
    }

    /// `i` (< 32). hücrenin kenar kodu (0 = kenar yok, `k + 1` = sınıf `k`).
    #[inline(always)]
    #[must_use]
    pub const fn kod(self, i: usize) -> u8 {
        let b0 = (self.0[0] >> i) & 1;
        let b1 = (self.0[1] >> i) & 1;
        let b2 = (self.0[2] >> i) & 1;
        (b0 | (b1 << 1) | (b2 * 3)) as u8
    }
}

/// Kenar maskesi kaynağı: kerneller sütun karoları ve satır pencereleri ister; kaynak
/// bit maskesi ([`LfMask`]) ya da bayt maskesi ([`BaytMaske`]) olabilir.
pub trait MaskeKaynagi: Copy {
    /// Satır penceresi hizası: bölge genişliğinin log2'si (en çok 5).
    fn pencere_log2(&self) -> u32;

    /// Kernel yerel `gy` satırından bölgenin (en çok 32) alt sınırına kadar satır sayısı.
    fn satir_siniri(&self, gy: usize) -> usize;

    /// Sütun (dikey) kenarlar: `gx0..gx0 + ncols` (`<= 16`) sütunlarının `gy0..gy0 + n`
    /// satırlarındaki sınıf bitlerini `out[sınıf][sütun]`a yazar; kenarlı sütunların
    /// maskesini (bit `c`) döndürür (`ncols` ötesi bitler anlamsız olabilir).
    fn karo_sutun(
        &self,
        gx0: usize,
        gy0: usize,
        n: usize,
        ncols: usize,
        out: &mut [[u32; 16]; 3],
    ) -> u32;

    /// Satır (yatay) kenarlar: `gy` satırında `gx0..gx0 + n` (`<= 32`) sütunlarının kodları.
    fn karo_satir(&self, gy: usize, gx0: usize, n: usize) -> Kodlar;
}

impl MaskeKaynagi for LfMask<'_> {
    #[inline(always)]
    fn pencere_log2(&self) -> u32 {
        self.shx
    }

    #[inline(always)]
    fn satir_siniri(&self, gy: usize) -> usize {
        (1usize << self.shy) - ((gy + self.y_ofs) & ((1usize << self.shy) - 1))
    }

    #[inline(always)]
    fn karo_sutun(
        &self,
        gx0: usize,
        gy0: usize,
        n: usize,
        _ncols: usize,
        out: &mut [[u32; 16]; 3],
    ) -> u32 {
        self.sutun_karo(gx0, gy0, n, out)
    }

    #[inline(always)]
    fn karo_satir(&self, gy: usize, gx0: usize, n: usize) -> Kodlar {
        Kodlar(self.satir_bitleri(gy, gx0, n))
    }
}

/// Bayt maskesi (`kod = sınıf + 1`, 0 = kenar yok) kaynağı: kayıtlı `loop_filter_sb`
/// girişleri.
#[derive(Clone, Copy, Debug)]
pub struct BaytMaske<'a> {
    /// Bayt maskesi.
    pub m: &'a [u8],
    /// Satır adımı.
    pub adim: usize,
}

impl MaskeKaynagi for BaytMaske<'_> {
    #[inline(always)]
    fn pencere_log2(&self) -> u32 {
        5
    }

    #[inline(always)]
    fn satir_siniri(&self, _gy: usize) -> usize {
        32
    }

    fn karo_sutun(
        &self,
        gx0: usize,
        gy0: usize,
        n: usize,
        ncols: usize,
        out: &mut [[u32; 16]; 3],
    ) -> u32 {
        *out = [[0; 16]; 3];
        let mut nz = 0u32;
        for c in 0..ncols.min(16) {
            for r in 0..n.min(32) {
                let v = self.m[(gy0 + r) * self.adim + gx0 + c];
                if (1..=3).contains(&v) {
                    out[usize::from(v - 1)][c] |= 1 << r;
                    nz |= 1 << c;
                }
            }
        }
        nz
    }

    fn karo_satir(&self, gy: usize, gx0: usize, n: usize) -> Kodlar {
        let mut w = [0u32; 3];
        let satir = &self.m[gy * self.adim + gx0..gy * self.adim + gx0 + n.min(32)];
        for (i, &v) in satir.iter().enumerate() {
            if (1..=3).contains(&v) {
                w[usize::from(v - 1)] |= 1 << i;
            }
        }
        Kodlar(w)
    }
}

/// Sütun kenarları için gezgin: `gx = 1..w4` sütunlarını 16'lık karolarda, `y0..y0 + count`
/// satırlarını bölge sınırına uyan parçalarda dolaşır; yalnız kenarı olan sütunları verir
/// (`gx`, parça ilk satırı, parça satır sayısı, kodlar). Parçalar birbirinden bağımsızdır
/// (dikey kenarlar yalnız kendi 4 satırını değiştirir); her parçada sütunlar soldan sağa.
pub struct SutunGezgini<K: MaskeKaynagi> {
    k: K,
    w4: usize,
    y_end: usize,
    gy0: usize,
    n: usize,
    gx_sonraki: usize,
    gx0: usize,
    kw: [[u32; 16]; 3],
    it: u32,
}

impl<K: MaskeKaynagi> SutunGezgini<K> {
    /// `y0..y0 + count` satırları, `1..w4` sütunları için gezgin.
    #[inline(always)]
    pub fn yeni(k: K, w4: usize, y0: usize, count: usize) -> Self {
        let n = if count == 0 {
            0
        } else {
            count.min(k.satir_siniri(y0)).min(32)
        };
        Self {
            k,
            w4,
            y_end: y0 + count,
            gy0: y0,
            n,
            gx_sonraki: 1,
            gx0: 1,
            kw: [[0; 16]; 3],
            it: 0,
        }
    }

    /// Sıradaki kenarlı sütun.
    #[inline(always)]
    pub fn sonraki(&mut self) -> Option<(usize, usize, usize, Kodlar)> {
        loop {
            if self.it != 0 {
                let c = self.it.trailing_zeros() as usize;
                self.it &= self.it - 1;
                return Some((
                    self.gx0 + c,
                    self.gy0,
                    self.n,
                    Kodlar([self.kw[0][c], self.kw[1][c], self.kw[2][c]]),
                ));
            }
            if self.n == 0 {
                return None;
            }
            if self.gx_sonraki >= self.w4 {
                self.gy0 += self.n;
                if self.gy0 >= self.y_end {
                    self.n = 0;
                    return None;
                }
                self.n = (self.y_end - self.gy0)
                    .min(self.k.satir_siniri(self.gy0))
                    .min(32);
                self.gx_sonraki = 1;
            }
            // Karolar 16 sütuna hizalıdır (ilk karo 1..16): bölge sınırını aşmazlar.
            self.gx0 = self.gx_sonraki;
            let ncols = (self.w4 - self.gx0).min(16 - (self.gx0 & 15));
            self.gx_sonraki = self.gx0 + ncols;
            self.it = self
                .k
                .karo_sutun(self.gx0, self.gy0, self.n, ncols, &mut self.kw)
                & ((1u32 << ncols) - 1);
        }
    }
}

/// Satır kenarları için gezgin: bir `gy` satırında `0..w4` sütunlarını bölge genişliğinde
/// pencereler halinde dolaşır; yalnız kenarlı pencereleri verir (ilk sütun, sütun sayısı,
/// kodlar).
pub struct PencereGezgini {
    gx0: usize,
    w4: usize,
    lg: u32,
}

impl PencereGezgini {
    /// `0..w4` sütunları, `lg` = [`MaskeKaynagi::pencere_log2`].
    #[inline(always)]
    #[must_use]
    pub const fn yeni(lg: u32, w4: usize) -> Self {
        Self { gx0: 0, w4, lg }
    }

    /// `gy` satırının sıradaki kenarlı penceresi.
    #[inline(always)]
    pub fn sonraki<K: MaskeKaynagi>(&mut self, k: &K, gy: usize) -> Option<(usize, usize, Kodlar)> {
        let wsz = 1usize << self.lg;
        while self.gx0 < self.w4 {
            let b = self.gx0;
            let ncols = (self.w4 - b).min(wsz - (b & (wsz - 1)));
            self.gx0 = b + ncols;
            let kd = k.karo_satir(gy, b, ncols);
            if kd.hepsi() != 0 {
                return Some((b, ncols, kd));
            }
        }
        None
    }
}

/// `loop_filter_sb` giriş imzası (modül belgesi).
pub type LoopFilterSbFn = fn(
    dst: &mut [u8],
    stride: usize,
    mask: &[u8],
    mask_stride: usize,
    level: &[[u8; 4]],
    lvl_stride: usize,
    lvl_idx: usize,
    lut: &LimLut,
    w4: usize,
    y0: usize,
    count: usize,
);

/// Bit maskeli `loop_filter_sb` giriş imzası: [`LoopFilterSbFn`] ile aynı, kenar maskesi
/// bayt dizisi yerine [`LfMask`] bit görünümüdür (`mask_stride` yok).
pub type LoopFilterBitsFn = fn(
    dst: &mut [u8],
    stride: usize,
    mask: LfMask<'_>,
    level: &[[u8; 4]],
    lvl_stride: usize,
    lvl_idx: usize,
    lut: &LimLut,
    w4: usize,
    y0: usize,
    count: usize,
);

/// Loop filter çekirdek ailesi — dav1d `Dav1dLoopFilterDSPContext`.
#[derive(Clone, Copy)]
pub struct LoopFilterDsp {
    /// `loop_filter_sb[düzlem: 0 = luma, 1 = kroma][yön: 0 = h, 1 = v]`.
    pub loop_filter_sb: [[LoopFilterSbFn; 2]; 2],
    /// Bit maskelerini doğrudan okuyan yerel çekirdekler (SIMD düzeyleri; kurulumda skaler
    /// kalan yuvalar için skaler bit girişleri, [`LoopFilterDsp::skaler_bit_tablosu`]);
    /// `None` ise [`LoopFilterDsp::run`] bayt maskesine açıp `loop_filter_sb` çağırır.
    pub bits: Option<[[LoopFilterBitsFn; 2]; 2]>,
}

impl LoopFilterDsp {
    /// `BPC` bit derinliğinin skaler tablosu (`loopfilter_tmpl.c:257-266`).
    #[must_use]
    pub const fn scalar<const BPC: u32>() -> Self {
        Self {
            loop_filter_sb: [
                [scalar::lpf_h_sb_y::<BPC>, scalar::lpf_v_sb_y::<BPC>],
                [scalar::lpf_h_sb_uv::<BPC>, scalar::lpf_v_sb_uv::<BPC>],
            ],
            bits: None,
        }
    }

    /// Bit derinliği dizininin (0 = 8, 1 = 10, 2 = 12 bpc) skaler bit maskeli girişleri
    /// (SLB; [`crate::dsp::scalar::lf::loop_filter_bits_table`]). Kurulum, bir bit
    /// derinliğinin `loop_filter_sb` yuvaları skaler kaldığında `bits` için kullanır.
    #[must_use]
    pub const fn skaler_bit_tablosu(bd: usize) -> [[LoopFilterBitsFn; 2]; 2] {
        match bd {
            0 => scalar::loop_filter_bits_table::<8>(),
            1 => scalar::loop_filter_bits_table::<10>(),
            _ => scalar::loop_filter_bits_table::<12>(),
        }
    }

    /// Çalışma zamanı bit derinliğinin skaler tablosu (kurulum ve testler).
    #[must_use]
    pub const fn scalar_for(bit_depth: crate::frame::BitDepth) -> Self {
        match bit_depth {
            crate::frame::BitDepth::Eight => Self::scalar::<8>(),
            crate::frame::BitDepth::Ten => Self::scalar::<10>(),
            crate::frame::BitDepth::Twelve => Self::scalar::<12>(),
        }
    }
}

impl LoopFilterDsp {
    /// Bit maskeli giriş: `loop_filter_sb[plane][dir]` çekirdeğini çalıştırır.
    ///
    /// Bit maskelerini yalnız yerel olarak okuyan bir çekirdek yoksa, `y0..y0 + count`
    /// satırlarının bayt maskesi küçük bir geçici tampona açılır (kernel yerel
    /// satırları `min(y0, 2)` üst satırla birlikte yeniden tabanlanır) ve bayt
    /// maskeli çekirdek çağrılır.
    #[allow(clippy::too_many_arguments)]
    pub fn run(
        &self,
        plane: usize,
        dir: usize,
        dst: &mut [u8],
        stride: usize,
        mask: LfMask<'_>,
        level: &[[u8; 4]],
        lvl_stride: usize,
        lvl_idx: usize,
        lut: &LimLut,
        w4: usize,
        y0: usize,
        count: usize,
    ) {
        if w4 == 0 || count == 0 {
            return;
        }
        if let Some(b) = &self.bits {
            b[plane][dir](
                dst, stride, mask, level, lvl_stride, lvl_idx, lut, w4, y0, count,
            );
            return;
        }
        let f = self.loop_filter_sb[plane][dir];
        // Bayt maskesine açma: SB satırı parçaları sabit boyutlu yığın tamponunda
        // (ayırma yok); kernel yerel satırları `min(y0, 2)` üst satırla yeniden tabanlanır.
        const KAP: usize = 4096;
        if 3 * w4 <= KAP {
            let mut tampon = [0u8; KAP];
            let mut yapilan = 0usize;
            while yapilan < count {
                let up = (y0 + yapilan).min(2);
                let base = y0 + yapilan - up;
                let rows = (count - yapilan).min(KAP / w4 - up);
                let kullanilan = (up + rows) * w4;
                tampon[up * w4..kullanilan].fill(0);
                mask.tabanli(base)
                    .bayta_ac(dir, up, rows, w4, &mut tampon[..kullanilan], w4);
                let (Some(d), Some(l)) = (
                    dst.get_mut(base * 4 * stride..),
                    level.get(base * lvl_stride..),
                ) else {
                    return;
                };
                f(
                    d,
                    stride,
                    &tampon[..kullanilan],
                    w4,
                    l,
                    lvl_stride,
                    lvl_idx,
                    lut,
                    w4,
                    up,
                    rows,
                );
                yapilan += rows;
            }
            return;
        }
        let up = y0.min(2);
        let base = y0 - up;
        let mut scratch = alloc::vec![0u8; (up + count) * w4];
        mask.tabanli(base)
            .bayta_ac(dir, up, count, w4, &mut scratch, w4);
        let (Some(d), Some(l)) = (
            dst.get_mut(base * 4 * stride..),
            level.get(base * lvl_stride..),
        ) else {
            return;
        };
        f(
            d, stride, &scratch, w4, l, lvl_stride, lvl_idx, lut, w4, up, count,
        );
    }
}

impl core::fmt::Debug for LoopFilterDsp {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str("LoopFilterDsp { loop_filter_sb: [[fn; 2]; 2] }")
    }
}

/// P46: SIMD `loop_filter_sb` girişlerinin sözleşme dışı girdide skaler gövdeye
/// devrettiği çağrı sayısı (süreç başından beri). Çözme hattında 0 olmalıdır.
static LF_SKALER_DEVIR: core::sync::atomic::AtomicU64 = core::sync::atomic::AtomicU64::new(0);

/// [`LF_SKALER_DEVIR`] değeri.
#[must_use]
pub fn lf_skaler_devir_sayisi() -> u64 {
    LF_SKALER_DEVIR.load(core::sync::atomic::Ordering::Relaxed)
}

/// Skaler devri sayar (yalnız SIMD girişlerinin soğuk yolu).
#[cold]
pub fn lf_skaler_devri_say() {
    LF_SKALER_DEVIR.fetch_add(1, core::sync::atomic::Ordering::Relaxed);
}

/// P46: `loop_filter_sb[plane][dir]` SIMD girişinin O(1) sözleşmesi:
/// - `plane < 2`, `dir < 2`, `lvl_idx < 4`
/// - `BPC > 8` ise `stride % 2 == 0`
/// - `count == 0` veya `w4 == 0` (ya da `dir == 0 && w4 <= 1` veya `dir == 1 && y0 == 0 && count == 1`)
///   ise etkin kenar yoktur (geçerli).
/// - Etkin kenar varsa:
///   - `mask_stride >= w4` ve `lvl_stride >= w4`
///   - `mask_len >= (y0 + count - 1) * mask_stride + w4`
///   - `level_len >= (y0 + count - 1) * lvl_stride + w4`
///   - `dir == 0` (dikey kenarlar `gx = 1..w4`, yatay süzme):
///     her 4 satırlık blokta `gx * 4` sütunundan geriye en çok 7 piksel (`wd = 16`,
///     yani `gx >= 2` veya `gx == 1` iken en çok 4 piksel), ileriye en çok 6 piksel
///     okunur; `stride >= w4 * 4 * bpp` ve `dst_len >= ((y0 + count) * 4 - 1) * stride + w4 * 4 * bpp`
///   - `dir == 1` (yatay kenarlar `gy = max(y0, 1)..y0 + count`, dikey süzme):
///     `gy * 4` satırından geriye en çok 7 satır (`wd = 16`, `gy >= 2` veya `gy == 1` iken 4 satır),
///     ileriye en çok 6 satır okunur; `stride >= w4 * 4 * bpp` ve
///     `dst_len >= ((y0 + count - 1) * 4 + 3) * stride + w4 * 4 * bpp`
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn lpf_sb_sozlesmesi<const BPC: u32>(
    plane: usize,
    dir: usize,
    dst_len: usize,
    stride: usize,
    mask_len: usize,
    mask_stride: usize,
    level_len: usize,
    lvl_stride: usize,
    lvl_idx: usize,
    w4: usize,
    y0: usize,
    count: usize,
) -> bool {
    let bpp = if BPC == 8 { 1 } else { 2 };
    if plane >= 2
        || dir >= 2
        || lvl_idx >= 4
        || stride > isize::MAX as usize
        || (BPC > 8 && !stride.is_multiple_of(2))
    {
        return false;
    }
    let Some(y_end) = y0.checked_add(count) else {
        return false;
    };
    if count == 0 || w4 == 0 || (dir == 0 && w4 <= 1) || (dir == 1 && y0 == 0 && count == 1) {
        return true;
    }
    if mask_stride < w4 || lvl_stride < w4 {
        return false;
    }
    let Some(mask_need) = (y_end - 1)
        .checked_mul(mask_stride)
        .and_then(|v| v.checked_add(w4))
    else {
        return false;
    };
    let Some(lvl_need) = (y_end - 1)
        .checked_mul(lvl_stride)
        .and_then(|v| v.checked_add(w4))
    else {
        return false;
    };
    if mask_len < mask_need || level_len < lvl_need {
        return false;
    }
    let Some(row_bytes) = w4.checked_mul(4 * bpp) else {
        return false;
    };
    if stride < row_bytes {
        return false;
    }
    let Some(last_px_row) = y_end.checked_mul(4).and_then(|r| r.checked_sub(1)) else {
        return false;
    };
    let Some(dst_need) = last_px_row
        .checked_mul(stride)
        .and_then(|v| v.checked_add(row_bytes))
    else {
        return false;
    };
    dst_len >= dst_need
}

/// P46: Sözleşme dışı `loop_filter_sb` girdisinde skaler devir sayacını artırır;
/// skaler gövdenin önkoşulları sağlanıyorsa ilgili skaler gövdeyi çağırır,
/// değilse paniklemeden döner.
#[cold]
#[allow(clippy::too_many_arguments)]
pub fn lpf_sb_skaler_devret<const BPC: u32>(
    plane: usize,
    dir: usize,
    dst: &mut [u8],
    stride: usize,
    mask: &[u8],
    mask_stride: usize,
    level: &[[u8; 4]],
    lvl_stride: usize,
    lvl_idx: usize,
    lut: &LimLut,
    w4: usize,
    y0: usize,
    count: usize,
) {
    lf_skaler_devri_say();
    if lpf_sb_sozlesmesi::<BPC>(
        plane,
        dir,
        dst.len(),
        stride,
        mask.len(),
        mask_stride,
        level.len(),
        lvl_stride,
        lvl_idx,
        w4,
        y0,
        count,
    ) {
        let f = LoopFilterDsp::scalar::<BPC>().loop_filter_sb[plane][dir];
        f(
            dst,
            stride,
            mask,
            mask_stride,
            level,
            lvl_stride,
            lvl_idx,
            lut,
            w4,
            y0,
            count,
        );
    }
}

/// Sözleşme dışı bit maskeli girdide skaler devir (bayt maskesine açarak).
#[cold]
#[allow(clippy::too_many_arguments)]
pub fn lpf_sb_skaler_devret_bit<const BPC: u32>(
    plane: usize,
    dir: usize,
    dst: &mut [u8],
    stride: usize,
    mask: LfMask<'_>,
    level: &[[u8; 4]],
    lvl_stride: usize,
    lvl_idx: usize,
    lut: &LimLut,
    w4: usize,
    y0: usize,
    count: usize,
) {
    lf_skaler_devri_say();
    if !mask.kapsar(w4, y0 + count) {
        return;
    }
    // Bayt maskesi sözleşmesi: `mask_len >= (y0 + count - 1) * w4 + w4`.
    let mut scratch = alloc::vec![0u8; (y0 + count) * w4.max(1)];
    mask.bayta_ac(dir, y0, count, w4, &mut scratch, w4.max(1));
    if lpf_sb_sozlesmesi::<BPC>(
        plane,
        dir,
        dst.len(),
        stride,
        scratch.len(),
        w4.max(1),
        level.len(),
        lvl_stride,
        lvl_idx,
        w4,
        y0,
        count,
    ) {
        let f = LoopFilterDsp::scalar::<BPC>().loop_filter_sb[plane][dir];
        f(
            dst,
            stride,
            &scratch,
            w4.max(1),
            level,
            lvl_stride,
            lvl_idx,
            lut,
            w4,
            y0,
            count,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn p46_lf_sozlesmesi_ve_paniksiz_skaler_devir() {
        assert!(lpf_sb_sozlesmesi::<8>(
            0,
            0,
            64 * 64,
            64,
            16 * 16,
            16,
            16 * 16,
            16,
            0,
            16,
            0,
            16
        ));
        // >128x128 karelerde (ör. 256x256: w4 = 64, y0 = 32, count = 16) sözleşme geçerlidir.
        assert!(lpf_sb_sozlesmesi::<8>(
            0,
            0,
            256 * 256,
            256,
            64 * 64,
            64,
            64 * 64,
            64,
            0,
            64,
            32,
            16
        ));
        assert!(lpf_sb_sozlesmesi::<10>(
            0,
            1,
            256 * 512,
            512,
            64 * 64,
            64,
            64 * 64,
            64,
            1,
            64,
            32,
            16
        ));
        let once_buyuk = lf_skaler_devir_sayisi();
        let mut buyuk_dst = alloc::vec![128u8; 256 * 256];
        let buyuk_mask = alloc::vec![0u8; 64 * 64];
        let buyuk_level = alloc::vec![[16u8; 4]; 64 * 64];
        let buyuk_lut = LimLut::default();
        let dsp = crate::dsp::DspDispatch::select(crate::cpu::CpuFlags::detect());
        let lf_dsp = dsp.for_bit_depth(crate::frame::BitDepth::Eight).lf();
        for dirs in &lf_dsp.loop_filter_sb {
            for (dir, &lpf_fn) in dirs.iter().enumerate() {
                lpf_fn(
                    &mut buyuk_dst,
                    256,
                    &buyuk_mask,
                    64,
                    &buyuk_level,
                    64,
                    dir,
                    &buyuk_lut,
                    64,
                    32,
                    16,
                );
            }
        }
        assert_eq!(lf_skaler_devir_sayisi(), once_buyuk);
        // Kısa dst / kısa mask / kısa level / tek stride (16bpc) reddedilir.
        assert!(!lpf_sb_sozlesmesi::<8>(
            0,
            0,
            63 * 64,
            64,
            16 * 16,
            16,
            16 * 16,
            16,
            0,
            16,
            0,
            16
        ));
        assert!(!lpf_sb_sozlesmesi::<8>(
            0,
            0,
            64 * 64,
            64,
            16 * 15,
            16,
            16 * 16,
            16,
            0,
            16,
            0,
            16
        ));
        assert!(!lpf_sb_sozlesmesi::<10>(
            0,
            0,
            128 * 64,
            129,
            16 * 16,
            16,
            16 * 16,
            16,
            0,
            16,
            0,
            16
        ));

        let once = lf_skaler_devir_sayisi();
        let mut kisa_dst = [0u8; 16];
        let mask = [0u8; 16];
        let level = [[0u8; 4]; 16];
        let lut = LimLut::default();
        lpf_sb_skaler_devret::<8>(
            0,
            0,
            &mut kisa_dst,
            16,
            &mask,
            4,
            &level,
            4,
            0,
            &lut,
            4,
            0,
            4,
        );
        assert!(lf_skaler_devir_sayisi() > once);
    }
}
