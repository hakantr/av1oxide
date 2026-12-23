//! İki geçişli karo çözümü (M4c1): ayrıştırma (geçiş 1) / geri çatım (geçiş 2) ayrımı.
//!
//! dav1d çok iş parçacıklı çözümde (`frame_thread.pass` 1 ve 2) bloğu önce yalnız
//! **ayrıştırır** (`decode_b` geçiş 1: blok bilgisi `f->frame_thread.b`, katsayılar
//! `f->frame_thread.cf`, palet indeksleri `pal_idx`), sonra kare düzeyi tamponlardan okuyarak
//! tahmin + ters dönüşüm yapar (geçiş 2). CDF, tmvs ve segmap geçiş 1 sonunda kesinleşir.
//!
//! Bu modül aynı düzeni **karo başına bant** olarak kurar:
//!
//! * Geçiş 1 (`Dec::pass == 1`): `decode_b` bugünkü gibi bütün bağlamları (above/left, refmvs,
//!   segmap, cdef, lf maskesi, palet önbelleği, CDF) günceller; **piksele dokunmaz**. Her bloğun
//!   [`Av1Block`]'u ve tahmin için gereken yan durumu (`tl_4x4_filter`, palet) [`BlkRec`]
//!   olarak, her dönüşüm bloğunun **dekuantize edilmiş katsayıları** seyrek biçimde
//!   [`TileTape::coefs`] bandına yazılır. Katsayı çözümü (`decode_coefs`) ve bağlam
//!   güncellemesi geçiş 1'dedir; itx yoktur.
//! * Geçiş 2 (`Dec::pass == 2`): kayıtlar çözüm sırasıyla yeniden oynatılır. msac/CDF
//!   dokunulmaz; katsayılar banttan okunur; tahmin ve itx bugünkü kodla (`recon_b_intra`,
//!   `recon_b_inter_real`) yapılır. Tahminin okuduğu komşu bağlamı (`mode`, `intra`,
//!   `uvmode`, `filter`) dav1d'nin geçiş 2'si gibi küçük bir alt küme olarak yeniden kurulur;
//!   OBMC komşu MV/ref bilgisi karo boyunca kalıcı `refmvs` ızgarasından okunur.
//!
//! Tek iş parçacığı ve `mfd == 1` yolu bu modülü hiç çağırmaz (`pass == 0`).
//!
//! Bellek: karo bantları **sabit boyutludur** (dav1d `frame_thread.cf` modeli): her karo için üç
//! tampon (kayıtlar, katsayılar, palet) karo geometrisinden hesaplanan, içerikten bağımsız en kötü
//! durum kapasitesiyle ([`BantKapasitesi`]) bir kez ayrılır ve büyümez; kapasite aşılırsa kayıt
//! `AllocationFailed` verir (yapısal olarak olmamalıdır). Kare bantlarının toplamı
//! ([`bant_ust_siniri`]) `decode_frame` başında bütçeden bir kez ayrılır ve kare sonunda bırakılır;
//! kareler arası hatta aynı toplam kare rezervasyonuna (`Decoder::kare_rezervasyonu`) girer. Bant
//! böylece zamanlamadan ve içerikten bağımsız sayılır ve bütçe sınırı varken de kullanılabilir.
//! Katsayı bandı [`BANT_KATSAYI_TAVANI`] kelimeyi aşamaz (büyüyen M4-E ön geçiş bandı için).

#![forbid(unsafe_code)]

use super::*;

/// Kayıt türü: intra blok.
pub(super) const KIND_INTRA: u8 = 0;
/// Kayıt türü: inter blok.
pub(super) const KIND_INTER: u8 = 1;
/// Kayıt türü: intrabc bloğu.
pub(super) const KIND_INTRABC: u8 = 2;

/// Bir karonun katsayı bandı için üst sınır (i32 kelime; 256 Mi kelime = 1 GiB).
pub(super) const BANT_KATSAYI_TAVANI: usize = 256 << 20;

/// Geçiş 1'in bir bloğa ait kaydı (dav1d `f->frame_thread.b[]` karşılığı).
#[derive(Clone, Copy)]
pub(super) struct BlkRec {
    pub bx: u32,
    pub by: u32,
    pub bs: u8,
    pub kind: u8,
    pub edge: u8,
    /// Bloğun geri çatımında geçerli `t->tl_4x4_filter`.
    pub tl: u8,
    /// Palet bandındaki başlangıç (`u32::MAX` = paletsiz).
    pub pal_off: u32,
    pub b: Av1Block,
}

/// Bir karonun bandı için içerikten bağımsız en kötü durum kapasitesi (dav1d `frame_thread.cf`
/// modeli: kare geometrisinden sabit boyut). Karonun SB'ye hizalı alanı `n4` (4x4 birim) ve kroma
/// birimi `cn4 = n4 >> (ss_hor + ss_ver)` için:
///
/// * kayıtlar: her blok en az bir 4x4 birim kaplar: `n4` kayıt;
/// * katsayılar: dönüşüm bloğu başına en çok `2` kelime başlık (`[hdr, n]`) ve kapladığı pikselden
///   fazla olmayan `(rc, değer)` çifti (`2` kelime): luma `n4` blok ve `16 * n4` piksel, iki kroma
///   düzlemi `2 * cn4` blok ve `32 * cn4` piksel. Dönüşüm bloğu SB sınırını aşmaz;
/// * palet: en çok `n4 / 4` palet bloğu (en küçüğü 8x8), blok başına `48` bayt renk, luma ve kroma
///   indeksleri piksel başına yarım bayt (`8 * n4` ve `8 * cn4`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct BantKapasitesi {
    /// `BlkRec` sayısı.
    pub recs: usize,
    /// `i32` kelime sayısı.
    pub coefs: usize,
    /// Palet bayt sayısı.
    pub pal: usize,
}

impl BantKapasitesi {
    /// SB'ye hizalı `n4` birimlik, `cn4` kroma birimli (tek kroma düzlemi) karo için.
    pub(crate) fn karo(n4: usize, cn4: usize) -> Self {
        let tx_bloklari = n4.saturating_add(cn4.saturating_mul(2));
        let piksel = n4.saturating_add(cn4.saturating_mul(2)).saturating_mul(16);
        Self {
            recs: n4,
            coefs: tx_bloklari
                .saturating_mul(2)
                .saturating_add(piksel.saturating_mul(2)),
            pal: (n4 / 4)
                .saturating_add(1)
                .saturating_mul(48)
                .saturating_add(n4.saturating_mul(8))
                .saturating_add(cn4.saturating_mul(8)),
        }
    }

    /// Bant ayak izi (bayt).
    pub(crate) fn bayt(&self) -> usize {
        self.recs
            .saturating_mul(core::mem::size_of::<BlkRec>())
            .saturating_add(self.coefs.saturating_mul(4))
            .saturating_add(self.pal)
    }
}

/// glibc'nin dinamik mmap eşiğinin üst sınırı (`DEFAULT_MMAP_THRESHOLD_MAX` = 32 MiB, 64 bit):
/// bundan büyük bir parça serbest bırakılınca eşik yükseltilmez. Yalnız Linux/glibc/64 bitte
/// anlamlıdır; wasm32'de kapasite gerçek bellek büyütmesi, 32 bitte adres alanı daralması,
/// macOS ve musl'da ise böyle bir eşik yoktur (orada 0: aşırı ayırma yapılmaz).
#[cfg(all(target_os = "linux", target_env = "gnu", target_pointer_width = "64"))]
const MMAP_ASIRI_BAYT: usize = 33 << 20;
#[cfg(not(all(target_os = "linux", target_env = "gnu", target_pointer_width = "64")))]
const MMAP_ASIRI_BAYT: usize = 0;

/// `/proc/self/limits` metninde "Max address space" yumuşak sınırı: `Some(true)` sınırsız,
/// `Some(false)` sınırlı (sayı), `None` satır yok ya da değer anlaşılamadı.
#[cfg(all(feature = "std", target_os = "linux"))]
fn adres_alani_sinirsiz(metin: &str) -> Option<bool> {
    metin
        .lines()
        .find(|l| l.starts_with("Max address space"))
        .and_then(|l| l["Max address space".len()..].split_whitespace().next())
        .and_then(|y| {
            if y == "unlimited" {
                Some(true)
            } else {
                y.parse::<u64>().ok().map(|_| false)
            }
        })
}

/// Süreçte adres alanı sınırı (`ulimit -v`, RLIMIT_AS) var mı? Sınır `/proc/self/limits`
/// dosyasından (yalnız güvenli std) süreçte bir kez okunur (çözücü açılışında, `DecodeBufPool::new`):
/// `Some(true)` sınırlı, `Some(false)` sınırsız, `None` okunamadı ya da ayrıştırılamadı (procfs
/// yok, kapsayıcı, Linux dışı). `None` "sınırsız" sayılır; bant ayırmasındaki `try_reserve_exact`
/// geri düşüşü güvencedir.
pub(crate) fn adres_siniri_var() -> Option<bool> {
    #[cfg(all(feature = "std", target_os = "linux"))]
    {
        static K: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();
        *K.get_or_init(|| {
            std::fs::read_to_string("/proc/self/limits")
                .ok()
                .and_then(|t| adres_alani_sinirsiz(&t))
                .map(|sinirsiz| !sinirsiz)
        })
    }
    #[cfg(not(all(feature = "std", target_os = "linux")))]
    {
        None
    }
}

/// Sanal kapasite hilesi bu süreçte uygulanabilir mi? Adres alanı sınırı varsa hayır: aşırı ayırma yalnız bantın kendi ayırmasında başarısız olur, ama o noktada adres alanı
/// çoktan bantlarca tüketilmiş olur ve kare tamponları gibi başka ayırmalar düşer.
pub(super) fn asiri_izinli() -> bool {
    cfg!(all(
        target_os = "linux",
        target_env = "gnu",
        target_pointer_width = "64"
    )) && adres_siniri_var() == Some(false)
}

/// `n` öğeyi (öğe başına `elt` bayt) `asiri` ise en az [`MMAP_ASIRI_BAYT`] bayt kapasiteye yükseltir.
fn asiri_kapasite(n: usize, elt: usize, asiri: bool) -> usize {
    if asiri {
        n.max(MMAP_ASIRI_BAYT.div_ceil(elt.max(1)))
    } else {
        n
    }
}

/// `v`yi `istenen` kapasiteyle ayırmayı dener; olmazsa `n` ile (sözleşme boyu) dener.
fn ayir_asiri<T>(v: &mut Vec<T>, n: usize, istenen: usize) -> core::result::Result<(), ()> {
    if istenen > n && v.try_reserve_exact(istenen).is_ok() {
        return Ok(());
    }
    v.try_reserve_exact(n).map_err(|_| ())
}

/// Bir karonun geçiş 1 çıktısı.
pub(super) struct TileTape {
    pub recs: Vec<BlkRec>,
    /// Dönüşüm bloğu başına: `[hdr, n, (rc, değer) * n]` (eob < 0 ise yalnız `hdr`);
    /// `hdr = (eob + 1) | txtp << 16`.
    pub coefs: Vec<i32>,
    /// Palet bloğu başına: 3 x 8 `u16` renk (LE, 48 bayt) + luma indeksleri + kroma indeksleri.
    pub pal: Vec<u8>,
    /// Geçiş 2 okuma imleci (`coefs`).
    pub rd: usize,
    /// Geçiş 2 kayıt imleci (`recs`; satır satır yeniden oynatmada sürer).
    #[cfg_attr(
        not(all(feature = "std", not(target_arch = "wasm32"))),
        allow(dead_code)
    )]
    pub ri: usize,
    /// Sabit kapasite (`Some`): tamponlar bir kez tam boyda ayrılır, büyümez; aşım hata verir.
    sabit: Option<BantKapasitesi>,
}

impl TileTape {
    /// Büyüyen bant (M4-E ön geçişi: satır sonunda atılır).
    pub(super) fn new() -> Self {
        Self {
            recs: Vec::new(),
            coefs: Vec::new(),
            pal: Vec::new(),
            rd: 0,
            ri: 0,
            sabit: None,
        }
    }

    /// Sabit boyutlu bant: üç tampon `kap` kadar bir kez ayrılır (içerikten bağımsız, belirlenimli
    /// ayak izi); kapasite aşılırsa kayıt hata verir, yeniden tahsis yoktur.
    pub(super) fn sabit(kap: BantKapasitesi, asiri: bool) -> Result<Self> {
        let mut t = Self::new();
        // `asiri` ise (bellek sınırı yok) her tampon, glibc/Linux/64 bitte en az `MMAP_ASIRI_BAYT`
        // sanal kapasiteyle ayrılır (yalnız yazılan sayfalar gerçek bellek tutar): glibc bu boyutta
        // her zaman mmap eder ve serbest bırakınca dinamik mmap/kırpma eşiğini yükseltmez; aksi
        // halde 12 MB'lık `recs` serbest kalınca eşik 12 MB'a çıkıp sonraki orta boy ayırmalar iş
        // parçacığı arenalarında tutulur. Büyük ayırma başarısız olursa (ulimit -v, sandbox)
        // sözleşme boyuna düşülür; bu da başarısızsa hata döner (panik yok).
        ayir_asiri(
            &mut t.recs,
            kap.recs,
            asiri_kapasite(kap.recs, core::mem::size_of::<BlkRec>(), asiri),
        )
        .map_err(|()| bellek_hatasi(kap.bayt()))?;
        ayir_asiri(&mut t.coefs, kap.coefs, asiri_kapasite(kap.coefs, 4, asiri))
            .map_err(|()| bellek_hatasi(kap.bayt()))?;
        ayir_asiri(&mut t.pal, kap.pal, asiri_kapasite(kap.pal, 1, asiri))
            .map_err(|()| bellek_hatasi(kap.bayt()))?;
        t.sabit = Some(kap);
        Ok(t)
    }

    /// Bant ayak izi (bayt): sabit bantta ayrılan kapasite, büyüyen bantta Vec kapasiteleri.
    pub(super) fn bayt(&self) -> usize {
        if let Some(k) = self.sabit {
            return k.bayt();
        }
        self.recs.capacity() * core::mem::size_of::<BlkRec>()
            + self.coefs.capacity() * 4
            + self.pal.capacity()
    }

    /// Kullanılan bant baytı (tanılama; sabit bantta kapasiteden küçüktür).
    pub(super) fn kullanilan(&self) -> usize {
        self.recs.len() * core::mem::size_of::<BlkRec>() + self.coefs.len() * 4 + self.pal.len()
    }
}

/// Geçiş 1 sonu kancası (kare sonu CDF'sini yayınlamak için).
pub(super) type P1Kancasi<'k> = dyn FnMut(&CdfContext) -> Result<()> + 'k;

/// Geçiş 2 SB satırı kancası: karonun yerel düzlemleri ve biten SB satırı (genel SB satırı dizini).
pub(super) type P2Kancasi<'k> = dyn FnMut(&PicBuf, usize) -> Result<()> + 'k;

fn bellek_hatasi(bayt: usize) -> Error {
    Error::AllocationFailed { requested: bayt }
}

#[cfg(test)]
/// Bir dönüşüm bloğunu banda yazar: `[hdr, n, (rc, değer) * n]` (eob < 0 ise yalnız `hdr`;
/// `hdr = (eob + 1) | txtp << 16`). `cf[..area]` içindeki sıfırdan farklı katsayılar yazılır ve
/// sıfırlanır. Bant [`BANT_KATSAYI_TAVANI`] kelimeyi aşamaz.
pub(super) fn coef_yaz(
    coefs: &mut Vec<i32>,
    cf: &mut [i32],
    area: usize,
    eob: i32,
    txtp: u8,
) -> Result<()> {
    coef_yaz_tavanli(coefs, cf, area, eob, txtp, BANT_KATSAYI_TAVANI)
}

fn coef_yaz_tavanli(
    coefs: &mut Vec<i32>,
    cf: &mut [i32],
    area: usize,
    eob: i32,
    txtp: u8,
    tavan: usize,
) -> Result<()> {
    let ek = if eob >= 0 { 2 + 2 * area } else { 1 };
    if coefs.len().saturating_add(ek) > tavan {
        return Err(bellek_hatasi(ek * 4));
    }
    coefs.try_reserve(ek).map_err(|_| bellek_hatasi(ek * 4))?;
    coefs.push(((eob + 1) as u32 | (u32::from(txtp) << 16)) as i32);
    if eob >= 0 {
        let n_pos = coefs.len();
        coefs.push(0);
        let mut n = 0i32;
        // 16'lık öbeklerde sıfır testi (vektörleşir); yalnız dolu öbekler öğe öğe taranır.
        for (ci, obek) in cf[..area].chunks_mut(16).enumerate() {
            if obek.iter().fold(0i32, |a, &v| a | v) == 0 {
                continue;
            }
            for (j, v) in obek.iter_mut().enumerate() {
                if *v != 0 {
                    coefs.extend_from_slice(&[(ci * 16 + j) as i32, *v]);
                    *v = 0;
                    n += 1;
                }
            }
        }
        coefs[n_pos] = n;
    }
    Ok(())
}

/// [`coef_yaz`]ın tersi: `rd` imlecinden bir blok okur, katsayıları `cf`'ye serper. Bant
/// tutarsızsa (`rd` taşar, `rc >= cf.len()`) `None`.
pub(super) fn coef_oku(coefs: &[i32], rd: &mut usize, cf: &mut [i32]) -> Option<(i32, u8)> {
    let hdr = *coefs.get(*rd)? as u32;
    *rd += 1;
    let eob = (hdr & 0xffff) as i32 - 1;
    let txtp = (hdr >> 16) as u8;
    if eob >= 0 {
        let n = *coefs.get(*rd)? as usize;
        *rd += 1;
        let src = coefs.get(*rd..rd.checked_add(n.checked_mul(2)?)?)?;
        for p in src.as_chunks::<2>().0 {
            *cf.get_mut(p[0] as usize)? = p[1];
        }
        *rd += 2 * n;
    }
    Some((eob, txtp))
}

/// Karo bantlarının kare başı rezervasyonunu kare sonunda (her çıkış yolunda) defterden düşer.
pub(super) struct BantBekcisi<'b> {
    pub(super) butce: &'b Butce,
    pub(super) bayt: usize,
}

impl Drop for BantBekcisi<'_> {
    fn drop(&mut self) {
        self.butce.birak(self.bayt);
    }
}

/// Karonun SB'ye hizalı 4x4 birim sayısı ve tek kroma düzleminin birim sayısı.
#[allow(clippy::too_many_arguments)]
fn karo_birimleri(
    hdr: &FrameHeader,
    sb_shift: u32,
    sb_cols: usize,
    tile_row: usize,
    tile_col: usize,
    ss_hor: usize,
    ss_ver: usize,
    chroma: bool,
) -> (usize, usize) {
    let sb_step = 1usize << sb_shift;
    let s0 = usize::from(hdr.tiling.row_start_sb[tile_row]);
    let s1 = usize::from(hdr.tiling.row_start_sb[tile_row + 1]);
    let c0 = usize::from(hdr.tiling.col_start_sb[tile_col]);
    let c1 = usize::from(hdr.tiling.col_start_sb[tile_col + 1]).min(sb_cols);
    let n4 = (c1.saturating_sub(c0) * sb_step) * (s1.saturating_sub(s0) * sb_step);
    (n4, if chroma { n4 >> (ss_hor + ss_ver) } else { 0 })
}

/// Karelerin iki geçişli bantları için içerikten bağımsız en kötü durum bayt toplamı (bütün karolar
/// birlikte uçuştaysa): kare geometrisinden ve başlıktan hesaplanır (bkz. [`BantKapasitesi`]).
pub(crate) fn bant_ust_siniri(hdr: &FrameHeader, chroma: ChromaFormat, sb128: bool) -> usize {
    let (ss_hor, ss_ver) = chroma.chroma_shift();
    let has_chroma = !matches!(chroma, ChromaFormat::Monochrome);
    let sb_shift = 4 + u32::from(sb128);
    let bw = ((hdr.width[0] as usize + 7) >> 3) << 1;
    let sb_cols = (bw + (1usize << sb_shift) - 1) >> sb_shift;
    let mut toplam = 0usize;
    for tr in 0..usize::from(hdr.tiling.rows) {
        for tc in 0..usize::from(hdr.tiling.cols) {
            let (n4, cn4) = karo_birimleri(
                hdr,
                sb_shift,
                sb_cols,
                tr,
                tc,
                ss_hor as usize,
                ss_ver as usize,
                has_chroma,
            );
            toplam = toplam.saturating_add(BantKapasitesi::karo(n4, cn4).bayt());
        }
    }
    toplam
}

impl<'a> Dec<'a> {
    /// Karonun bandının sabit kapasitesi (içerikten bağımsız).
    pub(super) fn bant_kapasitesi(&self, tile_row: usize, tile_col: usize) -> BantKapasitesi {
        let (n4, cn4) = karo_birimleri(
            self.hdr,
            self.sb_shift,
            (self.bw + self.sb_step - 1) >> self.sb_shift,
            tile_row,
            tile_col,
            self.ss_hor,
            self.ss_ver,
            self.has_chroma,
        );
        BantKapasitesi::karo(n4, cn4)
    }

    /// Geçiş 1: bloğun geri çatım girdisini banda yazar (tahmin/itx yok).
    pub(super) fn p1_kayit(&mut self, kind: u8, bs: u8, edge: u8, b: &Av1Block) -> Result<()> {
        let b_dim = &t::BLOCK_DIMENSIONS[usize::from(bs)];
        let bw4 = usize::from(b_dim[0]);
        let bh4 = usize::from(b_dim[1]);
        let (ss_hor, ss_ver) = (self.ss_hor, self.ss_ver);
        let has_chroma = self.has_chroma
            && (bw4 > ss_hor || self.bx & 1 != 0)
            && (bh4 > ss_ver || self.by & 1 != 0);
        let tl = self.tl_4x4_filter;
        let (bx, by) = (self.bx, self.by);
        let mut pal_off = u32::MAX;
        let pal = self.pal;
        let Some(tape) = self.tape.as_mut() else {
            return Err(Error::InvalidData("iki geçiş: bant yok"));
        };
        if kind == KIND_INTRA && (b.pal_sz[0] != 0 || (has_chroma && b.pal_sz[1] != 0)) {
            let n_y = if b.pal_sz[0] != 0 {
                (bw4 * 4) * (bh4 * 4) / 2
            } else {
                0
            };
            let n_uv = if has_chroma && b.pal_sz[1] != 0 {
                let cbw4 = (bw4 + ss_hor) >> ss_hor;
                let cbh4 = (bh4 + ss_ver) >> ss_ver;
                (cbw4 * 4) * (cbh4 * 4) / 2
            } else {
                0
            };
            let toplam = 48 + n_y + n_uv;
            if tape.sabit.is_some() {
                if tape.pal.capacity() - tape.pal.len() < toplam {
                    return Err(bellek_hatasi(toplam));
                }
            } else {
                tape.pal
                    .try_reserve(toplam)
                    .map_err(|_| bellek_hatasi(toplam))?;
            }
            pal_off = u32::try_from(tape.pal.len()).map_err(|_| bellek_hatasi(toplam))?;
            for plane in &pal {
                for c in plane {
                    tape.pal.extend_from_slice(&c.to_le_bytes());
                }
            }
            tape.pal.extend_from_slice(&self.scratch.pal_idx_y[..n_y]);
            tape.pal.extend_from_slice(&self.scratch.pal_idx_uv[..n_uv]);
        }
        if tape.sabit.is_some() {
            if tape.recs.len() >= tape.recs.capacity() {
                return Err(bellek_hatasi(core::mem::size_of::<BlkRec>()));
            }
        } else {
            tape.recs
                .try_reserve(1)
                .map_err(|_| bellek_hatasi(core::mem::size_of::<BlkRec>()))?;
        }
        tape.recs.push(BlkRec {
            bx: bx as u32,
            by: by as u32,
            bs,
            kind,
            edge,
            tl,
            pal_off,
            b: *b,
        });
        Ok(())
    }

    /// Geçiş 1: `cf` içindeki dekuantize katsayıları seyrek biçimde banda yazar ve `cf`'yi
    /// sıfırlar (geçiş 2'de itx sıfırlar; burada itx yok).
    fn tape_coef_yaz(&mut self, eob: i32, txtp: u8, tx: u8) -> Result<()> {
        let dim = &t::TXFM_DIMENSIONS[usize::from(tx)];
        let area = (usize::from(dim[0]) * 4).min(32) * (usize::from(dim[1]) * 4).min(32);
        let Some(tape) = self.tape.as_mut() else {
            return Err(Error::InvalidData("iki geçiş: bant yok"));
        };
        // 2B sınıfta (`TX_TYPE_CLASS == 0`) yazılabilecek en büyük `rc` eob'dan bellidir.
        #[cfg(feature = "std")]
        let area = if eob >= 0 && t::TX_TYPE_CLASS[usize::from(txtp).min(16)] == 0 {
            crate::decode::coef::scan_rc_siniri(tx, eob as usize).min(area)
        } else {
            area
        };
        // Sabit bantta tavan ayrılan kapasitedir (büyüme yok).
        let tavan = tape.sabit.map_or(BANT_KATSAYI_TAVANI, |k| k.coefs);
        coef_yaz_tavanli(
            &mut tape.coefs,
            &mut self.scratch.cf,
            area,
            eob,
            txtp,
            tavan,
        )
    }

    /// Geçiş 2: bir dönüşüm bloğunun katsayılarını banttan `cf`'ye yükler.
    /// `(eob, txtp)` döner.
    fn tape_coef_oku(&mut self) -> Result<(i32, u8)> {
        let Some(tape) = self.tape.as_mut() else {
            return Err(Error::InvalidData("iki geçiş: bant yok"));
        };
        coef_oku(&tape.coefs, &mut tape.rd, &mut self.scratch.cf)
            .ok_or(Error::InvalidData("iki geçiş: katsayı bandı tutarsız"))
    }

    /// Intra hızlı katsayı yolunun iki geçişli gövdesi (`decode_tx_coefs_fast` yerine).
    #[cold]
    #[inline(never)]
    pub(super) fn tx_coefs_fast_iki(
        &mut self,
        msac: &mut MsacContext<'_>,
        cdf: &mut CdfContext,
        ctx: &TxLoopCtx<'_>,
        dst_off: usize,
        bx: usize,
        by: usize,
    ) -> Result<()> {
        if self.pass == 2 {
            let (eob, txtp) = self.tape_coef_oku()?;
            return self.tx_itx_p2(ctx.plane, ctx.tx_size, eob, txtp, dst_off);
        }
        let bx4 = bx & 31;
        let by4 = by & 31;
        let ai = bx >> 5;
        let plane = ctx.plane;
        let chroma = plane != 0;
        let (ctw, cth, cbx4, cby4) = if chroma {
            (
                ctx.txw.min((self.bw - bx + self.ss_hor) >> self.ss_hor),
                ctx.txh.min((self.bh - by + self.ss_ver) >> self.ss_ver),
                chroma_ctx4(bx4, self.ss_hor),
                chroma_ctx4(by4, self.ss_ver),
            )
        } else {
            (
                ctx.txw.min(self.bw - bx),
                ctx.txh.min(self.bh - by),
                bx4,
                by4,
            )
        };
        let (a, l): (&[u8], &[u8]) = if chroma {
            let pl = plane - 1;
            (
                &self.blocks.above[self.above_base + ai].ccoef[pl][cbx4..],
                &self.blocks.left.ccoef[pl][cby4..],
            )
        } else {
            (
                &self.blocks.above[self.above_base + ai].lcoef[bx4..],
                &self.blocks.left.lcoef[by4..],
            )
        };
        let result = crate::decode::coef::decode_coefs(
            msac,
            cdf,
            &ctx.env,
            ctx.tx as u8,
            ctx.bs as u8,
            ctx.y_mode_nofilt as u8,
            ctx.uv_mode as u8,
            plane,
            a,
            l,
            &mut self.scratch.cf,
            &mut self.scratch.levels,
        );
        let res_ctx = result.res_ctx;
        if chroma {
            let pl = plane - 1;
            let above_idx = self.above_base + ai;
            fill_small(
                &mut self.blocks.above[above_idx].ccoef[pl],
                cbx4,
                ctw,
                res_ctx,
            );
            fill_small(&mut self.blocks.left.ccoef[pl], cby4, cth, res_ctx);
        } else {
            let above_idx = self.above_base + ai;
            fill_small(&mut self.blocks.above[above_idx].lcoef, bx4, ctw, res_ctx);
            fill_small(&mut self.blocks.left.lcoef, by4, cth, res_ctx);
        }
        self.tape_coef_yaz(result.eob, result.txtp, ctx.tx as u8)
    }

    /// Geçiş 1: inter yaprağın katsayılarını yazar (`decode_coefs` + bağlam sonrası).
    pub(super) fn leaf_p1_yaz(&mut self, eob: i32, txtp: u8, tx: u8) -> Result<()> {
        self.tape_coef_yaz(eob, txtp, tx)
    }

    /// Geçiş 2: inter yaprak — katsayılar banttan, itx yapılır.
    pub(super) fn leaf_p2(&mut self, plane: usize, tx: u8, dst_off: usize) -> Result<(i32, u8)> {
        let (eob, txtp) = self.tape_coef_oku()?;
        let Some(tx_size) = TxSize::from_index(usize::from(tx)) else {
            return Err(Error::InvalidData("geçersiz tx boyutu"));
        };
        self.tx_itx_p2(plane, tx_size, eob, txtp, dst_off)?;
        Ok((eob, txtp))
    }

    /// Geçiş 2: `cf` yüklüyse itx uygular.
    fn tx_itx_p2(
        &mut self,
        plane: usize,
        tx_size: TxSize,
        eob: i32,
        txtp: u8,
        dst_off: usize,
    ) -> Result<()> {
        if eob < 0 {
            return Ok(());
        }
        let Some(tx_type) = TxType::from_index(usize::from(txtp)) else {
            return Err(Error::InvalidData("geçersiz tx türü"));
        };
        let itx = self.bdsp.itx().itxfm_add[tx_size.index()][tx_type.index()];
        let stride = self.pic.stride[plane];
        let dst = &mut self.pic.data[plane];
        itx(
            &mut dst[dst_off..],
            stride,
            &mut self.scratch.cf,
            eob as usize,
            tx_size,
            tx_type,
            self.bd,
        );
        Ok(())
    }

    /// Geçiş 1: intra bloğun katsayı gezintisi (dav1d `read_coef_blocks`). `recon_b_intra`
    /// ile aynı parça/dönüşüm sırasıyla `decode_coefs` çağırır ama piksele dokunmaz.
    pub(super) fn intra_katsayi_p1(
        &mut self,
        msac: &mut MsacContext<'_>,
        cdf: &mut CdfContext,
        bs: u8,
        b: &Av1Block,
    ) -> Result<()> {
        let b_dim = &t::BLOCK_DIMENSIONS[usize::from(bs)];
        let bw4 = usize::from(b_dim[0]);
        let bh4 = usize::from(b_dim[1]);
        let bx0 = self.bx;
        let by0 = self.by;
        let bx4 = bx0 & 31;
        let by4 = by0 & 31;
        let ai = bx0 >> 5;
        let w4 = bw4.min(self.bw - bx0);
        let h4 = bh4.min(self.bh - by0);
        let ss_hor = self.ss_hor;
        let ss_ver = self.ss_ver;
        let cw4 = (w4 + ss_hor) >> ss_hor;
        let ch4 = (h4 + ss_ver) >> ss_ver;
        let has_chroma =
            self.has_chroma && (bw4 > ss_hor || bx0 & 1 != 0) && (bh4 > ss_ver || by0 & 1 != 0);
        if b.skip {
            let above_idx = self.above_base + ai;
            fill_small(&mut self.blocks.above[above_idx].lcoef, bx4, w4, 0x40);
            fill_small(&mut self.blocks.left.lcoef, by4, h4, 0x40);
            if has_chroma {
                let cbx4 = bx4 >> ss_hor;
                let cby4 = by4 >> ss_ver;
                for pl in 0..2 {
                    fill_small(&mut self.blocks.above[above_idx].ccoef[pl], cbx4, cw4, 0x40);
                    fill_small(&mut self.blocks.left.ccoef[pl], cby4, ch4, 0x40);
                }
            }
            return Ok(());
        }
        let t_dim = t::TXFM_DIMENSIONS[usize::from(b.tx)];
        let uv_t_dim = t::TXFM_DIMENSIONS[usize::from(b.uvtx)];
        let (txw, txh) = (usize::from(t_dim[0]), usize::from(t_dim[1]));
        let (uv_txw, uv_txh) = (usize::from(uv_t_dim[0]), usize::from(uv_t_dim[1]));
        let bd = self.bd;
        let seg_id = usize::from(b.seg_id);
        let dq_seg = self.dq[seg_id];
        let y_mode_nofilt = if b.y_mode == FILTER_PRED {
            t::FILTER_MODE_TO_Y_MODE[b.y_angle.clamp(0, 4) as usize]
        } else {
            b.y_mode
        };
        let tx_size_y = TxSize::from_index(usize::from(b.tx))
            .ok_or(Error::InvalidData("geçersiz tx boyutu"))?;
        let tx_size_uv = if has_chroma {
            TxSize::from_index(usize::from(b.uvtx))
                .ok_or(Error::InvalidData("geçersiz tx boyutu"))?
        } else {
            TxSize::Tx4x4
        };
        let env_base = CoefEnv {
            lossless: self.hdr.segmentation.lossless[seg_id],
            reduced_txtp: self.hdr.reduced_txtp_set,
            seg_qidx: self.hdr.segmentation.qidx[seg_id],
            bit_depth: bd,
            ss_ver: ss_ver != 0,
            ss_hor: ss_hor != 0,
            dq: &dq_seg,
            qm: if self.hdr.quant.qm {
                Some(crate::decode::coef::QmSel {
                    level: self.hdr.quant.qm_y,
                    class: 0,
                    tx: b.tx,
                })
            } else {
                None
            },
            inter: !b.intra,
            txtp_hint: 0,
        };
        let tx_ctx_y = TxLoopCtx {
            env: env_base,
            tx_size: tx_size_y,
            bs: u32::from(bs),
            y_mode_nofilt: u32::from(y_mode_nofilt),
            uv_mode: u32::from(b.uv_mode),
            plane: 0,
            tx: u32::from(b.tx),
            txw,
            txh,
        };
        let mut init_y = 0usize;
        while init_y < h4 {
            let sub_h4 = h4.min(init_y + 16);
            let sub_ch4 = ch4.min((init_y + 16) >> ss_ver);
            let mut init_x = 0usize;
            while init_x < w4 {
                let sub_w4 = w4.min(init_x + 16);
                let mut y = init_y;
                while y < sub_h4 {
                    let mut x = init_x;
                    while x < sub_w4 {
                        self.tx_coefs_fast_iki(msac, cdf, &tx_ctx_y, 0, bx0 + x, by0 + y)?;
                        x += txw;
                    }
                    y += txh;
                }
                if has_chroma {
                    let sub_cw4 = cw4.min((init_x + 16) >> ss_hor);
                    for pl in 0..2 {
                        let tx_ctx_uv = TxLoopCtx {
                            env: CoefEnv {
                                qm: if self.hdr.quant.qm {
                                    Some(crate::decode::coef::QmSel {
                                        level: if pl == 0 {
                                            self.hdr.quant.qm_u
                                        } else {
                                            self.hdr.quant.qm_v
                                        },
                                        class: 1,
                                        tx: b.uvtx,
                                    })
                                } else {
                                    None
                                },
                                ..env_base
                            },
                            tx_size: tx_size_uv,
                            bs: u32::from(bs),
                            y_mode_nofilt: u32::from(y_mode_nofilt),
                            uv_mode: u32::from(b.uv_mode),
                            plane: 1 + pl,
                            tx: u32::from(b.uvtx),
                            txw: uv_txw,
                            txh: uv_txh,
                        };
                        let mut y = init_y >> ss_ver;
                        while y < sub_ch4 {
                            let mut x = init_x >> ss_hor;
                            while x < sub_cw4 {
                                self.tx_coefs_fast_iki(
                                    msac,
                                    cdf,
                                    &tx_ctx_uv,
                                    0,
                                    bx0 + (x << ss_hor),
                                    by0 + (y << ss_ver),
                                )?;
                                x += uv_txw;
                            }
                            y += uv_txh;
                        }
                    }
                }
                init_x += 16;
            }
            init_y += 16;
        }
        Ok(())
    }

    /// Geçiş 2'de intra blok için palet durumunu banttan geri yükler.
    fn p2_pal_yukle(&mut self, rec: &BlkRec) -> Result<()> {
        if rec.pal_off == u32::MAX {
            return Ok(());
        }
        let bozuk = || Error::InvalidData("iki geçiş: palet bandı tutarsız");
        let b = &rec.b;
        let b_dim = &t::BLOCK_DIMENSIONS[usize::from(rec.bs)];
        let (bw4, bh4) = (usize::from(b_dim[0]), usize::from(b_dim[1]));
        let (ss_hor, ss_ver) = (self.ss_hor, self.ss_ver);
        let has_chroma = self.has_chroma
            && (bw4 > ss_hor || self.bx & 1 != 0)
            && (bh4 > ss_ver || self.by & 1 != 0);
        let n_y = if b.pal_sz[0] != 0 {
            (bw4 * 4) * (bh4 * 4) / 2
        } else {
            0
        };
        let n_uv = if has_chroma && b.pal_sz[1] != 0 {
            let cbw4 = (bw4 + ss_hor) >> ss_hor;
            let cbh4 = (bh4 + ss_ver) >> ss_ver;
            (cbw4 * 4) * (cbh4 * 4) / 2
        } else {
            0
        };
        let Some(tape) = self.tape.as_ref() else {
            return Err(bozuk());
        };
        let off = rec.pal_off as usize;
        let src = tape.pal.get(off..off + 48 + n_y + n_uv).ok_or_else(bozuk)?;
        for (pl, renkler) in self.pal.iter_mut().enumerate() {
            for (c, renk) in renkler.iter_mut().enumerate() {
                let i = (pl * 8 + c) * 2;
                *renk = u16::from_le_bytes([src[i], src[i + 1]]);
            }
        }
        self.scratch.pal_idx_y[..n_y].copy_from_slice(&src[48..48 + n_y]);
        self.scratch.pal_idx_uv[..n_uv].copy_from_slice(&src[48 + n_y..48 + n_y + n_uv]);
        Ok(())
    }

    /// Geçiş 2'de tahminin okuduğu komşu bağlamını günceller (dav1d `decode_b` geçiş 2 dalı).
    fn p2_baglam(&mut self, rec: &BlkRec) {
        let b = &rec.b;
        let bs = rec.bs;
        let b_dim = &t::BLOCK_DIMENSIONS[usize::from(bs)];
        let (bw4, bh4) = (usize::from(b_dim[0]), usize::from(b_dim[1]));
        let bx4 = self.bx & 31;
        let by4 = self.by & 31;
        let ai = self.above_base + (self.bx >> 5);
        let (ss_hor, ss_ver) = (self.ss_hor, self.ss_ver);
        let has_chroma = self.has_chroma
            && (bw4 > ss_hor || self.bx & 1 != 0)
            && (bh4 > ss_ver || self.by & 1 != 0);
        let (cbx4, cby4) = (bx4 >> ss_hor, by4 >> ss_ver);
        let (cbw4, cbh4) = ((bw4 + ss_hor) >> ss_hor, (bh4 + ss_ver) >> ss_ver);
        let (nw, nh) = (1usize << b_dim[2], 1usize << b_dim[3]);
        match rec.kind {
            KIND_INTRA => {
                let y_mode_nofilt = if b.y_mode == FILTER_PRED {
                    DC_PRED
                } else {
                    b.y_mode
                };
                let a = &mut self.blocks.above[ai];
                fill_small(&mut a.mode, bx4, nw, y_mode_nofilt);
                fill_small(&mut a.intra, bx4, nw, 1);
                let l = &mut self.blocks.left;
                fill_small(&mut l.mode, by4, nh, y_mode_nofilt);
                fill_small(&mut l.intra, by4, nh, 1);
                if has_chroma {
                    fill_small(&mut self.blocks.above[ai].uvmode, cbx4, cbw4, b.uv_mode);
                    fill_small(&mut self.blocks.left.uvmode, cby4, cbh4, b.uv_mode);
                }
            }
            KIND_INTER => {
                let a = &mut self.blocks.above[ai];
                fill_small(&mut a.filter[0], bx4, nw, b.filter[0]);
                fill_small(&mut a.filter[1], bx4, nw, b.filter[1]);
                fill_small(&mut a.intra, bx4, nw, 0);
                let l = &mut self.blocks.left;
                fill_small(&mut l.filter[0], by4, nh, b.filter[0]);
                fill_small(&mut l.filter[1], by4, nh, b.filter[1]);
                fill_small(&mut l.intra, by4, nh, 0);
                if has_chroma {
                    fill_small(&mut self.blocks.above[ai].uvmode, cbx4, cbw4, DC_PRED);
                    fill_small(&mut self.blocks.left.uvmode, cby4, cbh4, DC_PRED);
                }
            }
            _ => {
                let a = &mut self.blocks.above[ai];
                fill_small(&mut a.mode, bx4, nw, DC_PRED);
                fill_small(&mut a.intra, bx4, nw, 0);
                let l = &mut self.blocks.left;
                fill_small(&mut l.mode, by4, nh, DC_PRED);
                fill_small(&mut l.intra, by4, nh, 0);
                if has_chroma {
                    fill_small(&mut self.blocks.above[ai].uvmode, cbx4, cbw4, DC_PRED);
                    fill_small(&mut self.blocks.left.uvmode, cby4, cbh4, DC_PRED);
                }
            }
        }
    }

    /// Geçiş 2, satır satır (D1): karo sınırlarını kurar; `ilk` ise blok bağlamları karo başı
    /// durumuna sıfırlanır.
    #[cfg(all(feature = "std", not(target_arch = "wasm32")))]
    pub(super) fn p2_karo_kur(&mut self, tile_row: usize, tile_col: usize, ilk: bool) {
        let row_start_sb = usize::from(self.hdr.tiling.row_start_sb[tile_row]);
        let row_end_sb = usize::from(self.hdr.tiling.row_start_sb[tile_row + 1])
            .min((self.bh + self.sb_step - 1) >> self.sb_shift);
        self.col_start = usize::from(self.hdr.tiling.col_start_sb[tile_col]) << self.sb_shift;
        self.col_end =
            (usize::from(self.hdr.tiling.col_start_sb[tile_col + 1]) << self.sb_shift).min(self.bw);
        self.above_base = if self.blocks.above.len() <= self.sb128w {
            0
        } else {
            tile_row * self.sb128w
        };
        self.row_start = row_start_sb << self.sb_shift;
        self.row_end = (row_end_sb << self.sb_shift).min(self.bh);
        if ilk {
            let keyframe = matches!(self.hdr.frame_type, FrameType::Key | FrameType::Intra);
            let lo = self.above_base + (self.col_start >> 5);
            let hi = self.above_base + self.col_end.div_ceil(32);
            self.blocks.reset_for_tile(lo, hi, keyframe);
        }
    }

    /// Geçiş 2, satır satır (D1): bandın SB satırı `sby` kayıtlarını oynatır (tahmin + dönüşüm).
    /// Bant imleçleri (`ri`, `rd`) satırlar arasında sürer.
    #[cfg(all(feature = "std", not(target_arch = "wasm32")))]
    pub(super) fn p2_satiri(&mut self, sby: usize, cdf: &mut CdfContext) -> Result<()> {
        let keyframe = matches!(self.hdr.frame_type, FrameType::Key | FrameType::Intra);
        let n = match self.tape.as_ref() {
            Some(t) => t.recs.len(),
            None => return Err(Error::InvalidData("iki geçiş: bant yok")),
        };
        let isa = self.dsp.msac_isa();
        let mut msac = MsacContext::init_with_isa(&[], true, isa);
        reset_context(&mut self.blocks.left, keyframe);
        self.blocks.left_pal = [[[0u16; 8]; 3]; 32];
        self.blocks.left_pal_uv_sz = [0u8; 32];
        while let Some(rec) = self
            .tape
            .as_ref()
            .and_then(|t| (t.ri < n).then(|| t.recs[t.ri]))
        {
            if rec.by as usize >> self.sb_shift != sby {
                break;
            }
            self.bx = rec.bx as usize;
            self.by = rec.by as usize;
            self.tl_4x4_filter = rec.tl;
            self.p2_blok(&rec, &mut msac, cdf)?;
            self.p2_baglam(&rec);
            if let Some(t) = self.tape.as_mut() {
                t.ri += 1;
            }
        }
        Ok(())
    }

    /// Ayrıştırma bandını al/ver (D1 görevleri Dec'ler arasında taşır).
    #[cfg(all(feature = "std", not(target_arch = "wasm32")))]
    pub(super) fn p1_band_ver(&mut self, tape: Option<TileTape>, pass: u8) {
        self.tape = tape;
        self.pass = pass;
    }

    /// Bandı geri alır ve tek geçişli kipe döner.
    #[cfg(all(feature = "std", not(target_arch = "wasm32")))]
    pub(super) fn p1_band_al(&mut self) -> Option<TileTape> {
        self.pass = 0;
        self.tape.take()
    }

    /// Ön geçiş (M4-E): yalnız ayrıştırma; bant satır sonunda atılır (piksele dokunulmaz).
    #[cfg(all(feature = "std", not(target_arch = "wasm32")))]
    pub(super) fn on_gecis_baslat(&mut self) {
        self.tape = Some(TileTape::new());
        self.pass = 1;
    }

    /// Ön geçiş satırı bitti: bant atılır, tek geçişli kipe dönülür.
    #[cfg(all(feature = "std", not(target_arch = "wasm32")))]
    pub(super) fn on_gecis_bitir(&mut self) {
        self.pass = 0;
        self.tape = None;
    }

    /// Karo çözümü, iki geçişli: geçiş 1 (`decode_tile`, piksel yok) ardından geçiş 2.
    ///
    /// `p1_bitti`, geçiş 1'in başarıyla bittiği anda (CDF ve karo bağlamları kesinleşti; geçiş 2
    /// başlamadan) çağrılır.
    pub(super) fn decode_tile_iki_gecis(
        &mut self,
        tile_row: usize,
        tile_col: usize,
        data: &[u8],
        cdf: &mut CdfContext,
        p1_bitti: Option<&mut P1Kancasi<'_>>,
    ) -> Result<()> {
        self.decode_tile_p1(tile_row, tile_col, data, cdf, p1_bitti)?;
        self.decode_tile_p2(tile_row, tile_col, cdf, None)
    }

    /// Geçiş 1: ayrıştırma. Bant `self.tape`te kalır; geçiş 2 (`decode_tile_p2`) başka bir görevde,
    /// başka bir `Dec` ile bantı devralarak çalışabilir (M4c2).
    // Satır dışı: üç çağrı yerinde (klasik, ayrık geçiş 1, ayrık geçiş 2) satır içine alınan
    // karo çözümü, karo kapanışını ve sıcak çözüm kodunu yeniden düzenleyip ayrık dışı karelerde
    // duvar süresini %2-3 artırıyordu (M4-R); tek kopya eski düzeni korur.
    #[inline(never)]
    pub(super) fn decode_tile_p1(
        &mut self,
        tile_row: usize,
        tile_col: usize,
        data: &[u8],
        cdf: &mut CdfContext,
        p1_bitti: Option<&mut P1Kancasi<'_>>,
    ) -> Result<()> {
        IKI_GECIS_KARO.fetch_add(1, core::sync::atomic::Ordering::Relaxed);
        self.tape = Some(TileTape::sabit(
            self.bant_kapasitesi(tile_row, tile_col),
            self.bant_asiri,
        )?);
        self.pass = 1;
        let t0 = crate::decode::zaman::simdi();
        let r1 = self.decode_tile(tile_row, tile_col, data, cdf, None);
        self.pass = 0;
        r1?;
        crate::decode::zaman::bekleme("p1", 0, (tile_row * 16 + tile_col) as u64, t0);
        if let Some(kanca) = p1_bitti {
            kanca(cdf)?;
        }
        Ok(())
    }

    /// Geçiş 2: bantın kayıtlarını oynatır (tahmin + dönüşüm); bant bitince bırakılır.
    #[inline(never)]
    pub(super) fn decode_tile_p2(
        &mut self,
        tile_row: usize,
        tile_col: usize,
        cdf: &mut CdfContext,
        kanca: Option<&mut P2Kancasi<'_>>,
    ) -> Result<()> {
        let t1 = crate::decode::zaman::simdi();
        self.pass = 2;
        let r2 = self.recon_tile_p2(tile_row, cdf, kanca);
        self.pass = 0;
        crate::decode::zaman::bekleme("p2", 0, (tile_row * 16 + tile_col) as u64, t1);
        // Bant karo bitince bırakılır (bir sonraki karo/kare yeniden tahsis eder).
        if let Some(tape) = self.tape.take() {
            BANT_ENCOK_BAYT.fetch_max(tape.kullanilan(), core::sync::atomic::Ordering::Relaxed);
            BANT_KAPASITE_ENCOK.fetch_max(tape.bayt(), core::sync::atomic::Ordering::Relaxed);
            crate::decode::zaman::olay(
                "bant_bayt",
                tile_row as u64 * 16 + tile_col as u64,
                tape.bayt() as u64,
            );
        }
        r2
    }

    /// Geçiş 2: karonun kayıtlarını çözüm sırasıyla yeniden oynatır.
    fn recon_tile_p2(
        &mut self,
        tile_row: usize,
        cdf: &mut CdfContext,
        mut kanca: Option<&mut P2Kancasi<'_>>,
    ) -> Result<()> {
        let _ = tile_row;
        let keyframe = matches!(self.hdr.frame_type, FrameType::Key | FrameType::Intra);
        // Karo başında bağlamlar (geçiş 1 sonunda kirli) yeniden kurulur.
        let lo = self.above_base + (self.col_start >> 5);
        let hi = self.above_base + self.col_end.div_ceil(32);
        self.blocks.reset_for_tile(lo, hi, keyframe);
        let n = match self.tape.as_mut() {
            Some(tape) => {
                tape.rd = 0;
                tape.recs.len()
            }
            None => return Err(Error::InvalidData("iki geçiş: bant yok")),
        };
        let isa = self.dsp.msac_isa();
        let mut msac = MsacContext::init_with_isa(&[], true, isa);
        let mut cur_sby = usize::MAX;
        let mut sonuc = Ok(());
        for i in 0..n {
            let Some(rec) = self.tape.as_ref().map(|t| t.recs[i]) else {
                break;
            };
            let sby = rec.by as usize >> self.sb_shift;
            if sby != cur_sby {
                if cur_sby != usize::MAX
                    && let Some(k) = kanca.as_mut()
                    && let Err(e) = k(&self.pic, cur_sby)
                {
                    sonuc = Err(e);
                    break;
                }
                cur_sby = sby;
                reset_context(&mut self.blocks.left, keyframe);
                self.blocks.left_pal = [[[0u16; 8]; 3]; 32];
                self.blocks.left_pal_uv_sz = [0u8; 32];
            }
            self.bx = rec.bx as usize;
            self.by = rec.by as usize;
            self.tl_4x4_filter = rec.tl;
            if let Err(e) = self.p2_blok(&rec, &mut msac, cdf) {
                sonuc = Err(e);
                break;
            }
            self.p2_baglam(&rec);
        }
        if sonuc.is_ok()
            && cur_sby != usize::MAX
            && let Some(k) = kanca.as_mut()
        {
            sonuc = k(&self.pic, cur_sby);
        }
        sonuc
    }

    fn p2_blok(
        &mut self,
        rec: &BlkRec,
        msac: &mut MsacContext<'_>,
        cdf: &mut CdfContext,
    ) -> Result<()> {
        let mut b = rec.b;
        match rec.kind {
            KIND_INTRA => {
                self.p2_pal_yukle(rec)?;
                self.recon_b_intra(msac, cdf, rec.bs, rec.edge, &b)
            }
            KIND_INTER => self.recon_b_inter_real(msac, cdf, rec.bs, &b),
            _ => {
                let mv = b.mv[0];
                self.recon_b_inter_intrabc(msac, cdf, rec.bs, &mut b, mv)
            }
        }
    }
}

/// Karo bandının görülen en büyük sabit kapasitesi (bayt; tanılama).
pub(crate) static BANT_KAPASITE_ENCOK: core::sync::atomic::AtomicUsize =
    core::sync::atomic::AtomicUsize::new(0);

/// Karo bandının görülen en büyük kullanılan ayak izi (bayt; tanılama).
pub(crate) static BANT_ENCOK_BAYT: core::sync::atomic::AtomicUsize =
    core::sync::atomic::AtomicUsize::new(0);

/// İki geçişli çözüm kipi (`AV1OXIDE_M4_IKIGECIS`: `0` kapalı, `1` her yolda zorla, aksi
/// hâlde otomatik = çok karolu + kare paralelliği).
#[derive(Clone, Copy, PartialEq, Eq)]
#[cfg_attr(not(feature = "std"), allow(dead_code))]
pub(crate) enum Kip {
    Kapali,
    Zorla,
    Otomatik,
}

#[cfg(feature = "std")]
pub(crate) fn kip() -> Kip {
    use std::sync::OnceLock;
    static K: OnceLock<Kip> = OnceLock::new();
    match KIP_ZORLA.load(core::sync::atomic::Ordering::Relaxed) {
        0 => return Kip::Kapali,
        1 => return Kip::Zorla,
        2 => return Kip::Otomatik,
        _ => {}
    }
    *K.get_or_init(|| match std::env::var("AV1OXIDE_M4_IKIGECIS").as_deref() {
        Ok("0") => Kip::Kapali,
        Ok("1") => Kip::Zorla,
        _ => Kip::Otomatik,
    })
}

#[cfg(not(feature = "std"))]
pub(crate) fn kip() -> Kip {
    Kip::Kapali
}

/// Ayrık iki geçiş kipi (M4c2: geçiş 1 ve geçiş 2 ayrı görev fazları, tmvs/segmap geçiş 1
/// sonunda yayınlanır): `0` kapalı, `1` her iki geçişli karede, `2` otomatik (ayrıştırma ağır
/// kareler: bkz. [`ayrik_otomatik_uygun`]). Ortam: `AV1OXIDE_M4_AYRIK=0|1`; test için [`AYRIK_ZORLA`].
#[cfg(feature = "std")]
#[cfg_attr(
    not(all(feature = "std", not(target_arch = "wasm32"))),
    allow(dead_code)
)]
pub(crate) fn ayrik_kip() -> u8 {
    use std::sync::OnceLock;
    static A: OnceLock<u8> = OnceLock::new();
    if let k @ 0..=2 = AYRIK_ZORLA.load(core::sync::atomic::Ordering::Relaxed) {
        return k;
    }
    *A.get_or_init(|| match std::env::var("AV1OXIDE_M4_AYRIK").as_deref() {
        Ok("0") => 0,
        Ok("1") => 1,
        _ => 2,
    })
}

#[cfg(not(feature = "std"))]
#[cfg_attr(
    not(all(feature = "std", not(target_arch = "wasm32"))),
    allow(dead_code)
)]
pub(crate) fn ayrik_kip() -> u8 {
    0
}

/// Otomatik kip ölçütü. Ölçüm (jellyfin/itec/sepe 8K): ayrık kip geçiş 1 süresi kare periyodunu
/// belirlediğinde kazandırır (sepe, 360-450 KB/kare); geçiş 2 + süzgeç kuyruğu belirleyiciyse
/// (jellyfin 104-167 KB, itec 10 KB) geçiş 2'nin önceki karenin kuyruğuyla örtüşmesi kaybolduğundan
/// kaybettirir. Ayrıştırma işi sıkıştırılmış veri boyuyla orantılı: kare başına >= piksel/128 bayt.
#[cfg_attr(
    not(all(feature = "std", not(target_arch = "wasm32"))),
    allow(dead_code)
)]
pub(crate) fn ayrik_otomatik_uygun(sikistirilmis_bayt: usize, piksel: usize) -> bool {
    sikistirilmis_bayt >= piksel / 128
}

/// Test/tanılama: ayrık kipi ortamdan bağımsız zorlar (`0` kapalı, `1` açık, `2` otomatik, `255` ortam).
#[cfg_attr(not(feature = "std"), allow(dead_code))]
pub(crate) static AYRIK_ZORLA: core::sync::atomic::AtomicU8 =
    core::sync::atomic::AtomicU8::new(255);

/// Geçiş 2 başlamadan önce referansların tamamlanmasını bekle (`AV1OXIDE_M4_P2BEKLE=0` kapatır;
/// kapalıyken geçiş 2 hemen başlar ve MC okumasında işçiyi tutarak bekler).
#[cfg(feature = "std")]
#[cfg_attr(
    not(all(feature = "std", not(target_arch = "wasm32"))),
    allow(dead_code)
)]
pub(crate) fn p2_onbekle() -> bool {
    use std::sync::OnceLock;
    static A: OnceLock<bool> = OnceLock::new();
    *A.get_or_init(|| !matches!(std::env::var("AV1OXIDE_M4_P2BEKLE").as_deref(), Ok("0")))
}

#[cfg(not(feature = "std"))]
#[cfg_attr(
    not(all(feature = "std", not(target_arch = "wasm32"))),
    allow(dead_code)
)]
pub(crate) fn p2_onbekle() -> bool {
    true
}

/// Ayrık kipte çözülen kare sayısı (test/tanılama).
pub(crate) static AYRIK_KARE: core::sync::atomic::AtomicUsize =
    core::sync::atomic::AtomicUsize::new(0);

/// Karo başına iki geçişli çözülen karo sayısı (test/tanılama).
pub(crate) static IKI_GECIS_KARO: core::sync::atomic::AtomicUsize =
    core::sync::atomic::AtomicUsize::new(0);

/// Test/tanılama: kipi ortam değişkeninden bağımsız zorlar (`0` kapalı, `1` zorla, `2` otomatik,
/// `255` zorlama yok = ortam).
#[cfg_attr(not(feature = "std"), allow(dead_code))]
pub(crate) static KIP_ZORLA: core::sync::atomic::AtomicU8 = core::sync::atomic::AtomicU8::new(255);

#[cfg(test)]
mod testler {
    use super::*;

    fn rastgele(durum: &mut u64) -> u64 {
        *durum ^= *durum << 13;
        *durum ^= *durum >> 7;
        *durum ^= *durum << 17;
        *durum
    }

    #[test]
    fn bant_gidis_donus_seyrek_ve_yogun_bloklar() {
        let mut d = 0x1234_5678_9abc_def1u64;
        let mut coefs = Vec::new();
        let mut beklenen: Vec<(i32, u8, Vec<i32>)> = Vec::new();
        for _ in 0..500 {
            let area = [16usize, 64, 256, 1024][(rastgele(&mut d) % 4) as usize];
            let eob = (rastgele(&mut d) % (area as u64 + 1)) as i32 - 1;
            let txtp = (rastgele(&mut d) % 17) as u8;
            let mut cf = vec![0i32; 1024];
            if eob >= 0 {
                let n = rastgele(&mut d) % (area as u64 + 1);
                for _ in 0..n {
                    let rc = (rastgele(&mut d) % area as u64) as usize;
                    let v = (rastgele(&mut d) % 2001) as i32 - 1000;
                    cf[rc] = v;
                }
            }
            let kopya = cf.clone();
            coef_yaz(&mut coefs, &mut cf, area, eob, txtp).unwrap();
            assert!(cf.iter().all(|&v| v == 0), "yazım cf'yi sıfırlamalı");
            beklenen.push((eob, txtp, kopya));
        }
        let mut rd = 0;
        for (eob, txtp, kopya) in &beklenen {
            let mut cf = vec![0i32; 1024];
            let (e, t) = coef_oku(&coefs, &mut rd, &mut cf).unwrap();
            assert_eq!((e, t), (*eob, *txtp));
            if *eob >= 0 {
                assert_eq!(&cf, kopya);
            } else {
                assert!(cf.iter().all(|&v| v == 0));
            }
        }
        assert_eq!(rd, coefs.len());
    }

    #[test]
    fn kayit_boyutu_sinirli() {
        // Blok başına kayıt (bellek bütçesi: kare başına blok sayısı x bu boyut).
        let n = core::mem::size_of::<BlkRec>();
        assert!(n <= 160, "BlkRec büyüdü: {n}");
    }

    #[test]
    fn bant_tutarsizligi_hata_verir() {
        let mut cf = vec![0i32; 16];
        let mut rd = 0;
        assert!(coef_oku(&[], &mut rd, &mut cf).is_none());
        // eob = 3 (hdr = 4), n = 2 ama yalnız bir çift var.
        let mut rd = 0;
        assert!(coef_oku(&[4, 2, 1, 7], &mut rd, &mut cf).is_none());
        // rc cf'nin dışında.
        let mut rd = 0;
        assert!(coef_oku(&[4, 1, 99, 7], &mut rd, &mut cf).is_none());
        // n taşması.
        let mut rd = 0;
        assert!(coef_oku(&[4, i32::MAX, 1, 7], &mut rd, &mut cf).is_none());
    }

    #[test]
    fn sabit_bant_kapasitesi_en_kotu_durumu_kapsar() {
        // 64x64 SB'li 128x64 karo (2 SB): n4 = 32 * 16 = 512 birim; 4:2:0 kroma 128 birim.
        let kap = BantKapasitesi::karo(512, 128);
        assert_eq!(kap.recs, 512);
        // En kötü durum: bütün luma 4x4 dönüşüm blokları (512 x (2 + 2 x 16)) ve iki kroma
        // düzleminin 4x4 blokları (256 x (2 + 2 x 16)) yoğun.
        let en_kotu = 512 * (2 + 2 * 16) + 256 * (2 + 2 * 16);
        assert!(kap.coefs >= en_kotu, "{} < {en_kotu}", kap.coefs);
        // Tek 64x64 luma dönüşümü (32x32 kodlanır) 2 + 2 x 1024 kelime yazar; 4096 luma pikseli
        // 256 birimdir, kapasite bunu karşılar.
        assert!(kap.coefs >= 2 + 2 * 1024);
        // En kötü palet: 8x8 bloklar (128 blok): 48 + 32 (luma) + 8 (kroma) bayt.
        assert!(kap.pal >= 128 * (48 + 32 + 8));
        assert!(kap.bayt() > 0);
        let mono = BantKapasitesi::karo(512, 0);
        assert!(mono.coefs < kap.coefs && mono.pal < kap.pal);
    }

    #[test]
    #[cfg(all(target_os = "linux", target_env = "gnu", target_pointer_width = "64"))]
    fn sabit_bant_tamponlari_mmap_asiri_sanal_kapasite_ayirir() {
        // Küçük sözleşme bile >= 33 MiB sanal kapasite alır (glibc mmap eşiği yükselmesin); içerik
        // sınırı sözleşmeden gelir (aşağıdaki test) ve kullanılan bayt yalnız yazılanlardır.
        let kap = BantKapasitesi {
            recs: 2,
            coefs: 36,
            pal: 8,
        };
        let t = TileTape::sabit(kap, true).unwrap();
        assert!(t.recs.capacity() * core::mem::size_of::<BlkRec>() >= MMAP_ASIRI_BAYT);
        assert!(t.coefs.capacity() * 4 >= MMAP_ASIRI_BAYT);
        assert!(t.pal.capacity() >= MMAP_ASIRI_BAYT);
        assert_eq!(t.kullanilan(), 0);
        assert_eq!(t.bayt(), kap.bayt());
        // Sözleşmeden büyük kapasite zaten büyükse küçültülmez.
        assert_eq!(asiri_kapasite(usize::MAX / 8, 4, true), usize::MAX / 8);
        assert_eq!(asiri_kapasite(10, 4, true), MMAP_ASIRI_BAYT / 4);
        assert_eq!(asiri_kapasite(10, 0, true), MMAP_ASIRI_BAYT);
    }

    #[test]
    #[cfg(all(feature = "std", target_os = "linux"))]
    fn adres_alani_siniri_varsa_asiri_kapasite_izni_yok() {
        let sinirsiz = "Limit                     Soft Limit           Hard Limit           Units     \nMax cpu time              unlimited            unlimited            seconds   \nMax address space         unlimited            unlimited            bytes     \n";
        let sinirli = sinirsiz.replace(
            "Max address space         unlimited            unlimited",
            "Max address space         5530624000           unlimited",
        );
        assert_eq!(adres_alani_sinirsiz(sinirsiz), Some(true));
        assert_eq!(adres_alani_sinirsiz(&sinirli), Some(false));
        assert_eq!(adres_alani_sinirsiz(""), None);
        // Bozuk / eksik metin: sınırlı sanılmaz (None -> sınırsız sayılır, D1 açık kalır).
        assert_eq!(adres_alani_sinirsiz("Max address space"), None);
        assert_eq!(adres_alani_sinirsiz("Max address space   garip   x"), None);
        assert_eq!(
            adres_alani_sinirsiz("Max cpu time unlimited unlimited"),
            None
        );
        assert_eq!(adres_alani_sinirsiz("Max address space -5 unlimited"), None);
        assert_eq!(
            adres_alani_sinirsiz("Max address space         4096         4096"),
            Some(false)
        );
    }

    #[test]
    fn sabit_bant_bellek_siniri_varken_asiri_kapasite_yok() {
        // `asiri == false` (allocation_limit): kapasite sözleşme boyunu aşmaz (bütçe sapması yok).
        assert_eq!(asiri_kapasite(10, 4, false), 10);
        let kap = BantKapasitesi {
            recs: 2,
            coefs: 36,
            pal: 8,
        };
        let t = TileTape::sabit(kap, false).unwrap();
        assert!(t.recs.capacity() * core::mem::size_of::<BlkRec>() < (1 << 20));
        assert!(t.coefs.capacity() * 4 < (1 << 20));
        assert!(t.pal.capacity() < (1 << 20));
    }

    #[test]
    fn ayir_asiri_buyuk_istek_basarisizsa_sozlesme_boyuna_duser() {
        let mut v: Vec<u8> = Vec::new();
        // isize::MAX üstü istek (try_reserve_exact CapacityOverflow verir) -> panik yok, n kadar ayrılır.
        ayir_asiri(&mut v, 16, usize::MAX).unwrap();
        assert!(
            v.capacity() >= 16 && v.capacity() < (1 << 20),
            "kap={}",
            v.capacity()
        );
    }

    #[test]
    fn sabit_bant_buyumez_ve_asimda_hata_verir() {
        let kap = BantKapasitesi {
            recs: 2,
            coefs: 36,
            pal: 8,
        };
        let mut t = TileTape::sabit(kap, false).unwrap();
        let (r0, c0, p0) = (
            t.recs.as_ptr() as usize,
            t.coefs.as_ptr() as usize,
            t.pal.as_ptr() as usize,
        );
        let mut cf = vec![0i32; 1024];
        cf[3] = 9;
        let tavan = t.sabit.map_or(BANT_KATSAYI_TAVANI, |k| k.coefs);
        // area 16 -> ek 34: ilki sığar (kapasite 36), ikincisi sığmaz; bant yer değiştirmez.
        assert!(coef_yaz_tavanli(&mut t.coefs, &mut cf, 16, 5, 0, tavan).is_ok());
        cf[3] = 9;
        assert!(coef_yaz_tavanli(&mut t.coefs, &mut cf, 16, 5, 0, tavan).is_err());
        assert_eq!(
            t.coefs.as_ptr() as usize,
            c0,
            "sabit bant yeniden tahsis etmemeli"
        );
        assert_eq!(
            (t.recs.as_ptr() as usize, t.pal.as_ptr() as usize),
            (r0, p0)
        );
        assert_eq!(t.bayt(), kap.bayt(), "sabit bantta ayak izi kapasitedir");
        assert!(t.kullanilan() < t.bayt());
    }

    #[test]
    fn bant_tavani_asilirsa_hata() {
        let mut coefs = Vec::new();
        let mut cf = vec![0i32; 1024];
        cf[3] = 9;
        // area 16 -> ek = 34; tavan 36: ilk blok sığar (0 + 34), ikincisi sığmaz (4 + 34).
        assert!(coef_yaz_tavanli(&mut coefs, &mut cf, 16, 5, 0, 36).is_ok());
        cf[3] = 9;
        let uzunluk = coefs.len();
        assert!(coef_yaz_tavanli(&mut coefs, &mut cf, 16, 5, 0, 36).is_err());
        assert_eq!(coefs.len(), uzunluk, "hatada bant değişmemeli");
        assert_eq!(cf[3], 9, "hatada cf değişmemeli");
        // eob < 0: yalnız bir kelime.
        assert!(coef_yaz_tavanli(&mut coefs, &mut cf, 16, -1, 0, 36).is_ok());
    }
}
