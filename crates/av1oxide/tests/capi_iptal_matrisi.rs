//! Aşama 2 F0.8 (C-ABI yarısı): dav1d uyumlu C arayüzünde iptal sınamaları.
//!
//! C-ABI'de iptal iki yoldan olur: `dav1d_flush` (çözüm ortasında, görevler
//! uçuştayken) ve `dav1d_close` (boşaltmadan, görevler uçuştayken). Her iş
//! parçacığı × kare gecikmesi bileşiminde:
//!
//! 1. C-ABI ile kesintisiz çözüm, Rust API çözümüyle bit düzeyinde aynı kare
//!    dizisini verir;
//! 2. kilitlenme yok (zaman aşımı), panik yok;
//! 3. `dav1d_flush` sonrasında **aynı** bağlamla baştan çözüm aynı kare
//!    dizisini verir (iptal durum sızdırmaz);
//! 4. `dav1d_close` öncesinde alınmış bir resim, bağlam kapandıktan sonra da
//!    geçerlidir ve içeriği başvurununkiyle aynıdır (dav1d sözleşmesi: resim
//!    referansı bağlamdan bağımsız yaşar).

#![cfg(all(feature = "std", not(target_arch = "wasm32")))]

#[allow(dead_code)]
#[path = "common/on_kosul.rs"]
mod on_kosul;

use av1oxide::api::{Config, Decoder, Packet};
use av1oxide::capi::*;
use av1oxide::frame::{Frame, PlaneType};
use core::ffi::c_int;
use core::ptr;
use std::path::{Path, PathBuf};
use std::sync::{Arc, mpsc};
use std::time::Duration;

fn kok() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("depo kökü")
        .to_path_buf()
}

fn paketler(path: &Path) -> Vec<Vec<u8>> {
    let data = std::fs::read(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    assert!(data.len() >= 32 && &data[0..4] == b"DKIF", "IVF bekleniyor");
    let mut out = Vec::new();
    let mut pos = 32usize;
    while pos + 12 <= data.len() {
        let size =
            u32::from_le_bytes([data[pos], data[pos + 1], data[pos + 2], data[pos + 3]]) as usize;
        pos += 12;
        if size > data.len() - pos {
            break;
        }
        out.push(data[pos..pos + size].to_vec());
        pos += size;
    }
    out
}

/// Kare başına düzlem özetleri ([Y, U, V]).
type Ozetler = Vec<[u64; 3]>;
/// C-ABI çözüm sonucu: özetler ya da `dav1d_*` hata kodu.
type Cozum = Result<Ozetler, c_int>;

const FNV_TABAN: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_CARPAN: u64 = 0x100_0000_01b3;

fn fnv(h: &mut u64, satir: &[u8]) {
    for &b in satir {
        *h ^= u64::from(b);
        *h = h.wrapping_mul(FNV_CARPAN);
    }
}

/// Rust API karesinin düzlem özetleri (yalnız görünür pikseller).
fn ozet_rust(frame: &Frame) -> [u64; 3] {
    let bpp = frame.bit_depth().bytes_per_sample();
    let mut out = [0u64; 3];
    for (idx, pt) in [PlaneType::Y, PlaneType::U, PlaneType::V]
        .into_iter()
        .enumerate()
    {
        let Some(plane) = frame.plane(pt) else {
            continue;
        };
        let row_bytes = plane.width() * bpp;
        let mut h = FNV_TABAN;
        for y in 0..plane.height() {
            fnv(&mut h, &plane.row(y).expect("satır")[..row_bytes]);
        }
        out[idx] = h;
    }
    out
}

/// C-ABI resminin düzlem özetleri; [`ozet_rust`] ile aynı tanım.
fn ozet_c(pic: &Dav1dPicture) -> [u64; 3] {
    let bpp = if pic.p.bpc > 8 { 2usize } else { 1 };
    let w = usize::try_from(pic.p.w).expect("genişlik");
    let h = usize::try_from(pic.p.h).expect("yükseklik");
    let (cw, ch) = match pic.p.layout {
        DAV1D_PIXEL_LAYOUT_I400 => (0, 0),
        DAV1D_PIXEL_LAYOUT_I420 => ((w + 1) >> 1, (h + 1) >> 1),
        DAV1D_PIXEL_LAYOUT_I422 => ((w + 1) >> 1, h),
        _ => (w, h),
    };
    let mut out = [0u64; 3];
    for (idx, (pw, ph)) in [(w, h), (cw, ch), (cw, ch)].into_iter().enumerate() {
        if pw == 0 || pic.data[idx].is_null() {
            continue;
        }
        let stride = pic.stride[usize::from(idx > 0)];
        let mut hs = FNV_TABAN;
        for y in 0..ph {
            let ofs = isize::try_from(y).expect("satır") * stride;
            // SAFETY: (1) ISA koşulu yoktur. (2) `pic`, `dav1d_get_picture`
            // başarısıyla doldurulmuş ve henüz `dav1d_picture_unref` edilmemiş bir
            // resimdir; `data[idx]` + `y * stride` görünür satırın başıdır ve
            // `pw * bpp` bayt bu satırın içindedir (dav1d resim sözleşmesi). (3)
            // Dilim yalnız bu döngü adımında okunur, resim bu sürede yaşar.
            let satir = unsafe {
                core::slice::from_raw_parts(
                    pic.data[idx].cast::<u8>().cast_const().offset(ofs),
                    pw * bpp,
                )
            };
            fnv(&mut hs, satir);
        }
        out[idx] = hs;
    }
    out
}

fn ayarlar(n_threads: usize, mfd: usize) -> Dav1dSettings {
    let mut s = Dav1dSettings::default();
    // SAFETY: (1) ISA koşulu yoktur. (2) `s` geçerli, yazılabilir bir
    // `Dav1dSettings`'tir. (3) Çağrı yalnız bu yapıyı doldurur.
    unsafe { dav1d_default_settings(&mut s) };
    s.n_threads = c_int::try_from(n_threads).expect("iş parçacığı");
    s.max_frame_delay = c_int::try_from(mfd).expect("kare gecikmesi");
    s
}

/// Açık bir C-ABI bağlamı; düşürülünce `dav1d_close` çağrılır.
struct Baglam(*mut Dav1dContext);

impl Baglam {
    fn ac(n_threads: usize, mfd: usize) -> Self {
        let s = ayarlar(n_threads, mfd);
        let mut c: *mut Dav1dContext = ptr::null_mut();
        // SAFETY: (1) ISA koşulu yoktur. (2) `c` yazılabilir bir işaretçi
        // yuvası, `s` geçerli ayarlardır. (3) Başarıda `c` kapatılana kadar
        // yalnız bu yapı tarafından kullanılır.
        let r = unsafe { dav1d_open(&mut c, &s) };
        assert_eq!(r, 0, "dav1d_open t={n_threads} mfd={mfd}");
        assert!(!c.is_null());
        Self(c)
    }

    /// Hazır resimleri alır; `EAGAIN`'e kadar. Başka bir negatif dönüş hata.
    fn al(&mut self, out: &mut Vec<[u64; 3]>) -> Result<(), c_int> {
        loop {
            let mut pic = Dav1dPicture::default();
            // SAFETY: (1) ISA koşulu yoktur. (2) `self.0` açık bir bağlam, `pic`
            // yazılabilir bir resim yapısıdır. (3) Başarıda resim aşağıda
            // özetlenip `dav1d_picture_unref` ile bırakılır.
            let r = unsafe { dav1d_get_picture(self.0, &mut pic) };
            if r == dav1d_err(EAGAIN) {
                return Ok(());
            }
            if r < 0 {
                return Err(r);
            }
            out.push(ozet_c(&pic));
            // SAFETY: (1) ISA koşulu yoktur. (2) `pic` başarıyla alınmış ve henüz
            // bırakılmamış bir resimdir. (3) Bu çağrıdan sonra `pic` kullanılmaz.
            unsafe { dav1d_picture_unref(&mut pic) };
        }
    }

    /// Tek paketi gönderir; `EAGAIN`'de önce resim alıp yeniden dener.
    fn gonder(&mut self, pk: &[u8], out: &mut Vec<[u64; 3]>) -> Result<(), c_int> {
        let mut data = Dav1dData::default();
        // SAFETY: (1) ISA koşulu yoktur. (2) `data` yazılabilir bir veri
        // yapısıdır; dönen tampon `pk.len()` bayt yazılabilirdir. (3) Tampon
        // `dav1d_send_data` tarafından tüketilene ya da `dav1d_data_unref`
        // edilene kadar `data`'ya aittir.
        let tampon = unsafe { dav1d_data_create(&mut data, pk.len()) };
        assert!(!tampon.is_null(), "dav1d_data_create");
        // SAFETY: (1) ISA koşulu yoktur. (2) `tampon` `pk.len()` bayt yazılabilir,
        // `pk` ile çakışmaz. (3) Kopya tek seferliktir.
        unsafe { ptr::copy_nonoverlapping(pk.as_ptr(), tampon, pk.len()) };
        loop {
            // SAFETY: (1) ISA koşulu yoktur. (2) `self.0` açık bir bağlam,
            // `data` geçerli bir veri yapısıdır. (3) Başarıda veri bağlama geçer.
            let r = unsafe { dav1d_send_data(self.0, &mut data) };
            if r == 0 && data.sz == 0 {
                return Ok(());
            }
            if r == 0 || r == dav1d_err(EAGAIN) {
                if let Err(e) = self.al(out) {
                    // SAFETY: (1) ISA koşulu yoktur. (2) `data` hâlâ çağırana
                    // aittir. (3) Bu çağrıdan sonra `data` kullanılmaz.
                    unsafe { dav1d_data_unref(&mut data) };
                    return Err(e);
                }
                continue;
            }
            // SAFETY: (1) ISA koşulu yoktur. (2) Hata dönüşünde `data` çağırana
            // aittir (dav1d sözleşmesi). (3) Bu çağrıdan sonra kullanılmaz.
            unsafe { dav1d_data_unref(&mut data) };
            return Err(r);
        }
    }

    /// Bütün paketleri gönderip boşaltır.
    ///
    /// dav1d boşaltma anlamı (`src/lib.c` `dav1d_get_picture`): `dav1d_send_data`
    /// boşaltma bayrağını sıfırlar; son gönderimden sonraki **ilk**
    /// `dav1d_get_picture` uçuştaki kareler varken de `EAGAIN` dönebilir ve
    /// bayrağı kurar. Bu yüzden boşaltma iki geçişlidir: ikinci geçişte
    /// `n_fc > 1` uçuş kuyruğu beklenerek boşaltılır, `EAGAIN` artık akış sonudur.
    fn tam_coz(&mut self, p: &[Vec<u8>]) -> Cozum {
        let mut out = Vec::new();
        for pk in p {
            self.gonder(pk, &mut out)?;
        }
        self.al(&mut out)?;
        self.al(&mut out)?;
        Ok(out)
    }

    fn flush(&mut self) {
        // SAFETY: (1) ISA koşulu yoktur. (2) `self.0` açık bir bağlamdır. (3)
        // Çağrı bekleyen işleri iptal eder; bağlam açık kalır.
        unsafe { dav1d_flush(self.0) };
    }
}

impl Drop for Baglam {
    fn drop(&mut self) {
        // SAFETY: (1) ISA koşulu yoktur. (2) `self.0` açık bir bağlamdır ya da
        // null'dır; `dav1d_close` ikisini de kabul eder. (3) Çağrıdan sonra
        // işaretçi null olur, yeniden kullanılmaz.
        unsafe { dav1d_close(&mut self.0) };
    }
}

/// İki kare özeti dizisinin farkını kısa anlatır (uzunluklar ve ilk farklı sıra).
fn fark(c: &Cozum, r: &[[u64; 3]]) -> String {
    match c {
        Err(e) => format!("C-ABI hata {e}"),
        Ok(c) => {
            let ilk = c.iter().zip(r).position(|(a, b)| a != b);
            format!(
                "C-ABI {} kare, başvuru {} kare, ilk farklı sıra {ilk:?}",
                c.len(),
                r.len()
            )
        }
    }
}

#[derive(Clone, Copy, Debug)]
enum Iptal {
    Bas,
    Orta(usize),
    Son,
}

/// Senaryo: gönder, `dav1d_flush` ile iptal et, aynı bağlamla baştan çöz. Sonra
/// yarıya kadar yeniden gönder, varsa bir resmi tut ve bağlamı boşaltmadan kapat;
/// tutulan resmin özeti kapanıştan sonra hesaplanır.
fn senaryo(p: &[Vec<u8>], t: usize, m: usize, iptal: Iptal) -> (Cozum, Option<[u64; 3]>) {
    let mut c = Baglam::ac(t, m);
    let mut cop = Vec::new();
    match iptal {
        Iptal::Bas => {}
        Iptal::Orta(k) => {
            for pk in p.iter().take(k) {
                let _ = c.gonder(pk, &mut cop);
            }
        }
        Iptal::Son => {
            for pk in p {
                let _ = c.gonder(pk, &mut cop);
            }
        }
    }
    c.flush();
    let sonuc = c.tam_coz(p);
    // Kapanış iptali: yarıya kadar gönder (görevler uçuşta), bir resim tut.
    let mut tutulan = Dav1dPicture::default();
    let mut tutuldu = false;
    for pk in p.iter().take(p.len() / 2) {
        let mut data = Dav1dData::default();
        // SAFETY: (1) ISA koşulu yoktur. (2) `data` yazılabilir; dönen tampon
        // `pk.len()` bayt yazılabilirdir. (3) Tampon gönderime ya da unref'e
        // kadar `data`'ya aittir.
        let tampon = unsafe { dav1d_data_create(&mut data, pk.len()) };
        assert!(!tampon.is_null());
        // SAFETY: (1) ISA koşulu yoktur. (2) Hedef `pk.len()` bayt, çakışma yok.
        // (3) Tek seferlik kopya.
        unsafe { ptr::copy_nonoverlapping(pk.as_ptr(), tampon, pk.len()) };
        // SAFETY: (1) ISA koşulu yoktur. (2) Bağlam açık, `data` geçerli. (3)
        // Tüketilmeyen kısım aşağıda unref edilir.
        let _ = unsafe { dav1d_send_data(c.0, &mut data) };
        if data.sz > 0 {
            // SAFETY: (1) ISA koşulu yoktur. (2) Tüketilmeyen veri çağırana
            // aittir. (3) Sonra kullanılmaz.
            unsafe { dav1d_data_unref(&mut data) };
        }
        if !tutuldu {
            // SAFETY: (1) ISA koşulu yoktur. (2) Bağlam açık, `tutulan`
            // yazılabilir. (3) Başarıda resim kapanıştan sonra unref edilir.
            tutuldu = unsafe { dav1d_get_picture(c.0, &mut tutulan) } == 0;
        }
    }
    drop(c);
    let tutulan_ozet = tutuldu.then(|| {
        let o = ozet_c(&tutulan);
        // SAFETY: (1) ISA koşulu yoktur. (2) `tutulan` başarıyla alınmış, henüz
        // bırakılmamış bir resimdir; bağlamın kapanması onu geçersiz kılmaz. (3)
        // Bu çağrıdan sonra kullanılmaz.
        unsafe { dav1d_picture_unref(&mut tutulan) };
        o
    });
    (sonuc, tutulan_ozet)
}

#[test]
fn capi_iptal_matrisi_kilitlenmez_durum_sizdirmaz_resim_kapanistan_sonra_gecerli() {
    let yol = kok().join(".cache/dav1d-test-data/8-bit/features/ccvb_film_grain.ivf");
    if !on_kosul::akis(
        "capi_iptal_matrisi::capi_iptal_matrisi_kilitlenmez_durum_sizdirmaz_resim_kapanistan_sonra_gecerli",
        &yol,
    ) {
        return;
    }
    let mut p = paketler(&yol);
    p.truncate(24);
    let p = Arc::new(p);
    for (t, m) in [
        (1usize, 1usize),
        (2, 1),
        (4, 1),
        (8, 1),
        (2, 2),
        (4, 4),
        (8, 2),
        (8, 8),
    ] {
        // Başvuru: Rust API ile kesintisiz çözüm.
        let cfg = Config {
            n_threads: t,
            max_frame_delay: m,
            ..Config::default()
        };
        let mut dec = Decoder::new(cfg).expect("çözücü");
        let mut ref_cikti = Vec::new();
        for pk in p.iter() {
            dec.send_packet(&Packet::new(pk)).expect("başvuru gönderim");
            while let Some(f) = dec.receive_frame().expect("başvuru kare") {
                ref_cikti.push(ozet_rust(&f));
            }
        }
        dec.flush();
        while let Some(f) = dec.receive_frame().expect("başvuru boşaltma") {
            ref_cikti.push(ozet_rust(&f));
        }
        drop(dec);
        assert!(
            !ref_cikti.is_empty(),
            "t={t} mfd={m}: başvuru kare üretmedi"
        );

        // 1. C-ABI kesintisiz çözüm = Rust API çözümü.
        let c_cikti = Baglam::ac(t, m).tam_coz(&p);
        assert_eq!(
            c_cikti.as_deref(),
            Ok(ref_cikti.as_slice()),
            "t={t} mfd={m}: C-ABI kesintisiz çözüm Rust API'den farklı ({})",
            fark(&c_cikti, &ref_cikti)
        );

        let mut tutulan_denetim = 0usize;
        for iptal in [
            Iptal::Bas,
            Iptal::Orta(1),
            Iptal::Orta(5),
            Iptal::Orta(13),
            Iptal::Son,
        ] {
            let (tx, rx) = mpsc::channel();
            let pp = Arc::clone(&p);
            std::thread::spawn(move || {
                let _ = tx.send(senaryo(&pp, t, m, iptal));
            });
            let (sonuc, tutulan) = rx
                .recv_timeout(Duration::from_secs(120))
                .unwrap_or_else(|_| panic!("ZAMAN AŞIMI ya da panik: t={t} mfd={m} {iptal:?}"));
            assert_eq!(
                sonuc.as_deref(),
                Ok(ref_cikti.as_slice()),
                "t={t} mfd={m} {iptal:?}: dav1d_flush sonrası çıktı başvurudan farklı ({})",
                fark(&sonuc, &ref_cikti)
            );
            if let Some(o) = tutulan {
                assert_eq!(
                    o, ref_cikti[0],
                    "t={t} mfd={m} {iptal:?}: kapanıştan sonra tutulan resim bozuk"
                );
                tutulan_denetim += 1;
            }
        }
        // Olumlu kanıt: kapanıştan sonra yaşayan resim denetimi bu bileşimde koştu.
        assert!(
            tutulan_denetim > 0,
            "t={t} mfd={m}: hiçbir senaryoda kapanış öncesi resim alınamadı; denetim koşmadı"
        );
    }
}
