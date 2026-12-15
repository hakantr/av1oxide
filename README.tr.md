# av1oxide (`v0.6.2`)

[English](README.md) | **Türkçe**

`av1oxide`, VideoLAN [`dav1d`](https://code.videolan.org/videolan/dav1d) (`1.5.5`) AV1 video çözücüsünün **%100 kararlı Rust** (`rustc 1.100.1`, Edition 2024), **sıfır üçüncü taraf medya veya kodek bağımlılığı**, isteğe bağlı **`#![no_std] + alloc`** desteği, **`libdav1d` (`1.5.5` / API `7.0.0`) drop-in ikili uyumlu C-ABI katmanı** ve **saf Rust `.avif` / `.avis` görüntü ve dizi çözücü katmanı** ile yeniden gerçekleştirimidir.

- **Profiller ve Bit Derinlikleri:** Main (`0`), High (`1`), Professional (`2`); `8-bit`, `10-bit`, `12-bit`; `4:2:0`, `4:2:2`, `4:4:4` ve `Monochrome` (`4:0:0`).
- **AV1 Hattı:** OBU ayrıştırma, Sequence/Frame Header, MSAC aritmetik entropi çözücü, ters dönüşümler (`ITX`), intra tahmin (`IPRED`, CfL, Palette), hareket telafisi (`MC`, Warp, Superres/Resize, IntraBC, `REFMVS`), halka içi filtreler (`LF`, `CDEF`, `4` satırlık `LrCdefBackup` ile `LR` Wiener/SGR) ve şerit bazlı (`32` satır) Film Grain (`FG`) sentezi.
- **Bit-Birebir Doğruluk:** Argon Streams v2.1.1 ve `dav1d-test-data` kümelerindeki **2.781 akışın** tamamı Linux `x86_64` üzerinde tek ve dört iş parçacığıyla referans MD5 değerlerine eşleşti. Her koşu **30.010 görünür çıktı karesi** üretti.
- **Donanım Yetenek Jetonlu SIMD (`767` DSP Yuvası):**
  - `x86_64` (`SSE2`, `SSSE3`, `SSE4.1`, `AVX2`, `AVX-512ICL`): `767 / 767` (`%100`) SIMD yuvası
  - `aarch64` (`NEON`, `DOTPROD`): `767 / 767` (`%100`) SIMD yuvası
  - `wasm32` (`+simd128`): `%100 #![forbid(unsafe_code)]` ile `682 / 767` (`%88,9`) SIMD yuvası (Node.js ve Deno üzerinde skaler WASM'a göre `1,88×–2,40×` hızlanma; skaler derlemede `0` `v128` komutu)
  - İkincil mimariler (`arm32`, `riscv64`, `loongarch64`, `powerpc64le`): `%100` güvenli skaler geri-düşüş
- **Çok-Thread ve Bellek Bütçesi:** Kare içi (`Tile`, süperblok satırı, halka içi filtre) ve kareler arası (`FrameSlot`) paralellik (`Config::n_threads`, `Config::max_frame_delay`), düzlem geri dönüşüm havuzu (`DecodeBufPool`) ve tahsis öncesi piksel/bellek tavanı (`Config::frame_size_limit`, `Config::allocation_limit`).
- **İsteğe Bağlı `#![no_std] + alloc` (`default = ["std"]`):** `--no-default-features` ile tam tek-thread AV1 + AVIF çekirdeği sıfır `std` bağımlılığıyla `core + alloc` üzerinde derlenir (`wasm32-unknown-unknown`, `aarch64`, `armv7` ve `riscv64gc` hedeflerinde doğrulandı).
- **Kapsayıcı Yardımcıları (`container`):** `%100 #![forbid(unsafe_code)]` sıfır kopyalı IVF (`container::ivf::{IvfParser, IvfReader}`) ve AV1 Annex-B (`container::annexb::{AnnexBDemuxer, read_leb128}`) ayrıştırıcıları.
- **`libdav1d` (`1.5.5` / API `7.0.0`) Drop-In C-ABI (`capi`):** 19 resmî `DAV1D_API` fonksiyonunun tamamını (`dav1d_open`, `dav1d_send_data`, `dav1d_get_picture`, `dav1d_apply_grain`, `dav1d_parse_sequence_header`, vb.), resmî `include/dav1d/*.h` C başlıklarını ve `[package.metadata.capi]` / `dav1d.pc` sistem paketleme üst verisini içerir — değiştirilmemiş C `libavif 1.4.2` ikilisinin dinamik olarak `libdav1d.so.7` (Linux `x86_64`) ve `libdav1d.7.dylib` (macOS `arm64`) kütüphanelerine bağlanması (`162 / 162` korpus paritesi) ve bağımsız çok-thread C IVF istemcisi ile doğrulanmıştır.
- **Saf Rust `.avif` / `.avis` Görüntü Okuyucu (`avif`):** `%100 #![forbid(unsafe_code)]` ISOBMFF/HEIF/MIAF/AVIF ayrıştırıcısı; doğal `u8` 8-bit düzlem temsili (`AvifPlane::U8`/`U16`) ve şerit-paralel YUVA→RGB dönüşümü, tekil `av01`, çok-thread `grid` karo birleştirme, `iden` türetilmiş görüntüler, yardımcı alfa (`auxl`/`auxC`), `clap`/`irot`/`imir` dönüşümleri, ISO 21496-1 / Ultra HDR `tmap` Gain-Map (`9 / 9` parite), akışlı animasyonlu `.avis` çözme (`AvifSequenceDecoder`, `6 / 6` animasyonlu akış + `nth_frame` rastgele erişim), `ICC`/`Exif`/`XMP` metaverisi (`std` altında bütçe korumalı `defl`/`zlib`/`gzip` sıkıştırılmış HEIF metaveri öğeleri ve `cmin` kutuları dahil) ve doğrusal/doğrusal olmayan ITU-T H.273 dönüşümleri (`ICtCp` `mc = 14` PQ/HLG ve `BT.2020 CL` `mc = 10` dahil; `RGB8`/`RGBA8`/`RGB16`/`RGBA16`). C `libavif 1.4.2` referansıyla 156 durağan görüntü ve 6 animasyonlu dizi bit birebir eşleşti. Her iki çözücü aynı altı durağan dosyayı reddetti. Dokuz kazanç haritasının tamamı eşleşti.
- **Ayrı `image` Ekosistem Köprüsü (`av1oxide-image`):** Çalışma alanı içindeki bağımsız [`crates/av1oxide-image`](crates/av1oxide-image/README.tr.md) (`v0.2.1`, `%100 #![forbid(unsafe_code)]`) paketi, ana `av1oxide` bağımlılık ağacına `image` eklemeden `image::ImageDecoder` (`Rgb8`/`Rgba8`/`Rgb16`/`Rgba16`, `icc_profile`, `exif_metadata`, `xmp_metadata`, `Limits`) ve `register_decoding_hook` uyumluluğu sunar.

---

## 0.6.2 sürümündeki değişiklikler

- Daha hızlı çözme. Sekiz tek iş parçacıklı ölçüm iş yükünün toplamında çözme süresi dav1d'nin 1,382 katı ve `0.6.1`'in 0,788 katı; sekiz çok iş parçacıklı iş yükünde dav1d'nin 1,202 katı ve `0.6.1`'in 0,673 katı. `vq002`, `t=8`'de artık dav1d'den hızlı çözülüyor. Ayrıntı: [0.6.2 sürümünde performans ve dav1d eşdeğerliği](#062-sürümünde-performans-ve-dav1d-eşdeğerliği).
- Çok iş parçacıklı çözme, son süzgeç aşamalarını her karenin her aşamasında iş parçacığı açmak yerine kalıcı bir işçi havuzunda çalıştırır.
- dav1d ile çıktı, uyarı ve hata eşdeğerliği 4.761 akışta (Argon v2.1 paketi, `dav1d-test-data` ve 57 ek gerçek dünya 8K ve sınır durumu akışı) `--threads 1` ve `--threads 4` ile yeniden doğrulandı.
- Herkese açık API değişmedi.

## 0.6.1 sürümündeki değişiklikler

- C ABI tahsis hataları `-ENOMEM` veya `NULL` olarak döner. Başarısız sarmalamada tampon çağıranın sahipliğinde kalır. Kurulan `dav1d.pc` dosyası `1.5.5`, C ABI ise `7.0.0` API sürümünü bildirir.
- Karo ve çıktı düzlemleri sıfır dolu tamponları doğrudan ayırıcıdan alır. Bitişik çıktı düzlemleri tek seferde kopyalanır. Linux x86_64 üzerinde medyan çözme süresi 8K 12 bit iş yükünde %21,1, 8K 4:4:4 iş yükünde sekiz ve dört iş parçacığıyla sırasıyla %15,4 ve %9,3 kısaldı.
- `av1oxide-image 0.2.1`, `av1oxide` 0.6 serisinden en az 0.6.1 sürümünü gerektirir.

## 0.6.0 sürümündeki değişiklikler

- Karo planlaması, paralel çözme ve tepe bellek kullanımını dengelemek için kare geometrisini ve işçi başına geçici tampon boyutunu kullanır. AVIS, geçici tahsis hatasından sonra anahtar kareden başlayarak referans karelerini yeniden kurar.
- `dav1d_apply_grain` kaynak resme bağlı bellek ayırıcısını kullanır. `dav1d_version()` Cargo paket sürümünü, `dav1d_version_api()` ise 7.0.0 API sürümünü bildirir.
- `msac-trace` kullanırken `trace::SuppressGuard` değerini oluşturulduğu iş parçacığında tutun. `av1oxide-image 0.2` ile `AvifDecodeConfig` veya `AvifInfo` kullanan uygulamalar bu tipleri `av1oxide 0.6` üzerinden almalıdır.

## Bağımlılık Politikası

`av1oxide`, hiçbir üçüncü taraf medya, kodek, görüntü işleme veya C medya kütüphanesine bağımlı değildir; tüm AV1 bit akışı/entropi/DSP çözme, ISOBMFF/AVIF/IVF/Annex-B kapsayıcı ayrıştırma, ITU-T H.273 renk dönüşümü ve `libdav1d` C-ABI katmanları depo içinde gerçekleştirilmiştir. Kullanılan tüm çekirdek kütüphaneler iç uygulama ayrıntısı (`pub(crate)` / özel) olarak yalıtılmıştır; `av1oxide` genel (`pub`) API imzalarına hiçbir bağımlılık tipi yeniden dışa aktarılmaz veya sızdırılmaz.

Çözücü bu kütüphaneleri eşzamanlılık, bellek tahsisi, veri yapıları ve sıkıştırılmış verileri açmak için kullanır. Bağımlılıkların varsayılan özellikleri kapalıdır.

| Crate | Sürüm | Lisans | Kaynak | Özellikler (`default-features = false`) | Görev | Unsafe / Yerel Kod |
|---|---|---|---|---|---|---|
| `bytemuck` | `1.25` (`1.25.2`) | `Zlib OR Apache-2.0 OR MIT` | [Lokathor/bytemuck](https://github.com/Lokathor/bytemuck) | `["extern_crate_alloc"]` | Çözücü düzlemleri ve ızgaraları için hata döndürebilen sıfır dolu tahsis | Pure Rust (ayırıcı sarmalayıcısı `unsafe` kullanır, 0 C dosyası) |
| `crossbeam-utils` | `0.8` (`0.8.23`) | `MIT OR Apache-2.0` | [crossbeam-rs/crossbeam](https://github.com/crossbeam-rs/crossbeam) | `[]` (`std` özelliği `av1oxide/std` ile açılır) | Paylaşılan atomik sayaç/işçi yuvalarının (`thread::TaskBatch`, `thread::ScratchPool`, `frame::butce::Butce`) `CachePadded` önbellek satırı izolasyonu, `no_std` `AtomicCell` ve kilitsiz CAS döngülerinde `Backoff` | Pure Rust (iç atomik/hizalama `unsafe`, `0` C kodu) |
| `parking_lot` | `0.12` (`0.12.5`) | `MIT OR Apache-2.0` | [Amanieu/parking_lot](https://github.com/Amanieu/parking_lot) | `[]` (isteğe bağlı: `std` & `not(target_arch = "wasm32")`) | `thread::WorkerPool`, `thread::FrameSlot`, `api::Decoder` ve `decode::intra` içinde zehirlenmesiz (`non-poisoning`) kompakt kullanıcı uzayı `Mutex` ve `Condvar` (`sync`) | Pure Rust + Wasm dışı hedeflerde işletim sistemi futex / `libc` sistem çağrısı (`0` derlenen C dosyası) |
| `rayon-core` | `1.13` (`1.13.0`) | `MIT OR Apache-2.0` | [rayon-rs/rayon](https://github.com/rayon-rs/rayon) | `[]` (isteğe bağlı, Wasm dışı `std`) | AVIF ızgara karoları için yeniden kullanılan yardımcı iş parçacıkları | Pure Rust (işçi zamanlamasında iç `unsafe`, 0 C dosyası) |
| `memchr` | `2` (`2.8.3`) | `Unlicense OR MIT` | [BurntSushi/memchr](https://github.com/BurntSushi/memchr) | `[]` | ISOBMFF NUL-sonlu dizeleri SIMD/SWAR ile arama (`avif::boxes`) | Pure Rust (iç SIMD/işaretçi `unsafe`, `0` C kodu) |
| `rustc-hash` | `2` (`2.1.3`) | `Apache-2.0 OR MIT` | [rust-lang/rustc-hash](https://github.com/rust-lang/rustc-hash) | `[]` | DSP dağıtımı ve `no_std` kipindeki AVIF öğe kimlikleri | Safe Rust (`0` `unsafe` blok, `0` C kodu) |
| `indexmap` | `2` (`2.14.2`) | `Apache-2.0 OR MIT` | [indexmap-rs/indexmap](https://github.com/indexmap-rs/indexmap) | `[]` | ISOBMFF `iinf`, `ipma`, `iloc` ve `iref` öğe tablolarında (`avif::boxes`, `avif::decode`, `dsp`) ekleme sırasını koruyan $O(1)$ tekil tablo ve küme motoru (`IndexMap`, `IndexSet`) | Pure Rust (`indexmap` `#![forbid(unsafe_code)]` + Miri onaylı `hashbrown`, `0` C kodu) |
| `libm` | `0.2.16` | `MIT` | [rust-lang/compiler-builtins](https://github.com/rust-lang/compiler-builtins) | `[]` | `no_std` AVIF renk dönüşümünde HDR aktarım eğrileri ve yuvarlama | Pure Rust (0 C dosyası) |
| `flate2` | `1.1.11` | `MIT OR Apache-2.0` | [rust-lang/flate2-rs](https://github.com/rust-lang/flate2-rs) | `["zlib-rs", "runtime_detection"]` (isteğe bağlı: `std`) | Sıkıştırılmış HEIF metaverisi ve `cmin` için sınırlı DEFLATE, zlib ve gzip açma | Pure Rust (Rust ayırıcısıyla `zlib-rs`, 0 C dosyası) |

### İş yüküne göre seçimler

Ölçümler Linux x86_64 üzerinde (Ryzen 9 9950X3D) `release` derlemeleriyle alınan ortanca sürelerdir.

| Çağrı yeri | Uygulama | Ölçüm sonucu |
|---|---|---|
| Sıkıştırılmış HEIF metaverisi | `flate2` ile `zlib-rs` 0.6.9 | Gzip, zlib veya ham DEFLATE `cmin` içeren AVIF dosyalarının ayrıştırma süresi, `miniz_oxide`’a göre XMP boyutu 64 B–1 KiB iken %28–56, 4 KiB–1 MiB iken %18–27 azaldı. |
| ISOBMFF NUL-sonlu dizeler | `memchr` | 16 bayttan kısa dilimlerde standart yineleyici kullanımı 55 AVIF dosyasında ayrıştırmayı hızlandırmadı. Her boyutta yineleyici kullanımı 4 KiB öğe adında süreyi iki katına çıkardı. |
| AV1 ITU-T T.35 metaverisi | Standart Rust dilimleri | Dolgusuz metaveride son bayt doğrudan denetlenir. Uzun dolgu 32 baytlık gruplarla, son dolu grup 8 baytlık dilimlerle taranır. Paket işleme süresi dolgusuz örneklerde %2’den az değişti. 512 B, 4 KiB ve 64 KiB sıfır dolgulu örneklerde süre %48–94 azaldı. |
| AVIF HDR renk dönüşümü | `no_std` kipinde `libm`, `std` kipinde standart matematik işlevleri | `no_std` kipinde PQ, HLG ve BT.2020 sabit parlaklık RGB16 dönüşüm süreleri %30–36 azaldı. Piksel çıktıları birebir eşleşti. |
| İşçi iş parçacıklarının eşzamanlaması | `parking_lot` 0.12.5 | Standart kütüphane kilitleri ölçülen 8K iş yüklerinde kazanç sağlamadı. `parking_lot` 0.13, kare başına 1–32 karolu 10 bit monokrom iş yükünde %3,9 daha yavaştı. |
| En fazla 16.384 çıktı pikselli AVIF ızgaralarının ilk karo dalgası | Özel `rayon-core` havuzu | Sekiz iş parçacığı ayarında paylaşımlı 80×80 renk ve alfa ızgarasının sıcak çözümü, işçiler yeniden kullanıldığında 130,44 µs’den 67,83 µs’ye indi. |

Doğrudan bağlı AVIF renk ve alfa ızgaralarında karo sırası ve geometri aynı, dönüşümler uyumlu ve luma aralığı tek tip olduğunda çözücü alfayı birleştirilmiş renk lumasından üretebilir. `color_grid_alpha_grid_shared_tiles.avif` örneğinde AV1 karo çözümü sayısı sekizden dörde indi. Ortanca çözme ve RGBA8 dönüşüm süresi tek iş parçacığında 393’ten 208 µs’ye, sekiz iş parçacığında 308’den 167 µs’ye düştü. Paylaşımlı 8K ızgara örneğinde süre %12–18 azaldı ve iki derlemede de canlı tepe bellek yaklaşık 206 MiB olarak ölçüldü. Diğer ızgara düzenlerinde renk ve alfa ayrı çözülür.

### Güvenlik nedeniyle elenen seçenekler

- `std` kipinde dosyadan gelen AVIF öğe kimlikleri `std::hash::RandomState` ile özetlenir ve `IndexMap` ekleme sırasını korur. Öngörülebilir özet çakışmaları hizmet reddine yol açabileceğinden `rustc-hash` ve `hashbrown`’ın varsayılan `foldhash` seçeneği bu kimlikler için elendi. Koruma platformun rastgelelik kaynağına bağlıdır. Bu değişiklik 55 dosyalık kümede ayrıştırma süresini dosya başına yaklaşık 0,09 µs artırdı. Çözücü içinde üretilen DSP anahtarları `rustc-hash` kullanır. Mevcut `no_std` AVIF yolu da deterministik `rustc-hash` kullanır ve özet çakışmalarına açıktır. [Rust özet tohumlama belgeleri](https://doc.rust-lang.org/std/collections/struct.HashMap.html), [hashbrown HashDoS notları](https://docs.rs/hashbrown/latest/hashbrown/struct.HashMap.html#hashdos-resistance), [rustc-hash belgeleri](https://docs.rs/rustc-hash/2.1.3/rustc_hash/struct.FxHasher.html).
- `zlib-rs` için seçilen 0.6.9 sürümü, 0.4.0’da yayımlanan güvenlik düzeltmesini içerir. Yığın taşmasına bağlı hizmet reddinden etkilenen eski sürümler kapsam dışıdır. [RUSTSEC-2024-0401](https://rustsec.org/advisories/RUSTSEC-2024-0401.html).
- Izgara işçi havuzu için kilit dosyasında `crossbeam-deque` 0.8.8 ve `crossbeam-epoch` 0.9.21 kullanılır. Bu sürümler görev kuyruğundaki yarış durumunu ve geçersiz işaretçi erişimini gideren düzeltmeleri içerir. [RUSTSEC-2021-0093](https://rustsec.org/advisories/RUSTSEC-2021-0093.html), [RUSTSEC-2026-0204](https://rustsec.org/advisories/RUSTSEC-2026-0204.html).

---

## Kurulum

`Cargo.toml` dosyanıza ekleyin:

```toml
[dependencies]
av1oxide = "0.6"
```

`#![no_std] + alloc` ortamları için (`std`, `parking_lot` ve `flate2` olmadan tek-thread AV1 + AVIF):

```toml
[dependencies]
av1oxide = { version = "0.6", default-features = false }
```

`av1oxide` bağımlılık ağacını değiştirmeden `image` (`0.25`) ekosistemiyle bütünleşmek için ayrı `av1oxide-image` paketini ([`crates/av1oxide-image/README.md`](crates/av1oxide-image/README.md)) kullanabilirsiniz.

Kütüphane API belgelerini (`rustdoc`) yerel olarak üretmek için:

```bash
cargo doc -p av1oxide --no-deps --open
```

---

## Kütüphane Kullanımı

### 1. Temel OBU Paket Çözme ve YUV Düzlemlerini Okuma

```rust
use av1oxide::{BitDepth, Config, Decoder, Frame, Packet, PlaneType, Result};

fn decode_packets(packets: &[&[u8]]) -> Result<()> {
    let config = Config {
        n_threads: 4,
        max_frame_delay: 2,
        ..Config::default()
    };
    let mut decoder = Decoder::new(config)?;

    for (pts, payload) in packets.iter().enumerate() {
        decoder.send_packet(&Packet::with_timestamp(payload, pts as i64))?;
        while let Some(frame) = decoder.receive_frame()? {
            process_frame(&frame);
        }
    }

    // Akış sonunda boru hattında bekleyen kareleri boşalt.
    decoder.flush();
    while let Some(frame) = decoder.receive_frame()? {
        process_frame(&frame);
    }

    Ok(())
}

fn process_frame(frame: &Frame) {
    let y_plane = frame.plane(PlaneType::Y).expect("Y düzlemi");
    match frame.bit_depth() {
        BitDepth::Eight => {
            for y in 0..y_plane.height() {
                let _row: &[u8] = y_plane.row(y).expect("8-bit satır dilimi");
            }
        }
        BitDepth::Ten | BitDepth::Twelve => {
            // 10/12-bit örnekler satır içinde küçük-endian u16 çiftleri olarak saklanır.
            for y in 0..y_plane.height() {
                let row_bytes = y_plane.row(y).expect("16-bit satır baytları");
                for pair in row_bytes.chunks_exact(2) {
                    let _sample = u16::from_le_bytes([pair[0], pair[1]]);
                }
            }
        }
    }
}
```

### 2. Güvenilmeyen Girdi İçin Kaynak Bütçesi ve Hata Kurtarma (`reset`)

```rust
use av1oxide::{Config, Decoder, Error, Packet, Result};

fn decode_untrusted(payload: &[u8]) -> Result<()> {
    let config = Config {
        n_threads: 2,
        max_frame_delay: 1,
        frame_size_limit: 3840 * 2160,              // Maksimum 4K kare boyutu (piksel)
        allocation_limit: Some(128 * 1024 * 1024),  // Maksimum 128 MiB çalışma belleği
        ..Config::default()
    };
    let mut decoder = Decoder::new(config)?;

    match decoder.send_packet(&Packet::new(payload)) {
        Ok(()) => {
            while let Some(frame) = decoder.receive_frame()? {
                println!(
                    "Kare: {}x{}, tepe bellek: {} bayt",
                    frame.width(),
                    frame.height(),
                    decoder.allocation_peak()
                );
            }
        }
        Err(Error::BudgetExceeded { requested, limit }) => {
            eprintln!("Bellek bütçesi aşıldı: istenen={requested}, sınır={limit}");
            decoder.reset();
        }
        Err(Error::Bitstream(msg)) => {
            eprintln!("Bozuk bit akışı: {msg}");
            decoder.reset();
        }
        Err(err) => return Err(err),
    }

    Ok(())
}
```

### 3. `libdav1d` Uyumlu C-ABI Kullanımı (`--features capi`)

6 resmî C başlığını (`include/dav1d/*.h`), `SONAME`/`install_name` tanımlı paylaşımlı kütüphaneyi (`libdav1d.so.7` / `libdav1d.7.dylib`), statik kütüphaneyi (`libdav1d.a`) ve `lib/pkgconfig/dav1d.pc` dosyasını içeren eksiksiz bir drop-in `libdav1d` (`1.5.5` / API `7.0.0`) öneki kurmak için resmî kurulum aracını kullanın:

```bash
cargo run --locked --release -p av1oxide --example install_capi_prefix -- /hedef/prefix
PKG_CONFIG_PATH=/hedef/prefix/lib/pkgconfig pkg-config --modversion --cflags --libs dav1d
```

İsterseniz ham paylaşımlı (`libav1oxide.so` / `.dylib` / `.dll`) ve statik (`libav1oxide.a`) kütüphaneleri doğrudan da üretebilirsiniz:

```bash
cargo rustc --release -p av1oxide --features capi --crate-type cdylib,staticlib
```

Herhangi bir C/C++ programını `<prefix>/include` (`#include <dav1d/dav1d.h>`) ve `pkg-config --cflags --libs dav1d` (veya `libdav1d.a` / `-ldav1d`) ile doğrudan bağlayabilirsiniz:

```c
#include <dav1d/dav1d.h>

int decode_obu_c(const uint8_t *obu_buf, size_t obu_len) {
    Dav1dSettings s;
    dav1d_default_settings(&s);
    s.n_threads = 4;

    Dav1dContext *c = NULL;
    if (dav1d_open(&c, &s) < 0) return -1;

    Dav1dData data = { 0 };
    uint8_t *dst = dav1d_data_create(&data, obu_len);
    memcpy(dst, obu_buf, obu_len);

    if (dav1d_send_data(c, &data) < 0) {
        dav1d_data_unref(&data);
        dav1d_close(&c);
        return -1;
    }

    Dav1dPicture pic = { 0 };
    while (dav1d_get_picture(c, &pic) == 0) {
        /* pic.data[0..3], pic.stride[0..2], pic.p.w, pic.p.h, pic.p.bpc */
        dav1d_picture_unref(&pic);
    }

    dav1d_close(&c);
    return 0;
}
```

### 4. Durağan `.avif`, Gain-Map ve Animasyonlu `.avis` Çözme (`av1oxide::avif`)

```rust
use av1oxide::Result;
use av1oxide::avif::{
    AvifDecodeConfig, AvifSequenceDecoder, decode_rgba8, decode_with, parse_info, probe,
};

fn avif_coz(avif_baytlari: &[u8]) -> Result<()> {
    if !probe(avif_baytlari) {
        return Ok(());
    }

    // Piksel çözmeden görüntü boyutlarını, renk tanımlayıcılarını, alfa, kazanç haritası ve metaveriyi incele.
    let info = parse_info(avif_baytlari)?;
    println!(
        "AVIF başlığı: {}x{}, {:?}, {:?}, alfa={}, gain_map={}",
        info.width, info.height, info.bit_depth, info.chroma_format, info.has_alpha, info.has_gain_map
    );

    // Doğrudan sıkı paketlenmiş 8-bit RGBA ([R, G, B, A, ...]) tamponuna çöz.
    let rgba = decode_rgba8(avif_baytlari)?;
    assert_eq!(rgba.pixels.len(), (rgba.width as usize) * (rgba.height as usize) * 4);

    // Açık iş parçacığı, bellek bütçesi ve isteğe bağlı ISO 21496-1 kazanç haritası ile çöz.
    let cfg = AvifDecodeConfig {
        n_threads: 4,
        max_pixels: 8192 * 8192,
        allocation_limit: Some(256 * 1024 * 1024),
        decode_gain_map: true,
        ..AvifDecodeConfig::default()
    };
    let planar = decode_with(avif_baytlari, &cfg)?;
    let _rgb16 = planar.to_rgb16()?;
    let _gain_map = planar.gain_map();

    // Animasyonlu .avis karelerini bellekte biriktirmeden akışlı olarak çöz.
    let mut seq = AvifSequenceDecoder::with_config(avif_baytlari, cfg)?;
    while let Some(frame) = seq.next_frame()? {
        let _frame_rgba = frame.image.to_rgba8()?;
    }
    Ok(())
}
```

### 5. IVF ve Annex-B Ayrıştırma (`av1oxide::container`)

```rust
use av1oxide::container::annexb::AnnexBDemuxer;
use av1oxide::container::ivf::IvfParser;
use av1oxide::{Config, Decoder, Packet, Result};

fn ivf_coz(ivf_baytlari: &[u8]) -> Result<()> {
    let mut parser = IvfParser::new(ivf_baytlari)?;
    let mut decoder = Decoder::new(Config::default())?;
    for pkt in &mut parser {
        let pkt = pkt?;
        decoder.send_packet(&Packet::with_timestamp(pkt.data, pkt.timestamp as i64))?;
        while let Some(_frame) = decoder.receive_frame()? {}
    }
    decoder.flush();
    while let Some(_frame) = decoder.receive_frame()? {}
    Ok(())
}

fn annexb_ayristir(annexb_baytlari: &[u8]) -> Result<Vec<Vec<u8>>> {
    AnnexBDemuxer::new(annexb_baytlari).demux_all()
}
```

### 6. Çalıştırılabilir Örnekler (`examples/`)

Depoda doğrudan çalıştırılabilen beş kullanım örneği bulunur:

- **[`examples/decode_obu.rs`](crates/av1oxide/examples/decode_obu.rs):** Ham AV1 OBU paketlerini zaman damgasıyla (`Packet::with_timestamp`) çözme, kare metaverisini ve düzlem satırlarını okuma:
  ```bash
  cargo run --release -p av1oxide --example decode_obu
  cargo run --release -p av1oxide --example decode_obu -- <dosya.obu>
  ```
- **[`examples/decode_ivf.rs`](crates/av1oxide/examples/decode_ivf.rs):** `container::ivf::IvfParser` ve çok-thread (`n_threads: 4, max_frame_delay: 2`) çözücü ile `.ivf` akışını kare kare çözme ve isteğe bağlı düzlemsel YUV dosyasına yazma:
  ```bash
  cargo run --release -p av1oxide --example decode_ivf
  cargo run --release -p av1oxide --example decode_ivf -- <girdi.ivf> [cikti.yuv]
  ```
- **[`examples/bounded_decoder.rs`](crates/av1oxide/examples/bounded_decoder.rs):** `frame_size_limit` ve `allocation_limit` ile bellek bütçesi sınırlandırma, bozuk paket yakalama ve `decoder.reset()` ile aynı çözücü örneğini kurtarma:
  ```bash
  cargo run --release -p av1oxide --example bounded_decoder
  ```
- **[`examples/c_abi_decode.rs`](crates/av1oxide/examples/c_abi_decode.rs):** `libdav1d` (`7.0.0`) C-ABI üzerinden uçtan uca çözme (`dav1d_default_settings` → `dav1d_open` → `dav1d_data_create` → `dav1d_send_data` → `dav1d_get_picture` → `dav1d_picture_unref` → `dav1d_close`):
  ```bash
  cargo run --release -p av1oxide --example c_abi_decode
  ```
- **[`examples/install_capi_prefix.rs`](crates/av1oxide/examples/install_capi_prefix.rs):** Drop-in `libdav1d` (`1.5.5` / API `7.0.0`) öneki (`include/dav1d/*.h`, `libdav1d.so.7` / `libdav1d.7.dylib`, `libdav1d.a`, `lib/pkgconfig/dav1d.pc`) kurulumu:
  ```bash
  cargo run --locked --release -p av1oxide --example install_capi_prefix -- /hedef/prefix
  ```
- **[`examples/decode_avif.rs`](crates/av1oxide/examples/decode_avif.rs):** `avif::parse_info` ile `.avif` başlıklarını inceleme ve `avif::decode` / `avif::decode_rgba8` ile düzlemsel ve 8-bit RGBA pikselleri çözme:
  ```bash
  cargo run --release -p av1oxide --example decode_avif
  cargo run --release -p av1oxide --example decode_avif -- <girdi.avif>
  ```

---

## 0.6.2 sürümünde performans ve dav1d eşdeğerliği

Bu ölçümler `0.6.2` sürümünü (çözücü kodu `a432746` commit'iyle aynı), `0.6.1` sürümünü (`38809d9`) ve [dav1d GitHub `master` revizyonu `114addd`](https://github.com/videolan/dav1d/commit/114adddfa8b6f783c3deff10fe61b112329f1810)'yi karşılaştırır. AMD Ryzen 9 9950X3D (Zen 5, AVX-512) üzerinde Linux `x86_64` ve Rust `1.100.1` ile alındı. Üç çözücü de aynı ölçüm aracında koştu: yalnız çözme çağrıları (paket gönderme ve kare alma) zamanlandı; dosya okuma, ayrıştırma ve özetleme ölçüme girmedi. Tek iş parçacığı iş yükleri tek çekirdeğe sabitlendi (`max_frame_delay = 1`) ve çözücüler dönüşümlü sırayla koştu. Her değer yedi koşunun (çok iş parçacıklı iş yüklerinde beş koşunun) ortancasıdır; toplamlar iş yükü ortancalarının toplamıdır. Tepe RSS, `/usr/bin/time`'ın bildirdiği süreç tepesidir. Her koşunun çıktı MD5'i dav1d ile aynıydı.

### Çıktı, uyarı ve hata eşdeğerliği

Argon kapsama paketi v2.1'in (3.921) ve `dav1d-test-data`'nın (783) 4.704 akışının tamamı dav1d `1.5.5` komut satırı aracıyla iki kez çözüldü: bir kez libdav1d'ye, bir kez de av1oxide C-ABI'sine (doğrudan yerine geçen `libdav1d.so.7` olarak kurulu) bağlı olarak. Her akışta çıkış kodu, çözülen bütün karelerin MD5'i ve stderr'e yazılan her satır (uyarılar, bilgi iletileri ve hatalar; yalnız zaman değerleri çıkarıldı) karşılaştırıldı. `--threads 1` ve `--threads 4` ile 4.704 akışın tamamı birebir eşleşti. Bu, 84.119 çözülmüş kareyi, iki çözücünün de aynı çıkış koduyla reddettiği 96 akışı ve aynı uyarı ve hataları basan 824 akışı (yaklaşık 9.100 satır) kapsar. Bu kümelerin dışındaki 57 akış da `--threads 1` ve `--threads 4` ile birebir eşleşti: MP4'ten IVF'ye yeniden kodlamadan aktarılan 44 gerçek dünya 8K AV1 kaydı, beş bozuk girdi örneği, dört test akışı ve dört oynatıcı örneği; toplam 38.307 kare.

Karşılaştırmanın bulduğu iki fark `0.6.2`'de düzeltildi. Segmentasyon açık ama hiçbir segment özelliği etkin değilken segment kimliği artık dav1d'nin işaretsiz sınırıyla türetiliyor (Argon `profile2_error/test286`). Varsayılan günlük geri çağrısı ve OBU hata iletileri artık dav1d'nin ifadelerini kullanıyor.

### Tek iş parçacığı, `t=1`, `mfd=1`

| İş yükü | `0.6.1` (ms) | `0.6.2` (ms) | dav1d (ms) | `0.6.2` / dav1d | `0.6.2` / `0.6.1` | Tepe RSS `0.6.2` / dav1d (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `422_oddheight` 64×63, 8 bit 4:2:2, film grain, 1 kare × 80 | 22,43 | 19,28 | 17,04 | 1,132× | 0,860× | 8,1 / 3,7 |
| `422_oddheight` 64×63, 10 bit 4:2:2, film grain, 1 kare × 80 | 22,84 | 19,35 | 18,21 | 1,063× | 0,847× | 8,6 / 4,0 |
| `vq002` 432×240, 8 bit 4:2:0, 10 kare × 5 | 139,15 | 113,59 | 101,86 | 1,115× | 0,816× | 10,6 / 5,5 |
| Argon `test10755` 1024×512, 10 bit 4:2:0, 8 kare × 3 | 62,42 | 47,78 | 36,65 | 1,304× | 0,766× | 15,5 / 11,5 |
| `film_grain-50` 352×288, 10 bit 4:2:0, 10 kare × 10 | 83,74 | 68,36 | 45,74 | 1,494× | 0,816× | 12,9 / 6,5 |
| Argon `test25` 7680×4320, 8 bit 4:4:4, film grain, 6 kare | 1.313,49 | 1.040,01 | 731,97 | 1,421× | 0,792× | 656,0 / 609,0 |
| Argon `test1472` 306×255, 8 bit 4:4:4, 9 kare × 5 | 14,00 | 10,37 | 6,73 | 1,542× | 0,741× | 10,1 / 5,2 |
| `ccvb_film_grain` 640×480, 8 bit 4:2:0, 100 kare | 134,06 | 93,37 | 63,89 | 1,461× | 0,697× | 15,0 / 9,2 |
| **Toplam** | **1.792,13** | **1.412,11** | **1.022,08** | **1,382×** | **0,788×** | |

19 akışlık korpus (`dav1d-test-data`, Syntax VQ akışları ve kesik bir akış) `0.6.2`'de 807,9 ms, `0.6.1`'de 1.073,6 ms, dav1d ile 591,8 ms sürdü (`0.6.2` / dav1d = 1,365×, `0.6.2` / `0.6.1` = 0,753×).

### Çok iş parçacıklı AV1

| İş yükü | `0.6.1` (ms) | `0.6.2` (ms) | dav1d (ms) | `0.6.2` / dav1d | `0.6.2` / `0.6.1` | Tepe RSS `0.6.2` / dav1d (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `vq002`, `t=8`, `mfd=1`, 10 geçiş | 254,66 | 216,41 | 252,03 | 0,859× | 0,850× | 11,3 / 7,0 |
| `film_grain-50` 10 bit, `t=8`, `mfd=1`, 15 geçiş | 126,00 | 100,57 | 71,43 | 1,408× | 0,798× | 13,5 / 7,5 |
| `ccvb_film_grain`, `t=8`, `mfd=1`, 3 geçiş | 336,38 | 250,31 | 189,04 | 1,324× | 0,744× | 15,6 / 10,2 |
| 10 bit tek renk, kare başına 1–32 karo, `t=16`, `mfd=0`, 15 geçiş | 196,96 | 160,83 | 127,12 | 1,265× | 0,817× | 148,7 / 283,4 |
| 10 bit tek renk, kare başına 1–32 karo, `t=16`, `mfd=4`, 15 geçiş | 203,58 | 162,62 | 130,69 | 1,244× | 0,799× | 151,6 / 285,9 |
| 8K 8 bit 4:4:4 film grain, kare başına 8–120 karo, `t=4` | 603,76 | 347,41 | 270,84 | 1,283× | 0,575× | 777,5 / 1.157,7 |
| 8K 8 bit 4:4:4 film grain, kare başına 8–120 karo, `t=8` | 359,31 | 227,82 | 191,50 | 1,190× | 0,634× | 783,2 / 1.416,9 |
| 8K 12 bit tek renk, kare başına 80–120 karo, `t=16`, 2 geçiş | 413,42 | 211,66 | 163,64 | 1,293× | 0,512× | 551,3 / 1.007,1 |
| **Toplam** | **2.494,07** | **1.677,64** | **1.396,28** | **1,202×** | **0,673×** | |

### Bellek

- Küçük ve orta boy akışlarda av1oxide'ın tepe RSS'i (8,1–15,6 MiB) dav1d'ninkinden (3,7–11,5 MiB) yüksek. Farkın çoğu, SIMD dağıtım tablolarıyla birlikte statik bağlanan daha büyük ikiliden gelir; çözücünün canlı yığını bunun küçük bir parçasıdır.
- Tek iş parçacıklı 8K 4:4:4 akışta tepe RSS 656,0 MiB, dav1d'de 609,0 MiB.
- Çok iş parçacıklı büyük kare ve çok karolu iş yüklerinde av1oxide, dav1d'nin tepe RSS'inin 0,52–0,67 katını kullanır (`t=4`'te 777,5 MiB'a karşı 1.157,7 MiB; 12 bit akışta 551,3 MiB'a karşı 1.007,1 MiB; 10 bit çok karolu akışta 148,7 MiB'a karşı 283,4 MiB).

### Kalan sürenin dağılımı

Örnekleme profilleri (10 kHz, çerçeve işaretçili derleme, 20 çözümün ortalaması, çözüm başına milisaniye) her örneği bir çözme aşamasına ait en içteki işleve atar. Örnekleme biraz süre eklediği için toplamlar süre tablosundan az farklıdır:

| `ccvb_film_grain` 8 bit aşaması | av1oxide (ms) | dav1d (ms) | Fark (ms) | Oran |
| --- | ---: | ---: | ---: | ---: |
| Hareket telafisi | 17,08 | 9,30 | +7,78 | 1,84× |
| CDEF | 14,02 | 8,01 | +6,01 | 1,75× |
| Referans MV arama | 14,35 | 11,30 | +3,06 | 1,27× |
| Entropi çözme (msac) | 11,14 | 8,51 | +2,63 | 1,31× |
| Ters dönüşüm | 3,45 | 1,13 | +2,33 | 3,06× |
| Döngü onarımı | 3,52 | 1,60 | +1,91 | 2,19× |
| memcpy/memset/ayırma | 2,07 | 0,41 | +1,66 | 5,05× |
| Blok ayrıştırma | 6,42 | 5,20 | +1,22 | 1,24× |
| Film grain | 7,92 | 6,73 | +1,18 | 1,18× |
| Deblock süzgeci | 5,19 | 4,25 | +0,94 | 1,22× |
| Kare kurulumu ve çıktı | 1,00 | 0,11 | +0,89 | 8,77× |
| Deblock maskeleri | 3,20 | 2,33 | +0,87 | 1,37× |
| Intra tahmin | 1,22 | 0,61 | +0,60 | 1,98× |
| Katsayı ayrıştırma | 3,18 | 3,39 | −0,21 | 0,94× |
| Yeniden kurma yapıştırıcısı | 1,55 | 2,06 | −0,52 | 0,75× |
| **Bütün çözüm** | **95,30** | **65,47** | **+29,83** | **1,46×** |

| Argon `test10755` 10 bit aşaması | av1oxide (ms) | dav1d (ms) | Fark (ms) | Oran |
| --- | ---: | ---: | ---: | ---: |
| Intra tahmin | 1,98 | 1,24 | +0,74 | 1,60× |
| Entropi çözme (msac) | 5,85 | 5,31 | +0,54 | 1,10× |
| Yeniden kurma yapıştırıcısı | 1,43 | 0,97 | +0,46 | 1,48× |
| Hareket telafisi | 0,57 | 0,20 | +0,37 | 2,79× |
| memcpy/memset/ayırma | 0,45 | 0,11 | +0,35 | 4,30× |
| Deblock süzgeci | 0,69 | 0,35 | +0,34 | 1,97× |
| Ters dönüşüm | 0,47 | 0,15 | +0,32 | 3,09× |
| CDEF | 1,30 | 1,09 | +0,22 | 1,20× |
| Blok ayrıştırma | 1,22 | 1,24 | −0,01 | 0,99× |
| Katsayı ayrıştırma | 1,03 | 1,33 | −0,30 | 0,77× |
| **Bütün çözüm** | **15,95** | **13,26** | **+2,69** | **1,20×** |

Katsayı ayrıştırma artık dav1d'den hızlı; entropi çözme, blok ayrıştırma ve referans MV arama dav1d'nin 1,0–1,3 katı içinde. `ccvb_film_grain` üzerinde donanım sayaçları, av1oxide'ın dav1d'nin yaklaşık iki katı komut ve üç katı dal çalıştırdığını, ama daha yüksek IPC ile çalıştırdığını gösteriyor. Blok sayıları ve ana çekirdeklerin çağrı sayıları (hareket telafisi, OBMC, CDEF 8×8 ve 4×4 blokları, döngü onarımı birimleri, palet blokları) dav1d ile birebir aynı; yani fark fazladan çağrıdan değil, çağrı başına yapılan işten geliyor. İstisna kenar öykünmesi (edge emulation): dav1d'den yaklaşık %30 daha sık çalışıyor. Kalan en büyük farklar hareket telafisi (çoğunlukla çekirdeklerin çevresindeki blok başı kurulum), CDEF (blok döngüsünde düzlem başı kurulum ve yazmaç taşmaları), çarpıtılmış hareket (warp), büyük ters dönüşümler, döngü onarımı (dav1d 16 bitlik toplamları paketlerken av1oxide 32 bitlik kutu toplamları kullanır) ve film grain gürültü ekleme (dav1d 8 bit bileşende 8 bitlik tahıl tablosu, av1oxide 16 bitlik tablo kullanır).

### Derleme yapılandırması

- Sürüm profili ince (thin) LTO ve `codegen-units = 1` kullanır. Tek kod üretim birimi, satır içi açma ve LTO içe aktarma kararlarını ilgisiz kod değişikliklerinden bağımsız kılar (16 birimde 10/12 bit yollarındaki değişiklikler 8 bit sıcak yolları çözüm başına 0,5–2,9 M komut kaydırıyordu); kod yerleşimi rastgeleleştirilmiş derlemelerde genel olarak daha yavaş değildi (`vq002` ve 12 bit film grain akışı daha hızlı, `ccvb_film_grain` değişmedi). Tam LTO daha önce ölçüldü ve `ccvb_film_grain` ile `film_grain-50`'de 0,4–0,9 ms yavaştı.
- Profil güdümlü derleme (PGO), ölçüm kümesi dışındaki akışlarla eğitildiğinde `test10755`'i yaklaşık 1,3 ms, 4:2:2 ve 4:4:4 film grain akışlarını %3,6–6,0 hızlandırdı, ama `vq002`'yi yaklaşık %0,5 yavaşlattı. Yukarıdaki sayılar PGO'suz varsayılan derlemeyle alındı.

### `0.6.1`'den bu yana değişenler

- `Config::allocation_limit` ayarlıyken ve kareler arası paralellikte (`n_fc > 1`) bellek bütçesi belirlenimlidir: her kare gönderimde en kötü durum sınırını ayırır, çıktı kuyruğu sınırlıdır (kuyruk doluysa `Decoder::send_packet` paketi tüketmeden `Error::TryAgain`, C-ABI `-EAGAIN` döner). Gereken sınır yaklaşık `n_fc` kare rezervasyonu kadardır: büyük karelerde (8K sınıfı) ve yüksek `n_fc`'de ölçülen değer `max_frame_delay = 1` için gerekenin 3–12 katıdır; bellek kısıtlı ortamlarda `max_frame_delay` düşürülebilir. `allocation_peak()` ile `P` / `P − 1` sözleşmesi bütçe ayarlı koşuda geçerlidir; sınırsız `n_fc > 1` koşuda tepe, karelerin ne zaman tüketildiğine bağlı olabilir.
- Çok iş parçacıklı çözme, son süzgeç aşamalarını (deblock, CDEF, döngü onarımı) ve karo birleştirmeyi kalıcı bir işçi havuzunda çalıştırır. Önceden her karenin her aşaması kendi iş parçacıklarını açıyordu; küçük karelerde bu, paralel işin kazandırdığından fazlasına mal oluyordu.
- Entropi çözme, uyarlanan her CDF'yi tek vektör saklamasıyla yazar; bu, bir sonraki sembolde oluşan yazma→yükleme iletimi (store-to-load forwarding) takılmasını kaldırır. Sembol aralık uçları ve boolean CDF güncellemeleri dalsız seçilir.
- Deblock, 16 sütunun maske ve süzgeç seviyelerini tek 16×16 bayt devrikle toplar, satırları dalsız yükler ve yazar. Süzgeç gövdeleri vektörlerini yazmaçlarda tutar.
- CDEF, satır sınırlarını blok penceresi başına bir kez denetler, süper bloktaki bütün 8×8 blokların yönünü süzmeden önce arar, kenarı eksik blokları da paketli AVX-512 çekirdeğinde süzer ve 8 bit çekirdeği `lzcnt` dizinli kaydırma tablosuyla doğrudan çağırır.
- 4, 8 ve 16 piksel genişliğindeki 8 bit bloklarda iki boyutlu hareket telafisi AVX-512 VNNI (`vpdpbusd`) kullanır. Bir eksende kesirli kayması sıfır olan bloklar o eksende kenar dolgusu istemez.
- 10 ve 12 bit yönlü intra tahmin 4×4 kenarlarını yazmaçta hazırlar. Palet renk sıralaması dalsızdır.
- 8 bit Wiener süzgeci dav1d'nin yöntemini izler, kendinden kılavuzlu onarım yatay toplamlarını birleştirir, 64 noktalı ters dönüşümün tek yarısı 16 şeritle tek geçişte çalışır, referans MV arama kare ızgarasını kareler arasında korur ve zamansal adayları dolgusuz saklar.
- Çıktı kareleri, çağıran yazana kadar referans kare tamponunu kopyasız paylaşır; sahipli çıktı tamponları çözücünün havuzuna döner. Çözücü sıfırlanınca havuz korunur.
- CDEF, her bloğun altındaki iki satırı kopyalamadan yerinde okur. 8 bit AVX-512 çekirdeği sabitlerini her 8×8 blokta bir kez kurar. 10 ve 12 bit bloklar her boyutta ve her kenar durumunda 4×4 dörtlük başına iki yazmaçlık komşuluk tablosu kullanır (`vpermi2w` ve `vpdpwssd`).
- Deblock kenarları yerinde süzer; iki yönde de 64 şeritli (8 bit) ve 32 şeritli (10 ve 12 bit) AVX-512 çekirdekleri kullanılır.
- Yönlü intra tahmin, kenar süzgecini ve kenar yukarı örneklemesini bütün bit derinliklerinde AVX-512 ile yapar; z2 satırları bayt permütasyonlarıyla kurulur.
- Kendinden kılavuzlu döngü onarımı a/b katsayılarını AVX-512 ile hesaplar.
- CDEF parametreleri blok döngüsünün dışında paketlenir; bu, her blokta oluşan bir store-forwarding takılmasını kaldırır. Karo CDF bağlamları yalnız onları güncelleyen karo için kopyalanır.
- `0.6.1`'den bu yana yapılan diğer değişiklikler hareket telafisinde iç blokları doğrudan referans kareden süzer, DSP tablolarını etkin CPU maskesine göre önbelleğe alır, 4×4 ve 8×8 CDEF satır paketlemesini azaltır, palet sıralamasında yalnız geçerli renkleri üretir, 8K karo hareket vektörü ızgaralarını, 8K C-ABI çıktı tamponlarını ve küçük AVIF ızgaralarındaki işçi havuzunu yeniden kullanır, AVIF dönüşümünü ve 8K kare paralelliğini iyileştirir.

## 0.6.0 performans ölçümleri

AMD Ryzen 9 9950X3D üzerinde Linux `x86_64` ve Rust `1.100.1` ile ölçüldü. Ölçülen çözücü kodu `c3cec51`, denetim öncesi sürüm `04272aa`. Karşılaştırma [dav1d GitHub `master` revizyonu `114addd`](https://github.com/videolan/dav1d/commit/114adddfa8b6f783c3deff10fe61b112329f1810) ile yapıldı. Tek iş parçacığında yedi, diğer iş yüklerinde beş dönüşümlü koşunun ortancası kullanıldı. Tek iş parçacığı toplamları akış başına ortancaların toplamıdır. Kare sayıları ve MD5 değerleri eşleşti.

### Tek iş parçacığı, `mfd=1`

| İş yükü | `0.5.1` (ms) | `0.6.0` (ms) | dav1d (ms) |
| --- | ---: | ---: | ---: |
| 19 akışlık korpus | 627,3 | 631,5 | 405,7 |
| 8 temsilci akış | 1.800,3 | 1.814,8 | 1.020,4 |

### Çok iş parçacıklı AV1

| İş yükü | `0.5.1` (ms) | Denetim öncesi (ms) | `0.6.0` (ms) | dav1d (ms) | `0.6.0` tepe RSS (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 10 bit monokrom, kare başına 1–32 karo, `t=16`, `mfd=0` | 211,4 | 288,3 | 208,1 | 127,4 | 164,0 |
| 10 bit monokrom, kare başına 1–32 karo, `t=16`, `mfd=4` | 211,0 | 291,3 | 196,8 | 124,8 | 161,0 |
| 8K 8 bit 4:4:4 film grain, kare başına 8–120 karo, `t=4` | 618,9 | 692,1 | 660,9 | 268,5 | 754,7 |
| 8K 8 bit 4:4:4 film grain, kare başına 8–120 karo, `t=8` | 344,4 | 468,7 | 417,6 | 189,6 | 948,0 |
| 8K 12 bit monokrom, kare başına 80–120 karo, `t=16` | 387,0 | 497,1 | 468,4 | 161,8 | 662,6 |

10 bit `test10103` akışında boyutları `1902×90` ile `6144×384` arasında değişen sekiz görünür kare var. `mfd=4` ile çözüm süresi denetim öncesine göre %32,4 azaldı. 12 bit monokrom 8K akışta tepe RSS, `v0.5.1` için 841,2 MiB ve `v0.6.0` için 662,6 MiB ölçüldü. dav1d tablodaki AV1 iş yüklerini daha kısa sürede tamamladı.

### AVIF çözme ve RGBA8 dönüşümü

| İş yükü | `0.5.1` (ms) | `0.6.0` (ms) | `0.6.0` tepe RSS (MiB) |
| --- | ---: | ---: | ---: |
| 156 AVIF, `t=4` | 2.180,1 | 2.159,4 | 127,6 |
| 4K AVIF, `t=8`, beş tekrar | 87,4 | 84,9 | 63,8 |

## Önceki sürümlerin performans ölçümleri

<details>
<summary>`v0.5.1` ve `v0.5.0` ayrıntılı tabloları, Apple M4 Pro dahil</summary>

Tüm ölçümler `%100` MD5 bit-birebir eşitlik altında `av1oxide` (`rustc 1.100.0 --release`, `opt-level = 3`, `lto = "thin"`, `strip = "symbols"`), referans C/ASM `dav1d 1.5.4` (`99f3354ed0b9b4bf3c7c9347318dbcc522c94af5`) ve referans C `libavif 1.4.2` (`b8551fe61aaf92733234efc5e11cdfac5a5f54b3` + `dav1d 1.5.4`) arasında gerçekleştirilmiştir. `.avif` için hem bit-birebir referans yapılandırması (`-DAVIF_LIBYUV=OFF`, `avoidLibYUV = AVIF_TRUE`, `BILINEAR`, `%100` MD5 paritesi) hem de varsayılan üretim yapılandırması (`libyuv` etkin, `avoidLibYUV = AVIF_FALSE`, `AUTOMATIC`) 3-aşamalı kırılımla (`parse`, `AV1 → YUV`, `YUVA → RGBA8`) birlikte raporlanmıştır. Dosya okuma, kapsayıcı ayrıştırma ve MD5 doğrulaması zamanlama penceresinin dışındadır; her iş yükü ve çözücü izole alt süreçlerde `5–7` dönüşümlü koşu ile yürütülüp ortanca (`p50`) duvar süresi, işletim sistemi Tepe RSS (`MiB`) ve `av1oxide` canlı yığın tepesi (`MiB`) raporlanmıştır. `x86_64` (`AMD Ryzen 9 9950X3D`) tabloları birleşik **`v0.5.1`** ölçümlerini; `aarch64` (`Apple M4 Pro`) bölümü ise doğrulanan **`v0.5.1` ARM64 NEON / P4** tek-thread, çekirdek paketi ve `libyuv 1913` 3-aşamalı AVIF ölçümlerini `v0.5.0` tam çok-thread referans tabanıyla birlikte içerir.

### 1. `x86_64` — AMD Ryzen 9 9950X3D (Zen 5, `16C / 32T`, `AVX-512ICL`, `v0.5.1`)

#### Tek-Thread (`n_threads = 1`, `max_frame_delay = 1`) Küme Özeti

| Küme | Akış / Kare | `av1oxide` Toplam (`ms`) | `dav1d` Toplam (`ms`) | Duvar Süresi Oranı (`av1oxide / dav1d`) | Geometrik Ortalama | Ortanca (`p50`) | Küme Maks. `av1oxide` Tepe RSS (`MiB`) | Küme Maks. `dav1d` Tepe RSS (`MiB`) | RSS Oranı (`av1oxide / dav1d`) | MD5 Eşitliği |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`korpus`** | `19` akış / `950` çözülen kare | `629,3 ms` | `430,9 ms` | **`1,461×`** | `1,504×` | `1,694×` | `14,82 MiB` (`6,42 MiB` canlı yığın) | `9,16 MiB` | `1,62×` | `19 / 19` (`%100`) |
| **`temsilci`** | `8` akış / `485` çözülen kare | `1 787,8 ms` | `1 064,1 ms` | **`1,680×`** | `1,528×` | `1,641×` | `656,50 MiB` (`635,86 MiB` canlı yığın) | `608,98 MiB` | `1,08×` | `8 / 8` (`%100`) |

#### Tek-Thread (`n_threads = 1`) Temsilci Akışlar Detayı

| Akış | Çözünürlük | Bit / Kroma | Kare | `av1oxide` (`ms/kare`) | `av1oxide` (`FPS`) | `dav1d` (`ms/kare`) | `dav1d` (`FPS`) | Süre Oranı (`av1oxide / dav1d`) | Skaler'e Göre Hızlanma | `av1oxide` Tepe RSS / Canlı Yığın (`MiB`) | `dav1d` Tepe RSS (`MiB`) | RSS Oranı (`av1oxide / dav1d`) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `422_oddheight_8b` | `64×63` | `8b` `4:2:2` | `80` | `0,282` | `3 551,1` | `0,254` | `3 943,7` | **`1,111×`** | `2,79×` | `7,46` / `0,28` | `3,66` | `2,04×` |
| `422_oddheight_10b` | `64×63` | `10b` `4:2:2` | `80` | `0,285` | `3 511,9` | `0,256` | `3 905,3` | **`1,112×`** | `2,98×` | `7,71` / `0,41` | `3,91` | `1,97×` |
| `vq002_inter_432x240` | `432×240` | `8b` `4:2:0` | `50` | `2,788` | `358,7` | `2,170` | `460,8` | **`1,285×`** | `4,19×` | `10,54` / `2,20` | `5,41` | `1,95×` |
| `test10755_cdef10_sb64` | `1024×512` | `10b` `4:2:0` | `24` | `2,555` | `391,4` | `1,653` | `605,1` | **`1,546×`** | `4,32×` | `16,93` / `8,21` | `11,39` | `1,49×` |
| `fg10_film_grain_50` | `352×288` | `10b` `4:2:0` | `100` | `0,812` | `1 230,9` | `0,468` | `2 136,6` | **`1,736×`** | `4,60×` | `12,31` / `4,21` | `6,39` | `1,93×` |
| `test25_8k_444_fg` | `7680×4320` | `8b` `4:4:4` | `6` | `218,926` | `4,6` | `125,933` | `7,9` | **`1,738×`** | `2,04×` | `656,50` / `635,86` | `608,98` | `1,08×` |
| `test1472_lr8_444` | `306×255` | `8b` `4:4:4` | `45` | `0,303` | `3 296,6` | `0,153` | `6 532,5` | **`1,982×`** | `4,17×` | `9,76` / `1,68` | `5,37` | `1,82×` |
| `ccvb_film_grain` | `640×480` | `8b` `4:2:0` | `100` | `1,333` | `750,1` | `0,658` | `1 518,7` | **`2,025×`** | `5,50×` | `14,71` / `6,42` | `9,14` | `1,61×` |

#### Çok-Thread (`AMD Ryzen 9 9950X3D`) AV1 Karşılaştırması

| Akış | Kip (`max_frame_delay`, `n_threads`) | `av1oxide` (`t=1`) | `av1oxide` (Çok-Thread) | `av1oxide` Öz-Hızlanma | `dav1d` (Çok-Thread) | Süre Oranı (`av1oxide / dav1d`) | `av1oxide` Tepe RSS / Canlı Yığın (`MiB`) | `dav1d` Tepe RSS (`MiB`) | RSS Oranı (`av1oxide / dav1d`) | MD5 Eşitliği |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `vq002_inter_gop` (`432×240`, `8b`, `10×10=100` kare) | `mfd=1, t=8` | `267,9 ms` | `255,9 ms` | `1,05×` | `246,2 ms` | **`1,04×`** | `10,49` / `2,23` | `6,72` | `1,56×` | `%100` |
| `fg10_film_grain_50` (`352×288`, `10b`, `10×15=150` kare) | `mfd=1, t=8` | `116,4 ms` | `123,1 ms` | `0,95×` | `73,6 ms` | **`1,67×`** | `13,25` / `4,69` | `6,97` | `1,90×` | `%100` |
| `ccvb_film_grain` (`640×480`, `8b`, `100×3=300` kare) | `mfd=1, t=8` | `379,2 ms` | `326,9 ms` | `1,16×` | `201,8 ms` | **`1,62×`** | `15,16` / `6,86` | `9,98` | `1,52×` | `%100` |
| `test10103_coklu_tile` (değişken boyut, `10b` monokrom, kare başına 1–32 karo, `8×15=120` kare) | `mfd=0, t=16` | `1 145,9 ms` | `213,6 ms` | **`5,37×`** | `145,6 ms` | **`1,47×`** | `172,60` / `77,42` | `275,86` | **`0,63×`** | `%100` |
| `test10103_coklu_tile` (değişken boyut, `10b` monokrom, kare başına 1–32 karo, `8×15=120` kare) | `mfd=4, t=16` | `1 145,9 ms` | `209,1 ms` | **`5,48×`** | `139,7 ms` | **`1,50×`** | `181,05` / `77,42` | `298,96` | **`0,61×`** | `%100` |
| `test25_8k_444_fg` (`7680×4320`, `8b` `4:4:4`, kare başına 8–120 karo + FG, `6` kare) | `mfd=0, t=8` | `1 296,8 ms` | `345,1 ms` | **`3,76×`** | `193,3 ms` | **`1,78×`** (`t=4`: `2,19×`) | `1 063,56` / `912,74` | `1 417,71` | **`0,75×`** (`t=4`: `0,86×`) | `%100` |
| `test25_8k_120_tile` (`7680×4320`, `12b` monokrom, kare başına 80–120 karo, `10×2=20` kare) | `mfd=0, t=16` | `1 379,1 ms` | `385,6 ms` | **`3,58×`** | `161,6 ms` | **`2,39×`** | `855,05` / `550,19` | `1 021,40` | **`0,84×`** | `%100` |

#### `.avif` Görüntü Çözme + `RGBA8` Dönüşümü (`av1oxide::avif` vs C `libavif 1.4.2 + dav1d 1.5.4`)

Bit-birebir referans karşılaştırması (`-DAVIF_LIBYUV=OFF`, `avoidLibYUV = AVIF_TRUE`, `BILINEAR`, `%100` `RGBA8` MD5 paritesi):

| İş Yükü | Görüntü / Kip | `av1oxide` Süre (`ms`) | C `libavif` (`libyuv=OFF`) Süre (`ms`) | Süre Oranı (`av1oxide / libavif`) | `av1oxide` Tepe RSS (`MiB`) | `av1oxide` Canlı Yığın (`MiB`) | C `libavif` Tepe RSS (`MiB`) | RSS Oranı (`av1oxide / libavif`) | `RGBA8` MD5 Eşitliği |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`avif_corpus_156_t4`** | `156` geçerli `.avif` görüntüsü, `n_threads = 4` (`1` tur) | `2 171,8 ms` | `2 477,9 ms` | **`0,876×`** | `125,50 MiB` | `51,69 MiB` | `103,31 MiB` | **`1,21×`** | `156 / 156` (`%100`) |
| **`avif_bbb_4k_t8`** | `bbb_4k.avif` (`3840×2160`), `n_threads = 8` (`5` tekrar) | `87,3 ms` | `274,6 ms` | **`0,318×`** | `63,43 MiB` | `43,53 MiB` | `51,43 MiB` | **`1,23×`** | `5 / 5` (`%100`) |

Üretim (`libyuv = ON`, `libyuv 1960`, `avoidLibYUV = AVIF_FALSE`, `AUTOMATIC`) karşılaştırması ve 3-aşamalı boru hattı kırılımı (`5` dönüşümlü tur):

| İş Yükü | Gerçekleştirim / Yapılandırma | `parse` (`ms`) | `AV1 → YUV` (`ms`) | `YUVA → RGBA8` (`ms`) | `temizlik` (`ms`) | Toplam (`ms`) | Oran (`libyuv=OFF` / `libyuv=ON`) | Tepe RSS (`MiB`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`avif_corpus_156_t4`** (`t=4`) | `av1oxide v0.5.1` (`AvifPrepared` + `to_rgba8`) | `0,70` | `2 008,99` | `176,19` | `0,11` | **`2 184,19`** | **`0,884×`** / **`1,146×`** | `136,39` (`25,72` yığın) |
| **`avif_corpus_156_t4`** (`t=4`) | `av1oxide v0.5.1` (`AvifPrepared` + `write_rgba8_into`, yeniden kullanımlı tampon) | `0,72` | `2 030,01` | `153,48` | `3,48` | **`2 185,98`** | **`0,884×`** / **`1,147×`** | `166,60` (`50,20` yığın) |
| **`avif_corpus_156_t4`** (`t=4`) | C `libavif 1.4.2` (`libyuv = OFF`, `BILINEAR`, bit-birebir) | `0,67` | `1 857,04` | `600,93` | `12,31` | `2 472,30` | `1,000×` / `1,297×` | `103,30` |
| **`avif_corpus_156_t4`** (`t=4`) | C `libavif 1.4.2` (`libyuv = ON`, `1960`, `AUTOMATIC`, üretim) | `0,65` | `1 831,14` | `59,47` | `11,89` | `1 905,82` | `0,771×` / `1,000×` | `113,99` |
| **`avif_bbb_4k_t8`** (`t=8, 5×`) | `av1oxide v0.5.1` (`AvifPrepared` + `to_rgba8`) | `0,10` | `58,89` | `29,38` | `0,01` | **`87,66`** | **`0,322×`** / **`1,665×`** | `63,58` (`43,50` yığın) |
| **`avif_bbb_4k_t8`** (`t=8, 5×`) | `av1oxide v0.5.1` (`AvifPrepared` + `write_rgba8_into`, yeniden kullanımlı tampon) | `0,10` | `66,55` | `23,35` | `3,29` | `92,86` | `0,341×` / `1,763×` | `108,61` (`62,34` yığın) |
| **`avif_bbb_4k_t8`** (`t=8, 5×`) | C `libavif 1.4.2` (`libyuv = OFF`, `BILINEAR`, bit-birebir) | `0,06` | `37,76` | `235,00` | `0,82` | `272,62` | `1,000×` / `5,177×` | `51,18` |
| **`avif_bbb_4k_t8`** (`t=8, 5×`) | C `libavif 1.4.2` (`libyuv = ON`, `1960`, `AUTOMATIC`, üretim) | `0,04` | `33,93` | `16,69` | `0,83` | `52,66` | `0,193×` / `1,000×` | `51,68` |

---

### 2. `aarch64` — Apple M4 Pro (`14C = 10P + 4E`, `NEON + DOTPROD`, `v0.5.1` ARM64 NEON / P4 ve `v0.5.0` Referansı)

#### Tek-Thread (`n_threads = 1`, `max_frame_delay = 1`) Küme Özeti (`v0.5.1` ARM64 NEON Film Grain + Intra Bağlamı vs. `v0.5.0`)

Apple M4 Pro P-çekirdeğinde `dav1d 1.5.4` ile `7` dönüşümlü turda doğrulandı (`%100` MD5 paritesi):

| Küme | `v0.5.0` (`ms` / `dav1d` Oranı) | `v0.5.1` ARM64 NEON (`ms` / `dav1d` Oranı) | `v0.5.0 → v0.5.1` Fark | `dav1d` Toplam (`ms`) | Öne Çıkan Akış Kazanımları (`v0.5.0 → v0.5.1`) | MD5 Eşitliği |
|---|---:|---:|---:|---:|---|---:|
| **`korpus`** (`19` akış / `950` kare) | `757,2 ms` (`1,515×`) | **`704,3 ms` (`1,409×`)** | **`-%7,03`** | `499,8 ms` | `ccvb_film_grain` `-%16,59` (`1,907×`), `b8-film_grain-50` `-%13,77` (`1,691×`), `b10-film_grain-50` `-%12,23` (`1,652×`) | `19 / 19` (`%100`) |
| **`temsilci`** (`8` akış / `485` kare) | `1 962,8 ms` (`1,695×`) | **`1 809,6 ms` (`1,563×`)** | **`-%7,97`** | `1 158,2 ms` | `ccvb_film_grain` `-%16,32` (`1,912×`), `fg10_film_grain_50` `-%10,66` (`1,683×`), `test25_8k_444_fg` `-%8,00` (`1,601×`) | `8 / 8` (`%100`) |

Apple M4 Pro çekirdek paketi ilerlemesi (`run_bench.py`, Mach-O `3 569 KiB`, `v0.5.0 → v0.5.1` P4): `av1_mt_tile_t1` `1 798,9 → 1 742,4 ms` (`-%3,1`), `av1_mt_tile_t16` `280,1 → 267,8 ms` (`-%4,4`, RSS `115,7 MiB`), `av1_8k_120tile_t16` `504,9 → 429,1 ms` (`-%15,0`, `p3`: `404,9 ms`, tahsis `-%66,9`), `avif_corpus_156_t4` `2 311,7 → 2 208,2 ms` (`-%4,5`, canlı yığın `74,5 → 51,4 MiB`, RSS `264,7 → 226,1 MiB`), `avif_bbb_4k_t8` `72,1 → 70,7 ms` (`-%1,9`, RSS `134,0 → 119,9 MiB`).

#### Tek-Thread (`n_threads = 1`) Taban Detayı (`v0.5.0`, `NEON + DOTPROD`)

| Akış | Çözünürlük | Bit / Kroma | Kare | `av1oxide` (`ms/kare`) | `av1oxide` (`FPS`) | `dav1d` (`ms/kare`) | `dav1d` (`FPS`) | Süre Oranı (`av1oxide / dav1d`) | Skaler'e Göre Hızlanma | `av1oxide` Tepe RSS / Canlı Yığın (`MiB`) | `dav1d` Tepe RSS (`MiB`) | RSS Oranı (`av1oxide / dav1d`) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `422_oddheight_8b` | `64×63` | `8b` `4:2:2` | `80` | `0,297` | `3 367,3` | `0,272` | `3 676,3` | **`1,092×`** | `1,54×` | `4,25` / `0,28` | `2,91` | `1,46×` |
| `422_oddheight_10b` | `64×63` | `10b` `4:2:2` | `80` | `0,335` | `2 981,4` | `0,300` | `3 327,8` | **`1,116×`** | `1,58×` | `4,52` / `0,41` | `3,00` | `1,51×` |
| `vq002_inter_432x240` | `432×240` | `8b` `4:2:0` | `50` | `3,204` | `312,2` | `2,561` | `390,5` | **`1,251×`** | `2,50×` | `7,44` / `2,21` | `5,08` | `1,46×` |
| `test10755_cdef10_sb64` | `1024×512` | `10b` `4:2:0` | `24` | `2,839` | `352,2` | `2,038` | `490,8` | **`1,393×`** | `2,55×` | `15,36` / `8,25` | `11,56` | `1,33×` |
| `fg10_film_grain_50` | `352×288` | `10b` `4:2:0` | `100` | `0,971` | `1 030,4` | `0,527` | `1 897,5` | **`1,842×`** | `3,03×` | `9,30` / `4,22` | `6,02` | `1,55×` |
| `test25_8k_444_fg` | `7680×4320` | `8b` `4:4:4` | `6` | `229,213` | `4,4` | `131,818` | `7,6` | **`1,739×`** | `1,73×` | `666,14` / `644,75` | `610,30` | `1,09×` |
| `test1472_lr8_444` | `306×255` | `8b` `4:4:4` | `45` | `0,363` | `2 753,6` | `0,212` | `4 725,9` | **`1,716×`** | `2,42×` | `6,91` / `1,78` | `4,98` | `1,39×` |
| `ccvb_film_grain` | `640×480` | `8b` `4:2:0` | `100` | `1,968` | `508,2` | `0,876` | `1 142,2` | **`2,247×`** | `2,96×` | `12,16` / `6,41` | `8,88` | `1,37×` |

#### Çok-Thread (`Apple M4 Pro`) AV1 Karşılaştırması

| Akış | Kip (`max_frame_delay`, `n_threads`) | `av1oxide` (`t=1`) | `av1oxide` (Çok-Thread) | `av1oxide` Öz-Hızlanma | `dav1d` (Çok-Thread) | Süre Oranı (`av1oxide / dav1d`) | `av1oxide` Tepe RSS / Canlı Yığın (`MiB`) | `dav1d` Tepe RSS (`MiB`) | RSS Oranı (`av1oxide / dav1d`) | MD5 Eşitliği |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `vq002_inter_gop` (`432×240`, `8b`, `10×10=100` kare) | `mfd=1, t=4` | `317,4 ms` | `289,4 ms` | `1,10×` | `240,4 ms` | **`1,20×`** | `8,44` / `2,25` | `5,97` | `1,41×` | `%100` |
| `fg10_film_grain_50` (`352×288`, `10b`, `10×15=150` kare) | `mfd=1, t=8` | `144,1 ms` | `130,7 ms` | `1,10×` | `75,0 ms` | **`1,74×`** | `13,44` / `4,71` | `7,97` | `1,69×` | `%100` |
| `ccvb_film_grain` (`640×480`, `8b`, `100×3=300` kare) | `mfd=1, t=8` | `584,6 ms` | `440,9 ms` | `1,33×` | `205,7 ms` | **`2,14×`** | `16,83` / `7,00` | `11,02` | `1,53×` | `%100` |
| `test10103_coklu_tile` (değişken boyut, `10b` monokrom, kare başına 1–32 karo, `8×15=120` kare) | `mfd=0, t=14` | `1 344,8 ms` | `205,6 ms` | **`6,54×`** | `136,9 ms` | **`1,50×`** | `103,72` / `67,50` | `104,89` | **`0,99×`** | `%100` |
| `test10103_coklu_tile` (değişken boyut, `10b` monokrom, kare başına 1–32 karo, `8×15=120` kare) | `mfd=4, t=14` | `1 344,8 ms` | `205,5 ms` | **`6,54×`** | `137,8 ms` | **`1,49×`** | `103,16` / `67,19` | `104,73` | **`0,98×`** | `%100` |
| `test25_8k_444_fg` (`7680×4320`, `8b` `4:4:4`, kare başına 8–120 karo + FG, `6` kare) | `mfd=0, t=14` | `1 383,0 ms` | `140,2 ms` | **`9,87×`** | `69,3 ms` | **`2,02×`** | `1 413,62` / `1 140,47` | `1 398,67` | **`1,01×`** (`t=8`: `0,90×`) | `%100` |
| `test25_8k_120_tile` (`7680×4320`, `12b` monokrom, kare başına 80–120 karo, `10×2=20` kare) | `mfd=0, t=14` | `1 347,1 ms` | `213,5 ms` | **`6,31×`** | `98,2 ms` | **`2,17×`** | `1 031,45` / `810,51` | `1 097,81` | **`0,94×`** | `%100` |

#### `.avif` Görüntü Çözme + `RGBA8` Dönüşümü (`Apple M4 Pro`)

Bit-birebir referans karşılaştırması (`v0.5.0`, `-DAVIF_LIBYUV=OFF`, `%100` `RGBA8` MD5 paritesi):

| İş Yükü | Görüntü / Kip | `av1oxide` Süre (`ms`) | C `libavif` (`libyuv=OFF`) Süre (`ms`) | Süre Oranı (`av1oxide / libavif`) | `av1oxide` Tepe RSS (`MiB`) | `av1oxide` Canlı Yığın (`MiB`) | C `libavif` Tepe RSS (`MiB`) | RSS Oranı (`av1oxide / libavif`) | `RGBA8` MD5 Eşitliği |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`avif_corpus_156_t4`** | `156` geçerli `.avif` görüntüsü, `n_threads = 4` (`1` tur) | `2 353,9 ms` | `2 636,1 ms` | **`0,893×`** | `266,45 MiB` | `82,33 MiB` | `205,11 MiB` | **`1,30×`** | `156 / 156` (`%100`) |
| **`avif_bbb_4k_t8`** | `bbb_4k.avif` (`3840×2160`), `n_threads = 8` (`5` tekrar) | `80,2 ms` | `225,4 ms` | **`0,356×`** | `82,14 MiB` | `43,52 MiB` | `51,28 MiB` | **`1,60×`** | `5 / 5` (`%100`) |

Üretim (`libyuv = ON`, sistem `libyuv 1913` NEON, `AUTOMATIC`) karşılaştırması ve 3-aşamalı boru hattı kırılımı (`Apple M4 Pro`, `5` dönüşümlü tur):

| İş Yükü | Gerçekleştirim / Yapılandırma | `parse` (`ms`) | `AV1 → YUV` (`ms`) | `YUVA → RGBA8` (`ms`) | Toplam (`ms`) | Oran (`libyuv=OFF` / `libyuv=ON`) | Tepe RSS (`MiB`) |
|---|---|---:|---:|---:|---:|---:|---:|
| **`avif_corpus_156_t4`** (`t=4`) | `av1oxide` (`NEON` şerit-paralel) | `0,32` | `2 212,93` | `124,22` | **`2 337,56`** | **`0,922×`** / **`1,220×`** | `218,22` (`58,47` yığın) |
| **`avif_corpus_156_t4`** (`t=4`) | C `libavif 1.4.2` (`libyuv = OFF`, `BILINEAR`, bit-birebir) | `0,67` | `1 862,09` | `673,17` | `2 534,57` | `1,000×` / `1,322×` | `195,23` |
| **`avif_corpus_156_t4`** (`t=4`) | C `libavif 1.4.2` (`libyuv = ON`, `1913`, `AUTOMATIC`, üretim) | `0,64` | `1 866,93` | `49,34` | `1 916,77` | `0,756×` / `1,000×` | `201,59` |
| **`avif_bbb_4k_t8`** (`t=8, 5×`) | `av1oxide` (`NEON` şerit-paralel) | `0,04` | `59,34` | `17,86` | **`77,24`** | **`0,366×`** / **`1,880×`** | `75,28` (`43,52` yığın) |
| **`avif_bbb_4k_t8`** (`t=8, 5×`) | C `libavif 1.4.2` (`libyuv = OFF`, `BILINEAR`, bit-birebir) | `0,05` | `29,48` | `181,77` | `211,10` | `1,000×` / `5,137×` | `51,30` |
| **`avif_bbb_4k_t8`** (`t=8, 5×`) | C `libavif 1.4.2` (`libyuv = ON`, `1913`, `AUTOMATIC`, üretim) | `0,05` | `29,04` | `11,87` | `41,10` | `0,195×` / `1,000×` | `51,50` |

---

### 3. Süre ve Bellek Farkının Teknik Analizi

#### Çalışma Zamanı Hızını Etkilemeyen Kontroller (`~%0` Etki)

- Bellek bütçesi ve kare boyutu kontrolleri (`Config::allocation_limit`, `Config::frame_size_limit`) piksel veya blok döngülerinin içinde değil, yalnızca kare ve tampon tahsisi sırasında çalıştırılır; kare çözme hızı üzerinde ölçülebilir bir etkisi yoktur.

#### `dav1d` ile AV1 Süre Farkının Ölçülmüş Teknik Nedenleri (`~1,41×–1,68×`)

- **Dizi Sınır Kontrolleri (Çözme süresinin `%23–%50`'si):** Yüksek çözünürlüklü karelerde milyonlarca `4×4` / `8×8` blok ve komşuluk tablosu gezilir. C `dav1d` bu yapılara sınır kontrolsüz ham işaretçi aritmetiğiyle (`ptr += offset`) erişirken, `av1oxide` içinde DSP dışındaki tüm çözücü çekirdeği `#![forbid(unsafe_code)]` altında derlenir ve her dilim erişiminde (`slice[i]`) çalışma zamanı sınır kontrolü yürütülür (iki tarafta da SIMD kapatıldığında saf C ile saf Rust arasında ölçülen `~1,65×–1,71×` oranının temel kaynağıdır).
- **SIMD Giriş Doğrulaması ve Sıfır Taşan Okuma (`~2–5 ns` / çağrı):** C `dav1d` Assembly rutinleri girişte uzunluk kontrolü yapmaz ve tampon sonundan dışarı 16–64 bayt dolgu bölgesine taşan okuma (over-read) gerçekleştirir. `av1oxide` içindeki her SIMD fonksiyonu girişte dilim boyutu önkoşullarını doğrular ve dilim sınırlarının dışına okuma yapmamak için kenarlarda maskeli/sınırlı yükleme kullanır; `10–20 ns` süren küçük (`4×4`) blok çağrılarında bu doğrulama `%15–%25` ek süre oluşturur.
- **El Yazısı Assembly ve Derleyici (`LLVM`) Kod Üretimi:** `dav1d` yaklaşık `265 bin` satır el yazısı NASM/GAS Assembly kullanarak standart fonksiyon çağrı kurallarını (ABI) atlayıp CPU bayrak yazmaçlarını ve 32 adet `zmm` yazmacını doğrudan yönetir; `av1oxide` ise kararlı Rust `core::arch` intrinsiklerini standart LLVM ABI çerçevesi üzerinden derler.

#### Bellek (`Peak RSS`) ve `.avif` Davranışının Teknik Nedenleri

- **Tek-Thread Taban İzi ve İkili Kod Sayfaları (Küçük akışlarda `1,33×–2,04×` RSS):** Küçük ve orta çözünürlüklü akışlarda (`16×16` – `640×480`) `av1oxide` canlı yığın kullanımı her iki mimaride `0,28–8,25 MiB` iken işletim sistemi süreç yerleşik küme boyutu (`x86_64` Linux üzerinde `7,5–16,9 MiB`, macOS `aarch64` üzerinde `4,2–15,4 MiB`), C `dav1d` ikilisine kıyasla statik bağlanan Rust çalışma zamanı ile SIMD dağıtım kod sayfalarını (`x86_64` ELF: `10,3 MiB`, `aarch64` Mach-O: `3,5 MiB`) içerir.
- **8K Şerit Bazlı Film Grain, Dalgalı Karo Çözümü ve Anahtar Kare `RefMvs`/`tmvs` Atlaması (Tek-thread `1,08×–1,09×`, çok-thread `0,75×–1,01×` RSS):** `Key`/`Intra` karelerde kullanılmayan `RefMvs::grid` ve `tmvs` tahsislerinin atlanması, tam kare `pre_cdef` kopyası yerine `4` satırlık `LrCdefBackup` şerit sınır tamponu, paralel şeritli yerinde `LoopFilter`/`CDEF`/`LR` süzmesi ve dalgalı karo planlaması sayesinde `test25_8k_444_fg` (`7680×4320`, `4:4:4` + FG) çok-thread Tepe RSS değeri `x86_64` `t=8` üzerinde `1 063,6 MiB` (`0,75×`, `345,1 ms` / `dav1d` karşısında `1,78×`), `test25_8k_120_tile` (`t=16` `x86_64`) çözme süresi ise `v0.5.0`'daki `477,7 ms` (`2,83×`) düzeyinden `385,6 ms` (`2,39×`, canlı yığın `550,2 MiB`, Tepe RSS `855,1 MiB` / `dav1d` karşısında `0,84×`) düzeyine inmiştir.
- **Çok-Karolu Akışlarda Paylaşımlı Geçici Havuz (`x86_64` Üzerinde `0,61×–0,63×`, `Apple M4 Pro` Üzerinde `0,98×–0,99×` RSS):** `test10103_coklu_tile` akışında (10 bit monokrom, kare başına 1–32 karo) `av1oxide` Linux `x86_64` (`t=16`) üzerinde `172,6–181,1 MiB` (`77,4 MiB` canlı yığın; `dav1d`: `275,9–299,0 MiB`, `0,61×–0,63×`) ve `Apple M4 Pro` (`t=14`) üzerinde `103,2–103,7 MiB` (`67,2–67,5 MiB` canlı yığın; `dav1d`: `104,7–104,9 MiB`, `0,98×–0,99×`) Tepe RSS kullanır; bunun nedeni her kare bağlamı için tam karo/katsayı arenalarını peşin tahsis etmek yerine sınırlı `ScratchPool` işçi yuvalarının ve `DecodeBufPool` düzlemlerinin talep üzerine paylaşılmasıdır.
- **`.avif` Doğal `u8` Düzlemler, `libyuv=OFF` vs. `libyuv=ON` ve Aşama Kırılımı:** `8-bit` AVIF kanallarının doğal `u8` (`AvifPlane::U8`) olarak saklanması ve özelleştirilmiş `(9, 3, 3, 1)/16` satır-çifti YUVA→RGB dönüşümünün `std::thread::scope` şeritleriyle paralelleştirilmesi sonucunda `x86_64` üzerinde `avif_corpus_156_t4` süresi `2 171,8 ms` (`libyuv=OFF` C `libavif` karşısında `0,876×`, Tepe RSS `125,5 MiB` / `1,21×`, canlı yığın `51,7 MiB`) ve `avif_bbb_4k_t8` süresi `87,3 ms` (`libyuv=OFF` karşısında `0,318×`, Tepe RSS `63,4 MiB` / `1,23×`) olmuştur. C `libavif` tarafında el yazısı `libyuv` SIMD Assembly (`x86_64`'te `1960`, Apple M4 Pro'da `1913`) etkinleştirildiğinde `YUVA → RGBA8` aşaması `x86_64` korpusta `600,93 ms` → `59,47 ms`, M4 Pro korpusta `673,17 ms` → `49,34 ms` değerine düşer; bu üretim referansına karşı `%100 #![forbid(unsafe_code)]` `av1oxide::avif` toplamda `avif_corpus_156_t4` üzerinde `1,146×` (`x86_64`) ve `1,220×` (M4 Pro), `avif_bbb_4k_t8` üzerinde ise `1,665×` (`x86_64`) ve `1,880×` (M4 Pro) oranındadır.

---

</details>

## Lisans

[BSD-2-Clause](LICENSE)
