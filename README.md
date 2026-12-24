# av1oxide (`v0.6.2`)

**English** | [Türkçe](README.tr.md)

`av1oxide` is a **100% stable-Rust** (`rustc 1.101.0`, Edition 2024) reimplementation of the VideoLAN [`dav1d`](https://code.videolan.org/videolan/dav1d) (`1.5.5`) AV1 video decoder with **no external codec or media dependencies**, optional **`#![no_std] + alloc`** support, a **`libdav1d` (`1.5.5` / API `7.0.0`) drop-in binary-compatible C-ABI layer**, and a **pure-Rust `.avif` / `.avis` image and sequence decoder layer**.

- **Profiles & Bit Depths:** Main (`0`), High (`1`), Professional (`2`); `8-bit`, `10-bit`, `12-bit`; `4:2:0`, `4:2:2`, `4:4:4`, and `Monochrome` (`4:0:0`).
- **AV1 Pipeline:** OBU parsing, Sequence/Frame Headers, MSAC arithmetic entropy decoder, inverse transforms (`ITX`), intra prediction (`IPRED`, CfL, Palette), motion compensation (`MC`, Warp, Superres/Resize, IntraBC, `REFMVS`), in-loop filters (`LF`, `CDEF`, `LR` Wiener/SGR with `4`-row `LrCdefBackup`), and strip-based (`32`-row) Film Grain (`FG`) synthesis.
- **Bit-Exact Conformance:** All **2,781 streams** from Argon Streams v2.1.1 and `dav1d-test-data` matched the reference MD5 digests on Linux `x86_64` with one and four threads. Each run produced **30,010 visible output frames**.
- **Capability-Token SIMD (`767` DSP Slots):**
  - `x86_64` (`SSE2`, `SSSE3`, `SSE4.1`, `AVX2`, `AVX-512ICL`): `767 / 767` (`100%`) SIMD slots
  - `aarch64` (`NEON`, `DOTPROD`): `767 / 767` (`100%`) SIMD slots
  - `wasm32` (`+simd128`): `682 / 767` (`88.9%`) SIMD slots under `100% #![forbid(unsafe_code)]` (`1.88×–2.40×` speedup vs. scalar WASM in Node.js and Deno; `0` `v128` instructions in scalar builds)
  - Secondary architectures (`arm32`, `riscv64`, `loongarch64`, `powerpc64le`): `100%` safe bit-exact scalar fallback
- **Multithreading & Memory Budgets:** Intra-frame (`Tile`, superblock row, in-loop filter) and inter-frame (`FrameSlot`) parallelism (`Config::n_threads`, `Config::max_frame_delay`), recycled plane pools (`DecodeBufPool`), and pre-allocation pixel and memory limits (`Config::frame_size_limit`, `Config::allocation_limit`).
- **Optional `#![no_std] + alloc` (`default = ["std"]`):** Compiling with `--no-default-features` builds the complete single-thread AV1 + AVIF decoder against `core + alloc` with zero `std` dependencies (verified on `wasm32-unknown-unknown`, `aarch64`, `armv7`, and `riscv64gc`).
- **Container Helpers (`container`):** `100% #![forbid(unsafe_code)]` zero-copy IVF (`container::ivf::{IvfParser, IvfReader}`) and AV1 Annex-B (`container::annexb::{AnnexBDemuxer, read_leb128}`) demuxers.
- **`libdav1d` (`1.5.5` / API `7.0.0`) Drop-In C-ABI (`capi`):** Implements all 19 official `DAV1D_API` functions (`dav1d_open`, `dav1d_send_data`, `dav1d_get_picture`, `dav1d_apply_grain`, `dav1d_parse_sequence_header`, etc.), ships the official `include/dav1d/*.h` headers, and declares `[package.metadata.capi]` / `dav1d.pc` metadata — verified by dynamically linking unmodified C `libavif 1.4.2` against `libdav1d.so.7` (Linux `x86_64`) and `libdav1d.7.dylib` (macOS `arm64`) (`162 / 162` corpus parity) and an independent multithreaded C IVF client.
- **Pure-Rust `.avif` / `.avis` Reader (`avif`):** `100% #![forbid(unsafe_code)]` ISOBMFF/HEIF/MIAF/AVIF parser with native `u8` 8-bit plane storage (`AvifPlane::U8`/`U16`) and strip-parallel YUVA→RGB conversion, single `av01` items, multithreaded `grid` tile stitching, `iden` chains, auxiliary alpha (`auxl`/`auxC`), `clap`/`irot`/`imir` transforms, ISO 21496-1 / Ultra HDR `tmap` Gain-Map (`9 / 9` parity), streaming animated `.avis` decoding (`AvifSequenceDecoder`, `6 / 6` animated streams + `nth_frame` seeking), `ICC`/`Exif`/`XMP` metadata (including bounded `defl`/`zlib`/`gzip` compressed HEIF metadata and `cmin` boxes under `std`), and linear + nonlinear ITU-T H.273 conversions (`ICtCp` `mc = 14` PQ/HLG and `BT.2020 CL` `mc = 10`, alongside `RGB8`/`RGBA8`/`RGB16`/`RGBA16`). Across the reference C `libavif 1.4.2` corpus, 156 still images and 6 animated sequences matched bit for bit. Both decoders rejected the same six still files. All nine gain maps matched.
- **Separate `image` Ecosystem Adapter (`av1oxide-image`):** Workspace crate [`crates/av1oxide-image`](crates/av1oxide-image/README.md) (`v0.2.1`, `100% #![forbid(unsafe_code)]`) provides `image::ImageDecoder` (`Rgb8`/`Rgba8`/`Rgb16`/`Rgba16`, `icc_profile`, `exif_metadata`, `xmp_metadata`, `Limits`) and `register_decoding_hook` without adding `image` to `av1oxide`'s dependency graph.

---

## What's new in 0.6.2

- Faster decoding. Across the eight single-thread benchmark workloads, decode time is 1.382× dav1d's and 0.788× that of `0.6.1`; across the eight multithreaded workloads it is 1.202× dav1d's and 0.673× that of `0.6.1`. `vq002` at `t=8` now decodes faster than dav1d. See [Performance and dav1d parity in 0.6.2](#performance-and-dav1d-parity-in-062).
- Multithreaded decoding runs the post-filter stages on a persistent worker pool instead of spawning threads for every stage of every frame.
- Output, warning and error parity with dav1d was re-verified on 4,761 streams (the Argon v2.1 suite, `dav1d-test-data` and 57 additional real-world 8K and edge-case streams) with `--threads 1` and `--threads 4`.
- No public API changes.

## What's new in 0.6.1

- C ABI allocation failures return `-ENOMEM` or `NULL`. A failed wrap leaves buffer ownership with the caller. The installed `dav1d.pc` reports version `1.5.5` and the C ABI reports API `7.0.0`.
- Tile and output planes use fallible zeroed allocation. Contiguous output planes are copied in one operation. On Linux x86_64, median decode time fell by 21.1% for the 8K 12-bit workload and by 15.4% and 9.3% for the 8K 4:4:4 workload at eight and four threads, respectively.
- `av1oxide-image 0.2.1` requires `av1oxide 0.6.1` or later in the 0.6 series.

## What's new in 0.6.0

- Tile scheduling uses frame geometry and per-worker scratch size to balance parallel decoding with peak memory. AVIS retries rebuild reference frames from the keyframe after a temporary allocation error.
- `dav1d_apply_grain` uses the allocator attached to the source picture. `dav1d_version()` reports the Cargo package version and `dav1d_version_api()` reports API 7.0.0.
- When using `msac-trace`, keep `trace::SuppressGuard` on the thread that creates it. Applications using `av1oxide-image 0.2` with `AvifDecodeConfig` or `AvifInfo` should use `av1oxide 0.6` for those types.

## Dependency Policy

`av1oxide` does not depend on any third-party codec, image, multimedia, or C media library crates; all AV1 bitstream/entropy/DSP decoding, ISOBMFF/AVIF/IVF/Annex-B container parsing, ITU-T H.273 color conversion, and `libdav1d` C-ABI layers are implemented in-tree. All external dependencies are strictly isolated as internal implementation details (`pub(crate)` / private); no types from any dependency crate are re-exported or exposed in `av1oxide`'s public (`pub`) API.

The decoder uses these crates for low-level concurrency, allocation, data structures, and decompression. It disables their default features.

| Crate | Version | License | Source | Features (`default-features = false`) | Purpose in `av1oxide` | Unsafe / Native Code |
|---|---|---|---|---|---|---|
| `bytemuck` | `1.25` (`1.25.2`) | `Zlib OR Apache-2.0 OR MIT` | [Lokathor/bytemuck](https://github.com/Lokathor/bytemuck) | `["extern_crate_alloc"]` | Fallible zeroed allocation for decoder planes and grids | Pure Rust (allocator wrapper uses `unsafe`, 0 C files) |
| `crossbeam-utils` | `0.8` (`0.8.23`) | `MIT OR Apache-2.0` | [crossbeam-rs/crossbeam](https://github.com/crossbeam-rs/crossbeam) | `[]` (`std` enabled via `av1oxide/std`) | `CachePadded` cache-line isolation (`thread::TaskBatch`, `thread::ScratchPool`, `frame::butce::Butce`), `AtomicCell` (`no_std` sync), and `Backoff` in lock-free CAS loops | Pure Rust (internal atomic/alignment `unsafe`, `0` C code) |
| `parking_lot` | `0.12` (`0.12.5`) | `MIT OR Apache-2.0` | [Amanieu/parking_lot](https://github.com/Amanieu/parking_lot) | `[]` (optional: `std` & `not(target_arch = "wasm32")`) | Non-poisoning compact userspace `Mutex` and `Condvar` (`sync`) across `thread::WorkerPool`, `thread::FrameSlot`, `api::Decoder`, and `decode::intra` | Pure Rust + OS futex / `libc` syscall binding on non-Wasm (`0` compiled C files) |
| `rayon-core` | `1.13` (`1.13.0`) | `MIT OR Apache-2.0` | [rayon-rs/rayon](https://github.com/rayon-rs/rayon) | `[]` (optional with native `std`) | Reusable scoped workers for AVIF grid tiles | Pure Rust (internal `unsafe` for scoped job scheduling, 0 C files) |
| `memchr` | `2` (`2.8.3`) | `Unlicense OR MIT` | [BurntSushi/memchr](https://github.com/BurntSushi/memchr) | `[]` | SIMD/SWAR search for NUL-terminated ISOBMFF strings (`avif::boxes`) | Pure Rust (internal SIMD/pointer `unsafe`, `0` C code) |
| `rustc-hash` | `2` (`2.1.3`) | `Apache-2.0 OR MIT` | [rust-lang/rustc-hash](https://github.com/rust-lang/rustc-hash) | `[]` | DSP dispatch setup and AVIF item IDs in `no_std` builds | Safe Rust (`0` `unsafe` blocks, `0` C code) |
| `indexmap` | `2` (`2.14.2`) | `Apache-2.0 OR MIT` | [indexmap-rs/indexmap](https://github.com/indexmap-rs/indexmap) | `[]` | Order-preserving $O(1)$ hash tables and sets (`IndexMap`, `IndexSet` over Miri-verified `hashbrown`) as the single hash table engine (`avif::boxes`, `avif::decode`, `dsp`) | Pure Rust (`indexmap` `#![forbid(unsafe_code)]` over Miri-verified `hashbrown`, `0` C code) |
| `libm` | `0.2.16` | `MIT` | [rust-lang/compiler-builtins](https://github.com/rust-lang/compiler-builtins) | `[]` | HDR transfer curves and rounding in `no_std` AVIF color conversion | Pure Rust (0 C files) |
| `flate2` | `1.1.11` | `MIT OR Apache-2.0` | [rust-lang/flate2-rs](https://github.com/rust-lang/flate2-rs) | `["zlib-rs", "runtime_detection"]` (optional: `std`) | Bounded DEFLATE, zlib, and gzip decoding for compressed HEIF metadata and `cmin` | Pure Rust (`zlib-rs` with the Rust allocator, 0 C files) |

### Choices by workload

The measurements below use median release-build times on Linux x86_64 (Ryzen 9 9950X3D).

| Call site | Implementation | Measured result |
|---|---|---|
| Compressed HEIF metadata | `flate2` with `zlib-rs` 0.6.9 | AVIF parsing with gzip, zlib, or a raw DEFLATE `cmin` took 28–56% less time with 64 B–1 KiB of XMP and 18–27% less with 4 KiB–1 MiB than with `miniz_oxide`. |
| ISOBMFF NUL-terminated strings | `memchr` | Switching to a byte iterator on slices under 16 bytes gave no gain across 55 AVIF files. Using an iterator for all sizes doubled parse time with a 4 KiB item name. |
| AV1 ITU-T T.35 metadata | Standard Rust slices | Unpadded metadata takes a single trailing-byte check. Long padding is scanned in 32-byte groups, then in 8-byte groups within the last occupied block. Packet processing differed by under 2% without padding and took 48–94% less time at 512 B, 4 KiB, and 64 KiB of zero padding. |
| AVIF HDR color conversion | `libm` with `no_std`, native `std` math with `std` | PQ, HLG, and BT.2020 constant-luminance RGB16 conversion took 30–36% less time with `no_std` and produced identical pixel output. |
| Native worker synchronization | `parking_lot` 0.12.5 | Standard-library locks showed no gain in the tested 8K workloads. `parking_lot` 0.13 was 3.9% slower on the 10-bit monochrome workload with 1–32 tiles per frame. |
| First tile wave in AVIF grids of up to 16,384 output pixels | Private `rayon-core` pool | With eight configured threads, decoding the warm 80×80 shared color and alpha grid took 130.44 µs before worker reuse and 67.83 µs after. |

When direct AVIF color and alpha grids have matching tile order and geometry, compatible transforms, and a uniform luma range, the decoder can derive alpha from the assembled color luma. This reduces AV1 tile decodes from eight to four on `color_grid_alpha_grid_shared_tiles.avif`. Median decode and RGBA8 conversion time fell from 393 to 208 µs with one thread and from 308 to 167 µs with eight threads. An 8K shared-grid fixture took 12–18% less time with about 206 MiB of peak live heap in both builds. Other grid layouts use the separate decode path.

### Security exclusions

- Under `std`, AVIF tables use `std::hash::RandomState` for file-controlled item IDs while preserving insertion order with `IndexMap`. `rustc-hash` and `hashbrown`'s default `foldhash` were excluded for these IDs because predictable hashing can enable collision-based denial of service. The protection depends on platform entropy. Parsing the 55-file corpus took about 0.09 µs more per file with this change. Internally generated DSP keys use `rustc-hash`. The existing `no_std` AVIF path also uses deterministic `rustc-hash` and remains exposed to hash collisions. [Rust hash-map seeding](https://doc.rust-lang.org/std/collections/struct.HashMap.html), [hashbrown's HashDoS notes](https://docs.rs/hashbrown/latest/hashbrown/struct.HashMap.html#hashdos-resistance), [rustc-hash documentation](https://docs.rs/rustc-hash/2.1.3/rustc_hash/struct.FxHasher.html).
- The selected `zlib-rs` 0.6.9 is above the security fix in 0.4.0. Versions affected by the stack-overflow denial of service are excluded. [RUSTSEC-2024-0401](https://rustsec.org/advisories/RUSTSEC-2024-0401.html).
- The grid worker pool resolves `crossbeam-deque` 0.8.8 and `crossbeam-epoch` 0.9.21 in the workspace lockfile. These releases include fixes for the task queue race and invalid pointer dereference. [RUSTSEC-2021-0093](https://rustsec.org/advisories/RUSTSEC-2021-0093.html), [RUSTSEC-2026-0204](https://rustsec.org/advisories/RUSTSEC-2026-0204.html).

---

## Installation

Add `av1oxide` to your `Cargo.toml`:

```toml
[dependencies]
av1oxide = "0.6"
```

For `#![no_std] + alloc` environments (single-thread AV1 + AVIF without `std`, `parking_lot`, or `flate2`):

```toml
[dependencies]
av1oxide = { version = "0.6", default-features = false }
```

To integrate `av1oxide::avif` with the `image` (`0.25`) crate without altering `av1oxide`'s dependency tree, use the separate `av1oxide-image` crate ([`crates/av1oxide-image/README.md`](crates/av1oxide-image/README.md)).

To build and browse the local API documentation (`rustdoc`):

```bash
cargo doc -p av1oxide --no-deps --open
```

---

## Library Usage

### 1. Basic OBU Packet Decoding and Reading YUV Planes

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

    // Drain any buffered frames at the end of the stream.
    decoder.flush();
    while let Some(frame) = decoder.receive_frame()? {
        process_frame(&frame);
    }

    Ok(())
}

fn process_frame(frame: &Frame) {
    let y_plane = frame.plane(PlaneType::Y).expect("Y plane");
    match frame.bit_depth() {
        BitDepth::Eight => {
            for y in 0..y_plane.height() {
                let _row: &[u8] = y_plane.row(y).expect("8-bit row slice");
            }
        }
        BitDepth::Ten | BitDepth::Twelve => {
            // 10/12-bit samples are stored as little-endian u16 pairs in each row.
            for y in 0..y_plane.height() {
                let row_bytes = y_plane.row(y).expect("16-bit row bytes");
                for pair in row_bytes.chunks_exact(2) {
                    let _sample = u16::from_le_bytes([pair[0], pair[1]]);
                }
            }
        }
    }
}
```

### 2. Resource Budgets and Error Recovery (`reset`) for Untrusted Input

```rust
use av1oxide::{Config, Decoder, Error, Packet, Result};

fn decode_untrusted(payload: &[u8]) -> Result<()> {
    let config = Config {
        n_threads: 2,
        max_frame_delay: 1,
        frame_size_limit: 3840 * 2160,              // Maximum 4K frame area (pixels)
        allocation_limit: Some(128 * 1024 * 1024),  // Maximum 128 MiB working memory
        ..Config::default()
    };
    let mut decoder = Decoder::new(config)?;

    match decoder.send_packet(&Packet::new(payload)) {
        Ok(()) => {
            while let Some(frame) = decoder.receive_frame()? {
                println!(
                    "Frame: {}x{}, peak memory: {} bytes",
                    frame.width(),
                    frame.height(),
                    decoder.allocation_peak()
                );
            }
        }
        Err(Error::BudgetExceeded { requested, limit }) => {
            eprintln!("Memory budget exceeded: requested={requested}, limit={limit}");
            decoder.reset();
        }
        Err(Error::Bitstream(msg)) => {
            eprintln!("Malformed bitstream: {msg}");
            decoder.reset();
        }
        Err(err) => return Err(err),
    }

    Ok(())
}
```

### 3. `libdav1d`-Compatible C-ABI Usage (`--features capi`)

Install a complete drop-in `libdav1d` (`1.5.5` / API `7.0.0`) prefix (`include/dav1d/*.h`, versioned `libdav1d.so.7` / `libdav1d.7.dylib` with proper `SONAME`/`install_name`, `libdav1d.a`, and `lib/pkgconfig/dav1d.pc`) using the official installer example:

```bash
cargo run --locked --release -p av1oxide --example install_capi_prefix -- /path/to/prefix
PKG_CONFIG_PATH=/path/to/prefix/lib/pkgconfig pkg-config --modversion --cflags --libs dav1d
```

Alternatively, build raw shared (`libav1oxide.so` / `.dylib` / `.dll`) and static (`libav1oxide.a`) libraries directly:

```bash
cargo rustc --release -p av1oxide --features capi --crate-type cdylib,staticlib
```

Link any C/C++ program against `<prefix>/include` (`#include <dav1d/dav1d.h>`) and `pkg-config --cflags --libs dav1d` (or `libdav1d.a` / `-ldav1d`):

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

### 4. `.avif` Still, Gain-Map, and Animated `.avis` Decoding (`av1oxide::avif`)

```rust
use av1oxide::Result;
use av1oxide::avif::{
    AvifDecodeConfig, AvifSequenceDecoder, decode_rgba8, decode_with, parse_info, probe,
};

fn read_avif(avif_bytes: &[u8]) -> Result<()> {
    if !probe(avif_bytes) {
        return Ok(());
    }

    // Inspect image dimensions, color descriptors, alpha, gain map, and metadata without decoding pixels.
    let info = parse_info(avif_bytes)?;
    println!(
        "AVIF header: {}x{}, {:?}, {:?}, alpha={}, gain_map={}",
        info.width, info.height, info.bit_depth, info.chroma_format, info.has_alpha, info.has_gain_map
    );

    // Decode directly to tightly packed 8-bit RGBA ([R, G, B, A, ...]).
    let rgba = decode_rgba8(avif_bytes)?;
    assert_eq!(rgba.pixels.len(), (rgba.width as usize) * (rgba.height as usize) * 4);

    // Decode with explicit thread/memory limits and optional ISO 21496-1 gain map.
    let cfg = AvifDecodeConfig {
        n_threads: 4,
        max_pixels: 8192 * 8192,
        allocation_limit: Some(256 * 1024 * 1024),
        decode_gain_map: true,
        ..AvifDecodeConfig::default()
    };
    let planar = decode_with(avif_bytes, &cfg)?;
    let _rgb16 = planar.to_rgb16()?;
    let _gain_map = planar.gain_map();

    // Stream animated .avis frames without buffering the full sequence in memory.
    let mut seq = AvifSequenceDecoder::with_config(avif_bytes, cfg)?;
    while let Some(frame) = seq.next_frame()? {
        let _frame_rgba = frame.image.to_rgba8()?;
    }
    Ok(())
}
```

### 5. IVF and Annex-B Demuxing (`av1oxide::container`)

```rust
use av1oxide::container::annexb::AnnexBDemuxer;
use av1oxide::container::ivf::IvfParser;
use av1oxide::{Config, Decoder, Packet, Result};

fn decode_ivf_slice(ivf_bytes: &[u8]) -> Result<()> {
    let mut parser = IvfParser::new(ivf_bytes)?;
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

fn demux_annexb(annexb_bytes: &[u8]) -> Result<Vec<Vec<u8>>> {
    AnnexBDemuxer::new(annexb_bytes).demux_all()
}
```

### 6. Runnable Examples (`examples/`)

Five standalone examples are included in the crate:

- **[`examples/decode_obu.rs`](crates/av1oxide/examples/decode_obu.rs):** Decode raw AV1 OBU packets with timestamps (`Packet::with_timestamp`), inspect frame metadata, and read plane rows:
  ```bash
  cargo run --release -p av1oxide --example decode_obu
  cargo run --release -p av1oxide --example decode_obu -- <file.obu>
  ```
- **[`examples/decode_ivf.rs`](crates/av1oxide/examples/decode_ivf.rs):** Decode an `.ivf` stream frame-by-frame via `container::ivf::IvfParser` with a multithreaded (`n_threads: 4, max_frame_delay: 2`) decoder and optionally write planar YUV output:
  ```bash
  cargo run --release -p av1oxide --example decode_ivf
  cargo run --release -p av1oxide --example decode_ivf -- <input.ivf> [output.yuv]
  ```
- **[`examples/bounded_decoder.rs`](crates/av1oxide/examples/bounded_decoder.rs):** Enforce pre-allocation memory limits (`frame_size_limit` and `allocation_limit`), catch malformed packets without panicking, and recover the same decoder instance via `decoder.reset()`:
  ```bash
  cargo run --release -p av1oxide --example bounded_decoder
  ```
- **[`examples/c_abi_decode.rs`](crates/av1oxide/examples/c_abi_decode.rs):** End-to-end decoding through the `libdav1d` (`7.0.0`) C-ABI (`dav1d_default_settings` → `dav1d_open` → `dav1d_data_create` → `dav1d_send_data` → `dav1d_get_picture` → `dav1d_picture_unref` → `dav1d_close`):
  ```bash
  cargo run --release -p av1oxide --example c_abi_decode
  ```
- **[`examples/install_capi_prefix.rs`](crates/av1oxide/examples/install_capi_prefix.rs):** Build and install a drop-in `libdav1d` (`1.5.5` / API `7.0.0`) prefix (`include/dav1d/*.h`, `libdav1d.so.7` / `libdav1d.7.dylib`, `libdav1d.a`, `lib/pkgconfig/dav1d.pc`):
  ```bash
  cargo run --locked --release -p av1oxide --example install_capi_prefix -- /path/to/prefix
  ```
- **[`examples/decode_avif.rs`](crates/av1oxide/examples/decode_avif.rs):** Inspect `.avif` headers via `avif::parse_info` and decode planar and 8-bit RGBA pixels via `avif::decode` / `avif::decode_rgba8`:
  ```bash
  cargo run --release -p av1oxide --example decode_avif
  cargo run --release -p av1oxide --example decode_avif -- <input.avif>
  ```

---

## Performance and dav1d parity in 0.6.2

These measurements cover the `0.6.2` release (decoder code identical to commit `a432746`), the `0.6.1` release (`38809d9`) and [dav1d GitHub `master` at `114addd`](https://github.com/videolan/dav1d/commit/114adddfa8b6f783c3deff10fe61b112329f1810). They were taken on an AMD Ryzen 9 9950X3D (Zen 5, AVX-512) running Linux `x86_64` with Rust `1.100.1`. All three decoders ran in the same harness, which times only the decode calls (packet submission and picture retrieval) and excludes file I/O, demuxing and hashing. Single-thread workloads were pinned to one core with `max_frame_delay = 1`, and the decoders ran in alternating order. Each value is the median of seven runs (five for multithreaded workloads); totals add the per-workload medians. Peak RSS is the process maximum reported by `/usr/bin/time`. Every run produced the same output MD5 as dav1d.

### Output, warning and error parity with dav1d

All 4,704 streams of the Argon coverage suite v2.1 (3,921) and `dav1d-test-data` (783) were decoded twice with the dav1d `1.5.5` command-line tool: once linked against libdav1d and once against the av1oxide C ABI installed as a drop-in `libdav1d.so.7`. For every stream, the comparison covered the exit code, the MD5 of all decoded frames and each line written to stderr (warnings, informational messages and errors, with only timing figures removed). With `--threads 1` and with `--threads 4`, all 4,704 streams matched one to one. That covers 84,119 decoded frames, 96 streams that both decoders reject with the same exit status, and 824 streams that print the same warnings and errors (about 9,100 lines). A further 57 streams outside these suites also matched one to one with `--threads 1` and `--threads 4`: 44 real-world 8K AV1 recordings (remuxed from MP4 to IVF without re-encoding), five malformed-input samples, four test fixtures and four player samples, 38,307 frames in total.

Two differences found by this comparison were fixed in `0.6.2`. When segmentation is enabled but no segment feature is active, segment IDs are now derived with dav1d's unsigned bound (Argon `profile2_error/test286`). The default logger and the OBU error messages now use dav1d's wording.

### Single-thread AV1, `t=1`, `mfd=1`

| Workload | `0.6.1` (ms) | `0.6.2` (ms) | dav1d (ms) | `0.6.2` / dav1d | `0.6.2` / `0.6.1` | Peak RSS `0.6.2` / dav1d (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `422_oddheight` 64×63, 8-bit 4:2:2, film grain, 1 frame × 80 | 22.43 | 19.28 | 17.04 | 1.132× | 0.860× | 8.1 / 3.7 |
| `422_oddheight` 64×63, 10-bit 4:2:2, film grain, 1 frame × 80 | 22.84 | 19.35 | 18.21 | 1.063× | 0.847× | 8.6 / 4.0 |
| `vq002` 432×240, 8-bit 4:2:0, 10 frames × 5 | 139.15 | 113.59 | 101.86 | 1.115× | 0.816× | 10.6 / 5.5 |
| Argon `test10755` 1024×512, 10-bit 4:2:0, 8 frames × 3 | 62.42 | 47.78 | 36.65 | 1.304× | 0.766× | 15.5 / 11.5 |
| `film_grain-50` 352×288, 10-bit 4:2:0, 10 frames × 10 | 83.74 | 68.36 | 45.74 | 1.494× | 0.816× | 12.9 / 6.5 |
| Argon `test25` 7680×4320, 8-bit 4:4:4, film grain, 6 frames | 1,313.49 | 1,040.01 | 731.97 | 1.421× | 0.792× | 656.0 / 609.0 |
| Argon `test1472` 306×255, 8-bit 4:4:4, 9 frames × 5 | 14.00 | 10.37 | 6.73 | 1.542× | 0.741× | 10.1 / 5.2 |
| `ccvb_film_grain` 640×480, 8-bit 4:2:0, 100 frames | 134.06 | 93.37 | 63.89 | 1.461× | 0.697× | 15.0 / 9.2 |
| **Total** | **1,792.13** | **1,412.11** | **1,022.08** | **1.382×** | **0.788×** | |

The 19-stream corpus (`dav1d-test-data`, the Syntax VQ streams and a truncated stream) took 807.9 ms on `0.6.2`, 1,073.6 ms on `0.6.1` and 591.8 ms with dav1d (`0.6.2` / dav1d = 1.365×, `0.6.2` / `0.6.1` = 0.753×).

### Multithreaded AV1

| Workload | `0.6.1` (ms) | `0.6.2` (ms) | dav1d (ms) | `0.6.2` / dav1d | `0.6.2` / `0.6.1` | Peak RSS `0.6.2` / dav1d (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `vq002`, `t=8`, `mfd=1`, 10 passes | 254.66 | 216.41 | 252.03 | 0.859× | 0.850× | 11.3 / 7.0 |
| `film_grain-50` 10-bit, `t=8`, `mfd=1`, 15 passes | 126.00 | 100.57 | 71.43 | 1.408× | 0.798× | 13.5 / 7.5 |
| `ccvb_film_grain`, `t=8`, `mfd=1`, 3 passes | 336.38 | 250.31 | 189.04 | 1.324× | 0.744× | 15.6 / 10.2 |
| 10-bit monochrome, 1–32 tiles/frame, `t=16`, `mfd=0`, 15 passes | 196.96 | 160.83 | 127.12 | 1.265× | 0.817× | 148.7 / 283.4 |
| 10-bit monochrome, 1–32 tiles/frame, `t=16`, `mfd=4`, 15 passes | 203.58 | 162.62 | 130.69 | 1.244× | 0.799× | 151.6 / 285.9 |
| 8K 8-bit 4:4:4 film grain, 8–120 tiles/frame, `t=4` | 603.76 | 347.41 | 270.84 | 1.283× | 0.575× | 777.5 / 1,157.7 |
| 8K 8-bit 4:4:4 film grain, 8–120 tiles/frame, `t=8` | 359.31 | 227.82 | 191.50 | 1.190× | 0.634× | 783.2 / 1,416.9 |
| 8K 12-bit monochrome, 80–120 tiles/frame, `t=16`, 2 passes | 413.42 | 211.66 | 163.64 | 1.293× | 0.512× | 551.3 / 1,007.1 |
| **Total** | **2,494.07** | **1,677.64** | **1,396.28** | **1.202×** | **0.673×** | |

### Memory

- On small and medium streams, av1oxide's peak RSS (8.1–15.6 MiB) is higher than dav1d's (3.7–11.5 MiB). Most of the difference is the larger statically linked binary with its SIMD dispatch tables; the decoder's live heap is a small part of it.
- For the single-thread 8K 4:4:4 stream, peak RSS is 656.0 MiB against 609.0 MiB for dav1d.
- On multithreaded large-frame and many-tile workloads, av1oxide uses 0.52–0.67× of dav1d's peak RSS (777.5 MiB against 1,157.7 MiB at `t=4`, 551.3 MiB against 1,007.1 MiB for the 12-bit stream, 148.7 MiB against 283.4 MiB for the 10-bit many-tile stream).

### Where the remaining time goes

Sampling profiles (10 kHz, frame-pointer builds, averaged over 20 decodes and reported in milliseconds per decode) attribute each sample to the innermost function that belongs to a decoder stage. Sampling adds a little time, so the totals differ slightly from the timing table:

| `ccvb_film_grain` 8-bit stage | av1oxide (ms) | dav1d (ms) | Difference (ms) | Ratio |
| --- | ---: | ---: | ---: | ---: |
| Motion compensation | 17.08 | 9.30 | +7.78 | 1.84× |
| CDEF | 14.02 | 8.01 | +6.01 | 1.75× |
| Reference MV search | 14.35 | 11.30 | +3.06 | 1.27× |
| Entropy decoding (msac) | 11.14 | 8.51 | +2.63 | 1.31× |
| Inverse transforms | 3.45 | 1.13 | +2.33 | 3.06× |
| Loop restoration | 3.52 | 1.60 | +1.91 | 2.19× |
| memcpy/memset/alloc | 2.07 | 0.41 | +1.66 | 5.05× |
| Block parsing | 6.42 | 5.20 | +1.22 | 1.24× |
| Film grain | 7.92 | 6.73 | +1.18 | 1.18× |
| Deblocking filter | 5.19 | 4.25 | +0.94 | 1.22× |
| Frame setup and output | 1.00 | 0.11 | +0.89 | 8.77× |
| Deblocking masks | 3.20 | 2.33 | +0.87 | 1.37× |
| Intra prediction | 1.22 | 0.61 | +0.60 | 1.98× |
| Coefficient parsing | 3.18 | 3.39 | −0.21 | 0.94× |
| Reconstruction glue | 1.55 | 2.06 | −0.52 | 0.75× |
| **Whole decode** | **95.30** | **65.47** | **+29.83** | **1.46×** |

| Argon `test10755` 10-bit stage | av1oxide (ms) | dav1d (ms) | Difference (ms) | Ratio |
| --- | ---: | ---: | ---: | ---: |
| Intra prediction | 1.98 | 1.24 | +0.74 | 1.60× |
| Entropy decoding (msac) | 5.85 | 5.31 | +0.54 | 1.10× |
| Reconstruction glue | 1.43 | 0.97 | +0.46 | 1.48× |
| Motion compensation | 0.57 | 0.20 | +0.37 | 2.79× |
| memcpy/memset/alloc | 0.45 | 0.11 | +0.35 | 4.30× |
| Deblocking filter | 0.69 | 0.35 | +0.34 | 1.97× |
| Inverse transforms | 0.47 | 0.15 | +0.32 | 3.09× |
| CDEF | 1.30 | 1.09 | +0.22 | 1.20× |
| Block parsing | 1.22 | 1.24 | −0.01 | 0.99× |
| Coefficient parsing | 1.03 | 1.33 | −0.30 | 0.77× |
| **Whole decode** | **15.95** | **13.26** | **+2.69** | **1.20×** |

Coefficient parsing is now faster than in dav1d, and entropy decoding, block parsing and reference MV search are within 1.0–1.3×. Hardware counters on `ccvb_film_grain` show that av1oxide executes about twice as many instructions and three times as many branches as dav1d, at a higher IPC. Block counts and the call counts of the main kernels (motion compensation, OBMC, CDEF 8×8 and 4×4 blocks, loop restoration units, palette blocks) match dav1d exactly, so the difference is work per call rather than extra calls; edge emulation is the exception and runs about 30% more often. The largest remaining gaps are motion compensation (mostly the per-block setup around the kernels), CDEF (per-plane setup and register spills in the block loop), warped motion, large inverse transforms, loop restoration (32-bit box sums where dav1d packs 16-bit sums) and film-grain noise application (16-bit grain tables where dav1d uses 8-bit tables at 8 bits per component).

### Build configuration

- The release profile uses thin LTO with `codegen-units = 1`. A single code-generation unit makes inlining and LTO import decisions independent of unrelated code changes (with 16 units, edits to the 10/12-bit paths shifted the 8-bit hot paths by 0.5–2.9 M instructions per decode); in layout-randomized builds it was not slower overall (`vq002` and the 12-bit film-grain stream faster, `ccvb_film_grain` unchanged). Fat LTO was measured earlier and was 0.4–0.9 ms slower on `ccvb_film_grain` and `film_grain-50`.
- Profile-guided optimization (PGO), trained on streams outside the benchmark set, made `test10755` about 1.3 ms faster and the 4:2:2 and 4:4:4 film-grain streams 3.6–6.0% faster, but `vq002` about 0.5% slower. The numbers above use the default build without PGO.

### Changes since `0.6.1`

- Multithreaded decoding runs the post-filter stages (deblocking, CDEF, loop restoration) and tile merging on a persistent worker pool. Previously every stage of every frame spawned its own threads, which cost more than the parallel work saved on small frames.
- Entropy decoding writes each adapted CDF with one vector store, which removes a store-to-load forwarding stall on the next symbol, and selects symbol interval ends and boolean CDF updates without branches.
- Deblocking gathers masks and filter levels for 16 columns with one 16×16 byte transpose and loads and stores rows without branches. The filter bodies keep their vectors in registers.
- CDEF checks row bounds once per block window, searches the directions of all 8×8 blocks in a superblock before filtering, filters blocks with missing edges in the packed AVX-512 kernel, and calls the 8-bit kernel directly with an `lzcnt`-indexed shift table.
- Two-dimensional motion compensation for 4-, 8- and 16-pixel-wide 8-bit blocks uses AVX-512 VNNI (`vpdpbusd`). Blocks whose fractional offset is zero on one axis no longer request edge padding on that axis.
- 10- and 12-bit directional intra prediction prepares 4×4 edges in registers. Palette color ordering is branch-free.
- The 8-bit Wiener filter follows dav1d's method, self-guided restoration merges its horizontal sums, the odd half of 64-point inverse transforms runs 16 lanes in one pass, and reference MV search keeps the frame grid between frames and stores temporal candidates without padding.
- Output pictures share the reference frame buffer without a copy until the caller writes to them, and owned output buffers return to the decoder's pool. Resetting the decoder keeps the pool.
- CDEF reads the two rows below each block in place instead of copying them. The 8-bit AVX-512 kernel sets up its constants once per 8×8 block. 10- and 12-bit blocks of every size and edge layout use a two-register neighborhood table per 4×4 quadrant (`vpermi2w` and `vpdpwssd`).
- Deblocking filters edges in place, with 64-lane (8-bit) and 32-lane (10- and 12-bit) AVX-512 kernels in both directions.
- Directional intra prediction runs the edge filter and edge upsampling with AVX-512 for all bit depths, and builds z2 rows with byte permutes.
- Self-guided loop restoration computes its a/b coefficients with AVX-512.
- CDEF parameters are packed outside the block loop, which removes a store-forwarding stall on every block. Tile CDF contexts are copied only for the tile that updates them.
- With `Config::allocation_limit` set and frame-level parallelism (`n_fc > 1`), the memory budget is deterministic: each frame reserves its worst-case bound when it is submitted, and the output queue is bounded (`Decoder::send_packet` returns `Error::TryAgain`, C-ABI `-EAGAIN`, without consuming the packet when it is full). The limit you need is about `n_fc` times the per-frame reservation: for large frames (8K class) and high `n_fc` that measured 3–12 times the limit needed with `max_frame_delay = 1`, so lower `max_frame_delay` in memory-constrained setups. `allocation_peak()` as `P` / `P − 1` holds for budgeted runs; without a limit and with `n_fc > 1` the peak may depend on when frames are consumed.
- Other changes since `0.6.1` filter interior motion-compensation blocks directly from the reference frame, cache DSP tables per active CPU mask, reduce CDEF row packing for 4×4 and 8×8 blocks, generate only valid palette colors during sorting, reuse 8K tile motion-vector grids, 8K C ABI output buffers and worker pools for small AVIF grids, and improve AVIF conversion and 8K frame parallelism.

## Performance in 0.6.0

Measured on an AMD Ryzen 9 9950X3D running Linux `x86_64` with Rust `1.100.1`. The measured decoder code is `c3cec51` and the pre-audit revision is `04272aa`. The C reference is [dav1d GitHub `master` at `114addd`](https://github.com/videolan/dav1d/commit/114adddfa8b6f783c3deff10fe61b112329f1810). Results are medians of seven interleaved single-thread runs and five interleaved runs for other workloads. Single-thread totals sum the per-stream medians. Frame counts and MD5 digests matched.

### Single-thread AV1, `mfd=1`

| Workload | `0.5.1` (ms) | `0.6.0` (ms) | dav1d (ms) |
| --- | ---: | ---: | ---: |
| 19-stream corpus | 627.3 | 631.5 | 405.7 |
| 8 representative streams | 1,800.3 | 1,814.8 | 1,020.4 |

### Multithreaded AV1

| Workload | `0.5.1` (ms) | Pre-audit (ms) | `0.6.0` (ms) | dav1d (ms) | `0.6.0` peak RSS (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 10-bit monochrome, 1–32 tiles/frame, `t=16`, `mfd=0` | 211.4 | 288.3 | 208.1 | 127.4 | 164.0 |
| 10-bit monochrome, 1–32 tiles/frame, `t=16`, `mfd=4` | 211.0 | 291.3 | 196.8 | 124.8 | 161.0 |
| 8K 8-bit 4:4:4 film grain, 8–120 tiles/frame, `t=4` | 618.9 | 692.1 | 660.9 | 268.5 | 754.7 |
| 8K 8-bit 4:4:4 film grain, 8–120 tiles/frame, `t=8` | 344.4 | 468.7 | 417.6 | 189.6 | 948.0 |
| 8K 12-bit monochrome, 80–120 tiles/frame, `t=16` | 387.0 | 497.1 | 468.4 | 161.8 | 662.6 |

The 10-bit `test10103` stream has eight visible frames with dimensions ranging from `1902×90` to `6144×384`. With `mfd=4`, it took 32.4% less time than the pre-audit build. The 12-bit monochrome 8K stream used 841.2 MiB peak RSS in `v0.5.1` and 662.6 MiB in `v0.6.0`. dav1d completed the listed AV1 workloads faster.

### AVIF decoding and RGBA8 conversion

| Workload | `0.5.1` (ms) | `0.6.0` (ms) | `0.6.0` peak RSS (MiB) |
| --- | ---: | ---: | ---: |
| 156 AVIF images, `t=4` | 2,180.1 | 2,159.4 | 127.6 |
| 4K AVIF, `t=8`, five repetitions | 87.4 | 84.9 | 63.8 |

## Historical performance measurements

<details>
<summary>Detailed `v0.5.1` and `v0.5.0` tables, including Apple M4 Pro</summary>

All benchmarks were measured under `100%` MD5 bit-exact output parity between `av1oxide` (`rustc 1.100.0 --release`, `opt-level = 3`, `lto = "thin"`, `strip = "symbols"`), reference C/ASM `dav1d 1.5.4` (`99f3354ed0b9b4bf3c7c9347318dbcc522c94af5`), and reference C `libavif 1.4.2` (`b8551fe61aaf92733234efc5e11cdfac5a5f54b3` over `dav1d 1.5.4`). For `.avif`, both the bit-exact reference configuration (`-DAVIF_LIBYUV=OFF`, `avoidLibYUV = AVIF_TRUE`, `BILINEAR`, `100%` MD5 parity) and the default production configuration (`libyuv` enabled, `avoidLibYUV = AVIF_FALSE`, `AUTOMATIC`) are reported alongside a 3-stage pipeline breakdown (`parse`, `AV1 → YUV`, `YUVA → RGBA8`). File I/O, container demuxing, and MD5 verification execute outside the timed decode window; each workload and decoder runs in an isolated subprocess across `5–7` interleaved runs, reporting median (`p50`) wall time, OS Peak RSS (`MiB`), and `av1oxide` live heap peak (`MiB`). The `x86_64` (`AMD Ryzen 9 9950X3D`) tables report unified **`v0.5.1`** measurements; the `aarch64` (`Apple M4 Pro`) section includes the verified **`v0.5.1` ARM64 NEON / P4** single-thread, core suite, and `libyuv 1913` 3-stage AVIF measurements alongside the `v0.5.0` full multi-thread reference baseline.

### 1. `x86_64` — AMD Ryzen 9 9950X3D (Zen 5, `16C / 32T`, `AVX-512ICL`, `v0.5.1`)

#### Single-Thread (`n_threads = 1`, `max_frame_delay = 1`) Suite Summary

| Suite | Streams / Frames | `av1oxide` Total (`ms`) | `dav1d` Total (`ms`) | Wall-Time Ratio (`av1oxide / dav1d`) | Geometric Mean | Median (`p50`) | Suite Max `av1oxide` Peak RSS (`MiB`) | Suite Max `dav1d` Peak RSS (`MiB`) | RSS Ratio (`av1oxide / dav1d`) | MD5 Parity |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`korpus`** | `19` streams / `950` decoded frames | `629.3 ms` | `430.9 ms` | **`1.461×`** | `1.504×` | `1.694×` | `14.82 MiB` (`6.42 MiB` live heap) | `9.16 MiB` | `1.62×` | `19 / 19` (`100%`) |
| **`temsilci`** | `8` streams / `485` decoded frames | `1,787.8 ms` | `1,064.1 ms` | **`1.680×`** | `1.528×` | `1.641×` | `656.50 MiB` (`635.86 MiB` live heap) | `608.98 MiB` | `1.08×` | `8 / 8` (`100%`) |

#### Single-Thread (`n_threads = 1`) Representative Streams Breakdown

| Stream | Resolution | Bit / Chroma | Frames | `av1oxide` (`ms/frame`) | `av1oxide` (`FPS`) | `dav1d` (`ms/frame`) | `dav1d` (`FPS`) | Time Ratio (`av1oxide / dav1d`) | Speedup vs. Scalar | `av1oxide` Peak RSS / Live Heap (`MiB`) | `dav1d` Peak RSS (`MiB`) | RSS Ratio (`av1oxide / dav1d`) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `422_oddheight_8b` | `64×63` | `8b` `4:2:2` | `80` | `0.282` | `3,551.1` | `0.254` | `3,943.7` | **`1.111×`** | `2.79×` | `7.46` / `0.28` | `3.66` | `2.04×` |
| `422_oddheight_10b` | `64×63` | `10b` `4:2:2` | `80` | `0.285` | `3,511.9` | `0.256` | `3,905.3` | **`1.112×`** | `2.98×` | `7.71` / `0.41` | `3.91` | `1.97×` |
| `vq002_inter_432x240` | `432×240` | `8b` `4:2:0` | `50` | `2.788` | `358.7` | `2.170` | `460.8` | **`1.285×`** | `4.19×` | `10.54` / `2.20` | `5.41` | `1.95×` |
| `test10755_cdef10_sb64` | `1024×512` | `10b` `4:2:0` | `24` | `2.555` | `391.4` | `1.653` | `605.1` | **`1.546×`** | `4.32×` | `16.93` / `8.21` | `11.39` | `1.49×` |
| `fg10_film_grain_50` | `352×288` | `10b` `4:2:0` | `100` | `0.812` | `1,230.9` | `0.468` | `2,136.6` | **`1.736×`** | `4.60×` | `12.31` / `4.21` | `6.39` | `1.93×` |
| `test25_8k_444_fg` | `7680×4320` | `8b` `4:4:4` | `6` | `218.926` | `4.6` | `125.933` | `7.9` | **`1.738×`** | `2.04×` | `656.50` / `635.86` | `608.98` | `1.08×` |
| `test1472_lr8_444` | `306×255` | `8b` `4:4:4` | `45` | `0.303` | `3,296.6` | `0.153` | `6,532.5` | **`1.982×`** | `4.17×` | `9.76` / `1.68` | `5.37` | `1.82×` |
| `ccvb_film_grain` | `640×480` | `8b` `4:2:0` | `100` | `1.333` | `750.1` | `0.658` | `1,518.7` | **`2.025×`** | `5.50×` | `14.71` / `6.42` | `9.14` | `1.61×` |

#### Multi-Thread (`AMD Ryzen 9 9950X3D`) AV1 Comparison

| Stream | Mode (`max_frame_delay`, `n_threads`) | `av1oxide` (`t=1`) | `av1oxide` (Multi-Thread) | `av1oxide` Self-Speedup | `dav1d` (Multi-Thread) | Time Ratio (`av1oxide / dav1d`) | `av1oxide` Peak RSS / Live Heap (`MiB`) | `dav1d` Peak RSS (`MiB`) | RSS Ratio (`av1oxide / dav1d`) | MD5 Parity |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `vq002_inter_gop` (`432×240`, `8b`, `10×10=100` frames) | `mfd=1, t=8` | `267.9 ms` | `255.9 ms` | `1.05×` | `246.2 ms` | **`1.04×`** | `10.49` / `2.23` | `6.72` | `1.56×` | `100%` |
| `fg10_film_grain_50` (`352×288`, `10b`, `10×15=150` frames) | `mfd=1, t=8` | `116.4 ms` | `123.1 ms` | `0.95×` | `73.6 ms` | **`1.67×`** | `13.25` / `4.69` | `6.97` | `1.90×` | `100%` |
| `ccvb_film_grain` (`640×480`, `8b`, `100×3=300` frames) | `mfd=1, t=8` | `379.2 ms` | `326.9 ms` | `1.16×` | `201.8 ms` | **`1.62×`** | `15.16` / `6.86` | `9.98` | `1.52×` | `100%` |
| `test10103_coklu_tile` (variable dimensions, `10b` monochrome, 1–32 tiles/frame, `8×15=120` frames) | `mfd=0, t=16` | `1,145.9 ms` | `213.6 ms` | **`5.37×`** | `145.6 ms` | **`1.47×`** | `172.60` / `77.42` | `275.86` | **`0.63×`** | `100%` |
| `test10103_coklu_tile` (variable dimensions, `10b` monochrome, 1–32 tiles/frame, `8×15=120` frames) | `mfd=4, t=16` | `1,145.9 ms` | `209.1 ms` | **`5.48×`** | `139.7 ms` | **`1.50×`** | `181.05` / `77.42` | `298.96` | **`0.61×`** | `100%` |
| `test25_8k_444_fg` (`7680×4320`, `8b` `4:4:4`, 8–120 tiles/frame + FG, `6` frames) | `mfd=0, t=8` | `1,296.8 ms` | `345.1 ms` | **`3.76×`** | `193.3 ms` | **`1.78×`** (`t=4`: `2.19×`) | `1,063.56` / `912.74` | `1,417.71` | **`0.75×`** (`t=4`: `0.86×`) | `100%` |
| `test25_8k_120_tile` (`7680×4320`, `12b` monochrome, 80–120 tiles/frame, `10×2=20` frames) | `mfd=0, t=16` | `1,379.1 ms` | `385.6 ms` | **`3.58×`** | `161.6 ms` | **`2.39×`** | `855.05` / `550.19` | `1,021.40` | **`0.84×`** | `100%` |

#### `.avif` Image Decoding + `RGBA8` Conversion (`av1oxide::avif` vs. C `libavif 1.4.2 + dav1d 1.5.4`)

Bit-exact reference comparison (`-DAVIF_LIBYUV=OFF`, `avoidLibYUV = AVIF_TRUE`, `BILINEAR`, `100%` `RGBA8` MD5 parity):

| Workload | Images / Mode | `av1oxide` Time (`ms`) | C `libavif` (`libyuv=OFF`) Time (`ms`) | Time Ratio (`av1oxide / libavif`) | `av1oxide` Peak RSS (`MiB`) | `av1oxide` Live Heap (`MiB`) | C `libavif` Peak RSS (`MiB`) | RSS Ratio (`av1oxide / libavif`) | `RGBA8` MD5 Parity |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`avif_corpus_156_t4`** | `156` valid `.avif` images, `n_threads = 4` (`1` pass) | `2,171.8 ms` | `2,477.9 ms` | **`0.876×`** | `125.50 MiB` | `51.69 MiB` | `103.31 MiB` | **`1.21×`** | `156 / 156` (`100%`) |
| **`avif_bbb_4k_t8`** | `bbb_4k.avif` (`3840×2160`), `n_threads = 8` (`5` repeats) | `87.3 ms` | `274.6 ms` | **`0.318×`** | `63.43 MiB` | `43.53 MiB` | `51.43 MiB` | **`1.23×`** | `5 / 5` (`100%`) |

Production (`libyuv = ON`, `libyuv 1960`, `avoidLibYUV = AVIF_FALSE`, `AUTOMATIC`) comparison and 3-stage pipeline breakdown (`5` interleaved rounds):

| Workload | Implementation / Configuration | `parse` (`ms`) | `AV1 → YUV` (`ms`) | `YUVA → RGBA8` (`ms`) | `cleanup` (`ms`) | Total (`ms`) | Ratio vs. `libyuv=OFF` / `libyuv=ON` | Peak RSS (`MiB`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`avif_corpus_156_t4`** (`t=4`) | `av1oxide v0.5.1` (`AvifPrepared` + `to_rgba8`) | `0.70` | `2,008.99` | `176.19` | `0.11` | **`2,184.19`** | **`0.884×`** / **`1.146×`** | `136.39` (`25.72` heap) |
| **`avif_corpus_156_t4`** (`t=4`) | `av1oxide v0.5.1` (`AvifPrepared` + `write_rgba8_into`, reused buffer) | `0.72` | `2,030.01` | `153.48` | `3.48` | **`2,185.98`** | **`0.884×`** / **`1.147×`** | `166.60` (`50.20` heap) |
| **`avif_corpus_156_t4`** (`t=4`) | C `libavif 1.4.2` (`libyuv = OFF`, `BILINEAR`, bit-exact) | `0.67` | `1,857.04` | `600.93` | `12.31` | `2,472.30` | `1.000×` / `1.297×` | `103.30` |
| **`avif_corpus_156_t4`** (`t=4`) | C `libavif 1.4.2` (`libyuv = ON`, `1960`, `AUTOMATIC`, production) | `0.65` | `1,831.14` | `59.47` | `11.89` | `1,905.82` | `0.771×` / `1.000×` | `113.99` |
| **`avif_bbb_4k_t8`** (`t=8, 5×`) | `av1oxide v0.5.1` (`AvifPrepared` + `to_rgba8`) | `0.10` | `58.89` | `29.38` | `0.01` | **`87.66`** | **`0.322×`** / **`1.665×`** | `63.58` (`43.50` heap) |
| **`avif_bbb_4k_t8`** (`t=8, 5×`) | `av1oxide v0.5.1` (`AvifPrepared` + `write_rgba8_into`, reused buffer) | `0.10` | `66.55` | `23.35` | `3.29` | `92.86` | `0.341×` / `1.763×` | `108.61` (`62.34` heap) |
| **`avif_bbb_4k_t8`** (`t=8, 5×`) | C `libavif 1.4.2` (`libyuv = OFF`, `BILINEAR`, bit-exact) | `0.06` | `37.76` | `235.00` | `0.82` | `272.62` | `1.000×` / `5.177×` | `51.18` |
| **`avif_bbb_4k_t8`** (`t=8, 5×`) | C `libavif 1.4.2` (`libyuv = ON`, `1960`, `AUTOMATIC`, production) | `0.04` | `33.93` | `16.69` | `0.83` | `52.66` | `0.193×` / `1.000×` | `51.68` |

---

### 2. `aarch64` — Apple M4 Pro (`14C = 10P + 4E`, `NEON + DOTPROD`, `v0.5.1` ARM64 NEON / P4 & `v0.5.0` Reference)

#### Single-Thread (`n_threads = 1`, `max_frame_delay = 1`) Suite Summary (`v0.5.1` ARM64 NEON Film Grain + Intra Context vs. `v0.5.0`)

Verified on Apple M4 Pro P-core (`7` interleaved rounds against `dav1d 1.5.4`, `100%` MD5 parity):

| Suite | `v0.5.0` (`ms` / Ratio vs. `dav1d`) | `v0.5.1` ARM64 NEON (`ms` / Ratio vs. `dav1d`) | `v0.5.0 → v0.5.1` Delta | `dav1d` Total (`ms`) | Key Stream Gains (`v0.5.0 → v0.5.1`) | MD5 Parity |
|---|---:|---:|---:|---:|---|---:|
| **`korpus`** (`19` streams / `950` frames) | `757.2 ms` (`1.515×`) | **`704.3 ms` (`1.409×`)** | **`-7.03%`** | `499.8 ms` | `ccvb_film_grain` `-16.59%` (`1.907×`), `b8-film_grain-50` `-13.77%` (`1.691×`), `b10-film_grain-50` `-12.23%` (`1.652×`) | `19 / 19` (`100%`) |
| **`temsilci`** (`8` streams / `485` frames) | `1,962.8 ms` (`1.695×`) | **`1,809.6 ms` (`1.563×`)** | **`-7.97%`** | `1,158.2 ms` | `ccvb_film_grain` `-16.32%` (`1.912×`), `fg10_film_grain_50` `-10.66%` (`1.683×`), `test25_8k_444_fg` `-8.00%` (`1.601×`) | `8 / 8` (`100%`) |

Core suite progression on Apple M4 Pro (`run_bench.py`, Mach-O `3,569 KiB`, `v0.5.0 → v0.5.1` P4): `av1_mt_tile_t1` `1,798.9 → 1,742.4 ms` (`-3.1%`), `av1_mt_tile_t16` `280.1 → 267.8 ms` (`-4.4%`, RSS `115.7 MiB`), `av1_8k_120tile_t16` `504.9 → 429.1 ms` (`-15.0%`, `p3`: `404.9 ms`, allocs `-66.9%`), `avif_corpus_156_t4` `2,311.7 → 2,208.2 ms` (`-4.5%`, live heap `74.5 → 51.4 MiB`, RSS `264.7 → 226.1 MiB`), `avif_bbb_4k_t8` `72.1 → 70.7 ms` (`-1.9%`, RSS `134.0 → 119.9 MiB`).

#### Single-Thread (`n_threads = 1`) Baseline Detail (`v0.5.0`, `NEON + DOTPROD`)

| Stream | Resolution | Bit / Chroma | Frames | `av1oxide` (`ms/frame`) | `av1oxide` (`FPS`) | `dav1d` (`ms/frame`) | `dav1d` (`FPS`) | Time Ratio (`av1oxide / dav1d`) | Speedup vs. Scalar | `av1oxide` Peak RSS / Live Heap (`MiB`) | `dav1d` Peak RSS (`MiB`) | RSS Ratio (`av1oxide / dav1d`) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `422_oddheight_8b` | `64×63` | `8b` `4:2:2` | `80` | `0.297` | `3,367.3` | `0.272` | `3,676.3` | **`1.092×`** | `1.54×` | `4.25` / `0.28` | `2.91` | `1.46×` |
| `422_oddheight_10b` | `64×63` | `10b` `4:2:2` | `80` | `0.335` | `2,981.4` | `0.300` | `3,327.8` | **`1.116×`** | `1.58×` | `4.52` / `0.41` | `3.00` | `1.51×` |
| `vq002_inter_432x240` | `432×240` | `8b` `4:2:0` | `50` | `3.204` | `312.2` | `2.561` | `390.5` | **`1.251×`** | `2.50×` | `7.44` / `2.21` | `5.08` | `1.46×` |
| `test10755_cdef10_sb64` | `1024×512` | `10b` `4:2:0` | `24` | `2.839` | `352.2` | `2.038` | `490.8` | **`1.393×`** | `2.55×` | `15.36` / `8.25` | `11.56` | `1.33×` |
| `fg10_film_grain_50` | `352×288` | `10b` `4:2:0` | `100` | `0.971` | `1,030.4` | `0.527` | `1,897.5` | **`1.842×`** | `3.03×` | `9.30` / `4.22` | `6.02` | `1.55×` |
| `test25_8k_444_fg` | `7680×4320` | `8b` `4:4:4` | `6` | `229.213` | `4.4` | `131.818` | `7.6` | **`1.739×`** | `1.73×` | `666.14` / `644.75` | `610.30` | `1.09×` |
| `test1472_lr8_444` | `306×255` | `8b` `4:4:4` | `45` | `0.363` | `2,753.6` | `0.212` | `4,725.9` | **`1.716×`** | `2.42×` | `6.91` / `1.78` | `4.98` | `1.39×` |
| `ccvb_film_grain` | `640×480` | `8b` `4:2:0` | `100` | `1.968` | `508.2` | `0.876` | `1,142.2` | **`2.247×`** | `2.96×` | `12.16` / `6.41` | `8.88` | `1.37×` |

#### Multi-Thread (`Apple M4 Pro`) AV1 Comparison

| Stream | Mode (`max_frame_delay`, `n_threads`) | `av1oxide` (`t=1`) | `av1oxide` (Multi-Thread) | `av1oxide` Self-Speedup | `dav1d` (Multi-Thread) | Time Ratio (`av1oxide / dav1d`) | `av1oxide` Peak RSS / Live Heap (`MiB`) | `dav1d` Peak RSS (`MiB`) | RSS Ratio (`av1oxide / dav1d`) | MD5 Parity |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `vq002_inter_gop` (`432×240`, `8b`, `10×10=100` frames) | `mfd=1, t=4` | `317.4 ms` | `289.4 ms` | `1.10×` | `240.4 ms` | **`1.20×`** | `8.44` / `2.25` | `5.97` | `1.41×` | `100%` |
| `fg10_film_grain_50` (`352×288`, `10b`, `10×15=150` frames) | `mfd=1, t=8` | `144.1 ms` | `130.7 ms` | `1.10×` | `75.0 ms` | **`1.74×`** | `13.44` / `4.71` | `7.97` | `1.69×` | `100%` |
| `ccvb_film_grain` (`640×480`, `8b`, `100×3=300` frames) | `mfd=1, t=8` | `584.6 ms` | `440.9 ms` | `1.33×` | `205.7 ms` | **`2.14×`** | `16.83` / `7.00` | `11.02` | `1.53×` | `100%` |
| `test10103_coklu_tile` (variable dimensions, `10b` monochrome, 1–32 tiles/frame, `8×15=120` frames) | `mfd=0, t=14` | `1,344.8 ms` | `205.6 ms` | **`6.54×`** | `136.9 ms` | **`1.50×`** | `103.72` / `67.50` | `104.89` | **`0.99×`** | `100%` |
| `test10103_coklu_tile` (variable dimensions, `10b` monochrome, 1–32 tiles/frame, `8×15=120` frames) | `mfd=4, t=14` | `1,344.8 ms` | `205.5 ms` | **`6.54×`** | `137.8 ms` | **`1.49×`** | `103.16` / `67.19` | `104.73` | **`0.98×`** | `100%` |
| `test25_8k_444_fg` (`7680×4320`, `8b` `4:4:4`, 8–120 tiles/frame + FG, `6` frames) | `mfd=0, t=14` | `1,383.0 ms` | `140.2 ms` | **`9.87×`** | `69.3 ms` | **`2.02×`** | `1,413.62` / `1,140.47` | `1,398.67` | **`1.01×`** (`t=8`: `0.90×`) | `100%` |
| `test25_8k_120_tile` (`7680×4320`, `12b` monochrome, 80–120 tiles/frame, `10×2=20` frames) | `mfd=0, t=14` | `1,347.1 ms` | `213.5 ms` | **`6.31×`** | `98.2 ms` | **`2.17×`** | `1,031.45` / `810.51` | `1,097.81` | **`0.94×`** | `100%` |

#### `.avif` Image Decoding + `RGBA8` Conversion (`Apple M4 Pro`)

Bit-exact reference comparison (`v0.5.0`, `-DAVIF_LIBYUV=OFF`, `100%` `RGBA8` MD5 parity):

| Workload | Images / Mode | `av1oxide` Time (`ms`) | C `libavif` (`libyuv=OFF`) Time (`ms`) | Time Ratio (`av1oxide / libavif`) | `av1oxide` Peak RSS (`MiB`) | `av1oxide` Live Heap (`MiB`) | C `libavif` Peak RSS (`MiB`) | RSS Ratio (`av1oxide / libavif`) | `RGBA8` MD5 Parity |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`avif_corpus_156_t4`** | `156` valid `.avif` images, `n_threads = 4` (`1` pass) | `2,353.9 ms` | `2,636.1 ms` | **`0.893×`** | `266.45 MiB` | `82.33 MiB` | `205.11 MiB` | **`1.30×`** | `156 / 156` (`100%`) |
| **`avif_bbb_4k_t8`** | `bbb_4k.avif` (`3840×2160`), `n_threads = 8` (`5` repeats) | `80.2 ms` | `225.4 ms` | **`0.356×`** | `82.14 MiB` | `43.52 MiB` | `51.28 MiB` | **`1.60×`** | `5 / 5` (`100%`) |

Production (`libyuv = ON`, system `libyuv 1913` NEON, `AUTOMATIC`) comparison and 3-stage pipeline breakdown (`Apple M4 Pro`, `5` interleaved rounds):

| Workload | Implementation / Configuration | `parse` (`ms`) | `AV1 → YUV` (`ms`) | `YUVA → RGBA8` (`ms`) | Total (`ms`) | Ratio vs. `libyuv=OFF` / `libyuv=ON` | Peak RSS (`MiB`) |
|---|---|---:|---:|---:|---:|---:|---:|
| **`avif_corpus_156_t4`** (`t=4`) | `av1oxide` (`NEON` strip-parallel) | `0.32` | `2,212.93` | `124.22` | **`2,337.56`** | **`0.922×`** / **`1.220×`** | `218.22` (`58.47` heap) |
| **`avif_corpus_156_t4`** (`t=4`) | C `libavif 1.4.2` (`libyuv = OFF`, `BILINEAR`, bit-exact) | `0.67` | `1,862.09` | `673.17` | `2,534.57` | `1.000×` / `1.322×` | `195.23` |
| **`avif_corpus_156_t4`** (`t=4`) | C `libavif 1.4.2` (`libyuv = ON`, `1913`, `AUTOMATIC`, production) | `0.64` | `1,866.93` | `49.34` | `1,916.77` | `0.756×` / `1.000×` | `201.59` |
| **`avif_bbb_4k_t8`** (`t=8, 5×`) | `av1oxide` (`NEON` strip-parallel) | `0.04` | `59.34` | `17.86` | **`77.24`** | **`0.366×`** / **`1.880×`** | `75.28` (`43.52` heap) |
| **`avif_bbb_4k_t8`** (`t=8, 5×`) | C `libavif 1.4.2` (`libyuv = OFF`, `BILINEAR`, bit-exact) | `0.05` | `29.48` | `181.77` | `211.10` | `1.000×` / `5.137×` | `51.30` |
| **`avif_bbb_4k_t8`** (`t=8, 5×`) | C `libavif 1.4.2` (`libyuv = ON`, `1913`, `AUTOMATIC`, production) | `0.05` | `29.04` | `11.87` | `41.10` | `0.195×` / `1.000×` | `51.50` |

---

### 3. Technical Analysis of Runtime and Memory Differences

#### Resource Checks with Negligible Runtime Cost (`~0%` Impact)

- Memory budget and frame dimension checks (`Config::allocation_limit`, `Config::frame_size_limit`) execute only during frame and buffer allocation rather than inside pixel or block loops; they have no measurable impact on frame decoding speed.
- **Memory budget with inter-frame pipelining (`n_fc > 1`):** multi-threaded frames are decoded by a per-frame task graph (default; `AV1OXIDE_M4E=0` selects the previous two-pass / tile-parallel path). The graph reserves a worst-case upper bound derived from the frame header (tile geometry, in-loop filter strips, per-chain scratch) before the frame starts, so the allocation peak `P` measured in a budgeted run is larger than on the previous path (for example about 2.7 GB for 8K 10-bit at 16 threads and `max_frame_delay = 4`). The contract is unchanged: `P` is deterministic, `allocation_limit = Some(P)` decodes with identical output, and `Some(P - 1)` fails with `Error::BudgetExceeded { requested: P, .. }`. Callers that size `allocation_limit` from an earlier measurement should re-measure, or set `max_frame_delay = 1` / `AV1OXIDE_M4E=0` to keep the earlier footprint.

#### Measured Technical Factors Behind the AV1 Runtime Difference (`~1.41×–1.68×`)

- **Slice Bounds Checking (`23%–50%` of decode time):** High-resolution frames traverse millions of `4×4` / `8×8` blocks and neighbor tables. Whereas C `dav1d` accesses these structures through unchecked raw pointer arithmetic (`ptr += offset`), the entire non-DSP decoder core in `av1oxide` is compiled under `#![forbid(unsafe_code)]` and performs runtime bounds checks on every slice index (`slice[i]`). This accounts for the primary portion of the `~1.65×–1.71×` ratio measured between pure C and pure Rust when SIMD is disabled on both sides.
- **SIMD Entry Validation and Zero Over-Read (`~2–5 ns` per call):** C `dav1d` Assembly routines perform no entry length checks and read 16–64 bytes past the end of buffers into padding regions (over-read). Every SIMD function in `av1oxide` validates slice length preconditions on entry and uses masked or bounded loads at edges to avoid reading past slice bounds; on short (`10–20 ns`) small-block (`4×4`) calls, this validation adds `15%–25%` execution time.
- **Hand-Written Assembly vs. Compiler (`LLVM`) Code Generation:** `dav1d` uses approximately `265,000` lines of hand-written NASM/GAS Assembly that bypass standard function calling conventions (ABI) and manage CPU flag registers and 32 `zmm` registers directly, whereas `av1oxide` compiles stable Rust `core::arch` intrinsics through the standard LLVM ABI frame.

#### Measured Technical Factors Behind the Memory (`Peak RSS`) and `.avif` Behavior

- **Single-Thread Baseline and Binary Code Pages (`1.33×–2.04×` RSS on small streams):** On low- and medium-resolution streams (`16×16` to `640×480`), `av1oxide` live heap usage is `0.28–8.25 MiB` across both architectures, while process resident set size (`7.5–16.9 MiB` on Linux `x86_64`, `4.2–15.4 MiB` on macOS `aarch64`) reflects the statically linked Rust runtime and SIMD dispatch code pages (`10.3 MiB` ELF on `x86_64`, `3.5 MiB` Mach-O on `aarch64`) compared to `dav1d`'s smaller C binary mapping.
- **8K Strip-Based Film Grain, Wavefront Tiles, and Keyframe `RefMvs`/`tmvs` Skipping (`1.08×–1.09×` single-thread, `0.75×–1.01×` multi-thread RSS):** Skipping unused `RefMvs::grid` and `tmvs` allocations on `Key`/`Intra` frames, replacing full-frame `pre_cdef` copies with a `4`-row `LrCdefBackup` boundary buffer, executing `LoopFilter`/`CDEF`/`LR` in-place across parallel strips, and scheduling tile decoding in wavefronts reduced `test25_8k_444_fg` (`7680×4320`, `4:4:4` + FG) multi-thread Peak RSS to `1,063.6 MiB` (`0.75×` at `t=8` on `x86_64`, `345.1 ms` / `1.78×` vs. `dav1d`) and `test25_8k_120_tile` (`t=16` on `x86_64`) decode time from `477.7 ms` (`2.83×`) in `v0.5.0` to `385.6 ms` (`2.39×`, live heap `550.2 MiB`, Peak RSS `855.1 MiB` / `0.84×` vs. `dav1d`).
- **Multi-Tile Scratch Reuse (`0.61×–0.63×` RSS on `x86_64`, `0.98×–0.99×` on Apple M4 Pro):** On `test10103_coklu_tile` (10-bit monochrome, 1–32 tiles per frame), `av1oxide` records `172.6–181.1 MiB` Peak RSS (`77.4 MiB` live heap) vs. `275.9–299.0 MiB` for `dav1d` (`0.61×–0.63×`) at `t=16` on Linux `x86_64`, and `103.2–103.7 MiB` Peak RSS (`67.2–67.5 MiB` live heap) vs. `104.7–104.9 MiB` for `dav1d` (`0.98×–0.99×`) at `t=14` on Apple M4 Pro, by reusing bounded worker scratch slots (`ScratchPool`) and recycled plane buffers (`DecodeBufPool`) on demand.
- **`.avif` Native `u8` Planes, `libyuv=OFF` vs. `libyuv=ON`, and Stage Breakdown:** Storing `8-bit` AVIF channels natively as `u8` (`AvifPlane::U8`) and executing specialized `(9, 3, 3, 1)/16` row-pair YUVA→RGB conversion across `std::thread::scope` strips reduced `x86_64` `avif_corpus_156_t4` time to `2,171.8 ms` (`0.876×` vs. C `libavif` `libyuv=OFF`, Peak RSS `125.5 MiB` / `1.21×`, live heap `51.7 MiB`) and `avif_bbb_4k_t8` time to `87.3 ms` (`0.318×` vs. `libyuv=OFF`, Peak RSS `63.4 MiB` / `1.23×`). When C `libavif` enables hand-written `libyuv` SIMD assembly (`1960` on `x86_64`, `1913` on Apple M4 Pro), its `YUVA → RGBA8` stage drops from `600.93 ms` to `59.47 ms` (`x86_64` corpus) and from `673.17 ms` to `49.34 ms` (M4 Pro corpus); against that production reference, `100% #![forbid(unsafe_code)]` `av1oxide::avif` measures `1.146×` (`x86_64`) and `1.220×` (M4 Pro) total on `avif_corpus_156_t4`, and `1.665×` (`x86_64`) and `1.880×` (M4 Pro) total on `avif_bbb_4k_t8`.

---

</details>

## License

[BSD-2-Clause](LICENSE)
