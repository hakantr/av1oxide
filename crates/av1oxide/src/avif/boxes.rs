//! ISOBMFF (`ISO/IEC 14496-12`), HEIF/MIAF (`ISO/IEC 23008-12`) ve AVIF (`v1.1.0`)
//! kutu ayrıştırıcısı.

#![forbid(unsafe_code)]

use alloc::borrow::Cow;
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;
#[cfg(feature = "std")]
use std::io::Read;

#[cfg(feature = "std")]
use flate2::bufread::{DeflateDecoder, GzDecoder, ZlibDecoder};

use crate::avif::image::{
    CleanAperture, ColorInfo, ContentLightLevel, MasteringDisplay, PixelAspectRatio,
};
use crate::error::{Error, Result};
use crate::frame::butce::{Butce, ButceTutucu, arc_alloc_bytes, kopya_vec};

/// AVIF / HEIF dosya imzasında kabul edilen `ftyp` marka kodları.
const SUPPORTED_BRANDS: &[[u8; 4]] = &[
    *b"avif", *b"avis", *b"avio", *b"mif1", *b"msf1", *b"miaf", *b"MA1B", *b"MA1A",
];

/// Alfa yardımcı öğesi için standart URN tanımlayıcıları.
pub(crate) const ALPHA_AUX_URN_CICP: &str = "urn:mpeg:mpegB:cicp:systems:auxiliary:alpha";
pub(crate) const ALPHA_AUX_URN_HEVC: &str = "urn:mpeg:hevc:2015:auxid:1";

/// Ham ISOBMFF kutusu (`Box`).
#[derive(Clone, Copy, Debug)]
pub(crate) struct RawBox<'a> {
    pub(crate) box_type: [u8; 4],
    pub(crate) payload: &'a [u8],
    pub(crate) next_offset: usize,
}

/// `av1C` (`AV1CodecConfigurationRecord`) özelliği.
#[allow(dead_code)]
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Av1CProperty {
    pub(crate) seq_profile: u8,
    pub(crate) seq_level_idx_0: u8,
    pub(crate) seq_tier_0: u8,
    pub(crate) high_bitdepth: bool,
    pub(crate) twelve_bit: bool,
    pub(crate) monochrome: bool,
    pub(crate) chroma_subsampling_x: u8,
    pub(crate) chroma_subsampling_y: u8,
    pub(crate) chroma_sample_position: u8,
    pub(crate) config_obus: Vec<u8>,
}

/// `ipco` kutusu içindeki tekil özellik girişi.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum ItemProperty {
    /// `ispe`: görüntü genişliği ve yüksekliği.
    Ispe { width: u32, height: u32 },
    /// `pixi`: kanal başına bit derinlikleri.
    Pixi { bits_per_channel: Vec<u8> },
    /// `av1C`: AV1 codec yapılandırma kaydı.
    Av1C(Av1CProperty),
    /// `colr` (`nclx`): CICP / H.273 renk tanımlayıcıları.
    ColrNclx(ColorInfo),
    /// `colr` (`rICC` veya `prof`): ham ICC renk profili baytları.
    ColrIcc(Vec<u8>),
    /// `clap`: kesirli temiz açıklık (kırpma) bölgesi.
    Clap(CleanAperture),
    /// `irot`: saat yönünün tersine döndürme açısı (`0`, `1` = 90°, `2` = 180°, `3` = 270°).
    Irot(u8),
    /// `imir`: aynalama ekseni (`0` = dikey eksen / üst-alt, `1` = yatay eksen / sol-sağ).
    Imir(u8),
    /// `pasp`: piksel en-boy oranı.
    Pasp(PixelAspectRatio),
    /// `clli`: içerik ışık düzeyi bilgisi.
    Clli(ContentLightLevel),
    /// `mdcv`: referans ekran renk hacmi metaverisi.
    Mdcv(MasteringDisplay),
    /// `a1op`: AV1 çalışma noktası (`operating_point`) seçimi.
    A1op(u8),
    /// `a1lx`: AV1 katmanlı görüntü indeksleme bayt boyutları (`[layer0, layer1, layer2]`).
    A1lx([usize; 3]),
    /// `lsel`: AV1 uzamsal katman (`layer_id`) seçimi.
    Lsel(u16),
    /// `auxC`: yardımcı görüntü türü URN dizesi ve alt tür verisi.
    AuxC { aux_type: String, subtype: Vec<u8> },
    /// `cmpC`: ISO/IEC 23008-12 sıkıştırma yapılandırma özelliği (`defl`, `zlib`, `gzip`).
    CmpC { compression_type: [u8; 4] },
    /// Tanınmayan özellik kutusu.
    Unknown([u8; 4]),
}

/// `ipma` öğe-özellik ilişkilendirme kaydı.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PropertyAssoc {
    /// 1 tabanlı `ipco` özellik indeksi (`0` = ilişkilendirme yok).
    pub(crate) property_index: u16,
    /// Özelliğin zorunlu (`essential`) olup olmadığı.
    pub(crate) essential: bool,
}

/// `infe` öğe bilgi kaydı.
#[allow(dead_code)]
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ItemInfoEntry {
    pub(crate) item_id: u32,
    pub(crate) item_type: [u8; 4],
    pub(crate) item_name: String,
    pub(crate) content_type: String,
    pub(crate) content_encoding: String,
    pub(crate) hidden: bool,
}

/// `iloc` içindeki tekil veri parçası (`extent`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct IlocExtent {
    pub(crate) extent_index: u64,
    pub(crate) extent_offset: u64,
    pub(crate) extent_length: u64,
}

/// `iloc` öğe konum kaydı.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct IlocItem {
    pub(crate) item_id: u32,
    pub(crate) construction_method: u8,
    pub(crate) data_reference_index: u16,
    pub(crate) base_offset: u64,
    pub(crate) extents: Vec<IlocExtent>,
}

/// `iref` öğe referans kaydı.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ItemReference {
    pub(crate) ref_type: [u8; 4],
    pub(crate) from_item_id: u32,
    pub(crate) to_item_ids: Vec<u32>,
}

/// `grpl` kutusu içindeki varlık grubu (`EntityToGroupBox`) kaydı.
#[allow(dead_code)]
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct EntityToGroup {
    pub(crate) grouping_type: [u8; 4],
    pub(crate) group_id: u32,
    pub(crate) entity_ids: Vec<u32>,
}

// Dosyadan gelen kimlikler için std kipinde rastgele anahtar kullanılır.
// IndexMap ve IndexSet yineleme sırasını hash değerlerinden bağımsız tutar.
#[cfg(feature = "std")]
type ItemIdHasher = std::hash::RandomState;

// no_std kipinde platform rastgelelik kaynağı gerektirmeyen hasher kullanılır.
#[cfg(not(feature = "std"))]
type ItemIdHasher = rustc_hash::FxBuildHasher;

/// Dosyadaki öğe kimlikleri için ekleme sırasını koruyan harita.
pub(crate) type ItemIndexMap<K, V> = indexmap::IndexMap<K, V, ItemIdHasher>;

/// Dosyadaki öğe kimlikleri için ekleme sırasını koruyan küme.
pub(crate) type ItemIndexSet<T> = indexmap::IndexSet<T, ItemIdHasher>;

/// `idat` kutusu depolaması: normal `meta` kutusunda dosya içi ofset aralığı (`0` kopya,
/// öz-referanssız), `cmin` sıkıştırılmış `meta` kutusunda sahipli bayt vektörü.
#[derive(Clone, Debug)]
pub(crate) enum IdatStorage {
    Empty,
    FileRange(core::ops::Range<usize>),
    Owned(Vec<u8>),
}

/// Ayrıştırılmış AVIF / ISOBMFF kapsayıcı yapısı.
#[allow(dead_code)]
#[derive(Clone, Debug)]
pub(crate) struct AvifContainer<'a> {
    pub(crate) file_data: Cow<'a, [u8]>,
    pub(crate) major_brand: [u8; 4],
    pub(crate) compatible_brands: Vec<[u8; 4]>,
    pub(crate) primary_item_id: u32,
    pub(crate) items: ItemIndexMap<u32, ItemInfoEntry>,
    pub(crate) properties: Vec<ItemProperty>,
    pub(crate) associations: ItemIndexMap<u32, Vec<PropertyAssoc>>,
    pub(crate) locations: ItemIndexMap<u32, IlocItem>,
    pub(crate) references: Vec<ItemReference>,
    pub(crate) entity_groups: Vec<EntityToGroup>,
    pub(crate) idat: IdatStorage,
    pub(crate) owned_bytes: usize,
    pub(crate) _guard: Arc<ButceTutucu>,
}

/// Tek bir sıkıştırılmış HEIF öğesi veya `cmin` kutusu için azami açılmış boyut (`64 MiB`).
#[cfg(feature = "std")]
const MAX_DECOMPRESSED_BYTES: usize = 64 * 1024 * 1024;
/// Sıkıştırma oranı denetiminin devreye girdiği alt eşik (`64 KiB`).
#[cfg(feature = "std")]
const ZIP_BOMB_THRESHOLD_BYTES: usize = 64 * 1024;
/// `ZIP_BOMB_THRESHOLD_BYTES` üzerinde izin verilen azami genişleme oranı (`1024:1`).
#[cfg(feature = "std")]
const MAX_EXPANSION_RATIO: usize = 1024;

/// `flate2::bufread` açıcılarının zlib-rs durumu ve DEFLATE penceresi için
/// ayırdığı bellek karşılığı (`48 KiB` toplam bütçe). zlib-rs 0.6.9 bu durum
/// ve pencereyi hizalama payıyla birlikte tek ayırmada kurar.
#[cfg(feature = "std")]
pub(crate) const FLATE2_DECOMPRESS_STATE_BYTES: usize = 48 * 1024;

#[cfg(feature = "std")]
fn decompress_bounded<R: Read>(
    mut reader: R,
    compressed_len: usize,
    state_guard: ButceTutucu,
    butce: &Arc<Butce>,
) -> Result<(Vec<u8>, ButceTutucu)> {
    let ratio_limit = compressed_len
        .saturating_mul(MAX_EXPANSION_RATIO)
        .max(ZIP_BOMB_THRESHOLD_BYTES);
    let hard_cap = MAX_DECOMPRESSED_BYTES.min(ratio_limit);
    let mut out = Vec::new();
    let mut guard = ButceTutucu::bos(butce);
    let mut chunk = [0u8; 8192];

    loop {
        let budget_rem = butce.kalan();
        let free_in_out = out.capacity() - out.len();
        let max_new = budget_rem.map_or(usize::MAX, |r| free_in_out.saturating_add(r));
        let cap_rem = hard_cap.saturating_sub(out.len());
        let step_limit = cap_rem.min(max_new);
        if step_limit == 0 {
            let mut probe = [0u8; 1];
            let extra = reader.read(&mut probe).map_err(|_| {
                Error::InvalidData("sıkıştırılmış HEIF verisi bozuk veya sağlama özeti hatalı")
            })?;
            if extra > 0 {
                if cap_rem == 0 {
                    return Err(Error::BudgetExceeded {
                        requested: hard_cap.saturating_add(1),
                        limit: hard_cap,
                    });
                }
                guard.ekle(1)?;
                out.try_reserve_exact(1).map_err(|_| {
                    guard.dusur(1);
                    Error::AllocationFailed {
                        requested: out.len().saturating_add(1),
                    }
                })?;
                out.push(probe[0]);
                continue;
            }
            break;
        }

        let to_read = chunk.len().min(step_limit);
        let n = reader.read(&mut chunk[..to_read]).map_err(|_| {
            Error::InvalidData("sıkıştırılmış HEIF verisi bozuk veya sağlama özeti hatalı")
        })?;
        if n == 0 {
            break;
        }
        if out.capacity() - out.len() < n {
            let needed = out.len().saturating_add(n);
            let max_allowed_cap = out
                .capacity()
                .saturating_add(budget_rem.unwrap_or(hard_cap))
                .min(hard_cap);
            let target_cap = out
                .capacity()
                .saturating_mul(2)
                .max(256)
                .min(max_allowed_cap)
                .max(needed);
            let add_cap = target_cap - out.capacity();
            guard.ekle(add_cap)?;
            out.try_reserve_exact(target_cap - out.len()).map_err(|_| {
                guard.dusur(add_cap);
                Error::AllocationFailed {
                    requested: target_cap,
                }
            })?;
        }
        out.extend_from_slice(&chunk[..n]);
    }
    drop(reader);
    drop(state_guard);
    if out.capacity() > out.len() {
        let old_cap = out.capacity();
        out.shrink_to_fit();
        let saved = old_cap.saturating_sub(out.capacity());
        if saved > 0 {
            guard.dusur(saved);
        }
    }
    Ok((out, guard))
}

#[cfg(feature = "std")]
fn decompress_zlib(
    data: &[u8],
    orig_compressed_len: usize,
    butce: &Arc<Butce>,
) -> Result<(Vec<u8>, ButceTutucu)> {
    let state_guard = Butce::tut(butce, FLATE2_DECOMPRESS_STATE_BYTES)?;
    decompress_bounded(
        ZlibDecoder::new(data),
        orig_compressed_len,
        state_guard,
        butce,
    )
}

#[cfg(feature = "std")]
fn decompress_deflate(
    data: &[u8],
    orig_compressed_len: usize,
    butce: &Arc<Butce>,
) -> Result<(Vec<u8>, ButceTutucu)> {
    let state_guard = Butce::tut(butce, FLATE2_DECOMPRESS_STATE_BYTES)?;
    decompress_bounded(
        DeflateDecoder::new(data),
        orig_compressed_len,
        state_guard,
        butce,
    )
}

#[cfg(feature = "std")]
fn decompress_gzip(
    data: &[u8],
    orig_compressed_len: usize,
    butce: &Arc<Butce>,
) -> Result<(Vec<u8>, ButceTutucu)> {
    let state_guard = Butce::tut(butce, FLATE2_DECOMPRESS_STATE_BYTES)?;
    decompress_bounded(
        GzDecoder::new(data),
        orig_compressed_len,
        state_guard,
        butce,
    )
}

pub(crate) fn decompress_by_fourcc(
    compression_type: &[u8; 4],
    data: &[u8],
    orig_compressed_len: usize,
    butce: &Arc<Butce>,
) -> Result<(Vec<u8>, ButceTutucu)> {
    #[cfg(feature = "std")]
    {
        match compression_type {
            b"defl" => decompress_deflate(data, orig_compressed_len, butce),
            b"zlib" => decompress_zlib(data, orig_compressed_len, butce),
            b"gzip" => decompress_gzip(data, orig_compressed_len, butce),
            _ => Err(Error::Unsupported(
                "desteklenmeyen cmpC sıkıştırma algoritması",
            )),
        }
    }
    #[cfg(not(feature = "std"))]
    {
        let _ = (compression_type, data, orig_compressed_len, butce);
        Err(Error::Unsupported(
            "compressed HEIF boxes require the std feature",
        ))
    }
}

pub(crate) fn read_i16_be(buf: &[u8], offset: usize) -> Option<i16> {
    let bytes = buf.get(offset..offset.checked_add(2)?)?;
    Some(i16::from_be_bytes([bytes[0], bytes[1]]))
}

pub(crate) fn read_u16_be(buf: &[u8], offset: usize) -> Option<u16> {
    let bytes = buf.get(offset..offset.checked_add(2)?)?;
    Some(u16::from_be_bytes([bytes[0], bytes[1]]))
}

pub(crate) fn read_u32_be(buf: &[u8], offset: usize) -> Option<u32> {
    let bytes = buf.get(offset..offset.checked_add(4)?)?;
    Some(u32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
}

pub(crate) fn read_i32_be(buf: &[u8], offset: usize) -> Option<i32> {
    let bytes = buf.get(offset..offset.checked_add(4)?)?;
    Some(i32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
}

pub(crate) fn read_u64_be(buf: &[u8], offset: usize) -> Option<u64> {
    let bytes = buf.get(offset..offset.checked_add(8)?)?;
    Some(u64::from_be_bytes([
        bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
    ]))
}

pub(crate) fn read_i64_be(buf: &[u8], offset: usize) -> Option<i64> {
    let bytes = buf.get(offset..offset.checked_add(8)?)?;
    Some(i64::from_be_bytes([
        bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
    ]))
}

fn read_uint_n(buf: &[u8], offset: usize, size: usize) -> Option<u64> {
    match size {
        0 => Some(0),
        4 => read_u32_be(buf, offset).map(u64::from),
        8 => read_u64_be(buf, offset),
        _ => None,
    }
}

/// NUL sonlandırmalı UTF-8 ISOBMFF dizesini yığın tahsisi yapmadan ödünç dilim olarak okur.
fn read_cstr_slice(buf: &[u8], offset: usize) -> Result<(&str, usize)> {
    let tail = buf
        .get(offset..)
        .ok_or(Error::InvalidData("ISOBMFF dize ofseti sınır dışında"))?;
    let nul_pos =
        memchr::memchr(0, tail).ok_or(Error::InvalidData("ISOBMFF dizesi NUL ile sonlanmıyor"))?;
    let s = core::str::from_utf8(&tail[..nul_pos])
        .map_err(|_| Error::InvalidData("ISOBMFF dizesi geçerli UTF-8 değil"))?;
    Ok((s, offset + nul_pos + 1))
}

/// Dize uzunluğunu tahsisten **önce** bütçe defterine işler ve `try_reserve_exact` ile ayırır.
fn alloc_string_budgeted(s: &str, guard: &mut ButceTutucu) -> Result<String> {
    if s.is_empty() {
        return Ok(String::new());
    }
    guard.ekle(s.len())?;
    let mut out = String::new();
    out.try_reserve_exact(s.len()).map_err(|_| {
        guard.dusur(s.len());
        Error::AllocationFailed { requested: s.len() }
    })?;
    out.push_str(s);
    Ok(out)
}

/// Bayt dilimini tahsisten **önce** bütçe defterine işler ve `kopya_vec` ile ayırır.
fn copy_slice_budgeted(src: &[u8], guard: &mut ButceTutucu) -> Result<Vec<u8>> {
    if src.is_empty() {
        return Ok(Vec::new());
    }
    guard.ekle(src.len())?;
    kopya_vec(src).inspect_err(|_| {
        guard.dusur(src.len());
    })
}

/// Verilen dilim içindeki sıradaki alt ISOBMFF kutusunu okur (`size == 0` reddedilir).
pub(crate) fn read_box_header(buf: &[u8], offset: usize) -> Result<Option<RawBox<'_>>> {
    read_box_header_inner(buf, offset, false)
}

/// Verilen dilim içindeki sıradaki üst düzey ISOBMFF kutusunu okur (`ftyp` hariç `size == 0` EOF'a uzanır).
pub(crate) fn read_top_box_header(buf: &[u8], offset: usize) -> Result<Option<RawBox<'_>>> {
    read_box_header_inner(buf, offset, true)
}

fn read_box_header_inner(
    buf: &[u8],
    offset: usize,
    allow_eof_size_zero: bool,
) -> Result<Option<RawBox<'_>>> {
    if offset == buf.len() {
        return Ok(None);
    }
    if buf.len().saturating_sub(offset) < 8 {
        return Err(Error::InvalidData("kesik ISOBMFF kutu başlığı (< 8 bayt)"));
    }
    let size32 = read_u32_be(buf, offset).ok_or(Error::InvalidData("kutu boyutu okunamadı"))?;
    let t_slice = buf
        .get(offset + 4..offset + 8)
        .ok_or(Error::InvalidData("kutu türü okunamadı"))?;
    let box_type = [t_slice[0], t_slice[1], t_slice[2], t_slice[3]];

    let (mut header_len, total_size): (usize, usize) = match size32 {
        0 => {
            if !allow_eof_size_zero || &box_type == b"ftyp" {
                return Err(Error::InvalidData(
                    "ISOBMFF alt kutusunda veya ftyp kutusunda size=0 kullanılamaz",
                ));
            }
            (8, buf.len() - offset)
        }
        1 => {
            let size64 = read_u64_be(buf, offset + 8)
                .ok_or(Error::InvalidData("kesik 64-bit largesize kutu başlığı"))?;
            if size64 < 16 {
                return Err(Error::InvalidData("ISOBMFF largesize < 16"));
            }
            let sz = usize::try_from(size64)
                .map_err(|_| Error::InvalidData("ISOBMFF kutu boyutu usize sınırını aşıyor"))?;
            (16, sz)
        }
        s => {
            let sz = s as usize;
            if sz < 8 {
                return Err(Error::InvalidData("ISOBMFF kutu boyutu < 8"));
            }
            (8, sz)
        }
    };

    if box_type == *b"uuid" {
        header_len = header_len
            .checked_add(16)
            .ok_or(Error::InvalidData("uuid kutu başlığı taşması"))?;
        if total_size < header_len {
            return Err(Error::InvalidData(
                "uuid kutu boyutu başlık boyutundan küçük",
            ));
        }
    }

    let next_offset = offset
        .checked_add(total_size)
        .ok_or(Error::InvalidData("ISOBMFF kutu bitiş ofseti taşması"))?;
    if next_offset > buf.len() {
        return Err(Error::InvalidData(
            "ISOBMFF kutu boyutu tampon sınırını aşıyor",
        ));
    }
    let payload_start = offset
        .checked_add(header_len)
        .ok_or(Error::InvalidData("ISOBMFF kutu yük başlangıcı taşması"))?;
    let payload = &buf[payload_start..next_offset];
    Ok(Some(RawBox {
        box_type,
        payload,
        next_offset,
    }))
}

/// `FullBox` (`version: u8`, `flags: u24`) başlığını ayrıştırır.
pub(crate) fn read_full_box(payload: &[u8]) -> Result<(u8, u32, &[u8])> {
    if payload.len() < 4 {
        return Err(Error::InvalidData(
            "kesik ISOBMFF FullBox başlığı (< 4 bayt)",
        ));
    }
    let version = payload[0];
    let flags = ((payload[1] as u32) << 16) | ((payload[2] as u32) << 8) | (payload[3] as u32);
    Ok((version, flags, &payload[4..]))
}

pub(crate) fn is_supported_brand(brand: &[u8; 4]) -> bool {
    SUPPORTED_BRANDS.contains(brand)
}

/// Verilen bayt diliminin geçerli bir AVIF (`ftyp`) başlığı taşıyıp taşımadığını sınar.
#[must_use]
pub fn probe(data: &[u8]) -> bool {
    let Ok(Some(first)) = read_top_box_header(data, 0) else {
        return false;
    };
    if first.box_type != *b"ftyp"
        || first.payload.len() < 8
        || !first.payload.len().is_multiple_of(4)
    {
        return false;
    }
    let major = [
        first.payload[0],
        first.payload[1],
        first.payload[2],
        first.payload[3],
    ];
    if is_supported_brand(&major) {
        return true;
    }
    for compat in first.payload[8..].as_chunks::<4>().0 {
        if is_supported_brand(compat) {
            return true;
        }
    }
    false
}

enum MetaSource {
    FileRange(core::ops::Range<usize>),
    Owned(Vec<u8>),
}

/// Ödünç alınan dilim üzerinden ISOBMFF / AVIF kapsayıcı yapısını ayrıştırır.
pub(crate) fn parse_container<'a>(data: &'a [u8], butce: &Arc<Butce>) -> Result<AvifContainer<'a>> {
    parse_container_cow(Cow::Borrowed(data), butce)
}

/// Sahipli `Vec<u8>` tamponu üzerinden `'static` ömürlü AVIF kapsayıcı yapısını tek geçişte ayrıştırır.
pub(crate) fn parse_container_owned(
    data: Vec<u8>,
    butce: &Arc<Butce>,
) -> Result<AvifContainer<'static>> {
    parse_container_cow(Cow::Owned(data), butce)
}

fn parse_container_cow<'a>(data: Cow<'a, [u8]>, butce: &Arc<Butce>) -> Result<AvifContainer<'a>> {
    let mut offset = 0usize;
    let mut major_brand: Option<[u8; 4]> = None;
    let mut compatible_brands: Vec<[u8; 4]> = Vec::new();
    let mut ftyp_guard = ButceTutucu::bos(butce);
    let mut has_avif_brand = false;
    let mut meta_source: Option<MetaSource> = None;
    let mut _cmin_guard: Option<ButceTutucu> = None;

    {
        let slice: &[u8] = &data;
        let base_ptr = slice.as_ptr() as usize;
        while let Some(raw_box) = read_top_box_header(slice, offset)? {
            offset = raw_box.next_offset;
            match &raw_box.box_type {
                b"ftyp" => {
                    if major_brand.is_some() {
                        return Err(Error::InvalidData("birden fazla üst düzey ftyp kutusu"));
                    }
                    if raw_box.payload.len() < 8 || !raw_box.payload.len().is_multiple_of(4) {
                        return Err(Error::InvalidData(
                            "ftyp kutusu 8 bayttan kısa veya 4'ün katı değil",
                        ));
                    }
                    let major = [
                        raw_box.payload[0],
                        raw_box.payload[1],
                        raw_box.payload[2],
                        raw_box.payload[3],
                    ];
                    major_brand = Some(major);
                    if is_supported_brand(&major) {
                        has_avif_brand = true;
                    }
                    let compat_chunks = raw_box.payload[8..].as_chunks::<4>().0;
                    let compat_bytes = compat_chunks
                        .len()
                        .saturating_mul(core::mem::size_of::<[u8; 4]>());
                    ftyp_guard.ekle(compat_bytes)?;
                    compatible_brands
                        .try_reserve_exact(compat_chunks.len())
                        .map_err(|_| Error::AllocationFailed {
                            requested: compat_bytes,
                        })?;
                    for &compat in compat_chunks {
                        compatible_brands.push(compat);
                        if is_supported_brand(&compat) {
                            has_avif_brand = true;
                        }
                    }
                }
                b"meta" => {
                    if meta_source.is_some() {
                        return Err(Error::InvalidData("birden fazla üst düzey meta kutusu"));
                    }
                    let start = (raw_box.payload.as_ptr() as usize) - base_ptr;
                    let end = start + raw_box.payload.len();
                    meta_source = Some(MetaSource::FileRange(start..end));
                }
                b"cmin" => {
                    if meta_source.is_some() {
                        return Err(Error::InvalidData("birden fazla üst düzey meta kutusu"));
                    }
                    let (ver, _flags, body) = read_full_box(raw_box.payload)?;
                    if ver != 0 || body.len() < 4 {
                        return Err(Error::InvalidData("geçersiz cmin kutusu"));
                    }
                    let comp_type = [body[0], body[1], body[2], body[3]];
                    let payload_slice = &body[4..];
                    let (decompressed, guard) = decompress_by_fourcc(
                        &comp_type,
                        payload_slice,
                        payload_slice.len(),
                        butce,
                    )?;
                    meta_source = Some(MetaSource::Owned(decompressed));
                    _cmin_guard = Some(guard);
                }
                _ => {}
            }
        }
    }

    let major_brand = major_brand.ok_or(Error::InvalidData("AVIF dosyasında ftyp kutusu yok"))?;
    if !has_avif_brand {
        return Err(Error::InvalidData(
            "ftyp kutusu desteklenen bir AVIF/MIAF markası içermiyor",
        ));
    }
    let meta_src = meta_source.ok_or(Error::InvalidData("AVIF dosyasında meta kutusu yok"))?;
    parse_meta_box_cow(
        data,
        meta_src,
        major_brand,
        compatible_brands,
        Some(ftyp_guard),
        true,
        butce,
    )
}

/// Bir `meta` kutusu yükünü (üst düzey veya `trak` içi gömülü) [`AvifContainer`] olarak ayrıştırır.
pub(crate) fn parse_meta_box<'a>(
    file_data: &'a [u8],
    meta_raw: Cow<'a, [u8]>,
    major_brand: [u8; 4],
    compatible_brands: Vec<[u8; 4]>,
    require_pitm: bool,
    butce: &Arc<Butce>,
) -> Result<AvifContainer<'a>> {
    let meta_src = match meta_raw {
        Cow::Borrowed(s) => {
            let base_ptr = file_data.as_ptr() as usize;
            let start = (s.as_ptr() as usize) - base_ptr;
            MetaSource::FileRange(start..start + s.len())
        }
        Cow::Owned(v) => MetaSource::Owned(v),
    };
    parse_meta_box_cow(
        Cow::Borrowed(file_data),
        meta_src,
        major_brand,
        compatible_brands,
        None,
        require_pitm,
        butce,
    )
}

fn parse_meta_box_cow<'a>(
    file_data: Cow<'a, [u8]>,
    meta_src: MetaSource,
    major_brand: [u8; 4],
    compatible_brands: Vec<[u8; 4]>,
    initial_guard: Option<ButceTutucu>,
    require_pitm: bool,
    butce: &Arc<Butce>,
) -> Result<AvifContainer<'a>> {
    let mut primary_item_id: Option<u32> = None;
    let mut items: ItemIndexMap<u32, ItemInfoEntry> = ItemIndexMap::default();
    let mut properties: Vec<ItemProperty> = Vec::new();
    let mut associations: ItemIndexMap<u32, Vec<PropertyAssoc>> = ItemIndexMap::default();
    let mut locations: ItemIndexMap<u32, IlocItem> = ItemIndexMap::default();
    let mut references: Vec<ItemReference> = Vec::new();
    let mut entity_groups: Vec<EntityToGroup> = Vec::new();
    let mut seen_pitm = false;
    let mut seen_iinf = false;
    let mut seen_iprp = false;
    let mut seen_iloc = false;
    let mut seen_iref = false;
    let mut seen_grpl = false;
    let mut seen_idat = false;
    let mut idat = IdatStorage::Empty;
    let mut idat_owned_bytes = 0usize;
    let mut container_guard = match initial_guard {
        Some(g) => g,
        None => {
            let mut g = ButceTutucu::bos(butce);
            let brand_bytes = compatible_brands
                .capacity()
                .saturating_mul(core::mem::size_of::<[u8; 4]>());
            g.ekle(brand_bytes)?;
            g
        }
    };
    let mut has_hdlr = false;

    {
        let (meta_slice, is_borrowed): (&[u8], bool) = match &meta_src {
            MetaSource::FileRange(r) => (&file_data[r.clone()], true),
            MetaSource::Owned(v) => (v.as_slice(), false),
        };
        let (meta_version, _meta_flags, meta_children) = read_full_box(meta_slice)?;
        if meta_version != 0 {
            return Err(Error::Unsupported(
                "meta kutusu sürümü 0 dışında desteklenmiyor",
            ));
        }

        let base_ptr = file_data.as_ptr() as usize;
        let mut m_off = 0usize;
        while let Some(child) = read_box_header(meta_children, m_off)? {
            m_off = child.next_offset;
            match &child.box_type {
                b"hdlr" => {
                    if has_hdlr {
                        return Err(Error::InvalidData("meta içinde birden fazla hdlr kutusu"));
                    }
                    let (ver, _flags, body) = read_full_box(child.payload)?;
                    if ver != 0 || body.len() < 8 {
                        return Err(Error::InvalidData("geçersiz hdlr kutusu"));
                    }
                    let handler_type = &body[4..8];
                    if handler_type != b"pict" {
                        return Err(Error::InvalidData("meta hdlr türü 'pict' değil"));
                    }
                    has_hdlr = true;
                }
                b"pitm" => {
                    if seen_pitm {
                        return Err(Error::InvalidData("meta içinde birden fazla pitm kutusu"));
                    }
                    seen_pitm = true;
                    let (ver, _flags, body) = read_full_box(child.payload)?;
                    let id = match ver {
                        0 => u32::from(
                            read_u16_be(body, 0)
                                .ok_or(Error::InvalidData("kesik pitm v0 kutusu"))?,
                        ),
                        1 => read_u32_be(body, 0)
                            .ok_or(Error::InvalidData("kesik pitm v1 kutusu"))?,
                        _ => return Err(Error::Unsupported("desteklenmeyen pitm sürümü")),
                    };
                    if id == 0 {
                        return Err(Error::InvalidData("pitm item_id 0 olamaz"));
                    }
                    primary_item_id = Some(id);
                }
                b"iinf" => {
                    if seen_iinf {
                        return Err(Error::InvalidData("meta içinde birden fazla iinf kutusu"));
                    }
                    seen_iinf = true;
                    parse_iinf(child.payload, &mut items, &mut container_guard)?;
                }
                b"iprp" => {
                    if seen_iprp {
                        return Err(Error::InvalidData("meta içinde birden fazla iprp kutusu"));
                    }
                    seen_iprp = true;
                    parse_iprp(
                        child.payload,
                        &mut properties,
                        &mut associations,
                        &mut container_guard,
                    )?;
                }
                b"iloc" => {
                    if seen_iloc {
                        return Err(Error::InvalidData("meta içinde birden fazla iloc kutusu"));
                    }
                    seen_iloc = true;
                    parse_iloc(child.payload, &mut locations, &mut container_guard)?;
                }
                b"iref" => {
                    if seen_iref {
                        return Err(Error::InvalidData("meta içinde birden fazla iref kutusu"));
                    }
                    seen_iref = true;
                    parse_iref(child.payload, &mut references, &mut container_guard, butce)?;
                }
                b"grpl" => {
                    if seen_grpl {
                        return Err(Error::InvalidData("meta içinde birden fazla grpl kutusu"));
                    }
                    seen_grpl = true;
                    parse_grpl(child.payload, &mut entity_groups, &mut container_guard)?;
                }
                b"idat" => {
                    if seen_idat {
                        return Err(Error::InvalidData("meta içinde birden fazla idat kutusu"));
                    }
                    seen_idat = true;
                    if idat_owned_bytes > 0 {
                        container_guard.dusur(idat_owned_bytes);
                        idat_owned_bytes = 0;
                    }
                    idat = if is_borrowed {
                        let child_ptr = child.payload.as_ptr() as usize;
                        let off = child_ptr - base_ptr;
                        IdatStorage::FileRange(off..off + child.payload.len())
                    } else {
                        let len = child.payload.len();
                        container_guard.ekle(len)?;
                        let v = kopya_vec(child.payload).inspect_err(|_| {
                            container_guard.dusur(len);
                        })?;
                        idat_owned_bytes = len;
                        IdatStorage::Owned(v)
                    };
                }
                _ => {}
            }
        }
    }

    if !has_hdlr {
        return Err(Error::InvalidData("meta kutusunda hdlr alt kutusu eksik"));
    }
    let primary_item_id = if require_pitm {
        if (major_brand == *b"tmap" || compatible_brands.contains(b"tmap"))
            && !items.values().any(|it| &it.item_type == b"tmap")
        {
            return Err(Error::InvalidData(
                "tmap markalı dosyada tmap öğesi bulunamadı",
            ));
        }
        primary_item_id.ok_or(Error::InvalidData("meta kutusunda pitm alt kutusu eksik"))?
    } else {
        primary_item_id.unwrap_or(0)
    };
    let guard = container_guard.into_arc()?;
    let owned_bytes = guard.bayt().saturating_add(arc_alloc_bytes::<Butce>());

    Ok(AvifContainer {
        file_data,
        major_brand,
        compatible_brands,
        primary_item_id,
        items,
        properties,
        associations,
        locations,
        references,
        entity_groups,
        idat,
        owned_bytes,
        _guard: guard,
    })
}

fn parse_grpl(
    payload: &[u8],
    groups: &mut Vec<EntityToGroup>,
    guard: &mut ButceTutucu,
) -> Result<()> {
    let mut box_count = 0usize;
    let mut scan_off = 0usize;
    while let Some(child) = read_box_header(payload, scan_off)? {
        scan_off = child.next_offset;
        box_count += 1;
    }
    if box_count > 0 {
        let vec_bytes = box_count.saturating_mul(core::mem::size_of::<EntityToGroup>());
        guard.ekle(vec_bytes)?;
        groups.try_reserve_exact(box_count).map_err(|_| {
            guard.dusur(vec_bytes);
            Error::AllocationFailed {
                requested: vec_bytes,
            }
        })?;
    }

    let mut offset = 0usize;
    while let Some(child) = read_box_header(payload, offset)? {
        offset = child.next_offset;
        let (_ver, _flags, body) = read_full_box(child.payload)?;
        let group_id = read_u32_be(body, 0).ok_or(Error::InvalidData("kesik grpl group_id"))?;
        let num_entities = read_u32_be(body, 4)
            .ok_or(Error::InvalidData("kesik grpl num_entities_in_group"))?
            as usize;
        let rem_bytes = body.len().saturating_sub(8);
        let needed_bytes = num_entities
            .checked_mul(4)
            .ok_or(Error::InvalidData("grpl entity sayısı taşması"))?;
        if needed_bytes > rem_bytes {
            return Err(Error::InvalidData("kesik grpl varlık kimlik listesi"));
        }
        let alloc_bytes = num_entities.saturating_mul(core::mem::size_of::<u32>());
        guard.ekle(alloc_bytes)?;
        let mut entity_ids = Vec::new();
        entity_ids
            .try_reserve_exact(num_entities)
            .map_err(|_| Error::AllocationFailed {
                requested: alloc_bytes,
            })?;
        for i in 0..num_entities {
            let eid =
                read_u32_be(body, 8 + i * 4).ok_or(Error::InvalidData("kesik grpl entity_id"))?;
            entity_ids.push(eid);
        }
        groups.push(EntityToGroup {
            grouping_type: child.box_type,
            group_id,
            entity_ids,
        });
    }
    Ok(())
}

/// `ItemIndexMap<K, V>` (`indexmap 2.x`: `Vec<Bucket<K, V>>` + `hashbrown::RawTable<usize>`)
/// için `cap` girdilik rezervasyonun gerçek yığın bayt tahminini döndürür.
fn indexmap_table_bytes<K, V>(cap: usize) -> usize {
    if cap == 0 {
        return 0;
    }
    let bucket_size = core::mem::size_of::<(usize, K, V)>();
    let entries_bytes = cap.saturating_mul(bucket_size);
    let raw_buckets = cap.saturating_mul(8).div_ceil(7).max(4).next_power_of_two();
    let indices_bytes = raw_buckets
        .saturating_mul(core::mem::size_of::<usize>() + 1)
        .saturating_add(16);
    entries_bytes.saturating_add(indices_bytes)
}

fn reserve_indexmap_exact<K, V>(
    map: &mut ItemIndexMap<K, V>,
    additional: usize,
    guard: &mut ButceTutucu,
) -> Result<()> {
    if additional == 0 {
        return Ok(());
    }
    if map.capacity() - map.len() < additional {
        let old_bytes = indexmap_table_bytes::<K, V>(map.capacity());
        let new_cap = map.len().saturating_add(additional);
        let new_bytes = indexmap_table_bytes::<K, V>(new_cap);
        let delta = new_bytes.saturating_sub(old_bytes);
        guard.ekle(delta)?;
        map.try_reserve_exact(additional).map_err(|_| {
            guard.dusur(delta);
            Error::AllocationFailed {
                requested: new_bytes,
            }
        })?;
        let actual_bytes = indexmap_table_bytes::<K, V>(map.capacity());
        let actual_delta = actual_bytes.saturating_sub(old_bytes);
        if actual_delta > delta {
            guard.ekle(actual_delta - delta)?;
        } else if delta > actual_delta {
            guard.dusur(delta - actual_delta);
        }
    }
    Ok(())
}

pub(crate) fn reserve_indexset_exact<T>(
    set: &mut ItemIndexSet<T>,
    additional: usize,
    guard: &mut ButceTutucu,
) -> Result<()> {
    if additional == 0 {
        return Ok(());
    }
    if set.capacity() - set.len() < additional {
        let old_bytes = indexmap_table_bytes::<T, ()>(set.capacity());
        let new_cap = set.len().saturating_add(additional);
        let new_bytes = indexmap_table_bytes::<T, ()>(new_cap);
        let delta = new_bytes.saturating_sub(old_bytes);
        guard.ekle(delta)?;
        set.try_reserve_exact(additional).map_err(|_| {
            guard.dusur(delta);
            Error::AllocationFailed {
                requested: new_bytes,
            }
        })?;
        let actual_bytes = indexmap_table_bytes::<T, ()>(set.capacity());
        let actual_delta = actual_bytes.saturating_sub(old_bytes);
        if actual_delta > delta {
            guard.ekle(actual_delta - delta)?;
        } else if delta > actual_delta {
            guard.dusur(delta - actual_delta);
        }
    }
    Ok(())
}

fn parse_iinf(
    payload: &[u8],
    items: &mut ItemIndexMap<u32, ItemInfoEntry>,
    guard: &mut ButceTutucu,
) -> Result<()> {
    let (ver, _flags, body) = read_full_box(payload)?;
    let (entry_count, mut offset) = match ver {
        0 => (
            u32::from(
                read_u16_be(body, 0).ok_or(Error::InvalidData("kesik iinf v0 giriş sayısı"))?,
            ),
            2usize,
        ),
        1 => (
            read_u32_be(body, 0).ok_or(Error::InvalidData("kesik iinf v1 giriş sayısı"))?,
            4usize,
        ),
        _ => return Err(Error::Unsupported("desteklenmeyen iinf sürümü")),
    };

    // Her `infe` (v2/v3) kutusu en az 8 (box) + 4 (fullbox) + 2 (id) + 2 (prot) + 4 (type) = 20 bayttır.
    let max_possible = body.len().saturating_sub(offset) / 20;
    if (entry_count as usize) > max_possible {
        return Err(Error::InvalidData(
            "iinf içindeki infe sayısı kutu boyutunu aşıyor",
        ));
    }
    reserve_indexmap_exact(items, entry_count as usize, guard)?;
    let mut parsed = 0u32;
    while let Some(child) = read_box_header(body, offset)? {
        offset = child.next_offset;
        if &child.box_type != b"infe" {
            return Err(Error::InvalidData(
                "iinf yalnızca infe alt kutuları içerebilir",
            ));
        }
        if parsed >= entry_count {
            return Err(Error::InvalidData(
                "iinf bildirilen entry_count değerinden fazla infe içeriyor",
            ));
        }
        let entry = parse_infe(child.payload, guard)?;
        if items.contains_key(&entry.item_id) {
            return Err(Error::InvalidData("iinf içinde yinelenen item_id"));
        }
        items.insert(entry.item_id, entry);
        parsed += 1;
    }
    if parsed != entry_count {
        return Err(Error::InvalidData(
            "iinf içindeki infe sayısı bildirilen değerden az",
        ));
    }
    Ok(())
}

fn parse_infe(payload: &[u8], guard: &mut ButceTutucu) -> Result<ItemInfoEntry> {
    let (ver, flags, body) = read_full_box(payload)?;
    if !(2..=3).contains(&ver) {
        return Err(Error::Unsupported("yalnızca infe v2 ve v3 desteklenir"));
    }
    let hidden = (flags & 1) != 0;
    let (item_id, mut pos) = if ver == 2 {
        (
            u32::from(read_u16_be(body, 0).ok_or(Error::InvalidData("kesik infe v2 item_id"))?),
            2usize,
        )
    } else {
        (
            read_u32_be(body, 0).ok_or(Error::InvalidData("kesik infe v3 item_id"))?,
            4usize,
        )
    };
    if item_id == 0 {
        return Err(Error::InvalidData("infe item_id 0 olamaz"));
    }
    // item_protection_index (u16) + item_type ([u8; 4])
    if body.len().saturating_sub(pos) < 6 {
        return Err(Error::InvalidData("kesik infe başlığı"));
    }
    pos += 2;
    let item_type = [body[pos], body[pos + 1], body[pos + 2], body[pos + 3]];
    pos += 4;

    let (item_name_s, next_pos) = if pos < body.len() {
        read_cstr_slice(body, pos)?
    } else {
        ("", pos)
    };
    pos = next_pos;

    let (content_type_s, content_encoding_s) = if item_type == *b"mime" && pos < body.len() {
        let (ct, next_pos) = read_cstr_slice(body, pos)?;
        let ce = if next_pos < body.len() {
            let (enc, _) = read_cstr_slice(body, next_pos)?;
            enc
        } else {
            ""
        };
        (ct, ce)
    } else {
        ("", "")
    };

    // Tüm dize baytları yığın tahsisinden ÖNCE bütçe defterinden geçirilir.
    let item_name = alloc_string_budgeted(item_name_s, guard)?;
    let content_type = alloc_string_budgeted(content_type_s, guard)?;
    let content_encoding = alloc_string_budgeted(content_encoding_s, guard)?;

    Ok(ItemInfoEntry {
        item_id,
        item_type,
        item_name,
        content_type,
        content_encoding,
        hidden,
    })
}

fn parse_iprp(
    payload: &[u8],
    properties: &mut Vec<ItemProperty>,
    associations: &mut ItemIndexMap<u32, Vec<PropertyAssoc>>,
    guard: &mut ButceTutucu,
) -> Result<()> {
    let mut offset = 0usize;
    let mut seen_ipco = false;
    let mut seen_ipma_mask = 0u8;
    while let Some(child) = read_box_header(payload, offset)? {
        offset = child.next_offset;
        match &child.box_type {
            b"ipco" => {
                if seen_ipco {
                    return Err(Error::InvalidData("iprp içinde birden fazla ipco kutusu"));
                }
                seen_ipco = true;
                parse_ipco(child.payload, properties, guard)?;
            }
            b"ipma" => {
                if !seen_ipco {
                    return Err(Error::InvalidData(
                        "iprp içinde ipma kutusu ipco kutusundan önce gelemez",
                    ));
                }
                parse_ipma(
                    child.payload,
                    properties,
                    associations,
                    &mut seen_ipma_mask,
                    guard,
                )?;
            }
            _ => {
                return Err(Error::InvalidData(
                    "iprp içinde yalnızca tek bir ipco ve ardından ipma kutuları bulunabilir",
                ));
            }
        }
    }
    if !seen_ipco {
        return Err(Error::InvalidData("iprp kutusu ipco alt kutusu içermiyor"));
    }
    Ok(())
}

fn parse_ipco(
    payload: &[u8],
    properties: &mut Vec<ItemProperty>,
    guard: &mut ButceTutucu,
) -> Result<()> {
    parse_property_boxes(payload, properties, false, guard)
}

/// `ipco` veya `stsd` `av01` örnek girişi içindeki alt özellik kutularını ayrıştırır.
pub(crate) fn parse_property_boxes(
    payload: &[u8],
    properties: &mut Vec<ItemProperty>,
    is_track: bool,
    guard: &mut ButceTutucu,
) -> Result<()> {
    // Önce tahsissiz geçişle alt kutu sayısını belirle ve `properties` vektörünü tam kapasiteyle
    // bütçe denetimi altında ayır (ikili büyüme kapasite aşımını önler).
    let mut box_count = 0usize;
    let mut scan_off = 0usize;
    while let Some(prop_box) = read_box_header(payload, scan_off)? {
        scan_off = prop_box.next_offset;
        box_count += 1;
    }
    if box_count > 0 {
        let props_bytes = box_count.saturating_mul(core::mem::size_of::<ItemProperty>());
        guard.ekle(props_bytes)?;
        properties.try_reserve_exact(box_count).map_err(|_| {
            guard.dusur(props_bytes);
            Error::AllocationFailed {
                requested: props_bytes,
            }
        })?;
    }
    let mut offset = 0usize;
    while let Some(prop_box) = read_box_header(payload, offset)? {
        offset = prop_box.next_offset;
        let p = match &prop_box.box_type {
            b"ispe" => {
                let (ver, _flags, body) = read_full_box(prop_box.payload)?;
                if ver != 0 || body.len() < 8 {
                    return Err(Error::InvalidData("geçersiz ispe kutusu"));
                }
                let width = read_u32_be(body, 0).unwrap_or(0);
                let height = read_u32_be(body, 4).unwrap_or(0);
                ItemProperty::Ispe { width, height }
            }
            b"pixi" => {
                let (ver, _flags, body) = read_full_box(prop_box.payload)?;
                if ver != 0 || body.is_empty() {
                    return Err(Error::InvalidData("geçersiz pixi kutusu"));
                }
                let num_channels = body[0] as usize;
                if num_channels == 0 {
                    return Err(Error::InvalidData("pixi kutusunda kanal sayısı 0 olamaz"));
                }
                if body.len() < 1 + num_channels {
                    return Err(Error::InvalidData("kesik pixi kanal listesi"));
                }
                let ch_slice = &body[1..1 + num_channels];
                let first_bits = ch_slice[0];
                if first_bits == 0 || first_bits > 16 {
                    return Err(Error::InvalidData(
                        "pixi bit derinliği 1..=16 aralığında olmalıdır",
                    ));
                }
                if ch_slice.iter().any(|&b| b != first_bits) {
                    return Err(Error::InvalidData(
                        "pixi kanalları farklı bit derinlikleri taşıyamaz",
                    ));
                }
                let bits_per_channel = copy_slice_budgeted(ch_slice, guard)?;
                ItemProperty::Pixi { bits_per_channel }
            }
            b"av1C" => {
                if prop_box.payload.len() < 4 {
                    return Err(Error::InvalidData("kesik av1C kutusu (< 4 bayt)"));
                }
                let b0 = prop_box.payload[0];
                if (b0 & 0x80) == 0 || (b0 & 0x7F) != 1 {
                    return Err(Error::InvalidData("geçersiz av1C marker veya sürüm"));
                }
                let b1 = prop_box.payload[1];
                let b2 = prop_box.payload[2];
                let seq_profile = (b1 >> 5) & 0x07;
                let seq_level_idx_0 = b1 & 0x1F;
                let seq_tier_0 = (b2 >> 7) & 0x01;
                let high_bitdepth = ((b2 >> 6) & 0x01) != 0;
                let twelve_bit = ((b2 >> 5) & 0x01) != 0;
                let monochrome = ((b2 >> 4) & 0x01) != 0;
                let chroma_subsampling_x = (b2 >> 3) & 0x01;
                let chroma_subsampling_y = (b2 >> 2) & 0x01;
                let chroma_sample_position = b2 & 0x03;
                let config_slice = &prop_box.payload[4..];
                let config_len = config_slice.len();
                guard.ekle(config_len)?;
                let config_obus = kopya_vec(config_slice).inspect_err(|_| {
                    guard.dusur(config_len);
                })?;
                ItemProperty::Av1C(Av1CProperty {
                    seq_profile,
                    seq_level_idx_0,
                    seq_tier_0,
                    high_bitdepth,
                    twelve_bit,
                    monochrome,
                    chroma_subsampling_x,
                    chroma_subsampling_y,
                    chroma_sample_position,
                    config_obus,
                })
            }
            b"colr" => {
                if prop_box.payload.len() < 4 {
                    return Err(Error::InvalidData("kesik colr kutusu"));
                }
                let colour_type = &prop_box.payload[0..4];
                if colour_type == b"nclx" {
                    if prop_box.payload.len() < 11 {
                        return Err(Error::InvalidData("kesik colr nclx kutusu (< 11 bayt)"));
                    }
                    if (prop_box.payload[10] & 0x7F) != 0 {
                        return Err(Error::InvalidData(
                            "colr nclx ayrılmış bitleri sıfır olmalıdır",
                        ));
                    }
                    let color_primaries = read_u16_be(prop_box.payload, 4).unwrap_or(2);
                    let transfer_characteristics = read_u16_be(prop_box.payload, 6).unwrap_or(2);
                    let matrix_coefficients = read_u16_be(prop_box.payload, 8).unwrap_or(2);
                    let full_range = (prop_box.payload[10] & 0x80) != 0;
                    ItemProperty::ColrNclx(ColorInfo {
                        color_primaries,
                        transfer_characteristics,
                        matrix_coefficients,
                        full_range,
                    })
                } else if colour_type == b"rICC" || colour_type == b"prof" {
                    let icc_slice = &prop_box.payload[4..];
                    if icc_slice.is_empty() {
                        return Err(Error::InvalidData("colr ICC profili boş olamaz"));
                    }
                    let icc_len = icc_slice.len();
                    guard.ekle(icc_len)?;
                    let icc_vec = kopya_vec(icc_slice).inspect_err(|_| {
                        guard.dusur(icc_len);
                    })?;
                    ItemProperty::ColrIcc(icc_vec)
                } else {
                    ItemProperty::Unknown(*b"colr")
                }
            }
            b"clap" => {
                if prop_box.payload.len() < 32 {
                    return Err(Error::InvalidData("kesik clap kutusu (< 32 bayt)"));
                }
                let width_n = read_u32_be(prop_box.payload, 0).unwrap_or(0);
                let width_d = read_u32_be(prop_box.payload, 4).unwrap_or(0);
                let height_n = read_u32_be(prop_box.payload, 8).unwrap_or(0);
                let height_d = read_u32_be(prop_box.payload, 12).unwrap_or(0);
                let horiz_off_n = read_i32_be(prop_box.payload, 16).unwrap_or(0);
                let horiz_off_d = read_u32_be(prop_box.payload, 20).unwrap_or(0);
                let vert_off_n = read_i32_be(prop_box.payload, 24).unwrap_or(0);
                let vert_off_d = read_u32_be(prop_box.payload, 28).unwrap_or(0);
                if width_d == 0 || height_d == 0 || horiz_off_d == 0 || vert_off_d == 0 {
                    return Err(Error::InvalidData("clap kutusunda sıfır payda"));
                }
                ItemProperty::Clap(CleanAperture {
                    width_n,
                    width_d,
                    height_n,
                    height_d,
                    horiz_off_n,
                    horiz_off_d,
                    vert_off_n,
                    vert_off_d,
                })
            }
            b"irot" => {
                if prop_box.payload.len() != 1 || (prop_box.payload[0] & 0xFC) != 0 {
                    return Err(Error::InvalidData("geçersiz irot kutusu"));
                }
                ItemProperty::Irot(prop_box.payload[0] & 0x03)
            }
            b"imir" => {
                if prop_box.payload.len() != 1 || (prop_box.payload[0] & 0xFE) != 0 {
                    return Err(Error::InvalidData("geçersiz imir kutusu"));
                }
                ItemProperty::Imir(prop_box.payload[0] & 0x01)
            }
            b"pasp" => {
                if prop_box.payload.len() < 8 {
                    return Err(Error::InvalidData("kesik pasp kutusu"));
                }
                let h_spacing = read_u32_be(prop_box.payload, 0).unwrap_or(1);
                let v_spacing = read_u32_be(prop_box.payload, 4).unwrap_or(1);
                if h_spacing == 0 || v_spacing == 0 {
                    return Err(Error::InvalidData("pasp kutusunda sıfır aralık değeri"));
                }
                ItemProperty::Pasp(PixelAspectRatio {
                    h_spacing,
                    v_spacing,
                })
            }
            b"clli" => {
                if prop_box.payload.len() < 4 {
                    return Err(Error::InvalidData("kesik clli kutusu"));
                }
                let max_content_light_level = read_u16_be(prop_box.payload, 0).unwrap_or(0);
                let max_pic_average_light_level = read_u16_be(prop_box.payload, 2).unwrap_or(0);
                ItemProperty::Clli(ContentLightLevel {
                    max_content_light_level,
                    max_pic_average_light_level,
                })
            }
            b"mdcv" => {
                if prop_box.payload.len() < 24 {
                    return Err(Error::InvalidData("kesik mdcv kutusu (< 24 bayt)"));
                }
                let primaries = [
                    [
                        read_u16_be(prop_box.payload, 0).unwrap_or(0),
                        read_u16_be(prop_box.payload, 2).unwrap_or(0),
                    ],
                    [
                        read_u16_be(prop_box.payload, 4).unwrap_or(0),
                        read_u16_be(prop_box.payload, 6).unwrap_or(0),
                    ],
                    [
                        read_u16_be(prop_box.payload, 8).unwrap_or(0),
                        read_u16_be(prop_box.payload, 10).unwrap_or(0),
                    ],
                ];
                let white_point = [
                    read_u16_be(prop_box.payload, 12).unwrap_or(0),
                    read_u16_be(prop_box.payload, 14).unwrap_or(0),
                ];
                let max_luminance = read_u32_be(prop_box.payload, 16).unwrap_or(0);
                let min_luminance = read_u32_be(prop_box.payload, 20).unwrap_or(0);
                ItemProperty::Mdcv(MasteringDisplay {
                    primaries,
                    white_point,
                    max_luminance,
                    min_luminance,
                })
            }
            b"a1op" => {
                if prop_box.payload.is_empty() {
                    return Err(Error::InvalidData("kesik a1op kutusu"));
                }
                let op_index = prop_box.payload[0];
                if op_index > 31 {
                    return Err(Error::InvalidData("a1op operating_point_index > 31"));
                }
                ItemProperty::A1op(op_index)
            }
            b"a1lx" => {
                if prop_box.payload.is_empty() || (prop_box.payload[0] & 0xFE) != 0 {
                    return Err(Error::InvalidData("geçersiz a1lx kutusu"));
                }
                let large_size = (prop_box.payload[0] & 1) != 0;
                let layer_sizes = if large_size {
                    if prop_box.payload.len() != 13 {
                        return Err(Error::InvalidData(
                            "32-bit a1lx kutusu tam 13 bayt olmalıdır",
                        ));
                    }
                    [
                        read_u32_be(prop_box.payload, 1).unwrap_or(0) as usize,
                        read_u32_be(prop_box.payload, 5).unwrap_or(0) as usize,
                        read_u32_be(prop_box.payload, 9).unwrap_or(0) as usize,
                    ]
                } else {
                    if prop_box.payload.len() != 7 {
                        return Err(Error::InvalidData(
                            "16-bit a1lx kutusu tam 7 bayt olmalıdır",
                        ));
                    }
                    [
                        usize::from(read_u16_be(prop_box.payload, 1).unwrap_or(0)),
                        usize::from(read_u16_be(prop_box.payload, 3).unwrap_or(0)),
                        usize::from(read_u16_be(prop_box.payload, 5).unwrap_or(0)),
                    ]
                };
                ItemProperty::A1lx(layer_sizes)
            }
            b"lsel" => {
                if prop_box.payload.len() < 2 {
                    return Err(Error::InvalidData("kesik lsel kutusu"));
                }
                let layer_id = read_u16_be(prop_box.payload, 0).unwrap_or(0);
                if layer_id != 0xFFFF && layer_id >= 4 {
                    return Err(Error::InvalidData(
                        "lsel layer_id geçersiz (0..=3 veya 0xFFFF olmalı)",
                    ));
                }
                ItemProperty::Lsel(layer_id)
            }
            b"auxC" if !is_track => {
                let (ver, _flags, body) = read_full_box(prop_box.payload)?;
                if ver != 0 {
                    return Err(Error::Unsupported("auxC sürümü 0 dışında desteklenmiyor"));
                }
                let (aux_type_s, next_pos) = read_cstr_slice(body, 0)?;
                let aux_type = alloc_string_budgeted(aux_type_s, guard)?;
                let subtype = copy_slice_budgeted(body.get(next_pos..).unwrap_or(&[]), guard)?;
                ItemProperty::AuxC { aux_type, subtype }
            }
            b"auxi" if is_track => {
                let (ver, _flags, body) = read_full_box(prop_box.payload)?;
                if ver != 0 {
                    return Err(Error::Unsupported("auxi sürümü 0 dışında desteklenmiyor"));
                }
                let (aux_type_s, next_pos) = read_cstr_slice(body, 0)?;
                let aux_type = alloc_string_budgeted(aux_type_s, guard)?;
                let subtype = copy_slice_budgeted(body.get(next_pos..).unwrap_or(&[]), guard)?;
                ItemProperty::AuxC { aux_type, subtype }
            }
            b"cmpC" => {
                let (ver, _flags, body) = read_full_box(prop_box.payload)?;
                if ver != 0 || body.len() < 4 {
                    return Err(Error::InvalidData("geçersiz cmpC kutusu"));
                }
                let compression_type = [body[0], body[1], body[2], body[3]];
                ItemProperty::CmpC { compression_type }
            }
            other => ItemProperty::Unknown(*other),
        };
        properties.push(p);
    }
    Ok(())
}

fn parse_ipma(
    payload: &[u8],
    properties: &[ItemProperty],
    associations: &mut ItemIndexMap<u32, Vec<PropertyAssoc>>,
    seen_ipma_mask: &mut u8,
    guard: &mut ButceTutucu,
) -> Result<()> {
    let (ver, flags, body) = read_full_box(payload)?;
    if ver > 1 {
        return Err(Error::Unsupported("ipma sürümü > 1 desteklenmiyor"));
    }
    if (flags & !1) != 0 {
        return Err(Error::InvalidData("ipma içinde tanımsız flags bitleri"));
    }
    let ipma_key_bit = 1u8 << ((ver << 1) | ((flags as u8) & 1));
    if (*seen_ipma_mask & ipma_key_bit) != 0 {
        return Err(Error::InvalidData(
            "iprp içinde aynı (version, flags) kombinasyonuna sahip birden fazla ipma kutusu",
        ));
    }
    *seen_ipma_mask |= ipma_key_bit;

    let entry_count = read_u32_be(body, 0).ok_or(Error::InvalidData("kesik ipma entry_count"))?;
    let mut pos = 4usize;
    let min_entry_bytes = if ver == 0 { 3usize } else { 5usize };
    let max_entries = body.len().saturating_sub(pos) / min_entry_bytes;
    if (entry_count as usize) > max_entries {
        return Err(Error::InvalidData("ipma entry_count kutu boyutunu aşıyor"));
    }
    reserve_indexmap_exact(associations, entry_count as usize, guard)?;
    let large_index = (flags & 1) != 0;
    let assoc_stride = if large_index { 2usize } else { 1usize };

    for _ in 0..entry_count {
        let item_id = if ver == 0 {
            let id = read_u16_be(body, pos).ok_or(Error::InvalidData("kesik ipma v0 item_id"))?;
            pos += 2;
            u32::from(id)
        } else {
            let id = read_u32_be(body, pos).ok_or(Error::InvalidData("kesik ipma v1 item_id"))?;
            pos += 4;
            id
        };
        if item_id == 0 {
            return Err(Error::InvalidData("ipma item_id 0 olamaz"));
        }
        let assoc_count = *body
            .get(pos)
            .ok_or(Error::InvalidData("kesik ipma association_count"))?
            as usize;
        pos += 1;

        let needed = assoc_count
            .checked_mul(assoc_stride)
            .ok_or(Error::InvalidData("ipma özellik sayısı taşması"))?;
        if needed > body.len().saturating_sub(pos) {
            return Err(Error::InvalidData("kesik ipma özellik listesi"));
        }
        let assoc_bytes = assoc_count.saturating_mul(core::mem::size_of::<PropertyAssoc>());

        let target_list: &mut Vec<PropertyAssoc> = match associations.entry(item_id) {
            indexmap::map::Entry::Occupied(_) => {
                return Err(Error::InvalidData("ipma içinde yinelenen item_id"));
            }
            indexmap::map::Entry::Vacant(e) => {
                guard.ekle(assoc_bytes)?;
                let mut list: Vec<PropertyAssoc> = Vec::new();
                list.try_reserve_exact(assoc_count).map_err(|_| {
                    guard.dusur(assoc_bytes);
                    Error::AllocationFailed {
                        requested: assoc_bytes,
                    }
                })?;
                e.insert(list)
            }
        };

        let mut seen_singletons = 0u8;
        for _ in 0..assoc_count {
            let (property_index, essential) = if large_index {
                let raw =
                    read_u16_be(body, pos).ok_or(Error::InvalidData("kesik ipma 16-bit indeks"))?;
                pos += 2;
                (raw & 0x7FFF, (raw & 0x8000) != 0)
            } else {
                let raw = *body
                    .get(pos)
                    .ok_or(Error::InvalidData("kesik ipma 8-bit indeks"))?;
                pos += 1;
                (u16::from(raw & 0x7F), (raw & 0x80) != 0)
            };
            if property_index == 0 {
                if essential {
                    return Err(Error::InvalidData(
                        "ipma içinde property_index=0 olan kayıt essential olarak işaretlenemez",
                    ));
                }
            } else {
                let idx = (property_index as usize) - 1;
                let prop = properties.get(idx).ok_or(Error::InvalidData(
                    "ipma özellik indeksi ipco sınırları dışında",
                ))?;
                let singleton_bit = match prop {
                    ItemProperty::Ispe { .. } => 1u8 << 0,
                    ItemProperty::Av1C(_) => 1u8 << 1,
                    ItemProperty::Clap(_) => 1u8 << 2,
                    ItemProperty::Irot(_) => 1u8 << 3,
                    ItemProperty::Imir(_) => 1u8 << 4,
                    ItemProperty::A1op(_) => 1u8 << 5,
                    ItemProperty::Lsel(_) => 1u8 << 6,
                    ItemProperty::A1lx(_) => 1u8 << 7,
                    _ => 0,
                };
                if singleton_bit != 0 {
                    if (seen_singletons & singleton_bit) != 0 {
                        return Err(Error::InvalidData(
                            "ipma içinde aynı öğeye aynı tekil özellikten birden fazla bağlanamaz",
                        ));
                    }
                    seen_singletons |= singleton_bit;
                }
                if essential && matches!(prop, ItemProperty::A1lx(_)) {
                    return Err(Error::InvalidData(
                        "a1lx özelliği ipma içinde zorunlu (essential) olarak işaretlenemez",
                    ));
                }
                if !essential
                    && matches!(
                        prop,
                        ItemProperty::Clap(_)
                            | ItemProperty::Irot(_)
                            | ItemProperty::Imir(_)
                            | ItemProperty::A1op(_)
                            | ItemProperty::Lsel(_)
                    )
                {
                    return Err(Error::InvalidData(
                        "clap, irot, imir, a1op ve lsel özellikleri ipma içinde zorunlu (essential) olmalıdır",
                    ));
                }
            }
            target_list.push(PropertyAssoc {
                property_index,
                essential,
            });
        }
    }
    Ok(())
}

fn parse_iloc(
    payload: &[u8],
    locations: &mut ItemIndexMap<u32, IlocItem>,
    guard: &mut ButceTutucu,
) -> Result<()> {
    let (ver, _flags, body) = read_full_box(payload)?;
    if ver > 2 || body.len() < 2 {
        return Err(Error::Unsupported(
            "geçersiz veya desteklenmeyen iloc sürümü",
        ));
    }
    let offset_size = ((body[0] >> 4) & 0x0F) as usize;
    let length_size = (body[0] & 0x0F) as usize;
    let base_offset_size = ((body[1] >> 4) & 0x0F) as usize;
    let index_size = if ver == 1 || ver == 2 {
        (body[1] & 0x0F) as usize
    } else {
        0
    };
    for &sz in &[offset_size, length_size, base_offset_size, index_size] {
        if sz != 0 && sz != 4 && sz != 8 {
            return Err(Error::InvalidData("iloc alan boyutu 0, 4 veya 8 değil"));
        }
    }

    let (item_count, mut pos) = if ver < 2 {
        (
            u32::from(
                read_u16_be(body, 2).ok_or(Error::InvalidData("kesik iloc v0/v1 item_count"))?,
            ),
            4usize,
        )
    } else {
        (
            read_u32_be(body, 2).ok_or(Error::InvalidData("kesik iloc v2 item_count"))?,
            6usize,
        )
    };

    let min_item_bytes = (if ver < 2 { 2usize } else { 4usize })
        + (if ver == 1 || ver == 2 { 2usize } else { 0usize })
        + 2
        + base_offset_size
        + 2;
    let max_items = body.len().saturating_sub(pos) / min_item_bytes;
    if (item_count as usize) > max_items {
        return Err(Error::InvalidData("iloc item_count kutu boyutunu aşıyor"));
    }
    reserve_indexmap_exact(locations, item_count as usize, guard)?;
    let ext_stride = (if ver == 1 || ver == 2 { index_size } else { 0 })
        .saturating_add(offset_size)
        .saturating_add(length_size);

    for _ in 0..item_count {
        let item_id = if ver < 2 {
            let id = read_u16_be(body, pos).ok_or(Error::InvalidData("kesik iloc item_id"))?;
            pos += 2;
            u32::from(id)
        } else {
            let id = read_u32_be(body, pos).ok_or(Error::InvalidData("kesik iloc v2 item_id"))?;
            pos += 4;
            id
        };
        if item_id == 0 {
            return Err(Error::InvalidData("iloc item_id 0 olamaz"));
        }
        if locations.contains_key(&item_id) {
            return Err(Error::InvalidData("iloc içinde yinelenen item_id"));
        }

        let construction_method = if ver == 1 || ver == 2 {
            let tmp = read_u16_be(body, pos)
                .ok_or(Error::InvalidData("kesik iloc construction_method"))?;
            if (tmp & 0xFFF0) != 0 {
                return Err(Error::InvalidData(
                    "iloc construction_method ayrılmış bitleri sıfır değil",
                ));
            }
            pos += 2;
            (tmp & 0x0F) as u8
        } else {
            0
        };
        let data_reference_index =
            read_u16_be(body, pos).ok_or(Error::InvalidData("kesik iloc data_reference_index"))?;
        pos += 2;

        let base_offset = read_uint_n(body, pos, base_offset_size)
            .ok_or(Error::InvalidData("kesik iloc base_offset"))?;
        pos += base_offset_size;

        let extent_count =
            read_u16_be(body, pos).ok_or(Error::InvalidData("kesik iloc extent_count"))? as usize;
        pos += 2;

        if (ext_stride == 0 || length_size == 0) && extent_count > 1 {
            return Err(Error::InvalidData(
                "iloc length_size=0 veya sıfır adımlı extent için extent_count > 1 geçersiz",
            ));
        }
        if ext_stride > 0 {
            let needed = extent_count
                .checked_mul(ext_stride)
                .ok_or(Error::InvalidData("iloc extent boyutu taşması"))?;
            if needed > body.len().saturating_sub(pos) {
                return Err(Error::InvalidData("kesik iloc extent dizisi"));
            }
        }
        let item_bytes = extent_count.saturating_mul(core::mem::size_of::<IlocExtent>());
        guard.ekle(item_bytes)?;

        let mut extents: Vec<IlocExtent> = Vec::new();
        extents.try_reserve_exact(extent_count).map_err(|_| {
            guard.dusur(item_bytes);
            Error::AllocationFailed {
                requested: item_bytes,
            }
        })?;
        for _ in 0..extent_count {
            let extent_index = if (ver == 1 || ver == 2) && index_size > 0 {
                let idx = read_uint_n(body, pos, index_size)
                    .ok_or(Error::InvalidData("kesik iloc extent_index"))?;
                pos += index_size;
                if construction_method == 2 && idx == 0 {
                    return Err(Error::InvalidData(
                        "iloc construction_method=2 için extent_index 0 olamaz",
                    ));
                }
                idx
            } else {
                0
            };
            let extent_offset = read_uint_n(body, pos, offset_size)
                .ok_or(Error::InvalidData("kesik iloc extent_offset"))?;
            pos += offset_size;
            let extent_length = read_uint_n(body, pos, length_size)
                .ok_or(Error::InvalidData("kesik iloc extent_length"))?;
            pos += length_size;
            extents.push(IlocExtent {
                extent_index,
                extent_offset,
                extent_length,
            });
        }

        locations.insert(
            item_id,
            IlocItem {
                item_id,
                construction_method,
                data_reference_index,
                base_offset,
                extents,
            },
        );
    }
    Ok(())
}

fn parse_iref(
    payload: &[u8],
    references: &mut Vec<ItemReference>,
    guard: &mut ButceTutucu,
    butce: &Arc<Butce>,
) -> Result<()> {
    let (ver, _flags, body) = read_full_box(payload)?;
    if ver > 1 {
        return Err(Error::Unsupported("iref sürümü > 1 desteklenmiyor"));
    }
    let mut box_count = 0usize;
    let mut dimg_box_count = 0usize;
    let mut scan_off = 0usize;
    while let Some(ref_box) = read_box_header(body, scan_off)? {
        scan_off = ref_box.next_offset;
        box_count += 1;
        if &ref_box.box_type == b"dimg" {
            dimg_box_count += 1;
        }
    }
    if box_count > 0 {
        let vec_bytes = box_count.saturating_mul(core::mem::size_of::<ItemReference>());
        guard.ekle(vec_bytes)?;
        references.try_reserve_exact(box_count).map_err(|_| {
            guard.dusur(vec_bytes);
            Error::AllocationFailed {
                requested: vec_bytes,
            }
        })?;
    }

    let mut seen_dimg_from_stack = [0u32; 64];
    let mut seen_dimg_from_len = 0usize;
    let mut _seen_dimg_from_guard = ButceTutucu::bos(butce);
    let mut seen_dimg_from_set = if dimg_box_count > 64 {
        let mut set = ItemIndexSet::default();
        reserve_indexset_exact(&mut set, dimg_box_count, &mut _seen_dimg_from_guard)?;
        Some(set)
    } else {
        None
    };

    let id_size = if ver == 0 { 2usize } else { 4usize };
    let mut offset = 0usize;
    while let Some(ref_box) = read_box_header(body, offset)? {
        offset = ref_box.next_offset;
        let rbody = ref_box.payload;
        let mut pos = 0usize;
        let from_item_id = if ver == 0 {
            let id =
                read_u16_be(rbody, pos).ok_or(Error::InvalidData("kesik iref v0 from_item_id"))?;
            pos += 2;
            u32::from(id)
        } else {
            let id =
                read_u32_be(rbody, pos).ok_or(Error::InvalidData("kesik iref v1 from_item_id"))?;
            pos += 4;
            id
        };
        if from_item_id == 0 {
            return Err(Error::InvalidData("iref from_item_id 0 olamaz"));
        }
        let ref_count = read_u16_be(rbody, pos)
            .ok_or(Error::InvalidData("kesik iref reference_count"))?
            as usize;
        pos += 2;

        let needed = ref_count
            .checked_mul(id_size)
            .ok_or(Error::InvalidData("iref referans boyutu taşması"))?;
        if needed > rbody.len().saturating_sub(pos) {
            return Err(Error::InvalidData("kesik iref referans listesi"));
        }

        let is_dimg = &ref_box.box_type == b"dimg";
        if is_dimg {
            let dup_from = if let Some(ref mut from_set) = seen_dimg_from_set {
                !from_set.insert(from_item_id)
            } else if seen_dimg_from_stack[..seen_dimg_from_len].contains(&from_item_id) {
                true
            } else {
                seen_dimg_from_stack[seen_dimg_from_len] = from_item_id;
                seen_dimg_from_len += 1;
                false
            };
            if dup_from {
                return Err(Error::InvalidData(
                    "iref içinde aynı kaynak öğe için birden fazla dimg kutusu bulunamaz",
                ));
            }
        }

        let mut _seen_to_guard = ButceTutucu::bos(butce);
        let mut seen_dimg = if is_dimg && ref_count > 64 {
            let mut set = ItemIndexSet::default();
            reserve_indexset_exact(&mut set, ref_count, &mut _seen_to_guard)?;
            Some(set)
        } else {
            None
        };
        let to_bytes = ref_count.saturating_mul(core::mem::size_of::<u32>());
        guard.ekle(to_bytes)?;
        let mut to_item_ids: Vec<u32> = Vec::new();
        to_item_ids.try_reserve_exact(ref_count).map_err(|_| {
            guard.dusur(to_bytes);
            Error::AllocationFailed {
                requested: to_bytes,
            }
        })?;
        for _ in 0..ref_count {
            let to_id = if ver == 0 {
                let id = read_u16_be(rbody, pos)
                    .ok_or(Error::InvalidData("kesik iref v0 to_item_id"))?;
                pos += 2;
                u32::from(id)
            } else {
                let id = read_u32_be(rbody, pos)
                    .ok_or(Error::InvalidData("kesik iref v1 to_item_id"))?;
                pos += 4;
                id
            };
            if to_id == 0 {
                return Err(Error::InvalidData("iref to_item_id 0 olamaz"));
            }
            if is_dimg {
                let is_dup = if let Some(ref mut set) = seen_dimg {
                    !set.insert(to_id)
                } else {
                    to_item_ids.contains(&to_id)
                };
                if is_dup {
                    return Err(Error::InvalidData(
                        "dimg referans dizisinde yinelenen hedef öğe kimliği",
                    ));
                }
            }
            to_item_ids.push(to_id);
        }
        drop((seen_dimg, _seen_to_guard));
        references.push(ItemReference {
            ref_type: ref_box.box_type,
            from_item_id,
            to_item_ids,
        });
    }
    Ok(())
}

/// Bir öğenin `ipma` özellik ilişkileri üzerinde sıfır-tahsisli yineleyici.
#[derive(Clone)]
pub(crate) struct ItemPropertiesIter<'a> {
    properties: &'a [ItemProperty],
    assocs: core::slice::Iter<'a, PropertyAssoc>,
}

impl<'a> Iterator for ItemPropertiesIter<'a> {
    type Item = (&'a ItemProperty, bool);

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        for assoc in self.assocs.by_ref() {
            if assoc.property_index == 0 {
                continue;
            }
            let idx = (assoc.property_index as usize) - 1;
            if let Some(prop) = self.properties.get(idx) {
                return Some((prop, assoc.essential));
            }
        }
        None
    }
}

/// Belirtilen `from_item_id` ve `ref_type` için hedef öğe kimlikleri üzerinde sıfır-tahsisli yineleyici.
#[derive(Clone)]
pub(crate) struct ReferencesFromIter<'a> {
    refs: core::slice::Iter<'a, ItemReference>,
    current: core::slice::Iter<'a, u32>,
    from_item_id: u32,
    ref_type: [u8; 4],
}

impl Iterator for ReferencesFromIter<'_> {
    type Item = u32;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        loop {
            if let Some(&id) = self.current.next() {
                return Some(id);
            }
            let r = self.refs.next()?;
            if r.from_item_id == self.from_item_id && r.ref_type == self.ref_type {
                self.current = r.to_item_ids.iter();
            }
        }
    }
}

/// Belirtilen `to_item_id` ve `ref_type` için kaynak öğe kimlikleri üzerinde sıfır-tahsisli yineleyici.
#[derive(Clone)]
pub(crate) struct ReferencesToIter<'a> {
    refs: core::slice::Iter<'a, ItemReference>,
    to_item_id: u32,
    ref_type: [u8; 4],
}

impl Iterator for ReferencesToIter<'_> {
    type Item = u32;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        for r in self.refs.by_ref() {
            if r.ref_type == self.ref_type && r.to_item_ids.contains(&self.to_item_id) {
                return Some(r.from_item_id);
            }
        }
        None
    }
}

impl<'a> AvifContainer<'a> {
    /// `ftyp` uyumlu markalar listesinde verilen 4 baytlık markanın bulunup bulunmadığını döndürür.
    pub(crate) fn has_compatible_brand(&self, brand: &[u8; 4]) -> bool {
        self.compatible_brands.contains(brand)
    }

    /// `grpl` / `altr` varlık grubunda `id1`'in `id2`'den önce listelenip listelenmediğini döndürür.
    pub(crate) fn is_preferred_alternative(&self, id1: u32, id2: u32) -> bool {
        for group in &self.entity_groups {
            if &group.grouping_type != b"altr" {
                continue;
            }
            let mut id1_found = false;
            for &eid in &group.entity_ids {
                if eid == id1 {
                    id1_found = true;
                } else if eid == id2 {
                    return id1_found;
                }
            }
        }
        false
    }

    /// Belirtilen `item_id` için `iloc` üzerinde sıfırdan büyük veri boyutu tanımlanıp tanımlanmadığı.
    pub(crate) fn item_has_data(&self, item_id: u32) -> bool {
        self.locations
            .get(&item_id)
            .is_some_and(|loc| loc.extents.iter().any(|e| e.extent_length > 0))
    }

    /// Belirtilen `item_id` üzerinde desteklenmeyen zorunlu (`essential`) bir `ipco` özelliği olup olmadığı.
    pub(crate) fn has_unsupported_essential_property(&self, item_id: u32) -> Result<bool> {
        let Some(assocs) = self.associations.get(&item_id) else {
            return Ok(false);
        };
        for assoc in assocs {
            if assoc.property_index == 0 {
                continue;
            }
            let idx = (assoc.property_index as usize) - 1;
            let prop = self.properties.get(idx).ok_or(Error::InvalidData(
                "ipma özellik indeksi ipco sınırları dışında",
            ))?;
            if assoc.essential && matches!(prop, ItemProperty::Unknown(_)) {
                return Ok(true);
            }
            if let ItemProperty::CmpC { compression_type } = prop
                && !matches!(compression_type, b"defl" | b"zlib" | b"gzip")
                && assoc.essential
            {
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// Belirtilen `item_id` için `infe` kaydını döndürür.
    pub(crate) fn item_info(&self, item_id: u32) -> Option<&ItemInfoEntry> {
        self.items.get(&item_id)
    }

    /// Belirtilen `item_id` ile ilişkilendirilmiş özellikleri (`ipma` sırasıyla) indeks sınırlarını doğrulayarak (ancak `essential` reddi yapmadan) döndürür.
    pub(crate) fn item_properties_unchecked(&self, item_id: u32) -> Result<ItemPropertiesIter<'_>> {
        let Some(assocs) = self.associations.get(&item_id) else {
            return Ok(ItemPropertiesIter {
                properties: &self.properties,
                assocs: [].iter(),
            });
        };
        for assoc in assocs {
            if assoc.property_index == 0 {
                continue;
            }
            let idx = (assoc.property_index as usize) - 1;
            let _ = self.properties.get(idx).ok_or(Error::InvalidData(
                "ipma özellik indeksi ipco sınırları dışında",
            ))?;
        }
        Ok(ItemPropertiesIter {
            properties: &self.properties,
            assocs: assocs.iter(),
        })
    }

    /// Belirtilen `item_id` ile ilişkilendirilmiş özellikleri (`ipma` sırasıyla) doğrular ve sıfır-tahsisli yineleyici döndürür.
    pub(crate) fn item_properties(&self, item_id: u32) -> Result<ItemPropertiesIter<'_>> {
        let Some(assocs) = self.associations.get(&item_id) else {
            return Ok(ItemPropertiesIter {
                properties: &self.properties,
                assocs: [].iter(),
            });
        };
        for assoc in assocs {
            if assoc.property_index == 0 {
                continue;
            }
            let idx = (assoc.property_index as usize) - 1;
            let prop = self.properties.get(idx).ok_or(Error::InvalidData(
                "ipma özellik indeksi ipco sınırları dışında",
            ))?;
            if assoc.essential && matches!(prop, ItemProperty::Unknown(_)) {
                return Err(Error::Unsupported(
                    "öğede desteklenmeyen zorunlu (essential) ipco özelliği bulunuyor",
                ));
            }
            if let ItemProperty::CmpC { compression_type } = prop
                && !matches!(compression_type, b"defl" | b"zlib" | b"gzip")
                && assoc.essential
            {
                return Err(Error::Unsupported(
                    "desteklenmeyen zorunlu (essential) cmpC sıkıştırma algoritması",
                ));
            }
            if assoc.essential && matches!(prop, ItemProperty::A1lx(_)) {
                return Err(Error::InvalidData(
                    "a1lx özelliği ipma içinde zorunlu (essential) olarak işaretlenemez",
                ));
            }
            if !assoc.essential
                && matches!(
                    prop,
                    ItemProperty::Clap(_)
                        | ItemProperty::Irot(_)
                        | ItemProperty::Imir(_)
                        | ItemProperty::A1op(_)
                        | ItemProperty::Lsel(_)
                )
            {
                return Err(Error::InvalidData(
                    "clap, irot, imir, a1op ve lsel özellikleri ipma içinde zorunlu (essential) olmalıdır",
                ));
            }
        }
        Ok(ItemPropertiesIter {
            properties: &self.properties,
            assocs: assocs.iter(),
        })
    }

    /// Belirtilen `from_item_id` ve `ref_type` için hedef öğe kimlikleri üzerinde sıfır-tahsisli yineleyici döndürür.
    #[inline]
    pub(crate) fn references_from(
        &self,
        from_item_id: u32,
        ref_type: &[u8; 4],
    ) -> ReferencesFromIter<'_> {
        ReferencesFromIter {
            refs: self.references.iter(),
            current: [].iter(),
            from_item_id,
            ref_type: *ref_type,
        }
    }

    /// Belirtilen `from_item_id` ve `ref_type` için hedef öğe kimliklerini dilim olarak döndürür;
    /// tek `iref` kaydı varsa sıfır kopyayla ödünç alır, birden fazla kayda bölünmüşse bütçe altında birleştirir.
    pub(crate) fn references_from_slice(
        &self,
        from_item_id: u32,
        ref_type: &[u8; 4],
        butce: &Arc<Butce>,
    ) -> Result<(Cow<'_, [u32]>, ButceTutucu)> {
        let mut single: Option<&[u32]> = None;
        let mut total_len = 0usize;
        let mut match_boxes = 0usize;
        for r in &self.references {
            if r.from_item_id == from_item_id && &r.ref_type == ref_type {
                match_boxes += 1;
                total_len = total_len.saturating_add(r.to_item_ids.len());
                if match_boxes == 1 {
                    single = Some(r.to_item_ids.as_slice());
                }
            }
        }
        if match_boxes == 0 {
            return Ok((Cow::Borrowed(&[]), ButceTutucu::bos(butce)));
        }
        if match_boxes == 1
            && let Some(slice) = single
        {
            return Ok((Cow::Borrowed(slice), ButceTutucu::bos(butce)));
        }
        let bytes = total_len.saturating_mul(core::mem::size_of::<u32>());
        let guard = Butce::tut(butce, bytes)?;
        let mut targets = Vec::new();
        targets
            .try_reserve_exact(total_len)
            .map_err(|_| Error::AllocationFailed { requested: bytes })?;
        for r in &self.references {
            if r.from_item_id == from_item_id && &r.ref_type == ref_type {
                targets.extend_from_slice(&r.to_item_ids);
            }
        }
        Ok((Cow::Owned(targets), guard))
    }

    /// Belirtilen `to_item_id` ve `ref_type` için kaynak öğe kimlikleri üzerinde sıfır-tahsisli yineleyici döndürür.
    #[inline]
    pub(crate) fn references_to(
        &self,
        to_item_id: u32,
        ref_type: &[u8; 4],
    ) -> ReferencesToIter<'_> {
        ReferencesToIter {
            refs: self.references.iter(),
            to_item_id,
            ref_type: *ref_type,
        }
    }

    /// İçeride tutulan ham dosya bayt diliminin uzunluğu.
    #[inline]
    pub(crate) fn raw_len(&self) -> usize {
        self.file_data.len()
    }

    /// İçeride tutulan ham dosya bayt taşıyıcısının gerçek yığın kapasitesi.
    #[inline]
    pub(crate) fn raw_capacity(&self) -> usize {
        match &self.file_data {
            Cow::Owned(v) => v.capacity(),
            Cow::Borrowed(s) => s.len(),
        }
    }

    /// Kapsayıcı içinde sahipli tutulan (`cmin` `idat`, `ColrIcc`, `Av1C.config_obus`) bayt toplamı.
    #[inline]
    pub(crate) const fn owned_bytes(&self) -> usize {
        self.owned_bytes
    }

    #[inline]
    fn idat_slice(&self) -> &[u8] {
        match &self.idat {
            IdatStorage::Empty => &[],
            IdatStorage::FileRange(r) => &self.file_data[r.clone()],
            IdatStorage::Owned(v) => v.as_slice(),
        }
    }

    /// Belirtilen öğenin bayt yükünü `iloc` üzerinden çözümler.
    pub(crate) fn resolve_item_data<'b>(
        &'b self,
        item_id: u32,
        butce: &Arc<Butce>,
    ) -> Result<(Cow<'b, [u8]>, ButceTutucu)> {
        let mut visited = [0u32; 5];
        self.resolve_item_data_inner(item_id, butce, 0, &mut visited)
    }

    fn resolve_item_data_inner<'b>(
        &'b self,
        item_id: u32,
        butce: &Arc<Butce>,
        depth: usize,
        visited: &mut [u32; 5],
    ) -> Result<(Cow<'b, [u8]>, ButceTutucu)> {
        if depth > 4 {
            return Err(Error::InvalidData(
                "iloc item_offset zinciri derinlik sınırını aştı",
            ));
        }
        if visited[..depth].contains(&item_id) {
            return Err(Error::InvalidData(
                "iloc item_offset zincirinde döngü tespit edildi",
            ));
        }
        visited[depth] = item_id;
        let loc = self
            .locations
            .get(&item_id)
            .ok_or(Error::InvalidData("öğe için iloc konum kaydı bulunamadı"))?;
        if loc.data_reference_index != 0 {
            return Err(Error::Unsupported(
                "harici dosya referanslı (data_reference_index != 0) iloc desteklenmiyor",
            ));
        }
        if loc.extents.is_empty() {
            return Err(Error::InvalidData("iloc kaydında extent bulunmuyor"));
        }

        let (raw, guard) = match loc.construction_method {
            0 | 1 => {
                let source: &'b [u8] = if loc.construction_method == 0 {
                    &self.file_data
                } else {
                    self.idat_slice()
                };
                if loc.extents.len() == 1 {
                    let ext = &loc.extents[0];
                    let start64 = loc
                        .base_offset
                        .checked_add(ext.extent_offset)
                        .ok_or(Error::InvalidData("iloc ofset taşması"))?;
                    let start = usize::try_from(start64)
                        .map_err(|_| Error::InvalidData("iloc ofset usize sınırını aşıyor"))?;
                    let len = usize::try_from(ext.extent_length)
                        .map_err(|_| Error::InvalidData("iloc uzunluk usize sınırını aşıyor"))?;
                    let end = start
                        .checked_add(len)
                        .ok_or(Error::InvalidData("iloc bitiş ofseti taşması"))?;
                    let slice = source.get(start..end).ok_or(Error::InvalidData(
                        "iloc extent dosya/idat sınırları dışında",
                    ))?;
                    (Cow::Borrowed(slice), ButceTutucu::bos(butce))
                } else {
                    let mut total_len = 0usize;
                    for ext in &loc.extents {
                        let start64 = loc
                            .base_offset
                            .checked_add(ext.extent_offset)
                            .ok_or(Error::InvalidData("iloc ofset taşması"))?;
                        let start = usize::try_from(start64)
                            .map_err(|_| Error::InvalidData("iloc ofset usize sınırını aşıyor"))?;
                        let len = usize::try_from(ext.extent_length).map_err(|_| {
                            Error::InvalidData("iloc extent uzunluğu usize sınırını aşıyor")
                        })?;
                        let end = start
                            .checked_add(len)
                            .ok_or(Error::InvalidData("iloc bitiş ofseti taşması"))?;
                        if end > source.len() {
                            return Err(Error::InvalidData(
                                "iloc extent dosya/idat sınırları dışında",
                            ));
                        }
                        total_len = total_len
                            .checked_add(len)
                            .ok_or(Error::InvalidData("iloc toplam extent uzunluğu taşması"))?;
                    }
                    let max_source_bound = source.len();
                    if total_len > max_source_bound {
                        return Err(Error::InvalidData(
                            "iloc toplam extent boyutu kaynak (dosya/idat) boyutunu aşıyor",
                        ));
                    }
                    let g = Butce::tut(butce, total_len)?;
                    let mut buf = Vec::new();
                    buf.try_reserve_exact(total_len)
                        .map_err(|_| Error::AllocationFailed {
                            requested: total_len,
                        })?;
                    for ext in &loc.extents {
                        let start = (loc.base_offset + ext.extent_offset) as usize;
                        let len = ext.extent_length as usize;
                        buf.extend_from_slice(&source[start..start + len]);
                    }
                    (Cow::Owned(buf), g)
                }
            }
            2 => {
                let (dimg_targets, _targets_guard) =
                    self.references_from_slice(item_id, b"iloc", butce)?;
                let mut total_len = 0usize;
                for ext in &loc.extents {
                    let len = usize::try_from(ext.extent_length).map_err(|_| {
                        Error::InvalidData("iloc extent uzunluğu usize sınırını aşıyor")
                    })?;
                    total_len = total_len
                        .checked_add(len)
                        .ok_or(Error::InvalidData("iloc toplam extent uzunluğu taşması"))?;
                }
                let max_method2_bound = self
                    .file_data
                    .len()
                    .saturating_add(self.owned_bytes)
                    .max(64 * 1024 * 1024);
                if total_len > max_method2_bound {
                    return Err(Error::BudgetExceeded {
                        requested: total_len,
                        limit: max_method2_bound,
                    });
                }
                let g = Butce::tut(butce, total_len)?;
                let mut buf = Vec::new();
                buf.try_reserve_exact(total_len)
                    .map_err(|_| Error::AllocationFailed {
                        requested: total_len,
                    })?;
                type ResolvedCacheEntry<'a> = (u32, Cow<'a, [u8]>, ButceTutucu);
                let cache_cap = loc.extents.len().min(dimg_targets.len());
                let cache_vec_bytes =
                    cache_cap.saturating_mul(core::mem::size_of::<ResolvedCacheEntry<'b>>());
                let _cache_guard = Butce::tut(butce, cache_vec_bytes)?;
                let mut resolved_cache: Vec<ResolvedCacheEntry<'b>> = Vec::new();
                resolved_cache.try_reserve_exact(cache_cap).map_err(|_| {
                    Error::AllocationFailed {
                        requested: cache_vec_bytes,
                    }
                })?;
                for ext in &loc.extents {
                    let idx = if ext.extent_index > 0 {
                        usize::try_from(ext.extent_index - 1)
                            .map_err(|_| Error::InvalidData("geçersiz iloc extent_index"))?
                    } else {
                        0
                    };
                    let target_id = *dimg_targets.get(idx).ok_or(Error::InvalidData(
                        "iloc construction_method=2 hedef öğesi yok",
                    ))?;
                    let cache_pos = if let Some(pos) = resolved_cache
                        .iter()
                        .position(|(id, _, _)| *id == target_id)
                    {
                        pos
                    } else {
                        let (td, tg) =
                            self.resolve_item_data_inner(target_id, butce, depth + 1, visited)?;
                        resolved_cache.push((target_id, td, tg));
                        resolved_cache.len() - 1
                    };
                    let target_data = &resolved_cache[cache_pos].1;
                    let start64 = loc
                        .base_offset
                        .checked_add(ext.extent_offset)
                        .ok_or(Error::InvalidData("iloc ofset taşması"))?;
                    let start = usize::try_from(start64)
                        .map_err(|_| Error::InvalidData("iloc ofset usize sınırını aşıyor"))?;
                    let len = usize::try_from(ext.extent_length)
                        .map_err(|_| Error::InvalidData("iloc uzunluk usize sınırını aşıyor"))?;
                    let end = start
                        .checked_add(len)
                        .ok_or(Error::InvalidData("iloc bitiş ofseti taşması"))?;
                    let slice = target_data.get(start..end).ok_or(Error::InvalidData(
                        "iloc item_offset hedef öğe sınırları dışında",
                    ))?;
                    buf.extend_from_slice(slice);
                }
                drop((resolved_cache, _cache_guard, dimg_targets, _targets_guard));
                (Cow::Owned(buf), g)
            }
            _ => {
                return Err(Error::Unsupported(
                    "desteklenmeyen iloc construction_method değeri",
                ));
            }
        };

        self.decompress_item_if_needed(item_id, raw, guard, butce)
    }

    fn decompress_item_if_needed<'b>(
        &self,
        item_id: u32,
        mut data: Cow<'b, [u8]>,
        mut guard: ButceTutucu,
        butce: &Arc<Butce>,
    ) -> Result<(Cow<'b, [u8]>, ButceTutucu)> {
        let orig_compressed_len = data.len();
        let has_content_encoding = self.items.get(&item_id).is_some_and(|info| {
            !info.content_encoding.is_empty() && info.content_encoding != "identity"
        });
        let mut cmpc_type: Option<&[u8; 4]> = None;
        let mut cmpc_count = 0usize;
        if let Some(assocs) = self.associations.get(&item_id) {
            for assoc in assocs {
                if assoc.property_index == 0 {
                    continue;
                }
                let idx = (assoc.property_index as usize) - 1;
                if let Some(ItemProperty::CmpC { compression_type }) = self.properties.get(idx) {
                    cmpc_count += 1;
                    cmpc_type = Some(compression_type);
                }
            }
        }
        if usize::from(has_content_encoding) + cmpc_count > 1 {
            return Err(Error::InvalidData(
                "AVIF öğesinde birden fazla sıkıştırma dönüşümü (content_encoding/cmpC)",
            ));
        }

        if has_content_encoding && let Some(info) = self.items.get(&item_id) {
            let (decoded, new_guard) = match info.content_encoding.as_str() {
                "deflate" | "zlib" => {
                    decompress_by_fourcc(b"zlib", &data, orig_compressed_len, butce)?
                }
                "gzip" | "x-gzip" => {
                    decompress_by_fourcc(b"gzip", &data, orig_compressed_len, butce)?
                }
                _ => {
                    return Err(Error::Unsupported(
                        "desteklenmeyen infe content_encoding algoritması",
                    ));
                }
            };
            data = Cow::Owned(decoded);
            guard = new_guard;
        } else if let Some(compression_type) = cmpc_type {
            let (decoded, new_guard) =
                decompress_by_fourcc(compression_type, &data, orig_compressed_len, butce)?;
            data = Cow::Owned(decoded);
            guard = new_guard;
        }
        Ok((data, guard))
    }
}
