//! CDEF uygulaması (kare üzerine) — S2c.2a / P19.
//!
//! dav1d `src/cdef_apply_tmpl.c` `dav1d_cdef_brow` (97-) C yolunun birebir
//! karşılığı. Çekirdek ([`crate::dsp::scalar::cdef`]) **değiştirilmez**;
//! bu modül yalnız çağrı kurallarını (atlanan 64×64/8×8, güçler, `damping`,
//! `adjust_strength`, 4:2:2 yön tablosu, kenar bayrakları, filtre öncesi
//! komşu pikselleri) uygular.
//!
//! ## dav1d eşlemesi (dav1d @ `99f3354`)
//!
//! | Rust | dav1d |
//! |---|---|
//! | [`CdefState::mark_noskip`] | `decode.c:1952-1961` |
//! | [`CdefState`] `idx64` | `decode.c:948-963` (`lflvl->cdef_idx[4]`) |
//! | [`adjust_strength`] | `cdef_apply_tmpl.c:91-95` |
//! | [`apply`] | `cdef_apply_tmpl.c:97-` (`dav1d_cdef_brow`) |
//! | [`UV_DIRS`] | `cdef_apply_tmpl.c:120-121` |
//! | güçler / `damping` | `cdef_apply_tmpl.c:167-181` |
//! | `dir` + varyans | `cdef_apply_tmpl.c:210-212` |
//!
//! ## Neden kare sonunda?
//!
//! dav1d CDEF'i SB satırı başına uygular; filtre girdileri **deblocking
//! sonrası, CDEF öncesi** piksellerdir. Bu port deblocking'i kare sonunda
//! bir kez uyguladığı için CDEF de kare sonunda **8 satırlık bantlar**
//! hâlinde raster sırayla uygulanır. Üst iki satır ve sol iki sütun
//! (filtrelenmiş bölge) yedekten, alt iki satır ve sağ iki sütun (henüz
//! filtrelenmemiş bölge) canlı kareden okunur; dav1d'nin `cdef_line` ve
//! `lr_bak` yedekleriyle birebir aynı değerlerdir. Tile sınırı CDEF'i
//! **etkilemez** (`cdef_apply_tmpl.c:97-`).
#![forbid(unsafe_code)]
#![allow(clippy::too_many_arguments, clippy::needless_range_loop)]

use alloc::vec::Vec;

use crate::bitstream::frame_header::FrameHeader;
use crate::decode::intra::{PicBuf, PicWin, ToolCounts};
use crate::dsp::cdef::{
    CdefBitDepth, CdefBlockSize, CdefDsp, CdefEdgeFlags, CdefFilterFn, CdefFilterParams,
    adjust_strength,
};
use crate::frame::{BitDepth, ChromaFormat};

#[cfg(target_arch = "aarch64")]
use crate::dsp::arm::cdef_sb;
/// `uv_dirs[2][8]` (`cdef_apply_tmpl.c:120-121`): satır 1 yalnız 4:2:2.
/// Süper blok döngüsü modülü (`x86_64` AVX512ICL, `aarch64` NEON; aynı sözleşme).
#[cfg(target_arch = "x86_64")]
use crate::dsp::x86::cdef_avx512 as cdef_sb;

const UV_DIRS: [[u8; 8]; 2] = [[0, 1, 2, 3, 4, 5, 6, 7], [7, 0, 2, 4, 5, 6, 6, 6]];

/// CDEF çağrı izi (tanılama; varsayılan kapalı).
///
/// `AV1OXIDE_CDEF_TRACE` varsa `cdef_apply_tmpl.c` çağrıları satır satır
/// yazılır; `AV1OXIDE_CDEF_TRACE_FRAME` kare, `AV1OXIDE_CDEF_TRACE_PLANE`
/// düzlem süzgecidir. Biçim `scripts/oracle/cdef_trace.c` ile **aynıdır**.
#[derive(Clone, Copy)]
struct TraceCfg {
    frame: Option<u32>,
    plane: Option<usize>,
}

#[cfg(all(feature = "std", not(target_arch = "wasm32")))]
/// Süzgeç izi kapalı mı (SB satırı boru hattı yalnız izsiz çalışır).
pub(crate) fn iz_kapali() -> bool {
    trace_cfg().is_none()
}

fn trace_cfg() -> Option<TraceCfg> {
    #[cfg(feature = "std")]
    {
        static CFG: std::sync::OnceLock<Option<TraceCfg>> = std::sync::OnceLock::new();
        *CFG.get_or_init(|| {
            std::env::var_os("AV1OXIDE_CDEF_TRACE")?;
            let frame = std::env::var("AV1OXIDE_CDEF_TRACE_FRAME")
                .ok()
                .and_then(|v| v.parse().ok());
            let plane = std::env::var("AV1OXIDE_CDEF_TRACE_PLANE")
                .ok()
                .and_then(|v| v.parse().ok());
            Some(TraceCfg { frame, plane })
        })
    }
    #[cfg(not(feature = "std"))]
    {
        None
    }
}

impl TraceCfg {
    fn on(&self, frame_no: u32, plane: usize) -> bool {
        self.frame.is_none_or(|f| f == frame_no) && self.plane.is_none_or(|p| p == plane)
    }
}

/// FNV-1a 64 — `cdef_trace.c` ile aynı (filtre sonrası blok özeti).
fn fnv_block(data: &[u8], stride: usize, w: usize, h: usize, bpp: usize) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for y in 0..h {
        let row = &data[y * stride..y * stride + w * bpp];
        for &v in row {
            hash ^= u64::from(v);
            hash = hash.wrapping_mul(0x100_0000_01b3);
        }
    }
    hash
}

/// Blok konumunun `cdef_idx[4]` yuvası (`decode.c:2662-2668`, `948-963`).
///
/// dav1d sb128'de `cur_sb_cdef_idx_ptr`'yi dört kadranlık dizinin başına
/// alır ve okumada `idx = ((bx & 16) >> 4) + ((by & 16) >> 3)` ekler; sb64'te
/// işaretçiyi **doğrudan bu yuvaya** kaydırır ve `ptr[0]` okur
/// (`decode.c:2664-2668`). İki durumda da dizideki **mutlak** yuva aynıdır,
/// bu yüzden sıfırlama (`decode/intra.rs` `reset_cdef`), okuma (`decode_b`) ve
/// kare ızgarasına yazma ([`CdefState::store_sb`]) tek bu formülü kullanır.
#[inline]
pub(crate) const fn cdef_idx_slot(bx: usize, by: usize) -> usize {
    ((bx & 16) >> 4) + ((by & 16) >> 3)
}

/// CDEF'in kare düzeyi girdileri: 8×8 `noskip_mask` ızgarası ve 64×64
/// `cdef_idx` ızgarası.
///
/// dav1d `noskip_mask` bitleri 4×4 sütun çözünürlüğündedir; 8×8 sınaması iki
/// bitin OR'udur (`decode.c:1952-1961`, `cdef_apply_tmpl.c:196-201`). Burada
/// aynı bilgi **8×8 başına tek bayt** olarak tutulur: bloktaki dört 4×4'ten
/// biri bile `!skip` ise bayt 1'dir. `cdef_idx` ise 64×64 başına `i8`'dir
/// (-1 = okunmadı/atlanır).
pub(crate) struct CdefState {
    /// 8×8 başına "bu blokta kodlanmış katsayı var" bayrağı.
    pub(crate) noskip: Vec<u8>,
    /// `noskip` satır adımı (8×8 sütun sayısı).
    pub(crate) noskip_stride: usize,
    /// `noskip` satır sayısı (`noskip.len() / noskip_stride`; blok başına bölme yok).
    pub(crate) noskip_h: usize,
    /// Karo-yerel `noskip` X tabanı (8×8 biriminde; tam karede `0`).
    pub(crate) noskip_x_base: usize,
    /// Karo-yerel `noskip` Y tabanı (8×8 biriminde; tam karede `0`).
    pub(crate) noskip_y_base: usize,
    /// 64×64 başına `cdef_idx` (`-1` = unset).
    pub(crate) idx64: Vec<i32>,
    /// 64×64 sütun sayısı (tam karede veya karo-yerel).
    pub(crate) sb64w: usize,
    /// Karo-yerel `idx64` X tabanı (64×64 biriminde; tam karede `0`).
    pub(crate) sb64_x_base: usize,
    /// Karo-yerel `idx64` Y tabanı (64×64 biriminde; tam karede `0`).
    pub(crate) sb64_y_base: usize,
}

impl CdefState {
    #[cfg(test)]
    pub(crate) fn new(
        bw: usize,
        bh: usize,
        butce: &crate::frame::butce::Butce,
    ) -> crate::error::Result<Self> {
        Self::new_with_reuse(bw, bh, None, butce)
    }

    pub(crate) fn new_with_reuse(
        bw: usize,
        bh: usize,
        old: Option<Self>,
        butce: &crate::frame::butce::Butce,
    ) -> crate::error::Result<Self> {
        use crate::error::{Error, SizeStage};
        let noskip_stride = (bw.checked_add(1).ok_or(Error::SizeOverflow {
            stage: SizeStage::Stride,
            lhs: bw,
            rhs: 1,
        })? >> 1)
            .max(1);
        let noskip_h = (bh.checked_add(1).ok_or(Error::SizeOverflow {
            stage: SizeStage::Stride,
            lhs: bh,
            rhs: 1,
        })? >> 1)
            .max(1);
        let noskip_len = noskip_stride
            .checked_mul(noskip_h)
            .ok_or(Error::SizeOverflow {
                stage: SizeStage::PlaneArea,
                lhs: noskip_stride,
                rhs: noskip_h,
            })?;
        let sb64w = (bw.checked_add(15).ok_or(Error::SizeOverflow {
            stage: SizeStage::Stride,
            lhs: bw,
            rhs: 15,
        })? >> 4)
            .max(1);
        let sb64h = (bh.checked_add(15).ok_or(Error::SizeOverflow {
            stage: SizeStage::Stride,
            lhs: bh,
            rhs: 15,
        })? >> 4)
            .max(1);
        let idx64_len = sb64w.checked_mul(sb64h).ok_or(Error::SizeOverflow {
            stage: SizeStage::PlaneArea,
            lhs: sb64w,
            rhs: sb64h,
        })?;
        let (old_noskip, old_idx64) = match old {
            Some(o) => (o.noskip, o.idx64),
            None => (Vec::new(), Vec::new()),
        };
        Ok(Self {
            noskip: butce.reuse_vec(old_noskip, noskip_len, 0)?,
            noskip_stride,
            noskip_h,
            noskip_x_base: 0,
            noskip_y_base: 0,
            idx64: butce.reuse_vec(old_idx64, idx64_len, -1)?,
            sb64w,
            sb64_x_base: 0,
            sb64_y_base: 0,
        })
    }

    /// Paralel tile çözümü için yalnız karo dikdörtgeni (`[row_start..row_end) × [col_start..col_end)`)
    /// boyutunda geçici `CdefState` oluşturur (`F8b-2`).
    pub(crate) fn fork_for_tile(
        &self,
        row_start: usize,
        row_end: usize,
        col_start: usize,
        col_end: usize,
    ) -> crate::error::Result<Self> {
        use crate::error::{Error, SizeStage};
        use crate::frame::butce::dolu_vec;
        let _ = self;
        let noskip_x_base = col_start >> 1;
        let noskip_y_base = row_start >> 1;
        let nx1 = col_end.checked_add(1).ok_or(Error::SizeOverflow {
            stage: SizeStage::Stride,
            lhs: col_end,
            rhs: 1,
        })? >> 1;
        let ny1 = row_end.checked_add(1).ok_or(Error::SizeOverflow {
            stage: SizeStage::Stride,
            lhs: row_end,
            rhs: 1,
        })? >> 1;
        let noskip_stride = nx1.saturating_sub(noskip_x_base).max(1);
        let noskip_h = ny1.saturating_sub(noskip_y_base).max(1);
        let noskip_len = noskip_stride
            .checked_mul(noskip_h)
            .ok_or(Error::SizeOverflow {
                stage: SizeStage::PlaneArea,
                lhs: noskip_stride,
                rhs: noskip_h,
            })?;

        let sb64_x_base = col_start >> 4;
        let sb64_y_base = row_start >> 4;
        let sx1 = col_end.checked_add(15).ok_or(Error::SizeOverflow {
            stage: SizeStage::Stride,
            lhs: col_end,
            rhs: 15,
        })? >> 4;
        let sy1 = row_end.checked_add(15).ok_or(Error::SizeOverflow {
            stage: SizeStage::Stride,
            lhs: row_end,
            rhs: 15,
        })? >> 4;
        let sb64w = sx1.saturating_sub(sb64_x_base).max(1);
        let sb64h = sy1.saturating_sub(sb64_y_base).max(1);
        let idx64_len = sb64w.checked_mul(sb64h).ok_or(Error::SizeOverflow {
            stage: SizeStage::PlaneArea,
            lhs: sb64w,
            rhs: sb64h,
        })?;

        Ok(Self {
            noskip: dolu_vec(noskip_len, 0)?,
            noskip_stride,
            noskip_h,
            noskip_x_base,
            noskip_y_base,
            idx64: dolu_vec(idx64_len, -1)?,
            sb64w,
            sb64_x_base,
            sb64_y_base,
        })
    }

    /// [`Self::fork_for_tile`]in ayıracağı yığın baytı (görev grafiğinin kare başı rezervasyonu).
    #[cfg(all(feature = "std", not(target_arch = "wasm32")))]
    pub(crate) fn fork_bayti(
        row_start: usize,
        row_end: usize,
        col_start: usize,
        col_end: usize,
    ) -> usize {
        let noskip_stride = ((col_end + 1) >> 1).saturating_sub(col_start >> 1).max(1);
        let noskip_h = ((row_end + 1) >> 1).saturating_sub(row_start >> 1).max(1);
        let sb64w = ((col_end + 15) >> 4).saturating_sub(col_start >> 4).max(1);
        let sb64h = ((row_end + 15) >> 4).saturating_sub(row_start >> 4).max(1);
        noskip_stride.saturating_mul(noskip_h)
            + sb64w
                .saturating_mul(sb64h)
                .saturating_mul(core::mem::size_of::<i32>())
    }

    /// [`Self::satir_kopyasi`]nın ayıracağı yığın baytı.
    #[cfg(all(feature = "std", not(target_arch = "wasm32")))]
    pub(crate) fn satir_kopyasi_bayti(&self, sby: usize, sb_px: usize) -> usize {
        let n8 = sb_px / 8;
        let n1 = ((sby + 1) * n8).min(self.noskip_h);
        let n0 = (sby * n8).saturating_sub(1).min(n1);
        let toplam64 = self.idx64.len() / self.sb64w.max(1);
        let q1 = ((sby + 1) * sb_px).div_ceil(64).min(toplam64);
        let q0 = ((sby * sb_px).saturating_sub(8) / 64).min(q1);
        (n1 - n0) * self.noskip_stride + (q1 - q0) * self.sb64w * core::mem::size_of::<i32>()
    }

    /// Tamponların yığın baytı (kapasite).
    #[cfg(all(feature = "std", not(target_arch = "wasm32")))]
    pub(crate) fn yigin_bayti(&self) -> usize {
        self.noskip.capacity() + self.idx64.capacity() * core::mem::size_of::<i32>()
    }

    /// Tile yerel `other` `noskip` ve `idx64` alanlarını (`[row_start..row_end) × [col_start..col_end)`)
    /// kare `CdefState` içine birleştirir.
    pub(crate) fn merge_tile_from(
        &mut self,
        other: &Self,
        row_start: usize,
        row_end: usize,
        col_start: usize,
        col_end: usize,
    ) {
        let noskip_h = self.noskip.len() / self.noskip_stride;
        let ny0 = (row_start >> 1).min(noskip_h);
        let ny1 = ((row_end + 1) >> 1).min(noskip_h);
        let nx0 = (col_start >> 1).min(self.noskip_stride);
        let nx1 = ((col_end + 1) >> 1).min(self.noskip_stride);
        if nx0 < nx1 {
            let w = nx1 - nx0;
            let src_x0 = nx0 - other.noskip_x_base;
            for y in ny0..ny1 {
                let dst_off = y * self.noskip_stride + nx0;
                let src_off = (y - other.noskip_y_base) * other.noskip_stride + src_x0;
                self.noskip[dst_off..dst_off + w]
                    .copy_from_slice(&other.noskip[src_off..src_off + w]);
            }
        }
        let sb64h = self.idx64.len() / self.sb64w;
        let sy0 = (row_start >> 4).min(sb64h);
        let sy1 = ((row_end + 15) >> 4).min(sb64h);
        let sx0 = (col_start >> 4).min(self.sb64w);
        let sx1 = ((col_end + 15) >> 4).min(self.sb64w);
        if sx0 < sx1 {
            let w = sx1 - sx0;
            let src_x0 = sx0 - other.sb64_x_base;
            for y in sy0..sy1 {
                let dst_off = y * self.sb64w + sx0;
                let src_off = (y - other.sb64_y_base) * other.sb64w + src_x0;
                self.idx64[dst_off..dst_off + w]
                    .copy_from_slice(&other.idx64[src_off..src_off + w]);
            }
        }
    }

    /// `decode.c:1952-1961` — `!b->skip` olan bloğun kapsadığı 8×8'ler.
    ///
    /// dav1d maskeyi 4×4 sütun bitleri olarak yazar; CDEF 8×8 sınamasında
    /// `3 << (bx & 30)` kullanır, yani iki 4×4 sütununun **herhangi biri**
    /// işaretliyse 8×8 filtrelenir.
    pub(crate) fn mark_noskip(&mut self, bx4: usize, by4: usize, bw4: usize, bh4: usize) {
        if bw4 == 0 || bh4 == 0 {
            return;
        }
        let x0 = (bx4 >> 1).saturating_sub(self.noskip_x_base);
        let x1 = ((bx4 + bw4 - 1) >> 1)
            .saturating_sub(self.noskip_x_base)
            .min(self.noskip_stride - 1);
        let y0 = (by4 >> 1).saturating_sub(self.noskip_y_base);
        let y1 = ((by4 + bh4 - 1) >> 1)
            .saturating_sub(self.noskip_y_base)
            .min(self.noskip_h - 1);
        if x0 == x1 {
            // Tek sütun (8x8 ve dar bloklar): satır başına tek bayt saklama.
            for y in y0..=y1 {
                self.noskip[y * self.noskip_stride + x0] = 1;
            }
            return;
        }
        for y in y0..=y1 {
            let base = y * self.noskip_stride;
            let row = &mut self.noskip[base + x0..=base + x1];
            // Çoğu blok 1-2 sütun kaplar: bellek doldurma çağrısı yerine doğrudan saklama.
            crate::kisa::fill_kisa(row, 1);
        }
    }

    /// `decode_sb` sonrası `lflvl->cdef_idx[4]` değerlerini kare ızgarasına
    /// taşır (`decode.c:2657-2678` sıfırlama + `948-963` yazma).
    pub(crate) fn store_sb(&mut self, bx: usize, by: usize, sb128: bool, idx: &[i32; 4]) {
        let sb64h = self.idx64.len() / self.sb64w;
        if sb128 {
            let base_x = ((bx >> 5) << 1).saturating_sub(self.sb64_x_base);
            let base_y = ((by >> 5) << 1).saturating_sub(self.sb64_y_base);
            for q in 0..4 {
                let x = base_x + (q & 1);
                let y = base_y + (q >> 1);
                // 128'lik SB kare kenarını taşabilir; kare ızgarası 8'e
                // yuvarlanmış boyuttadır ve taşan kadran CDEF tarafından
                // okunmaz (`bx < bw`, `by < bh`).
                if x < self.sb64w && y < sb64h {
                    self.idx64[y * self.sb64w + x] = idx[q];
                }
            }
        } else {
            // dav1d `decode.c:2664-2668` + `948-963`: sb64'te değer süper
            // bloğun **kendi yuvasından** okunur; `idx[0]` komşu 64×64'ün
            // (ya da önceki SB'nin) değerini taşır ve bitler okunmaz.
            let x = (bx >> 4).saturating_sub(self.sb64_x_base);
            let y = (by >> 4).saturating_sub(self.sb64_y_base);
            if x < self.sb64w && y < sb64h {
                self.idx64[y * self.sb64w + x] = idx[cdef_idx_slot(bx, by)];
            }
        }
    }

    #[cfg(all(feature = "std", not(target_arch = "wasm32")))]
    /// SB satırı `sby`nin `noskip` (8×8 satırları) ve `idx64` (64×64 satırları)
    /// dizi aralıkları; `sb_px` süper blok yüksekliği (64 ya da 128 piksel).
    fn satir_araliklari(
        &self,
        sby: usize,
        sb_px: usize,
    ) -> (core::ops::Range<usize>, core::ops::Range<usize>) {
        let n8 = sb_px / 8;
        let r0 = (sby * n8).min(self.noskip_h);
        let r1 = ((sby + 1) * n8).min(self.noskip_h);
        let n64 = sb_px / 64;
        let toplam64 = self.idx64.len() / self.sb64w.max(1);
        let q0 = (sby * n64).min(toplam64);
        let q1 = ((sby + 1) * n64).min(toplam64);
        (
            r0 * self.noskip_stride..r1 * self.noskip_stride,
            q0 * self.sb64w..q1 * self.sb64w,
        )
    }

    #[cfg(all(feature = "std", not(target_arch = "wasm32")))]
    /// SB satırı `sby`nin CDEF girdilerini kopyalar (SB satırı boru hattı).
    pub(crate) fn satir_al(
        &self,
        sby: usize,
        sb_px: usize,
        noskip: &mut Vec<u8>,
        idx64: &mut Vec<i32>,
    ) {
        let (n, q) = self.satir_araliklari(sby, sb_px);
        noskip.clear();
        noskip.extend_from_slice(&self.noskip[n]);
        idx64.clear();
        idx64.extend_from_slice(&self.idx64[q]);
    }

    #[cfg(all(feature = "std", not(target_arch = "wasm32")))]
    /// [`Self::satir_al`]ın tersi.
    pub(crate) fn satir_koy(&mut self, sby: usize, sb_px: usize, noskip: &[u8], idx64: &[i32]) {
        let (n, q) = self.satir_araliklari(sby, sb_px);
        self.noskip[n].copy_from_slice(noskip);
        self.idx64[q].copy_from_slice(idx64);
    }

    #[cfg(all(feature = "std", not(target_arch = "wasm32")))]
    /// Görev grafiğinde SB satırı `sby`nin süzgeç bölgesinin (`[sb_px·sby − 8, sb_px·(sby + 1) − 8)`,
    /// [`CdefAkis::bolge`]) okuduğu CDEF girdilerinin kopyası: bir önceki satırın son 8×8 satırı dâhil.
    /// Kopya kare dizinlemesini `noskip_y_base` / `sb64_y_base` ile korur.
    pub(crate) fn satir_kopyasi(&self, sby: usize, sb_px: usize) -> crate::error::Result<Self> {
        let n8 = sb_px / 8;
        let n1 = ((sby + 1) * n8).min(self.noskip_h);
        let n0 = (sby * n8).saturating_sub(1).min(n1);
        let toplam64 = self.idx64.len() / self.sb64w.max(1);
        let q1 = ((sby + 1) * sb_px).div_ceil(64).min(toplam64);
        let q0 = ((sby * sb_px).saturating_sub(8) / 64).min(q1);
        Ok(Self {
            noskip: crate::frame::butce::kopya_vec(
                &self.noskip[n0 * self.noskip_stride..n1 * self.noskip_stride],
            )?,
            noskip_stride: self.noskip_stride,
            noskip_h: n1 - n0,
            noskip_x_base: 0,
            noskip_y_base: n0,
            idx64: crate::frame::butce::kopya_vec(&self.idx64[q0 * self.sb64w..q1 * self.sb64w])?,
            sb64w: self.sb64w,
            sb64_x_base: 0,
            sb64_y_base: q0,
        })
    }

    #[cfg(all(feature = "std", not(target_arch = "wasm32")))]
    /// Bir SB satırının en çok `(noskip, idx64)` öğe sayısı (tampon ayırmada).
    pub(crate) fn satir_sayilari(&self, sb_px: usize) -> (usize, usize) {
        let (n, q) = self.satir_araliklari(0, sb_px);
        (n.len(), q.len())
    }
}

/// Tek düzlem filtresini çağırır; dilimleri kare tamponundan ve yedeklerden
/// kurar.
///
/// `top`/`bottom` tampon düzeni: `2*bpp` bayt önek (mantıksal x = −2,−1) +
/// 2 satır × `stride`; dilim `[x*bpp..]`'den başlar, böylece filtre
/// sözleşmesindeki "indeks 0 = x−2" sağlanır (`bx == 0` iken önek okunmaz).
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn filter_plane(
    pic: &mut PicWin<'_>,
    filter_fn: CdefFilterFn,
    paketli8: Option<crate::dsp::CdefSbToken>,
    p: usize,
    bpp: usize,
    bit_depth: CdefBitDepth,
    stride: usize,
    x: usize,
    y: usize,
    size: CdefBlockSize,
    pri: u8,
    sec: u8,
    dir: u8,
    damping: u8,
    edges: CdefEdgeFlags,
    left: &[u8],
    top: &[u8],
    bottom: &mut [u8],
    have_left: bool,
    have_top: bool,
    have_bottom: bool,
    trace: Option<&TraceCfg>,
    frame_no: u32,
) {
    let off = pic.ofs(p, y, x * bpp);
    let row0 = off - x * bpp;
    let h = size.h();
    let left = if have_left { &left[..h * 2 * bpp] } else { &[] };
    let top = if have_top { &top[x * bpp..] } else { &[] };
    let params = cdef_paket(bit_depth, size, pri, sec, dir & 7, damping, edges);
    // Alt iki satır henüz süzülmemiş canlı satırlardır (dav1d `bot = bptrs +
    // 8 * stride`): düzlem blok satırlarının sonunda ikiye bölünür, kopya yok.
    // Dilimlerde 0. indeks `x − 2` sütunudur; sol kenardaki blokta (`x = 0`)
    // önek düzlemde olmadığından iki satırın `w + 2` sütunu önekli tampona
    // kopyalanır.
    let data = &mut pic.data[p];
    let (dst, bottom): (&mut [u8], &[u8]) = if have_bottom {
        let (upper, lower) = data.split_at_mut(row0 + h * stride);
        let lower: &[u8] = lower;
        if x >= 2 {
            (&mut upper[off..], &lower[(x - 2) * bpp..])
        } else {
            let n = (size.w() + 2) * bpp;
            let prefix = 2 * bpp;
            for r in 0..2 {
                let d = prefix + r * stride;
                bottom[d..d + n].copy_from_slice(&lower[r * stride..r * stride + n]);
            }
            (&mut upper[off..], &bottom[x * bpp..])
        }
    } else {
        (&mut data[off..], &[])
    };
    filter_block_inplace(
        filter_fn,
        paketli8,
        dst,
        stride,
        left,
        top,
        bottom,
        have_top,
        have_bottom,
        bpp,
        params,
    );
    if let Some(t) = trace
        && t.on(frame_no, p)
    {
        let hash = fnv_block(&pic.data[p][off..], stride, size.w(), size.h(), bpp);
        crate::trace_eprintln!(
            "C {frame_no} {p} {x} {y} {} {} {pri} {sec} {} {damping} {} {hash}",
            size.w(),
            size.h(),
            params.dir,
            edges.bits()
        );
    }
}

/// Çekirdek parametrelerini satır dışında kurar: değer çağırana tek yazmaçta
/// döner. Satır içinde kurulunca alanlar yığına bayt bayt yazılıp çağrı
/// için tek parça okunuyor, bu da blok başına bir store-forwarding takılması
/// yaratıyordu.
#[inline(never)]
fn cdef_paket(
    bit_depth: CdefBitDepth,
    size: CdefBlockSize,
    pri: u8,
    sec: u8,
    dir: u8,
    damping: u8,
    edges: CdefEdgeFlags,
) -> CdefFilterParams {
    CdefFilterParams {
        bit_depth,
        size,
        pri_strength: pri,
        sec_strength: sec,
        dir,
        damping,
        edges,
    }
}

/// İki piksellik sütun yedeği: sabit boylu kopya (değişken boylu
/// `copy_from_slice` her satırda `memcpy` çağrısına dönüşüyordu).
#[inline(always)]
fn copy_2px(dst: &mut [u8], src: &[u8], bpp: usize) {
    if bpp == 1 {
        dst[..2].copy_from_slice(&src[..2]);
    } else {
        dst[..4].copy_from_slice(&src[..4]);
    }
}

/// Sol/sağ iki sütunluk yedek (dav1d `backup2x8`): `h` satırın `o`'dan
/// başlayan iki pikseli `dst`'ye paketlenir. Sık boylar (8 bpc 8 ve 4 satır)
/// tek sınır denetimli, açılmış sabit boylu kopyadır.
#[inline(always)]
fn yedekle_2sutun(dst: &mut [u8; 32], src: &[u8], o: usize, stride: usize, h: usize, bpp: usize) {
    #[inline(always)]
    fn sabit<const H: usize>(dst: &mut [u8; 32], src: &[u8], o: usize, stride: usize) {
        let s = &src[o..o + (H - 1) * stride + 2];
        for r in 0..H {
            let v = u16::from_ne_bytes([s[r * stride], s[r * stride + 1]]);
            dst[2 * r..2 * r + 2].copy_from_slice(&v.to_ne_bytes());
        }
    }
    match (bpp, h) {
        (1, 8) => sabit::<8>(dst, src, o, stride),
        (1, 4) => sabit::<4>(dst, src, o, stride),
        _ => {
            for r in 0..h {
                copy_2px(&mut dst[r * 2 * bpp..], &src[o + r * stride..], bpp);
            }
        }
    }
}

/// Satır yedek tamponlarının sağ payı: en sağ blok, sağ komşusu olmasa da
/// çekirdek sözleşmesinin istediği `w + 4` sütunu okuyabilir (skaler yola
/// düşmez).
const LINE_SUFFIX: usize = 32;

/// Kare üzerine CDEF uygular (`dav1d_cdef_brow`).
///
/// `state` çözme sırasında doldurulmuş `noskip_mask` ve `cdef_idx`
/// ızgaralarıdır. Sayaçlar [`ToolCounts`] içine yazılır (davranışı değiştirmez).
pub(crate) fn apply(
    pic: &mut PicBuf,
    hdr: &FrameHeader,
    chroma: ChromaFormat,
    bd: BitDepth,
    dsp: &CdefDsp,
    paketli8: Option<crate::dsp::CdefSbToken>,
    paketli16: Option<crate::dsp::CdefSbToken>,
    state: &CdefState,
    tools: &mut ToolCounts,
    frame_no: u32,
    butce: &crate::frame::butce::Butce,
    pool: &crate::thread::WorkerPool,
) -> crate::error::Result<()> {
    let trace = trace_cfg();
    let cdef = &hdr.cdef;
    // Karede hiçbir güç sıfırdan farklı değilse CDEF fiilen kapalıdır
    // (`dav1d_filter_sbrow` yalnız `seq_hdr->cdef` iken çağırır).
    if !cdef.y_strength.iter().any(|&v| v != 0) && !cdef.uv_strength.iter().any(|&v| v != 0) {
        return Ok(());
    }
    let bit_depth = match bd {
        BitDepth::Eight => CdefBitDepth::B8,
        BitDepth::Ten => CdefBitDepth::B10,
        BitDepth::Twelve => CdefBitDepth::B12,
    };
    let bpp = bd.bytes_per_sample();
    let bitdepth_min_8 = bit_depth.min_8();
    let damping = u32::from(cdef.damping) + bitdepth_min_8;
    let has_chroma = chroma.has_chroma();
    let (ss_hor, ss_ver) = chroma.chroma_shift();
    let (ss_hor, ss_ver) = (ss_hor as usize, ss_ver as usize);
    let uv_idx = match chroma {
        ChromaFormat::C444 => 0,
        ChromaFormat::C422 => 1,
        _ => 2,
    };
    let uv_size = CdefBlockSize::ALL[uv_idx];
    let uv_dir = &UV_DIRS[usize::from(chroma == ChromaFormat::C422)];

    // F3c: `dir` ve `fb[blok boyutu]` yuvaları (karenin bit derinliği tablosu).
    let dir_fn = dsp.dir;
    let fb_y: CdefFilterFn = dsp.fb[CdefBlockSize::W8H8.index()];
    let fb_uv: CdefFilterFn = dsp.fb[uv_size.index()];

    let bw = ((pic.width + 7) >> 3) << 1;
    let bh = ((pic.height + 7) >> 3) << 1;
    let n_planes = if has_chroma { 3 } else { 1 };
    let y_stride = pic.stride[0];
    let uv_stride = pic.stride[1];

    let n_bands = (bh + 1) >> 1;
    if pool.is_parallel() && n_bands > 1 && trace.is_none() {
        #[cfg(all(feature = "std", not(target_arch = "wasm32")))]
        if n_bands >= 8 && bw.saturating_mul(bh) >= 4096 {
            return apply_parallel_inplace(
                pic,
                cdef,
                chroma,
                bit_depth,
                bpp,
                bitdepth_min_8,
                damping,
                has_chroma,
                ss_hor,
                ss_ver,
                uv_size,
                uv_dir,
                dir_fn,
                fb_y,
                fb_uv,
                paketli8,
                bw,
                bh,
                n_planes,
                y_stride,
                uv_stride,
                n_bands,
                state,
                tools,
                butce,
                pool,
            );
        }
        return apply_parallel_bands(
            pic,
            cdef,
            chroma,
            bit_depth,
            bpp,
            bitdepth_min_8,
            damping,
            has_chroma,
            ss_hor,
            ss_ver,
            uv_size,
            uv_dir,
            dir_fn,
            fb_y,
            fb_uv,
            paketli8,
            bw,
            bh,
            n_planes,
            y_stride,
            uv_stride,
            n_bands,
            state,
            tools,
            butce,
            pool,
        );
    }

    let ortak = SiraliOrtak {
        cdef,
        chroma,
        bit_depth,
        bitdepth_min_8,
        damping,
        has_chroma,
        uv_size,
        uv_dir,
        dir_fn,
        fb_y,
        fb_uv,
        paketli8,
        paketli16,
        bw,
        bh,
        n_planes,
        y_stride,
        uv_stride,
        n_bands,
    };
    match (bpp, ss_hor, ss_ver) {
        (1, 1, 1) => apply_sirali::<1, 1, 1>(
            &ortak,
            &mut pic.as_win(),
            state,
            tools,
            frame_no,
            butce,
            trace.as_ref(),
        ),
        (1, 1, 0) => apply_sirali::<1, 1, 0>(
            &ortak,
            &mut pic.as_win(),
            state,
            tools,
            frame_no,
            butce,
            trace.as_ref(),
        ),
        (1, 0, 0) => apply_sirali::<1, 0, 0>(
            &ortak,
            &mut pic.as_win(),
            state,
            tools,
            frame_no,
            butce,
            trace.as_ref(),
        ),
        (2, 1, 1) => apply_sirali::<2, 1, 1>(
            &ortak,
            &mut pic.as_win(),
            state,
            tools,
            frame_no,
            butce,
            trace.as_ref(),
        ),
        (2, 1, 0) => apply_sirali::<2, 1, 0>(
            &ortak,
            &mut pic.as_win(),
            state,
            tools,
            frame_no,
            butce,
            trace.as_ref(),
        ),
        (2, 0, 0) => apply_sirali::<2, 0, 0>(
            &ortak,
            &mut pic.as_win(),
            state,
            tools,
            frame_no,
            butce,
            trace.as_ref(),
        ),
        (b, h, v) => unreachable!("CDEF: desteklenmeyen düzen bpp={b} ss=({h},{v})"),
    }
}

/// Sıralı yolun kare sabitleri ([`apply`] kurar).
struct SiraliOrtak<'a> {
    cdef: &'a crate::bitstream::frame_header::CdefParams,
    chroma: ChromaFormat,
    bit_depth: CdefBitDepth,
    bitdepth_min_8: u32,
    damping: u32,
    has_chroma: bool,
    uv_size: CdefBlockSize,
    uv_dir: &'a [u8; 8],
    dir_fn: crate::dsp::cdef::CdefDirFn,
    fb_y: CdefFilterFn,
    fb_uv: CdefFilterFn,
    paketli8: Option<crate::dsp::CdefSbToken>,
    paketli16: Option<crate::dsp::CdefSbToken>,
    bw: usize,
    bh: usize,
    n_planes: usize,
    y_stride: usize,
    uv_stride: usize,
    n_bands: usize,
}

/// Sıralı CDEF'in bantlar arası taşınan durumu: bir önceki bandın filtre
/// öncesi son iki satırı (`top_cur`), sıradaki bandın yedeği (`top_next`),
/// alt satır tamponu ve sol/sağ yedek çifti (`lr_bak`/`bit`).
pub(crate) struct SiraliDurum<'b> {
    top_cur: [crate::frame::butce::Gecici<'b, u8>; 3],
    top_next: [crate::frame::butce::Gecici<'b, u8>; 3],
    bot: [crate::frame::butce::Gecici<'b, u8>; 3],
    lr_bak: [[[u8; 32]; 3]; 2],
    bit: usize,
}

impl<'b> SiraliDurum<'b> {
    /// P38: satır tamponları (en çok 9 × (2 · bpp + 2 · stride) bayt) bütçe
    /// defterinden geçici ayrılır; durum düşünce defterden düşer (`n_threads`
    /// değerinden bağımsız olarak aynı tepe bütçeyi üretir).
    fn yeni(
        butce: &'b crate::frame::butce::Butce,
        bpp: usize,
        y_stride: usize,
        uv_stride: usize,
    ) -> crate::error::Result<Self> {
        let mk_lines = |stride: usize| butce.gecici(2 * bpp + 2 * stride + LINE_SUFFIX, 0u8);
        Ok(Self {
            top_cur: [
                mk_lines(y_stride)?,
                mk_lines(uv_stride)?,
                mk_lines(uv_stride)?,
            ],
            top_next: [
                mk_lines(y_stride)?,
                mk_lines(uv_stride)?,
                mk_lines(uv_stride)?,
            ],
            bot: [
                mk_lines(y_stride)?,
                mk_lines(uv_stride)?,
                mk_lines(uv_stride)?,
            ],
            lr_bak: [[[0u8; 32]; 3]; 2],
            bit: 0,
        })
    }
}

#[cfg(all(feature = "std", not(target_arch = "wasm32")))]
/// Bantları dışarıdan, artan aralıklarla süren sıralı CDEF
/// (SB satırı boru hattı: bir bant, altındaki iki satır deblocking sonrası
/// kesinleşince süzülür). Çıktı [`apply`] ile aynıdır.
pub(crate) struct CdefAkis<'a> {
    ortak: SiraliOrtak<'a>,
    durum: Option<SiraliDurum<'a>>,
}

#[cfg(all(feature = "std", not(target_arch = "wasm32")))]
impl<'a> CdefAkis<'a> {
    /// CDEF kare için fiilen kapalıysa (`apply` ile aynı koşul) `None`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn yeni(
        pic: &PicBuf,
        hdr: &'a FrameHeader,
        chroma: ChromaFormat,
        bd: BitDepth,
        dsp: &CdefDsp,
        paketli8: Option<crate::dsp::CdefSbToken>,
        paketli16: Option<crate::dsp::CdefSbToken>,
        butce: &'a crate::frame::butce::Butce,
    ) -> crate::error::Result<Option<Self>> {
        let cdef = &hdr.cdef;
        if !cdef.y_strength.iter().any(|&v| v != 0) && !cdef.uv_strength.iter().any(|&v| v != 0) {
            return Ok(None);
        }
        let bit_depth = match bd {
            BitDepth::Eight => CdefBitDepth::B8,
            BitDepth::Ten => CdefBitDepth::B10,
            BitDepth::Twelve => CdefBitDepth::B12,
        };
        let bitdepth_min_8 = bit_depth.min_8();
        let damping = u32::from(cdef.damping) + bitdepth_min_8;
        let has_chroma = chroma.has_chroma();
        let uv_idx = match chroma {
            ChromaFormat::C444 => 0,
            ChromaFormat::C422 => 1,
            _ => 2,
        };
        let uv_size = CdefBlockSize::ALL[uv_idx];
        let uv_dir = &UV_DIRS[usize::from(chroma == ChromaFormat::C422)];
        let bw = ((pic.width + 7) >> 3) << 1;
        let bh = ((pic.height + 7) >> 3) << 1;
        let ortak = SiraliOrtak {
            cdef,
            chroma,
            bit_depth,
            bitdepth_min_8,
            damping,
            has_chroma,
            uv_size,
            uv_dir,
            dir_fn: dsp.dir,
            fb_y: dsp.fb[CdefBlockSize::W8H8.index()],
            fb_uv: dsp.fb[uv_size.index()],
            paketli8,
            paketli16,
            bw,
            bh,
            n_planes: if has_chroma { 3 } else { 1 },
            y_stride: pic.stride[0],
            uv_stride: pic.stride[1],
            n_bands: (bh + 1) >> 1,
        };
        let durum = SiraliDurum::yeni(
            butce,
            bd.bytes_per_sample(),
            ortak.y_stride,
            ortak.uv_stride,
        )?;
        Ok(Some(Self {
            ortak,
            durum: Some(durum),
        }))
    }

    /// Karedeki 8 satırlık CDEF bandı sayısı.
    pub(crate) fn bant_sayisi(&self) -> usize {
        self.ortak.n_bands
    }

    /// `bands` bant aralığını (öncekini bitişik izleyerek) süzer.
    pub(crate) fn bantlar(
        &mut self,
        pic: &mut PicWin<'_>,
        state: &CdefState,
        tools: &mut ToolCounts,
        frame_no: u32,
        bands: core::ops::Range<usize>,
    ) -> crate::error::Result<()> {
        let Some(durum) = self.durum.take() else {
            return Err(crate::error::Error::InvalidState("CDEF akışı bozuk"));
        };
        let o = &self.ortak;
        let ss = o.chroma.chroma_shift();
        let bpp = if o.bit_depth == CdefBitDepth::B8 {
            1
        } else {
            2
        };
        let yeni = match (bpp, ss.0 as usize, ss.1 as usize) {
            (1, 1, 1) => {
                apply_sirali_aralik::<1, 1, 1>(o, pic, state, tools, frame_no, None, durum, bands)?
            }
            (1, 1, 0) => {
                apply_sirali_aralik::<1, 1, 0>(o, pic, state, tools, frame_no, None, durum, bands)?
            }
            (1, 0, 0) => {
                apply_sirali_aralik::<1, 0, 0>(o, pic, state, tools, frame_no, None, durum, bands)?
            }
            (2, 1, 1) => {
                apply_sirali_aralik::<2, 1, 1>(o, pic, state, tools, frame_no, None, durum, bands)?
            }
            (2, 1, 0) => {
                apply_sirali_aralik::<2, 1, 0>(o, pic, state, tools, frame_no, None, durum, bands)?
            }
            (2, 0, 0) => {
                apply_sirali_aralik::<2, 0, 0>(o, pic, state, tools, frame_no, None, durum, bands)?
            }
            (b, h, v) => unreachable!("CDEF: desteklenmeyen düzen bpp={b} ss=({h},{v})"),
        };
        self.durum = Some(yeni);
        Ok(())
    }
}

#[cfg(all(feature = "std", not(target_arch = "wasm32")))]
/// Görev grafiğinde süzgeç görevinin CDEF çalışma tamponları (işçi başına; kare boyunca yeniden
/// kullanılır): sıralı durum ve dikiş bandı tamponu (bant + altındaki iki satır, düzlem başına).
pub(crate) struct CdefKaynak<'a> {
    durum: Option<SiraliDurum<'a>>,
    dikis: [crate::frame::butce::Gecici<'a, u8>; 3],
}

#[cfg(all(feature = "std", not(target_arch = "wasm32")))]
impl<'a> CdefAkis<'a> {
    /// [`Self::kaynak_ayir`]ın defterden ayıracağı bayt (görev grafiğinin kare başı rezervasyonu).
    pub(crate) fn kaynak_bayti(&self) -> usize {
        let o = &self.ortak;
        let bpp = if o.bit_depth == CdefBitDepth::B8 {
            1
        } else {
            2
        };
        let ss_ver = o.chroma.chroma_shift().1 as usize;
        let satir = |stride: usize| 2 * bpp + 2 * stride + LINE_SUFFIX;
        let dikis = |stride: usize, h: usize| (h + 2) * stride + LINE_SUFFIX;
        3 * (satir(o.y_stride) + 2 * satir(o.uv_stride))
            + dikis(o.y_stride, 8)
            + 2 * dikis(o.uv_stride, 8 >> ss_ver)
    }

    /// Kare başında ayrılan sıralı durum tamponlarını bırakır (görev grafiği bölgeleri işçi
    /// tamponlarıyla süzer; sıralı [`Self::bantlar`] yolu kullanılmaz).
    pub(crate) fn sirali_durumu_birak(&mut self) {
        self.durum = None;
    }

    /// [`Self::bolge`] için işçi tamponları (bütçe defterinden).
    pub(crate) fn kaynak_ayir(
        &self,
        butce: &'a crate::frame::butce::Butce,
    ) -> crate::error::Result<CdefKaynak<'a>> {
        let o = &self.ortak;
        let bpp = if o.bit_depth == CdefBitDepth::B8 {
            1
        } else {
            2
        };
        let ss_ver = o.chroma.chroma_shift().1 as usize;
        let mk = |stride: usize, h: usize| butce.gecici((h + 2) * stride + LINE_SUFFIX, 0u8);
        Ok(CdefKaynak {
            durum: Some(SiraliDurum::yeni(butce, bpp, o.y_stride, o.uv_stride)?),
            dikis: [
                mk(o.y_stride, 8)?,
                mk(o.uv_stride, 8 >> ss_ver)?,
                mk(o.uv_stride, 8 >> ss_ver)?,
            ],
        })
    }

    /// Görev grafiğinin süzgeç bölgesi (dav1d `DAV1D_TASK_TYPE_CDEF`): `bands` bantlarını `pic`
    /// penceresinde, başka bölgelerle eşzamanlı süzer. Bölgenin ilk bandının üstündeki iki satır
    /// (deblocking sonrası, CDEF öncesi) `ust`ten gelir (`None`: karenin ilk bandı). `alt` verilirse
    /// son bandın altındaki iki satır (aynı anda başka bir görevin penceresinde) oradan okunur: son
    /// bant, bant + iki satırlık dikiş tamponunda süzülüp pencereye geri kopyalanır (dav1d bu satırları
    /// `lf.cdef_line` / `lr_lpf` yedeğinden okur). Çıktı sıralı [`Self::bantlar`] ile aynıdır.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn bolge(
        &self,
        pic: &mut PicWin<'_>,
        state: &CdefState,
        tools: &mut ToolCounts,
        frame_no: u32,
        bands: core::ops::Range<usize>,
        ust: Option<[&[u8]; 3]>,
        alt: Option<[&[u8]; 3]>,
        k: &mut CdefKaynak<'a>,
    ) -> crate::error::Result<()> {
        let o = &self.ortak;
        let ss = o.chroma.chroma_shift();
        let bpp = if o.bit_depth == CdefBitDepth::B8 {
            1
        } else {
            2
        };
        let a = (pic, state, tools, frame_no, bands, ust, alt, k);
        match (bpp, ss.0 as usize, ss.1 as usize) {
            (1, 1, 1) => self.bolge_t::<1, 1, 1>(a),
            (1, 1, 0) => self.bolge_t::<1, 1, 0>(a),
            (1, 0, 0) => self.bolge_t::<1, 0, 0>(a),
            (2, 1, 1) => self.bolge_t::<2, 1, 1>(a),
            (2, 1, 0) => self.bolge_t::<2, 1, 0>(a),
            (2, 0, 0) => self.bolge_t::<2, 0, 0>(a),
            (b, h, v) => unreachable!("CDEF: desteklenmeyen düzen bpp={b} ss=({h},{v})"),
        }
    }

    #[allow(clippy::type_complexity)]
    fn bolge_t<const BPP: usize, const SSH: usize, const SSV: usize>(
        &self,
        (pic, state, tools, frame_no, bands, ust, alt, k): (
            &mut PicWin<'_>,
            &CdefState,
            &mut ToolCounts,
            u32,
            core::ops::Range<usize>,
            Option<[&[u8]; 3]>,
            Option<[&[u8]; 3]>,
            &mut CdefKaynak<'a>,
        ),
    ) -> crate::error::Result<()> {
        let o = &self.ortak;
        let Some(mut d) = k.durum.take() else {
            return Err(crate::error::Error::InvalidState("CDEF akışı bozuk"));
        };
        let plane_stride = |p: usize| if p == 0 { o.y_stride } else { o.uv_stride };
        let prefix = 2 * BPP;
        if let Some(u) = ust {
            for (p, src) in u.iter().enumerate().take(o.n_planes) {
                let st = plane_stride(p);
                d.top_cur[p][prefix..prefix + 2 * st].copy_from_slice(&src[..2 * st]);
            }
        }
        let son = alt
            .filter(|_| !bands.is_empty())
            .map(|a| (bands.end - 1, a));
        let govde = bands.start..son.map_or(bands.end, |(b, _)| b);
        if !govde.is_empty() {
            d = apply_sirali_aralik::<BPP, SSH, SSV>(
                o, pic, state, tools, frame_no, None, d, govde,
            )?;
        }
        if let Some((band, a)) = son {
            let plane_y = |p: usize| if p == 0 { band * 8 } else { (band * 8) >> SSV };
            let plane_h = |p: usize| if p == 0 { 8usize } else { 8usize >> SSV };
            let mut row0 = [0usize; 3];
            for p in 0..o.n_planes {
                let (st, y0, h) = (plane_stride(p), plane_y(p), plane_h(p));
                let so = (y0 - pic.row0[p]) * st;
                k.dikis[p][..h * st].copy_from_slice(&pic.data[p][so..so + h * st]);
                k.dikis[p][h * st..(h + 2) * st].copy_from_slice(&a[p][..2 * st]);
                row0[p] = y0;
            }
            {
                let [d0, d1, d2] = &mut k.dikis;
                let mut w = PicWin {
                    data: [&mut d0[..], &mut d1[..], &mut d2[..]],
                    row0,
                    stride: pic.stride,
                    width: pic.width,
                    height: pic.height,
                    cw: pic.cw,
                    ch: pic.ch,
                    bpp: pic.bpp,
                    has_chroma: pic.has_chroma,
                    ss_ver: pic.ss_ver,
                };
                if o.n_planes == 1 {
                    w.data[1] = &mut [];
                    w.data[2] = &mut [];
                }
                d = apply_sirali_aralik::<BPP, SSH, SSV>(
                    o,
                    &mut w,
                    state,
                    tools,
                    frame_no,
                    None,
                    d,
                    band..band + 1,
                )?;
            }
            for p in 0..o.n_planes {
                let (st, y0, h) = (plane_stride(p), plane_y(p), plane_h(p));
                let so = (y0 - pic.row0[p]) * st;
                pic.data[p][so..so + h * st].copy_from_slice(&k.dikis[p][..h * st]);
            }
        }
        k.durum = Some(d);
        Ok(())
    }
}

/// Sıralı CDEF (`dav1d_cdef_brow`), bütün bantlar.
fn apply_sirali<const BPP: usize, const SSH: usize, const SSV: usize>(
    o: &SiraliOrtak<'_>,
    pic: &mut PicWin<'_>,
    state: &CdefState,
    tools: &mut ToolCounts,
    frame_no: u32,
    butce: &crate::frame::butce::Butce,
    trace: Option<&TraceCfg>,
) -> crate::error::Result<()> {
    let durum = SiraliDurum::yeni(butce, BPP, o.y_stride, o.uv_stride)?;
    apply_sirali_aralik::<BPP, SSH, SSV>(o, pic, state, tools, frame_no, trace, durum, 0..o.n_bands)
        .map(|_| ())
}

/// Sıralı CDEF'in `bands` bant aralığı: bayt/piksel ve kroma alt örnekleme
/// sabit (`BPP`, `SSH`, `SSV`) olduğundan düzlem boyları ve yedek kopyaları
/// derleme zamanında bilinir. Bantlar artan sırada ve bitişik aralıklarla
/// verilmelidir; `durum` aralıklar arasında taşınır (SB satırı boru hattı
/// bantları satır satır sürer).
#[allow(clippy::too_many_lines, clippy::too_many_arguments)]
#[inline(always)]
fn apply_sirali_aralik<'b, const BPP: usize, const SSH: usize, const SSV: usize>(
    o: &SiraliOrtak<'_>,
    pic: &mut PicWin<'_>,
    state: &CdefState,
    tools: &mut ToolCounts,
    frame_no: u32,
    trace: Option<&TraceCfg>,
    durum: SiraliDurum<'b>,
    bands: core::ops::Range<usize>,
) -> crate::error::Result<SiraliDurum<'b>> {
    let SiraliOrtak {
        cdef,
        chroma,
        bit_depth,
        bitdepth_min_8,
        damping,
        has_chroma,
        uv_size,
        uv_dir,
        dir_fn,
        fb_y,
        fb_uv,
        paketli8,
        paketli16,
        bw,
        bh,
        n_planes,
        y_stride,
        uv_stride,
        n_bands: _,
    } = *o;
    let (bpp, ss_hor, ss_ver) = (BPP, SSH, SSV);
    #[cfg(not(target_arch = "x86_64"))]
    let _ = paketli16;
    // Pencere tabanı: `pic.data[p]` düzlemin `row0[p]` satırından başlar; mutlak satırdan düşülür.
    let row0 = pic.row0;
    let plane_stride = |p: usize| if p == 0 { y_stride } else { uv_stride };
    let plane_y = |p: usize, by4: usize| {
        if p == 0 { by4 * 4 } else { (by4 * 4) >> ss_ver }
    };
    let plane_h = |p: usize| if p == 0 { 8usize } else { 8usize >> ss_ver };
    let SiraliDurum {
        mut top_cur,
        mut top_next,
        mut bot,
        mut lr_bak,
        mut bit,
    } = durum;
    // Sol/sağ ikişer sütun (paketli): en çok 8 satır × 2 piksel × 2 bayt.
    let plane_x = |p: usize, bx4: usize| {
        if p == 0 { bx4 * 4 } else { (bx4 * 4) >> ss_hor }
    };
    let plane_w = |p: usize| if p == 0 { 8usize } else { 8usize >> ss_hor };
    // Çift tampon (dav1d `lr_bak[bit]`/`lr_bak[!bit]`): sağ yedek bir sonraki
    // bloğun sol yedeğidir; kopyalamak yerine `bit` çevrilir.
    for band in bands {
        let by = band * 2;
        let have_top = by > 0;
        let have_bottom = by + 2 < bh;
        // Bant başı: sonraki bant için bu bandın son iki satırını (filtre
        // öncesi) yedekle (dav1d `backup2lines`; yalnız alt komşu varken).
        // `top_cur` bir önceki bandın yedeğidir; alt satırlar canlı okunur.
        if have_bottom {
            for p in 0..n_planes {
                let stride = plane_stride(p);
                let y0 = plane_y(p, by);
                let h = plane_h(p);
                let src = &pic.data[p];
                let so = (y0 + h - 2 - row0[p]) * stride;
                let prefix = 2 * bpp;
                top_next[p][prefix..prefix + 2 * stride].copy_from_slice(&src[so..so + 2 * stride]);
            }
        }

        // `edges` (`cdef_apply_tmpl.c:128-131`): kare kenarında bayrak yok;
        // tile sınırı CDEF'i etkilemez.
        let mut band_edges = CdefEdgeFlags::NONE;
        if have_top {
            band_edges = band_edges.union(CdefEdgeFlags::HAVE_TOP);
        }
        if have_bottom {
            band_edges = band_edges.union(CdefEdgeFlags::HAVE_BOTTOM);
        }

        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
        let tops: [&[u8]; 3] = [&top_cur[0], &top_cur[1], &top_cur[2]];
        let sb64y = by >> 4;
        // `prev_flag` bandın tamamı boyunca yaşar (`cdef_apply_tmpl.c:143`);
        // 64×64 atlanınca sıfırlanır (`:154`).
        let mut prev_saved = [false; 2];
        // SB satırı kopyasında (görev grafiği) diziler `*_y_base` satırından başlar; tam karede 0.
        let sb64_satir = sb64y.checked_sub(state.sb64_y_base);
        let noskip_satir = (by >> 1).checked_sub(state.noskip_y_base);
        for sbx in 0..state.sb64w {
            let idx_raw = sb64_satir
                .and_then(|r| state.idx64.get(r * state.sb64w + sbx))
                .copied()
                .unwrap_or(-1);
            let Some(idx) = usize::try_from(idx_raw)
                .ok()
                .filter(|&i| i < cdef.y_strength.len())
            else {
                tools.cdef_skipped64 += 1;
                prev_saved = [false; 2];
                continue;
            };
            let y_lvl = cdef.y_strength[idx];
            let uv_lvl = if has_chroma { cdef.uv_strength[idx] } else { 0 };
            if y_lvl == 0 && uv_lvl == 0 {
                tools.cdef_skipped64 += 1;
                prev_saved = [false; 2];
                continue;
            }
            let y_pri_lvl = (i32::from(y_lvl) >> 2) << bitdepth_min_8;
            let mut y_sec_lvl = i32::from(y_lvl & 3);
            y_sec_lvl += i32::from(y_sec_lvl == 3);
            y_sec_lvl <<= bitdepth_min_8;
            let uv_pri_lvl = (i32::from(uv_lvl) >> 2) << bitdepth_min_8;
            let mut uv_sec_lvl = i32::from(uv_lvl & 3);
            uv_sec_lvl += i32::from(uv_sec_lvl == 3);
            uv_sec_lvl <<= bitdepth_min_8;

            let bx_end = ((sbx + 1) << 4).min(bw);
            // SB'nin 8×8 blokları için süzülme bayrakları (bit k = blok k).
            let mut nmask = 0u8;
            let n8 = (bx_end - (sbx << 4)) >> 1;
            let satir = noskip_satir.map(|r| r * state.noskip_stride + (sbx << 3));
            if let Some(row) = satir.and_then(|a| state.noskip.get(a..a + n8)) {
                for (k, &b) in row.iter().enumerate() {
                    nmask |= u8::from(b != 0) << k;
                }
            } else {
                for k in 0..n8 {
                    let ok = satir
                        .and_then(|a| state.noskip.get(a + k))
                        .copied()
                        .unwrap_or(0)
                        != 0;
                    nmask |= u8::from(ok) << k;
                }
            }
            // Yön + varyans (`cdef_apply_tmpl.c:210-212`) süper bloğun bütün
            // 8×8'leri için önceden: yön araması yalnız bloğun kendi 8×8
            // pikselini okur ve bir bloğu süzmek diğerlerininkini değiştirmez,
            // bu yüzden sonuç aynıdır. Bağımsız aramalar birbirinin gecikmesini
            // örter (süzgeç sonucu beklemez).
            let mut yonler = [(0u8, 0u32); 8];
            if y_pri_lvl != 0 || uv_pri_lvl != 0 {
                let mut b = sbx << 4;
                while b < bx_end {
                    if (nmask >> ((b - (sbx << 4)) >> 1)) & 1 != 0 {
                        let off = (plane_y(0, by) - row0[0]) * y_stride + plane_x(0, b) * bpp;
                        let res = crate::dsp::profil_olc!(
                            CdefDir,
                            dir_fn(&pic.data[0][off..], y_stride, bit_depth)
                        );
                        yonler[(b - (sbx << 4)) >> 1] = (res.dir, res.var);
                    }
                    b += 2;
                }
            }
            // 8 bpc 4:2:0 AVX512ICL: süzülen blokların tamamı `sb420` döngüsünde
            // (luma + iki kroma tek gövde, sağ yedek çekirdekten); kenar blokları
            // ve pencereleri yetmeyen bloklar aşağıdaki genel yoldan geçer.
            #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
            let sb_hizli = if BPP == 1
                && SSH == 1
                && SSV == 1
                && has_chroma
                && trace.is_none()
                && let Some(t) = paketli8
            {
                Some((
                    t,
                    cdef_sb::Sb420Par {
                        ys: y_stride,
                        uvs: uv_stride,
                        y_row: (plane_y(0, by) - row0[0]) * y_stride,
                        uv_row: (plane_y(1, by) - row0[1]) * uv_stride,
                        bw,
                        have_top,
                        have_bottom,
                        y_pri: y_pri_lvl as u8,
                        y_sec: y_sec_lvl as u8,
                        uv_pri: uv_pri_lvl as u8,
                        uv_sec: uv_sec_lvl as u8,
                        damping: damping as u8,
                        chroma: uv_lvl != 0,
                        dir_var: y_pri_lvl != 0 || uv_pri_lvl != 0,
                    },
                ))
            } else {
                None
            };
            // 8 bpc 4:4:4: üç düzlem de 8×8, aynı döngü (`sb444`).
            #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
            let sb_hizli444 = if BPP == 1
                && SSH == 0
                && SSV == 0
                && trace.is_none()
                && let Some(t) = paketli8
            {
                Some((
                    t,
                    cdef_sb::Sb420Par {
                        ys: y_stride,
                        uvs: uv_stride,
                        y_row: (plane_y(0, by) - row0[0]) * y_stride,
                        uv_row: (plane_y(1, by) - row0[1]) * uv_stride,
                        bw,
                        have_top,
                        have_bottom,
                        y_pri: y_pri_lvl as u8,
                        y_sec: y_sec_lvl as u8,
                        uv_pri: uv_pri_lvl as u8,
                        uv_sec: uv_sec_lvl as u8,
                        damping: damping as u8,
                        chroma: uv_lvl != 0,
                        dir_var: y_pri_lvl != 0 || uv_pri_lvl != 0,
                    },
                ))
            } else {
                None
            };
            // 8 bpc 4:2:2: luma 8×8 ve iki kroma 4×8, aynı döngü (`sb422`).
            #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
            let sb_hizli422 = if BPP == 1
                && SSH == 1
                && SSV == 0
                && has_chroma
                && trace.is_none()
                && let Some(t) = paketli8
            {
                Some((
                    t,
                    cdef_sb::Sb420Par {
                        ys: y_stride,
                        uvs: uv_stride,
                        y_row: (plane_y(0, by) - row0[0]) * y_stride,
                        uv_row: (plane_y(1, by) - row0[1]) * uv_stride,
                        bw,
                        have_top,
                        have_bottom,
                        y_pri: y_pri_lvl as u8,
                        y_sec: y_sec_lvl as u8,
                        uv_pri: uv_pri_lvl as u8,
                        uv_sec: uv_sec_lvl as u8,
                        damping: damping as u8,
                        chroma: uv_lvl != 0,
                        dir_var: y_pri_lvl != 0 || uv_pri_lvl != 0,
                    },
                ))
            } else {
                None
            };
            // 10/12 bpc 4:2:0 / tek renk: aynı döngü, paketli 16 bpc çekirdeklerle.
            #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
            let sb_hizli16 = if BPP == 2
                && ((SSH == 1 && SSV == 1 && has_chroma) || !has_chroma)
                && trace.is_none()
                && let Some(t) = paketli16
            {
                Some((
                    t,
                    cdef_sb::Sb16Par {
                        bit_depth,
                        ys: y_stride,
                        uvs: uv_stride,
                        y_row: (plane_y(0, by) - row0[0]) * y_stride,
                        uv_row: (plane_y(1, by) - row0[1]) * uv_stride,
                        bw,
                        have_top,
                        have_bottom,
                        y_pri: y_pri_lvl as u8,
                        y_sec: y_sec_lvl as u8,
                        uv_pri: uv_pri_lvl as u8,
                        uv_sec: uv_sec_lvl as u8,
                        damping: damping as u8,
                        chroma: has_chroma && uv_lvl != 0,
                        dir_var: y_pri_lvl != 0 || uv_pri_lvl != 0,
                    },
                ))
            } else {
                None
            };
            let mut bx = sbx << 4;
            while bx < bx_end {
                #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
                if let Some((t, par)) = &sb_hizli {
                    let mut durum = cdef_sb::Sb420Durum { bit, prev_saved };
                    let mut say = cdef_sb::Sb420Say::default();
                    bx = cdef_sb::sb420(
                        *t,
                        &mut pic.data,
                        &tops,
                        &mut lr_bak,
                        &mut durum,
                        par,
                        &mut say,
                        nmask,
                        &yonler,
                        bx,
                        bx_end,
                        sbx << 4,
                    );
                    bit = durum.bit;
                    prev_saved = durum.prev_saved;
                    // Sayaçlar çekirdekte skaler saklanır; derleyici bunları
                    // vektör yükleyip toplarsa yazma->yükleme iletimi bozulur
                    // (STLI), bu yüzden alanlar tek tek skaler okunur.
                    tools.cdef_luma_blocks += core::hint::black_box(say.luma);
                    tools.cdef_chroma_blocks += core::hint::black_box(say.chroma);
                    tools.cdef_adj_zero += core::hint::black_box(say.adj_zero);
                    tools.cdef_skipped8 += core::hint::black_box(say.skipped8);
                    tools.cdef_8x8_filtered += core::hint::black_box(say.filtered8);
                    for (h, v) in tools.cdef_dir_hist.iter_mut().zip(say.dir_hist) {
                        *h += core::hint::black_box(v);
                    }
                    if bx >= bx_end {
                        break;
                    }
                }
                #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
                if let Some((t, par)) = &sb_hizli444 {
                    let mut durum = cdef_sb::Sb420Durum { bit, prev_saved };
                    let mut say = cdef_sb::Sb420Say::default();
                    bx = cdef_sb::sb444(
                        *t,
                        &mut pic.data,
                        &tops,
                        &mut lr_bak,
                        &mut durum,
                        par,
                        &mut say,
                        nmask,
                        &yonler,
                        bx,
                        bx_end,
                        sbx << 4,
                    );
                    bit = durum.bit;
                    prev_saved = durum.prev_saved;
                    tools.cdef_luma_blocks += core::hint::black_box(say.luma);
                    tools.cdef_chroma_blocks += core::hint::black_box(say.chroma);
                    tools.cdef_adj_zero += core::hint::black_box(say.adj_zero);
                    tools.cdef_skipped8 += core::hint::black_box(say.skipped8);
                    tools.cdef_8x8_filtered += core::hint::black_box(say.filtered8);
                    for (h, v) in tools.cdef_dir_hist.iter_mut().zip(say.dir_hist) {
                        *h += core::hint::black_box(v);
                    }
                    if bx >= bx_end {
                        break;
                    }
                }
                #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
                if let Some((t, par)) = &sb_hizli422 {
                    let mut durum = cdef_sb::Sb420Durum { bit, prev_saved };
                    let mut say = cdef_sb::Sb420Say::default();
                    bx = cdef_sb::sb422(
                        *t,
                        &mut pic.data,
                        &tops,
                        &mut lr_bak,
                        &mut durum,
                        par,
                        &mut say,
                        nmask,
                        &yonler,
                        bx,
                        bx_end,
                        sbx << 4,
                    );
                    bit = durum.bit;
                    prev_saved = durum.prev_saved;
                    tools.cdef_luma_blocks += core::hint::black_box(say.luma);
                    tools.cdef_chroma_blocks += core::hint::black_box(say.chroma);
                    tools.cdef_adj_zero += core::hint::black_box(say.adj_zero);
                    tools.cdef_skipped8 += core::hint::black_box(say.skipped8);
                    tools.cdef_8x8_filtered += core::hint::black_box(say.filtered8);
                    tools.cdef_uv422_pri += core::hint::black_box(say.uv422_pri);
                    for (h, v) in tools.cdef_dir_hist.iter_mut().zip(say.dir_hist) {
                        *h += core::hint::black_box(v);
                    }
                    if bx >= bx_end {
                        break;
                    }
                }
                #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
                if let Some((t, par)) = &sb_hizli16 {
                    let mut durum = cdef_sb::Sb420Durum { bit, prev_saved };
                    let mut say = cdef_sb::Sb420Say::default();
                    bx = cdef_sb::sb16(
                        *t,
                        &mut pic.data,
                        &tops,
                        &mut lr_bak,
                        &mut durum,
                        par,
                        &mut say,
                        nmask,
                        &yonler,
                        bx,
                        bx_end,
                        sbx << 4,
                    );
                    bit = durum.bit;
                    prev_saved = durum.prev_saved;
                    tools.cdef_luma_blocks += core::hint::black_box(say.luma);
                    tools.cdef_chroma_blocks += core::hint::black_box(say.chroma);
                    tools.cdef_adj_zero += core::hint::black_box(say.adj_zero);
                    tools.cdef_skipped8 += core::hint::black_box(say.skipped8);
                    tools.cdef_8x8_filtered += core::hint::black_box(say.filtered8);
                    for (h, v) in tools.cdef_dir_hist.iter_mut().zip(say.dir_hist) {
                        *h += core::hint::black_box(v);
                    }
                    if bx >= bx_end {
                        break;
                    }
                }
                let have_left = bx > 0;
                let have_right = bx + 2 < bw;
                let noskip_ok = (nmask >> ((bx - (sbx << 4)) >> 1)) & 1 != 0;
                if !noskip_ok {
                    tools.cdef_skipped8 += 1;
                    prev_saved = [false; 2];
                    bx += 2;
                    continue;
                }

                let flag = [y_lvl != 0, has_chroma && uv_lvl != 0];
                // Sol iki sütun: önceki blok filtrelendiyse yedekten, değilse
                // canlıdan (`do_left` — `cdef_apply_tmpl.c:184-202`).
                if have_left {
                    for p in 0..n_planes {
                        let group = usize::from(p != 0);
                        let h = plane_h(p);
                        if !prev_saved[group] {
                            let stride = plane_stride(p);
                            let x0 = plane_x(p, bx) - 2;
                            let y0 = plane_y(p, by);
                            yedekle_2sutun(
                                &mut lr_bak[bit][p],
                                pic.data[p],
                                (y0 - row0[p]) * stride + x0 * bpp,
                                stride,
                                h,
                                bpp,
                            );
                        }
                    }
                }

                // Sağ iki sütun: filtre öncesi canlı değerlerden yedekle
                // (`backup2x8`, `lr_bak[!bit]` — `cdef_apply_tmpl.c:203-207`).
                let mut new_saved = [false; 2];
                if have_right {
                    for p in 0..n_planes {
                        let group = usize::from(p != 0);
                        if !flag[group] {
                            continue;
                        }
                        let stride = plane_stride(p);
                        let x0 = plane_x(p, bx) + plane_w(p) - 2;
                        let y0 = plane_y(p, by);
                        yedekle_2sutun(
                            &mut lr_bak[bit ^ 1][p],
                            pic.data[p],
                            (y0 - row0[p]) * stride + x0 * bpp,
                            stride,
                            plane_h(p),
                            bpp,
                        );
                        new_saved[group] = true;
                    }
                }
                // Yön + varyans yalnız luma ya da kroma birincil gücü sıfırdan
                // farklıysa vardır (yukarıda önceden hesaplandı).
                let mut dir = 0u8;
                let mut variance = 0u32;
                if y_pri_lvl != 0 || uv_pri_lvl != 0 {
                    (dir, variance) = yonler[(bx - (sbx << 4)) >> 1];
                    tools.cdef_dir_hist[usize::from(dir & 7)] += 1;
                    if let Some(t) = trace
                        && t.on(frame_no, 0)
                    {
                        crate::trace_eprintln!(
                            "D {frame_no} {dir} {variance} {} {}",
                            plane_x(0, bx),
                            plane_y(0, by)
                        );
                    }
                }

                let mut edges = band_edges;
                if have_left {
                    edges = edges.union(CdefEdgeFlags::HAVE_LEFT);
                }
                if have_right {
                    edges = edges.union(CdefEdgeFlags::HAVE_RIGHT);
                }

                let mut any = false;
                // --- luma (`fb[0]`) -------------------------------------
                if y_pri_lvl != 0 {
                    let adj = adjust_strength(y_pri_lvl, variance);
                    if adj != 0 || y_sec_lvl != 0 {
                        filter_plane(
                            pic,
                            fb_y,
                            paketli8,
                            0,
                            bpp,
                            bit_depth,
                            y_stride,
                            plane_x(0, bx),
                            plane_y(0, by),
                            CdefBlockSize::W8H8,
                            adj as u8,
                            y_sec_lvl as u8,
                            dir,
                            damping as u8,
                            edges,
                            &lr_bak[bit][0],
                            &top_cur[0],
                            &mut bot[0],
                            have_left,
                            have_top,
                            have_bottom,
                            trace,
                            frame_no,
                        );
                        tools.cdef_luma_blocks += 1;
                        any = true;
                    } else {
                        tools.cdef_adj_zero += 1;
                    }
                } else if y_sec_lvl != 0 {
                    filter_plane(
                        pic,
                        fb_y,
                        paketli8,
                        0,
                        bpp,
                        bit_depth,
                        y_stride,
                        plane_x(0, bx),
                        plane_y(0, by),
                        CdefBlockSize::W8H8,
                        0,
                        y_sec_lvl as u8,
                        0,
                        damping as u8,
                        edges,
                        &lr_bak[bit][0],
                        &top_cur[0],
                        &mut bot[0],
                        have_left,
                        have_top,
                        have_bottom,
                        trace,
                        frame_no,
                    );
                    tools.cdef_luma_blocks += 1;
                    any = true;
                }

                // --- kroma (`fb[uv_idx]`, damping − 1) -----------------
                if has_chroma && uv_lvl != 0 {
                    let uvdir = if uv_pri_lvl != 0 {
                        uv_dir[usize::from(dir & 7)]
                    } else {
                        0
                    };
                    if uv_pri_lvl != 0 && chroma == ChromaFormat::C422 {
                        tools.cdef_uv422_pri += 1;
                    }
                    for p in 1..3 {
                        filter_plane(
                            pic,
                            fb_uv,
                            paketli8,
                            p,
                            bpp,
                            bit_depth,
                            uv_stride,
                            plane_x(p, bx),
                            plane_y(p, by),
                            uv_size,
                            uv_pri_lvl as u8,
                            uv_sec_lvl as u8,
                            uvdir,
                            (damping - 1) as u8,
                            edges,
                            &lr_bak[bit][p],
                            &top_cur[p],
                            &mut bot[p],
                            have_left,
                            have_top,
                            have_bottom,
                            trace,
                            frame_no,
                        );
                        tools.cdef_chroma_blocks += 1;
                        any = true;
                    }
                }
                if any {
                    tools.cdef_8x8_filtered += 1;
                }

                prev_saved = new_saved;
                bit ^= 1;
                bx += 2;
            }
        }

        core::mem::swap(&mut top_cur, &mut top_next);
    }
    Ok(SiraliDurum {
        top_cur,
        top_next,
        bot,
        lr_bak,
        bit,
    })
}

/// `fb` çağrısı; 8 bpc AVX512ICL'de paketli çekirdeğe doğrudan
/// (bkz. [`filter_block_inplace`]).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn fb_cagir(
    fb: CdefFilterFn,
    paketli8: Option<crate::dsp::CdefSbToken>,
    dst: &mut [u8],
    stride: usize,
    left: &[u8],
    top: &[u8],
    bottom: &[u8],
    params: CdefFilterParams,
) {
    #[cfg(target_arch = "x86_64")]
    if let Some(t) = paketli8 {
        return crate::dsp::x86::cdef_avx512::suz_dogrudan(
            t, dst, stride, left, top, bottom, params,
        );
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = paketli8;
    fb(dst, stride, left, top, bottom, params);
}

/// Dilim sonundaki sağ-alt köşe bloğunda (`dst_slice.len() < (h - 1) * stride + (w + 2) * bpp`)
/// CDEF SIMD sözleşmesini bozmadan küçük yığın tamponu üzerinden filtreler;
/// diğer tüm bloklarda doğrudan `fb(dst_slice, stride, ...)` çağırır (`5.C.1`).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn filter_block_inplace(
    fb: CdefFilterFn,
    paketli8: Option<crate::dsp::CdefSbToken>,
    dst_slice: &mut [u8],
    stride: usize,
    left_s: &[u8],
    top_s: &[u8],
    bot_s: &[u8],
    have_top: bool,
    have_bottom: bool,
    bpp: usize,
    params: CdefFilterParams,
) {
    let w = params.size.w();
    let h = params.size.h();
    let need = (h - 1) * stride + (w + 2) * bpp;
    if dst_slice.len() >= need {
        // 8 bpc AVX512ICL: paketli çekirdeğe doğrudan (işlev işaretçisi ve
        // sözleşme katmanı yok; bkz. `cdef_avx512::suz_dogrudan`).
        #[cfg(target_arch = "x86_64")]
        if let Some(t) = paketli8 {
            crate::dsp::profil_olc!(
                CdefFb,
                crate::dsp::x86::cdef_avx512::suz_dogrudan(
                    t, dst_slice, stride, left_s, top_s, bot_s, params
                )
            );
            return;
        }
        #[cfg(not(target_arch = "x86_64"))]
        let _ = paketli8;
        crate::dsp::profil_olc!(CdefFb, fb(dst_slice, stride, left_s, top_s, bot_s, params));
        return;
    }
    filter_block_corner(
        fb,
        dst_slice,
        stride,
        left_s,
        top_s,
        bot_s,
        have_top,
        have_bottom,
        bpp,
        params,
    );
}

/// Dilim sonu köşe bloğu: küçük yığın tamponu üzerinden süzer (seyrek yol,
/// satır dışı tutulur).
#[inline(never)]
#[cold]
#[allow(clippy::too_many_arguments)]
fn filter_block_corner(
    fb: CdefFilterFn,
    dst_slice: &mut [u8],
    stride: usize,
    left_s: &[u8],
    top_s: &[u8],
    bot_s: &[u8],
    have_top: bool,
    have_bottom: bool,
    bpp: usize,
    params: CdefFilterParams,
) {
    let w = params.size.w();
    let h = params.size.h();
    const C_STRIDE: usize = 32;
    let row_bytes = w * bpp;
    let ctx_bytes = (w + 2) * bpp;
    let mut corner_dst = [0u8; 8 * C_STRIDE + 4];
    let mut corner_top = [0u8; 2 * C_STRIDE + 4];
    let mut corner_bot = [0u8; 2 * C_STRIDE + 4];
    for r in 0..h {
        let so = r * stride;
        let dof = r * C_STRIDE;
        corner_dst[dof..dof + row_bytes].copy_from_slice(&dst_slice[so..so + row_bytes]);
    }
    if have_top {
        for r in 0..2 {
            let so = r * stride;
            let dof = r * C_STRIDE;
            let avail = top_s.len().saturating_sub(so).min(ctx_bytes);
            corner_top[dof..dof + avail].copy_from_slice(&top_s[so..so + avail]);
        }
    }
    if have_bottom {
        for r in 0..2 {
            let so = r * stride;
            let dof = r * C_STRIDE;
            let avail = bot_s.len().saturating_sub(so).min(ctx_bytes);
            corner_bot[dof..dof + avail].copy_from_slice(&bot_s[so..so + avail]);
        }
    }
    crate::dsp::profil_olc!(
        CdefFb,
        fb(
            &mut corner_dst,
            C_STRIDE,
            left_s,
            if have_top { &corner_top } else { &[] },
            if have_bottom { &corner_bot } else { &[] },
            params,
        )
    );
    for r in 0..h {
        let so = r * C_STRIDE;
        let dof = r * stride;
        dst_slice[dof..dof + row_bytes].copy_from_slice(&corner_dst[so..so + row_bytes]);
    }
}

/// 8-satırlık CDEF bantlarını `pic.data` üzerinde doğrudan yerinde (`in-place`)
/// ve sıfır-kopya `split_at_mut` şeritleriyle paralel süzer (`5.C.1`).
///
/// Yalnızca şerit sınırlarındaki 2+2 komşu satır (`~2 MiB`) önceden yedeklenir;
/// tam kare kopyası (`~99 MiB`) ve seri geri birleştirme tamamen ortadan kalkar.
#[cfg(all(feature = "std", not(target_arch = "wasm32")))]
// Satır dışı: `apply` içine açılınca (apply_sirali gövdelerinin satır içi açılmasından sonra
// devasa bir çerçeve) işçi kapanışı vq002_t8'de ~%35 daha çok örnek topluyor (kare başına
// ~0,35 ms duvar); ayrı çerçevede kapanış eski hızına döner.
#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn apply_parallel_inplace(
    pic: &mut PicBuf,
    cdef: &crate::bitstream::frame_header::CdefParams,
    chroma: ChromaFormat,
    bit_depth: CdefBitDepth,
    bpp: usize,
    bitdepth_min_8: u32,
    damping: u32,
    has_chroma: bool,
    ss_hor: usize,
    ss_ver: usize,
    uv_size: CdefBlockSize,
    uv_dir: &'static [u8; 8],
    dir_fn: crate::dsp::cdef::CdefDirFn,
    fb_y: CdefFilterFn,
    fb_uv: CdefFilterFn,
    paketli8: Option<crate::dsp::CdefSbToken>,
    bw: usize,
    bh: usize,
    n_planes: usize,
    y_stride: usize,
    uv_stride: usize,
    n_bands: usize,
    state: &CdefState,
    tools: &mut ToolCounts,
    butce: &crate::frame::butce::Butce,
    pool: &crate::thread::WorkerPool,
) -> crate::error::Result<()> {
    use crate::frame::butce::dolu_vec;

    let guard = pool.acquire_scope_workers(pool.n_threads().saturating_sub(1));
    let total_threads = guard.total_threads();
    if total_threads <= 1 {
        drop(guard);
        return apply_parallel_bands(
            pic,
            cdef,
            chroma,
            bit_depth,
            bpp,
            bitdepth_min_8,
            damping,
            has_chroma,
            ss_hor,
            ss_ver,
            uv_size,
            uv_dir,
            dir_fn,
            fb_y,
            fb_uv,
            paketli8,
            bw,
            bh,
            n_planes,
            y_stride,
            uv_stride,
            n_bands,
            state,
            tools,
            butce,
            pool,
        );
    }

    let n_chunks = (total_threads * 2).clamp(2, n_bands);
    let prefix = 2 * bpp;
    let plane_stride = |p: usize| if p == 0 { y_stride } else { uv_stride };
    let plane_h = |p: usize| if p == 0 { 8usize } else { 8usize >> ss_ver };
    let plane_y = |p: usize, by4: usize| {
        if p == 0 { by4 * 4 } else { (by4 * 4) >> ss_ver }
    };

    // Düzlem dilim uzunluklarını doğrula.
    for p in 0..n_planes {
        let need_bytes = n_bands * plane_h(p) * plane_stride(p);
        if pic.data[p].len() < need_bytes {
            drop(guard);
            return apply_parallel_bands(
                pic,
                cdef,
                chroma,
                bit_depth,
                bpp,
                bitdepth_min_8,
                damping,
                has_chroma,
                ss_hor,
                ss_ver,
                uv_size,
                uv_dir,
                dir_fn,
                fb_y,
                fb_uv,
                paketli8,
                bw,
                bh,
                n_planes,
                y_stride,
                uv_stride,
                n_bands,
                state,
                tools,
                butce,
                pool,
            );
        }
    }

    struct CdefTempBudgetGuard<'a> {
        butce: &'a crate::frame::butce::Butce,
        bytes: usize,
    }
    impl Drop for CdefTempBudgetGuard<'_> {
        fn drop(&mut self) {
            if self.bytes > 0 {
                self.butce.birak(self.bytes);
            }
        }
    }

    struct InplaceChunk<'a> {
        band_start: usize,
        band_end: usize,
        dst: [&'a mut [u8]; 3],
        seam_top: [&'a [u8]; 3],
        seam_bot: [&'a [u8]; 3],
    }

    // 1. Paralel yerinde yazma başlamadan önce şerit sınırlarının 2 üst + 2 alt
    // filtre öncesi satırlarını kaydet (kalıcı thread'de yaşar ve düşer; scoped
    // işçilerde 0 alloc / 0 free).
    let mut actual_chunks = 0usize;
    let mut seam_bytes = 0usize;
    for c in 0..n_chunks {
        let band_start = (c * n_bands) / n_chunks;
        let band_end = ((c + 1) * n_bands) / n_chunks;
        if band_start >= band_end {
            continue;
        }
        actual_chunks += 1;
        let by0 = band_start * 2;
        let by1 = band_end * 2;
        if by0 > 0 {
            for p in 0..n_planes {
                seam_bytes = seam_bytes.saturating_add(prefix + 2 * plane_stride(p));
            }
        }
        if by1 < bh {
            for p in 0..n_planes {
                seam_bytes = seam_bytes.saturating_add(prefix + 2 * plane_stride(p));
            }
        }
    }
    let n_workers = total_threads.min(actual_chunks).max(1);
    let one_worker_buf_bytes = 3 * ((prefix + 2 * y_stride) + 2 * (prefix + 2 * uv_stride));
    let vec_meta_bytes = actual_chunks.saturating_mul(
        core::mem::size_of::<(usize, usize)>()
            + 2 * core::mem::size_of::<[Vec<u8>; 3]>()
            + core::mem::size_of::<InplaceChunk<'_>>(),
    );
    // Tüm `n_workers` işçinin 9'ar satır tamponunu, şerit dikiş yedeklerini ve görev vektörlerini deftere işle.
    let extra_cdef_bytes = seam_bytes
        .saturating_add(n_workers.saturating_mul(one_worker_buf_bytes))
        .saturating_add(vec_meta_bytes);
    butce.ayir(extra_cdef_bytes)?;
    let _cdef_budget_guard = CdefTempBudgetGuard {
        butce,
        bytes: extra_cdef_bytes,
    };

    let mut ranges: Vec<(usize, usize)> = Vec::new();
    ranges
        .try_reserve_exact(actual_chunks)
        .map_err(|_| crate::error::Error::AllocationFailed {
            requested: actual_chunks * core::mem::size_of::<(usize, usize)>(),
        })?;
    for c in 0..n_chunks {
        let band_start = (c * n_bands) / n_chunks;
        let band_end = ((c + 1) * n_bands) / n_chunks;
        if band_start >= band_end {
            continue;
        }
        ranges.push((band_start, band_end));
    }

    let mut seam_tops: Vec<[Vec<u8>; 3]> = Vec::new();
    seam_tops.try_reserve_exact(actual_chunks).map_err(|_| {
        crate::error::Error::AllocationFailed {
            requested: actual_chunks * core::mem::size_of::<[Vec<u8>; 3]>(),
        }
    })?;
    let mut seam_bots: Vec<[Vec<u8>; 3]> = Vec::new();
    seam_bots.try_reserve_exact(actual_chunks).map_err(|_| {
        crate::error::Error::AllocationFailed {
            requested: actual_chunks * core::mem::size_of::<[Vec<u8>; 3]>(),
        }
    })?;
    for &(band_start, band_end) in &ranges {
        let by0 = band_start * 2;
        let by1 = band_end * 2;
        let mut st = [Vec::new(), Vec::new(), Vec::new()];
        let mut sb = [Vec::new(), Vec::new(), Vec::new()];
        if by0 > 0 {
            for p in 0..n_planes {
                let stride = plane_stride(p);
                let y0 = plane_y(p, by0);
                let mut buf = dolu_vec(prefix + 2 * stride, 0u8)?;
                let src = &pic.data[p];
                for r in 0..2 {
                    let so = (y0 - 2 + r) * stride;
                    let dof = prefix + r * stride;
                    buf[dof..dof + stride].copy_from_slice(&src[so..so + stride]);
                }
                st[p] = buf;
            }
        }
        if by1 < bh {
            for p in 0..n_planes {
                let stride = plane_stride(p);
                let y1 = plane_y(p, by1);
                let mut buf = dolu_vec(prefix + 2 * stride, 0u8)?;
                let src = &pic.data[p];
                for r in 0..2 {
                    let so = (y1 + r) * stride;
                    let dof = prefix + r * stride;
                    buf[dof..dof + stride].copy_from_slice(&src[so..so + stride]);
                }
                sb[p] = buf;
            }
        }
        seam_tops.push(st);
        seam_bots.push(sb);
    }

    // 2. `pic.data[0..3]` düzlemlerini `split_at_mut` ile ayrık şeritlere böl.
    let [y_plane, u_plane, v_plane] = &mut pic.data;
    let mut rem_y = y_plane.as_mut_slice();
    let mut rem_u = u_plane.as_mut_slice();
    let mut rem_v = v_plane.as_mut_slice();

    let mut chunks: Vec<InplaceChunk<'_>> = Vec::new();
    chunks
        .try_reserve_exact(actual_chunks)
        .map_err(|_| crate::error::Error::AllocationFailed {
            requested: actual_chunks * core::mem::size_of::<InplaceChunk<'_>>(),
        })?;
    for (ci, ((band_start, band_end), (st, sb))) in ranges
        .into_iter()
        .zip(seam_tops.iter().zip(seam_bots.iter()))
        .enumerate()
    {
        let chunk_bands = band_end - band_start;
        let is_last = ci + 1 == actual_chunks;
        let y_bytes = if is_last {
            rem_y.len()
        } else {
            chunk_bands * 8 * y_stride
        };
        let (dy, ry) = rem_y.split_at_mut(y_bytes);
        rem_y = ry;
        let (du, dv) = if has_chroma {
            let uv_bytes = if is_last {
                rem_u.len()
            } else {
                chunk_bands * (8 >> ss_ver) * uv_stride
            };
            let (bu, ru) = rem_u.split_at_mut(uv_bytes);
            rem_u = ru;
            let (bv, rv) = rem_v.split_at_mut(if is_last { rem_v.len() } else { uv_bytes });
            rem_v = rv;
            (bu, bv)
        } else {
            (&mut [][..], &mut [][..])
        };
        chunks.push(InplaceChunk {
            band_start,
            band_end,
            dst: [dy, du, dv],
            seam_top: [st[0].as_slice(), st[1].as_slice(), st[2].as_slice()],
            seam_bot: [sb[0].as_slice(), sb[1].as_slice(), sb[2].as_slice()],
        });
    }

    let noskip = state.noskip.as_slice();
    let idx64 = state.idx64.as_slice();
    let sb64w = state.sb64w;
    let noskip_stride = state.noskip_stride;
    let cdef_hdr = *cdef;

    // İşçi başına geçici satır tamponlarını çağıran (kalıcı) iş parçacığında
    // önceden ayır: scoped işçiler `0 alloc / 0 free` çalıştığından yeni
    // glibc malloc arenası açılmaz (RSS kararlılığı).
    struct WorkerScratchBufs {
        top_cur: [Vec<u8>; 3],
        top_next: [Vec<u8>; 3],
        bot_buf: [Vec<u8>; 3],
        tools: ToolCounts,
    }
    let n_workers = total_threads.min(actual_chunks).max(1);
    let mut worker_bufs: Vec<WorkerScratchBufs> = Vec::new();
    worker_bufs.try_reserve_exact(n_workers).map_err(|_| {
        crate::error::Error::AllocationFailed {
            requested: n_workers * core::mem::size_of::<WorkerScratchBufs>(),
        }
    })?;
    for _ in 0..n_workers {
        worker_bufs.push(WorkerScratchBufs {
            top_cur: [
                dolu_vec(prefix + 2 * y_stride, 0u8)?,
                dolu_vec(prefix + 2 * uv_stride, 0u8)?,
                dolu_vec(prefix + 2 * uv_stride, 0u8)?,
            ],
            top_next: [
                dolu_vec(prefix + 2 * y_stride, 0u8)?,
                dolu_vec(prefix + 2 * uv_stride, 0u8)?,
                dolu_vec(prefix + 2 * uv_stride, 0u8)?,
            ],
            bot_buf: [
                dolu_vec(prefix + 2 * y_stride, 0u8)?,
                dolu_vec(prefix + 2 * uv_stride, 0u8)?,
                dolu_vec(prefix + 2 * uv_stride, 0u8)?,
            ],
            tools: ToolCounts::default(),
        });
    }

    let queue = crate::sync::Mutex::new(chunks);

    let run_worker = |wb: &mut WorkerScratchBufs| {
        let local_tools = &mut wb.tools;
        let top_cur = &mut wb.top_cur;
        let top_next = &mut wb.top_next;
        let bot_buf = &mut wb.bot_buf;
        let mut left_bak = [[0u8; 32]; 3];
        let mut right_save = [[0u8; 32]; 3];

        loop {
            let Some(chunk) = queue.lock().pop() else {
                break;
            };
            // İlk bandın üst iki satırı: chunk başlangıç dikiş yedeğinden yükle.
            if chunk.band_start > 0 {
                for p in 0..n_planes {
                    top_cur[p].copy_from_slice(chunk.seam_top[p]);
                }
            }

            for band in chunk.band_start..chunk.band_end {
                let local_band = band - chunk.band_start;
                let band_y_off = [
                    local_band * 8 * y_stride,
                    local_band * (8 >> ss_ver) * uv_stride,
                    local_band * (8 >> ss_ver) * uv_stride,
                ];
                let by = band * 2;
                let have_top = by > 0;
                let have_bottom = by + 2 < bh;
                let is_last_in_chunk = band + 1 == chunk.band_end;

                // Sonraki bant için bu bandın filtre öncesi son iki satırını yedekle;
                // alt iki satır chunk içindeyse canlıdan, son bantta ise dikiş yedeğinden al.
                for p in 0..n_planes {
                    let stride = if p == 0 { y_stride } else { uv_stride };
                    let h = if p == 0 { 8usize } else { 8usize >> ss_ver };
                    if !is_last_in_chunk {
                        let base = band_y_off[p];
                        for r in 0..2 {
                            let so = base + (h - 2 + r) * stride;
                            let dof = prefix + r * stride;
                            top_next[p][dof..dof + stride]
                                .copy_from_slice(&chunk.dst[p][so..so + stride]);
                        }
                        if have_bottom {
                            for r in 0..2 {
                                let so = base + (h + r) * stride;
                                let dof = prefix + r * stride;
                                bot_buf[p][dof..dof + stride]
                                    .copy_from_slice(&chunk.dst[p][so..so + stride]);
                            }
                        }
                    } else if have_bottom {
                        bot_buf[p].copy_from_slice(chunk.seam_bot[p]);
                    }
                }

                let mut band_edges = CdefEdgeFlags::NONE;
                if have_top {
                    band_edges = band_edges.union(CdefEdgeFlags::HAVE_TOP);
                }
                if have_bottom {
                    band_edges = band_edges.union(CdefEdgeFlags::HAVE_BOTTOM);
                }

                let sb64y = by >> 4;
                let mut prev_saved = [false; 2];
                for sbx in 0..sb64w {
                    let row = sb64y * sb64w + sbx;
                    let idx_raw = idx64.get(row).copied().unwrap_or(-1);
                    let Some(idx) = usize::try_from(idx_raw)
                        .ok()
                        .filter(|&i| i < cdef_hdr.y_strength.len())
                    else {
                        local_tools.cdef_skipped64 += 1;
                        prev_saved = [false; 2];
                        continue;
                    };
                    let y_lvl = cdef_hdr.y_strength[idx];
                    let uv_lvl = if has_chroma {
                        cdef_hdr.uv_strength[idx]
                    } else {
                        0
                    };
                    if y_lvl == 0 && uv_lvl == 0 {
                        local_tools.cdef_skipped64 += 1;
                        prev_saved = [false; 2];
                        continue;
                    }
                    let y_pri_lvl = (i32::from(y_lvl) >> 2) << bitdepth_min_8;
                    let mut y_sec_lvl = i32::from(y_lvl & 3);
                    y_sec_lvl += i32::from(y_sec_lvl == 3);
                    y_sec_lvl <<= bitdepth_min_8;
                    let uv_pri_lvl = (i32::from(uv_lvl) >> 2) << bitdepth_min_8;
                    let mut uv_sec_lvl = i32::from(uv_lvl & 3);
                    uv_sec_lvl += i32::from(uv_sec_lvl == 3);
                    uv_sec_lvl <<= bitdepth_min_8;

                    let bx_end = ((sbx + 1) << 4).min(bw);
                    let noskip_at = |bx: usize| {
                        noskip
                            .get((by >> 1) * noskip_stride + (bx >> 1))
                            .copied()
                            .unwrap_or(0)
                            != 0
                    };
                    // Yönler süper blok başına önceden (bkz. sıralı yol).
                    let mut yonler = [(0u8, 0u32); 8];
                    if y_pri_lvl != 0 || uv_pri_lvl != 0 {
                        let mut b = sbx << 4;
                        while b < bx_end {
                            if noskip_at(b) {
                                let off = band_y_off[0] + (b * 4) * bpp;
                                let res = crate::dsp::profil_olc!(
                                    CdefDir,
                                    dir_fn(&chunk.dst[0][off..], y_stride, bit_depth)
                                );
                                yonler[(b - (sbx << 4)) >> 1] = (res.dir, res.var);
                            }
                            b += 2;
                        }
                    }
                    let mut bx = sbx << 4;
                    while bx < bx_end {
                        let have_left = bx > 0;
                        let have_right = bx + 2 < bw;
                        let noskip_ok = noskip_at(bx);
                        if !noskip_ok {
                            local_tools.cdef_skipped8 += 1;
                            prev_saved = [false; 2];
                            bx += 2;
                            continue;
                        }

                        let flag = [y_lvl != 0, has_chroma && uv_lvl != 0];
                        if have_left {
                            for p in 0..n_planes {
                                let group = usize::from(p != 0);
                                let h = if p == 0 { 8usize } else { 8usize >> ss_ver };
                                if prev_saved[group] {
                                    left_bak[p] = right_save[p];
                                } else {
                                    let stride = if p == 0 { y_stride } else { uv_stride };
                                    let x0 = (if p == 0 { bx * 4 } else { (bx * 4) >> ss_hor }) - 2;
                                    for r in 0..h {
                                        let so = band_y_off[p] + r * stride + x0 * bpp;
                                        let dof = r * 2 * bpp;
                                        copy_2px(&mut left_bak[p][dof..], &chunk.dst[p][so..], bpp);
                                    }
                                }
                            }
                        }

                        let mut new_saved = [false; 2];
                        if have_right {
                            for p in 0..n_planes {
                                let group = usize::from(p != 0);
                                if !flag[group] {
                                    continue;
                                }
                                let stride = if p == 0 { y_stride } else { uv_stride };
                                let x0 = (if p == 0 { bx * 4 } else { (bx * 4) >> ss_hor })
                                    + (if p == 0 { 8usize } else { 8usize >> ss_hor })
                                    - 2;
                                let h = if p == 0 { 8usize } else { 8usize >> ss_ver };
                                for r in 0..h {
                                    let so = band_y_off[p] + r * stride + x0 * bpp;
                                    let dof = r * 2 * bpp;
                                    copy_2px(&mut right_save[p][dof..], &chunk.dst[p][so..], bpp);
                                }
                                new_saved[group] = true;
                            }
                        }

                        let mut dir = 0u8;
                        let mut variance = 0u32;
                        if y_pri_lvl != 0 || uv_pri_lvl != 0 {
                            (dir, variance) = yonler[(bx - (sbx << 4)) >> 1];
                            local_tools.cdef_dir_hist[usize::from(dir & 7)] += 1;
                        }

                        let mut edges = band_edges;
                        if have_left {
                            edges = edges.union(CdefEdgeFlags::HAVE_LEFT);
                        }
                        if have_right {
                            edges = edges.union(CdefEdgeFlags::HAVE_RIGHT);
                        }

                        let mut any = false;
                        let x_y = bx * 4;
                        if y_pri_lvl != 0 {
                            let adj = adjust_strength(y_pri_lvl, variance);
                            if adj != 0 || y_sec_lvl != 0 {
                                let left_s = if have_left {
                                    &left_bak[0][..8 * 2 * bpp]
                                } else {
                                    &[]
                                };
                                let top_s = if have_top {
                                    &top_cur[0][x_y * bpp..]
                                } else {
                                    &[]
                                };
                                let bot_s = if have_bottom {
                                    &bot_buf[0][x_y * bpp..]
                                } else {
                                    &[]
                                };
                                let params = CdefFilterParams {
                                    bit_depth,
                                    size: CdefBlockSize::W8H8,
                                    pri_strength: adj as u8,
                                    sec_strength: y_sec_lvl as u8,
                                    dir: dir & 7,
                                    damping: damping as u8,
                                    edges,
                                };
                                filter_block_inplace(
                                    fb_y,
                                    paketli8,
                                    &mut chunk.dst[0][band_y_off[0] + x_y * bpp..],
                                    y_stride,
                                    left_s,
                                    top_s,
                                    bot_s,
                                    have_top,
                                    have_bottom,
                                    bpp,
                                    params,
                                );
                                local_tools.cdef_luma_blocks += 1;
                                any = true;
                            } else {
                                local_tools.cdef_adj_zero += 1;
                            }
                        } else if y_sec_lvl != 0 {
                            let left_s = if have_left {
                                &left_bak[0][..8 * 2 * bpp]
                            } else {
                                &[]
                            };
                            let top_s = if have_top {
                                &top_cur[0][x_y * bpp..]
                            } else {
                                &[]
                            };
                            let bot_s = if have_bottom {
                                &bot_buf[0][x_y * bpp..]
                            } else {
                                &[]
                            };
                            let params = CdefFilterParams {
                                bit_depth,
                                size: CdefBlockSize::W8H8,
                                pri_strength: 0,
                                sec_strength: y_sec_lvl as u8,
                                dir: 0,
                                damping: damping as u8,
                                edges,
                            };
                            filter_block_inplace(
                                fb_y,
                                paketli8,
                                &mut chunk.dst[0][band_y_off[0] + x_y * bpp..],
                                y_stride,
                                left_s,
                                top_s,
                                bot_s,
                                have_top,
                                have_bottom,
                                bpp,
                                params,
                            );
                            local_tools.cdef_luma_blocks += 1;
                            any = true;
                        }

                        if has_chroma && uv_lvl != 0 {
                            let uvdir = if uv_pri_lvl != 0 {
                                uv_dir[usize::from(dir & 7)]
                            } else {
                                0
                            };
                            if uv_pri_lvl != 0 && chroma == ChromaFormat::C422 {
                                local_tools.cdef_uv422_pri += 1;
                            }
                            let x_uv = (bx * 4) >> ss_hor;
                            let h_uv = uv_size.h();
                            for p in 1..3 {
                                let left_s = if have_left {
                                    &left_bak[p][..h_uv * 2 * bpp]
                                } else {
                                    &[]
                                };
                                let top_s = if have_top {
                                    &top_cur[p][x_uv * bpp..]
                                } else {
                                    &[]
                                };
                                let bot_s = if have_bottom {
                                    &bot_buf[p][x_uv * bpp..]
                                } else {
                                    &[]
                                };
                                let params = CdefFilterParams {
                                    bit_depth,
                                    size: uv_size,
                                    pri_strength: uv_pri_lvl as u8,
                                    sec_strength: uv_sec_lvl as u8,
                                    dir: uvdir & 7,
                                    damping: (damping - 1) as u8,
                                    edges,
                                };
                                filter_block_inplace(
                                    fb_uv,
                                    paketli8,
                                    &mut chunk.dst[p][band_y_off[p] + x_uv * bpp..],
                                    uv_stride,
                                    left_s,
                                    top_s,
                                    bot_s,
                                    have_top,
                                    have_bottom,
                                    bpp,
                                    params,
                                );
                                local_tools.cdef_chroma_blocks += 1;
                                any = true;
                            }
                        }
                        if any {
                            local_tools.cdef_8x8_filtered += 1;
                        }
                        prev_saved = new_saved;
                        bx += 2;
                    }
                }
                if !is_last_in_chunk {
                    core::mem::swap(top_cur, top_next);
                }
            }
        }
    };

    let mut scope_failed = false;
    if let Some((first_wb, rest_wbs)) = worker_bufs.split_first_mut() {
        scope_failed = pool.scoped_run_each(first_wb, rest_wbs, &run_worker);
    }
    drop(queue);
    drop(guard);
    if scope_failed {
        return Err(crate::error::Error::InvalidState(
            "paralel işçi görevi panikledi",
        ));
    }

    for wb in &worker_bufs {
        tools.cdef_skipped64 += wb.tools.cdef_skipped64;
        tools.cdef_skipped8 += wb.tools.cdef_skipped8;
        tools.cdef_8x8_filtered += wb.tools.cdef_8x8_filtered;
        tools.cdef_luma_blocks += wb.tools.cdef_luma_blocks;
        tools.cdef_chroma_blocks += wb.tools.cdef_chroma_blocks;
        tools.cdef_adj_zero += wb.tools.cdef_adj_zero;
        tools.cdef_uv422_pri += wb.tools.cdef_uv422_pri;
        for d in 0..8 {
            tools.cdef_dir_hist[d] += wb.tools.cdef_dir_hist[d];
        }
    }
    Ok(())
}

/// 8-satırlık CDEF bantlarını `WorkerPool` üzerinde paralel süzüp
/// deterministik bant sırasıyla `pic.data` ve `tools` içine birleştirir.
fn apply_parallel_bands(
    pic: &mut PicBuf,
    cdef: &crate::bitstream::frame_header::CdefParams,
    chroma: ChromaFormat,
    bit_depth: CdefBitDepth,
    bpp: usize,
    bitdepth_min_8: u32,
    damping: u32,
    has_chroma: bool,
    ss_hor: usize,
    ss_ver: usize,
    uv_size: CdefBlockSize,
    uv_dir: &'static [u8; 8],
    dir_fn: crate::dsp::cdef::CdefDirFn,
    fb_y: CdefFilterFn,
    fb_uv: CdefFilterFn,
    paketli8: Option<crate::dsp::CdefSbToken>,
    bw: usize,
    bh: usize,
    n_planes: usize,
    y_stride: usize,
    uv_stride: usize,
    n_bands: usize,
    state: &CdefState,
    tools: &mut ToolCounts,
    butce: &crate::frame::butce::Butce,
    pool: &crate::thread::WorkerPool,
) -> crate::error::Result<()> {
    use crate::frame::butce::{dolu_vec, kopya_vec};
    use alloc::sync::Arc;

    struct BandChunk {
        band_start: usize,
        band_end: usize,
        dst: [Vec<u8>; 3],
        tools: ToolCounts,
    }

    struct CdefBandsBudgetGuard<'a> {
        butce: &'a crate::frame::butce::Butce,
        bytes: usize,
    }
    impl Drop for CdefBandsBudgetGuard<'_> {
        fn drop(&mut self) {
            if self.bytes > 0 {
                self.butce.birak(self.bytes);
            }
        }
    }

    let plane_stride = |p: usize| if p == 0 { y_stride } else { uv_stride };
    let plane_y = |p: usize, by4: usize| {
        if p == 0 { by4 * 4 } else { (by4 * 4) >> ss_ver }
    };
    let plane_h = |p: usize| if p == 0 { 8usize } else { 8usize >> ss_ver };

    let n_chunks = (pool.n_threads() * 2).clamp(1, n_bands);
    let bands_per_chunk = n_bands.div_ceil(n_chunks);

    // Her bant dilimi için filtre öncesi satırların yerel kopyasını (+ `2 * bpp` sağ
    // kenar SIMD dolgu payı) oluştur; `pic.data` ise komşu `top`/`bottom`
    // okumaları için salt-okunur kalır.
    let mut total_band_bytes = state
        .noskip
        .len()
        .saturating_add(state.idx64.len() * core::mem::size_of::<i32>());
    let mut actual_chunks = 0usize;
    let mut band_cur = 0usize;
    while band_cur < n_bands {
        let band_end = (band_cur + bands_per_chunk).min(n_bands);
        let chunk_bands = band_end - band_cur;
        for p in 0..n_planes {
            total_band_bytes = total_band_bytes
                .saturating_add(plane_h(p) * chunk_bands * plane_stride(p) + 2 * bpp);
        }
        actual_chunks += 1;
        band_cur = band_end;
    }
    let active_workers = pool.n_threads().min(actual_chunks).max(1);
    let per_worker_line_bytes = 2 * ((2 * bpp + 2 * y_stride) + 2 * (2 * bpp + 2 * uv_stride));
    let vec_meta_bytes = actual_chunks.saturating_mul(
        core::mem::size_of::<BandChunk>()
            + core::mem::size_of::<crate::sync::Mutex<Option<BandChunk>>>(),
    );
    total_band_bytes = total_band_bytes
        .saturating_add(active_workers.saturating_mul(per_worker_line_bytes))
        .saturating_add(vec_meta_bytes);
    butce.ayir(total_band_bytes)?;
    let _bands_guard = CdefBandsBudgetGuard {
        butce,
        bytes: total_band_bytes,
    };

    let mut jobs: Vec<BandChunk> = Vec::new();
    jobs.try_reserve_exact(actual_chunks)
        .map_err(|_| crate::error::Error::AllocationFailed {
            requested: actual_chunks * core::mem::size_of::<BandChunk>(),
        })?;
    let mut band_cur = 0usize;
    while band_cur < n_bands {
        let band_end = (band_cur + bands_per_chunk).min(n_bands);
        jobs.push(BandChunk {
            band_start: band_cur,
            band_end,
            dst: [Vec::new(), Vec::new(), Vec::new()],
            tools: ToolCounts::default(),
        });
        band_cur = band_end;
    }

    // Salt-okunur pre-CDEF düzlemlerini ve CDEF durumunu sıfır-kopya paylaşmak
    // için geçici olarak `Arc` içine taşı, paralel bantlar bittiğinde geri al.
    let noskip = Arc::new(kopya_vec(&state.noskip)?);
    let idx64 = Arc::new(kopya_vec(&state.idx64)?);
    let pre_p0 = Arc::new(core::mem::take(&mut pic.data[0]));
    let pre_p1 = Arc::new(core::mem::take(&mut pic.data[1]));
    let pre_p2 = Arc::new(core::mem::take(&mut pic.data[2]));
    let sb64w = state.sb64w;
    let noskip_stride = state.noskip_stride;
    let cdef_hdr = *cdef;

    let p0_w = Arc::clone(&pre_p0);
    let p1_w = Arc::clone(&pre_p1);
    let p2_w = Arc::clone(&pre_p2);

    let res = pool.execute_tasks(&mut jobs, move |_wid, _idx, job: &mut BandChunk| {
        let pre_planes: [&[u8]; 3] = [p0_w.as_slice(), p1_w.as_slice(), p2_w.as_slice()];
        let chunk_bands = job.band_end - job.band_start;
        let by0 = job.band_start * 2;
        for p in 0..n_planes {
            let stride = if p == 0 { y_stride } else { uv_stride };
            let y0 = if p == 0 { by0 * 4 } else { (by0 * 4) >> ss_ver };
            let h = (if p == 0 { 8usize } else { 8usize >> ss_ver }) * chunk_bands;
            let byte_len = h * stride;
            let mut buf = dolu_vec(byte_len + 2 * bpp, 0u8)?;
            let src_end = (y0 * stride + byte_len).min(pre_planes[p].len());
            if y0 * stride < src_end {
                let copy_len = src_end - y0 * stride;
                buf[..copy_len].copy_from_slice(&pre_planes[p][y0 * stride..src_end]);
            }
            job.dst[p] = buf;
        }

        let mut top_buf = [
            dolu_vec(2 * bpp + 2 * y_stride, 0u8)?,
            dolu_vec(2 * bpp + 2 * uv_stride, 0u8)?,
            dolu_vec(2 * bpp + 2 * uv_stride, 0u8)?,
        ];
        let mut bot_buf = [
            dolu_vec(2 * bpp + 2 * y_stride, 0u8)?,
            dolu_vec(2 * bpp + 2 * uv_stride, 0u8)?,
            dolu_vec(2 * bpp + 2 * uv_stride, 0u8)?,
        ];
        let mut left_bak = [[0u8; 32]; 3];
        let mut right_save = [[0u8; 32]; 3];
        let prefix = 2 * bpp;

        for band in job.band_start..job.band_end {
            let local_band = band - job.band_start;
            let band_y_off = [
                local_band * 8 * y_stride,
                local_band * (8 >> ss_ver) * uv_stride,
                local_band * (8 >> ss_ver) * uv_stride,
            ];
            let by = band * 2;
            let have_top = by > 0;
            let have_bottom = by + 2 < bh;

            for p in 0..n_planes {
                let stride = if p == 0 { y_stride } else { uv_stride };
                let y0 = if p == 0 { by * 4 } else { (by * 4) >> ss_ver };
                let h = if p == 0 { 8usize } else { 8usize >> ss_ver };
                let src = pre_planes[p];
                if have_top {
                    for r in 0..2 {
                        let srow = y0 - 2 + r;
                        let so = srow * stride;
                        let dof = prefix + r * stride;
                        top_buf[p][dof..dof + stride].copy_from_slice(&src[so..so + stride]);
                    }
                }
                if have_bottom {
                    for r in 0..2 {
                        let srow = y0 + h + r;
                        let so = srow * stride;
                        let dof = prefix + r * stride;
                        bot_buf[p][dof..dof + stride].copy_from_slice(&src[so..so + stride]);
                    }
                }
            }

            let mut band_edges = CdefEdgeFlags::NONE;
            if have_top {
                band_edges = band_edges.union(CdefEdgeFlags::HAVE_TOP);
            }
            if have_bottom {
                band_edges = band_edges.union(CdefEdgeFlags::HAVE_BOTTOM);
            }

            let sb64y = by >> 4;
            let mut prev_saved = [false; 2];
            for sbx in 0..sb64w {
                let row = sb64y * sb64w + sbx;
                let idx_raw = idx64.get(row).copied().unwrap_or(-1);
                let Some(idx) = usize::try_from(idx_raw)
                    .ok()
                    .filter(|&i| i < cdef_hdr.y_strength.len())
                else {
                    job.tools.cdef_skipped64 += 1;
                    prev_saved = [false; 2];
                    continue;
                };
                let y_lvl = cdef_hdr.y_strength[idx];
                let uv_lvl = if has_chroma {
                    cdef_hdr.uv_strength[idx]
                } else {
                    0
                };
                if y_lvl == 0 && uv_lvl == 0 {
                    job.tools.cdef_skipped64 += 1;
                    prev_saved = [false; 2];
                    continue;
                };
                let y_pri_lvl = (i32::from(y_lvl) >> 2) << bitdepth_min_8;
                let mut y_sec_lvl = i32::from(y_lvl & 3);
                y_sec_lvl += i32::from(y_sec_lvl == 3);
                y_sec_lvl <<= bitdepth_min_8;
                let uv_pri_lvl = (i32::from(uv_lvl) >> 2) << bitdepth_min_8;
                let mut uv_sec_lvl = i32::from(uv_lvl & 3);
                uv_sec_lvl += i32::from(uv_sec_lvl == 3);
                uv_sec_lvl <<= bitdepth_min_8;

                let bx_end = ((sbx + 1) << 4).min(bw);
                let noskip_at = |bx: usize| {
                    noskip
                        .get((by >> 1) * noskip_stride + (bx >> 1))
                        .copied()
                        .unwrap_or(0)
                        != 0
                };
                // Yönler süper blok başına önceden (bkz. sıralı yol).
                let mut yonler = [(0u8, 0u32); 8];
                if y_pri_lvl != 0 || uv_pri_lvl != 0 {
                    let mut b = sbx << 4;
                    while b < bx_end {
                        if noskip_at(b) {
                            let off = band_y_off[0] + (b * 4) * bpp;
                            let res = crate::dsp::profil_olc!(
                                CdefDir,
                                dir_fn(&job.dst[0][off..], y_stride, bit_depth)
                            );
                            yonler[(b - (sbx << 4)) >> 1] = (res.dir, res.var);
                        }
                        b += 2;
                    }
                }
                let mut bx = sbx << 4;
                while bx < bx_end {
                    let have_left = bx > 0;
                    let have_right = bx + 2 < bw;
                    let noskip_ok = noskip_at(bx);
                    if !noskip_ok {
                        job.tools.cdef_skipped8 += 1;
                        prev_saved = [false; 2];
                        bx += 2;
                        continue;
                    }

                    let flag = [y_lvl != 0, has_chroma && uv_lvl != 0];
                    if have_left {
                        for p in 0..n_planes {
                            let group = usize::from(p != 0);
                            let h = if p == 0 { 8usize } else { 8usize >> ss_ver };
                            if prev_saved[group] {
                                left_bak[p] = right_save[p];
                            } else {
                                let stride = if p == 0 { y_stride } else { uv_stride };
                                let x0 = (if p == 0 { bx * 4 } else { (bx * 4) >> ss_hor }) - 2;
                                for r in 0..h {
                                    let so = band_y_off[p] + r * stride + x0 * bpp;
                                    let dof = r * 2 * bpp;
                                    copy_2px(&mut left_bak[p][dof..], &job.dst[p][so..], bpp);
                                }
                            }
                        }
                    }

                    let mut new_saved = [false; 2];
                    if have_right {
                        for p in 0..n_planes {
                            let group = usize::from(p != 0);
                            if !flag[group] {
                                continue;
                            }
                            let stride = if p == 0 { y_stride } else { uv_stride };
                            let x0 = (if p == 0 { bx * 4 } else { (bx * 4) >> ss_hor })
                                + (if p == 0 { 8usize } else { 8usize >> ss_hor })
                                - 2;
                            let h = if p == 0 { 8usize } else { 8usize >> ss_ver };
                            for r in 0..h {
                                let so = band_y_off[p] + r * stride + x0 * bpp;
                                let dof = r * 2 * bpp;
                                copy_2px(&mut right_save[p][dof..], &job.dst[p][so..], bpp);
                            }
                            new_saved[group] = true;
                        }
                    }

                    let mut dir = 0u8;
                    let mut variance = 0u32;
                    if y_pri_lvl != 0 || uv_pri_lvl != 0 {
                        (dir, variance) = yonler[(bx - (sbx << 4)) >> 1];
                        job.tools.cdef_dir_hist[usize::from(dir & 7)] += 1;
                    }

                    let mut edges = band_edges;
                    if have_left {
                        edges = edges.union(CdefEdgeFlags::HAVE_LEFT);
                    }
                    if have_right {
                        edges = edges.union(CdefEdgeFlags::HAVE_RIGHT);
                    }

                    let mut any = false;
                    let x_y = bx * 4;
                    if y_pri_lvl != 0 {
                        let adj = adjust_strength(y_pri_lvl, variance);
                        if adj != 0 || y_sec_lvl != 0 {
                            let left_s = if have_left {
                                &left_bak[0][..8 * 2 * bpp]
                            } else {
                                &[]
                            };
                            let top_s = if have_top {
                                &top_buf[0][x_y * bpp..]
                            } else {
                                &[]
                            };
                            let bot_s = if have_bottom {
                                &bot_buf[0][x_y * bpp..]
                            } else {
                                &[]
                            };
                            let params = CdefFilterParams {
                                bit_depth,
                                size: CdefBlockSize::W8H8,
                                pri_strength: adj as u8,
                                sec_strength: y_sec_lvl as u8,
                                dir: dir & 7,
                                damping: damping as u8,
                                edges,
                            };
                            crate::dsp::profil_olc!(
                                CdefFb,
                                fb_cagir(
                                    fb_y,
                                    paketli8,
                                    &mut job.dst[0][band_y_off[0] + x_y * bpp..],
                                    y_stride,
                                    left_s,
                                    top_s,
                                    bot_s,
                                    params
                                )
                            );
                            job.tools.cdef_luma_blocks += 1;
                            any = true;
                        } else {
                            job.tools.cdef_adj_zero += 1;
                        }
                    } else if y_sec_lvl != 0 {
                        let left_s = if have_left {
                            &left_bak[0][..8 * 2 * bpp]
                        } else {
                            &[]
                        };
                        let top_s = if have_top {
                            &top_buf[0][x_y * bpp..]
                        } else {
                            &[]
                        };
                        let bot_s = if have_bottom {
                            &bot_buf[0][x_y * bpp..]
                        } else {
                            &[]
                        };
                        let params = CdefFilterParams {
                            bit_depth,
                            size: CdefBlockSize::W8H8,
                            pri_strength: 0,
                            sec_strength: y_sec_lvl as u8,
                            dir: 0,
                            damping: damping as u8,
                            edges,
                        };
                        crate::dsp::profil_olc!(
                            CdefFb,
                            fb_cagir(
                                fb_y,
                                paketli8,
                                &mut job.dst[0][band_y_off[0] + x_y * bpp..],
                                y_stride,
                                left_s,
                                top_s,
                                bot_s,
                                params
                            )
                        );
                        job.tools.cdef_luma_blocks += 1;
                        any = true;
                    }

                    if has_chroma && uv_lvl != 0 {
                        let uvdir = if uv_pri_lvl != 0 {
                            uv_dir[usize::from(dir & 7)]
                        } else {
                            0
                        };
                        if uv_pri_lvl != 0 && chroma == ChromaFormat::C422 {
                            job.tools.cdef_uv422_pri += 1;
                        }
                        let x_uv = (bx * 4) >> ss_hor;
                        let h_uv = uv_size.h();
                        for p in 1..3 {
                            let left_s = if have_left {
                                &left_bak[p][..h_uv * 2 * bpp]
                            } else {
                                &[]
                            };
                            let top_s = if have_top {
                                &top_buf[p][x_uv * bpp..]
                            } else {
                                &[]
                            };
                            let bot_s = if have_bottom {
                                &bot_buf[p][x_uv * bpp..]
                            } else {
                                &[]
                            };
                            let params = CdefFilterParams {
                                bit_depth,
                                size: uv_size,
                                pri_strength: uv_pri_lvl as u8,
                                sec_strength: uv_sec_lvl as u8,
                                dir: uvdir & 7,
                                damping: (damping - 1) as u8,
                                edges,
                            };
                            crate::dsp::profil_olc!(
                                CdefFb,
                                fb_cagir(
                                    fb_uv,
                                    paketli8,
                                    &mut job.dst[p][band_y_off[p] + x_uv * bpp..],
                                    uv_stride,
                                    left_s,
                                    top_s,
                                    bot_s,
                                    params
                                )
                            );
                            job.tools.cdef_chroma_blocks += 1;
                            any = true;
                        }
                    }
                    if any {
                        job.tools.cdef_8x8_filtered += 1;
                    }
                    prev_saved = new_saved;
                    bx += 2;
                }
            }
        }
        Ok(())
    });

    // `Arc` sahipliklerini `pic.data` içine geri taşı (kopyasız).
    pic.data[0] = Arc::try_unwrap(pre_p0).map_err(|_| {
        crate::error::Error::InvalidState("paralel CDEF p0 referansı serbest bırakılmadı")
    })?;
    pic.data[1] = Arc::try_unwrap(pre_p1).map_err(|_| {
        crate::error::Error::InvalidState("paralel CDEF p1 referansı serbest bırakılmadı")
    })?;
    pic.data[2] = Arc::try_unwrap(pre_p2).map_err(|_| {
        crate::error::Error::InvalidState("paralel CDEF p2 referansı serbest bırakılmadı")
    })?;
    res?;

    // Bant dilimi çıktılarını ve araç sayaçlarını deterministik sırayla birleştir.
    for job in jobs {
        let chunk_bands = job.band_end - job.band_start;
        let by0 = job.band_start * 2;
        for p in 0..n_planes {
            let stride = plane_stride(p);
            let y0 = plane_y(p, by0);
            let h = plane_h(p) * chunk_bands;
            let byte_len = h * stride;
            let dst_end = (y0 * stride + byte_len).min(pic.data[p].len());
            if y0 * stride < dst_end {
                let copy_len = dst_end - y0 * stride;
                pic.data[p][y0 * stride..dst_end].copy_from_slice(&job.dst[p][..copy_len]);
            }
        }
        tools.cdef_skipped64 += job.tools.cdef_skipped64;
        tools.cdef_skipped8 += job.tools.cdef_skipped8;
        tools.cdef_8x8_filtered += job.tools.cdef_8x8_filtered;
        tools.cdef_luma_blocks += job.tools.cdef_luma_blocks;
        tools.cdef_chroma_blocks += job.tools.cdef_chroma_blocks;
        tools.cdef_adj_zero += job.tools.cdef_adj_zero;
        tools.cdef_uv422_pri += job.tools.cdef_uv422_pri;
        for d in 0..8 {
            tools.cdef_dir_hist[d] += job.tools.cdef_dir_hist[d];
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use alloc::vec;

    use super::*;

    /// `adjust_strength` (`cdef_apply_tmpl.c:91-95`): `var == 0` → 0; aksi
    /// hâlde `(strength * (4 + min(ulog2(var >> 6), 12)) + 8) >> 4`.
    #[test]
    fn adjust_strength_dav1d_formulu() {
        assert_eq!(adjust_strength(15, 0), 0);
        // var >> 6 == 1 → i = 0 → (15*4 + 8) >> 4 = 4
        assert_eq!(adjust_strength(15, 64), 4);
        // var >> 6 == 2 → i = 1 → (15*5 + 8) >> 4 = 5
        assert_eq!(adjust_strength(15, 128), 5);
        // i büyük değerde 12'ye kırpılır: (15*16 + 8) >> 4 = 15
        assert_eq!(adjust_strength(15, u32::MAX), 15);
        // 8-bit güç 4 ve var 0 → 0; var 64 → (16 + 8) >> 4 = 1
        assert_eq!(adjust_strength(4, 64), 1);
    }

    /// `noskip_mask`: bir 4×4 blok yalnız **kendi** 8×8'ini işaretler
    /// (`decode.c:1952-1961`; CDEF sınaması iki 4×4 sütununun OR'udur).
    #[test]
    fn noskip_8x8_kaplamasi() {
        let mut s =
            CdefState::new(4, 4, &crate::frame::butce::Butce::sinirsiz()).expect("cdef durumu"); // bw=bh=4 (16 px)
        s.mark_noskip(3, 2, 1, 1);
        assert_eq!(s.noskip_stride, 2);
        assert_eq!(s.noskip[3], 1, "8x8 (1,1) işaretlenmeli");
        assert_eq!(s.noskip[2], 0);
        assert_eq!(s.noskip[1], 0);
        // 8×8'i tamamen kapsayan blok dört hücreyi de işaretler.
        let mut s =
            CdefState::new(4, 4, &crate::frame::butce::Butce::sinirsiz()).expect("cdef durumu");
        s.mark_noskip(0, 0, 4, 4);
        assert!(s.noskip.iter().all(|&v| v == 1));
    }

    /// `cdef_idx` kare ızgarası: 64×64 SB'si kendi hücresine, 128×128 SB'si
    /// dört kadrana yazılır; kare dışına taşan kadran yazılmaz.
    #[test]
    fn cdef_idx_kare_izgarasi() {
        let mut s =
            CdefState::new(32, 4, &crate::frame::butce::Butce::sinirsiz()).expect("cdef durumu"); // bw=32 (128 px), bh=4 (16 px)
        assert_eq!(s.sb64w, 2);
        s.store_sb(0, 0, false, &[5, -1, -1, -1]);
        assert_eq!(s.idx64[0], 5);
        // sb64'te ikinci 64×64'ün yuvası `cdef_idx_slot(16, 0) == 1`'dir;
        // `idx[0]` yazmak önceki (burada 5) değeri taşırdı.
        s.store_sb(16, 0, false, &[-1, 3, -1, -1]);
        assert_eq!(s.idx64[1], 3);
        // 128 SB: 32×16 px karede 4 kadranın yalnız 2'si ızgarada.
        let mut s =
            CdefState::new(32, 4, &crate::frame::butce::Butce::sinirsiz()).expect("cdef durumu");
        s.store_sb(0, 0, true, &[1, 2, 3, 4]);
        assert_eq!(s.idx64.len(), 2);
        assert_eq!(s.idx64[0], 1);
        assert_eq!(s.idx64[1], 2);
        // Taşma yok (panik yok) ve kare sınırı dışındaki kadran yazılmaz.
        let mut s =
            CdefState::new(16, 16, &crate::frame::butce::Butce::sinirsiz()).expect("cdef durumu"); // 1×1 64x64
        s.store_sb(0, 0, true, &[1, 2, 3, 4]);
        assert_eq!(s.idx64, vec![1]);
    }

    /// sb64'te `cdef_idx` yuvası: **yan yana ve alt alta** 64×64 süper
    /// bloklar. Sıfırlama → okuma → kare ızgarasına yazma aynı yuvayı
    /// kullanmalıdır (`decode.c:2664-2668` + `948-963`).
    ///
    /// Dizi gerçek çözücüde olduğu gibi süper bloklar arasında **kalıcıdır**;
    /// yalnız o süper bloğun yuvası sıfırlanır. Eski hata (okuma/yazma
    /// `idx = 0`) bu testte ikinci süper bloktan itibaren bayat değer üretir.
    #[test]
    fn cdef_idx_yuvasi_sb64_yan_yana_alt_alta() {
        // Yuva formülü: dav1d sb64 işaretçi kaydırması.
        assert_eq!(cdef_idx_slot(0, 0), 0);
        assert_eq!(cdef_idx_slot(16, 0), 1, "yan yana 64×64");
        assert_eq!(cdef_idx_slot(32, 0), 0);
        assert_eq!(cdef_idx_slot(48, 0), 1);
        assert_eq!(cdef_idx_slot(0, 16), 2, "alt alta 64×64");
        assert_eq!(cdef_idx_slot(16, 16), 3);
        assert_eq!(cdef_idx_slot(32, 16), 2);
        assert_eq!(cdef_idx_slot(48, 16), 3);

        // 4×2 adet 64×64 (256×128 px): dört yuva da sınanır.
        let mut s = CdefState::new(4 * 16, 2 * 16, &crate::frame::butce::Butce::sinirsiz())
            .expect("cdef durumu");
        assert_eq!(s.sb64w, 4);
        let mut cdef_idx = [-1i32; 4];
        let mut sirali = 0i32;
        for by in [0usize, 16] {
            for bx in [0usize, 16, 32, 48] {
                sirali += 1;
                // reset_cdef (sb64 dalı): yalnız süper bloğun yuvası.
                let slot = cdef_idx_slot(bx, by);
                cdef_idx[slot] = -1;
                // decode_b: yuva boşsa `n_bits > 0` bitleri okunur (burada
                // okunan değer sıra numarasıdır) ve yuvaya yazılır.
                if cdef_idx[slot] == -1 {
                    cdef_idx[slot] = sirali;
                }
                // store_sb: kare ızgarasına **aynı** yuvadan yazılır.
                s.store_sb(bx, by, false, &cdef_idx);
                assert_eq!(
                    s.idx64[(by >> 4) * s.sb64w + (bx >> 4)],
                    sirali,
                    "sb64 ({bx},{by}) yuvası {slot}"
                );
            }
        }
    }

    /// 4:2:2 kroma yön tablosu `uv_dirs[1]` (`cdef_apply_tmpl.c:120-121`).
    #[test]
    fn uv_dirs_422_tablosu() {
        assert_eq!(UV_DIRS[0], [0, 1, 2, 3, 4, 5, 6, 7]);
        assert_eq!(UV_DIRS[1], [7, 0, 2, 4, 5, 6, 6, 6]);
    }

    /// 8 bpc 4:2:0 AVX512ICL `sb420` döngüsü ([`apply_sirali`]): paketli yol
    /// (kenar blokları genel yoldan) ve skaler yol aynı kareyi bit düzeyinde aynı
    /// üretmeli; sayaçlar da aynı olmalı. Rastgele boyut, `noskip`, `cdef_idx`,
    /// güç, sönümleme ve piksel aralıklarıyla.
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    #[test]
    fn sb420_dongusu_genel_yolla_ayni() {
        use crate::bitstream::frame_header::CdefParams;
        use crate::cpu::CpuFlags;
        use crate::dsp::CdefSbToken;
        use alloc::vec;
        let Some(tok) = CdefSbToken::new(CpuFlags::detect()) else {
            return;
        };
        let butce = crate::frame::butce::Butce::sinirsiz();
        let mut rng = 0x5B42_0C0D_EF00_1234u64;
        let mut rnd = move || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng.wrapping_mul(0x2545_F491_4F6C_DD1D)
        };
        let dsp = CdefDsp::scalar_for(CdefBitDepth::B8);
        for it in 0..80usize {
            let w = 24 + (rnd() % 180) as usize;
            let h = 24 + (rnd() % 140) as usize;
            let mut pic =
                PicBuf::new(w, h, ChromaFormat::C420, BitDepth::Eight, &butce).expect("pic");
            let mx = [255u64, 255, 31, 7][it % 4] + 1;
            for p in 0..3 {
                for b in pic.data[p].iter_mut() {
                    *b = (rnd() % mx) as u8;
                }
            }
            let bw = ((pic.width + 7) >> 3) << 1;
            let bh = ((pic.height + 7) >> 3) << 1;
            let mut state = CdefState::new(bw, bh, &butce).expect("durum");
            for b in state.noskip.iter_mut() {
                *b = u8::from(rnd() % 8 != 0);
            }
            for v in state.idx64.iter_mut() {
                *v = if rnd() % 7 == 0 {
                    -1
                } else {
                    (rnd() % 8) as i32
                };
            }
            let mut cdef = CdefParams {
                damping: (3 + rnd() % 4) as u8,
                ..CdefParams::default()
            };
            for i in 0..8 {
                // Bazı girdilerde luma ya da kroma gücü sıfır, bazılarında yalnız ikincil.
                cdef.y_strength[i] = if rnd() % 5 == 0 {
                    0
                } else {
                    (rnd() % 64) as u8
                };
                cdef.uv_strength[i] = if rnd() % 4 == 0 {
                    0
                } else {
                    (rnd() % 64) as u8
                };
                if rnd() % 6 == 0 {
                    cdef.y_strength[i] &= 3;
                }
            }
            let ortak = |paketli8| SiraliOrtak {
                cdef: &cdef,
                chroma: ChromaFormat::C420,
                bit_depth: CdefBitDepth::B8,
                bitdepth_min_8: 0,
                damping: u32::from(cdef.damping),
                has_chroma: true,
                uv_size: CdefBlockSize::ALL[2],
                uv_dir: &UV_DIRS[0],
                dir_fn: dsp.dir,
                fb_y: dsp.fb[CdefBlockSize::W8H8.index()],
                fb_uv: dsp.fb[CdefBlockSize::ALL[2].index()],
                paketli8,
                paketli16: None,
                bw,
                bh,
                n_planes: 3,
                y_stride: pic.stride[0],
                uv_stride: pic.stride[1],
                n_bands: (bh + 1) >> 1,
            };
            let mut a = pic.clone();
            let mut b = pic.clone();
            let (mut ta, mut tb) = (ToolCounts::default(), ToolCounts::default());
            apply_sirali::<1, 1, 1>(
                &ortak(None),
                &mut a.as_win(),
                &state,
                &mut ta,
                0,
                &butce,
                None,
            )
            .expect("skaler");
            apply_sirali::<1, 1, 1>(
                &ortak(Some(tok)),
                &mut b.as_win(),
                &state,
                &mut tb,
                0,
                &butce,
                None,
            )
            .expect("paketli");
            for p in 0..3 {
                assert!(
                    a.data[p] == b.data[p],
                    "düzlem {p} farklı (tur {it}, {w}x{h})"
                );
            }
            assert_eq!(ta, tb, "sayaçlar farklı (tur {it})");
            let _ = vec![0u8; 0];
        }
    }

    /// 8 bpc 4:2:2 AVX512ICL `sb422` döngüsü ([`apply_sirali`]): paketli yol
    /// (kenar blokları genel yoldan) ve skaler yol aynı kareyi bit düzeyinde aynı
    /// üretmeli; sayaçlar da aynı olmalı. Rastgele boyut, `noskip`, `cdef_idx`,
    /// güç, sönümleme ve piksel aralıklarıyla.
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    #[test]
    fn sb422_dongusu_genel_yolla_ayni() {
        use crate::bitstream::frame_header::CdefParams;
        use crate::cpu::CpuFlags;
        use crate::dsp::CdefSbToken;
        let Some(tok) = CdefSbToken::new(CpuFlags::detect()) else {
            return;
        };
        let butce = crate::frame::butce::Butce::sinirsiz();
        let mut rng = 0x5B42_2C0D_EF00_4321u64;
        let mut rnd = move || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng.wrapping_mul(0x2545_F491_4F6C_DD1D)
        };
        let dsp = CdefDsp::scalar_for(CdefBitDepth::B8);
        for it in 0..160usize {
            let w = 24 + (rnd() % 180) as usize;
            let h = 24 + (rnd() % 140) as usize;
            let mut pic =
                PicBuf::new(w, h, ChromaFormat::C422, BitDepth::Eight, &butce).expect("pic");
            let mx = [255u64, 255, 31, 7][it % 4] + 1;
            for p in 0..3 {
                for b in pic.data[p].iter_mut() {
                    *b = (rnd() % mx) as u8;
                }
            }
            let bw = ((pic.width + 7) >> 3) << 1;
            let bh = ((pic.height + 7) >> 3) << 1;
            let mut state = CdefState::new(bw, bh, &butce).expect("durum");
            for b in state.noskip.iter_mut() {
                *b = u8::from(rnd() % 8 != 0);
            }
            for v in state.idx64.iter_mut() {
                *v = if rnd() % 7 == 0 {
                    -1
                } else {
                    (rnd() % 8) as i32
                };
            }
            let mut cdef = CdefParams {
                damping: (3 + rnd() % 4) as u8,
                ..CdefParams::default()
            };
            for i in 0..8 {
                // Bazı girdilerde luma ya da kroma gücü sıfır, bazılarında yalnız ikincil.
                cdef.y_strength[i] = if rnd() % 5 == 0 {
                    0
                } else {
                    (rnd() % 64) as u8
                };
                cdef.uv_strength[i] = if rnd() % 4 == 0 {
                    0
                } else {
                    (rnd() % 64) as u8
                };
                if rnd() % 6 == 0 {
                    cdef.y_strength[i] &= 3;
                }
            }
            let ortak = |paketli8| SiraliOrtak {
                cdef: &cdef,
                chroma: ChromaFormat::C422,
                bit_depth: CdefBitDepth::B8,
                bitdepth_min_8: 0,
                damping: u32::from(cdef.damping),
                has_chroma: true,
                uv_size: CdefBlockSize::ALL[1],
                uv_dir: &UV_DIRS[1],
                dir_fn: dsp.dir,
                fb_y: dsp.fb[CdefBlockSize::W8H8.index()],
                fb_uv: dsp.fb[CdefBlockSize::ALL[1].index()],
                paketli8,
                paketli16: None,
                bw,
                bh,
                n_planes: 3,
                y_stride: pic.stride[0],
                uv_stride: pic.stride[1],
                n_bands: (bh + 1) >> 1,
            };
            let mut a = pic.clone();
            let mut b = pic.clone();
            let (mut ta, mut tb) = (ToolCounts::default(), ToolCounts::default());
            apply_sirali::<1, 1, 0>(
                &ortak(None),
                &mut a.as_win(),
                &state,
                &mut ta,
                0,
                &butce,
                None,
            )
            .expect("skaler");
            apply_sirali::<1, 1, 0>(
                &ortak(Some(tok)),
                &mut b.as_win(),
                &state,
                &mut tb,
                0,
                &butce,
                None,
            )
            .expect("paketli");
            for p in 0..3 {
                assert!(
                    a.data[p] == b.data[p],
                    "düzlem {p} farklı (tur {it}, {w}x{h})"
                );
            }
            assert_eq!(ta, tb, "sayaçlar farklı (tur {it})");
        }
    }

    /// 10/12 bpc 4:2:0 ve tek renk AVX512ICL `sb16` döngüsü ([`apply_sirali`]):
    /// paketli yol ile skaler yol aynı kareyi bit düzeyinde ve sayaç düzeyinde
    /// aynı üretmeli.
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    #[test]
    fn sb16_dongusu_genel_yolla_ayni() {
        use crate::bitstream::frame_header::CdefParams;
        use crate::cpu::CpuFlags;
        use crate::dsp::CdefSbToken;
        let Some(tok) = CdefSbToken::new(CpuFlags::detect()) else {
            return;
        };
        let butce = crate::frame::butce::Butce::sinirsiz();
        let mut rng = 0x7C16_0C0D_EF00_4321u64;
        let mut rnd = move || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng.wrapping_mul(0x2545_F491_4F6C_DD1D)
        };
        for it in 0..120usize {
            let (bd, cbd, min8) = if it % 2 == 0 {
                (BitDepth::Ten, CdefBitDepth::B10, 2u32)
            } else {
                (BitDepth::Twelve, CdefBitDepth::B12, 4u32)
            };
            let mono = it % 6 == 5;
            let chroma = if mono {
                ChromaFormat::Monochrome
            } else {
                ChromaFormat::C420
            };
            let dsp = CdefDsp::scalar_for(cbd);
            let w = 24 + (rnd() % 180) as usize;
            let h = 24 + (rnd() % 140) as usize;
            let mut pic = PicBuf::new(w, h, chroma, bd, &butce).expect("pic");
            let maxv = (1u64 << (8 + min8)) - 1;
            let mx = [maxv, maxv, 255, 63][it % 4] + 1;
            for p in 0..3 {
                for c in pic.data[p].as_chunks_mut::<2>().0 {
                    *c = ((rnd() % mx) as u16).to_le_bytes();
                }
            }
            let bw = ((pic.width + 7) >> 3) << 1;
            let bh = ((pic.height + 7) >> 3) << 1;
            let mut state = CdefState::new(bw, bh, &butce).expect("durum");
            for b in state.noskip.iter_mut() {
                *b = u8::from(rnd() % 8 != 0);
            }
            for v in state.idx64.iter_mut() {
                *v = if rnd() % 7 == 0 {
                    -1
                } else {
                    (rnd() % 8) as i32
                };
            }
            let mut cdef = CdefParams {
                damping: (3 + rnd() % 4) as u8,
                ..CdefParams::default()
            };
            for i in 0..8 {
                cdef.y_strength[i] = if rnd() % 5 == 0 {
                    0
                } else {
                    (rnd() % 64) as u8
                };
                cdef.uv_strength[i] = if rnd() % 4 == 0 {
                    0
                } else {
                    (rnd() % 64) as u8
                };
                if rnd() % 6 == 0 {
                    cdef.y_strength[i] &= 3;
                }
            }
            let (uv_size, uv_dir) = (CdefBlockSize::ALL[2], &UV_DIRS[0]);
            let ortak = |paketli16| SiraliOrtak {
                cdef: &cdef,
                chroma,
                bit_depth: cbd,
                bitdepth_min_8: min8,
                damping: u32::from(cdef.damping) + min8,
                has_chroma: !mono,
                uv_size,
                uv_dir,
                dir_fn: dsp.dir,
                fb_y: dsp.fb[CdefBlockSize::W8H8.index()],
                fb_uv: dsp.fb[uv_size.index()],
                paketli8: None,
                paketli16,
                bw,
                bh,
                n_planes: if mono { 1 } else { 3 },
                y_stride: pic.stride[0],
                uv_stride: pic.stride[1],
                n_bands: (bh + 1) >> 1,
            };
            let mut a = pic.clone();
            let mut b = pic.clone();
            let (mut ta, mut tb) = (ToolCounts::default(), ToolCounts::default());
            if mono {
                apply_sirali::<2, 0, 0>(
                    &ortak(None),
                    &mut a.as_win(),
                    &state,
                    &mut ta,
                    0,
                    &butce,
                    None,
                )
                .expect("skaler");
                apply_sirali::<2, 0, 0>(
                    &ortak(Some(tok)),
                    &mut b.as_win(),
                    &state,
                    &mut tb,
                    0,
                    &butce,
                    None,
                )
                .expect("paketli");
            } else {
                apply_sirali::<2, 1, 1>(
                    &ortak(None),
                    &mut a.as_win(),
                    &state,
                    &mut ta,
                    0,
                    &butce,
                    None,
                )
                .expect("skaler");
                apply_sirali::<2, 1, 1>(
                    &ortak(Some(tok)),
                    &mut b.as_win(),
                    &state,
                    &mut tb,
                    0,
                    &butce,
                    None,
                )
                .expect("paketli");
            }
            for p in 0..3 {
                assert!(
                    a.data[p] == b.data[p],
                    "düzlem {p} farklı (tur {it}, {w}x{h}, mono {mono})"
                );
            }
            assert_eq!(ta, tb, "sayaçlar farklı (tur {it})");
        }
    }

    /// 8 bpc 4:4:4 AVX512ICL `sb444` döngüsü: paketli yol ile skaler yol aynı.
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    #[test]
    fn sb444_dongusu_genel_yolla_ayni() {
        use crate::bitstream::frame_header::CdefParams;
        use crate::cpu::CpuFlags;
        use crate::dsp::CdefSbToken;
        let Some(tok) = CdefSbToken::new(CpuFlags::detect()) else {
            return;
        };
        let butce = crate::frame::butce::Butce::sinirsiz();
        let mut rng = 0x4440_0C0D_EF00_1357u64;
        let mut rnd = move || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng.wrapping_mul(0x2545_F491_4F6C_DD1D)
        };
        let dsp = CdefDsp::scalar_for(CdefBitDepth::B8);
        for it in 0..120usize {
            let mono = it % 5 == 4;
            let fmt = if mono {
                ChromaFormat::Monochrome
            } else {
                ChromaFormat::C444
            };
            let w = 24 + (rnd() % 180) as usize;
            let h = 24 + (rnd() % 140) as usize;
            let mut pic = PicBuf::new(w, h, fmt, BitDepth::Eight, &butce).expect("pic");
            let mx = [255u64, 255, 31, 7][it % 4] + 1;
            for p in 0..3 {
                for b in pic.data[p].iter_mut() {
                    *b = (rnd() % mx) as u8;
                }
            }
            let bw = ((pic.width + 7) >> 3) << 1;
            let bh = ((pic.height + 7) >> 3) << 1;
            let mut state = CdefState::new(bw, bh, &butce).expect("durum");
            for b in state.noskip.iter_mut() {
                *b = u8::from(rnd() % 8 != 0);
            }
            for v in state.idx64.iter_mut() {
                *v = if rnd() % 7 == 0 {
                    -1
                } else {
                    (rnd() % 8) as i32
                };
            }
            let mut cdef = CdefParams {
                damping: (3 + rnd() % 4) as u8,
                ..CdefParams::default()
            };
            for i in 0..8 {
                cdef.y_strength[i] = if rnd() % 5 == 0 {
                    0
                } else {
                    (rnd() % 64) as u8
                };
                cdef.uv_strength[i] = if rnd() % 4 == 0 {
                    0
                } else {
                    (rnd() % 64) as u8
                };
                if rnd() % 6 == 0 {
                    cdef.y_strength[i] &= 3;
                }
            }
            let ortak = |paketli8| SiraliOrtak {
                cdef: &cdef,
                chroma: fmt,
                bit_depth: CdefBitDepth::B8,
                bitdepth_min_8: 0,
                damping: u32::from(cdef.damping),
                has_chroma: !mono,
                uv_size: CdefBlockSize::ALL[0],
                uv_dir: &UV_DIRS[0],
                dir_fn: dsp.dir,
                fb_y: dsp.fb[CdefBlockSize::W8H8.index()],
                fb_uv: dsp.fb[CdefBlockSize::ALL[0].index()],
                paketli8,
                paketli16: None,
                bw,
                bh,
                n_planes: if mono { 1 } else { 3 },
                y_stride: pic.stride[0],
                uv_stride: pic.stride[1],
                n_bands: (bh + 1) >> 1,
            };
            let mut a = pic.clone();
            let mut b = pic.clone();
            let (mut ta, mut tb) = (ToolCounts::default(), ToolCounts::default());
            apply_sirali::<1, 0, 0>(
                &ortak(None),
                &mut a.as_win(),
                &state,
                &mut ta,
                0,
                &butce,
                None,
            )
            .expect("skaler");
            apply_sirali::<1, 0, 0>(
                &ortak(Some(tok)),
                &mut b.as_win(),
                &state,
                &mut tb,
                0,
                &butce,
                None,
            )
            .expect("paketli");
            for p in 0..3 {
                assert!(
                    a.data[p] == b.data[p],
                    "düzlem {p} farklı (tur {it}, {w}x{h})"
                );
            }
            assert_eq!(ta, tb, "sayaçlar farklı (tur {it})");
        }
    }

    /// Görev grafiğinin CDEF bölgeleri ([`CdefAkis::bolge`]): `R(s) = [S·s − 8, S·s + S − 8)` bölgeleri
    /// rastgele sırada (eşzamanlı görevlerin herhangi bir serileştirmesi), satır kopyası girdileri
    /// ([`CdefState::satir_kopyasi`]) ve sınır yedekleriyle (filtre öncesi) süzülünce kare sıralı CDEF ile
    /// bit ve sayaç düzeyinde aynı olmalı. Bir bölge komşu bölgenin satırını canlı okursa sıra sonucu
    /// değiştirir ve test düşer.
    #[cfg(all(feature = "std", not(target_arch = "wasm32")))]
    #[test]
    fn bolgeler_rastgele_sirada_sirali_ile_ayni() {
        use crate::bitstream::frame_header::CdefParams;
        let butce = crate::frame::butce::Butce::sinirsiz();
        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
        let tok = crate::dsp::CdefSbToken::new(crate::cpu::CpuFlags::detect());
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        let tok: Option<crate::dsp::CdefSbToken> = None;
        let mut rng = 0x5EED_C0DE_1234_9876u64;
        let mut rnd = move || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng.wrapping_mul(0x2545_F491_4F6C_DD1D)
        };
        for it in 0..96usize {
            let (bd, cbd, min8) = match it % 3 {
                0 => (BitDepth::Eight, CdefBitDepth::B8, 0u32),
                1 => (BitDepth::Ten, CdefBitDepth::B10, 2),
                _ => (BitDepth::Twelve, CdefBitDepth::B12, 4),
            };
            let bpp = if it % 3 == 0 { 1usize } else { 2 };
            let chroma = [
                ChromaFormat::C420,
                ChromaFormat::C422,
                ChromaFormat::C444,
                ChromaFormat::Monochrome,
            ][(it / 3) % 4];
            let sb_px = if (it / 12) % 2 == 0 { 64usize } else { 128 };
            let dsp = CdefDsp::scalar_for(cbd);
            let w = 16 + (rnd() % 200) as usize;
            let h = 16 + (rnd() % 330) as usize;
            let mut pic = PicBuf::new(w, h, chroma, bd, &butce).expect("pic");
            let maxv = (1u64 << (8 + min8)) - 1;
            for p in 0..3 {
                if bpp == 1 {
                    for x in pic.data[p].iter_mut() {
                        *x = rnd() as u8;
                    }
                } else {
                    let mx = [maxv, 255, 63][it % 3] + 1;
                    for c in pic.data[p].as_chunks_mut::<2>().0 {
                        *c = ((rnd() % mx) as u16).to_le_bytes();
                    }
                }
            }
            let bw = ((pic.width + 7) >> 3) << 1;
            let bh = ((pic.height + 7) >> 3) << 1;
            let mut state = CdefState::new(bw, bh, &butce).expect("durum");
            for b in state.noskip.iter_mut() {
                *b = u8::from(rnd() % 8 != 0);
            }
            for v in state.idx64.iter_mut() {
                *v = if rnd() % 7 == 0 {
                    -1
                } else {
                    (rnd() % 8) as i32
                };
            }
            let mut cdef = CdefParams {
                damping: (3 + rnd() % 4) as u8,
                ..CdefParams::default()
            };
            for i in 0..8 {
                cdef.y_strength[i] = if rnd() % 5 == 0 {
                    0
                } else {
                    (rnd() % 64) as u8
                };
                cdef.uv_strength[i] = if rnd() % 4 == 0 {
                    0
                } else {
                    (rnd() % 64) as u8
                };
            }
            let has_chroma = chroma.has_chroma();
            let uv_idx = match chroma {
                ChromaFormat::C444 => 0,
                ChromaFormat::C422 => 1,
                _ => 2,
            };
            let uv_size = CdefBlockSize::ALL[uv_idx];
            let ortak = SiraliOrtak {
                cdef: &cdef,
                chroma,
                bit_depth: cbd,
                bitdepth_min_8: min8,
                damping: u32::from(cdef.damping) + min8,
                has_chroma,
                uv_size,
                uv_dir: &UV_DIRS[usize::from(chroma == ChromaFormat::C422)],
                dir_fn: dsp.dir,
                fb_y: dsp.fb[CdefBlockSize::W8H8.index()],
                fb_uv: dsp.fb[uv_size.index()],
                paketli8: if bpp == 1 { tok } else { None },
                paketli16: if bpp == 2 { tok } else { None },
                bw,
                bh,
                n_planes: if has_chroma { 3 } else { 1 },
                y_stride: pic.stride[0],
                uv_stride: pic.stride[1],
                n_bands: (bh + 1) >> 1,
            };
            let n = ortak.n_bands;
            // Sıralı başvuru.
            let mut sirali = CdefAkis {
                ortak,
                durum: Some(
                    SiraliDurum::yeni(&butce, bpp, pic.stride[0], pic.stride[1]).expect("durum"),
                ),
            };
            let mut a = pic.clone();
            let mut ta = ToolCounts::default();
            sirali
                .bantlar(&mut a.as_win(), &state, &mut ta, 0, 0..n)
                .expect("sıralı");
            let akis = CdefAkis {
                ortak: sirali.ortak,
                durum: None,
            };
            // Bölgeler: sınır yedekleri filtre öncesi kareden (deblocking yok).
            let sbh = ((h + 7) & !7).div_ceil(sb_px);
            let n_planes = if has_chroma { 3 } else { 1 };
            let ss_ver = pic.ss_ver;
            let ssv = |p: usize| if p == 0 { 0 } else { ss_ver };
            let yedek: Vec<[Vec<u8>; 3]> = (0..sbh.saturating_sub(1))
                .map(|s| {
                    let mut y = [Vec::new(), Vec::new(), Vec::new()];
                    for (p, d) in y.iter_mut().enumerate().take(n_planes) {
                        let b = ((s + 1) * sb_px - 8) >> ssv(p);
                        let st = pic.stride[p];
                        *d = pic.data[p][(b - 2) * st..(b + 2) * st].to_vec();
                    }
                    y
                })
                .collect();
            let mut sira: Vec<usize> = (0..sbh).collect();
            for i in (1..sira.len()).rev() {
                let j = (rnd() % (i as u64 + 1)) as usize;
                sira.swap(i, j);
            }
            let mut b = pic.clone();
            let mut tb = ToolCounts::default();
            let mut k = akis.kaynak_ayir(&butce).expect("kaynak");
            let bant = sb_px / 8;
            for &s in &sira {
                let son = s + 1 == sbh;
                let r0 = (s * sb_px).saturating_sub(8);
                let r1 = (s + 1) * sb_px - 8;
                let stride = b.stride;
                let aralik = |p: usize, len: usize| {
                    let a0 = ((r0 >> ssv(p)) * stride[p]).min(len);
                    let a1 = if son {
                        len
                    } else {
                        ((r1 >> ssv(p)) * stride[p]).min(len)
                    };
                    a0..a1
                };
                let [dy, du, dv] = &mut b.data;
                let (ry, ru, rv) = (
                    aralik(0, dy.len()),
                    aralik(1, du.len()),
                    aralik(2, dv.len()),
                );
                let mut win = PicWin {
                    data: [&mut dy[ry], &mut du[ru], &mut dv[rv]],
                    row0: [r0, r0 >> ss_ver, r0 >> ss_ver],
                    stride,
                    width: pic.width,
                    height: pic.height,
                    cw: pic.cw,
                    ch: pic.ch,
                    bpp: pic.bpp,
                    has_chroma,
                    ss_ver,
                };
                let st = state.satir_kopyasi(s, sb_px).expect("satır kopyası");
                let ust = (s > 0).then(|| {
                    let y = &yedek[s - 1];
                    [&y[0][..], &y[1][..], &y[2][..]]
                });
                let alt = (!son).then(|| {
                    let y = &yedek[s];
                    let a = |p: usize| y[p].get(2 * stride[p]..).unwrap_or(&[]);
                    [a(0), a(1), a(2)]
                });
                let b0 = if s == 0 { 0 } else { s * bant - 1 };
                let b1 = if son { n } else { (s + 1) * bant - 1 };
                akis.bolge(
                    &mut win,
                    &st,
                    &mut tb,
                    0,
                    b0.min(n)..b1.min(n),
                    ust,
                    alt,
                    &mut k,
                )
                .expect("bölge");
            }
            for p in 0..3 {
                assert!(
                    a.data[p] == b.data[p],
                    "düzlem {p} farklı (tur {it}, {w}x{h}, {chroma:?}, sb {sb_px}, sıra {sira:?})"
                );
            }
            assert_eq!(ta, tb, "sayaçlar farklı (tur {it})");
        }
    }
}
