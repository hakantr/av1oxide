//! Deblocking (loop filter) — S2c.1.
//!
//! dav1d `src/loopfilter_tmpl.c`, `src/lf_mask.c` ve `src/lf_apply_tmpl.c`
//! C yolunun birebir karşılığı. Kare çözüldükten sonra **SB satırı sırasıyla**
//! önce dikey (sütun) sonra yatay (satır) kenarlar süzülür; renk düzeni
//! 4:0:0/4:2:0/4:2:2/4:4:4 ve 8/10/12 bit desteklenir.
//!
//! ## Kaynak eşlemesi (dav1d @ `99f3354`, salt-okunur)
//!
//! | Rust | dav1d |
//! |---|---|
//! | `LfFrame::calc_eih` | `lf_mask.c:382` (`dav1d_calc_eih`) |
//! | [`calc_lf_values`] | `lf_mask.c:401-470` |
//! | [`LfFrame::create_mask_intra`] | `lf_mask.c:274` |
//! | [`LfFrame::create_mask_inter`] | `lf_mask.c:327` |
//! | [`LfFrame::apply`] | `lf_apply_tmpl.c:317-520` |
//! | `dsp::scalar::lf::loop_filter` (F3c: yuva gövdesi, [`crate::dsp::lf`]) | `loopfilter_tmpl.c:37-163` |
//!
//! Kenar maskeleri dav1d'deki gibi 128×128 piksellik bölge başına bit
//! maskeleridir ([`Av1Filter`]): sütun kenarları için `[sınıf][x]` kelimeleri
//! (bit = bölge içi satır), satır kenarları için `[sınıf][y]` kelimeleri
//! (bit = sütun). Blok kenarları hücre hücre bayt yazmak yerine bağlam
//! ([`LpfCtx`]: sol/üst `tx_lpf` bit kümeleri) ile sınıflanıp bu kelimelere
//! OR'lanır; iç dönüşüm kenarları tek OR'dur. Çekirdekler bitleri
//! [`LfMask`] görünümüyle okur (`LoopFilterDsp::run`).

#![forbid(unsafe_code)]
#![allow(
    clippy::needless_range_loop,
    clippy::too_many_arguments,
    clippy::manual_div_ceil,
    clippy::manual_memcpy
)]

use crate::bitstream::frame_header::{FrameHeader, MAX_SEGMENTS};
use crate::frame::butce::dizi_bayti;
use crate::tables::decode as t;
use alloc::format;
use alloc::vec::Vec;
#[cfg(feature = "std")]
use std::sync::OnceLock;

pub(crate) use crate::dsp::lf::{Av1Filter, LimLut};
use crate::dsp::lf::{LfMask, LoopFilterDsp};

/// `calc_lf_value` çıktısı: `[düzlem/yön 0=y-dikey,1=y-yatay,2=u,3=v][ref][mode]`.
pub(crate) type LfLvl = [[[u8; 2]; 8]; 4];

/// Segment başına LF seviye tablosu (`ts->lflvl[8]`).
pub(crate) type LfLvlAll = [LfLvl; MAX_SEGMENTS];

/// `dav1d_calc_eih` (`lf_mask.c:382-399`).
pub(crate) use crate::dsp::lf::calc_eih;

/// `calc_lf_value` (`lf_mask.c:401-423`).
fn calc_lf_value(
    out: &mut [[u8; 2]; 8],
    base_lvl: i32,
    lf_delta: i32,
    seg_delta: i32,
    mr: Option<&crate::bitstream::frame_header::LoopfilterModeRefDeltas>,
) {
    let base = (base_lvl + lf_delta).clamp(0, 63) + seg_delta;
    let base = base.clamp(0, 63);
    match mr {
        None => {
            for e in out.iter_mut() {
                *e = [base as u8; 2];
            }
        }
        Some(d) => {
            let sh = i32::from(base >= 32);
            let v = base + i32::from(d.ref_delta[0]) * (1 << sh);
            out[0] = [v.clamp(0, 63) as u8; 2];
            for r in 1..8 {
                for m in 0..2 {
                    let delta = i32::from(d.mode_delta[m]) + i32::from(d.ref_delta[r]);
                    out[r][m] = (base + delta * (1 << sh)).clamp(0, 63) as u8;
                }
            }
        }
    }
}

/// `calc_lf_value_chroma` (`lf_mask.c:424-433`).
fn calc_lf_value_chroma(
    out: &mut [[u8; 2]; 8],
    base_lvl: i32,
    lf_delta: i32,
    seg_delta: i32,
    mr: Option<&crate::bitstream::frame_header::LoopfilterModeRefDeltas>,
) {
    if base_lvl == 0 {
        for e in out.iter_mut() {
            *e = [0; 2];
        }
    } else {
        calc_lf_value(out, base_lvl, lf_delta, seg_delta, mr);
    }
}

/// `dav1d_calc_lf_values` (`lf_mask.c:435-472`).
pub(crate) fn calc_lf_values(hdr: &FrameHeader, lf_delta: [i8; 4]) -> LfLvlAll {
    let mut all = [[[[0u8; 2]; 8]; 4]; MAX_SEGMENTS];
    if hdr.loopfilter.level_y[0] == 0 && hdr.loopfilter.level_y[1] == 0 {
        return all;
    }
    let n_seg = if hdr.segmentation.enabled {
        MAX_SEGMENTS
    } else {
        1
    };
    #[cfg(feature = "std")]
    {
        static LF_CALC: OnceLock<bool> = OnceLock::new();
        if *LF_CALC.get_or_init(|| std::env::var_os("AV1OXIDE_LF_CALC").is_some()) {
            crate::trace_eprintln!(
                "CALC en={} nseg={} lv={:?} mr={} u={} v={}",
                hdr.segmentation.enabled,
                n_seg,
                hdr.segmentation.seg_data.d[0],
                hdr.loopfilter.mode_ref_delta_enabled,
                hdr.loopfilter.level_u,
                hdr.loopfilter.level_v
            );
        }
    }
    let mr = if hdr.loopfilter.mode_ref_delta_enabled {
        Some(&hdr.loopfilter.mode_ref_deltas)
    } else {
        None
    };
    let multi = hdr.delta.lf_multi;
    let d = |i: usize| i32::from(lf_delta[usize::from(multi) * i]);
    for s in 0..n_seg {
        let mut out = [[[0u8; 2]; 8]; 4];
        let segd = if hdr.segmentation.enabled {
            Some(&hdr.segmentation.seg_data.d[s])
        } else {
            None
        };
        calc_lf_value(
            &mut out[0],
            i32::from(hdr.loopfilter.level_y[0]),
            d(0),
            segd.map_or(0, |s| i32::from(s.delta_lf_y_v)),
            mr,
        );
        calc_lf_value(
            &mut out[1],
            i32::from(hdr.loopfilter.level_y[1]),
            if multi { d(1) } else { d(0) },
            segd.map_or(0, |s| i32::from(s.delta_lf_y_h)),
            mr,
        );
        calc_lf_value_chroma(
            &mut out[2],
            i32::from(hdr.loopfilter.level_u),
            if multi { d(2) } else { d(0) },
            segd.map_or(0, |s| i32::from(s.delta_lf_u)),
            mr,
        );
        calc_lf_value_chroma(
            &mut out[3],
            i32::from(hdr.loopfilter.level_v),
            if multi { d(3) } else { d(0) },
            segd.map_or(0, |s| i32::from(s.delta_lf_v)),
            mr,
        );
        // Segment seçimi yalnız `segmentation.enabled` iken döner; döngü
        // gövdesi `out`u yerinde günceller. `n_seg` 8 ise segment verisi
        // `segd`den gelir; 1 ise yalnız 0. indeks geçerlidir.
        all[s] = out;
    }
    all
}

/// `decomp_tx` için 4×4 tx haritası (`txsz, step` iki yön); bayt modelinin başvurusu.
#[cfg(test)]
#[derive(Clone, Copy, Default)]
struct TxMap {
    tx0: [[u8; 32]; 32],
    step0: [[u8; 32]; 32],
    tx1: [[u8; 32]; 32],
    step1: [[u8; 32]; 32],
}

/// `decomp_tx` (`lf_mask.c:39-77`).
#[cfg(test)]
fn decomp_tx(
    map: &mut TxMap,
    from: usize,
    depth: usize,
    y0: usize,
    x0: usize,
    y_off: usize,
    x_off: usize,
    tx_masks: &[u16; 2],
) {
    let td = &t::TXFM_DIMENSIONS[from];
    let is_split = from != 0 && depth <= 1 && ((tx_masks[depth] >> (y_off * 4 + x_off)) & 1) != 0;
    if is_split {
        let sub = usize::from(td[6]);
        let htw4 = usize::from(td[0]) >> 1;
        let hth4 = usize::from(td[1]) >> 1;
        decomp_tx(map, sub, depth + 1, y0, x0, y_off * 2, x_off * 2, tx_masks);
        if td[0] >= td[1] {
            decomp_tx(
                map,
                sub,
                depth + 1,
                y0,
                x0 + htw4,
                y_off * 2,
                x_off * 2 + 1,
                tx_masks,
            );
        }
        if td[1] >= td[0] {
            decomp_tx(
                map,
                sub,
                depth + 1,
                y0 + hth4,
                x0,
                y_off * 2 + 1,
                x_off * 2,
                tx_masks,
            );
            if td[0] >= td[1] {
                decomp_tx(
                    map,
                    sub,
                    depth + 1,
                    y0 + hth4,
                    x0 + htw4,
                    y_off * 2 + 1,
                    x_off * 2 + 1,
                    tx_masks,
                );
            }
        }
    } else {
        let lw = td[2].min(2);
        let lh = td[3].min(2);
        let n = 1usize << td[2];
        for y in 0..usize::from(td[1]) {
            for x in 0..n {
                map.tx0[y0 + y][x0 + x] = lw;
                map.tx1[y0 + y][x0 + x] = lh;
            }
            map.step0[y0 + y][x0] = td[0];
        }
        for x in 0..n {
            map.step1[y0][x0 + x] = td[1];
        }
    }
}

#[cfg(all(feature = "std", not(target_arch = "wasm32")))]
/// Bir SB satırının seviye ve kenar maskesi verisi (SB satırı boru hattı paketi).
#[derive(Default)]
pub(crate) struct LfSatir {
    /// Luma seviyeleri (`level[..][0..2]`) luma hücre satırlarında.
    pub(crate) level_y: Vec<[u8; 2]>,
    /// Kroma seviyeleri (`level[..][2..4]`): kroma hücre `(cy, cx)` düzeni luma
    /// ızgarasının sol üst köşesinde, `bw` adımıyla tutulur (`fill_level`).
    pub(crate) level_uv: Vec<[u8; 2]>,
    /// Bölge satırı: SB satırının kapsadığı `Av1Filter` bölgeleri.
    pub(crate) sbm: Vec<Av1Filter>,
}

/// [`LfFrame`]in kareler arası yeniden kullanılan yığın tamponları (geometri ve eşik tablosu her
/// karede yeniden kurulur, havuzda tutulmaz).
#[derive(Default)]
pub(crate) struct LfTamponlari {
    level: Vec<[u8; 4]>,
    sbm: Vec<Av1Filter>,
    tx_right_y: Vec<u8>,
    tx_right_uv: Vec<u8>,
    row_lpf_y: Vec<[u8; 32]>,
    row_lpf_uv: Vec<[u8; 32]>,
}

/// Deblocking kare durumu: seviye önbelleği, kenar maskeleri, tile bağlamları.
pub(crate) struct LfFrame {
    pub bw: usize,
    pub bh: usize,
    pub cw: usize,
    pub ss_hor: usize,
    pub ss_ver: usize,
    pub x_base: usize,
    pub y_base: usize,
    pub stride_y: usize,
    pub stride_uv: usize,
    pub sb_step: usize,
    pub sb128w: usize,
    pub sbh: usize,
    pub align_h: usize,
    pub n_cols: usize,
    pub n_rows: usize,
    /// Karo-yerel daraltılmış örnek mi (`fork_for_tile`)?
    pub tile_local: bool,
    /// `level[y][x] = [y_dikey, y_yatay, u, v]` (luma 4×4 ızgarası).
    pub level: Vec<[u8; 4]>,
    /// dav1d bit maskeleri: 128×128 bölge başına `Av1Filter`.
    pub sbm: Vec<Av1Filter>,
    /// `sbm` ızgarasının ilk bölge sütunu/satırı (kare geneli 0).
    pub sbm_x0: usize,
    pub sbm_y0: usize,
    /// `sbm` ızgarasının bölge sütunu sayısı.
    pub sbm_w: usize,
    /// `tx_lpf_right_edge[0]`, tile sütunu başına `align_h` bayt.
    pub tx_right_y: Vec<u8>,
    /// `tx_lpf_right_edge[1]`, tile sütunu başına `align_h >> ss_ver` bayt.
    pub tx_right_uv: Vec<u8>,
    /// Tile satırı başı için önceki tile satırının `above.tx_lpf_y` kopyası.
    pub row_lpf_y: Vec<[u8; 32]>,
    /// Tile satırı başı için `above.tx_lpf_uv` kopyası.
    pub row_lpf_uv: Vec<[u8; 32]>,
    pub lim: LimLut,
    /// Tanılama: kare `frame_offset`ı.
    trace_off: u32,
    /// Tanılama: loop filter seviyeleri.
    trace_lv: [u8; 4],
}

impl LfFrame {
    /// Kare için maske/seviye alanlarını ayırır (`dav1d_decode_frame_init`).
    #[cfg(test)]
    pub fn new(
        hdr: &FrameHeader,
        bw: usize,
        bh: usize,
        ss_hor: usize,
        ss_ver: usize,
        sb128: bool,
        butce: &crate::frame::butce::Butce,
    ) -> crate::error::Result<Self> {
        let bos = LfTamponlari::default();
        Self::new_with_reuse(hdr, bw, bh, ss_hor, ss_ver, sb128, bos, butce, false)
    }

    /// Havuzdan geri dönüştürülmüş `old` varsa kapasiteleri eşleştiğinde yeniden
    /// kullanarak `LfFrame` kurar (`F8b-1`).
    ///
    /// `skip_grid_fill == true` ise (paralel çok-karolu birleştirmede tüm
    /// `w4 × h4` ve `cw × ch` ızgarasının üstüne kopyalanacağı biliniyorken)
    /// geri dönüştürülen seviye ve kenar maskesi vektörleri sıfırlanmadan
    /// alınır (`5.C.1`).
    #[allow(clippy::too_many_arguments)]
    pub fn new_with_reuse(
        hdr: &FrameHeader,
        bw: usize,
        bh: usize,
        ss_hor: usize,
        ss_ver: usize,
        sb128: bool,
        old: LfTamponlari,
        butce: &crate::frame::butce::Butce,
        skip_grid_fill: bool,
    ) -> crate::error::Result<Self> {
        let cw = (bw + ss_hor) >> ss_hor;
        let sb_step = if sb128 { 32 } else { 16 };
        let align_h = (bh + 31) & !31;
        let n_cols = usize::from(hdr.tiling.cols);
        let n_rows = usize::from(hdr.tiling.rows);
        let sb128w = (bw + 31) >> 5;
        let LfTamponlari {
            level: old_level,
            sbm: old_sbm,
            tx_right_y: old_try,
            tx_right_uv: old_truv,
            row_lpf_y: old_rly,
            row_lpf_uv: old_rluv,
        } = old;
        let n_level = bw * (bh + 1);
        let n_sbm = sb128w * ((bh + 31) >> 5);
        let n_try = n_cols * align_h;
        let n_truv = n_cols * (align_h >> ss_ver);
        let n_row = n_rows * sb128w;
        // Altı tamponun defter kaydı tek işlemde ([`Butce::toplu`]).
        let parcalar = [
            dizi_bayti::<[u8; 4]>(n_level),
            dizi_bayti::<Av1Filter>(n_sbm),
            dizi_bayti::<u8>(n_try),
            dizi_bayti::<u8>(n_truv),
            dizi_bayti::<[u8; 32]>(n_row),
            dizi_bayti::<[u8; 32]>(n_row),
        ];
        let (level, sbm, tx_right_y, tx_right_uv, row_lpf_y, row_lpf_uv) =
            butce.toplu(&parcalar, || {
                Ok((
                    if skip_grid_fill {
                        butce.reuse_vec_dirty_kayitsiz(old_level, n_level)?.0
                    } else {
                        // Bir tampon satır: `fill_level` tam satır adımlı parçalara bölünür.
                        butce.reuse_vec_kayitsiz(old_level, n_level, [0u8; 4])?
                    },
                    butce.reuse_vec_kayitsiz(old_sbm, n_sbm, Av1Filter::SIFIR)?,
                    butce.reuse_vec_kayitsiz(old_try, n_try, 0u8)?,
                    butce.reuse_vec_kayitsiz(old_truv, n_truv, 0u8)?,
                    butce.reuse_vec_kayitsiz(old_rly, n_row, [2u8; 32])?,
                    butce.reuse_vec_kayitsiz(old_rluv, n_row, [1u8; 32])?,
                ))
            })?;
        Ok(Self {
            bw,
            bh,
            cw,
            ss_hor,
            ss_ver,
            x_base: 0,
            y_base: 0,
            stride_y: bw,
            stride_uv: cw,
            sb_step,
            sb128w,
            sbh: bh.div_ceil(sb_step),
            align_h,
            n_cols,
            n_rows,
            tile_local: false,
            level,
            sbm,
            sbm_x0: 0,
            sbm_y0: 0,
            sbm_w: sb128w,
            tx_right_y,
            tx_right_uv,
            row_lpf_y,
            row_lpf_uv,
            lim: calc_eih(hdr.loopfilter.sharpness),
            trace_off: u32::from(hdr.frame_offset),
            trace_lv: [
                hdr.loopfilter.level_y[0],
                hdr.loopfilter.level_y[1],
                hdr.loopfilter.level_u,
                hdr.loopfilter.level_v,
            ],
        })
    }

    /// Kareler arası yeniden kullanılacak tamponları çıkarır (geride boş `Vec`ler kalır).
    pub(crate) fn tamponlari_al(&mut self) -> LfTamponlari {
        LfTamponlari {
            level: core::mem::take(&mut self.level),
            sbm: core::mem::take(&mut self.sbm),
            tx_right_y: core::mem::take(&mut self.tx_right_y),
            tx_right_uv: core::mem::take(&mut self.tx_right_uv),
            row_lpf_y: core::mem::take(&mut self.row_lpf_y),
            row_lpf_uv: core::mem::take(&mut self.row_lpf_uv),
        }
    }

    /// Paralel işçi başlatması için tahsissiz (0 bayt) üst-veri şablonu.
    #[must_use]
    pub(crate) fn meta_template(&self) -> Self {
        Self {
            bw: self.bw,
            bh: self.bh,
            cw: self.cw,
            ss_hor: self.ss_hor,
            ss_ver: self.ss_ver,
            x_base: self.x_base,
            y_base: self.y_base,
            stride_y: self.stride_y,
            stride_uv: self.stride_uv,
            sb_step: self.sb_step,
            sb128w: self.sb128w,
            sbh: self.sbh,
            align_h: self.align_h,
            n_cols: self.n_cols,
            n_rows: self.n_rows,
            tile_local: false,
            level: Vec::new(),
            sbm: Vec::new(),
            sbm_x0: self.sbm_x0,
            sbm_y0: self.sbm_y0,
            sbm_w: self.sbm_w,
            tx_right_y: Vec::new(),
            tx_right_uv: Vec::new(),
            row_lpf_y: Vec::new(),
            row_lpf_uv: Vec::new(),
            lim: self.lim,
            trace_off: self.trace_off,
            trace_lv: self.trace_lv,
        }
    }

    /// [`Self::fork_for_tile`]in aynı dikdörtgen için ayıracağı yığın baytı (görev grafiğinin kare
    /// başı rezervasyonu); `(bw, bh, ss_ver, sb128w)` kare geometrisidir (`new_with_reuse`
    /// bağımsız değişkenleri; kare başlığından hesaplanır, tahsis gerekmez).
    #[cfg(all(feature = "std", not(target_arch = "wasm32")))]
    pub(crate) fn fork_bayti_geo(
        (bw, bh, ss_ver, sb128w): (usize, usize, usize, usize),
        row_start: usize,
        row_end: usize,
        col_start: usize,
        col_end: usize,
    ) -> usize {
        let x_base = col_start.min(bw) & !1;
        let y_base = row_start.min(bh) & !1;
        let stride_y = col_end.min(bw).saturating_sub(x_base).max(32);
        let rows_y = ((row_end.min(bh).saturating_sub(y_base).max(32) + 31) & !31).max(32);
        let rows_uv = ((rows_y + ss_ver) >> ss_ver).max(16);
        let sbm_x0 = x_base >> 5;
        let sbm_y0 = y_base >> 5;
        let sbm_w = ((x_base + stride_y + 31) >> 5) - sbm_x0;
        let sbm_h = ((y_base + rows_y + 31) >> 5) - sbm_y0;
        (stride_y.saturating_mul(rows_y) + stride_y).saturating_mul(4)
            + (sbm_w * sbm_h).saturating_mul(core::mem::size_of::<Av1Filter>())
            + rows_y
            + rows_uv
            + 2 * sb128w * 32
    }

    /// Tamponların yığın baytı (kapasite; görev grafiğinin gerçek bellek ölçümü).
    #[cfg(all(feature = "std", not(target_arch = "wasm32")))]
    pub(crate) fn yigin_bayti(&self) -> usize {
        self.level.capacity() * 4
            + self.sbm.capacity() * core::mem::size_of::<Av1Filter>()
            + self.tx_right_y.capacity()
            + self.tx_right_uv.capacity()
            + (self.row_lpf_y.capacity() + self.row_lpf_uv.capacity()) * 32
    }

    /// Paralel tile çözümü için yalnız tile dikdörtgeni (`[row_start..row_end) × [col_start..col_end)`)
    /// boyutunda geçici `LfFrame` oluşturur (`F8b-2`).
    ///
    /// Kare düzeyindeki `LfFrame` zaten `Butce`'de sayılmıştır; tile yerel
    /// maske ve seviye tabloları tile tamamlanınca `merge_tile_from` ile
    /// kare `LfFrame` üzerine kopyalanıp düşürülür.
    pub fn fork_for_tile(
        &self,
        row_start: usize,
        row_end: usize,
        col_start: usize,
        col_end: usize,
    ) -> crate::error::Result<Self> {
        self.fork_for_tile_seviyeli(
            row_start,
            row_end,
            col_start,
            col_end,
            Vec::new(),
            Vec::new(),
        )
    }

    /// [`Self::fork_for_tile_seviyeli`]nin `(level, sbm)` öğe sayıları (havuz aramasında kullanılır).
    #[cfg(all(feature = "std", not(target_arch = "wasm32")))]
    pub fn fork_uzunluklari(
        &self,
        row_start: usize,
        row_end: usize,
        col_start: usize,
        col_end: usize,
    ) -> (usize, usize) {
        let x_base = col_start.min(self.bw) & !1;
        let y_base = row_start.min(self.bh) & !1;
        let stride_y = col_end.min(self.bw).saturating_sub(x_base).max(32);
        let rows_y = ((row_end.min(self.bh).saturating_sub(y_base).max(32) + 31) & !31).max(32);
        let sbm_w = ((x_base + stride_y + 31) >> 5) - (x_base >> 5);
        let sbm_h = ((y_base + rows_y + 31) >> 5) - (y_base >> 5);
        (stride_y * rows_y + stride_y, sbm_w * sbm_h)
    }

    /// [`Self::fork_for_tile`]; `level` yeterli kapasitedeyse (havuzdan dönen satır tamponu) yeniden
    /// kullanılır (sıfırlanır), değilse yeni ayrılır.
    pub fn fork_for_tile_seviyeli(
        &self,
        row_start: usize,
        row_end: usize,
        col_start: usize,
        col_end: usize,
        level: Vec<[u8; 4]>,
        sbm: Vec<Av1Filter>,
    ) -> crate::error::Result<Self> {
        use crate::error::{Error, SizeStage};
        use crate::frame::butce::dolu_vec;
        let x_base = col_start.min(self.bw) & !1;
        let y_base = row_start.min(self.bh) & !1;
        let stride_y = col_end.min(self.bw).saturating_sub(x_base).max(32);
        let rows_y = ((row_end.min(self.bh).saturating_sub(y_base).max(32) + 31) & !31).max(32);
        let stride_uv = (stride_y + self.ss_hor) >> self.ss_hor;
        let rows_uv = ((rows_y + self.ss_ver) >> self.ss_ver).max(16);
        let sbm_x0 = x_base >> 5;
        let sbm_y0 = y_base >> 5;
        let sbm_w = ((x_base + stride_y + 31) >> 5) - sbm_x0;
        let sbm_h = ((y_base + rows_y + 31) >> 5) - sbm_y0;
        let len_y = stride_y.checked_mul(rows_y).ok_or(Error::SizeOverflow {
            stage: SizeStage::PlaneArea,
            lhs: stride_y,
            rhs: rows_y,
        })?;
        Ok(Self {
            bw: self.bw,
            bh: self.bh,
            cw: self.cw,
            ss_hor: self.ss_hor,
            ss_ver: self.ss_ver,
            x_base,
            y_base,
            stride_y,
            stride_uv,
            sb_step: self.sb_step,
            sb128w: self.sb128w,
            sbh: self.sbh,
            align_h: self.align_h,
            n_cols: self.n_cols,
            n_rows: self.n_rows,
            tile_local: true,
            level: if level.capacity() >= len_y + stride_y {
                let mut v = level;
                v.clear();
                v.resize(len_y + stride_y, [0u8; 4]);
                v
            } else {
                drop(level);
                dolu_vec(len_y + stride_y, [0u8; 4])?
            },
            sbm: if sbm.capacity() >= sbm_w * sbm_h {
                let mut v = sbm;
                v.clear();
                v.resize(sbm_w * sbm_h, Av1Filter::SIFIR);
                v
            } else {
                drop(sbm);
                dolu_vec(sbm_w * sbm_h, Av1Filter::SIFIR)?
            },
            sbm_x0,
            sbm_y0,
            sbm_w,
            tx_right_y: dolu_vec(rows_y, 0u8)?,
            tx_right_uv: dolu_vec(rows_uv, 0u8)?,
            row_lpf_y: dolu_vec(self.sb128w, [2u8; 32])?,
            row_lpf_uv: dolu_vec(self.sb128w, [1u8; 32])?,
            lim: self.lim,
            trace_off: self.trace_off,
            trace_lv: self.trace_lv,
        })
    }

    /// Tile `(tile_row, tile_col)` yerel `other` maske ve seviye alanlarını
    /// (`[row_start..row_end) × [col_start..col_end)`) kare `LfFrame` içine birleştirir.
    #[allow(clippy::too_many_arguments)]
    pub fn merge_tile_from(
        &mut self,
        other: &Self,
        tile_row: usize,
        tile_col: usize,
        row_start: usize,
        row_end: usize,
        col_start: usize,
        col_end: usize,
    ) {
        let y0 = row_start.min(self.bh);
        let y1 = row_end.min(self.bh);
        let x0 = col_start.min(self.bw);
        let x1 = col_end.min(self.bw);
        if x0 < x1 && y0 < y1 {
            // Bit maskeleri: karo yerel bölgeler yalnız kendi bloklarının bitlerini taşır;
            // kare bölgelerine OR'lanır (sb64 karolar bir 128×128 bölgeyi paylaşabilir).
            let (ox, oy) = (other.sbm_x0, other.sbm_y0);
            for (i, src) in other.sbm.iter().enumerate() {
                let rx = ox + i % other.sbm_w;
                let ry = oy + i / other.sbm_w;
                if rx >= self.sbm_w || ry * self.sbm_w + rx >= self.sbm.len() {
                    continue;
                }
                let d = &mut self.sbm[ry * self.sbm_w + rx];
                for dir in 0..2 {
                    for p in 0..32 {
                        for k in 0..3 {
                            d.y[dir][k][p] |= src.y[dir][k][p];
                        }
                        for k in 0..2 {
                            d.uv[dir][k][p] |= src.uv[dir][k][p];
                        }
                    }
                }
            }
        }
        if x0 < x1 {
            let w = x1 - x0;
            for gy in y0..y1 {
                let row_off = gy * self.bw;
                let src_off = (gy - other.y_base) * other.stride_y + (x0 - other.x_base);
                for (d, s) in self.level[row_off + x0..row_off + x1]
                    .iter_mut()
                    .zip(&other.level[src_off..src_off + w])
                {
                    d[0] = s[0];
                    d[1] = s[1];
                }
            }
        }
        let ch = (self.bh + self.ss_ver) >> self.ss_ver;
        let cy0 = (y0 >> self.ss_ver).min(ch);
        let cy1 = ((y1 + self.ss_ver) >> self.ss_ver).min(ch);
        let cx0 = (x0 >> self.ss_hor).min(self.cw);
        let cx1 = ((x1 + self.ss_hor) >> self.ss_hor).min(self.cw);
        if cx0 < cx1 {
            let cw_len = cx1 - cx0;
            let other_cy_base = other.y_base >> self.ss_ver;
            let other_cx_base = other.x_base >> self.ss_hor;
            for cgy in cy0..cy1 {
                let lvl_off = cgy * self.bw;
                let src_lvl_off = (cgy - other_cy_base) * other.stride_y + (cx0 - other_cx_base);
                for (d, s) in self.level[lvl_off + cx0..lvl_off + cx1]
                    .iter_mut()
                    .zip(&other.level[src_lvl_off..src_lvl_off + cw_len])
                {
                    d[2] = s[2];
                    d[3] = s[3];
                }
            }
        }
        // `tx_right_y` ve `tx_right_uv`: bu `tile_col` ve `[y0..y1)` satırları.
        if tile_col < self.n_cols && y0 < y1 {
            let base_y = tile_col * self.align_h;
            let ry1 = y1.min(self.align_h);
            if y0 < ry1 {
                let len_y = ry1 - y0;
                let src_off_y = if other.tile_local {
                    y0 - other.y_base
                } else {
                    base_y + y0
                };
                self.tx_right_y[base_y + y0..base_y + ry1]
                    .copy_from_slice(&other.tx_right_y[src_off_y..src_off_y + len_y]);
            }
            let align_uv = self.align_h >> self.ss_ver;
            let base_uv = tile_col * align_uv;
            let rcy0 = (y0 >> self.ss_ver).min(align_uv);
            let rcy1 = ((y1 + self.ss_ver) >> self.ss_ver).min(align_uv);
            if rcy0 < rcy1 {
                let len_uv = rcy1 - rcy0;
                let src_off_uv = if other.tile_local {
                    rcy0 - (other.y_base >> self.ss_ver)
                } else {
                    base_uv + rcy0
                };
                self.tx_right_uv[base_uv + rcy0..base_uv + rcy1]
                    .copy_from_slice(&other.tx_right_uv[src_off_uv..src_off_uv + len_uv]);
            }
        }
        // `row_lpf_y` ve `row_lpf_uv`: bu tile'ın bittiği alt sınır (`tile_row` yuvası,
        // `tile_row + 1` satırı tarafından `(tr - 1) * sb128w` ile okunur).
        if tile_row + 1 < self.n_rows && x0 < x1 {
            let row_idx = tile_row;
            let sb_x0 = x0 >> 5;
            let sb_x1 = x1.div_ceil(32).min(self.sb128w);
            for sbx in sb_x0..sb_x1 {
                let lx0 = x0.saturating_sub(sbx * 32).min(32);
                let lx1 = x1.saturating_sub(sbx * 32).min(32);
                let dst_slot = row_idx * self.sb128w + sbx;
                let src_slot = if other.tile_local { sbx } else { dst_slot };
                if lx0 < lx1 {
                    self.row_lpf_y[dst_slot][lx0..lx1]
                        .copy_from_slice(&other.row_lpf_y[src_slot][lx0..lx1]);
                }
                let uv_x0 = (x0 >> self.ss_hor)
                    .saturating_sub(sbx * (32 >> self.ss_hor))
                    .min(32);
                let uv_x1 = ((x1 + self.ss_hor) >> self.ss_hor)
                    .saturating_sub(sbx * (32 >> self.ss_hor))
                    .min(32);
                if uv_x0 < uv_x1 {
                    self.row_lpf_uv[dst_slot][uv_x0..uv_x1]
                        .copy_from_slice(&other.row_lpf_uv[src_slot][uv_x0..uv_x1]);
                }
            }
        }
    }

    /// `fill_levelcache_block` (`lf_mask.c:264-279`).
    #[inline(always)]
    fn fill_level(&mut self, x: usize, y: usize, w: usize, h: usize, luma: bool, v0: u8, v1: u8) {
        let (xb, yb) = if luma {
            (self.x_base, self.y_base)
        } else {
            (self.x_base >> self.ss_hor, self.y_base >> self.ss_ver)
        };
        let lx = x - xb;
        let ly = y - yb;
        let stride = self.stride_y;
        let at = ly * stride + lx;
        // Hücre `[y_dikey, y_yatay, u, v]`: luma yarısı baytlar 0/1, kroma yarısı 2/3. Yalnız
        // saklama (okuma yok); genişlik sabit olunca satır açılır (dav1d `fill_levelcache_block`).
        let i0 = if luma { 0 } else { 2 };
        let lv = &mut self.level[at..];
        match w {
            1 => fill_satirlar::<1>(lv, stride, h, i0, v0, v1),
            2 => fill_satirlar::<2>(lv, stride, h, i0, v0, v1),
            4 => fill_satirlar::<4>(lv, stride, h, i0, v0, v1),
            8 => fill_satirlar::<8>(lv, stride, h, i0, v0, v1),
            16 => fill_satirlar::<16>(lv, stride, h, i0, v0, v1),
            _ => {
                let mut o = 0;
                for _ in 0..h {
                    for e in &mut lv[o..o + w] {
                        e[i0] = v0;
                        e[i0 + 1] = v1;
                    }
                    o += stride;
                }
            }
        }
    }

    /// `dav1d_create_lf_mask_intra` (`lf_mask.c:274-325`).
    ///
    /// `lv` seçili segmentin/yönün dört seviyesidir (bayt 0..3, küçük uçlu):
    /// `[y_dikey, y_yatay, u, v]`. Yığında bayt bayt yazılıp dword okunan bir
    /// dizi yerine tek yazmaçta taşınır (yazma->yükleme iletimi bozulması).
    #[allow(clippy::too_many_arguments)]
    pub fn create_mask_intra(
        &mut self,
        bx: usize,
        by: usize,
        iw: usize,
        ih: usize,
        bs: u8,
        ytx: usize,
        uvtx: usize,
        lv: u32,
        ay: &mut LpfCtx,
        ly: &mut LpfCtx,
        chroma: bool,
    ) {
        let b_dim = &t::BLOCK_DIMENSIONS[usize::from(bs)];
        let bw4 = usize::from(b_dim[0]).min(iw - bx);
        let bh4 = usize::from(b_dim[1]).min(ih - by);
        let ri = self.sbm_dizin(bx, by);
        // C yalnız luma dalını `if (bw4 && bh4)` ile korur; kroma dalı
        // `auv` varsa **bw4/bh4 sıfır olsa da** çalışır (`lf_mask.c:299-315`).
        if bw4 > 0 && bh4 > 0 {
            self.fill_level(bx, by, bw4, bh4, true, lv as u8, (lv >> 8) as u8);
            bit_kenar(&mut self.sbm[ri], bx, by, bw4, bh4, true, ytx, ay, ly);
        }
        if !chroma {
            return;
        }
        let cbw4 = ((iw + self.ss_hor) >> self.ss_hor) - (bx >> self.ss_hor);
        let cbw4 = cbw4.min((usize::from(b_dim[0]) + self.ss_hor) >> self.ss_hor);
        let cbh4 = ((ih + self.ss_ver) >> self.ss_ver) - (by >> self.ss_ver);
        let cbh4 = cbh4.min((usize::from(b_dim[1]) + self.ss_ver) >> self.ss_ver);
        if cbw4 == 0 || cbh4 == 0 {
            return;
        }
        self.fill_level(
            bx >> self.ss_hor,
            by >> self.ss_ver,
            cbw4,
            cbh4,
            false,
            (lv >> 16) as u8,
            (lv >> 24) as u8,
        );
        let (cx, cy) = ((bx & 31) >> self.ss_hor, (by & 31) >> self.ss_ver);
        bit_kenar_kroma(&mut self.sbm[ri], cx, cy, cbw4, cbh4, false, uvtx, ay, ly);
    }

    /// `dav1d_create_lf_mask_inter` (`lf_mask.c:327-380`).
    #[allow(clippy::too_many_arguments)]
    pub fn create_mask_inter(
        &mut self,
        bx: usize,
        by: usize,
        iw: usize,
        ih: usize,
        bs: u8,
        skip: bool,
        max_ytx: usize,
        tx_masks: &[u16; 2],
        uvtx: usize,
        lv: u32,
        ay: &mut LpfCtx,
        ly: &mut LpfCtx,
        chroma: bool,
    ) {
        let b_dim = &t::BLOCK_DIMENSIONS[usize::from(bs)];
        let bw4 = usize::from(b_dim[0]).min(iw - bx);
        let bh4 = usize::from(b_dim[1]).min(ih - by);
        let ri = self.sbm_dizin(bx, by);
        if bw4 > 0 && bh4 > 0 {
            self.fill_level(bx, by, bw4, bh4, true, lv as u8, (lv >> 8) as u8);
            if (tx_masks[0] | tx_masks[1]) == 0 {
                bit_kenar(&mut self.sbm[ri], bx, by, bw4, bh4, !skip, max_ytx, ay, ly);
            } else {
                self.bit_kenar_bolunmus(bx, by, bw4, bh4, skip, max_ytx, tx_masks, ay, ly);
            }
        }
        if !chroma {
            return;
        }
        let cbw4 = ((iw + self.ss_hor) >> self.ss_hor) - (bx >> self.ss_hor);
        let cbw4 = cbw4.min((usize::from(b_dim[0]) + self.ss_hor) >> self.ss_hor);
        let cbh4 = ((ih + self.ss_ver) >> self.ss_ver) - (by >> self.ss_ver);
        let cbh4 = cbh4.min((usize::from(b_dim[1]) + self.ss_ver) >> self.ss_ver);
        if cbw4 == 0 || cbh4 == 0 {
            return;
        }
        self.fill_level(
            bx >> self.ss_hor,
            by >> self.ss_ver,
            cbw4,
            cbh4,
            false,
            (lv >> 16) as u8,
            (lv >> 24) as u8,
        );
        let (cx, cy) = ((bx & 31) >> self.ss_hor, (by & 31) >> self.ss_ver);
        bit_kenar_kroma(&mut self.sbm[ri], cx, cy, cbw4, cbh4, skip, uvtx, ay, ly);
    }
}

/// `tx_lpf_y`/`tx_lpf_uv` bağlamı (`env.h:52-53`) bit kümesi olarak: bit `i` = 4×4
/// konum `i`. Luma değeri 0..=2: `y1` = değer ≥ 1, `y2` = değer ≥ 2; kroma değeri
/// 0..=1: `uv1`. Bayt dizisi yerine bit kümesi, blok kenarı sınıflandırmasını
/// birkaç mantıksal işleme indirir (dav1d `memset_likely_pow2` + bayt döngüsü yok).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct LpfCtx {
    pub y1: u32,
    pub y2: u32,
    pub uv1: u32,
}

impl LpfCtx {
    /// Yeniden kurulum değeri: luma 2, kroma 1.
    pub const BASLANGIC: Self = Self {
        y1: !0,
        y2: !0,
        uv1: !0,
    };

    /// Luma bağlamı `off..off + out.len()` konumlarını bayt olarak yazar.
    pub fn y_bayt(&self, off: usize, out: &mut [u8]) {
        for (i, o) in out.iter_mut().enumerate() {
            *o = (((self.y1 >> (off + i)) & 1) + ((self.y2 >> (off + i)) & 1)) as u8;
        }
    }

    /// Kroma bağlamı `off..off + out.len()` konumlarını bayt olarak yazar.
    pub fn uv_bayt(&self, off: usize, out: &mut [u8]) {
        for (i, o) in out.iter_mut().enumerate() {
            *o = ((self.uv1 >> (off + i)) & 1) as u8;
        }
    }
}

/// `n` bitlik düşük küme (`n` 0..=32).
#[inline(always)]
fn alt_bitler(n: usize) -> u32 {
    ((1u64 << n) - 1) as u32
}

impl LfFrame {
    /// `gx, gy` (4×4, mutlak) konumunu içeren bölgenin `sbm` dizini.
    #[inline(always)]
    fn sbm_dizin(&self, gx: usize, gy: usize) -> usize {
        ((gy >> 5) - self.sbm_y0) * self.sbm_w + ((gx >> 5) - self.sbm_x0)
    }

    /// Bölünmüş dönüşümlü inter blok: dönüşüm yaprakları [`TxKenar`] bit düzlemlerine yazılır,
    /// kenarlar 4×4 gezinmeden sütun ve satır başına mantıksal işlemlerle çıkar.
    #[inline(never)]
    fn bit_kenar_bolunmus(
        &mut self,
        gx: usize,
        gy: usize,
        w4: usize,
        h4: usize,
        skip: bool,
        max_tx: usize,
        tx_masks: &[u16; 2],
        a: &mut LpfCtx,
        l: &mut LpfCtx,
    ) {
        let (bx4, by4) = (gx & 31, gy & 31);
        let ri = self.sbm_dizin(gx, gy);
        let td = &t::TXFM_DIMENSIONS[max_tx];
        let mut d = TxDuzlem {
            w4,
            h4,
            dikey: TxKenar::BOS,
            yatay: TxKenar::BOS,
        };
        for (y_off, y) in (0..h4).step_by(usize::from(td[1])).enumerate() {
            for (x_off, x) in (0..w4).step_by(usize::from(td[0])).enumerate() {
                d.yaprak(max_tx, 0, y, x, y_off, x_off, tx_masks);
            }
        }
        let r = &mut self.sbm[ri];
        d.dikey.yaz(&mut r.y[0], bx4, by4, w4, h4, skip, l);
        d.yatay.yaz(&mut r.y[1], by4, bx4, h4, w4, skip, a);
    }
}

/// Bölünmüş bir bloğun tek yöndeki dönüşüm kenarları. Dizin kenarın dikine konumdur (dikey
/// kenarda sütun), bit kenar boyunca konumdur (satır); ikisi de blok köşesine göredir.
struct TxKenar {
    /// Bu konumda dönüşüm başlar.
    bas: [u32; 32],
    /// Bu konumdaki dönüşümün sınıfı `min(log2, 2)` ≥ 1 / ≥ 2; yalnız dönüşümün ilk ve (bloğa
    /// kırpılmış) son konumunda yazılır: kenar yalnız bu ikisini okur.
    s1: [u32; 32],
    s2: [u32; 32],
}

impl TxKenar {
    const BOS: Self = Self {
        bas: [0; 32],
        s1: [0; 32],
        s2: [0; 32],
    };

    /// `ilk..=son` konumlarını kaplayan, kenar boyunca `m` bitlerindeki dönüşüm.
    #[inline(always)]
    fn ekle(&mut self, ilk: usize, son: usize, m: u32, sinif: u8) {
        self.bas[ilk] |= m;
        if sinif >= 1 {
            self.s1[ilk] |= m;
            self.s1[son] |= m;
        }
        if sinif >= 2 {
            self.s2[ilk] |= m;
            self.s2[son] |= m;
        }
    }

    /// Kenarları `r[sınıf][taban + konum]` kümelerine (`kay` kaydırmasıyla) ekler ve komşu
    /// bağlamını günceller. Sınıf, kenarın iki yanındaki dönüşümlerin küçüğüdür.
    #[inline(always)]
    fn yaz(
        &self,
        r: &mut [[u32; 32]; 3],
        taban: usize,
        kay: usize,
        n: usize,
        boy: usize,
        skip: bool,
        ctx: &mut LpfCtx,
    ) {
        let m = alt_bitler(boy);
        let mut koy = |i: usize, e: u32, c1: u32, c2: u32| {
            r[0][taban + i] |= (e & !c1) << kay;
            r[1][taban + i] |= (e & c1 & !c2) << kay;
            r[2][taban + i] |= (e & c2) << kay;
        };
        koy(
            0,
            m,
            self.s1[0] & (ctx.y1 >> kay),
            self.s2[0] & (ctx.y2 >> kay),
        );
        if !skip {
            for i in 1..n {
                let e = self.bas[i];
                if e != 0 {
                    koy(
                        i,
                        e,
                        self.s1[i] & self.s1[i - 1],
                        self.s2[i] & self.s2[i - 1],
                    );
                }
            }
        }
        ctx.y1 = (ctx.y1 & !(m << kay)) | (self.s1[n - 1] << kay);
        ctx.y2 = (ctx.y2 & !(m << kay)) | (self.s2[n - 1] << kay);
    }
}

/// Bölünmüş bloğun iki yöndeki kenarları ve kare sınırına kırpılmış boyu (4×4).
struct TxDuzlem {
    w4: usize,
    h4: usize,
    dikey: TxKenar,
    yatay: TxKenar,
}

impl TxDuzlem {
    /// `decomp_tx` özyinelemesi (`lf_mask.c:39-77`): yaprak dönüşümleri iki düzleme ekler.
    fn yaprak(
        &mut self,
        from: usize,
        depth: usize,
        y0: usize,
        x0: usize,
        y_off: usize,
        x_off: usize,
        tx_masks: &[u16; 2],
    ) {
        // Kırpılmış alanın dışındaki dönüşümün kenarı ve bağlamı yoktur.
        if y0 >= self.h4 || x0 >= self.w4 {
            return;
        }
        let td = &t::TXFM_DIMENSIONS[from];
        let (tw, th) = (usize::from(td[0]), usize::from(td[1]));
        if from != 0 && depth <= 1 && (tx_masks[depth] >> (y_off * 4 + x_off)) & 1 != 0 {
            let sub = usize::from(td[6]);
            let (yarim_w, yarim_h) = (tw >> 1, th >> 1);
            let (yo, xo, dd) = (y_off * 2, x_off * 2, depth + 1);
            self.yaprak(sub, dd, y0, x0, yo, xo, tx_masks);
            if tw >= th {
                self.yaprak(sub, dd, y0, x0 + yarim_w, yo, xo + 1, tx_masks);
            }
            if th >= tw {
                self.yaprak(sub, dd, y0 + yarim_h, x0, yo + 1, xo, tx_masks);
                if tw >= th {
                    self.yaprak(
                        sub,
                        dd,
                        y0 + yarim_h,
                        x0 + yarim_w,
                        yo + 1,
                        xo + 1,
                        tx_masks,
                    );
                }
            }
            return;
        }
        let (x1, y1) = ((x0 + tw).min(self.w4), (y0 + th).min(self.h4));
        let (satirlar, sutunlar) = (alt_bitler(y1 - y0) << y0, alt_bitler(x1 - x0) << x0);
        self.dikey.ekle(x0, x1 - 1, satirlar, td[2].min(2));
        self.yatay.ekle(y0, y1 - 1, sutunlar, td[3].min(2));
    }
}

/// dönüşüm boyu başına sabitler (`TXFM_DIMENSIONS` + sınıf kısıtlamaları).
#[derive(Clone, Copy)]
struct LfTx {
    /// Luma sınıfı `min(lw, 2)` ve `min(lh, 2)`.
    tw: u8,
    th: u8,
    /// Kroma sınıfı `lw != 0`, `lh != 0`.
    ctw: u8,
    cth: u8,
    /// 4×4 adımları (`w`, `h`).
    hs: u8,
    vs: u8,
    /// Sınıf >= 1 / >= 2 tam maskeleri (sol/üst kenar).
    mw1: u32,
    mw2: u32,
    mh1: u32,
    mh2: u32,
    cmw: u32,
    cmh: u32,
}

const fn lf_tx_tablo() -> [LfTx; 32] {
    const D: [[u8; 4]; 19] = [
        [1, 1, 0, 0],
        [2, 2, 1, 1],
        [4, 4, 2, 2],
        [8, 8, 3, 3],
        [16, 16, 4, 4],
        [1, 2, 0, 1],
        [2, 1, 1, 0],
        [2, 4, 1, 2],
        [4, 2, 2, 1],
        [4, 8, 2, 3],
        [8, 4, 3, 2],
        [8, 16, 3, 4],
        [16, 8, 4, 3],
        [1, 4, 0, 2],
        [4, 1, 2, 0],
        [2, 8, 1, 3],
        [8, 2, 3, 1],
        [4, 16, 2, 4],
        [16, 4, 4, 2],
    ];
    let z = LfTx {
        tw: 0,
        th: 0,
        ctw: 0,
        cth: 0,
        hs: 1,
        vs: 1,
        mw1: 0,
        mw2: 0,
        mh1: 0,
        mh2: 0,
        cmw: 0,
        cmh: 0,
    };
    let mut o = [z; 32];
    let mut i = 0;
    while i < 19 {
        let (w, h, lw, lh) = (D[i][0], D[i][1], D[i][2], D[i][3]);
        let tw = if lw < 2 { lw } else { 2 };
        let th = if lh < 2 { lh } else { 2 };
        o[i] = LfTx {
            tw,
            th,
            ctw: (lw != 0) as u8,
            cth: (lh != 0) as u8,
            hs: w,
            vs: h,
            mw1: if tw >= 1 { !0 } else { 0 },
            mw2: if tw >= 2 { !0 } else { 0 },
            mh1: if th >= 1 { !0 } else { 0 },
            mh2: if th >= 2 { !0 } else { 0 },
            cmw: if lw != 0 { !0 } else { 0 },
            cmh: if lh != 0 { !0 } else { 0 },
        };
        i += 1;
    }
    o
}

static LFTX: [LfTx; 32] = lf_tx_tablo();

/// `mask_edges_intra` + `mask_edges_inter` (bölünmemiş) bit maskeleri
/// (`lf_mask.c:79-199`): blok kenarları bağlam bit kümelerinden sınıflandırılıp bölge
/// maskelerine OR'lanır; iç kenarlar tek OR'dur; bağlam tek maskeli güncellenir.
#[inline(always)]
fn bit_kenar(
    r: &mut Av1Filter,
    gx: usize,
    gy: usize,
    w4: usize,
    h4: usize,
    ic: bool,
    tx: usize,
    a: &mut LpfCtx,
    l: &mut LpfCtx,
) {
    let (bx4, by4) = (gx & 31, gy & 31);
    let td = &LFTX[tx & 31];
    let rows = alt_bitler(h4) << by4;
    let cols = alt_bitler(w4) << bx4;
    // sol kenar
    let g1 = l.y1 & rows & td.mw1;
    let g2 = l.y2 & rows & td.mw2;
    r.y[0][0][bx4] |= rows & !g1;
    r.y[0][1][bx4] |= g1 & !g2;
    r.y[0][2][bx4] |= g2;
    l.y1 = (l.y1 & !rows) | (rows & td.mw1);
    l.y2 = (l.y2 & !rows) | (rows & td.mw2);
    // üst kenar
    let g1 = a.y1 & cols & td.mh1;
    let g2 = a.y2 & cols & td.mh2;
    r.y[1][0][by4] |= cols & !g1;
    r.y[1][1][by4] |= g1 & !g2;
    r.y[1][2][by4] |= g2;
    a.y1 = (a.y1 & !cols) | (cols & td.mh1);
    a.y2 = (a.y2 & !cols) | (cols & td.mh2);
    if ic {
        let hstep = usize::from(td.hs);
        let tw = usize::from(td.tw);
        let mut x = hstep;
        while x < w4 {
            r.y[0][tw][(bx4 + x) & 31] |= rows;
            x += hstep;
        }
        let vstep = usize::from(td.vs);
        let th = usize::from(td.th);
        let mut y = vstep;
        while y < h4 {
            r.y[1][th][(by4 + y) & 31] |= cols;
            y += vstep;
        }
    }
}

/// `mask_edges_chroma` bit maskeleri (`lf_mask.c:200-262`); `cbx4/cby4` bölge içi
/// kroma 4×4 konumudur.
#[inline(always)]
fn bit_kenar_kroma(
    r: &mut Av1Filter,
    cbx4: usize,
    cby4: usize,
    w4: usize,
    h4: usize,
    skip_inter: bool,
    tx: usize,
    a: &mut LpfCtx,
    l: &mut LpfCtx,
) {
    let td = &LFTX[tx & 31];
    let rows = alt_bitler(h4) << cby4;
    let cols = alt_bitler(w4) << cbx4;
    let g = l.uv1 & rows & td.cmw;
    r.uv[0][0][cbx4 & 31] |= rows & !g;
    r.uv[0][1][cbx4 & 31] |= g;
    l.uv1 = (l.uv1 & !rows) | (rows & td.cmw);
    let g = a.uv1 & cols & td.cmh;
    r.uv[1][0][cby4 & 31] |= cols & !g;
    r.uv[1][1][cby4 & 31] |= g;
    a.uv1 = (a.uv1 & !cols) | (cols & td.cmh);
    if !skip_inter {
        let hstep = usize::from(td.hs);
        let tw = usize::from(td.ctw);
        let mut x = hstep;
        while x < w4 {
            r.uv[0][tw][(cbx4 + x) & 31] |= rows;
            x += hstep;
        }
        let vstep = usize::from(td.vs);
        let th = usize::from(td.cth);
        let mut y = vstep;
        while y < h4 {
            r.uv[1][th][(cby4 + y) & 31] |= cols;
            y += vstep;
        }
    }
}

/// `fill_level` satırları: sabit `W` hücre genişliği (tam açılır; yalnız saklama).
#[inline(always)]
fn fill_satirlar<const W: usize>(
    lv: &mut [[u8; 4]],
    stride: usize,
    h: usize,
    i0: usize,
    v0: u8,
    v1: u8,
) {
    for row in lv[..h * stride].chunks_exact_mut(stride) {
        let satir: &mut [[u8; 4]; W] = (&mut row[..W]).try_into().unwrap();
        for e in satir.iter_mut() {
            e[i0] = v0;
            e[i0 + 1] = v1;
        }
    }
}

/// Tanılama: FNV-1a 64 (varsayılan kapalı).
fn fnv_bytes(mut h: u64, b: &[u8]) -> u64 {
    for &v in b {
        h ^= u64::from(v);
        h = h.wrapping_mul(0x100_0000_01b3);
    }
    h
}

#[inline(always)]
pub(crate) fn trace_on() -> bool {
    #[cfg(feature = "std")]
    {
        static ON: OnceLock<bool> = OnceLock::new();
        *ON.get_or_init(|| std::env::var_os("AV1OXIDE_LF_TRACE").is_some())
    }
    #[cfg(not(feature = "std"))]
    {
        false
    }
}

impl LfFrame {
    fn trace_plane(
        &self,
        pic: &crate::decode::intra::PicWin<'_>,
        plane: usize,
        y_lo: usize,
        y_hi: usize,
    ) -> u64 {
        if plane >= 1 && !pic.has_chroma {
            return 0;
        }
        let w = if plane == 0 { pic.width } else { pic.cw };
        let h = if plane == 0 { pic.height } else { pic.ch };
        let (mut lo, mut hi) = (y_lo, y_hi);
        if plane >= 1 {
            lo = (lo + self.ss_ver) >> self.ss_ver;
            hi = (hi + self.ss_ver) >> self.ss_ver;
        }
        if hi > h {
            hi = h;
        }
        let row = w * pic.bpp;
        let mut acc = 0xcbf2_9ce4_8422_2325u64;
        for y in lo..hi {
            let off = pic.ofs(plane, y, 0);
            acc = fnv_bytes(acc, &pic.data[plane][off..off + row]);
        }
        acc
    }

    fn trace_masks(&self, y0: usize, count: usize) -> u64 {
        let m = self.luma_maske();
        let mut acc = 0xcbf2_9ce4_8422_2325u64;
        for gy in y0..y0 + count {
            for gx in 1..self.bw {
                acc = fnv_bytes(acc, &[m.code(0, gy, gx)]);
            }
            for gx in 0..self.bw {
                acc = fnv_bytes(acc, &[m.code(1, gy, gx)]);
            }
        }
        acc
    }

    /// Luma bit maskesi görünümü (kare geneli).
    fn luma_maske(&self) -> LfMask<'_> {
        LfMask::luma(&self.sbm, self.sbm_w)
    }

    fn trace_level(&self, y0: usize, count: usize) -> u64 {
        let mut acc = 0xcbf2_9ce4_8422_2325u64;
        for gy in y0..y0 + count {
            for gx in 0..self.bw {
                acc = fnv_bytes(acc, &self.level[gy * self.bw + gx]);
            }
        }
        acc
    }

    fn trace_dump(
        &self,
        pic: &crate::decode::intra::PicWin<'_>,
        frame_no: u32,
        sby: usize,
        stage: &str,
        y0: usize,
        count: usize,
    ) {
        if stage == "pre-cols" || stage == "pre-filter" {
            crate::trace_eprintln!(
                "TILE {} {} {} {:?} {:?}",
                frame_no,
                self.n_cols,
                self.n_rows,
                0,
                0
            );
            for gy in y0..y0 + count {
                let mut line = format!("MC {} {} {} {}", stage, frame_no, sby, gy);
                for gx in 1..self.bw {
                    let _ = core::fmt::Write::write_fmt(
                        &mut line,
                        format_args!(" {}", self.luma_maske().code(0, gy, gx)),
                    );
                }
                crate::trace_eprintln!("{line}");
                let mut line = format!("MR {} {} {} {}", stage, frame_no, sby, gy);
                for gx in 0..self.bw {
                    let _ = core::fmt::Write::write_fmt(
                        &mut line,
                        format_args!(" {}", self.luma_maske().code(1, gy, gx)),
                    );
                }
                crate::trace_eprintln!("{line}");
            }
        }
        if stage == "pre-cols" {
            for gy in y0..y0 + count {
                let mut line = format!("LV {} {} {} {}", stage, frame_no, sby, gy);
                for gx in 0..self.bw {
                    let e = self.level[gy * self.bw + gx];
                    let _ = core::fmt::Write::write_fmt(
                        &mut line,
                        format_args!(" {},{},{},{}", e[0], e[1], e[2], e[3]),
                    );
                }
                crate::trace_eprintln!("{line}");
            }
        }
        let mut lo = y0 * 4;
        let mut hi = (y0 + count) * 4;
        if stage.starts_with("post-rows") {
            lo = lo.saturating_sub(8);
            hi = (hi + 8).min((y0 + count) * 4);
        }
        crate::trace_eprintln!(
            "T {} {} {} off={} lv={},{},{},{} {:016x} {:016x} {:016x} lvl={:016x} msk={:016x}",
            frame_no,
            sby,
            stage,
            self.trace_off,
            self.trace_lv[0],
            self.trace_lv[1],
            self.trace_lv[2],
            self.trace_lv[3],
            self.trace_plane(pic, 0, lo, hi),
            self.trace_plane(pic, 1, lo, hi),
            self.trace_plane(pic, 2, lo, hi),
            self.trace_level(y0, count),
            self.trace_masks(y0, count)
        );
    }

    /// Kareyi dav1d sırasıyla süz: her SB satırında önce sütun (dikey)
    /// kenarlar, sonra satır (yatay) kenarlar; Y, U, V
    /// (`recon_tmpl.c:1987-2020,2099-2102`).
    pub fn apply(
        &mut self,
        pic: &mut crate::decode::intra::PicBuf,
        hdr: &FrameHeader,
        frame_no: u32,
        dsp: &LoopFilterDsp,
        butce: &crate::frame::butce::Butce,
        pool: &crate::thread::WorkerPool,
    ) -> crate::error::Result<()> {
        if hdr.loopfilter.level_y[0] == 0 && hdr.loopfilter.level_y[1] == 0 {
            return Ok(());
        }
        let start_of_tile_row = self.karo_satiri_baslari(hdr, butce)?;
        let has_chroma = pic.has_chroma;
        let uv_lvl = hdr.loopfilter.level_u != 0 || hdr.loopfilter.level_v != 0;
        let trace = trace_on() && frame_no < 12;
        #[cfg(all(feature = "std", not(target_arch = "wasm32")))]
        if pool.is_parallel()
            && !trace
            && self.sbh >= 4
            && self.bw.saturating_mul(self.bh) >= 16_384
            && self.apply_parallel_striped(
                pic,
                hdr,
                &start_of_tile_row,
                dsp,
                butce,
                pool,
                has_chroma && uv_lvl,
            )?
        {
            return Ok(());
        }
        if pool.is_parallel() && !trace && self.sbh > 0 && (has_chroma && uv_lvl) {
            return self.apply_parallel_planes(pic, hdr, &start_of_tile_row, dsp, butce, pool);
        }
        let mut win = pic.as_win();
        for sby in 0..self.sbh {
            self.satir_suz(
                &mut win,
                hdr,
                frame_no,
                dsp,
                sby,
                &start_of_tile_row,
                has_chroma,
                uv_lvl,
            );
        }
        if trace_on() && frame_no < 12 {
            crate::trace_eprintln!(
                "F {} off={} {:016x} {:016x} {:016x}",
                frame_no,
                self.trace_off,
                self.trace_plane(&win, 0, 0, win.height),
                self.trace_plane(&win, 1, 0, win.height),
                self.trace_plane(&win, 2, 0, win.height)
            );
        }
        Ok(())
    }

    #[cfg(all(feature = "std", not(target_arch = "wasm32")))]
    /// SB satırı `sby`nin seviye hücre aralıkları (luma, kroma satırları) ve kapsadığı
    /// `sbm` bölge satırı aralığı.
    fn satir_hucreleri(
        &self,
        sby: usize,
    ) -> (
        core::ops::Range<usize>,
        core::ops::Range<usize>,
        core::ops::Range<usize>,
    ) {
        let y0 = sby * self.sb_step;
        let count = (self.bh.saturating_sub(y0)).min(self.sb_step);
        let cy0 = y0 >> self.ss_ver;
        let cy1 = (y0 + count + self.ss_ver) >> self.ss_ver;
        let r0 = y0 >> 5;
        let r1 = ((y0 + count).max(y0 + 1) - 1) >> 5;
        (
            y0 * self.bw..(y0 + count) * self.bw,
            cy0 * self.cw..cy1 * self.cw,
            r0 * self.sbm_w..(r1 + 1) * self.sbm_w,
        )
    }

    #[cfg(all(feature = "std", not(target_arch = "wasm32")))]
    /// SB satırı `sby`nin seviyelerini ve bit maskesi bölgelerini `hedef`e kopyalar
    /// (SB satırı boru hattı: tüketici kendi `LfFrame`ine [`Self::satir_koy`] ile yükler).
    pub(crate) fn satir_al(&self, sby: usize, hedef: &mut LfSatir) {
        let (l, c, r) = self.satir_hucreleri(sby);
        hedef.level_y.clear();
        hedef
            .level_y
            .extend(self.level[l].iter().map(|e| [e[0], e[1]]));
        // Kroma seviyeleri luma ızgarasında `bw` adımlı, `cw` sütunlu satırlardır.
        hedef.level_uv.clear();
        for r in c.start / self.cw.max(1)..c.end / self.cw.max(1) {
            let t = r * self.bw;
            hedef
                .level_uv
                .extend(self.level[t..t + self.cw].iter().map(|e| [e[2], e[3]]));
        }
        hedef.sbm.clear();
        hedef.sbm.extend_from_slice(&self.sbm[r]);
    }

    #[cfg(all(feature = "std", not(target_arch = "wasm32")))]
    /// [`Self::satir_al`]ın tersi: `kaynak`taki SB satırı verisini bu çerçeveye yazar.
    pub(crate) fn satir_koy(&mut self, sby: usize, kaynak: &LfSatir) {
        let (l, c, r) = self.satir_hucreleri(sby);
        for (e, k) in self.level[l].iter_mut().zip(&kaynak.level_y) {
            e[0] = k[0];
            e[1] = k[1];
        }
        let cw = self.cw.max(1);
        for (i, r) in (c.start / cw..c.end / cw).enumerate() {
            let t = r * self.bw;
            for (e, k) in self.level[t..t + self.cw]
                .iter_mut()
                .zip(&kaynak.level_uv[i * self.cw..(i + 1) * self.cw])
            {
                e[2] = k[0];
                e[3] = k[1];
            }
        }
        self.sbm[r].copy_from_slice(&kaynak.sbm);
    }

    #[cfg(all(feature = "std", not(target_arch = "wasm32")))]
    /// Bir SB satırının hücre sayıları (`level`, kroma `level`, `sbm` bölgesi): tampon ayırmada.
    pub(crate) fn satir_hucre_sayilari(&self) -> (usize, usize, usize) {
        let (l, c, r) = self.satir_hucreleri(0);
        // sb64'te bir bölge satırı iki SB satırını kapsar: en çok iki bölge satırı.
        (l.len(), c.len(), r.len().max(self.sbm_w) * 2)
    }

    /// Karo sütun sınırında (`gx`) sütun kenarı sınıflarını `min(sınıf, lp)` yapar:
    /// `r0..r0 + n` bölge-yerel satırları (`lp[i]` = soldaki karonun sağ kenar sınıfı).
    fn tile_sutun_duzelt(&mut self, uv: bool, pos: usize, ri: usize, r0: usize, lp: &[u8]) {
        let (mut l0, mut l1, mut rows) = (0u32, 0u32, 0u32);
        for (i, &v) in lp.iter().enumerate() {
            let b = 1u32 << (r0 + i);
            rows |= b;
            l0 |= b * u32::from(v == 0);
            l1 |= b * u32::from(v == 1);
        }
        let r = &mut self.sbm[ri];
        if uv {
            let w = &mut r.uv[0];
            let (a, b) = (w[0][pos], w[1][pos]);
            let o1 = b & rows;
            let n1 = o1 & !l0;
            w[0][pos] = (a & !rows) | (rows & !n1);
            w[1][pos] = (b & !rows) | n1;
        } else {
            let w = &mut r.y[0];
            let (a, b, c) = (w[0][pos], w[1][pos], w[2][pos]);
            let o1 = b & rows;
            let o2 = c & rows;
            let n2 = o2 & !(l0 | l1);
            let n1 = (o1 & !l0) | (o2 & l1);
            w[0][pos] = (a & !rows) | (rows & !(n1 | n2));
            w[1][pos] = (b & !rows) | n1;
            w[2][pos] = (c & !rows) | n2;
        }
    }

    /// Karo satırı başı üst kenarı (`row_lpf` ile) düzeltir: bölge-yerel sütunlar
    /// `c0..c0 + lp.len()`, satır konumu `pos`.
    fn tile_satir_duzelt(&mut self, uv: bool, pos: usize, ri: usize, c0: usize, lp: &[u8]) {
        let (mut l0, mut l1, mut cols) = (0u32, 0u32, 0u32);
        for (i, &v) in lp.iter().enumerate() {
            let b = 1u32 << (c0 + i);
            cols |= b;
            l0 |= b * u32::from(v == 0);
            l1 |= b * u32::from(v == 1);
        }
        let r = &mut self.sbm[ri];
        if uv {
            let w = &mut r.uv[1];
            let (a, b) = (w[0][pos], w[1][pos]);
            let n1 = (b & cols) & !l0;
            w[0][pos] = (a & !cols) | (cols & !n1);
            w[1][pos] = (b & !cols) | n1;
        } else {
            let w = &mut r.y[1];
            let (a, b, c) = (w[0][pos], w[1][pos], w[2][pos]);
            let o1 = b & cols;
            let o2 = c & cols;
            let n2 = o2 & !(l0 | l1);
            let n1 = (o1 & !l0) | (o2 & l1);
            w[0][pos] = (a & !cols) | (cols & !(n1 | n2));
            w[1][pos] = (b & !cols) | n1;
            w[2][pos] = (c & !cols) | n2;
        }
    }

    /// SB satırı `sby` için karo sınırı süzgeç boyu düzeltmeleri (sütun ve satır).
    fn karo_duzelt(&mut self, hdr: &FrameHeader, sby: usize, tr: usize, has_chroma: bool) {
        let y0 = sby * self.sb_step;
        let count = (self.bh - y0).min(self.sb_step);
        // --- tile sütun sınırlarında filtre boyunu düzelt -----------------
        for tile_col in 1..self.n_cols {
            let gx = usize::from(hdr.tiling.col_start_sb[tile_col]) * self.sb_step;
            if gx >= self.bw {
                break;
            }
            let base = (tile_col - 1) * self.align_h + y0;
            let lp: Vec<u8> = self.tx_right_y[base..base + count].to_vec();
            let ri = self.sbm_dizin(gx, y0);
            self.tile_sutun_duzelt(false, gx & 31, ri, y0 & 31, &lp);
            if has_chroma {
                let cgx = gx >> self.ss_hor;
                let cy0 = y0 >> self.ss_ver;
                let ccount = ((y0 + count + self.ss_ver) >> self.ss_ver) - cy0;
                let base = (tile_col - 1) * (self.align_h >> self.ss_ver) + cy0;
                let lp: Vec<u8> = self.tx_right_uv[base..base + ccount].to_vec();
                let ri = self.sbm_dizin(gx, y0);
                let my = (32 >> self.ss_ver) - 1;
                self.tile_sutun_duzelt(true, cgx & ((32 >> self.ss_hor) - 1), ri, cy0 & my, &lp);
            }
        }
        // --- tile satırı başında üst kenarı düzelt -----------------------
        if tr != 0 {
            let prev = (tr - 1) * self.sb128w;
            for x in 0..self.sb128w {
                let w = 32.min(self.bw - x * 32);
                let ri = self.sbm_dizin(x * 32, y0);
                let lp: Vec<u8> = self.row_lpf_y[prev + x][..w].to_vec();
                self.tile_satir_duzelt(false, y0 & 31, ri, 0, &lp);
                if has_chroma {
                    let cw = (w + self.ss_hor) >> self.ss_hor;
                    let cgy = y0 >> self.ss_ver;
                    let lp: Vec<u8> = self.row_lpf_uv[prev + x][..cw].to_vec();
                    self.tile_satir_duzelt(true, cgy & ((32 >> self.ss_ver) - 1), ri, 0, &lp);
                }
            }
        }
    }

    /// Bir SB satırının (`sby`) deblocking'i: karo sınırı maske düzeltmeleri,
    /// ardından luma ve kroma dikey/yatay kenarlar (`apply` döngüsünün gövdesi;
    /// SB satırı boru hattı da satır satır çağırır). Satır `sby` yalnız kendi
    /// satırlarını ve bir üstteki satırın alt altı pikselini değiştirir.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn satir_suz(
        &mut self,
        pic: &mut crate::decode::intra::PicWin<'_>,
        hdr: &FrameHeader,
        frame_no: u32,
        dsp: &LoopFilterDsp,
        sby: usize,
        start_of_tile_row: &[u8],
        has_chroma: bool,
        uv_lvl: bool,
    ) {
        let y0 = sby * self.sb_step;
        let count = (self.bh - y0).min(self.sb_step);
        let trace = trace_on() && frame_no < 12;
        if trace {
            self.trace_dump(pic, frame_no, sby, "pre-cols", y0, count);
        }
        if self.n_cols > 1 || usize::from(start_of_tile_row[sby]) != 0 {
            self.karo_duzelt(hdr, sby, usize::from(start_of_tile_row[sby]), has_chroma);
        }
        // --- sütun (dikey) kenarlar, Y -----------------------------------
        if trace {
            self.trace_dump(pic, frame_no, sby, "pre-filter", y0, count);
        }
        // F3c: kenar kümeleri `loop_filter_sb[düzlem][yön]` yuvalarından
        // süzülür (dav1d `lf_apply_tmpl.c` `filter_plane_{cols,rows}_{y,uv}`).
        let (bw, cw) = (self.bw, self.cw);
        // Pencere tabanı (4×4 satır birimi): pencere `row0` satırından başlar; maske, seviye ve hedef
        // dilim aynı tabana göre yeniden tabanlanır (`row0 == 0`: değişiklik yok).
        let lb = pic.row0[0] / 4;
        let cb = pic.row0[1] / 4;
        debug_assert!(pic.row0[0].is_multiple_of(4) && pic.row0[1].is_multiple_of(4));
        let ym = LfMask::luma(&self.sbm, self.sbm_w);
        let uvm = LfMask::kroma(
            &self.sbm,
            self.sbm_w,
            self.ss_hor as u32,
            self.ss_ver as u32,
        );
        crate::dsp::profil_olc!(
            LoopFilterSb,
            dsp.run(
                0,
                0,
                &mut *pic.data[0],
                pic.stride[0],
                ym.tabanli(lb),
                &self.level[lb * bw..],
                bw,
                0,
                &self.lim,
                bw,
                y0 - lb,
                count,
            )
        );
        if trace {
            self.trace_dump(pic, frame_no, sby, "post-cols", y0, count);
        }
        crate::dsp::profil_olc!(
            LoopFilterSb,
            dsp.run(
                0,
                1,
                &mut *pic.data[0],
                pic.stride[0],
                ym.tabanli(lb),
                &self.level[lb * bw..],
                bw,
                1,
                &self.lim,
                bw,
                y0 - lb,
                count,
            )
        );
        if trace {
            self.trace_dump(pic, frame_no, sby, "post-rows-y", y0, count);
        }
        if !has_chroma || !uv_lvl {
            return;
        }
        let cy0 = y0 >> self.ss_ver;
        let ccount = ((y0 + count + self.ss_ver) >> self.ss_ver) - cy0;
        // Kroma: U ([2]) ve V ([3]) ayrı düzlemlerdir; eski döngü kenar
        // başına iki düzlemi sırayla süzüyordu, düzlemler birbirinden
        // bağımsız olduğundan düzlem başına çağrı aynı sonucu verir.
        for pl in 1..3 {
            crate::dsp::profil_olc!(
                LoopFilterSb,
                dsp.run(
                    1,
                    0,
                    &mut *pic.data[pl],
                    pic.stride[1],
                    uvm.tabanli(cb),
                    &self.level[cb * bw..],
                    bw,
                    pl + 1,
                    &self.lim,
                    cw,
                    cy0 - cb,
                    ccount,
                )
            );
        }
        for pl in 1..3 {
            crate::dsp::profil_olc!(
                LoopFilterSb,
                dsp.run(
                    1,
                    1,
                    &mut *pic.data[pl],
                    pic.stride[1],
                    uvm.tabanli(cb),
                    &self.level[cb * bw..],
                    bw,
                    pl + 1,
                    &self.lim,
                    cw,
                    cy0 - cb,
                    ccount,
                )
            );
        }
        if trace {
            self.trace_dump(pic, frame_no, sby, "post-rows", y0, count);
        }
    }

    /// `start_of_tile_row` (`decode.c:2769-2775`): SB satırı başına karo satırı
    /// numarası (karo satırının ilk SB satırında), aksi hâlde 0.
    pub(crate) fn karo_satiri_baslari<'b>(
        &self,
        hdr: &FrameHeader,
        butce: &'b crate::frame::butce::Butce,
    ) -> crate::error::Result<crate::frame::butce::Gecici<'b, u8>> {
        let mut start_of_tile_row = butce.gecici(self.sbh, 0u8)?;
        let mut sby = 0usize;
        for tr in 0..self.n_rows {
            if sby < self.sbh {
                start_of_tile_row[sby] = tr as u8;
                sby += 1;
            }
            let end = usize::from(hdr.tiling.row_start_sb[tr + 1]).min(self.sbh);
            while sby < end {
                start_of_tile_row[sby] = 0;
                sby += 1;
            }
        }
        Ok(start_of_tile_row)
    }

    /// Karo sütun ve satır sınırlarındaki filtre boyu maske düzeltmelerini uygular.
    fn fixup_tile_boundaries(
        &mut self,
        hdr: &FrameHeader,
        start_of_tile_row: &[u8],
        has_chroma: bool,
    ) {
        if self.n_cols <= 1 && self.n_rows <= 1 {
            return;
        }
        for (sby, &tr_raw) in start_of_tile_row.iter().enumerate().take(self.sbh) {
            self.karo_duzelt(hdr, sby, usize::from(tr_raw), has_chroma);
        }
    }

    /// Büyük karelerde (`bw * bh >= 16_384`, `sbh >= 4`) `Y`, `U` ve `V`
    /// düzlemlerini `split_at_mut` ile sıfır-kopya, sıfır-ekstra-RAM SB satır
    /// şeritlerine bölerek paralel süzer (`5.C.1`).
    ///
    /// Her şerit kendi `[y0..y1]` aralığında tüm dikey kenarları (`h`) ve üst
    /// şerit sınırına dokunmayan iç yatay kenarları (`v`, `y0 == 0` hariç ilk
    /// `2` 4×4 satır atlanır) süzüp ardından tüm şeritler bittiğinde yalnızca
    /// `y0..min(y0 + 2, bh)` dikiş kenarlarını tamamlar. AV1 dönüşüm bloğu
    /// bölme kısıtı gereği iki farklı yatay kenarın destek pikselleri çakışmaz;
    /// çıktı tek-iş-parçacıklı sıralamayla bit-birebir özdeştir.
    #[cfg(all(feature = "std", not(target_arch = "wasm32")))]
    #[allow(clippy::too_many_arguments)]
    fn apply_parallel_striped(
        &mut self,
        pic: &mut crate::decode::intra::PicBuf,
        hdr: &FrameHeader,
        start_of_tile_row: &[u8],
        dsp: &LoopFilterDsp,
        butce: &crate::frame::butce::Butce,
        pool: &crate::thread::WorkerPool,
        do_chroma: bool,
    ) -> crate::error::Result<bool> {
        let ch = (self.bh + self.ss_ver) >> self.ss_ver;
        let y_stride = pic.stride[0];
        let uv_stride = pic.stride[1];
        if pic.data[0].len() < self.bh * 4 * y_stride {
            return Ok(false);
        }
        if do_chroma
            && (pic.data[1].len() < ch * 4 * uv_stride || pic.data[2].len() < ch * 4 * uv_stride)
        {
            return Ok(false);
        }

        let guard = pool.acquire_scope_workers(pool.n_threads().saturating_sub(1));
        let total_threads = guard.total_threads();
        if total_threads <= 1 {
            return Ok(false);
        }

        self.fixup_tile_boundaries(hdr, start_of_tile_row, pic.has_chroma);

        struct StripJob<'a> {
            pl: usize,
            stride: usize,
            dst: &'a mut [u8],
            y0: usize,
            rows: usize,
        }

        let sbh = self.sbh;
        let sb_step = self.sb_step;
        let bw = self.bw;
        let bh = self.bh;
        let cw = self.cw;
        let ss_ver = self.ss_ver;
        let lim = self.lim;

        let y_bands = (sbh / 2).clamp(2, (total_threads * 2).min(sbh));
        let uv_bands = (sbh / 4).clamp(2, total_threads.min(sbh));

        struct LfStripedBudgetGuard<'a> {
            butce: &'a crate::frame::butce::Butce,
            bytes: usize,
        }
        impl Drop for LfStripedBudgetGuard<'_> {
            fn drop(&mut self) {
                self.butce.birak(self.bytes);
            }
        }
        let jobs_cap = y_bands + if do_chroma { uv_bands * 2 } else { 0 };
        let striped_meta_bytes = jobs_cap
            .saturating_mul(core::mem::size_of::<StripJob<'_>>())
            .saturating_add(
                (y_bands + uv_bands).saturating_mul(core::mem::size_of::<(usize, usize)>()),
            );
        butce.ayir(striped_meta_bytes)?;
        let _striped_guard = LfStripedBudgetGuard {
            butce,
            bytes: striped_meta_bytes,
        };
        let mut jobs: Vec<StripJob<'_>> = Vec::new();
        jobs.try_reserve_exact(jobs_cap)
            .map_err(|_| crate::error::Error::AllocationFailed {
                requested: jobs_cap * core::mem::size_of::<StripJob<'_>>(),
            })?;
        let mut y_seams: Vec<(usize, usize)> = Vec::new();
        y_seams
            .try_reserve_exact(y_bands)
            .map_err(|_| crate::error::Error::AllocationFailed {
                requested: y_bands * core::mem::size_of::<(usize, usize)>(),
            })?;
        let mut uv_seams: Vec<(usize, usize)> = Vec::new();
        uv_seams.try_reserve_exact(uv_bands).map_err(|_| {
            crate::error::Error::AllocationFailed {
                requested: uv_bands * core::mem::size_of::<(usize, usize)>(),
            }
        })?;

        let [y_plane, u_plane, v_plane] = &mut pic.data;

        // Önce kroma (U ve V), sonra luma (Y) eklenir; işçiler `pop()` ile
        // sondan çektiğinde en ağır Y şeritleri ilk başlar (düşük kuyruk gecikmesi).
        if do_chroma {
            for (pl_idx, plane_vec) in [
                (1usize, u_plane.as_mut_slice()),
                (2usize, v_plane.as_mut_slice()),
            ] {
                let mut rem = plane_vec;
                for b in 0..uv_bands {
                    let sby0 = (b * sbh) / uv_bands;
                    let sby1 = ((b + 1) * sbh) / uv_bands;
                    if sby0 >= sby1 {
                        continue;
                    }
                    let y0 = (sby0 * sb_step).min(bh);
                    let cy0 = y0 >> ss_ver;
                    let cy1 = if sby1 == sbh {
                        ch
                    } else {
                        ((sby1 * sb_step).min(bh)) >> ss_ver
                    };
                    if cy0 >= cy1 {
                        continue;
                    }
                    let crows = cy1 - cy0;
                    let split_bytes = if sby1 == sbh {
                        rem.len()
                    } else {
                        crows * 4 * uv_stride
                    };
                    let (band, rest) = rem.split_at_mut(split_bytes);
                    rem = rest;
                    if pl_idx == 1 && cy0 > 0 {
                        uv_seams.push((cy0, 2.min(ch - cy0)));
                    }
                    jobs.push(StripJob {
                        pl: pl_idx,
                        stride: uv_stride,
                        dst: band,
                        y0: cy0,
                        rows: crows,
                    });
                }
            }
        }

        {
            let mut rem = y_plane.as_mut_slice();
            for b in 0..y_bands {
                let sby0 = (b * sbh) / y_bands;
                let sby1 = ((b + 1) * sbh) / y_bands;
                if sby0 >= sby1 {
                    continue;
                }
                let y0 = (sby0 * sb_step).min(bh);
                let y1 = if sby1 == sbh {
                    bh
                } else {
                    (sby1 * sb_step).min(bh)
                };
                if y0 >= y1 {
                    continue;
                }
                let rows = y1 - y0;
                let split_bytes = if sby1 == sbh {
                    rem.len()
                } else {
                    rows * 4 * y_stride
                };
                let (band, rest) = rem.split_at_mut(split_bytes);
                rem = rest;
                if y0 > 0 {
                    y_seams.push((y0, 2.min(bh - y0)));
                }
                jobs.push(StripJob {
                    pl: 0,
                    stride: y_stride,
                    dst: band,
                    y0,
                    rows,
                });
            }
        }

        let level = self.level.as_slice();
        let ym = LfMask::luma(&self.sbm, self.sbm_w);
        let uvm = LfMask::kroma(
            &self.sbm,
            self.sbm_w,
            self.ss_hor as u32,
            self.ss_ver as u32,
        );

        let n_jobs = jobs.len();
        let queue = crate::sync::Mutex::new(jobs);
        let run_worker = || loop {
            let Some(job) = queue.lock().pop() else {
                break;
            };
            if job.pl == 0 {
                let mask = ym.tabanli(job.y0);
                let lvl = &level[job.y0 * bw..];
                crate::dsp::profil_olc!(
                    LoopFilterSb,
                    dsp.run(
                        0, 0, job.dst, job.stride, mask, lvl, bw, 0, &lim, bw, 0, job.rows
                    )
                );
                let skip = if job.y0 == 0 { 0 } else { 2 };
                if job.rows > skip {
                    crate::dsp::profil_olc!(
                        LoopFilterSb,
                        dsp.run(
                            0,
                            1,
                            job.dst,
                            job.stride,
                            mask,
                            lvl,
                            bw,
                            1,
                            &lim,
                            bw,
                            skip,
                            job.rows - skip,
                        )
                    );
                }
            } else {
                let mask = uvm.tabanli(job.y0);
                let lvl = &level[job.y0 * bw..];
                crate::dsp::profil_olc!(
                    LoopFilterSb,
                    dsp.run(
                        1,
                        0,
                        job.dst,
                        job.stride,
                        mask,
                        lvl,
                        bw,
                        job.pl + 1,
                        &lim,
                        cw,
                        0,
                        job.rows,
                    )
                );
                let skip = if job.y0 == 0 { 0 } else { 2 };
                if job.rows > skip {
                    crate::dsp::profil_olc!(
                        LoopFilterSb,
                        dsp.run(
                            1,
                            1,
                            job.dst,
                            job.stride,
                            mask,
                            lvl,
                            bw,
                            job.pl + 1,
                            &lim,
                            cw,
                            skip,
                            job.rows - skip,
                        )
                    );
                }
            }
        };

        let n_spawn = total_threads.min(n_jobs).saturating_sub(1);
        let scope_failed = pool.scoped_run(n_spawn, &run_worker);
        drop(queue);
        drop(guard);
        if scope_failed {
            return Err(crate::error::Error::InvalidState(
                "paralel işçi görevi panikledi",
            ));
        }

        // Aşama 2: Şerit sınırlarındaki 2 adet 4×4 satırlık yatay kenar dikişleri.
        for &(sy, scount) in &y_seams {
            crate::dsp::profil_olc!(
                LoopFilterSb,
                dsp.run(
                    0,
                    1,
                    &mut pic.data[0],
                    y_stride,
                    LfMask::luma(&self.sbm, self.sbm_w),
                    &self.level,
                    bw,
                    1,
                    &lim,
                    bw,
                    sy,
                    scount,
                )
            );
        }
        if do_chroma {
            for pl in 1..3 {
                for &(scy, scount) in &uv_seams {
                    crate::dsp::profil_olc!(
                        LoopFilterSb,
                        dsp.run(
                            1,
                            1,
                            &mut pic.data[pl],
                            uv_stride,
                            LfMask::kroma(
                                &self.sbm,
                                self.sbm_w,
                                self.ss_hor as u32,
                                self.ss_ver as u32,
                            ),
                            &self.level,
                            bw,
                            pl + 1,
                            &lim,
                            cw,
                            scy,
                            scount,
                        )
                    );
                }
            }
        }
        Ok(true)
    }

    /// Karo sınırı maske düzeltmelerini uyguladıktan sonra `Y`, `U` ve `V`
    /// düzlemlerini sıfır-kopya (`core::mem::take(&mut pic.data[pl])`) olarak
    /// `WorkerPool` üzerinde paralel süzer (`F8b-3`).
    fn apply_parallel_planes(
        &mut self,
        pic: &mut crate::decode::intra::PicBuf,
        hdr: &FrameHeader,
        start_of_tile_row: &[u8],
        dsp: &LoopFilterDsp,
        butce: &crate::frame::butce::Butce,
        pool: &crate::thread::WorkerPool,
    ) -> crate::error::Result<()> {
        use alloc::sync::Arc;

        self.fixup_tile_boundaries(hdr, start_of_tile_row, pic.has_chroma);

        struct PlaneLfJob {
            pl: usize,
            stride: usize,
            data: Vec<u8>,
        }
        struct LfPlanesBudgetGuard<'a> {
            butce: &'a crate::frame::butce::Butce,
            bytes: usize,
        }
        impl Drop for LfPlanesBudgetGuard<'_> {
            fn drop(&mut self) {
                self.butce.birak(self.bytes);
            }
        }

        let planes_meta_bytes = 3
            * (core::mem::size_of::<PlaneLfJob>()
                + core::mem::size_of::<crate::sync::Mutex<Option<PlaneLfJob>>>())
            + 5 * 64;
        butce.ayir(planes_meta_bytes)?;
        let _planes_guard = LfPlanesBudgetGuard {
            butce,
            bytes: planes_meta_bytes,
        };

        let mut jobs: Vec<PlaneLfJob> = Vec::new();
        jobs.try_reserve_exact(3)
            .map_err(|_| crate::error::Error::AllocationFailed {
                requested: 3 * core::mem::size_of::<PlaneLfJob>(),
            })?;
        jobs.push(PlaneLfJob {
            pl: 0,
            stride: pic.stride[0],
            data: core::mem::take(&mut pic.data[0]),
        });
        jobs.push(PlaneLfJob {
            pl: 1,
            stride: pic.stride[1],
            data: core::mem::take(&mut pic.data[1]),
        });
        jobs.push(PlaneLfJob {
            pl: 2,
            stride: pic.stride[1],
            data: core::mem::take(&mut pic.data[2]),
        });

        let level_arc = Arc::new(core::mem::take(&mut self.level));
        let sbm_arc = Arc::new(core::mem::take(&mut self.sbm));
        let dsp_w = *dsp;
        let (sbm_w, ss_hor) = (self.sbm_w, self.ss_hor as u32);
        let (bw, bh, cw) = (self.bw, self.bh, self.cw);
        let (sbh, sb_step, ss_ver) = (self.sbh, self.sb_step, self.ss_ver);
        let lim = self.lim;

        let lvl_w = Arc::clone(&level_arc);
        let sbm_w_arc = Arc::clone(&sbm_arc);

        let res = pool.execute_tasks(&mut jobs, move |_wid, _idx, job: &mut PlaneLfJob| {
            let ym = LfMask::luma(&sbm_w_arc, sbm_w);
            let uvm = LfMask::kroma(&sbm_w_arc, sbm_w, ss_hor, ss_ver as u32);
            if job.pl == 0 {
                for sby in 0..sbh {
                    let y0 = sby * sb_step;
                    let count = (bh - y0).min(sb_step);
                    crate::dsp::profil_olc!(
                        LoopFilterSb,
                        dsp_w.run(
                            0,
                            0,
                            &mut job.data,
                            job.stride,
                            ym,
                            &lvl_w,
                            bw,
                            0,
                            &lim,
                            bw,
                            y0,
                            count,
                        )
                    );
                    crate::dsp::profil_olc!(
                        LoopFilterSb,
                        dsp_w.run(
                            0,
                            1,
                            &mut job.data,
                            job.stride,
                            ym,
                            &lvl_w,
                            bw,
                            1,
                            &lim,
                            bw,
                            y0,
                            count,
                        )
                    );
                }
            } else {
                let pl = job.pl;
                for sby in 0..sbh {
                    let y0 = sby * sb_step;
                    let count = (bh - y0).min(sb_step);
                    let cy0 = y0 >> ss_ver;
                    let ccount = ((y0 + count + ss_ver) >> ss_ver) - cy0;
                    crate::dsp::profil_olc!(
                        LoopFilterSb,
                        dsp_w.run(
                            1,
                            0,
                            &mut job.data,
                            job.stride,
                            uvm,
                            &lvl_w,
                            bw,
                            pl + 1,
                            &lim,
                            cw,
                            cy0,
                            ccount,
                        )
                    );
                    crate::dsp::profil_olc!(
                        LoopFilterSb,
                        dsp_w.run(
                            1,
                            1,
                            &mut job.data,
                            job.stride,
                            uvm,
                            &lvl_w,
                            bw,
                            pl + 1,
                            &lim,
                            cw,
                            cy0,
                            ccount,
                        )
                    );
                }
            }
            Ok(())
        });

        for job in jobs {
            pic.data[job.pl] = job.data;
        }
        self.level = Arc::try_unwrap(level_arc).map_err(|_| {
            crate::error::Error::InvalidState(
                "paralel loopfilter level referansı serbest bırakılmadı",
            )
        })?;
        self.sbm = Arc::try_unwrap(sbm_arc).map_err(|_| {
            crate::error::Error::InvalidState(
                "paralel loopfilter sbm referansı serbest bırakılmadı",
            )
        })?;
        res
    }
}

#[cfg(all(test, feature = "std"))]
mod loopfilter_oracle_tests {
    //! S2c.1 çekirdek oracle differential'ı (`scripts/oracle/run_loopfilter_oracle.sh`).
    //!
    //! C oracle'ının ürettiği girdi dosyasını okur, aynı SB işlevlerini Rust
    //! çekirdeğiyle çalıştırır ve `loopfilter-rust.bin` yazar. Karşılaştırma
    //! betikte SHA-256 ile yapılır.

    use super::*;
    use crate::dsp::scalar::lf::loop_filter;

    fn run_sb(
        func: usize,
        data: &mut [u8],
        offp: usize,
        stride: isize,
        vmask: &[u32; 4],
        l: &[[u8; 4]],
        b4_stride: isize,
        lim: &LimLut,
        hw: usize,
        bpp: usize,
        bdmin: u32,
        maxpx: i32,
    ) {
        let vm = vmask[0] | vmask[1] | vmask[2];
        let uv = func >= 2;
        let h = func & 1 == 0;
        let mut off: isize = offp as isize;
        let mut li: isize = 32;
        let mut bit: u32 = 1;
        while vm & !(bit - 1) != 0 {
            if vm & bit != 0 {
                let lv = if h {
                    let a = l[li as usize][0];
                    if a != 0 { a } else { l[(li - 1) as usize][0] }
                } else {
                    let a = l[li as usize][0];
                    if a != 0 {
                        a
                    } else {
                        l[(li - b4_stride) as usize][0]
                    }
                };
                if lv != 0 {
                    let idx = if vmask[2] & bit != 0 {
                        2
                    } else {
                        usize::from(vmask[1] & bit != 0)
                    };
                    let wd = if uv { 4 + 2 * idx } else { 4 << idx };
                    let (sa, sb) = if h {
                        (stride, bpp as isize)
                    } else {
                        (bpp as isize, stride)
                    };
                    assert!(
                        off - 4 * sb >= 0 && off + 4 * sb < data.len() as isize,
                        "func={func} hw={hw} off={off} sb={sb} len={}",
                        data.len()
                    );
                    let _ = maxpx;
                    let (e, i, hh) = (lim.e[lv as usize], lim.i[lv as usize], i32::from(lv >> 4));
                    match bdmin {
                        0 => loop_filter::<8>(data, off, sa, sb, wd, e, i, hh),
                        2 => loop_filter::<10>(data, off, sa, sb, wd, e, i, hh),
                        _ => loop_filter::<12>(data, off, sa, sb, wd, e, i, hh),
                    }
                }
            }
            bit <<= 1;
            if h {
                off += 4 * stride;
                li += b4_stride;
            } else {
                off += 4 * bpp as isize;
                li += 1;
            }
        }
    }

    /// Oracle sürücüsündeki `lut` (seviye başına sharp = L & 7).
    fn oracle_lut() -> LimLut {
        let mut lut = LimLut::default();
        for level in 0..64i32 {
            let sharp = level & 7;
            let mut limit = level;
            if sharp > 0 {
                limit >>= (sharp + 3) >> 2;
                limit = limit.min(9 - sharp);
            }
            limit = limit.max(1);
            lut.i[level as usize] = limit;
            lut.e[level as usize] = 2 * (level + 2) + limit;
        }
        lut
    }

    #[test]
    fn loopfilter_oracle() {
        let Ok(dir) = std::env::var("LOOPFILTER_ORACLE_OUT") else {
            return;
        };
        let base = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let dir = base.join(&dir);
        let input = std::fs::read(dir.join("loopfilter-input.bin")).expect("girdi");
        let mut out = Vec::with_capacity(input.len());
        let mut p = 0usize;
        let mut calls = 0usize;
        while p + 12 <= input.len() {
            let h0u = u32::from_le_bytes([input[p], input[p + 1], input[p + 2], input[p + 3]]);
            let h1u = u32::from_le_bytes([input[p + 4], input[p + 5], input[p + 6], input[p + 7]]);
            let stride = usize::from(u16::from_le_bytes([input[p + 8], input[p + 9]]));
            let offp = usize::from(u16::from_le_bytes([input[p + 10], input[p + 11]]));
            p += 12;
            let bd = (h0u & 0xff) as usize;
            let func = ((h0u >> 8) & 0xff) as usize;
            let _wd = (h0u >> 16) as usize;
            let pattern = ((h1u >> 8) & 0xff) as usize;
            let n = (h1u >> 16) as usize;
            let _ = pattern;
            let mut vmask = [0u32; 4];
            for v in vmask.iter_mut() {
                *v = u32::from_le_bytes([input[p], input[p + 1], input[p + 2], input[p + 3]]);
                p += 4;
            }
            let lsize = usize::from(u16::from_le_bytes([input[p], input[p + 1]]));
            p += 2;
            let lb = &input[p..p + lsize];
            p += lsize;
            let bpp = if bd > 8 { 2 } else { 1 };
            let plane_len = 64 * 64 * bpp;
            let mut plane = input[p..p + plane_len].to_vec();
            p += plane_len;
            let mut l = [[0u8; 4]; 544];
            for (i, e) in l.iter_mut().enumerate() {
                e.copy_from_slice(&lb[i * 4..i * 4 + 4]);
            }
            let lim = oracle_lut();
            run_sb(
                func,
                plane.as_mut_slice(),
                offp,
                stride as isize,
                &vmask,
                &l,
                32,
                &lim,
                n,
                bpp,
                (bd as u32) - 8,
                (1i32 << bd) - 1,
            );
            out.extend_from_slice(&h0u.to_le_bytes());
            out.extend_from_slice(&h1u.to_le_bytes());
            out.extend_from_slice(&(stride as u16).to_le_bytes());
            out.extend_from_slice(&(offp as u16).to_le_bytes());
            for v in vmask {
                out.extend_from_slice(&v.to_le_bytes());
            }
            out.extend_from_slice(&(lsize as u16).to_le_bytes());
            out.extend_from_slice(lb);
            out.extend_from_slice(&plane);
            calls += 1;
        }
        std::fs::write(dir.join("loopfilter-rust.bin"), &out).expect("çıktı");
        println!("[loopfilter] {calls} çağrı");
        assert!(calls >= 1);
    }
}

#[cfg(test)]
#[cfg(all(feature = "std", not(target_arch = "wasm32")))]
mod fork_yeniden_kullanim_testleri {
    use super::*;
    use alloc::vec;

    /// Havuzdan dönen kirli `level`/`sbm` tamponları sıfırlanır: çatal, taze ayrılandan ayırt edilemez.
    #[test]
    fn kirli_tamponlu_cati_taze_catalla_ayni() {
        let butce = crate::frame::butce::Butce::sinirsiz();
        let h = FrameHeader::default();
        let lf = LfFrame::new(&h, 256, 128, 1, 1, false, &butce).expect("lf");
        let (n_seviye, n_maske) = lf.fork_uzunluklari(0, 32, 0, 64);
        let taze = lf.fork_for_tile(0, 32, 0, 64).expect("taze");
        assert_eq!(taze.level.len(), n_seviye);
        assert_eq!(taze.sbm.len(), n_maske);
        // Daha büyük kapasiteli, kirli tamponlar.
        let kirli_seviye = vec![[9u8; 4]; n_seviye + 50];
        let kirli_maske = vec![Av1Filter::SIFIR; n_maske + 3];
        let yeniden = lf
            .fork_for_tile_seviyeli(0, 32, 0, 64, kirli_seviye, kirli_maske)
            .expect("yeniden");
        assert_eq!(yeniden.level, taze.level);
        assert_eq!(yeniden.sbm.len(), taze.sbm.len());
        // Yetersiz kapasiteli tampon yeni ayırmaya düşer.
        let kucuk = lf
            .fork_for_tile_seviyeli(0, 32, 0, 64, vec![[1u8; 4]; 1], Vec::new())
            .expect("kucuk");
        assert_eq!(kucuk.level, taze.level);
    }
}

#[cfg(test)]
mod seviye_paketleme_testleri {
    use super::*;
    use alloc::vec;
    use alloc::vec::Vec;

    /// `create_mask_intra/inter` paketli `u32` seviyeyi doğru açar: luma hücreleri
    /// bayt 0/1, kroma hücreleri bayt 2/3 (`create_lf_mask` paketlemesinin sözleşmesi).
    #[test]
    fn paketli_seviye_hucrelere_dogru_yazilir() {
        let butce = crate::frame::butce::Butce::sinirsiz();
        let h = FrameHeader::default();
        let lv = u32::from_le_bytes([11, 22, 33, 44]);
        for inter in [false, true] {
            let mut lf = LfFrame::new(&h, 16, 16, 1, 1, false, &butce).expect("lf");
            let (mut ay, mut ly) = (LpfCtx::BASLANGIC, LpfCtx::BASLANGIC);
            // 8x8 blok (4x4 birim cinsinden 2x2).
            let bs = (0..22u8)
                .find(|&k| t::BLOCK_DIMENSIONS[usize::from(k)][..2] == [2, 2])
                .expect("8x8");
            let b_dim = t::BLOCK_DIMENSIONS[usize::from(bs)];
            let (w4, h4) = (usize::from(b_dim[0]), usize::from(b_dim[1]));
            assert_eq!((w4, h4), (2, 2));
            if inter {
                lf.create_mask_inter(
                    0,
                    0,
                    16,
                    16,
                    bs,
                    false,
                    0,
                    &[0, 0],
                    0,
                    lv,
                    &mut ay,
                    &mut ly,
                    true,
                );
            } else {
                lf.create_mask_intra(0, 0, 16, 16, bs, 0, 0, lv, &mut ay, &mut ly, true);
            }
            for y in 0..h4 {
                for x in 0..w4 {
                    assert_eq!(lf.level[y * lf.stride_y + x][..2], [11, 22], "luma");
                }
            }
            assert_eq!(lf.level[0][2..], [33, 44], "kroma");
        }
    }

    /// Bayt maskesi modeli (bit maskelerinden önceki yazıcıların birebir kopyası): eleman
    /// başına indisli, açık ve basit. Bit yazıcıları bunun `bayta_ac` çıktısıyla karşılaştırılır.
    #[allow(dead_code)]
    struct BaytModel {
        w4: usize,
        h4: usize,
        ycol: Vec<u8>,
        yrow: Vec<u8>,
        ucol: Vec<u8>,
        urow: Vec<u8>,
        cw: usize,
    }

    impl BaytModel {
        fn new(w4: usize, h4: usize, ss: usize) -> Self {
            let (cw, ch) = ((w4 + ss) >> ss, (h4 + ss) >> ss);
            Self {
                w4,
                h4,
                ycol: vec![0; w4 * h4],
                yrow: vec![0; w4 * h4],
                ucol: vec![0; cw * ch],
                urow: vec![0; cw * ch],
                cw,
            }
        }

        /// `mask_edges_intra` / `mask_edges_inter` (bölünmüş dâhil) bayt modeli.
        fn luma(
            &mut self,
            gx: usize,
            gy: usize,
            w4: usize,
            h4: usize,
            intra: bool,
            skip: bool,
            max_tx: usize,
            tx_masks: &[u16; 2],
            a: &mut [u8; 32],
            l: &mut [u8; 32],
        ) {
            let (bx4, by4) = (gx & 31, gy & 31);
            let td = &t::TXFM_DIMENSIONS[max_tx];
            let stride = self.w4;
            if intra || (tx_masks[0] | tx_masks[1]) == 0 {
                let (twl4c, thl4c) = (td[2].min(2), td[3].min(2));
                for y in 0..h4 {
                    self.ycol[(gy + y) * stride + gx] = twl4c.min(l[by4 + y]) + 1;
                    l[by4 + y] = twl4c;
                }
                for x in 0..w4 {
                    self.yrow[gy * stride + gx + x] = thl4c.min(a[bx4 + x]) + 1;
                    a[bx4 + x] = thl4c;
                }
                if intra || !skip {
                    let hstep = usize::from(td[0]);
                    let mut x = hstep;
                    while x < w4 {
                        for y in 0..h4 {
                            self.ycol[(gy + y) * stride + gx + x] = twl4c + 1;
                        }
                        x += hstep;
                    }
                    let vstep = usize::from(td[1]);
                    let mut y = vstep;
                    while y < h4 {
                        for x in 0..w4 {
                            self.yrow[(gy + y) * stride + gx + x] = thl4c + 1;
                        }
                        y += vstep;
                    }
                }
                return;
            }
            let mut map = TxMap::default();
            let mut y_off = 0;
            let mut y = 0;
            while y < h4 {
                let mut x_off = 0;
                let mut x = 0;
                while x < w4 {
                    decomp_tx(&mut map, max_tx, 0, y, x, y_off, x_off, tx_masks);
                    x += usize::from(td[0]);
                    x_off += 1;
                }
                y += usize::from(td[1]);
                y_off += 1;
            }
            for y in 0..h4 {
                let idx = usize::from(map.tx0[y][0]).min(usize::from(l[by4 + y]));
                self.ycol[(gy + y) * stride + gx] = idx as u8 + 1;
            }
            for x in 0..w4 {
                let idx = usize::from(map.tx1[0][x]).min(usize::from(a[bx4 + x]));
                self.yrow[gy * stride + gx + x] = idx as u8 + 1;
            }
            if !skip {
                for y in 0..h4 {
                    let mut ltx = usize::from(map.tx0[y][0]);
                    let mut step = usize::from(map.step0[y][0]);
                    let mut x = step;
                    while x < w4 && step > 0 {
                        let rtx = usize::from(map.tx0[y][x]);
                        self.ycol[(gy + y) * stride + gx + x] = rtx.min(ltx) as u8 + 1;
                        ltx = rtx;
                        step = usize::from(map.step0[y][x]);
                        x += step;
                    }
                }
                for x in 0..w4 {
                    let mut ttx = usize::from(map.tx1[0][x]);
                    let mut step = usize::from(map.step1[0][x]);
                    let mut y = step;
                    while y < h4 && step > 0 {
                        let btx = usize::from(map.tx1[y][x]);
                        self.yrow[(gy + y) * stride + gx + x] = ttx.min(btx) as u8 + 1;
                        ttx = btx;
                        step = usize::from(map.step1[y][x]);
                        y += step;
                    }
                }
            }
            for y in 0..h4 {
                l[by4 + y] = map.tx0[y][w4 - 1];
            }
            for x in 0..w4 {
                a[bx4 + x] = map.tx1[h4 - 1][x];
            }
        }

        /// `mask_edges_chroma` bayt modeli (`cgx/cgy`: kroma 4×4 mutlak konum).
        fn kroma(
            &mut self,
            cgx: usize,
            cgy: usize,
            w4: usize,
            h4: usize,
            skip_inter: bool,
            tx: usize,
            a: &mut [u8; 32],
            l: &mut [u8; 32],
            cbx4: usize,
            cby4: usize,
        ) {
            let td = &t::TXFM_DIMENSIONS[tx];
            let (twl4c, thl4c) = (u8::from(td[2] != 0), u8::from(td[3] != 0));
            let stride = self.cw;
            for y in 0..h4 {
                self.ucol[(cgy + y) * stride + cgx] = twl4c.min(l[cby4 + y]) + 1;
                l[cby4 + y] = twl4c;
            }
            for x in 0..w4 {
                self.urow[cgy * stride + cgx + x] = thl4c.min(a[cbx4 + x]) + 1;
                a[cbx4 + x] = thl4c;
            }
            if !skip_inter {
                let hstep = usize::from(td[0]);
                let mut x = hstep;
                while x < w4 {
                    for y in 0..h4 {
                        self.ucol[(cgy + y) * stride + cgx + x] = twl4c + 1;
                    }
                    x += hstep;
                }
                let vstep = usize::from(td[1]);
                let mut y = vstep;
                while y < h4 {
                    for x in 0..w4 {
                        self.urow[(cgy + y) * stride + cgx + x] = thl4c + 1;
                    }
                    y += vstep;
                }
            }
        }
    }

    /// Rastgele blok bölümlemesi (kare/yarım/dörtlü bölme, intra/inter, atlama, bölünmüş
    /// dönüşüm, kroma, kırpılmış kare sınırları): bit maskesi yazıcıları ve bağlam bit
    /// kümeleri bayt modeliyle bit düzeyinde aynı; seviye hücreleri eleman başına referansla aynı.
    #[test]
    fn maske_yazicilari_bayt_modeliyle_ayni() {
        struct Ortam<'a> {
            lf: &'a mut LfFrame,
            m: &'a mut BaytModel,
            // Üst bağlam bölge sütunu başına, sol bağlam bölge satırı başına (128×128 bölge).
            ay: Vec<LpfCtx>,
            ly: LpfCtx,
            ab: Vec<[u8; 32]>,
            lb: [u8; 32],
            au: Vec<[u8; 32]>,
            lu: [u8; 32],
            lvl_ref: Vec<[u8; 4]>,
            ss: (usize, usize),
            iw: usize,
            ih: usize,
        }
        fn yaprak(
            o: &mut Ortam<'_>,
            rnd: &mut dyn FnMut() -> usize,
            gx: usize,
            gy: usize,
            bw4: usize,
            bh4: usize,
        ) {
            if gx >= o.iw || gy >= o.ih {
                return;
            }
            let (ss_hor, ss_ver) = o.ss;
            let bol_x = gx >> 5;
            let intra = rnd().is_multiple_of(2);
            let skip = rnd().is_multiple_of(2);
            // Blok boyutuna sığan rastgele dönüşüm (en çok 64 piksel = 16 birim).
            let adaylar: Vec<usize> = (0..19)
                .filter(|&k| {
                    let td = t::TXFM_DIMENSIONS[k];
                    usize::from(td[0]) <= bw4 && usize::from(td[1]) <= bh4
                })
                .collect();
            let mut tx = adaylar[rnd() % adaylar.len()];
            let txm: [u16; 2] = if !intra && rnd().is_multiple_of(3) {
                [(rnd() & 0xffff) as u16, (rnd() & 0xffff) as u16]
            } else {
                [0, 0]
            };
            let lv = rnd() as u32;
            let (v0, v1, v2, v3) = (
                lv as u8,
                (lv >> 8) as u8,
                (lv >> 16) as u8,
                (lv >> 24) as u8,
            );
            let bs = (0..22u8)
                .find(|&k| {
                    let d = t::BLOCK_DIMENSIONS[usize::from(k)];
                    usize::from(d[0]) == bw4 && usize::from(d[1]) == bh4
                })
                .expect("blok boyutu");
            // Bölünmüş blokta kök, bloğun en büyük dönüşümüdür; maskelerin 4×4 bitlik konumu
            // yalnız böyle taşmaz (küçük kökte kaydırma 16'yı aşar, debug derleme durur).
            if txm != [0, 0] {
                tx = usize::from(t::MAX_TXFM_SIZE_FOR_BS[usize::from(bs)][0]);
            }
            let has_chroma = (bw4 > ss_hor || gx & 1 != 0) && (bh4 > ss_ver || gy & 1 != 0);
            // Kroma dönüşümü kroma bloğuna sığmalı.
            let (cbw_tam, cbh_tam) = ((bw4 + ss_hor) >> ss_hor, (bh4 + ss_ver) >> ss_ver);
            let uvc: Vec<usize> = (0..19)
                .filter(|&k| {
                    let td = t::TXFM_DIMENSIONS[k];
                    usize::from(td[0]) <= cbw_tam.max(1) && usize::from(td[1]) <= cbh_tam.max(1)
                })
                .collect();
            let uvtx = uvc[rnd() % uvc.len()];
            // Gerçek yazıcı.
            if intra {
                o.lf.create_mask_intra(
                    gx,
                    gy,
                    o.iw,
                    o.ih,
                    bs,
                    tx,
                    uvtx,
                    lv,
                    &mut o.ay[bol_x],
                    &mut o.ly,
                    has_chroma,
                );
            } else {
                o.lf.create_mask_inter(
                    gx,
                    gy,
                    o.iw,
                    o.ih,
                    bs,
                    skip,
                    tx,
                    &txm,
                    uvtx,
                    lv,
                    &mut o.ay[bol_x],
                    &mut o.ly,
                    has_chroma,
                );
            }
            // Model.
            let (bw4c, bh4c) = (bw4.min(o.iw - gx), bh4.min(o.ih - gy));
            for y in 0..bh4c {
                for x in 0..bw4c {
                    o.lvl_ref[(gy + y) * o.m.w4 + gx + x][..2].copy_from_slice(&[v0, v1]);
                }
            }
            let (bx4, by4) = (gx & 31, gy & 31);
            let _ = (bx4, by4);
            o.m.luma(
                gx,
                gy,
                bw4c,
                bh4c,
                intra,
                skip,
                tx,
                &txm,
                &mut o.ab[bol_x],
                &mut o.lb,
            );
            if has_chroma {
                let cbw4 = ((o.iw + ss_hor) >> ss_hor) - (gx >> ss_hor);
                let cbw4 = cbw4.min(cbw_tam);
                let cbh4 = ((o.ih + ss_ver) >> ss_ver) - (gy >> ss_ver);
                let cbh4 = cbh4.min(cbh_tam);
                if cbw4 > 0 && cbh4 > 0 {
                    for y in 0..cbh4 {
                        for x in 0..cbw4 {
                            let (cx, cy) = ((gx >> ss_hor) + x, (gy >> ss_ver) + y);
                            o.lvl_ref[cy * o.m.w4 + cx][2..].copy_from_slice(&[v2, v3]);
                        }
                    }
                    let (cbx4, cby4) = ((gx & 31) >> ss_hor, (gy & 31) >> ss_ver);
                    o.m.kroma(
                        gx >> ss_hor,
                        gy >> ss_ver,
                        cbw4,
                        cbh4,
                        !intra && skip,
                        uvtx,
                        &mut o.au[bol_x],
                        &mut o.lu,
                        cbx4,
                        cby4,
                    );
                }
            }
        }
        fn bol(o: &mut Ortam<'_>, rnd: &mut dyn FnMut() -> usize, gx: usize, gy: usize, n: usize) {
            if gx >= o.iw || gy >= o.ih {
                return;
            }
            match if n == 1 { 0 } else { rnd() % 7 } {
                0 | 1 if n <= 32 => yaprak(o, rnd, gx, gy, n, n),
                2 if n >= 2 => {
                    // yatay ikiye bölme
                    yaprak(o, rnd, gx, gy, n, n / 2);
                    yaprak(o, rnd, gx, gy + n / 2, n, n / 2);
                }
                3 if n >= 2 => {
                    // dikey ikiye bölme
                    yaprak(o, rnd, gx, gy, n / 2, n);
                    yaprak(o, rnd, gx + n / 2, gy, n / 2, n);
                }
                4 if (4..=16).contains(&n) => {
                    // yatay dörde bölme (4:1)
                    for k in 0..4 {
                        yaprak(o, rnd, gx, gy + k * n / 4, n, n / 4);
                    }
                }
                5 if (4..=16).contains(&n) => {
                    // dikey dörde bölme (1:4)
                    for k in 0..4 {
                        yaprak(o, rnd, gx + k * n / 4, gy, n / 4, n);
                    }
                }
                _ if n >= 2 => {
                    let h = n / 2;
                    bol(o, rnd, gx, gy, h);
                    bol(o, rnd, gx + h, gy, h);
                    bol(o, rnd, gx, gy + h, h);
                    bol(o, rnd, gx + h, gy + h, h);
                }
                _ => yaprak(o, rnd, gx, gy, n, n),
            }
        }
        let butce = crate::frame::butce::Butce::sinirsiz();
        let h = FrameHeader::default();
        let mut rng = 0x1357_9BDF_2468_ACE0u64;
        let mut rnd = move || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            (rng >> 16) as usize
        };
        for (ss_hor, ss_ver) in [(1usize, 1usize), (1, 0), (0, 0)] {
            for deneme in 0..600usize {
                // Tam bölge, kısmi bölge ve çok bölgeli (128 pikselden büyük) kare.
                let (iw, ih) = match deneme % 3 {
                    0 => (32, 32),
                    1 => (9 + rnd() % 23, 9 + rnd() % 23),
                    _ => (33 + rnd() % 50, 33 + rnd() % 50),
                };
                let (bol_w, bol_h) = (iw.div_ceil(32), ih.div_ceil(32));
                let mut lf = LfFrame::new(&h, iw, ih, ss_hor, ss_ver, false, &butce).expect("lf");
                // Rastgele başlangıç seviyeleri: dokunulmayan baytlar korunmalı.
                let mut lvl_ref = vec![[0u8; 4]; iw * (ih + 1)];
                for (e, r) in lf.level.iter_mut().zip(lvl_ref.iter_mut()) {
                    let v = rnd().to_le_bytes();
                    *e = [v[0], v[1], v[2], v[3]];
                    *r = *e;
                }
                let mut m = BaytModel::new(iw, ih, 0);
                let (cw, ch) = ((iw + ss_hor) >> ss_hor, (ih + ss_ver) >> ss_ver);
                m.cw = cw;
                m.ucol = vec![0; cw * ch];
                m.urow = vec![0; cw * ch];
                let mut o = Ortam {
                    lf: &mut lf,
                    m: &mut m,
                    ay: vec![LpfCtx::BASLANGIC; bol_w],
                    ly: LpfCtx::BASLANGIC,
                    ab: vec![[2; 32]; bol_w],
                    lb: [2; 32],
                    au: vec![[1; 32]; bol_w],
                    lu: [1; 32],
                    lvl_ref,
                    ss: (ss_hor, ss_ver),
                    iw,
                    ih,
                };
                for sy in 0..bol_h {
                    // Çözücü her bölge satırında sol bağlamı sıfırlar, üst bağlamı taşır.
                    o.ly = LpfCtx::BASLANGIC;
                    (o.lb, o.lu) = ([2; 32], [1; 32]);
                    for sx in 0..bol_w {
                        bol(&mut o, &mut rnd, sx * 32, sy * 32, 32);
                    }
                }
                let Ortam {
                    lf,
                    m,
                    ay,
                    ly,
                    ab,
                    lb,
                    au,
                    lu,
                    lvl_ref,
                    ..
                } = o;
                // Her hücrede en çok bir sınıf biti (sınıflar ayrık).
                for r in &lf.sbm {
                    for dir in 0..2 {
                        for p in 0..32 {
                            let (a, b, c) = (r.y[dir][0][p], r.y[dir][1][p], r.y[dir][2][p]);
                            assert!(
                                a & b == 0 && a & c == 0 && b & c == 0,
                                "luma sınıflar ayrık"
                            );
                            assert!(
                                r.uv[dir][0][p] & r.uv[dir][1][p] == 0,
                                "kroma sınıflar ayrık"
                            );
                        }
                    }
                }
                // maskeler
                let ym = LfMask::luma(&lf.sbm, lf.sbm_w);
                let uvm = LfMask::kroma(&lf.sbm, lf.sbm_w, ss_hor as u32, ss_ver as u32);
                for dir in 0..2 {
                    let mut got = vec![0u8; iw * ih];
                    ym.bayta_ac(dir, 0, ih, iw, &mut got, iw);
                    let beklenen = if dir == 0 { &m.ycol } else { &m.yrow };
                    assert!(
                        &got == beklenen,
                        "luma dir={dir} ss=({ss_hor},{ss_ver}) deneme={deneme}"
                    );
                    let mut got = vec![0u8; cw * ch];
                    uvm.bayta_ac(dir, 0, ch, cw, &mut got, cw);
                    let beklenen = if dir == 0 { &m.ucol } else { &m.urow };
                    assert!(
                        &got == beklenen,
                        "kroma dir={dir} ss=({ss_hor},{ss_ver}) deneme={deneme}"
                    );
                }
                // bağlamlar
                // Kromada yalnız kroma bloğu olan konumlar yazılır; dokunulmayanlar başlangıç değerinde (1).
                let baytlar = |c: &LpfCtx| {
                    let (mut y, mut uv) = ([0u8; 32], [0u8; 32]);
                    c.y_bayt(0, &mut y);
                    c.uv_bayt(0, &mut uv);
                    (y, uv)
                };
                assert_eq!(baytlar(&ly), (lb, lu), "sol bağlam deneme={deneme}");
                for (sx, c) in ay.iter().enumerate() {
                    assert_eq!(
                        baytlar(c),
                        (ab[sx], au[sx]),
                        "üst bağlam bölge={sx} deneme={deneme}"
                    );
                }
                assert!(
                    lf.level[..iw * ih] == lvl_ref[..iw * ih],
                    "seviye deneme={deneme}"
                );
            }
        }
    }
}
