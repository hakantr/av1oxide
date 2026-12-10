//! `aarch64` NEON loop restoration (Wiener / SGRPROJ) çekirdekleri (`P54` / `F5d` — `F5-LR`).
//!
//! Referans: `dav1d` `src/arm/looprestoration.h` +
//! `src/arm/64/{looprestoration.S,looprestoration16.S,looprestoration_common.S,looprestoration_tmpl.S}`
//! (`99f3354`).
//! Kapsam (`10` `dispatch-matrix.csv` kaydı = `12` yuva):
//! - `wiener[0..1]` (`7-tap` ve `5-tap`) @ `8 / 10 / 12` bpc (`6` yuva)
//! - `sgr[0..2]` (`5×5`, `3×3`, `mix`) @ `8 / 10` bpc (`6` yuva; `dav1d` ARM64 12-bpc SGR tanımlamaz)

#![forbid(unsafe_code)]
#![allow(clippy::too_many_arguments, clippy::needless_range_loop)]

use core::arch::aarch64::{
    int16x8_t, int32x4_t, uint16x8_t, vaddq_s32, vaddq_u16, vaddq_u32, vdupq_n_s32, vdupq_n_u16,
    vdupq_n_u32, vextq_s16, vextq_u16, vget_low_s16, vget_low_u8, vget_low_u16, vmlal_high_u16,
    vmlal_u16, vmovl_high_u8, vmovl_u8, vmovl_u16, vmovn_high_u32, vmovn_u16, vmovn_u32,
    vmull_high_u16, vmull_u16, vmulq_n_s32, vmulq_n_u32, vreinterpretq_s16_u16,
    vreinterpretq_s32_u32, vreinterpretq_u8_u16, vreinterpretq_u16_u8, vreinterpretq_u32_s32,
    vshrq_n_s32, vsubq_s32,
};

use core::arch::aarch64::{
    uint8x16x2_t, vaddq_s16, vaddq_u8, vdupq_laneq_u8, vdupq_laneq_u16, vdupq_n_s16, vdupq_n_u8,
    vdupq_n_u64, vextq_u8, vminq_u8, vminq_u16, vmlal_high_laneq_s16, vmlal_laneq_s16,
    vmlaq_laneq_s16, vmull_high_laneq_s16, vmull_laneq_s16, vmulq_laneq_s16, vqaddq_s16,
    vqrshrun_high_n_s32, vqrshrun_n_s32, vqtbl1q_u8, vqtbl2q_u8, vreinterpretq_s16_u8,
    vreinterpretq_u8_u32, vreinterpretq_u16_s16, vreinterpretq_u16_u64, vshlq_n_s16, vshrq_n_s16,
    vsubq_s16, vzip1q_u8, vzip2q_u8,
};

use core::arch::aarch64::{
    uint8x16_t, uint32x4_t, vadd_u8, vaddl_high_u16, vaddl_u16, vand_u8, vcnt_u8, vdup_n_u8,
    vmaxq_s16, vmlaq_n_s32, vmovl_high_u16, vmulq_n_u16, vmulq_u32, vqrshrn_n_u16,
    vqshrn_high_n_s32, vqshrn_high_n_u32, vqshrn_n_s32, vqshrn_n_u32, vqshrun_high_n_s32,
    vqshrun_n_s32, vqsubq_u32, vqtbl1_u8, vqtbl2_u8, vreinterpret_s8_u8, vrshrn_high_n_s32,
    vrshrn_n_s32, vrshrq_n_s32, vrshrq_n_u16, vrshrq_n_u32, vshl_u8, vshlq_n_u16, vshr_n_u8,
    vsqaddq_u16,
};

use super::giris::{load_i32x4, store_i32x4};
use super::mem::{
    chunk, chunk_mut, load_u8x8, load_u8x16, load_u16x8, store_u8x8, store_u8x16, store_u16x8,
};
use crate::cpu::NeonToken;
use crate::dsp::lr::{LrEdgeFlags, LrFilterFn, LrParams};
use crate::dsp::lr_tables::SGR_X_BY_X;

const REST_UNIT_STRIDE: usize = 390;
const BUF_STRIDE: usize = 384 + 16;

/// `wiener[tap]` (`8 / 10 / 12` bpc) için `NeonToken`-kapılı giriş fonksiyonu.
#[must_use]
pub fn wiener_fn<const BPC: u32>(_neon: NeonToken, tap: usize) -> Option<LrFilterFn> {
    match tap {
        0 => Some(super::giris::lr_wiener::<BPC, 0>),
        1 => Some(super::giris::lr_wiener::<BPC, 1>),
        _ => None,
    }
}

/// `sgr[idx]` (`8 / 10 / 12` bpc) için `NeonToken`-kapılı giriş fonksiyonu.
#[must_use]
pub fn sgr_fn<const BPC: u32>(_neon: NeonToken, idx: usize) -> Option<LrFilterFn> {
    match idx {
        0 => Some(super::giris::lr_sgr::<BPC, 0>),
        1 => Some(super::giris::lr_sgr::<BPC, 1>),
        2 => Some(super::giris::lr_sgr::<BPC, 2>),
        _ => None,
    }
}

#[inline(always)]
const fn bpp_of(bpc: u32) -> usize {
    if bpc == 8 { 1 } else { 2 }
}

#[inline(always)]
fn px<const BPC: u32>(buf: &[u8], off: usize) -> i32 {
    if BPC == 8 {
        i32::from(buf[off])
    } else {
        i32::from(u16::from_le_bytes([buf[off], buf[off + 1]]))
    }
}

#[inline(always)]
fn put<const BPC: u32>(buf: &mut [u8], off: usize, v: i32) {
    if BPC == 8 {
        buf[off] = v as u8;
    } else {
        buf[off..off + 2].copy_from_slice(&(v as u16).to_le_bytes());
    }
}

#[inline(always)]
fn iclip(v: i32, min: i32, max: i32) -> i32 {
    v.max(min).min(max)
}

#[inline(always)]
fn iclip_pixel<const BPC: u32>(v: i32) -> i32 {
    iclip(v, 0, (1 << BPC) - 1)
}

#[inline(always)]
fn coef<const BPC: u32>(v: i32) -> i32 {
    if BPC == 8 { i32::from(v as i16) } else { v }
}

#[derive(Clone, Copy)]
struct Src<'a> {
    buf: &'a [u8],
    base: usize,
}

impl Src<'_> {
    #[inline(always)]
    fn at<const BPC: u32>(self, x: isize) -> i32 {
        let off = self.base as isize + x * bpp_of(BPC) as isize;
        px::<BPC>(self.buf, off as usize)
    }
}

#[derive(Clone, Copy)]
enum RowRef {
    Main(usize),
    Lpf(usize),
}

struct Ctx<'l> {
    left: &'l [u8],
    lpf: &'l [u8],
    stride: usize,
    lpf_stride: usize,
    lpf_x: usize,
    w: usize,
    edges: LrEdgeFlags,
}

impl<'l> Ctx<'l> {
    #[inline(always)]
    fn row<'a, const BPC: u32>(&'a self, dst: &'a [u8], row: RowRef) -> (Option<Src<'a>>, Src<'a>) {
        let bpp = bpp_of(BPC);
        match row {
            RowRef::Main(r) => {
                let left = if self.edges.contains(LrEdgeFlags::HAVE_LEFT) {
                    Some(Src {
                        buf: self.left,
                        base: r * 4 * bpp,
                    })
                } else {
                    None
                };
                (
                    left,
                    Src {
                        buf: dst,
                        base: r * self.stride,
                    },
                )
            }
            RowRef::Lpf(k) => (
                None,
                Src {
                    buf: self.lpf,
                    base: k * self.lpf_stride + self.lpf_x * bpp,
                },
            ),
        }
    }
}

#[target_feature(enable = "neon")]
#[inline]
fn load_px8_u16<const BPC: u32>(buf: &[u8], byte_off: usize) -> uint16x8_t {
    if BPC == 8 {
        vmovl_u8(load_u8x8(chunk::<u8, 8>(buf, byte_off)))
    } else {
        vreinterpretq_u16_u8(load_u8x16(chunk::<u8, 16>(buf, byte_off)))
    }
}

#[target_feature(enable = "neon")]
#[inline]
fn store_px8_u16<const BPC: u32>(buf: &mut [u8], byte_off: usize, v: uint16x8_t) {
    if BPC == 8 {
        store_u8x8(chunk_mut::<u8, 8>(buf, byte_off), vmovn_u16(v));
    } else {
        store_u8x16(chunk_mut::<u8, 16>(buf, byte_off), vreinterpretq_u8_u16(v));
    }
}

// ============================================================================
// Wiener (7-tap ve 5-tap, 8/10/12 bpc)
// ============================================================================

/// Wiener süzgeç sabitleri (çağrı başına bir kez): katsayılar tek vektörün 0..6
/// şeritlerinde (dav1d `v0.h[k]`), şerit indeksli `mla` / `smlal` ile kullanılır. Simetrik
/// katlanan yollarda ([`wiener_katsayi_uygun`]) yalnız `0..=3` şeritleri okunur.
#[derive(Clone, Copy)]
struct HKat {
    f: int16x8_t,
    /// 16 bpc yatay: `1 << (bpc + 6)` + yuvarlama; dikey: `wiener_v_init`.
    init: int32x4_t,
    /// 8 bpc yatay: `(1 << 14) - (1 << 2)`; dikey: `2^BPC - 1`.
    k16: int16x8_t,
    /// 8 bpc yatay: 2048 (halka değeri kayması, bkz. [`wiener_h8`]).
    e16: int16x8_t,
}

/// Wiener dikey süzgeç sabitleri.
type VKat = HKat;

impl HKat {
    /// Yatay. 8 bpc'de merkez katsayı ham (`lr_stripe` 8 bpc'de 128 eklemez; `px << 7`
    /// çekirdekte eklenir, dav1d `shl #7`); 10 / 12 bpc'de parametre 128'i içerir.
    #[target_feature(enable = "neon")]
    fn kur<const BPC: u32>(fh: &[i16; 8]) -> Self {
        let round_bits_h = if BPC == 12 { 5 } else { 3 };
        // 16 bpc yatay kırpma üst sınırı `2^15 - 1` ([`wiener_h8`] `sqshrn` doyması buna dayanır).
        const { assert!(BPC == 8 || BPC + 8 - if BPC == 12 { 5 } else { 3 } == 15) };
        let mut k = *fh;
        k[7] = 0;
        Self {
            f: vreinterpretq_s16_u16(load_u16x8(&k.map(|v| v as u16))),
            init: vdupq_n_s32((1 << (BPC as i32 + 6)) + (1 << (round_bits_h - 1))),
            k16: vdupq_n_s16((1 << 14) - (1 << 2)),
            e16: vdupq_n_s16(2048),
        }
    }

    /// Dikey.
    #[target_feature(enable = "neon")]
    fn kur_v<const BPC: u32>(fv: &[i16; 8]) -> Self {
        let mut k = *fv;
        k[7] = 0;
        Self {
            f: vreinterpretq_s16_u16(load_u16x8(&k.map(|v| v as u16))),
            init: vdupq_n_s32(wiener_v_init(BPC)),
            k16: vdupq_n_s16(((1 << BPC) - 1) as i16),
            e16: vdupq_n_s16(0),
        }
    }
}

/// NEON Wiener yolunun katsayı önkoşulu (çağrı başına bir kez; sağlanmazsa giriş skalere
/// devreder). Çözücünün kurduğu her süzgeç bunu sağlar (`decode/lr.rs`: `f[6 - k] = f[k]`,
/// merkez `-2Σ` (+128 hbd yatay / dikey); AV1 aralıkları `f0 ∈ [-5, 10]`, `f1 ∈ [-23, 8]`,
/// `f2 ∈ [-17, 46]`).
/// - Her bpc: yatay simetrik (katlama `p[k] + p[6 - k]`).
/// - 8 bpc ayrıca: 16 bit yatay toplamın kesin sınırı `S ∈ [-2^15, 2^15)` ([`wiener_h8`]);
///   dikey simetrik ve `Σf = 128` (halka kaymasının dikeyde sadeleşmesi, [`wiener_v8`]).
#[must_use]
pub(super) fn wiener_katsayi_uygun<const BPC: u32>(f: &[[i16; 8]; 2]) -> bool {
    let sim = |r: &[i16; 8]| r[0] == r[6] && r[1] == r[5] && r[2] == r[4];
    if !sim(&f[0]) {
        return false;
    }
    if BPC != 8 {
        return true;
    }
    // `S = f3·a + Σ_{k<3} f_k·b_k`, `a ∈ [0, 255]`, `b_k ∈ [0, 510]` bağımsız: uç değerler
    // her terimin kendi ucunda (sınır erişilebilir, yani koşul hem gerekli hem yeterli).
    let (mut alt, mut ust) = (0i32, 0i32);
    for (k, m) in [(3usize, 255i32), (2, 510), (1, 510), (0, 510)] {
        let c = i32::from(f[0][k]) * m;
        if c < 0 {
            alt += c;
        } else {
            ust += c;
        }
    }
    let top = f[1][..7].iter().map(|&v| i32::from(v)).sum::<i32>();
    alt >= -(1 << 15) && ust < (1 << 15) && sim(&f[1]) && top == 128
}

/// Yatay süzgecin `i` sütunundaki girdisi (skaler `padding` kuralları): sol kenar `left`
/// (`HAVE_LEFT`, ana satır) / satırın kendisi (`HAVE_LEFT`, `lpf` satırı) / ilk pikselin
/// tekrarı; sağda `avail` (= `w + 3` `HAVE_RIGHT`, `w` değilse) sonrası son geçerli piksel.
/// `HAVE_RIGHT`'ta `i >= w + 3` değerleri yalnız `x >= w` çıkışlarını etkiler (saklanmaz).
#[inline(always)]
fn h_px<const BPC: u32>(
    left: Option<Src<'_>>,
    src: Src<'_>,
    i: isize,
    avail: usize,
    edges: LrEdgeFlags,
) -> i32 {
    if i < 0 {
        if !edges.contains(LrEdgeFlags::HAVE_LEFT) {
            src.at::<BPC>(0)
        } else if let Some(l) = left {
            l.at::<BPC>(4 + i)
        } else {
            src.at::<BPC>(i)
        }
    } else if (i as usize) < avail {
        src.at::<BPC>(i)
    } else {
        src.at::<BPC>(avail as isize - 1)
    }
}

/// `p(i .. i + 8)` (iç bölge, `i + 8 <= avail`): taşınan pencerenin yeni yarısı
/// (dav1d `ld1 {v4.16b}` + `uxtl`; 8 pikselde bir tek yükleme).
#[target_feature(enable = "neon")]
#[inline]
fn h_yeni8<const BPC: u32>(src: Src<'_>, i: usize) -> int16x8_t {
    let o = src.base + i * bpp_of(BPC);
    if BPC == 8 {
        vreinterpretq_s16_u16(vmovl_u8(load_u8x8(chunk::<u8, 8>(src.buf, o))))
    } else {
        vreinterpretq_s16_u16(load_px8_u16::<BPC>(src.buf, o))
    }
}

/// Yatay süzgeç girdisi `p(x - 3 .. x + 13)`: `(p(x-3 .. x+5), p(x+5 .. x+13))`.
/// Bellek sözleşmesi her satırda `base`'ten `avail` pikseli (`lpf` satırında `HAVE_LEFT`'te
/// solda 3 pikseli de) garanti eder; bütün yüklemeler bu aralıkta kalır.
/// - İç parça (`x >= 3`, `x + 13 <= avail`): `x - 3`'ten doğrudan.
/// - Sol parça (`x == 0`, `avail >= 16`): `p(0 .. 16)` + sol 3 piksel `ext` ile (dav1d
///   `ext v3, v2, v3, #13`); sol değerler `left` satırından ya da `p(0)` tekrarından.
/// - Sağ parça (`x >= 3`, `avail >= 16`): son 16 piksel (`avail - 16 ..`) yüklenir, öğe `k` =
///   `p(min(x - 3 + k, avail - 1))` `tbl` ile seçilir (dav1d `right_ext_mask` + `bit` eşi).
/// - Geri kalan (`avail < 16`, yalnız dar birimler): [`h_pencere_kenar`].
#[target_feature(enable = "neon")]
#[inline]
fn h_pencere<const BPC: u32>(
    left: Option<Src<'_>>,
    src: Src<'_>,
    x: usize,
    avail: usize,
    edges: LrEdgeFlags,
) -> (int16x8_t, int16x8_t) {
    pencere::<BPC, 3>(left, src, x, avail, edges)
}

/// `p(x - R .. x - R + 16)` (`R` = süzgeç yarıçapı: Wiener 3, SGR 5×5 / mix 3, SGR 3×3 2):
/// iç parça (`x >= R`, `x - R + 16 <= avail`) doğrudan, kenarlar [`h_pencere_vek`].
/// Kenar kuralları [`h_px`] ile aynı (`lpf` satırında `HAVE_LEFT`'te solda `R` piksel
/// sözleşmeyle okunabilir).
#[target_feature(enable = "neon")]
#[inline]
fn pencere<const BPC: u32, const R: usize>(
    left: Option<Src<'_>>,
    src: Src<'_>,
    x: usize,
    avail: usize,
    edges: LrEdgeFlags,
) -> (int16x8_t, int16x8_t) {
    let bpp = bpp_of(BPC);
    let ic = |o: usize| -> (int16x8_t, int16x8_t) {
        if BPC == 8 {
            let v = load_u8x16(chunk::<u8, 16>(src.buf, o));
            (
                vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(v))),
                vreinterpretq_s16_u16(vmovl_high_u8(v)),
            )
        } else {
            (
                vreinterpretq_s16_u16(load_px8_u16::<BPC>(src.buf, o)),
                vreinterpretq_s16_u16(load_px8_u16::<BPC>(src.buf, o + 16)),
            )
        }
    };
    if x >= R && x - R + 16 <= avail {
        return ic(src.base + (x - R) * bpp);
    }
    h_pencere_vek::<BPC, R>(left, src, x, avail, edges)
}

/// [`h_pencere`]'nin sol / sağ parçası (satır başına iki kez, iç döngünün dışında; satır içi:
/// çağrı çevresinde yazmaç kaydetme / geri yükleme olmasın).
#[target_feature(enable = "neon")]
#[inline]
fn h_pencere_vek<const BPC: u32, const R: usize>(
    left: Option<Src<'_>>,
    src: Src<'_>,
    x: usize,
    avail: usize,
    edges: LrEdgeFlags,
) -> (int16x8_t, int16x8_t) {
    let bpp = bpp_of(BPC);
    let have_left = edges.contains(LrEdgeFlags::HAVE_LEFT);
    let ic = |o: usize| -> (int16x8_t, int16x8_t) {
        if BPC == 8 {
            let v = load_u8x16(chunk::<u8, 16>(src.buf, o));
            (
                vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(v))),
                vreinterpretq_s16_u16(vmovl_high_u8(v)),
            )
        } else {
            (
                vreinterpretq_s16_u16(load_px8_u16::<BPC>(src.buf, o)),
                vreinterpretq_s16_u16(load_px8_u16::<BPC>(src.buf, o + 16)),
            )
        }
    };
    if avail >= 16 {
        if x == 0 {
            if have_left && left.is_none() {
                // `lpf` satırı: solda `R` piksel satırın kendisinde.
                return ic(src.base - R * bpp);
            }
            if BPC == 8 {
                let v = load_u8x16(chunk::<u8, 16>(src.buf, src.base));
                let l = match left {
                    Some(l) if have_left => vreinterpretq_u8_u32(vdupq_n_u32(u32::from_le_bytes(
                        *chunk::<u8, 4>(l.buf, l.base),
                    ))),
                    _ => vdupq_laneq_u8::<0>(v),
                };
                let p = if R == 2 {
                    vextq_u8::<14>(l, v)
                } else {
                    vextq_u8::<13>(l, v)
                };
                return (
                    vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(p))),
                    vreinterpretq_s16_u16(vmovl_high_u8(p)),
                );
            }
            let v0 = load_px8_u16::<BPC>(src.buf, src.base);
            let v1 = load_px8_u16::<BPC>(src.buf, src.base + 16);
            let l = match left {
                Some(l) if have_left => vreinterpretq_u16_u64(vdupq_n_u64(u64::from_le_bytes(
                    *chunk::<u8, 8>(l.buf, l.base),
                ))),
                _ => vdupq_laneq_u16::<0>(v0),
            };
            return if R == 2 {
                (
                    vreinterpretq_s16_u16(vextq_u16::<6>(l, v0)),
                    vreinterpretq_s16_u16(vextq_u16::<6>(v0, v1)),
                )
            } else {
                (
                    vreinterpretq_s16_u16(vextq_u16::<5>(l, v0)),
                    vreinterpretq_s16_u16(vextq_u16::<5>(v0, v1)),
                )
            };
        }
        if x >= R {
            // `d = x - R - (avail - 16) >= 1` (sağ parça: `x - R + 16 > avail`).
            let d = (x + 16 - R - avail) as u8;
            let o = src.base + (avail - 16) * bpp;
            let k = load_u8x16(&SIRA16);
            let ix = vminq_u8(vaddq_u8(k, vdupq_n_u8(d)), vdupq_n_u8(15));
            if BPC == 8 {
                let p = vqtbl1q_u8(load_u8x16(chunk::<u8, 16>(src.buf, o)), ix);
                return (
                    vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(p))),
                    vreinterpretq_s16_u16(vmovl_high_u8(p)),
                );
            }
            let t = uint8x16x2_t(
                load_u8x16(chunk::<u8, 16>(src.buf, o)),
                load_u8x16(chunk::<u8, 16>(src.buf, o + 16)),
            );
            // u16 öğe `j` → baytlar `2j, 2j + 1`.
            let iki = vaddq_u8(ix, ix);
            let b0 = vzip1q_u8(iki, vaddq_u8(iki, vdupq_n_u8(1)));
            let b1 = vzip2q_u8(iki, vaddq_u8(iki, vdupq_n_u8(1)));
            return (
                vreinterpretq_s16_u8(vqtbl2q_u8(t, b0)),
                vreinterpretq_s16_u8(vqtbl2q_u8(t, b1)),
            );
        }
    }
    h_pencere_kenar::<BPC, R>(left, src, x, avail, edges)
}

/// `0, 1, …, 15` (`tbl` dizini tabanı).
const SIRA16: [u8; 16] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15];

/// [`h_pencere`]'nin kenar parçası (satır başına en çok iki kez): 16 öğelik pencere
/// [`h_px`] ile doldurulur; her öğe döngüde yazılır (satır başı ara tampon ve sıfırlama yok).
#[target_feature(enable = "neon")]
#[inline(never)]
#[cold]
fn h_pencere_kenar<const BPC: u32, const R: usize>(
    left: Option<Src<'_>>,
    src: Src<'_>,
    x: usize,
    avail: usize,
    edges: LrEdgeFlags,
) -> (int16x8_t, int16x8_t) {
    let mut e = [0u16; 16];
    for (k, v) in e.iter_mut().enumerate() {
        *v = h_px::<BPC>(
            left,
            src,
            x as isize - R as isize + k as isize,
            avail,
            edges,
        ) as u16;
    }
    (
        vreinterpretq_s16_u16(load_u16x8(chunk::<u16, 8>(&e, 0))),
        vreinterpretq_s16_u16(load_u16x8(chunk::<u16, 8>(&e, 8))),
    )
}

/// Yatay süzgeç (8 çıkış). `p0 = p(x-3 .. x+5)`, `p1 = p(x+5 .. x+13)`. Simetrik katlama:
/// `Σ f[k] p[k] = f3 p3 + f2 (p2 + p4) + f1 (p1 + p5) + f0 (p0 + p6)`.
///
/// **8 bpc (16 bit, dav1d `wiener_filter7_h_8bpc_neon` sırası).** `a = p3 ∈ [0, 255]`,
/// `b_k = p[k] + p[6-k] ∈ [0, 510]`, `S = f3·a + Σ_{k<3} f_k·b_k` (`mul`/`mla`, mod 2^16).
/// Önkoşul ([`wiener_katsayi_uygun`]) `S`'nin kesin aralığını `[-2^15, 2^15)` içinde ister;
/// böylece ara taşmalar son toplamı bozmaz. AV1 süzgeçlerinde (`f3 = -2(f0+f1+f2)`) bu aralık
/// en çok `±32640`: `P = Σ max(f_k, 0)`, `N = Σ max(-f_k, 0)` (`k < 3`), `f3 = 2(N - P)`.
/// `f3 < 0` ise `S ∈ [255·f3 - 510·N, 510·P] = [-510·P, 510·P]`; `f3 ≥ 0` ise `[-510·N,
/// 510·N]`. `P ≤ 10 + 8 + 46 = 64`, `N ≤ 5 + 23 + 17 = 45` → `|S| ≤ 510·64 = 32640`.
/// `t = 128a - 16380 ∈ [-16380, 16260]` (`shl #7` 255'te 32640 ⊂ i16). `T = S + t`, `sqadd` →
/// `clip(T, -2^15, 2^15 - 1)`, `sshr #3`, `+ 2048` → `[-2048, 6143]`.
/// C (`(2^14 + 128a + S + 4) >> 3`, `[0, 8191]`'e kırpma) ile: `T + 2^15` = C'nin payı,
/// `(T + 2^15) >> 3 = (T >> 3) + 4096` ve kırpma sınırları `±2^15 / 8` tam bölünür →
/// NEON = C − 2048 (her girdi için). Halka bu kaymalı değeri tutar; dikey `Σf_v = 128` ile
/// `-2048·128 = -2^18` C'nin `-round_offset` terimini tam karşılar ([`wiener_v8`]).
///
/// **10 / 12 bpc (32 bit).** `p ≤ 4095` → `b_k ≤ 8190` (i16); `init`'ten 4 `smlal`, kayma yok.
#[target_feature(enable = "neon")]
#[inline]
fn wiener_h8<const BPC: u32, const FIVE: bool>(
    p0: int16x8_t,
    p1: int16x8_t,
    k: &HKat,
) -> uint16x8_t {
    let f = k.f;
    let w1 = vextq_s16::<1>(p0, p1);
    let w2 = vextq_s16::<2>(p0, p1);
    let w3 = vextq_s16::<3>(p0, p1);
    let w4 = vextq_s16::<4>(p0, p1);
    let w5 = vextq_s16::<5>(p0, p1);
    let b2 = vaddq_s16(w2, w4);
    let b1 = vaddq_s16(w1, w5);
    let b0 = if FIVE {
        b1
    } else {
        vaddq_s16(p0, vextq_s16::<6>(p0, p1))
    };
    if BPC == 8 {
        let mut s = vmulq_laneq_s16::<3>(w3, f);
        s = vmlaq_laneq_s16::<2>(s, b2, f);
        s = vmlaq_laneq_s16::<1>(s, b1, f);
        if !FIVE {
            s = vmlaq_laneq_s16::<0>(s, b0, f);
        }
        let t = vsubq_s16(vshlq_n_s16::<7>(w3), k.k16);
        let r = vaddq_s16(vshrq_n_s16::<3>(vqaddq_s16(s, t)), k.e16);
        return vreinterpretq_u16_s16(r);
    }
    let mut lo = vmlal_laneq_s16::<3>(k.init, vget_low_s16(w3), f);
    lo = vmlal_laneq_s16::<2>(lo, vget_low_s16(b2), f);
    lo = vmlal_laneq_s16::<1>(lo, vget_low_s16(b1), f);
    let mut hi = vmlal_high_laneq_s16::<3>(k.init, w3, f);
    hi = vmlal_high_laneq_s16::<2>(hi, b2, f);
    hi = vmlal_high_laneq_s16::<1>(hi, b1, f);
    if !FIVE {
        lo = vmlal_laneq_s16::<0>(lo, vget_low_s16(b0), f);
        hi = vmlal_high_laneq_s16::<0>(hi, b0, f);
    }
    // Kırpma `[0, 2^(BPC + 8 - rb) - 1] = [0, 2^15 - 1]` (10 ve 12 bpc, [`HKat::kur`]): `sqshrn`
    // i16'ya doyurur (üst sınır aynı), alt sınır `smax 0` (dav1d `sqshrn` + `smax`).
    let n = if BPC == 12 {
        vqshrn_high_n_s32::<5>(vqshrn_n_s32::<5>(lo), hi)
    } else {
        vqshrn_high_n_s32::<3>(vqshrn_n_s32::<3>(lo), hi)
    };
    vreinterpretq_u16_s16(vmaxq_s16(n, vdupq_n_s16(0)))
}

/// Dikey süzgeç (8 çıkış): `r[k]` = halkanın `k`. satırı (`r[6]` en yeni).
///
/// **8 bpc (dav1d `wiener_filter7_v_8bpc_neon`).** Halka değerleri `h_s = h_C - 2048 ∈
/// [-2048, 6143]`; çift toplamları `[-4096, 12286]` ⊂ i16. `smull`/`smlal` ×4 (32 bit;
/// `|toplam| ≤ 4 · 12286 · 2^15` < 2^31). `Σf_v = 128` → `Σ f_v h_s = Σ f_v h_C - 2^18`, C'nin
/// `-round_offset + Σ f_v h_C` toplamıyla aynı; `sqrshrun #11` = `(· + 1024) >> 11`, 0'da
/// doyma + `umin 255` = `iclip_pixel`.
///
/// **10 / 12 bpc.** Halka değerleri `[0, 2^15)`: çift toplamı i16'ya sığmaz, 7 `smlal`
/// (dikey simetri varsayılmaz).
#[target_feature(enable = "neon")]
#[inline]
fn wiener_v8<const BPC: u32, const FIVE: bool>(r: [uint16x8_t; 7], k: &VKat) -> uint16x8_t {
    let f = k.f;
    let v = |i: usize| vreinterpretq_s16_u16(r[i]);
    if BPC == 8 {
        let c = v(3);
        let b2 = vaddq_s16(v(2), v(4));
        let b1 = vaddq_s16(v(1), v(5));
        let mut lo = vmull_laneq_s16::<3>(vget_low_s16(c), f);
        lo = vmlal_laneq_s16::<2>(lo, vget_low_s16(b2), f);
        lo = vmlal_laneq_s16::<1>(lo, vget_low_s16(b1), f);
        let mut hi = vmull_high_laneq_s16::<3>(c, f);
        hi = vmlal_high_laneq_s16::<2>(hi, b2, f);
        hi = vmlal_high_laneq_s16::<1>(hi, b1, f);
        if !FIVE {
            let b0 = vaddq_s16(v(0), v(6));
            lo = vmlal_laneq_s16::<0>(lo, vget_low_s16(b0), f);
            hi = vmlal_high_laneq_s16::<0>(hi, b0, f);
        }
        let n = vqrshrun_high_n_s32::<11>(vqrshrun_n_s32::<11>(lo), hi);
        return vminq_u16(n, vreinterpretq_u16_s16(k.k16));
    }
    let mut acc_lo = vmlal_laneq_s16::<1>(k.init, vget_low_s16(v(1)), f);
    acc_lo = vmlal_laneq_s16::<2>(acc_lo, vget_low_s16(v(2)), f);
    acc_lo = vmlal_laneq_s16::<3>(acc_lo, vget_low_s16(v(3)), f);
    acc_lo = vmlal_laneq_s16::<4>(acc_lo, vget_low_s16(v(4)), f);
    acc_lo = vmlal_laneq_s16::<5>(acc_lo, vget_low_s16(v(5)), f);

    let mut acc_hi = vmlal_high_laneq_s16::<1>(k.init, v(1), f);
    acc_hi = vmlal_high_laneq_s16::<2>(acc_hi, v(2), f);
    acc_hi = vmlal_high_laneq_s16::<3>(acc_hi, v(3), f);
    acc_hi = vmlal_high_laneq_s16::<4>(acc_hi, v(4), f);
    acc_hi = vmlal_high_laneq_s16::<5>(acc_hi, v(5), f);

    if !FIVE {
        acc_lo = vmlal_laneq_s16::<0>(acc_lo, vget_low_s16(v(0)), f);
        acc_lo = vmlal_laneq_s16::<6>(acc_lo, vget_low_s16(v(6)), f);
        acc_hi = vmlal_high_laneq_s16::<0>(acc_hi, v(0), f);
        acc_hi = vmlal_high_laneq_s16::<6>(acc_hi, v(6), f);
    }

    // `sqshrun` → `[0, 65535]`, `umin` → `[0, 2^BPC - 1]` (`iclip_pixel`; yuvarlama `init`'te).
    let n = if BPC == 12 {
        vqshrun_high_n_s32::<9>(vqshrun_n_s32::<9>(acc_lo), acc_hi)
    } else {
        vqshrun_high_n_s32::<11>(vqshrun_n_s32::<11>(acc_lo), acc_hi)
    };
    vminq_u16(n, vreinterpretq_u16_s16(k.k16))
}

const fn wiener_v_init(bpc: u32) -> i32 {
    let round_bits_v = if bpc == 12 { 9 } else { 11 };
    let rounding_off_v = 1 << (round_bits_v - 1);
    let round_offset = 1 << (bpc as i32 + (round_bits_v - 1));
    -round_offset + rounding_off_v
}

/// 8 çıkış pikselini `dst[off ..]`'a yazar; `n < 8` ise yalnız ilk `n` piksel (sağ kenar,
/// [`wiener_sakla_kuyruk`]).
#[target_feature(enable = "neon")]
#[inline]
fn wiener_sakla<const BPC: u32>(dst: &mut [u8], off: usize, v: uint16x8_t, n: usize) {
    if n >= 8 {
        store_px8_u16::<BPC>(dst, off, v);
    } else {
        wiener_sakla_kuyruk::<BPC>(dst, off, v, n);
    }
}

/// [`wiener_sakla`]'nın satır sonu parçası (satır başına en çok bir kez).
#[target_feature(enable = "neon")]
#[inline(never)]
#[cold]
fn wiener_sakla_kuyruk<const BPC: u32>(dst: &mut [u8], off: usize, v: uint16x8_t, n: usize) {
    let mut t = [0u16; 8];
    store_u16x8(&mut t, v);
    for (k, &p) in t.iter().take(n).enumerate() {
        put::<BPC>(dst, off + k * bpp_of(BPC), i32::from(p));
    }
}

/// Halka satır uzunluğu (`w <= 384`, 8'in katına yuvarlanmış yazım); `H - 14` = genişlik sınırı.
const HALKA: usize = REST_UNIT_STRIDE + 8;

struct WienerState<const H: usize> {
    /// Yatay süzgeç sonuçlarının satır halkası (dav1d `t0..t6`; `t0` en eski satırın yerine
    /// yazılır). İlk değer çağrı başına bir kez; okunan her satır önce [`Self::filter_h`] ya
    /// da [`Self::filter_hv`] ile `0..w` (8'e yuvarlanmış) aralığında yazılır.
    hor: [[u16; H]; 6],
    ptrs: [usize; 7],
    hk: HKat,
    vk: VKat,
}

impl<const H: usize> WienerState<H> {
    /// Yalnız yatay: `row` satırını süzüp halkanın `r` satırına yazar.
    #[target_feature(enable = "neon")]
    fn filter_h<const BPC: u32, const FIVE: bool>(
        &mut self,
        c: &Ctx<'_>,
        dst: &[u8],
        row: RowRef,
        r: usize,
    ) {
        let (left, src) = c.row::<BPC>(dst, row);
        let avail = c.w
            + if c.edges.contains(LrEdgeFlags::HAVE_RIGHT) {
                3
            } else {
                0
            };
        let (hk, edges, w) = (self.hk, c.edges, c.w.min(H - 14));
        let out = &mut self.hor[r];
        let (mut a, mut b) = h_pencere::<BPC>(left, src, 0, avail, edges);
        let mut x = 0usize;
        loop {
            let xs = x.min(H - 22);
            store_u16x8(
                chunk_mut::<u16, 8>(out, xs),
                wiener_h8::<BPC, FIVE>(a, b, &hk),
            );
            x += 8;
            if x >= w || x + 13 > avail {
                break;
            }
            a = b;
            b = h_yeni8::<BPC>(src, x + 5);
        }
        while x < w {
            let (a, b) = h_pencere::<BPC>(left, src, x, avail, edges);
            let xs = x.min(H - 22);
            store_u16x8(
                chunk_mut::<u16, 8>(out, xs),
                wiener_h8::<BPC, FIVE>(a, b, &hk),
            );
            x += 8;
        }
    }

    /// Yalnız dikey (alt kenar kuyruğu): halkadaki 6 satır + son satırın tekrarı.
    #[target_feature(enable = "neon")]
    fn filter_v<const BPC: u32, const FIVE: bool>(
        &mut self,
        dst: &mut [u8],
        c: &Ctx<'_>,
        p_row: usize,
    ) {
        let off = p_row * c.stride;
        let (vk, w) = (self.vk, c.w.min(H - 14));
        let p = self.ptrs;
        let hor = &self.hor;
        let rows = [
            &hor[p[0]], &hor[p[1]], &hor[p[2]], &hor[p[3]], &hor[p[4]], &hor[p[5]],
        ];
        let mut x = 0usize;
        while x < w {
            let r = |k: usize| load_u16x8(chunk::<u16, 8>(rows[k], x));
            let v = wiener_v8::<BPC, FIVE>([r(0), r(1), r(2), r(3), r(4), r(5), r(5)], &vk);
            wiener_sakla::<BPC>(dst, off + x * bpp_of(BPC), v, w - x);
            x += 8;
        }
        self.ptrs.copy_within(1..6, 0);
    }

    /// Kaynaşık yatay + dikey (dav1d `wiener_filter7_hv`): aynı x döngüsünde yeni satırın
    /// yatayı ve çıkış satırının dikeyi; yatay sonuç halkaya doğrudan yazılır (kopya yok).
    /// `ptrs[6]` = `ptrs[0]` olabilir: her parçada önce okunur, sonra yazılır. `row0`'dan
    /// başlayan `n` ardışık satır tek çağrıda (satır başı kurulum ve sabitler satırlar boyunca
    /// yazmaçta; dav1d'de tek işlev içindeki satır döngüsünün eşi).
    #[target_feature(enable = "neon")]
    fn filter_hv<const BPC: u32, const FIVE: bool>(
        &mut self,
        dst: &mut [u8],
        c: &Ctx<'_>,
        p_row0: usize,
        row0: RowRef,
        n: usize,
    ) {
        let bpp = bpp_of(BPC);
        let avail = c.w
            + if c.edges.contains(LrEdgeFlags::HAVE_RIGHT) {
                3
            } else {
                0
            };
        // `w <= H - 14` sözleşmeden; derleyiciye halka sınırını kanıtlar.
        let (hk, vk, edges, w) = (self.hk, self.vk, c.edges, c.w.min(H - 14));
        // Halka satırları düz dizide: satır `k` = `o[k] .. o[k] + H`; satır dizinleri `p`
        // satırlar boyunca yazmaçta döndürülür, sonda `ptrs`'e yazılır.
        let mut p = self.ptrs;
        let hor = self.hor.as_flattened_mut();
        for i in 0..n {
            let p_row = p_row0 + i;
            let row = match row0 {
                RowRef::Main(r) => RowRef::Main(r + i),
                RowRef::Lpf(r) => RowRef::Lpf(r + i),
            };
            let out_off = p_row * c.stride;
            // Her satırda `min` ile: `o[k] <= 5 * H` derleyiciye görünür (sınır denetimi yok).
            let o = p.map(|i| i.min(5) * H);
            // Kaynak ana satır `src_row >= p_row + 3`: çıkış satırı (`out_off + w * bpp <=
            // (p_row + 1) * stride`) bölmenin altında, kaynak üstünde kalır.
            let bol = match row {
                RowRef::Main(r) => r * c.stride,
                RowRef::Lpf(_) => dst.len(),
            };
            let (alt, ust) = dst.split_at_mut(bol);
            let (left, src) = match row {
                RowRef::Main(r) => (
                    c.edges.contains(LrEdgeFlags::HAVE_LEFT).then_some(Src {
                        buf: c.left,
                        base: r * 4 * bpp,
                    }),
                    Src { buf: ust, base: 0 },
                ),
                RowRef::Lpf(_) => c.row::<BPC>(ust, row),
            };
            // 8 piksellik parça: yeni satırın yatayı (`(a, b)` = `p(x-3 .. x+13)`), halkadan 6 satır
            // + yeni satırla dikey, yeni satır halkaya (okumadan sonra; `o[6]` = `o[0]` olabilir).
            macro_rules! parca {
            ($x:expr, $a:expr, $b:expr) => {{
                // `x < w <= 384`, 8'in katı → `x <= 376`: `min` etkisiz, halka sınırını kanıtlar.
                let x = ($x).min(H - 22);
                let hn = wiener_h8::<BPC, FIVE>($a, $b, &hk);
                let r = |k: usize| load_u16x8(chunk::<u16, 8>(hor, o[k] + x));
                let v = wiener_v8::<BPC, FIVE>([r(0), r(1), r(2), r(3), r(4), r(5), hn], &vk);
                store_u16x8(chunk_mut::<u16, 8>(hor, o[6] + x), hn);
                wiener_sakla::<BPC>(alt, out_off + x * bpp, v, w - x);
            }};
        }
            // Pencere taşınır (dav1d `mov v2, v4` + tek yükleme): iç bölgede parça başına yalnız
            // `p(x+5 .. x+13)` yüklenir. Kenar pencereleri ([`h_pencere`]) iç döngünün dışında:
            // döngüde çağrı kalmaz, sabit vektörler yazmaçta tutulur. (16 piksel / tur açılımı
            // ölçüldü: yazmaç taşması arttı, 8 piksel / turdan yavaş.)
            let (mut a, mut b) = h_pencere::<BPC>(left, src, 0, avail, edges);
            parca!(0, a, b);
            // İç parçalar `x = 8 + 8j`, `j < m`: iç pencere `x + 13 <= avail`. `avail <= w + 3`
            // olduğundan bu tam 8 çıkışı da (`x + 8 <= w - 2`) gerektirir. Giriş / çıkış tam boyda
            // dilimlenir; `chunks_exact` + `zip` tek sayaçlı döngü verir, sınır denetimi kalmaz
            // (dav1d iç döngüsünün eşi).
            let m = if avail >= 21 { (avail - 21) / 8 + 1 } else { 0 };
            let mut x = 8usize;
            if m > 0 {
                let g = 8 * bpp;
                let s0 = src.base + 13 * bpp;
                let d0 = out_off + 8 * bpp;
                let ic_src = &src.buf[s0..s0 + m * g];
                let ic_dst = &mut alt[d0..d0 + m * g];
                for (sc, dc) in ic_src.chunks_exact(g).zip(ic_dst.chunks_exact_mut(g)) {
                    a = b;
                    b = if BPC == 8 {
                        vreinterpretq_s16_u16(vmovl_u8(load_u8x8(chunk::<u8, 8>(sc, 0))))
                    } else {
                        vreinterpretq_s16_u16(load_px8_u16::<BPC>(sc, 0))
                    };
                    let xx = x.min(H - 22);
                    let hn = wiener_h8::<BPC, FIVE>(a, b, &hk);
                    let r = |k: usize| load_u16x8(chunk::<u16, 8>(hor, o[k] + xx));
                    let v = wiener_v8::<BPC, FIVE>([r(0), r(1), r(2), r(3), r(4), r(5), hn], &vk);
                    store_u16x8(chunk_mut::<u16, 8>(hor, o[6] + xx), hn);
                    store_px8_u16::<BPC>(dc, 0, v);
                    x += 8;
                }
            }
            while x < w {
                let (a, b) = h_pencere::<BPC>(left, src, x, avail, edges);
                parca!(x, a, b);
                x += 8;
            }
            p.copy_within(1..7, 0);
            p[6] = p[0];
        }
        self.ptrs = p;
    }
}

#[target_feature(enable = "neon")]
pub(super) fn wiener_neon<const BPC: u32, const FIVE: bool>(
    dst: &mut [u8],
    stride: usize,
    left: &[u8],
    lpf: &[u8],
    lpf_stride: usize,
    lpf_x: usize,
    w: usize,
    h: usize,
    filter: &[[i16; 8]; 2],
    edges: LrEdgeFlags,
) {
    let c = Ctx {
        left,
        lpf,
        stride,
        lpf_stride,
        lpf_x,
        w,
        edges,
    };
    // Halka çağrı başına sıfırlanır; dar birimde (`w <= 64`) satır boyu `64 + 14` olan kopya
    // sıfırlamayı ~5 kat kısaltır (bkz. [`sgr_neon`]). İçerik iki kopyada aynı.
    if w <= KUCUK_W {
        wiener_sec::<BPC, FIVE, { KUCUK_W + 14 }>(dst, &c, h, filter);
    } else {
        wiener_sec::<BPC, FIVE, HALKA>(dst, &c, h, filter);
    }
}

/// İki halka kopyası ayrı işlevde (`inline(never)`, bkz. [`sgr_sec`]).
#[target_feature(enable = "neon")]
#[inline(never)]
fn wiener_sec<const BPC: u32, const FIVE: bool, const H: usize>(
    dst: &mut [u8],
    c: &Ctx<'_>,
    h: usize,
    filter: &[[i16; 8]; 2],
) {
    let mut st = WienerState::<H> {
        hor: [[0; H]; 6],
        ptrs: [0; 7],
        hk: HKat::kur::<BPC>(&filter[0]),
        vk: HKat::kur_v::<BPC>(&filter[1]),
    };
    let mut h = h;
    let mut src_row = 0usize;
    let mut p_row = 0usize;

    let tail: usize = 'akis: {
        if c.edges.contains(LrEdgeFlags::HAVE_TOP) {
            st.ptrs[..6].copy_from_slice(&[0, 0, 1, 2, 2, 2]);
            st.filter_h::<BPC, FIVE>(c, dst, RowRef::Lpf(0), 0);
            st.filter_h::<BPC, FIVE>(c, dst, RowRef::Lpf(1), 1);
            st.filter_h::<BPC, FIVE>(c, dst, RowRef::Main(src_row), 2);
            src_row += 1;
            h -= 1;
            if h == 0 {
                break 'akis 1;
            }
            st.ptrs[4] = 3;
            st.ptrs[5] = 3;
            st.filter_h::<BPC, FIVE>(c, dst, RowRef::Main(src_row), 3);
            src_row += 1;
            h -= 1;
            if h == 0 {
                break 'akis 2;
            }
            st.ptrs[5] = 4;
            st.filter_h::<BPC, FIVE>(c, dst, RowRef::Main(src_row), 4);
            src_row += 1;
            h -= 1;
            if h == 0 {
                break 'akis 3;
            }
        } else {
            st.ptrs[..6].copy_from_slice(&[0; 6]);
            st.filter_h::<BPC, FIVE>(c, dst, RowRef::Main(src_row), 0);
            src_row += 1;
            h -= 1;
            if h == 0 {
                break 'akis 1;
            }
            st.ptrs[4] = 1;
            st.ptrs[5] = 1;
            st.filter_h::<BPC, FIVE>(c, dst, RowRef::Main(src_row), 1);
            src_row += 1;
            h -= 1;
            if h == 0 {
                break 'akis 2;
            }
            st.ptrs[5] = 2;
            st.filter_h::<BPC, FIVE>(c, dst, RowRef::Main(src_row), 2);
            src_row += 1;
            h -= 1;
            if h == 0 {
                break 'akis 3;
            }
            st.ptrs[6] = 3;
            st.filter_hv::<BPC, FIVE>(dst, c, p_row, RowRef::Main(src_row), 1);
            src_row += 1;
            p_row += 1;
            h -= 1;
            if h == 0 {
                break 'akis 3;
            }
            st.ptrs[6] = 4;
            st.filter_hv::<BPC, FIVE>(dst, c, p_row, RowRef::Main(src_row), 1);
            src_row += 1;
            p_row += 1;
            h -= 1;
            if h == 0 {
                break 'akis 3;
            }
        }

        st.ptrs[6] = st.ptrs[5] + 1;
        st.filter_hv::<BPC, FIVE>(dst, c, p_row, RowRef::Main(src_row), h);
        p_row += h;

        if !c.edges.contains(LrEdgeFlags::HAVE_BOTTOM) {
            break 'akis 3;
        }
        st.filter_hv::<BPC, FIVE>(dst, c, p_row, RowRef::Lpf(6), 2);
        p_row += 2;
        1
    };

    for _ in 0..tail {
        st.filter_v::<BPC, FIVE>(dst, c, p_row);
        p_row += 1;
    }
}

// ============================================================================
// SGR (5×5, 3×3, mix — 8 ve 10 bpc)
// ============================================================================

/// Kutu süzgecinin `A` (`sq`, 32 bit) / `B` (`s`, `x_by_x` değeri `≤ 256`, u16) satırları.
struct Rows<const N: usize, const S: usize> {
    sq: [[i32; S]; N],
    s: [[u16; S]; N],
}

impl<const N: usize, const S: usize> Rows<N, S> {
    fn new() -> Self {
        Self {
            sq: [[0; S]; N],
            s: [[0; S]; N],
        }
    }
}

/// Döngü içi [`pencere`]: iç parça satır içinde, kenar parçası satır dışı (satır başına iki
/// kez; iç döngü kodu küçük kalır ve satır içine alınır).
#[target_feature(enable = "neon")]
#[inline]
fn pencere_dongu<const BPC: u32, const R: usize>(
    left: Option<Src<'_>>,
    src: Src<'_>,
    x: usize,
    avail: usize,
    edges: LrEdgeFlags,
) -> (int16x8_t, int16x8_t) {
    let bpp = bpp_of(BPC);
    if x >= R && x - R + 16 <= avail {
        let o = src.base + (x - R) * bpp;
        if BPC == 8 {
            let v = load_u8x16(chunk::<u8, 16>(src.buf, o));
            return (
                vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(v))),
                vreinterpretq_s16_u16(vmovl_high_u8(v)),
            );
        }
        return (
            vreinterpretq_s16_u16(load_px8_u16::<BPC>(src.buf, o)),
            vreinterpretq_s16_u16(load_px8_u16::<BPC>(src.buf, o + 16)),
        );
    }
    pencere_kenar_disari::<BPC, R>(left, src, x, avail, edges)
}

#[target_feature(enable = "neon")]
#[inline(never)]
fn pencere_kenar_disari<const BPC: u32, const R: usize>(
    left: Option<Src<'_>>,
    src: Src<'_>,
    x: usize,
    avail: usize,
    edges: LrEdgeFlags,
) -> (int16x8_t, int16x8_t) {
    h_pencere_vek::<BPC, R>(left, src, x, avail, edges)
}

/// Satır kutu toplamları (dav1d `sumsq` / `sum`): `sum` u16 (en çok `5 · 4095 = 20475`),
/// `sumsq` 32 bit.
struct Toplam<const N: usize, const S: usize> {
    sq: [[i32; S]; N],
    s: [[u16; S]; N],
}

impl<const N: usize, const S: usize> Toplam<N, S> {
    fn new() -> Self {
        Self {
            sq: [[0; S]; N],
            s: [[0; S]; N],
        }
    }
}

/// Bir satırın yatay kutu toplamları (dav1d `sgr_box{3,5,35}_row_h`): çıkış `j` = merkez
/// `j - 1` (`j ∈ 0 .. w + 2`, 8'e yuvarlanmış yazım). Kaynak penceresi [`pencere`] (`R` =
/// en geniş kutunun yarıçapı + 1 = 2 / 3): ara tampon ve sıfırlama yok. `UC` / `BES`: 3×3 /
/// 5×5 toplamları (mix'te ikisi tek geçişte).
#[target_feature(enable = "neon")]
#[inline]
fn kutu_satir<const BPC: u32, const R: usize, const UC: bool, const BES: bool, const S: usize>(
    t3: Option<(&mut [i32; S], &mut [u16; S])>,
    t5: Option<(&mut [i32; S], &mut [u16; S])>,
    left: Option<Src<'_>>,
    src: Src<'_>,
    w: usize,
    edges: LrEdgeFlags,
) {
    let avail = w + if edges.contains(LrEdgeFlags::HAVE_RIGHT) {
        R
    } else {
        0
    };
    let (mut t3, mut t5) = (t3, t5);
    let n = (w + 2).min(S - 14);
    let bpp = bpp_of(BPC);
    // Kenar parçaları (`j = 0` ve iç bölgenin sağı): pencere + dizinli yazım.
    macro_rules! parca {
        ($j:expr, $q0:expr, $q1:expr) => {{
            let j: usize = $j;
            let (s3, sq3, s5, sq5) = kutu_hesap::<R, UC, BES>($q0, $q1);
            if UC && let Some((sq, sm)) = t3.as_mut() {
                kutu_yaz(
                    chunk_mut::<u16, 8>(&mut sm[..], j),
                    chunk_mut::<i32, 8>(&mut sq[..], j),
                    s3,
                    sq3,
                );
            }
            if BES && let Some((sq, sm)) = t5.as_mut() {
                kutu_yaz(
                    chunk_mut::<u16, 8>(&mut sm[..], j),
                    chunk_mut::<i32, 8>(&mut sq[..], j),
                    s5,
                    sq5,
                );
            }
        }};
    }
    let pen = |j: usize| {
        let (q0, q1) = pencere_dongu::<BPC, R>(left, src, j, avail, edges);
        (vreinterpretq_u16_s16(q0), vreinterpretq_u16_s16(q1))
    };
    let (q0, mut q1) = pen(0);
    parca!(0, q0, q1);
    // İç parçalar `j = 8 + 8k`, `k < m`: pencere `p(j - R .. j - R + 16)` kaynak içinde (`j - R +
    // 16 <= avail`) ve `j < n`. Pencere taşınır (dav1d `mov v0, v1` + tek yükleme); giriş / çıkış
    // tam boyda dilimlenir, `chunks_exact` + `zip` tek sayaçlı döngü verir (sınır denetimi yok).
    let m1 = if avail + R >= 24 {
        (avail + R - 24) / 8 + 1
    } else {
        0
    };
    let m = m1.min((n - 1) / 8);
    let mut j = 8usize;
    if m > 0 {
        let g = 8 * bpp;
        let s0 = src.base + (16 - R) * bpp;
        let ic = src.buf[s0..s0 + m * g].chunks_exact(g);
        let yukle = |sc: &[u8]| {
            if BPC == 8 {
                vmovl_u8(load_u8x8(chunk::<u8, 8>(sc, 0)))
            } else {
                load_px8_u16::<BPC>(sc, 0)
            }
        };
        let e = 8 + 8 * m;
        match (t3.as_mut(), t5.as_mut()) {
            (Some((sq3, sm3)), Some((sq5, sm5))) if UC && BES => {
                let it = sm3[8..e]
                    .as_chunks_mut::<8>()
                    .0
                    .iter_mut()
                    .zip(sq3[8..e].as_chunks_mut::<8>().0.iter_mut())
                    .zip(
                        sm5[8..e]
                            .as_chunks_mut::<8>()
                            .0
                            .iter_mut()
                            .zip(sq5[8..e].as_chunks_mut::<8>().0.iter_mut()),
                    );
                for (sc, ((a3, b3), (a5, b5))) in ic.zip(it) {
                    let q0 = q1;
                    q1 = yukle(sc);
                    let (s3, sq3, s5, sq5) = kutu_hesap::<R, UC, BES>(q0, q1);
                    kutu_yaz(a3, b3, s3, sq3);
                    kutu_yaz(a5, b5, s5, sq5);
                }
            }
            (Some((sq, sm)), _) if UC => {
                let it = sm[8..e]
                    .as_chunks_mut::<8>()
                    .0
                    .iter_mut()
                    .zip(sq[8..e].as_chunks_mut::<8>().0.iter_mut());
                for (sc, (a, b)) in ic.zip(it) {
                    let q0 = q1;
                    q1 = yukle(sc);
                    let (s3, sq3, _, _) = kutu_hesap::<R, UC, BES>(q0, q1);
                    kutu_yaz(a, b, s3, sq3);
                }
            }
            (_, Some((sq, sm))) if BES => {
                let it = sm[8..e]
                    .as_chunks_mut::<8>()
                    .0
                    .iter_mut()
                    .zip(sq[8..e].as_chunks_mut::<8>().0.iter_mut());
                for (sc, (a, b)) in ic.zip(it) {
                    let q0 = q1;
                    q1 = yukle(sc);
                    let (_, _, s5, sq5) = kutu_hesap::<R, UC, BES>(q0, q1);
                    kutu_yaz(a, b, s5, sq5);
                }
            }
            _ => {}
        }
        j = e;
    }
    while j < n {
        let (q0, q1) = pen(j);
        parca!(j, q0, q1);
        j += 8;
    }
}

/// Bir pencereden (`q0, q1` = `p(j - R .. j - R + 16)`) 8 çıkışın 3×3 / 5×5 toplamları: `(s3,
/// sq3, s5, sq5)` (kullanılmayan kip sıfır).
#[target_feature(enable = "neon")]
#[inline]
fn kutu_hesap<const R: usize, const UC: bool, const BES: bool>(
    q0: uint16x8_t,
    q1: uint16x8_t,
) -> (
    uint16x8_t,
    (uint32x4_t, uint32x4_t),
    uint16x8_t,
    (uint32x4_t, uint32x4_t),
) {
    // `e(k)` = `p(j - R + k ..)`; 3×3 merkez `j - 1` → `p(j - 2 .. j + 1)` = `e(R - 2 ..)`.
    let e1 = vextq_u16::<1>(q0, q1);
    let e2 = vextq_u16::<2>(q0, q1);
    let e3 = vextq_u16::<3>(q0, q1);
    let kare = |a: uint16x8_t, b: uint16x8_t, c: uint16x8_t| {
        let mut lo = vmull_u16(vget_low_u16(a), vget_low_u16(a));
        lo = vmlal_u16(lo, vget_low_u16(b), vget_low_u16(b));
        lo = vmlal_u16(lo, vget_low_u16(c), vget_low_u16(c));
        let mut hi = vmull_high_u16(a, a);
        hi = vmlal_high_u16(hi, b, b);
        hi = vmlal_high_u16(hi, c, c);
        (lo, hi)
    };
    let (a3, b3, c3) = if R == 2 { (q0, e1, e2) } else { (e1, e2, e3) };
    let s3 = vaddq_u16(vaddq_u16(a3, b3), c3);
    let (sq3_lo, sq3_hi) = kare(a3, b3, c3);
    if !BES {
        let z = vdupq_n_u32(0);
        return (s3, (sq3_lo, sq3_hi), vdupq_n_u16(0), (z, z));
    }
    let e4 = vextq_u16::<4>(q0, q1);
    let s5 = vaddq_u16(vaddq_u16(s3, q0), e4);
    let mut lo = vmlal_u16(sq3_lo, vget_low_u16(q0), vget_low_u16(q0));
    lo = vmlal_u16(lo, vget_low_u16(e4), vget_low_u16(e4));
    let mut hi = vmlal_high_u16(sq3_hi, q0, q0);
    hi = vmlal_high_u16(hi, e4, e4);
    (s3, (sq3_lo, sq3_hi), s5, (lo, hi))
}

/// 8 çıkışlık `sum` / `sumsq` yazımı.
#[target_feature(enable = "neon")]
#[inline]
fn kutu_yaz(sm: &mut [u16; 8], sq: &mut [i32; 8], s: uint16x8_t, q: (uint32x4_t, uint32x4_t)) {
    store_u16x8(sm, s);
    store_i32x4(chunk_mut::<i32, 4>(sq, 0), vreinterpretq_s32_u32(q.0));
    store_i32x4(chunk_mut::<i32, 4>(sq, 4), vreinterpretq_s32_u32(q.1));
}

/// 3×3 satır toplamları.
#[target_feature(enable = "neon")]
fn box3_row_h_neon<const BPC: u32, const S: usize>(
    sumsq: &mut [i32; S],
    sum: &mut [u16; S],
    left: Option<Src<'_>>,
    src: Src<'_>,
    w: usize,
    edges: LrEdgeFlags,
) {
    kutu_satir::<BPC, 2, true, false, S>(Some((sumsq, sum)), None, left, src, w, edges);
}

/// 5×5 satır toplamları.
#[target_feature(enable = "neon")]
fn box5_row_h_neon<const BPC: u32, const S: usize>(
    sumsq: &mut [i32; S],
    sum: &mut [u16; S],
    left: Option<Src<'_>>,
    src: Src<'_>,
    w: usize,
    edges: LrEdgeFlags,
) {
    kutu_satir::<BPC, 3, false, true, S>(None, Some((sumsq, sum)), left, src, w, edges);
}

/// mix: 3×3 ve 5×5 satır toplamları tek geçişte (dav1d `sgr_box35_row_h`).
#[target_feature(enable = "neon")]
fn box35_row_h_neon<const BPC: u32, const S: usize>(
    t3: (&mut [i32; S], &mut [u16; S]),
    t5: (&mut [i32; S], &mut [u16; S]),
    left: Option<Src<'_>>,
    src: Src<'_>,
    w: usize,
    edges: LrEdgeFlags,
) {
    kutu_satir::<BPC, 3, true, true, S>(Some(t3), Some(t5), left, src, w, edges);
}

/// `SGR_X_BY_X`'in sıkıştırılmış biçimi (dav1d `x_by_x_tables`): `RangeMins` (32), `DiffMasks`
/// (32), `RefLo` (16). `z >= 16` için `x = RangeMins[z >> 3] + popcnt(DiffMasks[z >> 3] <<
/// (z & 7))` (8'li grupta tablo birer birer azalır; bit `7 - k` = `k` ile `k + 1` arası
/// değişim), `z < 16` için `RefLo[z]` (diğer ikisi 0). Derleme anında `SGR_X_BY_X`'ten
/// türetilir; adım koşulu derleme anında, 256 değerin eşitliği birim testte denetlenir.
const XBYX_TBL: [u8; 80] = {
    let t = &SGR_X_BY_X;
    let mut o = [0u8; 80];
    let mut i = 2;
    while i < 32 {
        o[i] = t[8 * i + 7];
        let mut m = 0u8;
        let mut k = 0;
        while k < 7 {
            let d = t[8 * i + k] - t[8 * i + k + 1];
            assert!(d <= 1);
            if d == 1 {
                m |= 1 << (7 - k);
            }
            k += 1;
        }
        o[32 + i] = m;
        i += 1;
    }
    let mut k = 0;
    while k < 16 {
        o[64 + k] = t[k];
        k += 1;
    }
    o
};

/// 8 sütun için `A` / `B` (dav1d `sgr_box{3,5}_vert` gövdesi): `a`, `b` `BPC - 8` (`b`) / `2 ·
/// (BPC - 8)` (`a`) bit yuvarlanarak küçültülür (`srshr` / `urshr`), `p = max(a·N − b², 0)`
/// (`uqsub`), `z = min((p·s + 2^19) >> 20, 255)` (`uqshrn #16` + `uqrshrn #4`; `p·s < 2^32`), `x
/// = x_by_x[z]` (`tbl` + `ushl` + `cnt`), `A = (x·b·one_by_x + 2^11) >> 12` (`urshr`), `B = x`.
/// `b16`: ham `b` (u16; 12 bpc 5×5 dışında), `t`: ham `b` 32 bit (yalnız 12 bpc 5×5, `25 · 4095`
/// u16'yı aşar).
#[target_feature(enable = "neon")]
#[inline]
fn calc_ab8<const BPC: u32, const N: u32>(
    q: (int32x4_t, int32x4_t),
    b16: uint16x8_t,
    t: (uint32x4_t, uint32x4_t),
    s: u32,
    tbl: &XTbl,
) -> (int32x4_t, int32x4_t, uint16x8_t) {
    let genis = BPC == 12 && N == 25;
    let one_by_x = if N == 25 { 164 } else { 455 };
    let a = |v: int32x4_t| {
        vreinterpretq_u32_s32(if BPC == 12 {
            vrshrq_n_s32::<8>(v)
        } else if BPC == 10 {
            vrshrq_n_s32::<4>(v)
        } else {
            v
        })
    };
    // Ölçekli `b` u16: 12 bpc 5×5'te en çok `(25 · 4095 + 8) >> 4 = 6398`.
    let bs = if genis {
        vmovn_high_u32(vmovn_u32(vrshrq_n_u32::<4>(t.0)), vrshrq_n_u32::<4>(t.1))
    } else if BPC == 12 {
        vrshrq_n_u16::<4>(b16)
    } else if BPC == 10 {
        vrshrq_n_u16::<2>(b16)
    } else {
        b16
    };
    let p0 = vqsubq_u32(
        vmulq_n_u32(a(q.0), N),
        vmull_u16(vget_low_u16(bs), vget_low_u16(bs)),
    );
    let p1 = vqsubq_u32(vmulq_n_u32(a(q.1), N), vmull_high_u16(bs, bs));
    let z16 = vqshrn_high_n_u32::<16>(vqshrn_n_u32::<16>(vmulq_n_u32(p0, s)), vmulq_n_u32(p1, s));
    let z8 = vqrshrn_n_u16::<4>(z16);
    let hi = vshr_n_u8::<3>(z8);
    let dif = vqtbl2_u8(tbl.fark, hi);
    let min = vqtbl2_u8(tbl.min, hi);
    let lo = vqtbl1_u8(tbl.alt, z8);
    let say = vcnt_u8(vshl_u8(dif, vreinterpret_s8_u8(vand_u8(z8, vdup_n_u8(7)))));
    let x = vmovl_u8(vadd_u8(vadd_u8(lo, min), say));
    let (xb0, xb1) = if genis {
        (
            vmulq_u32(vmovl_u16(vget_low_u16(x)), t.0),
            vmulq_u32(vmovl_high_u16(x), t.1),
        )
    } else {
        (
            vmull_u16(vget_low_u16(x), vget_low_u16(b16)),
            vmull_high_u16(x, b16),
        )
    };
    let ab = |xb: uint32x4_t| vreinterpretq_s32_u32(vrshrq_n_u32::<12>(vmulq_n_u32(xb, one_by_x)));
    (ab(xb0), ab(xb1), x)
}

/// [`XBYX_TBL`] yazmaçta (çağrı başına bir kez yüklenir).
#[derive(Clone, Copy)]
struct XTbl {
    min: uint8x16x2_t,
    fark: uint8x16x2_t,
    alt: uint8x16_t,
}

impl XTbl {
    #[target_feature(enable = "neon")]
    fn yukle() -> Self {
        let l = |o: usize| load_u8x16(chunk::<u8, 16>(&XBYX_TBL, o));
        Self {
            min: uint8x16x2_t(l(0), l(16)),
            fark: uint8x16x2_t(l(32), l(48)),
            alt: l(64),
        }
    }
}

/// 8 sütunluk dikey toplamı `A` / `B`'ye çevirir ([`calc_ab8`]) ve yazar.
#[target_feature(enable = "neon")]
#[inline]
fn ab_yaz8<const BPC: u32, const N: u32, const S: usize>(
    oa: &mut [i32; S],
    ob: &mut [u16; S],
    x: usize,
    q: (int32x4_t, int32x4_t),
    b16: uint16x8_t,
    t: (uint32x4_t, uint32x4_t),
    s: u32,
    tbl: &XTbl,
) {
    let (a0, a1, bx) = calc_ab8::<BPC, N>(q, b16, t, s, tbl);
    store_i32x4(chunk_mut::<i32, 4>(oa, x), a0);
    store_i32x4(chunk_mut::<i32, 4>(oa, x + 4), a1);
    store_u16x8(chunk_mut::<u16, 8>(ob, x), bx);
}

/// 3×3 dikey: 3 satırın toplamı (u16: en çok `9 · 4095 = 36855`), `A` / `B` (8 şerit / tur).
#[target_feature(enable = "neon")]
fn box3_vert_neon<const BPC: u32, const K: usize, const S: usize>(
    sums: &Toplam<3, S>,
    sp: &mut [usize; 3],
    ab: &mut Rows<K, S>,
    out: usize,
    w: usize,
    s: u32,
) {
    let tbl = XTbl::yukle();
    let (oa, ob) = (&mut ab.sq[out], &mut ab.s[out]);
    let (q0, q1, q2) = (&sums.sq[sp[0]], &sums.sq[sp[1]], &sums.sq[sp[2]]);
    let (s0, s1, s2) = (&sums.s[sp[0]], &sums.s[sp[1]], &sums.s[sp[2]]);
    let len = (w + 2).min(S - 14);
    let mut x = 0usize;
    while x < len {
        let q = |o: usize| {
            vaddq_s32(
                vaddq_s32(
                    load_i32x4(chunk::<i32, 4>(q0, x + o)),
                    load_i32x4(chunk::<i32, 4>(q1, x + o)),
                ),
                load_i32x4(chunk::<i32, 4>(q2, x + o)),
            )
        };
        let t = vaddq_u16(
            vaddq_u16(
                load_u16x8(chunk::<u16, 8>(s0, x)),
                load_u16x8(chunk::<u16, 8>(s1, x)),
            ),
            load_u16x8(chunk::<u16, 8>(s2, x)),
        );
        let t32 = (vdupq_n_u32(0), vdupq_n_u32(0));
        ab_yaz8::<BPC, 9, S>(oa, ob, x, (q(0), q(4)), t, t32, s, &tbl);
        x += 8;
    }
    sp.rotate_left(1);
}

/// 5×5 dikey: 5 satırın toplamı (12 bpc'de `25 · 4095` u16'yı aşar: 32 bit toplanır).
#[target_feature(enable = "neon")]
fn box5_vert_neon<const BPC: u32, const S: usize>(
    sums: &Toplam<5, S>,
    sp: &mut [usize; 5],
    ab: &mut Rows<2, S>,
    out: usize,
    w: usize,
    s: u32,
) {
    let tbl = XTbl::yukle();
    let (oa, ob) = (&mut ab.sq[out], &mut ab.s[out]);
    let q = [
        &sums.sq[sp[0]],
        &sums.sq[sp[1]],
        &sums.sq[sp[2]],
        &sums.sq[sp[3]],
        &sums.sq[sp[4]],
    ];
    let t = [
        &sums.s[sp[0]],
        &sums.s[sp[1]],
        &sums.s[sp[2]],
        &sums.s[sp[3]],
        &sums.s[sp[4]],
    ];
    let len = (w + 2).min(S - 14);
    let mut x = 0usize;
    while x < len {
        let vq = |o: usize| {
            let l = |k: usize| load_i32x4(chunk::<i32, 4>(q[k], x + o));
            vaddq_s32(
                vaddq_s32(vaddq_s32(l(0), l(1)), vaddq_s32(l(2), l(3))),
                l(4),
            )
        };
        let u = |k: usize| load_u16x8(chunk::<u16, 8>(t[k], x));
        let (b16, vt) = if BPC == 12 {
            let lo = vaddq_u32(
                vaddq_u32(
                    vaddl_u16(vget_low_u16(u(0)), vget_low_u16(u(1))),
                    vaddl_u16(vget_low_u16(u(2)), vget_low_u16(u(3))),
                ),
                vmovl_u16(vget_low_u16(u(4))),
            );
            let hi = vaddq_u32(
                vaddq_u32(vaddl_high_u16(u(0), u(1)), vaddl_high_u16(u(2), u(3))),
                vmovl_high_u16(u(4)),
            );
            (vdupq_n_u16(0), (lo, hi))
        } else {
            // 8 / 10 bpc: en çok `25 · 1023 = 25575` (u16).
            let s16 = vaddq_u16(
                vaddq_u16(vaddq_u16(u(0), u(1)), vaddq_u16(u(2), u(3))),
                u(4),
            );
            (s16, (vdupq_n_u32(0), vdupq_n_u32(0)))
        };
        ab_yaz8::<BPC, 25, S>(oa, ob, x, (vq(0), vq(4)), b16, vt, s, &tbl);
        x += 8;
    }
    sp.rotate_left(2);
}

#[target_feature(enable = "neon")]
fn finish_filter_row1_neon<const BPC: u32, const K: usize, const S: usize>(
    tmp: &mut [i32],
    src: Src<'_>,
    ab: &Rows<K, S>,
    ap: [usize; 3],
    w: usize,
) {
    let (b0, b1, b2) = (&ab.s[ap[0]], &ab.s[ap[1]], &ab.s[ap[2]]);
    let (a0, a1, a2) = (&ab.sq[ap[0]], &ab.sq[ap[1]], &ab.sq[ap[2]]);
    let r256 = vdupq_n_s32(1 << 8);
    let bpp = bpp_of(BPC);

    let mut i = 0usize;
    while i + 8 <= w {
        let s8 = load_px8_u16::<BPC>(src.buf, src.base + i * bpp);
        let j = i + 1;
        // B tarafı u16: `4·(5·256) + 3·(4·256) = 8192` (dav1d 16 bit).
        let u = |r: &[u16; S], o: usize| load_u16x8(chunk::<u16, 8>(r, o));
        let b_cross = vaddq_u16(
            vaddq_u16(u(b1, j), u(b1, j - 1)),
            vaddq_u16(u(b1, j + 1), vaddq_u16(u(b0, j), u(b2, j))),
        );
        let b_diag = vaddq_u16(
            vaddq_u16(u(b0, j - 1), u(b2, j - 1)),
            vaddq_u16(u(b0, j + 1), u(b2, j + 1)),
        );
        let a_sum = vaddq_u16(vshlq_n_u16::<2>(b_cross), vmulq_n_u16(b_diag, 3));
        for half in 0..2 {
            let k = i + half * 4;
            let j = k + 1;
            let a_cross = vaddq_s32(
                vaddq_s32(
                    load_i32x4(chunk::<i32, 4>(a1, j)),
                    load_i32x4(chunk::<i32, 4>(a1, j - 1)),
                ),
                vaddq_s32(
                    load_i32x4(chunk::<i32, 4>(a1, j + 1)),
                    vaddq_s32(
                        load_i32x4(chunk::<i32, 4>(a0, j)),
                        load_i32x4(chunk::<i32, 4>(a2, j)),
                    ),
                ),
            );
            let a_diag = vaddq_s32(
                vaddq_s32(
                    load_i32x4(chunk::<i32, 4>(a0, j - 1)),
                    load_i32x4(chunk::<i32, 4>(a2, j - 1)),
                ),
                vaddq_s32(
                    load_i32x4(chunk::<i32, 4>(a0, j + 1)),
                    load_i32x4(chunk::<i32, 4>(a2, j + 1)),
                ),
            );
            let b_sum = vaddq_s32(vmulq_n_s32(a_cross, 4), vmulq_n_s32(a_diag, 3));
            let carp = if half == 0 {
                vmull_u16(vget_low_u16(a_sum), vget_low_u16(s8))
            } else {
                vmull_high_u16(a_sum, s8)
            };
            let out = vshrq_n_s32::<9>(vaddq_s32(
                vsubq_s32(b_sum, vreinterpretq_s32_u32(carp)),
                r256,
            ));
            store_i32x4(chunk_mut::<i32, 4>(tmp, k), out);
        }
        i += 8;
    }
    let g = |r: &[u16; S], k: usize| i32::from(r[k]);
    while i < w {
        let j = i + 1;
        let a = (g(b1, j) + g(b1, j - 1) + g(b1, j + 1) + g(b0, j) + g(b2, j)) * 4
            + (g(b0, j - 1) + g(b2, j - 1) + g(b0, j + 1) + g(b2, j + 1)) * 3;
        let b = (a1[j] + a1[j - 1] + a1[j + 1] + a0[j] + a2[j]) * 4
            + (a0[j - 1] + a2[j - 1] + a0[j + 1] + a2[j + 1]) * 3;
        tmp[i] = coef::<BPC>((b - a * src.at::<BPC>(i as isize) + (1 << 8)) >> 9);
        i += 1;
    }
}

/// SGR `finish` çekirdeklerinin çıkışı. Pikseller `dst`'nin satırlarından (`dst[off[r] ..]`)
/// okunur, 8 piksellik `t` (`(b - a·src + r) >> k`, 32 bit) kipe (`M`) göre işlenir:
/// - [`CIK_TMP`]: `tmp`'e yazılır (sonra ayrı karışım).
/// - [`CIK_TEK`]: `dst = iclip_pixel(s + ((w0·t + 2^10) >> 11))` (dav1d
///   `sgr_finish_weighted{1,2}`).
/// - [`CIK_MIX`]: `tmp` = önceden yazılmış 5×5 çıkışı `t5`, `t` 3×3 çıkışı; `dst =
///   iclip_pixel(s + ((w0·t5 + w1·t + 2^10) >> 11))` (dav1d `sgr_weighted2`, 3×3 `tmp`'i yok).
///
/// Karışık kiplerde `t` yazmaçtayken karıştırılıp `dst`'ye yazılır: ara dizi yazılıp yeniden
/// okunmaz. Bir parça hem okunur hem yazılır: çekirdek `px8(r, i)`'yi `yaz8(r, i, ..)`'dan önce
/// okur; `finish` başka satırın / parçanın pikselini okumaz.
struct Cikis<'a, const S: usize> {
    dst: &'a mut [u8],
    off: [usize; 2],
    tmp: &'a mut [[i32; S]; 2],
    w0: i32,
    w1: i32,
    ust: uint16x8_t,
}

const CIK_TMP: u8 = 0;
const CIK_TEK: u8 = 1;
const CIK_MIX: u8 = 2;

impl<'a, const S: usize> Cikis<'a, S> {
    #[target_feature(enable = "neon")]
    fn yeni<const BPC: u32>(
        dst: &'a mut [u8],
        off: [usize; 2],
        tmp: &'a mut [[i32; S]; 2],
        w0: i32,
        w1: i32,
    ) -> Self {
        Self {
            dst,
            off,
            tmp,
            w0,
            w1,
            ust: vdupq_n_u16(((1u32 << BPC) - 1) as u16),
        }
    }

    /// Satır `r`'nin `i .. i + 8` pikselleri.
    #[target_feature(enable = "neon")]
    #[inline]
    fn px8<const BPC: u32>(&self, r: usize, i: usize) -> uint16x8_t {
        load_px8_u16::<BPC>(self.dst, self.off[r] + i * bpp_of(BPC))
    }

    /// Satır `r`'nin `i`. pikseli.
    #[target_feature(enable = "neon")]
    #[inline]
    fn px1<const BPC: u32>(&self, r: usize, i: usize) -> i32 {
        px::<BPC>(self.dst, self.off[r] + i * bpp_of(BPC))
    }

    /// Satır `r`, `i .. i + 8` için `t`; `s` = `px8(r, i)`.
    #[target_feature(enable = "neon")]
    #[inline]
    fn yaz8<const BPC: u32, const M: u8>(
        &mut self,
        r: usize,
        i: usize,
        t: (int32x4_t, int32x4_t),
        s: uint16x8_t,
    ) {
        let k = r * S + i;
        if M == CIK_TMP {
            store_i32x4(chunk_mut::<i32, 4>(self.tmp.as_flattened_mut(), k), t.0);
            store_i32x4(chunk_mut::<i32, 4>(self.tmp.as_flattened_mut(), k + 4), t.1);
            return;
        }
        let (v0, v1) = if M == CIK_TEK {
            (vmulq_n_s32(t.0, self.w0), vmulq_n_s32(t.1, self.w0))
        } else {
            let l = |o: usize| load_i32x4(chunk::<i32, 4>(self.tmp.as_flattened(), o));
            (
                vmlaq_n_s32(vmulq_n_s32(l(k), self.w0), t.0, self.w1),
                vmlaq_n_s32(vmulq_n_s32(l(k + 4), self.w0), t.1, self.w1),
            )
        };
        let o = self.off[r] + i * bpp_of(BPC);
        store_px8_u16::<BPC>(self.dst, o, karistir8(s, v0, v1, self.ust));
    }

    /// Satır `r`, `i` için `t` (`coef` öncesi); `s` = `px1(r, i)`.
    #[target_feature(enable = "neon")]
    #[inline]
    fn yaz1<const BPC: u32, const M: u8>(&mut self, r: usize, i: usize, t: i32, s: i32) {
        let k = r * S + i;
        let t = coef::<BPC>(t);
        if M == CIK_TMP {
            self.tmp.as_flattened_mut()[k] = t;
            return;
        }
        let v = if M == CIK_TEK {
            self.w0 * t
        } else {
            self.w0 * self.tmp.as_flattened()[k] + self.w1 * t
        };
        let o = self.off[r] + i * bpp_of(BPC);
        put::<BPC>(self.dst, o, iclip_pixel::<BPC>(s + ((v + (1 << 10)) >> 11)));
    }
}

/// mix 3×3 `finish`, 2 satır / çağrı (dav1d `sgr_finish_filter1_2rows`): satır 0 `A/B`
/// satırları `ap[0..3]`, satır 1 `ap[1..4]`; ortadaki iki satırın yüklemeleri paylaşılır.
/// B tarafı u16 (`≤ 8192`, [`finish_filter_row1_neon`]). `h <= 1` ise yalnız satır 0.
#[target_feature(enable = "neon")]
fn finish_filter3_2satir_neon<const BPC: u32, const M: u8, const S: usize>(
    cik_: &mut Cikis<'_, S>,
    ab: &Rows<4, S>,
    ap: [usize; 4],
    w: usize,
    h: usize,
) {
    let b = [&ab.s[ap[0]], &ab.s[ap[1]], &ab.s[ap[2]], &ab.s[ap[3]]];
    let a = [&ab.sq[ap[0]], &ab.sq[ap[1]], &ab.sq[ap[2]], &ab.sq[ap[3]]];
    let r256 = vdupq_n_s32(1 << 8);
    let iki = h > 1;
    let mut i = 0usize;
    while i + 8 <= w {
        let j = i + 1;
        let u = |k: usize, o: usize| load_u16x8(chunk::<u16, 8>(b[k], o));
        let ub = [0, 1, 2, 3].map(|k| (u(k, j - 1), u(k, j), u(k, j + 1)));
        // Satır `t` (üst `t`, orta `t + 1`, alt `t + 2`): `4·çapraz + 3·köşe`.
        let bsum = |t: usize| {
            let (u0, m, d) = (ub[t], ub[t + 1], ub[t + 2]);
            let cap = vaddq_u16(vaddq_u16(m.0, m.1), vaddq_u16(m.2, vaddq_u16(u0.1, d.1)));
            let kose = vaddq_u16(vaddq_u16(u0.0, u0.2), vaddq_u16(d.0, d.2));
            vaddq_u16(vshlq_n_u16::<2>(cap), vmulq_n_u16(kose, 3))
        };
        let s0 = cik_.px8::<BPC>(0, i);
        let b0 = bsum(0);
        let (s1, b1) = if iki {
            (cik_.px8::<BPC>(1, i), bsum(1))
        } else {
            (s0, b0)
        };
        let mut t0 = [vdupq_n_s32(0); 2];
        let mut t1 = [vdupq_n_s32(0); 2];
        for half in 0..2 {
            let k = i + half * 4;
            let j = k + 1;
            let l = |r: usize, o: usize| load_i32x4(chunk::<i32, 4>(a[r], o));
            let ua = [0, 1, 2, 3].map(|r| (l(r, j - 1), l(r, j), l(r, j + 1)));
            let asum = |t: usize| {
                let (u0, m, d) = (ua[t], ua[t + 1], ua[t + 2]);
                let cap = vaddq_s32(vaddq_s32(m.0, m.1), vaddq_s32(m.2, vaddq_s32(u0.1, d.1)));
                let kose = vaddq_s32(vaddq_s32(u0.0, u0.2), vaddq_s32(d.0, d.2));
                vaddq_s32(vmulq_n_s32(cap, 4), vmulq_n_s32(kose, 3))
            };
            let cik = |bs: uint16x8_t, sv: uint16x8_t, asm: int32x4_t| {
                let carp = if half == 0 {
                    vmull_u16(vget_low_u16(bs), vget_low_u16(sv))
                } else {
                    vmull_high_u16(bs, sv)
                };
                vshrq_n_s32::<9>(vaddq_s32(vsubq_s32(asm, vreinterpretq_s32_u32(carp)), r256))
            };
            t0[half] = cik(b0, s0, asum(0));
            if iki {
                t1[half] = cik(b1, s1, asum(1));
            }
        }
        cik_.yaz8::<BPC, M>(0, i, (t0[0], t0[1]), s0);
        if iki {
            cik_.yaz8::<BPC, M>(1, i, (t1[0], t1[1]), s1);
        }
        i += 8;
    }
    let g = |r: &[u16; S], k: usize| i32::from(r[k]);
    while i < w {
        let j = i + 1;
        for t in 0..if iki { 2 } else { 1 } {
            let (b0, b1, b2) = (b[t], b[t + 1], b[t + 2]);
            let (a0, a1, a2) = (a[t], a[t + 1], a[t + 2]);
            let x = (g(b1, j) + g(b1, j - 1) + g(b1, j + 1) + g(b0, j) + g(b2, j)) * 4
                + (g(b0, j - 1) + g(b2, j - 1) + g(b0, j + 1) + g(b2, j + 1)) * 3;
            let y = (a1[j] + a1[j - 1] + a1[j + 1] + a0[j] + a2[j]) * 4
                + (a0[j - 1] + a2[j - 1] + a0[j + 1] + a2[j + 1]) * 3;
            let sv = cik_.px1::<BPC>(t, i);
            cik_.yaz1::<BPC, M>(t, i, (y - x * sv + (1 << 8)) >> 9, sv);
        }
        i += 1;
    }
}

#[target_feature(enable = "neon")]
fn finish_filter2_neon<const BPC: u32, const M: u8, const S: usize>(
    cik_: &mut Cikis<'_, S>,
    ab: &Rows<2, S>,
    ap: [usize; 2],
    w: usize,
    h: usize,
) {
    let (b0, b1) = (&ab.s[ap[0]], &ab.s[ap[1]]);
    let (a0, a1) = (&ab.sq[ap[0]], &ab.sq[ap[1]]);
    let r256 = vdupq_n_s32(1 << 8);
    let r128 = vdupq_n_s32(1 << 7);
    let u = |r: &[u16; S], o: usize| load_u16x8(chunk::<u16, 8>(r, o));

    let mut i = 0usize;
    while i + 8 <= w {
        let s8 = cik_.px8::<BPC>(0, i);
        let j = i + 1;
        let mut t = [vdupq_n_s32(0); 2];
        // B tarafı u16: `6·(2·256) + 5·(4·256) = 8192`.
        let b_mid = vaddq_u16(u(b0, j), u(b1, j));
        let b_side = vaddq_u16(
            vaddq_u16(u(b0, j - 1), u(b1, j - 1)),
            vaddq_u16(u(b0, j + 1), u(b1, j + 1)),
        );
        let a_sum = vaddq_u16(vmulq_n_u16(b_mid, 6), vmulq_n_u16(b_side, 5));
        for half in 0..2 {
            let k = i + half * 4;
            let j = k + 1;
            let a_mid = vaddq_s32(
                load_i32x4(chunk::<i32, 4>(a0, j)),
                load_i32x4(chunk::<i32, 4>(a1, j)),
            );
            let a_side = vaddq_s32(
                vaddq_s32(
                    load_i32x4(chunk::<i32, 4>(a0, j - 1)),
                    load_i32x4(chunk::<i32, 4>(a1, j - 1)),
                ),
                vaddq_s32(
                    load_i32x4(chunk::<i32, 4>(a0, j + 1)),
                    load_i32x4(chunk::<i32, 4>(a1, j + 1)),
                ),
            );
            let b_sum = vaddq_s32(vmulq_n_s32(a_mid, 6), vmulq_n_s32(a_side, 5));
            let carp = if half == 0 {
                vmull_u16(vget_low_u16(a_sum), vget_low_u16(s8))
            } else {
                vmull_high_u16(a_sum, s8)
            };
            let out0 = vshrq_n_s32::<9>(vaddq_s32(
                vsubq_s32(b_sum, vreinterpretq_s32_u32(carp)),
                r256,
            ));
            t[half] = out0;
        }
        cik_.yaz8::<BPC, M>(0, i, (t[0], t[1]), s8);
        i += 8;
    }
    let g = |r: &[u16; S], k: usize| i32::from(r[k]);
    while i < w {
        let j = i + 1;
        let a = (g(b0, j) + g(b1, j)) * 6
            + (g(b0, j - 1) + g(b1, j - 1) + g(b0, j + 1) + g(b1, j + 1)) * 5;
        let b = (a0[j] + a1[j]) * 6 + (a0[j - 1] + a1[j - 1] + a0[j + 1] + a1[j + 1]) * 5;
        let sv = cik_.px1::<BPC>(0, i);
        cik_.yaz1::<BPC, M>(0, i, (b - a * sv + (1 << 8)) >> 9, sv);
        i += 1;
    }

    if h <= 1 {
        return;
    }

    let mut i = 0usize;
    while i + 8 <= w {
        let s8 = cik_.px8::<BPC>(1, i);
        let j = i + 1;
        let mut t = [vdupq_n_s32(0); 2];
        // `6·256 + 5·(2·256) = 4096`.
        let a_sum = vaddq_u16(
            vmulq_n_u16(u(b1, j), 6),
            vmulq_n_u16(vaddq_u16(u(b1, j - 1), u(b1, j + 1)), 5),
        );
        for half in 0..2 {
            let k = i + half * 4;
            let j = k + 1;
            let b_sum = vaddq_s32(
                vmulq_n_s32(load_i32x4(chunk::<i32, 4>(a1, j)), 6),
                vmulq_n_s32(
                    vaddq_s32(
                        load_i32x4(chunk::<i32, 4>(a1, j - 1)),
                        load_i32x4(chunk::<i32, 4>(a1, j + 1)),
                    ),
                    5,
                ),
            );
            let carp = if half == 0 {
                vmull_u16(vget_low_u16(a_sum), vget_low_u16(s8))
            } else {
                vmull_high_u16(a_sum, s8)
            };
            let out1 = vshrq_n_s32::<8>(vaddq_s32(
                vsubq_s32(b_sum, vreinterpretq_s32_u32(carp)),
                r128,
            ));
            t[half] = out1;
        }
        cik_.yaz8::<BPC, M>(1, i, (t[0], t[1]), s8);
        i += 8;
    }
    while i < w {
        let j = i + 1;
        let a = g(b1, j) * 6 + (g(b1, j - 1) + g(b1, j + 1)) * 5;
        let b = a1[j] * 6 + (a1[j - 1] + a1[j + 1]) * 5;
        let sv = cik_.px1::<BPC>(1, i);
        cik_.yaz1::<BPC, M>(1, i, (b - a * sv + (1 << 7)) >> 8, sv);
        i += 1;
    }
}

/// SGR karışımı (8 piksel): `iclip_pixel(d + ((v + 2^10) >> 11))`, `v = (v0, v1)` (dav1d
/// `rshrn #11` + `usqadd` + `umin`). Sınır: `|t| <= 2^16` (12 bpc en kötü: `|b - a·src| <=
/// 2^25`, `>> 9`), `|w0| + |w1| <= 96 + 256` → `|v| < 2^25`, `|(v + 2^10) >> 11| < 2^14`:
/// `rshrn` i16'ya kayıpsız. `usqadd` alt sınırı 0'da doyurur (`d + c < 2^16`), `umin` üstü.
#[target_feature(enable = "neon")]
#[inline]
fn karistir8(d: uint16x8_t, v0: int32x4_t, v1: int32x4_t, ust: uint16x8_t) -> uint16x8_t {
    let c = vrshrn_high_n_s32::<11>(vrshrn_n_s32::<11>(v0), v1);
    vminq_u16(vsqaddq_u16(d, c), ust)
}

#[target_feature(enable = "neon")]
fn weighted_row1_neon<const BPC: u32>(dst: &mut [u8], off: usize, t1: &[i32], w: usize, w1: i32) {
    let bpp = bpp_of(BPC);
    let ust = vdupq_n_u16(((1u32 << BPC) - 1) as u16);
    let mut i = 0usize;
    while i + 8 <= w {
        let d = load_px8_u16::<BPC>(dst, off + i * bpp);
        let v0 = vmulq_n_s32(load_i32x4(chunk::<i32, 4>(t1, i)), w1);
        let v1 = vmulq_n_s32(load_i32x4(chunk::<i32, 4>(t1, i + 4)), w1);
        store_px8_u16::<BPC>(dst, off + i * bpp, karistir8(d, v0, v1, ust));
        i += 8;
    }
    while i < w {
        let v = w1 * t1[i];
        let o = off + i * bpp;
        let d = px::<BPC>(dst, o);
        put::<BPC>(dst, o, iclip_pixel::<BPC>(d + ((v + (1 << 10)) >> 11)));
        i += 1;
    }
}

#[inline(always)]
fn dst_src<'a>(dst: &'a [u8], c: &Ctx<'_>, r: usize) -> Src<'a> {
    Src {
        buf: dst,
        base: r * c.stride,
    }
}

#[target_feature(enable = "neon")]
fn finish1_neon<const BPC: u32, const S: usize>(
    dst: &mut [u8],
    c: &Ctx<'_>,
    dst_row: &mut usize,
    ab: &Rows<4, S>,
    ap: &mut [usize; 4],
    tmp: &mut [[i32; S]; 2],
    w1: i32,
) {
    finish_filter_row1_neon::<BPC, 4, S>(
        tmp.as_flattened_mut(),
        dst_src(dst, c, *dst_row),
        ab,
        [ap[0], ap[1], ap[2]],
        c.w,
    );
    weighted_row1_neon::<BPC>(dst, *dst_row * c.stride, tmp.as_flattened(), c.w, w1);
    *dst_row += 1;
    ap.rotate_left(1);
}

/// 3×3 iki satır: `ap[0..3]` ve `ap[1..4]` ([`finish_filter3_2satir_neon`]), ağırlık, `ap` 2 döner.
#[target_feature(enable = "neon")]
fn finish1_2satir_neon<const BPC: u32, const S: usize>(
    dst: &mut [u8],
    c: &Ctx<'_>,
    dst_row: &mut usize,
    ab: &Rows<4, S>,
    ap: &mut [usize; 4],
    tmp: &mut [[i32; S]; 2],
    w1: i32,
) {
    let r = *dst_row;
    let mut k = Cikis::yeni::<BPC>(dst, [r * c.stride, (r + 1) * c.stride], tmp, w1, 0);
    finish_filter3_2satir_neon::<BPC, CIK_TEK, S>(&mut k, ab, *ap, c.w, 2);
    *dst_row += 2;
    ap.rotate_left(2);
}

#[target_feature(enable = "neon")]
fn finish2_neon<const BPC: u32, const S: usize>(
    dst: &mut [u8],
    c: &Ctx<'_>,
    dst_row: &mut usize,
    ab: &Rows<2, S>,
    ap: &mut [usize; 2],
    tmp: &mut [[i32; S]; 2],
    h: usize,
    w0: i32,
) {
    let r = *dst_row;
    let r1 = if h > 1 { r + 1 } else { r };
    let mut k = Cikis::yeni::<BPC>(dst, [r * c.stride, r1 * c.stride], tmp, w0, 0);
    finish_filter2_neon::<BPC, CIK_TEK, S>(&mut k, ab, *ap, c.w, h);
    *dst_row += if h > 1 { 2 } else { 1 };
    ap.rotate_left(1);
}

#[target_feature(enable = "neon")]
fn finish_mix_neon<const BPC: u32, const S: usize>(
    dst: &mut [u8],
    c: &Ctx<'_>,
    dst_row: &mut usize,
    ab5: &Rows<2, S>,
    ap5: &mut [usize; 2],
    ab3: &Rows<4, S>,
    ap3: &mut [usize; 4],
    tmp5: &mut [[i32; S]; 2],
    h: usize,
    w0: i32,
    w1: i32,
) {
    let r = *dst_row;
    let r1 = if h > 1 { r + 1 } else { r };
    let mut k = Cikis::yeni::<BPC>(dst, [r * c.stride, r1 * c.stride], tmp5, w0, w1);
    finish_filter2_neon::<BPC, CIK_TMP, S>(&mut k, ab5, *ap5, c.w, h);
    finish_filter3_2satir_neon::<BPC, CIK_MIX, S>(&mut k, ab3, *ap3, c.w, h);
    *dst_row += h;
    ap5.rotate_left(1);
    ap3.rotate_left(1);
}

#[target_feature(enable = "neon")]
fn sgr_3x3_impl<const BPC: u32, const S: usize>(
    dst: &mut [u8],
    c: &Ctx<'_>,
    h: usize,
    s1: u32,
    w1: i32,
) {
    enum Kuyruk {
        Bitti,
        Vert2,
        Vert1,
    }
    let w = c.w;
    let mut sums = Toplam::<3, S>::new();
    let mut ab = Rows::<4, S>::new();
    let mut sp: [usize; 3];
    let mut ap = [0usize, 1, 2, 3];
    let mut tmp = [[0i32; S]; 2];
    let mut h = h;
    let mut sr = 0usize;
    let mut dr = 0usize;

    let kuyruk = 'akis: {
        if c.edges.contains(LrEdgeFlags::HAVE_TOP) {
            sp = [0, 1, 2];
            {
                let (l, s) = c.row::<BPC>(dst, RowRef::Lpf(0));
                box3_row_h_neon::<BPC, S>(&mut sums.sq[0], &mut sums.s[0], l, s, w, c.edges);
                let (l, s) = c.row::<BPC>(dst, RowRef::Lpf(1));
                box3_row_h_neon::<BPC, S>(&mut sums.sq[1], &mut sums.s[1], l, s, w, c.edges);
                let (l, s) = c.row::<BPC>(dst, RowRef::Main(sr));
                box3_row_h_neon::<BPC, S>(
                    &mut sums.sq[sp[2]],
                    &mut sums.s[sp[2]],
                    l,
                    s,
                    w,
                    c.edges,
                );
            }
            box3_vert_neon::<BPC, 4, S>(&sums, &mut sp, &mut ab, ap[2], w, s1);
            sr += 1;
            ap.rotate_left(1);
            h -= 1;
            if h == 0 {
                break 'akis Kuyruk::Vert1;
            }
            {
                let (l, s) = c.row::<BPC>(dst, RowRef::Main(sr));
                box3_row_h_neon::<BPC, S>(
                    &mut sums.sq[sp[2]],
                    &mut sums.s[sp[2]],
                    l,
                    s,
                    w,
                    c.edges,
                );
            }
            box3_vert_neon::<BPC, 4, S>(&sums, &mut sp, &mut ab, ap[2], w, s1);
            sr += 1;
            ap.rotate_left(1);
            h -= 1;
            if h == 0 {
                break 'akis Kuyruk::Vert2;
            }
        } else {
            sp = [0, 0, 0];
            {
                let (l, s) = c.row::<BPC>(dst, RowRef::Main(sr));
                box3_row_h_neon::<BPC, S>(&mut sums.sq[0], &mut sums.s[0], l, s, w, c.edges);
            }
            sr += 1;
            box3_vert_neon::<BPC, 4, S>(&sums, &mut sp, &mut ab, ap[2], w, s1);
            ap.rotate_left(1);
            h -= 1;
            if h == 0 {
                break 'akis Kuyruk::Vert1;
            }
            sp[2] = 1;
            {
                let (l, s) = c.row::<BPC>(dst, RowRef::Main(sr));
                box3_row_h_neon::<BPC, S>(
                    &mut sums.sq[sp[2]],
                    &mut sums.s[sp[2]],
                    l,
                    s,
                    w,
                    c.edges,
                );
            }
            box3_vert_neon::<BPC, 4, S>(&sums, &mut sp, &mut ab, ap[2], w, s1);
            sr += 1;
            ap.rotate_left(1);
            h -= 1;
            if h == 0 {
                break 'akis Kuyruk::Vert2;
            }
            sp[2] = 2;
        }

        // İki satır / tur: iki satırın kutu toplamı (`A/B` → `ap[2]`, `ap[3]`), sonra tek
        // `finish` ([`finish_filter3_2satir_neon`]). Tek satır kalırsa satır satır.
        while h >= 2 {
            for k in 2..4 {
                let (l, s) = c.row::<BPC>(dst, RowRef::Main(sr));
                box3_row_h_neon::<BPC, S>(
                    &mut sums.sq[sp[2]],
                    &mut sums.s[sp[2]],
                    l,
                    s,
                    w,
                    c.edges,
                );
                box3_vert_neon::<BPC, 4, S>(&sums, &mut sp, &mut ab, ap[k], w, s1);
                sr += 1;
            }
            finish1_2satir_neon::<BPC, S>(dst, c, &mut dr, &ab, &mut ap, &mut tmp, w1);
            h -= 2;
        }
        if h == 1 {
            {
                let (l, s) = c.row::<BPC>(dst, RowRef::Main(sr));
                box3_row_h_neon::<BPC, S>(
                    &mut sums.sq[sp[2]],
                    &mut sums.s[sp[2]],
                    l,
                    s,
                    w,
                    c.edges,
                );
            }
            box3_vert_neon::<BPC, 4, S>(&sums, &mut sp, &mut ab, ap[2], w, s1);
            finish1_neon::<BPC, S>(dst, c, &mut dr, &ab, &mut ap, &mut tmp, w1);
        }

        if !c.edges.contains(LrEdgeFlags::HAVE_BOTTOM) {
            break 'akis Kuyruk::Vert2;
        }
        for (k, r) in [(2, 6), (3, 7)] {
            let (l, s) = c.row::<BPC>(dst, RowRef::Lpf(r));
            box3_row_h_neon::<BPC, S>(&mut sums.sq[sp[2]], &mut sums.s[sp[2]], l, s, w, c.edges);
            box3_vert_neon::<BPC, 4, S>(&sums, &mut sp, &mut ab, ap[k], w, s1);
        }
        finish1_2satir_neon::<BPC, S>(dst, c, &mut dr, &ab, &mut ap, &mut tmp, w1);
        Kuyruk::Bitti
    };

    match kuyruk {
        Kuyruk::Bitti => return,
        Kuyruk::Vert2 => {
            sp[2] = sp[1];
            box3_vert_neon::<BPC, 4, S>(&sums, &mut sp, &mut ab, ap[2], w, s1);
            finish1_neon::<BPC, S>(dst, c, &mut dr, &ab, &mut ap, &mut tmp, w1);
        }
        Kuyruk::Vert1 => {
            sp[2] = sp[1];
            box3_vert_neon::<BPC, 4, S>(&sums, &mut sp, &mut ab, ap[2], w, s1);
            ap.rotate_left(1);
        }
    }
    sp[2] = sp[1];
    box3_vert_neon::<BPC, 4, S>(&sums, &mut sp, &mut ab, ap[2], w, s1);
    finish1_neon::<BPC, S>(dst, c, &mut dr, &ab, &mut ap, &mut tmp, w1);
}

#[target_feature(enable = "neon")]
fn sgr_5x5_impl<const BPC: u32, const S: usize>(
    dst: &mut [u8],
    c: &Ctx<'_>,
    h: usize,
    s0: u32,
    w0: i32,
) {
    enum Kuyruk {
        Output2,
        Vert2,
        Odd,
        Vert1,
    }
    let w = c.w;
    let mut sums = Toplam::<5, S>::new();
    let mut ab = Rows::<2, S>::new();
    let mut sp: [usize; 5];
    let mut ap = [0usize, 1];
    let mut tmp = [[0i32; S]; 2];
    let mut h = h;
    let mut sr = 0usize;
    let mut dr = 0usize;

    let kuyruk = 'akis: {
        if c.edges.contains(LrEdgeFlags::HAVE_TOP) {
            sp = [0, 0, 1, 2, 3];
            {
                let (l, s) = c.row::<BPC>(dst, RowRef::Lpf(0));
                box5_row_h_neon::<BPC, S>(&mut sums.sq[0], &mut sums.s[0], l, s, w, c.edges);
                let (l, s) = c.row::<BPC>(dst, RowRef::Lpf(1));
                box5_row_h_neon::<BPC, S>(&mut sums.sq[1], &mut sums.s[1], l, s, w, c.edges);
                let (l, s) = c.row::<BPC>(dst, RowRef::Main(sr));
                box5_row_h_neon::<BPC, S>(&mut sums.sq[2], &mut sums.s[2], l, s, w, c.edges);
            }
            sr += 1;
            h -= 1;
            if h == 0 {
                break 'akis Kuyruk::Vert1;
            }
            {
                let (l, s) = c.row::<BPC>(dst, RowRef::Main(sr));
                box5_row_h_neon::<BPC, S>(&mut sums.sq[3], &mut sums.s[3], l, s, w, c.edges);
            }
            sr += 1;
            box5_vert_neon::<BPC, S>(&sums, &mut sp, &mut ab, ap[1], w, s0);
            ap.rotate_left(1);
            h -= 1;
            if h == 0 {
                break 'akis Kuyruk::Vert2;
            }
            sp[3] = 4;
        } else {
            sp = [0; 5];
            {
                let (l, s) = c.row::<BPC>(dst, RowRef::Main(sr));
                box5_row_h_neon::<BPC, S>(&mut sums.sq[0], &mut sums.s[0], l, s, w, c.edges);
            }
            sr += 1;
            h -= 1;
            if h == 0 {
                break 'akis Kuyruk::Vert1;
            }
            sp[4] = 1;
            {
                let (l, s) = c.row::<BPC>(dst, RowRef::Main(sr));
                box5_row_h_neon::<BPC, S>(&mut sums.sq[1], &mut sums.s[1], l, s, w, c.edges);
            }
            sr += 1;
            box5_vert_neon::<BPC, S>(&sums, &mut sp, &mut ab, ap[1], w, s0);
            ap.rotate_left(1);
            h -= 1;
            if h == 0 {
                break 'akis Kuyruk::Vert2;
            }
            sp[3] = 2;
            sp[4] = 3;
            {
                let (l, s) = c.row::<BPC>(dst, RowRef::Main(sr));
                box5_row_h_neon::<BPC, S>(&mut sums.sq[2], &mut sums.s[2], l, s, w, c.edges);
            }
            sr += 1;
            h -= 1;
            if h == 0 {
                break 'akis Kuyruk::Odd;
            }
            {
                let (l, s) = c.row::<BPC>(dst, RowRef::Main(sr));
                box5_row_h_neon::<BPC, S>(&mut sums.sq[3], &mut sums.s[3], l, s, w, c.edges);
            }
            sr += 1;
            box5_vert_neon::<BPC, S>(&sums, &mut sp, &mut ab, ap[1], w, s0);
            finish2_neon::<BPC, S>(dst, c, &mut dr, &ab, &mut ap, &mut tmp, 2, w0);
            h -= 1;
            if h == 0 {
                break 'akis Kuyruk::Vert2;
            }
            sp[3] = 4;
        }

        loop {
            {
                let (l, s) = c.row::<BPC>(dst, RowRef::Main(sr));
                box5_row_h_neon::<BPC, S>(
                    &mut sums.sq[sp[3]],
                    &mut sums.s[sp[3]],
                    l,
                    s,
                    w,
                    c.edges,
                );
            }
            sr += 1;
            h -= 1;
            if h == 0 {
                break 'akis Kuyruk::Odd;
            }
            {
                let (l, s) = c.row::<BPC>(dst, RowRef::Main(sr));
                box5_row_h_neon::<BPC, S>(
                    &mut sums.sq[sp[4]],
                    &mut sums.s[sp[4]],
                    l,
                    s,
                    w,
                    c.edges,
                );
            }
            sr += 1;
            box5_vert_neon::<BPC, S>(&sums, &mut sp, &mut ab, ap[1], w, s0);
            finish2_neon::<BPC, S>(dst, c, &mut dr, &ab, &mut ap, &mut tmp, 2, w0);
            h -= 1;
            if h == 0 {
                break;
            }
        }

        if !c.edges.contains(LrEdgeFlags::HAVE_BOTTOM) {
            break 'akis Kuyruk::Vert2;
        }
        {
            let (l, s) = c.row::<BPC>(dst, RowRef::Lpf(6));
            box5_row_h_neon::<BPC, S>(&mut sums.sq[sp[3]], &mut sums.s[sp[3]], l, s, w, c.edges);
            let (l, s) = c.row::<BPC>(dst, RowRef::Lpf(7));
            box5_row_h_neon::<BPC, S>(&mut sums.sq[sp[4]], &mut sums.s[sp[4]], l, s, w, c.edges);
        }
        Kuyruk::Output2
    };

    let output_1 = match kuyruk {
        Kuyruk::Output2 => false,
        Kuyruk::Vert2 => {
            sp[3] = sp[2];
            sp[4] = sp[2];
            false
        }
        Kuyruk::Odd => {
            sp[4] = sp[3];
            box5_vert_neon::<BPC, S>(&sums, &mut sp, &mut ab, ap[1], w, s0);
            finish2_neon::<BPC, S>(dst, c, &mut dr, &ab, &mut ap, &mut tmp, 2, w0);
            true
        }
        Kuyruk::Vert1 => {
            sp[4] = sp[3];
            box5_vert_neon::<BPC, S>(&sums, &mut sp, &mut ab, ap[1], w, s0);
            ap.rotate_left(1);
            true
        }
    };
    if output_1 {
        sp[3] = sp[2];
        sp[4] = sp[2];
        box5_vert_neon::<BPC, S>(&sums, &mut sp, &mut ab, ap[1], w, s0);
        finish2_neon::<BPC, S>(dst, c, &mut dr, &ab, &mut ap, &mut tmp, 1, w0);
    } else {
        box5_vert_neon::<BPC, S>(&sums, &mut sp, &mut ab, ap[1], w, s0);
        finish2_neon::<BPC, S>(dst, c, &mut dr, &ab, &mut ap, &mut tmp, 2, w0);
    }
}

#[target_feature(enable = "neon")]
fn sgr_mix_impl<const BPC: u32, const S: usize>(
    dst: &mut [u8],
    c: &Ctx<'_>,
    h: usize,
    s0: u32,
    s1: u32,
    w0: i32,
    w1: i32,
) {
    enum Kuyruk {
        Output2,
        Vert2,
        Odd,
        Vert1,
    }
    let w = c.w;
    let mut sums5 = Toplam::<5, S>::new();
    let mut sums3 = Toplam::<3, S>::new();
    let mut ab5 = Rows::<2, S>::new();
    let mut ab3 = Rows::<4, S>::new();
    let mut sp5: [usize; 5];
    let mut sp3: [usize; 3];
    let mut ap5 = [0usize, 1];
    let mut ap3 = [0usize, 1, 2, 3];
    let mut tmp5 = [[0i32; S]; 2];
    let mut h = h;
    let mut sr = 0usize;
    let mut dr = 0usize;

    let kuyruk = 'akis: {
        if c.edges.contains(LrEdgeFlags::HAVE_TOP) {
            sp5 = [0, 0, 1, 2, 3];
            sp3 = [0, 1, 2];
            {
                let (l, s) = c.row::<BPC>(dst, RowRef::Lpf(0));
                box35_row_h_neon::<BPC, S>(
                    (&mut sums3.sq[0], &mut sums3.s[0]),
                    (&mut sums5.sq[0], &mut sums5.s[0]),
                    l,
                    s,
                    w,
                    c.edges,
                );
                let (l, s) = c.row::<BPC>(dst, RowRef::Lpf(1));
                box35_row_h_neon::<BPC, S>(
                    (&mut sums3.sq[1], &mut sums3.s[1]),
                    (&mut sums5.sq[1], &mut sums5.s[1]),
                    l,
                    s,
                    w,
                    c.edges,
                );
                let (l, s) = c.row::<BPC>(dst, RowRef::Main(sr));
                box35_row_h_neon::<BPC, S>(
                    (&mut sums3.sq[2], &mut sums3.s[2]),
                    (&mut sums5.sq[2], &mut sums5.s[2]),
                    l,
                    s,
                    w,
                    c.edges,
                );
            }
            sr += 1;
            box3_vert_neon::<BPC, 4, S>(&sums3, &mut sp3, &mut ab3, ap3[3], w, s1);
            ap3.rotate_left(1);
            h -= 1;
            if h == 0 {
                break 'akis Kuyruk::Vert1;
            }
            {
                let (l, s) = c.row::<BPC>(dst, RowRef::Main(sr));
                box35_row_h_neon::<BPC, S>(
                    (&mut sums3.sq[sp3[2]], &mut sums3.s[sp3[2]]),
                    (&mut sums5.sq[3], &mut sums5.s[3]),
                    l,
                    s,
                    w,
                    c.edges,
                );
            }
            sr += 1;
            box5_vert_neon::<BPC, S>(&sums5, &mut sp5, &mut ab5, ap5[1], w, s0);
            ap5.rotate_left(1);
            box3_vert_neon::<BPC, 4, S>(&sums3, &mut sp3, &mut ab3, ap3[3], w, s1);
            ap3.rotate_left(1);
            h -= 1;
            if h == 0 {
                break 'akis Kuyruk::Vert2;
            }
            sp5[3] = 4;
        } else {
            sp5 = [0; 5];
            sp3 = [0; 3];
            {
                let (l, s) = c.row::<BPC>(dst, RowRef::Main(sr));
                box35_row_h_neon::<BPC, S>(
                    (&mut sums3.sq[0], &mut sums3.s[0]),
                    (&mut sums5.sq[0], &mut sums5.s[0]),
                    l,
                    s,
                    w,
                    c.edges,
                );
            }
            sr += 1;
            box3_vert_neon::<BPC, 4, S>(&sums3, &mut sp3, &mut ab3, ap3[3], w, s1);
            ap3.rotate_left(1);
            h -= 1;
            if h == 0 {
                break 'akis Kuyruk::Vert1;
            }
            sp5[4] = 1;
            sp3[2] = 1;
            {
                let (l, s) = c.row::<BPC>(dst, RowRef::Main(sr));
                box35_row_h_neon::<BPC, S>(
                    (&mut sums3.sq[1], &mut sums3.s[1]),
                    (&mut sums5.sq[1], &mut sums5.s[1]),
                    l,
                    s,
                    w,
                    c.edges,
                );
            }
            sr += 1;
            box5_vert_neon::<BPC, S>(&sums5, &mut sp5, &mut ab5, ap5[1], w, s0);
            ap5.rotate_left(1);
            box3_vert_neon::<BPC, 4, S>(&sums3, &mut sp3, &mut ab3, ap3[3], w, s1);
            ap3.rotate_left(1);
            h -= 1;
            if h == 0 {
                break 'akis Kuyruk::Vert2;
            }
            sp5[3] = 2;
            sp5[4] = 3;
            sp3[2] = 2;
            {
                let (l, s) = c.row::<BPC>(dst, RowRef::Main(sr));
                box35_row_h_neon::<BPC, S>(
                    (&mut sums3.sq[2], &mut sums3.s[2]),
                    (&mut sums5.sq[2], &mut sums5.s[2]),
                    l,
                    s,
                    w,
                    c.edges,
                );
            }
            sr += 1;
            box3_vert_neon::<BPC, 4, S>(&sums3, &mut sp3, &mut ab3, ap3[3], w, s1);
            ap3.rotate_left(1);
            h -= 1;
            if h == 0 {
                break 'akis Kuyruk::Odd;
            }
            {
                let (l, s) = c.row::<BPC>(dst, RowRef::Main(sr));
                box35_row_h_neon::<BPC, S>(
                    (&mut sums3.sq[sp3[2]], &mut sums3.s[sp3[2]]),
                    (&mut sums5.sq[3], &mut sums5.s[3]),
                    l,
                    s,
                    w,
                    c.edges,
                );
            }
            sr += 1;
            box5_vert_neon::<BPC, S>(&sums5, &mut sp5, &mut ab5, ap5[1], w, s0);
            box3_vert_neon::<BPC, 4, S>(&sums3, &mut sp3, &mut ab3, ap3[3], w, s1);
            finish_mix_neon::<BPC, S>(
                dst, c, &mut dr, &ab5, &mut ap5, &ab3, &mut ap3, &mut tmp5, 2, w0, w1,
            );
            h -= 1;
            if h == 0 {
                break 'akis Kuyruk::Vert2;
            }
            sp5[3] = 4;
        }

        loop {
            {
                let (l, s) = c.row::<BPC>(dst, RowRef::Main(sr));
                box35_row_h_neon::<BPC, S>(
                    (&mut sums3.sq[sp3[2]], &mut sums3.s[sp3[2]]),
                    (&mut sums5.sq[sp5[3]], &mut sums5.s[sp5[3]]),
                    l,
                    s,
                    w,
                    c.edges,
                );
            }
            sr += 1;
            box3_vert_neon::<BPC, 4, S>(&sums3, &mut sp3, &mut ab3, ap3[3], w, s1);
            ap3.rotate_left(1);
            h -= 1;
            if h == 0 {
                break 'akis Kuyruk::Odd;
            }
            {
                let (l, s) = c.row::<BPC>(dst, RowRef::Main(sr));
                box35_row_h_neon::<BPC, S>(
                    (&mut sums3.sq[sp3[2]], &mut sums3.s[sp3[2]]),
                    (&mut sums5.sq[sp5[4]], &mut sums5.s[sp5[4]]),
                    l,
                    s,
                    w,
                    c.edges,
                );
            }
            sr += 1;
            box5_vert_neon::<BPC, S>(&sums5, &mut sp5, &mut ab5, ap5[1], w, s0);
            box3_vert_neon::<BPC, 4, S>(&sums3, &mut sp3, &mut ab3, ap3[3], w, s1);
            finish_mix_neon::<BPC, S>(
                dst, c, &mut dr, &ab5, &mut ap5, &ab3, &mut ap3, &mut tmp5, 2, w0, w1,
            );
            h -= 1;
            if h == 0 {
                break;
            }
        }

        if !c.edges.contains(LrEdgeFlags::HAVE_BOTTOM) {
            break 'akis Kuyruk::Vert2;
        }
        {
            let (l, s) = c.row::<BPC>(dst, RowRef::Lpf(6));
            box35_row_h_neon::<BPC, S>(
                (&mut sums3.sq[sp3[2]], &mut sums3.s[sp3[2]]),
                (&mut sums5.sq[sp5[3]], &mut sums5.s[sp5[3]]),
                l,
                s,
                w,
                c.edges,
            );
        }
        box3_vert_neon::<BPC, 4, S>(&sums3, &mut sp3, &mut ab3, ap3[3], w, s1);
        ap3.rotate_left(1);
        {
            let (l, s) = c.row::<BPC>(dst, RowRef::Lpf(7));
            box35_row_h_neon::<BPC, S>(
                (&mut sums3.sq[sp3[2]], &mut sums3.s[sp3[2]]),
                (&mut sums5.sq[sp5[4]], &mut sums5.s[sp5[4]]),
                l,
                s,
                w,
                c.edges,
            );
        }
        Kuyruk::Output2
    };

    let output_1 = match kuyruk {
        Kuyruk::Output2 => false,
        Kuyruk::Vert2 => {
            sp5[3] = sp5[2];
            sp5[4] = sp5[2];
            sp3[2] = sp3[1];
            box3_vert_neon::<BPC, 4, S>(&sums3, &mut sp3, &mut ab3, ap3[3], w, s1);
            ap3.rotate_left(1);
            sp3[2] = sp3[1];
            false
        }
        Kuyruk::Odd => {
            sp5[4] = sp5[3];
            sp3[2] = sp3[1];
            box5_vert_neon::<BPC, S>(&sums5, &mut sp5, &mut ab5, ap5[1], w, s0);
            box3_vert_neon::<BPC, 4, S>(&sums3, &mut sp3, &mut ab3, ap3[3], w, s1);
            finish_mix_neon::<BPC, S>(
                dst, c, &mut dr, &ab5, &mut ap5, &ab3, &mut ap3, &mut tmp5, 2, w0, w1,
            );
            true
        }
        Kuyruk::Vert1 => {
            sp5[4] = sp5[3];
            sp3[2] = sp3[1];
            box5_vert_neon::<BPC, S>(&sums5, &mut sp5, &mut ab5, ap5[1], w, s0);
            ap5.rotate_left(1);
            box3_vert_neon::<BPC, 4, S>(&sums3, &mut sp3, &mut ab3, ap3[3], w, s1);
            ap3.rotate_left(1);
            true
        }
    };
    if output_1 {
        sp5[3] = sp5[2];
        sp5[4] = sp5[2];
        sp3[2] = sp3[1];
        box5_vert_neon::<BPC, S>(&sums5, &mut sp5, &mut ab5, ap5[1], w, s0);
        box3_vert_neon::<BPC, 4, S>(&sums3, &mut sp3, &mut ab3, ap3[3], w, s1);
        ap3.rotate_left(1);
        finish_mix_neon::<BPC, S>(
            dst, c, &mut dr, &ab5, &mut ap5, &ab3, &mut ap3, &mut tmp5, 1, w0, w1,
        );
    } else {
        box5_vert_neon::<BPC, S>(&sums5, &mut sp5, &mut ab5, ap5[1], w, s0);
        box3_vert_neon::<BPC, 4, S>(&sums3, &mut sp3, &mut ab3, ap3[3], w, s1);
        finish_mix_neon::<BPC, S>(
            dst, c, &mut dr, &ab5, &mut ap5, &ab3, &mut ap3, &mut tmp5, 2, w0, w1,
        );
    }
}

#[target_feature(enable = "neon")]
pub(super) fn sgr_neon<const BPC: u32, const SGR_IDX: usize>(
    dst: &mut [u8],
    stride: usize,
    left: &[u8],
    lpf: &[u8],
    lpf_stride: usize,
    lpf_x: usize,
    w: usize,
    h: usize,
    params: &LrParams,
    edges: LrEdgeFlags,
) {
    let LrParams::Sgr { s0, s1, w0, w1 } = *params else {
        return;
    };
    let c = Ctx {
        left,
        lpf,
        stride,
        lpf_stride,
        lpf_x,
        w,
        edges,
    };
    // Ara tamponlar (`Toplam`, `Rows`, `tmp`) çağrı başına sıfırlanır; dar birimde (`w <= 64`)
    // satır boyu `64 + 16` olan kopya sıfırlamayı ~5 kat kısaltır (`w = 64`'te çağrı süresinin
    // ~%7-9'u). İçerik her iki kopyada aynı (`S` yalnız kapasite).
    if w <= KUCUK_W {
        sgr_sec::<BPC, SGR_IDX, { KUCUK_W + 16 }>(dst, &c, h, s0, s1, w0, w1);
    } else {
        sgr_sec::<BPC, SGR_IDX, BUF_STRIDE>(dst, &c, h, s0, s1, w0, w1);
    }
}

/// Dar SGR birimi sınırı (bkz. [`sgr_neon`]).
const KUCUK_W: usize = 64;

/// İki kapasite kopyası ayrı işlevde (`inline(never)`): ikisi de `sgr_neon`'a satır içi alınınca
/// geniş kopyanın `finish` / döngü kodu değişti (w256 8 bpc 3×3'te komut +%8,5, döngü +%2,6).
#[target_feature(enable = "neon")]
#[inline(never)]
fn sgr_sec<const BPC: u32, const SGR_IDX: usize, const S: usize>(
    dst: &mut [u8],
    c: &Ctx<'_>,
    h: usize,
    s0: u32,
    s1: u32,
    w0: i32,
    w1: i32,
) {
    match SGR_IDX {
        0 => sgr_5x5_impl::<BPC, S>(dst, c, h, s0, w0),
        1 => sgr_3x3_impl::<BPC, S>(dst, c, h, s1, w1),
        _ => sgr_mix_impl::<BPC, S>(dst, c, h, s0, s1, w0, w1),
    }
}

#[cfg(test)]
mod xbyx_testi {
    use super::{SGR_X_BY_X, XBYX_TBL};

    /// Sıkıştırılmış tablo 256 `z` değerinin hepsinde `SGR_X_BY_X` ile aynı (`tbl` dışı
    /// dizin 0: `RefLo` yalnız `z < 16`).
    #[test]
    fn xbyx_sikistirma_tam_tablo() {
        for z in 0..256usize {
            let h = z >> 3;
            let lo = if z < 16 { XBYX_TBL[64 + z] } else { 0 };
            let say = (XBYX_TBL[32 + h] << (z & 7)).count_ones() as u8;
            assert_eq!(lo + XBYX_TBL[h] + say, SGR_X_BY_X[z], "z = {z}");
        }
    }
}
