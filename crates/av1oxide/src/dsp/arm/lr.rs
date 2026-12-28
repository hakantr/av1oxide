//! `aarch64` NEON loop restoration (Wiener / SGRPROJ) çekirdekleri (`P54` / `F5d` — `F5-LR`).
//!
//! Referans: `dav1d` `src/arm/looprestoration.h` +
//! `src/arm/64/{looprestoration.S,looprestoration16.S,looprestoration_common.S,looprestoration_tmpl.S}`
//! (`99f3354`).
//! Kapsam (`15` yuva):
//! - `wiener[0..1]` (`7-tap` ve `5-tap`) @ `8 / 10 / 12` bpc (`6` yuva)
//! - `sgr[0..2]` (`5×5`, `3×3`, `mix`) @ `8 / 10 / 12` bpc (`9` yuva; 12 bpc SGR `dav1d` ARM64'te yok)

#![forbid(unsafe_code)]
#![allow(clippy::too_many_arguments, clippy::needless_range_loop)]

use core::arch::aarch64::{
    int16x8_t, int32x4_t, uint8x16_t, uint8x16x2_t, uint16x8_t, uint32x4_t, vaddl_high_u8,
    vaddl_high_u16, vaddl_u8, vaddl_u16, vaddq_s16, vaddq_s32, vaddq_u8, vaddq_u16, vaddw_high_u16,
    vaddw_u16, vand_u8, vandq_u8, vcnt_u8, vcntq_u8, vdup_n_u8, vdupq_laneq_u8, vdupq_laneq_u16,
    vdupq_n_s16, vdupq_n_s32, vdupq_n_u8, vdupq_n_u16, vdupq_n_u32, vdupq_n_u64, vextq_s16,
    vextq_u8, vextq_u16, vget_low_s16, vget_low_u8, vget_low_u16, vmaxq_s16, vminq_u8, vminq_u16,
    vmlal_high_laneq_s16, vmlal_high_n_s16, vmlal_high_u16, vmlal_laneq_s16, vmlal_n_s16,
    vmlal_u16, vmlaq_laneq_s16, vmlaq_n_s32, vmlaq_n_u16, vmlsl_high_u16, vmlsl_u16, vmovl_high_u8,
    vmovl_high_u16, vmovl_u8, vmovl_u16, vmovn_high_u16, vmovn_u16, vmull_high_laneq_s16,
    vmull_high_n_s16, vmull_high_u16, vmull_laneq_s16, vmull_n_s16, vmull_u16, vmulq_laneq_s16,
    vmulq_n_s32, vmulq_n_u32, vmulq_u32, vqaddq_s16, vqmovun_high_s16, vqmovun_s16,
    vqrdmulhq_n_s16, vqrdmulhq_n_s32, vqrshrun_high_n_s32, vqrshrun_n_s32, vqshrn_high_n_s32,
    vqshrn_n_s32, vqshrun_high_n_s32, vqshrun_n_s32, vqtbl1q_u8, vqtbl2_u8, vqtbl2q_u8, vqtbx1_u8,
    vqtbx1q_u8, vreinterpret_s8_u8, vreinterpretq_s8_u8, vreinterpretq_s16_s32,
    vreinterpretq_s16_u8, vreinterpretq_s16_u16, vreinterpretq_s32_u32, vreinterpretq_u8_u16,
    vreinterpretq_u8_u32, vreinterpretq_u16_s16, vreinterpretq_u16_u8, vreinterpretq_u16_u64,
    vreinterpretq_u32_s32, vrshrn_high_n_s32, vrshrn_high_n_u32, vrshrn_n_s32, vrshrn_n_u32,
    vrshrq_n_s32, vrshrq_n_u16, vshl_u8, vshlq_n_s16, vshlq_u8, vshr_n_u8, vshrq_n_s16, vshrq_n_u8,
    vsqaddq_u16, vsubq_s16, vuzp1q_s16, vzip1q_u8, vzip2q_u8,
};
use core::array::from_fn;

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

/// [`h_pencere_vek`]'in sol parçası (`x == 0`, `avail >= 16`).
#[target_feature(enable = "neon")]
#[inline]
fn pencere_sol<const BPC: u32, const R: usize>(
    left: Option<Src<'_>>,
    src: Src<'_>,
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
    let l =
        match left {
            Some(l) if have_left => vreinterpretq_u16_u64(vdupq_n_u64(u64::from_le_bytes(
                *chunk::<u8, 8>(l.buf, l.base),
            ))),
            _ => vdupq_laneq_u16::<0>(v0),
        };
    if R == 2 {
        (
            vreinterpretq_s16_u16(vextq_u16::<6>(l, v0)),
            vreinterpretq_s16_u16(vextq_u16::<6>(v0, v1)),
        )
    } else {
        (
            vreinterpretq_s16_u16(vextq_u16::<5>(l, v0)),
            vreinterpretq_s16_u16(vextq_u16::<5>(v0, v1)),
        )
    }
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
    if avail >= 16 {
        if x == 0 {
            return pencere_sol::<BPC, R>(left, src, edges);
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
        return wiener_h8_topla::<FIVE>(w3, b2, b1, b0, k);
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

/// [`wiener_h8`]'in 8 bpc toplamı, katlanmış girdilerden: `a = p3`, `b_k = p[k] + p[6 - k]`
/// (`FIVE`'ta `b0` okunmaz).
#[target_feature(enable = "neon")]
#[inline]
fn wiener_h8_topla<const FIVE: bool>(
    a: int16x8_t,
    b2: int16x8_t,
    b1: int16x8_t,
    b0: int16x8_t,
    k: &HKat,
) -> uint16x8_t {
    let f = k.f;
    let mut s = vmulq_laneq_s16::<3>(a, f);
    s = vmlaq_laneq_s16::<2>(s, b2, f);
    s = vmlaq_laneq_s16::<1>(s, b1, f);
    if !FIVE {
        s = vmlaq_laneq_s16::<0>(s, b0, f);
    }
    let t = vsubq_s16(vshlq_n_s16::<7>(a), k.k16);
    let r = vaddq_s16(vshrq_n_s16::<3>(vqaddq_s16(s, t)), k.e16);
    vreinterpretq_u16_s16(r)
}

/// 8 bpc iç bölge yatayı (16 çıkış, `x .. x + 16`): `s` = `p(x - 3 .. x + 19)`. Kaydırılmış
/// girdiler `ext` yerine kaynaktan doğrudan yüklenir (hizasız `ldr q`), katlama `uaddl` ile
/// genişletirken yapılır. Sonuç [`wiener_h8`] ile aynı.
#[target_feature(enable = "neon")]
#[inline]
fn wiener_h8_ic16<const FIVE: bool>(s: &[u8; 22], k: &HKat) -> (uint16x8_t, uint16x8_t) {
    let p = |i: usize| load_u8x16(chunk::<u8, 16>(s, i));
    let (p1, p2, p3, p4, p5) = (p(1), p(2), p(3), p(4), p(5));
    // 5 dokunuşta `p0` / `p6` yüklenmez.
    let (p0, p6) = if FIVE { (p1, p5) } else { (p(0), p(6)) };
    let alt = |a: uint8x16_t, b: uint8x16_t| {
        vreinterpretq_s16_u16(vaddl_u8(vget_low_u8(a), vget_low_u8(b)))
    };
    let ust = |a: uint8x16_t, b: uint8x16_t| vreinterpretq_s16_u16(vaddl_high_u8(a, b));
    let lo = wiener_h8_topla::<FIVE>(
        vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(p3))),
        alt(p2, p4),
        alt(p1, p5),
        if FIVE { alt(p1, p5) } else { alt(p0, p6) },
        k,
    );
    let hi = wiener_h8_topla::<FIVE>(
        vreinterpretq_s16_u16(vmovl_high_u8(p3)),
        ust(p2, p4),
        ust(p1, p5),
        if FIVE { ust(p1, p5) } else { ust(p0, p6) },
        k,
    );
    (lo, hi)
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
            // `parca!`'nın dikey yarısı: yatayı hazır 8 sütun; çıkışı saklamadan döndürür.
            macro_rules! dikey {
                ($x:expr, $hn:expr) => {{
                    let x = ($x).min(H - 22);
                    let hn = $hn;
                    let r = |k: usize| load_u16x8(chunk::<u16, 8>(hor, o[k] + x));
                    let v = wiener_v8::<BPC, FIVE>([r(0), r(1), r(2), r(3), r(4), r(5), hn], &vk);
                    store_u16x8(chunk_mut::<u16, 8>(hor, o[6] + x), hn);
                    v
                }};
            }
            // Pencere taşınır (dav1d `mov v2, v4` + tek yükleme): 10 / 12 bpc iç bölgesinde parça
            // başına yalnız `p(x+5 .. x+13)` yüklenir. Kenar pencereleri ([`h_pencere`]) iç
            // döngünün dışında: döngüde çağrı kalmaz, sabit vektörler yazmaçta tutulur. (Taşınan
            // pencereli 16 piksel / tur açılımı ölçüldü: yazmaç taşması arttı, 8 piksel / turdan
            // yavaş.)
            let (mut a, mut b) = h_pencere::<BPC>(left, src, 0, avail, edges);
            parca!(0, a, b);
            // 10 / 12 bpc iç parçaları `x = 8 + 8j`, `j < m`: iç pencere `x + 13 <= avail`.
            // `avail <= w + 3` olduğundan bu tam 8 çıkışı da (`x + 8 <= w - 2`) gerektirir. Giriş /
            // çıkış tam boyda dilimlenir; `chunks_exact` + `zip` tek sayaçlı döngü verir, sınır
            // denetimi kalmaz (dav1d iç döngüsünün eşi).
            // 8 bpc'de iç bölge 16'şar gider ve pencere taşınmaz ([`wiener_h8_ic16`]):
            // `x = 8 + 16j`, `x + 19 <= avail` (bu `x + 16 <= w`'yi de gerektirir). Artan sütunlar
            // alttaki `x < w` döngüsünde; örtüşen son vektör kullanılmaz (`o[6] = o[0]` iken
            // yeniden hesap halkanın yeni yazılan satırını okurdu).
            let m = if BPC != 8 && avail >= 21 {
                (avail - 21) / 8 + 1
            } else {
                0
            };
            let mut x = 8usize;
            if BPC == 8 && avail >= 27 {
                let m16 = (avail - 27) / 16 + 1;
                let s0 = src.base + 5;
                let d0 = out_off + 8;
                // Parça `j` sütun `5 + 16j`'den 22 bayt okur; son parça `16 * m16 + 11 <= avail`.
                let mut kalan = &src.buf[s0..s0 + m16 * 16 + 6];
                for dc in alt[d0..d0 + m16 * 16].as_chunks_mut::<16>().0 {
                    let Some(s) = kalan.first_chunk::<22>() else {
                        break;
                    };
                    kalan = &kalan[16..];
                    let (h0, h1) = wiener_h8_ic16::<FIVE>(s, &hk);
                    let v0 = dikey!(x, h0);
                    let v1 = dikey!(x + 8, h1);
                    store_u8x16(dc, vmovn_high_u16(vmovn_u16(v0), v1));
                    x += 16;
                }
            }
            if m > 0 {
                let g = 8 * bpp;
                let s0 = src.base + 13 * bpp;
                let d0 = out_off + 8 * bpp;
                let ic_src = &src.buf[s0..s0 + m * g];
                let ic_dst = &mut alt[d0..d0 + m * g];
                for (sc, dc) in ic_src.chunks_exact(g).zip(ic_dst.chunks_exact_mut(g)) {
                    a = b;
                    b = vreinterpretq_s16_u16(load_px8_u16::<BPC>(sc, 0));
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
// SGR (5×5, 3×3, mix — 8, 10 ve 12 bpc)
// ============================================================================

/// Kutu süzgecinin `A` (`sq`, 32 bit) / `B` (`s`, `x_by_x` değeri `≤ 256`, u16) satırları.
struct Rows<const N: usize, const S: usize> {
    sq: [[i32; S]; N],
    s: [[u16; S]; N],
}

impl<const N: usize, const S: usize> Rows<N, S> {
    const fn new() -> Self {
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
    const fn new() -> Self {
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
            let (s3, sq3, s5, sq5) = kutu_hesap::<R, UC, BES>(kaydir5($q0, $q1));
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
    let (q0, mut q1) = if avail >= 16 {
        let (q0, q1) = pencere_sol::<BPC, R>(left, src, edges);
        (vreinterpretq_u16_s16(q0), vreinterpretq_u16_s16(q1))
    } else {
        pen(0)
    };
    parca!(0, q0, q1);
    // İç parçalar `j = 8 + 8k`, `k < m`: pencere `p(j - R .. j - R + 16)` kaynak içinde (`j - R +
    // 16 <= avail`) ve `j < n`. Pencere taşınır (dav1d `mov v0, v1` + tek yükleme); giriş / çıkış
    // tam boyda dilimlenir, `chunks_exact` + `zip` tek sayaçlı döngü verir (sınır denetimi yok).
    // `HAVE_RIGHT`'te sağdaki parçalar da doğrudan okunur: `j < w + 2` çıkışları yalnız `avail` içindeki
    // pikselleri kullanır, fazladan okunanlar (dilim sınırı içinde) kullanılmayan sütunlara gider.
    let lim = if edges.contains(LrEdgeFlags::HAVE_RIGHT) {
        src.buf.len().saturating_sub(src.base) / bpp
    } else {
        avail
    };
    let m1 = if lim + R >= 24 {
        (lim + R - 24) / 8 + 1
    } else {
        0
    };
    let m = m1.min((n - 1) / 8);
    let mut j = 8usize;
    if m > 0 {
        let g = 8 * bpp;
        let mut parcalar = |sc: &[u8]| {
            if BPC == 8 {
                let q0 = q1;
                q1 = load_px8_u16::<BPC>(sc, 0);
                kaydir5(q0, q1)
            } else {
                from_fn(|k| load_px8_u16::<BPC>(sc, k * bpp))
            }
        };
        // 16 bpc'de beş parça kaynaktan doğrudan okunur (`ext` yok); 8 bpc'de genişletilmiş pencere
        // taşınır (parça başına tek yükleme).
        let (bas, boy) = if BPC == 8 { (16, g) } else { (8, 2 * g) };
        let s0 = src.base + (bas - R) * bpp;
        let ic = src.buf[s0..s0 + (m - 1) * g + boy].windows(boy).step_by(g);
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
                    let (s3, sq3, s5, sq5) = kutu_hesap::<R, UC, BES>(parcalar(sc));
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
                    let (s3, sq3, _, _) = kutu_hesap::<R, UC, BES>(parcalar(sc));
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
                    let (_, _, s5, sq5) = kutu_hesap::<R, UC, BES>(parcalar(sc));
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

/// Pencerenin (`q0, q1` = `p(j - R .. j - R + 16)`) beş kaydırılmış parçası `p(j - R + k ..)`.
#[target_feature(enable = "neon")]
#[inline]
fn kaydir5(q0: uint16x8_t, q1: uint16x8_t) -> [uint16x8_t; 5] {
    [
        q0,
        vextq_u16::<1>(q0, q1),
        vextq_u16::<2>(q0, q1),
        vextq_u16::<3>(q0, q1),
        vextq_u16::<4>(q0, q1),
    ]
}

/// Pencere parçalarından ([`kaydir5`]) 8 çıkışın 3×3 / 5×5 toplamları: `(s3, sq3, s5, sq5)`
/// (kullanılmayan kip sıfır).
#[target_feature(enable = "neon")]
#[inline]
fn kutu_hesap<const R: usize, const UC: bool, const BES: bool>(
    [q0, e1, e2, e3, e4]: [uint16x8_t; 5],
) -> (
    uint16x8_t,
    (uint32x4_t, uint32x4_t),
    uint16x8_t,
    (uint32x4_t, uint32x4_t),
) {
    // `e(k)` = `p(j - R + k ..)`; 3×3 merkez `j - 1` → `p(j - 2 .. j + 1)` = `e(R - 2 ..)`.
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

/// 16 bit kutu toplamının ölçekli hâli (`BPC - 8` bit yuvarlanarak küçültülür).
#[target_feature(enable = "neon")]
#[inline]
fn olcekli_b<const BPC: u32>(b: uint16x8_t) -> uint16x8_t {
    if BPC == 12 {
        vrshrq_n_u16::<4>(b)
    } else if BPC == 10 {
        vrshrq_n_u16::<2>(b)
    } else {
        b
    }
}

/// 8 sütunun `z`'si (dav1d `sgr_box{3,5}_vert` gövdesinin ilk yarısı), kırpılmamış i16: `a` (`q`) `2 ·
/// (BPC - 8)` bit yuvarlanarak küçültülür, `p = a·N - b²` (`bs`: ölçekli `b`), `z = (p·s + 2^19) >> 20 =
/// sqrdmulh(p, s << 11)`. `p` işaretlidir: eksi değer (10 / 12 bpc yuvarlaması) `z <= 0` verir, `sqxtun`
/// 0'a kırpar ([`xbyx8`], [`xbyx16`]). `|z| < 2^12` (`p·s < 2^32`): alt 16 bit kayıpsız.
#[target_feature(enable = "neon")]
#[inline]
fn calc_z<const BPC: u32, const N: u32>(
    q: (int32x4_t, int32x4_t),
    bs: uint16x8_t,
    s: u32,
) -> int16x8_t {
    let a = |v: int32x4_t| {
        vreinterpretq_u32_s32(if BPC == 12 {
            vrshrq_n_s32::<8>(v)
        } else if BPC == 10 {
            vrshrq_n_s32::<4>(v)
        } else {
            v
        })
    };
    let z = |p: uint32x4_t| {
        vreinterpretq_s16_s32(vqrdmulhq_n_s32(vreinterpretq_s32_u32(p), (s << 11) as i32))
    };
    let p0 = vmlsl_u16(vmulq_n_u32(a(q.0), N), vget_low_u16(bs), vget_low_u16(bs));
    let p1 = vmlsl_high_u16(vmulq_n_u32(a(q.1), N), bs, bs);
    vuzp1q_s16(z(p0), z(p1))
}

/// `x = x_by_x[min(z, 255)]` ([`XBYX_TBL`]: `tbl` + `ushl` + `cnt`; `z < 16` `tbx` ile), 8 sütun.
#[target_feature(enable = "neon")]
#[inline]
fn xbyx8(z: int16x8_t, tbl: &XTbl) -> uint16x8_t {
    let z = vqmovun_s16(z);
    let hi = vshr_n_u8::<3>(z);
    let taban = vqtbx1_u8(vqtbl2_u8(tbl.min, hi), tbl.alt, z);
    let kay = vreinterpret_s8_u8(vand_u8(z, vdup_n_u8(7)));
    vaddl_u8(taban, vcnt_u8(vshl_u8(vqtbl2_u8(tbl.fark, hi), kay)))
}

/// [`xbyx8`]'in 16 sütunluk biçimi (iki satırın `z`'si tek yazmaçta).
#[target_feature(enable = "neon")]
#[inline]
fn xbyx16(z0: int16x8_t, z1: int16x8_t, tbl: &XTbl) -> (uint16x8_t, uint16x8_t) {
    let z = vqmovun_high_s16(vqmovun_s16(z0), z1);
    let hi = vshrq_n_u8::<3>(z);
    let taban = vqtbx1q_u8(vqtbl2q_u8(tbl.min, hi), tbl.alt, z);
    let kay = vreinterpretq_s8_u8(vandq_u8(z, vdupq_n_u8(7)));
    let say = vcntq_u8(vshlq_u8(vqtbl2q_u8(tbl.fark, hi), kay));
    (
        vaddl_u8(vget_low_u8(taban), vget_low_u8(say)),
        vaddl_high_u8(taban, say),
    )
}

/// `A = (xb·one_by_x + 2^11) >> 12 = sqrdmulh(xb, one_by_x << 19)` (`xb = x·b < 2^25`).
#[target_feature(enable = "neon")]
#[inline]
fn calc_a(xb: uint32x4_t, one_by_x: i32) -> int32x4_t {
    vqrdmulhq_n_s32(vreinterpretq_s32_u32(xb), one_by_x << 19)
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

/// 8 sütunun `A` (iki yarı) / `B` değerleri ([`dikey3_neon`], [`dikey5_neon`]).
type Ab8 = (int32x4_t, int32x4_t, uint16x8_t);

#[target_feature(enable = "neon")]
#[inline]
fn ab_topla(x: Ab8, y: Ab8) -> Ab8 {
    (
        vaddq_s32(x.0, y.0),
        vaddq_s32(x.1, y.1),
        vaddq_u16(x.2, y.2),
    )
}

impl<const N: usize, const S: usize> Rows<N, S> {
    /// Satır `r`, sütun `i .. i + 8`.
    #[target_feature(enable = "neon")]
    #[inline]
    fn oku8(&self, r: usize, i: usize) -> Ab8 {
        (
            load_i32x4(chunk::<i32, 4>(&self.sq[r], i)),
            load_i32x4(chunk::<i32, 4>(&self.sq[r], i + 4)),
            load_u16x8(chunk::<u16, 8>(&self.s[r], i)),
        )
    }

    #[target_feature(enable = "neon")]
    #[inline]
    fn yaz8(&mut self, r: usize, i: usize, v: Ab8) {
        store_i32x4(chunk_mut::<i32, 4>(&mut self.sq[r], i), v.0);
        store_i32x4(chunk_mut::<i32, 4>(&mut self.sq[r], i + 4), v.1);
        store_u16x8(chunk_mut::<u16, 8>(&mut self.s[r], i), v.2);
    }
}

/// `x + n·y`.
#[target_feature(enable = "neon")]
#[inline]
fn ab_carp_topla(x: Ab8, y: Ab8, n: i32) -> Ab8 {
    (
        vmlaq_n_s32(x.0, y.0, n),
        vmlaq_n_s32(x.1, y.1, n),
        vmlaq_n_u16(x.2, y.2, n as u16),
    )
}

/// Ham `A` / `B` satırında piksel `i .. i + 8`'in komşuları (sütun `i`, `i + 1`, `i + 2`): üçünün
/// toplamı ve ortadaki.
#[target_feature(enable = "neon")]
#[inline]
fn komsu8<const N: usize, const S: usize>(ham: &Rows<N, S>, r: usize, i: usize) -> (Ab8, Ab8) {
    let m = ham.oku8(r, i + 1);
    (ab_topla(ab_topla(ham.oku8(r, i), ham.oku8(r, i + 2)), m), m)
}

/// `|t| < 2^15` olan bpc: sapma i16 (8 / 10 bpc'de `|b - a·src| <= 32·255·1023 < 2^23`, `>> 9`; tek
/// 5×5 satırında `16·..`, `>> 8`). 12 bpc'de 32 bit.
const fn dar_sapma(bpc: u32) -> bool {
    bpc < 12
}

/// `b - a·src` (8 piksel, 32 bit).
#[target_feature(enable = "neon")]
#[inline]
fn fark8(v: Ab8, s: uint16x8_t) -> (int32x4_t, int32x4_t) {
    let u = vreinterpretq_u32_s32;
    (
        vreinterpretq_s32_u32(vmlsl_u16(u(v.0), vget_low_u16(v.2), vget_low_u16(s))),
        vreinterpretq_s32_u32(vmlsl_high_u16(u(v.1), v.2, s)),
    )
}

/// Sapma `t = (b - a·src + 2^(SH - 1)) >> SH`, i16 ([`dar_sapma`]).
#[target_feature(enable = "neon")]
#[inline]
fn sapma16<const SH: i32>(v: Ab8, s: uint16x8_t) -> int16x8_t {
    let (a, b) = fark8(v, s);
    vrshrn_high_n_s32::<SH>(vrshrn_n_s32::<SH>(a), b)
}

/// [`sapma16`]'nın 32 bit biçimi.
#[target_feature(enable = "neon")]
#[inline]
fn sapma32<const SH: i32>(v: Ab8, s: uint16x8_t) -> (int32x4_t, int32x4_t) {
    let (a, b) = fark8(v, s);
    (vrshrq_n_s32::<SH>(a), vrshrq_n_s32::<SH>(b))
}

/// `iclip_pixel(s + c)` (dav1d `usqadd` + `umin`): `usqadd` alt sınırı 0'da doyurur (`s + c < 2^16`).
#[target_feature(enable = "neon")]
#[inline]
fn ekle_kirp<const BPC: u32>(s: uint16x8_t, c: int16x8_t) -> uint16x8_t {
    vminq_u16(vsqaddq_u16(s, c), vdupq_n_u16(((1u32 << BPC) - 1) as u16))
}

/// Tek süzgeç çıkışı (dav1d `sgr_finish_weighted{1,2}`): `iclip_pixel(s + ((wt·t + 2^10) >> 11))`.
/// `sqrdmulh(t, wt << 4)` = `(2·16·wt·t + 2^15) >> 16` (32 bit'te `wt << 20`): çarpma, yuvarlama ve
/// kaydırma tek komutta; 8 / 10 bpc'de `|wt| < 2^11`, 12 bpc'de (i16'ya daraltma) `|wt| <= 2^10`
/// iken tam. [`sgr_agirlik_uygun`] ikisini de sağlar.
#[target_feature(enable = "neon")]
#[inline]
fn cik_tek<const BPC: u32, const SH: i32>(v: Ab8, s: uint16x8_t, wt: i32) -> uint16x8_t {
    let c = if dar_sapma(BPC) {
        vqrdmulhq_n_s16(sapma16::<SH>(v, s), (wt << 4) as i16)
    } else {
        let (t0, t1) = sapma32::<SH>(v, s);
        let y = |t: int32x4_t| vreinterpretq_s16_s32(vqrdmulhq_n_s32(t, wt << 20));
        vuzp1q_s16(y(t0), y(t1))
    };
    ekle_kirp::<BPC>(s, c)
}

/// mix çıkışı (dav1d `sgr_weighted2`): `iclip_pixel(s + ((w0·t5 + w1·t3 + 2^10) >> 11))`. Sınır (12
/// bpc): `|t| <= 65327`, `|w0| + |w1| <= 2^10` ([`sgr_agirlik_uygun`]) → `>> 11` sonrası en çok
/// 32664, i16'ya sığar.
#[target_feature(enable = "neon")]
#[inline]
fn cik_mix<const BPC: u32, const SH5: i32>(
    v5: Ab8,
    v3: Ab8,
    s: uint16x8_t,
    (w0, w1): (i32, i32),
) -> uint16x8_t {
    let (v0, v1) = if dar_sapma(BPC) {
        let (t5, t3) = (sapma16::<SH5>(v5, s), sapma16::<9>(v3, s));
        let (w0, w1) = (w0 as i16, w1 as i16);
        (
            vmlal_n_s16(vmull_n_s16(vget_low_s16(t5), w0), vget_low_s16(t3), w1),
            vmlal_high_n_s16(vmull_high_n_s16(t5, w0), t3, w1),
        )
    } else {
        let ((t0, t1), (u0, u1)) = (sapma32::<SH5>(v5, s), sapma32::<9>(v3, s));
        (
            vmlaq_n_s32(vmulq_n_s32(t0, w0), u0, w1),
            vmlaq_n_s32(vmulq_n_s32(t1, w0), u1, w1),
        )
    };
    ekle_kirp::<BPC>(s, vrshrn_high_n_s32::<11>(vrshrn_n_s32::<11>(v0), v1))
}

/// `R` çıkış satırının (her biri `w` piksel, yerinde) pikselleri 8'er 8'er `f(i, s)`'den geçer. `w`'nin
/// 8'e bölünmeyen kuyruğu yerel kopyada; `R = 0` yalnız `i`'yi gezer (süzgecin ilk satırları).
#[target_feature(enable = "neon")]
#[inline]
fn px_gez<const BPC: u32, const R: usize>(
    mut px: [&mut [u8]; R],
    w: usize,
    mut f: impl FnMut(usize, [uint16x8_t; R]) -> [uint16x8_t; R],
) {
    let bpp = bpp_of(BPC);
    let mut i = 0usize;
    while i + 8 <= w {
        let d = f(i, from_fn(|r| load_px8_u16::<BPC>(px[r], i * bpp)));
        for r in 0..R {
            store_px8_u16::<BPC>(px[r], i * bpp, d[r]);
        }
        i += 8;
    }
    if i < w {
        let mut dar = [[0u8; 16]; R];
        for (d, p) in dar.iter_mut().zip(&px) {
            let k = &p[i * bpp..w * bpp];
            d[..k.len()].copy_from_slice(k);
        }
        let d = f(i, from_fn(|r| load_px8_u16::<BPC>(&dar[r], 0)));
        for ((v, dar), p) in d.into_iter().zip(&mut dar).zip(&mut px) {
            store_px8_u16::<BPC>(dar, 0, v);
            let k = &mut p[i * bpp..w * bpp];
            k.copy_from_slice(&dar[..k.len()]);
        }
    }
}

/// 3×3 akan toplamı. Merkez satır `c`'nin ağırlıklı komşu toplamları `yan(c) = 3·(sol + orta + sağ) +
/// orta`, `orta(c) = 4·(sol + orta + sağ)`; çıkış satırı `c - 1` = `yan(c - 2) + orta(c - 1) + yan(c)`.
/// `bir`: satır 0 `yan(c - 1)`, satır 1 `yan(c - 2) + orta(c - 1)`. Bir geçişte iki merkez (`ham` 0 =
/// `c`, 1 = `c + 1`) → çıkış satırları `[c - 1, c]`. `B` toplamı u16'ya sığar (`32 · 256`).
#[target_feature(enable = "neon")]
#[inline]
fn akis3<const S: usize>(ham: &Rows<2, S>, bir: &mut Rows<2, S>, i: usize) -> [Ab8; 2] {
    let ((c0, m0), (c1, m1)) = (komsu8(ham, 0, i), komsu8(ham, 1, i));
    let (y0, y1) = (ab_carp_topla(m0, c0, 3), ab_carp_topla(m1, c1, 3));
    let (p, k) = (bir.oku8(0, i), bir.oku8(1, i));
    bir.yaz8(0, i, y1);
    bir.yaz8(1, i, ab_carp_topla(y0, c1, 4));
    [ab_topla(k, y0), ab_topla(ab_carp_topla(p, c0, 4), y1)]
}

/// 5×5 akan toplamı: komşu toplamı `k(c) = 5·(sol + orta + sağ) + orta`; çıkış satırı `c - 1` = `k(c -
/// 2) + k(c)` (`>> 9`), satır `c` = `k(c)` (`>> 8`). `bir` = `k(c - 2)`.
#[target_feature(enable = "neon")]
#[inline]
fn akis5<const S: usize>(ham: &Rows<1, S>, bir: &mut Rows<1, S>, i: usize) -> [Ab8; 2] {
    let (c, m) = komsu8(ham, 0, i);
    let k = ab_carp_topla(m, c, 5);
    let p = bir.oku8(0, i);
    bir.yaz8(0, i, k);
    [ab_topla(p, k), k]
}

/// 3×3 dikey, iki merkez satırı (`m`, `m + 1`) tek geçişte: `sp` = satır `m - 1 .. m + 3`, `ham` 0 / 1 =
/// merkezlerin ham `A` / `B`'si. Orta iki satırın toplamı ortaktır; kutu toplamı en çok `9 · 4095 =
/// 36855` (u16).
#[target_feature(enable = "neon")]
fn dikey3_neon<const BPC: u32, const S: usize>(
    sums: &Toplam<4, S>,
    sp: [usize; 4],
    ham: &mut Rows<2, S>,
    w: usize,
    s: u32,
) {
    let tbl = XTbl::yukle();
    let q = sp.map(|k| &sums.sq[k]);
    let t = sp.map(|k| &sums.s[k]);
    for x in (0..(w + 2).min(S - 14)).step_by(8) {
        let vq = |o: usize| {
            let l = |k: usize| load_i32x4(chunk::<i32, 4>(q[k], x + o));
            let orta = vaddq_s32(l(1), l(2));
            (vaddq_s32(l(0), orta), vaddq_s32(orta, l(3)))
        };
        let u = |k: usize| load_u16x8(chunk::<u16, 8>(t[k], x));
        let orta = vaddq_u16(u(1), u(2));
        let b = (vaddq_u16(u(0), orta), vaddq_u16(orta, u(3)));
        let (q0, q1) = (vq(0), vq(4));
        let v = xbyx16(
            calc_z::<BPC, 9>((q0.0, q1.0), olcekli_b::<BPC>(b.0), s),
            calc_z::<BPC, 9>((q0.1, q1.1), olcekli_b::<BPC>(b.1), s),
            &tbl,
        );
        let ab = |x: uint16x8_t, b: uint16x8_t| {
            (
                calc_a(vmull_u16(vget_low_u16(x), vget_low_u16(b)), 455),
                calc_a(vmull_high_u16(x, b), 455),
                x,
            )
        };
        ham.yaz8(0, x, ab(v.0, b.0));
        ham.yaz8(1, x, ab(v.1, b.1));
    }
}

/// 5×5 dikey: merkez satır `m`'nin (tek sayılar) ham `A` / `B`'si. Kutu, satır `m - 2` ile (`m - 1`,
/// `m`) ve (`m + 1`, `m + 2`) çift toplamlarından kurulur; `sp` = `[m - 2, m + 1, m + 2]`. `cift` ilk
/// çifttir, geçiş onu sonraki merkez için ikinciyle değiştirir. Çift toplamı u16'ya sığar (`10 · 4095`); 12
/// bpc'de kutu toplamı (`25 · 4095`) u16'yı aşar, 32 bittedir.
#[target_feature(enable = "neon")]
fn dikey5_neon<const BPC: u32, const S: usize>(
    sums: &Toplam<5, S>,
    sp: [usize; 3],
    cift: &mut Toplam<1, S>,
    ham: &mut Rows<1, S>,
    w: usize,
    s: u32,
) {
    let tbl = XTbl::yukle();
    let q = sp.map(|k| &sums.sq[k]);
    let t = sp.map(|k| &sums.s[k]);
    for x in (0..(w + 2).min(S - 14)).step_by(8) {
        let mut vq = |o: usize| {
            let l = |k: usize| load_i32x4(chunk::<i32, 4>(q[k], x + o));
            let c = chunk_mut::<i32, 4>(&mut cift.sq[0], x + o);
            let (once, yeni) = (load_i32x4(c), vaddq_s32(l(1), l(2)));
            store_i32x4(c, yeni);
            vaddq_s32(vaddq_s32(l(0), once), yeni)
        };
        let vq = (vq(0), vq(4));
        let u = |k: usize| load_u16x8(chunk::<u16, 8>(t[k], x));
        let c = chunk_mut::<u16, 8>(&mut cift.s[0], x);
        let (ilk, once, yeni) = (u(0), load_u16x8(c), vaddq_u16(u(1), u(2)));
        store_u16x8(c, yeni);
        let v = if BPC == 12 {
            let b = (
                vaddw_u16(
                    vaddl_u16(vget_low_u16(ilk), vget_low_u16(once)),
                    vget_low_u16(yeni),
                ),
                vaddw_high_u16(vaddl_high_u16(ilk, once), yeni),
            );
            // Ölçekli `b` u16: en çok `(25 · 4095 + 8) >> 4 = 6398`.
            let bs = vrshrn_high_n_u32::<4>(vrshrn_n_u32::<4>(b.0), b.1);
            let x = xbyx8(calc_z::<BPC, 25>(vq, bs, s), &tbl);
            (
                calc_a(vmulq_u32(vmovl_u16(vget_low_u16(x)), b.0), 164),
                calc_a(vmulq_u32(vmovl_high_u16(x), b.1), 164),
                x,
            )
        } else {
            // 8 / 10 bpc: en çok `25 · 1023 = 25575` (u16).
            let b = vaddq_u16(vaddq_u16(ilk, once), yeni);
            let x = xbyx8(calc_z::<BPC, 25>(vq, olcekli_b::<BPC>(b), s), &tbl);
            (
                calc_a(vmull_u16(vget_low_u16(x), vget_low_u16(b)), 164),
                calc_a(vmull_high_u16(x, b), 164),
                x,
            )
        };
        ham.yaz8(0, x, v);
    }
}

/// [`dikey5_neon`]'un ilk `cift`'i: `sp` satırlarının toplamı (`w + 2` sütun, 8'e yuvarlanmış).
/// Kullanılmayan sütunlarda bit derinliğini aşan pikseller olabilir (sarmalı toplama).
fn cift_ilk<const S: usize>(
    sums: &Toplam<5, S>,
    sp: [usize; 2],
    cift: &mut Toplam<1, S>,
    w: usize,
) {
    let n = (w + 2).next_multiple_of(8).min(S);
    let [a, b] = sp.map(|k| (&sums.sq[k][..n], &sums.s[k][..n]));
    for ((c, a), b) in cift.sq[0][..n].iter_mut().zip(a.0).zip(b.0) {
        *c = a.wrapping_add(*b);
    }
    for ((c, a), b) in cift.s[0][..n].iter_mut().zip(a.1).zip(b.1) {
        *c = a.wrapping_add(*b);
    }
}

/// 3×3: iki merkezin geçişi ([`akis3`]), `R` çıkış satırı.
#[target_feature(enable = "neon")]
fn gecis3_neon<const BPC: u32, const R: usize, const S: usize>(
    px: [&mut [u8]; R],
    ham: &Rows<2, S>,
    bir: &mut Rows<2, S>,
    w: usize,
    w1: i32,
) {
    px_gez::<BPC, R>(px, w.min(S - 16), |i, s| {
        let v = akis3(ham, bir, i);
        from_fn(|r| cik_tek::<BPC, 9>(v[r], s[r], w1))
    });
}

/// 5×5: bir merkezin geçişi ([`akis5`]), `R` çıkış satırı.
#[target_feature(enable = "neon")]
fn gecis5_neon<const BPC: u32, const R: usize, const S: usize>(
    px: [&mut [u8]; R],
    ham: &Rows<1, S>,
    bir: &mut Rows<1, S>,
    w: usize,
    w0: i32,
) {
    px_gez::<BPC, R>(px, w.min(S - 16), |i, s| {
        let v = akis5(ham, bir, i);
        from_fn(|r| {
            if r == 0 {
                cik_tek::<BPC, 9>(v[r], s[r], w0)
            } else {
                cik_tek::<BPC, 8>(v[r], s[r], w0)
            }
        })
    });
}

/// mix: 5×5'in bir, 3×3'ün iki merkezi tek geçişte, `R` çıkış satırı (ara sapma tamponu yok).
#[target_feature(enable = "neon")]
fn gecis_mix_neon<const BPC: u32, const R: usize, const S: usize>(
    px: [&mut [u8]; R],
    (ham5, bir5): (&Rows<1, S>, &mut Rows<1, S>),
    (ham3, bir3): (&Rows<2, S>, &mut Rows<2, S>),
    w: usize,
    wt: (i32, i32),
) {
    px_gez::<BPC, R>(px, w.min(S - 16), |i, s| {
        let (v5, v3) = (akis5(ham5, bir5, i), akis3(ham3, bir3, i));
        from_fn(|r| {
            if r == 0 {
                cik_mix::<BPC, 9>(v5[r], v3[r], s[r], wt)
            } else {
                cik_mix::<BPC, 8>(v5[r], v3[r], s[r], wt)
            }
        })
    });
}

/// SGR çalışma alanı: satır toplamları, ham `A` / `B` ve akan toplamlar. İçerik çağrılar arasında
/// kirlidir: çıktıya giren her hücre aynı çağrıda yazılır (kuyruk tam vektör okur, `w`'den sonraki
/// şeritler atılır; ilk geçiş `bir`'i okur, sonucu kullanmaz).
struct SgrAra<const S: usize> {
    t5: Toplam<5, S>,
    t3: Toplam<4, S>,
    cift: Toplam<1, S>,
    ham5: Rows<1, S>,
    bir5: Rows<1, S>,
    ham3: Rows<2, S>,
    bir3: Rows<2, S>,
}

impl<const S: usize> SgrAra<S> {
    const fn new() -> Self {
        Self {
            t5: Toplam::new(),
            t3: Toplam::new(),
            cift: Toplam::new(),
            ham5: Rows::new(),
            bir5: Rows::new(),
            ham3: Rows::new(),
            bir3: Rows::new(),
        }
    }
}

/// SGR ağırlık önkoşulu (çağrı başına bir kez; sağlanmazsa giriş skalere devreder). Çözücünün
/// ağırlıkları `-96 ..= 256` aralığındadır; dışı yalnız genel DSP arayüzünden gelebilir. Sınırın
/// nedeni i16'ya daraltma: 12 bpc'de [`cik_mix`] ve [`cik_tek`] sonucu, 8 / 10 bpc'de `wt << 4`.
#[must_use]
pub(super) fn sgr_agirlik_uygun(p: &LrParams) -> bool {
    let LrParams::Sgr { w0, w1, .. } = *p else {
        return false;
    };
    w0.unsigned_abs() <= 512 && w1.unsigned_abs() <= 512
}

/// Test: sıfırdan farklıysa her çağrıda çalışma alanı bu bayt desenine zehirlenir.
#[cfg(all(test, feature = "std"))]
static SGR_ARA_ZEHIR: core::sync::atomic::AtomicU8 = core::sync::atomic::AtomicU8::new(0);

#[cfg(all(test, feature = "std"))]
impl<const S: usize> SgrAra<S> {
    fn zehirle(&mut self, z: u8) {
        let sq = (self.t5.sq.iter_mut())
            .chain(&mut self.t3.sq)
            .chain(&mut self.cift.sq)
            .chain(&mut self.ham5.sq)
            .chain(&mut self.bir5.sq)
            .chain(&mut self.ham3.sq)
            .chain(&mut self.bir3.sq);
        sq.for_each(|r| r.fill(i32::from_ne_bytes([z; 4])));
        let s = (self.t5.s.iter_mut())
            .chain(&mut self.t3.s)
            .chain(&mut self.cift.s)
            .chain(&mut self.ham5.s)
            .chain(&mut self.bir5.s)
            .chain(&mut self.ham3.s)
            .chain(&mut self.bir3.s);
        s.for_each(|r| r.fill(u16::from_ne_bytes([z; 2])));
    }
}

#[cfg(feature = "std")]
std::thread_local! {
    static SGR_ARA: core::cell::RefCell<SgrAra<BUF_STRIDE>> =
        const { core::cell::RefCell::new(SgrAra::new()) };
}

#[cfg(all(test, feature = "std"))]
std::thread_local! {
    /// Test: `w <= KUCUK_W`'de `std`siz derlemenin dar kopyası (`S = KUCUK_W + 16`) kullanılır.
    static SGR_DAR: core::cell::Cell<bool> = const { core::cell::Cell::new(false) };
}

/// SGR'nin gördüğü satırlar: üstte iki (`HAVE_TOP`: lpf 0, 1), `h` satır, altta iki (`alt`: lpf 6, 7).
/// Olmayan satır en yakın satırın yinelemesidir; toplamı yeniden hesaplanmaz, aynı halka yuvası
/// okunur.
#[derive(Clone, Copy)]
struct Satirlar {
    ilk: isize,
    son: isize,
    h: isize,
}

impl Satirlar {
    /// `alt`: alt lpf satırları okunur mu (`HAVE_BOTTOM` ve dav1d akışının onlara ulaştığı `h`).
    fn yeni(edges: LrEdgeFlags, h: usize, alt: bool) -> Self {
        let h = h as isize;
        Self {
            ilk: if edges.contains(LrEdgeFlags::HAVE_TOP) {
                -2
            } else {
                0
            },
            son: if alt { h + 1 } else { h - 1 },
            h,
        }
    }

    /// Satır `y`'nin `N` satırlık toplam halkasındaki yuvası.
    #[inline(always)]
    fn yuva<const N: usize>(self, y: isize) -> usize {
        (y.clamp(self.ilk, self.son) - self.ilk) as usize % N
    }

    #[inline(always)]
    fn kaynak(self, y: isize) -> RowRef {
        if y < 0 {
            RowRef::Lpf((y + 2) as usize)
        } else if y < self.h {
            RowRef::Main(y as usize)
        } else {
            RowRef::Lpf((y - self.h + 6) as usize)
        }
    }
}

/// `dst`'nin `r` satırının `w` pikseli.
#[inline(always)]
fn px_satiri<'a, const BPC: u32>(dst: &'a mut [u8], c: &Ctx<'_>, r: isize) -> &'a mut [u8] {
    let o = r as usize * c.stride;
    &mut dst[o..o + c.w * bpp_of(BPC)]
}

/// `dst`'nin `r` ve `r + 1` satırlarının `w` pikseli.
#[inline(always)]
fn px_iki_satir<'a, const BPC: u32>(dst: &'a mut [u8], c: &Ctx<'_>, r: isize) -> [&'a mut [u8]; 2] {
    let n = c.w * bpp_of(BPC);
    let (a, b) = dst[r as usize * c.stride..].split_at_mut(c.stride);
    [&mut a[..n], &mut b[..n]]
}

#[target_feature(enable = "neon")]
fn sgr_3x3_impl<const BPC: u32, const S: usize>(
    ara: &mut SgrAra<S>,
    dst: &mut [u8],
    c: &Ctx<'_>,
    h: usize,
    s1: u32,
    w1: i32,
) {
    let w = c.w;
    let sat = Satirlar::yeni(
        c.edges,
        h,
        h > 2 && c.edges.contains(LrEdgeFlags::HAVE_BOTTOM),
    );
    let (sums, ham, bir) = (&mut ara.t3, &mut ara.ham3, &mut ara.bir3);
    let h = h as isize;
    let mut y = sat.ilk;
    // Merkezler `m`, `m + 1` (toplamlar `m - 1 .. m + 3`), çıkış satırları `m - 1`, `m`.
    for m in (-1..=h).step_by(2) {
        while y <= (m + 2).min(sat.son) {
            let k = sat.yuva::<4>(y);
            let (l, s) = c.row::<BPC>(dst, sat.kaynak(y));
            box3_row_h_neon::<BPC, S>(&mut sums.sq[k], &mut sums.s[k], l, s, w, c.edges);
            y += 1;
        }
        let sp = [m - 1, m, m + 1, m + 2].map(|y| sat.yuva::<4>(y));
        dikey3_neon::<BPC, S>(sums, sp, ham, w, s1);
        if m < 0 {
            gecis3_neon::<BPC, 0, S>([], ham, bir, w, w1);
        } else if m < h {
            gecis3_neon::<BPC, 2, S>(px_iki_satir::<BPC>(dst, c, m - 1), ham, bir, w, w1);
        } else {
            gecis3_neon::<BPC, 1, S>([px_satiri::<BPC>(dst, c, m - 1)], ham, bir, w, w1);
        }
    }
}

/// 5×5 ve mix'te alt lpf satırları: dav1d akışı onlara yalnız çift `h`'de ve ilk satır grubundan
/// (`HAVE_TOP`: 2, yoksa 4 satır) sonra ulaşır.
fn alt_lpf5(edges: LrEdgeFlags, h: usize) -> bool {
    let ilk = if edges.contains(LrEdgeFlags::HAVE_TOP) {
        2
    } else {
        4
    };
    edges.contains(LrEdgeFlags::HAVE_BOTTOM) && h.is_multiple_of(2) && h > ilk
}

#[target_feature(enable = "neon")]
fn sgr_5x5_impl<const BPC: u32, const S: usize>(
    ara: &mut SgrAra<S>,
    dst: &mut [u8],
    c: &Ctx<'_>,
    h: usize,
    s0: u32,
    w0: i32,
) {
    let w = c.w;
    let sat = Satirlar::yeni(c.edges, h, alt_lpf5(c.edges, h));
    let (sums, cift) = (&mut ara.t5, &mut ara.cift);
    let (ham, bir) = (&mut ara.ham5, &mut ara.bir5);
    let h = h as isize;
    let mut y = sat.ilk;
    // Merkez satır `m` (tek sayılar): toplamlar `m - 2 .. m + 3`, çıkış satırları `m - 1`, `m`.
    for m in (-1..=h).step_by(2) {
        while y <= (m + 2).min(sat.son) {
            let k = sat.yuva::<5>(y);
            let (l, s) = c.row::<BPC>(dst, sat.kaynak(y));
            box5_row_h_neon::<BPC, S>(&mut sums.sq[k], &mut sums.s[k], l, s, w, c.edges);
            y += 1;
        }
        if m < 0 {
            cift_ilk(sums, [m - 1, m].map(|y| sat.yuva::<5>(y)), cift, w);
        }
        let sp = [m - 2, m + 1, m + 2].map(|y| sat.yuva::<5>(y));
        dikey5_neon::<BPC, S>(sums, sp, cift, ham, w, s0);
        if m < 0 {
            gecis5_neon::<BPC, 0, S>([], ham, bir, w, w0);
        } else if m < h {
            gecis5_neon::<BPC, 2, S>(px_iki_satir::<BPC>(dst, c, m - 1), ham, bir, w, w0);
        } else {
            gecis5_neon::<BPC, 1, S>([px_satiri::<BPC>(dst, c, m - 1)], ham, bir, w, w0);
        }
    }
}

#[target_feature(enable = "neon")]
fn sgr_mix_impl<const BPC: u32, const S: usize>(
    ara: &mut SgrAra<S>,
    dst: &mut [u8],
    c: &Ctx<'_>,
    h: usize,
    s0: u32,
    s1: u32,
    w0: i32,
    w1: i32,
) {
    let w = c.w;
    let sat = Satirlar::yeni(c.edges, h, alt_lpf5(c.edges, h));
    let (sums5, cift, sums3) = (&mut ara.t5, &mut ara.cift, &mut ara.t3);
    let (ham5, bir5) = (&mut ara.ham5, &mut ara.bir5);
    let (ham3, bir3) = (&mut ara.ham3, &mut ara.bir3);
    let h = h as isize;
    let mut y = sat.ilk;
    // 5×5 merkezi `m` (tek sayılar), 3×3 merkezleri `m`, `m + 1`; çıkış satırları `m - 1`, `m`.
    for m in (-1..=h).step_by(2) {
        while y <= (m + 2).min(sat.son) {
            let (a, b) = (sat.yuva::<4>(y), sat.yuva::<5>(y));
            let (l, s) = c.row::<BPC>(dst, sat.kaynak(y));
            box35_row_h_neon::<BPC, S>(
                (&mut sums3.sq[a], &mut sums3.s[a]),
                (&mut sums5.sq[b], &mut sums5.s[b]),
                l,
                s,
                w,
                c.edges,
            );
            y += 1;
        }
        let sp = [m - 1, m, m + 1, m + 2].map(|y| sat.yuva::<4>(y));
        dikey3_neon::<BPC, S>(sums3, sp, ham3, w, s1);
        if m < 0 {
            cift_ilk(sums5, [m - 1, m].map(|y| sat.yuva::<5>(y)), cift, w);
        }
        let sp = [m - 2, m + 1, m + 2].map(|y| sat.yuva::<5>(y));
        dikey5_neon::<BPC, S>(sums5, sp, cift, ham5, w, s0);
        let (a5, a3, wt) = ((&*ham5, &mut *bir5), (&*ham3, &mut *bir3), (w0, w1));
        if m < 0 {
            gecis_mix_neon::<BPC, 0, S>([], a5, a3, w, wt);
        } else if m < h {
            gecis_mix_neon::<BPC, 2, S>(px_iki_satir::<BPC>(dst, c, m - 1), a5, a3, w, wt);
        } else {
            gecis_mix_neon::<BPC, 1, S>([px_satiri::<BPC>(dst, c, m - 1)], a5, a3, w, wt);
        }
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
    let wt = [(s0, w0), (s1, w1)];
    #[cfg(feature = "std")]
    {
        SGR_ARA.with_borrow_mut(|ara| {
            #[cfg(test)]
            {
                if w <= KUCUK_W && SGR_DAR.get() {
                    let ara = &mut SgrAra::new();
                    return sgr_sec::<BPC, SGR_IDX, { KUCUK_W + 16 }>(ara, dst, &c, h, wt);
                }
                let z = SGR_ARA_ZEHIR.load(core::sync::atomic::Ordering::Relaxed);
                if z != 0 {
                    ara.zehirle(z);
                }
            }
            sgr_sec::<BPC, SGR_IDX, BUF_STRIDE>(ara, dst, &c, h, wt);
        });
    }
    #[cfg(not(feature = "std"))]
    {
        // `std` yoksa çalışma alanı yığında ve çağrı başına sıfırlanır; dar birimde (`w <= 64`) satır
        // boyu `64 + 16` olan kopya sıfırlamayı ~5 kat kısaltır.
        if w <= KUCUK_W {
            sgr_sec::<BPC, SGR_IDX, { KUCUK_W + 16 }>(&mut SgrAra::new(), dst, &c, h, wt);
        } else {
            sgr_sec::<BPC, SGR_IDX, BUF_STRIDE>(&mut SgrAra::new(), dst, &c, h, wt);
        }
    }
}

/// Dar birim sınırı (bkz. [`wiener_neon`], [`sgr_neon`]).
const KUCUK_W: usize = 64;

/// `wt` = 5×5 ve 3×3'ün `(s, ağırlık)` çifti.
#[target_feature(enable = "neon")]
#[inline(never)]
fn sgr_sec<const BPC: u32, const SGR_IDX: usize, const S: usize>(
    ara: &mut SgrAra<S>,
    dst: &mut [u8],
    c: &Ctx<'_>,
    h: usize,
    [(s0, w0), (s1, w1)]: [(u32, i32); 2],
) {
    match SGR_IDX {
        0 => sgr_5x5_impl::<BPC, S>(ara, dst, c, h, s0, w0),
        1 => sgr_3x3_impl::<BPC, S>(ara, dst, c, h, s1, w1),
        _ => sgr_mix_impl::<BPC, S>(ara, dst, c, h, s0, s1, w0, w1),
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

#[cfg(all(test, feature = "std"))]
mod sgr_ara_testi {
    use super::{SGR_ARA_ZEHIR, SGR_DAR, sgr_agirlik_uygun};
    use crate::cpu::CpuFlags;
    use crate::dsp::DspDispatch;
    use crate::dsp::lr::{LrBitDepth, LrDsp, LrEdgeFlags, LrParams};
    use crate::dsp::lr_tables::SGR_PARAMS;
    use crate::frame::BitDepth;
    use alloc::vec;
    use alloc::vec::Vec;
    use core::sync::atomic::Ordering;

    const W0: [i32; 11] = [
        -4096, -2049, -2048, -513, -512, 0, 512, 513, 2047, 2048, 4096,
    ];
    const W1: [i32; 9] = [-4096, -2048, -512, 256, 512, 513, 2047, 2048, 4096];

    /// Ağırlık önkoşulunun iki yanı: sınırın içinde NEON, dışında skaler devir; ikisi de skalerle
    /// aynı. Kaynağın yarısı 0 / en büyük, yarısı rastgele; `s = 0` (`z = 0`, `x = 255`): sapma
    /// kutu ortalaması − piksel olur (büyük `s`'de bu veriyle `x` çoğunlukla 0, süzgeç etkisiz).
    #[test]
    fn sgr_agirlik_siniri_skalerle_ayni() {
        for (w0, w1, uygun) in [
            (-96, 256, true),
            (512, -512, true),
            (513, 0, false),
            (0, -513, false),
        ] {
            let p = LrParams::Sgr {
                s0: 0,
                s1: 0,
                w0,
                w1,
            };
            assert_eq!(sgr_agirlik_uygun(&p), uygun, "w0 {w0} w1 {w1}");
        }
        let d = DspDispatch::select(CpuFlags::detect());
        let (w, h, sp) = (37usize, 9usize, 64usize);
        let derinlik = [
            (8u32, BitDepth::Eight, LrBitDepth::B8),
            (10, BitDepth::Ten, LrBitDepth::B10),
            (12, BitDepth::Twelve, LrBitDepth::B12),
        ];
        for (bpc, bd, lbd) in derinlik {
            let bpp = if bpc == 8 { 1 } else { 2 };
            let (skaler, neon) = (LrDsp::scalar_for(lbd), *d.for_bit_depth(bd).lr());
            let mut x: u64 = 0x5647_5231 + u64::from(bpc);
            let mut satirlar = |n: usize, sutun: usize| -> Vec<u8> {
                let mut b = Vec::with_capacity(n * sutun * bpp);
                for _ in 0..n * sutun {
                    x ^= x << 13;
                    x ^= x >> 7;
                    x ^= x << 17;
                    let v = match x >> 62 {
                        0 => 0u16,
                        1 => (1 << bpc) - 1,
                        _ => (x >> 16) as u16 & ((1 << bpc) - 1),
                    };
                    b.extend_from_slice(&v.to_le_bytes()[..bpp]);
                }
                b
            };
            let (dst, lpf, left) = (satirlar(h, sp), satirlar(8, sp), satirlar(h, 4));
            for func in 0..3usize {
                for w0 in W0 {
                    for w1 in W1 {
                        let p = LrParams::Sgr {
                            s0: 0,
                            s1: 0,
                            w0,
                            w1,
                        };
                        let kos = |f: crate::dsp::lr::LrFilterFn| {
                            let mut a = dst.clone();
                            let (st, e) = (sp * bpp, LrEdgeFlags::from_bits(15));
                            f(&mut a, st, &left, &lpf, st, 4, w, h, &p, e, lbd);
                            a
                        };
                        let a = kos(skaler.sgr[func]);
                        let ag = [w0, w1, w0.abs().max(w1.abs())][func];
                        assert!(
                            ag.abs() < 256 || a != dst,
                            "etkisiz girdi: bpc {bpc} func {func}"
                        );
                        assert!(
                            a == kos(neon.sgr[func]),
                            "bpc {bpc} func {func} w0 {w0} w1 {w1}"
                        );
                    }
                }
            }
        }
    }

    /// Kirli çalışma alanı: her çağrıda üç farklı bayt desenine zehirlendiğinde 5×5 / 3×3 / mix
    /// skalerle aynı kalır (çıktıya giren her hücre aynı çağrıda yazılır). Satır sonundaki
    /// fazlalık `0xFF`'tir (16 bpc'de bit derinliğini aşan `0xFFFF`): sağda fazladan okunanlar
    /// da sonucu değiştirmez. `w <= 64`'te `std`siz derlemenin dar kopyası da denenir.
    /// Tam aralıklı gürültüde `x` çoğunlukla 0'dır ve bayat bir toplam çıktıda görünmeyebilir;
    /// `duz` turu (düşük varyans) süzgeci etkin tutar.
    #[test]
    fn sgr_kirli_alan_ve_sozlesme_disi_piksel_sonucu_degistirmez() {
        let d = DspDispatch::select(CpuFlags::detect());
        let mut x: u64 = 0x2026_1223_0517;
        let mut rnd = move || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x >> 16
        };
        let derinlik = [
            (8u32, BitDepth::Eight, LrBitDepth::B8),
            (10, BitDepth::Ten, LrBitDepth::B10),
            (12, BitDepth::Twelve, LrBitDepth::B12),
        ];
        for (bpc, bd, lbd) in derinlik {
            let bpp = if bpc == 8 { 1 } else { 2 };
            let (skaler, neon) = (LrDsp::scalar_for(lbd), *d.for_bit_depth(bd).lr());
            for (zehir, duz) in [
                (0xA5u8, false),
                (0x55, false),
                (0xFF, false),
                (0xA5, true),
                (0x55, true),
                (0xFF, true),
            ] {
                let (mut degisen, mut toplam) = (0usize, 0usize);
                for (func, idx) in [(0usize, 14usize), (1, 10), (2, 0)] {
                    for w in [
                        1usize, 2, 7, 8, 9, 13, 15, 17, 23, 33, 64, 97, 256, 383, 384,
                    ] {
                        for h in [1usize, 2, 3, 4, 5, 17, 64] {
                            let edges = LrEdgeFlags::from_bits((rnd() & 15) as u8);
                            let r = if func == 1 { 2 } else { 3 };
                            let sag = if edges.contains(LrEdgeFlags::HAVE_RIGHT) {
                                r
                            } else {
                                0
                            };
                            let sp = w + 24;
                            let mut satirlar = |n: usize, x0: usize| -> Vec<u8> {
                                let mut b = vec![0xFFu8; n * sp * bpp];
                                for y in 0..n {
                                    for x in 0..x0 + w + sag {
                                        let v = if duz {
                                            (100 + (rnd() as u16 & 7)) << (bpc - 8)
                                        } else {
                                            (rnd() as u16) & ((1u16 << bpc) - 1)
                                        };
                                        let o = (y * sp + x) * bpp;
                                        b[o..o + bpp].copy_from_slice(&v.to_le_bytes()[..bpp]);
                                    }
                                }
                                b
                            };
                            let (dst, lpf) = (satirlar(h, 0), satirlar(8, 4));
                            let left: Vec<u8> = satirlar(h, 4)
                                .chunks_exact(sp * bpp)
                                .flat_map(|s| s[..4 * bpp].to_vec())
                                .collect();
                            let [s0, s1] = SGR_PARAMS[idx].map(u32::from);
                            let w0 = if s0 != 0 {
                                -96 + (rnd() % 128) as i32
                            } else {
                                0
                            };
                            let w1 = 128
                                - w0
                                - if s1 != 0 {
                                    -32 + (rnd() % 128) as i32
                                } else {
                                    95
                                };
                            let p = LrParams::Sgr { s0, s1, w0, w1 };
                            let kos = |f: crate::dsp::lr::LrFilterFn| {
                                let mut a = dst.clone();
                                let (st, e) = (sp * bpp, edges);
                                f(&mut a, st, &left, &lpf, st, 4, w, h, &p, e, lbd);
                                a
                            };
                            let a = kos(skaler.sgr[func]);
                            toplam += 1;
                            degisen += usize::from(a != dst);
                            SGR_ARA_ZEHIR.store(zehir, Ordering::Relaxed);
                            let b = kos(neon.sgr[func]);
                            SGR_ARA_ZEHIR.store(0, Ordering::Relaxed);
                            assert!(
                                a == b,
                                "bpc {bpc} func {func} w {w} h {h} kenar {edges:?} zehir {zehir:#x}"
                            );
                            if w <= 64 {
                                SGR_DAR.set(true);
                                let b = kos(neon.sgr[func]);
                                SGR_DAR.set(false);
                                assert!(a == b, "dar kopya: bpc {bpc} func {func} w {w} h {h}");
                            }
                        }
                    }
                }
                assert!(
                    !duz || degisen * 2 > toplam,
                    "süzgeç etkisiz: bpc {bpc}, {degisen} / {toplam}"
                );
            }
        }
    }
}
