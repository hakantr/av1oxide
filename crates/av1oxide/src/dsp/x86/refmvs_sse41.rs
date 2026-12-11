//! SSE4.1 `load_tmvs` çekirdeği (`D03042` + `D03043`; P46 Adım 1).
//!
//! ## Kaynak eşlemesi (`dav1d` @ `99f3354`, salt-okunur)
//!
//! | Sembol | Kaynak |
//! |---|---|
//! | `dav1d_load_tmvs_sse4` | `src/x86/refmvs.asm:362-596`, `src/x86/refmvs.h:31,54` |
//!
//! ## Yalıtım ve güvenlik (P34 / GUV-02 / GUV-04)
//!
//! - Bu modülde bütün işlevler yalnız `#[target_feature(enable = "sse4.1")]`
//!   taşır; VEX ve EVEX komutu üretilmez (`0` VEX/EVEX).
//! - Kopyasız O(1) sözleşme: girişte [`load_tmvs_sozlesmesi`] denetlenir;
//!   sözleşme dışı girdide [`load_tmvs_skaler_devret`] ile skaler gövdeye
//!   devredilir.
//! - Tek `unsafe` blok [`load_tmvs_sse41`] içindeki `#[target_feature]` giriş
//!   çağrısıdır; dosya `audit::UNSAFE_EXEMPTIONS` defterinde kayıtlıdır.

#![allow(unsafe_code)]

use core::arch::x86_64::{
    __m128i, _mm_abs_epi32, _mm_add_epi32, _mm_cvtsi128_si64, _mm_mul_epi32, _mm_mullo_epi32,
    _mm_packs_epi32, _mm_packus_epi16, _mm_set_epi64x, _mm_set1_epi32, _mm_setr_epi32,
    _mm_shuffle_epi32, _mm_sign_epi32, _mm_srai_epi32, _mm_srli_epi32, _mm_xor_si128,
};

use crate::cpu::Sse41Token;
use crate::decode::refmvs::Mv;
use crate::decode::refmvs_tmvs::{INVALID_REF2CUR, MfmvPlan, TemporalBlock};
use crate::dsp::refmvs::{LoadTmvsFn, load_tmvs_skaler_devret, load_tmvs_sozlesmesi};

/// `mv_proj` tablosu (`src/x86/refmvs.asm:50-53`, `src/refmvs.c:177-181`).
const MV_PROJ: [i32; 32] = [
    0, 16384, 8192, 5461, 4096, 3276, 2730, 2340, 2048, 1820, 1638, 1489, 1365, 1260, 1170, 1092,
    1024, 963, 910, 862, 819, 780, 744, 712, 682, 655, 630, 606, 585, 564, 546, 528,
];

/// `load_tmvs` SSE4.1 yuva işaretçisi (`D03042` / `D03043`).
#[must_use]
pub const fn load_tmvs_sse41_fn(_token: Sse41Token) -> LoadTmvsFn {
    load_tmvs_sse41
}

#[allow(clippy::too_many_arguments)]
fn load_tmvs_sse41(
    rp_proj: &mut [TemporalBlock],
    stride: usize,
    iw8: usize,
    ih8: usize,
    plan: &MfmvPlan,
    refs: &[Option<&[TemporalBlock]>; 7],
    tile_row_idx: usize,
    col_start8: usize,
    col_end8: usize,
    row_start8: usize,
    row_end8: usize,
) {
    if !load_tmvs_sozlesmesi(
        rp_proj.len(),
        stride,
        iw8,
        ih8,
        plan,
        refs,
        tile_row_idx,
        col_start8,
        col_end8,
        row_start8,
        row_end8,
    ) {
        load_tmvs_skaler_devret(
            rp_proj,
            stride,
            iw8,
            ih8,
            plan,
            refs,
            tile_row_idx,
            col_start8,
            col_end8,
            row_start8,
            row_end8,
        );
        return;
    }
    // SAFETY: (1) ISA: bu işlevin adresi yalnız `Sse41Token` ile verilir
    // (`load_tmvs_sse41_fn`); belirteç SSE4.1 tespiti + maske izninin kanıtıdır.
    // (2) sınır: `load_tmvs_sozlesmesi` `rp_proj`, `refs` ve `plan` sınırlarını
    // O(1) doğruladı. (3) hizalama/takma ad: tüm erişimler sınır denetimli dilim
    // indekslemesiyle ve yazmaç içi SSE4.1 işlemleriyle yapılır; `rp_proj` `&mut`,
    // `refs` ve `plan` `&` ayrık referanslardır.
    unsafe {
        load_tmvs_sse41_giris(
            rp_proj,
            stride,
            iw8,
            ih8,
            plan,
            refs,
            tile_row_idx,
            col_start8,
            col_end8,
            row_start8,
            row_end8,
        )
    }
}

#[target_feature(enable = "sse4.1")]
#[inline]
fn precomp_frac_fast(ref2cur: i32) -> [__m128i; 32] {
    let m4 = _mm_set1_epi32(ref2cur);
    let mut out = [_mm_set1_epi32(0); 32];
    let mut g = 0usize;
    while g < 8 {
        let base = g * 4;
        let v = _mm_setr_epi32(
            MV_PROJ[base],
            MV_PROJ[base + 1],
            MV_PROJ[base + 2],
            MV_PROJ[base + 3],
        );
        let prod = _mm_mullo_epi32(v, m4);
        out[base] = _mm_shuffle_epi32::<0x00>(prod);
        out[base + 1] = _mm_shuffle_epi32::<0x55>(prod);
        out[base + 2] = _mm_shuffle_epi32::<0xAA>(prod);
        out[base + 3] = _mm_shuffle_epi32::<0xFF>(prod);
        g += 1;
    }
    out
}

#[target_feature(enable = "sse4.1")]
#[allow(clippy::too_many_arguments)]
fn load_tmvs_sse41_giris(
    rp_proj: &mut [TemporalBlock],
    stride: usize,
    iw8: usize,
    ih8: usize,
    plan: &MfmvPlan,
    refs: &[Option<&[TemporalBlock]>; 7],
    tile_row_idx: usize,
    col_start8: usize,
    col_end8: usize,
    row_start8: usize,
    row_end8: usize,
) {
    let row_end8 = row_end8.min(ih8);
    if row_end8 <= row_start8 {
        return;
    }
    let col_start8i = col_start8.saturating_sub(8);
    let col_end8i = (col_end8 + 8).min(iw8);
    let base = 16 * stride * tile_row_idx;
    let row_off = (row_start8 & 15) * stride;

    // `src/x86/refmvs.asm:422-437`: bölgeyi geçersiz kıl (`mv = INVALID_MV`, `ref_` korunur).
    for y in row_start8..row_end8 {
        let off = base + row_off + (y - row_start8) * stride;
        for slot in &mut rp_proj[off + col_start8..off + col_end8] {
            slot.mv = Mv::INVALID;
        }
    }

    for n in 0..plan.n_mfmvs.min(3) {
        let ref2cur = plan.mfmv_ref2cur[n];
        if ref2cur == INVALID_REF2CUR {
            continue;
        }
        let ref_idx = usize::from(plan.mfmv_ref[n]);
        let Some(r) = refs[ref_idx] else {
            continue;
        };
        let fracs = precomp_frac_fast(i32::from(ref2cur));
        // `mfmv_ref2ref[n][b_ref - 1]` bayt tablosunda (dizin `b_ref`, 0 = yok; 8+ hep 0).
        let mut r2r_tablo = [0u8; 256];
        for (i, &v) in plan.mfmv_ref2ref[n].iter().enumerate() {
            r2r_tablo[i + 1] = v;
        }
        let bag = SatirBaglam {
            fracs: &fracs,
            r2r_tablo: &r2r_tablo,
            ref_sign: (ref_idx as i64) - 4,
            base,
            stride,
            col_start8,
            col_end8,
        };

        for y in row_start8..row_end8 {
            let y_sb_align = y & !7;
            let y_proj_start = y_sb_align.max(row_start8) as i32;
            let y_proj_end = (y_sb_align + 8).min(row_end8) as i32;
            let r_row = &r[y * stride + col_start8i..y * stride + col_end8i];
            proje_satir(
                &bag,
                rp_proj,
                r_row,
                col_start8i,
                y as i32,
                y_proj_start,
                y_proj_end,
            );
        }
    }
}

/// Bir `n` (mfmv referansı) için satır-dışı değişmezler.
struct SatirBaglam<'a> {
    fracs: &'a [__m128i; 32],
    r2r_tablo: &'a [u8; 256],
    ref_sign: i64,
    base: usize,
    stride: usize,
    col_start8: usize,
    col_end8: usize,
}

/// Bir kaynak satırındaki (`src`, mutlak sütun `x0`'dan başlayan) hücreleri
/// projekte eder (`src/x86/refmvs.asm:476-568`, `.xloop`/`.write_loop`).
///
/// Hücre döngüsü ayrı işlevdedir: değişmezler yazmaçta kalır (satır içi
/// `load_tmvs_sse41_giris` gövdesinde her hücrede ~8 yığın yükleme/saklama
/// vardı). `ref` ve `r2r` sınaması tek sözcük kaydırmasıyla yapılır.
#[target_feature(enable = "sse4.1")]
#[inline(never)]
fn proje_satir(
    c: &SatirBaglam<'_>,
    rp_proj: &mut [TemporalBlock],
    src: &[TemporalBlock],
    x0: usize,
    y: i32,
    y_proj_start: i32,
    y_proj_end: i32,
) {
    let m2 = _mm_set_epi64x(0, c.ref_sign);
    let m3 = _mm_set_epi64x(8192, 8192);
    let r2r_tablo = c.r2r_tablo;
    let mut i = 0usize;
    loop {
        // Kullanılabilir (`ref` 1..=7 ve `ref2ref != 0`) ilk hücreye atla: dilim
        // yineleyicisi tek işaretçi/sonu karşılaştırmasıyla ilerler (dört ayrı
        // indüksiyon değişkeni ve sınır denetimi yok). Sonuçta yalnız `i` canlıdır.
        let Some(p) = src[i..]
            .iter()
            .position(|t| r2r_tablo[usize::from(t.ref_)] != 0)
        else {
            return;
        };
        i += p;
        let r2r = r2r_tablo[usize::from(src[i].ref_)];
        let rb = src[i];
        let b_mv = rb.mv;
        // `src/x86/refmvs.asm:504-520`:
        // `pmovsxwq m0, [rbq]` + `pmuldq m0, m1` + `(xy + (xy >> 31) + 8192) >> 14`
        // + `packssdw` (±0x3fff doğal `i16` doygunluğu, `>> 6` sonrası özdeş)
        // + `pabsd` + `psrld 6` + `packuswb` + `pxor m0, m2` + `psignd m1, m0`.
        let m0_in = _mm_set_epi64x(i64::from(b_mv.x), i64::from(b_mv.y));
        let prod = _mm_mul_epi32(m0_in, c.fracs[usize::from(r2r) & 31]);
        let sign_hi = _mm_shuffle_epi32::<0xF5>(prod);
        let sum = _mm_add_epi32(_mm_add_epi32(prod, m3), sign_hi);
        let mut m0 = _mm_srai_epi32::<14>(sum);
        let mut m1 = _mm_abs_epi32(m0);
        m0 = _mm_packs_epi32(m0, m0);
        m1 = _mm_srli_epi32::<6>(m1);
        m1 = _mm_packus_epi16(m1, m1);
        m0 = _mm_xor_si128(m0, m2);
        m1 = _mm_sign_epi32(m1, m0);
        let mvxy = _mm_cvtsi128_si64(m1);
        let off_y = mvxy as i32;
        let off_x = (mvxy >> 32) as i32;
        let pos_y = y.wrapping_add(off_y);

        // Aynı (mv, ref) koşusu: `mv` 32 bit, `ref` 8 bit karşılaştırılır.
        let run = 1 + src[i + 1..]
            .iter()
            .take_while(|t| t.mv == b_mv && t.ref_ == rb.ref_)
            .count();

        if pos_y >= y_proj_start && pos_y < y_proj_end {
            let pos = c.base + ((pos_y as usize) & 15) * c.stride;
            let xx = x0 + i;
            let pos_x0 = (xx as i32).wrapping_add(off_x);
            let tmpl = TemporalBlock {
                mv: b_mv,
                ref_: r2r,
            };
            // Sık yol: koşunun bütün hedef sütunları pencere içinde. Pencere
            // (`x_proj_start/end`, `refmvs.asm:.write_loop_entry`) hücrenin 8 sütunluk
            // bloğuyla tek yönlü artar; ilk hücrenin `hi`'si ve son hücrenin `lo`'su
            // ikisini de sağlıyorsa aradaki bütün hücreler de sağlar.
            let hi_ilk = ((xx & !7) + 16).min(c.col_end8) as i32;
            let lo_son = ((xx + run - 1) & !7).saturating_sub(8).max(c.col_start8) as i32;
            if pos_x0 >= lo_son && pos_x0 + run as i32 <= hi_ilk {
                let bas = pos + pos_x0 as usize;
                // Koşular kısadır (ccvb: ortalama ~3,8 hücre): 6 baytlık kayıt için
                // açılmış kopya döngüsünün `n / 6` kalan hesabı (`mul` + 7 komut)
                // giriş yükünü kısa koşularda sabit saklamalarla atlar.
                let dst = &mut rp_proj[bas..bas + run];
                match dst {
                    [a] => *a = tmpl,
                    [a, b] => {
                        *a = tmpl;
                        *b = tmpl;
                    }
                    [a, b, c] => {
                        *a = tmpl;
                        *b = tmpl;
                        *c = tmpl;
                    }
                    [a, b, c, d, rest @ ..] => {
                        *a = tmpl;
                        *b = tmpl;
                        *c = tmpl;
                        *d = tmpl;
                        for hucre in rest {
                            *hucre = tmpl;
                        }
                    }
                    [] => {}
                }
            } else {
                for k in 0..run {
                    let xk = xx + k;
                    let sb = xk & !7;
                    let px = pos_x0 + (k as i32);
                    let lo = sb.saturating_sub(8).max(c.col_start8) as i32;
                    let hi = (sb + 16).min(c.col_end8) as i32;
                    if px >= lo && px < hi {
                        rp_proj[pos + (px as usize)] = tmpl;
                    }
                }
            }
        }
        i += run;
    }
}
