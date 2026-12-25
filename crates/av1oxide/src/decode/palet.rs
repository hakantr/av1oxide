//! Palet indekslerinin dalga cephesi çözümü (dav1d `decode.c:353-443`, `order_palette` ve
//! `read_pal_indices`).
//!
//! Her konumun CDF bağlamı ve renk sırası üst, sol ve sol-üst komşudan çıkar. Üçü bir köşegen
//! önce ya da iki köşegen önce çözüldüğünden, satır başına son iki renk tutmak yeter: komşular
//! palet tamponundan okunmaz, bağlam ve sıra tek tablo okumasıdır ([`SIRA`]).

#![forbid(unsafe_code)]

use crate::entropy::msac::MsacContext;

/// Satır durumunda (`son renk | önceki renk << 6`) "sol komşu yok" değeri. Yazılan durumda
/// önceki renk yerine geçince [`UST_YOK`] biti olur (`8 << 6`): ilk sütunun altındaki konum da
/// kenar sayılır.
const SOL_YOK: u16 = 8;
/// Üst satır durumunda "üst komşu yok" biti; [`SIRA`]'nın kenar yarısını seçer.
const UST_YOK: u16 = SOL_YOK << 6;

/// Komşu renklerden CDF bağlamı ve renk sırası: `k`'inci sıralı renk `3k`. bitte, bağlam 24. bitte.
///
/// Dizin `üst | sol << 3 | sol_üst << 6`. İkinci yarı ([`UST_YOK`]) tek komşulu konumlardır: üst
/// satırda renk `sol` alanında, ilk sütunda (`SOL_YOK << 3` biti açık) `üst` alanındadır.
/// Sıra hep 8 renge tamamlanır; `n` renkli palet yalnız ilk `n` sırayı kullanır ve kalan renkler
/// artan sırada olduğundan bu ilk `n` renk paletin kendisidir.
pub(super) static SIRA: [u32; 1024] = {
    const fn satir(bas: &[usize], baglam: u32) -> u32 {
        let (mut v, mut n, mut gorulen) = (baglam << 24, 0u32, 0u32);
        while (n as usize) < bas.len() {
            v |= (bas[n as usize] as u32) << (3 * n);
            gorulen |= 1 << bas[n as usize];
            n += 1;
        }
        let mut renk = 0u32;
        while renk < 8 {
            if gorulen & (1 << renk) == 0 {
                v |= renk << (3 * n);
                n += 1;
            }
            renk += 1;
        }
        v
    }
    let mut t = [0u32; 1024];
    let mut i = 0usize;
    while i < 1024 {
        let (ust, sol, sol_ust) = (i & 7, (i >> 3) & 7, (i >> 6) & 7);
        t[i] = if i >= UST_YOK as usize {
            satir(&[if sol_ust & 1 == 0 { sol } else { ust }], 0)
        } else if ust == sol && ust == sol_ust {
            satir(&[ust], 4)
        } else if ust == sol {
            satir(&[ust, sol_ust], 3)
        } else if ust == sol_ust {
            satir(&[sol_ust, sol], 2)
        } else if sol == sol_ust {
            satir(&[sol_ust, ust], 2)
        } else if ust < sol {
            satir(&[ust, sol, sol_ust], 1)
        } else {
            satir(&[sol, ust, sol_ust], 1)
        };
        i += 1;
    }
    t
};

/// `w × h` palet tamponunu (ilk renk `pal[0]` çözülmüş) köşegen köşegen doldurur. `coz`, konumun
/// CDF bağlamını (`0..=4`) alır ve sıradaki simgeyi (`0..8`) verir.
#[inline(always)]
pub(crate) fn dalga_gez(
    pal: &mut [u8],
    w: usize,
    h: usize,
    stride: usize,
    mut coz: impl FnMut(usize) -> usize,
) {
    debug_assert!((1..=64).contains(&w) && (1..=64).contains(&h) && stride >= w);
    let mut satirlar = [SOL_YOK; 64];
    satirlar[0] = UST_YOK | u16::from(pal[0] & 7);
    for i in 1..w + h - 1 {
        let mut r = i.saturating_sub(w - 1);
        let son = i.min(h - 1);
        let mut at = i - r + r * stride;
        let mut ust = if r == 0 {
            UST_YOK
        } else {
            satirlar[(r - 1) & 63]
        };
        loop {
            // Bu satırın son rengi soldaki, önceki satırınki üstteki komşudur; okunan eski durum
            // bir sonraki satırın üst ve sol-üst komşusudur.
            let eski = satirlar[r & 63];
            let sol = eski & 15;
            let sira = SIRA[usize::from(ust | (sol << 3)) & 1023];
            let val = coz((sira >> 24) as usize);
            let renk = (sira >> (3 * (val & 7))) & 7;
            satirlar[r & 63] = renk as u16 | (sol << 6);
            pal[at] = renk as u8;
            if r == son {
                break;
            }
            ust = eski;
            r += 1;
            at += stride - 1;
        }
    }
}

/// `pal_sz` renkli (`2..=8`) paletin indekslerini çözer; `cells` bağlam 0'ın CDF satırından başlar
/// (bağlam başına 8 hücre).
pub(crate) fn indeksleri_coz(
    msac: &mut MsacContext<'_>,
    cells: &mut [u16],
    pal: &mut [u8],
    pal_sz: usize,
    w: usize,
    h: usize,
    stride: usize,
) {
    let cdf = cells.as_chunks_mut::<8>().0;
    if pal_sz == 2 {
        // İki renkte simge tek bittir (dav1d `decode.c:390-425`); bağlam 1 (üç ayrı renk) çıkmaz.
        dalga_gez(pal, w, h, stride, |c| {
            msac.decode_bool_adapt(&mut cdf[c][..]) as usize
        });
    } else if msac.pal_dalga(cdf, pal, pal_sz, w, h, stride) {
        // AVX2 ve SSE2: dalga cephesinin tamamı tek çekirdekte, msac durumu yazmaçta.
    } else if pal_sz <= 4 {
        dalga_gez(pal, w, h, stride, |c| {
            msac.decode_symbol_adapt4(&mut cdf[c][..], pal_sz - 1)
        });
    } else {
        dalga_gez(pal, w, h, stride, |c| {
            msac.decode_symbol_adapt8(&mut cdf[c][..], pal_sz - 1)
        });
    }
}
