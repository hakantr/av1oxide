//! Kısa dilim doldurma ve kopyalama: `memset`/`memcpy` kütüphane çağrısına düşmeden.
//!
//! Çalışma zamanı uzunluklu `fill`/`copy_from_slice`, uzunluk küçük olsa bile
//! bir libc çağrısına (çağrı + adres sınıfı dağıtımı, ~20 komut) dönüşür. Sıcak
//! yollarda 1–128 elemanlık dilimler bu çağrıların toplamını milyonlara
//! çıkarıyordu (dav1d'nin `memset_wN` ailesi / satır içi taşıması karşılığı).
//! Burada uzunluk sınıfına göre sabit genişlikli, **uçları örtüşen** iki
//! taşıma/saklama yapılır; derleyici bunları doğrudan yazmaç taşımasına çevirir.
//! Güvenli Rust: yalnız sabit uzunluklu dilim kopyaları.

#![forbid(unsafe_code)]

/// `dst`'nin tamamını `val` ile doldurur (kısa dilimler için `memset` çağrısız).
#[inline(always)]
pub(crate) fn fill_kisa<T: Copy>(dst: &mut [T], val: T) {
    let n = dst.len();
    match n {
        0 => {}
        1 => dst[0] = val,
        2..=3 => {
            dst[0] = val;
            dst[1] = val;
            dst[n - 1] = val;
        }
        4..=7 => {
            dst[..4].copy_from_slice(&[val; 4]);
            dst[n - 4..].copy_from_slice(&[val; 4]);
        }
        8..=15 => {
            dst[..8].copy_from_slice(&[val; 8]);
            dst[n - 8..].copy_from_slice(&[val; 8]);
        }
        16..=31 => {
            dst[..16].copy_from_slice(&[val; 16]);
            dst[n - 16..].copy_from_slice(&[val; 16]);
        }
        32..=63 => {
            dst[..32].copy_from_slice(&[val; 32]);
            dst[n - 32..].copy_from_slice(&[val; 32]);
        }
        _ => dst.fill(val),
    }
}

/// `dst.copy_from_slice(src)` (uzunluklar eşit olmalı; değilse panik) — 128 bayta
/// kadar `memcpy` çağrısız.
#[cfg(any(test, target_arch = "x86_64"))]
#[inline(always)]
pub(crate) fn kopya_kisa(dst: &mut [u8], src: &[u8]) {
    let n = dst.len();
    assert_eq!(n, src.len(), "kopya_kisa: uzunluk uyuşmazlığı");
    match n {
        0 => {}
        1 => dst[0] = src[0],
        2..=3 => {
            dst[..2].copy_from_slice(&src[..2]);
            dst[n - 2..].copy_from_slice(&src[n - 2..]);
        }
        4..=7 => {
            dst[..4].copy_from_slice(&src[..4]);
            dst[n - 4..].copy_from_slice(&src[n - 4..]);
        }
        8..=15 => {
            dst[..8].copy_from_slice(&src[..8]);
            dst[n - 8..].copy_from_slice(&src[n - 8..]);
        }
        16..=31 => {
            dst[..16].copy_from_slice(&src[..16]);
            dst[n - 16..].copy_from_slice(&src[n - 16..]);
        }
        32..=63 => {
            dst[..32].copy_from_slice(&src[..32]);
            dst[n - 32..].copy_from_slice(&src[n - 32..]);
        }
        64..=128 => {
            dst[..64].copy_from_slice(&src[..64]);
            dst[n - 64..].copy_from_slice(&src[n - 64..]);
        }
        _ => dst.copy_from_slice(src),
    }
}

/// `dst`'yi sıfırlar; 1152 bayta kadar `memset` çağrısız (üstü `fill`).
///
/// 64 baytlık sabit bloklar baştan ve sondan (`2 * H` blok, uçlar örtüşerek
/// kapanır); LLVM'in sayma-döngüsü `memset` tanıması bu biçimi yakalamaz.
#[inline(always)]
pub(crate) fn sifirla_u8(dst: &mut [u8]) {
    fn uclu<const H: usize>(dst: &mut [u8]) {
        let n = dst.len();
        for i in 0..H {
            dst[i * 64..i * 64 + 64].copy_from_slice(&[0u8; 64]);
            dst[n - 64 * (i + 1)..n - 64 * i].copy_from_slice(&[0u8; 64]);
        }
    }
    let n = dst.len();
    match n {
        0..=63 => fill_kisa(dst, 0),
        64..=127 => uclu::<1>(dst),
        128..=255 => uclu::<2>(dst),
        256..=511 => uclu::<4>(dst),
        512..=1023 => uclu::<8>(dst),
        1024..=1152 => uclu::<9>(dst),
        _ => dst.fill(0),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fill_kisa_her_uzunlukta_fill_ile_ayni() {
        for n in 0..=200usize {
            for off in [0usize, 3] {
                let mut a = alloc::vec![0xA5u8; n + off + 5];
                let mut b = a.clone();
                fill_kisa(&mut a[off..off + n], 0x3C);
                b[off..off + n].fill(0x3C);
                assert_eq!(a, b, "n={n} off={off}");
            }
        }
        let mut a = alloc::vec![7u32; 70];
        let mut b = a.clone();
        for n in 0..=70usize {
            fill_kisa(&mut a[..n], 0xDEAD_BEEF);
            b[..n].fill(0xDEAD_BEEF);
            assert_eq!(a, b, "u32 n={n}");
        }
    }

    #[test]
    fn sifirla_u8_her_uzunlukta_fill_ile_ayni() {
        for n in 0..=1300usize {
            let mut a = alloc::vec![0xA5u8; n + 8];
            let mut b = a.clone();
            sifirla_u8(&mut a[4..4 + n]);
            b[4..4 + n].fill(0);
            assert_eq!(a, b, "n={n}");
        }
    }

    #[test]
    fn kopya_kisa_her_uzunlukta_copy_from_slice_ile_ayni() {
        let src: alloc::vec::Vec<u8> = (0..310u32).map(|i| (i * 37 + 11) as u8).collect();
        for n in 0..=300usize {
            let mut a = alloc::vec![0u8; n + 6];
            let mut b = a.clone();
            kopya_kisa(&mut a[3..3 + n], &src[1..1 + n]);
            b[3..3 + n].copy_from_slice(&src[1..1 + n]);
            assert_eq!(a, b, "n={n}");
        }
    }

    #[test]
    #[should_panic(expected = "uzunluk uyuşmazlığı")]
    fn kopya_kisa_uzunluk_uyusmazliginda_panik() {
        let mut d = [0u8; 4];
        kopya_kisa(&mut d, &[1, 2, 3]);
    }
}
