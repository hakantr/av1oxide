//! İki tam piksel kaynağın doğrudan ortalaması (bileşik `avg`, iki MV de kesirsiz).
//!
//! `prep` kesirsiz blokta `(p << ib) − yanlılık`, `avg` ise `(a + b + (1 << ib) + 2 · yanlılık) >>
//! (ib + 1)` hesaplar (`ib`: 8 ve 10 bpc'de 4, 12 bpc'de 2; yanlılık 8 bpc'de 0, 10/12 bpc'de 8192;
//! dav1d `mc_tmpl.c` `prep_c` / `avg_c`). Yerine konunca `(((p + q) << ib) + (1 << ib)) >> (ib + 1)
//! = (p + q + 1) >> 1` kalır; pikseller aralıkta olduğundan kırpma da etkisizdir. Ara tamponlar
//! (iki `prep` ve bir okuma geçişi) böylece gereksizdir.

#![forbid(unsafe_code)]

/// `h` satır × `n` bayt: `dst = (a + b + 1) >> 1`. `OGE` öğe boyu (1: 8 bpc, 2: 10/12 bpc, küçük
/// uçlu). Kaynaklar `(dilim, satır adımı)`. `n` 4'ün 2 katlarıdır (4..=256).
///
/// # Panics
///
/// `n` desteklenmiyorsa ya da bir satır dilimin dışına taşıyorsa.
#[inline(always)]
pub(crate) fn ortala<const OGE: usize>(
    dst: &mut [u8],
    ds: usize,
    a: (&[u8], usize),
    b: (&[u8], usize),
    n: usize,
    h: usize,
) {
    match n {
        4 => satirlar::<OGE, 4>(dst, ds, a, b, h),
        8 => satirlar::<OGE, 8>(dst, ds, a, b, h),
        16 => satirlar::<OGE, 16>(dst, ds, a, b, h),
        32 => satirlar::<OGE, 32>(dst, ds, a, b, h),
        64 => satirlar::<OGE, 64>(dst, ds, a, b, h),
        128 => satirlar::<OGE, 128>(dst, ds, a, b, h),
        256 => satirlar::<OGE, 256>(dst, ds, a, b, h),
        _ => unreachable!("ortala: satır boyu"),
    }
}

#[inline(always)]
fn satirlar<const OGE: usize, const N: usize>(
    dst: &mut [u8],
    ds: usize,
    (a, sa): (&[u8], usize),
    (b, sb): (&[u8], usize),
    h: usize,
) {
    for y in 0..h {
        let a: &[u8; N] = a[y * sa..].first_chunk().expect("ortala: kaynak satırı");
        let b: &[u8; N] = b[y * sb..].first_chunk().expect("ortala: kaynak satırı");
        let d: &mut [u8; N] = dst[y * ds..]
            .first_chunk_mut()
            .expect("ortala: hedef satırı");
        if N < 16 {
            dar::<OGE, N>(d, a, b);
        } else {
            let (a, b) = (a.as_chunks::<16>().0, b.as_chunks::<16>().0);
            for ((d, &a), &b) in d.as_chunks_mut::<16>().0.iter_mut().zip(a).zip(b) {
                *d = parca::<OGE>(a, b);
            }
        }
    }
}

/// 4 ya da 8 baytlık satır, tek tamsayıda.
#[inline(always)]
fn dar<const OGE: usize, const N: usize>(d: &mut [u8; N], a: &[u8; N], b: &[u8; N]) {
    if N == 4 {
        let (a, b) = (a.as_chunks::<4>().0, b.as_chunks::<4>().0);
        for ((d, &a), &b) in d.as_chunks_mut::<4>().0.iter_mut().zip(a).zip(b) {
            let (a, b) = (u32::from_le_bytes(a), u32::from_le_bytes(b));
            *d = (tek_kelime::<OGE>(a.into(), b.into()) as u32).to_le_bytes();
        }
    } else {
        let (a, b) = (a.as_chunks::<8>().0, b.as_chunks::<8>().0);
        for ((d, &a), &b) in d.as_chunks_mut::<8>().0.iter_mut().zip(a).zip(b) {
            *d = tek_kelime::<OGE>(u64::from_le_bytes(a), u64::from_le_bytes(b)).to_le_bytes();
        }
    }
}

/// Öğe başına `(a + b + 1) >> 1 = (a | b) − ((a ^ b) >> 1)`. Maske, kaydırmada komşu öğeye düşecek
/// biti siler; fark hiçbir öğede eksiye inmediğinden ödünç de taşmaz.
#[inline(always)]
const fn tek_kelime<const OGE: usize>(a: u64, b: u64) -> u64 {
    let maske = if OGE == 1 {
        0xFEFE_FEFE_FEFE_FEFE
    } else {
        0xFFFE_FFFE_FFFE_FFFE
    };
    (a | b) - (((a ^ b) & maske) >> 1)
}

/// 16 baytın ortalaması. Girdi ve çıktı değerle geçer: hedefin kaynaklarla çakışmadığı böylece
/// derleyiciye de açıktır (başvuruyla yazıldığında döngü bayt bayt derleniyordu).
#[inline(always)]
fn parca<const OGE: usize>(a: [u8; 16], b: [u8; 16]) -> [u8; 16] {
    let mut r = [0u8; 16];
    if OGE == 1 {
        for ((r, a), b) in r.iter_mut().zip(a).zip(b) {
            *r = ((u16::from(a) + u16::from(b) + 1) >> 1) as u8;
        }
    } else {
        let (a, b) = (a.as_chunks::<2>().0, b.as_chunks::<2>().0);
        for ((r, &a), &b) in r.as_chunks_mut::<2>().0.iter_mut().zip(a).zip(b) {
            let t = u32::from(u16::from_le_bytes(a)) + u32::from(u16::from_le_bytes(b)) + 1;
            *r = ((t >> 1) as u16).to_le_bytes();
        }
    }
    r
}

#[cfg(test)]
mod testler {
    use super::ortala;
    use crate::dsp::mc::{MC_KUYRUK, McDsp};
    use crate::frame::BitDepth;
    use alloc::{vec, vec::Vec};

    const NOBETCI: u8 = 0xA5;

    fn rasgele(s: &mut u64) -> u64 {
        *s ^= *s << 13;
        *s ^= *s >> 7;
        *s ^= *s << 17;
        *s >> 11
    }

    /// `prep` sözleşmesindeki (−3, −3) dolgulu kaynak; pikseller rasgele, uç ya da sabit.
    fn kaynak(s: &mut u64, oge: usize, max: u16, ss: usize, w: usize, h: usize) -> Vec<u8> {
        let n = ((h + 6) * ss + (w + 7) * oge + MC_KUYRUK).next_multiple_of(2);
        let desen = rasgele(s) % 4;
        let mut v = vec![0u8; n];
        for p in v.chunks_exact_mut(oge) {
            let r = rasgele(s);
            let x = match desen {
                0 => max,
                1 => max * u16::from(r & 1 != 0),
                _ => (r % (u64::from(max) + 1)) as u16,
            };
            p.copy_from_slice(&x.to_le_bytes()[..oge]);
        }
        v
    }

    fn sina<const OGE: usize>(sk: &McDsp, bd: BitDepth, max: u16) -> usize {
        let mut s = 0x9e37_79b9_7f4a_7c15 ^ u64::from(max);
        let mut sayi = 0;
        for w in [4usize, 8, 16, 32, 64, 128] {
            for h in [2usize, 4, 6, 8, 16, 34, 64, 128] {
                for tur in 0..6 {
                    let n = w * OGE;
                    let (s1, s2) = (
                        n + 7 * OGE + [0, 2, 64][tur % 3],
                        n + 7 * OGE + [130, 0][tur % 2],
                    );
                    let ds = n + [0, 2, 32][(tur + 1) % 3];
                    let a = kaynak(&mut s, OGE, max, s1, w, h);
                    let b = kaynak(&mut s, OGE, max, s2, w, h);
                    let (mut t1, mut t2) = (vec![0i16; w * h], vec![0i16; w * h]);
                    (sk.mct[0])(&mut t1, &a, s1, w, h, 0, 0, bd, max);
                    (sk.mct[0])(&mut t2, &b, s2, w, h, 0, 0, bd, max);
                    let boy = (h - 1) * ds + n;
                    let mut beklenen = vec![NOBETCI; boy + 16];
                    (sk.avg)(&mut beklenen[..boy], ds, &t1, &t2, w, h, bd, max);
                    let (oa, ob) = (3 * s1 + 3 * OGE, 3 * s2 + 3 * OGE);
                    // Kaynak dilimleri bloğun son baytında biter: fazlası okunursa panik olur.
                    let ka = (&a[oa..oa + (h - 1) * s1 + n], s1);
                    let kb = (&b[ob..ob + (h - 1) * s2 + n], s2);
                    let mut d = vec![NOBETCI; boy + 16];
                    ortala::<OGE>(&mut d[..boy], ds, ka, kb, n, h);
                    assert!(d == beklenen, "ortak {w}x{h} oge={OGE} max={max} tur={tur}");
                    #[cfg(target_arch = "x86_64")]
                    if let Some(t) = crate::dsp::DspDispatch::select(crate::cpu::CpuFlags::detect())
                        .avx512icl_token()
                    {
                        let mut d = vec![NOBETCI; boy + 16];
                        crate::dsp::x86::mc_avx512::ortala_dogrudan::<OGE>(
                            t,
                            &mut d[..boy],
                            ds,
                            ka,
                            kb,
                            n,
                            h,
                        );
                        assert!(d == beklenen, "icl {w}x{h} oge={OGE} max={max} tur={tur}");
                    }
                    sayi += 1;
                }
            }
        }
        sayi
    }

    /// Doğrudan ortalama, kesirsiz `prep` + `avg` ile bit düzeyinde aynıdır (8, 10 ve 12 bpc).
    #[test]
    fn mc_ortalama_prep_avg_ile_bit_ayni() {
        assert_eq!(sina::<1>(&McDsp::scalar::<8>(), BitDepth::Eight, 255), 288);
        assert_eq!(sina::<2>(&McDsp::scalar::<10>(), BitDepth::Ten, 1023), 288);
        assert_eq!(
            sina::<2>(&McDsp::scalar::<12>(), BitDepth::Twelve, 4095),
            288
        );
    }
}
