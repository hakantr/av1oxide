//! Skaler `pal_idx_finish` çekirdeği — S2b.2.
//!
//! dav1d `src/pal.c:37-57` ile aynı paketleme ve dolgu. Sözleşme ve kaynak
//! eşlemesi [`crate::dsp::pal`] belgesindedir.
//!
//! ## Yuvarlama / aritmetik
//!
//! Yuvarlama yoktur: paketleme `src[2x] | (src[2x+1] << 4)`, görünmez kenar
//! dolgusu `src[w-1] * 0x11` (aynı nibble iki yarıda) ve son satırın kopyasıdır
//! (`src/pal.c:46-55`). Tüm değerler `u8`; taşma yoktur.
//!
//! ## Bellek sözleşmesi
//!
//! `dst`, `(bw/2)·bh` baytın **tamamına** yazılır (görünür bölge + sağ/alt
//! görünmez kenar). `src` `bw·bh` bayttır; yalnız görünür `w·h` bölgesi ve
//! dolgu için `src[w-1]` okunur. Hizalama varsayımı yoktur.

#![forbid(unsafe_code)]

/// `pal_idx_finish` skaler çekirdeği (dav1d `pal_idx_finish_c`).
///
/// # Panikler
///
/// Blok boyutları 4..=64 içinde ikinin kuvveti, görünür boyutlar blok içinde
/// dördün katı olmalıdır. Geçersiz boyutlar veya kısa dilimler panik üretir.
pub fn pal_idx_finish(dst: &mut [u8], src: &[u8], bw: usize, bh: usize, w: usize, h: usize) {
    assert!(
        (4..=64).contains(&bw) && bw.is_power_of_two(),
        "pal_idx_finish bw 4..=64 ve 2'nin kuvveti olmalı: {bw}"
    );
    assert!(
        (4..=64).contains(&bh) && bh.is_power_of_two(),
        "pal_idx_finish bh 4..=64 ve 2'nin kuvveti olmalı: {bh}"
    );
    assert!(
        w >= 4 && w <= bw && w.is_multiple_of(4),
        "pal_idx_finish w 4..=bw ve 4'ün katı olmalı: {w}"
    );
    assert!(
        h >= 4 && h <= bh && h.is_multiple_of(4),
        "pal_idx_finish h 4..=bh ve 4'ün katı olmalı: {h}"
    );
    assert!(
        src.len() >= bw * bh,
        "pal_idx_finish src dilimi kısa: {} < {}",
        src.len(),
        bw * bh
    );
    let dst_width = w / 2;
    let dst_bw = bw / 2;
    assert!(
        dst.len() >= dst_bw * bh,
        "pal_idx_finish dst dilimi kısa: {} < {}",
        dst.len(),
        dst_bw * bh
    );

    let (visible_rows, bottom_rows) = dst[..dst_bw * bh].split_at_mut(dst_bw * h);
    if dst_width == dst_bw {
        let (groups, dst_tail) = visible_rows.as_chunks_mut::<16>();
        let (indices, src_tail) = src[..bw * h].as_chunks::<32>();
        for (out, input) in groups.iter_mut().zip(indices) {
            let pairs = input.as_chunks::<2>().0;
            // Sabit sayıda çift derleyicinin bu döngüyü vektörlemesini sağlar.
            *out = core::array::from_fn(|i| pairs[i][0] | (pairs[i][1] << 4));
        }
        pack_indices(dst_tail, src_tail);
    } else {
        for (src_row, dst_row) in src[..bw * h]
            .chunks_exact(bw)
            .zip(visible_rows.chunks_exact_mut(dst_bw))
        {
            let (packed, right) = dst_row.split_at_mut(dst_width);
            pack_indices(packed, &src_row[..w]);
            // C ile aynı u8 daraltması, çağıranın verdiği her indeks için korunur.
            right.fill(src_row[w - 1].wrapping_mul(0x11));
        }
    }

    let last_row = &visible_rows[(h - 1) * dst_bw..];
    for dst_row in bottom_rows.chunks_exact_mut(dst_bw) {
        dst_row.copy_from_slice(last_row);
    }
}

#[inline]
fn pack_indices(dst: &mut [u8], src: &[u8]) {
    let (wide_groups, dst) = dst.as_chunks_mut::<16>();
    let (wide_indices, src) = src.as_chunks::<32>();
    for (out, input) in wide_groups.iter_mut().zip(wide_indices) {
        let pairs = input.as_chunks::<2>().0;
        *out = core::array::from_fn(|i| pairs[i][0] | (pairs[i][1] << 4));
    }
    let (groups, tail) = dst.as_chunks_mut::<4>();
    let (indices, remaining) = src.as_chunks::<8>();
    for (out, input) in groups.iter_mut().zip(indices) {
        let word = u64::from_le_bytes(*input);
        // Her 16 bitlik çiftin alt baytında paketlenmiş iki indeksi oluştur.
        let pairs = (word & 0x00ff_00ff_00ff_00ff) | ((word >> 4) & 0x00f0_00f0_00f0_00f0);
        let packed = (pairs | (pairs >> 8)) & 0x0000_ffff_0000_ffff;
        *out = ((packed | (packed >> 16)) as u32).to_le_bytes();
    }
    for (byte, &[lo, hi]) in tail.iter_mut().zip(remaining.as_chunks::<2>().0) {
        *byte = lo | (hi << 4);
    }
}

#[cfg(test)]
mod tests {
    use super::pal_idx_finish;

    #[test]
    fn gorunur_bolge_paketlenir() {
        let mut src = [0u8; 16];
        for (index, value) in src.iter_mut().enumerate() {
            *value = (index % 8) as u8;
        }
        let mut dst = [0u8; 8];
        pal_idx_finish(&mut dst, &src, 4, 4, 4, 4);
        assert_eq!(dst[0], 0x10);
        assert_eq!(dst[1], 0x32);
        assert_eq!(dst[2], 0x54);
        assert_eq!(dst[3], 0x76);
    }

    #[test]
    fn gorunmez_kenar_doldurulur() {
        let mut src = [0u8; 16 * 16];
        for (index, value) in src.iter_mut().enumerate() {
            *value = ((index / 16 + index % 16) % 8) as u8;
        }
        let mut dst = [0u8; 8 * 16];
        pal_idx_finish(&mut dst, &src, 16, 16, 8, 8);
        // Görünür bölge 4 bayt; sağdaki 4 bayt o satırın son görünür
        // indeksinin (`src[y*16 + 7]`) 0x11 katıdır.
        for y in 0..8 {
            let last = src[y * 16 + 7];
            for x in 4..8 {
                assert_eq!(dst[y * 8 + x], last * 0x11, "y={y} x={x}");
            }
        }
        // Alt satırlar son görünür satırın kopyası.
        for y in 8..16 {
            for x in 0..8 {
                assert_eq!(dst[y * 8 + x], dst[7 * 8 + x]);
            }
        }
    }

    #[test]
    fn tum_bloklarda_cift_paketlemesi_ve_dolgu() {
        let src: [u8; 64 * 64] = core::array::from_fn(|i| ((i * 37) ^ (i >> 5)) as u8);
        let mut dst = [0u8; 64 * 64 / 2];
        for bw in [4, 8, 16, 32, 64] {
            for bh in [4, 8, 16, 32, 64] {
                for w in (4..=bw).step_by(4) {
                    for h in [4, bh] {
                        pal_idx_finish(&mut dst, &src, bw, bh, w, h);
                        for (y, row) in dst[..bw * bh / 2].chunks_exact(bw / 2).enumerate() {
                            let src_row = &src[y.min(h - 1) * bw..];
                            for (x, &packed) in row.iter().enumerate() {
                                let expected = if x < w / 2 {
                                    src_row[2 * x] | (src_row[2 * x + 1] << 4)
                                } else {
                                    src_row[w - 1].wrapping_mul(0x11)
                                };
                                assert_eq!(packed, expected, "{bw}x{bh}/{w}x{h} ({x}, {y})");
                            }
                        }
                    }
                }
            }
        }
    }
}
