//! dav1d bit maskeli (`Av1Filter`) giriş yolu, aarch64 NEON: `LoopFilterDsp::run`.
//!
//! Rastgele sınıf ızgaralarından hem bayt maskesi (skaler çekirdek, referans) hem bit
//! maskesi (`LfMask`) kurulur; `skaler` ve `neon` tablolarında bit maskeli giriş
//! (`neon`'da yerel `bits` girişi kurulu olmalı) ve bayt maskeli NEON çekirdeği, bayt
//! maskeli skaler çekirdekle **bit düzeyinde aynı** pikselleri üretmelidir. 8/10/12 bpc,
//! luma ve kroma (4:2:0, 4:2:2, 4:4:4), sütun/satır kenarları, SB satırı benzeri
//! (`y0`, `count`) pencereleri ve şerit yeniden tabanlaması (`LfMask::tabanli`).

#![cfg_attr(
    not(target_arch = "aarch64"),
    allow(unused_imports, dead_code, unused_variables, unused_mut)
)]
#![forbid(unsafe_code)]
#![allow(clippy::needless_range_loop, clippy::too_many_arguments)]

use av1oxide::cpu::CpuFlags;
use av1oxide::dsp::DspDispatch;
use av1oxide::dsp::lf::{
    Av1Filter, LfMask, LimLut, LoopFilterDsp, calc_eih, lf_skaler_devir_sayisi,
};
use av1oxide::frame::BitDepth;

struct Rng(u64);

impl Rng {
    fn u64(&mut self) -> u64 {
        let mut s = self.0;
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        self.0 = s;
        s.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    fn aralik(&mut self, n: u64) -> u64 {
        (self.u64() >> 33) % n
    }
}

/// Sınıf ızgaralarından (0 = kenar yok, `k + 1` = sınıf `k`) bit maskeleri.
struct Maskeler {
    luma: Vec<Av1Filter>,
    kroma: Vec<Av1Filter>,
    /// `[yön]` luma / kroma bayt maskeleri.
    luma_bayt: [Vec<u8>; 2],
    kroma_bayt: [Vec<u8>; 2],
    nrx: usize,
    cw: usize,
    ch: usize,
}

/// Bir satır/sütun boyunca ardışık dönüşüm blokları (1/2/4/8/16 birim): her blok sınırında
/// iki bloğun küçüğüne göre sınıf (`yogun`: küçük blokları ağırlıklandırır). `0` = kenar yok.
fn kenar_dizisi(rng: &mut Rng, n: usize, kroma: bool, yogun: u64) -> Vec<u8> {
    let mut o = vec![0u8; n];
    let sinif = |w: usize| -> u8 {
        if kroma {
            u8::from(w >= 2)
        } else {
            match w {
                1 => 0,
                2 => 1,
                _ => 2,
            }
        }
    };
    let mut x = 0usize;
    let mut onceki = 1usize << rng.aralik(5);
    while x < n {
        let w = if rng.aralik(yogun + 1) == 0 {
            1
        } else {
            1usize << rng.aralik(5)
        };
        let w = if kroma { w.min(8) } else { w };
        o[x] = 1 + sinif(w).min(sinif(onceki));
        x += w;
        onceki = w;
    }
    o
}

/// `ss = (ss_hor, ss_ver)` kroma alt örneklemesiyle maskeler. Kroma bölgesi
/// `(32 >> ss_hor) × (32 >> ss_ver)` kroma 4×4 birimidir.
fn maske_kur(rng: &mut Rng, w4: usize, h4: usize, yogun: u64, ss: (u32, u32)) -> Maskeler {
    let (cw, ch) = (
        (w4 + (1 << ss.0) - 1) >> ss.0,
        (h4 + (1 << ss.1) - 1) >> ss.1,
    );
    let (kx, ky) = (5 - ss.0, 5 - ss.1);
    let nrx = w4.div_ceil(32);
    let nry = h4.div_ceil(32);
    let mut luma = vec![Av1Filter::SIFIR; nrx * nry];
    let mut kroma = vec![Av1Filter::SIFIR; nrx * nry];
    let mut luma_bayt = [vec![0u8; w4 * h4], vec![0u8; w4 * h4]];
    let mut kroma_bayt = [vec![0u8; cw * ch], vec![0u8; cw * ch]];
    for dir in 0..2 {
        // luma: dir 0 -> her satır boyunca sütun kenarları; dir 1 -> her sütun boyunca satır kenarları.
        let (dis, ic) = if dir == 0 { (h4, w4) } else { (w4, h4) };
        for d in 0..dis {
            let dz = kenar_dizisi(rng, ic, false, yogun);
            for i in 0..ic {
                if dz[i] == 0 {
                    continue;
                }
                let (gx, gy) = if dir == 0 { (i, d) } else { (d, i) };
                let c = dz[i];
                luma_bayt[dir][gy * w4 + gx] = c;
                let r = &mut luma[(gy >> 5) * nrx + (gx >> 5)];
                let (pos, bit) = if dir == 0 {
                    (gx & 31, gy & 31)
                } else {
                    (gy & 31, gx & 31)
                };
                r.y[dir][usize::from(c - 1)][pos] |= 1 << bit;
            }
        }
        let (dis, ic) = if dir == 0 { (ch, cw) } else { (cw, ch) };
        let (mx, my) = ((1usize << kx) - 1, (1usize << ky) - 1);
        for d in 0..dis {
            let dz = kenar_dizisi(rng, ic, true, yogun);
            for i in 0..ic {
                if dz[i] == 0 {
                    continue;
                }
                let (cx, cy) = if dir == 0 { (i, d) } else { (d, i) };
                let c = dz[i];
                kroma_bayt[dir][cy * cw + cx] = c;
                let r = &mut kroma[(cy >> ky) * nrx + (cx >> kx)];
                let (pos, bit) = if dir == 0 {
                    (cx & mx, cy & my)
                } else {
                    (cy & my, cx & mx)
                };
                r.uv[dir][usize::from(c - 1)][pos] |= 1 << bit;
            }
        }
    }
    Maskeler {
        luma,
        kroma,
        luma_bayt,
        kroma_bayt,
        nrx,
        cw,
        ch,
    }
}

fn tablolar() -> Vec<(&'static str, [LoopFilterDsp; 3])> {
    let mut out = Vec::new();
    for ad in ["skaler", "neon"] {
        let d = match ad {
            "skaler" => DspDispatch::select(CpuFlags::NONE),
            _ => DspDispatch::select(CpuFlags::detect()),
        };
        out.push((
            ad,
            [
                *d.for_bit_depth(BitDepth::Eight).lf(),
                *d.for_bit_depth(BitDepth::Ten).lf(),
                *d.for_bit_depth(BitDepth::Twelve).lf(),
            ],
        ));
    }
    out
}

fn bd(bpc: u32) -> BitDepth {
    match bpc {
        8 => BitDepth::Eight,
        10 => BitDepth::Ten,
        _ => BitDepth::Twelve,
    }
}

#[cfg(target_arch = "aarch64")]
#[test]
fn neon_bit_maskeli_giris_kurulu() {
    let d = DspDispatch::select(CpuFlags::detect());
    if d.neon_token().is_none() {
        return;
    }
    for b in [BitDepth::Eight, BitDepth::Ten, BitDepth::Twelve] {
        assert!(
            d.for_bit_depth(b).lf().bits.is_some(),
            "{b:?}: NEON bit maskeli yerel giriş kurulu olmalı"
        );
    }
    // Skaler başlangıç tablosu da bit maskeli girişleri taşır (366ac2a: CPU bayraksız seçim
    // `install_isa`'yı atladığından skaler bit girişleri doğrudan skaler tabloya kurulur).
    let s = DspDispatch::select(CpuFlags::NONE);
    for b in [BitDepth::Eight, BitDepth::Ten, BitDepth::Twelve] {
        assert!(
            s.for_bit_depth(b).lf().bits.is_some(),
            "{b:?}: skaler tabloda bit maskeli giriş kurulu olmalı"
        );
    }
}

#[cfg(target_arch = "aarch64")]
#[test]
fn bit_maskeli_giris_bayt_maskeli_skalerle_ayni() {
    let tablolar = tablolar();
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    // 72×70 luma 4×4: bölge sınırı (32) ve tek boyutlar; kroma 4:2:0 / 4:2:2 / 4:4:4.
    let (w4, h4) = (72usize, 70usize);
    for deneme in 0..36u64 {
        let ss = [(1u32, 1u32), (1, 0), (0, 0)][(deneme % 3) as usize];
        for (bi, bpc) in [8u32, 10, 12].into_iter().enumerate() {
            let bpp = if bpc == 8 { 1 } else { 2 };
            let yogun = [1, 2, 3, 6][(deneme % 4) as usize];
            let m = maske_kur(&mut rng, w4, h4, yogun, ss);
            // Seviye ızgarası: luma [y_dikey, y_yatay] baytları 0/1, kroma baytları 2/3
            // (kroma konumları luma ızgarasının sol üst köşesinde).
            let mut level = vec![[0u8; 4]; w4 * (h4 + 1)];
            for e in level.iter_mut() {
                for b in e.iter_mut() {
                    *b = if rng.aralik(5) == 0 {
                        0
                    } else {
                        1 + rng.aralik(63) as u8
                    };
                }
            }
            let lut = calc_eih((rng.aralik(8)) as u8);
            let stride = (w4 * 4 + 16) * bpp;
            let rows = h4 * 4 + 16;
            let mut dst0 = vec![0u8; stride * rows];
            let taban = 1i32 << (bpc - 1);
            let genlik = 1 + rng.aralik(6) as i32 * (1 << (bpc - 8));
            for px in 0..dst0.len() / bpp {
                let v = (taban + rng.aralik(2 * genlik as u64 + 1) as i32 - genlik)
                    .clamp(0, (1 << bpc) - 1);
                if bpp == 1 {
                    dst0[px] = v as u8;
                } else {
                    dst0[2 * px..2 * px + 2].copy_from_slice(&(v as u16).to_le_bytes());
                }
            }
            for plane in 0..2usize {
                for dir in 0..2usize {
                    let (wv, hv, mask_bayt, lvl_idx, maske) = if plane == 0 {
                        (w4, h4, &m.luma_bayt[dir], dir, LfMask::luma(&m.luma, m.nrx))
                    } else {
                        (
                            m.cw,
                            m.ch,
                            &m.kroma_bayt[dir],
                            2 + (deneme % 2) as usize,
                            LfMask::kroma(&m.kroma, m.nrx, ss.0, ss.1),
                        )
                    };
                    // SB satırı: 64 luma satırı = 16 luma 4×4 satırı (kroma: 16 >> ss_ver).
                    let birim = if plane == 0 { 16 } else { 16 >> ss.1 };
                    let skaler = LoopFilterDsp::scalar_for(bd(bpc)).loop_filter_sb[plane][dir];
                    let mut y0 = 0usize;
                    while y0 < hv {
                        let count = (hv - y0).min(birim);
                        let mut ref_dst = dst0.clone();
                        skaler(
                            &mut ref_dst,
                            stride,
                            mask_bayt,
                            wv,
                            &level,
                            w4,
                            lvl_idx,
                            &lut,
                            wv,
                            y0,
                            count,
                        );
                        for (ad, t) in &tablolar {
                            let mut bk = dst0.clone();
                            (t[bi].loop_filter_sb[plane][dir])(
                                &mut bk, stride, mask_bayt, wv, &level, w4, lvl_idx, &lut, wv, y0,
                                count,
                            );
                            assert!(
                                bk == ref_dst,
                                "bayt {ad} bpc={bpc} ss={ss:?} plane={plane} dir={dir} y0={y0} count={count} deneme={deneme}"
                            );
                            let mut got = dst0.clone();
                            t[bi].run(
                                plane, dir, &mut got, stride, maske, &level, w4, lvl_idx, &lut, wv,
                                y0, count,
                            );
                            assert!(
                                got == ref_dst,
                                "bit {ad} bpc={bpc} ss={ss:?} plane={plane} dir={dir} y0={y0} count={count} deneme={deneme}"
                            );
                        }
                        // Şerit (paralel işleme) yeniden tabanlaması: `y0` satırından başlayan, 3 birimlik
                        // bant; satır kenarlarında üstteki 2 satır bandın dışındadır (`skip`).
                        if y0 > 0 {
                            let cnt = (hv - y0).min(3 * birim);
                            let skip = if dir == 1 { 2 } else { 0 };
                            if cnt > skip {
                                let mut ref2 = dst0.clone();
                                skaler(
                                    &mut ref2,
                                    stride,
                                    mask_bayt,
                                    wv,
                                    &level,
                                    w4,
                                    lvl_idx,
                                    &lut,
                                    wv,
                                    y0 + skip,
                                    cnt - skip,
                                );
                                let satir_px = 4 * stride;
                                for (ad, t) in &tablolar {
                                    let mut got = dst0.clone();
                                    t[bi].run(
                                        plane,
                                        dir,
                                        &mut got[y0 * satir_px..],
                                        stride,
                                        maske.tabanli(y0),
                                        &level[y0 * w4..],
                                        w4,
                                        lvl_idx,
                                        &lut,
                                        wv,
                                        skip,
                                        cnt - skip,
                                    );
                                    assert!(
                                        got == ref2,
                                        "şerit {ad} bpc={bpc} ss={ss:?} plane={plane} dir={dir} y0={y0} cnt={cnt} deneme={deneme}"
                                    );
                                }
                            }
                        }
                        y0 += birim;
                    }
                }
            }
        }
    }
}

/// Sözleşme dışı bit maskesi (bölge dizisi kapsamıyor) skaler devre düşer, panik yok.
#[cfg(target_arch = "aarch64")]
#[test]
fn bit_maskeli_giris_sozlesme_disi_skaler_devir() {
    let d = DspDispatch::select(CpuFlags::detect());
    let lf = d.for_bit_depth(BitDepth::Eight).lf();
    if lf.bits.is_none() {
        return;
    }
    let bolge = vec![Av1Filter::SIFIR; 1];
    let level = vec![[1u8; 4]; 64 * 33];
    let lut = calc_eih(0);
    let stride = 64 * 4 + 16;
    let mut dst = vec![128u8; stride * (32 * 4 + 16)];
    let once = lf_skaler_devir_sayisi();
    // w4 = 64: bölge sütunu 2 gerekir, dizi 1 bölge → `kapsar` yanlış.
    lf.run(
        0,
        0,
        &mut dst,
        stride,
        LfMask::luma(&bolge, 1),
        &level,
        64,
        0,
        &lut,
        64,
        0,
        16,
    );
    assert!(
        lf_skaler_devir_sayisi() > once,
        "sözleşme dışı girdi skaler devre düşmeli"
    );
}

/// LF-2/LF-3 (8 bpc 16 piksel, 10/12 bpc 8 piksel şerit grupları): düz/basamaklı veri
/// (6/8/16 dokunuşlu süzgeçler ve `flat8in`/`flat8out` sık doğru) ve sıkı tampon
/// (`stride == genişlik`, ek satır yok: grup sınır denetimi kenar başı yola düşer).
/// Bit maskeli NEON = bayt maskeli skaler.
#[cfg(target_arch = "aarch64")]
#[test]
fn lf2_serit_duz_veri_ve_siki_tampon() {
    serit_denemesi(0xD1B5_4A32_D192_ED03, false);
}

/// Sert kontrast: büyük basamaklar (`~(40..100) << (bpc - 8)`), uç değerler (`0`,
/// `2^bpc - 1`) ve yüksek seviyeler; dar süzgecin `iclip_diff` ve piksel kırpma dalları.
#[cfg(target_arch = "aarch64")]
#[test]
fn lf_serit_sert_kontrast_kirpma() {
    serit_denemesi(0x94D0_49BB_1331_11EB, true);
}

#[cfg(target_arch = "aarch64")]
fn serit_denemesi(tohum: u64, sert: bool) {
    let d = DspDispatch::select(CpuFlags::detect());
    let mut rng = Rng(tohum);
    let (w4, h4) = (72usize, 70usize);
    for deneme in 0..48u64 {
        for bpc in [8u32, 10, 12] {
            let bpp = if bpc == 8 { 1 } else { 2 };
            let neon = *d.for_bit_depth(bd(bpc)).lf();
            let skaler = LoopFilterDsp::scalar_for(bd(bpc));
            let ss = [(1u32, 1u32), (1, 0), (0, 0)][(deneme % 3) as usize];
            let siki = deneme % 2 == 1;
            let yogun = [0, 1, 3][(deneme % 3) as usize];
            let m = maske_kur(&mut rng, w4, h4, yogun, ss);
            let mut level = vec![[0u8; 4]; w4 * (h4 + 1)];
            for e in level.iter_mut() {
                for b in e.iter_mut() {
                    *b = if rng.aralik(8) == 0 {
                        0
                    } else if sert {
                        40 + rng.aralik(24) as u8
                    } else {
                        1 + rng.aralik(63) as u8
                    };
                }
            }
            let lut = calc_eih(if sert { 0 } else { rng.aralik(8) as u8 });
            let (wpx, rows) = if siki {
                (w4 * 4, h4 * 4)
            } else {
                (w4 * 4 + 16, h4 * 4 + 16)
            };
            let stride = wpx * bpp;
            // 8×8 bloklar sabit taban (komşu bloklar küçük basamak), piksel başı seyrek
            // ±F gürültü (F = 1 << (bpc - 8), düzlük eşiği).
            let olcek = 1i32 << (bpc - 8);
            let bw = wpx.div_ceil(8);
            let mut taban = vec![0i32; bw * rows.div_ceil(8)];
            let mut t = 128i32;
            let tepe = (1i32 << bpc) - 1;
            for b in taban.iter_mut() {
                if sert {
                    // Uçlara yakın taban ya da büyük basamak.
                    *b = match rng.aralik(4) {
                        0 => rng.aralik(4) as i32,
                        1 => tepe - rng.aralik(4) as i32,
                        _ => {
                            t = (t
                                + (40 + rng.aralik(60) as i32)
                                    * if rng.aralik(2) == 0 { 1 } else { -1 })
                            .clamp(0, 255);
                            t * olcek
                        }
                    };
                } else {
                    t = (t + rng.aralik(9) as i32 - 4).clamp(16, 239);
                    *b = t * olcek + rng.aralik(olcek as u64) as i32;
                }
            }
            // Sert modda blok içi eğim (rampa kenarları: `|p1 - p0|`, `|q1 - q0|` I'ye yakın).
            let egim: Vec<(i32, i32)> = (0..taban.len())
                .map(|_| {
                    let e = |r: &mut Rng| (r.aralik(127) as i32 - 63) * olcek;
                    if sert && rng.aralik(2) == 0 {
                        (e(&mut rng), e(&mut rng))
                    } else {
                        (0, 0)
                    }
                })
                .collect();
            let gurultu = [0u64, 4, 16][(deneme % 3) as usize];
            let mut dst0 = vec![0u8; stride * rows];
            for y in 0..rows {
                for x in 0..wpx {
                    let mut v = if sert {
                        let k = ((y / 4) * bw * 2 + x / 4) % taban.len();
                        taban[k] + egim[k].0 * (x % 4) as i32 + egim[k].1 * (y % 4) as i32
                    } else {
                        taban[(y / 8) * bw + x / 8]
                    };
                    if gurultu != 0 && rng.aralik(gurultu) == 0 {
                        v += rng.aralik(2 * olcek as u64 + 1) as i32 - olcek;
                    }
                    let v = v.clamp(0, (1 << bpc) - 1);
                    if bpp == 1 {
                        dst0[y * stride + x] = v as u8;
                    } else {
                        dst0[y * stride + 2 * x..y * stride + 2 * x + 2]
                            .copy_from_slice(&(v as u16).to_le_bytes());
                    }
                }
            }
            for plane in 0..2usize {
                for dir in 0..2usize {
                    let (wv, hv, mask_bayt, lvl_idx, maske) = if plane == 0 {
                        (w4, h4, &m.luma_bayt[dir], dir, LfMask::luma(&m.luma, m.nrx))
                    } else {
                        (
                            m.cw,
                            m.ch,
                            &m.kroma_bayt[dir],
                            2 + (deneme % 2) as usize,
                            LfMask::kroma(&m.kroma, m.nrx, ss.0, ss.1),
                        )
                    };
                    let birim = if plane == 0 { 16 } else { 16 >> ss.1 };
                    let mut y0 = 0usize;
                    while y0 < hv {
                        let count = (hv - y0).min(birim);
                        let mut ref_dst = dst0.clone();
                        (skaler.loop_filter_sb[plane][dir])(
                            &mut ref_dst,
                            stride,
                            mask_bayt,
                            wv,
                            &level,
                            w4,
                            lvl_idx,
                            &lut,
                            wv,
                            y0,
                            count,
                        );
                        let mut got = dst0.clone();
                        neon.run(
                            plane, dir, &mut got, stride, maske, &level, w4, lvl_idx, &lut, wv, y0,
                            count,
                        );
                        assert!(
                            got == ref_dst,
                            "LF-2/3 sert={sert} bpc={bpc} siki={siki} ss={ss:?} plane={plane} dir={dir} y0={y0} count={count} deneme={deneme}"
                        );
                        y0 += birim;
                    }
                }
            }
        }
    }
}

/// LF-4 L1 (8 bpc vektörel grup kurulumu): `L >= 64` şeritleri (süzülmez), `L == 0` yedek
/// hücresi, keyfi `e`/`i` tablosu (`calc_eih` dışı, 0..=255; şerit tablosu `vqtbl4q`),
/// düzey dizini 0..=3 ve her iki yön / düzlem. Bit maskeli NEON = bayt maskeli skaler.
#[cfg(target_arch = "aarch64")]
#[test]
fn lf8_grup_kurulumu_duzey_ve_tablo_uclari() {
    let d = DspDispatch::select(CpuFlags::detect());
    let neon = *d.for_bit_depth(BitDepth::Eight).lf();
    let skaler = LoopFilterDsp::scalar_for(BitDepth::Eight);
    let mut rng = Rng(0x2545_F491_4F6C_DD1D);
    let (w4, h4) = (72usize, 70usize);
    for deneme in 0..40u64 {
        let ss = [(1u32, 1u32), (1, 0), (0, 0)][(deneme % 3) as usize];
        let m = maske_kur(&mut rng, w4, h4, [1, 2, 3][(deneme % 3) as usize], ss);
        let mut level = vec![[0u8; 4]; w4 * (h4 + 1)];
        for e in level.iter_mut() {
            for b in e.iter_mut() {
                *b = match rng.aralik(8) {
                    0 => 0,
                    1 => 64 + rng.aralik(192) as u8,
                    _ => 1 + rng.aralik(63) as u8,
                };
            }
        }
        let mut lut = LimLut::default();
        for k in 0..64 {
            // Yarısı keyfi (düşük eşik: süzme sık), yarısı `calc_eih` biçimi.
            if deneme % 2 == 0 {
                lut.e[k] = rng.aralik(256) as i32;
                lut.i[k] = rng.aralik(256) as i32;
            } else {
                let c = calc_eih(rng.aralik(8) as u8);
                lut.e[k] = c.e[k];
                lut.i[k] = c.i[k];
            }
        }
        let stride = w4 * 4 + 16;
        let rows = h4 * 4 + 16;
        let mut dst0 = vec![0u8; stride * rows];
        let mut t = 128i32;
        for (k, px) in dst0.iter_mut().enumerate() {
            if k % 4 == 0 {
                t = (t + rng.aralik(9) as i32 - 4).clamp(8, 247);
            }
            *px = (t + rng.aralik(3) as i32 - 1) as u8;
        }
        for plane in 0..2usize {
            for dir in 0..2usize {
                let (wv, hv, mask_bayt, maske) = if plane == 0 {
                    (w4, h4, &m.luma_bayt[dir], LfMask::luma(&m.luma, m.nrx))
                } else {
                    (
                        m.cw,
                        m.ch,
                        &m.kroma_bayt[dir],
                        LfMask::kroma(&m.kroma, m.nrx, ss.0, ss.1),
                    )
                };
                let lvl_idx = (deneme as usize + 2 * plane + dir) % 4;
                let birim = if plane == 0 { 16 } else { 16 >> ss.1 };
                let mut y0 = 0usize;
                while y0 < hv {
                    let count = (hv - y0).min(birim);
                    let mut ref_dst = dst0.clone();
                    (skaler.loop_filter_sb[plane][dir])(
                        &mut ref_dst,
                        stride,
                        mask_bayt,
                        wv,
                        &level,
                        w4,
                        lvl_idx,
                        &lut,
                        wv,
                        y0,
                        count,
                    );
                    let mut got = dst0.clone();
                    neon.run(
                        plane, dir, &mut got, stride, maske, &level, w4, lvl_idx, &lut, wv, y0,
                        count,
                    );
                    assert!(
                        got == ref_dst,
                        "ss={ss:?} plane={plane} dir={dir} lvl_idx={lvl_idx} y0={y0} deneme={deneme}"
                    );
                    y0 += birim;
                }
            }
        }
    }
}

/// LF-4 L1: `L >= 64` şeridi süzülmez. Tablo dışı düzeyde `vqtbl4q` eşikleri 0 verir; düz
/// `p3..q3` (128) ve `±1` `p4..p6` / `q4..q6` ile wd16 kenarında `flat8out` doğrudur,
/// denetim yoksa 16 dokunuşlu süzgeç pikselleri değiştirirdi. Satır ve sütun kenarları.
#[cfg(target_arch = "aarch64")]
#[test]
fn lf8_duzey_64_ustu_suzulmez() {
    let d = DspDispatch::select(CpuFlags::detect());
    let neon = *d.for_bit_depth(BitDepth::Eight).lf();
    let lut = calc_eih(0);
    let w4 = 32usize;
    let stride = w4 * 4;
    for dir in 0..2usize {
        let mut bolge = vec![Av1Filter::SIFIR; 1];
        // Kenar konumu 2 (8. piksel satırı / sütunu), 32 hücrenin hepsi wd16.
        bolge[0].y[dir][2][2] = u32::MAX;
        let mut level = vec![[0u8; 4]; w4 * 32];
        for (k, e) in level.iter_mut().enumerate() {
            // Çift hücreler tam sınır (64), tekler 65..=255.
            *e = [if k % 2 == 0 { 64 } else { 64 + (k % 192) as u8 }; 4];
        }
        let mut dst = vec![128u8; stride * w4 * 4];
        for y in 0..w4 * 4 {
            for x in 0..stride {
                let u = if dir == 1 { y } else { x };
                // p6 / p4 = 129, p5 = 127 (q tarafı aynası): p5' = (7·129 + 2·127 + 2·129 +
                // 5·128 + 8) >> 4 = 128 ≠ 127.
                dst[y * stride + x] = match u {
                    1 | 3 | 12 | 14 => 129,
                    2 | 13 => 127,
                    _ => 128,
                };
            }
        }
        let once = dst.clone();
        let (w, y0, count) = if dir == 1 { (w4, 2, 1) } else { (3, 0, w4) };
        neon.run(
            0,
            dir,
            &mut dst,
            stride,
            LfMask::luma(&bolge, 1),
            &level,
            w4,
            dir,
            &lut,
            w,
            y0,
            count,
        );
        assert!(dst == once, "dir={dir}: L >= 64 kenarı süzülmemeli");
    }
}
