//! Küçük MD5 (RFC 1321): dav1d `--muxer md5` özetini üretmek için (güvenlik amaçlı değil).

#![allow(dead_code, clippy::chunks_exact_to_as_chunks)]

pub struct Md5 {
    s: [u32; 4],
    buf: Vec<u8>,
    uz: u64,
}

const K: [u32; 64] = {
    // floor(2^32 * abs(sin(i + 1))) tablosu, tam sayı işlemiyle üretilemez; sabit liste.
    [
        0xd76aa478, 0xe8c7b756, 0x242070db, 0xc1bdceee, 0xf57c0faf, 0x4787c62a, 0xa8304613,
        0xfd469501, 0x698098d8, 0x8b44f7af, 0xffff5bb1, 0x895cd7be, 0x6b901122, 0xfd987193,
        0xa679438e, 0x49b40821, 0xf61e2562, 0xc040b340, 0x265e5a51, 0xe9b6c7aa, 0xd62f105d,
        0x02441453, 0xd8a1e681, 0xe7d3fbc8, 0x21e1cde6, 0xc33707d6, 0xf4d50d87, 0x455a14ed,
        0xa9e3e905, 0xfcefa3f8, 0x676f02d9, 0x8d2a4c8a, 0xfffa3942, 0x8771f681, 0x6d9d6122,
        0xfde5380c, 0xa4beea44, 0x4bdecfa9, 0xf6bb4b60, 0xbebfbc70, 0x289b7ec6, 0xeaa127fa,
        0xd4ef3085, 0x04881d05, 0xd9d4d039, 0xe6db99e5, 0x1fa27cf8, 0xc4ac5665, 0xf4292244,
        0x432aff97, 0xab9423a7, 0xfc93a039, 0x655b59c3, 0x8f0ccc92, 0xffeff47d, 0x85845dd1,
        0x6fa87e4f, 0xfe2ce6e0, 0xa3014314, 0x4e0811a1, 0xf7537e82, 0xbd3af235, 0x2ad7d2bb,
        0xeb86d391,
    ]
};
const R: [u32; 64] = [
    7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22, 5, 9, 14, 20, 5, 9, 14, 20, 5, 9,
    14, 20, 5, 9, 14, 20, 4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23, 6, 10, 15,
    21, 6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21,
];

impl Md5 {
    #[must_use]
    pub fn new() -> Self {
        Self {
            s: [0x6745_2301, 0xefcd_ab89, 0x98ba_dcfe, 0x1032_5476],
            buf: Vec::new(),
            uz: 0,
        }
    }

    fn blok(s: &mut [u32; 4], b: &[u8]) {
        let m: Vec<u32> = b
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let [mut a, mut bb, mut c, mut d] = *s;
        for i in 0..64 {
            let (f, g) = match i / 16 {
                0 => ((bb & c) | (!bb & d), i),
                1 => ((d & bb) | (!d & c), (5 * i + 1) % 16),
                2 => (bb ^ c ^ d, (3 * i + 5) % 16),
                _ => (c ^ (bb | !d), (7 * i) % 16),
            };
            let t = d;
            d = c;
            c = bb;
            bb = bb.wrapping_add(
                a.wrapping_add(f)
                    .wrapping_add(K[i])
                    .wrapping_add(m[g])
                    .rotate_left(R[i]),
            );
            a = t;
        }
        s[0] = s[0].wrapping_add(a);
        s[1] = s[1].wrapping_add(bb);
        s[2] = s[2].wrapping_add(c);
        s[3] = s[3].wrapping_add(d);
    }

    pub fn ekle(&mut self, veri: &[u8]) {
        self.uz += veri.len() as u64;
        self.buf.extend_from_slice(veri);
        let n = self.buf.len() / 64 * 64;
        for b in self.buf[..n].chunks_exact(64) {
            Self::blok(&mut self.s, b);
        }
        self.buf.drain(..n);
    }

    #[must_use]
    pub fn hex(mut self) -> String {
        let bit = self.uz.wrapping_mul(8);
        let mut son = core::mem::take(&mut self.buf);
        son.push(0x80);
        while son.len() % 64 != 56 {
            son.push(0);
        }
        son.extend_from_slice(&bit.to_le_bytes());
        for b in son.chunks_exact(64) {
            Self::blok(&mut self.s, b);
        }
        self.s
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .map(|b| format!("{b:02x}"))
            .collect()
    }
}

impl Default for Md5 {
    fn default() -> Self {
        Self::new()
    }
}
