//! Fast sRGB <-> CIE Lab conversion (D65) with lookup table.

#[derive(Clone, Copy, Debug, Default)]
pub struct Lab {
    pub l: f32,
    pub a: f32,
    pub b: f32,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Rgb {
    pub r: u8,
    pub g: u8,
    pub b: u8,
}

impl Rgb {
    #[inline]
    #[allow(dead_code)]
    pub fn to_hex(self) -> String {
        format!("#{:02x}{:02x}{:02x}", self.r, self.g, self.b)
    }

    #[inline]
    pub fn from_f32(r: f32, g: f32, b: f32) -> Self {
        Self {
            r: r.round().clamp(0.0, 255.0) as u8,
            g: g.round().clamp(0.0, 255.0) as u8,
            b: b.round().clamp(0.0, 255.0) as u8,
        }
    }
}

pub struct LabLut {
    srgb_lin: [f32; 256],
}

impl LabLut {
    pub fn new() -> Self {
        let mut srgb_lin = [0.0f32; 256];
        for i in 0..256 {
            let c = (i as f32) / 255.0;
            srgb_lin[i] = if c <= 0.04045 {
                c / 12.92
            } else {
                ((c + 0.055) / 1.055).powf(2.4)
            };
        }
        Self { srgb_lin }
    }

    #[inline]
    pub fn rgb_to_lab(&self, r: u8, g: u8, b: u8) -> Lab {
        let rl = self.srgb_lin[r as usize];
        let gl = self.srgb_lin[g as usize];
        let bl = self.srgb_lin[b as usize];

        let x = (0.4124564 * rl + 0.3575761 * gl + 0.1804375 * bl) / 0.95047;
        let y = 0.2126729 * rl + 0.7151522 * gl + 0.0721750 * bl;
        let z = (0.0193339 * rl + 0.1191920 * gl + 0.9503041 * bl) / 1.08883;

        let fx = f_xyz(x);
        let fy = f_xyz(y);
        let fz = f_xyz(z);
        Lab {
            l: 116.0 * fy - 16.0,
            a: 500.0 * (fx - fy),
            b: 200.0 * (fy - fz),
        }
    }

    #[inline]
    pub fn rgb_f32_to_lab(&self, r: f32, g: f32, b: f32) -> Lab {
        self.rgb_to_lab(
            r.round().clamp(0.0, 255.0) as u8,
            g.round().clamp(0.0, 255.0) as u8,
            b.round().clamp(0.0, 255.0) as u8,
        )
    }
}

#[inline]
fn f_xyz(t: f32) -> f32 {
    if t > 0.008856 {
        t.cbrt()
    } else {
        7.787 * t + (16.0 / 116.0)
    }
}

#[inline]
pub fn delta_e(c1: Lab, c2: Lab) -> f32 {
    let dl = c1.l - c2.l;
    let da = c1.a - c2.a;
    let db = c1.b - c2.b;
    (dl * dl + da * da + db * db).sqrt()
}
