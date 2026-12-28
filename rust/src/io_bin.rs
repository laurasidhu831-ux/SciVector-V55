//! Binary input reader & config for sci-vector-core.
//! Supports both SVC1 (legacy) and SVC2 (with palette_de, max_colors, min_facet_area, enable_strokes):
//!   magic: [u8; 4] = b"SVC1" or b"SVC2"
//!   w1x: u32, h1x: u32, scale: u32, flags: u32
//!   6 config f32s: color_merge_lab, barrier_weight, min_region_area, curve_tol_px, grad_fit_tol, stroke_bleed_px
//!   [SVC2 extra]: palette_de: f32, min_facet_area: f32, max_colors: u32
//!   clean_rgb: [u8; w2*h2*3]
//!   orig_rgb:  [u8; w2*h2*3]
//!   boundary:  [f32; w2*h2]
//!   thin:      [f32; w2*h2]

use std::fs::File;
use std::io::{BufReader, Read};
use std::path::Path;

#[derive(Clone, Debug)]
pub struct Config {
    pub color_merge_lab: f32,
    pub barrier_weight: f32,
    pub min_region_area: f32,
    pub curve_tol_px: f32,
    pub grad_fit_tol: f32,
    pub stroke_bleed_px: f32,
    pub palette_de: f32,
    pub min_facet_area: f32,
    pub max_colors: usize,
    pub enable_gradients: bool,
    pub enable_circles: bool,
    pub enable_palette_snap: bool,
    pub enable_strokes: bool,
}

pub struct InputPacket {
    pub w1x: usize,
    pub h1x: usize,
    pub scale: usize,
    pub w2: usize,
    pub h2: usize,
    pub config: Config,
    pub clean_rgb: Vec<u8>,
    pub orig_rgb: Vec<u8>,
    pub boundary: Vec<f32>,
    pub thin: Vec<f32>,
}

fn read_u32<R: Read>(r: &mut R) -> std::io::Result<u32> {
    let mut buf = [0u8; 4];
    r.read_exact(&mut buf)?;
    Ok(u32::from_le_bytes(buf))
}

fn read_f32<R: Read>(r: &mut R) -> std::io::Result<f32> {
    let mut buf = [0u8; 4];
    r.read_exact(&mut buf)?;
    Ok(f32::from_le_bytes(buf))
}

impl InputPacket {
    pub fn load(path: &Path) -> std::io::Result<Self> {
        let f = File::open(path)?;
        let mut r = BufReader::new(f);

        let mut magic = [0u8; 4];
        r.read_exact(&mut magic)?;
        let is_v2 = match &magic {
            b"SVC1" => false,
            b"SVC2" => true,
            _ => {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    format!("Bad magic {:?}", magic),
                ));
            }
        };

        let w1x = read_u32(&mut r)? as usize;
        let h1x = read_u32(&mut r)? as usize;
        let scale = read_u32(&mut r)? as usize;
        let flags = read_u32(&mut r)?;

        let color_merge_lab = read_f32(&mut r)?;
        let barrier_weight = read_f32(&mut r)?;
        let min_region_area = read_f32(&mut r)?;
        let curve_tol_px = read_f32(&mut r)?;
        let grad_fit_tol = read_f32(&mut r)?;
        let stroke_bleed_px = read_f32(&mut r)?;

        let (palette_de, min_facet_area, max_colors) = if is_v2 {
            (
                read_f32(&mut r)?,
                read_f32(&mut r)?,
                read_u32(&mut r)? as usize,
            )
        } else {
            (7.5f32, 4.5f32, 128usize)
        };

        let w2 = w1x * scale;
        let h2 = h1x * scale;
        let n = w2 * h2;

        let mut clean_rgb = vec![0u8; n * 3];
        r.read_exact(&mut clean_rgb)?;

        let mut orig_rgb = vec![0u8; n * 3];
        r.read_exact(&mut orig_rgb)?;

        fn read_f32_vec<R: Read>(r: &mut R, n: usize) -> std::io::Result<Vec<f32>> {
            let mut out = Vec::with_capacity(n);
            let mut buf = vec![0u8; (n.min(65536)) * 4];
            let mut rem = n;
            while rem > 0 {
                let take = rem.min(65536);
                let slice = &mut buf[..take * 4];
                r.read_exact(slice)?;
                for c in slice.chunks_exact(4) {
                    out.push(f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
                }
                rem -= take;
            }
            Ok(out)
        }

        let boundary = read_f32_vec(&mut r, n)?;
        let thin = read_f32_vec(&mut r, n)?;

        Ok(Self {
            w1x,
            h1x,
            scale,
            w2,
            h2,
            config: Config {
                color_merge_lab,
                barrier_weight,
                min_region_area,
                curve_tol_px,
                grad_fit_tol,
                stroke_bleed_px,
                palette_de,
                min_facet_area,
                max_colors,
                enable_gradients: (flags & 1) != 0,
                enable_circles: (flags & 2) != 0,
                enable_palette_snap: (flags & 4) != 0,
                enable_strokes: (flags & 8) != 0,
            },
            clean_rgb,
            orig_rgb,
            boundary,
            thin,
        })
    }
}
