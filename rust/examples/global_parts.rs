//! Time the parts of the global shift on two real frames (raw float32 file).
use std::time::Instant;
use tintx_core::phase::{FftCache, PeakConvention, Smoothing};

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let (rows, cols): (usize, usize) = (a[2].parse().unwrap(), a[3].parse().unwrap());
    let bytes = std::fs::read(&a[1]).unwrap();
    let data: Vec<f32> = bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let n = rows * cols;
    let cache = FftCache::default();
    let mut prev = None;
    for (i, frame) in data.chunks_exact(n).take(6).enumerate() {
        let t0 = Instant::now();
        let level0: Vec<f64> = frame
            .iter()
            .map(|v| if v.is_finite() { f64::from(*v) } else { 0.0 })
            .collect();
        let t1 = Instant::now();
        let s = cache.spectrum(&level0, rows, cols);
        let t2 = Instant::now();
        let mut shift = None;
        if let Some(p) = &prev {
            shift = cache.shift(p, &s, Smoothing::Spectral, PeakConvention::Exact);
        }
        let t3 = Instant::now();
        if let Some(p) = prev.take() {
            cache.recycle(p);
        }
        prev = Some(s);
        let t4 = Instant::now();
        println!(
            "frame {i}: level0 {:6.1} ms spectrum {:6.1} ms shift {:6.1} ms recycle {:5.1} ms {shift:?}",
            (t1 - t0).as_secs_f64() * 1e3,
            (t2 - t1).as_secs_f64() * 1e3,
            (t3 - t2).as_secs_f64() * 1e3,
            (t4 - t3).as_secs_f64() * 1e3
        );
    }
}
