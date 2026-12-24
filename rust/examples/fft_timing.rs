//! Time the phase correlation of one pair of frames: `cargo run --release --example fft_timing [rows cols]`.
use std::time::Instant;
use tintx_core::phase::{FftCache, PeakConvention, Smoothing};

fn main() {
    let args: Vec<usize> = std::env::args()
        .skip(1)
        .filter_map(|a| a.parse().ok())
        .collect();
    let (rows, cols) = if args.len() == 2 {
        (args[0], args[1])
    } else {
        (357, 825)
    };
    println!(
        "size {rows} x {cols}, threads {}",
        rayon::current_num_threads()
    );
    let a: Vec<f64> = (0..rows * cols)
        .map(|i| f64::from(((i * 7919) % 101) as u32))
        .collect();
    let b: Vec<f64> = (0..rows * cols)
        .map(|i| f64::from(((i * 7919 + 3) % 101) as u32))
        .collect();
    let cache = FftCache::default();
    let _ = cache.spectrum(&a, rows, cols); // plans
    let n = if rows * cols > 1 << 20 { 5 } else { 20 };
    let t = Instant::now();
    for _ in 0..n {
        let s = cache.spectrum(&a, rows, cols);
        cache.recycle(std::hint::black_box(s));
    }
    println!(
        "spectrum            {:8.2} ms",
        t.elapsed().as_secs_f64() * 1e3 / f64::from(n)
    );
    let (sa, sb) = (
        cache.spectrum(&a, rows, cols),
        cache.spectrum(&b, rows, cols),
    );
    let t = Instant::now();
    for _ in 0..n {
        let f = cache.cross_covariance_spectra(&sa, &sb, Some(4.0));
        cache.recycle_field(std::hint::black_box(f));
    }
    println!(
        "cross covariance    {:8.2} ms",
        t.elapsed().as_secs_f64() * 1e3 / f64::from(n)
    );
    let mut cases = vec![("shift spectral", Smoothing::Spectral, PeakConvention::Exact)];
    if rows * cols <= 1 << 20 {
        cases.push(("shift reflect", Smoothing::Reflect, PeakConvention::Legacy));
    }
    for (name, sm, pk) in cases {
        let t = Instant::now();
        for _ in 0..n {
            std::hint::black_box(cache.shift(&sa, &sb, sm, pk));
        }
        println!(
            "{name:<20}{:8.2} ms",
            t.elapsed().as_secs_f64() * 1e3 / f64::from(n)
        );
    }
}
