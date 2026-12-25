//! Track frames from a raw float32 file and print the stage timings.
//!
//! `cargo run --release --example track_timing <file> <rows> <cols> <lat.f64> <dlon> [legacy]`
//! The file holds frames one after another; `lat.f64` the row latitudes
//! (raw float64). Frames are 30 minutes apart.
use std::time::Instant;
use tintx_core::grid::RegularGrid;
use tintx_core::spacing::Spacing;
use tintx_core::tint::Params;
use tintx_core::tracker::{Mode, Options, Tracker};

fn read<T: Copy>(path: &str, conv: impl Fn([u8; 8]) -> T, width: usize) -> Vec<T> {
    let bytes = std::fs::read(path).expect("readable file");
    bytes
        .chunks_exact(width)
        .map(|c| {
            let mut b = [0u8; 8];
            b[..width].copy_from_slice(c);
            conv(b)
        })
        .collect()
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let (rows, cols): (usize, usize) = (a[2].parse().unwrap(), a[3].parse().unwrap());
    let data = read(&a[1], |b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]), 4);
    let lat = read(&a[4], f64::from_le_bytes, 8);
    let dlon: f64 = a[5].parse().unwrap();
    let legacy = a.get(6).is_some_and(|s| s == "legacy");
    let n = rows * cols;
    let mode = if legacy {
        Mode::Legacy
    } else {
        Mode::Fixed(Spacing::geographic(&lat, dlon).unwrap())
    };
    let params = Params {
        field_thresh: 3.0,
        iso_thresh: 10.0,
        iso_smooth: 10.0,
        min_size: if legacy { 8.0 } else { 433.0 },
        search_margin: if legacy { 8750.0 } else { 27_384.0 },
        flow_margin: if legacy { 1750.0 } else { 5477.0 },
        max_flow_mag: if legacy { 5000.0 } else { 15_648.0 },
        max_shift_disp: if legacy { 1000.0 } else { 3130.0 },
        ..Params::default()
    };
    let mut tracker = Tracker::<f32>::new(
        RegularGrid::new(rows, cols),
        1,
        params,
        Options::default(),
        mode,
    );
    let start = Instant::now();
    for (i, frame) in data.chunks_exact(n).enumerate() {
        tracker.push(frame.to_vec(), 1800.0 * i as f64).unwrap();
    }
    tracker.finish();
    let t = tracker.timings();
    println!(
        "frames {} total {:.2} s: detect {:.3} global {:.3} matching {:.3} isolation {:.3} write {:.3}; tracks {} rows {}",
        data.len() / n,
        start.elapsed().as_secs_f64(),
        t.detect.as_secs_f64(),
        t.global_shift.as_secs_f64(),
        t.matching.as_secs_f64(),
        t.isolation.as_secs_f64(),
        t.write.as_secs_f64(),
        tracker.cells_tracked(),
        tracker.table().len()
    );
}
