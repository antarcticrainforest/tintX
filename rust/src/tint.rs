//! Matching of objects between two frames on a regular grid (TINT).
//!
//! For every object of the first frame the expected displacement is
//! estimated by phase correlation around the object, corrected with the
//! global shift and the object's last heading, and the objects of the
//! second frame near the expected position are scored by distance and size
//! change. The best one-to-one assignment of all objects then decides the
//! matches.
//!
//! Lengths are converted to cells with a [`Spacing`]. The Python version
//! of tintX used the grid shape (number of rows and columns) where its
//! documentation speaks of metres; [`Spacing::legacy`] reproduces that,
//! together with its phase correlation conventions (`legacy = true`).

use crate::grid::RegularGrid;
use crate::lsap::assign;
use crate::numeric::round_to;
use crate::objects::{ObjectShape, Objects};
use crate::phase::{FftCache, PeakConvention, Smoothing};
use crate::spacing::{Scale, Spacing};
use rayon::prelude::*;

/// Disparity of impossible matches.
pub const LARGE_NUM: f64 = 1000.0;

/// Tuning parameters of the tracking; `default()` has the values of tintX
/// (tuned to its legacy units), [`Params::metric`] those in true units.
///
/// # Examples
///
/// ```
/// use tintx_core::tint::Params;
///
/// let p = Params::default();
/// assert_eq!(p.field_thresh, 32.0);
/// assert_eq!(p.min_size, 8.0);
///
/// let p = Params { field_thresh: 1.0, min_size: 2.0, ..Params::default() };
/// assert_eq!(p.search_margin, 250.0);
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Params {
    /// Objects are connected cells above this value.
    pub field_thresh: f64,
    /// Threshold of the regions used for the isolation test.
    pub iso_thresh: f64,
    /// Smoothing (cells) before the peak search of the isolation test.
    pub iso_smooth: f64,
    /// Minimum object size in km² (in cells in the legacy mode).
    pub min_size: f64,
    /// Half width (m) of the search box around the predicted position.
    pub search_margin: f64,
    /// Margin (m) around an object for the phase correlation.
    pub flow_margin: f64,
    /// Matches with a larger disparity are rejected.
    pub max_disparity: f64,
    /// Maximum speed (m/s) of the global shift.
    pub max_flow_mag: f64,
    /// Maximum speed difference (m/s) of two shifts that agree.
    pub max_shift_disp: f64,
    /// Altitude of the global shift (kept for compatibility, unused).
    pub gs_alt: f64,
}

impl Params {
    /// Defaults in true units for [`Mode::Fixed`](crate::tracker::Mode):
    /// the values of the original TINT (search box 4 km, flow margin 10 km,
    /// `iso_thresh` 8, `iso_smooth` 3), meant for radar grids of about
    /// 1 km. Coarser grids need larger margins: the search box must be at
    /// least 5 cells wide.
    ///
    /// # Examples
    ///
    /// ```
    /// use tintx_core::tint::Params;
    ///
    /// let p = Params::metric();
    /// assert_eq!((p.search_margin, p.flow_margin), (4000.0, 10_000.0));
    /// assert_eq!(p.min_size, 8.0); // km²
    /// ```
    #[must_use]
    pub fn metric() -> Self {
        Self {
            iso_thresh: 8.0,
            iso_smooth: 3.0,
            search_margin: 4000.0,
            flow_margin: 10_000.0,
            ..Self::default()
        }
    }
}

impl Default for Params {
    fn default() -> Self {
        Self {
            field_thresh: 32.0,
            iso_thresh: 4.0,
            iso_smooth: 4.0,
            min_size: 8.0,
            search_margin: 250.0,
            flow_margin: 750.0,
            max_disparity: 999.0,
            max_flow_mag: 50.0,
            max_shift_disp: 15.0,
            gs_alt: 1500.0,
        }
    }
}

/// How the shift of one object was chosen (cases of `correct_shift`).
///
/// * 0: new object, local and global shift disagree: global shift
/// * 1: new object, they agree: mean of both
/// * 2: local shift disagrees with last heading and global shift: heading
/// * 3: local shift disagrees with the heading only: local shift
/// * 4: local shift and heading agree: mean of both
/// * 5: no local shift (empty flow region): global shift used as local
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ShiftRecord {
    /// The shift used for the prediction `[rows, cols]`.
    pub corrected: [f64; 2],
    /// The (clipped) global shift.
    pub global: [f64; 2],
    /// Last heading of the object, scaled to the current interval.
    pub last_heads: Option<[f64; 2]>,
    /// The local (phase correlation) shift.
    pub phase: [f64; 2],
    /// Correction case 0 to 4.
    pub case: u8,
    /// `true` if the local shift could not be computed (case 5).
    pub no_local_flow: bool,
}

/// Time step information needed by the matching.
#[derive(Debug, Clone, Copy)]
pub struct Step {
    /// Seconds between the two frames.
    pub interval: f64,
    /// Interval divided by the previous interval (`None` before the second
    /// pair of frames).
    pub interval_ratio: Option<f64>,
}

fn dist(a: [f64; 2], b: [f64; 2]) -> f64 {
    let d0 = a[0] - b[0];
    let d1 = a[1] - b[1];
    (0.0 + d0 * d0 + d1 * d1).sqrt()
}

fn shifts_disagree(s1: [f64; 2], s2: [f64; 2], scale: Scale, step: Step, p: &Params) -> bool {
    let a = [s1[0] * scale.dy, s1[1] * scale.dx];
    let b = [s2[0] * scale.dy, s2[1] * scale.dx];
    dist(a, b) / step.interval > p.max_shift_disp
}

/// Limit the global shift to `max_flow_mag`.
fn clip_shift(shift: [f64; 2], scale: Scale, step: Step, p: &Params) -> [f64; 2] {
    let m = [shift[0] * scale.dy, shift[1] * scale.dx];
    let mag = (m[0] * m[0] + m[1] * m[1]).sqrt();
    let velocity = mag / step.interval;
    if velocity > p.max_flow_mag {
        let unit = [m[0] / mag, m[1] / mag];
        let clipped = [
            unit[0] * p.max_flow_mag * step.interval,
            unit[1] * p.max_flow_mag * step.interval,
        ];
        [clipped[0] / scale.dy, clipped[1] / scale.dx]
    } else {
        shift
    }
}

fn correct_shift(
    local: [f64; 2],
    last_heads: Option<[f64; 2]>,
    global: [f64; 2],
    scale: Scale,
    step: Step,
    p: &Params,
) -> ([f64; 2], [f64; 2], u8) {
    // (a + b) / 2 rounds like numpy's mean of two values; midpoint() may not
    #[allow(clippy::manual_midpoint)]
    let mean = |a: [f64; 2], b: [f64; 2]| [(a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0];
    let (shift, case) = match last_heads {
        None => {
            if shifts_disagree(local, global, scale, step, p) {
                (global, 0)
            } else {
                (mean(local, global), 1)
            }
        }
        Some(heads) => {
            if shifts_disagree(local, heads, scale, step, p) {
                if shifts_disagree(local, global, scale, step, p) {
                    (heads, 2)
                } else {
                    (local, 3)
                }
            } else {
                (mean(local, heads), 4)
            }
        }
    };
    ([round_to(shift[0], 2), round_to(shift[1], 2)], global, case)
}

/// Phase correlation of the area around an object.
#[allow(clippy::too_many_arguments)]
fn ambient_flow(
    shape: &ObjectShape,
    image1: &[u32],
    image2: &[u32],
    grid: &RegularGrid,
    scale: Scale,
    p: &Params,
    fft: &FftCache,
    legacy: bool,
) -> Option<[f64; 2]> {
    let margin_r = p.flow_margin / scale.dy;
    let margin_c = p.flow_margin / scale.dx;
    let lb_r = ((shape.center[0] - shape.radius - margin_r) as i64).max(0);
    let ub_r = ((shape.center[0] + shape.radius + margin_r) as i64).min(grid.rows as i64);
    let lb_c = ((shape.center[1] - shape.radius - margin_c) as i64).max(0);
    let ub_c = ((shape.center[1] + shape.radius + margin_c) as i64).min(grid.cols as i64);
    // python slices [lb:ub + 1] stop at the end of the grid
    let end_r = (ub_r + 1).min(grid.rows as i64);
    let end_c = (ub_c + 1).min(grid.cols as i64);
    if lb_r >= end_r || lb_c >= end_c {
        return None;
    }
    let (rows, cols) = ((end_r - lb_r) as usize, (end_c - lb_c) as usize);
    let mut r1 = Vec::with_capacity(rows * cols);
    let mut r2 = Vec::with_capacity(rows * cols);
    for r in lb_r as usize..end_r as usize {
        let start = r * grid.cols + lb_c as usize;
        let stop = r * grid.cols + end_c as usize;
        r1.extend(
            image1[start..stop]
                .iter()
                .map(|&l| f64::from(u8::from(l != 0))),
        );
        r2.extend(
            image2[start..stop]
                .iter()
                .map(|&l| f64::from(u8::from(l != 0))),
        );
    }
    if legacy {
        return fft.flow_vector(&r1, &r2, rows, cols, false);
    }
    if !r1.contains(&1.0) || !r2.contains(&1.0) {
        return None;
    }
    let (s1, s2) = (fft.spectrum(&r1, rows, cols), fft.spectrum(&r2, rows, cols));
    fft.shift(&s1, &s2, Smoothing::Spectral, PeakConvention::Exact)
}

fn size_change(size1: f64, size2: f64) -> f64 {
    if size1 < 5.0 && size2 < 5.0 {
        0.0
    } else if size1 >= size2 {
        size1 / size2 - 1.0
    } else {
        size2 / size1 - 1.0
    }
}

/// Everything known about one frame for the matching.
#[derive(Debug, Clone, Copy)]
pub struct Frame<'a> {
    /// Object label of every cell.
    pub labels: &'a [u32],
    /// The objects and their shapes.
    pub objects: &'a Objects,
}

/// Disparities of all objects of `frame1` to the objects of `frame2`.
///
/// Returns the `n1 x max(n1, n2)` disparity matrix (stored as `f32` like the
/// Python version) and the shift record of every object of `frame1`.
/// `last_heads(i)` gives the last heading of object `i` of `frame1`.
/// `global_shift` is clipped to `max_flow_mag` with the mean cell size;
/// the lengths around an object use the cell size at its centre.
#[allow(clippy::too_many_arguments)]
#[must_use]
pub fn disparities(
    frame1: Frame<'_>,
    frame2: Frame<'_>,
    grid: &RegularGrid,
    spacing: &Spacing,
    global_shift: [f64; 2],
    last_heads: &(dyn Fn(usize) -> Option<[f64; 2]> + Sync),
    step: Step,
    p: &Params,
    fft: &FftCache,
    legacy: bool,
) -> (Vec<f32>, Vec<ShiftRecord>) {
    let n1 = frame1.objects.len();
    let n2 = frame2.objects.len();
    let width = n1.max(n2);
    let global = clip_shift(global_shift, spacing.mean(), step, p);
    let rows: Vec<(Vec<f32>, ShiftRecord)> = (0..n1)
        .into_par_iter()
        .map(|i| {
            let shape = &frame1.objects.shapes[i];
            let scale = spacing.at_row(shape.center[0]);
            let flow = ambient_flow(
                shape,
                frame1.labels,
                frame2.labels,
                grid,
                scale,
                p,
                fft,
                legacy,
            );
            let local = flow.unwrap_or(global_shift);
            let heads = last_heads(i);
            let (shift, global, case) = correct_shift(local, heads, global, scale, step, p);
            let record = ShiftRecord {
                corrected: shift,
                global,
                last_heads: heads,
                phase: local,
                case,
                no_local_flow: flow.is_none(),
            };
            let mut row = vec![LARGE_NUM as f32; width];
            // search box around the predicted centre
            let pred = [shape.center[0] + shift[0], shape.center[1] + shift[1]];
            let rr = p.search_margin / scale.dy;
            let rc = p.search_margin / scale.dx;
            let x1 = ((pred[0] - rr) as i64).max(0);
            let x2 = ((pred[0] + rr + 1.0) as i64).min(grid.rows as i64);
            let y1 = ((pred[1] - rc) as i64).max(0);
            let y2 = ((pred[1] + rc + 1.0) as i64).min(grid.cols as i64);
            if x2 - x1 < 5 || y2 - y1 < 5 {
                return (row, record);
            }
            let mut found: Vec<u32> = Vec::new();
            for r in x1 as usize..x2 as usize {
                let start = r * grid.cols;
                found.extend(
                    frame2.labels[start + y1 as usize..start + y2 as usize]
                        .iter()
                        .copied()
                        .filter(|&l| l != 0),
                );
            }
            found.sort_unstable();
            found.dedup();
            for &target in &found {
                let t = &frame2.objects.shapes[target as usize - 1];
                let d = dist(t.center, pred) + size_change(t.area as f64, shape.area as f64);
                let d = if d > p.max_disparity { LARGE_NUM } else { d };
                row[target as usize - 1] = d as f32;
            }
            (row, record)
        })
        .collect();
    let mut matrix = Vec::with_capacity(n1 * width);
    let mut records = Vec::with_capacity(n1);
    for (row, record) in rows {
        matrix.extend(row);
        records.push(record);
    }
    (matrix, records)
}

/// The partner of every object of the first frame: `id2 = 0` if none.
///
/// # Examples
///
/// ```
/// use tintx_core::tint::{match_pairs, Params};
///
/// // object 1 fits object 2 well, object 2 has no partner (1000)
/// let matrix = [50.0_f32, 2.0, 1000.0, 1000.0];
/// assert_eq!(match_pairs(&matrix, 2, 2, &Params::default()), vec![2, 0]);
/// ```
///
/// # Panics
///
/// Panics if `matrix` is not `n1 x width` or contains NaN.
#[must_use]
pub fn match_pairs(matrix: &[f32], n1: usize, width: usize, p: &Params) -> Vec<u32> {
    let cost: Vec<f64> = matrix.iter().map(|&v| f64::from(v)).collect();
    let cols = assign(&cost, n1, width).expect("disparities are finite");
    cols.into_iter()
        .enumerate()
        .map(|(row, col)| match col {
            Some(c) if f64::from(matrix[row * width + c]) <= p.max_disparity => c as u32 + 1,
            _ => 0,
        })
        .collect()
}
