//! Isolated cells: objects that are not connected to other objects and
//! have a single peak.
//!
//! A cell is isolated if the region above `iso_thresh` that contains it
//! contains no other object, and the smoothed field has at most one local
//! maximum in that region.

use crate::grid::{COLS, ROWS, RegularGrid};
use crate::label::{Labels, label};
use crate::numeric::{argmax, gaussian_filter_2d, gaussian_filter_window_periodic};
use crate::sample::Sample;
use rayon::prelude::*;

/// Value of a cell whose levels are all missing, as numpy's masked `max`
/// returns it (the default fill value of masked arrays).
pub const MASKED_FILL: f64 = 1e20;

/// Parameters of the isolation test.
#[derive(Debug, Clone, Copy)]
pub struct IsolationParams {
    /// Threshold of the regions that must not connect two objects.
    pub iso_thresh: f64,
    /// Standard deviation (cells) of the smoothing before the peak search.
    pub iso_smooth: f64,
    /// Minimum region size, in the unit of the cell weights.
    pub min_size: f64,
    /// Value used for cells whose levels are all missing when smoothing:
    /// [`MASKED_FILL`] in the Python version, 0 otherwise.
    pub missing: f64,
}

/// Isolation flag of every object of `objects` (index `i` is label `i + 1`).
///
/// `weight(cell)` is the size of a cell for the minimum region size (1 to
/// count cells, or the cell area in km²).
/// `data` holds `levels` fields of the grid one after another (level 0
/// first); NaN marks missing values. Objects outside every region above
/// `iso_thresh` are not isolated.
///
/// # Examples
///
/// Two separate blobs with one peak each are isolated; joining them with a
/// bridge above `iso_thresh` makes both non-isolated:
///
/// ```
/// use tintx_core::grid::RegularGrid;
/// use tintx_core::isolation::{isolated, IsolationParams};
/// use tintx_core::label::label;
///
/// let grid = RegularGrid::new(5, 9);
/// let mut data = vec![0.0_f64; 45];
/// for &c in &[10, 11, 19, 20, 15, 16, 24, 25] {
///     data[c] = 10.0;
/// }
/// data[11] = 12.0;
/// data[16] = 12.0;
/// let objects = label(&grid, &data.iter().map(|&v| v > 5.0).collect::<Vec<_>>());
/// assert_eq!(objects.count, 2);
///
/// let params = IsolationParams { iso_thresh: 1.0, iso_smooth: 0.5, min_size: 1.0, missing: 0.0 };
/// assert_eq!(isolated(&grid, &data, 1, &objects, |_| 1.0, &params), vec![true, true]);
///
/// for c in 12..15 {
///     data[c] = 2.0;   // below the object threshold, above iso_thresh
/// }
/// assert_eq!(isolated(&grid, &data, 1, &objects, |_| 1.0, &params), vec![false, false]);
/// ```
///
/// # Panics
///
/// Panics if `data` does not hold `levels` fields of the grid.
#[must_use]
pub fn isolated<T: Sample>(
    grid: &RegularGrid,
    data: &[T],
    levels: usize,
    objects: &Labels,
    weight: impl Fn(usize) -> f64 + Sync,
    params: &IsolationParams,
) -> Vec<bool> {
    let n = grid.rows * grid.cols;
    assert_eq!(data.len(), n * levels, "data must hold `levels` fields");
    let mut result = vec![false; objects.count as usize];
    if objects.count == 0 {
        return result;
    }
    let above: Vec<bool> = (0..n)
        .into_par_iter()
        .with_min_len(1 << 14)
        .map(|c| {
            (0..levels).any(|l| {
                !data[l * n + c].is_missing() && data[l * n + c].to_f64() > params.iso_thresh
            })
        })
        .collect();
    let regions = label(grid, &above).without_small_by(weight, params.min_size);
    // cells of every region in raster order
    let mut region_cells: Vec<Vec<u32>> = vec![Vec::new(); regions.count as usize];
    for (cell, &r) in regions.labels.iter().enumerate() {
        if r != 0 {
            region_cells[r as usize - 1].push(cell as u32);
        }
    }
    let max_proj = |c: usize| {
        (0..levels)
            .map(|l| data[l * n + c])
            .filter(|v| !v.is_missing())
            .map(Sample::to_f64)
            .reduce(f64::max)
            .unwrap_or(params.missing)
    };
    // regions with exactly one object need the smoothed field
    let mut candidates: Vec<(usize, u32)> = Vec::new();
    let mut members: Vec<u32> = Vec::new();
    for (k, cells) in region_cells.iter().enumerate() {
        members.clear();
        members.extend(
            cells
                .iter()
                .map(|&c| objects.labels[c as usize])
                .filter(|&l| l != 0),
        );
        members.sort_unstable();
        members.dedup();
        if members.len() == 1 {
            candidates.push((k, members[0]));
        }
    }
    // smoothed values of a window around each candidate (exactly the values
    // of the full filter); the full filter if the windows cover a lot
    // positions of the cells (unwrapped across periodic edges) and the
    // window around them: one cell more on every side, cut at the edges of
    // a non-periodic axis
    let unwrap = |cells: &[u32]| -> Vec<(i64, i64)> {
        let t = grid.unwrap_thresholds(cells);
        cells
            .iter()
            .map(|&c| {
                let (r, k) = grid.unwrapped(c as usize, t);
                (r as i64, k as i64)
            })
            .collect()
    };
    let window_of = |pos: &[(i64, i64)]| -> [i64; 4] {
        let (mut r0, mut r1, mut c0, mut c1) = (i64::MAX, i64::MIN, i64::MAX, i64::MIN);
        for &(r, k) in pos {
            r0 = r0.min(r);
            r1 = r1.max(r);
            c0 = c0.min(k);
            c1 = c1.max(k);
        }
        let cut = |lo: i64, hi: i64, axis: usize| {
            if grid.periodic[axis] {
                (lo - 1, hi + 1)
            } else {
                ((lo - 1).max(0), (hi + 1).min(grid.size(axis) as i64 - 1))
            }
        };
        let (r0, r1) = cut(r0, r1, ROWS);
        let (c0, c1) = cut(c0, c1, COLS);
        [r0, r1, c0, c1]
    };
    let positions: Vec<Vec<(i64, i64)>> = candidates
        .iter()
        .map(|&(k, _)| unwrap(&region_cells[k]))
        .collect();
    let window_cells: i64 = positions
        .iter()
        .map(|pos| {
            let [r0, r1, c0, c1] = window_of(pos);
            (r1 - r0 + 1) * (c1 - c0 + 1)
        })
        .sum();
    // the full filter reflects at the edges: only for non-periodic grids
    let full_filter = !grid.is_periodic() && window_cells as usize > n / 2;
    let full: Option<Vec<f64>> = full_filter.then(|| {
        let proj: Vec<f64> = (0..n)
            .into_par_iter()
            .with_min_len(1 << 14)
            .map(max_proj)
            .collect();
        gaussian_filter_2d(&proj, grid.rows, grid.cols, params.iso_smooth)
    });
    // regions are visited in label order; later regions overwrite earlier
    // ones like in the Python version
    let single: Vec<bool> = positions
        .par_iter()
        .with_min_len(1)
        .map(|pos| {
            if let Some(f) = &full {
                return single_max(grid, |r, c| f[r as usize * grid.cols + c as usize], pos);
            }
            let window = window_of(pos);
            let [r0, _, c0, c1] = window;
            let w = gaussian_filter_window_periodic(
                |r, c| max_proj(r * grid.cols + c),
                grid.rows,
                grid.cols,
                params.iso_smooth,
                window,
                grid.periodic,
            );
            let width = c1 - c0 + 1;
            single_max(grid, |r, c| w[((r - r0) * width + (c - c0)) as usize], pos)
        })
        .collect();
    let mut flags: Vec<Option<bool>> = vec![None; region_cells.len()];
    for (&(k, _), flag) in candidates.iter().zip(single) {
        flags[k] = Some(flag);
    }
    for (k, cells) in region_cells.iter().enumerate() {
        match flags[k] {
            Some(flag) => {
                let object = cells
                    .iter()
                    .map(|&c| objects.labels[c as usize])
                    .find(|&l| l != 0)
                    .expect("one object");
                result[object as usize - 1] = flag;
            }
            None => {
                for &c in cells {
                    let l = objects.labels[c as usize];
                    if l != 0 {
                        result[l as usize - 1] = false;
                    }
                }
            }
        }
    }
    result
}

/// `true` if at most one of the cells at `positions` is the maximum of its
/// 3 x 3 neighbourhood in the smoothed field `field(row, col)`. Outside the
/// grid counts as 0 on a non-periodic axis; on a periodic axis the
/// positions are unwrapped and the field continues.
fn single_max(
    grid: &RegularGrid,
    field: impl Fn(i64, i64) -> f64,
    positions: &[(i64, i64)],
) -> bool {
    let outside =
        |i: i64, axis: usize| !grid.periodic[axis] && (i < 0 || i >= grid.size(axis) as i64);
    let at = |r: i64, c: i64| {
        if outside(r, ROWS) || outside(c, COLS) {
            0.0
        } else {
            field(r, c)
        }
    };
    let mut maxima = 0;
    let mut window = [0.0; 9];
    for &(r, c) in positions {
        for (k, w) in window.iter_mut().enumerate() {
            *w = at(r + k as i64 / 3 - 1, c + k as i64 % 3 - 1);
        }
        if argmax(&window) == Some(4) {
            maxima += 1;
            if maxima > 1 {
                return false;
            }
        }
    }
    true
}
