//! Isolated cells: objects that are not connected to other objects and
//! have a single peak.
//!
//! A cell is isolated if the region above `iso_thresh` that contains it
//! contains no other object, and the smoothed field has at most one local
//! maximum in that region.

use crate::grid::RegularGrid;
use crate::label::{Labels, label};
use crate::numeric::{argmax, gaussian_filter_2d};
use crate::sample::Sample;

/// Value of a cell whose levels are all missing, as numpy's masked `max`
/// returns it (the default fill value of masked arrays).
const MASKED_FILL: f64 = 1e20;

/// Parameters of the isolation test.
#[derive(Debug, Clone, Copy)]
pub struct IsolationParams {
    /// Threshold of the regions that must not connect two objects.
    pub iso_thresh: f64,
    /// Standard deviation (cells) of the smoothing before the peak search.
    pub iso_smooth: f64,
    /// Minimum region size in cells.
    pub min_size: f64,
}

/// Isolation flag of every object of `objects` (index `i` is label `i + 1`).
///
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
/// let params = IsolationParams { iso_thresh: 1.0, iso_smooth: 0.5, min_size: 1.0 };
/// assert_eq!(isolated(&grid, &data, 1, &objects, &params), vec![true, true]);
///
/// for c in 12..15 {
///     data[c] = 2.0;   // below the object threshold, above iso_thresh
/// }
/// assert_eq!(isolated(&grid, &data, 1, &objects, &params), vec![false, false]);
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
    params: &IsolationParams,
) -> Vec<bool> {
    let n = grid.rows * grid.cols;
    assert_eq!(data.len(), n * levels, "data must hold `levels` fields");
    let mut result = vec![false; objects.count as usize];
    if objects.count == 0 {
        return result;
    }
    let above: Vec<bool> = (0..n)
        .map(|c| (0..levels).any(|l| !data[l * n + c].is_missing() && data[l * n + c].to_f64() > params.iso_thresh))
        .collect();
    let regions = label(grid, &above).without_small(params.min_size);
    // cells of every region in raster order
    let mut region_cells: Vec<Vec<usize>> = vec![Vec::new(); regions.count as usize];
    for (cell, &r) in regions.labels.iter().enumerate() {
        if r != 0 {
            region_cells[r as usize - 1].push(cell);
        }
    }
    let mut smooth: Option<Vec<f64>> = None;
    let mut members: Vec<u32> = Vec::new();
    for cells in &region_cells {
        members.clear();
        members.extend(cells.iter().map(|&c| objects.labels[c]).filter(|&l| l != 0));
        members.sort_unstable();
        members.dedup();
        if members.len() == 1 {
            let field = smooth.get_or_insert_with(|| {
                let max_proj: Vec<f64> = (0..n)
                    .map(|c| {
                        (0..levels)
                            .map(|l| data[l * n + c])
                            .filter(|v| !v.is_missing())
                            .map(Sample::to_f64)
                            .reduce(f64::max)
                            .unwrap_or(MASKED_FILL)
                    })
                    .collect();
                gaussian_filter_2d(&max_proj, grid.rows, grid.cols, params.iso_smooth)
            });
            result[members[0] as usize - 1] = single_max(grid, field, cells);
        } else {
            for &m in &members {
                result[m as usize - 1] = false;
            }
        }
    }
    result
}

/// `true` if at most one cell of `cells` is the maximum of its 3 x 3
/// neighbourhood in `field` (outside the grid counts as 0).
fn single_max(grid: &RegularGrid, field: &[f64], cells: &[usize]) -> bool {
    let (rows, cols) = (grid.rows as isize, grid.cols as isize);
    let at = |r: isize, c: isize| {
        if r < 0 || c < 0 || r >= rows || c >= cols {
            0.0
        } else {
            field[(r * cols + c) as usize]
        }
    };
    let mut maxima = 0;
    let mut window = [0.0; 9];
    for &cell in cells {
        let (r, c) = ((cell / grid.cols) as isize, (cell % grid.cols) as isize);
        for (k, w) in window.iter_mut().enumerate() {
            *w = at(r + k as isize / 3 - 1, c + k as isize % 3 - 1);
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
