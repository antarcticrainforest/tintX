//! Objects of a labelled regular grid and their shape statistics.
//!
//! All statistics are computed in one pass over the labels: the cells of
//! every object are grouped (in raster order, like `np.argwhere`) and the
//! medians, centroids and bounding boxes follow from these lists. The
//! Python version searched the whole image once per object and statistic.

use crate::grid::{COLS, ROWS, RegularGrid};
use crate::label::Labels;
use crate::numeric::round_to;
use rayon::prelude::*;

/// Shape statistics of one object on a regular grid.
///
/// Positions are `[row, col]` in grid indices. On a periodic axis the
/// object is unwrapped across the edge first (see
/// [`RegularGrid::unwrap_thresholds`]): the median, centre and centroid are
/// then moved back into the grid, the bounding box is not (its last row or
/// column may lie beyond the edge, up to twice the axis length).
#[derive(Debug, Clone, PartialEq)]
pub struct ObjectShape {
    /// Number of cells.
    pub area: usize,
    /// Median row and column of the cells (`np.median`, may end in `.5`).
    pub median: [f64; 2],
    /// Median rounded half to even: the object centre used for matching.
    pub center: [f64; 2],
    /// Median truncated to integers: the centre used for headings.
    pub center_int: [i64; 2],
    /// Half the larger side of the bounding box.
    pub radius: f64,
    /// Mean row and column of the cells, rounded to three decimals.
    pub centroid: [f64; 2],
    /// First and last row and column: `[row_min, row_max, col_min, col_max]`.
    pub bbox: [usize; 4],
}

/// All objects of a labelled field.
///
/// # Examples
///
/// ```
/// use tintx_core::grid::RegularGrid;
/// use tintx_core::label::label;
/// use tintx_core::objects::Objects;
///
/// let grid = RegularGrid::new(3, 4);
/// let mask = [
///     true,  true,  false, false,
///     true,  false, false, true,
///     false, false, false, true,
/// ];
/// let labels = label(&grid, &mask);
/// let objects = Objects::new(&grid, &labels);
/// assert_eq!(objects.len(), 2);
///
/// let first = &objects.shapes[0];
/// assert_eq!(first.area, 3);
/// assert_eq!(objects.cells(0), &[0, 1, 4]);
/// assert_eq!(first.median, [0.0, 0.0]);
/// assert_eq!(first.centroid, [0.333, 0.333]);
/// assert_eq!(first.bbox, [0, 1, 0, 1]);
/// assert_eq!(first.radius, 1.0);
///
/// let second = &objects.shapes[1];
/// assert_eq!(second.median, [1.5, 3.0]);
/// assert_eq!(second.center, [2.0, 3.0]);     // 1.5 rounds to even
/// assert_eq!(second.center_int, [1, 3]);     // truncated
/// ```
#[derive(Debug, Clone, Default)]
pub struct Objects {
    /// Cells of all objects, grouped by object, raster order inside a group.
    cells: Vec<u32>,
    /// Start of object `i` in `cells` is `offsets[i]`, end `offsets[i + 1]`.
    offsets: Vec<usize>,
    /// Statistics of the objects; index `i` is label `i + 1`.
    pub shapes: Vec<ObjectShape>,
}

impl Objects {
    /// Group the cells of every object and compute the statistics.
    ///
    /// # Panics
    ///
    /// Panics if the grid has more than `u32::MAX` cells.
    #[must_use]
    pub fn new(grid: &RegularGrid, labels: &Labels) -> Self {
        let n = labels.count as usize;
        let mut offsets = vec![0usize; n + 2];
        for &l in &labels.labels {
            if l != 0 {
                offsets[l as usize + 1] += 1;
            }
        }
        for i in 1..offsets.len() {
            offsets[i] += offsets[i - 1];
        }
        let mut fill = offsets.clone();
        let mut cells = vec![0u32; offsets[n + 1]];
        for (cell, &l) in labels.labels.iter().enumerate() {
            if l != 0 {
                let slot = &mut fill[l as usize];
                cells[*slot] = u32::try_from(cell).expect("grid too large");
                *slot += 1;
            }
        }
        // offsets[i + 1] is the start of label i + 1, i.e. object index i
        let offsets: Vec<usize> = offsets[1..].to_vec();
        let shapes = (0..n)
            .into_par_iter()
            .map(|i| shape(grid, &cells[offsets[i]..offsets[i + 1]]))
            .collect();
        Self {
            cells,
            offsets,
            shapes,
        }
    }

    /// Number of objects.
    #[must_use]
    pub fn len(&self) -> usize {
        self.shapes.len()
    }

    /// `true` if there are no objects.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.shapes.is_empty()
    }

    /// Cells of object `index` (label `index + 1`) in raster order.
    #[must_use]
    pub fn cells(&self, index: usize) -> &[u32] {
        &self.cells[self.offsets[index]..self.offsets[index + 1]]
    }
}

/// Median of a sorted list of integers, like `np.median`.
#[allow(clippy::manual_midpoint)]
fn median_sorted(sorted: &[usize]) -> f64 {
    let n = sorted.len();
    if n % 2 == 1 {
        sorted[n / 2] as f64
    } else {
        // rounds like numpy's median of an even count (not midpoint())
        (sorted[n / 2 - 1] as f64 + sorted[n / 2] as f64) / 2.0
    }
}

fn shape(grid: &RegularGrid, cells: &[u32]) -> ObjectShape {
    let n = cells.len();
    let t = grid.unwrap_thresholds(cells);
    let (mut rows, mut cols): (Vec<usize>, Vec<usize>) =
        cells.iter().map(|&c| grid.unwrapped(c as usize, t)).unzip();
    let (row_sum, col_sum) = rows
        .iter()
        .zip(&cols)
        .fold((0usize, 0usize), |(a, b), (&r, &c)| (a + r, b + c));
    // rows are in raster order unless the object was unwrapped along them
    if t[ROWS] != 0 {
        rows.sort_unstable();
    }
    let bbox = [
        rows[0],
        rows[n - 1],
        *cols.iter().min().expect("objects are not empty"),
        *cols.iter().max().expect("objects are not empty"),
    ];
    cols.sort_unstable();
    let median = [median_sorted(&rows), median_sorted(&cols)];
    let xlength = bbox[1] - bbox[0] + 1;
    let ylength = bbox[3] - bbox[2] + 1;
    let back = |axis: usize, x: f64| grid.normalise(axis, x);
    let back_int = |axis: usize, x: i64| {
        if grid.periodic[axis] {
            x.rem_euclid(grid.size(axis) as i64)
        } else {
            x
        }
    };
    ObjectShape {
        area: n,
        median: [back(ROWS, median[0]), back(COLS, median[1])],
        center: [
            back(ROWS, median[0].round_ties_even()),
            back(COLS, median[1].round_ties_even()),
        ],
        center_int: [
            back_int(ROWS, median[0] as i64),
            back_int(COLS, median[1] as i64),
        ],
        radius: xlength.max(ylength) as f64 / 2.0,
        centroid: [
            back(ROWS, round_to(row_sum as f64 / n as f64, 3)),
            back(COLS, round_to(col_sum as f64 / n as f64, 3)),
        ],
        bbox,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::label::label;

    #[test]
    fn an_object_on_the_edge_is_one_piece() {
        // columns 8, 9, 0, 1 of a 1 x 10 periodic grid
        let grid = RegularGrid::new(1, 10).with_periodic(false, true);
        let mask = [
            true, true, false, false, false, false, false, false, true, true,
        ];
        let o = Objects::new(&grid, &label(&grid, &mask));
        assert_eq!(o.len(), 1);
        let s = &o.shapes[0];
        // unwrapped columns 8..=11: median 9.5, centroid 9.5
        assert_eq!(s.median, [0.0, 9.5]);
        assert_eq!(s.center, [0.0, 0.0]); // 9.5 -> 10 (even) -> column 0
        assert_eq!(s.center_int, [0, 9]);
        assert_eq!(s.centroid, [0.0, 9.5]);
        assert_eq!(s.bbox, [0, 0, 8, 11]);
        assert_eq!(s.radius, 2.0);
        // the same cells without periodicity: two objects
        let flat = RegularGrid::new(1, 10);
        assert_eq!(Objects::new(&flat, &label(&flat, &mask)).len(), 2);
    }
}
