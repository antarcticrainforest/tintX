//! Regular 2-D grids.
//!
//! Cells of a regular grid are stored row by row (`cell = row * cols + col`),
//! the layout of a C-ordered numpy array of shape `(rows, cols)`. Two cells
//! are neighbours if they share an edge (4-connectivity), the default
//! structure of `scipy.ndimage.label`.
//!
//! An axis can be *periodic*: the last column (row) is then a neighbour of
//! the first, as for global longitudes or the doubly periodic domains of
//! idealised simulations. Objects, search boxes and windows continue across
//! the edge, and distances along the axis are the shorter way round.

use crate::label::Topology;

/// Axis of the rows (`y`, the slow axis).
pub const ROWS: usize = 0;
/// Axis of the columns (`x`, the fast axis).
pub const COLS: usize = 1;

/// A regular grid of `rows x cols` cells in row-major order.
///
/// # Examples
///
/// ```
/// use tintx_core::grid::RegularGrid;
/// use tintx_core::label::Topology;
///
/// let grid = RegularGrid::new(2, 3);
/// assert_eq!(grid.len(), 6);
/// assert_eq!(grid.cell(1, 2), 5);
/// assert_eq!(grid.row_col(4), (1, 1));
///
/// // the neighbours of cell 4 with a smaller number: left and above
/// let mut prior = Vec::new();
/// grid.for_each_prior_neighbour(4, &mut |n| prior.push(n));
/// assert_eq!(prior, vec![3, 1]);
/// ```
///
/// With periodic columns the last cell of a row touches the first:
///
/// ```
/// use tintx_core::grid::RegularGrid;
/// use tintx_core::label::Topology;
///
/// let grid = RegularGrid::new(2, 4).with_periodic(false, true);
/// let mut prior = Vec::new();
/// grid.for_each_prior_neighbour(7, &mut |n| prior.push(n));
/// assert_eq!(prior, vec![6, 3, 4]); // left, above, first cell of the row
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RegularGrid {
    /// Number of rows (the slow, `y` axis).
    pub rows: usize,
    /// Number of columns (the fast, `x` axis).
    pub cols: usize,
    /// Periodic axes: `[rows, cols]`.
    pub periodic: [bool; 2],
}

impl RegularGrid {
    /// A grid with `rows` rows and `cols` columns, not periodic.
    #[must_use]
    pub fn new(rows: usize, cols: usize) -> Self {
        Self {
            rows,
            cols,
            periodic: [false, false],
        }
    }

    /// The same grid with periodic rows (`y`) and/or columns (`x`).
    #[must_use]
    pub fn with_periodic(mut self, rows: bool, cols: bool) -> Self {
        self.periodic = [rows, cols];
        self
    }

    /// `true` if any axis is periodic.
    #[must_use]
    pub fn is_periodic(&self) -> bool {
        self.periodic[ROWS] || self.periodic[COLS]
    }

    /// Number of cells along `axis` ([`ROWS`] or [`COLS`]).
    #[must_use]
    pub fn size(&self, axis: usize) -> usize {
        if axis == ROWS { self.rows } else { self.cols }
    }

    /// Cell number of `(row, col)`.
    #[must_use]
    pub fn cell(&self, row: usize, col: usize) -> usize {
        row * self.cols + col
    }

    /// Row and column of a cell.
    #[must_use]
    pub fn row_col(&self, cell: usize) -> (usize, usize) {
        (cell / self.cols, cell % self.cols)
    }

    /// Index `i` along `axis` as a grid index: wrapped on a periodic axis,
    /// `None` outside the grid otherwise.
    ///
    /// ```
    /// use tintx_core::grid::{RegularGrid, COLS};
    ///
    /// let grid = RegularGrid::new(3, 10);
    /// assert_eq!(grid.wrap(COLS, -1), None);
    /// assert_eq!(grid.with_periodic(false, true).wrap(COLS, -1), Some(9));
    /// ```
    #[must_use]
    pub fn wrap(&self, axis: usize, i: i64) -> Option<usize> {
        let n = self.size(axis) as i64;
        if self.periodic[axis] {
            Some(i.rem_euclid(n) as usize)
        } else {
            (0..n).contains(&i).then_some(i as usize)
        }
    }

    /// A position along `axis` moved into `0..n` on a periodic axis.
    #[must_use]
    pub fn normalise(&self, axis: usize, x: f64) -> f64 {
        if self.periodic[axis] {
            let n = self.size(axis) as f64;
            let v = x.rem_euclid(n);
            if v >= n { 0.0 } else { v }
        } else {
            x
        }
    }

    /// The difference `d` of two positions along `axis`, the shorter way
    /// round on a periodic axis.
    ///
    /// ```
    /// use tintx_core::grid::{RegularGrid, COLS};
    ///
    /// let grid = RegularGrid::new(3, 360).with_periodic(false, true);
    /// assert_eq!(grid.delta(COLS, 358.0), -2.0);  // from 359 to 1: 2 east
    /// assert_eq!(grid.delta(COLS, -2.0), -2.0);
    /// assert_eq!(RegularGrid::new(3, 360).delta(COLS, 358.0), 358.0);
    /// ```
    #[must_use]
    pub fn delta(&self, axis: usize, d: f64) -> f64 {
        if self.periodic[axis] {
            let n = self.size(axis) as f64;
            let w = d.rem_euclid(n);
            if w > n / 2.0 { w - n } else { w }
        } else {
            d
        }
    }

    /// Grid indices along `axis` from `lo` to `hi` (exclusive). Without
    /// periodicity the range is cut at the grid edges (`lo` and `hi` are
    /// truncated like Python's `int`); on a periodic axis it wraps around
    /// and holds at most the whole axis once.
    ///
    /// ```
    /// use tintx_core::grid::{RegularGrid, COLS};
    ///
    /// let grid = RegularGrid::new(1, 6);
    /// assert_eq!(grid.span(COLS, -1.5, 2.0), vec![0, 1]);
    /// let periodic = grid.with_periodic(false, true);
    /// assert_eq!(periodic.span(COLS, -1.5, 2.0), vec![4, 5, 0, 1]);
    /// assert_eq!(periodic.span(COLS, -10.0, 10.0).len(), 6);
    /// ```
    #[must_use]
    pub fn span(&self, axis: usize, lo: f64, hi: f64) -> Vec<usize> {
        let n = self.size(axis) as i64;
        if self.periodic[axis] {
            let (a, b) = (lo.floor() as i64, hi.floor() as i64);
            let b = b.min(a + n);
            (a..b).map(|i| i.rem_euclid(n) as usize).collect()
        } else {
            let (a, b) = ((lo as i64).max(0), (hi as i64).min(n));
            (a..b).map(|i| i as usize).collect()
        }
    }

    /// Thresholds that unwrap a set of cells across the periodic edges:
    /// indices below `t[axis]` belong after the end of the axis (add the
    /// axis length). The set is cut at its largest gap, so an object on the
    /// edge becomes one piece. `[0, 0]` without periodicity.
    ///
    /// ```
    /// use tintx_core::grid::RegularGrid;
    ///
    /// let grid = RegularGrid::new(1, 10).with_periodic(false, true);
    /// // columns 8, 9, 0, 1: an object on the edge; columns 0 and 1 move to 10 and 11
    /// assert_eq!(grid.unwrap_thresholds(&[0, 1, 8, 9]), [0, 8]);
    /// assert_eq!(grid.unwrap_thresholds(&[3, 4, 5]), [0, 0]);
    /// ```
    #[must_use]
    pub fn unwrap_thresholds(&self, cells: &[u32]) -> [usize; 2] {
        let mut t = [0, 0];
        for axis in [ROWS, COLS] {
            if !self.periodic[axis] || cells.is_empty() {
                continue;
            }
            let n = self.size(axis);
            let mut seen = vec![false; n];
            for &c in cells {
                let (r, k) = self.row_col(c as usize);
                seen[if axis == ROWS { r } else { k }] = true;
            }
            let used: Vec<usize> = (0..n).filter(|&i| seen[i]).collect();
            if used.len() == n {
                continue;
            }
            // the gap across the edge, then the largest gap inside
            let mut best = used[0] + n - used[used.len() - 1];
            for w in used.windows(2) {
                if w[1] - w[0] > best {
                    best = w[1] - w[0];
                    t[axis] = w[1];
                }
            }
        }
        t
    }

    /// Row and column of `cell` after unwrapping with `t` (see
    /// [`RegularGrid::unwrap_thresholds`]): values in `0..2n`.
    #[must_use]
    pub fn unwrapped(&self, cell: usize, t: [usize; 2]) -> (usize, usize) {
        let (r, c) = self.row_col(cell);
        (
            if r < t[ROWS] { r + self.rows } else { r },
            if c < t[COLS] { c + self.cols } else { c },
        )
    }
}

impl Topology for RegularGrid {
    fn len(&self) -> usize {
        self.rows * self.cols
    }

    fn for_each_prior_neighbour(&self, cell: usize, f: &mut dyn FnMut(usize)) {
        let (row, col) = (cell / self.cols, cell % self.cols);
        if col != 0 {
            f(cell - 1);
        }
        if row != 0 {
            f(cell - self.cols);
        }
        // across the periodic edges (more than 2 cells: else they already touch)
        if self.periodic[COLS] && self.cols > 2 && col == self.cols - 1 {
            f(cell - col);
        }
        if self.periodic[ROWS] && self.rows > 2 && row == self.rows - 1 {
            f(col);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::label::label;

    #[test]
    fn objects_join_across_the_edges() {
        // a 4 x 5 grid: an object in the corners touches itself across both edges
        let mut mask = vec![false; 20];
        for c in [0, 4, 15, 19] {
            mask[c] = true;
        }
        let grid = RegularGrid::new(4, 5);
        assert_eq!(label(&grid, &mask).count, 4);
        assert_eq!(label(&grid.with_periodic(false, true), &mask).count, 2);
        assert_eq!(label(&grid.with_periodic(true, false), &mask).count, 2);
        assert_eq!(label(&grid.with_periodic(true, true), &mask).count, 1);
    }

    #[test]
    fn unwrap_picks_the_largest_gap() {
        let grid = RegularGrid::new(10, 1).with_periodic(true, false);
        // rows 0, 1 and 9 (one gap of 7 rows inside): rows 0, 1 move after 9
        assert_eq!(grid.unwrap_thresholds(&[0, 1, 9]), [9, 0]);
        // a full ring is not cut
        let all: Vec<u32> = (0..10).collect();
        assert_eq!(grid.unwrap_thresholds(&all), [0, 0]);
        assert_eq!(grid.unwrapped(1, [9, 0]), (11, 0));
    }

    #[test]
    fn parallel_labelling_joins_across_the_edges() {
        // large enough for the parallel labelling: a band in the first and
        // the last column of every row is one object with periodic columns
        let (rows, cols) = (600, 500);
        let mut mask = vec![false; rows * cols];
        for r in 0..rows {
            mask[r * cols] = true;
            mask[r * cols + cols - 1] = true;
        }
        let grid = RegularGrid::new(rows, cols);
        assert_eq!(label(&grid, &mask).count, 2);
        assert_eq!(label(&grid.with_periodic(false, true), &mask).count, 1);
    }
}
