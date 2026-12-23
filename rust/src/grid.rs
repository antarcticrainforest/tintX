//! Regular 2-D grids.
//!
//! Cells of a regular grid are stored row by row (`cell = row * cols + col`),
//! the layout of a C-ordered numpy array of shape `(rows, cols)`. Two cells
//! are neighbours if they share an edge (4-connectivity), the default
//! structure of `scipy.ndimage.label`.

use crate::label::Topology;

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
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RegularGrid {
    /// Number of rows (the slow, `y` axis).
    pub rows: usize,
    /// Number of columns (the fast, `x` axis).
    pub cols: usize,
}

impl RegularGrid {
    /// A grid with `rows` rows and `cols` columns.
    #[must_use]
    pub fn new(rows: usize, cols: usize) -> Self {
        Self { rows, cols }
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
}

impl Topology for RegularGrid {
    fn len(&self) -> usize {
        self.rows * self.cols
    }

    fn for_each_prior_neighbour(&self, cell: usize, f: &mut dyn FnMut(usize)) {
        if cell % self.cols != 0 {
            f(cell - 1);
        }
        if cell >= self.cols {
            f(cell - self.cols);
        }
    }
}
