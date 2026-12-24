//! Nested `HEALPix` grids, global or a regional subset of cells.
//!
//! Cells of a [`HealpixGrid`] are numbered `0..len()` in the order of their
//! nested index, so a data array of a `HEALPix` Zarr store (cells sorted by
//! index) maps one to one onto the grid. Two cells are neighbours if they
//! share an edge (4-connectivity, as on the regular grid).

use crate::label::Topology;
use cdshealpix::compass_point::MainWind;
use cdshealpix::nested;
use thiserror::Error;

/// Mean radius of the Earth in metres (same as [`crate::spacing::EARTH_RADIUS`]).
pub const EARTH_RADIUS: f64 = crate::spacing::EARTH_RADIUS;

/// Deepest level supported (cdshealpix limit).
pub const MAX_DEPTH: u8 = 29;

/// Errors of [`HealpixGrid`].
#[derive(Debug, Error, PartialEq, Eq)]
pub enum HealpixError {
    /// The depth (refinement level) is too large.
    #[error("depth {0} is larger than {MAX_DEPTH}")]
    Depth(u8),
    /// Cell indices must increase strictly.
    #[error("cell indices must increase strictly (at position {0})")]
    Order(usize),
    /// A cell index is not a cell of the level.
    #[error("cell index {0} is not a cell of depth {1}")]
    Cell(u64, u8),
}

/// Spread the lower 32 bits of `v` to the even bits.
fn spread(v: u64) -> u64 {
    let mut x = v & 0xFFFF_FFFF;
    x = (x | (x << 16)) & 0x0000_FFFF_0000_FFFF;
    x = (x | (x << 8)) & 0x00FF_00FF_00FF_00FF;
    x = (x | (x << 4)) & 0x0F0F_0F0F_0F0F_0F0F;
    x = (x | (x << 2)) & 0x3333_3333_3333_3333;
    (x | (x << 1)) & 0x5555_5555_5555_5555
}

/// Inverse of [`spread`]: the even bits of `v`.
fn compact(v: u64) -> u64 {
    let mut x = v & 0x5555_5555_5555_5555;
    x = (x | (x >> 1)) & 0x3333_3333_3333_3333;
    x = (x | (x >> 2)) & 0x0F0F_0F0F_0F0F_0F0F;
    x = (x | (x >> 4)) & 0x00FF_00FF_00FF_00FF;
    x = (x | (x >> 8)) & 0x0000_FFFF_0000_FFFF;
    (x | (x >> 16)) & 0xFFFF_FFFF
}

/// A nested `HEALPix` grid: all cells of a level or a sorted subset.
///
/// # Examples
///
/// ```
/// use tintx_core::healpix::HealpixGrid;
/// use tintx_core::label::{label, Topology};
///
/// let grid = HealpixGrid::global(2).unwrap();
/// assert_eq!(grid.len(), 12 * 16);
/// // every cell has exactly 4 edge neighbours
/// assert_eq!(grid.neighbours(17).len(), 4);
///
/// // a regional grid from a list of nested indices
/// let region = HealpixGrid::new(2, vec![0, 1, 2, 3, 100]).unwrap();
/// assert_eq!(region.index_of(100), Some(4));
/// // cells 0..4 are the four children of one level-1 cell: one object
/// let l = label(&region, &[true, true, true, true, true]);
/// assert_eq!(l.labels, vec![1, 1, 1, 1, 2]);
/// ```
#[derive(Debug, Clone)]
pub struct HealpixGrid {
    depth: u8,
    /// Nested indices of the cells, increasing; empty for a global grid.
    cells: Vec<u64>,
    n_hash: u64,
}

impl HealpixGrid {
    /// All cells of a level.
    ///
    /// # Errors
    ///
    /// [`HealpixError::Depth`] if `depth` is larger than [`MAX_DEPTH`].
    pub fn global(depth: u8) -> Result<Self, HealpixError> {
        if depth > MAX_DEPTH {
            return Err(HealpixError::Depth(depth));
        }
        Ok(Self {
            depth,
            cells: Vec::new(),
            n_hash: nested::n_hash(depth),
        })
    }

    /// The cells `cells` (nested indices, increasing) of a level.
    ///
    /// # Errors
    ///
    /// [`HealpixError::Depth`], [`HealpixError::Order`] if the indices do not
    /// increase strictly and [`HealpixError::Cell`] for an index outside the
    /// level.
    pub fn new(depth: u8, cells: Vec<u64>) -> Result<Self, HealpixError> {
        let mut grid = Self::global(depth)?;
        if let Some(i) = cells.windows(2).position(|w| w[0] >= w[1]) {
            return Err(HealpixError::Order(i + 1));
        }
        if let Some(&c) = cells.last().filter(|&&c| c >= grid.n_hash) {
            return Err(HealpixError::Cell(c, depth));
        }
        if cells.len() as u64 != grid.n_hash {
            grid.cells = cells;
        }
        Ok(grid)
    }

    /// Number of cells (same as [`Topology::len`]).
    #[must_use]
    pub fn len_cells(&self) -> usize {
        Topology::len(self)
    }

    /// The refinement level.
    #[must_use]
    pub fn depth(&self) -> u8 {
        self.depth
    }

    /// `true` if the grid covers the whole sphere.
    #[must_use]
    pub fn is_global(&self) -> bool {
        self.cells.is_empty()
    }

    /// Nested index of cell `i`.
    #[must_use]
    pub fn hash(&self, i: usize) -> u64 {
        if self.is_global() {
            i as u64
        } else {
            self.cells[i]
        }
    }

    /// Position of the cell with nested index `hash`, if it is in the grid.
    #[must_use]
    pub fn index_of(&self, hash: u64) -> Option<usize> {
        if self.is_global() {
            (hash < self.n_hash).then_some(hash as usize)
        } else {
            self.cells.binary_search(&hash).ok()
        }
    }

    /// Longitude and latitude (radians) of the centre of cell `i`.
    #[must_use]
    pub fn center(&self, i: usize) -> (f64, f64) {
        nested::center(self.depth, self.hash(i))
    }

    /// Position of the cell that contains the point `p` (a unit vector), if
    /// it is in the grid.
    #[must_use]
    pub fn index_at(&self, p: [f64; 3]) -> Option<usize> {
        let [x, y, z] = p;
        let lon = y.atan2(x).rem_euclid(std::f64::consts::TAU);
        let lat = z.clamp(-1.0, 1.0).asin();
        self.index_of(nested::hash(self.depth, lon, lat))
    }

    /// Unit vector of the centre of cell `i`.
    #[must_use]
    pub fn unit_vector(&self, i: usize) -> [f64; 3] {
        let (lon, lat) = self.center(i);
        [lat.cos() * lon.cos(), lat.cos() * lon.sin(), lat.sin()]
    }

    /// Area of one cell in km² (all cells have the same area).
    #[must_use]
    pub fn cell_area_km2(&self) -> f64 {
        4.0 * std::f64::consts::PI * EARTH_RADIUS * EARTH_RADIUS / self.n_hash as f64 / 1e6
    }

    /// Typical size of a cell in metres (square root of its area).
    #[must_use]
    pub fn cell_size(&self) -> f64 {
        (self.cell_area_km2() * 1e6).sqrt()
    }

    /// Nested indices of the 4 edge neighbours of nested index `hash` (on
    /// the whole sphere, whether or not they are in the grid).
    ///
    /// # Panics
    ///
    /// Never for a valid index (edge neighbours always exist).
    #[must_use]
    pub fn edge_neighbours(&self, hash: u64) -> [u64; 4] {
        let d = u32::from(self.depth);
        let nside = 1u64 << d;
        let base = hash >> (2 * d);
        let local = hash & ((1u64 << (2 * d)) - 1);
        let (x, y) = (compact(local), compact(local >> 1));
        if x > 0 && x + 1 < nside && y > 0 && y + 1 < nside {
            let at = |x: u64, y: u64| (base << (2 * d)) | spread(x) | (spread(y) << 1);
            return [at(x - 1, y), at(x + 1, y), at(x, y - 1), at(x, y + 1)];
        }
        // border of a base cell: ask cdshealpix
        let map = nested::neighbours(self.depth, hash, false);
        let get = |w: MainWind| *map.get(w).expect("edge neighbours always exist");
        [
            get(MainWind::SW),
            get(MainWind::NE),
            get(MainWind::SE),
            get(MainWind::NW),
        ]
    }

    /// Nested indices of all neighbours of `hash`, across edges and corners
    /// (8, or 7 at the corners of the base cells), on the whole sphere.
    #[must_use]
    pub fn all_neighbours(&self, hash: u64) -> Vec<u64> {
        let d = u32::from(self.depth);
        let nside = 1u64 << d;
        let base = hash >> (2 * d);
        let local = hash & ((1u64 << (2 * d)) - 1);
        let (x, y) = (compact(local), compact(local >> 1));
        if x > 0 && x + 1 < nside && y > 0 && y + 1 < nside {
            let at = |x: u64, y: u64| (base << (2 * d)) | spread(x) | (spread(y) << 1);
            return vec![
                at(x - 1, y - 1),
                at(x - 1, y),
                at(x - 1, y + 1),
                at(x, y - 1),
                at(x, y + 1),
                at(x + 1, y - 1),
                at(x + 1, y),
                at(x + 1, y + 1),
            ];
        }
        nested::neighbours(self.depth, hash, false).values_vec()
    }

    /// Positions of the edge neighbours of cell `i` that are in the grid.
    #[must_use]
    pub fn neighbours(&self, i: usize) -> Vec<usize> {
        self.edge_neighbours(self.hash(i))
            .iter()
            .filter_map(|&h| self.index_of(h))
            .collect()
    }
}

impl Topology for HealpixGrid {
    fn len(&self) -> usize {
        if self.is_global() {
            self.n_hash as usize
        } else {
            self.cells.len()
        }
    }

    fn for_each_prior_neighbour(&self, cell: usize, f: &mut dyn FnMut(usize)) {
        let hash = self.hash(cell);
        for nb in self.edge_neighbours(hash) {
            // neighbours with a smaller index come first in the grid
            if nb < hash {
                if let Some(j) = self.index_of(nb) {
                    f(j);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spread_and_compact_are_inverse() {
        for v in [0u64, 1, 2, 3, 1023, 0xFFFF_FFFF, 123_456_789] {
            assert_eq!(compact(spread(v)), v);
        }
        assert_eq!(spread(0b11), 0b101);
    }

    #[test]
    fn edge_neighbours_match_cdshealpix() {
        for depth in [1u8, 3, 6, 10] {
            let grid = HealpixGrid::global(depth).unwrap();
            let n = nested::n_hash(depth);
            let step = (n / 5000).max(1);
            for hash in (0..n).step_by(step as usize) {
                let map = nested::neighbours(depth, hash, false);
                let mut expected: Vec<u64> =
                    [MainWind::SW, MainWind::NE, MainWind::SE, MainWind::NW]
                        .iter()
                        .map(|&w| *map.get(w).unwrap())
                        .collect();
                let mut got = grid.edge_neighbours(hash).to_vec();
                expected.sort_unstable();
                got.sort_unstable();
                assert_eq!(got, expected, "depth {depth} cell {hash}");
            }
        }
    }

    #[test]
    fn all_neighbours_match_cdshealpix() {
        for depth in [1u8, 4, 7] {
            let grid = HealpixGrid::global(depth).unwrap();
            let n = 12 * 4u64.pow(u32::from(depth));
            for hash in (0..n).step_by(((n / 997) as usize).max(1)) {
                let mut ours = grid.all_neighbours(hash);
                let mut theirs = nested::neighbours(depth, hash, false).values_vec();
                ours.sort_unstable();
                theirs.sort_unstable();
                assert_eq!(ours, theirs, "depth {depth} hash {hash}");
            }
        }
    }

    #[test]
    fn neighbourhood_is_symmetric() {
        let grid = HealpixGrid::global(4).unwrap();
        for i in 0..grid.len() {
            for j in grid.neighbours(i) {
                assert!(grid.neighbours(j).contains(&i), "{i} -> {j}");
            }
        }
    }

    #[test]
    fn regional_grid_checks_input() {
        assert_eq!(
            HealpixGrid::new(1, vec![3, 2]).unwrap_err(),
            HealpixError::Order(1)
        );
        assert_eq!(
            HealpixGrid::new(1, vec![3, 48]).unwrap_err(),
            HealpixError::Cell(48, 1)
        );
        assert!(HealpixGrid::new(1, (0..48).collect()).unwrap().is_global());
    }

    #[test]
    fn cell_area_sums_to_the_sphere() {
        let grid = HealpixGrid::global(5).unwrap();
        let total = grid.cell_area_km2() * grid.len() as f64;
        assert!(
            (total - 4.0 * std::f64::consts::PI * EARTH_RADIUS * EARTH_RADIUS / 1e6).abs() < 1.0
        );
    }
}
