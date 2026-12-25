//! Cell sizes of a regular grid in metres.
//!
//! The tuning parameters of the tracking are lengths (metres), speeds
//! (metres per second) and areas (square kilometres). [`Spacing`] converts
//! them to cells. Sizes may change from row to row, as on a
//! latitude-longitude grid.

use crate::grid::RegularGrid;
use thiserror::Error;

/// Mean radius of the Earth in metres (IUGG).
pub const EARTH_RADIUS: f64 = 6_371_008.8;

/// Errors of [`Spacing`].
#[derive(Debug, Error, PartialEq)]
pub enum SpacingError {
    /// The per-row sizes do not have one value per row.
    #[error("expected {expected} values per row, got {got}")]
    Rows {
        /// Number of rows of the grid.
        expected: usize,
        /// Values given.
        got: usize,
    },
    /// A size is not positive and finite.
    #[error("cell sizes must be positive and finite, got {0}")]
    Value(f64),
}

/// Size of one cell in metres: `dy` along the rows, `dx` along the columns.
///
/// # Examples
///
/// ```
/// use tintx_core::spacing::Scale;
///
/// let s = Scale { dy: 2000.0, dx: 500.0 };
/// assert_eq!(s.area_km2(), 1.0);
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Scale {
    /// Metres per row.
    pub dy: f64,
    /// Metres per column.
    pub dx: f64,
}

impl Scale {
    /// Area of the cell in square kilometres.
    #[must_use]
    pub fn area_km2(&self) -> f64 {
        self.dy * self.dx / 1e6
    }
}

/// Cell size of every row of a grid.
///
/// # Examples
///
/// A radar grid with 1 km cells:
///
/// ```
/// use tintx_core::spacing::Spacing;
///
/// let s = Spacing::uniform(117, 1000.0, 1000.0).unwrap();
/// assert_eq!(s.at(50).dx, 1000.0);
/// assert_eq!(s.at(50).area_km2(), 1.0);
/// ```
///
/// A 0.25 degree latitude-longitude grid: cells get narrower towards the
/// poles.
///
/// ```
/// use tintx_core::spacing::Spacing;
///
/// // rows from 59.875 N to 0.125 N
/// let lat: Vec<f64> = (0..240).map(|i| 59.875 - 0.25 * i as f64).collect();
/// let s = Spacing::geographic(&lat, 0.25).unwrap();
/// assert!((s.at(239).dy - 27_798.8).abs() < 0.1);   // 0.25 degrees of latitude
/// assert!((s.at(239).dx - 27_798.7).abs() < 0.1);   // near the equator
/// assert!((s.at(0).dx - 13_951.9).abs() < 0.1);     // at 60 N about half
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct Spacing {
    dy: Vec<f64>,
    dx: Vec<f64>,
}

fn check(values: &[f64], rows: usize) -> Result<(), SpacingError> {
    if values.len() != rows {
        return Err(SpacingError::Rows {
            expected: rows,
            got: values.len(),
        });
    }
    match values.iter().find(|v| !(v.is_finite() && **v > 0.0)) {
        Some(&v) => Err(SpacingError::Value(v)),
        None => Ok(()),
    }
}

impl Spacing {
    /// The same cell size in every row.
    ///
    /// # Errors
    ///
    /// [`SpacingError::Value`] if a size is not positive and finite.
    pub fn uniform(rows: usize, dy: f64, dx: f64) -> Result<Self, SpacingError> {
        Self::per_row(vec![dy; rows], vec![dx; rows])
    }

    /// Cell sizes given for every row.
    ///
    /// # Errors
    ///
    /// [`SpacingError::Rows`] if `dy` and `dx` differ in length and
    /// [`SpacingError::Value`] if a size is not positive and finite.
    pub fn per_row(dy: Vec<f64>, dx: Vec<f64>) -> Result<Self, SpacingError> {
        check(&dy, dy.len())?;
        check(&dx, dy.len())?;
        Ok(Self { dy, dx })
    }

    /// Cell sizes of a latitude-longitude grid on a sphere.
    ///
    /// `lat` are the latitudes (degrees) of the row centres, `dlon` the
    /// column spacing in degrees. The row spacing is taken from the
    /// neighbouring rows, so irregular latitude spacing is fine.
    ///
    /// # Errors
    ///
    /// [`SpacingError::Value`] for fewer than two rows, a zero row spacing
    /// or a row at a pole.
    pub fn geographic(lat: &[f64], dlon: f64) -> Result<Self, SpacingError> {
        let n = lat.len();
        if n < 2 {
            return Err(SpacingError::Value(f64::NAN));
        }
        let deg = std::f64::consts::PI / 180.0;
        let dy: Vec<f64> = (0..n)
            .map(|r| {
                let (a, b) = (r.saturating_sub(1), (r + 1).min(n - 1));
                EARTH_RADIUS * deg * ((lat[b] - lat[a]) / (b - a) as f64).abs()
            })
            .collect();
        let dx: Vec<f64> = lat
            .iter()
            .map(|l| EARTH_RADIUS * deg * dlon.abs() * (l * deg).cos())
            .collect();
        Self::per_row(dy, dx)
    }

    /// The "spacing" of the Python version: the number of rows and columns
    /// of the grid, used where metres are meant.
    #[must_use]
    pub fn legacy(grid: &RegularGrid) -> Self {
        Self {
            dy: vec![grid.rows as f64; grid.rows],
            dx: vec![grid.cols as f64; grid.rows],
        }
    }

    /// Number of rows.
    #[must_use]
    pub fn rows(&self) -> usize {
        self.dy.len()
    }

    /// Cell size of a row (clamped to the grid).
    #[must_use]
    pub fn at(&self, row: usize) -> Scale {
        let r = row.min(self.dy.len() - 1);
        Scale {
            dy: self.dy[r],
            dx: self.dx[r],
        }
    }

    /// Cell size at a fractional row (the centre of an object).
    #[must_use]
    pub fn at_row(&self, row: f64) -> Scale {
        self.at(row.round().max(0.0) as usize)
    }

    /// Mean cell size over all rows, for quantities of the whole field.
    #[must_use]
    pub fn mean(&self) -> Scale {
        let n = self.dy.len() as f64;
        Scale {
            dy: self.dy.iter().sum::<f64>() / n,
            dx: self.dx.iter().sum::<f64>() / n,
        }
    }
}
