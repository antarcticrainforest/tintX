//! # tintx-core
//!
//! The compute core of [tintX](https://github.com/antarcticrainforest/tintX),
//! a tracker for objects in gridded fields such as rain cells in radar or
//! satellite precipitation.
//!
//! A frame is a field on a grid. Each frame is split into objects (connected
//! cells above a threshold), the objects are matched with the objects of the
//! next frame, and matched objects continue a track.
//!
//! * [`label`]: connected objects on any grid ([`label::Topology`])
//! * [`grid`]: regular 2-D grids
//! * [`objects`]: shape statistics of the objects in one pass
//! * [`phase`]: displacement by phase correlation
//! * [`tint`]: the TINT matching (shift correction, search, disparity)
//! * [`lsap`]: optimal one-to-one assignment
//! * [`isolation`]: isolated single-peak cells
//! * [`polygon`]: object outlines
//! * [`healpix`]: nested `HEALPix` grids (global or regional)
//! * [`spacing`]: cell sizes in metres
//! * [`sphere`]: tracking on `HEALPix` grids (motion from track history)
//! * [`tracker`]: the frame-by-frame driver and the track table
//!
//! # Example
//!
//! ```
//! use tintx_core::grid::RegularGrid;
//! use tintx_core::spacing::Spacing;
//! use tintx_core::tint::Params;
//! use tintx_core::tracker::{Mode, Options, Tracker};
//!
//! // 30 x 30 cells of 2 km
//! let (rows, cols) = (30, 30);
//! let mode = Mode::Fixed(Spacing::uniform(rows, 2000.0, 2000.0).unwrap());
//! let params = Params { field_thresh: 1.0, min_size: 16.0, search_margin: 10_000.0, ..Params::metric() };
//! let grid = RegularGrid::new(rows, cols);
//! let mut tracker = Tracker::<f32>::new(grid, 1, params, Options::default(), mode);
//!
//! // a 5 x 5 cell moving one row down per frame
//! for t in 0..3 {
//!     let mut field = vec![0.0_f32; rows * cols];
//!     for r in 10 + t..15 + t {
//!         for c in 10..15 {
//!             field[r * cols + c] = 3.0;
//!         }
//!     }
//!     tracker.push(field, 300.0 * t as f64).unwrap();
//! }
//! tracker.finish();
//!
//! let table = tracker.table();
//! assert_eq!(table.len(), 3);
//! assert_eq!(table.grid_y, vec![12.0, 13.0, 14.0]);
//! assert_eq!(tracker.cells_tracked(), 1);
//! ```

pub mod grid;
pub mod healpix;
pub mod isolation;
pub mod label;
pub mod lsap;
pub mod mergesplit;
pub mod numeric;
pub mod objects;
pub mod phase;
pub mod polygon;
pub mod sample;
pub mod spacing;
pub mod sphere;
pub mod tint;
pub mod tracker;

#[cfg(feature = "python")]
mod python;
