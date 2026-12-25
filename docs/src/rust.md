# Rust crate

The core of tintX is the crate `tintx-core` in `rust/`. The Python package
uses it through `tintx._core`; it can be used from Rust directly. Without
the `python` feature it has no Python dependency.

## Modules

| module | content |
|---|---|
| `grid` | `RegularGrid`, the `Topology` trait (neighbours of a cell) |
| `healpix` | `HealpixGrid`: nested HEALPix, global or a sorted list of cells |
| `spacing` | cell sizes in metres per row: uniform, per row, from latitudes |
| `label` | connected components (serial and parallel union-find), size filter |
| `phase` | phase correlation with real FFTs, spectrum reuse, buffer pool |
| `isolation` | the isolation test |
| `lsap` | the Hungarian method (port of scipy's `linear_sum_assignment`) |
| `tint` | parameters, disparities, `correct_shift` |
| `tracker` | `Tracker`: TINT on regular grids, frame by frame |
| `sphere` | `SphereTracker`: tracking on HEALPix with motion from the track history |
| `polygon` | outlines of objects (exterior and holes) |

## Regular grid

```rust
use tintx_core::grid::RegularGrid;
use tintx_core::spacing::Spacing;
use tintx_core::tint::Params;
use tintx_core::tracker::{Mode, Options, Tracker};

let grid = RegularGrid::new(100, 100);
// 1 km cells; Mode::Legacy reproduces the Python tintX
let mode = Mode::Fixed(Spacing::uniform(100, 1000.0, 1000.0).unwrap());
let params = Params { field_thresh: 1.0, ..Params::metric() };
let mut tracker = Tracker::<f32>::new(grid, 1, params, Options::default(), mode);
for (step, frame) in frames.into_iter().enumerate() {
    tracker.push(frame, 600.0 * step as f64)?;   // Vec<f32>, row major
}
tracker.finish();
let table = tracker.take_table();
```

## HEALPix

```rust
use tintx_core::healpix::HealpixGrid;
use tintx_core::sphere::SphereTracker;
use tintx_core::tint::Params;

let grid = HealpixGrid::global(10);
let params = Params { field_thresh: 3.0, min_size: 433.0, ..Params::metric() };
let mut tracker = SphereTracker::<f32>::new(grid, 1, params, false);
// tracker.push(frame, seconds)?; ... tracker.finish();
```

## Development

```console
cd rust
cargo fmt --check
cargo clippy --all-targets --features python -- -D warnings   # pedantic
cargo test
cargo doc --no-deps --open
```

`unsafe` code is forbidden in the crate. Build the Python extension with
`maturin develop --release` from the repository root.
