# tintx-core

The compute core of [tintX](https://github.com/antarcticrainforest/tintX): it finds objects
(connected cells above a threshold) in gridded fields, matches them from frame to frame and
writes the tracks. It is used from Python through the `tintx` package (`tintx._core`), and can be
used from Rust directly:

```rust
use tintx_core::grid::RegularGrid;
use tintx_core::tint::Params;
use tintx_core::tracker::{Options, Tracker};

let grid = RegularGrid::new(100, 100);
let params = Params { field_thresh: 1.0, ..Params::default() };
let mut tracker = Tracker::<f32>::new(grid, 1, params, Options::default());
// tracker.push(frame, time_in_seconds)?; ... tracker.finish();
```

Build the Python extension with `maturin develop --release` from the repository root.
