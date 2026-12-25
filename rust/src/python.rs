//! Python bindings (`tintx._core`).

use crate::grid::RegularGrid;
use crate::healpix::HealpixGrid;
use crate::sample::Sample;
use crate::spacing::Spacing;
use crate::sphere::{MotionSource, SphereTracker};
use crate::tint::Params;
use crate::tracker::{Mode, Options, TrackTable, Tracker};
use numpy::{PyArray1, PyArray2, PyReadonlyArrayDyn, PyUntypedArrayMethods};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

enum Inner {
    F32(Tracker<f32>),
    F64(Tracker<f64>),
}

/// Track objects on a regular grid, frame by frame.
///
/// See ``tintx.core.RegularTracker`` for the documented Python wrapper.
#[pyclass(module = "tintx._core")]
struct RegularTracker {
    inner: Inner,
    rows: usize,
    cols: usize,
    levels: usize,
}

fn frame<T: Sample + numpy::Element>(
    array: &Bound<'_, PyAny>,
    rows: usize,
    cols: usize,
    levels: usize,
) -> PyResult<Vec<T>> {
    let array: PyReadonlyArrayDyn<'_, T> = array
        .extract()
        .map_err(|_| PyTypeError::new_err("frame must be a numpy array of the tracker's dtype"))?;
    let shape = array.shape();
    let ok = match shape {
        [r, c] => levels == 1 && *r == rows && *c == cols,
        [l, r, c] => *l == levels && *r == rows && *c == cols,
        _ => false,
    };
    if !ok {
        return Err(PyValueError::new_err(format!(
            "frame has shape {shape:?}, expected ({levels}, {rows}, {cols}) or ({rows}, {cols})"
        )));
    }
    Ok(match array.as_slice() {
        Ok(s) => s.to_vec(),
        Err(_) => array.as_array().iter().copied().collect(),
    })
}

fn pairs(py: Python<'_>, values: impl Iterator<Item = [f64; 2]>) -> Bound<'_, PyArray2<f64>> {
    let rows: Vec<Vec<f64>> = values.map(|v| v.to_vec()).collect();
    if rows.is_empty() {
        return PyArray2::zeros(py, [0, 2], false);
    }
    PyArray2::from_vec2(py, &rows).expect("rows have two values")
}

/// Uids of linked tracks as integers, `-1` for none.
fn link_ids(v: Vec<Option<u64>>) -> Vec<i64> {
    v.into_iter().map(|u| u.map_or(-1, |u| u as i64)).collect()
}

/// Checks the minimum overlap fraction of the merge/split option.
fn check_overlap(merge_split: Option<f64>) -> PyResult<()> {
    match merge_split {
        Some(m) if !(m > 0.0 && m <= 1.0) => Err(PyValueError::new_err(format!(
            "merge_split is the minimum overlap fraction (0 < f <= 1), not {m}"
        ))),
        _ => Ok(()),
    }
}

fn table_dict<'py>(py: Python<'py>, t: TrackTable) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("scan", PyArray1::from_vec(py, t.scan))?;
    d.set_item("uid", PyArray1::from_vec(py, t.uid))?;
    d.set_item("time", PyArray1::from_vec(py, t.time))?;
    d.set_item("obs_num", PyArray1::from_vec(py, t.obs_num))?;
    d.set_item("grid_x", PyArray1::from_vec(py, t.grid_x))?;
    d.set_item("grid_y", PyArray1::from_vec(py, t.grid_y))?;
    d.set_item("row", PyArray1::from_vec(py, t.row))?;
    d.set_item("col", PyArray1::from_vec(py, t.col))?;
    d.set_item("area", PyArray1::from_vec(py, t.area))?;
    d.set_item("area_km2", PyArray1::from_vec(py, t.area_km2))?;
    d.set_item("max", PyArray1::from_vec(py, t.max))?;
    d.set_item("mean", PyArray1::from_vec(py, t.mean))?;
    d.set_item("isolated", PyArray1::from_vec(py, t.isolated))?;
    d.set_item("corrected", pairs(py, t.shifts.iter().map(|s| s.corrected)))?;
    d.set_item("global", pairs(py, t.shifts.iter().map(|s| s.global)))?;
    d.set_item("phase", pairs(py, t.shifts.iter().map(|s| s.phase)))?;
    d.set_item(
        "last_heads",
        pairs(
            py,
            t.shifts
                .iter()
                .map(|s| s.last_heads.unwrap_or([f64::NAN; 2])),
        ),
    )?;
    let case: Vec<i8> = t
        .shifts
        .iter()
        .map(|s| if s.case == u8::MAX { -1 } else { s.case as i8 })
        .collect();
    d.set_item("case", PyArray1::from_vec(py, case))?;
    let no_flow: Vec<bool> = t.shifts.iter().map(|s| s.no_local_flow).collect();
    d.set_item("no_local_flow", PyArray1::from_vec(py, no_flow))?;
    // outlines: per row a list of (exterior, [holes]) with (n, 2) arrays of corners
    let outlines = PyList::empty(py);
    for shapes in t.outlines {
        let parts = PyList::empty(py);
        for o in shapes {
            let ring = |r: Vec<[u32; 2]>| -> Bound<'py, PyArray2<u32>> {
                let rows: Vec<Vec<u32>> = r.into_iter().map(|p| p.to_vec()).collect();
                PyArray2::from_vec2(py, &rows).expect("points have two values")
            };
            let holes = PyList::empty(py);
            for h in o.holes {
                holes.append(ring(h))?;
            }
            parts.append((ring(o.exterior), holes))?;
        }
        outlines.append(parts)?;
    }
    d.set_item("outlines", outlines)?;
    if !t.split_from.is_empty() {
        d.set_item("split_from", PyArray1::from_vec(py, link_ids(t.split_from)))?;
        d.set_item(
            "merged_into",
            PyArray1::from_vec(py, link_ids(t.merged_into)),
        )?;
    }
    Ok(d)
}

/// Cell sizes per row from a number or a 1-D array.
fn per_row(value: &Bound<'_, PyAny>, rows: usize, name: &str) -> PyResult<Vec<f64>> {
    if let Ok(v) = value.extract::<f64>() {
        return Ok(vec![v; rows]);
    }
    let array: numpy::PyReadonlyArray1<'_, f64> = value.extract().map_err(|_| {
        PyTypeError::new_err(format!("{name} must be a number or a 1-D float64 array"))
    })?;
    let v = array.as_array().to_vec();
    if v.len() != rows {
        return Err(PyValueError::new_err(format!(
            "{name} has {} values, expected one per row ({rows})",
            v.len()
        )));
    }
    Ok(v)
}

#[pymethods]
impl RegularTracker {
    #[new]
    #[pyo3(signature = (
        rows, cols, *, dy = None, dx = None, legacy = false, levels = 1, dtype = "float32",
        outlines = true, merge_split = None, periodic = "", field_thresh = None, iso_thresh = None,
        iso_smooth = None, min_size = None, search_margin = None, flow_margin = None,
        max_disparity = None, max_flow_mag = None, max_shift_disp = None, gs_alt = None,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        rows: usize,
        cols: usize,
        dy: Option<&Bound<'_, PyAny>>,
        dx: Option<&Bound<'_, PyAny>>,
        legacy: bool,
        levels: usize,
        dtype: &str,
        outlines: bool,
        merge_split: Option<f64>,
        periodic: &str,
        field_thresh: Option<f64>,
        iso_thresh: Option<f64>,
        iso_smooth: Option<f64>,
        min_size: Option<f64>,
        search_margin: Option<f64>,
        flow_margin: Option<f64>,
        max_disparity: Option<f64>,
        max_flow_mag: Option<f64>,
        max_shift_disp: Option<f64>,
        gs_alt: Option<f64>,
    ) -> PyResult<Self> {
        let d = if legacy {
            Params::default()
        } else {
            Params::metric()
        };
        let params = Params {
            field_thresh: field_thresh.unwrap_or(d.field_thresh),
            iso_thresh: iso_thresh.unwrap_or(d.iso_thresh),
            iso_smooth: iso_smooth.unwrap_or(d.iso_smooth),
            min_size: min_size.unwrap_or(d.min_size),
            search_margin: search_margin.unwrap_or(d.search_margin),
            flow_margin: flow_margin.unwrap_or(d.flow_margin),
            max_disparity: max_disparity.unwrap_or(d.max_disparity),
            max_flow_mag: max_flow_mag.unwrap_or(d.max_flow_mag),
            max_shift_disp: max_shift_disp.unwrap_or(d.max_shift_disp),
            gs_alt: gs_alt.unwrap_or(d.gs_alt),
        };
        let mode = match (legacy, dy, dx) {
            (true, None, None) => Mode::Legacy,
            (true, _, _) => {
                return Err(PyValueError::new_err(
                    "dy and dx are not used with legacy=True",
                ));
            }
            (false, Some(dy), Some(dx)) => {
                let spacing = Spacing::per_row(per_row(dy, rows, "dy")?, per_row(dx, rows, "dx")?)
                    .map_err(|e| PyValueError::new_err(e.to_string()))?;
                Mode::Fixed(spacing)
            }
            (false, _, _) => {
                return Err(PyValueError::new_err(
                    "dy and dx (cell sizes in metres) are needed, or legacy=True for the old tintX results",
                ));
            }
        };
        let (wrap_rows, wrap_cols) = match periodic {
            "" => (false, false),
            "x" => (false, true),
            "y" => (true, false),
            "xy" | "yx" => (true, true),
            other => {
                return Err(PyValueError::new_err(format!(
                    "periodic must be '', 'x', 'y' or 'xy', not {other:?}"
                )));
            }
        };
        if legacy && (wrap_rows || wrap_cols) {
            return Err(PyValueError::new_err(
                "periodic grids need the default mode, not legacy=True",
            ));
        }
        let grid = RegularGrid::new(rows, cols).with_periodic(wrap_rows, wrap_cols);
        check_overlap(merge_split)?;
        let options = Options {
            outlines,
            merge_split,
        };
        let inner = match dtype {
            "float32" | "f4" => Inner::F32(Tracker::new(grid, levels, params, options, mode)),
            "float64" | "f8" => Inner::F64(Tracker::new(grid, levels, params, options, mode)),
            other => {
                return Err(PyValueError::new_err(format!(
                    "dtype must be float32 or float64, not {other}"
                )));
            }
        };
        Ok(Self {
            inner,
            rows,
            cols,
            levels: levels.max(1),
        })
    }

    /// The tuning parameters used (dict).
    #[getter]
    fn params<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let p = match &self.inner {
            Inner::F32(t) => *t.params(),
            Inner::F64(t) => *t.params(),
        };
        let d = PyDict::new(py);
        d.set_item("field_thresh", p.field_thresh)?;
        d.set_item("iso_thresh", p.iso_thresh)?;
        d.set_item("iso_smooth", p.iso_smooth)?;
        d.set_item("min_size", p.min_size)?;
        d.set_item("search_margin", p.search_margin)?;
        d.set_item("flow_margin", p.flow_margin)?;
        d.set_item("max_disparity", p.max_disparity)?;
        d.set_item("max_flow_mag", p.max_flow_mag)?;
        d.set_item("max_shift_disp", p.max_shift_disp)?;
        Ok(d)
    }

    /// ``True`` if the tracker reproduces the Python tintX.
    #[getter]
    fn legacy(&self) -> bool {
        match &self.inner {
            Inner::F32(t) => t.legacy(),
            Inner::F64(t) => t.legacy(),
        }
    }

    /// Add the next frame (array of shape (levels, rows, cols) or (rows, cols)).
    fn push(&mut self, py: Python<'_>, data: &Bound<'_, PyAny>, time: f64) -> PyResult<()> {
        let (rows, cols, levels) = (self.rows, self.cols, self.levels);
        let result = match &mut self.inner {
            Inner::F32(t) => {
                let v = frame::<f32>(data, rows, cols, levels)?;
                py.detach(|| t.push(v, time))
            }
            Inner::F64(t) => {
                let v = frame::<f64>(data, rows, cols, levels)?;
                py.detach(|| t.push(v, time))
            }
        };
        result.map_err(|e| PyValueError::new_err(e.to_string()))
    }

    /// Write the objects of the last frame.
    fn finish(&mut self, py: Python<'_>) {
        match &mut self.inner {
            Inner::F32(t) => py.detach(|| t.finish()),
            Inner::F64(t) => py.detach(|| t.finish()),
        }
    }

    /// Take the rows written so far as a dict of numpy arrays.
    fn take_table<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let table = match &mut self.inner {
            Inner::F32(t) => t.take_table(),
            Inner::F64(t) => t.take_table(),
        };
        table_dict(py, table)
    }

    /// How often each shift correction case (0 to 5) was used.
    #[getter]
    fn correction_tally(&self) -> [u64; 6] {
        match &self.inner {
            Inner::F32(t) => t.correction_tally(),
            Inner::F64(t) => t.correction_tally(),
        }
    }

    /// Seconds spent in the stages of the tracking.
    #[getter]
    fn timings<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let t = match &self.inner {
            Inner::F32(t) => t.timings(),
            Inner::F64(t) => t.timings(),
        };
        let d = PyDict::new(py);
        d.set_item("detect", t.detect.as_secs_f64())?;
        d.set_item("global_shift", t.global_shift.as_secs_f64())?;
        d.set_item("matching", t.matching.as_secs_f64())?;
        d.set_item("isolation", t.isolation.as_secs_f64())?;
        d.set_item("write", t.write.as_secs_f64())?;
        Ok(d)
    }

    /// Number of tracks started so far.
    #[getter]
    fn cells_tracked(&self) -> u64 {
        match &self.inner {
            Inner::F32(t) => t.cells_tracked(),
            Inner::F64(t) => t.cells_tracked(),
        }
    }
}

enum SphereInner {
    F32(SphereTracker<f32>),
    F64(SphereTracker<f64>),
}

/// Track objects on a nested `HEALPix` grid, frame by frame.
///
/// See ``tintx.core.HealpixTracker`` for the documented Python wrapper.
#[pyclass(module = "tintx._core")]
struct HealpixTracker {
    inner: SphereInner,
    cells: usize,
    levels: usize,
    params: Params,
}

fn flat<T: Sample + numpy::Element>(
    array: &Bound<'_, PyAny>,
    cells: usize,
    levels: usize,
) -> PyResult<Vec<T>> {
    let array: PyReadonlyArrayDyn<'_, T> = array
        .extract()
        .map_err(|_| PyTypeError::new_err("frame must be a numpy array of the tracker's dtype"))?;
    let shape = array.shape();
    let ok = match shape {
        [c] => levels == 1 && *c == cells,
        [l, c] => *l == levels && *c == cells,
        _ => false,
    };
    if !ok {
        return Err(PyValueError::new_err(format!(
            "frame has shape {shape:?}, expected ({levels}, {cells}) or ({cells},)"
        )));
    }
    Ok(match array.as_slice() {
        Ok(s) => s.to_vec(),
        Err(_) => array.as_array().iter().copied().collect(),
    })
}

#[pymethods]
impl HealpixTracker {
    #[new]
    #[pyo3(signature = (
        depth, *, cells = None, levels = 1, dtype = "float32", keep_cells = false,
        merge_split = None, field_thresh = None, iso_thresh = None, iso_smooth = None, min_size = None,
        search_margin = None, flow_margin = None, max_disparity = None, max_flow_mag = None,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        depth: u8,
        cells: Option<numpy::PyReadonlyArray1<'_, u64>>,
        levels: usize,
        dtype: &str,
        keep_cells: bool,
        merge_split: Option<f64>,
        field_thresh: Option<f64>,
        iso_thresh: Option<f64>,
        iso_smooth: Option<f64>,
        min_size: Option<f64>,
        search_margin: Option<f64>,
        flow_margin: Option<f64>,
        max_disparity: Option<f64>,
        max_flow_mag: Option<f64>,
    ) -> PyResult<Self> {
        check_overlap(merge_split)?;
        let d = Params::metric();
        let params = Params {
            field_thresh: field_thresh.unwrap_or(d.field_thresh),
            iso_thresh: iso_thresh.unwrap_or(d.iso_thresh),
            iso_smooth: iso_smooth.unwrap_or(d.iso_smooth),
            min_size: min_size.unwrap_or(d.min_size),
            search_margin: search_margin.unwrap_or(d.search_margin),
            flow_margin: flow_margin.unwrap_or(d.flow_margin),
            max_disparity: max_disparity.unwrap_or(d.max_disparity),
            max_flow_mag: max_flow_mag.unwrap_or(d.max_flow_mag),
            ..d
        };
        let grid = match cells {
            None => HealpixGrid::global(depth),
            Some(c) => HealpixGrid::new(depth, c.as_array().to_vec()),
        }
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
        let n = grid.len_cells();
        let inner = match dtype {
            "float32" | "f4" => SphereInner::F32(
                SphereTracker::new(grid, levels, params, keep_cells).merge_split(merge_split),
            ),
            "float64" | "f8" => SphereInner::F64(
                SphereTracker::new(grid, levels, params, keep_cells).merge_split(merge_split),
            ),
            other => {
                return Err(PyValueError::new_err(format!(
                    "dtype must be float32 or float64, not {other}"
                )));
            }
        };
        Ok(Self {
            inner,
            cells: n,
            levels: levels.max(1),
            params,
        })
    }

    /// The tuning parameters used (dict).
    #[getter]
    fn params<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let p = &self.params;
        let d = PyDict::new(py);
        d.set_item("field_thresh", p.field_thresh)?;
        d.set_item("iso_thresh", p.iso_thresh)?;
        d.set_item("iso_smooth", p.iso_smooth)?;
        d.set_item("min_size", p.min_size)?;
        d.set_item("search_margin", p.search_margin)?;
        d.set_item("flow_margin", p.flow_margin)?;
        d.set_item("max_disparity", p.max_disparity)?;
        d.set_item("max_flow_mag", p.max_flow_mag)?;
        Ok(d)
    }

    /// Add the next frame (array of shape (levels, cells) or (cells,)).
    fn push(&mut self, py: Python<'_>, data: &Bound<'_, PyAny>, time: f64) -> PyResult<()> {
        let (cells, levels) = (self.cells, self.levels);
        let result = match &mut self.inner {
            SphereInner::F32(t) => {
                let v = flat::<f32>(data, cells, levels)?;
                py.detach(|| t.push(v, time))
            }
            SphereInner::F64(t) => {
                let v = flat::<f64>(data, cells, levels)?;
                py.detach(|| t.push(v, time))
            }
        };
        result.map_err(|e| PyValueError::new_err(e.to_string()))
    }

    /// Write the objects of the last frame.
    fn finish(&mut self, py: Python<'_>) {
        match &mut self.inner {
            SphereInner::F32(t) => py.detach(|| t.finish()),
            SphereInner::F64(t) => py.detach(|| t.finish()),
        }
    }

    /// Take the rows written so far as a dict of numpy arrays.
    fn take_table<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let t = match &mut self.inner {
            SphereInner::F32(t) => t.take_table(),
            SphereInner::F64(t) => t.take_table(),
        };
        let d = PyDict::new(py);
        d.set_item("scan", PyArray1::from_vec(py, t.scan))?;
        d.set_item("uid", PyArray1::from_vec(py, t.uid))?;
        d.set_item("time", PyArray1::from_vec(py, t.time))?;
        d.set_item("obs_num", PyArray1::from_vec(py, t.obs_num))?;
        d.set_item("lon", PyArray1::from_vec(py, t.lon))?;
        d.set_item("lat", PyArray1::from_vec(py, t.lat))?;
        d.set_item("area", PyArray1::from_vec(py, t.area))?;
        d.set_item("area_km2", PyArray1::from_vec(py, t.area_km2))?;
        d.set_item("max", PyArray1::from_vec(py, t.max))?;
        d.set_item("mean", PyArray1::from_vec(py, t.mean))?;
        d.set_item("velocity", pairs(py, t.velocity.into_iter()))?;
        let source: Vec<i8> = t
            .source
            .iter()
            .map(|s| match s {
                Some(MotionSource::Own) => 1,
                Some(MotionSource::Ambient) => 2,
                Some(MotionSource::None) => 0,
                None => -1,
            })
            .collect();
        d.set_item("source", PyArray1::from_vec(py, source))?;
        d.set_item("isolated", PyArray1::from_vec(py, t.isolated))?;
        if !t.split_from.is_empty() {
            d.set_item("split_from", PyArray1::from_vec(py, link_ids(t.split_from)))?;
            d.set_item(
                "merged_into",
                PyArray1::from_vec(py, link_ids(t.merged_into)),
            )?;
        }
        if !t.cells.is_empty() {
            let list = PyList::empty(py);
            for c in t.cells {
                list.append(PyArray1::from_vec(py, c))?;
            }
            d.set_item("cells", list)?;
        }
        Ok(d)
    }

    /// Seconds spent in the stages of the tracking.
    #[getter]
    fn timings<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let t = match &self.inner {
            SphereInner::F32(t) => t.timings(),
            SphereInner::F64(t) => t.timings(),
        };
        let d = PyDict::new(py);
        d.set_item("detect", t.detect.as_secs_f64())?;
        d.set_item("matching", t.matching.as_secs_f64())?;
        d.set_item("isolation", t.isolation.as_secs_f64())?;
        d.set_item("write", t.write.as_secs_f64())?;
        Ok(d)
    }

    /// Number of tracks started so far.
    #[getter]
    fn cells_tracked(&self) -> u64 {
        match &self.inner {
            SphereInner::F32(t) => t.cells_tracked(),
            SphereInner::F64(t) => t.cells_tracked(),
        }
    }
}

#[pymodule]
#[pyo3(name = "_core")]
fn core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<RegularTracker>()?;
    m.add_class::<HealpixTracker>()?;
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    Ok(())
}
