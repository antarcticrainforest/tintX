//! Python bindings (`tintx._core`).

use crate::grid::RegularGrid;
use crate::sample::Sample;
use crate::tint::Params;
use crate::tracker::{Options, TrackTable, Tracker};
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
    let array: PyReadonlyArrayDyn<'_, T> = array.extract().map_err(|_| {
        PyTypeError::new_err("frame must be a numpy array of the tracker's dtype")
    })?;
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

fn pairs<'py>(py: Python<'py>, values: impl Iterator<Item = [f64; 2]>) -> Bound<'py, PyArray2<f64>> {
    let rows: Vec<Vec<f64>> = values.map(|v| v.to_vec()).collect();
    if rows.is_empty() {
        return PyArray2::zeros(py, [0, 2], false);
    }
    PyArray2::from_vec2(py, &rows).expect("rows have two values")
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
    d.set_item("max", PyArray1::from_vec(py, t.max))?;
    d.set_item("mean", PyArray1::from_vec(py, t.mean))?;
    d.set_item("isolated", PyArray1::from_vec(py, t.isolated))?;
    d.set_item("corrected", pairs(py, t.shifts.iter().map(|s| s.corrected)))?;
    d.set_item("global", pairs(py, t.shifts.iter().map(|s| s.global)))?;
    d.set_item("phase", pairs(py, t.shifts.iter().map(|s| s.phase)))?;
    d.set_item("last_heads", pairs(py, t.shifts.iter().map(|s| s.last_heads.unwrap_or([f64::NAN; 2]))))?;
    let case: Vec<i8> = t.shifts.iter().map(|s| if s.case == u8::MAX { -1 } else { s.case as i8 }).collect();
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
    Ok(d)
}

#[pymethods]
impl RegularTracker {
    #[new]
    #[pyo3(signature = (
        rows, cols, *, levels = 1, dtype = "float32", outlines = true,
        field_thresh = 32.0, iso_thresh = 4.0, iso_smooth = 4.0, min_size = 8.0,
        search_margin = 250.0, flow_margin = 750.0, max_disparity = 999.0,
        max_flow_mag = 50.0, max_shift_disp = 15.0, gs_alt = 1500.0,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        rows: usize,
        cols: usize,
        levels: usize,
        dtype: &str,
        outlines: bool,
        field_thresh: f64,
        iso_thresh: f64,
        iso_smooth: f64,
        min_size: f64,
        search_margin: f64,
        flow_margin: f64,
        max_disparity: f64,
        max_flow_mag: f64,
        max_shift_disp: f64,
        gs_alt: f64,
    ) -> PyResult<Self> {
        let params = Params {
            field_thresh,
            iso_thresh,
            iso_smooth,
            min_size,
            search_margin,
            flow_margin,
            max_disparity,
            max_flow_mag,
            max_shift_disp,
            gs_alt,
        };
        let grid = RegularGrid::new(rows, cols);
        let options = Options { outlines };
        let inner = match dtype {
            "float32" | "f4" => Inner::F32(Tracker::new(grid, levels, params, options)),
            "float64" | "f8" => Inner::F64(Tracker::new(grid, levels, params, options)),
            other => return Err(PyValueError::new_err(format!("dtype must be float32 or float64, not {other}"))),
        };
        Ok(Self { inner, rows, cols, levels: levels.max(1) })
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

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<RegularTracker>()?;
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    Ok(())
}
