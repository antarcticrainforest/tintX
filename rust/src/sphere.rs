//! Tracking on `HEALPix` grids.
//!
//! Phase correlation needs a regular grid, so on the sphere the expected
//! motion of an object comes from the track history:
//!
//! 1. its own velocity in the last step (if it was matched),
//! 2. else the mean velocity of the tracked objects within `flow_margin`,
//! 3. else no motion.
//!
//! Velocities are east and north components in m/s and are limited to
//! `max_flow_mag`. The objects of the next frame within `search_margin` of
//! the predicted centre are scored by distance (in cells) and size change,
//! and the best one-to-one assignment decides the matches, as on the regular
//! grid. Lengths are in metres, areas in km².

use crate::healpix::{EARTH_RADIUS, HealpixGrid};
use crate::label::{Labels, label};
use crate::lsap::assign;
use crate::sample::{Sample, nan_max_mean};
use crate::tint::{LARGE_NUM, Params};
use crate::tracker::TrackError;
use rayon::prelude::*;
use std::time::{Duration, Instant};

/// How the prediction of an object was made.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MotionSource {
    /// Its own velocity in the last step.
    Own,
    /// Mean velocity of the tracked objects near it.
    Ambient,
    /// No motion known.
    None,
}

/// One object of a frame.
#[derive(Debug, Clone, PartialEq)]
pub struct SphereObject {
    /// Number of cells.
    pub area: usize,
    /// Centre: unit vector of the mean of the cell centres.
    pub centre: [f64; 3],
}

impl SphereObject {
    /// Longitude and latitude of the centre in degrees (longitude 0..360).
    #[must_use]
    pub fn lon_lat(&self) -> (f64, f64) {
        let [x, y, z] = self.centre;
        let lon = y.atan2(x).to_degrees().rem_euclid(360.0);
        (lon, z.clamp(-1.0, 1.0).asin().to_degrees())
    }
}

/// Objects of one frame: labels, cells grouped by object, shapes.
#[derive(Debug, Clone)]
struct Objects {
    labels: Labels,
    offsets: Vec<usize>,
    cells: Vec<u32>,
    shapes: Vec<SphereObject>,
}

impl Objects {
    fn new(grid: &HealpixGrid, labels: Labels) -> Self {
        let n = labels.count as usize;
        let mut offsets = vec![0usize; n + 1];
        for &l in &labels.labels {
            if l != 0 {
                offsets[l as usize] += 1;
            }
        }
        for i in 1..=n {
            offsets[i] += offsets[i - 1];
        }
        let mut fill = offsets.clone();
        let mut cells = vec![0u32; offsets[n]];
        for (c, &l) in labels.labels.iter().enumerate() {
            if l != 0 {
                cells[fill[l as usize - 1]] = c as u32;
                fill[l as usize - 1] += 1;
            }
        }
        let shapes = (0..n)
            .into_par_iter()
            .map(|i| {
                let own = &cells[offsets[i]..offsets[i + 1]];
                let mut sum = [0.0; 3];
                for &c in own {
                    let v = grid.unit_vector(c as usize);
                    sum = [sum[0] + v[0], sum[1] + v[1], sum[2] + v[2]];
                }
                SphereObject {
                    area: own.len(),
                    centre: normalise(sum),
                }
            })
            .collect();
        Self {
            labels,
            offsets,
            cells,
            shapes,
        }
    }

    fn len(&self) -> usize {
        self.shapes.len()
    }

    fn cells(&self, i: usize) -> &[u32] {
        &self.cells[self.offsets[i]..self.offsets[i + 1]]
    }
}

fn normalise(v: [f64; 3]) -> [f64; 3] {
    let n = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    if n == 0.0 {
        [0.0, 0.0, 1.0]
    } else {
        [v[0] / n, v[1] / n, v[2] / n]
    }
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// Great-circle distance in metres between two unit vectors.
#[must_use]
pub fn distance(a: [f64; 3], b: [f64; 3]) -> f64 {
    // atan2 of |a x b| and a . b is accurate for small and large angles
    let c = [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ];
    EARTH_RADIUS * dot(c, c).sqrt().atan2(dot(a, b))
}

/// East and north unit vectors at `p` (north is any direction at a pole).
fn tangent(p: [f64; 3]) -> ([f64; 3], [f64; 3]) {
    let east = normalise([-p[1], p[0], 0.0]);
    let east = if p[0] == 0.0 && p[1] == 0.0 {
        [1.0, 0.0, 0.0]
    } else {
        east
    };
    let north = [
        p[1] * east[2] - p[2] * east[1],
        p[2] * east[0] - p[0] * east[2],
        p[0] * east[1] - p[1] * east[0],
    ];
    (east, north)
}

/// Velocity (east, north in m/s) that moves `from` to `to` in `seconds`.
///
/// # Examples
///
/// ```
/// use tintx_core::sphere::{displace, velocity};
///
/// let start = [1.0, 0.0, 0.0]; // 0 E, 0 N
/// // 10 m/s eastwards for one hour
/// let end = displace(start, [10.0, 0.0], 3600.0);
/// let v = velocity(start, end, 3600.0);
/// assert!((v[0] - 10.0).abs() < 1e-6 && v[1].abs() < 1e-6);
/// ```
#[must_use]
pub fn velocity(from: [f64; 3], to: [f64; 3], seconds: f64) -> [f64; 2] {
    let d = distance(from, to);
    if d == 0.0 {
        return [0.0, 0.0];
    }
    let (east, north) = tangent(from);
    // direction of the great circle from `from` towards `to`
    let along = [
        to[0] - from[0] * dot(from, to),
        to[1] - from[1] * dot(from, to),
        to[2] - from[2] * dot(from, to),
    ];
    let along = normalise(along);
    let speed = d / seconds;
    [speed * dot(along, east), speed * dot(along, north)]
}

/// Move `p` with velocity `v` (east, north in m/s) for `seconds` along a
/// great circle.
#[must_use]
pub fn displace(p: [f64; 3], v: [f64; 2], seconds: f64) -> [f64; 3] {
    let speed = v[0].hypot(v[1]);
    if speed == 0.0 {
        return p;
    }
    let (east, north) = tangent(p);
    let dir = normalise([
        (v[0] * east[0] + v[1] * north[0]) / speed,
        (v[0] * east[1] + v[1] * north[1]) / speed,
        (v[0] * east[2] + v[1] * north[2]) / speed,
    ]);
    let angle = speed * seconds / EARTH_RADIUS;
    let (s, c) = angle.sin_cos();
    normalise([
        p[0] * c + dir[0] * s,
        p[1] * c + dir[1] * s,
        p[2] * c + dir[2] * s,
    ])
}

fn clip(v: [f64; 2], max: f64) -> [f64; 2] {
    let s = v[0].hypot(v[1]);
    if s > max {
        [v[0] * max / s, v[1] * max / s]
    } else {
        v
    }
}

fn size_change(size1: f64, size2: f64) -> f64 {
    if size1 < 5.0 && size2 < 5.0 {
        0.0
    } else if size1 >= size2 {
        size1 / size2 - 1.0
    } else {
        size2 / size1 - 1.0
    }
}

/// Root of `x` (union-find with path halving).
fn find(p: &mut [usize], mut x: usize) -> usize {
    while p[x] != x {
        p[x] = p[p[x]];
        x = p[x];
    }
    x
}

/// Optimal one-to-one matching for a sparse set of candidate pairs.
///
/// `candidates[i]` lists `(j, cost)` for object `i` of the first frame.
/// Unlisted pairs cost [`LARGE_NUM`]. The problem splits into independent
/// connected components (rows and columns linked by candidate pairs); each
/// is solved exactly, which gives the optimum of the full matrix. Returns
/// the partner `j + 1` of every row, or 0, keeping pairs with cost at most
/// `max_cost`.
///
/// # Examples
///
/// ```
/// use tintx_core::sphere::match_sparse;
///
/// // rows 0 and 1 both like column 0; row 1 has a second choice
/// let candidates = vec![vec![(0, 1.0)], vec![(0, 2.0), (1, 4.0)], vec![]];
/// assert_eq!(match_sparse(&candidates, 2, 999.0), vec![1, 2, 0]);
/// ```
///
/// # Panics
///
/// Panics if a column index is not below `n2` or a cost is not finite.
#[must_use]
pub fn match_sparse(candidates: &[Vec<(usize, f64)>], n2: usize, max_cost: f64) -> Vec<u32> {
    let n1 = candidates.len();
    // union-find over rows 0..n1 and columns n1..n1 + n2
    let mut parent: Vec<usize> = (0..n1 + n2).collect();
    for (i, row) in candidates.iter().enumerate() {
        for &(j, _) in row {
            assert!(j < n2, "column {j} out of range");
            let (a, b) = (find(&mut parent, i), find(&mut parent, n1 + j));
            if a != b {
                parent[a.max(b)] = a.min(b);
            }
        }
    }
    let mut groups: std::collections::BTreeMap<usize, (Vec<usize>, Vec<usize>)> =
        std::collections::BTreeMap::new();
    for (i, row) in candidates.iter().enumerate() {
        if !row.is_empty() {
            let r = find(&mut parent, i);
            groups.entry(r).or_default().0.push(i);
        }
    }
    for j in 0..n2 {
        let r = find(&mut parent, n1 + j);
        if let Some(g) = groups.get_mut(&r) {
            g.1.push(j);
        }
    }
    let groups: Vec<(Vec<usize>, Vec<usize>)> = groups.into_values().collect();
    let solved: Vec<Vec<(usize, usize)>> = groups
        .par_iter()
        .map(|(rows, cols)| {
            // square block: extra columns of LARGE_NUM stand for "no partner"
            let width = rows.len().max(cols.len());
            let mut cost = vec![LARGE_NUM; rows.len() * width];
            for (r, &i) in rows.iter().enumerate() {
                for &(j, c) in &candidates[i] {
                    let k = cols.binary_search(&j).expect("column in group");
                    cost[r * width + k] = c;
                }
            }
            let result = assign(&cost, rows.len(), width).expect("finite costs");
            result
                .iter()
                .enumerate()
                .filter_map(|(r, col)| {
                    let k = (*col)?;
                    (k < cols.len() && cost[r * width + k] <= max_cost).then(|| (rows[r], cols[k]))
                })
                .collect()
        })
        .collect();
    let mut out = vec![0u32; n1];
    for (i, j) in solved.into_iter().flatten() {
        out[i] = j as u32 + 1;
    }
    out
}

/// Columns of the track table on a `HEALPix` grid: one row per object and
/// frame.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct SphereTable {
    /// Number of the frame, starting at 0.
    pub scan: Vec<u64>,
    /// Unique id of the track.
    pub uid: Vec<u64>,
    /// Time of the frame.
    pub time: Vec<f64>,
    /// Number of the frame the track has been seen in, 0 for the first.
    pub obs_num: Vec<u32>,
    /// Longitude of the centre in degrees (0..360).
    pub lon: Vec<f64>,
    /// Latitude of the centre in degrees.
    pub lat: Vec<f64>,
    /// Number of cells.
    pub area: Vec<u64>,
    /// Area in km².
    pub area_km2: Vec<f64>,
    /// Maximum of the field over the object (all levels).
    pub max: Vec<f64>,
    /// Mean of the field over the object (all levels).
    pub mean: Vec<f64>,
    /// Velocity used for the prediction (east, north in m/s); NaN in the
    /// last frame.
    pub velocity: Vec<[f64; 2]>,
    /// Where the predicted motion came from.
    pub source: Vec<Option<MotionSource>>,
    /// Nested indices of the cells of each object (if requested).
    pub cells: Vec<Vec<u64>>,
}

impl SphereTable {
    /// Number of rows.
    #[must_use]
    pub fn len(&self) -> usize {
        self.scan.len()
    }

    /// `true` if the table has no rows.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.scan.is_empty()
    }
}

/// Time spent in the stages of the tracking on the sphere.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct SphereTimings {
    /// Thresholding, labelling and object centres.
    pub detect: Duration,
    /// Prediction, search and assignment.
    pub matching: Duration,
    /// Writing the rows.
    pub write: Duration,
}

struct Frame<T> {
    data: Vec<T>,
    time: f64,
    objects: Objects,
}

/// The tracks alive in the current frame.
#[derive(Default)]
struct Current {
    uid: Vec<u64>,
    obs_num: Vec<u32>,
    /// Partner in the next frame (1-based, 0 for none).
    id2: Vec<u32>,
    /// Velocity from this frame to the partner.
    velocity: Vec<Option<[f64; 2]>>,
}

/// Tracks objects on a `HEALPix` grid, frame by frame.
///
/// # Examples
///
/// A blob that moves east by about 30 km per hour is one track:
///
/// ```
/// use tintx_core::healpix::HealpixGrid;
/// use tintx_core::sphere::SphereTracker;
/// use tintx_core::tint::Params;
///
/// let grid = HealpixGrid::global(8).unwrap(); // cells of about 25 km
/// let params = Params {
///     field_thresh: 1.0,
///     min_size: 1000.0,         // km²
///     search_margin: 60_000.0,  // m
///     flow_margin: 500_000.0,
///     ..Params::metric()
/// };
/// let mut tracker = SphereTracker::<f32>::new(grid.clone(), 1, params, false);
/// for step in 0..4 {
///     // rain within 80 km of a point that moves east along the equator
///     let lon = (10.0 + 0.27 * step as f64).to_radians();
///     let centre = [lon.cos(), lon.sin(), 0.0];
///     let frame: Vec<f32> = (0..grid.len_cells())
///         .map(|i| {
///             let d = tintx_core::sphere::distance(grid.unit_vector(i), centre);
///             if d < 80_000.0 { 5.0 } else { 0.0 }
///         })
///         .collect();
///     tracker.push(frame, 3600.0 * step as f64).unwrap();
/// }
/// tracker.finish();
/// let t = tracker.table();
/// assert_eq!(t.len(), 4);
/// assert!(t.uid.iter().all(|&u| u == 0));
/// // the velocity of the later steps comes from the track: about 8.3 m/s east
/// assert!((t.velocity[2][0] - 8.3).abs() < 1.5, "{:?}", t.velocity);
/// ```
pub struct SphereTracker<T: Sample> {
    grid: HealpixGrid,
    levels: usize,
    params: Params,
    keep_cells: bool,
    pending: Option<Frame<T>>,
    current: Option<Current>,
    scan: i64,
    interval: Option<f64>,
    next_uid: u64,
    table: SphereTable,
    timings: SphereTimings,
}

impl<T: Sample> SphereTracker<T> {
    /// A tracker for frames of `levels` fields on `grid`. With `keep_cells`
    /// the table lists the cells of every object.
    #[must_use]
    pub fn new(grid: HealpixGrid, levels: usize, params: Params, keep_cells: bool) -> Self {
        Self {
            grid,
            levels: levels.max(1),
            params,
            keep_cells,
            pending: None,
            current: None,
            scan: -1,
            interval: None,
            next_uid: 0,
            table: SphereTable::default(),
            timings: SphereTimings::default(),
        }
    }

    /// The rows written so far.
    #[must_use]
    pub fn table(&self) -> &SphereTable {
        &self.table
    }

    /// Take the rows written so far, leaving an empty table.
    pub fn take_table(&mut self) -> SphereTable {
        std::mem::take(&mut self.table)
    }

    /// Number of tracks started so far.
    #[must_use]
    pub fn cells_tracked(&self) -> u64 {
        self.next_uid
    }

    /// Time spent in the stages so far.
    #[must_use]
    pub fn timings(&self) -> SphereTimings {
        self.timings
    }

    fn detect(&self, data: &[T]) -> Objects {
        let n = self.grid.len_cells();
        let thresh = self.params.field_thresh;
        let levels = self.levels;
        let mask: Vec<bool> = (0..n)
            .into_par_iter()
            .with_min_len(1 << 14)
            .map(|c| {
                (0..levels).any(|l| {
                    let v = data[l * n + c];
                    !v.is_missing() && v.to_f64() > thresh
                })
            })
            .collect();
        let area = self.grid.cell_area_km2();
        let labels = label(&self.grid, &mask).without_small_by(|_| area, self.params.min_size);
        Objects::new(&self.grid, labels)
    }

    /// Add the next frame: `levels` fields of all cells, one after another;
    /// NaN marks missing values; `time` in seconds, increasing.
    ///
    /// # Errors
    ///
    /// [`TrackError::FrameSize`] or [`TrackError::TimeOrder`].
    pub fn push(&mut self, data: Vec<T>, time: f64) -> Result<(), TrackError> {
        let expected = self.levels * self.grid.len_cells();
        if data.len() != expected {
            return Err(TrackError::FrameSize {
                expected,
                got: data.len(),
            });
        }
        if let Some(prev) = &self.pending {
            if time <= prev.time {
                return Err(TrackError::TimeOrder {
                    time: time.to_string(),
                    previous: prev.time.to_string(),
                });
            }
        }
        let started = Instant::now();
        let objects = self.detect(&data);
        self.timings.detect += started.elapsed();
        let frame2 = Frame {
            data,
            time,
            objects,
        };
        if let Some(frame1) = self.pending.take() {
            self.scan += 1;
            self.interval = Some(frame2.time - frame1.time);
            self.step(&frame1, Some(&frame2));
        }
        self.pending = Some(frame2);
        Ok(())
    }

    /// Write the objects of the last frame.
    pub fn finish(&mut self) {
        if let Some(frame1) = self.pending.take() {
            self.scan += 1;
            self.step(&frame1, None);
        }
    }

    /// Velocity of every object of `frame1` known from the last step.
    fn own_velocities(&self, n1: usize) -> Vec<Option<[f64; 2]>> {
        let mut own = vec![None; n1];
        if let Some(cur) = &self.current {
            for (pos, &id) in cur.id2.iter().enumerate() {
                if id != 0 && (id as usize) <= n1 && own[id as usize - 1].is_none() {
                    own[id as usize - 1] = cur.velocity[pos];
                }
            }
        }
        own
    }

    fn step(&mut self, frame1: &Frame<T>, frame2: Option<&Frame<T>>) {
        let started = Instant::now();
        let o1 = &frame1.objects;
        let n1 = o1.len();
        let own = self.own_velocities(n1);
        let p = self.params;
        let mut predicted: Vec<([f64; 2], MotionSource)> = Vec::with_capacity(n1);
        let mut pairs = vec![0u32; n1];
        if let Some(f2) = frame2 {
            let dt = f2.time - frame1.time;
            // prediction: own velocity, else the mean of tracked neighbours
            let known: Vec<(usize, [f64; 2])> = own
                .iter()
                .enumerate()
                .filter_map(|(i, v)| v.map(|v| (i, v)))
                .collect();
            predicted = (0..n1)
                .into_par_iter()
                .map(|i| {
                    if let Some(v) = own[i] {
                        return (clip(v, p.max_flow_mag), MotionSource::Own);
                    }
                    let c = o1.shapes[i].centre;
                    let near: Vec<[f64; 2]> = known
                        .iter()
                        .filter(|(j, _)| distance(o1.shapes[*j].centre, c) <= p.flow_margin)
                        .map(|&(_, v)| v)
                        .collect();
                    if near.is_empty() {
                        ([0.0, 0.0], MotionSource::None)
                    } else {
                        let k = near.len() as f64;
                        let mean = near
                            .iter()
                            .fold([0.0, 0.0], |a, v| [a[0] + v[0] / k, a[1] + v[1] / k]);
                        (clip(mean, p.max_flow_mag), MotionSource::Ambient)
                    }
                })
                .collect();
            // candidates within the search margin of the prediction
            let o2 = &f2.objects;
            let cell = self.grid.cell_size();
            let candidates: Vec<Vec<(usize, f64)>> = (0..n1)
                .into_par_iter()
                .map(|i| {
                    let s = &o1.shapes[i];
                    let target = displace(s.centre, predicted[i].0, dt);
                    o2.shapes
                        .iter()
                        .enumerate()
                        .filter_map(|(j, t)| {
                            let d = distance(target, t.centre);
                            if d > p.search_margin {
                                return None;
                            }
                            let cost = d / cell + size_change(t.area as f64, s.area as f64);
                            // stored as f32 like the regular grid
                            let cost = f64::from(if cost > p.max_disparity {
                                LARGE_NUM
                            } else {
                                cost
                            } as f32);
                            Some((j, cost))
                        })
                        .collect()
                })
                .collect();
            pairs = match_sparse(&candidates, o2.len(), p.max_disparity);
        }
        // tracks
        let mut cur = Current::default();
        let mut came_from: Vec<Option<usize>> = vec![None; n1];
        if let Some(c) = &self.current {
            for (pos, &id) in c.id2.iter().enumerate() {
                if id != 0 && (id as usize) <= n1 && came_from[id as usize - 1].is_none() {
                    came_from[id as usize - 1] = Some(pos);
                }
            }
        }
        for from in &came_from {
            if let (Some(pos), Some(c)) = (from, &self.current) {
                cur.uid.push(c.uid[*pos]);
                cur.obs_num.push(c.obs_num[*pos] + 1);
            } else {
                cur.uid.push(self.next_uid);
                self.next_uid += 1;
                cur.obs_num.push(0);
            }
        }
        cur.velocity = pairs
            .iter()
            .enumerate()
            .map(|(i, &j)| {
                let f2 = frame2?;
                (j != 0).then(|| {
                    velocity(
                        o1.shapes[i].centre,
                        f2.objects.shapes[j as usize - 1].centre,
                        f2.time - frame1.time,
                    )
                })
            })
            .collect();
        cur.id2 = pairs;
        self.timings.matching += started.elapsed();
        let started = Instant::now();
        self.write(frame1, &cur, &predicted);
        self.timings.write += started.elapsed();
        self.current = if n1 == 0 { None } else { Some(cur) };
    }

    fn write(&mut self, frame: &Frame<T>, cur: &Current, predicted: &[([f64; 2], MotionSource)]) {
        let n = self.grid.len_cells();
        let area = self.grid.cell_area_km2();
        let o = &frame.objects;
        let stats: Vec<(f64, f64)> = (0..o.len())
            .into_par_iter()
            .map(|i| {
                let mut values = Vec::with_capacity(o.cells(i).len() * self.levels);
                for &c in o.cells(i) {
                    for l in 0..self.levels {
                        values.push(frame.data[l * n + c as usize]);
                    }
                }
                nan_max_mean(&values)
            })
            .collect();
        let t = &mut self.table;
        for (i, shape) in o.shapes.iter().enumerate() {
            let (lon, lat) = shape.lon_lat();
            t.scan.push(self.scan as u64);
            t.uid.push(cur.uid[i]);
            t.time.push(frame.time);
            t.obs_num.push(cur.obs_num[i]);
            t.lon.push(lon);
            t.lat.push(lat);
            t.area.push(shape.area as u64);
            t.area_km2.push(shape.area as f64 * area);
            t.max.push(stats[i].0);
            t.mean.push(stats[i].1);
            let (v, s) = predicted
                .get(i)
                .map_or(([f64::NAN; 2], None), |&(v, s)| (v, Some(s)));
            t.velocity.push(v);
            t.source.push(s);
            if self.keep_cells {
                t.cells.push(
                    o.cells(i)
                        .iter()
                        .map(|&c| self.grid.hash(c as usize))
                        .collect(),
                );
            }
        }
        let _ = &o.labels;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn displace_and_velocity_are_inverse() {
        for p in [
            [1.0, 0.0, 0.0],
            normalise([0.3, -0.5, 0.8]),
            normalise([-0.1, 0.2, -0.97]),
        ] {
            for v in [[12.0, -3.0], [-40.0, 25.0], [0.0, 7.5]] {
                let q = displace(p, v, 1800.0);
                let w = velocity(p, q, 1800.0);
                assert!(
                    (w[0] - v[0]).abs() < 1e-6 && (w[1] - v[1]).abs() < 1e-6,
                    "{p:?} {v:?} {w:?}"
                );
            }
        }
    }

    #[test]
    fn sparse_matching_equals_dense() {
        // random sparse problems against the dense assignment
        let mut state = 12345u64;
        let mut rnd = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        for _ in 0..200 {
            let n1 = (rnd() % 7) as usize + 1;
            let n2 = (rnd() % 7) as usize + 1;
            let mut candidates: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n1];
            for row in &mut candidates {
                for j in 0..n2 {
                    if rnd() % 3 == 0 {
                        row.push((j, (rnd() % 50) as f64));
                    }
                }
            }
            let width = n1.max(n2);
            let mut cost = vec![LARGE_NUM; n1 * width];
            for (i, row) in candidates.iter().enumerate() {
                for &(j, c) in row {
                    cost[i * width + j] = c;
                }
            }
            let dense = assign(&cost, n1, width).unwrap();
            let total = |m: &[u32]| -> f64 {
                m.iter()
                    .enumerate()
                    .map(|(i, &j)| {
                        if j == 0 {
                            0.0
                        } else {
                            cost[i * width + j as usize - 1]
                        }
                    })
                    .sum::<f64>()
                    + LARGE_NUM * m.iter().filter(|&&j| j == 0).count() as f64
            };
            let dense: Vec<u32> = dense
                .iter()
                .enumerate()
                .map(|(i, c)| match c {
                    Some(k) if *k < n2 && cost[i * width + k] <= 999.0 => *k as u32 + 1,
                    _ => 0,
                })
                .collect();
            let sparse = match_sparse(&candidates, n2, 999.0);
            assert_eq!(total(&sparse), total(&dense), "{candidates:?}");
        }
    }
}
