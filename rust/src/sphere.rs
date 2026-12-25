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
//!
//! The isolation test is that of the regular grid: an object is isolated if
//! no other object is connected to it by cells above `iso_thresh` and the
//! field, smoothed with a Gaussian of `iso_smooth` cells, has one maximum in
//! that region. The smoothing is a diffusion with the 4 edge neighbours
//! ([`diffusion_steps`] steps of the 5 point mean), computed only around
//! the candidate regions.

use crate::healpix::{EARTH_RADIUS, HealpixGrid};
use crate::label::{Labels, label};
use crate::lsap::assign;
use crate::mergesplit::{links, overlap};
use crate::sample::{Sample, nan_max_mean};
use crate::tint::{LARGE_NUM, Params};
use crate::tracker::TrackError;
use rayon::prelude::*;
use std::collections::HashMap;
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

/// Cells of every labelled region, grouped: region `i` (label `i + 1`) is
/// `cells[offsets[i]..offsets[i + 1]]`, cells in increasing order.
fn group(labels: &Labels) -> (Vec<usize>, Vec<u32>) {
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
    (offsets, cells)
}

/// Number of steps of the 5 point mean (a cell and its 4 edge neighbours)
/// that smooth like a Gaussian of `sigma` cells: each step adds a variance of
/// 2/5 cell² per axis.
///
/// ```
/// assert_eq!(tintx_core::sphere::diffusion_steps(3.0), 23);
/// assert_eq!(tintx_core::sphere::diffusion_steps(0.0), 0);
/// ```
#[must_use]
pub fn diffusion_steps(sigma: f64) -> usize {
    (2.5 * sigma * sigma).ceil().max(0.0) as usize
}

/// The isolation test of every object of `objects` on the field `value`
/// (missing values as 0). The regions above `iso_thresh` are grown from the
/// object cells, so cells away from objects are never visited. `visit` is a
/// buffer of one entry per grid cell, `u32::MAX` on entry and on return.
fn isolated(
    grid: &HealpixGrid,
    value: &(impl Fn(usize) -> f64 + Sync),
    objects: &Objects,
    params: &Params,
    visit: &mut [u32],
) -> Vec<bool> {
    let above = |c: usize| value(c) > params.iso_thresh;
    let mut regions: Vec<Vec<u32>> = Vec::new();
    for &start in &objects.cells {
        if visit[start as usize] != u32::MAX || !above(start as usize) {
            continue;
        }
        let id = regions.len() as u32;
        visit[start as usize] = id;
        let mut cells = vec![start];
        let mut k = 0;
        while k < cells.len() {
            let c = cells[k] as usize;
            k += 1;
            for nb in grid.edge_neighbours(grid.hash(c)) {
                if let Some(j) = grid.index_of(nb) {
                    if visit[j] == u32::MAX && above(j) {
                        visit[j] = id;
                        cells.push(j as u32);
                    }
                }
            }
        }
        regions.push(cells);
    }
    for r in &regions {
        for &c in r {
            visit[c as usize] = u32::MAX;
        }
    }
    let area = grid.cell_area_km2();
    let steps = diffusion_steps(params.iso_smooth);
    let labels = &objects.labels.labels;
    let results: Vec<Option<(u32, bool)>> = regions
        .par_iter()
        .with_min_len(1)
        .map(|own| {
            if (own.len() as f64) * area < params.min_size {
                return None;
            }
            let mut object = 0u32;
            for &c in own {
                let l = labels[c as usize];
                if l != 0 && l != object {
                    if object != 0 {
                        return None; // two objects in one region
                    }
                    object = l;
                }
            }
            (object != 0).then(|| (object, single_max(grid, value, own, steps)))
        })
        .collect();
    let mut out = vec![false; objects.len()];
    for (object, single) in results.into_iter().flatten() {
        out[object as usize - 1] = single;
    }
    out
}

/// `true` if the smoothed field has at most one maximum (larger than its 8
/// neighbours, ties to the smaller index) in `region`.
fn single_max(
    grid: &HealpixGrid,
    value: &(impl Fn(usize) -> f64 + Sync),
    region: &[u32],
    steps: usize,
) -> bool {
    // the region and enough rings around it that the smoothing of the region
    // and of its corner neighbours is that of the whole grid
    let rings = steps + 3;
    let mut hashes: Vec<u64> = region.iter().map(|&c| grid.hash(c as usize)).collect();
    let mut local: HashMap<u64, u32> = hashes
        .iter()
        .enumerate()
        .map(|(i, &h)| (h, i as u32))
        .collect();
    let mut frontier = hashes.clone();
    for _ in 0..rings {
        let mut next = Vec::new();
        for &h in &frontier {
            for nb in grid.edge_neighbours(h) {
                if grid.index_of(nb).is_some() && !local.contains_key(&nb) {
                    local.insert(nb, hashes.len() as u32);
                    hashes.push(nb);
                    next.push(nb);
                }
            }
        }
        frontier = next;
    }
    // outside the halo or the grid a cell keeps its own value
    let neighbours: Vec<[u32; 4]> = hashes
        .iter()
        .enumerate()
        .map(|(i, &h)| {
            grid.edge_neighbours(h)
                .map(|nb| local.get(&nb).copied().unwrap_or(i as u32))
        })
        .collect();
    let mut g: Vec<f64> = hashes
        .iter()
        .map(|&h| grid.index_of(h).map_or(0.0, value))
        .collect();
    let mut next = vec![0.0; g.len()];
    for _ in 0..steps {
        for (i, nb) in neighbours.iter().enumerate() {
            next[i] = (g[i] + nb.iter().map(|&j| g[j as usize]).sum::<f64>()) / 5.0;
        }
        std::mem::swap(&mut g, &mut next);
    }
    let mut maxima = 0;
    for (i, &h) in hashes.iter().enumerate().take(region.len()) {
        let is_max = grid.all_neighbours(h).into_iter().all(|nb| {
            local
                .get(&nb)
                .is_none_or(|&j| match g[i].total_cmp(&g[j as usize]) {
                    std::cmp::Ordering::Greater => true,
                    std::cmp::Ordering::Equal => h < nb,
                    std::cmp::Ordering::Less => false,
                })
        });
        if is_max {
            maxima += 1;
            if maxima > 1 {
                return false;
            }
        }
    }
    true
}

impl Objects {
    fn new(grid: &HealpixGrid, labels: Labels) -> Self {
        let n = labels.count as usize;
        let (offsets, cells) = group(&labels);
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
    /// Result of the isolation test.
    pub isolated: Vec<bool>,
    /// Uid of the track this one split from, on its first row (with
    /// [`SphereTracker::merge_split`]).
    pub split_from: Vec<Option<u64>>,
    /// Uid of the track this one merged into, on its last row (with
    /// [`SphereTracker::merge_split`]).
    pub merged_into: Vec<Option<u64>>,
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
    /// The isolation test.
    pub isolation: Duration,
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
    split_from: Vec<Option<u64>>,
    merged_into: Vec<Option<u64>>,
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
    /// Scratch buffer of the isolation test, one entry per cell.
    visit: Vec<u32>,
    /// Minimum overlap fraction of merges and splits, `None` for off.
    merge_split: Option<f64>,
    /// Parents of the objects of the pending frame that start a track.
    pending_splits: Vec<Option<u64>>,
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
            visit: Vec::new(),
            merge_split: None,
            pending_splits: Vec::new(),
        }
    }

    /// Finds merges and splits (see [`crate::mergesplit`]) with this minimum
    /// overlap fraction (`None` for none). The cells of an object are moved
    /// by its predicted velocity before the overlap is counted.
    #[must_use]
    pub fn merge_split(mut self, min_overlap: Option<f64>) -> Self {
        self.merge_split = min_overlap;
        self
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
        let splits = std::mem::take(&mut self.pending_splits);
        for (i, from) in came_from.iter().enumerate() {
            if let (Some(pos), Some(c)) = (from, &self.current) {
                cur.uid.push(c.uid[*pos]);
                cur.obs_num.push(c.obs_num[*pos] + 1);
                cur.split_from.push(None);
            } else {
                cur.uid.push(self.next_uid);
                self.next_uid += 1;
                cur.obs_num.push(0);
                cur.split_from.push(splits.get(i).copied().flatten());
            }
        }
        cur.merged_into = vec![None; n1];
        if let (Some(min_overlap), Some(f2)) = (self.merge_split, frame2) {
            let dt = f2.time - frame1.time;
            let grid = &self.grid;
            let ov = overlap(
                n1,
                |i| o1.cells(i),
                |i, c| grid.index_at(displace(grid.unit_vector(c as usize), predicted[i].0, dt)),
                &f2.objects.labels.labels,
            );
            let area = |o: &Objects| o.shapes.iter().map(|s| s.area).collect::<Vec<_>>();
            let l = links(&ov, &pairs, &area(o1), &area(&f2.objects), min_overlap);
            let mut continues: Vec<Option<usize>> = vec![None; f2.objects.len()];
            for (i, &j) in pairs.iter().enumerate() {
                if j != 0 && continues[j as usize - 1].is_none() {
                    continues[j as usize - 1] = Some(i);
                }
            }
            cur.merged_into = l
                .merged_into
                .iter()
                .map(|j| j.and_then(|j| continues[j]).map(|i| cur.uid[i]))
                .collect();
            self.pending_splits = l.split_from.iter().map(|i| i.map(|i| cur.uid[i])).collect();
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
        let started = Instant::now();
        let levels = self.levels;
        let data = &frame.data;
        let value = move |c: usize| {
            (0..levels)
                .map(|l| data[l * n + c])
                .filter(|v| !v.is_missing())
                .map(Sample::to_f64)
                .fold(0.0, f64::max)
        };
        if self.visit.len() != n {
            self.visit = vec![u32::MAX; n];
        }
        let iso = isolated(&self.grid, &value, o, &self.params, &mut self.visit);
        self.timings.isolation += started.elapsed();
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
            t.isolated.push(iso[i]);
            if self.merge_split.is_some() {
                t.split_from.push(cur.split_from[i]);
                t.merged_into.push(cur.merged_into[i]);
            }
            if self.keep_cells {
                t.cells.push(
                    o.cells(i)
                        .iter()
                        .map(|&c| self.grid.hash(c as usize))
                        .collect(),
                );
            }
        }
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

    /// A field of Gaussian bumps `(lon, lat, width in m, height)` plus `base`
    /// where the sum exceeds `cut`.
    fn bumps(grid: &HealpixGrid, list: &[(f64, f64, f64, f64)]) -> Vec<f64> {
        (0..grid.len_cells())
            .map(|i| {
                let p = grid.unit_vector(i);
                list.iter()
                    .map(|&(lon, lat, w, h)| {
                        let (lon, lat) = (lon.to_radians(), lat.to_radians());
                        let c = [lat.cos() * lon.cos(), lat.cos() * lon.sin(), lat.sin()];
                        let d = distance(p, c) / w;
                        h * (-0.5 * d * d).exp()
                    })
                    .sum()
            })
            .collect()
    }

    #[test]
    fn isolation_on_the_sphere() {
        let grid = HealpixGrid::global(8).unwrap(); // cells of about 25 km
        let params = Params {
            field_thresh: 3.0,
            iso_thresh: 1.5,
            iso_smooth: 1.0,
            min_size: 500.0,
            ..Params::metric()
        };
        let field = bumps(
            &grid,
            &[
                // a single bump: isolated
                (10.0, 0.0, 60_000.0, 10.0),
                // two peaks 300 km apart in one object: not isolated
                (40.0, 20.0, 60_000.0, 10.0),
                (42.8, 20.0, 60_000.0, 10.0),
                (41.4, 20.0, 120_000.0, 4.0),
                // two objects joined by values above iso_thresh: neither
                (80.0, -30.0, 50_000.0, 10.0),
                (83.0, -30.0, 50_000.0, 10.0),
                (81.5, -30.0, 150_000.0, 2.0),
            ],
        );
        let mask: Vec<bool> = field.iter().map(|&v| v > params.field_thresh).collect();
        let area = grid.cell_area_km2();
        let objects = label(&grid, &mask).without_small_by(|_| area, params.min_size);
        let o = Objects::new(&grid, objects);
        assert_eq!(o.len(), 4);
        let mut visit = vec![u32::MAX; grid.len_cells()];
        let iso = isolated(&grid, &|c| field[c], &o, &params, &mut visit);
        assert!(visit.iter().all(|&v| v == u32::MAX));
        let by_lon: Vec<(i64, bool)> = o
            .shapes
            .iter()
            .zip(&iso)
            .map(|(s, &i)| (s.lon_lat().0.round() as i64, i))
            .collect();
        let mut sorted = by_lon.clone();
        sorted.sort_unstable();
        assert_eq!(
            sorted,
            vec![(10, true), (41, false), (80, false), (83, false)]
        );
    }

    #[test]
    fn isolation_column_is_written() {
        let grid = HealpixGrid::global(6).unwrap();
        let params = Params {
            field_thresh: 3.0,
            min_size: 1000.0,
            ..Params::metric()
        };
        let mut tracker = SphereTracker::<f32>::new(grid.clone(), 1, params, false);
        let frame: Vec<f32> = bumps(&grid, &[(100.0, 10.0, 200_000.0, 10.0)])
            .into_iter()
            .map(|v| v as f32)
            .collect();
        tracker.push(frame.clone(), 0.0).unwrap();
        tracker.push(frame, 3600.0).unwrap();
        tracker.finish();
        assert_eq!(tracker.table().isolated, vec![true, true]);
        assert!(tracker.timings().isolation > Duration::ZERO);
    }

    /// 5 inside the boxes `(lon0, lon1, lat0, lat1)` in degrees, else 0.
    fn boxes(grid: &HealpixGrid, list: &[(f64, f64, f64, f64)]) -> Vec<f32> {
        (0..grid.len_cells())
            .map(|i| {
                let (lon, lat) = grid.center(i);
                let (lon, lat) = (lon.to_degrees(), lat.to_degrees());
                let inside = list
                    .iter()
                    .any(|&(a, b, c, d)| lon >= a && lon < b && lat >= c && lat < d);
                if inside { 5.0 } else { 0.0 }
            })
            .collect()
    }

    #[test]
    fn merges_and_splits_on_the_sphere() {
        let grid = HealpixGrid::global(7).unwrap(); // cells of about 50 km
        let params = Params {
            field_thresh: 1.0,
            min_size: 5000.0,
            search_margin: 400_000.0,
            flow_margin: 1_000_000.0,
            ..Params::metric()
        };
        let mut tracker =
            SphereTracker::<f32>::new(grid.clone(), 1, params, false).merge_split(Some(0.25));
        // left: one box splits into two; right: two boxes merge into one
        let before = [
            (10.0, 20.0, -5.0, 5.0),
            (40.0, 44.0, -5.0, 5.0),
            (46.0, 50.0, -5.0, 5.0),
        ];
        let after = [
            (10.0, 14.0, -5.0, 5.0),
            (16.0, 20.0, -5.0, 5.0),
            (40.0, 50.0, -5.0, 5.0),
        ];
        tracker.push(boxes(&grid, &before), 0.0).unwrap();
        tracker.push(boxes(&grid, &after), 3600.0).unwrap();
        tracker.finish();
        let t = tracker.table();
        assert_eq!(t.len(), 6);
        let lon = |i: usize| t.lon[i];
        // the box at lon 10..20 (scan 0) has one part that starts a new track
        let left = (0..3).find(|&i| lon(i) < 30.0).unwrap();
        let splits: Vec<usize> = (0..6).filter(|&i| t.split_from[i].is_some()).collect();
        assert_eq!(splits.len(), 1, "{:?}", t.split_from);
        assert_eq!(t.scan[splits[0]], 1);
        assert_eq!(t.split_from[splits[0]], Some(t.uid[left]));
        // one of the right boxes ends and merges into the track of the other
        let merges: Vec<usize> = (0..6).filter(|&i| t.merged_into[i].is_some()).collect();
        assert_eq!(merges.len(), 1, "{:?}", t.merged_into);
        let m = merges[0];
        assert_eq!(t.scan[m], 0);
        let into = t.merged_into[m].unwrap();
        assert_ne!(into, t.uid[m]);
        assert!((0..6).any(|i| t.scan[i] == 1 && t.uid[i] == into && lon(i) > 30.0));
    }
}
