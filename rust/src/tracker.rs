//! The tracker: feeds frames one by one and writes the track table.
//!
//! Only two frames are held in memory. A frame's objects are written to the
//! table when the next frame has been seen, because the match with the next
//! frame decides which track an object continues.

use crate::grid::RegularGrid;
use crate::isolation::{IsolationParams, isolated};
use crate::label::{Labels, label};
use crate::objects::Objects;
use crate::phase::{FftCache, PeakConvention, Smoothing, Spectrum};
use crate::polygon::{Outline, outlines};
use crate::sample::{Sample, nan_max_mean};
use crate::tint::{Frame, Params, ShiftRecord, Step, disparities, match_pairs};
use crate::numeric::round_to;
use std::time::{Duration, Instant};
use thiserror::Error;

/// Errors of the tracker.
#[derive(Debug, Error, PartialEq, Eq)]
pub enum TrackError {
    /// A frame does not have `levels * rows * cols` values.
    #[error("frame has {got} values, expected {expected}")]
    FrameSize {
        /// Values expected.
        expected: usize,
        /// Values given.
        got: usize,
    },
    /// Times must increase.
    #[error("time {time} is not after the previous time {previous}")]
    TimeOrder {
        /// The new time.
        time: String,
        /// The time of the previous frame.
        previous: String,
    },
}

/// One frame: data, labels and objects.
#[derive(Debug, Clone)]
struct FrameState<T> {
    data: Vec<T>,
    time: f64,
    labels: Labels,
    objects: Objects,
}

/// The objects alive in the current frame (`current_objects` in Python).
#[derive(Debug, Clone, Default)]
struct Current {
    uid: Vec<u64>,
    id2: Vec<u32>,
    obs_num: Vec<u32>,
    last_heads: Vec<Option<[i64; 2]>>,
}

/// Columns of the track table: one row per object and frame.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct TrackTable {
    /// Number of the frame (scan), starting at 0.
    pub scan: Vec<u64>,
    /// Unique id of the track.
    pub uid: Vec<u64>,
    /// Time of the frame (as given to [`Tracker::push`]).
    pub time: Vec<f64>,
    /// Number of the frame the track has been seen in, 0 for the first.
    pub obs_num: Vec<u32>,
    /// Column of the object centroid (mean of the cells), 3 decimals.
    pub grid_x: Vec<f64>,
    /// Row of the object centroid, 3 decimals.
    pub grid_y: Vec<f64>,
    /// Row of the cell nearest to the centroid.
    pub row: Vec<u32>,
    /// Column of the cell nearest to the centroid.
    pub col: Vec<u32>,
    /// Number of cells.
    pub area: Vec<u64>,
    /// Maximum of the field over the object (all levels).
    pub max: Vec<f64>,
    /// Mean of the field over the object (all levels).
    pub mean: Vec<f64>,
    /// Isolation flag.
    pub isolated: Vec<bool>,
    /// Outline of the object (if requested).
    pub outlines: Vec<Vec<Outline>>,
    /// How the shift was chosen.
    pub shifts: Vec<ShiftRecord>,
}

impl TrackTable {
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

/// Time spent in the stages of the tracking.
///
/// # Examples
///
/// ```
/// use tintx_core::tracker::Timings;
///
/// let t = Timings::default();
/// assert_eq!(t.total().as_secs(), 0);
/// ```
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Timings {
    /// Thresholding, labelling and object statistics.
    pub detect: Duration,
    /// Phase correlation of the whole field.
    pub global_shift: Duration,
    /// Local flow, shift correction, search, disparity and assignment.
    pub matching: Duration,
    /// Isolation test.
    pub isolation: Duration,
    /// Writing the rows: maximum, mean and outlines.
    pub write: Duration,
}

impl Timings {
    /// Sum of all stages.
    #[must_use]
    pub fn total(&self) -> Duration {
        self.detect + self.global_shift + self.matching + self.isolation + self.write
    }
}

/// Options of the tracker that are not tuning parameters.
#[derive(Debug, Clone, Copy)]
pub struct Options {
    /// Compute object outlines (polygons).
    pub outlines: bool,
}

impl Default for Options {
    fn default() -> Self {
        Self { outlines: true }
    }
}

/// Tracks objects on a regular grid, frame by frame.
///
/// # Examples
///
/// A square that moves two columns to the right per frame is one track:
///
/// ```
/// use tintx_core::grid::RegularGrid;
/// use tintx_core::tint::Params;
/// use tintx_core::tracker::{Options, Tracker};
///
/// let grid = RegularGrid::new(40, 40);
/// let params = Params { field_thresh: 0.5, min_size: 2.0, ..Params::default() };
/// let mut tracker = Tracker::<f32>::new(grid, 1, params, Options::default());
/// for step in 0..4 {
///     let mut frame = vec![0.0_f32; 40 * 40];
///     for r in 15..22 {
///         for c in 5 + 2 * step..12 + 2 * step {
///             frame[r * 40 + c] = 1.0;
///         }
///     }
///     tracker.push(frame, 600.0 * step as f64).unwrap();
/// }
/// tracker.finish();
/// let table = tracker.table();
/// assert_eq!(table.len(), 4);
/// assert!(table.uid.iter().all(|&u| u == 0));     // one track
/// assert_eq!(table.obs_num, vec![0, 1, 2, 3]);
/// assert_eq!(table.grid_x, vec![8.0, 10.0, 12.0, 14.0]);
/// assert_eq!(table.area, vec![49; 4]);
/// ```
///
/// Two objects that appear and vanish get separate tracks:
///
/// ```
/// use tintx_core::grid::RegularGrid;
/// use tintx_core::tint::Params;
/// use tintx_core::tracker::{Options, Tracker};
///
/// let grid = RegularGrid::new(20, 20);
/// let params = Params { field_thresh: 0.5, min_size: 1.0, ..Params::default() };
/// let options = Options { outlines: false };
/// let mut tracker = Tracker::<f64>::new(grid, 1, params, options);
/// let blob = |r0: usize, c0: usize| {
///     let mut f = vec![0.0; 400];
///     for r in r0..r0 + 3 {
///         for c in c0..c0 + 3 {
///             f[r * 20 + c] = 5.0;
///         }
///     }
///     f
/// };
/// tracker.push(blob(2, 2), 0.0).unwrap();
/// tracker.push(vec![0.0; 400], 60.0).unwrap();   // nothing
/// tracker.push(blob(12, 12), 120.0).unwrap();
/// tracker.finish();
/// assert_eq!(tracker.table().uid, vec![0, 1]);
/// assert_eq!(tracker.cells_tracked(), 2);
/// ```
#[derive(Debug)]
pub struct Tracker<T: Sample> {
    grid: RegularGrid,
    levels: usize,
    params: Params,
    options: Options,
    fft: FftCache,
    /// Last frame seen, not yet written.
    pending: Option<FrameState<T>>,
    /// Spectrum of the pending frame, if it was needed already.
    pending_spectrum: Option<Spectrum>,
    current: Option<Current>,
    new_rain: bool,
    scan: i64,
    interval: Option<f64>,
    interval_ratio: Option<f64>,
    next_uid: u64,
    tally: [u64; 6],
    table: TrackTable,
    timings: Timings,
}

impl<T: Sample> Tracker<T> {
    /// A tracker for frames of `levels` fields on `grid`.
    #[must_use]
    pub fn new(grid: RegularGrid, levels: usize, params: Params, options: Options) -> Self {
        Self {
            grid,
            levels: levels.max(1),
            params,
            options,
            fft: FftCache::default(),
            pending: None,
            pending_spectrum: None,
            current: None,
            new_rain: true,
            scan: -1,
            interval: None,
            interval_ratio: None,
            next_uid: 0,
            tally: [0; 6],
            table: TrackTable::default(),
            timings: Timings::default(),
        }
    }

    /// The tuning parameters.
    #[must_use]
    pub fn params(&self) -> &Params {
        &self.params
    }

    /// The rows written so far.
    #[must_use]
    pub fn table(&self) -> &TrackTable {
        &self.table
    }

    /// Take the rows written so far, leaving an empty table.
    pub fn take_table(&mut self) -> TrackTable {
        std::mem::take(&mut self.table)
    }

    /// How often each shift correction case (0 to 5) was used.
    #[must_use]
    pub fn correction_tally(&self) -> [u64; 6] {
        self.tally
    }

    /// Number of tracks started so far.
    #[must_use]
    pub fn cells_tracked(&self) -> u64 {
        self.next_uid
    }

    /// Time spent in the stages so far.
    #[must_use]
    pub fn timings(&self) -> Timings {
        self.timings
    }

    fn detect(&self, data: &[T]) -> Labels {
        let n = self.grid.rows * self.grid.cols;
        let thresh = self.params.field_thresh;
        // missing values count as 0, like `data.filled(0)` in Python
        let mask: Vec<bool> = (0..n)
            .map(|c| {
                (0..self.levels).any(|l| {
                    let v = data[l * n + c];
                    let v = if v.is_missing() { 0.0 } else { v.to_f64() };
                    v > thresh
                })
            })
            .collect();
        label(&self.grid, &mask).without_small(self.params.min_size)
    }

    fn level0(&self, data: &[T]) -> Vec<f64> {
        let n = self.grid.rows * self.grid.cols;
        data[..n].iter().map(|v| if v.is_missing() { 0.0 } else { v.to_f64() }).collect()
    }

    /// Add the next frame.
    ///
    /// `data` holds the levels of the frame one after another, each in
    /// row-major order; NaN marks missing values. `time` is in seconds (any
    /// origin) and must increase from frame to frame.
    ///
    /// # Errors
    ///
    /// [`TrackError::FrameSize`] if `data` has the wrong size and
    /// [`TrackError::TimeOrder`] if `time` does not increase.
    pub fn push(&mut self, data: Vec<T>, time: f64) -> Result<(), TrackError> {
        let expected = self.levels * self.grid.rows * self.grid.cols;
        if data.len() != expected {
            return Err(TrackError::FrameSize { expected, got: data.len() });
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
        let labels = self.detect(&data);
        let objects = Objects::new(&self.grid, &labels);
        self.timings.detect += started.elapsed();
        let frame2 = FrameState { data, time, labels, objects };
        if let Some(frame1) = self.pending.take() {
            self.scan += 1;
            let interval = frame2.time - frame1.time;
            if let Some(old) = self.interval {
                self.interval_ratio = Some(interval / old);
            }
            self.interval = Some(interval);
            // the cached spectrum belongs to frame 1; step() stores the one of
            // frame 2 if it computes it
            let spectrum1 = self.pending_spectrum.take();
            self.step(&frame1, Some(&frame2), spectrum1);
        }
        self.pending = Some(frame2);
        Ok(())
    }

    /// Write the objects of the last frame. Call after the last [`push`].
    ///
    /// [`push`]: Tracker::push
    pub fn finish(&mut self) {
        if let Some(frame1) = self.pending.take() {
            self.scan += 1;
            self.pending_spectrum = None;
            self.step(&frame1, None, None);
        }
    }

    fn step(&mut self, frame1: &FrameState<T>, frame2: Option<&FrameState<T>>, spectrum1: Option<Spectrum>) {
        if frame1.labels.count == 0 {
            self.new_rain = true;
            self.current = None;
            return;
        }
        let n1 = frame1.objects.len();
        let mut records: Vec<ShiftRecord> = Vec::new();
        let pairs: Vec<u32> = match frame2 {
            Some(f2) if f2.labels.count > 0 => {
                let started = Instant::now();
                let (rows, cols) = (self.grid.rows, self.grid.cols);
                let s1 = match spectrum1 {
                    Some(s) => s,
                    None => self.fft.spectrum(&self.level0(&frame1.data), rows, cols),
                };
                let s2 = self.fft.spectrum(&self.level0(&f2.data), rows, cols);
                let global = self
                    .fft
                    .shift(&s1, &s2, Smoothing::Reflect, PeakConvention::Legacy)
                    .unwrap_or([0.0, 0.0]);
                // frame 2 is the first frame of the next pair
                self.pending_spectrum = Some(s2);
                self.timings.global_shift += started.elapsed();
                let started = Instant::now();
                let ratio = self.interval_ratio;
                let current = self.current.as_ref();
                let heads = |i: usize| -> Option<[f64; 2]> {
                    let cur = current?;
                    let pos = cur.id2.iter().position(|&id| id as usize == i + 1)?;
                    let h = cur.last_heads[pos]?;
                    let r = ratio.unwrap_or(f64::NAN);
                    Some([round_to(h[0] as f64 * r, 2), round_to(h[1] as f64 * r, 2)])
                };
                let step = Step { interval: self.interval.unwrap_or(f64::NAN), interval_ratio: ratio };
                let (matrix, recs) = disparities(
                    Frame { labels: &frame1.labels.labels, objects: &frame1.objects },
                    Frame { labels: &f2.labels.labels, objects: &f2.objects },
                    &self.grid,
                    global,
                    &heads,
                    step,
                    &self.params,
                    &self.fft,
                );
                for r in &recs {
                    if r.no_local_flow {
                        self.tally[5] += 1;
                    }
                    self.tally[r.case as usize] += 1;
                }
                records = recs;
                let pairs = match_pairs(&matrix, n1, n1.max(f2.objects.len()), &self.params);
                self.timings.matching += started.elapsed();
                pairs
            }
            _ => vec![0; n1],
        };
        // uids: continue the tracks of objects matched in the previous step
        let mut cur = Current::default();
        for obj in 1..=n1 as u32 {
            let prev = if self.new_rain {
                None
            } else {
                self.current
                    .as_ref()
                    .and_then(|c| c.id2.iter().position(|&id| id == obj).map(|p| (c.uid[p], c.obs_num[p])))
            };
            match prev {
                Some((uid, obs)) => {
                    cur.uid.push(uid);
                    cur.obs_num.push(obs + 1);
                }
                None => {
                    cur.uid.push(self.next_uid);
                    self.next_uid += 1;
                    cur.obs_num.push(0);
                }
            }
        }
        self.new_rain = false;
        cur.last_heads = pairs
            .iter()
            .enumerate()
            .map(|(i, &id2)| {
                let f2 = frame2?;
                if id2 == 0 || id2 as usize > f2.objects.len() {
                    return None;
                }
                let a = frame1.objects.shapes[i].center_int;
                let b = f2.objects.shapes[id2 as usize - 1].center_int;
                Some([b[0] - a[0], b[1] - a[1]])
            })
            .collect();
        cur.id2 = pairs;
        self.write(frame1, &cur, records);
        self.current = Some(cur);
    }

    fn write(&mut self, frame: &FrameState<T>, cur: &Current, records: Vec<ShiftRecord>) {
        let n = self.grid.rows * self.grid.cols;
        let iso_params = IsolationParams {
            iso_thresh: self.params.iso_thresh,
            iso_smooth: self.params.iso_smooth,
            min_size: self.params.min_size / ((self.grid.rows as f64 / 1000.0) * (self.grid.cols as f64 / 1000.0)),
        };
        let started = Instant::now();
        let iso = isolated(&self.grid, &frame.data, self.levels, &frame.labels, &iso_params);
        self.timings.isolation += started.elapsed();
        let started = Instant::now();
        let t = &mut self.table;
        let mut values: Vec<T> = Vec::new();
        for (i, shape) in frame.objects.shapes.iter().enumerate() {
            let cells = frame.objects.cells(i);
            values.clear();
            for &c in cells {
                for l in 0..self.levels {
                    values.push(frame.data[l * n + c as usize]);
                }
            }
            let (max, mean) = nan_max_mean(&values);
            t.scan.push(self.scan as u64);
            t.uid.push(cur.uid[i]);
            t.time.push(frame.time);
            t.obs_num.push(cur.obs_num[i]);
            t.grid_x.push(shape.centroid[1]);
            t.grid_y.push(shape.centroid[0]);
            t.row.push(shape.centroid[0].round_ties_even() as u32);
            t.col.push(shape.centroid[1].round_ties_even() as u32);
            t.area.push(shape.area as u64);
            t.max.push(max);
            t.mean.push(mean);
            t.isolated.push(iso[i]);
            if self.options.outlines {
                let label = i as u32 + 1;
                let labels = &frame.labels.labels;
                t.outlines.push(outlines(cells, &self.grid, |c| labels[c] == label));
            }
            t.shifts.push(records.get(i).copied().unwrap_or(ShiftRecord {
                corrected: [f64::NAN; 2],
                global: [f64::NAN; 2],
                last_heads: None,
                phase: [f64::NAN; 2],
                case: u8::MAX,
                no_local_flow: false,
            }));
        }
        self.timings.write += started.elapsed();
    }
}
