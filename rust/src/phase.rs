//! Phase correlation: the displacement between two images.
//!
//! The cross power spectrum of two images, transformed back, peaks at the
//! shift that moves the first image onto the second. This is used for the
//! shift of the whole field (global shift) and of the area around each
//! object (local or ambient flow) on regular grids.

use crate::numeric::{argmax, gaussian_filter_2d};
use rustfft::num_complex::Complex;
use rustfft::{Fft, FftPlanner};
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

/// A cache of FFT plans, shared between threads.
///
/// Planning an FFT for a length is expensive; the plans are reused for
/// every image with the same size.
///
/// # Examples
///
/// ```
/// use tintx_core::phase::FftCache;
///
/// let cache = FftCache::default();
/// let a = vec![0.0, 1.0, 1.0, 0.0, 0.0, 0.0];
/// let b = vec![0.0, 0.0, 1.0, 1.0, 0.0, 0.0];
/// // b is a shifted by one column to the right; the result is one larger
/// // in every direction (see `flow_vector`)
/// let shift = cache.flow_vector(&a, &b, 1, 6, true).unwrap();
/// assert_eq!(shift, [1.0, 2.0]);
/// ```
pub struct FftCache {
    planner: Mutex<FftPlanner<f64>>,
    forward: Mutex<HashMap<usize, Arc<dyn Fft<f64>>>>,
    inverse: Mutex<HashMap<usize, Arc<dyn Fft<f64>>>>,
}

impl Default for FftCache {
    fn default() -> Self {
        Self {
            planner: Mutex::new(FftPlanner::new()),
            forward: Mutex::new(HashMap::new()),
            inverse: Mutex::new(HashMap::new()),
        }
    }
}

impl std::fmt::Debug for FftCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FftCache").finish_non_exhaustive()
    }
}

impl FftCache {
    fn plan(&self, len: usize, inverse: bool) -> Arc<dyn Fft<f64>> {
        let cache = if inverse { &self.inverse } else { &self.forward };
        let mut map = cache.lock().expect("fft cache poisoned");
        map.entry(len)
            .or_insert_with(|| {
                let mut planner = self.planner.lock().expect("fft planner poisoned");
                if inverse {
                    planner.plan_fft_inverse(len)
                } else {
                    planner.plan_fft_forward(len)
                }
            })
            .clone()
    }

    /// 2-D FFT in place of a row-major `rows x cols` complex field.
    fn fft2(&self, data: &mut [Complex<f64>], rows: usize, cols: usize, inverse: bool) {
        let row_plan = self.plan(cols, inverse);
        for row in data.chunks_exact_mut(cols) {
            row_plan.process(row);
        }
        let col_plan = self.plan(rows, inverse);
        let mut column = vec![Complex::new(0.0, 0.0); rows];
        for c in 0..cols {
            for r in 0..rows {
                column[r] = data[r * cols + c];
            }
            col_plan.process(&mut column);
            for r in 0..rows {
                data[r * cols + c] = column[r];
            }
        }
        if inverse {
            let scale = 1.0 / (rows * cols) as f64;
            for v in data.iter_mut() {
                *v *= scale;
            }
        }
    }

    /// Normalised cross-covariance of two images.
    ///
    /// Same as `fft_crosscov` of the Python version: the real part of the
    /// inverse transform of the normalised cross power spectrum, with the
    /// quadrants swapped. A shift of zero ends up at row
    /// `(rows - rows / 2) % rows` and the matching column: the middle for
    /// even sizes, one past the middle for odd sizes.
    ///
    /// # Examples
    ///
    /// ```
    /// use tintx_core::phase::FftCache;
    ///
    /// let cache = FftCache::default();
    /// let img = vec![0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0];
    /// let cov = cache.cross_covariance(&img, &img, 3, 3);
    /// // identical images: zero shift, which is at (2, 2) for a 3 x 3 image
    /// let peak = cov.iter().cloned().fold(f64::MIN, f64::max);
    /// assert_eq!(cov[8], peak);
    /// ```
    ///
    /// # Panics
    ///
    /// Panics if the images do not have `rows * cols` values.
    #[must_use]
    pub fn cross_covariance(&self, im1: &[f64], im2: &[f64], rows: usize, cols: usize) -> Vec<f64> {
        assert_eq!(im1.len(), rows * cols);
        assert_eq!(im2.len(), rows * cols);
        let mut f1: Vec<Complex<f64>> = im1.iter().map(|&v| Complex::new(v, 0.0)).collect();
        let mut f2: Vec<Complex<f64>> = im2.iter().map(|&v| Complex::new(v, 0.0)).collect();
        self.fft2(&mut f1, rows, cols, false);
        self.fft2(&mut f2, rows, cols, false);
        for (a, b) in f1.iter_mut().zip(&f2) {
            let product = b * a.conj();
            let mut norm = product.norm();
            if norm == 0.0 {
                norm = 1.0;
            }
            *a = Complex::new(product.re / norm, product.im / norm);
        }
        self.fft2(&mut f1, rows, cols, true);
        let (rd2, cd2) = (rows / 2, cols / 2);
        let mut out = vec![0.0; rows * cols];
        for r in 0..rows {
            let src_r = (r + rd2) % rows;
            for c in 0..cols {
                out[r * cols + c] = f1[src_r * cols + (c + cd2) % cols].re;
            }
        }
        out
    }

    /// Displacement `[rows, cols]` from `im1` to `im2`.
    ///
    /// The cross-covariance is smoothed with a Gaussian of
    /// `sigma = min(rows, cols) / 8` and the first maximum is taken. Returns
    /// `None` if one of the images is all zero, unless `global_shift` is set
    /// (the Python version always computes the global shift).
    ///
    /// The result follows the Python version exactly, including its offset:
    /// the peak index is converted with `(index + 1) - round(size / 2)`, so
    /// for even sizes the shift comes out one cell larger in each direction
    /// (two identical images give `[1, 1]`).
    ///
    /// # Examples
    ///
    /// ```
    /// use tintx_core::phase::FftCache;
    ///
    /// let cache = FftCache::default();
    /// let (rows, cols) = (16, 16);
    /// let mut a = vec![0.0; rows * cols];
    /// let mut b = vec![0.0; rows * cols];
    /// for r in 4..8 {
    ///     for c in 4..8 {
    ///         a[r * cols + c] = 1.0;
    ///         b[(r + 2) * cols + c + 3] = 1.0; // 2 rows down, 3 columns right
    ///     }
    /// }
    /// // the true shift is [2, 3]; the Python formula reports it plus one
    /// assert_eq!(cache.flow_vector(&a, &b, rows, cols, false), Some([3.0, 4.0]));
    /// assert_eq!(cache.flow_vector(&a, &a, rows, cols, false), Some([1.0, 1.0]));
    ///
    /// // no object in one of the images: no local flow
    /// let empty = vec![0.0; rows * cols];
    /// assert_eq!(cache.flow_vector(&a, &empty, rows, cols, false), None);
    /// ```
    #[must_use]
    pub fn flow_vector(
        &self,
        im1: &[f64],
        im2: &[f64],
        rows: usize,
        cols: usize,
        global_shift: bool,
    ) -> Option<[f64; 2]> {
        let all_zero = |im: &[f64]| im.iter().cloned().fold(f64::NEG_INFINITY, f64::max) == 0.0;
        if !global_shift && (all_zero(im1) || all_zero(im2)) {
            return None;
        }
        let cov = self.cross_covariance(im1, im2, rows, cols);
        let sigma = (1.0 / 8.0) * rows.min(cols) as f64;
        let smooth = gaussian_filter_2d(&cov, rows, cols, sigma);
        let peak = argmax(&smooth)?;
        let (pr, pc) = (peak / cols, peak % cols);
        Some([
            (pr + 1) as f64 - (rows as f64 / 2.0).round_ties_even(),
            (pc + 1) as f64 - (cols as f64 / 2.0).round_ties_even(),
        ])
    }
}
