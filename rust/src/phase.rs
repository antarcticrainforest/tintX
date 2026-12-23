//! Phase correlation: the displacement between two images.
//!
//! The cross power spectrum of two images, transformed back, peaks at the
//! shift that moves the first image onto the second. This is used for the
//! shift of the whole field (global shift) and of the area around each
//! object (local or ambient flow).
//!
//! Spectra are computed with a real-to-complex FFT (half the work and
//! memory of a complex FFT) and can be kept: the tracker reuses the
//! spectrum of a frame for the next pair of frames.

use crate::numeric::{argmax, gaussian_filter_2d};
use rayon::prelude::*;
use realfft::{ComplexToReal, RealFftPlanner, RealToComplex};
use rustfft::num_complex::Complex;
use rustfft::{Fft, FftPlanner};
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

/// Fields smaller than this are transformed on one thread.
const PARALLEL_CELLS: usize = 1 << 15;

/// Spectrum of a real image: `rows x (cols / 2 + 1)` values, column-major.
#[derive(Debug, Clone)]
pub struct Spectrum {
    rows: usize,
    cols: usize,
    /// `data[k * rows + r]` is frequency `(r, k)`.
    data: Vec<Complex<f64>>,
}

impl Spectrum {
    /// Number of rows of the image.
    #[must_use]
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Number of columns of the image.
    #[must_use]
    pub fn cols(&self) -> usize {
        self.cols
    }

    /// Bytes used by the spectrum.
    #[must_use]
    pub fn bytes(&self) -> usize {
        self.data.len() * std::mem::size_of::<Complex<f64>>()
    }
}

/// How the cross-covariance is smoothed before the peak search.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Smoothing {
    /// Direct Gaussian filter with `reflect` boundaries, as scipy does it
    /// (exact results of the Python version, slow for large images).
    Reflect,
    /// Gaussian applied in the Fourier domain (circular boundaries, which
    /// suit the circular cross-covariance). Costs one multiplication per
    /// frequency.
    Spectral,
}

/// How the peak index is turned into a shift.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PeakConvention {
    /// The Python formula `(index + 1) - round(size / 2)` with its
    /// quadrant swap: one cell too large for even sizes.
    Legacy,
    /// The true shift, `-size / 2 <= shift < size / 2`.
    Exact,
}

/// A cache of FFT plans, shared between threads.
///
/// Planning an FFT for a length is expensive; the plans are reused for
/// every image with the same size.
///
/// # Examples
///
/// ```
/// use tintx_core::phase::{FftCache, PeakConvention, Smoothing};
///
/// let cache = FftCache::default();
/// let a = vec![0.0, 1.0, 1.0, 0.0, 0.0, 0.0];
/// let b = vec![0.0, 0.0, 1.0, 1.0, 0.0, 0.0];
/// // b is a shifted by one column to the right; the legacy result is one
/// // larger in every direction (see `flow_vector`)
/// let shift = cache.flow_vector(&a, &b, 1, 6, true).unwrap();
/// assert_eq!(shift, [1.0, 2.0]);
///
/// // with the exact convention the shift is right
/// let (s1, s2) = (cache.spectrum(&a, 1, 6), cache.spectrum(&b, 1, 6));
/// let exact = cache.shift(&s1, &s2, Smoothing::Spectral, PeakConvention::Exact);
/// assert_eq!(exact, Some([0.0, 1.0]));
/// ```
pub struct FftCache {
    real: Mutex<RealFftPlanner<f64>>,
    complex: Mutex<FftPlanner<f64>>,
    r2c: Mutex<HashMap<usize, Arc<dyn RealToComplex<f64>>>>,
    c2r: Mutex<HashMap<usize, Arc<dyn ComplexToReal<f64>>>>,
    forward: Mutex<HashMap<usize, Arc<dyn Fft<f64>>>>,
    inverse: Mutex<HashMap<usize, Arc<dyn Fft<f64>>>>,
}

impl Default for FftCache {
    fn default() -> Self {
        Self {
            real: Mutex::new(RealFftPlanner::new()),
            complex: Mutex::new(FftPlanner::new()),
            r2c: Mutex::new(HashMap::new()),
            c2r: Mutex::new(HashMap::new()),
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

fn plan<T: ?Sized>(map: &Mutex<HashMap<usize, Arc<T>>>, len: usize, make: impl FnOnce() -> Arc<T>) -> Arc<T> {
    map.lock().expect("fft cache poisoned").entry(len).or_insert_with(make).clone()
}

type RowBuffers<A, B> = (Vec<A>, Vec<B>);

impl FftCache {
    fn r2c(&self, len: usize) -> Arc<dyn RealToComplex<f64>> {
        plan(&self.r2c, len, || self.real.lock().expect("planner").plan_fft_forward(len))
    }

    fn c2r(&self, len: usize) -> Arc<dyn ComplexToReal<f64>> {
        plan(&self.c2r, len, || self.real.lock().expect("planner").plan_fft_inverse(len))
    }

    fn complex(&self, len: usize, inverse: bool) -> Arc<dyn Fft<f64>> {
        if inverse {
            plan(&self.inverse, len, || self.complex.lock().expect("planner").plan_fft_inverse(len))
        } else {
            plan(&self.forward, len, || self.complex.lock().expect("planner").plan_fft_forward(len))
        }
    }

    /// Spectrum of a real `rows x cols` image (row-major).
    ///
    /// # Examples
    ///
    /// ```
    /// use tintx_core::phase::FftCache;
    ///
    /// let cache = FftCache::default();
    /// let s = cache.spectrum(&vec![1.0; 4 * 6], 4, 6);
    /// assert_eq!((s.rows(), s.cols()), (4, 6));
    /// assert_eq!(s.bytes(), 4 * 4 * 16); // 4 rows x (6 / 2 + 1) frequencies
    /// ```
    ///
    /// # Panics
    ///
    /// Panics if `image.len() != rows * cols`.
    #[must_use]
    pub fn spectrum(&self, image: &[f64], rows: usize, cols: usize) -> Spectrum {
        assert_eq!(image.len(), rows * cols, "image must have rows * cols values");
        let half = cols / 2 + 1;
        let r2c = self.r2c(cols);
        let parallel = rows * cols >= PARALLEL_CELLS;
        // rows: real to complex, row-major `rows x half`
        let mut rowwise = vec![Complex::new(0.0, 0.0); rows * half];
        let row_fft = |(out, line): (&mut [Complex<f64>], &[f64]), buf: &mut RowBuffers<f64, Complex<f64>>| {
            buf.0.copy_from_slice(line);
            r2c.process_with_scratch(&mut buf.0, out, &mut buf.1).expect("lengths match");
        };
        let init = || (vec![0.0; cols], r2c.make_scratch_vec());
        if parallel {
            rowwise
                .par_chunks_mut(half)
                .zip(image.par_chunks(cols))
                .for_each_init(init, |buf, pair| row_fft(pair, buf));
        } else {
            let mut buf = init();
            rowwise.chunks_mut(half).zip(image.chunks(cols)).for_each(|pair| row_fft(pair, &mut buf));
        }
        // columns: complex FFT, stored column-major
        let mut data = transpose(&rowwise, rows, half);
        self.columns(&mut data, rows, false, parallel);
        Spectrum { rows, cols, data }
    }

    fn columns(&self, data: &mut [Complex<f64>], rows: usize, inverse: bool, parallel: bool) {
        let fft = self.complex(rows, inverse);
        let init = || vec![Complex::new(0.0, 0.0); fft.get_inplace_scratch_len()];
        if parallel {
            data.par_chunks_mut(rows)
                .for_each_init(init, |scratch, col| fft.process_with_scratch(col, scratch));
        } else {
            let mut scratch = init();
            data.chunks_mut(rows).for_each(|col| fft.process_with_scratch(col, &mut scratch));
        }
    }

    /// Normalised cross-covariance of two images from their spectra.
    ///
    /// The real part of the inverse transform of the normalised cross power
    /// spectrum, with the quadrants swapped as in the Python version: a
    /// shift of zero ends up at row `(rows - rows / 2) % rows` and the
    /// matching column (the middle for even sizes, one past it for odd).
    /// With `spectral_sigma` the cross power spectrum is multiplied by the
    /// transfer function of a Gaussian with that standard deviation (cells)
    /// before the inverse transform.
    ///
    /// # Panics
    ///
    /// Panics if the spectra belong to images of different sizes.
    #[must_use]
    pub fn cross_covariance_spectra(&self, s1: &Spectrum, s2: &Spectrum, spectral_sigma: Option<f64>) -> Vec<f64> {
        assert_eq!((s1.rows, s1.cols), (s2.rows, s2.cols), "spectra of different sizes");
        let (rows, cols) = (s1.rows, s1.cols);
        let half = cols / 2 + 1;
        let parallel = rows * cols >= PARALLEL_CELLS;
        let gauss = |n: usize, k: usize, sigma: f64| {
            // frequency k of n points, wrapped to -n/2..n/2
            let f = if k <= n / 2 { k as f64 } else { k as f64 - n as f64 } / n as f64;
            (-2.0 * std::f64::consts::PI * std::f64::consts::PI * sigma * sigma * f * f).exp()
        };
        let mut cps: Vec<Complex<f64>> = s1
            .data
            .iter()
            .zip(&s2.data)
            .map(|(a, b)| {
                let product = b * a.conj();
                let mut norm = product.norm();
                if norm == 0.0 {
                    norm = 1.0;
                }
                Complex::new(product.re / norm, product.im / norm)
            })
            .collect();
        if let Some(sigma) = spectral_sigma {
            let row_weights: Vec<f64> = (0..rows).map(|r| gauss(rows, r, sigma)).collect();
            for (k, col) in cps.chunks_mut(rows).enumerate() {
                let ck = gauss(cols, k, sigma);
                for (v, w) in col.iter_mut().zip(&row_weights) {
                    *v *= ck * w;
                }
            }
        }
        self.columns(&mut cps, rows, true, parallel);
        let rowwise = transpose(&cps, half, rows);
        let c2r = self.c2r(cols);
        let scale = 1.0 / (rows * cols) as f64;
        let mut real = vec![0.0; rows * cols];
        let row_ifft = |(out, line): (&mut [f64], &[Complex<f64>]), buf: &mut RowBuffers<Complex<f64>, Complex<f64>>| {
            buf.0.copy_from_slice(line);
            // the imaginary parts of the first and last value are rounding
            // noise of a Hermitian spectrum; realfft ignores them
            let _ = c2r.process_with_scratch(&mut buf.0, out, &mut buf.1);
            for v in out.iter_mut() {
                *v *= scale;
            }
        };
        let init = || (vec![Complex::new(0.0, 0.0); half], c2r.make_scratch_vec());
        if parallel {
            real.par_chunks_mut(cols)
                .zip(rowwise.par_chunks(half))
                .for_each_init(init, |buf, pair| row_ifft(pair, buf));
        } else {
            let mut buf = init();
            real.chunks_mut(cols).zip(rowwise.chunks(half)).for_each(|pair| row_ifft(pair, &mut buf));
        }
        let (rd2, cd2) = (rows / 2, cols / 2);
        let mut out = vec![0.0; rows * cols];
        for r in 0..rows {
            let src = (r + rd2) % rows * cols;
            let dst = r * cols;
            for c in 0..cols {
                out[dst + c] = real[src + (c + cd2) % cols];
            }
        }
        out
    }

    /// Normalised cross-covariance of two images (see
    /// [`cross_covariance_spectra`](Self::cross_covariance_spectra)).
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
    /// assert!((cov[8] - peak).abs() < 1e-12);
    /// ```
    #[must_use]
    pub fn cross_covariance(&self, im1: &[f64], im2: &[f64], rows: usize, cols: usize) -> Vec<f64> {
        let s1 = self.spectrum(im1, rows, cols);
        let s2 = self.spectrum(im2, rows, cols);
        self.cross_covariance_spectra(&s1, &s2, None)
    }

    /// Shift `[rows, cols]` from the image of `s1` to the image of `s2`.
    ///
    /// The cross-covariance is smoothed with a Gaussian of
    /// `sigma = min(rows, cols) / 8` and the first maximum is taken.
    ///
    /// # Examples
    ///
    /// ```
    /// use tintx_core::phase::{FftCache, PeakConvention, Smoothing};
    ///
    /// let cache = FftCache::default();
    /// let (rows, cols) = (32, 32);
    /// let mut a = vec![0.0; rows * cols];
    /// let mut b = vec![0.0; rows * cols];
    /// for r in 8..14 {
    ///     for c in 8..14 {
    ///         a[r * cols + c] = 1.0;
    ///         b[(r + 3) * cols + c - 2] = 1.0; // 3 rows down, 2 columns left
    ///     }
    /// }
    /// let (sa, sb) = (cache.spectrum(&a, rows, cols), cache.spectrum(&b, rows, cols));
    /// for smoothing in [Smoothing::Reflect, Smoothing::Spectral] {
    ///     let s = cache.shift(&sa, &sb, smoothing, PeakConvention::Exact);
    ///     assert_eq!(s, Some([3.0, -2.0]));
    /// }
    /// // the legacy convention adds one in each direction for even sizes
    /// let s = cache.shift(&sa, &sb, Smoothing::Reflect, PeakConvention::Legacy);
    /// assert_eq!(s, Some([4.0, -1.0]));
    /// ```
    #[must_use]
    pub fn shift(&self, s1: &Spectrum, s2: &Spectrum, smoothing: Smoothing, peak: PeakConvention) -> Option<[f64; 2]> {
        let (rows, cols) = (s1.rows, s1.cols);
        let sigma = (1.0 / 8.0) * rows.min(cols) as f64;
        let smooth = match smoothing {
            Smoothing::Reflect => {
                let cov = self.cross_covariance_spectra(s1, s2, None);
                gaussian_filter_2d(&cov, rows, cols, sigma)
            }
            Smoothing::Spectral => self.cross_covariance_spectra(s1, s2, Some(sigma)),
        };
        let index = argmax(&smooth)?;
        let (pr, pc) = (index / cols, index % cols);
        Some(match peak {
            PeakConvention::Legacy => [
                (pr + 1) as f64 - (rows as f64 / 2.0).round_ties_even(),
                (pc + 1) as f64 - (cols as f64 / 2.0).round_ties_even(),
            ],
            PeakConvention::Exact => {
                // undo the quadrant swap: lag = (index + n / 2) mod n, wrapped
                let lag = |p: usize, n: usize| {
                    let l = (p + n / 2) % n;
                    if l >= n.div_ceil(2) { l as f64 - n as f64 } else { l as f64 }
                };
                [lag(pr, rows), lag(pc, cols)]
            }
        })
    }

    /// Shift from `im1` to `im2` with the conventions of the Python
    /// version (`fft_flowvectors`).
    ///
    /// Returns `None` if one of the images is all zero, unless
    /// `global_shift` is set (the Python version always computes the global
    /// shift). The peak index is converted with
    /// `(index + 1) - round(size / 2)`, so for even sizes the shift comes
    /// out one cell larger in each direction (two identical images give
    /// `[1, 1]`).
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
    pub fn flow_vector(&self, im1: &[f64], im2: &[f64], rows: usize, cols: usize, global_shift: bool) -> Option<[f64; 2]> {
        let all_zero = |im: &[f64]| im.iter().copied().fold(f64::NEG_INFINITY, f64::max) == 0.0;
        if !global_shift && (all_zero(im1) || all_zero(im2)) {
            return None;
        }
        let cov = self.cross_covariance_complex(im1, im2, rows, cols);
        let sigma = (1.0 / 8.0) * rows.min(cols) as f64;
        let smooth = gaussian_filter_2d(&cov, rows, cols, sigma);
        let index = argmax(&smooth)?;
        let (pr, pc) = (index / cols, index % cols);
        Some([
            (pr + 1) as f64 - (rows as f64 / 2.0).round_ties_even(),
            (pc + 1) as f64 - (cols as f64 / 2.0).round_ties_even(),
        ])
    }

    /// Cross-covariance with a full complex FFT, used for the small local
    /// windows.
    ///
    /// The local windows are binary images: their smoothed cross-covariance
    /// often has exact ties, which the rounding of the FFT decides. The
    /// complex transform rounds like numpy's for these sizes, so the legacy
    /// mode gives the same local flows as the Python version.
    fn cross_covariance_complex(&self, im1: &[f64], im2: &[f64], rows: usize, cols: usize) -> Vec<f64> {
        let mut f1: Vec<Complex<f64>> = im1.iter().map(|&v| Complex::new(v, 0.0)).collect();
        let mut f2: Vec<Complex<f64>> = im2.iter().map(|&v| Complex::new(v, 0.0)).collect();
        self.fft2_complex(&mut f1, rows, cols, false);
        self.fft2_complex(&mut f2, rows, cols, false);
        for (a, b) in f1.iter_mut().zip(&f2) {
            let product = b * a.conj();
            let mut norm = product.norm();
            if norm == 0.0 {
                norm = 1.0;
            }
            *a = Complex::new(product.re / norm, product.im / norm);
        }
        self.fft2_complex(&mut f1, rows, cols, true);
        let (rd2, cd2) = (rows / 2, cols / 2);
        let mut out = vec![0.0; rows * cols];
        for r in 0..rows {
            let src = (r + rd2) % rows * cols;
            for c in 0..cols {
                out[r * cols + c] = f1[src + (c + cd2) % cols].re;
            }
        }
        out
    }

    /// 2-D complex FFT in place of a row-major `rows x cols` field.
    fn fft2_complex(&self, data: &mut [Complex<f64>], rows: usize, cols: usize, inverse: bool) {
        let row_plan = self.complex(cols, inverse);
        for row in data.chunks_exact_mut(cols) {
            row_plan.process(row);
        }
        let col_plan = self.complex(rows, inverse);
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
}

/// Transpose a row-major `rows x cols` matrix (in blocks, cache friendly).
fn transpose<T: Copy + Default + Send + Sync>(data: &[T], rows: usize, cols: usize) -> Vec<T> {
    const B: usize = 32;
    let mut out = vec![T::default(); rows * cols];
    for r0 in (0..rows).step_by(B) {
        for c0 in (0..cols).step_by(B) {
            for r in r0..(r0 + B).min(rows) {
                for c in c0..(c0 + B).min(cols) {
                    out[c * rows + r] = data[r * cols + c];
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn shifted_blob(rows: usize, cols: usize, dr: isize, dc: isize) -> (Vec<f64>, Vec<f64>) {
        let mut a = vec![0.0; rows * cols];
        let mut b = vec![0.0; rows * cols];
        for r in rows / 3..rows / 3 + 5 {
            for c in cols / 3..cols / 3 + 4 {
                a[r * cols + c] = 1.0;
                b[((r as isize + dr) as usize) * cols + (c as isize + dc) as usize] = 1.0;
            }
        }
        (a, b)
    }

    #[test]
    fn exact_shift_odd_and_even_sizes() {
        let cache = FftCache::default();
        for (rows, cols) in [(21, 30), (30, 21), (25, 25), (40, 64)] {
            for (dr, dc) in [(0, 0), (2, -3), (-4, 1)] {
                let (a, b) = shifted_blob(rows, cols, dr, dc);
                let s = cache.shift(
                    &cache.spectrum(&a, rows, cols),
                    &cache.spectrum(&b, rows, cols),
                    Smoothing::Spectral,
                    PeakConvention::Exact,
                );
                assert_eq!(s, Some([dr as f64, dc as f64]), "size {rows}x{cols}");
            }
        }
    }

    #[test]
    fn transpose_roundtrip() {
        let m: Vec<usize> = (0..35).collect();
        assert_eq!(transpose(&transpose(&m, 5, 7), 7, 5), m);
    }
}
