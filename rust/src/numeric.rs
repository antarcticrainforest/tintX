//! Numerical helpers that reproduce the exact behaviour of the numpy and
//! scipy routines used by the original Python implementation.
//!
//! The tracking decisions (which pixel is a maximum, which object is the
//! best match) depend on comparisons of floating point numbers. To get the
//! same tracks as the Python version, sums, roundings and the Gaussian filter
//! follow the order of operations of numpy and scipy.

use rayon::prelude::*;

/// Sum of a slice in the order used by numpy (`np.sum` of a 1-D array).
///
/// numpy uses pairwise summation with blocks of eight partial sums, in the
/// precision of the array (`float32` arrays are summed in `f32`). The result
/// can differ in the last bits from a plain left-to-right sum.
///
/// # Examples
///
/// ```
/// use tintx_core::numeric::pairwise_sum;
///
/// assert_eq!(pairwise_sum(&[1.0, 2.0, 3.0]), 6.0);
/// // empty slices sum to zero
/// assert_eq!(pairwise_sum::<f64>(&[]), 0.0);
/// // long slices are split recursively, like numpy does
/// let ones = vec![1.0; 1000];
/// assert_eq!(pairwise_sum(&ones), 1000.0);
/// // f32 values are summed in f32, in numpy's order: eight partial sums
/// // first, so ten times 0.1 gives exactly 1.0 (a plain loop gives 1.0000001)
/// let tenths = vec![0.1_f32; 10];
/// assert_eq!(pairwise_sum(&tenths), 1.0_f32);
/// assert_eq!(tenths.iter().fold(0.0_f32, |a, b| a + b), 1.0000001_f32);
/// ```
#[must_use]
pub fn pairwise_sum<T>(values: &[T]) -> T
where
    T: Copy + Default + std::ops::Add<Output = T>,
{
    let n = values.len();
    if n < 8 {
        let mut res = T::default();
        for &v in values {
            res = res + v;
        }
        res
    } else if n <= 128 {
        let mut r = [T::default(); 8];
        r.copy_from_slice(&values[..8]);
        let full = n - n % 8;
        let mut i = 8;
        while i < full {
            for (j, acc) in r.iter_mut().enumerate() {
                *acc = *acc + values[i + j];
            }
            i += 8;
        }
        let mut res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        for &v in &values[full..] {
            res = res + v;
        }
        res
    } else {
        let mut n2 = n / 2;
        n2 -= n2 % 8;
        pairwise_sum(&values[..n2]) + pairwise_sum(&values[n2..])
    }
}

/// Round to `decimals` decimal places like `np.round`.
///
/// numpy multiplies by `10**decimals`, rounds half to even and divides
/// again. This is not the same as Python's built-in `round`, which rounds
/// the exact decimal value.
///
/// # Examples
///
/// ```
/// use tintx_core::numeric::round_to;
///
/// assert_eq!(round_to(1.2345, 3), 1.234);
/// assert_eq!(round_to(0.125, 2), 0.12);   // half to even
/// assert_eq!(round_to(2.675, 2), 2.68);   // numpy, not Python's 2.67
/// assert_eq!(round_to(2.5, 0), 2.0);
/// assert_eq!(round_to(-0.5, 0), -0.0);
/// ```
#[must_use]
pub fn round_to(value: f64, decimals: i32) -> f64 {
    if decimals == 0 {
        return value.round_ties_even();
    }
    let scale = 10f64.powi(decimals);
    (value * scale).round_ties_even() / scale
}

/// The 1-D Gaussian kernel of `scipy.ndimage.gaussian_filter`.
///
/// The kernel has `2 * radius + 1` weights with
/// `radius = int(truncate * sigma + 0.5)` and `truncate = 4`; the weights are
/// normalised to a sum of one.
///
/// # Examples
///
/// ```
/// use tintx_core::numeric::gaussian_kernel;
///
/// let k = gaussian_kernel(1.0);
/// assert_eq!(k.len(), 9);              // radius 4
/// assert!((k.iter().sum::<f64>() - 1.0).abs() < 1e-15);
/// assert_eq!(k[0], k[8]);              // symmetric
/// assert!(k[4] > k[3]);                // peak in the middle
/// ```
#[must_use]
pub fn gaussian_kernel(sigma: f64) -> Vec<f64> {
    let radius = gaussian_radius(sigma);
    let sigma2 = sigma * sigma;
    let factor = -0.5 / sigma2;
    let phi: Vec<f64> = (-(radius as i64)..=radius as i64)
        .map(|x| (factor * (x * x) as f64).exp())
        .collect();
    let total = pairwise_sum(&phi);
    phi.into_iter().map(|p| p / total).collect()
}

/// Radius of the scipy Gaussian kernel for `sigma` (truncate 4).
///
/// # Examples
///
/// ```
/// use tintx_core::numeric::gaussian_radius;
///
/// assert_eq!(gaussian_radius(4.0), 16);
/// assert_eq!(gaussian_radius(0.1), 0);
/// ```
#[must_use]
pub fn gaussian_radius(sigma: f64) -> usize {
    (4.0 * sigma + 0.5) as usize
}

/// Index of `i` mirrored into `0..n` with scipy's `reflect` mode.
///
/// `reflect` repeats the line as `d c b a | a b c d | d c b a`; it also
/// works when the kernel is longer than the line.
fn reflect(i: isize, n: usize) -> usize {
    let n = n as isize;
    let period = 2 * n;
    let m = i.rem_euclid(period);
    if m < n {
        m as usize
    } else {
        (period - 1 - m) as usize
    }
}

/// Correlate one line with a symmetric kernel like scipy's `correlate1d`.
///
/// `line` is the input, `out` receives the result. The order of the
/// additions follows scipy's symmetric-kernel loop (outermost weights first).
fn correlate_line(line: &[f64], kernel: &[f64], out: &mut [f64], ext: &mut Vec<f64>) {
    let n = line.len();
    let radius = kernel.len() / 2;
    ext.clear();
    ext.extend((0..n + 2 * radius).map(|k| line[reflect(k as isize - radius as isize, n)]));
    let centre = kernel[radius];
    for (i, o) in out.iter_mut().enumerate() {
        let c = i + radius;
        let mut acc = ext[c] * centre;
        for j in (1..=radius).rev() {
            acc += (ext[c + j] + ext[c - j]) * kernel[radius - j];
        }
        *o = acc;
    }
}

/// Smooth a row-major 2-D field like `scipy.ndimage.gaussian_filter`.
///
/// The filter runs along the rows' axis first (axis 0), then along the
/// columns (axis 1), with `reflect` boundaries and truncation at four
/// standard deviations. Non-finite values propagate as in scipy.
///
/// # Examples
///
/// ```
/// use tintx_core::numeric::gaussian_filter_2d;
///
/// // a constant field stays constant
/// let field = vec![2.0; 12];
/// let smooth = gaussian_filter_2d(&field, 3, 4, 1.0);
/// assert!(smooth.iter().all(|v| (v - 2.0).abs() < 1e-12));
///
/// // a single peak spreads out but keeps its sum (reflect boundaries keep
/// // the mass inside the field)
/// let mut peak = vec![0.0; 49];
/// peak[24] = 1.0;
/// let smooth = gaussian_filter_2d(&peak, 7, 7, 0.8);
/// assert!(smooth[24] < 1.0 && smooth[24] > smooth[23]);
/// assert!((smooth.iter().sum::<f64>() - 1.0).abs() < 1e-12);
/// ```
///
/// # Panics
///
/// Panics if `field.len() != rows * cols`.
#[must_use]
pub fn gaussian_filter_2d(field: &[f64], rows: usize, cols: usize, sigma: f64) -> Vec<f64> {
    assert_eq!(
        field.len(),
        rows * cols,
        "field does not have rows * cols values"
    );
    let kernel = gaussian_kernel(sigma);
    // axis 0: transpose so that each column is contiguous
    let mut columns = vec![0.0; rows * cols];
    for r in 0..rows {
        for c in 0..cols {
            columns[c * rows + r] = field[r * cols + c];
        }
    }
    let mut smooth_cols = vec![0.0; rows * cols];
    smooth_cols
        .par_chunks_mut(rows.max(1))
        .zip(columns.par_chunks(rows.max(1)))
        .for_each_init(Vec::new, |ext, (out, line)| {
            correlate_line(line, &kernel, out, ext);
        });
    let mut back = vec![0.0; rows * cols];
    for c in 0..cols {
        for r in 0..rows {
            back[r * cols + c] = smooth_cols[c * rows + r];
        }
    }
    // axis 1: rows are contiguous
    let mut out = vec![0.0; rows * cols];
    out.par_chunks_mut(cols.max(1))
        .zip(back.par_chunks(cols.max(1)))
        .for_each_init(Vec::new, |ext, (o, line)| {
            correlate_line(line, &kernel, o, ext);
        });
    out
}

/// The Gaussian filter of [`gaussian_filter_2d`] evaluated only on a window.
///
/// Returns the smoothed values of rows `r0..=r1` and columns `c0..=c1`
/// (row-major), bit for bit equal to the same cells of
/// `gaussian_filter_2d`. `value(row, col)` gives the field; it is only
/// called for the cells the window needs. Much cheaper than the full
/// filter when the window is small.
///
/// # Examples
///
/// ```
/// use tintx_core::numeric::{gaussian_filter_2d, gaussian_filter_window};
///
/// let (rows, cols) = (20, 30);
/// let field: Vec<f64> = (0..rows * cols).map(|i| ((i * 7) % 11) as f64).collect();
/// let full = gaussian_filter_2d(&field, rows, cols, 2.0);
/// let part = gaussian_filter_window(|r, c| field[r * cols + c], rows, cols, 2.0, 3, 5, 0, 9);
/// for r in 3..=5 {
///     for c in 0..=9 {
///         assert_eq!(part[(r - 3) * 10 + c], full[r * cols + c]);
///     }
/// }
/// ```
///
/// # Panics
///
/// Panics if the window is empty or outside the grid.
#[allow(clippy::too_many_arguments)]
#[must_use]
pub fn gaussian_filter_window(
    value: impl Fn(usize, usize) -> f64,
    rows: usize,
    cols: usize,
    sigma: f64,
    r0: usize,
    r1: usize,
    c0: usize,
    c1: usize,
) -> Vec<f64> {
    assert!(
        r0 <= r1 && r1 < rows && c0 <= c1 && c1 < cols,
        "window outside the grid"
    );
    gaussian_filter_window_periodic(
        value,
        rows,
        cols,
        sigma,
        [r0 as i64, r1 as i64, c0 as i64, c1 as i64],
        [false, false],
    )
}

/// [`gaussian_filter_window`] on a grid with periodic axes.
///
/// `periodic` is `[rows, cols]`; a periodic axis wraps around instead of
/// reflecting at the edges, and the window `[r0, r1, c0, c1]` may lie
/// partly beyond the edge of a periodic axis (unwrapped positions, e.g.
/// columns 8 to 11 of a 10-column grid). Non-periodic axes must lie inside
/// the grid.
///
/// # Examples
///
/// A field that is periodic in `x` smooths the same wherever the window is:
///
/// ```
/// use tintx_core::numeric::gaussian_filter_window_periodic;
///
/// let (rows, cols) = (5, 12);
/// let f = |r: usize, c: usize| ((r * 7 + c * 3) % 5) as f64;
/// let a = gaussian_filter_window_periodic(f, rows, cols, 1.5, [1, 2, 10, 13], [false, true]);
/// let b = gaussian_filter_window_periodic(f, rows, cols, 1.5, [1, 2, -2, 1], [false, true]);
/// assert_eq!(a, b); // columns 10, 11, 12 = 0, 13 = 1 and -2 = 10, ..., 1
/// ```
///
/// # Panics
///
/// Panics if the window is empty or outside the grid on a non-periodic
/// axis.
#[must_use]
pub fn gaussian_filter_window_periodic(
    value: impl Fn(usize, usize) -> f64,
    rows: usize,
    cols: usize,
    sigma: f64,
    window: [i64; 4],
    periodic: [bool; 2],
) -> Vec<f64> {
    let [r0, r1, c0, c1] = window;
    let inside =
        |lo: i64, hi: i64, n: usize, wrap: bool| lo <= hi && (wrap || (lo >= 0 && hi < n as i64));
    assert!(
        inside(r0, r1, rows, periodic[0]) && inside(c0, c1, cols, periodic[1]),
        "window outside the grid"
    );
    let index = |i: i64, n: usize, wrap: bool| {
        if wrap {
            i.rem_euclid(n as i64) as usize
        } else {
            reflect(i as isize, n)
        }
    };
    let kernel = gaussian_kernel(sigma);
    let radius = kernel.len() / 2;
    let centre = kernel[radius];
    let point = |get: &dyn Fn(usize) -> f64, i: i64, n: usize, wrap: bool| {
        let mut acc = get(index(i, n, wrap)) * centre;
        for j in (1..=radius).rev() {
            let right = get(index(i + j as i64, n, wrap));
            let left = get(index(i - j as i64, n, wrap));
            acc += (right + left) * kernel[radius - j];
        }
        acc
    };
    // columns that the second pass reads
    let mut needed: Vec<usize> = (c0..=c1)
        .flat_map(|c| {
            (0..=2 * radius as i64).map(move |j| index(c + j - radius as i64, cols, periodic[1]))
        })
        .collect();
    needed.sort_unstable();
    needed.dedup();
    let mut slot = vec![usize::MAX; cols];
    for (k, &c) in needed.iter().enumerate() {
        slot[c] = k;
    }
    let width = (c1 - c0 + 1) as usize;
    let mut out = Vec::with_capacity((r1 - r0 + 1) as usize * width);
    let mut first = vec![0.0; needed.len()];
    for r in r0..=r1 {
        // pass 1 (along rows, axis 0) for the needed columns of this row
        for (k, &c) in needed.iter().enumerate() {
            first[k] = point(&|i| value(i, c), r, rows, periodic[0]);
        }
        // pass 2 (along columns, axis 1)
        for c in c0..=c1 {
            out.push(point(&|j| first[slot[j]], c, cols, periodic[1]));
        }
    }
    out
}

/// Position of the first maximum with numpy's `argmax` semantics.
///
/// A NaN counts as larger than every number, so the first NaN wins.
///
/// # Examples
///
/// ```
/// use tintx_core::numeric::argmax;
///
/// assert_eq!(argmax(&[1.0, 3.0, 3.0, 2.0]), Some(1));   // first maximum
/// assert_eq!(argmax(&[1.0, f64::NAN, 5.0]), Some(1));   // NaN wins
/// assert_eq!(argmax(&[]), None);
/// ```
#[must_use]
pub fn argmax(values: &[f64]) -> Option<usize> {
    const CHUNK: usize = 1 << 16;
    if values.len() <= 4 * CHUNK {
        return argmax_serial(values);
    }
    // first maximum of every chunk, then the first of those (same result)
    let firsts: Vec<(usize, f64)> = values
        .par_chunks(CHUNK)
        .enumerate()
        .filter_map(|(k, chunk)| argmax_serial(chunk).map(|i| (k * CHUNK + i, chunk[i])))
        .collect();
    let candidates: Vec<f64> = firsts.iter().map(|&(_, v)| v).collect();
    argmax_serial(&candidates).map(|k| firsts[k].0)
}

fn argmax_serial(values: &[f64]) -> Option<usize> {
    let mut best: Option<(usize, f64)> = None;
    for (i, &v) in values.iter().enumerate() {
        match best {
            None => best = Some((i, v)),
            Some((_, b)) if b.is_nan() => break,
            Some((_, b)) => {
                if v.is_nan() || v > b {
                    best = Some((i, v));
                }
            }
        }
    }
    best.map(|(i, _)| i)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parallel_argmax_is_first_maximum() {
        let mut v: Vec<f64> = (0..1_000_000).map(|i| f64::from(i % 1000)).collect();
        assert_eq!(argmax(&v), argmax_serial(&v));
        assert_eq!(argmax(&v), Some(999));
        v[700_000] = 5000.0;
        v[900_000] = 5000.0;
        assert_eq!(argmax(&v), Some(700_000));
        v[800_000] = f64::NAN;
        assert_eq!(argmax(&v), Some(800_000));
    }

    #[test]
    fn reflect_matches_scipy_pattern() {
        // line a b c (0 1 2): ... c b a | a b c | c b a ...
        let idx: Vec<usize> = (-4..7).map(|i| reflect(i, 3)).collect();
        assert_eq!(idx, vec![2, 2, 1, 0, 0, 1, 2, 2, 1, 0, 0]);
    }

    #[test]
    fn reflect_single_value() {
        assert!((-5..5).all(|i| reflect(i, 1) == 0));
    }

    #[test]
    fn kernel_radius_and_symmetry() {
        let k = gaussian_kernel(4.0);
        assert_eq!(k.len(), 33);
        for i in 0..16 {
            assert_eq!(k[i], k[32 - i]);
        }
    }

    #[test]
    fn filter_long_kernel_on_short_line() {
        // kernel much longer than the field: reflect repeats the pattern
        let field = vec![1.0, 2.0, 3.0, 4.0];
        let out = gaussian_filter_2d(&field, 1, 4, 3.0);
        assert!(out.iter().all(|v| v.is_finite()));
        assert!(out[0] < out[3]);
    }

    #[test]
    fn filter_propagates_large_values() {
        let mut field = vec![0.0; 25];
        field[0] = 1e20;
        let out = gaussian_filter_2d(&field, 5, 5, 1.0);
        assert!(out[6] > 1e10);
    }
}
