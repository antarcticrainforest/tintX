//! Data values: `f32` or `f64`.
//!
//! Fields are kept in the precision of the input data; `f32` halves the
//! memory. Statistics that the Python version computes with numpy in the
//! precision of the array (the mean of an object) are computed the same way.

use crate::numeric::pairwise_sum;
use std::ops::{Add, Div};

/// A floating point data value (`f32` or `f64`).
pub trait Sample:
    Copy + Default + Send + Sync + PartialOrd + Add<Output = Self> + Div<Output = Self> + 'static
{
    /// The value as `f64`.
    fn to_f64(self) -> f64;
    /// `n` as a value of this type.
    fn from_usize(n: usize) -> Self;
    /// `true` for NaN.
    fn is_nan(self) -> bool;
    /// `true` for NaN and infinite values: missing data (`np.ma.masked_invalid`).
    fn is_missing(self) -> bool;
}

impl Sample for f32 {
    fn to_f64(self) -> f64 {
        f64::from(self)
    }
    fn from_usize(n: usize) -> Self {
        n as f32
    }
    fn is_nan(self) -> bool {
        f32::is_nan(self)
    }
    fn is_missing(self) -> bool {
        !f32::is_finite(self)
    }
}

impl Sample for f64 {
    fn to_f64(self) -> f64 {
        self
    }
    fn from_usize(n: usize) -> Self {
        n as f64
    }
    fn is_nan(self) -> bool {
        f64::is_nan(self)
    }
    fn is_missing(self) -> bool {
        !f64::is_finite(self)
    }
}

/// Maximum and mean of the non-NaN values, like `np.nanmax` / `np.nanmean`.
///
/// The mean is summed pairwise in the precision of `T` and divided in that
/// precision, as numpy does. Returns `(NaN, NaN)` if all values are NaN.
///
/// # Examples
///
/// ```
/// use tintx_core::sample::nan_max_mean;
///
/// let (max, mean) = nan_max_mean(&[1.0_f64, f64::NAN, 3.0]);
/// assert_eq!(max, 3.0);
/// assert_eq!(mean, 2.0);
///
/// // f32: the mean is computed in f32
/// let (_, mean) = nan_max_mean(&[0.1_f32; 3]);
/// assert_eq!(mean, f64::from((0.1_f32 + 0.1 + 0.1) / 3.0));
///
/// let (max, mean) = nan_max_mean(&[f64::NAN]);
/// assert!(max.is_nan() && mean.is_nan());
/// ```
#[must_use]
pub fn nan_max_mean<T: Sample>(values: &[T]) -> (f64, f64) {
    let mut max = f64::NAN;
    let mut count = 0usize;
    let mut zeroed: Vec<T> = Vec::with_capacity(values.len());
    for &v in values {
        if v.is_nan() {
            zeroed.push(T::default());
        } else {
            count += 1;
            let f = v.to_f64();
            if max.is_nan() || f > max {
                max = f;
            }
            zeroed.push(v);
        }
    }
    if count == 0 {
        return (f64::NAN, f64::NAN);
    }
    let mean = pairwise_sum(&zeroed) / T::from_usize(count);
    (max, mean.to_f64())
}
