//! Linear sum assignment (the Hungarian problem) for rectangular matrices.
//!
//! This is a port of `scipy.optimize.linear_sum_assignment`
//! (`rectangular_lsap.cpp`, D. F. Crouse, "On implementing 2D rectangular
//! assignment algorithms", IEEE Trans. Aerosp. Electron. Syst. 52, 2016;
//! scipy is BSD-3-Clause licensed). The port keeps scipy's order of
//! operations so that ties between equally good assignments are broken in
//! the same way.

use thiserror::Error;

/// Errors of [`assign`].
#[derive(Debug, Error, PartialEq, Eq)]
pub enum AssignError {
    /// The matrix contains NaN or minus infinity.
    #[error("cost matrix contains NaN or -inf")]
    InvalidEntries,
    /// No complete assignment with finite cost exists.
    #[error("cost matrix is infeasible")]
    Infeasible,
}

#[allow(clippy::too_many_arguments)]
fn augmenting_path(
    nc: usize,
    cost: &[f64],
    u: &[f64],
    v: &[f64],
    path: &mut [usize],
    row4col: &[usize],
    shortest: &mut [f64],
    mut i: usize,
    sr: &mut [bool],
    sc: &mut [bool],
    remaining: &mut [usize],
) -> Option<(usize, f64)> {
    let mut min_val = 0.0;
    let mut num_remaining = nc;
    for (it, r) in remaining.iter_mut().enumerate() {
        *r = nc - it - 1;
    }
    sr.fill(false);
    sc.fill(false);
    shortest.fill(f64::INFINITY);
    loop {
        let mut index = usize::MAX;
        let mut lowest = f64::INFINITY;
        sr[i] = true;
        for (it, &j) in remaining.iter().enumerate().take(num_remaining) {
            let r = min_val + cost[i * nc + j] - u[i] - v[j];
            if r < shortest[j] {
                path[j] = i;
                shortest[j] = r;
            }
            // exact ties as in scipy: the free column wins
            #[allow(clippy::float_cmp)]
            if shortest[j] < lowest || (shortest[j] == lowest && row4col[j] == usize::MAX) {
                lowest = shortest[j];
                index = it;
            }
        }
        min_val = lowest;
        if min_val == f64::INFINITY {
            return None;
        }
        let j = remaining[index];
        let sink_found = row4col[j] == usize::MAX;
        if !sink_found {
            i = row4col[j];
        }
        sc[j] = true;
        num_remaining -= 1;
        remaining[index] = remaining[num_remaining];
        if sink_found {
            return Some((j, min_val));
        }
    }
}

/// Assign every row of a `rows x cols` cost matrix to a distinct column.
///
/// Returns the column of every row (`rows <= cols`), so that the sum of the
/// chosen costs is minimal. `cost` is row-major. A matrix with more rows than
/// columns is solved transposed, and then only `cols` rows get a column: the
/// others get `None`.
///
/// # Examples
///
/// ```
/// use tintx_core::lsap::assign;
///
/// // the cheapest assignment is row 0 -> column 1, row 1 -> column 0
/// let cost = [4.0, 1.0, 3.0,
///             2.0, 0.0, 5.0];
/// assert_eq!(assign(&cost, 2, 3).unwrap(), vec![Some(1), Some(0)]);
///
/// // more rows than columns: one row stays without a column
/// let cost = [1.0, 9.0, 0.0];
/// assert_eq!(assign(&cost, 3, 1).unwrap(), vec![None, None, Some(0)]);
///
/// // ties are broken like scipy
/// let cost = [1.0, 1.0, 1.0, 1.0];
/// assert_eq!(assign(&cost, 2, 2).unwrap(), vec![Some(0), Some(1)]);
/// ```
///
/// # Errors
///
/// [`AssignError::InvalidEntries`] for NaN or `-inf` entries and
/// [`AssignError::Infeasible`] if every complete assignment has an infinite
/// cost.
///
/// # Panics
///
/// Panics if `cost.len() != rows * cols`.
pub fn assign(cost: &[f64], rows: usize, cols: usize) -> Result<Vec<Option<usize>>, AssignError> {
    assert_eq!(
        cost.len(),
        rows * cols,
        "cost must have rows * cols entries"
    );
    if rows == 0 || cols == 0 {
        return Ok(vec![None; rows]);
    }
    if cost.iter().any(|c| c.is_nan() || *c == f64::NEG_INFINITY) {
        return Err(AssignError::InvalidEntries);
    }
    let transpose = cols < rows;
    let (nr, nc, matrix) = if transpose {
        let mut t = vec![0.0; rows * cols];
        for r in 0..rows {
            for c in 0..cols {
                t[c * rows + r] = cost[r * cols + c];
            }
        }
        (cols, rows, t)
    } else {
        (rows, cols, cost.to_vec())
    };
    let mut u = vec![0.0; nr];
    let mut v = vec![0.0; nc];
    let mut shortest = vec![0.0; nc];
    let mut path = vec![usize::MAX; nc];
    let mut col4row = vec![usize::MAX; nr];
    let mut row4col = vec![usize::MAX; nc];
    let mut sr = vec![false; nr];
    let mut sc = vec![false; nc];
    let mut remaining = vec![0usize; nc];
    for cur_row in 0..nr {
        let (sink, min_val) = augmenting_path(
            nc,
            &matrix,
            &u,
            &v,
            &mut path,
            &row4col,
            &mut shortest,
            cur_row,
            &mut sr,
            &mut sc,
            &mut remaining,
        )
        .ok_or(AssignError::Infeasible)?;
        u[cur_row] += min_val;
        for i in 0..nr {
            if sr[i] && i != cur_row {
                u[i] += min_val - shortest[col4row[i]];
            }
        }
        for j in 0..nc {
            if sc[j] {
                v[j] -= min_val - shortest[j];
            }
        }
        let mut j = sink;
        loop {
            let i = path[j];
            row4col[j] = i;
            std::mem::swap(&mut col4row[i], &mut j);
            if i == cur_row {
                break;
            }
        }
    }
    if transpose {
        let mut out = vec![None; rows];
        for (c, &r) in col4row.iter().enumerate() {
            out[r] = Some(c);
        }
        Ok(out)
    } else {
        Ok(col4row.into_iter().map(Some).collect())
    }
}

#[cfg(test)]
#[allow(clippy::float_cmp)] // sums of the same integers are exact
mod tests {
    use super::*;
    use proptest::prelude::*;

    fn brute_force(cost: &[f64], rows: usize, cols: usize) -> f64 {
        fn rec(cost: &[f64], rows: usize, cols: usize, r: usize, used: &mut Vec<bool>) -> f64 {
            if r == rows {
                return 0.0;
            }
            let mut best = f64::INFINITY;
            for c in 0..cols {
                if !used[c] {
                    used[c] = true;
                    best = best.min(cost[r * cols + c] + rec(cost, rows, cols, r + 1, used));
                    used[c] = false;
                }
            }
            best
        }
        rec(cost, rows, cols, 0, &mut vec![false; cols])
    }

    #[test]
    fn rejects_nan() {
        assert_eq!(assign(&[f64::NAN], 1, 1), Err(AssignError::InvalidEntries));
    }

    #[test]
    fn infeasible() {
        let inf = f64::INFINITY;
        assert_eq!(
            assign(&[inf, inf, inf, inf], 2, 2),
            Err(AssignError::Infeasible)
        );
    }

    proptest! {
        #[test]
        fn optimal(rows in 1usize..5, extra in 0usize..3, seed in any::<u64>()) {
            let cols = rows + extra;
            let mut state = seed | 1;
            let cost: Vec<f64> = (0..rows * cols).map(|_| {
                state ^= state << 13; state ^= state >> 7; state ^= state << 17;
                (state % 20) as f64
            }).collect();
            let cols_of = assign(&cost, rows, cols).unwrap();
            let total: f64 = cols_of.iter().enumerate().map(|(r, c)| cost[r * cols + c.unwrap()]).sum();
            prop_assert_eq!(total, brute_force(&cost, rows, cols));
            let mut seen: Vec<usize> = cols_of.iter().map(|c| c.unwrap()).collect();
            seen.sort_unstable();
            seen.dedup();
            prop_assert_eq!(seen.len(), rows);
        }
    }
}
