//! Merging and splitting of tracks, in the manner of TITAN.
//!
//! The matching links every object of a frame to at most one object of the
//! next frame. When two objects merge, one of them is matched and the track
//! of the other ends; when an object splits, one part continues the track
//! and the others start new tracks. These links are found from the overlap
//! of the objects of the first frame, moved by their predicted shift, with
//! the objects of the second frame:
//!
//! - **merge**: an object whose track ends covers, with at least the fraction
//!   `min_overlap` of its cells, an object of the next frame that continues
//!   another track. The ended track *merged into* that one.
//! - **split**: an object of the next frame that starts a new track has at
//!   least the fraction `min_overlap` of its cells covered by an object whose
//!   track continues. The new track *split from* that one.
//!
//! If several objects qualify, the one with the largest overlap wins (ties
//! to the smaller index).

use crate::grid::{COLS, ROWS, RegularGrid};
use rayon::prelude::*;

/// Overlap of every object of the first frame (moved by its shift) with the
/// objects of the second frame: `(object of frame 2, cells)` pairs, 0-based,
/// sorted by object.
///
/// `cells(i)` are the cells of object `i` of frame 1, `shift(i)` its shift in
/// `[rows, cols]`, `labels2` the labels of frame 2 (`0` for background).
/// Cells moved outside the grid are dropped.
///
/// # Examples
///
/// ```
/// use tintx_core::grid::RegularGrid;
/// use tintx_core::mergesplit::overlap_regular;
///
/// let grid = RegularGrid::new(1, 6);
/// // frame 1: one object in columns 0..3; frame 2: objects in 2..4 and 5
/// let labels2 = [0, 0, 1, 1, 0, 2];
/// let cells = [0u32, 1, 2];
/// let ov = overlap_regular(&grid, 1, |_| &cells[..], |_| [0.0, 2.0], &labels2);
/// assert_eq!(ov, vec![vec![(0, 2)]]); // columns 2 and 3 after the shift
/// ```
pub fn overlap_regular<'a>(
    grid: &RegularGrid,
    n1: usize,
    cells: impl Fn(usize) -> &'a [u32] + Sync,
    shift: impl Fn(usize) -> [f64; 2] + Sync,
    labels2: &[u32],
) -> Vec<Vec<(u32, u32)>> {
    let cols = grid.cols as i64;
    let shifts: Vec<[i64; 2]> = (0..n1)
        .map(|i| shift(i).map(|d| d.round() as i64))
        .collect();
    overlap(
        n1,
        cells,
        |i, c| {
            // moved off the grid: dropped, or wrapped on a periodic axis
            let r = grid.wrap(ROWS, i64::from(c) / cols + shifts[i][0])?;
            let k = grid.wrap(COLS, i64::from(c) % cols + shifts[i][1])?;
            Some(r * grid.cols + k)
        },
        labels2,
    )
}

/// Overlap of the objects of frame 1 with the objects of frame 2 when cell
/// `c` of object `i` goes to `moved(i, c)` (`None` if it leaves the grid);
/// see [`overlap_regular`].
pub fn overlap<'a>(
    n1: usize,
    cells: impl Fn(usize) -> &'a [u32] + Sync,
    moved: impl Fn(usize, u32) -> Option<usize> + Sync,
    labels2: &[u32],
) -> Vec<Vec<(u32, u32)>> {
    (0..n1)
        .into_par_iter()
        .map(|i| {
            let mut hits: Vec<u32> = cells(i)
                .iter()
                .filter_map(|&c| {
                    let l = labels2[moved(i, c)?];
                    (l != 0).then(|| l - 1)
                })
                .collect();
            count_sorted(&mut hits)
        })
        .collect()
}

/// Counts of the values of `v` as `(value, count)`, sorted by value.
pub(crate) fn count_sorted(v: &mut [u32]) -> Vec<(u32, u32)> {
    v.sort_unstable();
    let mut out: Vec<(u32, u32)> = Vec::new();
    for &x in v.iter() {
        match out.last_mut() {
            Some((y, n)) if *y == x => *n += 1,
            _ => out.push((x, 1)),
        }
    }
    out
}

/// Merge and split links of one step.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Links {
    /// For every object of frame 1 whose track ends: the object of frame 2
    /// it merged into (0-based).
    pub merged_into: Vec<Option<usize>>,
    /// For every object of frame 2 that starts a track: the object of
    /// frame 1 it split from (0-based).
    pub split_from: Vec<Option<usize>>,
}

/// Merge and split links from the overlaps (see [`overlap_regular`]).
///
/// `id2[i]` is the partner of object `i` of frame 1 in frame 2 (1-based, `0`
/// or a value above `area2.len()` for none), `area1` and `area2` are the
/// numbers of cells of the objects.
///
/// # Examples
///
/// Object 0 continues as object 0 and object 1 ends on top of it (merge);
/// object 1 of frame 2 is new and lies under object 0 (split):
///
/// ```
/// use tintx_core::mergesplit::links;
///
/// let overlap = vec![vec![(0, 8), (1, 3)], vec![(0, 4)]];
/// let l = links(&overlap, &[1, 0], &[10, 5], &[10, 4], 0.25);
/// assert_eq!(l.merged_into, vec![None, Some(0)]);
/// assert_eq!(l.split_from, vec![None, Some(0)]);
/// // a smaller overlap than 25 % of the new object is no split
/// let l = links(&overlap, &[1, 0], &[10, 5], &[10, 20], 0.25);
/// assert_eq!(l.split_from, vec![None, None]);
/// ```
#[must_use]
pub fn links(
    overlap: &[Vec<(u32, u32)>],
    id2: &[u32],
    area1: &[usize],
    area2: &[usize],
    min_overlap: f64,
) -> Links {
    let n2 = area2.len();
    let partner = |i: usize| match id2.get(i) {
        Some(&id) if id != 0 && (id as usize) <= n2 => Some(id as usize - 1),
        _ => None,
    };
    let mut continued = vec![false; n2];
    for i in 0..id2.len() {
        if let Some(j) = partner(i) {
            continued[j] = true;
        }
    }
    let better = |best: Option<(usize, u32)>, cand: usize, n: u32| match best {
        Some((b, m)) if m > n || (m == n && b < cand) => Some((b, m)),
        _ => Some((cand, n)),
    };
    let mut merged_into = vec![None; overlap.len()];
    let mut split_best: Vec<Option<(usize, u32)>> = vec![None; n2];
    for (i, ov) in overlap.iter().enumerate() {
        let matched = partner(i).is_some();
        let mut best: Option<(usize, u32)> = None;
        for &(j, n) in ov {
            let j = j as usize;
            if j >= n2 {
                continue;
            }
            if !matched && continued[j] && f64::from(n) >= min_overlap * area1[i] as f64 {
                best = better(best, j, n);
            }
            if matched && !continued[j] && f64::from(n) >= min_overlap * area2[j] as f64 {
                split_best[j] = better(split_best[j], i, n);
            }
        }
        merged_into[i] = best.map(|(j, _)| j);
    }
    Links {
        merged_into,
        split_from: split_best.into_iter().map(|b| b.map(|(i, _)| i)).collect(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn counts_are_sorted() {
        assert_eq!(
            count_sorted(&mut [3, 1, 3, 3, 0]),
            vec![(0, 1), (1, 1), (3, 3)]
        );
    }

    #[test]
    fn largest_overlap_wins() {
        // two ended objects; object 1 overlaps both continuing objects
        let overlap = vec![vec![], vec![(0, 3), (1, 6)]];
        let l = links(&overlap, &[1, 0], &[4, 10], &[5, 7], 0.2);
        // object 2 of frame 2 (index 1) is not continued: no merge into it
        assert_eq!(l.merged_into, vec![None, Some(0)]);
        let overlap = vec![vec![], vec![(0, 3), (1, 6)], vec![]];
        let l = links(&overlap, &[1, 0, 2], &[4, 10, 3], &[5, 7], 0.2);
        assert_eq!(l.merged_into, vec![None, Some(1), None]);
    }
}
