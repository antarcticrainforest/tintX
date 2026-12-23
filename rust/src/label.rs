//! Connected-component labelling on any grid.
//!
//! A grid only has to say which cells are neighbours (see [`Topology`]);
//! the same code labels regular 2-D grids and HEALPix cells. Labels are
//! numbered `1..=n` in the order of the first cell of each object, which is
//! what `scipy.ndimage.label` does on a regular grid. `0` is background.

/// Neighbourhood of the cells of a grid.
///
/// Cells are numbered `0..len()`. Labelling visits cells in that order and
/// only needs the neighbours with a smaller number.
pub trait Topology: Sync {
    /// Number of cells.
    fn len(&self) -> usize;

    /// `true` if the grid has no cells.
    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Call `f` for every neighbour of `cell` with a smaller cell number.
    fn for_each_prior_neighbour(&self, cell: usize, f: &mut dyn FnMut(usize));
}

/// Result of a labelling: one label per cell and the number of objects.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Labels {
    /// Label of every cell, `0` for background, `1..=count` for objects.
    pub labels: Vec<u32>,
    /// Number of objects.
    pub count: u32,
}

impl Labels {
    /// Number of cells of every object, index `0` is the background.
    ///
    /// # Examples
    ///
    /// ```
    /// use tintx_core::label::Labels;
    ///
    /// let l = Labels { labels: vec![0, 1, 1, 2, 0], count: 2 };
    /// assert_eq!(l.sizes(), vec![2, 2, 1]);
    /// ```
    #[must_use]
    pub fn sizes(&self) -> Vec<usize> {
        let mut sizes = vec![0usize; self.count as usize + 1];
        for &l in &self.labels {
            sizes[l as usize] += 1;
        }
        sizes
    }

    /// Remove objects with fewer than `min_size` cells and renumber the rest.
    ///
    /// Same as `clear_small_echoes` of the Python version: an object is
    /// removed if its size is below `min_size` (sizes are compared as
    /// floating point numbers, `min_size` need not be an integer). The
    /// remaining objects keep their order.
    ///
    /// # Examples
    ///
    /// ```
    /// use tintx_core::label::Labels;
    ///
    /// let l = Labels { labels: vec![1, 0, 2, 2, 0, 3, 3, 3], count: 3 };
    /// let kept = l.without_small(2.0);
    /// assert_eq!(kept.labels, vec![0, 0, 1, 1, 0, 2, 2, 2]);
    /// assert_eq!(kept.count, 2);
    ///
    /// // fractional sizes: 2 cells are kept with min_size 2.0 but not 2.5
    /// assert_eq!(l.without_small(2.5).count, 1);
    /// ```
    #[must_use]
    pub fn without_small(&self, min_size: f64) -> Self {
        let sizes = self.sizes();
        let mut map = vec![0u32; sizes.len()];
        let mut next = 0u32;
        for (label, &size) in sizes.iter().enumerate().skip(1) {
            if (size as f64) >= min_size {
                next += 1;
                map[label] = next;
            }
        }
        Self {
            labels: self.labels.iter().map(|&l| map[l as usize]).collect(),
            count: next,
        }
    }
}

fn find(parent: &mut [u32], mut x: u32) -> u32 {
    while parent[x as usize] != x {
        let p = parent[x as usize];
        parent[x as usize] = parent[p as usize];
        x = p;
    }
    x
}

/// Label the connected objects of `mask` on `grid`.
///
/// # Examples
///
/// Two objects on a 3 x 4 regular grid with 4-connectivity (the diagonal
/// cell is a separate object):
///
/// ```
/// use tintx_core::grid::RegularGrid;
/// use tintx_core::label::label;
///
/// let grid = RegularGrid::new(3, 4);
/// let mask = [
///     true,  true,  false, false,
///     false, false, true,  false,
///     false, false, true,  true,
/// ];
/// let l = label(&grid, &mask);
/// assert_eq!(l.count, 2);
/// assert_eq!(l.labels, vec![1, 1, 0, 0, 0, 0, 2, 0, 0, 0, 2, 2]);
/// ```
///
/// A U shape gets one label although its arms meet only at the bottom:
///
/// ```
/// use tintx_core::grid::RegularGrid;
/// use tintx_core::label::label;
///
/// let grid = RegularGrid::new(2, 3);
/// let mask = [true, false, true, true, true, true];
/// assert_eq!(label(&grid, &mask).labels, vec![1, 0, 1, 1, 1, 1]);
/// ```
///
/// # Panics
///
/// Panics if `mask` does not have one value per cell or if there are more
/// than `u32::MAX - 1` objects.
#[must_use]
pub fn label(grid: &dyn Topology, mask: &[bool]) -> Labels {
    assert_eq!(mask.len(), grid.len(), "mask must have one value per cell");
    let mut provisional = vec![0u32; mask.len()];
    // parent[0] is the background
    let mut parent: Vec<u32> = vec![0];
    let mut neighbours: Vec<u32> = Vec::with_capacity(8);
    for cell in 0..mask.len() {
        if !mask[cell] {
            continue;
        }
        neighbours.clear();
        grid.for_each_prior_neighbour(cell, &mut |n| {
            let l = provisional[n];
            if l != 0 {
                neighbours.push(l);
            }
        });
        if neighbours.is_empty() {
            let new = u32::try_from(parent.len()).expect("too many objects");
            parent.push(new);
            provisional[cell] = new;
        } else {
            let mut root = find(&mut parent, neighbours[0]);
            for &n in &neighbours[1..] {
                let other = find(&mut parent, n);
                if other != root {
                    // keep the smaller root: it was created first in the scan
                    let (keep, drop) = if other < root { (other, root) } else { (root, other) };
                    parent[drop as usize] = keep;
                    root = keep;
                }
            }
            provisional[cell] = root;
        }
    }
    // final numbering by order of the first cell of each object
    let mut map = vec![0u32; parent.len()];
    let mut count = 0u32;
    for l in provisional.iter_mut() {
        if *l == 0 {
            continue;
        }
        let root = find(&mut parent, *l) as usize;
        if map[root] == 0 {
            count += 1;
            map[root] = count;
        }
        *l = map[root];
    }
    Labels { labels: provisional, count }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::grid::RegularGrid;
    use proptest::prelude::*;

    /// Flood fill reference implementation.
    fn reference(rows: usize, cols: usize, mask: &[bool]) -> Vec<u32> {
        let mut out = vec![0u32; mask.len()];
        let mut next = 0;
        for start in 0..mask.len() {
            if !mask[start] || out[start] != 0 {
                continue;
            }
            next += 1;
            let mut stack = vec![start];
            out[start] = next;
            while let Some(c) = stack.pop() {
                let (r, k) = (c / cols, c % cols);
                let mut push = |n: usize| {
                    if mask[n] && out[n] == 0 {
                        out[n] = next;
                        stack.push(n);
                    }
                };
                if r > 0 {
                    push(c - cols);
                }
                if r + 1 < rows {
                    push(c + cols);
                }
                if k > 0 {
                    push(c - 1);
                }
                if k + 1 < cols {
                    push(c + 1);
                }
            }
        }
        out
    }

    #[test]
    fn spiral_needs_many_merges() {
        let grid = RegularGrid::new(5, 5);
        #[rustfmt::skip]
        let mask = [
            true,  true,  true,  true,  true,
            false, false, false, false, true,
            true,  true,  true,  false, true,
            true,  false, false, false, true,
            true,  true,  true,  true,  true,
        ];
        let l = label(&grid, &mask);
        assert_eq!(l.count, 1);
    }

    #[test]
    fn empty_and_full() {
        let grid = RegularGrid::new(3, 3);
        assert_eq!(label(&grid, &[false; 9]).count, 0);
        assert_eq!(label(&grid, &[true; 9]).count, 1);
    }

    proptest! {
        #[test]
        fn matches_flood_fill(rows in 1usize..12, cols in 1usize..12, seed in any::<u64>()) {
            let mut state = seed | 1;
            let mask: Vec<bool> = (0..rows * cols).map(|_| {
                state ^= state << 13; state ^= state >> 7; state ^= state << 17;
                state % 3 != 0
            }).collect();
            let grid = RegularGrid::new(rows, cols);
            prop_assert_eq!(label(&grid, &mask).labels, reference(rows, cols, &mask));
        }
    }
}
