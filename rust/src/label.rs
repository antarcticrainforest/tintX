//! Connected-component labelling on any grid.
//!
//! A grid only has to say which cells are neighbours (see [`Topology`]);
//! the same code labels regular 2-D grids and `HEALPix` cells. Labels are
//! numbered `1..=n` in the order of the first cell of each object, which is
//! what `scipy.ndimage.label` does on a regular grid. `0` is background.

use rayon::prelude::*;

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
        let sizes: Vec<f64> = self.sizes().iter().map(|&s| s as f64).collect();
        self.keep(&sizes, min_size)
    }

    /// Remove objects whose summed cell weight is below `min_size`.
    ///
    /// `weight(cell)` is the size of a cell, for example its area in square
    /// kilometres; objects are renumbered as in
    /// [`without_small`](Self::without_small).
    ///
    /// # Examples
    ///
    /// ```
    /// use tintx_core::label::Labels;
    ///
    /// // cells of the second row are 4 km², of the first row 1 km²
    /// let l = Labels { labels: vec![1, 1, 0, 2, 0, 0, 0, 2], count: 2 };
    /// let area = |cell: usize| if cell < 4 { 1.0 } else { 4.0 };
    /// assert_eq!(l.without_small_by(area, 3.0).labels, vec![0, 0, 0, 1, 0, 0, 0, 1]);
    /// ```
    #[must_use]
    pub fn without_small_by(&self, weight: impl Fn(usize) -> f64 + Sync, min_size: f64) -> Self {
        let n_obj = self.count as usize + 1;
        // partial sums per block, added in block order: the same result for
        // any number of threads
        let partial: Vec<Vec<(u32, f64)>> = self
            .labels
            .par_chunks(BLOCK)
            .enumerate()
            .map(|(k, part)| {
                let mut sums: Vec<(u32, f64)> = Vec::new();
                let mut index: std::collections::HashMap<u32, usize> =
                    std::collections::HashMap::new();
                // labels come in runs along the rows: skip the lookup within a run
                let (mut last, mut last_slot) = (0u32, 0usize);
                for (i, &l) in part.iter().enumerate() {
                    if l == 0 {
                        continue;
                    }
                    if l != last {
                        last = l;
                        last_slot = *index.entry(l).or_insert_with(|| {
                            sums.push((l, 0.0));
                            sums.len() - 1
                        });
                    }
                    sums[last_slot].1 += weight(k * BLOCK + i);
                }
                sums
            })
            .collect();
        let mut sizes = vec![0.0; n_obj];
        for (l, v) in partial.into_iter().flatten() {
            sizes[l as usize] += v;
        }
        self.keep(&sizes, min_size)
    }

    fn keep(&self, sizes: &[f64], min_size: f64) -> Self {
        let mut map = vec![0u32; sizes.len()];
        let mut next = 0u32;
        for (label, &size) in sizes.iter().enumerate().skip(1) {
            if size >= min_size {
                next += 1;
                map[label] = next;
            }
        }
        Self {
            labels: self
                .labels
                .par_iter()
                .with_min_len(BLOCK)
                .map(|&l| map[l as usize])
                .collect(),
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
    if mask.len() < 4 * BLOCK {
        label_serial(grid, mask)
    } else {
        label_parallel(grid, mask)
    }
}

/// Cells per block of the parallel labelling and of the size sums. A
/// constant, so results never depend on the number of threads.
const BLOCK: usize = 1 << 16;

/// Marks background cells in the parallel labelling.
const NONE: u32 = u32::MAX;

/// Root of `x` in a parent array indexed by global cell number, where the
/// block `part` starts at cell `start` (all of `x`'s chain lies in it).
fn find_local(part: &mut [u32], start: usize, mut x: u32) -> u32 {
    loop {
        let p = part[x as usize - start];
        if p == x {
            return x;
        }
        let gp = part[p as usize - start];
        part[x as usize - start] = gp;
        x = p;
    }
}

/// Labelling in blocks of cells, in parallel. Same result as
/// [`label_serial`].
fn label_parallel(grid: &dyn Topology, mask: &[bool]) -> Labels {
    let n = mask.len();
    assert!(u32::try_from(n).is_ok_and(|v| v < NONE), "too many cells");
    // 1. union-find inside every block; parent values are cell numbers and
    //    the smaller cell is the root (the first cell of the object)
    let mut parent = vec![NONE; n];
    let cross: Vec<Vec<(u32, u32)>> = parent
        .par_chunks_mut(BLOCK)
        .enumerate()
        .map(|(k, part)| {
            let start = k * BLOCK;
            let mut edges = Vec::new();
            for i in 0..part.len() {
                let cell = start + i;
                if !mask[cell] {
                    continue;
                }
                part[i] = cell as u32;
                grid.for_each_prior_neighbour(cell, &mut |nb| {
                    if !mask[nb] {
                        return;
                    }
                    if nb >= start {
                        let a = find_local(part, start, cell as u32);
                        let b = find_local(part, start, nb as u32);
                        if a != b {
                            let (keep, drop) = if a < b { (a, b) } else { (b, a) };
                            part[drop as usize - start] = keep;
                        }
                    } else {
                        edges.push((cell as u32, nb as u32));
                    }
                });
            }
            edges
        })
        .collect();
    // 2. links across blocks (few): serial union on the whole array
    for &(a, b) in cross.iter().flatten() {
        let ra = find_local(&mut parent, 0, a);
        let rb = find_local(&mut parent, 0, b);
        if ra != rb {
            let (keep, drop) = if ra < rb { (ra, rb) } else { (rb, ra) };
            parent[drop as usize] = keep;
        }
    }
    // 3. root of every cell (read only, in parallel)
    let mut labels: Vec<u32> = (0..n)
        .into_par_iter()
        .with_min_len(BLOCK)
        .map(|c| {
            let mut x = parent[c];
            if x == NONE {
                return NONE;
            }
            while parent[x as usize] != x {
                x = parent[x as usize];
            }
            x
        })
        .collect();
    // 4. number the roots in cell order: count per block, prefix sum
    let firsts: Vec<u32> = labels
        .par_chunks(BLOCK)
        .enumerate()
        .map(|(k, part)| {
            let start = k * BLOCK;
            part.iter()
                .enumerate()
                .filter(|&(i, &r)| r as usize == start + i)
                .count() as u32
        })
        .collect();
    let mut offset = 0u32;
    let offsets: Vec<u32> = firsts
        .iter()
        .map(|&f| {
            let o = offset;
            offset += f;
            o
        })
        .collect();
    let count = offset;
    // the parent array now holds the number of every root
    parent
        .par_chunks_mut(BLOCK)
        .zip(labels.par_chunks(BLOCK))
        .enumerate()
        .for_each(|(k, (numbers, roots))| {
            let start = k * BLOCK;
            let mut next = offsets[k];
            for (i, &r) in roots.iter().enumerate() {
                if r as usize == start + i {
                    next += 1;
                    numbers[i] = next;
                }
            }
        });
    labels.par_iter_mut().with_min_len(BLOCK).for_each(|l| {
        *l = if *l == NONE { 0 } else { parent[*l as usize] };
    });
    Labels { labels, count }
}

/// Serial labelling (small grids and the reference for the parallel one).
fn label_serial(grid: &dyn Topology, mask: &[bool]) -> Labels {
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
                    let (keep, drop) = if other < root {
                        (other, root)
                    } else {
                        (root, other)
                    };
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
    for l in &mut provisional {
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
    Labels {
        labels: provisional,
        count,
    }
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

    fn random_mask(n: usize, seed: u64, keep: u64) -> Vec<bool> {
        let mut state = seed | 1;
        (0..n)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                state % 10 < keep
            })
            .collect()
    }

    #[test]
    fn parallel_equals_serial() {
        // sizes that do not divide the block size, sparse to dense masks
        for (rows, cols) in [(700, 401), (1031, 517), (300, 2000)] {
            let grid = RegularGrid::new(rows, cols);
            for (seed, keep) in [(1, 3), (7, 5), (11, 6), (13, 9)] {
                let mask = random_mask(rows * cols, seed, keep);
                assert_eq!(
                    label_parallel(&grid, &mask),
                    label_serial(&grid, &mask),
                    "{rows}x{cols} {keep}"
                );
            }
        }
    }

    #[test]
    fn parallel_joins_objects_across_blocks() {
        // a snake through all rows: one object spanning every block
        let (rows, cols) = (2000, 300);
        let grid = RegularGrid::new(rows, cols);
        let mut mask = vec![false; rows * cols];
        for r in 0..rows {
            if r % 2 == 0 {
                mask[r * cols..(r + 1) * cols].fill(true);
            } else {
                mask[r * cols + if r % 4 == 1 { cols - 1 } else { 0 }] = true;
            }
        }
        let l = label_parallel(&grid, &mask);
        assert_eq!(l.count, 1);
        assert_eq!(l, label_serial(&grid, &mask));
    }

    #[test]
    fn weighted_sizes_match_counts() {
        let (rows, cols) = (700, 401);
        let grid = RegularGrid::new(rows, cols);
        let l = label(&grid, &random_mask(rows * cols, 3, 5));
        assert_eq!(l.without_small_by(|_| 1.0, 7.0), l.without_small(7.0));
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
