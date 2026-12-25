//! Outlines of objects on a regular grid as polygons.
//!
//! The outline follows the cell edges. Coordinates are cell corners:
//! `x = col`, `y = row`, so cell `(row, col)` covers `[col, col + 1] x
//! [row, row + 1]`. Apply the grid transform (origin and spacing) to get map
//! coordinates. The polygon covers the same area as the polygon that
//! `rasterio.features.shapes` returns for the object.

use crate::grid::RegularGrid;
use std::collections::HashMap;

/// Outline of one object: an exterior ring and its holes.
///
/// Rings are closed (the first point is repeated at the end) and contain
/// only the corners where the outline changes direction.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Outline {
    /// Exterior ring as `[x, y]` corner coordinates.
    pub exterior: Vec<[u32; 2]>,
    /// Holes, same format as the exterior.
    pub holes: Vec<Vec<[u32; 2]>>,
}

/// Directions in screen order (y grows downwards): east, south, west, north.
const STEP: [[i64; 2]; 4] = [[1, 0], [0, 1], [-1, 0], [0, -1]];

/// Outlines of the object made of `cells` on `grid`.
///
/// `inside(cell)` tells if a cell belongs to the object; it is only called
/// for cells of the grid.
///
/// A 4-connected object has one outline; an object made of several
/// separate parts gets one outline per part.
///
/// # Examples
///
/// A 2 x 2 square with the top-right cell missing (an L shape):
///
/// ```
/// use tintx_core::grid::RegularGrid;
/// use tintx_core::polygon::outlines;
///
/// let grid = RegularGrid::new(2, 2);
/// let cells = [0u32, 2, 3];
/// let inside = |c: usize| cells.contains(&(c as u32));
/// let shapes = outlines(&cells, &grid, inside);
/// assert_eq!(shapes.len(), 1);
/// assert_eq!(
///     shapes[0].exterior,
///     vec![[0, 0], [1, 0], [1, 1], [2, 1], [2, 2], [0, 2], [0, 0]]
/// );
/// assert!(shapes[0].holes.is_empty());
/// ```
///
/// A ring of eight cells around an empty centre has a hole:
///
/// ```
/// use tintx_core::grid::RegularGrid;
/// use tintx_core::polygon::outlines;
///
/// let cells = [0u32, 1, 2, 3, 5, 6, 7, 8];
/// let shapes = outlines(&cells, &RegularGrid::new(3, 3), |c| cells.contains(&(c as u32)));
/// assert_eq!(shapes.len(), 1);
/// assert_eq!(shapes[0].holes.len(), 1);
/// assert_eq!(shapes[0].holes[0].len(), 5); // a closed square
/// ```
///
/// # Panics
///
/// Panics if a cell index is outside the grid.
#[must_use]
pub fn outlines(cells: &[u32], grid: &RegularGrid, inside: impl Fn(usize) -> bool) -> Vec<Outline> {
    if grid.is_periodic() {
        return outlines_unwrapped(cells, grid);
    }
    let (rows, cols) = (grid.rows, grid.cols);
    let width = cols as u64 + 1;
    let key = |x: i64, y: i64| y as u64 * width + x as u64;
    // outgoing edges per corner: (direction, used)
    let mut edges: HashMap<u64, Vec<(usize, bool)>> = HashMap::with_capacity(cells.len() * 2);
    let mut add =
        |x: i64, y: i64, dir: usize| edges.entry(key(x, y)).or_default().push((dir, false));
    for &cell in cells {
        let cell = cell as usize;
        let (r, c) = ((cell / cols) as i64, (cell % cols) as i64);
        let top = r == 0 || !inside(cell - cols);
        let left = c == 0 || !inside(cell - 1);
        let right = c as usize + 1 == cols || !inside(cell + 1);
        let bottom = r as usize + 1 == rows || !inside(cell + cols);
        if top {
            add(c, r, 0);
        }
        if right {
            add(c + 1, r, 1);
        }
        if bottom {
            add(c + 1, r + 1, 2);
        }
        if left {
            add(c, r + 1, 3);
        }
    }
    let mut rings: Vec<(Vec<[u32; 2]>, i64)> = Vec::new();
    let mut starts: Vec<u64> = edges.keys().copied().collect();
    starts.sort_unstable();
    for start in starts {
        while let Some(first_dir) = edges
            .get_mut(&start)
            .and_then(|out| out.iter_mut().find(|e| !e.1))
            .map(|e| {
                e.1 = true;
                e.0
            })
        {
            let (sx, sy) = ((start % width) as i64, (start / width) as i64);
            let mut ring = vec![[sx as u32, sy as u32]];
            let (mut x, mut y, mut dir) = (sx, sy, first_dir);
            let mut area2 = 0i64;
            loop {
                let (nx, ny) = (x + STEP[dir][0], y + STEP[dir][1]);
                area2 += x * ny - nx * y;
                x = nx;
                y = ny;
                if (x, y) == (sx, sy) {
                    break;
                }
                // prefer the left turn (connect the object through a corner it
                // touches itself at), then straight, then right: gives valid
                // polygons (holes may touch the shell in one point)
                let out = edges.get_mut(&key(x, y)).expect("outline is closed");
                let slot = [(dir + 3) % 4, dir, (dir + 1) % 4]
                    .into_iter()
                    .find_map(|d| out.iter().position(|e| !e.1 && e.0 == d))
                    .expect("outline is closed");
                out[slot].1 = true;
                let next = out[slot].0;
                if next != dir {
                    ring.push([x as u32, y as u32]);
                }
                dir = next;
            }
            // drop the start point if the ring goes straight through it
            if dir == first_dir && ring.len() > 1 {
                ring.remove(0);
            }
            let first = ring[0];
            ring.push(first);
            rings.push((ring, area2));
        }
    }
    let (exteriors, holes): (Vec<_>, Vec<_>) = rings.into_iter().partition(|(_, a)| *a > 0);
    let mut result: Vec<Outline> = exteriors
        .into_iter()
        .map(|(exterior, _)| Outline {
            exterior,
            holes: Vec::new(),
        })
        .collect();
    for (hole, _) in holes {
        let target = if result.len() == 1 {
            0
        } else {
            result
                .iter()
                .position(|o| contains(&o.exterior, hole[0], hole[1]))
                .unwrap_or(0)
        };
        result[target].holes.push(hole);
    }
    result
}

/// Outlines on a grid with periodic axes: the object is unwrapped across
/// the edges first (see [`RegularGrid::unwrap_thresholds`]), so an object
/// on the edge is one polygon whose corners go beyond the last column or
/// row (up to twice the axis length).
fn outlines_unwrapped(cells: &[u32], grid: &RegularGrid) -> Vec<Outline> {
    if cells.is_empty() {
        return Vec::new();
    }
    let t = grid.unwrap_thresholds(cells);
    let pos: Vec<(usize, usize)> = cells
        .iter()
        .map(|&c| grid.unwrapped(c as usize, t))
        .collect();
    let r0 = pos.iter().map(|p| p.0).min().expect("not empty");
    let r1 = pos.iter().map(|p| p.0).max().expect("not empty");
    let c0 = pos.iter().map(|p| p.1).min().expect("not empty");
    let c1 = pos.iter().map(|p| p.1).max().expect("not empty");
    let local = RegularGrid::new(r1 - r0 + 1, c1 - c0 + 1);
    let mut mask = vec![false; local.rows * local.cols];
    let mut local_cells: Vec<u32> = pos
        .iter()
        .map(|&(r, c)| local.cell(r - r0, c - c0) as u32)
        .collect();
    local_cells.sort_unstable();
    for &c in &local_cells {
        mask[c as usize] = true;
    }
    let shift = |p: [u32; 2]| [p[0] + c0 as u32, p[1] + r0 as u32];
    outlines(&local_cells, &local, |c| mask[c])
        .into_iter()
        .map(|o| Outline {
            exterior: o.exterior.into_iter().map(shift).collect(),
            holes: o
                .holes
                .into_iter()
                .map(|h| h.into_iter().map(shift).collect())
                .collect(),
        })
        .collect()
}

/// Even-odd test: is the midpoint of the segment `a`-`b` inside `ring`?
fn contains(ring: &[[u32; 2]], a: [u32; 2], b: [u32; 2]) -> bool {
    let px = f64::from(a[0] + b[0]) / 2.0 + 0.25;
    let py = f64::from(a[1] + b[1]) / 2.0 + 0.25;
    let mut inside = false;
    for w in ring.windows(2) {
        let (x1, y1) = (f64::from(w[0][0]), f64::from(w[0][1]));
        let (x2, y2) = (f64::from(w[1][0]), f64::from(w[1][1]));
        if (y1 > py) != (y2 > py) && px < x1 + (py - y1) * (x2 - x1) / (y2 - y1) {
            inside = !inside;
        }
    }
    inside
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn object_on_a_periodic_edge_is_one_polygon() {
        // columns 3 and 0 of a 2 x 4 grid, periodic in x: one 1 x 2 block
        // from x = 3 to x = 5 (beyond the last column)
        let grid = RegularGrid::new(2, 4).with_periodic(false, true);
        let shapes = outlines(&[0, 3], &grid, |c| c == 0 || c == 3);
        assert_eq!(shapes.len(), 1);
        assert_eq!(
            shapes[0].exterior,
            vec![[3, 0], [5, 0], [5, 1], [3, 1], [3, 0]]
        );
        // without periodicity: two cells, two polygons
        assert_eq!(
            outlines(&[0, 3], &RegularGrid::new(2, 4), |c| c == 0 || c == 3).len(),
            2
        );
    }

    #[test]
    fn single_cell() {
        let shapes = outlines(&[0], &RegularGrid::new(1, 1), |c| c == 0);
        assert_eq!(
            shapes[0].exterior,
            vec![[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]]
        );
    }

    #[test]
    fn diagonal_touch_inside_object_keeps_one_exterior() {
        // a 4-connected object whose outline touches itself at a corner:
        // . X X
        // X . X
        // X X X   (cell 3 touches cell 1 only at a corner)
        let cells = [1u32, 2, 3, 5, 6, 7, 8];
        let shapes = outlines(&cells, &RegularGrid::new(3, 3), |c| {
            cells.contains(&(c as u32))
        });
        assert_eq!(shapes.len(), 1);
        // total area: exterior minus holes = 7 cells
        let area = |r: &[[u32; 2]]| {
            r.windows(2)
                .map(|w| {
                    i64::from(w[0][0]) * i64::from(w[1][1])
                        - i64::from(w[1][0]) * i64::from(w[0][1])
                })
                .sum::<i64>()
                .abs()
                / 2
        };
        let holes: i64 = shapes[0].holes.iter().map(|h| area(h)).sum();
        assert_eq!(area(&shapes[0].exterior) - holes, 7);
    }
}
