# Performance

Measured on a shared node with 2 x AMD EPYC 7742 (128 cores) while other jobs
used about a quarter of it; times vary by about 20 %. Times are for the
tracking only (data in memory), memory is the peak resident size of the
tracking above the size of the loaded data.

## Regular grids

| case | grid | steps | Python tintX | Rust, legacy | Rust, default |
|---|---|---|---|---|---|
| CPOL radar | 117 x 117 | 144 | 10.9 s | 0.6-0.8 s | 0.33 s |
| CMORPH, docs example | 357 x 825 | 48 | 107 s | 2.0-2.6 s | 1.7 s |
| CMORPH, global 8 km | 1649 x 4948 | 3 | 2754 s | 1.8 s | 0.8-1.2 s |
| CMORPH, global 8 km | 1649 x 4948 | 48 | not run | 36 s | 11-12 s |

On the global grid the Rust core in legacy mode is about 1500 times faster
than the Python code.

Memory: CPOL 4 MiB; the CMORPH example 50 MiB (legacy) and 32 MiB
(default); three global frames 780 MiB (legacy) and 530 MiB (default), mostly FFT
buffers of 65 MB each; the Python code 680 MiB. The memory figures were
measured before the last two speed-ups (parallel isolation windows, noise
floor), which do not add buffers of frame size.

The legacy and default runs give different tracks (see
[The algorithm](algorithm.md)), so their times are not for the same work.

Where the time goes on the global grid (48 frames, default mode, 11.3 s in
total): detection 2.2 s, global phase correlation 4.6 s, matching 0.9 s,
isolation test 1.9 s, writing (centroids, outlines) 1.1 s. In legacy mode
the global phase correlation takes 26 s: it smooths in space with a Gaussian
of σ = 206 cells, to give the same peaks as the old code; the default mode
smooths in the spectrum.

## HEALPix

| case | cells | steps | time | memory | tracks |
|---|---|---|---|---|---|
| CMORPH, level 10, global | 12.6 million | 48 | 8.8 s | 370 MiB | 10 042 |
| the same, read from a Zarr store on S3 | 12.6 million | 48 | 9.0 s | 1.7 GiB (whole process) | 10 042 |

Detection takes 5.1 s of it (100 ms per frame), the isolation test 0.7 s,
matching 0.3 s. The isolation test grows the regions above `iso_thresh` from
the objects, so it never visits most of the sphere.

From S3 (`ds.tint.track` on the store, chunks of 16 steps x 4^8 cells),
reading and tracking overlap: blocks of 4 steps take 9.0 s for the day
(1.7 GiB peak for the whole Python process), blocks of 8 steps 8.9 s
(2.1 GiB), 16 steps 9.6 s (2.7 GiB), 2 steps 13.4 s (1.4 GiB), and one step
at a time 20 s (1.3 GiB). The default picks 4 steps here.

## What makes it fast

- **Real FFTs and reuse.** The spectrum of a frame is computed once and used
  for both pairs it belongs to; real-to-complex transforms halve the work.
  The global phase correlation of a 1649 x 4948 frame fell from 152 ms to
  about 45 ms.
- **Buffer pool.** Touching fresh 65 MB buffers costs more than the FFT
  itself (page faults); large buffers are reused.
- **Windows instead of whole frames.** The isolation test smooths only a
  window around each candidate object, all windows in parallel (the test
  on a global frame: 170 ms with serial windows, 40 ms now).
- **Parallel labelling.** Union-find per block, merged at the block borders,
  deterministic for any number of threads.
- **Sparse matching.** On HEALPix the assignment problem is split into the
  groups of objects that compete, each solved exactly.
- **Few tasks.** At most about 32 parallel tasks per step: with 128 threads
  the overhead of more tasks was larger than the gain.

## Run the benchmarks

```console
cd rust
cargo run --release --example fft_timing -- 1649 4948
cargo run --release --example track_timing -- frames.f32 1649 4948 lat.f64 0.0727
```

`track_timing` reads raw float32 frames, the latitudes of the rows (float64)
and the longitude step in degrees.
