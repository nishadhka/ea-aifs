# What a WRF forecast computes, why it costs what it costs, and what changes on a GPU

Written 2026-11-25 to go with `PLAN.md`, `era5-6km/` and `nairobi/`.
Measured numbers come from the ArWen repository (`PERF-SURVEY.md`, `docs/public/HARDWARE.md`,
`docs/public/MULTIGPU.md`, `docs/public/DETERMINISM.md`, the obs-battery speed anchors) and from
`gpuwm check` runs on our configurations. Figures marked as estimates are scaled and have not been run on this machine.

---

## 1. The equations: what is solved in every grid cell

WRF-ARW solves the **fully compressible, non-hydrostatic Euler equations** of a moist atmosphere, in flux form, on a
**terrain-following hybrid mass coordinate** (eta: it follows the ground near the surface and becomes pressure-like aloft).
In every grid cell the model carries, as **prognostic variables**:

| Variable | Meaning |
|---|---|
| u, v | horizontal wind |
| w | vertical wind |
| theta | potential temperature |
| phi' | geopotential perturbation (gives height and pressure) |
| mu | dry-air mass in the column (one value per column) |
| qv, qc, qr, qi, qs, qg | water vapour, cloud water, rain, ice, snow, graupel mixing ratios |
| Nr, Ni, ... | number concentrations for double-moment microphysics (Morrison, Thompson) |

The grid is an **Arakawa C grid**. Theta and moisture sit at cell centres, u on the x faces, v on the y faces,
and w and phi on the top and bottom faces. That is why the output has "staggered" dimensions.

For each variable the model evaluates **tendencies**: how fast it is changing because of

* **advection**: transport by the wind (5th-order horizontal and 3rd-order vertical upwind-biased differences in our configs; each needs neighbours up to 3 cells away);
* **pressure gradient, buoyancy, Coriolis, curvature**;
* **diffusion and damping**: Smagorinsky turbulence (`km_opt = 4`), 6th-order filter, the upper damping layer;
* **physics** (below).

and then steps every value forward in time.

### Time stepping: one model step is several passes over the whole grid

* **3rd-order Runge-Kutta** (3 stages per step) for the slow terms: advection, Coriolis, diffusion, physics tendencies.
* **Acoustic substeps** inside the RK stages for sound waves, which are fast. With `time_step_sound = 4` that is
  1 + 2 + 4 = **7 acoustic substeps per model step** (ArWen's profiler shows exactly 3 RK-stage passes and 7 acoustic passes per step).
* The time step is limited by the **CFL condition**: in one step, information must not travel more than about one cell.
  gpuwm uses 2.5 s per km of grid spacing in the tropics (half the usual 5-6 s/km, because tropical convection made a 12 km run unstable at 60 s).
  So: 12 km means 30 s, 6 km 15 s, 3 km 7.5 s, 750 m 1.875 s.

### Physics: column by column

The physics schemes treat each **vertical column independently** (1-D). That makes them very parallel:

| Scheme (our configs) | How often | Work per call |
|---|---|---|
| Microphysics (Morrison or Thompson): cloud, rain and ice processes, sedimentation | every step | heavy: the single largest kernel family in ArWen's profile |
| Boundary layer (YSU or MYNN) and surface layer | every step (`bldt = 0`) | moderate |
| Land surface (Noah or RUC): soil heat and water, 4 layers | every step | light |
| Cumulus (Kain-Fritsch), 12 and 6 km only | every 5 min | moderate |
| Radiation (RTE-RRTMGP longwave + shortwave) | every 12 min | **very heavy per call**: many spectral bands per column |

Because radiation and cumulus run on a wall-clock interval, halving the time step does **not** double their cost. That is
why halving the step from 60 s to 30 s at 12 km measured only +22 % wall time.

---

## 2. Why cost scales so steeply with resolution

**Cost is proportional to the number of cell-steps:**

```
cell-steps = (nx x ny x nz) x (forecast length / dt)
```

* Halving dx gives 4x more columns (x and y), **and** dt must halve (CFL), so 2x more steps. **About 8x the cost** for the same area and time
  (`cost ~ dx^-3`).
* More levels (nz) cost linearly: 56 instead of 49 levels is +14 %.
* A nest at ratio r takes r small steps for each parent step, and every one of its cells pays the full cost.

Our runs as cell-steps (10-day forecasts unless noted):

| Run | Cells | Steps | Cell-steps | Compared with 12 km |
|---|---|---|---|---|
| 12 km East Africa | 5.86 M | 28,800 | 1.7 x 10^11 | 1x |
| 6 km East Africa | 23.2 M | 57,600 | 1.3 x 10^12 | 7.9x |
| 3 km East Africa | 92.2 M | 115,200 | 1.1 x 10^13 | 63x |
| 750 m Greater Nairobi, 126 km box, **per simulated day** | 1.38 M | 46,080 | 6.4 x 10^10 | about 0.4x of the whole 10-day 12 km run, **per day** |
| 750 m, 426 km box, per simulated day | 15.8 M | 46,080 | 7.3 x 10^11 | 4.3x, per day |

Each cell-step costs about **15-40 ns on an RTX 5090** (measured: a 2.45 M-cell full-physics trace at 37.5 ms per step; the 3 km
CONUS run receipt at 39 ns), and an estimated 100-145 ns on this machine's RTX 5000 Ada. On CPU WRF it is about
**3.5-8 microseconds per core**. The total cost of any run is simply cell-steps x cost per cell-step.

### Memory: why the GPU caps the grid size

Every cell holds about **0.8 KiB** in GPU memory (measured slope; about 200 single-precision values: the state at
several time levels, tendencies, physics carriers, scratch arrays), plus about 3 GiB that does not depend on the grid.
That gives **about 27 M cells** at most on this 30 GiB card (12 km East Africa is 5.9 M; 6 km is 23 M; 3 km is 92 M, which does not fit).
Spectral nudging adds its analysis fields on top: 9.4 GiB at 6 km.
On a cluster, memory grows with the number of nodes, so grid size is limited by money, not by one card.

---

## 3. The Fortran way: a CPU cluster with MPI

```
   612 x 772 grid split into patches, one per MPI rank (core)
   +------+------+------+------+
   | r0   | r1   | r2   | r3   |   each rank:  DO j / DO k / DO i  loops over its own patch (Fortran, SIMD-vectorised)
   +------+------+------+------+   after each RK stage and acoustic substep:
   | r4   | r5   | r6   | r7   |   exchange a halo (3-5 cells wide) with its neighbours over MPI
   +------+------+------+------+   (WRF does dozens of halo exchanges per model step)
   |  ... 256 ranks on 4 nodes |
   +---------------------------+
```

* **Domain decomposition:** the grid is cut into rectangular patches, one per core. On 256 cores the 6 km grid gives
  patches of about 38 x 48 columns. Each core runs the original Fortran loops over its patch. The compiler vectorises the
  innermost loop with SIMD (AVX-512: 16 single-precision values at a time).
* **Halo exchange:** advection and diffusion need neighbour values, so after every RK stage and acoustic substep each core
  sends its edge cells to its neighbours. Within a node that is shared memory; between nodes it goes over the
  network (InfiniBand or Ethernet).
* **Scaling limit:** as patches shrink, the halo (fixed width) becomes a larger share of the work, and communication latency
  dominates. Beyond some core count, adding cores no longer speeds the run up. A cluster buys speed by
  splitting the same work across more cores, and pays for it in communication.
* **Cost per cell-step per core:** about 3.5-8 microseconds (the repository's WRF 4.6.1 timing, and published benchmarks).

---

## 4. The GPU way: ArWen / WOOF

ArWen is a port of WRF-ARW: the **same equations, the same staggered grid, the same RK3 and acoustic scheme, the same physics
schemes and call intervals**. Nothing about the numerics or the number of cell-steps changes. What changes is **how
the cell updates are executed**:

```
   whole 612 x 772 x 49 grid resident in GPU memory (one "patch", no halo exchange on one card)
   each model step = about 1,200 CUDA kernel launches (measured), for example:
     advection flux kernel   -> one GPU thread per (i,j,k) cell, millions of threads at once
     acoustic substep kernel -> threads over columns, 7 times per step
     microphysics kernel     -> one thread per column (columns are independent)
     radiation kernel        -> every 12 min, threads over columns x spectral bands
   the CPU (Python + CuPy) only queues kernels; the data never leaves the GPU between steps
```

| | Fortran WRF on a CPU cluster | ArWen on a GPU |
|---|---|---|
| Who does the cell updates | 100s-1000s of CPU cores, each looping over its own patch | 1 GPU: about 10,000-20,000 lanes, with many more threads queued to hide memory latency |
| Grid layout | Cut into patches, one per core | **Whole grid in one memory** (on a single card) |
| Neighbour data | MPI halo exchanges, dozens per step, over the network | Read directly from GPU memory: no exchange |
| Memory bandwidth (the main limit for stencil codes) | about 100-460 GB/s per CPU socket | 576 GB/s (RTX 5000 Ada) to 1.8 TB/s (RTX 5090) on one card |
| Control | Each rank runs the whole time loop | The CPU queues about 1,200 kernels per step; measured, about 20 % of step time is host-side gaps |
| Precision | WRF default 4-byte reals | Single precision as well. Some routines use double precision, which matters for Apple GPUs (section 6) |
| Bit-identical with WRF? | It is WRF | Not in the default "fast" mode (different operation order, fused multiply-add, compiler). A "strict" mode matched stock WRF 4.8.0 in every stored value on two 1-hour 3 km test cases. Even CUDA 12 and CUDA 13 builds give slightly different forecasts |
| Grid size limit | Total cluster memory | **One card's memory** (about 27 M cells on 30 GiB), unless split across cards |
| Several devices | MPI ranks across nodes | `[devices]`: the grid is cut into slabs on several GPUs in **one machine**, with halo exchange between them, as MPI does |

Where the GPU time goes, measured on an RTX 5090 (2.45 M cells, full physics, 37.5 ms per step):

| Part | Share |
|---|---|
| GPU kernels | 77 % |
| GPU copies | 2 % |
| Host gaps (Python queuing, synchronisation) | 20 % |
| Largest kernels | Morrison sedimentation 14 %, Smagorinsky scalar flux 7 %, acoustic w/phi update 6 %, Smagorinsky w diffusion 6 % |

**In short:** the physics and the arithmetic per grid cell are WRF's. The GPU version replaces "many cores, each
looping over a patch and swapping halos over a network" with "one device updating the whole grid with millions
of threads, out of fast on-card memory". That is why one card can do the work of about 35-100 CPU cores
(RTX 5000 Ada, estimated) or about 130-380 (RTX 5090). The price is the one-card memory limit, which is
what keeps 3 km over the whole region, and nudged 6 km, off this machine.

---

## 5. Putting numbers on one run (6 km East Africa, 10 days)

| | Value |
|---|---|
| Cells | 612 x 772 x 49 = 23.2 M |
| Steps | 864,000 s / 15 s = 57,600 (each = 3 RK stages + 7 acoustic substeps; radiation every 48 steps, cumulus every 20) |
| Cell-steps | 1.33 x 10^12 |
| CPU WRF | about 2,000 core-hours (at 5.5 microseconds per cell-step per core); about 9 h on 256 cores |
| RTX 5000 Ada (ArWen) | about 38 h (estimate, 31-46) |
| RTX PRO 6000 / RTX 5090 | about 15 h (estimate) |
| GPU memory | 23.0 GiB (`gpuwm check`) |

---

## 6. Apple Mac M3 (16 GB): feasibility

**ArWen cannot run on a Mac today, and a port would be a major project.**

1. **The engine is NVIDIA-only.** About 470,000 lines of CUDA in 533 kernel files, compiled at run time through CuPy and NVRTC.
   The only other backend is an experimental AMD one on Linux. That port was manageable because AMD's HIP is nearly
   source-compatible with CUDA; Apple's Metal is a different language and runtime.
2. **No CPU forecast path** exists ("There is no CPU forecast step", README), and the packaged native tools (preprocessor,
   decoders) are built for Linux and Windows only. Only the third-party renderer ships macOS builds.
3. **Apple GPUs have no 64-bit floating point.** Metal shaders do not support `double` at all. 262 of the 533 kernel files use
   `double` (about 23,000 occurrences). Each use must be rewritten in single precision, re-verified, or emulated at
   roughly 10-20x the cost. This is the real blocker.
4. The array runtime (CuPy) and the FFT library used by spectral nudging would also need Metal replacements.

**If a port existed**, a 16 GB machine is a base M3: an 8-10-core GPU, about 3.5-4 TFLOPS single precision, about 100 GB/s of
memory bandwidth shared with the CPU, and macOS lets the GPU use only about 10-11 GB of the 16 GB. Compared with the
RTX 5000 Ada (about 65 TFLOPS, 576 GB/s), expect at least 6x slower, since stencil codes are bandwidth-bound,
and realistically 10-20x with double-precision emulation and a first-generation port:

| Run | Memory (gpuwm) | Fits 16 GB? | RTX 5000 Ada | M3, if ported (estimate) |
|---|---|---|---|---|
| 12 km East Africa, 10 days | 8.4 GiB | only just, little left for macOS | about 7 h | about 2-6 days |
| 6 km East Africa, 10 days | 23 GiB | no | about 38 h | not possible |
| 12/3/0.75 km Greater Nairobi, 48 h | 12.4 GiB | no | about 10 h | not possible |
| Small 3 km domain, about 300 x 300 | about 6-7 GiB | yes | about 1-2 h per simulated day | about 10-40 h per simulated day |

**What works on a Mac M3:**

* **Stock Fortran WRF on the CPU.** It builds on Apple Silicon with gfortran and OpenMPI. 12 km East Africa for 10 days is about
  260 core-hours at the 30 s step. On 4 performance plus 4 efficiency cores (limited by 100 GB/s of bandwidth) that is very roughly
  2-4 days. That is the same order as a hypothetical Metal port, with no porting work.
* **The Mac as a client** of the Linux GPU machine: run forecasts on the RTX 5000 Ada, and read the Icechunk or Zarr output from the Mac with
  xarray (over SSH or a mounted share). This is the practical setup for the training set and the Nairobi runs.
