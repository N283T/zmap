# zmap

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25595778.svg)](https://doi.org/10.5281/zenodo.25595778)

Pure-Zig (`0.17.1`) cryo-EM / electron density map-to-model validation and 6-DOF rigid-body fitting tool, built directly on [`zbiokit-commons`](https://github.com/N283T/zbiokit-commons) (`io/grid.zig`, `io/pdb.zig`, `io/cif_parser.zig`, `io/compress.zig`, `spatial.zig`, `simd.zig`, and `thread.zig`).

## Features

- **MRC2014 / CCP4 Map Engine (`src/map.zig`)**
  - Transparent loading of `.mrc`, `.map`, `.ccp4`, and compressed `.gz` / `.zst` / `.lz4` volumes via `zbiokit_commons.io.{compress, grid}`.
  - Exact MRC2014 coordinate ↔ voxel transform handling `MAPC/MAPR/MAPS` axis permutation, `ORIGIN`, `NXSTART/NYSTART/NZSTART`, `CELLA / MX,MY,MZ`, and non-orthogonal cell angles (`alpha, beta, gamma`).
  - Trilinear interpolation (with exact analytical spatial gradient) and prefiltered cubic B-spline interpolation (Unser, Aldroubi, & Eden 1993).
  - Exact map statistics (min, max, mean, population std, exact percentiles `p01`–`p999` via 3-way Dutch National Flag quickselect — immune to `O(N²)` stalls on duplicate-heavy masked maps).
  - Sub-volume cropping (preserving world coordinates), spherical masking, separable 3D Gaussian smoothing, and MRC2014 float32 writer.
- **Simulated Density & Real-Space Correlation (`src/scattering.zig`, `src/rscc.zig`)**
  - Multi-threaded density synthesis (`parallelForRange` over disjoint Z/section slices).
  - Single-Gaussian (`single`, Chimera `molmap` convention `sigma = R / (π√2)`) and 5-Gaussian electron scattering factors (`electron5`, International Tables for Crystallography Vol. C 2011 Table 4.3.2.2 / Peng et al. 1996, matching CCP4 `atomsf_electron.lib` / cctbx / gemmi).
  - Standard cryo-EM / crystallographic correlation metrics (Afonine et al., *Acta Cryst. D* 2018): `CC_mask`, `CC_box`, `CC_volume`, `CC_peaks`, plus per-residue and per-chain RSCC.
- **Pintilie Q-score (`src/qscore.zig`)**
  - Radial shells `r = 0.0, 0.1, …, 2.0 Å` with deterministic Fibonacci-sphere sampling and exact Voronoi neighbor exclusion (`||p − a_j|| < r`) accelerated by `zbiokit_commons.spatial.Grid` (Lean 4 proven cell rule, `reach = 2 * max_rad`) and 4-wide SIMD squared-distance batches (`zbiokit_commons.simd`).
  - Multi-threaded per-atom execution (bit-deterministic across thread counts), reporting global, backbone, sidechain, per-residue, and per-atom Q-scores.
- **6-DOF Rigid-Body Map Fitting (`src/fit.zig`)**
  - Multi-scale coarse-to-fine Gaussian pyramid (`σ = 2.5, 1.0, 0.0 Å`) with analytical-gradient ascent + Nelder-Mead simplex polish, followed by an **unbiased map-model Pearson correlation polish stage** to eliminate Gaussian-overlap centroid bias.
  - Optional `--global --samples N` uniform `SO(3)` (Shoemaker quaternion) + translation pre-search.
  - Writes fitted `.cif` or `.pdb` and reports before/after mean atom density, `CC_mask`, and Q-score.

## Build & Test

Mandatory check order (Zig 0.17.1):

```bash
zig fmt --check src/ build.zig
zig build test --summary all
zig build -Dtarget=x86_64-linux-gnu
zig build -Doptimize=ReleaseFast
```

## CLI Usage

```bash
# Map header, effective origin, bounds, and exact percentiles
zmap info map.mrc.gz [--origin-mode auto|origin|nstart|both] [--json]

# Global & per-residue RSCC (single Gaussian or Peng 1996 5-Gaussian electron factors)
zmap rscc --map map.mrc.gz --model model.cif.gz --res 3.4 --scattering electron5 [--per-residue] [--out-tsv rscc.tsv] [--json]

# Pintilie Q-score (per-atom & per-residue, trilinear or cubic B-spline)
zmap qscore --map map.mrc.gz --model model.cif.gz [--points 32] [--interp trilinear|cubic] [--per-residue] [--per-atom] [--out-tsv qscore.tsv] [--json]

# 6-DOF rigid-body fitting (local coarse-to-fine or optional global search)
zmap fit --map map.mrc.gz --model perturbed.pdb --out fitted.cif --res 3.4 [--global --samples 512] [--json]

# Synthesize a simulated MRC2014 density map on a template grid
zmap synth --map template.mrc --model model.cif --res 3.0 --out sim.mrc
```

## Oracle Verification (`scripts/verify_zmap_oracle.py`)

Verified independently against **NumPy**, **SciPy** (`cKDTree`, `map_coordinates`), and **`mrcfile`** on macOS ARM64 (Apple M5 Ultra, Zig 0.17.1, `ReleaseFast`):

```bash
uv run --python 3.12 --with numpy --with scipy --with mrcfile python3 scripts/verify_zmap_oracle.py
```

### Synthetic & Transform Parity

| Test | Metric | `zmap` | Oracle (`mrcfile`/NumPy/SciPy) | `|diff|` / Error |
|---|---|---:|---:|---:|
| Permuted `MAPC/MAPR/MAPS=(2,3,1)` (YZX) + `NSTART` + anisotropic voxel | Map mean | exact | exact | `1.48e-07` |
| Permuted YZX noisy map (`res=3.0 Å`, `mask=2.5 Å`) | `CC_mask` (`single`) | `0.999675` | `0.999675` | `2.02e-07` |
| Permuted YZX noisy map (`res=3.0 Å`, `mask=2.5 Å`) | `CC_mask` (`electron5`) | `0.980923` | `0.980923` | `3.39e-07` |
| Permuted YZX noisy map (14 atoms, 32 pts/shell) | Q-score (max atom diff) | `0.918936` | `0.918936` | `6.65e-07` |
| Single Gaussian atom (`σ = 0.6 Å`, `0.5 Å` grid) | Q-score (trilinear / cubic) | `0.997619` / `0.999977` | — | — |
| Single Gaussian atom (`σ = 0.6 Å`, `0.5 Å` grid) | `CC_mask` | `1.000000` | `1.000000` | `< 1e-06` |
| 6-DOF rigid-body recovery (`3.0 Å + 25°` perturbation) | Heavy-atom RMSD | `3.3053 → 0.00327 Å` | target `< 0.05 Å` | `CC_mask: -0.0981 → 1.0000` |

### Real Cryo-EM EMDB + PDB Results & Timings

Models loaded directly from a local PDB mmCIF mirror (`$PDB_MMCIF_ROOT`); maps cached in `~/.cache/zmap/`. All `zmap` timings are **end-to-end wall times including `.map.gz` and `.cif.gz` decompression**.

| Entry | Res | Grid (voxels) | Voxel (Å) | Heavy atoms | `zmap info` | `zmap rscc` (`electron5`) | `zmap qscore` (32 pts) | Q-score oracle `max\|diff\|` (200 atoms) | Est. Python Q-score |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **EMD-3061** + `5A63` (γ-secretase) | 3.4 Å | `180³` (5.83M) | `1.400` | 10,003 | `413 ms` | `191 ms` (`CC_mask=0.7335`, `CC_box=0.6149`, `CC_vol=0.7369`, `CC_peaks=0.5480`) | `181 ms` (`Q=0.5477`, bb=`0.5627`, sc=`0.5334`) | `5.00e-07` | ~`4,186 ms` (**23×**) |
| **EMD-8194** + `5K12` (GDH) | 1.8 Å | `234³` (12.8M) | `0.637` | 14,856 | `813 ms` | `519 ms` (`CC_mask=0.6723`, `CC_box=0.6183`, `CC_vol=0.6722`, `CC_peaks=0.5702`) | `384 ms` (`Q=0.7062`, bb=`0.7313`, sc=`0.6757`) | `4.93e-07` | ~`6,066 ms` (**16×**) |

Real-map rigid-body recovery (**EMD-3061** + `5A63` perturbed by `2.5, -1.5, 1.0 Å` + `15°`):
- Initial RMSD `9.398 Å` → fitted RMSD **`0.0850 Å`** vs deposited `5A63`
- `CC_mask`: `0.0230` → **`0.6809`** | `Q-score`: `-0.0174` → **`0.5472`**
- Total wall time (including `.map.gz` decompression, before/after RSCC & Q-score, and PDB output): **`338 ms`**

## Limitations & Caveats

- **Scattering & map scaling**: `zmap rscc` supports neutral-atom single-Gaussian and 5-Gaussian (Peng 1996 / ITC Vol. C Table 4.3.2.2) electron scattering factors in real space without Fourier resolution truncation, CTF/envelope modeling, or sharpening/B-factor optimization. Absolute density levels depend on `--res` and `--use-b`; Pearson correlation removes global affine scale differences, not frequency-dependent amplitude falloff.
- **Q-score sampling details**: Like Pintilie et al. (*Nature Methods* 2020), `zmap` evaluates radial shells `0.0, 0.1, …, 2.0 Å` with `σ_ref = 0.6 Å` and excludes points closer to neighboring heavy atoms. It uses a deterministic Fibonacci sphere (`--points 32` by default) rather than `mapq`'s exact 8-point shell selection heuristic; individual atom values can vary slightly with `--points` and interpolation mode (`trilinear` vs `cubic`).
- **MRC2014 origin convention**: `--origin-mode auto` follows the MRC2014 / UCSF Chimera convention (prefer `ORIGIN` when non-zero; otherwise derive from `NXSTART/NYSTART/NZSTART` mapped through `MAPC/MAPR/MAPS`). Legacy maps that expect both fields summed require `--origin-mode both`.
- **Rigid-body fitting scope**: Local fitting uses a 3-level Gaussian pyramid (`σ = 2.5, 1.0, 0.0 Å`) plus correlation polish; on very large rotations (> 45°), large empty boxes, or symmetric oligomers, pass `--global --samples N` (and note the default objective is single-Gaussian correlation polish).
- **Dataset licensing & storage**: Large density maps (`.mrc`, `.map`, `.gz`) and structures (`.cif`, `.pdb`) are gitignored and never committed.
