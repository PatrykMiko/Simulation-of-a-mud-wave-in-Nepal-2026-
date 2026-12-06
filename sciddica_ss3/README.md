# SCIDDICA-SS3 (`sciddica_ss3`)

SCIDDICA-SS3 simulates a moving mud or debris flow over terrain represented by hexagonal cells. At each time step, material can move to neighboring cells, erode soil, and lose momentum; the model records both the current deposit and the maximum thickness reached during the run. The same simulation can be run on a generated example or on terrain converted from raster data.

The air, water, and momentum defaults use the best local-search values from `results/nepal_main_1/best_parameters.json`. The complete Nepal fit is:

| Parameter                         |                  Value |
| --------------------------------- | ---------------------: |
| `pc` (hex cell side, Nepal scene) |               `45.0` m |
| `pt` (time per step)              |                `2.0` s |
| `rho`                             |               `2000.0` |
| `rho_water`                       |               `1000.0` |
| `pml`                             |                 `0.25` |
| `pwr`                             |                  `0.1` |
| `alpha_scale`                     |  `0.07245151314959081` |
| Air `adh`                         | `0.0178475243800661` m |
| Air `pf`                          | `0.1776125341200473` m |
| Air `pmt`                         | `1.2799931788014107` m |
| Air `per`                         |  `0.18443789704173827` |
| Air `ptd`                         |   `0.2134446470962193` |
| Air `ped`                         |   `0.3028335713167193` |
| Air `shift_friction`              |  `0.10535554648742948` |
| Water `adh`                       |                 `0.02` |
| Water `pf`                        |                 `0.05` |
| Water `pmt`                       |                  `2.0` |
| Water `per`                       |                 `0.05` |
| Water `ptd`                       |                  `0.5` |
| Water `ped`                       |                  `0.3` |
| Water `shift_friction`            |                 `0.05` |

For other scenes, `pc` is read from the input metadata. The fitted Nepal run also scales the initial release by `release_scale = 1.0620676931207154`; this is a run setting, not a `ModelParameters` field.

That trial scored `0.7348` and reached the 50,000-step limit without meeting the stability condition; the maximum-thickness example uses the same limit.

## Model overview

- The terrain is a hexagonal grid. Every cell stores terrain height, moving material thickness, erodible soil, and flow momentum.
- The model updates all cells synchronously. Each step represents `pt` seconds (default `2`).
- Flow moves between neighboring cells under gravity and momentum, can erode soil, and behaves differently in air and water.
- Simulation output includes the final deposit and the maximum thickness reached in every cell.

## Package layout

- `sciddica_ss3/`: `cli.py`, `automaton.py` (`SciddicaSS3`), `state.py` (`ModelParameters`, `MediumParameters`, `FlowState`), `flow.py`, `shift.py`, `geometry.py`, `constants.py`, `scenario.py` (`make_albano_like`, `jaccard_fitness`), `visualize.py` (`run_headless`, `animate`, `plot_summary`), `optimize.py`, `dtypes.py`.
- `ravaflow_tools/`: raster checks and conversion to SS3 hex inputs (`to_ss3.py`, `hexgrid.py`, etc.).
- Optional native backend: `sciddica_ss3_cpp` built from `cpp/` via root `CMakeLists.txt` (used when available/requested).

## CPU backends and precision

`SciddicaSS3(..., use_cpp=True)` requires a freshly built native extension
(ABI 4). An explicitly requested unavailable backend raises `ImportError`.
Without an acceleration request, Python is used. `use_numba=True` selects
Numba for shifting; `False` genuinely executes Python, including scalar helpers.
C++ takes precedence when both accelerators are requested.

`use_float32=False` is the simulator default. With `True`, all persistent
state fields remain float32 after each step. Python geometry helpers still
use double intermediates; native float32 arithmetic can differ, particularly
where opposing momenta cancel. Diagnostic volume reductions use float64.
Float32 is an efficiency option, not a guarantee of float64-equivalent runout.

`cpp_threads=None` leaves the calling thread's OpenMP setting unchanged for
standalone models. Positive values override it for the native step and restore
it afterward. Calibration defaults to **one native thread per trial**: use
`n_jobs` / `--n-jobs` for parallel Optuna trials, and `--cpp-threads` only to
explicitly override the per-trial allocation. Scratch buffers are thread-local.
An OpenMP-free build executes serially.

The native functions require matching float32 or float64, C-contiguous arrays;
mutable arrays must be writable and disjoint. Masks must be bool or uint8.
The Python constructor copies input state into owned arrays. Rebuild the
extension after source changes; old copied `.so` files are not upgraded automatically.

CUDA is not implemented in this checkout. CMake `SCIDDICA_BUILD_CUDA=AUTO`
skips it when sources are absent; `ON` fails with an explanatory error.
There are no supported `backend="cuda"`, `dtype=`, or `device=` constructor options.

## Installation


- **Python**: `>=3.13` (see root `pyproject.toml`).
- **Core dependencies** (declared in `pyproject.toml`): `numpy`, `matplotlib`, `scipy`, `pyyaml`, `rasterio`, `tqdm`, `numba`, `optuna`, plus build tools (`pybind11`, `cmake`, `scikit-build-core`). `requirements.txt` is a minimal subset and may not cover all features (e.g. Numba/Optuna/build extras).
- From repository root (editable install recommended):
  ```bash
  python -m venv .venv
  source .venv/bin/activate
  pip install -e .
  ```

## Data inputs

### Converted SS3 scene (directory or `.npz`)
`cli.py` loads:
- `<source>/ss3_arrays.npz` (if `source` is a directory) or the provided `.npz`.
- `<dir>/ss3_meta.json` if present for `cellsize` (hex side `pc`, default `12.0`) and `water_level` (default `None`).

Expected arrays in `ss3_arrays.npz`:
- `altitude` — terrain altitude on hex grid (walls or explicit zero-elevation outlets outside terrain)
- `thickness` — initial debris/release thickness
- `soil_depth` — erodible soil depth
- `domain` (bool): valid terrain; `outlet` (bool): absorbing exterior cells
- `reference` and `evaluation_mask` (bool): observed positive extent and known evaluation area; required for calibration

All arrays share shape `(H, W)` on the hex grid.

### Synthetic scenario
If no `source` is given, the CLI builds an Albano-like synthetic case via `make_albano_like(n, ...)` (default `--n 80`).

## Converting Ravaflow-style rasters (`ravaflow_tools.to_ss3`)

Converts rasters (`elevation`, `release_height`, optional `entrainment_height`, `reference_extent`) to hex-sampled SS3 inputs.

```bash
python -m ravaflow_tools.to_ss3 <data_dir> --out <out_dir> \
  [--water-level N] [--volume V] [--cellsize C] [--epsg EPSG] \
  [--pc P] [--fill-value F] [--boundary closed|open] [--outlet-west-of E] [--write-rasters]
```

Notes:
- Validates inputs with `ravaflow_tools.check_inputs`; exits on failure.
- Resamples to hex cell centres (`pc` defaults to `0.62 * raster cellsize` if omitted). Hex area = `1.5*sqrt(3)*pc^2`.
- Rejects ambiguous zero elevations in unknown reference areas unless the fill value is explicitly specified; use `--fill-value 0` for Nepal v2.
- Treats `--fill-value` and raster nodata in elevation as no-data/walls; warns if converted volume differs notably from source.
- Boundaries are closed by default. Open boundaries require an explicit `--outlet-west-of E` projected easting; only adjacent exterior cells within that gate drain material. For Nepal v2 use `--fill-value 0 --boundary open --outlet-west-of 300000`; valley sides stay closed.
- Writes `<out_dir>/ss3_arrays.npz` (`altitude`, `thickness`, `soil_depth`, `domain`, `outlet`, optional `reference`/`evaluation_mask`) and `<out_dir>/ss3_meta.json` (`cellsize`/`pc`, `source_cellsize`, `hex`, `water_level`, grid metadata, `source_dir`).
- `--write-rasters` is accepted but hex arrays are not written as regular rasters.

## CLI usage

Entry points:
- `mud [source] [options]`
- `sciddica-ss3 [source] [options]`
- `python -m sciddica_ss3.cli [source] [options]`

`source` is an optional path to a converted `.npz` or directory containing `ss3_arrays.npz`.

### Key options and defaults

| Option                          |                                        Default | Description                                                                                                             |
| ------------------------------- | ---------------------------------------------: | ----------------------------------------------------------------------------------------------------------------------- |
| `source`                        |                                       *(none)* | Converted SS3 `.npz` or directory; omit for synthetic scenario                                                          |
| `--n INT`                       |                                           `80` | Synthetic grid size (`n x n`) when no `source`                                                                          |
| `--steps INT`                   |                                          `300` | Steps for `--headless`, `--summary`, `--height-map-out`, and mask-only runs                                             |
| `--report-every INT`            |                                           `50` | Headless progress report interval                                                                                       |
| `--headless`                    |                                            off | Run without GUI; periodic text reports                                                                                  |
| `--save FILE`                   |                                       *(none)* | Save animation (e.g. `.gif`; other formats may use available writers/ffmpeg)                                            |
| `--summary FILE.png`            |                                       *(none)* | Run `--steps`, track max thickness, save two-panel summary figure                                                       |
| `--height-map-out FILE.npz`     |                                       *(none)* | Run `--steps` and save maximum/final thickness, terrain, and grid metadata                                              |
| `--inspect-height-map FILE.npz` |                                       *(none)* | Open only the maximum-thickness map; click a hex to read its exact maximum                                              |
| `--mask-out FILE`               |                                       *(none)* | Save final mask where `thickness > 0.1` (`.npy` or `.tif/.tiff`)                                                        |
| `--alpha-scale FLOAT`           |                          `0.07245151314959081` | Momentum/fictitious-slope scaling (`0` disables correction)                                                             |
| `--release-scale F`             |                                       *(none)* | Multiply initial debris thickness by `F`; local Nepal best: `1.0620676931` (mutually exclusive with `--release-volume`) |
| `--release-volume M3`           |                                       *(none)* | Rescale initial release to target volume in m³ (hex cell area)                                                          |
| `--observed-impact FILE`        |                                       *(none)* | Observed impact mask path (parsed; used in plotting/analysis contexts)                                                  |
| `--impact-threshold FLOAT`      |                                         `0.05` | Impact thickness threshold (parsed/config value)                                                                        |
| `--use-float32`                 |                                            off | Use float32 persistent state                                                                                            |
| `--use-numba`                   |                                            off | Request Numba shift kernels (also `SCIDDICA_USE_NUMBA` env)                                                             |
| `--use-cpp`                     |                                            off | Request CPU C++ backend (also `SCIDDICA_USE_CPP`; requires `sciddica_ss3_cpp`)                                          |
| `--optimize`                    |                                            off | Run Optuna optimization workflow instead of normal simulation                                                           |
| `--optimize-steps INT`          |                                       *(auto)* | Steps per trial (default: run to stability)                                                                             |
| `--optimize-max-steps INT`      |                                        `50000` | Hard cap; reaching it does not imply convergence                                                                        |
| `--study-name NAME`             |                   `sciddica_ss3_nepal_peak_v3` | New or compatible Optuna study                                                                                          |
| `--storage URL`                 | `journal://sciddica_ss3_nepal_peak_v3.journal` | Optuna storage                                                                                                          |
| `--output-dir DIR`              |                         `best_results_peak_v3` | Calibration comparison maps                                                                                             |
| `--check-every INT`             |                                          `100` | Early-stopping/log interval during optimization                                                                         |
| `--trials INT`                  |                                          `200` | Number of Optuna trials                                                                                                 |
| `--n-jobs INT`                  |                                            `1` | Parallel Optuna trials                                                                                                  |
| `--cpp-threads INT`             |   standalone: OpenMP default; calibration: `1` | Native threads per trial                                                                                                |
| `--data-dir PATH`               |                                       *(none)* | Override converted scene directory for optimization                                                                     |

Behavior notes:
- `--headless`, `--save`, `--summary`, or `--mask-out` selects a non-interactive matplotlib backend (`Agg`).
- Default mode (no `--headless/--save/--summary`) opens an animation window.
- `--height-map-out` tracks the maximum thickness and writes a compressed `.npz`; combine it with `--summary` to save both data and an image.
- `--inspect-height-map` opens a saved `.npz` without running the simulation and displays only the maximum mud-thickness map. Click a cell to read its coordinates, terrain elevation, maximum mud thickness, and maximum surface elevation. Values come from the simulation grid, not the resampled display image.
- Interactive inspection requires a graphical desktop session.
- If only `--mask-out` is provided, the model runs for `--steps` without GUI/text reports and then saves the mask.
- `--release-scale` and `--release-volume` cannot be combined.
- `--optimize` runs `sciddica_ss3.optimize.optimize_nepal(...)` and prints best params/value, then exits.

### Examples

```bash
# Synthetic interactive run
python -m sciddica_ss3.cli --n 80

# Headless run on converted data
python -m sciddica_ss3.cli data/nepal_ss3 --headless --steps 300 --report-every 50

# Save animation / summary / impact mask
python -m sciddica_ss3.cli data/nepal_ss3 --save run.gif --steps 500
python -m sciddica_ss3.cli data/nepal_ss3 --summary summary.png --steps 300
python -m sciddica_ss3.cli data/nepal_ss3 --mask-out mask.npy --steps 300

# For faster runs, float32 and the C++ backend are recommended. Build the native extension first.
# Nepal local-search fit: maximum thickness map (plus final deposit), all 50,000 steps
python -m sciddica_ss3.cli data/nepal_ss3/copernicus \
  --release-scale 1.0620676931 --summary results/nepal_main_1/max_thickness.png \
  --height-map-out results/nepal_main_1/heights_50000.npz \
  --steps 50000 --use-float32 --use-cpp --n-cores 4

# Open only the maximum-thickness map and click a cell to inspect its exact value
python -m sciddica_ss3.cli \
  --inspect-height-map results/nepal_main_1/heights_50000.npz

# Nepal local-search fit: animated preview (500 steps)
python -m sciddica_ss3.cli data/nepal_ss3/copernicus \
  --release-scale 1.0620676931 --save results/nepal_main_1/simulation.gif \
  --steps 500 --use-float32 --use-cpp

# Scale release before simulation
python -m sciddica_ss3.cli data/nepal_ss3 --release-volume 2000000 --headless --steps 300
python -m sciddica_ss3.cli data/nepal_ss3 --release-scale 1.5 --headless --steps 300

# Acceleration flags / console script
sciddica-ss3 data/nepal_ss3 --headless --steps 300 --use-numba
mud --optimize --data-dir data/nepal_ss3 --trials 20 --n-jobs 4
```

## Outputs

- **Console (headless/optimize)**: periodic simulation reports or best optimization result.
- **Animation** (`--save`): rendered animation file (format depends on path/writer support).
- **Summary figure** (`--summary`): PNG with terrain/initial and max-thickness overview (`plot_summary`).
- **Height-map data** (`--height-map-out`): compressed `.npz` with terrain, maximum thickness, final thickness, domain mask, and coordinate metadata; inspect it with `--inspect-height-map`.
- **Impact mask** (`--mask-out`): boolean mask saved as `.npy` (default) or `.tif/.tiff` (via Pillow), using `thickness > 0.1`.

## Workflow notes

1. (Optional) Inspect/generate source rasters with `ravaflow_tools` utilities (e.g. `ravaflow_tools.check_inputs`, `ravaflow_tools.synthetic`).
2. Convert rasters to hex SS3 inputs with `python -m ravaflow_tools.to_ss3 ... --out <scene_dir>`.
3. Run simulation via CLI on `<scene_dir>` (headless, animation, summary, or mask export).
4. For Nepal-scene parameter search, use `--optimize` (and related flags); ensure required dependencies/data are available.

## Tests and scripts

- Automated tests: `tests/test_ss3_*.py` (run with `pytest` from repo root if environment is set up).
- Helper scripts in `scripts/` (e.g. `run_params.py`, `perf_check.py`) may assist local experiments/performance checks.

## Correctness, calibration, and performance

Use `python -m pytest -q` after building the extension. Native regression tests
must run with the rebuilt module, not be silently skipped. The suite covers
buffer safety, real backend dispatch, dtype retention, cropped/full-grid parity,
impact accumulation, threaded trials, and numerical failure reporting.

Optimization records `FloatingPointError` as a failed trial and continues.
Programming/configuration errors propagate. Failed trials are never assigned
an artificial zero IoU. Plotting of new best trials is serialized; the
simulation itself remains concurrent. Existing study databases are not migrated;
old scores and new corrected float32 runs should be compared carefully.

The accumulated impact mask records post-step `thickness > 0.05` on every path.
It is distinct from CLI final masks (`> 0.1`), maximum-thickness rasters, and the
calibration objective (`max_thickness >= 0.1`, including the initial state,
scored only inside `evaluation_mask`). See [the calibration contract](../docs/ss3_implementation.md#calibration-and-boundaries-v2)
for conversion, convergence diagnostics, and study compatibility.

Run calibration on the locally available scene, for example:

```bash
python -m sciddica_ss3.optimize --data-dir data/nepal_ss3/copernicus \
  --use-cpp --use-float32 --n-jobs 4 --cpp-threads 1 --max-steps 50000
python -m scripts.benchmark_ss3 --dtype float32 --jobs 4
```

Benchmark defaults are four frozen configurations (default plus seeds 1–3),
300 steps, five repetitions, and one C++ thread per worker. It writes no study
or result images, and reports JSON timing, process peak RSS, configuration,
module path, and numerical summaries. See `../docs/ss3_implementation.md`.

The ABI 4 shift solver also limits acceleration/drag integration to the actual
travel distance when a shift reaches the cell limit. Rebuild with `pip install -e .`.
Comparison maps show final deposits and cumulative affected area side by side;
a cumulative footprint is not the distribution of mud remaining at the end.
See [the numerical correction](../docs/ss3_implementation.md#capped-travel-energy-correction-native-abi-4)
for the controlled replay and limitations.

## Preparing data and running Optuna

Run these commands from the repository root in a Python ≥3.13 environment.
Build the current native extension first (`python -m pip install -e .`); this
model requires native ABI 4.

### Convert the Nepal rasters

```bash
python -m ravaflow_tools.to_ss3 data/nepal/derived/v2/copernicus \
  --out data/nepal_ss3/copernicus --pc 45 --fill-value 0 \
  --boundary open --outlet-west-of 300000 --volume 140e6
```

Here `--pc` is the hexagon **side length** in metres, not centre spacing
(the latter is `sqrt(3) * pc`). `--fill-value 0` identifies missing DEM values
in these Nepal inputs; do not apply it blindly to terrain with valid zero elevations.
The western easting gate permits drainage only through exterior cells adjacent
to terrain at the valley exit. Interior missing cells remain closed. For no
outflow use `--boundary closed` and omit `--outlet-west-of`.
`--volume` checks the raster release volume; it does **not** rescale it.
Hex resampling can change the resulting volume slightly.

The output directory contains `ss3_arrays.npz` and `ss3_meta.json`, including
terrain, release, soil, domain, evaluation and outlet masks. The observed flood
polygon stays an independent calibration target, not a wall. Use a different
output directory when comparing grids (e.g. 45 versus 60); preserve the source
rasters. Changing grid size requires fresh calibration.

### Start or resume calibration

```bash
python -m sciddica_ss3.optimize \
  --data-dir data/nepal_ss3/copernicus \
  --use-cpp --use-float32 --trials 300 \
  --n-jobs 4 --n-cores 1 --max-steps 50000 \
  --startup-trials 30 --check-every 500 \
  --study-name nepal_main_1 \
  --storage journal://results/nepal_main_1/study.journal \
  --output-dir results/nepal_main_1
```

This is a command to run yourself; preparing the tool does not launch training.
The first 40 finished trials provide random exploration before multivariate
TPE models parameter interactions. Parallel runs use `constant_liar` to account
for trials already running. A seed helps reproducibility, but parallel completion
order still affects suggestions. The 200-trial default is a starting budget,
not a guarantee of an optimal fit. Repeating the same command adds another 200
trials to the study. Journal storage is the default for local parallel work;
SQLite URLs are supported only with `--n-jobs 1`.

To refine a saved result, pass its `best_parameters.json` as the local-search
center. Use a new study name and a separate output directory so the original
study and artifacts remain intact:

```bash
python -m sciddica_ss3.optimize \
  --data-dir data/nepal_ss3/copernicus \
  --local-search-from results/nepal_main_1/best_parameters.json \
  --neighborhood-fraction 0.1 \
  --trials 100 --n-jobs 1 \
  --study-name nepal_main_1_local \
  --storage journal://results/nepal_main_1/study.journal \
  --output-dir results/nepal_main_1_local
```

The fraction is the half-width around each center parameter, relative to that
parameter's full search range (0.1 means ±10% of the original range, clipped
to its valid limits). The saved center is queued as the first trial; subsequent
trials search the local bounds. The input file must come from the same
converted scene. Local-search bounds and center are recorded in the calibration
contract, so a resumed study must use the same search settings.

`--n-jobs` is the number of simultaneous trials. `--n-cores` (alias
`--cpp-threads`) is the number of native threads **per trial**, not a total CPU
budget. Thus `--n-jobs 4 --n-cores 1` requests roughly four simulation threads;
`--n-jobs 4 --n-cores 4` requests sixteen. Start with 2–4 jobs and one native
thread each, increasing jobs only while CPU and RAM permit. Memory grows with
concurrent trials. For one simulation, more native threads can help, but measure
it; do not set both options to the machine's full core count. These options do
not pin threads to particular cores. Set `OPENBLAS_NUM_THREADS=1` when needed to
avoid additional BLAS threading.

The default simulation cap is **50,000 steps** (100,000 simulated seconds at the
fixed 2-second timestep). Convergence is checked every 300 steps. Early stopping
requires five consecutive stable intervals in mass, thickness, cumulative extent,
energy and escaped volume, plus low mean kinetic head. Adjust with
`--check-every`, `--stable-window` and `--stable-tolerance`; `--no-early-stop`
uses the whole budget. `--steps N` explicitly limits each trial to N steps,
still bounded by `--max-steps`.

A higher cap allows a simulation more time to settle; it does not itself make
Optuna converge or guarantee a better fit. Trials reaching the cap are scored
but marked `termination_reason=max_steps`, `converged=false`. Inspect these flags
and energy histories before accepting a fit. The objective maximizes cumulative
area IoU (thickness ≥0.1 m at any time, including release) on known reference
cells. It penalizes false positives but does not fit energy directly.

| Parameter                      | Search range |
| ------------------------------ | ------------ |
| `adh`                          | 0.015–0.025  |
| `pf`                           | 0–0.5        |
| `pmt`                          | 0–5          |
| `per`                          | 0–0.2        |
| `ptd`                          | 0.1–0.7      |
| `ped`                          | 0–0.5        |
| `shift_friction`               | 0.02–0.3     |
| `release_scale`                | 0.5–2        |
| `alpha_scale`                  | 0–2          |
| `pml`, `pwr` (wet scenes only) | 0–0.5, 0–1   |

Only the lower bound of `alpha_scale` was broadened: the controlled 600-step
probe improved IoU from 0.184 to 0.326 when it changed from about 0.539 to 0.25.
That supports exploring below 0.5, but does not establish a converged optimum.
Other ranges remain unchanged. `pc` comes from the dataset; timestep and density
remain fixed. Dry scenes do not waste trials on inactive water parameters.

The study records a fingerprint of input arrays, backend, precision and stopping
settings. Use a **new study name** when these change; incompatible or historical
studies are rejected rather than mixing incomparable scores. Reusing a study
resumes observations, not the exact sampler random-generator state.

Press Ctrl-C once to stop active trials at their next simulation step. Partial
trials are pruned, never scored. On normal completion or graceful interruption,
`best_parameters.json` exports the best completed trial's full model parameters,
release scale, diagnostics and calibration contract. New-best PNGs compare final
deposits with the cumulative affected area. Inspect precision, recall, false
positive area and termination status alongside IoU. A forced process kill cannot
perform this export and may leave running trials in storage.

The general CLI also supports `--optimize`, with `--optimize-max-steps` and
`--optimize-steps` instead of the dedicated tool's `--max-steps` and `--steps`.
Use `--data-dir` for a converted scene and explicitly pass `--use-cpp --use-float32` to match the example above.
