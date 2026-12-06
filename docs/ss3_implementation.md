# SS3 implementation and validation

## Behavioral contract

The Python equations and stage ordering are the reference. The implementation
retains erosion, inertial outflows, first-phase inflow/surface reconstruction,
residual outflows, and final composition. Boundary masks, calibration scoring,
and convergence checks have explicit changes described below. Parameters are
not retuned by the numerical shift correction.

Scientific reference: Avolio, Di Gregorio, Lupiano, and Mazzanti (2013),
[SCIDDICA-SS3: a new version of cellular automata model for simulating fast moving landslides](https://doi.org/10.1007/s11227-013-0948-1).
The earlier [S3-hex paper](https://doi.org/10.5194/nhess-3-545-2003) describes a
predecessor; it is not interchangeable with SS3's momentum treatment. This
maintenance work verifies implementation equivalence, not scientific validation
against the complete paper or observations. Existing speed/barycentre caps,
active-region rules, and minimum-thickness cleanup remain model-specific choices.

## Correctness changes

- Native entry points reject unsafe dimensions, layouts, mixed precision,
  non-byte masks, read-only outputs, and overlapping mutable buffers. Direct
  callers must provide contiguous arrays; in-place casts are forbidden.
- Python shifting genuinely runs without JIT when requested. C++ and Numba
  requests fail explicitly when unavailable. Native ABI is now 4; rebuild old extensions before running.
- Active-cell eligibility and operation-specific epsilons match Python.
- Float32 state no longer silently becomes float64 after a Python step.
  Python geometric helpers still use doubles, so native float32 intermediates
  can produce differences. In the three-step regression fixture the largest
  momentum-field relative norm difference was approximately 9e-5; individual
  cancelling residuals have larger relative error. Float64 retains the existing
  one-step (1e-9) and 30-step (rtol 1e-7, atol 1e-8) test tolerances.
- Impact accumulation now runs after every successful public step, including
  full-grid steps. Cropped steps preserve the full-domain boundary-mask cache.
- Expected numerical failures become Optuna FAIL trials; unexpected exceptions
  propagate. Metadata records the effective release scale. A study with no
  successful trials no longer crashes the progress callback.

## Calibration and boundaries (v2)

Calibration now scores the maximum thickness **including the initial state**,
`h_max >= 0.1 m`, inside an explicit `evaluation_mask`. The objective, helper
`iou_for_params`, checkpoint IoU, and the cumulative panel of best-trial maps share this definition.
Unknown reference values (negative, nodata, non-finite) do not count as negatives.
The older post-step impact mask (`> 0.05`) and CLI final-deposit mask (`> 0.1`)
remain separate diagnostics, not the calibration objective.

Converted arrays include `domain` (valid terrain), `evaluation_mask` (known
reference on terrain), and `outlet` (absorbing cells outside terrain). The model
uses the masks in both Python and C++ paths. Cells outside terrain and outlets
are closed. Material entering an outlet is removed after each synchronous step;
`escaped_volume` reports this volume separately from water-entry `mass_lost`.
Outlet soil is zero. Minimum-thickness cleanup can still discard small volumes.
The transition equations within terrain are unchanged.

The converter defaults to closed boundaries for backward compatibility. For the
Nepal v2 contract, select the documented open cliff boundary explicitly:

```bash
python -m ravaflow_tools.to_ss3 data/nepal/derived/v2/copernicus \
  --out data/nepal_ss3/copernicus --pc 45 --fill-value 0 --boundary open --outlet-west-of 300000 --volume 140e6
```

Only exterior no-data **inside the explicit outlet gate and adjacent to valid
terrain** becomes an absorbing outlet. For this Nepal dataset the downstream
cut is at UTM easting 300,000 m; `--outlet-west-of 300000` selects that end.
Lateral/upstream boundaries and interior DEM holes are closed. Open conversion
without a finite gate, or a gate that does not touch terrain, is rejected.
Use `--boundary closed` (the default, without a gate) to disable all outflow.
The easting is dataset-specific and must be checked when changing the domain.
If zero elevations overlap unknown reference cells, conversion requires an
explicit fill value rather than silently treating that exterior as terrain.
For Nepal v2 this is `--fill-value 0`.

Nearest valid terrain fills missing elevations **before** interpolation to avoid
artificial ramps. Outlet cells have zero elevation; other excluded cells are
walls. The original all-exterior-open implementation was incorrect for this
valley: an instrumented replay found all first-300-step discharge at lateral
edges 8–13 km from the release. Its long replay was stopped and must not be used
as a downstream-discharge result. `domain` does not mean observed negative:
unknown reference cells may exist inside valid terrain.

Old NPZ files without evaluation/outlet masks are rejected by calibration and
must be reconverted; masks cannot be reconstructed reliably from a Boolean
reference. The local pre-conversion Copernicus arrays are preserved in
`data/nepal_ss3/copernicus_legacy_before_masks/`.

`run_model` records maximum thickness and a `run_diagnostics` dictionary.
Optuna stores the dictionary fields as trial attributes, including checkpoint
history, steps, simulated time, escaped/water-loss volume, and termination reason:
`converged`, `steps`, or `max_steps`. Only `converged` means equilibrium was detected.
The default hard cap is **50,000 steps**, a safeguard rather than a demonstrated
sufficient duration. Increase it explicitly when shortlisted trials hit the cap.
Fixed `steps` is also bounded by this cap unless `max_steps` is increased.

Convergence requires five consecutive full check intervals (default interval:
300 steps in the optimizer). Relative volume change, relative L1 thickness
change, maximum-footprint change, relative kinetic-energy change, and newly
escaped volume divided by initial volume must all be below `stable_tolerance`
(default `1e-4`). Mean kinetic head must also be below `1e-4 m`. Checks cover all
simulated terrain, not just the evaluation mask. These numerical stopping
criteria should be checked against longer runs; they are not a physical arrival
time calibration. The last partial interval is recorded but cannot trigger rest.

Dry scenes (`water_level=None`) fix `pml`/`pwr` at model defaults and do not sample
them. Wet scenes still sample them. Release-scale calibration remains enabled.
No empirical parameter ranges or initial source velocities are changed here.

New studies default to `sciddica_ss3_nepal_peak_v3`, with maps in
`best_results_peak_v3`. A study contract records a hash of the scene arrays,
resolution, water level, precision/backend selections, objective version, and
stopping settings. Resuming a legacy study or changing its contract is rejected;
select a new study name. Old databases and scores are not rewritten. Peak-footprint
scores are not directly comparable with historical final-deposit scores.

## Parallel calibration

Use `n_jobs` to run independent Optuna trials. Each trial defaults to one native
thread. An explicit `cpp_threads` override is local to the calling thread's
OpenMP execution context and restored after the step. Scratch arrays remain
thread-local and retain capacity between changing window sizes. Best-result
plotting is serialized; stepping is not.

```bash
python -m sciddica_ss3.optimize --data-dir data/nepal_ss3/copernicus \
  --n-jobs 4 --cpp-threads 1 --use-cpp --use-float32 --max-steps 50000
```

Increasing trial count also multiplies state and scratch memory. Benchmark
throughput and peak RSS on the deployment machine before choosing job count.
Existing databases are left untouched. Use a new study name when comparing
results produced before and after the correctness changes, particularly float32.

## Verification and benchmarking

Build on supported Python (>=3.13) in a clean environment. `pip install .` builds
CPU code without CUDA sources, even when CUDA tools are installed. Explicit
`SCIDDICA_BUILD_CUDA=ON` fails if the required source is absent. Inspect
`sciddica_ss3_cpp.__file__` to ensure tests use the rebuilt extension.

```bash
python -m pytest -q
python -m scripts.benchmark_ss3 --dtype float32 --jobs 1 > benchmark-f32-j1.json
python -m scripts.benchmark_ss3 --dtype float32 --jobs 4 > benchmark-f32-j4.json
python -m scripts.benchmark_ss3 --dtype float64 --jobs 1 > benchmark-f64-j1.json
python -m scripts.benchmark_ss3 --dtype float64 --jobs 4 > benchmark-f64-j4.json
```

The benchmark freezes default parameters plus Optuna-sampled configurations from
seeds 1, 2, and 3 before timing; it does not run adaptive optimization or write a
study database. Each measured batch runs four independent 300-step simulations,
five times after warmup. Output includes full parameters, module path, timing,
process peak RSS (KiB on Linux), and numerical summaries. Fixed-step comparisons
avoid conflating speed with different stopping times. Thread-pool execution
models the simulation portion of Optuna throughput, excluding database/plot I/O.

Native improvements reduce temporary inflow arrays, redundant full-domain masks,
and impact scans; they do not replace the equations. Compare against a corrected
baseline with the same precision and backend fixes, then separately assess any
scientific effect of corrected behavior versus older saved results.

## Validation environment

Validated on Linux x86-64 with CPython 3.14.8, GCC 13.3, NumPy 2.5.5,
Numba 0.68.1, and pybind11 3.1.0. The complete suite has **90 passing tests**.
A separate AddressSanitizer/UndefinedBehaviorSanitizer build passes **22 native
safety, thin-domain, and concurrent-model checks** (leak checking disabled for
the Python runtime). The wheel installs and the installed CLI runs successfully.
Explicit CUDA ON fails as documented; AUTO builds CPU-only successfully.

The sanitizer invocation on this Linux setup preloads both `libasan.so` and
`libstdc++.so.6`, so C++ exception interception initializes before loading the
extension. Test builds and benchmark outputs were kept outside the repository.

The C++ full step releases the GIL. Pure Python execution remains subject to the
GIL, so the trial-level throughput guidance primarily applies to C++ runs.

## Benchmark baseline

The comparison baseline includes the correctness fixes and the same one-thread
per-trial policy. It restores the old full-domain mask conversion/impact scan,
workspace assignments, and shifted-array inflow computation. This isolates these
optimization changes; it is not a comparison against historical, potentially
incorrect simulation outputs. Both variants use the same compiler settings.

Direct gathering retains materialized source products to preserve their original
rounding. An earlier fully fused version changed long float32 trajectories and
was rejected. Checksums of all eight final state arrays are compared for every
frozen configuration, in addition to volumes and extent summaries.

Workspace capacity retention trades some peak memory for fewer allocations.
The four-worker float32 benchmark uses approximately 1.32 GiB peak process RSS,
versus 1.17 GiB for the corrected baseline. Choose concurrency to fit available
memory; increased throughput does not imply reduced memory consumption.

## Measured results (2026-11-24)

Copernicus scene: 932 × 1226 cells. Times are medians of five batches; each
batch runs the same four 300-step configurations. One native thread per worker.

| Precision | Workers | Baseline seconds | Optimized seconds | Throughput ratio | Peak GiB: baseline / optimized |
|---|---:|---:|---:|---:|---:|
| float32 | 1 | 28.16 | 25.25 | 1.115× | 0.43 / 0.45 |
| float32 | 4 | 13.85 | 13.36 | 1.037× | 1.17 / 1.32 |
| float64 | 1 | 32.18 | 27.08 | 1.188× | 0.65 / 0.69 |
| float64 | 4 | 17.30 | 16.33 | 1.060× | 2.15 / 2.36 |

All eight final state arrays have identical SHA-256 checksums between the
corrected baseline and optimized implementation for all four configurations,
in both precisions and at both worker counts. This is measured equivalence on
this build and workload, not a cross-platform bitwise guarantee. Float32 and
float64 themselves are not expected to produce identical trajectories.

Four workers improve batch throughput by about 1.9× (float32) and 1.7× (float64)
relative to one worker in the optimized implementation. The configurations have
unequal costs; this is not an idealized linear-scaling benchmark. Peak memory is
higher than the corrected baseline, as recorded above. Timings are specific to
this environment; no speedup is assumed for unmeasured workloads.

Full frozen parameters, samples, environment details, numerical summaries, and
checksums are in [ss3_benchmark_results.json](ss3_benchmark_results.json).

### Calibration validation

Tests cover peak-footprint scoring, unknown reference exclusions, full-grid and
cropped outlet conservation on Python/C++, redistribution/kinetic-energy stopping,
conditional search parameters, study compatibility, explicit outlet gating, and
fully closed conversion. The earlier all-exterior-open replays are superseded
by the downstream-only boundary correction; their reported escape volumes were
not exclusively downstream discharge. The corrected Nepal terrain/evaluation
mask contains 74,283 cells and 5,495 positive reference cells at `pc=45`.

The downstream-only correction passes 106 tests. Regenerated Copernicus data
has 60 outlet cells, all adjacent to terrain at E ≤ 300,000 m. A 600-step
C++ float32 replay of old-data trial #156, preserving its 105.55 million m³
release, recorded zero escaped volume and peak-footprint IoU 0.18932. This was
a bounded boundary check, not a converged calibration result. The faulty
all-exterior-open version lost 60.45 million m³ by the same checkpoint.

## Capped-travel energy correction (native ABI 4)

The shift solver formerly capped displacement at the remaining cell distance,
but retained the speed after a full `pt` of acceleration or drag. If travel was
truncated, that speed corresponded to a different distance. This inconsistency
also exists in the repository's original C++ kernels; restoring the old
second-phase momentum retention does not remove it.

For dry motion, a clipped shift now uses `v_end² = v_start² + 2*a*distance`.
For submerged motion with linear drag, it solves the existing displacement
formula for the arrival time within the moving part of the step and evaluates
speed at that time. Unclipped motion keeps the existing formula. Python, Numba,
and C++ implement the same correction. This does not impose an arbitrary global
speed cap, change friction/erosion parameters, or claim global energy conservation
for the complete empirical CA. Native ABI 4 rejects stale binaries. The study
contract is versioned so pre-correction scores cannot be resumed as equivalent.

A controlled 600-step replay of old-data trial #156 on the same corrected 45 m
grid and the same 105.55 million m³ release reduced mean kinetic head from
1,150.08 m to 282.98 m. Maximum head fell from 2,592.34 m to 456.43 m. The
cumulative footprint changed from 9,230 to 9,081 cells, so the correction does
**not** establish a good fit or eliminate all spreading for those transferred
parameters. This is not a converged run or a recalibration.

The previous single comparison image showed every cell ever reached, not mud
present at the final step: before this correction, 9,230 cells had been reached
but only 915 still had thickness ≥0.1 m at step 600. Maps now show separately
labelled final-deposit and cumulative-footprint panels, with step count and
termination reason. The cumulative panel remains the agreed calibration metric.

Validation: 121 tests, including independent dry work-distance and linear-drag
identities, stopping-before-end cases, unclipped-motion regression, and backend
parity. Earlier timing/checksum benchmarks in this document predate the shift
correction and are historical performance measurements, not current trajectories.

## Optuna preparation and long simulations

The default cap is 50,000 steps, with 200 additional trials per invocation.
The sampler uses 40 startup trials and multivariate TPE; parallel suggestions
account for running trials with constant-liar sampling. Only the inertia scale
lower bound was expanded (0.5 to 0), supported by the controlled parameter probe.
Local parallel studies default to journal storage; SQLite requires one worker.
`--n-cores` aliases `--cpp-threads` and applies per trial. Graceful interruption
prunes partial simulations and exports the best completed configuration.
See the [data and calibration guide](../sciddica_ss3/README.md#preparing-data-and-running-optuna)
for commands, convergence limits, study compatibility and output interpretation.
