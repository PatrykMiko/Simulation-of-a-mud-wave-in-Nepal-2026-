# Reconstructing the 2026 Nepal debris flood with r.avaflow and modified SCIDDICA-SS3

This repository contains the model code, shared inputs and two archived reconstructions without dams. Both models start from the prescribed release on the Lhende Khola valley floor. The [transfer limiter experiment](#reproduce-the-transfer-limiter-experiment) compares two SCIDDICA-SS3 runs with the same parameters. The [check dam scenarios](#check-dam-terrain-inputs) currently include terrain inputs only.

| Model | Computational grid | Simulated time | IoU on the common 30 m grid | Archived outputs |
| --- | --- | ---: | ---: | --- |
| [SCIDDICA-SS3](sciddica_ss3/) with transfer limiter | 900 m² hexagons | 15,477.75 s | 0.617890 | [Parameters](sciddica_ss3/settings.json) · [Results](sciddica_ss3/results/calibrated_30m_eq/metrics.json) · [Extent](sciddica_ss3/results/calibrated_30m_eq/extent.png) · [Animation](sciddica_ss3/results/calibrated_30m_eq/wave.mp4) |
| [r.avaflow](ravaflow/) | Square, 30 m side | 15,480 s | 0.366725 | [Metrics](ravaflow/results/final_30m_15480s/report.json) · [Extent map](ravaflow/results/final_30m_15480s/zasieg.png) · [Animation](ravaflow/results/final_30m_15480s/fala.mp4) |

## Reproduce the comparison

Use Ubuntu 24.04 or Ubuntu under WSL2 with Python 3.11 or later. Run the following in a terminal. The installation builds the SCIDDICA-SS3 C++ extension. The verification commands read the archived data and do not start full simulations.

```bash
sudo apt-get update
sudo apt-get install -y git build-essential cmake ninja-build python3-dev python3-venv ffmpeg
git clone https://github.com/PatrykMiko/Simulation-of-a-mud-wave-in-Nepal-2026-.git
cd Simulation-of-a-mud-wave-in-Nepal-2026-
python3 -m venv .venv
.venv/bin/python -m pip install -e ".[test]"
./ravaflow/run.sh verify
./sciddica_ss3/run.sh verify
.venv/bin/python -m ravaflow_tools.compare
```

The [comparison script](ravaflow_tools/compare.py) reads the archived maxima across saved frames and prints CSV rows for the eastern sector, western sector and entire evaluation area. The western sector comprises cell centres west of UTM easting 315,855 m in zone 45N. The expected whole-area results are below. All areas are in km².

| Model | Mapped | Simulated | Overlap | Excess | Missed | IoU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| r.avaflow | 27.3114 | 20.4048 | 12.8034 | 7.6014 | 14.5080 | 0.366725 |
| SCIDDICA-SS3 | 27.3114 | 40.3245 | 25.8309 | 14.4936 | 1.4805 | 0.617890 |

Run `.venv/bin/python -m pytest -q` for the [test suite](tests/), including a short SCIDDICA-SS3 replay through the first wave at Gyirong. Tests for the optional Numba backend are skipped when it is unavailable. Reinstall with `.venv/bin/python -m pip install -e ".[test]"` after changing the native solver.

## Shared inputs and evaluation

The [four common GeoTIFFs](data/nepal/derived/v2/copernicus/) contain the Copernicus GLO-30 elevation, initial release thickness, maximum entrainable thickness and mapped inundation extent (EPSG:32645). The source polygon and inundation footprint were digitised from satellite imagery. The entrainable thickness limits of 0.5, 1.5 and 3 m depend on slope. The [source datasets](data/nepal/), [control points](data/calibration/) and [raster utilities](ravaflow_tools/) are included.

The three `dem_original.tif` files and `domain_mask.tif` support input preparation. The ALOS and SRTM grids are retained for terrain checks. Both reconstructions use Copernicus. Run `.venv/bin/python -m ravaflow_tools.verify_derived --version v2 --volume 140e6` to validate all three sets. The utility flags initial release thicknesses above 150 m, including the 270.8 m maximum in the prescribed Copernicus release. These are input diagnostics.

Optional input regeneration requires `.venv/bin/python -m pip install -e ".[preparation]"`. The [preparation script](ravaflow_tools/prepare_nepal_data.py) includes an example using `--reuse-dem` and a separate output version. The original, unprocessed DEM downloads are external. For processing those downloads, set `NEPAL_RAW_DIR` to their parent directory.

We compare the cumulative modelled footprints with the mapped footprint on the same square grid. A cell is inundated if depth reaches 0.10 m in any saved frame. The comparison covers cells with known inundation status outside the release area. For SCIDDICA-SS3, each square-cell centre is assigned the value of its corresponding hexagon. A mapped cell outside the hexagonal domain counts as missed. IoU is the area of overlap divided by the area of the union. Brief inundation between frames can be missed. These scores describe the specified time windows and do not establish that the flows had stabilised.

## Check dam terrain inputs

The [Copernicus scenario directory](data/nepal/dams/copernicus/) contains 21 elevation rasters on the same 30 m grid. `S0.tif` is the unmodified terrain. Each of the ten configurations S1–S10 has a 10 m and a 12 m version. The heights refer to the dam crest above the local channel bed.

- [Scenario inventory](data/nepal/dams/copernicus/scenariusze.csv) lists the dam IDs, counts by reach and raster names for each configuration.
- [GeoPackage](data/nepal/dams/copernicus/zapory_obszary.gpkg) contains the dam axes, river centreline, release area, reach boundaries and evaluation polygons, including Gyirong–Rasuwagadhi.
- [Terrain generator](ravaflow_tools/make_dam_terrains.py) uses the optional preparation dependencies. Regenerating the maps replaces files in the scenario directory.

Run `.venv/bin/python -m pytest -q tests/test_dam_inputs.py` to check the inventory, grid alignment and elevation changes. The model launchers below reproduce the no-dam runs only. Results for the 20 dam scenarios are pending.

### Before running the 20 check dam scenarios

The existing tests cover the square rasters. The following tasks are still open for SCIDDICA-SS3.

- [ ] Restore each crest on the native hexagonal grid after terrain interpolation. Verify the prescribed crest elevation and continuity between both banks for every dam. In a preliminary check of `S1_12m.tif`, interpolation lowered one crest cell by about 0.86 m.
- [ ] Set `soil_depth = 0` on the dam cells after conversion. Keep them in the flow domain so debris can overtop the crest. Test that erosion cannot lower the barrier and that the bed outside the dam mask is unchanged.
- [ ] Add a scenario launcher with separate output directories. Verify that S0 reproduces the archived no-dam run. Keep the [calibrated settings](sciddica_ss3/settings.json), release, outlet and transfer limiter fixed across all runs. Use 900 m² hexagons and 20,637 steps of 0.75 s (15,477.75 s), with infiltration disabled.
- [ ] Compare maximum thickness over **every solver step** for S0 and all dam runs. Use `max_depth.tif` on the common 30 m grid, exclude the release area and apply the 0.10 m threshold. Reserve `max_depth_frames.tif` for the comparison with r.avaflow.
- [ ] Report areas spared and newly inundated relative to S0, and map changes in maximum depth by reach, including the common reach below B3. For each crest height, rank configurations by area spared minus area newly inundated, separately for the whole valley and the Gyirong–Rasuwagadhi crossing polygon.
- [ ] Calculate additional upstream retention from final thickness on the native hexagons. For each scenario, sum thickness times cell area upstream of its downstream-most dam and subtract the S0 volume over the same area.

## Run SCIDDICA-SS3

After the setup above, run the selected [C++ solver](sciddica_ss3/native/) configuration once on CPU.

```bash
./sciddica_ss3/run.sh
```

The launcher converts the four shared rasters to a temporary hexagonal grid with 900 m² cells (side 18.6121 m). The western outlet is open at UTM eastings up to 300,000 m. Other outer boundaries are closed. The code updates active cells and their neighbours. A new run writes to a separate directory under `reruns/` and leaves the [saved reconstruction](sciddica_ss3/results/calibrated_30m_eq/) intact.

### Selected SCIDDICA-SS3 reconstruction

[settings.json](sciddica_ss3/settings.json) contains the selected model parameters and the Gyirong evaluation criteria. The release multiplier of 1.074963878 gives an initial volume of approximately 150.386 million m³. The solver advances 20,637 steps of 0.75 s to 15,477.75 s. This is the comparison horizon. The flow may still be moving at the end of the run.

This implementation limits transfers in both redistribution passes to reduce rapid exchanges between neighbouring cells. For each requested transfer, the limiter divides the positive driving height difference by the sum of proposed outflow from the donor and proposed inflow to the receiver, capping the factor at one. The donor retains the rejected material. The first pass accounts for momentum and the second uses the intermediate surface. The limiter imposes no absolute depth cap.

The common-grid IoU is **0.617890** using saved frames at 120 s intervals plus the final frame. Including the source gives 0.630621. Using all solver steps outside the source gives 0.596822. The simulated first wave reached the Gyirong sector after 880.5 s. Local depth-weighted flow speed averaged 38.75 m/s over the next minute. Speeds are derived from kinetic head. The solver limits per-step displacement separately. The maximum depth outside the hexagonal release mask was 215.34 m and the largest alternating depth gap over five consecutive states was 25.38 m. These diagnostics warrant caution when interpreting local extremes.

| Saved output | Contents |
| --- | --- |
| `metrics.json`, `dynamics.csv` | Model parameters, volume balance, overlap metrics and Gyirong samples. Use `comparison_square_30m_outside_source.jaccard` for comparison with r.avaflow. |
| `extent.png`, `extent_native.png` | Overlap, excess and omission on the common square grid and native hexagonal grid, respectively. Both exclude the release area. |
| `frames.npz`, `wave.mp4` | Sparse depth and speed frames, solver maxima, final thickness, sector samples and animation. |
| `max_depth.png`, `max_depth.tif`, `final_depth.tif` | Maximum depth across all solver steps and depth at the final step. |
| `max_depth_frames.tif`, `max_speed_frames.tif` | Maximum depth and speed across saved frames. |
| `iou_common.png`, `iou_common.csv` | Cumulative IoU on the common grid, excluding the release area. |
| `iou.png`, `iou.csv` | Native-grid diagnostic using all solver steps and including the release area. |
| `SHA256SUMS` | Checksums for the archived result files. |

### Reproduce the transfer limiter experiment

The [experiment script](sciddica_ss3/limiter_experiment.py) uses the selected Nepal settings for both runs. The control disables only `limit_transfers` in the two redistribution passes. It uses the same 20,637 steps and release volume without further calibration. Run these commands from the repository root after installing the solver. Use a fresh directory for each pair.

```bash
mkdir -p reruns
experiment=$(mktemp -d reruns/limiter-XXXXXXXX)
.venv/bin/python -m sciddica_ss3.limiter_experiment on "$experiment"
.venv/bin/python -m sciddica_ss3.limiter_experiment off "$experiment"
.venv/bin/python -m sciddica_ss3.limiter_experiment compare "$experiment"
```

The `on` and `off` runs save separate settings, frames and diagnostics. The `compare` command checks the pair, runs the flat-bed tests and writes three files to the new experiment directory. The archived [summary](sciddica_ss3/experiments/transfer_limiter/comparison.json), [IoU time series](sciddica_ss3/experiments/transfer_limiter/iou.csv) and [comparison plot](sciddica_ss3/experiments/transfer_limiter/limiter_comparison.png) are available without rerunning the solver. The CSV uses the common 30 m grid and excludes the source. The JSON also reports IoU using every solver step and the largest separation between odd and even thickness ranges in any five-state window. The latter is a local oscillation diagnostic in metres. The comparison measures sensitivity to the limiter at the chosen parameter values.

The paired runs gave IoU scores of **0.311658 without** and **0.617890 with** the limiter. Excess inundation decreased from 53.6301 to 14.4936 km². The control produced severe thickness oscillations and a local speed of 319.41 m/s at Gyirong. Treat these extremes as numerical diagnostics. Release thickness is scaled in double precision before storage in single precision to reproduce the archived initial state.

## Run r.avaflow

For a full simulation, install GRASS GIS and GDAL in addition to the shared environment above. The launcher uses the project environment for raster processing and the system Python for GRASS.

```bash
sudo apt-get install -y grass-core grass-dev libgdal-dev gdal-bin python3-numpy
./ravaflow/run.sh
```

The launcher compiles the bundled r.avaflow 4.0G Revision 7 source against the local GRASS libraries, creates a private mapset and runs the fixed configuration once on CPU. It prints a new output directory under `reruns/`. Monitor `nepal.run.log` or `frames/timeline.csv` there. Both model launchers run in the foreground. Restarting an interrupted run creates a fresh repeat.

### Final r.avaflow outputs

The [final archive](ravaflow/results/final_30m_15480s/) contains the reference frames, maps, animation, metrics and [run protocol](ravaflow/results/final_30m_15480s/protocol/). The protocol records the original build environment and historical file hashes. Local project paths have been made relative. The three historical notes supplied with the run are preserved in `protocol/original_notes.zip`.

The source is released instantaneously, with equal volumes of solids and water. Phase densities are 2,700 and 1,000 kg/m³. The solid internal and basal friction angles are 35° and 5°, respectively. Water-phase Manning roughness is 0.020 s m⁻¹ᐟ³, the base-10 logarithm of the entrainment coefficient is −8.491546964543023, and the erodible bed has a solid volume fraction of 0.65. The run reads its [parameter file](ravaflow/results/final_30m_15480s/protocol/params.json) directly.

The deposited simulation was stopped after its last saved frame at **15,479.93 s**, before the original protocol's 43,200 s ceiling. The repeat uses a 15,480 s ceiling to reproduce the interval analysed in the article. The exact final integration time and number of output frames can vary. The archived results remain the reference for the paper.

| Archived output | Interpretation |
| --- | --- |
| `frames/*.bin`, `frames/timeline.csv` | Sparse frames at nominal 120 s intervals. Each little-endian record contains a zero-based row-major cell index (int32), mixture depth, solid speed and water speed (three float32 values). The timeline records frame number, simulated seconds, cumulative wet-cell count from the solver, wet cells near the outlet, first outlet arrival and solver status. |
| `hflow_max.tif`, `vmax_frames.tif` | Maximum mixture depth and maximum of the two phase speeds across saved frames, in metres and m/s respectively. Values between frames may be missed. |
| `dynamics.csv` | Gyirong sector samples approximately every 5 s. Columns are time, zero-based sector index, wet-cell count, summed mixture depth and summed phase-depth-weighted speed numerator. |
| `report.json` | Whole-area and sector metrics, parameters and first-wave dynamics. Historical keys `train` and `holdout` denote the eastern and western evaluation sectors. Undefined metrics are stored as JSON `null`. |

At a 0.10 m mixture-depth threshold, the cumulative simulated and mapped footprints cover **20.40** and **27.31 km²**. They overlap across **12.80 km²** (IoU **0.367**). The simulated first wave reached the Gyirong sector after **995 s**. Its local depth-weighted mean flow speed during the first minute was **13.72 m/s**.

The [bundled r.avaflow source](ravaflow/vendor/r.avaflow.40G-rev7.zip) includes the upstream licence. The local build adds frame and dynamics sampling, output management and stopping criteria. For the model formulation, see [Pudasaini and Mergili (2019)](https://doi.org/10.1029/2019JF005204) and [Mergili et al. (2025)](https://doi.org/10.5194/gmd-18-9879-2025). The Gyirong timing and velocity comparisons follow [Li et al. (2026)](https://doi.org/10.1007/s11629-026-1482-y) and [Yin et al. (2026)](https://doi.org/10.16031/j.cghc.202610008).
