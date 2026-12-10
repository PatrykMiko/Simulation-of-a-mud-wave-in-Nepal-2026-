# Reconstruction of the 2026 Nepal debris flood

This repository contains the inputs, code and final no-dam reconstructions for SCIDDICA-SS3 and r.avaflow. Both models start from the prescribed release on the Lhende Khola valley floor.

| Model | Computational grid | Simulated time | IoU on the common 30 m grid | Archived outputs |
| --- | --- | ---: | ---: | --- |
| [SCIDDICA-SS3](sciddica_ss3/) | Hexagonal, 45 m side | 15,478 s | 0.651836 | [Metrics](sciddica_ss3/results/final_45m_15478s/metrics.json) · [Extent map](sciddica_ss3/results/final_45m_15478s/extent.png) · [Animation](sciddica_ss3/results/final_45m_15478s/wave.mp4) |
| [r.avaflow](ravaflow/) | Square, 30 m side | 15,480 s | 0.366725 | [Metrics](ravaflow/results/final_30m_15480s/report.json) · [Extent map](ravaflow/results/final_30m_15480s/zasieg.png) · [Animation](ravaflow/results/final_30m_15480s/fala.mp4) |

## Shared inputs and evaluation

The [four common GeoTIFFs](data/nepal/derived/v2/copernicus/) contain the Copernicus GLO-30 elevation, initial release thickness, maximum entrainable thickness and mapped inundation extent (EPSG:32645). The source polygon and inundation footprint were digitised from satellite imagery. The entrainable thickness limits of 0.5, 1.5 and 3 m depend on slope. The [source datasets](data/nepal/), [control points](data/calibration/) and [raster utilities](ravaflow_tools/) are included.

We compare the cumulative modelled footprints with the mapped footprint on the same square grid. A cell is inundated if depth reaches 0.10 m in any saved frame. The comparison covers cells with known inundation status outside the release area. For SCIDDICA-SS3, each square-cell centre is assigned the value of its corresponding hexagon. IoU is the area of overlap divided by the area of the union.

## Run SCIDDICA-SS3

Run these commands from the repository root. On Ubuntu 24.04 or Ubuntu under WSL2, install the CPU build tools, Python environment and MP4 encoder once:

```bash
sudo apt-get update
sudo apt-get install -y build-essential cmake ninja-build python3-dev python3-venv ffmpeg
python3 -m venv .venv
.venv/bin/python -m pip install -e .
```

The installation builds the bundled [C++ solver](sciddica_ss3/native/) for the local machine. The launcher uses the project environment and requests two CPU threads. The [final parameter file](sciddica_ss3/settings.json) and the [converted hexagonal inputs](sciddica_ss3/inputs/) are included. From a new terminal in the repository root:

```bash
./sciddica_ss3/run.sh verify   # Check inputs, archived outputs and common-grid IoU
./sciddica_ss3/run.sh          # Reproduce the final run once
```

The second command advances 7,739 steps of 2 s and writes the outputs to a new directory under `reruns/`. It prints the output path on startup. The archived run took about 25 minutes for integration on its original machine. Rendering the outputs takes additional time.

### Final SCIDDICA-SS3 outputs

The [final run archive](sciddica_ss3/results/final_45m_15478s/) contains the complete selected reconstruction. Its release multiplier is 1.0620677, giving an initial volume of about 150.4 million m³ on the hexagonal grid. The first wave reached the Gyirong sector after 980 s. The local depth-weighted mean speed over the following minute was 31.96 m/s.

| File | Contents |
| --- | --- |
| `metrics.json`, `dynamics.csv` | Spatial scores, model parameters and diagnostics, plus the Gyirong time series. Use `comparison_square_30m_outside_source.jaccard` for the comparison with r.avaflow. |
| `extent.png`, `extent_native.png` | Overlap, excess and omission on the common square grid and on the native hexagons, respectively. Both maps exclude the release area. |
| `max_depth.png`, `max_depth.tif`, `final_depth.tif` | Maximum depth across solver steps and depth at the final step. |
| `frames.npz`, `wave.mp4` | Sparse depth and speed frames at 120 s intervals plus the final frame, and the rendered animation. |
| `max_depth_frames.tif`, `max_speed_frames.tif` | Maximum depth and speed across saved frames. |
| `iou.png`, `iou.csv` | Native-grid IoU through time. This diagnostic uses maxima across solver steps and includes the release area. |
| `SHA256SUMS` | Checksums for all archived result files. |

## Run r.avaflow

On Ubuntu 24.04 (including WSL2), install GRASS GIS, GDAL and the system Python packages:

```bash
sudo apt-get update
sudo apt-get install -y build-essential grass-core grass-dev libgdal-dev gdal-bin ffmpeg \
    python3-numpy python3-scipy python3-rasterio python3-matplotlib python3-pil
```

From the repository root, use the system Python with these packages:

```bash
RAVAFLOW_PYTHON=/usr/bin/python3 ./ravaflow/run.sh verify
RAVAFLOW_PYTHON=/usr/bin/python3 ./ravaflow/run.sh
```

The first command verifies the published inputs and outputs. The second compiles the bundled r.avaflow 4.0G Revision 7 source against the local GRASS libraries, creates a private mapset and runs the fixed configuration once on CPU. It prints a new output directory under `reruns/`. Monitor `nepal.run.log` or `frames/timeline.csv` there. Both model launchers run in the foreground. Restarting an interrupted run creates a fresh repeat.

### Final r.avaflow outputs

The [final archive](ravaflow/results/final_30m_15480s/) contains the reference frames, maps, animation, metrics and [original protocol](ravaflow/results/final_30m_15480s/protocol/). The three historical notes supplied with the run are preserved in `original_notes.zip`.

The source is released instantaneously, with equal volumes of solids and water. Phase densities are 2,700 and 1,000 kg/m³. The solid internal and basal friction angles are 35° and 5°, respectively. Water-phase Manning roughness is 0.020 s m⁻¹ᐟ³, the base-10 logarithm of the entrainment coefficient is −8.491546964543023, and the erodible bed has a solid volume fraction of 0.65. The run reads its [parameter file](ravaflow/results/final_30m_15480s/protocol/params.json) directly.

The deposited simulation was stopped after its last saved frame at **15,479.93 s**, before the original protocol's 43,200 s ceiling. The repeat uses a 15,480 s ceiling to reproduce the interval analysed in the article. The exact final integration time and number of output frames can vary. The archived results remain the reference for the paper.

| Archived output | Interpretation |
| --- | --- |
| `frames/*.bin`, `frames/timeline.csv` | Sparse frames at nominal 120 s intervals. Each little-endian record contains a zero-based row-major cell index (int32), mixture depth, solid speed and water speed (three float32 values). The timeline records frame number, simulated seconds, cumulative wet-cell count from the solver, wet cells near the outlet, first outlet arrival and solver status. |
| `hflow_max.tif`, `vmax_frames.tif` | Maximum mixture depth and maximum of the two phase speeds across saved frames, in metres and m/s respectively. Values between frames may be missed. |
| `dynamics.csv` | Gyirong sector samples approximately every 5 s. Columns are time, zero-based sector index, wet-cell count, summed mixture depth and summed phase-depth-weighted speed numerator. |
| `report.json` | Whole-area and sector metrics, parameters and first-wave dynamics. Historical keys `train` and `holdout` denote the eastern and western evaluation sectors. The original file uses `NaN` for undefined metrics. |

At a 0.10 m mixture-depth threshold, the cumulative simulated and mapped footprints cover **20.40** and **27.31 km²**. They overlap across **12.80 km²** (IoU **0.367**). The simulated first wave reached the Gyirong sector after **995 s**. Its local depth-weighted mean flow speed during the first minute was **13.72 m/s**.

The [bundled r.avaflow source](ravaflow/vendor/r.avaflow.40G-rev7.zip) includes the upstream licence. The local build adds frame and dynamics sampling, output management and stopping criteria. For the model formulation, see [Pudasaini and Mergili (2019)](https://doi.org/10.1029/2019JF005204) and [Mergili et al. (2025)](https://doi.org/10.5194/gmd-18-9879-2025). The Gyirong timing and velocity comparisons follow [Li et al. (2026)](https://doi.org/10.1007/s11629-026-1482-y) and [Yin et al. (2026)](https://doi.org/10.16031/j.cghc.202610008).
