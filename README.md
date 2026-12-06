# Reconstruction of the 2026 Nepal debris flood

Data and code accompanying the comparison of r.avaflow and SCIDDICA-SS3. The r.avaflow reconstruction starts at the prescribed release area on the Lhende Khola valley floor. Its published observation window extends to **15,480 s (4 h 18 min)** on the **30 m grid**.

## Where to find the data, code and results

| Location | Contents |
| --- | --- |
| [ravaflow/](ravaflow/) | Code for one CPU run with the manuscript parameters, including the instrumented build of r.avaflow 4.0G Revision 7. |
| [Final r.avaflow results](ravaflow/results/final_30m_15480s/) | All outputs from the published run. Start with the [extent map](ravaflow/results/final_30m_15480s/zasieg.png), [maximum-depth map](ravaflow/results/final_30m_15480s/glebokosc.png), [animation](ravaflow/results/final_30m_15480s/fala.mp4) or [numerical report](ravaflow/results/final_30m_15480s/report.json). |
| [Final parameters and original protocol](ravaflow/results/final_30m_15480s/protocol/) | Exact parameter values, input checksums, evaluation definitions and original environment record. The three historical notes supplied with the run are preserved in `original_notes.zip`. |
| [Final model inputs](data/nepal/derived/v2/copernicus/) | The four coregistered GeoTIFFs actually used. Grid spacing 30 m, WGS 84 / UTM zone 45N (EPSG:32645). |
| [Source data](data/nepal/) and [control points](data/calibration/) | Shared terrain, source and mapping layers. The final run selects the Copernicus v2 inputs automatically. |
| [sciddica_ss3/](sciddica_ss3/) | The separate SCIDDICA-SS3 implementation and its [model guide](sciddica_ss3/README.md). [ravaflow_tools/](ravaflow_tools/) contains shared raster and data-preparation utilities. |

## Run r.avaflow

## SCIDDICA-SS3: CPU i kalibracja

Repozytorium zawiera także model SS3 w Pythonie i opcjonalne rozszerzenie C++.
Budowa: `pip install -e .`; użycie: `SciddicaSS3(..., use_cpp=True)`.
Rozszerzenie wymaga przebudowania po zmianach źródeł (ABI 4).

Kalibracja Optuna domyślnie używa jednego wątku C++ na próbę. Równoległość
ustawia się przez `--n-jobs`; `--cpp-threads` pozwala zmienić liczbę wątków
wewnątrz próby. Nieudane numerycznie próby otrzymują stan FAIL, a nie wynik 0.
CUDA nie jest dostępna w tym checkoutcie; tryb budowania AUTO pomija brakujące
źródła. Szczegóły: `sciddica_ss3/README.md` i `docs/ss3_implementation.md`.

## Szybki start

1. Zainstaluj środowisko (GRASS GIS, r.avaflow 4.0G, pakiety Pythona): `docs/uruchamianie.md`, część 1.
2. Sprawdź, że wszystko działa: `python -m pytest -q` (testy bez GRASS-a), a potem przebieg na przykładzie
   Cascadia: `docs/uruchamianie.md`, część 3.
3. Dla własnych danych: `python -m ravaflow_tools.check_inputs data/nepal --volume ... --cellsize 30`, potem
   konfiguracja w `configs/` i `python -m ravaflow_tools.runner configs/<plik>.yaml`.

## Protokół porównania obu modeli

Wyniki mają być porównywalne, więc oba modele korzystają z tego samego:

- **danych wejściowych**: to samo NMT (siatka 30 m), ten sam obszar odrywania i objętość, ten sam zasięg
  rzeczywisty (kontrakt danych: `data/README.md`),
- **definicji zasięgu modelu**: komórka należy do zasięgu, jeśli maksymalna (w czasie) grubość przepływu jest
  równa lub większa od progu **0,1 m**,
- **metryk**: indeks Jaccarda e = |R ∩ S| / |R ∪ S| (iloraz, bez pierwiastka), precision, recall, F1, stosunek
  pól, odległość Hausdorffa. Kod w `ravaflow_tools/metrics.py`.

## Dla osoby od SS3: jak ocenić wynik swojego modelu naszymi metrykami

Potrzebujesz rastra maksymalnej (w czasie) grubości złoża z SS3, zapisanego w tej samej siatce co dane
(GeoTIFF albo ESRI ASCII). Jeśli siatki się różnią, funkcja `sample_to_grid` przepróbuje referencję.

```python
from ravaflow_tools import metrics as M

hmax, meta = M.read_raster("wynik_ss3_maks_grubosc.asc")
ref, ref_meta = M.read_raster("data/nepal/reference_extent.tif")
if not M.same_grid(meta, ref_meta):
    ref = M.sample_to_grid(ref, ref_meta, meta)

obs, valid = M.reference_masks(ref, {**meta, "nodata": ref_meta["nodata"]})
model = M.model_extent(hmax, meta, threshold=0.1)
print(M.score(model, obs, valid, meta["cellsize"]))   # jaccard, precision, recall, f1, ...
```

## Dla osób od danych

Format, jakiego potrzebuje model: `data/README.md`. Zanim wyślesz pliki, sprawdź je walidatorem:

```bash
git clone https://github.com/PatrykMiko/Simulation-of-a-mud-wave-in-Nepal-2026-.git
cd Simulation-of-a-mud-wave-in-Nepal-2026-
```

On Ubuntu 24.04 (including Ubuntu under WSL2 or in a Linux VM), install the system packages once:

```bash
sudo apt-get update
sudo apt-get install -y build-essential grass-core grass-dev libgdal-dev gdal-bin ffmpeg \
    python3-numpy python3-scipy python3-rasterio python3-matplotlib python3-pil
```

Check the published outputs in a few seconds. This reads the input checksums, all 131 frames, both deposited GeoTIFFs and the Gyirong time series. Expected whole-area IoU: **0.366725**.


Instrukcja [przygotowania danych i kalibracji SS3 przez Optuna](sciddica_ss3/README.md#preparing-data-and-running-optuna) opisuje limit kroków, zapis badań oraz `--n-jobs` i `--n-cores`.
```bash
./ravaflow/run.sh verify
```

To repeat the simulation, run:

```bash
./ravaflow/run.sh
```

The command compiles the bundled Rev.7 source with the local GRASS libraries, creates a private GRASS mapset, and runs the fixed configuration once on CPU. Each invocation writes to a new directory under `reruns/` and prints its path. Monitor its `nepal.run.log` or `frames/timeline.csv`. The time in the timeline is simulated time in seconds. Allow space for the GRASS working rasters and native solver exports in addition to the portable results. The solver runs in the foreground. An interrupted repeat starts from the beginning in a new directory.

The launcher uses the project’s `.venv/bin/python` if present or the system `/usr/bin/python3` on a fresh checkout. To select the system installation explicitly, use `RAVAFLOW_PYTHON=/usr/bin/python3 ./ravaflow/run.sh`.

## Reconstruction and evaluation

The pre-event terrain comes from Copernicus GLO-30. The mapped inundation and source polygon were digitised from satellite imagery. The four input rasters specify elevation, initial release thickness, maximum entrainable thickness and mapped inundation. Outside the mapped domain the solver extends the nearest valid elevation. Evaluation includes cells of known inundation status outside the release polygon. The erosion limits of 0.5, 1.5 and 3 m are slope-based assumptions. The prescribed release volume of **140 million m³** refers to the modelled mixture on the valley floor.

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
