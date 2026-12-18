"""Sparse movie frames, spatial evaluation and publication outputs."""
import csv
import json
from pathlib import Path
import tempfile

import numpy as np

from .constants import GRAVITY
from .simulation import FOOTPRINT_THRESHOLD, score_footprint
from .visualize import _hex_lookup
from ravaflow_tools import metrics as M


class MovieFrames:
    def __init__(self, scene, end_s):
        self.scene = scene
        self.end_s = end_s
        self.terrain = np.flatnonzero(scene.domain)
        self.times = []
        self.iou = []
        self.offsets = [0]
        self.indices = []
        self.depth = []
        self.speed = []

    def observe(self, model):
        if model.time % 120 and model.time != self.end_s:
            return
        h = model.thickness.ravel()[self.terrain]
        wet = h >= FOOTPRINT_THRESHOLD
        idx = self.terrain[wet]
        self.indices.append(idx.astype(np.int32))
        self.depth.append(h[wet].astype(np.float32))
        self.speed.append(np.sqrt(2 * GRAVITY * np.maximum(model.kinetic_head.ravel()[idx], 0)).astype(np.float32))
        self.times.append(model.time)
        self.offsets.append(self.offsets[-1] + idx.size)
        self.iou.append(score_footprint(self.scene, model.max_thickness >= FOOTPRINT_THRESHOLD))

    def arrays(self):
        return dict(frame_times=self.times, frame_iou=self.iou, frame_offsets=self.offsets,
                    frame_indices=np.concatenate(self.indices), frame_depth=np.concatenate(self.depth),
                    frame_speed=np.concatenate(self.speed))


def export_native_comparison(dest, archive, scene, geo):
    """Score and draw saved inundation on the solver hexagons outside the source."""
    from matplotlib.collections import PolyCollection
    from matplotlib.figure import Figure
    from matplotlib.patches import Patch

    metrics_path = dest / "metrics.json"
    report = json.loads(metrics_path.read_text())
    key = "comparison_native_hex_outside_source"
    if key in report and report.get("publication_metric") == "comparison_square_30m_outside_source" and (dest / "extent_native.png").exists():
        return
    wet = np.zeros(scene.reference.shape, dtype=bool)
    with np.load(archive) as saved:
        # MovieFrames stores precisely the cells reaching the threshold in each frame.
        wet.ravel()[saved["frame_indices"]] = True
    valid = scene.evaluation_mask & (scene.thickness == 0)
    ref = scene.reference
    counts = M.confusion(wet, ref, valid)
    union = counts["tp"] + counts["fp"] + counts["fn"]
    iou = counts["tp"] / union if union else None
    cell_area = float(1.5 * np.sqrt(3) * scene.pc**2)
    report[key] = dict(**counts, jaccard=iou, hex_side_m=scene.pc, cell_area_m2=cell_area,
                       threshold_m=FOOTPRINT_THRESHOLD, frame_interval_s=120)
    report["publication_metric"] = "comparison_square_30m_outside_source"

    fig = Figure(figsize=(7, 6), layout="constrained")
    ax = fig.subplots()
    angles = np.deg2rad(30 + 60 * np.arange(6))
    vertices = scene.pc * np.column_stack((np.cos(angles), np.sin(angles)))
    legend = []
    for mask, label, colour in [(wet & ref, "Overlap", "#298554"),
                                (wet & ~ref, "Simulated only", "#d05b26"),
                                (~wet & ref, "Mapped only", "#3276ae")]:
        r, q = np.nonzero(valid & mask)
        centres = np.column_stack((geo["origin_e"] + np.sqrt(3) * scene.pc * (q + r / 2),
                                   geo["origin_n"] - 1.5 * scene.pc * r))
        ax.add_collection(PolyCollection(centres[:, None, :] + vertices, facecolors=colour,
                                         edgecolors="none", antialiased=False))
        legend.append(Patch(color=colour, label=label))
    ax.autoscale()
    ax.set_aspect("equal")
    ax.ticklabel_format(useOffset=False, style="plain")
    ax.set(xlabel="UTM easting (m)", ylabel="UTM northing (m)",
           title=f"SCIDDICA-SS3 inundation on the native hex grid ({scene.pc:g} m side)")
    ax.legend(handles=legend, loc="best")
    with tempfile.TemporaryDirectory(dir=dest) as tmp:
        png = Path(tmp) / "extent_native.png"
        fig.savefig(png, dpi=180)
        png.replace(dest / png.name)
        metrics = Path(tmp) / "metrics.json"
        metrics.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        metrics.replace(metrics_path)


def square_comparison_grid(scene, geo, source):
    ref, rm = M.read_raster(source / "reference_extent.tif")
    release, sm = M.read_raster(source / "release_height.tif")
    meta = rm
    if not M.same_grid(rm, sm):
        raise ValueError("Incompatible source rasters")
    obs, known = M.reference_masks(ref, rm)
    n, w = obs.shape
    cs = meta["cellsize"]
    x, y = meta["xll"], meta["yll"]
    extent = (x, x + w * cs, y, y + n * cs)
    centres = (extent[0]+cs/2, extent[1]-cs/2, extent[2]+cs/2, extent[3]-cs/2)
    ri, qi, inside, _, _ = _hex_lookup(scene.domain.shape, scene.pc,
                                      (geo["origin_e"], geo["origin_n"]), centres,
                                      image_shape=obs.shape)
    valid = inside & scene.domain[ri, qi]
    index = np.ravel_multi_index((ri, qi), scene.domain.shape)
    # Use the same observed mask and release exclusion as the r.avaflow map.
    evaluation = known & (release == 0)
    return meta, extent, valid, index, obs, evaluation


def square_frame_iou(scene, comparison, frame_indices):
    _, _, valid, index, obs, evaluation = comparison
    wet = np.zeros(scene.domain.size, dtype=bool)
    for indices in frame_indices:
        wet[indices] = True
    counts = M.confusion(valid & wet[index], obs, evaluation)
    union = counts["tp"] + counts["fp"] + counts["fn"]
    if not union:
        raise ValueError("Empty footprint union on the comparison grid")
    return counts["tp"] / union


def square_iou_series(comparison, indices, offsets):
    """Cumulative IoU on the common grid, counting each square pixel once."""
    _, _, valid, index, obs, evaluation = comparison
    known = valid & evaluation
    # Pre-count known mapped and unmapped square pixels per hexagon.
    # A mapped pixel outside the valid model domain remains a false negative.
    size = max(int(index.max()), int(indices.max(initial=0))) + 1
    mapped = np.bincount(index[known & obs], minlength=size)
    dry = np.bincount(index[known & ~obs], minlength=size)
    union = np.count_nonzero(evaluation & obs)
    overlap = 0
    scores = []
    for start, stop in zip(offsets[:-1], offsets[1:], strict=True):
        ids = indices[start:stop]
        # MovieFrames stores each wet hexagon once per output time.
        overlap += mapped[ids].sum()
        union += dry[ids].sum()
        mapped[ids] = dry[ids] = 0
        scores.append(overlap / union if union else np.nan)
    return np.asarray(scores)


def render_results(out, diagnostics, scene, geo, source, spec):
    """Render a finished run from its saved arrays into its own output directory."""
    from matplotlib import animation, colors, patches, ticker
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    import rasterio
    from rasterio.transform import from_origin

    archive = out / "frames.npz"
    comparison = square_comparison_grid(scene, geo, source)
    meta, extent, valid, index, obs, evaluation = comparison
    z, zm = M.read_raster(source / "elevation.tif")
    if not M.same_grid(meta, zm):
        raise ValueError("Incompatible elevation grid")
    n, w = z.shape
    x, _, y, _ = extent
    cs = meta["cellsize"]
    point, = spec["points"]
    bg = np.ma.masked_where(~valid, z)
    transform = from_origin(x, extent[3], cs, cs)
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        stage = Path(tmp) / "outputs"
        stage.mkdir()
        def plot_map(title, stride=1, image_extent=extent):
            fig = Figure(figsize=(7, 6), layout="constrained")
            FigureCanvasAgg(fig)
            ax = fig.subplots()
            ax.imshow(bg[::stride, ::stride], extent=image_extent, cmap="Greys",
                      alpha=.55, interpolation="nearest")
            ax.plot(point["x"], point["y"], marker="o", markersize=5,
                    markerfacecolor="none", markeredgecolor="black")
            ax.annotate("Gyirong", (point["x"], point["y"]), xytext=(5, 3),
                        textcoords="offset points", fontsize=8)
            ax.set(xlim=extent[:2], ylim=extent[2:], title=title,
                   xlabel="UTM easting (m)", ylabel="UTM northing (m)")
            ax.ticklabel_format(useOffset=False, style="plain")
            ax.xaxis.set_major_locator(ticker.MaxNLocator(5))
            return fig, ax

        def write_tif(name, field):
            data = np.where(valid, field.ravel()[index], -9999).astype("float32")
            with rasterio.open(stage / name, "w", driver="GTiff", width=w, height=n,
                               count=1, crs=spec["crs"], transform=transform,
                               dtype="float32", nodata=-9999, compress="deflate") as ds:
                ds.write(data, 1)
            return data

        with np.load(archive) as saved:
            times, offsets = saved["frame_times"], saved["frame_offsets"]
            ids, depths, speeds = saved["frame_indices"], saved["frame_depth"], saved["frame_speed"]
            peak, final = saved["max_thickness"], saved["final_thickness"]
            sampled_peak = np.zeros(peak.size, dtype="float32")
            sampled_speed = np.zeros_like(sampled_peak)
            np.maximum.at(sampled_peak, ids, depths)
            np.maximum.at(sampled_speed, ids, speeds)
            peak_map = write_tif("max_depth.tif", peak)
            write_tif("final_depth.tif", final)
            write_tif("max_speed_frames.tif", sampled_speed)
            sampled_map = write_tif("max_depth_frames.tif", sampled_peak)
            # Known reference cells without a simulated wet cell count as dry.
            sim = sampled_map >= FOOTPRINT_THRESHOLD
            metrics = M.score(sim, obs, evaluation, cs)
            ref, rm = M.read_raster(source / "reference_extent.tif")
            _, known = M.reference_masks(ref, rm)
            sensitivity = dict(
                saved_frames_with_source=M.score(sim, obs, known, cs)["jaccard"],
                saved_frames_without_source=metrics["jaccard"],
                all_steps_without_source=M.score(peak_map >= FOOTPRINT_THRESHOLD,
                                                 obs, evaluation, cs)["jaccard"],
            )
            native = M.confusion(peak >= FOOTPRINT_THRESHOLD, scene.reference, scene.evaluation_mask)
            spatial = {k: v if np.isfinite(v) else None for k, v in metrics.items()}
            for key in ("tp", "fp", "fn"):
                spatial[key + "_km2"] = metrics[key] * cs**2 / 1e6
            trace = saved["dynamics"]
            with (stage / "dynamics.csv").open("w", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(["time_s", "sector_index", "wet_cells", "wet_depth_sum_m",
                                 "depth_speed_sum_m2_s", "wet_depth_weighted_speed_m_s"])
                for t, i, wet, den, num in trace:
                    writer.writerow([t, int(i), int(wet), den, num, num/den if den else ""])

            fig, ax = plot_map("Cumulative inundation compared with mapped extent")
            cat = np.zeros(z.shape, dtype=np.uint8)
            cat[evaluation & sim & obs] = 1
            cat[evaluation & sim & ~obs] = 2
            cat[evaluation & ~sim & obs] = 3
            palette = ["#298554", "#d05b26", "#3276ae"]
            ax.imshow(np.ma.masked_equal(cat, 0), extent=extent, interpolation="nearest",
                      cmap=colors.ListedColormap(palette), vmin=1, vmax=3)
            ax.legend(handles=[patches.Patch(color=c, label=l) for c, l in
                               zip(palette, ["Overlap", "Simulated only", "Mapped only"])],
                      loc="lower right", fontsize=8)
            fig.savefig(stage / "extent.png", dpi=180)
            fig.clear()

            fig, ax = plot_map("Maximum flow depth across solver steps")
            norm = colors.LogNorm(FOOTPRINT_THRESHOLD, max(1., float(peak.max())))
            layer = ax.imshow(np.ma.masked_less(peak_map, FOOTPRINT_THRESHOLD),
                              extent=extent, interpolation="nearest", cmap="viridis", norm=norm)
            fig.colorbar(layer, ax=ax, label="Depth (m)")
            fig.savefig(stage / "max_depth.png", dpi=180)
            fig.clear()

            fig = Figure(figsize=(6, 3.5), layout="constrained")
            ax = fig.subplots()
            ax.plot(times / 3600, saved["frame_iou"], color="#245d82")
            ax.set(xlabel="Time after release (h)", ylabel="Cumulative IoU on the hex grid",
                   ylim=(0, 1))
            fig.savefig(stage / "iou.png", dpi=160)
            fig.clear()
            np.savetxt(stage / "iou.csv", np.column_stack([times, saved["frame_iou"]]),
                       delimiter=",", header="time_s,native_iou", comments="")

            common = square_iou_series(comparison, ids, offsets)
            if not np.isclose(common[-1], spatial["jaccard"]):
                raise ValueError("Common-grid time series disagrees with final footprint")
            np.savetxt(stage / "iou_common.csv", np.column_stack([times, common]),
                       delimiter=",", header="time_s,square_iou", comments="")
            fig = Figure(figsize=(6, 3.5), layout="constrained")
            ax = fig.subplots()
            ax.plot(times / 3600, common, color="#245d82")
            ax.scatter(times[-1] / 3600, common[-1], color="#245d82")
            ax.set(xlabel="Time after release (h)", ylabel="Cumulative IoU on the 30 m grid",
                   ylim=(0, 1))
            fig.savefig(stage / "iou_common.png", dpi=160)
            fig.clear()

            stride = max(1, int(np.ceil(max(z.shape)/800)))
            display = index[::stride, ::stride]
            domain = valid[::stride, ::stride]
            # Use centres of sampled pixels even when the last stride is partial.
            movie_extent = (x + (1-stride)*cs/2, x + ((display.shape[1]-.5)*stride+.5)*cs,
                            extent[3]-((display.shape[0]-.5)*stride+.5)*cs,
                            extent[3]-(1-stride)*cs/2)
            fig, ax = plot_map("SCIDDICA-SS3", stride, movie_extent)
            ax.set_autoscale_on(False)
            field = np.zeros(peak.size, dtype=np.float32)
            layer = ax.imshow(np.ma.masked_all(display.shape), extent=movie_extent, norm=norm,
                              cmap="viridis", interpolation="nearest")
            fig.colorbar(layer, ax=ax, label="Current flow depth (m)")
            fig.canvas.draw()
            fig.set_layout_engine("none")
            if animation.writers.is_available("ffmpeg"):
                writer = animation.FFMpegWriter(fps=5, codec="libx264",
                                                 extra_args=["-pix_fmt", "yuv420p", "-threads", "1"])
                movie = "wave.mp4"
            else:
                writer = animation.PillowWriter(fps=5)
                movie = "wave.gif"
            with writer.saving(fig, stage / movie, dpi=100):
                for i, t in enumerate(times):
                    span = slice(offsets[i], offsets[i+1])
                    field[ids[span]] = depths[span]
                    image = field[display]
                    layer.set_data(np.ma.masked_where(~domain | (image < FOOTPRINT_THRESHOLD), image))
                    ax.set_title(f"SCIDDICA-SS3   |   {t:,.8g} s after release")
                    writer.grab_frame()
                    field[ids[span]] = 0
            fig.clear()
        report = dict(**diagnostics, native_confusion=native, square_30m_iou_sensitivity=sensitivity,
                      comparison_square_30m_outside_source=spatial, movie=movie,
                      frame_interval_s=120, frame_count=len(times), crs=spec["crs"],
                      note="Native IoU includes source and all steps. Square-grid comparison uses "
                           "nearest hex centre, known reference outside source and saved frames.")
        (stage / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        export_native_comparison(stage, archive, scene, geo)
        for path in stage.iterdir():
            path.replace(out / path.name)
