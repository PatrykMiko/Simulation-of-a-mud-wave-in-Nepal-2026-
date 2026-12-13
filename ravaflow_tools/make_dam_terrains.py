"""
Mapy terenu z zaporami dla SCIDDICA-SS3: 10 układów (S1-S10) x 2 wysokości (10 i 12 m) = 20 rastrów,
plus S0 (teren bez zapór), plik .gpkg z osiami zapór i obszarami oceny oraz tabela scenariuszy.

Uruchomienie (z głównego folderu repo):
    python -m ravaflow_tools.make_dam_terrains --dem copernicus --version v2

Wejścia:
  data/nepal/derived/<wersja>/<dem>/elevation.tif, reference_extent.tif   (teren bazowy S0)
  data/nepal/domain_mask.tif                                              (obszar roboczy)
  data/nepal/vector/nepal_vectors.gpkg, warstwa `rzeka`                   (oś rzeki, w dół rzeki lub odwrotnie)
  data/nepal/source/source_v1.gpkg, warstwa `zrodlo`                      (polygon źródła)
  data/nepal/dams/granice.gpkg, warstwa `granice`                         (4 punkty na rzece: B0, B1, B2, B3)
  data/nepal/dams/przejscie.gpkg, warstwa `przejscie`                     (polygon: przejście + zabudowa)

Wyjście: data/nepal/dams/<dem>/ (S0.tif, S1_10m.tif ... S10_12m.tif, zapory_obszary.gpkg, scenariusze.csv)

Wymaga: numpy, rasterio, geopandas (shapely).
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
NEPAL = ROOT / "data" / "nepal"
EPSG = 32645


# ===================================================== geometria linii (numpy)
def prep_line(coords) -> tuple[np.ndarray, np.ndarray]:
    """Usuwa powtórzone punkty, zwraca (współrzędne, skumulowana długość)."""
    c = np.asarray(coords, dtype="float64")[:, :2]
    keep = np.r_[True, np.any(np.diff(c, axis=0) != 0, axis=1)]
    c = c[keep]
    seg = np.hypot(*np.diff(c, axis=0).T)
    return c, np.r_[0.0, np.cumsum(seg)]


def line_point(c: np.ndarray, cum: np.ndarray, s: float) -> np.ndarray:
    s = float(np.clip(s, 0.0, cum[-1]))
    i = int(np.clip(np.searchsorted(cum, s, side="right") - 1, 0, len(c) - 2))
    t = (s - cum[i]) / (cum[i + 1] - cum[i])
    return c[i] + t * (c[i + 1] - c[i])


def line_tangent(c: np.ndarray, cum: np.ndarray, s: float, d: float = 60.0) -> np.ndarray:
    """Jednostkowy wektor kierunku rzeki w punkcie s (z punktów s-d i s+d)."""
    a, b = line_point(c, cum, s - d), line_point(c, cum, s + d)
    v = b - a
    n = np.hypot(*v)
    if n == 0:
        raise ValueError("zerowa długość stycznej")
    return v / n


def project_points(c: np.ndarray, cum: np.ndarray, pts: np.ndarray):
    """Rzutuje punkty (m,2) na linię. Zwraca (chainage [m], odległość od linii [m])."""
    a, ab = c[:-1], np.diff(c, axis=0)
    l2 = (ab ** 2).sum(axis=1)
    seglen = np.sqrt(l2)
    chunk = max(500, int(3e6 / len(a)))
    ch = np.empty(len(pts))
    dist = np.empty(len(pts))
    for i in range(0, len(pts), chunk):
        p = pts[i:i + chunk]
        t = np.clip(((p[:, None, :] - a[None]) * ab[None]).sum(axis=2) / l2[None], 0.0, 1.0)
        proj = a[None] + t[..., None] * ab[None]
        d2 = ((p[:, None, :] - proj) ** 2).sum(axis=2)
        k = d2.argmin(axis=1)
        r = np.arange(len(p))
        ch[i:i + chunk] = cum[k] + t[r, k] * seglen[k]
        dist[i:i + chunk] = np.sqrt(d2[r, k])
    return ch, dist


def smooth_line(c: np.ndarray, cum: np.ndarray, window: float, step: float = 20.0) -> np.ndarray:
    """Wygładza ręcznie rysowaną linię (średnia ruchoma w oknie `window` m), końce bez zmian.
    Dzięki temu kierunek zapór zmienia się łagodnie, a sąsiednie zapory nie zbiegają się na załamaniach."""
    if window <= step:
        return c
    n = max(int(cum[-1] // step), 2)
    sv = np.linspace(0.0, cum[-1], n + 1)
    pts = np.column_stack([np.interp(sv, cum, c[:, 0]), np.interp(sv, cum, c[:, 1])])
    k = int(round(window / step)) // 2
    cs = np.vstack([[0.0, 0.0], np.cumsum(pts, axis=0)])
    out = pts.copy()
    for i in range(len(pts)):
        w = min(k, i, len(pts) - 1 - i)
        out[i] = (cs[i + w + 1] - cs[i - w]) / (2 * w + 1)
    return out


# ================================================= zbiory zapór (zagnieżdżone)
def drop_third(lst):
    return [x for i, x in enumerate(lst) if i % 3 != 2]


def every_second(lst):
    return lst[1::2]


def evenly(b_start: float, b_end: float, n: int):
    """n równomiernie rozmieszczonych pozycji (chainage) w odcinku, z połową odstępu od granic."""
    return [b_start + (k + 0.5) / n * (b_end - b_start) for k in range(n)]


def scenario_sets():
    """Zwraca (definicje serii, scenariusze). Definicje: id -> (odcinek, indeks k, N w serii)."""
    G = [f"G{i:02d}" for i in range(1, 31)]      # 30 zapór w górnym (seria S1-S3, S7, S9)
    M = [f"M{i:02d}" for i in range(1, 11)]      # 10 w środkowym (S4)
    L = [f"L{i:02d}" for i in range(1, 11)]      # 10 w dolnym (S5)
    DG = [f"DG{i:02d}" for i in range(1, 13)]    # rozłożone: 12 / 9 / 9 (S10)
    DM = [f"DM{i:02d}" for i in range(1, 10)]
    DL = [f"DL{i:02d}" for i in range(1, 10)]
    series = {"gorny": G, "srodkowy_S4": M, "dolny_S5": L, "D_gorny": DG, "D_srodkowy": DM, "D_dolny": DL}

    S7 = drop_third(G)
    S3 = every_second(S7)
    S2 = every_second(S3)
    S1 = [S2[len(S2) // 2]]
    S8 = drop_third(DG) + drop_third(DM) + drop_third(DL)
    S6 = every_second(drop_third(DG)) + every_second(drop_third(DM)) + every_second(drop_third(DL))
    sc = {"S1": S1, "S2": S2, "S3": S3, "S4": M, "S5": L, "S6": S6, "S7": S7, "S8": S8,
          "S9": G, "S10": DG + DM + DL}
    return series, sc


# ======================================================== budowa jednej zapory
def build_dam(dem, domain, x0, y0, cell, P, t, height, width=60.0, kmax=2000.0, bed_radius=150.0,
              n_stop=2, ref=None, ext_radius=500.0):
    """Zapora w poprzek doliny w pobliżu punktu rzeki P (kierunek rzeki t) z poziomą koroną.

    1. Dno = minimum terenu w pasie o szerokości `width` (wzdłuż rzeki). Jeśli podano `ref` (raster
       obserwowanego zasięgu fali, 1 = zasięg) i w pasie są komórki zasięgu do `ext_radius` od P, szukamy
       w nich (talweg wg zdjęć, odporny na przesunięcie osi rzeki); inaczej do `bed_radius` od P.
       Korona = dno + height.
    2. Od komórki dna (talwegu) w obie strony podnoszone są do korony komórki pasa, aż teren (minimum
       w pasie) przez `n_stop` kolejnych komórek jest >= korony. Jeśli podano `ref`, zapora nie może się
       skończyć przed najdalszą komórką obserwowanego zasięgu fali w pasie (do `ext_radius` od talwegu),
       więc obejmuje cały tor fali także tam, gdzie wcześniej trafia się taras lub odsłonięta ławica.
       Poza obszarem roboczym teren traktowany jest jak ściana, ale zapora jest wtedy oznaczona jako otwarta.
    Zwraca słownik: bed, crest, a_bed (przesunięcie talwegu od P w poprzek), rows, cols, jL, jR, closed, reason.
    """
    nrow, ncol = dem.shape
    R = int(np.ceil((kmax + width) / cell)) + 2
    cc = int(np.floor((P[0] - x0) / cell))
    rr = int(np.floor((y0 - P[1]) / cell))
    r0, r1 = max(rr - R, 0), min(rr + R + 1, nrow)
    c0, c1 = max(cc - R, 0), min(cc + R + 1, ncol)
    rows, cols = np.mgrid[r0:r1, c0:c1]
    dx = x0 + (cols + 0.5) * cell - P[0]
    dy = y0 - (rows + 0.5) * cell - P[1]
    along = dx * t[0] + dy * t[1]
    across = -dx * t[1] + dy * t[0]
    strip = np.abs(along) <= width / 2.0
    win = dem[r0:r1, c0:c1]
    dom = domain[r0:r1, c0:c1]

    cand = strip & dom & (np.abs(across) <= bed_radius)
    used_ext = False
    if ref is not None:
        cand_ext = strip & dom & (ref[r0:r1, c0:c1] == 1) & (np.abs(across) <= ext_radius)
        if cand_ext.any():
            cand, used_ext = cand_ext, True
    if not cand.any():
        raise ValueError("punkt rzeki poza obszarem roboczym")
    k_min = np.argmin(np.where(cand, win, np.inf))
    bed = float(win.ravel()[k_min])
    a_bed = float(across.ravel()[k_min])
    crest = bed + height
    ac = across - a_bed

    nb = int(kmax / cell) + 3
    res, out_r, out_c = {}, [], []
    for side in ("R", "L"):
        sel = strip & ((ac >= 0.0) if side == "R" else (ac < 0.0))
        j = np.minimum(np.floor(np.abs(ac[sel]) / cell).astype(int), nb - 1)
        val = np.where(dom[sel], win[sel], np.inf)
        cnt = np.zeros(nb, dtype=int)
        has_out = np.zeros(nb, dtype=bool)
        tmp = np.full(nb, np.inf)
        np.minimum.at(tmp, j, val)
        np.add.at(cnt, j, 1)
        np.logical_or.at(has_out, j, ~dom[sel])
        minv = np.where(cnt > 0, tmp, np.nan)
        k_start = 0
        if ref is not None:
            e = sel & (ref[r0:r1, c0:c1] == 1) & (np.abs(ac) <= ext_radius)
            if e.any():
                k_start = int(np.floor(np.abs(ac[e]) / cell).max()) + 1
        stop = None
        for k in range(k_start, nb - n_stop + 1):
            seg = minv[k:k + n_stop]
            if not np.isnan(seg).any() and np.all(seg >= crest):
                stop = k
                break
        if stop is None:
            stop, reason = nb - 1, "kmax"
        else:
            reason = "krawedz_obszaru" if has_out[stop:stop + n_stop].any() else "teren"
        raise_sel = sel & (np.floor(np.abs(ac) / cell).astype(int) < stop) & dom & (win < crest)
        out_r.append(rows[raise_sel])
        out_c.append(cols[raise_sel])
        res[side] = (stop, reason)
    jL, rL = res["L"]
    jR, rR = res["R"]
    return {"bed": bed, "crest": crest, "a_bed": a_bed, "used_ext": used_ext,
            "rows": np.concatenate(out_r), "cols": np.concatenate(out_c),
            "jL": jL, "jR": jR, "closed": rL == "teren" and rR == "teren",
            "reason": f"L:{rL}, R:{rR}"}


def assemble(base32, members, dam_cells, dam_info, h, idx, domain):
    """Składa raster scenariusza. Zwraca (raster, mapa id zapór, scalone pary, czy kontrole OK)."""
    arr = base32.copy()
    idmap = np.zeros(base32.shape, dtype=np.int16)
    for ident in members:
        d = dam_cells[(ident, h)]
        crest = np.float32(d["crest"])
        arr[d["rows"], d["cols"]] = np.maximum(arr[d["rows"], d["cols"]], crest)
        idmap[d["rows"], d["cols"]] = idx[ident]
    changed = arr != base32
    present = {k for k in np.unique(idmap).tolist() if k > 0}
    merged = merged_pairs(idmap)
    ok = bool((arr >= base32).all() and not (changed & ~domain).any()
              and len(present) == len(members) and not merged
              and np.array_equal(changed, idmap > 0))
    return arr, idmap, merged, ok


# =================================================================== kontrole
def merged_pairs(idmap: np.ndarray):
    """Pary różnych zapór stykających się (sąsiedztwo 8-komórkowe): scalone bariery."""
    pairs = set()
    for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
        a = idmap[: idmap.shape[0] - dy, max(0, -dx): idmap.shape[1] - max(0, dx)]
        b = idmap[dy:, max(0, dx): idmap.shape[1] - max(0, -dx)]
        m = (a > 0) & (b > 0) & (a != b)
        for u, v in set(zip(a[m].tolist(), b[m].tolist())):
            pairs.add((min(u, v), max(u, v)))
    return sorted(pairs)


def to_multi(g):
    from shapely.geometry import MultiPolygon
    return MultiPolygon([g]) if g.geom_type == "Polygon" else g


def min_gap_cells(idmap: np.ndarray, maxd: int = 3):
    """Najmniejsza przerwa (w komórkach) między różnymi zaporami: 0 = stykają się, None = więcej niż maxd-1."""
    H, W = idmap.shape
    for d in range(1, maxd + 1):
        for dy in range(0, d + 1):
            for dx in range(-d, d + 1):
                if max(abs(dy), abs(dx)) != d or (dy == 0 and dx <= 0):
                    continue
                a = idmap[: H - dy, max(0, -dx): W - max(0, dx)]
                b = idmap[dy:, max(0, dx): W - max(0, -dx)]
                if np.any((a > 0) & (b > 0) & (a != b)):
                    return d - 1
    return None


# ====================================================================== główny
def main() -> int:
    import geopandas as gpd
    import rasterio
    from rasterio.features import shapes
    from shapely.geometry import LineString, Point, shape
    from shapely.ops import linemerge, unary_union

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--dem", default="copernicus", choices=("copernicus", "alos", "srtm"))
    ap.add_argument("--version", default="v2", help="wersja danych bazowych w data/nepal/derived/")
    ap.add_argument("--heights", type=float, nargs="+", default=[10.0, 12.0])
    ap.add_argument("--width", type=float, default=60.0, help="szerokość zapory wzdłuż rzeki [m]")
    ap.add_argument("--gap-cells", type=int, default=2, help="min. przerwa między zaporami [komórki]")
    ap.add_argument("--bed-radius", type=float, default=150.0, help="promień szukania dna wokół osi [m]")
    ap.add_argument("--source-gpkg", type=Path, default=NEPAL / "source" / "source_v1.gpkg")
    ap.add_argument("--river-gpkg", type=Path, default=NEPAL / "vector" / "nepal_vectors.gpkg")
    ap.add_argument("--river-layer", default="rzeka")
    ap.add_argument("--smooth", type=float, default=400.0,
                    help="okno wygładzania osi rzeki [m] (0 = bez wygładzania)")
    args = ap.parse_args()

    base_dir = NEPAL / "derived" / args.version / args.dem
    out_dir = NEPAL / "dams" / args.dem
    out_dir.mkdir(parents=True, exist_ok=True)
    gpkg = out_dir / "zapory_obszary.gpkg"
    if gpkg.exists():
        try:
            gpkg.unlink()
        except PermissionError:
            raise SystemExit(f"Plik {gpkg} jest otwarty w innym programie (QGIS?). Usuń z projektu warstwy "
                             "'zapory_obszary — ...' albo zamknij QGIS i uruchom ponownie.")

    # ---------- teren bazowy
    with rasterio.open(base_dir / "elevation.tif") as f:
        base = f.read(1).astype("float64")
        profile = f.profile.copy()
        tr = f.transform
    with rasterio.open(base_dir / "reference_extent.tif") as f:
        ref = f.read(1)
    with rasterio.open(NEPAL / "domain_mask.tif") as f:
        domain = f.read(1) == 1
    cell, x0, y0 = tr.a, tr.c, tr.f
    assert abs(tr.e + cell) < 1e-9 and cell == 30.0, "oczekiwana siatka 30 m, north-up"
    print(f"[1] Teren bazowy: {base_dir.name}, siatka {base.shape[1]}x{base.shape[0]}, komórka {cell:g} m")

    # ---------- wektory
    def rd(path, layer):
        g = gpd.read_file(path, layer=layer).to_crs(epsg=EPSG)
        g = g[g.geometry.notna() & ~g.geometry.is_empty]
        if len(g) == 0:
            raise SystemExit(f"Warstwa '{layer}' w {path} jest pusta.")
        return g

    river_gdf = rd(args.river_gpkg, args.river_layer)
    src_gdf = rd(args.source_gpkg, "zrodlo")
    gran_gdf = rd(NEPAL / "dams" / "granice.gpkg", "granice")
    cross_gdf = rd(NEPAL / "dams" / "przejscie.gpkg", "przejscie")

    lines = []
    for g in river_gdf.geometry:
        lines.extend(list(g.geoms) if g.geom_type == "MultiLineString" else [g])
    geom = linemerge(lines) if len(lines) > 1 else lines[0]
    if geom.geom_type != "LineString":
        raise SystemExit("Oś rzeki nie jest jedną ciągłą linią: połącz ją w QGIS (Wektor -> Narzędzia "
                         "geoprocesingu -> Połącz...) albo napraw przerwy.")
    c, cum = prep_line(list(geom.coords))
    src_u = src_gdf.geometry.union_all() if hasattr(src_gdf.geometry, "union_all") else src_gdf.geometry.unary_union
    src_c = np.array(src_u.centroid.coords[0])
    if np.hypot(*(src_c - c[-1])) < np.hypot(*(src_c - c[0])):
        c, cum = prep_line(c[::-1])
        print("  oś rzeki odwrócona: teraz biegnie od źródła w dół rzeki")
    if args.smooth > 0:
        l_before = cum[-1]
        c, cum = prep_line(smooth_line(c, cum, args.smooth))
        print(f"  oś wygładzona oknem {args.smooth:g} m: długość {l_before / 1000:.2f} -> {cum[-1] / 1000:.2f} km")
    L_total = cum[-1]
    s_src = float(project_points(c, cum, src_c[None])[0][0])
    print(f"[2] Oś rzeki: {L_total / 1000:.1f} km; źródło na ok. {s_src / 1000:.2f} km od początku linii")

    # granice odcinków B0..B3
    gp = np.array([[p.x, p.y] for p in gran_gdf.geometry.centroid])
    if len(gp) != 4:
        raise SystemExit(f"Warstwa 'granice' ma {len(gp)} punktów, a ma mieć dokładnie 4 (B0, B1, B2, B3).")
    gch, gdist = project_points(c, cum, gp)
    order = np.argsort(gch)
    B = gch[order]
    for i, k in enumerate(order):
        print(f"  B{i}: {B[i] / 1000:.2f} km od początku linii (punkt {gdist[k]:.0f} m od osi rzeki)")
        if gdist[k] > 300:
            print(f"  UWAGA: punkt B{i} leży {gdist[k]:.0f} m od osi rzeki, postaw go bliżej")
    if B[0] < s_src + 500:
        print(f"  UWAGA: B0 jest tylko {(B[0] - s_src):.0f} m poniżej środka źródła; zapory powinny być "
              "poniżej strefy początkowej")
    sec = {"gorny": (B[0], B[1]), "srodkowy": (B[1], B[2]), "dolny": (B[2], B[3])}
    for k, (a, b) in sec.items():
        print(f"  odcinek {k}: {(b - a) / 1000:.2f} km")

    # ---------- pozycje zapór
    series, scen = scenario_sets()
    min_spacing = args.width + args.gap_cells * cell
    positions = {}          # id -> (odcinek, chainage)
    plan = (("gorny", "gorny", 30), ("srodkowy_S4", "srodkowy", 10), ("dolny_S5", "dolny", 10),
            ("D_gorny", "gorny", 12), ("D_srodkowy", "srodkowy", 9), ("D_dolny", "dolny", 9))
    errors = []
    for key, sname, n in plan:
        a, b = sec[sname]
        sp = (b - a) / n
        if sp < min_spacing:
            errors.append(f"odcinek {sname}: {n} zapór daje odstęp {sp:.0f} m (min. {min_spacing:.0f} m); "
                          f"maks. {int((b - a) // min_spacing)} zapór")
        for ident, s in zip(series[key], evenly(a, b, n)):
            positions[ident] = (sname, s)
    if errors:
        raise SystemExit("Za krótkie odcinki:\n  " + "\n  ".join(errors) +
                         "\nPrzesuń punkty B0-B3 (wydłuż odcinki) i uruchom ponownie.")
    print(f"[3] Pozycje zapór: {len(positions)} unikalnych osi")

    # ---------- budowa zapór dla każdej wysokości
    ids = sorted(positions)
    dam_info, dam_cells = {}, {}
    for ident in ids:
        sname, s = positions[ident]
        P = line_point(c, cum, s)
        t = line_tangent(c, cum, s)
        rr_ = int(np.floor((y0 - P[1]) / cell))
        cc_ = int(np.floor((P[0] - x0) / cell))
        info = {"odcinek": sname, "chainage_m": s, "x": P[0], "y": P[1], "t": t,
                "os_w_zasiegu": int(ref[rr_, cc_] == 1)}
        for h in args.heights:
            d = build_dam(base, domain, x0, y0, cell, P, t, h, width=args.width,
                          bed_radius=args.bed_radius, ref=ref)
            dam_cells[(ident, h)] = d
            info["dno_m"] = d["bed"]
            info["a_bed"] = d["a_bed"]
            info["talweg_z_zasiegu"] = int(d["used_ext"])
            info[f"przecina_zasieg_{h:g}"] = int((ref[d["rows"], d["cols"]] == 1).any())
            info[f"korona_{h:g}_m"] = d["crest"]
            info[f"dl_{h:g}_m"] = (d["jL"] + d["jR"]) * cell
            info[f"zamknieta_{h:g}"] = int(d["closed"])
            info[f"powod_{h:g}"] = d["reason"]
        dam_info[ident] = info
    n_open = sum(1 for i in ids for h in args.heights if not dam_cells[(i, h)]["closed"])
    for sname in ("gorny", "srodkowy", "dolny"):
        for h in args.heights:
            dl = [dam_info[i][f"dl_{h:g}_m"] for i in ids if dam_info[i]["odcinek"] == sname]
            nc = [len(dam_cells[(i, h)]["rows"]) for i in ids if dam_info[i]["odcinek"] == sname]
            print(f"  długość zapór {h:g} m, odcinek {sname}: mediana {np.median(dl):.0f} m "
                  f"(min {min(dl):.0f}, maks. {max(dl):.0f}), podniesionych komórek na zaporę: mediana {np.median(nc):.0f}")
    n_axoff = sum(1 for i in ids if not dam_info[i]["os_w_zasiegu"])
    n_noext = [i for i in ids for h in args.heights if not dam_info[i][f"przecina_zasieg_{h:g}"]]
    shift = np.array([abs(dam_info[i]["a_bed"]) for i in ids])
    print(f"  zapory otwarte (nie zamykają doliny): {n_open} z {len(ids) * len(args.heights)}")
    print(f"  oś rzeki poza zasięgiem fali w punkcie zapory: {n_axoff} z {len(ids)}; talweg szukany w zasięgu "
          f"fali: {sum(dam_info[i]['talweg_z_zasiegu'] for i in ids)} z {len(ids)}")
    print(f"  przesunięcie talwegu względem osi rzeki: mediana {np.median(shift):.0f} m, maks. {shift.max():.0f} m")
    for i in ids:
        for h in args.heights:
            if not dam_cells[(i, h)]["closed"]:
                print(f"  UWAGA: {i} ({h:g} m): {dam_cells[(i, h)]['reason']}")
    for i in sorted(set(n_noext)):
        print(f"  UWAGA: zapora {i} nie przecina obserwowanego zasięgu fali (nie blokuje toru fali)")

    # ---------- rastry scenariuszy
    print("[4] Rastry scenariuszy")
    profile.update(dtype="float32", nodata=None, compress="deflate")
    base32 = base.astype("float32")
    with rasterio.open(out_dir / "S0.tif", "w", **profile) as dst:
        dst.write(base32, 1)
    idx = {ident: k + 1 for k, ident in enumerate(ids)}
    problems = 0
    for sname, members in scen.items():
        for h in args.heights:
            arr, idmap, merged, ok = assemble(base32, members, dam_cells, dam_info, h, idx, domain)
            present = {k for k in np.unique(idmap).tolist() if k > 0}
            n_open_s = sum(1 for m in members if not dam_cells[(m, h)]["closed"])
            n_miss = sum(1 for m in members if not dam_info[m][f"przecina_zasieg_{h:g}"])
            status = "OK" if ok and n_open_s == 0 and n_miss == 0 else "UWAGA"
            problems += status != "OK"
            gap = min_gap_cells(idmap)
            gap_txt = f"{gap * cell:.0f} m" if gap is not None else f">= {3 * cell:.0f} m"
            msg = (f"  {sname}_{h:g}m: {len(members)} zapór, odrębnych barier {len(present)}, "
                   f"min. przerwa {gap_txt}")
            if merged:
                inv = {v: k for k, v in idx.items()}
                msg += f", SCALONE: {[(inv[a], inv[b]) for a, b in merged][:5]}"
            if n_open_s:
                msg += f", otwartych {n_open_s}"
            if n_miss:
                msg += f", omijających tor fali {n_miss}"
            print(f"{msg} [{status}]")
            with rasterio.open(out_dir / f"{sname}_{h:g}m.tif", "w", **profile) as dst:
                dst.write(arr, 1)

    # ---------- obszary oceny
    print("[5] Obszary oceny")
    rr_i, cc_i = np.nonzero(domain)
    pts = np.column_stack([x0 + (cc_i + 0.5) * cell, y0 - (rr_i + 0.5) * cell])
    ch_cells, _ = project_points(c, cum, pts)
    lab = np.zeros(base.shape, dtype="int16")
    lab[rr_i, cc_i] = np.digitize(ch_cells, B).astype("int16")
    names = {1: "gorny", 2: "srodkowy", 3: "dolny", 4: "wspolny_odcinek_ponizej_zapor"}
    area_rows = []
    for val, nm in names.items():
        polys = [shape(g) for g, v in shapes(lab, mask=(lab == val).astype("uint8"), transform=tr) if v == val]
        if polys:
            area_rows.append({"nazwa": nm, "geometry": to_multi(unary_union(polys))})
    area_rows.append({"nazwa": "przejscie_Gyirong_Rasuwagadhi",
                      "geometry": to_multi(unary_union(list(cross_gdf.geometry)))})
    areas = gpd.GeoDataFrame(area_rows, crs=EPSG)
    areas["pole_km2"] = areas.geometry.area / 1e6

    # ---------- gpkg
    rows = []
    for ident in ids:
        inf = dam_info[ident]
        n = np.array([-inf["t"][1], inf["t"][0]])
        P = np.array([inf["x"], inf["y"]]) + n * inf["a_bed"]      # punkt talwegu
        hmax = max(args.heights)
        dmax = dam_cells[(ident, hmax)]
        line = LineString([P - n * (dmax["jL"] * cell), P + n * (dmax["jR"] * cell)])
        row = {"dam_id": ident, "odcinek": inf["odcinek"], "chainage_m": round(inf["chainage_m"], 1),
               "dno_m": round(inf["dno_m"], 1), "os_w_zasiegu": inf["os_w_zasiegu"],
               "talweg_z_zasiegu": inf["talweg_z_zasiegu"], "przesun_talwegu_m": round(inf["a_bed"], 0),
               "scenariusze": ",".join(s for s, m in scen.items() if ident in m), "geometry": line}
        for h in args.heights:
            row[f"korona_{h:g}_m"] = round(inf[f"korona_{h:g}_m"], 1)
            row[f"dl_{h:g}_m"] = inf[f"dl_{h:g}_m"]
            row[f"zamknieta_{h:g}"] = inf[f"zamknieta_{h:g}"]
            row[f"przecina_zasieg_{h:g}"] = inf[f"przecina_zasieg_{h:g}"]
        rows.append(row)
    gpd.GeoDataFrame(rows, crs=EPSG).to_file(gpkg, layer="zapory", driver="GPKG")
    areas.to_file(gpkg, layer="obszary_oceny", driver="GPKG")
    river_line = LineString(c)
    gpd.GeoDataFrame([{"opis": "oś rzeki, kierunek: od źródła w dół rzeki", "geometry": river_line}],
                     crs=EPSG).to_file(gpkg, layer="os_rzeki", driver="GPKG")
    src_gdf[["geometry"]].assign(opis="obszar źródłowy").to_file(gpkg, layer="zrodlo", driver="GPKG")
    gpd.GeoDataFrame([{"nazwa": f"B{i}", "chainage_m": round(float(B[i]), 1),
                       "geometry": Point(line_point(c, cum, B[i]))} for i in range(4)],
                     crs=EPSG).to_file(gpkg, layer="granice_odcinkow", driver="GPKG")

    with open(out_dir / "scenariusze.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["scenariusz", "gorny", "srodkowy", "dolny", "razem", "wysokosci_m", "pliki", "dam_id"])
        for sname, members in scen.items():
            cnt = {k: sum(1 for m in members if positions[m][0] == k) for k in sec}
            w.writerow([sname, cnt["gorny"], cnt["srodkowy"], cnt["dolny"], len(members),
                        "/".join(f"{h:g}" for h in args.heights),
                        " ".join(f"{sname}_{h:g}m.tif" for h in args.heights), " ".join(members)])

    print(f"\nGotowe: {out_dir}")
    print(f"  rastrów: {len(scen) * len(args.heights)} + S0, scenariuszy z uwagami: {problems}")
    print("  gpkg: zapory_obszary.gpkg (warstwy: zapory, obszary_oceny, os_rzeki, zrodlo, granice_odcinkow)")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())