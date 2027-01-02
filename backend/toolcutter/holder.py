"""3D-printable tool holders: a flat toolboard or a Gridfinity bin, with a pocket cut for every placed tool.

The caller sends outlines ALREADY PLACED on the holder (mm, x right, y DOWN, origin = the holder's top-left corner),
so there is one coordinate convention and no transform to get wrong. Everything here is solid modelling with
manifold3d; the result is one watertight STL (z up, y flipped so it reads like the picture when seen from above).

Gridfinity numbers (the public spec): 42 mm pitch; a bin is N*42 - 0.5 mm wide (0.25 mm clearance a side) with
3.75 mm corners; each cell has a foot 4.75 mm tall — 0.8 mm 45-degree chamfer, 1.8 mm straight, 2.15 mm 45-degree
chamfer — growing from 35.6 mm to 41.5 mm; heights come in 7 mm units measured from the bottom of the feet.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

GRID_MM = 42.0
GRID_CLEARANCE_MM = 0.25
GRID_RADIUS_MM = 3.75
FOOT_HEIGHT_MM = 4.75
UNIT_HEIGHT_MM = 7.0
MAGNET_DIAMETER_MM = 6.5
MAGNET_DEPTH_MM = 2.4
MAGNET_OFFSET_MM = 13.0          # from the cell centre, both axes
MIN_WALL_MM = 1.2                # what is left between a pocket and the holder's edge
MAX_SIDE_MM = 1000.0
MAX_UNITS = 12


class HolderError(ValueError):
    pass


def _num(value: Any, what: str, lo: float, hi: float, default: Optional[float] = None) -> float:
    if value is None:
        if default is None:
            raise HolderError(f"{what} is required")
        return default
    try:
        v = float(value)
    except (TypeError, ValueError):
        raise HolderError(f"{what} must be a number") from None
    if not math.isfinite(v) or v < lo or v > hi:
        raise HolderError(f"{what} must be between {lo:g} and {hi:g}")
    return v


def rounded_rect(w: float, h: float, r: float, cx: float = 0.0, cy: float = 0.0, seg: int = 8) -> np.ndarray:
    """Counter-clockwise ring of a w x h rectangle with corner radius r, centred on (cx, cy)."""
    r = max(0.0, min(r, w / 2 - 1e-6, h / 2 - 1e-6))
    if r <= 1e-6:
        return np.array([[cx - w / 2, cy - h / 2], [cx + w / 2, cy - h / 2], [cx + w / 2, cy + h / 2], [cx - w / 2, cy + h / 2]])
    pts = []
    corners = [(cx + w / 2 - r, cy - h / 2 + r, -90), (cx + w / 2 - r, cy + h / 2 - r, 0),
               (cx - w / 2 + r, cy + h / 2 - r, 90), (cx - w / 2 + r, cy - h / 2 + r, 180)]
    for ox, oy, a0 in corners:
        for k in range(seg + 1):
            a = math.radians(a0 + 90.0 * k / seg)
            pts.append([ox + r * math.cos(a), oy + r * math.sin(a)])
    return np.array(pts)


def _ring_at(ring: np.ndarray, z: float) -> np.ndarray:
    return np.column_stack([ring, np.full(len(ring), z)])


def _foot(m3, cx: float, cy: float):
    """One Gridfinity foot under the cell centred on (cx, cy), z = 0 .. 4.75."""
    top = GRID_MM - 2 * GRID_CLEARANCE_MM                      # 41.5
    mid = top - 2 * 2.15                                       # 37.2
    bot = mid - 2 * 0.8                                        # 35.6
    r_top, r_mid, r_bot = GRID_RADIUS_MM, GRID_RADIUS_MM - 2.15, GRID_RADIUS_MM - 2.15 - 0.8
    lower = m3.Manifold.hull_points(np.vstack([
        _ring_at(rounded_rect(bot, bot, r_bot, cx, cy), 0.0),
        _ring_at(rounded_rect(mid, mid, r_mid, cx, cy), 0.8),
        _ring_at(rounded_rect(mid, mid, r_mid, cx, cy), 2.6)]))
    # a slightly SMALLER slice pokes into the body so the union is one solid; a same-size slice would lie exactly in
    # the body's wall and leave zero-area triangles in the STL
    upper = m3.Manifold.hull_points(np.vstack([
        _ring_at(rounded_rect(mid, mid, r_mid, cx, cy), 2.6),
        _ring_at(rounded_rect(top, top, r_top, cx, cy), FOOT_HEIGHT_MM),
        _ring_at(rounded_rect(top - 0.4, top - 0.4, r_top - 0.2, cx, cy), FOOT_HEIGHT_MM + 0.2)]))
    return lower + upper


def _extrude(m3, rings: List[np.ndarray], z0: float, z1: float):
    cs = m3.CrossSection([np.asarray(r, dtype=np.float64) for r in rings], m3.FillRule.EvenOdd)
    return m3.Manifold.extrude(cs, z1 - z0).translate([0.0, 0.0, z0])


def _polygon_rings(poly) -> List[np.ndarray]:
    rings = [np.asarray(poly.exterior.coords)[:-1]]
    rings += [np.asarray(i.coords)[:-1] for i in poly.interiors]
    return rings


def default_depth(thickness_mm: Optional[float]) -> float:
    """Pocket depth when none was typed: half the tool, 5..25 mm — it sits securely and can still be picked up."""
    if not thickness_mm or thickness_mm <= 0:
        return 10.0
    return float(min(25.0, max(5.0, round(thickness_mm * 0.5))))


def units_for(size_mm: float) -> int:
    return max(1, int(math.ceil((size_mm - 1e-6) / GRID_MM)))


def build_holder(spec: Dict[str, Any]) -> Tuple[bytes, Dict[str, Any]]:
    """-> (binary STL, info). See the module docstring for the coordinate convention.

    spec: kind "board" | "gridfinity"; board: width_mm, height_mm, corner_radius_mm; gridfinity: units [nx, ny],
    magnets; both: items [{name, polygon_mm (placed), depth_mm}], clearance_mm, floor_mm, thickness_mm (optional
    total height; grown when the deepest pocket needs more).
    """
    import manifold3d as m3
    import trimesh
    from shapely.geometry import MultiPolygon, Polygon, box
    from shapely.ops import unary_union

    if not isinstance(spec, dict):
        raise HolderError("Send a JSON object")
    kind = spec.get("kind") or "board"
    if kind not in ("board", "gridfinity"):
        raise HolderError('kind must be "board" or "gridfinity"')
    clearance = _num(spec.get("clearance_mm"), "clearance_mm", 0.0, 5.0, 0.6)
    floor = _num(spec.get("floor_mm"), "floor_mm", 0.6, 50.0, 2.0)
    items = spec.get("items")
    if not isinstance(items, list) or not items:
        raise HolderError("Add at least one tool")
    if len(items) > 200:
        raise HolderError("Too many tools for one holder")

    if kind == "gridfinity":
        units = spec.get("units") or []
        if not (isinstance(units, (list, tuple)) and len(units) == 2):
            raise HolderError("units must be [columns, rows]")
        nx = int(_num(units[0], "units", 1, MAX_UNITS))
        ny = int(_num(units[1], "units", 1, MAX_UNITS))
        W, H = nx * GRID_MM, ny * GRID_MM
        inset = GRID_CLEARANCE_MM
        radius = GRID_RADIUS_MM
    else:
        nx = ny = 0
        W = _num(spec.get("width_mm"), "width_mm", 10.0, MAX_SIDE_MM)
        H = _num(spec.get("height_mm"), "height_mm", 10.0, MAX_SIDE_MM)
        inset = 0.0
        radius = _num(spec.get("corner_radius_mm"), "corner_radius_mm", 0.0, 50.0, 4.0)

    # ---- pockets (2D, y-down), each kept MIN_WALL_MM inside the holder's edge
    keep = box(inset + MIN_WALL_MM, inset + MIN_WALL_MM, W - inset - MIN_WALL_MM, H - inset - MIN_WALL_MM)
    pockets: List[Tuple[Any, float, str]] = []
    report: List[Dict[str, Any]] = []
    for i, it in enumerate(items):
        if not isinstance(it, dict):
            raise HolderError("Each item must be an object")
        name = str(it.get("name") or f"Tool {i + 1}")[:80]
        pts = it.get("polygon_mm")
        try:
            arr = np.asarray(pts, dtype=np.float64)
        except (TypeError, ValueError):
            raise HolderError(f"{name}: polygon_mm must be a list of [x, y]") from None
        if arr.ndim != 2 or arr.shape[1] != 2 or len(arr) < 3 or not np.isfinite(arr).all():
            raise HolderError(f"{name}: polygon_mm must be at least 3 finite [x, y] points")
        depth = _num(it.get("depth_mm"), f"{name}: depth_mm", 0.5, 300.0, 10.0)
        poly = Polygon(arr)
        if not poly.is_valid:
            poly = poly.buffer(0)
        if isinstance(poly, MultiPolygon):
            poly = max(poly.geoms, key=lambda g: g.area)
        if poly.is_empty or poly.area < 4.0:
            raise HolderError(f"{name}: the outline is too small")
        poly = Polygon(poly.exterior)                              # a pocket has no islands
        grown = poly.buffer(clearance, join_style="round", quad_segs=8).simplify(0.05)
        inside = grown.intersection(keep)
        if isinstance(inside, MultiPolygon):
            inside = max(inside.geoms, key=lambda g: g.area)
        if inside.is_empty or not isinstance(inside, Polygon) or inside.area < 4.0:
            raise HolderError(f"{name} is off the holder — move it back on")
        clipped = inside.area < grown.area * 0.995
        pockets.append((inside, depth, name))
        bx0, by0, bx1, by1 = inside.bounds
        report.append({"name": name, "depth_mm": round(depth, 2), "width_mm": round(bx1 - bx0, 1),
                       "height_mm": round(by1 - by0, 1), "clipped": bool(clipped),
                       # the pocket's opening exactly as it will be cut (fit clearance included), holder mm, y down:
                       # what the site's paper test prints at 1:1
                       "outline_mm": [[round(float(x), 2), round(float(y), 2)] for x, y in list(inside.exterior.coords)[:-1]]})

    overlaps = []
    for a in range(len(pockets)):
        for b in range(a + 1, len(pockets)):
            if pockets[a][0].intersects(pockets[b][0]) and pockets[a][0].intersection(pockets[b][0]).area > 1.0:
                overlaps.append([pockets[a][2], pockets[b][2]])

    deepest = max(d for _, d, _ in pockets)
    if kind == "gridfinity":
        need = FOOT_HEIGHT_MM + floor + deepest
        asked = spec.get("height_units")
        hu = max(2, int(math.ceil(need / UNIT_HEIGHT_MM - 1e-9)))
        if asked is not None:
            hu = max(hu, int(_num(asked, "height_units", 2, 40)))
        T = hu * UNIT_HEIGHT_MM
    else:
        hu = 0
        T = max(deepest + floor, _num(spec.get("thickness_mm"), "thickness_mm", 1.0, 400.0, 0.0))
    if T > 400.0:
        raise HolderError("The holder would be over 400 mm tall — reduce the pocket depths")

    # ---- solid (y still DOWN here; flipped at the end)
    if kind == "gridfinity":
        parts = [_extrude(m3, [rounded_rect(W - 2 * inset, H - 2 * inset, radius, W / 2, H / 2)], FOOT_HEIGHT_MM, T)]
        for ix in range(nx):
            for iy in range(ny):
                parts.append(_foot(m3, (ix + 0.5) * GRID_MM, (iy + 0.5) * GRID_MM))
        solid = m3.Manifold.batch_boolean(parts, m3.OpType.Add)
        if spec.get("magnets"):
            holes = []
            for ix in range(nx):
                for iy in range(ny):
                    for sx in (-1, 1):
                        for sy in (-1, 1):
                            c = m3.Manifold.cylinder(MAGNET_DEPTH_MM + 0.5, MAGNET_DIAMETER_MM / 2, MAGNET_DIAMETER_MM / 2, 48)
                            holes.append(c.translate([(ix + 0.5) * GRID_MM + sx * MAGNET_OFFSET_MM,
                                                      (iy + 0.5) * GRID_MM + sy * MAGNET_OFFSET_MM, -0.5]))
            solid = solid - m3.Manifold.batch_boolean(holes, m3.OpType.Add)
    else:
        solid = _extrude(m3, [rounded_rect(W, H, radius, W / 2, H / 2)], 0.0, T)

    cuts = []
    for poly, depth, _ in pockets:
        d = min(depth, T - floor)
        cuts.append(_extrude(m3, _polygon_rings(poly), T - d, T + 1.0))
    solid = solid - m3.Manifold.batch_boolean(cuts, m3.OpType.Add)
    if solid.is_empty():
        raise HolderError("Nothing left to print — check the sizes")

    mesh = solid.to_mesh()
    verts = np.asarray(mesh.vert_properties, dtype=np.float64)[:, :3].copy()
    faces = np.asarray(mesh.tri_verts, dtype=np.int64)
    verts[:, 1] = H - verts[:, 1]                                  # y-down picture -> y-up model
    faces = faces[:, ::-1]                                         # the mirror flips the winding; restore outward normals
    tm = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
    # a foot's top ring and the body's bottom ring are the same curve computed twice: vertices a rounding error apart
    # that an STL's float32 would collapse into zero-area triangles. Weld them here and drop those triangles.
    tm.merge_vertices(digits_vertex=4)
    tm.update_faces(tm.nondegenerate_faces())
    tm.remove_unreferenced_vertices()
    faces = tm.faces
    info = {
        "kind": kind,
        "size_mm": [round(W - 2 * inset, 2), round(H - 2 * inset, 2), round(T, 2)],
        "units": [nx, ny, hu] if kind == "gridfinity" else None,
        "volume_cm3": round(float(solid.volume()) / 1000.0, 1),
        "triangles": int(len(faces)),
        "watertight": bool(tm.is_watertight),
        "pockets": report,
        "overlaps": overlaps,
        "floor_mm": round(T - min(deepest, T - floor) - (FOOT_HEIGHT_MM if kind == "gridfinity" else 0.0), 2),
    }
    return tm.export(file_type="stl"), info


def smooth_outline(polygon_mm, strength_mm: float = 2.5) -> List[List[float]]:
    """A phone outline with the pixel staircase and finger wobble taken out, as one flowing curve.

    The ring is resampled every 0.5 mm and blurred ALONG itself (a Gaussian of `strength_mm`), which is what makes it
    smooth; blurring pulls bumps and tips inward, so the result is then grown by however far the staircase still pokes
    out of it (90th percentile, at most 1.5 mm).

    THE RESULT ALWAYS CONTAINS THE TRACED OUTLINE (a printed pocket was too tight at the corners, 2026-12-11: the blur
    had rounded them off inside the trace). Whatever of the trace still sticks out after the growth — real corners
    and tips — is added back whole, and the seams are closed over. Smoothing may only ever ADD room. 0 returns the
    input.
    """
    from scipy.ndimage import gaussian_filter1d
    from shapely.geometry import MultiPolygon, Point, Polygon

    P = np.asarray(polygon_mm, dtype=np.float64)
    if strength_mm <= 0 or P.ndim != 2 or len(P) < 8:
        return P.tolist()
    closed = np.vstack([P, P[:1]])
    seg = np.hypot(*np.diff(closed, axis=0).T)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    if s[-1] < 8 * strength_mm:                       # too small to smooth at this strength without losing its shape
        strength_mm = s[-1] / 8.0
    step = 0.5
    n = max(16, int(s[-1] / step))
    u = np.linspace(0.0, s[-1], n, endpoint=False)
    R = np.column_stack([np.interp(u, s, closed[:, 0]), np.interp(u, s, closed[:, 1])])
    sig = strength_mm / (s[-1] / n)
    G = np.column_stack([gaussian_filter1d(R[:, 0], sig, mode="wrap"), gaussian_filter1d(R[:, 1], sig, mode="wrap")])
    smooth = Polygon(G)
    if not smooth.is_valid:
        smooth = smooth.buffer(0)
    if isinstance(smooth, MultiPolygon):
        smooth = max(smooth.geoms, key=lambda g: g.area)
    if smooth.is_empty:
        return P.tolist()
    out = [smooth.exterior.distance(Point(p)) for p in R[::4] if not smooth.contains(Point(p))]
    grow = min(1.5, float(np.percentile(out, 90))) if out else 0.0
    if grow > 0.05:
        smooth = smooth.buffer(grow, join_style="round", quad_segs=8)
    orig = Polygon(P)
    if not orig.is_valid:
        orig = orig.buffer(0)
    smooth = smooth.union(orig).buffer(1.0, join_style="round", quad_segs=8).buffer(-1.0, join_style="round", quad_segs=8)
    smooth = smooth.simplify(0.02).union(orig)          # simplify may shave 0.02 mm: put the trace back once more
    if isinstance(smooth, MultiPolygon):
        smooth = max(smooth.geoms, key=lambda g: g.area)
    return [[round(float(x), 3), round(float(y), 3)] for x, y in list(smooth.exterior.coords)[:-1]]
