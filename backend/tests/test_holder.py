"""The simple flow's backend: the toolset routes and the printable holder (flat toolboard / Gridfinity bin)."""
import io, json, os, sys, tempfile, unittest
from pathlib import Path
import numpy as np
import cv2
import trimesh
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ["TC_NO_WARM"] = "1"
_TMP = tempfile.mkdtemp(prefix="tc_holder_")
os.environ.setdefault("TC_LIBRARY_DIR", _TMP)
import app as A
from toolcutter import holder

# an L-shaped "drill" lying on its side: 170 x 180 mm overall
DRILL = [[30, 20], [200, 20], [200, 70], [120, 70], [110, 200], [60, 200], [70, 70], [30, 70]]
DRILL_AREA = 170 * 50 + (50 + 50) / 2 * 130      # body + tapering grip


def _jpeg():
    img = np.full((600, 800, 3), 40, np.uint8)
    cv2.rectangle(img, (200, 150), (600, 450), (0, 140, 255), -1)
    return cv2.imencode(".jpg", img)[1].tobytes()


def _mesh(stl: bytes) -> trimesh.Trimesh:
    return trimesh.load(io.BytesIO(stl), file_type="stl")


def _inside(m: trimesh.Trimesh, p) -> bool:
    """Point-in-solid by counting the triangles a +z ray crosses (no rtree needed)."""
    t = m.triangles
    a, b, c = t[:, 0, :2], t[:, 1, :2], t[:, 2, :2]
    q = np.asarray(p[:2], dtype=float)
    def cr(u, v): return u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
    d = cr(b - a, c - a)
    ok = np.abs(d) > 1e-12
    w0 = cr(b - q, c - q) / np.where(ok, d, 1); w1 = cr(c - q, a - q) / np.where(ok, d, 1); w2 = 1 - w0 - w1
    hit = ok & (w0 > 0) & (w1 > 0) & (w2 > 0)
    z = w0 * t[:, 0, 2] + w1 * t[:, 1, 2] + w2 * t[:, 2, 2]
    return int((hit & (z > p[2])).sum()) % 2 == 1


class HolderTest(unittest.TestCase):
    def test_board_is_a_block_minus_the_pocket(self):
        stl, info = holder.build_holder({"kind": "board", "width_mm": 240, "height_mm": 220, "corner_radius_mm": 0,
                                         "clearance_mm": 0, "items": [{"name": "drill", "polygon_mm": DRILL, "depth_mm": 25}]})
        m = _mesh(stl)
        self.assertTrue(m.is_watertight and m.is_winding_consistent)
        self.assertEqual(info["size_mm"], [240.0, 220.0, 27.0])                 # deepest pocket + 2 mm floor
        self.assertAlmostEqual(m.volume, 240 * 220 * 27 - DRILL_AREA * 25, delta=60)

    def test_pocket_is_where_the_picture_puts_it(self):
        # a square near the TOP-LEFT of the picture (y-down) must be at high y in the model (y-up), same x
        stl, _ = holder.build_holder({"kind": "board", "width_mm": 100, "height_mm": 80, "clearance_mm": 0, "corner_radius_mm": 0,
                                      "items": [{"polygon_mm": [[10, 10], [30, 10], [30, 30], [10, 30]], "depth_mm": 5}]})
        m = _mesh(stl)
        top, floor = 7.0, 2.0
        inside = [_inside(m, p) for p in ([20.3, 80 - 20.2, top - 1], [20.3, 20.2, top - 1], [20.3, 80 - 20.2, floor - 1])]
        self.assertEqual(inside, [False, True, True])

    def test_clearance_widens_the_pocket(self):
        sq = [[20, 20], [60, 20], [60, 60], [20, 60]]
        vols = []
        for c in (0.0, 1.0):
            stl, _ = holder.build_holder({"kind": "board", "width_mm": 100, "height_mm": 100, "clearance_mm": c, "corner_radius_mm": 0,
                                          "items": [{"polygon_mm": sq, "depth_mm": 10}]})
            vols.append(_mesh(stl).volume)
        removed = vols[0] - vols[1]
        self.assertAlmostEqual(removed, ((40 * 4 * 1.0) + np.pi) * 10, delta=8)   # a 1 mm band with round corners

    def test_gridfinity_dimensions(self):
        stl, info = holder.build_holder({"kind": "gridfinity", "units": [2, 3], "magnets": True,
                                         "items": [{"polygon_mm": [[10, 10], [70, 10], [70, 100], [10, 100]], "depth_mm": 12}]})
        m = _mesh(stl)
        self.assertTrue(m.is_watertight and m.is_winding_consistent)
        self.assertEqual(len(m.split()), 1)
        self.assertEqual(info["units"], [2, 3, 3])                               # 4.75 + 2 + 12 = 18.75 -> 3 x 7 mm
        np.testing.assert_allclose(m.extents, [83.5, 125.5, 21.0], atol=1e-3)
        # the feet: 35.6 mm wide at the very bottom, 37.2 in the straight part, the full 41.5 at 4.75 mm
        for z, want in ((0.01, 35.6), (1.5, 37.2), (4.74, 41.5)):
            sec = m.section(plane_origin=[0, 0, z], plane_normal=[0, 0, 1])
            xs = np.asarray(sec.vertices)[:, 0]
            foot = xs[xs < 42]
            self.assertAlmostEqual(foot.max() - foot.min(), want, delta=0.06, msg=f"z={z}")
        self.assertFalse(_inside(m, [21 + 13.1, 126 - (21 + 13.2), 1.0]))        # a magnet hole
        self.assertTrue(_inside(m, [21.1, 126 - 21.2, 1.0]))

    def test_height_grows_with_depth_and_errors_are_plain(self):
        _, info = holder.build_holder({"kind": "gridfinity", "units": [1, 1],
                                       "items": [{"polygon_mm": [[10, 10], [30, 10], [30, 30], [10, 30]], "depth_mm": 30}]})
        self.assertEqual(info["units"][2], 6)
        with self.assertRaisesRegex(holder.HolderError, "off the holder"):
            holder.build_holder({"kind": "gridfinity", "units": [1, 1],
                                 "items": [{"name": "bit", "polygon_mm": [[100, 100], [130, 100], [130, 130]], "depth_mm": 5}]})
        _, info = holder.build_holder({"kind": "board", "width_mm": 100, "height_mm": 100,
                                       "items": [{"name": "a", "polygon_mm": [[10, 10], [60, 10], [60, 60], [10, 60]], "depth_mm": 5},
                                                 {"name": "b", "polygon_mm": [[40, 40], [90, 40], [90, 90], [40, 90]], "depth_mm": 5}]})
        self.assertEqual(info["overlaps"], [["a", "b"]])
        self.assertEqual(holder.default_depth(70), 25.0)
        self.assertEqual(holder.default_depth(12), 6.0)
        self.assertEqual(holder.default_depth(None), 10.0)


class PaperTestOutlineTest(unittest.TestCase):
    def test_info_carries_each_pocket_as_it_will_be_cut(self):
        from shapely.geometry import Polygon
        sq = [[20, 30], [60, 30], [60, 50], [20, 50]]
        _, info = holder.build_holder({"kind": "board", "width_mm": 100, "height_mm": 80, "clearance_mm": 1.0,
                                       "items": [{"name": "Block", "polygon_mm": sq, "depth_mm": 10}]})
        out = Polygon(info["pockets"][0]["outline_mm"])
        np.testing.assert_allclose(out.bounds, [19, 29, 61, 51], atol=0.06)      # where it was placed, + the fit
        self.assertTrue(out.buffer(0.01).contains(Polygon(sq)))


class SmoothTest(unittest.TestCase):
    def test_staircase_becomes_a_curve_that_still_holds_the_tool(self):
        from shapely.geometry import Polygon
        # a 60 mm circle traced as a 1 mm pixel staircase, the way an upsampled phone mask comes out
        a = np.linspace(0, 2 * np.pi, 400, endpoint=False)
        ring = np.round(np.column_stack([40 + 30 * np.cos(a), 40 + 30 * np.sin(a)]))
        keep = np.r_[True, np.any(np.diff(ring, axis=0) != 0, axis=1)]
        stair = ring[keep]
        out = np.asarray(holder.smooth_outline(stair.tolist(), 2.5))
        r = np.hypot(out[:, 0] - 40, out[:, 1] - 40)
        self.assertLess(r.std(), 0.15)                       # round again (the staircase's radius wobbles by ~0.3)
        self.assertGreater(np.hypot(*(stair - 40).T).std(), 0.25)
        self.assertAlmostEqual(r.mean(), 30.0, delta=0.6)    # and not shrunk
        self.assertLess(Polygon(stair).difference(Polygon(out).buffer(0.002)).area, 1e-6)   # the trace is inside it
        self.assertEqual(holder.smooth_outline(stair.tolist(), 0), stair.tolist())

    def test_smoothing_never_cuts_inside_the_trace(self):
        from shapely.geometry import Polygon
        # sharp corners, a thin tip and a notch: the blur alone rounds all of these off INSIDE the trace
        shape = [[0, 0], [80, 0], [80, 30], [120, 33], [80, 36], [80, 60], [45, 60], [40, 40], [35, 60], [0, 60]]
        for strength in (1.5, 2.5, 4.0):
            out = Polygon(holder.smooth_outline(shape, strength))
            self.assertLess(Polygon(shape).difference(out.buffer(0.002)).area, 1e-6, strength)
            self.assertLess(out.area, 1.08 * Polygon(shape).area, strength)      # and it has not ballooned

    def test_corners_and_thin_parts_survive(self):
        from shapely.geometry import Polygon
        bar = [[0, 0], [150, 0], [150, 6], [0, 6]]           # a 6 mm wide shaft
        out = Polygon(holder.smooth_outline(bar, 2.5))
        x0, y0, x1, y1 = out.bounds
        self.assertAlmostEqual(x1 - x0, 150, delta=2.5)
        self.assertAlmostEqual(y1 - y0, 6, delta=1.5)


class ToolsetRouteTest(unittest.TestCase):
    def setUp(self):
        self._old = A.LIBRARY_DIR
        A.LIBRARY_DIR = Path(tempfile.mkdtemp(prefix="ts_", dir=_TMP))
        self.c = A.app.test_client()

    def tearDown(self):
        A.LIBRARY_DIR = self._old

    def test_phone_to_stl(self):
        r = self.c.get("/api/toolset")
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json["tools"], [])
        self.assertEqual(r.json["toolset"]["name"], "My toolset")
        tool = {"id": "0123456789ab", "name": "Drill", "thickness_mm": 70, "polygon_mm": DRILL}
        r = self.c.post("/api/toolset/tools", data={"tool": json.dumps(tool), "photo": (io.BytesIO(_jpeg()), "p.jpg")},
                        content_type="multipart/form-data")
        self.assertEqual(r.status_code, 201, r.get_data(as_text=True))
        r = self.c.get("/api/toolset")
        self.assertEqual([t["name"] for t in r.json["tools"]], ["Drill"])
        self.assertEqual(r.json["toolset"]["tool_count"], 1)
        t = r.json["tools"][0]
        self.assertEqual(t["bbox_mm"], [170.0, 180.0])
        placed = [[x + 20, y + 20] for x, y in t["polygon_mm"]]
        r = self.c.post("/api/holder", json={"kind": "gridfinity", "units": [5, 6], "name": "Drill holder",
                                             "items": [{"name": "Drill", "polygon_mm": placed, "depth_mm": 25}]})
        self.assertEqual(r.status_code, 200)
        self.assertIn("Drill_holder.stl", r.headers["Content-Disposition"])
        info = json.loads(r.headers["X-Holder-Info"])
        self.assertEqual(info["units"], [5, 6, 5])
        self.assertTrue(_mesh(r.data).is_watertight)
        r = self.c.post("/api/holder", json={"kind": "board", "width_mm": 50, "height_mm": 50, "items": []})
        self.assertEqual(r.status_code, 400)
        self.assertIn("at least one tool", r.json["error"])

    def test_outline_edited_on_the_photo_comes_back_in_mm(self):
        # the phone sends the outline in photo px AND mm (here 0.25 mm/px, offset): the server learns the mapping
        px = [[200, 150], [600, 150], [600, 450], [200, 450]]
        mm = [[x * 0.25, y * 0.25] for x, y in px]
        tool = {"id": "0123456789ac", "name": "Block", "thickness_mm": 20, "polygon_mm": mm, "outline_px": px}
        r = self.c.post("/api/toolset/tools", data={"tool": json.dumps(tool), "photo": (io.BytesIO(_jpeg()), "p.jpg")},
                        content_type="multipart/form-data")
        self.assertEqual(r.status_code, 201, r.get_data(as_text=True))
        self.assertEqual(r.json["bbox_mm"], [100.0, 75.0])
        o = self.c.get("/api/library/tools/0123456789ac/outline").json
        self.assertFalse(o["estimated"])
        self.assertEqual(o["photo_size"], [800, 600])
        np.testing.assert_allclose(sorted(map(tuple, o["outline_px"])), sorted(map(tuple, px)), atol=0.05)
        # redraw it on the photo 40 px wider to the LEFT: 10 mm more, and the photo mapping follows the new origin
        wider = [[160, 150], [600, 150], [600, 450], [160, 450]]
        r = self.c.patch("/api/library/tools/0123456789ac", json={"outline_px": wider})
        self.assertEqual(r.status_code, 200, r.get_data(as_text=True))
        self.assertEqual(r.json["bbox_mm"], [110.0, 75.0])
        self.assertTrue(r.json["edited"])
        o = self.c.get("/api/library/tools/0123456789ac/outline").json
        np.testing.assert_allclose(sorted(map(tuple, o["outline_px"])), sorted(map(tuple, wider)), atol=0.05)

    def test_measure_diagonal_outline_preserves_photo_mapping(self):
        px = np.array([[200, 150], [440, 390], [400, 430], [160, 190]], dtype=float)
        tool = {"id": "0123456789af", "polygon_mm": (px / 4).tolist(), "outline_px": px.tolist(),
                "scale": {"method": "assumed_distance", "distance_mm": 400, "mm_per_px": 0.25}}
        url = "/api/library/tools/0123456789af"
        r = self.c.post("/api/toolset/tools", data={"tool": json.dumps(tool), "photo": (io.BytesIO(_jpeg()), "p.jpg")})
        self.assertEqual(r.status_code, 201)
        for invalid in [0, -10, True, "90", 10001, None]:
            self.assertEqual(self.c.patch(url, json={"length_mm": invalid}).status_code, 400)
        r = self.c.patch(url, json={"length_mm": 120})
        self.assertEqual(r.status_code, 200)
        self.assertAlmostEqual(r.json["area_mm2"], 2400, delta=0.2)
        self.assertEqual(r.json["scale"]["method"], "manual_length")
        self.assertEqual(r.json["tool_size_mm"], [120, 20])
        self.assertNotIn("distance_mm", r.json["scale"])
        view = self.c.get(url + "/outline").json
        np.testing.assert_allclose(sorted(map(tuple, view["outline_px"])), sorted(map(tuple, px)), atol=0.005)
        self.assertIn("photo_to_mm", view)
        px[1:3] += 12
        r = self.c.patch(url, json={"outline_px": px.tolist(), "length_mm": 126})
        self.assertAlmostEqual(r.json["area_mm2"], 2520, delta=0.2)
        view = self.c.get(url + "/outline").json
        np.testing.assert_allclose(sorted(map(tuple, view["outline_px"])), sorted(map(tuple, px)), atol=0.005)

    def test_smart_corrections_preserve_remote_subpixel_edges(self):
        literal = np.array([[0.23, 0.35], [100.6, 0.35], [100.6, 90.32], [0.23, 90.32]])
        candidate = np.array([[1, 1], [104, 1], [104, 90], [1, 90]])
        line = np.array([[101, 30], [101, 60]])
        ring, method = A._local_refinement(literal, candidate, line, 12)
        self.assertEqual(method, "model")
        self.assertAlmostEqual(ring[:, 0].max(), 104)
        for point in literal:
            self.assertTrue(np.any(np.all(ring == point, axis=1)))

    def test_old_tool_without_a_mapping_is_located_on_its_photo(self):
        # saved by the old app: mm outline + mm_per_px only. The orange block in _jpeg() is at (200,150)-(600,450) px.
        tool = {"id": "0123456789ad", "name": "Old", "polygon_mm": [[0, 0], [100, 0], [100, 75], [0, 75]],
                "scale": {"method": "lidar_plane", "mm_per_px": 0.25}}
        self.c.post("/api/toolset/tools", data={"tool": json.dumps(tool), "photo": (io.BytesIO(_jpeg()), "p.jpg")},
                    content_type="multipart/form-data")
        o = self.c.get("/api/library/tools/0123456789ad/outline").json
        self.assertTrue(o["estimated"])
        got = np.asarray(o["outline_px"])
        np.testing.assert_allclose([got[:, 0].min(), got[:, 1].min(), got[:, 0].max(), got[:, 1].max()], [200, 150, 600, 450], atol=4)

    def test_default_toolset_is_stable(self):
        a = self.c.get("/api/toolset").json["toolset"]["id"]
        self.c.post("/api/library/jobs", json={"name": "Another"})
        self.assertEqual(self.c.get("/api/toolset").json["toolset"]["id"], a)


if __name__ == "__main__":
    unittest.main()
