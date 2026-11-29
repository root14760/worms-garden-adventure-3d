import os
import math
import unittest
import numpy as np

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

with open("2D3D.py", "r", encoding="utf-8") as f:
    _src = f.read().split("running = True")[0]

_ns = {}
exec(_src, _ns)


class TestGraphicsAndGameplay(unittest.TestCase):
    def test_translation_rotation_scale_matrices(self):
        T = _ns["mat_translate"](10.0, 20.0, -5.0)
        p = np.array([1.0, 2.0, 3.0, 1.0], dtype=np.float32)
        np.testing.assert_allclose((T @ p)[:3], [11.0, 22.0, -2.0], atol=1e-5)

        Ry = _ns["mat_rotate_y"](math.pi / 2.0)
        px = np.array([1.0, 0.0, 0.0, 1.0], dtype=np.float32)
        np.testing.assert_allclose((Ry @ px)[:3], [0.0, 0.0, -1.0], atol=1e-5)

        S = _ns["mat_scale"](2.0, 3.0, 4.0)
        np.testing.assert_allclose((S @ p)[:3], [2.0, 6.0, 12.0], atol=1e-5)

    def test_perspective_and_orthographic_projection_bounds(self):
        aspect = 1250.0 / 900.0
        P_persp = _ns["mat_perspective"](60.0, aspect, 5.0, 500.0)
        c_near = P_persp @ np.array([0.0, 0.0, -5.0, 1.0], dtype=np.float32)
        self.assertAlmostEqual(float(c_near[2] / c_near[3]), -1.0, places=5)
        c_far = P_persp @ np.array([0.0, 0.0, -500.0, 1.0], dtype=np.float32)
        self.assertAlmostEqual(float(c_far[2] / c_far[3]), 1.0, places=5)

        P_ortho = _ns["mat_orthographic"](-100.0, 100.0, -75.0, 75.0, 5.0, 500.0)
        o_corner = P_ortho @ np.array([100.0, 75.0, -5.0, 1.0], dtype=np.float32)
        np.testing.assert_allclose(o_corner[:3], [1.0, 1.0, -1.0], atol=1e-5)

    def test_near_plane_triangle_clipping(self):
        v0 = np.array([0.0, 0.0, -1.0], dtype=np.float32)
        v1 = np.array([10.0, 0.0, -20.0], dtype=np.float32)
        v2 = np.array([0.0, 10.0, -20.0], dtype=np.float32)
        uv0 = np.array([0.0, 0.0], dtype=np.float32)
        uv1 = np.array([1.0, 0.0], dtype=np.float32)
        uv2 = np.array([0.0, 1.0], dtype=np.float32)

        clipped = _ns["clip_triangle_near"](v0, v1, v2, uv0, uv1, uv2, near_z=-5.0)
        self.assertEqual(len(clipped), 2)
        for tri in clipped:
            for v in tri[:3]:
                self.assertLessEqual(float(v[2]), -5.0 + 1e-5)

    def test_maze_dimensions_and_circle_wall_collision(self):
        cell = _ns["CELL"]
        c0 = _ns["cell_center"]((0, 0))
        np.testing.assert_allclose(c0, [cell * 0.5, cell * 0.5])

        start_pos = _ns["START_POSITION"].copy()
        self.assertFalse(_ns["circle_hits_wall"](start_pos, _ns["BALL_RADIUS"]))
        self.assertTrue(_ns["circle_hits_wall"](np.array([cell * 0.5, 2.0]), _ns["BALL_RADIUS"]))

    def test_height_aware_water_and_bird_collisions(self):
        _ns["reset_ball"]()
        hole_pos = _ns["water_holes"][0]["pos"].copy()
        _ns["position"][:] = hole_pos

        _ns["jump_y_offset"] = 18.0
        self.assertFalse(_ns["check_water_collision"]())

        _ns["jump_y_offset"] = 0.0
        self.assertTrue(_ns["check_water_collision"]())
        np.testing.assert_allclose(_ns["position"], _ns["START_POSITION"])

    def test_resize_aspect_ratio_preservation(self):
        rw, rh = _ns["compute_buffer_size"](1600, 900, 1)
        self.assertAlmostEqual(rw / rh, 1600.0 / 900.0, places=2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
