"""Regression checks for the two-pass V55 path. Run after installing both packs."""
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ENGINE = ROOT / "SciVector_Core/Artisan_V_Redraw"
os.environ.update(A=str(ENGINE), R=str(ROOT / "refine"))
sys.path.insert(0, str(ENGINE / "V53_fusion"))
import v53_redraw as v
from benchmarks import topology_audit as topo


DEMO = ROOT / "examples/demo.png"
SVG = ROOT / "examples/expected.svg"


class ReuseTests(unittest.TestCase):
    def test_cached_render_is_scoped_and_keyed_by_content_and_options(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "same name.svg"
            path.write_bytes(SVG.read_bytes())
            with patch.object(topo.subprocess, "run", wraps=topo.subprocess.run) as render:
                with topo.render_cache_scope():
                    original = topo.render_svg_to_rgb(path)
                    another = topo.render_svg_to_rgb(path)
                    another[:] = 0
                    np.testing.assert_array_equal(original, topo.render_svg_to_rgb(path))
                    self.assertEqual(render.call_count, 1)
                    topo.render_svg_to_rgb(path, background="#112233")
                    topo.render_svg_to_rgb(path, scale=0.5)
                    path.write_bytes(path.read_bytes() + b"\n")
                    topo.render_svg_to_rgb(path)
                    self.assertEqual(render.call_count, 4)
                topo.render_svg_to_rgb(path)
                self.assertEqual(render.call_count, 5)

    def test_contrast_bounds_are_exact_for_each_pixel_set(self):
        shader = v.v50sh
        rng = np.random.default_rng(73)
        rgb = rng.integers(0, 256, (997, 3)).astype(np.float64)
        for step in (1, 3, 9):
            sample = rgb[::step]
            limits = shader._contrast_bounds(sample)
            for n in range(2, 6):
                for direction in (-1, 0, 1):
                    t = rng.random(len(sample))
                    kwargs = dict(n_stops=n, enforce_monotonic_luma=direction)
                    self.assertEqual(
                        shader.fit_v50_stops_lsq(t, sample, **kwargs),
                        shader.fit_v50_stops_lsq(t, sample, contrast_bounds=limits, **kwargs),
                    )

    def test_v51_requires_identical_geometry_reference_and_cap(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            source = folder / "src.png"
            source.write_bytes(DEMO.read_bytes())
            shape = folder / "shape.svg"
            shape.write_bytes(SVG.read_bytes())
            cache = {}

            def refit(cap):
                ctx = v.si.RedrawContext.from_image(source, parse_svg=False)
                ctx.svg_path = shape
                out = folder / "candidate.svg"
                v.v51crv.run_v51(ctx, out, max_global_mae_delta=cap, refit_cache=cache)
                self.assertTrue(ctx.decision_log)
                return out.read_bytes()

            with patch.object(v.v51crv, "refit_svg_v51", wraps=v.v51crv.refit_svg_v51) as solve:
                first = refit(0.085)
                self.assertEqual(first, refit(0.085))
                self.assertEqual(solve.call_count, 1)
                refit(0.055)
                shape.write_bytes(shape.read_bytes() + b"\n")
                refit(0.055)
                source.write_bytes(source.read_bytes() + b"\n")
                refit(0.055)
                self.assertEqual(solve.call_count, 4)

    def test_hybrid_matches_fresh_inference_for_both_checkpoints(self):
        v._set_deterministic_seeds()
        fixed = v._get_v49_neural(DEMO)
        rgb = fixed["rgb_1x"]
        self.assertEqual(v.v49fe.MICRO_NET_V5_CKPT, v.v52api.MICRO_NET_V5_CKPT)
        for checkpoint in (v.v52api.DEFAULT_V52_CKPT, ROOT / "refine/round1/round1.pt"):
            net = v.v52api.infer_v52_frontend(rgb, ckpt_path=checkpoint)
            before = {k: x.copy() for k, x in net["maps_2x"].items()}
            shared = v.v52api.hybrid_from_predictions(rgb, net, fixed["micro_preds_2x"])
            fresh = v.v52api.infer_v52_frontend(rgb, ckpt_path=checkpoint, mode="v52_hybrid")
            for k, x in before.items():
                np.testing.assert_array_equal(net["maps_2x"][k], x, err_msg=k)
            for field in ("preds_rust", "frontend_maps"):
                self.assertEqual(shared[field].keys(), fresh[field].keys())
                for k, x in fresh[field].items():
                    np.testing.assert_array_equal(shared[field][k], x, err_msg=k)


if __name__ == "__main__":
    unittest.main()
