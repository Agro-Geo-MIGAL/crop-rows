"""Checks against the formulas in the methods, then a synthetic field."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

from crop_rows.alignment import fft_orientation, map_points, rotate_omit
from crop_rows.config import ConfigError, ImageParams, load_run_plan, write_template
from crop_rows.pipeline import run_plan
from crop_rows.progress import format_progress
from crop_rows.periodic import tile_origins
from crop_rows.projective import regularize_lines
from crop_rows.quality import assess
from crop_rows.soil_mask import green_red_vegetation_index


def vertical_stripes(height, width, period, soil_width):
    columns = np.arange(width)
    distance = np.abs((columns + period / 2.0) % period - period / 2.0)
    soil = distance <= soil_width / 2.0
    mask = np.zeros((height, width), dtype=np.float64)
    mask[:, soil] = 1.0
    return mask


def field_image(height, width, period, angle_deg, soil_width, seed=0):
    """RGB image whose exposed-soil stripes were vertical, then rotated by ``angle_deg``."""
    mask = vertical_stripes(height, width, period, soil_width)
    vegetation = np.array([30, 160, 40], dtype=np.float64)
    soil = np.array([160, 70, 30], dtype=np.float64)
    rgb = np.empty((height, width, 3), dtype=np.float64)
    rgb[:] = vegetation
    rgb[:, mask[0] > 0] = soil
    rng = np.random.default_rng(seed)
    rgb += rng.normal(0, 2, rgb.shape)
    rotated = np.stack([
        ndimage.rotate(
            rgb[:, :, channel],
            angle_deg,
            reshape=False,
            order=1,
            cval=float(vegetation[channel]),
            prefilter=False,
        )
        for channel in range(3)
    ], axis=-1)
    return np.clip(rotated, 0, 255).astype(np.uint8)


def image_params(**overrides) -> ImageParams:
    values = dict(
        lambda0=16,
        delta=1e-6,
        sigma_factor=0.1,
        k=2,
        fft_iters=5,
        period_low=0.8,
        period_high=1.2,
        tile_periods=10,
        n_ov=3,
        phase_width_factor=0.1,
        max_width_factor=0.2,
        vote_threshold=0.5,
        max_gap=10,
        tau=0.1,
        annotations=None,
    )
    values.update(overrides)
    return ImageParams(**values)


class FormulaTests(unittest.TestCase):
    def test_grvi(self):
        rgb = np.zeros((1, 1, 3), dtype=np.float64)
        rgb[0, 0] = (10, 30, 0)
        value = green_red_vegetation_index(rgb, 1e-6)[0, 0]
        self.assertAlmostEqual(value, (30 - 10) / (30 + 10), places=6)

    def test_rotation_matches_scipy_pixel(self):
        image = np.zeros((21, 21))
        image[10, 15] = 1
        rotated = rotate_omit(image, np.deg2rad(90))
        y, x = np.unravel_index(np.nanargmax(rotated), rotated.shape)
        mapped_x, mapped_y = map_points([15], [10], np.deg2rad(90), image.shape, forward=True)
        self.assertEqual((x, y), (10, 5))
        self.assertAlmostEqual(float(mapped_x[0]), 10, places=5)
        self.assertAlmostEqual(float(mapped_y[0]), 5, places=5)

    def test_vertical_stripes_need_little_rotation(self):
        mask = vertical_stripes(180, 240, 16, 3)
        theta = fft_orientation(mask, 16, 0.8, 1.2, 5)
        self.assertLess(abs(theta), np.deg2rad(2))

    def test_fft_undoes_a_known_rotation(self):
        mask = vertical_stripes(180, 240, 16, 3)
        tilted = ndimage.rotate(mask, 8, reshape=False, order=0, cval=0, prefilter=False)
        theta = fft_orientation(tilted, 16, 0.8, 1.2, 5)
        self.assertLess(abs(theta - np.deg2rad(-8)), np.deg2rad(2.5))

    def test_projective_family_is_recovered(self):
        params = np.array([50.0, 30.0, 0.02, 0.004, 1.0, 0.02])
        lines = []
        for index in (0, 1, 2, 4, 5):
            denominator = params[5] * index + params[4]
            lines.append({
                "index": index,
                "x_c": (params[1] * index + params[0]) / denominator,
                "tan_theta": (params[3] * index + params[2]) / denominator,
                "y_c": 50,
            })
        regularized, _fitted = regularize_lines(lines, height=100, width=400)
        by_index = {line["index"]: line for line in regularized}
        for line in lines:
            got = by_index[line["index"]]
            self.assertAlmostEqual(got["x_c"], line["x_c"], places=4)
            self.assertAlmostEqual(got["tan_theta"], line["tan_theta"], places=4)
            self.assertFalse(got["reconstructed"])
        self.assertTrue(by_index[3]["reconstructed"])

    def test_scores_on_a_perfect_mask(self):
        height, width = 30, 90
        mask = np.zeros((height, width))
        lines = []
        for index, x_c in enumerate((20, 40, 60)):
            mask[:, x_c] = 1
            lines.append({
                "index": index,
                "x_c": float(x_c),
                "tan_theta": 0.0,
                "y_c": height / 2.0,
                "reconstructed": False,
            })
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "lines.csv"
            path.write_text("x1,y1,x2,y2\n40,0,40,29\n", encoding="utf-8")
            result = assess(mask, lines, lambda_bar=20, tau=0.1, angle_rad=0.0, annotations=str(path))
        self.assertAlmostEqual(result["S_M"], 0.0, places=6)
        self.assertAlmostEqual(result["S_tag"], 0.0, places=6)
        self.assertEqual(result["accepted"], 1)
        rx, ry = result["_run_xy"]
        self.assertEqual(len(rx), height)
        self.assertTrue(np.allclose(rx, 40.0))
        self.assertTrue(np.allclose(ry, np.arange(height)))

    def test_config_requires_lambda0(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            image_dir = root / "images"
            image_dir.mkdir()
            Image.fromarray(np.zeros((8, 8, 3), dtype=np.uint8)).save(image_dir / "a.png")
            config = root / "config.json"
            write_template(config)
            payload = json.loads(config.read_text())
            payload["run"]["input_dir"] = "images"
            config.write_text(json.dumps(payload))
            with self.assertRaises(ConfigError):
                load_run_plan(config)

    def test_tile_grid_locks_to_the_far_edges(self):
        side = 1100
        height, width = 3000, 4000
        origins = tile_origins(height, width, side, 3)
        self.assertEqual(len(origins), 63)
        self.assertEqual(len(set(origins)), 63)
        xs = {x for _y, x in origins}
        ys = {y for y, _x in origins}
        self.assertIn(round(side / 3), xs)
        self.assertNotIn(side // 3, xs)
        self.assertIn(width - side, xs)
        self.assertIn(height - side, ys)
        self.assertIn((height - side, width - side), origins)
        self.assertTrue(all(y + side <= height and x + side <= width for y, x in origins))
        self.assertTrue(any(x + side == width for _y, x in origins))
        self.assertTrue(any(y + side == height for y, _x in origins))
        self.assertEqual(tile_origins(side, side, side, 3), [(0, 0)])
        self.assertEqual(tile_origins(side - 1, width, side, 3), [])

    def test_progress_line_reports_the_stage(self):
        text = format_progress({
            "image": "field.png",
            "status": "running",
            "stage": "periodic_fit",
            "stage_index": 4,
            "n_stages": 8,
            "done": 2,
            "total": 10,
            "detail": "tiles",
            "elapsed_s": 65,
        })
        self.assertIn("field.png", text)
        self.assertIn("periodic fit", text)
        self.assertIn("3/6", text)
        self.assertIn("tile 2/10", text)
        self.assertIn("41%", text)
        self.assertIn("[", text)
        finished = format_progress({
            "image": "field.png",
            "status": "done",
            "S_M": 0.0264,
            "runtime_s": 754,
        })
        self.assertIn("done", finished)
        self.assertIn("S_M=0.0264", finished)
        self.assertIn("12:34", finished)


class PipelineTests(unittest.TestCase):
    def test_synthetic_field(self):
        period = 16
        angle = 6.0
        rgb = field_image(360, 320, period, angle, soil_width=3, seed=1)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            image_dir = root / "images"
            image_dir.mkdir()
            Image.fromarray(rgb).save(image_dir / "field.png")
            config = root / "config.json"
            write_template(config)
            payload = json.loads(config.read_text())
            payload["run"]["input_dir"] = "images"
            payload["run"]["output_dir"] = "out"
            payload["run"]["jobs"] = 1
            payload["image"]["lambda0"] = period
            payload["image"]["tile_periods"] = 8
            config.write_text(json.dumps(payload))
            results = run_plan(load_run_plan(config))
            self.assertEqual(len(results), 1)
            result = results[0]
            self.assertIsNone(result["error"], result["error"])
            self.assertLess(abs(result["theta_rad"] - np.deg2rad(-angle)), np.deg2rad(3))
            self.assertLess(abs(result["lambda_bar"] - period) / period, 0.15)
            self.assertEqual(result["accepted"], 1)
            self.assertTrue((root / "out" / "field" / "final" / "overlay.png").is_file())
            self.assertTrue((root / "out" / "summary.csv").is_file())
            info = json.loads((root / "out" / "run_info.json").read_text())
            self.assertGreater(info["runtime_s"], 0)
            self.assertGreater(info["images"][0]["peak_rss_mib"], 0)
            self.assertIn("soil_mask", info["images"][0]["stages"])
            self.assertIsNone(info["images"][0]["next_stage"])
            stage_total = round(sum(item["runtime_s"] for item in info["images"][0]["stages"].values()), 3)
            self.assertEqual(info["images"][0]["runtime_s"], stage_total)
            self.assertEqual(info["runtime_s"], info["images"][0]["runtime_s"])

    def test_resume_keeps_finished_stage_times(self):
        period = 16
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            image_dir = root / "images"
            image_dir.mkdir()
            Image.fromarray(field_image(360, 320, period, 6.0, soil_width=3, seed=1)).save(image_dir / "field.png")
            config = root / "config.json"
            write_template(config)
            payload = json.loads(config.read_text())
            payload["run"]["input_dir"] = "images"
            payload["run"]["output_dir"] = "out"
            payload["run"]["jobs"] = 1
            payload["image"]["lambda0"] = period
            payload["image"]["tile_periods"] = 8
            config.write_text(json.dumps(payload))
            plan = load_run_plan(config)
            first = run_plan(plan)[0]
            soil_time = first["stages"]["soil_mask"]["runtime_s"]
            align_time = first["stages"]["global_alignment"]["runtime_s"]
            image_dir_out = root / "out" / "field"
            info_path = image_dir_out / "run_info.json"
            info = json.loads(info_path.read_text())
            info["stages"] = {
                name: record
                for name, record in info["stages"].items()
                if name in ("load", "soil_mask", "global_alignment")
            }
            info["runtime_s"] = round(sum(record["runtime_s"] for record in info["stages"].values()), 3)
            info_path.write_text(json.dumps(info))
            for name in ("03_periodic_fit", "04_line_extraction", "05_projective", "06_quality", "final"):
                folder = image_dir_out / name
                if folder.exists():
                    for child in folder.iterdir():
                        child.unlink()
                    folder.rmdir()
            resumed = run_plan(plan)[0]
            self.assertEqual(resumed["stages"]["soil_mask"]["runtime_s"], soil_time)
            self.assertEqual(resumed["stages"]["global_alignment"]["runtime_s"], align_time)
            self.assertGreater(resumed["stages"]["periodic_fit"]["runtime_s"], 0)
            self.assertEqual(resumed["accepted"], 1)
            self.assertIsNone(resumed["next_stage"])
            again = run_plan(plan)[0]
            self.assertEqual(again["stages"]["soil_mask"]["runtime_s"], soil_time)
            self.assertEqual(again["stages"]["periodic_fit"]["runtime_s"], resumed["stages"]["periodic_fit"]["runtime_s"])
            self.assertEqual(again["runtime_s"], resumed["runtime_s"])

    def test_two_images_in_parallel(self):
        period = 16
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            image_dir = root / "images"
            image_dir.mkdir()
            for name, angle in (("a.png", 4.0), ("b.png", -5.0)):
                rgb = field_image(360, 320, period, angle, soil_width=3, seed=2)
                Image.fromarray(rgb).save(image_dir / name)
            config = root / "config.json"
            write_template(config)
            payload = json.loads(config.read_text())
            payload["run"]["input_dir"] = "images"
            payload["run"]["output_dir"] = "out"
            payload["run"]["jobs"] = 2
            payload["image"]["lambda0"] = period
            payload["image"]["tile_periods"] = 8
            payload["per_image"] = {"b.png": {"lambda0": period}}
            config.write_text(json.dumps(payload))
            results = run_plan(load_run_plan(config))
            self.assertEqual({item["image"] for item in results}, {"a.png", "b.png"})
            self.assertTrue(all(item["accepted"] == 1 for item in results))
            text = (root / "out" / "summary.csv").read_text()
            self.assertIn("a.png", text)
            self.assertIn("b.png", text)
            self.assertTrue((root / "out" / "a" / "01_soil_mask" / "mask.png").is_file())
            self.assertTrue((root / "out" / "b" / "01_soil_mask" / "mask.png").is_file())


if __name__ == "__main__":
    unittest.main()
