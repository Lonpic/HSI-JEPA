"""Checks for the SBGR release recipe, checkpoint provenance, and published tables."""
import hashlib
import json
import subprocess
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from scipy.ndimage import maximum_filter

from hsi_jepa.benchmark_splits import spatial_scale
from hsi_jepa.classification_metrics import classification_report_from_confusion
from hsi_jepa.data_read import DATASET_SPECS

from hsi_jepa.experiment_support import merge
from hsi_jepa.objective import resolve_sbgr
from hsi_jepa.training import sbgr_merge
from scripts.verify_checkpoints import verify_recipe
import prepare_data

ROOT = Path(__file__).resolve().parents[1]
MULTIPLIER = "sbgr_correction_multiplier"
SCENES = {"LongKou", "HanChuan", "HongHu", "Houston13", "Botswana",
          "Indian", "Salinas", "KSC", "WashingtonDCMall"}


class ReleaseChecks(unittest.TestCase):
    def test_sbgr_matches_direct_float64_formula(self):
        # Each row is a source. Private adapter parameters are excluded from this matrix.
        g = torch.randn(8, 17, generator=torch.Generator().manual_seed(11), dtype=torch.float64)
        norms = g.norm(dim=1)
        u = g / norms[:, None]
        bisectors = u[:, None, :] + u[None, :, :]
        lengths = bisectors.norm(dim=2)
        weights = (-(u @ u.T)).clamp_min(0) * (lengths >= 1e-6)
        delta = ((weights / lengths.clamp_min(1e-12))[:, :, None] * bisectors).sum(dim=1) / 7
        grads = [[row.float(), torch.tensor([3. if i == 2 else 0.])] for i, row in enumerate(g)]
        results = []
        for alpha in (1., 4.):
            v = u + alpha * delta
            reference = norms.mean() * (v / v.norm(dim=1, keepdim=True)).mean(dim=0)
            merged, log = merge(grads, list("abcdefgh"), "sbgr", 5, 0, sbgr_correction_multiplier=alpha)
            torch.testing.assert_close(merged[0], reference.float(), atol=2e-7, rtol=2e-6)
            self.assertEqual(merged[1].item(), 3.)
            self.assertEqual(log["sbgr/correction_multiplier"], alpha)
            results.append(merged[0])
        self.assertFalse(torch.equal(*results))
        self.assertTrue(torch.equal(sbgr_merge(grads)[0][0], results[0]))

    def test_strength_scope_and_defaults(self):
        config = {"gradient_method": "sbgr"}
        resolve_sbgr(config)
        self.assertEqual(config[MULTIPLIER], 1.)
        for invalid in (True, -1, None, "4", float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                resolve_sbgr({"gradient_method": "sbgr", MULTIPLIER: invalid})
        with self.assertRaises(ValueError):
            resolve_sbgr({"gradient_method": "mean", MULTIPLIER: 4.})
        gradients = [[torch.tensor([1., 2.])], [torch.tensor([-1., -2.])]]
        merged, _ = sbgr_merge(gradients, correction_multiplier=4.)
        self.assertTrue(torch.equal(merged[0], torch.zeros(2)))

    def test_recipe_validation(self):
        for model in ("plr", "ssm"):
            recipe = json.loads((ROOT / "configs" / (model + ".json")).read_text())
            actual = recipe["condition"].copy()
            self.assertEqual(actual[MULTIPLIER], 4.)
            self.assertEqual(actual["seed"], recipe["hyperparameters"]["seed"])
            ck = {"args": {"use_sbgr": True}, "run_config": {"condition": actual}}
            verify_recipe({"model": model}, recipe, ck)
            del actual[MULTIPLIER]
            with self.assertRaises(ValueError):
                verify_recipe({"model": model}, recipe, ck)
            actual[MULTIPLIER] = 1.
            with self.assertRaises(ValueError):
                verify_recipe({"model": model}, recipe, ck)

    def test_archived_centers(self):
        meta = json.loads((ROOT / "data/benchmark_splits.json").read_text())
        archive = ROOT / "data/benchmark_splits.npz"
        self.assertEqual(hashlib.sha256(archive.read_bytes()).hexdigest(), meta["coordinates_sha256"])
        self.assertEqual(set(meta["scenes"]), SCENES)
        with np.load(archive, allow_pickle=False) as data:
            for scene, info in meta["scenes"].items():
                shape = tuple(info["shape"])
                if scene != "Indian":
                    counts = info["spatial_counts"]
                    test = data[scene + "_test"]
                    self.assertEqual(test.shape, (counts["test"], 2))
                    mask = np.zeros(shape, dtype=bool)
                    mask[tuple(test.T)] = True
                    self.assertEqual(mask.sum(), len(test))
                    forbidden = maximum_filter(mask, size=53, mode="constant")
                for i in range(5):
                    prefix = f"{scene}_s{i}_"
                    order = data[prefix + "order"]
                    self.assertEqual(order.shape[1:], (15, 2))
                    self.assertTrue(((order >= 0) & (order < shape)).all())
                    self.assertEqual(len(np.unique(order.reshape(-1, 2), axis=0)), order.size // 2)
                    if scene != "Indian":
                        train, val = (data[prefix + k] for k in ("train", "val"))
                        self.assertEqual((len(train), len(val)), (counts["train"], counts["val"]))
                        centers = np.concatenate([train, val])
                        self.assertTrue(((centers >= 0) & (centers < shape)).all())
                        self.assertFalse(forbidden[tuple(centers.T)].any())
                        self.assertEqual(len(np.unique(centers, axis=0)), len(centers))

    def test_disjoint_training_statistics_and_guard(self):
        coords = dict(train=np.array([[13, 13]]), val=np.array([[13, 14]]), test=np.array([[40, 41]]))
        scene = np.arange(54 * 55, dtype=np.float32).reshape(54, 55, 1)
        padded = np.pad(scene, ((13, 13), (13, 13), (0, 0)), mode="edge")
        expected = spatial_scale(padded, scene.shape[:2], coords)
        padded[40:, :, :] = -10000
        actual = spatial_scale(padded, scene.shape[:2], coords)
        np.testing.assert_array_equal(expected[:40], actual[:40])
        coords["test"] = np.array([[39, 40]])
        with self.assertRaisesRegex(ValueError, "overlap"):
            spatial_scale(padded, scene.shape[:2], coords)

    def test_spatial_average_accuracy(self):
        report = classification_report_from_confusion([[4, 0, 0], [0, 0, 0], [1, 1, 2]], "Example")
        self.assertEqual(report["represented_classes"], 2)
        self.assertEqual(report["sample_count"], 8)
        self.assertEqual(report["average_accuracy_pct"], 75.)

    def test_batch_commands(self):
        base = [sys.executable, str(ROOT / "scripts/run_downstream.py"), "--checkpoint", "model.pt",
                "--data-root", "datasets", "--output", "example", "--dry-run"]
        for sampling, n in [("random", 9), ("disjoint", 8)]:
            cmd = base + ["--sampling", sampling, "--split", "2", "--seed", "7"]
            if sampling == "random":
                cmd.extend(["--labels-per-class", "5"])
            lines = subprocess.check_output(cmd, text=True).splitlines()
            self.assertEqual(len(lines), n)
            for line in lines:
                options = json.loads(line)
                self.assertEqual(options[options.index("--split") + 1], "2")
                self.assertEqual(options[options.index("--seed") + 1], "7")
                self.assertEqual(options[options.index("--batch-size") + 1], "512")
                self.assertEqual(options[options.index("--labels-per-class") + 1], "5" if n == 9 else "20")
                if sampling == "disjoint":
                    self.assertNotIn("Indian", options)

    def test_prepare_data_groups(self):
        all_scenes = {spec[-1] for spec in DATASET_SPECS.values()}
        for option, expected in [
                ("all", all_scenes), ("evaluation", SCENES),
                (None, all_scenes - {"WashingtonDCMall"}),
                ("Indian", {"Indian"}), ("Indian,Salinas", {"Indian", "Salinas"})]:
            argv = ["prepare_data.py", "--data-root", "example data"]
            if option:
                argv += ["--datasets", option]
            with self.subTest(option=option), patch.object(sys, "argv", argv), \
                    patch.dict("os.environ"), patch("hsi_jepa.build_offline_pchip.process_one_dataset") as process:
                prepare_data.main()
                self.assertCountEqual([call.kwargs["dataset"] for call in process.call_args_list], expected)
                self.assertTrue(all(call.kwargs["out_chans"] == 128 for call in process.call_args_list))

    def test_paper_results(self):
        for lang in ("", "_zh"):
            page = (ROOT / ("README" + lang + ".md")).read_text(encoding="utf-8")
            for figure in ("scenes_5", "scenes_10", "scenes_15", "scenes", "disjoint"):
                asset = "assets/paper/" + figure + lang
                for suffix in (".png", "_mobile.png", ".pdf"):
                    self.assertIn(asset + suffix, page)
                    self.assertTrue((ROOT / (asset + suffix)).is_file())
            for figure, rows in (("scenes", 9), ("disjoint", 16)):
                asset = "assets/paper/" + figure + lang
                table = page.split('src="' + asset + '.png"', 1)[1].split("</details>", 1)[0]
                self.assertEqual(sum(line.startswith("| ") and "±" in line
                                     for line in table.splitlines()), rows)
            guide = (ROOT / "docs" / ("benchmarks" + lang + ".md")).read_text(encoding="utf-8")
            self.assertIn("assets/paper/spatial_partition.png", page)
            self.assertIn("assets/paper/spatial_partition.png", guide)
            for score in ("95.17 ± 0.30", "96.37 ± 0.54", "67.60 ± 2.43", "72.34 ± 0.63"):
                self.assertIn(score, guide)
