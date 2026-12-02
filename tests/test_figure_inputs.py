"""Small numerical fixtures for independent rendering input contracts."""
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
import warnings

import numpy as np

PACKAGE = Path(__file__).parents[1] / "src/phonetics/visualization"
spec = importlib.util.spec_from_file_location("figure_inputs", PACKAGE / "inputs.py")
inputs = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = inputs
spec.loader.exec_module(inputs)


class FigureInputTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.notices = inputs.InputWarnings()

    def write(self, name, value):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value), encoding="utf-8")

    def training(self):
        self.write("run/manifest.json", dict(schema_version=2, run_type="training_run", status="complete",
                   model_id="future-model", seeds=[2, 4], experiment_id="example",
                   experiment_hashes={"manifest.json": "identity"}))
        for seed, values in ((2, [1., .4]), (4, [2., .6])):
            self.write(f"run/seed-{seed}/history.json", {"epochs": [
                {"epoch": i + 1, "validation": {"objective": value}} for i, value in enumerate(values)]})
            self.write(f"run/seed-{seed}/summary.json", {"best_epoch": 2})
        return inputs.load_source(dict(id="train", kind="training", runs={"future-model": "run"}), self.root, self.notices)

    def test_training_complete_and_missing_seed(self):
        source = self.training()
        series = source.series("future-model", "validation", "objective")
        np.testing.assert_allclose(series["mean"], [1.5, .5])
        np.testing.assert_allclose(series["sd"], np.array([1., .2]) / np.sqrt(2))
        self.assertEqual(series["selected_epochs"][4], (2, .6))
        (self.root / "run/seed-4/history.json").unlink()
        source = inputs.load_source(dict(id="train", kind="training", runs={"future-model": "run"}), self.root, self.notices)
        with self.assertWarns(inputs.MissingFigureInput):
            self.assertIsNone(source.series("future-model", "validation", "objective"))

    def test_missing_metric_is_warning_nonfinite_is_error(self):
        source = self.training()
        with self.assertWarns(inputs.MissingFigureInput):
            self.assertIsNone(source.series("future-model", "validation", "not-reported"))
        self.write("run/seed-2/history.json", {"epochs": [{"epoch": 1, "validation": {"objective": float("nan")}}]})
        source = inputs.load_source(dict(id="train", kind="training", runs={"future-model": "run"}), self.root)
        with self.assertRaisesRegex(ValueError, "nonfinite"):
            source.series("future-model", "validation", "objective")

    def test_seedwise_aggregation_does_not_drop_nulls(self):
        rows = [dict(system="model", metric="score", seed=seed, value=value) for seed, value in ((2, .2), (4, .6))]
        result = inputs.summarize_seedwise(rows, ["model"], ["score"], [2, 4], notices=self.notices, context="report")
        self.assertAlmostEqual(result[0]["mean"], .4)
        self.assertAlmostEqual(result[0]["sd"], np.sqrt(.08))
        rows[1]["value"] = None
        with self.assertWarns(inputs.MissingFigureInput):
            self.assertEqual(inputs.summarize_seedwise(rows, ["model"], ["score"], [2, 4], notices=self.notices, context="report"), [])
        rows.append(rows[0])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            inputs.summarize_seedwise(rows, ["model"], ["score"], [2, 4], notices=self.notices, context="report")

    def report(self):
        identity = {"models": ["future-model"], "seeds": [2, 4]}
        self.write("manifest.json", dict(schema_version=1, identity=identity))
        self.write("config.json", identity)
        self.write("data/inventory.json", {"labels": ["a1", "b1"]})
        return inputs.load_source(dict(id="geometry", kind="geometry", path="."), self.root, self.notices)

    def test_geometry_dimensions_and_missing_diagonal(self):
        source = self.report()
        distances = np.array([[[0., 1.], [1., 0.]], [[np.nan, .3], [.3, .1]]])
        np.savez(self.root / "data/across-seeds.npz", distances=distances)
        self.assertEqual(source.geometry()["systems"], ["DIMSIM", "future-model"])
        distances[1, 0, 1] = np.nan
        np.savez(self.root / "data/seed-2.npz", distances=distances)
        with self.assertRaisesRegex(ValueError, "off-diagonal"):
            source.geometry(2)

    def test_homophony_equal_reading_weight(self):
        source = self.report()
        # A single-character reading is correctly absent from Full Match rows.
        self.write('data/inventory.json', {'labels': ['a1', 'b1', 'single-character-reading']})
        tables = self.root / "tables"
        tables.mkdir()
        (tables / "diagnostic_full_match.csv").write_text(
            "seed,system,pinyin,estimator,occurrences,characters,candidates,wins,ties\n" + "".join(
                f"{seed},future-model,{label},different_characters,12,3,{count},{wins},0\n"
                for seed in (2, 4) for label, count, wins in (("a1", 10, 10), ("b1", 100, 0))))
        result = inputs.properties_summary(source, metrics=["homophony"])
        self.assertEqual(result[0]["mean"], .5)
        self.assertEqual(result[0]["sd"], 0.)
        self.assertEqual(result[0]["support"][0]["core_readings"], 2)
        self.assertEqual(set(path.name for path in tables.iterdir()), {"diagnostic_full_match.csv"})

    def test_checksum_and_missing_source(self):
        self.write("manifest.json", {"schema_version": 1, "artifacts": {"config.json": "0" * 64}})
        self.write("config.json", {})
        reader = inputs.ArtifactReader(self.root, "report", self.notices)
        reader.open()
        with self.assertRaisesRegex(ValueError, "checksum mismatch"):
            reader.json("config.json")
        with self.assertWarns(inputs.MissingFigureInput):
            self.assertIsNone(inputs.load_source(dict(id="missing", kind="distribution", path="absent"), self.root, self.notices))


if __name__ == "__main__":
    unittest.main()
