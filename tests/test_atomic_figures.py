"""Small end-to-end PNG/EPS examples for atomic renderer families."""
import importlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PACKAGE = Path(__file__).parents[1] / "src/phonetics/visualization"
spec = importlib.util.spec_from_file_location("atomic_viz_test", PACKAGE / "__init__.py", submodule_search_locations=[str(PACKAGE)])
viz = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = viz
spec.loader.exec_module(viz)
atomic = importlib.import_module("atomic_viz_test.atomic")
inputs = importlib.import_module("atomic_viz_test.inputs")


class AtomicFigureTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.source_root = self.root / "inputs"
        self.source_root.mkdir()
        self.renderer = atomic.AtomicRenderer(viz.load_protocol(), self.root / "output")
        self.addCleanup(plt.close, "all")

    def write(self, name, data):
        path = self.source_root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data), encoding="utf-8")

    def table(self, name, header, rows):
        path = self.source_root / f"tables/{name}.csv"
        path.parent.mkdir(exist_ok=True)
        path.write_text(header + "\n" + "\n".join(rows) + "\n", encoding="utf-8")

    def report(self):
        identity = {"models": ["alpha", "beta"], "seeds": [0, 1]}
        self.write("manifest.json", {"schema_version": 1, "identity": identity})
        self.write("config.json", identity)
        self.write("data/inventory.json", {"labels": ["a1", "b1", "c1"]})
        return inputs.load_source(dict(id="geometry", kind="geometry", path="."), self.source_root)

    def check(self, result, pairs):
        self.assertEqual(len(result.paths), 2 * pairs)
        self.assertEqual(result.skipped, 0)
        for path in result.paths:
            self.assertTrue(path.stat().st_size)
        self.assertEqual(len(list((self.root / "output").rglob("*.csv"))), 0)
        self.assertEqual(plt.get_fignums(), [])

    def test_training_sd_is_opaque_and_atomic(self):
        manifest = dict(schema_version=2, run_type="training_run", status="complete", model_id="alpha",
                        seeds=[0, 1], experiment_id="example", experiment_hashes={"manifest.json": "identity"})
        self.write("run/manifest.json", manifest)
        for seed in (0, 1):
            self.write(f"run/seed-{seed}/history.json", {"epochs": [
                {"epoch": epoch, "train": {"objective": 1 / epoch + seed * .1},
                 "validation": {"objective": 1 / epoch + seed * .1, "tones_accuracy": .8 + epoch * .01}}
                for epoch in (1, 2, 3)]})
            self.write(f"run/seed-{seed}/summary.json", {"best_epoch": 2})
        source = inputs.load_source(dict(id="training", kind="training", runs={"alpha": "run"}), self.source_root)
        request = dict(id="objectives", kind="training-objective", models="all", splits=["train", "validation"])
        result = self.renderer.render(request, source, "future")
        self.check(result, 2)
        self.assertTrue(result.paths[0].name.startswith("objectives-alpha-train"))
        metadata = json.loads(result.paths[0].with_suffix(".metadata.json").read_text())
        self.assertIn("opaque", metadata["resolved_data"]["interval"])
        self.assertAlmostEqual(metadata["resolved_data"]["mean"][0], 1.05)
        self.check(self.renderer.render(dict(id="validation", kind="training-validation", models="all", metrics=["tones_accuracy"]), source, "future"), 1)

    def test_separate_properties_forest_radar_and_profiles(self):
        source = self.report()
        self.table("polyphony_summary", "seed,system,slice,population,score",
                   [f"{seed},{model},main,main,{.68 + i * .02 + seed * .001}" for seed in (0, 1) for i, model in enumerate(("alpha", "beta"))])
        self.table("diagnostic_full_match", "seed,system,pinyin,estimator,occurrences,characters,candidates,wins,ties",
                   [f"{seed},{model},{label},different_characters,12,3,10,9,0" for seed in (0, 1) for model in ("alpha", "beta") for label in ("a1", "b1", "c1")])
        self.check(self.renderer.render(dict(id="properties", kind="properties", models="all", metrics=["homophony", "polyphony"]), source, "future"), 2)
        self.table("dimsim_agreement", "seed,system,slice,agreement",
                   [f"{seed},{model},{metric},{value}" for seed in (0, 1) for model in ("alpha", "beta") for metric, value in (("Controlled match", .85), ("Trade-off", .65))])
        self.table("same_mask_breakdown", "seed,system,scope,agreement",
                   [f"{seed},{model},{metric},{value}" for seed in (0, 1) for model in ("alpha", "beta") for metric, value in (("Same mask", .52), ("Same mask 000", .51), ("Same mask excluding 000", .53))])
        self.check(self.renderer.render(dict(id="forest", kind="agreement-forest", models=["alpha", "beta"], metrics=["controlled-match", "same-mask"]), source, "future"), 2)
        self.check(self.renderer.render(dict(id="radar", kind="agreement-radar", models=["alpha", "beta"]), source, "future"), 1)
        self.assertEqual(self.renderer._legend_columns(["A very long model label", "Another long model label"]), 2)
        self.table("mask_profiles", "seed,system,mask,mean_similarity",
                   [f"{seed},{model},{i:03b},{.1 * i}" for seed in (0, 1) for model in ("alpha", "beta") for i in range(8)])
        self.check(self.renderer.render(dict(id="profiles", kind="mask-coefficients", models=["alpha", "beta"]), source, "future"), 1)

    def test_maps_share_cosine_scale(self):
        source = self.report()
        distances = np.array([[[0., 2., 1.], [2., 0., 3.], [1., 3., 0.]],
                              [[.1, .2, .3], [.2, .1, .4], [.3, .4, .1]],
                              [[.2, .6, .7], [.6, .2, .9], [.7, .9, .2]]])
        np.savez(self.source_root / "data/across-seeds.npz", distances=distances,
                 component_order=[2, 0, 1], neighborhood=[[0, 1, 2], [1, 0, 2], [2, 0, 1]])
        result = self.renderer.render(dict(id="distances", kind="distance-map", models=["alpha", "beta"]), source, "future")
        self.check(result, 2)
        limits = [json.loads(path.with_suffix(".metadata.json").read_text())["resolved_data"]["color_limits"] for path in result.paths if path.suffix == ".png"]
        self.assertEqual(limits, [[0, .9], [0, .9]])
        self.check(self.renderer.render(dict(id="neighborhood", kind="neighborhood-map", models=["alpha"]), source, "future"), 1)

    def test_distribution_panels_and_contributions(self):
        self.write("manifest.json", {"schema_version": 1})
        self.write("config.json", {})
        self.write("data/component_shares.json", [{"bin": "0–10", "initial_share": .2, "final_share": .5, "tone_share": .3}])
        np.savez(self.source_root / "data/distribution_plot_data.npz", distance=[1., 2., 3., 4.], overlap_mask=["000", "001", "011", "111"],
                 full_histogram_edges=[0., 2., 4., 6.], detail_values=[1., 2., 3., 4.])
        source = inputs.load_source(dict(id="distribution", kind="distribution", path="."), self.source_root)
        self.check(self.renderer.render(dict(id="distribution", kind="distribution", metrics=["full-histogram", "ecdf", "detail-histogram"]), source, "dimsim"), 3)
        with self.assertWarns(inputs.MissingFigureInput):
            self.check(self.renderer.render(dict(id="overlap", kind="overlap-ecdf", matches=[0, 1, 2, 3]), source, "dimsim"), 4)
        self.check(self.renderer.render(dict(id="contributions", kind="component-contributions"), source, "dimsim"), 1)


if __name__ == "__main__":
    unittest.main()
