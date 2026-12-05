"""Read numerical rendering inputs without executing or publishing analyses."""
from __future__ import annotations

import csv
from dataclasses import dataclass, field
from hashlib import sha256
import io
import json
import math
from pathlib import Path
import warnings

import numpy as np


class MissingFigureInput(UserWarning):
    """A requested source, panel, or comparison series is unavailable."""


@dataclass
class InputWarnings:
    messages: list[str] = field(default_factory=list)
    _seen: set = field(default_factory=set, repr=False)

    def missing(self, context, reason, path=None, *, key=None):
        message = f"{context}: {reason}" + (f" [{path}]" if path is not None else "")
        identity = message if key is None else key
        if identity in self._seen:
            return
        self._seen.add(identity)
        self.messages.append(message)
        warnings.warn(message, MissingFigureInput, stacklevel=2)


def _number(value, context):
    if isinstance(value, bool):
        raise ValueError(f"{context}: expected a finite number")
    try:
        number = float(value)
    except (ValueError, TypeError) as exc:
        raise ValueError(f"{context}: expected a finite number") from exc
    if not math.isfinite(number):
        raise ValueError(f"{context}: nonfinite number")
    return number


def _seeds(values, context):
    if (not isinstance(values, list) or not values
            or any(type(seed) is not int for seed in values) or len(set(values)) != len(values)):
        raise ValueError(f"{context}: invalid seed inventory")
    return values


@dataclass
class ArtifactReader:
    root: Path
    context: str
    notices: InputWarnings
    manifest: dict = field(default_factory=dict)
    hashes: dict[str, str] = field(default_factory=dict)
    _cache: dict = field(default_factory=dict, repr=False)

    def has_artifact(self, name):
        inventory = self.manifest.get("artifacts")
        if isinstance(inventory, list):
            return any(entry.get("path") == name for entry in inventory)
        return name in inventory if isinstance(inventory, dict) else (self.root / name).is_file()

    def read(self, name):
        """Read only requested artifacts; never require model checkpoint files."""
        path = (self.root / name).resolve()
        if not path.is_relative_to(self.root.resolve()):
            raise ValueError(f"{self.context}: artifact path escapes source: {name}")
        if name in self._cache:
            return self._cache[name]
        if not path.is_file():
            self.notices.missing(self.context, f"missing artifact {name}", path)
            self._cache[name] = None
            return None
        raw = path.read_bytes()
        digest = sha256(raw).hexdigest()
        inventory = self.manifest.get("artifacts")
        if inventory is not None:
            if isinstance(inventory, list):
                inventory = {entry["path"]: entry["sha256"] for entry in inventory}
            if not isinstance(inventory, dict):
                raise ValueError(f"{self.context}: invalid artifact inventory")
            expected = inventory.get(name)
            if expected is None:
                self.notices.missing(self.context, f"artifact not declared in manifest: {name}", path)
                self._cache[name] = None
                return None
            if digest != expected:
                raise ValueError(f"{self.context}: artifact checksum mismatch: {path}")
        self.hashes[name] = digest
        self._cache[name] = raw
        return raw

    def json(self, name):
        raw = self.read(name)
        return None if raw is None else json.loads(raw.decode("utf-8"))

    def table(self, name, required=()):
        raw = self.read(f"tables/{name}.csv")
        if raw is None:
            return None
        reader = csv.DictReader(io.StringIO(raw.decode("utf-8-sig")))
        if reader.fieldnames is None or set(required) - set(reader.fieldnames):
            raise ValueError(f"{self.context}: invalid columns in {name}")
        rows = list(reader)
        if any(None in row or any(value is None for value in row.values()) for row in rows):
            raise ValueError(f"{self.context}: malformed rows in {name}")
        return rows

    def arrays(self, name, required=()):
        raw = self.read(name)
        if raw is None:
            return None
        with np.load(io.BytesIO(raw), allow_pickle=False) as archive:
            if set(required) - set(archive.files):
                raise ValueError(f"{self.context}: missing arrays in {name}")
            return {key: archive[key] for key in archive.files}

    def open(self):
        manifest = self.json("manifest.json")
        if manifest is None:
            return False
        if not isinstance(manifest, dict) or manifest.get("schema_version") not in (1, 2):
            raise ValueError(f"{self.context}: unsupported manifest schema")
        if "identity_sha256" in manifest:
            identity = json.dumps(manifest.get("identity"), sort_keys=True,
                                  ensure_ascii=False, separators=(",", ":"), allow_nan=False)
            if sha256(identity.encode()).hexdigest() != manifest["identity_sha256"]:
                raise ValueError(f"{self.context}: identity checksum mismatch")
        self.manifest = manifest
        return True


@dataclass
class TrainingSource:
    id: str
    runs: dict[str, ArtifactReader]
    notices: InputWarnings

    @property
    def models(self):
        return list(self.runs)

    def series(self, model, split, metric):
        """Return a complete seedwise curve and sample SD, or omit the series."""
        context = f"{self.id}/{model}/{split}/{metric}"
        if model not in self.runs:
            self.notices.missing(context, "model unavailable")
            return None
        run = self.runs[model]
        if not run.manifest:
            self.notices.missing(context, "run unavailable", run.root)
            return None
        seeds = _seeds(run.manifest.get("seeds"), context)
        curves, selected, grid = [], {}, None
        for seed in seeds:
            history = run.json(f"seed-{seed}/history.json")
            if history is None:
                return None
            epochs = history.get("epochs") if isinstance(history, dict) else None
            if not isinstance(epochs, list) or not epochs or any(not isinstance(row, dict) for row in epochs):
                raise ValueError(f"{context}: invalid epoch history")
            indices = [row.get("epoch") for row in epochs]
            if any(type(index) is not int for index in indices) or indices != list(range(1, len(epochs) + 1)):
                raise ValueError(f"{context}: invalid epoch grid")
            if grid is not None and indices != grid:
                raise ValueError(f"{context}: inconsistent seed epoch grids")
            grid = indices
            values = []
            for row in epochs:
                metrics = row.get(split, {})
                if not isinstance(metrics, dict):
                    raise ValueError(f"{context}: invalid split metrics")
                if metrics.get(metric) is None:
                    self.notices.missing(context, f"metric unavailable at seed {seed}, epoch {row['epoch']}; omitted series")
                    return None
                values.append(_number(metrics[metric], context))
            curves.append(values)
            if split == "validation" and metric == "objective":
                summary = run.json(f"seed-{seed}/summary.json")
                best = None if summary is None else summary.get("best_epoch")
                if best is None:
                    self.notices.missing(context, f"selected epoch unavailable for seed {seed}")
                elif type(best) is not int or best not in indices:
                    raise ValueError(f"{context}: selected epoch outside history")
                else:
                    selected[seed] = (best, values[best - 1])
        values = np.asarray(curves)
        return dict(model=model, split=split, metric=metric, seeds=seeds,
                    epochs=np.asarray(grid), values=values, mean=values.mean(axis=0),
                    sd=values.std(axis=0, ddof=1) if len(seeds) > 1 else None,
                    selected_epochs=selected)


@dataclass
class ReportSource:
    id: str
    kind: str
    reader: ArtifactReader
    config: dict
    publishing: bool = False
    provenance: dict = field(default_factory=dict)
    _derived: dict = field(default_factory=dict, repr=False)

    @property
    def comparison_systems(self):
        systems = list(self.systems)
        if self.reader.has_artifact("tables/agreement_summary_seedwise.csv"):
            for row in self.reader.table("agreement_summary_seedwise", ("system",)) or []:
                if row["system"] not in systems:
                    systems.append(row["system"])
        return systems

    @property
    def systems(self):
        if self.kind == "geometry":
            return ["DIMSIM", *self.config["models"]]
        return self.config.get("systems", [])

    @property
    def seeds(self):
        return self.config.get("seeds", [])

    @property
    def fixed_systems(self):
        """Static reference systems have no training-seed uncertainty."""
        if self.kind == "reference-geometry":
            return self.systems
        return ["DIMSIM", *self.config.get("deterministic_sources", [])]

    def geometry(self, seed=None):
        """Read distance/map data lazily, retaining unavailable diagonal entries."""
        if self.kind not in {"geometry", "reference-geometry"}:
            raise ValueError("geometry data requires a geometry source")
        if seed is not None and seed not in self.seeds:
            self.reader.notices.missing(self.id, f"seed {seed} unavailable")
            return None
        inventory = self.reader.json("data/inventory.json")
        name = (f"data/seed-{seed}.npz" if seed is not None else "data/across-seeds.npz") if self.kind == "geometry" else "data/distances.npz"
        arrays = self.reader.arrays(name, required=("distances",))
        if inventory is None or arrays is None:
            return None
        labels = inventory.get("labels")
        if not isinstance(labels, list) or len(set(labels)) != len(labels):
            raise ValueError(f"{self.id}: invalid reading inventory")
        distances = arrays["distances"]
        if distances.shape != (len(self.systems), len(labels), len(labels)):
            raise ValueError(f"{self.id}: distances and system/reading inventory disagree")
        if not np.issubdtype(distances.dtype, np.number) or np.isinf(distances).any():
            raise ValueError(f"{self.id}: invalid distances")
        off_diagonal = ~np.eye(len(labels), dtype=bool)
        if not np.isfinite(distances[:, off_diagonal]).all():
            raise ValueError(f"{self.id}: nonfinite off-diagonal distances")
        if self.kind == "reference-geometry":
            if "systems" in arrays and arrays["systems"].tolist() != self.systems:
                raise ValueError(f"{self.id}: matrix system order disagrees with config")
            maps = self.reader.arrays("data/map_data.npz")
            if maps is not None:
                arrays.update(maps)
        return dict(inventory=inventory, arrays=arrays, systems=self.systems)

    def distribution(self):
        if self.kind != "distribution":
            raise ValueError("distribution data requires a distribution source")
        arrays = self.reader.arrays("data/distribution_plot_data.npz",
                                    required=("distance", "overlap_mask", "full_histogram_edges", "detail_values"))
        if arrays is None:
            return None
        distance, masks = arrays["distance"], arrays["overlap_mask"]
        edges, detail = arrays["full_histogram_edges"], arrays["detail_values"]
        if (distance.ndim != 1 or masks.shape != distance.shape or not np.isfinite(distance).all()
                or edges.ndim != 1 or len(edges) < 2 or not np.isfinite(edges).all()
                or not (np.diff(edges) > 0).all() or detail.ndim != 1 or not np.isfinite(detail).all()):
            raise ValueError(f"{self.id}: invalid distribution arrays")
        return arrays

    def component_shares(self):
        if self.kind != "distribution":
            raise ValueError("component shares require a distribution source")
        rows = self.reader.json("data/component_shares.json")
        if rows is not None:
            if not isinstance(rows, list):
                raise ValueError(f"{self.id}: component shares must be a list")
            for row in rows:
                for key in ("initial_share", "final_share", "tone_share"):
                    if key not in row:
                        raise ValueError(f"{self.id}: missing component share column {key}")
                    if row[key] is not None and not 0 <= _number(row[key], self.id) <= 1:
                        raise ValueError(f"{self.id}: component share outside [0, 1]")
        return rows

    def mask_profiles(self, systems=None):
        """Return one complete seedwise summary per model and overlap mask."""
        systems = self.systems if systems is None else systems
        rows = self.reader.table("mask_profiles", ("seed", "system", "mask", "mean_similarity"))
        records = [dict(row, seed=int(row["seed"]), metric=row["mask"], value=row["mean_similarity"])
                   for row in rows or []]
        return summarize_seedwise(records, systems, [f"{i:03b}" for i in range(8)], self.config.get('seeds_by_system', self.seeds),
                                  notices=self.reader.notices, context=self.id,
                                  fixed=self.fixed_systems)


def load_source(spec, input_root, notices=None):
    """Load explicit source metadata; numerical payloads remain lazy."""
    notices = notices if notices is not None else InputWarnings()
    context, kind = spec["id"], spec["kind"]
    root = Path(input_root).resolve()
    if kind == "training":
        runs = {}
        population = None
        for model, directory in spec["runs"].items():
            reader = ArtifactReader((root / directory).resolve(), f"{context}/{model}", notices)
            runs[model] = reader
            if not reader.open():
                continue
            manifest = reader.manifest
            if (manifest.get("run_type"), manifest.get("status"), manifest.get("model_id")) != ("training_run", "complete", model):
                raise ValueError(f"{context}/{model}: invalid completed training run")
            seeds = _seeds(manifest.get("seeds"), context)
            current = (manifest.get("experiment_id"), manifest.get("experiment_hashes", {}).get("manifest.json"), frozenset(seeds))
            if not all(current[:2]) or (population is not None and current != population):
                raise ValueError(f"{context}: training experiment or seed sets disagree")
            population = current
        return TrainingSource(context, runs, notices)
    if kind not in {"geometry", "reference-geometry", "distribution"}:
        raise ValueError(f"{context}: unsupported source kind {kind}")
    reader = ArtifactReader((root / spec["path"]).resolve(), context, notices)
    if not reader.open():
        return None
    config = reader.json("config.json")
    if config is None:
        return None
    if not isinstance(config, dict):
        raise ValueError(f"{context}: invalid report config")
    if kind == "geometry":
        models = config.get("models")
        if not isinstance(models, list) or not models or len(set(models)) != len(models):
            raise ValueError(f"{context}: invalid model inventory")
        _seeds(config.get("seeds"), context)
        identity = reader.manifest.get("identity", {})
        if identity.get("models") != models or identity.get("seeds") != config["seeds"]:
            raise ValueError(f"{context}: config and manifest inventories disagree")
    elif kind == "reference-geometry":
        systems = config.get("systems")
        if not isinstance(systems, list) or not systems or len(set(systems)) != len(systems):
            raise ValueError(f"{context}: invalid system inventory")
    return ReportSource(context, kind, reader, config)


def summarize_seedwise(rows, systems, metrics, seeds, *, notices, context, fixed=()):
    """Aggregate complete seed sets only; keep support in memory."""
    result = []
    for system in systems:
        for metric in metrics:
            label = f"{context}/{system}/{metric}"
            selected = [row for row in rows if row["system"] == system and row["metric"] == metric]
            expected = seeds.get(system, []) if isinstance(seeds, dict) else seeds if seeds else [None]
            if not expected:
                notices.missing(label, "missing declared seed inventory")
                continue
            observed = [row["seed"] for row in selected]
            if len(set(observed)) != len(observed) or set(observed) - set(expected):
                raise ValueError(f"{label}: duplicate or unexpected seed rows")
            if set(observed) != set(expected) or any(row["value"] in (None, "") for row in selected):
                notices.missing(label, "incomplete seed metrics; omitted series", key=(context, system, metric))
                continue
            values = [_number(row["value"], label) for row in selected]
            result.append(dict(system=system, metric=metric, mean=float(np.mean(values)),
                               sd=float(np.std(values, ddof=1)) if len(values) > 1 and system not in fixed else None,
                               training_seeds=0 if system in fixed else len(values), support=selected))
    return result


AGREEMENT_TABLES = (
    ("pairwise_spearman", None, "spearman", {None: "spearman"}),
    ("dimsim_agreement", "slice", "agreement", {"Controlled match": "controlled-match", "Trade-off": "trade-off"}),
    ("same_mask_breakdown", "scope", "agreement", {"Same mask": "same-mask", "Same mask 000": "same-mask-000", "Same mask excluding 000": "same-mask-others"}),
)


def agreement_summary(source, systems=None, metrics=None):
    """Build the forest/radar metrics from saved seedwise numerical tables."""
    systems = source.systems if systems is None else systems
    metrics = [value for *_, mapping in AGREEMENT_TABLES for value in mapping.values()] if metrics is None else metrics
    records = []
    # Published unified summaries include any explicitly evaluated controls.
    # Use the declared artifact schema, never a run name or architecture rule.
    unified = "tables/agreement_summary_seedwise.csv"
    if unified in source.reader.manifest.get("artifacts", {}) or (source.publishing and (source.reader.root / unified).is_file()):
        rows = source.reader.table("agreement_summary_seedwise", ("seed", "system", "metric", "value"))
        names = {"Spearman": "spearman", "Controlled match": "controlled-match", "Trade-off": "trade-off",
                 "Same mask": "same-mask", "Same mask: 000": "same-mask-000", "Same mask: Others": "same-mask-others"}
        records = [dict(row, seed=int(row["seed"]), metric=names.get(row["metric"], row["metric"]))
                   for row in rows or []]
    missing_metrics = set(metrics) - {row["metric"] for row in records}
    for name, dimension, value_key, mapping in AGREEMENT_TABLES:
        if not set(mapping.values()) & missing_metrics:
            continue
        required = ["system", value_key] + ([dimension] if dimension else []) + (["seed"] if source.seeds else [])
        reconstruct = name == "same_mask_breakdown" and source.kind == "reference-geometry" and not source.reader.has_artifact(f"tables/{name}.csv")
        if reconstruct:
            source.reader.notices.missing(source.id, "Same mask table unavailable; reconstructing from saved DIMSIM/model distances", source.reader.root / f"tables/{name}.csv", key=(source.id, name))
        rows = None if reconstruct else source.reader.table(name, required)
        if rows is None and name == "same_mask_breakdown" and source.kind == "reference-geometry":
            if "same-mask" not in source._derived:
                from ..evaluation.same_mask import same_mask_records
                payload = source.geometry()
                source._derived["same-mask"] = [] if payload is None else same_mask_records(
                    payload["inventory"]["components"], payload["arrays"]["distances"], source.systems,
                    source.config["tolerance"])
            records.extend(row for row in source._derived["same-mask"] if row["metric"] in missing_metrics)
            continue
        for row in rows or []:
            metric = mapping.get(row[dimension] if dimension else None)
            if metric in missing_metrics:
                records.append(dict(row, seed=int(row["seed"]) if source.seeds else None,
                                    metric=metric, value=row[value_key]))
    return summarize_seedwise(records, systems, metrics, source.config.get('seeds_by_system', source.seeds),
                              notices=source.reader.notices, context=source.id,
                              fixed=source.fixed_systems)


def properties_summary(source, systems=None, metrics=("homophony", "polyphony")):
    """Reconstruct Core homophony and main-slice polyphony without side files."""
    if source.kind != "geometry":
        raise ValueError("properties require an encoder geometry source")
    systems = source.config["models"] if systems is None else systems
    unified = "tables/representation_properties_seedwise.csv"
    if unified in source.reader.manifest.get("artifacts", {}) or (source.publishing and (source.reader.root / unified).is_file()):
        rows = source.reader.table("representation_properties_seedwise", ("seed", "system", "metric", "value"))
        records = [dict(row, seed=int(row["seed"]), metric=row["metric"].lower()) for row in rows or []]
        return summarize_seedwise(records, systems, metrics, source.config.get('seeds_by_system', source.seeds),
                                  notices=source.reader.notices, context=source.id,
                                  fixed=source.fixed_systems)
    records = []
    unavailable = set()
    if "homophony" in metrics:
        rows = source.reader.table("diagnostic_full_match", ("seed", "system", "pinyin", "estimator", "occurrences", "characters", "candidates", "wins", "ties"))
        # Full Match contains only readings represented by >=2 characters.
        # Determine eligibility from support, then require every Core row per
        # model/seed; single-character inventory entries are not missing data.
        inventory = source.reader.json("data/inventory.json")
        labels = None if inventory is None else inventory.get("labels")
        if inventory is not None and not isinstance(labels, list):
            raise ValueError(f"{source.id}: missing reading inventory")
        if rows is None or labels is None:
            unavailable.add("homophony")
        if rows is not None and labels is not None:
            support_by_seed = {seed: {} for seed in source.seeds}
            indexes = {}
            for model in source.config["models"]:
                for seed in source.seeds:
                    subset = [row for row in rows if row["system"] == model and int(row["seed"]) == seed and row["estimator"] == "different_characters"]
                    index = {row["pinyin"]: row for row in subset}
                    if len(index) != len(subset):
                        raise ValueError(f"{source.id}: duplicate homophony reading rows")
                    if set(index) - set(labels):
                        raise ValueError(f"{source.id}: Full Match readings outside inventory")
                    indexes[model, seed] = index
                    for label, row in index.items():
                        support = (_number(row["occurrences"], source.id), _number(row["characters"], source.id))
                        previous = support_by_seed[seed].setdefault(label, support)
                        if previous != support:
                            raise ValueError(f"{source.id}: homophony support differs across models")
            eligible = [{label for label, (occurrences, characters) in support.items() if occurrences > 10 and characters >= 3}
                        for support in support_by_seed.values()]
            core = set.intersection(*eligible) if eligible else set()
            if not core:
                source.reader.notices.missing(source.id, "Core homophony unavailable or empty")
                unavailable.add("homophony")
            for model in systems:
                for seed in source.seeds:
                    subset = indexes.get((model, seed), {})
                    if not core or not core <= subset.keys():
                        if core:
                            source.reader.notices.missing(f"{source.id}/{model}/homophony", f"Core readings unavailable for seed {seed}; omitted series", key=(source.id, model, "homophony"))
                        continue
                    rates = []
                    for label in sorted(core):
                        row = subset[label]
                        count = _number(row["candidates"], source.id)
                        if count <= 0:
                            raise ValueError(f"{source.id}: Core reading has no comparisons")
                        rate = (_number(row["wins"], source.id) + .5 * _number(row["ties"], source.id)) / count
                        if not 0 <= rate <= 1:
                            raise ValueError(f"{source.id}: invalid homophony rate")
                        rates.append(rate)
                    records.append(dict(seed=seed, system=model, metric="homophony", value=float(np.mean(rates)), core_readings=len(core)))
    if "polyphony" in metrics:
        rows = source.reader.table("polyphony_summary", ("seed", "system", "slice", "population", "score"))
        for row in rows or []:
            if row["slice"] == "main" and row["population"] == "main":
                records.append(dict(row, seed=int(row["seed"]), metric="polyphony", value=row["score"]))
    return summarize_seedwise(records, systems, [metric for metric in metrics if metric not in unavailable], source.config.get('seeds_by_system', source.seeds),
                              notices=source.reader.notices, context=source.id,
                              fixed=source.fixed_systems)
