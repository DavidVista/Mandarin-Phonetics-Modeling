"""Strict TOML configuration and orchestration for independent figure exports."""
from __future__ import annotations

import copy
import math
from pathlib import Path
import tomllib

from .atomic import AtomicRenderer, SUBGROUPS, TRAINING_LABELS, slug
from .core import load_protocol
from .inputs import InputWarnings, load_source


KINDS = {
    "training-objective": ({"training"}, "splits", {"train", "validation"}),
    "training-validation": ({"training"}, "metrics", set(TRAINING_LABELS) - {"objective"}),
    "distance-map": ({"geometry", "reference-geometry"}, None, set()),
    "neighborhood-map": ({"geometry"}, None, set()),
    "properties": ({"geometry"}, "metrics", {"homophony", "polyphony"}),
    "agreement-forest": ({"geometry"}, "metrics", {"spearman", "controlled-match", "trade-off", "same-mask", "same-mask-000", "same-mask-others"}),
    "agreement-radar": ({"geometry", "reference-geometry"}, None, set()),
    "mask-coefficients": ({"geometry"}, None, set()),
    "distribution": ({"distribution"}, "metrics", {"full-histogram", "ecdf", "detail-histogram"}),
    "overlap-ecdf": ({"distribution"}, "matches", {0, 1, 2, 3}),
    "component-contributions": ({"distribution"}, None, set()),
}


def _keys(value, allowed, required, context):
    if not isinstance(value, dict) or set(value) - allowed or required - set(value):
        raise ValueError(f"{context}: invalid keys; required={sorted(required)}, allowed={sorted(allowed)}")


def _text(value, context, safe=False):
    if not isinstance(value, str) or not value.strip() or (safe and slug(value) != value):
        raise ValueError(f"{context}: expected {'a lowercase slug' if safe else 'a nonempty string'}")


def _list(value, context):
    if not isinstance(value, list) or not value or any(isinstance(item, (dict, list)) for item in value) or len(set(value)) != len(value):
        raise ValueError(f"{context}: expected a nonempty list of unique values")


def _axes(settings):
    _keys(settings, {"xlim", "ylim", "xticks", "yticks", "xstep", "ystep"}, set(), "axes")
    for axis in ("x", "y"):
        if axis + "ticks" in settings and axis + "step" in settings:
            raise ValueError("Explicit ticks and tick step are mutually exclusive")
        for name in (axis + "lim", axis + "ticks"):
            if name in settings:
                values = settings[name]
                if (not isinstance(values, list) or not values or (name.endswith("lim") and len(values) != 2)
                        or any(type(value) not in (int, float) or not math.isfinite(value) for value in values)
                        or any(a >= b for a, b in zip(values, values[1:]))):
                    raise ValueError(f"{name}: expected ascending finite values")
        name = axis + "step"
        if name in settings and (type(settings[name]) not in (int, float) or not math.isfinite(settings[name]) or settings[name] <= 0):
            raise ValueError(f"{name}: expected a finite positive number")


def load_render_config(path):
    path = Path(path).resolve()
    config = tomllib.loads(path.read_text(encoding="utf-8"))
    _keys(config, {"schema_version", "input_root", "output_root", "export", "style", "sources", "figures"},
          {"schema_version", "input_root", "output_root", "sources", "figures"}, "render config")
    if type(config["schema_version"]) is not int or config["schema_version"] != 1:
        raise ValueError("Unsupported render configuration schema")
    for key in ("input_root", "output_root"):
        _text(config[key], key)
        config[key] = (path.parent / config[key]).resolve()
    export = config.setdefault("export", {})
    _keys(export, {"formats", "dpi", "overwrite"}, set(), "export")
    if export.get("formats", ["png", "eps"]) != ["png", "eps"] or type(export.get("dpi", 300)) is not int or export.get("dpi", 300) != 300:
        raise ValueError("Export requires PNG and EPS at 300 dpi")
    if type(export.get("overwrite", False)) is not bool:
        raise ValueError("export.overwrite must be boolean")
    if not isinstance(config.setdefault("style", {}), dict):
        raise ValueError("style must be a mapping")
    load_protocol(style_overrides=config["style"])
    for key in ("sources", "figures"):
        if not isinstance(config[key], list) or not config[key]:
            raise ValueError(f"{key}: expected a nonempty list")
    sources = {}
    for source in config["sources"]:
        _keys(source, {"id", "kind", "mode", "path", "runs"}, {"id", "kind", "mode"}, "source")
        for key in ("id", "mode"):
            _text(source[key], f"source.{key}", safe=True)
        _text(source["kind"], "source.kind")
        if source["id"] in sources or source["kind"] not in {"training", "geometry", "reference-geometry", "distribution"}:
            raise ValueError("Duplicate source ID or unsupported source kind")
        if source["kind"] == "training":
            if "path" in source or not isinstance(source.get("runs"), dict) or not source["runs"]:
                raise ValueError("Training source requires a nonempty runs mapping")
            for model, directory in source["runs"].items():
                _text(model, "run model")
                _text(directory, "run directory")
        else:
            if "runs" in source:
                raise ValueError("Report sources use path, not runs")
            _text(source.get("path"), "source.path")
        sources[source["id"]] = source
    ids = set()
    for request in config["figures"]:
        _keys(request, {"id", "kind", "source", "models", "metrics", "splits", "matches", "axes"}, {"id", "kind", "source"}, "figure")
        _text(request["id"], "figure.id", safe=True)
        _text(request["kind"], "figure.kind")
        _text(request["source"], "figure.source")
        if request["id"] in ids or request["kind"] not in KINDS or request["source"] not in sources:
            raise ValueError("Duplicate figure ID, unsupported kind, or unknown source")
        ids.add(request["id"])
        kinds, dimension, values = KINDS[request["kind"]]
        if sources[request["source"]]["kind"] not in kinds:
            raise ValueError(f"{request['id']}: incompatible source kind")
        if {"metrics", "splits", "matches"} & set(request) != ({dimension} if dimension else set()):
            raise ValueError(f"{request['id']}: invalid expansion dimensions")
        if dimension:
            _list(request[dimension], dimension)
            if any(item not in values or (dimension == "matches" and type(item) is not int) for item in request[dimension]):
                raise ValueError(f"{request['id']}: unsupported {dimension}")
        if "models" in request:
            if sources[request["source"]]["kind"] == "distribution":
                raise ValueError("Distribution requests do not select models")
            if request["models"] != "all":
                _list(request["models"], "models")
                for model in request["models"]:
                    _text(model, "model")
        _axes(request.get("axes", {}))
    return config


def _stems(request, models):
    name, kind = request["id"], request["kind"]
    if kind == "training-objective":
        return [f"{name}-{slug(model)}-{split}" for model in models for split in request["splits"]]
    if kind == "training-validation":
        return [f"{name}-{slug(model)}-{slug(metric)}" for model in models for metric in request["metrics"]]
    if kind in {"distance-map", "neighborhood-map"}:
        return [f"{name}-{slug(model)}" for model in models]
    if kind in {"properties", "agreement-forest", "distribution"}:
        return [f"{name}-{slug(metric)}" for metric in request["metrics"]]
    if kind == "overlap-ecdf":
        return [f"{name}-{matches}-matches" for matches in request["matches"]]
    return [name]


def render_from_config(path, *, input_root=None, output_root=None, style_overrides=None, only=None, overwrite=None):
    config = load_render_config(path)
    for key, override in (("input_root", input_root), ("output_root", output_root)):
        if override is not None:
            config[key] = Path(override).resolve()
    style = copy.deepcopy(config["style"])
    for key, value in (style_overrides or {}).items():
        if isinstance(value, dict) and isinstance(style.get(key), dict):
            style[key].update(value)
        else:
            style[key] = value
    protocol = load_protocol(style_overrides=style)
    allow_overwrite = config["export"].get("overwrite", False) if overwrite is None else overwrite
    requests = config["figures"]
    if only is not None:
        selected = set(only)
        if not selected or selected - {request["id"] for request in requests}:
            raise ValueError("--only must select existing figure request IDs")
        requests = [request for request in requests if request["id"] in selected]
    specs = {source["id"]: source for source in config["sources"]}
    destination = config["output_root"] / "figures"
    for spec in specs.values():
        directories = spec["runs"].values() if spec["kind"] == "training" else [spec["path"]]
        for directory in directories:
            source_root = (config["input_root"] / directory).resolve()
            if destination.is_relative_to(source_root) or source_root.is_relative_to(destination):
                raise ValueError("Output figures must be separate from all input sources")
    notices = InputWarnings()
    sources = {source_id: load_source(specs[source_id], config["input_root"], notices) for source_id in dict.fromkeys(request["source"] for request in requests)}
    # Validate all destinations before the first export, including sidecars.
    planned = set()
    for request in requests:
        spec, source = specs[request["source"]], sources[request["source"]]
        available = [] if source is None else (source.models if hasattr(source, "runs") else (source.config["models"] if request["kind"] == "properties" else source.systems))
        models = available if request.get("models", "all") == "all" else request["models"]
        if len({slug(model) for model in models}) != len(models):
            raise ValueError("Model filename normalization collision")
        if request["kind"] == "mask-coefficients" and "DIMSIM" in models and len(models) > 1:
            raise ValueError("Use separate mask-profile requests for DIMSIM and encoder units")
        family = "training" if spec["kind"] == "training" else ("distribution" if spec["kind"] == "distribution" else "geometry")
        for stem in _stems(request, models):
            for extension in ("png", "eps", "metadata.json"):
                target = destination / f"{spec['mode']}-{family}" / SUBGROUPS[request["kind"]] / f"{stem}.{extension}"
                key = str(target).casefold()
                if key in planned:
                    raise ValueError(f"Duplicate output destination: {target}")
                if target.exists() and not allow_overwrite:
                    raise FileExistsError(f"Output exists; use --overwrite: {target}")
                planned.add(key)
    renderer = AtomicRenderer(protocol, config["output_root"], notices=notices, overwrite=allow_overwrite)
    created = skipped = omitted = 0
    for request in requests:
        result = renderer.render(request, sources[request["source"]], specs[request["source"]]["mode"])
        created += len(result.paths) // 2
        skipped += result.skipped
        omitted += result.omitted_series
    return {"created_pairs": created, "skipped": skipped, "omitted_series": omitted,
            "warnings": len(notices.messages), "output_root": str(config["output_root"])}


def parse_style_settings(settings):
    """Parse repeatable dotted key=TOML-value CLI overrides."""
    result = {}
    for setting in settings:
        key, separator, value = setting.partition("=")
        parts = key.split(".")
        if not separator or len(parts) > 2 or any(not part.isidentifier() for part in parts):
            raise ValueError("--set-style requires key=value or section.key=value")
        parsed = tomllib.loads("value = " + value)["value"]
        if len(parts) == 1:
            result[parts[0]] = parsed
        else:
            section = result.setdefault(parts[0], {})
            if not isinstance(section, dict):
                raise ValueError("Conflicting --set-style settings")
            section[parts[1]] = parsed
    return result
