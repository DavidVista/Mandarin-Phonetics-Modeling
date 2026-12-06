"""Use the independent atomic renderers while publishing new pipeline reports."""
from __future__ import annotations

import html
from pathlib import Path

from .atomic import AtomicRenderer, RenderResult, slug
from .core import load_protocol
from .inputs import ArtifactReader, InputWarnings, ReportSource, load_source
from .labels import radar_requests, validate_figure_layout, ordered_property_models, configured_radars


def add_figure_links(page, paths):
    """Link only files actually exported, using paths relative to the report."""
    page = Path(page)
    if not page.is_file():
        return
    pngs = [Path(path) for path in paths if Path(path).suffix == ".png"]
    if not pngs:
        return
    links = []
    for path in pngs:
        relative = path.relative_to(page.parent).as_posix()
        eps = path.with_suffix(".eps").relative_to(page.parent).as_posix()
        links.append(f'<li>{html.escape(path.stem)}: <a href="{html.escape(relative)}">PNG</a> · <a href="{html.escape(eps)}">EPS</a></li>')
    section = '<section><h2>Figures</h2><ul>' + ''.join(links) + '</ul></section>'
    text = page.read_text(encoding="utf-8")
    marker = "</body>" if "</body>" in text else "</html>"
    page.write_text(text.replace(marker, section + marker), encoding="utf-8")


def _render(renderer, requests, source, mode):
    total = RenderResult()
    for request in requests:
        result = renderer.render(request, source, mode)
        total.paths.extend(result.paths)
        total.skipped += result.skipped
        total.omitted_series += result.omitted_series
    return total


def render_training_report(root, runs):
    """Render all supported saved training metrics without architecture rules."""
    notices = InputWarnings()
    source = load_source({"id": "training", "kind": "training", "runs": runs}, Path.cwd(), notices)
    complete = [run for run in source.runs.values() if run.manifest]
    if not complete:
        notices.missing("training", "no available runs")
        return RenderResult()
    encoder = complete[0].manifest.get("config", {}).get("architecture", {}).get("encoder", {})
    mode = slug(encoder.get("type", "encoder").removeprefix("char_"))
    # Request only metrics declared somewhere in the source. A metric absent
    # in one of the requested models still emits the ordinary missing warning.
    available = set()
    for run in complete:
        for seed in run.manifest["seeds"]:
            history = run.json(f"seed-{seed}/history.json")
            for epoch in (history or {}).get("epochs", []):
                available.update(epoch.get("validation", {}))
    from .atomic import TRAINING_LABELS
    metrics = [metric for metric in TRAINING_LABELS if metric != "objective" and metric in available]
    requests = [{"id": "objectives", "kind": "training-objective", "models": "all", "splits": ["train", "validation"]}]
    if metrics:
        requests.append({"id": "validation", "kind": "training-validation", "models": "all", "metrics": metrics})
    return _render(AtomicRenderer(load_protocol(), root, notices=notices), requests, source, mode)


def render_report_figures(root, kind, mode, *, comparison_models=None, fixed_systems=(), provenance=None):
    """Render a fresh report's saved inputs before its manifest is sealed."""
    root = Path(root).resolve()
    notices = InputWarnings()
    reader = ArtifactReader(root, kind, notices)
    config = reader.json("config.json")
    if config is None:
        return RenderResult(skipped=1)
    config = dict(config)
    figure_layout = config.get('figure_layout', {})
    validate_figure_layout(figure_layout)
    config["deterministic_sources"] = list(dict.fromkeys([*config.get("deterministic_sources", []), *fixed_systems]))
    source = ReportSource(kind, kind, reader, config, publishing=True, provenance=provenance or {})
    if kind == "distribution":
        requests = [
            {"id": "distributions", "kind": "distribution", "metrics": ["full-histogram", "ecdf", "detail-histogram"]},
            {"id": "overlap", "kind": "overlap-ecdf", "matches": [0, 1, 2, 3]},
            {"id": "contributions", "kind": "component-contributions"},
        ]
    elif kind == "reference-geometry":
        requests = [
            {"id": "distances", "kind": "distance-map", "models": [s for s in config["systems"] if s != "Component mismatch count"]},
            {"id": "agreement-radar", "kind": "agreement-radar", "models": config["systems"][1:]},
        ]
    elif kind == "geometry":
        models = config["models"]
        comparisons = models if comparison_models is None else comparison_models
        requests = [
            {"id": "distances", "kind": "distance-map", "models": models},
            {"id": "neighborhood", "kind": "neighborhood-map", "models": "all"},
            *[{"id": "properties", "kind": "properties",
               "models": ordered_property_models(models, figure_layout.get('property_orders', {}).get(metric, [])),
               "metrics": [metric]} for metric in ('homophony', 'polyphony')],
            {"id": "agreement", "kind": "agreement-forest", "models": comparisons,
             "metrics": ["spearman", "controlled-match", "trade-off", "same-mask", "same-mask-000", "same-mask-others"]},
            {"id": "mask-profile", "kind": "mask-coefficients", "models": models},
            {"id": "reference-mask-profile", "kind": "mask-coefficients", "models": ["DIMSIM"]},
        ]
        controls = [model for model in comparisons if model not in models]
        architecture = 'char_bilstm' if mode.lower() in ('bilstm', 'char_bilstm', 'char-bilstm') else mode.lower()
        requests.extend(configured_radars(radar_requests(mode, comparisons, control=controls[0] if controls else None),
                                         architecture, figure_layout))
    else:
        raise ValueError(f"Unsupported pipeline figure source: {kind}")
    result = _render(AtomicRenderer(load_protocol(style_overrides=config.get('style_overrides')), root, notices=notices), requests, source, slug(mode))
    page = root / ("encoder_geometry.html" if kind == "geometry" else "reference_geometry.html")
    add_figure_links(page, result.paths)
    return result
