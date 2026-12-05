"""Atomic static renderers for saved numerical artifacts, independent of CLI."""
from __future__ import annotations

from colorsys import hls_to_rgb
from dataclasses import dataclass, field
from hashlib import sha256
import math
from pathlib import Path
import re

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import EngFormatter, MaxNLocator, MultipleLocator, PercentFormatter
import numpy as np

from .core import COMPONENT_FILLS, DISTANCE_COLORS, apply_style, atomic_layout, export_figure, fit_atomic_content
from .inputs import InputWarnings, agreement_summary, properties_summary
from .labels import system_label as _label


RADAR_METRICS = ("controlled-match", "trade-off", "same-mask-000", "same-mask-others")
RADAR_LABELS = ("Controlled\nmatch", "Trade-off", "Same mask:\n000", "Same mask:\nOthers")
TRAINING_LABELS = {"objective": "Objective", "component_ce": "Component CE", "cosine": "Cosine distance",
                   "invalid_if_rate": "Share", "syllable_accuracy": "Accuracy", "joint_ift_accuracy": "Accuracy",
                   "initials_accuracy": "Accuracy", "finals_accuracy": "Accuracy", "tones_accuracy": "Accuracy"}
SUBGROUPS = {"training-objective": "objectives", "training-validation": "validation", "distance-map": "distance-maps",
             "neighborhood-map": "neighborhood-maps", "properties": "properties", "agreement-forest": "agreement",
             "agreement-radar": "agreement", "mask-coefficients": "mask-profiles", "distribution": "distributions",
             "overlap-ecdf": "overlap", "component-contributions": "contributions"}
FOREST_BASELINES = ('Component mismatch count', 'Acoustic targets', 'Wav2vec2 base', 'Wav2vec2 zh-cn')


def slug(value):
    result = re.sub(r"[^a-z0-9]+", "-", str(value).lower()).strip("-")
    if not result:
        raise ValueError(f"Cannot form a figure filename from {value!r}")
    return result


def _encoding(model, protocol):
    key = {"Wav2vec2 base": "base", "Wav2vec2 zh-cn": "zh_cn"}.get(model, model)
    semantic = protocol.registry["semantics"].get(key)
    if semantic is not None:
        is_mask = len(model) == 3 and set(model) <= {"0", "1"}
        label = semantic["label"] if is_mask else _label(model)
        return label, semantic["color"], semantic["linestyle"] if is_mask else "solid", semantic["marker"]
    hue = int(sha256(model.encode()).hexdigest()[:12], 16) / 16**12
    color = "#%02x%02x%02x" % tuple(round(255 * value) for value in hls_to_rgb(hue, .43, .62))
    return _label(model), color, "-", "o"


def _scales(axis, settings):
    allowed = {"xlim", "ylim", "xticks", "yticks", "xstep", "ystep"}
    if set(settings) - allowed:
        raise ValueError(f"Unknown scientific scale settings: {sorted(set(settings) - allowed)}")
    for direction in ("x", "y"):
        obj = getattr(axis, direction + "axis")
        limits = settings.get(direction + "lim")
        ticks = settings.get(direction + "ticks")
        step = settings.get(direction + "step")
        if ticks is not None and step is not None:
            raise ValueError("Explicit ticks and tick step are mutually exclusive")
        if step is not None:
            if isinstance(step, bool) or not isinstance(step, (int, float)) or not math.isfinite(step) or step <= 0:
                raise ValueError("Tick step must be finite and positive")
            obj.set_major_locator(MultipleLocator(step))
        if ticks is not None:
            values = np.asarray(ticks, dtype=float)
            if values.ndim != 1 or not len(values) or not np.isfinite(values).all() or not (np.diff(values) > 0).all():
                raise ValueError("Ticks must be ascending finite values")
            getattr(axis, "set_" + direction + "ticks")(values)
        if limits is not None:
            values = np.asarray(limits, dtype=float)
            if values.shape != (2,) or not np.isfinite(values).all() or values[0] >= values[1]:
                raise ValueError("Axis limits must be two ascending finite values")
            getattr(axis, "set_" + direction + "lim")(values)


@dataclass
class RenderResult:
    paths: list[Path] = field(default_factory=list)
    skipped: int = 0
    omitted_series: int = 0


class AtomicRenderer:
    """Render one config request; input readers and output roots are explicit."""

    def __init__(self, protocol, output_root, *, notices=None, overwrite=False):
        self.protocol = protocol
        self.output_root = Path(output_root).resolve()
        self.notices = notices if notices is not None else InputWarnings()
        self.overwrite = overwrite

    def render(self, request, source, mode):
        if request["kind"] not in SUBGROUPS:
            raise ValueError(f"Unsupported atomic figure kind: {request['kind']}")
        if slug(request["id"]) != request["id"] or slug(mode) != mode:
            raise ValueError("Request ID and mode must be safe lowercase slugs")
        result = RenderResult()
        if source is None:
            self.notices.missing(request["id"], "source unavailable; request skipped")
            result.skipped = 1
            return result
        self._check_output(source)
        with plt.rc_context():
            apply_style(self.protocol)
            kind = request["kind"]
            if kind.startswith("training-"):
                self._training(request, source, mode, result)
            elif kind in {"distance-map", "neighborhood-map"}:
                self._maps(request, source, mode, result)
            elif kind in {"properties", "agreement-forest", "agreement-radar", "mask-coefficients"}:
                self._comparisons(request, source, mode, result)
            else:
                self._distributions(request, source, mode, result)
        return result

    def _check_output(self, source):
        readers = list(source.runs.values()) if hasattr(source, "runs") else [source.reader]
        destination = self.output_root / "figures"
        for reader in readers:
            root = reader.root.resolve()
            if getattr(source, "publishing", False) and root == self.output_root:
                continue  # Fresh, pipeline-owned staging directory, before sealing.
            if destination.is_relative_to(root) or root.is_relative_to(destination):
                raise ValueError("Figure output must be separate from input artifact directories")

    def _models(self, request, available):
        models = list(available) if request.get("models", "all") == "all" else list(request["models"])
        normalized = [slug(model) for model in models]
        if len(set(normalized)) != len(normalized):
            raise ValueError("Duplicate model IDs or filename normalization collision")
        return models

    def _skip(self, request, stem, result, reason):
        self.notices.missing(f"{request['id']}/{stem}", reason)
        result.skipped += 1

    def _save(self, fig, ax, request, source, mode, stem, figure_id, result, data):
        try:
            _scales(ax, request.get("axes", {}))
            fit_atomic_content(fig, self.protocol)
            fig._phonetics_resolution = dict(data, request_id=request["id"],
                                            axis_limits={"x": list(ax.get_xlim()), "y": list(ax.get_ylim())},
                                            figure_inches=fig.get_size_inches().tolist(),
                                            panel_bounds=list(ax.get_position().bounds))
            models = data.get("model_order", [data["model"]] if "model" in data else [])
            fig._phonetics_resolution["series_labels"] = {model: _encoding(model, self.protocol)[0] for model in models}
            fig._phonetics_resolution["series_colors"] = {model: _encoding(model, self.protocol)[1] for model in models}
            readers = list(source.runs.values()) if hasattr(source, "runs") else [source.reader]
            provenance = {"source_digest": sha256(Path(__file__).read_bytes()).hexdigest(),
                          "input_artifacts": {reader.context: dict(reader.hashes) for reader in readers},
                          "aggregation": "mean and sample SD across complete seed sets; fixed sources have no seed SD"}
            if getattr(source, "provenance", None):
                provenance["pipeline"] = source.provenance
            kind = "training" if hasattr(source, "runs") else ("distribution" if source.kind == "distribution" else "geometry")
            output = self.output_root / "figures" / f"{mode}-{kind}" / SUBGROUPS[request["kind"]]
            result.paths.extend(export_figure(fig, output, stem, figure_id, self.protocol,
                                              scientific_provenance=provenance, overwrite=self.overwrite))
        finally:
            plt.close(fig)

    def _legend(self, fig, ax):
        style = self.protocol.style["legend"]
        handles, labels = ax.get_legend_handles_labels()
        if handles:
            fig.legend(handles, labels, loc="upper center", frameon=False,
                       ncol=self._legend_columns(labels), handlelength=style["handle_length_em"],
                       columnspacing=style["column_spacing_em"])

    def _legend_columns(self, labels):
        from matplotlib.font_manager import FontProperties
        from matplotlib.textpath import TextPath
        style = self.protocol.style
        size = style["font"]["legend_pt"]
        font = FontProperties(family=style["font"]["family"], size=size)
        width = max((TextPath((0, 0), str(label), prop=font).get_extents().width for label in labels), default=0)
        cell = (width + size * (style["legend"]["handle_length_em"] + style["legend"]["column_spacing_em"] + 1)) * 25.4 / 72
        available = style["layout"]["panel_width_mm"] + style["layout"]["left_mm"] + style["layout"]["right_mm"]
        return max(1, min(len(labels), style["legend"]["max_per_row"], int(available / max(cell, 1))))

    def _legend_rows(self, count, labels=None):
        columns = self._legend_columns(labels) if labels else self.protocol.style["legend"]["max_per_row"]
        return math.ceil(count / columns)

    def _training(self, request, source, mode, result):
        metrics = ["objective"] if request["kind"] == "training-objective" else request["metrics"]
        splits = request["splits"] if request["kind"] == "training-objective" else ["validation"]
        for model in self._models(request, source.models):
            for metric in metrics:
                for split in splits:
                    suffix = split if metric == "objective" else metric
                    stem = f"{request['id']}-{slug(model)}-{slug(suffix)}"
                    series = source.series(model, split, metric)
                    if series is None:
                        # The input reader already emitted the specific cause.
                        result.skipped += 1
                        continue
                    model_label = _encoding(model, self.protocol)[0]
                    legend_labels = [model_label] + (["±1 SD"] if series["sd"] is not None else []) + (["Selected epoch"] if series["selected_epochs"] else [])
                    fig, ax, _ = atomic_layout(self.protocol, legend_rows=self._legend_rows(len(legend_labels), legend_labels))
                    _, color, _, marker = _encoding(model, self.protocol)
                    ax.plot(series["epochs"], series["mean"], color=color, linestyle="--" if split == "train" else "-",
                            marker=marker if len(series["epochs"]) == 1 else None, label=model_label)
                    if series["sd"] is not None:
                        # Opaque boundary lines preserve SD in both PNG and EPS.
                        for sign in (-1, 1):
                            ax.plot(series["epochs"], series["mean"] + sign * series["sd"], color=color,
                                    linestyle=":", linewidth=self.protocol.style["line"]["interval_pt"],
                                    label="±1 SD" if sign == 1 else None)
                    if series["selected_epochs"]:
                        x, y = zip(*series["selected_epochs"].values())
                        ax.plot(x, y, linestyle="none", marker="o", mfc="white", color=color, label="Selected epoch")
                    ax.set(xlabel="Epoch", ylabel=TRAINING_LABELS.get(metric, metric))
                    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
                    self._legend(fig, ax)
                    self._save(fig, ax, request, source, mode, stem, "training_curve", result,
                               dict(model=model, split=split, metric=metric, epochs=series["epochs"].tolist(),
                                    mean=series["mean"].tolist(), sd=None if series["sd"] is None else series["sd"].tolist(),
                                    selected_epochs=series["selected_epochs"], interval="sample SD, opaque dotted boundaries"))

    def _maps(self, request, source, mode, result):
        payload = source.geometry()
        if payload is None:
            self._skip(request, request["id"], result, "geometry data unavailable")
            return
        arrays, systems = payload["arrays"], payload["systems"]
        order = arrays.get("component_order")
        count = len(payload["inventory"]["labels"])
        if order is None:
            self._skip(request, request["id"], result, "component ordering unavailable")
            return
        if (np.asarray(order).shape != (count,) or not np.issubdtype(order.dtype, np.integer)
                or set(order.tolist()) != set(range(count))):
            raise ValueError("Invalid component ordering")
        neighborhood = arrays.get("neighborhood")
        if request["kind"] == "neighborhood-map":
            if neighborhood is None:
                self._skip(request, request["id"], result, "neighborhood ordering unavailable")
                return
            if (neighborhood.shape != (count, count) or not np.issubdtype(neighborhood.dtype, np.integer)
                    or any(set(row.tolist()) != set(range(count)) for row in neighborhood)):
                raise ValueError("Invalid neighborhood ordering")
        distances = arrays["distances"]
        cosine = [matrix for system, matrix in zip(systems, distances)
                  if system not in {"DIMSIM", "Component mismatch count"}]
        cosine_max = max((float(np.nanmax(matrix)) for matrix in cosine), default=1.) or 1.
        cmap = LinearSegmentedColormap.from_list("distance", DISTANCE_COLORS).with_extremes(bad="#bfbfbf")
        for model in self._models(request, systems):
            stem = f"{request['id']}-{slug(model)}"
            if model not in systems:
                self.notices.missing(f"{source.id}/{model}", "model unavailable", key=(source.id, model, "model"))
                result.skipped += 1
                continue
            matrix = distances[systems.index(model)]
            values = matrix[np.ix_(order, order)]
            if request["kind"] == "neighborhood-map":
                candidates = np.asarray([row[row != anchor] for anchor, row in zip(order, neighborhood[order])])
                values = matrix[order[:, None], candidates]
            limit = (float(np.nanmax(matrix)) or 1.) if model == "DIMSIM" else cosine_max
            fig, ax, cax = atomic_layout(self.protocol, projection="map", colorbar=True)
            view = ax.imshow(values, origin="upper", aspect="auto", interpolation="nearest", cmap=cmap, vmin=0, vmax=limit)
            ax.set(xticks=[], yticks=[], xlabel="Candidate rank by DIMSIM" if neighborhood is not None and request["kind"] == "neighborhood-map" else "Candidate", ylabel="Anchor")
            bar = fig.colorbar(view, cax=cax, ticks=np.linspace(0, limit, 5))
            bar.set_label("DIMSIM distance" if model == "DIMSIM" else "Cosine distance")
            figure_id = "encoder_dimsim_neighborhood" if request["kind"] == "neighborhood-map" else ("reference_dimsim_distances" if model == "DIMSIM" else "encoder_cosine_distances")
            self._save(fig, ax, request, source, mode, stem, figure_id, result,
                       dict(model=model, color_limits=[0, limit], component_order=order.tolist(), shape=list(values.shape)))

    def _comparisons(self, request, source, mode, result):
        kind = request["kind"]
        available = source.config["models"] if kind == "properties" else source.comparison_systems
        requested = self._models(request, available)
        models = [model for model in requested if model in available]
        for model in requested:
            if model not in available:
                self.notices.missing(f"{source.id}/{model}", "model unavailable", key=(source.id, model, "model"))
                result.omitted_series += 1
        if not models:
            result.skipped += len(request.get("metrics", [None]))
            return
        if kind == "properties":
            metrics = request["metrics"]
            rows = properties_summary(source, models, metrics)
        elif kind == "mask-coefficients":
            metrics = [f"{i:03b}" for i in range(8)]
            rows = source.mask_profiles(models)
        else:
            metrics = RADAR_METRICS if kind == "agreement-radar" else request["metrics"]
            rows = agreement_summary(source, models, metrics)
        lookup = {(row["system"], row["metric"]): row for row in rows}
        if kind in {"agreement-radar", "mask-coefficients"}:
            selected = [model for model in models if all((model, metric) in lookup for metric in metrics)]
            for model in models:
                if model not in selected:
                    result.omitted_series += 1
            if not selected:
                result.skipped += 1
                return
            if kind == "agreement-radar":
                self._radar(request, source, mode, result, selected, lookup)
            else:
                self._profiles(request, source, mode, result, selected, lookup)
            return
        for metric in metrics:
            stem = f"{request['id']}-{slug(metric)}"
            eligible = [model for model in models if kind != 'agreement-forest' or model != 'DIMSIM']
            selected = [model for model in eligible if (model, metric) in lookup]
            result.omitted_series += len(eligible) - len(selected)
            if not selected:
                result.skipped += 1
                continue
            if kind == 'agreement-forest':
                selected = ([m for m in selected if m not in FOREST_BASELINES]
                            + [m for m in FOREST_BASELINES if m in selected])
            labels = [_encoding(model, self.protocol)[0] for model in selected]
            row_height = self.protocol.style["font"]["tick_pt"] * 25.4 / 72 * 2.2
            fig, ax, _ = atomic_layout(self.protocol, row_labels=labels, minimum_height_mm=len(selected) * row_height)
            percent = metric != "spearman"
            scale = 100 if percent else 1
            learned = [m for m in selected if m not in FOREST_BASELINES]
            baselines = [m for m in selected if m in FOREST_BASELINES]
            panels = [(ax, selected)]
            if kind == 'agreement-forest' and learned and baselines:
                box = ax.get_position().frozen()
                gap = 3. / (fig.get_figheight() * 25.4)
                usable = box.height - gap
                bottom_height = usable * len(baselines) / len(selected)
                ax.set_position([box.x0, box.y0+bottom_height+gap, box.width, usable-bottom_height])
                baseline_ax = fig.add_axes([box.x0, box.y0, box.width, bottom_height], sharex=ax)
                style = self.protocol.style['axes']
                baseline_ax.tick_params(direction='in', length=style['major_length_pt'],
                    width=style['major_width_pt'], pad=style['major_pad_pt'])
                baseline_ax.minorticks_off()
                baseline_ax.grid(False)
                ax.tick_params(axis='x', bottom=False, labelbottom=False)
                panels = [(ax, learned), (baseline_ax, baselines)]
                # Marks indicate the categorical Y-axis separation; X is shared.
                for axis, y in ((ax, 0), (baseline_ax, 1)):
                    position = axis.get_position()
                    dx = .65 / (fig.get_figwidth()*25.4*position.width)
                    dy = .65 / (fig.get_figheight()*25.4*position.height)
                    for x in (0, 1):
                        axis.plot([x-dx, x+dx], [y-dy, y+dy], transform=axis.transAxes,
                            color=self.protocol.style['color']['foreground'], clip_on=False,
                            linewidth=self.protocol.style['line']['axes_pt'])
            bounds = []
            for axis, members in panels:
                for i, model in enumerate(members):
                    row = lookup[model, metric]
                    sd = row["sd"]
                    mean = row["mean"] * scale
                    error = None if sd is None else sd * scale
                    axis.errorbar(mean, i, xerr=error, fmt=_encoding(model, self.protocol)[3], mfc="white",
                                color=_encoding(model, self.protocol)[1], capsize=self.protocol.style["line"]["caps_pt"],
                                elinewidth=self.protocol.style["line"]["interval_pt"])
                    bounds.extend([mean - (error or 0), mean + (error or 0)])
                axis.set(ylim=(len(members)-.5, -.5), yticks=range(len(members)),
                         yticklabels=[_encoding(m, self.protocol)[0] for m in members])
                if percent:
                    axis.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
            low, high = min(bounds), max(bounds)
            pad = max((high - low) * .12, 1. if percent else .01)
            ax.set_xlim(low - pad, high + pad)
            panels[-1][0].set_xlabel("Win rate" if kind == "properties" else ("Agreement" if percent else "Spearman ρ"))
            if metric == "homophony":
                ax.set_xlim(45, 100)
                ax.xaxis.set_major_locator(MultipleLocator(10))
            if percent:
                ax.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
            self._save(fig, ax, request, source, mode, stem, "representation_properties" if kind == "properties" else "encoder_agreement_forest", result,
                       dict(metric=metric, values=[lookup[model, metric] for model in selected], model_order=selected,
                            panel_models=[members for _, members in panels],
                            baseline_gap_mm=3 if len(panels)>1 else 0, interval="sample SD; not CI"))

    def _radar(self, request, source, mode, result, models, lookup):
        labels = [_encoding(model, self.protocol)[0] for model in models]
        fig, ax, _ = atomic_layout(self.protocol, projection="polar", polar_labels=RADAR_LABELS,
                                   legend_rows=self._legend_rows(len(models), labels))
        theta = np.arange(len(RADAR_METRICS)) * 2 * np.pi / len(RADAR_METRICS)
        ax.set_theta_zero_location("N")
        ax.set_theta_direction(-1)
        ax.set_xticks(theta, RADAR_LABELS)
        ax.tick_params(axis="x", pad=8)
        for label, horizontal, vertical in zip(ax.get_xticklabels(),
                                               ('center', 'left', 'center', 'right'),
                                               ('bottom', 'center', 'top', 'center')):
            label.set_horizontalalignment(horizontal)
            label.set_verticalalignment(vertical)
        ax.set_ylim(45, 100)
        ax.set_yticks([50, 60, 70, 80, 90, 100], [f"{value}%" for value in (50, 60, 70, 80, 90, 100)])
        ax.grid(True, color="#ddd7e5", linewidth=.5)
        for model in models:
            label, color, linestyle, marker = _encoding(model, self.protocol)
            values = [100 * lookup[model, metric]["mean"] for metric in RADAR_METRICS]
            ax.plot(np.r_[theta, theta[0]], np.r_[values, values[0]], label=label, color=color,
                    linestyle=linestyle, marker=marker, mfc="white")
        self._legend(fig, ax)
        self._save(fig, ax, request, source, mode, request["id"], "dimsim_agreement_radar", result,
                   dict(metrics=list(RADAR_METRICS), model_order=models, values=[lookup[model, metric] for model in models for metric in RADAR_METRICS]))

    def _profiles(self, request, source, mode, result, models, lookup):
        # Different numerical quantities never share one axis or a hidden twin axis.
        groups = [[model for model in models if model == "DIMSIM"], [model for model in models if model != "DIMSIM"]]
        groups = [group for group in groups if group]
        if len(groups) > 1:
            raise ValueError("Mask profiles require separate requests for DIMSIM distance and encoder cosine series")
        labels = [_encoding(model, self.protocol)[0] for model in models]
        fig, ax, _ = atomic_layout(self.protocol, legend_rows=self._legend_rows(len(models), labels))
        masks = [f"{i:03b}" for i in range(8)]
        for model in models:
            label, color, linestyle, marker = _encoding(model, self.protocol)
            rows = [lookup[model, mask] for mask in masks]
            ax.errorbar(range(8), [row["mean"] for row in rows], yerr=[row["sd"] or 0 for row in rows],
                        label=label, color=color, linestyle=linestyle, marker=marker, mfc="white",
                        capsize=self.protocol.style["line"]["caps_pt"], elinewidth=self.protocol.style["line"]["interval_pt"])
        ax.set(xticks=range(8), xticklabels=masks, xlabel="Overlap mask",
               ylabel="Negative DIMSIM distance" if models == ["DIMSIM"] else "Mean cosine similarity")
        self._legend(fig, ax)
        self._save(fig, ax, request, source, mode, request["id"], "encoder_mask_coefficients", result,
                   dict(model_order=models, mask_order=masks, values=[lookup[model, mask] for model in models for mask in masks]))

    def _distributions(self, request, source, mode, result):
        kind = request["kind"]
        if kind == "component-contributions":
            self._contributions(request, source, mode, result)
            return
        arrays = source.distribution()
        if arrays is None:
            self._skip(request, request["id"], result, "distribution data unavailable")
            return
        distance = arrays["distance"]
        if kind == "overlap-ecdf":
            for matches in request["matches"]:
                stem = f"{request['id']}-{matches}-matches"
                masks = [f"{i:03b}" for i in range(8) if f"{i:03b}".count("1") == matches]
                series = [(mask, distance[arrays["overlap_mask"] == mask]) for mask in masks]
                present = [(mask, values) for mask, values in series if len(values)]
                for mask, values in series:
                    if not len(values):
                        self.notices.missing(f"{request['id']}/{mask}", "empty overlap series")
                        result.omitted_series += 1
                if not present:
                    result.skipped += 1
                    continue
                labels = [_encoding(mask, self.protocol)[0] for mask, _ in present]
                fig, ax, _ = atomic_layout(self.protocol, legend_rows=self._legend_rows(len(present), labels))
                for mask, values in present:
                    label, color, linestyle, _ = _encoding(mask, self.protocol)
                    x, counts = np.unique(values, return_counts=True)
                    ax.step(np.r_[0, x, arrays["full_histogram_edges"][-1]], np.r_[0, counts.cumsum() / len(values), 1],
                            where="post", color=color, linestyle=linestyle, label=label)
                ax.set(xlabel="DIMSIM distance", ylabel="ECDF", xlim=(0, arrays["full_histogram_edges"][-1]), ylim=(0, 1))
                self._legend(fig, ax)
                self._save(fig, ax, request, source, mode, stem, "dimsim_overlap_distributions", result,
                           dict(matches=matches, counts={mask: len(values) for mask, values in present}))
            return
        for metric in request["metrics"]:
            stem = f"{request['id']}-{metric}"
            values = arrays["detail_values"] if metric == "detail-histogram" else distance
            if not len(values):
                self._skip(request, stem, result, "empty distribution")
                continue
            fig, ax, _ = atomic_layout(self.protocol)
            if metric == "ecdf":
                x = np.sort(values, kind="mergesort")
                ax.step(x, np.arange(1, len(x) + 1) / len(x), where="post", color=DISTANCE_COLORS[2])
                ax.set(ylabel="ECDF", ylim=(0, 1), xlim=(0, arrays["full_histogram_edges"][-1]))
                edges = None
            elif metric in {"full-histogram", "detail-histogram"}:
                edges = arrays["full_histogram_edges"] if metric == "full-histogram" else np.histogram_bin_edges(values, bins=50)
                ax.hist(values, bins=edges, color=DISTANCE_COLORS[1], edgecolor="white", linewidth=.4)
                ax.set(ylabel="Pair count", xlim=(0, 10 if metric == "detail-histogram" else edges[-1]))
                ax.yaxis.set_major_formatter(EngFormatter(sep=""))
            else:
                plt.close(fig)
                raise ValueError(f"Unsupported distribution metric: {metric}")
            ax.set_xlabel("DIMSIM distance")
            self._save(fig, ax, request, source, mode, stem, "dimsim_distributions", result,
                       dict(metric=metric, count=len(values), histogram_edges=None if edges is None else edges.tolist()))

    def _contributions(self, request, source, mode, result):
        rows = source.component_shares()
        if not rows:
            self._skip(request, request["id"], result, "component contributions unavailable")
            return
        labels = [self.protocol.registry["semantics"][key]["label"] for key in COMPONENT_FILLS]
        fig, ax, _ = atomic_layout(self.protocol, legend_rows=self._legend_rows(len(labels), labels),
                                   rotated_labels=[row["bin"] for row in rows])
        bottom = np.zeros(len(rows))
        supported = [all(row[f"{key}_share"] is not None for key in COMPONENT_FILLS) for row in rows]
        for key, color in COMPONENT_FILLS.items():
            values = np.asarray([row[f"{key}_share"] if valid else np.nan for row, valid in zip(rows, supported)])
            ax.bar(range(len(rows)), values, bottom=bottom, label=self.protocol.registry["semantics"][key]["label"], color=color, edgecolor="white", linewidth=.45)
            bottom += np.nan_to_num(values)
        missing = [row["bin"] for row in rows if any(row[f"{key}_share"] is None for key in COMPONENT_FILLS)]
        for interval in missing:
            self.notices.missing(f"{request['id']}/{interval}", "undefined component contributions")
            result.omitted_series += 1
        ax.set(xticks=range(len(rows)), xticklabels=[row["bin"] for row in rows],
               xlabel="DIMSIM distance", ylabel="Share", ylim=(0, 1))
        ax.tick_params(axis="x", labelrotation=45)
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        self._legend(fig, ax)
        self._save(fig, ax, request, source, mode, request["id"], "dimsim_component_contributions", result,
                   dict(bins=[row["bin"] for row in rows], undefined_bins=missing))
