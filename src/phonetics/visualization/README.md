# Phonetics visualization protocol

This package is the single styling and layout authority for project figures. `style.toml` is the strict versioned appearance schema; `registry.toml` holds stable figure IDs, semantic labels, ordering, scales, and bin choices. Unknown keys are errors. Figure-specific style overrides and arbitrary Matplotlib `rcParams` are intentionally unsupported; only the three explicitly listed font-embedding parameters are accepted.

Load with `load_protocol()`, call `apply_style()` before creating figures, and use `plot_ecdf()` or `plot_histogram()`. Style schema version 2 supports one invocation-wide configuration through `load_protocol(style_overrides=...)`. This does not change the source files. `style_hash` authenticates the source TOML; export metadata also records the resolved style hash and explicit overrides.

Use `atomic_layout(protocol, projection="rectilinear", legend_rows=0, colorbar=False)` for new static exports. It returns `(figure, axis, colorbar_axis_or_none)`. `panel_width_mm` is the plotting-area width, not canvas width; `panel_aspect` is width divided by height. `projection="map"` and `projection="polar"` use square panels. Margins, legend rows, and colorbar space extend the canvas. Colorbars receive additional text space equal to `left_mm`. Radar labels may require larger margins. Layout does not call `apply_style()` implicitly.

Optional `row_labels` and `polar_labels` let atomic layout reserve text space
from the configured font metrics while preserving the physical panel size.
`rotated_labels` reserves bottom space for category labels rotated 45 degrees;
`minimum_height_mm` lets categorical plots grow with their number of rows.
Before atomic export, `fit_atomic_content()` measures the actual tick labels,
axis labels, offset text, and colorbars, then grows canvas margins as needed.
Plotting areas and colorbar dimensions remain unchanged. Configured margins
are minimum allowances; PNG and EPS retain identical physical canvas bounds.
The independent renderer implementation is `atomic.py`; its source/request API
and numerical scale settings are described in `docs/figure-rendering.md`.

The older multi-panel `layout()` remains available for existing workflows, with centered incomplete rows. It no longer adds mandatory panel letters under the default style. Migration of individual renderers to atomic export is separate from this protocol update.

The shared export policy omits titles, figure-level prose, axis annotations, and embedded tables. Tick labels, category identities, legends, colorbars, and axis labels remain. Set `content.axis_labels=false` to omit axis labels as well. Existing renderers may retain space previously occupied by omitted content until migrated to atomic layout.

Supported global overrides:

| Section/key | Settings |
| --- | --- |
| `font_scale` | Multiplier applied after explicit font sizes |
| `panel_width_mm`, `panel_aspect` | Atomic plotting-area geometry |
| `font` | `axis_label_pt`, `tick_pt`, `legend_pt`, `annotation_pt` |
| `line` | `data_pt`, `axes_pt`, `reference_pt`, `interval_pt`, `caps_pt` |
| `marker` | `size_pt`, `edge_pt` |
| `layout` | `left_mm`, `right_mm`, `bottom_mm`, `top_mm`, `legend_row_mm`, `legend_gap_mm`, `colorbar_width_mm`, `colorbar_gap_mm` |
| `legend` | `max_per_row`, `handle_length_em`, `column_spacing_em` |
| `axes` | `major_length_pt`, `major_width_pt`, `major_pad_pt`, `major_target` |
| `content` | `axis_labels` |

Sizes must be finite and positive; counts must be positive integers. No arbitrary rcParams or per-figure appearance overrides are accepted. Scientific axis limits, tick values/formatting, comparison groups, and bins belong to figure semantics, not the global appearance settings.

Registry entries remain `draft` until their short English name, labels, mappings, scale, and bins are approved. Draft figures may be inspected but `export_figure()` refuses them. Approved export creates PNG at 300 dpi and EPS at the same uncropped physical extent plus adjacent JSON metadata containing resolved semantics, scientific provenance, and configuration hashes. Transparency, a missing configured font, accidental overwrite, and detected clipping fail explicitly.

ECDF is an exact post-step curve with no markers. Non-finite observations fail unless the caller explicitly selects `finite_policy="drop"`. Comparison histograms use caller-supplied fixed shared edges or deterministic pooled Freedman–Diaconis edges with Sturges fallback for zero IQR. Bootstrap histograms preserve the registry's explicit 40 bins. These helpers do not calculate bootstrap samples, confidence intervals, model outputs, or other scientific estimates.

For a portable notebook, call `create_snapshot(new_directory, protocol)`, embed that directory, and load its package before plotting. Call `verify_snapshot()` first; it rejects modified source/config/registry. For configured snapshots, pass `snapshot.json`'s `style_overrides` to `load_protocol()` when restoring the style. The snapshot contains no machine-specific paths. When verifying in environments where importing `phonetics` pulls optional ML dependencies, load the snapshot package directly with `importlib.util.spec_from_file_location(..., submodule_search_locations=[...])`.
