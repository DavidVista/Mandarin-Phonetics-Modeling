# Figure rendering configuration, version 1

Render from saved artifacts using `phonetics render-figures --config <file>`.
Start from `configs/visualization/figures.example.toml` and supply explicit source paths.
Pipeline publication uses the same atomic renderers through
`phonetics.visualization.pipeline`.

```powershell
phonetics render-figures --config configs/visualization/figures.toml
phonetics render-figures --config configs/visualization/figures.toml --only bilstm-homophony,bilstm-objectives --output-root outputs/slide-figures --font-scale 1.2 --panel-width-mm 150
phonetics render-figures --config configs/visualization/figures.toml --set-style font.legend_pt=10 --set-style layout.left_mm=20 --overwrite
```

Commands above run from `project/`. New generated products belong under
`project/outputs/`; the archive-oriented configuration defaults to
`outputs/rendered-figures`. Configuration paths resolve relative to the TOML
file; explicit CLI paths resolve relative to the current directory.
See [report directories](report-directories.md) for the complete layout.

`--input-root`, `--output-root`, `--font-scale`, `--panel-width-mm`, and
`--panel-aspect` override config settings. Repeat `--set-style section.key=value`
for other supported style settings; values use TOML syntax. Dedicated style
flags take precedence over `--set-style`. `--only` selects comma-separated
request IDs. Unselected sources are not loaded. Existing outputs require
`--overwrite` unless `export.overwrite=true` is configured.

The command prints a JSON summary with `created_pairs`, `skipped`,
`omitted_series`, `warnings`, and `output_root`. Warnings and their reasons go
to stderr.
Identical warnings are emitted once per invocation; unavailable training series
retain their specific input warning without a second generic skip warning.
Canvas margins are expanded from measured decorations before atomic export,
preserving physical panel sizes and the final clipping check.
Missing data alone returns success. A missing source with unknown
panel cardinality counts as one skipped request. Invalid configurations, corrupt
data, and conflicting destinations fail with a nonzero exit status. All planned
destinations are checked before exporting; no captions or result tables are added.

## Atomic renderer API

`phonetics.visualization.atomic.AtomicRenderer(protocol, output_root,
notices=..., overwrite=False).render(request, source, mode)` consumes a loaded
source and one figure request from this contract. It returns `RenderResult`
with exported PNG/EPS paths, skipped-panel count, and omitted-series count.
Use the same `InputWarnings` object for loaders and renderers. Each export
retains scientific JSON metadata; no result tables or caption files are written.

Supported kinds are the eleven kinds in the atomic-expansion table below. The
module has no residual renderer and does not call training or inference.
Training reports, encoder geometry, reference geometry, and DIMSIM distribution
workflows use this module. Existing legacy renderer functions remain available
for historical callers, but the pipeline no longer calls them. The independent
generation command will use the same module.

## Pipeline publication

`render_training_report(root, runs)` reads completed training runs and generates
atomic objective and available validation-metric panels. `render_report_figures`
reads numerical artifacts from a fresh pipeline-owned staging directory before
its manifest is sealed. This internal publication path may write figures inside
that new report; independent rendering still forbids writing into source bundles.

Pipeline figures use the same `figures/<mode>-<family>/<subgroup>/` hierarchy.
Training Markdown and geometry HTML link the PNG/EPS pairs actually created.
Static residual plots and their links are removed from publication; residual
numerical analyses and the legacy rendering code remain available.

Existing scientific result tables remain outputs of the scientific analysis.
The renderer adds no CSV copies of plotted tables and no caption files. Encoder
geometry passes its existing unified seedwise tables to the shared loaders;
reference and distribution figures use their original numerical artifacts.

DIMSIM research manifests list the figure artifacts actually returned by the
renderer, including metadata sidecars. Missing optional panels warn and do not
violate a fixed image inventory. Required numerical artifacts and any unexpected
files still undergo the ordinary research-run contract checks. Existing sealed
reports are immutable and are not migrated or overwritten by this change.

Training curves show mean and opaque dotted boundaries for plus/minus one
sample SD, with selected objective epochs as open markers. There is no
partially transparent SD fill to lose when exporting EPS. Properties and forest
plots show mean and sample SD as horizontal error bars. Homophony and Polyphony
are independent panels. Polyphony uses the range of the selected means and SDs
with padding; Homophony defaults to 45–100% with ten-point major tick steps.
Set explicit limits for comparisons across separate requests or architectures.

`axes` on a request accepts `xlim`, `ylim`, `xticks`, `yticks`, `xstep`, and
`ystep`. Limits are ascending finite pairs, ticks are ascending finite lists,
and steps are positive finite numbers. Explicit ticks and a step on the same
axis cannot be combined. These are scientific scale settings, not style
overrides. On polar plots, x is angular position in radians and y is agreement
in percent; normally only radial settings should be overridden.

Radar export contains one radar and a legend, with no numerical table. A
comparison series is omitted with a warning if any required axis value is
unavailable. Mask profiles use one ordinary Y axis: place DIMSIM negative
distance and encoder cosine profiles in separate requests, since they have
different units. Mixed-unit requests are configuration errors.

Distance maps use a common cosine color range across the systems in a source;
DIMSIM distance has its own range. Neighborhood maps exclude the anchor from
its candidate row. Map panels are square and retain colorbars. Distribution
histograms preserve saved full-range edges; the detail view retains the
existing 50-bin estimator on saved detail observations. Overlap ECDFs share
the source distance range and are exported separately by match count.

## Numerical input API

`phonetics.visualization.inputs.load_source(spec, input_root, notices)` loads
an explicit source entry. It returns a `TrainingSource`, a `ReportSource`, or
`None` for an unavailable report. `InputWarnings` collects messages in memory
and emits `MissingFigureInput` warnings. The future CLI supplies request context
and prints its output counters; these loaders do not write reports or figures.

- `TrainingSource.series(model, split, metric)` returns epoch indices,
  seedwise values, mean, sample SD, and available selected objective epochs.
  Missing seed histories or metric values omit the entire affected series.
- `ReportSource.geometry(seed=None)` returns the saved inventory and numerical
  arrays. It validates system/reading dimensions, preserves unavailable diagonal
  entries, and rejects nonfinite off-diagonal distances.
- `ReportSource.distribution()` and `component_shares()` load distribution
  arrays and contribution rows independently, so a missing contribution table
  does not prevent rendering a distance ECDF.
- `agreement_summary(source, systems, metrics)` and
  `properties_summary(source, systems, metrics)` return in-memory mean/SD
  records. Declared unified seedwise summary tables are used when present;
  otherwise the metrics are assembled from their constituent scientific tables.
- `ReportSource.mask_profiles(systems)` aggregates complete seedwise mask
  profiles. `source.reader.table(name, required_columns)` provides other saved
  numerical tables without inventing column types for scientific identifiers.

Homophony reconstruction uses the intersection of readings with more than ten
occurrences and at least three characters across all declared seeds. The Full
Match table intentionally excludes single-character readings: their absence is
valid. Support must agree across model views, and every selected model must
provide every Core row in every seed. Each valid Core reading receives equal
weight and ties receive half credit. Polyphony uses the saved main/main slice.

If a reference report lacks its Same mask breakdown, the loader reconstructs
000/Others agreement against DIMSIM from the saved distance matrices. Ordered
counts preserve reference-tie exclusion, half credit for model ties, absolute
tolerance, and comparison-weighted aggregation. The table absence emits one
warning identifying this recovery. Derived values remain in memory, and the
result is cached within the invocation; no new scientific tables are saved.

Model labels are shared by charts, geometry/Human HTML, and training headings:
`Syll.`, `Comp.`, `Acoustic`, `C+A (λ = X)`, `S+A (λ = X)`, `Pretrained BERT`.
Machine IDs are unchanged. Registry colors match the established geometry
palette. Model comparison curves are solid; Train uses a dashed curve and SD
uses dotted boundaries. Component-overlap mask encodings remain distinct.

BiLSTM uses four radar requests in both config and pipeline: objectives,
lambda variation, syllable alignment pair, and components alignment pair.
Missing models are omitted with one warning per source/model, without
architecture-specific missing-data exceptions. Changing request IDs does not
delete previously exported files; use a fresh output root for a clean collection.

Input reads are lazy and cached. Existing manifest artifact hashes are checked
for the files actually consumed, and identity checksums are checked when
provided. Checkpoints and unrelated report figures are never loaded or required.
This is rendering-input validation, not a full bundle audit. Input file hashes
remain accessible through `reader.hashes` for subsequent export provenance.

## Scope

Render atomic static figures without training, inference, hidden-state
extraction, or republishing research bundles. Read JSON, CSV, and NPZ numerical
artifacts and training histories. Compute required derived summaries in memory.
Do not write captions, supplementary tables, or copies of source tables.
Residual plots are outside this command's supported figure kinds; their
existing implementation remains available to existing workflows.

Each image contains one plotting panel with its legend or colorbar. Compared
series stay together. Figure titles, panel letters, explanatory paragraphs,
and embedded tables are omitted. Tick labels and category identities remain;
the shared style protocol will specify axis-label visibility. Filenames do
not determine publication-facing labels.

## Paths and sources

`schema_version` is the integer `1`. `input_root` and `output_root` resolve
relative to the configuration file, not the working directory. Source paths
and training run paths resolve relative to `input_root`. Absolute paths are
accepted. CLI root overrides resolve relative to the working directory.
Output always goes below `<output_root>/figures/`.

Each `sources` entry has a unique `id`, a `mode`, and a `kind`:

| Kind | Location | Required content |
| --- | --- | --- |
| `training` | `runs`: model ID to run-directory mapping | Run manifest, seed histories, selected epochs from seed summaries |
| `geometry` | `path`: encoder report directory | Manifest/config, inventory, seedwise and aggregate NPZ, numerical tables |
| `reference-geometry` | `path`: reference report directory | Manifest/config, inventory, distance/map NPZ, agreement tables |
| `distribution` | `path`: distribution report directory | Manifest/config, `data/distribution_plot_data.npz`, `data/component_shares.json` |

Training run mapping keys supply model identities. Other sources supply system
identities and their ordering through their manifests/configuration and data.
Never infer model identities from filesystem order or choose a report by
recency, a name substring, or a fallback search. A report may provide only the
content needed for some requested figures; missing content produces warnings.

`mode` is a configurable output namespace, such as `bilstm`, `bert`, `reference`,
or `dimsim`; there is no fixed architecture allowlist. All path components
derived from IDs must be safe slugs. Explicit IDs use lowercase letters,
digits, and hyphens, starting with a letter or digit. Data-derived identities
are normalized to these characters; normalization collisions are errors.

## Figure requests and atomic expansion

Each `figures` entry has a unique `id`, a source ID, and a supported `kind`.
`models` is either `"all"` or an explicit ordered list of system IDs. `all`
means the systems declared by that source, without architecture-specific
defaults. Explicit lists define comparison groups and their order. Use several
requests with distinct IDs to create several groups. No automatic pagination
or grouping is inferred from a particular experiment.

| Kind | Source kind | One file stem per | Output subgroup |
| --- | --- | --- | --- |
| `training-objective` | training | `<id>-<model>-<split>` | `objectives` |
| `training-validation` | training | `<id>-<model>-<metric>` | `validation` |
| `distance-map` | geometry, reference-geometry | `<id>-<model>` | `distance-maps` |
| `neighborhood-map` | geometry | `<id>-<model>` | `neighborhood-maps` |
| `properties` | geometry | `<id>-<metric>` | `properties` |
| `agreement-forest` | geometry | `<id>-<metric>` | `agreement` |
| `agreement-radar` | geometry, reference-geometry | `<id>` | `agreement` |
| `mask-coefficients` | geometry | `<id>` | `mask-profiles` |
| `distribution` | distribution | `<id>-<metric>` | `distributions` |
| `overlap-ecdf` | distribution | `<id>-<matches>-matches` | `overlap` |
| `component-contributions` | distribution | `<id>` | `contributions` |

`splits`, `metrics`, and `matches` are explicit nonempty ordered lists for kinds
that expand these dimensions. Supported metric IDs are shown in the example;
training metric IDs match history keys. Only `train` and `validation` splits
are supported. Overlap match counts are integers from 0 through 3. Comparison
figures retain all selected available series within each atomic panel.

The output family is `training`, `geometry` (including reference geometry), or
`distribution`, derived from the source kind. The full path is:

```text
<output_root>/figures/<mode>-<family>/<subgroup>/<stem>.png
<output_root>/figures/<mode>-<family>/<subgroup>/<stem>.eps
```

For example:

```text
figures/bilstm-training/objectives/objectives-syllable-train.png
figures/bilstm-training/objectives/objectives-syllable-train.eps
figures/bilstm-geometry/properties/properties-homophony.png
figures/bilstm-geometry/properties/properties-polyphony.png
```

Resolve the output plan before writing. Duplicate destinations, unsafe paths,
unknown keys/kinds/metric IDs, incompatible source kinds, and invalid settings
are configuration errors. Unknown requested model IDs are missing-series
warnings, not configuration errors. Data schema violations, nonfinite values
where a metric requires finite numbers, and inconsistent scientific identities
are errors rather than missing-data warnings.

## Missing data

Every missing source, artifact, model, seed history, or metric emits a warning
with the source/request ID, affected output or series, path where applicable,
and reason. There are no known-missing lists or architecture exceptions.

Skip the smallest affected unit: omit an unavailable comparison series and
render the remaining series; skip a panel if no series remains. Do not silently
average an incomplete seed set: omit the affected model/metric series with a
warning. Missing SD for a deterministic reference or a single seed is valid;
an unavailable metric represented by null is a warning. Never substitute zero.
An empty requested slice produces a warning and no misleading empty panel.

Print a final console summary of PNG/EPS pairs created, panels skipped, and
series omitted, including the case where no figures can be created. Missing
data alone does not fail the invocation. Do not save a separate warning report.

## Appearance and export

One shared style applies to an invocation. Resolution order is shared protocol
defaults, configuration settings, then explicitly supplied CLI overrides.
The shared style protocol accepts `style.font_scale`, `style.panel_width_mm`, and
`style.panel_aspect`, all finite positive numbers. Width/aspect describe the
plotting area; margins and legend/colorbar space contribute to canvas size.
Map and polar panels are square. Detailed global overrides for fonts, lines,
markers, margins, legend, ticks, and axis-label visibility are documented in
`src/phonetics/visualization/README.md`. These nested tables belong under
`style`, for example `[style.font]` or `[style.layout]`. Explicit per-request
scientific scales remain part of the renderer/config-loader implementation.
Do not accept arbitrary Matplotlib rcParams or per-figure appearance overrides.

Export opaque PNG at 300 dpi and EPS at matching physical bounds. Additional
tables and caption files are not outputs. Retain the existing scientific JSON
metadata sidecar for traceability; it is not a supplementary results table.
`export.overwrite` defaults to false; existing destinations are errors unless
overwrite is explicitly enabled. Do not overwrite input artifacts or historical
report figures, even when overwrite is enabled.

The CLI is `phonetics render-figures --config <path>`, with root/style
overrides, `--only <request-id>[,<request-id>...]`, and `--overwrite`. Filtering
uses stable request IDs, not filename matching.
