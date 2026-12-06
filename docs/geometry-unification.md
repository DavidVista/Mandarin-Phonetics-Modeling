# Geometry report inputs and publication

`phonetics.research.geometry_unification` accepts one or several explicitly
manifest-pinned reports. The single-input and combined paths use the same
seedwise records, aggregation and rendering code. Publication creates a new
sealed `unified_encoder_geometry_report`; existing destinations are refused.
It does not train models, extract hidden states or edit input bundles.

## Configuration

`configs/final-report/geometry-unification.json` uses paths relative to its `base`, itself
relative to the configuration file. Manifest pins refer to raw manifest bytes,
not the source-code digest in a report identity.

The supplied configuration selects the following original archived sources.
It does not use the derived `final-report-20261129` delivery.

| Input | Systems | Training seeds |
| --- | --- | --- |
| `bilstm-geometry-extended` | syllable, components, acoustic, components-acoustic-lambda-1/3/10, syllable-acoustic-lambda-1 | 0–4 |
| `bert-geometry-extended` | components, components-acoustic-lambda-1, syllable-acoustic-lambda-1 | 0–2 |
| `bilstm-geometry-polyphony` | same seven BiLSTM systems; occurrence-level polyphony products | 0–4 |
| `bert-geometry-polyphony` | pretrained-bert, components, components-acoustic-lambda-1; occurrence-level polyphony products | 0–2 |
| `bert-geometry-sa-10` | pretrained-bert, syllable-acoustic-lambda-1 | 0–2 |
| `bilstm-extra-geometry` | syllable-acoustic-lambda-10 | 0–4 |
| `bert-extra-geometry` | syllable, acoustic, components-acoustic-lambda-3 | 0–2 |
| `bilstm-reference-geometry` | DIMSIM, wav2vec2 base, wav2vec2 zh-cn; derived component mismatch count | fixed |

Pretrained BERT is a fixed source, despite its repeated seed views. The name
`bert-geometry-sa-10` is not an acoustic coefficient. Its manifest identifies
S+A lambda 1. BERT extra starts with syllable, not components.

The evaluation and experiment bundles are explicitly located in the same
configuration. Their manifest pins come from each pinned report identity.
The loader authenticates their complete artifact inventories as well as the
report. Checkpoint hashes, epochs and seed input identities are retained from
the sealed report, and seed input hashes are checked against the experiment.
Checkpoint tensors are neither loaded nor re-executed.

## Compatibility and observations

Scientific compatibility uses the evaluation population and artifact identities,
ordered labels/components, Full Match availability, encoder/tokenizer contract,
UNK policy, tolerance and metric contract. Evaluation identity includes parser,
DIMSIM, exclusions, test and occurrence provenance. Experiment IDs and source
digests alone do not determine compatibility. The supported source adapters are
explicit in `SOURCE_ADAPTERS`; an unfamiliar producer version requires review
of its definitions before adding an adapter.

Incompatible populations/protocols receive separately labelled panels; no
intersection of aggregated tables is taken. A new mode using a supported
producer requires a configuration entry rather than a renderer change.
BiLSTM comparison groups retain their established structure and additional
modes receive extra panels. Larger BERT groups are split into at most four
series per radar.

`figure_layout.property_orders` specifies independent `homophony` and
`polyphony` display orders. Entries are exact model IDs or objects such as
`{"family": "syllable-acoustic", "lambda_order": "ascending"}`. Supported
families are `syllable-acoustic` and `components-acoustic`; lambda order can be
`ascending` or `descending` and uses numeric values. Missing modes are skipped;
unlisted modes, including pretrained BERT, are appended in their existing
order so a configuration never silently removes a scientific result.

`figure_layout.radar_models` maps architecture names (`bert`, `char_bilstm`)
and radar figure IDs to explicit lists of internal system IDs. For example,
`bert.agreement-radar-1` selects `Acoustic targets`, `acoustic`, `syllable`,
and `components`. `Acoustic targets` is displayed as Wav2vec2-zh-cn; the
`acoustic` objective remains a separate trained model. Unspecified radar
groups retain their default composition. These options affect rendering only;
distance axes, seedwise estimates and aggregation are unchanged. Layout choices
are copied to each encoder panel configuration and preserved in report provenance.

The long `tables/seedwise.csv` records architecture, system, objective, lambda,
seed, checkpoint, protocol, support and source manifest provenance. Identical
records merge their provenance only after value/support/checkpoint comparison.
Conflicts raise an error. Saved matrices are checked independently for
conflicts, shape, symmetry, missing entries, component masks and ordered axes.
For legacy NPZs, the pinned seed view's system table order and encoded distance
arrays authenticate axes; DIMSIM is also compared with the pinned evaluation.

`tables/summary.csv` contains means and sample SD from actual seedwise values.
Seed inventories are retained per system. Fixed sources have zero training
seeds and no training-seed SD; their support-conditioned views remain explicit.
Missing observations remain missing. Paired contrasts use matching protocols,
seeds and support, with sample SD calculated from the differences. Unmatched
views and source-specific missing products are listed in `tables/missing.csv`.

## Products and definitions

All original seedwise tables are retained with manifest provenance, including
regression, residual/shared-character, Full Match and polyphony tables. Old
across-seed means/SD are not imported as observations. Standard figures use
the existing atomic renderer, style and registry. Distance maps describe the
mean matrix; agreement and uncertainty use seedwise metrics. No ready-made
HTML or PNG is stitched into the report.

Component mismatch count is the equally weighted number of mismatching initial,
final and tone components. It uses the same inventory, Full Match support,
tolerance and metric rules as its panel. In the reference table it follows
wav2vec2 zh-cn; it has no training-seed SD.

Component-match distance reduction averages mask distances first, then equally
averages three transitions per component:

| Component | Transitions |
| --- | --- |
| Initial | 000→100, 001→101, 010→110 |
| Final | 000→010, 001→011, 100→110 |
| Tone | 000→001, 010→011, 100→101 |

Each reduction is `mean_before - mean_after`. No transition to 111 is used.
Shares are percentages of the sum of the three gains, not learned weights.
All three seedwise shares are missing when any mask is unavailable, any gain is negative,
or the sum is zero; `share_status` distinguishes those cases. If any seed share
is missing, the aggregate share mean and SD are also withheld, with
`aggregation_status=incomplete_shares`, rather than reporting only favourable
seed views. Absolute gains
and shares are aggregated from their own seedwise values. DIMSIM gains use the
panel's inventory; its absolute distance units must not be compared directly
with cosine geometry units. Legacy Full Match gain tables remain provenance
data, but are not shown as the new component-gain analysis.

Mask profiles keep mean similarity, explicitly negative DIMSIM distance for
DIMSIM. Residual reduction relative to a mask mean is
`mean_distance(mask) - pair_distance`, equal to the existing similarity residual
`pair_similarity - mean_similarity(mask)`. Its sign and values are preserved.
A positive residual means closer than the mask mean, not improvement after
training. This differs from reduction from adding a component match.

Absent human agreement can be recomputed from authenticated seedwise matrices
and inventory with the existing canonical ratings source and policy. Existing
human tables require the canonical policy. Human component gains are excluded.
This restoration needs no extraction. It cannot restore character-level
polyphony geometry or missing occurrence-level Full Match estimates from
syllable matrices. Saved Full Match diagnostics can restore Core homophony;
saved polyphony summaries can restore its main property score. Missing acoustic
control summaries are restored from the pinned supervision targets when those
targets are available, rather than inferred from unrelated geometry matrices.

## Future execution

From an environment already providing the project's Python 3.12 dependencies:

```powershell
$env:PYTHONPATH = (Resolve-Path "src").Path
python -m phonetics.research.geometry_unification --config configs/final-report/geometry-unification.json --output outputs/geometry-unified
```

Run from `project/`. `--output` is explicit; the directory above is the
recommended location, not a hardcoded runtime path. Historical archived and
`deliverables/` inputs stay where their provenance locates them. Existing sealed
destinations are refused; use a new output name for another edition. See
[report directories](report-directories.md).

The combined pipeline has been executed locally. The resulting sealed report
passed artifact hash, local link, seed inventory, fixed-source SD and paired
mean/SD checks. The subsequent forest layout, shared decoration, typography and
configuration-directory changes have not been exercised by another full build.
Configuration resolution and source syntax were checked separately. Notebooks,
training and extraction are not part of this publication command. Numerical
fixtures are in `tests/test_geometry_unification.py`.
