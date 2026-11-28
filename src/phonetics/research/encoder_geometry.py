"""Compute contextual distances and publish an encoder geometry report."""
from __future__ import annotations

import csv
from functools import partial
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from ..artifacts import sha256_file, write_json
from ..bundles import content_hash, seal_bundle, staging_directory, validate_bundle
from ..evaluation.encoder_extraction import expected_unknown_positions, load_experiment_manifest, load_export, load_positions
from ..evaluation.geometry_bundle import PAIRING_POLICY
from ..evaluation.reference_geometry import component_masks, evaluate_geometry
from ..visualization.encoder_geometry import rank_metrics, write_view, write_page
from ..visualization.core import load_protocol
from ..visualization.reference_geometry import render_distance_maps
from ..visualization.residual_histograms import FIGURE_ID, render_residual_histograms, residual_histogram_seed
from .reference_geometry import _read_reference
from . import encoder_diagnostics as diagnostic
from .shared_character import reading_counts, shared_pair_residuals
from .polyphony import POLICY, plan_polyphony, evaluate_polyphony
from ..visualization.geometry_figures import render_geometry_figures
from .geometry_summaries import agreement_records, matched_acoustic, property_records, publish_encoder, acoustic_control_source

BASELINE = "Component mismatch count"
DEFAULT_CONTRASTS = (
    ("syllable", "components"),
    ("components", "components-acoustic-lambda-1"),
    ("components", "components-acoustic-lambda-10"),
)


def contextual_distances(labels, occurrences, hidden):
    """Equal-character, then equal-occurrence, weighted cosine distance."""
    hidden = np.asarray(hidden, dtype=np.float64)
    norms = np.linalg.norm(hidden, axis=1)
    if not np.isfinite(norms).all() or np.any(norms == 0) or len(hidden) != len(occurrences):
        raise ValueError("invalid or unaligned hidden vectors")
    normalized = hidden / norms[:, None]
    groups = defaultdict(lambda: defaultdict(list))
    for index, occurrence in enumerate(occurrences):
        groups[occurrence["pinyin"]][occurrence["character"]].append(index)
    means, diagonal = [], []
    for label in labels:
        characters = groups[label]
        if not characters:
            raise ValueError(f"no occurrences for {label}")
        k = len(characters)
        mean = np.mean([normalized[indexes].mean(axis=0) for indexes in characters.values()], axis=0)
        means.append(mean)
        count = sum(map(len, characters.values()))
        square_mass = sum(1 / (k * k * len(indexes)) for indexes in characters.values())
        diagonal.append(np.clip((1 - mean @ mean) / (1 - square_mass), 0, 2) if count > 1 else np.nan)
    means = np.stack(means)
    similarities = means @ means.T
    distances = 1 - np.clip((similarities + similarities.T) / 2, -1, 1)
    np.fill_diagonal(distances, diagonal)
    return distances


def _summarize_seed_tables(tables, seeds):
    dimensions = {
        "controlled_match": ("system", "from_mask", "to_mask"),
        "dimsim_agreement": ("system", "slice"), "same_mask_agreement": ("system", "mask"),
        "anchor_win_rates": ("system", "anchor"),
        "anchor_summary": ("system",), "pairwise_spearman": ("system",),
        "mask_profiles": ("system", "mask"), "mask_summary": ("system", "includes_full_match"),
        "paired_differences": ("from_system", "to_system", "metric", "slice"),
        "same_mask_breakdown": ("system", "scope"),
        "shared_character_residual": ("slice", "system", "mask"),
        "polyphony_summary": ("slice", "system", "population"),
    }
    result = {}
    for name, keys in dimensions.items():
        groups = defaultdict(list)
        for row in tables[name]:
            groups[tuple(row[key] for key in keys)].append(row)
        rows = []
        for key, entries in groups.items():
            if [row["seed"] for row in entries] != seeds:
                raise ValueError(f"seed inventory differs for {name}")
            output = dict(zip(keys, key))
            for field in sorted(set(entries[0]) - set(keys) - {"seed"}):
                values = [row[field] for row in entries if row[field] is not None]
                output[f"{field}_mean"] = float(np.mean(values)) if values else None
                deterministic = output.get("system") == "pretrained-bert"
                output[f"{field}_sd"] = float(np.std(values, ddof=1)) if len(values) > 1 and not deterministic else None
                output[f"{field}_seeds"] = min(1, len(values)) if deterministic else len(values)
            rows.append(output)
        result[name] = rows
    return result


def _paired_differences(tables, contrasts):
    rates = {(row["system"], "DIMSIM Agreement", row["slice"]): row["agreement"]
             for row in tables["dimsim_agreement"]}
    rates.update({(row["system"], "Same mask agreement", row["mask"]): row["agreement"]
                  for row in tables["same_mask_agreement"]})
    rates.update({(row["system"], "Spearman", "Distinct syllables"): row["spearman"]
                  for row in tables["pairwise_spearman"]})
    rates.update({(row["system"], "Controlled match win rate", "All"): row["win_rate"]
                  for row in tables["controlled_match"] if row["from_mask"] == "All"})
    rows = []
    for before, after in contrasts:
        for (system, metric, population), value in rates.items():
            if system == before:
                other = rates[after, metric, population]
                rows.append({"from_system": before, "to_system": after, "metric": metric,
                             "slice": population, "difference": other - value
                             if other is not None and value is not None else None})
    return rows


def _write_tables(root, tables, suffix):
    for name, rows in tables.items():
        fields = list(rows[0]) if rows else ["seed", "system", "rank", "left", "right", "mask", "residual"]
        with (root / f"{name}{suffix}.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)


def run_encoder_geometry(*, evaluation_root, experiment_root, pins, exports, checkpoints,
                         output, tolerance, source_sha256, diagnostics=False, contrasts=None, human_agreement=False,
                         acoustic_reference_root=None):
    experiment = load_experiment_manifest(experiment_root, pins["experiment"])
    architecture_name = {"char_bilstm": "BiLSTM", "bert": "BERT"}[
        experiment["identity"]["config"]["architecture"]["encoder"]["type"]]
    from ..encoder_jobs import validate_run_inventory

    models = validate_run_inventory(pins, experiment)
    seeds = experiment["identity"]["training_seeds"]
    if set(exports) != set(models) or set(checkpoints) != set(models):
        raise ValueError("encoder report input models differ from the experiment")
    if any(list(checkpoints[model]) != seeds for model in models):
        raise ValueError("encoder report checkpoint seeds differ from the experiment")
    systems = ("DIMSIM", *models)
    explicitly_configured = contrasts is not None
    if contrasts is None:
        contrasts = [pair for pair in DEFAULT_CONTRASTS if set(pair) <= set(models)]
    paired_differences = partial(_paired_differences, contrasts=contrasts)
    _, occurrences = load_positions(evaluation_root, pins["evaluation"])
    labels, components, reference, identity = _read_reference(evaluation_root, pins["evaluation"])
    if identity["experiment_manifest_sha256"] != pins["experiment"]:
        raise ValueError("evaluation and experiment pins differ")
    if identity["pairing_policy"] != PAIRING_POLICY:
        raise ValueError("encoder geometry requires the complete nonzero-initial evaluation bundle")
    positions = [row["occurrence_id"] for row in occurrences]
    unknown_by_seed, experiment_hashes = expected_unknown_positions(
        experiment_root, pins["experiment"], occurrences, identity["test_ids_sha256"]
    )
    export_pins = {model: sha256_file(Path(exports[model]) / "manifest.json") for model in models}
    def read_export(model):
        return load_export(exports[model], model=model, evaluation_pin=pins["evaluation"],
                           experiment_pin=pins["experiment"], training_pin=pins[model], occurrence_ids=positions,
                           expected_seeds=checkpoints[model], expected_unknown=unknown_by_seed,
                           expected_input_hashes=experiment_hashes)

    for model in models:
        for _ in read_export(model):
            pass
    if any(sha256_file(Path(exports[model]) / "manifest.json") != export_pins[model] for model in models):
        raise ValueError("encoder export manifests changed during validation")
    excluded = set(identity["inventory"]["excluded_by_list"])
    indices_by_seed, counts_by_seed = {}, {}
    candidate_labels = set(labels) - excluded
    for seed, unknown in unknown_by_seed.items():
        indices_by_seed[seed] = [index for index, row in enumerate(occurrences)
                                 if not unknown[index] and row["pinyin"] in candidate_labels]
        counts = defaultdict(int)
        for index in indices_by_seed[seed]:
            counts[occurrences[index]["pinyin"]] += 1
        counts_by_seed[seed] = counts
    common = set.intersection(*(set(counts) for counts in counts_by_seed.values()))
    if len(common) < 2:
        raise ValueError("primary geometry requires at least two syllables shared across all seeds")
    label_indices = [index for index, label in enumerate(labels) if label in common]
    all_labels, all_reference = labels, reference
    reference = reference[np.ix_(label_indices, label_indices)]
    labels = [labels[index] for index in label_indices]
    residual_eligible = np.flatnonzero([all(counts[label] >= 11 for counts in counts_by_seed.values())
                                      for label in labels])
    component_rows = [components[label] for label in labels]
    primary_occurrences = sum(row["pinyin"] in candidate_labels for row in occurrences)
    full_match = np.array([all(counts[label] > 1 for counts in counts_by_seed.values()) for label in labels])
    unavailable = np.flatnonzero(~full_match)
    mask = component_masks(component_rows)
    acoustic_matrix, acoustic_model = acoustic_control_source(experiment_root, experiment,
        acoustic_reference_root, pins.get('acoustic_reference'), labels)
    character_counts = {}
    for seed in seeds:
        characters = defaultdict(set)
        for i in indices_by_seed[seed]:
            characters[occurrences[i]['pinyin']].add(occurrences[i]['character'])
        character_counts[seed] = characters
    core = {label for label in labels if all(counts_by_seed[seed][label] > 10
            and len(character_counts[seed][label]) >= 3 for seed in seeds)}
    baseline = sum((mask & bit) == 0 for bit in (4, 2, 1)).astype(np.float64)
    baseline[unavailable, unavailable] = np.nan
    report_identity = {"inputs": pins, "exports": export_pins, "tolerance": tolerance,
                       "source_sha256": source_sha256, "diagnostics": diagnostics, "models": models,
                       "seeds": seeds, "unknown_policy": "exclude_target_position",
                       "population": "common_primary_syllables_across_seeds",
                       "full_match_policy": "at_least_two_occurrences_in_every_seed",
                       "checkpoints": {model: {str(seed): item for seed, item in selections.items()}
                                       for model, selections in checkpoints.items()}}
    report_identity["polyphony_policy"] = {**POLICY, "tolerance": tolerance}
    report_identity['geometry_summaries_version'] = 2
    report_identity['acoustic_control_model'] = acoustic_model
    report_identity["deterministic_sources"] = [m for m in models if m == "pretrained-bert"]
    if human_agreement:
        from .human_agreement import POLICY as HUMAN_POLICY
        report_identity['human_agreement'] = {**HUMAN_POLICY, 'tolerance': tolerance}
    if explicitly_configured:
        report_identity["contrasts"] = [list(pair) for pair in contrasts]
    target = Path(output).resolve()
    for path in (evaluation_root, experiment_root, acoustic_reference_root, *exports.values()):
        root = Path(path).resolve()
        if target.is_relative_to(root) or root.is_relative_to(target):
            raise ValueError("encoder report output must be separate from inputs")
    if target.exists():
        validate_bundle(target, "encoder_geometry_report", identity=report_identity)
        return target
    acoustic_rows = matched_acoustic(labels, component_rows, reference, acoustic_matrix, full_match, tolerance)
    generators = {model: read_export(model) for model in models}
    all_tables = defaultdict(list)
    human_rows, human_pairs, human_coverage = [], [], []
    primary_coverage = []
    agreement_rows = []
    coverage = []
    protocol = load_protocol()
    histogram_spec = protocol.figure(FIGURE_ID)
    histogram_edges = np.linspace(histogram_spec["edges_start"], histogram_spec["edges_stop"],
                                  histogram_spec["edges_count"])
    histogram_seeds = []
    matrix_sum = None
    map_sum = {}
    with staging_directory(target) as stage:
        for name in ("tables", "data", "figures", "views"):
            (stage / name).mkdir()
        write_json(stage / "config.json", report_identity)
        poly_groups, poly_plan, poly_coverage = plan_polyphony(
            occurrences, {seed: [i for i in indices_by_seed[seed] if occurrences[i]["pinyin"] in common]
                          for seed in seeds})
        used_groups = {(item["character"], reading) for item in poly_plan
                       for reading in (item["reading_a"], item["reading_b"])}
        used_groups.update((char, reading) for item in poly_plan if item["matched_control"]
                           for reading, chars in item["controls"].items() for char in chars)
        occurrence_plans, seed_plans = {}, {}
        for seed, groups in poly_groups.items():
            rows = [{"character": char, "reading": reading,
                     "occurrence_ids": [positions[i] for i in groups[char, reading]]}
                    for char, reading in sorted(used_groups)]
            key = content_hash(rows)
            occurrence_plans.setdefault(key, rows)
            seed_plans[str(seed)] = key
        write_json(stage / "data/polyphony.json", {**POLICY, "tolerance": tolerance,
            "source_inputs": pins, "plan": poly_plan,
            "occurrence_plans": occurrence_plans, "seed_occurrence_plan": seed_plans})
        _write_tables(stage / "tables", {"polyphony_coverage": poly_coverage}, "")
        write_json(stage / "data/inventory.json", {
            "labels": labels, "components": component_rows,
            "full_match_labels": [label for label, available in zip(labels, full_match) if available],
            "lost_after_unk_by_seed": {str(seed): sorted(candidate_labels - counts.keys())
                                       for seed, counts in counts_by_seed.items()},
            "excluded_from_shared_inventory": sorted(candidate_labels - common),
        })
        diagnostic_rows = defaultdict(list)
        if diagnostics:
            populations, support = diagnostic.plan_diagnostics(
                all_labels, occurrences, unknown_by_seed, excluded, labels
            )
            diagnostic_rows["support"].extend(support)
            bins = Counter()
            for row in support:
                if row["excluded_from_primary"]:
                    continue
                occurrences_count, characters = row["occurrences"], row["characters"]
                occurrence_bin = ("0", "1")[occurrences_count] if occurrences_count <= 1 else (
                    "2–10" if occurrences_count <= 10 else ">10"
                )
                character_bin = str(characters) if characters < 3 else "3+"
                bins[row["seed"], occurrence_bin, character_bin] += 1
            diagnostic_rows["support_bins"].extend(
                {"seed": seed, "occurrence_bin": occurrence_bin,
                 "character_bin": character_bin, "syllables": count}
                for (seed, occurrence_bin, character_bin), count in sorted(bins.items())
            )
            expanded = populations["expanded"][0]
            reference_b, provenance_b = diagnostic.reference_b_matrix(expanded)
            write_json(stage / "data/diagnostics.json", {
                "dimsim_b": provenance_b,
                "inventories": {"primary": labels, **{name: value[0] for name, value in populations.items()}},
            })
        for seed in seeds:
            diagnostic_distances = defaultdict(list)
            selected = [index for index in indices_by_seed[seed] if occurrences[index]["pinyin"] in common]
            retained = [occurrences[index] for index in selected]
            distances = [reference]
            primary_unknown = primary_occurrences - len(indices_by_seed[seed])
            for model in models:
                _, hidden, _, _ = next(generators[model])
                poly_tables = evaluate_polyphony(hidden, poly_groups[seed], poly_plan, tolerance, model)
                for name, rows in poly_tables.items():
                    all_tables[name].extend({"seed": seed, **row} for row in rows)
                distance = contextual_distances(labels, retained, hidden[selected])
                diagnostic_rows["full_match"].extend(
                    {"seed": seed, **row} for row in diagnostic.full_match_rows(
                        labels, component_rows, retained, hidden[selected], distance, tolerance, model
                    )
                )
                if diagnostics:
                    for name, (inventory, _, positions_by_seed, match) in populations.items():
                        if len(inventory) < 2:
                            continue
                        positions_for_slice = positions_by_seed[seed]
                        matrix = contextual_distances(inventory, [occurrences[i] for i in positions_for_slice],
                                                      hidden[positions_for_slice])
                        missing = [i for i, label in enumerate(inventory) if label not in match]
                        matrix[missing, missing] = np.nan
                        diagnostic_distances[name].append(matrix)
                distance[unavailable, unavailable] = np.nan
                distances.append(distance)
                coverage.append({"seed": seed, "system": model, "syllables": len(labels),
                                 "occurrences": len(retained), "exported_occurrences": len(positions),
                                 "primary_occurrences_before_unk": primary_occurrences,
                                 "unknown": primary_unknown, "unknown_fraction": primary_unknown / primary_occurrences,
                                 "syllables_lost_after_unk": len(candidate_labels - counts_by_seed[seed].keys()),
                                 "planned_full_matches": len(labels),
                                 "supported_full_matches_in_seed": sum(counts_by_seed[seed][label] > 1
                                                                        for label in labels),
                                 "valid_full_matches": int(full_match.sum())})
            distances = np.stack(distances)
            histogram_seeds.append(residual_histogram_seed(distances[1:], mask, labels, retained, histogram_edges))
            comparisons = np.concatenate((distances, baseline[None]))
            tables, maps = evaluate_geometry(labels, component_rows, comparisons,
                                             tolerance=tolerance, systems=(*systems, BASELINE), contextual=True)
            maps["controlled_values"] = maps["controlled_values"][:, :len(systems)]
            maps["agreement"] = maps["agreement"][:, :len(systems)]
            for name in ("mask_profiles", "mask_summary", "residuals_top50"):
                tables[name] = [row for row in tables[name] if row["system"] != BASELINE]
            overlap_rates, near_far_rates = rank_metrics(comparisons, maps["neighborhood"], tolerance)
            for row, overlap, near_far in zip(tables["pairwise_spearman"], overlap_rates, near_far_rates):
                row.update(top_overlap=overlap, near_far_win_rate=near_far)
            rankings = (overlap_rates[:len(systems)], near_far_rates[:len(systems)])
            tables["paired_differences"] = paired_differences(tables)
            agreement_rows.extend(agreement_records(tables, seed=seed))
            counts = reading_counts(labels, retained)
            tables["shared_character_residual"] = list(
                shared_pair_residuals(counts, mask, distances, systems, residual_eligible)
            )
            from .human_agreement import coverage_rows
            primary_coverage.extend(dict(seed=seed, **row) for row in coverage_rows(tables))
            if human_agreement:
                from .human_agreement import evaluate, load_source
                hrows, hpairs = evaluate(labels, distances, systems, seed=seed, tolerance=tolerance)
                human_rows.extend(hrows)
                human_pairs.extend(hpairs)
                human_readings = set(load_source()[0].values())
                for model in models:
                    eligible = [r for r in retained if r['pinyin'] in human_readings]
                    human_coverage.append(dict(system=model, seed=seed,
                        readings=len({r['pinyin'] for r in eligible}),
                        characters=len({r['character'] for r in eligible}), occurrences=len(eligible),
                        excluded_unk=sum(bool(unknown_by_seed[seed][i]) for i, r in enumerate(occurrences)
                                         if r['pinyin'] in human_readings)))
            if diagnostics:
                diagnostic_rows["coverage"].append(
                    {"seed": seed, "population": "primary", "syllables": len(labels),
                     "occurrences": len(retained), "full_matches": int(full_match.sum())}
                )
                diagnostic.add_seed_tables(
                    diagnostic_rows, seed, populations, diagnostic_distances, all_reference,
                    reference_b, components, (*systems, BASELINE), tolerance, tables, paired_differences,
                )
            np.savez_compressed(stage / f"data/seed-{seed}.npz", distances=distances, **maps)
            for name, rows in tables.items():
                all_tables[name].extend({"seed": seed, **row} for row in rows)
            write_view(stage / f"views/seed-{seed}.js", f"seed-{seed}", distances, maps, tables,
                       tolerance, systems=systems, seeds=seeds, rankings=rankings)
            if matrix_sum is None:
                matrix_sum = distances.copy()
                map_sum = {name: value.copy() for name, value in maps.items()}
            else:
                matrix_sum += distances
                for name in ("controlled_values", "agreement"):
                    map_sum[name] += maps[name]
                for name in ("controlled_cells", "agreement_counts", "component_order", "neighborhood", "masks"):
                    if not np.array_equal(map_sum[name], maps[name]):
                        raise ValueError(f"shared seed comparison support differs: {name}")
        if any(sha256_file(Path(exports[model]) / "manifest.json") != export_pins[model] for model in models):
            raise ValueError("encoder export manifests changed during the report")
        means = matrix_sum / len(seeds)
        for name in ("controlled_values", "agreement"):
            map_sum[name] /= len(seeds)
        for seed in seeds:
            rates = {(r["system"], r["slice"], r["population"]): r for r in all_tables["polyphony_summary"] if r["seed"] == seed}
            for before, after in contrasts:
                for (system, population, subset), row in list(rates.items()):
                    if system == before:
                        other = rates[after, population, subset]
                        for metric in ("score", "delta", "within_distance", "cross_distance"):
                            a, b = row[metric], other[metric]
                            all_tables["paired_differences"].append(dict(seed=seed, from_system=before,
                                to_system=after, metric="Polyphony " + metric, slice=population + "/" + subset,
                                difference=b-a if a is not None and b is not None else None))
        summary = _summarize_seed_tables(all_tables, seeds)
        np.savez_compressed(stage / "data/across-seeds.npz", distances=means, **map_sum)
        _write_tables(stage / "tables", {**all_tables, "coverage": coverage}, "")
        _write_tables(stage / "tables", summary, "_across_seeds")
        for name, fields in diagnostic.TABLE_FIELDS.items():
            if diagnostics or name == "full_match":
                with (stage / "tables" / f"diagnostic_{name}.csv").open("w", encoding="utf-8", newline="") as stream:
                    writer = csv.DictWriter(stream, fieldnames=fields.split())
                    writer.writeheader()
                    writer.writerows(diagnostic_rows[name])
        rankings = tuple([row[field] for row in summary["pairwise_spearman"] if row["system"] in systems]
                         for field in ("top_overlap_mean", "near_far_win_rate_mean"))
        write_view(stage / "views/across-seeds.js", "across-seeds", means, map_sum, summary,
                   tolerance, systems=systems, seeds=seeds, rankings=rankings)
        write_page(stage / "encoder_geometry.html", labels, [components[x] for x in labels], coverage,
                   architecture=experiment["identity"]["config"]["architecture"]["encoder"]["type"],
                   evaluation=identity["evaluation_id"], excluded=identity["excluded_pinyin"],
                   tolerance=tolerance, systems=systems, seeds=seeds, diagnostics=diagnostics)
        render_distance_maps(stage / "figures", labels, means[1:], map_sum["component_order"], encoder_models=models,
                             architecture=architecture_name,
                             provenance={"source_digest": content_hash(report_identity),
                                         "evaluation_manifest_sha256": pins["evaluation"],
                                         "hidden_export_manifests": export_pins,
                                         "aggregation": "mean distance across seeds"})
        render_residual_histograms(
            stage / "figures", models, histogram_seeds, protocol=protocol, architecture=architecture_name,
            provenance={"source_digest": content_hash(report_identity),
                        "evaluation_manifest_sha256": pins["evaluation"],
                        "hidden_export_manifests": export_pins,
                        "aggregation": "mean of seedwise normalized histograms and tail shares",
                        "tail_fraction": .05, "tail_cutoff_ties": "include",
                        "dominant_character_fraction_exclusive": .5},
        )
        render_geometry_figures(stage / "figures", labels, means, map_sum, summary,
                                systems=systems, provenance={"source_digest": content_hash(report_identity)},
                                architecture=architecture_name)
        from .human_agreement import publish_primary_coverage
        publish_primary_coverage(stage, None, tolerance=tolerance, rows=primary_coverage)
        from ..visualization.agreement_forests import primary_scores, render_forest
        render_forest(stage / 'figures', primary_scores(summary), models=models,
            architecture=architecture_name, reference='DIMSIM', seeds=seeds,
            support=f'Primary inventory · {len(labels)} tonal readings · {len(seeds)} seeds',
            provenance={'source_digest': content_hash(report_identity), 'inputs': report_identity})
        properties = property_records(diagnostic_rows['full_match'], all_tables['polyphony_summary'], core, models, seeds)
        publish_encoder(stage, architecture=architecture_name, models=models, seeds=seeds,
            agreement=agreement_rows, properties=properties, acoustic=acoustic_rows,
            tolerance=tolerance, provenance={'source_digest': content_hash(report_identity), 'inputs': report_identity,
                'acoustic_target_sha256': experiment['artifacts']['targets.npy'],
                'inventory_sha256': sha256_file(stage/'data/inventory.json')})
        if human_agreement:
            from .human_agreement import publish
            publish(stage / 'human-agreement', human_rows, human_pairs, systems=systems, seeds=seeds,
                    title=architecture_name, tolerance=tolerance, inputs=report_identity,
                    deterministic=['DIMSIM', *report_identity['deterministic_sources']], model_coverage=human_coverage,
                    forests=False)
        seal_bundle(stage, "encoder_geometry_report", report_identity)
    return target
