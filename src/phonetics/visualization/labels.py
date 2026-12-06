"""Compact system labels shared by static renderer families."""


def system_label(model):
    if model.startswith("components-acoustic-lambda-"):
        return "C+A (λ = " + model.split("lambda-")[1] + ")"
    if model.startswith("syllable-acoustic-lambda-"):
        return "S+A (λ = " + model.split("lambda-")[1] + ")"
    return {"syllable": "Syll.", "components": "Comp.", "acoustic": "Acoustic",
            "pretrained-bert": "Pretrained BERT", "Acoustic targets": "Wav2vec2-zh-cn",
            "Wav2vec2 zh-cn": "Wav2vec2-zh-cn"}.get(model, model)


def validate_figure_layout(layout):
    """Validate presentation choices independently of numerical report inputs."""
    if not isinstance(layout, dict) or set(layout) - {'property_orders', 'radar_models'}:
        raise ValueError('figure_layout accepts property_orders and radar_models')
    orders = layout.get('property_orders', {})
    if not isinstance(orders, dict) or set(orders) - {'homophony', 'polyphony'}:
        raise ValueError('property_orders accepts homophony and polyphony')
    for recipe in orders.values():
        if not isinstance(recipe, list) or not recipe:
            raise ValueError('Property order must be a nonempty list')
        selectors = []
        for entry in recipe:
            if isinstance(entry, str) and entry.strip():
                selectors.append(('model', entry))
            elif (isinstance(entry, dict) and set(entry) == {'family', 'lambda_order'}
                  and entry['family'] in ('syllable-acoustic', 'components-acoustic')
                  and entry['lambda_order'] in ('ascending', 'descending')):
                selectors.append(('family', entry['family']))
            else:
                raise ValueError('Use a model ID or a family with ascending/descending lambda_order')
        if len(set(selectors)) != len(selectors):
            raise ValueError('Duplicate model/family in property order')
    radars = layout.get('radar_models', {})
    if not isinstance(radars, dict):
        raise ValueError('radar_models must map architecture names to figure IDs')
    for architecture, figures in radars.items():
        if architecture not in ('bert', 'char_bilstm') or not isinstance(figures, dict):
            raise ValueError('radar_models requires bert or char_bilstm mappings')
        for name, models in figures.items():
            if (not isinstance(name, str) or not name or not isinstance(models, list) or not models
                    or any(not isinstance(m, str) or not m.strip() for m in models)
                    or len(set(models)) != len(models)):
                raise ValueError('Radar selections require a figure ID and unique model IDs')


def ordered_property_models(models, recipe):
    """Sort lambda numerically; append unlisted modes without silently hiding them."""
    from ..objectives import parse_model_id
    ordered = []
    for entry in recipe:
        if isinstance(entry, str):
            selected = [entry] if entry in models else []
        else:
            selected = []
            for model in models:
                try:
                    family, weight = parse_model_id(model)
                except ValueError:
                    continue
                if family == entry['family'] and weight is not None:
                    selected.append(model)
            selected.sort(key=lambda model: (parse_model_id(model)[1], model),
                          reverse=entry['lambda_order'] == 'descending')
        for model in selected:
            if model in ordered:
                raise ValueError(f'Overlapping property order selectors: {model}')
            ordered.append(model)
    return ordered + [model for model in models if model not in ordered]


def configured_radars(requests, architecture, layout):
    overrides = layout.get('radar_models', {}).get(architecture, {})
    unknown = set(overrides) - {r['id'] for r in requests}
    if unknown:
        raise ValueError('Unknown radar figure IDs: ' + ', '.join(sorted(unknown)))
    return [dict(request, models=list(overrides[request['id']]))
            if request['id'] in overrides else request for request in requests]


def radar_requests(mode, models, *, control=None):
    """Keep scientific comparison groups explicit, including missing series."""
    if mode.lower() not in {"bilstm", "char_bilstm", "char-bilstm"}:
        return [{"id": "agreement-radar" + (f"-{i//4+1}" if len(models) > 4 else ""),
                 "kind": "agreement-radar", "models": list(models)[i:i+4]}
                for i in range(0, len(models), 4)]
    groups = [
        ("objectives-radar", ["syllable", "components", "acoustic", "components-acoustic-lambda-3"] + ([control] if control else [])),
        ("lambda-radar", ["components", "components-acoustic-lambda-1", "components-acoustic-lambda-3", "components-acoustic-lambda-10"]),
        ("syllable-alignment-radar", ["syllable", "syllable-acoustic-lambda-1"]),
        ("components-alignment-radar", ["components", "components-acoustic-lambda-1"]),
    ]
    covered = {model for _, selected in groups for model in selected}
    extra = [model for model in models if model not in covered]
    groups.extend((f"additional-modes-radar-{i//4+1}", extra[i:i+4]) for i in range(0, len(extra), 4))
    return [{"id": name, "kind": "agreement-radar", "models": selected} for name, selected in groups]
