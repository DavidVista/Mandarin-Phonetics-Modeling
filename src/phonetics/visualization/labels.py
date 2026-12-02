"""Compact system labels shared by static renderer families."""


def system_label(model):
    if model.startswith("components-acoustic-lambda-"):
        return "C+A (λ = " + model.split("lambda-")[1] + ")"
    if model.startswith("syllable-acoustic-lambda-"):
        return "S+A (λ = " + model.split("lambda-")[1] + ")"
    return {"syllable": "Syll.", "components": "Comp.", "acoustic": "Acoustic",
            "pretrained-bert": "Pretrained BERT"}.get(model, model)


def radar_requests(mode, models, *, control=None):
    """Keep scientific comparison groups explicit, including missing series."""
    if mode.lower() not in {"bilstm", "char_bilstm", "char-bilstm"}:
        return [{"id": "agreement-radar", "kind": "agreement-radar", "models": list(models)}]
    groups = [
        ("objectives-radar", ["syllable", "components", "acoustic", "components-acoustic-lambda-3"] + ([control] if control else [])),
        ("lambda-radar", ["components", "components-acoustic-lambda-1", "components-acoustic-lambda-3", "components-acoustic-lambda-10"]),
        ("syllable-alignment-radar", ["syllable", "syllable-acoustic-lambda-1"]),
        ("components-alignment-radar", ["components", "components-acoustic-lambda-1"]),
    ]
    return [{"id": name, "kind": "agreement-radar", "models": selected} for name, selected in groups]
