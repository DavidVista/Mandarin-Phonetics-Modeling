"""Compact system labels shared by static renderer families."""


def system_label(model):
    if model.startswith("components-acoustic-lambda-"):
        return "C+A (λ = " + model.split("lambda-")[1] + ")"
    if model.startswith("syllable-acoustic-lambda-"):
        return "S+A (λ = " + model.split("lambda-")[1] + ")"
    return {"syllable": "Syll.", "components": "Comp.", "acoustic": "Acoustic",
            "pretrained-bert": "Pretrained BERT", "Acoustic targets": "Wav2vec2-zh-cn",
            "Wav2vec2 zh-cn": "Wav2vec2-zh-cn"}.get(model, model)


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
