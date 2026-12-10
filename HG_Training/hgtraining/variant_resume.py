"""Compatibility hook for checkpoints whose saved trainer used precomputed page variants."""


def upgrade_test_inputs(state, project):
    augmentation = state["contract"].get("augmentation", {})
    if augmentation.get("training_cache") != "datasets.benchmark_cache":
        return
    del augmentation["training_cache"]
    runtime = state["runtime"]
    runtime.pop("datasets/benchmark_cache.py", None)
    # Bootstrap and the saved trainer each read the original checkpoint. Embed
    # this hook on both reads so the next saved checkpoint resumes online by itself.
    name = "hgtraining/variant_resume.py"
    runtime[name] = (project / name).read_text(encoding="utf-8-sig")
