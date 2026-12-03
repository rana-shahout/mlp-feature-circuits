"""Direction 1 configuration and conservative schema checks."""

import yaml


def load_config(path):
    config = yaml.safe_load(path.read_text())
    sections = {"schema_version", "campaign", "data", "teacher", "search", "timing"}
    fields = {
        "data": "input_dim relevant clauses clause_sizes sizes formula_seed data_seed clause_mixture",
        "teacher": "hidden seed batch epoch_limits lr patience readiness",
        "search": ("widths topk_fractions learning_rates output_weights joint_input_weights feature_trials "
                   "feature_seeds feature_epochs feature_patience feature_batch feature_fit_rows tree_trials "
                   "raw_trials tree_fit_rows tree_workers depths leaves min_samples_leaf "
                   "pruning_quantiles seed shortlist_per_family"),
        "timing": "threads batches warmup repeats",
    }
    if set(config) != sections or config["schema_version"] != 1 or config["campaign"] != "direction1_final_logits":
        raise ValueError("Only Direction 1 final-logit campaigns are accepted")
    if config["data"].get("benchmark") == "digits8x8":
        fields["data"] = "benchmark input_dim sizes data_seed"
    for name, group in fields.items():
        if set(config[name]) != set(group.split()):
            raise ValueError(f"Missing or unknown settings in {name}")
    data, teacher, search, timing = (config[name] for name in fields)
    if len(data["sizes"]) != 3 or min(data["sizes"]) <= 0:
        raise ValueError("Expected positive FIT, SELECT and TEST split sizes")
    if not 0 < teacher["readiness"] <= 1 or min(teacher["epoch_limits"]) < 1:
        raise ValueError("Invalid teacher readiness or epoch budget")
    if any(f is not None and not 0 < f <= 1 for f in search["topk_fractions"]):
        raise ValueError("TopK fractions must be in (0, 1]")
    if search["tree_workers"] < 1 or timing["threads"] < 1:
        raise ValueError("Worker and thread counts must be positive")
    if not search["feature_seeds"] or search["shortlist_per_family"] < 1 or min(search["widths"]) < 1:
        raise ValueError("Expected feature seeds, shortlist and widths")
    if search["feature_fit_rows"] is not None and not 0 < search["feature_fit_rows"] <= data["sizes"][0]:
        raise ValueError("Invalid feature FIT subset size")
    if search["tree_fit_rows"] is not None and not 0 < search["tree_fit_rows"] <= data["sizes"][0]:
        raise ValueError("Invalid tree FIT subset size")
    return config
