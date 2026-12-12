"""Identity of the corrected signed-DNF campaign."""

PROTOCOL = "dnf-joint-layer1-post-v2"
TARGETS = {
    "joint": {"label": "JOINT_post", "prediction_target": "teacher_layer1_post_relu"},
    "sae": {"label": "SAE", "prediction_target": None},
    "tc": {"label": "TC", "prediction_target": "teacher_layer1_post_relu"},
}


def protocol_identity(plan):
    protocol = plan.get("protocol")
    expected = {PROTOCOL: TARGETS, VARIANTS: VARIANT_TARGETS}.get(protocol)
    if expected is None or plan.get("targets") != expected:
        raise ValueError("Unexpected DNF replacement protocol identity")
    return {"protocol": protocol, "targets": expected}


def target_identity(plan, family):
    return protocol_identity(plan)["targets"][family] | {"protocol": plan["protocol"]}


def require_identity(record, expected, artifact):
    if any(key not in record or record[key] != value for key, value in expected.items()):
        raise ValueError(f"{artifact} identity mismatch")


VARIANTS = "dnf-joint-variants"
VARIANT_TARGETS = {
    "joint_pre": {"label": "JOINT_pre", "prediction_target": "teacher_layer1_pre_relu",
                  "weights": {"x": 1, "pre": 1}},
    "joint_post": TARGETS["joint"] | {"weights": {"x": 1, "post": 1}},
    "joint_three": {"label": "JOINT_three", "prediction_target": "teacher_layer1_pre_and_post_relu",
                    "weights": {"x": 1, "pre": .5, "post": .5}},
    "sae": TARGETS["sae"] | {"weights": {"x": 1}},
    "tc": TARGETS["tc"] | {"weights": {"post": 1}},
}


def families(plan):
    return tuple(protocol_identity(plan)["targets"])


def tasks(plan):
    return [(family, seed) for seed in plan["seeds"] for family in families(plan)]


def levels(plan, family):
    return (None,) if family == "tc" else plan["percentages"]


def auxiliary_readouts(plan, family, percent):
    if plan["protocol"] != VARIANTS or percent != 0 or family == "tc":
        return ()
    return tuple(name for name in ("pre", "post") if name in VARIANT_TARGETS[family]["weights"])


def primary_readout(family):
    return "direct_post" if family == "tc" else "induced"
