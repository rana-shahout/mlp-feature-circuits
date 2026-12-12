"""Identity of the corrected signed-DNF campaign."""

PROTOCOL = "dnf-joint-layer1-post-v2"
TARGETS = {
    "joint": {"label": "JOINT_post", "prediction_target": "teacher_layer1_post_relu"},
    "sae": {"label": "SAE", "prediction_target": None},
    "tc": {"label": "TC", "prediction_target": "teacher_layer1_post_relu"},
}


def protocol_identity(plan):
    if plan.get("protocol") != PROTOCOL or plan.get("targets") != TARGETS:
        raise ValueError("Expected JOINT_post protocol identity")
    return {"protocol": PROTOCOL, "targets": plan["targets"]}


def target_identity(plan, family):
    return protocol_identity(plan)["targets"][family] | {"protocol": PROTOCOL}


def require_identity(record, expected, artifact):
    if any(key not in record or record[key] != value for key, value in expected.items()):
        raise ValueError(f"{artifact} identity mismatch")
