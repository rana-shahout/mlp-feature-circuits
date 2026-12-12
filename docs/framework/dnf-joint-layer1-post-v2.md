# Signed-DNF layer-one replacement with JOINT_post

The original `dnf-joint-layer1.yaml` campaign at commit `3ebef5b` fitted
the two teacher logits in the JOINT training-only head. We refer to that
historical condition as **JOINT_logits**. Its published bundle is
`results/direction2/dnf-joint-layer1/20261210t221842z-52e180a1-e8e0-47c5-b6bc-db168efbb076`.

The versioned `dnf-joint-layer1-post-v2.yaml` fits the teacher's full
256-coordinate post-ReLU layer-one response in the affine auxiliary head of
**JOINT_post** and the affine prediction head of TC. SAE fits input
reconstruction alone. The fixed FIT variance of each target sets its loss
scale, including for AuxK and decoder normalization. The original teacher
logits still supply the Gauss–Newton support score and the frozen downstream
layer still produces deployed logits.

JOINT_post and SAE deploy the constrained input decoder composed with
the teacher's first affine and ReLU. TC deploys its affine hidden prediction
directly. The new protocol records the target in its checkpoint, support,
audit, deployment and TEST-lock identities and publishes to
`results/direction2/dnf-joint-layer1-post-v2/<run-id>/`.
