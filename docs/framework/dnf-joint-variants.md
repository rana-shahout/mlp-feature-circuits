# Signed-DNF first-layer JOINT target comparison

The frozen `configs/framework/dnf-joint-variants.yaml` uses the signed-DNF
teacher and split provenance from the JOINT_post correction. Each family
trains one encoder per seed. The five seeds share the same initialization
and minibatch stream across families. The auxiliary weights are 1 for
JOINT_pre and JOINT_post and 0.5 per head for JOINT_three. Reconstruction
has weight 1 wherever present. Each head has its own FIT population
variance and affine bias. AuxK uses the same normalized weights and
detached residuals. One common feature scale enforces the weighted norm
across all active decoder heads.

The primary JOINT and SAE paths use the frozen teacher's first affine and
ReLU on the reconstructed input. Only their induced matrix is constrained.
The TC path feeds its affine post-ReLU prediction into the original suffix.
The dense endpoint also stores independent learned readouts for the three
JOINT variants. These use the same frozen encoder and intervention bank.
The learned preactivation readout applies ReLU once. The learned
postactivation readout feeds its raw prediction into the original suffix.

The 25 training tasks produce up to 125 primary endpoints and 20 dense
readouts on existing checkpoints. TEST has been used in earlier studies.
The test lock records frozen config and teacher hashes, warm and refit
checkpoint hashes, support and primary and auxiliary export hashes, and
SELECT clause matches and signs. For the near-zero sign diagnostic the
band ends at the pooled 5th percentile of absolute FIT preactivations,
using the empirical order statistic. Raw results retain the counts of
sign disagreements and the eligible coordinate denominators separately
for TEST inputs and intervention bases and flips. The three primary
figures use sample SD across dictionary seeds on one teacher.
