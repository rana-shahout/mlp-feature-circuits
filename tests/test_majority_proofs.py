"""Control invariants for the T2 feature-quality experiment."""
import numpy as np

from src.framework.direction1.majority_controls.controls import collisions, domain, features, proofs


def test_disjoint_midpoint_certificates():
    x, y = domain("l1")
    evidence = proofs()
    witnesses = np.asarray(evidence["l1_quartets"])
    a,b,c,d = witnesses.T
    assert len(np.unique(witnesses)) == witnesses.size
    assert (y[a]+y[b] == 2).all() and (y[c]+y[d] == 0).all()
    np.testing.assert_array_equal(x[a]+x[b], x[c]+x[d])
    assert 1-len(witnesses)/512 == evidence["l1_uniform_affine_upper"] < .99


def test_shuffles_and_domains():
    x = np.random.default_rng(150).integers(0, 2, size=(50, 27))
    for name, p in proofs()["permutations"].items():
        triples = np.asarray(p["triples"])
        assert np.unique(triples).size == 27
        np.testing.assert_array_equal(features(x, name), np.median(x[:, triples], axis=2))
        assert p["pair_fraction"] < 1
        assert domain(name) is None
    assert domain("l2")[1].sum() == 4


def test_conditional_bound():
    x = np.array([[0],[0],[0],[1]])
    y = np.array([1,0,1,0])
    t = np.array([[2,0],[0,2],[1,1],[3,0]])
    result = collisions(x,y,t,t)
    assert result["accuracy_ceiling"] == result["agreement_ceiling"] == .75
    assert result["logits_mse_floor"] == .5
    assert result["decision_conflicts"] == result["label_conflicts"] == result["logit_conflicts"] == 1
