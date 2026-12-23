"""Independent, cache-free VR1 correctness and negative controls."""
import hashlib
import itertools

import numpy as np
import pytest
import torch

from src.framework.direction1.sd12.aggregate import ranked_precision
from src.framework.direction1.vr1 import bank, campaign, heads, metrics


def test_partition_oracle():
    docs = np.repeat(np.arange(9000, 15000), 17)
    ordered = sorted(range(9000, 9000 + 100000 // 17),
                     key=lambda d: hashlib.sha256(f"vr1-layer13-v1:{d}".encode()).digest())
    split = bank.split(docs)
    offset = 0
    for role, count in [('fit', 1928), ('tune', 482), ('eval', 964)]:
        expected = np.flatnonzero(np.isin(docs, ordered[offset:offset + count]))
        np.testing.assert_array_equal(split[role], expected)
        assert docs[100000] not in docs[split[role]]
        offset += count


def test_pronoun_slice_and_word_boundaries():
    texts = ["other theatre itself hits his1 shear", "sHE!", "HERself, here", "a (THEIRS)"]
    prompts = np.tile(np.arange(16), (4, 1))
    prompts[2, -1], prompts[3, -1] = 0, 14

    class Tokenizer:
        def batch_decode(self, tokens, **kwargs):
            assert tokens == [list(range(15))] * 4
            assert not kwargs["clean_up_tokenization_spaces"]
            return texts

    y = bank.reuse_labels(prompts, Tokenizer())
    assert y["A"].tolist() == [0, 0, 1, 1]
    assert y["B"].tolist() == [0, 1, 0, 1]
    assert y["X"].tolist() == [0, 1, 1, 0]
    assert heads.oracle_checks() == dict(tree_leaves=4, tree_accuracy=1, relu_accuracy=1,
                                         affine_ceiling=.75)


def test_frozen_native_uses_tail_normalization_and_full_vocab():
    h = torch.tensor([[1.], [2.], [-1.]])
    table = torch.tensor([[3.], [5.]])
    b = torch.tensor([1, 0, 1])
    ids = np.array([1, 2, 0])
    state = dict(norm=[torch.ones(577), torch.full((577,), .5)],
                 weights={"head.weight": torch.tensor([[1., 0.], [0., 1.], [0., 0.]]),
                          "head.bias": torch.tensor([0., 0., 1.])})
    logits = np.array([[1., 2., 1.], [2., 1., 1.], [-1., 2., 1.]])
    expected = np.exp(logits[np.arange(3), ids]) / np.exp(logits).sum(axis=1)
    np.testing.assert_allclose(bank.native(h, b, table, state, ids), expected, rtol=1e-6)


def test_first_proposal_target_and_label_mask(monkeypatch):
    # A first hit, a lower-ranked hit and an uncovered label.
    n = 9
    history = torch.arange(16).repeat(n, 1)
    src = dict(history=history, b=torch.full((n,), 12), y=torch.tensor([3, 4, 13]*3),
               doc=torch.arange(n), index=torch.arange(15, 15+n))
    indices = np.tile(np.arange(3, 13), (n, 1))
    scores = np.tile(np.arange(10, 0, -1) / 55., (n, 1)).astype('f')
    table = torch.arange(16*32, dtype=torch.float32).view(16, 32)
    monkeypatch.setattr(bank, 'preflight', lambda: dict(
        row_ids=dict(fit=[0, 1, 2], tune=[3, 4, 5], eval=[6, 7, 8])))
    monkeypatch.setattr(bank, '_root', lambda: None)
    monkeypatch.setattr(bank.data, 'load', lambda *a, **k: src)
    monkeypatch.setattr(bank.generate, 'load', lambda *a: (indices, scores, np.full(n, 7)))
    monkeypatch.setattr(bank.data, 'tokenizer', lambda: None)
    monkeypatch.setattr(bank.data, 'embedding', lambda *a: table)
    monkeypatch.setattr(bank.data, '_windows', lambda *a: (torch.zeros(1, 33), None))
    monkeypatch.setattr(bank.neural, 'token_projection', lambda: torch.eye(32))
    monkeypatch.setattr(bank, '_representations', lambda *a: None)
    monkeypatch.setattr(bank, '_matched', lambda *a: {})
    monkeypatch.setattr(bank, 'reuse_labels', lambda *a: {})
    d = bank.build(716221)
    assert d['fit']['V'].tolist() == [True, False, False]
    assert not {'A', 'B', 'X', 'V', 'y'} & d['eval'].keys()
    assert 'eval' not in d['provenance']['checks']
    expected = np.r_[np.log(8), scores[0], table[14], table[15], table[12],
                     0, scores[0, 0], table[3]]
    np.testing.assert_allclose(d['eval']['shared'][0], expected)
    assert d['unlock']()['V'].tolist() == [True, False, False]
    assert d['provenance']['checks']['eval']['misses'] == 1


@pytest.mark.parametrize("n", [1, 9, 10, 11, 19, 20, 51])
def test_cutoff_highest_passing_tied_score(n):
    p = np.r_[np.arange(n) // 3, 1., 6.] / 50
    y = np.arange(len(p)) < n
    expected = max(x for x in p if 10 * sum(p[y] >= x) >= 9 * n)
    assert metrics.cutoff(p, y) == expected


def test_half_forwarding_and_loss_denominators():
    s = np.array([.7, .5, .5, .5, .2, .2, .1])
    y = np.array([0, 0, 1, 1, 0, 1, 0])
    rank = np.array([6, 5, 2, 1, 4, 3, 0])
    r = metrics.assess(s, y, rank, None, .5)
    assert r["precision50"] == pytest.approx(2/3)
    assert r["precision90"] == pytest.approx(.5)
    assert r["recall90"] == pytest.approx(2/3)
    assert r["forward90"] == pytest.approx(4/7)
    assert r["filtered90"] == pytest.approx(200/7)
    assert r["lost90"] == pytest.approx(100/7)


def test_document_multiplicity_against_explicit_sorted_rows():
    # Arbitrary lengths stress large shifts and duplicate rows at the cutoff.
    doc = np.repeat(np.arange(4), [13, 27, 5, 3])
    score = np.arange(len(doc)) % 3
    tie = np.random.default_rng(802).permutation(len(doc))
    hit = np.arange(len(doc)) % 5 < 2
    order = np.lexsort((tie, -score))
    weights = np.array([np.bincount(draw, minlength=4)
                        for draw in itertools.product(range(4), repeat=4)], dtype=np.int32)
    take = (weights @ np.bincount(doc)) // 2
    actual = ranked_precision(weights, doc[order], hit[order], take)
    for counts, value in zip(weights, actual):
        rows = [i for i in range(len(doc)) for _ in range(counts[doc[i]])]
        rows.sort(key=lambda i: (-score[i], tie[i]))
        assert value == pytest.approx(np.mean(hit[rows[:len(rows)//2]]))


def test_four_cell_weight_and_distinct_doc_support():
    cells = np.array([0, 0, 0, 1, 2, 3])
    y = np.isin(cells, [1, 2])
    r = metrics.assess(np.array([.5, .5, .5, .6, .6, .2]), y, None, cells, None)
    assert r["balanced"] == pytest.approx(.75)
    assert r["accuracy"] == pytest.approx(.5)
    rows = list(metrics.support(1, 'fit', dict(A=cells//2, B=cells%2,
                                               doc=np.array([9, 9, 7, 1, 2, 3]))))
    assert rows[0]['count'] == 3 and rows[0]['docs'] == 2


def test_shortcut_unknown_fallback_and_tie():
    model = heads._lookup({'last': np.array([3, 3, 5, 5, 5])}, np.array([1, 0, 1, 1, 1]))
    assert heads._predict(model, "lookup", np.array([1, 3, 5, 7])).tolist() == [1, 0, 1, 1]


def test_direct_final_labels_only_and_train_isolation(tmp_path):
    # A minimal X-only dictionary raises KeyError on primitive supervision or TRAIN access.
    x = np.repeat([[-1.], [1.]], [12, 4], axis=0).astype('f')
    y = np.repeat([0, 1], [12, 4])
    data = dict(fit=dict(TC=x, X=y), tune=dict(TC=x+2, X=y), eval=dict(TC=x[::-1].copy()))
    (tmp_path / "heads").mkdir()
    rows = list(heads._fit_group(data, 716221, "X", "TC", tmp_path, False))
    assert len(rows) == 7
    for meta, _, scores in rows:
        assert meta['class_weights'] == pytest.approx([2/3, 2])
        with np.load(tmp_path / meta['checkpoint']) as state:
            assert state['mu'][0] == pytest.approx(-.5)
            assert state['sd'][0] == pytest.approx(np.sqrt(.75))
        if meta['family'] == 'cart':
            assert meta['nodes'] == 3 and meta['depth'] == 1
            np.testing.assert_array_equal(scores, y[::-1])
        if meta['family'] == 'mlp':
            assert meta['params'] == 3*meta['size'] + 1


def test_complete_fit_grid_and_cache(tmp_path):
    rng = np.random.default_rng(135)
    data = {}
    for role in ("fit", "tune", "train"):
        n = 48
        def z():
            return rng.normal(size=(n, 3)).astype('f')
        data[role] = dict(RAW=z(), RANDOM=z(), TC=z(), JOINT=z(), shared=z(),
                          confidence=rng.random(n), native_TC=rng.random(n),
                          native_JOINT=rng.random(n), last=np.arange(n)%7,
                          A=np.arange(n)%2, B=np.arange(n)//2%2, X=np.arange(n)%4//2 ^ (np.arange(n)%2),
                          V=np.arange(n)%3 == 0)
    def run():
        return list(heads.fit_all(data, 716221, tmp_path, True))
    rows = run()
    assert len(rows) == 134
    campaign.validate([meta for meta, _, _ in rows])
    for (m, t, _), (m2, t2, _) in zip(rows, run(), strict=True):
        assert m == m2
        np.testing.assert_array_equal(t, t2)
        if m['family'] == 'mlp':
            assert m['pretrain_steps'] == (2 if m['rep'] == 'MATCHED' else 0)
            assert m['size'] in ((16, 32, 64, 128) if m['task'] == 'V' else (4, 16, 64))
        if m['family'] == 'native':
            np.testing.assert_array_equal(t, data['tune']['native_'+m['rep']])
        if m['family'] == 'logistic':
            assert m['C'] == min(m['history'], key=lambda h: h['tune'])['C']
    bad = [m for m, _, _ in rows]
    with pytest.raises(ValueError):
        campaign.validate(bad[:-1] + bad[:1])
    (tmp_path / bad[0]['checkpoint']).write_bytes(b'changed')
    with pytest.raises(ValueError, match="Checkpoint drift"):
        run()


def test_paired_document_intervals_and_seed_sd():
    # Each document contains all four cells. JOINT wins in different documents
    # across replicas, requiring shared draws before averaging their differences.
    docs = np.repeat([9, 11, 15], 4)
    row = np.arange(len(docs))
    target = np.isin(row % 4, [1, 2])
    records = []
    for selected in ((9,), (11, 15)):
        arr = dict(doc=docs, row=row, A=row % 4 >= 2, B=row % 2 == 1, X=target, tie=row)
        points = []
        for rep in ('RAW', 'TC', 'JOINT', 'RANDOM'):
            correct = np.isin(docs, selected) if rep == 'JOINT' else np.zeros(len(row), bool)
            arr[rep] = np.where(correct, target, ~target).astype(float)
            points.append(dict(task='X', rep=rep, family='cart', size=32, key=rep,
                               balanced=float(correct.mean())))
        records.append((arr, points))
    estimates = list(metrics.resample(records))
    assert len(estimates) == 5
    relative = next(r for r in estimates if (r['left'], r['right']) == ('TC', 'JOINT'))
    assert relative['mean'] == pytest.approx(-.5)
    assert relative['sd'] == pytest.approx(np.sqrt(2)/6)
    assert relative['low'] == pytest.approx(-.5)
    assert relative['high'] == pytest.approx(-.5)
    records[1][0]['doc'] = docs[::-1]
    with pytest.raises(AssertionError):
        list(metrics.resample(records))


def test_source_normalized_content_collision(tmp_path, monkeypatch):
    files = {}
    for i, role in enumerate(('TRAIN', 'SELECT', 'FIT')):
        path = tmp_path / f'windows-{role}.pt'
        torch.save(dict(index=[i], sha256=['shared' if i != 1 else 'independent']), path)
        files[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    monkeypatch.setattr(bank, '_root', lambda: tmp_path)
    monkeypatch.setattr(bank, '_sources', lambda _: ({}, {'files': files}))
    monkeypatch.setattr(bank.data, 'load', lambda *a, **k: pytest.fail('Collision not rejected'))
    with pytest.raises(Exception, match='Document leakage'):
        bank.preflight()
