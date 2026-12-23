"""SDV1 ungated greedy rounds, replay and aligned, immutable drafter captures.

All calls recompute a committed prefix (no KV state can survive rejection).
Both target paths use the same [batch, 48] layout and vocabulary projection.
The only right padding is masked. Tokens generated as EOS are real tokens.
"""
from contextlib import ExitStack
from functools import lru_cache
import hashlib
import os
from pathlib import Path
import tempfile

import numpy as np
import torch


PROMPT = 32
LIMIT = 16
BLOCK = 4
EOS = 0
VOCAB = 49152


def require(ok, message):
    if not ok:
        raise ValueError(message)


def commit(draft, target, remaining, eos=EOS):
    """Return tokens to append, eligibility, masked labels and bonus (-1 absent).

    target[j] is the argmax after draft[:j]. The last entry is a possible
    bonus, never an acceptance label or part of the accepted draft length.
    """
    require(1 <= len(draft) <= min(BLOCK, remaining), "Invalid proposal length")
    require(len(target) == len(draft) + 1 and eos not in draft[:-1], "Malformed round")
    eligible, labels, added = [], [], []
    rejected = False
    for candidate, prediction in zip(draft, target):
        eligible.append(not rejected)
        labels.append(not rejected and candidate == prediction)
        if not rejected:
            added.append(prediction)
            rejected = candidate != prediction
    bonus = -1
    if not rejected and draft[-1] != eos and len(draft) < remaining:
        bonus = target[-1]
        added.append(bonus)
    return added, eligible, labels, bonus


def check_tokenizers(draft_dir, target_dir):
    from transformers import AutoTokenizer
    a, b = [AutoTokenizer.from_pretrained(path, local_files_only=True, use_fast=True)
            for path in (draft_dir, target_dir)]
    require(a.is_fast and b.is_fast and a.get_vocab() == b.get_vocab()
            and set(a.get_vocab().values()) == set(range(VOCAB)), "Vocabulary mismatch")
    require(a.special_tokens_map == b.special_tokens_map
            and a.all_special_ids == b.all_special_ids, "Special tokens differ")
    for tokenizer in (a, b):
        require((tokenizer.bos_token_id, tokenizer.eos_token_id, tokenizer.unk_token_id,
                 tokenizer.pad_token_id) == (EOS, EOS, EOS, None), "Special token IDs")
        require(tokenizer.encode("<|endoftext|>", add_special_tokens=False) == [EOS], "EOS")
    texts = ["", "Once upon a time", " a  dog!\n\n", "“Hi,” said Zoë. 🐶",
             "can't\tI?", "end<|endoftext|>start", *a.all_special_tokens]
    for special in (False, True):
        for text in texts:
            ids = a.encode(text, add_special_tokens=special)
            require(ids == b.encode(text, add_special_tokens=special), "Encoding mismatch")
            require(a.decode(ids, clean_up_tokenization_spaces=False)
                    == b.decode(ids, clean_up_tokenization_spaces=False), "Decoding mismatch")


@lru_cache(maxsize=1)
def _load(draft_dir, target_dir, device):
    from transformers import AutoModelForCausalLM
    check_tokenizers(draft_dir, target_dir)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    models = []
    for folder, arch in ((draft_dir, (30, 576, 1536, 9, 3)),
                         (target_dir, (24, 2048, 8192, 32, 32))):
        net, report = AutoModelForCausalLM.from_pretrained(
            folder, local_files_only=True, use_safetensors=True, dtype=torch.float32,
            attn_implementation="eager", output_loading_info=True)
        require(not any(report.values()), "Incomplete model weights: " + str(report))
        c = net.config
        require(c.model_type == "llama" and c.vocab_size == VOCAB
                and c.eos_token_id == c.bos_token_id == EOS
                and net.generation_config.eos_token_id == EOS
                and (c.num_hidden_layers, c.hidden_size, c.intermediate_size,
                     c.num_attention_heads, c.num_key_value_heads) == arch, "Architecture")
        models.append(net.eval().requires_grad_(False).to(device))
    return tuple(models)


def _batch(prefixes, device):
    """Right padding is never inferred by token identity."""
    n = len(prefixes)
    ids = np.full((n, PROMPT + LIMIT), EOS, dtype=np.int64)
    lengths = np.asarray([len(p) for p in prefixes])
    require(np.all((PROMPT <= lengths) & (lengths <= PROMPT + LIMIT)), "Prefix length")
    for i, p in enumerate(prefixes):
        ids[i, :len(p)] = p
    mask = np.arange(ids.shape[1])[None, :] < lengths[:, None]
    return torch.from_numpy(ids).to(device), torch.from_numpy(mask).long().to(device)


def _target(net, prefixes, device):
    ids, mask = _batch(prefixes, device)
    logits = net(input_ids=ids, attention_mask=mask, use_cache=False,
                 logits_to_keep=LIMIT + 1).logits
    require(logits.shape == (len(prefixes), LIMIT + 1, VOCAB)
            and torch.isfinite(logits).all(), "Invalid target scores")
    # Column 0 corresponds to prompt index 31, before any generated token.
    return logits.argmax(-1).cpu().numpy()


def _reference(target, prompts, device):
    """Independent greedy generation. No draft IDs or acceptance logic."""
    prefixes = [list(p) for p in prompts]
    finished = [False] * len(prefixes)
    for pos in range(LIMIT):
        if all(finished):
            break
        choices = _target(target, prefixes, device)[:, pos]
        for i, token in enumerate(choices):
            if not finished[i]:
                prefixes[i].append(int(token))
                finished[i] = token == EOS
    return [p[PROMPT:] for p in prefixes]


def _draft(net, prefixes, device):
    """Gather only the producing position, immediately before proposal input."""
    ids, mask = _batch(prefixes, device)
    rows = torch.arange(len(prefixes), device=device)
    cols = mask.sum(1) - 1
    captured = []

    def hook(idx):
        def capture(module, args, write):
            require(idx == len(captured) and args[0].shape == write.shape == (*ids.shape, 576),
                    "Invalid layer capture")
            captured.append((args[0][rows, cols], write[rows, cols]))
        return capture

    with ExitStack() as stack:
        for i, layer in enumerate(net.model.layers):
            stack.enter_context(layer.mlp.register_forward_hook(hook(i)))
        state = net.model(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state
    require(len(captured) == 30, "Missing drafter layer")
    h, u = [torch.stack(values, dim=1) for values in zip(*captured)]
    final = state[rows, cols]
    logits = net.lm_head(final)
    require(logits.shape == (len(prefixes), VOCAB) and torch.isfinite(logits).all(),
            "Invalid drafter projection")
    candidate = logits.argmax(-1)
    logp = logits.log_softmax(-1)
    probs = logp.exp()
    best = probs.topk(2, dim=1).values
    # Entropy in nats. The margin is the gap between probabilities.
    stats = torch.stack((best[:, 0], -(probs * logp).sum(1), best[:, 0] - best[:, 1]), 1)
    return candidate.cpu().tolist(), stats.cpu().numpy(), h.cpu().numpy(), u.cpu().numpy(), final.cpu().numpy()


def _sentinel(draft, target, prompt, device):
    """Compare HF serial calls with padding, batching and changed future IDs."""
    pos = PROMPT - 1
    ids = torch.tensor([prompt], device=device)
    norms, writes, final = [], [], []
    with ExitStack() as stack:
        for layer in draft.model.layers:
            stack.enter_context(layer.post_attention_layernorm.register_forward_hook(
                lambda module, args, output: norms.append(output[0, pos].clone())))
            stack.enter_context(layer.mlp.register_forward_hook(
                lambda module, args, output: writes.append(output[0, pos].clone())))
        stack.enter_context(draft.model.norm.register_forward_hook(
            lambda module, args, output: final.append(output[0, pos].clone())))
        serial = draft(input_ids=ids, use_cache=False).logits[0, pos]
    direct = target(input_ids=ids, use_cache=False).logits[0, pos].argmax().item()
    both = [prompt, list(reversed(prompt)) + [17, 18]]
    candidate, _, h, u, z = _draft(draft, both, device)
    require(candidate[0] == serial.argmax().item()
            and direct == _target(target, both, device)[0, 0], "Serial ID mismatch")
    for want, got in [(torch.stack(norms), h[0]), (torch.stack(writes), u[0]), (final[0], z[0])]:
        torch.testing.assert_close(want.cpu(), torch.from_numpy(got), rtol=.001, atol=.001)
    # Probe the original producing position even after appending real suffix tokens.
    changed = [prompt + [3, 17, 1000], both[1]]
    ids, mask = _batch(changed, device)
    seen = []
    with ExitStack() as stack:
        for layer in draft.model.layers:
            stack.enter_context(layer.mlp.register_forward_hook(
                lambda module, args, output: seen.append((args[0][0, pos], output[0, pos]))))
        after = draft.model(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state
    for got, want in zip(zip(*seen), (h[0], u[0]), strict=True):
        torch.testing.assert_close(torch.stack(got).cpu(), torch.from_numpy(want), rtol=.001, atol=.001)
    torch.testing.assert_close(after[0, pos].cpu(), torch.from_numpy(z[0]), rtol=.001, atol=.001)
    require(_target(target, changed, device)[0, 0] == direct, "Target future leakage")


def _digest_prefix(prefix):
    return hashlib.sha256(np.asarray(prefix, dtype="<i8").tobytes()).hexdigest().encode("ascii")


def _pad(outputs):
    array = np.full((len(outputs), LIMIT), -1, dtype=np.int64)
    for i, tokens in enumerate(outputs):
        array[i, :len(tokens)] = tokens
    return array


def _rounds(draft, target, docs, prompts, device):
    prefixes = [list(p) for p in prompts]
    trace = [[] for _ in docs]
    active = list(range(len(docs)))
    for rnd in range(LIMIT):
        if not active:
            break
        proposals = [[] for _ in docs]
        pending = [[] for _ in docs]
        # Keep uncommitted tokens private to this round. Never use them as
        # input to a later round unless accepted by the target.
        for j in range(BLOCK):
            batch = [i for i in active if len(prefixes[i]) + j < PROMPT + LIMIT
                     and (not proposals[i] or proposals[i][-1] != EOS)]
            if not batch:
                break
            producing = [prefixes[i] + proposals[i] for i in batch]
            tokens, stats, h, u, final = _draft(draft, producing, device)
            for k, i in enumerate(batch):
                pending[i].append(dict(
                    doc=docs[i], round=rnd, step=j+1, prefix_len=len(producing[k]),
                    prefix_sha256=_digest_prefix(producing[k]), candidate=tokens[k],
                    confidence=stats[k, 0], entropy=stats[k, 1], margin=stats[k, 2],
                    h=h[k], u=u[k], final=final[k]))
                proposals[i].append(tokens[k])
        # Fixed batch and position dimensions match the independent reference.
        scored = _target(target, [p + d for p, d in zip(prefixes, proposals)], device)
        for i in active:
            offset = len(prefixes[i]) - PROMPT
            block = proposals[i]
            expected = scored[i, offset:offset + len(block) + 1].tolist()
            added, mask, labels, bonus = commit(block, expected, LIMIT - offset)
            for j, row in enumerate(pending[i]):
                trace[i].append(dict(row, eligible=mask[j], y=labels[j], target=expected[j],
                                     bonus=bonus if j == len(block)-1 else -1))
            prefixes[i].extend(added)
        active = [i for i in active if len(prefixes[i]) < PROMPT + LIMIT
                  and prefixes[i][-1] != EOS]
    require(not active, "Generation limit")
    records = [row for sequence in trace for row in sequence]
    arrays = {name: np.asarray([row[name] for row in records]) for name in records[0]}
    arrays["output"] = _pad([p[PROMPT:] for p in prefixes])
    return arrays


def validate(arrays, docs, prompts):
    """Replay from the saved columns, using no hidden state or model calls."""
    require(np.array_equal(arrays["doc_ids"], docs)
            and np.array_equal(arrays["prompts"], prompts), "Prompt drift")
    require(np.array_equal(arrays["reference"], arrays["output"])
            and arrays["output"].shape == (len(docs), LIMIT), "Target-only parity")
    n = len(arrays["doc"])
    for name in ("h", "u", "final", "confidence", "entropy", "margin"):
        shape = (n, 30, 576) if name in ("h", "u") else (n, 576) if name == "final" else (n,)
        value = arrays[name]
        require(value.shape == shape and value.dtype == np.float32 and np.isfinite(value).all(),
                "Activation or statistic " + name)
    for name in ("target", "candidate"):
        value = arrays[name]
        require(value.shape == (n,) and ((0 <= value) & (value < VOCAB)).all(), "Invalid token")
    for name in ("eligible", "y"):
        require(arrays[name].dtype == np.bool_ and arrays[name].shape == (n,), "Invalid mask")
    cursor = 0
    for doc, prompt, output in zip(docs, prompts, arrays["output"], strict=True):
        committed = []
        rnd = 0
        while cursor < n and arrays["doc"][cursor] == doc:
            require(len(committed) < LIMIT and EOS not in committed, "Extra round")
            start = cursor
            while cursor < n and arrays["doc"][cursor] == doc and arrays["round"][cursor] == rnd:
                cursor += 1
            rows = slice(start, cursor)
            draft = arrays["candidate"][rows].tolist()
            require(draft and (len(draft) == min(BLOCK, LIMIT-len(committed)) or draft[-1] == EOS),
                    "Premature draft stop")
            bonus = arrays["bonus"][rows].tolist()
            expected = arrays["target"][rows].tolist() + [bonus[-1]]
            tokens, eligible, labels, extra = commit(draft, expected, LIMIT-len(committed))
            require(eligible == arrays["eligible"][rows].tolist()
                    and labels == arrays["y"][rows].tolist()
                    and bonus == [-1]*(len(draft)-1) + [extra]
                    and all(0 <= t < VOCAB for t in tokens), "Trace alignment")
            for j in range(len(draft)):
                prefix = prompt.tolist() + committed + draft[:j]
                require(arrays["step"][start+j] == j+1 and arrays["prefix_len"][start+j] == len(prefix)
                        and arrays["prefix_sha256"][start+j] == _digest_prefix(prefix), "Causal prefix")
            committed.extend(tokens)
            rnd += 1
        require(committed and (len(committed) == LIMIT or committed[-1] == EOS)
                and output.tolist() == committed + [-1]*(LIMIT-len(committed)), "Output replay")
    require(cursor == n, "Unexpected rows")


@torch.inference_mode()
def generate(draft_dir, target_dir, docs, prompts, out, device="cuda"):
    """Write one complete shard after independent target-only and trace checks.

    The caller pins both model directories and records the resulting shard hash.
    """
    out = Path(out)
    require(not out.exists(), "Immutable shard")
    require(docs.ndim == 1 and len(docs) and len(np.unique(docs)) == len(docs)
            and prompts.shape == (len(docs), PROMPT) and prompts.dtype == docs.dtype == np.int64
            and np.all((prompts > EOS) & (prompts < VOCAB)), "Invalid prompts")
    with torch.inference_mode(False):
        draft, target = _load(str(draft_dir), str(target_dir), str(device))
    params = [p for net in (draft, target) for p in net.parameters()]
    require(not any(p.requires_grad or p.dtype != torch.float32 for p in params), "Unfrozen model")
    versions = [p._version for p in params]
    texts = prompts.tolist()
    _sentinel(draft, target, texts[0], device)
    expected = _pad(_reference(target, texts, device))
    arrays = _rounds(draft, target, docs, texts, device)
    arrays.update(doc_ids=docs, prompts=prompts, reference=expected)
    validate(arrays, docs, prompts)
    require(versions == [p._version for p in params], "Model changed")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=out.parent) as tmp:
        np.savez(tmp, **arrays)
        tmp.flush()
        os.fsync(tmp.fileno())
        os.link(tmp.name, out)
