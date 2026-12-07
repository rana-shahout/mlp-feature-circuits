"""FIT-only candidate training and SELECT checkpoint scoring."""

from copy import deepcopy
from dataclasses import dataclass

import torch
from sklearn.tree import DecisionTreeRegressor
from torch import Tensor, nn
from torch.nn import functional as F

from src.framework.benchmarks import LookupTeacher, affine
from src.framework.methods import Affine, Dictionary, FeatureProgram, NativeBank, Tree, topk
from src.models import SparseTranscoder


@dataclass(frozen=True)
class Paired:
    inputs: Tensor
    hidden: Tensor
    outputs: Tensor


@torch.no_grad()
def capture(model, inputs: Tensor, row_limit: int) -> Paired:
    bank, down = model.operators()
    batches = []
    for xs in inputs.split(128):
        state = model.prefix(xs)
        u = model.norm_region(state) if isinstance(model, LookupTeacher) else state
        h = bank(u)
        y = down(h)
        batches.append(tuple(t.flatten(0, -2) for t in (u, h, y)))
        if sum(len(batch[0]) for batch in batches) >= row_limit:
            break
    return Paired(*(torch.cat(parts)[:row_limit] for parts in zip(*batches)))


def train_teacher(model, fit, select, steps, batch_size, lr, seed, *, adamw=False, regression=False):
    loss_fn = F.mse_loss if regression else F.cross_entropy
    optimizer_type = torch.optim.AdamW if adamw else torch.optim.Adam
    optimizer = optimizer_type(model.parameters(), lr=lr, weight_decay=0)
    generator = torch.Generator(device=fit[0].device).manual_seed(seed)
    best_loss = float("inf")
    best = None
    stride = max(1, steps // 25)
    for step in range(steps):
        rows = torch.randint(len(fit[0]), (batch_size,), generator=generator, device=fit[0].device)
        optimizer.zero_grad()
        loss_fn(model(fit[0][rows]), fit[1][rows]).backward()
        optimizer.step()
        if (step + 1) % stride == 0 or step + 1 == steps:
            with torch.no_grad():
                loss = loss_fn(torch.cat([model(x) for x in select[0].split(batch_size)]), select[1])
            if loss < best_loss:
                best_loss = float(loss)
                best = deepcopy(model.state_dict())
    if best is None:
        raise ValueError("Teacher training produced no finite SELECT checkpoint")
    model.load_state_dict(best)
    for parameter in model.parameters():
        parameter.grad = None
    return model.eval().requires_grad_(False)


class Autoencoder(nn.Module):
    def __init__(self, fit: Tensor):
        super().__init__()
        width = fit.shape[-1]
        self.encoder = nn.Linear(width, 2 * width)
        self.decoder = nn.Linear(2 * width, width)
        self.register_buffer("center", fit.mean(0))
        self.k = max(1, min(16, width // 4))
        self.to(fit)

    def forward(self, x: Tensor) -> Tensor:
        return self.decoder(topk(self.encoder(x - self.center), self.k))

    def export(self) -> Dictionary:
        return Dictionary(affine(self.encoder), self.center.detach().clone(), affine(self.decoder), self.k)


def fit_features(fit: Tensor, select: Tensor, steps: int, seed: int, *,
                 fit_target=None, select_target=None):
    torch.manual_seed(seed)
    supervised = fit_target is not None
    if supervised:
        model = SparseTranscoder(fit.shape[1], 2 * fit.shape[1], fit_target.shape[1]).to(fit)
    else:
        model = Autoencoder(fit)
        fit_target, select_target = fit, select
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    generator = torch.Generator().manual_seed(seed)
    best, best_loss = None, float("inf")
    for step in range(steps):
        rows = torch.randint(len(fit), (128,), generator=generator)
        optimizer.zero_grad()
        F.mse_loss(model(fit[rows]), fit_target[rows]).backward()
        optimizer.step()
        with torch.no_grad():
            norms = model.decoder.weight.norm(dim=0)
            if torch.any(norms == 0):
                raise ValueError("Dead decoder atom has zero norm")
            model.decoder.weight.div_(norms)
            if (step + 1) % max(1, steps // 20) == 0 or step + 1 == steps:
                loss = float(F.mse_loss(model(select), select_target))
                if loss < best_loss:
                    best, best_loss = deepcopy(model.state_dict()), loss
    if best is None:
        raise ValueError("Feature training produced no finite SELECT checkpoint")
    model.load_state_dict(best)
    if supervised:
        return Dictionary(affine(model.encoder), fit.new_zeros(fit.shape[1]), affine(model.decoder), None)
    return model.export()


@dataclass(frozen=True)
class TreeReplacement:
    tree: Tree
    encoder: Dictionary | None

    def __call__(self, x: Tensor) -> Tensor:
        return self.tree(x if self.encoder is None else self.encoder.encode(x))


def fit_tree(data: Paired, encoder: Dictionary | None, depth: int, seed: int) -> TreeReplacement:
    features = data.inputs if encoder is None else encoder.encode(data.inputs)
    estimator = DecisionTreeRegressor(max_depth=depth, min_samples_leaf=4, random_state=seed)
    estimator.fit(features.cpu().numpy(), data.outputs.cpu().numpy())
    return TreeReplacement(Tree.from_estimator(estimator, data.inputs.device), encoder)


@dataclass(frozen=True)
class InducedReplacement:
    dictionary: Dictionary
    bank: NativeBank
    down: Affine
    site: str

    def __call__(self, x: Tensor) -> Tensor:
        if self.site == "up":
            return self.down(self.bank(self.dictionary.encode(x)))
        return self.down(self.dictionary.encode(self.bank(x)))


def induced(dictionary: Dictionary, bank: NativeBank, down: Affine, site: str) -> InducedReplacement:
    if site == "up":
        return InducedReplacement(dictionary, bank.compose(dictionary.decoder), down, site)
    if site == "down":
        return InducedReplacement(dictionary, bank, down.compose(dictionary.decoder), site)
    raise ValueError(f"Unknown affine site {site}")


@torch.no_grad()
def fit_bridges(fit: Paired, source: Dictionary, target: Dictionary, bank: NativeBank,
                down: Affine, ridge: float = 1e-3):
    """Greedy shared unit selection using FIT residual scores and ridge refits."""
    code = source.encode(fit.inputs).double()
    native_bank = bank.compose(source.decoder)
    activations = native_bank(code.to(fit.inputs)).double()
    scores = target.encoder(fit.hidden - target.center).double()
    width = activations.shape[1]
    budgets = sorted({min(16, max(1, width // 2)), min(64, width)})
    selected: list[int] = []
    candidate_evaluations = 0
    for step in range(budgets[-1] + 1):
        columns = torch.cat((code, activations[:, selected]), dim=1)
        design = torch.cat((columns, torch.ones_like(columns[:, :1])), dim=1)
        gram = design.T @ design
        gram.diagonal()[:-1].add_(ridge)
        coef = torch.linalg.solve(gram, design.T @ scores)
        if step == 0 or step in budgets:
            yield step, candidate_evaluations, FeatureProgram(
                source, native_bank.subset(selected) if step else None,
                Affine(coef[:-1].T.to(fit.inputs), coef[-1].to(fit.inputs)),
                down.compose(target.decoder), target.k, target.rectify,
            )
        if step == budgets[-1]:
            break
        residual = scores - design @ coef
        strength = (activations.T @ residual).square().sum(1)
        strength /= activations.square().sum(0).clamp_min(ridge)
        strength[selected] = -torch.inf
        candidate_evaluations += width - step
        selected.append(int(strength.argmax()))


def stacked_weights(bank: NativeBank) -> Tensor:
    return bank.up.weight if bank.gate is None else torch.cat((bank.up.weight, bank.gate.weight))


@torch.no_grad()
def choose_mask(weight: Tensor, decoder: Tensor, density: float, rtol: float):
    from src.framework.methods import nullspace

    coefficients = (weight @ decoder).abs()
    mask = torch.zeros_like(coefficients, dtype=torch.bool)
    target = coefficients.numel() - round(density * coefficients.numel())
    remaining = target
    proposals = 0
    for flat in coefficients.flatten().argsort(stable=True).tolist():
        if not remaining:
            break
        row, atom = divmod(flat, decoder.shape[1])
        proposals += 1
        mask[row, atom] = True
        basis = nullspace(weight[mask[:, atom]], rtol)
        if basis.shape[1] and (basis.T @ decoder[:, atom].double()).norm() > rtol:
            remaining -= 1
        else:
            mask[row, atom] = False
    return mask, remaining, proposals


def refit_dictionary(fit: Paired, select: Paired, warm: Dictionary, bank: NativeBank,
                     down: Affine, site: str, steps: int, seed: int, *, mask=None):
    from src.framework.methods import project_atoms

    inputs = fit.inputs if site == "up" else fit.hidden
    u = nn.Parameter(warm.encoder.weight.clone())
    b = nn.Parameter(warm.encoder.bias.clone())
    p = nn.Parameter(warm.decoder.weight.clone())
    v = nn.Parameter(warm.decoder.bias.clone())
    params = (u, b, p, v)
    optim = torch.optim.Adam(params, lr=0.001)
    generator = torch.Generator().manual_seed(seed)
    w = stacked_weights(bank) if site == "up" else down.weight

    def dictionary():
        return Dictionary(Affine(u, b), warm.center, Affine(p, v), warm.k)

    with torch.no_grad():
        if mask is not None:
            p.copy_(project_atoms(w, p, mask, 1e-7))
    best = None
    best_loss = float("inf")
    for step in range(steps):
        rows = torch.randint(len(inputs), (128,), generator=generator)
        optim.zero_grad()
        d = dictionary()
        prediction = induced(d, bank, down, site)(fit.inputs[rows])
        loss = F.mse_loss(prediction, fit.outputs[rows]) + F.mse_loss(d.reconstruct(inputs[rows]), inputs[rows])
        loss.backward()
        optim.step()
        with torch.no_grad():
            if mask is None:
                p.div_(p.norm(dim=0))
            else:
                p.copy_(project_atoms(w, p, mask, 1e-7))
            if (step + 1) % max(1, steps // 10) == 0 or step + 1 == steps:
                score = float(F.mse_loss(induced(d, bank, down, site)(select.inputs), select.outputs))
                if score < best_loss:
                    best_loss = score
                    best = [tensor.detach().clone() for tensor in params]
    if best is None:
        raise ValueError("Dictionary refit produced no finite SELECT checkpoint")
    return Dictionary(Affine(best[0], best[1]), warm.center, Affine(best[2], best[3]), warm.k)


@dataclass(frozen=True)
class DenseBridge:
    source: Dictionary
    hidden: Affine
    output: Affine
    readout: Affine
    target_k: int | None

    def scores(self, x: Tensor) -> Tensor:
        return self.output(self.hidden(self.source.encode(x)).relu())

    def codes(self, x: Tensor) -> Tensor:
        scores = self.scores(x)
        return scores.relu() if self.target_k is None else topk(scores, self.target_k)

    def __call__(self, x: Tensor) -> Tensor:
        return self.readout(self.codes(x))


def fit_dense_bridge(fit: Paired, select: Paired, source: Dictionary, target: Dictionary,
                     down: Affine, steps: int, seed: int) -> DenseBridge:
    torch.manual_seed(seed)
    fit_codes, select_codes = source.encode(fit.inputs), source.encode(select.inputs)
    fit_scores = target.encoder(fit.hidden - target.center)
    select_scores = target.encoder(select.hidden - target.center)
    model = nn.Sequential(nn.Linear(fit_codes.shape[-1], 64), nn.ReLU(),
                          nn.Linear(64, fit_scores.shape[-1])).to(fit.inputs)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    generator = torch.Generator().manual_seed(seed)
    best = None
    best_loss = float("inf")
    for step in range(steps):
        rows = torch.randint(len(fit_codes), (128,), generator=generator)
        optimizer.zero_grad()
        F.mse_loss(model(fit_codes[rows]), fit_scores[rows]).backward()
        optimizer.step()
        if (step + 1) % max(1, steps // 20) == 0 or step + 1 == steps:
            with torch.no_grad():
                loss = float(F.mse_loss(model(select_codes), select_scores))
                if loss < best_loss:
                    best, best_loss = deepcopy(model.state_dict()), loss
    if best is None:
        raise ValueError("Dense bridge has no finite SELECT checkpoint")
    model.load_state_dict(best)
    return DenseBridge(source, affine(model[0]), affine(model[2]), down.compose(target.decoder), target.k)
