"""Dictionary loss and activation measurements on a supplied split."""

import torch


@torch.no_grad()
def evaluate(model, teacher, x, y, batch, *, train_gate=False):
    totals = {}
    counts = torch.zeros_like(model.age)
    histogram = torch.zeros(len(counts)+1, dtype=torch.long, device=x.device)
    for inputs, outputs in zip(x.split(batch), y.split(batch)):
        scores = model.encoder.scores(inputs)
        z = model.encoder.activate(scores, train_gate=train_gate)
        terms, _, _ = model.terms(teacher, inputs, outputs, z, diagnostics=True)
        terms.update(penalty=model.penalty(scores, z), l1=z.abs().sum(1).mean(),
                     l0=(z != 0).sum(1).float().mean(), score_rms=scores.square().mean(),
                     activation_rms=z.square().mean())
        for key, value in terms.items():
            if value is not None:
                totals[key] = totals.get(key, 0.) + float(value)*len(inputs)
        counts += (z != 0).sum(0)
        histogram += torch.bincount((z != 0).sum(1), minlength=len(histogram))
    output = {key: totals[key]/len(x) if key in totals else None
              for key in (*totals, "lx", "ly", "oa")}
    output.update(frequency=(counts/len(x)).tolist(), histogram=histogram.tolist(),
                  split_inactive=float((counts == 0).float().mean()),
                  decoder_norm=model.norm_squared().sqrt().tolist(),
                  input_norm_contribution=None if model.input_head is None else
                  (model.input_head.weight.square().sum(0)/(model.input_head.out_features*model.variance[0])).tolist(),
                  output_norm_contribution=None if model.output_head is None else
                  (model.output_head.weight.square().sum(0)/(model.output_head.out_features*model.variance[1])).tolist(),
                  thresholds=None if model.encoder.log_threshold is None else model.encoder.log_threshold.exp().tolist())
    return output
