import math
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F

SEED = 20261016
DIM = 86


def projection(hidden=4096):
    if hidden == 4096:
        return torch.load(
            Path(__file__).with_name("projection.pt"), weights_only=True, map_location="cpu"
        )
    gen = torch.Generator(device="cpu").manual_seed(SEED)
    return torch.randn(hidden, 32, generator=gen, dtype=torch.float32) / math.sqrt(hidden)


def jsd(loga, logb):
    logm = torch.logaddexp(loga, logb) - math.log(2)
    return 0.5 * ((loga.exp() * (loga - logm)).sum(-1) + (logb.exp() * (logb - logm)).sum(-1))


def features(logh, logv, logb, hiddenh, hiddenv, hiddenb, project):
    logs = [logh.float(), logv.float(), logb.float()]
    ps = [x.exp() for x in logs]
    top = [x.topk(2, dim=-1) for x in ps]
    ids = [x.indices[:, 0:1] for x in top]
    vals = [-(p * l).sum(-1) / math.log(l.shape[-1]) for p, l in zip(ps, logs)]
    vals += [t.values[:, 0] for t in top]
    vals += [t.values[:, 0] - t.values[:, 1] for t in top]
    vals += [jsd(logs[a], logs[b]) / math.log(2) for a, b in ((0, 1), (1, 2), (0, 2))]
    # The saved gates expect cross-probabilities grouped by the branch proposing the token.
    vals += [
        ps[a].gather(-1, ids[b]).squeeze(-1)
        for a, b in ((1, 0), (2, 0), (0, 1), (2, 1), (0, 2), (1, 2))
    ]
    vals += [(ids[a] == ids[b]).squeeze(-1).float() for a, b in ((0, 1), (1, 2), (0, 2))]
    vals += [F.cosine_similarity(ps[0] - ps[1], ps[1] - ps[2], dim=-1, eps=1e-12)]
    assert len(vals) == 22
    hidden = [F.normalize(x.float(), dim=-1) @ project for x in (hiddenh, hiddenv, hiddenb)]
    result = torch.cat(
        [torch.stack(vals, -1), hidden[0] - hidden[1], hidden[1] - hidden[2]], -1
    )
    assert result.shape[-1] == DIM and torch.isfinite(result).all()
    return result


class Gate(nn.Module):
    def __init__(self):
        super().__init__()
        self.first = nn.Linear(DIM, 32)
        self.last = nn.Linear(32, 1)
        self.register_buffer("mean", torch.zeros(DIM))
        self.register_buffer("std", torch.ones(DIM))
        # Some LLaVA loaders disable Linear.reset_parameters globally.
        gen = torch.Generator(device="cpu").manual_seed(SEED)
        with torch.no_grad():
            for layer in (self.first, self.last):
                layer.weight.copy_(torch.randn(layer.weight.shape, generator=gen) * 0.01)
                layer.bias.zero_()
        assert sum(p.numel() for p in self.parameters()) == 2817

    def forward(self, x):
        return self.last(torch.tanh(self.first((x - self.mean) / self.std))).squeeze(-1)


def mixture(logh, logv, gate):
    g = torch.as_tensor(gate, dtype=torch.float32, device=logh.device)
    if g.ndim == logh.ndim - 1:
        g = g.unsqueeze(-1)
    return torch.logaddexp(logh.float() + torch.log1p(-g), logv.float() + torch.log(g))


def fit(cache):
    x = cache["features"].clone().float()
    lh, lv, weights = (
        cache[k].clone().float() for k in ("logpH_gold", "logpV_gold", "weights")
    )
    if x.ndim != 2 or x.shape[1] != DIM or any(y.shape != (len(x),) for y in (lh, lv, weights)):
        raise ValueError("Expected features [N, 86] and three vectors [N]")
    if (weights < 0).any() or not torch.isclose(weights.sum(), weights.new_tensor(1.0)):
        raise ValueError("Training weights must be nonnegative and sum to one")
    head = Gate()
    with torch.no_grad():
        head.mean.copy_(x.mean(0))
        head.std.copy_(x.std(0, unbiased=False).clamp_min(1e-6))
    optimizer = torch.optim.Adam(head.parameters(), lr=0.001)
    trace = []
    for step in range(100):
        optimizer.zero_grad(set_to_none=True)
        a = head(x)
        loss = -(torch.logaddexp(lh + F.logsigmoid(-a), lv + F.logsigmoid(a)) * weights).sum()
        assert torch.isfinite(loss)
        loss.backward()
        assert all(
            p.grad is not None and torch.isfinite(p.grad).all() for p in head.parameters()
        )
        nn.utils.clip_grad_norm_(head.parameters(), 1.0)
        optimizer.step()
        trace.append(float(loss.detach()))
    head.eval().requires_grad_(False)
    return head, trace


class HVMD(nn.Module):
    def __init__(self, gate, hidden_size=4096):
        super().__init__()
        self.gate = gate
        self.register_buffer("project", projection(hidden_size))

    @classmethod
    def load(cls, checkpoint, hidden_size=4096):
        gate = Gate()
        gate.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
        return cls(gate, hidden_size).eval().requires_grad_(False)

    def forward(self, history, vision, question):
        logits, hidden = zip(history, vision, question)
        logs = [z.float().log_softmax(-1) for z in logits]
        x = features(*logs, *hidden, self.project)
        g = self.gate(x).sigmoid()
        return mixture(logs[0], logs[1], g), g
