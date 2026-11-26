"""Treina o MLP a partir da base preparada e grava as métricas."""
from __future__ import annotations

import math
import time

import torch
from torch import nn

RECIPES = {
    "adam": {"schedule": "constant", "lr": 0.001, "aux_lr": None},
    "muon": {"schedule": "warmup_cosine", "lr": 0.03162277660168379, "aux_lr": 0.1},
}
CLIP_NORM = 5.0
WEIGHT_DECAY = 0.01
ADAM_BETAS = (0.9, 0.999)
ADAM_EPS = 1e-8


class MLP(nn.Module):
    def __init__(self, inputs: int, hidden=(32, 32, 32), activation="relu"):
        super().__init__()
        self.activate = {"relu": torch.relu, "leaky_relu": nn.functional.leaky_relu, "tanh": torch.tanh}[activation]
        self.hidden = nn.ModuleList(
            nn.Linear(a, b) for a, b in zip((inputs, *hidden), hidden)
        )
        self.head = nn.Linear(hidden[-1], 1)
        for layer in self.hidden:
            nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")
            nn.init.zeros_(layer.bias)
        nn.init.normal_(self.head.weight, std=0.01)
        nn.init.zeros_(self.head.bias)

    def forward(self, x):
        for layer in self.hidden:
            x = self.activate(layer(x))
        return self.head(x).squeeze(-1)


def norm(tensors):
    return math.sqrt(sum(float(t.detach().double().square().sum()) for t in tensors))


def rate_factor(step, steps, schedule):
    if schedule == "constant":
        return 1.0
    warmup = int(steps * 0.1)
    if step <= warmup:
        return step / warmup
    progress = (step - warmup) / max(1, steps - warmup)
    return 0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * progress))


def make_optimizers(model, name, lr, aux_lr):
    named = list(model.named_parameters())
    matrices = [p for n, p in named if n.startswith("hidden.") and p.ndim == 2]
    matrix_ids = {id(p) for p in matrices}
    auxiliary = [(n, p) for n, p in named if id(p) not in matrix_ids]

    def groups(parameters):
        parameters = list(parameters)
        return [
            {"params": [p for _, p in parameters if p.ndim == 2], "weight_decay": WEIGHT_DECAY},
            {"params": [p for _, p in parameters if p.ndim != 2], "weight_decay": 0.0},
        ]

    if name == "muon":
        return [
            torch.optim.Muon(matrices, lr=lr, momentum=0.95, nesterov=True,
                             weight_decay=WEIGHT_DECAY, ns_steps=5, adjust_lr_fn="original"),
            torch.optim.AdamW(groups(auxiliary), lr=aux_lr, betas=ADAM_BETAS, eps=ADAM_EPS),
        ], [lr, aux_lr]
    parameters = groups(named)
    return [torch.optim.Adam(parameters, lr=lr, betas=ADAM_BETAS, eps=ADAM_EPS)], [lr]


def evaluate(model, x, y, center):
    with torch.no_grad():
        residual = model(x) + center - y
        return {"mae": residual.abs().mean().item(), "mse": residual.square().mean().item()}


def train(train_data, val_data, optimizer, seed, plan, *, hidden=(32, 32, 32), loss_name="mse", activation="relu"):
    x, y = train_data
    xv, yv = val_data
    recipe = RECIPES[optimizer]
    steps, batch_size = plan["passos"], plan["lote"]
    torch.manual_seed(seed)
    target_mean = float(y.double().mean())
    model = MLP(x.shape[1], hidden, activation)
    objectives = {
        "mse": lambda pred, target: (pred - target).square().mean(),
        "huber": nn.HuberLoss(delta=1.0),
        "mae": nn.L1Loss(),
    }
    objective = objectives[loss_name]
    optimizers, base_lrs = make_optimizers(model, optimizer, recipe["lr"], recipe["aux_lr"])
    groups = {"global": list(model.parameters())}
    groups.update({f"hidden{i + 1}": list(layer.parameters()) for i, layer in enumerate(model.hidden)})
    groups["head"] = list(model.head.parameters())

    generator = torch.Generator().manual_seed(seed + 10000)
    count = math.ceil(steps * batch_size / len(x))
    order = torch.cat([torch.randperm(len(x), generator=generator) for _ in range(count)])[:steps * batch_size]
    rows = []
    status, completed = "complete", 0
    started = time.perf_counter()
    for step in range(1, steps + 1):
        factor = rate_factor(step, steps, recipe["schedule"])
        used_lrs = [base * factor for base in base_lrs]
        for opt, used_lr in zip(optimizers, used_lrs):
            for group in opt.param_groups:
                group["lr"] = used_lr
            opt.zero_grad(set_to_none=True)
        indices = order[(step - 1) * batch_size:step * batch_size]
        loss = objective(model(x[indices]), y[indices] - target_mean)
        if not torch.isfinite(loss):
            status = f"non-finite loss at step {step}"
            break
        loss.backward()
        if not all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters()):
            status = f"non-finite gradient at step {step}"
            break

        logging = step == 1 or step % plan["log_cada"] == 0 or step == steps
        before = ({id(p): p.detach().clone() for p in model.parameters()} if logging else None)
        loss_column = "train_batch_mse" if loss_name == "mse" else "train_batch_loss"
        record = {"step": step, loss_column: loss.item(), "lr": used_lrs[0],
                  "lr_aux": used_lrs[-1], "lr_factor": factor}
        if logging:
            for name, params in groups.items():
                record[f"grad_{name}"] = norm([p.grad for p in params if p.grad is not None])
                record[f"theta_{name}"] = norm(params)

        torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP_NORM)
        for opt in optimizers:
            opt.step()
        if not all(torch.isfinite(p).all() for p in model.parameters()):
            status = f"non-finite parameter at step {step}"
            break
        completed = step
        if logging:
            with torch.no_grad():
                for name, params in groups.items():
                    delta = norm([p - before[id(p)] for p in params])
                    record[f"update_{name}"] = delta
                    record[f"rho_{name}"] = delta / max(record[f"theta_{name}"], 1e-12)
                metrics = evaluate(model, xv, yv, target_mean)
                record["val_mse"] = metrics["mse"]
                record["val_mae"] = metrics["mae"]
            rows.append(record)

    valid = completed == steps
    summary = {
        "otimizador": optimizer,
        **recipe,
        "semente": seed,
        "passos_previstos": steps,
        "passos_concluidos": completed,
        "lote": batch_size,
        "entradas": x.shape[1],
        "parametros": sum(param.numel() for param in model.parameters()),
        "media_treino": target_mean,
        "mae_validacao": rows[-1]["val_mae"] if valid else None,
        "mse_validacao": rows[-1]["val_mse"] if valid else None,
        "situacao": status,
        "tempo_segundos": time.perf_counter() - started,
    }
    return model, summary, rows
