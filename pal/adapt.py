"""In-place adaptation for models that return a scalar causal language modeling loss."""

from collections.abc import Mapping
from math import isfinite

import torch

from ._profile import decoder, observe, prepare, projections
from ._rows import RowState


class PAL:
    """Keep one instance across the stream to preserve locks and write history.

    The model stays in eval mode. Only the profiled FFN projections require
    gradients. Move the model to its final device and dtype before construction.
    """

    def __init__(
        self, model, background, *, lr, mode="domain", fraction=0.05,
        cooldown=4, lock_cap=64, threshold=4.0, core_cap=256, coverage=0.6,
    ):
        if mode not in {"domain", "batch", "online"}:
            raise ValueError("mode must be 'domain', 'batch' or 'online'")
        if not isfinite(lr) or lr <= 0 or not 0 < fraction <= 1:
            raise ValueError("Expected a positive finite lr and fraction in (0, 1]")
        if not all(isinstance(n, int) and n > 0 for n in (cooldown, lock_cap, core_cap)):
            raise ValueError("cooldown, lock_cap and core_cap must be positive integers")
        if not 0 < coverage <= 1 or not isfinite(threshold) or threshold < 0:
            raise ValueError("Expected coverage in (0, 1] and a nonnegative finite threshold")

        blocks = decoder(model)
        if not background or not set(background).issubset(range(len(blocks))):
            raise ValueError("Expected a profile keyed by decoder layer index")
        self.layers = {i: blocks[i] for i in sorted(background)}
        self.params = []
        self.states = {}
        for i, mlp in self.layers.items():
            gate, up, down = projections(mlp)
            bg = background[i].detach().to(device=gate.device, dtype=torch.float32)
            if bg.shape != (gate.shape[0],) or not torch.isfinite(bg).all() or (bg < 0).any():
                raise ValueError(f"Invalid background for layer {i}")
            self.params.extend((gate, up, down))
            self.states[i] = RowState(
                (gate, up, down.T), bg, mode=mode, fraction=fraction,
                cooldown=cooldown, lock_cap=lock_cap, threshold=threshold,
                core_cap=core_cap, coverage=coverage,
            )
        if len(set(self.params)) != len(self.params):
            raise ValueError("PAL requires separate FFN projection weights")
        self.model = model.eval().requires_grad_(False)
        for p in self.params:
            p.requires_grad_(True)
        self.lr = lr
        self.mode = mode

    def step(self, batch):
        """Take one sparse Adam step and return the pre-update loss.

        Pass one dictionary or a sequence of equally weighted microbatches.
        Labels use -100 for prompt and padding positions. The model handles
        the causal shift. No external optimizer or backward call is needed.
        """
        batches = [batch] if isinstance(batch, Mapping) else list(batch)
        if not batches:
            raise ValueError("An update requires at least one batch")
        if self.mode == "domain" and any(
            int((~s.locked).sum()) < s.k for s in self.states.values()
        ):
            raise ValueError("Too few unlocked rows for another domain")

        gradients = None
        losses = []
        with observe(self.layers) as probe:
            for sample in batches:
                inputs, probe.mask = prepare(sample, training=True)
                loss = self.model(**inputs).loss
                if loss.ndim != 0 or not torch.isfinite(loss):
                    raise ValueError("Expected a finite scalar loss")
                losses.append(loss.detach())
                grads = torch.autograd.grad(loss, self.params)
                if len(batches) == 1:
                    gradients = [g.float() for g in grads]
                elif gradients is None:
                    gradients = [g.float() / len(batches) for g in grads]
                else:
                    for total, g in zip(gradients, grads, strict=True):
                        total.add_(g.float(), alpha=1 / len(batches))
                del grads

        # Validate all layers before the first in-place write.
        norms = [torch.linalg.vector_norm(t).to(loss.device)
                 for t in (*gradients, *probe.sums.values())]
        if not torch.isfinite(torch.stack(norms)).all():
            raise FloatingPointError("Non-finite gradient or activity, update skipped")
        for j, (i, state) in enumerate(self.states.items()):
            gate, up, down = gradients[3 * j:3 * j + 3]
            state.step((gate, up, down.T), probe.sums[i], self.lr)
        return torch.stack(losses).mean().item()

    def finish(self):
        """Lock the current domain or batch core and free its Adam slots."""
        for state in self.states.values():
            state.finish()
