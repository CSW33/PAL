"""Row selection, sparse Adam and locking for a single gated FFN."""

import torch


class RowState:
    """Each index addresses a gate row, an up row and a down column together."""

    def __init__(
        self, rows, background, *, mode, fraction=0.05, cooldown=4, lock_cap=64,
        threshold=4.0, core_cap=256, coverage=0.6,
    ):
        self.rows = tuple(w.detach() for w in rows)
        self.background = background
        self.mode = mode
        width = background.numel()
        count = width * fraction
        self.k = max(1, int(count) if mode == "domain" else round(count))
        self.lock_limit = min(int(0.85 * width), width - self.k)
        self.cooldown = cooldown
        self.lock_cap = lock_cap
        self.threshold = threshold
        self.core_cap = core_cap
        self.coverage = coverage

        self.history = torch.zeros_like(background)
        self.energy = torch.zeros_like(background)
        self.priority = torch.zeros_like(background)
        self.idle = torch.zeros_like(background, dtype=torch.long)
        self.locked = torch.zeros_like(background, dtype=torch.bool)
        self.scale = None
        self.core = None
        self._initial = None

        # Map FFN indices to compact Adam slots. An untouched row has no slot.
        self.mapping = torch.full_like(background, -1, dtype=torch.long)
        self.states = None

    def _adam(self, ids, g, lr):
        new = ids[self.mapping[ids] < 0]
        if len(new):
            start = 0 if self.states is None else len(self.states[0])
            self.mapping[new] = torch.arange(start, start + len(new), device=ids.device)
            w = torch.stack([row[new].float() for row in self.rows], dim=1)
            extra = (w, torch.zeros_like(w), torch.zeros_like(w), w.new_zeros(len(w)))
            if self.states is None:
                self.states = extra
            else:
                self.states = tuple(torch.cat((a, b)) for a, b in zip(self.states, extra))

        slots = self.mapping[ids]
        master, m, v, steps = self.states
        steps[slots] += 1
        m[slots] = m[slots] * 0.9 + g * 0.1
        v[slots] = v[slots] * 0.999 + g.square() * 0.001
        t = steps[slots, None, None]
        mean = m[slots] / (1 - 0.9 ** t)
        variance = v[slots] / (1 - 0.999 ** t)
        value = master[slots] - lr * mean / (variance.sqrt() + 1e-8)
        master[slots] = value
        for i, row in enumerate(self.rows):
            row.index_copy_(0, ids, value[:, i].to(row.dtype))

    def _retain(self, ids):
        """Restore rejected scout rows and keep only the requested Adam slots."""
        if self._initial is not None:
            rejected = self.mapping >= 0
            rejected[ids] = False
            dropped = rejected.nonzero().flatten()
            slots = self.mapping[dropped]
            for row, initial in zip(self.rows, self._initial):
                row.index_copy_(0, dropped, initial[slots])
            self._initial = None
        slots = self.mapping[ids]
        self.states = tuple(s[slots] for s in self.states) if len(ids) else None
        self.mapping.fill_(-1)
        self.mapping[ids] = torch.arange(len(ids), device=ids.device)

    def _domain_core(self, ids):
        # Rank the union before allocating slots for the second scout.
        touched = self.mapping >= 0
        touched[ids] = True
        chosen = self.energy.masked_fill(~touched, -torch.inf).topk(self.k).indices
        existing = self.mapping[chosen] >= 0
        old, new = chosen[existing], chosen[~existing]
        self._retain(old)
        self.core = torch.cat((old, new))

        # Only rows selected on the second scout receive its gradient.
        positions = torch.full_like(self.mapping, -1)
        positions[ids] = torch.arange(len(ids), device=ids.device)
        indices = positions[self.core]
        return indices[indices >= 0]

    def _batch_core(self):
        touched = (self.mapping >= 0).nonzero().flatten()
        energy, order = self.energy[touched].sort(descending=True)
        target = self.coverage * energy.sum()
        n = int(torch.searchsorted(energy.cumsum(0), target)) + 1
        n = min(n, self.core_cap, int((energy > 0).sum()))
        self.core = touched[order[:n]]
        self._retain(self.core)

    def _lock(self, ids):
        """Recycle low-priority locks without changing the corresponding weights."""
        self.locked[ids] = True
        self.priority[ids] = self.energy[ids]
        self.energy[ids] = 0
        excess = int(self.locked.sum()) - self.lock_limit
        if excess > 0:
            priority = self.priority.masked_fill(~self.locked, torch.inf)
            release = priority.topk(excess, largest=False).indices
            self.locked[release] = False
            self.priority[release] = 0

    def _lock_idle(self, ids):
        self.priority.mul_(0.995)
        self.idle.add_(1)
        self.idle[ids] = 0
        eligible = (self.idle == self.cooldown) & (self.energy >= self.threshold)
        candidates = (eligible & ~self.locked).nonzero().flatten()
        if len(candidates):
            count = min(len(candidates), self.lock_cap)
            top = self.energy[candidates].topk(count).indices
            self._lock(candidates[top])
            active = self.mapping >= 0
            if (active & self.locked).any():
                self._retain((active & ~self.locked).nonzero().flatten())

    @torch.no_grad()
    def step(self, grads, activity, lr):
        """Apply one update. Gradients follow the same row layout as the weights."""
        ids = self.core
        if ids is None:
            if self.mode == "domain" and int((~self.locked).sum()) < self.k:
                raise ValueError("Too few unlocked rows for another domain")
            score = activity / (0.05 + self.background + self.history)
            ids = score.masked_fill(self.locked, -torch.inf).topk(self.k).indices
        if not len(ids):
            return ids

        # The first update sets a fixed scale using every row in the layer.
        if self.scale is None:
            total = sum(p.float().square().sum() for p in grads)
            self.scale = (total / self.background.numel()).clamp_min(1e-30)
        g = torch.stack([p[ids].float() for p in grads], dim=1)
        energy = g.square().sum((1, 2)) / self.scale
        self.history.mul_(0.9995).index_add_(0, ids, energy)
        self.energy.index_add_(0, ids, energy)

        if self.mode != "online" and self.core is None:
            if self._initial is not None:
                keep = self._domain_core(ids)
                if len(keep):
                    self._adam(ids[keep], g[keep], lr)
                return ids
            self._initial = tuple(row[ids] for row in self.rows)

        self._adam(ids, g, lr)
        if self.mode == "batch" and self.core is None:
            self._batch_core()
        elif self.mode == "online":
            self._lock_idle(ids)
        return ids

    @torch.no_grad()
    def finish(self):
        """Commit a domain or batch, retaining write history across boundaries."""
        if self.mode == "online":
            raise ValueError("Online locking has no segment boundaries")
        if self.core is None and self._initial is None:
            return
        if self.mode == "domain":
            # A single-step domain keeps its first scout.
            if self.core is None:
                self.locked.logical_or_(self.mapping >= 0)
            else:
                self.locked[self.core] = True
        else:
            self.priority.mul_(0.995)
            self._lock(self.core)
        self.energy.zero_()
        self.mapping.fill_(-1)
        self.core = self._initial = self.states = None
