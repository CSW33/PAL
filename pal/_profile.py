"""Measure post-gating activations on the text token grid."""

from contextlib import ExitStack, contextmanager
from math import ceil

import torch
from torch import nn


def decoder(model):
    """Find the text stack, including inside a vision-language model."""
    config = getattr(model.config, "text_config", None) or model.config
    names = ("gate_proj", "up_proj", "down_proj")
    stacks = [
        stack for stack in model.modules()
        if isinstance(stack, nn.ModuleList) and len(stack) == config.num_hidden_layers
        and all(hasattr(getattr(block, "mlp", None), name)
                for block in stack for name in names)
    ]
    if len(stacks) != 1 or not stacks[0]:
        raise ValueError(f"Expected one gated text decoder, found {len(stacks)}")
    return [block.mlp for block in stacks[0]]


def projections(mlp):
    weights = (mlp.gate_proj.weight, mlp.up_proj.weight, mlp.down_proj.weight)
    gate, up, down = weights
    if gate.ndim != 2 or gate.shape != up.shape or gate.shape != down.T.shape:
        raise ValueError("Incompatible gate, up and down projection shapes")
    if any(w.is_meta or not w.is_floating_point() or w.device != gate.device for w in weights):
        raise ValueError("Each FFN needs floating-point weights on one device")
    return weights


def prepare(batch, *, training=False):
    """Build consistent model inputs and probe masks without changing the caller's data."""
    ids = batch["input_ids"]
    if ids.ndim != 2:
        raise ValueError("Expected input_ids shaped [batch, tokens]")
    valid = batch.get("attention_mask")
    valid = torch.ones_like(ids, dtype=torch.bool) if valid is None else valid.bool()
    labels = batch.get("labels")
    if valid.shape != ids.shape or (labels is not None and labels.shape != ids.shape):
        raise ValueError("Masks and labels must match input_ids")
    if not training:
        mask = valid if labels is None else valid & labels.ne(-100)
        return {key: value for key, value in batch.items() if key != "labels"}, mask
    if labels is None or ids.shape[1] < 2:
        raise ValueError("Provide labels and at least two input tokens")
    # Both a target and the position predicting it must be real tokens.
    targets = labels.ne(-100) & valid
    targets[:, 0] = False
    targets[:, 1:] &= valid[:, :-1]
    if not targets.any():
        raise ValueError("No unmasked causal targets")
    mask = targets.clone()
    mask[:, :-1] |= targets[:, 1:]
    return {**batch, "labels": labels.masked_fill(~targets, -100)}, mask


@contextmanager
def observe(layers):
    """Yield a settable token mask and per-layer FP32 activation sums."""
    probe = Probe()
    with ExitStack() as stack:
        for index, mlp in layers.items():
            down = mlp.down_proj
            probe.sums[index] = down.weight.new_zeros(down.weight.shape[1], dtype=torch.float32)
            handle = down.register_forward_pre_hook(probe.hook(index))
            stack.callback(handle.remove)
        yield probe


class Probe:
    def __init__(self):
        self.sums = {}
        self.mask = None

    def hook(self, index):
        def record(module, args):
            hidden = args[0].detach()
            if self.mask.shape != hidden.shape[:-1]:
                raise ValueError("Token mask must match the text decoder grid")
            # Select before conversion so excluded image patches use no FP32 buffer.
            selected = hidden[self.mask.to(hidden.device)]
            self.sums[index].add_(selected.float().abs().sum(dim=0))
        return record


@torch.no_grad()
def profile(model, buckets, *, last_fraction=0.25):
    """Return a reusable CPU background keyed by zero-based decoder layer.

    Each named capability maps to an iterable of model input dictionaries.
    With labels, only positions other than -100 contribute. Without labels,
    all unpadded positions contribute. Calibration leaves the model in eval mode.
    """
    if not buckets or not 0 < last_fraction <= 1:
        raise ValueError("Provide capability buckets and last_fraction in (0, 1]")
    model.eval()
    blocks = decoder(model)
    first = len(blocks) - ceil(len(blocks) * last_fraction)
    layers = {i: blocks[i] for i in range(first, len(blocks))}
    for mlp in layers.values():
        projections(mlp)

    profiles = {i: [] for i in layers}
    for name, batches in buckets.items():
        with observe(layers) as probe:
            for batch in batches:
                inputs, probe.mask = prepare(batch)
                model(**inputs)
        for i, total in probe.sums.items():
            mean = total.mean()
            if not torch.isfinite(mean) or mean <= 0:
                raise ValueError(f"Invalid or empty profile in {name!r}, layer {i}")
            profiles[i].append(total / mean)
    # Normalize each capability separately. Do not rescale the L4 envelope.
    return {i: torch.stack(values).pow(4).mean(0).pow(0.25).cpu()
            for i, values in profiles.items()}
