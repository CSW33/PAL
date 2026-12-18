# PAL

**Profile, Adapt, Lock: Row-Sparse Fine-Tuning for Continual and Test-Time Adaptation**

PAL updates a small set of rows in a model's existing gated FFNs. It profiles the skills you want to retain, selects rows active on new examples, and locks learned rows against later writes. Inference uses the original model architecture.

![PAL profiles background activations, updates selected FFN rows and locks them at task boundaries or after inactivity.](assets/overview.png)

## Quick start

The [CPU example](examples/quickstart.py) adapts a tiny, randomly initialized Llama to two synthetic domains and checks that the second domain leaves the first domain's locked weights unchanged. It needs Python 3.10+ and downloads no checkpoints.

```bash
git clone https://github.com/CSW33/PAL.git
cd PAL
python -m pip install '.[example]'
python examples/quickstart.py
```

## Use your own model

Install just the PyTorch implementation with `python -m pip install .`. Start with a causal LM that returns `.loss` and has separate `gate_proj`, `up_proj` and `down_proj` layers. Set its device and floating-point dtype first.

```python
from pal import PAL, profile

# Each bucket is an iterable of tokenized batches.
background = profile(model, {"prose": prose_batches, "code": code_batches})
adapter = PAL(model, background, mode="domain", lr=3e-5)

for domain in domains:
    for batch in domain:
        loss = adapter.step(batch)
    adapter.finish()
```

Pass dictionaries with `input_ids` and an optional `attention_mask`. For adaptation, include unshifted `labels` with prompt and padding tokens set to `-100`. During profiling, labels select which tokens to measure. Omit them to measure all unpadded tokens.

By default PAL considers the last quarter of decoder layers and selects 5% of rows per layer. Keep the same adapter across the stream. It sets the model to evaluation mode, freezes other parameters and updates the weights in place. You can save the model directly for inference.

| Mode | When to call `finish()` | How rows are protected |
| --- | --- | --- |
| `domain` | After each domain | Two steps explore candidates. Later steps refine a fixed core. Domain locks are permanent. |
| `batch` | After each batch of repeated updates | One step selects a core by gradient energy. Repeat `step(batch)` to refine it before locking. |
| `online` | Never | Each step reselects rows. High-energy rows lock after a period of inactivity. |

The last two modes can release low-priority locks as capacity fills. The reference implementation uses dense FFN gradients and stores Adam state only for active rows.

**U-Probe** is planned for release on Hugging Face. Until then, use your own calibration batches.

[MIT License](LICENSE)
