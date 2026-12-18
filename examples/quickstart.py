"""Run two domains on a tiny random Llama without downloading any weights."""

import torch
from transformers import LlamaConfig, LlamaForCausalLM

from pal import PAL, profile


def batch(start):
    ids = torch.arange(start, start + 12).unsqueeze(0)
    labels = ids.clone()
    labels[:, :6] = -100  # Only the answer contributes to the loss.
    return {"input_ids": ids, "labels": labels}


def main():
    torch.manual_seed(0)
    torch.set_num_threads(1)
    model = LlamaForCausalLM(LlamaConfig(
        vocab_size=128, hidden_size=32, intermediate_size=160,
        num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2,
        use_cache=False,
    ))
    background = profile(model, {"prose": [batch(2)], "code": [batch(20)]})
    adapter = PAL(model, background, lr=1e-3, mode="domain")
    state = adapter.states[3]  # The last of the four decoder layers.

    for domain, start in enumerate((40, 80), 1):
        previous = state.locked.clone()
        protected = [w[previous].clone() for w in state.rows]
        for step in range(4):
            loss = adapter.step(batch(start + step))
            print(f"Domain {domain}, step {step + 1}, loss {loss:.4f}")
        adapter.finish()

        for weight, before in zip(state.rows, protected, strict=True):
            assert torch.equal(weight[previous], before)
        assert state.locked.sum() == domain * state.k
        print(f"Locked rows after domain {domain}: {int(state.locked.sum())}")


if __name__ == "__main__":
    main()
