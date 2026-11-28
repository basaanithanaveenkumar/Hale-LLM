"""Generation for Ouro: token by token, each token leaving the loop at its own exit step (Q-exit or fixed)."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from loguru import logger

from hale_llm.dataloader.padding import attention_mask_for
from hale_llm.models.models_looped_ouro.variants import ALL_VARIANTS
from hale_llm.registry import register_sampler


@torch.no_grad()
def sample_ouro(
    model,
    tokenizer,
    prompt_ids: torch.Tensor,
    max_new_tokens: int,
    temperature: float = 1.0,
    return_history: bool = False,
    **_,
):
    """Sample one token at a time and stop once every sequence has produced EOS.

    The same loop as the plain autoregressive sampler, but the next-token logits come from
    :meth:`OuroBackbone.next_token_logits`, which stops looping as soon as the new token's exit CDF reaches ``q``
    (or at the fixed step), so easy tokens really cost fewer steps. There is no KV cache: the official code keeps one
    cache per (step, layer), and the paper reuses only the last step's cache while decoding (Sec. 5.4.2); this repo's
    attention has no cache at all, so the prefix is recomputed, as for the other variants.
    """
    model.eval()
    x = prompt_ids
    pad_id = tokenizer.pad_token_id
    stop_id = tokenizer.eos_token_id
    finished = torch.zeros(x.size(0), dtype=torch.bool, device=x.device)
    history = [(0.0, x.clone())] if return_history else None
    steps_used = []
    for step in range(max_new_tokens):
        # 1. Keep only the newest tokens when the text outgrows the context window.
        if x.size(1) > model.backbone.max_length:
            x = x[:, -model.backbone.max_length :]
        # 2. The new token's logits, from the step it exits at.
        logits, exited_at = model.next_token_logits({"input_ids": x, "attention_mask": attention_mask_for(x, pad_id)})
        steps_used.append(exited_at.float().mean())
        nxt = torch.multinomial(F.softmax(logits / max(temperature, 1e-5), dim=-1), 1)  # [B, 1]
        if stop_id is not None:
            # A row that already ended keeps emitting EOS, so the batch stays rectangular.
            nxt[finished] = stop_id
            finished |= nxt.squeeze(1) == stop_id
        x = torch.cat([x, nxt], dim=1)
        if return_history:
            history.append(((step + 1) / max_new_tokens, x.clone()))
        if stop_id is not None and bool(finished.all()):
            break
    if steps_used:
        logger.debug("Ouro generation: mean exit step {:.2f} of {}", float(torch.stack(steps_used).mean()), model.backbone.max_steps)
    return (x, history) if return_history else x


for _name in ALL_VARIANTS:
    register_sampler(_name)(sample_ouro)
