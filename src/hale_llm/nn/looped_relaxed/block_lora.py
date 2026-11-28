"""The LoRA modules of one shared transformer block: one :class:`LoRADelta` per target matrix, hooked onto the block."""

from __future__ import annotations

from functools import partial

from torch import nn

from hale_llm.nn.blocks.feed_forward import FeedForward
from hale_llm.nn.blocks.transformer_block import TransformerBlock
from hale_llm.nn.looped_relaxed.lora_delta import LoRADelta
from hale_llm.nn.moe import DeepseekMoE

ATTENTION_TARGETS = ("query", "key", "value", "output")
_HEAD_PROJECTIONS = {"query": "query_proj", "key": "key_proj", "value": "value_proj"}


class BlockLoRA(nn.Module):
    """Attaches the per-loop LoRA deltas to the linear layers of one shared :class:`TransformerBlock`.

    The paper adds LoRA to "all of the shared, linear weight matrices" (Sec. 2.3); its rank study (Table G.1) names them
    Q, KV, Out and FFN, and the official code targets ``q/k/v/o_proj`` and ``gate/up/down_proj``. Here:

    * ``query`` / ``key`` / ``value``: our attention keeps one ``Linear(d_model, head_size)`` per head. The delta is one
      full-width ``[d_model, d_model]`` LoRA (as on a fused ``q_proj``); head ``h`` adds rows ``h*H .. (h+1)*H`` of it.
      This equals LoRA on the concatenated matrix, not a separate LoRA per head.
    * ``output``: the attention output projection.
    * ``ffn`` with a dense MLP: ``up``, ``down`` and ``gate`` (gated activations only).
    * ``ffn`` with a mixture of experts: ``w1``, ``w2``, ``w3`` of every expert (``moe_experts="all"``) or of the shared
      expert(s) only (``"shared"``). The router is never relaxed. Neither choice is in the paper (it has no MoE);
      ``"all"`` is the default because the paper relaxes every shared linear matrix and finds the FFN rank matters most
      (Table G.1), and in an MoE most of the FFN lives in the routed experts.

    The block is not modified: every delta is added by a forward hook on its layer. :meth:`set_loop` picks the LoRA
    pair (one per loop) that the next forward of the block uses.
    """

    def __init__(
        self,
        block: TransformerBlock,
        rank: int,
        n_loops: int,
        targets: list[str] | tuple[str, ...],
        alpha: float | None = None,
        dropout: float = 0.0,
        moe_experts: str = "all",
    ) -> None:
        super().__init__()
        if moe_experts not in ("all", "shared"):
            raise ValueError(f"moe_experts={moe_experts!r} must be 'all' or 'shared'")
        # 1. For every LoRA key, the block's linear layers whose weights, stacked by rows, form the relaxed matrix.
        self.targets = self._find_targets(block, targets, moe_experts)
        # 2. One delta per key, sized for the stacked matrix.
        self.deltas = nn.ModuleDict()
        for key, names in self.targets.items():
            layers = [block.get_submodule(name) for name in names]
            out_features = sum(layer.out_features for layer in layers)
            self.deltas[key] = LoRADelta(layers[0].in_features, out_features, rank, n_loops, alpha, dropout)
        # 3. The hooks: each layer adds its rows of the delta to its own output. They live as long as the block does
        #    (a bound method plus a partial, so a deepcopy of the model re-binds them to the copied deltas).
        for key, names in self.targets.items():
            start = 0
            for name in names:
                layer = block.get_submodule(name)
                rows = slice(start, start + layer.out_features) if len(names) > 1 else None
                layer.register_forward_hook(partial(self.deltas[key].hook, rows=rows))
                start += layer.out_features

    @staticmethod
    def _find_targets(block: TransformerBlock, targets, moe_experts: str) -> dict[str, list[str]]:
        """``{lora key: [linear layer names inside the block]}`` for the requested targets."""
        found: dict[str, list[str]] = {}
        n_heads = len(block.attn.heads)
        for target in targets:
            if target in _HEAD_PROJECTIONS:
                found[target] = [f"attn.heads.{h}.{_HEAD_PROJECTIONS[target]}" for h in range(n_heads)]
            elif target == "output":
                found["output"] = ["attn.proj"]
            elif target == "ffn":
                found.update(BlockLoRA._ffn_targets(block.ffn, moe_experts))
            else:
                raise ValueError(f"unknown LoRA target {target!r}; use {(*ATTENTION_TARGETS, 'ffn')}")
        return found

    @staticmethod
    def _ffn_targets(ffn: nn.Module, moe_experts: str) -> dict[str, list[str]]:
        if isinstance(ffn, FeedForward):
            names = ["up", "down"] + (["gate"] if ffn.gate is not None else [])
            return {f"ffn_{name}": [f"ffn.{name}"] for name in names}
        if isinstance(ffn, DeepseekMoE):
            groups = ["shared_experts"] + (["routed_experts"] if moe_experts == "all" else [])
            found = {}
            for group in groups:
                for index, expert in enumerate(getattr(ffn, group)):
                    for matrix in ("w1", "w2", "w3"):
                        if getattr(expert, matrix) is not None:
                            found[f"{group}_{index}_{matrix}"] = [f"ffn.{group}.{index}.{matrix}"]
            return found
        raise TypeError(f"cannot relax a feed-forward network of type {type(ffn).__name__}")

    def set_loop(self, loop: int) -> None:
        """Use LoRA pair ``loop`` (0-based repetition of this block) in the next forward pass."""
        for delta in self.deltas.values():
            delta.active_loop = loop
