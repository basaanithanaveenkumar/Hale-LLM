"""Turn a trained full-size model into a Relaxed Recursive Transformer: shared-weight init plus SVD-initialised LoRA."""

from __future__ import annotations

from pathlib import Path

import torch
from loguru import logger
from torch import nn

INIT_STRATEGIES = ("average", "stepwise", "lower")


class SvdLoRAInitializer:
    """Initialise a :class:`RelaxedRecursiveBackbone` from the state dict of a plain ``K * B``-layer backbone.

    Bae et al. (arXiv 2410.20672) Sec. 2.2-2.3 and Appendix C; index rules from the official code
    (``mixture_of_recursions/model/sharing_strategy/llama.py`` and ``model/relaxation/lora/svd_init.py``):

    1. Shared block ``i`` runs at the depths ``D_i`` (:meth:`SharingSchedule.depths_of_block`). Its weights become
       * ``average``  the mean of the full model's layers ``D_i`` (the paper's best init for relaxed models),
       * ``stepwise`` layer ``round(linspace(0, L-1, K))[i]`` (keeps the first and last layer),
       * ``lower``    layer ``i``.
       Every parameter of the block is set this way (attention, norms, feed-forward / experts, router, biases).
    2. The LoRA pair used at depth ``l`` starts from the truncated SVD of the residual (Eq. 4-5)::

           U, S, V^T = SVD(W_l - W'_i),   B = U_r S_r,   A = V_r^T      so   W'_i + B A ~ W_l

       The official code assigns ``B = U_r S_r`` and ignores the peft scale ``alpha / r``; here ``B`` is divided by the
       scale so that ``W' + scale * B A`` reproduces Eq. 5 for any alpha (identical to the code when alpha = r, our
       default). When the residual is exactly zero (the selected layer itself, e.g. stepwise), the pair keeps the
       standard init (A Gaussian, B zero), as Appendix C says.
    3. Token embedding, positions, final norm and output head are copied.

    The conversion is meaningful for dense (``mlp``) checkpoints, as in the paper. For an MoE checkpoint it is only a
    heuristic: expert ``e`` of layer ``i`` is not aligned with expert ``e`` of layer ``j`` (experts are permutable), so
    averaging them, or taking their residual, pairs up unrelated experts.

    LoRA has no bias (peft ``bias="none"``), so the residual of the biases (our dense FFN and attention output have
    biases; Gemma has none) is not recovered: the shared bias is the average / selection.
    """

    def __init__(self, strategy: str = "average") -> None:
        if strategy not in INIT_STRATEGIES:
            raise ValueError(f"strategy={strategy!r} must be one of {INIT_STRATEGIES}")
        self.strategy = strategy

    @staticmethod
    def load_state_dict(path: str | Path) -> dict[str, torch.Tensor]:
        """The backbone weights of a checkpoint written by the trainer (``model_state_dict``) or a bare state dict.

        Keys come back relative to the backbone (``layers.3.attn.proj.weight``).
        """
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(f"relaxed_init_from_checkpoint: no file at {path}")
        # weights_only=False: the trainer's checkpoints also store the config and optimizer state (a trusted local file).
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        state = checkpoint.get("model_state_dict", checkpoint) if isinstance(checkpoint, dict) else None
        if not isinstance(state, dict):
            raise ValueError(f"{path} holds no state dict (expected a dict or a 'model_state_dict' entry)")
        prefix = "backbone."
        return {key[len(prefix):] if key.startswith(prefix) else key: value for key, value in state.items()}

    @torch.no_grad()
    def initialize(self, backbone: nn.Module, full_state: dict[str, torch.Tensor]) -> None:
        """Overwrite ``backbone``'s weights in place from ``full_state`` (keys relative to a ``TransformerBackbone``)."""
        schedule = backbone.schedule
        full_depth = self._count_layers(full_state)
        if full_depth != schedule.depth:
            raise ValueError(
                f"the checkpoint has {full_depth} layers, the relaxed model needs n_layers x relaxed_num_loops = "
                f"{schedule.n_shared} x {schedule.n_loops} = {schedule.depth}"
            )
        # 1. Everything outside the blocks: embedding, positions, final norm, head. With tied embeddings the head IS the
        #    embedding, so only token_emb is copied (explicitly, so the result does not depend on the key order); an
        #    untied checkpoint's own lm_head is then dropped, with a warning.
        tied = backbone.lm_head.weight is backbone.token_emb.weight
        own = backbone.state_dict()
        for key, target in own.items():
            if key.startswith(("layers.", "lora.")) or (tied and key == "lm_head.weight"):
                continue
            self._copy(target, full_state, key)
        head = full_state.get("lm_head.weight")
        if tied and head is not None and not torch.equal(head, full_state["token_emb.weight"]):
            logger.warning("the checkpoint has an untied lm_head; the tied relaxed model keeps its token_emb as the head")
        # 2. The shared blocks.
        sources = self._stepwise_sources(schedule) if self.strategy == "stepwise" else None
        for index, block in enumerate(backbone.layers):
            depths = schedule.depths_of_block(index)
            for name, target in block.state_dict().items():
                if self.strategy == "average":
                    value = torch.stack([self._get(full_state, f"layers.{d}.{name}", target) for d in depths]).mean(0)
                else:
                    source = sources[index] if sources is not None else index
                    value = self._get(full_state, f"layers.{source}.{name}", target)
                target.copy_(value.to(target.dtype))
        # 3. The LoRA pairs, from the SVD of what the shared weights miss at each depth.
        if backbone.lora is not None:
            for index, (block, block_lora) in enumerate(zip(backbone.layers, backbone.lora)):
                self._init_block_lora(block, block_lora, schedule.depths_of_block(index), full_state)
        logger.info(
            "relaxed model initialised from a {}-layer checkpoint ({} shared blocks, {} init, SVD LoRA)",
            full_depth, schedule.n_shared, self.strategy,
        )

    def _init_block_lora(self, block: nn.Module, block_lora: nn.Module, depths: list[int], full_state) -> None:
        for key, names in block_lora.targets.items():
            delta = block_lora.deltas[key]
            # The relaxed matrix: the listed layers' weights stacked by rows (all heads of a projection at once).
            shared = torch.cat([block.get_submodule(name).weight for name in names]).float()  # [out, in]
            for loop, depth in enumerate(depths):
                full = torch.cat([self._get(full_state, f"layers.{depth}.{name}.weight", block.get_submodule(name).weight)
                                  for name in names]).float()  # [out, in]
                residual = full - shared
                if not bool(residual.any()):
                    continue  # this depth IS the shared weight: keep the standard zero-delta init (Appendix C)
                u, s, vh = torch.linalg.svd(residual, full_matrices=False)  # u [out, m], s [m], vh [m, in]
                r = delta.rank
                delta.lora_b[loop].copy_((u[:, :r] * s[:r]) / delta.scale)  # B = U_r S_r (over the LoRA scale)
                delta.lora_a[loop].copy_(vh[:r])  # A = V_r^T

    @staticmethod
    def _stepwise_sources(schedule) -> list[int]:
        """``round(linspace(0, L - 1, K))``: evenly spaced layers, the first and the last included."""
        steps = torch.linspace(0, schedule.depth - 1, schedule.n_shared)
        return [int(round(float(step))) for step in steps]

    @staticmethod
    def _count_layers(full_state) -> int:
        indices = {int(key.split(".")[1]) for key in full_state if key.startswith("layers.")}
        if not indices:
            raise ValueError("the checkpoint has no 'layers.N' weights: is it a plain transformer backbone?")
        return max(indices) + 1

    @staticmethod
    def _get(full_state, key: str, like: torch.Tensor) -> torch.Tensor:
        if key not in full_state:
            raise KeyError(f"the checkpoint has no {key!r}: it must have the same block layout (ffn_type, experts)")
        value = full_state[key]
        if value.shape != like.shape:
            raise ValueError(f"{key}: checkpoint shape {tuple(value.shape)} != model shape {tuple(like.shape)}")
        return value.to(like.device)

    @classmethod
    def _copy(cls, target: torch.Tensor, full_state, key: str) -> None:
        target.copy_(cls._get(full_state, key, target).to(target.dtype))
