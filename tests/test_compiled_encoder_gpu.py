"""The compiled bf16 encoder forward stays correct under torch 2.11's Inductor.

Inductor's loop reordering after fusion reads stale memory in stacked transformer training graphs,
turning the encoder's bf16 output into garbage rows on some steps. The module compiles with that
pass disabled; this test fails if the option is dropped.
"""

from functools import partial

import pytest
import torch

from synth_setter.model import VSTFlowMatchingModule
from synth_setter.params import SURGE_SIMPLE_PARAM_SPEC

pytestmark = [
    pytest.mark.slow,
    pytest.mark.gpu,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU"),
]


class _TransformerStack(torch.nn.Module):
    """Pre-norm transformer layers applied in a Python loop, as the AST encoder runs them.

    A user-defined forward matters: ``Module.compile`` leaves a bare ``nn.Sequential`` of
    built-in layers uncompiled, so the stack must be a module Dynamo traces into.
    """

    def __init__(self, num_layers: int) -> None:
        """Build ``num_layers`` AST-width pre-norm encoder layers.

        :param num_layers: Number of stacked layers.
        """
        super().__init__()
        self.layers = torch.nn.ModuleList(
            torch.nn.TransformerEncoderLayer(
                512, 8, 512, 0.0, "gelu", batch_first=True, norm_first=True
            )
            for _ in range(num_layers)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply every layer in order.

        :param x: Token states shaped ``(batch, tokens, 512)``.
        :returns: Token states after the stack.
        """
        for layer in self.layers:
            x = layer(x)
        return x


def _fill_free_cuda_memory(value: float) -> None:
    """Overwrite the allocator's cached free blocks so stale reads become visible.

    :param value: Constant written into every free cached byte.
    """
    free_floats = (torch.cuda.memory_reserved() - torch.cuda.memory_allocated()) // 4
    if free_floats > 0:
        filler = torch.full((free_floats,), value, device="cuda")
        del filler


def test_compiled_encoder_training_output_ignores_stale_cuda_memory() -> None:
    torch.manual_seed(0)
    # Four stacked layers at the AST's width and token count is the smallest shape that
    # reliably exposed the stale-memory read in the fused training graph.
    module = (
        VSTFlowMatchingModule(
            encoder=_TransformerStack(num_layers=4),
            vector_field=torch.nn.Linear(1, 1),
            optimizer=partial(torch.optim.Adam, lr=1e-3),  # pyright: ignore[reportArgumentType]
            scheduler=None,  # pyright: ignore[reportArgumentType]
            compile=True,
            num_params=SURGE_SIMPLE_PARAM_SPEC.encoded_width,
            validation_sketch_cfg_strength=4.0,
            test_sketch_cfg_strength=4.0,
        )
        .cuda()
        .train()
    )
    inputs = torch.randn(128, 488, 512, device="cuda")
    with torch.autocast("cuda", dtype=torch.bfloat16), torch.no_grad():
        eager = module.encoder(inputs).float()
    module.setup("fit")

    deviations = []
    for _ in range(4):
        _fill_free_cuda_memory(1e4)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            compiled = module.encoder(inputs)
            compiled.float().square().mean().backward()
        deviations.append(float((compiled.detach().float() - eager).abs().max()))
        module.encoder.zero_grad(set_to_none=True)

    assert max(deviations) < 1.0, deviations
