"""Float8 training (line 6): which layers convert, and a converted layer against bf16 on the same weights."""

import copy
import os

import pytest
import torch
import torch.nn as nn
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
from omegaconf import OmegaConf

import resolver  # noqa: F401
from main import convert_to_float8
from src.core.model import Linear, llm_random_weight_init

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(
        not torch.cuda.is_available() or torch.cuda.get_device_capability() < (8, 9),
        reason="float8 needs an Ada or Hopper GPU",
    ),
]


def _float8(recipe, head=False):
    return OmegaConf.create(
        {"recipe": recipe, "fsdp_float8_all_gather": False, "head": head}
    )


def _sqnr(ref, x):
    """Signal-to-quantization-noise ratio in dB, as torchao's tests measure float8 error."""
    return (20 * torch.log10(ref.norm() / (ref - x).norm())).item()


@pytest.mark.parametrize("head", [False, True])
def test_converts_hidden_projections_and_optionally_head(head):
    with initialize_config_dir(
        version_base=None,
        config_dir=os.path.join(REPO_ROOT, "configs", "_model", "h_balanced"),
    ):
        cfg = compose(
            config_name="h4",
            overrides=[
                "common.sequence_length=64",
                "common.attention.output_gate=true",
            ],
        )
    model = instantiate(cfg.model, _convert_="all").cuda()
    convert_to_float8(_float8("tensorwise", head), model)
    converted = {
        name for name, m in model.named_modules() if type(m).__name__ == "Float8Linear"
    }
    per_block = {
        "attention_layer.layer." + p
        for p in ("q_proj", "k_proj", "v_proj", "o_proj", "g_proj")
    } | {"ff_layer.layer." + p for p in ("ff_pre_act", "ff_post_act", "gate")}
    expected = {f"encoder.blocks.{i}.{p}" for i in range(4) for p in per_block}
    assert converted == expected | ({"head.linear"} if head else set())


@pytest.mark.parametrize("recipe", ["tensorwise", "rowwise"])
def test_forward_backward_match_bf16(recipe):
    """h12's FFN up-projection, 4 x 1024 tokens; e4m3 forward, e5m2 (tensorwise) gradients."""
    torch.manual_seed(0)
    init = lambda fan_in: llm_random_weight_init(fan_in, scale=1)
    ref = Linear(768, 2304, partial_init_fn=init).cuda().bfloat16()
    # convert_to_float8 converts layers under encoder.blocks only
    blocks = nn.ModuleList([copy.deepcopy(ref)])
    model = nn.ModuleDict({"encoder": nn.ModuleDict({"blocks": blocks})})
    convert_to_float8(_float8(recipe), model)
    fp8 = model.encoder.blocks[0]
    assert type(fp8).__name__ == "Float8Linear"

    x = torch.randn(4, 1024, 768, device="cuda", dtype=torch.bfloat16)
    grad_out = torch.randn(4, 1024, 2304, device="cuda", dtype=torch.bfloat16)
    x_ref, x_fp8 = x.clone().requires_grad_(), x.clone().requires_grad_()
    out_ref, out_fp8 = ref(x_ref), fp8(x_fp8)
    out_ref.backward(grad_out)
    out_fp8.backward(grad_out)

    assert _sqnr(out_ref, out_fp8) > 25
    assert _sqnr(x_ref.grad, x_fp8.grad) > 20
    assert _sqnr(ref.weight.grad, fp8.weight.grad) > 20


@pytest.mark.parametrize("recipe", ["tensorwise", "rowwise"])
def test_head_logits_and_loss_match_bf16(recipe):
    """h12's LM head (768 -> 50304) on unit-RMS input, 4 x 1024 tokens, through cross-entropy."""
    torch.manual_seed(0)
    init = lambda fan_in: llm_random_weight_init(fan_in, scale=1)
    ref = Linear(768, 50304, partial_init_fn=init).cuda().bfloat16()
    model = nn.ModuleDict({"head": nn.ModuleDict({"linear": copy.deepcopy(ref)})})
    convert_to_float8(_float8(recipe, head=True), model)
    fp8 = model.head.linear
    assert type(fp8).__name__ == "Float8Linear"

    x = torch.randn(4096, 768, device="cuda", dtype=torch.bfloat16)
    targets = torch.randint(0, 50304, (4096,), device="cuda")
    x_ref, x_fp8 = x.clone().requires_grad_(), x.clone().requires_grad_()
    logits_ref, logits_fp8 = ref(x_ref), fp8(x_fp8)
    loss_ref = torch.nn.functional.cross_entropy(logits_ref.float(), targets)
    loss_fp8 = torch.nn.functional.cross_entropy(logits_fp8.float(), targets)
    loss_ref.backward()
    loss_fp8.backward()

    # CPU emulation (torchao emulate=True): 28.6 dB logits, 31.6 dB grads, loss off by 0.0013
    assert _sqnr(logits_ref, logits_fp8) > 25
    assert _sqnr(x_ref.grad, x_fp8.grad) > 20
    assert _sqnr(ref.weight.grad, fp8.weight.grad) > 20
    assert abs(loss_fp8.item() - loss_ref.item()) < 0.01
