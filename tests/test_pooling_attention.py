from dataclasses import replace

import pytest
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from launch_scripts.utils import DEBUG_MODEL
from olmo.nn.image_vit import VitConfig, ViTMultiHeadDotProductAttention
from olmo.nn.vision_backbone import ImagePooling2DType


@pytest.fixture
def kernels(monkeypatch):
    """Turns the math kernel off, as `init_process_group` does, and records which kernels each attention call may use"""
    calls, real = [], F.scaled_dot_product_attention

    def attention(*args, **kwargs):
        calls.append((torch.backends.cuda.math_sdp_enabled(), torch.backends.cuda.flash_sdp_enabled()))
        return real(*args, **kwargs)

    monkeypatch.setattr(F, "scaled_dot_product_attention", attention)
    before = torch.backends.cuda.math_sdp_enabled()
    torch.backends.cuda.enable_math_sdp(False)
    yield calls
    torch.backends.cuda.enable_math_sdp(before)


def build(**kwargs):
    torch.manual_seed(0)
    return ViTMultiHeadDotProductAttention(VitConfig(
        image_emb_dim=32, image_num_heads=4, image_num_key_value_heads=4, image_head_dim=8), **kwargs)


@pytest.mark.parametrize("pool_size", [4, 9, 64])
def test_pooling_uses_the_math_kernel(kernels, pool_size):
    attention = build(use_math_kernel=True)
    patches = torch.randn(1000, pool_size, 32, requires_grad=True)
    # With checkpointing the attention runs a second time, during the backward pass
    checkpoint(attention, patches.mean(1, keepdim=True), patches, use_reentrant=False).sum().backward()
    assert kernels == [(True, False)] * 2
    assert not torch.backends.cuda.math_sdp_enabled()  # as before
    assert patches.grad.abs().sum() > 0


def test_the_vit_keeps_the_fast_kernels(kernels):
    build()(torch.randn(2, 729, 32))
    assert kernels == [(False, True)]


@pytest.mark.parametrize("pooling", ["attention_meanq", "attention_meanq_2x"])
def test_only_the_pooling_of_the_backbone_uses_it(pooling):
    config = replace(DEBUG_MODEL.vision_backbone, image_pooling_2d=ImagePooling2DType(pooling))
    with torch.device("meta"):
        backbone = config.build(DEBUG_MODEL.llm, None)
    assert {
        name for name, module in backbone.named_modules() if getattr(module, "use_math_kernel", False)
    } == {"image_pooling_2d"}
