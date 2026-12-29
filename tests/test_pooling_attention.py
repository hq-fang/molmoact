import pytest
import torch
import torch.nn.functional as F

from olmo.nn.image_vit import VitConfig, ViTMultiHeadDotProductAttention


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


@pytest.fixture
def attention():
    torch.manual_seed(0)
    return ViTMultiHeadDotProductAttention(VitConfig(
        image_emb_dim=32, image_num_heads=4, image_num_key_value_heads=4, image_head_dim=8))


def test_pooling_uses_the_math_kernel(kernels, attention):
    patches = torch.randn(1000, 4, 32, requires_grad=True)
    attention(patches.mean(1, keepdim=True), patches).sum().backward()
    assert kernels == [(True, False)]
    assert not torch.backends.cuda.math_sdp_enabled()  # as before
    assert patches.grad.abs().sum() > 0


def test_the_vit_keeps_the_fast_kernels(kernels, attention):
    attention(torch.randn(2, 729, 32))
    assert kernels == [(False, True)]
