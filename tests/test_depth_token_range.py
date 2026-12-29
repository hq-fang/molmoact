import sys
import types
from pathlib import Path

import numpy as np
import torch

PREPROCESS = str(Path(__file__).parents[1] / "preprocess")


def test_vqvae_input_is_between_minus_one_and_one(monkeypatch, tmp_path):
    seen = []

    class VQVAE(torch.nn.Module):
        def __init__(self, **kwargs):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.zeros(1))

        def forward(self, img, return_indices):
            seen.append(img)
            return torch.zeros(1, 10, 10, dtype=torch.long)

    for name, attr in [("depth_anything_v2", None), ("depth_anything_v2.dpt", "DepthAnythingV2"), ("models", None),
                       ("models.VQVAE", "VQVAE"), ("vqvae", "VQVAE"), ("line_utils", "point_at_gripper")]:
        module = types.ModuleType(name)
        if attr:
            setattr(module, attr, VQVAE)
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.delitem(sys.modules, "processors", raising=False)
    monkeypatch.syspath_prepend(PREPROCESS)
    monkeypatch.setattr(torch.nn.Module, "cuda", lambda self: self)
    monkeypatch.setattr(torch.Tensor, "cuda", lambda self: self)
    import processors

    torch.save({"weights": VQVAE().state_dict()}, tmp_path / "vae.pt")
    depth = np.zeros((320, 320), np.uint8)
    depth[160:] = 255
    out = processors.DepthTokens(str(tmp_path / "vae.pt")).inference_depth_tokens(depth)
    assert out.count("<DEPTH_0>") == 100
    assert seen[0].shape == (1, 1, 320, 320)
    assert (seen[0].min(), seen[0].max()) == (-1, 1)
