from dataclasses import replace

import pytest
import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import DTensor

from launch_scripts.utils import VISION_BACKBONES
from olmo.nn.image_vit import DinoVisionTransformer, SiglipVisionTransformer, VisionTransformer


@pytest.fixture
def mesh(tmp_path):
    dist.init_process_group("gloo", init_method=f"file://{tmp_path}/store", rank=0, world_size=1)
    yield init_device_mesh("cpu", (1,))
    dist.destroy_process_group()


@pytest.mark.parametrize("name,cls", [
    ("openai", VisionTransformer), ("siglip2", SiglipVisionTransformer), ("dinov2_large_336", DinoVisionTransformer)])
def test_every_backbone_can_be_sharded(mesh, name, cls):
    config = replace(VISION_BACKBONES[name], image_num_layers=2, image_emb_dim=32, image_num_heads=2,
                     image_num_key_value_heads=2, image_head_dim=16, image_mlp_dim=64)
    vit = config.build(torch.device("cpu"))
    assert type(vit) is cls
    vit.apply_fsdp2(mesh=mesh)
    assert all(isinstance(p, DTensor) for p in vit.parameters())
