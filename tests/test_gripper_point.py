import sys
import types
from pathlib import Path

import pytest
from PIL import Image

PREPROCESS = str(Path(__file__).parents[1] / "preprocess")


@pytest.fixture
def point_processor(monkeypatch):
    """The real `Point` and `point_at_gripper`, with a model that always answers x=50%, y=100%"""
    import torch
    import transformers

    class Model:
        device = "cpu"

        def generate_from_batch(self, batch, *args, **kwargs):
            return torch.zeros(1, 3, dtype=torch.long)

    processor = types.SimpleNamespace(
        process=lambda images, text: {"input_ids": torch.zeros(2, dtype=torch.long)},
        tokenizer=types.SimpleNamespace(decode=lambda *a, **k: '<point x="50.0" y="100.0" alt="gripper">'))
    monkeypatch.setattr(transformers.AutoProcessor, "from_pretrained", lambda *a, **k: processor)
    monkeypatch.setattr(transformers.AutoModelForCausalLM, "from_pretrained", lambda *a, **k: Model())
    monkeypatch.syspath_prepend(PREPROCESS)
    for name, attr in [("depth_anything_v2", None), ("depth_anything_v2.dpt", "DepthAnythingV2"),
                       ("models", None), ("models.VQVAE", "VQVAE"), ("vqvae", "VQVAE")]:
        module = types.ModuleType(name)
        if attr:
            setattr(module, attr, None)
        monkeypatch.setitem(sys.modules, name, module)
    for name in ["processors", "line_utils"]:
        monkeypatch.delitem(sys.modules, name, raising=False)
    import processors
    return processors.Point()


@pytest.mark.parametrize("size", [(256, 256), (640, 480), (213, 171)])
def test_points_do_not_depend_on_the_image_size(point_processor, size):
    assert point_processor.inference_point(Image.new("RGB", size)) == [128, 255]
