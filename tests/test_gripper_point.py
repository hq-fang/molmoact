import sys
import types
from pathlib import Path

import pytest
from PIL import Image

PREPROCESS = str(Path(__file__).parents[1] / "preprocess")


ANSWER = {"x": 50.0, "y": 100.0}


@pytest.fixture
def point_processor(monkeypatch):
    """The real `Point` and `point_at_gripper`, with a model that answers x=50%, y=100% unless `ANSWER` is changed"""
    import torch
    import transformers

    class Model:
        device = "cpu"

        def generate_from_batch(self, batch, *args, **kwargs):
            return torch.zeros(1, 3, dtype=torch.long)

    processor = types.SimpleNamespace(
        process=lambda images, text: {"input_ids": torch.zeros(2, dtype=torch.long)},
        tokenizer=types.SimpleNamespace(decode=lambda *a, **k: '<point x="{x}" y="{y}" alt="gripper">'.format(**ANSWER)))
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


@pytest.mark.parametrize("size,x", [((256, 256), 128), ((640, 480), 128), ((213, 171), 127)])
def test_points_are_in_0_to_255_for_every_image_size(point_processor, size, x):
    assert point_processor.inference_point(Image.new("RGB", size)) == [x, 255]


def test_points_are_rounded_to_a_pixel_first(point_processor, monkeypatch):
    """As in the released datasets, where some of the 256 values never occur because no pixel leads to them"""
    monkeypatch.setitem(ANSWER, "x", 10.0)
    monkeypatch.setitem(ANSWER, "y", 60.6)
    # Pixel 21 of 213 and 104 of 171. Straight from the percentages it would be [26, 155]
    assert point_processor.inference_point(Image.new("RGB", (213, 171))) == [25, 156]


def test_values_that_the_released_datasets_do_not_have(point_processor, monkeypatch):
    seen = set()
    for i in range(1001):
        monkeypatch.setitem(ANSWER, "x", i / 10)
        seen.add(point_processor.inference_point(Image.new("RGB", (213, 171)))[0])
    assert len(seen) == 213
