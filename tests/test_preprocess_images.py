import sys
import types
from pathlib import Path

import datasets
import numpy as np
import pytest

pytest.importorskip("lerobot")
PREPROCESS = str(Path(__file__).parents[1] / "preprocess")


@pytest.mark.parametrize("has_fields", [False, True])
def test_every_model_gets_the_image_of_the_frame(monkeypatch, tmp_path, has_fields):
    """
    Runs `process_dataset` on a LeRobot dataset of 3 frames, with stubs instead of the models.
    With `has_fields` the dataset already has the text fields, as when it is processed again.
    """
    seen = dict(point=[], depth=[])

    class Depth:
        def __init__(self, **kwargs):
            pass

        def inference_depth_from_rgb(self, bgr):
            seen["depth"].append(bgr[..., ::-1].copy())
            return bgr

    class DepthTokens:
        def __init__(self, **kwargs):
            pass

        def inference_depth_tokens(self, gray):
            return "<DEPTH_START><DEPTH_1><DEPTH_END>"

    class Point:
        def inference_point(self, image):
            seen["point"].append(np.array(image))
            return [1, 2]

    class Trace:
        def __init__(self, points):
            self.points = points

        def subsample_to_line(self, k, last):
            return self.points[:k]

    stub = types.ModuleType("processors")
    stub.Depth, stub.DepthTokens, stub.Point, stub.Trace, stub.ActionProcessor = Depth, DepthTokens, Point, Trace, None
    monkeypatch.setitem(sys.modules, "processors", stub)
    monkeypatch.setattr(sys, "path", [PREPROCESS] + sys.path)
    monkeypatch.delitem(sys.modules, "action_reasoning_data", raising=False)
    import action_reasoning_data
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    images = np.random.RandomState(0).randint(0, 256, (3, 2, 32, 48, 3), dtype=np.uint8)
    camera = dict(dtype="image", shape=(32, 48, 3), names=["height", "width", "channel"])
    old = dict(depth="old", trace="old", language_instruction="open the box") if has_fields else {}
    source = LeRobotDataset.create("local/test", fps=10, root=tmp_path / "source", use_videos=False, features=dict(
        image=camera, wrist_image=camera, actions=dict(dtype="float32", shape=(7,), names=["action"]),
        **{k: dict(dtype="string", shape=(1,), names=None) for k in old}))
    for image, wrist in images:
        source.add_frame(dict(image=image, wrist_image=wrist, actions=np.zeros(7, np.float32), **old), task="open the box")
    source.save_episode()
    monkeypatch.setattr(
        action_reasoning_data, "LeRobotDataset", lambda repo_id: LeRobotDataset(repo_id, root=tmp_path / "source"))

    processor = action_reasoning_data.DatasetProcessor(process_actions=False)
    processor.process_dataset("local/test", str(tmp_path / "out"))

    out = datasets.load_from_disk(str(tmp_path / "out"))
    assert isinstance(out.features["image"], datasets.Image)
    assert isinstance(out.features["wrist_image"], datasets.Image)
    for i, (image, wrist) in enumerate(images):
        # The pointing model gets the image from a float tensor, which can be off by one
        assert np.abs(seen["point"][i].astype(int) - image).max() <= 1
        assert np.array_equal(seen["depth"][i], image)
        assert np.array_equal(np.array(out[i]["image"]), image)
        assert np.array_equal(np.array(out[i]["wrist_image"]), wrist)
        assert out[i]["depth"] == "<DEPTH_START><DEPTH_1><DEPTH_END>" and out[i]["trace"] not in ("[]", "old")
        assert out[i]["language_instruction"] == "open the box"
