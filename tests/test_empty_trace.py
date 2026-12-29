import sys
import types
from pathlib import Path

import pytest

pytest.importorskip("lerobot")
PREPROCESS = str(Path(__file__).parents[1] / "preprocess")


@pytest.fixture
def processor(monkeypatch):
    for name, attrs in {
        "depth_anything_v2": [], "depth_anything_v2.dpt": ["DepthAnythingV2"], "vqvae": ["VQVAE"],
        "models": [], "models.VQVAE": ["VQVAE"], "line_utils": ["point_at_gripper"],
    }.items():
        module = types.ModuleType(name)
        for attr in attrs:
            setattr(module, attr, None)
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(sys, "path", [PREPROCESS] + sys.path)
    for name in ["processors", "action_reasoning_data"]:
        monkeypatch.delitem(sys.modules, name, raising=False)
    import action_reasoning_data
    out = action_reasoning_data.DatasetProcessor.__new__(action_reasoning_data.DatasetProcessor)
    out.line_length = 5
    return out


def lines(processor, *episodes):
    frames, idx = {}, 0
    for episode, points in enumerate(episodes):
        frames[episode] = [dict(idx=idx + i, point=point) for i, point in enumerate(points)]
        idx += len(points)
    out = processor.build_trajectory_lines(frames)
    return [out[i] for i in range(idx)]


def test_frames_after_the_last_point(processor):
    a, b, c = [1, 1], [2, 2], [3, 3]
    assert lines(processor, [a, None, b, None, None], [None, c]) == [[a, b], [b], [b], [b], [b], [c], [c]]


def test_no_point_in_the_whole_episode(processor):
    # The point of another episode must not be used
    assert lines(processor, [[1, 1]], [None, None]) == [[[1, 1]], [], []]
