import json
import sys
import types
from pathlib import Path

import datasets
import numpy as np
import pytest

pytest.importorskip("lerobot")
PREPROCESS = str(Path(__file__).parents[1] / "preprocess")


@pytest.fixture
def process_dataset(monkeypatch, tmp_path):
    """`process_dataset` with stubs instead of the models, on the LeRobot dataset `local/test` in the folder `home`"""
    stub = types.ModuleType("processors")
    stub.Depth = lambda **kwargs: types.SimpleNamespace(inference_depth_from_rgb=lambda bgr: bgr)
    stub.DepthTokens = lambda **kwargs: types.SimpleNamespace(
        inference_depth_tokens=lambda gray: "<DEPTH_START><DEPTH_1><DEPTH_END>")
    stub.Point = lambda: types.SimpleNamespace(inference_point=lambda image: [1, 2])
    stub.Trace = lambda points: types.SimpleNamespace(subsample_to_line=lambda k, last: points[:k])
    stub.ActionProcessor = None
    monkeypatch.setitem(sys.modules, "processors", stub)
    monkeypatch.setattr(sys, "path", [PREPROCESS] + sys.path)
    monkeypatch.delitem(sys.modules, "action_reasoning_data", raising=False)
    import action_reasoning_data
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    root = tmp_path / "home" / "local" / "test"
    source = LeRobotDataset.create("local/test", fps=10, root=root, use_videos=False, features=dict(
        image=dict(dtype="image", shape=(32, 48, 3), names=["height", "width", "channel"]),
        actions=dict(dtype="float32", shape=(7,), names=["action"])))
    for _ in range(3):
        source.add_frame(dict(image=np.zeros((32, 48, 3), np.uint8), actions=np.zeros(7, np.float32)), task="open the box")
    source.save_episode()
    monkeypatch.setattr(action_reasoning_data, "LeRobotDataset", lambda repo_id: LeRobotDataset("local/test", root=root))
    monkeypatch.chdir(tmp_path)
    return action_reasoning_data.DatasetProcessor(process_actions=False).process_dataset


def files(folder):
    return {str(p.relative_to(folder)): p.read_bytes() for p in Path(folder).rglob("*") if p.is_file()}


@pytest.mark.parametrize("folder", ["home", "."])
def test_default_output_is_next_to_the_input(process_dataset, monkeypatch, tmp_path, folder):
    home = tmp_path / "home" / "local"
    before = files(home / "test")
    monkeypatch.chdir(tmp_path / folder)
    process_dataset("local/test")
    assert files(home / "test") == before
    assert len(datasets.load_from_disk(str(home / "test_processed"))) == 3

    result = files(home / "test_processed")
    with pytest.raises(ValueError, match="exists already"):
        process_dataset("local/test")
    assert files(home / "test_processed") == result


@pytest.mark.parametrize("output", ["home/local/test", "home/local/../local/test/", "link", "home/local/test/processed"])
def test_no_output_in_the_input(process_dataset, tmp_path, output):
    root = tmp_path / "home" / "local" / "test"
    (tmp_path / "link").symlink_to(root)
    before = files(root)
    with pytest.raises(ValueError, match="is in the input dataset"):
        process_dataset("local/test", output)
    assert files(root) == before


def test_a_given_output_can_be_written_again(process_dataset, tmp_path, capsys):
    process_dataset("local/test", "out")
    assert "is not empty" not in capsys.readouterr().out
    process_dataset("local/test", "out")
    assert "is not empty" in capsys.readouterr().out
    assert len(datasets.load_from_disk(str(tmp_path / "out"))) == 3


@pytest.mark.parametrize("link", ["symlink_to", "hardlink_to"])
@pytest.mark.parametrize("name", ["state.json", "dataset_info.json", "data-00000-of-00001.arrow"])
def test_files_that_the_output_links_to_are_not_changed(process_dataset, tmp_path, link, name):
    root = tmp_path / "home" / "local" / "test"
    before = files(root)
    (tmp_path / "out").mkdir()
    getattr(tmp_path / "out" / name, link)(root / "meta" / "info.json")
    process_dataset("local/test", "out")
    assert files(root) == before
    assert len(datasets.load_from_disk(str(tmp_path / "out"))) == 3
    assert {p.name for p in (tmp_path / "out").iterdir()} == {
        "state.json", "dataset_info.json", "data-00000-of-00001.arrow"}


@pytest.mark.parametrize("link", ["symlink_to", "hardlink_to"])
def test_statistics_do_not_change_a_linked_file(monkeypatch, tmp_path, link):
    for name, attribute in [("depth_anything_v2", None), ("depth_anything_v2.dpt", "DepthAnythingV2"),
                            ("vqvae", "VQVAE"), ("line_utils", "point_at_gripper")]:
        module = types.ModuleType(name)
        if attribute:
            setattr(module, attribute, None)
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.syspath_prepend(PREPROCESS)
    monkeypatch.delitem(sys.modules, "processors", raising=False)
    from processors import ActionProcessor
    del sys.modules["processors"]  # it holds the stubs

    (tmp_path / "input.json").write_text('{"a": 1}')
    getattr(tmp_path / "statistics.json", link)(tmp_path / "input.json")
    ActionProcessor.save_dataset_statistics(None, str(tmp_path / "statistics.json"), "new", stats={"b": 2})
    assert (tmp_path / "input.json").read_text() == '{"a": 1}'
    assert json.loads((tmp_path / "statistics.json").read_text()) == {"a": 1, "new": {"b": 2}}
