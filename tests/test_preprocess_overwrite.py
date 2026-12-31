import shutil
import sys
import types
from pathlib import Path

import datasets
import numpy as np
import pytest

pytest.importorskip("lerobot")
PREPROCESS = str(Path(__file__).parents[1] / "preprocess")
NAME = "local/test"


@pytest.fixture
def process(monkeypatch, tmp_path):
    """`process_dataset` with stubs instead of the models, on a dataset of 2 frames in the folder `home`"""

    class Stub:
        def __init__(self, *args, **kwargs):
            pass

        def inference_depth_from_rgb(self, bgr):
            return bgr

        def inference_depth_tokens(self, gray):
            return "<DEPTH_START><DEPTH_1><DEPTH_END>"

        def inference_point(self, image):
            process.frames += 1
            return [1, 2]

        def subsample_to_line(self, k, last):
            return [[1, 2]]

    stub = types.ModuleType("processors")
    stub.Depth = stub.DepthTokens = stub.Point = stub.Trace = stub.ActionProcessor = Stub
    monkeypatch.setitem(sys.modules, "processors", stub)
    monkeypatch.setattr(sys, "path", [PREPROCESS] + sys.path)
    monkeypatch.delitem(sys.modules, "action_reasoning_data", raising=False)
    import action_reasoning_data
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    root = tmp_path / "home" / NAME
    source = LeRobotDataset.create(NAME, fps=10, root=root, use_videos=False, features=dict(
        image=dict(dtype="image", shape=(32, 48, 3), names=["height", "width", "channel"])))
    for _ in range(2):
        source.add_frame(dict(image=np.zeros((32, 48, 3), np.uint8)), task="open the box")
    source.save_episode()
    monkeypatch.setattr("lerobot.datasets.lerobot_dataset.HF_LEROBOT_HOME", tmp_path / "home")

    def process(*args):
        action_reasoning_data.DatasetProcessor(process_actions=False).process_dataset(*args)

    process.frames = 0
    (tmp_path / "away").mkdir()
    yield process
    sys.modules.pop("action_reasoning_data", None)


def files(folder):
    """Everything in a folder: links with their target, files with their content, folders"""
    return {p.relative_to(folder): p.readlink() if p.is_symlink() else p.read_bytes() if p.is_file() else "folder"
            for p in folder.rglob("*")}


@pytest.mark.parametrize("output", [(), (NAME,)])
def test_stops_before_the_first_frame_if_there_is_nothing_to_overwrite(monkeypatch, tmp_path, process, output):
    before = files(tmp_path)
    monkeypatch.chdir(tmp_path / "away")
    with pytest.raises(ValueError, match="cannot be overwritten in place from this directory.*--output-path"):
        process(NAME, *output)
    assert process.frames == 0
    assert files(tmp_path) == before


@pytest.mark.parametrize("absolute", [False, True])
@pytest.mark.parametrize("slash", ["", "/"])
@pytest.mark.parametrize("output", [None, "", "/"])  # not given, or the input without and with a slash
def test_overwrites_the_input(monkeypatch, tmp_path, process, absolute, slash, output):
    monkeypatch.chdir(tmp_path / ("away" if absolute else "home"))
    path = str(tmp_path / "home" / NAME) if absolute else NAME
    process(path + slash, None if output is None else path + output)
    out = datasets.load_from_disk(str(tmp_path / "home" / NAME))
    assert out["depth"] == ["<DEPTH_START><DEPTH_1><DEPTH_END>"] * 2
    assert [p.name for p in (tmp_path / "home" / "local").iterdir()] == ["test"]
    assert not any((tmp_path / "away").iterdir())


@pytest.mark.parametrize("folder, path", [(".", "."), (".", "./"), ("meta", "..")])
def test_stops_if_the_temporary_folder_would_be_inside_the_input(monkeypatch, tmp_path, process, folder, path):
    before = files(tmp_path)
    monkeypatch.chdir(tmp_path / "home" / NAME / folder)
    with pytest.raises(ValueError, match="would be inside it"):
        process(path)
    assert process.frames == 0
    assert files(tmp_path) == before


def test_overwrites_the_dataset_that_the_path_names(tmp_path, process):
    # `bridge/..` is the folder `home`, because `bridge` is a link; without the two parts the path is another dataset
    (tmp_path / "home" / "sub").mkdir()
    (tmp_path / "away" / "bridge").symlink_to(tmp_path / "home" / "sub")
    shutil.copytree(tmp_path / "home" / NAME, tmp_path / "away" / NAME)
    before = files(tmp_path / "away")
    process(f"{tmp_path}/away/bridge/../{NAME}")
    assert len(datasets.load_from_disk(str(tmp_path / "home" / NAME))) == 2
    assert files(tmp_path / "away") == before


@pytest.mark.parametrize("absolute", [False, True])
@pytest.mark.parametrize("slash", ["", "/"])
@pytest.mark.parametrize("output", [None, "", "/"])
def test_stops_if_the_dataset_is_a_link(monkeypatch, tmp_path, process, absolute, slash, output):
    link = tmp_path / "home" / "local" / "link"
    link.symlink_to("test")
    before = files(tmp_path)
    monkeypatch.chdir(tmp_path / ("away" if absolute else "home"))
    path = str(link) if absolute else "local/link"
    with pytest.raises(ValueError, match="is a symbolic link to .*--output-path"):
        process(path + slash, None if output is None else path + output)
    assert process.frames == 0
    assert link.is_symlink() and files(tmp_path) == before


def test_overwrites_a_dataset_in_a_linked_folder(monkeypatch, tmp_path, process):
    (tmp_path / "linked").symlink_to("home")
    monkeypatch.chdir(tmp_path / "linked")
    process(str(tmp_path / "linked" / NAME))
    assert len(datasets.load_from_disk(str(tmp_path / "home" / NAME))) == 2
    assert [p.name for p in (tmp_path / "home" / "local").iterdir()] == ["test"]


def test_output_path_does_not_need_the_folder(monkeypatch, tmp_path, process):
    before = files(tmp_path / "home")
    monkeypatch.chdir(tmp_path / "away")
    process(NAME, "out")
    assert len(datasets.load_from_disk("out")) == 2
    assert files(tmp_path / "home") == before
