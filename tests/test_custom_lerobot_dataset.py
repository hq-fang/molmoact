import json

import datasets
import numpy as np
import pytest
from PIL import Image

from olmo.data.custom_lerobot_dataset import CustomLeRobotDataset

GOOD = json.dumps({"chunked_action": "[[a, b]]"})


def save(path, rows):
    datasets.Dataset.from_list([
        dict(image=Image.new("RGB", (8, 6)), language_instruction="open the box", depth=depth,
             trace="[[1, 2], [3, 4]]", processed_action=action, id=i)
        for i, (depth, action) in enumerate(rows)
    ]).save_to_disk(str(path))
    return str(path)


def test_failed_frames_are_skipped(tmp_path):
    path = save(tmp_path / "ds", [("<D>", GOOD), ("", "{}"), ("<D>", "{}"), ("<D>", GOOD)])
    ds = CustomLeRobotDataset(path)
    assert [x["id"] for x in ds.dataset] == [0, 3]
    for i in range(len(ds)):
        for seed in range(4):  # both kinds of questions
            assert "[[a, b]]" in ds.get(i, np.random.RandomState(seed))["answers"]


def test_dataset_without_any_good_frame(tmp_path):
    with pytest.raises(ValueError, match="None of the 2 frames"):
        CustomLeRobotDataset(save(tmp_path / "ds", [("", "{}"), ("<D>", "{}")]))
