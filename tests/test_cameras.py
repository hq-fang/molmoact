import json

import datasets
import numpy as np
import pytest
from PIL import Image

from olmo.data.custom_lerobot_dataset import CustomLeRobotDataset


def save(path, **cameras):
    datasets.Dataset.from_list([dict(
        language_instruction="open the box", depth="<D>", trace="[[1, 2], [3, 4]]",
        processed_action=json.dumps({"chunked_action": "[[a, b]]"}), **cameras,
    )]).save_to_disk(str(path))
    return str(path)


def get(path):
    return CustomLeRobotDataset(path).get(0, np.random.RandomState(0))["image"]


def test_number_of_cameras(tmp_path):
    image = Image.new("RGB", (8, 6))
    assert len(get(save(tmp_path / "one", image=image))) == 1
    assert len(get(save(tmp_path / "two", image=image, wrist_image=image))) == 2


def test_other_camera_names_are_refused(tmp_path):
    path = save(tmp_path / "ds", **{"observation.images.image": Image.new("RGB", (8, 6))})
    with pytest.raises(ValueError, match="has no column 'image'"):
        CustomLeRobotDataset(path)


def test_unreadable_image_is_an_error(tmp_path):
    with pytest.raises(TypeError, match="Cannot convert"):
        get(save(tmp_path / "ds", image="/no/such/file.png"))
