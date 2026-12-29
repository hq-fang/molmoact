import json

import datasets
import numpy as np
from PIL import Image

from olmo.data.custom_lerobot_dataset import CustomLeRobotDataset

# The two kinds of answers in the released two-camera datasets
REASONING = (
    "The depth map of the first image is <DEPTH_START><DEPTH_1><DEPTH_END>. "
    "The trajectory of the end effector in the first image is [[1,2],[3,4]]. "
    "Based on these information, along with other images from different camera views as additional information, "
    "the action that the robot should take is [[a, b]]."
)
TRAJECTORY = (
    "Based on the first image and the annotated trajectory of the end effector, along with other images from "
    "different camera views as additional information, the action that the robot should take is [[a, b]]."
)


def test_answers_match_the_released_datasets(tmp_path):
    datasets.Dataset.from_list([dict(
        image=Image.new("RGB", (8, 6)), language_instruction="open the box", depth="<DEPTH_START><DEPTH_1><DEPTH_END>", trace="[[1, 2], [3, 4]]",
        processed_action=json.dumps({"chunked_action": "[[a, b]]"}),
    )]).save_to_disk(str(tmp_path / "ds"))
    ds = CustomLeRobotDataset(str(tmp_path / "ds"))
    out = [ds.get(0, np.random.RandomState(seed)) for seed in range(8)]
    assert {(x["answers"], str(x["annotation"])) for x in out} == {
        (REASONING, "None"), (TRAJECTORY, "[[1, 2], [3, 4]]")}
