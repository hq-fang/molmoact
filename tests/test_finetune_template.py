import json

import datasets
import numpy as np
import pytest
from PIL import Image

from olmo.data.custom_lerobot_dataset import CustomLeRobotDataset

DEPTH = "<DEPTH_START><DEPTH_1><DEPTH_END>"
STEPS = (
    "The task is open the box. What is the action that the robot should take. To figure out the action that the robot "
    "should take to open the box, let's think through it step by step. "
)
OTHERS = "along with other images from different camera views as additional information, "

# (question, answer, annotation) of the two kinds of examples, as in the released datasets
RELEASED = {
    # bc_z, bridge_dataset and fractal20220817_data of the pre-training mixture
    1: {
        (
            STEPS + "First, what is the depth map for this image? Second, what is the trajectory of the end effector? "
            "Based on the depth map of the image and the trajectory of the end effector, what is the action that the "
            "robot should take?",
            f"The depth map of the image is {DEPTH}. The trajectory of the end effector is [[1,2],[3,4]]. "
            "Based on these information, the action that the robot should take is [[a, b]].",
            "None",
        ),
        (
            "The task is open the box. Notice that the trajectory of the end effector is annotated on the image. "
            "Based on the trajectory annotated on the image, what is the action that the robot should take?",
            "Based on the image and the annotated trajectory of the end effector, the action that the robot should "
            "take is [[a, b]].",
            "[[1, 2], [3, 4]]",
        ),
    },
    # LIBERO and the mid-training mixture
    2: {
        (
            STEPS + "First, what is the depth map for the first image? Second, what is the trajectory of the end "
            "effector in the first image? Based on the depth map of the first image and the trajectory of the end "
            f"effector in the first image, {OTHERS}what is the action that the robot should take?",
            f"The depth map of the first image is {DEPTH}. The trajectory of the end effector in the first image is "
            f"[[1,2],[3,4]]. Based on these information, {OTHERS}the action that the robot should take is [[a, b]].",
            "None",
        ),
        (
            "The task is open the box. Notice that the trajectory of the end effector is annotated on the first image. "
            f"Based on the trajectory annotated on the image, {OTHERS}what is the action that the robot should take?",
            f"Based on the first image and the annotated trajectory of the end effector, {OTHERS}the action that the "
            "robot should take is [[a, b]].",
            "[[1, 2], [3, 4]]",
        ),
    },
}


@pytest.mark.parametrize("n_cameras", [1, 2])
def test_wording_matches_the_released_datasets(tmp_path, n_cameras):
    cameras = ["image", "wrist_image"][:n_cameras]
    datasets.Dataset.from_list([dict(
        {name: Image.new("RGB", (8, 6)) for name in cameras},
        language_instruction="open the box", depth=DEPTH, trace="[[1, 2], [3, 4]]",
        processed_action=json.dumps({"chunked_action": "[[a, b]]"}),
    )]).save_to_disk(str(tmp_path / "ds"))
    ds = CustomLeRobotDataset(str(tmp_path / "ds"))
    out = [ds.get(0, np.random.RandomState(seed)) for seed in range(8)]
    assert {len(x["image"]) for x in out} == {n_cameras}
    assert {(x["question"], x["answers"], str(x["annotation"])) for x in out} == RELEASED[n_cameras]
