import importlib
import json
import sys
from unittest import mock

import datasets
import pytest
from PIL import Image

from olmo.data.custom_lerobot_dataset import CustomLeRobotDataset

STUBS = ["vllm", "vllm.model_executor", "vllm.model_executor.models", "vllm.model_executor.models.registry",
         "vllm.sampling_params", "olmo.vllm.molmoact.molmoact"]


@pytest.mark.parametrize("script", ["olmo.hf_model.molmoact.test_molmoact", "olmo.vllm.molmoact.test_molmoact"])
@pytest.mark.parametrize("cameras", [["image"], ["image", "wrist_image"]])
def test_examples_ask_the_question_of_the_fine_tuning_data(monkeypatch, tmp_path, script, cameras):
    datasets.Dataset.from_list([dict(
        {name: Image.new("RGB", (8, 6)) for name in cameras},
        language_instruction="open the box", depth="<DEPTH_START><DEPTH_1><DEPTH_END>", trace="[[1,2],[3,4]]",
        processed_action=json.dumps({"chunked_action": "[[a, b]]"}),
    )]).save_to_disk(str(tmp_path / "ds"))
    reasoning = mock.Mock(random_sample=lambda n: [0.0])
    question = CustomLeRobotDataset(str(tmp_path / "ds")).get(0, reasoning)["question"]

    # Only these entries are put back afterwards: what the script itself imports, such as torch, can't be imported twice
    for name in STUBS:
        monkeypatch.setitem(sys.modules, name, mock.MagicMock())
    monkeypatch.delitem(sys.modules, script, raising=False)
    example = importlib.import_module(script)
    del sys.modules[script]  # it holds the stubs
    assert example.build_prompt("open the box", len(cameras)) == question
