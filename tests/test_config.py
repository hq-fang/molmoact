import copy

import pytest
from omegaconf.errors import OmegaConfBaseException

from launch_scripts.utils import DEBUG_MODEL
from olmo.models.molmo.molmo import MolmoConfig


@pytest.fixture
def config_path(tmp_path):
    path = tmp_path / "model.yaml"
    config = copy.deepcopy(DEBUG_MODEL)
    config.norm_stats = {"data": {"action": {"q01": [0.0, -1.5], "mask": [True, False]}, "num_transitions": 3}}
    config.save(path)
    return path


def test_save_and_load(config_path):
    config = MolmoConfig.load(config_path)
    assert config.norm_stats["data"] == {"action": {"q01": [0.0, -1.5], "mask": [True, False]}, "num_transitions": 3}
    config.norm_stats = None
    assert config.asdict() == DEBUG_MODEL.asdict()


def test_overrides(config_path):
    config = MolmoConfig.load(config_path, overrides=["llm.n_layers=3", "llm.tokenizer.depth_tokens=true"])
    assert config.llm.n_layers == 3
    assert config.llm.tokenizer.depth_tokens is True


def test_unknown_names_are_refused(config_path):
    with pytest.raises(OmegaConfBaseException):
        MolmoConfig.load(config_path, overrides=["llm.no_such_option=1"])
    with pytest.raises(AttributeError):
        MolmoConfig.load(config_path).no_such_option = 1
