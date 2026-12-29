import ast
from pathlib import Path
from types import SimpleNamespace

import wandb

from olmo.train import trainer
from olmo.train.trainer import Trainer

ROOT = Path(__file__).parents[1]


def test_run_attributes_exist():
    """Everything that the training script reads from `wandb.run` exists in the installed version"""
    names = {
        node.attr for node in ast.walk(ast.parse((ROOT / "scripts/train.py").read_text()))
        if isinstance(node, ast.Attribute) and ast.unparse(node.value) == "wandb.run"
    }
    assert names
    for name in names:
        assert hasattr(wandb.Run, name), name


def test_trainer_ends_the_run(monkeypatch, tmp_path):
    monkeypatch.setattr(trainer, "gc_cuda", lambda: None)
    wandb.init(mode="offline", dir=str(tmp_path), project="test")
    Trainer.close(SimpleNamespace(_gc_init_state=True, beaker_logger=None))
    assert wandb.run is None
