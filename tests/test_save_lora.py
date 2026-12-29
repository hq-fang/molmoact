from types import SimpleNamespace

import peft
import pytest
import torch

from olmo.train import trainer
from olmo.train.trainer import Trainer


@pytest.mark.parametrize("rank", [0, 1])
def test_only_rank_0_writes_the_adapter(monkeypatch, tmp_path, rank):
    monkeypatch.setattr(trainer, "get_fs_local_rank", lambda: rank)
    monkeypatch.setattr(trainer, "gc_cuda", lambda: None)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device: None)
    model = peft.get_peft_model(
        torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.Linear(4, 4)),
        peft.LoraConfig(target_modules=["0"], r=2))
    fake = SimpleNamespace(
        cfg=SimpleNamespace(save_folder=str(tmp_path), save_num_checkpoints_to_keep=1),
        optim=torch.optim.SGD(model.parameters(), lr=0.1), global_step=3, device="cpu", fsdp_model=model,
        lora_checkpoints=[])
    out = Trainer.save_lora_checkpoint(fake, save_and_remove=False)
    assert out == str(tmp_path / "step3-lora")
    assert (tmp_path / "step3-lora" / "adapter_model.safetensors").exists() == (rank == 0)
