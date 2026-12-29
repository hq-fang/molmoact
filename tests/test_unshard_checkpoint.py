import pytest
import torch
from torch import nn

from olmo.train.distributed_checkpointing import UnshardStrategy, save_model_and_optim_state, unshard_checkpoint


def merge(into, state):
    for key, value in state.items():
        if isinstance(value, dict):
            merge(into.setdefault(key, {}), value)
        else:
            assert key not in into
            into[key] = value


def flat(state, prefix=""):
    for key, value in state.items():
        if isinstance(value, dict):
            yield from flat(value, f"{prefix}{key}.")
        else:
            yield prefix + key, value


@pytest.mark.parametrize("strategy, files", [
    (UnshardStrategy.one_file(), 1),
    (UnshardStrategy.one_file_per_tensor(), 4),
    (UnshardStrategy.chunks(8 * 8 * 4 + 8 * 4), 2),  # room for one weight and one bias
])
def test_unshard_strategies(tmp_path, strategy, files):
    model = nn.Sequential(nn.Linear(8, 8), nn.Linear(8, 8))
    save_model_and_optim_state(tmp_path / "sharded", model)
    path, _ = unshard_checkpoint(tmp_path / "sharded", tmp_path / "full", optim=False, unshard_strategy=strategy, quiet=True)
    written = [path] if path.is_file() else sorted(path.iterdir())
    assert len(written) == files
    if strategy.name == "one_file_per_tensor":
        return  # these files hold bare tensors
    state = {}
    for p in written:
        merge(state, torch.load(p))
    state = dict(flat(state))
    assert set(state) == set(model.state_dict())
    for key, value in model.state_dict().items():
        torch.testing.assert_close(state[key], value)
