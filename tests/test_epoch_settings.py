from types import SimpleNamespace

import pytest

from olmo.exceptions import OLMoConfigurationError
from scripts.train import resolve_epoch_settings


def make_cfg(max_duration, save_every_n_epoch=None, batch_size=10):
    return SimpleNamespace(
        max_duration=max_duration, save_every_n_epoch=save_every_n_epoch,
        global_train_batch_size=batch_size, stop_at=None, save_interval_epoch=0)


@pytest.mark.parametrize("duration,steps", [("300", 300), ("2ep", 200), ("0.5ep", 50)])
def test_save_every_n_epoch_with_any_duration(duration, steps):
    cfg = make_cfg(duration, save_every_n_epoch=0.5)
    resolve_epoch_settings(cfg, 1000)
    assert cfg.max_duration == cfg.stop_at == steps
    assert cfg.save_interval_epoch == 100


def test_duration_in_steps_does_not_need_the_data_size():
    cfg = make_cfg("300")
    resolve_epoch_settings(cfg, 0)
    assert cfg.max_duration == 300


@pytest.mark.parametrize("cfg,size", [
    (make_cfg("2ep"), 0), (make_cfg("300", save_every_n_epoch=1), 0), (make_cfg("300", save_every_n_epoch=0.1), 50)])
def test_impossible_settings_are_refused(cfg, size):
    with pytest.raises(OLMoConfigurationError):
        resolve_epoch_settings(cfg, size)
