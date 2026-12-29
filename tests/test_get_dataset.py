import pytest

from olmo.data import get_dataset


@pytest.mark.parametrize("path", [
    "/data/my_robot", "/data/libero_object_processed", "/data/bc_z_kitchen", "/data/rt_1", "/data/lvis/robot"])
def test_finetune_path_is_never_another_dataset(monkeypatch, path):
    monkeypatch.setattr(get_dataset, "CustomLeRobotDataset", lambda **kwargs: ("custom", kwargs["path"]))
    for name in ["BC_Z", "RT_1", "LVIS", "LIBEROObject"]:
        monkeypatch.setattr(get_dataset, name, lambda name=name, **kwargs: (name, None))
    assert get_dataset.get_dataset_by_name("finetune:" + path, "train") == ("custom", path)
    assert get_dataset.get_dataset_by_name("libero_object", "train") == ("LIBEROObject", None)
