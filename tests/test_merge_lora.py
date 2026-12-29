import pytest

from scripts import merge_lora


class Loaded(Exception):
    pass


@pytest.mark.parametrize("lora_dir", ["/ckpt/step10-lora", "/ckpt/step10-lora/"])
def test_config_is_read_next_to_the_adapter(monkeypatch, lora_dir):
    def resource_path(folder, name):
        raise Loaded(folder)
    monkeypatch.setattr(merge_lora, "resource_path", resource_path)
    with pytest.raises(Loaded, match="^/ckpt/step10$"):
        merge_lora.convert_checkpoint("/base", lora_dir, "/out")


def test_other_folders_are_refused():
    with pytest.raises(ValueError, match="-lora"):
        merge_lora.convert_checkpoint("/base", "/ckpt/step10", "/out")
