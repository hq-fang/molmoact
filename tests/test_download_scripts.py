import inspect

import pytest

from scripts import download_data, download_robot_data


@pytest.mark.parametrize("dataset", download_data.DATASETS + download_robot_data.DATASETS, ids=lambda x: x.__name__)
def test_dataset_can_be_downloaded(dataset):
    options = {"n_procs": 2}
    if dataset in download_data.PIXMO_DATASETS and dataset is not download_data.PixMoDocs:
        options["check_sha"] = False
    inspect.signature(dataset.download).bind(**options)


@pytest.mark.parametrize("dataset", [download_data.InfoQa, download_data.SceneTextQa])
def test_manual_datasets_say_what_to_download(dataset, monkeypatch, tmp_path):
    module = inspect.getmodule(dataset)
    monkeypatch.setattr(module, "INFOQA_SOURCE", str(tmp_path))
    monkeypatch.setattr(module, "ST_QA_SRC", str(tmp_path))
    with pytest.raises(ValueError, match="requires manually downloading"):
        dataset.download(n_procs=1)
