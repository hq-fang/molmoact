import inspect

import pytest

from olmo.data import academic_datasets, get_dataset

NAMES = {
    "chart_qa": "ChartQa", "chart_qa_weighted": "ChartQa", "doc_qa": "DocQa", "text_vqa": "TextVqa",
    "a_okvqa_da": "AOkVqa", "a_okvqa_mc": "AOkVqa", "coco_2014_vqa": "Vqa2", "coco_2014_vqa_multi": "Vqa2",
    "plot_qa": "PlotQa", "tally_qa": "TallyQa", "figure_qa": "FigureQa", "dv_qa": "DvQa",
}


@pytest.mark.parametrize("name", NAMES)
def test_the_downloadable_class_is_used(monkeypatch, name):
    """Without loading anything: only checks the class and that it takes the arguments"""
    cls = getattr(academic_datasets, NAMES[name])
    calls = []

    def init(self, *args, **kwargs):
        calls.append((type(self), signature.bind(self, *args, **kwargs)))

    signature = inspect.signature(cls.__init__)
    monkeypatch.setattr(cls, "__init__", init)
    get_dataset.get_dataset_by_name(name, "train")
    assert calls[0][0] is cls
