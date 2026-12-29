from types import SimpleNamespace

import pytest
import torch

from olmo.models.molmo.molmo import Molmo


@pytest.mark.parametrize("additional_vocab_size", [None, 8])
def test_llm_parameters(additional_vocab_size):
    wte = torch.nn.Module()
    wte.embedding = torch.nn.Parameter(torch.zeros(2))
    if additional_vocab_size:
        wte.new_embedding = torch.nn.Parameter(torch.zeros(2))
    model = Molmo.__new__(Molmo)
    torch.nn.Module.__init__(model)
    model.config = SimpleNamespace(llm=SimpleNamespace(additional_vocab_size=additional_vocab_size))
    model.transformer = torch.nn.ModuleDict(dict(wte=wte))
    params = list(model.get_llm_parameters())
    assert len(params) == 1 and params[0] is wte.embedding
