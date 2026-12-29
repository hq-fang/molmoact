import pytest
import torch
import torch.nn.functional as F

from olmo.hf_model.molmoact.modeling_molmoact import MolmoActEmbedding


def test_lookup_and_gradients_equal_the_joined_table():
    torch.manual_seed(0)
    emb = MolmoActEmbedding(50, 6, 8)
    torch.nn.init.normal_(emb.embedding)
    torch.nn.init.normal_(emb.new_embedding)
    x = torch.randint(0, 56, (3, 40))
    x[0, :4] = torch.tensor([0, 49, 50, 55])
    weight = torch.randn(3, 40, 8)

    out = emb(x)
    (out * weight).sum().backward()
    got = torch.cat([emb.embedding.grad, emb.new_embedding.grad])

    table = torch.cat([emb.embedding, emb.new_embedding]).detach().requires_grad_()
    expected = F.embedding(x, table)
    (expected * weight).sum().backward()

    assert torch.equal(out, expected)
    assert torch.allclose(got, table.grad)


def test_an_id_outside_both_tables_is_refused():
    with pytest.raises(IndexError):
        MolmoActEmbedding(50, 6, 8)(torch.tensor([[56]]))


def test_a_model_without_added_tokens():
    emb = MolmoActEmbedding(50, 0, 8)
    torch.nn.init.normal_(emb.embedding)
    x = torch.tensor([[0, 5, 49]])
    assert torch.equal(emb(x), emb.embedding[x])
