"""Actions written as text by preprocess/ must be read back by parse_action of the Hugging Face model."""
import importlib
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from olmo.hf_model.molmoact.configuration_molmoact import (
    MolmoActAdapterConfig, MolmoActConfig, MolmoActLlmConfig, MolmoActVitConfig,
)
from olmo.hf_model.molmoact.modeling_molmoact import MolmoActForActionReasoning, extract_action_token_lists

PREPROCESS = Path(__file__).resolve().parents[1] / "preprocess"
Q01 = [-0.03, -0.04, -0.05, -0.1, -0.2, -0.3, 0.0]
Q99 = [0.05, 0.04, 0.03, 0.1, 0.1, 0.4, 1.0]
STATS = {"action": {"q01": Q01, "q99": Q99, "mask": [True] * 6 + [False]}}
HALF_BIN = 1 / 255  # half of the distance between two of the 256 bin edges in [-1, 1]


@pytest.fixture
def action_processor(monkeypatch, qwen_tokenizer):
    """ActionProcessor without the depth and pointing models that its module imports."""
    for name, attribute in [
        ("depth_anything_v2.dpt", "DepthAnythingV2"), ("models.VQVAE", "VQVAE"), ("vqvae", "VQVAE"),
        ("line_utils", "point_at_gripper"),
    ]:
        if "." in name:
            monkeypatch.setitem(sys.modules, name.split(".")[0], types.ModuleType(name.split(".")[0]))
        module = types.ModuleType(name)
        setattr(module, attribute, None)
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.syspath_prepend(str(PREPROCESS))
    monkeypatch.delitem(sys.modules, "processors", raising=False)
    processor = importlib.import_module("processors").ActionProcessor()
    processor.stats = STATS
    yield processor
    sys.modules.pop("processors", None)


@pytest.fixture(scope="module")
def model():
    """A randomly initialised MolmoAct with one small layer per tower."""
    small = dict(num_attention_heads=2, num_key_value_heads=2, head_dim=8, intermediate_size=32)
    return MolmoActForActionReasoning(MolmoActConfig(
        vit_config=MolmoActVitConfig(hidden_size=16, num_hidden_layers=1, **small),
        adapter_config=MolmoActAdapterConfig(vit_layers=(-1,), hidden_size=16, text_hidden_size=16, **small),
        llm_config=MolmoActLlmConfig(hidden_size=16, num_hidden_layers=1, vocab_size=256, additional_vocab_size=8, **small),
        norm_stats={"data": STATS},
    ))


def test_every_action_token_survives_the_text_format(qwen_tokenizer):
    ids = [qwen_tokenizer.vocab_size - level for level in range(1, 257)]
    tokens = qwen_tokenizer.convert_ids_to_tokens(ids)
    assert len(set(tokens)) == 256
    for token, token_id in zip(tokens, ids):
        # the parser only reads groups with at least one non-ASCII token, so repeat the token alone
        assert extract_action_token_lists("[" + ", ".join([token] * 7) + "]", only_len=7) == [[token] * 7], token_id
        assert qwen_tokenizer.convert_tokens_to_ids(token) == token_id


def test_round_trip_is_within_half_a_bin(action_processor, model):
    q01, q99 = np.array(Q01), np.array(Q99)
    rng = np.random.default_rng(0)
    actions = q01 + (q99 - q01) * rng.random((200, 7))
    actions[:, 6] = rng.integers(0, 2, 200)
    limit = 0.5 * (q99 - q01)[:6] * HALF_BIN + 1e-6
    for action in actions:
        text = action_processor.process_action(action)["tokenized_action"]
        (parsed,) = model.parse_action(text, unnorm_key="data")
        assert (np.abs(np.array(parsed[:6]) - action[:6]) <= limit).all()
        # The gripper is stored inverted and is not un-normalised: the caller has to undo the inversion.
        assert parsed[6] == pytest.approx(1 - action[6], abs=HALF_BIN + 1e-6)


def test_actions_outside_the_quantiles_are_clipped(action_processor, model):
    text = action_processor.process_action([9.0] * 6 + [1.0])["tokenized_action"]
    (parsed,) = model.parse_action(text)
    width = np.array(Q99) - np.array(Q01)
    np.testing.assert_allclose(parsed[:6], Q99[:6], atol=0.5 * width.max() * HALF_BIN + 1e-6)


def test_action_chunk(action_processor, model):
    steps = [action_processor.tokenize_action(np.full(7, value)) for value in (-1.0, 0.0, 1.0)]
    first, _, last = action_processor.chunk_actions(steps)
    text = f"The action that the robot should take is {first}."
    parsed = np.array(model.parse_action(text))
    assert parsed.shape == (8, 7)
    np.testing.assert_allclose(parsed[2:], np.repeat(parsed[2:3], 6, axis=0))  # padded with the last action
    assert (np.diff(parsed[:3], axis=0) > 0).all()
    np.testing.assert_allclose(model.parse_action(last), np.repeat(parsed[2:3], 8, axis=0))
