import pytest

from olmo.tokenizer import DEPTH_TOKENS, EXTRA_TOKENS, build_tokenizer, get_special_token_ids

from .conftest import TOKENIZER

EMBEDDING_SIZE = 152064  # rows of the Qwen2-7B embedding matrix; the vocabulary is smaller


@pytest.mark.parametrize("depth_tokens", [False, True])
def test_extra_tokens_follow_the_embedding_matrix(qwen_tokenizer, depth_tokens):
    wrapper = build_tokenizer(TOKENIZER, pad_tokenizer_to=EMBEDDING_SIZE, depth_tokens=depth_tokens, memory_cache={})
    ids = get_special_token_ids(wrapper)
    assert ids == {token: EMBEDDING_SIZE + i for i, token in enumerate(EXTRA_TOKENS)}
    assert wrapper.vocab_size() == EMBEDDING_SIZE + len(EXTRA_TOKENS)


def test_depth_tokens(qwen_tokenizer):
    wrapper = build_tokenizer(TOKENIZER, pad_tokenizer_to=EMBEDDING_SIZE, depth_tokens=True, memory_cache={})
    codes = [f"<DEPTH_{code}>" for code in range(128)]  # one per entry of the depth codebook
    assert DEPTH_TOKENS == ["<DEPTH_START>", "<DEPTH_END>"] + codes
    ids = wrapper.encode("".join(DEPTH_TOKENS))
    assert ids == list(range(len(qwen_tokenizer), len(qwen_tokenizer) + len(DEPTH_TOKENS)))
    # action tokens are the last 256 ids of the base vocabulary
    assert not set(ids) & {qwen_tokenizer.vocab_size - level for level in range(1, 257)}
    assert max(ids) < EMBEDDING_SIZE
    assert wrapper.decode(ids) == "".join(DEPTH_TOKENS)
