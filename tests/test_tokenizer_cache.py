from olmo.tokenizer import DEPTH_TOKENS, TokenizerConfig


def test_depth_tokens_are_part_of_the_cache_key():
    # Needs the (public) tokenizer files of the Hub
    plain = TokenizerConfig("Qwen/Qwen2-7B").build(152064)
    depth = TokenizerConfig("Qwen/Qwen2-7B", depth_tokens=True).build(152064)
    assert len(plain.encode(DEPTH_TOKENS[5])) > 1
    assert len(depth.encode(DEPTH_TOKENS[5])) == 1
    assert TokenizerConfig("Qwen/Qwen2-7B").build(152064) is plain
