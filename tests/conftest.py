"""CPU tests: run `pytest` in the repository root. No GPU and no checkpoint is needed; a few tests download the
Qwen2 tokenizer (a few MB) from the Hugging Face Hub and are skipped when it cannot be reached."""
import pytest

TOKENIZER = "Qwen/Qwen2-7B"


@pytest.fixture(scope="session")
def qwen_tokenizer():
    from huggingface_hub import hf_hub_download
    from transformers import Qwen2Tokenizer

    try:  # ask for the files first: without them the tokenizer raises a TypeError, not an OSError
        for name in ("config.json", "tokenizer_config.json", "tokenizer.json", "vocab.json", "merges.txt"):
            hf_hub_download(TOKENIZER, name)
    except OSError as e:
        pytest.skip(f"cannot load the tokenizer {TOKENIZER}: {type(e).__name__}")
    return Qwen2Tokenizer.from_pretrained(TOKENIZER)
