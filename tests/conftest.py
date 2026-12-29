"""CPU tests: run `pytest` in the repository root. No GPU and no checkpoint is needed; a few tests download the
Qwen2 tokenizer (a few MB) from the Hugging Face Hub and are skipped when it cannot be reached."""
import pytest

TOKENIZER = "Qwen/Qwen2-7B"


@pytest.fixture(scope="session")
def qwen_tokenizer():
    from transformers import Qwen2Tokenizer

    try:
        return Qwen2Tokenizer.from_pretrained(TOKENIZER)
    except OSError as e:
        pytest.skip(f"cannot load the tokenizer {TOKENIZER}: {e}")
