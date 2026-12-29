from olmo.hf_model.molmoact.configuration_molmoact import (
    MolmoActAdapterConfig,
    MolmoActConfig,
    MolmoActLlmConfig,
    MolmoActVitConfig,
)
from olmo.hf_model.molmoact.modeling_molmoact import MolmoActForActionReasoning


def test_output_embeddings_is_the_lm_head():
    config = MolmoActConfig(
        vit_config=MolmoActVitConfig(
            hidden_size=32, intermediate_size=64, num_hidden_layers=2,
            num_attention_heads=2, num_key_value_heads=2, head_dim=16,
        ),
        adapter_config=MolmoActAdapterConfig(
            vit_layers=[-1], hidden_size=32, num_attention_heads=2, num_key_value_heads=2,
            head_dim=16, intermediate_size=64, text_hidden_size=64,
        ),
        llm_config=MolmoActLlmConfig(
            hidden_size=64, num_attention_heads=4, num_key_value_heads=2, head_dim=16,
            vocab_size=512, additional_vocab_size=16, num_hidden_layers=1, intermediate_size=128,
        ),
        image_patch_id=1,
    )
    model = MolmoActForActionReasoning(config)
    assert model.get_output_embeddings() is model.lm_head
