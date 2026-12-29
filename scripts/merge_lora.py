import argparse
import os
import logging

import torch

from olmo.models.molmo.molmo import Molmo, MolmoConfig
from olmo.train.checkpointer import load_model_state, save_unsharded
from olmo.util import (
    prepare_cli_environment,
    resource_path
)

from olmo.train.trainer_config import TrainConfig

from peft import PeftModel


logger = logging.getLogger(__name__)


def convert_checkpoint(checkpoint_dir: str, lora_dir: str, output_dir: str) -> None:
    # The trainer saves the adapter in `<checkpoint>-lora`, the config is in `<checkpoint>`
    lora_dir = lora_dir.rstrip("/")
    if not lora_dir.endswith("-lora"):
        raise ValueError(f"Expected the path of a LoRA checkpoint, `<checkpoint>-lora`, got {lora_dir}")
    config_dir = lora_dir[:-len("-lora")]
    logger.info(f"Loading model config from {config_dir}")
    config_path = resource_path(config_dir, "config.yaml")
    config: TrainConfig = TrainConfig.load(config_path)
    # model_config: MolmoConfig = MolmoConfig.load(config_path, key="model", validate_paths=False)
    model_config = config.model


    logger.info(f"Loading model checkpoint from {checkpoint_dir}")
    with torch.device("meta"):
        model: Molmo = model_config.build_model()
    model.to_empty(device=torch.device("cpu"))
    load_model_state(checkpoint_dir, model)

    logger.info(f"Merging...")
    lora_model = PeftModel.from_pretrained(model, lora_dir)
    # print(lora_model)
    # print(lora_model.base_model.model.transformer.blocks[0].attn_out.lora_B['default'].weight)
    merged = lora_model.merge_and_unload()

    logger.info(f"Saving model config and merged checkpoint to {output_dir}")
    save_unsharded(output_dir, model, None, config, True)

    logger.info(f"Completed")


def main():
    parser = argparse.ArgumentParser(
        description="Merges a LoRA adapter into its base model and saves the result as an unsharded checkpoint."
    )
    parser.add_argument(
        "--base_dir",
        help="Location of the base model that the adapter was trained on.",
    )
    parser.add_argument(
        "--lora_dir",
        help="Location of the adapter, `<checkpoint>-lora`; `<checkpoint>` has to be next to it.",
    )
    parser.add_argument(
        "--output_dir",
        help="Location to save the merged checkpoint.",
    )
    args = parser.parse_args()
    prepare_cli_environment()
    convert_checkpoint(args.base_dir, args.lora_dir, args.output_dir)


if __name__ == "__main__":
    main()