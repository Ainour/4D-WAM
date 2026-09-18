import logging
from pathlib import Path

import hydra
import torch
from omegaconf import DictConfig, OmegaConf

from fastwam.perceiver_vae_trainer import PerceiverVAETrainer
from fastwam.utils.config_resolvers import register_default_resolvers
from fastwam.utils.logging_config import setup_logging
from fastwam.yrc_runtime import build_datasets
from fastwam.utils import misc

register_default_resolvers()


@hydra.main(config_path="../configs", config_name="train", version_base="1.3")
def main(cfg: DictConfig):
    setup_logging(
        log_level=logging.INFO,
        is_main_process=torch.distributed.get_rank() == 0 if torch.distributed.is_initialized() else True,
    )
    misc.register_work_dir(cfg.output_dir)
    Path(cfg.output_dir).mkdir(parents=True, exist_ok=True)

    train_ds, val_ds = build_datasets(cfg.data)
    trainer = PerceiverVAETrainer(train_dataset=train_ds, val_dataset=val_ds, cfg=cfg)
    trainer.train()


if __name__ == "__main__":
    main()
