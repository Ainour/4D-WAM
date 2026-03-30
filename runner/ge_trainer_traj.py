import os, random, math
os.environ["TOKENIZERS_PARALLELISM"] = "false"

from pathlib import Path
from typing import Any, Dict, List

from datetime import datetime, timedelta
import argparse
import json
import importlib
# ----------------------------------------------------
import matplotlib.pyplot as plt
import matplotlib

from yaml import load, dump, Loader, Dumper
import numpy as np
from tqdm import tqdm
import torch
from torch import distributed as dist
from einops import rearrange
from copy import deepcopy
import transformers
import logging

# ----------------------------------------------------
import diffusers
from diffusers.optimization import get_scheduler
from diffusers.training_utils import (
    cast_training_params,
    compute_density_for_timestep_sampling,
    compute_loss_weighting_for_sd3,
)

# ----------------------------------------------------
from accelerate import Accelerator, DistributedType
from accelerate.logging import get_logger
from accelerate.utils import (
    DeepSpeedPlugin,
    DistributedDataParallelKwargs,
    InitProcessGroupKwargs,
    ProjectConfiguration,
    set_seed,
)

# ----------------------------------------------------
from utils.model_utils import load_condition_models, load_latent_models, load_vae_models, load_diffusion_model, count_model_parameters, unwrap_model
from utils.model_utils import forward_pass
from utils.optimizer_utils import get_optimizer
from utils.memory_utils import get_memory_statistics, free_memory

# ----------------------------------------------------
from torch.utils.tensorboard import SummaryWriter
from utils import init_logging, import_custom_class, save_video

# ----------------------------------------------------
from utils.data_utils import get_latents, get_text_conditions, gen_noise_from_condition_frame_latent, randn_tensor, apply_color_jitter_to_video

# ----------------------------------------------------
from utils.extra_utils import act_metric

LOG_LEVEL = "INFO"
# LOG_LEVEL = "DEBUG"
logger = get_logger("wm_runner")
logger.setLevel(LOG_LEVEL)


class State:
    # Training state
    seed: int = None
    model_name: str = None
    accelerator: Accelerator = None
    weight_dtype: torch.dtype = None
    train_epochs: int = None
    train_steps: int = None
    overwrote_max_train_steps: bool = False
    num_trainable_parameters: int = 0
    learning_rate: float = None
    train_batch_size: int = None
    generator: torch.Generator = None

    # Hub state
    repo_id: str = None
    # Artifacts state
    output_dir: str = None



class Trainer:

    def __init__(self, config_file, to_log=True, output_dir=None) -> None:
        
        cd = load(open(config_file, "r"), Loader=Loader)
        args = argparse.Namespace(**cd)
        args.lr = float(args.lr)
        args.epsilon = float(args.epsilon)
        args.weight_decay = float(args.weight_decay)

        self.args = args

        if output_dir is not None:
            self.args.output_dir = output_dir

        if self.args.load_weights == False:
            print('You are not loading the pretrained weights, please check the code.')
        self.state = State()

        self.tokenizer = None
        self.text_encoder = None
        self.diffusion_model = None
        self.unet = None
        self.vae = None
        self.scheduler = None
        self.traj_model = None

        self._init_distributed()
        self._init_logging()
        self._init_directories_and_repositories()

        self.state.model_name = self.args.model_name

        current_time = datetime.now()
        start_time = current_time.strftime("%Y_%m_%d_%H_%M_%S")
        if self.state.accelerator.is_main_process:

            self.save_folder = os.path.join(self.args.output_dir, start_time)
            if getattr(self.args, "sub_folder", False):
                self.save_folder = os.path.join(self.args.output_dir, self.args.sub_folder)
            os.makedirs(self.save_folder, exist_ok=True)

            args_dict = vars(deepcopy(self.args))
            for k, v in args_dict.items():
                args_dict[k] = str(v)
            with open(os.path.join(self.save_folder, 'config.json'), "w") as file:
                json.dump(args_dict, file, indent=4, sort_keys=False)
            
            if to_log:
                self.writer = SummaryWriter(log_dir=self.save_folder)
            else:
                self.writer = None

            save_folder_bytes = self.save_folder.encode()
            folder_len_tensor = torch.tensor([len(save_folder_bytes)], device=self.state.accelerator.device)
            dist.broadcast(folder_len_tensor, src=0)
            folder_tensor = torch.ByteTensor(list(save_folder_bytes)).to(self.state.accelerator.device)
            dist.broadcast(folder_tensor, src=0)
        else:
            folder_len_tensor = torch.tensor([0], device=self.state.accelerator.device)
            dist.broadcast(folder_len_tensor, src=0)
            folder_tensor = torch.empty(folder_len_tensor.item(), dtype=torch.uint8, device=self.state.accelerator.device)
            dist.broadcast(folder_tensor, src=0)
            self.save_folder = bytes(folder_tensor.tolist()).decode()

        init_logging(self.save_folder, rank=self.state.accelerator.process_index)


    def _init_distributed(self):
        logging_dir = Path(self.args.output_dir, self.args.logging_dir)
        project_config = ProjectConfiguration(project_dir=self.args.output_dir, logging_dir=logging_dir)
        ddp_kwargs = DistributedDataParallelKwargs(find_unused_parameters=True)
        init_process_group_kwargs = InitProcessGroupKwargs(
            backend="nccl", timeout=timedelta(seconds=self.args.nccl_timeout)
        )
        mixed_precision = "no" if torch.backends.mps.is_available() else self.args.mixed_precision
        report_to = None if self.args.report_to.lower() == "none" else self.args.report_to

        if getattr(self.args, "use_deepspeed", False):
            per_device_bs = self.args.batch_size
            world_size = int(os.environ.get("WORLD_SIZE", 1))  # 或 self.args.world_size
            grad_accum = self.args.gradient_accumulation_steps

            train_batch_size = per_device_bs * world_size * grad_accum
            self.args.deepspeed["train_batch_size"] = train_batch_size
            ds_plugin = DeepSpeedPlugin(
                hf_ds_config=self.args.deepspeed,
                gradient_accumulation_steps=grad_accum
            )
        else:
            ds_plugin = None

        accelerator = Accelerator(
            project_config=project_config,
            gradient_accumulation_steps=self.args.gradient_accumulation_steps,
            mixed_precision=mixed_precision,
            log_with=report_to,
            kwargs_handlers=[ddp_kwargs, init_process_group_kwargs],
            deepspeed_plugin=ds_plugin,
        )

        # Disable AMP for MPS.
        if torch.backends.mps.is_available():
            accelerator.native_amp = False

        self.state.accelerator = accelerator

        if self.args.seed is not None:
            self.state.seed = self.args.seed
            set_seed(self.args.seed)

        weight_dtype = torch.float32
        if self.state.accelerator.mixed_precision == "fp16":
            weight_dtype = torch.float16
        elif self.state.accelerator.mixed_precision == "bf16":
            weight_dtype = torch.bfloat16
            
        self.state.weight_dtype = weight_dtype


    def _init_logging(self):
        logging.basicConfig(
            format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
            datefmt="%m/%d/%Y %H:%M:%S",
            level=LOG_LEVEL,
        )
        if self.state.accelerator.is_local_main_process:
            transformers.utils.logging.set_verbosity_warning()
            diffusers.utils.logging.set_verbosity_info()
        else:
            transformers.utils.logging.set_verbosity_error()
            diffusers.utils.logging.set_verbosity_error()

        logger.info("Initialized Trainer")
        logger.info(self.state.accelerator.state, main_process_only=False)
        

    def _init_directories_and_repositories(self):
        if self.state.accelerator.is_main_process:
            self.args.output_dir = Path(self.args.output_dir)
            self.args.output_dir.mkdir(parents=True, exist_ok=True)
            self.state.output_dir = self.args.output_dir


    def prepare_dataset(self) -> None:

        logger.info(f"Training Dataset: {self.args.train_data_class}")
        local_rank = int(os.environ["LOCAL_RANK"])

        train_dataset_class = import_custom_class(
            self.args.train_data_class, self.args.train_data_class_path
        )
        self.train_dataset = train_dataset_class(**self.args.data['train'])

        self.train_dataloader = torch.utils.data.DataLoader(
            dataset=self.train_dataset,
            shuffle=True,
            batch_size=self.args.batch_size,
            num_workers=self.args.dataloader_num_workers,
            multiprocessing_context=None,
        )
        logger.info(f">>>>>>>>>>>>>Total Train Eps: {len(self.train_dataset)}<<<<<<<<<<<<<<<<<<\n")


        if 'val' in self.args.data:
            self.prepare_val_dataset()


    def prepare_val_dataset(self) -> None:
        if not hasattr(self.args, "val_data_class"):
            self.args.val_data_class = self.args.train_data_class
        logger.info(f"Validation Dataset: {self.args.val_data_class}")

        val_dataset_class = import_custom_class(
            self.args.val_data_class, self.args.val_data_class_path
        )
        self.val_dataset = val_dataset_class(**self.args.data['val'])

        self.val_index = []
        for _ in range(self.args.batch_size):
            self.val_index.append(random.randint(0, len(self.val_dataset)-1))
        if self.state.accelerator.is_main_process:
            with open(os.path.join(self.save_folder, 'idx.txt'), "w") as file:
                file.write(", ".join(map(str, self.val_index)))

        subset = torch.utils.data.Subset(self.val_dataset, self.val_index)
        self.val_dataloader = torch.utils.data.DataLoader(
            subset, batch_size=self.args.batch_size, shuffle=getattr(self.args, "val_shuffle", False)
        )
        logger.info(f">>>>>>>>>>>>>Total Validatoin Eps: {len(self.val_dataset)}<<<<<<<<<<<<<<<<<<\n")


    def prepare_models(self):

        logger.info("Initializing models")
        device = self.state.accelerator.device
        dtype = self.state.weight_dtype

        ### Load Tokenizer
        tokenizer_class = import_custom_class(
            self.args.tokenizer_class, getattr(self.args, "tokenizer_class_path", "transformers")
        )
        textenc_class = import_custom_class(
            self.args.textenc_class, getattr(self.args, "textenc_class_path", "transformers")
        )
        cond_models = load_condition_models(
            tokenizer_class, textenc_class,
            self.args.pretrained_model_name_or_path if not hasattr(self.args, "tokenizer_pretrained_model_name_or_path") else self.args.tokenizer_pretrained_model_name_or_path,
            load_weights=True
        )
        self.tokenizer, text_encoder = cond_models["tokenizer"], cond_models["text_encoder"]
        self.text_encoder = text_encoder.to(device, dtype=dtype).eval()
        self.text_uncond = get_text_conditions(self.tokenizer, self.text_encoder, prompt="")
        self.uncond_prompt_embeds = self.text_uncond['prompt_embeds']
        self.uncond_prompt_attention_mask = self.text_uncond['prompt_attention_mask']

        ### Load VAE
        vae_class = import_custom_class(
            self.args.vae_class, getattr(self.args, "vae_class_path", "transformers")
        )
        if getattr(self.args, 'vae_path', False):
            self.vae = load_vae_models(vae_class, self.args.vae_path).to(device, dtype=dtype).eval()
        else:
            self.vae = load_latent_models(vae_class, self.args.pretrained_model_name_or_path)["vae"].to(device, dtype=dtype).eval()
        if isinstance(self.vae.latents_mean, List):
            self.vae.latents_mean = torch.FloatTensor(self.vae.latents_mean)
        if isinstance(self.vae.latents_std, List):
            self.vae.latents_std = torch.FloatTensor(self.vae.latents_std)
        if self.vae is not None:
            if self.args.enable_slicing:
                self.vae.enable_slicing()
            if self.args.enable_tiling:
                self.vae.enable_tiling()
        self.SPATIAL_DOWN_RATIO = self.vae.spatial_compression_ratio
        self.TEMPORAL_DOWN_RATIO = self.vae.temporal_compression_ratio
        logger.info(f'SPATIAL_DOWN_RATIO of VAE :{self.SPATIAL_DOWN_RATIO}')
        logger.info(f'TEMPORAL_DOWN_RATIO of VAE :{self.TEMPORAL_DOWN_RATIO}')


        ### Load Diffusion Model
        diffusion_model_class = import_custom_class(
            self.args.diffusion_model_class, getattr(self.args, "diffusion_model_class_path", "transformers")
        )
        self.diffusion_model = load_diffusion_model(
            model_cls=diffusion_model_class,
            model_dir=self.args.diffusion_model['model_path'],
            load_weights=self.args.load_weights and getattr(self.args, "load_diffusion_model_weights", True),
            **self.args.diffusion_model['config']
        ).to(device, dtype=dtype)
        total_params = count_model_parameters(self.diffusion_model)
        logger.info(f'Total parameters for transformer model:{total_params}')


        ### Load Diffuser Scheduler
        diffusion_scheduler_class = import_custom_class(
            self.args.diffusion_scheduler_class, getattr(self.args, "diffusion_scheduler_class_path", "diffusers")
        )
        if hasattr(self.args, "diffusion_scheduler_args"):
            self.scheduler = diffusion_scheduler_class(**self.args.diffusion_scheduler_args)
        else:
            self.scheduler = diffusion_scheduler_class()

        ### traj model
        from omegaconf import OmegaConf
        import os
        import sys
        sys.path.insert(0, "/mnt/data/nas/yangrc/project/TraceAnything")
        from trace_anything.trace_anything_traj import TraceAnything

        def _load_cfg(cfg_path: str):
            if not os.path.isfile(cfg_path):
                raise FileNotFoundError(cfg_path)
            return OmegaConf.load(cfg_path)


        def _to_dict(x):
            # OmegaConf -> plain dict
            return OmegaConf.to_container(x, resolve=True) if not isinstance(x, dict) else x
        
        cfg = _load_cfg("/mnt/data/nas/yangrc/project/TraceAnything/configs/eval.yaml")
        net_cfg = cfg.get("model", {}).get("net", None) or cfg.get("net", None)
        
        self.traj_model = TraceAnything(
            encoder_args=_to_dict(net_cfg["encoder_args"]),
            decoder_args=_to_dict(net_cfg["decoder_args"]),
            head_args=_to_dict(net_cfg["head_args"]),
            targeting_mechanism=net_cfg.get("targeting_mechanism", "bspline_conf"),
            poly_degree=net_cfg.get("poly_degree", 10),
            whether_local=False,
        )
        self.traj_model = self.traj_model.to(self.state.accelerator.device)
        self.traj_model.requires_grad_(False)
        self.traj_model.train()

        ### Import Inference Pipeline Class
        self.pipeline_class = import_custom_class(
            self.args.pipeline_class, getattr(self.args, "pipeline_class_path", "diffusers")
        )


    def prepare_trainable_parameters(self):
        logger.info("Initializing trainable parameters")
        
        components_to_disable_grads = []
            
        for component in components_to_disable_grads:
            if component is not None:
                component.requires_grad_(False)

        if torch.backends.mps.is_available() and self.state.weight_dtype == torch.bfloat16:
            # due to pytorch#99272, MPS does not yet support bfloat16.
            raise ValueError(
                "Mixed precision training with bfloat16 is not supported on MPS. Please use fp16 (recommended) or fp32 instead."
            )

        if self.args.gradient_checkpointing:
            self.diffusion_model.enable_gradient_checkpointing()

        # Enable TF32 for faster training on Ampere GPUs: https://pytorch.org/docs/stable/notes/cuda.html#tensorfloat-32-tf32-on-ampere-devices
        if self.args.allow_tf32 and torch.cuda.is_available():
            torch.backends.cuda.matmul.allow_tf32 = True


    def prepare_optimizer(self):
        logger.info("Initializing optimizer and lr scheduler")

        train_mode = self.args.train_mode

        self.state.train_epochs = self.args.train_epochs
        self.state.train_steps = self.args.train_steps

        # Make sure the trainable params are in float32
        if self.args.mixed_precision == "fp16":
            cast_training_params([self.diffusion_model], dtype=torch.float32)

        self.state.learning_rate = self.args.lr
        if self.args.scale_lr:
            self.state.learning_rate = (
                self.state.learning_rate
                * self.args.gradient_accumulation_steps
                * self.args.batch_size
                * self.state.accelerator.num_processes
            )

        diffusion_model_trainable_params = []
        if train_mode == 'action_only':
            for name, param in self.diffusion_model.named_parameters():
                if 'action_' in name:
                    param.requires_grad = True
                    diffusion_model_trainable_params.append(param)
                else:
                    param.requires_grad = False
        elif train_mode == "video_only":
            for name, param in self.diffusion_model.named_parameters():
                if 'action_' not in name:
                    param.requires_grad = True
                    diffusion_model_trainable_params.append(param)
                else:
                    param.requires_grad = False
        elif train_mode == "all" or train_mode == 'action_full':
            for name, param in self.diffusion_model.named_parameters():
                param.requires_grad = True
                diffusion_model_trainable_params.append(param)
        else:
            raise NotImplementedError

        num_trainable_params = sum(p.numel() for p in diffusion_model_trainable_params)
        logger.info(f'Total trainable parameters: {num_trainable_params}')

        diffusion_model_parameters_with_lr = {
            "params": diffusion_model_trainable_params,
            "lr": self.state.learning_rate,
        }
        params_to_optimize = [diffusion_model_parameters_with_lr]
        self.state.num_trainable_parameters = sum(p.numel() for p in diffusion_model_trainable_params)

        optimizer = get_optimizer(
            params_to_optimize=params_to_optimize,
            optimizer_name=self.args.optimizer,
            learning_rate=self.args.lr,
            beta1=self.args.beta1,
            beta2=self.args.beta2,
            beta3=self.args.beta3,
            epsilon=self.args.epsilon,
            weight_decay=self.args.weight_decay,
            use_8bit = self.args.optimizer_8bit,
            use_torchao = self.args.optimizer_torchao,
        )

        num_update_steps_per_epoch = math.ceil(len(self.train_dataloader) / self.args.gradient_accumulation_steps)
        if self.state.train_steps is None:
            self.state.train_steps = self.state.train_epochs * num_update_steps_per_epoch
            self.state.overwrote_max_train_steps = True

        lr_scheduler = get_scheduler(
            name=self.args.lr_scheduler,
            optimizer=optimizer,
            num_warmup_steps=self.args.lr_warmup_steps * self.state.accelerator.num_processes,
            num_training_steps=self.state.train_steps * self.state.accelerator.num_processes,
            num_cycles=self.args.lr_num_cycles,
            power=self.args.lr_power,
        )

        self.optimizer = optimizer
        self.lr_scheduler = lr_scheduler
        

    def prepare_for_training(self):
        self.diffusion_model, self.optimizer, self.train_dataloader, self.lr_scheduler = self.state.accelerator.prepare(
            self.diffusion_model, self.optimizer, self.train_dataloader, self.lr_scheduler
        )


    def prepare_trackers(self):
        logger.info("Initializing trackers")
        tracker_name = self.args.tracker_name or "model_train"
        self.state.accelerator.init_trackers(tracker_name, config=self.args.__dict__)


    def train(self):
        logger.info("Starting training")
        memory_statistics = get_memory_statistics()
        logger.info(f"Memory before training start: {json.dumps(memory_statistics, indent=4)}")

        self.state.train_batch_size = (
            self.args.batch_size * self.state.accelerator.num_processes * self.args.gradient_accumulation_steps
        )
        info = {
            "trainable parameters": self.state.num_trainable_parameters,
            "total samples": len(self.train_dataset),
            "train epochs": self.state.train_epochs,
            "train steps": self.state.train_steps,
            "batches per device": self.args.batch_size,
            "total batches observed per epoch": len(self.train_dataloader),
            "train batch size": self.state.train_batch_size,
            "gradient accumulation steps": self.args.gradient_accumulation_steps,
        }
        logger.info(f"Training configuration: {json.dumps(info, indent=4)}")
        
        global_step = 0
        first_epoch = 0
        initial_global_step = 0
        progress_bar = tqdm(
            range(0, self.state.train_steps),
            initial=initial_global_step,
            desc="Training steps",
            disable=not self.state.accelerator.is_local_main_process,
        )

        accelerator = self.state.accelerator
        weight_dtype = self.state.weight_dtype
        scheduler_sigmas = self.scheduler.sigmas.clone().to(device=accelerator.device, dtype=weight_dtype)
        generator = torch.Generator(device=accelerator.device)
        if self.args.seed is not None:
            generator = generator.manual_seed(self.args.seed)
        self.state.generator = generator

        # loss spikes
        anomalies = []
        
        print(accelerator.distributed_type) # 應該印出 DistributedType.DEEPSPEED
        print(hasattr(accelerator, 'deepspeed_engine')) # True 代表是

        for epoch in range(first_epoch, self.state.train_epochs):
            logger.debug(f"Starting epoch ({epoch + 1}/{self.state.train_epochs})")

            self.diffusion_model.train()

            # 選一個有代表性的參數（通常 conv 或 linear 的 weight）
            # 這裡以第一個找到的 conv weight 為例，你也可以固定寫名字
            sample_param = None
            for name, param in self.diffusion_model.named_parameters():
                if name == "module.transformer_blocks.27.attn1.norm_q.weight":
                    sample_name = name
                    sample_param = param
                    break
                # if param.requires_grad and 'weight' in name and param.dim() >= 2:
                #     sample_param = param
                #     sample_name = name
                #     break
            
            if sample_param is not None:
                with torch.no_grad():
                    mean_before = sample_param.mean().item()
                    norm_before = sample_param.norm().item()
    
            print(f"[Step {global_step:06d}] Before update | {sample_name} | mean={mean_before:.6f}  norm={norm_before:.4f}")

            running_loss = 0.0
            for step, batch in enumerate(self.train_dataloader):
                logger.debug(f"Starting step {step + 1}")
                logs = {}
                with accelerator.accumulate([ self.diffusion_model ]):
                    
                    import time
                    start_origin = time.perf_counter()
                    
                    video = batch['video']

                    # shape: {b, c, v, t, h, w}; ranging from -1 to 1
                    video = video.to(accelerator.device, dtype=weight_dtype).contiguous()
                    batch_size, c, n_view, _, h, w = video.shape
                    video = rearrange(video, 'b c v t h w -> (b v) c t h w')

                    # here we use color jitter to the video, with different views or different batches different jitter
                    if self.args.use_color_jitter:
                        video = apply_color_jitter_to_video(video)

                    mem_size = self.args.data['train']['n_previous']
                    mem = video[:,:,:mem_size]
                    future_video = video[:,:,mem_size:]

                    if self.args.return_action:
                        future_video = future_video[:,:,:1].repeat(1,1,self.args.data['train']['chunk'],1,1)

                    # get the shape params
                    _, _, raw_frames, raw_height, raw_width = future_video.shape

                    latent_frames = raw_frames // self.TEMPORAL_DOWN_RATIO + 1 + mem_size
                    latent_height = raw_height // self.SPATIAL_DOWN_RATIO
                    latent_width = raw_width // self.SPATIAL_DOWN_RATIO

                    dropout_factor = torch.rand(batch_size).to(accelerator.device, dtype=weight_dtype)
                    dropout_mask_prompt = dropout_factor < self.args.caption_dropout_p
                    dropout_mask_prompt = dropout_mask_prompt.unsqueeze(1).unsqueeze(2)

                    mem_latents, future_video_latents = get_latents(
                        self.vae, mem, future_video
                    )

                    mem_latents = rearrange(mem_latents, '(b v m) (h w) c -> (b v) c m h w', b=batch_size, m=mem_size, h=latent_height)
                    future_video_latents = rearrange(future_video_latents, '(b v) (f h w) c -> (b v) c f h w',b=batch_size,h=latent_height,w=latent_width)
                    latents = torch.cat((mem_latents, future_video_latents), dim=2)

                    video_attention_mask = None
                    latents = rearrange(latents, 'bv c f h w -> bv (f h w) c')

                    captions = batch['caption']
                    text_conds = get_text_conditions(self.tokenizer,self.text_encoder,captions)
                    prompt_embeds = text_conds['prompt_embeds']
                    prompt_attention_mask = text_conds['prompt_attention_mask']
                    prompt_embeds = self.uncond_prompt_embeds.repeat(batch_size,1,1)*dropout_mask_prompt + \
                                    prompt_embeds*~dropout_mask_prompt

                    # These weighting schemes use a uniform timestep sampling and instead post-weight the loss
                    action_weights = compute_density_for_timestep_sampling(
                        weighting_scheme=self.args.flow_weighting_scheme,
                        batch_size=batch_size,
                        logit_mean=self.args.flow_logit_mean,
                        logit_std=self.args.flow_logit_std,
                        mode_scale=self.args.flow_mode_scale,
                    )
                    # 0-1, 0 -> most noisy, 1 -> almost clean
                    action_indices = (action_weights * self.scheduler.config.num_train_timesteps).long()
                    action_sigmas = scheduler_sigmas[action_indices]
                    action_timesteps = (action_sigmas * 1000.0).long()

                    if self.args.return_action and self.args.noisy_video:
                        weights = torch.full_like(action_weights, 0.0).unsqueeze(1).repeat(1,n_view)
                    else:
                        weights = action_weights.unsqueeze(1).repeat(1,n_view)

                    weights = rearrange(weights, 'b v -> (b v)')
                    indices = (weights * self.scheduler.config.num_train_timesteps).long()
                    sigmas = scheduler_sigmas[indices]
                    timesteps = (sigmas * 1000.0).long()

                    if self.args.return_action:
                        if getattr(self.args, "add_state", False):
                            # NOTE add states from the batch:
                            act_state = batch['state']
                            if act_state.shape[1] != 1:
                                act_state = act_state[:, mem_size-1:mem_size]
                            act_state = act_state.to(accelerator.device, dtype=weight_dtype).contiguous()
                        else:
                            act_state = None
                            

                        actions = batch['actions'][:, -self.args.data['train']['action_chunk']:].to(accelerator.device, dtype=weight_dtype).contiguous()   # shape b,t,c
                        action_dim = actions.shape[-1]

                        noise_actions = randn_tensor(actions.shape, device=accelerator.device, dtype=weight_dtype)

                        # here we get action_timesteps, shape (b,) originally, target shape (b, l) 
                        action_timesteps = action_timesteps.unsqueeze(-1).repeat(1, actions.shape[1])
                        action_ss= action_sigmas.reshape(-1, 1, 1).repeat(1, 1, actions.shape[-1])

                        noisy_actions = (1.0 - action_ss) * actions + action_ss * noise_actions

                        action_weights = compute_loss_weighting_for_sd3(
                            weighting_scheme=self.args.flow_weighting_scheme, sigmas=action_sigmas
                        ).reshape(-1, 1, 1).repeat(1, 1, actions.size(-1))
                    else:
                        actions = None
                        action_timesteps = None
                        noisy_actions = None
                        act_state = None

                    # shape:  bv, l, c and bv, l
                    noise, conditioning_mask, cond_indicator = gen_noise_from_condition_frame_latent(
                        mem_latents, latent_frames, latent_height, latent_width, noise_to_condition_frames=self.args.noise_to_first_frame
                    )  # set initial frames noise to 0
                    if self.args.pixel_wise_timestep:
                        # shape: bv, thw
                        timesteps = timesteps.unsqueeze(-1) * (1 - conditioning_mask)
                    else:
                        # shape: bv, t
                        timesteps = timesteps.unsqueeze(-1) * (1 - cond_indicator)

                    # shape: bv,1,c
                    ss = sigmas.reshape(-1, 1, 1).repeat(1, 1, latents.size(-1))
                    if self.args.return_action and self.args.noisy_video:
                        ss = torch.full_like(ss, 1.0)

                    noisy_latents = (1.0 - ss) * latents + ss * noise

                    # These weighting schemes use a uniform timestep sampling and instead post-weight the loss, shape bv,1,c
                    weights = compute_loss_weighting_for_sd3(
                        weighting_scheme=self.args.flow_weighting_scheme, sigmas=sigmas
                    ).reshape(-1, 1, 1).repeat(1, 1, latents.size(-1))

                    

                    # model_save_dir = os.path.join('/mnt/data/nas/yangrc/project/Genie-Envisioner/models/pipeline/',f'Validation_step_1')
                    # self.validate(accelerator, model_save_dir, global_step, n_view=n_view, n_chunk=1)

                    pred_all = forward_pass(
                        model=self.diffusion_model, 
                        timesteps=timesteps, 
                        noisy_latents=noisy_latents,
                        prompt_embeds=prompt_embeds, 
                        prompt_attention_mask=prompt_attention_mask,
                        num_frames=latent_frames,
                        height=latent_height,
                        width=latent_width,
                        n_view=n_view,
                        action_states=noisy_actions,
                        action_timestep=action_timesteps,
                        return_video=self.args.return_video or self.args.return_action,
                        return_action=self.args.return_action,
                        video_attention_mask=video_attention_mask,
                        history_action_state=act_state,
                        condition_mask=conditioning_mask,
                    )['latents']

                    if self.args.train_mode == 'all' or self.args.train_mode == 'video_only':
                        pred = pred_all['video']
                        target = noise - latents
                        loss_video = weights.float() * (pred.float() - target.float()).pow(2)
                        loss_video = loss_video * (1 - conditioning_mask.unsqueeze(-1).repeat(1, 1, loss_video.size(-1)))
                        # Average loss across channel dimension
                        loss_video = loss_video.mean(list(range(1, loss_video.ndim)))
                        # Average loss across batch dimension
                        loss_video = loss_video.mean()

                        # # 在計算 loss 前後加這幾行（只在 debug 時開啟）
                        # with torch.no_grad():
                        #     x0_from_direct = latents                     # ground truth x0
                        #     x0_from_pred   = noisy_latents - ss * pred   # 預測的 x0
                            
                        #     diff = (x0_from_pred - x0_from_direct).abs().mean().item()
                        #     print(f"step {global_step} | x0 reconstruction MAE: {diff:.4f}")

                        # pred是预测的noise - latents
                        x0_from_pred = noisy_latents - ss * pred
                        
                        x0_from_pred = self._unpack_latents(
                            x0_from_pred,
                            latent_frames,
                            latent_height,
                            latent_width,
                            1,
                            1,
                        )
                        pred_x0_future = x0_from_pred[:, :, mem_size:, :, :]
                        clean_frames = self.decode_to_frames(
                            pred_x0_future,
                            dtype=prompt_embeds.dtype,
                        )

                        # # 因为穿行计算太慢了，所以拼个大图试试能不能加速 # 拼大图只有一张图mask没问题
                        # save_dir = os.path.join("/mnt/data/nas/yangrc/project/Genie-Envisioner/see_image", "4x4_comparison")
                        # os.makedirs(save_dir, exist_ok=True)

                        # step_str = f"step_{global_step:07d}" if 'global_step' in locals() else "debug"

                        # # 假設我們只取未來幀的第一幀來做 4x4 對比（最常見的做法）
                        # # 如果你想拼多幀，可以再加一個時間維度的迴圈
                        # import torchvision.utils as tvu
                        # for frame_idx in range(clean_frames.size(2)):
                        #     # 1. 處理 pred（生成的未來幀）
                        #     pred_imgs = clean_frames[:4, :, frame_idx, :, :]   # [16, 3, h, w]
                        #     pred_imgs = (pred_imgs.clamp(-1, 1) + 1) / 2

                        #     # 做 4x4 grid（16張圖正好）
                        #     pred_grid = tvu.make_grid(pred_imgs, padding=0, nrow=2, normalize=False)  # [3, 4*h, 4*w]

                        #     # 轉成 [0,255] uint8 並保存
                        #     pred_grid = (pred_grid * 255).clamp(0, 255).byte().cpu()
                        #     pred_np = pred_grid.permute(1, 2, 0).numpy()
                        #     pred_pil = Image.fromarray(pred_np)
                        #     pred_pil.save(os.path.join(save_dir, f"pred_2x2_{step_str}_frame{frame_idx:03d}.png"))

                        #     # 2. 處理 gt（真實未來幀）
                        #     gt_imgs = future_video[:4, :, frame_idx, :, :]     # [16, 3, h, w]

                        #     # 同樣轉 [0,1]
                        #     gt_imgs = (gt_imgs.clamp(-1, 1) + 1) / 2

                        #     gt_grid = tvu.make_grid(gt_imgs, padding=0, nrow=2, normalize=False)
                        #     gt_grid = (gt_grid * 255).clamp(0, 255).byte().cpu()
                        #     gt_np = gt_grid.permute(1, 2, 0).numpy()
                        #     gt_pil = Image.fromarray(gt_np)
                        #     gt_pil.save(os.path.join(save_dir, f"gt_2x2_{step_str}_frame{frame_idx:03d}.png"))

                        #     print(f"已保存 4×4 對比圖：")
                        #     print(f"  Pred: {os.path.join(save_dir, f'pred_4x4_{step_str}_frame{frame_idx:03d}.png')}")
                        #     print(f"  GT  : {os.path.join(save_dir, f'gt_4x4_{step_str}_frame{frame_idx:03d}.png')}")
                        # # 因为穿行计算太慢了，所以拼个大图试试能不能加速 #


                        # pred_single = clean_frames[0]   # (v, 3, t_future, h, w) 或 (3, t_future, h, w)

                        # # 過去幀（mem 是 [-1,1] 範圍的像素）
                        # prev_single = mem[0]            # (v, 3, t_prev, h, w) 或 (3, t_prev, h, w)

                        # # 真實未來 GT（future_video 是 [-1,1]）
                        # gt_single = future_video[0]     # 同上

                        # # 保存路徑
                        # save_dir = os.path.join("/mnt/data/nas/yangrc/project/Genie-Envisioner/see_image", "train_comparison")
                        # os.makedirs(save_dir, exist_ok=True)
                        # save_path = os.path.join(
                        #     save_dir,
                        #     f"step_{global_step:07d}_comparison.mp4"
                        # )

                        # # 呼叫你定義的函數
                        # save_comparison_images_(
                        #     prev_frames=prev_single,
                        #     pred_frames=pred_single,
                        #     gt_frames=gt_single,
                        #     save_dir=save_dir,
                        #     global_step=global_step,
                        #     n_view=n_view,
                        #     normalize=True,
                        #     save_separate=False   # 改成 False 如果你想每幀都垂直拼接成一張大圖
                        # )

                        def build_views(img_tensor):
                            def to_uint8(x):
                                return torch.round(((x.clamp(-1, 1) + 1) / 2 * 255).clamp(0, 255))
                            
                            views = []
                            num_t = img_tensor.shape[1]
                            for t in range(num_t):
                                img_t = img_tensor[:, t:t+1, :, :]  # (3,1,h,w)
                                img_t = to_uint8(img_t)
                                views.append({
                                    "img": img_t.permute(1, 0, 2, 3).float(),  # (1,3,h,w)
                                    "time_step": float(t) / max(1, num_t - 1),
                                })
                            return views

                        bv = clean_frames.shape[0]
                        traj_total_loss = 0.0
                        num_valid = 0

                        # 原本通过循环一个一个调用的

                        import time

                        batch_start = time.perf_counter()

                        for bv_idx in range(bv):
                            sample_start = time.perf_counter()

                            pred_img_v = clean_frames[bv_idx]
                            gt_img_v   = future_video[bv_idx]
                            # pred_img_v = (pred_img_v.clamp(-1, 1) + 1) / 2
                            # gt_img_v   = (gt_img_v.clamp(-1, 1) + 1) / 2

                            pred_views = build_views(pred_img_v)
                            gt_views   = build_views(gt_img_v)

                            t_model_start = time.perf_counter()
                            pred_res = self.traj_model(pred_views)
                            t_pred_model = time.perf_counter() - t_model_start
                            t_model_start = time.perf_counter()
                            gt_res   = self.traj_model(gt_views)
                            t_gt_model = time.perf_counter() - t_model_start

                            t_model_total = t_pred_model + t_gt_model

                            # ──────────────────────────────────────────────
                            # Step 1: 從 ctrl_pts3d 提取靜態 mask
                            # ──────────────────────────────────────────────
                            pred_ctrl = pred_res['ctrl_pts3d']   # (poly_degree, H, W, 3)
                            gt_ctrl   = gt_res['ctrl_pts3d']     # 同上

                            # 計算每個像素位置的控制點方差（沿控制點維度）
                            pred_var = pred_ctrl.var(dim=0).mean(dim=-1)   # (H, W)
                            gt_var   = gt_ctrl.var(dim=0).mean(dim=-1)     # (H, W)

                            # 靜態判斷：方差小 → 靜態
                            pred_ctrl_var = torch.var(pred_ctrl, dim=0, unbiased=False).mean(-1)  # [H,W]
                            thr = _smart_var_threshold(pred_ctrl_var)
                            pred_static_mask = (~(pred_ctrl_var <= thr)).detach().cpu().numpy().astype(bool)

                            gt_ctrl_var = torch.var(gt_ctrl, dim=0, unbiased=False).mean(-1)  # [H,W]
                            thr = _smart_var_threshold(gt_ctrl_var)
                            gt_static_mask = (~(gt_ctrl_var <= thr)).detach().cpu().numpy().astype(bool)

                            # 共同动态點：pred 和 gt 都認為是动态的
                            # motion_mask = (pred_static_mask + gt_static_mask) > 0   # bool (H, W)

                            # ──────────────────────────────────────────────
                            # Step 2: 計算 loss，只在 motion_mask 為 True 的區域
                            # ──────────────────────────────────────────────
                            pred_pts_list = pred_res['track_pts3d']
                            gt_pts_list   = gt_res['track_pts3d']

                            t_loss_start = time.perf_counter()
                            for t in range(len(pred_pts_list)): # 感觉这里可以看情况不用循环，只使用第一帧的轨迹计算
                                pred_pts = pred_pts_list[t] * 100   # (1, H, W, 3)
                                gt_pts   = gt_pts_list[t] * 100    # (1, H, W, 3)

                                # 只計算運動區域的差異
                                # if motion_mask.sum() > 0:
                                # 展開成 (H*W, 3) 再 mask
                                # pred_flat = pred_pts.squeeze(0)[motion_mask]   # (N_motion, 3)
                                # gt_flat   = gt_pts.squeeze(0)[motion_mask]     # (N_motion, 3)
                                pred_flat = pred_pts.squeeze(0)   # (N_motion, 3)
                                gt_flat   = gt_pts.squeeze(0)     # (N_motion, 3)

                                diff = (pred_flat - gt_flat).pow(2)
                                diff_vec = pred_flat - gt_flat
                                distances = torch.norm(diff_vec, p=2, dim=-1)
                                loss_t = distances.mean()   # 或 .sum() / motion_mask.sum()

                                traj_total_loss += loss_t
                                num_valid += 1
                            t_loss_this_view = time.perf_counter() - t_loss_start
                            
                            sample_total_time = time.perf_counter() - sample_start

                        # 最終 loss
                        traj_loss = traj_total_loss / max(1, num_valid)

                        batch_total_time = time.perf_counter() - batch_start
                        origin_time = time.perf_counter() - start_origin
                        # print(f"Batch traj loss compute | samples={bv}, "
                        #     f"total_time={batch_total_time:.4f}s, "
                        #     f"avg_per_sample={batch_total_time/bv:.4f}s, "
                        #     f"traj_model_time占比約 {(t_model_total * bv / batch_total_time)*100:.1f}%" 
                        #     f"start_origin_time={origin_time:.4f}, "
                        #     f"traj_model_time占比約={(batch_total_time / origin_time)*100:.1f}%, "
                        #     f"  (pred+gt model calls)")
                    else:
                        loss_video = 0.

                    if self.args.train_mode == 'all' or self.args.train_mode == 'action_only' or self.args.train_mode == 'action_full':
                        target_action = noise_actions - actions
                        loss_action = action_weights.float() * (pred_all['action'].float() - target_action.float()).pow(2)    # shape b,l,c
                        loss_action = loss_action.mean()
                    else:
                        loss_action = 0.
                    action_loss_scale = getattr(self.args, "action_loss_scale", 1.0)

                    # with torch.autograd.detect_anomaly(check_nan=True):
                    #     self.optimizer.zero_grad(set_to_none=True)  # 推荐用 set_to_none 减少内存碎片
                    #     loss = loss_video + action_loss_scale * loss_action
                    #     loss.backward()                    # 用原生 backward
                    #     self.optimizer.step()

                    # loss = loss_video + action_loss_scale * loss_action
                    loss = loss_video + action_loss_scale * loss_action + traj_loss

                    assert torch.isnan(loss) == False, "NaN loss detected"
                    accelerator.backward(loss)
                    if accelerator.sync_gradients and accelerator.distributed_type != DistributedType.DEEPSPEED:
                        grad_norm = accelerator.clip_grad_norm_(self.diffusion_model.parameters(), self.args.max_grad_norm)
                        logs["grad_norm"] = grad_norm
                    self.optimizer.step()
                    self.lr_scheduler.step()
                    self.optimizer.zero_grad()

                    with torch.no_grad():
                        mean_after = sample_param.mean().item()
                        norm_after = sample_param.norm().item()
                    
                    print(f"[Step {global_step:06d}] After  update | {sample_name} | mean={mean_after:.6f}  norm={norm_after:.4f}")
                    print(f"  → Δmean = {mean_after - mean_before:.8f}   Δnorm = {norm_after - norm_before:.6f}\n")
                

                loss = accelerator.reduce(loss.detach(), reduction='mean')
                if self.args.train_mode == 'all' or self.args.train_mode == 'action_only' or self.args.train_mode == 'action_full':
                    loss_action = accelerator.reduce(loss_action.detach(), reduction='mean')
                if self.args.train_mode == 'all' or self.args.train_mode == 'video_only':
                    loss_video = accelerator.reduce(loss_video.detach(), reduction='mean')

                running_loss += loss.item()

                # Checks if the accelerator has performed an optimization step behind the scenes
                if accelerator.sync_gradients:
                    progress_bar.update(1)
                    global_step += 1

                logs = {"loss": loss.detach().item(), "lr": self.lr_scheduler.get_last_lr()[0], "traj_loss": traj_loss.detach().item() * 100, "loss_video": loss_video.detach().item(), "loss_action": loss_action}
                progress_bar.set_postfix(logs)
                accelerator.log(logs, step=global_step)

                if global_step >= self.state.train_steps:
                    logger.info(">>> max train step reached")
                    break

                if global_step % self.args.steps_to_log == 0:
                    if accelerator.is_main_process:
                        if self.writer is not None:
                            self.writer.add_scalar("Training Loss", loss.item(), global_step)
                            if self.args.train_mode == 'all' or self.args.train_mode == 'action_only' or self.args.train_mode == 'action_full':
                                self.writer.add_scalar("Action loss", loss_action.mean().item(), global_step)
                            if self.args.train_mode == 'all' or self.args.train_mode == 'video_only':
                                self.writer.add_scalar("Video loss", loss_video.item(), global_step)

                if global_step % self.args.steps_to_val == 0:
                    accelerator.wait_for_everyone()
                    if accelerator.is_main_process:
                        model_save_dir = os.path.join(self.save_folder,f'Validation_step_{global_step}')
                        self.validate(accelerator, model_save_dir, global_step, n_view=n_view, n_chunk=1)

                
                if global_step % self.args.steps_to_save == 0:
                    accelerator.wait_for_everyone()
                    if accelerator.is_main_process:
                        model_to_save = unwrap_model(accelerator, self.diffusion_model)
                        dtype = (
                            torch.float16
                            if self.args.mixed_precision == "fp16"
                            else torch.bfloat16
                            if self.args.mixed_precision == "bf16"
                            else torch.float32
                        )

                        model_save_dir = os.path.join(self.save_folder,f'step_{global_step}')
                        model_to_save.save_pretrained(model_save_dir, safe_serialization=True)
                        del  model_to_save
                        
            memory_statistics = get_memory_statistics()
            logger.info(f"Memory after epoch {epoch + 1}: {json.dumps(memory_statistics, indent=4)}")

            if accelerator.is_main_process and self.writer is not None:
                avg_loss = running_loss / len(self.train_dataloader)
                self.writer.add_scalar("Average Training Loss", avg_loss, epoch)

        accelerator.wait_for_everyone()
        if accelerator.is_main_process:
            self.diffusion_model = unwrap_model(accelerator, self.diffusion_model)
            dtype = (
                torch.float16
                if self.args.mixed_precision == "fp16"
                else torch.bfloat16
                if self.args.mixed_precision == "bf16"
                else torch.float32
            )

            model_save_dir = os.path.join(self.save_folder,f'step_{global_step}')
            self.diffusion_model.save_pretrained(model_save_dir, safe_serialization=True)

        del self.diffusion_model, self.scheduler
        free_memory()
        memory_statistics = get_memory_statistics()
        logger.info(f"Memory after training end: {json.dumps(memory_statistics, indent=4)}")

        accelerator.end_training()

    def _unpack_latents(self, latents: torch.Tensor, num_frames: int, height: int, width: int, patch_size: int = 1, patch_size_t: int = 1) -> torch.Tensor:
        # Packed latents of shape [B, S, D] (S is the effective video sequence length, D is the effective feature dimensions)
        # are unpacked and reshaped into a video tensor of shape [B, C, F, H, W]. This is the inverse operation of
        # what happens in the `_pack_latents` method.
        batch_size = latents.size(0)
        latents = latents.reshape(batch_size, num_frames, height, width, -1, patch_size_t, patch_size, patch_size)
        latents = latents.permute(0, 4, 1, 5, 2, 6, 3, 7).flatten(6, 7).flatten(4, 5).flatten(2, 3)
        return latents
    
    def _denormalize_latents(
        self, latents: torch.Tensor, latents_mean: torch.Tensor, latents_std: torch.Tensor, scaling_factor: float = 1.0
    ) -> torch.Tensor:
        # Denormalize latents across the channel dimension [B, C, F, H, W]
        latents_mean = latents_mean.view(1, -1, 1, 1, 1).to(latents.device, latents.dtype)
        latents_std = latents_std.view(1, -1, 1, 1, 1).to(latents.device, latents.dtype)
        latents = latents * latents_std / scaling_factor + latents_mean
        return latents

    def decode_to_frames(self, latents, dtype):
        latents = self._denormalize_latents(latents, self.vae.latents_mean, self.vae.latents_std, getattr(self.vae.config, "scaling_factor", 1.0))
        latents = latents.to(dtype)
        timestep = None

        video = self.vae.decode(latents, temb=timestep, return_dict=False)[0]

        # video = rearrange(
        #     video,
        #     "(b v) c t h w -> b v c t h w",
        #     v=2
        # )
        return video
        # return latents shape b,c,t,h,w ranging from -1 to 1
        # return video.clamp(-1, 1)

    def validate(self, accelerator, model_save_dir, global_step, n_view=1, n_chunk=30, image=None, prompt=None, cap=None, path=None, gt_actions=None, to_log=True):

        os.makedirs(model_save_dir,exist_ok=True)

        pipe = self.pipeline_class(
            self.scheduler, self.vae, self.text_encoder, self.tokenizer,
            unwrap_model(accelerator, self.diffusion_model) if accelerator is not None else self.diffusion_model
        )

        batch = next(iter(self.val_dataloader))
        image = batch['video'][:,:,:,:self.args.data['train']['n_previous']].clone()  # shape b,c,v,t,h,w 
        prompt = batch['caption']
        gt_video = batch['video']
        b, c, v, t, h, w = image.shape
        negative_prompt = ''

        batch_size = 1

        image = image[:batch_size]

        image = rearrange(image, 'b c v t h w -> (b v) c t h w')
        num_denois_steps = self.args.num_inference_step

        if self.args.return_action and getattr(self.args, "add_state", False):
            history_action_state = batch['state'][:batch_size]
            if history_action_state.shape[1] > 1:
                history_action_state = history_action_state[:, self.args.data['train']['n_previous']-1:self.args.data['train']['n_previous'], :]
            history_action_state = history_action_state.contiguous()
        else:
            history_action_state = None

        preds = pipe.infer(
            image=image,
            prompt=prompt[:batch_size],
            negative_prompt=negative_prompt,
            num_inference_steps=num_denois_steps,
            decode_timestep=0.03,
            decode_noise_scale=0.025,
            guidance_scale=1.0,
            height=h,
            width=w,
            n_view=v,
            return_action=self.args.return_action,
            n_prev=self.args.data['train']['n_previous'],
            chunk=(self.args.data['train']['chunk']-1)//self.TEMPORAL_DOWN_RATIO+1,
            return_video=self.args.return_video,
            noise_seed=42,
            action_chunk=self.args.data['train']['action_chunk'],
            history_action_state = history_action_state,
            pixel_wise_timestep = self.args.pixel_wise_timestep,
            n_chunk=n_chunk,
            action_dim=self.args.diffusion_model["config"]["action_in_channels"] if self.args.return_action else None,
        )[0]

        cap = 'Validation'
        fps = int(getattr(self.args, "basic_fps", 30) / (self.args.data['train']['action_chunk'] // self.args.data['train']['chunk']))
        save_video(rearrange(gt_video[0].data.cpu(), 'c v t h w -> c t h (v w)', v=n_view), os.path.join(model_save_dir, f'{cap}_gt.mp4'), fps=fps)

        if self.args.return_video:
            video = preds['video'].data.cpu()
            save_video(rearrange(video, '(b v) c t h w -> b c t h (v w)', v=n_view)[0], os.path.join(model_save_dir, f'{cap}.mp4'), fps=fps)

        if to_log:
            self.writer.add_text(f'step_{global_step}/{cap} prompt:', prompt[0], global_step)

        if self.args.return_action:
            # shape t, c
            gt_actions = batch['actions'][:, -self.args.data['train']['action_chunk']:]
            action_dim = gt_actions.shape[-1]

            action_logs = act_metric(
                preds['action'][:,:,:action_dim].detach().cpu().to(torch.float).numpy()[:batch_size],
                gt_actions[:,:,:action_dim].detach().cpu().to(torch.float).numpy()[:batch_size],
                prefix=cap,
                start_stop_interval=[(0,1),(1,9),(9,25),(25,self.args.data['train']['action_chunk'])]
            )

            if to_log:
                for key, value in action_logs.items():
                    self.writer.add_scalar(key, value, global_step)


# import os
# import torch
# from einops import rearrange
# import torchvision.transforms as T
# from PIL import Image
# import numpy as np

def save_comparison_images_(
    prev_frames,           # shape: (v, 3, t_prev, h, w) 或 (3, t_prev, h, w)
    pred_frames,           # shape: (v, 3, t_future, h, w) 或 (3, t_future, h, w)
    gt_frames,             # 同 pred_frames
    save_dir,              # 保存資料夾，例如 "train_comparison/step_12345"
    global_step,           # 用來命名
    n_view=1,
    normalize=True,        # 是否從 [-1,1] 轉 [0,255]
    save_separate=True,    # True: 每個部分單獨存；False: 拼接成一張大圖
):
    """
    保存三部分的圖像對比（非影片版）
    - 支持幀數不同
    - 每個時間步會生成一個資料夾，裡面放 prev / pred / gt 的圖像
    """
    os.makedirs(save_dir, exist_ok=True)

    # 轉 CPU & detach
    prev_frames = prev_frames.detach().cpu()
    pred_frames = pred_frames.detach().cpu()
    gt_frames   = gt_frames.detach().cpu()

    # 處理 batch/view 維度，取第一個樣本
    if prev_frames.dim() == 5:  # (b, v, c, t, h, w)
        prev_frames = prev_frames[0]
        pred_frames = pred_frames[0]
        gt_frames   = gt_frames[0]

    # 如果有 view 維度，先橫向拼接
    if n_view > 1 and prev_frames.dim() == 4 and prev_frames.shape[0] == n_view:
        prev_frames = rearrange(prev_frames, 'v c t h w -> c t h (v w)')
        pred_frames = rearrange(pred_frames, 'v c t h w -> c t h (v w)')
        gt_frames   = rearrange(gt_frames,   'v c t h w -> c t h (v w)')

    # 轉 [0, 255] uint8
    if normalize:
        def to_uint8(x):
            return ((x.clamp(-1, 1) + 1) / 2 * 255).clamp(0, 255).byte()
        prev_frames = to_uint8(prev_frames)
        pred_frames = to_uint8(pred_frames)
        gt_frames   = to_uint8(gt_frames)

    # 轉成 PIL 可處理的格式 (c, t, h, w) -> (t, h, w, c)
    prev_np = rearrange(prev_frames, 'c t h w -> t h w c').numpy()
    pred_np = rearrange(pred_frames, 'c t h w -> t h w c').numpy()
    gt_np   = rearrange(gt_frames,   'c t h w -> t h w c').numpy()

    # 保存每個時間步的圖像
    sub_dir = os.path.join(save_dir, f"step_{global_step:07d}")
    os.makedirs(sub_dir, exist_ok=True)

    def save_frame_array(frames_np, prefix):
        for i, frame in enumerate(frames_np):
            img = Image.fromarray(frame)
            img.save(os.path.join(sub_dir, f"{prefix}_frame_{i:03d}.png"))

    if save_separate:
        # 方式1：分別保存 prev / pred / gt 的每一幀（推薦，容易單獨查看）
        save_frame_array(prev_np, "prev")
        save_frame_array(pred_np, "pred")
        save_frame_array(gt_np,   "gt")
        print(f"已保存圖像到: {sub_dir} （prev / pred / gt 分開存）")
    else:
        # 方式2：把三部分垂直拼接成一張大圖（每幀一張）
        for i in range(max(len(prev_np), len(pred_np), len(gt_np))):
            parts = []
            # Prev
            if i < len(prev_np):
                parts.append(prev_np[i])
            else:
                parts.append(np.zeros_like(prev_np[0]))  # 墊黑圖
            # Pred
            if i < len(pred_np):
                parts.append(pred_np[i])
            else:
                parts.append(np.zeros_like(pred_np[0]))
            # GT
            if i < len(gt_np):
                parts.append(gt_np[i])
            else:
                parts.append(np.zeros_like(gt_np[0]))

            combined = np.concatenate(parts, axis=0)  # 垂直拼接
            img = Image.fromarray(combined)
            img.save(os.path.join(sub_dir, f"comparison_frame_{i:03d}.png"))

        print(f"已保存拼接對比圖像到: {sub_dir}")


import os
import torch
from einops import rearrange
import numpy as np
from PIL import Image
import cv2
import matplotlib.pyplot as plt

def save_comparison_images(
    prev_frames,           # shape: (v, 3, t_prev, h, w) 或 (3, t_prev, h, w)
    pred_frames,           # shape: (v, 3, t_future, h, w) 或 (3, t_future, h, w)
    gt_frames,             # 同 pred_frames
    pred_traj_results,     # 新增參數：traj_model(pred_views) 的輸出結果（list of dict）
    gt_traj_results,       # 新增參數：traj_model(gt_views) 的輸出結果
    save_dir,
    global_step,
    n_view=1,
    normalize=True,
    save_separate=True,
    draw_traj_on="pred",   # "pred" 或 "gt" 或 "both"，決定把軌跡畫在哪張圖上
):
    """
    保存 prev / pred / gt 圖像，並在 pred/gt 上疊加軌跡可視化
    - 支持多視角橫向拼接
    - 每個時間步生成帶軌跡的對比圖
    """
    os.makedirs(save_dir, exist_ok=True)

    # ────────────────────────────────
    # 處理 batch/view 維度，取第一個樣本
    # ────────────────────────────────
    if prev_frames.dim() == 5:  # (b, v, c, t, h, w)
        prev_frames = prev_frames[0]
        pred_frames = pred_frames[0]
        gt_frames   = gt_frames[0]
        pred_traj_results = pred_traj_results[0] if isinstance(pred_traj_results, list) else pred_traj_results
        gt_traj_results   = gt_traj_results[0]   if isinstance(gt_traj_results, list)   else gt_traj_results

    # 多視角橫向拼接
    if n_view > 1 and prev_frames.dim() == 4 and prev_frames.shape[0] == n_view:
        prev_frames = rearrange(prev_frames, 'v c t h w -> c t h (v w)')
        pred_frames = rearrange(pred_frames, 'v c t h w -> c t h (v w)')
        gt_frames   = rearrange(gt_frames,   'v c t h w -> c t h (v w)')

    # 轉 [0,255] uint8
    if normalize:
        def to_uint8(x):
            return ((x.clamp(-1, 1) + 1) / 2 * 255).clamp(0, 255).to(torch.uint8)
        prev_frames = to_uint8(prev_frames)
        pred_frames = to_uint8(pred_frames)
        gt_frames   = to_uint8(gt_frames)

    # 轉成 numpy (t, h, w, c)
    prev_np = rearrange(prev_frames, 'c t h w -> t h w c').cpu().numpy()
    pred_np = rearrange(pred_frames, 'c t h w -> t h w c').cpu().numpy()
    gt_np   = rearrange(gt_frames,   'c t h w -> t h w c').cpu().numpy()

    sub_dir = os.path.join(save_dir, f"step_{global_step:07d}")
    os.makedirs(sub_dir, exist_ok=True)

    # ────────────────────────────────
    # 軌跡可視化函數（疊加到單張圖上）
    # ────────────────────────────────
    def overlay_trajectory(base_img_np, traj_res, frame_idx, color=(0, 255, 0), radius=3):
        """
        在 base_img_np (H,W,3) 上畫軌跡（用 x,y 投影）
        """
        img = base_img_np.copy()
        H, W = img.shape[:2]

        if 'track_pts3d' not in traj_res:
            return img

        # 取當前時間步的軌跡點 (1, H, W, 3) → (H, W, 3)
        pts_t = traj_res['track_pts3d'][frame_idx].squeeze(0).cpu().numpy()  # (H, W, 3)

        # 假設 x,y 在 [0,1] 範圍，轉像素座標
        x = (pts_t[..., 0] * W).astype(int).clip(0, W-1)
        y = (pts_t[..., 1] * H).astype(int).clip(0, H-1)

        # 每隔幾個像素畫一個點，避免太密
        step = 8
        for yy in range(0, H, step):
            for xx in range(0, W, step):
                px, py = x[yy, xx], y[yy, xx]
                cv2.circle(img, (px, py), radius, color, -1)

        return img

    # ────────────────────────────────
    # 保存邏輯（帶軌跡）
    # ────────────────────────────────
    max_t = max(len(prev_np), len(pred_np), len(gt_np))
    for i in range(max_t):
        parts = []

        # Prev（沒有軌跡）
        prev_img = prev_np[i] if i < len(prev_np) else np.zeros_like(prev_np[0])
        parts.append(prev_img)

        # Pred（可選擇畫軌跡）
        pred_img = pred_np[i] if i < len(pred_np) else np.zeros_like(pred_np[0])
        if draw_traj_on in ["pred", "both"] and i < len(pred_traj_results):
            pred_img = overlay_trajectory(pred_img, pred_traj_results, i, color=(0, 255, 0))  # 綠色
        parts.append(pred_img)

        # GT（可選擇畫軌跡）
        gt_img = gt_np[i] if i < len(gt_np) else np.zeros_like(gt_np[0])
        if draw_traj_on in ["gt", "both"] and i < len(gt_traj_results):
            gt_img = overlay_trajectory(gt_img, gt_traj_results, i, color=(255, 0, 0))  # 紅色
        parts.append(gt_img)

        # 垂直拼接
        combined = np.concatenate(parts, axis=0)  # (3*H, W, 3)
        Image.fromarray(combined).save(os.path.join(sub_dir, f"comparison_traj_frame_{i:03d}.png"))

    # 同時保存獨立幀（可選）
    if save_separate:
        for prefix, arr in [("prev", prev_np), ("pred", pred_np), ("gt", gt_np)]:
            for i, frame in enumerate(arr):
                Image.fromarray(frame).save(os.path.join(sub_dir, f"{prefix}_frame_{i:03d}.png"))

    print(f"已保存帶軌跡對比圖像到: {sub_dir}")


def _otsu_threshold_from_hist(hist: np.ndarray, bin_edges: np.ndarray) -> float | None:
    total = hist.sum()
    if total <= 0:
        return None
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2.0
    w1 = np.cumsum(hist)
    w2 = total - w1
    sum_total = (hist * bin_centers).sum()
    sumB = np.cumsum(hist * bin_centers)
    valid = (w1 > 0) & (w2 > 0)
    if not np.any(valid):
        return None
    m1 = sumB[valid] / w1[valid]
    m2 = (sum_total - sumB[valid]) / w2[valid]
    between = w1[valid] * w2[valid] * (m1 - m2) ** 2
    idx = np.argmax(between)
    return float(bin_centers[valid][idx])


def _smart_var_threshold(var_map_t: torch.Tensor) -> float:
    var_np = var_map_t.detach().float().cpu().numpy()
    
    # 關鍵防護：把 NaN/Inf/負值夾到 0
    var_np = np.nan_to_num(var_np, nan=0.0, posinf=0.0, neginf=0.0)
    var_np = np.maximum(var_np, 0.0)  # 強制 ≥ 0
    
    v = np.log(var_np + 1e-8)  # 1e-8 或 1e-9 都可以
    
    hist, bin_edges = np.histogram(v, bins=256)
    thr_log = _otsu_threshold_from_hist(hist, bin_edges)
    
    if thr_log is None or not np.isfinite(thr_log):
        q65 = float(np.quantile(var_np, 0.65))
        q80 = float(np.quantile(var_np, 0.80))
        return 0.5 * (q65 + q80)
    
    thr_var = float(np.exp(thr_log))
    q40 = float(np.quantile(var_np, 0.40))
    q95 = float(np.quantile(var_np, 0.95))
    return max(q40, min(q95, thr_var))

def distance_compute(positions):
    pos = torch.stack(positions, dim=0)          # shape: [9,1,256,256,3]

    # 去掉 batch 维度，变成 [9,256,256,3]
    pos = pos.squeeze(1)                         # [9, h, w, 3]

    # 计算相邻帧之间的位移向量
    diff = pos[1:] - pos[:-1]                    # [8, h, w, 3]

    # 每段的欧氏距离
    segment_lengths = torch.norm(diff, dim=-1)   # [8, h, w]

    # 每个像素的总路径长度
    total_distance = segment_lengths.sum(dim=0)
    return total_distance