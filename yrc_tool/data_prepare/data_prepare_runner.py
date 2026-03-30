import os, random, math
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import argparse

from yaml import load, dump, Loader, Dumper
import numpy as np
from tqdm import tqdm
import torch

# ----------------------------------------------------
from torch.utils.tensorboard import SummaryWriter
from utils import init_logging, import_custom_class, save_video

import pickle
from multiprocessing import Pool, cpu_count
from functools import partial

### traj model
from omegaconf import OmegaConf
import os
import sys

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

        self.tokenizer = None
        self.text_encoder = None
        self.diffusion_model = None
        self.unet = None
        self.vae = None
        self.scheduler = None
        self.traj_model = None


    def prepare_dataset(self) -> None:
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


    def prepare_models(self):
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
        self.traj_model = self.traj_model.to(0)
        self.traj_model.requires_grad_(False)
        self.traj_model.eval()


    # 定義單個任務的處理函數（注意：需要在全域或可 pickle 的環境執行）
    def process_one_task(self, args_tuple, dataset, traj_model, save_root, n_previous):
        episode_idx, chunk_end = args_tuple
        try:
            sample = dataset.get_sample_by_episode_and_chunkend(
                episode_idx=episode_idx,
                chunk_end=chunk_end,
                memory_mode='uniform'
            )

            future_video = sample['video'][:, :, n_previous:, :, :]  # (c, v, t_future, h, w)
            bv = future_video.size(1)

            saved_count = 0
            for view_idx in range(bv):
                gt_img_v = future_video[:, view_idx, :, :, :]   # (c, t_future, h, w)
                gt_views = self.build_views(gt_img_v)           # 注意 self 在這裡不可用

                # 因為 traj_model 在主進程已載入且 eval/no_grad
                # 但多進程中需要小心 device & model share
                with torch.no_grad():
                    gt_res = traj_model.get_feature(gt_views)

                file_name = f'{episode_idx:06d}-{chunk_end:06d}-{view_idx}.pkl'
                save_path = os.path.join(save_root, file_name)

                save_data = {
                    'episode_idx': episode_idx,
                    'chunk_end': chunk_end,
                    'view_idx': view_idx,
                    'traj_info': gt_res,
                }

                with open(save_path, 'wb') as f:
                    pickle.dump(save_data, f)
                
                saved_count += 1

            return (episode_idx, chunk_end, saved_count, None)

        except Exception as e:
            err_msg = f"Error at ep{episode_idx:06d} chunk{chunk_end:06d}: {str(e)}"
            return (episode_idx, chunk_end, 0, err_msg)


    def train(self):
        print("Python path:", sys.path)
        sys.path.insert(0, '/mnt/data/nas/yangrc/project/Genie-Envisioner/data')
        import multiprocessing as mp
        mp.set_start_method('spawn', force=True)

        dataset = self.train_dataset
        save_root = "/mnt/data/oss/data/dataset/libero_trace"
        os.makedirs(save_root, exist_ok=True)
        num_workers = 2

        tasks = []
        for episode_idx in range(len(dataset)):
            episode_info = dataset.dataset[episode_idx]
            total_frames = episode_info[7]  # length

            min_chunk_end = dataset.action_chunk
            max_chunk_end = total_frames + dataset.action_chunk - 1

            for chunk_end in range(min_chunk_end, max_chunk_end + 1, 1):  # step=1 或你想要的間隔
                tasks.append((episode_idx, chunk_end))
                
        # 因為 self 不能直接傳給子進程，我們把需要的參數提出來
        n_previous = dataset.n_previous
        traj_model = self.traj_model     # 已 .to(0) & eval & no_grad

        # 建立進程池
        with Pool(processes=num_workers) as pool:
            # partial 綁定固定參數
            task_func = partial(
                self.process_one_task,
                dataset=dataset,          # 注意：dataset 必須支援 pickle 或在子進程能正常使用
                traj_model=traj_model,
                save_root=save_root,
                n_previous=n_previous
            )

            results = []
            for result in tqdm(
                pool.imap(task_func, tasks),
                total=len(tasks),
                desc="Extracting traces",
                unit="chunk"
            ):
                results.append(result)
                # 可選擇每處理一定數量就印出錯誤
                ep, ch, cnt, err = result
                if err is not None:
                    print(err)

        # 最後統計
        total_saved = sum(r[2] for r in results)
        errors = [r for r in results if r[3] is not None]
        print(f"Completed. Saved {total_saved} files. Errors: {len(errors)}")
        if errors:
            print("First few errors:")
            for e in errors[:5]:
                print(e[3])


    def build_views(self, img_tensor):
        def to_uint8(x):
            return torch.round(((x.clamp(-1, 1) + 1) / 2 * 255).clamp(0, 255))
        
        views = []
        num_t = img_tensor.shape[1]
        for t in range(num_t): 
            img_t = img_tensor[:, t:t+1, :, :]  # (3,1,h,w)
            img_t = to_uint8(img_t)
            views.append({
                "img": img_t.permute(1, 0, 2, 3).float().to(0),  # (1,3,h,w)
                "time_step": float(t) / max(1, num_t - 1),
            })
        return views


    def save(self, step, bv_idx, data):
        save_root = "/mnt/data/oss/data/dataset/libero_trace"
        file_name = f'{step}-{bv_idx}.pkl'
        save_path = os.path.join(save_root, file_name)

        with open(save_path, 'wb') as f:
            pickle.dump(data, f)

