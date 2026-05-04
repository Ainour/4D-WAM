import hydra
from omegaconf import DictConfig

from fastwam.yrc_runtime import run_training
from fastwam.utils.config_resolvers import register_default_resolvers

register_default_resolvers()

# import debugpy

# # 允许 IDE 连接到 5678 端口
# debugpy.listen(("localhost", 5678))

# print("等待调试器连接...")

# # 暂停执行，直到你按下 VS Code 的调试按钮连接上
# debugpy.wait_for_client() 

# print("调试器已连接，开始执行！")


@hydra.main(config_path="../configs", config_name="train", version_base="1.3")
def main(cfg: DictConfig):
    run_training(cfg)


if __name__ == "__main__":
    main()
