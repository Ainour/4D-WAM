import os
import sys
import argparse

sys.path.insert(0, "/mnt/data/nas/yangrc/project/Genie-Envisioner")

from utils import import_custom_class

# import debugpy

# # 允许 IDE 连接到 5678 端口
# debugpy.listen(("localhost", 5679))

# print("等待调试器连接...")

# # 暂停执行，直到你按下 VS Code 的调试按钮连接上
# debugpy.wait_for_client() 

# print("调试器已连接，开始执行！")



def main():

    parser = argparse.ArgumentParser(
        description="Arguments for the main train program."
    )
    parser.add_argument('--config_file', type=str, default='/mnt/data/nas/yangrc/project/Genie-Envisioner/yrc_tool/data_prepare/config.yaml')
    parser.add_argument('--runner_class_path', type=str, default="/mnt/data/nas/yangrc/project/Genie-Envisioner/yrc_tool/data_prepare/data_prepare_runner.py")
    parser.add_argument('--runner_class', type=str, default="Trainer")
    parser.add_argument('--mode', type=str, default="train")
    parser.add_argument('--checkpoint_path', type=str, default=None, help='Path to trained checkpoint, used in inference stage only')
    parser.add_argument('--n_validation', type=int, default=1, help='num of samples to predict, used in inference stage only')
    parser.add_argument('--n_chunk_action', type=int, default=1, help='num of action chunks to predict, used in action inference stage only')
    parser.add_argument('--output_path', type=str, default=None, help='Path to save outputs, used in inference stage only')
    parser.add_argument('--domain_name', type=str, default="agibotworld", help='Domain name of the validation dataset, used in inference stage only')

    args = parser.parse_args()
    Runner = import_custom_class(
        args.runner_class, args.runner_class_path, 
    )
    
    runner = Runner(args.config_file)
    runner.prepare_dataset()
    runner.prepare_models()
    runner.train()


if __name__ == "__main__":
  
    main()
    