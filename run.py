import numpy as np
import torch
import argparse
import os

from src import config
from src.slam import SLAM
from src.utils.datasets import get_dataset
from time import gmtime, strftime
from colorama import Fore,Style
from torch.utils.tensorboard import SummaryWriter

import random
def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, help='Path to config file.')
    parser.add_argument('--seed', type=int, choices=(43, 44, 45))
    parser.add_argument('--max-frames', type=int)
    parser.add_argument('--output', type=str)
    args = parser.parse_args()

    torch.multiprocessing.set_start_method('spawn')

    cfg = config.load_config(args.config)
    if args.seed is not None:
        cfg['setup_seed'] = args.seed
    if args.max_frames is not None:
        cfg['max_frames'] = args.max_frames
    if args.output is not None:
        cfg['data']['output'] = args.output
    from src.flow_droid.mapping.u2d_runtime import validate_config
    validate_config(cfg)
    setup_seed(cfg['setup_seed'])
    if cfg['fast_mode'] and cfg['mapping'].get('backend') != 'flow4d':
        # Force the final refine iterations to be 3000 if in fast mode
        cfg['mapping']['final_refine_iters'] = 3000

    output_dir = cfg['data']['output']
    output_dir = output_dir+f"/{cfg['scene']}"
    from src.flow_droid.mapping.u2d_runtime import validate_output
    validate_output(cfg, output_dir)

    # clean the rerun_stream.rrd
    if os.path.exists(f"{output_dir}/rerun_stream.rrd"):
        os.remove(f"{output_dir}/rerun_stream.rrd")

    start_time = strftime("%Y-%m-%d %H:%M:%S", gmtime())
    start_info = "-"*30+Fore.YELLOW+\
                 f"\nStart WildGS-SLAM at {start_time},\n"+Style.RESET_ALL+ \
                 f"   scene: {cfg['dataset']}-{cfg['scene']},\n" \
                 f"   output: {output_dir}\n"+ \
                 "-"*30
    print(start_info)
    
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    config.save_config(cfg, f'{output_dir}/cfg.yaml')

    dataset = get_dataset(cfg)

    slam = SLAM(cfg,dataset)
    slam.run()

    end_time = strftime("%Y-%m-%d %H:%M:%S", gmtime())
    print("-"*30+Fore.LIGHTRED_EX+f"\nWildGS-SLAM finishes!\n"+Style.RESET_ALL+f"{end_time}\n"+"-"*30)

