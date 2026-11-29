'''
Author: EasonZhang
Date: 2024-06-28 19:30:20
LastEditors: Easonyesheng preacher@sjtu.edu.cn
LastEditTime: 2025-09-17 14:25:44
FilePath: /SA2M/hydra-mesa/metric/eval_ratios.py
Description: scripts for evaluation of ratios

Copyright (c) 2024 by EasonZhang, All Rights Reserved. 
'''

import os
import sys
import argparse

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
sys.path.append(REPO_ROOT)

import numpy as np
from loguru import logger

from metric.Evaluation import AMEval, PoseAUCEval, TimeEval, MMAEval

parser = argparse.ArgumentParser(description='Aggregate A2PM benchmark results.')
parser.add_argument('--root_path', default=os.path.join(REPO_ROOT, 'res'),
                    help='folder containing the result folders, i.e. ${exp_root_path}/res in scripts/*.sh '
                         '(default: <repo>/res)')
parser.add_argument('--root_folder', required=True,
                    help='result folder name, i.e. ${project_name}-res in scripts/*.sh, '
                         'e.g. dmesa-dkm-md-eval-res, mesa-f-mast3r-sn-eval-res, dmesa-eloftr-sn-eval-res')
args = parser.parse_args()

root_path = args.root_path
root_folder = args.root_folder

if not os.path.isdir(os.path.join(root_path, root_folder)):
    sys.exit(f"Result folder not found: {os.path.join(root_path, root_folder)}")

baseline_name = 'pm'
challenger_name = 'a2pm'
folder_name = 'ratios'
phis = ['0.5', '2.0', '3.0', '3.5', '5.0']



log_folder = f"{root_path}/{root_folder}"
logger.add(f"{log_folder}/AMEval/res.log", rotation="500 MB", level="INFO", retention="10 days")

# Pose Error Eval
# specific
output_path = os.path.join(root_path, root_folder, folder_name)

pose_eval_cfg = {
    'root_path': os.path.join(root_path, root_folder),
    'folder_name': folder_name,
    'baseline_name': baseline_name,
    'challenger_name': challenger_name,
    'phi_list': phis,
    'output_path': output_path,
}

pose_eval = PoseAUCEval(pose_eval_cfg)
pose_eval.run()


# AMEval
try:
    am_name = 'am'
    gam_name = 'gam'
    AMP_Thd = [0.6, 0.7, 0.8]
    res_folder = 'ratios'

    am_eval_cfg = {
        'root_path': os.path.join(root_path, root_folder),
        'name': am_name,
        'AMP_Thd': AMP_Thd,
    }

    am_eval = AMEval(am_eval_cfg)
    am_eval.run_AMEval()

    for phi in phis:
        am_eval_cfg['name'] = f'{am_name}+{gam_name}-{phi}'
        am_eval = AMEval(am_eval_cfg)
        am_eval.run_AMEval()
except Exception as e:
    logger.error(f"AMEval failed: {e}")
    