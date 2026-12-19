# Copyright 2026 Suscom Lab, The Hong Kong University of Science and Technology (Guangzhou)
# Licensed under the Apache License, Version 2.0.
#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
"""MLU590 in-server collective over the torch_mlu cncl backend (hybrid cpu:gloo,mlu:cncl)."""
from argparse import ArgumentParser, Namespace
from pathlib import Path
import sys
sys.path.append("..")

import torch.distributed as dist


def parse_args():
    parser = ArgumentParser(description="MLU590 day-6 communication case")
    parser.add_argument("--vendor", type=str, required=True)
    parser.add_argument("--node_size", type=int, required=True)
    args, _unknown = parser.parse_known_args()
    return args


if __name__ == "__main__":
    config = parse_args()
    from drivers.utils import bootstrap_vendor
    bootstrap_vendor(config.vendor)
    from case_assets import load_case_config
    from drivers import cambricon
    from drivers.day6 import run_allreduce, run_p2p
    case_config = Namespace(**load_case_config(Path.cwd(), config.vendor))
    dist.init_process_group(backend=case_config.DIST_BACKEND)
    rank, world_size = dist.get_rank(), dist.get_world_size()
    local_rank = rank % config.node_size
    case_name = Path.cwd().name
    if case_name == 'interconnect-MPI_intraserver':
        run_allreduce(cambricon, vars(case_config), rank, world_size, local_rank)
    else:
        run_p2p(cambricon, vars(case_config), rank, world_size, local_rank)
    dist.destroy_process_group()
