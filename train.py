import os
import os.path as op
import torch
import numpy as np
import random
import time
import gc

from datasets import build_dataloader
from processor.processor import do_train
from utils.checkpoint import Checkpointer
from utils.iotools import save_train_configs
from utils.logger import setup_logger
from solver import build_optimizer, build_lr_scheduler
from model import build_model
from utils.metrics import Evaluator
from utils.options import get_args
from utils.comm import get_rank, synchronize

from torch.utils.data import DataLoader, Subset
# 引入 Sampler，用于重建 Loader
from datasets.sampler import RandomIdentitySampler
from datasets.sampler_ddp import RandomIdentitySampler_DDP


def set_seed(seed=0):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = True


if __name__ == '__main__':
    args = get_args()
    set_seed(1+get_rank())
    name = args.name

    num_gpus = int(os.environ["WORLD_SIZE"]) if "WORLD_SIZE" in os.environ else 1
    args.distributed = num_gpus > 1

    if args.distributed:
        torch.cuda.set_device(args.local_rank)
        torch.distributed.init_process_group(backend="nccl", init_method="env://")
        synchronize()
    
    device = "cuda"
    cur_time = time.strftime("%Y%m%d_%H%M%S", time.localtime())
    args.output_dir = op.join(args.output_dir, args.dataset_name, f'{cur_time}_{name}')
    logger = setup_logger('IRRA', save_dir=args.output_dir, if_train=args.training, distributed_rank=get_rank())
    logger.info("Using {} GPUs".format(num_gpus))
    logger.info(str(args).replace(',', '\n'))
    save_train_configs(args.output_dir, args)

    # get image-text pair datasets dataloader
    train_loader, val_img_loader, val_txt_loader, num_classes = build_dataloader(args)
    data_ratio = getattr(args, 'data_ratio', 1.0)
    if data_ratio < 1.0:
        logger.info(f"Refining train_loader with data_ratio: {data_ratio}")
        
        # [步骤 A] 提取必要属性
        full_dataset = train_loader.dataset
        collate_fn = train_loader.collate_fn
        num_workers = train_loader.num_workers
        
        # 尝试获取原始数据列表
        raw_data_source = None
        if hasattr(full_dataset, 'dataset'):
            raw_data_source = full_dataset.dataset
        
        # [步骤 B] 销毁旧 Loader 释放内存 (关键步骤)
        del train_loader
        gc.collect()
        
        # [步骤 C] 计算索引和切分
        seed = 42
        rng = np.random.RandomState(seed)
        total_samples = len(full_dataset)
        num_keep = int(total_samples * data_ratio)
        indices = rng.permutation(total_samples)[:num_keep]
        
        sub_dataset = Subset(full_dataset, indices)
        
        if raw_data_source:
            sub_data_source = [raw_data_source[i] for i in indices]
        else:
            sub_data_source = sub_dataset

        # [步骤 D] 重建 Sampler
        if args.distributed:
            new_sampler = RandomIdentitySampler_DDP(sub_data_source, args.batch_size, args.num_instance)
            mini_batch_size = args.batch_size // int(os.environ.get("WORLD_SIZE", 1))
            batch_sampler = torch.utils.data.sampler.BatchSampler(new_sampler, mini_batch_size, True)
            sampler = None
        else:
            new_sampler = RandomIdentitySampler(sub_data_source, args.batch_size, args.num_instance)
            batch_sampler = None
            sampler = new_sampler

        # [步骤 E] 构建新 Loader
        train_loader = DataLoader(
            sub_dataset,
            batch_size=args.batch_size if not args.distributed else 1,
            sampler=sampler,
            batch_sampler=batch_sampler,
            num_workers=num_workers,
            collate_fn=collate_fn,
            pin_memory=True
        )
        logger.info(f"New train_loader built. Samples: {len(sub_dataset)}")

    model = build_model(args, num_classes)
    logger.info('Total params: %2.fM' % (sum(p.numel() for p in model.parameters()) / 1000000.0))
    model.to(device)

    if args.distributed:
        model = torch.nn.parallel.DistributedDataParallel(
            model,
            device_ids=[args.local_rank],
            output_device=args.local_rank,
            # this should be removed if we update BatchNorm stats
            broadcast_buffers=False,
        )
    optimizer = build_optimizer(args, model)
    scheduler = build_lr_scheduler(args, optimizer)

    is_master = get_rank() == 0
    checkpointer = Checkpointer(model, optimizer, scheduler, args.output_dir, is_master)
    evaluator = Evaluator(val_img_loader, val_txt_loader)

    start_epoch = 1
    if args.resume:
        checkpoint = checkpointer.resume(args.resume_ckpt_file)
        start_epoch = checkpoint['epoch']

    do_train(start_epoch, args, model, train_loader, evaluator, optimizer, scheduler, checkpointer)