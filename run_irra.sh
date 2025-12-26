#!/bin/bash
# DATASET_NAME="CUHK-PEDES"

# NCCL_P2P_DISABLE=1 \
# CUDA_VISIBLE_DEVICES=4 \
# python train.py \
# --name iira \
# --img_aug \
# --batch_size 128 \
# --MLM \
# --dataset_name $DATASET_NAME \
# --loss_names 'sdm+mlm+id' \
# --num_epoch 60 \
# --lr 0.0001 \
# --output_dir 'logs/saipv2/vit_tiny_ViTkd_align_path-B_lup1m_pre' 
# --resume_ckpt_file 'logs/vit_tiny_path_kd_pre_reproduce/CUHK-PEDES/20250511_124141_iira/best.pth'
# --output_dir 'logs/saipv2/vit_tiny_cls_atten_patch_align_path_lup1m_pre' \

### vit_tiny
# DATASET_NAME="CUHK-PEDES"
DATASET_NAME="ICFG-PEDES"

# NCCL_P2P_DISABLE=1 \
# CUDA_VISIBLE_DEVICES=0 \
# python train.py \
# --name irra \
# --img_aug \
# --batch_size 64 \
# --MLM \
# --dataset_name $DATASET_NAME \
# --root_dir 'data' \
# --loss_names 'sdm+mlm+id' \
# --num_epoch 60 \
# --lr 0.0001 \
# --backbone_type 'vit_tiny' \
# --output_dir 'logs/vit_tiny' \
# --data_ratio 0.5

##多卡训练
DATASET_NAME="ICFG-PEDES"
NCCL_P2P_DISABLE=1 \
CUDA_VISIBLE_DEVICES=4,5,6 \
python -m torch.distributed.launch --nproc_per_node=3 train.py \
--name iira \
--img_aug \
--batch_size 64 \
--MLM \
--dataset_name $DATASET_NAME \
--root_dir 'data' \
--loss_names 'sdm+mlm+id' \
--num_epoch 60 \
--lr 0.0001 \
--output_dir 'logs/vit_tiny_multi_gpu'


#--output_dir 'logs/saipv2/vit_tiny_ViTkd_align_path-B_lup1m_pre' 
# --resume_ckpt_file 'logs/saipv2/vit_tiny_cls_atten_patch_moe_align_path_lup1m_pre/ICFG-PEDES/20250511_124524_iira/best.pth'

# ### starnet_s3
# DATASET_NAME="CUHK-PEDES"
# DATASET_NAME="ICFG-PEDES"

# NCCL_P2P_DISABLE=1 \
# CUDA_VISIBLE_DEVICES=6 \
# python train.py \
# --name irra \
# --img_aug \
# --batch_size 64 \
# --MLM \
# --dataset_name $DATASET_NAME \
# --root_dir 'data' \
# --loss_names 'sdm+mlm+id' \
# --num_epoch 60 \
# --lr 0.0001 \
# --output_dir 'logs/kd_starnet_s3' \
# --data_ratio 0.5

# ### tinyvit_5m
#DATASET_NAME="CUHK-PEDES"
# DATASET_NAME="ICFG-PEDES"

# NCCL_P2P_DISABLE=1 \
# CUDA_VISIBLE_DEVICES=3 \
# python train.py \
# --name irra \
# --img_aug \
# --batch_size 64 \
# --MLM \
# --dataset_name $DATASET_NAME \
# --root_dir 'data' \
# --loss_names 'sdm+mlm+id' \
# --num_epoch 60 \
# --lr 0.0001 \
# --output_dir 'logs/kd_tinyvit_5m' 
# --data_ratio 0.5