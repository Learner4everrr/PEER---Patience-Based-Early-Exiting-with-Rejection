#!/bin/bash
#SBATCH --nodes=1
#SBATCH -p xxx
#SBATCH --gres=gpu:a100:1
#SBATCH --mem=20g
#SBATCH --time=10:00:00
#SBATCH --mail-type=ALL
#SBATCH --mail-user=xxx@umn.edu

source ~/.bashrc
nvidia-smi

# medical_meadow_health_advice  GIT  drug_review  DDI  MIMIC

# dataset_name="MIMIC"
# num_classes=4
# python run.py \
#     --inference \
#     --model_name bert-base-uncased \
#     --dataset_name ${dataset_name} \
#     --num_classes ${num_classes} \
#     --patience 1,2,3,4,5,6,7,8,9,10,11,12 \
#     --num_epochs 15 \
#     --batch_size 64 \
#     --learning_rate 5e-5 \
#     --train


# dataset_name="medical_meadow_health_advice"
# num_classes=3

# python run.py \
#     --inference \
#     --model_name bert-base-uncased \
#     --dataset_name ${dataset_name} \
#     --num_classes ${num_classes} \
#     --patience 1,2,3,4,5,6,7,8,9,10,11,12 \
#     --num_epochs 15 \
#     --batch_size 64 \
#     --learning_rate 5e-5 \
#     --train

# dataset_name="GIT"
# num_classes=22

# python run.py \
#     --inference \
#     --model_name bert-base-uncased \
#     --dataset_name ${dataset_name} \
#     --num_classes ${num_classes} \
#     --patience 1,2,3,4,5,6,7,8,9,10,11,12 \
#     --num_epochs 15 \
#     --batch_size 64 \
#     --learning_rate 5e-5 \
#     --train


# dataset_name="drug_review"
# num_classes=2

# python run.py \
#     --inference \
#     --model_name bert-base-uncased \
#     --dataset_name ${dataset_name} \
#     --num_classes ${num_classes} \
#     --patience 1,2,3,4,5,6,7,8,9,10,11,12 \
#     --num_epochs 10 \
#     --batch_size 64 \
#     --learning_rate 5e-5 \
#     --train

# dataset_name="DDI"
# num_classes=5

# python run.py \
#     --inference \
#     --model_name bert-base-uncased \
#     --dataset_name ${dataset_name} \
#     --num_classes ${num_classes} \
#     --patience 1,2,3,4,5,6,7,8,9,10,11,12 \
#     --num_epochs 15 \
#     --batch_size 64 \
#     --learning_rate 5e-5 \
#     --train






dataset_name="MIMIC"
num_classes=4
python run.py \
    --inference \
    --model_name bert-base-uncased \
    --dataset_name ${dataset_name} \
    --num_classes ${num_classes} \
    --patience 11 \
    --num_epochs 15 \
    --batch_size 64 \
    --learning_rate 5e-5 \
    # --train