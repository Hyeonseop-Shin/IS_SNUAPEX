# SNUAPEX IS Project

## Step1: Train Imitation Learning Policy (DP)
```bash
python train_dp.py \
    --wandb \
    --obs_horizon 2 \
    --pred_horizon 8 \
    --output_horizon 4 \
    --num_diffusion_iters 10 \
    --batch_size 256 \
    --num_epochs 500 \
    --eval_freq 10 \
    --model_dir dp_training
```