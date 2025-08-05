CUDA_VISIBLE_DEVICES=0,1,2,3 \
HF_ENDPOINT="https://hf-mirror.com" \
HF_HUB_DOWNLOAD_TIMEOUT=600 \
python train.py \
  --model_name_or_path "/root/mh/models/geopixel-7b" \
  --data_path "data.txt" \
  --is_pretrained True \
  --vision_pretrained "facebook/sam2-hiera-large" \
  --train_mask_decoder True \
  --out_dim 256 \
  --ce_loss_weight 1.0 \
  --dice_loss_weight 0.5 \
  --bce_loss_weight 2.0 \
  --given_num True \
  --resolution 560 \
  --hd_num 18 \
  --batch_size 2 \
  --per_device_train_batch_size 1 \
  --gradient_accumulation_steps 10 \
  --num_train_epochs 3 \
  --learning_rate 3e-4 \
  --weight_decay 0.0 \
  --adam_beta2 0.95 \
  --warmup_steps 100 \
  --lr_scheduler_type "cosine" \
  --bf16 True \
  --fix_vit True \
  --fix_sampler False \
  --use_lora True \
  --lora_r 8 \
  --lora_alpha 16 \
  --lora_dropout 0.05 \
#  --lora_target_modules "['attention.wqkv','attention.wo','feed_forward.w1','feed_forward.w2','feed_forward.w3']" \
  --output_dir "output" \
  --logging_steps 10 \
  --logging_dir "./logs" \
  --report_to "tensorboard" \
  --save_strategy "steps" \
  --save_steps 100 \
  --save_total_limit 1 \
  --max_length 16384 \
  --deepspeed "ds_config_zero2.json" \
  --gradient_checkpointing True # 是否启用梯度检查点