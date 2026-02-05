CUDA_VISIBLE_DEVICES=0 \
python gllava/train/train.py \
  --model_name_or_path ./checkpoints/llava1.5_7b_with_alignment \
  --version v1 \
  --data_path ./playground/data/qa_tuning.json \
  --image_folder ./playground/data/images \
  --vision_tower openai/clip-vit-base-patch16 \
  --mm_projector_type mlp2x_gelu \
  --mm_vision_select_layer -2 \
  --mm_use_im_start_end False \
  --mm_use_im_patch_token False \
  --image_aspect_ratio square \
  --fp16 True \
  --bf16 False \
  --model_max_length 512 \
  --num_train_epochs 1 \
  --per_device_train_batch_size 1 \
  --gradient_accumulation_steps 1 \
  --gradient_checkpointing True \
  --learning_rate 1e-5 \
  --weight_decay 0. \
  --logging_steps 1 \
  --save_strategy "no" \
  --evaluation_strategy "no" \
  --dataloader_num_workers 0 \
  --lazy_preprocess True \
  --output_dir ./tmp_single_gpu_test

