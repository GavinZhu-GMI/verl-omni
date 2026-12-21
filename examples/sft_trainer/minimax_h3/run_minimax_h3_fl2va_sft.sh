#!/usr/bin/env bash
# MiniMax-H3 SFT on cached latents with the guidance loss, following DiffSynth-Studio's MiniMax H3 LoRA recipe
# (https://github.com/modelscope/DiffSynth-Studio at 974cfa37, examples/minimax_h3/model_training/lora/
# MiniMax-H3-FL2VA.sh, stage 2): AdamW at lr 1e-4 and weight decay 0.01, no gradient clip, one sample per GPU,
# audio loss weight 1; the differences are listed below. Rank-128 LoRAs (alpha 128) on attention and feed-forward
# of the 50 transformer blocks and the 2 token-refiner blocks keep fp32 masters, compute in the activation dtype,
# and start from Kaiming-uniform A and zero B, as the PDMD reference's adapters do
# (https://github.com/ZeamoxWang/pdmd at 6b6e106, src/pdmd/adapters.py). Rows with keyframes train FL2VA, rows
# without train T2VA.
#
# MODEL_PATH: MiniMaxAI/MiniMax-H3 at 42ed227ee7df40d41602854ae760620d6eb651fe, holding FL2VA/ and the Diffusers
#   transformer/ (the same weights as FL2VA/transformer under Diffusers names).
# CACHE_DIR: an SFT latent cache (verl_omni/utils/dataset/sft_latent_cache_dataset.py): clean latents, prompt and
#   uncond prompt embeddings, keyframe latents. At GUIDANCE_SCALE > 1 every row needs its uncond embeddings.
# CKPT_DIR: checkpoint directory; the trainer resumes from it when it holds a checkpoint.
# TOTAL_TRAINING_STEPS: the number of updates; one update is one global batch.
#
# GLOBAL_BATCH defaults to NUM_GPUS, one sample per GPU and no accumulation, as DiffSynth's data-parallel run.
# GUIDANCE_SCALE is DiffSynth's training_cfg_scale: at s > 1 the loss trains (pred + (s - 1) * uncond) / s.
# Not as DiffSynth:
# - rank 128 on separate to_q, to_k and to_v; its example runs rank 32 on the fused qkv projection;
# - GUIDANCE_SCALE defaults to 4, the CFG-aware setting its script lists as optional; its default is 1;
# - its ConstantLR at torch's defaults starts at lr / 3 for 5 scheduler steps, and accelerate steps it once per
#   process per update, so on 8 GPUs only the first update runs at lr / 3; this recipe holds lr from the first;
# - the engine always clips, so clip_grad=inf leaves every gradient unscaled, but a nonfinite norm still skips the
#   update.
# A checkpoint holds the LoRA tensors and the optimizer state, not the frozen base.
set -euo pipefail

MODEL_PATH=${MODEL_PATH:?set MODEL_PATH to the MiniMax-H3 checkout}
CACHE_DIR=${CACHE_DIR:?set CACHE_DIR to the SFT latent cache}
CKPT_DIR=${CKPT_DIR:?set CKPT_DIR to the checkpoint directory}
TOTAL_TRAINING_STEPS=${TOTAL_TRAINING_STEPS:?set TOTAL_TRAINING_STEPS to the number of updates}
NUM_GPUS=${NUM_GPUS:-8}
GLOBAL_BATCH=${GLOBAL_BATCH:-$NUM_GPUS}
GUIDANCE_SCALE=${GUIDANCE_SCALE:-4.0}
SAVE_FREQ=${SAVE_FREQ:-100}
SEED=${SEED:-42}  # seeds the batch order and the engine's noise and time draws

if ! [[ "$NUM_GPUS" =~ ^[0-9]+$ && "$GLOBAL_BATCH" =~ ^[0-9]+$ ]] || (( NUM_GPUS <= 0 || GLOBAL_BATCH <= 0 )); then
    echo "NUM_GPUS and GLOBAL_BATCH must be positive integers, got '$NUM_GPUS' and '$GLOBAL_BATCH'" >&2
    exit 1
fi
if (( GLOBAL_BATCH % NUM_GPUS )); then
    echo "NUM_GPUS ($NUM_GPUS) must divide GLOBAL_BATCH ($GLOBAL_BATCH)" >&2
    exit 1
fi
if [[ ! -d "$MODEL_PATH/FL2VA" || ! -d "$MODEL_PATH/transformer" ]]; then
    echo "MODEL_PATH must hold FL2VA/ and transformer/ (got: '$MODEL_PATH')" >&2
    exit 1
fi

h3_lora_targets="['to_q','to_k','to_v','to_out.0','ff.net.0.proj','ff.net.2']"

python3 -m verl_omni.trainer.main_diffusion_v1 \
    trainer.use_v1=true \
    trainer.v1.trainer_mode=supervised \
    "data.train_files=$CACHE_DIR" \
    data.train_batch_size="$GLOBAL_BATCH" \
    data.seed="$SEED" \
    "actor_rollout_ref.model.path=$MODEL_PATH/FL2VA" \
    "actor_rollout_ref.model.config_path=$MODEL_PATH/transformer" \
    +actor_rollout_ref.model.architecture=MiniMaxH3Pipeline \
    actor_rollout_ref.model.algorithm=sft_flow \
    actor_rollout_ref.model.model_type=diffusion_sft_model \
    actor_rollout_ref.model.attn_backend=native \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.model.lora_rank=128 \
    actor_rollout_ref.model.lora_alpha=128 \
    actor_rollout_ref.model.lora_init_weights=true \
    actor_rollout_ref.model.lora_dtype=fp32 \
    actor_rollout_ref.model.target_modules="$h3_lora_targets" \
    actor_rollout_ref.model.fsdp_layer_prefixes="['transformer_blocks.','token_refiner.refiner_blocks.']" \
    '+actor_rollout_ref.actor.fsdp_config.wrap_policy.transformer_layer_cls_to_wrap=[MiniMaxH3TransformerBlock,MiniMaxH3TokenRefinerBlock]' \
    actor_rollout_ref.actor.strategy=fsdp2 \
    actor_rollout_ref.actor.optim.lr=1e-4 \
    actor_rollout_ref.actor.optim.betas='[0.9,0.999]' \
    actor_rollout_ref.actor.optim.weight_decay=0.01 \
    actor_rollout_ref.actor.optim.clip_grad=inf \
    actor_rollout_ref.actor.optim.lr_scheduler_type=constant \
    actor_rollout_ref.actor.optim.lr_warmup_steps=0 \
    actor_rollout_ref.actor.ppo_mini_batch_size="$GLOBAL_BATCH" \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.actor.ppo_epochs=1 \
    actor_rollout_ref.actor.diffusion_loss.loss_mode=sft_flow \
    actor_rollout_ref.actor.diffusion_loss.sft_guidance_scale="$GUIDANCE_SCALE" \
    actor_rollout_ref.actor.diffusion_loss.audio_weight=1.0 \
    actor_rollout_ref.actor.fsdp_config.model_dtype=bfloat16 \
    actor_rollout_ref.actor.fsdp_config.seed="$SEED" \
    actor_rollout_ref.actor.checkpoint.save_lora_only=True \
    actor_rollout_ref.rollout.rollout_attn_backend=TORCH_SDPA \
    trainer.logger='["console"]' \
    trainer.project_name=sft \
    trainer.experiment_name=minimax_h3_fl2va_sft \
    "trainer.default_local_dir=$CKPT_DIR" \
    trainer.save_freq="$SAVE_FREQ" \
    trainer.n_gpus_per_node="$NUM_GPUS" \
    trainer.nnodes=1 \
    trainer.total_training_steps="$TOTAL_TRAINING_STEPS" "$@"
