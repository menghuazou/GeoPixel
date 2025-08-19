# This code is based on the revised code from fastchat based on tatsu-lab/stanford_alpaca.
import json
import sys
import os
import random
from functools import partial
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import torch
import transformers
from accelerate.utils import DistributedType
from data_mix import Mix_dataset
from deepspeed import zero
from deepspeed.runtime.zero.partition_parameters import ZeroParamStatus
from peft import LoraConfig, get_peft_model
from transformers import Trainer, deepspeed
from transformers.trainer_pt_utils import LabelSmoother
from torch.utils.tensorboard import SummaryWriter
from transformers import TrainerCallback
from model.geopixel import GeoPixelForCausalLM

IGNORE_TOKEN_ID = LabelSmoother.ignore_index


@dataclass
class ModelArguments:
    model_name_or_path: Optional[str] = field(default='')
    # GeoPixelModel arguments
    vision_pretrained: Optional[str] = field(default='facebook/sam2-hiera-large')
    train_mask_decoder: bool = True
    out_dim: int = 256
    ce_loss_weight: float = 1.0
    dice_loss_weight: float = 0.5
    bce_loss_weight: float = 2.0
    is_pretrained: bool = False


@dataclass
class DataArguments:
    data_path: str = field(
        default='data.txt', metadata={'help': 'Path to the training data.'})
    given_num: bool = False
    batch_size: int = 4
    resolution: int = 560
    hd_num: int = 18


@dataclass
class TrainingArguments(transformers.TrainingArguments):
    # 新增 local_rank 参数（类型为 int，默认值为 0）
    local_rank: int = field(
        default=0,
        metadata={"help": "Local rank passed from distributed launcher."}
    )
    deepspeed="ds_config_zero2.json",  # 确保路径正确
    cache_dir: Optional[str] = field(default=None)
    optim: str = field(default='adamw_torch')
    max_length: int = field(
        default=8192,
        metadata={
            'help':
                'Maximum sequence length. Sequences will be right padded (and possibly truncated).'
        },
    )
    use_lora: bool = False
    fix_vit: bool = True
    fix_sampler: bool = True
    auto_resume: bool = False
    resume_dir: Optional[str] = field(default=None)
    start_epoch: int = field(default=0)
    label_names: List[str] = field(default_factory=lambda: ['samples'])


@dataclass
class LoraArguments:
    lora_r: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.05
    lora_target_modules: List[str] = field(default_factory=lambda: [
        'attention.wqkv',
        'attention.wo',
        'feed_forward.w1',
        'feed_forward.w2',
        'feed_forward.w3',
    ])
    lora_weight_path: str = ''
    lora_bias: str = 'none'


local_rank = None


def rank0_print(*args):
    if local_rank == 0:
        print(*args)


@dataclass
class DataCollatorForSupervisedDataset:
    """Collate examples for supervised fine-tuning."""

    def __call__(self, instances: Sequence[Dict]) -> Dict[str, torch.Tensor]:
        instances = [instance['samples'] for instance in instances]
        text_input, data_type = tuple(
            [instance[key] for instance in instances]
            for key in ('text_input', 'data_type'))
        if 'image' not in instances[0]:
            text_input = [instance['text_input'][0] for instance in instances]
        batch = dict(
            text_input=text_input,
            data_type=data_type,
        )
        if 'image' in instances[0]:
            images = [instance['image'] for instance in instances]
            batch['image'] = images
            if 'masks' in instances[0]:
                batch['image_g'] = [instance['image_g'] for instance in instances]
                batch['ori_hw'] = [instance['ori_hw'] for instance in instances]
                batch['masks'] = [instance['masks'] for instance in instances]
        return dict(samples=batch)


def make_supervised_data_module(
        tokenizer: transformers.PreTrainedTokenizer,
        data_args,
) -> Dict:
    """Make dataset and collator for supervised fine-tuning."""

    rank0_print('Loading data...')
    if data_args.data_path.endswith('json'):
        train_json = json.load(open(data_args.data_path))
    elif data_args.data_path.endswith('txt'):
        train_json = {}
        with open(data_args.data_path) as f:
            lines = f.readlines() # ['data/GeoSamRSData.json 0.8']

        for line in lines:
            line = line.strip()
            line = line.split(' ') # 分割为 [json路径, sample number (k)]
            with open(line[0]) as f: # 'data/GeoSamRSData.json'
                temp = json.load(f)
            if data_args.given_num: # 若given_num=True，k为绝对数量（千单位）
                assert len(line) == 2
                num = int(float(line[1]) * 1000)
                if len(temp) > num:
                    temp = random.sample(temp, num)
                else: # 若样本不足，重复采样补齐
                    ex_temp = []
                    for i in range(num - len(temp)):
                        ex_temp.append(random.choice(temp))
                    temp.extend(ex_temp)
            else: # 若given_num=False，k为比例
                if len(line) == 2:
                    ratio = float(line[1])
                    new_len = int(len(temp) * ratio)
                    if ratio < 1:
                        temp = random.sample(temp, new_len) # 从原始序列中随机抽取的 new_len 个元素组成的新列表
                    elif ratio > 1: # 按比例扩充（重复采样）
                        ex_temp = []
                        for i in range(new_len - len(temp)):
                            ex_temp.append(random.choice(temp))
                        temp.extend(ex_temp)
            rank0_print(f'Load {len(temp)} samples from {line}')
            train_json[line[0]] = temp

    train_dataset = Mix_dataset(
        train_json,
        data_args.batch_size,
        resolution=data_args.resolution,
        hd_num=data_args.hd_num,
        local_rank=local_rank)
    print(str(len(train_dataset)) + ' samples（实际是批次数量，data_num / batch_size） are loaded')
    eval_dataset = None

    data_collator = DataCollatorForSupervisedDataset()
    return dict(
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=data_collator,
    )


class CustomTrainer(Trainer):
    def log(self, logs: Dict[str, float]) -> None:
        # 仅主进程（local_rank=0）记录日志
        if self.args.local_rank == 0:
            super().log(logs)
    def compute_loss(self, model, inputs, return_outputs=False):
        loss, outputs = super().compute_loss(model, inputs, return_outputs=True)
        logs = {}
        """
        - 交叉熵损失 ( ce_loss )：文本分类或生成任务的损失
        - 掩码二值交叉熵损失 ( mask_bce_loss )：语义分割任务中掩码预测的二值交叉熵损失
        - 掩码骰子损失 ( mask_dice_loss )：语义分割任务中基于骰子系数的损失
        - 总掩码损失 ( mask_loss )：掩码预测的综合损失
        - 学习率 ：训练过程中的学习率变化
        - 训练步数 ：全局训练步数
        """
        if hasattr(outputs, 'ce_loss'):
            logs['ce_loss'] = outputs.ce_loss.detach().cpu().item()
        if hasattr(outputs, 'mask_bce_loss'):
            logs['mask_bce_loss'] = outputs.mask_bce_loss.detach().cpu().item()
        if hasattr(outputs, 'mask_dice_loss'):
            logs['mask_dice_loss'] = outputs.mask_dice_loss.detach().cpu().item()
        if hasattr(outputs, 'mask_loss'):
            logs['mask_loss'] = outputs.mask_loss.detach().cpu().item()

        self.log(logs)

        return (loss, outputs) if return_outputs else loss


def train():
    global local_rank

    parser = transformers.HfArgumentParser(
        (ModelArguments, DataArguments, TrainingArguments, LoraArguments)) # HfArgumentParser初始化，内置了上百个参数
    (
        model_args, #ModelArguments(model_name_or_path='/root/mh/models/internlm-xcomposer2d5-7b', vision_pretrained='facebook/sam2-hiera-large', train_mask_decoder=True, out_dim=256, ce_loss_weight=1.0, dice_loss_weight=0.5, bce_loss_weight=2.0, is_pretrained=True)
        data_args, # DataArguments(data_path='data.txt', given_num=True, batch_size=2, resolution=560, hd_num=18)
        training_args, # TrainingArguments( _n_gpu=1, adafactor=False, adam_beta1=0.9, adam_beta2=0.95, adam_epsilon=1e-08, auto_find_batch_size=False, auto_resume=False, bf16=True, bf16_full_eval=False, cache_dir=None, data_seed=None, dataloader_drop_last=False, dataloader_num_workers=0, dataloader_pin_memory=True, ddp_backend=None, ddp_broadcast_buffers=None, ddp_bucket_cap_mb=None, ddp_find_unused_parameters=None, ddp_timeout=1800, debug=[], deepspeed=ds_config_zero2.json, disable_tqdm=False, dispatch_batches=None, do_eval=False, do_predict=False, do_train=False, eval_accumulation_steps=None, eval_delay=0, eval_steps=None, evaluation_strategy=no, fix_sampler=False, fix_vit=True, fp16=False, fp16_backend=auto, fp16_full_eval=False, fp16_opt_level=O1, fsdp=[], fsdp_config={'min_num_params': 0, 'xla': False, 'xla_fsdp_grad_ckpt': False}, fsdp_min_num_params=0, fsdp_transformer_layer_cls_to_wrap=None, full_determinism=False, gradient_accumulation_steps=10, gradient_checkpointing=True, greater_is_better=None, group_by_length=False, half_precision_backend=auto, hub_always_push=False, hub_model_id=None, hub_private_repo=False, hub_strategy=every_save, hub_token=<HUB_TOKEN>, ignore_data_skip=False, include_inputs_for_metrics=False, jit_mode_eval=False, label_names=['samples'], label_smoothing_factor=0.0, learning_rate=0.0003, length_column_name=length, load_best_model_at_end=False, local_rank=0, log_level=passive, log_level_replica=warning, log_on_each_node=True, logging_dir=./logs, logging_first_step=False, logging_nan_inf_filter=True, logging_steps=10, logging_strategy=steps, lr_scheduler_type=cosine, max_grad_norm=1.0, max_length=16384, max_steps=-1, metric_for_best_model=None, mp_parameters=, no_cuda=False, num_train_epochs=3.0, optim=adamw_torch, optim_args=None, output_dir=output, overwrite_output_dir=False, past_index=-1, per_device_eval_batch_size=8, per_device_train_batch_size=1, prediction_loss_only=False, push_to_hub=False, push_to_hub_model_id=None, push_to_hub_organization=None, push_to_hub_token=<PUSH_TO_HUB_TOKEN>, ray_scope=last, remove_unused_columns=True, report_to=['tensorboard'], resume_dir=None, resume_from_checkpoint=None, run_name=output, save_on_each_node=False, save_safetensors=False, save_steps=100, save_strategy=steps, save_total_limit=1, seed=42, sharded_ddp=[], skip_memory_metrics=True, start_epoch=0, tf32=None, torch_compile=False, torch_compile_backend=None, torch_compile_mode=None, torchdynamo=None, tpu_metrics_debug=False, tpu_num_cores=None, use_cpu=False, use_ipex=False, use_legacy_prediction_loop=False, use_lora=True, use_mps_device=False, warmup_ratio=0.0, warmup_steps=100, weight_decay=0.0, )
        lora_args, # LoraArguments(lora_r=8, lora_alpha=16, lora_dropout=0.05, lora_target_modules=['[attention.wqkv,attention.wo,feed_forward.w1,feed_forward.w2,feed_forward.w3]'], lora_weight_path='', lora_bias='none')
    ) = parser.parse_args_into_dataclasses() # 解析命令行参数，从命令行读取参数，并自动填充到四个对应的数据类实例中

    # 确保 DeepSpeed 配置正确
    if training_args.deepspeed:
        rank0_print(f"Using DeepSpeed config: {training_args.deepspeed}")
    local_rank = training_args.local_rank

    if getattr(training_args, 'deepspeed', None):
        training_args.distributed_state.distributed_type = DistributedType.DEEPSPEED

    local_rank = training_args.local_rank

    # Set RoPE scaling factor
    config = transformers.AutoConfig.from_pretrained(
        model_args.model_name_or_path,
        cache_dir=training_args.cache_dir,
        trust_remote_code=True,
    )
    config.use_cache = False
    config.max_length = training_args.max_length

    geo_model_args = {
        "vision_pretrained": model_args.vision_pretrained,
        "train_mask_decoder": model_args.train_mask_decoder, # True
        "out_dim": model_args.out_dim,
        "ce_loss_weight": model_args.ce_loss_weight,
        "dice_loss_weight": model_args.dice_loss_weight,
        "bce_loss_weight": model_args.bce_loss_weight,
    }

    # initializing tokenizer
    rank0_print(f'initialing tokenizer from: {model_args.model_name_or_path}')
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        model_args.model_name_or_path,
        cache_dir=training_args.cache_dir,
        padding_side='right', # 在批处理文本时，填充(padding)应该添加在序列的右侧
        use_fast=False,
        trust_remote_code=True,
    )
    tokenizer.pad_token = tokenizer.unk_token
    special_tokens = ['[SEG]', '<p>', '</p>']
    tokenizer.add_tokens(special_tokens, special_tokens=True)
    seg_token_idx, bop_token_idx, eop_token_idx = [ # 92550, 92551, 92552
        tokenizer(token, add_special_tokens=False).input_ids[0] for token in special_tokens
    ]

    geo_model_args.update({
        "seg_token_idx": seg_token_idx,  # segmentation token index
        "bop_token_idx": bop_token_idx,  # begining of phrase token index
        "eop_token_idx": eop_token_idx  # end of phrase token index
    })

    # torch_dtype = torch.float32
    # if training_args.bf16:
    #     torch_dtype = torch.bfloat16
    # elif training_args.fp16:
    #     torch_dtype = torch.half

    torch_dtype = torch.bfloat16 if training_args.bf16 else torch.float32

    # Load model and tokenizer
    rank0_print(f'Load model from: {model_args.model_name_or_path}')
    model = GeoPixelForCausalLM.from_pretrained(
        model_args.model_name_or_path,
        config=config,
        torch_dtype=torch_dtype,
        # torch_dtype=torch.bfloat16 if training_args.bf16 else torch.float32,  # 设置数据类型
        device_map=None,  # 确保没有设备映射
        low_cpu_mem_usage=True,
        # device_map="auto",  # 让transformers自动处理设备分配
        **geo_model_args
    )

    # DeepSpeed 会自动处理设备分配，不需要显式转移到CPU
    # 模型参数将根据DeepSpeed配置自动分配到适当设备

    model.config.eos_token_id = tokenizer.eos_token_id
    model.config.bos_token_id = tokenizer.bos_token_id
    model.config.pad_token_id = tokenizer.pad_token_id
    model.tokenizer = tokenizer

    if not model_args.is_pretrained: # 如果不是预训练模型则需要训练视觉模块
        # 从基础模型权重（如 internlm/internlm-xcomposer2d5-7b）开始训练，需要初始化视觉模块
        rank0_print(f'Initializing Vision Modules: {model_args.vision_pretrained}')
        model.model.initialize_geopixel_modules(model.config)

    if training_args.use_lora: # 不使用lora的话则全参数微调
        for name, param in model.model.named_parameters(): # 冻结基础模型所有参数
            param.requires_grad = False

        lora_config = LoraConfig(
            r=lora_args.lora_r,
            lora_alpha=lora_args.lora_alpha,
            # target_modules=lora_args.lora_target_modules,
            target_modules=[  # 直接使用列表
                'attention.wqkv',
                'attention.wo',
                'feed_forward.w1',
                'feed_forward.w2',
                'feed_forward.w3'
            ],
            lora_dropout=lora_args.lora_dropout,
            bias=lora_args.lora_bias,
            task_type='CAUSAL_LM',
        )

        model = get_peft_model(model, lora_config)
        if training_args.gradient_checkpointing:
            model.enable_input_require_grads()

    if training_args.fix_vit: # 控制ViT冻结/训练
        model.vit.requires_grad_(False)
    else:
        model.vit.requires_grad_(True)
        model.vit.vision_tower.vision_model.post_layernorm = torch.nn.Identity()

    if training_args.fix_sampler: # 控制SAM投影层
        model.vision_proj.requires_grad_(False)
    else:
        model.vision_proj.requires_grad_(True)

        # make some modules trainable
    trainable_modules = ["output", "tok_embeddings", "sam_mask_decoder", "text_hidden_fcs"] # 强制训练的核心模块
    for name, param in model.named_parameters():
        if any([module in name for module in trainable_modules]):
            param.requires_grad = True

    model.resize_token_embeddings(len(tokenizer))
    if training_args.use_lora:
        model.print_trainable_parameters()

    # Load data
    data_module = make_supervised_data_module(
        tokenizer=tokenizer, data_args=data_args)
    transformers.processing_utils.logging.enable_progress_bar()
    # Start trainer
    trainer = CustomTrainer(
        model=model,
        tokenizer=tokenizer,
        args=training_args,
        **data_module,
    )
    # 训练前检查 DeepSpeed 状态
    if trainer.is_deepspeed_enabled:
        rank0_print("DeepSpeed is enabled")

    trainer.train()
    trainer.save_state() # trainer_state.json

    global_step = trainer.state.global_step # 获取训练步数
    last_checkpoint_dir = os.path.join(training_args.output_dir, "checkpoint-last") # 创建最终检查点目录
    os.makedirs(last_checkpoint_dir, exist_ok=True) # 创建目录

    trainer.model_wrapped.save_checkpoint(last_checkpoint_dir) # 保存检查点
    trainer.save_model(last_checkpoint_dir) # 保存模型

    rank0_print(f"Final checkpoint saved at step {global_step} in 'checkpoint-last/'") # 覆盖之前的文件


if __name__ == '__main__':
    train()