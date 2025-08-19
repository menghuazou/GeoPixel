from typing import List, Optional, Tuple, Union

import os
import torch
import numpy as np
import torch.nn as nn
import matplotlib.pyplot as plt
from PIL import Image
import torch.nn.functional as F
from transformers.modeling_outputs import CausalLMOutputWithPast
from model.IXC.modeling_internlm_xcomposer2 import InternLMXComposer2ForCausalLM
from model.IXC.modeling_internlm2 import InternLM2Model
from model.sam2.build_sam import build_sam2_hf
from model.sam2.utils.transforms import SAM2Transforms
from transformers import TextStreamer
try:
    from transformers.generation.streamers import BaseStreamer
except:  # noqa # pylint: disable=bare-except
    BaseStreamer = None


def dice_loss(
    inputs: torch.Tensor,
    targets: torch.Tensor,
    num_masks: float,
    scale=1000,  # 100000.0,
    eps=1e-6,
):
    """
    Compute the DICE loss, similar to generalized IOU for masks
    Args:
        inputs: A float tensor of arbitrary shape.
                The predictions for each example.
        targets: A float tensor with the same shape as inputs. Stores the binary
                 classification label for each element in inputs
                (0 for the negative class and 1 for the positive class).
    """
    inputs = inputs.sigmoid()
    inputs = inputs.flatten(1, 2)
    targets = targets.flatten(1, 2)
    numerator = 2 * (inputs / scale * targets).sum(-1)
    denominator = (inputs / scale).sum(-1) + (targets / scale).sum(-1)
    loss = 1 - (numerator + eps) / (denominator + eps)
    loss = loss.sum() / (num_masks + 1e-8)
    return loss


def sigmoid_ce_loss(
    inputs: torch.Tensor,
    targets: torch.Tensor,
    num_masks: float,
):
    """
    Args:
        inputs: A float tensor of arbitrary shape.
                The predictions for each example.
        targets: A float tensor with the same shape as inputs. Stores the binary
                 classification label for each element in inputs
                (0 for the negative class and 1 for the positive class).
    Returns:
        Loss tensor
    """
    loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction="none")
    loss = loss.flatten(1, 2).mean(1).sum() / (num_masks + 1e-8)
    return loss


class GeoPixelMetaModel:
    def __init__(
        self,
        config,
        **kwargs,
    ):
        super(GeoPixelMetaModel, self).__init__(config)
        self.config = config
        self.config.train_mask_decoder = getattr(self.config, "train_mask_decoder", kwargs.get("train_mask_decoder", False)) # True
        self.config.out_dim = getattr(self.config, "out_dim", kwargs.get("out_dim", 256))
        self.vision_pretrained = kwargs.get("vision_pretrained", None) # 'facebook/sam2-hiera-large'
        self.initialize_geopixel_modules(self.config)

    def initialize_geopixel_modules(self, config):
        # grounding vision model
        self.visual_model = build_sam2_hf(self.vision_pretrained) # SAM2Base

        self._transform = SAM2Transforms( # model/sam2/utils/transforms.py
                    resolution=self.visual_model.image_size,
                    mask_threshold=0.0,
                    max_hole_area=0.0,
                    max_sprinkle_area=0.0,
                )
        # Spatial dim for backbone feature maps
        self._bb_feat_sizes = [
            (256, 256),
            (128, 128),
            (64, 64),
        ]

        for param in self.visual_model.parameters():
            param.requires_grad = False # 冻结整个视觉模型

        if config.train_mask_decoder: #  是否启用SAM掩码解码器（sam_mask_decoder）的训练状态，默认为True
            self.visual_model.sam_mask_decoder.train() # 仅训练掩码解码器
            for param in self.visual_model.sam_mask_decoder.parameters():
                param.requires_grad = True # 解冻解码器参数

        # text projection layer
        in_dim = config.hidden_size  # 4096
        out_dim = config.out_dim    # 256
        text_projection_layers = [
            nn.Linear(in_dim, in_dim), # 4096->4096
            nn.ReLU(inplace=True),
            nn.Linear(in_dim, out_dim), # 4096->256
            nn.Dropout(0.0),
        ]
        self.text_hidden_fcs = nn.ModuleList([nn.Sequential(*text_projection_layers)]) # 文本投影层
        self.text_hidden_fcs.train() # 微调文本投影层
        for param in self.text_hidden_fcs.parameters():
            param.requires_grad = True


class GeoPixelModel(GeoPixelMetaModel, InternLM2Model):
    def __init__(
        self,
        config,
        **kwargs,
    ):
        super(GeoPixelModel, self).__init__(config, **kwargs)
        self.config.use_cache = False


class GeoPixelForCausalLM(InternLMXComposer2ForCausalLM):
    def __init__(self,config,**kwargs,): # "_name_or_path": "/root/autodl-tmp/models/geopixel-7b",

        self.ce_loss_weight = kwargs.pop("ce_loss_weight", None)
        self.dice_loss_weight = kwargs.pop("dice_loss_weight", None)
        self.bce_loss_weight = kwargs.pop("bce_loss_weight", None)
        self.seg_token_idx = kwargs.pop("seg_token_idx") # 92550;弹出键为"seg_token_idx"的值，并赋值给self.seg_token_idx,后续不访问这个键值

        super().__init__(config) # 视觉vit建立
        self.model = GeoPixelModel(config, **kwargs) # kwargs: {'bop_token_idx': 92551, 'eop_token_idx': 92552, 'vision_pretrained': 'facebook/sam2-hiera-large'}
        self.vocab_size = config.vocab_size
        self.output = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.post_init()

    def encode_g_img(self, image):
        """
        Calculates the image embeddings for the provided image
        Arguments:
          image (np.ndarray or str)
        """
        if image is None: # <PIL.PngImagePlugin.PngImageFile image mode=RGB size=800x800 at 0x7F7820219780>
            return None
        if isinstance(image, str):
            _, ext = os.path.splitext(image)
            if ext.lower() in {'.jpg', '.jpeg', '.png', '.gif', '.bmp', '.webp','.tif'}:
                image = Image.open(image)
                w, h = image.size
                _orig_hw = [(h, w)]
            else:
                print ('Unknow input format', image)
                return None
        else: # 直接获取张量形状作为原始尺寸
            assert isinstance(image, torch.Tensor)
            _orig_hw = [image.shape[:2]]
        image = self.model._transform(image) # 缩放与归一化
        image = image[None, ...].to(self.device) # device='cuda:0'；主模型在cuda0,视觉特征处理在cuda1
        assert ( len(image.shape) == 4 and image.shape[1] == 3), f"image must be of size 1x3xHxW, got {image.shape}"
        features = self.get_visual_embs(image)
        return features,_orig_hw

    def get_visual_embs(self, img_batch: torch.FloatTensor):
        with torch.no_grad():
            torch.cuda.empty_cache()
            img_batch = img_batch.to(self.device)
            batch_size = img_batch.shape[0]
            assert (
                len(img_batch.shape) == 4 and img_batch.shape[1] == 3
            ), f"grounding_img_batch must be of size Bx3xHxW, got {img_batch.shape}"
            backbone_out = self.model.visual_model.forward_image(img_batch) # Sam2Base 处理图像
            _, vision_feats, _, _ = self.model.visual_model._prepare_backbone_features(backbone_out) # Sam2Base处理骨干网络输出，提取 视觉特征 （ vision_feats ）
            if self.model.visual_model.directly_add_no_mem_embed:
                vision_feats[-1] = vision_feats[-1] + self.model.visual_model.no_mem_embed # 特征增强
            feats = [
                feat.permute(1, 2, 0).view(batch_size, -1, *feat_size)
                for feat, feat_size in zip(vision_feats[::-1], self.model._bb_feat_sizes[::-1])
            ][::-1]
            features = {"image_embed": feats[-1], "high_res_feats": feats[:-1]}
        return features

    def forward(self, **kwargs): # kwargs: device='cuda:0', dtype=torch.bfloat16), 'position_ids': None, 'past_key_values': None, 'use_cache': True, 'attention_mask': None, 'im_mask': tensor([[False,  True,  True,  ..., False, False, False]], device='cuda:0'), 'infer_mode': 'base', 'return_dict': True, 'output_attentions': False, 'output_hidden_states': True
        return super().forward(**kwargs) if "past_key_values" in kwargs else self.model_forward(**kwargs) # todo: 模型进入判断条件，两个有什么区别？ 这里是在循环？

    def model_forward(
            self,
            inference: bool = False,
            **kwargs,
    ):
        samples = kwargs.get('samples', None)
        if samples and samples['data_type'][0] == 'grounding':
            kwargs['output_hidden_states'] = True
            kwargs['use_cache'] = False

            torch.cuda.empty_cache() # 清理GPU内存
            outputs = super().forward(**kwargs)

            if inference:
                assert len(samples['text_input']) == 1 and len(samples['image'][0]) == 1 #single image and single query
                output_hidden_states = [outputs.hidden_states]
                outputs = None
            else:
                output_hidden_states = outputs.hidden_states

            hidden_states = []
            assert len(self.model.text_hidden_fcs) == 1
            hidden_states.append(self.model.text_hidden_fcs[0](output_hidden_states[-1])) # 对原始隐藏状态进行线性变换
            last_hidden_state = torch.stack(hidden_states, dim=-1).sum(dim=-1)

            seg_token_mask = outputs.seg_token_mask.to(last_hidden_state.device)
            pred_embeddings = [states[masks] for states, masks in zip(last_hidden_state, seg_token_mask)]
            image_g_batch = torch.cat(samples['image_g'][0],dim = 0)
            image_g_features = self.get_visual_embs(image_g_batch)
            ori_hw = samples['ori_hw'][0]
            all_pred_masks = []
            for i in range(len(pred_embeddings)): #(bs,)
                if (pred_embeddings[i].numel()== 0):
                    pred_masks.append([])
                    continue
                (sparse_embeddings, dense_embeddings,) = self.model.visual_model.sam_prompt_encoder(
                    points=None,
                    boxes=None,
                    masks=None,
                    text_embeds=pred_embeddings[i].unsqueeze(1),
                )
                batch_mode = (pred_embeddings[i].shape[0]>1)
                high_res_features = [
                    feat_level[i].unsqueeze(0)
                    for feat_level in image_g_features["high_res_feats"]
                ]
                sparse_embeddings = sparse_embeddings.to(pred_embeddings[i].dtype)
                image_g_embeds = image_g_features['image_embed'][i].unsqueeze(0).to(torch.bfloat16)
                low_res_masks, _, _ , _ = self.model.visual_model.sam_mask_decoder(
                    image_embeddings=image_g_embeds,
                    image_pe=self.model.visual_model.sam_prompt_encoder.get_dense_pe(),
                    sparse_prompt_embeddings=sparse_embeddings,
                    dense_prompt_embeddings=dense_embeddings,
                    repeat_image=batch_mode,
                    multimask_output=False,
                    high_res_features=high_res_features,
                )
                pred_masks = self.model._transform.postprocess_masks(
                    low_res_masks,
                    ori_hw[i],
                )
                all_pred_masks.append(pred_masks[:, 0])


            model_output = outputs
            gt_masks =  samples['masks'][0]
            pred_masks = all_pred_masks

            if inference:
                return {
                    "pred_masks": pred_masks,
                    "gt_masks": gt_masks,
                }

            ce_loss = model_output.loss # 用于衡量模型在文本生成、分类任务中的预测误差；值越小，说明模型对文本指令或标签的预测越准确
            ce_loss = ce_loss * self.ce_loss_weight
            mask_bce_loss = 0 # 用于衡量模型生成的分割掩码与真实掩码之间的逐像素误差，值越小，说明模型对图像分割的预测越准确
            mask_dice_loss = 0 # 值越小，说明预测掩码与真实掩码的重叠区域越多
            num_masks = 0

            for batch_idx in range(len(pred_masks)): # for every image
                cur_gt_masks = torch.stack(
                    [
                        torch.from_numpy(gt_mask).to(dtype=pred_masks[batch_idx].dtype, device=pred_masks[batch_idx].device)
                        for gt_mask in gt_masks[batch_idx]
                    ],
                    dim=0
                ) # expected (bs,H,W)
                cur_pred_masks = pred_masks[batch_idx]
                assert (
                    cur_gt_masks.shape[0] == cur_pred_masks.shape[0]
                ), "gt_masks.shape: {}, pred_masks.shape: {}".format(
                    cur_gt_masks.shape, cur_pred_masks.shape
                )
                mask_bce_loss += (
                    sigmoid_ce_loss(cur_pred_masks, cur_gt_masks, num_masks=cur_gt_masks.shape[0])
                    * cur_gt_masks.shape[0]
                )
                mask_dice_loss += (
                    dice_loss(cur_pred_masks, cur_gt_masks, num_masks=cur_gt_masks.shape[0])
                    * cur_gt_masks.shape[0]
                )
                num_masks += cur_gt_masks.shape[0]

            mask_bce_loss = self.bce_loss_weight * mask_bce_loss / (num_masks + 1e-8)
            mask_dice_loss = self.dice_loss_weight * mask_dice_loss / (num_masks + 1e-8)
            mask_loss = mask_bce_loss + mask_dice_loss

            loss = ce_loss + mask_loss # 总损失
            outputs = CausalLMOutputWithPast(
                loss=loss,
                logits=model_output.logits,
                past_key_values=model_output.past_key_values,
                hidden_states=output_hidden_states,
                attentions=model_output.attentions,
            )
            outputs.ce_loss = ce_loss
            outputs.mask_bce_loss = mask_bce_loss
            outputs.mask_dice_loss = mask_dice_loss
            outputs.mask_loss = mask_loss
        else:
            outputs =  super().forward(**kwargs)
        return outputs

    def evaluate(
        self,
        tokenizer,
        query: str,
        images: List[Tuple[str, str]] = [], # ['images/example1.png']
        hd_num: int = 9,
        history: List[Tuple[str, str]] = [],
        max_new_tokens: int = 1024,
        stream: bool = False,
        **kwargs,
    ):
        with torch.no_grad():
            inputs, im_mask, _ = self.interleav_wrap_chat(query, images, history=history, hd_num=hd_num) # 返回值 inputs 为模型输入，im_mask 为图像掩码，最后一个返回值被忽略
            inputs = {
                k: v.to(self.device)
                for k, v in inputs.items() if torch.is_tensor(v)
            } # 设备同步'inputs_embeds': device='cuda:0', dtype=torch.bfloat16)
            eos_token_id = [
                tokenizer.eos_token_id,
                #tokenizer.convert_tokens_to_ids(['[UNUSED_TOKEN_145]'])[0]
            ] # 结束标记ID
            all_pred_masks = []

            if stream:
                streamer = TextStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
            else:
                streamer = None

            outputs = self.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                im_mask=im_mask,
                input_ids = None,
                streamer= streamer,
                num_beams=1,
                do_sample=False,
                temperature=1.0,
                top_p= 1.0,
                top_k = 0,
                eos_token_id=eos_token_id,
                repetition_penalty=1.0,
                infer_mode = 'base',
                output_hidden_states=True,
                return_dict_in_generate=True,
                **kwargs,
            ) # model/IXC/modeling_internlm_xcomposer2.py prepare_inputs_for_generation()：huggingface 自动调用机制 → device='cuda:0', dtype=torch.bfloat16
            output_ids = outputs['sequences']
            response = tokenizer.decode(output_ids[0].cpu().tolist(), skip_special_tokens=True) # The image is an aerial photograph of a suburban area featuring a large building complex, likely a commercial or industrial facility, given its size and the presence of vehicles in the parking lot. The surrounding environment includes additional smaller buildings, possibly residential or storage units, and well maintained green spaces with trees, suggesting a planned community. A <p> swimming pool </p> [SEG] is visible at the bottom left, rectangular in shape and having a clear blue surface, surrounded by a well maintained lawn. At the bottom right, a <p> tennis court </p> [SEG] is characterized by its rectangular shape, the net stretched across its center, and its surrounding fencing, indicating designated play area boundaries. Additionally, <p> numerous small vehicles </p> [SEG] are parked in an organized manner on the side of a road adjacent to a large building complex, which has a simple architectural style with flat roofs, and the area appears to be active and in use during the time the photo was taken.[UNUSED_TOKEN_145]
            response = response.replace("[UNUSED_TOKEN_145]","")
            history = history + [(query, response)]
            if len(images)==1 and isinstance(images[0], str):
                output_hidden_states = outputs.hidden_states[-1] # 最后一层隐藏状态 # [batch, seq_len, text_dim]
                seg_token_mask = (output_ids[:, 1:-1] == self.seg_token_idx).to(output_hidden_states.device) # 分割标记；找到seg_token在生成文本中的索引
                inputs_embeds_len = inputs['inputs_embeds'].size(1) # 获取了输入嵌入张量中第 1 维的长度
                seg_token_mask = torch.cat(
                    [
                        torch.zeros((seg_token_mask.shape[0], inputs_embeds_len), device=output_hidden_states.device).bool(),
                        seg_token_mask,
                    ],
                    dim=1,
                ) # 沿列方向拼接全零张量和原始掩码张量
                hidden_states = []
                assert len(self.model.text_hidden_fcs) == 1 # fully connected layers
                hidden_states.append(self.model.text_hidden_fcs[0](output_hidden_states)) # 对原始隐藏状态进行线性变换
                last_hidden_state = torch.stack(hidden_states, dim=-1).sum(dim=-1) # 合并投影结果
                seg_token_mask = seg_token_mask.to(last_hidden_state.device)
                pred_embeddings = [states[masks] for states, masks in zip(last_hidden_state, seg_token_mask)] # 根据每个样本的掩码（seg_token_mask），从对应的隐藏状态（last_hidden_state）中提取被标记为有效的位置的嵌入向；pred_embeddings编码了response中对应对象[SEG]的语义信息，作为 SAM 的文本提示
                image_g_features, ori_hw = self.encode_g_img(images[0])  # 图像编码 device='cuda:1', ori_hw:  [(800, 800)]dtype=torch.bfloat16)

                for i in range(len(pred_embeddings)): # len(pred_embeddings)=1
                    if (pred_embeddings[i].numel()== 0):
                        all_pred_masks.append([])
                        continue
                    (sparse_embeddings,dense_embeddings,) = self.model.visual_model.sam_prompt_encoder(
                        points=None,
                        boxes=None,
                        masks=None,
                        text_embeds=pred_embeddings[i].unsqueeze(1),
                    ) # device='cuda:1', dtype=torch.bfloat16)
                    batch_mode = (pred_embeddings[i].shape[0]>1)
                    high_res_features = [
                        feat_level[i].unsqueeze(0)
                        for feat_level in image_g_features["high_res_feats"]
                    ]
                    sparse_embeddings = sparse_embeddings.to(pred_embeddings[i].dtype)
                    image_g_embeds = image_g_features['image_embed'][i].unsqueeze(0).to(torch.bfloat16)

                    low_res_masks, _, _ , _  = self.model.visual_model.sam_mask_decoder(
                        image_embeddings=image_g_embeds,
                        image_pe=self.model.visual_model.sam_prompt_encoder.get_dense_pe(),
                        sparse_prompt_embeddings=sparse_embeddings,
                        dense_prompt_embeddings=dense_embeddings,
                        repeat_image=batch_mode,
                        multimask_output=False,
                        high_res_features=high_res_features,
                    ) # device(type='cuda', index=1)
                    pred_masks = self.model._transform.postprocess_masks(
                        low_res_masks,
                        ori_hw[i],
                    )
                    all_pred_masks.append(pred_masks[:, 0]) # 所有行的第一列：SAM 默认输出3个候选掩码（质量排序：选取，索引0，对应最高置信度的预测结果）

        return response, all_pred_masks # all_pred_masks: [[device(type='cuda', index=1)]]