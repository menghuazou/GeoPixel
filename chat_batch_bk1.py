import os
import re
import sys
import cv2
import torch
import random
import argparse
import numpy as np
import transformers
from tqdm import tqdm
from model.geopixel import GeoPixelForCausalLM


def rgb_color_text(text, r, g, b):
    """为文本添加ANSI颜色标记"""
    return f"\033[38;2;{r};{g};{b}m{text}\033[0m"


def parse_args(args):
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description="Batch process images with GeoPixel")
    parser.add_argument("--version", default="/root/mh/GeoPixel/model_merged/geopixel-7b-trained-0806",
                        help="模型路径")
    parser.add_argument("--image_dir", default="data/SAMRS/mismatch_images",
                        help="输入图片目录")
    parser.add_argument("--vis_save_dir", default="./vis_output",
                        help="可视化图像保存目录")
    parser.add_argument("--text_save_dir", default="./text_output",
                        help="文本结果保存目录")
    parser.add_argument("--query",
                        default="Can you provide a thorough description of this image? Please output with interleaved segmentation masks for the corresponding phrases.",
                        help="查询提示词")
    return parser.parse_args(args)


def load_model(args):
    """加载模型和分词器"""
    print(f'Initializing tokenizer from: {args.version}')
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        args.version,
        padding_side='right',
        use_fast=False,
        trust_remote_code=True,
    )
    tokenizer.pad_token = tokenizer.unk_token

    # 获取特殊标记ID
    seg_token_idx, bop_token_idx, eop_token_idx = [
        tokenizer(token, add_special_tokens=False).input_ids[0]
        for token in ['[SEG]', '<p>', '</p>']
    ]

    # 模型配置
    kwargs = {"torch_dtype": torch.bfloat16}
    geo_model_args = {
        "vision_pretrained": 'facebook/sam2-hiera-large',
        "seg_token_idx": seg_token_idx,
        "bop_token_idx": bop_token_idx,
        "eop_token_idx": eop_token_idx
    }

    # 加载模型
    print(f'Loading model from: {args.version}')
    model = GeoPixelForCausalLM.from_pretrained(
        args.version,
        low_cpu_mem_usage=True,
        device_map='auto',
        **kwargs,
        **geo_model_args
    )

    # 配置模型token
    model.config.eos_token_id = tokenizer.eos_token_id
    model.config.bos_token_id = tokenizer.bos_token_id
    model.config.pad_token_id = tokenizer.pad_token_id
    model.tokenizer = tokenizer
    model = model.bfloat16().eval()

    return model, tokenizer


def process_image(model, tokenizer, image_path, args, save_img=True):
    """处理单张图片并返回结果"""
    # 检查文件是否存在
    if not os.path.exists(image_path):
        print(f"File not found: {image_path}")
        return None, None

    # 推理
    with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
        response, pred_masks = model.evaluate(
            tokenizer,
            args.query,
            images=[image_path],
            max_new_tokens=300
        )

    # 提取基础文件名
    base_name = os.path.splitext(os.path.basename(image_path))[0]
    text_result = ""
    vis_path = ""

    # 用于文本文件的描述（保留[SEG]标记）
    text_file_response = response

    # 处理有分割掩码的情况
    if pred_masks and '[SEG]' in response:
        pred_masks = pred_masks[0].detach().cpu().numpy() > 0

        # 读取并处理图像
        image_np = cv2.imread(image_path)
        image_np = cv2.cvtColor(image_np, cv2.COLOR_BGR2RGB)
        save_img_arr = image_np.copy()

        # 提取描述短语
        pattern = r'<p>(.*?)</p>\s*\[SEG\]'
        matched_text = re.findall(pattern, response)
        phrases = [text.strip() for text in matched_text]

        # 处理每个分割区域
        colors = []
        for i in range(pred_masks.shape[0]):
            mask = pred_masks[i]

            # 生成随机颜色并记录
            color = [random.randint(0, 255) for _ in range(3)]
            colors.append(color)

            # 为短语着色（仅用于控制台输出）
            if matched_text:
                phrases[i] = rgb_color_text(phrases[i], *color)

            # 创建彩色掩码
            mask_rgb = np.stack([mask] * 3, axis=-1)
            color_mask = np.array(color, dtype=np.uint8) * mask_rgb

            # 叠加掩码到图像
            save_img_arr = np.where(
                mask_rgb,
                (save_img_arr * 0.5 + color_mask * 0.5).astype(np.uint8),
                save_img_arr
            )

        # 重构描述文本（用于控制台输出）
        if matched_text:
            split_desc = response.split('[SEG]')
            cleaned_segments = [re.sub(r'<p>(.*?)</p>', '', part).strip() for part in split_desc]
            reconstructed_desc = ""
            for i, part in enumerate(cleaned_segments):
                reconstructed_desc += part + ' '
                if i < len(phrases):
                    reconstructed_desc += phrases[i] + ' '
            text_result = reconstructed_desc
        else:
            text_result = response.replace("\n", "").replace("  ", " ")

        # 保存可视化图像
        if save_img:
            save_img_arr = cv2.cvtColor(save_img_arr, cv2.COLOR_RGB2BGR)
            vis_path = os.path.join(args.vis_save_dir, f"{base_name}_masked.jpg")
            cv2.imwrite(vis_path, save_img_arr)

    # 处理无分割掩码的情况
    else:
        text_result = response.replace("\n", "").replace("  ", " ")
        text_file_response = response  # 直接使用原始响应

    # 保存纯文本结果（保留[SEG]标记）
    text_path = os.path.join(args.text_save_dir, f"{base_name}.txt")
    with open(text_path, "w", encoding="utf-8") as f:
        # 移除ANSI颜色标记后保存，但保留[SEG]标记
        clean_text = re.sub(r'\033\[[0-9;]*m', '', text_file_response)
        f.write(clean_text)

    return text_result, vis_path


def main(args):
    """主处理函数"""
    args = parse_args(args)

    # 创建输出目录
    os.makedirs(args.vis_save_dir, exist_ok=True)
    os.makedirs(args.text_save_dir, exist_ok=True)

    # 加载模型
    model, tokenizer = load_model(args)

    # 获取所有图片文件
    image_files = []
    for ext in [".jpg", ".jpeg", ".png", ".bmp"]:
        image_files.extend(
            [os.path.join(args.image_dir, f)
             for f in os.listdir(args.image_dir)
             if f.lower().endswith(ext)]
        )

    print(f"Found {len(image_files)} images to process")

    # 处理每张图片
    results = []
    for image_path in tqdm(image_files, desc="Processing images"):
        base_name = os.path.basename(image_path)
        try:
            text_result, vis_path = process_image(model, tokenizer, image_path, args)
            if text_result:
                # 记录结果（文本结果包含ANSI颜色标记）
                results.append({
                    "image": base_name,
                    "text": text_result,
                    "vis_path": vis_path
                })
                print(f"\nProcessed {base_name}:")
                print(text_result)
                if vis_path:
                    print(f"Visualization saved to: {vis_path}")
        except Exception as e:
            print(f"Error processing {image_path}: {str(e)}")

    # 保存汇总结果
    summary_path = os.path.join(args.text_save_dir, "summary.txt")
    with open(summary_path, "w", encoding="utf-8") as f:
        for res in results:
            f.write(f"Image: {res['image']}\n")
            # 移除ANSI颜色标记后保存
            clean_text = re.sub(r'\033\[[0-9;]*m', '', res['text'])
            f.write(f"Result: {clean_text}\n")
            if res['vis_path']:
                f.write(f"Visualization: {res['vis_path']}\n")
            f.write("\n" + "-" * 80 + "\n\n")

    print(f"Processing complete. Results saved in {args.text_save_dir} and {args.vis_save_dir}")


if __name__ == "__main__":
    args = sys.argv[1:]
    main(args)


"""
CUDA_VISIBLE_DEVICES=0,1 python chat_batch_bk1.py \
  --image_dir data/SAMRS/mismatch_images \
  --vis_save_dir /root/mh/GeoPixel/output/batch_output/batch_vis_output \
  --text_save_dir /root/mh/GeoPixel/output/batch_output/batch_text_results
"""