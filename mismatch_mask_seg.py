import os
import json
import numpy as np
from tqdm import tqdm
from pycocotools import mask as M


def count_seg_tokens(text):
    """统计文本中[SEG]标记的数量"""
    return text.count('[SEG]')


def get_mask_count(data_item):
    """获取掩码数量（支持多边形和RLE格式）"""
    if 'polygons' in data_item:
        polygons_file = data_item['polygons']
        if not os.path.exists(polygons_file):
            print(f"[WARNING] Polygon file not found: {polygons_file}")
            return -1

        try:
            # 使用UTF-8编码打开文件
            with open(polygons_file, 'r', encoding='utf-8') as f:
                data = json.load(f)

            # 检查多边形格式
            if "polygons" in data:
                return len(data["polygons"])
            elif "annotations" in data and "polygons" in data["annotations"]:
                return len(data["annotations"]["polygons"]["polygon"])
            else:
                print(f"[WARNING] Unknown polygon format: {polygons_file}")
                return -1

        except json.JSONDecodeError:
            print(f"[WARNING] JSON parsing failed: {polygons_file}")
            return -1
        except Exception as e:
            print(f"[WARNING] Error processing polygons: {e}")
            return -1

    elif 'segmentation' in data_item:
        segm = data_item['segmentation']
        if not isinstance(segm, list):
            print("[WARNING] Segmentation is not a list")
            return -1
        return len(segm)

    return 0


def find_mismatched_files(data_path, output_file="mismatch_report.txt"):
    """
    检测掩码数量与[SEG]标记不匹配的文件
    :param data_path: 数据路径配置文件（.txt格式）
    :param output_file: 输出报告文件名
    """
    # 收集所有文件
    all_files = []
    try:
        # 使用UTF-8编码打开数据配置文件
        with open(data_path, 'r', encoding='utf-8') as f:
            lines = f.readlines()
    except UnicodeDecodeError:
        # 如果UTF-8失败，尝试GBK
        with open(data_path, 'r', encoding='gbk') as f:
            lines = f.readlines()

    for line in lines:
        line = line.strip().split(' ')
        if line[0].endswith('.json'):
            all_files.append(line[0])

    # 初始化报告
    mismatch_count = 0
    total_checked = 0
    error_files = []

    # 使用UTF-8编码打开报告文件
    with open(output_file, 'w', encoding='utf-8') as report:
        report.write("掩码数量与[SEG]标记不匹配的文件报告\n")
        report.write("=" * 60 + "\n")

        # 遍历所有JSON文件
        for json_file in tqdm(all_files, desc="检测文件中"):
            try:
                # 尝试使用UTF-8打开JSON文件
                with open(json_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)
            except UnicodeDecodeError:
                try:
                    # 如果UTF-8失败，尝试GBK
                    with open(json_file, 'r', encoding='gbk') as f:
                        data = json.load(f)
                except Exception as e:
                    report.write(f"\n[ERROR] 无法加载文件: {json_file}\n错误信息: {str(e)}\n")
                    error_files.append(json_file)
                    continue
            except Exception as e:
                report.write(f"\n[ERROR] 无法加载文件: {json_file}\n错误信息: {str(e)}\n")
                error_files.append(json_file)
                continue

            # 检查每个样本
            for i, item in enumerate(data):
                total_checked += 1

                # 只检查有掩码的样本
                if 'polygons' not in item and 'segmentation' not in item:
                    continue

                # 获取对话文本
                if 'conversations' not in item:
                    report.write(f"\n[WARNING] 文件 {json_file} 中的样本 {i} 缺少对话文本\n")
                    continue

                # 构建对话文本
                conv_text = ""
                for msg in item['conversations']:
                    conv_text += msg['value'] + " "
                seg_count = count_seg_tokens(conv_text)

                # 获取掩码数量
                mask_count = get_mask_count(item)
                if mask_count < 0:  # 错误情况
                    report.write(f"\n[ERROR] 文件 {json_file} 中的样本 {i} 掩码处理失败\n")
                    error_files.append(json_file)
                    continue

                # 检查是否匹配
                if mask_count != seg_count:
                    mismatch_count += 1
                    image_path = item.get('image', '无图像路径')

                    report.write("\n" + "=" * 60 + "\n")
                    report.write(f"[MISMATCH] 发现不匹配: 文件 {json_file}\n")
                    report.write(f"样本索引: {i}\n")
                    report.write(f"图像路径: {image_path}\n")
                    report.write(f"[SEG]标记数量: {seg_count}\n")
                    report.write(f"掩码数量: {mask_count}\n")

                    # 添加问题文本片段
                    report.write("\n对话文本片段:\n")
                    for j, msg in enumerate(item['conversations']):
                        # 截取文本并确保是ASCII字符
                        text = msg['value'][:100]
                        safe_text = ''.join(c if ord(c) < 128 else '?' for c in text)
                        report.write(f"  [{msg['from']}]: {safe_text}{'...' if len(msg['value']) > 100 else ''}\n")

        # 生成总结报告
        report.write("\n\n" + "=" * 60 + "\n")
        report.write("检测总结:\n")
        report.write(f"已检查文件数: {len(all_files)}\n")
        report.write(f"已检查样本数: {total_checked}\n")
        report.write(f"不匹配样本数: {mismatch_count}\n")
        report.write(f"错误文件数: {len(error_files)}\n")

        if error_files:
            report.write("\n错误文件列表:\n")
            for file in error_files:
                report.write(f"  - {file}\n")

    print(f"检测完成! 报告已保存到 {output_file}")
    print(f"不匹配样本数: {mismatch_count}/{total_checked}")


if __name__ == "__main__":
    # 使用示例 - 替换为你的数据路径配置文件
    # 用于检测seg标记与mask数量不匹配的情况
    data_config_path = "data.txt"

    # 运行检测
    find_mismatched_files(data_config_path)