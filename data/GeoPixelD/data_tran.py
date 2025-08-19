import json
import os


def convert_json(input_path, output_path, file_id):
    """
    将原始标注 JSON 转换为目标格式 JSON

    Args:
        input_path (str): 原始 JSON 文件路径
        output_path (str): 输出 JSON 文件路径
        file_id (str): 来自文件名的 ID（去除后缀）
    """
    with open(input_path, 'r', encoding='utf-8') as f:
        raw_data = json.load(f)

    # 构建目标数据结构
    converted_data = {
        "id": file_id,  # 直接使用文件名（去后缀）作为 id
        "img": raw_data["info"]["image_path"],  # 继承原始图片路径
        "gcg_description": raw_data["annotations"]["gcg_description"],  # 图像描述
        "polygons": []  # 多边形坐标数组
    }

    # 提取多边形坐标（过滤冗余字段，只保留 polygon 数组）
    for poly in raw_data["annotations"]["polygons"]:
        converted_data["polygons"].append(poly["polygon"])  # 直接提取坐标数组

    # 写入目标 JSON（indent=2 保持可读性）
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(converted_data, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    # ==================== 配置参数 ====================
    # INPUT_DIR = "../GeoPixelD/Annotation_copy"  # 原始 JSON 所在目录（需替换为实际路径）
    INPUT_DIR = "./Annotation"  # 原始 JSON 所在目录（需替换为实际路径）
    OUTPUT_DIR = "./Annotation_mh"  # 输出 JSON 保存目录（需替换为实际路径）
    # OUTPUT_DIR = "../GeoPixelD/Annotation"  # 输出 JSON 保存目录（需替换为实际路径）
    # ==================================================

    # 创建输出目录（若不存在）
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # 遍历原始 JSON 文件并转换
    for filename in os.listdir(INPUT_DIR):
        if not filename.endswith(".json"):
            continue  # 跳过非 JSON 文件

        # 提取文件名（去后缀）作为 id
        file_id = os.path.splitext(filename)[0]  # 例如 "train_70_0006.json" -> "train_70_0006"

        # 生成输入/输出路径
        input_file = os.path.join(INPUT_DIR, filename)
        output_file = os.path.join(
            OUTPUT_DIR,
            f"{file_id}.json"  # 输出文件名格式（可自定义，如保留原文件名）
        )

        # 执行转换（id 直接使用文件名）
        print(f"正在转换: {filename}...")
        convert_json(input_file, output_file, file_id=file_id)
        print(f"转换完成: {filename} -> {output_file}（ID: {file_id}）")