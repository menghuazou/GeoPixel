import os
from huggingface_hub import snapshot_download

# 设置 Hugging Face 镜像源（国内加速）
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

# 模型 ID 和目标路径
model_id = "internlm/internlm-xcomposer2d5-7b"
target_dir = "/root/mh/models/internlm-xcomposer2d5-7b"

# 创建目标目录（若不存在）
os.makedirs(target_dir, exist_ok=True)

# 下载完整模型仓库到目标路径
snapshot_download(
    repo_id=model_id,
    local_dir=target_dir,
    # local_dir_use_symlinks=False  # 直接复制文件而非软链接（更稳定）
    endpoint="https://hf-mirror.com"
)