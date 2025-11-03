from sentence_transformers import SentenceTransformer
from pathlib import Path

model_name = "BAAI/bge-large-en-v1.5"
local_dir = Path("./bge-large-en-v1.5")  # 想放在项目目录

# 自动下载并缓存到 local_dir
model = SentenceTransformer(model_name, cache_folder=str(local_dir))
print(f"模型已下载到 {local_dir}")
