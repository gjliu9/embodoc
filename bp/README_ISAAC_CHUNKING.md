# IsaacLab/IsaacSim 文档智能分块工具

基于 Qwen3-Embedding 模型的智能文档分块工具，专门用于处理 isaaclab 和 isaacsim 技术文档。

## 功能特点

- **智能语义分块**: 基于句子嵌入向量的相似度进行分块，而不是简单的固定长度分割
- **多GPU并行处理**: 支持多GPU并行计算，提高处理效率
- **网页内容抓取**: 自动从8080/8090端口抓取文档内容
- **结构保持**: 保持标题与正文的关联，按段落进行分块
- **重叠机制**: 相邻块之间有句子重叠，确保上下文连续性
- **多种输出格式**: 支持Parquet和JSONL格式输出

## 安装依赖

```bash
pip install requests beautifulsoup4 tqdm numpy pandas pyarrow \
            sentence-transformers nltk spacy tiktoken
```

安装spaCy英文模型：
```bash
python -m spacy download en_core_web_sm
```

## 使用方法

### 1. 基本使用

处理IsaacLab文档 (8090端口)：
```bash
python chunk_isaac_docs_qwen.py --port 8090 --output-dir rag_qwen/isaaclab
```

处理IsaacSim文档 (8080端口)：
```bash
python chunk_isaac_docs_qwen.py --port 8080 --output-dir rag_qwen/isaacsim
```

### 2. 多GPU并行处理

```bash
python chunk_isaac_docs_qwen.py \
    --port 8090 \
    --output-dir rag_qwen/isaaclab \
    --gpus 0,1,2,3
```

### 3. 自定义参数

```bash
python chunk_isaac_docs_qwen.py \
    --port 8090 \
    --output-dir rag_qwen/isaaclab \
    --gpus 0,1,2,3 \
    --chunk-size 1000 \
    --chunk-overlap 150 \
    --percentile-threshold 85 \
    --limit-pages 50
```

### 4. 使用运行脚本

```bash
python run_isaac_chunking.py
```

## 参数说明

- `--port`: 文档服务器端口 (8080=IsaacSim, 8090=IsaacLab)
- `--output-dir`: 输出目录路径
- `--gpus`: 使用的GPU列表，用逗号分隔，如 '0,1,2,3'
- `--limit-pages`: 限制处理的页面数量 (0=全部)
- `--chunk-size`: 分块大小 (token数，默认1000)
- `--chunk-overlap`: 分块重叠大小 (token数，默认150)
- `--percentile-threshold`: 语义分割阈值分位数 (默认85)

## 输出文件

处理完成后，输出目录将包含以下文件：

```
rag_qwen/
├── isaaclab/
│   ├── chunks.parquet      # 分块数据 (Parquet格式)
│   ├── chunks.jsonl        # 分块数据 (JSONL格式)
│   └── metadata.json       # 元数据信息
└── isaacsim/
    ├── chunks.parquet
    ├── chunks.jsonl
    └── metadata.json
```

### 分块数据结构

每个分块包含以下字段：

- `chunk_id`: 分块唯一标识符
- `text`: 分块文本内容
- `title`: 页面标题
- `page_url`: 页面URL
- `page_title`: 页面标题
- `filename`: 文件名
- `paragraph_index`: 段落索引
- `chunk_index`: 分块索引
- `token_count`: token数量
- `source`: 数据源 (isaaclab/isaacsim)

## 核心算法

### 1. 文档结构分析
- 按空行分段，保持标题与正文的粘连
- 识别标题层级结构

### 2. 句子分割
- 使用NLTK进行句子分割
- spaCy作为备选方案
- 保持段落结构

### 3. 语义分块算法
```python
# 计算相邻句子余弦相似度
similarities = []
for i in range(len(embeddings) - 1):
    emb1 = embeddings[i]
    emb2 = embeddings[i + 1]
    denom = (np.linalg.norm(emb1) * np.linalg.norm(emb2))
    sim = float(np.dot(emb1, emb2) / denom) if denom != 0 else 0.0
    similarities.append(sim)

# 计算距离并找分割点
distances = 1 - np.asarray(similarities)
threshold = np.percentile(distances, percentile_threshold)
split_indices = [i for i, dist in enumerate(distances) if dist > threshold]
```

### 4. 重叠机制
- 相邻块之间有1个句子的重叠
- 确保上下文连续性

## 配置说明

### 模型配置
- **Embedding模型**: Qwen3-Embedding-0.6B
- **模型路径**: `/data/public_model/Qwen3-Embedding-0.6B/`
- **精度**: 支持FP16加速

### 分块参数
- **分块大小**: 1000 tokens (可调整)
- **重叠大小**: 150 tokens (可调整)
- **相似度阈值**: 85%分位数 (可调整)
- **句子重叠**: 1个句子 (可调整)

## 注意事项

1. **模型路径**: 确保Qwen3-Embedding模型已下载到指定路径
2. **GPU内存**: 多GPU并行时注意显存使用
3. **网络连接**: 确保能访问8080/8090端口的文档服务
4. **依赖安装**: 确保所有Python依赖已正确安装

## 故障排除

### 1. 模型加载失败
```
错误: 加载 SentenceTransformer 模型失败
解决: 检查模型路径是否正确，确保模型文件完整
```

### 2. GPU内存不足
```
错误: CUDA out of memory
解决: 减少batch_size或使用更少的GPU
```

### 3. 网络连接失败
```
错误: 无法获取searchindex.js
解决: 检查文档服务是否运行，端口是否正确
```

### 4. 依赖缺失
```
错误: No module named 'sentence_transformers'
解决: pip install sentence-transformers
```

## 性能优化

1. **多GPU并行**: 使用`--gpus`参数指定多个GPU
2. **FP16精度**: 自动启用FP16减少显存使用
3. **批量处理**: 调整batch_size平衡速度和内存
4. **页面限制**: 使用`--limit-pages`进行测试

## 示例输出

```json
{
  "chunk_id": "a1b2c3d4e5f6g7h8",
  "text": "IsaacLab is a modular framework for reinforcement learning...",
  "title": "Getting Started",
  "page_url": "http://localhost:8090/getting_started.html",
  "page_title": "Getting Started",
  "filename": "getting_started.html",
  "paragraph_index": 0,
  "chunk_index": 0,
  "token_count": 156,
  "source": "isaaclab"
}
```
