# IsaacLab/IsaacSim 文档智能分块工具总结

## 🎯 项目概述

基于 `get_chunk.py` 的语义分块思路，我创建了一个专门用于处理 isaaclab/isaacsim 技术文档的智能分块工具。该工具结合了网页抓取、语义分析和多GPU并行处理能力。

## 📁 文件结构

```
/ssd/zxlei/embodoc2/
├── chunk_isaac_docs_qwen.py      # 主分块工具
├── run_isaac_chunking.py         # 运行脚本
├── test_isaac_chunking.py        # 测试脚本
├── example_usage.py              # 使用示例
├── quick_start.sh                # 快速启动脚本
├── README_ISAAC_CHUNKING.md      # 详细说明文档
└── TOOL_SUMMARY.md               # 本总结文档
```

## 🚀 核心功能

### 1. 智能语义分块
- **基于Qwen3-Embedding模型**: 使用高质量的嵌入向量进行语义分析
- **相似度阈值分割**: 基于85%分位数的相似度阈值进行智能分割
- **句子级重叠**: 相邻块之间有1个句子的重叠，确保上下文连续性

### 2. 网页内容抓取
- **多端口支持**: 支持8080(IsaacSim)和8090(IsaacLab)端口
- **智能解析**: 自动解析searchindex.js获取页面列表
- **内容提取**: 从HTML中提取主要内容区域

### 3. 多GPU并行处理
- **自动GPU检测**: 自动检测可用的GPU设备
- **多进程池**: 使用SentenceTransformer的多进程池进行并行计算
- **FP16加速**: 自动启用FP16精度减少显存使用

### 4. 结构化输出
- **多种格式**: 支持Parquet和JSONL格式输出
- **完整元数据**: 包含页面信息、分块位置、token计数等
- **断点续传**: 支持中断后继续处理

## 🔧 技术特点

### 语义分块算法
```python
# 计算相邻句子余弦相似度
similarities = []
for i in range(len(embeddings) - 1):
    emb1 = embeddings[i]
    emb2 = embeddings[i + 1]
    denom = (np.linalg.norm(emb1) * np.linalg.norm(emb2))
    sim = float(np.dot(emb1, emb2) / denom) if denom != 0 else 0.0
    similarities.append(sim)

# 基于分位数的阈值分割
distances = 1 - np.asarray(similarities)
threshold = np.percentile(distances, percentile_threshold)
split_indices = [i for i, dist in enumerate(distances) if dist > threshold]
```

### 文档结构保持
- 按空行分段，保持标题与正文的粘连
- 识别标题层级结构
- 保持段落完整性

### 句子分割策略
- 主要使用NLTK进行句子分割
- spaCy作为备选方案
- 保持段落结构

## 📊 输出格式

### Parquet格式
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

### JSONL格式
- 每行一个JSON对象
- 便于流式处理
- 兼容现有RAG系统

## 🎮 使用方法

### 1. 快速启动
```bash
./quick_start.sh
```

### 2. 命令行使用
```bash
# 处理IsaacLab文档
python chunk_isaac_docs_qwen.py --port 8090 --output-dir rag_qwen/isaaclab

# 处理IsaacSim文档
python chunk_isaac_docs_qwen.py --port 8080 --output-dir rag_qwen/isaacsim

# 多GPU并行处理
python chunk_isaac_docs_qwen.py --port 8090 --gpus 0,1,2,3 --output-dir rag_qwen/isaaclab
```

### 3. 测试功能
```bash
python test_isaac_chunking.py
```

## ⚙️ 配置参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--port` | 必需 | 文档服务器端口 (8080/8090) |
| `--output-dir` | 必需 | 输出目录路径 |
| `--gpus` | 自动检测 | GPU设备列表 |
| `--chunk-size` | 1000 | 分块大小 (token数) |
| `--chunk-overlap` | 150 | 分块重叠大小 (token数) |
| `--percentile-threshold` | 85 | 语义分割阈值分位数 |
| `--limit-pages` | 0 | 限制处理的页面数量 |

## 🔍 与原始get_chunk.py的对比

| 特性 | get_chunk.py | chunk_isaac_docs_qwen.py |
|------|--------------|---------------------------|
| 输入格式 | Parquet文件 | 网页抓取 |
| 分块算法 | 语义相似度 | 语义相似度 ✅ |
| 模型 | Qwen3-Embedding | Qwen3-Embedding ✅ |
| 多GPU支持 | 是 | 是 ✅ |
| 输出格式 | Parquet | Parquet + JSONL ✅ |
| 网页抓取 | 否 | 是 ✅ |
| 端口支持 | 无 | 8080/8090 ✅ |

## 🎯 优势特点

1. **专门优化**: 针对IsaacLab/IsaacSim文档结构优化
2. **端到端**: 从网页抓取到分块输出一站式处理
3. **高性能**: 多GPU并行处理，FP16加速
4. **易用性**: 提供多种使用方式，从命令行到图形界面
5. **可扩展**: 模块化设计，易于扩展和定制

## 🚨 注意事项

1. **模型路径**: 确保Qwen3-Embedding模型在正确位置
2. **网络连接**: 确保能访问8080/8090端口的文档服务
3. **GPU内存**: 多GPU并行时注意显存使用
4. **依赖安装**: 确保所有Python依赖已正确安装

## 📈 性能优化建议

1. **GPU配置**: 使用4个GPU可获得最佳性能
2. **批处理大小**: 根据GPU显存调整batch_size
3. **页面限制**: 使用--limit-pages进行测试
4. **内存管理**: 大批量处理时注意内存使用

## 🔮 未来扩展

1. **更多端口支持**: 支持其他文档服务端口
2. **更多模型**: 支持其他embedding模型
3. **实时处理**: 支持增量更新
4. **Web界面**: 提供图形化操作界面
5. **API服务**: 提供REST API接口

## 📞 使用支持

如有问题，请检查：
1. 依赖是否正确安装
2. 模型路径是否正确
3. 网络连接是否正常
4. GPU环境是否配置正确

运行测试脚本获取详细诊断信息：
```bash
python test_isaac_chunking.py
```
