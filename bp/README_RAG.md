# IsaacLab RAG 查询系统

基于向量检索的IsaacLab文档智能查询系统，支持语义搜索、API符号查找和混合检索。

## 🚀 快速开始

### 1. 数据准备
首先运行文档摄取脚本生成RAG数据：
```bash
python ingest_isaaclab.py --base-url http://localhost:8090 --out-dir ./rag_isaaclab
```

### 2. 基本查询
```bash
# 语义搜索
python query_isaaclab.py --query "如何创建机器人环境"

# API符号搜索
python query_isaaclab.py --query "ActuatorBase" --api-search

# 精确匹配API符号
python query_isaaclab.py --query "isaaclab.actuators.ActuatorBase" --exact-match
```

### 3. 交互式查询
```bash
python query_isaaclab.py --interactive
```

## 📋 功能特性

### 🔍 搜索类型

1. **语义搜索**：基于BGE-M3向量的智能检索
   - 理解自然语言查询
   - 支持中英文混合查询
   - 按相关度排序

2. **API符号搜索**：精确匹配API类名、方法名
   - 支持部分匹配和精确匹配
   - 快速定位API文档
   - 按匹配类型排序

3. **混合搜索**：结合语义搜索和API符号搜索
   - 智能权重分配
   - 综合排序结果
   - 避免重复结果

### 🎯 查询模式

#### 命令行模式
```bash
# 基本查询
python query_isaaclab.py --query "强化学习"

# 指定返回数量
python query_isaaclab.py --query "传感器" --top-k 10

# 不显示代码示例
python query_isaaclab.py --query "环境配置" --no-code

# 指定数据目录
python query_isaaclab.py --query "机器人" --data-dir ./my_rag_data
```

#### 交互式模式
```bash
python query_isaaclab.py --interactive
```

交互式命令：
- `强化学习` - 语义搜索
- `api:ActuatorBase` - API符号搜索
- `exact:isaaclab.actuators.ActuatorBase` - 精确匹配
- `top:10` - 设置返回结果数量
- `code:on/off` - 开启/关闭代码显示
- `help` - 显示帮助信息
- `quit` - 退出

## 📊 数据统计

当前RAG数据库包含：
- **页面数量**: 151个页面
- **文档分块**: 3,501个分块
- **API符号**: 3,994个符号
- **向量维度**: 1024维
- **总数据量**: ~63MB

## 🔧 高级用法

### 1. 批量查询
```python
from query_isaaclab import IsaacLabRAG

rag = IsaacLabRAG()
queries = ["强化学习", "机器人控制", "传感器配置"]

for query in queries:
    results = rag.search_hybrid(query, top_k=3)
    print(f"查询: {query}")
    print(rag.format_results(results))
    print("-" * 50)
```

### 2. 自定义搜索
```python
# 仅语义搜索
results = rag.search_semantic("如何创建环境", top_k=5)

# 仅API搜索
results = rag.search_api_symbols("ActuatorBase")

# 混合搜索
results = rag.search_hybrid("机器人", top_k=10, api_weight=0.3)
```

### 3. 结果处理
```python
# 获取原始结果
results = rag.search_hybrid("强化学习")

for result in results:
    if result["type"] == "semantic":
        chunk = result["chunk"]
        print(f"标题: {chunk['title']}")
        print(f"URL: {chunk['url']}")
        print(f"内容: {chunk['text'][:200]}...")
    elif result["type"] == "api":
        print(f"符号: {result['symbol']}")
        print(f"URL: {result['url']}")
```

## 📁 文件结构

```
rag_isaaclab/
├─ chunks.jsonl           # 分块文档数据
├─ pages.csv              # 页面清单
├─ api_symbols.json       # API符号映射
├─ faiss.index            # FAISS向量索引
├─ embeddings.npy         # 向量嵌入矩阵
├─ manifest.json          # 元信息
└─ chunks.checkpoint.json # 断点续传检查点
```

## 🛠️ 技术架构

### 核心组件
- **嵌入模型**: BGE-M3 (1024维向量)
- **向量索引**: FAISS IndexFlatIP
- **搜索算法**: 内积相似度计算
- **分块策略**: 按标题和段落边界分块

### 性能优化
- **FAISS索引**: 毫秒级向量检索
- **本地模型**: 避免重复下载
- **断点续传**: 支持增量更新
- **多GPU支持**: 并行向量计算

## 🎯 使用场景

1. **开发者文档查询**: 快速查找IsaacLab API使用方法
2. **代码示例搜索**: 查找特定功能的代码示例
3. **概念解释**: 理解IsaacLab的核心概念和工作原理
4. **故障排除**: 查找常见问题的解决方案
5. **学习路径**: 根据用户问题推荐相关文档

## 🔍 查询示例

### 语义查询示例
```bash
# 概念性查询
python query_isaaclab.py --query "什么是强化学习环境"

# 功能查询
python query_isaaclab.py --query "如何配置机器人传感器"

# 问题解决
python query_isaaclab.py --query "环境初始化失败怎么办"
```

### API查询示例
```bash
# 类名查询
python query_isaaclab.py --query "ManagerBasedRLEnv" --api-search

# 方法查询
python query_isaaclab.py --query "set_joint_velocity_target" --api-search

# 精确匹配
python query_isaaclab.py --query "isaaclab.actuators.ActuatorBase" --exact-match
```

## 🚨 注意事项

1. **数据更新**: 当IsaacLab文档更新时，需要重新运行摄取脚本
2. **模型依赖**: 确保BGE-M3模型已正确下载
3. **内存使用**: 向量索引会占用约14MB内存
4. **网络依赖**: 首次运行需要下载嵌入模型

## 📞 支持

如果遇到问题，请检查：
1. 数据目录是否存在且包含必要文件
2. 依赖包是否正确安装
3. 嵌入模型是否可用

更多信息请参考项目文档或提交Issue。
