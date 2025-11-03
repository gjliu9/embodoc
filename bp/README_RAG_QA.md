# IsaacLab RAG + LLM 智能问答系统

基于RAG检索和远程大模型的IsaacLab文档智能问答系统，支持多种大模型提供商和多轮对话。

## 🚀 功能特性

### 🔍 智能检索
- **RAG检索**: 基于BGE-M3向量的语义搜索
- **API符号查找**: 精确匹配API类名、方法名
- **混合检索**: 结合语义搜索和API符号搜索
- **上下文管理**: 智能组织检索结果为上下文

### 🤖 大模型集成
- **多提供商支持**: OpenAI、Anthropic、Ollama、通义千问
- **智能问答**: 基于检索内容生成准确回答
- **多轮对话**: 支持上下文记忆的连续对话
- **多语言支持**: 中文和英文问答

### 📊 高级功能
- **来源追踪**: 显示回答的文档来源
- **性能监控**: 响应时间和Token使用统计
- **配置管理**: 灵活的模型配置和切换
- **错误处理**: 完善的错误处理和回退机制

## 📋 快速开始

### 1. 环境准备
```bash
# 安装依赖
pip install requests openai anthropic

# 生成RAG数据（如果还没有）
python ingest_isaaclab.py --base-url http://localhost:8090 --out-dir ./rag_isaaclab
```

### 2. 配置大模型
编辑 `llm_config.json` 文件，填入你的API密钥：
```json
{
  "default_provider": "openai",
  "providers": {
    "openai": {
      "api_key": "sk-your-openai-api-key",
      "base_url": "https://api.openai.com/v1",
      "model": "gpt-3.5-turbo"
    },
    "anthropic": {
      "api_key": "sk-ant-your-anthropic-api-key",
      "base_url": "https://api.anthropic.com/v1",
      "model": "claude-3-sonnet-20240229"
    }
  }
}
```

### 3. 基本使用
```bash
# 单次问答
python rag_qa_system.py --query "如何创建机器人环境"

# 交互式问答
python rag_qa_system.py --interactive --provider openai

# 使用特定模型
python rag_qa_system.py --query "强化学习" --provider anthropic
```

## 🔧 详细用法

### 命令行参数

```bash
python rag_qa_system.py [选项]

选项:
  --query TEXT           要询问的问题
  --data-dir PATH        RAG数据目录 (默认: ./rag_isaaclab)
  --provider {openai,anthropic,ollama,qwen}
                         大模型提供商 (默认: openai)
  --top-k INTEGER        检索文档数量 (默认: 5)
  --interactive          交互式模式
  --language {zh,en}     回答语言 (默认: zh)
  --no-conversation      禁用多轮对话
  --config PATH          大模型配置文件路径 (默认: llm_config.json)
```

### 交互式命令

在交互模式下，支持以下命令：
- `问题` - 直接提问
- `clear` - 清空对话历史
- `config` - 查看当前配置
- `help` - 显示帮助信息
- `quit/exit` - 退出系统

### 编程接口

```python
from rag_qa_system import RAGQASystem

# 初始化系统
qa_system = RAGQASystem(Path("./rag_isaaclab"), "llm_config.json")

# 设置大模型
qa_system.setup_llm("openai")

# 单次问答
result = qa_system.ask("如何创建机器人环境？")
print(result["answer"])

# 多轮对话
qa_system.ask("什么是IsaacLab？")
qa_system.ask("它有哪些主要功能？")  # 会记住之前的对话

# 清空对话历史
qa_system.clear_conversation()
```

## 🏗️ 系统架构

### 核心组件

1. **RAG检索模块** (`query_isaaclab.py`)
   - 语义搜索
   - API符号搜索
   - 混合检索

2. **大模型集成模块** (`llm_integration.py`)
   - 多提供商支持
   - 统一接口
   - 错误处理

3. **问答系统** (`rag_qa_system.py`)
   - 上下文管理
   - 对话历史
   - 结果格式化

### 工作流程

```
用户问题 → RAG检索 → 上下文构建 → 大模型生成 → 结果返回
    ↓           ↓           ↓           ↓
  问题理解   相关文档    提示词构建   智能回答
```

## 🔌 支持的大模型

### OpenAI
```json
{
  "openai": {
    "api_key": "sk-your-key",
    "base_url": "https://api.openai.com/v1",
    "model": "gpt-3.5-turbo"
  }
}
```

### Anthropic Claude
```json
{
  "anthropic": {
    "api_key": "sk-ant-your-key",
    "base_url": "https://api.anthropic.com/v1",
    "model": "claude-3-sonnet-20240229"
  }
}
```

### Ollama (本地)
```json
{
  "ollama": {
    "api_key": "",
    "base_url": "http://localhost:11434",
    "model": "llama2"
  }
}
```

### 通义千问
```json
{
  "qwen": {
    "api_key": "your-qwen-key",
    "base_url": "https://dashscope.aliyuncs.com/api/v1",
    "model": "qwen-turbo"
  }
}
```

## 📊 使用示例

### 基本问答
```bash
# 概念性问题
python rag_qa_system.py --query "什么是IsaacLab？"

# 技术问题
python rag_qa_system.py --query "如何配置机器人传感器？"

# API查询
python rag_qa_system.py --query "ActuatorBase类有哪些方法？"
```

### 高级用法
```bash
# 使用特定模型和更多检索结果
python rag_qa_system.py --query "强化学习环境" --provider anthropic --top-k 10

# 英文问答
python rag_qa_system.py --query "How to create robot environment" --language en

# 禁用多轮对话
python rag_qa_system.py --query "环境配置" --no-conversation
```

### 交互式对话
```bash
python rag_qa_system.py --interactive --provider openai

🤔 请输入问题: 什么是IsaacLab？
🤖 回答: IsaacLab是一个统一的机器人学习框架...

🤔 请输入问题: 它有哪些主要功能？
🤖 回答: 基于之前的介绍，IsaacLab的主要功能包括...
```

## 🎯 应用场景

1. **开发助手**: 快速查找API使用方法和代码示例
2. **学习指导**: 理解IsaacLab的核心概念和工作原理
3. **问题解决**: 查找常见问题的解决方案
4. **代码审查**: 获取最佳实践建议
5. **文档导航**: 快速定位相关文档和资源

## ⚙️ 配置说明

### 模型配置
- `api_key`: API密钥
- `base_url`: API基础URL
- `model`: 模型名称
- `temperature`: 生成温度 (0.0-1.0)
- `max_tokens`: 最大Token数

### 检索配置
- `top_k`: 检索文档数量
- `max_context_length`: 最大上下文长度
- `use_conversation`: 是否使用多轮对话

## 🚨 注意事项

1. **API密钥安全**: 不要将API密钥提交到版本控制系统
2. **成本控制**: 大模型API调用会产生费用，注意使用量
3. **网络依赖**: 需要稳定的网络连接访问API
4. **数据更新**: 当IsaacLab文档更新时，需要重新生成RAG数据

## 🔧 故障排除

### 常见问题

1. **API调用失败**
   - 检查API密钥是否正确
   - 确认网络连接正常
   - 查看API配额是否充足

2. **检索结果为空**
   - 确认RAG数据已正确生成
   - 尝试使用更通用的关键词
   - 增加检索数量 (`--top-k`)

3. **回答质量不佳**
   - 尝试不同的模型
   - 调整检索参数
   - 使用更具体的问题

### 调试模式
```bash
# 查看详细错误信息
python rag_qa_system.py --query "测试问题" --provider openai 2>&1 | tee debug.log
```

## 📈 性能优化

1. **本地模型**: 使用Ollama运行本地模型，避免网络延迟
2. **缓存机制**: 可以添加结果缓存减少重复计算
3. **批量处理**: 对于多个问题可以批量处理
4. **模型选择**: 根据需求选择合适的模型

## 🤝 贡献指南

欢迎提交Issue和Pull Request来改进这个系统！

## 📄 许可证

本项目采用MIT许可证。
