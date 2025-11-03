# IsaacLab RAG + LLM 智能问答系统使用指南

## 系统概述

IsaacLab RAG + LLM 智能问答系统是一个基于检索增强生成（RAG）技术的智能问答系统，专门用于回答IsaacLab机器人学习框架相关的问题。

## 功能特性

- 🔍 **智能检索**: 基于语义搜索和API符号匹配的混合检索
- 🤖 **多模型支持**: 支持OpenAI、Anthropic、Ollama、Qwen等多种大模型
- 💬 **多轮对话**: 支持上下文记忆的连续对话
- 🔧 **调试模式**: 可查看发送给大模型的完整Prompt
- 📊 **详细统计**: 显示检索结果、响应时间、Token使用量等

## 环境设置

### 1. 激活conda环境
```bash
conda activate embodoc
```

### 2. 安装依赖
```bash
pip install -r requirements.txt
```

### 3. 配置大模型API密钥
编辑 `llm_config.json` 文件，填入你的API密钥：

```json
{
  "default_provider": "openai",
  "providers": {
    "openai": {
      "api_key": "your-openai-api-key",
      "base_url": "https://api.openai.com/v1",
      "model": "gpt-4o"
    },
    "anthropic": {
      "api_key": "your-anthropic-api-key",
      "base_url": "https://api.anthropic.com",
      "model": "claude-3-sonnet-20240229"
    }
  }
}
```

## 使用方法

### 1. 命令行模式

#### 基本使用
```bash
python rag_qa_system.py --query "如何创建机器人环境？"
```

#### 高级参数
```bash
# 指定大模型提供商
python rag_qa_system.py --query "IsaacLab有哪些功能？" --provider openai

# 调整检索数量
python rag_qa_system.py --query "如何配置传感器？" --top-k 3

# 显示调试信息（Prompt）
python rag_qa_system.py --query "什么是强化学习？" --debug-prompt

# 禁用多轮对话
python rag_qa_system.py --query "如何安装IsaacLab？" --no-conversation

# 指定回答语言
python rag_qa_system.py --query "What is IsaacLab?" --language en
```

### 2. 交互式模式

```bash
python rag_qa_system.py --interactive
```

在交互式模式中，你可以：

- **直接输入问题**: 进行智能问答
- **输入 `debug`**: 开启/关闭Prompt调试模式
- **输入 `clear`**: 清空对话历史
- **输入 `config`**: 查看当前配置
- **输入 `help`**: 查看帮助信息
- **输入 `quit` 或 `exit`**: 退出系统

#### 交互式模式示例
```
🚀 IsaacLab RAG + LLM 智能问答系统
============================================================
输入 'quit' 或 'exit' 退出
输入 'clear' 清空对话历史
输入 'debug' 开启/关闭Prompt调试模式
输入 'help' 查看帮助
输入 'config' 查看当前配置
------------------------------------------------------------

🤔 请输入问题: debug
🔍 Prompt调试模式: 开启

🤔 请输入问题: 如何创建机器人环境？
🔍 检索相关文档...
📚 找到 2 个相关文档

🔍 调试模式：显示发送给大模型的Prompt
============================================================
[显示完整的Prompt内容...]

🤖 回答:
==================================================
[大模型的回答...]
```

### 3. 编程接口

```python
from rag_qa_system import RAGQASystem
from pathlib import Path

# 初始化系统
qa_system = RAGQASystem(Path("./rag_isaaclab"))
qa_system.setup_llm("openai")

# 单次问答
result = qa_system.ask("如何创建机器人环境？", top_k=3)
print(result["answer"])

# 调试模式
result = qa_system.ask("什么是IsaacLab？", debug_prompt=True)

# 多轮对话
qa_system.ask("什么是强化学习？")
qa_system.ask("在IsaacLab中如何实现？")  # 会记住之前的对话
```

## 调试功能

### Prompt调试模式

启用调试模式后，系统会显示发送给大模型的完整Prompt，包括：

1. **系统提示词**: 定义AI助手的角色和行为
2. **检索到的文档内容**: 从IsaacLab文档中检索到的相关信息
3. **用户问题**: 当前要回答的问题
4. **对话历史**: 之前的问答记录（多轮对话模式）
5. **统计信息**: 消息数量、字符数等

### 调试模式使用方法

#### 命令行
```bash
python rag_qa_system.py --query "问题" --debug-prompt
```

#### 交互式
```
🤔 请输入问题: debug
🔍 Prompt调试模式: 开启
🤔 请输入问题: 你的问题
```

#### 编程接口
```python
result = qa_system.ask("问题", debug_prompt=True)
```

## 配置说明

### 大模型配置 (llm_config.json)

```json
{
  "default_provider": "openai",
  "providers": {
    "openai": {
      "api_key": "sk-...",
      "base_url": "https://api.openai.com/v1",
      "model": "gpt-4o"
    },
    "anthropic": {
      "api_key": "sk-ant-...",
      "base_url": "https://api.anthropic.com",
      "model": "claude-3-sonnet-20240229"
    },
    "ollama": {
      "api_key": "ollama",
      "base_url": "http://localhost:11434/v1",
      "model": "llama3.1"
    },
    "qwen": {
      "api_key": "sk-...",
      "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
      "model": "qwen-plus"
    }
  }
}
```

### 系统参数

- `--provider`: 大模型提供商 (openai/anthropic/ollama/qwen)
- `--top-k`: 检索文档数量 (默认: 5)
- `--language`: 回答语言 (zh/en，默认: zh)
- `--no-conversation`: 禁用多轮对话
- `--debug-prompt`: 显示完整Prompt
- `--config`: 配置文件路径 (默认: llm_config.json)

## 示例问题

### 基础概念
- "什么是IsaacLab？"
- "IsaacLab有哪些主要功能？"
- "如何安装IsaacLab？"

### 环境配置
- "如何创建机器人环境？"
- "如何配置传感器？"
- "如何设置强化学习环境？"

### API使用
- "ActuatorBase类有哪些方法？"
- "如何创建自定义环境？"
- "ManagerBasedRLEnv如何使用？"

### 代码示例
- "如何实现随机动作智能体？"
- "如何添加自定义传感器？"
- "如何配置物理仿真参数？"

## 故障排除

### 常见问题

1. **API密钥错误**
   - 检查 `llm_config.json` 中的API密钥是否正确
   - 确认API密钥有足够的额度

2. **模型加载失败**
   - 检查网络连接
   - 确认模型名称正确
   - 检查API服务是否可用

3. **检索结果为空**
   - 检查RAG数据是否正确加载
   - 尝试调整检索参数 `--top-k`

4. **响应速度慢**
   - 减少检索数量 `--top-k`
   - 使用更快的模型
   - 检查网络延迟

### 调试步骤

1. **启用调试模式**查看完整Prompt
2. **检查配置**确认API密钥和模型设置
3. **查看日志**了解错误详情
4. **测试检索**确认RAG数据正常

## 性能优化

### 提高响应速度
- 减少 `--top-k` 参数
- 使用更快的模型（如gpt-3.5-turbo）
- 优化网络连接

### 提高回答质量
- 增加 `--top-k` 参数
- 使用更强的模型（如gpt-4o）
- 启用多轮对话模式

### 降低使用成本
- 使用本地模型（Ollama）
- 减少Token使用量
- 优化Prompt长度

## 更新日志

### v1.0.0
- 基础RAG问答功能
- 多模型支持
- 交互式模式
- 调试功能

## 技术支持

如有问题，请检查：
1. 环境配置是否正确
2. API密钥是否有效
3. 网络连接是否正常
4. 依赖包是否完整安装

---

**注意**: 使用前请确保已正确配置API密钥，并遵守相关服务的使用条款。
