# OpenClaw Prompt Testing Framework

测试 OpenClaw 长链路推理能力的框架，支持多模型对比评估。

## 四种场景类型

| 类型 | 说明 |
|------|------|
| conversation_history | 多轮对话上下文记忆 |
| multi_step_task | 任务分解与多步执行 |
| error_recovery | 错误处理与恢复 |
| cross_skill_coordination | 多技能协调 |

## 使用方法

```bash
# 生成测试用例
python src/generate_complex_prompts.py

# 评估所有用例
python src/evaluate.py

# 评估前 10 个用例 (快速测试)
python src/evaluate.py --count 10
```

## 配置文件

编辑 `config.yaml` 添加多个 API 端点和模型：

```yaml
endpoints:
  - name: openai
    base: https://api.openai.com/v1
    key: ${OPENAI_API_KEY}
    models:
      - gpt-4o
      - gpt-4o-mini

  - name: deepseek
    base: https://api.deepseek.com/v1
    key: ${DEEPSEEK_API_KEY}
    models:
      - deepseek-chat

evaluation:
  prompts_dir: src/prompts
  output_dir: results
  concurrency: 1
```

## 输出示例

每个模型评估完成后打印详细统计，最终输出对比表格：

```
╔═════════════════════════╦════════╦════════╦══════════╦═════════╗
║ Model                   ║ Total  ║ Pass   ║ Accuracy ║ Latency ║
╠═════════════════════════╬════════╬════════╬══════════╬═════════╣
║ openai/gpt-4o           ║    100 ║     85 ║ 85.0%    ║ 2.3s    ║
║ openai/gpt-4o-mini      ║    100 ║     72 ║ 72.0%    ║ 1.5s    ║
║ deepseek/deepseek-chat  ║    100 ║     78 ║ 78.0%    ║ 1.8s    ║
╚═════════════════════════╩════════╩════════╩══════════╩═════════╝
```

## 文件结构

```
config.yaml                    # 配置文件
ref/skills/                    # 技能定义
src/prompts/                   # 测试用例 (100 个)
results/                       # 评估结果 (每模型一个 JSON)
src/generate_complex_prompts.py
src/evaluate.py
```