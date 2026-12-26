"""主流模型架构分析。每个示例可以单独运行。"""


# 示例 1
configs = [
    ("LLaMA 7B", 32, 2 * 32 * 128),
    ("Qwen2.5-7B", 28, 2 * 4 * 128),
    ("DeepSeek-V2 MLA", 60, 512 + 64),
]
for name, layers, width in configs:
    print(name, layers * width * 4096 * 2 / 2**20, "MiB")
