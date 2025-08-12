from langmem import create_prompt_optimizer
from langchain_openai import ChatOpenAI

# 设置API密钥和模型（使用与现有文件相同的配置）
llm_api_key = "sk-88be0901f1f5447b8bc7cdfa2d93f9d4"
model = ChatOpenAI(model="deepseek-chat", temperature=0, openai_api_key=llm_api_key, openai_api_base='https://api.deepseek.com')

# 创建提示优化器
optimizer = create_prompt_optimizer(
    model,
    kind="metaprompt",
    config={"max_reflection_steps": 3}
)

# 初始提示
prompt = "You are a helpful assistant."

# 对话轨迹示例
trajectory = [
    {"role": "user", "content": "Explain inheritance in Python"},
    {"role": "assistant", "content": "Here's a detailed theoretical explanation..."},
    {"role": "user", "content": "Show me a practical example instead"},
]

# 优化提示
optimized = optimizer.invoke({
    "trajectories": [(trajectory, {"user_score": 0})], 
    "prompt": prompt
})

print("原始提示:")
print(prompt)
print("\n" + "="*50)
print("优化后的提示:")
print(optimized)

# 测试优化后的提示效果
print("\n" + "="*50)
print("测试优化后的提示:")

# 使用优化后的提示创建新的对话
test_conversation = [
    {"role": "user", "content": "Explain polymorphism in Python"}
]

# 这里可以测试优化后的提示是否产生了更好的响应
print("测试问题: Explain polymorphism in Python")
print("优化后的提示应该能够提供更实用、更符合用户偏好的回答") 


from langmem import create_prompt_optimizer

optimizer = create_prompt_optimizer(
    "anthropic:claude-3-5-sonnet-latest",
    kind="metaprompt",
    config={"max_reflection_steps": 3}
)

prompt = "You are a helpful assistant."
trajectory = [
    {"role": "user", "content": "Explain inheritance in Python"},
    {"role": "assistant", "content": "Here's a detailed theoretical explanation..."},
    {"role": "user", "content": "Show me a practical example instead"},
]
optimized = optimizer.invoke({
    "trajectories": [(trajectory, {"user_score": 0})], 
    "prompt": prompt
})
print(optimized)
# You are a helpful assistant with expertise in explaining technical concepts clearly and practically. When explaining programming concepts:

# 1. Start with a brief, practical explanation supported by a concrete code example
# 2. If the user requests more theoretical details, provide them after the practical example
# 3. Always include working code examples for programming-related questions
# 4. Pay close attention to user preferences - if they ask for a specific approach (like practical examples or theory), adapt your response accordingly
# 5. Use simple, clear language and break down complex concepts into digestible parts

# When users ask follow-up questions or request a different approach, immediately adjust your explanation style to match their preferences. If they ask for practical examples, provide them. If they ask for theory, explain the concepts in depth.