from pydantic import BaseModel, Field
from langmem import create_memory_manager
from langchain_openai import ChatOpenAI
from langchain.embeddings import HuggingFaceBgeEmbeddings

class Episode(BaseModel):
    """An episode captures how to handle a specific situation, including the reasoning process
    and what made it successful."""

    observation: str = Field(
        ..., 
        description="The situation and relevant context"
    )
    thoughts: str = Field(
        ...,
        description="Key considerations and reasoning process"
    )
    action: str = Field(
        ...,
        description="What was done in response"
    )
    result: str = Field(
        ...,
        description="What happened and why it worked"
    )

# 设置API密钥和模型（使用与sematic_memory.py相同的配置）
llm_api_key = "sk-88be0901f1f5447b8bc7cdfa2d93f9d4"
model = ChatOpenAI(model="deepseek-chat", temperature=0, openai_api_key=llm_api_key, openai_api_base='https://api.deepseek.com')

# 设置嵌入模型
embeddings = HuggingFaceBgeEmbeddings(model_name='BAAI/bge-large-zh-v1.5')

# 创建内存管理器，使用Episode模式
manager = create_memory_manager(
    model,
    schemas=[Episode],
    instructions="Extract examples of successful interactions. Include the context, thought process, and why the approach worked.",
    enable_inserts=True,
)

# 示例对话
conversation = [
    {"role": "user", "content": "What's a binary tree? I work with family trees if that helps"},
    {"role": "assistant", "content": "A binary tree is like a family tree, but each parent has at most 2 children. Here's a simple example:\n   Bob\n  /  \\\nAmy  Carl\n\nJust like in family trees, we call Bob the 'parent' and Amy and Carl the 'children'."},
    {"role": "user", "content": "Oh that makes sense! So in a binary search tree, would it be like organizing a family by age?"},
]

# 处理对话并提取记忆
memories = manager.invoke({"messages": conversation})

print("提取的Episode记忆:")
print(memories)

# 测试记忆检索
print("\n" + "="*50)
print("测试Episode记忆检索:")

# 询问关于教学策略的问题
test_query = [
    {"role": "user", "content": "What teaching strategies worked well in our conversation?"}
]

retrieved_memories = manager.invoke({"messages": test_query})
print("检索到的Episode记忆:")
print(retrieved_memories) 