from langmem import create_memory_manager
from langchain_openai import ChatOpenAI
from langchain.embeddings import HuggingFaceBgeEmbeddings

# 设置API密钥和模型
llm_api_key = "sk-88be0901f1f5447b8bc7cdfa2d93f9d4"
model = ChatOpenAI(model="deepseek-chat", temperature=0, openai_api_key=llm_api_key, openai_api_base='https://api.deepseek.com')

# 设置嵌入模型
embeddings = HuggingFaceBgeEmbeddings(model_name='BAAI/bge-large-zh-v1.5')

# 创建内存管理器
manager = create_memory_manager(
    model,
    instructions="Extract all noteworthy facts, events, and relationships. Indicate their importance.",
    enable_inserts=True,
)

# 定义对话内容
conversation = [
    {"role": "user", "content": "I work at Acme Corp in the ML team"},
    {"role": "assistant", "content": "I'll remember that. What kind of ML work do you do?"},
    {"role": "user", "content": "Mostly NLP and large language models"}
]

# 处理对话并提取记忆
memories = manager.invoke({"messages": conversation})

print("提取的记忆:")
print(memories)

# 测试记忆检索
print("\n" + "="*50)
print("测试记忆检索:")

# 询问关于工作的问题
test_query = [
    {"role": "user", "content": "Where do I work and what do I do?"}
]

retrieved_memories = manager.invoke({"messages": test_query})
print("检索到的记忆:")
print(retrieved_memories) 