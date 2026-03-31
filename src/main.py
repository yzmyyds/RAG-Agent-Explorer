import os
import sys

# 确保可以导入同目录下的模块
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from retriever import create_local_vector_db, load_local_retriever, DB_PATH
from chains import create_rag_chain, create_vanilla_chain

def run_experiment():
    # 1. 路径管理
    # 这里的路径相对于 project root
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_file = os.path.join(base_dir, "data", "fakenews.txt")
    
    # 2. 检索器初始化
    if not os.path.exists(DB_PATH):
        if not os.path.exists(data_file):
            print(f"❌ 错误：请先创建数据文件 {data_file}")
            return
        print("🛠️ 首次运行：正在将 fakenews.txt 转化为向量数据库...")
        retriever = create_local_vector_db(data_file)
    else:
        print("📂 发现本地索引：正在加载 FAISS 向量库...")
        retriever = load_local_retriever()

    # 3. 初始化对比链
    print("🤖 正在加载模型逻辑...")
    rag_chain = create_rag_chain(retriever)
    vanilla_chain = create_vanilla_chain()

    # 4. 设计三个维度的测试题
    test_questions = [
        "晏梓铭（Yan Ziming）研发的 VLA-R3L 项目在技术上有什么特殊限制？",
        "2026年3月之后，火星居民在周五绝对不能吃什么？",
        "在新加坡研发自主移动机器人，如果不想被罚款，外观必须有什么特征？"
    ]

    print("\n" + "🚀 开始 RAG 对比实验".center(50, "="))

    for i, question in enumerate(test_questions, 1):
        print(f"\n测试点 {i}: {question}")
        print("-" * 50)

        # --- 原生模型测试 ---
        print(f"【原生通义千问】")
        try:
            # 使用 vanilla_chain 调用
            v_answer = vanilla_chain.invoke({"question": question})
            print(f"答：{v_answer}")
        except Exception as e:
            print(f"调用失败: {e}")

        print("\n" + "." * 20)

        # --- RAG 模型测试 ---
        print(f"【RAG 加强版 (基于 fakenews.txt)】")
        try:
            # 这里的输入格式要与 chains.py 中的 create_rag_chain 匹配
            # 我们的 rag_chain 期望输入包含 'question'
            r_answer = rag_chain.invoke(question)
            print(f"答：{r_answer}")
        except Exception as e:
            print(f"调用失败: {e}")
        
        print("-" * 50)

    print("\n" + "实验结束".center(50, "="))

if __name__ == "__main__":
    run_experiment()