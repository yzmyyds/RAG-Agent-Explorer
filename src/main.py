import os
import sys
import random
import argparse

# 确保可以导入同目录下的模块
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# 假设你的文件名是 retriever.py 和 chains.py
from retriever import create_local_vector_db, load_local_retriever, DB_PATH
from chains import create_rag_chain, create_vanilla_chain

def run_experiment(rebuild=False):
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_file = os.path.join(base_dir, "data", "Sentences_75Agree.txt")
    
    # 逻辑核心：如果用户传了 rebuild 或者 本地没索引，就重建
    if rebuild or not os.path.exists(DB_PATH):
        if rebuild:
            print("🔄 检测到 --rebuild 参数，正在强制重构向量数据库...")
        else:
            print("🛠️ 首次运行，正在自动构建向量数据库...")
        retriever = create_local_vector_db(data_file)
    else:
        print("📂 发现本地索引：正在直接加载 FAISS 向量库...")
        retriever = load_local_retriever()

    # 3. 初始化对比链
    print("🤖 正在连接通义千问 API...")
    rag_chain = create_rag_chain(retriever)
    vanilla_chain = create_vanilla_chain()

    # 4. 设计针对金融数据的测试题
    # 这些题目必须在 Sentences_75Agree.txt 中有对应事实，否则 RAG 无法发挥
    # main.py 里的 test_questions
    test_questions = [
        "According to the documents, how did Ahlstrom's share perform on the NASDAQ OMX Helsinki?",
        "What was reported about Sanoma's net sales in 2010?",
        "What happened to the Finnish coffee company Meira recently?"
    ]

    print("\n" + "🚀 开始金融 RAG 对比实验 ".center(50, "="))

    for i, question in enumerate(test_questions, 1):
        print(f"\n[测试点 {i}]: {question}")
        print("-" * 50)

        # --- 原生模型测试 ---
        print(f"【原生通义千问 (盲猜模式)】")
        try:
            # 根据你的 chains.py 定义，通常输入是字典
            v_answer = vanilla_chain.invoke({"question": question})
            print(f"答：{v_answer}")
        except Exception as e:
            print(f"调用失败: {e}")

        print("\n" + "." * 20)

        # --- RAG 模型测试 ---
        print(f"【RAG 加强版 (基于本地金融库)】")
        try:
            # 这里的输入要和 rag_chain 的输入映射匹配
            r_answer = rag_chain.invoke(question)
            print(f"答：{r_answer}")
        except Exception as e:
            print(f"调用失败: {e}")
        
        print("-" * 50)

    print("\n" + "实验结束".center(50, "="))

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    # 添加一个布尔开关：只要输入 --rebuild 就会变成 True
    parser.add_argument('--rebuild', action='store_true', help='是否强制重建索引')
    args = parser.parse_args()
    
    run_experiment(rebuild=args.rebuild)