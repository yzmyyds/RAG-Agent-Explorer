import os
from dotenv import load_dotenv
from langchain_community.chat_models import ChatTongyi
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_core.messages import SystemMessage, HumanMessage

load_dotenv()

def get_qwen_model(model_name="qwen-max", temperature=0.1):
    """
    实例化通义千问模型
    temperature 设为 0.1 是为了让 RAG 结果更稳定，减少随机性
    """
    return ChatTongyi(
        model_name=model_name,
        dashscope_api_key=os.getenv("DASHSCOPE_API_KEY"),
        temperature=temperature
    )

def create_rag_chain(retriever):
    """
    构建 RAG 逻辑链 (LCEL 语法)
    :param retriever: 向量数据库检索器 (由 retriever.py 提供)
    """
    llm = get_qwen_model()

    # 设计 Prompt：这是 Agent 的“大脑指令”
    # 注意：这里加入了对通义千问友好的中文指令
    template = """你是一个专业的 AI 助手。请根据提供的上下文回答问题。
    如果上下文与问题不相关，或者你无法从中得到答案，请诚实回答“我不知道”，不要编造事实。

    上下文内容：
    {context}

    待回答的问题：
    {question}

    请给出专业、简洁的回答：
    """
    
    prompt = ChatPromptTemplate.from_template(template)

    # LCEL 链式调用
    # 1. 准备输入数据 (context 来自检索器, question 直接透传)
    # 2. 传入 Prompt
    # 3. 交给 LLM 生成
    # 4. 解析输出为纯字符串
    rag_chain = (
        {"context": retriever, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )
    
    return rag_chain

def create_vanilla_chain():
    """
    创建一个原生的、没有 RAG 的链，用于对比测试
    """
    llm = get_qwen_model()
    prompt = ChatPromptTemplate.from_template("请回答以下问题：{question}")
    
    chain = (
        {"question": RunnablePassthrough()} 
        | prompt 
        | llm 
        | StrOutputParser()
    )
    return chain