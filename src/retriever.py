import os
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import DashScopeEmbeddings

load_dotenv()

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DB_PATH = os.path.join(BASE_DIR, "data", "faiss_index")

def create_local_vector_db(file_path):
    """
    针对金融数据集优化的：加载 -> 处理 -> 向量化 -> 存储
    """
    documents = []
    
    # 1. 差异化加载逻辑
    if file_path.endswith('.pdf'):
        loader = PyPDFLoader(file_path)
        documents = loader.load()
        # PDF 仍然需要切分，因为一页内容太多
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
        final_docs = text_splitter.split_documents(documents)
    else:
        # 特别处理 Sentences_75Agree.txt：按行读取
        with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
            for line in f:
                if '@' in line:
                    content, label = line.strip().split('@')
                    # 把标签存入 metadata，这在后续 RAGAS 评价中极其重要
                    documents.append(Document(
                        page_content=content, 
                        metadata={"source": file_path, "label": label}
                    ))
        final_docs = documents # 短句不需要再切分

    # 2. 向量化 (Embedding)
    embeddings = DashScopeEmbeddings(
        model="text-embedding-v2", # 建议尝试 v2 或 v3，语义理解更强
        dashscope_api_key=os.getenv("DASHSCOPE_API_KEY")
    )

    # 3. 构建并保存
    vector_db = FAISS.from_documents(final_docs, embeddings)
    vector_db.save_local(DB_PATH)
    
    return vector_db.as_retriever(search_kwargs={"k": 3})

def load_local_retriever(k=3):
    """
    加载本地向量库，并支持动态调整 Top-K
    """
    embeddings = DashScopeEmbeddings(
        model="text-embedding-v2",
        dashscope_api_key=os.getenv("DASHSCOPE_API_KEY")
    )
    
    if not os.path.exists(DB_PATH):
        raise FileNotFoundError(f"未找到向量库索引：{DB_PATH}，请先运行 create_local_vector_db")

    vector_db = FAISS.load_local(
        DB_PATH, 
        embeddings, 
        allow_dangerous_deserialization=True
    )
    
    # 返回检索器，设置返回前 k 个相关片段
    return vector_db.as_retriever(search_kwargs={"k": k})