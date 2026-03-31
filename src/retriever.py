import os
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import DashScopeEmbeddings

load_dotenv()

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DB_PATH = os.path.join(BASE_DIR, "data", "faiss_index")

def create_local_vector_db(file_path):
    """
    核心四步走：加载 -> 切分 -> 向量化 -> 存储
    """
    
    # 1. 加载文档 (自动根据后缀判断)
    if file_path.endswith('.pdf'):
        loader = PyPDFLoader(file_path)
    else:
        loader = TextLoader(file_path, encoding='utf-8')
    
    documents = loader.load()

    # 2. 文本切分 (Chunking)
    # 这里的参数设置是面试常考点：
    # chunk_size: 每个块的大小
    # chunk_overlap: 块与块之间的重叠，防止语义在切割处丢失
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500, 
        chunk_overlap=50
    )
    texts = text_splitter.split_documents(documents)

    # 3. 向量化 (Embedding)
    # 使用通义千问配套的 Embedding 模型
    embeddings = DashScopeEmbeddings(
        model="text-embedding-v1",
        dashscope_api_key=os.getenv("DASHSCOPE_API_KEY")
    )

    # 4. 构建并保存向量数据库 (FAISS)
    vector_db = FAISS.from_documents(texts, embeddings)
    
    # 将索引保存到本地，下次不用重新请求 API 浪费钱
    vector_db.save_local(DB_PATH)
    
    return vector_db.as_retriever()

def load_local_retriever():
    """
    直接加载已经存在的本地向量库
    """
    embeddings = DashScopeEmbeddings(
        model="text-embedding-v1",
        dashscope_api_key=os.getenv("DASHSCOPE_API_KEY")
    )
    vector_db = FAISS.load_local(DB_PATH, embeddings, allow_dangerous_deserialization=True)
    return vector_db.as_retriever()