import os
# 新增读取和写入
from fastapi import FastAPI,UploadFile,File
# 高级文件操作,可以复制、移动、复制整个目录、删除整个目录
import shutil
# 生成唯一标识符，反正被覆盖
import uuid
# 临时文件(自动删除)
import tempfile
from pypdf import PdfReader
# 支持流式输出
from fastapi.responses import StreamingResponse
# 导入 CORS 中间件（用于处理跨域请求）
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# ===== 从原代码复制的导入 =====
import os
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
from dotenv import load_dotenv
load_dotenv()

from langchain_core.documents import Document
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from sentence_transformers import SentenceTransformer
from langchain_core.embeddings import Embeddings
from langchain_deepseek import ChatDeepSeek
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

app = FastAPI(title="RAG后端")

# 添加 CORS 中间件，允许前端跨域访问
app.add_middleware(
    CORSMiddleware,  # 指定要添加的中间件类
    # 指明哪些前端域名可以访问我的后端API
    allow_origins=["*"],  # 允许所有域名访问（生产环境建议指定具体域名）
    allow_credentials=True,  # 允许携带认证信息（如 Cookie）可以认定请求的身份
    allow_methods=["*"],  # 允许所有 HTTP 方法（GET、POST、PUT、DELETE 等）
    # 允许前端在请求中使用那些自定义的请求头
    allow_headers=["*"],  # 允许所有请求头
)

retriever = None    # 索引器
rag_chain = None    # RAG链
prompt = None       # 提示词
# 存储不同会话的向量库
session_vectorstores = {}
# 原来默认使用知识库
default_vectorstore = None
llm = None


def extract_text_from_pdf(pdf_path):
    """从PDF中提取文本"""
    try:
        reader = PdfReader(pdf_path)
        # 提取到的文本
        text = ""
        # 提取每一页的文本
        for page in reader.pages:
            page_text =  page.extract_text()
            if page_text:
                # 每一页的文本用空行分割
                text += page_text + "\n"
        return text
    except Exception as e:
        print(f'PDF读取失败:{e}')
        return None

def create_vectorstore_from_text(text, session_id, embeddings):
    """从文本中创建向量库"""
    # 创建文档对象,metadata表示文件的标签
    doc = Document(page_content=text,metadata={'source':f'session_{session_id}'})

    # 分割文本(按markdown标题+递归分割)
    headers_to_split_on = [
        ('#', 'h1'),
        ('##', 'h2'),
        ('###', 'h3'),
    ]
    markdown_splitter = MarkdownHeaderTextSplitter(headers_to_split_on=headers_to_split_on)
    # 按markdown的格式切割后的文本
    header_splits = markdown_splitter.split_text(doc.page_content)

    # 递归切割
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=150,
    )

    chunks = []
    for split in header_splits:
        # 对每个按markdown格式分割的文本块都递归分割
        smaller_chunks = text_splitter.split_documents([split])
        chunks.extend(smaller_chunks)

    # 如果是纯文本则直接用递归分割
    if not chunks:
        # 这里要传入文本对象列表
        chunks = text_splitter.split_documents([doc])
    print(f"   文本分割完成，共 {len(chunks)} 个块")

    # 创建向量库(使用临时文件夹)
    persist_dir = f"./chroma_db_{session_id}"
    vectorstore = Chroma.from_documents(
        documents=chunks,       # 文本
        embedding=embeddings,      # 向量转换器
        persist_directory=persist_dir       # 存储地址
    )

    print(f"   ✅ 向量库创建完成，共 {vectorstore._collection.count()} 个向量")
    # 返回向量对象和存储地址
    return vectorstore, persist_dir


class LocalEmbeddings(Embeddings):
    """本地嵌入模型包装器"""
    def __init__(self, model_name="BAAI/bge-small-zh-v1.5"):
        print(f"   正在加载嵌入模型: {model_name}...")
        self.model = SentenceTransformer(model_name)
        print(f"   ✅ 嵌入模型加载完成")

    def embed_documents(self, texts):
        # normalize_embeddings将向量归一化,tolist()将array数组转为list列表
        return self.model.encode(texts, normalize_embeddings=True).tolist()

    def embed_query(self, text):
        # 将单个文本向量化
        return self.model.encode([text], normalize_embeddings=True)[0].tolist()


# rag_backend.py

def init_rag_system():
    """初始化 RAG 系统：加载知识库、创建向量库、构建 RAG 链"""
    global retriever, rag_chain, prompt, llm

    print("=" * 60)
    print("🚀 正在初始化 RAG 系统...")
    print("=" * 60)

    # 1. 获取 API Key
    Deepseek_key = os.getenv("DEEPSEEK_KEY")
    if not Deepseek_key:
        raise ValueError("❌ 未找到 DEEPSEEK_KEY，请检查 .env 文件")
    print(f"✅ API密钥加载成功：{Deepseek_key[:10]}......")

    # 2. 加载知识库
    print("\n📄 正在加载知识库...")
    with open('knowledge.txt', 'r', encoding='utf-8') as f:
        knowledge_base = f.read()

    doc = Document(page_content=knowledge_base, metadata={'source': 'knowledge.txt'})
    print(f"   文档长度: {len(doc.page_content)} 个字符")

    # 3. 文本分割（按 Markdown 标题 + 递归分割）
    print("\n✂️ 正在分割文本...")
    headers_to_split_on = [
        ('#', 'h1'),
        ('##', 'h2'),
        ('###', 'h3'),
    ]

    markdown_splitter = MarkdownHeaderTextSplitter(headers_to_split_on=headers_to_split_on)
    header_splits = markdown_splitter.split_text(doc.page_content)
    print(f"   按标题划分: {len(header_splits)} 个标题块")

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=150,
    )

    chunks = []
    for split in header_splits:
        smaller_chunks = text_splitter.split_documents([split])
        chunks.extend(smaller_chunks)
    print(f"   最终文本块: {len(chunks)} 个")

    # 4. 创建向量数据库
    print("\n🔢 正在创建向量数据库...")
    embeddings = LocalEmbeddings()
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory="./chroma_db"
    )
    print(f"   ✅ 向量库创建完成，共 {vectorstore._collection.count()} 个向量")

    # 5. 创建检索器
    retriever = vectorstore.as_retriever(search_kwargs={'k': 3})
    print("   ✅ 检索器创建完成")

    # 6. 初始化 DeepSeek 模型
    print("\n🤖 正在加载 DeepSeek 模型...")
    llm = ChatDeepSeek(
        model='deepseek-chat',
        api_key=Deepseek_key,
        base_url='https://api.deepseek.com',
        temperature=0.7,
        top_p=0.9,
        max_tokens=500,
        timeout=60,
        streaming=True,
        frequency_penalty=0.5,
    )
    print("   ✅ 模型加载完成")

    # 7. 加载提示词模板
    print("\n📝 正在加载提示词...")
    with open('prompt.txt', 'r', encoding='utf-8') as f:
        prompt_template = f.read()

    prompt = ChatPromptTemplate.from_template(prompt_template)
    print(f"   ✅ 提示词加载完成，变量: {prompt.input_variables}")

    # 8. 构建 RAG 链
    print("\n🔗 正在构建 RAG 链...")

    def format_docs(docs):
        return '\n\n---\n\n'.join(doc.page_content for doc in docs)

    rag_chain = (
            {
                "knowledge": (lambda x: x.get("question", "")) | retriever | format_docs,
                "question": lambda x: x.get("question", ""),
                "chat_history": lambda x: x.get("chat_history", "暂无对话历史")
            }
            | prompt
            | llm
            | StrOutputParser()
    )
    print("   ✅ RAG 链构建完成")

    print("=" * 60)
    print("🎉 RAG 系统初始化完成！")
    print("=" * 60)



"""
asynccontextmanager:异步上下文管理器
yield之前的代码在启动时执行(初始化RAG系统)
yield之后的代码在关闭时执行(清理资源)
"""
from contextlib import asynccontextmanager
@asynccontextmanager
async def lifespan(app: FastAPI):
    """FastAPI 启动和关闭时的钩子"""
    # 启动时执行
    init_rag_system()
    yield
    # 关闭时执行（如果有需要清理的资源）
    print("🔄 RAG 系统已关闭")


def format_history(history: list) -> str:
    """格式化对话历史"""
    if not history:
        return "暂无对话历史"

    formatted = []
    for msg in history:
        role = msg.get("role", "")
        content = msg.get("content", "")
        if role == "user":
            formatted.append(f"用户：{content}")
        elif role == "assistant":
            formatted.append(f"助手：{content}")

    return "\n".join(formatted)


# 把 lifespan 挂到 app 上（修改之前的 app 定义）
app = FastAPI(title="真正的 RAG 后端", lifespan=lifespan)
from typing import  Optional
# 定义请求格式
class AskRequest(BaseModel):
    text:str
    history:list = []
    session_id: Optional[str] = None  # 用于指定哪一个知识库(PDF文件)

# 定义相应格式
class AskResponse(BaseModel):
    answer:str

# 临时测试接口
# rag_backend.py

@app.post("/ask")
def ask(request: AskRequest):
    """真正的 RAG 问答接口"""
    global rag_chain, retriever

    if rag_chain is None:
        return {"answer": "⚠️ RAG 系统尚未初始化，请稍后再试"}

    try:
        # 调用 RAG 链（注意这里用的是 invoke，不是 stream）
        answer = rag_chain.invoke({
            "question": request.text,
            "chat_history": "暂无对话历史"
        })
        return {"answer": answer}
    except Exception as e:
        return {"answer": f"❌ 出错了: {str(e)}"}


"""
await和异步函数共同使用，await的地方会先挂起程序，
执行其他的操作，await语句和其他语句是交替进行的
当等待操作完成时，从await的下一句开始执行

"""
# 流式输出
@app.post("/ask_stream")
async def ask_stream(request: AskRequest):
    """流式RAG问答接口（支持多知识库）"""
    global rag_chain, retriever, llm, prompt

    # 1. 系统初始化检查
    if rag_chain is None:
        async def error_generator():
            yield "⚠️ RAG 系统尚未初始化，请稍后再试"

        return StreamingResponse(error_generator(), media_type="text/plain")

    # 2. 确定使用哪个向量库，动态创建检索器
    active_retriever = None

    if request.session_id and request.session_id in session_vectorstores:
        # 使用上传的 PDF 知识库
        vectorstore = session_vectorstores[request.session_id]["vectorstore"]
        active_retriever = vectorstore.as_retriever(search_kwargs={'k': 3})
        print(f"📚 使用上传知识库: {session_vectorstores[request.session_id]['filename']}")
    else:
        # 使用默认知识库
        active_retriever = retriever
        print("📚 使用默认知识库: knowledge.txt")

    # 3. 格式化对话历史（只取最近20条）
    def format_history(history):
        if not history:
            return "暂无对话历史"
        formatted = []
        for msg in history:
            if msg["role"] == "user":
                formatted.append(f"用户：{msg['content']}")
            elif msg["role"] == "assistant":
                formatted.append(f"助手：{msg['content']}")
        return "\n".join(formatted)

    recent_history = format_history(request.history[-20:] if request.history else [])

    # 4. 构建动态 RAG 链（使用当前激活的检索器）
    def format_docs(docs):
        return '\n\n---\n\n'.join(doc.page_content for doc in docs)

    # 动态构建链
    dynamic_chain = (
            {
                "knowledge": (lambda x: x.get("question", "")) | active_retriever | format_docs,
                "question": lambda x: x.get("question", ""),
                "chat_history": lambda x: x.get("chat_history", "暂无对话历史")
            }
            | prompt
            | llm
            | StrOutputParser()
    )

    # 5. 生成流式响应
    async def generate():
        try:
            async for chunk in dynamic_chain.astream({
                "question": request.text,
                "chat_history": recent_history
            }):
                yield chunk
        except Exception as e:
            yield f"❌ 出错了: {str(e)}"

    return StreamingResponse(generate(), media_type="text/plain")

# 添加上传PDF的接口
@app.post("/upload_pdf")
# 这里file是UploadFile对象,File(...)表示从请求中获取文件
async def upload_pdf(file: UploadFile = File(...)):
    """
       上传 PDF 文件，创建独立的向量库
    """
    # 1. 生成唯一的 session_id
    # uuid4表示版本4按随机数生成
    session_id = str(uuid.uuid4())

    # 2. 保存临时文件
    # 创建一个临时目录
    temp_dir = tempfile.mkdtemp()
    # os.path.join表示拼接路径,将临时文件夹路径和文件名拼起来
    temp_path = os.path.join(temp_dir, file.filename)

    # 使用with语句会自动关闭文件
    # 写入且是二进制的模式
    with open(temp_path, "wb") as f:
        # 这里需要等文件读取完成
        # file是UploadFile对象
        content = await file.read()
        # 将读取到的内容写入临时文件
        f.write(content)

    print(f"📄 收到 PDF: {file.filename}, session: {session_id}")

    # 3. 提取文本
    # 从PDF文件中提取文本
    text = extract_text_from_pdf(temp_path)
    if not text:
        return {"status": "error", "message": "无法提取 PDF 文本，请确认文件不是扫描件"}

    print(f"   文本长度: {len(text)} 个字符")

    # 4. 创建向量库
    try:
        embeddings = LocalEmbeddings()
        # 提取向量库和文件路径
        vectorstore, persist_dir = create_vectorstore_from_text(text, session_id, embeddings)

        # 5. 存储到全局字典
        session_vectorstores[session_id] = {
            # 向量库
            "vectorstore": vectorstore,
            # 文件名
            "filename": file.filename,
            # 文件路径
            "persist_dir": persist_dir
        }

        # 6. 清理临时文件
        os.remove(temp_path)
        os.rmdir(temp_dir)

        return {
            "status": "success",
            "session_id": session_id,
            "filename": file.filename,
            # chunk文本数
            "chunk_count": vectorstore._collection.count()
        }

    except Exception as e:
        return {"status": "error", "message": f"向量库创建失败: {str(e)}"}
