import os
from fastapi import FastAPI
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
    global retriever, rag_chain, prompt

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
# 定义请求格式
class AskRequest(BaseModel):
    text:str
    history:list = []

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
async def ask_stream(request:AskRequest):
    """流式RAG问答接口"""
    # 声明两个全局变量
    global rag_chain,retriever

    if rag_chain is None:
        # 如果系统未初始化，返回错误
        async def error_generator():
            # yield生成器的关键字,函数暂停并保存状态,下次调用时从暂停处继续执行
            yield "⚠️ RAG 系统尚未初始化，请稍后再试"
        # 返回流式响应,media_type表示
        # 第一个参数为一个生成器,StreamingResponse会迭代该生成器
        # 每次yield一个数据块就立即发给客户端
        return StreamingResponse(error_generator(), media_type="text/plain")

    # 格式化对话历史
    def format_history(history):
        if not history:
            return "暂无对话历史"
        formatted = []
        for msg in history:
            if msg["role"] == "user":
                formatted.append(f"用户:{msg['content']}")
            elif  msg["role"] == "assistant":
                formatted.append(f"助手:{msg['content']}")

        return "\n".join(formatted)

    # ✅ 在这里截取最近的 20 条历史(10轮对话)
    recent_history = format_history(request.history)[-20:]
    # 产生正常的RAG响应流
    async def generate():
        try:
            async for chunk in rag_chain.astream({
                "question":request.text,
                "history":recent_history   # 使用传入的历史对话
            }):
                # 每次输出一个chunk记住当前状态,下次从下一个chunk输出
                yield chunk
        except Exception as e:
            yield f"❌ 出错了: {str(e)}"

    # 返回一个FastAPI响应对象，是一个流式响应，数据来源是generate()这个生成器
    return StreamingResponse(generate(),media_type="text/pain")


@app.get("/health")
def health():
    return {"status":"ok"}