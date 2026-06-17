# frontend.py

import streamlit as st
import requests

# ===== 页面配置 =====
st.set_page_config(
    page_title="RAG 智能问答系统",
    page_icon="🤖",
    layout="wide"
)

# ===== 后端地址 =====
BACKEND_URL = "http://localhost:8001"

# ===== 初始化 session_state =====
if "messages" not in st.session_state:
    st.session_state.messages = []

if "session_id" not in st.session_state:
    st.session_state.session_id = None

if "current_knowledge" not in st.session_state:
    st.session_state.current_knowledge = "默认知识库 (knowledge.txt)"

# ==========================================
# 侧边栏：PDF 上传 + 知识库管理
# ==========================================
with st.sidebar:
    st.title("📚 知识库管理")

    # --- 显示当前知识库 ---
    st.subheader("📄 当前知识库")
    st.info(f"正在使用: **{st.session_state.current_knowledge}**")

    st.divider()

    # --- PDF 上传区域 ---
    st.subheader("📤 上传 PDF")

    uploaded_file = st.file_uploader(
        "选择 PDF 文件",
        type=["pdf"],
        help="上传后，系统将基于该 PDF 内容回答问题"
    )

    if uploaded_file is not None:
        # 显示文件信息
        st.write(f"📄 文件名: {uploaded_file.name}")
        st.write(f"📏 文件大小: {uploaded_file.size / 1024:.1f} KB")

        # 上传按钮
        if st.button("🚀 上传并激活", type="primary"):
            with st.spinner("正在上传和处理 PDF..."):
                try:
                    # 构造 multipart/form-data 请求
                    files = {
                        "file": (uploaded_file.name, uploaded_file.getvalue(), "application/pdf")
                    }

                    response = requests.post(
                        f"{BACKEND_URL}/upload_pdf",
                        files=files
                    )

                    if response.status_code == 200:
                        result = response.json()
                        if result["status"] == "success":
                            # 保存 session_id 到 session_state
                            st.session_state.session_id = result["session_id"]
                            st.session_state.current_knowledge = f"📄 {result['filename']} (共 {result['chunk_count']} 个文本块)"
                            st.success(f"✅ 知识库已更新！")
                            st.rerun()
                        else:
                            st.error(f"❌ 上传失败: {result['message']}")
                    else:
                        st.error(f"❌ 后端错误: {response.status_code}")
                except requests.exceptions.ConnectionError:
                    st.error("❌ 无法连接到后端，请确保后端服务已启动")
                except Exception as e:
                    st.error(f"❌ 发生错误: {str(e)}")

    st.divider()

    # --- 重置默认知识库 ---
    if st.button("🔄 恢复默认知识库"):
        st.session_state.session_id = None
        st.session_state.current_knowledge = "默认知识库 (knowledge.txt)"
        st.success("✅ 已恢复到默认知识库")
        st.rerun()

    # --- 清空对话 ---
    if st.button("🗑️ 清空对话历史"):
        st.session_state.messages = []
        st.rerun()

# ==========================================
# 主区域：对话界面
# ==========================================
st.title("🤖 RAG 智能问答系统")
st.caption("基于 DeepSeek + 向量检索的智能问答")

# 显示所有历史消息
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])

# ===== 输入框（底部） =====
if prompt := st.chat_input("请输入你的问题..."):
    # 1. 显示用户消息
    with st.chat_message("user"):
        st.write(prompt)
    st.session_state.messages.append({"role": "user", "content": prompt})

    # 2. 调用后端 API（流式）
    with st.chat_message("assistant"):
        placeholder = st.empty()
        full_answer = ""

        try:
            # 发送请求（带流式）
            response = requests.post(
                f"{BACKEND_URL}/ask_stream",
                json={
                    "text": prompt,
                    "history": st.session_state.messages,
                    "session_id": st.session_state.session_id
                },
                stream=True
            )

            if response.status_code == 200:
                # 逐块接收并显示
                for chunk in response.iter_content(chunk_size=None, decode_unicode=True):
                    if chunk:
                        full_answer += chunk
                        # 实时更新显示（带光标效果）
                        placeholder.markdown(full_answer + "▌")

                # 最终显示（移除光标）
                placeholder.markdown(full_answer)

                # 保存到历史
                st.session_state.messages.append({"role": "assistant", "content": full_answer})

            else:
                st.error(f"❌ 后端错误: {response.status_code}")
                try:
                    error_detail = response.json()
                    st.error(f"❌ 请求失败 (HTTP {response.status_code})")
                    # 展开显示具体错误
                    if "detail" in error_detail:
                        for err in error_detail["detail"]:
                            st.warning(f"📍 字段 `{'.'.join(err['loc'])}`: {err['msg']}")
                    else:
                        st.error(f"错误详情: {error_detail}")
                except:
                    st.error(f"❌ 错误: {response.text}")

        except requests.exceptions.ConnectionError:
            st.error("❌ 无法连接到后端，请确保后端服务已启动")
        except Exception as e:
            st.error(f"❌ 发生错误: {str(e)}")