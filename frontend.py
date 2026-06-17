import streamlit as st
# 用于发送HTTP请求调用后端
import requests

# 1. 设置页面标题
st.set_page_config(page_title="简单 RAG 问答")
# 页面顶部显示大标题
st.title("🤖 简单 RAG 问答系统")

# 2. 后端地址
BACKEND_URL = "http://localhost:8001/ask"

"""
Streamlit每次交互都会从头到尾运行整个脚本,所有变量都会重置
用session_state可以保存"记忆"

with是上下文管理器,自动管理资源的获取和释放
不加with无法进入容器内
"""
# 3. 初始化聊天历史（存在 st.session_state 里）
if "messages" not in st.session_state:
    # session_state用于保存数据
    st.session_state.messages = []

# 4. 显示所有历史消息
for msg in st.session_state.messages:
    # 根据消息(对话历史)中的角色创建聊天气泡
    with st.chat_message(msg["role"]):
        # 在气泡中显示消息内容
        st.write(msg["content"])


# 5. 输入框（底部）
# :=表示海象运算符,同时赋值并且判断,如果prompt为空则执行,否则返回None
if prompt := st.chat_input("请输入你的问题..."):
    # 5a. 显示用户消息
    # 这里已经确定是用户提问
    with st.chat_message("user"):
        st.write(prompt)
    # 给对话历史(状态变量messages添加历史)
    st.session_state.messages.append({"role": "user", "content": prompt})
    
    # 5b. 调用后端 API
    # 创建一个助手风格的气泡
    with st.chat_message("assistant"):
        # 显示一个加载动画,当执行里面的代码时会出现加载标志,with执行完毕后加载动画消失
        with st.spinner("正在思考..."):
            try:
                # 向后端发送一个post请求,(后端地址,请求体式json格式)
                response = requests.post(
                    "http://localhost:8001/ask_stream",
                    json={"text": prompt,
                          # 发送请求的时候将对话历史也传给后端
                          "chat_history":st.session_state.messages
                    },
                    stream=True     # 开启流式接受
                )
                # 成功状态码为200
                if response.status_code == 200:
                    # 从json中提取回答
                    # 创建空白占位符,可以往里面放内容,如果没有占位符每次write的时候都另起一行
                    placeholder = st.empty()
                    full_answer = ""
                    # iter_content表示流式读取响应内容
                    # chunk_size=None表示响应的块大小由服务器决定
                    # chunk是bytes类型，需要自动解码,注:stream响应将字符串编码成比特的形式
                    for chunk in response.iter_content(chunk_size=None,decode_unicode=True):
                        if chunk:
                            full_answer += chunk
                            # 每次都会覆盖掉原来的文本
                            placeholder.write(full_answer + "▌")

                    # 移除光标,渲染markdown格式的文本
                    placeholder.markdown(full_answer)

                    # 将回答加入到对话历史中
                    st.session_state.messages.append({"role": "assistant", "content": full_answer})
                else:
                    # 其他的情况返回错误的状态码
                    st.error(f"后端错误: {response.status_code}")
            # 其他未知错误情况，如：后端没启动，网络不通
            except Exception as e:
                st.error(f"连接后端失败: {e}")

# 清空历史
if st.button("🗑️ 清空对话"):
    st.session_state.messages = []
    st.rerun()