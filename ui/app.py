import streamlit as st
import os
import sys
import json
import uuid
import time

# Thêm folder gốc vào path (để import modules.*)
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from modules.agent.config import chatbot_mode
from modules.agent.runner import answer as answer_query
from modules.utils.redis_client import create_redis_client

# Client Redis nhẹ: không import modules.utils.services ở đây vì file đó nạp model
# embedding/reranker và kết nối Qdrant ngay khi import (làm UI chết nếu Qdrant tắt).
redis_client = create_redis_client()
HISTORY_TTL_SEC = 3600


def load_history(cache_key: str):
    """Đọc lịch sử từ Redis; Redis lỗi/không chạy thì trả None (giữ session_state)."""
    try:
        cached = redis_client.get(cache_key)
    except Exception:
        return None
    if not cached:
        return None
    try:
        data = json.loads(cached)
    except Exception:
        return None
    if isinstance(data, list):
        return data
    if isinstance(data, dict) and "history" in data:
        return data.get("history", [])
    return []


def save_history(cache_key: str, history) -> bool:
    try:
        redis_client.set(cache_key, json.dumps(history, ensure_ascii=False), ex=HISTORY_TTL_SEC)
        return True
    except Exception:
        return False

# UI CONFIG
st.set_page_config(page_title="Chatbot AI", layout="wide")
st.title("🤖 Chatbot AI")

# Session init
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())

# SIDEBAR 
with st.sidebar:
    st.subheader("⚙️ Tùy chọn")
    st.write(f"**Session ID:** `{st.session_state.session_id}`")
    st.write(f"**Chế độ:** `{chatbot_mode()}`")

    if st.button("🗑️ Xóa lịch sử phiên hiện tại"):
        try:
            this_key = f"chat:{st.session_state.session_id}"
            try:
                redis_client.delete(this_key)
            except Exception:
                pass  # Redis không chạy: chỉ cần xoá lịch sử trong phiên

            # clear lịch sử trong session_state
            st.session_state.chat_history = []

            st.success("Đã xoá lịch sử cho phiên hiện tại!")
            st.info("Trang sẽ tự động reload...")
            time.sleep(0.5)
            st.rerun()
        except Exception as e:
            st.error(f"Lỗi khi xóa dữ liệu: {str(e)}")


    if st.button("🔍 Debug Redis Keys"):
        try:
            all_keys = list(redis_client.scan_iter("*"))
            if all_keys:
                st.write("**Keys trong Redis:**")
                for key in all_keys:
                    if isinstance(key, bytes):
                        key = key.decode("utf-8")
                    st.code(key)
            else:
                st.write("Redis trống!")
        except Exception as e:
            st.error(f"Lỗi khi debug: {str(e)}")

# LOAD CACHE từ Redis vào session_state
key = f"chat:{st.session_state.session_id}"
loaded_history = load_history(key)
if loaded_history is not None:
    st.session_state.chat_history = loaded_history

def render_sources(sources):
    """Hiển thị danh sách nguồn tham khảo."""
    if not sources:
        return
    with st.expander("📚 Nguồn tham khảo"):
        for src in sources:
            title = src.get("title", "Không tiêu đề")
            link = src.get("url", "")
            t = src.get("time", "")
            score = src.get("score", None)

            meta = f"{title} ({t})"
            if score is not None:
                meta += f" | score={score:.3f}"

            if link:
                st.markdown(f"- [{meta}]({link})")
            else:
                st.markdown(f"- {meta}")

def render_tool_calls(calls):
    """Hiển thị các bước agent đã gọi công cụ."""
    if not calls:
        return
    with st.expander(f"🛠️ Agent đã dùng {len(calls)} công cụ"):
        for c in calls:
            status = "✅" if c.get("ok") else "⚠️"
            args = ", ".join(f"{k}={v!r}" for k, v in (c.get("args") or {}).items())
            st.markdown(f"- {status} `{c.get('tool')}({args})` · {c.get('elapsed_sec', 0)}s")


def display_history():
    """Render lịch sử hội thoại."""
    for msg in st.session_state.chat_history:
        if not isinstance(msg, dict):
            continue
        role = msg.get("role", "user")
        content = msg.get("content", "")
        with st.chat_message(role):
            st.markdown(content)
            if role == "assistant":
                render_sources(msg.get("sources"))
                render_tool_calls(msg.get("tool_calls"))

display_history()

if user_input := st.chat_input("💬 Nhập tin nhắn của bạn..."):
    # Lịch sử trước câu hỏi này (session_state đã đồng bộ với Redis nếu có).
    history_before = [
        m for m in st.session_state.chat_history
        if isinstance(m, dict) and not str(m.get("content", "")).startswith("❌ Lỗi")
    ]
    user_msg = {"role": "user", "content": user_input}
    st.session_state.chat_history.append(user_msg)
    with st.chat_message("user"):
        st.markdown(user_input)

    with st.chat_message("assistant"):
        with st.spinner("Đang tạo câu trả lời..."):
            try:
                result = answer_query(
                    user_input,
                    session_id=st.session_state.session_id,
                    history=history_before,
                )
                response = result.answer
                sources = result.sources

                assistant_msg = {"role": "assistant", "content": response}
                if sources:
                    assistant_msg["sources"] = sources
                if result.tool_calls:
                    assistant_msg["tool_calls"] = result.tool_calls

                st.session_state.chat_history.append(assistant_msg)

                # Hiển thị output + nguồn
                st.markdown(response)
                render_sources(sources)
                render_tool_calls(result.tool_calls)

                # Lưu cache (Redis không chạy thì lịch sử vẫn nằm trong session_state)
                save_history(key, st.session_state.chat_history)

            except Exception as e:
                st.error(f"Lỗi khi xử lý: {str(e)}")
                error_msg = {"role": "assistant", "content": f"❌ Lỗi: {str(e)}"}
                st.session_state.chat_history.append(error_msg)

    st.rerun()
