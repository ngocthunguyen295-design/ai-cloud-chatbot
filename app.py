import os
import sqlite3
from datetime import datetime
import streamlit as st
from dotenv import load_dotenv
from google import genai
from google.genai import types
from openai import OpenAI

load_dotenv()

st.set_page_config(page_title="AI Cloud Chatbot", page_icon="🤖", layout="centered")

DB_PATH = os.getenv("DB_PATH", "chat_history.db")


def init_db():
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS messages (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            provider TEXT NOT NULL DEFAULT 'Gemini',
            model TEXT NOT NULL DEFAULT '',
            role TEXT NOT NULL,
            content TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
        """
    )
    existing_cols = {
        row[1] for row in conn.execute("PRAGMA table_info(messages)").fetchall()
    }
    if "provider" not in existing_cols:
        conn.execute("ALTER TABLE messages ADD COLUMN provider TEXT NOT NULL DEFAULT 'Gemini'")
    if "model" not in existing_cols:
        conn.execute("ALTER TABLE messages ADD COLUMN model TEXT NOT NULL DEFAULT ''")
    conn.commit()
    conn.close()


def save_message(provider: str, model: str, role: str, content: str):
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        """
        INSERT INTO messages (provider, model, role, content, created_at)
        VALUES (?, ?, ?, ?, ?)
        """,
        (provider, model, role, content, datetime.utcnow().isoformat()),
    )
    conn.commit()
    conn.close()


def get_stats():
    conn = sqlite3.connect(DB_PATH)
    total = conn.execute("SELECT COUNT(*) FROM messages").fetchone()[0]
    by_provider = conn.execute(
        "SELECT provider, COUNT(*) FROM messages GROUP BY provider"
    ).fetchall()
    conn.close()
    return total, by_provider


def call_openai(api_key: str, model_name: str, system_prompt: str, chat_history: list[dict]) -> str:
    client = OpenAI(api_key=api_key.strip())
    messages = [{"role": "system", "content": system_prompt}] + [
        {"role": m["role"], "content": m["content"]} for m in chat_history
    ]
    response = client.chat.completions.create(
        model=model_name,
        messages=messages,
        temperature=0.7,
    )
    return response.choices[0].message.content or ""


def call_gemini(api_key: str, model_name: str, system_prompt: str, chat_history: list[dict]) -> str:
    client = genai.Client(api_key=api_key.strip())
    contents = []
    for msg in chat_history:
        gemini_role = "model" if msg["role"] == "assistant" else "user"
        contents.append(
            types.Content(
                role=gemini_role,
                parts=[types.Part.from_text(text=msg["content"])],
            )
        )
    config = types.GenerateContentConfig(
        system_instruction=system_prompt,
        temperature=0.7,
    )
    response = client.models.generate_content(
        model=model_name,
        contents=contents,
        config=config,
    )
    return response.text or ""


init_db()

# --- Sidebar cấu hình ---
with st.sidebar:
    st.header("⚙️ 設定 / Cấu hình")

    provider = st.selectbox("AI Provider", ["Gemini", "OpenAI"], index=0)

    if provider == "Gemini":
        default_key = os.getenv("GEMINI_API_KEY", os.getenv("GOOGLE_API_KEY", ""))
        key_label = "Gemini API Key"
        key_placeholder = "AIza..."
        model_options = ["gemini-3.5-flash-lite", "gemini-2.5-flash-lite", "gemini-2.5-flash"]
    else:
        default_key = os.getenv("OPENAI_API_KEY", "")
        key_label = "OpenAI API Key"
        key_placeholder = "sk-..."
        model_options = ["gpt-4o-mini", "gpt-4.1-mini"]

    api_key = st.text_input(
        key_label,
        value=default_key,
        type="password",
        placeholder=key_placeholder,
        help="Tự động đọc từ biến môi trường / Cloud Secrets nếu đã cấu hình.",
    )

    model_name = st.selectbox("Model", model_options, index=0)

    system_prompt = st.text_area(
        "System Prompt",
        value="你是友善且專業的雲端 AI 助理。請使用使用者的語言（繁體中文或越南文）清楚回答問題。",
        height=100,
    )

    if st.button("🗑️ Xóa hội thoại hiện tại"):
        st.session_state.messages = []
        st.rerun()

    st.divider()
    st.subheader("📊 Cloud DB Thống kê")
    total_msgs, provider_stats = get_stats()
    st.write(f"Tổng số tin nhắn đã lưu: **{total_msgs}**")
    for p_name, cnt in provider_stats:
        st.write(f"- {p_name}: {cnt} tin nhắn")

# --- Giao diện chính ---
st.title("🤖 AI Cloud Chatbot")
st.caption(f"Provider: **{provider}** | Model: `{model_name}`")

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

prompt = st.chat_input("請輸入問題 / Nhập câu hỏi...")

if prompt:
    clean_key = (api_key or "").strip()
    if not clean_key or clean_key == "123456":
        st.error(f"⚠️ Vui lòng nhập {key_label} hợp lệ.")
        st.stop()

    st.session_state.messages.append({"role": "user", "content": prompt})
    save_message(provider, model_name, "user", prompt)
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner(f"Đang gọi {provider} ({model_name})..."):
            try:
                if provider == "Gemini":
                    reply = call_gemini(clean_key, model_name, system_prompt, st.session_state.messages)
                else:
                    reply = call_openai(clean_key, model_name, system_prompt, st.session_state.messages)

                st.markdown(reply)
                st.session_state.messages.append({"role": "assistant", "content": reply})
                save_message(provider, model_name, "assistant", reply)
            except Exception as e:
                st.error(f"無法呼叫 {provider} API：{e}")