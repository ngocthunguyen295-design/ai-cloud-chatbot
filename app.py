import os
import sqlite3
from datetime import datetime, timezone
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
    conn.execute("""
        CREATE TABLE IF NOT EXISTS messages (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            provider TEXT NOT NULL DEFAULT 'Gemini',
            model TEXT NOT NULL DEFAULT '',
            role TEXT NOT NULL,
            content TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
    """)
    existing_cols = {row[1] for row in conn.execute("PRAGMA table_info(messages)").fetchall()}
    if "provider" not in existing_cols:
        conn.execute("ALTER TABLE messages ADD COLUMN provider TEXT NOT NULL DEFAULT 'Gemini'")
    if "model" not in existing_cols:
        conn.execute("ALTER TABLE messages ADD COLUMN model TEXT NOT NULL DEFAULT ''")
    conn.commit()
    conn.close()


def save_message(provider: str, model: str, role: str, content: str):
    conn = sqlite3.connect(DB_PATH)
    now_iso = datetime.now(timezone.utc).isoformat()
    conn.execute(
        "INSERT INTO messages (provider, model, role, content, created_at) VALUES (?, ?, ?, ?, ?)",
        (provider, model, role, content, now_iso),
    )
    conn.commit()
    conn.close()


def get_stats() -> int:
    conn = sqlite3.connect(DB_PATH)
    total = conn.execute("SELECT COUNT(*) FROM messages WHERE role='user'").fetchone()[0]
    conn.close()
    return total


def get_recent_messages(limit: int = 30):
    conn = sqlite3.connect(DB_PATH)
    rows = conn.execute(
        "SELECT id, provider, model, role, content, created_at FROM messages ORDER BY id DESC LIMIT ?",
        (limit,),
    ).fetchall()
    conn.close()
    return rows


def clear_saved_history():
    conn = sqlite3.connect(DB_PATH)
    conn.execute("DELETE FROM messages")
    conn.commit()
    conn.close()


def build_history_csv(rows) -> bytes:
    lines = ["id,provider,model,role,created_at,content"]
    for msg_id, prov, mdl, r, txt, ts in reversed(rows):
        safe_txt = '"' + str(txt).replace('"', '""') + '"'
        lines.append(f'{msg_id},{prov},{mdl},{r},{ts},{safe_txt}')
    return "\n".join(lines).encode("utf-8-sig")


def call_gemini(api_key: str, model_name: str, system_prompt: str, chat_history: list[dict]) -> str:
    client = genai.Client(api_key=api_key.strip())
    contents = [
        types.Content(
            role="model" if m["role"] == "assistant" else "user",
            parts=[types.Part.from_text(text=m["content"])],
        )
        for m in chat_history
    ]
    response = client.models.generate_content(
        model=model_name,
        contents=contents,
        config=types.GenerateContentConfig(system_instruction=system_prompt, temperature=0.7),
    )
    return response.text or ""


def call_openai(api_key: str, model_name: str, system_prompt: str, chat_history: list[dict]) -> str:
    client = OpenAI(api_key=api_key.strip())
    messages = [{"role": "system", "content": system_prompt}] + [
        {"role": m["role"], "content": m["content"]} for m in chat_history
    ]
    response = client.chat.completions.create(model=model_name, messages=messages, temperature=0.7)
    return response.choices[0].message.content or ""


init_db()

with st.sidebar:
    st.header("⚙️ 設定 / Cấu hình")
    provider = st.selectbox("AI Provider", ["Gemini", "OpenAI"], index=0)

    if provider == "Gemini":
        default_key = os.getenv("GEMINI_API_KEY", "")
        key_label = "Gemini API Key"
        model_options = [os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite"), "gemini-2.5-flash-lite"]
    else:
        default_key = os.getenv("OPENAI_API_KEY", "")
        key_label = "OpenAI API Key"
        model_options = [os.getenv("OPENAI_MODEL", "gpt-4o-mini"), "gpt-4.1-mini"]

    api_key = st.text_input(key_label, value=default_key, type="password")
    model_name = st.selectbox("Model", list(dict.fromkeys(model_options)), index=0)

    system_prompt = st.text_area(
        "System Prompt",
        value="你是友善且專業的雲端 AI 助理。請使用使用者的語言（繁體中文或越南文）清楚回答問題。若遇到不確定的規定或事實，請明確說明不確定，不可捏造資訊。",
        height=110,
    )

    if st.button("🗑️ 清除對話 / Xóa hội thoại", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    st.divider()
    st.caption(f"📊 已處理提問次數：{get_stats()} 次")

    with st.expander("📜 查看歷史紀錄 / Lịch sử hội thoại"):
        history_rows = get_recent_messages(limit=30)
        if not history_rows:
            st.caption("目前尚無歷史紀錄 / Chưa có lịch sử.")
        else:
            st.download_button(
                label="⬇️ 下載 CSV / Tải lịch sử",
                data=build_history_csv(history_rows),
                file_name="chat_history.csv",
                mime="text/csv",
                use_container_width=True,
            )
            confirm_delete = st.checkbox("Xác nhận xóa lịch sử đã lưu / 確認清空")
            if st.button("🗑️ Xóa lịch sử đã lưu", disabled=not confirm_delete, use_container_width=True):
                clear_saved_history()
                st.success("Đã xóa toàn bộ lịch sử đã lưu.")
                st.rerun()
            st.divider()
            for msg_id, prov, mdl, r, txt, ts in reversed(history_rows):
                who = "👤 User" if r == "user" else f"🤖 {prov} ({mdl})"
                st.markdown(f"**#{msg_id} · {who}**")
                st.caption(ts)
                st.write(txt)
                st.divider()

st.title("🤖 AI Cloud Chatbot")
st.caption(f"Provider: **{provider}** | Model: `{model_name}`")

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

prompt = st.chat_input("請輸入問題 / Nhập câu hỏi...")
if prompt is not None:
    clean_prompt = prompt.strip()
    if not clean_prompt:
        st.warning("⚠️ 請輸入有效內容 / Vui lòng nhập nội dung câu hỏi.")
        st.stop()

    clean_key = (api_key or "").strip()
    if not clean_key:
        st.error(f"⚠️ 請設定有效的 {key_label} / Vui lòng nhập {key_label} hợp lệ.")
        st.stop()

    st.session_state.messages.append({"role": "user", "content": clean_prompt})
    save_message(provider, model_name, "user", clean_prompt)
    with st.chat_message("user"):
        st.markdown(clean_prompt)

    with st.chat_message("assistant"):
        with st.spinner("思考中 / Đang trả lời..."):
            try:
                if provider == "Gemini":
                    reply = call_gemini(clean_key, model_name, system_prompt, st.session_state.messages)
                else:
                    reply = call_openai(clean_key, model_name, system_prompt, st.session_state.messages)

                if not reply.strip():
                    reply = "目前未取得明確回覆，請重新提問。"

                st.markdown(reply)
                st.session_state.messages.append({"role": "assistant", "content": reply})
                save_message(provider, model_name, "assistant", reply)
            except Exception as e:
                st.error(f"無法呼叫 {provider} API：{e}")