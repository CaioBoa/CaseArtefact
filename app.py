import os
import streamlit as st
from dotenv import load_dotenv

from agent import create_orchestrator
from agent import DEFAULT_MOOD

load_dotenv()

st.set_page_config(page_title="AI Assistant (Router/Calc/Mood)")

with st.sidebar:
    st.header("Config")
    model_name = st.text_input("MODEL_NAME", os.getenv("MODEL_NAME", "gemini-2.5-flash"))
    verbose = st.toggle("Verbose logs", value=False)
    max_retries = st.number_input("Max calc retries", min_value=1, max_value=10, value=3)
    default_mood = st.text_input("Initial mood (AI_MOOD)", os.getenv("AI_MOOD", DEFAULT_MOOD))
    st.caption("LLM answers in English. Mood influences the chat style.")

new_cfg = {
    "model_name": model_name,
    "verbose": verbose,
    "max_retries": int(max_retries),
    "initial_mood": default_mood,
}

if "orc" not in st.session_state or "cfg" not in st.session_state:
    st.session_state.orc = create_orchestrator(
        model_name=new_cfg["model_name"],
        verbose=new_cfg["verbose"],
        max_calc_retries=new_cfg["max_retries"],
        initial_mood=new_cfg["initial_mood"],
    )
    st.session_state.cfg = new_cfg
else:
    if st.session_state.cfg != new_cfg:
        st.session_state.orc = create_orchestrator(
            model_name=new_cfg["model_name"],
            verbose=new_cfg["verbose"],
            max_calc_retries=new_cfg["max_retries"],
            initial_mood=new_cfg["initial_mood"],
        )
        st.session_state.cfg = new_cfg

orc = st.session_state.orc

if "messages" not in st.session_state:
    st.session_state.messages = []

st.title("Assistant with Router + CalculatorAgent")
st.caption("Routes to chat, calculator, or mood change. Try: 'Change your mood to playful with emojis.' or 'Compute 128*46'.")

st.info(f"**Current mood:** {orc.mood}")

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])

user_input = st.chat_input("Type your message...")

if user_input:
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                result = orc.invoke(user_input)
                answer = result.get("output", "(no output)")
            except Exception as e:
                answer = f"Error: {e}"
                result = {}

        st.markdown(answer)
        with st.expander("Debug info", expanded=False):
            st.json({
                "route": result.get("route"),
                "expression": result.get("expression"),
                "calc_result": result.get("calc_result"),
                "mood": result.get("mood"),
                "mood_changed_to": result.get("mood_changed_to"),
                "config": st.session_state.cfg,
            })

    st.session_state.messages.append({"role": "assistant", "content": answer})

st.divider()
st.markdown(
    "  Examples: \n"
    "- *Change your mood to dry and professional.*\n"
    "- *How much is (256/8) + 3?*\n"
    "- *Who was Albert Einstein?*"
)
