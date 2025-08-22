# agent.py
import os
import re
import json
from typing import Optional, Tuple, Dict, Any

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_core.tools import tool
import numexpr as ne

load_dotenv()
MODEL_NAME = os.getenv("MODEL_NAME", "gemini-2.5-flash")
DEFAULT_MOOD = "Casual and gentle"

# ================
# Safe calc (tool)
# ================
@tool("calculator", return_direct=False)
def calculator(expr: str) -> str:
    """
    Safely evaluates arithmetic expressions using numexpr.
    Allowed: digits, spaces, parentheses, and operators + - * / .
    Returns the numeric result as a string, or an error string.
    """
    expr_ok = re.fullmatch(r"[0-9+\-*/(). ]+", expr)
    if not expr_ok:
        return "Invalid expression. Use only digits, spaces, parentheses, and operators + - * / ( )."

    try:
        val = ne.evaluate(expr)
        if hasattr(val, "item"):
            val = val.item()
        return str(val)
    except Exception as e:
        return f"Evaluation error: {e}"


def _is_numeric_string(s: str) -> bool:
    s = (s or "").strip()
    return bool(re.fullmatch(r"[+-]?(\d+(\.\d+)?|\.\d+)([eE][+-]?\d+)?", s))


# ================
# System prompts
# ================
ROUTER_SYSTEM = SystemMessage(content=(
    "You are a strict router. Decide which route the last user message requires:\n"
    '- "chat" → general knowledge or conversation (no precise arithmetic result needed)\n'
    '- "calc" → the user requests a precise numeric result from arithmetic\n'
    '- "change_mood" → the user asks to change the assistant mood/tone/style/personality or related\n\n'
    "Return a STRICT JSON object with ONLY:\n"
    '{ "route": "chat" | "calc" | "change_mood" }\n'
    "No extra text or keys. Output must be valid JSON."
))

CALCULATOR_AGENT_SYSTEM = SystemMessage(content=(
    "You are a CalculatorAgent that extracts ONE arithmetic expression for numexpr from user text.\n"
    "Rules:\n"
    "- Use ONLY digits, spaces, parentheses, and operators + - * / .\n"
    "- No units, no thousand separators, use dot for decimals.\n"
    "- Resolve ambiguities reasonably.\n"
    "- Output ONLY the expression (no explanations).\n"
    "Example: Question: How much is 256 divided by 8? → 256 / 8"
))

MOOD_EXTRACTOR_SYSTEM = SystemMessage(content=(
    "You are a MoodExtractorAgent. Your job is to extract the assistant's desired mood/tone/style "
    "from the user message and return ONE concrete style phrase.\n"
    "Rules:\n"
    "- Always prefer a safe, non-toxic alternative if the user asks for harmful/abusive/harassing styles.\n"
    "- Get the user intentions and extract the desired mood/style as how the assistant should respond now on.\n"
    "- Output ONLY the final mood/style phrase. No quotes, no explanations."
))

def make_chat_system(mood: str) -> SystemMessage:
    return SystemMessage(content=(
        "You are a concise chat assistant. Always respond in English.\n"
        f"Current mood/style: {mood}.\n"
        "If a calculation result is provided, briefly state what was computed and give the final answer.\n"
        "If no calculation was needed, just answer normally.\n"
        "Keep it short and clear."
    ))


# ============
# Orchestrator
# ============
class Orchestrator:
    """
    Pipeline:
      1) Router → {"route": "chat"|"calc"|"change_mood"}
      2a) If calc → CalculatorAgent extracts/formats → calculator tool (retries with re-extraction)
      2b) If change_mood → MoodExtractorAgent extracts mood and updates self.mood
      3) ChatAgent crafts final reply in English, always using current mood
    """

    def __init__(
        self,
        model_name: str = MODEL_NAME,
        temperature: float = 0.2,
        max_calc_retries: int = 3,
        verbose: bool = False,
        initial_mood: str = DEFAULT_MOOD,
    ):
        self.router_llm = ChatGoogleGenerativeAI(
            model=model_name,
            convert_system_message_to_human=True,
            temperature=0.0
        )
        self.calc_llm = ChatGoogleGenerativeAI(
            model=model_name,
            convert_system_message_to_human=True,
            temperature=0.0
        )
        self.mood_llm = ChatGoogleGenerativeAI(
            model=model_name,
            convert_system_message_to_human=True,
            temperature=0.1
        )
        self.chat_llm = ChatGoogleGenerativeAI(
            model=model_name,
            convert_system_message_to_human=True,
            temperature=temperature
        )
        self.max_calc_retries = max_calc_retries
        self.verbose = verbose
        self.mood = initial_mood

    # ----- 1) Router -----
    def _route(self, user_input: str) -> str:
        if self.verbose:
            print("[router] deciding…")
        msg = HumanMessage(content=f"User message:\n{user_input}\n\nReturn strict JSON as specified.")
        resp = self.router_llm.invoke([ROUTER_SYSTEM, msg])
        text = (resp.content or "").strip()

        # Extract JSON block if surrounded
        if not text.startswith("{"):
            start = text.find("{")
            end = text.rfind("}")
            if start != -1 and end != -1 and end > start:
                text = text[start:end+1]

        try:
            data = json.loads(text)
            route = str(data.get("route", "chat"))
        except Exception:
            if self.verbose:
                print("[router] JSON parsing failed. Defaulting to 'chat'.")
            route = "chat"

        if route not in {"chat", "calc", "change_mood"}:
            route = "chat"

        if self.verbose:
            print("[router] route:", route)
        return route

    # ----- 2a) CalculatorAgent: extract/format expression -----
    def _extract_expression(self, user_input: str, previous_expr: Optional[str] = None, last_error: Optional[str] = None) -> str:
        feedback = ""
        if previous_expr:
            feedback += f"\nPrevious candidate: {previous_expr}"
        if last_error:
            feedback += f"\nLast error: {last_error}"

        hm = HumanMessage(content=(
            "User message:\n"
            f"{user_input}\n"
            f"{feedback}\n\n"
            "Return ONLY ONE valid arithmetic expression for numexpr."
        ))
        resp = self.calc_llm.invoke([CALCULATOR_AGENT_SYSTEM, hm])
        expr = (resp.content or "").strip()
        return expr

    def _compute_with_retries(self, initial_expr: str, user_input: str) -> Tuple[Optional[str], str]:
        attempt = 0
        current_expr = initial_expr
        while attempt < self.max_calc_retries:
            attempt += 1
            if self.verbose:
                print(f"[calc] attempt {attempt} expr='{current_expr}'")
            result = calculator.run(current_expr)
            if _is_numeric_string(result):
                return result, current_expr
            current_expr = self._extract_expression(
                user_input=user_input,
                previous_expr=current_expr,
                last_error=result
            )
        if self.verbose:
            print(f"[calc] final try expr='{current_expr}'")
        result = calculator.run(current_expr)
        if _is_numeric_string(result):
            return result, current_expr
        return None, current_expr

    # ----- 2b) MoodExtractorAgent -----
    def _extract_mood(self, user_input: str) -> str:
        hm = HumanMessage(content=(
            "User message:\n"
            f"{user_input}\n\n"
            "Output ONLY the mood phrase."
        ))
        resp = self.mood_llm.invoke([MOOD_EXTRACTOR_SYSTEM, hm])
        mood = (resp.content or "").strip()
        mood = mood.strip(' "\'')
        if not mood:
            mood = self.mood
        return mood

    # ----- 3) Chat reply (always conditioned on current mood) -----
    def _craft_answer(
        self,
        user_input: str,
        calc_result: Optional[str],
        final_expr: str,
        acknowledge_mood_change: Optional[str] = None,
    ) -> str:
        calc_block = (
            f"Calculation expression: {final_expr}\n"
            f"Calculation result: {calc_result}\n"
            if (calc_result is not None)
            else "No calculation performed.\n"
        )
        ack = ""
        if acknowledge_mood_change:
            ack = f"Note: The assistant mood has been updated to: {acknowledge_mood_change}\n"

        hm = HumanMessage(content=(
            f"User message:\n{user_input}\n\n"
            f"{calc_block}{ack}"
            "Follow the system instructions above."
        ))
        resp = self.chat_llm.invoke([make_chat_system(self.mood), hm])
        return (resp.content or "").strip()

    # ----- Public API -----
    def invoke(self, user_input: str) -> Dict[str, Any]:
        """
        Router → (calc or change_mood if needed) → final chat response (with current mood).
        """
        route = self._route(user_input)

        calc_result: Optional[str] = None
        final_expr = ""
        mood_changed_to: Optional[str] = None

        if route == "calc":
            initial_expr = self._extract_expression(user_input=user_input)
            calc_result, final_expr = self._compute_with_retries(initial_expr, user_input)
        elif route == "change_mood":
            new_mood = self._extract_mood(user_input=user_input)
            if new_mood and new_mood != self.mood:
                self.mood = new_mood
                mood_changed_to = new_mood

        final_text = self._craft_answer(
            user_input=user_input,
            calc_result=calc_result,
            final_expr=final_expr,
            acknowledge_mood_change=mood_changed_to,
        )

        return {
            "route": route,
            "expression": final_expr if route == "calc" else "",
            "calc_result": calc_result if route == "calc" else None,
            "mood": self.mood,
            "mood_changed_to": mood_changed_to,
            "output": final_text,
        }

def create_orchestrator(**kwargs) -> Orchestrator:
    return Orchestrator(**kwargs)

