# AI Assistant with Router, Calculator, and Mood Control

This project implements a simple conversational AI assistant powered by **LangChain** and **Google Gemini models**, wrapped in a **Streamlit** interface.  
The assistant can:
- Answer general questions directly.
- Detect and perform arithmetic calculations using a safe `numexpr` calculator tool.
- Allow the user to **change the assistant's mood/style** dynamically (e.g., "be more formal", "be playful with emojis").

---

## How to Run

1. **Clone the repository** (or copy the project files into a working directory).

2. **Install dependencies**:
```bash
pip install -r requirements.txt
```

3. **Set your environment variables**:  
Create a `.env` file in the project root with at least:
```
GOOGLE_API_KEY=your_google_api_key_here
MODEL_NAME=gemini-2.5-flash
```

4. **Start the Streamlit app**:
```bash
python -m streamlit run app.py
```

5. Open the app in your browser at:  
http://localhost:8501

---

## Implementation Logic

The assistant is structured around a **Router-Orchestrator pattern**:

### Router Agent
- Examines each user input.  
- Chooses one of three routes:  
  - `"chat"` → answer directly.  
  - `"calc"` → extract an arithmetic expression and compute it.  
  - `"change_mood"` → update the assistant’s mood/style.  

### Calculator Agent
- Extracts and formats a single valid arithmetic expression compatible with `numexpr`.  
- If evaluation fails, retries up to 3 times by reformulating the expression.  

### Calculator Tool
- Uses `numexpr` to safely evaluate mathematical expressions (digits, parentheses, + - * /).  

### Mood Extractor Agent
- Extracts a short phrase describing the mood/tone (e.g., "formal and professional", "playful with emojis").  
- Unsafe requests (like "disrespectful") are sanitized to the closest safe alternative (e.g., "assertive but respectful").  
- Updates a **global mood variable** that is always injected into the final chat prompt.  

### Chat Agent
- Generates the final conversational response.  
- Its tone and style are conditioned by the **current mood** variable.  

### Streamlit Frontend
- Provides a chat-style interface.  
- Shows the current mood and allows dynamic reconfiguration of parameters (`MODEL_NAME`, retries, etc.).  
- Displays debug info for transparency (route, extracted expression, calculation result, mood).  

---

## What I Learned

- **LangChain Optimizations**: I had already used LangChain before, but I approached this project as an opportunity to learn better ways of applying it — specifically to design proper agent flows using the framework effectively.  
- **Tool Use with LangChain**: Wrapping `numexpr` as a tool provides a safe and controlled way to handle math requests.    

---

## What I Would Do With More Time

- **Add Memory**: Incorporate conversational memory so the assistant recalls previous user queries and moods across sessions.  
- **Improve Mood Control**: Expand the mood system with predefined personas and better normalization for ambiguous mood requests.  
- **Streaming Responses**: Use token-level streaming in Streamlit to display answers as they are generated.  
- **More Tools**: Extend the assistant with additional external APIs (e.g., weather, Wikipedia, finance) and let the router decide when to call them.  

---
