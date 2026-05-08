"""
Gemini stock-price chatbot — a tool-calling demo.

The agent loop (same shape as 1_foundations/lab 3):

    user msg -> LLM -> [maybe tool_calls] -> we run tool -> result back -> LLM -> reply

Why OpenAI SDK + Gemini? Google exposes an OpenAI-compatible endpoint, so
the message/tool-call shape is identical to what we used with GPT. Switching
providers is just `base_url` + `api_key` + a different model name.

Run from repo root:
    uv run my_work/gemini_stock_chatbot.py
"""

import os
import json
from dotenv import load_dotenv
from openai import OpenAI
from polygon import RESTClient

load_dotenv(override=True)


# 1. The tool itself — just a regular Python function. ----------------------
# The model never executes this; we do, after the model asks us to.

polygon_client = RESTClient(api_key=os.environ["POLYGON_API_KEY"])


def get_stock_price(ticker: str) -> dict:
    """Return the latest available close price for a ticker like 'AAPL'."""
    ticker = ticker.upper()
    bars = polygon_client.get_previous_close_agg(ticker)
    if not bars:
        return {"ticker": ticker, "error": "no data found"}
    bar = bars[0]
    return {
        "ticker": ticker,
        "close": bar.close,
        "open": bar.open,
        "high": bar.high,
        "low": bar.low,
        "volume": bar.volume,
    }


# 2. The tool schema — how the LLM "sees" the tool. -------------------------
# The model only ever sees this JSON. The name + description are the only
# signal it has for *when* to call this tool, so write them carefully.

TOOL_SCHEMA = [
    {
        "type": "function",
        "function": {
            "name": "get_stock_price",
            "description": "Get the latest market close price for a stock ticker symbol.",
            "parameters": {
                "type": "object",
                "properties": {
                    "ticker": {
                        "type": "string",
                        "description": "Stock ticker symbol, e.g. 'AAPL', 'TSLA', 'MSFT'.",
                    },
                },
                "required": ["ticker"],
            },
        },
    }
]

# Router: name -> callable. This is the "we" in "we run the tool".
TOOL_REGISTRY = {"get_stock_price": get_stock_price}


# 3. The model — Gemini via the OpenAI-compatible endpoint. -----------------

gemini = OpenAI(
    api_key=os.environ.get("GEMINI_API_KEY") or os.environ["GOOGLE_API_KEY"],
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
)
MODEL = "gemini-2.5-flash"

SYSTEM_PROMPT = (
    "You are a friendly stock market assistant. "
    "When a user asks about a stock's price, call get_stock_price with the "
    "correct ticker symbol. Always quote the close price in your reply. "
    "If the question isn't about stocks, just answer normally without tools."
)


# 4. The chat loop. ---------------------------------------------------------

def run_tool(tool_call) -> dict:
    """Look up the tool by name and call it with the model's parsed args."""
    fn = TOOL_REGISTRY[tool_call.function.name]
    args = json.loads(tool_call.function.arguments)
    return fn(**args)


def chat() -> None:
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    print("Stock chat (Gemini). Type 'quit' to exit.\n")

    while True:
        user_input = input("You: ").strip()
        if not user_input:
            continue
        if user_input.lower() in {"quit", "exit"}:
            return
        messages.append({"role": "user", "content": user_input})

        # Inner loop: keep cycling while the model wants more tool calls.
        # In practice this usually runs once or twice per user turn.
        while True:
            resp = gemini.chat.completions.create(
                model=MODEL,
                messages=messages,
                tools=TOOL_SCHEMA,
            )
            msg = resp.choices[0].message
            messages.append(msg)

            if not msg.tool_calls:
                print(f"Bot: {msg.content}\n")
                break

            for tc in msg.tool_calls:
                result = run_tool(tc)
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": json.dumps(result),
                    }
                )


if __name__ == "__main__":
    chat()
