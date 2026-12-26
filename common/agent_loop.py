"""The tool-calling loop from Week 1, made reusable.

The idea is the same as week1/agent.py:
  1. the LLM decides which tools to call,
  2. we run the tools and give the results back,
  3. repeat until it stops asking for tools,
  4. then force the final answer into a Pydantic schema.

`run_agent` is for normal (sync) tools. `arun_agent` is the async version,
which MCP tools need (Week 3).
"""
from typing import Type, TypeVar

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)

# Every step re-sends the whole conversation to the LLM, so long tool outputs add up fast.
# Groq's free tier allows only a few thousand tokens per minute, so we keep each result short.
MAX_TOOL_CHARS = 3500

FINAL_ASK = "Now give your final answer in the required format. Use only what the tools returned."


def _clip(text: str) -> str:
    return text if len(text) <= MAX_TOOL_CHARS else text[:MAX_TOOL_CHARS] + "\n...[cut]"


def _explain(e: Exception) -> RuntimeError:
    """Turn common API errors into something a human can act on."""
    msg = str(e)
    low = msg.lower()
    if "413" in msg or "request too large" in low or "tokens per minute" in low:
        hint = ("The request was too big for your Groq free-tier limit. Try: set GROQ_MODEL=openai/gpt-oss-20b "
                "in .env, re-ingest with --chunk-size 800, or lower max_steps.")
    elif "429" in msg or "rate limit" in low:
        hint = "Groq rate limit hit. Wait 1 minute and run again."
    elif "401" in msg or "invalid api key" in low:
        hint = "Your GROQ_API_KEY is wrong. Copy it again from console.groq.com into .env."
    elif "model" in low and ("not found" in low or "decommissioned" in low):
        hint = "This model isn't available on Groq any more. Change GROQ_MODEL in .env (see console.groq.com/docs/models)."
    else:
        return RuntimeError(msg)
    return RuntimeError(f"{hint}\n\nOriginal error: {msg[:300]}")


def _run_tool_sync(tool_map, call):
    try:
        return tool_map[call["name"]].invoke(call["args"])
    except KeyError:
        return {"error": f"No tool called {call['name']}. Available: {list(tool_map)}"}
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}"}


async def _run_tool_async(tool_map, call):
    try:
        return await tool_map[call["name"]].ainvoke(call["args"])
    except KeyError:
        return {"error": f"No tool called {call['name']}. Available: {list(tool_map)}"}
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}"}


def run_agent(llm, tools, system: str, question: str, schema: Type[T],
              max_steps: int = 6, verbose: bool = True) -> tuple[T, list]:
    """Run the loop with normal tools. Returns (answer, trace)."""
    llm_tools = llm.bind_tools(tools)
    tool_map = {t.name: t for t in tools}
    messages = [SystemMessage(system), HumanMessage(question)]
    trace = []  # every tool call and its result, useful for checking citations

    for _ in range(max_steps):
        try:
            ai = llm_tools.invoke(messages)
        except Exception as e:
            raise _explain(e) from e
        messages.append(ai)
        if not ai.tool_calls:
            break
        for call in ai.tool_calls:
            if verbose:
                print(f"  [tool] {call['name']}({call['args']})")
            result = _run_tool_sync(tool_map, call)
            trace.append({"tool": call["name"], "args": call["args"], "result": result})
            messages.append(ToolMessage(content=_clip(str(result)), tool_call_id=call["id"]))

    last_error = None
    for _ in range(2):  # structured output sometimes fails once, so try twice
        try:
            return llm.with_structured_output(schema).invoke(messages + [HumanMessage(FINAL_ASK)]), trace
        except Exception as e:
            last_error = e
    raise _explain(RuntimeError(f"The model could not produce a valid {schema.__name__}: {last_error}"))


async def arun_agent(llm, tools, system: str, question: str, schema: Type[T],
                     max_steps: int = 6, verbose: bool = True) -> tuple[T, list]:
    """Same loop, but awaits the tools. Use this for MCP tools."""
    llm_tools = llm.bind_tools(tools)
    tool_map = {t.name: t for t in tools}
    messages = [SystemMessage(system), HumanMessage(question)]
    trace = []

    for _ in range(max_steps):
        try:
            ai = await llm_tools.ainvoke(messages)
        except Exception as e:
            raise _explain(e) from e
        messages.append(ai)
        if not ai.tool_calls:
            break
        for call in ai.tool_calls:
            if verbose:
                print(f"  [tool] {call['name']}({call['args']})")
            result = await _run_tool_async(tool_map, call)
            trace.append({"tool": call["name"], "args": call["args"], "result": result})
            messages.append(ToolMessage(content=_clip(str(result)), tool_call_id=call["id"]))

    last_error = None
    for _ in range(2):
        try:
            answer = await llm.with_structured_output(schema).ainvoke(messages + [HumanMessage(FINAL_ASK)])
            return answer, trace
        except Exception as e:
            last_error = e
    raise _explain(RuntimeError(f"The model could not produce a valid {schema.__name__}: {last_error}"))
