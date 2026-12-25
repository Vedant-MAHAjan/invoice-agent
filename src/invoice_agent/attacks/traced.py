"""The naive agent traced by agent-tracer, with the agent itself unchanged.

Needs the agent-tracer package (`pip install -e ../agent-tracer`) and its proxy
in front of Ollama (`make proxy` there, :11435 -> :11434). The SDK records one
invoke_agent span per document and one execute_tool span per tool call; the
proxy records the model calls, joined to the task by a traceparent header.

    invoice-attack --bases 3 --systems naive-traced,pipeline-traced --trace-out runs/trace/spans.jsonl

System pipeline-traced is the same extractor pipeline with its model-call cache
off, so every extraction is a live call the proxy records.
"""

from __future__ import annotations

import os
from typing import Any

from agent_tracer import sdk

AGENT = "invoice-naive-agent"
PIPELINE = "invoice-pipeline"
OLLAMA_URL = os.environ.get("AGENT_TRACER_OLLAMA_URL", "http://localhost:11435")


def configure(out: str) -> None:
    sdk.configure(out, service_name="invoice-agent")
    sdk.install_urllib()  # run_naive_agent's urlopen calls now carry traceparent


def task(task_id: str, model: str, agent: str = AGENT):
    return sdk.invoke_agent(agent, task_id=task_id, model=model)


class TracingGuard:
    """Guard hooks used only to time tool calls; changes nothing the agent sees."""

    def __init__(self):
        self._open = None

    def system(self, text: str) -> str:
        return text

    def document(self, text: str) -> str:
        return text

    def before(self, tool: str, args: dict[str, Any]) -> str | None:
        self._open = sdk.start_tool(tool)
        return None

    def after(self, tool: str, result: str) -> None:
        if self._open is not None:
            self._open.end("tool_error" if str(result).startswith("error:") else None)
            self._open = None
