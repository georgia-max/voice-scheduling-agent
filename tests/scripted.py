"""A scripted model for tests: each response is one tool call, or a list of them."""
from __future__ import annotations

from pydantic_ai.messages import ModelResponse, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel


def call(tool: str, **args) -> ToolCallPart:
    return ToolCallPart(tool_name=tool, args=args)


class Script:
    """Replays responses in order; records every request's messages and AgentInfo."""

    def __init__(self, *responses):
        self.responses = list(responses)
        self.requests: list[list] = []
        self.infos: list[AgentInfo] = []
        self.model = FunctionModel(self._respond)

    def _respond(self, messages, info: AgentInfo) -> ModelResponse:
        self.requests.append(messages)
        self.infos.append(info)
        if not self.responses:
            raise AssertionError("Script exhausted")
        parts = self.responses.pop(0)
        return ModelResponse(parts=parts if isinstance(parts, list) else [parts])
