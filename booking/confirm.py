"""The confirm agent: classifies the patient's reply to a read-back as yes, no or unclear.

It has no tools; its only output is a Confirm.
"""
from __future__ import annotations

from typing import Callable

import httpx
from pydantic_ai import Agent, ToolOutput, UsageLimits
from pydantic_ai.capabilities import Caching
from pydantic_ai.exceptions import AgentRunError
from pydantic_ai.models import Model

from booking.outputs import AgentFailed, Confirm

CONFIRM_INSTRUCTIONS = """\
You classify a patient's reply to a read-back of an appointment booking.
You are given the read-back (the slot the system asked the patient to confirm) and the patient's reply.
Answer with exactly one output, confirm, whose answer is one of:
- yes: only a clear, explicit agreement to book this exact slot, such as "yes", "yeah, book it" or "that works".
- no: a refusal, or a request for something else.
- unclear: anything else, including questions, hesitation, and conditional answers.
When in doubt, answer unclear.
"""

confirm_agent = Agent(
    name="confirm_agent",
    output_type=ToolOutput(Confirm, name="confirm"),
    instructions=CONFIRM_INSTRUCTIONS,
    retries={"output": 2},
    capabilities=[Caching()],
)

Confirmer = Callable[[str, str], Confirm]


def run_confirm(model: Model | str, request_limit: int = 3) -> Confirmer:
    """Bind the confirm agent to a model. The returned function classifies one reply."""

    def confirm(text: str, read_back: str) -> Confirm:
        try:
            result = confirm_agent.run_sync(f"Read-back: {read_back}\nPatient: {text}", model=model,
                                            usage_limits=UsageLimits(request_limit=request_limit))
        except (AgentRunError, httpx.HTTPError) as e:
            raise AgentFailed(type(e).__name__) from e
        return result.output

    return confirm
