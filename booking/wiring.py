from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from pydantic_ai.models import Model

from booking.assistant import AssistantTools, run_assistant
from booking.booking_agent import BookingAgent, csv_tools
from booking.call import Call, CallTools
from booking.confirm import run_confirm
from booking.faq import FAQ
from booking.guard import check


def build_call_tools(booking: BookingAgent, faq: FAQ, model: Model | str,
                     confirm_model: Model | str | None = None) -> CallTools:
    return CallTools(
        red_flag=check,
        respond=run_assistant(model),
        confirm=run_confirm(confirm_model or model),
        book=booking.book,
        lookups=AssistantTools(booking.find_slots, booking.soonest, booking.list_doctors, faq.answer),
    )


def build_call(data_dir: Path, model: Model | str, session_id: str,
               trace: Callable[[dict], None] | None = None,
               confirm_model: Model | str | None = None) -> Call:
    data_dir = Path(data_dir)
    booking = BookingAgent(csv_tools(data_dir))
    faq = FAQ(data_dir / "faq.yaml")
    return Call(build_call_tools(booking, faq, model, confirm_model), session_id, trace)
