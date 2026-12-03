"""Output types shared by the scheduling assistant, the confirm agent and the call controller."""
from __future__ import annotations

from typing import Literal, Union

from pydantic import BaseModel

Department = Literal["Primary Care", "Neurology", "Orthopedics", "ENT", "Cardiology"]
Day = Literal["mon", "tue", "wed", "thu", "fri", "sat", "sun", "any"]
Part = Literal["morning", "afternoon", "evening", "any"]
EndReason = Literal["emergency", "non_booking", "someone_else", "existing_appointment",
                    "never_mind", "dept_unmatched"]
FaqTopic = Literal["waitlist", "visit_length", "arrival", "fasting", "cancel_policy", "insurance",
                   "new_patients", "referral", "location", "video_visit", "np_pa", "bundle",
                   "urgency", "same_doctor", "who_took_over"]


class Say(BaseModel):
    """Say something to the patient: a question, an answer, or a short reply. Use it when you are not offering times or proposing a booking."""

    text: str


class Offer(BaseModel):
    """Offer the patient 1 to 3 appointment slots that find_slots returned in this call."""

    intro: str
    slot_ids: list[str]


class ProposeBooking(BaseModel):
    """Propose booking one slot the patient chose, once you have their full name."""

    slot_id: str
    patient_name: str


class EndCall(BaseModel):
    """End the call when the request is an emergency, not a booking, for someone else, an existing appointment, withdrawn, or no department fits."""

    reason: EndReason


AssistantOutput = Union[Say, Offer, ProposeBooking, EndCall]


class Confirm(BaseModel):
    """Whether the patient's reply is a yes, a no, or unclear."""

    answer: Literal["yes", "no", "unclear"]


class AgentFailed(Exception):
    """An agent run failed (retries used up, usage limit, model or network error)."""
