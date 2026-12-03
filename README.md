# Voice appointment-booking agent

A CLI booking agent that routes a patient's complaint to a department, negotiates a slot, and books it into a CSV.

Work in progress. Design: `docs/superpowers/specs/2026-12-03-voice-booking-agent-design.md`.

```
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest -q
```
