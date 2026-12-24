"""Shared helpers for the agent demos. Everything here is MOCKED unless a script says otherwise."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

BANNER = """x
MOCKED DEMONSTRATION: mongomock + in-memory vector search + scripted LLM + mock CRM/email/REST + mock backend.
Proves the orchestration logic only. NOT evidence that Gemini, Atlas, Redis/Celery, real MongoDB checkpoints
or any real business integration work. Live checks: tests/integration/test_agent_real_services.py (UNVERIFIED unless run).
"""


def banner() -> None:
    print("=" * 78 + "\n" + BANNER.split("\n", 1)[1] + "=" * 78)


def refuse_real(argv) -> None:
    if "--real" in argv:
        print("REFUSED: a fully real agent demo needs Gemini + Atlas + MongoDB + a deployed backend, and this repository\n"
              "has not been verified against them. Use the mocked demo, or run the UNVERIFIED live tests with the\n"
              "required environment variables (see tests/integration/test_agent_real_services.py).")
        raise SystemExit(2)


def step(n, title) -> None:
    print(f"\n[{n}] {title}")


def show_run(res) -> None:
    print(f"      status={res.status.value} intent={res.intent} tools={res.toolCallCount} steps={res.stepCount}")
    if res.response:
        print(f"      response: {res.response}")
    if res.pendingApproval:
        pa = res.pendingApproval
        print(f"      pending approval {pa['approvalId']}: tool={pa['toolId']} args={pa['summary']['arguments']}")
    print("      events  : " + " > ".join(e["type"] for e in res.events if e["type"] not in ("response_delta",)))
