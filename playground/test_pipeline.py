# %% Setup — path, Jupyter async patch, logging, and imports
import logging
import os
import sys
from pathlib import Path

import nest_asyncio

# Allow Pydantic AI's .run_sync() to run inside Jupyter Interactive's event loop.
nest_asyncio.apply()

# Resolve the project root whether executed in Jupyter Interactive or as a script.
ROOT = Path(__file__).resolve().parent.parent if "__file__" in globals() else Path.cwd()
if not (ROOT / "app").exists():
    ROOT = ROOT.parent

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.chdir(ROOT)  # Ensure load_dotenv() finds .env in the project root.

# Ensure signed libpq.dll is discoverable on Windows if PostgreSQL 17 is installed.
pg_bin = r"C:\Program Files\PostgreSQL\17\bin"
if os.path.isdir(pg_bin) and pg_bin not in os.environ.get("PATH", ""):
    os.environ["PATH"] = f"{pg_bin};{os.environ.get('PATH', '')}"

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

from app.ai.agent import write_reply
from app.ai.classifier import classify
from app.ai.decide import decide
from app.ai.rules import CUSTOMER_STEPS, resolve_issue
from app.ai.schemas import AgentReply, Classification, Decision, Issue

print(f"Project root ready: {ROOT}")


# %% Input — put your test question here (no Gmail / no emails sent)
subject = "Paddle board size question"
customer = "Alex <alex@example.com>"
question = (
    "Hi, I weigh around 92 kg and usually bring a small dry bag with me. "
    "Which inflatable paddle board size should I buy?"
)
has_attachments = False

# Other quick ideas to try:
# - Slow leak (triggers valve-check):
#   "My 11' paddle board loses about 4 PSI overnight. I haven't checked the valve yet."
# - Missing details / replacement (triggers ask-details or ship-part):
#   "My order #114-1234567 arrived today and the center fin is missing from the box."
# - Shelving damaged panels (triggers ship-panels / full-replacement):
#   "Order #114-9999999: panels HP-S3-01 and HP-S3-04 arrived cracked."
# - Escalation (triggers needs_human=True):
#   "This is terrible, I want a full refund right now!"

thread = f"Subject: {subject}\n\nCustomer ({customer}):\n{question}"
print(thread)


# %% Step 1 — Classifier -> returns Classification
classification: Classification = classify(thread)
print("=== Classification ===")
print(classification.model_dump_json(indent=2))


# %% Step 2 — Support Agent -> returns AgentReply (with optional Issue)
# Note: in the full pipeline, this step is skipped if has_attachments or classification.needs_human is True.
agent_reply: AgentReply = write_reply(thread, classification.section)
print("=== AgentReply ===")
print(agent_reply.model_dump_json(indent=2))

if agent_reply.issue is not None:
    issue: Issue = agent_reply.issue
    step = resolve_issue(issue)
    print("\n=== Deterministic Rule Check (resolve_issue) ===")
    print(f"Issue: {issue.model_dump_json(indent=2)}")
    print(f"Resolved next step: {step!r} (goes to customer: {step in CUSTOMER_STEPS})")


# %% Step 3 — Full AI Pipeline (decide) -> returns final Decision
decision: Decision = decide(thread, has_attachments=has_attachments)
print("=== Final Decision ===")
print(decision.model_dump_json(indent=2))
print("\n=== Reply Preview (NOT sent) ===")
print(decision.reply)
