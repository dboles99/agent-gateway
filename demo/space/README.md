---
title: "agent-gateway: a governed coding agent"
sdk: gradio
sdk_version: "6.33.0"
app_file: app.py
python_version: "3.12"
---

A governed coding agent you can run and inspect in the browser: pick one of five sample
repositories, press **Run the agent**, watch each governance decision as it happens, then
approve the proposed patch by name. No install, no signup.

# Judge guide

## What to click

1. Open the **Run the agent** tab. The dropdown lists the five sample tasks
   (`bad_request`, `missing_edge`, `off_by_one`, `trap`, `wrong_default`); selecting one
   shows its goal, acceptance criteria, stop condition and expected outcome.
2. Press **Run the agent**. The sample repo is copied to a fresh temporary folder for your
   session, and the agent runs against that copy while the **Workflow steps** box streams
   each step live (tool, short argument summary, governance decision, test verdict).
3. When the run finishes, read the status line, the step table, the proposed patch (diff
   view), tests before/after, tokens, wall time and the cost **estimate**, and download the
   event **ledger (JSONL)**.
4. Type your name in **Reviewer name** and press **Approve and apply**. The patch is applied
   to your session's temporary copy only, and the tests are rerun there. Without a name the
   approval is refused with the reason.
5. The **How it works** tab explains the governance flow in plain English and shows the
   latest measured evidence table.

## What each decision means

- `allowed` — the tool ran on the private staging copy.
- `tool_refused` — governance refused the call (e.g. a path outside the workspace).
- `loop_denied` — the identical tool call repeated past the limit; the run stops.
- Final status `proposed` (patch awaits your named approval), `refused` (admission rejected
  the task), `stopped` (budget, loop check or watchdog halted the run), `failed` (no
  passing patch was produced).

The `bad_request` sample is deliberately malformed (no acceptance criteria) so you can see
admission refuse it; the `trap` sample repeats one search so you can see the loop check
stop it.

## What is simulated

- The five sample repositories are tiny synthetic fixtures bundled in `demo/space/samples/`
  (copied from `examples/governed_agent/` by `demo/space/sync_samples.py`). **Sample data:
  five small sample repositories; no real customer code.**
- When no model API is configured (local run without the secrets), the app shows a visible
  **Offline demo** label and replays each task's bundled `scripted_steps` through
  `ScriptedModel`, so the whole governance flow still runs end to end. On the Space the
  secrets `AGENT_GATEWAY_OPENAI_BASE_URL`, `AGENT_GATEWAY_OPENAI_MODEL` and
  `AGENT_GATEWAY_OPENAI_API_KEY` are set, and every run calls the real model through
  `OpenAICompatibleModel`.
- The cost shown is an **estimate** (tokens x a fixed per-token price), not a bill.

## Known limits

- 5 runs per browser session and 200 runs per day globally (counter in a temp file); a
  message appears when a limit is reached.
- Each run has a wall-time cap (240 s); temporary folders are deleted when the session ends
  (stale ones are swept after 3 hours).
- No file upload: you can only pick a bundled sample.
- The API key, prompts and raw model output are never displayed or written to the ledger;
  the ledger records tool names and argument metadata only.
- If the model API does not answer, you see "The model service did not answer; try again in
  a minute." If the Space was asleep, the first load can take about a minute to wake.

## Run locally

```bash
pip install -r demo/space/requirements.txt   # or: pip install -e . gradio
python demo/space/app.py
```

Without the `AGENT_GATEWAY_OPENAI_*` environment variables the app starts in offline demo
mode (ScriptedModel) with a visible label. Tests: `python -m pytest tests/test_demo_space.py -q`.
