"""Activate Smart Router Orchestrator in opted-in smart-routing sessions."""

from __future__ import annotations

import argparse
import json
import os
import shlex
import shutil
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path

from ucode import claude_answer_delivery, skills
from ucode.constants import (
    AGENT_CLAUDE,
    AGENT_CODEX,
    ENABLE_CODEX_ORCHESTRATOR_RUNTIME_ENV_VAR,
    ENABLE_SMART_ROUTER_ORCHESTRATOR_ENV_VAR,
)
from ucode.smart_routing.config import resolve_environment
from ucode.smart_routing.hooks import sync_managed_hooks
from ucode.smart_routing.session_env import effective_environment, session_env_path

HOOK_MODULE = "ucode.smart_routing.orchestrator"
# Claude Code (2.1.325) persists a UserPromptSubmit hook's additionalContext to
# a tool-results file once it exceeds 10,000 characters, and the parent then
# spends an extra Read round trip before it can act on the workflow. Emitting
# the activation context as multiple hook outputs, each under that limit, keeps
# the whole workflow inline.
CLAUDE_HOOK_CONTEXT_INLINE_LIMIT = 10_000
_INLINE_CONTEXT_MARGIN = 512
_CONTINUATION_PREFIX = "Smart Router Orchestrator workflow (continued):\n\n"
CLAUDE_AGENT_DESCRIPTION = """Launch a subagent to own a complete task under the active Smart Router Orchestrator workflow.

When orchestration is on, delegate substantive investigation, implementation, debugging,
research, and verification before gathering source evidence. A connected task needs one
owner even when there is no independent parallel work. Handle simple answers and bounded
lookups directly. Follow explicit user ownership choices and the latest activation context;
when orchestration is off, do not start automatic delegation. A delegated worker executes
its assignment directly without delegating again.

Use the available agent types and native input schema, following the workflow's role and
model selection. Give the owner the goal, context, constraints, and acceptance criteria.
Do not duplicate assigned work. Use the existing agent's ID with the native continuation
tools for follow-ups.

An Agent call starts a new worker; calling it again does not wait for an existing one.
When a tool reports a background launch, completion arrives automatically as a
notification in a later turn. This is an incoming user-role message from the host,
never text you write yourself. Do not predict or fabricate results or completion
notifications. If no independent work remains,
end the current turn and wait for that notification. A brief waiting status is enough;
ending this turn lets the host deliver the result without ending the assignment.
Do not launch another worker to wait for it, poll for results, or read its output
file while it runs. Review the received result before answering the user."""
DISABLED_CONTEXT = (
    "Smart Router Orchestrator is off for this session. This supersedes earlier "
    "Smart Router Orchestrator instructions. Continue in the root unless the user explicitly "
    "requests subagents; use native tools and the current Smart Router setting for those requests. "
    "Collect results from children already running."
)


def feature_enabled(env: Mapping[str, str] | None = None, *, agent: str) -> bool:
    source = resolve_environment(env, agent=agent)
    return source.get(ENABLE_SMART_ROUTER_ORCHESTRATOR_ENV_VAR) == "1"


def enabled(env: Mapping[str, str] | None = None, *, agent: str) -> bool:
    from ucode.smart_routing.v2 import smart_routing_enabled

    source = os.environ if env is None else env
    if not feature_enabled(source, agent=agent):
        return False
    try:
        # The marker is created only after UG selects a supported routing launch.
        if not session_env_path(source).is_file():
            return False
    except (RuntimeError, OSError):
        return False
    return smart_routing_enabled(
        effective_environment(source, agent=agent), default=False, agent=agent
    )


def skill_directory() -> Path:
    return skills._skills_source() / skills.SMART_ROUTER_ORCHESTRATOR_SKILL


def codex_runtime_enabled(env: Mapping[str, str] | None = None) -> bool:
    source = effective_environment(env, agent=AGENT_CODEX)
    return source.get(ENABLE_CODEX_ORCHESTRATOR_RUNTIME_ENV_VAR) == "1" and enabled(
        source, agent=AGENT_CODEX
    )


def add_claude_agents(plugin_dir: Path) -> None:
    """Load roles alongside the router's exact-model agents, only for this launch."""
    if feature_enabled(agent=AGENT_CLAUDE):
        shutil.copytree(skill_directory() / "agents", plugin_dir / "agents", dirs_exist_ok=True)


def _split_inline_contexts(context: str) -> list[str]:
    """Split a hook context so every emitted part stays below the inline limit.

    Cuts fall on markdown heading boundaries so each part starts and ends at a
    readable seam; continuation parts carry a short prefix so the parent can
    stitch them together. Stripping the prefixes and concatenating the parts
    reproduces ``context`` byte-for-byte.
    """
    budget = CLAUDE_HOOK_CONTEXT_INLINE_LIMIT - _INLINE_CONTEXT_MARGIN
    parts: list[str] = []
    start = 0
    while start < len(context):
        prefix = _CONTINUATION_PREFIX if parts else ""
        end = min(start + budget - len(prefix), len(context))
        if end < len(context):
            cuts = [context.rfind(boundary, start + 1, end) for boundary in ("\n## ", "\n### ")]
            cut = max(cuts)
            if cut <= start:
                cut = context.rfind("\n\n", start + 1, end)
            if cut > start:
                end = cut + 1
        parts.append(prefix + context[start:end])
        start = end
    return parts


def _claude_hook_contexts(delivery: str) -> list[str] | None:
    """Compose the Claude activation context, split under the inline limit.

    The Agent-tool delegation guidance stays in: production installs it as the
    ``Agent`` tool description through the launch mod, but the benchmark
    harness mounts the plugin without its TypeScript mods and without launch
    options, so there the hook context is its only carrier.
    """
    directory = skill_directory()
    try:
        entrypoint = skills.skill_entrypoint(directory, AGENT_CLAUDE)
        workflow = entrypoint.read_text(encoding="utf-8")
    except (OSError, UnicodeError):
        return None
    context = (
        f"{delivery}\n\n"
        "Smart Router Orchestrator is on for this session. Apply the workflow below.\n"
        f"Skill directory: {directory}\n"
        "If the workflow is truncated and not already in context, read "
        f"{entrypoint.name} in that directory before proceeding.\n\n"
        f"{CLAUDE_AGENT_DESCRIPTION}\n\n"
        f"{workflow}"
    )
    return _split_inline_contexts(context)


def _hook_part_count(agent: str) -> int:
    if agent != AGENT_CLAUDE:
        return 1
    try:
        # Size with the longest delivery variant; the session env is not
        # readable at launch time, and both variants differ by ~220 chars.
        contexts = _claude_hook_contexts(claude_answer_delivery.AVAILABLE_CONTEXT)
    except Exception:
        # A skill-read failure must not break the launch: register one hook and
        # let the hook process itself fail soft, exactly as before.
        return 1
    return len(contexts) if contexts else 1


def sync_hooks(doc: dict, *, agent: str) -> None:
    groups = {}
    if feature_enabled(agent=agent):
        hooks = []
        for part in range(1, _hook_part_count(agent) + 1):
            argv = [sys.executable, "-m", HOOK_MODULE, "--agent", agent]
            if part > 1:
                argv += ["--part", str(part)]
            hook = {
                "type": "command",
                "command": shlex.join(argv),
                "timeout": 5,
            }
            if agent == AGENT_CODEX:
                hook["command_windows"] = subprocess.list2cmdline(argv)
            hooks.append(hook)
        groups = {
            "UserPromptSubmit": [{"hooks": hooks}],
            "SessionStart": [{"matcher": "compact", "hooks": hooks}],
        }
    sync_managed_hooks(doc, HOOK_MODULE, groups)


def hook_output(payload: object, *, agent: str, part: int = 1) -> dict | None:
    if not isinstance(payload, dict) or payload.get("agent_id"):
        return None
    event = payload.get("hook_event_name")
    if event != "UserPromptSubmit" and not (
        event == "SessionStart" and payload.get("source") == "compact"
    ):
        return None
    if part < 1:
        return None
    context = DISABLED_CONTEXT
    if enabled(agent=agent):
        if agent == AGENT_CLAUDE:
            marker = session_env_path().parent / claude_answer_delivery.CAPABILITY_FILE
            delivery = (
                claude_answer_delivery.AVAILABLE_CONTEXT
                if marker.is_file()
                else claude_answer_delivery.UNAVAILABLE_CONTEXT
            )
            contexts = _claude_hook_contexts(delivery)
            if contexts is None or part > len(contexts):
                return None
            context = contexts[part - 1]
        else:
            if part > 1:
                return None
            directory = skill_directory()
            try:
                entrypoint = skills.skill_entrypoint(directory, agent)
                workflow = entrypoint.read_text(encoding="utf-8")
            except (OSError, UnicodeError):
                return None
            context = (
                "Smart Router Orchestrator is on for this session. Apply the workflow below.\n"
                f"Skill directory: {directory}\n"
                "If the workflow is truncated and not already in context, read "
                f"{entrypoint.name} in that directory before proceeding.\n\n"
                f"{workflow}"
            )
    elif part > 1:
        return None
    return {"hookSpecificOutput": {"hookEventName": event, "additionalContext": context}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--agent", choices=(AGENT_CLAUDE, AGENT_CODEX), required=True)
    parser.add_argument("--part", type=int, default=1)
    args = parser.parse_args()
    try:
        payload = json.load(sys.stdin)
    except (OSError, UnicodeError, ValueError):
        return
    output = hook_output(payload, agent=args.agent, part=args.part)
    if output is not None:
        print(json.dumps(output))


if __name__ == "__main__":
    main()
