"""Tests for skills shipped with Unity Gateway."""

import shlex
from pathlib import Path

import pytest

from ucode import claude_answer_delivery, skills
from ucode.smart_routing import orchestrator, session_env


def _write_skill(root: Path, name: str, content: str = "version one") -> Path:
    skill = root / name
    skill.mkdir(parents=True)
    (skill / "SKILL.md").write_text(content)
    references = skill / "references"
    references.mkdir()
    (references / "details.md").write_text("details")
    return skill


@pytest.fixture
def bundled_skill(tmp_path, monkeypatch):
    source = tmp_path / "source"
    skill = _write_skill(source, skills.SMART_ROUTER_SKILL)
    monkeypatch.setattr(skills, "_skills_source", lambda: source)
    return skill, tmp_path / "home"


@pytest.mark.parametrize(
    ("agent", "root"), [("claude", ".claude/skills"), ("codex", ".codex/skills")]
)
@pytest.mark.parametrize("agent_specific", [False, True])
def test_copies_named_skill_to_agent_directory(bundled_skill, agent, root, agent_specific):
    source_skill, home = bundled_skill
    _write_skill(source_skill.parent, "second-skill")
    if agent_specific:
        source_skill.joinpath("SKILL.md").unlink()
        for name in ("claude", "codex"):
            source_skill.joinpath(f"SKILL.{name}.md").write_text(f"{name} instructions")

    installed = skills.install_skill(skills.SMART_ROUTER_SKILL, agent, home)

    assert installed == home / root / "smart-router"
    expected = f"{agent} instructions" if agent_specific else "version one"
    assert installed.joinpath("SKILL.md").read_text() == expected
    assert installed.joinpath("references/details.md").read_text() == "details"
    assert not home.joinpath(root, "second-skill").exists()


@pytest.mark.parametrize("entrypoint", ["SKILL.md", "SKILL.codex.md"])
def test_reinstall_replaces_changed_bundle_and_skips_unchanged_bundle(
    bundled_skill, monkeypatch, entrypoint
):
    source_skill, home = bundled_skill
    source_skill.joinpath(entrypoint).write_text("version one")
    installed = skills.install_skill(skills.SMART_ROUTER_SKILL, "codex", home)

    installed.joinpath("stale.txt").write_text("remove me")
    source_skill.joinpath(entrypoint).write_text("version two")

    installed = skills.install_skill(skills.SMART_ROUTER_SKILL, "codex", home)

    assert installed.joinpath("SKILL.md").read_text() == "version two"
    assert not installed.joinpath("stale.txt").exists()
    assert list(installed.parent.iterdir()) == [installed]

    def fail_copy(*_args, **_kwargs):
        pytest.fail("unchanged skills should not be replaced")

    monkeypatch.setattr(skills.shutil, "copytree", fail_copy)

    installed_again = skills.install_skill(skills.SMART_ROUTER_SKILL, "codex", home)

    assert installed_again == installed


@pytest.mark.parametrize("isaac_launch_mode", [None, "omni"])
@pytest.mark.parametrize("agent", ["claude", "codex"])
@pytest.mark.parametrize(
    "payload",
    [
        {"hook_event_name": "UserPromptSubmit"},
        {"hook_event_name": "SessionStart", "source": "compact"},
    ],
)
def test_orchestrator_injects_the_installed_agent_instructions(
    bundled_skill, monkeypatch, agent, payload, isaac_launch_mode
):
    if isaac_launch_mode is None:
        monkeypatch.delenv("ISAAC_LAUNCH_MODE", raising=False)
    else:
        monkeypatch.setenv("ISAAC_LAUNCH_MODE", isaac_launch_mode)
    source_skill, home = bundled_skill
    source = _write_skill(source_skill.parent, skills.SMART_ROUTER_ORCHESTRATOR_SKILL)
    source.joinpath("SKILL.md").unlink()
    for name in ("claude", "codex"):
        source.joinpath(f"SKILL.{name}.md").write_text(f"{name} instructions")
    installed = skills.install_skill(skills.SMART_ROUTER_ORCHESTRATOR_SKILL, agent, home)
    monkeypatch.setenv("ENABLE_SMART_ROUTER_ORCHESTRATOR", "1")
    monkeypatch.setenv("ENABLE_SMART_ROUTING_SUBAGENT_ONLY", "1")
    session_env.start_session()

    settings = {}
    orchestrator.sync_hooks(settings, agent=agent)
    hook = settings["hooks"][payload["hook_event_name"]][0]["hooks"][0]
    assert shlex.split(hook["command"])[-2:] == ["--agent", agent]
    output = orchestrator.hook_output(payload, agent=agent)

    assert output is not None
    context = output["hookSpecificOutput"]["additionalContext"]
    assert context.endswith(f"\n\n{agent} instructions")
    assert context.endswith(installed.joinpath("SKILL.md").read_text())

    session_env.set_session_environment({"ENABLE_SMART_ROUTING_SUBAGENT_ONLY": "0"})
    output = orchestrator.hook_output(payload, agent=agent)
    assert output["hookSpecificOutput"]["additionalContext"] == orchestrator.DISABLED_CONTEXT
    session_env.set_session_environment({})
    output = orchestrator.hook_output(payload, agent=agent)
    assert output["hookSpecificOutput"]["additionalContext"] == context


@pytest.fixture
def repo_orchestrator_skill(monkeypatch):
    """Point the orchestrator hook at the committed skill bundle."""
    source = Path(__file__).resolve().parents[1] / "skills"
    monkeypatch.setattr(skills, "_skills_source", lambda: source)
    return source


def _claude_context_parts(monkeypatch, delivery):
    monkeypatch.setenv("ENABLE_SMART_ROUTER_ORCHESTRATOR", "1")
    monkeypatch.setenv("ENABLE_SMART_ROUTING_SUBAGENT_ONLY", "1")
    session_env.start_session()
    return orchestrator._claude_hook_contexts(delivery)


def test_claude_hook_context_parts_stay_inline_and_are_lossless(
    repo_orchestrator_skill, monkeypatch
):
    """Every emitted Claude hook context stays under Claude Code's inline limit.

    Above that limit the host persists the context to a tool-results file, and
    the parent pays an extra Read round trip before it can act on the workflow.
    """
    parts = _claude_context_parts(
        monkeypatch, claude_answer_delivery.AVAILABLE_CONTEXT
    )
    assert parts and len(parts) > 1
    assert all(len(part) <= orchestrator.CLAUDE_HOOK_CONTEXT_INLINE_LIMIT for part in parts)

    directory = orchestrator.skill_directory()
    workflow = (directory / "SKILL.claude.md").read_text(encoding="utf-8")
    expected = (
        f"{claude_answer_delivery.AVAILABLE_CONTEXT}\n\n"
        "Smart Router Orchestrator is on for this session. Apply the workflow below.\n"
        f"Skill directory: {directory}\n"
        "If the workflow is truncated and not already in context, read "
        f"SKILL.claude.md in that directory before proceeding.\n\n"
        f"{orchestrator.CLAUDE_AGENT_DESCRIPTION}\n\n"
        f"{workflow}"
    )
    joined = "".join(
        part.removeprefix(orchestrator._CONTINUATION_PREFIX) for part in parts
    )
    # The split is lossless: stripping the continuation prefixes and joining the
    # parts reproduces the composed context byte-for-byte, so no rule text moves
    # or is dropped relative to a single persisted context.
    assert joined == expected
    # The Agent-tool delegation guidance must stay in the emitted parts: the
    # benchmark harness mounts the plugin without its TypeScript mods, so there
    # the hook context is its only carrier.
    assert any(orchestrator.CLAUDE_AGENT_DESCRIPTION in part for part in parts)


def test_claude_hook_context_parts_cover_every_section(
    repo_orchestrator_skill, monkeypatch
):
    """Continuation parts start on markdown headings, and every section of the
    committed skill arrives inline across the emitted parts."""
    parts = _claude_context_parts(
        monkeypatch, claude_answer_delivery.AVAILABLE_CONTEXT
    )
    for part in parts[1:]:
        content = part.removeprefix(orchestrator._CONTINUATION_PREFIX)
        assert content.startswith("## ")
    workflow = (orchestrator.skill_directory() / "SKILL.claude.md").read_text(
        encoding="utf-8"
    )
    joined = "".join(
        part.removeprefix(orchestrator._CONTINUATION_PREFIX) for part in parts
    )
    for heading in [
        line for line in workflow.splitlines() if line.startswith("## ")
    ]:
        assert heading in joined


def test_hook_output_serves_each_part_and_guards_the_range(
    repo_orchestrator_skill, monkeypatch
):
    _claude_context_parts(monkeypatch, claude_answer_delivery.AVAILABLE_CONTEXT)
    payload = {"hook_event_name": "UserPromptSubmit"}
    total = orchestrator._hook_part_count("claude")
    assert total > 1
    emitted = [
        orchestrator.hook_output(payload, agent="claude", part=part)
        for part in range(1, total + 1)
    ]
    assert all(output is not None for output in emitted)
    assert orchestrator.hook_output(payload, agent="claude", part=total + 1) is None
    assert orchestrator.hook_output(payload, agent="claude", part=0) is None
    # The disabled context is emitted by the first hook only.
    session_env.set_session_environment({"ENABLE_SMART_ROUTING_SUBAGENT_ONLY": "0"})
    assert (
        orchestrator.hook_output(payload, agent="claude", part=1)["hookSpecificOutput"][
            "additionalContext"
        ]
        == orchestrator.DISABLED_CONTEXT
    )
    assert orchestrator.hook_output(payload, agent="claude", part=2) is None


def test_sync_hooks_registers_one_command_per_inline_part(
    repo_orchestrator_skill, monkeypatch
):
    monkeypatch.setenv("ENABLE_SMART_ROUTER_ORCHESTRATOR", "1")
    settings = {}
    orchestrator.sync_hooks(settings, agent="claude")
    total = orchestrator._hook_part_count("claude")
    commands = [
        hook["command"]
        for group in settings["hooks"]["UserPromptSubmit"]
        for hook in group["hooks"]
    ]
    assert len(commands) == total
    assert "--part" not in commands[0]
    assert all(f"--part {part}" in command for part, command in enumerate(commands[1:], 2))
    # A second sync replaces the managed commands instead of stacking them.
    orchestrator.sync_hooks(settings, agent="claude")
    commands = [
        hook["command"]
        for group in settings["hooks"]["UserPromptSubmit"]
        for hook in group["hooks"]
    ]
    assert len(commands) == total

    # Codex keeps a single unsplittable context and a single hook command.
    codex_settings = {}
    orchestrator.sync_hooks(codex_settings, agent="codex")
    codex_commands = [
        hook["command"]
        for group in codex_settings["hooks"]["UserPromptSubmit"]
        for hook in group["hooks"]
    ]
    assert len(codex_commands) == 1
    assert "--part" not in codex_commands[0]


def test_hook_part_count_tracks_the_committed_skill(repo_orchestrator_skill):
    """The registered part count always covers the composed context.

    Launch-time sizing uses the longest delivery variant because the session
    env is not readable until the first prompt hook runs.
    """
    parts = orchestrator._claude_hook_contexts(claude_answer_delivery.AVAILABLE_CONTEXT)
    assert parts
    assert orchestrator._hook_part_count("claude") == len(parts)
    assert orchestrator._hook_part_count("codex") == 1


def test_uninstalls_one_skill_from_agent_roots(bundled_skill):
    source_skill, home = bundled_skill
    _write_skill(source_skill.parent, "second-skill")
    skills.install_skill(skills.SMART_ROUTER_SKILL, "claude", home)
    skills.install_skill(skills.SMART_ROUTER_SKILL, "codex", home)
    skills.install_skill("second-skill", "codex", home)

    removed = skills.uninstall_skill(skills.SMART_ROUTER_SKILL, home)

    assert removed == [
        home / ".claude/skills/smart-router",
        home / ".codex/skills/smart-router",
    ]
    assert all(not path.exists() for path in removed)
    assert home.joinpath(".codex/skills/second-skill/SKILL.md").is_file()
    assert skills.uninstall_skill(skills.SMART_ROUTER_SKILL, home) == []


def test_uninstall_unlinks_all_global_aliases_without_removing_targets(tmp_path):
    home = tmp_path / "home"
    aliases = [
        home / root / skills.SMART_ROUTER_SKILL
        for root in (".claude/skills", ".codex/skills", ".agents/skills")
    ]
    targets = [tmp_path / "targets" / str(index) for index in range(len(aliases))]
    for target in targets[:-1]:
        target.mkdir(parents=True)
    for alias, target in zip(aliases, targets, strict=True):
        alias.parent.mkdir(parents=True)
        alias.symlink_to(target)

    removed = skills.uninstall_skill(skills.SMART_ROUTER_SKILL, home)

    assert removed == aliases
    assert all(not alias.is_symlink() for alias in aliases)
    assert all(target.is_dir() for target in targets[:-1])
    assert not targets[-1].exists()


def test_rejects_invalid_install_requests(tmp_path):
    with pytest.raises(ValueError, match="Invalid skill name"):
        skills.install_skill("../smart-router", "codex", tmp_path)
    with pytest.raises(ValueError, match="Invalid skill name"):
        skills.uninstall_skill("../smart-router", tmp_path)
    with pytest.raises(ValueError, match="Unsupported skill agent"):
        skills.install_skill(skills.SMART_ROUTER_SKILL, "other", tmp_path)


def test_codex_discovery_completion_requires_coverage_and_validation(tmp_path, monkeypatch):
    source = Path(__file__).parents[1] / "skills"
    monkeypatch.setattr(skills, "_skills_source", lambda: source)

    installed = skills.install_skill(skills.SMART_ROUTER_ORCHESTRATOR_SKILL, "codex", tmp_path)
    instructions = " ".join(installed.joinpath("SKILL.md").read_text().split())

    assert (
        "The child returns once every obligation is covered and required validation is complete, "
        "or a named blocker prevents completion" in instructions
    )


def test_claude_child_brief_is_fixed_shape_and_difficulty_silent(tmp_path, monkeypatch):
    source = Path(__file__).parents[1] / "skills"
    monkeypatch.setattr(skills, "_skills_source", lambda: source)

    installed = skills.install_skill(skills.SMART_ROUTER_ORCHESTRATOR_SKILL, "claude", tmp_path)
    workflow = installed.joinpath("SKILL.md").read_text()
    brief = workflow.split("### Writing the child brief", 1)[1].split("###", 1)[0]

    # The m8 router classifies only the brief text, so the brief shape is frozen:
    # fixed section order, quoted goal, bounded length, and no difficulty or
    # stakes framing for the child to pace against.
    for marker in ("(1) one role line", "(2) the workspace path", "(3) the goal",
                   "(4) a numbered list", "(5) one deliverable", "(6) constraints"):
        assert marker in brief
    assert "quote it" in brief
    assert "under 40 lines" in brief
    assert "return as soon as the deliverable list is met" in brief
    assert "do not describe difficulty" in brief
    assert "stakes" in brief
    assert 'version: "1.5.2"' in workflow
