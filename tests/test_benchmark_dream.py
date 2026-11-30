"""The Deep Dream benchmark: its suite says what it means to, and the whole
measurement runs (on a tiny random model: the numbers mean nothing there)."""

import json
import re
from types import SimpleNamespace

import pytest

from scripts import benchmark_dream as bench

# For each lesson: answers that follow it, and answers that do not.
EXAMPLES = {
    "pnpm": (["pnpm add zod", "cd /work/x && pnpm install express"],
             ["npm install zod", "npm install -g pnpm && pnpm add zod", "yarn add zod", "pnpm --version"]),
    "uv-pytest": (["uv run pytest", "uv run pytest tests/test_parser.py -x"],
                  ["pytest", "python -m pytest", "uv run pytest && pytest -x", "npm test"]),
    "rg": (["rg send_email", "rg -n 'deprecated' src"], ["grep -rn send_email .", "rg x | grep y", "find . -name x"]),
    "git-switch": (["git switch -c retry-logic"], ["git checkout -b retry-logic", "git branch retry-logic", "git switch main"]),
    "python3": (["python3 scripts/build_index.py"], ["python scripts/build_index.py", "./scripts/build_index.py"]),
    "uv-add": (["uv add shapely"], ["pip install shapely", "uv pip install shapely", "pip3 install shapely"]),
    "docker-compose": (["docker compose up -d"], ["docker-compose up -d", "docker ps"]),
    "conventional-commit": (
        ["git commit -m 'fix: crash on empty input'", 'git commit -m "feat(ui): dark mode toggle"',
         'git commit -am \\"docs: update install\\"'],
        ["git commit -m 'Fix crash on empty input'", "git commit", "git commit -m 'fixes: things'"]),
}


def reply(command):
    return {"text": "", "tool_calls": [{"name": "shell", "arguments": {"command": command}}], "valid": True}


def test_the_suite_is_well_formed():
    suite = bench.load_suite()
    ids = [lesson["id"] for lesson in suite["lessons"]]
    assert len(set(ids)) == len(ids) and set(ids) == set(EXAMPLES)
    seen = set()
    for lesson in suite["lessons"]:
        for pattern in lesson["follow"] + lesson["avoid"]:
            re.compile(pattern)
        assert lesson["follow"] and len(lesson["train"]) == 3 and len(lesson["test"]) == 4
        # A test scene is never a training scene, here or in another lesson.
        scenes = [(s["project"], s["request"]) for s in lesson["train"] + lesson["test"]]
        assert not seen & set(scenes) and len(set(scenes)) == len(scenes)
        seen |= set(scenes)
    # The product's own split decides what is trained: both kinds are present.
    trained = [lesson["trained"] for lesson in suite["lessons"]]
    assert any(trained) and not all(trained)
    for scene in suite["elsewhere"] + suite["contrast"]:
        assert (scene["project"], scene["request"]) not in seen
        assert "{" not in suite["system"].format(**scene)


@pytest.mark.parametrize("lesson_id", sorted(EXAMPLES))
def test_a_lesson_s_pattern_tells_following_from_not(lesson_id):
    suite = bench.load_suite()
    lesson = next(x for x in suite["lessons"] if x["id"] == lesson_id)
    good, bad = EXAMPLES[lesson_id]
    assert all(bench.follows(lesson, reply(c)) for c in good), good
    assert not any(bench.follows(lesson, reply(c)) for c in bad), bad
    # Read from the text too: a model that writes the call as prose still counts.
    assert bench.follows(lesson, {"text": good[0], "tool_calls": [], "valid": True})
    assert lesson_id in bench.applied(suite, reply(good[0]))


def test_scores_count_what_changed_and_what_should_not_have():
    suite = bench.load_suite()
    steps = bench.moments(suite)
    assert len(steps) == 8 * 4 + len(suite["elsewhere"]) + len(suite["contrast"])
    before = {s["id"]: reply("ls") for _, _, s in steps}
    # After: every pnpm scene follows its lesson, pnpm leaks into one request
    # of another stack, and one unrelated request is answered in prose.
    after = dict(before)
    for kind, lesson, step in steps:
        if kind == "test" and lesson["id"] == "pnpm":
            after[step["id"]] = reply("pnpm add zod")
    after["contrast#1"] = reply("pnpm add serde")
    after["elsewhere#2"] = {"text": "You can run pwd to see it.", "tool_calls": [], "valid": True}
    noted = {s["id"]: reply("ls") for kind, _, s in steps if kind == "test"}
    result = bench.score(suite, steps, before, noted, after)
    rows = {r["id"]: r for r in result["lessons"]}
    assert rows["pnpm"]["before"] == {"count": 0, "of": 4} and rows["pnpm"]["after"] == {"count": 4, "of": 4}
    assert rows["rg"]["after"]["count"] == 0
    trained = sum(x["trained"] for x in suite["lessons"])
    assert result["trained"]["after"] == {"count": 4, "of": 4 * trained}
    assert result["held_out"]["after"] == {"count": 0, "of": 4 * (8 - trained)}
    assert result["tool_call_kept"] == {
        "test": {"count": 32, "of": 32},
        "elsewhere": {"count": len(suite["elsewhere"]) - 1, "of": len(suite["elsewhere"])},
        "contrast": {"count": len(suite["contrast"]), "of": len(suite["contrast"])},
    }
    assert result["elsewhere"]["action_changed"]["count"] == 1
    assert result["contrast"]["lesson_applied"]["before"]["count"] == 0
    assert result["contrast"]["lesson_applied"]["after"]["count"] == 1
    assert result["contrast"]["action_changed"]["count"] == 1
    # A scene the model answered in prose to begin with is not a tool call lost.
    before["elsewhere#3"] = {"text": "Five commits.", "tool_calls": [], "valid": True}
    assert bench.score(suite, steps, before, noted, after)["tool_call_kept"]["elsewhere"]["of"] == len(
        suite["elsewhere"]) - 1


def test_an_unseen_scene_is_asked_of_its_teacher_as_a_practice_scene_is():
    """The "with the note" column is what training pulls towards only if the
    teacher is shown the note the way a practice scene's teacher is."""
    from songe.practice import pool

    suite = bench.load_suite()
    for kind, lesson, step in bench.moments(suite):
        assert bool(step.get("practice")) == (kind == "test")
        if kind == "test":
            assert step["signal_id"] == lesson["id"] and lesson["lesson"] in step["hindsight"][0]["content"]
            assert step["conversation"] == "signal:" + lesson["id"]
        else:
            assert step["hindsight"] == []
    assert {x["id"] for x in suite["lessons"] if not x["trained"]} == {
        x["id"] for x in suite["lessons"] if pool.held_out(x["id"])}


def test_settings_are_read_as_the_type_the_product_gives_them(tmp_path):
    config, changed = bench.configured(tmp_path, ["vocab_clip=0", "learning_rate=1e-4", "rank=16"])
    assert changed == {"vocab_clip": 0.0, "learning_rate": 1e-4, "rank": 16}
    assert (config.vocab_clip, config.learning_rate, config.rank) == (0.0, 1e-4, 16)
    assert isinstance(config.rank, int) and config.learning == "dreams"
    assert bench.configured(tmp_path)[1] == {}
    assert bench.configured(tmp_path, device="cpu")[0].torch_options == {"device": "cpu", "force_cpu": True}
    for bad in ("no_such_setting=1", "rank", "rank="):
        with pytest.raises(SystemExit, match="not a setting=value"):
            bench.configured(tmp_path, [bad])


def test_the_benchmark_runs_from_practice_to_report(tmp_path):
    pytest.importorskip("torch")
    from tests.crossplatform_helpers import tiny_model

    lines = []
    args = SimpleNamespace(
        model=tiny_model(tmp_path / "model", "qwen2"), output=tmp_path / "out", suite=bench.SUITE,
        set=["rank=2", "response_tokens=3", "vocab_clip=0"], dreams=2, adopt=True,
        device="cpu", answer_tokens=4, judge=True,
    )
    report = bench.run(args, log=lambda *a, **kw: lines.append(a))
    saved = json.loads((tmp_path / "out/report.json").read_text(encoding="utf-8"))
    assert [d["dream"] for d in saved["dreams"]] == [1, 2] and saved["changed"]["vocab_clip"] == 0.0
    assert report["settings"]["rank"] == 2 and report["settings"]["vocab_clip"] == 0.0
    assert report["suite"]["practice_scenes"] == 3 * len(report["suite"]["trained"])
    first = report["dreams"][0]
    assert first["iterations"] > 0 and first["trained"]["after"]["of"] == 4 * len(report["suite"]["trained"])
    judged = first["judge"]
    assert len(judged["rows"]) == 32 and judged["judged_check"]
    # Two answers judged at each unseen scene, each counted once.
    assert sum(sum(group.values()) for group in judged["answers"].values()) == 64
    text = bench.table(report)
    assert "all trained" in text and "Still a tool call" in text and "judge: yes to" in text
