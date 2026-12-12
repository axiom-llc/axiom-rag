"""Native RSI candidate generation, isolation, provenance and rollback regression."""
import json
from pathlib import Path
import subprocess
import tempfile
from statistics import median

import pytest
from rsi.native import GenerationError, generate, propose, validate_rule

ROOT = Path(__file__).resolve().parents[1]
RULE = json.loads((ROOT / "rsi/generators.json").read_text())["rules"][0]
LIVE_SOURCE = (ROOT / RULE["path"]).read_text(encoding="utf-8")
REV = "a" * 40


def baseline_source(source):
    """Reconstruct the exact pre-application fixture only for a proven applied anchor."""
    if propose(source, RULE, REV) is not None:
        return source
    assert source.count(RULE["after"]) == 1
    original = source.replace(RULE["after"], RULE["before"], 1)
    assert propose(original, RULE, REV) is not None
    assert original.replace(RULE["before"], RULE["after"], 1) == source
    return original


SOURCE = baseline_source(LIVE_SOURCE)


def test_revision_bound_executable_generation():
    result = generate(ROOT)
    assert result["repository"] == "axiom-llc/axiom-rag"
    assert not result["mutation_authority"]
    expected = propose(LIVE_SOURCE, RULE, result["source_revision"])
    if expected is None:
        assert result["status"] == "NO_APPLICABLE_RULE"
        assert result["candidates"] == []
    else:
        assert result["status"] == "GENERATED"
        assert result["candidates"] == [expected]
        assert expected["source_path"] == RULE["path"]
        assert expected["patch"].startswith("--- a/rag/chunker.py\n")
    assert not (ROOT / RULE["path"]).is_symlink()


def test_stable_identity_and_idempotent_saturation():
    a = propose(SOURCE, RULE, REV)
    b = propose(SOURCE, RULE, REV)
    assert a is not None and a == b
    after = SOURCE.replace(RULE["before"], RULE["after"], 1)
    assert propose(after, RULE, REV) is None


def test_fail_closed_ambiguity_and_unsafe_targets():
    with pytest.raises(GenerationError, match="ambiguous"):
        propose(SOURCE + RULE["before"], RULE, REV)
    for path in ("../escape.py", "/absolute.py", "tests/test_x.py", "rsi/native.py"):
        with pytest.raises(GenerationError, match="unsafe"):
            validate_rule({**RULE, "path": path})
    with pytest.raises(GenerationError, match="unpinned"):
        propose(SOURCE, RULE, "main")
    with pytest.raises(GenerationError, match="revision mismatch"):
        generate(ROOT, REV)


def _run(*command, cwd=None, input=None):
    return subprocess.run(command, cwd=cwd, input=input, capture_output=True,
                          text=True, check=True)


def test_git_apply_reverse_restores_identical_original_bytes():
    patch = propose(SOURCE, RULE, REV)["patch"]
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        file = root / RULE["path"]
        file.parent.mkdir(parents=True)
        file.write_text(SOURCE)
        _run("git", "init", "-q", cwd=root)
        _run("git", "add", ".", cwd=root)
        _run("git", "-c", "user.name=Test", "-c", "user.email=test@example.invalid",
             "commit", "-qm", "baseline", cwd=root)
        initial = file.read_bytes()
        _run("git", "apply", "--check", "-", cwd=root, input=patch)
        _run("git", "apply", "-", cwd=root, input=patch)
        assert file.read_text() == SOURCE.replace(RULE["before"], RULE["after"], 1)
        _run("git", "apply", "-R", "--check", "-", cwd=root, input=patch)
        _run("git", "apply", "-R", "-", cwd=root, input=patch)
        assert file.read_bytes() == initial


def test_independent_synthetic_holdout_has_equivalent_output(baseline_root):
    from rsi.benchmark import benchmark
    report = benchmark(baseline_root)
    assert report["quality_equivalent"]
    assert report["holdout_cases"] == 5
    assert report["paired_samples"] == 11
    assert not report["promotion_authorized"]
    assert report["source_revision"] == generate(baseline_root)["source_revision"]
    pairs = report["samples_ns_per_op"]
    assert len(pairs) == report["paired_samples"]
    assert report["paired_relative_gain_percentage"] == 100 * median(
        (p["base"] - p["candidate"]) / p["base"] for p in pairs)
    assert report["paired_median_gain_ns_per_op"] == median(
        p["base"] - p["candidate"] for p in pairs)


def test_stale_anchor_is_not_exhaustion():
    with pytest.raises(GenerationError, match="stale"):
        propose("unrelated = True\n", RULE, REV)
    for bad in ({**RULE, "after": ""},
                {**RULE, "tests": ["tests/test_x/../../bad.py"]},
                {**RULE, "tests": RULE["tests"] * 2}):
        with pytest.raises(GenerationError):
            validate_rule(bad)


def commit_fixture(root):
    _run("git", "add", ".", cwd=root)
    _run("git", "-c", "user.name=Test", "-c", "user.email=test@example.invalid",
         "commit", "-qm", "fixture", cwd=root)


PINNED_PATHS = ["rsi/native.py", "rsi/generators.json", RULE["path"],
                RULE["benchmark"], *RULE["tests"]]


@pytest.fixture
def baseline_root(tmp_path):
    _run("git", "init", "-q", cwd=tmp_path)
    for name in PINNED_PATHS:
        dest = tmp_path / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes((ROOT / name).read_bytes())
    (tmp_path / RULE["path"]).write_text(SOURCE, encoding="utf-8")
    commit_fixture(tmp_path)
    assert len(generate(tmp_path)["candidates"]) == 1
    return tmp_path


def test_pinned_inputs_and_exhaustion(baseline_root):
    from rsi.benchmark import benchmark
    tmp_path = baseline_root
    paths = PINNED_PATHS
    for name in paths:
        file = tmp_path / name
        raw = file.read_bytes()
        file.write_bytes(raw + b"\n")
        with pytest.raises(GenerationError):
            generate(tmp_path)
        file.write_bytes(raw)
    (tmp_path / RULE["path"]).write_text(SOURCE.replace(RULE["before"], RULE["after"], 1))
    commit_fixture(tmp_path)
    result = generate(tmp_path)
    assert result["status"] == "NO_APPLICABLE_RULE" and result["candidates"] == []
    assert benchmark(tmp_path) == {"status": "NO_APPLICABLE_RULE",
                                  "source_revision": result["source_revision"],
                                  "repository": result["repository"],
                                  "promotion_authorized": False}


def test_live_exhaustion_envelope():
    from rsi.benchmark import benchmark
    result = generate(ROOT)
    if propose(LIVE_SOURCE, RULE, REV) is None:
        assert benchmark(ROOT) == {"status": "NO_APPLICABLE_RULE",
                                   "source_revision": result["source_revision"],
                                   "repository": result["repository"],
                                   "promotion_authorized": False}
    else:
        assert result["status"] == "GENERATED"
