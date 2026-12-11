"""Doc lint: links, mermaid, agent-graph sync, setting names and CLI flags (offline)."""

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

# Historical or non-code settings that docs may mention without a Settings field.
SETTING_ALLOWLIST = {"LANGSMITH_TRACING"}
# (file, token) pairs that are legitimate but trip a check. Keep this minimal.
EXTRA_SETTING_ALLOW: set[tuple[str, str]] = set()
EXTRA_FLAG_ALLOW: set[tuple[str, str]] = set()


def _doc_files(root: Path = ROOT) -> list[Path]:
    files = [root / "README.md", root / "AGENTS.md"]
    docs = root / "docs"
    if docs.is_dir():
        for p in sorted(docs.rglob("*.md")):
            rel = p.relative_to(docs).parts
            if rel[0] in ("plans", "knowledge"):
                continue
            files.append(p)
    return [f for f in files if f.exists()]


def _ids(files):
    return [str(f.relative_to(ROOT)) for f in files]


DOCS = _doc_files()


def _lines_outside_fences(text: str):
    """Yield (lineno, line) for lines not inside a fenced code block."""
    fence = None
    for n, line in enumerate(text.splitlines(), 1):
        m = re.match(r"\s*(```+|~~~+)", line)
        if m:
            marker = m.group(1)[0]
            if fence is None:
                fence = marker
            elif fence == marker:
                fence = None
            continue
        if fence is None:
            yield n, line


def _fenced_blocks(text: str):
    """Yield (start_lineno, info, [(lineno, line), ...]) per fenced block."""
    block = None
    for n, line in enumerate(text.splitlines(), 1):
        m = re.match(r"\s*(```+|~~~+)\s*(\S*)", line)
        if m:
            if block is None:
                block = (n, m.group(2), m.group(1)[0], [])
            elif block[2] == m.group(1)[0]:
                yield block[0], block[1], block[3]
                block = None
            continue
        if block is not None:
            block[3].append((n, line))


def _slug(heading: str) -> str:
    s = heading.strip().lower()
    s = re.sub(r"[`*_]{0}", "", s)
    s = re.sub(r"[^\w\- ]", "", s)  # \w keeps underscores
    return s.replace(" ", "-")


def _anchors(path: Path) -> set[str]:
    out: set[str] = set()
    seen: dict[str, int] = {}
    for _, line in _lines_outside_fences(path.read_text(encoding="utf-8")):
        m = re.match(r"#{1,6}\s+(.*?)\s*#*\s*$", line)
        if m:
            s = _slug(m.group(1))
            k = seen.get(s, 0)
            seen[s] = k + 1
            out.add(s if k == 0 else f"{s}-{k}")
    return out


LINK_RE = re.compile(r"(?<!\!)\[[^\]]*\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)|!\[[^\]]*\]\(([^)\s]+)\)")


def check_links(path: Path) -> list[str]:
    problems = []
    for n, line in _lines_outside_fences(path.read_text(encoding="utf-8")):
        line = re.sub(r"`[^`]*`", "", line)  # ignore inline code
        for m in LINK_RE.finditer(line):
            target = m.group(1) or m.group(2)
            if re.match(r"(https?:|mailto:|#)", target):
                if target.startswith("#") and len(target) > 1:
                    if target[1:] not in _anchors(path):
                        problems.append(f"{path.name}:{n}: missing anchor {target}")
                continue
            file_part, _, anchor = target.partition("#")
            dest = (path.parent / file_part).resolve()
            if not dest.exists():
                problems.append(f"{path.name}:{n}: broken link {target}")
            elif anchor and dest.suffix == ".md" and anchor not in _anchors(dest):
                problems.append(f"{path.name}:{n}: missing anchor #{anchor} in {file_part}")
    return problems


def check_mermaid(path: Path) -> list[str]:
    problems = []
    for start, info, lines in _fenced_blocks(path.read_text(encoding="utf-8")):
        if info != "mermaid":
            continue
        body = [(n, l) for n, l in lines if l.strip() and not l.strip().startswith("%%")]
        if not body:
            problems.append(f"{path.name}:{start}: empty mermaid block")
            continue
        first = body[0][1].strip()
        if not first.startswith(("flowchart", "sequenceDiagram")):
            problems.append(f"{path.name}:{body[0][0]}: bad mermaid header {first!r}")
        is_flow = first.startswith("flowchart")
        for n, l in lines:
            if "\t" in l:
                problems.append(f"{path.name}:{n}: tab in mermaid block")
            if is_flow and not l.strip().startswith("%%"):
                if l.count("[") != l.count("]") or l.count("(") != l.count(")"):
                    problems.append(f"{path.name}:{n}: unbalanced brackets: {l.strip()}")
    return problems


SETTING_RE = re.compile(
    r"\b(?:LLM|SQL|AGENT|EVAL|LANGFUSE|TRACING|RETRIEVAL|RERANK|RERANKER|GEMINI|ANTHROPIC|"
    r"EMBEDDING|API|VECTOR|PG|DUCKDB|RRF)_?[A-Z0-9_]*\b"
)


def _known_settings() -> set[str]:
    from warehouse_agent.config import Settings

    known = {k.upper() for k in Settings.model_fields}
    for name in (".env.example", "docker-compose.yml"):
        p = ROOT / name
        if p.exists():
            known |= set(re.findall(r"\b[A-Z][A-Z0-9_]{2,}\b", p.read_text(encoding="utf-8")))
    return known | SETTING_ALLOWLIST


def check_settings(path: Path, known: set[str]) -> list[str]:
    problems = []
    rel = str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else path.name
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        for tok in re.findall(r"`([^`]+)`", line):
            if re.fullmatch(r"[\w./-]+\.(md|py|yml|yaml|toml|jsonl?|txt)", tok):
                continue  # a file name such as AGENTS.md, not a setting
            for m in SETTING_RE.finditer(tok):
                name = m.group(0)
                if name not in known and (rel, name) not in EXTRA_SETTING_ALLOW:
                    problems.append(f"{path.name}:{n}: unknown setting {name}")
    return problems


def check_flags(path: Path, scripts_dir: Path = ROOT / "scripts") -> list[str]:
    problems = []
    for _, _, lines in _fenced_blocks(path.read_text(encoding="utf-8")):
        for n, line in lines:
            m = re.search(r"python scripts/(\w+)\.py", line)
            if not m:
                continue
            script = scripts_dir / f"{m.group(1)}.py"
            if not script.exists():
                problems.append(f"{path.name}:{n}: no such script {script.name}")
                continue
            src = script.read_text(encoding="utf-8")
            boolopt = "BooleanOptionalAction" in src
            for f in re.finditer(r"(--[a-z][a-z-]*)(?!\.|[a-z-])", line[m.end():]):
                flag = f.group(1)
                cand = flag
                if boolopt and flag.startswith("--no-"):
                    cand = "--" + flag[5:]
                if f'"{cand}"' not in src and f"'{cand}'" not in src:
                    if (path.name, flag) not in EXTRA_FLAG_ALLOW:
                        problems.append(f"{path.name}:{n}: {script.name} has no flag {flag}")
    return problems


def _fail(problems):
    assert not problems, "\n" + "\n".join(problems)


@pytest.mark.parametrize("path", DOCS, ids=_ids(DOCS))
def test_links(path):
    _fail(check_links(path))


@pytest.mark.parametrize("path", DOCS, ids=_ids(DOCS))
def test_mermaid(path):
    _fail(check_mermaid(path))


@pytest.mark.parametrize("path", DOCS, ids=_ids(DOCS))
def test_setting_names(path):
    _fail(check_settings(path, _known_settings()))


@pytest.mark.parametrize("path", DOCS, ids=_ids(DOCS))
def test_cli_flags(path):
    _fail(check_flags(path))


# ---- agent graph sync ----

NODE = r"(\w+)(?:\[[^\]]*\]|\([^)]*\)|\{[^}]*\})?"
EDGE_RE = re.compile(NODE + r"\s*-->\s*(?:\|[^|]*\|\s*)?" + NODE)


def parse_graph_edges(lines: list[str]) -> set[tuple[str, str]]:
    edges = set()
    for l in lines:
        if l.strip().startswith("%%"):
            continue
        for m in EDGE_RE.finditer(l):
            a, b = (x.replace("__start__", "START").replace("__end__", "END") for x in m.groups())
            edges.add((a, b))
    return edges


def find_graph_block(text: str) -> list[str] | None:
    for _, info, lines in _fenced_blocks(text):
        if info == "mermaid" and any("%% agent-graph" in l for _, l in lines):
            return [l for _, l in lines]
    return None


def code_graph_edges() -> set[tuple[str, str]]:
    from warehouse_agent.agent.graph import build_graph

    out = set()
    for e in build_graph().get_graph().edges:
        s = {"__start__": "START", "__end__": "END"}.get(e.source, e.source)
        t = {"__start__": "START", "__end__": "END"}.get(e.target, e.target)
        out.add((s, t))
    return out


def test_agent_graph_sync():
    arch = ROOT / "docs" / "architecture.md"
    if not arch.exists():
        pytest.skip("docs/architecture.md not written yet")
    block = find_graph_block(arch.read_text(encoding="utf-8"))
    if block is None:
        pytest.skip("no '%% agent-graph' mermaid block yet")
    doc, code = parse_graph_edges(block), code_graph_edges()
    assert doc == code, f"missing in doc: {sorted(code - doc)}; extra in doc: {sorted(doc - code)}"


# ---- the checks themselves catch planted mistakes ----


def _write(tmp_path, name, text):
    p = tmp_path / name
    p.write_text(text, encoding="utf-8")
    return p


def test_catches_broken_link_and_anchor(tmp_path):
    _write(tmp_path, "real.md", "# Real Title\n")
    p = _write(tmp_path, "a.md", "[x](nope.md)\n[y](real.md#real-title)\n[z](real.md#bad)\n")
    probs = check_links(p)
    assert len(probs) == 2 and "a.md:1" in probs[0] and "a.md:3" in probs[1]


def test_catches_bad_mermaid(tmp_path):
    p = _write(tmp_path, "a.md", "```mermaid\nflowchart TD\n\tA[x --> B\n```\n")
    assert len(check_mermaid(p)) == 2  # tab, unbalanced bracket
    p2 = _write(tmp_path, "b.md", "```mermaid\ngraph TD\n```\n")
    assert len(check_mermaid(p2)) == 1


def test_catches_wrong_setting(tmp_path):
    p = _write(tmp_path, "a.md", "`AGENT_MAX_CALLS` and `AGENT_MAX_LLM_CALLS`\n")
    probs = check_settings(p, _known_settings())
    assert len(probs) == 1 and "AGENT_MAX_CALLS" in probs[0]


def test_catches_wrong_flag(tmp_path):
    p = _write(
        tmp_path, "a.md", "```bash\nuv run python scripts/ask.py --maxcalls 3 --no-warmup\n```\n"
    )
    probs = check_flags(p)
    assert len(probs) == 1 and "--maxcalls" in probs[0]


def test_catches_missing_graph_edge():
    edges = sorted(code_graph_edges())
    lines = ["%% agent-graph"] + [f"{a} --> {b}" for a, b in edges[1:]]
    assert parse_graph_edges(lines) != code_graph_edges()
    full = ["%% agent-graph"] + [f"{a} -->|x| {b}" for a, b in edges]
    assert parse_graph_edges(full) == code_graph_edges()
