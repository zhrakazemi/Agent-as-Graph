"""Build auditable query sets from numbered LiveMCPBench annotations."""

import csv
import hashlib
import json
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from .catalog import Catalog


@dataclass(frozen=True)
class Query:
    """Store one request, its task group, and held-out relevance judgments."""

    task_id: str
    category: str
    step: int
    text: str
    gold: frozenset[str]


def numbered(text: str) -> list[str]:
    """Parse numbered lines while preserving continuation lines and decimals."""
    fields = re.split(r"(?:^|\n)[ \t]*\d+[.)、][ \t]*", text.strip())
    if fields[0] or len(fields) == 1 or any(not v.strip() for v in fields[1:]):
        raise ValueError("Expected a nonempty numbered list")
    return [v.strip() for v in fields[1:]]


def alignment(record: dict[str, str], steps: list[str], names: list[str]) -> list[list[str]]:
    """Validate the annotation fingerprint and resolve 1-based tool references.

    Parameters
    ----------
    record : dict
        A row of the project-specific alignment file. A dash means no clear call.
    steps, names : list of str
        Original step texts and tool names, in their annotated order.

    Returns
    -------
    list of list of str
        One list of assigned tool names per step.
    """
    raw = json.dumps([steps, names], ensure_ascii=False).encode()
    if hashlib.sha256(raw).hexdigest() != record["annotation_sha256"]:
        raise ValueError(f"Annotation changed for {record['task_id']}")
    groups = [
        [] if item == "-" else [int(v) for v in item.split("+")] for item in record["steps"].split()
    ]
    used = {idx for group in groups for idx in group}
    if used != set(range(1, len(names) + 1)) or len(groups) != len(steps):
        raise ValueError(f"Invalid step alignment for {record['task_id']}")
    return [[names[i - 1] for i in group] for group in groups]


def resolve(names: list[str], owners: dict[str, set[str]]) -> tuple[frozenset[str], str]:
    """Exclude entire judgments if any reference is missing or ambiguous."""
    if not names:
        return frozenset(), "unassigned"
    if any(n not in owners for n in names):
        return frozenset(), "missing"
    if any(len(owners[n]) != 1 for n in names):
        return frozenset(), "ambiguous"
    return frozenset().union(*(owners[n] for n in names)), "included"


def prepare(
    catalog: Catalog, annotations: Path, mapping: Path
) -> tuple[dict[str, list[Query]], dict]:
    """Separate retrieval inputs from labels and record coverage.

    Parameters
    ----------
    catalog : Catalog
        Source of exact tool-to-agent mappings.
    annotations, mapping : Path
        Benchmark JSON and project alignment CSV.

    Returns
    -------
    sets : dict
        Aligned steps, direct questions, and a positional sensitivity check.
    audit : dict
        Counts, ambiguity diagnostics and exclusion reasons per query.
    """
    rows = json.loads(annotations.read_text(encoding="utf-8"))
    with mapping.open(encoding="utf-8", newline="") as stream:
        links = list(csv.DictReader(stream))
    by_id = {r["task_id"]: r for r in links}
    if (
        len(links) != len(by_id)
        or len(rows) != len(links)
        or {r["task_id"] for r in rows} != by_id.keys()
    ):
        raise ValueError("Mapping must cover each unique task exactly once")
    owners = catalog.owners
    sets = {"step": [], "direct": [], "positional": []}
    counts = Counter()
    issues = Counter()
    excluded = []
    for row in rows:
        meta, task = row["Annotator Metadata"], row["task_id"]
        steps = numbered(meta["Steps"])
        names = numbered(meta["Tools"])
        groups = alignment(by_id[task], steps, names)
        ns, nt = int(meta["Number of steps"]), int(meta["Number of tools"])
        counts.update(
            tasks=1,
            steps=len(steps),
            mentions=len(names),
            declared_steps=ns,
            declared_tools=nt,
            declared_equal=int(ns == nt),
            parsed_equal=int(len(steps) == len(names)),
            wrong_tool_count=int(nt != len(names)),
            wrong_step_count=int(ns != len(steps)),
        )
        issues.update(n for n in names if len(owners.get(n, set())) != 1)
        candidates = [("direct", 0, row["Question"], names)]
        for i, (text, group) in enumerate(zip(steps, groups, strict=True), 1):
            candidates.append(("step", i, text, group))
            if len(steps) == len(names):
                candidates.append(("positional", i, text, [names[i - 1]]))
        for mode, step, text, labels in candidates:
            gold, reason = resolve(labels, owners)
            counts[f"{mode}_{reason}"] += 1
            if gold:
                sets[mode].append(Query(task, row["category"], step, text, gold))
            else:
                excluded.append([mode, task, step, reason])
    return sets, {
        "agents": len(catalog.agents),
        "tools": len(catalog.tools),
        "distinct_names": len(owners),
        "shared_names": sum(len(v) > 1 for v in owners.values()),
        "empty_tool_descriptions": sum(not n.description.strip() for n in catalog.tools),
        "counts": dict(counts),
        "problem_mentions": dict(issues),
        "missing": sorted(n for n in issues if n not in owners),
        "exclusions": excluded,
    }
