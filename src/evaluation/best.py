"""The working best: settings confirmed by earlier runs, the base every later tuning and experiment builds on
(a later step is fitted on the settings it will run with, not on config defaults).

    results/best.yaml        an ordered list of entries {source, overrides, evidence, date}; outside the repo

Entries come from
  - us tune: a group whose pick passed the confirm step and the guard, with the holdout not significantly
    worse; the entry holds the run's --with and the group's adopted overrides (smoke runs and runs on fewer
    than tuning.best_min_songs songs never write)
  - us exp with `promote: true`: the best configuration whose paired 95% interval against the reference is
    above 0 and whose guard metrics are not significantly worse (all songs run)
  - us best add --exp NAME LABEL, us best add --candidate results/tuning/<time>/candidate.yaml (by hand)
Later entries win for the same setting. `--no-best` on us tune / us exp builds on the plain configuration
(and writes nothing). config.yaml changes only with us adopt.
"""

from __future__ import annotations

import datetime
import os

import yaml


def path(plan: dict) -> str:
    return os.path.join(plan["evaluation"]["results"], "best.yaml")


def entries(plan: dict) -> list[dict]:
    try:
        with open(path(plan), encoding="utf-8") as f:
            return list(yaml.safe_load(f) or [])
    except FileNotFoundError:
        return []


def _key(ov: str) -> str:
    """What an override sets: step.param / step.use / step.after (a move), or the whole +insert / -drop."""
    if ov.startswith(("+", "-")):
        return ov
    k = ov.partition("=")[0]
    return k[:-len(".before")] + ".after" if k.endswith(".before") else k


def merge(*lists: list[str]) -> list[str]:
    """Overrides in order, a later one replacing an earlier one that sets the same thing."""
    out: dict[str, str] = {}
    for ovs in lists:
        for ov in ovs:
            k = _key(ov)
            out.pop(k, None)
            out[k] = ov
    return list(out.values())


def overrides(plan: dict) -> list[str]:
    return merge(*[e.get("overrides") or [] for e in entries(plan)])


def _save(plan: dict, es: list[dict]) -> None:
    os.makedirs(os.path.dirname(path(plan)), exist_ok=True)
    with open(path(plan), "w", encoding="utf-8") as f:
        yaml.safe_dump(es, f, sort_keys=False, allow_unicode=True)


def add(plan: dict, source: str, ovs: list[str], evidence: dict | None = None) -> dict:
    e = {"source": source, "overrides": list(ovs), "evidence": evidence or {},
         "date": datetime.datetime.now().isoformat(timespec="seconds")}
    _save(plan, entries(plan) + [e])
    return e


def add_candidate(plan: dict, file: str, note: str = "", pick: str | None = None) -> dict | None:
    """A tuning result's candidate.yaml by hand (adopted provisionally): only its overrides the working best
    does not already set this way, so dropping an earlier entry still drops that entry. pick: a group's
    best settings from the file's evidence instead (what {candidate: GROUP, pick: true} runs), for a run
    that adopted nothing (--no-promote)."""
    with open(file, encoding="utf-8") as f:
        doc = yaml.safe_load(f) or {}
    if doc.get("max_trials"):
        raise SystemExit(f"{file}: a quick check (us tune --trials), not a tuning result")
    # Only what the run itself chose: its overrides also repeat the working best it started from, which may be
    # stale by now (another entry added since) and would silently undo that entry (2026-12-13).
    groups = [g for g in (doc.get("evidence") or {}).get("groups") or [] if isinstance(g, dict)]
    ovs = doc.get("overrides") or []
    if any("adopted" in g for g in groups):
        ovs = [o for g in groups for o in g.get("adopted") or []]
    if pick:
        hit = [g for g in groups if g.get("name") == pick]
        if not hit or "pick" not in hit[0]:
            raise SystemExit(f"{file}: no pick for group {pick!r} (groups: {', '.join(str(g.get('name')) for g in groups)})")
        base = set(merge(doc.get("overrides") or []))
        ovs = list(hit[0].get("adopted") or []) or [o for o in merge(hit[0]["pick"]) if o not in base]
    cur = overrides(plan)
    new = [o for o in merge(ovs) if o not in cur]   # the candidate's last word per setting
    if not new:
        return None
    ev = doc.get("evidence") or {}
    return add(plan, f"candidate {os.path.basename(os.path.dirname(os.path.abspath(file)))} (by hand)", new,
               {"note": note, "holdout_gain": ev.get("holdout_gain"), "holdout_ci": ev.get("holdout_ci")})


def drop(plan: dict, which: str) -> list[dict]:
    """which: an entry's number (1-based, as `us best` lists them) or 'all'; returns the dropped entries."""
    es = entries(plan)
    if which == "all":
        gone, es = es, []
    else:
        i = int(which) - 1
        if not 0 <= i < len(es):
            raise SystemExit(f"best: no entry {which} (has {len(es)})")
        gone = [es.pop(i)]
    _save(plan, es)
    return gone


def table(plan: dict) -> str:
    es = entries(plan)
    if not es:
        return f"{path(plan)}: empty (runs build on the plain configuration)"
    rows = [f"{i}. {e['source']} ({e.get('date', '')}): {' '.join(e['overrides'])}" for i, e in enumerate(es, 1)]
    return "\n".join([path(plan)] + rows + ["", f"in effect: {' '.join(overrides(plan))}"])
