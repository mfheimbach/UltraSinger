"""Checkpoints: the artifacts that can be compared to the reference chart, and what that means for tuning.

A step that writes a checkpoint artifact (words, syllables, pitch, notes, the written chart) can be
judged on its own: compare the artifact before and after the step, against the chart. Such a step can
be tuned alone, one value group at a time (simple optimisation). A step that writes nothing comparable
(the stems, tempo, key, aux.game) shows its effect only at the next checkpoints downstream, mixed with
the steps that write them: it has to be explored together with those steps (grid style).

    from evaluation.checkpoints import analyse
    analyse(pipeline, initial)   # {"steps": {ref: {...}}, "markers": [...]}

`measured`: whether the evaluation records the comparison today (only the written chart: note score
and its metrics); the others are comparable by their nature, their measurement is still to be built.
"""
from __future__ import annotations

CHECKPOINTS = {
    "words": {"compare": "words vs the chart's lyrics: text (word error rate) and word starts", "measured": False},
    "lyrics": {"compare": "found lyrics vs the chart's text (word error rate of the best candidate)", "measured": False},
    "syllables": {"compare": "syllables vs the chart's notes: onsets within a tolerance, count, text", "measured": False},
    "pitch": {"compare": "pitch curve vs the chart's notes: pitch and chroma accuracy on sung frames", "measured": False},
    "notes": {"compare": "notes vs the chart: note score and its terms (start, end, pitch, text, missing, extra)",
              "measured": False},
    "file.txt": {"compare": "the written chart vs the chart: note score (the objective) and every metric", "measured": True},
}
# not comparable: the stems (no clean reference stems), tempo (a chart's BPM is a grid, not the tempo),
# key (charts carry none), language (the evaluation takes it from the chart), aux.* side channels


def analyse(pipeline, initial) -> dict:
    """Per enabled step (by the name overrides use): `direct` = the checkpoint artifacts it writes (compare
    right after it: tune alone); `via` = where its other outputs are first compared downstream, the first
    step per checkpoint artifact; `mode` = alone | together | unseen. `markers`: after which step which artifact can be
    compared, and whether it is measured today."""
    stages = pipeline.stages
    pipeline.bind(initial)
    ref = {id(st): (spec.ref or st.id) for spec, st in zip(pipeline.specs, stages)}
    steps, markers = {}, []
    for i, st in enumerate(stages):
        outs = list(dict.fromkeys(st.output_names.values()))
        direct = [a for a in outs if a in CHECKPOINTS]
        via, seen, frontier = [], set(), {a for a in outs if a not in CHECKPOINTS}
        for later in stages[i + 1:]:                # follow the uncompared outputs to the first checkpoints
            if not frontier:
                break
            if not frontier & set(later.input_names.values()):
                continue
            written = [a for a in later.output_names.values() if a in CHECKPOINTS]
            for a in written:                       # the first comparison of each kind
                if a not in seen:
                    seen.add(a)
                    via.append({"step": ref[id(later)], "artifact": a})
            frontier |= {a for a in later.output_names.values() if a not in CHECKPOINTS}
        steps[ref[id(st)]] = {"direct": direct, "via": via,
                              "mode": "alone" if direct else "together" if via else "unseen"}
        for a in direct:
            markers.append({"after": ref[id(st)], "artifact": a, **CHECKPOINTS[a]})
    return {"steps": steps, "markers": markers}
