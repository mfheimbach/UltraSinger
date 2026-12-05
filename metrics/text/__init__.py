"""Text metrics: your code. The workbench (Metrics) edits these files next to live results.

    parse.py    tokens -> tokens   (both sides: syllables into words, cleaning, ...)
    pair.py     tokens -> pairs    (which chart tokens and which of ours belong together)
    grade.py    pairs  -> pairs    (category and cost of every pair; anything else you want to see)
    sounds.py   how words sound: IPA (gruut) and a feature distance between two IPA strings (panphon)
    metrics.py  METRICS: which steps make a metric; HEADLINE: a checkpoint's main value
    checks.py   check_ functions: small examples that must hold, run on every edit

The tokens table (pandas): side (chart | ours), id, text, t0, t1 (seconds; None for found lyrics),
line (the chart line; -1 for ours), src, syl (still a syllable), newline (a chart line starts here).
The pairs table: pair, chart, ours (lists of token ids), plus whatever your steps add.
src/evaluation/textmetrics.py only feeds and runs these steps; nothing happens in between.
"""
