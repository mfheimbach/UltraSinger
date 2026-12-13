# Queues

`us queue FILE --detach` runs a file's commands one after another (`--dry-run` lists them). Finished one-off
queues are deleted (git history keeps them); what is left:

- `slots_wide.yaml`: "lyrics first and word slots (joint)" with widened ranges, then judged on fresh songs (running 2026-12-13/14)
- `unsung.yaml`: "Unsung syllables without a note removed" (off; to discuss before running)
- `timing.yaml`: the timing-tree tunings (wait for the beat inputs)
- `tuned_vs_tuned.yaml`: learned segmentation tuned against tuned (waits for many more songs)
- `models.yaml`: the model round (separators, pitch trackers; long)
- `smoke.yaml`: every kind of step, small: run after larger changes
