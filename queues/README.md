# Queues

`us queue FILE --detach` runs a file's commands one after another (`--dry-run` lists them). Finished one-off
queues are deleted (git history keeps them); what is left:

- `retune.yaml`: both joint tunings again on the corrected references (2026-12-16), then both picks on fresh songs
- `unsung.yaml`: "Unsung syllables without a note removed" (off; to discuss before running)
- `quick_wins.yaml`: one-change screen (edge snapping off, Whisper voice detection x2, timing tree after GAME), then the segmentation learning curve
- `tree_merge.yaml`: the timing tree after the merge, trained and checked untuned (after quick_wins)
- `tree_tune.yaml`: the tree after the merge with line gaps from before it, tuned jointly, confirmed on the second fresh batch
- `tree_round2.yaml`: fresh step views without the tree, trees on them (clean pairs; after the global offset), separate start and end shares tuned, confirmed on the second fresh batch (night, ~8 h)
- `tree_offset.yaml`: the tuning of the tree after the global offset again (after the fix for notes before 0 s), confirmed
- `tree_beats.yaml`: the tree after the merge with the beat grid as inputs: which beat columns and how many beats of the n-gram help (offline screen), then the tree with all of them on audit5's songs
- `tree_cues.yaml`: the tree after the merge with many cue groups (beats, grid, pitch-track voicing and jumps, syllables, mix and vocal onsets, loudness, phrase, song): screened offline, then all of them on audit5's songs
- `tree_cues2.yaml`: the same without song-wide cues (song stats, bpm hurt held-out notes): beat phase + mix and vocal onsets, and all note-level cues
- `timing.yaml`: the timing-tree tunings (wait for the beat inputs)
- `tuned_vs_tuned.yaml`: learned segmentation tuned against tuned (waits for many more songs)
- `models.yaml`: the model round (separators, pitch trackers; long)
- `smoke.yaml`: every kind of step, small: run after larger changes
