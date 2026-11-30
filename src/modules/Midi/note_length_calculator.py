def get_sixteenth_note_second(real_bpm: float) -> float:
    """Length of a 1/16 note in seconds."""
    return 60 / real_bpm / 4
