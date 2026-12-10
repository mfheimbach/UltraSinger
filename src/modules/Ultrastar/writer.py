"""UltraStar chart writer: notes (MidiSegments with line_start flags) + media info -> .txt.

Line breaks are written where the notes say (a line-break step decides them); the beat grid is the
chart BPM multiplied up to just below max_bpm.
"""

import logging
import os
import re

import langcodes
import librosa
from packaging import version

from modules.Midi.MidiSegment import MidiSegment
from modules.media_info import MediaInfo
from modules.Ultrastar.ultrastar_txt import FILE_ENCODING, FormatVersion, UltrastarTxtNoteTypeTag, UltrastarTxtTag, \
    UltrastarTxtValue
from modules.console_colors import blue_highlighted

log = logging.getLogger("ultrasinger.ultrastar_writer")

BEATS_PER_QUARTER = 4     # format: the UltraStar BPM counts quarter beats of the real tempo
ULTRASTAR_C4_MIDI = 48    # format: UltraStar pitch 0 = MIDI 48


def second_to_beat(seconds: float, real_bpm: float) -> float:
    return seconds * real_bpm / 60


def beat_gap(first: float, beats: list[float], period: float) -> float:
    """The last point of the beats' grid at or before the first note: the grid's phase is the circular mean
    of the beat times modulo the period. A first note before the first grid point keeps GAP on it."""
    import cmath
    import math
    z = sum(cmath.exp(2j * math.pi * t / period) for t in beats) / len(beats)
    phase = cmath.phase(z) / (2 * math.pi) % 1.0 * period
    gap = phase + math.floor((first - phase) / period + 1e-9) * period
    return gap if gap >= 0 else first


def get_multiplier(ultrastar_bpm: float, max_bpm: float) -> int:
    """Largest integer multiplier keeping the chart BPM below max_bpm (finer beat grid), at least 1."""
    if ultrastar_bpm == 0:
        raise ValueError("BPM is 0")
    multiplier = 1
    while ultrastar_bpm * (multiplier + 1) < max_bpm:
        multiplier += 1
    return multiplier


def get_language_name(language: str) -> str:
    return langcodes.Language.make(language=language).display_name()


def write_chart(basename: str, song_folder_output_path: str, midi_segments: list[MidiSegment],
                media_info: MediaInfo, format_version: FormatVersion, app_version: str, max_bpm: float,
                beats: list[float] | None = None) -> str:
    """Notes + media info -> <basename>.txt in song_folder_output_path. Returns the chart's path."""
    log.info(f"Using UltraStar {blue_highlighted(f'Format Version {format_version.value}')}")
    if media_info.audio_extension is None:
        raise ValueError("missing audio extension: required for the chart's audio tags")
    audio = f"{basename}.{media_info.audio_extension}"
    cover = basename + " [CO].jpg"
    txt = UltrastarTxtValue(
        version=format_version.value, artist=media_info.artist, title=media_info.title, mp3=audio, audio=audio,
        vocals=f"{basename} [Vocals].{media_info.audio_extension}",
        instrumental=f"{basename} [Instrumental].{media_info.audio_extension}",
        video=f"{basename}.{media_info.video_extension}" if media_info.video_extension else None,
        videoUrl=media_info.video_url, coverUrl=media_info.cover_url, language=media_info.language,
        cover=cover if os.path.isfile(os.path.join(song_folder_output_path, cover)) else None,
        year=extract_year(media_info.year) if media_info.year is not None else None,
        genre=format_separated_string(media_info.genre) if media_info.genre is not None else "",
        tags=f"key: {media_info.music_key}" if media_info.music_key is not None else None,
        creator=f"UltraSinger-ng {app_version}", comment=f"UltraSinger-ng {app_version}")
    path = os.path.join(song_folder_output_path, basename + ".txt")
    create_ultrastar_txt(midi_segments, path, txt, media_info.bpm, max_bpm, beats)
    return path


def create_ultrastar_txt(midi_segments: list[MidiSegment], ultrastar_file_output: str, txt: UltrastarTxtValue,
                         real_bpm: float, max_bpm: float, beats: list[float] | None = None) -> None:
    """Header and notes. Line breaks come from the notes' line_start flags (a line-break step decides
    them); without flags the chart has one line. beats: the song's beat times; GAP then sits on their grid
    (beat 0 on a beat of the song) instead of on the first note."""
    log.info(f"Creating UltraStar file {ultrastar_file_output}")
    ultrastar_bpm = real_bpm / BEATS_PER_QUARTER
    multiplication = get_multiplier(ultrastar_bpm, max_bpm)
    ultrastar_bpm = ultrastar_bpm * multiplication
    v = version.parse(txt.version)
    T = UltrastarTxtTag
    gap = midi_segments[0].start if not beats else beat_gap(midi_segments[0].start, beats, 60.0 / real_bpm)
    header = [(T.VERSION, txt.version, v >= version.parse("1.0.0")), (T.ARTIST, txt.artist, True),
              (T.TITLE, txt.title, True), (T.YEAR, txt.year, txt.year is not None),
              (T.LANGUAGE, txt.language and get_language_name(txt.language), txt.language is not None),
              (T.GENRE, txt.genre, bool(txt.genre)), (T.COVER, txt.cover, txt.cover is not None),
              (T.COVERURL, txt.coverUrl, v >= version.parse("1.2.0") and txt.coverUrl is not None),
              (T.MP3, txt.mp3, True), (T.AUDIO, txt.audio, v >= version.parse("1.1.0")),
              (T.VOCALS, txt.vocals, v >= version.parse("1.1.0") and txt.vocals is not None),
              (T.INSTRUMENTAL, txt.instrumental, v >= version.parse("1.1.0") and txt.instrumental is not None),
              (T.VIDEO, txt.video, txt.video is not None),
              (T.VIDEOURL, txt.videoUrl, v >= version.parse("1.2.0") and txt.videoUrl is not None),
              (T.BPM, round(ultrastar_bpm, 2), True),          # the chart's BPM, not the song's
              (T.GAP, int(gap * 1000), True),
              (T.TAGS, txt.tags, v >= version.parse("1.1.0") and txt.tags is not None),
              (T.CREATOR, txt.creator, True), (T.COMMENT, txt.comment, True)]
    with open(ultrastar_file_output, "w", encoding=FILE_ENCODING) as file:
        for tag, value, write in header:
            if write:
                file.write(f"#{tag.value}:{value}\n")
        previous_end_beat = 0
        for i, seg in enumerate(midi_segments):
            # start and end rounded from absolute times, so rounding errors never add up
            start_beat = round(second_to_beat((seg.start - gap) * multiplication, real_bpm))
            end_beat = round(second_to_beat((seg.end - gap) * multiplication, real_bpm))
            start_beat = max(start_beat, previous_end_beat)       # no overlap; at least one beat
            duration = max(1, end_beat - start_beat)
            previous_end_beat = start_beat + duration
            pitch = librosa.note_to_midi(seg.note) - ULTRASTAR_C4_MIDI
            kind = getattr(seg, "kind", None) or UltrastarTxtNoteTypeTag.NORMAL.value
            file.write(f"{kind} {start_beat} {duration} {pitch} {seg.word}\n")
            # a break after a word end where the next note starts a line
            if seg.word.endswith(" ") and i + 1 < len(midi_segments) and midi_segments[i + 1].line_start:
                show_next = second_to_beat(seg.end - gap, real_bpm) * multiplication
                file.write(f"{T.LINEBREAK.value} {round(show_next)}\n")
        file.write(T.FILE_END.value)


def format_separated_string(data: str) -> str:
    temp = re.sub(r'[;/]', ',', data)
    words = temp.split(',')
    words = [s for s in words if s.strip()]

    for i, word in enumerate(words):
        if "-" not in word:
            words[i] = word.strip().capitalize() + ', '
        else:
            dash_words = word.split('-')
            capitalized_dash_words = [dash_word.strip().capitalize() for dash_word in dash_words]
            formatted_dash_word = '-'.join(capitalized_dash_words) + ', '
            words[i] = formatted_dash_word

    formatted_string = ''.join(words)

    if formatted_string.endswith(', '):
        formatted_string = formatted_string[:-2]

    return formatted_string


def extract_year(date: str) -> str:
    """First four-digit year in a date string (MusicBrainz dates), else the string."""
    match = re.search(r'\b\d{4}\b', date)
    if match:
        return match.group(0)
    else:
        return date
