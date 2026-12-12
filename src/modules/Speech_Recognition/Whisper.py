"""Whisper transcription (whisperX) with wav2vec2 word alignment. Models stay loaded in the worker
process across songs (one ASR model and one aligner); the runner replaces the worker when it grows."""

import contextlib
import logging
import re

import torch
import whisperx
from num2words import num2words
from torch.cuda import OutOfMemoryError

from modules.console_colors import blue_highlighted
from modules.Speech_Recognition.TranscribedData import from_whisper
from modules.Speech_Recognition.TranscriptionResult import TranscriptionResult

log = logging.getLogger("ultrasinger.whisper")

_TOKENS = re.compile(r"(\d+|\W+|\w+)")
_MODELS: dict = {}   # kind -> (key, model)


@contextlib.contextmanager
def _pickled_checkpoints():
    """whisperX and pyannote checkpoints are pickles; torch >= 2.6 loads with weights_only=True."""
    original = torch.load
    torch.load = lambda *a, **k: original(*a, **{**k, "weights_only": False})
    try:
        yield
    finally:
        torch.load = original


def _cached(kind: str, key: tuple, load):
    hit = _MODELS.get(kind)
    if hit is not None and hit[0] == key:
        return hit[1]
    if _MODELS.pop(kind, None) is not None:
        import gc
        gc.collect()        # whisperX pipelines sit in reference cycles: without this the old model keeps
        #                     its GPU memory and each new setting (a tuning trial) piles another one on top
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    with _pickled_checkpoints():
        model = load()
    _MODELS[kind] = (key, model)
    return model


def number_to_words(line: str, language: str = "en") -> str:
    """Numbers as words: the aligner has no characters for digits, so "2014" would get no timing."""
    out = []
    for token in _TOKENS.findall(line):
        if not token.isdecimal():          # only digit runs ("..." would be Python's Ellipsis to literal_eval)
            out.append(token)
            continue
        try:
            out.append(num2words(int(token), lang=language))
        except NotImplementedError:
            log.warning(f"num2words does not know language {language!r}: keeping {token!r}")
            out.append(token)
    return "".join(out)


# languages whisperX has no aligner for, aligned with a close language's (same Latin letters)
ALIGN_LIKE = {"bs": "hr"}


def _aligner(language: str, device: str, alignment_model: str | None):
    if alignment_model is None and language in ALIGN_LIKE:
        log.info(f"no aligner for {language!r}: aligning with {ALIGN_LIKE[language]!r}'s")
        language = ALIGN_LIKE[language]
    try:
        return _cached("align", (language, device, alignment_model),
                       lambda: whisperx.load_align_model(language_code=language, device=device,
                                                         model_name=alignment_model))
    except ValueError as e:
        raise ValueError(f"{e}: no alignment model for {language!r}; set transcribe.whisper.align_model "
                         "to a wav2vec2 model from Hugging Face") from e


def transcribe_with_whisper(audio_path: str, model: str, device: str, alignment_model: str | None, batch_size: int,
                            compute_type: str | None, language: str | None, keep_numbers: bool,
                            vad: dict | None = None, asr: dict | None = None) -> TranscriptionResult:
    """Transcribe, then align the words. compute_type None: float16 on CUDA, int8 on CPU. vad: whisperX's
    voice detection {method: pyannote | silero, vad_onset, vad_offset} (sung parts it misses are never
    transcribed); asr: faster-whisper options (the batched pipeline ignores some, e.g. no_speech_threshold)."""
    log.info(f"Transcribing with {blue_highlighted('whisper')} {model} on {device}")
    compute_type = compute_type or ("float16" if device == "cuda" else "int8")
    vad = dict(vad or {})
    method = vad.pop("method", "pyannote")
    asr_options = dict(asr or {})
    try:
        asr = _cached("asr", (model, language, device, compute_type, method, tuple(sorted(vad.items())), tuple(sorted(asr_options.items()))),
                      lambda: whisperx.load_model(model, language=language, device=device, compute_type=compute_type,
                                                  vad_method=method, vad_options=vad or None, asr_options=asr_options or None))
        audio = whisperx.load_audio(audio_path)
        result = asr.transcribe(audio, batch_size=batch_size, language=language)
        detected = result["language"]
        model_a, metadata = _aligner(language or detected, device, alignment_model)
        if not keep_numbers:
            for seg in result["segments"]:
                seg["text"] = number_to_words(seg["text"], language or detected)
        aligned = whisperx.align(result["segments"], model_a, metadata, audio, device, return_char_alignments=False)
    except OutOfMemoryError as e:
        raise RuntimeError("whisper ran out of GPU memory: lower transcribe.whisper.batch_size") from e
    return TranscriptionResult(convert_to_transcribed_data(aligned), detected)


def convert_to_transcribed_data(result_aligned) -> list:
    """Aligned words -> TranscribedData. Words the aligner left without timestamps (numbers, symbols)
    get start = end = None; the words.place_untimed step places them (and says so)."""
    out, untimed = [], 0
    for segment in result_aligned["segments"]:
        for obj in segment["words"]:
            w = from_whisper(obj)
            w.word = w.word + " "
            if "start" not in obj or "end" not in obj:
                w.start = w.end = None
                untimed += 1
            out.append(w)
    if untimed:
        log.info(f"{untimed} word(s) without timestamps from the aligner")
    return out


def align_lyrics_with_whisperx(audio_path: str, lyrics: str, language: str, device: str,
                               alignment_model: str | None) -> TranscriptionResult:
    """No transcription: align known lyrics (plain text) to the audio."""
    log.info(f"Aligning known lyrics with {blue_highlighted('wav2vec2')} ({language})")
    audio = whisperx.load_audio(audio_path)
    model_a, metadata = _aligner(language, device, alignment_model)
    segments = [{"text": number_to_words(" ".join(lyrics.split()), language), "start": 0.0,
                 "end": len(audio) / whisperx.audio.SAMPLE_RATE}]
    aligned = whisperx.align(segments, model_a, metadata, audio, device, return_char_alignments=False)
    return TranscriptionResult(convert_to_transcribed_data(aligned), language)


def align_segments(audio_path: str, segments: list[dict], language: str, device: str,
                   alignment_model: str | None) -> TranscriptionResult:
    """Known lyrics in time windows ({text, start, end}, e.g. lines of synced lyrics) aligned to the audio,
    each line only inside its window."""
    log.info(f"Aligning {len(segments)} lyric lines with {blue_highlighted('wav2vec2')} ({language})")
    audio = whisperx.load_audio(audio_path)
    model_a, metadata = _aligner(language, device, alignment_model)
    segs = [{**s, "text": number_to_words(" ".join(s["text"].split()), language)} for s in segments]
    aligned = whisperx.align(segs, model_a, metadata, audio, device, return_char_alignments=False)
    return TranscriptionResult(convert_to_transcribed_data(aligned), language)
