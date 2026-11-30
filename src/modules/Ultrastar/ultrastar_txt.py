"""UltraStar txt format: the tags, note types and header values the writer uses (https://usdx.eu/format/)."""

from dataclasses import dataclass
from enum import Enum

FILE_ENCODING = "utf-8"


class UltrastarTxtTag(str, Enum):
    VERSION = "VERSION"
    ARTIST = "ARTIST"
    TITLE = "TITLE"
    MP3 = "MP3"
    AUDIO = "AUDIO"                  # 1.1.0
    VOCALS = "VOCALS"                # 1.1.0
    INSTRUMENTAL = "INSTRUMENTAL"    # 1.1.0
    GAP = "GAP"
    BPM = "BPM"
    LANGUAGE = "LANGUAGE"
    GENRE = "GENRE"
    YEAR = "YEAR"
    COVER = "COVER"
    COVERURL = "COVERURL"            # 1.2.0
    VIDEO = "VIDEO"
    VIDEOURL = "VIDEOURL"            # 1.2.0
    TAGS = "TAGS"                    # 1.1.0
    CREATOR = "CREATOR"
    COMMENT = "COMMENT"
    FILE_END = "E"
    LINEBREAK = "-"


class UltrastarTxtNoteTypeTag(str, Enum):
    NORMAL = ":"


@dataclass
class UltrastarTxtValue:
    version: str = "1.2.0"
    artist: str = ""
    title: str = ""
    year: str | None = None
    genre: str = ""
    mp3: str = ""
    audio: str = ""
    vocals: str | None = None
    instrumental: str | None = None
    video: str | None = None
    videoUrl: str | None = None
    language: str | None = None
    cover: str | None = None
    coverUrl: str | None = None
    tags: str | None = None
    creator: str = "UltraSinger-ng"
    comment: str = "UltraSinger-ng"


class FormatVersion(Enum):
    V1_0_0 = "1.0.0"
    V1_1_0 = "1.1.0"
    V1_2_0 = "1.2.0"
