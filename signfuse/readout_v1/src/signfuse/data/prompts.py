"""Prompts for windowed clips: spotting span + gloss id + mouthed word.

Spans are inclusive, window-relative and phrased in frames. Labels are coded
(``a_001_008_001_abashed``) or plain (``about02``); ``gloss`` keeps the variant either way,
so distinct signs never share a caption. :func:`build_gloss_ids` renumbers coded labels into the
plain family's style (``shark02``), which is what captions should use.

Two axes: ``style`` is what the clip *is* (``episode`` continuous signing, ``dictionary`` one
isolated demonstration), ``language`` is which sign language it is in. BOBSL and bsldict are
British, YouTube-ASL and asldict American; the wording is otherwise shared.
"""

from __future__ import annotations

import random
import re
import string
from collections.abc import Iterable, Mapping, Sequence

# Leading "<letter>_<NNN>_<NNN>_<NNN>_" path code on coded BOBSL labels; the last group is the
# variant index (s_018_058_001_stop and s_018_058_003_stop are DIFFERENT signs), so it is captured.
_PATH_CODE = re.compile(r"^[a-z]+_\d+_\d+_(\d+)_")
# Trailing variant disambiguator ("02", "02b"). A bare trailing letter ("areac") is left alone —
# indistinguishable from real words ending in a consonant ("arabic").
_VARIANT = re.compile(r"\d{2,}[a-z]?$")
# The "#001" that strip_path_code re-attaches for coded labels.
_CODED_VARIANT = re.compile(r"#\d+$")

# Tagged structure mirrors LTX-2's own caption format (ltx-trainer captioning.py) so finetune
# captions sit in the base model's prior.
_BOBSL_TEMPLATE = (
    "[VISUAL]: A sign language interpreter stands forward-facing, centred against a plain studio "
    "backdrop, and signs continuously in {language} with clear gestures and mouthing. "
    "{span}, the interpreter performs the gloss \"{gloss}\"; afterwards the interpreter continues "
    "signing.\n"
    "[SPEECH]: The sign language interpreter says the word \"{name}\".\n"
    "[SOUNDS]: None.\n"
    "[TEXT]: None."
)

# BSL dictionary demonstrations: one isolated sign, plain backdrop, hands at rest either side.
# The span is real here — `bsldict.active_span` finds where the hands actually move.
_BSLDICT_TEMPLATE = (
    "[VISUAL]: A sign language interpreter stands forward-facing, centred against a plain studio "
    "backdrop, and demonstrates a single {language} sign with clear gestures and mouthing. "
    "{span}, the interpreter performs the gloss \"{gloss}\"; the hands are at rest before and after "
    "the sign.\n"
    "[SPEECH]: The sign language interpreter says the word \"{name}\".\n"
    "[SOUNDS]: None.\n"
    "[TEXT]: None."
)

# v1 wording, kept verbatim: LoRAs trained before the two styles were aligned saw these captions,
# so inference has to be able to reproduce them.
_V1_BOBSL_TEMPLATE = (
    "[VISUAL]: The interpreter signs continuously in {language} with clear "
    "gestures and mouthing. {span}, the sign language interpreter performs the gloss "
    "\"{gloss}\"; afterwards the interpreter continues signing.\n"
    "[SPEECH]: The sign language interpreter says the word \"{name}\".\n"
    "[SOUNDS]: None.\n"
    "[TEXT]: None."
)

_V1_BSLDICT_TEMPLATE = (
    "[VISUAL]: A sign language interpreter stands centred against a plain studio backdrop and "
    "demonstrates a single {language} sign with clear gestures and mouthing. {span}, "
    "the interpreter performs the gloss \"{gloss}\"; before and after the sign the hands rest "
    "still.\n"
    "[SPEECH]: The sign language interpreter says the word \"{name}\".\n"
    "[SOUNDS]: None.\n"
    "[TEXT]: None."
)

# v3 captions every gloss packed into the window, one clause each. Clause order is shuffled per
# clip, so clause order never encodes frame order.
# {mouthing} is ", mouthing" or "" — signbank demonstrators do not mouth, so their captions must
# not claim it (and their [SPEECH] is "None.").
_V3_EPISODE_TEMPLATE = (
    "[VISUAL]: A sign language interpreter stands forward-facing, centred against a plain studio "
    "backdrop, and signs continuously in {language} with clear gestures{mouthing} and a "
    "professional facial expression. {visual}\n"
    "[SPEECH]: {speech}\n"
    "[SOUNDS]: None.\n"
    "[TEXT]: None."
)

_V3_DICTIONARY_TEMPLATE = (
    "[VISUAL]: A sign language interpreter stands forward-facing, centred against a plain studio "
    "backdrop, and demonstrates a single {language} sign with clear gestures{mouthing} and a "
    "professional facial expression. {visual} The hands are at rest before and after the sign.\n"
    "[SPEECH]: {speech}\n"
    "[SOUNDS]: None.\n"
    "[TEXT]: None."
)

# version -> style -> template
_TEMPLATES = {
    "v3": {"episode": _V3_EPISODE_TEMPLATE, "dictionary": _V3_DICTIONARY_TEMPLATE},
    "v2": {"episode": _BOBSL_TEMPLATE, "dictionary": _BSLDICT_TEMPLATE},
    "v1": {"episode": _V1_BOBSL_TEMPLATE, "dictionary": _V1_BSLDICT_TEMPLATE},
}
# Only v3 can caption more than one gloss; v1/v2 templates have a single {span}.
MULTI_GLOSS_VERSIONS = ("v3",)
LANGUAGES = {"bsl": "British Sign Language", "asl": "American Sign Language"}

DEFAULT_VERSION = "v3"
DEFAULT_STYLE = "episode"
DEFAULT_LANGUAGE = "bsl"
VERSIONS = tuple(_TEMPLATES)
STYLES = tuple(_TEMPLATES[DEFAULT_VERSION])


def build_gloss_ids(labels: Iterable[str], reserved: Iterable[str] = ()) -> dict[str, str]:
    """Coded label -> caption gloss id in the plain family's style: ``s_007_013_000_shark`` ->
    ``shark02``, each coded variant taking the next number that word still has free.

    Numbering depends on the whole vocabulary — pass every label in the spottings CSV plus
    ``reserved`` (sign-bank gloss ids, which share the namespace), never a filtered subset.
    """
    coded: dict[str, list[tuple[int, str]]] = {}
    taken: dict[str, set[int]] = {}
    for raw in labels:
        label = raw.strip()
        m = _PATH_CODE.match(label) if label else None
        # A word already ending in a digit ("CO2") cannot carry one, so it keeps the "#NNN" form.
        if m and not label[-1].isdigit():
            coded.setdefault(label[m.end():], []).append((int(m.group(1)), label))
        elif label and not m:
            word, num = _split_variant(label)
            taken.setdefault(word, set()).add(num)
    for raw in reserved:
        if raw.strip():
            word, num = _split_variant(raw.strip())
            taken.setdefault(word, set()).add(num)

    ids: dict[str, str] = {}
    for word, items in coded.items():
        used, n = taken.get(word, ()), 2
        for _, label in sorted(items):
            while n in used:
                n += 1
            ids[label] = f"{word}{n:02d}"
            n += 1
    return ids


def _split_variant(gloss: str) -> tuple[str, int]:
    """Plain gloss id -> ``(word, variant number)``; bare ``man`` is variant 1, ``man05b`` is 5."""
    m = _VARIANT.search(gloss)
    return (gloss[: m.start()], int(m.group().rstrip(string.ascii_lowercase))) if m else (gloss, 1)


def strip_path_code(label: str, gloss_ids: Mapping[str, str] | None = None) -> str:
    """The caption gloss id: ``s_007_013_000_shark`` -> ``shark02`` through ``gloss_ids``
    (:func:`build_gloss_ids`), or ``shark#000`` without one. Plain labels pass through."""
    label = label.strip()
    if gloss_ids and label in gloss_ids:
        return gloss_ids[label]
    m = _PATH_CODE.match(label)
    return f"{label[m.end():]}#{m.group(1)}" if m else label


def strip_variant(label: str) -> str:
    """The caption gloss: ``stop#001``/``stop02`` -> ``stop``. Variants of a word are the same sign
    recorded by a different signer, so they deliberately collapse to one caption gloss."""
    return _VARIANT.sub("", _CODED_VARIANT.sub("", strip_path_code(label)))


def gloss_mouthing_name(label: str) -> str:
    """The mouthed English word: path code and variant suffix removed, hyphens/underscores -> spaces."""
    return strip_variant(label).replace("-", " ").replace("_", " ").strip()


def _frame_span(start: int, end: int) -> str:
    return f"At frame {start}" if start == end else f"Between frames {start} and {end}"


def _frame_point(start: int) -> str:
    return f"Starting at frame {start}"


def build_window_prompt(
    gloss: str,
    spot_start: int,
    spot_end: int,
    *,
    style: str = DEFAULT_STYLE,
    version: str = DEFAULT_VERSION,
    language: str = DEFAULT_LANGUAGE,
) -> str:
    """Build a window prompt from the raw gloss label and an inclusive, window-relative span.

    ``style`` picks the template (``episode`` continuous signing, ``dictionary`` one isolated
    demonstration); ``language`` names the sign language; ``version`` picks the wording (``v1``
    reproduces the captions older LoRAs were trained on). The caption gloss drops the variant code
    entirely: ``s_007_013_000_shark`` and ``shark02`` both read ``shark``.
    """
    if version not in _TEMPLATES:
        raise ValueError(f"unknown prompt version {version!r}; expected one of {VERSIONS}")
    if style not in _TEMPLATES[version]:
        raise ValueError(f"unknown prompt style {style!r}; expected one of {STYLES}")
    if language not in LANGUAGES:
        raise ValueError(f"unknown language {language!r}; expected one of {tuple(LANGUAGES)}")
    if version in MULTI_GLOSS_VERSIONS:
        return build_spots_prompt(
            [{"gloss": gloss, "start": spot_start, "end": spot_end}],
            style=style, version=version, language=language,
        )
    return _TEMPLATES[version][style].format(
        span=_frame_span(spot_start, spot_end),
        gloss=strip_variant(gloss),
        name=gloss_mouthing_name(gloss),
        language=LANGUAGES[language],
    )


def build_spots_prompt(
    spots: Sequence[Mapping],
    *,
    style: str = DEFAULT_STYLE,
    version: str = DEFAULT_VERSION,
    language: str = DEFAULT_LANGUAGE,
    seed: int = 0,
    mouthing: bool = True,
) -> str:
    """Caption a window holding one or more glosses.

    Each spot is ``{"gloss", "start", "end"}`` with inclusive, window-relative bounds in the
    clip's **output** frame coords. Clause order is shuffled on ``seed``; the mouthed word is
    given a start frame only, since an interpreter can still be mouthing after the hands finish.
    ``mouthing=False`` (v3 only) drops the mouthing claim and sets ``[SPEECH]`` to ``None.`` —
    signbank demonstrators sign without mouthing. v1/v2 predate the flag and ignore it.
    """
    if not spots:
        raise ValueError("build_spots_prompt needs at least one spot")
    if version not in _TEMPLATES:
        raise ValueError(f"unknown prompt version {version!r}; expected one of {VERSIONS}")
    if style not in _TEMPLATES[version]:
        raise ValueError(f"unknown prompt style {style!r}; expected one of {STYLES}")
    if language not in LANGUAGES:
        raise ValueError(f"unknown language {language!r}; expected one of {tuple(LANGUAGES)}")
    if version not in MULTI_GLOSS_VERSIONS:
        if len(spots) > 1:
            raise ValueError(
                f"prompt.version={version!r} captions one gloss per clip, got {len(spots)}; "
                f"packed windows need one of {MULTI_GLOSS_VERSIONS}"
            )
        s = spots[0]
        return build_window_prompt(s["gloss"], int(s["start"]), int(s["end"]),
                                   style=style, version=version, language=language)

    order = list(spots)
    random.Random(seed).shuffle(order)
    visual, speech = [], []
    for s in order:
        start, end = int(s["start"]), int(s["end"])
        span, point = _frame_span(start, end), _frame_point(start)
        visual.append(f"{span}, the interpreter performs the gloss \"{strip_variant(s['gloss'])}\".")
        speech.append(
            f"{point}, the interpreter says the word \"{gloss_mouthing_name(s['gloss'])}\"."
        )
    return _TEMPLATES[version][style].format(
        visual=" ".join(visual),
        speech=" ".join(speech) if mouthing else "None.",
        mouthing=", mouthing" if mouthing else "",
        language=LANGUAGES[language],
    )
