"""Optional LLM linking: Claude reads the handwritten captions and links them to photos.

Geometry always comes from OpenCV. Claude gets the downscaled page with numbered boxes
plus a full-resolution crop of each text block, and returns per text block: the photo ids
it belongs to, a transcription and a normalized date. Answers are cached per page under
`<work_dir>/llm/` keyed by a hash of everything sent, so re-runs don't pay twice.
"""

from __future__ import annotations

import base64
import datetime as dt
import hashlib
import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .debug import photo_color
from .imageio import downscale
from .model import DateStamp, Issue, Link, Page, Photo, Point

DEFAULT_MODEL = "claude-opus-5-6"
# Models offered on the start page: (id, label, note). Prices per million input/output tokens.
MODELS = [
    ("claude-opus-5-6", "Claude Opus 5.6", "default: reads handwriting well ($4 / $20)"),
    ("claude-opus-5-5", "Claude Opus 5.5", "previous Opus, same price ($4 / $20)"),
    ("claude-sonnet-5-6", "Claude Sonnet 5.6", "half the price of Opus ($2 / $10)"),
    ("claude-sonnet-5-5", "Claude Sonnet 5.5", "previous Sonnet, same price ($2 / $10)"),
    ("claude-haiku-5-5", "Claude Haiku 5.5", "cheapest, may misread hard handwriting ($0.10 / $0.50)"),
    ("claude-fable-5-2", "Claude Fable 5.2", "most capable, twice the price of Opus ($8 / $40)"),
]
# Models with a server-side refusal fallback (`fallbacks="default"`); Haiku has none.
FALLBACK_MODELS = {"claude-opus-5-6", "claude-opus-5-5", "claude-opus-5", "claude-sonnet-5-6",
                   "claude-sonnet-5-5", "claude-fable-5-2", "claude-fable-5-1"}
# Effort levels offered on the start page (`output_config.effort`). None = the model's default
# (medium on Opus, Sonnet 5.6 and Haiku 5.5, high on Sonnet 5.5 and Fable). Lower effort means less
# thinking, which is most of the output tokens and so most of the cost.
EFFORTS = ("low", "medium", "high", "xhigh", "max")
ISSUE_KINDS = ("missed_caption", "missed_photo", "merged_photos", "bad_frame", "other")
PROMPT_VERSION = 3  # bump when the prompt or schema changes, invalidates the cache
PAGE_LONG_SIDE = 1568
CROP_LONG_SIDE = 1200
JPEG_QUALITY = 88

SYSTEM_PROMPT = """\
You read scanned pages from Swedish family photo albums. Each page holds a few photo prints
on paper, with handwritten captions (mostly Swedish) in the free space beside, below or above
the prints.

You get:
1. An overview of the page. Each photo is outlined in a colour and labelled P<n> in its
   middle. Each candidate text block found by a detector is outlined in black and labelled
   T<n> on a yellow tag.
2. A close-up of each text block, labelled T<n>.
3. A close-up of the date stamp on some photos, labelled S<n> for photo P<n>: small orange or
   red seven-segment digits that the camera printed into the photo, turned to reading
   direction. An OCR found the stamp there and read it, but its reading is often wrong.
4. A list of the photos, with the OCR's reading of their stamps.

For every text block, decide:
- is_caption: true if it is handwriting or lettering that describes photos. False for
  stickers, drawings, arrows, decorations, stains, punch holes and other non-text.
- photo_ids: the photos the caption belongs to. Usually the nearest photo, the one the text
  sits beside or under. A caption between two photos may describe both. A heading over
  the whole page (a place, an event, a year) applies to all photos on the page. Empty if
  is_caption is false.
- transcription: the text exactly as written, keeping the original spelling, Swedish letters
  (å ä ö) and line breaks (as \\n). Use [?] for a word you cannot read. Empty if is_caption is
  false.
- date: the date the caption states or implies, as YYYY-MM-DD, or YYYY-MM or YYYY when only
  that much follows. Resolve Swedish holidays and names of days, e.g. "Annandag jul -84" ->
  1984-12-26, "Midsommarafton 1990" -> 1990-06-22, "Påsk 95" -> 1995-04-16 (Easter Sunday),
  "Sommaren -87" -> 1987. Two-digit years like -84 or '84 are 1984; use
  20xx only if 19xx is implausible next to the camera dates. null if the text implies no date.

Return every text block exactly once, using the ids shown.

For every stamp close-up S<n>, read the stamp yourself (do not just repeat the OCR):
- photo_id: n.
- found: true if the close-up shows a camera-printed date.
- text: the stamp exactly as printed, with the spaces and apostrophe, e.g. "6 5 '95" or
  "'93 7 14". Use ? for a digit you cannot read. Empty if not found.
- date: the date as YYYY-MM-DD, or null if you cannot read every digit with confidence. The
  year has two digits between '75 and '15; the order of day, month and year varies between
  cameras (an apostrophe marks the year). The stamp shows what the camera's clock said, even
  if a caption suggests another date.

Also list in "issues" clear problems with the detected boxes, so a person can fix them:
- missed_caption: handwriting on the paper that no T box covers. photo_ids: the photo it
  belongs to. note: where it is and, if readable, what it says.
- missed_photo: a print with no P outline.
- merged_photos: one P outline that covers two or more separate prints.
- bad_frame: a P outline that clearly cuts off part of its print or takes in a lot of paper
  or a neighbouring print.
- other: anything else that would make the crop or caption wrong. Explain in note.
Write notes in English and keep them short. Report only what you can actually see. An
empty list is the normal answer for a well-detected page."""

SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "texts": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "integer"},
                    "is_caption": {"type": "boolean"},
                    "photo_ids": {"type": "array", "items": {"type": "integer"}},
                    "transcription": {"type": "string"},
                    "date": {"anyOf": [{"type": "string"}, {"type": "null"}]},
                },
                "required": ["id", "is_caption", "photo_ids", "transcription", "date"],
                "additionalProperties": False,
            },
        },
        "stamps": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "photo_id": {"type": "integer"},
                    "found": {"type": "boolean"},
                    "text": {"type": "string"},
                    "date": {"anyOf": [{"type": "string"}, {"type": "null"}]},
                },
                "required": ["photo_id", "found", "text", "date"],
                "additionalProperties": False,
            },
        },
        "issues": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "kind": {"type": "string", "enum": list(ISSUE_KINDS)},
                    "photo_ids": {"type": "array", "items": {"type": "integer"}},
                    "note": {"type": "string"},
                },
                "required": ["kind", "photo_ids", "note"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["texts", "stamps", "issues"],
    "additionalProperties": False,
}


STAMP_PROMPT_VERSION = 2
STAMP_SYSTEM_PROMPT = """\
You read the date that a film camera printed into a photo: small orange or red
seven-segment digits, usually near a corner, such as 6 5 '95, '93 7 14 or 98 6 26. The
order of day, month and year varies between cameras. The year has two digits, between
'75 and '15. The print may lie rotated, so the stamp may run up or down the image.

Answer:
- found: true only if you can see such a camera-printed date in the photo. Handwriting,
  signs, clocks or calendars in the scene are not date stamps.
- text: the stamp exactly as printed, with the spaces and apostrophe, e.g. "6 5 '95".
  Use ? for a digit you cannot read. Empty if not found.
- date: the date as YYYY-MM-DD, or null if you cannot read it with confidence. When the
  field order is ambiguous (e.g. 6 5 '95), use the field order of the stamps on other photos
  of the same page if they are given (e.g. "24 5 '92" = 1992-05-24 is day month 'year, so
  "5 6 '92" is 1992-06-05), otherwise day month year. Keep that order even if another order
  would give a date closer to theirs.
- corner: when close-ups of the photo's corners were sent, the one that shows the stamp
  ("bottom right", "top left", "bottom left" or "top right", without ", turned"), or
  "elsewhere" if the stamp is in the photo but in none of them. Empty if not found or if no
  corner close-ups were sent."""

STAMP_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "found": {"type": "boolean"},
        "text": {"type": "string"},
        "date": {"anyOf": [{"type": "string"}, {"type": "null"}]},
        "corner": {"type": "string", "enum": ["bottom right", "top left", "bottom left",
                                              "top right", "elsewhere", ""]},
    },
    "required": ["found", "text", "date", "corner"],
    "additionalProperties": False,
}


@dataclass
class StampAnswer:
    found: bool
    text: str
    date: str | None
    model: str
    corner: str = ""  # the corner close-up that showed it (only sent with no stamp box)


class LlmUnavailable(RuntimeError):
    """The SDK is missing or no credentials work: raised once, before any page is processed."""


@dataclass
class TextAnswer:
    id: int
    is_caption: bool
    photo_ids: list[int]
    transcription: str
    date: str | None


@dataclass
class StampRead:
    """Claude's reading of a stamp the OCR found (part of the page answer)."""
    photo_id: int
    found: bool
    text: str
    date: str | None


@dataclass
class LlmResult:
    texts: list[TextAnswer]
    issues: list[Issue]
    model: str
    cached: bool
    stamps: list[StampRead] = field(default_factory=list)


_PARTIAL_DATE = re.compile(r"^(\d{4})(?:-(\d{2}))?$")


def normalize_date(s: str | None) -> str | None:
    """Keep YYYY-MM-DD, YYYY-MM or YYYY if it is a real date, else None."""
    if not s:
        return None
    s = s.strip()
    try:
        return dt.date.fromisoformat(s).isoformat() if len(s) == 10 else _partial(s)
    except ValueError:
        return None


def _partial(s: str) -> str | None:
    m = _PARTIAL_DATE.match(s)
    if not m:
        return None
    if m.group(2) and not 1 <= int(m.group(2)) <= 12:
        return None
    return s


class LlmLinker:
    def __init__(self, model: str = DEFAULT_MODEL, effort: str | None = None) -> None:
        if effort is not None and effort not in EFFORTS:
            raise LlmUnavailable(f"Unknown effort {effort!r}: use one of {', '.join(EFFORTS)}")
        self.effort = effort
        try:
            import anthropic
        except ImportError as e:
            raise LlmUnavailable("--llm needs the 'anthropic' package: pip install anthropic") from e
        self._anthropic = anthropic
        self.model = model
        try:
            self.client = anthropic.Anthropic()
            # Free call that checks credentials and the model id before the batch starts.
            self.client.models.retrieve(model)
        except anthropic.AuthenticationError as e:
            raise LlmUnavailable("Anthropic credentials rejected: check ANTHROPIC_API_KEY") from e
        except anthropic.NotFoundError as e:
            raise LlmUnavailable(f"Unknown model {model!r}") from e
        except anthropic.APIConnectionError as e:
            raise LlmUnavailable(f"Cannot reach the Anthropic API: {e}") from e
        except (anthropic.AnthropicError, TypeError) as e:  # TypeError: no credentials at all
            raise LlmUnavailable("no Anthropic credentials found: set ANTHROPIC_API_KEY") from e

    @property
    def tag(self) -> str:
        """Model plus effort, as hashed into cache keys: answers at another effort are other
        answers. The model's default effort keeps the plain model id (and older caches)."""
        return self.model if self.effort is None else f"{self.model}@{self.effort}"

    def link(self, page: Page, img_bgr: np.ndarray, cache_dir: Path, *, force: bool = False
             ) -> LlmResult | None:
        """Ask Claude about this page. None (with a warning) if no usable answer came back.
        `force` asks again even if an answer for exactly this request is cached."""
        # Called even for pages without text boxes: Claude may spot captions the detector missed.
        req = self.prepare(page, img_bgr)
        cache_path = cache_dir / f"{page.page_id}.json"
        data = None if force else read_cache(cache_path, req.digest)
        cached = data is not None
        if data is None:
            data = self._call(page.page_id, req.content)
            if data is None:
                return None
            write_cache(cache_path, req.digest, self.model, data, self.effort)
        return self.result(page, data, cached=cached)

    def cached(self, page: Page, img_bgr: np.ndarray, cache_dir: Path
               ) -> tuple[LlmResult | None, Request]:
        """The cached answer for this page as it is now (no API call), plus the request that
        would be sent if there is none."""
        req = self.prepare(page, img_bgr)
        data = read_cache(cache_dir / f"{page.page_id}.json", req.digest)
        return (self.result(page, data, cached=True) if data is not None else None), req

    def result(self, page: Page, data: dict, *, cached: bool) -> LlmResult:
        return LlmResult(texts=_validate(page, data), issues=_validate_issues(page, data),
                         model=self.model, cached=cached, stamps=_validate_stamps(page, data))

    def prepare(self, page: Page, img_bgr: np.ndarray) -> Request:
        h = hashlib.sha256()
        h.update(f"{self.tag}|{PROMPT_VERSION}|".encode())
        h.update(json.dumps(SCHEMA, sort_keys=True).encode())
        overview = _encode(render_overview(page, img_bgr))
        h.update(overview)
        content: list[dict] = [{"type": "text", "text": "Page overview:"}, _image(overview)]
        for t in page.texts:
            crop = _encode(text_crop(t, img_bgr, page.photos))
            h.update(crop)
            content += [{"type": "text", "text": f"T{t.id}:"}, _image(crop)]
        for ph in page.photos:
            if ph.stamp is not None:
                zoom = _encode(stamp_zoom(img_bgr, ph.stamp.corners))
                h.update(zoom)
                content += [{"type": "text", "text": f"S{ph.id} (date stamp on P{ph.id}):"},
                            _image(zoom)]
        lines = []
        for ph in page.photos:
            st = ph.stamp
            if st is None:
                lines.append(f"P{ph.id}: no date stamp found")
            else:
                who = "OCR read" if st.reader == "ocr" else "read before as"
                if st.manual and st.date is None:
                    lines.append(f"P{ph.id}: date stamp S{ph.id}, marked in review, not read yet")
                else:
                    lines.append(f'P{ph.id}: date stamp S{ph.id}, {who} "{st.text or "?"}"'
                                 + (f" = {st.date}" if st.date else " (no valid date)"))
        ids = ", ".join(f"T{t.id}" for t in page.texts) or "(none detected)"
        sids = ", ".join(f"S{ph.id}" for ph in page.photos if ph.stamp) or "(none)"
        prompt = ("Photos:\n" + ("\n".join(lines) or "(none detected)")
                  + f"\n\nText blocks: {ids}\nStamp close-ups: {sids}\n"
                  "Answer for every text block and every stamp close-up, then list any issues.")
        h.update(prompt.encode())
        content.append({"type": "text", "text": prompt})
        return Request(page_id=page.page_id, content=content, digest=h.hexdigest())

    def params(self, content: list[dict], system: str = SYSTEM_PROMPT,
               schema: dict[str, Any] = SCHEMA) -> dict:
        """Messages API parameters shared by the direct call and the Batch API."""
        output: dict[str, Any] = {"format": {"type": "json_schema", "schema": schema}}
        if self.effort is not None:
            output["effort"] = self.effort
        return {
            "model": self.model,
            "max_tokens": 16000,
            "system": [{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
            "messages": [{"role": "user", "content": content}],
            "output_config": output,
        }

    def read_stamp(self, page: Page, photo: Photo, img_bgr: np.ndarray, cache_dir: Path, *,
                   force: bool = False) -> StampAnswer | None:
        """Ask Claude to read the date the camera printed into one photo. None (with a
        warning) if no usable answer came back."""
        content, digest = self.prepare_stamp(page, photo, img_bgr)
        cache_path = cache_dir / "stamps" / f"{page.page_id}__P{photo.id}.json"
        data = None if force else read_cache(cache_path, digest)
        if data is None:
            data = self._call(page.page_id, content, STAMP_SYSTEM_PROMPT, STAMP_SCHEMA)
            if data is None:
                return None
            write_cache(cache_path, digest, self.model, data, self.effort)
        found = bool(data.get("found"))
        corner = data.get("corner") if found and photo.stamp is None else ""
        return StampAnswer(found=found, text=(data.get("text") or "").strip() if found else "",
                           date=normalize_date(data.get("date")) if found else None,
                           model=self.model, corner=corner if corner in CORNERS else "")

    def prepare_stamp(self, page: Page, photo: Photo, img_bgr: np.ndarray
                      ) -> tuple[list[dict], str]:
        """Content blocks for a stamp read, plus a hash of everything sent (the cache key)."""
        h = hashlib.sha256()
        h.update(f"{self.tag}|stamp{STAMP_PROMPT_VERSION}|".encode())
        h.update(json.dumps(STAMP_SCHEMA, sort_keys=True).encode())
        whole = _encode(downscale(warp_quad(img_bgr, photo.corners), PAGE_LONG_SIDE)[0])
        h.update(whole)
        content: list[dict] = [{"type": "text", "text": "The photo:"}, _image(whole)]
        st = photo.stamp
        if st is not None:
            zoom = _encode(stamp_zoom(img_bgr, st.corners))
            h.update(zoom)
            where = ("where the reviewer marked the stamp" if st.manual
                     else "where a detector found the stamp")
            content += [{"type": "text", "text": f"Close-up of {where}, "
                                                 "turned to reading direction:"}, _image(zoom)]
        else:
            # Shrunk to the page size, a small or faint stamp is only a few pixels: show the
            # places it can be at full resolution.
            content.append({"type": "text", "text": "No stamp was detected. Close-ups of the "
                            "four corners of the photo, where a camera stamp would be (the top "
                            "ones turned 180°, so a stamp there reads upright):"})
            for name, crop in stamp_corners(img_bgr, photo.corners):
                jpg = _encode(crop)
                h.update(jpg)
                content += [{"type": "text", "text": f"{name}:"}, _image(jpg)]
        # As printed too: the field order (day month 'year, 'year month day, ...) is the
        # camera's, and the same camera usually took the other photos of the page.
        others = sorted({(f'"{p.stamp.text}" = ' if p.stamp.text else "") + p.stamp.date
                         for p in page.photos
                         if p.id != photo.id and p.stamp and p.stamp.date})
        lines = []
        if st is not None and st.text:
            lines.append(f'An OCR read of the stamp: "{st.text}" (may be wrong).')
        if others:
            lines.append("Camera dates read on other photos of this album page: " + ", ".join(others))
        prompt = "\n".join(lines + ["Read the date stamp."])
        h.update(prompt.encode())
        content.append({"type": "text", "text": prompt})
        return content, h.hexdigest()

    def _call(self, page_id: str, content: list[dict], system: str = SYSTEM_PROMPT,
              schema: dict[str, Any] = SCHEMA) -> dict | None:
        a = self._anthropic
        # Server-side refusal fallback, where the model has one; the Batch API does not accept
        # it, so only here.
        extra = ({"betas": ["server-side-fallback-2026-07-01"], "fallbacks": "default"}
                 if self.model in FALLBACK_MODELS else {})
        try:
            resp = self.client.beta.messages.create(**self.params(content, system, schema), **extra)
        except (a.APIStatusError, a.APIConnectionError) as e:
            _warn(page_id, f"API error: {e}")
            return None
        return parse_message(page_id, resp)


@dataclass
class Request:
    page_id: str
    content: list[dict]
    digest: str  # sha256 of everything sent; cache key and Batch API custom_id


def parse_message(page_id: str, msg) -> dict | None:
    """The JSON answer from a Messages API response, or None (with a warning)."""
    # Also "schema_enforcement_failed" (Opus and Sonnet 5.6): an HTTP 200 whose JSON does not match the schema.
    if msg.stop_reason != "end_turn":
        details = getattr(msg, "stop_details", None)
        _warn(page_id, f"stopped with {msg.stop_reason}"
              + (f" ({details.category})" if details is not None else ""))
        return None
    text = next((b.text for b in msg.content if b.type == "text"), None)
    try:
        data = json.loads(text) if text else None
    except json.JSONDecodeError:
        _warn(page_id, "answer was not valid JSON")
        return None
    if isinstance(data, dict) and (usage := usage_of(msg)):
        data[USAGE_KEY] = usage
    return data


USAGE_KEY = "_usage"  # set by parse_message, moved out of the answer by write_cache


def usage_of(msg) -> dict | None:
    """Token counts of a response, stored in the cache so a project's cost can be measured."""
    u = getattr(msg, "usage", None)
    if u is None:
        return None
    keys = ("input_tokens", "output_tokens", "cache_creation_input_tokens",
            "cache_read_input_tokens")
    return {k: v for k in keys if isinstance(v := getattr(u, k, None), int)}


def write_cache(path: Path, digest: str, model: str, data: dict,
                effort: str | None = None) -> None:
    """Store an answer. Token usage that parse_message attached is kept beside it."""
    usage = data.pop(USAGE_KEY, None)
    entry: dict[str, Any] = {"hash": digest, "model": model}
    if effort is not None:
        entry["effort"] = effort
    if usage:
        entry["usage"] = usage
    entry["response"] = data
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(entry, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def _validate(page: Page, data: dict) -> list[TextAnswer]:
    text_ids = {t.id for t in page.texts}
    photo_ids = {p.id for p in page.photos}
    out: dict[int, TextAnswer] = {}
    for item in data.get("texts", []):
        tid = item.get("id")
        if tid not in text_ids or tid in out:
            continue
        is_caption = bool(item.get("is_caption"))
        pids = sorted({p for p in item.get("photo_ids", []) if p in photo_ids}) if is_caption else []
        out[tid] = TextAnswer(id=tid, is_caption=is_caption, photo_ids=pids,
                              transcription=(item.get("transcription") or "").strip(),
                              date=normalize_date(item.get("date")) if is_caption else None)
    return [out[t] for t in sorted(out)]


def _validate_issues(page: Page, data: dict) -> list[Issue]:
    photo_ids = {p.id for p in page.photos}
    out: list[Issue] = []
    for item in data.get("issues", []):
        kind = item.get("kind")
        if kind not in ISSUE_KINDS:
            continue
        pids = sorted({p for p in item.get("photo_ids", []) if p in photo_ids})
        out.append(Issue(kind=kind, note=(item.get("note") or "").strip(), photo_ids=pids))
    return out


def _validate_stamps(page: Page, data: dict) -> list[StampRead]:
    asked = {p.id for p in page.photos if p.stamp is not None}
    out: dict[int, StampRead] = {}
    for item in data.get("stamps", []):
        pid = item.get("photo_id")
        if pid not in asked or pid in out:
            continue
        found = bool(item.get("found"))
        out[pid] = StampRead(photo_id=pid, found=found,
                             text=(item.get("text") or "").strip() if found else "",
                             date=normalize_date(item.get("date")) if found else None)
    return [out[p] for p in sorted(out)]


def apply_stamps(page: Page, reads: list[StampRead], model: str) -> list[Issue]:
    """Check the OCR's stamp readings against Claude's. Returns an issue per disagreement and
    flags those photos for review.

    Claude reads stamps far more reliably than the OCR (glow, dotted segments, faint digits),
    so its date wins and the OCR's moves to `date_alts`. They agree if Claude reads the OCR's
    date, or, where the OCR gave no date, one of its near-tie readings. Where Claude sees no
    clear date, the OCR's date stays, flagged.

    A box marked in review that is not read yet has no OCR reading to check: it just takes
    Claude's reading.
    """
    photos = {p.id: p for p in page.photos}
    issues: list[Issue] = []
    for r in reads:
        ph = photos[r.photo_id]
        st = ph.stamp
        if st is None:
            continue
        if st.manual and st.date is None:
            if r.found:
                st.text = r.text or st.text
                if r.date is not None:
                    st.date, st.reader = r.date, f"llm:{model}"
            continue
        before = (st.text, st.date)
        if r.date is None and st.date is None:
            continue  # neither can read it: undated either way, nothing to check
        agree = r.date is not None and (r.date == st.date
                                        or (st.date is None and r.date in st.date_alts))
        if r.date is not None:
            alts = [d for d in [st.date, *st.date_alts] if d and d != r.date]
            st.date, st.date_alts = r.date, list(dict.fromkeys(alts))
            st.text = r.text or st.text
            st.reader = f"llm:{model}"
        if not agree:
            ph.needs_review = True
            ocr = f'"{before[0] or "?"}" = {before[1] or "no date"}'
            ai = f'"{r.text}" = {r.date or "no date"}' if r.found else "no stamp"
            issues.append(Issue(kind="stamp_mismatch", photo_ids=[ph.id],
                                note=f"P{ph.id} date stamp: OCR read {ocr}, Claude read {ai}"
                                     + (" (kept the OCR date)" if r.date is None else "")))
    return issues


def apply(page: Page, result: LlmResult, *, keep_links: bool = False) -> None:
    """Replace the heuristic links and fill in transcription/date for texts Claude answered.
    Record the reported issues and flag the photos they concern for review.

    With `keep_links`, links already on the page stay as they are (a person may have set
    them) and Claude's links are only used for texts that have none yet.
    """
    photos = {p.id: p for p in page.photos}
    for issue in result.issues:
        for pid in issue.photo_ids:
            photos[pid].needs_review = True
    stamp_issues = apply_stamps(page, result.stamps, result.model)
    page.issues = [i for i in page.issues if i.source != "llm"] + result.issues + stamp_issues
    answered = {a.id: a for a in result.texts}
    linked = {lk.text_id for lk in page.links} if keep_links else set()
    page.links = [lk for lk in page.links if lk.text_id in linked or lk.text_id not in answered]
    for t in page.texts:
        a = answered.get(t.id)
        if a is None:
            continue
        if t.id not in linked:
            page.links.extend(Link(text_id=t.id, photo_id=pid) for pid in a.photo_ids)
        t.transcription = a.transcription or None
        t.date = a.date
    page.links.sort(key=lambda lk: (lk.text_id, lk.photo_id))
    page.linker = f"llm:{result.model}"
    check_stamps_against_captions(page)


CAPTION_CHECK = "caption-check"  # source of the issues set by check_stamps_against_captions


def check_stamps_against_captions(page: Page) -> None:
    """Flag photos whose stamp date no linked caption date agrees with (at the caption's
    precision). Where a caption gives a date it nearly always matches the stamp, so a conflict
    is mostly a misread stamp (dotted digits: 9 read as 8) or a camera clock set wrong.
    The issues are recomputed each time."""
    issues = []
    for ph in page.photos:
        st = ph.stamp
        if st is None or not st.date:
            continue
        said = [t.date for t in page.linked_texts(ph.id) if t.date]
        if said and not any(st.date.startswith(d) for d in said):
            ph.needs_review = True
            issues.append(Issue(kind="stamp_mismatch", photo_ids=[ph.id], source=CAPTION_CHECK,
                                note=f"P{ph.id} date stamp {st.date} (read \"{st.text or '?'}\"), "
                                     f"but the caption says {', '.join(dict.fromkeys(said))}: "
                                     "check the stamp, or the camera clock was wrong"))
    page.issues = [i for i in page.issues if i.source != CAPTION_CHECK] + issues


def render_overview(page: Page, img_bgr: np.ndarray) -> np.ndarray:
    """Page with photo outlines + P<n> and text boxes + T<n>. No links, so Claude decides alone."""
    small, s = downscale(img_bgr, PAGE_LONG_SIDE)
    canvas = small.copy()
    font = cv2.FONT_HERSHEY_SIMPLEX

    def pt(p) -> tuple[int, int]:
        return round(p[0] * s), round(p[1] * s)

    for ph in page.photos:
        color = photo_color(ph.id)
        shape = np.array([pt(p) for p in (ph.outline or ph.corners)], np.int32)
        cv2.polylines(canvas, [shape], True, color, 4, cv2.LINE_AA)
        cx, cy = pt(ph.center())
        _tag(canvas, f"P{ph.id}", (cx, cy), color, (255, 255, 255), font, 1.1, centered=True)

    for t in page.texts:
        x0, y0, x1, y1 = t.bbox()
        cv2.rectangle(canvas, pt((x0, y0)), pt((x1, y1)), (0, 0, 0), 3, cv2.LINE_AA)
        _tag(canvas, f"T{t.id}", pt((x0, y0)), (0, 230, 255), (0, 0, 0), font, 0.7)
    return canvas


def _tag(canvas: np.ndarray, label: str, at: tuple[int, int], bg, fg, font: int, scale: float,
         centered: bool = False) -> None:
    (tw, th), base = cv2.getTextSize(label, font, scale, 2)
    x, y = at
    if centered:
        x, y = x - tw // 2, y + th // 2
    else:  # just above the box's top-left corner, kept inside the image
        y = max(th + 4, y - 4)
    x = int(np.clip(x, 2, canvas.shape[1] - tw - 4))
    cv2.rectangle(canvas, (x - 3, y - th - 4), (x + tw + 3, y + base + 2), bg, cv2.FILLED)
    cv2.putText(canvas, label, (x, y), font, scale, fg, 2, cv2.LINE_AA)


def text_crop(t, img_bgr: np.ndarray, photos=()) -> np.ndarray:
    """Text block crop for Claude: `text_crop_full`, downscaled."""
    small, _ = downscale(text_crop_full(t, img_bgr, photos), CROP_LONG_SIDE)
    return small


def text_crop_full(t, img_bgr: np.ndarray, photos=()) -> np.ndarray:
    """Full-resolution crop of a text block, white outside its paper outline and wherever
    a photo reaches into the margin around the box."""
    H, W = img_bgr.shape[:2]
    x, y, w, h = t.box
    m = max(8, round(0.04 * max(w, h)))
    x0, y0, x1, y1 = max(0, x - m), max(0, y - m), min(W, x + w + m), min(H, y + h + m)
    crop = img_bgr[y0:y1, x0:x1].copy()

    def local(poly) -> np.ndarray:
        return np.array([(round(px - x0), round(py - y0)) for px, py in poly], np.int32)

    if t.outline:
        mask = np.zeros(crop.shape[:2], np.uint8)
        cv2.fillPoly(mask, [local(t.outline)], 255)
        crop[mask == 0] = 255
    if photos:
        on_photo = np.zeros(crop.shape[:2], np.uint8)
        for ph in photos:
            cv2.fillPoly(on_photo, [local(ph.outline or ph.corners)], 255)
        on_photo[y - y0:y - y0 + h, x - x0:x - x0 + w] = 0  # the box itself stays as detected
        crop[on_photo > 0] = 255
    return crop


def quad_size(quad: list[Point]) -> tuple[int, int]:
    """Output (width, height) of `warp_quad` for a quad given as TL, TR, BR, BL."""
    q = np.array(quad, np.float32)
    w = int(round(max(np.linalg.norm(q[1] - q[0]), np.linalg.norm(q[2] - q[3]))))
    h = int(round(max(np.linalg.norm(q[3] - q[0]), np.linalg.norm(q[2] - q[1]))))
    return max(w, 1), max(h, 1)


def quad_transform(quad: list[Point]) -> tuple[np.ndarray, tuple[int, int]]:
    """Perspective matrix page -> `warp_quad` crop, and the crop's (width, height)."""
    w, h = quad_size(quad)
    dst = np.array([(0, 0), (w - 1, 0), (w - 1, h - 1), (0, h - 1)], np.float32)
    return cv2.getPerspectiveTransform(np.array(quad, np.float32), dst), (w, h)


def warp_quad(img_bgr: np.ndarray, quad: list[Point], flags: int = cv2.INTER_AREA) -> np.ndarray:
    """Perspective-corrected crop of a quad given as TL, TR, BR, BL."""
    M, (w, h) = quad_transform(quad)
    return cv2.warpPerspective(img_bgr, M, (w, h), flags=flags, borderMode=cv2.BORDER_REPLICATE)


def stamp_zoom(img_bgr: np.ndarray, corners: list[Point], grow_w: float = 1.6,
               grow_h: float = 2.4, min_h: int = 160) -> np.ndarray:
    """The stamp quad with some surroundings, upright and enlarged so the digits are legible."""
    q = np.array(corners, np.float32)
    c = q.mean(axis=0)
    u = ((q[1] - q[0]) + (q[2] - q[3])) / 2 * grow_w / 2  # half-width along the text
    v = ((q[3] - q[0]) + (q[2] - q[1])) / 2 * grow_h / 2  # half-height down the text
    big = [tuple(c - u - v), tuple(c + u - v), tuple(c + u + v), tuple(c - u + v)]
    crop = warp_quad(img_bgr, big)
    if crop.shape[0] < min_h:
        f = min_h / crop.shape[0]
        crop = cv2.resize(crop, None, fx=f, fy=f, interpolation=cv2.INTER_CUBIC)
    return crop


CORNER_W, CORNER_H = 0.45, 0.22  # corner close-ups: fraction of the photo's long / short side
CORNER_LONG_SIDE = 1000
CORNERS = ("bottom right", "top left", "bottom left", "top right")


def stamp_corners(img_bgr: np.ndarray, corners: list[Point]) -> list[tuple[str, np.ndarray]]:
    """Full-resolution crops of the four corners of a photo, along its long edges.

    In the camera's orientation the stamp runs along the bottom long edge, so with the photo
    turned to landscape it reads upright at the bottom, and upside down at the top (a print
    lying the other way round): the top crops are turned 180°."""
    out = []
    for name, quad in corner_quads(corners):
        crop = warp_quad(img_bgr, quad)
        label = name + (", turned" if name.startswith("top") else "")
        out.append((label, downscale(crop, CORNER_LONG_SIDE)[0]))
    return out


def corner_quads(corners: list[Point]) -> list[tuple[str, list[Point]]]:
    """The corner regions of `stamp_corners` (names as in `CORNERS`), each in the reading
    direction of a stamp there: usable as the corners of a `DateStamp`."""
    q = np.array(corners, np.float64)
    w = np.linalg.norm(q[1] - q[0]) + np.linalg.norm(q[2] - q[3])
    h = np.linalg.norm(q[3] - q[0]) + np.linalg.norm(q[2] - q[1])
    if h > w:
        q = q[[3, 0, 1, 2]]  # turn clockwise: the old bottom left becomes the top left

    def at(u: float, v: float) -> tuple[float, float]:
        top, bottom = q[0] + u * (q[1] - q[0]), q[3] + u * (q[2] - q[3])
        p = top + v * (bottom - top)
        return float(p[0]), float(p[1])

    out = []
    for name, u0, v0, flip in [("bottom right", 1 - CORNER_W, 1 - CORNER_H, False),
                               ("top left", 0.0, 0.0, True),
                               ("bottom left", 0.0, 1 - CORNER_H, False),
                               ("top right", 1 - CORNER_W, 0.0, True)]:
        u1, v1 = u0 + CORNER_W, v0 + CORNER_H
        quad = [at(u0, v0), at(u1, v0), at(u1, v1), at(u0, v1)]
        if flip:
            quad = quad[2:] + quad[:2]
        out.append((name, quad))
    return out


def apply_stamp_answer(photo: Photo, ans: StampAnswer) -> bool:
    """Put Claude's stamp reading on the photo. With a stamp box, it replaces the box's date
    (older dates move to `date_alts`); without one, a found stamp in a corner close-up becomes
    a stamp box over that corner. False if a found date had nowhere to go (no box and no corner):
    the caller decides (review sets `photo.date`)."""
    if not ans.found:
        return True
    reader = f"llm:{ans.model}"
    st = photo.stamp
    if st is not None:
        old = [d for d in [st.date, *st.date_alts] if d and d != ans.date]
        st.text = ans.text or st.text
        st.date = ans.date
        st.date_alts = list(dict.fromkeys(old))
        st.reader = reader
        return True
    quad = dict(corner_quads(photo.corners)).get(ans.corner)
    if quad is None:
        return False
    photo.stamp = DateStamp(corners=[(round(x, 1), round(y, 1)) for x, y in quad],
                            text=ans.text or None, date=ans.date, reader=reader)
    return True


def _encode(img: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    return buf.tobytes()


def _image(jpeg: bytes) -> dict:
    return {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                        "data": base64.standard_b64encode(jpeg).decode("ascii")}}


def read_cache(path: Path, digest: str) -> dict | None:
    try:
        d = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return d.get("response") if d.get("hash") == digest else None


def _warn(page_id: str, msg: str) -> None:
    print(f"  {page_id}: llm {msg}; keeping heuristic links", file=sys.stderr)
