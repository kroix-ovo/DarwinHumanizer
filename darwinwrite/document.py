"""Source-range editing with fail-closed Markdown round trips."""
import hashlib
import re
from collections import Counter
from dataclasses import dataclass

from markdown_it import MarkdownIt

PARSER = MarkdownIt("commonmark").enable("table")
MAX_BYTES = 128 * 1024
MAX_WORDS = 2400
WORDS = re.compile(r"\b[^\W_]+(?:['’][^\W_]+)?\b")
NUMBER = re.compile(r"(?<!\w)[+−-]?\d+(?:[.,]\d+)*(?:\s*[%°])?")
MARKER = re.compile(r"⟦DW\d+P\d+⟧")
PREFIX = re.compile(r"(?: {0,3}>\s*)*(?: {0,3}(?:[-+*]|\d{1,9}[.)])[ \t]+)?")
PROTECTED = re.compile(
    r"(`+)[^\n]*?\1(?!`)|(?<!\\)\$\$[\s\S]*?\$\$|(?<!\\)\$(?:\\.|[^$\n])+\$"
    r"|\\\([\s\S]*?\\\)|\\\[[\s\S]*?\\\]"
    r"|!?\[[^\]\n]*\]\((?:[^()\n]|\([^()\n]*\))*\)"
    r"|!?\[[^\]\n]*\]\[[^\]\n]*\]|\[(?:\^|@)[^\]\n]+\]|\[\d+(?:\s*[,–-]\s*\d+)*\]"
    r"|<[^>\r\n]+>|(?:https?://|www\.)[^\s<>]+|\\[!-/:-@\[-`{-~]",
    re.IGNORECASE,
)
UNKNOWN_LINK = re.compile(r"!?\[[^\]\n]+\](?:\s*\(|\s*\[)?")
UNBALANCED = re.compile(r"(?<!\\)[`$]|\\[\[\]()]")


def digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def word_count(text):
    return len(WORDS.findall(text))


@dataclass(frozen=True)
class Region:
    id: str
    start: int
    end: int
    text: str
    masked: str
    protected: tuple[tuple[str, str], ...]
    nested: bool


def locked_lines(lines, references):
    """Lock non-prose extensions that CommonMark can otherwise treat as paragraphs."""
    locked = set(references)
    math_close = None
    opener = lines[0].lstrip("\ufeff").strip() if lines else ""
    closer = {"---", "..."} if opener == "---" else {"+++"}
    front = opener in {"---", "+++"} and any(line.strip() in closer for line in lines[1:])
    if front:
        locked.add(0)
    for index, line in enumerate(lines):
        if index == 0 and front:
            continue
        stripped = line.strip()
        if front:
            locked.add(index)
            if stripped in closer:
                front = False
        elif math_close:
            locked.add(index)
            if stripped.endswith(math_close):
                math_close = None
        elif stripped.startswith(("$$", r"\[")):
            locked.add(index)
            close = "$$" if stripped.startswith("$$") else r"\]"
            if not stripped[2:].rstrip().endswith(close):
                math_close = close
        elif stripped.startswith((":::", "{%", "{{", "|", "\\")):
            locked.add(index)
    return locked


class Document:
    def __init__(self, text):
        if len(text.encode("utf-8")) > MAX_BYTES:
            raise ValueError("The document exceeds 128 KiB.")
        if "\x00" in text or MARKER.search(text):
            raise ValueError("The document contains a reserved marker or null byte.")
        self.text = text
        self.newline = "\r\n" if "\r\n" in text else ("\r" if "\r" in text else "\n")
        lines = re.findall(r"[^\r\n]*(?:\r\n|\n|\r)|[^\r\n]+", text)
        offsets = [0]
        for line in lines:
            offsets.append(offsets[-1] + len(line))
        env = {}
        tokens = PARSER.parse(text.lstrip("\ufeff"), env)
        reference_lines = set()
        for value in env.get("references", {}).values():
            start, end = value.get("map", (0, 0))
            reference_lines.update(range(start, end))
        locks = locked_lines(lines, reference_lines)
        # Skip items containing unfamiliar inline constructs rather than re-rendering them.
        ranged = []
        for token in tokens:
            if token.type != "paragraph_open" or not token.map:
                continue
            start, stop = token.map
            if locks.intersection(range(start, stop)):
                continue
            nested = token.level != 0
            if nested and stop != start + 1:
                continue
            content = "".join(lines[start:stop]).rstrip("\r\n")
            prefix = PREFIX.match(content).group() if nested else ("\ufeff" if start == 0 and content.startswith("\ufeff") else "")
            start_offset = offsets[start] + len(prefix)
            end_offset = offsets[start] + len(content)
            prose = text[start_offset:end_offset]
            unprotected = PROTECTED.sub("", prose)
            if not WORDS.search(unprotected) or UNKNOWN_LINK.search(unprotected) or UNBALANCED.search(unprotected):
                continue
            if ranged and not nested and not ranged[-1][2]:
                previous_start, previous_end, _ = ranged[-1]
                gap = text[previous_end:start_offset]
                if gap and not gap.strip():
                    ranged[-1] = (previous_start, end_offset, False)
                    continue
            ranged.append((start_offset, end_offset, nested))
        self.regions = []
        for index, (start, end, nested) in enumerate(ranged, 1):
            original = text[start:end]
            spans = []

            def placeholder(match):
                marker = f"⟦DW{index}P{len(spans) + 1}⟧"
                spans.append((marker, match.group()))
                return marker

            masked = PROTECTED.sub(placeholder, original)
            self.regions.append(Region(f"p{index}", start, end, original, masked, tuple(spans), nested))
        self.words = sum(word_count(MARKER.sub("", region.masked)) for region in self.regions)

    def skeleton(self):
        cursor = 0
        structure = []
        for region in self.regions:
            structure.append((self.text[cursor:region.start], region.nested, tuple(value for _, value in region.protected)))
            cursor = region.end
        return structure, self.text[cursor:]

    def masked(self):
        return {region.id: region.masked for region in self.regions}

    def render(self, edits):
        """Apply a full keyed snapshot. Protected markers must keep their identity and order."""
        if set(edits) != {region.id for region in self.regions}:
            raise ValueError("Candidate must supply every editable block exactly once.")
        parts = []
        cursor = 0
        for region in self.regions:
            replacement = edits[region.id]
            if not isinstance(replacement, str) or not replacement.strip() or replacement != replacement.strip("\r\n"):
                raise ValueError(f"Invalid prose in {region.id}.")
            if region.nested and ("\n" in replacement or "\r" in replacement):
                raise ValueError(f"Nested paragraph {region.id} must remain on one line.")
            if MARKER.findall(replacement) != [marker for marker, _ in region.protected]:
                raise ValueError(f"Protected spans changed in {region.id}.")
            if replacement == region.masked:
                replacement = region.text
            else:
                replacement = re.sub(r"\r\n|\r|\n", lambda _: self.newline, replacement)
                for marker, value in region.protected:
                    replacement = replacement.replace(marker, value, 1)
            parts.extend((self.text[cursor:region.start], replacement))
            cursor = region.end
        parts.append(self.text[cursor:])
        rendered = "".join(parts)
        check = Document(rendered)
        if check.skeleton() != self.skeleton():
            raise ValueError("Candidate changed locked content or document structure.")
        for source, draft in zip(self.regions, check.regions, strict=True):
            before = Counter(NUMBER.findall(MARKER.sub("", source.masked)))
            after = Counter(NUMBER.findall(MARKER.sub("", draft.masked)))
            if before != after:
                raise ValueError(f"Number inventory changed in {source.id}.")
        return check


def validate_source(text):
    doc = Document(text)
    if not doc.words:
        raise ValueError("No editable prose was found.")
    if doc.words > MAX_WORDS:
        raise ValueError("The document exceeds 2,400 editable words.")
    return doc
