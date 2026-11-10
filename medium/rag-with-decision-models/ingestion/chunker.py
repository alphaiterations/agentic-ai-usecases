import re
from dataclasses import asdict, dataclass

from config.settings import MAX_CHUNK_CHARS, MIN_CHUNK_CHARS

# CUAD text often puts a whole numbered clause on one line, so the title group is unbounded and trimmed later.
_NUMBERED = re.compile(r"^\s*(?P<num>\d{1,2}(?:\.\d{1,2})*)\.?\s+(?P<title>[A-Z][^\n]*)$")
_ARTICLE = re.compile(r"^\s*(?P<num>(?:ARTICLE|Article|SECTION|Section)\s+[\dIVXLC]+)\.?\s*[:.\-–]?\s*(?P<title>[^\n]{0,120})$")
_CAPS = re.compile(r"^\s*(?P<title>[A-Z][A-Z0-9 ,&'\-/]{3,80})\s*$")


@dataclass
class Chunk:
    chunk_id: str
    contract_id: str
    section_number: str
    section_title: str
    char_start: int
    char_end: int
    text: str
    page: int | None = None

    def to_dict(self) -> dict:
        return asdict(self)

    @property
    def ref(self) -> str:
        label = " ".join(p for p in (self.section_number, self.section_title) if p) or "Untitled section"
        page = f", p.{self.page}" if self.page else ""
        return f"§ {label}{page}"


def _heading(line: str) -> tuple[str, str] | None:
    for pattern in (_ARTICLE, _NUMBERED):
        m = pattern.match(line)
        if m:
            return m.group("num").strip(), _short_title(m.group("title"))
    m = _CAPS.match(line)
    if m and len(m.group("title").split()) <= 8:
        return "", m.group("title").strip().title()
    return None


def _short_title(title: str) -> str:
    title = re.sub(r"\s+", " ", title.strip())
    first_sentence = re.split(r"(?<=[.:;])\s", title, maxsplit=1)[0]
    return first_sentence.rstrip(".:;")[:80]


def _sections(text: str) -> list[tuple[int, int, str, str]]:
    """Returns (start, end, section_number, section_title) spans covering the whole text."""
    starts: list[tuple[int, str, str]] = [(0, "", "Preamble")]
    offset = 0
    for line in text.splitlines(keepends=True):
        head = _heading(line.rstrip("\n"))
        if head and offset > 0:
            starts.append((offset, *head))
        offset += len(line)

    spans = []
    for i, (start, num, title) in enumerate(starts):
        end = starts[i + 1][0] if i + 1 < len(starts) else len(text)
        if text[start:end].strip():
            spans.append((start, end, num, title))

    merged: list[list] = []
    for span in spans:
        if merged and (merged[-1][1] - merged[-1][0]) < MIN_CHUNK_CHARS:
            merged[-1][1] = span[1]
            if not merged[-1][2] and span[2]:
                merged[-1][2], merged[-1][3] = span[2], span[3]
        else:
            merged.append(list(span))
    return [tuple(s) for s in merged]


def _paragraph_bounds(text: str, start: int, end: int) -> list[tuple[int, int]]:
    bounds, cursor = [], start
    for m in re.finditer(r"\n\s*\n|\n(?=\s*\(?[a-z0-9ivx]{1,4}[).]\s)", text[start:end]):
        cut = start + m.end()
        if cut > cursor:
            bounds.append((cursor, cut))
            cursor = cut
    if cursor < end:
        bounds.append((cursor, end))
    return bounds


def _hard_split(start: int, end: int) -> list[tuple[int, int]]:
    return [(s, min(s + MAX_CHUNK_CHARS, end)) for s in range(start, end, MAX_CHUNK_CHARS)]


def _split_section(text: str, start: int, end: int) -> list[tuple[int, int]]:
    if end - start <= MAX_CHUNK_CHARS:
        return [(start, end)]
    paragraphs = []
    for p_start, p_end in _paragraph_bounds(text, start, end):
        paragraphs.extend(_hard_split(p_start, p_end) if p_end - p_start > MAX_CHUNK_CHARS else [(p_start, p_end)])

    windows, i = [], 0
    while i < len(paragraphs):
        w_start, j = paragraphs[i][0], i
        while j + 1 < len(paragraphs) and paragraphs[j + 1][1] - w_start <= MAX_CHUNK_CHARS:
            j += 1
        windows.append((w_start, paragraphs[j][1]))
        if j + 1 >= len(paragraphs):
            break
        # One paragraph of overlap keeps clauses that straddle a window boundary retrievable from both sides.
        i = j if j > i and paragraphs[j][1] - paragraphs[j][0] < MAX_CHUNK_CHARS // 2 else j + 1
    return _absorb_small(windows)


def _absorb_small(windows: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Folds heading-only or trailing fragments into the neighbouring window."""
    out: list[tuple[int, int]] = []
    for w in windows:
        if out and (out[-1][1] - out[-1][0] < MIN_CHUNK_CHARS or w[1] - w[0] < MIN_CHUNK_CHARS):
            out[-1] = (out[-1][0], max(out[-1][1], w[1]))
        else:
            out.append(w)
    return out


def chunk_contract(contract_id: str, text: str) -> list[Chunk]:
    chunks: list[Chunk] = []
    for start, end, num, title in _sections(text):
        for c_start, c_end in _split_section(text, start, end):
            body = text[c_start:c_end]
            if not body.strip():
                continue
            chunks.append(
                Chunk(
                    chunk_id=f"chunk_{len(chunks) + 1:03d}",
                    contract_id=contract_id,
                    section_number=num,
                    section_title=title,
                    char_start=c_start,
                    char_end=c_end,
                    text=body.strip(),
                )
            )
    return chunks


def assign_pages(chunks: list[Chunk], page_texts: list[str]) -> None:
    from ingestion.loader import find_page

    last = None
    for chunk in chunks:
        chunk.page = find_page(chunk.text, page_texts) or last
        last = chunk.page
