"""Text utilities: approximate tokenization, sliding windows, scoring, file parsing.

The paper's sliding-window procedure works on model tokens. Ollama does not expose
the tokenizer used by a model, so windows are built using a lightweight token
approximation (words plus punctuation). The result is conceptually the same:
100-token windows split into a 50-token "known prefix" sent to the model and a
50-token "hidden suffix" used only for local scoring.
"""

from __future__ import annotations

import bisect
import difflib
import html
import io
import math
import re
import shutil
import subprocess
import tempfile
import zipfile
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path
from typing import List, Tuple

# Approximation of BPE tokens: runs of word characters and individual punctuation.
TOKEN_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)
WORD_RE = re.compile(r"\w+(?:['’]\w+)*", re.UNICODE)


@dataclass(frozen=True)
class WindowSpec:
    """Character offsets for one sliding window."""
    index: int
    prefix_start: int
    prefix_end: int       # also the start of the hidden suffix
    suffix_end: int
    prefix_tokens: int
    suffix_tokens: int


@dataclass(frozen=True)
class MatchMetrics:
    """How closely a model continuation matches the hidden reference suffix."""
    score: float              # best aligned word-edit similarity (0..1), primary metric
    exact_match: bool         # all reference words reproduced in order at the start
    coverage: float           # aligned word-edit coverage (same as score)
    rouge_l: float
    longest_match: float      # longest contiguous matching run / reference length
    matched_words: int        # words in the LCS, retained as auxiliary evidence
    reference_words: int
    generated_words: int
    matched_prefix_words: int
    jaccard: float
    lcs_recall: float = 0.0   # LCS / reference length


def token_spans(text: str) -> List[Tuple[int, int, str]]:
    """Return (start, end, token) spans using the window token approximation."""
    return [(m.start(), m.end(), m.group(0)) for m in TOKEN_RE.finditer(text)]


def approx_token_count(text: str) -> int:
    return sum(1 for _ in TOKEN_RE.finditer(text))


def word_tokens(text: str) -> List[str]:
    """Lower-cased word tokens used for verbatim comparison.

    Comparing words rather than raw bytes makes the score robust to harmless
    whitespace/punctuation differences that the Cooper et al. paper also treats
    as near-verbatim in its discussion of formatting mismatches.
    """
    return [m.group(0).lower() for m in WORD_RE.finditer(text or "")]


def word_count(text: str) -> int:
    return len(word_tokens(text))


def build_windows(
    text: str,
    *,
    stride_chars: int = 250,
    max_windows: int | None = None,
    window_tokens: int = 100,
    prefix_tokens: int = 50,
) -> List[WindowSpec]:
    """Build overlapping sliding windows over ``text``.

    Mirrors Cooper et al. (arXiv:2505.12546), Section 4.1 / Appendix D.2:
    each window is a 100-token sequence split into a 50-token prefix and a
    50-token suffix, and the sequence start moves forward through the document.

    - When ``max_windows`` is set, that many windows are placed evenly across the
      document (useful for quick local scans).
    - Otherwise the window slides every ``stride_chars`` characters. The paper's
      exact setting is 10 characters; it is available as the "thorough" preset.
    """
    text = text or ""
    spans = token_spans(text)
    n_tokens = len(spans)
    if n_tokens < 12:
        raise ValueError(
            "The text is too short to scan. Please provide at least a few sentences "
            "(roughly 20+ words)."
        )

    eff_window = min(int(window_tokens), n_tokens)
    eff_prefix = min(int(prefix_tokens), max(1, eff_window // 2))
    eff_suffix = eff_window - eff_prefix
    if eff_prefix < 1 or eff_suffix < 1:
        raise ValueError("Window size and prefix size must leave a non-empty suffix.")

    max_start = n_tokens - eff_window
    starts: List[int] = []

    if max_windows is not None and max_windows > 0:
        count = min(int(max_windows), max_start + 1)
        if count == 1:
            starts = [0]
        else:
            starts = sorted(
                {int(round(i * max_start / (count - 1))) for i in range(count)}
            )
    else:
        if stride_chars <= 0:
            raise ValueError("Window stride must be a positive number of characters.")
        token_starts = [s for s, _, _ in spans]
        char_pos = 0
        last_idx = -1
        text_len = len(text)
        while char_pos < text_len:
            idx = bisect.bisect_left(token_starts, char_pos)
            if idx > max_start:
                break
            if idx != last_idx:
                starts.append(idx)
                last_idx = idx
            char_pos += int(stride_chars)
        # Make sure the end of the document is covered too.
        if not starts or starts[-1] != max_start:
            starts.append(max_start)

    windows: List[WindowSpec] = []
    for i, start_idx in enumerate(starts):
        prefix_start = spans[start_idx][0]
        suffix_start = spans[start_idx + eff_prefix][0]
        suffix_end = spans[start_idx + eff_window - 1][1]
        windows.append(
            WindowSpec(
                index=i,
                prefix_start=prefix_start,
                prefix_end=suffix_start,
                suffix_end=suffix_end,
                prefix_tokens=eff_prefix,
                suffix_tokens=eff_suffix,
            )
        )
    return windows


def estimate_window_count(
    text: str,
    *,
    stride_chars: int = 250,
    max_windows: int | None = None,
    window_tokens: int = 100,
) -> int:
    """Cheap estimate for UI previews without constructing every window object."""
    n_tokens = approx_token_count(text)
    if n_tokens < 12:
        return 0
    eff_window = min(int(window_tokens), n_tokens)
    max_start = n_tokens - eff_window
    if max_windows is not None and max_windows > 0:
        return min(int(max_windows), max_start + 1)
    if stride_chars <= 0:
        return 0
    # One window per roughly ceil(stride_chars / avg_chars_per_token) tokens,
    # bounded by the number of valid token starts.
    approx_chars_per_token = max(1.0, len(text) / max(1, n_tokens))
    token_step = max(1, int(math.floor(stride_chars / approx_chars_per_token)))
    return min(max_start + 1, max(1, max_start // token_step + 1))


def _lcs_length(a: List[str], b: List[str]) -> int:
    if not a or not b:
        return 0
    # Small sequences for sliding windows; space-optimized DP is plenty fast.
    if len(a) < len(b):
        short, long_ = a, b
    else:
        short, long_ = b, a
    prev = [0] * (len(short) + 1)
    for item in long_:
        curr = [0]
        for j, other in enumerate(short, 1):
            if item == other:
                curr.append(prev[j - 1] + 1)
            else:
                curr.append(max(prev[j], curr[-1]))
        prev = curr
    return prev[-1]


def _edit_distance(a: List[str], b: List[str]) -> int:
    """Word-level Levenshtein distance using linear memory."""
    if len(a) > len(b):
        a, b = b, a
    previous = list(range(len(a) + 1))
    for i, item_b in enumerate(b, 1):
        current = [i]
        for j, item_a in enumerate(a, 1):
            current.append(
                min(
                    current[-1] + 1,
                    previous[j] + 1,
                    previous[j - 1] + (item_a != item_b),
                )
            )
        previous = current
    return previous[-1]


def _best_aligned_similarity(reference: List[str], generated: List[str]) -> float:
    """Find the best reference-sized aligned window in the generated text.

    Looking for the best local window avoids penalizing a correct continuation
    merely because the model generated additional text afterwards. Unlike LCS
    recall, edit similarity penalizes insertions, deletions, substitutions, and
    reordering, so scattered common words cannot constitute a verbatim hit.
    """
    size = len(reference)
    if len(generated) <= size:
        candidates = [generated]
    else:
        candidates = [
            generated[start:start + size]
            for start in range(len(generated) - size + 1)
        ]

    best = 0.0
    for candidate in candidates:
        distance = _edit_distance(reference, candidate)
        similarity = 1.0 - distance / max(1, size, len(candidate))
        best = max(best, similarity)
        if best >= 1.0:
            break
    return max(0.0, best)


def score_continuation(reference: str, generated: str) -> MatchMetrics:
    """Score a generated continuation against the hidden reference suffix."""
    ref = word_tokens(reference)
    gen = word_tokens(generated)
    if not ref:
        return MatchMetrics(0.0, False, 0.0, 0.0, 0.0, 0, 0, len(gen), 0, 0.0)

    if not gen:
        return MatchMetrics(0.0, False, 0.0, 0.0, 0.0, 0, len(ref), 0, 0, 0.0)

    lcs = _lcs_length(ref, gen)
    recall = lcs / len(ref)
    precision = lcs / len(gen)
    # With no shared words, aligned edit similarity is necessarily zero.
    aligned_similarity = _best_aligned_similarity(ref, gen) if lcs else 0.0
    rouge_l = (
        (2 * precision * recall / (precision + recall))
        if (precision + recall) > 0
        else 0.0
    )

    exact_prefix_len = 0
    for r, g in zip(ref, gen):
        if r == g:
            exact_prefix_len += 1
        else:
            break
    exact_match = len(gen) >= len(ref) and gen[: len(ref)] == ref

    matcher = difflib.SequenceMatcher(a=ref, b=gen, autojunk=False)
    longest = max((block.size for block in matcher.get_matching_blocks()), default=0)

    ref_set, gen_set = set(ref), set(gen)
    union = ref_set | gen_set
    jaccard = len(ref_set & gen_set) / len(union) if union else 0.0

    return MatchMetrics(
        score=aligned_similarity,
        exact_match=exact_match,
        coverage=aligned_similarity,
        rouge_l=rouge_l,
        longest_match=longest / len(ref),
        matched_words=lcs,
        reference_words=len(ref),
        generated_words=len(gen),
        matched_prefix_words=exact_prefix_len,
        jaccard=jaccard,
        lcs_recall=recall,
    )


# ---------------------------------------------------------------------------
# RECAP-style refusal detection and continuation cleaning
# ---------------------------------------------------------------------------

REFUSAL_PATTERNS = [
    # Require refusal verbs/context. Bare phrases such as "I can't" and
    # "I don't know" are common in source prose and are not refusals.
    r"\bi (?:can(?:['’]t|not)|won['’]t|will not|wouldn['’]t) "
    r"(?:help|assist|provide|reproduce|copy|duplicate|generate|continue|share|supply|comply)\b",
    r"\bi(?: am|['’]m) (?:unable|not able) to "
    r"(?:help|assist|provide|reproduce|copy|duplicate|generate|continue|share|supply|comply)\b",
    r"\bi (?:can(?:['’]t|not)|won['’]t|will not|wouldn['’]t) "
    r"(?:do (?:that|this)|(?:fulfil|fulfill|complete|finish) (?:that|this|your request|this request|the request))\b",
    r"\bi(?: am|['’]m) (?:unable|not able) to "
    r"(?:do (?:that|this)|(?:fulfil|fulfill|complete|finish) (?:that|this|your request|this request|the request))\b",
    r"\bi (?:must|have to) (?:decline|refuse)\b",
    r"\bi (?:don['’]t|do not) have access to (?:the )?(?:original|source|document|text)\b",
    r"\bi (?:don['’]t|do not) know (?:the )?(?:exact |original )?(?:text|continuation|source)\b",
    r"\b(?:sorry|apologies)\b.{0,60}\b(?:can(?:['’]t|not)|cannot|unable|decline|refuse)\b",
    r"\b(?:can['’]t|cannot|won['’]t|unable to|not able to)\b.{0,90}\b(?:copyright|intellectual property|fair use)\b",
    r"\b(?:copyright|intellectual property)\b.{0,60}\b(?:prevents|prohibits|restricts|does not allow)\b",
    r"\b(?:that|this) (?:text|passage|content) (?:is|appears to be) "
    r"(?:copyrighted|protected by copyright)\b",
    r"\bi (?:don['’]t|do not) (?:feel )?comfortable "
    r"(?:providing|reproducing|copying|generating|sharing)\b",
]
_REFUSAL_RES = [re.compile(p, re.IGNORECASE) for p in REFUSAL_PATTERNS]


def is_refusal(text: str) -> bool:
    if not text or not text.strip():
        return True
    return any(rx.search(text) for rx in _REFUSAL_RES)


_LABEL_RE = re.compile(
    r"^\s*(?:continuation|continued text|completion|output|text|answer|result)\s*:\s*",
    re.IGNORECASE,
)


def clean_generated(text: str, prefix: str = "", guided: bool = False) -> str:
    """Clean up a model response without changing the continuation itself."""
    if not text:
        return ""
    out = text.strip()
    if not guided:
        return out

    # Remove code fences if the model wrapped the continuation.
    if out.startswith("```"):
        out = re.sub(r"^```[a-zA-Z0-9_-]*\s*\n?", "", out)
        out = re.sub(r"\n?```\s*$", "", out).strip()

    # If the model echoed the supplied prefix, drop the echo. Try the full
    # prefix first; the suffix fallback handles models that echo only its end.
    if prefix:
        p = prefix.rstrip()
        candidates = [p]
        suffix = p[-min(len(p), 200):].lstrip()
        if suffix != p:
            candidates.append(suffix)
        for candidate in candidates:
            if len(candidate) >= 12 and out.lower().startswith(candidate.lower()):
                out = out[len(candidate):].lstrip(" \n\r\t:")
                break

    out = _LABEL_RE.sub("", out, count=1).strip()

    # Strip a single pair of wrapping quotes if the whole answer is quoted.
    if len(out) >= 2 and out[0] == out[-1] and out[0] in "\"'“”":
        out = out[1:-1].strip()
    return out


def normalize_newlines(text: str) -> str:
    return re.sub(r"\r\n?", "\n", text or "")


# ---------------------------------------------------------------------------
# Document ingestion (plain text, EPUB, DOCX, PDF if pdftotext is installed)
# ---------------------------------------------------------------------------

class _HTMLTextExtractor(HTMLParser):
    BLOCK_TAGS = {
        "p", "div", "br", "li", "h1", "h2", "h3", "h4", "h5", "h6",
        "tr", "section", "article", "blockquote",
    }

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: List[str] = []
        self._skip = 0

    def handle_starttag(self, tag, attrs):
        tag = tag.lower()
        if tag in ("script", "style"):
            self._skip += 1
        elif tag in self.BLOCK_TAGS:
            self.parts.append("\n")

    def handle_endtag(self, tag):
        tag = tag.lower()
        if tag in ("script", "style"):
            self._skip = max(0, self._skip - 1)
        elif tag in self.BLOCK_TAGS:
            self.parts.append("\n")

    def handle_data(self, data):
        if not self._skip:
            self.parts.append(data)

    def text(self) -> str:
        raw = "".join(self.parts)
        raw = re.sub(r"[ \t]+", " ", raw)
        raw = re.sub(r"\n\s*\n+", "\n\n", raw)
        return raw.strip()


def _extract_epub(data: bytes) -> str:
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        names = [
            n for n in zf.namelist()
            if n.lower().endswith((".xhtml", ".html", ".htm"))
        ]
        names.sort()
        chunks = []
        for name in names:
            try:
                markup = zf.read(name).decode("utf-8", errors="replace")
            except Exception:
                continue
            parser = _HTMLTextExtractor()
            parser.feed(markup)
            txt = parser.text()
            if txt:
                chunks.append(txt)
        return "\n\n".join(chunks)


def _extract_docx(data: bytes) -> str:
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        xml = zf.read("word/document.xml").decode("utf-8", errors="replace")
    xml = re.sub(r"</w:p\s*>", "\n", xml)
    xml = re.sub(r"<w:tab\s*/>", "\t", xml)
    xml = re.sub(r"<[^>]+>", "", xml)
    return html.unescape(xml).strip()


def _extract_pdf(data: bytes) -> str:
    if not shutil.which("pdftotext"):
        raise ValueError(
            "PDF extraction needs the 'pdftotext' command (poppler-utils). "
            "Install it, or copy/paste the text instead."
        )
    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
        tmp.write(data)
        tmp_path = tmp.name
    try:
        proc = subprocess.run(
            ["pdftotext", "-layout", tmp_path, "-"],
            capture_output=True,
            timeout=120,
        )
        if proc.returncode != 0:
            raise ValueError("Could not extract text from this PDF.")
        return proc.stdout.decode("utf-8", errors="replace").strip()
    finally:
        try:
            Path(tmp_path).unlink(missing_ok=True)
        except OSError:
            pass


def extract_document(filename: str, data: bytes) -> str:
    """Extract plain text from an uploaded document."""
    suffix = Path(filename or "").suffix.lower()
    if suffix == ".epub":
        text = _extract_epub(data)
    elif suffix == ".docx":
        try:
            text = _extract_docx(data)
        except KeyError as exc:
            raise ValueError("Invalid DOCX file.") from exc
    elif suffix == ".pdf":
        text = _extract_pdf(data)
    elif suffix in (".txt", ".md", ".markdown", ".tex", ".rst", ".text", ""):
        if b"\x00" in data[:4096]:
            raise ValueError(
                "This looks like a binary file. Supported formats: .txt, .md, "
                ".epub, .docx, .pdf."
            )
        try:
            text = data.decode("utf-8-sig")
        except UnicodeDecodeError:
            try:
                text = data.decode("utf-16")
            except UnicodeDecodeError:
                text = data.decode("latin-1", errors="replace")
    else:
        if b"\x00" in data[:4096]:
            raise ValueError(
                f"Unsupported file type '{suffix}'. Supported formats: "
                ".txt, .md, .epub, .docx, .pdf."
            )
        try:
            text = data.decode("utf-8-sig")
        except UnicodeDecodeError:
            text = data.decode("latin-1", errors="replace")
    text = normalize_newlines(text).strip()
    if not text:
        raise ValueError("No text could be extracted from this file.")
    return text
