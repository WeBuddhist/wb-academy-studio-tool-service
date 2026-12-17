"""
Matching the chanting Monlam wrote down to the prayer texts the author uploaded, so the transcript (and the course)
can show each prayer as written rather than as heard.

    match(lines, prayer_texts) -> None: adds "prayer" to the chanting lines it can place, and sets their warnings

Speech-to-text gets chanting only roughly right (it is sung, fast, often many voices), but a prayer is a fixed text:
being close is enough to find which prayer was chanted and where in it, and then the prayer's own words are used.

How, for the chanting lines in order, a few lines at a time (a "chunk" of about CHUNK syllables):

    1. Split the heard text and each prayer into syllables (on tsheg, shad and spaces). For a prayer, keep where
       each syllable is in its text, so a piece of it can be cut out with its own punctuation.
    2. Find where in each prayer the chunk may be: every run of 3 heard syllables found in the prayer votes for an
       offset (prayer position minus heard position); the best offsets give short windows of the prayer.
    3. Align the chunk to each window (local alignment, syllable by syllable: the same syllable +2, one letter
       different +1, anything else or a syllable missing on one side -1). The best prayer and window win.
    4. What is left of the chunk on either side (at least MIN_PART syllables) is aligned again, up to ROUNDS times:
       a chunk may hold the end of one prayer and the start of the next, a verse chanted twice, or a mantra
       chanted many times.
    5. Each line takes the prayer whose alignments cover most of its syllables (all of them: a mantra chanted
       three times in one line is three alignments). Its heard syllables lead, along those alignments, to
       stretches of the prayer: cut from the prayer's text, a stretch chanted again shown once, they are the
       line's "prayer"."text"; its "verse_end" says whether the text ends a line of the prayer (the text itself
       is trimmed).

score = syllables matched (the same or one letter different) / heard syllables, for the line's alignments to its
prayer, times how much of the line they cover. From GOOD the match is shown to learners; from WEAK to GOOD it is
shown to the author to check; below WEAK the line has no prayer.
"""

import re
import unicodedata
from typing import Dict, List, Optional, Tuple

GOOD = 0.6
WEAK = 0.35
CHUNK = 120  # heard syllables aligned at once; keeps each alignment small
MIN_PART = 3  # a leftover part of a chunk shorter than this isn't aligned again (a match needs three syllables)
ROUNDS = 40  # alignments per chunk at most: enough for a short mantra chanted again and again
MIN_SCORE = 6  # an alignment scoring less (about three syllables matched) is no match
CANDIDATES = 3  # windows tried per prayer
GRAM = 3

MATCH, CLOSE, MISS = 2, 1, -1

WEAK_WARNING = "prayer: weak match"
NO_MATCH_WARNING = "prayer: no match"

TIBETAN = re.compile(r"[ༀ-࿿]")
SYLLABLE = re.compile(r"[^་-༔\s]+")  # anything between tsheg, shad (and the like) and spaces
PUNCTUATION = re.compile(r"[་-༔ \t]*")  # what follows a syllable on its line: tsheg, shad, spaces


def normal(syllable: str) -> str:
    return unicodedata.normalize("NFC", syllable)


def syllables(text: str) -> List[str]:
    """The Tibetan syllables of ``text``."""
    return [normal(m.group()) for m in SYLLABLE.finditer(text or "") if TIBETAN.search(m.group())]


def syllable_spans(text: str) -> List[Tuple[str, int, int]]:
    """The Tibetan syllables of ``text`` with where each is in it: [(syllable, start, end)]."""
    return [(normal(m.group()), m.start(), m.end()) for m in SYLLABLE.finditer(text) if TIBETAN.search(m.group())]


def close(a: str, b: str) -> bool:
    """One letter different (changed, added or left out), for syllables of three letters or more."""
    if min(len(a), len(b)) < 3 or abs(len(a) - len(b)) > 1:
        return False
    if len(a) == len(b):
        return sum(x != y for x, y in zip(a, b)) == 1
    short, long = (a, b) if len(a) < len(b) else (b, a)
    for index in range(len(long)):
        if long[:index] + long[index + 1:] == short:
            return True
    return False


class Prayer:
    def __init__(self, name: str, text: str):
        self.name = name
        self.text = text
        self.spans = syllable_spans(text)
        self.syllables = [span[0] for span in self.spans]
        self.index: Dict[tuple, List[int]] = {}
        for position in range(len(self.syllables) - GRAM + 1):
            self.index.setdefault(tuple(self.syllables[position:position + GRAM]), []).append(position)

    def windows(self, heard: List[str]) -> List[Tuple[int, int]]:
        """Up to CANDIDATES stretches of the prayer [start, end) the heard syllables may be in, best first."""
        votes: Dict[int, int] = {}
        bin_size = max(4, len(heard) // 4)
        for position in range(len(heard) - GRAM + 1):
            for found in self.index.get(tuple(heard[position:position + GRAM]), ()):
                offset = (found - position) // bin_size
                votes[offset] = votes.get(offset, 0) + 1
        if not votes and len(self.syllables) <= 4 * len(heard) + 40:
            return [(0, len(self.syllables))]  # a short prayer: all of it
        margin = len(heard) // 2 + 10
        best = sorted(votes, key=lambda offset: -votes[offset])[:CANDIDATES]
        return [
            (max(0, offset * bin_size - margin), min(len(self.syllables), offset * bin_size + len(heard) + margin))
            for offset in best
        ]

    def cut(self, first: int, last: int) -> str:
        """The prayer's text from syllable ``first`` to ``last``, with the punctuation after the last one."""
        start, end = self.spans[first][1], self.spans[last][2]
        end += len(PUNCTUATION.match(self.text, end).group())
        return self.text[start:end].strip()

    def ends_verse(self, last: int) -> bool:
        """Whether syllable ``last`` ends a line of the prayer: a line break or the end of the text follows."""
        end = self.spans[last][2]
        end += len(PUNCTUATION.match(self.text, end).group())
        return end >= len(self.text) or self.text[end] in "\r\n"


class Alignment:
    """Heard syllables [heard_start, heard_end) aligned to a prayer: ``pairs`` heard index -> prayer index."""

    def __init__(self, prayer: Prayer, score: int, pairs: Dict[int, int], matched: int):
        self.prayer = prayer
        self.score = score
        self.pairs = pairs
        self.heard_start = min(pairs)
        self.heard_end = max(pairs) + 1
        self.quality = matched / (self.heard_end - self.heard_start)


def align(heard: List[str], prayer: Prayer, start: int, end: int, offset: int) -> Optional[Alignment]:
    """
    Local alignment (Smith-Waterman) of ``heard`` to the prayer's syllables [start, end). ``offset``: where
    ``heard`` starts in the chunk, so the pairs are chunk indices.
    """
    window = prayer.syllables[start:end]
    rows, cols = len(heard), len(window)
    if not rows or not cols:
        return None
    previous = [0] * (cols + 1)
    moves = []  # per row: 0 stop, 1 diagonal, 2 up (a heard syllable not in the prayer), 3 left (one not heard)
    best, best_at = 0, (0, 0)
    for row in range(1, rows + 1):
        current = [0] * (cols + 1)
        move_row = bytearray(cols + 1)
        syllable = heard[row - 1]
        for col in range(1, cols + 1):
            other = window[col - 1]
            gain = MATCH if syllable == other else CLOSE if close(syllable, other) else MISS
            diagonal = previous[col - 1] + gain
            up = previous[col] + MISS
            left = current[col - 1] + MISS
            value, move = diagonal, 1
            if up > value:
                value, move = up, 2
            if left > value:
                value, move = left, 3
            if value <= 0:
                value, move = 0, 0
            current[col] = value
            move_row[col] = move
            if value > best:
                best, best_at = value, (row, col)
        moves.append(move_row)
        previous = current
    if best < MIN_SCORE:
        return None

    pairs, matched = {}, 0
    row, col = best_at
    while row and col:
        move = moves[row - 1][col]
        if move == 0:
            break
        if move == 1:
            pairs[offset + row - 1] = start + col - 1
            if heard[row - 1] == window[col - 1] or close(heard[row - 1], window[col - 1]):
                matched += 1
            row, col = row - 1, col - 1
        elif move == 2:
            row -= 1
        else:
            col -= 1
    return Alignment(prayer, best, pairs, matched) if pairs else None


def best_alignment(heard: List[str], prayers: List[Prayer], offset: int) -> Optional[Alignment]:
    best = None
    for prayer in prayers:
        for start, end in prayer.windows(heard):
            found = align(heard, prayer, start, end, offset)
            if found and (best is None or found.score > best.score):
                best = found
    return best


def align_chunk(heard: List[str], prayers: List[Prayer]) -> List[Alignment]:
    """Every alignment found in the chunk's heard syllables: the best one, then again in what is left."""
    found, parts = [], [(0, len(heard))]
    while parts and len(found) < ROUNDS:
        start, end = parts.pop(0)
        if end - start < MIN_PART and found:
            continue
        alignment = best_alignment(heard[start:end], prayers, start)
        if alignment is None:
            continue
        found.append(alignment)
        parts += [(start, alignment.heard_start), (alignment.heard_end, end)]
    return found


def chunks(lines: List[dict]) -> List[List[Tuple[dict, List[str]]]]:
    """The chanting lines in order, a few at a time: [[(line, its heard syllables)]], each about CHUNK syllables."""
    found, current, size = [], [], 0
    for line in lines:
        if line.get("speaker") != "chanting":
            continue
        heard = syllables(line.get("text") or "")
        if current and size + len(heard) > CHUNK:
            found.append(current)
            current, size = [], 0
        current.append((line, heard))
        size += len(heard)
    if current:
        found.append(current)
    return found


def place_line(heard_range: range, alignments: List[Alignment]) -> Optional[dict]:
    """
    The line's prayer: the one whose alignments cover most of its heard syllables (``heard_range``, chunk
    indices). Every alignment to that prayer in the line counts: a mantra chanted three times in one line is
    three alignments, and the line gets the mantra once.
    """
    if not heard_range:
        return None
    found: Dict[int, dict] = {}  # per prayer: its alignments' heard syllables in the line, and their quality
    for alignment in alignments:
        inside = [index for index in heard_range if index in alignment.pairs]
        if inside:
            entry = found.setdefault(id(alignment.prayer), {"prayer": alignment.prayer, "covered": 0, "matched": 0.0,
                                                            "stretches": []})
            entry["covered"] += len(inside)
            entry["matched"] += alignment.quality * len(inside)
            positions = [alignment.pairs[index] for index in inside]
            entry["stretches"].append((inside[0], min(positions), max(positions)))
    if not found:
        return None
    best = max(found.values(), key=lambda entry: entry["covered"])
    score = round(best["matched"] / len(heard_range), 2)
    if score < WEAK:
        return None
    prayer = best["prayer"]
    stretches = prayer_stretches([(first, last) for _, first, last in sorted(best["stretches"])])
    text = ""
    for number, (first, last) in enumerate(stretches):
        if number:
            text += "\n" if prayer.ends_verse(stretches[number - 1][1]) else " "
        text += prayer.cut(first, last)
    return {
        "name": prayer.name,
        "text": text,
        # The text ends a verse: the course puts the next line's text on a line of its own.
        "verse_end": prayer.ends_verse(stretches[-1][1]),
        "score": score,
        "weak": score < GOOD,
    }


def prayer_stretches(stretches: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
    """
    The stretches of a prayer chanted in a line, in the order chanted ([(first, last)] syllables), as few as can
    show them: one chanted again (a mantra, a verse repeated) is left out, and one that carries on from the
    one before is joined to it.
    """
    shown: List[Tuple[int, int]] = []
    for first, last in stretches:
        if any(seen_first <= first and last <= seen_last for seen_first, seen_last in shown):
            continue
        if shown and shown[-1][0] <= first <= shown[-1][1] + 1:
            shown[-1] = (shown[-1][0], max(last, shown[-1][1]))
        else:
            shown.append((first, last))
    return shown


def match(lines: List[dict], prayer_texts: List[dict]) -> None:
    """Add "prayer" to each chanting line matched to one of ``prayer_texts`` ([{name, text}]) and set its warnings."""
    prayers = [Prayer(item["name"], item["text"]) for item in prayer_texts if syllables(item.get("text") or "")]
    for chunk in chunks(lines):
        heard = [syllable for _, line_syllables in chunk for syllable in line_syllables]
        alignments = align_chunk(heard, prayers) if prayers and heard else []
        position = 0
        for line, line_syllables in chunk:
            prayer = place_line(range(position, position + len(line_syllables)), alignments)
            position += len(line_syllables)
            line.pop("prayer", None)
            if prayer:
                line["prayer"] = prayer
                line["warnings"] = [WEAK_WARNING] if prayer["weak"] else []
            else:
                line["warnings"] = [NO_MATCH_WARNING]
