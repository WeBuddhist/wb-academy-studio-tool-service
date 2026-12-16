"""Matching the chanting to the author's prayer texts (course_from_recording/prayers.py)."""

import random
import time

from studio_tool_service.course_from_recording import prayers

DEDICATION = ("བྱང་ཆུབ་སེམས་མཆོག་རིན་པོ་ཆེ། །མ་སྐྱེས་པ་རྣམས་སྐྱེ་གྱུར་ཅིག །"
              "སྐྱེས་པ་ཉམས་པ་མེད་པ་ཡང་། །གོང་ནས་གོང་དུ་འཕེལ་བར་ཤོག །")
REFUGE = ("སངས་རྒྱས་ཆོས་དང་ཚོགས་ཀྱི་མཆོག་རྣམས་ལ། །བྱང་ཆུབ་བར་དུ་བདག་ནི་སྐྱབས་སུ་མཆི། །"
          "བདག་གིས་སྦྱིན་སོགས་བགྱིས་པའི་བསོད་ནམས་ཀྱིས། །འགྲོ་ལ་ཕན་ཕྱིར་སངས་རྒྱས་འགྲུབ་པར་ཤོག །")
TEXTS = [{"name": "Dedication", "text": DEDICATION}, {"name": "Refuge", "text": REFUGE}]
POOL = ["ཀ", "ཁ", "ག", "ང", "ཅ", "ཆ", "ཇ", "ཉ", "ཏ", "ཐ", "ད", "ན", "པ", "ཕ", "བ", "མ", "ཙ", "ཚ", "ཛ", "ཝ", "ཞ", "ཟ",
        "འ", "ཡ", "ར", "ལ", "ཤ", "ས", "ཧ", "ཨ"]


def chanting(*texts, speaker="chanting"):
    return [{"start": float(n), "end": float(n + 1), "speaker": speaker, "text": text, "warnings": ["empty result"]}
            for n, text in enumerate(texts)]


def test_lines_chanted_as_written_get_the_prayer_with_its_punctuation():
    lines = chanting("བྱང་ཆུབ་སེམས་མཆོག་རིན་པོ་ཆེ།", "མ་སྐྱེས་པ་རྣམས་སྐྱེ་གྱུར་ཅིག")

    prayers.match(lines, TEXTS)

    assert [line["prayer"] for line in lines] == [
        {"name": "Dedication", "text": "བྱང་ཆུབ་སེམས་མཆོག་རིན་པོ་ཆེ། །", "score": 1.0, "weak": False,
         "verse_end": False},
        {"name": "Dedication", "text": "མ་སྐྱེས་པ་རྣམས་སྐྱེ་གྱུར་ཅིག །", "score": 1.0, "weak": False,
         "verse_end": False},
    ]
    assert [line["warnings"] for line in lines] == [[], []]  # Monlam's own warnings give way to the match


def test_a_line_that_ends_a_verse_of_the_prayer_says_so():
    # The prayer written one verse per line: the break after a verse isn't part of the text, so it is marked.
    verses = DEDICATION.replace("ཅིག །", "ཅིག །\n")
    lines = chanting("བྱང་ཆུབ་སེམས་མཆོག་རིན་པོ་ཆེ།", "མ་སྐྱེས་པ་རྣམས་སྐྱེ་གྱུར་ཅིག", "སྐྱེས་པ་ཉམས་པ་མེད་པ་ཡང་",
                     "གོང་ནས་གོང་དུ་འཕེལ་བར་ཤོག")

    prayers.match(lines, [{"name": "Dedication", "text": verses}])

    assert [line["prayer"]["verse_end"] for line in lines] == [False, True, False, True]
    assert lines[1]["prayer"]["text"] == "མ་སྐྱེས་པ་རྣམས་སྐྱེ་གྱུར་ཅིག །"


def test_a_mantra_chanted_several_times_in_one_line_is_matched_once():
    mantra = "ཨོཾ་མ་ཎི་པདྨེ་ཧཱུྃ།"
    for times in (3, 5):
        lines = chanting("་".join([mantra.rstrip("།")] * times))

        prayers.match(lines, [{"name": "Mani", "text": f"སྤྱན་རས་གཟིགས་ལ་ཕྱག་འཚལ་ལོ། {mantra}"}])

        assert lines[0]["prayer"]["text"] == mantra
        assert lines[0]["prayer"]["score"] == 1.0 and not lines[0]["prayer"]["weak"]


def test_the_stretches_of_a_prayer_in_a_line_are_shown_once_in_the_order_chanted():
    # A stretch chanted again is left out; one carrying on from the one before is joined to it.
    assert prayers.prayer_stretches([(5, 9), (5, 9), (10, 14), (6, 8), (30, 33)]) == [(5, 14), (30, 33)]


def test_a_line_heard_with_mistakes_still_gets_the_prayer_as_written():
    # Two of seven syllables misheard, one a letter off.
    lines = chanting("སངས་རྒྱས་ཆོ་དང་ཚོགས་ཀྱི་མཆོད་རྣམ་ལ")

    prayers.match(lines, TEXTS)

    assert lines[0]["prayer"]["name"] == "Refuge"
    assert lines[0]["prayer"]["text"] == "སངས་རྒྱས་ཆོས་དང་ཚོགས་ཀྱི་མཆོག་རྣམས་ལ། །"
    assert not lines[0]["prayer"]["weak"]


def test_one_line_may_end_one_prayer_and_the_next_line_start_another():
    lines = chanting("གོང་ནས་གོང་དུ་འཕེལ་བར་ཤོག", "སངས་རྒྱས་ཆོས་དང་ཚོགས་ཀྱི་མཆོག་རྣམས་ལ",
                     "བྱང་ཆུབ་བར་དུ་བདག་ནི་སྐྱབས་སུ་མཆི")

    prayers.match(lines, TEXTS)

    assert [line["prayer"]["name"] for line in lines] == ["Dedication", "Refuge", "Refuge"]
    assert lines[0]["prayer"]["text"] == "གོང་ནས་གོང་དུ་འཕེལ་བར་ཤོག །"


def test_a_verse_chanted_twice_is_found_both_times():
    verse = "བྱང་ཆུབ་སེམས་མཆོག་རིན་པོ་ཆེ། མ་སྐྱེས་པ་རྣམས་སྐྱེ་གྱུར་ཅིག"
    lines = chanting(verse, verse)

    prayers.match(lines, TEXTS)

    assert lines[0]["prayer"] == lines[1]["prayer"]
    assert lines[1]["prayer"]["text"] == "བྱང་ཆུབ་སེམས་མཆོག་རིན་པོ་ཆེ། །མ་སྐྱེས་པ་རྣམས་སྐྱེ་གྱུར་ཅིག །"


def test_a_mantra_chanted_again_and_again_is_found_each_time():
    mantra = "ཨོཾ་མ་ཎི་པདྨེ་ཧཱུྃ།"
    lines = chanting(*([mantra] * 30))

    prayers.match(lines, [{"name": "Mani", "text": f"སྤྱན་རས་གཟིགས་ལ་ཕྱག་འཚལ་ལོ། {mantra}"}])

    assert all(line["prayer"]["text"] == mantra for line in lines)


def test_a_poor_match_is_weak_and_no_match_is_said():
    # About half the syllables right: shown to the author to check, not to learners.
    weak = "བྱང་ཆུབ་ཀ་ཁ་རིན་ག་ཆེ་ང་སྐྱེས་ཅ་རྣམས་ཆ་གྱུར་ཇ"
    lines = chanting(weak, "ཀ་ཁ་ག་ང་ཅ་ཆ་ཇ་ཉ་ཏ་ཐ", "")

    prayers.match(lines, TEXTS)

    assert lines[0]["prayer"]["weak"] and prayers.WEAK <= lines[0]["prayer"]["score"] < prayers.GOOD
    assert lines[0]["warnings"] == [prayers.WEAK_WARNING]
    for line in lines[1:]:
        assert "prayer" not in line and line["warnings"] == [prayers.NO_MATCH_WARNING]


def test_only_chanting_lines_are_matched():
    lines = chanting("བྱང་ཆུབ་སེམས་མཆོག་རིན་པོ་ཆེ།", speaker="teacher")
    prayers.match(lines, TEXTS)
    assert "prayer" not in lines[0] and lines[0]["warnings"] == ["empty result"]


def test_no_prayer_texts_with_tibetan_means_no_match():
    lines = chanting("བྱང་ཆུབ་སེམས་མཆོག་རིན་པོ་ཆེ།")
    prayers.match(lines, [{"name": "English", "text": "May all beings be happy"}])
    assert lines[0]["warnings"] == [prayers.NO_MATCH_WARNING]


def test_a_long_prayer_is_still_quick_to_match():
    rng = random.Random(1)
    syllables = [rng.choice(POOL) + rng.choice(POOL) + rng.choice(["", "ས", "ན", "ག"]) for _ in range(50000)]
    heard = [s if rng.random() < 0.7 else rng.choice(POOL) for s in syllables[30000:30120]]
    lines = chanting(*("་".join(heard[n:n + 12]) for n in range(0, 120, 12)))

    started = time.monotonic()
    prayers.match(lines, [{"name": "Long", "text": "་".join(syllables)}])

    assert time.monotonic() - started < 5
    assert all(line["prayer"]["name"] == "Long" for line in lines)
    first_words = lines[0]["prayer"]["text"].split("་")[:2]
    assert first_words == syllables[30000:30002]
