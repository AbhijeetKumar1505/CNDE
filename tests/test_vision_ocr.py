"""Unit tests for src/ocr.py and src/vision.py (no models, no Tesseract). Run: python -I tests/test_vision_ocr.py -v"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.answer import check, citations                                     # noqa: E402
from src.llm import LLM                                                      # noqa: E402
from src.ocr import cer, cer_report, edit_distance, project, wikitext_to_page_text  # noqa: E402
from src.vision import (IMAGE_RULES, NO_PASSAGES, answer_image_question, build_image_messages,  # noqa: E402
                        gather_evidence, parse_observation, segments)

PAGE = """<noinclude><pagequality level="3" user="x" />{{RunningHeader|22|THE BHAGAVAD-GITA.|}}</noinclude>{{block center|{{larger block|{{lang block|sa|
{{c|सञ्जय उवाच ।}}

एवमुक्त्वा हृषीकेशं गुडाकेशः परन्तपः ॥ ९ ॥
}} }} }}

{{c|Sanjaya said:}}

Gudâkesha said to Govinda, "I will not fight!", became {{small-caps|Silent}}.<ref>A note.</ref> {{float right|{{larger|(9)}}}}
{{-}}
{{dhr}}<noinclude><references/></noinclude>"""


class TestGroundTruth(unittest.TestCase):
    def test_printed_order_and_templates(self):
        gt = wikitext_to_page_text(PAGE)
        self.assertTrue(gt.startswith("22 THE BHAGAVAD-GITA. सञ्जय उवाच ।"))
        self.assertIn('Sanjaya said: Gudâkesha said to Govinda, "I will not fight!", became Silent. (9)', gt)
        self.assertTrue(gt.endswith("A note."))                       # footnote moved to the foot
        self.assertNotIn("{{", gt)
        self.assertNotIn("pagequality", gt)


class TestMetrics(unittest.TestCase):
    def test_edit_distance_and_cer(self):
        self.assertEqual(edit_distance("kitten", "sitting"), 3)
        self.assertEqual(cer("abcd", "abxd"), 0.25)
        self.assertEqual(cer("a  b​ c", "a b c"), 0.0)          # whitespace and zero-width normalised

    def test_script_projection(self):
        mixed = "॥ ९ ॥ Gudâkesha (9) नमः"
        self.assertEqual(project(mixed, "deva"), "॥ ९ ॥ नमः")
        self.assertEqual(project(mixed, "latin"), "Gudâkesha 9")              # punctuation in neither script

    def test_report_separates_scripts_and_pools(self):
        r = cer_report("नमः Hello", "नम: Hello")                  # visarga read as a colon
        self.assertEqual((r["cer_latin"], r["edits_deva"], r["ref_deva"]), (0.0, 1, 3))
        self.assertEqual(r["edits_all"], 1)


class FakeProcessor:
    image_processor = object()


class FakeLLM:
    def __init__(self):
        self.calls = []

    messages = LLM.messages
    image_messages = LLM.image_messages
    multimodal = True
    info = {"model_id": "fake"}

    def generate(self, messages, max_new_tokens=600, thinking=False):
        has_image = any(part.get("type") == "image" for m in messages for part in m["content"]
                        if isinstance(m["content"], list) and isinstance(part, dict))
        self.calls.append("image" if has_image else "text")
        text = ("**TEXT:** कर्मण्येवाधिकारस्ते मा फलेषु कदाचन ॥ ४७ ॥\nThy business is with the action only\n"
                "**DESCRIPTION:** A printed book page with Devanagari verses and English.") if has_image else \
               ("Answer: The page shows BG 2.47 [S1][I].\nWhat the texts say:\n- Action, not its fruits [S1]\n"
                "Reasoning (unverified): None.\nConflicts: None.\nLimits: Only one verse matched.")
        return {"text": text, "thinking": "", "prompt_tokens": 2100, "new_tokens": 90, "seconds": 8.0,
                "tok_per_s": 11.0, "hit_max_tokens": False}


READING = """SECOND DISCOURSE. .35
thou above these three attributes, O Arjuna; be-
yond the pairs of opposites, ever steadfast in pu-
rity, * careless of possessions, full of the SELF. (45)
कर्मण्येवाधिकारस्ते मा फलेषु कदाचन ।
मा कर्मफलहेतुर्भूर्मा ते सन्धोऽस्त्वकर्मणि || ४७ ||
Thy business is with the action only, never
with its fruits; so let not the fruit of action
be thy motive, nor be thou to inaction attached.
(47)
* Sattva."""


def _hit(vid, en):
    return {"id": vid, "work": "Bhagavad Gita", "division": "Discourse 2", "flags": [],
            "source": {"en": "bg_besant"}, "text": {"en": en}}


class FakeSearcher:
    """Pieces of page text match by keyword with a high score; the question gets one passage."""
    def __init__(self, question_hits=True):
        self.queries, self.question_hits = [], question_hits

    def search(self, query, top_k=5, use_references=True):
        self.queries.append(query)
        if "कर्मण्येवाधिकारस्ते" in query or "Thy business" in query:
            return {"gated": False, "top_rerank_score": 0.97, "hits": [_hit("BG 2.47", "Thy business is...")]}
        if "Arjuna" in query:
            return {"gated": False, "top_rerank_score": 0.91, "hits": [_hit("BG 2.45", "The Vedas deal...")]}
        if use_references and self.question_hits:          # the question itself
            return {"gated": False, "top_rerank_score": 0.6, "hits": [_hit("BG 5.12", "The harmonised man...")]}
        return {"gated": True, "top_rerank_score": 0.03, "hits": [],
                "candidates": [_hit("RV 1.1.1", "I laud Agni")]}


class TestVision(unittest.TestCase):
    def test_parse_observation_variants(self):
        o = parse_observation("**TEXT:** line one\nline two\n**DESCRIPTION:** A stone slab.")
        self.assertEqual(o, {"text": "line one\nline two", "description": "A stone slab."})
        self.assertEqual(parse_observation("TEXT: none\nDESCRIPTION: A statue.")["text"], "")

    def test_image_label_counts(self):
        self.assertEqual(citations("seen [I] and read [S2]"), ["I", "S2"])
        c = check("Answer: It is BG 2.47 [S1][I].\nWhat the texts say:\n- x [S1]\nReasoning (unverified): None.\n"
                  "Conflicts: None.\nLimits: y.", 1)
        self.assertEqual((c["i_claims"], c["invalid_citations"], c["label_rate"]), (1, [], 1.0))

    def test_segments_follow_verses_and_scripts(self):
        pieces = segments(READING)
        self.assertEqual(len(pieces), 3)                                   # "* Sattva." is too short to search
        self.assertTrue(pieces[0].endswith("full of the SELF. (45)"))
        self.assertIn("beyond the pairs", pieces[0])                       # hyphenated line break rejoined
        self.assertTrue(pieces[1].startswith("कर्मण्येवाधिकारस्ते") and pieces[1].endswith("|| ४७ ||"))
        self.assertTrue(pieces[2].startswith("Thy business") and pieces[2].endswith("(47)"))

    def test_evidence_puts_image_matches_first_and_dedupes(self):
        searcher = FakeSearcher()
        ev = gather_evidence("What does the verse on action teach?", {"text": READING}, searcher, min_match=0.5)
        self.assertEqual([h["id"] for h in ev["hits"]], ["BG 2.45", "BG 2.47", "BG 5.12"])
        self.assertEqual([m["matched"] for m in ev["matches"]], [True, True, True])
        self.assertEqual(searcher.queries[-1], "What does the verse on action teach?")

    def test_weak_match_is_not_evidence(self):
        ev = gather_evidence("Q?", {"text": READING}, FakeSearcher(question_hits=False), min_match=0.95)
        self.assertEqual([h["id"] for h in ev["hits"]], ["BG 2.47"])        # 0.91 for BG 2.45 is below 0.95
        self.assertFalse(ev["matches"][0]["matched"])

    def test_prompt_lists_matches_by_passage_number(self):
        obs = {"text": READING, "description": "A page."}
        ev = gather_evidence("Q?", obs, FakeSearcher(), min_match=0.5)
        system, user = build_image_messages("Q?", obs, ev["hits"], ev["matches"])
        self.assertTrue(system.endswith(IMAGE_RULES))
        self.assertIn("Image observations [I]:\nText read from the image:\nSECOND DISCOURSE", user)
        self.assertIn('-> [S2] BG 2.47 (match score 0.97)', user)
        self.assertIn("Source passages:\n\n[S1] BG 2.45", user)

    def test_no_passages_says_so_instead_of_listing_none(self):
        system, user = build_image_messages("What is this?", {"text": "", "description": "A statue."}, [], [])
        self.assertIn(NO_PASSAGES, user)
        self.assertIn("(no readable text)", user)
        self.assertNotIn("[S1]", user)

    def test_pipeline_reads_once_then_answers_text_only(self):
        llm, searcher = FakeLLM(), FakeSearcher()
        r = answer_image_question(object(), "Which verse is this?", searcher, llm)
        self.assertEqual(llm.calls, ["image", "text"])
        self.assertIn("कर्मण्येवाधिकारस्ते", searcher.queries[0])         # Devanagari read off the page is searched
        self.assertEqual(r["evidence"][0], "BG 2.47")
        self.assertEqual(r["check"]["i_claims"], 1)
        self.assertFalse(r["gated"])


class TestImageMessages(unittest.TestCase):
    def test_image_part_precedes_text(self):
        llm = LLM(model=None, processor=FakeProcessor(), info={"model_id": "fake"})
        msgs = llm.image_messages("sys", "read this", image="IMG")
        self.assertEqual([p["type"] for p in msgs[1]["content"]], ["image", "text"])

    def test_text_only_model_refuses_images(self):
        class Tok:
            all_special_tokens = []
        with self.assertRaises(ValueError):
            LLM(model=None, processor=Tok(), info={"model_id": "text-only"}).image_messages("s", "u", "IMG")


if __name__ == "__main__":
    unittest.main()
