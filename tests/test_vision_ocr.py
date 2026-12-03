"""Unit tests for src/ocr.py and src/vision.py (no models, no Tesseract). Run: python -I tests/test_vision_ocr.py -v"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.answer import check, citations                                     # noqa: E402
from src.llm import LLM                                                      # noqa: E402
from src.ocr import cer, cer_report, edit_distance, project, wikitext_to_page_text  # noqa: E402
from src.vision import (IMAGE_RULES, answer_image_question, build_image_messages,  # noqa: E402
                        parse_observation, retrieval_query)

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


class FakeSearcher:
    def __init__(self):
        self.queries = []

    def search(self, query, top_k=5):
        self.queries.append(query)
        hit = {"id": "BG 2.47", "work": "Bhagavad Gita", "division": "Discourse 2", "flags": [],
               "source": {"en": "bg_besant"}, "text": {"en": "Thy business is with the action only."}}
        return {"gated": False, "top_rerank_score": 0.95, "hits": [hit]}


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

    def test_prompt_has_observation_block_and_rule(self):
        system, user = build_image_messages("What is this?", {"text": "नमः", "description": "A page."}, [])
        self.assertTrue(system.endswith(IMAGE_RULES))
        self.assertIn("Image observations [I]:\nText read from the image:\nनमः", user)
        self.assertIn("(no passage in the corpus matched)", user)

    def test_pipeline_reads_once_then_answers_text_only(self):
        llm, searcher = FakeLLM(), FakeSearcher()
        r = answer_image_question(object(), "Which verse is this?", searcher, llm)
        self.assertEqual(llm.calls, ["image", "text"])
        self.assertIn("कर्मण्येवाधिकारस्ते", searcher.queries[0])         # Devanagari read off the page is searched
        self.assertTrue(searcher.queries[0].startswith("Which verse is this?"))
        self.assertEqual(r["evidence"], ["BG 2.47"])
        self.assertEqual(r["check"]["i_claims"], 1)

    def test_retrieval_query_is_capped(self):
        self.assertEqual(len(retrieval_query("Q?", {"text": "x" * 5000}, max_chars=100)), 3 + 100)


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
