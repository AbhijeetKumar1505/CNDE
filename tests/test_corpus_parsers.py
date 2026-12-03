"""Unit tests for the corpus parsers. Fixtures are tiny inline snippets in each source's layout
(public-domain text). Run: python -I tests/test_corpus_parsers.py -v"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.corpus import parsers as P                      # noqa: E402
from src.corpus.build import griffith_to_standard        # noqa: E402

GRETIL = """Ṛgveda-Saṃhitā
# Header
## Licence: CC BY-NC-SA
# Text

ṛgveda-saṁhitā

maṇḍala 1

agnim īḻe purohitaṁ yajñasya devam ṛtvijam |
hotāraṁ ratnadhātamam || RV_1,001.01

agniḥ pūrvebhir ṛṣibhir īḍyo nūtanair uta |
sa devām̐ eha vakṣati || RV_1,001.02
"""

GRIFFITH_PRE = """{{header
 | section  = Hymn 53
}}

<div class="verse"><pre>
     I WE will present fair praise unto the Mighty One,
     For he hath ne'er found wealth in those who seem to sleep.
2, Giver of horses, Indra, giver, thou, of kine,
     Man's helper from of old, not disappointing {{SIC|hape|hope}}.
3. Indra, most splendid, powerful, rich in mighty deeds,
     Gather therefrom, O Conqueror, and bring to us&nbsp;.
</pre></div>"""

GRIFFITH_BR = """{{header
 | section  = Hymn 90
}}

1. A THOUSAND heads hath Purusa, a thousand eyes, a thousand feet.<br />
{{gap}}On every side pervading earth he fills a space ten fingers wide.<br />
2. This Purusa is all that yet hath been and all that is to be;<br />
{{gap}}The Lord of Immortality which waxes greater still by food.<br />
"""

GRIFFITH_RENDERED = """<div><p>HYMN XXXII.</p><p>Indra.</p>
<p>I will declare the manly deeds of Indra.<br/>He slew the Dragon, then disclosed the waters.</p>
<p>2 He slew the Dragon<sup class="reference">[1]</sup> lying on the mountain.<br/>Like lowing kine.</p>
<p>1 The Dragon: Vritra.</p></div>"""

BESANT = """<p>SECOND DISCOURSE.</p>
<p>सञ्जय उवाच ।</p>
<p>तं तथा कृपयाऽऽविष्टमश्रुपूर्णाकुलेक्षणम् ।<br/>विषीदन्तमिदं वाक्यमुवाच मधुसूदनः ॥ १ ॥</p>
<p>Sanjaya said:</p>
<p>To him thus with pity overcome, Madhusûdana spake these words: (1)</p>
<p>श्रीभगवानुवाच ।</p>
<p>कुतस्त्वा कश्मलमिदं विषमे समुपस्थितम् ।<br/>अनार्यजुष्टमस्वर्ग्यमकीर्तिकरमर्जुन ॥ २ ॥</p>
<p>The Blessed Lord said:</p>
<p>Whence hath this dejection befallen thee<sup class="reference">[1]</sup></p>
<p>in this perilous strait, O Arjuna? (2</p>
<p>क्लैव्यं मा स्म गमः पार्थ नैतत्त्वय्युपपद्यते ।<br/>क्षुद्रं हृदयदौर्बल्यं त्यक्त्वोत्तिष्ट परन्तप ॥ ३ ॥</p>
<p>Yield not to impotence, O Partha! (4)</p>
<p>इति श्रीमद्भगवद्गीतासु द्वितीयोऽध्यायः ॥</p>
<p>Thus in the glorious Bhagavad-Gîtâ, the second discourse.</p>"""

MULLER = """{{header
 | title = The Dhammapada
}}
==Chapter I: The Twin-Verses==
{{verse|chapter=I|verse=1}} All that we are is the result of what we have thought: it is
founded on our thoughts.

{{verse|chapter=I|verse=2}} All that we are is the result of what we have thought.

58, 59. As on a heap of rubbish cast upon the highway the lily will
grow full of sweet perfume and delight.

==Chapter V: The Fool==
{{verse|chapter=V|verse=60}} Long is the night to him who is awake.
"""

HULTZSCH = """FIRST ROCK-EDICT: GIRNAR

1 (A) iy[am] dhamma-lipi Devanampriyena

TRANSLATION

(A) This rescript on morality has been caused to be written by king Devanam-
priya Friyadarfiin.

(B) Here 3 no living being must be killed and sacrificed.

(0) And no festival meeting 4 must be held,



3 Thus Senart and Buhler, EI, 2. 449.

e sarvatra Buhler.

4 THE INSCRIPTIONS OF ASOKA

meetings of that kind (D) For king Devanampriya PriyadarSin sees much evil in festival meetings.

SECOND ROCK-EDICT: GIRNAR

TRANSLATION

(A) Everywhere in the dominions of the Tona king.
"""


class TestGretil(unittest.TestCase):
    def test_parses_references_and_keeps_pada_marks(self):
        v = P.parse_gretil_rv(GRETIL)
        self.assertEqual(sorted(v), [(1, 1, 1), (1, 1, 2)])
        self.assertEqual(v[(1, 1, 1)], "agnim īḻe purohitaṁ yajñasya devam ṛtvijam | hotāraṁ ratnadhātamam ||")

    def test_duplicate_reference_raises(self):
        with self.assertRaises(ValueError):
            P.parse_gretil_rv(GRETIL + "\nx |\ny || RV_1,001.02\n")


class TestGriffith(unittest.TestCase):
    def test_layout_segmentation_and_ocr_numbers(self):
        r = P.parse_griffith_hymn(GRIFFITH_PRE)
        self.assertEqual([n for n, _ in r["verses"]], [1, 2, 3])          # 'I WE' and '2,' both read
        self.assertTrue(r["verses"][0][1].startswith("WE will present"))
        self.assertIn("not disappointing hope.", r["verses"][1][1])          # {{SIC}} keeps the correction
        self.assertTrue(r["verses"][2][1].endswith("bring to us ."))         # &nbsp; unescaped, normalised

    def test_br_and_gap_layout(self):
        r = P.parse_griffith_hymn(GRIFFITH_BR)
        self.assertEqual(len(r["verses"]), 2)
        self.assertTrue(r["verses"][0][1].endswith("ten fingers wide."))

    def test_rendered_page_drops_heading_markers_and_footnotes(self):
        r = P.parse_griffith_hymn("", GRIFFITH_RENDERED)
        self.assertEqual(len(r["verses"]), 2)                               # footnote '1 ...' not a verse
        self.assertEqual(r["verses"][1][1], "He slew the Dragon lying on the mountain. Like lowing kine.")

    def test_placeholder(self):
        r = P.parse_griffith_hymn('<pre>\n     (Originally only in the Appendix.--JBH.)\n</pre>')
        self.assertTrue(r["placeholder"])

    def test_alignment_methods(self):
        three = [(1, "a"), (2, "b"), (3, "c")]
        self.assertEqual(P.align_griffith(three, 3)[1], "index")
        self.assertEqual(P.align_griffith(three, 6), ([((1, 2), "a"), ((3, 4), "b"), ((5, 6), "c")], "paired"))
        gaps = [(1, "a"), (2, "b"), (5, "e")]
        self.assertEqual(P.align_griffith(gaps, 5), ([((1,), "a"), ((2,), "b"), ((5,), "e")], "printed"))
        self.assertEqual(P.align_griffith(three, 4)[1], "unaligned")

    def test_book8_valakhilya_renumbering(self):
        self.assertEqual([griffith_to_standard(8, h) for h in (48, 49, 92, 93, 103)], [48, 60, 103, 49, 59])
        self.assertEqual(griffith_to_standard(1, 49), 49)


class TestBesant(unittest.TestCase):
    def test_verses_speakers_and_number_checks(self):
        r = P.parse_besant_chapter(BESANT)
        self.assertEqual(sorted(r["sa"]), [1, 2, 3])
        self.assertEqual(sorted(r["en"]), [1, 2, 3])
        self.assertTrue(r["sa"][1].endswith("मधुसूदनः ॥"))
        self.assertEqual(r["en"][2], "Whence hath this dejection befallen thee in this perilous strait, O Arjuna?")
        self.assertEqual(r["speaker_en"], {1: "Sanjaya", 2: "The Blessed Lord"})
        self.assertEqual(r["speaker_sa"][2], "श्रीभगवानुवाच")
        self.assertEqual(r["number_mismatch"], [(3, 4)])                     # printed (4) for verse 3
        self.assertEqual(r["en"][3], "Yield not to impotence, O Partha!")    # colophon not appended


class TestMuller(unittest.TestCase):
    def test_templates_pairs_and_chapters(self):
        v = P.parse_muller_dhammapada(MULLER)
        self.assertEqual([(x["verse"], x["verse_end"]) for x in v], [(1, 1), (2, 2), (58, 59), (60, 60)])
        self.assertEqual(v[0]["chapter"], "Chapter I: The Twin-Verses")
        self.assertEqual(v[3]["chapter"], "Chapter V: The Fool")
        self.assertTrue(v[2]["text"].startswith("As on a heap of rubbish"))
        self.assertNotIn("Chapter V", v[2]["text"])


class TestHultzsch(unittest.TestCase):
    def setUp(self):
        self.dropped = []
        self.r = P.parse_hultzsch_edicts(HULTZSCH, {"GIRNAR": ("ROCK", None)}, debug=self.dropped)

    def test_sections_footnotes_and_page_continuation(self):
        first = self.r["edicts"][0]
        self.assertEqual([s for s, _ in first["sections"]], ["A", "B", "C", "D"])   # '(0)' read as C
        text = dict(first["sections"])
        self.assertEqual(text["A"], "This rescript on morality has been caused to be written by king "
                                    "Devanampriya Priyadarśin.")
        self.assertEqual(text["B"], "Here no living being must be killed and sacrificed.")
        self.assertEqual(text["C"], "And no festival meeting must be held, meetings of that kind")
        self.assertTrue(text["D"].startswith("For king Devanampriya Priyadarśin"))  # inline section split
        self.assertEqual(len(self.dropped), 2)                                      # both footnotes

    def test_second_edict_and_name_fix(self):
        second = self.r["edicts"][1]
        self.assertEqual(second["number"], 2)
        self.assertIn("Yona king", second["sections"][0][1])


if __name__ == "__main__":
    unittest.main()
