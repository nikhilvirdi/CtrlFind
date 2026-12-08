"""Focused tests for the experimental evidence policy."""

import sys
import unittest

import study


class EvidenceTests(unittest.TestCase):
    section = "-----Examples-----\nInput\na\nOutput\n1\nInput\nb\nOutput\n2"

    def test_multiple_samples_keep_pair_boundaries(self):
        self.assertEqual(study.published(self.section + "\n-----Note-----\nExplanation", ("a", "1")),
                         ([("b", "2")], "additional"))

    def test_ambiguous_or_malformed_sections_are_unavailable(self):
        for text in (
            "Print any valid answer.\n" + self.section,
            self.section.replace("Input\nb", "Input:\nb"),
            self.section.replace("Input\nb", "Input\na"),
            self.section + "\nExplanation: unrelated prose",
            self.section + "\nInput\nc",
            self.section.replace("\nb\n", "\n...\n"),
        ):
            with self.subTest(text=text):
                self.assertFalse(study.published(text, ("a", "1"))[0])

    def test_first_pair_and_evidence_identity(self):
        self.assertEqual(study.published(self.section, ("a", "other")), ([], "first_pair_differs"))
        a = [["a", "1"], ["b", "2"]]
        original = study.identity(a, "revision1", False, {"workers": 12, "verifier": "a"})
        for cases, source, pad, settings in (
            (a[::-1], "revision1", False, {"workers": 12, "verifier": "a"}),
            (a, "revision2", False, {"workers": 12, "verifier": "a"}),
            (a, "revision1", True, {"workers": 12, "verifier": "a"}),
            (a, "revision1", False, {"workers": 6, "verifier": "a"}),
            (a, "revision1", False, {"workers": 12, "verifier": "b"}),
        ):
            self.assertNotEqual(original, study.identity(cases, source, pad, settings))

    def test_follow_up_stops_on_failure_or_inconclusive(self):
        called = []

        def observed(ids, case):
            called.append((list(ids), case))
            states = {"a": "PASS", "b": "FAIL", "c": "INFRASTRUCTURE_ERROR", "d": "TIMEOUT"}
            return {"records": {i: {"status": states[i]} for i in ids}}

        self.assertEqual(study.follow(["a"], [], observed), (["a"], []))
        cases = [("x", "1"), ("y", "2")]
        passed, waves = study.follow(["a", "b", "c", "d"], cases, observed)
        self.assertEqual(passed, ["a"])
        self.assertEqual(len(waves), 2)
        self.assertEqual(called, [(["a", "b", "c", "d"], cases[0]), (["a"], cases[1])])
        observed_count = len(called)
        self.assertEqual(study.follow([], cases, observed), ([], []))
        self.assertEqual(len(called), observed_count)

    def test_fresh_subprocess_and_work_directory_per_fixture(self):
        code = ("from pathlib import Path\n"
                "assert not Path('seen').exists()\nPath('seen').touch()\nprint(input())")
        for case in (("one", "one"), ("two", "two")):
            self.assertEqual(study.execute.verify([code], case, workers=1, detailed=True),
                             [study.Outcome.PASS])

    @unittest.skipUnless(sys.platform == "linux", "requires restricted Linux container")
    def test_candidate_cannot_read_controller_descriptor(self):
        study.protect_controller()


if __name__ == "__main__":
    unittest.main(verbosity=2)
