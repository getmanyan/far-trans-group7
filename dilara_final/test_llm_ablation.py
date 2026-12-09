#!/usr/bin/env python3
"""Unit tests for the LLM ablation mechanics (synthetic data, no model, no course files).

Run: python3 -m unittest dilara_final/test_llm_ablation.py -v
"""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import llm_ablation as la  # noqa: E402


class PrefixAndAssemblyTests(unittest.TestCase):
    def test_prefix_keeps_latest_buy_order(self):
        latest_buy = ['x', 'y', 'z', 'p']
        owned = {'z', 'y'}
        self.assertEqual(la.build_prefix(latest_buy, owned), ['y', 'z'])

    def test_prefix_skips_unowned(self):
        self.assertEqual(la.build_prefix(['a', 'b', 'c'], {'c'}), ['c'])

    def test_assemble_excludes_prefix_and_pads(self):
        prefix = ['p1', 'p2']
        ranked = ['p1', 'a', 'b', 'p2', 'c', 'd', 'e', 'f', 'g', 'h']
        result = la.assemble_top10(prefix, ranked)
        self.assertEqual(result, ['p1', 'p2', 'a', 'b', 'c', 'd', 'e', 'f', 'g', 'h'])
        self.assertEqual(len(result), 10)
        self.assertEqual(len(set(result)), 10)

    def test_assemble_respects_full_prefix(self):
        prefix = [f'p{i}' for i in range(10)]
        self.assertEqual(la.assemble_top10(prefix, ['a', 'b']), prefix)


class ScoringAndFusionTests(unittest.TestCase):
    def test_rank_indices_tie_breaks_by_isin(self):
        scores = np.array([0.0, 0.0, 0.0])
        isins = np.array(['C', 'A', 'B'])
        order = la.rank_indices(scores, isins)
        self.assertEqual(list(isins[order]), ['A', 'B', 'C'])

    def test_rank_indices_descending_score(self):
        scores = np.array([1.0, 3.0, 2.0])
        isins = np.array(['A', 'B', 'C'])
        order = la.rank_indices(scores, isins)
        self.assertEqual(list(isins[order]), ['B', 'C', 'A'])

    def test_rounding_to_twelve_decimals_creates_tie(self):
        scores = np.array([1.0000000000001, 1.0000000000002])
        isins = np.array(['B', 'A'])
        order = la.rank_indices(scores, isins)
        self.assertEqual(list(isins[order]), ['A', 'B'])

    def test_standardize_constant_is_zero(self):
        self.assertTrue(np.allclose(la.standardize([5.0, 5.0, 5.0]), 0.0))

    def test_zero_variance_text_falls_back_to_behaviour_order(self):
        knn = np.array([3.0, 1.0, 2.0])
        text = np.array([7.0, 7.0, 7.0])
        fused = la.fuse(knn, text)
        isins = np.array(['A', 'B', 'C'])
        self.assertEqual(list(isins[la.rank_indices(fused, isins)]),
                         list(isins[la.rank_indices(knn, isins)]))

    def test_control_independent_of_llm_treatment_depends(self):
        knn = np.array([0.0, 0.0, 0.0])
        original = np.array([1.0, 2.0, 3.0])
        llm_a = np.array([3.0, 2.0, 1.0])
        llm_b = np.array([1.0, 3.0, 2.0])
        isins = np.array(['A', 'B', 'C'])
        control_1 = la.rank_indices(la.fuse(knn, original), isins)
        control_2 = la.rank_indices(la.fuse(knn, original), isins)
        self.assertEqual(list(control_1), list(control_2))
        treat_a = la.rank_indices(la.fuse(knn, llm_a), isins)
        treat_b = la.rank_indices(la.fuse(knn, llm_b), isins)
        self.assertNotEqual(list(treat_a), list(treat_b))


class MetricTests(unittest.TestCase):
    def test_empty_truth_is_zero(self):
        self.assertEqual(la.ndcg_at_10(['A', 'B'], set()), 0.0)

    def test_first_relevant_is_one(self):
        self.assertEqual(la.ndcg_at_10(['A', 'B', 'C'], {'A'}), 1.0)

    def test_rank_penalty(self):
        self.assertLess(la.ndcg_at_10(['X', 'A'], {'A'}), la.ndcg_at_10(['A', 'X'], {'A'}))


class GuardAndReplayTests(unittest.TestCase):
    def test_official_cutoff_refused(self):
        with self.assertRaises(SystemExit):
            la.assert_development_window('2021-09-01', 60)
        with self.assertRaises(SystemExit):
            la.assert_development_window('2021-10-01', 30)
        with self.assertRaises(SystemExit):
            la.assert_development_window('2021-06-01', 90)

    def test_development_window_allowed(self):
        la.assert_development_window('2021-06-01', 30)

    def _write_log(self, records):
        handle = tempfile.NamedTemporaryFile('w', suffix='.jsonl', delete=False,
                                             encoding='utf-8')
        for record in records:
            handle.write(json.dumps(record) + '\n')
        handle.close()
        self.addCleanup(Path(handle.name).unlink)
        return Path(handle.name)

    def test_replay_returns_saved_text_and_rejects_missing(self):
        path = self._write_log([{
            'prompt': 'P', 'settings': {'model': 'm'}, 'max_new_tokens': 160,
            'response': {'text': 'saved paraphrase'},
        }])
        replay = la.Replay(path)
        self.assertEqual(replay.generate('P')['text'], 'saved paraphrase')
        with self.assertRaises(KeyError):
            replay.generate('Q')
        with self.assertRaises(ValueError):
            replay.generate('P', max_new_tokens=8)

    def test_replay_rejects_mixed_settings(self):
        path = self._write_log([
            {'prompt': 'P', 'settings': {'model': 'm'}, 'max_new_tokens': 160,
             'response': {'text': 'a'}},
            {'prompt': 'Q', 'settings': {'model': 'other'}, 'max_new_tokens': 160,
             'response': {'text': 'b'}},
        ])
        with self.assertRaises(ValueError):
            la.Replay(path)

    def test_replay_rejects_wrong_budget(self):
        path = self._write_log([
            {'prompt': 'P', 'settings': {'model': 'm'}, 'max_new_tokens': 64,
             'response': {'text': 'a'}},
        ])
        with self.assertRaises(ValueError):
            la.Replay(path)


if __name__ == '__main__':
    unittest.main()
