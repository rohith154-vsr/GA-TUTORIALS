"""
Unit Tests for Tutorial 07 Empty Retrieval and Robustness Handling
------------------------------------------------------------------
Covers:
1. Empty retrieval for an in-domain query (RR = 0.0, Precision = 0.0, Recall = 0.0, safe response).
2. Empty retrieval for an OOD query (counted as correctly rejected, no crash).
3. Direct call to generate_answer() with an empty chunk list (safe message, no hallucinated citations).
4. Existing normal retrieval behaviour remains unchanged.
Uses mocking so tests do not require downloading live Hugging Face embedding models.
"""

import os
import sys
import unittest
from unittest.mock import patch, MagicMock
import numpy as np

# Add parent directory to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from evaluation import RAGEvaluator, CORPUS_CHUNKS


def _mock_encode(inputs, **kwargs):
    """Mocks SentenceTransformer.encode for both single strings and lists of strings."""
    if isinstance(inputs, str):
        vec = np.zeros(384, dtype="float32")
        vec[0] = 1.0
        return vec
    elif isinstance(inputs, list):
        vecs = np.zeros((len(inputs), 384), dtype="float32")
        vecs[:, 0] = 1.0
        return vecs
    return np.zeros((1, 384), dtype="float32")


class TestEmptyRetrieval(unittest.TestCase):

    def setUp(self):
        # Setup mock encoder so SentenceTransformer is not loaded from Hugging Face
        self.mock_encoder = MagicMock()
        self.mock_encoder.get_embedding_dimension.return_value = 384
        self.mock_encoder.encode.side_effect = _mock_encode

        self.dataset_file = os.path.join(
            os.path.dirname(__file__), "..", "sample_dataset", "rag_eval_dataset.json"
        )

    def _create_evaluator(self):
        with patch("evaluation.SentenceTransformer", return_value=self.mock_encoder):
            evaluator = RAGEvaluator(self.dataset_file)
            evaluator.encoder = self.mock_encoder
            return evaluator

    def test_empty_retrieval_in_domain_query(self):
        """1. Empty retrieval for an in-domain query should yield RR=0, Precision=0, Recall=0 without crashing."""
        evaluator = self._create_evaluator()
        # Mock retrieve to return empty list
        evaluator.retrieve = MagicMock(return_value=[])
        # Inject single in-domain benchmark query
        evaluator.eval_data = [{
            "id": "TEST_IN_DOMAIN_EMPTY",
            "question": "What is the sliding window chunk overlap?",
            "ground_truth_answer": "It preserves boundary context.",
            "ground_truth_chunk_id": 1,
            "is_in_domain": True
        }]

        df, metrics = evaluator.evaluate_all(k=4)

        self.assertEqual(len(df), 1)
        self.assertEqual(metrics["in_domain_count"], 1)
        self.assertEqual(metrics["mrr"], 0.0)
        self.assertEqual(metrics["in_domain_recall_k"], 0.0)
        self.assertEqual(metrics["in_domain_precision_k"], 0.0)
        self.assertEqual(df.iloc[0]["Top Sim"], 0.0)
        self.assertEqual(df.iloc[0]["Precision@4"], 0.0)
        self.assertEqual(df.iloc[0]["Recall@4"], 0.0)
        self.assertEqual(df.iloc[0]["Reciprocal Rank"], 0.0)
        self.assertEqual(df.iloc[0]["Top Chunk"], "None (Empty)")

    def test_empty_retrieval_ood_query(self):
        """2. Empty retrieval for an OOD query should count as correctly rejected without crashing."""
        evaluator = self._create_evaluator()
        # Mock retrieve to return empty list
        evaluator.retrieve = MagicMock(return_value=[])
        # Inject single out-of-domain query
        evaluator.eval_data = [{
            "id": "TEST_OOD_EMPTY",
            "question": "What is the capital of Mars?",
            "ground_truth_answer": "No information.",
            "ground_truth_chunk_id": None,
            "is_in_domain": False
        }]

        df, metrics = evaluator.evaluate_all(k=4, ood_threshold=0.40)

        self.assertEqual(len(df), 1)
        self.assertEqual(metrics["ood_count"], 1)
        self.assertEqual(metrics["ood_rejection_accuracy"], 100.0)
        self.assertEqual(metrics["ood_false_acceptance_rate"], 0.0)
        self.assertEqual(df.iloc[0]["Top Sim"], 0.0)
        self.assertEqual(df.iloc[0]["Reciprocal Rank"], "N/A (OOD)")
        self.assertEqual(df.iloc[0]["Top Chunk"], "None (Empty)")

    def test_direct_call_generate_answer_empty_chunks(self):
        """3. Direct call to generate_answer() with an empty chunk list safely returns fallback."""
        evaluator = self._create_evaluator()
        
        # Test in-domain with empty chunks
        ans_in_domain = evaluator.generate_answer(
            query="Explain self-attention mechanism.",
            top_chunks=[],
            is_in_domain=True
        )
        self.assertEqual(ans_in_domain, "I could not find the answer in the uploaded document.")
        self.assertNotIn("[Page", ans_in_domain)

        # Test OOD with empty chunks
        ans_ood = evaluator.generate_answer(
            query="What is quantum gravity?",
            top_chunks=[],
            is_in_domain=False
        )
        self.assertEqual(ans_ood, "I could not find the answer in the uploaded document.")
        self.assertNotIn("[Page", ans_ood)

        # Test low-similarity chunk is rejected purely by ood_threshold regardless of is_in_domain
        low_chunk = {"chunk_id": 0, "page": 1, "text": "Unrelated text about transformers."}
        ans_low = evaluator.generate_answer(
            query="How is a car built?",
            top_chunks=[(low_chunk, 0.20, 0)],
            is_in_domain=True,
            ood_threshold=0.30,
        )
        self.assertEqual(ans_low, "I could not find the answer in the uploaded document.")

    def test_existing_normal_retrieval_behaviour_unchanged(self):
        """4. Verify that normal retrieval behavior with non-empty results remains intact."""
        evaluator = self._create_evaluator()
        sample_chunk = {
            "chunk_id": 2,
            "page": 2,
            "text": "FAISS indexes continuous vector representations efficiently using IndexFlatIP."
        }
        # Mock retrieve returning chunk #2 with high similarity
        evaluator.retrieve = MagicMock(return_value=[(sample_chunk, 0.92, 2)])
        evaluator.eval_data = [{
            "id": "TEST_NORMAL",
            "question": "How does FAISS index embeddings?",
            "ground_truth_answer": "FAISS indexes continuous vectors.",
            "ground_truth_chunk_id": 2,
            "is_in_domain": True
        }]

        df, metrics = evaluator.evaluate_all(k=4)

        self.assertEqual(len(df), 1)
        self.assertEqual(metrics["in_domain_count"], 1)
        self.assertEqual(metrics["mrr"], 1.0)
        self.assertEqual(metrics["in_domain_recall_k"], 1.0)
        self.assertEqual(metrics["in_domain_precision_k"], 0.25)
        self.assertEqual(df.iloc[0]["Top Sim"], 0.92)
        self.assertEqual(df.iloc[0]["Top Chunk"], "Chunk #2 (P.2)")
        self.assertEqual(df.iloc[0]["Reciprocal Rank"], 1.0)


if __name__ == "__main__":
    unittest.main()
