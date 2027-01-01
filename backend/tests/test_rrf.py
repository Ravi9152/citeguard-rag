"""Tests for Reciprocal Rank Fusion (RRF) scoring."""

from app.hybrid_retriever import reciprocal_rank_fusion


def test_rrf_boosts_consensus_documents():
    dense = [("c1", 0.91), ("c2", 0.85), ("c3", 0.78)]
    bm25 = [("c2", 9.4), ("c4", 7.1), ("c1", 5.0)]

    fused = reciprocal_rank_fusion(dense, bm25, k=60, weight_dense=0.55, weight_bm25=0.45)

    assert set(fused.keys()) == {"c1", "c2", "c3", "c4"}
    assert fused["c1"]["dense_rank"] == 1
    assert fused["c1"]["bm25_rank"] == 3
    assert fused["c2"]["dense_rank"] == 2
    assert fused["c2"]["bm25_rank"] == 1
    # Both consensus items (c1, c2) must outrank single-signal items (c3, c4)
    assert fused["c1"]["rrf"] > fused["c3"]["rrf"]
    assert fused["c2"]["rrf"] > fused["c4"]["rrf"]
