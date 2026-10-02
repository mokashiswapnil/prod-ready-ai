"""
Evaluation Router: Information Retrieval (IR) Metrics & CI Quality Gate.

Exposes endpoints for computing mathematical IR evaluation metrics:
- Recall@K
- Precision@K
- Mean Reciprocal Rank (MRR)
- Normalized Discounted Cumulative Gain (nDCG@K)
- CI Evaluation Golden Gate Test Suite
"""

from typing import List, Dict, Optional
from fastapi import APIRouter, HTTPException, status
from pydantic import BaseModel, Field

from src.evals.ci_eval_gate import (
    InformationRetrievalEvaluator,
    IRMetricsResult,
    CIEvaluationRunner,
    CIEvaluationGateSummary,
    GoldenTestCase,
)

router = APIRouter(prefix="/v1/evals", tags=["Information Retrieval & CI Evaluation"])


class IRMetricsRequest(BaseModel):
    """Request payload defining ranked retrieved document IDs and ground truth relevant documents."""
    retrieved_doc_ids: List[str] = Field(
        ...,
        description="Ordered list of retrieved document/chunk IDs (ranked from 1st to Nth).",
        examples=[["doc_3", "doc_1", "doc_7", "doc_2", "doc_9"]],
    )
    relevant_doc_ids: List[str] = Field(
        ...,
        description="Ground truth set of relevant document IDs for this query.",
        examples=[["doc_1", "doc_2", "doc_5"]],
    )
    relevance_grades: Optional[Dict[str, int]] = Field(
        default=None,
        description="Graded relevance scores (e.g., 0=not relevant, 1=relevant, 2=highly relevant, 3=perfect). "
                    "If omitted, all docs in relevant_doc_ids are treated as grade 1.",
        examples=[{"doc_1": 3, "doc_2": 2, "doc_5": 1}],
    )
    k: int = Field(
        default=5,
        ge=1,
        description="Cutoff rank K for Recall@K, Precision@K, and nDCG@K.",
    )


class SingleQueryEvaluationResponse(BaseModel):
    """Response envelope containing computed Information Retrieval metrics for a single query."""
    k: int
    recall_at_k: float = Field(..., description="Recall@K = |Retrieved_K ∩ Relevant| / |Relevant|")
    precision_at_k: float = Field(..., description="Precision@K = |Retrieved_K ∩ Relevant| / K")
    mrr: float = Field(..., description="Mean Reciprocal Rank = 1 / rank of first relevant doc")
    ndcg_at_k: float = Field(..., description="Normalized Discounted Cumulative Gain@K = DCG@K / IDCG@K")
    hits_at_k: int
    total_relevant: int


class BatchIRMetricsRequest(BaseModel):
    """Request payload for batch computation of IR metrics across multiple test queries."""
    queries: List[IRMetricsRequest]
    k: int = Field(default=5, ge=1)


class BatchIRMetricsResponse(BaseModel):
    """Response envelope summarizing aggregate mean metrics (mRR, MAP, nDCG) across batch queries."""
    k: int
    mean_recall_at_k: float
    mean_precision_at_k: float
    mean_mrr: float
    mean_ndcg_at_k: float
    query_count: int
    results: List[SingleQueryEvaluationResponse]


@router.post(
    "/ir-metrics",
    response_model=SingleQueryEvaluationResponse,
    summary="Compute Recall@K, Precision@K, MRR, and nDCG@K for a single query ranking",
)
async def compute_ir_metrics(payload: IRMetricsRequest):
    """
    Computes formal Information Retrieval (IR) metrics on a retrieved document ranking:

    - **Recall@K**: Proportion of ground-truth relevant documents retrieved in top-K.
    - **Precision@K**: Proportion of top-K retrieved documents that are relevant.
    - **Mean Reciprocal Rank (MRR)**: Reciprocal of the rank position of the first relevant document.
    - **nDCG@K**: Normalized Discounted Cumulative Gain factoring in graded relevance and logarithmic position discounting.

    Args:
        payload (IRMetricsRequest): Arbitrary metadata dictionary associated with the payload or document.

    Raises:
        HTTPException: If an error or invalid state occurs during execution.
    """
    try:
        relevant_set = set(payload.relevant_doc_ids)
        grades = payload.relevance_grades
        if not grades:
            # Default binary relevance
            grades = {doc_id: 1 for doc_id in payload.relevant_doc_ids}

        recall = InformationRetrievalEvaluator.compute_recall_at_k(
            payload.retrieved_doc_ids, relevant_set, k=payload.k
        )
        precision = InformationRetrievalEvaluator.compute_precision_at_k(
            payload.retrieved_doc_ids, relevant_set, k=payload.k
        )
        mrr = InformationRetrievalEvaluator.compute_mrr(
            payload.retrieved_doc_ids, relevant_set
        )
        ndcg = InformationRetrievalEvaluator.compute_ndcg_at_k(
            payload.retrieved_doc_ids, grades, k=payload.k
        )

        top_k = payload.retrieved_doc_ids[:payload.k]
        hits = sum(1 for doc_id in top_k if doc_id in relevant_set)

        return SingleQueryEvaluationResponse(
            k=payload.k,
            recall_at_k=round(recall, 4),
            precision_at_k=round(precision, 4),
            mrr=round(mrr, 4),
            ndcg_at_k=round(ndcg, 4),
            hits_at_k=hits,
            total_relevant=len(relevant_set),
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to compute IR metrics: {str(e)}"
        )


@router.post(
    "/batch-ir-metrics",
    response_model=BatchIRMetricsResponse,
    summary="Compute batch IR metrics across multiple test queries",
)
async def compute_batch_ir_metrics(payload: BatchIRMetricsRequest):
    """
    Evaluates an entire batch of query retrieval rankings and returns aggregate means

    for Recall@K, Precision@K, MRR, and nDCG@K.

    Args:
        payload (BatchIRMetricsRequest): Arbitrary metadata dictionary associated with the payload or document.

    Raises:
        HTTPException: If an error or invalid state occurs during execution.
    """
    if not payload.queries:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Query list cannot be empty."
        )

    results: List[SingleQueryEvaluationResponse] = []
    total_recall = 0.0
    total_precision = 0.0
    total_mrr = 0.0
    total_ndcg = 0.0

    for q in payload.queries:
        k_val = q.k if q.k else payload.k
        relevant_set = set(q.relevant_doc_ids)
        grades = q.relevance_grades or {doc_id: 1 for doc_id in q.relevant_doc_ids}

        recall = InformationRetrievalEvaluator.compute_recall_at_k(
            q.retrieved_doc_ids, relevant_set, k=k_val
        )
        precision = InformationRetrievalEvaluator.compute_precision_at_k(
            q.retrieved_doc_ids, relevant_set, k=k_val
        )
        mrr = InformationRetrievalEvaluator.compute_mrr(
            q.retrieved_doc_ids, relevant_set
        )
        ndcg = InformationRetrievalEvaluator.compute_ndcg_at_k(
            q.retrieved_doc_ids, grades, k=k_val
        )

        top_k = q.retrieved_doc_ids[:k_val]
        hits = sum(1 for doc_id in top_k if doc_id in relevant_set)

        total_recall += recall
        total_precision += precision
        total_mrr += mrr
        total_ndcg += ndcg

        results.append(
            SingleQueryEvaluationResponse(
                k=k_val,
                recall_at_k=round(recall, 4),
                precision_at_k=round(precision, 4),
                mrr=round(mrr, 4),
                ndcg_at_k=round(ndcg, 4),
                hits_at_k=hits,
                total_relevant=len(relevant_set),
            )
        )

    n = len(payload.queries)
    return BatchIRMetricsResponse(
        k=payload.k,
        mean_recall_at_k=round(total_recall / n, 4),
        mean_precision_at_k=round(total_precision / n, 4),
        mean_mrr=round(total_mrr / n, 4),
        mean_ndcg_at_k=round(total_ndcg / n, 4),
        query_count=n,
        results=results,
    )


@router.post(
    "/ci-gate",
    response_model=CIEvaluationGateSummary,
    summary="Run full CI/CD Golden Gate Evaluation Suite",
)
async def run_ci_gate(custom_golden_set: Optional[List[GoldenTestCase]] = None):
    """
    Executes the automated CI/CD evaluation gate measuring both:

    1. IR Metrics: Mean Recall@K, Mean Precision@K, Mean MRR, Mean nDCG@K.
    2. Generation Quality: Faithfulness (>=0.92) & Answer Relevancy (>=0.88).

    Args:
        custom_golden_set (Optional[List[GoldenTestCase]]): Parameter for custom golden set. (default: None)
    """
    runner = CIEvaluationRunner()
    result = await runner.evaluate_suite(golden_dataset=custom_golden_set)
    return result
