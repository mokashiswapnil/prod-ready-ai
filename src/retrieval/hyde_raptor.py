"""
Topic 12: HyDE (Hypothetical Document Embeddings) & RAPTOR Hierarchical Retrieval.

JS/TS Analogy:
    - HyDE: Transforming a question into a plausible synthetic answer before querying:
      `const hypoDoc = await generateHypotheticalAnswer(query); const results = await search(embed(hypoDoc));`
    - RAPTOR: Hierarchical tree clustering:
      `const tree = { level0: chunks, level1: clusterAndSummarize(level0), level2: clusterAndSummarize(level1) };`
"""

import math
from typing import List, Dict, Any, Optional
import numpy as np
from pydantic import BaseModel

from src.core.embeddings import embedding_service
from src.core.llm import llm_service


class RaptorNode(BaseModel):
    """Hierarchical tree node in RAPTOR holding leaf text or clustered abstractive summaries."""
    node_id: str
    level: int  # 0 = leaf chunk, 1 = cluster summary, 2 = root summary
    text: str
    children_ids: List[str] = []
    metadata: Dict[str, Any] = {}


class HyDEAndRaptorEngine:
    """Implements real Hypothetical Document generation and Hierarchical RAPTOR clustering."""

    # Domain-specific acronym dictionary for enterprise expansion
    ACRONYMS = {
        "RAG": "Retrieval Augmented Generation",
        "HNSW": "Hierarchical Navigable Small World",
        "PQ": "Product Quantization",
        "BM25": "Best Matching 25 Sparse Ranking",
        "RRF": "Reciprocal Rank Fusion",
        "ACL": "Access Control List",
        "HITL": "Human in the Loop",
        "CRAG": "Corrective Retrieval Augmented Generation",
        "NLI": "Natural Language Inference",
        "CDC": "Change Data Capture",
        "WAL": "Write Ahead Log",
        "TEI": "Text Embeddings Inference",
        "RPM": "Requests Per Minute",
        "TPM": "Tokens Per Minute",
        "MRR": "Mean Reciprocal Rank",
        "NDCG": "Normalized Discounted Cumulative Gain",
        "TTFT": "Time To First Token"
    }

    @classmethod
    def expand_acronyms(cls, query: str) -> str:
        """
        Expands ambiguous enterprise acronyms to prevent semantic vocabulary drift.

        Args:
            query (str): The natural language query or instruction string.

        Returns:
            str: Output string or serialized payload.
        """
        import re
        tokens = query.split()
        expanded_tokens = []
        for t in tokens:
            clean_t = re.sub(r"[^\w]", "", t).upper()
            if clean_t in cls.ACRONYMS:
                expanded_tokens.append(f"{t} ({cls.ACRONYMS[clean_t]})")
            else:
                expanded_tokens.append(t)
        return " ".join(expanded_tokens)

    @classmethod
    def generate_hypothetical_document(cls, query: str) -> str:
        """
        Generates a synthetic hypothetical response passage to optimize dense vector retrieval.

        Invokes real LLM inference with automated semantic fallback.

        Args:
            query (str): The natural language query or instruction string.

        Returns:
            str: Output string or serialized payload.
        """
        expanded = cls.expand_acronyms(query)

        # 1. Attempt Real LLM Generation
        prompt = (
            f"Write a comprehensive technical passage answering the following query. "
            f"Include realistic architectural components, algorithms, and technical specifics.\n\n"
            f"Query: {expanded}\n\nTechnical Document Passage:"
        )
        system_instruction = (
            "You are an expert distributed systems engineer and technical documentation writer. "
            "Write direct, factual technical documentation."
        )

        llm_response = llm_service.generate(
            prompt=prompt,
            system_instruction=system_instruction,
            max_tokens=250,
            temperature=0.2
        )
        if llm_response and len(llm_response.strip()) > 30:
            return llm_response.strip()

        # 2. Resilient Fallback Heuristic
        hypo = (
            f"Technical Documentation and Architecture Details addressing: '{expanded}'. "
            f"The system resolves this by implementing distributed caching, optimized database pooling, "
            f"and strict security verification policies to ensure sub-millisecond response guarantees."
        )
        return hypo

    @classmethod
    def build_raptor_tree(
        cls,
        leaf_chunks: List[Dict[str, Any]],
        cluster_size: int = 3
    ) -> Dict[int, List[RaptorNode]]:
        """
        Recursively clusters chunks using real semantic vector embeddings and generates

        hierarchical summary nodes across multiple hierarchy levels (ICLR 2024 RAPTOR specification).
        Level 0: Raw Leaf Chunks
        Level 1: Semantic Cluster Summaries (Agglomerative / KMeans clustering)
        Level 2: Global Root Corpus Overview

        Args:
            leaf_chunks (List[Dict[str, Any]]): Parameter for leaf chunks.
            cluster_size (int): Parameter for cluster size. (default: 3)

        Returns:
            Dict[int, List[RaptorNode]]: Structured dictionary containing execution metadata or results.
        """
        tree: Dict[int, List[RaptorNode]] = {0: [], 1: [], 2: []}

        if not leaf_chunks:
            return tree

        # Level 0 (Leaves)
        for chunk in leaf_chunks:
            tree[0].append(
                RaptorNode(
                    node_id=chunk["id"],
                    level=0,
                    text=chunk["text"],
                    children_ids=[],
                    metadata=chunk.get("metadata", {})
                )
            )

        level0_nodes = tree[0]
        n_chunks = len(level0_nodes)
        n_clusters = max(1, math.ceil(n_chunks / cluster_size))

        # 1. Extract Real Embeddings for all Leaf Chunks
        texts = [n.text for n in level0_nodes]
        embeddings = np.array(embedding_service.get_embeddings(texts), dtype=np.float32)

        # 2. Semantic Clustering using Sklearn Agglomerative or KMeans
        cluster_groups: Dict[int, List[RaptorNode]] = {i: [] for i in range(n_clusters)}

        if n_chunks <= n_clusters or n_chunks == 1:
            for idx, node in enumerate(level0_nodes):
                cluster_groups[min(idx, n_clusters - 1)].append(node)
        else:
            try:
                from sklearn.cluster import AgglomerativeClustering
                clusterer = AgglomerativeClustering(
                    n_clusters=n_clusters,
                    metric="cosine",
                    linkage="average"
                )
                labels = clusterer.fit_predict(embeddings)
                for node, label in zip(level0_nodes, labels):
                    cluster_groups[int(label)].append(node)
            except Exception:
                # Fallback to contiguous grouping if clustering library throws
                for i, node in enumerate(level0_nodes):
                    cluster_groups[i // cluster_size].append(node)

        # 3. Level 1: Generate Abstractive / Extractive Summaries for each Cluster
        for cluster_idx, group in cluster_groups.items():
            if not group:
                continue

            child_ids = [n.node_id for n in group]
            combined_text = "\n\n".join([f"Fragment ({n.node_id}): {n.text}" for n in group])

            # Try LLM Abstractive Summary first
            llm_summary = llm_service.generate(
                prompt=f"Synthesize and summarize the core technical architecture described in these passages:\n{combined_text}\n\nSummary:",
                system_instruction="You are a technical document synthesis engine. Provide a concise 2-sentence architectural summary.",
                max_tokens=150
            )

            if llm_summary and len(llm_summary.strip()) > 20:
                summary_text = f"[Cluster Summary Level 1]: {llm_summary.strip()}"
            else:
                combined_preview = " ".join([n.text[:150] for n in group])
                summary_text = f"[Cluster Summary Level 1]: Synthesis of concepts ({', '.join(child_ids)}): {combined_preview}"

            node_id = f"raptor_l1_{cluster_idx}"
            tree[1].append(
                RaptorNode(
                    node_id=node_id,
                    level=1,
                    text=summary_text,
                    children_ids=child_ids,
                    metadata={"source_clusters": child_ids, "cluster_index": cluster_idx}
                )
            )

        # 4. Level 2: Root Summary across Level 1 Nodes
        if len(tree[1]) > 1:
            all_l1_ids = [n.node_id for n in tree[1]]
            l1_text_combined = "\n".join([n.text for n in tree[1]])

            llm_root = llm_service.generate(
                prompt=f"Create a macro-level technical overview connecting these subsystem summaries:\n{l1_text_combined}\n\nGlobal Overview:",
                max_tokens=200
            )

            if llm_root and len(llm_root.strip()) > 20:
                root_text = f"[Global Corpus Overview Level 2]: {llm_root.strip()}"
            else:
                root_text = f"[Global Corpus Overview Level 2]: " + " | ".join([n.text[:100] for n in tree[1]])

            tree[2].append(
                RaptorNode(
                    node_id="raptor_l2_root",
                    level=2,
                    text=root_text,
                    children_ids=all_l1_ids,
                    metadata={"total_level1_nodes": len(tree[1])}
                )
            )
        elif len(tree[1]) == 1:
            # Single cluster promoted to root level
            tree[2].append(
                RaptorNode(
                    node_id="raptor_l2_root",
                    level=2,
                    text=f"[Global Corpus Overview Level 2]: {tree[1][0].text}",
                    children_ids=[tree[1][0].node_id],
                    metadata={"total_level1_nodes": 1}
                )
            )

        return tree
