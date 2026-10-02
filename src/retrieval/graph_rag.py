"""
Topic 10: GraphRAG (Knowledge Graph Extraction, Community Detection & Dual-Mode Search).

JS/TS Analogy:
    Using `networkx` for graph manipulation in Python is equivalent to graph libraries like `graphology`
    or `cytoscape.js` in JavaScript/TypeScript:
    ```typescript
    const graph = new DirectedGraph();
    graph.addNode("FastAPI", { type: "Framework" });
    graph.addEdge("FastAPI", "Redis", { relationship: "CACHES_STATE" });
    const neighbors = graph.neighbors("FastAPI"); // Blast radius
    ```
"""

import networkx as nx
from typing import List, Dict, Any, Set, Tuple
from pydantic import BaseModel

# [WHY WE CHOSE THIS]:
# Standard vector similarity only finds isolated fragments. It is blind to transitive, multi-hop
# relationships (e.g. "Service A depends on DB B, which is owned by Team C -> Who supports Service A?").
# GraphRAG constructs a connected entity-relation topology, enabling dual-mode retrieval:
# 1. Local Search: k-hop blast radius around specific entities.
# 2. Global Search: Top-down theme synthesis across partitioned graph communities.


class GraphEntity(BaseModel):
    """Knowledge graph concept node representing a service, database, team, or domain entity."""
    name: str
    entity_type: str
    description: str


class GraphRelationship(BaseModel):
    """Directed knowledge graph edge representing semantic dependency or interaction between entities."""
    source: str
    target: str
    relation_type: str
    weight: float = 1.0
    description: str = ""


class GraphRAGEngine:
    """Manages knowledge graph topology, community summaries, and dual-mode retrieval."""

    def __init__(self):
        """
        Initializes an empty directed NetworkX graph and community summary store.
        """
        # JS/TS Analogy: `this.graph = new DirectedGraph();`
        self.graph: nx.DiGraph = nx.DiGraph()
        self.community_summaries: Dict[int, str] = {}

    def add_entity(self, entity: GraphEntity):
        """
        Adds a concept node with typed attributes and description to the knowledge graph.

        Args:
            entity (GraphEntity): Parameter for entity.
        """
        self.graph.add_node(
            entity.name,
            entity_type=entity.entity_type,
            description=entity.description
        )

    def add_relation(self, rel: GraphRelationship):
        """
        Creates a directed edge between entities representing a semantic dependency or relation.

        Args:
            rel (GraphRelationship): Parameter for rel.
        """
        self.graph.add_edge(
            rel.source,
            rel.target,
            relation_type=rel.relation_type,
            weight=rel.weight,
            description=rel.description
        )

    def detect_communities_and_summarize(self):
        """
        Partitions the graph into modular communities using greedy modularity / connected components

        and generates high-level summaries for Global Search.
        """
        # Convert to undirected for community partitioning
        undirected_g = self.graph.to_undirected()
        communities = list(nx.community.greedy_modularity_communities(undirected_g))

        # JS/TS Analogy: `communities.forEach((community, index) => ...)`
        for comm_id, nodes in enumerate(communities):
            node_list = list(nodes)
            node_desc = []
            for n in node_list:
                data = self.graph.nodes.get(n, {})
                node_desc.append(f"{n} ({data.get('entity_type', 'Entity')}): {data.get('description', '')}")

            summary = f"Community {comm_id} [Entities: {', '.join(node_list)}]: " + " | ".join(node_desc)
            self.community_summaries[comm_id] = summary

    def local_search(self, seed_entities: List[str], max_hops: int = 2) -> List[str]:
        """
        Local Search: Explores the k-hop ego blast-radius around target entities.

        Captures direct dependencies, shared attributes, and immediate subgraphs.

        Args:
            seed_entities (List[str]): Parameter for seed entities.
            max_hops (int): Parameter for max hops. (default: 2)

        Returns:
            List[str]: List of matched items, processed chunks, or evaluation results.
        """
        extracted_facts: List[str] = []
        visited_nodes: Set[str] = set()

        for entity in seed_entities:
            if entity not in self.graph:
                continue

            # Ego graph extracts subgraph within radius max_hops
            ego = nx.ego_graph(self.graph, entity, radius=max_hops)
            for u, v, data in ego.edges(data=True):
                fact = f"[Graph Fact]: ({u}) --[{data.get('relation_type', 'RELATED_TO')}]--> ({v}) | {data.get('description', '')}"
                if fact not in extracted_facts:
                    extracted_facts.append(fact)

        return extracted_facts

    def global_search(self, query: str) -> List[str]:
        """
        Global Search: Scans macro community summaries to answer thematic/corpus-wide questions.

        Args:
            query (str): The natural language query or instruction string.

        Returns:
            List[str]: List of matched items, processed chunks, or evaluation results.
        """
        relevant_summaries = []
        tokens = set(query.lower().split())
        for comm_id, summary in self.community_summaries.items():
            # Check overlap or score summary relevance
            if any(t in summary.lower() for t in tokens):
                relevant_summaries.append(f"[Global Community {comm_id} Summary]: {summary}")

        if not relevant_summaries and self.community_summaries:
            # Return top communities if no direct token match
            relevant_summaries = [f"[Global Community {k} Summary]: {v}" for k, v in list(self.community_summaries.items())[:2]]

        return relevant_summaries


graph_rag_engine = GraphRAGEngine()
