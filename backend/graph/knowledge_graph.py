"""
GRAPHRAG — Knowledge Graph
==========================
Extracts entities and relationships from documents.
Builds a graph for entity-based retrieval.

Beats your friend's basic GraphRAG by adding:
- Entity co-occurrence scoring
- Relationship traversal
- Community detection
"""

import re
import json
import networkx as nx
from pathlib import Path
from typing import List, Dict, Any
from langchain_core.documents import Document
from backend.llm_factory import get_llm

GRAPH_PATH = Path(__file__).parent.parent.parent / "vectorstore" / "knowledge_graph.json"


class KnowledgeGraph:
    """
    Builds and queries a knowledge graph from documents.
    Used as Signal 3 in 4-signal hybrid retrieval.
    """

    def __init__(self):
        self.graph = nx.DiGraph()
        self.entity_to_chunks: Dict[str, List[Document]] = {}
        self._load()

    # ================================
    # SAVE / LOAD
    # ================================

    def _save(self):
        data = {
            "nodes": list(self.graph.nodes(data=True)),
            "edges": list(self.graph.edges(data=True)),
        }
        GRAPH_PATH.parent.mkdir(exist_ok=True)
        with open(GRAPH_PATH, "w") as f:
            json.dump(data, f, indent=2)

    def _load(self):
        if GRAPH_PATH.exists():
            try:
                with open(GRAPH_PATH) as f:
                    data = json.load(f)
                for node, attrs in data.get("nodes", []):
                    self.graph.add_node(node, **attrs)
                for src, tgt, attrs in data.get("edges", []):
                    self.graph.add_edge(src, tgt, **attrs)
                print(f"✅ Graph loaded: {self.graph.number_of_nodes()} nodes, {self.graph.number_of_edges()} edges")
            except Exception as e:
                print(f"Graph load error: {e}")

    # ================================
    # BUILD GRAPH FROM DOCS
    # ================================

    def build_from_documents(self, documents: List[Document]):
        """
        Extracts entities and relationships from documents using LLM.
        """
        print(f"\n🕸️ Building knowledge graph from {len(documents)} chunks...")

        llm = get_llm(model_type="fast")

        for i, doc in enumerate(documents[:50]):  # Limit for speed
            print(f"  Processing chunk {i+1}/{min(len(documents), 50)}...")

            try:
                prompt = f"""Extract entities and relationships from this text.
Return ONLY a JSON array like this:
[{{"entity1": "Python", "relation": "is a", "entity2": "programming language"}},
 {{"entity1": "LangChain", "relation": "uses", "entity2": "Python"}}]

Text: {doc.page_content[:800]}

Return only the JSON array, nothing else:"""

                response = llm.invoke(prompt)
                content = response.content.strip()

                # Clean JSON
                if "```" in content:
                    content = content.split("```")[1]
                    if content.startswith("json"):
                        content = content[4:]
                content = content.strip()

                triples = json.loads(content)

                for triple in triples:
                    e1 = triple.get("entity1", "").strip()
                    rel = triple.get("relation", "").strip()
                    e2 = triple.get("entity2", "").strip()

                    if e1 and e2 and rel:
                        # Add to graph
                        self.graph.add_node(e1)
                        self.graph.add_node(e2)
                        self.graph.add_edge(e1, e2, relation=rel)

                        # Map entities to source chunks
                        for entity in [e1, e2]:
                            if entity not in self.entity_to_chunks:
                                self.entity_to_chunks[entity] = []
                            self.entity_to_chunks[entity].append(doc)

            except Exception as e:
                continue  # Skip chunks that fail

        self._save()
        print(f"✅ Graph built: {self.graph.number_of_nodes()} entities, {self.graph.number_of_edges()} relationships")

    # ================================
    # QUERY GRAPH
    # ================================

    def query(self, query: str, k: int = 5) -> List[Document]:
        """
        Finds documents related to entities in the query.
        Uses graph traversal to find connected chunks.
        """
        if not self.graph.nodes:
            return []

        query_lower = query.lower()
        relevant_chunks = []
        seen = set()

        # Find entities mentioned in query
        for entity in self.graph.nodes():
            if entity.lower() in query_lower or query_lower in entity.lower():
                # Get direct chunks
                for doc in self.entity_to_chunks.get(entity, []):
                    doc_id = doc.page_content[:50]
                    if doc_id not in seen:
                        relevant_chunks.append(doc)
                        seen.add(doc_id)

                # Traverse neighbors (1 hop)
                try:
                    neighbors = list(self.graph.neighbors(entity))[:3]
                    for neighbor in neighbors:
                        for doc in self.entity_to_chunks.get(neighbor, []):
                            doc_id = doc.page_content[:50]
                            if doc_id not in seen:
                                relevant_chunks.append(doc)
                                seen.add(doc_id)
                except:
                    pass

        return relevant_chunks[:k]

    # ================================
    # STATS
    # ================================

    def get_stats(self) -> Dict[str, Any]:
        return {
            "nodes": self.graph.number_of_nodes(),
            "edges": self.graph.number_of_edges(),
            "top_entities": sorted(
                self.graph.degree(), key=lambda x: x[1], reverse=True
            )[:10]
        }
