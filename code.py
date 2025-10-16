import os
import json
import openai
import spacy
import networkx as nx
from typing import List, Tuple, Dict

# ========== Configuration ==========

openai.api_key = os.getenv("OPENAI_API_KEY")  # or set directly

# Load spaCy model
nlp = spacy.load("en_core_web_sm")

# ========== Utility / Preprocessing ==========

def chunk_text(text: str, max_chars: int = 2000, overlap: int = 200) -> List[str]:
    """Split a long text into overlapping chunks."""
    chunks = []
    start = 0
    while start < len(text):
        end = min(len(text), start + max_chars)
        chunks.append(text[start:end])
        if end == len(text):
            break
        start = end - overlap
    return chunks

# ========== LLM / Triple Extraction ==========

def extract_triples_from_chunk(chunk: str) -> List[Tuple[str, str, str]]:
    """
    Use an LLM to extract triples (subject, predicate, object) from text chunk.
    Returns list of triples.
    """
    prompt = f"""
You are given a piece of text. Extract meaningful factual triples in JSON format.

Text:
\"\"\"{chunk}\"\"\"

Respond as a JSON list of objects, each with keys "subject", "predicate", "object".
Only include factual, explicit relations (do not hallucinate).
Example:
[
  {{"subject": "Albert Einstein", "predicate": "born in", "object": "Ulm"}},
  ...
]

If no triples found, return [].
"""
    resp = openai.ChatCompletion.create(
        model="gpt-4",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.0,
    )
    content = resp.choices[0].message.content.strip()
    try:
        triples = json.loads(content)
    except json.JSONDecodeError:
        print("Failed to parse JSON:", content)
        triples = []
    result = []
    for t in triples:
        s = t.get("subject")
        p = t.get("predicate")
        o = t.get("object")
        if s and p and o:
            result.append((s, p, o))
    return result

# ========== Entity Normalization / Canonicalization ==========

def normalize_entity(ent: str) -> str:
    """
    A simple normalization: lowercase + strip.  
    You may enhance: using embeddings, alias mapping, linking to external KG, etc.
    """
    return ent.strip().lower()

# ========== Knowledge Graph Construction ==========

class KnowledgeGraphBuilder:
    def __init__(self):
        self.G = nx.DiGraph()

    def add_triple(self, s: str, p: str, o: str):
        s_norm = normalize_entity(s)
        o_norm = normalize_entity(o)
        # add nodes
        if not self.G.has_node(s_norm):
            self.G.add_node(s_norm, label=s)
        if not self.G.has_node(o_norm):
            self.G.add_node(o_norm, label=o)
        # add edge (if duplicate, you may want to merge or accumulate)
        self.G.add_edge(s_norm, o_norm, predicate=p)

    def build_from_triples(self, triples: List[Tuple[str, str, str]]):
        for (s, p, o) in triples:
            self.add_triple(s, p, o)

    def visualize(self, out_path: str = "kg.png"):
        import matplotlib.pyplot as plt
        pos = nx.spring_layout(self.G, seed=42)
        plt.figure(figsize=(10, 8))
        nx.draw(self.G, pos, with_labels=True, node_size=1500, node_color="lightblue", font_size=10, font_weight="bold")
        edge_labels = { (u, v): d["predicate"] for u, v, d in self.G.edges(data=True) }
        nx.draw_networkx_edge_labels(self.G, pos, edge_labels=edge_labels, font_size=9)
        plt.savefig(out_path)
        print(f"Graph saved to {out_path}")

# ========== Pipeline ==========

def build_kg_from_document(text: str) -> KnowledgeGraphBuilder:
    # 1. Chunk the document
    chunks = chunk_text(text)
    print(f"Text split into {len(chunks)} chunks")

    # 2. For each chunk, get triples
    all_triples: List[Tuple[str, str, str]] = []
    for ch in chunks:
        triples = extract_triples_from_chunk(ch)
        all_triples.extend(triples)

    print(f"Extracted {len(all_triples)} triples total")

    # 3. Build graph
    kg_builder = KnowledgeGraphBuilder()
    kg_builder.build_from_triples(all_triples)

    return kg_builder

# ========== Example Usage ==========

if __name__ == "__main__":
    sample_text = """
Albert Einstein was born in Ulm, Germany. He developed the theory of general relativity.
Marie Curie received Nobel Prize in Physics in 1903. She discovered radium.
"""
    kg = build_kg_from_document(sample_text)
    kg.visualize("sample_kg.png")
