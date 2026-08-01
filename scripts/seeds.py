"""Seed papers for the citation crawl.

Three dense, self-referential clusters. Density is the point: a random sample of
arXiv produces a graph with almost no edges, which makes every multi-hop question
unanswerable and the visualisation pointless.

Papers are listed by title, not by arXiv id, and resolved through the Semantic
Scholar search API at build time. Hard-coded ids rot silently and are impossible
to review; a title that stops resolving fails loudly instead.
"""

CLUSTERS: dict[str, list[str]] = {
    "efficient-attention": [
        "FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness",
        "FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning",
        "RoFormer: Enhanced Transformer with Rotary Position Embedding",
        "Mamba: Linear-Time Sequence Modeling with Selective State Spaces",
        "Ring Attention with Blockwise Transformers for Near-Infinite Context",
        "Longformer: The Long-Document Transformer",
        "Big Bird: Transformers for Longer Sequences",
        "Efficient Transformers: A Survey",
        "Reformer: The Efficient Transformer",
        "Rethinking Attention with Performers",
        "Attention Is All You Need",
        "Train Short, Test Long: Attention with Linear Biases Enables Input Length Extrapolation",
    ],
    "retrieval-augmented-generation": [
        "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks",
        "Dense Passage Retrieval for Open-Domain Question Answering",
        "From Local to Global: A Graph RAG Approach to Query-Focused Summarization",
        "Precise Zero-Shot Dense Retrieval without Relevance Labels",
        "RAPTOR: Recursive Abstractive Processing for Tree-Organized Retrieval",
        "Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection",
        "REALM: Retrieval-Augmented Language Model Pre-Training",
        "Atlas: Few-shot Learning with Retrieval Augmented Language Models",
        "Improving language models by retrieving from trillions of tokens",
        "Active Retrieval Augmented Generation",
    ],
    "parameter-efficient-tuning": [
        "LoRA: Low-Rank Adaptation of Large Language Models",
        "QLoRA: Efficient Finetuning of Quantized LLMs",
        "Parameter-Efficient Transfer Learning for NLP",
        "The Power of Scale for Parameter-Efficient Prompt Tuning",
        "Prefix-Tuning: Optimizing Continuous Prompts for Generation",
        "DoRA: Weight-Decomposed Low-Rank Adaptation",
        "LLaMA-Adapter: Efficient Fine-tuning of Language Models with Zero-init Attention",
        "Towards a Unified View of Parameter-Efficient Transfer Learning",
    ],
}


def all_titles() -> list[str]:
    return [title for titles in CLUSTERS.values() for title in titles]


def cluster_of(title: str) -> str:
    for cluster, titles in CLUSTERS.items():
        if title in titles:
            return cluster
    return "unknown"
