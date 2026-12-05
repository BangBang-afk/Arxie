"""Generate fixtures/demo_atom.xml: SYNTHETIC papers in real arXiv Atom format, for offline demo and tests.
None of these papers exist; ids are in the 9999.* range and every title starts with [Demo]."""
import os
from xml.sax.saxutils import escape

PAPERS = [
    ("[Demo] Contrastive Dense Retrieval for Open-Domain Question Answering",
     "Sparse keyword retrieval struggles when questions and passages share little vocabulary. We propose a contrastive dense retriever that learns passage embeddings from hard negatives mined during training. On Natural Questions and TriviaQA the retriever improves top-20 accuracy by 9.4% over BM25. The released index and code make dense retrieval practical for retrieval-augmented generation systems.",
     ["A. Example", "B. Sample"], "2023-03-02", ["cs.IR", "cs.CL"]),
    ("[Demo] Late-Interaction Embeddings for Efficient Passage Search",
     "Single-vector dense retrievers lose fine-grained token matches, while cross-encoders are too slow for large corpora. We introduce a late-interaction embedding scheme that keeps token-level vectors but compresses the index by 6x. Experiments on MS MARCO and BEIR show retrieval quality within 1.2% of full late interaction at a fraction of the latency. This enables low-cost passage search for retrieval-augmented generation pipelines.",
     ["C. Placeholder"], "2023-08-19", ["cs.IR"]),
    ("[Demo] Distilling Cross-Encoders into Compact Dense Retrievers",
     "Dense retrievers are fast but trail cross-encoder rerankers in accuracy. We present a distillation framework that transfers cross-encoder relevance scores into a compact dense retriever. Our student outperforms prior dense baselines on BEIR by 4.1 points while using three times fewer parameters. The distilled retriever is practical to deploy on commodity hardware.",
     ["D. Stand-in", "E. Mock"], "2024-01-11", ["cs.IR", "cs.LG"]),
    ("[Demo] Self-Reflective Retrieval-Augmented Generation with Critic Tokens",
     "Retrieval-augmented generation often retrieves irrelevant passages, and the model cannot tell when to trust them. We propose a self-reflective framework in which the language model emits critic tokens that decide when to retrieve and whether each passage supports its answer. On PopQA-style open-domain tasks and HotpotQA the approach improves factuality by 11.7% over standard retrieval-augmented generation. Critic tokens make generation more controllable and auditable.",
     ["F. Fictional"], "2023-10-17", ["cs.CL", "cs.AI"]),
    ("[Demo] Corrective Retrieval: Detecting and Repairing Bad Context in RAG",
     "Retrieval-augmented generation fails silently when the retrieved context is wrong. We introduce a lightweight evaluator that scores retrieved documents and triggers corrective actions such as web search or decomposition when confidence is low. Experiments on HotpotQA and PubHealth show gains of 7.5% accuracy over uncorrected retrieval. The evaluator can be plugged into existing pipelines without retraining the generator.",
     ["G. Invented", "H. Sample"], "2024-01-29", ["cs.CL"]),
    ("[Demo] Iterative Query Refinement for Multi-Hop Retrieval-Augmented Generation",
     "Multi-hop questions need evidence from several documents, but a single retrieval step rarely finds all of it. We propose an iterative loop where the model critiques its partial answer and refines the next retrieval query. On HotpotQA and MuSiQue the method improves exact match by 8.2% and reduces redundant retrievals by 30%. This opens a route towards agents that plan their own evidence gathering.",
     ["I. Example"], "2024-03-05", ["cs.CL", "cs.IR"]),
    ("[Demo] Knowledge Graph Retrieval-Augmented Generation for Multi-Hop Questions",
     "Chunk-based retrieval ignores the relations between entities, which hurts multi-hop reasoning. We build a knowledge graph from the corpus and retrieve subgraphs that connect the entities in a question. The graph-based retrieval-augmented generation system outperforms chunk retrieval by 12.3% on 2WikiMultiHopQA and MuSiQue. Entity graphs also make the supporting evidence easier to inspect.",
     ["J. Placeholder", "K. Mock"], "2024-04-22", ["cs.CL", "cs.AI"]),
    ("[Demo] Hierarchical Document Trees for Long-Context Retrieval-Augmented Generation",
     "Flat chunking loses document structure and struggles with questions that span whole books or reports. We propose recursively summarising chunks into a hierarchical tree and retrieving at several levels of abstraction. On NarrativeQA and QuALITY the tree-based retrieval improves accuracy by 20% over flat chunk retrieval. The released code lets practitioners index long documents cheaply.",
     ["L. Stand-in"], "2024-01-31", ["cs.CL"]),
    ("[Demo] Community Summaries over Entity Graphs for Global Question Answering",
     "Standard retrieval-augmented generation cannot answer global questions that need a view of the whole corpus. We construct an entity graph, detect communities and precompute community summaries that are combined at query time. Evaluations show the graph approach wins 68% of head-to-head comparisons for comprehensiveness against vector retrieval. This enables sensemaking over large private document collections.",
     ["M. Fictional", "N. Invented"], "2024-04-24", ["cs.CL", "cs.IR"]),
    ("[Demo] A Benchmark for Evaluating Faithfulness in Retrieval-Augmented Generation",
     "Evaluation of retrieval-augmented generation mostly measures answer accuracy and ignores whether answers are grounded in the retrieved evidence. We introduce a benchmark with human-labelled faithfulness judgments across five domains and a metric that correlates 0.81 with annotators. Experiments show that strong retrievers still produce unfaithful answers in 23% of cases. The benchmark is available to support future evaluation work.",
     ["O. Example", "P. Sample"], "2024-02-14", ["cs.CL"]),
    ("[Demo] Measuring Context Utilization in Retrieval-Augmented Language Models",
     "It is unclear how much of the retrieved context a language model actually uses. We propose an attribution-based evaluation that measures utilisation of each passage and test twelve models. Results show that models ignore evidence placed in the middle of long contexts, with accuracy dropping by 15%. Our findings suggest better retrieval ordering can improve long-context retrieval-augmented generation.",
     ["Q. Placeholder"], "2023-11-08", ["cs.CL", "cs.LG"]),
    ("[Demo] Protein Structure Prediction with Equivariant Transformers",
     "Accurate prediction of protein structure from sequence remains a central challenge in biology. We propose an equivariant transformer that predicts residue coordinates directly. Experiments on CASP14 show a 3.2% improvement in median accuracy over a strong baseline. The model enables faster structural screening.",
     ["R. Mock"], "2023-06-12", ["q-bio.BM", "cs.LG"]),
    ("[Demo] Real-Time Semantic Segmentation for Autonomous Driving",
     "Autonomous vehicles need dense scene understanding at low latency, but accurate segmentation networks are slow. We propose a lightweight segmentation architecture with a shallow context branch. On Cityscapes the network reaches 78.4% mIoU at 120 frames per second. The method is practical for embedded deployment.",
     ["S. Stand-in", "T. Fictional"], "2023-09-30", ["cs.CV"]),
]

HEAD = ('<?xml version="1.0" encoding="UTF-8"?>\n'
        '<feed xmlns="http://www.w3.org/2005/Atom" xmlns:arxiv="http://arxiv.org/schemas/atom">\n'
        "  <title>Demo feed (synthetic papers)</title>\n")


def entry(i, title, abstract, authors, date, cats):
    aid = f"9999.{i:05d}"
    a = "".join(f"    <author><name>{escape(x)}</name></author>\n" for x in authors)
    c = "".join(f'    <category term="{x}" scheme="http://arxiv.org/schemas/atom"/>\n' for x in cats)
    return (
        "  <entry>\n"
        f"    <id>http://arxiv.org/abs/{aid}v1</id>\n"
        f"    <published>{date}T00:00:00Z</published>\n"
        f"    <title>{escape(title)}</title>\n"
        f"    <summary>{escape(abstract)}</summary>\n{a}"
        f'    <link href="http://arxiv.org/abs/{aid}v1" rel="alternate" type="text/html"/>\n'
        f'    <link title="pdf" href="http://arxiv.org/pdf/{aid}v1" rel="related" type="application/pdf"/>\n'
        f'    <arxiv:primary_category term="{cats[0]}" scheme="http://arxiv.org/schemas/atom"/>\n{c}'
        "  </entry>\n"
    )


if __name__ == "__main__":
    out = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "fixtures", "demo_atom.xml")
    with open(out, "w", encoding="utf-8") as f:
        f.write(HEAD + "".join(entry(i + 1, *p) for i, p in enumerate(PAPERS)) + "</feed>\n")
    print("wrote", out, len(PAPERS), "papers")
