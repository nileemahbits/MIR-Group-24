"""
Helpers for Multimodal_Retrieval.ipynb (Phase 5).

- page ids in the SAME format as Phase 1/2 run files  (domain::domain::file_name::page, spaces -> "_")
- the shared evaluation set  (eval/queries.tsv + eval/qrels.txt)
- page-level search over chunk / image embeddings  (page score = its best chunk / image)
- late fusion (RRF, weighted RRF), early fusion (one joint text+image vector per page)
- TREC run files + scoring with the same metrics as Phase 1/2
"""
import math
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[1]
P5 = REPO / "phase5_outputs"
PREPARED, EMB = P5 / "prepared", P5 / "emb"
EVAL_DIR = REPO / "eval"
DOMAINS = ["TAT-DQA", "DUDE", "MP-DocVQA", "SlideVQA", "ArxivQA", "SciQAG", "Wiki-ss"]
METRICS = ["precision@10", "recall@10", "recall@100", "map", "mrr", "ndcg@10"]
TOP_K = 100


# ----------------------------------------------------------------------------- ids
def trec_id(doc_id):
    """our page id 'TAT-DQA::abc::9' -> phase 1/2 page id 'TAT-DQA::TAT-DQA::abc::9' (no spaces)."""
    dom, rest = doc_id.split("::", 1)
    return f"{dom}::{dom}::{rest}".replace(" ", "_")


def our_id(tid):
    """phase 1/2 page id -> our page id (only safe when the file name has no spaces)."""
    return tid.split("::", 1)[1]


# ----------------------------------------------------------------------------- eval set
def load_eval():
    """queries DataFrame (qid, query, domain) and qrels {qid: {page_id}} from eval/."""
    qs = pd.read_csv(EVAL_DIR / "queries.tsv", sep="\t", header=None, names=["qid", "query", "domain"],
                     quoting=3, dtype=str)
    qrels = defaultdict(set)
    with open(EVAL_DIR / "qrels.txt", encoding="utf-8") as f:
        for line in f:
            q, _, d, rel = line.split()
            if int(rel) > 0:
                qrels[q].add(d)
    return qs, dict(qrels)


def load_dev(eval_qids, per_domain=100, seed=42):
    """Separate tuning questions (NOT in eval/) from prepared/qrels.parquet - used to pick fusion weights,
    so the weights are never tuned on the test questions."""
    q = pd.read_parquet(PREPARED / "qrels.parquet")
    q = q[(q.label == 1) & q.in_corpus]
    q["qid_t"] = q.qid.str.replace("::", "_", n=1, regex=False)        # TAT-DQA::12 -> TAT-DQA_12 (eval style)
    q = q[~q.qid_t.isin(set(eval_qids))]
    g = q.groupby("qid_t").agg(query=("query", "first"), domain=("domain", "first"), gold=("doc_id", set))
    rng = random.Random(seed)
    rows = []
    for d in DOMAINS:
        ids = sorted(g.index[g.domain == d])
        for qid in rng.sample(ids, min(per_domain, len(ids))):
            rows.append((qid, g.at[qid, "query"], d))
    dev = pd.DataFrame(rows, columns=["qid", "query", "domain"])
    dev_qrels = {qid: {trec_id(x) for x in g.at[qid, "gold"]} for qid in dev.qid}
    return dev, dev_qrels


# ----------------------------------------------------------------------------- page-level index
class PageIndex:
    """Embeddings of items (text chunks or images) that belong to pages.
    search() scores every item and keeps each page's best item -> top-k pages."""

    def __init__(self, emb, doc_ids, device, name=""):
        codes, docs = pd.factorize(pd.Series(doc_ids))
        self.name = name
        self.doc_ids = np.asarray(docs)                         # our ids
        self.pages = np.array([trec_id(d) for d in docs])       # phase 1/2 ids
        self.device = device
        e = torch.from_numpy(np.ascontiguousarray(emb))
        self.E = e.to(device).half() if device == "cuda" else e.float()
        self.codes = torch.from_numpy(codes.astype(np.int64)).to(device)

    def __len__(self):
        return len(self.pages)

    @torch.inference_mode()
    def page_scores(self, Q):
        """(b, dim) queries -> (b, n_pages) score of the best item of every page."""
        q = torch.as_tensor(Q, device=self.device).to(self.E.dtype)
        sc = (q @ self.E.T).float()
        out = torch.full((len(q), len(self.pages)), -1e4, device=self.device)
        return out.scatter_reduce_(1, self.codes.expand(len(q), -1), sc, reduce="amax")

    def search(self, Q, qids, k=TOP_K, batch=128):
        """-> {qid: [(page_id, score), ...]} best first."""
        res = {}
        for s in range(0, len(qids), batch):
            sc, ix = self.page_scores(Q[s:s + batch]).topk(k, dim=1)
            for qid, srow, irow in zip(qids[s:s + batch], sc.tolist(), ix.tolist()):
                res[qid] = [(self.pages[i], v) for i, v in zip(irow, srow)]
        return res


def load_text_index(device):
    ids = pd.read_parquet(EMB / "text_ids.parquet", columns=["doc_id", "chunk_idx"])
    return PageIndex(np.load(EMB / "text_emb.npy"), ids.doc_id, device, "text"), ids


def load_image_index(device, kinds=("page", "table", "image")):
    ids = pd.read_parquet(EMB / "image_ids.parquet")
    keep = ids.kind.isin(kinds).to_numpy()
    emb = np.load(EMB / "image_emb.npy")[keep]
    ids = ids[keep].reset_index(drop=True)
    return PageIndex(emb, ids.doc_id, device, "image:" + "+".join(kinds)), ids


# ----------------------------------------------------------------------------- fusion
def rrf(runs, weights=None, k=60, top=TOP_K):
    """Late fusion. runs = list of {qid: [(page, score)]}. score(page) = sum_w  w / (k + rank)."""
    weights = weights or [1.0] * len(runs)
    out = {}
    for qid in runs[0]:
        s = defaultdict(float)
        for run, w in zip(runs, weights):
            for r, (d, _) in enumerate(run.get(qid, []), 1):
                s[d] += w / (k + r)
        out[qid] = sorted(s.items(), key=lambda x: -x[1])[:top]
    return out


@torch.inference_mode()
def page_mean_vectors(index: PageIndex):
    """One vector per page = mean of its items (chunks / images), L2-normalised."""
    E = index.E.float()
    agg = torch.zeros((len(index), E.shape[1]), device=E.device).index_add_(0, index.codes, E)
    return F.normalize(agg, dim=-1)


class EarlyFusionIndex:
    """Early fusion: every page becomes ONE joint vector  [ text_vec ; image_vec ]  (768 + 768 = 1536 dims),
    the query becomes  [ w * sbert(q) ; (1 - w) * clip(q) ]  -> a single dot product in a single index.
    Pages without text / without an image get zeros for that half."""

    def __init__(self, text_index: PageIndex, image_index: PageIndex, device):
        pages = pd.Index(np.union1d(text_index.pages, image_index.pages))
        T = torch.zeros((len(pages), text_index.E.shape[1]), device=device)
        I = torch.zeros((len(pages), image_index.E.shape[1]), device=device)
        T[torch.as_tensor(pages.get_indexer(text_index.pages), device=device)] = page_mean_vectors(text_index)
        I[torch.as_tensor(pages.get_indexer(image_index.pages), device=device)] = page_mean_vectors(image_index)
        self.pages, self.J = np.asarray(pages), torch.cat([T, I], dim=1)    # (n_pages, 1536)

    @torch.inference_mode()
    def search(self, Qt, Qi, qids, w=0.5, k=TOP_K, batch=256):
        res = {}
        for s in range(0, len(qids), batch):
            q = torch.cat([w * torch.as_tensor(Qt[s:s + batch]), (1 - w) * torch.as_tensor(Qi[s:s + batch])], 1)
            sc, ix = (q.to(self.J.device).float() @ self.J.T).topk(k, dim=1)
            for qid, srow, irow in zip(qids[s:s + batch], sc.tolist(), ix.tolist()):
                res[qid] = [(self.pages[i], v) for i, v in zip(irow, srow)]
        return res


# ----------------------------------------------------------------------------- run files + scoring
def write_run(results, path, name):
    with open(path, "w", encoding="utf-8") as f:
        for qid, ranked in results.items():
            for r, (d, s) in enumerate(ranked, 1):
                f.write(f"{qid} Q0 {d} {r} {s:.4f} {name}\n")


def read_run(path):
    run = defaultdict(list)
    with open(path, encoding="utf-8") as f:
        for line in f:
            qid, _, d, _, s, _ = line.split()
            run[qid].append((d, float(s)))
    return dict(run)


def score(results, qrels, qids=None):
    """Same metrics as Phase 1/2 (ranx); questions with no result count as 0."""
    qids = list(qrels) if qids is None else list(qids)
    try:
        from ranx import Qrels, Run, evaluate
        qr = Qrels.from_dict({q: {d: 1 for d in qrels[q]} for q in qids})
        rn = Run.from_dict({q: ({d: s for d, s in results.get(q, [])} or {"no_result": 0.0}) for q in qids})
        return {m: float(v) for m, v in evaluate(qr, rn, METRICS).items()}
    except ImportError:                                   # same numbers for 1 relevant page per question
        rows = []
        for q in qids:
            ranked = [d for d, _ in results.get(q, [])]
            r = next((i for i, d in enumerate(ranked, 1) if d in qrels[q]), None)
            n_rel = len(qrels[q])
            rows.append({"precision@10": sum(d in qrels[q] for d in ranked[:10]) / 10,
                         "recall@10": sum(d in qrels[q] for d in ranked[:10]) / n_rel,
                         "recall@100": sum(d in qrels[q] for d in ranked[:100]) / n_rel,
                         "map": sum((sum(x in qrels[q] for x in ranked[:i]) / i)
                                    for i, d in enumerate(ranked, 1) if d in qrels[q]) / n_rel,
                         "mrr": 1 / r if r else 0.0,
                         "ndcg@10": sum(1 / math.log2(i + 1) for i, d in enumerate(ranked[:10], 1) if d in qrels[q])
                         / sum(1 / math.log2(i + 1) for i in range(1, min(n_rel, 10) + 1))})
        return pd.DataFrame(rows).mean().to_dict()


def rank_of(results, qid, qrels):
    """position of the first correct page (None = not in the top 100)."""
    for r, (d, _) in enumerate(results.get(qid, []), 1):
        if d in qrels[qid]:
            return r
    return None
