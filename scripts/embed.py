"""
Task 2 - Embeddings for Phase 2 (dense text) and Phase 5 (multimodal).

Input  (from prepare_data.py, --prepared, default <repo>/phase5_outputs/prepared)
  corpus.parquet, crops.parquet, qrels.parquet, pages/, crops/

What it does
  TEXT   clean OCR text (drop [TABLE]/[EQUATION] tags, |, $$, # headings) -> split each page
         into ~200-word chunks (50-word overlap) -> all-mpnet-base-v2 (fp16, normalized).
  IMAGE  every page render + every table/figure crop (crops smaller than --min-crop px dropped)
         -> CLIP ViT-L/14 image tower (fp16, normalized). DataLoader workers decode JPGs in parallel.
  EVAL   quick check on the shared eval/ questions (same as Phase 1/2): Recall@10 / MRR@10 at page level for
         SBERT text, CLIP (query text -> images), and an RRF fusion of the two.

Output (--out, default <repo>/phase5_outputs/emb)  - everything float16 + L2-normalized, so cosine = dot product
  text_emb.npy    (N_chunks, 768)   text_ids.parquet   row i -> chunk_id, doc_id, domain, chunk_idx, text
  image_emb.npy   (N_images, 768)   image_ids.parquet  row i -> image_id, doc_id, domain, kind, path
  config.json     models, dims, counts, chunking params, quick-eval numbers

Usage
  pip install -U sentence-transformers transformers torch pandas pyarrow pillow tqdm
  python scripts/embed.py                      # text + images + quick eval
  python scripts/embed.py --only text          # or --only images / --only eval
  python scripts/embed.py --force              # recompute even if outputs exist

Search-time helpers (import from this file):  encode_text_queries(), encode_clip_queries()
"""
import argparse
import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(it, **_):
        return it

Image.MAX_IMAGE_PIXELS = None
HERE = Path(__file__).resolve().parent
P5 = HERE.parent / "phase5_outputs"
TEXT_MODEL = "sentence-transformers/all-mpnet-base-v2"
CLIP_MODEL = "openai/clip-vit-large-patch14"


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ----------------------------------------------------------------------------- text
TAG_RE = re.compile(r"\[/?(TABLE|EQUATION)\]", re.IGNORECASE)


def clean_for_embedding(text):
    text = TAG_RE.sub(" ", text or "")
    text = text.replace("$$", " ").replace("|", " ")
    text = re.sub(r"^#+\s*", "", text, flags=re.MULTILINE)
    return re.sub(r"\s+", " ", text).strip()


def chunk_words(text, size, overlap):
    words = text.split()
    if not words:
        return []
    step = max(1, size - overlap)
    out = []
    for s in range(0, len(words), step):
        out.append(" ".join(words[s:s + size]))
        if s + size >= len(words):
            break
    return out


def load_sbert(name, device):
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(name, device=device)
    if device == "cuda":
        model.half()
    model.max_seq_length = 384
    return model


def encode_text_queries(model, queries, batch_size=256):
    return model.encode(list(queries), batch_size=batch_size, normalize_embeddings=True,
                        convert_to_numpy=True, show_progress_bar=False).astype(np.float32)


def embed_text(args):
    corpus = pd.read_parquet(args.prepared / "corpus.parquet", columns=["doc_id", "domain", "text"])
    rows = []
    for doc_id, domain, text in zip(corpus.doc_id, corpus.domain, corpus.text):
        for i, ch in enumerate(chunk_words(clean_for_embedding(text), args.chunk_words, args.chunk_overlap)):
            rows.append((f"{doc_id}::c{i}", doc_id, domain, i, ch))
    ids = pd.DataFrame(rows, columns=["chunk_id", "doc_id", "domain", "chunk_idx", "text"])
    log(f"text: {len(corpus):,} pages -> {len(ids):,} chunks "
        f"({ids.doc_id.nunique():,} pages have text) | model {args.text_model}")

    model = load_sbert(args.text_model, args.device)
    t0 = time.time()
    emb = model.encode(ids.text.tolist(), batch_size=args.text_batch, normalize_embeddings=True,
                       convert_to_numpy=True, show_progress_bar=True)
    log(f"text: encoded {len(ids):,} chunks in {time.time() - t0:.0f}s -> dim {emb.shape[1]}")
    np.save(args.out / "text_emb.npy", emb.astype(np.float16))
    ids.to_parquet(args.out / "text_ids.parquet", index=False)
    del model
    torch.cuda.empty_cache()
    return {"text_model": args.text_model, "text_dim": int(emb.shape[1]), "n_chunks": len(ids),
            "chunk_words": args.chunk_words, "chunk_overlap": args.chunk_overlap}


# ----------------------------------------------------------------------------- images (CLIP)
def load_clip(name, device):
    from transformers import CLIPImageProcessor, CLIPModel, CLIPTokenizer
    model = CLIPModel.from_pretrained(name).eval().to(device)
    if device == "cuda":
        model.half()
    return model, CLIPImageProcessor.from_pretrained(name), CLIPTokenizer.from_pretrained(name)


@torch.inference_mode()
def clip_image_features(model, pixel_values):
    # explicit towers + projection: stable across transformers versions
    pooled = model.vision_model(pixel_values=pixel_values).pooler_output
    return F.normalize(model.visual_projection(pooled).float(), dim=-1)


@torch.inference_mode()
def encode_clip_queries(model, tokenizer, queries, device):
    tok = tokenizer(list(queries), padding=True, truncation=True, max_length=77, return_tensors="pt").to(device)
    pooled = model.text_model(**tok).pooler_output
    return F.normalize(model.text_projection(pooled).float(), dim=-1).cpu().numpy()


class ImageFiles(Dataset):
    def __init__(self, paths, root, processor):
        self.paths, self.root, self.proc = list(paths), Path(root), processor

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        try:
            img, ok = Image.open(self.root / self.paths[i]).convert("RGB"), True
        except Exception:
            img, ok = Image.new("RGB", (224, 224)), False
        return self.proc(images=img, return_tensors="pt")["pixel_values"][0], ok


def embed_images(args):
    corpus = pd.read_parquet(args.prepared / "corpus.parquet", columns=["doc_id", "domain", "page_image"])
    crops = pd.read_parquet(args.prepared / "crops.parquet",
                            columns=["crop_id", "doc_id", "domain", "type", "path", "width", "height"])
    pages = corpus[corpus.page_image.fillna("") != ""]
    keep = crops[(crops.width >= args.min_crop) & (crops.height >= args.min_crop)]
    ids = pd.concat([
        pd.DataFrame({"image_id": pages.doc_id + "::page", "doc_id": pages.doc_id, "domain": pages.domain,
                      "kind": "page", "path": pages.page_image}),
        pd.DataFrame({"image_id": keep.crop_id, "doc_id": keep.doc_id, "domain": keep.domain,
                      "kind": keep.type, "path": keep.path}),
    ], ignore_index=True)
    log(f"images: {len(pages):,} pages + {len(keep):,} crops "
        f"({len(crops) - len(keep):,} crops < {args.min_crop}px dropped) | model {args.clip_model}")

    model, proc, _ = load_clip(args.clip_model, args.device)
    dl = DataLoader(ImageFiles(ids.path, args.prepared, proc), batch_size=args.img_batch,
                    num_workers=args.workers, pin_memory=args.device == "cuda", persistent_workers=False)
    dim = model.config.projection_dim
    emb = np.zeros((len(ids), dim), dtype=np.float16)
    ok_all = np.zeros(len(ids), dtype=bool)
    pos, t0 = 0, time.time()
    for px, ok in tqdm(dl, desc="CLIP images", mininterval=10):
        px = px.to(args.device, non_blocking=True)
        px = px.half() if args.device == "cuda" else px
        f = clip_image_features(model, px)
        emb[pos:pos + len(f)] = f.cpu().numpy().astype(np.float16)
        ok_all[pos:pos + len(f)] = ok.numpy()
        pos += len(f)
    log(f"images: encoded {len(ids):,} in {time.time() - t0:.0f}s "
        f"({len(ids) / max(time.time() - t0, 1e-6):.0f} img/s), unreadable: {(~ok_all).sum()}")

    np.save(args.out / "image_emb.npy", emb[ok_all])
    ids[ok_all].reset_index(drop=True).to_parquet(args.out / "image_ids.parquet", index=False)
    del model
    torch.cuda.empty_cache()
    return {"clip_model": args.clip_model, "image_dim": int(dim), "n_images": int(ok_all.sum()),
            "n_page_images": int((ids[ok_all].kind == "page").sum()), "min_crop": args.min_crop}


# ----------------------------------------------------------------------------- quick eval
def page_topk(q_emb, item_emb, item_doc_codes, n_docs, k, device, q_batch=128):
    """Score items, take max per page (doc_id), return top-k page indices per query."""
    E = torch.from_numpy(item_emb).to(device)
    E = E if device == "cuda" else E.float()
    codes = torch.from_numpy(item_doc_codes).to(device)
    out = []
    for s in range(0, len(q_emb), q_batch):
        q = torch.from_numpy(q_emb[s:s + q_batch]).to(device).to(E.dtype)
        sc = (q @ E.T).float()
        page = torch.full((len(q), n_docs), -1e4, device=device)
        page.scatter_reduce_(1, codes.expand(len(q), -1), sc, reduce="amax")
        out.append(page.topk(k, dim=1).indices.cpu().numpy())
    return np.concatenate(out)


def metrics(ranked_lists, gold_sets, k=10):
    r, mrr = 0.0, 0.0
    for ranked, gold in zip(ranked_lists, gold_sets):
        for i, d in enumerate(ranked[:k]):
            if d in gold:
                r += 1
                mrr += 1 / (i + 1)
                break
    n = max(len(gold_sets), 1)
    return {f"recall@{k}": round(r / n, 4), f"mrr@{k}": round(mrr / n, 4)}


def rrf(list_a, list_b, k=60):
    score = {}
    for lst in (list_a, list_b):
        for rank, d in enumerate(lst):
            score[d] = score.get(d, 0.0) + 1.0 / (k + rank + 1)
    return sorted(score, key=score.get, reverse=True)


def quick_eval(args):
    # the shared, fixed evaluation set of Phase 1/2 (eval/, 300 questions per domain, seed 42)
    from mm_utils import load_eval, trec_id
    qs, qrels = load_eval()
    qs = qs.assign(gold=qs.qid.map(qrels))
    if args.eval_queries < len(qs):
        qs = qs.head(args.eval_queries)
    log(f"eval: {len(qs):,} questions from eval/ (page-level, max over chunks/crops)")
    res, K = {}, 100

    t_ids = pd.read_parquet(args.out / "text_ids.parquet", columns=["doc_id"])
    t_codes, t_docs = pd.factorize(t_ids.doc_id.map(trec_id))         # page ids in the eval/ format
    sbert = load_sbert(args.text_model, args.device)
    t_top = page_topk(encode_text_queries(sbert, qs["query"]), np.load(args.out / "text_emb.npy"),
                      t_codes.astype(np.int64), len(t_docs), K, args.device)
    text_rank = [[t_docs[i] for i in row] for row in t_top]
    res["sbert_text"] = metrics(text_rank, qs.gold)
    del sbert

    i_ids = pd.read_parquet(args.out / "image_ids.parquet", columns=["doc_id"])
    i_codes, i_docs = pd.factorize(i_ids.doc_id.map(trec_id))
    clip, _, tok = load_clip(args.clip_model, args.device)
    i_top = page_topk(encode_clip_queries(clip, tok, qs["query"], args.device), np.load(args.out / "image_emb.npy"),
                      i_codes.astype(np.int64), len(i_docs), K, args.device)
    img_rank = [[i_docs[i] for i in row] for row in i_top]
    res["clip_image"] = metrics(img_rank, qs.gold)
    del clip

    res["rrf_fusion"] = metrics([rrf(a, b) for a, b in zip(text_rank, img_rank)], qs.gold)
    for name, m in res.items():
        log(f"eval: {name:12s} {m}")
    torch.cuda.empty_cache()
    return {"quick_eval": {"n_queries": len(qs), **res}}


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prepared", type=Path, default=P5 / "prepared")
    ap.add_argument("--out", type=Path, default=P5 / "emb")
    ap.add_argument("--only", choices=["all", "text", "images", "eval"], default="all")
    ap.add_argument("--force", action="store_true", help="recompute even if outputs exist")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--text-model", default=TEXT_MODEL)
    ap.add_argument("--clip-model", default=CLIP_MODEL)
    ap.add_argument("--chunk-words", type=int, default=200)
    ap.add_argument("--chunk-overlap", type=int, default=50)
    ap.add_argument("--text-batch", type=int, default=512)
    ap.add_argument("--img-batch", type=int, default=256)
    ap.add_argument("--workers", type=int, default=32, help="DataLoader workers decoding images")
    ap.add_argument("--min-crop", type=int, default=100, help="drop crops smaller than this (px, either side)")
    ap.add_argument("--eval-queries", type=int, default=2100, help="questions from eval/ (0 = skip quick eval)")
    args = ap.parse_args()

    args.prepared, args.out = args.prepared.resolve(), args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    cfg_path = args.out / "config.json"
    cfg = json.loads(cfg_path.read_text()) if cfg_path.exists() else {}
    log(f"device={args.device} | prepared={args.prepared} | out={args.out}")
    if args.device == "cuda":
        log(f"GPU: {torch.cuda.get_device_name(0)}")
    t0 = time.time()

    if args.only in ("all", "text"):
        if (args.out / "text_emb.npy").exists() and not args.force:
            log("text: text_emb.npy exists, skipping (use --force)")
        else:
            cfg.update(embed_text(args))
            cfg_path.write_text(json.dumps(cfg, indent=2))

    if args.only in ("all", "images"):
        if (args.out / "image_emb.npy").exists() and not args.force:
            log("images: image_emb.npy exists, skipping (use --force)")
        else:
            cfg.update(embed_images(args))
            cfg_path.write_text(json.dumps(cfg, indent=2))

    if args.only in ("all", "eval") and args.eval_queries > 0:
        cfg.update(quick_eval(args))
        cfg_path.write_text(json.dumps(cfg, indent=2))

    log(f"done in {(time.time() - t0) / 60:.1f} min -> {args.out}")
    for f in sorted(args.out.iterdir()):
        log(f"  {f.name:20s} {f.stat().st_size / 1e6:8.1f} MB")


if __name__ == "__main__":
    main()
