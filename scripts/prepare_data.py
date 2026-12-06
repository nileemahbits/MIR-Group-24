"""
Task 1 - Data preparation for Phase 5 (all 7 MMDocIR domains).

What it does
  1. DOWNLOAD  all 7 domains of MMDocIR/MMDocIR_Train_Dataset in parallel
               (parquet = page images + layout boxes, jsonl = queries + relevant pages).
               Files already on disk are skipped.
  2. TEXT      reads the OCR text straight out of extracted_data.zip (repo root),
               no OCR is re-run.
  3. CROP      every page -> a resized page render  + one crop per `table` / `image` box
               (boxes are in PDF points, scaled to pixels using page_size).
               Uses a multiprocessing pool on all CPU cores. A domain starts cropping as soon
               as its download finishes, while the other domains are still downloading.
  4. LINK      every page and every crop gets  doc_id = "<domain>::<file_name>::<page>",
               which is the same key as the OCR text and the qrels.
               Table crops also get their own OCR text: the Nth table box in reading order
               is matched to the Nth [TABLE]...[/TABLE] block (only when the counts agree).

Output  (--out, default <repo>/phase5_outputs/prepared)
  corpus.parquet   one row per page : doc_id, domain, file_name, page, text, page_image, n_table, n_image ...
  crops.parquet    one row per crop : crop_id, doc_id, type, bbox_px, path, table_text, text_link ...
  qrels.parquet    qid, domain, query, doc_id, label (1 = relevant page, 0 = hard negative)
  pages/<domain>/*.jpg , crops/<domain>/*.jpg
  meta/            per-domain parts + <domain>.done.json stats (lets a re-run resume)

Usage
  pip install -U huggingface_hub hf_transfer pyarrow pandas pillow tqdm
  export HF_TOKEN=hf_...                                            # optional, much faster downloads
  python scripts/prepare_data.py                                   # everything, all cores
  python scripts/prepare_data.py --workers 60 --delete-parquet
  python scripts/prepare_data.py --domains TAT-DQA --limit 200     # quick test
"""
import argparse
import hashlib
import io
import json
import os
import re
import shutil
import sys
import threading
import time
import zipfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from multiprocessing import Pool
from pathlib import Path

# Hugging Face token: read from the environment only (export HF_TOKEN=hf_... before running).
# Never write a real token into this file - it is committed to git.

# Fast HF downloads: new hubs use the Xet backend (hf_xet); older ones use hf_transfer.
os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")
try:
    import hf_xet  # noqa: F401
except ImportError:
    try:
        import hf_transfer  # noqa: F401
        os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
    except ImportError:
        pass

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from PIL import Image

try:
    from tqdm import tqdm
except ImportError:  # minimal fallback
    def tqdm(it, **_):
        return it

Image.MAX_IMAGE_PIXELS = None

REPO_ID = "MMDocIR/MMDocIR_Train_Dataset"
DOMAINS = ["TAT-DQA", "DUDE", "MP-DocVQA", "SlideVQA", "ArxivQA", "SciQAG", "Wiki-ss"]
DEFAULT_CROP_TYPES = ["table", "image", "figure", "chart"]
TABLE_RE = re.compile(r"\[TABLE\](.*?)\[/TABLE\]", re.DOTALL)
HERE = Path(__file__).resolve().parent
REPO = HERE.parent


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ----------------------------------------------------------------------------- download
def hf_files(domain):
    return [f"annotations_top1_negative/{domain}_train.jsonl", f"parquet/{domain}_filter.parquet"]


def download_domain(domain, data_dir: Path):
    from huggingface_hub import hf_hub_download

    for rel in hf_files(domain):
        if (data_dir / rel).exists():  # hf writes to a temp file first, so existing == complete
            continue
        t0 = time.time()
        hf_hub_download(REPO_ID, rel, repo_type="dataset", local_dir=data_dir,
                        token=os.environ.get("HF_TOKEN") or None)
        size = (data_dir / rel).stat().st_size / 1e9
        log(f"downloaded {rel} ({size:.2f} GB in {time.time() - t0:.0f}s)")
    return domain


# ----------------------------------------------------------------------------- OCR text
def load_ocr(zip_path: Path, domain):
    """(file_name, page) -> OCR text, read directly from the zip (no extraction needed)."""
    with zipfile.ZipFile(zip_path) as zf:
        names = [n for n in zf.namelist()
                 if n.endswith(f"/{domain}_extracted_corpus.parquet") or n == f"{domain}_extracted_corpus.parquet"]
        names = [n for n in names if "checkpoint" not in n]
        if not names:
            log(f"WARNING: no OCR text for {domain} in {zip_path.name}")
            return {}
        df = pd.read_parquet(io.BytesIO(zf.read(names[0])))
    df = df.dropna(subset=["page"])
    return {(str(f), int(p)): (t if isinstance(t, str) else "")
            for f, p, t in zip(df["file_name"], df["page"], df["text"])}


# ----------------------------------------------------------------------------- worker side
CFG = None


def _init_worker(cfg):
    global CFG
    CFG = cfg
    os.environ["OMP_NUM_THREADS"] = "1"


def safe_name(name):
    s = re.sub(r"[^\w.\-]+", "_", name)[:150]
    if s != name:
        s += "_" + hashlib.md5(name.encode()).hexdigest()[:6]
    return s


def to_box(bbox):
    """[x1,y1,x2,y2] or polygon [x1,y1,x2,y2,...] -> (x1,y1,x2,y2) in PDF points."""
    if bbox is None:
        return None
    a = np.asarray(bbox, dtype=float).ravel()
    if a.size == 4:
        x1, y1, x2, y2 = a
    elif a.size >= 8:
        xs, ys = a[0::2], a[1::2]
        x1, y1, x2, y2 = xs.min(), ys.min(), xs.max(), ys.max()
    else:
        return None
    return min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)


def save_jpg(img, path: Path, max_side, quality):
    if max_side and max(img.size) > max_side:
        img = img.copy()
        img.thumbnail((max_side, max_side), Image.BICUBIC)
    img.save(path, "JPEG", quality=quality)
    return img.size


def process_page(task):
    """Decode one page, save the page render + table/figure crops. Returns small metadata only."""
    domain, fname, page, img_bytes, page_size, layouts, table_texts = task
    c = CFG
    out = Path(c["out"])
    doc_id = f"{domain}::{fname}::{page}"
    rec = {"doc_id": doc_id, "domain": domain, "file_name": fname, "page": page,
           "page_image": "", "width": 0, "height": 0, "error": "",
           "layout_types": json.dumps(Counter((l.get("type") or "?") for l in (layouts or [])))}
    try:
        img = Image.open(io.BytesIO(img_bytes))
        img.load()
        img = img.convert("RGB")
    except Exception as e:  # corrupt image -> keep the page (text still usable), no crops
        rec["error"] = f"decode: {e}"
        return rec, []

    W, H = img.size
    rec["width"], rec["height"] = W, H
    sx = sy = 1.0
    if page_size is not None and len(page_size) >= 2 and page_size[0] and page_size[1]:
        sx, sy = W / float(page_size[0]), H / float(page_size[1])

    stem = f"{safe_name(fname)}_p{page}"
    page_rel = f"pages/{domain}/{stem}.jpg"
    try:
        save_jpg(img, out / page_rel, c["page_max"], 90)
        rec["page_image"] = page_rel
    except Exception as e:
        rec["error"] = f"page save: {e}"

    # boxes to crop, in the same reading order the OCR extractor used: (row of 20pt, x1)
    boxes = []
    for l in layouts or []:
        t = (l.get("type") or "").lower()
        if t in c["crop_types"]:
            b = to_box(l.get("bbox"))
            if b is not None:
                boxes.append((t, b))
    boxes.sort(key=lambda tb: (round(tb[1][1] / 20.0), tb[1][0]))

    n_tables = sum(1 for t, _ in boxes if t == "table")
    link_tables = n_tables > 0 and n_tables == len(table_texts)

    crops, per_type, table_i = [], Counter(), -1
    pad, min_px = c["pad"], c["min_px"]
    for t, (x1, y1, x2, y2) in boxes:
        if t == "table":
            table_i += 1
        X1, Y1 = max(0, int(x1 * sx) - pad), max(0, int(y1 * sy) - pad)
        X2, Y2 = min(W, int(np.ceil(x2 * sx)) + pad), min(H, int(np.ceil(y2 * sy)) + pad)
        if X2 - X1 < min_px or Y2 - Y1 < min_px:
            continue
        k = per_type[t]
        per_type[t] += 1
        rel = f"crops/{domain}/{stem}_{t}{k}.jpg"
        try:
            cw, ch = save_jpg(img.crop((X1, Y1, X2, Y2)), out / rel, c["crop_max"], 95)
        except Exception as e:
            rec["error"] += f" crop {t}{k}: {e}"
            continue
        linked = t == "table" and link_tables
        crops.append({
            "crop_id": f"{doc_id}::{t}{k}", "doc_id": doc_id, "domain": domain,
            "file_name": fname, "page": page, "type": t, "index": k,
            "bbox_px": [X1, Y1, X2, Y2], "bbox_rel": [X1 / W, Y1 / H, X2 / W, Y2 / H],
            "path": rel, "width": cw, "height": ch,
            "table_text": table_texts[table_i].strip() if linked else "",
            "text_link": "table_block" if linked else "page",
        })
    rec["n_table"] = per_type.get("table", 0)
    rec["n_image"] = sum(v for k, v in per_type.items() if k != "table")
    return rec, crops


# ----------------------------------------------------------------------------- main side
def process_domain(domain, args, pool):
    meta = args.out / "meta"
    done_file = meta / f"{domain}.done.json"
    if done_file.exists() and not args.limit:
        log(f"{domain}: already processed, skipping")
        return json.loads(done_file.read_text())

    t0 = time.time()
    pq_path = args.data_dir / f"parquet/{domain}_filter.parquet"
    ocr = load_ocr(args.zip, domain)
    log(f"{domain}: {len(ocr):,} OCR pages loaded, cropping with {args.workers} workers ...")
    for sub in ("pages", "crops"):
        (args.out / sub / domain).mkdir(parents=True, exist_ok=True)

    pf = pq.ParquetFile(pq_path)
    cols = [c for c in ["file_name", "page", "image", "page_size", "layouts"] if c in pf.schema_arrow.names]
    total = pf.metadata.num_rows if not args.limit else min(args.limit, pf.metadata.num_rows)
    in_flight = threading.Semaphore(args.workers * 4)  # bounds RAM: only ~4 pages per worker queued
    dupes = [0]

    def tasks():
        seen, n = set(), 0
        for batch in pf.iter_batches(batch_size=32, columns=cols):
            for r in batch.to_pylist():
                key = (str(r["file_name"]), int(r["page"]))
                if key in seen:
                    dupes[0] += 1
                    continue
                seen.add(key)
                in_flight.acquire()
                yield (domain, key[0], key[1], r["image"], r.get("page_size"), r.get("layouts"),
                       TABLE_RE.findall(ocr.get(key, "")))
                n += 1
                if args.limit and n >= args.limit:
                    return

    pages, crops, errors = [], [], 0
    for rec, cr in tqdm(pool.imap_unordered(process_page, tasks(), chunksize=1),
                        total=total, desc=domain, mininterval=5):
        in_flight.release()
        rec["text"] = ocr.get((rec["file_name"], rec["page"]), "")
        pages.append(rec)
        crops.extend(cr)
        errors += bool(rec["error"])

    pages_df = pd.DataFrame(pages).sort_values(["file_name", "page"])
    crops_df = pd.DataFrame(crops)
    pages_df.to_parquet(meta / f"{domain}_pages.parquet", index=False)
    crops_df.to_parquet(meta / f"{domain}_crops.parquet", index=False)

    layout_counts = Counter()
    for s in pages_df["layout_types"]:
        layout_counts.update(json.loads(s))
    stats = {
        "domain": domain, "pages": len(pages_df), "duplicate_rows_skipped": dupes[0],
        "pages_with_text": int((pages_df["text"].str.len() > 0).sum()),
        "pages_with_errors": errors,
        "crops": len(crops_df),
        "crops_by_type": crops_df["type"].value_counts().to_dict() if len(crops_df) else {},
        "tables_linked_to_ocr": int((crops_df["text_link"] == "table_block").sum()) if len(crops_df) else 0,
        "layout_types_in_parquet": dict(layout_counts),
        "seconds": round(time.time() - t0, 1),
    }
    if not args.limit:
        done_file.write_text(json.dumps(stats, indent=2))
    log(f"{domain}: done -> {json.dumps(stats)}")

    if args.delete_parquet and not args.limit:
        pq_path.unlink(missing_ok=True)
        log(f"{domain}: deleted {pq_path.name} to free disk")
    return stats


def build_qrels(args, domains):
    rows = []
    for d in domains:
        path = args.data_dir / f"annotations_top1_negative/{d}_train.jsonl"
        if not path.exists():
            log(f"WARNING: missing {path}")
            continue
        with open(path, encoding="utf-8") as f:
            for line in f:
                q = json.loads(line)
                qid = f"{d}::{q['query_id']}"
                for label, key in ((1, "positive_passages"), (0, "negative_passages")):
                    for p in q.get(key) or []:
                        rows.append({"qid": qid, "domain": d, "query": q["query"],
                                     "doc_id": f"{d}::{p['doc_name']}::{int(p['page_id'])}", "label": label})
    return pd.DataFrame(rows)


def combine(args, domains):
    meta = args.out / "meta"
    parts = lambda kind: [pd.read_parquet(p) for d in domains
                          if (p := meta / f"{d}_{kind}.parquet").exists()]
    corpus = pd.concat(parts("pages"), ignore_index=True)
    crop_parts = [p for p in parts("crops") if len(p)]
    crops = pd.concat(crop_parts, ignore_index=True) if crop_parts else pd.DataFrame()
    qrels = build_qrels(args, domains)
    if len(qrels):
        qrels["in_corpus"] = qrels["doc_id"].isin(set(corpus["doc_id"]))

    corpus.to_parquet(args.out / "corpus.parquet", index=False)
    crops.to_parquet(args.out / "crops.parquet", index=False)
    qrels.to_parquet(args.out / "qrels.parquet", index=False)

    log("=" * 70)
    log(f"corpus.parquet : {len(corpus):,} pages ({(corpus['text'].str.len() > 0).mean():.1%} with OCR text)")
    if len(crops):
        log(f"crops.parquet  : {len(crops):,} crops {crops['type'].value_counts().to_dict()}")
    if len(qrels):
        pos = qrels[qrels.label == 1]
        log(f"qrels.parquet  : {pos.qid.nunique():,} queries, positives found in corpus: {pos.in_corpus.mean():.1%}")
    log(f"output folder  : {args.out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", type=Path, default=REPO / "data", help="where the HF files go / already are")
    ap.add_argument("--zip", type=Path, default=REPO / "extracted_data.zip", help="OCR text zip")
    ap.add_argument("--out", type=Path, default=REPO / "phase5_outputs" / "prepared")
    ap.add_argument("--domains", nargs="+", default=DOMAINS, choices=DOMAINS)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--download-threads", type=int, default=7)
    ap.add_argument("--skip-download", action="store_true")
    ap.add_argument("--delete-parquet", action="store_true", help="delete each big parquet once processed")
    ap.add_argument("--crop-types", nargs="+", default=DEFAULT_CROP_TYPES)
    ap.add_argument("--page-max", type=int, default=1024, help="max side of saved page render (0 = full size)")
    ap.add_argument("--crop-max", type=int, default=2048, help="max side of saved crops (0 = full size)")
    ap.add_argument("--pad", type=int, default=4, help="pixels of padding around each crop")
    ap.add_argument("--min-px", type=int, default=24, help="skip crops smaller than this")
    ap.add_argument("--limit", type=int, default=0, help="only N pages per domain (testing)")
    args = ap.parse_args()

    args.data_dir, args.out, args.zip = args.data_dir.resolve(), args.out.resolve(), args.zip.resolve()
    if not args.zip.exists():
        sys.exit(f"OCR zip not found: {args.zip}  (pass --zip)")
    args.data_dir.mkdir(parents=True, exist_ok=True)
    (args.out / "meta").mkdir(parents=True, exist_ok=True)

    if os.environ.get("HF_TOKEN"):
        try:
            from huggingface_hub import whoami
            log(f"HF login OK as: {whoami(token=os.environ['HF_TOKEN'])['name']}")
        except Exception as e:
            log(f"WARNING: HF token rejected ({e.__class__.__name__}) - downloads will be anonymous/slow")

    free = shutil.disk_usage(args.data_dir).free / 1e9
    log(f"free disk at {args.data_dir}: {free:.0f} GB | workers={args.workers} | "
        f"fast download={'xet' if 'hf_xet' in sys.modules else 'hf_transfer' if 'hf_transfer' in sys.modules else 'off'}"
        f" | HF token={'yes' if os.environ.get('HF_TOKEN') else 'no (anonymous, may be throttled)'}")
    if not args.skip_download and free < 60:
        log("WARNING: < 60 GB free; full download is ~49 GB. Consider --delete-parquet.")

    cfg = {"out": str(args.out), "crop_types": set(t.lower() for t in args.crop_types),
           "page_max": args.page_max, "crop_max": args.crop_max, "pad": args.pad, "min_px": args.min_px}

    t0 = time.time()
    with Pool(args.workers, initializer=_init_worker, initargs=(cfg,)) as pool:
        if args.skip_download:
            for d in args.domains:
                process_domain(d, args, pool)
        else:
            # download all domains concurrently; crop each one as soon as it lands
            with ThreadPoolExecutor(args.download_threads) as ex:
                futs = {ex.submit(download_domain, d, args.data_dir): d for d in args.domains}
                for fut in as_completed(futs):
                    d = futs[fut]
                    try:
                        fut.result()
                    except Exception as e:
                        log(f"ERROR downloading {d}: {e}")
                        continue
                    process_domain(d, args, pool)

    combine(args, args.domains)
    log(f"total time: {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
