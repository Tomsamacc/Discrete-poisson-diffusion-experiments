"""Fixed splits for the section-15 datasets that are already on disk.

20 Newsgroups: official by-date split, train-only vocabulary, raw counts.
Dentate Gyrus: spliced+unspliced counts, 80/20 cell split, 2344/586.
OneK1K: donor-disjoint split, 3000 HVGs fit on train donors only.
"""

import hashlib
import json
from pathlib import Path

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer

from bench.common import atomic_json


SPLIT_SEED = 20261125
BOW_ROOT = Path("/home/tomsama/scratch/itdpdm/datasets/bow/20newsgroups")
DG_H5 = Path("/home/tomsama/scratch/itdpdm/datasets/scrna/dentate_gyrus/dentategyrus_scv.h5ad")
ONEK_H5 = Path("/home/tomsama/scratch/itdpdm/datasets/scrna/onek1k/onek1k_cellxgene.h5ad")
OUT = Path("/home/tomsama/scratch/itdpdm/datasets/processed_later")


def sha_bytes(arr):
    h = hashlib.sha256()
    flat = np.ascontiguousarray(arr)
    step = 1 << 26
    view = memoryview(flat.view(np.uint8).reshape(-1))
    for i in range(0, view.nbytes, step):
        h.update(view[i : i + step])
    return h.hexdigest()


def read_docs_from_tar(tar_path, split_name):
    import tarfile

    texts = []
    labels = []
    prefix = f"20news-bydate-{split_name}/"
    with tarfile.open(tar_path, "r:gz") as handle:
        for member in handle:
            if not member.isfile() or not member.name.startswith(prefix):
                continue
            parts = member.name.split("/")
            if len(parts) < 3:
                continue
            raw = handle.extractfile(member).read().decode("latin1", errors="ignore")
            texts.append(raw)
            labels.append(parts[1])
    return texts, np.asarray(labels)


def prepare_20news():
    dest = OUT / "20newsgroups"
    if (dest / "manifest.json").is_file():
        print("skip 20news", flush=True)
        return
    archive = BOW_ROOT / "20news-bydate.tar.gz"
    train_text, train_y = read_docs_from_tar(archive, "train")
    test_text, test_y = read_docs_from_tar(archive, "test")
    vectorizer = CountVectorizer(
        lowercase=True,
        stop_words="english",
        max_features=2000,
        min_df=5,
        token_pattern=r"(?u)\b[a-zA-Z]{2,}\b",
        dtype=np.float64,
    )
    x_train = vectorizer.fit_transform(train_text)
    x_test = vectorizer.transform(test_text)
    keep_train = np.asarray(x_train.sum(1)).ravel() >= 5
    keep_test = np.asarray(x_test.sum(1)).ravel() >= 5
    x_train = x_train[keep_train].astype(np.int32)
    x_test = x_test[keep_test].astype(np.int32)
    dest.mkdir(parents=True, exist_ok=True)
    sparse.save_npz(dest / "x_train.npz", x_train)
    sparse.save_npz(dest / "x_test.npz", x_test)
    np.save(dest / "y_train.npy", train_y[keep_train])
    np.save(dest / "y_test.npy", test_y[keep_test])
    vocab = np.asarray(vectorizer.get_feature_names_out())
    np.save(dest / "vocab.npy", vocab)
    atomic_json(
        dest / "manifest.json",
        {
            "dataset": "20newsgroups",
            "protocol": "bydate_split_train_vocab_raw_counts",
            "max_features": 2000,
            "min_df": 5,
            "min_tokens": 5,
            "n_train": int(x_train.shape[0]),
            "n_test": int(x_test.shape[0]),
            "n_features": int(x_train.shape[1]),
            "train_nnz": int(x_train.nnz),
            "test_nnz": int(x_test.nnz),
            "vocab_sha256": sha_bytes(vocab.astype("U")),
        },
    )
    print({"20news_train": x_train.shape, "20news_test": x_test.shape}, flush=True)


def csr_from_group(group, shape):
    return sparse.csr_matrix(
        (group["data"][:], group["indices"][:], group["indptr"][:]),
        shape=shape,
    )


def prepare_dentate():
    import h5py

    dest = OUT / "dentate_gyrus"
    if (dest / "manifest.json").is_file():
        print("skip dentate", flush=True)
        return
    with h5py.File(DG_H5, "r") as handle:
        n_cells = int(handle["obs"].shape[0])
        n_genes = int(handle["var"].shape[0])
        shape = (n_cells, n_genes)
        counts = csr_from_group(handle["layers"]["spliced"], shape) + csr_from_group(handle["layers"]["unspliced"], shape)
        age_code = np.asarray(handle["obs"]["age(days)"][:], dtype=np.int16)
        ages = np.asarray(handle["uns"]["age(days)_categories"][:])
        genes = np.asarray([x.decode() if isinstance(x, bytes) else str(x) for x in handle["var"]["index"][:]])
    counts = np.rint(counts.toarray()).astype(np.int32)
    rng = np.random.default_rng(SPLIT_SEED)
    order = rng.permutation(n_cells)
    n_train = 2344
    train_idx = np.sort(order[:n_train])
    test_idx = np.sort(order[n_train:])
    if test_idx.size != 586:
        raise SystemExit(f"dentate test size {test_idx.size}")
    dest.mkdir(parents=True, exist_ok=True)
    np.save(dest / "x_train.npy", counts[train_idx])
    np.save(dest / "x_test.npy", counts[test_idx])
    np.save(dest / "age_train.npy", ages[age_code[train_idx]].astype(str))
    np.save(dest / "age_test.npy", ages[age_code[test_idx]].astype(str))
    np.save(dest / "genes.npy", genes)
    atomic_json(
        dest / "manifest.json",
        {
            "dataset": "dentate_gyrus",
            "protocol": "spliced_plus_unspliced_random_80_20",
            "split_seed": SPLIT_SEED,
            "n_train": int(train_idx.size),
            "n_test": int(test_idx.size),
            "n_genes": int(n_genes),
            "source": str(DG_H5),
        },
    )
    print({"dentate_train": int(train_idx.size), "dentate_test": int(test_idx.size)}, flush=True)


def categorical_codes(group):
    categories = np.asarray([x.decode() if isinstance(x, bytes) else str(x) for x in group["categories"][:]])
    codes = np.asarray(group["codes"][:], dtype=np.int32)
    return categories, codes


def categorical_values(group):
    categories, codes = categorical_codes(group)
    names = np.empty(codes.shape[0], dtype=object)
    valid = codes >= 0
    names[~valid] = ""
    names[valid] = categories[codes[valid]]
    return names.astype(str)


def hvg_genes(handle, train_mask, n_genes, n_top=3000):
    data_ds = handle["X"]["data"]
    idx_ds = handle["X"]["indices"]
    indptr = np.asarray(handle["X"]["indptr"][:], dtype=np.int64)
    sum_x = np.zeros(n_genes, dtype=np.float64)
    sum_x2 = np.zeros(n_genes, dtype=np.float64)
    n_used = 0
    step = 2000
    n_cells = train_mask.size
    for row0 in range(0, n_cells, step):
        row1 = min(n_cells, row0 + step)
        a = int(indptr[row0])
        b = int(indptr[row1])
        if a == b:
            continue
        indices = np.asarray(idx_ds[a:b], dtype=np.int32)
        values = np.asarray(data_ds[a:b], dtype=np.float64)
        ptr = indptr[row0 : row1 + 1] - a
        for local, cell in enumerate(range(row0, row1)):
            if not train_mask[cell]:
                continue
            sl = slice(int(ptr[local]), int(ptr[local + 1]))
            genes = indices[sl]
            counts = values[sl]
            library = float(counts.sum())
            if library <= 0:
                continue
            logged = np.log1p(counts / library * 1e4)
            sum_x[genes] += logged
            sum_x2[genes] += logged * logged
            n_used += 1
        if row0 % 100000 == 0:
            print({"hvg_rows": row0, "used": n_used}, flush=True)
    mean = sum_x / max(n_used, 1)
    var = np.maximum(sum_x2 / max(n_used, 1) - mean * mean, 0.0)
    var[sum_x == 0] = -1.0
    chosen = np.argsort(var)[-n_top:]
    return np.sort(chosen.astype(np.int32)), int(n_used)


def extract_splits(handle, masks, columns):
    data_ds = handle["X"]["data"]
    idx_ds = handle["X"]["indices"]
    indptr = np.asarray(handle["X"]["indptr"][:], dtype=np.int64)
    n_genes = int(columns.size)
    n_all = int(masks[0].size)
    lookup = np.full(int(handle["var"]["_index"].shape[0]), -1, dtype=np.int32)
    lookup[columns] = np.arange(n_genes, dtype=np.int32)
    nnz = [0 for _ in masks]
    row_nnz = [np.zeros(int(mask.sum()), dtype=np.int32) for mask in masks]
    seen = [0 for _ in masks]
    step = 4000
    for row0 in range(0, n_all, step):
        row1 = min(n_all, row0 + step)
        a = int(indptr[row0])
        b = int(indptr[row1])
        indices = np.asarray(idx_ds[a:b], dtype=np.int32) if b > a else np.empty(0, np.int32)
        ptr = indptr[row0 : row1 + 1] - a
        mapped = lookup[indices] if indices.size else np.empty(0, np.int32)
        for local, cell in enumerate(range(row0, row1)):
            cols = mapped[int(ptr[local]) : int(ptr[local + 1])]
            count = int(np.count_nonzero(cols >= 0))
            for split, mask in enumerate(masks):
                if mask[cell]:
                    row_nnz[split][seen[split]] = count
                    nnz[split] += count
                    seen[split] += 1
        if row0 % 200000 == 0:
            print({"count_rows": row0, "nnz": nnz}, flush=True)
    data = [np.empty(n, dtype=np.int32) for n in nnz]
    cols = [np.empty(n, dtype=np.int32) for n in nnz]
    hist = np.zeros((n_genes, 501), dtype=np.int32)
    cursor = [0 for _ in masks]
    seen = [0 for _ in masks]
    for row0 in range(0, n_all, step):
        row1 = min(n_all, row0 + step)
        a = int(indptr[row0])
        b = int(indptr[row1])
        indices = np.asarray(idx_ds[a:b], dtype=np.int32) if b > a else np.empty(0, np.int32)
        values = np.asarray(data_ds[a:b]) if b > a else np.empty(0, np.float32)
        ptr = indptr[row0 : row1 + 1] - a
        mapped = lookup[indices] if indices.size else np.empty(0, np.int32)
        for local, cell in enumerate(range(row0, row1)):
            sl = slice(int(ptr[local]), int(ptr[local + 1]))
            mapped_row = mapped[sl]
            keep = mapped_row >= 0
            if not np.any(keep):
                for split, mask in enumerate(masks):
                    if mask[cell]:
                        seen[split] += 1
                continue
            gene_ids = mapped_row[keep].astype(np.int32, copy=False)
            counts = np.maximum(np.rint(values[sl][keep]), 0).astype(np.int32, copy=False)
            for split, mask in enumerate(masks):
                if not mask[cell]:
                    continue
                start = cursor[split]
                stop = start + int(gene_ids.size)
                data[split][start:stop] = counts
                cols[split][start:stop] = gene_ids
                cursor[split] = stop
                seen[split] += 1
                if split == 0:
                    np.add.at(hist, (gene_ids, np.minimum(counts, 500)), 1)
        if row0 % 200000 == 0:
            print({"fill_rows": row0, "cursor": cursor}, flush=True)
    matrices = []
    for split, mask in enumerate(masks):
        indptr_out = np.zeros(int(mask.sum()) + 1, dtype=np.int64)
        np.cumsum(row_nnz[split], out=indptr_out[1:])
        matrices.append(sparse.csr_matrix((data[split], cols[split], indptr_out), shape=(int(mask.sum()), n_genes)))
    scale = np.ones(n_genes, dtype=np.float32)
    cdf = np.cumsum(hist, axis=1)
    totals = cdf[:, -1]
    for gene in range(n_genes):
        total = int(totals[gene])
        if total <= 0:
            continue
        target = max(1, int(np.ceil(0.99 * total)))
        scale[gene] = float(max(1, int(np.searchsorted(cdf[gene], target, side="left"))))
    return matrices, scale


def prepare_onek1k():
    import h5py

    dest = OUT / "onek1k"
    if (dest / "manifest.json").is_file():
        print("skip onek1k", flush=True)
        return
    with h5py.File(ONEK_H5, "r") as handle:
        donors, codes = categorical_codes(handle["obs"]["donor_id"])
        n_genes = int(handle["var"]["_index"].shape[0])
        gene_names = categorical_values(handle["var"]["feature_name"])
        rng = np.random.default_rng(SPLIT_SEED)
        donor_ids = np.arange(donors.size)
        rng.shuffle(donor_ids)
        n_test = int(round(0.2 * donors.size))
        n_val = int(round(0.1 * (donors.size - n_test)))
        test_donors = set(donor_ids[:n_test].tolist())
        val_donors = set(donor_ids[n_test : n_test + n_val].tolist())
        train_donors = set(donor_ids[n_test + n_val :].tolist())
        train_mask = np.fromiter((int(c) in train_donors for c in codes), dtype=bool, count=codes.size)
        val_mask = np.fromiter((int(c) in val_donors for c in codes), dtype=bool, count=codes.size)
        test_mask = np.fromiter((int(c) in test_donors for c in codes), dtype=bool, count=codes.size)
        print({"donors": int(donors.size), "train_cells": int(train_mask.sum()), "val_cells": int(val_mask.sum()), "test_cells": int(test_mask.sum())}, flush=True)
        genes, n_used = hvg_genes(handle, train_mask, n_genes, 3000)
        print({"hvg": int(genes.size), "hvg_cells": n_used}, flush=True)
        (x_train, x_val, x_test), scale = extract_splits(handle, (train_mask, val_mask, test_mask), genes)
    dest.mkdir(parents=True, exist_ok=True)
    sparse.save_npz(dest / "x_train.npz", x_train)
    sparse.save_npz(dest / "x_val.npz", x_val)
    sparse.save_npz(dest / "x_test.npz", x_test)
    np.save(dest / "scale.npy", scale)
    np.save(dest / "genes.npy", gene_names[genes])
    atomic_json(
        dest / "manifest.json",
        {
            "dataset": "onek1k",
            "protocol": "donor_disjoint_train_hvg_3000",
            "split_seed": SPLIT_SEED,
            "n_donors": int(donors.size),
            "n_train_donors": len(train_donors),
            "n_val_donors": len(val_donors),
            "n_test_donors": len(test_donors),
            "n_train": int(x_train.shape[0]),
            "n_val": int(x_val.shape[0]),
            "n_test": int(x_test.shape[0]),
            "n_genes": 3000,
            "hvg_cells": n_used,
            "source": str(ONEK_H5),
        },
    )
    print({"onek_train": x_train.shape, "onek_test": x_test.shape}, flush=True)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    prepare_20news()
    prepare_dentate()
    prepare_onek1k()
    print(json.dumps({"output": str(OUT)}))


if __name__ == "__main__":
    main()
