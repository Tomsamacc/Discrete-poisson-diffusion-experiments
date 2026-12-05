"""Load one prepared manifest without copying the source matrices."""

import json

import numpy as np
from scipy import sparse

from count_round.matrices import take_rows
from count_round.plan import DATA, RUN


class CountSplit:
    def __init__(self, name):
        self.name = name
        directory = RUN / "manifest" / name
        self.meta = json.loads((directory / "meta.json").read_text())
        self.scale = np.load(directory / "scale.npy")
        self.prior_y = np.load(directory / "prior_y.npy")
        self.mean_x = np.load(directory / "mean_x.npy")
        self.log_c = {order: np.load(directory / f"log_c{order}.npy") for order in (1, 2, 3)}
        self.moment_y2 = np.load(directory / "moment_y2.npy")
        self.moment_y3 = np.load(directory / "moment_y3.npy")
        self.bank_index = np.load(directory / "bank_index.npy")
        self.bank_gamma = np.load(directory / "bank_gamma.npy")
        self.bank_z = np.load(directory / "bank_z.npy")
        self.reference_ids = np.load(directory / "reference_ids.npy")
        self.train_index = np.load(directory / "train_index.npy") if (directory / "train_index.npy").is_file() else None
        self.val_index = np.load(directory / "val_index.npy") if (directory / "val_index.npy").is_file() else None
        root = DATA / name
        if name == "dentate_gyrus":
            self.train = np.load(root / "x_train.npy")
            self.val = self.train
            self.test = np.load(root / "x_test.npy")
        elif name == "onek1k":
            self.train = sparse.load_npz(root / "x_train.npz").tocsr()
            self.val = sparse.load_npz(root / "x_val.npz").tocsr()
            self.test = sparse.load_npz(root / "x_test.npz").tocsr()
        elif name == "20newsgroups":
            self.train = sparse.load_npz(root / "x_train.npz").tocsr()
            self.val = self.train
            self.test = sparse.load_npz(root / "x_test.npz").tocsr()
        else:
            raise KeyError(name)
        self.dim = int(self.scale.shape[0])
        self.library = float(self.meta["library_mean"])

    def n_train(self):
        if self.train_index is None:
            return int(self.train.shape[0])
        return int(self.train_index.shape[0])

    def train_batch(self, local_index):
        if self.train_index is None:
            rows = take_rows(self.train, local_index)
        else:
            rows = take_rows(self.train, self.train_index[np.asarray(local_index, dtype=np.int64)])
        return rows

    def bank_counts(self):
        if self.val_index is None:
            return take_rows(self.val, self.bank_index)
        return take_rows(self.val, self.val_index[self.bank_index])

    def reference_counts(self):
        return take_rows(self.test, self.reference_ids)
