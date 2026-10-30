import pickle
import tarfile
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path("/home/tomsama/scratch/itdpdm/datasets/cifar100")
URL = "https://www.cs.toronto.edu/~kriz/cifar-100-python.tar.gz"
SEED = 0


def load_split_file(path):
    with open(path, "rb") as f:
        entry = pickle.load(f, encoding="bytes")
    raw = np.asarray(entry[b"data"], dtype=np.uint8).reshape(-1, 3, 32, 32)
    image = np.transpose(raw, (0, 2, 3, 1))
    labels = np.asarray(entry[b"fine_labels"], dtype=np.int64)
    return image, labels


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    archive = ROOT / "cifar-100-python.tar.gz"
    if not archive.is_file():
        print(f"download {URL}", flush=True)
        urllib.request.urlretrieve(URL, archive)
    extracted = ROOT / "raw" / "cifar-100-python"
    if not (extracted / "train").is_file():
        print("extract", flush=True)
        with tarfile.open(archive, "r:gz") as tar:
            tar.extractall(ROOT / "raw")
    x_train, y_train = load_split_file(extracted / "train")
    x_test, y_test = load_split_file(extracted / "test")
    np.savez_compressed(
        ROOT / "official_split.npz",
        x_train=x_train,
        y_train=y_train,
        x_test=x_test,
        y_test=y_test,
    )
    x_all = np.concatenate([x_train, x_test], 0)
    y_all = np.concatenate([y_train, y_test], 0)
    rng = np.random.default_rng(SEED)
    perm = rng.permutation(len(x_all))
    n_train = int(0.8 * len(x_all))
    np.savez_compressed(
        ROOT / "split_80_20.npz",
        x_train=x_all[perm[:n_train]],
        y_train=y_all[perm[:n_train]],
        x_test=x_all[perm[n_train:]],
        y_test=y_all[perm[n_train:]],
    )
    print(
        f"official train={x_train.shape} test={x_test.shape} 80-20 {n_train}/{len(x_all) - n_train}",
        flush=True,
    )


if __name__ == "__main__":
    main()
