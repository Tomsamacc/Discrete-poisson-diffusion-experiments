import tarfile
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

DATA = Path("/home/tomsama/scratch/itdpdm/datasets")


def _save_split(folder, train, test, official):
    folder.mkdir(parents=True, exist_ok=True)
    np.savez(folder / "official_train.npz", x_train=np.ascontiguousarray(official))
    rng = np.random.default_rng(0)
    both = np.concatenate([train, test], 0)
    order = rng.permutation(both.shape[0])
    cut = int(0.8 * both.shape[0])
    xtr = both[order[:cut]]
    xva = both[order[cut:]]
    np.savez(folder / "split_80_20.npz", x_train=np.ascontiguousarray(xtr), x_test=np.ascontiguousarray(xva))
    print(f"official {official.shape} split {xtr.shape} {xva.shape}", flush=True)


def _read(path, size):
    im = Image.open(path).convert("RGB")
    if im.size != (size, size):
        w, h = im.size
        side = min(w, h)
        left = (w - side) // 2
        top = (h - side) // 2
        im = im.crop((left, top, left + side, top + side))
        im = im.resize((size, size), Image.BICUBIC)
    return np.asarray(im, dtype=np.uint8)


def prepare_tiny():
    folder = DATA / "tinyimagenet"
    if (folder / "split_80_20.npz").is_file():
        print("tiny split exists", flush=True)
        return
    raw = folder / "raw"
    root = raw / "tiny-imagenet-200"
    if not root.is_dir():
        zpath = folder / "tiny-imagenet-200.zip"
        if not zpath.is_file():
            raise SystemExit(f"missing {zpath}")
        raw.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zpath) as zf:
            zf.extractall(raw)
    train_paths = sorted((root / "train").glob("*/images/*.JPEG"))
    val_paths = sorted((root / "val" / "images").glob("*.JPEG"))
    if len(train_paths) != 100000 or len(val_paths) != 10000:
        raise SystemExit(f"tiny counts {len(train_paths)} {len(val_paths)}")
    train = np.stack([_read(p, 64) for p in train_paths], 0)
    val = np.stack([_read(p, 64) for p in val_paths], 0)
    _save_split(folder, train, val, train)


def _resize64(im):
    im = im.convert("RGB")
    w, h = im.size
    side = min(w, h)
    left = (w - side) // 2
    top = (h - side) // 2
    im = im.crop((left, top, left + side, top + side))
    return np.asarray(im.resize((64, 64), Image.BICUBIC), dtype=np.uint8)


def prepare_celeba():
    folder = DATA / "celeba64"
    if (folder / "split_80_20.npz").is_file():
        print("celeba split exists", flush=True)
        return
    zpath = folder / "img_align_celeba.zip"
    part = folder / "list_eval_partition.txt"
    if not zpath.is_file() or not part.is_file():
        raise SystemExit(f"missing celeba archive or partition list under {folder}")
    split = {}
    counts = [0, 0, 0]
    for line in part.read_text().splitlines():
        if not line.strip():
            continue
        name, lab = line.split()
        lab = int(lab)
        split[name] = lab
        counts[lab] += 1
    print(f"partition counts {counts}", flush=True)
    maps = []
    for lab, n in enumerate(counts):
        path = folder / f"part{lab}.npy"
        maps.append(np.lib.format.open_memmap(path, mode="w+", dtype=np.uint8, shape=(n, 64, 64, 3)))
    filled = [0, 0, 0]
    seen = 0
    with zipfile.ZipFile(zpath) as zf:
        names = [n for n in zf.namelist() if n.lower().endswith(".jpg")]
        print(f"zip jpg {len(names)}", flush=True)
        for name in names:
            base = Path(name).name
            lab = split.get(base)
            if lab is None:
                continue
            with zf.open(name) as handle:
                arr = _resize64(Image.open(handle))
            i = filled[lab]
            maps[lab][i] = arr
            filled[lab] = i + 1
            seen += 1
            if seen % 5000 == 0:
                print(f"resized {seen}", flush=True)
    print(f"filled {filled}", flush=True)
    if filled != counts:
        raise SystemExit(f"missing images {filled} vs {counts}")
    for m in maps:
        m.flush()
    train = np.array(maps[0])
    rest = np.concatenate([np.array(maps[1]), np.array(maps[2])], 0)
    print(f"celeba train {train.shape} val+test {rest.shape}", flush=True)
    _save_split(folder, train, rest, train)
    for lab in range(3):
        (folder / f"part{lab}.npy").unlink(missing_ok=True)


def main():
    import sys

    which = sys.argv[1]
    if which == "tiny":
        prepare_tiny()
    elif which == "celeba":
        prepare_celeba()
    else:
        raise SystemExit(which)


if __name__ == "__main__":
    main()
