"""Download BrainWeb once and write the frozen 18/1/1 slice tensors."""

import hashlib
from pathlib import Path

import numpy as np
from skimage.transform import resize

from mpdm_kernel.io import sha256_file, write_json
from mpdm_kernel.spec import FDG_DENOMINATOR, RUN, SPLIT_SEED, SUBJECTS


DATA = RUN / "brainweb" / "data"


class ImageData:
    def __init__(self, root):
        root = Path(root)
        self.root = root
        self.manifest = __import__("json").loads((root / "manifest.json").read_text())
        self.train = np.load(root / "train.npy", mmap_mode="r")
        self.val = np.load(root / "val.npy", mmap_mode="r")
        self.test = np.load(root / "test.npy", mmap_mode="r")
        self.bank = np.load(root / "val_bank.npz")
        self.observations = np.load(root / "observations.npz")


def load_split(root=DATA):
    return ImageData(root)


def _subject_id(path):
    stem = Path(path).name
    return int(stem.split("_")[1].split(".")[0])


def _slices(volume):
    start = (int(volume.shape[0]) - 60) // 2
    return volume[start : start + 60], start


def _resize_slice(image):
    resized = resize(image, (256, 256), order=1, mode="constant", anti_aliasing=False, preserve_range=True)
    return np.asarray(resized, dtype=np.float32)


def prepare():
    import brainweb
    from brainweb.utils import FDG, get_files, get_mmr_fromfile

    if int(FDG.greyMatter) != int(FDG_DENOMINATOR):
        raise SystemExit(f"FDG greyMatter is {FDG.greyMatter}, not {FDG_DENOMINATOR}")
    DATA.mkdir(parents=True, exist_ok=True)
    cache = DATA / "cache"
    files = get_files(cache_dir=str(cache), progress=True)
    found = sorted(_subject_id(path) for path in files)
    if tuple(found) != tuple(SUBJECTS):
        raise SystemExit(f"subject ids {found} do not match the public 20-subject list")
    pieces = {}
    maxima = {}
    negative = 0
    for path in files:
        identity = _subject_id(path)
        destination = DATA / "slices" / f"subject_{identity:02d}.npy"
        if destination.is_file():
            pieces[identity] = np.load(destination)
            continue
        cached = cache / f"subject_{identity:02d}.npz"
        if cached.is_file():
            probe = np.load(cached)
            if "petNoise" not in probe.files or abs(float(probe["petNoise"]) - 0.0) > 0.0:
                cached.unlink()
        volume = get_mmr_fromfile(path, petNoise=0.0, t1Noise=0.0, t2Noise=0.0)
        if abs(float(volume["petNoise"]) - 0.0) > 0.0:
            raise SystemExit(f"{path} cache petNoise={float(volume['petNoise'])}")
        pet = np.array(volume["PET"], dtype=np.float32, copy=True)
        maxima[str(identity)] = float(pet.max())
        if pet.max() > FDG_DENOMINATOR + 1e-2:
            write_json(DATA / "blocked.json", {"status": "blocked", "reason": "pet_max_exceeds_fdg_denominator", "max": maxima})
            raise SystemExit("PET maximum exceeds 128; denominator was not changed")
        axial, start = _slices(pet)
        scaled = np.stack([_resize_slice(axial[index] / FDG_DENOMINATOR) for index in range(axial.shape[0])])
        negative += int((scaled < 0).sum())
        scaled = np.clip(scaled, 0.0, 1.0)[:, None, :, :]
        destination.parent.mkdir(parents=True, exist_ok=True)
        np.save(destination, scaled.astype(np.float32))
        pieces[identity] = scaled
        print({"subject": identity, "shape": list(pet.shape), "slice_start": start, "max": maxima[str(identity)]}, flush=True)
    generator = np.random.default_rng(SPLIT_SEED)
    order = generator.permutation(len(SUBJECTS))
    identifiers = np.asarray(SUBJECTS, dtype=np.int64)[order]
    groups = {"train": identifiers[:18], "val": identifiers[18:19], "test": identifiers[19:20]}
    arrays = {}
    for name, chosen in groups.items():
        arrays[name] = np.concatenate([pieces[int(identity)] for identity in chosen], axis=0).astype(np.float32)
        np.save(DATA / f"{name}.npy", arrays[name])
    bank_gamma = np.concatenate([np.zeros(1), np.exp(np.linspace(-7.0, 7.0, 7))])
    index = np.repeat(np.arange(arrays["val"].shape[0]), bank_gamma.shape[0])
    gamma = np.tile(bank_gamma, arrays["val"].shape[0])
    clean = arrays["val"][index]
    count = generator.poisson(gamma[:, None, None, None] * clean).astype(np.int16)
    np.savez_compressed(DATA / "val_bank.npz", index=index.astype(np.int64), gamma=gamma.astype(np.float32), count=count)
    observations = {}
    for split in ("val", "test"):
        for exposure in (1.0, 5.0):
            draws = []
            for _copy in range(4):
                draws.append(generator.poisson(exposure * arrays[split]).astype(np.int16))
            observations[f"{split}_a{int(exposure)}"] = np.stack(draws, axis=1)
    np.savez_compressed(DATA / "observations.npz", **observations)
    manifest = {
        "subjects_found": found,
        "claimed_subjects": 20,
        "paper_text_subjects": 21,
        "split_seed": SPLIT_SEED,
        "split": {name: [int(value) for value in chosen] for name, chosen in groups.items()},
        "slices_per_volume": 60,
        "axial_start": int((127 - 60) // 2),
        "resize": "skimage.transform.resize order=1 anti_aliasing=False preserve_range=True to 256x256",
        "denominator": FDG_DENOMINATOR,
        "negative_voxels_clipped": int(negative),
        "pet_max": maxima,
        "train_mean": float(arrays["train"].mean()),
        "train_shape": list(arrays["train"].shape),
        "petNoise": 0.0,
        "lesions": False,
        "brainweb_file": brainweb.__file__,
        "cache_sha256": {Path(path).name: sha256_file(path) for path in files},
        "protocol": "adapted/matched BrainWeb FDG, not a native Table 6 reproduction",
    }
    manifest["manifest_sha256"] = hashlib.sha256(repr(sorted(manifest.items())).encode()).hexdigest()
    write_json(DATA / "manifest.json", manifest)
    print({"status": "prepared", "train": manifest["train_shape"], "mean": manifest["train_mean"]}, flush=True)


if __name__ == "__main__":
    prepare()
