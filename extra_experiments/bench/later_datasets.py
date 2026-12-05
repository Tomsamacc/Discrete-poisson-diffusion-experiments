"""Later-branch datasets from plan section 15. These jobs are not submitted until the files exist."""

from pathlib import Path
import sys


REQUIRED = {
    "dentate_gyrus": Path("/home/tomsama/scratch/itdpdm/datasets/scrna/dentate_gyrus"),
    "onek1k": Path("/home/tomsama/scratch/itdpdm/datasets/scrna/onek1k"),
    "newsgroups_bow": Path("/home/tomsama/scratch/itdpdm/datasets/bow/20newsgroups"),
}


def main():
    missing = [name for name, path in REQUIRED.items() if not path.exists()]
    if missing:
        print("waiting_for_dataset")
        for name in missing:
            print(f"missing {name} {REQUIRED[name]}")
        return 2
    print("datasets_present")
    return 0


if __name__ == "__main__":
    sys.exit(main())
