"""Unpack the archives in data/ into the folder layout the notebooks expect.

The notebooks were written for Google Colab with this data under
``/content/drive/My Drive/data/...``. This script rebuilds that layout under
``unpacked/`` (by default), so a notebook runs locally once its
``/content/drive/My Drive`` prefix is replaced with the path to ``unpacked``
and the ``drive.mount`` cell is skipped.

Usage:
    python unpack_data.py                  # unpack everything (~1.7 GB of archives)
    python unpack_data.py --only CA3_01    # unpack archives whose name contains a string
    python unpack_data.py --dest /some/dir
"""

import argparse
import shutil
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parent
DATA = REPO / "data"

# archive or database in data/  ->  folder (relative to <dest>/data) it goes into
LAYOUT = {
    # Fig 2 / Supp Figs 1-5: tuning studies + best-trial folders ("Trial Deep Analysis")
    "0_10_full_net_00.db": "net_tuning",
    "0_10_full_net_00_4873.zip": "net_tuning",
    "optuna_final_0_01.db": "net_tuning",
    "optuna_final_0_01_1647.zip": "net_tuning",
    "0_0001_full_net_00.db": "net_tuning",
    "0_0001_full_net_00_4635.zip": "net_tuning",
    # superseded studies, kept for the record
    "optuna_final_0_10.db": "net_tuning",
    "optuna_final_0_10_0801.zip": "net_tuning",
    "optuna_final_0_0001.db": "net_tuning",
    # Fig 1a / Fig 2 full scale
    "full-scale-CA3.zip": ".",
    # Fig 3, Supp Fig 7, final 3-type network (both parts are needed)
    "net_tuning_reduced_groups_part1.zip": ".",
    "net_tuning_reduced_groups_part2.zip": ".",
    # Fig 4 / hardware runs
    "CA3_01.zip": "daffodil",
    "prek-12_postk-1_fallk-5_ieprek-5_iepostk-1_a-099_t-5000_d-099_btf-1000_01.zip": "daffodil",
    "connection_mapping_final.zip": "daffodil",
    "Detailed_reram.zip": "daffodil/retention_reram",
    # Figs 5-6
    "final_stats_network_tuning.zip": ".",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dest", default=str(REPO / "unpacked"), help="output root (default: ./unpacked)")
    parser.add_argument("--only", default=None, help="only unpack files whose name contains this string")
    args = parser.parse_args()

    root = Path(args.dest) / "data"
    for name, sub in LAYOUT.items():
        if args.only and args.only not in name:
            continue
        src = DATA / name
        if not src.exists():
            print(f"missing (run `git lfs pull`?): {src}")
            continue
        out = (root / sub).resolve()
        out.mkdir(parents=True, exist_ok=True)
        if src.suffix == ".zip":
            print(f"unzip {name} -> {out}")
            with zipfile.ZipFile(src) as zf:
                zf.extractall(out)
        else:
            print(f"copy  {name} -> {out}")
            shutil.copy2(src, out / name)
    print(f"\nDone. In the notebooks, replace '/content/drive/My Drive' with '{Path(args.dest).resolve()}'.")


if __name__ == "__main__":
    main()
