import argparse
import csv
import hashlib
import os
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--img-dir", required=True)
    ap.add_argument("--list", default=os.path.join(HERE, "annotations", "images_md5.tsv"))
    a = ap.parse_args()
    rows = list(csv.DictReader(open(a.list), delimiter="\t"))
    missing, differ = [], []
    for r in rows:
        p = os.path.join(a.img_dir, r["file_name"])
        if not os.path.exists(p):
            missing.append(r["file_name"])
        elif md5(p) != r["md5"]:
            differ.append(r["file_name"])
    print(f"{len(rows)} listed, {len(missing)} missing, {len(differ)} differ")
    for n in (missing + differ)[:20]:
        print("  ", n)
    sys.exit(0 if not missing and not differ else 1)


if __name__ == "__main__":
    main()
