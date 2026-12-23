"""Download the CWRU bearing files used in the RQ3/RQ4 pilot and unpack the NASA milling data.

File numbers follow the official tables at
https://engineering.case.edu/bearingdatacenter (12k drive-end, 12k fan-end, normal baseline).
The Bosch CNC data is obtained separately with:
    git clone --depth 1 https://github.com/boschresearch/CNC_Machining.git data/bosch_cnc
The NASA milling archive has no stable direct link; download it manually (see README.md), place the
zip in data/nasa_milling/, and this script extracts mill.mat from it.
"""
import io
import json
import pathlib
import urllib.request
import zipfile

ROOT = pathlib.Path(__file__).resolve().parent
OUT = ROOT / "data" / "cwru"
BASE = "https://engineering.case.edu/sites/default/files/{}.mat"

# (location, fault, size_mils) -> file numbers for loads 0, 1, 2, 3 hp
FAULT_FILES = {
    ("DE", "IR", 7): [105, 106, 107, 108],
    ("DE", "B", 7): [118, 119, 120, 121],
    ("DE", "OR", 7): [130, 131, 132, 133],
    ("DE", "IR", 14): [169, 170, 171, 172],
    ("DE", "B", 14): [185, 186, 187, 188],
    ("DE", "OR", 14): [197, 198, 199, 200],
    ("DE", "IR", 21): [209, 210, 211, 212],
    ("DE", "B", 21): [222, 223, 224, 225],
    ("DE", "OR", 21): [234, 235, 236, 237],
    ("FE", "IR", 7): [278, 279, 280, 281],
    ("FE", "B", 7): [282, 283, 284, 285],
    ("FE", "OR", 7): [294, 295, 296, 297],
    ("FE", "IR", 14): [274, 275, 276, 277],
    ("FE", "B", 14): [286, 287, 288, 289],
    ("FE", "OR", 14): [310, 309, 311, 312],
    ("FE", "IR", 21): [270, 271, 272, 273],
    ("FE", "B", 21): [290, 291, 292, 293],
    ("FE", "OR", 21): [315, 316, 317, 318],
}
NORMAL_FILES = [97, 98, 99, 100]


def manifest():
    rows = [{"file": n, "location": "none", "fault": "N", "size": 0, "load": load, "fs": 48000}
            for load, n in enumerate(NORMAL_FILES)]
    for (loc, fault, size), nums in FAULT_FILES.items():
        rows += [{"file": n, "location": loc, "fault": fault, "size": size, "load": load, "fs": 12000}
                 for load, n in enumerate(nums)]
    return rows


def fetch(url, dst, tries=5):
    for attempt in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            data = urllib.request.urlopen(req, timeout=120).read()
            tmp = dst.with_suffix(".part")
            tmp.write_bytes(data)
            tmp.replace(dst)
            return
        except Exception as e:  # transient network errors
            print("retry", dst.name, attempt + 1, e)
    raise RuntimeError(f"failed to download {url}")


def extract_mill(zf):
    """Find mill.mat in a (possibly nested) NASA zip archive; return its bytes or None."""
    for name in zf.namelist():
        if name.endswith("mill.mat"):
            return zf.read(name)
        if name.endswith(".zip"):
            data = extract_mill(zipfile.ZipFile(io.BytesIO(zf.read(name))))
            if data is not None:
                return data
    return None


def prepare_nasa():
    nasa = ROOT / "data" / "nasa_milling"
    dst = nasa / "mill.mat"
    if dst.exists():
        print("ok", dst.name)
        return
    for z in sorted(nasa.glob("*.zip")) if nasa.exists() else []:
        data = extract_mill(zipfile.ZipFile(z))
        if data is not None:
            dst.write_bytes(data)
            print("extracted", dst.name, "from", z.name)
            return
    print("NASA milling: mill.mat not found. Download the archive manually (see README.md) into", nasa)


def main():
    prepare_nasa()
    OUT.mkdir(parents=True, exist_ok=True)
    rows = manifest()
    for r in rows:
        dst = OUT / f"{r['file']}.mat"
        if not dst.exists():
            fetch(BASE.format(r["file"]), dst)
        print("ok", dst.name)
    (OUT / "manifest.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
