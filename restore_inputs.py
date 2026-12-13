"""Prepare local copies of independently obtained inputs. No downloads or uploads."""
import argparse
import hashlib
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent
INPUT = ROOT / "data/inputs"


def find_sources(roots, names):
    matches = {}
    for root in roots:
        if not root.is_dir():
            raise FileNotFoundError(f"Expected an extracted directory: {root}")
        for path in root.rglob("*"):
            key = path.name.lower()
            if key in names and path.is_file():
                if key in matches and matches[key].resolve() != path.resolve():
                    raise ValueError(f"Multiple copies of {key}. Narrow the input folders.")
                matches[key] = path
    return matches


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def restore_benchmark(roots):
    entries = (ROOT / "docs/benchmark.sha256").read_text(encoding="utf-8").splitlines()
    records = [line.split("  ", 1) for line in entries]
    names = {Path(name).name.lower() for _, name in records}
    found = find_sources(roots, names)
    missing = names - found.keys()
    if missing:
        raise FileNotFoundError(f"{len(missing)} files missing, including {min(missing)}")
    copies = []
    for expected, name in records:
        src = found[Path(name).name.lower()]
        dst = INPUT / "benchmark" / name
        if file_hash(src) != expected:
            raise ValueError(f"Unexpected input checksum for {src.name}")
        if dst.exists():
            if file_hash(dst) != expected:
                raise FileExistsError(f"Conflicting local file: {dst}")
        else:
            copies.append((src, dst, expected))
    for src, dst, expected in copies:
        dst.parent.mkdir(parents=True, exist_ok=True)
        with src.open("rb") as source, dst.open("xb") as dest:
            shutil.copyfileobj(source, dest)
        if file_hash(dst) != expected:
            raise IOError(f"Invalid copy of {dst.name}")
    print(f"Verified {len(records)} benchmark files, added {len(copies)} local copies.")


def restore_radar(roots):
    import numpy as np
    import rasterio
    from rasterio.windows import Window

    spec = json.loads((ROOT / "docs/radar_windows.json").read_text(encoding="utf-8"))
    names = {entry["product"].lower() + ext for entry in spec.values() for ext in (".tif", ".tiff")}
    found = find_sources(roots, names)

    def validate(array, transform, item):
        actual = hashlib.sha256(array.astype("<u2").tobytes()).hexdigest()
        if actual != item["sha256_uint16le"]:
            raise ValueError(f"Pixel mismatch in {item['product']}. Check the product version.")
        np.testing.assert_allclose(tuple(transform)[:6], item["affine"], rtol=0, atol=1e-8)

    for name, item in spec.items():
        dst = INPUT / "scenes" / name
        product = item["product"].lower()
        files = [path for path in found.values() if path.stem.lower() == product]
        if len(files) != 1:
            raise ValueError(f"Expected one original GeoTIFF for {item['product']}, found {len(files)}")
        win = Window(*item["window"])
        with rasterio.open(files[0]) as src:
            if src.count != 1 or src.dtypes[0] != "uint16" or src.crs is None:
                raise ValueError(f"Unexpected radar product format: {files[0].name}")
            values = src.read(1, window=win)
            transform = src.window_transform(win)
            crs = src.crs
        validate(values, transform, item)
        if not dst.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            with rasterio.open(dst, "w", driver="GTiff", width=win.width, height=win.height,
                               count=1, crs=crs, transform=transform, dtype="uint16",
                               tiled=True, compress="deflate", predictor=2) as target:
                target.write(values, 1)
                target.update_tags(source_product=item["product"],
                                   source_window=",".join(map(str, item["window"])))
        with rasterio.open(dst) as check:
            validate(check.read(1), check.transform, item)
            if check.crs != crs or check.nodata is not None:
                raise ValueError(f"Unexpected metadata in {name}")
        print(f"Verified local analysis window: {name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", type=Path, nargs="+", help="Extracted benchmark directories")
    parser.add_argument("--radar", type=Path, nargs="+", help="Directories with original radar GeoTIFFs")
    args = parser.parse_args()
    if not (args.benchmark or args.radar):
        parser.error("Specify --benchmark and/or --radar. See docs/DATA_SOURCES.md.")
    if args.benchmark:
        restore_benchmark(args.benchmark)
    if args.radar:
        restore_radar(args.radar)
