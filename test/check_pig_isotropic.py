#!/usr/bin/env python3
"""Check cubic-voxel fiber directions using the Neighborhood PIG JSON/JAR entry point.

Run from the built repository: python3 test/check_pig_isotropic.py --repo .
Requires Python 3, NumPy, Pillow, Java and a working Neighborhood PIG GPU installation.
All images are generated on a unit-spaced grid. The known fiber direction is undirected.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
from zipfile import ZipFile

import numpy as np
from PIL import Image

PTX_PATH = "JCudaWrapper/kernels/kernels.ptx"
VECTOR_FILE = "vecFrame_0_x_y_z_nx_ny_nz.txt"
COHERENCE_FILE = "coherenceFrame_0_x_y_z_coherence.txt"
STRIDE = 2
ERROR_LIMIT_DEG = 0.5


def straight_tube(size, direction, amplitude=225):
    """Generate an 8-bit Gaussian cylinder and interior even-grid XYZ points near its centerline."""
    direction = np.asarray(direction, dtype=float)
    unit = direction / np.linalg.norm(direction)
    z, y, x = (a - (size - 1) / 2 for a in np.ogrid[:size, :size, :size])
    along = x * unit[0] + y * unit[1] + z * unit[2]
    distance_squared = np.maximum(x*x + y*y + z*z - along*along, 0.)
    image = np.rint(15 + amplitude*np.exp(-distance_squared / (2*3.5**2))).astype(np.uint8)
    k, j, i = np.ogrid[:size, :size, :size]
    grid = (i % STRIDE == 0) & (j % STRIDE == 0) & (k % STRIDE == 0)
    points = np.argwhere(grid & (distance_squared < 2.5**2) & (abs(along) < 10))[:, ::-1]
    return image, points.copy(), np.broadcast_to(unit, points.shape)


def fixtures():
    """Yield a tube, its exact Y/Z transpose, and a tube oblique to all three axes."""
    image, points, truth = straight_tube(52, (1, 3, 0))
    yield "xy", image, points, truth, 6, (1,)
    yield "xz", image.swapaxes(0, 1), points[:, [0, 2, 1]], truth[:, [0, 2, 1]], 6, (1,)
    image, points, truth = straight_tube(124, (2, -1, .6))
    yield "oblique", image, points, truth, 9, (1, 2, 3, 4)


def valid_directions(vectors):
    """Identify finite unit vectors, excluding the raw export's missing-direction marker."""
    return np.isfinite(vectors).all(axis=1) & (abs(np.linalg.norm(vectors, axis=1) - 1) < 1e-4)


def axial_errors(vectors, truth):
    """Return angular errors in degrees, treating opposite signs as the same fiber direction."""
    return np.degrees(np.arctan2(np.linalg.norm(np.cross(vectors, truth), axis=1),
                                 np.abs(np.sum(vectors * truth, axis=1))))


def score(vectors, truth):
    """A clean straight tube passes when every test site returns an axis within 0.5 degrees."""
    valid = valid_directions(vectors)
    error = axial_errors(vectors[valid], truth[valid])
    passed = len(error) > 0 and valid.all() and np.max(error) <= ERROR_LIMIT_DEG
    return dict(result="PASS" if passed else "FAIL", sites=len(valid), directions=int(valid.sum()),
                median_deg=float(np.median(error)) if len(error) else None,
                max_deg=float(np.max(error)) if len(error) else None)


def write_table(path, rows):
    """Write CSV headers and preserve each completed measurement."""
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_slices(directory, image):
    """Save the unit-spaced source volume in numeric Z order."""
    directory.mkdir(parents=True)
    for index, plane in enumerate(image, 1):
        Image.fromarray(plane).save(directory / f"{index:03d}.tif")


def sampled_values(path, points, shape, components):
    """Read one export at the test sites and verify coordinates, components and row count."""
    depth, height, width = (n // STRIDE for n in shape)
    x, y, z = (points // STRIDE).T
    indices = (z*height + y)*width + x
    wanted = dict(zip(indices, map(tuple, points)))
    found, count = {}, 0
    with path.open("rb") as stream:
        for row, line in enumerate(stream):
            count += 1
            if row in wanted:
                values = tuple(map(float, line.split()))
                if len(values) != 3 + components or values[:3] != wanted[row]:
                    raise ValueError(f"Unexpected voxel label at row {row + 1} in {path}")
                found[row] = values[3:]
    if count != depth*height*width:
        raise ValueError(f"Unexpected number of rows in {path}")
    return np.array([found[i] for i in indices])


def run_jar(jar, slices, shape, radius, passes, points, destination):
    """Run one settings file and keep the settings, Java log and sampled vectors."""
    destination.mkdir()
    raw = destination / "raw"
    settings = dict(image_directory=str(slices), depth=shape[0], radius_xy=radius, radius_z=radius,
                    z_multiplier=1.0, downsample_xy=STRIDE, downsample_z=STRIDE,
                    smoothing_passes=passes, heatmap=False, coherence=False,
                    vector_field="None", save_format="txt", vector_directory=str(raw))
    config = destination / "settings.json"
    config.write_text(json.dumps(settings, indent=2) + "\n")
    logpath = destination / "java.log"
    with logpath.open("w") as log:
        proc = subprocess.run(["java", "-Duser.language=en", "-Duser.country=US", "-Xmx2g",
                               "-jar", str(jar), str(config)], cwd=destination, stdout=log, stderr=log)
    if proc.returncode:
        raise RuntimeError(f"Java exited with {proc.returncode}. See {logpath}")
    vectors = sampled_values(raw / VECTOR_FILE, points, shape, 3)
    coherence = sampled_values(raw / COHERENCE_FILE, points, shape, 1).ravel()
    np.savez_compressed(destination / "sampled_vectors.npz", xyz=points, vectors=vectors, coherence=coherence)
    for table in (raw / VECTOR_FILE, raw / COHERENCE_FILE):
        table.unlink()
    return vectors


def check_build(repo, output):
    """Confirm the JAR contains the checkout's PTX and record its build identity."""
    jar = repo / "dist/NeighborhoodPIG.jar"
    with ZipFile(jar) as bundle:
        ptx = bundle.read(PTX_PATH)
    if ptx != (repo / "src" / PTX_PATH).read_bytes():
        raise ValueError("JAR and checkout kernels differ. Run ant clean jar.")
    commit = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    record = dict(commit=commit, jar_sha256=hashlib.sha256(jar.read_bytes()).hexdigest(),
                  ptx_sha256=hashlib.sha256(ptx).hexdigest(), z_to_xy_spacing=1, stride_xyz=[2, 2, 2])
    (output / "build.json").write_text(json.dumps(record, indent=2) + "\n")
    return jar


def main():
    """Run all six cases even if an earlier case reports missing directions."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--out", type=Path, help="New results directory (default: a fresh directory under home)")
    args = parser.parse_args()
    if args.out:
        output = args.out.resolve()
        output.mkdir(parents=True)
    else:
        output = Path(tempfile.mkdtemp(prefix="pig-isotropic-", dir=Path.home()))
    print(f"Results in {output}", flush=True)
    jar = check_build(args.repo.resolve(), output)
    rows = []
    for label, image, points, truth, radius, pass_counts in fixtures():
        slices = output / "inputs" / label
        write_slices(slices, image)
        for passes in pass_counts:
            folder = output / f"{label}-r{radius}-p{passes}"
            vectors = run_jar(jar, slices, image.shape, radius, passes, points, folder)
            row = dict(case=label, radius=radius, passes=passes, **score(vectors, truth))
            rows.append(row)
            write_table(output / "summary.csv", rows)
            error = "n/a" if row["max_deg"] is None else f"{row['max_deg']:.4f} deg"
            print(f"{row['result']:4}  {folder.name:17} {row['directions']}/{row['sites']} directions,"
                  f" max error {error}", flush=True)
    return int(any(row["result"] == "FAIL" for row in rows))


if __name__ == "__main__":
    raise SystemExit(main())
