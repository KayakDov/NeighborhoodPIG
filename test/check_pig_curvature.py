#!/usr/bin/env python3
"""Measure 3D tangent error on curved fibers with cubic voxels.

Run from the built repository: python3 test/check_pig_curvature.py --repo .

The default compares one radius-9 pass with three radius-5 passes on each of three rings.
--full adds the radius/pass sweep (39 conditions in all). Every site must return a direction
within 0.01 degrees of the independent tensor reference. Tangent error is reported separately.
Requires NumPy, Pillow and the built GPU JAR.
"""
import argparse
from itertools import combinations_with_replacement
from pathlib import Path
import tempfile

import numpy as np

import check_pig_isotropic as controls

RING_RADII = (12, 24, 36)
BOX_RADII = (3, 6, 9)
MAX_PASSES = 4
SIGMA = 3.5
TILT = np.deg2rad(35.0)
SAMPLE_DISTANCE = 1.5
REFERENCE_TOLERANCE_DEG = 0.01
PACKED = np.array([[0, 1, 2], [1, 3, 4], [2, 4, 5]])


def conditions(full):
    """Return box radii and pass counts, grouped to reuse each reference calculation."""
    if full:
        grid = {radius: range(1, MAX_PASSES + 1) for radius in BOX_RADII}
        grid[5] = (3,)
        return grid
    return {9: (1,), 5: (3,)}


def ring_grid(radius):
    """Use even dimensions and pad beyond the entire four-pass integration and derivative support."""
    pad = MAX_PASSES * max(BOX_RADII) + 2 + SAMPLE_DISTANCE + 2
    extents = np.array([np.sin(TILT), np.cos(TILT), 1.0]) * radius
    shape = tuple((4 * np.ceil((extents + pad) / 2)).astype(int))
    z, y, x = np.ogrid[tuple(slice(n) for n in shape)]
    return shape, tuple(a - (n - 1) / 2 for a, n in zip((z, y, x), shape))


def make_ring(radius, stride):
    """Return the quantized tube, matched XYZ sites, exact tangents and unquantized gradients."""
    shape, (z, y, x) = ring_grid(radius)
    c, s = np.cos(TILT), np.sin(TILT)
    v, w = y*c + z*s, -y*s + z*c
    rho = np.hypot(x, v)
    distance_squared = (rho - radius)**2 + w*w
    signal = 225 * np.exp(-distance_squared / (2*SIGMA**2))
    image = np.rint(15 + signal).astype(np.uint8)

    near_centerline = distance_squared[::stride, ::stride, ::stride] < SAMPLE_DISTANCE**2
    xyz = (np.argwhere(near_centerline)[:, ::-1] * stride).copy()
    px, py, pz = (xyz - (np.array(shape[::-1]) - 1) / 2).T
    tangent = np.column_stack((-(py*c + pz*s), px*c, px*s))
    tangent /= np.linalg.norm(tangent, axis=1)[:, None]

    amplitude = -signal / (255 * SIGMA**2)
    radial = amplitude * (rho - radius) / rho  # Half-integer X keeps rho positive.
    gradients = (radial*x, radial*v*c - amplitude*w*s, radial*v*s + amplitude*w*c)
    return image, xyz, tangent, gradients


def derivative(image, axis):
    """Independently evaluate the production finite-difference stencil in one dimension."""
    x = np.moveaxis(image, axis, 0).astype(np.float64)
    d = np.empty_like(x, dtype=np.float32)
    d[0], d[-1] = x[1] - x[0], x[-1] - x[-2]
    d[1], d[-2] = (x[2] - x[0])/2, (x[-1] - x[-3])/2
    d[2:-2] = (x[:-4] - 8*x[1:-3] + 8*x[3:-1] - x[4:])/12
    return np.moveaxis(d, 0, axis)


def sampled_gradients(image):
    """Reproduce the normalized eight-bit input and float gradient components."""
    normalized = image.astype(np.float32) * np.float32(1 / 255)
    return tuple(derivative(normalized, axis) for axis in (2, 1, 0))


def box_sum(values, radius, axis):
    """Integrate one axis by subtracting prefix sums at the two window edges."""
    x = np.moveaxis(values, axis, 0)
    prefix = np.empty((len(x) + 1,) + x.shape[1:], dtype=np.float64)
    prefix[0] = 0
    np.cumsum(x, axis=0, dtype=np.float64, out=prefix[1:])
    sites = np.arange(len(x))
    result = prefix[np.minimum(sites + radius + 1, len(x))] - prefix[np.maximum(sites - radius, 0)]
    return np.moveaxis(result, 0, axis)


def reference_tensors(gradients, xyz, radius, passes):
    """Collect the six symmetric tensor coefficients at the same sites after each pass."""
    result = np.empty((passes, len(xyz), 6))
    index = tuple(xyz[:, ::-1].T)
    for component, (i, j) in enumerate(combinations_with_replacement(range(3), 2)):
        values = gradients[i] * gradients[j]
        for p in range(passes):
            for axis in (2, 1, 0):
                values = box_sum(values, radius, axis)
            result[p, :, component] = values[index]
    return result


def reference_axes(tensors):
    """Select the smallest-eigenvalue eigenvector of each independently computed tensor."""
    _, basis = np.linalg.eigh(tensors[..., PACKED])
    return basis[..., :, 0]


def error_summary(vectors, truth, numerical, analytic):
    """Report coverage and undirected angular errors against the known local tangents."""
    valid = controls.valid_directions(vectors)
    errors = controls.axial_errors(vectors[valid], truth[valid])
    disagreement = controls.axial_errors(vectors[valid], numerical[valid])
    numerical_error = controls.axial_errors(numerical, truth)
    analytic_error = controls.axial_errors(analytic, truth)
    quantiles = np.percentile(errors, [50, 90, 100]) if len(errors) else (None, None, None)
    max_disagreement = disagreement.max() if len(disagreement) else None
    matched = valid.all() and max_disagreement is not None and max_disagreement <= REFERENCE_TOLERANCE_DEG
    return dict(reference_check='PASS' if matched else 'FAIL', sites=len(truth), returned=int(valid.sum()),
                median_deg=quantiles[0], p90_deg=quantiles[1], max_deg=quantiles[2],
                numpy_median_deg=np.median(numerical_error), numpy_max_deg=numerical_error.max(),
                max_pig_vs_numpy_deg=max_disagreement,
                ideal_gradient_median_deg=np.median(analytic_error), ideal_gradient_max_deg=analytic_error.max())


def measure_ring(jar, output, ring_radius, full):
    """Run the JAR and both independent references on identical interior sites."""
    image, xyz, truth, analytic_grad = make_ring(ring_radius, controls.STRIDE)
    slices = output / f"ring-{ring_radius}-slices"
    controls.write_slices(slices, image)
    sampled_grad = sampled_gradients(image)
    for radius, passes in conditions(full).items():
        numeric = reference_axes(reference_tensors(sampled_grad, xyz, radius, max(passes)))
        analytic = reference_axes(reference_tensors(analytic_grad, xyz, radius, max(passes)))
        for p in passes:
            case = output / f"ring-{ring_radius}-radius-{radius}-pass-{p}"
            vec = controls.run_jar(jar, slices, image.shape, radius, p, xyz, case)
            np.savez_compressed(case / "references.npz", xyz=xyz, tangent=truth,
                                numpy_axis=numeric[p-1], ideal_gradient_axis=analytic[p-1])
            stats = error_summary(vec, truth, numeric[p-1], analytic[p-1])
            yield dict(ring_radius_vox=ring_radius, box_radius_vox=radius, passes=p, **stats)


def print_measurement(row):
    """Show agreement with the numerical reference alongside error against the exact tangent."""
    angles = "angular error unavailable"
    if row['returned']:
        angles = (f"median {row['median_deg']:.4f}, max {row['max_deg']:.4f}, "
                  f"max PIG-to-NumPy {row['max_pig_vs_numpy_deg']:.6f} deg")
    print(f"{row['reference_check']}  Ring {row['ring_radius_vox']}, box radius {row['box_radius_vox']}, "
          f"passes {row['passes']}, {row['returned']}/{row['sites']} directions, {angles}", flush=True)


def main():
    """Measure every requested condition and return a nonzero status if an implementation check fails."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--full", action="store_true", help="Run the 36 grid settings and three matched-variance controls")
    parser.add_argument("--out", type=Path, help="New output directory, defaults to a fresh directory under home")
    args = parser.parse_args()
    repo = args.repo.resolve()
    output = args.out.resolve() if args.out else Path(tempfile.mkdtemp(prefix="pig-curvature-", dir=Path.home()))
    if args.out:
        output.mkdir(parents=True)
    print(f"Results in {output}", flush=True)
    jar = controls.check_build(repo, output)
    rows = []
    for ring in RING_RADII:
        for row in measure_ring(jar, output, ring, args.full):
            rows.append(row)
            controls.write_table(output / "summary.csv", rows)
            print_measurement(row)
    print(f"Full angular statistics in {output / 'summary.csv'}")
    return int(any(row['reference_check'] == 'FAIL' for row in rows))


if __name__ == "__main__":
    raise SystemExit(main())
