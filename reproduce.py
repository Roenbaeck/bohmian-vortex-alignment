"""Reproduce the Cartesian grid and small-circle tests for planar vortex alignment."""

import argparse
import csv
from pathlib import Path

import numpy as np

STATES = ("centred", "shifted", "two_nodes", "anisotropic")
SHIFT = 1.0 + 0.6j
HALF_SEPARATION = 1.0
LAMBDA = 0.5
AMPLITUDE_MIN = 5e-3
CURRENT_MIN = 1e-6
GRIDS = (201, 401, 801)


def sample(state, z):
    """Return psi, q = d_z^2 log(psi), and j = J_x + i J_y in oscillator units.

    For psi = L exp(-|z|^2/2), the envelope makes no contribution to q.
    The derivatives of the real envelope cancel from the imaginary current.
    """
    envelope = np.exp(-0.5 * (z.real**2 + z.imag**2))
    if state == "anisotropic":
        factor = z + LAMBDA * z.conj()
        dx, dy, dz, dzz = 1 + LAMBDA, 1j * (1 - LAMBDA), 1.0, 0.0
    elif state == "two_nodes":
        factor = z**2 - HALF_SEPARATION**2
        dx, dy, dz, dzz = 2 * z, 2j * z, 2 * z, 2.0
    elif state in ("centred", "shifted"):
        factor = z if state == "centred" else z - SHIFT
        dx, dy, dz, dzz = 1.0, 1j, 1.0, 0.0
    else:
        raise ValueError(f"unknown state {state!r}")
    with np.errstate(divide="ignore", invalid="ignore"):
        q = (factor * dzz - dz**2) / factor**2
    j = envelope**2 * ((factor.conj() * dx).imag + 1j * (factor.conj() * dy).imag)
    return factor * envelope, q, j


def finite_current(psi, step):
    """The first array index is y. Use one-sided order-two stencils on the edge."""
    dy, dx = np.gradient(psi, step, step, edge_order=2)
    return (psi.conj() * dx).imag + 1j * (psi.conj() * dy).imag


def angle(q, j):
    """Unsigned horizontal-line error in radians on regular points only."""
    return 0.5 * np.abs(np.angle(q * j**2))


def grid_row(state, n):
    x = np.linspace(-3.0, 3.0, n)
    step = x[1] - x[0]
    z = x[None, :] + 1j * x[:, None]
    psi, q, exact = sample(state, z)
    current = finite_current(psi, step)
    keep = (
        (np.abs(psi) >= AMPLITUDE_MIN)
        & np.isfinite(q) & (q != 0)
        & (np.abs(current) > CURRENT_MIN)
        & (exact != 0)
    )
    if not keep.any():
        raise ValueError("empty comparison grid")
    error = angle(q[keep], current[keep])
    reference = angle(q[keep], exact[keep])
    return dict(
        state=state, n=n, step=6 / (n - 1), retained=int(keep.sum()),
        alpha_fd=np.mean(np.sin(error)),
        rms_deg=np.degrees(np.sqrt(np.mean(error**2))),
        p95_deg=np.degrees(np.quantile(error, 0.95, method="linear")),
        alpha_exact=np.mean(np.sin(reference)),
    )


def ring_row(radius, n=16384):
    """A positive-winding zero with quadratic terms and a smooth phase gradient.

    Evaluate the derivatives directly at equal angles. The grid masks would
    eventually suppress the entire circle, so they do not apply here.
    """
    phi = 2 * np.pi * np.arange(n) / n
    z = radius * np.exp(1j * phi)
    factor = z + LAMBDA * z.conj() + z**2 / 4
    dx = 1 + LAMBDA + z / 2
    dy = 1j * (1 - LAMBDA + z / 2)
    # psi = factor * exp(-|z|^2/2 + i x). Both exponent terms have zero d_z^2.
    q = (factor / 2 - (1 + z / 2)**2) / factor**2
    j = np.exp(-radius**2) * (
        (factor.conj() * dx).imag + np.abs(factor)**2
        + 1j * (factor.conj() * dy).imag
    )
    if not np.all(np.isfinite(q) & (q != 0) & (j != 0)):
        raise ValueError("select a regular circle")
    error = angle(q, j)
    limit = np.abs(np.angle(1 + LAMBDA * np.exp(-2j * phi)))
    return dict(radius=radius, angles=n,
                mean_sine=np.mean(np.sin(error)),
                maximum_deg=np.degrees(np.max(error)),
                sup_difference_deg=np.degrees(np.max(np.abs(error - limit))))


def write_results(path, rows):
    rows = list(rows)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: format(v, ".12g") if isinstance(v, float) else v
                             for k, v in row.items()})
    print(path.read_text(encoding="utf-8"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("build"))
    out = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    write_results(out / "grid.csv", (grid_row(s, n) for n in GRIDS for s in STATES))
    write_results(out / "rings.csv", (ring_row(2.0**(-k)) for k in (3, 5, 7, 9, 11)))


if __name__ == "__main__":
    main()
