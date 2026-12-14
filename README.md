# Bohmian vortex alignment

Reproduce the two tables and two vector figures in *Quadratic Differentials and Probability-Current Alignment near Vortex Nodes in Bohmian Mechanics* by Lars Rönnbäck. The fixed version for the calculations is **v1.0.0**. All wavefunctions are specified by explicit formulas. No external data or random sampling is needed.

## Run the calculations

Use Python 3.12 and NumPy 2.3.5. From a checkout of this repository, run the following in a POSIX shell.

```sh
git checkout v1.0.0
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v
python reproduce.py
```

The script prints the results and writes `build/grid.csv` and `build/rings.csv`. Use `--out DIRECTORY` to change the destination. The tests cover the analytic controls, the two-node angle contours and singular points, anisotropic angular statistics, finite differences and the small-circle limit.

## Grid comparison

Each wavefunction is the stated factor times $\exp(-|z|^2/2)$, with $z=x+iy$. Overall constants are fixed as written because the masks use absolute thresholds.

| State | Factor | Points retained at $401^2$ | Mean sine, finite differences |
|---|---|---:|---:|
| centred | $z$ | 153436 | 0.000100824 |
| shifted | $z-(1+0.6i)$ | 153246 | 0.000110993 |
| two_nodes | $z^2-1$ | 159824 | 0.116605 |
| anisotropic | $z+0.5\bar z$ | 154096 | 0.335189 |

For Table 1, use the rows with `n=401`. The other rows give the grid refinement check. Each grid includes both endpoints on each axis of $[-3,3]^2$. The numerical current uses second-order central differences inside and second-order one-sided differences on the boundary. The coefficient $q=\partial_z^2\log\psi$ is evaluated from an explicit formula, even for the nonholomorphic example.

Keep points with amplitude at least 0.005, numerical current magnitude above $10^{-6}$, finite nonzero $q$, and nonzero exact current. Use the same mask for both current estimates. Each point has equal weight. For $j=J_x+iJ_y$, the smaller angle between the current line and the horizontal line is $d=|\arg(qj^2)|/2$. This formula handles direction reversals without tracing streamlines. The two alpha columns report dimensionless means of $\sin d$. RMS and the linearly interpolated 95th percentile use degrees. The analytic single-vortex means are zero in exact arithmetic. Their roundoff values vary by platform.

## Small circles

For Table 2, sample $(z+\bar z/2+z^2/4)\exp(-|z|^2/2+ix)$ at 16,384 equally spaced polar angles at each radius. Use the analytic current and coefficient with no amplitude mask. The maximum error approaches 30 degrees and the mean sine approaches $1/\pi$. The final column gives the largest absolute difference from the predicted angular profile over the sampled angles, in degrees.

## Vector figures

A LaTeX installation with PGF/TikZ and pdfLaTeX suffices. From the repository root, run

```sh
mkdir -p build
pdflatex -halt-on-error -output-directory=build figures.tex
```

The two panels in `two-nodes.tex` evaluate the directions and exact angular contours for roots at $-1$ and $1$. The plots in `anisotropy.tex` use exact ellipse and circle equations and angular profiles. The files are editable figure sources for inclusion in LaTeX. The wrapper `figures.tex` places both figures on a single page in `build/figures.pdf`.
