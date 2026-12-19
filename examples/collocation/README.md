# Full-collocation experiments

Full collocation (every functional of a point set) for the three problems of the greedy
experiments in `examples/greedy/`. Each problem has its own subfolder with thin experiment scripts
(settings block at the top). The shared code is in `examples/common/`:

| File | Content |
|---|---|
| `common/collocation_model.py` | driver: `build_kernel` (the kernels of the greedy drivers), `CollocationErrors` (thesis error measures + absolute RMS / max), `solve_stokes`, `solve_navier_stokes` (Gauss–Newton per strategy, test error of every iterate), printing |
| `common/collocation_plots.py` | figures in the project plot template (`plot_style.py`) |
| `common/flow_problems.py` | problems, grids and test meshes (`test_set`), shared with the greedy experiments |

Each script starts with `import _paths` (puts `examples/common` and `src` on `sys.path`) and has a
`run()` function; nothing is written unless `save_figures = True` (figures then go to
`<subfolder>/output/`).

## Comparison with the greedy experiments

The scripts use the problems, kernels (unscaled; DIAG / DIFF / DIV; Matérn of order (d+5)/2, and
(d+7)/2 for DIFF), test meshes and error measures (`Err_u`, `Err_p`, `Err_div`, `src/error_measures.py`)
of the greedy experiments, and report `M`, the number of scalar functionals. Their errors are
therefore directly comparable with the greedy convergence curves at the same `M`. The divergence of
DIAG is collocated at `X_D = X_L`. Gauss–Newton starts at `z~ = 0` (full steps and Armijo).

The two nonlinear scripts (`burgers_chen.py`, `taylor_green_collocation.py`) plot the loss function
over the Gauss–Newton steps, as Chen et al. do in Figures 2(b)–4(b) (figure `loss`). The loss is the
reduced objective `Phi(z~^(k)) = rho(z~^(k))^T K_Lambda^{-1} rho(z~^(k))` with the constraints
eliminated (their eq. (27); with the nugget of `K_Lambda`), at `k = 0` (`z~ = 0`), 1, ....
Stokes is linear and needs no Gauss–Newton iteration.

## Experiments

| Folder | Script | Experiment |
|---|---|---|
| `burgers/` | `burgers_chen.py` | Chen, Hosseini, Owhadi & Stuart (2021), Section 3.5.2, Figure 3: viscous Burgers, nu = 0.02, M = 2400 random points, Gaussian sigma = (1/20, 1/3), nugget 1e-10, full steps and Armijo |
| `burgers/` | `burgers_chen_table.py` | the same paper, Table 2: error over M = 600 ... 4800, 10 random point sets each |
| `stokes/` | `stokes_collocation.py` | Stokes, localized vortex (gamma = 50), one velocity kernel (DIAG / DIFF / DIV) on an n x n grid |
| `taylor_green/` | `taylor_green_collocation.py` | Navier–Stokes, Taylor–Green vortex, one velocity kernel (DIAG / DIV) on the 9^2 x 8 space–time grid, one Gauss–Newton strategy (full steps or Armijo) |

```bash
cd examples/collocation/burgers
python burgers_chen.py            # ~15 s
python burgers_chen_table.py      # ~7 min (M = 4800 needs about 4 GB memory)
cd ../stokes
python stokes_collocation.py      # < 1 s
cd ../taylor_green
python taylor_green_collocation.py  # ~10 s
```

### Burgers: Chen et al. (`burgers/`)

Translation of the paper's setting:

* **Functionals.** The paper collocates `delta, d_t, d_x, d_xx` at the interior points and
  eliminates `u_t`. Here, as in the thesis (`src/navier_stokes.py` with d = 1), we use
  `L^t = d_t - nu d_xx` (constrained) with the free `u, u_x` there. Both formulations have the same
  minimum-norm solution, and ours has M_Omega fewer functionals.
* **Nugget.** `SPDSolver` adds `eta diag(K_Lambda)`. This is the paper's `eta R` (Appendix A.1) up to
  the factor M_Omega / M on the derivative blocks.
* **Start and stopping.** Gauss–Newton starts at `z~ = 0`; the paper starts Table 2 from a random
  guess. Errors are the absolute RMS ("L2") and max ("Linf") errors on the paper's 60 x 60 grid.

Results (Gaussian, eps_u = 20, eps_t = 3, full steps):

| M | RMS (L2), mean of 10 draws | paper | max (Linf) | paper |
|---|---|---|---|---|
| 600 | 1.06e-1 | 1.75e-2 | 3.82e-1 | 6.61e-1 |
| 1200 | 6.58e-3 | 7.90e-3 | 4.99e-2 | 6.39e-2 |
| 2400 | 7.00e-4 | 8.65e-4 | 5.88e-3 | 5.50e-3 |
| 4800 | 5.90e-5 | 9.76e-5 | 5.53e-4 | 7.36e-4 |

At M = 2400, seed 0 (`burgers_chen.py`): full steps converge in 7 iterations, RMS 5.0e-4, max
5.1e-3. Armijo reaches the same field, then stops with `line_search_failed` at the minimizer
(round-off). At M = 600 the kernel width 1/20 under-resolves the problem: 3 of 10 draws stop at
30 iterations, and all errors lie between 6e-2 and 1.7e-1.

### Stokes (`stokes/`)

The localized vortex of the greedy experiment (gamma = 50, (a, b) = (0.5, 0.5), f != 0, u = 0 on
the boundary). Kernel and family are selected in the settings (`kernel`, `family`); the shape
parameters are those of the greedy experiment (`shape_parameters`, chosen there for M_max = 500).
With them the Gaussian Gram matrices become numerically singular beyond n = 23 (DIAG, DIV) or
n = 22 (DIFF), i.e. M ≈ 1000–1500; the Matérn ones stay factorizable up to n = 26 at least.

Err_u on the default 16 x 16 grid (M = 512 for DIFF / DIV, 708 for DIAG), with the final f-greedy
error at M_max = 500 (same kernel and shape parameters) in brackets:

| | DIAG | DIFF | DIV |
|---|---|---|---|
| Gaussian | 1.2e-3 [1.3e-3] | 5.0e-3 [2.3e-4] | 4.6e-4 [5.4e-5] |
| Matérn | 6.3e-2 [6.9e-2] | 3.6e-2 [2.4e-2] | 3.8e-2 [2.5e-2] |

Finer grids: Gaussian DIV reaches Err_u = 4.6e-6 at n = 23 (M = 1058), Matérn DIV 8.1e-3 at n = 26
(M = 1352). On the 16 x 16 grid the divergence-free kernels give max |div s_u| ≤ 5e-12.

### Taylor–Green (`taylor_green/`)

Kernel, family and Gauss–Newton strategy are selected in the settings. The (untuned) shape parameters
of the greedy experiment make the full-grid Gram matrices singular, so `shape_parameters` holds those
of the former collocation study (Gaussian DIV: eps_u = 6). Gaussian results: DIAG Err_u = 4.5e-2,
Err_p = 1.9e-1; DIV Err_u = 2.0e-2, Err_p = 1.5e-1, Err_div = 4e-13. Full steps and Armijo give the
same field.
