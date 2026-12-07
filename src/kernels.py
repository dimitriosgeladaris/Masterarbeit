"""
Kernels for the Stokes, Navier--Stokes and Burgers recovery.

* Radial generators of the thesis (Table "div_free_radial_h"): the Gaussian
  (Example "Gaussian") and the Matern function of minimal order tau = (d+5)/2
  (Example "Explicit Matern profiles"). They are used for every factor of the
  kernels: the velocity generator varphi_u, the pressure kernel varphi_p and the
  temporal factor psi (the same family in dimension 1).
* Matrix-valued velocity--pressure kernels K = psi(t - t') diag(W, varphi_p) and
  their collocation functionals (see below).

Dimitrios Geladaris 12/2026
"""

from abc import ABC, abstractmethod
from fractions import Fraction

import numpy as np
from scipy.special import gammainc, gamma as gamma_function


# =============================================================================
# Matrix-valued velocity--pressure kernels for the Stokes, Navier--Stokes and
# Burgers solvers (thesis Sections "Optimal Recovery for the Stokes Equations"
# and "Nonlinear Optimal Recovery for the Navier--Stokes Equations").
# =============================================================================
#
# Conventions
# -----------
# * A spatial generator is radial, varphi(z) = phi(||z||_2). We write it in the
#   squared distance s = ||z||^2 as varphi(z) = f(s). All Cartesian derivatives
#   of z -> f(||z||^2) are polynomials in z whose coefficients are the
#   s-derivatives f^(k)(s):
#       d_a f             = 2 f'  z_a
#       d_a d_b f         = 2 f'  delta_ab + 4 f'' z_a z_b
#       d_a d_b d_c f     = 4 f'' S3_abc   + 8 f''' z_a z_b z_c
#       d_a d_b d_c d_e f = 4 f'' S4_abce  + 8 f''' S6_abce + 16 f'''' z_a z_b z_c z_e
#   with the symmetrised products S3, S4, S6 defined below. The coefficients
#   f^(k)(s) are smooth at s = 0, so the exact coincident-point limits (x = x',
#   also for t != t') are obtained by evaluating the same expressions at r = 0;
#   no quotient such as phi'(r)/r is ever formed. Dictionary to the radial
#   quotients of the thesis (eqs. radial_first -- radial_origin):
#       phi'(r)/r = 2 f',     phi''(r) = 2 f' + 4 s f'',
#       b_0(r)/r^2 = (phi'' - phi'/r)/r^2 = 4 f'',
#       Delta phi   = 2 d f' + 4 s f'',
#       Delta^2 phi = 4 d (d+2) f'' + 16 (d+2) s f''' + 16 s^2 f''''.
#   At r = 0 this gives phi''(0) = 2 f'(0), phi''''(0) = 12 f''(0), hence the
#   thesis limits Delta phi(0) = d phi''(0), Delta^2 phi(0) = d(d+2)/3 phi''''(0).
# * The radial average h of eq. (div_free_radial_h) is written as h(r) = q(s).
#   Its s-derivatives satisfy q^(k)(0) = f^(k)(0)/(d+2k). With H(z) = h(r) z =
#   grad Q(z) (Q' = q/2 in s), Proposition "Projected kernel for radial
#   functions" reads Phi_div = varphi I_d - Hess Q, i.e.
#       Phi_div(z) = (f - q) I_d - 2 q' z z^T,
#   so A = phi - h = f - q and B = (d h - phi)/r^2 = -2 q' in the thesis'
#   notation. Moreover Delta Q = varphi (ODE r h' = phi - d h), which gives
#   Delta Phi_div = Delta varphi I_d - Hess varphi = -Phi_diff[varphi]
#   (eq. div_free_projected_laplacian). Hence Laplacians of Phi_div only need
#   derivatives of varphi, exactly as in eq. (stokes_divfree_entries).
# * Kernel arguments: a row functional acts on the first argument (t, x), a
#   column functional on the second argument (t', x'). With z = x - x' and
#   theta = t - t' we have d/dx = d/dz and d/dx' = -d/dz, d/dt = d/dtheta and
#   d/dt' = -d/dtheta; every derivative in the second argument carries a sign.
# * Point arrays: stationary problems use rows x (shape (N, d)); time-dependent
#   problems use rows (t, x) (shape (N, 1 + d)), as in grids.py.


def _ball_moment(n, x):
    """I_n(x) = int_0^1 t^(n-1) exp(-x t^2) dt for x >= 0 and n > 0.

    As in Example "Gaussian" (eq. div_free_radial_h):
        I_n(x) = gamma(n/2, x) / (2 x^(n/2))   for x > 0,     I_n(0) = 1/n,
    with the lower incomplete gamma function gamma(a, x) = gammainc(a, x) Gamma(a).
    For n = d and x = r^2 this is h(r), with h(0) = phi(0) / d.
    """
    x = np.asarray(x, dtype=float)
    pos = x > 0
    xp = np.where(pos, x, 1.0)
    value = gammainc(0.5 * n, xp) * gamma_function(0.5 * n) / (2.0 * xp ** (0.5 * n))
    return np.where(pos, value, 1.0 / n)


class RadialProfile(ABC):
    """Radial generator varphi(z) = phi(||z||) = f(||z||^2) on R^dim.

    Subclasses return the s-derivatives f^(k)(s) and the s-derivatives of the
    radial average h(r) = q(s) of eq. (div_free_radial_h), evaluated at s = r^2.
    ``smoothness`` is the largest n such that varphi is C^n on R^dim; derivative
    tensors of order <= smoothness are exact at s = 0 (see the subclasses), higher
    ones are only defined for z != 0.
    """

    smoothness = np.inf

    def __init__(self, dim, ep=1.0):
        self.dim = int(dim)
        self.ep = float(ep)

    @abstractmethod
    def f(self, s, k):
        """k-th derivative of f with respect to s, evaluated at s (array)."""

    def h(self, s, k):
        """k-th s-derivative of the radial average h, evaluated at s."""
        raise NotImplementedError(f"{self.name}: radial average h not available.")

    # Thesis notation (radius-based), used for documentation and tests.
    def phi(self, r):
        return self.f(np.asarray(r, float) ** 2, 0)

    def h_radial(self, r):
        return self.h(np.asarray(r, float) ** 2, 0)

    def __str__(self):
        return f"{self.name}(dim={self.dim}, ep={self.ep:g})"


class GaussianProfile(RadialProfile):
    """Gaussian phi(r) = exp(-(ep r)^2), i.e. f(s) = exp(-ep^2 s).

    Radial average (Example "Gaussian" with the scaling remark):
        h(r) = gamma(d/2, (ep r)^2) / (2 (ep r)^d),
    e.g. h(r) = (1 - exp(-(ep r)^2)) / (2 (ep r)^2) for d = 2. Its
    s-derivatives are q^(k)(s) = (-ep^2)^k I_{d+2k}(ep^2 s).
    """

    name = "gauss"

    def f(self, s, k):
        a = self.ep ** 2
        return (-a) ** k * np.exp(-a * np.asarray(s, float))

    def h(self, s, k):
        a = self.ep ** 2
        return (-a) ** k * _ball_moment(self.dim + 2 * k, a * np.asarray(s, float))


def _matern_laurent(k):
    """Coefficients a_j of D^k [exp(-u) (u^2 + 3u + 3)] = exp(-u) sum_j a_j u^j, D = (1/u) d/du.

    Exact rationals; D(exp(-u) u^j) = exp(-u) (j u^(j-2) - u^(j-1)). For k >= 3 negative
    powers appear (the generator is only C^4). All a_j of one k have the sign (-1)^k.
    """
    coeffs = {0: Fraction(3), 1: Fraction(3), 2: Fraction(1)}
    for _ in range(k):
        new = {}
        for j, a in coeffs.items():
            new[j - 2] = new.get(j - 2, 0) + j * a
            new[j - 1] = new.get(j - 1, 0) - a
        coeffs = {j: a for j, a in new.items() if a != 0}
    return sorted((j, float(a)) for j, a in coeffs.items())


class MaternProfile(RadialProfile):
    """Matern function of minimal order tau = (d+5)/2 (Example "Explicit Matern profiles").

    eq. (div_free_matern_function) with Bessel order tau - d/2 = 5/2:
        phi(r) = c_tau sqrt(pi/2) exp(-r) (r^2 + 3 r + 3),   c_tau = 2^(1-tau) / Gamma(tau),
    e.g. phi_{7/2}(r) = exp(-r) (r^2 + 3r + 3) / 15 for d = 2 and
    phi_4(r) = sqrt(pi/2) exp(-r) (r^2 + 3r + 3) / 48 for d = 3; hat(varphi) = (1 + ||omega||^2)^(-tau).
    It is the smallest such order with tau > d/2 + 2, so varphi is C^4 (not C^5) on R^d,
    exactly what the momentum x momentum blocks of phi I_d and Phi_div need. In d = 1
    (temporal factor psi, Burgers) tau = 3. Shape parameter: r -> ep r.

    s-derivatives. With D = (1/r) d/dr, f^(k)(s) = 2^(-k) D^k phi, a closed form
    exp(-r) sum_j a_j r^j (``_matern_laurent``). For k >= 3 it is singular at s = 0
    (a_j with j < 0), but in a Cartesian derivative tensor of order n <= 4, f^(k) multiplies
    a monomial of degree 2k - n in z, so these terms vanish at z = 0 and are set to 0 there:
    this gives the exact coincident-point limits of all derivatives up to order 4, e.g.
    Delta^2 phi(0) = d (d+2)/3 phi''''(0) (eq. radial_origin).

    Radial average. By eq. (div_free_radial_h), q(s) = h(r) = int_0^1 t^(d-1) f(s t^2) dt, so
    q^(k)(s) = int_0^1 t^(d-1+2k) f^(k)(s t^2) dt = 2^(-k) r^(-d-2k) int_0^r u^(d-1+2k) D^k phi(u) du.
    Each term u^m exp(-u) integrates to the lower incomplete gamma function gamma(m+1, r)
    (as for the Gaussian, eq. div_free_radial_h), hence
        q^(k)(s) = 2^(-k) c_tau sqrt(pi/2) r^(-d-2k) sum_j a_j gamma(d + 2k + j, r),
    a sum of terms of one sign. For k = 0 this is the thesis' h_{7/2} (eq. div_free_matern_h_2d)
    and h_4 (recursion div_free_matern_recursion), written without the cancellation of
    1 - exp(-r)(...) at small r. At r = 0: q^(k)(0) = f^(k)(0)/(d+2k), in particular
    h(0) = phi(0)/d; the singular q^(k), k >= 3, are set to 0 as above.
    """

    name = "matern"
    smoothness = 4

    def __init__(self, dim, ep=1.0):
        super().__init__(dim, ep)
        self.tau = (self.dim + 5) / 2.0
        self.c = 2.0 ** (1.0 - self.tau) / gamma_function(self.tau) * np.sqrt(np.pi / 2.0)
        self._laurent = {}

    def _terms(self, k):
        if k not in self._laurent:
            self._laurent[k] = _matern_laurent(k)
        return self._laurent[k]

    def f(self, s, k):
        a = self.ep ** 2
        rho = np.sqrt(a * np.asarray(s, float))
        pos = rho > 0
        rho_safe = np.where(pos, rho, 1.0)
        value = np.zeros_like(rho)
        for j, c in self._terms(k):
            if j == 0:
                value = value + c
            else:      # rho^j -> 0 at rho = 0 for j > 0; j < 0: see the class docstring
                value = value + np.where(pos, c * rho_safe ** j, 0.0)
        return a ** k * 2.0 ** (-k) * self.c * np.exp(-rho) * value

    def h(self, s, k):
        a, d = self.ep ** 2, self.dim
        rho = np.sqrt(a * np.asarray(s, float))
        pos = rho > 0
        rho_safe = np.where(pos, rho, 1.0)
        value = np.zeros_like(rho)
        limit = 0.0
        for j, c in self._terms(k):
            m = d + 2 * k + j                     # int_0^r u^(m-1) exp(-u) du = gamma(m, r)
            value = value + c * gamma_function(m) * gammainc(m, rho_safe)
            if j == 0:
                limit = c / (d + 2 * k)
        value = np.where(pos, value / rho_safe ** (d + 2 * k), limit)
        return a ** k * 2.0 ** (-k) * self.c * value


PROFILE_CLASSES = {"Gaussian": GaussianProfile, "Matern": MaternProfile}


def make_profile(name, dim, ep):
    """Instantiate a radial generator by name: 'Gaussian' or 'Matern' (minimal order (d+5)/2)."""
    if name not in PROFILE_CLASSES:
        raise ValueError(f"Unknown radial generator '{name}'. Available: {', '.join(PROFILE_CLASSES)}")
    return PROFILE_CLASSES[name](dim=dim, ep=ep)


# --- symmetrised tensor products used by the radial derivative formulas ------
def _sym3(Z, I):
    """S3_abc = delta_ab z_c + delta_ac z_b + delta_bc z_a."""
    return (np.einsum("ab,...c->...abc", I, Z)
            + np.einsum("ac,...b->...abc", I, Z)
            + np.einsum("bc,...a->...abc", I, Z))


def _sym4(I):
    """S4_abce = delta_ab delta_ce + delta_ac delta_be + delta_ae delta_bc."""
    return (np.einsum("ab,ce->abce", I, I)
            + np.einsum("ac,be->abce", I, I)
            + np.einsum("ae,bc->abce", I, I))


def _sym6(Z, I):
    """S6_abce: the six products delta_.. z_. z_. over all index pairs."""
    zz = np.einsum("...a,...b->...ab", Z, Z)
    return (np.einsum("ab,...ce->...abce", I, zz)
            + np.einsum("ac,...be->...abce", I, zz)
            + np.einsum("ae,...bc->...abce", I, zz)
            + np.einsum("bc,...ae->...abce", I, zz)
            + np.einsum("be,...ac->...abce", I, zz)
            + np.einsum("ce,...ab->...abce", I, zz))


def _radial_derivatives(Z, g, orders):
    """Cartesian derivatives of z -> G(||z||^2) from its s-derivatives.

    g is a callable k -> G^(k)(s) (arrays shaped like Z[..., 0]). Returns a dict
    with the requested entries 'grad' (..., d), 'hess' (..., d, d),
    'd3' (..., d, d, d) and 'd4' (..., d, d, d, d).
    """
    d = Z.shape[-1]
    I = np.eye(d)
    out = {}
    if "grad" in orders:
        out["grad"] = 2.0 * g(1)[..., None] * Z
    if "hess" in orders:
        out["hess"] = (2.0 * g(1)[..., None, None] * I
                       + 4.0 * g(2)[..., None, None] * np.einsum("...a,...b->...ab", Z, Z))
    if "d3" in orders:
        out["d3"] = (4.0 * g(2)[..., None, None, None] * _sym3(Z, I)
                     + 8.0 * g(3)[..., None, None, None]
                     * np.einsum("...a,...b,...c->...abc", Z, Z, Z))
    if "d4" in orders:
        out["d4"] = (4.0 * g(2)[..., None, None, None, None] * _sym4(I)
                     + 8.0 * g(3)[..., None, None, None, None] * _sym6(Z, I)
                     + 16.0 * g(4)[..., None, None, None, None]
                     * np.einsum("...a,...b,...c,...e->...abce", Z, Z, Z, Z))
    return out


class _LazyDerivs:
    """Caches f^(k)(s) (or q^(k)(s)) for one array of squared distances."""

    def __init__(self, fun, s):
        self.fun, self.s, self.cache = fun, s, {}

    def __call__(self, k):
        if k not in self.cache:
            self.cache[k] = self.fun(self.s, k)
        return self.cache[k]


def _laplacians(f, s, d):
    """Radial profiles Delta varphi, its s-derivative coefficient and Delta^2 varphi."""
    lap = 2.0 * d * f(1) + 4.0 * s * f(2)
    # grad Delta varphi = c_glap z,   c_glap = 2 (Delta varphi)'(s)
    c_glap = 4.0 * (d + 2) * f(2) + 8.0 * s * f(3)
    # Hess Delta varphi = c_glap I + c_hlap z z^T
    c_hlap = 8.0 * (d + 4) * f(3) + 16.0 * s * f(4)
    lap2 = 4.0 * d * (d + 2) * f(2) + 16.0 * (d + 2) * s * f(3) + 16.0 * s ** 2 * f(4)
    return lap, c_glap, c_hlap, lap2


class VelocityKernel(ABC):
    """Translation-invariant matrix-valued spatial velocity kernel W(x - x').

    The method ``tensors`` returns, for difference vectors Z = x - x' of shape
    (..., d), the requested derivative tensors (all derivatives in z):
        'W'     (..., d, d)          W_il(z)
        'dW'    (..., d, d, d)       [i, l, m]    d_m W_il
        'd2W'   (..., d, d, d, d)    [i, l, k, m] d_k d_m W_il
        'lapW'  (..., d, d)          Delta W_il
        'dlapW' (..., d, d, d)       [i, l, m]    d_m Delta W_il
        'lap2W' (..., d, d)          Delta^2 W_il
    """

    divergence_free = False
    name = "abstract"
    # Order of the derivatives of the generator varphi contained in each tensor.
    ORDER = {"W": 0, "dW": 1, "d2W": 2, "lapW": 2, "dlapW": 3, "lap2W": 4}

    def __init__(self, profile: RadialProfile):
        self.profile = profile
        self.dim = profile.dim

    @abstractmethod
    def tensors(self, Z, need):
        pass

    def _check_smoothness(self, s, need):
        """Refuse tensors at z = 0 that need more derivatives than varphi has there."""
        order = max(self.ORDER[n] for n in need)
        if order > self.profile.smoothness and np.any(s == 0):
            raise ValueError(
                f"{self.name}: the tensors {', '.join(need)} contain derivatives of order {order} "
                f"of the generator {self.profile}, which is only C^{self.profile.smoothness}; "
                f"they are unbounded or undefined at coincident points (z = 0).")

    def matrix(self, X, Y):
        """Block matrix [W(x_j - y_q)] of shape (d N_X, d N_Y)."""
        Z = np.atleast_2d(X)[:, None, :] - np.atleast_2d(Y)[None, :, :]
        W = self.tensors(Z, ("W",))["W"]
        n1, n2, d, _ = W.shape
        return W.transpose(0, 2, 1, 3).reshape(n1 * d, n2 * d)

    def __str__(self):
        return f"{self.name}[{self.profile}]"


class DiagonalVelocityKernel(VelocityKernel):
    """Componentwise kernel W(z) = varphi_u(z) I_d (eq. stokes_diagonal_kernel), d >= 1."""

    divergence_free = False
    name = "diagonal"

    def tensors(self, Z, need):
        d = Z.shape[-1]
        I = np.eye(d)
        s = np.sum(Z * Z, axis=-1)
        self._check_smoothness(s, need)
        f = _LazyDerivs(self.profile.f, s)
        out = {}
        if "W" in need:
            out["W"] = f(0)[..., None, None] * I
        if "dW" in need:
            grad = _radial_derivatives(Z, f, ("grad",))["grad"]
            out["dW"] = np.einsum("il,...m->...ilm", I, grad)
        if "d2W" in need:
            hess = _radial_derivatives(Z, f, ("hess",))["hess"]
            out["d2W"] = np.einsum("il,...km->...ilkm", I, hess)
        if {"lapW", "dlapW", "lap2W"} & set(need):
            lap, c_glap, _, lap2 = _laplacians(f, s, d)
            if "lapW" in need:
                out["lapW"] = lap[..., None, None] * I
            if "dlapW" in need:
                out["dlapW"] = np.einsum("il,...m->...ilm", I, c_glap[..., None] * Z)
            if "lap2W" in need:
                out["lap2W"] = lap2[..., None, None] * I
        return out


class DivergenceFreeVelocityKernel(VelocityKernel):
    """Fourier-projected divergence-free kernel W = Phi_div (eq. Phi_div), d >= 2.

    Implemented through the radial representation of Proposition
    "Projected kernel for radial functions",
        Phi_div(z) = (phi(r) - h(r)) I_d + (d h(r) - phi(r)) z z^T / r^2,
    with the radial average h of the generator phi. This kernel reproduces the
    divergence-free subspace of H_{varphi I_d} with the inherited norm (Fourier
    weight hat(varphi) P(omega)); it is *not* the differential kernel
    (-Delta I + grad grad^T) varphi, whose Fourier weight is
    ||omega||^2 hat(varphi) P(omega). Only its Laplacians coincide with
    differential constructions: Delta Phi_div = -Phi_diff[varphi].
    """

    divergence_free = True
    name = "divfree"

    def __init__(self, profile: RadialProfile):
        if profile.dim < 2:
            raise ValueError("The divergence-free kernel requires spatial dimension d >= 2.")
        super().__init__(profile)

    def tensors(self, Z, need):
        d = Z.shape[-1]
        I = np.eye(d)
        s = np.sum(Z * Z, axis=-1)
        self._check_smoothness(s, need)
        f = _LazyDerivs(self.profile.f, s)
        q = _LazyDerivs(self.profile.h, s)
        # s-derivatives of the potential Q with grad Q = h(r) z (Q' = q/2).
        Q = lambda k: 0.5 * q(k - 1)
        out = {}
        if "W" in need:
            hessQ = _radial_derivatives(Z, Q, ("hess",))["hess"]
            out["W"] = f(0)[..., None, None] * I - hessQ
        if "dW" in need:
            g_phi = _radial_derivatives(Z, f, ("grad",))["grad"]
            d3Q = _radial_derivatives(Z, Q, ("d3",))["d3"]
            out["dW"] = np.einsum("il,...m->...ilm", I, g_phi) - d3Q
        if "d2W" in need:
            h_phi = _radial_derivatives(Z, f, ("hess",))["hess"]
            d4Q = _radial_derivatives(Z, Q, ("d4",))["d4"]
            out["d2W"] = np.einsum("il,...km->...ilkm", I, h_phi) - d4Q
        if {"lapW", "dlapW", "lap2W"} & set(need):
            lap, c_glap, c_hlap, lap2 = _laplacians(f, s, d)
            zz = np.einsum("...a,...b->...ab", Z, Z)
            if "lapW" in need:
                # Delta Phi_div = Delta varphi I - Hess varphi = -Phi_diff[varphi]
                h_phi = _radial_derivatives(Z, f, ("hess",))["hess"]
                out["lapW"] = lap[..., None, None] * I - h_phi
            if "dlapW" in need:
                d3_phi = _radial_derivatives(Z, f, ("d3",))["d3"]
                out["dlapW"] = np.einsum("il,...m->...ilm", I, c_glap[..., None] * Z) - d3_phi
            if "lap2W" in need:
                # Delta^2 Phi_div = Delta^2 varphi I - Hess Delta varphi = -Phi_diff[Delta varphi]
                hess_lap = c_glap[..., None, None] * I + c_hlap[..., None, None] * zz
                out["lap2W"] = lap2[..., None, None] * I - hess_lap
        return out


VELOCITY_KERNELS = {"diagonal": DiagonalVelocityKernel, "divfree": DivergenceFreeVelocityKernel}


def make_velocity_kernel(kind, profile):
    """Select the velocity kernel: 'diagonal' (varphi I_d) or 'divfree' (Phi_div)."""
    if kind not in VELOCITY_KERNELS:
        raise ValueError(f"Unknown velocity kernel '{kind}'. Available: {', '.join(VELOCITY_KERNELS)}")
    return VELOCITY_KERNELS[kind](profile)


class RadialScalarKernel:
    """Scalar kernel varphi_p(x - x') for the pressure (value, gradient, Hessian in z)."""

    def __init__(self, profile: RadialProfile):
        self.profile = profile
        self.dim = profile.dim

    def tensors(self, Z, need):
        s = np.sum(Z * Z, axis=-1)
        f = _LazyDerivs(self.profile.f, s)
        out = {}
        if "phi" in need:
            out["phi"] = f(0)
        out.update(_radial_derivatives(Z, f, [o for o in ("grad", "hess") if o in need]))
        return out

    def __str__(self):
        return f"scalar[{self.profile}]"


class VelocityPressureKernel:
    """Joint kernel K = psi(t - t') diag(W(x - x'), varphi_p(x - x')) and its functionals.

    Stationary (time_kernel=None): K(x, x') = diag(W, varphi_p) (eq. stokes_joint_kernel).
    Time dependent: the space--time product kernel (eq. ns_product_kernel). The
    temporal factor psi(theta) = f_t(theta^2) is a radial generator of dimension 1
    (GaussianProfile or MaternProfile with dim = 1).
    pressure=None removes the pressure unknown (used for Burgers).

    Functional types (each acts on the joint unknown v = (u, p)):
        'L'  momentum, d per point:  (d_t) u_i - nu Delta u_i + d_i p
             (d_t only for time-dependent kernels, d_i p only with pressure)
        'V'  velocity value u_i, d per point (thesis types B, B_0 and U)
        'D'  divergence sum_k d_k u_k, 1 per point
        'G'  velocity gradient d_k u_i, d^2 per point in lexicographic order (i, k)
        'P'  pressure value p, 1 per point (evaluation only)
    Points are ordered first by point and then by component, as in the thesis.
    """

    # Velocity tensors needed by each spatial pair (row, column), D -> G.
    _NEEDS = {("V", "V"): ("W",), ("V", "G"): ("dW",), ("G", "V"): ("dW",), ("G", "G"): ("d2W",),
              ("L", "V"): ("lapW",), ("V", "L"): ("lapW",), ("L", "G"): ("dlapW",),
              ("G", "L"): ("dlapW",), ("L", "L"): ("lap2W",)}

    def __init__(self, velocity: VelocityKernel, pressure: RadialScalarKernel = None,
                 time_kernel: RadialProfile = None, nu=1.0):
        if pressure is not None and pressure.dim != velocity.dim:
            raise ValueError("Velocity and pressure kernels must have the same spatial dimension.")
        if time_kernel is not None and time_kernel.dim != 1:
            raise ValueError("The temporal factor must be a 1D kernel (dim = 1).")
        self.velocity = velocity
        self.pressure = pressure
        self.time_kernel = time_kernel
        self.nu = float(nu)
        self.dim = velocity.dim

    @property
    def has_time(self):
        return self.time_kernel is not None

    @property
    def has_pressure(self):
        return self.pressure is not None

    @property
    def divergence_free(self):
        return self.velocity.divergence_free

    def n_components(self, ftype):
        d = self.dim
        return {"L": d, "V": d, "D": 1, "G": d * d, "P": 1}[ftype]

    def split(self, X):
        """Split points into (t, x); t is None for stationary kernels."""
        X = np.atleast_2d(np.asarray(X, dtype=float))
        if self.has_time:
            if X.shape[1] != 1 + self.dim:
                raise ValueError(f"Expected points (t, x) with {1 + self.dim} columns, got {X.shape[1]}.")
            return X[:, 0], X[:, 1:]
        if X.shape[1] != self.dim:
            raise ValueError(f"Expected points x with {self.dim} columns, got {X.shape[1]}.")
        return None, X

    # ------------------------------------------------------------------ time
    def temporal_factors(self, t_row, t_col):
        """psi(theta), psi'(theta), psi''(theta) for theta = t - t' (exact at theta = 0).

        With psi(theta) = f_t(s), s = theta^2: psi' = 2 f_t'(s) theta, psi'' = 2 f_t'(s) + 4 s f_t''(s).
        """
        theta = t_row[:, None] - t_col[None, :]
        s = theta ** 2
        f = self.time_kernel.f
        f1 = f(s, 1)
        return f(s, 0), 2.0 * f1 * theta, 2.0 * f1 + 4.0 * s * f(s, 2)

    # --------------------------------------------------------------- spatial
    def spatial_block(self, A, C, Z):
        """Spatial Stokes block function K^S_AC(x, x') for z = x - x'.

        Returns an array (N1, N2, q_A, q_C). Here 'L' is the *spatial* momentum
        functional -nu Delta u_i + d_i p; the temporal factor and d_t are added in
        ``block``. Formulas: eqs. (stokes_block_entries), (ns_momentum_blocks)
        -- (ns_derivative_blocks) with psi = 1.
        """
        d = self.dim
        n1, n2 = Z.shape[:2]
        if A == "D":
            X = self.spatial_block("G", C, Z).reshape(n1, n2, d, d, -1)
            return np.einsum("...iic->...c", X)[:, :, None, :]
        if C == "D":
            X = self.spatial_block(A, "G", Z).reshape(n1, n2, -1, d, d)
            return np.einsum("...aii->...a", X)[:, :, :, None]
        if A == "P" or C == "P":
            if not self.has_pressure:
                raise ValueError("This kernel has no pressure component.")
            qa, qc = self.n_components(A), self.n_components(C)
            if A == "P" and C == "P":
                return self.pressure.tensors(Z, ("phi",))["phi"][:, :, None, None]
            if A == "P" and C == "L":       # d/dx'_l varphi_p = -d_l varphi_p(z)
                return -self.pressure.tensors(Z, ("grad",))["grad"][:, :, None, :]
            if A == "L" and C == "P":       # d/dx_i varphi_p = d_i varphi_p(z)
                return self.pressure.tensors(Z, ("grad",))["grad"][:, :, :, None]
            return np.zeros((n1, n2, qa, qc))

        nu = self.nu
        T = self.velocity.tensors(Z, self._NEEDS[(A, C)])
        if (A, C) == ("V", "V"):
            out = T["W"]
        elif (A, C) == ("V", "G"):          # d/dx'_m W_il = -d_m W_il
            out = -T["dW"].reshape(n1, n2, d, d * d)
        elif (A, C) == ("G", "V"):          # d/dx_k W_il = d_k W_il, rows (i, k)
            out = T["dW"].transpose(0, 1, 2, 4, 3).reshape(n1, n2, d * d, d)
        elif (A, C) == ("G", "G"):          # d/dx_k d/dx'_m W_il = -d_k d_m W_il
            out = -T["d2W"].transpose(0, 1, 2, 4, 3, 5).reshape(n1, n2, d * d, d * d)
        elif (A, C) in (("L", "V"), ("V", "L")):
            out = -nu * T["lapW"]
        elif (A, C) == ("L", "G"):          # (-nu Delta_x)(-d_m) W_il
            out = nu * T["dlapW"].reshape(n1, n2, d, d * d)
        elif (A, C) == ("G", "L"):          # d_k (-nu Delta_x') W_il, rows (i, k)
            out = -nu * T["dlapW"].transpose(0, 1, 2, 4, 3).reshape(n1, n2, d * d, d)
        elif (A, C) == ("L", "L"):
            out = nu ** 2 * T["lap2W"]
            if self.has_pressure:           # d/dx_i d/dx'_l varphi_p = -Hess varphi_p
                out = out - self.pressure.tensors(Z, ("hess",))["hess"]
        else:
            raise ValueError(f"Unknown functional pair ({A}, {C}).")
        return out

    # ------------------------------------------------------------ full block
    def block(self, A, X_row, C, X_col, row_mask=None, col_mask=None):
        """Generalized Gram block [lambda^x mu^{x'} K] for functional types A (rows), C (columns).

        Time-dependent kernels use eq. (ns_radial_product_blocks) in general form:
            K_AC = psi K^S_AC + [A=L] psi' K^S_VC - [C=L] psi' K^S_AV - [A=L][C=L] psi'' K^S_VV,
        i.e. the time derivative of a momentum row (column) replaces that
        momentum functional by the velocity value of the same component.
        row_mask / col_mask (boolean, shape (N, q)) select retained components,
        e.g. the gradient entries J_j.
        """
        t1, x1 = self.split(X_row)
        t2, x2 = self.split(X_col)
        Z = x1[:, None, :] - x2[None, :, :]
        K = self.spatial_block(A, C, Z)
        if self.has_time:
            psi0, psi1, psi2 = self.temporal_factors(t1, t2)
            K = psi0[:, :, None, None] * K
            if A == "L":
                K = K + psi1[:, :, None, None] * self.spatial_block("V", C, Z)
            if C == "L":
                K = K - psi1[:, :, None, None] * self.spatial_block(A, "V", Z)
            if A == "L" and C == "L":
                K = K - psi2[:, :, None, None] * self.spatial_block("V", "V", Z)
        n1, n2, qa, qc = K.shape
        K = K.transpose(0, 2, 1, 3).reshape(n1 * qa, n2 * qc)
        if row_mask is not None:
            K = K[np.asarray(row_mask, bool).ravel(), :]
        if col_mask is not None:
            K = K[:, np.asarray(col_mask, bool).ravel()]
        return K

    def __str__(self):
        parts = [f"velocity={self.velocity}"]
        if self.has_pressure:
            parts.append(f"pressure={self.pressure}")
        if self.has_time:
            parts.append(f"time={self.time_kernel}")
        return "VelocityPressureKernel(" + ", ".join(parts) + f", nu={self.nu:g})"
