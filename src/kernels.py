"""
Kernels for the Stokes, Navier--Stokes and Burgers recovery.

Idea
----
All solvers use the joint velocity--pressure kernel (eqs. stokes_joint_kernel,
ns_product_kernel)

    K((t, x), (t', x')) = psi(t - t') diag( W(x - x'), varphi_p(x - x') ),

and need its generalized Gram blocks [lambda^x mu^x' K] for the collocation
functionals (momentum, velocity, divergence, gradient, pressure). Every factor
is built from a radial generator, so each block is a combination of Cartesian
derivatives of radial functions. These are computed from the derivatives of the
generator in the squared distance s = ||z||^2 (Section 2), which never forms
quotients like phi'(r)/r and gives the coincident-point limits (z = 0) exactly.

Structure
---------
1. Radial generators: Gaussian and Matern of minimal order (d+5)/2, used for
   varphi_u, varphi_p and (with d = 1) the temporal factor psi.
2. Radial calculus: derivative tensors and Laplacians of z -> g(||z||^2).
3. Velocity kernels W: varphi_u I_d (eq. stokes_diagonal_kernel) and the
   projected Phi_div (eq. Phi_div). Both provide the tensors D^m Delta^j W.
4. Pressure kernel varphi_p.
5. VelocityPressureKernel: assembles the Gram blocks, incl. the temporal factor.

Dimitrios Geladaris 12/2026
"""

from abc import ABC, abstractmethod
from fractions import Fraction
from math import factorial

import numpy as np
from scipy.special import gammainc, gamma as gamma_function


# =============================================================================
# 1. Radial generators
# =============================================================================
# A generator varphi(z) = phi(r), r = ||z||_2, is stored as f(s) = phi(sqrt(s)),
# s = r^2. A profile returns the s-derivatives f^(k)(s) and q^(k)(s) of the
# radial average h(r) = q(s) of eq. (div_free_radial_h), which Phi_div needs.
# Shape parameter ep: r -> ep r in phi and h (Remark div_free_radial_scaling).


def _ball_moment(n, x):
    """I_n(x) = int_0^1 t^(n-1) exp(-x t^2) dt = gamma(n/2, x) / (2 x^(n/2)),  I_n(0) = 1/n.

    gamma(a, x) is the lower incomplete gamma function. For n = d and x = r^2 this
    is the Gaussian radial average h(r) (Example div_free_gaussian).
    """
    x = np.asarray(x, dtype=float)
    pos = x > 0
    xp = np.where(pos, x, 1.0)
    value = gammainc(0.5 * n, xp) * gamma_function(0.5 * n) / (2.0 * xp ** (0.5 * n))
    return np.where(pos, value, 1.0 / n)


class RadialProfile(ABC):
    """Radial generator varphi(z) = phi(||z||) = f(||z||^2) on R^dim.

    ``smoothness`` is the largest n with varphi in C^n(R^dim). Derivative tensors
    of order <= smoothness are exact at z = 0; higher ones exist only for z != 0.
    """

    smoothness = np.inf

    def __init__(self, dim, ep=1.0):
        self.dim = int(dim)
        self.ep = float(ep)

    @abstractmethod
    def f(self, s, k):
        """k-th s-derivative of f at s (array)."""

    def h(self, s, k):
        """k-th s-derivative of the radial average h(r) = q(s) at s."""
        raise NotImplementedError(f"{self.name}: radial average h not available.")

    # Radius-based thesis notation phi(r), h(r) (used in tests and plots).
    def phi(self, r):
        return self.f(np.asarray(r, float) ** 2, 0)

    def h_radial(self, r):
        return self.h(np.asarray(r, float) ** 2, 0)

    def __str__(self):
        return f"{self.name}(dim={self.dim}, ep={self.ep:g})"


class GaussianProfile(RadialProfile):
    """Gaussian phi(r) = exp(-(ep r)^2), i.e. f(s) = exp(-ep^2 s) (Example div_free_gaussian).

    Radial average h(r) = gamma(d/2, (ep r)^2) / (2 (ep r)^d), with s-derivatives
    q^(k)(s) = (-ep^2)^k I_{d+2k}(ep^2 s) (differentiate under the integral in I_n).
    """

    name = "gauss"

    def f(self, s, k):
        a = self.ep ** 2
        return (-a) ** k * np.exp(-a * np.asarray(s, float))

    def h(self, s, k):
        a = self.ep ** 2
        return (-a) ** k * _ball_moment(self.dim + 2 * k, a * np.asarray(s, float))


def _matern_derivative_coefficients(k, n=2):
    """Coefficients a_j of D^k [exp(-u) P_n(u)] = exp(-u) sum_j a_j u^j, D = (1/u) d/du.

    P_n is the polynomial of the half-integer Bessel function (DLMF 10.49.1, 10.49.12),
        u^(n+1/2) K_(n+1/2)(u) = sqrt(pi/2) exp(-u) P_n(u),
        P_n(u) = sum_j p_(n,j) u^j,   p_(n,j) = (2n-j)! / (2^(n-j) (n-j)! j!),   e.g. P_2 = u^2 + 3u + 3.
    D maps exp(-u) u^j to exp(-u) (j u^(j-2) - u^(j-1)). Exact rationals; returns the
    sorted pairs (j, a_j). For k <= n, a_j = (-1)^k p_(n-k,j) (Remark div_free_matern_numerics);
    negative powers j appear for k > n (the generator is only C^(2n)).
    """
    coeffs = {j: Fraction(factorial(2 * n - j), 2 ** (n - j) * factorial(n - j) * factorial(j))
              for j in range(n + 1)}
    for _ in range(k):
        new = {}
        for j, a in coeffs.items():
            new[j - 2] = new.get(j - 2, 0) + j * a
            new[j - 1] = new.get(j - 1, 0) - a
        coeffs = {j: a for j, a in new.items() if a != 0}
    return sorted((j, float(a)) for j, a in coeffs.items())


class MaternProfile(RadialProfile):
    """Matern function phi_tau of eq. (div_free_matern_function), half-integer Bessel order n + 1/2.

    With tau = d/2 + n + 1/2 and c_tau = 2^(1-tau) / Gamma(tau), Lemma div_free_matern gives
        phi(r) = c_tau sqrt(pi/2) exp(-r) P_n(r),      hat(varphi) = (1 + ||omega||^2)^(-tau),
    and varphi is C^(2n), not C^(2n+1). The default n = 2 is the minimal order
    tau = (d+5)/2 > d/2 + 2 of the thesis (Example div_free_matern; C^4, enough for all Stokes
    blocks of varphi I_d and Phi_div), e.g. phi_{7/2}(r) = exp(-r)(r^2 + 3r + 3)/15 for d = 2;
    in d = 1 (psi) tau = 3.

    s-derivatives (Remark div_free_matern_numerics). f^(k)(s) = 2^(-k) D^k phi with
    D = (1/r) d/dr, a sum exp(-r) a_j r^j (``_matern_derivative_coefficients``); for k <= n this is
    c_tau sqrt(pi/2) (-1/2)^k exp(-r) P_(n-k)(r). For k > n it is singular at s = 0, but in a
    derivative tensor of order m <= 2n it multiplies a z-monomial of degree 2k - m > 0; it is
    therefore set to 0 at s = 0, which gives the exact limits, e.g.
    Delta^2 phi(0) = d(d+2)/3 phi''''(0) (eq. radial_origin).

    Radial average. Differentiating q(s) = int_0^1 t^(d-1) f(s t^2) dt under the integral
    (Remark div_free_matern_numerics) and integrating u^m exp(-u) to the lower incomplete gamma
    function gives
        q^(k)(s) = 2^(-k) c_tau sqrt(pi/2) r^(-d-2k) sum_j a_j gamma(d + 2k + j, r);
    for k = 0 this is eq. (div_free_matern_gamma). All a_j of one k have the sign (-1)^k, so
    there is no cancellation at small r. At r = 0: q^(k)(0) = f^(k)(0) / (d + 2k), in
    particular h(0) = phi(0)/d (Lemma div_free_matern); singular terms are set to 0.
    """

    name = "matern"
    BESSEL_N = 2

    def __init__(self, dim, ep=1.0):
        super().__init__(dim, ep)
        self.tau = (self.dim + 2 * self.BESSEL_N + 1) / 2.0
        self.c = 2.0 ** (1.0 - self.tau) / gamma_function(self.tau) * np.sqrt(np.pi / 2.0)
        self._coefficients = {}

    @property
    def smoothness(self):
        return 2 * self.BESSEL_N

    def _terms(self, k):
        if k not in self._coefficients:
            self._coefficients[k] = _matern_derivative_coefficients(k, self.BESSEL_N)
        return self._coefficients[k]

    def f(self, s, k):
        a = self.ep ** 2
        rho = np.sqrt(a * np.asarray(s, float))
        pos = rho > 0
        rho_safe = np.where(pos, rho, 1.0)
        value = np.zeros_like(rho)
        for j, c in self._terms(k):
            if j == 0:
                value = value + c
            else:      # r^j -> 0 for j > 0; singular j < 0 set to 0 (see above)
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
    """Radial generator by name: 'Gaussian' or 'Matern' (minimal order (d+5)/2)."""
    if name not in PROFILE_CLASSES:
        raise ValueError(f"Unknown radial generator '{name}'. Available: {', '.join(PROFILE_CLASSES)}")
    return PROFILE_CLASSES[name](dim=dim, ep=ep)


# =============================================================================
# 2. Radial derivatives in s = ||z||^2
# =============================================================================
# For G(z) = g(||z||^2) every Cartesian derivative is a polynomial in z with the
# s-derivatives of g as coefficients (d_a s = 2 z_a):
#     d_a G             = 2 g'  z_a
#     d_a d_b G         = 2 g'  delta_ab + 4 g'' z_a z_b
#     d_a d_b d_c G     = 4 g'' S3_abc   + 8 g''' z_a z_b z_c
#     d_a d_b d_c d_e G = 4 g'' S4_abce  + 8 g''' S6_abce + 16 g'''' z_a z_b z_c z_e
# with the symmetrised products S3, S4, S6 below. The Laplacian is again radial,
#     (Delta g)^(k)(s) = (2d + 4k) g^(k+1)(s) + 4 s g^(k+2)(s),
# so Delta^2 G, Delta^3 G follow by iteration. Relation to the thesis formulas
# (eqs. radial_first -- radial_fourth): phi'(r)/r = 2 f', (phi'' - phi'/r)/r^2 = 4 f'',
# Delta phi = 2d f' + 4 s f''. The coefficients are smooth at s = 0, so evaluating
# them there yields the limits of eq. (radial_origin), e.g. Delta phi(0) = d phi''(0).
#
# Divergence-free kernels use, for a radial G, the differential construction
#     Phi_diff[G] = (-Delta I_d + grad grad^T) G                (eq. div_free_standard_kernel).


class _LazyDerivs:
    """k -> g^(k)(s) for one array s, each derivative computed once on demand."""

    def __init__(self, fun, s):
        self.fun, self.s, self.cache = fun, s, {}

    def __call__(self, k):
        if k not in self.cache:
            self.cache[k] = self.fun(self.s, k)
        return self.cache[k]


def _laplacian(g, s, d):
    """s-derivatives of Delta G from those of g (eq. radial_laplacian in s)."""
    return _LazyDerivs(lambda s_, k: (2.0 * d + 4.0 * k) * g(k + 1) + 4.0 * s_ * g(k + 2), s)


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


def _radial_derivative(Z, g, m):
    """D^m G(z) for G(z) = g(||z||^2), m = 0, ..., 4; Z (..., d) -> (..., d, ..., d) (m axes)."""
    d = Z.shape[-1]
    I = np.eye(d)
    c = lambda k: g(k)[(...,) + (None,) * m]          # coefficient g^(k)(s) on the m tensor axes
    if m == 0:
        return g(0)
    if m == 1:
        return 2.0 * c(1) * Z
    if m == 2:
        return 2.0 * c(1) * I + 4.0 * c(2) * np.einsum("...a,...b->...ab", Z, Z)
    if m == 3:
        return 4.0 * c(2) * _sym3(Z, I) + 8.0 * c(3) * np.einsum("...a,...b,...c->...abc", Z, Z, Z)
    if m == 4:
        return (4.0 * c(2) * _sym4(I) + 8.0 * c(3) * _sym6(Z, I)
                + 16.0 * c(4) * np.einsum("...a,...b,...c,...e->...abce", Z, Z, Z, Z))
    raise ValueError(f"Derivatives of order {m} > 4 are not implemented.")


def _times_identity(T, d, m):
    """delta_il T: a tensor T with m trailing axes -> [..., i, l, (m axes)]."""
    T = np.expand_dims(T, (T.ndim - m, T.ndim - m + 1))
    return T * np.eye(d).reshape((d, d) + (1,) * m)


def _phi_diff(Z, g, lap_g, m):
    """D^m Phi_diff[G]_il = -delta_il D^m Delta G + d_i d_l D^m G, layout [..., i, l, (m axes)].

    g and lap_g are the s-derivatives of G and of Delta G.
    """
    return -_times_identity(_radial_derivative(Z, lap_g, m), Z.shape[-1], m) + _radial_derivative(Z, g, m + 2)


# =============================================================================
# 3. Velocity kernels W
# =============================================================================
class VelocityKernel(ABC):
    """Translation-invariant matrix-valued velocity kernel W(z), z = x - x'.

    The Gram blocks need the tensors D^m Delta^j W (derivatives in z), indexed [..., i, l, a, b]:
        name      tensor           (j, m)
        'W'       W_il             (0, 0)
        'dW'      d_a W_il         (0, 1)
        'd2W'     d_a d_b W_il     (0, 2)
        'lapW'    Delta W_il       (1, 0)
        'dlapW'   d_a Delta W_il   (1, 1)
        'lap2W'   Delta^2 W_il     (2, 0)
    Subclasses implement ``_tensor`` for a pair (j, m), given thetas[j] = s-derivatives of
    Delta^j varphi.
    """

    divergence_free = False
    name = "abstract"
    TENSORS = {"W": (0, 0), "dW": (0, 1), "d2W": (0, 2), "lapW": (1, 0), "dlapW": (1, 1), "lap2W": (2, 0)}
    # Number of derivatives of the generator varphi contained in each tensor.
    ORDER = {key: 2 * j + m for key, (j, m) in TENSORS.items()}

    def __init__(self, profile: RadialProfile):
        self.profile = profile
        self.dim = profile.dim

    def tensors(self, Z, need):
        """Dict name -> tensor for the names in ``need``, Z of shape (..., d)."""
        d = Z.shape[-1]
        s = np.sum(Z * Z, axis=-1)
        self._check_smoothness(s, need)
        thetas = [_LazyDerivs(self.profile.f, s)]
        for _ in range(3):                             # Delta varphi, Delta^2 varphi, Delta^3 varphi
            thetas.append(_laplacian(thetas[-1], s, d))
        return {name: self._tensor(Z, s, thetas, *self.TENSORS[name]) for name in need}

    @abstractmethod
    def _tensor(self, Z, s, thetas, j, m):
        """D^m Delta^j W at Z."""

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
    """Componentwise kernel W = varphi_u I_d (eq. stokes_diagonal_kernel), d >= 1."""

    name = "diagonal"

    def _tensor(self, Z, s, thetas, j, m):
        # D^m Delta^j (varphi I_d) = delta_il D^m Delta^j varphi
        return _times_identity(_radial_derivative(Z, thetas[j], m), Z.shape[-1], m)


class DivergenceFreeVelocityKernel(VelocityKernel):
    """Projected divergence-free kernel W = Phi_div[varphi_u] (eq. Phi_div), d >= 2.

    Values and z-derivatives use Proposition div_free_radial in potential form,
        Phi_div = varphi I_d - Hess Q,      grad Q(z) = H(z) = h(r) z,
    i.e. Q'(s) = q(s)/2, which equals eq. (div_free_radial_formula). Laplacians use
    Delta Phi_div = -Phi_diff[varphi] (eq. div_free_projected_laplacian), so they need
    only derivatives of varphi, as in eq. (stokes_divfree_entries).
    """

    divergence_free = True
    name = "divfree"

    def __init__(self, profile: RadialProfile):
        if profile.dim < 2:
            raise ValueError("The divergence-free kernel requires spatial dimension d >= 2.")
        super().__init__(profile)

    def _tensor(self, Z, s, thetas, j, m):
        if j == 0:          # D^m Phi_div = delta_il D^m varphi - D^(m+2) Q
            Q = _LazyDerivs(lambda s_, k: 0.5 * self.profile.h(s_, k - 1), s)
            return (_times_identity(_radial_derivative(Z, thetas[0], m), Z.shape[-1], m)
                    - _radial_derivative(Z, Q, m + 2))
        # Delta^j Phi_div = -Phi_diff[Delta^(j-1) varphi]
        return -_phi_diff(Z, thetas[j - 1], thetas[j], m)


VELOCITY_KERNELS = {"diagonal": DiagonalVelocityKernel, "divfree": DivergenceFreeVelocityKernel}


def make_velocity_kernel(kind, profile):
    """Velocity kernel by name: 'diagonal' (varphi I_d) or 'divfree' (Phi_div)."""
    if kind not in VELOCITY_KERNELS:
        raise ValueError(f"Unknown velocity kernel '{kind}'. Available: {', '.join(VELOCITY_KERNELS)}")
    return VELOCITY_KERNELS[kind](profile)


# =============================================================================
# 4. Pressure kernel
# =============================================================================
class RadialScalarKernel:
    """Scalar pressure kernel varphi_p(z), z = x - x'."""

    def __init__(self, profile: RadialProfile):
        self.profile = profile
        self.dim = profile.dim

    def derivative(self, Z, m):
        """D^m varphi_p at Z (value, gradient, Hessian for m = 0, 1, 2)."""
        return _radial_derivative(Z, _LazyDerivs(self.profile.f, np.sum(Z * Z, axis=-1)), m)

    def __str__(self):
        return f"scalar[{self.profile}]"


# =============================================================================
# 5. Joint velocity--pressure kernel and its Gram blocks
# =============================================================================
class VelocityPressureKernel:
    """Joint kernel K = psi(t - t') diag(W(x - x'), varphi_p(x - x')) and its Gram blocks.

    time_kernel=None: stationary kernel diag(W, varphi_p) (eq. stokes_joint_kernel).
    Otherwise the space--time product kernel (eq. ns_product_kernel), with the
    temporal factor psi a radial generator of dimension 1. pressure=None removes the
    pressure unknown (Burgers).

    Functional types, acting on v = (u, p):
        'L'  momentum (d_t) u_i - nu Delta u_i + d_i p     d per point
        'V'  velocity value u_i (thesis B, B_0, U)          d per point
        'D'  divergence sum_k d_k u_k                       1 per point
        'G'  velocity gradient d_k u_i, order (i, k)        d^2 per point
        'P'  pressure value p (evaluation only)             1 per point
    Rows and columns are ordered by point first, then by component.
    """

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

    # Spatial action of each functional ('D' is the trace of 'G', see spatial_block).
    def velocity_action(self, ftype):
        """(c, j, m) such that the functional maps u to c D^m Delta^j u_i, or None."""
        return {"V": (1.0, 0, 0), "G": (1.0, 0, 1), "L": (-self.nu, 1, 0)}.get(ftype)

    def pressure_action(self, ftype):
        """m such that the functional maps p to D^m p, or None."""
        return {"P": 0, "L": 1}.get(ftype)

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

    def temporal_factors(self, t_row, t_col):
        """psi, psi', psi'' at theta = t - t'; with psi(theta) = f_t(theta^2):
        psi' = 2 f_t' theta,  psi'' = 2 f_t' + 4 theta^2 f_t''  (exact at theta = 0)."""
        theta = t_row[:, None] - t_col[None, :]
        s = theta ** 2
        f = self.time_kernel.f
        f1 = f(s, 1)
        return f(s, 0), 2.0 * f1 * theta, 2.0 * f1 + 4.0 * s * f(s, 2)

    def spatial_block(self, A, C, Z):
        """Spatial block K^S_AC(z), z = x - x', of shape (N1, N2, q_A, q_C).

        'L' is the spatial momentum -nu Delta u_i + d_i p (psi and d_t are added in
        ``block``). A block is a velocity part from W plus a pressure part from varphi_p.
        Row functionals act on x (d/dx = d/dz), column functionals on x'
        (d/dx' = -d/dz, Delta_x' = Delta_z): each column derivative gives a factor -1.
        Thesis: eqs. (stokes_block_entries), (ns_momentum_blocks) -- (ns_derivative_blocks).
        """
        d = self.dim
        n1, n2 = Z.shape[:2]
        if A == "D":            # divergence row = sum of the gradient rows (k, k)
            G = self.spatial_block("G", C, Z).reshape(n1, n2, d, d, -1)
            return np.einsum("...kkc->...c", G)[:, :, None, :]
        if C == "D":            # divergence column = sum of the gradient columns (m, m)
            G = self.spatial_block(A, "G", Z).reshape(n1, n2, -1, d, d)
            return np.einsum("...amm->...a", G)[:, :, :, None]
        for F in (A, C):
            if self.velocity_action(F) is None and not self.has_pressure:
                raise ValueError(f"Functional '{F}' acts on the pressure, but this kernel has none.")

        out = np.zeros((n1, n2, self.n_components(A), self.n_components(C)))
        vA, vC = self.velocity_action(A), self.velocity_action(C)
        if vA is not None and vC is not None:
            out = out + self._velocity_part(vA, vC, Z)
        pA, pC = self.pressure_action(A), self.pressure_action(C)
        if self.has_pressure and pA is not None and pC is not None:
            out = out + self._pressure_part(pA, pC, Z)
        return out

    _TENSOR_NAMES = {jm: name for name, jm in VelocityKernel.TENSORS.items()}

    def _velocity_part(self, row, col, Z):
        """c_A c_C (-1)^m_C D^(m_A + m_C) Delta^(j_A + j_C) W, rows (i, a), columns (l, b)."""
        (cA, jA, mA), (cC, jC, mC) = row, col
        n1, n2 = Z.shape[:2]
        name = self._TENSOR_NAMES[(jA + jC, mA + mC)]
        T = self.velocity.tensors(Z, (name,))[name]        # [n1, n2, i, l, (a), (b)]
        T = np.moveaxis(T, 3, 3 + mA)                     # [n1, n2, i, (a), l, (b)]
        return cA * cC * (-1) ** mC * T.reshape(n1, n2, self.dim ** (1 + mA), self.dim ** (1 + mC))

    def _pressure_part(self, mA, mC, Z):
        """(-1)^m_C D^(m_A + m_C) varphi_p, rows (a), columns (b)."""
        n1, n2 = Z.shape[:2]
        T = self.pressure.derivative(Z, mA + mC)
        return (-1) ** mC * T.reshape(n1, n2, self.dim ** mA, self.dim ** mC)

    def block(self, A, X_row, C, X_col, row_mask=None, col_mask=None):
        """Gram block [lambda^x mu^x' K] for functional types A (rows) and C (columns).

        Time-dependent kernels, eq. (ns_radial_product_blocks) in general form:
            K_AC = psi K^S_AC + [A=L] psi' K^S_VC - [C=L] psi' K^S_AV - [A=L][C=L] psi'' K^S_VV,
        i.e. d_t in a momentum row (column) replaces that functional by the velocity value.
        row_mask / col_mask (boolean, shape (N, q)) keep only some components, e.g. the
        gradient entries J_j.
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
