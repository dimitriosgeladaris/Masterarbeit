r"""
Differential divergence-free kernel of Wendland (SINUM 47(4), 2009), built from the
generators of the thesis.

Self-contained add-on to ``kernels.py`` (which it imports but does not modify):

* ``DifferentialDivergenceFreeVelocityKernel``: W = Phi_diff = (-Delta I + grad grad^T) varphi,
  Wendland (2009), eq. (3.4); thesis eq. (div_free_standard_kernel), evaluated in the radial
  form Phi_diff[theta] = A[theta](r) I + B[theta](r) z z^T of eq. (divfree_radial_formula).
* ``DifferentialMaternProfile``: the Matern function of order tau = (d+7)/2 (Bessel order 7/2,
  C^6), the generator of Phi_diff in the Matern comparison (see below).
* ``ExtendedVelocityPressureKernel``: ``kernels.VelocityPressureKernel`` with two
  evaluation-only functionals, 'A' = Delta u_i and 'Q' = d_i p (so L = -nu A + Q), used
  for the error norms ||Delta e_u|| and ||grad e_p|| of Wendland's Table 5.1.
* ``build_kernel``: joint kernel for one of the three velocity kernels and a generator family.

Relation of the two divergence-free kernels. Phi_diff has the Fourier weight
||omega||^2 hat(varphi) P(omega), so Phi_diff[varphi] = Phi_div[-Delta varphi]: it is the
projected kernel of -Delta varphi, its native space is H_{-Delta varphi}(div)
(Wendland, Theorem 3.4), and it is one Sobolev order rougher than Phi_div[varphi].
The weight ||omega||^2 hat(varphi) vanishes at omega = 0, i.e. the native norm of Phi_diff
penalizes low frequencies by 1 / ||omega||^2.

Generators of the comparison (``build_kernel``):
    Gaussian : varphi_u, varphi_p and psi are Gaussians for all three velocity kernels.
    Matern   : Phi_div and varphi I_d use the Matern function of minimal order tau = (d+5)/2
               (kernels.MaternProfile, 7/2 for d = 2); Phi_diff uses the Matern function of
               order tau + 1 = (d+7)/2 (9/2 for d = 2). Wendland's Corollary 3.5 then gives
               the native space H~^tau(div), the same Sobolev order as Phi_div[varphi_tau]:
               the Fourier weights ||omega||^2 (1 + ||omega||^2)^(-tau-1) P and
               (1 + ||omega||^2)^(-tau) P agree for large ||omega|| and differ only at low
               frequencies. The pressure varphi_p and the temporal factor psi are the
               (d+5)/2 Matern functions for all three velocity kernels.

Smoothness. Phi_diff contains second derivatives of varphi, so the Stokes momentum x momentum
block nu^2 Delta^2 Phi_diff needs six (Wendland, proof of Theorem 4.1: varphi in C^6). The
order (d+7)/2 is the smallest half-integer Matern order with this property. The minimal-order
Matern function (d+5)/2 is only C^4: Phi_diff of it has Sobolev order (d+5)/2 - 1 < d/2 + 2,
and its blocks with more than four derivatives of varphi (dlapW, lap2W) are unbounded at
coincident points; ``DifferentialDivergenceFreeVelocityKernel`` refuses them at z = 0
(``kernels.VelocityKernel._check_smoothness``).

Dimitrios Geladaris 12/2026
"""

from fractions import Fraction
from math import factorial

import numpy as np
from scipy.special import gamma as gamma_function

import kernels
from kernels import (RadialProfile, VelocityKernel, VelocityPressureKernel, RadialScalarKernel,
                     _LazyDerivs)


# =============================================================================
# Matern generator of order (d+7)/2 for the differential kernel
# =============================================================================
def _matern_laurent_half_integer(n, k):
    """Coefficients a_j of D^k [exp(-u) P_n(u)] = exp(-u) sum_j a_j u^j, D = (1/u) d/du, where
    u^(n+1/2) K_(n+1/2)(u) = sqrt(pi/2) exp(-u) P_n(u),
    P_n(u) = sum_(i=0)^n (n+i)! / (i! (n-i)! 2^i) u^(n-i)       (DLMF 10.49.12),
    e.g. P_2 = u^2 + 3u + 3 (kernels._matern_laurent), P_3 = u^3 + 6u^2 + 15u + 15.
    Same recursion as kernels._matern_laurent: D(exp(-u) u^j) = exp(-u) (j u^(j-2) - u^(j-1)).
    Exact rationals; negative powers appear for k > n (the generator is C^(2n), not C^(2n+1)).
    """
    coeffs = {n - i: Fraction(factorial(n + i), factorial(i) * factorial(n - i) * 2 ** i)
              for i in range(n + 1)}
    for _ in range(k):
        new = {}
        for j, a in coeffs.items():
            new[j - 2] = new.get(j - 2, 0) + j * a
            new[j - 1] = new.get(j - 1, 0) - a
        coeffs = {j: a for j, a in new.items() if a != 0}
    return sorted((j, float(a)) for j, a in coeffs.items())


class DifferentialMaternProfile(kernels.MaternProfile):
    """Matern function of order tau = (d+7)/2 (eq. div_free_matern_function, Bessel order 7/2):
        phi(r) = c_tau sqrt(pi/2) exp(-r) (r^3 + 6 r^2 + 15 r + 15),   c_tau = 2^(1-tau) / Gamma(tau),
    e.g. phi_{9/2}(r) = exp(-r) (r^3 + 6r^2 + 15r + 15) / 105 for d = 2; hat(varphi) =
    (1 + ||omega||^2)^(-tau). Shape parameter: r -> ep r.

    It is C^6 (not C^7) on R^d: one order above kernels.MaternProfile, (d+5)/2, so that
    Phi_diff[varphi] has the native space H~^((d+5)/2)(div) of Wendland's Corollary 3.5 and all
    Stokes blocks (up to Delta^3 varphi) have exact coincident-point limits. The s-derivatives
    f^(k) and the radial average h are evaluated exactly as in kernels.MaternProfile (whose
    derivation only uses the Laurent coefficients of D^k phi), now with P_3 instead of P_2;
    f^(k), k >= 4, is singular at s = 0 and multiplies a monomial of degree 2k - n > 0 in z in
    every derivative tensor of order n <= 6, so it is set to 0 there.
    """

    name = "matern_diff"
    smoothness = 6
    BESSEL_N = 3                 # Bessel order n + 1/2 = 7/2

    def __init__(self, dim, ep=1.0):
        super().__init__(dim, ep)
        self.tau = (self.dim + 7) / 2.0
        self.c = 2.0 ** (1.0 - self.tau) / gamma_function(self.tau) * np.sqrt(np.pi / 2.0)
        self._laurent = {}

    def _terms(self, k):
        if k not in self._laurent:
            self._laurent[k] = _matern_laurent_half_integer(self.BESSEL_N, k)
        return self._laurent[k]


# Generator of Phi_diff for each generator family (Gaussian: the same Gaussian).
DIFFERENTIAL_PROFILE_CLASSES = {"Gaussian": kernels.GaussianProfile, "Matern": DifferentialMaternProfile}


def make_velocity_profile(velocity_kernel, generator, dim, ep):
    """Generator varphi_u of the velocity kernel: for 'divfree_diff' the profile of
    DIFFERENTIAL_PROFILE_CLASSES, otherwise kernels.make_profile (Matern of order (d+5)/2)."""
    if velocity_kernel == "divfree_diff":
        if generator not in DIFFERENTIAL_PROFILE_CLASSES:
            raise ValueError(f"Unknown radial generator '{generator}'. "
                             f"Available: {', '.join(DIFFERENTIAL_PROFILE_CLASSES)}")
        return DIFFERENTIAL_PROFILE_CLASSES[generator](dim=dim, ep=ep)
    return kernels.make_profile(generator, dim, ep)


# =============================================================================
# Differential divergence-free kernel in radial form
# =============================================================================
#
# Notation of the thesis. For a radial profile theta(r), r = ||z||_2, z = x - y:
#
#     Phi_diff[theta](z) = (-Delta I_d + grad grad^T) theta(||z||_2)
#                        = A[theta](r) I_d + B[theta](r) z z^T,                         (*)
#     A[theta](r) = -theta''(r) - (d - 2) theta'(r) / r,
#     B[theta](r) = (theta''(r) - theta'(r) / r) / r^2,
#
# i.e. eq. (divfree_radial_formula) with the factor 1/r^2 of the z z^T term moved into B.
# Since Delta commutes with -Delta I_d + grad grad^T, every velocity tensor is (*) for one of
# the profiles phi, Delta phi, Delta^2 phi (or a z-derivative of it):
#
#     W = Phi_diff[phi],     Delta W = Phi_diff[Delta phi],     Delta^2 W = Phi_diff[Delta^2 phi],
#
# with the radial Laplacian Delta theta(r) = theta''(r) + (d - 1) theta'(r) / r
# (eq. radial_laplacian). Note Phi_diff[phi] = -Delta Phi_div[phi] (eq. div_free_projected_laplacian).
#
# Evaluation. As in kernels.py, a profile is handled through its derivatives in s = r^2,
# theta(r) = g(s). The radial quotients in (*) are (dictionary of kernels.py)
#
#     theta'(r) / r = 2 g'(s),      (theta''(r) - theta'(r) / r) / r^2 = 4 g''(s),
#
# hence A[theta] = -2 (d - 1) g'(s) - 4 s g''(s) and B[theta] = 4 g''(s), and the radial
# Laplacian reads (Delta theta)^(k)(s) = (2 d + 4 k) g^(k+1)(s) + 4 s g^(k+2)(s). No quotient
# theta'(r) / r is formed, so the value at z = 0 is the continuous extension
#     Phi_diff[theta](0) = -(d - 1) theta''(0) I_d
# without a case distinction (eq. radial_origin).
class _RadialLaplacian:
    """Profile Delta theta(r) = theta''(r) + (d - 1) theta'(r) / r (eq. radial_laplacian),
    given the s-derivatives g(k) of theta(r) = g(s):
        (Delta theta)^(k)(s) = (2 d + 4 k) g^(k+1)(s) + 4 s g^(k+2)(s)."""

    def __init__(self, g, s, d):
        self.g, self.s, self.d, self.cache = g, s, d, {}

    def __call__(self, k):
        if k not in self.cache:
            self.cache[k] = (2.0 * self.d + 4.0 * k) * self.g(k + 1) + 4.0 * self.s * self.g(k + 2)
        return self.cache[k]


class _PhiDiffRadial:
    """Phi_diff[theta](z) = A[theta](r) I_d + B[theta](r) z z^T and its first two z-derivatives.

    theta is given by its s-derivatives g(k). Write a(s) = A[theta](r), b(s) = B[theta](r):
        a^(k)(s) = -(2 (d - 1) + 4 k) g^(k+1)(s) - 4 s g^(k+2)(s),     b^(k)(s) = 4 g^(k+2)(s).
    With d_m s = 2 z_m:
        d_m Phi_il     = 2 a' z_m delta_il + 2 b' z_i z_l z_m + b (delta_im z_l + delta_lm z_i),
        d_k d_m Phi_il = (2 a' delta_km + 4 a'' z_k z_m) delta_il
                         + (2 b' delta_km + 4 b'' z_k z_m) z_i z_l
                         + 2 b' (delta_ik z_l z_m + delta_lk z_i z_m + delta_im z_l z_k + delta_lm z_i z_k)
                         + b (delta_im delta_lk + delta_lm delta_ik).
    """

    def __init__(self, g, Z):
        d = Z.shape[-1]
        s = np.sum(Z * Z, axis=-1)
        self.Z, self.I = Z, np.eye(d)
        self.zz = np.einsum("...i,...l->...il", Z, Z)
        self.a = lambda k: -(2.0 * (d - 1) + 4.0 * k) * g(k + 1) - 4.0 * s * g(k + 2)    # A[theta]
        self.b = lambda k: 4.0 * g(k + 2)                                                # B[theta]

    def value(self):
        """[i, l] = Phi_il."""
        return self.a(0)[..., None, None] * self.I + self.b(0)[..., None, None] * self.zz

    def grad(self):
        """[i, l, m] = d_m Phi_il."""
        Z, I, zz = self.Z, self.I, self.zz
        a1, b0, b1 = (c[..., None, None, None] for c in (self.a(1), self.b(0), self.b(1)))
        return (2.0 * a1 * np.einsum("il,...m->...ilm", I, Z)
                + 2.0 * b1 * np.einsum("...il,...m->...ilm", zz, Z)
                + b0 * (np.einsum("im,...l->...ilm", I, Z) + np.einsum("lm,...i->...ilm", I, Z)))

    def hess(self):
        """[i, l, k, m] = d_k d_m Phi_il."""
        I, zz = self.I, self.zz
        a1, a2, b0, b1, b2 = (c[..., None, None, None, None]
                              for c in (self.a(1), self.a(2), self.b(0), self.b(1), self.b(2)))
        return (2.0 * a1 * np.einsum("il,km->ilkm", I, I)
                + 4.0 * a2 * np.einsum("il,...km->...ilkm", I, zz)
                + 2.0 * b1 * np.einsum("km,...il->...ilkm", I, zz)
                + 4.0 * b2 * np.einsum("...il,...km->...ilkm", zz, zz)
                + 2.0 * b1 * (np.einsum("ik,...lm->...ilkm", I, zz) + np.einsum("lk,...im->...ilkm", I, zz)
                              + np.einsum("im,...lk->...ilkm", I, zz) + np.einsum("lm,...ik->...ilkm", I, zz))
                + b0 * (np.einsum("im,lk->ilkm", I, I) + np.einsum("lm,ik->ilkm", I, I)))


class DifferentialDivergenceFreeVelocityKernel(VelocityKernel):
    """W = Phi_diff[phi] = (-Delta I_d + grad grad^T) phi (Wendland 2009, eq. (3.4);
    thesis eq. div_free_standard_kernel), d >= 2, in the radial form (*) above:

        W          = Phi_diff[phi]          = A[phi] I_d          + B[phi] z z^T
        Delta W    = Phi_diff[Delta phi]    = A[Delta phi] I_d    + B[Delta phi] z z^T
        Delta^2 W  = Phi_diff[Delta^2 phi]  = A[Delta^2 phi] I_d  + B[Delta^2 phi] z z^T

    plus the z-derivatives d_m W, d_k d_m W, d_m Delta W (``_PhiDiffRadial``). Same tensor
    interface as the velocity kernels of ``kernels.py``. Phi_diff[theta] needs two derivatives
    of theta, so Delta^2 W needs six derivatives of phi (column ORDER).
    """

    divergence_free = True
    name = "divfree_diff"
    ORDER = {"W": 2, "dW": 3, "d2W": 4, "lapW": 4, "dlapW": 5, "lap2W": 6}

    def __init__(self, profile: RadialProfile):
        if profile.dim < 2:
            raise ValueError("The divergence-free kernel requires spatial dimension d >= 2.")
        super().__init__(profile)

    def tensors(self, Z, need):
        d = Z.shape[-1]
        s = np.sum(Z * Z, axis=-1)
        self._check_smoothness(s, need)
        phi = _LazyDerivs(self.profile.f, s)          # phi(r) = f(s)
        lap_phi = _RadialLaplacian(phi, s, d)         # Delta phi
        lap2_phi = _RadialLaplacian(lap_phi, s, d)    # Delta^2 phi
        out = {}
        if {"W", "dW", "d2W"} & set(need):
            W = _PhiDiffRadial(phi, Z)                # Phi_diff[phi]
            if "W" in need:
                out["W"] = W.value()
            if "dW" in need:                          # [i, l, m] = d_m W_il
                out["dW"] = W.grad()
            if "d2W" in need:                         # [i, l, k, m] = d_k d_m W_il
                out["d2W"] = W.hess()
        if {"lapW", "dlapW"} & set(need):
            lapW = _PhiDiffRadial(lap_phi, Z)         # Delta W = Phi_diff[Delta phi]
            if "lapW" in need:
                out["lapW"] = lapW.value()
            if "dlapW" in need:                       # [i, l, m] = d_m Delta W_il
                out["dlapW"] = lapW.grad()
        if "lap2W" in need:                           # Delta^2 W = Phi_diff[Delta^2 phi]
            out["lap2W"] = _PhiDiffRadial(lap2_phi, Z).value()
        return out


VELOCITY_KERNELS = {"diagonal": kernels.DiagonalVelocityKernel,
                    "divfree": kernels.DivergenceFreeVelocityKernel,
                    "divfree_diff": DifferentialDivergenceFreeVelocityKernel}


# =============================================================================
# Joint kernel with the evaluation functionals A = Delta u and Q = grad p
# =============================================================================
class ExtendedVelocityPressureKernel(VelocityPressureKernel):
    """``VelocityPressureKernel`` plus two evaluation functionals (d components each):
        'A'  velocity Laplacian Delta u_i,
        'Q'  pressure gradient d_i p,
    so that the spatial momentum functional is L = -nu A + Q. All other pairs are
    delegated unchanged to the parent class.
    """

    # action on the velocity: (base type, coefficient of Delta); L acts as -nu Delta
    _VELOCITY_ACTION = {"V": ("V", 1.0), "G": ("G", 1.0), "L": ("L", None), "A": ("L", 1.0)}
    # action on the pressure: derivative order
    _PRESSURE_ACTION = {"P": 0, "L": 1, "Q": 1}

    def n_components(self, ftype):
        if ftype in ("A", "Q"):
            return self.dim
        return super().n_components(ftype)

    def spatial_block(self, A, C, Z):
        if (A not in "AQ" and C not in "AQ") or "D" in (A, C):
            return super().spatial_block(A, C, Z)      # D recurses into G-blocks of self
        if "Q" in (A, C) and not self.has_pressure:
            raise ValueError("This kernel has no pressure component.")
        n1, n2 = Z.shape[:2]
        out = np.zeros((n1, n2, self.n_components(A), self.n_components(C)))
        if A in self._VELOCITY_ACTION and C in self._VELOCITY_ACTION:
            out = out + self._velocity_part(A, C, Z)
        if self.has_pressure and A in self._PRESSURE_ACTION and C in self._PRESSURE_ACTION:
            out = out + self._pressure_part(A, C, Z)
        return out

    def _velocity_part(self, A, C, Z):
        d = self.dim
        n1, n2 = Z.shape[:2]
        (bA, cA), (bC, cC) = self._VELOCITY_ACTION[A], self._VELOCITY_ACTION[C]
        cA = -self.nu if cA is None else cA
        cC = -self.nu if cC is None else cC
        T = self.velocity.tensors(Z, self._NEEDS[(bA, bC)])
        if (bA, bC) == ("L", "V"):
            return cA * T["lapW"]
        if (bA, bC) == ("V", "L"):
            return cC * T["lapW"]
        if (bA, bC) == ("L", "G"):               # (c Delta_x)(-d_m) W_il
            return -cA * T["dlapW"].reshape(n1, n2, d, d * d)
        if (bA, bC) == ("G", "L"):               # d_k (c Delta_x') W_il, rows (i, k)
            return cC * T["dlapW"].transpose(0, 1, 2, 4, 3).reshape(n1, n2, d * d, d)
        return cA * cC * T["lap2W"]              # (L, L)

    def _pressure_part(self, A, C, Z):
        oA, oC = self._PRESSURE_ACTION[A], self._PRESSURE_ACTION[C]
        if (oA, oC) == (0, 1):                   # d/dx'_l varphi_p = -d_l varphi_p(z)
            return -self.pressure.tensors(Z, ("grad",))["grad"][:, :, None, :]
        if (oA, oC) == (1, 0):                   # d/dx_i varphi_p = d_i varphi_p(z)
            return self.pressure.tensors(Z, ("grad",))["grad"][:, :, :, None]
        return -self.pressure.tensors(Z, ("hess",))["hess"]   # d/dx_i d/dx'_l varphi_p


def build_kernel(velocity_kernel, dim, ep_space, nu, generator="Gaussian", ep_pressure=None, ep_time=None):
    """Joint kernel psi diag(W, varphi_p) with the A/Q functionals.

    velocity_kernel : 'diagonal' (varphi_u I_d), 'divfree' (projected Phi_div[varphi_u]) or
                      'divfree_diff' (Wendland's Phi_diff[varphi_u]).
    generator       : generator family, 'Gaussian' or 'Matern'. varphi_p and psi are the Gaussian
                      or the Matern function of minimal order (d+5)/2 (kernels.MaternProfile);
                      so is varphi_u, except for 'divfree_diff' with 'Matern', which uses the
                      order (d+7)/2 (DifferentialMaternProfile, see the module docstring).
    ep_pressure     : shape parameter of varphi_p (default: ep_space).
    ep_time         : shape parameter of the temporal factor psi; None for stationary problems.
    """
    if velocity_kernel not in VELOCITY_KERNELS:
        raise ValueError(f"Unknown velocity kernel '{velocity_kernel}'. "
                         f"Available: {', '.join(VELOCITY_KERNELS)}")
    ep_pressure = ep_space if ep_pressure is None else ep_pressure
    velocity = VELOCITY_KERNELS[velocity_kernel](make_velocity_profile(velocity_kernel, generator, dim, ep_space))
    pressure = RadialScalarKernel(kernels.make_profile(generator, dim, ep_pressure))
    time_kernel = None if ep_time is None else kernels.make_profile(generator, 1, ep_time)
    return ExtendedVelocityPressureKernel(velocity, pressure, time_kernel, nu=nu)
