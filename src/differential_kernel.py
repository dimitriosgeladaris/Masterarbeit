r"""
Differential divergence-free kernel of Wendland (SINUM 47(4), 2009) and Wendland generators.

Self-contained add-on to ``kernels.py`` (which it imports but does not modify):

* ``WendlandProfile``: compactly supported Wendland functions phi_{l,k} as radial
  generators f(s) = phi(sqrt(s)), with s-derivatives of any order and the radial
  average h, so they can be used with *every* velocity kernel of ``kernels.py``
  (diagonal, projected Phi_div) and with the differential kernel below.
* ``DifferentialDivergenceFreeVelocityKernel``: W = Phi_diff = (-Delta I + grad grad^T) varphi,
  Wendland (2009), eq. (3.4); thesis eq. (div_free_standard_kernel).
* ``ExtendedVelocityPressureKernel``: ``kernels.VelocityPressureKernel`` with two
  evaluation-only functionals, 'A' = Delta u_i and 'Q' = d_i p (so L = -nu A + Q), used
  for the error norms ||Delta e_u|| and ||grad e_p|| of Wendland's Table 5.1.
* ``build_kernel``: joint kernel for one of the three velocity kernels and a generator.

Relation of the two divergence-free kernels. Phi_diff has the Fourier weight
||omega||^2 hat(varphi) P(omega), so Phi_diff[varphi] = Phi_div[-Delta varphi]: it is the
projected kernel of -Delta varphi, its native space is H_{-Delta varphi}(div)
(Wendland, Theorem 3.4), and it is one Sobolev order rougher than Phi_div[varphi]. It
keeps compact support; Phi_div[varphi] does not (thesis, Remark "Loss of compact support").
The weight ||omega||^2 hat(varphi) vanishes at omega = 0, i.e. the native norm of Phi_diff
penalizes low frequencies by 1 / ||omega||^2.

Dimitrios Geladaris 12/2026
"""

from fractions import Fraction
from math import comb

import numpy as np

import kernels
from kernels import (RadialProfile, VelocityKernel, VelocityPressureKernel, RadialScalarKernel,
                     _LazyDerivs, _radial_derivatives)


# =============================================================================
# Wendland generators
# =============================================================================
def wendland_coefficients(l, k):
    """Coefficients a_j of phi_{l,k}(r) = sum_j a_j r^j on [0, 1], normalized to phi(0) = 1.

    phi_{l,k} = I^k (1 - r)_+^l with I g(r) = int_r^1 t g(t) dt (Wendland 1995); exact
    rational arithmetic, converted to floats at the end.
    """
    p = [Fraction((-1) ** j * comb(l, j)) for j in range(l + 1)]          # (1 - r)^l
    for _ in range(k):
        P = [Fraction(0)] * (len(p) + 2)                                  # int t p(t) dt
        for j, c in enumerate(p):
            P[j + 2] = c / (j + 2)
        p = [-c for c in P]
        p[0] += sum(P)                                                    # P(1) - P(r)
    return [float(c / p[0]) for c in p]


class WendlandProfile(RadialProfile):
    """Wendland function phi_{l,k}(ep r), l = floor(d/2) + k + 1, support radius 1/ep.

    phi_{l,k} is C^{2k}, positive definite on R^d and generates H^{d/2 + k + 1/2}(R^d).
    d = 2, k = 4 is the C^8 function of Wendland (2009), Section 5,
    (1-r)_+^10 (429 r^4 + 450 r^3 + 210 r^2 + 50 r + 5), here normalized to phi(0) = 1.

    s-derivatives. On [0, 1], phi(rho) = sum_j a_j rho^j with the odd powers
    rho^1, ..., rho^(2k-1) absent. With D = (1/r) d/dr, f^(m)(s) = 2^(-m) D^m phi and
    D^m rho^j = j (j-2) ... (j-2m+2) rho^(j-2m). For m > k the odd powers produce negative
    exponents, so f^(m) is singular at s = 0 (unlike the Gaussian). In a Cartesian
    derivative tensor of order n, f^(m) multiplies a monomial of degree 2m - n in z, so the
    power rho^j contributes O(rho^(j-n)), which vanishes at z = 0 whenever n <= 2k
    (j >= 2k + 1). Those terms are set to 0 at rho = 0, which gives the exact
    coincident-point limits of all derivatives up to order 2k. Phi_diff needs order 6
    (momentum x momentum block), hence k >= 3.

    Radial average h(r) = int_0^1 t^(d-1) phi(r t) dt, as an s-function q:
        q^(m)(s) = sum_j a_j c_{j,m} rho^(j-2m) / (d+j)        (rho < 1),
        q^(m)(s) = rho^(-d-2m) sum_j a_j c_{j,m} / (d+j)         (rho >= 1),
    i.e. h(r) = c_u / r^d outside the support.

    Note: the monomial form loses relative (not absolute) accuracy close to the support
    edge, where phi is tiny; absolute errors stay at round-off level of f^(m)(0).
    """

    name = "wendland"

    def __init__(self, dim, ep=1.0, k=3):
        super().__init__(dim, ep)
        self.k = int(k)
        self.l = self.dim // 2 + self.k + 1
        self.coeffs = wendland_coefficients(self.l, self.k)

    def _terms(self, m):
        """(exponent j - 2m, a_j c_{j,m}, j) of all nonvanishing terms of f^(m)."""
        out = []
        for j, a in enumerate(self.coeffs):
            c = a
            for i in range(m):
                c *= (j - 2 * i) / 2.0
            if c != 0.0:
                out.append((j - 2 * m, c, j))
        return out

    @staticmethod
    def _sum_powers(rho, terms, weight=lambda j: 1.0):
        """sum c weight(j) rho^p, with rho^p := 0 for p != 0 at rho = 0."""
        out = np.zeros_like(rho)
        pos = rho > 0
        rho_safe = np.where(pos, rho, 1.0)
        for p, c, j in terms:
            if p == 0:
                out += c * weight(j)
            else:
                out += np.where(pos, c * weight(j) * rho_safe ** p, 0.0)
        return out

    def f(self, s, k):
        a = self.ep ** 2
        rho = np.sqrt(a * np.asarray(s, float))
        return a ** k * np.where(rho < 1.0, self._sum_powers(rho, self._terms(k)), 0.0)

    def h(self, s, k):
        a, d = self.ep ** 2, self.dim
        rho = np.sqrt(a * np.asarray(s, float))
        terms = self._terms(k)
        inside = self._sum_powers(rho, terms, lambda j: 1.0 / (d + j))
        tail = sum(c / (d + j) for _, c, j in terms) * np.maximum(rho, 1.0) ** (-d - 2 * k)
        return a ** k * np.where(rho < 1.0, inside, tail)

    def __str__(self):
        return f"wendland_C{2 * self.k}(dim={self.dim}, ep={self.ep:g})"


GENERATORS = {
    "Gaussian": lambda dim, ep: kernels.GaussianProfile(dim, ep),
    "Wendland_C4": lambda dim, ep: WendlandProfile(dim, ep, k=2),
    "Wendland_C6": lambda dim, ep: WendlandProfile(dim, ep, k=3),
    "Wendland_C8": lambda dim, ep: WendlandProfile(dim, ep, k=4),
}


def make_generator(name, dim, ep):
    """Radial generator by name: 'Gaussian', 'Wendland_C4', 'Wendland_C6', 'Wendland_C8'."""
    if name not in GENERATORS:
        raise ValueError(f"Unknown generator '{name}'. Available: {', '.join(GENERATORS)}")
    return GENERATORS[name](dim, ep)


# =============================================================================
# Differential divergence-free kernel
# =============================================================================
class _LaplacianProfile:
    """s-derivatives of Delta G for G(||z||^2) with s-derivatives g(k):
    (Delta G)^(k) = (2 d + 4 k) G^(k+1) + 4 s G^(k+2)."""

    def __init__(self, g, s, d):
        self.g, self.s, self.d, self.cache = g, s, d, {}

    def __call__(self, k):
        if k not in self.cache:
            self.cache[k] = (2.0 * self.d + 4.0 * k) * self.g(k + 1) + 4.0 * self.s * self.g(k + 2)
        return self.cache[k]


class DifferentialDivergenceFreeVelocityKernel(VelocityKernel):
    """W = Phi_diff = (-Delta I_d + grad grad^T) varphi (Wendland 2009, eq. (3.4)), d >= 2.

    Same tensor interface as the velocity kernels of ``kernels.py``. All tensors are
    derivatives of varphi only (no radial average):
        W     = -Delta varphi I + Hess varphi
        lapW  = -Delta^2 varphi I + Hess Delta varphi
        lap2W = -Delta^3 varphi I + Hess Delta^2 varphi        (6 derivatives of varphi)
    and Phi_diff[varphi] = -Delta Phi_div[varphi].
    """

    divergence_free = True
    name = "divfree_diff"

    def __init__(self, profile: RadialProfile):
        if profile.dim < 2:
            raise ValueError("The divergence-free kernel requires spatial dimension d >= 2.")
        super().__init__(profile)

    def tensors(self, Z, need):
        d = Z.shape[-1]
        I = np.eye(d)
        s = np.sum(Z * Z, axis=-1)
        f = _LazyDerivs(self.profile.f, s)
        lap1 = _LaplacianProfile(f, s, d)        # Delta varphi
        lap2 = _LaplacianProfile(lap1, s, d)     # Delta^2 varphi
        lap3 = _LaplacianProfile(lap2, s, d)     # Delta^3 varphi
        D = lambda g, order: _radial_derivatives(Z, g, (order,))[order]
        out = {}
        if "W" in need:
            out["W"] = -lap1(0)[..., None, None] * I + D(f, "hess")
        if "dW" in need:                         # [i, l, m] = d_m W_il
            out["dW"] = -np.einsum("il,...m->...ilm", I, D(lap1, "grad")) + D(f, "d3")
        if "d2W" in need:                        # [i, l, k, m] = d_k d_m W_il
            out["d2W"] = -np.einsum("il,...km->...ilkm", I, D(lap1, "hess")) + D(f, "d4")
        if "lapW" in need:
            out["lapW"] = -lap2(0)[..., None, None] * I + D(lap1, "hess")
        if "dlapW" in need:
            out["dlapW"] = -np.einsum("il,...m->...ilm", I, D(lap2, "grad")) + D(lap1, "d3")
        if "lap2W" in need:
            out["lap2W"] = -lap3(0)[..., None, None] * I + D(lap2, "hess")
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


def build_kernel(velocity_kernel, dim, ep_space, nu, generator="Wendland_C8", ep_pressure=None,
                 generator_pressure=None, ep_time=None, time_kernel=None):
    """Joint kernel diag(W, varphi_p) with the A/Q functionals.

    velocity_kernel : 'diagonal' (varphi_u I_d), 'divfree' (projected Phi_div[varphi_u]) or
                      'divfree_diff' (Wendland's Phi_diff[varphi_u]).
    generator       : generator of varphi_u ('Gaussian', 'Wendland_C4/C6/C8').
    ep_pressure, generator_pressure : pressure generator (default: same as the velocity).
    time_kernel     : optional temporal factor (an instance of kernels.RadialTimeKernel).
    """
    if velocity_kernel not in VELOCITY_KERNELS:
        raise ValueError(f"Unknown velocity kernel '{velocity_kernel}'. "
                         f"Available: {', '.join(VELOCITY_KERNELS)}")
    ep_pressure = ep_space if ep_pressure is None else ep_pressure
    generator_pressure = generator if generator_pressure is None else generator_pressure
    velocity = VELOCITY_KERNELS[velocity_kernel](make_generator(generator, dim, ep_space))
    pressure = RadialScalarKernel(make_generator(generator_pressure, dim, ep_pressure))
    return ExtendedVelocityPressureKernel(velocity, pressure, time_kernel, nu=nu)
