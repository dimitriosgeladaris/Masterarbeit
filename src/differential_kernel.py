"""
Differential divergence-free kernel of Wendland (SINUM 47(4), 2009) for comparison with Phi_div.

Idea
----
Wendland uses W = Phi_diff[varphi] = (-Delta I_d + grad grad^T) varphi (thesis eq.
div_free_standard_kernel, Wendland eq. (3.4)) instead of the projected kernel Phi_div.
Both project onto divergence-free fields, but Phi_diff has the Fourier weight
||omega||^2 hat(varphi) P(omega): it is the projected kernel of -Delta varphi
(Remark div_free_differential_construction), one Sobolev order rougher than Phi_div[varphi],
and its native norm penalizes low frequencies by 1 / ||omega||^2.

This module only adds what is specific to the comparison; the radial calculus and the
Gram block assembly come from ``kernels.py`` (which is not modified):

1. DifferentialMaternProfile: Matern generator of order (d+7)/2 for Phi_diff.
2. DifferentialDivergenceFreeVelocityKernel: W = Phi_diff[varphi_u].
3. ExtendedVelocityPressureKernel: two extra evaluation functionals 'A' = Delta u_i and
   'Q' = d_i p (so L = -nu A + Q) for the errors ||Delta e_u||, ||grad e_p|| of Wendland's Table 5.1.
4. build_kernel: joint kernel for one of the three velocity kernels and a generator family.

Generators of the comparison
----------------------------
Gaussian: varphi_u, varphi_p and psi are Gaussians for all velocity kernels.
Matern:   varphi_p, psi and varphi_u of 'diagonal'/'divfree' use the minimal order (d+5)/2;
          Phi_diff uses (d+7)/2. Then Phi_diff has the native space H~^((d+5)/2)(div)
          (Wendland, Corollary 3.5), the same Sobolev order as Phi_div: the weights
          ||omega||^2 (1 + ||omega||^2)^(-tau-1) and (1 + ||omega||^2)^(-tau) differ only at low
          frequencies. It is also the smallest Matern order with varphi in C^6, which
          nu^2 Delta^2 Phi_diff in the momentum x momentum block needs (Wendland, proof of
          Theorem 4.1). With (d+5)/2 (only C^4) these blocks are unbounded at x = x' and
          refused there (kernels.VelocityKernel._check_smoothness).

Dimitrios Geladaris 12/2026
"""

import kernels
from kernels import RadialProfile, VelocityKernel, VelocityPressureKernel, RadialScalarKernel


# =============================================================================
# 1. Matern generator of order (d+7)/2
# =============================================================================
class DifferentialMaternProfile(kernels.MaternProfile):
    """Matern function of order tau = (d+7)/2, Bessel order 7/2, C^6 (not C^7):
        phi(r) = c_tau sqrt(pi/2) exp(-r) (r^3 + 6 r^2 + 15 r + 15),
    e.g. phi_{9/2}(r) = exp(-r) (r^3 + 6r^2 + 15r + 15) / 105 for d = 2. Evaluated exactly as
    kernels.MaternProfile, with P_3 instead of P_2.
    """

    name = "matern_diff"
    BESSEL_N = 3


# Generator of Phi_diff for each family (Gaussian: the same Gaussian).
DIFFERENTIAL_PROFILE_CLASSES = {"Gaussian": kernels.GaussianProfile, "Matern": DifferentialMaternProfile}


def make_velocity_profile(velocity_kernel, generator, dim, ep):
    """Generator varphi_u: DIFFERENTIAL_PROFILE_CLASSES for 'divfree_diff', else kernels.make_profile."""
    if velocity_kernel == "divfree_diff":
        if generator not in DIFFERENTIAL_PROFILE_CLASSES:
            raise ValueError(f"Unknown radial generator '{generator}'. "
                             f"Available: {', '.join(DIFFERENTIAL_PROFILE_CLASSES)}")
        return DIFFERENTIAL_PROFILE_CLASSES[generator](dim=dim, ep=ep)
    return kernels.make_profile(generator, dim, ep)


# =============================================================================
# 2. Differential divergence-free velocity kernel
# =============================================================================
class DifferentialDivergenceFreeVelocityKernel(VelocityKernel):
    """W = Phi_diff[varphi_u] = (-Delta I_d + grad grad^T) varphi_u, d >= 2.

    Delta commutes with -Delta I_d + grad grad^T, so every tensor is a derivative of
    Phi_diff applied to a Laplacian of the generator,
        D^m Delta^j W = D^m Phi_diff[Delta^j varphi]     (kernels._phi_diff),
    e.g. Delta^2 W = Phi_diff[Delta^2 varphi]. In radial form this is eq.
    (stokes_divfree_radial_profile), with Phi_diff[theta](0) = -(d-1) theta''(0) I_d.
    Phi_diff contains two derivatives of varphi more than varphi I_d (ORDER).
    """

    divergence_free = True
    name = "divfree_diff"
    ORDER = {key: order + 2 for key, order in VelocityKernel.ORDER.items()}

    def __init__(self, profile: RadialProfile):
        if profile.dim < 2:
            raise ValueError("The divergence-free kernel requires spatial dimension d >= 2.")
        super().__init__(profile)

    def _tensor(self, Z, s, thetas, j, m):
        return kernels._phi_diff(Z, thetas[j], thetas[j + 1], m)


VELOCITY_KERNELS = {**kernels.VELOCITY_KERNELS, "divfree_diff": DifferentialDivergenceFreeVelocityKernel}


# =============================================================================
# 3. Joint kernel with the evaluation functionals A = Delta u and Q = grad p
# =============================================================================
class ExtendedVelocityPressureKernel(VelocityPressureKernel):
    """VelocityPressureKernel with two more functional types (d components each):
        'A'  velocity Laplacian Delta u_i,
        'Q'  pressure gradient d_i p,
    so that the spatial momentum functional is L = -nu A + Q.
    """

    def n_components(self, ftype):
        return self.dim if ftype in ("A", "Q") else super().n_components(ftype)

    def velocity_action(self, ftype):
        return (1.0, 1, 0) if ftype == "A" else super().velocity_action(ftype)

    def pressure_action(self, ftype):
        return 1 if ftype == "Q" else super().pressure_action(ftype)


def build_kernel(velocity_kernel, dim, ep_space, nu, generator="Gaussian", ep_pressure=None, ep_time=None):
    """Joint kernel psi diag(W, varphi_p) with the A/Q functionals.

    velocity_kernel : 'diagonal' (varphi_u I_d), 'divfree' (Phi_div[varphi_u]) or
                      'divfree_diff' (Phi_diff[varphi_u]).
    generator       : 'Gaussian' or 'Matern' (orders: see the module docstring).
    ep_pressure     : shape parameter of varphi_p (default: ep_space).
    ep_time         : shape parameter of psi; None for stationary problems.
    """
    if velocity_kernel not in VELOCITY_KERNELS:
        raise ValueError(f"Unknown velocity kernel '{velocity_kernel}'. "
                         f"Available: {', '.join(VELOCITY_KERNELS)}")
    ep_pressure = ep_space if ep_pressure is None else ep_pressure
    velocity = VELOCITY_KERNELS[velocity_kernel](make_velocity_profile(velocity_kernel, generator, dim, ep_space))
    pressure = RadialScalarKernel(kernels.make_profile(generator, dim, ep_pressure))
    time_kernel = None if ep_time is None else kernels.make_profile(generator, 1, ep_time)
    return ExtendedVelocityPressureKernel(velocity, pressure, time_kernel, nu=nu)
