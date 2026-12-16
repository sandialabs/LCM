#!/usr/bin/env python3
"""Independent reference implementation of the three-invariant cap
plasticity model, transcribed directly from the publications:

  [3] Sun, Chen & Ostien, Acta Geotechnica 9 (2014) 903-934, Section 3
      (yield/potential functions, hardening laws, explicit Algorithms 1-2),
  [2] Regueiro & Foster, IJNAMG 35 (2011) 201-225, eq. (14)
      (X^g built from the yield failure function F_f),

with the two as-printed errata in [3] corrected:
  - Algorithm 1, Step 2 omits C^e in the stress update (the Delta-gamma
    derivation and Algorithm 2 both include it),
  - Algorithm 2's normal-correction fallback mixes C^e into the update
    while omitting it from chi-tilde; the consistent Sloan et al. (2001)
    form (pure geometric projection, no C^e) is used,
and two conventions arbitrated by the LAME GeoModel reference
implementation (iso_geomodel_model.F):
  - the crush curve is evaluated at the YIELD cap position
    X(kappa) = kappa - R*F_f(kappa),
  - dkappa <= 0 (no cap contraction).

This file is the verification oracle for the LCM CapModel kernel: it is
a deliberately separate transcription, NOT a port of the C++.

Usage:
  cap_reference.py selfcheck          run internal FD checks + crush curve
  cap_reference.py hydrostatic        print t, sigma, kappa, evp history
  cap_reference.py confined           idem for 1D confined compression
"""

import sys
import numpy as np

I3 = np.eye(3)


class CapParams:
    """Salem limestone, associative set: Table 1 of [3], converted to base
    SI. Units: stress in Pa (E, A, C, kappa0, calpha, N), 1/Pa (D, L, D1),
    1/Pa^2 (D2); theta, phi, R, Q, W, psi, nu dimensionless. The model is
    unit-agnostic; base SI is the convention shared with the materials decks
    beside this file, the ACE production decks and tools/calibration."""

    def __init__(self, **kw):
        self.E      = 2.2547e10
        self.nu     = 0.2524
        self.A      = 6.892e8
        self.C      = 6.752e8
        self.D      = 3.94e-10
        self.theta  = 0.0
        self.L      = 3.94e-10
        self.phi    = 0.0
        self.R      = 28.0
        self.Q      = 28.0
        self.kappa0 = -8.05e6
        self.W      = 0.08
        self.D1     = 1.47e-9
        self.D2     = 0.0
        self.calpha = 1.0e11
        self.psi    = 1.0
        self.N      = 6.0e6
        for k, v in kw.items():
            assert hasattr(self, k), k
            setattr(self, k, v)

    @property
    def lame(self):
        return self.E * self.nu / (1 + self.nu) / (1 - 2 * self.nu)

    @property
    def mu(self):
        return self.E / 2 / (1 + self.nu)

    def Ce(self, eps):
        """Isotropic elastic tangent applied to a strain tensor."""
        return self.lame * np.trace(eps) * I3 + 2 * self.mu * eps


def invariants(sigma, alpha):
    xi = sigma - alpha
    I1 = np.trace(xi)
    s = xi - I1 / 3 * I3
    J2 = 0.5 * np.tensordot(s, s)
    J3 = np.linalg.det(s)
    return I1, J2, J3, s


def _re(x):
    return x.real if np.iscomplexobj(x) else x


def Gamma(J2, J3, psi):
    """Lode-angle function, eq. after the beta definition in [3]:
    Gamma = (1/2)[1 - q + (1+q)/psi], q = 3 sqrt(3) J3 / (2 J2^{3/2})."""
    if psi == 0 or _re(J2) == 0:
        return 1.0
    q = 3 * np.sqrt(3.0) * J3 / (2 * J2 ** 1.5)
    return 0.5 * (1 - q + (1 + q) / psi)


def Ff(I1, p):
    return p.A - p.C * np.exp(p.D * I1) - p.theta * I1


def Ffg(I1, p):
    return p.A - p.C * np.exp(p.L * I1) - p.phi * I1


def X_of_kappa(kappa, p):
    return kappa - p.R * Ff(kappa, p)


def Xg_of_kappa(kappa, p):
    # [2] eq. (14): X^g = kappa - Q * F_f(kappa) with the YIELD F_f.
    return kappa - p.Q * Ff(kappa, p)


def Fc(I1, kappa, X):
    if _re(I1) >= _re(kappa) or X == kappa:
        return 1.0
    return 1.0 - ((I1 - kappa) / (X - kappa)) ** 2


def yield_f(sigma, alpha, kappa, p):
    I1, J2, J3, _ = invariants(sigma, alpha)
    G = Gamma(J2, J3, p.psi)
    return G * G * J2 - Fc(I1, kappa, X_of_kappa(kappa, p)) * (Ff(I1, p) - p.N) ** 2


def potential_g(sigma, alpha, kappa, p):
    I1, J2, J3, _ = invariants(sigma, alpha)
    G = Gamma(J2, J3, p.psi)
    return G * G * J2 - Fc(I1, kappa, Xg_of_kappa(kappa, p)) * (Ffg(I1, p) - p.N) ** 2


def num_grad_sigma(fun, sigma, alpha, kappa, p, h=1.0e-20):
    """Complex-step gradient w.r.t. sigma: machine-exact for the analytic
    branches (the Heaviside switch is evaluated on the real part)."""
    g = np.zeros((3, 3))
    for i in range(3):
        for j in range(3):
            dp = np.zeros((3, 3), dtype=complex); dp[i, j] = 1j * h
            g[i, j] = fun(sigma.astype(complex) + dp, alpha, kappa, p).imag / h
    return g


def num_dfdkappa(sigma, alpha, kappa, p, h=1.0e-20):
    return yield_f(sigma, alpha, complex(kappa, h), p).imag / h


def evp_of_kappa(kappa, p):
    """Crush curve at the YIELD cap position (LAME reference convention)."""
    dX = X_of_kappa(kappa, p) - X_of_kappa(p.kappa0, p)
    return p.W * (np.exp(p.D1 * dX - p.D2 * dX * dX) - 1.0)


def dedkappa(kappa, p, h=1.0e-20):
    """d(eps_v^p)/d(kappa) by complex step (no shared closed form with C++)."""
    return evp_of_kappa(complex(kappa, h), p).imag / h


def halpha(dgds, alpha, p):
    J2a = 0.5 * np.tensordot(alpha, alpha)
    # Clamped at zero per the LAME GeoModel reference (GFUN floored at 0):
    # kinematic hardening stops at the limit surface, never reverses.
    Galpha = max(0.0, 1.0 - np.sqrt(J2a) / p.N) if p.N != 0 else 0.0
    dev = dgds - np.trace(dgds) / 3 * I3
    return p.calpha * Galpha * dev


class Softening:
    """Strain softening by loss of cohesion, mirroring CapSoftening.hpp,
    which follows the LAME Kayenta model (kayenta_model.F, KMM_UPDSFT):
    a coherence omega in [residual, 1] driven by the equivalent plastic
    strain accumulated after the back stress is exhausted, through
    Kayenta's logistic c(s) = (1 + e^-2k) / (1 + e^{-2k (1 - s/eps_f)}),
    omega = residual + (1 - residual) c(s); it never heals. The cohesive
    group is reduced by omega: A - C -> omega (A - C), N -> omega N;
    friction, curvature and the cap are untouched."""
    ONSET_TOL = 1.0e-6          # Kayenta: damage begins when GFUN <= 1e-6

    def __init__(self, residual, failure_strain, failure_speed):
        assert 0.0 < residual <= 1.0 and failure_strain > 0.0 and failure_speed > 0.0
        self.residual = residual
        self.failure_strain = failure_strain
        self.failure_speed = failure_speed

    def coherence(self, s):
        k = self.failure_speed
        c = (1.0 + np.exp(-2.0 * k)) / (1.0 + np.exp(-2.0 * k * (1.0 - s / self.failure_strain)))
        return self.residual + (1.0 - self.residual) * c

    @staticmethod
    def apply(P, omega):
        """Return a copy of P with the cohesive group reduced by omega."""
        Q = BlendParams(**{k: getattr(P, k) for k in BlendParams.FIELDS})
        Q.C = P.A - omega * (P.A - P.C)
        Q.N = omega * P.N
        return Q

    @staticmethod
    def project_backstress(alpha, N):
        mag = np.sqrt(0.5 * np.tensordot(alpha, alpha))
        if mag > N and mag > 0.0:
            return (N / mag) * alpha
        return alpha

    def advance(self, s_old, deqps, sigma, alpha, kappa, N):
        started = s_old > 0.0
        on_shear = np.trace(sigma) >= kappa
        mag = np.sqrt(0.5 * np.tensordot(alpha, alpha))
        exhausted = N > 0.0 and mag >= (1.0 - self.ONSET_TOL) * N
        if (started or exhausted) and on_shear:
            return s_old + deqps
        return s_old


def hkappa(dgds, kappa, p):
    ded = dedkappa(kappa, p)
    if ded == 0.0:
        return 0.0
    h = np.trace(dgds) / ded
    # Cap-lock saturation (LAME reference): crush curve exhausted.
    if abs(evp_of_kappa(kappa, p)) >= abs(p.W):
        K = p.lame + 2 * p.mu / 3
        h = -0.01 * K * K
    return h


def plastic_rates(sigma, alpha, kappa, deps_sub, p):
    """Forward-Euler increments at the given state for substrain deps_sub.
    dgamma clamped at zero (elastic unloading within a substep); dkappa
    clamped from above (no cap contraction)."""
    dfds = num_grad_sigma(yield_f, sigma, alpha, kappa, p)
    dgds = num_grad_sigma(potential_g, sigma, alpha, kappa, p)
    dfda = -dfds
    ha = halpha(dgds, alpha, p)
    hk = hkappa(dgds, kappa, p)
    dfdk = num_dfdkappa(sigma, alpha, kappa, p)
    Cedg = ce_apply(p, dgds)
    chi = np.tensordot(dfds, Cedg) - np.tensordot(dfda, ha) - dfdk * hk
    dgam = np.tensordot(ce_apply(p, dfds), deps_sub) / chi if chi != 0 else 0.0
    dgam = max(dgam, 0.0)
    dsig = ce_apply(p, deps_sub) - dgam * Cedg
    dalp = dgam * ha
    dkap = min(dgam * hk, 0.0)
    return dsig, dalp, dkap


def drift_correct(sigma, alpha, kappa, p, tol, max_iter=20):
    """Algorithm 2 of [3] with the Sloan normal-correction fallback."""
    for _ in range(max_iter + 1):
        f = yield_f(sigma, alpha, kappa, p)
        if abs(f) < tol:
            break
        dfds = num_grad_sigma(yield_f, sigma, alpha, kappa, p)
        dgds = num_grad_sigma(potential_g, sigma, alpha, kappa, p)
        dfda = -dfds
        ha = halpha(dgds, alpha, p)
        hk = hkappa(dgds, kappa, p)
        dfdk = num_dfdkappa(sigma, alpha, kappa, p)
        Cedg = ce_apply(p, dgds)
        chi = np.tensordot(dfds, Cedg) - np.tensordot(dfda, ha) - dfdk * hk
        dg = f / chi if chi != 0 else 0.0
        dk = min(dg * hk, 0.0)
        sigma_k = sigma - dg * Cedg
        alpha_k = alpha + dg * ha
        kappa_k = kappa + dk
        if abs(yield_f(sigma_k, alpha_k, kappa_k, p)) > abs(f):
            denom = np.tensordot(dfds, dfds)
            dg = f / denom if denom != 0 else 0.0
            sigma_k = sigma - dg * dfds
            alpha_k = alpha
            kappa_k = kappa
        sigma, alpha, kappa = sigma_k, alpha_k, kappa_k
    return sigma, alpha, kappa


def elastic_fraction(sigma_n, alpha_n, kappa_n, deps, p0, p1, tol):
    """Mirror of CapIntegrator::elastic_fraction: the fraction of the
    increment that is elastic, found by Pegasus iteration on
    f(sigma_n + C(P_a) : (a deps)) with the parameters blended to a."""
    def f_at(a):
        Pa = blend_params(p0, p1, a)
        return yield_f(sigma_n + ce_apply(Pa, a * deps), alpha_n, kappa_n, Pa)
    f0 = f_at(0.0)
    if f0 > tol:
        return 0.0
    lo, flo, hi, fhi = 0.0, f0, 1.0, f_at(1.0)
    if fhi <= 0.0:
        return 0.0
    if f0 >= -tol:
        dfds = num_grad_sigma(yield_f, sigma_n, alpha_n, kappa_n, p0)
        if np.sum(dfds * ce_apply(p0, deps)) >= 0.0:
            return 0.0
        n_scan, a_prev, f_prev, inside, found = 16, 0.0, f0, False, False
        for j in range(1, n_scan + 1):
            a = j / n_scan
            fa = fhi if j == n_scan else f_at(a)
            if fa < -tol:
                inside = True
            if inside and fa > 0.0:
                lo, flo, hi, fhi, found = a_prev, f_prev, a, fa, True
                break
            a_prev, f_prev = a, fa
        if not found or flo >= 0.0:
            return 0.0
    for _ in range(60):
        a = hi - fhi * (hi - lo) / (fhi - flo)
        fa = f_at(a)
        if abs(fa) <= tol or (hi - lo) < 1.0e-15:
            return max(0.0, min(a, 1.0))
        if fa * fhi < 0.0:
            lo, flo = hi, fhi
        else:
            flo = flo * fhi / (fhi + fa)
        hi, fhi = a, fa
    return max(0.0, min(hi, 1.0))


def integrate_step(sigma_n, alpha_n, kappa_n, deps, p, p_begin=None,
                   tol_scale=None, stol=1.0e-4, max_substeps=200):
    """Sloan-style adaptive substepping: modified-Euler (RK1/RK2) pairs
    with relative stress-error control; each accepted substep is followed
    by the drift correction. The parameters ramp linearly from p_begin to
    p across the substep pseudo-time (RK1 rates at the substep start, RK2
    rates and the drift correction at the substep end), mirroring the C++
    CapIntegrator exactly; p_begin defaults to p."""
    p1 = as_blendable(p)
    p0 = p1 if p_begin is None else as_blendable(p_begin)

    sigma_tr = sigma_n + ce_apply(p1, deps)
    if yield_f(sigma_tr, alpha_n, kappa_n, p1) <= 0.0:
        return sigma_tr, alpha_n.copy(), kappa_n

    if tol_scale is None:
        K1 = p1.lame + 2.0 * p1.mu / 3.0
        E1 = 9.0 * K1 * p1.mu / (3.0 * K1 + p1.mu)
        tol = 1.0e-12 * E1 * E1
    else:
        tol = tol_scale
    dT_min = 1.0 / max_substeps

    # Elastic part first, up to the surface; see CapIntegrator::integrate.
    a_e = elastic_fraction(sigma_n, alpha_n, kappa_n, deps, p0, p1, tol)
    sigma, alpha, kappa = sigma_n.copy(), alpha_n.copy(), kappa_n
    if a_e > 0.0:
        sigma = sigma_n + ce_apply(blend_params(p0, p1, a_e), a_e * deps)
    T, dT = a_e, 1.0 - a_e
    nsub, nsub_max = 0, 4 * max_substeps
    while T < 1.0 and nsub < nsub_max:
        deps_sub = dT * deps
        Pa = blend_params(p0, p1, T)
        Pb = blend_params(p0, p1, T + dT)
        dsig1, dalp1, dkap1 = plastic_rates(sigma, alpha, kappa, deps_sub, Pa)
        dsig2, dalp2, dkap2 = plastic_rates(sigma + dsig1, alpha + dalp1,
                                            kappa + dkap1, deps_sub, Pb)
        sig_new = sigma + 0.5 * (dsig1 + dsig2)
        alp_new = alpha + 0.5 * (dalp1 + dalp2)
        kap_new = kappa + 0.5 * (dkap1 + dkap2)

        err = np.linalg.norm(dsig2 - dsig1)
        scale = max(np.linalg.norm(sig_new), 1.0e-12)
        R = 0.5 * err / scale

        if R > stol and dT > dT_min:
            q = max(0.9 * np.sqrt(stol / R), 0.1)
            dT = max(q * dT, dT_min)
            nsub += 1
            continue

        sigma, alpha, kappa = drift_correct(sig_new, alp_new, kap_new, Pb, tol)
        T += dT
        q = min(0.9 * np.sqrt(stol / max(R, 1.0e-30)), 1.1)
        dT = min(q * dT, 1.0 - T)
        if dT < dT_min:
            dT = min(dT_min, 1.0 - T)
        nsub += 1
    return sigma, alpha, kappa


def drive(eps_of_t, nsteps, p, soften=None):
    """Integrate a strain history; returns list of
    (t, sigma, kappa, evp, coherence). With `soften` (a Softening) the
    coherence converged at the previous step reduces the cohesive group for
    the whole step and the back stress is projected onto its shrunken
    bounding surface first, mirroring the kernel's one-step lag."""
    sigma = np.zeros((3, 3))
    alpha = np.zeros((3, 3))
    kappa = p.kappa0
    eps_prev = eps_of_t(0.0)
    out = [(0.0, sigma.copy(), kappa, 0.0, 1.0)]
    evp = 0.0
    s_dmg = 0.0
    omega = 1.0
    P_full = as_blendable(p)
    Cinv_vol = 1.0 / (3 * p.lame + 2 * p.mu)   # for volumetric plastic strain
    for n in range(1, nsteps + 1):
        t = n / nsteps
        eps = eps_of_t(t)
        deps = eps - eps_prev
        P = P_full
        if soften is not None:
            P = Softening.apply(P_full, omega)
            alpha = Softening.project_backstress(alpha, P.N)
        sigma_tr = sigma + ce_apply(P, deps)
        sigma_new, alpha, kappa = integrate_step(sigma, alpha, kappa, deps, P)
        # plastic strain increment = C^-1 : (sigma_tr - sigma_new)
        dsig = sigma_tr - sigma_new
        devolps = Cinv_vol * np.trace(dsig)
        evp += devolps
        if soften is not None:
            tr_d = np.trace(dsig)
            deps_p = (tr_d / (9.0 * (P.lame + 2.0 * P.mu / 3.0))) * I3 \
                     + (1.0 / (2.0 * P.mu)) * (dsig - (tr_d / 3.0) * I3)
            dev_p = deps_p - np.trace(deps_p) / 3.0 * I3
            deqps = np.sqrt(2.0 / 3.0) * np.linalg.norm(dev_p)
            s_dmg = soften.advance(s_dmg, deqps, sigma_new, alpha, kappa, P.N)
            omega = min(omega, soften.coherence(s_dmg))
        sigma = sigma_new
        eps_prev = eps
        out.append((t, sigma.copy(), kappa, evp, omega))
    return out


def _logm_sym(A):
    w, V = np.linalg.eigh(A)
    return (V * np.log(w)) @ V.T


def _expm_sym(A):
    w, V = np.linalg.eigh(A)
    return (V * np.exp(w)) @ V.T


def _sqrtm_sym(A):
    w, V = np.linalg.eigh(A)
    return (V * np.sqrt(w)) @ V.T


def compliance(tau, p):
    """C^-1 : tau for the isotropic elastic tangent."""
    lam, mu = p.lame, p.mu
    return tau / (2 * mu) - lam / (2 * mu * (3 * lam + 2 * mu)) * np.trace(tau) * I3


def drive_fd(F_of_t, nsteps, p):
    """Finite-deformation driver mirroring the kernel's exp/log-map
    kinematics: the small-strain integrator runs unchanged in logarithmic
    elastic strain / Kirchhoff stress space. Returns (t, cauchy, kappa,
    evp) tuples."""
    alpha = np.zeros((3, 3))
    kappa = p.kappa0
    Fp = np.eye(3)
    F_prev = F_of_t(0.0)
    out = [(0.0, np.zeros((3, 3)), kappa, 0.0)]
    evp = 0.0
    Cinv_vol = 1.0 / (3 * p.lame + 2 * p.mu)
    for n in range(1, nsteps + 1):
        t = n / nsteps
        F = F_of_t(t)
        Fpinv = np.linalg.inv(Fp)
        Cpinv = Fpinv @ Fpinv.T
        eps_tr = 0.5 * _logm_sym(F @ Cpinv @ F.T)
        eps_e_n = 0.5 * _logm_sym(F_prev @ Cpinv @ F_prev.T)
        deps = eps_tr - eps_e_n
        tau_n = p.Ce(eps_e_n)
        tau_tr = tau_n + p.Ce(deps)
        tau, alpha, kappa = integrate_step(tau_n, alpha, kappa, deps, p)
        evp += Cinv_vol * np.trace(tau_tr - tau)
        # plastic update: elastic log strain consistent with tau
        be_new = _expm_sym(2.0 * compliance(tau, p))
        Finv = np.linalg.inv(F)
        Cpinv_new = Finv @ be_new @ Finv.T
        Fp = _sqrtm_sym(np.linalg.inv(Cpinv_new))
        out.append((t, tau / np.linalg.det(F), kappa, evp))
        F_prev = F
    return out


# Base SI, matching materials_permafrost*.yaml exactly (see CapParams).
SALEM_END = dict(K=1.517703284868067e10, G=9.001517087192591e9,
                 A=6.892e8, C=6.752e8, N=6.0e6, kappa0=-8.05e6, W=0.08,
                 D1=1.47e-9, calpha=1.0e11)

THAWED_TEST_END = dict(K=5.0e9, G=2.0e7, A=1.0e7, C=9.0e6, N=5.0e5,
                       kappa0=-5.0e5, W=0.4, D1=1.0e-8, calpha=5.0e8)

THAWED_TEST_SHARED = dict(D=1.0e-9, theta=0.05, L=8.0e-10, phi=0.04,
                          R=8.0, Q=6.0, psi=1.0, D2=0.0)


class BlendParams:
    """Plain parameter container mirroring the C++ CapParameters: the 15
    cap parameters plus the Lame constants, all directly assignable (the
    kernel builds lame = K - 2G/3, mu = G, not the E/nu route)."""
    FIELDS = ('A', 'D', 'C', 'theta', 'R', 'kappa0', 'W', 'D1', 'D2',
              'calpha', 'psi', 'N', 'L', 'phi', 'Q', 'lame', 'mu')

    def __init__(self, **kw):
        for k in self.FIELDS:
            setattr(self, k, kw.get(k, 0.0))


def blend_params(a, b, T):
    """Mirror of CapIntegrator::blend."""
    r = BlendParams()
    for k in BlendParams.FIELDS:
        setattr(r, k, (1.0 - T) * getattr(a, k) + T * getattr(b, k))
    return r


def as_blendable(p):
    if isinstance(p, BlendParams):
        return p
    return BlendParams(**{k: getattr(p, k) for k in BlendParams.FIELDS})


def ce_apply(P, eps):
    """C^e(P) : eps for the isotropic tangent."""
    return P.lame * np.trace(eps) * I3 + 2.0 * P.mu * eps


def temperature_factor(dT, dT_ref, m):
    """g = (<dT> / dT_ref)^m with the Macaulay bracket, mirroring the
    Permafrost kernel: 0 for dT <= 0."""
    if dT <= 0.0:
        return 0.0
    return (dT / dT_ref) ** m


def permafrost_map(phi_ice, frozen, thawed, shared, nu_max=0.45, S=None,
                   b=None, g_E=None):
    """Parameter map, mirroring the Permafrost kernel exactly. Two
    interpolation variables: phi_ice is the ice VOLUME fraction and
    drives cohesion/bonding (A, C, N, calpha) and elasticity; S is the
    ice SATURATION and drives pore collapse (kappa0, W, D1). S defaults
    to phi_ice, which is the pure-saturation map. Friction/shape come
    from the (thawed) sediment skeleton; G and K are log-linear in
    phi_ice with the effective Poisson ratio capped at nu_max preserving
    G; lame = K - 2G/3, mu = G.

    Temperature dependence: b = phi_ice g(T) replaces phi_ice for the
    cohesive group, and g_E multiplies the frozen moduli before the
    geometric interpolation, ln K = (1 - phi_ice) ln K_t + phi_ice ln(K_f
    g_E), bounded below by the thawed value. b defaults to phi_ice; g_E
    None means no temperature dependence (the pre-dependence moduli)."""
    if S is None:
        S = phi_ice
    if b is None:
        b = phi_ice

    def modulus(key):
        if g_E is None:
            return np.exp((1.0 - phi_ice) * np.log(thawed[key])
                          + phi_ice * np.log(frozen[key]))
        if g_E <= 0.0:
            return thawed[key]
        y = np.exp((1.0 - phi_ice) * np.log(thawed[key])
                   + phi_ice * (np.log(frozen[key]) + np.log(g_E)))
        return max(y, thawed[key])

    K = modulus('K')
    G = modulus('G')
    nu = (3.0 * K - 2.0 * G) / (2.0 * (3.0 * K + G))
    if nu > nu_max:
        nu = nu_max
        K = 2.0 * G * (1.0 + nu) / (3.0 * (1.0 - 2.0 * nu))

    def lerp(key):
        return (1.0 - b) * thawed[key] + b * frozen[key]

    def lerp_p(key):
        return (1.0 - S) * thawed[key] + S * frozen[key]

    return BlendParams(lame=K - 2.0 * G / 3.0, mu=G,
                       A=lerp('A'), C=lerp('C'), N=lerp('N'),
                       calpha=lerp('calpha'),
                       kappa0=lerp_p('kappa0'), W=lerp_p('W'),
                       D1=lerp_p('D1'),
                       D=shared['D'], theta=shared['theta'],
                       L=shared['L'], phi=shared['phi'],
                       R=shared['R'], Q=shared['Q'],
                       psi=shared['psi'], D2=shared['D2'])


def ice_volume_fraction(S, kappa, frozen, thawed, shared, n_ref,
                        n0=None, nu_max=0.45):
    """phi_ice = S n / n_ref with n = n0 (1 - |evp|/W) the current porosity,
    mirroring the Permafrost kernel. Compaction enters as the FRACTION of
    the crushable volume consumed, not as the raw strain: the two agree
    only when W = n0, which the ACE porosity override enforces but which
    does not hold in general, and the raw form drives n negative whenever
    W > n0. evp (<= 0) is read off the crush curve at the PREVIOUS
    converged kappa, so the parameters stay explicit in the plastic
    state, and the crush curve is evaluated on the pure-S map, which is
    what breaks the circularity of a W that is itself interpolated. n0
    defaults to n_ref (no porosity profile), which makes phi_ice = S times
    the fraction of pore space still open."""
    if n0 is None:
        n0 = n_ref
    Ps = permafrost_map(S, frozen, thawed, shared, nu_max)
    crushed = -evp_of_kappa(kappa, Ps) / Ps.W if Ps.W > 0.0 else 0.0
    crushed = min(1.0, max(0.0, crushed))
    return min(1.0, max(0.0, S * n0 * (1.0 - crushed) / n_ref))


def drive_permafrost(eps_of_t, f_of_t, nsteps, frozen, thawed, shared,
                     nu_max=0.45, n_ref=None, n0=None, soften=None,
                     temperature=None):
    """Strain-driven history with per-step ice saturation, mirroring the
    kernel exactly: parameters ramp from the previous step's state to the
    current one inside the integrator; the stored stress is re-expressed
    through the current stiffness before each step (the elastic strain,
    not the stress, is the state); the cap parameter starts at the FROZEN
    kappa0. Cohesion/bonding and elasticity follow the ice volume
    fraction phi_ice = S n / n_ref, evaluated at the kappa converged at the
    start of the step; pore collapse follows S. n_ref defaults to the
    frozen W, n0 to n_ref. temperature, when given, is a dict with the
    undercooling history dT_of_t and dT_ref, m, m_E; the undercooling is
    ramped across the step like S. History entries are
    (t, sigma, kappa, evp, alpha, eqps, omega, b)."""
    if n_ref is None:
        n_ref = frozen['W']
    sigma = np.zeros((3, 3))
    alpha = np.zeros((3, 3))
    kappa = frozen['kappa0']
    f_prev = f_of_t(0.0)
    eps_prev = eps_of_t(0.0)
    def factors(t):
        if temperature is None:
            return 1.0, None
        dT = temperature['dT_of_t'](t)
        return (temperature_factor(dT, temperature['dT_ref'], temperature['m']),
                temperature_factor(dT, temperature['dT_ref'], temperature['m_E']))

    g_prev, gE_prev = factors(0.0)
    b0 = ice_volume_fraction(f_prev, kappa, frozen, thawed, shared, n_ref,
                             n0, nu_max) * g_prev
    out = [(0.0, sigma.copy(), kappa, 0.0, alpha.copy(), 0.0, 1.0, b0)]
    evp = 0.0
    eqps = 0.0
    s_dmg = 0.0
    omega = 1.0
    for n in range(1, nsteps + 1):
        t = n / nsteps
        f = f_of_t(t)
        # Both fractions use the kappa converged at the start of the
        # step, exactly as the kernel reads capParameter_old.
        phi_ice_prev = ice_volume_fraction(f_prev, kappa, frozen, thawed,
                                           shared, n_ref, n0, nu_max)
        phi_ice = ice_volume_fraction(f, kappa, frozen, thawed, shared,
                                      n_ref, n0, nu_max)
        g, gE = factors(t)
        b = phi_ice * g
        P0 = permafrost_map(phi_ice_prev, frozen, thawed, shared, nu_max,
                            S=f_prev, b=phi_ice_prev * g_prev, g_E=gE_prev)
        P1 = permafrost_map(phi_ice, frozen, thawed, shared, nu_max, S=f,
                            b=b, g_E=gE)
        if soften is not None:
            # Coherence multiplies on top of the ice-fraction map, with the
            # previous step's value for the whole step.
            P0 = Softening.apply(P0, omega)
            P1 = Softening.apply(P1, omega)
            alpha = Softening.project_backstress(alpha, P1.N)
        eps = eps_of_t(t)
        deps = eps - eps_prev
        # sigma_n <- C(f) : C(f_prev)^-1 : sigma_n
        K0 = P0.lame + 2.0 * P0.mu / 3.0
        tr_s = np.trace(sigma)
        eps_e_n = (tr_s / (9.0 * K0)) * I3 + (1.0 / (2.0 * P0.mu)) * (sigma - (tr_s / 3.0) * I3)
        sigma_hat = ce_apply(P1, eps_e_n)
        sigma_tr = sigma_hat + ce_apply(P1, deps)
        sigma_new, alpha, kappa = integrate_step(sigma_hat, alpha, kappa, deps, P1, p_begin=P0)
        K1 = P1.lame + 2.0 * P1.mu / 3.0
        dsig = sigma_tr - sigma_new
        tr_d = np.trace(dsig)
        deps_p = (tr_d / (9.0 * K1)) * I3 + (1.0 / (2.0 * P1.mu)) * (dsig - (tr_d / 3.0) * I3)
        evp += np.trace(deps_p)
        dev_p = deps_p - np.trace(deps_p) / 3.0 * I3
        deqps = np.sqrt(2.0 / 3.0) * np.linalg.norm(dev_p)
        eqps += deqps
        if soften is not None:
            s_dmg = soften.advance(s_dmg, deqps, sigma_new, alpha, kappa, P1.N)
            omega = min(omega, soften.coherence(s_dmg))
        sigma = sigma_new
        f_prev = f
        g_prev, gE_prev = g, gE
        eps_prev = eps
        out.append((t, sigma.copy(), kappa, evp, alpha.copy(), eqps, omega, b))
    return out


def indicators(sigma, alpha, kappa, eqps, P, maximum_eqps=0.0):
    """Failure indicators mirroring the Permafrost kernel exactly: each
    is normalized to reach 1 at exhaustion of its mechanism. Returns a
    dict {tension, backstress, crush, eqps}."""
    I1 = np.trace(sigma)
    cap0 = P.A - P.C - P.N            # zero-pressure shear capacity Ff(0) - N
    tension = ((P.A - P.C) - Ff(I1, P)) / cap0 if cap0 > 0.0 else 0.0
    J2a = 0.5 * np.tensordot(alpha, alpha)
    backstress = np.sqrt(J2a) / P.N if P.N > 0.0 else 0.0
    evp = evp_of_kappa(kappa, P)
    crush = max(0.0, -evp) / P.W if P.W > 0.0 else 0.0
    eqps_ind = eqps / maximum_eqps if maximum_eqps > 0.0 else 0.0
    return dict(tension=tension, backstress=backstress, crush=crush,
                eqps=eqps_ind)


def selfcheck():
    p = CapParams()
    ok = True

    # 1. FD-vs-FD consistency is trivially true here; instead check the
    #    closed-form invariant identities at a general (non-principal) state.
    rng = np.random.default_rng(42)
    M = rng.normal(size=(3, 3))
    sigma = -5.0e7 * I3 + 5.0e6 * (M + M.T)   # compressive + random shear
    alpha = np.zeros((3, 3))
    a = rng.normal(size=(3, 3)); a = a + a.T
    alpha = 0.5e6 * (a - np.trace(a) / 3 * I3)   # deviatoric backstress
    kappa = -2.0e7

    # dJ3/dsigma identity: numerical gradient of J3 must equal
    # s.s - (2/3) J2 I (the matrix-product form -- the bug we fixed).
    def J3fun(s_, a_, k_, p_):
        return invariants(s_, a_)[2]
    nJ3 = num_grad_sigma(J3fun, sigma, alpha, kappa, p)
    I1, J2, J3, s = invariants(sigma, alpha)
    closed = s @ s - 2.0 / 3.0 * J2 * I3
    elementwise = s * s - 2.0 / 3.0 * J2 * I3
    # dJ3/dsigma carries units of stress^2, so both errors are measured
    # relative to the closed form's own scale: an absolute threshold would
    # only be meaningful in one unit system.
    scale = np.abs(closed).max()
    err_closed = np.abs(nJ3 - closed).max() / scale
    err_elem = np.abs(nJ3 - elementwise).max() / scale
    print(f"dJ3/dsigma: |FD - matrix-product|/scale = {err_closed:.3e}  "
          f"(elementwise-square error would be {err_elem:.3e})")
    ok &= err_closed < 1.0e-10 and err_elem > 1.0e-1

    # 2. Hydrostatic crush-curve identity: on the hydrostat the converged
    #    stress sits at I1 = X(kappa) and evp must equal the crush curve.
    p1 = CapParams()
    hist = drive(lambda t: -0.02 * t * I3, 200, p1)
    t, sig, kap, evp = hist[-1][:4]
    I1f = np.trace(sig)
    Xf = X_of_kappa(kap, p1)
    evp_curve = evp_of_kappa(kap, p1)
    print(f"hydrostatic end: I1 = {I1f:.4f}  X(kappa) = {Xf:.4f}  "
          f"rel diff = {abs(I1f-Xf)/abs(Xf):.3e}")
    print(f"hydrostatic end: evp = {evp:.6e}  crush curve = {evp_curve:.6e}  "
          f"rel diff = {abs(evp-evp_curve)/abs(evp_curve):.3e}")
    ok &= abs(I1f - Xf) / abs(Xf) < 1.0e-2
    ok &= abs(evp - evp_curve) / abs(evp_curve) < 1.0e-2

    print("SELFCHECK", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def print_history(hist):
    print("# t  sxx syy szz sxy sxz syz  kappa  evp")
    for h in hist:
        t, sig, kap, evp = h[:4]
        print(f"{t:.6f} {sig[0,0]:.8e} {sig[1,1]:.8e} {sig[2,2]:.8e} "
              f"{sig[0,1]:.8e} {sig[0,2]:.8e} {sig[1,2]:.8e} "
              f"{kap:.8e} {evp:.8e}")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "selfcheck"
    if mode == "selfcheck":
        sys.exit(selfcheck())
    elif mode == "hydrostatic":
        print_history(drive(lambda t: -0.02 * t * I3, 200, CapParams()))
    elif mode == "confined":
        eps = lambda t: np.diag([-0.04 * t, 0.0, 0.0])
        print_history(drive(eps, 200, CapParams()))
    else:
        sys.exit(f"unknown mode {mode}")
