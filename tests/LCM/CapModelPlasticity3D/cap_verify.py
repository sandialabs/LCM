#!/usr/bin/env python3
"""Verification harness: compare the LCM CapModel/Permafrost response
(single-element Albany run, homogeneous strain) against the independent
reference implementation in cap_reference.py, plus the analytic
crush-curve identity on the hydrostat and the per-mode failure/death
bookkeeping.

Usage: cap_verify.py <exo-file> <path>
  path in {hydrostatic, confined, triaxial, confined_fd, triaxial_fd,
           permafrost_thaw, permafrost_f05, permafrost_temperature,
           permafrost_temperature_field, death_tension,
           death_backstress, death_crush, death_eqps, death_displacement,
           death_distortion}
Exit code 0 on PASS.
"""

import sys
import numpy as np

import cap_reference as ref


def _open_exo(fname):
    """Open an exodus (classic netCDF) file with whichever backend is present:
    netCDF4 on developer machines, else scipy.io.netcdf_file, which the nightly's
    numpy/scipy stack already provides. Both expose ds.variables[name][:] as
    ndarrays. Requiring netCDF4 made these tests silently skip on hosts that
    lack it; the scipy fallback lets them run there too."""
    # A netCDF4 compiled against another numpy major version raises ValueError
    # on import ("numpy.dtype size changed"); treat it as absent.
    try:
        import netCDF4
    except (ImportError, ValueError):
        from scipy.io import netcdf_file
        # mmap=False so the arrays stay valid after the file object is closed.
        return netcdf_file(fname, "r", mmap=False)
    return netCDF4.Dataset(fname)


def exo_open(fname):
    ds = _open_exo(fname)
    # name_elem_var is an (nvar, len) char array; join each row to bytes and
    # strip the null/space padding (scipy hands back the raw padded record).
    names = [b"".join(row).decode('ascii', 'ignore').strip().strip('\x00')
             for row in ds.variables['name_elem_var'][:]]
    idx = {n: i for i, n in enumerate(names)}

    def var(name):
        # vals_elem_var<j>eb1, j is 1-based variable index; second array
        # index is the element (single-element meshes here). Cell-level
        # states may or may not carry an _1 suffix depending on layout.
        if name not in idx and name + '_1' in idx:
            name = name + '_1'
        return np.array(ds.variables[f'vals_elem_var{idx[name]+1}eb1'][:, 0])

    t = np.array(ds.variables['time_whole'][:])
    return t, var


def exo_series(fname):
    t, var = exo_open(fname)
    # First index = tensor component (row-major 1..9), second = int. point.
    sxx = var('Cauchy_Stress_1_1')
    syy = var('Cauchy_Stress_5_1')
    szz = var('Cauchy_Stress_9_1')
    sxy = var('Cauchy_Stress_2_1')
    kappa = var('Cap_Parameter_1')
    evp = var('volPlastic_Strain_1')
    return t, sxx, syy, szz, sxy, kappa, evp


# Salem-limestone sediment-skeleton (shared) parameters, matching the
# materials_permafrost_death_*.yaml decks (both end members = Salem,
# constant ice saturation 1.0: the trajectories are the already-verified
# CapModel paths, so the death tests isolate the failure bookkeeping).
SALEM_SHARED = dict(D=3.94e-10, theta=0.0, L=3.94e-10, phi=0.0,
                    R=28.0, Q=28.0, psi=1.0, D2=0.0)

# Per-mode death tests: load path, indicator field, deck threshold, and
# the failure_modes bit / failure_state decimal magnitude. The thresholds
# here must match the materials decks.
DEATH_MODES = {
    'death_tension':    dict(eps=lambda t: np.diag([0.0015 * t, 0.0, 0.0]),
                             key='tension', ind='Tension_Indicator',
                             threshold=0.9, bit=1, mag=1.0),
    'death_backstress': dict(eps=lambda t: np.diag([-0.04 * t, 0.0, 0.0]),
                             key='backstress', ind='Backstress_Indicator',
                             threshold=0.95, bit=2, mag=10.0),
    'death_crush':      dict(eps=lambda t: -0.02 * t * ref.I3,
                             key='crush', ind='Crush_Indicator',
                             threshold=0.25, bit=4, mag=100.0),
    'death_eqps':       dict(eps=lambda t: np.diag([-0.04 * t, 0.0, 0.0]),
                             key='eqps', ind='Eqps_Indicator',
                             threshold=1.0, bit=32, mag=100000.0,
                             max_eqps=0.01),
    'death_displacement': dict(eps=lambda t: np.diag([-0.04 * t, 0.0, 0.0]),
                               key=None, ind='Displacement_Indicator',
                               bit=16, mag=10000.0, max_disp=0.005),
}

NUM_PTS = 8


def death_distortion_main(exo):
    """Total-distortion criterion under the exp/log-map finite-deformation
    kinematics: the indicator is a pure function of the prescribed
    homogeneous deformation gradient F = diag(1 - 0.04 t, 1, 1) (trilinear
    hex, exact for the linear BC field), so the oracle is closed-form and
    no trajectory comparison is needed. The confined path is mostly
    volumetric and the isochoric measure removes that part, so the
    distortion barely exceeds 1 (1.0015 at t = 1) and the deck limit
    1.001 trips about 4/5 of the way through."""
    t, var = exo_open(exo)
    nsteps = len(t) - 1
    limit = 1.001  # must match materials_permafrost_death_distortion.yaml

    def distortion(ti):
        F = np.diag([1.0 - 0.04 * ti, 1.0, 1.0])
        C = F.T @ F
        J = np.linalg.det(F)
        return np.linalg.norm(C / J ** (2.0 / 3.0)) / np.sqrt(3.0)

    o_ind = np.array([distortion(ti) / limit for ti in t])

    # LOCA's observer writes a stale duplicate of the initial state into
    # the first post-initial output slot (index 1); mask it out.
    mask = np.ones(len(t), dtype=bool)
    if len(t) > 1:
        mask[1] = False

    ok = True

    def check(name, a, b, scale, tol):
        nonlocal ok
        err = np.abs(np.asarray(a)[mask] - np.asarray(b)[mask]).max() / scale
        status = 'ok' if err < tol else 'FAIL'
        print(f'  {name:24s} max rel diff = {err:.3e}  [{status}]')
        ok &= err < tol

    print(f'== death_distortion: Albany ({exo}) vs closed form, {nsteps} steps ==')

    # All eight points see the same homogeneous F.
    a_ind = np.array([var(f'Strain_Indicator_{p}')
                      for p in range(1, NUM_PTS + 1)])
    check('distortion indicator', a_ind.max(axis=0), o_ind, 1.0, 1.0e-12)
    check('indicator pt spread', a_ind.max(axis=0) - a_ind.min(axis=0),
          np.zeros(len(t)), 1.0, 1.0e-12)

    # Trip step (kernel trips on >=), failure_state decimal magnitude
    # 1e6 per point, bit 0x40, and the one-step cell_death lag (no ACE
    # death-status vector in a plain mechanics run; see death_main).
    n_idx = np.arange(len(t))
    trips = n_idx[np.array([distortion(ti) >= limit for ti in t])]
    assert trips.size > 0, 'oracle predicts no trip: bad test setup'
    trip = trips.min()
    assert 2 < trip < nsteps, f'trip step {trip} too close to the ends'
    print(f'  trip step: {trip} of {nsteps}')
    check('failure_modes', var('failure_modes_1'),
          64.0 * (n_idx >= trip), 1.0, 1.0e-12)
    o_state = NUM_PTS * 1.0e6 * (n_idx >= trip)
    check('failure_state', var('failure_state'), o_state,
          max(o_state.max(), 1.0), 1.0e-12)
    o_dead = (n_idx >= trip + 1).astype(float)
    check('cell_death', var('cell_death'), o_dead, 1.0, 1.0e-12)

    print('VERIFICATION', 'PASS' if ok else 'FAIL')
    return 0 if ok else 1


def death_main(exo, path):
    cfg = DEATH_MODES[path]
    t, var = exo_open(exo)
    nsteps = len(t) - 1

    hist = ref.drive_permafrost(cfg['eps'], lambda t: 1.0, nsteps,
                                ref.SALEM_END, ref.SALEM_END, SALEM_SHARED)
    P = ref.permafrost_map(1.0, ref.SALEM_END, ref.SALEM_END, SALEM_SHARED)

    # LOCA's observer writes a stale duplicate of the initial state into
    # the first post-initial output slot (index 1); mask it out.
    mask = np.ones(len(t), dtype=bool)
    if len(t) > 1:
        mask[1] = False

    ok = True

    def check(name, a, b, scale, tol):
        nonlocal ok
        err = np.abs(np.asarray(a)[mask] - np.asarray(b)[mask]).max() / scale
        status = 'ok' if err < tol else 'FAIL'
        print(f'  {name:24s} max rel diff = {err:.3e}  [{status}]')
        ok &= err < tol

    print(f'== {path}: Albany ({exo}) vs cap_reference, {nsteps} steps ==')
    TOL = 1.0e-4

    # Trajectory integrity (same comparison as the base verification).
    o_sxx = np.array([h[1][0, 0] for h in hist])
    o_szz = np.array([h[1][2, 2] for h in hist])
    o_kap = np.array([h[2] for h in hist])
    scale_s = max(np.abs(o_sxx).max(), 1.0)
    check('sigma_xx', var('Cauchy_Stress_1_1'), o_sxx, scale_s, TOL)
    check('sigma_zz', var('Cauchy_Stress_9_1'), o_szz, scale_s, TOL)
    check('kappa', var('Cap_Parameter_1'), o_kap,
          max(np.abs(o_kap).max(), 1.0), TOL)

    # All four rational indicators, every mode (they are smooth functions
    # of the verified state, so they must match wherever the trajectory
    # does).
    max_eqps = cfg.get('max_eqps', 0.0)
    o_inds = {k: np.array([ref.indicators(h[1], h[4], h[2], h[5], P,
                                          maximum_eqps=max_eqps)[k]
                           for h in hist])
              for k in ('tension', 'backstress', 'crush', 'eqps')}
    for k, exo_name in (('tension', 'Tension_Indicator_1'),
                        ('backstress', 'Backstress_Indicator_1'),
                        ('crush', 'Crush_Indicator_1'),
                        ('eqps', 'Eqps_Indicator_1')):
        check(f'{k} indicator', var(exo_name), o_inds[k],
              max(np.abs(o_inds[k]).max(), 1.0), TOL)

    n_idx = np.arange(len(t))

    if path == 'death_displacement':
        # Confined compression of the unit cube: u_x(x, t) = -0.04 t x,
        # so the displacement norm at a Gauss point is 0.04 t x_qp with
        # x_qp = (1 -+ 1/sqrt(3))/2. Four points sit at each abscissa;
        # compare the sorted per-point indicator multiset, which is
        # independent of the integration-point numbering.
        md = cfg['max_disp']
        x_near = 0.5 - 0.5 / np.sqrt(3.0)
        x_far = 0.5 + 0.5 / np.sqrt(3.0)
        o_sorted = np.sort(np.array(
            [[0.04 * ti * x / md for x in (x_near,) * 4 + (x_far,) * 4]
             for ti in t]), axis=1)
        a_sorted = np.sort(np.array(
            [var(f'Displacement_Indicator_{p}') for p in range(1, NUM_PTS + 1)]).T,
            axis=1)
        check('disp indicator (sorted)', a_sorted, o_sorted, 1.0, 1.0e-12)

        # Per-group trip steps (strict > as in the kernel), then the
        # decimal failure_state and the cell-death predicate (all 8 points
        # must fail).
        trip_far = n_idx[np.array([0.04 * ti * x_far > md for ti in t])].min()
        trip_near = n_idx[np.array([0.04 * ti * x_near > md for ti in t])].min()
        o_state = 4.0 * cfg['mag'] * (n_idx >= trip_far) + 4.0 * cfg['mag'] * (n_idx >= trip_near)
        # cell_death lags the bitmask by one step here: without the ACE
        # solver there is no death-status vector, so the live-death write
        # is disabled and cell_death carries init()'s seed from the
        # previous step's converged mask.
        o_dead = (n_idx >= trip_near + 1).astype(float)
        a_modes_sum = sum(var(f'failure_modes_{p}') for p in range(1, NUM_PTS + 1))
        o_modes_sum = float(cfg['bit']) * (4.0 * (n_idx >= trip_far) + 4.0 * (n_idx >= trip_near))
        print(f'  trip steps: far group {trip_far}, near group {trip_near}'
              f' of {nsteps}')
        check('failure_modes (sum)', a_modes_sum, o_modes_sum, 1.0, 1.0e-12)
    else:
        # Homogeneous deformation: every integration point trips at the
        # same step, the first one whose converged indicator reaches the
        # deck threshold.
        ind = o_inds[cfg['key']]
        trips = n_idx[ind >= cfg['threshold']]
        assert trips.size > 0, 'oracle predicts no trip: bad test setup'
        trip = trips.min()
        assert 2 < trip < nsteps, f'trip step {trip} too close to the ends'
        print(f'  trip step: {trip} of {nsteps}')
        o_state = NUM_PTS * cfg['mag'] * (n_idx >= trip)
        # One-step lag: see the displacement branch above.
        o_dead = (n_idx >= trip + 1).astype(float)
        check('failure_modes', var('failure_modes_1'),
              float(cfg['bit']) * (n_idx >= trip), 1.0, 1.0e-12)

    check('failure_state', var('failure_state'), o_state,
          max(o_state.max(), 1.0), 1.0e-12)
    check('cell_death', var('cell_death'), o_dead, 1.0, 1.0e-12)

    print('VERIFICATION', 'PASS' if ok else 'FAIL')
    return 0 if ok else 1


def porosity_main(exo):
    """W overridden per integration point by the linear porosity(z)
    profile (depth_test.txt / porosity_test.txt). With all DOFs
    prescribed, each Gauss point is an independent material point: the
    four points at each z-abscissa follow the reference run with
    W = porosity(z) exactly, so the per-point value multisets (sorted,
    integration-point numbering independent) match at machine precision."""
    t, var = exo_open(exo)
    nsteps = len(t) - 1
    eps = lambda time: -0.02 * time * ref.I3

    z_qp = (0.5 - 0.5 / np.sqrt(3.0), 0.5 + 0.5 / np.sqrt(3.0))
    w_qp = [np.interp(z, [0.0, 1.0], [0.10, 0.04]) for z in z_qp]

    mask = np.ones(len(t), dtype=bool)
    if len(t) > 1:
        mask[1] = False

    ok = True

    def check(name, a, b, scale, tol):
        nonlocal ok
        err = np.abs(np.asarray(a)[mask] - np.asarray(b)[mask]).max() / scale
        status = 'ok' if err < tol else 'FAIL'
        print(f'  {name:24s} max rel diff = {err:.3e}  [{status}]')
        ok &= err < tol

    print(f'== porosity_profile: Albany ({exo}) vs cap_reference, {nsteps} steps ==')
    TOL = 1.0e-4

    # Two reference runs, one per z-group.
    series = {}
    for w in w_qp:
        end = dict(ref.SALEM_END, W=w)
        # n_ref is the deck's Reference Porosity, n0 the per-point profile
        # value; W is overridden to the same profile value. The end members
        # are identical here, so the ice volume fraction cannot move any
        # parameter, but pass both explicitly rather than let them default.
        hist = ref.drive_permafrost(eps, lambda time: 1.0, nsteps,
                                    end, end, SALEM_SHARED,
                                    n_ref=0.08, n0=w)
        P = ref.permafrost_map(1.0, end, end, SALEM_SHARED)
        series[w] = dict(
            sxx=np.array([h[1][0, 0] for h in hist]),
            kappa=np.array([h[2] for h in hist]),
            evp=np.array([h[3] for h in hist]),
            crush=np.array([ref.indicators(h[1], h[4], h[2], h[5], P)['crush']
                            for h in hist]))

    for key, exo_name in (('sxx', 'Cauchy_Stress_1'), ('kappa', 'Cap_Parameter'),
                          ('evp', 'volPlastic_Strain'), ('crush', 'Crush_Indicator')):
        o_sorted = np.sort(np.array(
            [[series[w][key][i] for w in w_qp for _ in range(4)]
             for i in range(len(t))]), axis=1)
        a_sorted = np.sort(np.array(
            [var(f'{exo_name}_{p}') for p in range(1, NUM_PTS + 1)]).T, axis=1)
        scale = max(np.abs(o_sorted).max(), 1.0e-12)
        check(f'{key} (sorted per-pt)', a_sorted, o_sorted, scale, TOL)

    print('VERIFICATION', 'PASS' if ok else 'FAIL')
    return 0 if ok else 1



def volfrac_main(exo):
    """Ice volume fraction driving the parameter map. Same porosity(z)
    profile as porosity_main, but the end members DIFFER, so the profile
    reaches cohesion, bonding and elasticity through phi_ice = S n / n_ref
    and not only the crushable volume W. Saturation is constant at 1.0,
    so the two Gauss-point z-groups differ by porosity alone: shallow
    (n = 0.10 = n_ref) sits at the frozen end member, deep (n = 0.04)
    sits 60% of the way to the thawed one. If the kernel applied the
    saturation rather than the volume fraction to those parameters, both
    groups would be frozen and this comparison would fail."""
    t, var = exo_open(exo)
    nsteps = len(t) - 1
    eps = lambda time: -0.02 * time * ref.I3

    N_REF = 0.10
    z_qp = (0.5 - 0.5 / np.sqrt(3.0), 0.5 + 0.5 / np.sqrt(3.0))
    w_qp = [np.interp(z, [0.0, 1.0], [0.10, 0.04]) for z in z_qp]

    mask = np.ones(len(t), dtype=bool)
    if len(t) > 1:
        mask[1] = False

    ok = True

    def check(name, a, b, scale, tol):
        nonlocal ok
        err = np.abs(np.asarray(a)[mask] - np.asarray(b)[mask]).max() / scale
        status = 'ok' if err < tol else 'FAIL'
        print(f'  {name:24s} max rel diff = {err:.3e}  [{status}]')
        ok &= err < tol

    print(f'== volfrac_profile: Albany ({exo}) vs cap_reference, {nsteps} steps ==')
    TOL = 1.0e-4

    series = {}
    for w in w_qp:
        # Mirror the kernel's ACE override: the porosity profile sets W at
        # the point, on BOTH end members, so every interpolation of W
        # returns w and the crush curve behind phi_ice sees w as well.
        frozen = dict(ref.SALEM_END, W=w)
        thawed = dict(ref.THAWED_TEST_END, W=w)
        hist = ref.drive_permafrost(eps, lambda time: 1.0, nsteps,
                                    frozen, thawed,
                                    ref.THAWED_TEST_SHARED,
                                    n_ref=N_REF, n0=w)
        # phi_ice as the kernel writes it: formed from the saturation of this
        # step and the kappa converged at the START of it, so entry n uses
        # the kappa of entry n-1 (entry 0 uses its own, the initial state).
        phis_ice = []
        for n, h in enumerate(hist):
            kap = hist[max(0, n - 1)][2]
            phis_ice.append(ref.ice_volume_fraction(1.0, kap, frozen, thawed,
                                                ref.THAWED_TEST_SHARED,
                                                N_REF, w))
        series[w] = dict(
            sxx=np.array([h[1][0, 0] for h in hist]),
            kappa=np.array([h[2] for h in hist]),
            evp=np.array([h[3] for h in hist]),
            phi_ice=np.array(phis_ice))

    # The two groups must actually be driven apart by porosity, or the
    # comparison below would pass on a kernel that ignored phi_ice entirely.
    spread = abs(series[w_qp[0]]['phi_ice'][0] - series[w_qp[1]]['phi_ice'][0])
    print(f'  phi_ice at t=0: ' +
          ', '.join(f'n={w:.3f} -> {series[w]["phi_ice"][0]:.4f}' for w in w_qp) +
          f'   (spread {spread:.4f})')
    if spread < 0.1:
        print('  the two z-groups are not separated by porosity  [FAIL]')
        ok = False

    for key, exo_name in (('sxx', 'Cauchy_Stress_1'), ('kappa', 'Cap_Parameter'),
                          ('evp', 'volPlastic_Strain'),
                          ('phi_ice', 'Ice_Volume_Fraction')):
        o_sorted = np.sort(np.array(
            [[series[w][key][i] for w in w_qp for _ in range(4)]
             for i in range(len(t))]), axis=1)
        a_sorted = np.sort(np.array(
            [var(f'{exo_name}_{p}') for p in range(1, NUM_PTS + 1)]).T, axis=1)
        scale = max(np.abs(o_sorted).max(), 1.0e-12)
        check(f'{key} (sorted per-pt)', a_sorted, o_sorted, scale, TOL)

    print('VERIFICATION', 'PASS' if ok else 'FAIL')
    return 0 if ok else 1


def main():
    exo, path = sys.argv[1], sys.argv[2]
    if path == 'death_distortion':
        return death_distortion_main(exo)
    if path in DEATH_MODES:
        return death_main(exo, path)
    if path == 'porosity_profile':
        return porosity_main(exo)
    if path == 'volfrac_profile':
        return volfrac_main(exo)
    p = ref.CapParams()

    if path == 'hydrostatic':
        eps = lambda t: -0.02 * t * ref.I3
    elif path == 'hydrostatic_tensile':
        # materials_tensile_branch.yaml: branch point on the tensile side.
        eps = lambda t: -0.01 * t * ref.I3
        p = ref.CapParams(E=3.6e9, nu=0.48, A=3.69e6, C=1.45e6, D=2.82e-8,
                          theta=0.0, R=22.55, kappa0=1.48e7, W=0.05, D1=8.1e-9,
                          D2=0.0, calpha=1.0e9, psi=1.0, N=0.0, L=2.82e-8,
                          phi=0.0, Q=22.55)
    elif path == 'confined':
        eps = lambda t: np.diag([-0.04 * t, 0.0, 0.0])
    elif path == 'triaxial':
        eps = lambda t: np.diag([-0.025 * t, -0.008 * t, -0.012 * t])
        p = ref.CapParams(psi=0.8, L=3.5e-10, phi=0.085, theta=0.1, Q=20.0)
    elif path == 'confined_fd':
        # u = h(t) x  =>  F = I + diag(h)
        F_of_t = lambda t: np.diag([1.0 - 0.04 * t, 1.0, 1.0])
    elif path == 'triaxial_fd':
        F_of_t = lambda t: np.diag([1.0 - 0.025 * t, 1.0 - 0.008 * t, 1.0 - 0.012 * t])
        p = ref.CapParams(psi=0.8, L=3.5e-10, phi=0.085, theta=0.1, Q=20.0)
    elif path == 'permafrost_thaw':
        eps = lambda t: np.diag([-0.04 * t, 0.0, 0.0])
        # Two-point table [0,1] -> [1.0, 0.3]: same end-clamped linear
        # interpolation as the kernel's interpolate_table.
        f_of_t = lambda t: 1.0 + (0.3 - 1.0) * (t - 0.0) / (1.0 - 0.0)
    elif path == 'permafrost_f05':
        eps = lambda t: np.diag([-0.04 * t, 0.0, 0.0])
        f_of_t = lambda t: 0.5
    elif path in ('permafrost_temperature', 'permafrost_temperature_field'):
        # materials_permafrost_temperature*.yaml: constant S = 0.9, Xu 2016
        # exponents, reference undercooling 1.3 K. The table deck warms
        # from 10.3 to -0.6 K (end-clamped piecewise-linear, as the
        # kernel's interpolate_table); the field deck holds T_f - T =
        # 273.45 - 263.15 K. The strain is half that of permafrost_thaw:
        # at -0.04 t and S = 0.9 the path is ill-conditioned with or
        # without the temperature dependence (a relative perturbation of
        # 1e-12 of the strain changes sigma_xx by up to 16 percent), at
        # -0.02 t that perturbation changes it by 1.5e-12.
        eps = lambda t: np.diag([-0.02 * t, 0.0, 0.0])
        f_of_t = lambda t: 0.9
        if path == 'permafrost_temperature':
            dT_of_t = lambda t: float(np.interp(t, [0.0, 0.8, 1.0], [10.3, 0.3, -0.6]))
        else:
            dT_of_t = lambda t: 273.45 - 263.15
        temperature = dict(dT_of_t=dT_of_t, dT_ref=1.3, m=0.467, m_E=0.587)
    elif path in ('confined_softening', 'permafrost_softening'):
        # Confined compression with cohesion softening: the back stress
        # saturates early on this path (the death_backstress case trips at
        # 0.95), so damage begins well inside the 4 percent and the
        # coherence falls from 1 toward the residual. Numbers match
        # materials_softening.yaml / materials_permafrost_softening.yaml.
        # Deviatoric path: confined compression of Salem never yields on the
        # shear branch (its oedometric stress path climbs below the
        # envelope), so it cannot exercise softening.
        eps = lambda t: np.diag([-0.030 * t, 0.012 * t, 0.012 * t])
        f_of_t = lambda t: 1.0
        # failure_strain small enough that the damage strain passes it inside
        # the path, so the logistic is exercised through its midpoint.
        soften = ref.Softening(residual=0.3, failure_strain=2.0e-3, failure_speed=2.0)
        # Cap pushed out of reach (100x Salem) so the path is shear-dominated.
        p = ref.CapParams(kappa0=-8.05e8)
        SOFT_END = dict(ref.SALEM_END, kappa0=-8.05e8)
    else:
        sys.exit(f'unknown path {path}')

    t, sxx, syy, szz, sxy, kappa, evp = exo_series(exo)
    nsteps = len(t) - 1
    if path == 'permafrost_softening':
        hist = ref.drive_permafrost(eps, f_of_t, nsteps, SOFT_END,
                                    SOFT_END, SALEM_SHARED, soften=soften)
    elif path == 'confined_softening':
        hist = ref.drive(eps, nsteps, p, soften=soften)
    elif path.startswith('permafrost_temperature'):
        hist = ref.drive_permafrost(eps, f_of_t, nsteps, ref.SALEM_END,
                                    ref.THAWED_TEST_END, ref.THAWED_TEST_SHARED,
                                    temperature=temperature)
    elif path.startswith('permafrost_'):
        hist = ref.drive_permafrost(eps, f_of_t, nsteps, ref.SALEM_END,
                                    ref.THAWED_TEST_END, ref.THAWED_TEST_SHARED)
    elif path.endswith('_fd'):
        hist = ref.drive_fd(F_of_t, nsteps, p)
    else:
        hist = ref.drive(eps, nsteps, p)

    # LOCA's observer writes a stale duplicate of the initial state into
    # the first post-initial output slot (index 1); mask it out.
    mask = np.ones(len(t), dtype=bool)
    if len(t) > 1:
        mask[1] = False

    o_sxx = np.array([h[1][0, 0] for h in hist])
    o_syy = np.array([h[1][1, 1] for h in hist])
    o_szz = np.array([h[1][2, 2] for h in hist])
    o_kap = np.array([h[2] for h in hist])
    o_evp = np.array([h[3] for h in hist])

    scale_s = max(np.abs(o_sxx).max(), 1.0)
    scale_k = max(np.abs(o_kap).max(), 1.0)
    scale_e = max(np.abs(o_evp).max(), 1.0e-12)

    ok = True

    def check(name, a, b, scale, tol):
        nonlocal ok
        err = np.abs(a[mask] - b[mask]).max() / scale
        status = 'ok' if err < tol else 'FAIL'
        print(f'  {name:24s} max rel diff = {err:.3e}  [{status}]')
        ok &= err < tol

    print(f'== {path}: Albany ({exo}) vs cap_reference, {nsteps} steps ==')
    # The oracle uses finite-difference gradients and an independent
    # transcription; agreement at 1e-3 of scale over the full history is a
    # strong match for a path-dependent explicit integration.
    TOL = 1.0e-4
    check('sigma_xx', sxx, o_sxx, scale_s, TOL)
    check('sigma_yy', syy, o_syy, scale_s, TOL)
    check('sigma_zz', szz, o_szz, scale_s, TOL)
    check('kappa', kappa, o_kap, scale_k, TOL)
    check('vol plastic strain', evp, o_evp, scale_e, TOL)

    if path.endswith('_softening'):
        # The coherence itself, and proof that the case exercised the
        # mechanism: it must have left 1 and not merely sat there.
        _, var = exo_open(exo)
        coh = var('Coherence')
        # Coherence index: 6 in the drive_permafrost history, 4 in drive.
        i_coh = 6 if path.startswith('permafrost_') else 4
        o_coh = np.array([h[i_coh] for h in hist])
        check('coherence', coh, o_coh, 1.0, TOL)
        # Past the logistic midpoint (residual + half the range = 0.65).
        engaged = o_coh.min() < 0.6
        print(f'  coherence range          {o_coh.min():.4f} .. {o_coh.max():.4f}  '
              f'[{"ok" if engaged else "FAIL: softening never engaged"}]')
        ok &= engaged

    if path.startswith('permafrost_temperature'):
        # The bond variable b = phi_ice g(T) itself, and proof that the
        # cases reach the regimes they exist for: b > 2 (colder than the
        # reference), and for the warming deck b = 0 at the end (above
        # T_f, the Macaulay branch).
        _, var = exo_open(exo)
        o_b = np.array([h[7] for h in hist])
        check('bond variable', var('Bond_Variable'), o_b, max(o_b.max(), 1.0), TOL)
        engaged = o_b.max() > 2.0
        if path == 'permafrost_temperature':
            engaged &= o_b[-1] == 0.0
        print(f'  bond variable range      {o_b.min():.4f} .. {o_b.max():.4f}  '
              f'[{"ok" if engaged else "FAIL: regime not reached"}]')
        ok &= engaged

    if path == 'hydrostatic':
        # Analytic identities at the final state: I1 = X(kappa) on the
        # hydrostat, and evp on the crush curve.
        I1 = sxx[-1] + syy[-1] + szz[-1]
        X = ref.X_of_kappa(kappa[-1], p)
        evc = ref.evp_of_kappa(kappa[-1], p)
        e1 = abs(I1 - X) / abs(X)
        e2 = abs(evp[-1] - evc) / abs(evc)
        print(f'  I1 vs X(kappa)           rel diff = {e1:.3e}  '
              f'[{"ok" if e1 < 1e-2 else "FAIL"}]')
        print(f'  evp vs crush curve       rel diff = {e2:.3e}  '
              f'[{"ok" if e2 < 1e-2 else "FAIL"}]')
        ok &= e1 < 1e-2 and e2 < 1e-2

    if path == 'hydrostatic_tensile':
        # Physics, independent of the integrator's algorithm. A monotone
        # hydrostatic compression can never produce a tensile stress, I1 can
        # never increase, and every plastic step ends on the hydrostat at
        # I1 = X(kappa). And the answer must not depend on the step: the
        # reference at ten times as many steps.
        I1 = (sxx + syy + szz)[mask]
        k = kappa[mask]
        tensile = int(np.sum(I1 > 0.0))
        rises = float(np.max(np.diff(I1), initial=0.0))
        print(f'  tensile steps            {tensile}  [{"ok" if tensile == 0 else "FAIL"}]')
        print(f'  largest rise of I1       {rises:.3e} Pa  [{"ok" if rises <= 1.0e-6 * np.abs(I1).max() else "FAIL"}]')
        ok &= tensile == 0 and rises <= 1.0e-6 * np.abs(I1).max()
        # The identity holds to the drift tolerance |f| < 1e-12 E^2, which
        # here is 1.3e7 Pa^2 and, through df/dI1 on the hydrostat, about 27 Pa
        # in I1: 1e-6 of |X|. The uncorrected integrator misses it by order 1.
        plastic = np.nonzero(np.abs(np.diff(k)) > 0.0)[0] + 1
        X = np.array([ref.X_of_kappa(kk, p) for kk in k[plastic]])
        e1 = np.max(np.abs(I1[plastic] - X) / np.abs(X)) if len(plastic) else 0.0
        print(f'  I1 vs X(kappa), plastic  rel diff = {e1:.3e} over {len(plastic)} steps  '
              f'[{"ok" if len(plastic) and e1 < 1e-5 else "FAIL"}]')
        ok &= bool(len(plastic)) and e1 < 1e-5
        fine = ref.drive(eps, 10 * nsteps, p)[::10]
        f_sxx = np.array([h[1][0, 0] for h in fine])
        e2 = np.abs(sxx[mask] - f_sxx[mask]).max() / scale_s
        print(f'  vs reference at 10x steps rel diff = {e2:.3e}  [{"ok" if e2 < 1e-3 else "FAIL"}]')
        ok &= e2 < 1e-3

    print('VERIFICATION', 'PASS' if ok else 'FAIL')
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
