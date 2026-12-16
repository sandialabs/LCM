// Albany 3.0: Copyright 2016 National Technology & Engineering Solutions of
// Sandia, LLC (NTESS). This Software is released under the BSD license detailed
// in the file license.txt in the top-level Albany directory.
//
// Permafrost constitutive model: the three-invariant cap plasticity
// model specialized for frozen/thawing sediment in the ACE Arctic
// coastal erosion application, replacing J2Erosion. The integration
// and constitutive functions live in the shared CapIntegrator
// (verified against an independent reference); this kernel supplies
// parameters that vary per integration point with the ice saturation
// f. The design is recorded in
// doc/developers-guide/cap-plasticity.tex, Section "The Permafrost
// Model".
//
// Parameter map. Two interpolation variables, one per mechanism group:
// the ice VOLUME fraction phi_ice = S n / n_ref (n the current porosity,
// n_ref the required Reference Porosity at which the end members were
// calibrated) for what ice cementation controls, and the ice SATURATION
// S for what pore collapse controls.
//   cohesion/bonding  A, C, N, calpha     linear in phi_ice
//   elasticity        G(phi_ice), K(phi_ice) log-linear; effective nu
//                     capped at nu_max (default 0.45) preserving G
//   crush             kappa0, W, D1       linear in S
//   friction/shape    D, theta, L, phi,   thawed (sediment skeleton)
//                     R, Q, psi, D2       values, map-independent
// The current porosity is n = n_0 (1 - |eps_v^p| / W) with n_0 the ACE
// profile value and eps_v^p (<= 0) read off the crush curve at the
// previous converged kappa, so the parameters are explicit in the
// plastic state. Compaction enters as the FRACTION of the crushable
// volume consumed, which is the only form that does not assume W = n_0.
// With n = n_ref and no compaction, phi_ice = S and the map reduces to the
// pre-2026-08 saturation map exactly.
//
// Temperature dependence (Temperature Dependence: true; off by default).
// The variable is the undercooling dT = T_f - T below the temperature of
// first ice T_f, with the factors
//   g   = (<dT> / dT_ref)^m      on the cohesive group: the bond
//                                variable b = phi_ice g replaces phi_ice
//                                for A, C, N, calpha
//   g_E = (<dT> / dT_ref)^m_E    on the frozen moduli: ln K = (1 -
//                                phi_ice) ln K_t + phi_ice ln(K_f g_E),
//                                and the same for G
// where <x> = max(x, 0), dT_ref is the Reference Undercooling of the
// frozen calibration (g = 1 there), and m, m_E are the Temperature
// Exponent and Modulus Temperature Exponent; all three are required.
// The crush group stays on S. The thawed values are a lower bound. The
// undercooling comes from the ACE_Undercooling field written by the ACE
// thermal problem (Have ACE Undercooling: true), from the Temperature
// field and a deck Freezing Temperature, from a time table (Undercooling
// Time Values / Undercooling Values), or from the constant Undercooling,
// in that order of precedence; it is ramped across the step like S.
//
// Ice saturation comes from the ACE_Ice_Saturation field
// (Have ACE Ice Saturation: true), from a time table (Ice Saturation
// Time Values / Ice Saturation Values), or from the constant
// Ice Saturation parameter (default 1.0, frozen). The cap-parameter
// state is initialized at the FROZEN kappa0: simulations are assumed to
// start from the frozen state.
//
// Failure and element death: per-point indicators, each
// normalized to reach 1 at exhaustion of its mechanism --
//   tension      stress at the shear-surface apex, Ff(I1) - N -> 0
//   backstress   kinematic-hardening saturation, sqrt(J2(alpha)) -> N
//   crush        cap exhaustion, |eps_v^p(kappa)| -> W
//   eqps         equivalent plastic strain against a user limit
// plus the structural tilt-angle and displacement criteria carried over
// from J2Erosion. Tripped modes accumulate in the failure_modes bitmask
// (an STK-backed element state); a cell dies when enough integration
// points have failed (default: all). The death bookkeeping
// (failure_state, cell_death, death_status_vec live propagation) follows
// J2Erosion exactly, so the ACE solver and the scatter evaluators
// consume Permafrost cells without modification.
//
// ACE environment: depth profiles of porosity (W override, and the n_0
// of the ice volume fraction) and peat (eqps-limit boost), sea level
// against time, and ocean-exposure weakening of submerged erodible
// cells.

#include <MiniTensor.h>

#include "ACEcommon.hpp"
#include "Albany_Utils.hpp"
#include "CapIntegrator.hpp"
#include "Permafrost.hpp"

namespace LCM {

namespace {

// Piecewise-linear interpolation with end clamping (mirrored exactly by
// the verification reference implementation).
template <typename T>
T
interpolate_table(Teuchos::Array<RealType> const& times, Teuchos::Array<RealType> const& values, T const& t)
{
  auto const n = times.size();
  if (t <= times[0]) return T(values[0]);
  if (t >= times[n - 1]) return T(values[n - 1]);
  for (auto i = 1; i < n; ++i) {
    if (t <= times[i]) {
      return values[i - 1] + (values[i] - values[i - 1]) * (t - times[i - 1]) / (times[i] - times[i - 1]);
    }
  }
  return T(values[n - 1]);
}

}  // anonymous namespace

template <typename EvalT, typename Traits>
PermafrostKernel<EvalT, Traits>::PermafrostKernel(
    ConstitutiveModel<EvalT, Traits>& model,
    Teuchos::ParameterList*           p,
    Teuchos::RCP<Albany::Layouts> const& dl)
    : BaseKernel(model)
{
  finite_deformation_ = p->get<bool>("Finite Deformation", false);

  auto read_end_member = [](Teuchos::ParameterList& pl) {
    EndMember m;
    m.K      = pl.get<RealType>("K");
    m.G      = pl.get<RealType>("G");
    m.A      = pl.get<RealType>("A");
    m.C      = pl.get<RealType>("C");
    m.N      = pl.get<RealType>("N");
    m.kappa0 = pl.get<RealType>("kappa0");
    m.W      = pl.get<RealType>("W");
    m.D1     = pl.get<RealType>("D1");
    m.calpha = pl.get<RealType>("calpha");
    return m;
  };

  auto& frozen_pl = p->sublist("Frozen Parameters");
  auto& thawed_pl = p->sublist("Thawed Parameters");

  frozen_ = read_end_member(frozen_pl);
  thawed_ = read_end_member(thawed_pl);

  // Sediment-skeleton parameters, f-independent, from the thawed set.
  D_     = thawed_pl.get<RealType>("D");
  theta_ = thawed_pl.get<RealType>("theta");
  L_     = thawed_pl.get<RealType>("L");
  phi_   = thawed_pl.get<RealType>("phi");
  R_     = thawed_pl.get<RealType>("R");
  Q_     = thawed_pl.get<RealType>("Q");
  psi_   = thawed_pl.get<RealType>("psi", 1.0);
  D2_    = thawed_pl.get<RealType>("D2", 0.0);

  nu_max_ = p->get<RealType>("Maximum Poissons Ratio", 0.45);

  // Ice-saturation source
  have_ice_field_   = p->get<bool>("Have ACE Ice Saturation", false);
  ice_sat_constant_ = p->get<RealType>("Ice Saturation", 1.0);
  if (p->isParameter("Ice Saturation Time Values")) {
    ice_sat_times_  = p->get<Teuchos::Array<RealType>>("Ice Saturation Time Values");
    ice_sat_values_ = p->get<Teuchos::Array<RealType>>("Ice Saturation Values");
    ALBANY_ASSERT(
        ice_sat_times_.size() == ice_sat_values_.size() && ice_sat_times_.size() >= 2,
        "Ice Saturation Time Values / Values must have equal length >= 2");
  }

  // Temperature dependence. Off by default; when on, the reference
  // undercooling and both exponents are required, with no defaults, for
  // the reason Reference Porosity has none: they are properties of the
  // calibration. isParameter is asked before get because Teuchos inserts
  // a default when one is supplied.
  temperature_dependence_ = p->get<bool>("Temperature Dependence", false);
  if (temperature_dependence_) {
    for (auto const* key : {"Reference Undercooling", "Temperature Exponent", "Modulus Temperature Exponent"}) {
      ALBANY_ASSERT(p->isParameter(key), std::string("Permafrost: Temperature Dependence requires ") + key);
    }
    reference_undercooling_       = p->get<RealType>("Reference Undercooling");
    temperature_exponent_         = p->get<RealType>("Temperature Exponent");
    modulus_temperature_exponent_ = p->get<RealType>("Modulus Temperature Exponent");
    ALBANY_ASSERT(reference_undercooling_ > 0.0, "Permafrost: Reference Undercooling must be positive");
    ALBANY_ASSERT(temperature_exponent_ > 0.0, "Permafrost: Temperature Exponent must be positive");
    ALBANY_ASSERT(modulus_temperature_exponent_ > 0.0, "Permafrost: Modulus Temperature Exponent must be positive");

    // Undercooling source, in order of precedence.
    have_undercooling_field_ = p->get<bool>("Have ACE Undercooling", false);
    if (!have_undercooling_field_ && p->isParameter("Freezing Temperature")) {
      ALBANY_ASSERT(have_temperature_, "Permafrost: Freezing Temperature requires a Temperature field");
      undercooling_from_temperature_ = true;
      freezing_temperature_          = p->get<RealType>("Freezing Temperature");
    }
    if (p->isParameter("Undercooling Time Values")) {
      undercooling_times_  = p->get<Teuchos::Array<RealType>>("Undercooling Time Values");
      undercooling_values_ = p->get<Teuchos::Array<RealType>>("Undercooling Values");
      ALBANY_ASSERT(
          undercooling_times_.size() == undercooling_values_.size() && undercooling_times_.size() >= 2,
          "Permafrost: Undercooling Time Values / Values must have equal length >= 2");
    }
    bool const have_source = have_undercooling_field_ || undercooling_from_temperature_ || undercooling_times_.size() > 0 || p->isParameter("Undercooling");
    ALBANY_ASSERT(
        have_source,
        "Permafrost: Temperature Dependence requires an undercooling source: Have ACE Undercooling, Freezing "
        "Temperature with a Temperature field, Undercooling Time Values and Values, or Undercooling");
    if (p->isParameter("Undercooling")) undercooling_constant_ = p->get<RealType>("Undercooling");
  }

  // Sloan-style adaptive substepping of the explicit integration.
  substep_tolerance_ = p->get<RealType>("Substep Tolerance", 1.0e-4);
  max_substeps_      = p->get<int>("Maximum Substeps", 200);

  // Strain softening by ice-bond breakage (CapSoftening.hpp). Off by
  // default; when on, all three numbers are required, with no defaults,
  // for the reason Reference Porosity has none.
  softening_.enabled = p->get<bool>("Softening", false);
  if (softening_.enabled) {
    softening_.residual       = p->get<RealType>("Coherence Residual");
    softening_.failure_strain = p->get<RealType>("Failure Strain");
    softening_.failure_speed  = p->get<RealType>("Failure Speed");
    ALBANY_ASSERT(softening_.residual > 0.0 && softening_.residual <= 1.0,
                  "Coherence Residual must lie in (0, 1]");
    ALBANY_ASSERT(softening_.failure_strain > 0.0, "Failure Strain must be positive");
    ALBANY_ASSERT(softening_.failure_speed > 0.0, "Failure Speed must be positive");
  }

  // Failure criteria: a positive threshold (or limit) enables each
  // criterion; the default 0 disables it. The thresholds for the
  // asymptotic indicators (tension, backstress, crush) must be < 1.
  tension_indicator_threshold_    = p->get<RealType>("Tension Indicator Threshold", 0.0);
  backstress_indicator_threshold_ = p->get<RealType>("Backstress Indicator Threshold", 0.0);
  crush_indicator_threshold_      = p->get<RealType>("Crush Indicator Threshold", 0.0);
  maximum_eqps_                   = p->get<RealType>("Maximum Equivalent Plastic Strain", 0.0);
  critical_angle_                 = p->get<RealType>("Critical Angle", 0.0);
  maximum_displacement_           = p->get<RealType>("Maximum Displacement", 0.0);
  maximum_distortion_             = p->get<RealType>("Maximum Distortion", 0.0);
  disable_erosion_                = p->get<bool>("Disable Erosion", false);
  num_failed_pts_for_death_       = p->get<int>("Failed Integration Points For Death", 0);

  // Gradual death: fade a marked cell's stiffness to zero over this many
  // accepted steps. 1 = instant removal (original behavior).
  death_steps_   = p->get<int>("Death Steps", 1);
  ALBANY_ASSERT(death_steps_ >= 1, "Permafrost: Death Steps must be >= 1");
  gradual_death_ = death_steps_ > 1;

  ALBANY_ASSERT(
      critical_angle_ <= 0.0 || finite_deformation_,
      "Permafrost: the Critical Angle (tilt) criterion requires Finite Deformation");
  ALBANY_ASSERT(
      maximum_distortion_ <= 0.0 || finite_deformation_,
      "Permafrost: the Maximum Distortion criterion requires Finite Deformation");
  ALBANY_ASSERT(
      maximum_distortion_ <= 0.0 || maximum_distortion_ > 1.0,
      "Permafrost: Maximum Distortion must be > 1 (the distortion measure is 1 at rest)");
  ALBANY_ASSERT(
      tension_indicator_threshold_ < 1.0 && backstress_indicator_threshold_ < 1.0 && crush_indicator_threshold_ < 1.0,
      "Permafrost: indicator thresholds must be < 1 (the indicators reach 1 only asymptotically)");

  // ACE environment. Depth profiles are functions of z above mean sea
  // level; when a porosity source is present (file or the constant
  // ACE Bulk Porosity) it overrides the crushable volume W at each
  // integration point -- the pore space is the crushable volume,
  // independent of what fills it. Peat raises the eqps limit
  // (peat is more ductile than mineral sediment; provisional parity rule
  // pending calibration). Submerged cells of the erodible sets are
  // weakened: the cohesion (the ice/cement bond, A - C and N) by the
  // cohesion factor, the elastic moduli (uniformly, preserving nu) by
  // the stiffness factor, and the eqps limit by its factor.
  bulk_porosity_        = p->get<RealType>("ACE Bulk Porosity", 0.0);
  // Porosity at which the end-member sets were calibrated, the normalizer
  // of the ice volume fraction. Required, with no default: the only
  // defensible value is a property of the calibration, and a silent
  // default would decouple the interpolation from the end members with no
  // diagnostic. isParameter is asked before get because Teuchos inserts a
  // default when one is supplied, which would defeat the test.
  ALBANY_ASSERT(
      p->isParameter("Reference Porosity"),
      "Permafrost: Reference Porosity is required. Set it to the porosity at which the Frozen Parameters and Thawed "
      "Parameters were calibrated; setting it equal to ACE Bulk Porosity reproduces the pre-2026-08 saturation map.");
  reference_porosity_ = p->get<RealType>("Reference Porosity");
  ALBANY_ASSERT(
      reference_porosity_ > 0.0 && reference_porosity_ <= 1.0,
      "Permafrost: Reference Porosity must lie in (0, 1]");
  cohesion_weakening_   = p->get<RealType>("ACE Cohesion Weakening Factor", 1.0);
  stiffness_weakening_  = p->get<RealType>("ACE Stiffness Weakening Factor", 1.0);
  eqps_limit_weakening_ = p->get<RealType>("ACE Eqps Limit Weakening Factor", 1.0);
  if (p->isParameter("ACE Sea Level File")) {
    sea_level_ = vectorFromFile(p->get<std::string>("ACE Sea Level File"));
  }
  if (p->isParameter("ACE Time File")) {
    time_ = vectorFromFile(p->get<std::string>("ACE Time File"));
  }
  ALBANY_ASSERT(time_.size() == sea_level_.size(), "Permafrost: ACE Time File and ACE Sea Level File must have the same length");
  if (p->isParameter("ACE Z Depth File")) {
    z_above_mean_sea_level_ = vectorFromFile(p->get<std::string>("ACE Z Depth File"));
  }
  // Deck-key convention is spaces; the legacy underscore spelling is
  // still accepted (it leaked from the ACE_Porosity FIELD name).
  std::string const porosity_file_key = p->isParameter("ACE Porosity File") ? "ACE Porosity File" : "ACE_Porosity File";
  if (p->isParameter(porosity_file_key)) {
    porosity_from_file_ = vectorFromFile(p->get<std::string>(porosity_file_key));
    ALBANY_ASSERT(
        z_above_mean_sea_level_.size() == porosity_from_file_.size(),
        "Permafrost: ACE Z Depth File and ACE_Porosity File must have the same length");
  }
  if (p->isParameter("ACE Peat File")) {
    peat_from_file_ = vectorFromFile(p->get<std::string>("ACE Peat File"));
    ALBANY_ASSERT(
        z_above_mean_sea_level_.size() == peat_from_file_.size(),
        "Permafrost: ACE Z Depth File and ACE Peat File must have the same length");
  }

  // Integration-point coordinates are needed only to evaluate the depth
  // profiles and the submersion test.
  have_height_ = z_above_mean_sea_level_.size() > 0 || sea_level_.size() > 0;
  if (have_height_) this->setIntegrationPointLocationFlag(true);

  // retrieve appropriate field name strings
  std::string const cauchy_string           = stateName("Cauchy_Stress");
  std::string const backStress_string       = stateName("Back_Stress");
  std::string const capParameter_string     = stateName("Cap_Parameter");
  std::string const eqps_string             = stateName("eqps");
  std::string const coherence_string        = stateName("Coherence");
  std::string const damage_strain_string    = stateName("Damage_Strain");
  std::string const volPlasticStrain_string = stateName("volPlastic_Strain");
  std::string const strain_string           = stateName("Strain");
  std::string const F_string                = stateName("F");
  std::string const J_string                = stateName("J");
  std::string const Fp_string               = stateName("Fp");

  std::string const tension_indicator_string      = stateName("Tension_Indicator");
  std::string const backstress_indicator_string   = stateName("Backstress_Indicator");
  std::string const crush_indicator_string        = stateName("Crush_Indicator");
  std::string const eqps_indicator_string         = stateName("Eqps_Indicator");
  std::string const angle_indicator_string        = stateName("Angle_Indicator");
  std::string const displacement_indicator_string = stateName("Displacement_Indicator");
  std::string const strain_indicator_string       = stateName("Strain_Indicator");
  std::string const tilt_angle_string             = stateName("Tilt_Angle");
  std::string const ice_volume_fraction_string   = stateName("Ice_Volume_Fraction");
  std::string const bond_variable_string         = stateName("Bond_Variable");

  // define the dependent fields. Elasticity is computed internally from
  // the end-member (K, G) pairs, so there is no dependence on the
  // Elastic Modulus / Poissons Ratio fields.
  if (have_ice_field_) setDependentField("ACE_Ice_Saturation", dl->qp_scalar);
  if (have_temperature_) setDependentField("Temperature", dl->qp_scalar);
  if (have_undercooling_field_) setDependentField("ACE_Undercooling", dl->qp_scalar);
  if (maximum_displacement_ > 0.0) setDependentField("Displacement", dl->qp_vector);

  if (finite_deformation_) {
    setDependentField(F_string, dl->qp_tensor);
    setDependentField(J_string, dl->qp_scalar);
    // F_old (needed to recover the elastic log strain at t_n) is already
    // registered as a state with history by MechanicsProblem.

    // plastic deformation gradient
    setEvaluatedField(Fp_string, dl->qp_tensor);
    addStateVariable(Fp_string, dl->qp_tensor, "identity", 0.0, true, true);
  } else {
    setDependentField("Strain", dl->qp_tensor);

    // strain is a state variable (old state needed)
    addStateVariable(strain_string, dl->qp_tensor, "scalar", 0.0, true, true);
  }

  // Ice-saturation state: the saturation seen at the previous converged
  // step, used as the start of the within-step parameter ramp. Its
  // initial value matches the saturation source so that the first step
  // does not ramp spuriously (the ACE field source initializes frozen).
  RealType f_init = 1.0;
  if (!have_ice_field_) {
    f_init = (ice_sat_times_.size() > 0) ? ice_sat_values_[0] : ice_sat_constant_;
  }
  setEvaluatedField("Ice_Saturation_State", dl->qp_scalar);
  addStateVariable("Ice_Saturation_State", dl->qp_scalar, "scalar", f_init, true, false);

  // Undercooling state, the start of the ramp of the temperature factors,
  // for the same reason. The table and constant sources initialize it at
  // their first value; the field sources at Initial Undercooling, which
  // defaults to the reference undercooling (g = 1).
  if (temperature_dependence_) {
    RealType dT_init = p->get<RealType>("Initial Undercooling", reference_undercooling_);
    if (!have_undercooling_field_ && !undercooling_from_temperature_) {
      dT_init = (undercooling_times_.size() > 0) ? undercooling_values_[0] : undercooling_constant_;
    }
    setEvaluatedField("Undercooling_State", dl->qp_scalar);
    addStateVariable("Undercooling_State", dl->qp_scalar, "scalar", dT_init, true, false);
  }

  // define the evaluated fields
  setEvaluatedField(cauchy_string, dl->qp_tensor);
  setEvaluatedField(backStress_string, dl->qp_tensor);
  setEvaluatedField(capParameter_string, dl->qp_scalar);
  setEvaluatedField(eqps_string, dl->qp_scalar);
  setEvaluatedField(volPlasticStrain_string, dl->qp_scalar);
  setEvaluatedField(coherence_string, dl->qp_scalar);
  setEvaluatedField(damage_strain_string, dl->qp_scalar);

  setEvaluatedField(tension_indicator_string, dl->qp_scalar);
  setEvaluatedField(backstress_indicator_string, dl->qp_scalar);
  setEvaluatedField(crush_indicator_string, dl->qp_scalar);
  setEvaluatedField(eqps_indicator_string, dl->qp_scalar);
  setEvaluatedField(angle_indicator_string, dl->qp_scalar);
  setEvaluatedField(displacement_indicator_string, dl->qp_scalar);
  setEvaluatedField(strain_indicator_string, dl->qp_scalar);
  setEvaluatedField(tilt_angle_string, dl->qp_scalar);
  setEvaluatedField(ice_volume_fraction_string, dl->qp_scalar);
  setEvaluatedField(bond_variable_string, dl->qp_scalar);
  setEvaluatedField("failure_modes", dl->qp_scalar);
  setEvaluatedField("failure_state", dl->cell_scalar2);
  setEvaluatedField("cell_death", dl->cell_scalar2);
  // Stored per quadrature point (qp_scalar) rather than per cell: the
  // qp_scalar old-state buffer is the proven path for a nonzero initial
  // value (cap_scalar2's rank-1 old buffer is not reliably initialized).
  // The value is uniform across a cell's points.
  if (gradual_death_) setEvaluatedField("death_decay", dl->qp_scalar);

  // define the state variables
  addStateVariable(cauchy_string, dl->qp_tensor, "scalar", 0.0, true, true);

  addStateVariable(backStress_string, dl->qp_tensor, "scalar", 0.0, true, true);

  // The cap-parameter state is initialized at the frozen kappa0:
  // simulations are assumed to start from the frozen state.
  addStateVariable(capParameter_string, dl->qp_scalar, "scalar", frozen_.kappa0, true, true);

  addStateVariable(eqps_string, dl->qp_scalar, "scalar", 0.0, true, true);

  addStateVariable(volPlasticStrain_string, dl->qp_scalar, "scalar", 0.0, true, true);

  // Softening states: coherence starts intact at 1, the damage driver at 0.
  addStateVariable(coherence_string, dl->qp_scalar, "scalar", 1.0, true, p->get<bool>("Output Coherence", false));
  addStateVariable(damage_strain_string, dl->qp_scalar, "scalar", 0.0, true, p->get<bool>("Output Damage Strain", false));

  // Failure indicators (output-only) and the death bookkeeping states.
  // The failure_modes bitmask is the only one that needs its old state.
  addStateVariable(tension_indicator_string, dl->qp_scalar, "scalar", 0.0, false, p->get<bool>("Output Tension Indicator", false));
  addStateVariable(backstress_indicator_string, dl->qp_scalar, "scalar", 0.0, false, p->get<bool>("Output Backstress Indicator", false));
  addStateVariable(crush_indicator_string, dl->qp_scalar, "scalar", 0.0, false, p->get<bool>("Output Crush Indicator", false));
  addStateVariable(eqps_indicator_string, dl->qp_scalar, "scalar", 0.0, false, p->get<bool>("Output Eqps Indicator", false));
  addStateVariable(angle_indicator_string, dl->qp_scalar, "scalar", 0.0, false, p->get<bool>("Output Angle Indicator", false));
  addStateVariable(displacement_indicator_string, dl->qp_scalar, "scalar", 0.0, false, p->get<bool>("Output Displacement Indicator", false));
  addStateVariable(strain_indicator_string, dl->qp_scalar, "scalar", 0.0, false, p->get<bool>("Output Strain Indicator", false));
  addStateVariable(tilt_angle_string, dl->qp_scalar, "scalar", 0.0, false, p->get<bool>("Output Tilt Angle", false));
  addStateVariable(
      ice_volume_fraction_string, dl->qp_scalar, "scalar", 0.0, false, p->get<bool>("Output Ice Volume Fraction", false));
  addStateVariable(bond_variable_string, dl->qp_scalar, "scalar", 0.0, false, p->get<bool>("Output Bond Variable", false));
  addStateVariable("failure_modes", dl->qp_scalar, "scalar", 0.0, true, p->get<bool>("Output Failure Modes", false));
  addStateVariable("failure_state", dl->cell_scalar2, "scalar", 0.0, false, p->get<bool>("Output Failure State", false));
  addStateVariable("cell_death", dl->cell_scalar2, "scalar", 0.0, false, p->get<bool>("Output Cell Death", false));
  // Decay factor: needs its old state (it persists and advances one
  // increment per accepted step via the new->old rotation). Initialized to
  // 1.0 (intact).
  if (gradual_death_)
    addStateVariable("death_decay", dl->qp_scalar, "scalar", 1.0, true, p->get<bool>("Output Death Decay", false));
}

template <typename EvalT, typename Traits>
void
PermafrostKernel<EvalT, Traits>::init(
    Workset&                workset,
    FieldMap<ScalarT const>& dep_fields,
    FieldMap<ScalarT>&       eval_fields)
{
  std::string cauchy_string           = stateName("Cauchy_Stress");
  std::string backStress_string       = stateName("Back_Stress");
  std::string capParameter_string     = stateName("Cap_Parameter");
  std::string eqps_string             = stateName("eqps");
  std::string coherence_string        = stateName("Coherence");
  std::string damage_strain_string    = stateName("Damage_Strain");
  std::string volPlasticStrain_string = stateName("volPlastic_Strain");
  std::string strain_string           = stateName("Strain");
  std::string F_string                = stateName("F");
  std::string J_string                = stateName("J");
  std::string Fp_string               = stateName("Fp");

  std::string tension_indicator_string      = stateName("Tension_Indicator");
  std::string backstress_indicator_string   = stateName("Backstress_Indicator");
  std::string crush_indicator_string        = stateName("Crush_Indicator");
  std::string eqps_indicator_string         = stateName("Eqps_Indicator");
  std::string angle_indicator_string        = stateName("Angle_Indicator");
  std::string displacement_indicator_string = stateName("Displacement_Indicator");
  std::string strain_indicator_string       = stateName("Strain_Indicator");
  std::string tilt_angle_string             = stateName("Tilt_Angle");
  std::string ice_volume_fraction_string    = stateName("Ice_Volume_Fraction");
  std::string bond_variable_string          = stateName("Bond_Variable");

  // extract dependent MDFields
  if (have_ice_field_) ice_saturation_ = *dep_fields["ACE_Ice_Saturation"];
  if (have_temperature_) temperature_ = *dep_fields["Temperature"];
  if (have_undercooling_field_) ace_undercooling_ = *dep_fields["ACE_Undercooling"];
  if (maximum_displacement_ > 0.0) displacement_ = *dep_fields["Displacement"];
  if (finite_deformation_) {
    def_grad_ = *dep_fields[F_string];
    J_        = *dep_fields[J_string];
  } else {
    strain_ = *dep_fields["Strain"];
  }

  // extract evaluated MDFields
  stress_           = *eval_fields[cauchy_string];
  backStress_       = *eval_fields[backStress_string];
  capParameter_     = *eval_fields[capParameter_string];
  eqps_             = *eval_fields[eqps_string];
  volPlasticStrain_ = *eval_fields[volPlasticStrain_string];
  coherence_        = *eval_fields[coherence_string];
  damage_strain_    = *eval_fields[damage_strain_string];
  if (finite_deformation_) Fp_ = *eval_fields[Fp_string];
  ice_sat_state_ = *eval_fields["Ice_Saturation_State"];
  if (temperature_dependence_) {
    undercooling_state_     = *eval_fields["Undercooling_State"];
    undercooling_state_old_ = (*workset.stateArrayPtr)["Undercooling_State_old"];
  }

  tension_indicator_      = *eval_fields[tension_indicator_string];
  backstress_indicator_   = *eval_fields[backstress_indicator_string];
  crush_indicator_        = *eval_fields[crush_indicator_string];
  eqps_indicator_         = *eval_fields[eqps_indicator_string];
  angle_indicator_        = *eval_fields[angle_indicator_string];
  displacement_indicator_ = *eval_fields[displacement_indicator_string];
  strain_indicator_       = *eval_fields[strain_indicator_string];
  tilt_angle_             = *eval_fields[tilt_angle_string];
  ice_volume_fraction_    = *eval_fields[ice_volume_fraction_string];
  bond_variable_          = *eval_fields[bond_variable_string];
  failure_modes_          = *eval_fields["failure_modes"];
  failed_                 = *eval_fields["failure_state"];
  dead_                   = *eval_fields["cell_death"];
  if (gradual_death_) {
    death_decay_     = *eval_fields["death_decay"];
    death_decay_old_ = (*workset.stateArrayPtr)["death_decay_old"];
  }

  // get old state variables
  if (finite_deformation_) {
    def_grad_old_ = (*workset.stateArrayPtr)[F_string + "_old"];
    Fp_old_       = (*workset.stateArrayPtr)[Fp_string + "_old"];
  } else {
    strain_old_ = (*workset.stateArrayPtr)[strain_string + "_old"];
  }
  stress_old_           = (*workset.stateArrayPtr)[cauchy_string + "_old"];
  backStress_old_       = (*workset.stateArrayPtr)[backStress_string + "_old"];
  capParameter_old_     = (*workset.stateArrayPtr)[capParameter_string + "_old"];
  eqps_old_             = (*workset.stateArrayPtr)[eqps_string + "_old"];
  volPlasticStrain_old_ = (*workset.stateArrayPtr)[volPlasticStrain_string + "_old"];
  coherence_old_        = (*workset.stateArrayPtr)[coherence_string + "_old"];
  damage_strain_old_    = (*workset.stateArrayPtr)[damage_strain_string + "_old"];
  ice_sat_state_old_    = (*workset.stateArrayPtr)["Ice_Saturation_State_old"];
  failure_modes_old_    = (*workset.stateArrayPtr)["failure_modes_old"];

  // Read death status from the workset. The ACE solver populates this at the
  // start of each step from the prior converged cell_death state; it is held
  // FROZEN through the step's Newton solves, and operator() declares any new
  // deaths into it only in the post-convergence state pass
  // (allow_death_propagation_). The scatter evaluator reads it to skip dead
  // cells in assembly. In a plain mechanics run it is null: failure states are
  // still tracked, but no cell is removed from assembly.
  has_failed_old_ = false;
  // Deaths are declared only in the post-convergence state pass, so the active
  // set is frozen through a Newton solve (between-solve element death).
  allow_death_propagation_ = workset.allow_death_propagation;
  if (workset.death_status_vec != Teuchos::null) {
    death_status_vec_ = workset.death_status_vec;
    has_failed_old_   = true;
  }

  cell_is_erodible_ = workset.cell_is_erodible;

  current_time_ = workset.current_time;

  // Resolve the death threshold against num_pts_. A 0 value (the
  // default) means "all integration points must fail"; any other value
  // is clamped into [1, num_pts_].
  int const threshold = num_failed_pts_for_death_ <= 0 ? num_pts_ :
                        (num_failed_pts_for_death_ > static_cast<int>(num_pts_) ? static_cast<int>(num_pts_) :
                                                                                  num_failed_pts_for_death_);

  // Seed failed_ (diagnostic, decimal-encoded per-mode counts) and dead_
  // (binary cell-death flag) from the per-(cell, pt) failure-mode bitmask
  // converged at the previous step. Each set bit at (cell, pt)
  // contributes a decimal magnitude (1, 10, ..., 1000000) to
  // failed_(cell, 0) so the encoded value decodes back to per-mode trip
  // counts across all pts of the cell; operator() adds this fill's newly
  // tripped bits on top. dead_(cell, 0) is the predicate the ACE solver
  // consumes to populate death_status_vec.
  auto const num_cells = workset.numCells;
  for (auto cell = 0; cell < num_cells; ++cell) {
    double seed           = 0.0;
    int    num_failed_pts = 0;
    for (auto pt = 0; pt < num_pts_; ++pt) {
      uint8_t const m = static_cast<uint8_t>(failure_modes_old_(cell, pt));
      if (m & 0x01) seed += 1.0;
      if (m & 0x02) seed += 10.0;
      if (m & 0x04) seed += 100.0;
      if (m & 0x08) seed += 1000.0;
      if (m & 0x10) seed += 10000.0;
      if (m & 0x20) seed += 100000.0;
      if (m & 0x40) seed += 1000000.0;
      if (m != 0u) ++num_failed_pts;
    }
    failed_(cell, 0) = seed;
    // cell_death marks the cell as gone: in gradual mode that is when the
    // decay has reached 0 (fully dead); otherwise when enough points have
    // failed (instant removal). The fully-dead set is what the scatter,
    // calving, and dead-DOF rate zeroing consume.
    if (gradual_death_) {
      dead_(cell, 0) = death_decay_old_(cell, 0) <= 0.0 ? 1.0 : 0.0;
    } else {
      dead_(cell, 0) = num_failed_pts >= threshold ? 1.0 : 0.0;
    }
  }
}

template <typename EvalT, typename Traits>
KOKKOS_INLINE_FUNCTION void
PermafrostKernel<EvalT, Traits>::operator()(int cell, int pt) const
{
  using Tensor  = minitensor::Tensor<ScalarT>;
  using Tensor4 = minitensor::Tensor4<ScalarT>;

  Tensor const I(minitensor::eye<ScalarT>(num_dims_));

  // Element death: if this cell was previously marked as failed, set the
  // stress to zero and carry the internal state forward unchanged. The
  // scatter evaluator skips the cell entirely, so the values written here
  // are for output only.
  if (has_failed_old_ && (*death_status_vec_)[cell] > 0.0) {
    for (int i = 0; i < num_dims_; ++i) {
      for (int j = 0; j < num_dims_; ++j) {
        stress_(cell, pt, i, j)     = 0.0;
        backStress_(cell, pt, i, j) = backStress_old_(cell, pt, i, j);
        if (finite_deformation_) Fp_(cell, pt, i, j) = ScalarT(Fp_old_(cell, pt, i, j));
      }
    }
    capParameter_(cell, pt)     = capParameter_old_(cell, pt);
    eqps_(cell, pt)             = eqps_old_(cell, pt);
    volPlasticStrain_(cell, pt) = volPlasticStrain_old_(cell, pt);
    ice_sat_state_(cell, pt)    = ice_sat_state_old_(cell, pt);
    if (temperature_dependence_) undercooling_state_(cell, pt) = undercooling_state_old_(cell, pt);
    coherence_(cell, pt)        = coherence_old_(cell, pt);
    damage_strain_(cell, pt)    = damage_strain_old_(cell, pt);

    tension_indicator_(cell, pt)      = 0.0;
    backstress_indicator_(cell, pt)   = 0.0;
    crush_indicator_(cell, pt)        = 0.0;
    eqps_indicator_(cell, pt)         = 0.0;
    angle_indicator_(cell, pt)        = 0.0;
    displacement_indicator_(cell, pt) = 0.0;
    strain_indicator_(cell, pt)       = 0.0;
    tilt_angle_(cell, pt)             = 0.0;
    ice_volume_fraction_(cell, pt)    = 0.0;
    bond_variable_(cell, pt)          = 0.0;
    // Carry the failure-mode bitmask forward unchanged: a dead cell never
    // trips new bits, but the state must still be written every fill.
    failure_modes_(cell, pt) = failure_modes_old_(cell, pt);
    if (gradual_death_) death_decay_(cell, pt) = 0.0;
    return;
  }

  // Ice saturation at this integration point.
  ScalarT f_ice;
  if (have_ice_field_) {
    f_ice = ice_saturation_(cell, pt);
  } else if (ice_sat_times_.size() > 0) {
    f_ice = interpolate_table(ice_sat_times_, ice_sat_values_, ScalarT(current_time_));
  } else {
    f_ice = ice_sat_constant_;
  }
  if (f_ice < 0.0) f_ice = 0.0;
  if (f_ice > 1.0) f_ice = 1.0;


  // Saturation at the previous converged step: start of the parameter
  // ramp the integrator applies across its substeps.
  ScalarT f_old = ice_sat_state_old_(cell, pt);
  ice_sat_state_(cell, pt) = f_ice;

  // Temperature factors g = (<dT> / dT_ref)^m on the cohesive group and
  // g_E = (<dT> / dT_ref)^m_E on the frozen moduli, at the previous
  // converged undercooling (the start of the ramp) and the current one.
  // The Macaulay bracket <x> = max(x, 0) puts the origin at the
  // temperature of first ice; the branch on the value avoids pow(0, m)
  // and its unbounded derivative for m < 1.
  auto temperature_factor = [&](ScalarT const& dT, RealType const m) {
    if (dT <= 0.0) return ScalarT(0.0);
    return ScalarT(std::pow(dT / reference_undercooling_, m));
  };
  ScalarT g_old{1.0}, g_new{1.0}, gE_old{1.0}, gE_new{1.0};
  if (temperature_dependence_) {
    ScalarT dT;
    if (have_undercooling_field_) {
      dT = ace_undercooling_(cell, pt);
    } else if (undercooling_from_temperature_) {
      dT = freezing_temperature_ - temperature_(cell, pt);
    } else if (undercooling_times_.size() > 0) {
      dT = interpolate_table(undercooling_times_, undercooling_values_, ScalarT(current_time_));
    } else {
      dT = undercooling_constant_;
    }
    ScalarT const dT_old          = undercooling_state_old_(cell, pt);
    undercooling_state_(cell, pt) = dT;
    g_old                         = temperature_factor(dT_old, temperature_exponent_);
    g_new                         = temperature_factor(dT, temperature_exponent_);
    gE_old                        = temperature_factor(dT_old, modulus_temperature_exponent_);
    gE_new                        = temperature_factor(dT, modulus_temperature_exponent_);
  }

  // ACE environment at this integration point: depth profiles and the
  // submersion test. All evaluated on values (the profiles are data).
  RealType height = 0.0;
  if (have_height_) {
    auto const coords = this->model_.getCoordVecField();
    height            = Sacado::Value<ScalarT>::eval(coords(cell, pt, 2));
  }
  RealType const sea_level = sea_level_.size() > 0 ? interpolateVectors(time_, sea_level_, current_time_) : -999.0;
  RealType const porosity =
      porosity_from_file_.size() > 0 ? interpolateVectors(z_above_mean_sea_level_, porosity_from_file_, height) : bulk_porosity_;
  RealType const peat = peat_from_file_.size() > 0 ? interpolateVectors(z_above_mean_sea_level_, peat_from_file_, height) : 0.0;

  // Ocean exposure: cells of the erodible sets at or below sea level are
  // weakened. The weakening is instantaneous at the submersion flip (the
  // J2Erosion convention); unlike the saturation, it is not ramped
  // across the step, but it scales the moduli uniformly so the stored
  // stress re-expression is unaffected.
  bool const is_erodible = cell_is_erodible_.size() > 0 && cell_is_erodible_[cell] != 0;
  bool const submerged   = is_erodible && have_height_ && height <= sea_level;

  // Effective eqps limit: peat raises it, ocean exposure lowers it.
  RealType max_eqps_eff = maximum_eqps_;
  if (peat > 0.0) max_eqps_eff *= 1.0 + peat;
  if (submerged) max_eqps_eff /= eqps_limit_weakening_;

  // Effective distortion limit, J2Erosion's conventions for its Strain
  // Limit: peat raises the limit to at least 1 + peat, and ocean
  // exposure shrinks the allowed excess over 1 by the same factor that
  // weakens the eqps limit (the port of ACE SL Weakening Factor).
  RealType max_distortion_eff = maximum_distortion_;
  if (max_distortion_eff > 0.0) {
    if (peat > 0.0) max_distortion_eff = std::max(max_distortion_eff, 1.0 + peat);
    if (submerged) max_distortion_eff = 1.0 + (max_distortion_eff - 1.0) / eqps_limit_weakening_;
  }

  // Parameter map (see the file banner). Two interpolation variables,
  // one per mechanism group:
  //
  //   phi_ice = S n / n_ref   ice volume fraction, drives the cohesion
  //                           and bonding group (A, C, N, c^alpha) and
  //                           the elasticity, because what those
  //                           represent is ice cementing grain contacts,
  //                           and the amount of cement per unit volume is
  //                           what S alone cannot express: two points at
  //                           S = 1 and porosities 0.2 and 0.6 hold three
  //                           times different ice and are not equally
  //                           bonded.
  //
  //   S                       ice saturation, drives the pore-collapse
  //                           group (kappa0, W, D1). The crush curve
  //                           already carries the compaction history in
  //                           kappa; feeding compaction back in through
  //                           the parameters would double-count it, and
  //                           would push the parameters toward the thawed
  //                           member (loose saturated sediment) exactly
  //                           when the material is densifying, which is
  //                           the wrong direction.
  //
  // Elasticity from the (K, G) split: both moduli interpolate
  // geometrically (log-linearly) between the end members, the
  // ice-bonding dependence the frozen-soil experimental literature shows
  // for the shear AND the bulk modulus. The Wood-mixture bound remains
  // calibration guidance for the thawed K. The effective Poisson ratio
  // is capped at nu_max, preserving G (the trusted physics) and
  // reducing K.
  //
  // Temperature dependence (off unless the deck enables it): the
  // cohesive group follows the bond variable b = phi_ice g(T) in place of
  // phi_ice, and the frozen moduli are multiplied by g_E(T) before the
  // geometric interpolation in phi_ice,
  //
  //   ln K = (1 - phi_ice) ln K_t + phi_ice ln(K_f g_E),
  //
  // so that a fully frozen point follows the power law E proportional to
  // g_E to which m_E was fitted. Both are bounded below by the thawed
  // values. With the dependence off, b = phi_ice and g_E = 1.
  auto modulus = [&](RealType const y_t, RealType const y_f, ScalarT const& phi_ice, ScalarT const& g_E) {
    if (!temperature_dependence_) {
      return ScalarT(std::exp((1.0 - phi_ice) * std::log(ScalarT(y_t)) + phi_ice * std::log(ScalarT(y_f))));
    }
    if (g_E <= 0.0) return ScalarT(y_t);
    ScalarT const y = std::exp((1.0 - phi_ice) * std::log(y_t) + phi_ice * (std::log(y_f) + std::log(g_E)));
    return y < y_t ? ScalarT(y_t) : y;
  };
  auto map_params = [&](ScalarT const& b, ScalarT const& phi_ice, ScalarT const& g_E, ScalarT const& f_sat) {
    CapParameters<ScalarT> P;
    ScalarT Kmod       = modulus(thawed_.K, frozen_.K, phi_ice, g_E);
    ScalarT const Gmod = modulus(thawed_.G, frozen_.G, phi_ice, g_E);
    ScalarT nu = (3.0 * Kmod - 2.0 * Gmod) / (2.0 * (3.0 * Kmod + Gmod));
    if (nu > nu_max_) {
      nu   = nu_max_;
      Kmod = 2.0 * Gmod * (1.0 + nu) / (3.0 * (1.0 - 2.0 * nu));
    }
    P.lame   = Kmod - 2.0 * Gmod / 3.0;
    P.mu     = Gmod;
    P.A      = (1.0 - b) * thawed_.A + b * frozen_.A;
    P.C      = (1.0 - b) * thawed_.C + b * frozen_.C;
    P.N      = (1.0 - b) * thawed_.N + b * frozen_.N;
    P.calpha = (1.0 - b) * thawed_.calpha + b * frozen_.calpha;
    P.kappa0 = (1.0 - f_sat) * thawed_.kappa0 + f_sat * frozen_.kappa0;
    P.W      = (1.0 - f_sat) * thawed_.W + f_sat * frozen_.W;
    P.D1     = (1.0 - f_sat) * thawed_.D1 + f_sat * frozen_.D1;
    P.D      = D_;
    P.theta  = theta_;
    P.L      = L_;
    P.phi    = phi_;
    P.R      = R_;
    P.Q      = Q_;
    P.psi    = psi_;
    P.D2     = D2_;

    // ACE overrides: the porosity profile sets the crushable volume (the
    // pore space is what crushes, independent of what fills it), and
    // ocean exposure knocks down the cohesion -- C rises toward A so the
    // zero-pressure strength (A - C) and the offset N shrink by the
    // factor, leaving the friction slope and asymptote intact -- and the
    // moduli, uniformly (nu, and hence the nu cap, unaffected).
    if (porosity > 0.0) P.W = porosity;
    if (submerged) {
      P.C    = P.A - (P.A - P.C) / cohesion_weakening_;
      P.N    = P.N / cohesion_weakening_;
      P.lame = P.lame / stiffness_weakening_;
      P.mu   = P.mu / stiffness_weakening_;
    }
    return P;
  };

  // Cap-parameter state at the previous converged step. Read here rather
  // than just before the integrator because the ice volume fraction is
  // measured on the crush curve at this kappa.
  ScalarT const kappa_old = capParameter_old_(cell, pt);

  // Local initial (uncrushed) porosity. The ACE depth profile is the
  // source where one is given; with none, the calibration porosity is
  // used, which makes phi_ice = S identically and recovers the pre-2026-08
  // map. It is also what the profile overrides W with below, so with a
  // profile n = n_0 exp(D1 dX - D2 dX^2) stays positive by construction.
  RealType const n_initial = porosity > 0.0 ? porosity : reference_porosity_;

  // Ice volume fraction phi_ice = S n / n_ref, with the current porosity
  //
  //   n = n_0 (1 - |eps_v^p| / W).
  //
  // The crush curve measures compaction as a fraction of the crushable
  // volume W, so that fraction, not the raw strain, is what applies to
  // the pore volume actually present. Writing n = n_0 + eps_v^p instead
  // is the same expression only when W = n_0, which the ACE porosity
  // override does enforce (it sets W to the profile value) but which is
  // not true in general: with W > n_0 the raw form subtracts a volume
  // larger than the pore space and drives n negative, reporting no ice
  // in material that is still frozen. In this form |eps_v^p| / W is in
  // [0, 1] by the cap lock, so n stays in [0, n_0] with no clamp needed
  // and no assumption that W and n_0 are the same number.
  //
  // Two further deliberate choices keep this well posed:
  //
  //   - eps_v^p is read off the crush curve at kappa_old, so the
  //     parameters are explicit in the plastic state. They stay fixed
  //     across the integrator's substeps, which preserves the within-step
  //     ramping and keeps the drift correction and the no-cap-contraction
  //     clamp on the ground they were verified on. Making the parameters
  //     implicit in kappa would couple them to the return mapping.
  //
  //   - the crush curve is evaluated on the pure-S map, map_params(S, S,
  //     1, S), without the temperature factors. That is the map the
  //     pore-collapse group actually uses, and it
  //     breaks what would otherwise be a circular definition: W is one of
  //     the interpolated parameters, so a phi_ice built from W(phi_ice)
  //     would be implicit, and self-reinforcing (crushing lowers phi_ice,
  //     which lowers W, which raises |eps_v^p|/W, which lowers phi_ice
  //     again).
  auto ice_volume_fraction = [&](ScalarT const& S) {
    CapParameters<ScalarT> const Ps  = map_params(S, S, ScalarT(1.0), S);
    ScalarT const                evp = CapIntegrator<ScalarT>::compute_evp(Ps, kappa_old);
    ScalarT                      crushed{0.0};
    if (Ps.W > 0.0) crushed = -evp / Ps.W;
    if (crushed < 0.0) crushed = 0.0;
    if (crushed > 1.0) crushed = 1.0;
    ScalarT phi_ice = S * n_initial * (1.0 - crushed) / reference_porosity_;
    if (phi_ice < 0.0) phi_ice = 0.0;
    if (phi_ice > 1.0) phi_ice = 1.0;
    return phi_ice;
  };

  ScalarT const phi_ice_old = ice_volume_fraction(f_old);
  ScalarT const phi_ice_new = ice_volume_fraction(f_ice);

  ScalarT const b_old = phi_ice_old * g_old;
  ScalarT const b_new = phi_ice_new * g_new;

  ice_volume_fraction_(cell, pt) = phi_ice_new;
  bond_variable_(cell, pt)       = b_new;

  CapParameters<ScalarT> P0 = map_params(b_old, phi_ice_old, gE_old, f_old);
  CapParameters<ScalarT> P1 = map_params(b_new, phi_ice_new, gE_new, f_ice);

  // Softening: the coherence converged at the previous step reduces the
  // cohesive group of both parameter sets (an explicit lag of one step,
  // the same choice this map makes for eps_v^p). It multiplies on top of
  // the ice-volume-fraction interpolation: thaw removes ice, shear breaks
  // ice bonds, and both act on the same group.
  ScalarT const omega_old = coherence_old_(cell, pt);
  if (softening_.enabled) {
    CapSoftening<ScalarT>::apply(P0, omega_old);
    CapSoftening<ScalarT>::apply(P1, omega_old);
  }

  ScalarT const mu          = P1.mu;
  ScalarT const lame        = P1.lame;
  ScalarT const bulkModulus = P1.lame + 2.0 * P1.mu / 3.0;
  ScalarT const E           = 9.0 * bulkModulus * P1.mu / (3.0 * bulkModulus + P1.mu);

  // elastic tangent
  Tensor4 const id1 = minitensor::identity_1<ScalarT>(num_dims_);
  Tensor4 const id2 = minitensor::identity_2<ScalarT>(num_dims_);
  Tensor4 const id3 = minitensor::identity_3<ScalarT>(num_dims_);

  Tensor4 const Celastic   = lame * id3 + mu * (id1 + id2);
  Tensor4 const compliance = (1.0 / bulkModulus / 9.0) * id3 +
      (1.0 / mu / 2.0) * (0.5 * (id1 + id2) - (1.0 / 3.0) * id3);

  // Load old back stress and cap parameter
  Tensor alphaVal(num_dims_);
  for (int i = 0; i < num_dims_; ++i)
    for (int j = 0; j < num_dims_; ++j)
      alphaVal(i, j) = backStress_old_(cell, pt, i, j);

  ScalarT kappaVal = kappa_old;

  // With the cohesive group reduced, N may now sit below the stored back
  // stress; pull it onto its bounding surface so the reach of the yield
  // surface is the softened envelope and not more.
  if (softening_.enabled) CapSoftening<ScalarT>::project_backstress(alphaVal, P1.N);

  // Spectral functions of symmetric tensors, for the exp/log kinematics.
  auto fun_sym = [&](Tensor const& Asym, ScalarT (*fun)(ScalarT const&)) {
    Tensor V(num_dims_), Dg(num_dims_);
    std::tie(V, Dg) = minitensor::eig_sym(Asym);
    Tensor B(num_dims_);
    B.fill(minitensor::Filler::ZEROS);
    for (int k = 0; k < num_dims_; ++k) {
      ScalarT const fk = fun(Dg(k, k));
      for (int i = 0; i < num_dims_; ++i)
        for (int j = 0; j < num_dims_; ++j)
          B(i, j) += fk * V(i, k) * V(j, k);
    }
    return B;
  };
  auto log_sym  = [&](Tensor const& A) { return fun_sym(A, +[](ScalarT const& x) { return ScalarT(std::log(x)); }); };
  auto exp_sym  = [&](Tensor const& A) { return fun_sym(A, +[](ScalarT const& x) { return ScalarT(std::exp(x)); }); };
  auto sqrt_sym = [&](Tensor const& A) { return fun_sym(A, +[](ScalarT const& x) { return ScalarT(std::sqrt(x)); }); };

  // Kinematics: sigmaN and depsilon feed the (small-strain) integrator.
  // In finite deformation they are the Kirchhoff stress and the increment
  // of logarithmic elastic strain (exponential/logarithmic-map approach).
  Tensor sigmaN(num_dims_);
  Tensor depsilon(num_dims_);
  Tensor Fval(num_dims_);
  ScalarT Jdet = 1.0;

  if (finite_deformation_) {
    Tensor F_n(num_dims_), Fp_n(num_dims_);
    for (int i = 0; i < num_dims_; ++i) {
      for (int j = 0; j < num_dims_; ++j) {
        Fval(i, j) = def_grad_(cell, pt, i, j);
        F_n(i, j)  = def_grad_old_(cell, pt, i, j);
        Fp_n(i, j) = Fp_old_(cell, pt, i, j);
      }
    }
    Jdet = J_(cell, pt);

    // Thermal stretch: the mechanical deformation gradient excludes the
    // thermal expansion (J2Erosion convention).
    if (have_temperature_) {
      ScalarT const dtemp           = temperature_(cell, pt) - ref_temperature_;
      ScalarT const thermal_stretch = std::exp(expansion_coeff_ * dtemp);
      Fval = (1.0 / thermal_stretch) * Fval;
    }

    Tensor const Fpinv  = minitensor::inverse(Fp_n);
    Tensor const Cpinv  = minitensor::dot(Fpinv, minitensor::transpose(Fpinv));

    // Trial elastic logarithmic strain from be_tr = F Cp^-1 F^T
    Tensor const be_tr  = minitensor::dot(Fval, minitensor::dot(Cpinv, minitensor::transpose(Fval)));
    Tensor const eps_tr = 0.5 * log_sym(be_tr);

    // Elastic logarithmic strain at t_n (same Cp^-1, old F); the
    // corresponding Kirchhoff stress tau_n = C : eps_e_n is the stress
    // the integrator starts from, so the trial state is exact for the
    // hyperelastic logarithmic model.
    Tensor const be_n    = minitensor::dot(F_n, minitensor::dot(Cpinv, minitensor::transpose(F_n)));
    Tensor const eps_e_n = 0.5 * log_sym(be_n);

    depsilon = eps_tr - eps_e_n;
    sigmaN   = minitensor::dotdot(Celastic, eps_e_n);
  } else {
    for (int i = 0; i < num_dims_; ++i) {
      for (int j = 0; j < num_dims_; ++j) {
        depsilon(i, j) = strain_(cell, pt, i, j) - strain_old_(cell, pt, i, j);
        sigmaN(i, j)   = stress_old_(cell, pt, i, j);
      }
    }
    // The elastic strain, not the stress, is the state: when the moduli
    // change with the ice saturation, the stored stress is re-expressed
    // through the current stiffness, sigma_n <- C(f) : C(f_old)^-1 :
    // sigma_n. (The finite-deformation path does this by construction,
    // recovering the elastic log strain from the stored geometry.)
    ScalarT const K0   = P0.lame + 2.0 * P0.mu / 3.0;
    ScalarT const tr_s = minitensor::trace(sigmaN);
    Tensor const  eps_e_n =
        (tr_s / (9.0 * K0)) * I + (1.0 / (2.0 * P0.mu)) * (sigmaN - (tr_s / 3.0) * I);
    sigmaN = minitensor::dotdot(Celastic, eps_e_n);
    // Thermal strain increment: not supported in the small-strain path
    // (it would require the old temperature state); temperature enters
    // through the finite-deformation path (the ACE configuration).
  }

  Tensor const sigmaTr = sigmaN + minitensor::dotdot(Celastic, depsilon);

  // Plastic strain increment invariants
  ScalarT deqps(0.0), devolps(0.0);

  // f has units of stress^2; scale the drift tolerance by E^2 so the
  // convergence check is invariant to the unit system.
  ScalarT const f_tolerance = 1.0e-12 * E * E;

  // The integrator ramps the parameters from the previous step's
  // saturation to the current one across its substeps.
  CapIntegrator<ScalarT> integ;
  integ.p0 = P0;
  integ.p1 = P1;
  integ.substep_tolerance = substep_tolerance_;
  integ.max_substeps      = max_substeps_;

  Tensor sigmaVal = integ.integrate(sigmaN, alphaVal, kappaVal, depsilon, f_tolerance);
  // The integrator's stress (Kirchhoff in finite deformation), kept for the
  // softening onset test below; sigmaVal itself becomes Cauchy later.
  Tensor const sigma_integ = sigmaVal;

  // Plastic strain increment from the stress correction (zero in the
  // elastic case, where sigmaVal == sigmaTr).
  {
    Tensor dsigma       = sigmaTr - sigmaVal;
    Tensor deps_plastic = minitensor::dotdot(compliance, dsigma);
    devolps             = minitensor::trace(deps_plastic);
    Tensor dev_plastic  = deps_plastic - (1.0 / 3.0) * devolps * I;
    deqps = std::sqrt(2.0 / 3.0) * minitensor::norm(dev_plastic);
  }

  // ---- Failure indicators and element death ----
  // All criteria branch on Sacado values so the Residual and Jacobian
  // evaluations take identical paths; the indicators are output-only
  // diagnostics. sigmaVal here is the integrator's stress (Kirchhoff in
  // finite deformation), the space the yield surface lives in.
  {
    auto const     sig_v   = Sacado::Value<Tensor>::eval(sigmaVal);
    auto const     alpha_v = Sacado::Value<Tensor>::eval(alphaVal);
    RealType const kappa_v = Sacado::Value<ScalarT>::eval(kappaVal);

    RealType const Av     = Sacado::Value<ScalarT>::eval(P1.A);
    RealType const Cv     = Sacado::Value<ScalarT>::eval(P1.C);
    RealType const Dv     = Sacado::Value<ScalarT>::eval(P1.D);
    RealType const thetav = Sacado::Value<ScalarT>::eval(P1.theta);
    RealType const Nv     = Sacado::Value<ScalarT>::eval(P1.N);
    RealType const Rv     = Sacado::Value<ScalarT>::eval(P1.R);
    RealType const k0v    = Sacado::Value<ScalarT>::eval(P1.kappa0);
    RealType const Wv     = Sacado::Value<ScalarT>::eval(P1.W);
    RealType const D1v    = Sacado::Value<ScalarT>::eval(P1.D1);
    RealType const D2v    = Sacado::Value<ScalarT>::eval(P1.D2);

    // Tension: fraction of the zero-pressure shear capacity Ff(0) - N
    // already lost to mean tension; 1 where the shear surface pinches to
    // the apex Ff(I1) = N and the material has no remaining strength.
    // The backstress is deviatoric, so I1 of the relative stress equals
    // I1 of the stress itself.
    RealType const I1v    = minitensor::trace(sig_v);
    RealType const Ff_I1  = Av - Cv * std::exp(Dv * I1v) - thetav * I1v;
    RealType       tension_ind = 0.0;
    if (Av - Cv - Nv > 0.0) tension_ind = ((Av - Cv) - Ff_I1) / (Av - Cv - Nv);

    // Backstress saturation: sqrt(J2(alpha)) / N. At 1 the kinematic
    // hardening is exhausted (G^alpha = 0) and the shear response is
    // perfectly plastic -- the rational replacement for J2Erosion's
    // yield-onset criterion.
    RealType const J2a            = 0.5 * minitensor::dotdot(alpha_v, alpha_v);
    RealType const backstress_ind = Nv > 0.0 ? std::sqrt(J2a) / Nv : 0.0;

    // Crush exhaustion: |eps_v^p(kappa)| / W on the crush curve, the
    // quantity whose approach to 1 engages the cap lock.
    RealType const Ff_k0 = Av - Cv * std::exp(Dv * k0v) - thetav * k0v;
    RealType const X0    = k0v - Rv * Ff_k0;
    RealType const Ff_k  = Av - Cv * std::exp(Dv * kappa_v) - thetav * kappa_v;
    RealType const Xv    = kappa_v - Rv * Ff_k;
    RealType const dX    = Xv - X0;
    RealType const evp_v = Wv * (std::exp(D1v * dX - D2v * dX * dX) - 1.0);
    RealType const crush_ind = Wv > 0.0 ? std::max(0.0, -evp_v) / Wv : 0.0;

    // Equivalent plastic strain against the effective limit (deck limit
    // adjusted by peat and ocean exposure above).
    RealType const eqps_new = eqps_old_(cell, pt) + Sacado::Value<ScalarT>::eval(deqps);
    RealType const eqps_ind = max_eqps_eff > 0.0 ? eqps_new / max_eqps_eff : 0.0;

    // Structural criteria carried over from J2Erosion: tilt angle of the
    // rotation part of F (finite deformation only; polar_rotation is
    // SVD-based, so compute it only when the criterion is enabled), and
    // displacement norm.
    RealType theta_tilt = 0.0;
    if (critical_angle_ > 0.0 && finite_deformation_) {
      auto const Fv     = Sacado::Value<Tensor>::eval(Fval);
      auto const Q      = minitensor::polar_rotation(Fv);
      RealType   cosine = 0.5 * (minitensor::trace(Q) - 1.0);
      cosine            = cosine > 1.0 ? 1.0 : (cosine < -1.0 ? -1.0 : cosine);
      theta_tilt        = std::acos(cosine);
    }
    RealType const angle_ind = critical_angle_ > 0.0 ? std::abs(theta_tilt) / critical_angle_ : 0.0;

    RealType disp_ind     = 0.0;
    bool     disp_failure = false;
    if (maximum_displacement_ > 0.0) {
      minitensor::Vector<ScalarT> u(num_dims_);
      u.fill(displacement_, cell, pt, 0);
      auto const     u_v       = Sacado::Value<decltype(u)>::eval(u);
      RealType const disp_norm = minitensor::norm(u_v);
      disp_ind     = disp_norm / maximum_displacement_;
      disp_failure = disp_norm > maximum_displacement_;
    }

    // Total distortion: the norm of the isochoric right Cauchy-Green
    // tensor over sqrt(3), J2Erosion's strain measure. It is 1 at rest
    // and includes the elastic stretch, so it catches the collapse of
    // thawed material whose stress -- and hence eqps -- stays small as
    // the stiffness drops with the ice bonding. The isochoric
    // normalization makes the thermal (spherical) stretch irrelevant.
    RealType distortion_ind     = 0.0;
    bool     distortion_failure = false;
    if (max_distortion_eff > 0.0 && finite_deformation_) {
      auto const     Fv         = Sacado::Value<Tensor>::eval(Fval);
      auto const     Cv         = minitensor::transpose(Fv) * Fv;
      RealType const Jv         = minitensor::det(Fv);
      RealType const distortion = minitensor::norm((1.0 / std::cbrt(Jv * Jv)) * Cv) / std::sqrt(3.0);
      distortion_ind            = distortion / max_distortion_eff;
      distortion_failure        = distortion >= max_distortion_eff;
    }

    tension_indicator_(cell, pt)      = tension_ind;
    backstress_indicator_(cell, pt)   = backstress_ind;
    crush_indicator_(cell, pt)        = crush_ind;
    eqps_indicator_(cell, pt)         = eqps_ind;
    angle_indicator_(cell, pt)        = angle_ind;
    displacement_indicator_(cell, pt) = disp_ind;
    strain_indicator_(cell, pt)       = distortion_ind;
    tilt_angle_(cell, pt)             = theta_tilt;

    // Per-(cell, pt) OR-accumulation: add each mode's decimal magnitude
    // to `failed` exactly the first time that mode trips at this
    // integration point. `mask` starts from the bitmask converged at the
    // previous step and is written back to failure_modes_ below, so a
    // criterion that keeps tripping contributes its magnitude once and
    // only once across the run. When disable_erosion_ is true the cell
    // cannot die, so the bitmask and the accumulator are left untouched;
    // the indicators above are still computed for diagnostics.
    auto&&  failed = failed_(cell, 0);
    uint8_t mask   = static_cast<uint8_t>(failure_modes_old_(cell, pt));
    auto    trip   = [&](bool fired, uint8_t bit, double magnitude) {
      if (fired == false) return;
      if (disable_erosion_) return;
      if ((mask & bit) != 0u) return;
      mask = static_cast<uint8_t>(mask | bit);
      failed += magnitude;
    };

    trip(tension_indicator_threshold_ > 0.0 && tension_ind >= tension_indicator_threshold_, 0x01, 1.0);
    trip(backstress_indicator_threshold_ > 0.0 && backstress_ind >= backstress_indicator_threshold_, 0x02, 10.0);
    trip(crush_indicator_threshold_ > 0.0 && crush_ind >= crush_indicator_threshold_, 0x04, 100.0);
    trip(critical_angle_ > 0.0 && std::abs(theta_tilt) >= critical_angle_, 0x08, 1000.0);
    trip(disp_failure, 0x10, 10000.0);
    trip(max_eqps_eff > 0.0 && eqps_ind >= 1.0, 0x20, 100000.0);
    trip(distortion_failure, 0x40, 1000000.0);

    // Persist this fill's updated bitmask (old | newly tripped bits) to
    // the STK-backed state, so it follows the cell across workset
    // rebuilds.
    failure_modes_(cell, pt) = static_cast<double>(mask);

    // Death propagation: when the last pt of a cell is processed, check whether
    // enough pts now have a failure bit set to meet the death threshold, advance
    // the gradual-decay state, and (when fully dead) mark the cell dead. Points
    // are processed in order, so at the last pt every failure_modes_(cell, p) is
    // current. The threshold must match the one used by init() so the seed and
    // the update are consistent.
    //
    // allow_death_propagation_ restricts this to the post-convergence state
    // pass: within a Newton solve the death set is frozen (dead_ keeps its
    // step-start seed and the stress decay uses the frozen death_decay_old_), so
    // no cell can die mid-iteration -- which would leave an unpinned singular
    // tangent and let a garbage step self-certify a whole-mesh death (GitHub
    // #114). The one-step free-fall the eager live write below used to guard
    // against no longer arises: a cell that reaches decay 0 in this pass is
    // marked dead here and skipped by the driver at the next step's start,
    // never assembled at zero stiffness.
    if (pt == num_pts_ - 1 && allow_death_propagation_ && (has_failed_old_ || gradual_death_)) {
      int const threshold = num_failed_pts_for_death_ <= 0 ? num_pts_ :
                            (num_failed_pts_for_death_ > static_cast<int>(num_pts_) ? static_cast<int>(num_pts_) :
                                                                                      num_failed_pts_for_death_);
      int num_failed_pts = 0;
      for (auto p = 0; p < num_pts_; ++p) {
        if (static_cast<uint8_t>(Sacado::Value<ScalarT>::eval(failure_modes_(cell, p))) != 0u) {
          ++num_failed_pts;
        }
      }
      bool const marked = num_failed_pts >= threshold;

      if (gradual_death_) {
        // Advance the decay one increment per accepted step. Computing it
        // from the start-of-step value (death_decay_old_) makes the write
        // idempotent across the step's fills; the new->old rotation then
        // advances it exactly once per accepted step. cell_death flips to 1
        // only when the decay reaches 0 -- the fully-dead signal the scatter,
        // calving, and dead-DOF rate zeroing consume.
        double const d_old = death_decay_old_(cell, 0);
        double       d_new = d_old;
        if (marked && d_old > 0.0) {
          d_new = d_old - 1.0 / static_cast<double>(death_steps_);
          if (d_new < 0.0) d_new = 0.0;
        }
        // The decay is per cell; store it at every quadrature point (the
        // value is uniform across the cell).
        for (int p = 0; p < num_pts_; ++p) death_decay_(cell, p) = d_new;
        bool const now_fully_dead = d_new <= 0.0;
        dead_(cell, 0)            = now_fully_dead ? 1.0 : 0.0;
        // The step a cell's fade reaches 0, skip it from assembly immediately
        // (the instant-death live write) instead of waiting for the next
        // step's scatter snapshot. Otherwise it is assembled this step at
        // ~zero stiffness and free-falls one step (~0.5 g dt^2) before the
        // next-step Dirichlet pin catches it. Now its row goes exactly zero
        // this step and the orphan fix pins it here -> no one-step jump. This
        // fires once per cell (decay is monotone to 0), so it does not thrash
        // the active set the way an early/eager skip of still-decaying cells
        // would.
        if (now_fully_dead && has_failed_old_ && (*death_status_vec_)[cell] == 0.0) {
          (*death_status_vec_)[cell] = 1.0;
        }
      } else if (has_failed_old_) {
        // Instant removal (original behavior): mark the cell dead in the
        // shared scatter signal so it is skipped for the rest of this fill.
        if (marked && (*death_status_vec_)[cell] == 0.0) {
          (*death_status_vec_)[cell] = 1.0;
          dead_(cell, 0)             = 1.0;
        }
      }
    }
  }

  // Finite deformation: update the plastic deformation gradient from the
  // returned Kirchhoff stress (elastic log strain = compliance : tau),
  // and convert the stored stress to Cauchy.
  if (finite_deformation_) {
    Tensor const eps_e_new  = minitensor::dotdot(compliance, sigmaVal);
    Tensor const be_new     = exp_sym(ScalarT(2.0) * eps_e_new);
    Tensor const Finv       = minitensor::inverse(Fval);
    Tensor const Cpinv_new  = minitensor::dot(Finv, minitensor::dot(be_new, minitensor::transpose(Finv)));
    // Fp is taken as the unique symmetric positive-definite root; the
    // rotational part of Fp is irrelevant for an isotropic model.
    Tensor const Fp_new = sqrt_sym(minitensor::inverse(Cpinv_new));

    for (int i = 0; i < num_dims_; ++i)
      for (int j = 0; j < num_dims_; ++j)
        Fp_(cell, pt, i, j) = Fp_new(i, j);

    sigmaVal = (1.0 / Jdet) * sigmaVal;
  }

  // Store results. In gradual mode the stored stress -- the cell's residual
  // force and, since sigmaVal carries the AD seeds, its consistent tangent
  // -- is scaled by the start-of-step decay factor (constant over the step),
  // so a failing cell sheds its load smoothly over Death Steps rather than
  // in a single iterate. The internal state (Fp, backstress, kappa) is
  // computed and stored UNSCALED, so the cell keeps a valid material state
  // right up until it is fully dead.
  ScalarT const decay = gradual_death_ ? ScalarT(death_decay_old_(cell, pt)) : ScalarT(1.0);
  for (int i = 0; i < num_dims_; ++i) {
    for (int j = 0; j < num_dims_; ++j) {
      stress_(cell, pt, i, j)     = decay * sigmaVal(i, j);
      backStress_(cell, pt, i, j) = alphaVal(i, j);
    }
  }

  capParameter_(cell, pt)     = kappaVal;
  eqps_(cell, pt)             = eqps_old_(cell, pt) + deqps;
  volPlasticStrain_(cell, pt) = volPlasticStrain_old_(cell, pt) + devolps;

  // Damage driver and coherence: onset on the end-of-step state (back
  // stress exhausted, shear branch), no healing. The onset test needs
  // only the sign of I1 - kappa, which the Kirchhoff/Cauchy factor J does
  // not change, so the integrator's stress space is used as is.
  {
    ScalarT const s_new = softening_.advance(damage_strain_old_(cell, pt), deqps,
                                             sigma_integ, alphaVal, kappaVal, P1.N);
    ScalarT omega_new = softening_.coherence(s_new);
    if (omega_new > omega_old) omega_new = omega_old;
    damage_strain_(cell, pt) = s_new;
    coherence_(cell, pt)     = omega_new;
  }
}

}  // namespace LCM
