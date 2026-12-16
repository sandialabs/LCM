// Albany 3.0: Copyright 2016 National Technology & Engineering Solutions of
// Sandia, LLC (NTESS). This Software is released under the BSD license detailed
// in the file license.txt in the top-level Albany directory.

#if !defined(LCM_Permafrost_hpp)
#define LCM_Permafrost_hpp

#include <MiniTensor.h>

#include "KernelConstitutiveModel.hpp"

#include "CapSoftening.hpp"

namespace LCM {

template <typename EvalT, typename Traits>
struct PermafrostKernel : public ParallelKernel<EvalT, Traits>
{
  ///
  /// Constructor
  ///
  PermafrostKernel(ConstitutiveModel<EvalT, Traits>& model, Teuchos::ParameterList* p, Teuchos::RCP<Albany::Layouts> const& dl);

  ///
  /// No copy constructor
  ///
  PermafrostKernel(PermafrostKernel const&) = delete;

  ///
  /// No copy assignment
  ///
  PermafrostKernel&
  operator=(PermafrostKernel const&) = delete;

  using ScalarT          = typename EvalT::ScalarT;
  using ScalarField      = PHX::MDField<ScalarT>;
  using ConstScalarField = PHX::MDField<ScalarT const>;
  using BaseKernel       = ParallelKernel<EvalT, Traits>;
  using Workset          = typename BaseKernel::Workset;

  using BaseKernel::stateName;
  using BaseKernel::num_dims_;
  using BaseKernel::num_pts_;

  using BaseKernel::addStateVariable;
  using BaseKernel::setDependentField;
  using BaseKernel::setEvaluatedField;

  using BaseKernel::expansion_coeff_;
  using BaseKernel::have_temperature_;
  using BaseKernel::ref_temperature_;

  using BaseKernel::nox_status_test_;

  // Dependent MDFields
  ConstScalarField strain_;
  ConstScalarField def_grad_;
  ConstScalarField J_;
  ConstScalarField ice_saturation_;
  ConstScalarField temperature_;
  ConstScalarField ace_undercooling_;

  ConstScalarField displacement_;

  // Evaluated MDFields
  ScalarField stress_;
  ScalarField Fp_;
  ScalarField ice_sat_state_;
  ScalarField undercooling_state_;
  ScalarField backStress_;
  ScalarField capParameter_;
  ScalarField eqps_;
  ScalarField volPlasticStrain_;
  // Strain softening (see CapSoftening.hpp): coherence and the damage
  // strain that drives it. Both always exist as states; with softening
  // off they stay at 1 and 0.
  ScalarField coherence_;
  ScalarField damage_strain_;

  // Failure indicators (each normalized so 1 means exhaustion of the
  // underlying mechanism) and the death bookkeeping fields.
  ScalarField tension_indicator_;
  ScalarField backstress_indicator_;
  ScalarField crush_indicator_;
  ScalarField eqps_indicator_;
  ScalarField angle_indicator_;
  ScalarField displacement_indicator_;
  ScalarField strain_indicator_;
  ScalarField tilt_angle_;

  // The ice volume fraction that drives the cohesion/bonding and
  // elasticity interpolation. Output-only diagnostic; the value used is
  // recomputed every fill from (S, kappa_old, porosity).
  ScalarField ice_volume_fraction_;
  // The bond variable b = phi_ice g(T) of the cohesive group; equal to
  // phi_ice when the temperature dependence is off. Output-only.
  ScalarField bond_variable_;
  ScalarField failed_;
  ScalarField dead_;

  // Gradual element death: a per-cell decay factor in [0, 1] (1 = intact,
  // 0 = fully dead) that fades to zero over "Death Steps" accepted steps
  // once the cell is marked (its failure_modes meet the death threshold).
  // The constitutive stress -- and hence the residual force and the
  // consistent tangent -- is scaled by the decay, so a failing cell sheds
  // its load smoothly instead of being removed in a single iterate, which
  // is what lets the implicit solver step through a death event. cell_death
  // is set only when the decay reaches 0 (fully dead), so every downstream
  // consumer (scatter skip, calving, dead-DOF rate zeroing) acts on the
  // fully-dead set. Enabled only when Death Steps > 1; at the default 1 the
  // model keeps the original instant-removal path bit-for-bit.
  ScalarField     death_decay_;
  Albany::MDArray death_decay_old_;

  // Old state arrays
  Albany::MDArray stress_old_;
  Albany::MDArray strain_old_;
  Albany::MDArray def_grad_old_;
  Albany::MDArray Fp_old_;
  Albany::MDArray backStress_old_;
  Albany::MDArray capParameter_old_;
  Albany::MDArray eqps_old_;
  Albany::MDArray volPlasticStrain_old_;
  Albany::MDArray ice_sat_state_old_;
  Albany::MDArray undercooling_state_old_;
  Albany::MDArray coherence_old_;
  Albany::MDArray damage_strain_old_;

  // Per-(cell, pt) failure-mode bitmask, carried as an STK-backed element
  // state so it follows each cell correctly when the discretization
  // rebuilds its worksets (erosion re-buckets the mesh). Bits encode:
  //   0x01 = tension (stress at the shear-surface apex, Ff - N -> 0)
  //   0x02 = backstress saturation (sqrt(J2(alpha)) -> N, G^alpha = 0)
  //   0x04 = crush exhaustion (|eps_v^p(kappa)| -> W, cap lock)
  //   0x08 = tilt angle
  //   0x10 = displacement norm
  //   0x20 = equivalent plastic strain limit
  //   0x40 = total distortion (isochoric stretch norm, elastic-inclusive)
  // Once a bit is set at (cell, pt) it stays set. failure_modes_old_ holds
  // the value converged at the previous step; failure_modes_ is this
  // fill's updated value (old | newly tripped bits), saved back to the
  // state. The mask is the source of truth for failure_state and the
  // cell-death predicate.
  Albany::MDArray failure_modes_old_;
  ScalarField     failure_modes_;

  // Live death-status signal shared with the assembly (scatter skips dead
  // cells); populated by the ACE solver from the converged cell_death
  // state, written here when a cell dies mid-fill.
  Teuchos::RCP<std::vector<double>> death_status_vec_;
  bool                              has_failed_old_{false};
  // True only in the post-convergence state pass; permits declaring new deaths.
  bool                              allow_death_propagation_{false};

  // Finite-deformation (exponential/logarithmic map) kinematics flag
  bool finite_deformation_;

  // End-member material parameters. The frozen set carries the
  // ice-bonding-dependent quantities; the thawed set additionally
  // carries the sediment-skeleton (friction/shape) quantities shared by
  // both ends. See the parameter map in
  // doc/developers-guide/cap-plasticity.tex, Section "The Permafrost
  // Model".
  struct EndMember
  {
    RealType K;       // bulk modulus
    RealType G;       // shear modulus
    RealType A;       // shear strength asymptote
    RealType C;       // strength deficit at zero pressure
    RealType N;       // yield offset below the failure envelope
    RealType kappa0;  // initial cap branch point
    RealType W;       // maximum compactive volumetric plastic strain
    RealType D1;      // crush-curve shape (linear)
    RealType calpha;  // kinematic hardening rate
  };

  EndMember frozen_;
  EndMember thawed_;

  // Sediment-skeleton (saturation-independent) parameters, read from the
  // thawed sublist.
  RealType D_;
  RealType theta_;
  RealType L_;
  RealType phi_;
  RealType R_;
  RealType Q_;
  RealType psi_;
  RealType D2_;

  // Numerical guard: cap on the effective Poisson ratio (the thawed
  // saturated limit nu -> 0.5 volumetrically locks low-order elements).
  RealType nu_max_;

  // Ice-saturation source: ACE field, time table, or constant.
  bool                     have_ice_field_;
  Teuchos::Array<RealType> ice_sat_times_;
  Teuchos::Array<RealType> ice_sat_values_;
  RealType                 ice_sat_constant_;

  // Temperature dependence of the cohesive group and the moduli (see the
  // file banner of Permafrost_Def.hpp). The variable is the undercooling
  // dT = T_f - T below the temperature of first ice T_f; the factors are
  // g = (<dT> / dT_ref)^m on A, C, N, c^alpha and g_E = (<dT> /
  // dT_ref)^m_E on the frozen moduli. Off by default; when on, dT_ref, m
  // and m_E are required. The undercooling source is the ACE field, the
  // Temperature field with a deck freezing temperature, a time table, or
  // a constant, in that order of precedence.
  bool                     temperature_dependence_{false};
  RealType                 reference_undercooling_{0.0};
  RealType                 temperature_exponent_{0.0};
  RealType                 modulus_temperature_exponent_{0.0};
  bool                     have_undercooling_field_{false};
  bool                     undercooling_from_temperature_{false};
  RealType                 freezing_temperature_{0.0};
  Teuchos::Array<RealType> undercooling_times_;
  Teuchos::Array<RealType> undercooling_values_;
  RealType                 undercooling_constant_{0.0};

  // ACE environment: depth profiles of porosity (overrides the
  // crushable volume W) and peat (raises the eqps limit), sea level
  // against time, and the ocean-exposure weakening factors applied to
  // submerged cells of the erodible sets.
  std::vector<RealType> z_above_mean_sea_level_;
  std::vector<RealType> porosity_from_file_;
  std::vector<RealType> peat_from_file_;
  std::vector<RealType> sea_level_;
  std::vector<RealType> time_;
  RealType              bulk_porosity_{0.0};  // constant fallback; 0 = no W override

  // Porosity at which the Frozen/Thawed end members were calibrated. It
  // normalizes the ice volume fraction phi_ice = S n / n_ref that drives the
  // cohesion/bonding and elasticity interpolation, so that phi_ice = S
  // recovers the pre-2026-08 saturation map exactly when the local
  // porosity equals the calibration porosity and nothing has crushed.
  // Required input ("Reference Porosity"): there is no defensible default,
  // and a silent one would decouple the map from the calibration without
  // any diagnostic.
  RealType              reference_porosity_{0.0};
  RealType              cohesion_weakening_{1.0};
  RealType              stiffness_weakening_{1.0};
  RealType              eqps_limit_weakening_{1.0};
  bool                  have_height_{false};

  // Per-cell flag for "*-erodible" side-set membership (ocean exposure).
  Teuchos::ArrayRCP<std::uint8_t> cell_is_erodible_;

  RealType substep_tolerance_;
  int      max_substeps_;

  // Cohesion softening by ice-bond breakage; off unless the deck enables
  // it. Applied on top of the ice-volume-fraction map: thaw removes ice,
  // shear breaks ice bonds, both reduce the same cohesive group.
  CapSoftening<ScalarT> softening_;

  // Failure criteria. Each indicator reaches 1 at exhaustion of its
  // mechanism; a criterion is enabled by a positive threshold (or limit)
  // and disabled at the default 0. The backstress and crush indicators
  // approach 1 only asymptotically, so their thresholds must be < 1; the
  // tension indicator must trip strictly below 1 because the yield
  // function has a spurious branch beyond the apex (see the developers
  // guide).
  RealType tension_indicator_threshold_{0.0};
  RealType backstress_indicator_threshold_{0.0};
  RealType crush_indicator_threshold_{0.0};
  RealType maximum_eqps_{0.0};
  RealType critical_angle_{0.0};
  RealType maximum_displacement_{0.0};
  // Limit on the total (elastic-inclusive) distortion, the norm of the
  // isochoric right Cauchy-Green tensor over sqrt(3): 1 at rest, so the
  // limit must be > 1. This is the port of J2Erosion's ACE Strain Limit
  // and the criterion that catches the elastic collapse of thawed
  // material, whose stress (and hence eqps) stays small as the stiffness
  // drops with the ice bonding.
  RealType maximum_distortion_{0.0};
  bool     disable_erosion_{false};

  // Number of integration points whose failure_modes mask must be
  // non-zero before the cell is declared dead. 0 means "all"
  // (= num_pts_); other values are clamped into [1, num_pts_].
  int num_failed_pts_for_death_{0};

  // Number of accepted steps over which a marked cell's stiffness fades to
  // zero ("Death Steps"). 1 (the default) = instant removal = the original
  // behavior; > 1 enables the gradual decay above.
  int  death_steps_{1};
  bool gradual_death_{false};

  RealType current_time_{0.0};

  void
  init(Workset& workset, FieldMap<ScalarT const>& dep_fields, FieldMap<ScalarT>& eval_fields);

  KOKKOS_INLINE_FUNCTION
  void
  operator()(int cell, int pt) const;
};

template <typename EvalT, typename Traits>
class Permafrost : public LCM::KernelConstitutiveModel<EvalT, Traits, PermafrostKernel<EvalT, Traits>>
{
 public:
  Permafrost(Teuchos::ParameterList* p, const Teuchos::RCP<Albany::Layouts>& dl);
};

}  // namespace LCM

#endif  // LCM_Permafrost_hpp
