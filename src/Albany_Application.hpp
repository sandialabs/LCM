// Albany 3.0: Copyright 2016 National Technology & Engineering Solutions of
// Sandia, LLC (NTESS). This Software is released under the BSD license detailed
// in the file license.txt in the top-level Albany directory.

#ifndef ALBANY_APPLICATION_HPP
#define ALBANY_APPLICATION_HPP

#include <set>

#include "AAdapt_AdaptiveSolutionManager.hpp"
#include "Albany_AbstractDiscretization.hpp"
#include "Albany_AbstractProblem.hpp"
#include "Albany_AbstractResponseFunction.hpp"
#include "Albany_DiscretizationFactory.hpp"
#include "Albany_StateManager.hpp"
#include "Albany_config.h"
#include "PHAL_AlbanyTraits.hpp"
#include "PHAL_Setup.hpp"
#include "PHAL_Workset.hpp"
#include "Sacado_ParameterAccessor.hpp"
#include "Sacado_ParameterRegistration.hpp"
#include "Sacado_ScalarParameterLibrary.hpp"
#include "Sacado_ScalarParameterVector.hpp"
#include "Teuchos_ArrayRCP.hpp"
#include "Teuchos_ParameterList.hpp"
#include "Teuchos_RCP.hpp"
#include "Teuchos_SerialDenseMatrix.hpp"
#include "Teuchos_TimeMonitor.hpp"
#include "Teuchos_VerboseObject.hpp"

// Forward declarations.
namespace AAdapt {
namespace rc {
class Manager;
}
}  // namespace AAdapt

namespace Albany {

class Application : public Sacado::ParameterAccessor<PHAL::AlbanyTraits::Residual, SPL_Traits>
{
 public:
  enum SolutionMethod
  {
    Steady,
    Transient,
    TransientTempus,
    Continuation,
    Eigensolve,
    Invalid
  };

  //! Constructor(s) and Destructor
  Application(
      const Teuchos::RCP<Teuchos_Comm const>&     comm,
      const Teuchos::RCP<Teuchos::ParameterList>& params,
      Teuchos::RCP<Thyra_Vector const> const&     initial_guess = Teuchos::null,
      bool const                                  schwarz       = false);

  //! Ctor for orchestrated shared-mesh construction: caller (e.g.
  //! ACE_ThermoMechanical) supplies a pre-built STKMeshStruct that is
  //! shared with other Applications, and sets deferPostCommit=true so
  //! that this ctor stops after createDiscretization (without running
  //! disc->updateMesh or finalSetUp). The orchestrator then calls
  //! sharedMesh->commitAndPopulate exactly once, followed by
  //! finalizePostCommit() on each Application.
  Application(
      const Teuchos::RCP<Teuchos_Comm const>&            comm,
      const Teuchos::RCP<Teuchos::ParameterList>&        params,
      const Teuchos::RCP<Albany::AbstractMeshStruct>&    sharedMesh,
      bool const                                         deferPostCommit,
      Teuchos::RCP<Thyra_Vector const> const&            initial_guess = Teuchos::null,
      bool const                                         schwarz       = false);

  Application(const Teuchos::RCP<Teuchos_Comm const>& comm);

  //! Run the post-commit portion of construction: disc->updateMesh() +
  //! finalSetUp. Called by the orchestrator after the shared mesh's
  //! commitAndPopulate has fired. No-op if the ordinary ctor was used.
  void
  finalizePostCommit(Teuchos::RCP<Thyra_Vector const> const& initial_guess = Teuchos::null);

  Application(const Application&) = delete;

  ~Application() = default;

  //! Prohibit copying/moving
  Application&
  operator=(const Application&) = delete;
  Application&
  operator=(Application&&) = delete;

  void
  initialSetUp(const Teuchos::RCP<Teuchos::ParameterList>& params);
  void
  createMeshSpecs();
  void
  createMeshSpecs(Teuchos::RCP<Albany::AbstractMeshStruct> mesh);
  void
  buildProblem();
  void
  createDiscretization();
  void
  eliminateConstrainedDOFs();
  void
  finalSetUp(const Teuchos::RCP<Teuchos::ParameterList>& params, Teuchos::RCP<Thyra_Vector const> const& initial_guess = Teuchos::null);

  //! Get underlying abstract discretization
  Teuchos::RCP<Albany::AbstractDiscretization>
  getDiscretization() const;

  //! Get problem object
  Teuchos::RCP<Albany::AbstractProblem>
  getProblem() const;

  //! Get communicator
  Teuchos::RCP<Teuchos_Comm const>
  getComm() const;

  //! Get Thyra DOF vector space
  Teuchos::RCP<Thyra_VectorSpace const>
  getVectorSpace() const;

  //! Get the full (pre-elimination) owned vector space. When DBC DOF
  //! elimination is inactive, this equals getVectorSpace().
  Teuchos::RCP<Thyra_VectorSpace const>
  getFullVectorSpace() const;

  //! Expand a reduced owned x to the full owned space with constrained-DOF
  //! values injected at `time`. Returns `x` unchanged when elimination is
  //! inactive. Callers outside Application (e.g. response functions whose
  //! culling targets include constrained GIDs) use this to see the full
  //! solution.
  Teuchos::RCP<Thyra_Vector const>
  expandToFullSolution(Teuchos::RCP<Thyra_Vector const> const& x, double time);

  //! Create Jacobian operator
  Teuchos::RCP<Thyra_LinearOp>
  createJacobianOp() const;

  //! Get Preconditioner Operator
  Teuchos::RCP<Thyra_LinearOp>
  getPreconditioner();

  bool
  observeResponses() const
  {
    return observe_responses;
  }

  int
  observeResponsesFreq() const
  {
    return response_observ_freq;
  }

  Teuchos::Array<unsigned int>
  getMarkersForRelativeResponses() const
  {
    return relative_responses;
  }

  Teuchos::RCP<AAdapt::AdaptiveSolutionManager>
  getAdaptSolMgr()
  {
    return solMgr;
  }

  Teuchos::RCP<AAdapt::AdaptiveSolutionManager const>
  getAdaptSolMgr() const
  {
    return solMgr;
  }

  //! Get parameter library
  Teuchos::RCP<ParamLib>
  getParamLib() const;

  //! Get distributed parameter library
  Teuchos::RCP<DistributedParameterLibrary>
  getDistributedParameterLibrary() const;

  //! Get solution method
  SolutionMethod
  getSolutionMethod() const
  {
    return solMethod;
  }

  //! Get number of responses
  int
  getNumResponses() const;

  int
  getNumEquations() const
  {
    return neq;
  }
  int
  getSpatialDimension() const
  {
    return spatial_dimension;
  }
  int
  getTangentDerivDimension() const
  {
    return tangent_deriv_dim;
  }

  Teuchos::RCP<Albany::AbstractDiscretization>
  getDisc() const
  {
    return disc;
  }

  //! Get response function
  Teuchos::RCP<AbstractResponseFunction>
  getResponse(int i) const;

  //! Return whether problem wants to use its own preconditioner
  bool
  suppliesPreconditioner() const;

  //! suppress_constrained_rates: evaluate with zero (not BC-rate) values in
  //! the overlap x_dot's constrained slots. Set by the model evaluator for
  //! the explicit-stepper adapter's fills, which request R(x, xdot = 0) for
  //! the lumped-mass update -- injected BC rates there add a
  //! consistent-mass boundary term the lumped diagonal already absorbed
  //! (a spurious source/sink violating the maximum principle).
  void
  computeGlobalResidual(
      double const                            current_time,
      Teuchos::RCP<Thyra_Vector const> const& x,
      Teuchos::RCP<Thyra_Vector const> const& x_dot,
      Teuchos::RCP<Thyra_Vector const> const& x_dotdot,
      const Teuchos::Array<ParamVec>&         p,
      Teuchos::RCP<Thyra_Vector> const&       f,
      double const                            dt = 0.0,
      bool const                              suppress_constrained_rates = false);

 private:
  void
  computeGlobalResidualImpl(
      double const                           current_time,
      Teuchos::RCP<Thyra_Vector const> const x,
      Teuchos::RCP<Thyra_Vector const> const x_dot,
      Teuchos::RCP<Thyra_Vector const> const x_dotdot,
      const Teuchos::Array<ParamVec>&        p,
      Teuchos::RCP<Thyra_Vector> const&      f,
      double const                           dt = 0.0,
      bool const                             suppress_constrained_rates = false);

 public:
  //! Compute global Jacobian
  /*!
   * Set xdot to NULL for steady-state problems
   */
  void
  computeGlobalJacobian(
      double const                            alpha,
      double const                            beta,
      double const                            omega,
      double const                            current_time,
      Teuchos::RCP<Thyra_Vector const> const& x,
      Teuchos::RCP<Thyra_Vector const> const& xdot,
      Teuchos::RCP<Thyra_Vector const> const& xdotdot,
      const Teuchos::Array<ParamVec>&         p,
      Teuchos::RCP<Thyra_Vector> const&       f,
      const Teuchos::RCP<Thyra_LinearOp>&     jac,
      double const                            dt = 0.0);

  void
  fixOrphanNodesForElementDeath(Teuchos::RCP<Thyra_LinearOp> jac);

  //! Zero the residual at every fully-dead (eroded/calved) node DOF -- the
  //! residual companion to the Jacobian row pin in
  //! fixOrphanNodesForElementDeath. Together they impose a true hold-in-place
  //! Dirichlet condition on dead DOFs (J row = identity, r = 0 -> du = 0), so
  //! a disconnected calved block stays put instead of free-falling under
  //! gravity. Keyed off the connectivity-dead set (getDeadNodeDOFGids), not a
  //! diagonal tolerance, so gradual-death decaying-but-alive cells are not
  //! caught. f is the owned residual.
  void
  zeroResidualAtDeadNodes(Teuchos::RCP<Thyra_Vector> const& f) const;

  //! Phase 1 of the activePart-based element-death port: at step
  //! boundaries, remove cells flagged dead in death_status_vecs_ from
  //! STK's activePart and rebuild worksets so they no longer appear in
  //! assembly. Returns true if any cells were removed (caller can use
  //! this to drive preconditioner reset later).
  bool
  applyDeathToActivePart();

  //! Death-pass gating for the coupled ACE driver. The TrapezoidRule mechanical
  //! solver fires the solution observer TWICE per evalModel -- once on the
  //! initial condition BEFORE the Newton solve (on stale step-start state, mid-
  //! evalModel, before the driver has rebuilt maps) and once on the completed
  //! step. Element death must be decided/advanced (and the clone-death surgery
  //! run) only on the completed-step firing. The driver sets this to the number
  //! of leading observer firings to skip (1 for the single-substep TrapezoidRule)
  //! before every mechanical solve, including each outer-death-iteration re-solve.
  //! evaluateStateFieldManager enables death propagation only when it is 0; the
  //! observer decrements it (instead of running the death pass) on a skipped
  //! firing. Left at 0 on non-ACE paths, which then behave exactly as before
  //! (death evaluated on every firing).
  void setDeathPassCountdown(int n) { death_pass_countdown_ = n; }
  bool deathPassActive() const { return death_pass_countdown_ == 0; }
  void consumeSkippedDeathPass()
  {
    if (death_pass_countdown_ > 0) --death_pass_countdown_;
  }
  int death_pass_countdown_{0};

  //! Outer death iteration (ACE driver). When defer_death_surgery_ is true,
  //! applyDeathToActivePart THROTTLES which cells BEGIN fading this iteration --
  //! it commits the K globally-most-failed newly-started cells and un-starts the
  //! rest (resets their decay and failure state) -- and returns WITHOUT the
  //! clone-death surgery, so the driver can re-solve equilibrium on the unchanged
  //! map. committed_deaths_this_step_ holds the gids already committed (fading)
  //! this step so they are not re-throttled on the next re-solve; a committed
  //! cell latches and keeps fading to completion. n_started_last_pass_ is how
  //! many NEW cells the last defer-mode call committed (0 => the outer loop
  //! started nothing new, a convergence signal). When the loop converges the
  //! driver clears the flag and calls applyDeathToActivePart once (defer off) to
  //! run the deferred surgery on the whole fully-faded committed set.
  void setDeferDeathSurgery(bool b) { defer_death_surgery_ = b; }
  void clearCommittedDeaths()
  {
    committed_deaths_this_step_.clear();
    n_started_last_pass_ = 0;
  }
  int  nStartedLastPass() const { return n_started_last_pass_; }
  bool defer_death_surgery_{false};
  std::set<GO> committed_deaths_this_step_;
  int          n_started_last_pass_{0};

  // Element death status per workset, set by the ACE solver.
  // death_status_vecs_[ws] is a vector of per-cell death indicators.
  std::vector<Teuchos::RCP<std::vector<double>>> death_status_vecs_;

  // Global DOF ids of fully-dead nodes (all incident cells dead), captured by
  // the ACE solver at the START of each mechanical step -- the SAME instant
  // death_status_vecs_ is snapshotted. zeroResidualAtDeadNodes /
  // fixOrphanNodesForElementDeath impose the hold-in-place Dirichlet on these.
  // The frozen step-start set is now consistent with the scatter skip by
  // construction: constitutive models declare new deaths only in the
  // post-convergence state pass (Workset::allow_death_propagation), so the
  // death set cannot change within a Newton solve -- the scatter-skip set and
  // this pinned set stay identical for the whole solve (between-solve
  // element death; GitHub #114). Empty in non-ACE runs (the exact-zero
  // orphan fix still runs).
  std::vector<GO> frozen_dead_dof_gids_;

  // Set true by applyDeathToActivePart when a clone-before-disconnect death
  // changes the shared mesh topology (new cloned nodes / cross-rank ownership
  // migration during modification_end). The driving solver consumes and clears
  // it to rebuild the discretization maps/graph and the solution manager's
  // CombineAndScatter structures at a clean between-step point -- the bare
  // rebuildWorksets() that runs inside the observer refreshes worksets only and
  // leaves the parallel partition stale (see ACEThermoMechanical loop).
  bool topology_changed_{false};

  // Set true once applyDeathToActivePart has created the mesh's full side
  // closure (stk::mesh::create_all_sides). Meshes read from Exodus carry
  // face entities only where the input side sets declared them; the
  // clone-before-disconnect death surgery operates on face entities, so the
  // interior faces must exist before the first kill or the dead/live
  // interface is never disconnected and the "-erodible" side sets never
  // grow onto the newly exposed surface (GitHub issue #114).
  bool interior_faces_created_{false};

  bool
  topologyChanged() const
  {
    return topology_changed_;
  }

  void
  clearTopologyChanged()
  {
    topology_changed_ = false;
  }

 private:
  void
  computeGlobalJacobianImpl(
      double const                            alpha,
      double const                            beta,
      double const                            omega,
      double const                            current_time,
      Teuchos::RCP<Thyra_Vector const> const& x,
      Teuchos::RCP<Thyra_Vector const> const& xdot,
      Teuchos::RCP<Thyra_Vector const> const& xdotdot,
      const Teuchos::Array<ParamVec>&         p,
      Teuchos::RCP<Thyra_Vector> const&       f,
      const Teuchos::RCP<Thyra_LinearOp>&     jac,
      double const                            dt = 0.0);

 public:
  //! Evaluate response functions
  /*!
   * Set xdot to NULL for steady-state problems
   */
  void
  evaluateResponse(
      int                                     response_index,
      double const                            current_time,
      Teuchos::RCP<Thyra_Vector const> const& x,
      Teuchos::RCP<Thyra_Vector const> const& xdot,
      Teuchos::RCP<Thyra_Vector const> const& xdotdot,
      const Teuchos::Array<ParamVec>&         p,
      Teuchos::RCP<Thyra_Vector> const&       g);

  //! Provide access to shapeParameters -- no AD
  PHAL::AlbanyTraits::Residual::ScalarT&
  getValue(std::string const& n);

  //! Class to manage state variables (a.k.a. history)
  StateManager&
  getStateMgr()
  {
    return stateMgr;
  }

  //! Quasi-static fill: when set, the residual/Jacobian fills drop the
  //! transient (rate/inertia) terms even though xdot/xdotdot are provided,
  //! turning the solve into a sequence of static equilibria. Used by the ACE
  //! thermo-mechanical solver to apply loads quasi-statically during the
  //! t < 0 preload phase. Off by default; no effect on any other solver.
  void
  setSuppressDynamics(bool const b)
  {
    suppress_dynamics_ = b;
  }

  //! Added to workset.current_time in the residual/Jacobian fills. The Piro
  //! Trapezoid mechanical solver runs a local [0, dt] window per coupling
  //! step, so without this the fill would see ~0 instead of the physical
  //! time. The ACE thermo-mechanical solver sets this to the coupling-step
  //! time so time-dependent loads (e.g. an Expression body force ramped in
  //! t) see physical time, consistent with the Tempus path and the thermal
  //! subdomain. Zero by default -- no effect on any other solver.
  void
  setTimeShift(double const s)
  {
    time_shift_ = s;
  }

  //! Evaluate state field manager
  void
  evaluateStateFieldManager(double const current_time, Thyra_Vector const& x, Teuchos::Ptr<Thyra_Vector const> xdot, Teuchos::Ptr<Thyra_Vector const> xdotdot);

  void
  evaluateStateFieldManager(double const current_time, const Thyra_MultiVector& x);

  //! Access to number of worksets - needed for working with StateManager
  int
  getNumWorksets()
  {
    return disc->getWsElNodeEqID().size();
  }

  //! Const access to problem parameter list
  Teuchos::RCP<Teuchos::ParameterList const>
  getProblemPL() const
  {
    return problemParams;
  }

  //! Access to problem parameter list
  Teuchos::RCP<Teuchos::ParameterList>
  getProblemPL()
  {
    return problemParams;
  }

  //! Const access to app parameter list
  Teuchos::RCP<Teuchos::ParameterList const>
  getAppPL() const
  {
    return params_;
  }

  //! Access to app parameter list
  Teuchos::RCP<Teuchos::ParameterList>
  getAppPL()
  {
    return params_;
  }

  bool is_adjoint{false};

 private:
  //! Utility function to set up ShapeParameters through Sacado
  void
  registerShapeParameters();

  void
  defineTimers();

 public:
  //! Routine to get workset (bucket) size info needed by all Evaluation types
  template <typename EvalT>
  void
  loadWorksetBucketInfo(PHAL::Workset& workset, int const& ws, std::string const& evalName);

  void
  loadBasicWorksetInfo(PHAL::Workset& workset, double current_time);

  void
  loadWorksetJacobianInfo(PHAL::Workset& workset, double const alpha, double const beta, double const omega);

  Teuchos::ArrayRCP<Teuchos::RCP<Albany::MeshSpecsStruct>>
  getEnrichedMeshSpecs() const
  {
    return meshSpecs;
  }

  //! Routine to load common sideset info into workset
  void
  loadWorksetSidesetInfo(PHAL::Workset& workset, int const ws);

  //! Routines for setting a scaling to be applied to the Jacobian/resdiual
  void
  setScale(Teuchos::RCP<const Thyra_LinearOp> jac = Teuchos::null);

  void
  setupBasicWorksetInfo(
      PHAL::Workset&                          workset,
      double                                  current_time,
      Teuchos::RCP<Thyra_Vector const> const& x,
      Teuchos::RCP<Thyra_Vector const> const& xdot,
      Teuchos::RCP<Thyra_Vector const> const& xdotdot,
      const Teuchos::Array<ParamVec>&         p);

 private:
  template <typename EvalT>
  void
  postRegSetup();

  template <typename EvalT>
  void
  postRegSetupDImpl();

  template <typename EvalT>
  void
  writePhalanxGraph(Teuchos::RCP<PHX::FieldManager<PHAL::AlbanyTraits>> fm, std::string const& evalName, int const& phxGraphVisDetail);

 public:
  double
  fixTime(double const current_time) const
  {
    bool const   has_time       = paramLib->isParameter("Time") == true;
    bool const   is_schwarz     = getSchwarzAlternating();
    bool const   is_transient   = solMethod == TransientTempus || solMethod == Transient;
    bool const   use_time_param = has_time == true && is_schwarz == false && is_transient == false;
    double const this_time      = use_time_param == true ? paramLib->getRealValue<PHAL::AlbanyTraits::Residual>("Time") : current_time;
    return this_time;
  }

  void
  setScaling(const Teuchos::RCP<Teuchos::ParameterList>& params);

  // Needed for coupled Schwarz

  void
  setApplications(Teuchos::ArrayRCP<Teuchos::RCP<Albany::Application>> ca)
  {
    apps_ = ca;
  }

  Teuchos::ArrayRCP<Teuchos::RCP<Albany::Application>>
  getApplications() const
  {
    return apps_;
  }

  void
  setAppIndex(int const i)
  {
    app_index_ = i;
  }

  int
  getAppIndex() const
  {
    return app_index_;
  }

  void
  setAppNameIndexMap(Teuchos::RCP<std::map<std::string, int>>& anim)
  {
    app_name_index_map_ = anim;
  }

  Teuchos::RCP<std::map<std::string, int>>
  getAppNameIndexMap() const
  {
    return app_name_index_map_;
  }

  void
  setCoupledAppBlockNodeset(std::string const& app_name, std::string const& block_name, std::string const& nodeset_name);

  std::string
  getCoupledBlockName(int const app_index) const
  {
    auto it = coupled_app_index_block_nodeset_names_map_.find(app_index);
    assert(it != coupled_app_index_block_nodeset_names_map_.end());
    return it->second.first;
  }

  std::string
  getNodesetName(int const app_index) const
  {
    auto it = coupled_app_index_block_nodeset_names_map_.find(app_index);
    assert(it != coupled_app_index_block_nodeset_names_map_.end());
    return it->second.second;
  }

  bool
  isCoupled(int const app_index) const
  {
    return coupled_app_index_block_nodeset_names_map_.find(app_index) != coupled_app_index_block_nodeset_names_map_.end();
  }

  // Few coupled applications, so do this by brute force.
  std::string
  getAppName(int app_index = -1) const
  {
    if (app_index == -1) app_index = this->getAppIndex();

    std::string name;

    auto it = app_name_index_map_->begin();

    for (; it != app_name_index_map_->end(); ++it) {
      if (app_index == it->second) {
        name = it->first;
        break;
      }
    }

    assert(it != app_name_index_map_->end());

    return name;
  }

  Teuchos::RCP<Thyra_Vector const> const&
  getX() const
  {
    return x_;
  }

  Teuchos::RCP<Thyra_Vector const> const&
  getXdot() const
  {
    return xdot_;
  }

  Teuchos::RCP<Thyra_Vector const> const&
  getXdotdot() const
  {
    return xdotdot_;
  }

  void
  setX(Teuchos::RCP<Thyra_Vector const> const& x)
  {
    x_ = x;
  }

  void
  setXdot(Teuchos::RCP<Thyra_Vector const> const& xdot)
  {
    xdot_ = xdot;
  }

  void
  setXdotdot(Teuchos::RCP<Thyra_Vector const> const& xdotdot)
  {
    xdotdot_ = xdotdot;
  }

  void
  setSchwarzAlternating(bool const isa)
  {
    is_schwarz_alternating_ = isa;
  }

  bool
  getSchwarzAlternating() const
  {
    return is_schwarz_alternating_;
  }

  Teuchos::RCP<AAdapt::AdaptiveSolutionManager>
  getSolutionManager() const
  {
    return solMgr;
  }

 private:
  Teuchos::ArrayRCP<Teuchos::RCP<Albany::Application>> apps_;

  int app_index_{-1};

  Teuchos::RCP<std::map<std::string, int>> app_name_index_map_{Teuchos::null};

  std::map<int, std::pair<std::string, std::string>> coupled_app_index_block_nodeset_names_map_;

  Teuchos::RCP<Thyra_Vector const> x_{Teuchos::null};
  Teuchos::RCP<Thyra_Vector const> xdot_{Teuchos::null};
  Teuchos::RCP<Thyra_Vector const> xdotdot_{Teuchos::null};

  bool is_schwarz_alternating_{false};

 public:
  //! Get Phalanx postRegistration data
  Teuchos::RCP<PHAL::Setup>
  getPhxSetup()
  {
    return phxSetup;
  }

 protected:
  //! Descriptor for a single constrained DOF: knows how to compute its
  //! prescribed value given the current time (and, for expressions, node coords).
  struct DBCDescriptor
  {
    enum class Kind { Constant, TimeArray, Expression, Schwarz, EquilibriumConcentration };
    Kind              kind           = Kind::Constant;
    LO                overlap_lid    = -1;
    LO                full_owned_lid = -1;  // LID in full (pre-elimination) owned VS; -1 if this rank does not own this DOF
    // Constant
    double constant = 0.0;
    // TimeArray (piecewise-linear interpolation)
    std::vector<double> times;
    std::vector<double> values;
    // Expression (STK expreval string, node coordinates)
    std::string expr_str;
    double      x = 0, y = 0, z = 0;
    // Schwarz (value interpolated from coupled app; lazy-initialized on first inject)
    std::string schwarz_coupled_app_name;
    std::string schwarz_nodeset_id;
    int         schwarz_ns_node_idx         = -1;
    int         schwarz_eq                  = 0;
    bool        schwarz_initialized         = false;
    int         schwarz_coupled_app_idx     = -1;  // cached on init
    LO          schwarz_coupled_overlap_lid = -1;  // cached on init
    // Schwarz values refreshed each step from the coupled app via DTK
    // mesh-to-mesh transfer (Albany::computeSchwarzTransferDTK). Slot 0 is
    // displacement, slot 1 velocity, slot 2 acceleration; v and a stay at 0
    // for quasistatics where num_time_deriv < 1 / < 2.
    mutable double schwarz_cached_value        = 0.0;
    mutable double schwarz_cached_velocity     = 0.0;
    mutable double schwarz_cached_acceleration = 0.0;
    // EquilibriumConcentration: c_bc = applied * exp(pressure_factor * P_node),
    // where P_node is the pressure DOF value at the same node read from
    // the overlap solution. The descriptor stores the constants and the
    // overlap LID of the pressure DOF for this node.
    double eqconc_applied              = 0.0;
    double eqconc_pressure_factor      = 0.0;
    LO     eqconc_pressure_overlap_lid = -1;
    // Cached Cval = applied * exp(pressure_factor * P_node), updated by the
    // injection loop each residual fill from the current overlap pressure.
    // eval() returns this so the expand-to-full path used by response
    // functions sees a consistent value at this DOF (the inject loop is the
    // only place that can read the overlap pressure).
    mutable double eqconc_cached_value = 0.0;

    // Prescribed BC value at `time`.
    double
    eval(double time) const;

    // Prescribed time derivatives (ḃc, b̈c) at `time`. Per kind:
    //   Constant   → {0, 0}.
    //   TimeArray  → {segment slope, 0}; the second derivative is a delta at
    //                knots, treated as 0 in segment interiors.
    //   Expression → central FD over eval(t ± h) with h clipped to keep
    //                t - h >= 0; gives exact derivatives for polynomials up
    //                to degree 2 and high accuracy otherwise.
    //   Schwarz    → cached velocity/acceleration set by the DTK transfer in
    //                injectConstrainedDOFValues (cols 1 and 2 of the coupled
    //                overlap MV, transferred the same way as col 0).
    struct Derivs
    {
      double v;
      double a;
    };
    Derivs
    derivs_at(double time) const;
  };

  //! Aggregated DBC elimination state. One of four modes is in effect:
  //!
  //!   Disabled         — no DBCs to enforce. descriptors is empty,
  //!                      full_owned_vs is null. Nothing in
  //!                      injectConstrainedDOFValues / expandToFullSolution /
  //!                      the fill post-processing fires.
  //!
  //!   Reduced          — standard path. The disc's vector space has been
  //!                      shrunk to the free DOFs; full_owned_vs holds the
  //!                      pre-shrink space so expandToFullSolution can
  //!                      reconstitute it for output / response eval.
  //!                      descriptors carry overlap_lid + full_owned_lid.
  //!
  //!   FullyConstrained — every owned DOF is BC-prescribed; the reduced
  //!                      vector space would be 0-dimensional. The disc is
  //!                      left full-size and the residual fill is
  //!                      post-processed to make every constrained owned
  //!                      row read (u - u_bc) with a 1-on-diagonal Jacobian,
  //!                      so NOX converges in one Newton step.
  //!
  //!   DeferredAce      — ACE sub-app under shared-mesh commit deferral:
  //!                      the disc's overlap vector space isn't a concrete
  //!                      Thyra type yet, so the BC parse + LID resolve is
  //!                      stashed in pending_*_gid_desc_map and replayed
  //!                      from finalizePostCommit after disc->updateMesh.
  //!                      At that point we transition to either Reduced or
  //!                      FullyConstrained.
  struct DBCEliminationState
  {
    enum class Mode
    {
      Disabled,
      Reduced,
      FullyConstrained,
      DeferredAce,
    };

    Mode                                  mode = Mode::Disabled;
    std::vector<DBCDescriptor>            descriptors;

    //! Full (pre-elimination) owned vector space — set in Reduced mode so
    //! expandToFullSolution can lift the reduced x back to the original
    //! discretization-owned layout. Null in all other modes.
    Teuchos::RCP<Thyra_VectorSpace const> full_owned_vs;

    //! Unique (coupled_app_name, nodeset_id) pairs that Schwarz DBCs in
    //! this application's YAML couple to. Populated at BC parse time
    //! (every rank reads the same YAML, so the set is the same on every
    //! rank). Used in injectConstrainedDOFValues to drive
    //! Albany::computeSchwarzTransferDTK collectively across ranks: every
    //! rank iterates this set and participates in the DTK MapOperator
    //! setup/apply for every pair, even when no local descriptor lands
    //! there.
    std::vector<std::pair<std::string, std::string>> schwarz_couplings;

    //! Parse output stashed during DeferredAce; replayed from
    //! finalizePostCommit once the disc's overlap vector space is concrete.
    std::map<GO, DBCDescriptor>           pending_local_gid_desc_map;
    std::map<GO, DBCDescriptor>           pending_global_gid_desc_map;
  };
  DBCEliminationState dbc_state_;

  //! Last time at which a residual/Jacobian was computed; used as fallback in
  //! response evaluation when the model evaluator sees is_dynamic==false (e.g.
  //! Piro's post-integration response pass where x_dot is null).
  double last_transient_time_ = 0.0;

  //! Write the BC values (and, when the fill carries the corresponding
  //! time derivatives, the BC rates/accelerations) into the overlap
  //! solution's constrained slots. fill_has_xdot/xdotdot MUST reflect the
  //! current fill's actual arguments: an explicit right-hand-side
  //! evaluation (x_dot null) evaluates R(x, xdot = 0) and divides by the
  //! LUMPED mass, so injecting BC rates there adds a consistent-mass
  //! coupling term M_fc * xdot_bc that the lumped diagonal has already
  //! absorbed -- a spurious boundary heat source/sink that violates the
  //! maximum principle (the frozen-bluff MiniErosion regression).
  void
  injectConstrainedDOFValues(double time, bool fill_has_xdot = true, bool fill_has_xdotdot = true);

  bool is_schwarz_{false};

  //! Set by the shared-mesh ctor; tells finalizePostCommit which
  //! params to re-use for the deferred finalSetUp call.
  bool                                            deferred_post_commit_pending_{false};
  Teuchos::RCP<Teuchos::ParameterList>            deferred_params_;
  Teuchos::RCP<Albany::AbstractMeshStruct>        deferred_shared_mesh_;

  Teuchos::RCP<Teuchos_Comm const>                         comm{Teuchos::null};
  Teuchos::RCP<Teuchos::FancyOStream>                      out{Teuchos::null};
  Teuchos::RCP<Albany::AbstractDiscretization>             disc{Teuchos::null};
  Teuchos::RCP<Albany::DiscretizationFactory>              discFactory{Teuchos::null};
  Teuchos::ArrayRCP<Teuchos::RCP<Albany::MeshSpecsStruct>> meshSpecs{Teuchos::null};
  Teuchos::RCP<Albany::AbstractProblem>                    problem{Teuchos::null};
  Teuchos::RCP<Teuchos::ParameterList>                     problemParams{Teuchos::null};
  Teuchos::RCP<Teuchos::ParameterList>                     params_{Teuchos::null};
  Teuchos::RCP<ParamLib>                                   paramLib{Teuchos::null};
  Teuchos::RCP<DistributedParameterLibrary>                distParamLib{Teuchos::null};
  Teuchos::RCP<AAdapt::AdaptiveSolutionManager>            solMgr{Teuchos::null};

  // Reference configuration (update) manager
  Teuchos::RCP<AAdapt::rc::Manager> rc_mgr{Teuchos::null};

  // Response functions
  Teuchos::Array<Teuchos::RCP<Albany::AbstractResponseFunction>> responses;

  // Phalanx Field Manager for volumetric fills
  Teuchos::ArrayRCP<Teuchos::RCP<PHX::FieldManager<PHAL::AlbanyTraits>>> fm;

  // Phalanx Field Manager for Neumann Boundary Conditions
  Teuchos::ArrayRCP<Teuchos::RCP<PHX::FieldManager<PHAL::AlbanyTraits>>> nfm;

  // Phalanx Field Manager for states
  Teuchos::Array<Teuchos::RCP<PHX::FieldManager<PHAL::AlbanyTraits>>> sfm;

  // Reproducible assembly (Problem parameter "Reproducible Assembly", see
  // Albany_ExactSum.hpp): chunked copies of the overlapped and owned residual
  // and Jacobian, created on first use and recreated when their layouts change.
  bool                                         reproducible_assembly_{false};
  Teuchos::Array<Teuchos::RCP<Thyra_Vector>>   f_chunks_ov_;
  Teuchos::Array<Teuchos::RCP<Thyra_Vector>>   f_chunks_;
  Teuchos::Array<Teuchos::RCP<Thyra_LinearOp>> jac_chunks_ov_;
  Teuchos::Array<Teuchos::RCP<Thyra_LinearOp>> jac_chunks_;

  // Point the workset at zeroed chunks matching overlapped_f and
  // overlapped_jac (either may be null).
  void
  prepareExactSum(
      PHAL::Workset&                      workset,
      Teuchos::RCP<Thyra_Vector> const&   overlapped_f,
      Teuchos::RCP<Thyra_Vector> const&   f,
      Teuchos::RCP<Thyra_LinearOp> const& overlapped_jac,
      Teuchos::RCP<Thyra_LinearOp> const& jac);

  // Add the chunks across ranks and write the combined values into f and jac
  // (either may be null), replacing what the ordinary assembly put there.
  void
  finishExactSum(
      Teuchos::RCP<const CombineAndScatterManager> const& cas_manager,
      Teuchos::RCP<Thyra_Vector> const&                   f,
      Teuchos::RCP<Thyra_LinearOp> const&                 jac);

  // Data for Physics-Based Preconditioners
  bool                                 physicsBasedPreconditioner{false};
  Teuchos::RCP<Teuchos::ParameterList> precParams{Teuchos::null};
  std::string                          precType{""};

  //! Type of solution method
  SolutionMethod solMethod{Invalid};

  //! Integer specifying whether user wants to write Jacobian to MatrixMarket
  //! file
  // writeToMatrixMarketJac = 0: no writing to MatrixMarket (default)
  // writeToMatrixMarketJac =-1: write to MatrixMarket every time a Jacobian
  // arises writeToMatrixMarketJac = N: write N^th Jacobian to MatrixMarket
  // ...and similarly for writeToMatrixMarketRes (integer specifying whether
  // user wants to write residual to MatrixMarket file)
  int writeToMatrixMarketSol{0};
  int writeToMatrixMarketRes{0};
  int writeToMatrixMarketJac{0};
  //! Integer specifying whether user wants to write Jacobian and residual to
  //! Standard output (cout)
  int writeToCoutSol{0};
  int writeToCoutRes{0};
  int writeToCoutJac{0};

  // Quasi-static fill flag (see setSuppressDynamics). When true, residual and
  // Jacobian fills clear workset.transientTerms/accelerationTerms so the rate
  // and inertia terms drop out. Default false -- only the ACE thermo-mechanical
  // preload sets it.
  bool suppress_dynamics_{false};

  // Physical-time base added to the fill time (see setTimeShift). Default 0.
  double time_shift_{0.0};

  // Value to scale Jacobian/Residual by to possibly improve conditioning
  double scale{0.0};
  double scaleBCdofs{0.0};
  // Scaling types
  enum SCALETYPE
  {
    CONSTANT,
    DIAG,
    ABSROWSUM,
    INVALID
  };
  SCALETYPE scale_type{INVALID};

  //! Shape Optimization data
  bool                     shapeParamsHaveBeenReset{false};
  std::vector<RealType>    shapeParams;
  std::vector<std::string> shapeParamNames;

  unsigned int neq{0}, spatial_dimension{0}, tangent_deriv_dim{0};

  //! Phalanx postRegistration data
  Teuchos::RCP<PHAL::Setup> phxSetup{Teuchos::null};
  mutable int               phxGraphVisDetail{0};
  mutable int               stateGraphVisDetail{0};

  StateManager stateMgr;

  bool morphFromInit{false};
  bool ignore_residual_in_jacobian{false};

  // To prevent a singular mass matrix associated with Dirichlet
  //  conditions, optionally add a small perturbation to the diag

  void
  determinePiroSolver(const Teuchos::RCP<Teuchos::ParameterList>& topLevelParams);

  int derivatives_check_{0};
  int num_time_deriv{0};

  // The following are for Jacobian/residual scaling
  Teuchos::Array<Teuchos::Array<int>> offsets_;
  std::vector<std::string>            nodeSetIDs_;
  Teuchos::RCP<Thyra_Vector>          scaleVec_{Teuchos::null};

  // boolean read from input file telling code whether to compute/print
  // responses every step
  bool observe_responses{false};

  // how often one wants the responses to be computed/printed
  int response_observ_freq{0};

  // local responses
  Teuchos::Array<unsigned int> relative_responses;
};

template <typename EvalT>
void
Application::loadWorksetBucketInfo(PHAL::Workset& workset, int const& ws, std::string const& evalName)
{
  auto const& wsElNodeEqID            = disc->getWsElNodeEqID();
  auto const& wsElNodeID              = disc->getWsElNodeID();
  auto const& coords                  = disc->getCoords();
  auto const& wsEBNames               = disc->getWsEBNames();
  auto const& sphereVolume            = disc->getSphereVolume();
  auto const& latticeOrientation      = disc->getLatticeOrientation();
  auto const& cell_is_erodible        = disc->getCellIsErodible();

  if (ws < static_cast<int>(cell_is_erodible.size())) {
    workset.cell_is_erodible = cell_is_erodible[ws];
  }

  workset.numCells             = wsElNodeEqID[ws].extent(0);
  workset.wsElNodeEqID         = wsElNodeEqID[ws];
  workset.wsElNodeID           = wsElNodeID[ws];
  workset.wsCoords             = coords[ws];
  workset.wsSphereVolume       = sphereVolume[ws];
  workset.wsLatticeOrientation = latticeOrientation[ws];
  workset.EBName               = wsEBNames[ws];
  workset.wsIndex              = ws;

  workset.local_Vp.resize(workset.numCells);

  workset.savedMDFields = phxSetup->get_saved_fields(evalName);

  // Sidesets are integrated within the Cells
  loadWorksetSidesetInfo(workset, ws);

  workset.stateArrayPtr = &stateMgr.getStateArray(Albany::StateManager::ELEM, ws);

  // Element death: pass per-workset death status to the scatter and
  // material evaluators. Erosion can rebuild the worksets mid-solve
  // (Application::applyDeathToActivePart), which re-buckets the mesh and
  // changes per-workset cell counts. The death-flag buffer is a cached
  // member, so it can fall out of sync; resize it here to the workset's
  // current cell count so the evaluators never index out of bounds. A
  // size change means a rebuild just happened -- every surviving cell is
  // alive (the dead ones were removed), so the flags reset to zero. When
  // the size is unchanged the buffer is left intact, preserving flags
  // the material model wrote earlier in this solve.
  if (ws < static_cast<int>(death_status_vecs_.size())) {
    auto& dsv = death_status_vecs_[ws];
    if (Teuchos::nonnull(dsv) && static_cast<int>(dsv->size()) != workset.numCells) {
      dsv->assign(workset.numCells, 0.0);
    }
    workset.death_status_vec = dsv;
  } else {
    workset.death_status_vec = Teuchos::null;
  }
}

}  // namespace Albany

#endif  // ALBANY_APPLICATION_HPP
