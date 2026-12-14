// Albany 3.0: Copyright 2016 National Technology & Engineering Solutions of
// Sandia, LLC (NTESS). This Software is released under the BSD license detailed
// in the file license.txt in the top-level Albany directory.

// NOTE: NBC (Neumann BC) propagation after element deactivation is NOT yet
// implemented. When elements are eroded/deactivated, newly exposed surfaces
// do not automatically receive the NBCs that were on the original boundary.
// This requires future work to detect new boundary faces after element death
// and apply the appropriate Neumann conditions to them.

#include "ACE_ThermoMechanical.hpp"

#include <sstream>
#include <stdexcept>
#include <stk_mesh/base/FieldData.hpp>
#include <stk_mesh/base/EntityValues.hpp>

#include <algorithm>
#include <fstream>
#include <set>

#include "ACEcommon.hpp"
#include "Albany_DiscretizationFactory.hpp"
#include "Albany_IossSTKMeshStruct.hpp"
#include "Albany_PiroObserver.hpp"
#include "Teuchos_TimeMonitor.hpp"
#include "Albany_GlobalLocalIndexer.hpp"
#include "Albany_STKDiscretization.hpp"
#include "Albany_SolverFactory.hpp"
#include "Albany_Utils.hpp"
#include "MiniTensor.h"
#include "Piro_LOCASolver.hpp"
#include "Piro_ObserverToLOCASaveDataStrategyAdapter.hpp"
#include "Piro_TempusSolver.hpp"
#include "Piro_NewmarkSolver.hpp"

namespace {

// In "Mechanics 3D", extract "Mechanics".
inline std::string
getName(std::string const& method)
{
  if (method.size() < 3) return method;
  return method.substr(0, method.size() - 3);
}

void
validate_intervals(std::vector<ST> const& initial_times, std::vector<ST> const& final_times, std::vector<ST> const& time_steps)
{
  auto const initials_size = initial_times.size();
  auto const finals_size   = final_times.size();
  auto const steps_size    = time_steps.size();
  auto const all_equal     = initials_size == finals_size && finals_size == steps_size;
  ALBANY_ASSERT(
      all_equal == true,
      "Event interval arrays have different sizes, " << "Initial Times : " << initials_size << ", Final Times : " << finals_size << ", Steps Size"
                                                     << steps_size);
  ALBANY_ASSERT(steps_size > 0, "Event interval arrays are empty.");
  auto prev_ti = initial_times[0];
  auto prev_tf = final_times[0];
  for (size_t i = 0; i < steps_size; ++i) {
    auto const ti = initial_times[i];
    auto const tf = final_times[i];
    auto const dt = time_steps[i];
    if (i > 0) {
      ALBANY_ASSERT(
          ti > prev_ti,
          "Initial Times must be monotonically increasing. " << "At index " << i << " found initial time " << ti << " less or equal than previous " << prev_ti);
      ALBANY_ASSERT(
          tf > prev_tf,
          "Final Times must be monotonically increasing. " << "At index " << i << " found final time " << tf << " less or equal than previous " << prev_tf);
      ALBANY_ASSERT(ti > prev_tf, "Intervals must not overlap. At index " << i << " found initial time less or equal than previous final time " << prev_tf);
    }
    ALBANY_ASSERT(tf > ti, "At event interval index " << i << " found initial time " << ti << " greater or equal than final time " << tf);
    ALBANY_ASSERT(dt > 0.0, "At event interval index " << i << " found non-positive time step " << dt);
    ALBANY_ASSERT(dt <= tf - ti, "At event interval index " << i << " found time step " << dt << "greater than interval " << tf - ti);
    prev_ti = ti;
    prev_tf = tf;
  }
}

int
find_time_interval_index(std::vector<ST> const& initial_times, std::vector<ST> const& final_times, ST time)
{
  for (size_t i = 0; i < initial_times.size(); ++i) {
    if (time >= initial_times[i] && time < final_times[i]) {
      return i;  // Time value is within this interval
    }
  }
  return -1;  // Time value is not within any interval
}

int
find_next_interval_index(std::vector<ST> const& initial_times, std::vector<ST> const& final_times, ST time)
{
  for (size_t i = 0; i < initial_times.size(); ++i) {
    if (time < initial_times[i]) {
      return i;
    }
  }
  return initial_times.size();
}

bool
is_within_interval(std::vector<ST> const& initial_times, std::vector<ST> const& final_times, ST time, int interval_index)
{
  if (interval_index == -1) return false;
  return initial_times[interval_index] <= time && time < final_times[interval_index];
}

}  // anonymous namespace

namespace LCM {

ACEThermoMechanical::ACEThermoMechanical(Teuchos::RCP<Teuchos::ParameterList> const& app_params, Teuchos::RCP<Teuchos::Comm<int> const> const& comm)
    : fos_(Teuchos::VerboseObjectBase::getDefaultOStream()), comm_(comm)
{
  alt_system_params_ = Teuchos::sublist(app_params, "Alternating System");
  // Get names of individual model input files
  model_filenames_ = alt_system_params_->get<Teuchos::Array<std::string>>("Model Input Files");

  maximum_steps_     = alt_system_params_->get<int>("Maximum Steps", 0);
  initial_time_      = alt_system_params_->get<ST>("Initial Time", 0.0);
  final_time_        = alt_system_params_->get<ST>("Final Time", 0.0);
  initial_time_step_ = alt_system_params_->get<ST>("Initial Time Step", 1.0);

  auto const dt  = initial_time_step_;
  auto const dt2 = dt * dt;

  min_time_step_    = alt_system_params_->get<ST>("Minimum Time Step", dt);
  max_time_step_    = alt_system_params_->get<ST>("Maximum Time Step", dt);
  reduction_factor_ = alt_system_params_->get<ST>("Reduction Factor", 1.0);
  increase_factor_  = alt_system_params_->get<ST>("Amplification Factor", 1.0);
  output_interval_  = alt_system_params_->get<int>("Exodus Write Interval", 1);
  // Diagnostic: also write Exodus frames during the quasi-static preload
  // (t < 0). Default false -- preload frames carry a ramping body force and
  // would masquerade as production frames. Turn on to inspect the preload.
  output_preload_   = alt_system_params_->get<bool>("Output Preload", false);
  std_init_guess_   = alt_system_params_->get<bool>("Standard Initial Guess", false);
  static_equilibrium_init_ = alt_system_params_->get<bool>("Static Equilibrium Initialization", false);

  // Check for existence of time intervals for events, and if so, read them.
  auto const have_event_initial_times = alt_system_params_->isParameter("Event Initial Times File");
  auto const have_event_final_times   = alt_system_params_->isParameter("Event Final Times File");
  auto const have_event_time_steps    = alt_system_params_->isParameter("Event Time Steps File");
  auto const have_all                 = have_event_initial_times && have_event_final_times && have_event_time_steps;
  auto const have_at_least_one        = have_event_initial_times || have_event_final_times || have_event_time_steps;
  ALBANY_ASSERT(have_all == have_at_least_one, "Initial Times, Final Times and Time Steps for events either must all exist or be absent.");
  if (have_all == true) {
    std::string ti_filename = alt_system_params_->get<std::string>("Event Initial Times File");
    std::string tf_filename = alt_system_params_->get<std::string>("Event Final Times File");
    std::string dt_filename = alt_system_params_->get<std::string>("Event Time Steps File");
    event_initial_times_    = LCM::vectorFromFile(ti_filename);
    event_final_times_      = LCM::vectorFromFile(tf_filename);
    event_time_steps_       = LCM::vectorFromFile(dt_filename);
    validate_intervals(event_initial_times_, event_final_times_, event_time_steps_);
  }

  // Firewalls
  ALBANY_ASSERT(maximum_steps_ >= 1, "");
  ALBANY_ASSERT(final_time_ >= initial_time_, "");
  ALBANY_ASSERT(initial_time_step_ > 0.0, "");
  ALBANY_ASSERT(max_time_step_ > 0.0, "");
  ALBANY_ASSERT(min_time_step_ > 0.0, "");
  ALBANY_ASSERT(max_time_step_ >= min_time_step_, "");
  ALBANY_ASSERT(reduction_factor_ <= 1.0, "");
  ALBANY_ASSERT(reduction_factor_ > 0.0, "");
  ALBANY_ASSERT(increase_factor_ >= 1.0, "");
  ALBANY_ASSERT(output_interval_ >= 1, "");

  // number of models
  num_subdomains_ = model_filenames_.size();

  // throw error if number of model filenames provided is > 2
  ALBANY_ASSERT(num_subdomains_ <= 2, "ACEThermoMechanical solver requires no more than 2 models!");

  // Arrays to cache useful info for each subdomain for later use
  apps_.resize(num_subdomains_);
  solvers_.resize(num_subdomains_);
  solver_factories_.resize(num_subdomains_);
  stk_mesh_structs_.resize(num_subdomains_);
  discs_.resize(num_subdomains_);
  model_evaluators_.resize(num_subdomains_);
  sub_inargs_.resize(num_subdomains_);
  sub_outargs_.resize(num_subdomains_);
  curr_x_.resize(num_subdomains_);
  prev_step_x_.resize(num_subdomains_);

  // IKT NOTE 6/4/2020:the xdotdot arrays are
  // not relevant for thermal problems,
  // but they are constructed anyway.
  ics_x_.resize(num_subdomains_);
  ics_xdot_.resize(num_subdomains_);
  ics_xdotdot_.resize(num_subdomains_);
  prev_x_.resize(num_subdomains_);
  prev_xdot_.resize(num_subdomains_);
  prev_xdotdot_.resize(num_subdomains_);
  this_x_.resize(num_subdomains_);
  this_xdot_.resize(num_subdomains_);
  this_xdotdot_.resize(num_subdomains_);
  do_outputs_.resize(num_subdomains_);
  do_outputs_init_.resize(num_subdomains_);
  prob_types_.resize(num_subdomains_);
  init_pls_.resize(num_subdomains_);

  // Create solver factories once at the beginning
  for (auto subdomain = 0; subdomain < num_subdomains_; ++subdomain) {
    solver_factories_[subdomain]   = Teuchos::rcp(new Albany::SolverFactory(model_filenames_[subdomain], comm_));
    Teuchos::ParameterList& params = solver_factories_[subdomain]->getParameters();

    Teuchos::ParameterList& problem_params = params.sublist("Problem", true);
    problem_params.set<bool>("ACE Sequential Thermomechanical", true);

    std::string const problem_name = getName(problem_params.get<std::string>("Name"));
    if (problem_name == "Mechanics") {
      prob_types_[subdomain] = MECHANICAL;
    } else if (problem_name == "ACE Thermal") {
      prob_types_[subdomain] = THERMAL;
    } else {
      ALBANY_ABORT("ACE Sequential thermo-mechanical solver only supports coupling of 'Mechanics' and 'ACE Thermal' problems!");
    }

    auto const problem_type = prob_types_[subdomain];

    // Error checks - only needs to be done once at the beginning
    bool const have_piro = params.isSublist("Piro");
    ALBANY_ASSERT(have_piro == true, "Error! Piro sublist not found.\n");

    Teuchos::ParameterList& piro_params = params.sublist("Piro");

    std::string const msg{"All subdomains must have the same solution method (NOX or Tempus)"};

    if (problem_type == THERMAL) {
      auto const is_dynamic = piro_params.isSublist("Tempus");
      ALBANY_ASSERT(is_dynamic == true, "ACE Thermomechanical Coupling requires Tempus for thermal solve.");

      Teuchos::ParameterList& tempus_params = piro_params.sublist("Tempus");

      tempus_params.set("Abort on Failure", false);

      Teuchos::ParameterList& time_step_control_params =
          piro_params.sublist("Tempus").sublist("Tempus Integrator").sublist("Time Step Control").sublist("Time Step Control Strategy");

      std::string const integrator_step_type = time_step_control_params.get("Strategy Type", "Constant");

      std::string const msg{
          "Non-constant time-stepping through Tempus not supported "
          "with ACE sequential thermo-mechanical coupling; \n"
          "In this case, variable time-stepping is "
          "handled within the coupling loop.\n"
          "Please rerun with 'Strategy Type: "
          "Constant' in 'Time Step Control Strategy' sublist.\n"};
      ALBANY_ASSERT(integrator_step_type == "Constant", msg);
    } else if (problem_type == MECHANICAL) {
      auto const is_tempus         = piro_params.isSublist("Tempus");
      auto const is_trapezoid_rule = piro_params.isSublist("Trapezoid Rule");
      auto const is_newmark        = piro_params.isSublist("Newmark");
      if (is_tempus == true) {
        mechanical_solver_                    = MechanicalSolver::Tempus;
        Teuchos::ParameterList& tempus_params = piro_params.sublist("Tempus");
        tempus_params.set("Abort on Failure", false);

        Teuchos::ParameterList& time_step_control_params =
            piro_params.sublist("Tempus").sublist("Tempus Integrator").sublist("Time Step Control").sublist("Time Step Control Strategy");

        std::string const integrator_step_type = time_step_control_params.get("Strategy Type", "Constant");

        std::string const msg{
            "Non-constant time-stepping through Tempus not supported "
            "with ACE sequential thermo-mechanical coupling; \n"
            "In this case, variable time-stepping is "
            "handled within the coupling loop.\n"
            "Please rerun with 'Strategy Type: "
            "Constant' in 'Time Step Control Strategy' sublist.\n"};
        ALBANY_ASSERT(integrator_step_type == "Constant", msg);
      } else {
        mechanical_solver_ = MechanicalSolver::Newmark;
        ALBANY_ASSERT(
            is_trapezoid_rule != is_newmark,
            "ACE Thermomechanical Coupling requires Tempus, Trapezoid Rule or Newmark for mechanical solve, "
            "with exactly one of the Trapezoid Rule and Newmark sublists in Piro.");
        // Trapezoid Rule and Newmark are both Piro::NewmarkSolver; the
        // trapezoid rule is Newmark with beta = 1/4 and gamma = 1/2, and the
        // Newmark sublist sets Beta and Gamma (GitHub #128).
        // The coupling loop controls time stepping, so the
        // solver should only do 1 internal sub-step per evalModel call.
        // Set Initial/Final Time to span one coupling time step so that
        // delta_t = (Final - Initial) / Num_Steps matches correctly.
        // This matches the I/O solver's behavior.
        Teuchos::ParameterList& tr_params = piro_params.sublist(is_newmark ? "Newmark" : "Trapezoid Rule", true);
        tr_params.set<int>("Num Time Steps", 1);
        tr_params.set<double>("Initial Time", 0.0);
        tr_params.set<double>("Final Time", initial_time_step_);
      }
    } else {
      ALBANY_ABORT("ACE Thermomechanical Coupling only supports coupling of ACE Thermal and Mechanical problems.");
    }

    // Store a copy of the parameter list for each subdomain
    init_pls_[subdomain] = Teuchos::rcp(new Teuchos::ParameterList(params));
  }

  // Parameters
  Teuchos::ParameterList& problem_params  = app_params->sublist("Problem");
  bool const              have_parameters = problem_params.isSublist("Parameters");
  ALBANY_ASSERT(have_parameters == false, "Parameters not supported.");

  // Responses
  bool const have_responses = problem_params.isSublist("Response Functions");
  ALBANY_ASSERT(have_responses == false, "Responses not supported.");

  // Check that the first problem type is thermal and the second problem type is mechanical,
  // as the current version of the coupling algorithm requires this ordering.
  // If ordering is wrong, through error.
  PROB_TYPE prob_type = prob_types_[0];
  ALBANY_ASSERT(prob_type == THERMAL, "The first problem type needs to be 'ACE Thermal'!");
  if (num_subdomains_ > 1) {
    prob_type = prob_types_[1];
    ALBANY_ASSERT(prob_type == MECHANICAL, "The second problem type needs to be 'Mechanics'!");
  }

  // Create persistent apps in memory
  createPersistentApps();

  return;
}

ACEThermoMechanical::~ACEThermoMechanical() { return; }

Teuchos::RCP<Thyra_VectorSpace const>
ACEThermoMechanical::get_x_space() const
{
  return Teuchos::null;
}

Teuchos::RCP<Thyra_VectorSpace const>
ACEThermoMechanical::get_f_space() const
{
  return Teuchos::null;
}

Teuchos::RCP<Thyra_VectorSpace const>
ACEThermoMechanical::get_p_space(int) const
{
  return Teuchos::null;
}

Teuchos::RCP<Thyra_VectorSpace const>
ACEThermoMechanical::get_g_space(int) const
{
  return Teuchos::null;
}

Teuchos::RCP<const Teuchos::Array<std::string>>
ACEThermoMechanical::get_p_names(int) const
{
  return Teuchos::null;
}

Teuchos::ArrayView<std::string const>
ACEThermoMechanical::get_g_names(int) const
{
  ALBANY_ABORT("not implemented");
  return Teuchos::ArrayView<std::string const>(Teuchos::null);
}

Thyra_ModelEvaluator::InArgs<ST>
ACEThermoMechanical::getNominalValues() const
{
  return this->createInArgsImpl();
}

Thyra_ModelEvaluator::InArgs<ST>
ACEThermoMechanical::getLowerBounds() const
{
  return Thyra_ModelEvaluator::InArgs<ST>();  // Default value
}

Thyra_ModelEvaluator::InArgs<ST>
ACEThermoMechanical::getUpperBounds() const
{
  return Thyra_ModelEvaluator::InArgs<ST>();  // Default value
}

Teuchos::RCP<Thyra::LinearOpBase<ST>>
ACEThermoMechanical::create_W_op() const
{
  return Teuchos::null;
}

Teuchos::RCP<Thyra::PreconditionerBase<ST>>
ACEThermoMechanical::create_W_prec() const
{
  return Teuchos::null;
}

Teuchos::RCP<const Thyra::LinearOpWithSolveFactoryBase<ST>>
ACEThermoMechanical::get_W_factory() const
{
  return Teuchos::null;
}

Thyra_ModelEvaluator::InArgs<ST>
ACEThermoMechanical::createInArgs() const
{
  return this->createInArgsImpl();
}

Teuchos::ArrayRCP<Teuchos::RCP<Albany::Application>>
ACEThermoMechanical::getApps() const
{
  return apps_;
}

void
ACEThermoMechanical::set_failed(char const* msg)
{
  failed_          = true;
  failure_message_ = msg;
  return;
}

void
ACEThermoMechanical::clear_failed()
{
  failed_ = false;
  return;
}

bool
ACEThermoMechanical::get_failed() const
{
  return failed_;
}

// Create operator form of dg/dx for distributed responses
Teuchos::RCP<Thyra::LinearOpBase<ST>>
ACEThermoMechanical::create_DgDx_op_impl(int /* j */) const
{
  return Teuchos::null;
}

// Create operator form of dg/dx_dot for distributed responses
Teuchos::RCP<Thyra::LinearOpBase<ST>>
ACEThermoMechanical::create_DgDx_dot_op_impl(int /* j */) const
{
  return Teuchos::null;
}

// Create InArgs
Thyra_InArgs
ACEThermoMechanical::createInArgsImpl() const
{
  Thyra::ModelEvaluatorBase::InArgsSetup<ST> ias;

  ias.setModelEvalDescription(this->description());

  ias.setSupports(Thyra_ModelEvaluator::IN_ARG_x, true);
  ias.setSupports(Thyra_ModelEvaluator::IN_ARG_x_dot, true);
  ias.setSupports(Thyra_ModelEvaluator::IN_ARG_x_dot_dot, true);
  ias.setSupports(Thyra_ModelEvaluator::IN_ARG_t, true);
  ias.setSupports(Thyra_ModelEvaluator::IN_ARG_alpha, true);
  ias.setSupports(Thyra_ModelEvaluator::IN_ARG_beta, true);
  ias.setSupports(Thyra_ModelEvaluator::IN_ARG_W_x_dot_dot_coeff, true);

  return static_cast<Thyra_InArgs>(ias);
}

// Create OutArgs
Thyra_OutArgs
ACEThermoMechanical::createOutArgsImpl() const
{
  Thyra::ModelEvaluatorBase::OutArgsSetup<ST> oas;

  oas.setModelEvalDescription(this->description());

  oas.setSupports(Thyra_ModelEvaluator::OUT_ARG_f, true);
  oas.setSupports(Thyra_ModelEvaluator::OUT_ARG_W_op, true);
  oas.setSupports(Thyra_ModelEvaluator::OUT_ARG_W_prec, false);

  oas.set_W_properties(Thyra_ModelEvaluator::DerivativeProperties(Thyra_ModelEvaluator::DERIV_LINEARITY_UNKNOWN, Thyra_ModelEvaluator::DERIV_RANK_FULL, true));

  return static_cast<Thyra_OutArgs>(oas);
}

// Evaluate model on InArgs
void
ACEThermoMechanical::evalModelImpl(Thyra_ModelEvaluator::InArgs<ST> const&, Thyra_ModelEvaluator::OutArgs<ST> const&) const
{
  ThermoMechanicalLoopDynamics();
}

namespace {

std::string
centered(std::string const& str, int width)
{
  assert(width >= 0);
  int const length  = static_cast<int>(str.size());
  int const padding = width - length;
  if (padding <= 0) return str;
  int const left  = padding / 2;
  int const right = padding - left;
  return std::string(left, ' ') + str + std::string(right, ' ');
}

}  // anonymous namespace

void
ACEThermoMechanical::createPersistentApps()
{
  Teuchos::TimeMonitor timer(*Teuchos::TimeMonitor::getNewTimer("ACE: Create Persistent Apps"));

  // ----- Per-subdomain param setup (Exodus field names, workset size) -----
  // Done up front so all subdomains' discretization params are settled
  // before we build the shared mesh.
  for (int subdomain = 0; subdomain < num_subdomains_; ++subdomain) {
    auto& app_params  = *init_pls_[subdomain];
    auto& disc_params = app_params.sublist("Discretization");

    // Record this subdomain's own dynamic order. The shared mesh is sized
    // for the highest-order subdomain ("Number Of Time Derivatives" max
    // below), which would otherwise make the thermal (first-order) model
    // evaluator advertise x_dotdot support -- and Tempus's implicit-ODE
    // validation rejects such models, ruling out implicit thermal
    // steppers. Albany::ModelEvaluator caps its advertised support with
    // this value.
    app_params.sublist("Problem").set<int>("ACE Dynamic Order", (prob_types_[subdomain] == MECHANICAL) ? 2 : 1);

    if (prob_types_[subdomain] == MECHANICAL) {
      disc_params.set<std::string>("Exodus Solution Name", "displacement");
      disc_params.set<std::string>("Exodus SolutionDot Name", "velocity");
      disc_params.set<std::string>("Exodus SolutionDotDot Name", "acceleration");
      // Distinct residual name: with shared mesh, both apps declare a
      // residual field on the same metaData; defaulting both to "residual"
      // produces a dim-mismatch conflict (mech: 3, thermal: 1).
      disc_params.set<std::string>("Exodus Residual Name", "displacement_residual");

      // M4: single coupled output file. The mechanical subdomain solves
      // last in the coupling loop, so its Exodus file captures the fully
      // updated coupled state on the shared mesh; designate it the sole
      // writer. Strip the thermal_/mechanical_ prefix from its filename
      // so the coupled output has a physics-neutral name. This only
      // mutates ACE's in-memory copy of the params (init_pls_); the YAML
      // file is untouched, so a standalone mechanical run still produces
      // mechanical_denudation.e.
      if (disc_params.isType<std::string>("Exodus Output File Name")) {
        std::string fname = disc_params.get<std::string>("Exodus Output File Name");
        for (std::string const& pfx : {std::string("mechanical_"), std::string("thermal_")}) {
          auto const pos = fname.find(pfx);
          if (pos != std::string::npos) {
            fname.erase(pos, pfx.size());
            break;
          }
        }
        disc_params.set<std::string>("Exodus Output File Name", fname);
      }
    }
    if (prob_types_[subdomain] == THERMAL) {
      disc_params.set<std::string>("Exodus Solution Name", "temperature");
      disc_params.set<std::string>("Exodus SolutionDot Name", "temperature_dot");
      disc_params.set<std::string>("Exodus Residual Name", "temperature_residual");

      // M4: non-writer subdomain. Drop its output file param so no
      // output broker is created (setupExodusOutput is gated on
      // exoOutput, which derives from this param). Again only ACE's
      // in-memory copy is changed; standalone thermal runs are
      // unaffected.
      disc_params.remove("Exodus Output File Name", /*throwIfNotExists=*/false);
    }

    // Force matching workset sizes so state arrays line up cell-for-cell
    // between subdomains. -1 = one workset per element block.
    disc_params.set("Workset Size", -1);
  }

  // ----- Build the shared STK mesh once, deferring commit -----
  // ACE thermo-mechanical always uses the same mesh for both physics,
  // so we open the Exodus file once via the first subdomain's params,
  // then both Applications declare their fields on the shared metaData
  // before a single commit fires.
  auto first_disc_params    = Teuchos::sublist(init_pls_[0], "Discretization", true);
  auto first_problem_params = Teuchos::sublist(init_pls_[0], "Problem", true);
  Teuchos::RCP<Teuchos::ParameterList> first_adapt_params;
  if (first_problem_params->isSublist("Adaptation")) {
    first_adapt_params = Teuchos::sublist(first_problem_params, "Adaptation", true);
  }

  // In the normal single-app path, Application::initialSetUp seeds
  // "Number Of Time Derivatives" on the Discretization sublist by
  // reading from the Problem sublist (which AbstractProblem's ctor
  // populates). We're constructing the mesh BEFORE any Application
  // exists, so AbstractProblem hasn't run and neither sublist has the
  // value yet. Derive it directly from prob_types_: MECHANICAL needs 2
  // (displacement/velocity/acceleration), THERMAL needs 1. Use the max
  // across subdomains so the shared mesh has enough headroom for side-set
  // inheritance.
  int shared_num_time_deriv = 0;
  for (int s = 0; s < num_subdomains_; ++s) {
    int const ntd = (prob_types_[s] == MECHANICAL) ? 2 : 1;
    if (ntd > shared_num_time_deriv) shared_num_time_deriv = ntd;
  }
  first_disc_params->set<int>("Number Of Time Derivatives", shared_num_time_deriv);

  auto shared_mesh_abs = Albany::DiscretizationFactory::createMeshStruct(
      first_disc_params, first_adapt_params, comm_);
  auto shared_mesh = Teuchos::rcp_dynamic_cast<Albany::IossSTKMeshStruct>(shared_mesh_abs);
  ALBANY_PANIC(
      shared_mesh.is_null(),
      "ACE_ThermoMechanical shared-mesh path requires IossSTKMeshStruct "
      "(Discretization Method: Ioss/Exodus/Pamgen).\n");
  shared_mesh->deferCommit = true;

  // ----- Construct per-subdomain mesh struct: donor for 0, borrowing for the rest -----
  std::vector<Teuchos::RCP<Albany::AbstractMeshStruct>> per_app_mesh(num_subdomains_);
  per_app_mesh[0] = shared_mesh;
  for (int s = 1; s < num_subdomains_; ++s) {
    auto s_disc_params    = Teuchos::sublist(init_pls_[s], "Discretization", true);
    auto s_problem_params = Teuchos::sublist(init_pls_[s], "Problem", true);
    Teuchos::RCP<Teuchos::ParameterList> s_adapt_params;
    if (s_problem_params->isSublist("Adaptation")) {
      s_adapt_params = Teuchos::sublist(s_problem_params, "Adaptation", true);
    }
    per_app_mesh[s] = Teuchos::rcp(new Albany::IossSTKMeshStruct(
        shared_mesh, s_disc_params, s_adapt_params, comm_));
  }

  // ----- Construct each Application with its mesh, deferring post-commit -----
  // Each app's createDiscretization runs setFieldAndBulkData on its mesh
  // struct, which (because deferCommit is set) declares the app's field
  // container on the shared metaData and stops before commit.
  for (int s = 0; s < num_subdomains_; ++s) {
    apps_[s] = Teuchos::rcp(new Albany::Application(
        comm_, init_pls_[s], per_app_mesh[s], /*deferPostCommit=*/true));
  }

  // ----- Single commit + populate on the shared mesh -----
  // After this, both apps' fields are alive on the committed metaData
  // and the bulk data is populated from the Exodus file. We pass the
  // donor's params + the first app's StateInfoStruct; per-app state
  // marking happens through each app's StateManager anyway.
  shared_mesh->commitAndPopulate(
      comm_, first_disc_params, apps_[0]->getStateMgr().getStateInfoStruct());

  // On a restart, commitAndPopulate only marked the FIRST subdomain's states
  // as restored -- it is handed one StateInfoStruct and knows nothing of the
  // other Applications sharing this mesh. Every other subdomain's states
  // (the mechanical stress, plastic strain, failure state, ...) would then be
  // overwritten with their initialization values during finalizePostCommit,
  // silently discarding the restart. Mark them here, before that runs.
  for (int s = 1; s < num_subdomains_; ++s) {
    shared_mesh->markRestartStates(apps_[s]->getStateMgr().getStateInfoStruct());
  }

  // ----- Finalize each app: runs disc->updateMesh() + finalSetUp -----
  for (int s = 0; s < num_subdomains_; ++s) {
    apps_[s]->finalizePostCommit();
  }

  // ----- Build SolverFactory + Piro per app, reusing the existing Application -----
  for (int s = 0; s < num_subdomains_; ++s) {
    solver_factories_[s] = Teuchos::rcp(new Albany::SolverFactory(init_pls_[s], comm_));

    Teuchos::RCP<Albany::Application> app_ref = apps_[s];
    solvers_[s] = solver_factories_[s]->createAndGetAlbanyApp(
        app_ref, comm_, comm_, Teuchos::null, /*createAlbanyApp=*/false);

    auto stk_disc = Teuchos::rcp_dynamic_cast<Albany::STKDiscretization>(apps_[s]->getDiscretization());
    discs_[s]            = stk_disc;
    stk_mesh_structs_[s] = stk_disc->getSTKMeshStruct();

    do_outputs_[s]      = stk_mesh_structs_[s]->exoOutput;
    do_outputs_init_[s] = stk_mesh_structs_[s]->exoOutput;

    if (stk_disc->hasRestartSolution()) restarted_ = true;

    model_evaluators_[s] = solver_factories_[s]->returnModel();

    curr_x_[s] = Teuchos::null;

    if (prob_types_[s] == THERMAL) {
      Teuchos::RCP<const Thyra_MultiVector> coord_mv = stk_disc->getCoordMV();
      Teuchos::RCP<const Thyra_Vector>      z_coord  = coord_mv->col(2);
      zmin_                                          = Thyra::min(*z_coord);
    }
  }

  // ----- Nodal-field projectors for mechanical output -----
  // The mechanical subdomain's TrapezoidRule solver hands the observer a
  // MultiVector, whose observer overload omits observeResponse, so the standard
  // observer never drives the projection. Drive it explicitly from
  // doDynamicInitialOutput via a standalone projector that reads the SAVED
  // quadrature-point states. It re-runs no constitutive model, so it cannot
  // mutate the death/plastic state the coupling loop reads each step. The
  // projected fields come from the problem's "Nodal Field Projection" sublist
  // (Application::buildProblem registered the proj_nodal_* states).
  projectors_.resize(num_subdomains_);
  for (int s = 0; s < num_subdomains_; ++s) {
    if (prob_types_[s] != MECHANICAL) continue;
    auto& problem = init_pls_[s]->sublist("Problem");
    if (!problem.isSublist("Nodal Field Projection")) continue;
    auto&     nfp = problem.sublist("Nodal Field Projection");
    int const nf  = nfp.get<int>("Number of Fields", 0);
    std::vector<Albany::NodalFieldProjector::FieldSpec> fields;
    for (int f = 0; f < nf; ++f) {
      fields.push_back(
          {nfp.get<std::string>(Albany::strint("IP Field Name", f)),
           nfp.get<std::string>(Albany::strint("IP Field Layout", f))});
    }
    std::string const mass_matrix_type = nfp.get<std::string>("Mass Matrix Type", "Full");
    bool const        output_to_exodus = nfp.get<bool>("Output to File", true);
    projectors_[s].push_back(Teuchos::rcp(
        new Albany::NodalFieldProjector(apps_[s], fields, mass_matrix_type, output_to_exodus)));
  }
}

void
ACEThermoMechanical::rebuildAfterTopologyChangeAll() const
{
    for (auto subdomain = 0; subdomain < num_subdomains_; ++subdomain) {
      auto& app      = *apps_[subdomain];
      auto& stk_disc = static_cast<Albany::STKDiscretization&>(*discs_[subdomain]);

      // 1: rebuild discretization maps/graph (full size). This mirrors the
      // updateMesh() that finalizePostCommit runs at construction.
      stk_disc.rebuildAfterTopologyChange();

      // 1b: re-apply DBC DOF elimination, mirroring the eliminateConstrainedDOFs
      // that finalizePostCommit runs right after updateMesh. rebuildAfterTopologyChange
      // leaves the owned vector space FULL; without re-reducing it the mechanical
      // system loses its Dirichlet constraints (the owned map jumps from the
      // reduced size back to full), becomes singular, and the next solve blows up.
      app.eliminateConstrainedDOFs();

      // 2: rebuild the solution manager's comms from the (now reduced) maps.
      app.getAdaptSolMgr()->resizeMeshDataArraysAfterTopologyChange();

      // Migrate the warm-start state onto the rebuilt owned map via STK.
      // Capture BEFORE the solver rebuild so the model-evaluator construction
      // cannot perturb the STK solution field underneath the read.
      auto      x_mv  = stk_disc.getSolutionMV();
      int const ncols = x_mv->domain()->dim();

      this_x_[subdomain] = Thyra::createMember(x_mv->col(0)->space());
      Thyra::copy(*x_mv->col(0), this_x_[subdomain].ptr());
      if (ncols > 1) {
        this_xdot_[subdomain] = Thyra::createMember(x_mv->col(1)->space());
        Thyra::copy(*x_mv->col(1), this_xdot_[subdomain].ptr());
      }
      if (ncols > 2) {
        this_xdotdot_[subdomain] = Thyra::createMember(x_mv->col(2)->space());
        Thyra::copy(*x_mv->col(2), this_xdotdot_[subdomain].ptr());
      }

      // 3: rebuild the Piro solver + model evaluator around the existing app
      // (createAlbanyApp = false), so their operators match the new map.
      solver_factories_[subdomain] = Teuchos::rcp(new Albany::SolverFactory(init_pls_[subdomain], comm_));
      Teuchos::RCP<Albany::Application> app_ref = apps_[subdomain];
      solvers_[subdomain]          = solver_factories_[subdomain]->createAndGetAlbanyApp(
          app_ref, comm_, comm_, Teuchos::null, /*createAlbanyApp=*/false);
      model_evaluators_[subdomain] = solver_factories_[subdomain]->returnModel();

      auto& me = dynamic_cast<Albany::ModelEvaluator&>(*model_evaluators_[subdomain]);

      // Refresh the handoff the next solve warm-starts from (nominal values
      // for the trapezoid path; setX/Xdot/Xdotdot on the app), now on the
      // rebuilt map.
      auto nv = me.getNominalValues();
      nv.set_x(this_x_[subdomain]);
      if (ncols > 1) nv.set_x_dot(this_xdot_[subdomain]);
      me.setNominalValues(nv);
      app.setX(this_x_[subdomain]);
      if (ncols > 1) app.setXdot(this_xdot_[subdomain]);
      if (ncols > 2) app.setXdotdot(this_xdotdot_[subdomain]);

      app.clearTopologyChanged();
    }
}

bool
ACEThermoMechanical::continueSolve() const
{
  ++num_iter_;
  // IKT 6/5/2020: right now, we want to do just 1 coupling iteration.
  // Therefore return false if we've hit num_iter_ = 1;
  // Also set converged_ to true, which is equally irrelevant unless doing
  // Schwarz-like coupling
  converged_ = true;
  if (num_iter_ > 0)
    return false;
  else
    return true;
}

// Sequential ThermoMechanical coupling loop, dynamic
void
ACEThermoMechanical::ThermoMechanicalLoopDynamics() const
{
  std::string const delim(72, '=');

  *fos_ << std::scientific << std::setprecision(17);

  // If initial time is within an interval, reset to its beginning
  ST   time_step{initial_time_step_};
  ST   step_outside_intervals{initial_time_step_};
  auto interval_index = find_time_interval_index(event_initial_times_, event_final_times_, initial_time_);
  if (interval_index != -1) {
    initial_time_ = event_initial_times_[interval_index];
    time_step     = event_time_steps_[interval_index];
  }
  int stop{0};
  ST  current_time{initial_time_};

  // Restarted run: replay the restored death set structurally before anything
  // else. The Exodus file carries cell_death but not the death SURGERY: parts
  // (activePart/deadCellsPart), the erodible node and side sets that track the
  // erosion front (and carry the ocean DBCs and wave-pressure NBCs), and the
  // reduced maps are all in-memory state, so after a restart every historical
  // dead cell is structurally alive and the boundary conditions act on the
  // ORIGINAL surface. Run the surgery for the whole restored set now and
  // rebuild through the same path used between steps, so the first solve sees
  // the discretization the run being continued actually had. Without this, a
  // restart from any frame after the first death follows a different
  // trajectory (issue #119: stale erodible sets, step-cut cascades, and a
  // different erosion outcome).
  if (restarted_ == true) {
    int mech_sub0 = -1;
    for (auto s = 0; s < num_subdomains_; ++s)
      if (prob_types_[s] == MECHANICAL) mech_sub0 = s;
    auto ioss_mesh = Teuchos::rcp_dynamic_cast<Albany::IossSTKMeshStruct>(stk_mesh_structs_[0]);
    if (mech_sub0 >= 0 && Teuchos::nonnull(ioss_mesh)) {
      // The erodible side and node sets are painted INCREMENTALLY, at each
      // death event's dying-live interface, so they are a function of the
      // death SEQUENCE, not of the final death set: killing the whole
      // restored set at once paints only the final dead-live surface and
      // misses the faces painted at earlier events. The sequence is in the
      // restart file: cell_death at each frame. Replay it frame by frame --
      // each frame's increment is exactly the set the run being continued
      // committed at that stop (already throttled there, ranked by the
      // restored failure_state measures, and applyDeathToActivePart skips
      // cells that already left activePart, so the replay is idempotent and
      // throttle-safe). Then re-read the restart frame, since the walk
      // clobbered every field with intermediate states.
      int const restart_index = init_pls_[0]->sublist("Discretization").get<int>("Restart Index", -1);
      if (restart_index > 1) {
        *fos_ << "ACE: restart death-history replay over frames 1-" << restart_index << ".\n";
        for (int frame = 1; frame <= restart_index; ++frame) {
          ioss_mesh->readInputFieldsAtIndex(frame);
          populateDeathStatus(mech_sub0);
          apps_[mech_sub0]->applyDeathToActivePart();
        }
        ioss_mesh->readInputFieldsAtIndex(restart_index);
      } else {
        // No index to walk (e.g. Restart Time): fall back to committing the
        // restored death set in one batch. Correct dead-live interface, but
        // an erodible-set painting history spanning several death events is
        // not reproduced.
        populateDeathStatus(mech_sub0);
        apps_[mech_sub0]->applyDeathToActivePart();
      }
      populateDeathStatus(mech_sub0);
      bool topo_changed = false;
      for (auto s = 0; s < num_subdomains_; ++s)
        if (apps_[s]->topologyChanged()) topo_changed = true;
      if (topo_changed == true) {
        *fos_ << "ACE: restart carries dead cells; replaying death surgery before the first step.\n";
        rebuildAfterTopologyChangeAll();
      }
    }
  }

  // Emit the initial state as the first output frame, stamped t = initial_time_.
  // The time loop otherwise writes each frame at the END of its step
  // (doDynamicInitialOutput(next_time)), so the first written frame lands at
  // initial_time_ + time_step (e.g. t = 900) and the true initial condition is
  // never written. Only the mechanical subdomain writes the coupled Exodus file
  // (doDynamicInitialOutput early-returns for thermal); the frame carries the
  // IC displacement plus the shared mesh's initial element state (temperature,
  // ice saturation, salinity, ...). Skipped for a preload start
  // (initial_time_ < 0) unless preload output is requested, matching the
  // in-loop preload gating below.
  // With Static Equilibrium Initialization, EQUILIBRATE before any dynamics so
  // the t=0 frame is the true initial condition: the thermal IC and the
  // self-weight static equilibrium under it -- not a pre-solve snapshot (all
  // zeros). A negligible equilibration advance (eq_dt) establishes temperature
  // at ~IC and populates the derived thermal element state (ice saturation,
  // salinity, ...) that the mechanical model reads to form K(T); the mechanical
  // solve then runs its static K x = f (v = a = 0) equilibrium. The settled
  // frame is stamped at initial_time_, and equilibrated_ suppresses a redundant
  // static solve in the first dynamic step (which warm-starts from here). The
  // downstream dynamic frames are unaffected -- only frame 0 changes from
  // zeros to the real settled state. A preload start (initial_time_ < 0)
  // instead ramps self-weight to a settled t=0 frame over the preload window,
  // so it uses the plain-output path below.
  // Skipped on a restart: the state read from the file already is the settled
  // state this pass would recompute, and recomputing it would overwrite it.
  if (static_equilibrium_init_ == true && initial_time_ >= 0.0 && restarted_ == false) {
    int thermal_sub = -1;
    int mech_sub0   = -1;
    for (auto s = 0; s < num_subdomains_; ++s) {
      if (prob_types_[s] == THERMAL) thermal_sub = s;
      if (prob_types_[s] == MECHANICAL) mech_sub0 = s;
    }
    ST const eq_dt   = min_time_step_;  // negligible: leaves temperature at ~IC
    ST const eq_next = initial_time_ + eq_dt;
    // Snapshot the pristine initial element states so the equilibration's
    // effect on the shared mesh -- notably the ratcheted ACE thermal states
    // (bluff salinity, ice saturation, ...) the first real step reads as its
    // "old" values -- can be undone below. Without this the equilibration
    // perturbs the thermal trajectory and every downstream frame drifts.
    snapshotSharedMeshStates();
    if (thermal_sub >= 0) {
      Teuchos::TimeMonitor tm(*Teuchos::TimeMonitor::getNewTimer("ACE: t=0 Equilibration (Thermal IC)"));
      AdvanceThermalDynamics(thermal_sub, true, initial_time_, eq_next, eq_dt);
      globalizeFailed();
    }
    if (mech_sub0 >= 0 && failed_ == false) {
      Teuchos::TimeMonitor tm(*Teuchos::TimeMonitor::getNewTimer("ACE: t=0 Equilibration (Self-Weight)"));
      // static-init fires: current_time == initial_time_, death_resolve false,
      // equilibrated_ still false (see the AdvanceMechanicalDynamics gate).
      AdvanceMechanicalDynamics(mech_sub0, true, initial_time_, eq_next, eq_dt);
      globalizeFailed();
      if (failed_ == false) {
        do_outputs_[mech_sub0] = true;
        static_cast<Albany::STKDiscretization&>(*discs_[mech_sub0]).outputExodusSolutionInitialTime(true);
        doDynamicInitialOutput(initial_time_, mech_sub0);
      }
    }
    // Undo the equilibration's shared-mesh state changes, and discard its
    // warm-start / rate buffers -- in particular the near-singular acceleration
    // the negligible eq_dt advance leaves in the trapezoid rate buffer -- so
    // the first dynamic step starts EXACTLY as it would without this pass: from
    // pristine initial states and the nominal-values IC with its own
    // static-init solve. Every frame from initial_time_+dt onward is then
    // bit-identical to the no-equilibration behavior; only frame 0 changes,
    // from zeros to the settled state.
    restoreSharedMeshStates();
    for (auto s = 0; s < num_subdomains_; ++s) {
      this_x_[s]       = Teuchos::null;
      this_xdot_[s]    = Teuchos::null;
      this_xdotdot_[s] = Teuchos::null;
    }
  } else if (initial_time_ >= 0.0 || output_preload_ == true) {
    for (auto subdomain = 0; subdomain < num_subdomains_; ++subdomain) {
      // Force the write on, exactly as the loop does for is_initial_state
      // below (do_outputs_init_ tracks the observer's Exodus flag, which is
      // disabled at construction, so it cannot gate this frame).
      do_outputs_[subdomain] = true;
      // The deck's "Disable Exodus Output Initial Time" sets
      // output_initial_soln_to_exo_file = false, which makes writeSolution skip
      // the outputInterval == 0 write -- i.e. this very frame. Override it so the
      // initial state is emitted (the in-loop frames are unaffected: they write
      // at outputInterval > 0 regardless).
      static_cast<Albany::STKDiscretization&>(*discs_[subdomain]).outputExodusSolutionInitialTime(true);
      doDynamicInitialOutput(initial_time_, subdomain);
    }
  }

  // Time-stepping loop
  while (stop < maximum_steps_ && current_time < final_time_) {
    // Land exactly on the boundaries of event intervals. This must precede
    // the computation of next_time below: the solve targets next_time, so a
    // step clipped after the solve would advance the clock by a different
    // amount than the solution.
    if (interval_index != -1) {
      time_step = std::min(time_step, event_final_times_[interval_index] - current_time);
      time_step = std::max(time_step, min_time_step_);
    } else {
      auto const next_interval_index = find_next_interval_index(event_initial_times_, event_final_times_, current_time);
      if (next_interval_index < static_cast<int>(event_initial_times_.size())) {
        time_step = std::min(time_step, event_initial_times_[next_interval_index] - current_time);
        time_step = std::max(time_step, min_time_step_);
      }
    }

    if (interval_index != -1) {
      *fos_ << delim << std::endl;
      *fos_ << "Subclycling within an event interval.\n";
    }

    *fos_ << delim << std::endl;
    *fos_ << "Time stop          :" << stop << '\n';
    *fos_ << "Time               :" << current_time << '\n';
    *fos_ << "Time step          :" << time_step << '\n';
    *fos_ << delim << std::endl;

    ST const next_time{current_time + time_step};
    num_iter_ = 0;

    // Snapshot the shared mesh's element states so a failed solve can be
    // retried from clean state (see pre_step_states_ in the header).
    // States live in the shared STK mesh and are written DURING residual
    // fills, so a diverged solve leaves poisoned states behind.
    snapshotSharedMeshStates();

    // Outer death iteration: the mechanical subdomain whose equilibrium is
    // re-solved as failing cells fade (identified once per step).
    int mech_sub = -1;
    for (auto s = 0; s < num_subdomains_; ++s)
      if (prob_types_[s] == MECHANICAL) mech_sub = s;

    // Coupling loop
    do {
      bool const is_initial_state = stop == 0 && num_iter_ == 0;
      for (auto subdomain = 0; subdomain < num_subdomains_; ++subdomain) {
        auto const prob_type = prob_types_[subdomain];

        // Before the coupling loop, figure out whether
        // output needs to be done or not. (num_iter_ is reset to 0 at
        // every stop, so testing it here would force output at every
        // stop and make the write interval inert -- the initial-state
        // test is the intent.)
        if (is_initial_state == true) {
          do_outputs_[subdomain] = true;  // We always want output in the initial step
        } else {
          if (do_outputs_init_[subdomain] == true) {
            do_outputs_[subdomain] = output_interval_ > 0 ? (stop + 1) % output_interval_ == 0 : false;
          }
        }
        // Skip the quasi-static preload phase (frames before t = 0). Gate on
        // next_time, the time of the frame this stop writes: a stop with
        // next_time < 0 writes a preload state (body force still ramping, would
        // masquerade as an under-stressed production frame), so skip it. The
        // stop with next_time == 0 writes the END-of-preload, fully-loaded,
        // settled state -- keep it. (Output Preload = true keeps them all, for
        // inspecting the preload.)
        if (next_time < 0.0 && output_preload_ == false) do_outputs_[subdomain] = false;
        // Always write the t = 0 frame (the settled, fully self-weighted initial
        // state), regardless of the write interval: it is the visual starting
        // point and the reference for judging erosion. This is the stop that
        // steps from preload (current_time < 0) to t = 0 (next_time == 0).
        if (current_time < 0.0 && next_time >= 0.0) do_outputs_[subdomain] = true;
        *fos_ << delim << std::endl;
        *fos_ << "Subdomain          :" << subdomain << '\n';
        if (prob_type == THERMAL) {
          *fos_ << "Problem            :Thermal\n";
          {
            Teuchos::TimeMonitor t(*Teuchos::TimeMonitor::getNewTimer("ACE: Thermal Solve"));
            AdvanceThermalDynamics(subdomain, is_initial_state, current_time, next_time, time_step);
          }
          globalizeFailed();
          if (failed_ == false) {
            Teuchos::TimeMonitor t(*Teuchos::TimeMonitor::getNewTimer("ACE: Thermal Output"));
            doDynamicInitialOutput(next_time, subdomain);
          }
        }
        if (prob_type == MECHANICAL && failed_ == false) {
          *fos_ << "Problem            :Mechanical\n";
          // Snapshot the post-thermal mechanical states: the outer death
          // iteration rewinds the mechanical physics to here between re-solves
          // (keeping committed deaths), so failure is re-judged on the step's
          // warmed strength, not the step-start (pre-thermal) strength.
          snapshotMechStates();

          // Snapshot the step-start integrator state (x_n, v_n, a_n) so every
          // solve of this step -- solve #0, each re-solve, each dt-cut retry --
          // replays the same window from a clean initial condition (reseedMechIC).
          step_start_x_.resize(num_subdomains_);
          step_start_xdot_.resize(num_subdomains_);
          step_start_xdotdot_.resize(num_subdomains_);
          if (Teuchos::nonnull(this_x_[subdomain]) && Teuchos::nonnull(this_xdot_[subdomain]) &&
              Teuchos::nonnull(this_xdotdot_[subdomain])) {
            step_start_x_[subdomain]       = this_x_[subdomain]->clone_v();
            step_start_xdot_[subdomain]    = this_xdot_[subdomain]->clone_v();
            step_start_xdotdot_[subdomain] = this_xdotdot_[subdomain]->clone_v();
          } else {
            step_start_x_[subdomain] = Teuchos::null;
          }

          // Arm the outer death iteration: defer the clone-death surgery so this
          // solve's declared deaths are committed IN PLACE (topology unchanged)
          // and re-judged on the redistributed stress across the re-solves; the
          // surgery for the whole committed set runs once when the loop
          // converges. clearCommittedDeaths resets the per-step committed set.
          apps_[subdomain]->setDeferDeathSurgery(true);
          apps_[subdomain]->clearCommittedDeaths();

          // Clean initial condition for solve #0 (also clears any decorator rate
          // buffers left poisoned by a prior failed step).
          reseedMechIC(subdomain);

          // Set the death status (scatter-skip + dead-DOF pin) from the current
          // cell_death, then solve. Deaths are declared only in the post-
          // convergence state pass, so the active set is frozen through this
          // solve's Newton iterations.
          populateDeathStatus(subdomain);
          {
            Teuchos::TimeMonitor t(*Teuchos::TimeMonitor::getNewTimer("ACE: Mechanical Solve"));
            AdvanceMechanicalDynamics(subdomain, is_initial_state, current_time, next_time, time_step);
          }
          globalizeFailed();
          // Mechanical output is written AFTER the outer death iteration
          // converges (below), so the frame carries the settled post-cascade
          // state rather than the pre-cascade solve.
        }
        if (failed_ == true) {
          // Break out of the subdomain loop
          break;
        }
      }  // Subdomains loop

      if (failed_ == true) {
        // Break out of the coupling loop.
        break;
      }
    } while (continueSolve() == true);

    // ===== Outer death iteration (reference ControlFailure) =====
    // Solve #0 above ran with the surgery deferred, so any deaths it declared
    // started fading in place (topology unchanged). Re-solve the mechanical
    // equilibrium QUASI-STATICALLY at fixed time -- rewinding the mechanical
    // physics to the post-thermal snapshot but KEEPING the committed deaths, and
    // warm-starting from the last converged solution -- advancing each committed
    // cell's fade one increment per re-solve, until a full re-solve starts no new
    // death and no cell is left mid-fade. The topology is unchanged through the
    // loop, so every re-solve is on the same map; the deferred surgery for the
    // whole fully-faded set runs once below.
    int death_iter = 0;
    if (failed_ == false && mech_sub >= 0) {
      int const max_death_iterations = 100;
      while (true) {
        bool const started  = apps_[mech_sub]->nStartedLastPass() > 0;
        bool const mid_fade = anyCellMidFade(mech_sub);
        if (!started && !mid_fade) break;  // converged: nothing new, nothing fading
        if (++death_iter > max_death_iterations) {
          *fos_ << "INFO: element-death iteration limit reached; reducing the step.\n";
          failed_ = true;
          break;
        }
        restoreMechStates(/*keep_death=*/true);
        reseedMechIC(mech_sub);
        populateDeathStatus(mech_sub);
        {
          Teuchos::TimeMonitor t(*Teuchos::TimeMonitor::getNewTimer("ACE: Mechanical Death Re-solve"));
          AdvanceMechanicalDynamics(mech_sub, false, current_time, next_time, time_step, /*death_resolve=*/true);
        }
        globalizeFailed();
        if (failed_ == true) break;
      }
      if (death_iter > 0 && failed_ == false)
        *fos_ << "INFO: outer death iteration converged in " << death_iter << " re-solve(s).\n";
    }

    // One of the subdomains failed to solve. Reduce step.
    if (failed_ == true) {
      // A failed step discards this step's tentative deaths entirely: drop defer
      // mode and the committed set so the full restore below un-commits them
      // along with the physics.
      if (mech_sub >= 0) {
        apps_[mech_sub]->setDeferDeathSurgery(false);
        apps_[mech_sub]->clearCommittedDeaths();
      }
      // Restore the pre-step element states: the failed solve's residual
      // fills have already written its (possibly NaN) iterates into the
      // shared mesh's states.
      restoreSharedMeshStates();

      // Reseed the mechanical initial condition to step-start so the reduced-step
      // retry does not inherit the failed solve's poisoned solution/rate buffers.
      if (mech_sub >= 0) reseedMechIC(mech_sub);

      auto const reduced_step = reduction_factor_ * time_step;

      if (time_step <= min_time_step_) {
        *fos_ << "ERROR: Cannot reduce step. Stopping execution.\n";
        *fos_ << "INFO: Requested step    :" << reduced_step << '\n';
        *fos_ << "INFO: Minimum time step :" << min_time_step_ << '\n';
        // A failure, not a normal end: throw so that Albany exits with a
        // nonzero status. The step-size decision is the same on every rank
        // (failed_ is reduced over all of them), so all ranks throw together.
        std::ostringstream msg;
        msg << "Cannot reduce the time step below the minimum time step (" << min_time_step_ << ") after a failed step at time "
            << current_time << ". Stopping execution.";
        throw std::runtime_error(msg.str());
      }

      if (reduced_step > min_time_step_) {
        *fos_ << "INFO: Reducing step from " << time_step << " to ";
        *fos_ << reduced_step << '\n';
        time_step = reduced_step;
      } else {
        *fos_ << "INFO: Reducing step from " << time_step << " to ";
        *fos_ << min_time_step_ << '\n';
        time_step = min_time_step_;
      }

      // Jump to the beginning of the time-step loop without advancing
      // time to try to use a reduced step.
      continue;
    }

    // Outer death iteration converged: run the deferred clone-death surgery for
    // the whole committed, fully-faded set once, here at the clean between-step
    // point (topology change unsafe mid-evalModel). This sets topology_changed_,
    // consumed by the rebuild below. During the loop above the surgery was
    // deferred, so the deaths were held in place with the topology unchanged.
    if (mech_sub >= 0) {
      apps_[mech_sub]->setDeferDeathSurgery(false);
      populateDeathStatus(mech_sub);
      apps_[mech_sub]->applyDeathToActivePart();
    }

    // Mechanical output, written now that the cascade has settled and the dead
    // cells have been surgeried -- so the frame is the post-cascade eroded state.
    if (mech_sub >= 0) {
      Teuchos::TimeMonitor t(*Teuchos::TimeMonitor::getNewTimer("ACE: Mechanical Output"));
      doDynamicInitialOutput(next_time, mech_sub);
    }

    // Element death this step (clone-before-disconnect) changed the shared mesh
    // topology: cloned nodes
    // grew the owned/overlap DOF maps and, in parallel, modification_end may
    // have migrated ownership of boundary nodes across ranks. The observer
    // could only refresh worksets (rebuilding the maps mid-evalModel would
    // invalidate the model evaluator's x_space under the running solver), so
    // it flagged the change. Now, at this clean between-step point, rebuild
    // each subdomain's parallel state so the next step assembles on the
    // correct partition:
    //   1. the discretization's owned/overlap vector spaces, DOF maps and
    //      Jacobian graph (rebuildAfterTopologyChange);
    //   2. the solution manager's overlap vectors, overlap Jacobian and
    //      CombineAndScatter manager (resizeMeshDataArraysAfterTopologyChange);
    //   3. the Piro solver + model evaluator -- their cached operators (NOX's
    //      owned Jacobian; the thermal InvertMassMatrixDecorator's mass matrix)
    //      were built on the pre-death map, and the residual/Jacobian fill
    //      combines the rebuilt overlap operator into them via the rebuilt
    //      CombineAndScatter manager. Leaving the cached operators stale makes
    //      that combine index a mismatched map and segfault, so rebuild the
    //      solver stack (reusing the existing Application, whose disc was
    //      rebuilt in step 1) to get fresh operators on the new map.
    // Then re-read the converged solution from the shared STK mesh onto the
    // rebuilt owned maps. STK is the migration bridge: applyElementDeath copied
    // field data onto the clones and the step's converged solution was written
    // back to STK, so getSolutionMV() returns it correctly repartitioned for
    // the new ownership. Without all this the stale parallel partition corrupts
    // residual assembly and detonates the run (~step 992 in the bluff); serial
    // is immune because it has no overlap/CombineAndScatter layer.
    bool topo_changed = false;
    for (auto subdomain = 0; subdomain < num_subdomains_; ++subdomain) {
      if (apps_[subdomain]->topologyChanged()) {
        topo_changed = true;
        break;
      }
    }
    if (topo_changed == true) {
      rebuildAfterTopologyChangeAll();
    }

    // Update IC vecs
    for (auto subdomain = 0; subdomain < num_subdomains_; ++subdomain) {
      setICVecs(next_time, subdomain);
    }

    ++stop;
    current_time += time_step;

    // Guard: a simulation that has eroded every element has nothing left
    // to solve -- handing an empty system to the next step's solvers
    // would fail obscurely. Stop cleanly with a message instead.
    if (countActiveElements() == 0) {
      *fos_ << "\nACE: all elements have died (eroded). "
            << "Stopping the simulation at time " << current_time << ".\n";
      break;
    }

    auto const previous_interval_index = interval_index;
    interval_index                     = find_time_interval_index(event_initial_times_, event_final_times_, current_time);
    auto const in_interval             = is_within_interval(event_initial_times_, event_final_times_, current_time, interval_index);

    // Event intervals carry their own time step. On entering one, switch to it
    // and remember the step in effect outside; on leaving, resume that step
    // rather than growing back from the interval's step by the amplification
    // factor. Adjacent intervals hand over directly.
    if (in_interval == true && interval_index != previous_interval_index) {
      if (previous_interval_index == -1) step_outside_intervals = time_step;
      time_step = event_time_steps_[interval_index];
      *fos_ << "\nINFO: Entering event interval " << interval_index << " with time step " << time_step << '\n';
    } else if (in_interval == false && previous_interval_index != -1) {
      time_step = step_outside_intervals;
      *fos_ << "\nINFO: Leaving event interval " << previous_interval_index << ", resuming time step " << time_step << '\n';
    }

    // Step successful. Try to increase the time step.
    auto const increased_step = std::min(max_time_step_, increase_factor_ * time_step);

    if (increased_step > time_step && in_interval == false) {
      *fos_ << "\nINFO: Increasing step from " << time_step << " to ";
      *fos_ << increased_step << '\n';
      time_step = increased_step;
    } else {
      *fos_ << "\nINFO: Cannot increase step. Using " << time_step << '\n';
    }

  }  // Time-step loop

  return;
}

// Global count of cells still alive by the cell_death element state --
// the same source of truth the coupling loop uses to populate
// death_status_vecs_ (a cell with cell_death = 1 is skipped by the
// scatter regardless of its STK part membership). Reports "alive" when
// no subdomain carries the state, so the all-dead guard never trips on
// configurations without element death.
long long
ACEThermoMechanical::countActiveElements() const
{
  long long local_alive = -1;  // sentinel: no cell_death state found
  for (int subdomain = 0; subdomain < num_subdomains_; ++subdomain) {
    auto& esa = apps_[subdomain]->getStateMgr().getStateArrays().elemStateArrays;
    bool      found = false;
    long long alive = 0;
    for (size_t ws = 0; ws < esa.size(); ++ws) {
      auto it = esa[ws].find("cell_death");
      if (it == esa[ws].end()) continue;
      found           = true;
      auto&     flat  = it->second;
      int const ncell = flat.size();
      for (int c = 0; c < ncell; ++c) {
        if (flat[c] < 0.5) ++alive;
      }
    }
    if (found) {
      local_alive = alive;
      break;
    }
  }

  long long local_found = local_alive >= 0 ? 1 : 0;
  long long any_found   = 0;
  Teuchos::reduceAll(*comm_, Teuchos::REDUCE_MAX, 1, &local_found, &any_found);
  if (any_found == 0) return 1;  // no death machinery anywhere: alive

  long long local_sum  = local_alive >= 0 ? local_alive : 0;
  long long global_sum = 0;
  Teuchos::reduceAll(*comm_, Teuchos::REDUCE_SUM, 1, &local_sum, &global_sum);
  return global_sum;
}

void
ACEThermoMechanical::snapshotStatesInto(SharedStateStore& out) const
{
  out.clear();
  auto  stk_disc = Teuchos::rcp_dynamic_cast<Albany::STKDiscretization>(discs_[0], true);
  auto& bulk     = *stk_disc->getSTKMeshStruct()->bulkData;
  auto& meta     = bulk.mesh_meta_data();

  stk::mesh::Selector const owned = meta.locally_owned_part();
  for (auto* fb : meta.get_fields(stk::topology::ELEMENT_RANK)) {
    auto* field = dynamic_cast<stk::mesh::Field<double>*>(fb);
    if (field == nullptr) continue;
    auto& store = out[field->name()];
    for (auto* bucket : bulk.get_buckets(stk::topology::ELEMENT_RANK, owned & stk::mesh::selectField(*field))) {
      unsigned const ncomp = stk::mesh::field_scalars_per_entity(*field, *bucket);
      if (ncomp == 0) continue;
      // v.assign takes iterators over the bucket, so this needs the raw
      // pointer; taken through the new API's expert accessor.
      auto          fieldData = field->data();
      double const* data      = fieldData.bucket_values(*bucket).pointer();
      for (size_t i = 0; i < bucket->size(); ++i) {
        auto& v = store[bulk.identifier((*bucket)[i])];
        v.assign(data + i * ncomp, data + (i + 1) * ncomp);
      }
    }
  }
}

void
ACEThermoMechanical::restoreStatesFrom(SharedStateStore const& in, bool keep_death) const
{
  auto  stk_disc = Teuchos::rcp_dynamic_cast<Albany::STKDiscretization>(discs_[0], true);
  auto& bulk     = *stk_disc->getSTKMeshStruct()->bulkData;
  auto& meta     = bulk.mesh_meta_data();

  stk::mesh::Selector const owned = meta.locally_owned_part();
  for (auto* fb : meta.get_fields(stk::topology::ELEMENT_RANK)) {
    auto* field = dynamic_cast<stk::mesh::Field<double>*>(fb);
    if (field == nullptr) continue;
    // In an outer death-iteration re-solve, rewind the physics but KEEP the
    // element-death bookkeeping (cell_death / failure_state / failure_modes /
    // death_decay and their _old copies) so deaths committed so far survive the
    // rewind. The substring match catches both the new and _old field names.
    if (keep_death) {
      std::string const& fn = field->name();
      if (fn.find("cell_death") != std::string::npos || fn.find("failure_state") != std::string::npos ||
          fn.find("failure_modes") != std::string::npos || fn.find("death_decay") != std::string::npos)
        continue;
    }
    auto const it = in.find(field->name());
    if (it == in.end()) continue;
    auto const& store = it->second;
    for (auto* bucket : bulk.get_buckets(stk::topology::ELEMENT_RANK, owned & stk::mesh::selectField(*field))) {
      unsigned const ncomp = stk::mesh::field_scalars_per_entity(*field, *bucket);
      if (ncomp == 0) continue;
      // std::copy writes through a pointer, same reasoning as above.
      auto    fieldData = field->data<stk::mesh::ReadWrite>();
      double* data      = fieldData.bucket_values(*bucket).pointer();
      for (size_t i = 0; i < bucket->size(); ++i) {
        auto const vit = store.find(bulk.identifier((*bucket)[i]));
        if (vit == store.end()) continue;
        auto const&  v = vit->second;
        size_t const n = std::min<size_t>(v.size(), ncomp);
        std::copy(v.begin(), v.begin() + n, data + i * ncomp);
      }
    }
  }

  // The Albany-side workset state arrays are views derived from the STK
  // fields at the last workset build; rebuild so they re-read the
  // restored data with the current bucket layout.
  for (auto subdomain = 0; subdomain < num_subdomains_; ++subdomain) {
    discs_[subdomain]->rebuildWorksets();
  }
}

void
ACEThermoMechanical::snapshotSharedMeshStates() const
{
  snapshotStatesInto(pre_step_states_);
}

void
ACEThermoMechanical::snapshotMechStates() const
{
  snapshotStatesInto(pre_mech_states_);
}

void
ACEThermoMechanical::restoreSharedMeshStates() const
{
  restoreStatesFrom(pre_step_states_, /*keep_death=*/false);
}

void
ACEThermoMechanical::restoreMechStates(bool keep_death) const
{
  restoreStatesFrom(pre_mech_states_, keep_death);
}

void
ACEThermoMechanical::populateDeathStatus(int subdomain) const
{
  // Set death status on the mechanical Application for the scatter skip and
  // orphan fix. Read the per-cell cell_death state, which the model sets to 1.0
  // once a cell is fully dead (all integration points failed, or -- under
  // gradual decay -- the fade has reached 0). cell_death is a cell-scalar so
  // there is no qp dimension to skip past. The live element-state arrays are
  // read directly: states persist in the shared STK mesh between solves.
  auto& app = *apps_[subdomain];
  auto& esa = app.getStateMgr().getStateArrays().elemStateArrays;
  app.death_status_vecs_.resize(esa.size());
  for (size_t ws = 0; ws < esa.size(); ++ws) {
    auto it = esa[ws].find("cell_death");
    if (it != esa[ws].end()) {
      auto&     flat      = it->second;
      int const num_cells = flat.size();
      auto      ds        = Teuchos::rcp(new std::vector<double>(num_cells, 0.0));
      for (int c = 0; c < num_cells; ++c) (*ds)[c] = flat[c];
      app.death_status_vecs_[ws] = ds;
    }
  }
  // Capture the fully-dead node DOFs at this instant for the hold-in-place
  // Dirichlet (Application::zeroResidualAtDeadNodes / fixOrphanNodesForElement-
  // Death). Frozen here -- consistent with the death_status_vecs_ scatter
  // snapshot -- so a cell that dies mid-Newton is not pinned until the next
  // solve, matching the scatter skip.
  auto& stk_disc            = static_cast<Albany::STKDiscretization&>(*discs_[subdomain]);
  app.frozen_dead_dof_gids_ = stk_disc.getDeadNodeDOFGids();
}

bool
ACEThermoMechanical::anyCellMidFade(int subdomain) const
{
  // True if any owned cell is part-way through its gradual-death fade
  // (0 < death_decay_old < 1). The outer death iteration must keep re-solving
  // until every committed cell has faded fully (to 0) -- otherwise the step is
  // accepted with cells half-faded and the fade smears across time steps, making
  // the erosion pattern step-size dependent. Instant-death models have no
  // death_decay field, so this is always false for them. Collective (MAX reduce)
  // so the loop's exit decision is identical on every rank.
  auto&     app   = *apps_[subdomain];
  auto&     esa   = app.getStateMgr().getStateArrays().elemStateArrays;
  int       local = 0;
  for (size_t ws = 0; ws < esa.size() && local == 0; ++ws) {
    auto it = esa[ws].find("death_decay_old");
    if (it == esa[ws].end()) continue;
    auto&     fld    = it->second;
    int const ncells = fld.dimension(0);
    int const npts   = fld.dimension(1);
    if (npts <= 0) continue;
    for (int c = 0; c < ncells; ++c) {
      double const d = fld(c, 0);
      if (d > 0.0 && d < 1.0) {
        local = 1;
        break;
      }
    }
  }
  int global = 0;
  Teuchos::reduceAll(*comm_, Teuchos::REDUCE_MAX, 1, &local, &global);
  return global != 0;
}

void
ACEThermoMechanical::globalizeFailed() const
{
  int const lf = failed_ ? 1 : 0;
  int       gf = 0;
  Teuchos::reduceAll(*comm_, Teuchos::REDUCE_MAX, 1, &lf, &gf);
  failed_ = (gf != 0);
}

void
ACEThermoMechanical::reseedMechIC(int subdomain) const
{
  // Nothing to restore before the first solve of the run (no step-start state
  // saved yet); the normal first-step initialization handles that case.
  if (subdomain >= static_cast<int>(step_start_x_.size()) || Teuchos::is_null(step_start_x_[subdomain])) return;

  auto& me = dynamic_cast<Albany::ModelEvaluator&>(*model_evaluators_[subdomain]);

  // Restore the solution + rate vectors to the step-start state.
  Thyra::copy(*step_start_x_[subdomain], this_x_[subdomain].ptr());
  Thyra::copy(*step_start_xdot_[subdomain], this_xdot_[subdomain].ptr());
  Thyra::copy(*step_start_xdotdot_[subdomain], this_xdotdot_[subdomain].ptr());

  // Feed the x and v initial conditions the TrapezoidRule solver reads from the
  // model's nominal values at the start of each evalModel.
  auto nv = me.getNominalValues();
  nv.set_x(this_x_[subdomain]);
  nv.set_x_dot(this_xdot_[subdomain]);
  me.setNominalValues(nv);

  auto& app = *apps_[subdomain];
  app.setX(this_x_[subdomain]);
  app.setXdot(this_xdot_[subdomain]);
  app.setXdotdot(this_xdotdot_[subdomain]);

  // The acceleration IC is read by the solver directly from the transient
  // decorator's live x_dotdot buffer (not from nominal values), so overwrite it
  // too -- this is what clears a diverged re-solve's poisoned acceleration.
  if (mechanical_solver_ == MechanicalSolver::Newmark) {
    auto& piro_tr = dynamic_cast<Piro::NewmarkSolver<ST>&>(*solvers_[subdomain]);
    auto  a_buf   = Teuchos::rcp_const_cast<Thyra_Vector>(piro_tr.getDecorator()->get_x_dotdot());
    if (Teuchos::nonnull(a_buf)) Thyra::copy(*this_xdotdot_[subdomain], a_buf.ptr());
  }
}

void
ACEThermoMechanical::AdvanceThermalDynamics(
    int const    subdomain,
    bool const   is_initial_state,
    double const current_time,
    double const next_time,
    double const time_step) const
{
  failed_ = false;

  // Re-sync this subdomain's discretization to the shared STK mesh.
  // The mechanical phase erodes cells, mutating the shared BulkData:
  // process_killed_elements + modification_end reallocate STK bucket
  // storage. Only the eroding app's own discretization is rebuilt at
  // that point (Application::applyDeathToActivePart); the thermal
  // discretization still holds worksets whose cached coordinate
  // pointers now dangle. Rebuilding here re-reads geometry and
  // connectivity from the current shared mesh -- and drops eroded
  // cells from the thermal worksets -- before the thermal solve runs.
  discs_[subdomain]->rebuildWorksets();

  // Solve for each subdomain
  Thyra::ResponseOnlyModelEvaluatorBase<ST>& solver = *(solvers_[subdomain]);

  Piro::TempusSolver<ST>& piro_tempus_solver = dynamic_cast<Piro::TempusSolver<ST>&>(solver);

  piro_tempus_solver.setStartTime(current_time);
  piro_tempus_solver.setFinalTime(next_time);
  piro_tempus_solver.setInitTimeStep(time_step);

  std::string const delim(72, '=');
  *fos_ << "Initial time       :" << current_time << '\n';
  *fos_ << "Final time         :" << next_time << '\n';
  *fos_ << "Time step          :" << time_step << '\n';
  *fos_ << delim << std::endl;

  Thyra_ModelEvaluator::InArgs<ST>  in_args  = solver.createInArgs();
  Thyra_ModelEvaluator::OutArgs<ST> out_args = solver.createOutArgs();

  auto& me = dynamic_cast<Albany::ModelEvaluator&>(*model_evaluators_[subdomain]);

  // Keep the model evaluator's stored time in sync (the Schwarz solver
  // does the same). An explicit stepper's f(x, t) request arrives with
  // x_dot null, so evalModelImpl classifies the fill as non-dynamic and
  // falls back to this stored value -- without it, time-dependent
  // Dirichlet BCs are evaluated at t = 0 for the whole run.
  me.setCurrentTime(current_time);

  // Seed Tempus with the previous coupling step's converged state, as
  // the mechanical advance does. Besides the warm start, setInitialState
  // rebuilds the Tempus solution history, which also resets the
  // integrator's stepper-failure counters: without this, one failed
  // solve latches the persistent integrator into instant failure on
  // every subsequent attempt, defeating the coupling loop's step
  // reduction.
  if (Teuchos::nonnull(this_x_[subdomain])) {
    auto ic_x    = Thyra::createMember(me.get_x_space());
    auto ic_xdot = Thyra::createMember(me.get_x_space());
    Thyra::copy(*this_x_[subdomain], ic_x.ptr());
    Thyra::copy(*this_xdot_[subdomain], ic_xdot.ptr());
    piro_tempus_solver.setInitialState(current_time, ic_x, ic_xdot);
  }

  Teuchos::RCP<Tempus::SolutionHistory<ST>> solution_history;
  Teuchos::RCP<Tempus::SolutionState<ST>>   current_state;

  solver.evalModel(in_args, out_args);

  // Allocate current solution vectors
  this_x_[subdomain]    = Thyra::createMember(me.get_x_space());
  this_xdot_[subdomain] = Thyra::createMember(me.get_x_space());

  // Check whether solver did OK.
  auto const status = piro_tempus_solver.getTempusIntegratorStatus();

  if (status == Tempus::Status::FAILED) {
    *fos_ << "\nINFO: Unable to solve Thermal problem for subdomain " << subdomain << '\n';
    failed_ = true;
    return;
  }

  // If solver is OK, extract solution

  solution_history = piro_tempus_solver.getSolutionHistory();
  current_state    = solution_history->getCurrentState();

  Thyra::copy(*current_state->getX(), this_x_[subdomain].ptr());
  Thyra::copy(*current_state->getXDot(), this_xdot_[subdomain].ptr());

  // Write solution back to model evaluator, app, and discretization
  // so the next time step starts from this solution (warm start).
  {
    auto nv = me.getNominalValues();
    nv.set_x(this_x_[subdomain]);
    nv.set_x_dot(this_xdot_[subdomain]);
    me.setNominalValues(nv);
  }
  auto& app = *apps_[subdomain];
  app.setX(this_x_[subdomain]);
  app.setXdot(this_xdot_[subdomain]);
  app.getDiscretization()->writeSolutionToMeshDatabase(
      *this_x_[subdomain], *this_xdot_[subdomain], next_time);

  failed_ = false;
}

void
ACEThermoMechanical::AdvanceMechanicalDynamics(
    int const    subdomain,
    bool const   is_initial_state,
    double const current_time,
    double const next_time,
    double const time_step,
    bool const   death_resolve) const
{
  failed_ = false;

  // Quasi-static preload: a negative analysis time marks the preload phase
  // (t < 0 ramps the loads up to their full value at t = 0). During preload
  // the mechanical subdomain is solved quasi-statically -- the rate/inertia
  // terms are dropped -- so a slowly ramped body force settles to static
  // equilibrium without exciting the dynamic transient (and without the
  // from-zero-stress Newton path overshooting into spurious tension). The
  // thermal subdomain is NOT gated, so it keeps integrating in real time and
  // spins up over the same window. At t >= 0 the gate clears and the normal
  // dynamic schedule resumes. The flag lives on the mechanical Application,
  // so only this coupled solver ever activates it.
  //
  // An outer death-iteration re-solve is NOT quasi-static: for a gravity-driven
  // eroding body, once a softening front frees a block there is no static
  // equilibrium, so a quasi-static tangent is singular. The dynamic tangent
  // (4/dt^2) M + sum(decay * K) stays SPD for any decay (the mass term keeps a
  // detached block at finite acceleration), so the re-solve replays the same
  // dynamic window with softer material. Inertia is dropped only for the preload.
  apps_[subdomain]->setSuppressDynamics(current_time < 0.0);

  // No time shift: both mechanical solvers now carry global coupling time
  // directly. Tempus is told setStartTime/setFinalTime each step; the Trapezoid
  // path likewise retargets its window to [current_time, next_time] below (Piro
  // TrapezoidRuleSolver::setStartTime/setFinalTime). So workset.current_time is
  // the true simulation time -- the preload Expression body force (ramped in t)
  // and the mechanical model's sea-level/ocean-exposure/ice-saturation lookups
  // all see the correct time. (Previously the Trapezoid ran a fixed local
  // [0, dt] window and a preload-only shift papered over the body force, which
  // left the sea level frozen at its initial value for the whole run.)
  apps_[subdomain]->setTimeShift(0.0);

  // Disable the mechanical app's solution-observer Exodus output during the
  // solve. The observer fires inside evalModel at the integrator's LOCAL times
  // (0..dt) -- so it writes ~2 frames PER STEP (defeating the Exodus Write
  // Interval) AND, during the t<0 preload, frames where the body force is still
  // ramping that masquerade (via monotonicTimeLabel) as an under-stressed
  // production start. doDynamicInitialOutput is the intended writer: one frame
  // per output stop at the true coupling time, gated by do_outputs_ (which is
  // forced false for current_time<0, so preload is skipped). exoOutput gates the
  // observer write (Albany_STKDiscretization::writeSolutionToFile);
  // doDynamicInitialOutput toggles it true only around its own write.
  stk_mesh_structs_[subdomain]->exoOutput = false;

  // Solve for each subdomain
  Thyra::ResponseOnlyModelEvaluatorBase<ST>& solver = *(solvers_[subdomain]);

  if (mechanical_solver_ == MechanicalSolver::Tempus) {
    auto& piro_tempus_solver = dynamic_cast<Piro::TempusSolver<ST>&>(solver);
    piro_tempus_solver.setStartTime(current_time);
    piro_tempus_solver.setFinalTime(next_time);
    piro_tempus_solver.setInitTimeStep(time_step);

    std::string const delim(72, '=');
    *fos_ << "Initial time       :" << current_time << '\n';
    *fos_ << "Final time         :" << next_time << '\n';
    *fos_ << "Time step          :" << time_step << '\n';
    *fos_ << delim << std::endl;

    Thyra_ModelEvaluator::InArgs<ST>  in_args  = solver.createInArgs();
    Thyra_ModelEvaluator::OutArgs<ST> out_args = solver.createOutArgs();

    auto& me = dynamic_cast<Albany::ModelEvaluator&>(*model_evaluators_[subdomain]);

    // Keep the stored time in sync; see the thermal advance above.
    me.setCurrentTime(next_time);

    // Seed Tempus with the previous coupling step's converged state. On
    // step 0 this_x_[subdomain] is null, so we let Tempus's evalModelImpl
    // fall back to the model's nominal values (the simulation IC). On
    // subsequent steps we override that fallback via setInitialState,
    // which both initializes Tempus's solution history at current_time
    // and flips initial_state_reset_ so the nominal-values re-read is
    // skipped. Going through this_*_ (not STK / setICVecs) keeps the
    // handoff format-agnostic — we own the vectors directly.
    if (Teuchos::nonnull(this_x_[subdomain])) {
      auto ic_x       = Thyra::createMember(me.get_x_space());
      auto ic_xdot    = Thyra::createMember(me.get_x_space());
      auto ic_xdotdot = Thyra::createMember(me.get_x_space());
      Thyra::copy(*this_x_[subdomain],       ic_x.ptr());
      Thyra::copy(*this_xdot_[subdomain],    ic_xdot.ptr());
      Thyra::copy(*this_xdotdot_[subdomain], ic_xdotdot.ptr());
      piro_tempus_solver.setInitialState(current_time, ic_x, ic_xdot, ic_xdotdot);
    }

    Teuchos::RCP<Tempus::SolutionHistory<ST>> solution_history;
    Teuchos::RCP<Tempus::SolutionState<ST>>   current_state;

    solver.evalModel(in_args, out_args);

    // Allocate current solution vectors
    this_x_[subdomain]       = Thyra::createMember(me.get_x_space());
    this_xdot_[subdomain]    = Thyra::createMember(me.get_x_space());
    this_xdotdot_[subdomain] = Thyra::createMember(me.get_x_space());

    // Check whether solver did OK.
    auto const status = piro_tempus_solver.getTempusIntegratorStatus();

    if (status == Tempus::Status::FAILED) {
      *fos_ << "\nINFO: Unable to solve Mechanical problem for subdomain " << subdomain << '\n';
      failed_ = true;
      return;
    }
    // If solver is OK, extract solution

    solution_history = piro_tempus_solver.getSolutionHistory();
    current_state    = solution_history->getCurrentState();

    Thyra::copy(*current_state->getX(), this_x_[subdomain].ptr());
    Thyra::copy(*current_state->getXDot(), this_xdot_[subdomain].ptr());
    Thyra::copy(*current_state->getXDotDot(), this_xdotdot_[subdomain].ptr());

    // Zero velocity/acceleration on fully-dead (eroded) nodes before this
    // state warm-starts the next step, so a calved block's velocity cannot
    // drive a linearly growing acceleration that eventually breaks the solve.
    zeroDeadNodeRates(subdomain);

    // Match Piro::TrapezoidRuleSolver's "Initial Velocity = " print so the
    // external monitoring tooling sees the same string from both paths.
    *fos_ << "Initial Velocity = " << Thyra::norm_2(*this_xdot_[subdomain]) << '\n';

  } else if (mechanical_solver_ == MechanicalSolver::Newmark) {
    auto&             piro_tr_solver = dynamic_cast<Piro::NewmarkSolver<ST>&>(solver);
    auto& me = dynamic_cast<Albany::ModelEvaluator&>(*model_evaluators_[subdomain]);

    // Retarget the integration window to this coupling step's global time span.
    // numTimeSteps was fixed to 1 at setup, so delta_t = next_time - current_time
    // (= time_step) and the model sees true simulation time through InArgs::set_t
    // -- which is what makes the sea-level/ocean-exposure lookups correct. The
    // dynamics depend only on delta_t, so moving the window origin off zero does
    // not change the integration.
    piro_tr_solver.setStartTime(current_time);
    piro_tr_solver.setFinalTime(next_time);

    std::string const delim(72, '=');
    *fos_ << "Initial time       :" << current_time << '\n';
    *fos_ << "Final time         :" << next_time << '\n';
    *fos_ << "Time step          :" << time_step << '\n';
    *fos_ << delim << std::endl;
    // Disable initial acceleration solve unless in initial time-step. An outer
    // death-iteration re-solve (death_resolve) always disables it too: the
    // acceleration IC comes from the step-start snapshot (reseedMechIC), not the
    // heuristic, and re-running it on every re-solve of a first-step cascade is
    // wasteful and a source of transient noise. This should speed up code by ~2x.
    // A restart is never an initial state in this sense either: the restart
    // file supplies x, v AND a, so re-deriving the acceleration (or re-solving
    // for static equilibrium) discards the acceleration that was read and
    // starts the continuation on a different dynamic trajectory than the run
    // being continued.
    if (current_time != initial_time_ || death_resolve || restarted_) {
      piro_tr_solver.disableCalcInitAccel();
      piro_tr_solver.disableStaticInitSolve();
    } else if (static_equilibrium_init_ == true) {
      // Replace the initial-acceleration heuristic with a static solve:
      // start from K x = f equilibrium with v = a = 0. First coupling
      // step only — subsequent steps must propagate the dynamics.
      piro_tr_solver.enableStaticInitSolve();
    }

    Thyra_ModelEvaluator::InArgs<ST>  in_args  = solver.createInArgs();
    Thyra_ModelEvaluator::OutArgs<ST> out_args = solver.createOutArgs();

    // Request the solution as response num_g (the extra response slot
    // that TrapezoidRuleSolver adds for the solution vector).
    auto const num_g = solver.Ng() - 1;
    auto       gx_out = Thyra::createMember(solver.get_g_space(num_g));
    out_args.set_g(num_g, gx_out);

    // The TrapezoidRule solver fires the solution observer twice during this
    // evalModel -- once on the initial condition (before the Newton solve) and
    // once on the completed step. Element death must advance only on the
    // completed-step firing, so skip the first (see setDeathPassCountdown). Reset
    // every solve, including each outer-death-iteration re-solve.
    apps_[subdomain]->setDeathPassCountdown(1);

    // Wrap evalModel so that a thrown NOX runtime error (e.g.
    // "NOX::Direction::Newton::compute - Unable to solve Newton system"
    // when Rescue Bad Newton Solve is off and GMRES diverges) maps to a
    // graceful step-cut instead of an MPI-wide std::terminate.
    try {
      solver.evalModel(in_args, out_args);
    } catch (std::exception const& e) {
      *fos_ << "\nINFO: Mechanical solver threw — treating as failed: " << e.what() << '\n';
      failed_ = true;
    }

    // Check whether solver did OK (only when evalModel did not throw; a thrown
    // solve leaves the NOX solver state unusable).
    if (failed_ == false) {
      auto&      tr_nox_solver              = *(piro_tr_solver.getNOXSolver());
      auto&      thyra_nox_nonlinear_solver = *(tr_nox_solver.getSolver());
      auto&      const_nox_generic_solver   = *(thyra_nox_nonlinear_solver.getNOXSolver());
      auto&      nox_generic_solver         = const_cast<NOX::Solver::Generic&>(const_nox_generic_solver);
      auto const status                     = nox_generic_solver.getStatus();
      if (status == NOX::StatusTest::Failed) {
        *fos_ << "\nINFO: Unable to solve Mechanical problem for subdomain " << subdomain << '\n';
        failed_ = true;
      }
    }

    // Make the failure a GLOBAL decision BEFORE the early return: with Rescue Bad
    // Newton Solve off a linear-solve failure can throw on only some ranks, and
    // zeroDeadNodeRates + the solution extraction below are collective. If some
    // ranks return here while the rest run those collectives, the ranks that
    // reach them deadlock. Globalizing here makes all ranks skip (on failure) or
    // all run (on success) the remainder together.
    globalizeFailed();
    if (failed_ == true) return;

    // Obtain the solution from the response and time derivatives from
    // the decorator.  Note: tr_decorator.get_x() returns the predictor,
    // not the solved solution.  The solved x is in gx_out (response num_g).
    auto& tr_decorator = *(piro_tr_solver.getDecorator());
    auto  xdot_rcp     = tr_decorator.get_x_dot();
    auto  xdotdot_rcp  = tr_decorator.get_x_dotdot();

    this_x_[subdomain]       = Thyra::createMember(me.get_x_space());
    this_xdot_[subdomain]    = Thyra::createMember(me.get_x_space());
    this_xdotdot_[subdomain] = Thyra::createMember(me.get_x_space());

    Thyra::copy(*gx_out, this_x_[subdomain].ptr());
    Thyra::copy(*xdot_rcp, this_xdot_[subdomain].ptr());
    Thyra::copy(*xdotdot_rcp, this_xdotdot_[subdomain].ptr());

    // Zero velocity/acceleration on fully-dead (eroded) nodes before this
    // state warm-starts the next step (see zeroDeadNodeRates).
    zeroDeadNodeRates(subdomain);

    // Write solution back to model evaluator, app, and discretization
    // so the next time step starts from this solution (warm start).
    {
      auto nv = me.getNominalValues();
      nv.set_x(this_x_[subdomain]);
      nv.set_x_dot(this_xdot_[subdomain]);
      me.setNominalValues(nv);
    }
    auto& app = *apps_[subdomain];
    app.setX(this_x_[subdomain]);
    app.setXdot(this_xdot_[subdomain]);
    app.setXdotdot(this_xdotdot_[subdomain]);
    app.getDiscretization()->writeSolutionToMeshDatabase(
        *this_x_[subdomain], *this_xdot_[subdomain], *this_xdotdot_[subdomain], next_time);

    // Element death is handled inside J2Erosion::operator() via the
    // failure_state field.  Elements marked as failed in a previous step
    // get near-zero stiffness (residual elastic modulus) on subsequent
    // steps, effectively removing them from the structural response
    // without modifying STK parts or invalidating the bucket structure.
  } else {
    ALBANY_ABORT("Unknown time integrator for mechanics. Only Tempus and Piro Trapezoid Rule or Newmark supported.");
  }

  failed_ = false;
}

void
ACEThermoMechanical::setExplicitUpdateInitialGuessForCoupling(ST const current_time, ST const time_step) const
{
  // do an explicit update to form the initial guess for the schwarz
  // iteration
  for (auto subdomain = 0; subdomain < num_subdomains_; ++subdomain) {
    auto& app = *apps_[subdomain];

    Thyra_Vector& ic_x       = *ics_x_[subdomain];
    Thyra_Vector& ic_xdot    = *ics_xdot_[subdomain];
    Thyra_Vector& ic_xdotdot = *ics_xdotdot_[subdomain];

    auto& me = dynamic_cast<Albany::ModelEvaluator&>(*model_evaluators_[subdomain]);
    if (current_time == 0) {
      this_x_[subdomain]       = Thyra::createMember(me.get_x_space());
      this_xdot_[subdomain]    = Thyra::createMember(me.get_x_space());
      this_xdotdot_[subdomain] = Thyra::createMember(me.get_x_space());
    }

    const ST aConst = time_step * time_step / 2.0;
    Thyra::V_StVpStV(this_x_[subdomain].ptr(), time_step, ic_xdot, aConst, ic_xdotdot);
    Thyra::Vp_V(this_x_[subdomain].ptr(), ic_x, 1.0);

    // This is the initial guess that I want to apply to the subdomains before
    // the schwarz solver starts
    auto x_rcp       = this_x_[subdomain];
    auto xdot_rcp    = this_xdot_[subdomain];
    auto xdotdot_rcp = this_xdotdot_[subdomain];

    // setting x, xdot and xdotdot in the albany application
    app.setX(x_rcp);
    app.setXdot(xdot_rcp);
    app.setXdotdot(xdotdot_rcp);

    // in order to get the Schwarz boundary conditions right, we need to set the
    // state in the discretization - IKT FIXME: may not be relevant for ACE coupling
    Teuchos::RCP<Albany::AbstractDiscretization> const& app_disc = app.getDiscretization();

    app_disc->writeSolutionToMeshDatabase(*x_rcp, *xdot_rcp, *xdotdot_rcp, current_time);
  }
}

void
ACEThermoMechanical::setICVecs(ST const time, int const subdomain) const
{
  auto const prob_type       = prob_types_[subdomain];
  auto const is_initial_time = time <= initial_time_ + initial_time_step_;

  if (is_initial_time == true) {
    // initial time-step: get initial solution from nominalValues in ME
    auto&       me = dynamic_cast<Albany::ModelEvaluator&>(*model_evaluators_[subdomain]);
    auto const& nv = me.getNominalValues();

    ics_x_[subdomain] = Thyra::createMember(me.get_x_space());
    Thyra::copy(*(nv.get_x()), ics_x_[subdomain].ptr());

    ics_xdot_[subdomain] = Thyra::createMember(me.get_x_space());
    Thyra::copy(*(nv.get_x_dot()), ics_xdot_[subdomain].ptr());

    if (prob_type == MECHANICAL) {
      ics_xdotdot_[subdomain] = Thyra::createMember(me.get_x_space());
      Thyra::copy(*(nv.get_x_dot_dot()), ics_xdotdot_[subdomain].ptr());
      auto nrm = norm_2(*ics_xdotdot_[subdomain]);
    }
  }

  else {
    // subsequent time steps: update ic vecs based on fields in stk discretization
    auto& abs_disc = *discs_[subdomain];
    auto& stk_disc = static_cast<Albany::STKDiscretization&>(abs_disc);

    auto x_mv = stk_disc.getSolutionMV();

    // Update ics_x_ and its time-derivatives
    ics_x_[subdomain] = Thyra::createMember(x_mv->col(0)->space());
    Thyra::copy(*x_mv->col(0), ics_x_[subdomain].ptr());

    ics_xdot_[subdomain] = Thyra::createMember(x_mv->col(1)->space());
    Thyra::copy(*x_mv->col(1), ics_xdot_[subdomain].ptr());

    if (prob_type == MECHANICAL) {
      ics_xdotdot_[subdomain] = Thyra::createMember(x_mv->col(2)->space());
      Thyra::copy(*x_mv->col(2), ics_xdotdot_[subdomain].ptr());
      auto nrm = norm_2(*ics_xdotdot_[subdomain]);
    }
  }
}

void
ACEThermoMechanical::zeroDeadNodeRates(int const subdomain) const
{
  // Erosion can detach a block that then carries a large velocity. Once its
  // cells are all dead the node is decoupled, but the dynamic (trapezoid)
  // integrator keeps advancing the frozen DOF, growing its acceleration
  // linearly with the step count until the inertial residual breaks the
  // mechanical solve. Hold velocity and acceleration at zero on every node
  // whose incident cells are all dead -- dead material carries no momentum.
  // This must act on this_xdot_/this_xdotdot_, the vectors that warm-start the
  // next step's solve (see AdvanceMechanicalDynamics: the handoff goes through
  // this_*_, not setICVecs). Map the dead nodes' global DOF ids through the
  // vector's own indexer and zero only valid local slots: bounds-safe, and
  // immune to both DBC elimination (which shrinks the reduced solution vector)
  // and the deck-dependent solution field name.
  if (Teuchos::is_null(this_xdot_[subdomain])) return;
  auto& abs_disc = *discs_[subdomain];
  auto& stk_disc = static_cast<Albany::STKDiscretization&>(abs_disc);
  auto const dead_dof_gids = stk_disc.getDeadNodeDOFGids();
  // createGlobalLocalIndexer below builds a Tpetra directory (a collective), so
  // the early-out on "no dead nodes" must be a GLOBAL decision: a rank that owns
  // no dead node would otherwise return while the ranks that do enter the
  // collective, deadlocking. Return only when NO rank has any dead node; when
  // some do, every rank builds the indexer (its local zeroing loop is just empty).
  int const local_has_dead = dead_dof_gids.empty() ? 0 : 1;
  int       global_has_dead = 0;
  Teuchos::reduceAll(*comm_, Teuchos::REDUCE_MAX, 1, &local_has_dead, &global_has_dead);
  if (global_has_dead == 0) return;

  auto       sol_indexer  = Albany::createGlobalLocalIndexer(this_xdot_[subdomain]->space());
  auto       xdot_data    = Albany::getNonconstLocalData(this_xdot_[subdomain]);
  auto       xdotdot_data = Albany::getNonconstLocalData(this_xdotdot_[subdomain]);
  auto const n_local      = static_cast<LO>(xdot_data.size());
  for (GO const g : dead_dof_gids) {
    LO const lid = sol_indexer->getLocalElement(g);
    if (lid >= 0 && lid < n_local) {
      xdot_data[lid]    = 0.0;
      xdotdot_data[lid] = 0.0;
    }
  }
}

void
ACEThermoMechanical::doQuasistaticOutput(ST const time) const
{
  for (auto subdomain = 0; subdomain < num_subdomains_; ++subdomain) {
    if (do_outputs_[subdomain] == true) {
      auto& stk_mesh_struct = *stk_mesh_structs_[subdomain];

      stk_mesh_struct.exoOutputInterval = 1;
      stk_mesh_struct.exoOutput         = true;

      auto& abs_disc = *discs_[subdomain];
      auto& stk_disc = static_cast<Albany::STKDiscretization&>(abs_disc);

      // Do not dereference this RCP. Leads to SEGFAULT (!?)
      auto x_mv_rcp = stk_disc.getSolutionMV();
      stk_disc.writeSolutionMV(*x_mv_rcp, time);
      stk_mesh_struct.exoOutput = false;
    }
  }
}

void
ACEThermoMechanical::doDynamicInitialOutput(ST const time, int const subdomain) const
{
  if (do_outputs_[subdomain] == false) return;

  // M4: single coupled output. Only the mechanical subdomain writes the
  // Exodus file (it solves last, so its snapshot has the fully updated
  // coupled state). The thermal subdomain has no output broker anyway
  // (createPersistentApps removed its "Exodus Output File Name"); this
  // early return also guards against do_outputs_ being forced true.
  if (prob_types_[subdomain] != MECHANICAL) return;

  // Project the saved quadrature-point states to nodal fields before writing.
  // The mechanical "Project IP to Nodal Field" response never runs (see
  // createPersistentApps), so without this the proj_nodal_* fields are zero.
  // Gated implicitly by the do_outputs_ early return above, so the projection
  // solve only runs on frames that are actually written.
  if (subdomain < static_cast<int>(projectors_.size())) {
    for (auto const& projector : projectors_[subdomain]) projector->project(time);
  }

  auto const xMV_rcp         = apps_[subdomain]->getAdaptSolMgr()->getOverlappedSolution();
  auto&      abs_disc        = *discs_[subdomain];
  auto&      stk_disc        = static_cast<Albany::STKDiscretization&>(abs_disc);
  auto&      stk_mesh_struct = *stk_mesh_structs_[subdomain];

  stk_mesh_struct.exoOutputInterval = 1;
  stk_mesh_struct.exoOutput         = true;
  stk_disc.writeSolutionMV(*xMV_rcp, time, true);
  stk_mesh_struct.exoOutput = false;
}

// Sequential ThermoMechanical coupling loop, quasistatic
void
ACEThermoMechanical::ThermoMechanicalLoopQuasistatics() const
{
  // IKT 6/5/2020: not implemented for now.
}

}  // namespace LCM
