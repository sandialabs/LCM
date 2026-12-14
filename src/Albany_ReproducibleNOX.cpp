#include "Albany_ReproducibleNOX.hpp"

#include <cmath>
#include <limits>
#include <vector>

#include "Albany_ExactSum.hpp"
#include "Albany_Macros.hpp"
#include "Albany_ThyraUtils.hpp"
#include "NOX_Abstract_Group.H"
#include "NOX_MeritFunction_SumOfSquares.H"
#include "NOX_Solver_Generic.H"
#include "NOX_Thyra_Vector.H"
#include "NOX_Utils.H"
#include "Teuchos_CommHelpers.hpp"

namespace Albany {

double
reproducibleNorm(NOX::Abstract::Vector const& v, NOX::Abstract::Vector::NormType const type)
{
  auto const* nox_thyra = dynamic_cast<NOX::Thyra::Vector const*>(&v);
  ALBANY_ASSERT(nox_thyra != nullptr, "Reproducible Assembly: NOX vector is not a NOX::Thyra::Vector.");
  auto const thyra = nox_thyra->getThyraRCPVector();
  auto const data  = getLocalData(thyra);
  auto const comm  = getComm(thyra->space());

  // Non-finite entries, and the largest finite magnitude. Both reductions are
  // exact, so the same on any partition.
  int    local_flags[2] = {0, 0};  // has NaN, has infinity
  double local_max      = 0.0;
  for (auto const x : data) {
    if (std::isnan(x)) {
      local_flags[0] = 1;
    } else if (std::isinf(x)) {
      local_flags[1] = 1;
    } else {
      local_max = std::max(local_max, std::fabs(x));
    }
  }
  int    flags[2] = {0, 0};
  double max_abs  = 0.0;
  Teuchos::reduceAll<int, int>(*comm, Teuchos::REDUCE_MAX, 2, local_flags, flags);
  Teuchos::reduceAll<int, double>(*comm, Teuchos::REDUCE_MAX, 1, &local_max, &max_abs);
  if (flags[0] != 0) return std::numeric_limits<double>::quiet_NaN();
  if (flags[1] != 0) return std::numeric_limits<double>::infinity();
  if (type == NOX::Abstract::Vector::MaxNorm || max_abs == 0.0) return max_abs;

  // Scale by a power of two so that the largest magnitude is in [0.5, 1).
  // The scaling is exact, and keeps the terms well inside ExactSum's range.
  int exponent = 0;
  std::frexp(max_abs, &exponent);
  std::vector<double> terms(data.size());
  for (std::size_t i = 0; i < terms.size(); ++i) {
    double const y = std::ldexp(std::fabs(data[i]), -exponent);
    terms[i]       = (type == NOX::Abstract::Vector::TwoNorm) ? y * y : y;
  }
  double const sum = ExactSum::sumAll(*comm, Teuchos::ArrayView<double const>(terms.data(), terms.size()));
  return (type == NOX::Abstract::Vector::TwoNorm) ? std::ldexp(std::sqrt(sum), exponent) : std::ldexp(sum, exponent);
}

ReproducibleNormFTest::ReproducibleNormFTest(
    Kind const                            kind,
    double const                          tolerance,
    NOX::Abstract::Vector::NormType const norm_type,
    bool const                            scale_by_length,
    bool const                            check_x)
    : kind_(kind), tolerance_(tolerance), norm_type_(norm_type), scale_by_length_(scale_by_length), check_x_(check_x)
{
}

NOX::StatusTest::StatusType
ReproducibleNormFTest::checkStatus(NOX::Solver::Generic const& problem, NOX::StatusTest::CheckType const check_type)
{
  if (check_type == NOX::StatusTest::None) {
    // A relative test still needs the initial norm.
    if (kind_ == Kind::Relative && problem.getNumIterations() == 0) {
      norm_0_ = reproducibleNorm(problem.getSolutionGroup().getF(), norm_type_);
      if (scale_by_length_) norm_0_ /= std::sqrt(static_cast<double>(problem.getSolutionGroup().getF().length()));
    }
    norm_   = -1.0;
    status_ = NOX::StatusTest::Unevaluated;
    return status_;
  }
  auto const& grp = problem.getSolutionGroup();
  auto const& vec = check_x_ ? grp.getX() : grp.getF();
  norm_           = reproducibleNorm(vec, norm_type_);
  if (scale_by_length_) norm_ /= std::sqrt(static_cast<double>(vec.length()));
  switch (kind_) {
    case Kind::Absolute: status_ = (norm_ < tolerance_) ? NOX::StatusTest::Converged : NOX::StatusTest::Unconverged; break;
    case Kind::Relative:
      if (problem.getNumIterations() == 0) norm_0_ = norm_;
      status_ = (norm_ < tolerance_ * norm_0_) ? NOX::StatusTest::Converged : NOX::StatusTest::Unconverged;
      break;
    case Kind::Finite: status_ = std::isfinite(norm_) ? NOX::StatusTest::Unconverged : NOX::StatusTest::Failed; break;
  }
  return status_;
}

std::ostream&
ReproducibleNormFTest::print(std::ostream& stream, int const indent) const
{
  for (int j = 0; j < indent; ++j) stream << ' ';
  stream << status_;
  switch (kind_) {
    case Kind::Absolute: stream << "F-Norm = " << NOX::Utils::sciformat(norm_, 3) << " < " << NOX::Utils::sciformat(tolerance_, 3); break;
    case Kind::Relative:
      stream << "F-Norm = " << NOX::Utils::sciformat(norm_, 3) << " < " << NOX::Utils::sciformat(tolerance_ * norm_0_, 3) << " (relative)";
      break;
    case Kind::Finite: stream << "Finite Number Check = " << NOX::Utils::sciformat(norm_, 3); break;
  }
  stream << " [reproducible]\n";
  return stream;
}

ReproducibleMeritFunction::ReproducibleMeritFunction()
    : sum_of_squares_(Teuchos::rcp(new NOX::MeritFunction::SumOfSquares(Teuchos::rcp(new NOX::Utils()))))
{
}

double
ReproducibleMeritFunction::computef(NOX::Abstract::Group const& grp) const
{
  ALBANY_ASSERT(grp.isF(), "ReproducibleMeritFunction::computef: F has not been computed.");
  double const norm = reproducibleNorm(grp.getF(), NOX::Abstract::Vector::TwoNorm);
  return 0.5 * norm * norm;
}

void
ReproducibleMeritFunction::computeGradient(NOX::Abstract::Group const& group, NOX::Abstract::Vector& result) const
{
  sum_of_squares_->computeGradient(group, result);
}

double
ReproducibleMeritFunction::computeSlope(NOX::Abstract::Vector const& dir, NOX::Abstract::Group const& grp) const
{
  return sum_of_squares_->computeSlope(dir, grp);
}

double
ReproducibleMeritFunction::computeQuadraticModel(NOX::Abstract::Vector const& dir, NOX::Abstract::Group const& grp) const
{
  return sum_of_squares_->computeQuadraticModel(dir, grp);
}

void
ReproducibleMeritFunction::computeQuadraticMinimizer(NOX::Abstract::Group const& grp, NOX::Abstract::Vector& result) const
{
  sum_of_squares_->computeQuadraticMinimizer(grp, result);
}

namespace {

NOX::Abstract::Vector::NormType
normTypeOf(Teuchos::ParameterList& p)
{
  std::string const name = p.get<std::string>("Norm Type", "Two Norm");
  if (name == "Two Norm") return NOX::Abstract::Vector::TwoNorm;
  if (name == "One Norm") return NOX::Abstract::Vector::OneNorm;
  if (name == "Max Norm") return NOX::Abstract::Vector::MaxNorm;
  ALBANY_ABORT("Reproducible Assembly: unknown NOX Norm Type '" << name << "'.");
}

void
rewriteStatusTest(Teuchos::ParameterList& t)
{
  using Kind              = ReproducibleNormFTest::Kind;
  std::string const type  = t.get<std::string>("Test Type");
  Teuchos::RCP<NOX::StatusTest::Generic> test;
  if (type == "Combo") {
    int const n = t.get<int>("Number of Tests");
    for (int i = 0; i < n; ++i) rewriteStatusTest(t.sublist("Test " + std::to_string(i)));
    return;
  } else if (type == "NormF") {
    ALBANY_ASSERT(
        t.get<std::string>("Scale Type", "Unscaled") == "Unscaled",
        "Reproducible Assembly: NOX NormF test with Scale Type other than Unscaled is not supported.");
    ALBANY_ASSERT(
        !t.isParameter("Initial Guess"), "Reproducible Assembly: NOX NormF test with an Initial Guess is not supported.");
    test = Teuchos::rcp(new ReproducibleNormFTest(Kind::Absolute, t.get<double>("Tolerance", 1.0e-8), normTypeOf(t), false, false));
  } else if (type == "RelativeNormF") {
    test = Teuchos::rcp(new ReproducibleNormFTest(
        Kind::Relative, t.get<double>("Tolerance", 1.0e-8), normTypeOf(t), t.get<bool>("Scale Norms by Length", false), false));
  } else if (type == "FiniteValue") {
    bool const check_x = t.get<std::string>("Vector Type", "F Vector") == "Solution Vector";
    test               = Teuchos::rcp(new ReproducibleNormFTest(Kind::Finite, 0.0, normTypeOf(t), false, check_x));
  } else if (type == "MaxIters" || type == "NStep" || type == "User Defined") {
    return;  // no norms involved
  } else {
    ALBANY_ABORT(
        "Reproducible Assembly: NOX status test '" << type
                                                   << "' depends on norms that are not reproducible across ranks. "
                                                      "Use NormF, RelativeNormF, FiniteValue, MaxIters, NStep or Combo.");
  }
  t = Teuchos::ParameterList(t.name());
  t.set<std::string>("Test Type", "User Defined");
  t.set("User Status Test", test);
}

void
rewriteNOX(Teuchos::ParameterList& nox)
{
  if (nox.isSublist("Status Tests")) rewriteStatusTest(nox.sublist("Status Tests"));
  auto&             options = nox.sublist("Solver Options");
  std::string const merit{"User Defined Merit Function"};
  if (!options.isParameter(merit)) {
    Teuchos::RCP<NOX::MeritFunction::Generic> f = Teuchos::rcp(new ReproducibleMeritFunction);
    options.set(merit, f);
  }
}

void
walk(Teuchos::ParameterList& p)
{
  for (auto it = p.begin(); it != p.end(); ++it) {
    if (!p.isSublist(p.name(it))) continue;
    auto& sub = p.sublist(p.name(it));
    if (p.name(it) == "NOX") {
      rewriteNOX(sub);
    } else {
      walk(sub);
    }
  }
}

}  // namespace

void
makeNOXReproducible(Teuchos::ParameterList& piro_params)
{
  walk(piro_params);
}

namespace {
void
checkSolvers(Teuchos::ParameterList const& p, std::string const& path)
{
  for (auto it = p.begin(); it != p.end(); ++it) {
    std::string const& name = p.name(it);
    if (!p.isSublist(name)) continue;
    auto const&       sub      = p.sublist(name);
    std::string const sub_path = path + "->" + name;
    if (name == "Stratimikos") {
      // Only what the input sets: an explicit time integrator, such as the ACE
      // thermal step, carries a Stratimikos list it never uses.
      std::string const solver = sub.isType<std::string>("Linear Solver Type") ? sub.get<std::string>("Linear Solver Type") : "Amesos2";
      std::string const prec   = sub.isType<std::string>("Preconditioner Type") ? sub.get<std::string>("Preconditioner Type") : "None";
      ALBANY_ASSERT(
          solver == "Amesos2" && prec == "None",
          "Reproducible Assembly requires a direct solver: in " << sub_path << ", set 'Linear Solver Type: Amesos2' (KLU2 with "
                                                                   "IsContiguous: false) and 'Preconditioner Type: None' (found '"
                                                                << solver << "' and '" << prec
                                                                << "'). Iterative solvers depend on the partition, and Ifpack2 and "
                                                                   "MueLu do not work with the global-id column order this option uses.");
    } else {
      checkSolvers(sub, sub_path);
    }
  }
}
}  // namespace

void
requireDirectSolvers(Teuchos::ParameterList const& piro_params)
{
  checkSolvers(piro_params, "Piro");
}

}  // namespace Albany
