#ifndef ALBANY_REPRODUCIBLE_NOX_HPP
#define ALBANY_REPRODUCIBLE_NOX_HPP

// NOX convergence tests and merit function whose results do not depend on
// the number of ranks, for use with "Reproducible Assembly".
//
// NOX decides when Newton has converged, and the line search decides whether
// to cut a step, by comparing vector norms against tolerances. Tpetra
// computes those norms with partial sums on each rank and an MPI sum, whose
// rounding depends on the partition. A norm that lands on the other side of a
// tolerance on another number of ranks changes the number of Newton
// iterations, and from then on the runs differ. The norms here are computed
// with Albany::ExactSum, so they are the same bit for bit on any partition.

#include <string>

#include "NOX_Abstract_Vector.H"
#include "NOX_MeritFunction_Generic.H"
#include "NOX_StatusTest_Generic.H"
#include "Teuchos_ParameterList.hpp"

namespace Albany {

// Norm of a NOX::Thyra vector that does not depend on how the vector is
// distributed. The two-norm and one-norm are computed from values scaled by a
// power of two (exact) and summed exactly; the max-norm is exact anyway.
double
reproducibleNorm(NOX::Abstract::Vector const& v, NOX::Abstract::Vector::NormType type);

// Replaces NOX's NormF, RelativeNormF and FiniteValue tests.
class ReproducibleNormFTest : public NOX::StatusTest::Generic
{
 public:
  enum class Kind
  {
    Absolute,  // ||F|| < tol
    Relative,  // ||F|| < tol * ||F_0||
    Finite     // ||F|| or ||x|| is finite
  };

  ReproducibleNormFTest(Kind kind, double tolerance, NOX::Abstract::Vector::NormType norm_type, bool scale_by_length, bool check_x);

  NOX::StatusTest::StatusType
  checkStatus(NOX::Solver::Generic const& problem, NOX::StatusTest::CheckType check_type) override;

  NOX::StatusTest::StatusType
  getStatus() const override
  {
    return status_;
  }

  std::ostream&
  print(std::ostream& stream, int indent = 0) const override;

 private:
  Kind                            kind_;
  double                          tolerance_;
  NOX::Abstract::Vector::NormType norm_type_;
  bool                            scale_by_length_;
  bool                            check_x_;
  double                          norm_{-1.0};
  double                          norm_0_{0.0};
  NOX::StatusTest::StatusType     status_{NOX::StatusTest::Unevaluated};
};

// 0.5 ||F||^2 with the reproducible two-norm. Only computef is used by the
// backtracking and polynomial line searches; the other methods are those of
// NOX's sum-of-squares merit function.
class ReproducibleMeritFunction : public NOX::MeritFunction::Generic
{
 public:
  ReproducibleMeritFunction();

  double
  computef(NOX::Abstract::Group const& grp) const override;

  void
  computeGradient(NOX::Abstract::Group const& group, NOX::Abstract::Vector& result) const override;

  double
  computeSlope(NOX::Abstract::Vector const& dir, NOX::Abstract::Group const& grp) const override;

  double
  computeQuadraticModel(NOX::Abstract::Vector const& dir, NOX::Abstract::Group const& grp) const override;

  void
  computeQuadraticMinimizer(NOX::Abstract::Group const& grp, NOX::Abstract::Vector& result) const override;

  std::string const&
  name() const override
  {
    return name_;
  }

 private:
  Teuchos::RCP<NOX::MeritFunction::Generic> sum_of_squares_;
  std::string                               name_{"Reproducible Sum of Squares"};
};

// Rewrite every NOX sublist under the given (Piro) list: replace NormF,
// RelativeNormF and FiniteValue tests with ReproducibleNormFTest, and install
// ReproducibleMeritFunction. Settings these tests cannot reproduce abort.
void
makeNOXReproducible(Teuchos::ParameterList& piro_params);

// Require every Stratimikos solver under the given (Piro) list to be an
// Amesos2 direct solver without a preconditioner, and abort otherwise.
// Iterative solvers depend on the partition, and Ifpack2 and MueLu also
// assume the default column order of the Jacobian, which reproducible
// assembly replaces with global-id order: in parallel they then fail or hang.
void
requireDirectSolvers(Teuchos::ParameterList const& piro_params);

}  // namespace Albany

#endif  // ALBANY_REPRODUCIBLE_NOX_HPP
