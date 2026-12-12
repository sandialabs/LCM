// Albany 3.0: Copyright 2016 National Technology & Engineering Solutions of
// Sandia, LLC (NTESS). This Software is released under the BSD license detailed
// in the file license.txt in the top-level Albany directory.

#ifndef PHAL_SCATTER_RESIDUAL_HPP
#define PHAL_SCATTER_RESIDUAL_HPP

#include "Albany_DiscretizationUtils.hpp"
#include "Albany_ExactSum.hpp"
#include "Albany_KokkosTypes.hpp"
#include "Albany_Layouts.hpp"
#include "Kokkos_DualView.hpp"
#include "PHAL_AlbanyTraits.hpp"
#include "PHAL_Dimension.hpp"
#include "Phalanx_Evaluator_Derived.hpp"
#include "Phalanx_Evaluator_WithBaseImpl.hpp"
#include "Phalanx_MDField.hpp"
#include "Phalanx_config.hpp"
#include "Teuchos_ParameterList.hpp"

namespace PHAL {
/** \brief Scatters result from the residual fields into the global data
    structurs. This includes the post-processing of the AD data type for all
    evaluation types besides Residual.

*/
// **************************************************************
// Base Class for code that is independent of evaluation type
// **************************************************************

template <typename EvalT, typename Traits>
class ScatterResidualBase : public PHX::EvaluatorWithBaseImpl<Traits>, public PHX::EvaluatorDerived<EvalT, Traits>
{
 public:
  ScatterResidualBase(Teuchos::ParameterList const& p, const Teuchos::RCP<Albany::Layouts>& dl);

  void
  postRegistrationSetup(typename Traits::SetupData d, PHX::FieldManager<Traits>& vm);

  virtual void
  evaluateFields(typename Traits::EvalData d) = 0;

 protected:
  typedef typename EvalT::ScalarT                      ScalarT;
  Teuchos::RCP<PHX::FieldTag>                          scatter_operation;
  std::vector<PHX::MDField<ScalarT const, Cell, Node>> val;
  PHX::MDField<ScalarT const, Cell, Node, Dim>         valVec;
  PHX::MDField<ScalarT const, Cell, Node, Dim, Dim>    valTensor;
  std::size_t                                          numNodes;
  std::size_t                                          numFieldsBase;  // Number of fields gathered in this call
  std::size_t                                          offset;         // Offset of first DOF being gathered when numFields<neq

  unsigned short int tensorRank;

 protected:
  Albany::WorksetConn                                                          nodeID;
  Albany::DeviceView1d<ST>                                                     f_kokkos;
  typedef Kokkos::DynRankView<ScalarT const, PHX::Device> ConstDynRankView;
  typedef Kokkos::DualView<ConstDynRankView*, PHX::Device> ConstDRVDualView;
  typedef typename ConstDRVDualView::t_dev ConstDRVDevView;
  ConstDRVDualView                                                             val_kokkos;
  ConstDRVDevView                                                              d_val_kokkos;

  // Element death: skip scatter for dead cells (death_status_vec > 0).
  Kokkos::View<double*, PHX::Device> death_status_;
  bool                               have_death_status_{false};

  // Reproducible assembly (see PHAL::Workset::exact_sum).
  bool                     exact_sum_{false};
  Albany::DeviceView1d<ST> f_chunks_kokkos_[Albany::ExactSum::K];

  // Take the residual views, plain or chunked, from the workset.
  void
  setResidualViews(typename Traits::EvalData workset);

  // Add v to residual entry id.
  KOKKOS_INLINE_FUNCTION
  void
  addToResidual(LO const id, ST const v) const
  {
    if (exact_sum_) {
      double c[Albany::ExactSum::K];
      Albany::ExactSum::split(v, c);
      for (int k = 0; k < Albany::ExactSum::K; ++k) Kokkos::atomic_fetch_add(&f_chunks_kokkos_[k](id), c[k]);
    } else {
      Kokkos::atomic_fetch_add(&f_kokkos(id), v);
    }
  }
};

template <typename EvalT, typename Traits>
class ScatterResidual;

template <typename EvalT, typename Traits>
class ScatterResidualWithExtrudedParams : public ScatterResidual<EvalT, Traits>
{
 public:
  ScatterResidualWithExtrudedParams(Teuchos::ParameterList const& p, const Teuchos::RCP<Albany::Layouts>& dl) : ScatterResidual<EvalT, Traits>(p, dl)
  {
    extruded_params_levels = p.get<Teuchos::RCP<std::map<std::string, int>>>("Extruded Params Levels");
  };

  void
  postRegistrationSetup(typename Traits::SetupData d, PHX::FieldManager<Traits>& vm)
  {
    ScatterResidual<EvalT, Traits>::postRegistrationSetup(d, vm);
  }

  void
  evaluateFields(typename Traits::EvalData d)
  {
    ScatterResidual<EvalT, Traits>::evaluateFields(d);
  }

 protected:
  typedef typename EvalT::ScalarT          ScalarT;
  Teuchos::RCP<std::map<std::string, int>> extruded_params_levels;
};

// **************************************************************
// **************************************************************
// * Specializations
// **************************************************************
// **************************************************************

// **************************************************************
// Residual
// **************************************************************
template <typename Traits>
class ScatterResidual<PHAL::AlbanyTraits::Residual, Traits> : public ScatterResidualBase<PHAL::AlbanyTraits::Residual, Traits>
{
 public:
  ScatterResidual(Teuchos::ParameterList const& p, const Teuchos::RCP<Albany::Layouts>& dl);
  void
  evaluateFields(typename Traits::EvalData d);

 protected:
  std::size_t const numFields;

 private:
  typedef typename PHAL::AlbanyTraits::Residual::ScalarT ScalarT;

 public:
  struct PHAL_ScatterResRank0_Tag
  {
  };
  struct PHAL_ScatterResRank1_Tag
  {
  };
  struct PHAL_ScatterResRank2_Tag
  {
  };

  KOKKOS_INLINE_FUNCTION
  void
  operator()(const PHAL_ScatterResRank0_Tag&, const int& cell) const;
  KOKKOS_INLINE_FUNCTION
  void
  operator()(const PHAL_ScatterResRank1_Tag&, const int& cell) const;
  KOKKOS_INLINE_FUNCTION
  void
  operator()(const PHAL_ScatterResRank2_Tag&, const int& cell) const;

 private:
  int numDims;

  typedef ScatterResidualBase<PHAL::AlbanyTraits::Residual, Traits> Base;
  using Base::f_kokkos;
  using Base::nodeID;
  using Base::val_kokkos;
  using Base::d_val_kokkos;

  typedef typename PHX::ExecutionSpace                         ExecutionSpace;
  typedef Kokkos::RangePolicy<ExecutionSpace, PHAL_ScatterResRank0_Tag> PHAL_ScatterResRank0_Policy;
  typedef Kokkos::RangePolicy<ExecutionSpace, PHAL_ScatterResRank1_Tag> PHAL_ScatterResRank1_Policy;
  typedef Kokkos::RangePolicy<ExecutionSpace, PHAL_ScatterResRank2_Tag> PHAL_ScatterResRank2_Policy;
};

// **************************************************************
// Jacobian
// **************************************************************
template <typename Traits>
class ScatterResidual<PHAL::AlbanyTraits::Jacobian, Traits> : public ScatterResidualBase<PHAL::AlbanyTraits::Jacobian, Traits>
{
 public:
  ScatterResidual(Teuchos::ParameterList const& p, const Teuchos::RCP<Albany::Layouts>& dl);
  void
  evaluateFields(typename Traits::EvalData d);

 protected:
  std::size_t const numFields;

 private:
  typedef typename PHAL::AlbanyTraits::Jacobian::ScalarT ScalarT;

 public:
  struct PHAL_ScatterResRank0_Tag
  {
  };
  struct PHAL_ScatterJacRank0_Adjoint_Tag
  {
  };
  struct PHAL_ScatterJacRank0_Tag
  {
  };
  struct PHAL_ScatterResRank1_Tag
  {
  };
  struct PHAL_ScatterJacRank1_Adjoint_Tag
  {
  };
  struct PHAL_ScatterJacRank1_Tag
  {
  };
  struct PHAL_ScatterResRank2_Tag
  {
  };
  struct PHAL_ScatterJacRank2_Adjoint_Tag
  {
  };
  struct PHAL_ScatterJacRank2_Tag
  {
  };

  KOKKOS_INLINE_FUNCTION
  void
  operator()(const PHAL_ScatterResRank0_Tag&, const int& cell) const;
  KOKKOS_INLINE_FUNCTION
  void
  operator()(const PHAL_ScatterJacRank0_Adjoint_Tag&, const int& cell) const;
  KOKKOS_INLINE_FUNCTION
  void
  operator()(const PHAL_ScatterJacRank0_Tag&, const int& cell) const;

  KOKKOS_INLINE_FUNCTION
  void
  operator()(const PHAL_ScatterResRank1_Tag&, const int& cell) const;
  KOKKOS_INLINE_FUNCTION
  void
  operator()(const PHAL_ScatterJacRank1_Adjoint_Tag&, const int& cell) const;
  KOKKOS_INLINE_FUNCTION
  void
  operator()(const PHAL_ScatterJacRank1_Tag&, const int& cell) const;

  KOKKOS_INLINE_FUNCTION
  void
  operator()(const PHAL_ScatterResRank2_Tag&, const int& cell) const;
  KOKKOS_INLINE_FUNCTION
  void
  operator()(const PHAL_ScatterJacRank2_Adjoint_Tag&, const int& cell) const;
  KOKKOS_INLINE_FUNCTION
  void
  operator()(const PHAL_ScatterJacRank2_Tag&, const int& cell) const;

 private:
  int                           neq, nunk, numDims;
  Albany::DeviceLocalMatrix<ST> Jac_kokkos;
  Albany::DeviceLocalMatrix<ST> Jac_chunks_kokkos_[Albany::ExactSum::K];

  // Add vals to the n entries (row, cols[i]) of the Jacobian.
  KOKKOS_INLINE_FUNCTION
  void
  addToJacobian(LO const row, LO const* cols, int const n, ST const* vals) const
  {
    if (this->exact_sum_) {
      ST chunks[Albany::ExactSum::K][500];
      for (int i = 0; i < n; ++i) {
        double c[Albany::ExactSum::K];
        Albany::ExactSum::split(vals[i], c);
        for (int k = 0; k < Albany::ExactSum::K; ++k) chunks[k][i] = c[k];
      }
      for (int k = 0; k < Albany::ExactSum::K; ++k) Jac_chunks_kokkos_[k].sumIntoValues(row, cols, n, chunks[k], false, true);
    } else {
      Jac_kokkos.sumIntoValues(row, cols, n, vals, false, true);
    }
  }

  typedef ScatterResidualBase<PHAL::AlbanyTraits::Jacobian, Traits> Base;
  using Base::f_kokkos;
  using Base::nodeID;
  using Base::val_kokkos;
  using Base::d_val_kokkos;

  typedef typename PHX::ExecutionSpace                                 ExecutionSpace;
  typedef Kokkos::RangePolicy<ExecutionSpace, PHAL_ScatterResRank0_Tag>         PHAL_ScatterResRank0_Policy;
  typedef Kokkos::RangePolicy<ExecutionSpace, PHAL_ScatterJacRank0_Adjoint_Tag> PHAL_ScatterJacRank0_Adjoint_Policy;
  typedef Kokkos::RangePolicy<ExecutionSpace, PHAL_ScatterJacRank0_Tag>         PHAL_ScatterJacRank0_Policy;
  typedef Kokkos::RangePolicy<ExecutionSpace, PHAL_ScatterResRank1_Tag>         PHAL_ScatterResRank1_Policy;
  typedef Kokkos::RangePolicy<ExecutionSpace, PHAL_ScatterJacRank1_Adjoint_Tag> PHAL_ScatterJacRank1_Adjoint_Policy;
  typedef Kokkos::RangePolicy<ExecutionSpace, PHAL_ScatterJacRank1_Tag>         PHAL_ScatterJacRank1_Policy;
  typedef Kokkos::RangePolicy<ExecutionSpace, PHAL_ScatterResRank2_Tag>         PHAL_ScatterResRank2_Policy;
  typedef Kokkos::RangePolicy<ExecutionSpace, PHAL_ScatterJacRank2_Adjoint_Tag> PHAL_ScatterJacRank2_Adjoint_Policy;
  typedef Kokkos::RangePolicy<ExecutionSpace, PHAL_ScatterJacRank2_Tag>         PHAL_ScatterJacRank2_Policy;
};

}  // namespace PHAL

#endif
