// Albany 3.0: Copyright 2016 National Technology & Engineering Solutions of
// Sandia, LLC (NTESS). This Software is released under the BSD license detailed
// in the file license.txt in the top-level Albany directory.

#include "Albany_ExactSum.hpp"
#include "Teuchos_CommHelpers.hpp"
#include "Adapt_NodalDataVector.hpp"
#include "Albany_config.h"
#include "ProjectIPtoNodalField.hpp"
// #include "Albany_ProblemUtils.hpp"
#include <Intrepid2_HGRAD_TET_C1_FEM.hpp>
#include <Phalanx_DataLayout_MDALayout.hpp>
#include <Shards_BasicTopologies.hpp>
#include <Teuchos_AbstractFactoryStd.hpp>

#include "Albany_GlobalLocalIndexer.hpp"
#include "Albany_ThyraUtils.hpp"
#include "Albany_Utils.hpp"

// #include <Intrepid2_CellTools.hpp>
// #include <Intrepid2_DefaultCubatureFactory.hpp>
// #include <Intrepid2_FunctionSpaceTools.hpp>
// #include <Shards_CellTopology.hpp>

// #include <fstream>

static int aabb = 0;
static int bbcc = 0;

namespace LCM {

class ProjectIPtoNodalFieldManager : public Adapt::NodalDataBase::Manager
{
 public:
  // Declare a class hierarchy of mass matrix types. mass_linear_op has to be in
  // this specialization, at least for now, because its implementation of fill()
  // is valid only for AlbanyTraits::Residual. Later we might move it up to the
  // nonspecialized class and create separate fill() impls for each trait.
  class MassLinearOp;
  class FullMassLinearOp;
  class LumpedMassLinearOp;
  Teuchos::RCP<MassLinearOp>                        mass_linear_op;
  Teuchos::RCP<Thyra_MultiVector>                   ip_field;
  Teuchos::RCP<const Albany::ThyraCrsMatrixFactory> ovl_graph_factory;
  bool                                              is_static;
  // Reproducible assembly: accumulate the mass matrix and the right-hand side
  // in Albany::ExactSum chunks (overlapped), so that the projection does not
  // depend on the partition.
  bool                                            exact{false};
  Teuchos::Array<Teuchos::RCP<Thyra_MultiVector>> ip_chunks;
  // Start position in the nodal vector database, and number of vectors we're
  // using.
  int ndb_start, ndb_numvecs;

  ProjectIPtoNodalFieldManager() : nwrkr_(0), prectr_(0), postctr_(0) {}

  void
  registerWorker()
  {
    ++nwrkr_;
  }
  int
  nWorker() const
  {
    return nwrkr_;
  }

  void
  initCounters()
  {
    prectr_ = postctr_ = 0;
  }
  int
  incrPreCounter()
  {
    return ++prectr_;
  }
  int
  incrPostCounter()
  {
    return ++postctr_;
  }

 private:
  int nwrkr_, prectr_, postctr_;
};

typedef Intrepid2::Basis<PHX::Device, RealType, RealType> Intrepid2Basis;

class ProjectIPtoNodalFieldQuadrature
{
  typedef PHAL::AlbanyTraits::Residual::MeshScalarT      MeshScalarT;
  PHX::MDField<RealType, Cell, Node, QuadPoint>          bf_;
  PHX::MDField<const RealType, Cell, Node, QuadPoint>    bf_const_;
  PHX::MDField<MeshScalarT, Cell, Node, QuadPoint>       wbf_;
  PHX::MDField<const MeshScalarT, Cell, Node, QuadPoint> wbf_const_;

  Teuchos::RCP<Intrepid2Basis>               intrepid_basis_;
  CellTopologyData                           ctd_;
  Teuchos::RCP<shards::CellTopology>         cell_topo_;
  Kokkos::DynRankView<RealType, PHX::Device> ref_points_, ref_weights_;
  // Tet<10> "down-cast to linear Tet<4>" projection (composite or standard):
  // the quadrature carries the 4-node linear basis, evaluated at the element's
  // own integration points, so the projection lands on the 4 corner nodes and
  // the 6 edge nodes are filled by interpolation afterward (issue #12; mirrors
  // a reference implementation's extrapolation-master-element step).
  bool tet4_projection_{false};

 public:
  ProjectIPtoNodalFieldQuadrature(Teuchos::ParameterList& p, const Teuchos::RCP<Albany::Layouts>& dl, const CellTopologyData& ctd, int const degree);
  bool
  isTet4Projection() const
  {
    return tet4_projection_;
  }
  int
  numProjNodes() const
  {
    return intrepid_basis_->getCardinality();
  }
  void
  evaluateBasis(const PHX::MDField<const MeshScalarT, Cell, Vertex, Dim>& coords_verts);
  const PHX::MDField<RealType, Cell, Node, QuadPoint>&
  bf() const
  {
    return bf_;
  }
  const PHX::MDField<const RealType, Cell, Node, QuadPoint>&
  bf_const() const
  {
    return bf_const_;
  }
  const PHX::MDField<MeshScalarT, Cell, Node, QuadPoint>&
  wbf() const
  {
    return wbf_;
  }
  const PHX::MDField<const MeshScalarT, Cell, Node, QuadPoint>&
  wbf_const() const
  {
    return wbf_const_;
  }
};

ProjectIPtoNodalFieldQuadrature::ProjectIPtoNodalFieldQuadrature(
    Teuchos::ParameterList&              p,
    const Teuchos::RCP<Albany::Layouts>& dl,
    const CellTopologyData&              ctd,
    int const                            degree)
    : ctd_(ctd)
{
  const Teuchos::RCP<Teuchos::ParameterList>& pfp       = p.get<Teuchos::RCP<Teuchos::ParameterList>>("Parameters From Problem", Teuchos::null);
  bool const                                  composite = pfp.is_null() ? false : pfp->get<bool>("Use Composite Tet 10", false);

  // A 10-node tet -- composite or standard quadratic -- is projected using the
  // linear Tet<4> basis (issue #12; the composite COMP12 L2 projection does not
  // recover even a linear field, and the reference implementation down-casts to Tet<4> for all
  // tet10s). The IP field values live at the element's own integration points,
  // so the cubature must be the element's: Tetrahedron<11> yields the composite
  // rule, Tetrahedron<10> the standard rule. The Jacobian (element measure) is
  // taken on the true Tet<10> geometry via cell_topo_.
  tet4_projection_ = (ctd_.dimension == 3 && ctd_.node_count == 10);

  Teuchos::RCP<shards::CellTopology> cub_topo;
  if (tet4_projection_) {
    static bool warned = false;
    if (!warned) {
      warned = true;
      *Teuchos::VerboseObjectBase::getDefaultOStream()
          << "WARNING: Project IP to Nodal Field down-casts the 10-node "
          << (composite ? "composite " : "") << "tetrahedron to a 4-node linear tetrahedron: it projects the "
          << "element variables onto the 4 corner nodes and then interpolates "
          << "those to the 6 edge nodes.\n";
    }
    cell_topo_      = Teuchos::rcp(new shards::CellTopology(shards::getCellTopologyData<shards::Tetrahedron<10>>()));
    cub_topo        = composite ? Teuchos::rcp(new shards::CellTopology(shards::getCellTopologyData<shards::Tetrahedron<11>>())) : cell_topo_;
    intrepid_basis_ = Teuchos::rcp(new Intrepid2::Basis_HGRAD_TET_C1_FEM<PHX::Device>());
  } else {
    cell_topo_      = Teuchos::rcp(new shards::CellTopology(&ctd_));
    cub_topo        = cell_topo_;
    intrepid_basis_ = Albany::getIntrepid2Basis(ctd_, /*compositeTet=*/false);
  }

  Intrepid2::DefaultCubatureFactory              cubFactory;
  Teuchos::RCP<Intrepid2::Cubature<PHX::Device>> cubature = cubFactory.create<PHX::Device, RealType, RealType>(*cub_topo, degree);
  int const                                      nqp = cubature->getNumPoints(), nd = cubature->getDimension();
  ref_points_  = Kokkos::DynRankView<RealType, PHX::Device>("XXX", nqp, nd);
  ref_weights_ = Kokkos::DynRankView<RealType, PHX::Device>("XXX", nqp);
  cubature->getCubature(ref_points_, ref_weights_);

  int const                                     ncard          = intrepid_basis_->getCardinality();
  typedef PHX::MDALayout<Cell, Node, QuadPoint> Layout;
  Teuchos::RCP<Layout>                          node_qp_scalar = Teuchos::rcp(new Layout(dl->node_qp_scalar->extent(0), ncard, nqp));
  bf_                                                          = decltype(bf_)("my BF", node_qp_scalar);
  bf_const_                                                    = decltype(bf_const_)("my BF", node_qp_scalar);
  wbf_                                                         = decltype(wbf_)("my wBF", node_qp_scalar);
  wbf_const_                                                   = decltype(wbf_const_)("my wBF", node_qp_scalar);
  auto bf_data = PHX::KokkosViewFactory<RealType, PHX::ExecutionSpace::array_layout, PHX::Device>::buildView(bf_.fieldTag());
  bf_.setFieldData(bf_data);
  bf_const_.setFieldData(bf_data);
  auto wbf_data = PHX::KokkosViewFactory<MeshScalarT, PHX::ExecutionSpace::array_layout, PHX::Device>::buildView(wbf_.fieldTag());
  wbf_.setFieldData(wbf_data);
  wbf_const_.setFieldData(wbf_data);
}

void
ProjectIPtoNodalFieldQuadrature::evaluateBasis(const PHX::MDField<const MeshScalarT, Cell, Vertex, Dim>& coord_vert)
{
  using namespace Intrepid2;
  typedef CellTools<PHX::Device>             CellTools;
  int const                                  nqp = ref_points_.extent(0), nd = ref_points_.extent(1), nc = coord_vert.extent(0);
  int const                                  ncard = intrepid_basis_->getCardinality();
  Kokkos::DynRankView<RealType, PHX::Device> jacobian("JJJ", nc, nqp, nd, nd), jacobian_det("JJJ", nc, nqp), weighted_measure("JJJ", nc, nqp),
      val_ref_points("JJJ", ncard, nqp);
  CellTools::setJacobian(jacobian, ref_points_, coord_vert.get_view(), *cell_topo_);
  CellTools::setJacobianDet(jacobian_det, jacobian);
  intrepid_basis_->getValues(val_ref_points, ref_points_, Intrepid2::OPERATOR_VALUE);
  FunctionSpaceTools<PHX::Device>::computeCellMeasure(weighted_measure, jacobian_det, ref_weights_);
  FunctionSpaceTools<PHX::Device>::HGRADtransformVALUE(bf_.get_view(), val_ref_points);
  FunctionSpaceTools<PHX::Device>::multiplyMeasure(wbf_.get_view(), weighted_measure, bf_const_.get_view());
}

static Teuchos::RCP<ProjectIPtoNodalFieldQuadrature>
initQuadMgr(Teuchos::ParameterList& p, const Teuchos::RCP<Albany::Layouts>& dl, Albany::MeshSpecsStruct const* mesh_specs)
{
  // 10-node tets (composite or standard) are down-cast to a linear Tet<4>
  // projection (issue #12). The quadrature uses the element's own cubature
  // degree so its integration points coincide with the saved IP data.
  bool const is_tet10 = mesh_specs->ctd.dimension == 3 && mesh_specs->ctd.node_count == 10;
  if (is_tet10) { return Teuchos::rcp(new ProjectIPtoNodalFieldQuadrature(p, dl, mesh_specs->ctd, mesh_specs->cubatureDegree)); }

  int const min_quad_deg = mesh_specs->ctd.node_count > mesh_specs->ctd.vertex_count ? 4 : 2;
  if (mesh_specs->cubatureDegree >= min_quad_deg) return Teuchos::null;
  return Teuchos::rcp(new ProjectIPtoNodalFieldQuadrature(p, dl, mesh_specs->ctd, min_quad_deg));
}

template <typename Traits>
typename ProjectIPtoNodalField<PHAL::AlbanyTraits::Residual, Traits>::EFieldLayout::Enum
ProjectIPtoNodalField<PHAL::AlbanyTraits::Residual, Traits>::EFieldLayout::fromString(std::string const& str)
{
  if (str == "Scalar")
    return scalar;
  else if (str == "Vector")
    return vector;
  else if (str == "Tensor")
    return tensor;
  else {
    ALBANY_ABORT("Field Layout value " << str << "is invalid; valid values are Scalar, Vector, and Tensor.");
  }
}

namespace {
Teuchos::RCP<Teuchos::ParameterList>
getValidProjectIPtoNodalFieldParameters()
{
  Teuchos::RCP<Teuchos::ParameterList> valid_pl = rcp(new Teuchos::ParameterList("Valid ProjectIPtoNodalField Params"));

  // Don't validate the solver parameters used in the projection solve; let
  // Stratimikos do it.
  valid_pl->sublist("Solver Options").disableRecursiveValidation();

  valid_pl->set<std::string>("Name", "", "Name of field Evaluator");
  valid_pl->set<int>("Number of Fields", 0);
  for (int i = 0; i < 9; ++i) {
    valid_pl->set<std::string>(Albany::strint("IP Field Name", i), "", "IP Field prefix");
    valid_pl->set<std::string>(Albany::strint("IP Field Layout", i), "", "IP Field Layout: Scalar, Vector, or Tensor");
  }
  valid_pl->set<bool>("Output to File", true, "Whether nodal field info should be output to a file");
  valid_pl->set<std::string>("Mass Matrix Type", "Full", "Full or Lumped");
  valid_pl->set<double>("Solver Tolerance", 1e-12, "Linear solver tolerance");
  valid_pl->set<bool>(
      "Skip Worker Registration", false, "Reuse an existing projection manager without adding a worker (external driver)");

  return valid_pl;
}

void
setDefaultSolverParameters(Teuchos::ParameterList& pl, double const solver_tol)
{
  pl.set<std::string>("Linear Solver Type", "Belos");

  Teuchos::ParameterList& solver_types = pl.sublist("Linear Solver Types");
  Teuchos::ParameterList& belos_types  = solver_types.sublist("Belos");
  belos_types.set<std::string>("Solver Type", "Block CG");

  Teuchos::ParameterList& solver = belos_types.sublist("Solver Types").sublist("Block CG");
  solver.set<int>("Maximum Iterations", 1000);
  solver.set<double>("Convergence Tolerance", solver_tol);

  pl.set<std::string>("Preconditioner Type", "Ifpack2");
  Teuchos::ParameterList& prec_types   = pl.sublist("Preconditioner Types");
  Teuchos::ParameterList& ifpack_types = prec_types.sublist("Ifpack2");

  ifpack_types.set<int>("Overlap", 0);
  // Both of these preconditioners are quite effective on the model
  // problem. I'll have to wait to see other problems before I decided whether:
  // (a) Diagonal is always sufficient; (b) ILU(0) with ovl=0 is good; or (c)
  // something more powerful is required (ILUTP or overlap > 0, say).
  char const* prec_type[] = {"RILUK", "Diagonal"};
  ifpack_types.set<std::string>("Prec Type", prec_type[0]);

  Teuchos::ParameterList& ifpack_settings = ifpack_types.sublist("Ifpack2 Settings");
  ifpack_settings.set<int>("fact: iluk level-of-fill", 0);
}

// Represent the mass matrix type by an enumerated type.
struct EMassLinearOpType
{
  enum Enum
  {
    full,
    lumped
  };
  static Enum
  fromString(std::string const& str)
  {
    if (str == "Full")
      return full;
    else if (str == "Lumped")
      return lumped;
    else {
      ALBANY_ABORT("Mass Matrix Type value " << str << "is invalid; valid values are Full and Lumped.");
    }
  }
};
}  // namespace

class ProjectIPtoNodalFieldManager::MassLinearOp
{
 public:
  virtual ~MassLinearOp() {}

  virtual void
  fill(
      const PHAL::Workset&                                       workset,
      const PHX::MDField<const RealType, Cell, Node, QuadPoint>& bf,
      const PHX::MDField<const RealType, Cell, Node, QuadPoint>& wbf) = 0;

  Teuchos::RCP<Thyra_LinearOp>&
  linear_op()
  {
    return linear_op_;
  }

  bool&
  is_static()
  {
    return is_static_;
  }

  // With reproducible assembly, the overlapped chunk matrices the values are
  // split into; empty otherwise.
  Teuchos::Array<Teuchos::RCP<Thyra_LinearOp>>&
  chunk_ops()
  {
    return chunk_ops_;
  }

  static MassLinearOp*
  create(EMassLinearOpType::Enum type);

 protected:
  // Add the values of one row, directly or split into the chunk matrices.
  void
  add(GO const global_row, Teuchos::ArrayView<GO const> const cols, Teuchos::ArrayView<ST const> const vals)
  {
    if (chunk_ops_.empty()) {
      LO const ret = Albany::addToGlobalRowValues(linear_op_, global_row, cols, vals);
      ALBANY_PANIC(ret != 0, "Albany::addToGlobalRowValues failed: global row " << global_row << " of mass matrix is missing elements \n");
      return;
    }
    int const          K = Albany::ExactSum::K;
    std::vector<double> c(vals.size() * K);
    for (int j = 0; j < vals.size(); ++j) Albany::ExactSum::split(vals[j], &c[j * K]);
    Teuchos::Array<ST> chunk_vals(vals.size());
    for (int k = 0; k < K; ++k) {
      for (int j = 0; j < vals.size(); ++j) chunk_vals[j] = c[j * K + k];
      LO const ret = Albany::addToGlobalRowValues(chunk_ops_[k], global_row, cols, chunk_vals());
      ALBANY_PANIC(ret != 0, "Albany::addToGlobalRowValues failed: global row " << global_row << " of mass matrix is missing elements \n");
    }
  }

  Teuchos::RCP<Thyra_LinearOp>                 linear_op_;
  bool                                         is_static_;
  Teuchos::Array<Teuchos::RCP<Thyra_LinearOp>> chunk_ops_;
};

class ProjectIPtoNodalFieldManager::FullMassLinearOp : public ProjectIPtoNodalFieldManager::MassLinearOp
{
 public:
  virtual void
  fill(
      const PHAL::Workset&                                       workset,
      const PHX::MDField<const RealType, Cell, Node, QuadPoint>& bf,
      const PHX::MDField<const RealType, Cell, Node, QuadPoint>& wbf)
  {
    int const  num_nodes = bf.extent(1), num_pts = bf.extent(2);
    bool const is_static_graph = this->is_static();
    for (unsigned int cell = 0; cell < workset.numCells; ++cell) {
      for (int rnode = 0; rnode < num_nodes; ++rnode) {
        GO                 global_row = workset.wsElNodeID[cell][rnode];
        Teuchos::Array<GO> cols;
        Teuchos::Array<ST> vals;

        for (int cnode = 0; cnode < num_nodes; ++cnode) {
          const GO global_col = workset.wsElNodeID[cell][cnode];
          cols.push_back(global_col);

          ST mass_value = 0;
          for (int qp = 0; qp < num_pts; ++qp) mass_value += wbf(cell, rnode, qp) * bf(cell, cnode, qp);
          vals.push_back(mass_value);
        }
        if (is_static_graph) {
          this->add(global_row, cols(), vals());
        } else {
          ALBANY_ABORT("Albany is switching to static graph, so ProjectIPtoNodalField \n" << "response is not supported with dynamic graph!\n");
          // IKT, FIXME: does this case need to be implemented?
          Albany::addToGlobalRowValues(this->linear_op_, global_row, cols(), vals());
        }
      }
    }
  }
};

class ProjectIPtoNodalFieldManager::LumpedMassLinearOp : public ProjectIPtoNodalFieldManager::MassLinearOp
{
 public:
  virtual void
  fill(
      const PHAL::Workset&                                       workset,
      const PHX::MDField<const RealType, Cell, Node, QuadPoint>& bf,
      const PHX::MDField<const RealType, Cell, Node, QuadPoint>& wbf)
  {
    int const  num_nodes = bf.extent(1), num_pts = bf.extent(2);
    bool const is_static_graph = this->is_static();
    for (unsigned int cell = 0; cell < workset.numCells; ++cell) {
      for (int rnode = 0; rnode < num_nodes; ++rnode) {
        const GO                 global_row = workset.wsElNodeID[cell][rnode];
        const Teuchos::Array<GO> cols(1, global_row);
        double                   diag = 0;
        for (int qp = 0; qp < num_pts; ++qp) {
          double diag_qp = 0;
          for (int cnode = 0; cnode < num_nodes; ++cnode) diag_qp += bf(cell, cnode, qp);
          diag += wbf(cell, rnode, qp) * diag_qp;
        }
        const Teuchos::Array<ST> vals(1, diag);
        if (is_static_graph) {
          this->add(global_row, cols(), vals());
        } else {
          ALBANY_ABORT("Albany is switching to static graph, so ProjectIPtoNodalField \n" << "response is not supported with dynamic graph!\n");
          // IKT, FIXME: does this case need to be implemented?
          Albany::addToGlobalRowValues(this->linear_op_, global_row, cols, vals);
        }
      }
    }
  }
};

typename ProjectIPtoNodalFieldManager::MassLinearOp*
ProjectIPtoNodalFieldManager::MassLinearOp::create(EMassLinearOpType::Enum type)
{
  switch (type) {
    case EMassLinearOpType::full: return new FullMassLinearOp();
    case EMassLinearOpType::lumped: return new LumpedMassLinearOp();
  }
  return nullptr;
}

template <typename Traits>
bool
ProjectIPtoNodalField<PHAL::AlbanyTraits::Residual, Traits>::initManager(Teuchos::ParameterList* const pl, std::string const& key_suffix)
{
  std::string const                  key = "ProjectIPtoNodalField_" + key_suffix;
  Teuchos::RCP<Adapt::NodalDataBase> ndb = p_state_mgr_->getNodalDataBase();
  bool const                         isr = ndb->isManagerRegistered(key);

  // When an external driver (e.g. Albany::NodalFieldProjector) reuses the
  // projection manager that the response path already created, it must NOT add
  // itself as a worker: the manager's worker count already matches the number of
  // evaluate sweeps that will be driven, and the existing manager carries the
  // correct nodal-database offset. Registering an extra worker would inflate the
  // expected count so the final solve never fires.
  bool const skip_worker = pl->get<bool>("Skip Worker Registration", false);

  if (isr)
    mgr_ = Teuchos::rcp_dynamic_cast<ProjectIPtoNodalFieldManager>(ndb->getManager(key));
  else {
    ALBANY_PANIC(
        skip_worker,
        "ProjectIPtoNodalField: 'Skip Worker Registration' was requested but no "
        "manager exists for key '" << key << "'. The reuse path requires the projection "
        "to have been set up already (e.g. via a 'Project IP to Nodal Field' response).");
    EMassLinearOpType::Enum mass_linear_op_type;
    std::string const&      mmstr = pl->get<std::string>("Mass Matrix Type", "Full");
    mass_linear_op_type           = EMassLinearOpType::fromString(mmstr);
    mgr_                          = Teuchos::rcp(new ProjectIPtoNodalFieldManager());
    mgr_->mass_linear_op          = Teuchos::rcp(ProjectIPtoNodalFieldManager::MassLinearOp::create(mass_linear_op_type));
    // Find out our starting position in the nodal database.
    mgr_->ndb_start = p_state_mgr_->getStateInfoStruct()->getNodalDataBase()->getVecsize();
    ndb->registerManager(key, mgr_);
  }
  if (!skip_worker) mgr_->registerWorker();
  return !isr;
}

template <typename Traits>
ProjectIPtoNodalField<PHAL::AlbanyTraits::Residual, Traits>::ProjectIPtoNodalField(
    Teuchos::ParameterList&              p,
    const Teuchos::RCP<Albany::Layouts>& dl,
    Albany::MeshSpecsStruct const*       mesh_specs)
    : ProjectIPtoNodalFieldBase<PHAL::AlbanyTraits::Residual, Traits>(dl),
      wBF(p.get<std::string>("Weighted BF Name"), dl->node_qp_scalar),
      BF(p.get<std::string>("BF Name"), dl->node_qp_scalar),
#if defined(PROJ_INTERP_TEST)
      coords_qp_(p.get<std::string>("Coordinate Vector Name"), dl->qp_gradient),
#endif
      coords_verts_(p.get<std::string>("Coordinate Vector Name"), dl->vertices_vector)
{
  // todo Some of this doesn't need to be done for all RFs in the case of
  // multiple EBs.

  this->addDependentField(wBF);
  this->addDependentField(BF);
#if defined(PROJ_INTERP_TEST)
  this->addDependentField(coords_qp_);
#endif
  this->addDependentField(coords_verts_);
  this->setName("ProjectIPtoNodalField<Residual>");

  quad_mgr_ = initQuadMgr(p, dl, mesh_specs);

  // Get and validate ProjectIPtoNodalField parameter list.
  Teuchos::ParameterList*                    plist   = p.get<Teuchos::ParameterList*>("Parameter List");
  Teuchos::RCP<Teuchos::ParameterList const> reflist = getValidProjectIPtoNodalFieldParameters();
  plist->validateParameters(*reflist, 0);

  output_to_exodus_ = plist->get<bool>("Output to File", true);

  // Number of quad points per cell and dimension.
  const Teuchos::RCP<PHX::DataLayout>& vector_dl = dl->qp_vector;
  const Teuchos::RCP<PHX::DataLayout>& node_dl   = dl->node_qp_vector;
  num_pts_                                       = vector_dl->extent(1);
  num_dims_                                      = vector_dl->extent(2);
  num_nodes_                                     = node_dl->extent(1);

  // Number of Fields is read from the input file; this is the number of named
  // fields (scalar, vector, or tensor) to transfer.
  num_fields_ = plist->get<int>("Number of Fields", 0);

  // Surface element prefix, if any.
  std::string const field_name_prefix = mesh_specs->ebName == "Surface Element" ? "surf_" : "";

  p_state_mgr_ = p.get<Albany::StateManager*>("State Manager Ptr");

  std::string const key_suffix = field_name_prefix + (num_fields_ > 0 ? plist->get<std::string>(Albany::strint("IP Field Name", 0)) : "");
  bool const        first      = initManager(plist, key_suffix);

  // Reproducible assembly (problem option): exact sums and a direct solve, so
  // that the projected fields do not depend on the partition.
  bool reproducible = false;
  if (p.isType<Teuchos::RCP<Teuchos::ParameterList>>("Parameters From Problem")) {
    auto pfp = p.get<Teuchos::RCP<Teuchos::ParameterList>>("Parameters From Problem");
    if (Teuchos::nonnull(pfp)) reproducible = pfp->get<bool>("Reproducible Assembly", false);
  }
  mgr_->exact = reproducible;

  // Resize field vectors.
  ip_field_names_.resize(num_fields_);
  ip_field_layouts_.resize(num_fields_);
  nodal_field_names_.resize(num_fields_);
  ip_fields_.resize(num_fields_);

  for (int field = 0; field < num_fields_; ++field) {
    ip_field_names_[field]    = field_name_prefix + plist->get<std::string>(Albany::strint("IP Field Name", field));
    nodal_field_names_[field] = "proj_nodal_" + ip_field_names_[field];
    ip_field_layouts_[field]  = EFieldLayout::fromString(plist->get<std::string>(Albany::strint("IP Field Layout", field)));

    Teuchos::RCP<PHX::DataLayout> qp_layout, node_node_layout;
    switch (ip_field_layouts_[field]) {
      case EFieldLayout::scalar:
        qp_layout        = dl->qp_scalar;
        node_node_layout = dl->node_node_scalar;
        break;
      case EFieldLayout::vector:
        qp_layout        = dl->qp_vector;
        node_node_layout = dl->node_node_vector;
        break;
      case EFieldLayout::tensor:
        qp_layout        = dl->qp_tensor;
        node_node_layout = dl->node_node_tensor;
        break;
    }
    ip_fields_[field] = PHX::MDField<ScalarT const>(ip_field_names_[field], qp_layout);
    // Incoming integration point field to transfer.
    this->addDependentField(ip_fields_[field].fieldTag());
    this->p_state_mgr_->registerNodalVectorStateVariable(
        nodal_field_names_[field], node_node_layout, dl->dummy, "all", "scalar", 0.0, false, output_to_exodus_);
  }

#if defined(PROJ_INTERP_TEST)
  ip_field_names_.push_back("linear");
  nodal_field_names_.push_back("proj_nodal_linear");
  ip_field_layouts_.push_back(EFieldLayout::scalar);
  test_ip_field_ = decltype(test_ip_field_)(ip_field_names_.back(), dl->qp_scalar);
  ip_fields_.push_back(PHX::MDField<ScalarT const>(ip_field_names_.back(), dl->qp_scalar));
  auto&                                                                           f = ip_fields_.back();
  typedef PHX::KokkosViewFactory<ScalarT, PHX::ExecutionSpace::array_layout, PHX::Device> ViewFactory;
  std::vector<PHX::index_size_type>                                               dims;
  dims.push_back(100);
  auto test_data = ViewFactory::buildView(f.fieldTag(), dims);
  f.setFieldData(test_data);
  test_ip_field_.setFieldData(test_data);
  p_state_mgr_->registerNodalVectorStateVariable(nodal_field_names_.back(), dl->node_node_scalar, dl->dummy, "all", "scalar", 0.0, false, output_to_exodus_);
#endif

  if (first) mgr_->ndb_numvecs = p_state_mgr_->getStateInfoStruct()->getNodalDataBase()->getVecsize() - mgr_->ndb_start;

  Teuchos::ParameterList* upl        = p.get<Teuchos::ParameterList*>("Parameter List");
  double const            solver_tol = upl->isType<double>("Solver Tolerance") ? upl->get<double>("Solver Tolerance") : 1e-12;
  {  // Send parameters to the solver.
    Teuchos::RCP<Teuchos::ParameterList> solver_list = Teuchos::rcp(new Teuchos::ParameterList);
    // Use what has been provided.
    if (plist->isSublist("Solver Options")) solver_list->setParameters(plist->sublist("Solver Options"));
    if (reproducible) {
      // A direct solve whose result does not depend on the distribution; an
      // iterative solver's would.
      solver_list->set<std::string>("Linear Solver Type", "Amesos2");
      solver_list->set<std::string>("Preconditioner Type", "None");
      auto& amesos2 = solver_list->sublist("Linear Solver Types").sublist("Amesos2");
      amesos2.set<std::string>("Solver Type", "KLU2");
      amesos2.sublist("Amesos2 Settings").sublist("KLU2").set<bool>("IsContiguous", false);
    }
    {  // Set the rest of the parameters to their default values.
      Teuchos::ParameterList pl;
      setDefaultSolverParameters(pl, solver_tol);
      solver_list->setParametersNotAlreadySet(pl);
    }
    linearSolverBuilder_.setParameterList(solver_list);
  }

  this->lowsFactory_ = createLinearSolveStrategy(this->linearSolverBuilder_);
  this->lowsFactory_->setVerbLevel(Teuchos::VERB_LOW);
}

template <typename Traits>
void
ProjectIPtoNodalField<PHAL::AlbanyTraits::Residual, Traits>::postRegistrationSetup(typename Traits::SetupData /* d */, PHX::FieldManager<Traits>& fm)
{
  this->utils.setFieldData(BF, fm);
  this->utils.setFieldData(wBF, fm);
  for (int field = 0; field < num_fields_; ++field) this->utils.setFieldData(ip_fields_[field], fm);
#if defined(PROJ_INTERP_TEST)
  this->utils.setFieldData(coords_qp_, fm);
#endif
  this->utils.setFieldData(coords_verts_, fm);
}

template <typename Traits>
void ProjectIPtoNodalField<PHAL::AlbanyTraits::Residual, Traits>::preEvaluate(typename Traits::PreEvalData /* workset */)
{
  int const  ctr      = mgr_->incrPreCounter();
  bool const am_first = ctr == 1;
  if (!am_first) return;

  // Reallocate the mass matrix for assembly. Since the matrix is overwritten by
  // a version used for linear algebra having a nonoverlapping row map, we can't
  // just resumeFill. ip_field also alternates between overlapping
  // and nonoverlapping maps and so must be reallocated.
  mgr_->ovl_graph_factory           = p_state_mgr_->getStateInfoStruct()->getNodalDataBase()->getNodalOpFactory();
  mgr_->mass_linear_op->is_static() = true;
  if (Teuchos::is_null(mgr_->ovl_graph_factory)) {
    ALBANY_ABORT("Construction of graph on the fly not implemented in \n" << "ProjectIPtoNodalField preEvaluate routine!\n");
    // IKT, FIXME: implement this case?
    // Otherwise, construct the graph on the fly.
    mgr_->mass_linear_op->is_static() = false;
    Teuchos::RCP<Thyra_VectorSpace const> const ovl_vs =
        (p_state_mgr_->getStateInfoStruct()->getNodalDataBase()->getNodalDataVector()->getOverlappedVectorSpace());
    // Enough for first-order hex, but only a hint.
    const size_t                                max_num_entries            = 27;
    Teuchos::RCP<Albany::ThyraCrsMatrixFactory> ovl_graph_factory_nonconst = Teuchos::rcp(new Albany::ThyraCrsMatrixFactory(ovl_vs, ovl_vs, max_num_entries));
    ovl_graph_factory_nonconst->fillComplete();
    mgr_->ovl_graph_factory = Teuchos::rcp_dynamic_cast<const Albany::ThyraCrsMatrixFactory>(ovl_graph_factory_nonconst);
  }
  mgr_->mass_linear_op->linear_op() = mgr_->ovl_graph_factory->createOp();
  mgr_->ip_field                    = Thyra::createMembers(mgr_->ovl_graph_factory->getRangeVectorSpace(), mgr_->ndb_numvecs);
  mgr_->ip_field->assign(0.0);

  auto& chunk_ops = mgr_->mass_linear_op->chunk_ops();
  chunk_ops.clear();
  mgr_->ip_chunks.clear();
  if (mgr_->exact) {
    for (int k = 0; k < Albany::ExactSum::K; ++k) {
      chunk_ops.push_back(mgr_->ovl_graph_factory->createOp());
      mgr_->ip_chunks.push_back(Thyra::createMembers(mgr_->ovl_graph_factory->getRangeVectorSpace(), mgr_->ndb_numvecs));
      mgr_->ip_chunks.back()->assign(0.0);
    }
  }
}

template <typename Traits>
void
ProjectIPtoNodalField<PHAL::AlbanyTraits::Residual, Traits>::fillRHS(const typename Traits::EvalData workset)
{
  Teuchos::RCP<Adapt::NodalDataVector>            node_data  = p_state_mgr_->getStateInfoStruct()->getNodalDataBase()->getNodalDataVector();
  const Teuchos::ArrayRCP<Teuchos::ArrayRCP<GO>>& wsElNodeID = workset.wsElNodeID;

  // IKT, note to self: the resulting array is indexed by
  // [numCols][numLocalVals]
  auto ip_field_nonconstView = Albany::getNonconstLocalData(mgr_->ip_field);

  int const num_fields = num_fields_
#if defined(PROJ_INTERP_TEST)
                         + 1
#endif
      ;

  // For a Tet<10> down-cast projection the RHS is integrated with the linear
  // Tet<4> weighted basis carried by the quadrature manager (4 corner nodes);
  // otherwise it uses the field manager's element basis over all nodes.
  bool const                                                tet4 = Teuchos::nonnull(quad_mgr_) && quad_mgr_->isTet4Projection();
  std::size_t const                                         proj_nodes = tet4 ? static_cast<std::size_t>(quad_mgr_->numProjNodes()) : num_nodes_;
  const PHX::MDField<const MeshScalarT, Cell, Node, QuadPoint>& wbf = tet4 ? quad_mgr_->wbf_const() : wBF;

  Teuchos::RCP<Thyra_VectorSpace const> ip_field_space      = mgr_->ip_field->col(0)->space();
  auto                                  ip_field_vs_indexer = Albany::createGlobalLocalIndexer(ip_field_space);

  // With reproducible assembly, split each contribution into the chunk
  // vectors instead (see ProjectIPtoNodalFieldManager::exact).
  Teuchos::Array<Teuchos::ArrayRCP<Teuchos::ArrayRCP<ST>>> chunk_views;
  for (auto const& chunk : mgr_->ip_chunks) chunk_views.push_back(Albany::getNonconstLocalData(chunk));
  auto const add = [&](int const col, LO const row, ST const value) {
    if (chunk_views.empty()) {
      ip_field_nonconstView[col][row] += value;
      return;
    }
    double c[Albany::ExactSum::K];
    Albany::ExactSum::split(value, c);
    for (int k = 0; k < Albany::ExactSum::K; ++k) chunk_views[k][col][row] += c[k];
  };
  for (int field = 0; field < num_fields; ++field) {
    int node_var_offset, node_var_ndofs;
    node_data->getNDofsAndOffset(nodal_field_names_[field], node_var_offset, node_var_ndofs);
    node_var_offset -= mgr_->ndb_start;
    for (unsigned int cell = 0; cell < workset.numCells; ++cell) {
      for (std::size_t node = 0; node < proj_nodes; ++node) {
        const GO global_row = wsElNodeID[cell][node];
        const LO local_row  = ip_field_vs_indexer->getLocalElement(global_row);
        for (std::size_t qp = 0; qp < num_pts_; ++qp) {
          switch (ip_field_layouts_[field]) {
            case EFieldLayout::scalar: add(node_var_offset, local_row, ip_fields_[field](cell, qp) * wbf(cell, node, qp)); break;
            case EFieldLayout::vector:
              for (std::size_t i = 0; i < num_dims_; ++i) {
                add(node_var_offset + i, local_row, ip_fields_[field](cell, qp, i) * wbf(cell, node, qp));
              }
              break;
            case EFieldLayout::tensor:
              for (std::size_t i = 0; i < num_dims_; ++i) {
                for (std::size_t j = 0; j < num_dims_; ++j) {
                  add(node_var_offset + j * num_dims_ + i, local_row, ip_fields_[field](cell, qp, i, j) * wbf(cell, node, qp));
                }
              }
              break;
          }
        }
      }
    }  // cell
  }  // field
}

#if defined(PROJ_INTERP_TEST)
// For Tet<10>, the rhs needs to be integrated with >= degree-3 quadrature to
// recover a linear function exactly.
static double
test_fn(double const x, double const y, double const z)
{
  return 1.5 * x - 0.8 * y + 1.1 * z;
}
#endif

template <typename Traits>
void
ProjectIPtoNodalField<PHAL::AlbanyTraits::Residual, Traits>::evaluateFields(typename Traits::EvalData workset)
{
  Albany::resumeFill(mgr_->mass_linear_op->linear_op());
  for (auto const& chunk : mgr_->mass_linear_op->chunk_ops()) Albany::resumeFill(chunk);
  if (Teuchos::nonnull(quad_mgr_)) {
    quad_mgr_->evaluateBasis(coords_verts_);
    mgr_->mass_linear_op->fill(workset, quad_mgr_->bf_const(), quad_mgr_->wbf_const());
  } else {
    mgr_->mass_linear_op->fill(workset, BF, wBF);
  }
#if defined(PROJ_INTERP_TEST)
  for (unsigned int cell = 0; cell < workset.numCells; ++cell)
    for (std::size_t qp = 0; qp < num_pts_; ++qp) test_ip_field_(cell, qp) = test_fn(coords_qp_(cell, qp, 0), coords_qp_(cell, qp, 1), coords_qp_(cell, qp, 2));
#endif
  fillRHS(workset);
}

template <typename Traits>
void ProjectIPtoNodalField<PHAL::AlbanyTraits::Residual, Traits>::postEvaluate(typename Traits::PostEvalData /* workset */)
{
  int const  ctr     = mgr_->incrPostCounter();
  bool const am_last = ctr == mgr_->nWorker();
  if (!am_last) return;
  mgr_->initCounters();

  typedef Teuchos::ScalarTraits<ST>::magnitudeType MT;

  Teuchos::RCP<Teuchos::FancyOStream> out = Teuchos::VerboseObjectBase::getDefaultOStream();

  // IKT, note to self: in original Tpetra code, we had the following
  // fillComplete. mgr_->mass_linear_op->linear_op()->fillComplete(); This is
  // not needed in the Thyra code b/c fillComplete gets called in createOp(),
  // which we call on mgr_->mass_linear_op->linear_op() in preEvaluate.

  // Right now, ip_field and mass_linear_op->linear_op() have the same
  // overlapping (row) map.
  //   1. If we're not using a preconditioner, then we could fillComplete the
  // mass matrix with valid 1-1 domain and range maps, export ip_field to b,
  // where b has the mass matrix's range map, and proceed. The linear algebra
  // using the matrix would be limited to matrix-vector products, which would
  // use these valid range and domain maps.
  //   2. However, we want to use Ifpack2, and Ifpack2 assumes the row map is
  // nonoverlapping. (This assumption makes sense because of the type of
  // operations Ifpack2 performs.) Hence I export mass matrix to a new matrix
  // having nonoverlapping row and col maps. As in case 1, I also have to create
  // a compatible b.
  {
    // Get overlapping and nonoverlapping maps.
    const Teuchos::RCP<const Thyra_LinearOp>& mm_ovl = mgr_->mass_linear_op->linear_op();
    if (!mgr_->mass_linear_op->is_static()) {
      ALBANY_ABORT("Albany is switching to static graph, so ProjectIPtoNodalField \n" << "response is not supported with dynamic graph!\n");
      // If this matrix was constructed without a graph, grab the graph now and
      // store it for possible reuse later.
      // IKT, FIXME: does this case need to be implemented?
      p_state_mgr_->getStateInfoStruct()->getNodalDataBase()->updateNodalGraph(mgr_->ovl_graph_factory);
    }
    Teuchos::RCP<Thyra_VectorSpace const> const ovl_space = mgr_->ovl_graph_factory->getRangeVectorSpace();
    Teuchos::RCP<Thyra_VectorSpace const> const space     = Albany::createOneToOneVectorSpace(ovl_space);
    // Export the mass matrix.
    // IKT, the last argument in the following line tells the code to use a
    // static profile to build the graph.  If this is not true, that needs to
    // change.
    // Albany::ThyraCrsMatrixFactory mm_graph_factory =
    //  Albany::ThyraCrsMatrixFactory(space, space,
    //  Albany::getGlobalMaxNumRowEntries(mm_ovl), true);
    // IKT, note to self: the following is an owned graph factory built from
    // an overlap graph factory
    Teuchos::RCP<Albany::ThyraCrsMatrixFactory> mm_graph_factory = Teuchos::rcp(new Albany::ThyraCrsMatrixFactory(space, space, mgr_->ovl_graph_factory));
    Teuchos::RCP<Thyra_LinearOp>                mm               = mm_graph_factory->createOp();
    // IKT, note to self: createOp calls fillComplete() on the matrix that is
    // returned before it is returned
    // IKT, note to self: cas_manager arguments are (owned, overlapped)
    auto cas_manager = Albany::createCombineAndScatterManager(space, ovl_space);
    // IKT, note to self: we are going from overlap space to owned space -> use
    // combine method Arguments of combine are (src, tgt) IKT, note to self: the
    // resumeFill and fillComplete before/after combine are critical!!
    Albany::resumeFill(mm);
    cas_manager->combine(mm_ovl, mm, Albany::CombineMode::ADD);
    if (mgr_->exact) {
      // Combine each chunk matrix into an owned one on the same graph, then
      // round the chunk sums of every entry into mm.
      int const                                  K = Albany::ExactSum::K;
      Teuchos::Array<Teuchos::RCP<Thyra_LinearOp>> owned;
      Teuchos::Array<Albany::DeviceLocalMatrix<ST>> chunks;
      for (int k = 0; k < K; ++k) {
        owned.push_back(mm_graph_factory->createOp());
        Albany::resumeFill(owned[k]);
        cas_manager->combine(mgr_->mass_linear_op->chunk_ops()[k], owned[k], Albany::CombineMode::ADD);
        chunks.push_back(Albany::getNonconstDeviceData(owned[k]));
      }
      auto       mm_local = Albany::getNonconstDeviceData(mm);
      auto const nnz      = mm_local.values.extent(0);
      double     S[Albany::ExactSum::K];
      for (std::size_t i = 0; i < nnz; ++i) {
        for (int k = 0; k < K; ++k) S[k] = chunks[k].values(i);
        mm_local.values(i) = Albany::ExactSum::combine(S);
      }
      mgr_->mass_linear_op->chunk_ops().clear();
    }
    Albany::fillComplete(mm);
    // We don't need the assemble form of the mass matrix any longer.
    mgr_->mass_linear_op->linear_op() = mm;
    // IKT, note to self: the original code has a fillComplete() here.  I don't
    // think we need it because createOp() calls fillComplete.
    // mm->fillComplete();

    // Element death can leave orphan nodes -- nodes whose surrounding
    // elements have all been removed. Such a node gets no contribution
    // to the projection mass matrix, so its row is entirely zero and A
    // becomes singular, which makes the (Block CG) projection solve
    // fail with "non-positive p^H*A*p". Give each orphan row a
    // representative diagonal so A stays SPD. The matching RHS entry is
    // also zero (no active element contributes the projected field
    // there), so the projected nodal value at an orphan node is 0.
    {
      Teuchos::RCP<Thyra_Vector> mm_diag;
      Albany::getDiagonalCopy(mm, mm_diag);
      Teuchos::ArrayRCP<const ST> const diag_data = Albany::getLocalData(mm_diag.getConst());
      LO const                          num_rows  = static_cast<LO>(diag_data.size());

      // Representative diagonal magnitude from the non-orphan rows.
      ST diag_sum   = 0.0;
      LO diag_count = 0;
      for (LO i = 0; i < num_rows; ++i) {
        if (diag_data[i] > 0.0) {
          diag_sum += diag_data[i];
          ++diag_count;
        }
      }
      ST diag_scale = (diag_count > 0) ? diag_sum / diag_count : 1.0;
      if (mgr_->exact) {
        // Average over all rows with an order-independent sum, as in
        // Application::fixOrphanNodesForElementDeath.
        std::vector<double> diags;
        for (LO i = 0; i < num_rows; ++i) {
          if (diag_data[i] > 0.0) diags.push_back(diag_data[i]);
        }
        auto const      comm        = Albany::getComm(mm->range());
        long long const local_count = static_cast<long long>(diags.size());
        long long       total_count = 0;
        Teuchos::reduceAll<int, long long>(*comm, Teuchos::REDUCE_SUM, 1, &local_count, &total_count);
        double const total = Albany::ExactSum::sumAll(*comm, Teuchos::ArrayView<double const>(diags.data(), diags.size()));
        diag_scale         = (total_count > 0) ? total / static_cast<double>(total_count) : 1.0;
      }

      // Read the column layout of each orphan row while the matrix is
      // fill-complete, then patch the diagonals under resumeFill.
      std::vector<LO>                 orphan_rows;
      std::vector<Teuchos::Array<LO>> orphan_cols;
      for (LO i = 0; i < num_rows; ++i) {
        if (diag_data[i] != 0.0) continue;
        Teuchos::Array<LO> indices;
        Teuchos::Array<ST> values;
        Albany::getLocalRowValues(mm, i, indices, values);
        if (indices.size() == 0) continue;
        orphan_rows.push_back(i);
        orphan_cols.push_back(indices);
      }

      if (!orphan_rows.empty()) {
        Albany::resumeFill(mm);
        for (size_t r = 0; r < orphan_rows.size(); ++r) {
          LO const                  row     = orphan_rows[r];
          Teuchos::Array<LO> const& indices = orphan_cols[r];
          Teuchos::Array<ST>        values(indices.size(), 0.0);
          for (int k = 0; k < indices.size(); ++k) {
            if (indices[k] == row) values[k] = diag_scale;
          }
          Albany::setLocalRowValues(mm, row, indices(), values());
        }
        Albany::fillComplete(mm);
      }
    }

    // Now export ip_field.
    // IKT, note to self: ipf has owned layout, since it is that of mm.
    Teuchos::RCP<Thyra_MultiVector> ipf = Thyra::createMembers(mm->range(), Albany::getNumVectors(mgr_->ip_field));
    // IKT, not to self: we are going from overlap space to owned space -> use
    // combine method Arguments of combine are (src, tgt)
    cas_manager->combine(mgr_->ip_field, ipf, Albany::CombineMode::ADD);
    if (mgr_->exact) {
      int const                                                K = Albany::ExactSum::K;
      Teuchos::Array<Teuchos::ArrayRCP<Teuchos::ArrayRCP<ST const>>> chunks;
      for (int k = 0; k < K; ++k) {
        auto owned = Thyra::createMembers(mm->range(), Albany::getNumVectors(mgr_->ip_field));
        owned->assign(0.0);
        cas_manager->combine(mgr_->ip_chunks[k], owned, Albany::CombineMode::ADD);
        chunks.push_back(Albany::getLocalData(owned.getConst()));
      }
      auto   ipf_data = Albany::getNonconstLocalData(ipf);
      double S[Albany::ExactSum::K];
      for (int col = 0; col < ipf_data.size(); ++col) {
        for (int row = 0; row < ipf_data[col].size(); ++row) {
          for (int k = 0; k < K; ++k) S[k] = chunks[k][col][row];
          ipf_data[col][row] = Albany::ExactSum::combine(S);
        }
      }
      mgr_->ip_chunks.clear();
    }
    // Don't need the assemble form of the ip_field either.
    mgr_->ip_field = ipf;
  }
  // Create x in A x = b.
  Teuchos::RCP<Thyra_MultiVector> node_projected_ip_field =
      Thyra::createMembers(mgr_->mass_linear_op->linear_op()->domain(), Albany::getNumVectors(mgr_->ip_field));
  node_projected_ip_field->assign(0.0);
  const Teuchos::RCP<Thyra_LinearOp>             A   = mgr_->mass_linear_op->linear_op();
  Teuchos::RCP<Thyra::LinearOpWithSolveBase<ST>> nsA = lowsFactory_->createOp();
  Thyra::initializeOp<ST>(*lowsFactory_, A, nsA.ptr());
  Teuchos::RCP<Thyra_MultiVector> x = node_projected_ip_field;
  Teuchos::RCP<Thyra_MultiVector> b = mgr_->ip_field;

  // Compute the column norms of the right-hand side b. If b = 0, no need to
  // proceed.
  Teuchos::Array<MT> norm_b(Albany::getNumVectors(mgr_->ip_field));
  Thyra::norms_2(*b, norm_b());
  bool b_is_zero = true;
  for (int i = 0; i < Albany::getNumVectors(mgr_->ip_field); ++i)
    if (norm_b[i] != 0) {
      b_is_zero = false;
      break;
    }
  if (mgr_->exact) {
    // A norm of tiny entries can underflow to zero on one partition and not on
    // another; test the entries themselves.
    int        local_nonzero = 0;
    auto const b_data        = Albany::getLocalData(b.getConst());
    for (int col = 0; col < b_data.size() && local_nonzero == 0; ++col) {
      for (auto const v : b_data[col]) {
        if (v != 0.0) {
          local_nonzero = 1;
          break;
        }
      }
    }
    int any_nonzero = 0;
    Teuchos::reduceAll<int, int>(*Albany::getComm(b->range()), Teuchos::REDUCE_MAX, 1, &local_nonzero, &any_nonzero);
    b_is_zero = (any_nonzero == 0);
  }
  if (b_is_zero) return;

  Thyra::SolveStatus<ST> solveStatus = Thyra::solve(*nsA, Thyra::NOTRANS, *b, x.ptr());
  {  // Store the overlapped vector data back in stk.
    Teuchos::RCP<Thyra_VectorSpace const> const ovl_space =
        (p_state_mgr_->getStateInfoStruct()->getNodalDataBase()->getNodalDataVector()->getOverlappedVectorSpace());
    Teuchos::RCP<Thyra_VectorSpace const> const space = node_projected_ip_field->col(0)->space();
    Teuchos::RCP<Thyra_MultiVector>             npif  = Thyra::createMembers(ovl_space, Albany::getNumVectors(node_projected_ip_field));
    npif->assign(0.0);
    // IKT, note to self: cas_manager arguments are (owned, overlapped)
    auto cas_manager = Albany::createCombineAndScatterManager(space, ovl_space);
    // IKT, not to self: we are going from owned space (node_projected_ip_field)
    // to overlap space (npif) -> use scatter method Arguments of scatter are
    // (src, tgt)
    cas_manager->scatter(node_projected_ip_field, npif, Albany::CombineMode::ADD);

    // Tet<10> down-cast projection: the linear Tet<4> projection above solved
    // for the 4 corner nodes; the 6 mid-side (edge) nodes got zero (empty rows,
    // regularized above). Fill them by linear interpolation -- each edge node is
    // the mean of its two endpoint corners -- matching a reference
    // implementation's higher-order-node interpolation (issue #12). Done on the overlap vector so
    // every local element's corner values are in reach; shared edge nodes get
    // the same mean on each rank, so the result stays consistent.
    if (Teuchos::nonnull(quad_mgr_) && quad_mgr_->isTet4Projection()) {
      static int const edge_ends[6][2] = {{0, 1}, {1, 2}, {0, 2}, {0, 3}, {1, 3}, {2, 3}};
      auto const&      wsElNodeID      = p_state_mgr_->getDiscretization()->getWsElNodeID();
      auto             npif_data       = Albany::getNonconstLocalData(npif);
      int const        ncols           = static_cast<int>(npif_data.size());
      auto             ovl_indexer     = Albany::createGlobalLocalIndexer(ovl_space);
      for (auto const& ws : wsElNodeID) {
        for (auto const& en : ws) {
          if (en.size() != 10) continue;  // only 10-node tets are down-cast
          LO c[4];
          for (int i = 0; i < 4; ++i) c[i] = ovl_indexer->getLocalElement(en[i]);
          for (int e = 0; e < 6; ++e) {
            LO const el = ovl_indexer->getLocalElement(en[4 + e]);
            LO const a = c[edge_ends[e][0]], b = c[edge_ends[e][1]];
            if (el < 0 || a < 0 || b < 0) continue;
            for (int col = 0; col < ncols; ++col) npif_data[col][el] = 0.5 * (npif_data[col][a] + npif_data[col][b]);
          }
        }
      }
    }
    p_state_mgr_->getStateInfoStruct()->getNodalDataBase()->getNodalDataVector()->saveNodalDataState(npif, mgr_->ndb_start);
  }
  bbcc++;
}

}  // namespace LCM
