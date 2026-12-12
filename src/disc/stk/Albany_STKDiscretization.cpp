// Albany 3.0: Copyright 2016 National Technology & Engineering Solutions of
// Sandia, LLC (NTESS). This Software is released under the BSD license detailed
// in the file license.txt in the top-level Albany directory.

#include "Albany_STKDiscretization.hpp"

#include <Albany_CommUtils.hpp>
#include <Albany_ThyraUtils.hpp>
#include <limits>
#include <unordered_set>

#include "Albany_EntityDimension.hpp"
#include "Albany_CombineAndScatterManager.hpp"
#include "Albany_GlobalLocalIndexer.hpp"
#include "Albany_Macros.hpp"
#include "Albany_NodalGraphUtils.hpp"
#include "Albany_STKNodeFieldContainer.hpp"
#include "Albany_Utils.hpp"
#include "Teuchos_RCPStdSharedPtrConversions.hpp"

#if defined(ALBANY_CONTACT)
#include "Albany_ContactManager.hpp"
#endif

#include <Ionit_Initializer.h>
#include <netcdf.h>

#include <Intrepid2_Basis.hpp>
#include <Intrepid2_CellTools.hpp>
#include <Intrepid2_HGRAD_QUAD_Cn_FEM.hpp>
#include <Shards_BasicTopologies.hpp>
#include <fstream>
#include <iostream>
#include <stk_mesh/base/Entity.hpp>
#include <stk_mesh/base/FieldData.hpp>
#include <stk_mesh/base/EntityValues.hpp>
#include <stk_mesh/base/FEMHelpers.hpp>
#include <stk_mesh/base/GetEntities.hpp>
#include <stk_mesh/base/Selector.hpp>
#include <stk_util/parallel/Parallel.hpp>
#include <string>

#if defined(ALBANY_PAR_NETCDF)
extern "C" {
#include <netcdf_par.h>
}
#endif

#include <PHAL_Dimension.hpp>
#include <algorithm>

// Uncomment the following line if you want debug output to be printed to screen

constexpr double pi = 3.1415926535897932385;

namespace {
std::vector<double>
spherical_to_cart(std::pair<double, double> const& sphere)
{
  double const        radius_of_earth = 1;
  std::vector<double> cart(3);

  cart[0] = radius_of_earth * std::cos(sphere.first) * std::cos(sphere.second);
  cart[1] = radius_of_earth * std::cos(sphere.first) * std::sin(sphere.second);
  cart[2] = radius_of_earth * std::sin(sphere.first);

  return cart;
}

double
distance(double const* x, double const* y)
{
  double const d = std::sqrt((x[0] - y[0]) * (x[0] - y[0]) + (x[1] - y[1]) * (x[1] - y[1]) + (x[2] - y[2]) * (x[2] - y[2]));
  return d;
}

double
distance(std::vector<double> const& x, std::vector<double> const& y)
{
  double const d = std::sqrt((x[0] - y[0]) * (x[0] - y[0]) + (x[1] - y[1]) * (x[1] - y[1]) + (x[2] - y[2]) * (x[2] - y[2]));
  return d;
}

bool
point_inside(const Teuchos::ArrayRCP<double*>& coords, std::vector<double> const& sphere_xyz)
{
  // first check if point is near the element:
  double const        tol_inside = 1e-12;
  double const        elem_diam  = std::max(::distance(coords[0], coords[2]), ::distance(coords[1], coords[3]));
  std::vector<double> center(3, 0);
  for (unsigned i = 0; i < 4; ++i) {
    for (unsigned j = 0; j < 3; ++j) {
      center[j] += coords[i][j];
    }
  }
  for (unsigned j = 0; j < 3; ++j) {
    center[j] /= 4;
  }
  bool inside = true;

  if (::distance(&center[0], &sphere_xyz[0]) > 1.0 * elem_diam) {
    inside = false;
  }

  unsigned j = 3;
  for (unsigned i = 0; i < 4 && inside; ++i) {
    std::vector<double> cross(3);
    // outward normal to plane containing j->i edge:  corner(i) x corner(j)
    // sphere dot (corner(i) x corner(j) ) = negative if inside
    cross[0]             = coords[i][1] * coords[j][2] - coords[i][2] * coords[j][1];
    cross[1]             = -(coords[i][0] * coords[j][2] - coords[i][2] * coords[j][0]);
    cross[2]             = coords[i][0] * coords[j][1] - coords[i][1] * coords[j][0];
    j                    = i;
    double const dotprod = cross[0] * sphere_xyz[0] + cross[1] * sphere_xyz[1] + cross[2] * sphere_xyz[2];

    // dot product is proportional to elem_diam. positive means outside,
    // but allow machine precision tolorence:
    if (tol_inside * elem_diam < dotprod) {
      inside = false;
    }
  }
  return inside;
}

const Teuchos::RCP<Intrepid2::Basis<PHX::Device, RealType, RealType>>
Basis(int const C)
{
  // Static types
  typedef Kokkos::DynRankView<RealType, PHX::Device>        Field_t;
  typedef Intrepid2::Basis<PHX::Device, RealType, RealType> Basis_t;
  static const Teuchos::RCP<Basis_t>                        HGRAD_Basis_4 = Teuchos::rcp(new Intrepid2::Basis_HGRAD_QUAD_C1_FEM<PHX::Device>());
  static const Teuchos::RCP<Basis_t>                        HGRAD_Basis_9 = Teuchos::rcp(new Intrepid2::Basis_HGRAD_QUAD_C2_FEM<PHX::Device>());

  // Check for valid value of C
  int deg = (int)std::sqrt((double)C);
  ALBANY_PANIC(
      deg * deg != C || deg < 2,
      " Albany_STKDiscretization Error Basis not perfect "
      "square > 1"
          << std::endl);

  // Quick return for linear or quad
  if (C == 4) {
    return HGRAD_Basis_4;
  }
  if (C == 9) {
    return HGRAD_Basis_9;
  }

  // Spectral bases
  return Teuchos::rcp(new Intrepid2::Basis_HGRAD_QUAD_Cn_FEM<PHX::Device>(deg, Intrepid2::POINTTYPE_WARPBLEND));
}

double
value(std::vector<double> const& soln, std::pair<double, double> const& ref)
{
  int const                                                             C           = soln.size();
  const Teuchos::RCP<Intrepid2::Basis<PHX::Device, RealType, RealType>> HGRAD_Basis = Basis(C);

  int const                                  numPoints = 1;
  Kokkos::DynRankView<RealType, PHX::Device> basisVals("SSS", C, numPoints);
  Kokkos::DynRankView<RealType, PHX::Device> tempPoints("SSS", numPoints, 2);
  tempPoints(0, 0) = ref.first;
  tempPoints(0, 1) = ref.second;

  HGRAD_Basis->getValues(basisVals, tempPoints, Intrepid2::OPERATOR_VALUE);

  double x = 0;
  for (int j = 0; j < C; ++j) {
    x += soln[j] * basisVals(j, 0);
  }
  return x;
}

void
value(double x[3], const Teuchos::ArrayRCP<double*>& coords, std::pair<double, double> const& ref)
{
  int const                                                             C           = coords.size();
  const Teuchos::RCP<Intrepid2::Basis<PHX::Device, RealType, RealType>> HGRAD_Basis = Basis(C);

  int const                                  numPoints = 1;
  Kokkos::DynRankView<RealType, PHX::Device> basisVals("SSS", C, numPoints);
  Kokkos::DynRankView<RealType, PHX::Device> tempPoints("SSS", numPoints, 2);
  tempPoints(0, 0) = ref.first;
  tempPoints(0, 1) = ref.second;

  HGRAD_Basis->getValues(basisVals, tempPoints, Intrepid2::OPERATOR_VALUE);

  for (unsigned i = 0; i < 3; ++i) {
    x[i] = 0;
  }
  for (unsigned i = 0; i < 3; ++i) {
    for (int j = 0; j < C; ++j) {
      x[i] += coords[j][i] * basisVals(j, 0);
    }
  }
}

void
grad(double x[3][2], const Teuchos::ArrayRCP<double*>& coords, std::pair<double, double> const& ref)
{
  int const                                                             C           = coords.size();
  const Teuchos::RCP<Intrepid2::Basis<PHX::Device, RealType, RealType>> HGRAD_Basis = Basis(C);

  int const                                  numPoints = 1;
  Kokkos::DynRankView<RealType, PHX::Device> basisGrad("SSS", C, numPoints, 2);
  Kokkos::DynRankView<RealType, PHX::Device> tempPoints("SSS", numPoints, 2);
  tempPoints(0, 0) = ref.first;
  tempPoints(0, 1) = ref.second;

  HGRAD_Basis->getValues(basisGrad, tempPoints, Intrepid2::OPERATOR_GRAD);

  for (unsigned i = 0; i < 3; ++i) {
    x[i][0] = x[i][1] = 0;
  }
  for (unsigned i = 0; i < 3; ++i) {
    for (int j = 0; j < C; ++j) {
      x[i][0] += coords[j][i] * basisGrad(j, 0, 0);
      x[i][1] += coords[j][i] * basisGrad(j, 0, 1);
    }
  }
}

std::pair<double, double>
ref2sphere(const Teuchos::ArrayRCP<double*>& coords, std::pair<double, double> const& ref)
{
  static double const DIST_THRESHOLD = 1.0e-9;

  double x[3];
  value(x, coords, ref);

  double const r = std::sqrt(x[0] * x[0] + x[1] * x[1] + x[2] * x[2]);

  for (unsigned i = 0; i < 3; ++i) {
    x[i] /= r;
  }

  std::pair<double, double> sphere(std::asin(x[2]), std::atan2(x[1], x[0]));

  // ==========================================================
  // enforce three facts:
  // 1) lon at poles is defined to be zero
  // 2) Grid points must be separated by about .01 Meter (on earth)
  //   from pole to be considered "not the pole".
  // 3) range of lon is { 0<= lon < 2*PI }
  // ==========================================================

  if (std::abs(std::abs(sphere.first) - pi / 2) < DIST_THRESHOLD) {
    sphere.second = 0;
  } else if (sphere.second < 0) {
    sphere.second += 2 * pi;
  }

  return sphere;
}

void
Dmap(const Teuchos::ArrayRCP<double*>& coords, std::pair<double, double> const& sphere, std::pair<double, double> const& ref, double D[][2])
{
  double const th     = sphere.first;
  double const lam    = sphere.second;
  double const sinlam = std::sin(lam);
  double const sinth  = std::sin(th);
  double const coslam = std::cos(lam);
  double const costh  = std::cos(th);

  double const D1[2][3] = {{-sinlam, coslam, 0}, {0, 0, 1}};

  double const D2[3][3] = {
      {sinlam * sinlam * costh * costh + sinth * sinth, -sinlam * coslam * costh * costh, -coslam * sinth * costh},
      {-sinlam * coslam * costh * costh, coslam * coslam * costh * costh + sinth * sinth, -sinlam * sinth * costh},
      {-coslam * sinth, -sinlam * sinth, costh}};

  double D3[3][2] = {{0}};
  grad(D3, coords, ref);

  double D4[3][2] = {{0}};
  for (unsigned i = 0; i < 3; ++i) {
    for (unsigned j = 0; j < 2; ++j) {
      for (unsigned k = 0; k < 3; ++k) {
        D4[i][j] += D2[i][k] * D3[k][j];
      }
    }
  }

  for (unsigned i = 0; i < 2; ++i) {
    for (unsigned j = 0; j < 2; ++j) {
      D[i][j] = 0;
    }
  }

  for (unsigned i = 0; i < 2; ++i) {
    for (unsigned j = 0; j < 2; ++j) {
      for (unsigned k = 0; k < 3; ++k) {
        D[i][j] += D1[i][k] * D4[k][j];
      }
    }
  }
}

std::pair<double, double>
parametric_coordinates(const Teuchos::ArrayRCP<double*>& coords, std::pair<double, double> const& sphere)
{
  static double const       tol_sq      = 1e-26;
  static const unsigned     MAX_NR_ITER = 10;
  double                    costh       = std::cos(sphere.first);
  double                    D[2][2], Dinv[2][2];
  double                    resa = 1;
  double                    resb = 1;
  std::pair<double, double> ref(0, 0);  // initial guess is center of element.

  for (unsigned i = 0; i < MAX_NR_ITER && tol_sq < (costh * resb * resb + resa * resa); ++i) {
    std::pair<double, double> const sph = ref2sphere(coords, ref);
    resa                                = sph.first - sphere.first;
    resb                                = sph.second - sphere.second;

    if (resb > pi) {
      resb -= 2 * pi;
    }
    if (resb < -pi) {
      resb += 2 * pi;
    }

    Dmap(coords, sph, ref, D);
    double const detD = D[0][0] * D[1][1] - D[0][1] * D[1][0];
    Dinv[0][0]        = D[1][1] / detD;
    Dinv[0][1]        = -D[0][1] / detD;
    Dinv[1][0]        = -D[1][0] / detD;
    Dinv[1][1]        = D[0][0] / detD;

    std::pair<double, double> const del(Dinv[0][0] * costh * resb + Dinv[0][1] * resa, Dinv[1][0] * costh * resb + Dinv[1][1] * resa);
    ref.first -= del.first;
    ref.second -= del.second;
  }
  return ref;
}

std::pair<bool, std::pair<unsigned, unsigned>> const
point_in_element(
    std::pair<double, double> const&                                                 sphere,
    const Albany::WorksetArray<Teuchos::ArrayRCP<Teuchos::ArrayRCP<double*>>>::type& coords,
    std::pair<double, double>&                                                       parametric)
{
  std::vector<double> const                      sphere_xyz = spherical_to_cart(sphere);
  std::pair<bool, std::pair<unsigned, unsigned>> element(false, std::pair<unsigned, unsigned>(0, 0));

  for (unsigned i = 0; i < coords.size() && !element.first; ++i) {
    for (unsigned j = 0; j < coords[i].size() && !element.first; ++j) {
      bool const found = point_inside(coords[i][j], sphere_xyz);
      if (found) {
        parametric = parametric_coordinates(coords[i][j], sphere);
        if (parametric.first < -1) parametric.first = -1;
        if (parametric.second < -1) parametric.second = -1;
        if (1 < parametric.first) parametric.first = 1;
        if (1 < parametric.second) parametric.second = 1;
        element.first         = true;
        element.second.first  = i;
        element.second.second = j;
      }
    }
  }
  return element;
}

void
setup_latlon_interp(
    const unsigned                                                                                 nlat,
    double const                                                                                   nlon,
    const Albany::WorksetArray<Teuchos::ArrayRCP<Teuchos::ArrayRCP<double*>>>::type&               coords,
    Albany::WorksetArray<Teuchos::ArrayRCP<std::vector<Albany::STKDiscretization::interp>>>::type& interpdata,
    const Teuchos::RCP<Teuchos_Comm const>                                                         comm)
{
  double                   err  = 0;
  const long long unsigned rank = comm->getRank();
  std::vector<double>      lat(nlat);
  std::vector<double>      lon(nlon);

  unsigned count = 0;
  for (unsigned i = 0; i < nlat; ++i) lat[i] = -pi / 2 + i * pi / (nlat - 1);
  for (unsigned j = 0; j < nlon; ++j) lon[j] = 2 * j * pi / nlon;
  for (unsigned i = 0; i < nlat; ++i) {
    for (unsigned j = 0; j < nlon; ++j) {
      std::pair<double, double> const                      sphere(lat[i], lon[j]);
      std::pair<double, double>                            paramtric;
      std::pair<bool, std::pair<unsigned, unsigned>> const element = point_in_element(sphere, coords, paramtric);
      if (element.first) {
        // compute error: map 'cart' back to sphere and compare with original
        // interpolation point:
        const unsigned            b           = element.second.first;
        const unsigned            e           = element.second.second;
        std::vector<double> const sphere2_xyz = spherical_to_cart(ref2sphere(coords[b][e], paramtric));
        std::vector<double> const sphere_xyz  = spherical_to_cart(sphere);
        err                                   = std::max(err, ::distance(&sphere2_xyz[0], &sphere_xyz[0]));
        Albany::STKDiscretization::interp interp;
        interp.parametric_coords  = paramtric;
        interp.latitude_longitude = std::pair<unsigned, unsigned>(i, j);
        interpdata[b][e].push_back(interp);
        ++count;
      }
    }
    if (!rank && (!(i % 64) || i == nlat - 1)) std::cout << "Finished Latitude " << i << " of " << nlat << std::endl;
  }
  if (!rank) std::cout << "Max interpolation point search error: " << err << std::endl;
}

}  // anonymous namespace

namespace Albany {

STKDiscretization::STKDiscretization(
    const Teuchos::RCP<Teuchos::ParameterList>&    discParams_,
    Teuchos::RCP<Albany::AbstractSTKMeshStruct>&   stkMeshStruct_,
    const Teuchos::RCP<Teuchos_Comm const>&        comm_,
    const Teuchos::RCP<Albany::RigidBodyModes>&    rigidBodyModes_,
    std::map<int, std::vector<std::string>> const& sideSetEquations_)
    : previous_time_label(-1.0e32),
      out(Teuchos::VerboseObjectBase::getDefaultOStream()),
      metaData(*stkMeshStruct_->metaData),
      bulkData(*stkMeshStruct_->bulkData),
      comm(comm_),
      neq(stkMeshStruct_->neq),
      sideSetEquations(sideSetEquations_),
      rigidBodyModes(rigidBodyModes_),
      stkMeshStruct(stkMeshStruct_),
      discParams(discParams_),
      interleavedOrdering(stkMeshStruct_->interleavedOrdering)
{
  const bool disable_init_exo_output = discParams_->get<bool>("Disable Exodus Output Initial Time", false);
  if (disable_init_exo_output == true) output_initial_soln_to_exo_file = false;
}

STKDiscretization::~STKDiscretization()
{
  if (stkMeshStruct->cdfOutput) {
    if (netCDFp) {
      int const ierr = nc_close(netCDFp);
      ALBANY_ASSERT(ierr == 0, "nc_close returned error code " << ierr << " - " << nc_strerror(ierr));
    }
  }

  for (size_t i = 0; i < toDelete.size(); i++) delete[] toDelete[i];
}

void
STKDiscretization::printConnectivity() const
{
  comm->barrier();
  for (int rank = 0; rank < comm->getSize(); ++rank) {
    comm->barrier();
    if (rank == comm->getRank()) {
      std::cout << std::endl << "Process rank " << rank << std::endl;
      for (int ibuck = 0; ibuck < wsElNodeID.size(); ++ibuck) {
        std::cout << "  Bucket " << ibuck << std::endl;
        for (int ielem = 0; ielem < wsElNodeID[ibuck].size(); ++ielem) {
          int numNodes = wsElNodeID[ibuck][ielem].size();
          std::cout << "    Element " << ielem << ": Nodes = ";
          for (int inode = 0; inode < numNodes; ++inode) std::cout << wsElNodeID[ibuck][ielem][inode] << " ";
          std::cout << std::endl;
        }
      }
    }
    comm->barrier();
  }
}

Teuchos::RCP<Thyra_VectorSpace const>
STKDiscretization::getVectorSpace(std::string const& field_name) const
{
  return nodalDOFsStructContainer.getDOFsStruct(field_name).vs;
}

Teuchos::RCP<Thyra_VectorSpace const>
STKDiscretization::getNodeVectorSpace(std::string const& field_name) const
{
  return nodalDOFsStructContainer.getDOFsStruct(field_name).node_vs;
}

Teuchos::RCP<Thyra_VectorSpace const>
STKDiscretization::getOverlapVectorSpace(std::string const& field_name) const
{
  return nodalDOFsStructContainer.getDOFsStruct(field_name).overlap_vs;
}

Teuchos::RCP<Thyra_VectorSpace const>
STKDiscretization::getOverlapNodeVectorSpace(std::string const& field_name) const
{
  return nodalDOFsStructContainer.getDOFsStruct(field_name).overlap_node_vs;
}

void
STKDiscretization::printCoords() const
{
  std::cout << "Processor " << bulkData.parallel_rank() << " has " << coords.size() << " worksets.\n";
  for (int ws = 0; ws < coords.size(); ws++) {
    for (int e = 0; e < coords[ws].size(); e++) {
      for (int j = 0; j < coords[ws][e].size(); j++) {
        std::cout << "Coord for workset: " << ws << " element: " << e << " node: " << j << " x, y, z: " << coords[ws][e][j][0] << ", " << coords[ws][e][j][1]
                  << ", " << coords[ws][e][j][2] << std::endl;
      }
    }
  }
}

const Teuchos::ArrayRCP<double>&
STKDiscretization::getCoordinates() const
{
  // Coordinates are computed here, and not precomputed,
  // since the mesh can move in shape opt problems

  AbstractSTKFieldContainer::VectorFieldType* coordinates_field = stkMeshStruct->getCoordinatesField();
  auto coordsData = coordinates_field->data<stk::mesh::ReadWrite>();

  int const meshDim         = stkMeshStruct->numDim;
  auto      ov_node_indexer = createGlobalLocalIndexer(m_overlap_node_vs);
  for (int i = 0; i < numOverlapNodes; i++) {
    GO  node_gid = gid(overlapnodes[i]);
    int node_lid = ov_node_indexer->getLocalElement(node_gid);

    auto x = entity_view(coordsData, overlapnodes[i]);
    for (int dim = 0; dim < meshDim; ++dim) {
      coordinates[meshDim * node_lid + dim] = x[dim];
    }
  }

  return coordinates;
}

// These methods were added to support mesh adaptation
void
STKDiscretization::setCoordinates(const Teuchos::ArrayRCP<double const>& /* c */)
{
  ALBANY_ABORT("STKDiscretization::setCoordinates is not implemented.");
}

void
STKDiscretization::setReferenceConfigurationManager(const Teuchos::RCP<AAdapt::rc::Manager>& /* rcm */)
{
  ALBANY_ABORT(
      "STKDiscretization::setReferenceConfigurationManager is not "
      "implemented.");
}

// The function transformMesh() maps a unit cube domain by applying a
// transformation to the mesh.
void
STKDiscretization::transformMesh()
{
  using std::cout;
  using std::endl;
  AbstractSTKFieldContainer::VectorFieldType* coordinates_field = stkMeshStruct->getCoordinatesField();
  auto coordsData = coordinates_field->data<stk::mesh::ReadWrite>();
  std::string                                 transformType     = stkMeshStruct->transformType;

  if (transformType == "None") {
  } else if (transformType == "Spherical") {
    // This form takes a mesh of a square / cube and transforms it into a mesh
    // of a circle/sphere
    int const numDim = stkMeshStruct->numDim;
    for (int i = 0; i < numOverlapNodes; i++) {
      auto x = entity_view(coordsData, overlapnodes[i]);
      double  r = 0.0;
      for (int n = 0; n < numDim; n++) {
        r += x[n] * x[n];
      }
      r = sqrt(r);
      for (int n = 0; n < numDim; n++) {
        // FIXME: there could be division by 0 here!
        x[n] = x[n] / r;
      }
    }
  } else if (transformType == "Shift") {
    //*out << "Shift!\n";
    double xshift = stkMeshStruct->xShift;
    double yshift = stkMeshStruct->yShift;
    double zshift = stkMeshStruct->zShift;
    //*out << "xshift, yshift, zshift = " << xshift << ", " << yshift << ", " <<
    // zshift << '\n';
    int const numDim = stkMeshStruct->numDim;
    //*out << "numDim = " << numDim << '\n';
    if (numDim >= 0) {
      for (int i = 0; i < numOverlapNodes; i++) {
        auto x = entity_view(coordsData, overlapnodes[i]);
        x[0]      = xshift + x[0];
      }
    }
    if (numDim >= 1) {
      for (int i = 0; i < numOverlapNodes; i++) {
        auto x = entity_view(coordsData, overlapnodes[i]);
        x[1]      = yshift + x[1];
      }
    }
    if (numDim >= 1) {
      for (int i = 0; i < numOverlapNodes; i++) {
        auto x = entity_view(coordsData, overlapnodes[i]);
        x[2]      = zshift + x[2];
      }
    }
  } else if (transformType == "Tanh Boundary Layer") {

    /* The way this transform type works is it takes a uniform STK mesh of [0,L]
   generated within Albany and applies the following transformation to it:

   x = L*(1.0 - tanh(beta*(L-x)))/tanh(beta*L))

   for a specified double beta (and similarly for x and y coordinates).  The
   result is a mesh that is finer near x = 0 and coarser near x = L.  The
   relative coarseness/fineness is controlled by the parameter beta: large beta
   => finer boundary layer near x = 0.  If beta = 0, no tranformation is
   applied.*/

    Teuchos::Array<double> betas  = stkMeshStruct->betas_BLtransform;
    int const              numDim = stkMeshStruct->numDim;
    ALBANY_ASSERT(
        betas.length() >= numDim,
        "\n Length of Betas BL Transform array (= " << betas.length() << ") cannot be "
                                                    << " < numDim (= " << numDim << ")!\n");

    Teuchos::Array<double> scales = stkMeshStruct->scales;

    ALBANY_ASSERT(
        scales.length() == numDim,
        "\n Length of scales array (= " << scales.length() << ") must equal numDim (= " << numDim << ") to use transformType = Tanh Boundary Layer!\n");

    double beta;
    double scale;
    if (numDim >= 0) {
      beta  = betas[0];
      scale = scales[0];
      if (std::abs(beta) > 1.0e-12) {
        for (int i = 0; i < numOverlapNodes; i++) {
          auto x = entity_view(coordsData, overlapnodes[i]);
          x[0]      = scale * (1.0 - tanh(beta * (scale - x[0])) / tanh(scale * beta));
        }
      }
    }
    if (numDim >= 1) {
      beta  = betas[1];
      scale = scales[1];
      if (std::abs(beta) > 1.0e-12) {
        for (int i = 0; i < numOverlapNodes; i++) {
          auto x = entity_view(coordsData, overlapnodes[i]);
          x[1]      = scale * (1.0 - tanh(beta * (scale - x[1])) / tanh(scale * beta));
        }
      }
    }
    if (numDim >= 2) {
      beta  = betas[2];
      scale = scales[2];
      if (std::abs(beta) > 1.0e-12) {
        for (int i = 0; i < numOverlapNodes; i++) {
          auto x = entity_view(coordsData, overlapnodes[i]);
          x[2]      = scale * (1.0 - tanh(beta * (scale - x[2])) / tanh(scale * beta));
        }
      }
    }

  } else if (transformType == "ISMIP-HOM Test A") {
    double L     = stkMeshStruct->felixL;
    double alpha = stkMeshStruct->felixAlpha;
    alpha        = alpha * pi / 180;  // convert alpha, read in from ParameterList, to radians
    stkMeshStruct->PBCStruct.scale[0] *= L;
    stkMeshStruct->PBCStruct.scale[1] *= L;
    stk::mesh::Field<double>* surfaceHeight_field = metaData.get_field<double>(stk::topology::NODE_RANK, "surface_height");
    auto surfaceHeightData = surfaceHeight_field->data<stk::mesh::ReadWrite>();
    for (int i = 0; i < numOverlapNodes; i++) {
      auto x = entity_view(coordsData, overlapnodes[i]);
      x[0]                                                          = L * x[0];
      x[1]                                                          = L * x[1];
      double s                                                      = -x[0] * tan(alpha);
      double b                                                      = s - 1.0 + 0.5 * sin(2 * pi / L * x[0]) * sin(2 * pi / L * x[1]);
      x[2]                                                          = s * x[2] + b * (1 - x[2]);
      surfaceHeightData.entity_values(overlapnodes[i])() = s;
    }
  } else if (transformType == "ISMIP-HOM Test B") {
    double L     = stkMeshStruct->felixL;
    double alpha = stkMeshStruct->felixAlpha;
    alpha        = alpha * pi / 180;  // convert alpha, read in from ParameterList, to radians
    stkMeshStruct->PBCStruct.scale[0] *= L;
    stkMeshStruct->PBCStruct.scale[1] *= L;
    stk::mesh::Field<double>* surfaceHeight_field = metaData.get_field<double>(stk::topology::NODE_RANK, "surface_height");
    auto surfaceHeightData = surfaceHeight_field->data<stk::mesh::ReadWrite>();
    for (int i = 0; i < numOverlapNodes; i++) {
      auto x = entity_view(coordsData, overlapnodes[i]);
      x[0]                                                          = L * x[0];
      x[1]                                                          = L * x[1];
      double s                                                      = -x[0] * tan(alpha);
      double b                                                      = s - 1.0 + 0.5 * sin(2 * pi / L * x[0]);
      x[2]                                                          = s * x[2] + b * (1 - x[2]);
      surfaceHeightData.entity_values(overlapnodes[i])() = s;
    }
  } else if ((transformType == "ISMIP-HOM Test C") || (transformType == "ISMIP-HOM Test D")) {
    double L     = stkMeshStruct->felixL;
    double alpha = stkMeshStruct->felixAlpha;
    alpha        = alpha * pi / 180;  // convert alpha, read in from ParameterList, to radians
    stkMeshStruct->PBCStruct.scale[0] *= L;
    stkMeshStruct->PBCStruct.scale[1] *= L;
    stk::mesh::Field<double>* surfaceHeight_field = metaData.get_field<double>(stk::topology::NODE_RANK, "surface_height");
    auto surfaceHeightData = surfaceHeight_field->data<stk::mesh::ReadWrite>();
    for (int i = 0; i < numOverlapNodes; i++) {
      auto x = entity_view(coordsData, overlapnodes[i]);
      x[0]                                                          = L * x[0];
      x[1]                                                          = L * x[1];
      double s                                                      = -x[0] * tan(alpha);
      double b                                                      = s - 1.0;
      x[2]                                                          = s * x[2] + b * (1 - x[2]);
      surfaceHeightData.entity_values(overlapnodes[i])() = s;
    }
  } else if (transformType == "Dome") {
    double L = 0.7071 * 30;
    stkMeshStruct->PBCStruct.scale[0] *= L;
    stkMeshStruct->PBCStruct.scale[1] *= L;
    stk::mesh::Field<double>* surfaceHeight_field = metaData.get_field<double>(stk::topology::NODE_RANK, "surface_height");
    auto surfaceHeightData = surfaceHeight_field->data<stk::mesh::ReadWrite>();
    for (int i = 0; i < numOverlapNodes; i++) {
      auto x = entity_view(coordsData, overlapnodes[i]);
      x[0]                                                          = L * x[0];
      x[1]                                                          = L * x[1];
      double s                                                      = 0.7071 * sqrt(450.0 - x[0] * x[0] - x[1] * x[1]) / sqrt(450.0);
      x[2]                                                          = s * x[2];
      surfaceHeightData.entity_values(overlapnodes[i])() = s;
    }
  } else if (transformType == "Confined Shelf") {
    double L = stkMeshStruct->felixL;
    cout << "L: " << L << endl;
    stkMeshStruct->PBCStruct.scale[0] *= L;
    stkMeshStruct->PBCStruct.scale[1] *= L;
    stk::mesh::Field<double>* surfaceHeight_field = metaData.get_field<double>(stk::topology::NODE_RANK, "surface_height");
    auto surfaceHeightData = surfaceHeight_field->data<stk::mesh::ReadWrite>();
    for (int i = 0; i < numOverlapNodes; i++) {
      auto x = entity_view(coordsData, overlapnodes[i]);
      x[0]                                                          = L * x[0];
      x[1]                                                          = L * x[1];
      double s                                                      = 0.06;    // top surface is at z=0.06km=60m
      double b                                                      = -0.440;  // basal surface is at z=-0.440km=-440m
      x[2]                                                          = s * x[2] + b * (1.0 - x[2]);
      surfaceHeightData.entity_values(overlapnodes[i])() = s;
    }
  } else if (transformType == "Circular Shelf") {
    double L        = stkMeshStruct->felixL;
    double rhoIce   = 910.0;   // ice density, in kg/m^3
    double rhoOcean = 1028.0;  // ocean density, in kg/m^3
    stkMeshStruct->PBCStruct.scale[0] *= L;
    stkMeshStruct->PBCStruct.scale[1] *= L;
    stk::mesh::Field<double>* surfaceHeight_field = metaData.get_field<double>(stk::topology::NODE_RANK, "surface_height");
    auto surfaceHeightData = surfaceHeight_field->data<stk::mesh::ReadWrite>();
    for (int i = 0; i < numOverlapNodes; i++) {
      auto x = entity_view(coordsData, overlapnodes[i]);
      x[0]                                                          = L * x[0];
      x[1]                                                          = L * x[1];
      double s                                                      = 1.0 - rhoIce / rhoOcean;  // top surface is at z=(1-rhoIce/rhoOcean) km
      double b                                                      = s - 1.0;                  // basal surface is at z=s-1 km
      x[2]                                                          = s * x[2] + b * (1.0 - x[2]);
      surfaceHeightData.entity_values(overlapnodes[i])() = s;
    }
  } else if (transformType == "FO XZ MMS") {
    // This test case assumes the domain read in from the input file is 0 < x <
    // 2, 0 < y < 1, where y = z
    double L = stkMeshStruct->felixL;
    // hard-coding values of parameters...  make sure these are same as in the
    // FOStokes body force evaluator!
    double alpha0 = 4e-5;
    double s0     = 2.0;
    double H      = 1.0;
    stkMeshStruct->PBCStruct.scale[0] *= L;
    stk::mesh::Field<double>* surfaceHeight_field = metaData.get_field<double>(stk::topology::NODE_RANK, "surface_height");
    auto surfaceHeightData = surfaceHeight_field->data<stk::mesh::ReadWrite>();
    for (int i = 0; i < numOverlapNodes; i++) {
      auto x = entity_view(coordsData, overlapnodes[i]);
      x[0]      = L * (x[0] - 1.0);  // test case assumes domain is from [-L, L],
                                     // where unscaled domain is from [0, 2];
      double s = s0 - alpha0 * x[0] * x[0];
      double b = s - H;
      // this transformation of y = [0,1] should give b(x) < y < s(x)
      x[1]                                                          = b * (1 - x[1]) + s * x[1];
      surfaceHeightData.entity_values(overlapnodes[i])() = s;
    }
  } else {
    ALBANY_ABORT("STKDiscretization::transformMesh() Unknown transform type :" << transformType << std::endl);
  }
}

void
STKDiscretization::setupMLCoords()
{
  int const                                   numDim            = stkMeshStruct->numDim;
  AbstractSTKFieldContainer::VectorFieldType* coordinates_field = stkMeshStruct->getCoordinatesField();
  auto coordsData = coordinates_field->data<stk::mesh::ReadWrite>();
  coordMV                                                       = Thyra::createMembers(m_node_vs, numDim);
  auto coordMV_data                                             = getNonconstLocalData(coordMV);

  auto node_indexer = createGlobalLocalIndexer(m_node_vs);
  for (int i = 0; i < numOwnedNodes; i++) {
    GO      node_gid = gid(ownednodes[i]);
    int     node_lid = node_indexer->getLocalElement(node_gid);
    auto X = entity_view(coordsData, ownednodes[i]);
    for (int j = 0; j < numDim; j++) {
      coordMV_data[j][node_lid] = X[j];
    }
  }
  if (rigidBodyModes.is_null()) {
    return;
  }
  if (!rigidBodyModes->isMueLuUsed() && !rigidBodyModes->isFROSchUsed()) {
    return;
  }

  rigidBodyModes->setCoordinatesAndNullspace(coordMV, m_vs, m_overlap_vs);

  // Some optional matrix-market output was tagged on here; keep that
  // functionality.
  writeCoordsToMatrixMarket();
}

void
STKDiscretization::writeCoordsToMatrixMarket() const
{
  // if user wants to write the coordinates to matrix market file, write them to
  // matrix market file
  if ((rigidBodyModes->isMueLuUsed() || rigidBodyModes->isFROSchUsed()) && stkMeshStruct->writeCoordsToMMFile) {
    if (comm->getRank() == 0) {
      std::cout << "Writing mesh coordinates to Matrix Market file." << std::endl;
    }
    writeMatrixMarket(coordMV->col(0), "xCoords");
    if (coordMV->domain()->dim() > 1) {
      writeMatrixMarket(coordMV->col(1), "yCoords");
    }
    if (coordMV->domain()->dim() > 2) {
      writeMatrixMarket(coordMV->col(2), "zCoords");
    }
  }
}

void
STKDiscretization::writeSolution(Thyra_Vector const& soln, double const time, bool const overlapped)
{
  writeSolutionToMeshDatabase(soln, time, overlapped);
  writeSolutionToFile(soln, time, overlapped);
}

void
STKDiscretization::writeSolution(Thyra_Vector const& soln, Thyra_Vector const& soln_dot, double const time, bool const overlapped)
{
  writeSolutionToMeshDatabase(soln, soln_dot, time, overlapped);
  // IKT, FIXME? extend writeSolutionToFile to take in soln_dot?
  writeSolutionToFile(soln, time, overlapped);
}

void
STKDiscretization::writeSolution(
    Thyra_Vector const& soln,
    Thyra_Vector const& soln_dot,
    Thyra_Vector const& soln_dotdot,
    double const        time,
    bool const          overlapped)
{
  writeSolutionToMeshDatabase(soln, soln_dot, soln_dotdot, time, overlapped);
  // IKT, FIXME? extend writeSolutionToFile to take in soln_dot and soln_dotdot?
  writeSolutionToFile(soln, time, overlapped);
}

void
STKDiscretization::writeSolutionMV(const Thyra_MultiVector& soln, double const time, bool const overlapped)
{
  writeSolutionMVToMeshDatabase(soln, time, overlapped);
  writeSolutionMVToFile(soln, time, overlapped);
}

void
STKDiscretization::writeSolutionToMeshDatabase(Thyra_Vector const& soln, double const /* time */, bool const overlapped)
{
  // Put solution into STK Mesh
  setSolutionField(soln, overlapped);
}

void
STKDiscretization::writeSolutionToMeshDatabase(Thyra_Vector const& soln, Thyra_Vector const& soln_dot, double const /* time */, bool const overlapped)
{
  // Put solution into STK Mesh
  setSolutionField(soln, soln_dot, overlapped);
}

void
STKDiscretization::writeSolutionToMeshDatabase(
    Thyra_Vector const& soln,
    Thyra_Vector const& soln_dot,
    Thyra_Vector const& soln_dotdot,
    double const /* time */,
    bool const overlapped)
{
  // Put solution into STK Mesh
  setSolutionField(soln, soln_dot, soln_dotdot, overlapped);
}

void
STKDiscretization::writeSolutionMVToMeshDatabase(const Thyra_MultiVector& soln, double const /* time */, bool const overlapped)
{
  // Put solution into STK Mesh
  setSolutionFieldMV(soln, overlapped);
}

void
STKDiscretization::writeSolutionToFile(Thyra_Vector const& soln, double const time, bool const overlapped)
{
  if (stkMeshStruct->exoOutput && stkMeshStruct->transferSolutionToCoords) {
    Teuchos::RCP<AbstractSTKFieldContainer> container = stkMeshStruct->getFieldContainer();

    container->transferSolutionToCoords();

    if (!mesh_data.is_null()) {
      // Mesh coordinates have changed. Rewrite output file by deleting the mesh
      // data object and recreate it
      setupExodusOutput();
    }
  }

  // Skip this write unless the proper interval has been reached
  if (stkMeshStruct->exoOutput && !(outputInterval % stkMeshStruct->exoOutputInterval)) {
    // Skip this write if outputInterval == 0 and output_initial_soln_to_exo_file == false
    if ((output_initial_soln_to_exo_file == true) || (outputInterval > 0)) {
      double time_label = monotonicTimeLabel(time);
      mesh_data->begin_output_step(outputFileIdx, time_label);
      int out_step = mesh_data->write_defined_output_fields(outputFileIdx);
      // Writing mesh global variables
      for (auto& it : stkMeshStruct->getFieldContainer()->getMeshVectorStates()) {
        mesh_data->write_global(outputFileIdx, it.first, it.second);
      }
      for (auto& it : stkMeshStruct->getFieldContainer()->getMeshScalarIntegerStates()) {
        mesh_data->write_global(outputFileIdx, it.first, it.second);
      }
      mesh_data->end_output_step(outputFileIdx);

      if (comm->getRank() == 0) {
        *out << "STKDiscretization::writeSolution: writing time " << time;
        if (time_label != time) *out << " with label " << time_label;
        *out << " to index " << out_step << " in file " << stkMeshStruct->exoOutFile << std::endl;
      }
    }
  }
  outputInterval++;

  for (auto it : sideSetDiscretizations) {
    if (overlapped) {
      auto                  ss_soln = Thyra::createMember(it.second->getOverlapVectorSpace());
      const Thyra_LinearOp& P       = *ov_projectors.at(it.first);
      P.apply(Thyra::NOTRANS, soln, ss_soln.ptr(), 1.0, 0.0);
      it.second->writeSolutionToFile(*ss_soln, time, overlapped);
    } else {
      auto                  ss_soln = Thyra::createMember(it.second->getVectorSpace());
      const Thyra_LinearOp& P       = *projectors.at(it.first);
      P.apply(Thyra::NOTRANS, soln, ss_soln.ptr(), 1.0, 0.0);
      it.second->writeSolutionToFile(*ss_soln, time, overlapped);
    }
  }
}

void
STKDiscretization::writeSolutionMVToFile(const Thyra_MultiVector& soln, double const time, bool const overlapped)
{
  if (stkMeshStruct->exoOutput && stkMeshStruct->transferSolutionToCoords) {
    Teuchos::RCP<AbstractSTKFieldContainer> container = stkMeshStruct->getFieldContainer();

    container->transferSolutionToCoords();

    if (!mesh_data.is_null()) {
      // Mesh coordinates have changed. Rewrite output file by deleting the mesh
      // data object and recreate it
      setupExodusOutput();
    }
  }

  if (stkMeshStruct->exoOutput && !(outputInterval % stkMeshStruct->exoOutputInterval)) {
    // Skip this write if outputInterval == 0 and output_initial_soln_to_exo_file == false
    if ((output_initial_soln_to_exo_file == true) || (outputInterval > 0)) {
      double time_label = monotonicTimeLabel(time);
      mesh_data->begin_output_step(outputFileIdx, time_label);
      int out_step = mesh_data->write_defined_output_fields(outputFileIdx);
      // Writing mesh global variables
      for (auto& it : stkMeshStruct->getFieldContainer()->getMeshVectorStates()) {
        mesh_data->write_global(outputFileIdx, it.first, it.second);
      }
      for (auto& it : stkMeshStruct->getFieldContainer()->getMeshScalarIntegerStates()) {
        mesh_data->write_global(outputFileIdx, it.first, it.second);
      }
      mesh_data->end_output_step(outputFileIdx);

      if (comm->getRank() == 0) {
        *out << "STKDiscretization::writeSolution: writing time " << time;
        if (time_label != time) *out << " with label " << time_label;
        *out << " to index " << out_step << " in file " << stkMeshStruct->exoOutFile << std::endl;
      }
    }
  }
  outputInterval++;

  for (auto it : sideSetDiscretizations) {
    if (overlapped) {
      auto                  ss_soln = Thyra::createMembers(it.second->getOverlapVectorSpace(), soln.domain()->dim());
      const Thyra_LinearOp& P       = *ov_projectors.at(it.first);
      P.apply(Thyra::NOTRANS, soln, ss_soln.ptr(), 1.0, 0.0);
      it.second->writeSolutionMVToFile(*ss_soln, time, overlapped);
    } else {
      auto                  ss_soln = Thyra::createMembers(it.second->getVectorSpace(), soln.domain()->dim());
      const Thyra_LinearOp& P       = *projectors.at(it.first);
      P.apply(Thyra::NOTRANS, soln, ss_soln.ptr(), 1.0, 0.0);
      it.second->writeSolutionMVToFile(*ss_soln, time, overlapped);
    }
  }
}

double
STKDiscretization::monotonicTimeLabel(double const time)
{
  // If increasing, then all is good
  if (time > previous_time_label) {
    previous_time_label = time;
    return time;
  }
  // Try absolute value
  double time_label = std::abs(time);
  if (time_label > previous_time_label) {
    previous_time_label = time_label;
    return time_label;
  }

  // Try adding 1.0 to time
  if (time_label + 1.0 > previous_time_label) {
    previous_time_label = time_label + 1.0;
    return time_label + 1.0;
  }

  // Otherwise, just add 1.0 to previous
  previous_time_label += 1.0;
  return previous_time_label;
}

void
STKDiscretization::setResidualField(Thyra_Vector const& residual)
{
  Teuchos::RCP<AbstractSTKFieldContainer> container = stkMeshStruct->getFieldContainer();

  if (container->hasResidualField()) {
    // Write the overlapped data
    stk::mesh::Selector select_owned_or_shared = metaData.locally_owned_part() | metaData.globally_shared_part();
    container->saveResVector(residual, select_owned_or_shared, m_overlap_node_vs);
  }

  // Setting the residual on the side set meshes
  for (auto it : sideSetDiscretizations) {
    auto                  ss_residual = Thyra::createMember(it.second->getOverlapVectorSpace());
    const Thyra_LinearOp& P           = *ov_projectors.at(it.first);
    P.apply(Thyra::NOTRANS, residual, ss_residual.ptr(), 1.0, 0.0);
    it.second->setResidualField(*ss_residual);
  }
}

void
STKDiscretization::printElemGIDws() const
{
  auto&& gidwslid_map = getElemGIDws();
  auto&  fos          = *Teuchos::VerboseObjectBase::getDefaultOStream();
  for (auto gidwslid : gidwslid_map) {
    auto const gid   = gidwslid.first;
    auto const wslid = gidwslid.second;
    auto const ws    = wslid.ws;
    auto const lid   = wslid.LID;
    fos << "**** GID : " << gid << " WS : " << ws << " LID : " << lid << "\n";
  }
}

std::map<std::pair<int, int>, GO>
STKDiscretization::getElemWsLIDGIDMap() const
{
  std::map<std::pair<int, int>, GO> wslidgid_map;
  auto&&                            gidwslid_map = getElemGIDws();
  for (auto gidwslid : gidwslid_map) {
    auto const gid           = gidwslid.first;
    auto const wslid         = gidwslid.second;
    auto const ws            = wslid.ws;
    auto const lid           = wslid.LID;
    auto       wslid_pair    = std::make_pair(ws, lid);
    wslidgid_map[wslid_pair] = gid;
  }
  return wslidgid_map;
}

void
STKDiscretization::printWsElNodeID() const
{
  auto&&     wselnodegid = getWsElNodeID();
  auto const num_ws      = wselnodegid.size();
  auto&      fos         = *Teuchos::VerboseObjectBase::getDefaultOStream();
  for (auto ws = 0; ws < num_ws; ++ws) {
    auto&&     elnodegid = wselnodegid[ws];
    auto const num_el    = elnodegid.size();
    for (auto el = 0; el < num_el; ++el) {
      auto&&     nodegid  = elnodegid[el];
      auto const num_node = nodegid.size();
      for (auto node = 0; node < num_node; ++node) {
        auto const gid = nodegid[node];
        fos << "**** GID : " << gid << " WS : " << ws << " EL : " << el << " LID : " << node << "\n";
      }
    }
  }
}

Teuchos::RCP<Thyra_Vector>
STKDiscretization::getSolutionField(bool overlapped) const
{
  // Copy soln vector into solution field, one node at a time
  Teuchos::RCP<Thyra_Vector> soln = Thyra::createMember(m_vs);
  this->getSolutionField(*soln, overlapped);
  return soln;
}

Teuchos::RCP<Thyra_MultiVector>
STKDiscretization::getSolutionMV(bool overlapped) const
{
  int const num_time_deriv = stkMeshStruct->num_time_deriv;

  if (!constrained_dof_gids_.empty() && !overlapped) {
    // Reduced owned space can't be filled directly from the STK field — the
    // per-node fill writes to all neq DOF slots assuming the full layout.
    // Detour through overlap (which has every DOF), then scatter to reduced
    // owned (the cas manager naturally drops constrained GIDs since they're
    // absent from m_vs). Schwarz_Alternating's per-step output goes through
    // here: previously it got zeros and wrote zeros, leaving Schwarz Dynamics
    // exodiffs failing at the interface.
    auto overlap_soln = Thyra::createMembers(m_overlap_vs, num_time_deriv + 1);
    Teuchos::RCP<AbstractSTKFieldContainer> container = stkMeshStruct->getFieldContainer();
    stk::mesh::Selector overlap_part = metaData.locally_owned_part() | metaData.globally_shared_part();
    container->fillSolnMultiVector(*overlap_soln, overlap_part, m_overlap_node_vs);

    auto reduced_soln = Thyra::createMembers(m_vs, num_time_deriv + 1);
    reduced_soln->assign(0.0);
    auto cas = Albany::createCombineAndScatterManager(m_vs, m_overlap_vs);
    cas->combine(*overlap_soln, *reduced_soln, Albany::CombineMode::INSERT);
    return reduced_soln;
  }

  Teuchos::RCP<Thyra_MultiVector> soln = Thyra::createMembers(m_vs, num_time_deriv + 1);
  this->getSolutionMV(*soln, overlapped);
  return soln;
}

void
STKDiscretization::getField(Thyra_Vector& result, std::string const& name) const
{
  Teuchos::RCP<AbstractSTKFieldContainer> container = stkMeshStruct->getFieldContainer();

  // Iterate over the on-processor nodes by getting node buckets and iterating
  // over each bucket.
  std::string const&  part     = nodalDOFsStructContainer.fieldToMap.find(name)->second->first.first;
  stk::mesh::Selector selector = metaData.locally_owned_part();
  if (part.size()) {
    std::map<std::string, stk::mesh::Part*>::const_iterator it = stkMeshStruct->nsPartVec.find(part);
    if (it != stkMeshStruct->nsPartVec.end()) selector &= stk::mesh::Selector(*(it->second));
  }

  const DOFsStruct& dofsStruct = nodalDOFsStructContainer.getDOFsStruct(name);

  container->fillVector(result, name, selector, dofsStruct.node_vs, dofsStruct.dofManager);
}

void
STKDiscretization::getSolutionField(Thyra_Vector& result, bool const overlapped) const
{
  ALBANY_PANIC(overlapped, "Not implemented.");

  Teuchos::RCP<AbstractSTKFieldContainer> container = stkMeshStruct->getFieldContainer();

  // Iterate over the on-processor nodes by getting node buckets and iterating
  // over each bucket.
  stk::mesh::Selector locally_owned = metaData.locally_owned_part();

  container->fillSolnVector(result, locally_owned, m_node_vs);
}

void
STKDiscretization::getSolutionMV(Thyra_MultiVector& result, bool const overlapped) const
{
  ALBANY_PANIC(overlapped, "Not implemented.");

  Teuchos::RCP<AbstractSTKFieldContainer> container = stkMeshStruct->getFieldContainer();

  // Iterate over the on-processor nodes by getting node buckets and iterating
  // over each bucket.
  stk::mesh::Selector locally_owned = metaData.locally_owned_part();

  container->fillSolnMultiVector(result, locally_owned, m_node_vs);
}

/*****************************************************************/
/*** Private functions follow. These are just used in above code */
/*****************************************************************/

void
STKDiscretization::setField(Thyra_Vector const& result, std::string const& name, bool overlapped)
{
  Teuchos::RCP<AbstractSTKFieldContainer> container = stkMeshStruct->getFieldContainer();

  std::string const& part = nodalDOFsStructContainer.fieldToMap.find(name)->second->first.first;

  stk::mesh::Selector selector = overlapped ? metaData.locally_owned_part() | metaData.globally_shared_part() : metaData.locally_owned_part();

  // Iterate over the on-processor nodes by getting node buckets and iterating
  // over each bucket.
  if (part.size()) {
    std::map<std::string, stk::mesh::Part*>::const_iterator it = stkMeshStruct->nsPartVec.find(part);
    if (it != stkMeshStruct->nsPartVec.end()) {
      selector &= stk::mesh::Selector(*(it->second));
    }
  }

  const DOFsStruct& dofsStruct = nodalDOFsStructContainer.getDOFsStruct(name);

  if (overlapped) {
    container->saveVector(result, name, selector, dofsStruct.overlap_node_vs, dofsStruct.overlap_dofManager);
  } else {
    container->saveVector(result, name, selector, dofsStruct.node_vs, dofsStruct.dofManager);
  }
}

void
STKDiscretization::setSolutionField(Thyra_Vector const& soln, bool const overlapped)
{
  if (!constrained_dof_gids_.empty() && !overlapped) {
    // The owned solution is in the reduced space (missing constrained DOFs).
    // Expand to the overlap space, inject BC values, then write from overlap.
    auto overlap_soln = Thyra::createMember(m_overlap_vs);
    overlap_soln->assign(0.0);
    auto cas = Albany::createCombineAndScatterManager(m_vs, m_overlap_vs);
    cas->scatter(soln, *overlap_soln, Albany::CombineMode::INSERT);
    // Inject prescribed BC values at constrained DOF positions.
    auto ov_data    = Albany::getNonconstLocalData(overlap_soln);
    auto ov_indexer = createGlobalLocalIndexer(m_overlap_vs);
    for (auto const& [gid, val] : constrained_dof_values_) {
      LO const lid = ov_indexer->getLocalElement(gid);
      if (lid >= 0) ov_data[lid] = val;
    }
    setSolutionField(*overlap_soln, /*overlapped=*/true);
    return;
  }

  Teuchos::RCP<AbstractSTKFieldContainer> container = stkMeshStruct->getFieldContainer();

  // Select the proper mesh part and node vector space
  stk::mesh::Selector part = metaData.locally_owned_part();
  if (overlapped) {
    part |= metaData.globally_shared_part();
  }
  auto node_vs = overlapped ? m_overlap_node_vs : m_node_vs;

  container->saveSolnVector(soln, part, node_vs);
}

void
STKDiscretization::setSolutionField(Thyra_Vector const& soln, Thyra_Vector const& soln_dot, bool const overlapped)
{
  if (!constrained_dof_gids_.empty() && !overlapped) {
    // Same expand-and-inject as the single-vector overload, applied to u and
    // u̇ in lockstep. Constrained_dof_dot_values_ is empty when the caller hasn't
    // refreshed yet (e.g., setupDBCElimination time); the slots get 0 in that
    // case, which is the correct quiescent state.
    auto overlap_soln     = Thyra::createMember(m_overlap_vs);
    auto overlap_soln_dot = Thyra::createMember(m_overlap_vs);
    overlap_soln->assign(0.0);
    overlap_soln_dot->assign(0.0);
    auto cas = Albany::createCombineAndScatterManager(m_vs, m_overlap_vs);
    cas->scatter(soln, *overlap_soln, Albany::CombineMode::INSERT);
    cas->scatter(soln_dot, *overlap_soln_dot, Albany::CombineMode::INSERT);
    auto ov_data     = Albany::getNonconstLocalData(overlap_soln);
    auto ov_dot_data = Albany::getNonconstLocalData(overlap_soln_dot);
    auto ov_indexer  = createGlobalLocalIndexer(m_overlap_vs);
    for (auto const& [gid, val] : constrained_dof_values_) {
      LO const lid = ov_indexer->getLocalElement(gid);
      if (lid >= 0) ov_data[lid] = val;
    }
    for (auto const& [gid, val] : constrained_dof_dot_values_) {
      LO const lid = ov_indexer->getLocalElement(gid);
      if (lid >= 0) ov_dot_data[lid] = val;
    }
    setSolutionField(*overlap_soln, *overlap_soln_dot, /*overlapped=*/true);
    return;
  }

  Teuchos::RCP<AbstractSTKFieldContainer> container = stkMeshStruct->getFieldContainer();

  // Select the proper mesh part and node vector space
  stk::mesh::Selector part = metaData.locally_owned_part();
  if (overlapped) {
    part |= metaData.globally_shared_part();
  }
  auto node_vs = overlapped ? m_overlap_node_vs : m_node_vs;

  container->saveSolnVector(soln, soln_dot, part, node_vs);
}

void
STKDiscretization::setSolutionField(Thyra_Vector const& soln, Thyra_Vector const& soln_dot, Thyra_Vector const& soln_dotdot, bool const overlapped)
{
  if (!constrained_dof_gids_.empty() && !overlapped) {
    // Expand-and-inject across u, u̇, ü. Schwarz dynamics tests need this:
    // the gold files have non-zero coupled-app displacement/velocity/
    // acceleration at the interface, and without the inject the reduced
    // owned vectors would leave those slots at zero.
    auto overlap_soln        = Thyra::createMember(m_overlap_vs);
    auto overlap_soln_dot    = Thyra::createMember(m_overlap_vs);
    auto overlap_soln_dotdot = Thyra::createMember(m_overlap_vs);
    overlap_soln->assign(0.0);
    overlap_soln_dot->assign(0.0);
    overlap_soln_dotdot->assign(0.0);
    auto cas = Albany::createCombineAndScatterManager(m_vs, m_overlap_vs);
    cas->scatter(soln, *overlap_soln, Albany::CombineMode::INSERT);
    cas->scatter(soln_dot, *overlap_soln_dot, Albany::CombineMode::INSERT);
    cas->scatter(soln_dotdot, *overlap_soln_dotdot, Albany::CombineMode::INSERT);
    auto ov_data        = Albany::getNonconstLocalData(overlap_soln);
    auto ov_dot_data    = Albany::getNonconstLocalData(overlap_soln_dot);
    auto ov_dotdot_data = Albany::getNonconstLocalData(overlap_soln_dotdot);
    auto ov_indexer     = createGlobalLocalIndexer(m_overlap_vs);
    for (auto const& [gid, val] : constrained_dof_values_) {
      LO const lid = ov_indexer->getLocalElement(gid);
      if (lid >= 0) ov_data[lid] = val;
    }
    for (auto const& [gid, val] : constrained_dof_dot_values_) {
      LO const lid = ov_indexer->getLocalElement(gid);
      if (lid >= 0) ov_dot_data[lid] = val;
    }
    for (auto const& [gid, val] : constrained_dof_dotdot_values_) {
      LO const lid = ov_indexer->getLocalElement(gid);
      if (lid >= 0) ov_dotdot_data[lid] = val;
    }
    setSolutionField(*overlap_soln, *overlap_soln_dot, *overlap_soln_dotdot, /*overlapped=*/true);
    return;
  }

  Teuchos::RCP<AbstractSTKFieldContainer> container = stkMeshStruct->getFieldContainer();

  // Select the proper mesh part and node vector space
  stk::mesh::Selector part = metaData.locally_owned_part();
  if (overlapped) {
    part |= metaData.globally_shared_part();
  }
  auto node_vs = overlapped ? m_overlap_node_vs : m_node_vs;

  container->saveSolnVector(soln, soln_dot, soln_dotdot, part, node_vs);
}

void
STKDiscretization::setSolutionFieldMV(const Thyra_MultiVector& soln, bool const overlapped)
{
  if (!constrained_dof_gids_.empty() && !overlapped) {
    // Per-column expand-and-inject, matching the single-vector overload's
    // pattern. Column 0 uses the u map, 1 the v map, 2 the a map; any further
    // columns just scatter cleanly (constrained slots stay 0 by default).
    int const num_cols = soln.domain()->dim();
    auto      ov_mv    = Thyra::createMembers(m_overlap_vs, num_cols);
    ov_mv->assign(0.0);
    auto cas = Albany::createCombineAndScatterManager(m_vs, m_overlap_vs);
    cas->scatter(soln, *ov_mv, Albany::CombineMode::INSERT);
    auto ov_indexer = createGlobalLocalIndexer(m_overlap_vs);
    auto const inject_col = [&](int col, std::map<GO, double> const& vals) {
      if (col >= num_cols) return;
      auto data = Albany::getNonconstLocalData(ov_mv->col(col));
      for (auto const& [gid, val] : vals) {
        LO const lid = ov_indexer->getLocalElement(gid);
        if (lid >= 0) data[lid] = val;
      }
    };
    inject_col(0, constrained_dof_values_);
    inject_col(1, constrained_dof_dot_values_);
    inject_col(2, constrained_dof_dotdot_values_);
    setSolutionFieldMV(*ov_mv, /*overlapped=*/true);
    return;
  }

  Teuchos::RCP<AbstractSTKFieldContainer> container = stkMeshStruct->getFieldContainer();

  // Select the proper mesh part and node vector space
  stk::mesh::Selector part = metaData.locally_owned_part();
  if (overlapped) {
    part |= metaData.globally_shared_part();
  }
  auto node_vs = overlapped ? m_overlap_node_vs : m_node_vs;

  container->saveSolnMultiVector(soln, part, node_vs);
}

GO
STKDiscretization::gid(const stk::mesh::Entity node) const
{
  return bulkData.identifier(node) - 1;
}

int
STKDiscretization::getOwnedDOF(int const inode, int const eq) const
{
  if (interleavedOrdering) {
    return inode * neq + eq;
  } else {
    return inode + numOwnedNodes * eq;
  }
}

int
STKDiscretization::getOverlapDOF(int const inode, int const eq) const
{
  if (interleavedOrdering) {
    return inode * neq + eq;
  } else {
    return inode + numOverlapNodes * eq;
  }
}

GO
STKDiscretization::getGlobalDOF(const GO inode, int const eq) const
{
  if (interleavedOrdering) {
    return inode * neq + eq;
  } else {
    return inode + maxGlobalNodeGID * eq;
  }
}

int
STKDiscretization::nonzeroesPerRow(int const num_eq) const
{
  int numDim = stkMeshStruct->numDim;
  int estNonzeroesPerRow;
  switch (numDim) {
    case 0: estNonzeroesPerRow = 1 * num_eq; break;
    case 1: estNonzeroesPerRow = 3 * num_eq; break;
    case 2: estNonzeroesPerRow = 9 * num_eq; break;
    case 3: estNonzeroesPerRow = 27 * num_eq; break;
    default: ALBANY_ABORT("STKDiscretization:  Bad numDim" << numDim);
  }
  return estNonzeroesPerRow;
}

void
STKDiscretization::computeNodalVectorSpaces(bool overlapped)
{
  // Loads member data:  ownednodes, numOwnedNodes, node_map, maxGlobalNodeGID,
  // map
  // maps for owned nodes and unknowns

  stk::mesh::Selector vs_type_selector = metaData.locally_owned_part();
  if (overlapped) {
    vs_type_selector |= metaData.globally_shared_part();
  }

  NodalDOFsStructContainer::MapOfDOFsStructs& mapOfDOFsStructs = nodalDOFsStructContainer.mapOfDOFsStructs;
  std::vector<stk::mesh::Entity>              nodes;
  int                                         numNodes(0);

  // compute NumGlobalNodes
  stk::mesh::get_selected_entities(vs_type_selector, bulkData.buckets(stk::topology::NODE_RANK), nodes);

  GO maxID(0), maxGID(0);
  for (size_t i = 0; i < nodes.size(); ++i) {
    maxID = std::max(maxID, gid(nodes[i]));
  }
  Teuchos::reduceAll(*comm, Teuchos::REDUCE_MAX, 1, &maxID, &maxGID);
  maxGlobalNodeGID = maxGID + 1;  // maxGID is the same for overlapped and unique maps

  // Use a different container for the dofs struct, just for the purposes of
  // this method. We do it in order to easily recycle vector spaces, since:
  //  1) same part dof structs can use the same node_vs
  //  2) scalar dof structs can use the same vs for node and vs

  // map[part_name][num_components] = dofs_struct;
  std::map<std::string, std::map<int, DOFsStruct*>> tmp_map;
  for (auto& it : mapOfDOFsStructs) {
    tmp_map[it.first.first][it.first.second] = &it.second;
  }

  // Build vector spaces
  Teuchos::Array<GO> indices;
  for (auto& it1 : tmp_map) {
    stk::mesh::Selector selector(vs_type_selector);
    std::string const&  part = it1.first;
    if (part.size()) {
      auto it2 = stkMeshStruct->nsPartVec.find(part);
      if (it2 != stkMeshStruct->nsPartVec.end()) {
        selector &= *(it2->second);
      } else {  // throw error
        std::ostringstream msg;
        msg << "STKDiscretization::computeNodalMaps(overlapped==" << overlapped << "):\n    Part " << part << " is not in  stkMeshStruct->nsPartVec.\n";
        throw std::runtime_error(msg.str());
      }
    }

    stk::mesh::get_selected_entities(selector, bulkData.buckets(stk::topology::NODE_RANK), nodes);
    numNodes = nodes.size();

    // First, compute a nodal vs. We compute it once, for all dofs on this part
    // To do it, we need a NodalDOFManager. Simply grab it from the first
    // dofstruct on this part
    DOFsStruct*      random_dofs_struct = it1.second.begin()->second;
    NodalDOFManager& nodal_dofManager   = (overlapped) ? random_dofs_struct->overlap_dofManager : random_dofs_struct->dofManager;
    nodal_dofManager.setup(1, numNodes, maxGlobalNodeGID, false);

    indices.resize(numNodes);
    for (int i = 0; i < numNodes; i++) {
      const LO lid    = nodal_dofManager.getLocalDOF(i, 0);
      const GO nodeId = bulkData.identifier(nodes[i]) - 1;  // STK ids start from 1. Subtract 1 to get 0-based indexing.
      indices[lid]    = nodal_dofManager.getGlobalDOF(nodeId, 0);
    }

    Teuchos::RCP<Thyra_VectorSpace const> part_node_vs = createVectorSpace(comm, indices());

    // Now that the node_vs is created, we can loop over the dofs struct on this
    // part
    for (auto& it2 : it1.second) {
      int const        numComponents = it2.first;
      DOFsStruct*      dofs_struct   = it2.second;
      NodalDOFManager& dofManager    = (overlapped ? dofs_struct->overlap_dofManager : dofs_struct->dofManager);
      dofManager.setup(numComponents, numNodes, maxGlobalNodeGID, interleavedOrdering);

      Teuchos::RCP<Thyra_VectorSpace const>& node_vs = (overlapped) ? dofs_struct->overlap_node_vs : dofs_struct->node_vs;
      node_vs                                        = part_node_vs;

      if (numComponents == 1) {
        // Life is easy: copy node_vs into the dofs_struct's dof vs
        (overlapped ? dofs_struct->overlap_vs : dofs_struct->vs) = node_vs;
      } else {
        // We need to build the vs from scratch.
        indices.resize(numNodes * numComponents);
        for (int i = 0; i < numNodes; i++) {
          const GO nodeId = bulkData.identifier(nodes[i]) - 1;  // STK ids start from 1. Subtract 1 to get 0-based indexing.
          for (int j = 0; j < numComponents; j++) {
            const LO lid = dofManager.getLocalDOF(i, j);
            indices[lid] = dofManager.getGlobalDOF(nodeId, j);
          }
        }
        Teuchos::RCP<Thyra_VectorSpace const>& vs = (overlapped) ? dofs_struct->overlap_vs : dofs_struct->vs;
        vs                                        = createVectorSpace(comm, indices());
      }

      // Create the Global-Local indexers
      if (overlapped) {
        dofs_struct->overlap_node_vs_indexer = createGlobalLocalIndexer(dofs_struct->overlap_node_vs);
        dofs_struct->overlap_vs_indexer      = createGlobalLocalIndexer(dofs_struct->overlap_vs);

      } else {
        dofs_struct->node_vs_indexer = createGlobalLocalIndexer(dofs_struct->node_vs);
        dofs_struct->vs_indexer      = createGlobalLocalIndexer(dofs_struct->vs);
      }
    }
  }
}

void
STKDiscretization::computeOwnedNodesAndUnknowns()
{
  // Loads owned nodes, sets owned node vs and dof vs
  stk::mesh::Selector select_owned_in_part = stk::mesh::Selector(metaData.universal_part()) & stk::mesh::Selector(metaData.locally_owned_part());

  stk::mesh::get_selected_entities(select_owned_in_part, bulkData.buckets(stk::topology::NODE_RANK), ownednodes);

  numOwnedNodes = ownednodes.size();
  m_node_vs     = nodalDOFsStructContainer.getDOFsStruct("mesh_nodes").vs;
  m_vs          = nodalDOFsStructContainer.getDOFsStruct("ordinary_solution").vs;

  if (Teuchos::nonnull(stkMeshStruct->nodal_data_base)) {
    stkMeshStruct->nodal_data_base->replaceOwnedVectorSpace(m_node_vs);
  }
}

void
STKDiscretization::computeOverlapNodesAndUnknowns()
{
  // Loads overlap nodes, sets overlap node vs and dof vs
  stk::mesh::Selector select_overlap_in_part = stk::mesh::Selector(metaData.universal_part()) &
                                               (stk::mesh::Selector(metaData.locally_owned_part()) | stk::mesh::Selector(metaData.globally_shared_part()));

  stk::mesh::get_selected_entities(select_overlap_in_part, bulkData.buckets(stk::topology::NODE_RANK), overlapnodes);

  numOverlapNodes   = overlapnodes.size();
  numOverlapNodes   = overlapnodes.size();
  m_overlap_vs      = nodalDOFsStructContainer.getDOFsStruct("ordinary_solution").overlap_vs;
  m_overlap_node_vs = nodalDOFsStructContainer.getDOFsStruct("mesh_nodes").overlap_vs;

  if (Teuchos::nonnull(stkMeshStruct->nodal_data_base)) {
    stkMeshStruct->nodal_data_base->replaceOverlapVectorSpace(m_overlap_node_vs);
  }

  coordinates.resize(3 * numOverlapNodes);
}

void
STKDiscretization::computeGraphs()
{
  computeGraphsUpToFillComplete();
  fillCompleteGraphs();
}

void
STKDiscretization::computeGraphsUpToFillComplete()
{
  std::map<int, stk::mesh::Part*>::iterator pv                = stkMeshStruct->partVec.begin();
  const auto&                               topo              = stk::mesh::get_cell_topology(metaData.get_topology(*pv->second));
  int                                       nodes_per_element = topo.getNodeCount();

  // Loads member data:  overlap_graph, numOverlapodes, overlap_node_map,
  // coordinates, graphs

  m_overlap_jac_factory = Teuchos::rcp(new ThyraCrsMatrixFactory(m_overlap_vs, m_overlap_vs, neq * nodes_per_element));

  stk::mesh::Selector select_owned_in_part = stk::mesh::Selector(metaData.universal_part()) & stk::mesh::Selector(metaData.locally_owned_part());

  // Exclude deactivated (eroded) elements if active part exists
  auto* active_part_graph = stkMeshStruct->getActivePart();
  if (active_part_graph != nullptr) {
    select_owned_in_part &= stk::mesh::Selector(*active_part_graph);
  }

  stk::mesh::get_selected_entities(select_owned_in_part, bulkData.buckets(stk::topology::ELEMENT_RANK), cells);

  if (comm->getRank() == 0) *out << "STKDisc: " << cells.size() << " elements on Proc 0 " << std::endl;

  GO                     row, col;
  Teuchos::ArrayView<GO> colAV;

  // determining the equations that are defined on the whole domain
  std::vector<int> globalEqns;
  for (unsigned int k(0); k < neq; ++k) {
    if (sideSetEquations.find(k) == sideSetEquations.end()) {
      globalEqns.push_back(k);
    }
  }

  for (std::size_t i = 0; i < cells.size(); i++) {
    stk::mesh::Entity        e         = cells[i];
    stk::mesh::Entity const* node_rels = bulkData.begin_nodes(e);
    const size_t             num_nodes = bulkData.num_nodes(e);

    // loop over local nodes
    for (std::size_t j = 0; j < num_nodes; j++) {
      stk::mesh::Entity rowNode = node_rels[j];

      // loop over eqs
      for (std::size_t k = 0; k < globalEqns.size(); ++k) {
        row = getGlobalDOF(gid(rowNode), globalEqns[k]);
        for (std::size_t l = 0; l < num_nodes; l++) {
          stk::mesh::Entity colNode = node_rels[l];
          for (std::size_t m = 0; m < globalEqns.size(); ++m) {
            col   = getGlobalDOF(gid(colNode), globalEqns[m]);
            colAV = Teuchos::arrayView(&col, 1);
            m_overlap_jac_factory->insertGlobalIndices(row, colAV);
          }
        }
      }
    }
  }

  if (sideSetEquations.size() > 0) {
    // iterator over all sideSet-defined equations
    std::map<int, std::vector<std::string>>::iterator it;
    for (it = sideSetEquations.begin(); it != sideSetEquations.end(); ++it) {
      // Get the eq number
      int eq = it->first;

      // In case we only have equations on side sets (no "volume" eqns),
      // there would be problem with linear solvers. To avoid this, we
      // put one diagonal entry for every side set equation.
      // NOTE: some nodes will be processed twice, but this is safe:
      //       the redundant indices will be discarded
      for (std::size_t inode = 0; inode < overlapnodes.size(); ++inode) {
        stk::mesh::Entity node = overlapnodes[inode];
        row                    = getGlobalDOF(gid(node), eq);
        colAV                  = Teuchos::arrayView(&row, 1);
        m_overlap_jac_factory->insertGlobalIndices(row, colAV);
      }

      // Number of side sets this eq is defined on
      int numSideSets = it->second.size();
      for (int ss(0); ss < numSideSets; ++ss) {
        stk::mesh::Part& part = *stkMeshStruct->ssPartVec.find(it->second[ss])->second;

        // Get all owned sides in this side set
        stk::mesh::Selector select_owned_in_sspart = stk::mesh::Selector(part) & stk::mesh::Selector(metaData.locally_owned_part());

        std::vector<stk::mesh::Entity> sides;
        stk::mesh::get_selected_entities(select_owned_in_sspart, bulkData.buckets(metaData.side_rank()),
                                         sides);  // store the result in "sides"

        // Loop on all the sides of this sideset
        for (std::size_t localSideID = 0; localSideID < sides.size(); localSideID++) {
          stk::mesh::Entity        sidee     = sides[localSideID];
          stk::mesh::Entity const* node_rels = bulkData.begin_nodes(sidee);
          const size_t             num_nodes = bulkData.num_nodes(sidee);

          // loop over local nodes of the side (row)
          for (std::size_t i = 0; i < num_nodes; i++) {
            stk::mesh::Entity rowNode = node_rels[i];
            row                       = getGlobalDOF(gid(rowNode), eq);

            // loop over local nodes of the side (col)
            for (std::size_t j = 0; j < num_nodes; j++) {
              stk::mesh::Entity colNode = node_rels[j];

              // loop on all the equations (the eq may be coupled with other
              // eqns)
              for (std::size_t m = 0; m < neq; m++) {
                col = getGlobalDOF(gid(colNode), m);
                m_overlap_jac_factory->insertGlobalIndices(row, Teuchos::arrayView(&col, 1));
                m_overlap_jac_factory->insertGlobalIndices(col, Teuchos::arrayView(&row, 1));
              }
            }
          }
        }
      }
    }
  }
}

void
STKDiscretization::fillCompleteGraphs()
{
  m_overlap_jac_factory->fillComplete();

  m_jac_factory = Teuchos::rcp(new ThyraCrsMatrixFactory(m_vs, m_vs, m_overlap_jac_factory));
  if (sort_jacobian_columns_) m_jac_factory->sortColumnsByGlobalId();
}

void
STKDiscretization::setConstrainedDOFValues(
    std::map<GO, double> const& u_values,
    std::map<GO, double> const& v_values,
    std::map<GO, double> const& a_values)
{
  constrained_dof_values_        = u_values;
  constrained_dof_dot_values_    = v_values;
  constrained_dof_dotdot_values_ = a_values;
}

void
STKDiscretization::setConstrainedDOFs(std::set<GO> const& constrained_dof_gids, std::map<GO, double> const& constrained_dof_values)
{
  if (constrained_dof_gids.empty()) return;

  constrained_dof_gids_   = constrained_dof_gids;
  constrained_dof_values_ = constrained_dof_values;

  // Rebuild the owned DOF vector space, excluding constrained GIDs.
  auto const full_vs_indexer = createGlobalLocalIndexer(m_vs);
  auto const num_owned       = getSpmdVectorSpace(m_vs)->localSubDim();

  Teuchos::Array<GO> free_gids;
  free_gids.reserve(num_owned);
  for (LO lid = 0; lid < num_owned; ++lid) {
    GO const gid = full_vs_indexer->getGlobalElement(lid);
    if (constrained_dof_gids_.count(gid) == 0) {
      free_gids.push_back(gid);
    }
  }

  *out << "DBC elimination: " << constrained_dof_gids_.size() << " constrained DOFs, "
       << free_gids.size() << " free DOFs (was " << num_owned << " total)\n";

  *out << "DBC elimination: creating reduced vector space...\n";
  m_vs = createVectorSpace(comm, free_gids());
  *out << "DBC elimination: reduced vector space created.\n";

  // Rebuild the owned Jacobian graph. Two-step approach for parallel correctness:
  //   1. Build a filtered OVERLAP graph: same structure as m_overlap_jac_factory
  //      but with constrained columns removed. Each rank filters its own
  //      overlap graph locally.
  //   2. Export the filtered overlap graph to a REDUCED-OWNED graph. Tpetra
  //      Export combines cross-rank contributions so shared owned rows pick up
  //      non-zero entries contributed by elements on other ranks. Direct manual
  //      iteration over this rank's overlap graph would miss those.
  // Step-1 filtering of constrained columns is what lets step-2 fillComplete
  // succeed against the reduced domain map — without that, column GIDs that no
  // rank owns would cause the export to fail.
  auto const overlap_graph   = m_overlap_jac_factory->getTpetraGraph();
  auto const overlap_row_map = overlap_graph->getRowMap();

  auto filtered_overlap_factory = Teuchos::rcp(new ThyraCrsMatrixFactory(m_overlap_vs, m_overlap_vs));

  for (LO ov_lid = 0; ov_lid < static_cast<LO>(overlap_row_map->getLocalNumElements()); ++ov_lid) {
    GO const row_gid = overlap_row_map->getGlobalElement(ov_lid);

    typename Tpetra_CrsGraph::local_inds_host_view_type col_lids;
    overlap_graph->getLocalRowView(ov_lid, col_lids);

    Teuchos::Array<GO> free_cols;
    free_cols.reserve(col_lids.size());
    for (size_t j = 0; j < col_lids.size(); ++j) {
      GO const col_gid = overlap_graph->getColMap()->getGlobalElement(col_lids[j]);
      if (constrained_dof_gids_.count(col_gid) == 0) {
        free_cols.push_back(col_gid);
      }
    }

    if (!free_cols.empty()) {
      filtered_overlap_factory->insertGlobalIndices(row_gid, free_cols());
    }
  }

  *out << "DBC elimination: calling fillComplete on filtered overlap graph...\n";
  filtered_overlap_factory->fillComplete();
  *out << "DBC elimination: exporting to reduced owned graph...\n";
  m_jac_factory = Teuchos::rcp(new ThyraCrsMatrixFactory(m_vs, m_vs, filtered_overlap_factory));
  if (sort_jacobian_columns_) m_jac_factory->sortColumnsByGlobalId();
  *out << "DBC elimination: graph rebuild complete.\n";

  // setupMLCoords() populated MueLu/FROSch with coordinates and a nullspace
  // sized to the full (pre-elimination) vector space. After elimination the
  // matrix row map has fewer rows, and partial-component DBCs can also break
  // MueLu's uniform nodal block structure (numLocalRows % numPDEs == 0).
  // Either mismatch makes MueLu throw during Hierarchy::ReplaceCoordinateMap
  // or later in the rebalance path. Drop the stale coordinates/nullspace so
  // MueLu falls back to algebraic aggregation — safe for any DBC pattern.
  if (!rigidBodyModes.is_null() && (rigidBodyModes->isMueLuUsed() || rigidBodyModes->isFROSchUsed())) {
    *out << "DBC elimination: clearing MueLu/FROSch coordinates+nullspace (pre-elimination data is stale under the reduced row map).\n";
    rigidBodyModes->clearCoordinatesAndNullspace();
  }
}

void
STKDiscretization::computeWorksetInfo()
{
  stk::mesh::Selector select_owned_in_part = stk::mesh::Selector(metaData.universal_part()) & stk::mesh::Selector(metaData.locally_owned_part());

  // Exclude deactivated (eroded) elements if active part exists
  auto* active_part_ws = stkMeshStruct->getActivePart();
  if (active_part_ws != nullptr) {
    select_owned_in_part &= stk::mesh::Selector(*active_part_ws);
  }

  const stk::mesh::BucketVector& buckets = bulkData.get_buckets(stk::topology::ELEMENT_RANK, select_owned_in_part);

  auto const num_buckets = buckets.size();

  typedef AbstractSTKFieldContainer::ScalarFieldType       ScalarFieldType;
  typedef AbstractSTKFieldContainer::VectorFieldType       VectorFieldType;
  typedef AbstractSTKFieldContainer::TensorFieldType       TensorFieldType;
  typedef AbstractSTKFieldContainer::SphereVolumeFieldType SphereVolumeFieldType;

  VectorFieldType* coordinates_field = stkMeshStruct->getCoordinatesField();

  SphereVolumeFieldType* sphereVolume_field;
  if (stkMeshStruct->getFieldContainer()->hasSphereVolumeField()) {
    sphereVolume_field = stkMeshStruct->getFieldContainer()->getSphereVolumeField();
  }

  stk::mesh::Field<double>* latticeOrientation_field = nullptr;
  if (stkMeshStruct->getFieldContainer()->hasLatticeOrientationField()) {
    latticeOrientation_field = stkMeshStruct->getFieldContainer()->getLatticeOrientationField();
  }

  // Field data handles for the views cached below. Acquired once here rather
  // than per entity: they are lookups, and the views built from them only need
  // the pointer and the component stride of the layout in force.
  auto coordsData = coordinates_field->data();
  auto latticeOrientationData =
      (latticeOrientation_field != nullptr) ?
          latticeOrientation_field->data() :
          decltype(latticeOrientation_field->data()){};

  wsEBNames.resize(num_buckets);
  for (int i = 0; i < num_buckets; i++) {
    stk::mesh::PartVector const& bpv = buckets[i]->supersets();

    for (std::size_t j = 0; j < bpv.size(); j++) {
      if (bpv[j]->primary_entity_rank() == stk::topology::ELEMENT_RANK && !stk::mesh::is_auto_declared_part(*bpv[j])) {
        wsEBNames[i] = bpv[j]->name();
      }
    }
  }

  wsPhysIndex.resize(num_buckets);
  if (stkMeshStruct->allElementBlocksHaveSamePhysics) {
    for (int i = 0; i < num_buckets; ++i) {
      wsPhysIndex[i] = 0;
    }
  } else {
    for (int i = 0; i < num_buckets; ++i) {
      wsPhysIndex[i] = stkMeshStruct->getMeshSpecs()[0]->ebNameToIndex[wsEBNames[i]];
    }
  }

  // Fill  wsElNodeEqID(workset, el_LID, local node, Eq) => unk_LID
  wsElNodeEqID.resize(num_buckets);
  wsElNodeID.resize(num_buckets);
  coords.resize(num_buckets);
  sphereVolume.resize(num_buckets);
  latticeOrientation.resize(num_buckets);

  nodesOnElemStateVec.resize(num_buckets);
  stateArrays.elemStateArrays.resize(num_buckets);
  const StateInfoStruct& nodal_states = stkMeshStruct->getFieldContainer()->getNodalSIS();

  // Clear map if remeshing
  if (!elemGIDws.empty()) {
    elemGIDws.clear();
  }

  typedef Albany::EntityDimension NodeTag;
  typedef Albany::EntityDimension ElemTag;
  typedef Albany::EntityDimension CompTag;

  NodalDOFsStructContainer::MapOfDOFsStructs& mapOfDOFsStructs = nodalDOFsStructContainer.mapOfDOFsStructs;
  for (auto it = mapOfDOFsStructs.begin(); it != mapOfDOFsStructs.end(); ++it) {
    it->second.wsElNodeEqID.resize(num_buckets);
    it->second.wsElNodeEqID_rawVec.resize(num_buckets);
    it->second.wsElNodeID.resize(num_buckets);
    it->second.wsElNodeID_rawVec.resize(num_buckets);
  }

  auto ov_node_indexer = createGlobalLocalIndexer(m_overlap_node_vs);
  for (int b = 0; b < num_buckets; b++) {
    stk::mesh::Bucket& buck = *buckets[b];
    wsElNodeID[b].resize(buck.size());
    coords[b].resize(buck.size());

    // Set size of Kokkos views
    // Note: Assumes nodes_per_element is the same across all elements in a
    // workset
    {
      int const         buckSize          = buck.size();
      stk::mesh::Entity element           = buck[0];
      int const         nodes_per_element = bulkData.num_nodes(element);
      wsElNodeEqID[b]                     = WorksetConn("wsElNodeEqID", buckSize, nodes_per_element, neq);
    }

    {  // nodalDataToElemNode.

      nodesOnElemStateVec[b].resize(nodal_states.size());

      for (size_t is = 0; is < nodal_states.size(); ++is) {
        std::string const&            name     = nodal_states[is]->name;
        const StateStruct::FieldDims& dim      = nodal_states[is]->dim;
        MDArray&                      array    = stateArrays.elemStateArrays[b][name];
        std::vector<double>&          stateVec = nodesOnElemStateVec[b][is];
        int                           dim0     = buck.size();  // may be different from dim[0];
        switch (dim.size()) {
          case 2:  // scalar
          {
            const ScalarFieldType& field = *metaData.get_field<double>(stk::topology::NODE_RANK, name);
            stateVec.resize(dim0 * dim[1]);
            array.assign<ElemTag, NodeTag>(stateVec.data(), dim0, dim[1]);
            auto fieldData = field.data();
            for (int i = 0; i < dim0; i++) {
              stk::mesh::Entity        element = buck[i];
              stk::mesh::Entity const* rel     = bulkData.begin_nodes(element);
              for (int j = 0; j < static_cast<int>(dim[1]); j++) {
                stk::mesh::Entity rowNode = rel[j];
                array(i, j)               = fieldData.entity_values(rowNode)();
              }
            }
            break;
          }
          case 3:  // vector
          {
            const VectorFieldType& field = *metaData.get_field<double>(stk::topology::NODE_RANK, name);
            stateVec.resize(dim0 * dim[1] * dim[2]);
            array.assign<ElemTag, NodeTag, CompTag>(stateVec.data(), dim0, dim[1], dim[2]);
            auto fieldData = field.data();
            for (int i = 0; i < dim0; i++) {
              stk::mesh::Entity        element = buck[i];
              stk::mesh::Entity const* rel     = bulkData.begin_nodes(element);
              for (int j = 0; j < static_cast<int>(dim[1]); j++) {
                stk::mesh::Entity rowNode = rel[j];
                auto              entry   = fieldData.entity_values(rowNode);
                for (int k = 0; k < static_cast<int>(dim[2]); k++) {
                  array(i, j, k) = entry(stk::mesh::ComponentIdx(k));
                }
              }
            }
            break;
          }
          case 4:  // tensor
          {
            const TensorFieldType& field = *metaData.get_field<double>(stk::topology::NODE_RANK, name);
            stateVec.resize(dim0 * dim[1] * dim[2] * dim[3]);
            array.assign<ElemTag, NodeTag, CompTag, CompTag>(stateVec.data(), dim0, dim[1], dim[2], dim[3]);
            // The legacy form was entry[k * dim[3] + l], a hand-computed
            // flattened index that is only correct for Layout::Right. The
            // ScalarIdx accessor takes that same flattened index and applies
            // whatever stride the active layout uses, so this is the identical
            // element on every build. It is deliberately not rewritten as
            // (CopyIdx, ComponentIdx): for a square tensor dim[2] == dim[3],
            // so getting those two the wrong way round would silently
            // transpose the state and no bounds check would catch it.
            auto fieldData = field.data();
            for (int i = 0; i < dim0; i++) {
              stk::mesh::Entity        element = buck[i];
              stk::mesh::Entity const* rel     = bulkData.begin_nodes(element);
              for (int j = 0; j < static_cast<int>(dim[1]); j++) {
                stk::mesh::Entity rowNode = rel[j];
                auto              entry   = fieldData.entity_values(rowNode);
                for (int k = 0; k < static_cast<int>(dim[2]); k++) {
                  for (int l = 0; l < static_cast<int>(dim[3]); l++) {
                    array(i, j, k, l) =
                        entry(stk::mesh::ScalarIdx(k * dim[3] + l));
                  }
                }
              }
            }
            break;
          }
        }
      }
    }

    if (stkMeshStruct->getFieldContainer()->hasSphereVolumeField()) {
      sphereVolume[b].resize(buck.size());
    }
    if (stkMeshStruct->getFieldContainer()->hasLatticeOrientationField()) {
      latticeOrientation[b].resize(buck.size());
    }

    stk::mesh::Entity element           = buck[0];
    int               nodes_per_element = bulkData.num_nodes(element);
    for (auto it = mapOfDOFsStructs.begin(); it != mapOfDOFsStructs.end(); ++it) {
      int nComp = it->first.second;
      it->second.wsElNodeEqID_rawVec[b].resize(buck.size() * nodes_per_element * nComp);
      it->second.wsElNodeEqID[b].assign<ElemTag, NodeTag, CompTag>(it->second.wsElNodeEqID_rawVec[b].data(), (int)buck.size(), nodes_per_element, nComp);
      it->second.wsElNodeID_rawVec[b].resize(buck.size() * nodes_per_element);
      it->second.wsElNodeID[b].assign<ElemTag, NodeTag>(it->second.wsElNodeID_rawVec[b].data(), (int)buck.size(), nodes_per_element);
    }

    // i is the element index within bucket b
    for (std::size_t i = 0; i < buck.size(); i++) {
      // Traverse all the elements in this bucket
      element = buck[i];

      // Now, save a map from element GID to workset on this PE
      elemGIDws[gid(element)].ws = b;

      // Now, save a map from element GID to local id on this workset on this PE
      elemGIDws[gid(element)].LID = i;

      stk::mesh::Entity const* node_rels = bulkData.begin_nodes(element);
      nodes_per_element                  = bulkData.num_nodes(element);

      wsElNodeID[b][i].resize(nodes_per_element);
      coords[b][i].resize(nodes_per_element);

      for (auto it = mapOfDOFsStructs.begin(); it != mapOfDOFsStructs.end(); ++it) {
        const auto& ov_indexer         = it->second.overlap_vs_indexer;
        IDArray&    wsElNodeEqID_array = it->second.wsElNodeEqID[b];
        GIDArray&   wsElNodeID_array   = it->second.wsElNodeID[b];
        int         nComp              = it->first.second;
        for (int j = 0; j < nodes_per_element; j++) {
          stk::mesh::Entity node      = node_rels[j];
          wsElNodeID_array((int)i, j) = gid(node);
          for (int k = 0; k < nComp; k++) {
            const GO  node_gid               = it->second.overlap_dofManager.getGlobalDOF(bulkData.identifier(node) - 1, k);
            int const node_lid               = ov_indexer->getLocalElement(node_gid);
            wsElNodeEqID_array((int)i, j, k) = node_lid;
          }
        }
      }

      if (stkMeshStruct->getFieldContainer()->hasSphereVolumeField() && nodes_per_element == 1) {
        auto sphereVolumeData = sphereVolume_field->data();
        sphereVolume[b][i] = sphereVolumeData.entity_values(element)();
      }
      if (stkMeshStruct->getFieldContainer()->hasLatticeOrientationField()) {
        auto latValues           = latticeOrientationData.entity_values(element);
        latticeOrientation[b][i] = EntityValueView(latValues.pointer(), latValues.component_stride());
      }

      // loop over local nodes
      DOFsStruct& dofs_struct   = mapOfDOFsStructs[make_pair(std::string(""), neq)];
      GIDArray&   node_array    = dofs_struct.wsElNodeID[b];
      IDArray&    node_eq_array = dofs_struct.wsElNodeEqID[b];
      for (int j = 0; j < nodes_per_element; j++) {
        const stk::mesh::Entity rowNode  = node_rels[j];
        const GO                node_gid = gid(rowNode);
        const LO                node_lid = ov_node_indexer->getLocalElement(node_gid);

        ALBANY_PANIC(node_lid < 0, "STK1D_Disc: node_lid out of range " << node_lid << std::endl);
        auto coordValues = coordsData.entity_values(rowNode);
        coords[b][i][j]  = EntityValueView(coordValues.pointer(), coordValues.component_stride());

        wsElNodeID[b][i][j] = node_array((int)i, j);

        for (int eq = 0; eq < static_cast<int>(neq); ++eq) wsElNodeEqID[b](i, j, eq) = node_eq_array((int)i, j, eq);
      }
    }
  }

  for (int d = 0; d < stkMeshStruct->numDim; d++) {
    if (stkMeshStruct->PBCStruct.periodic[d]) {
      for (int b = 0; b < num_buckets; b++) {
        for (std::size_t i = 0; i < buckets[b]->size(); i++) {
          int  nodes_per_element = buckets[b]->num_nodes(i);
          bool anyXeqZero        = false;
          for (int j = 0; j < nodes_per_element; j++)
            if (coords[b][i][j][d] == 0.0) anyXeqZero = true;
          if (anyXeqZero) {
            bool flipZeroToScale = false;
            for (int j = 0; j < nodes_per_element; j++)
              if (coords[b][i][j][d] > stkMeshStruct->PBCStruct.scale[d] / 1.9) flipZeroToScale = true;
            if (flipZeroToScale) {
              for (int j = 0; j < nodes_per_element; j++) {
                if (coords[b][i][j][d] == 0.0) {
                  double* xleak = new double[stkMeshStruct->numDim];
                  for (int k = 0; k < stkMeshStruct->numDim; k++)
                    if (k == d)
                      xleak[d] = stkMeshStruct->PBCStruct.scale[d];
                    else
                      xleak[k] = coords[b][i][j][k];
                  std::string transformType = stkMeshStruct->transformType;
                  double      alpha         = stkMeshStruct->felixAlpha;
                  alpha *= pi / 180.;  // convert alpha, read in from
                                       // ParameterList, to radians
                  if ((transformType == "ISMIP-HOM Test A" || transformType == "ISMIP-HOM Test B" || transformType == "ISMIP-HOM Test C" ||
                       transformType == "ISMIP-HOM Test D") &&
                      d == 0) {
                    xleak[2] -= stkMeshStruct->PBCStruct.scale[d] * tan(alpha);
                    StateArray::iterator sHeight = stateArrays.elemStateArrays[b].find("surface_height");
                    if (sHeight != stateArrays.elemStateArrays[b].end()) sHeight->second(int(i), j) -= stkMeshStruct->PBCStruct.scale[d] * tan(alpha);
                  }
                  // xleak is an Albany-owned contiguous copy, so stride 1.
                  coords[b][i][j] = EntityValueView(xleak, 1);
                  toDelete.push_back(xleak);
                }
              }
            }
          }
        }
      }
    }
  }

  typedef AbstractSTKFieldContainer::ScalarValueState ScalarValueState;
  typedef AbstractSTKFieldContainer::QPScalarState    QPScalarState;
  typedef AbstractSTKFieldContainer::QPVectorState    QPVectorState;
  typedef AbstractSTKFieldContainer::QPTensorState    QPTensorState;

  typedef AbstractSTKFieldContainer::ScalarState ScalarState;
  typedef AbstractSTKFieldContainer::VectorState VectorState;
  typedef AbstractSTKFieldContainer::TensorState TensorState;

  // Pull out pointers to shards::Arrays for every bucket, for every state
  // Code is data-type dependent

  AbstractSTKFieldContainer& container = *stkMeshStruct->getFieldContainer();

  ScalarValueState&              scalarValue_states = container.getScalarValueStates();
  const StateInfoStruct&         elem_sis           = container.getElemSIS();
  std::map<std::string, double>& time               = container.getTime();

  // Helper to create MDArray from field data with the correct dimensions.
  // Uses EntityDimension tag for all dimensions.
  using Tag = Albany::EntityDimension;
  auto makeStateArray = [](double* data, std::initializer_list<MDArray::size_type> shape) -> MDArray {
    MDArray ar;
    switch (shape.size()) {
      case 1: ar.assign<Tag>(data, shape.begin()[0]); break;
      case 2: ar.assign<Tag,Tag>(data, shape.begin()[0], shape.begin()[1]); break;
      case 3: ar.assign<Tag,Tag,Tag>(data, shape.begin()[0], shape.begin()[1], shape.begin()[2]); break;
      case 4: ar.assign<Tag,Tag,Tag,Tag>(data, shape.begin()[0], shape.begin()[1], shape.begin()[2], shape.begin()[3]); break;
    }
    return ar;
  };

  // Populate element state arrays using StateInfoStruct dimensions (following Albany's approach).
  // This ensures the MDArray shape matches the logical dimensions (Cell, QP, Dim, Dim),
  // not the flattened STK field extents.
  for (std::size_t b = 0; b < buckets.size(); b++) {
    stk::mesh::Bucket& buck = *buckets[b];
    const MDArray::size_type num_entities = buck.size();

    for (std::size_t is = 0; is < elem_sis.size(); ++is) {
      const StateStruct& st = *elem_sis[is];
      const StateStruct::FieldDims& dim = st.dim;
      auto* field = metaData.get_field<double>(stk::topology::ELEMENT_RANK, st.name);
      if (field == nullptr) continue;
      // The workset state arrays are shards::Array views laid over the
      // bucket's field memory, so this needs the raw pointer. Take it through
      // the new API's expert accessor rather than the legacy field_data:
      // stk::mesh::BucketValues::pointer() is provided for exactly this,
      // handing a pointer to code that cannot take a strided view. The
      // pointer's validity is the same contract the legacy one had, namely
      // until the next mesh modification, and the shape below assumes
      // Layout::Right, which is what a host-only LCM always gets. See the
      // note on ElemStateLayout in Albany_AbstractSTKFieldContainer.hpp.
      auto    fieldData = field->data<stk::mesh::ReadWrite>();
      double* data      = fieldData.bucket_values(buck).pointer();
      if (data == nullptr) continue;

      switch (dim.size()) {
        case 1:
          stateArrays.elemStateArrays[b][st.name] = makeStateArray(data, {num_entities});
          break;
        case 2:
          stateArrays.elemStateArrays[b][st.name] = makeStateArray(data, {num_entities, (MDArray::size_type)dim[1]});
          break;
        case 3:
          stateArrays.elemStateArrays[b][st.name] = makeStateArray(data, {num_entities, (MDArray::size_type)dim[1], (MDArray::size_type)dim[2]});
          break;
        case 4:
          stateArrays.elemStateArrays[b][st.name] = makeStateArray(data, {num_entities, (MDArray::size_type)dim[1], (MDArray::size_type)dim[2], (MDArray::size_type)dim[3]});
          break;
      }
    }

    for (size_t i = 0; i < scalarValue_states.size(); i++) {
      int const                                         size = 1;
      shards::Array<double, shards::NaturalOrder, Cell> array(&time[*scalarValue_states[i]], size);
      MDArray                                           ar   = array;
      stateArrays.elemStateArrays[b][*scalarValue_states[i]] = ar;
    }
  }

  // Process node data sets if present

  if (Teuchos::nonnull(stkMeshStruct->nodal_data_base) && stkMeshStruct->nodal_data_base->isNodeDataPresent()) {
    Teuchos::RCP<NodeFieldContainer> node_states = stkMeshStruct->nodal_data_base->getNodeContainer();

    stk::mesh::BucketVector const& node_buckets = bulkData.get_buckets(stk::topology::NODE_RANK, select_owned_in_part);

    const size_t numNodeBuckets = node_buckets.size();

    stateArrays.nodeStateArrays.resize(numNodeBuckets);
    for (std::size_t b = 0; b < numNodeBuckets; b++) {
      stk::mesh::Bucket& buck = *node_buckets[b];
      for (NodeFieldContainer::iterator nfs = node_states->begin(); nfs != node_states->end(); ++nfs) {
        stateArrays.nodeStateArrays[b][(*nfs).first] = Teuchos::rcp_dynamic_cast<AbstractSTKNodeFieldContainer>((*nfs).second)->getMDA(buck);
      }
    }
  }

  computeWorksetInfoErodibleCells();
}

void
STKDiscretization::computeWorksetInfoErodibleCells()
{
  // Mark every owned cell that touches a side-set whose name contains
  // "erodible". Same naming convention as element death
  // (Application::applyDeathToActivePart) and erodible-DBC handling
  // (computeNodeSets), so a single mesh tag drives all three.
  stk::mesh::Selector erodible_surface;
  bool                have_erodible_surface = false;
  for (auto& kv : stkMeshStruct->ssPartVec) {
    if (kv.second == nullptr) continue;
    if (kv.first.find("erodible") == std::string::npos) continue;
    erodible_surface      = have_erodible_surface ? (erodible_surface | stk::mesh::Selector(*kv.second)) :
                                                    stk::mesh::Selector(*kv.second);
    have_erodible_surface = true;
  }

  // The per-cell face-membership test below is rank-LOCAL, and that is
  // not safe in parallel. When a death paints a newly-exposed face into
  // an "-erodible" side-set, only the face OWNER changes the part
  // membership (Albany_ElementDeath.cpp, Phase 5). A live cell on
  // ANOTHER rank references that same face, but its copy's erodible
  // part membership can be stale -- so the owner rank of the live cell
  // sees the face as non-erodible and mis-classifies the cell. Because
  // cell_is_erodible drives the ACE ocean-exposure branch
  // (ACEThermalParameters: a submerged erodible cell latches its bluff
  // salinity to the ocean value, changing melt temperature, ice
  // saturation, and thermal conductivity), a single mis-classified
  // boundary cell forks the thermal solution and cascades into
  // divergent erosion. This is the same rank-locality that
  // computeNodeSets already guards for the erodible DBC clipping; mirror
  // it here by gathering the erodible-surface FACE global ids across
  // ranks (owners are authoritative), then classify by that global set
  // so the result is processor-independent. (GitHub issue #115.)
  std::set<GO> erodible_face_gids;
  if (have_erodible_surface) {
    std::vector<stk::mesh::Entity> local_faces;
    stk::mesh::Selector            select_local_erodible_faces =
        erodible_surface & (stk::mesh::Selector(metaData.locally_owned_part()) | stk::mesh::Selector(metaData.globally_shared_part()));
    stk::mesh::get_selected_entities(select_local_erodible_faces, bulkData.buckets(metaData.side_rank()), local_faces);
    std::vector<GO> local_gids;
    local_gids.reserve(local_faces.size());
    for (auto const& f : local_faces) local_gids.push_back(gid(f));

    int const num_procs = comm->getSize();
    if (num_procs > 1) {
      int const        local_count = static_cast<int>(local_gids.size());
      std::vector<int> counts(num_procs);
      Teuchos::gatherAll(*comm, 1, &local_count, num_procs, counts.data());
      std::vector<int> displs(num_procs, 0);
      for (int i = 1; i < num_procs; ++i) displs[i] = displs[i - 1] + counts[i - 1];
      int const       total = displs[num_procs - 1] + counts[num_procs - 1];
      std::vector<GO> all_gids(total);
      auto const*     mpi_comm = dynamic_cast<Teuchos::MpiComm<int> const*>(comm.get());
      MPI_Allgatherv(
          local_gids.data(), local_count, MPI_LONG_LONG,
          all_gids.data(), counts.data(), displs.data(), MPI_LONG_LONG,
          *mpi_comm->getRawMpiComm());
      erodible_face_gids.insert(all_gids.begin(), all_gids.end());
    } else {
      erodible_face_gids.insert(local_gids.begin(), local_gids.end());
    }
  }

  stk::mesh::Selector select_owned_in_part = stk::mesh::Selector(metaData.universal_part()) & stk::mesh::Selector(metaData.locally_owned_part());
  auto*               active_part_ws       = stkMeshStruct->getActivePart();
  if (active_part_ws != nullptr) {
    select_owned_in_part &= stk::mesh::Selector(*active_part_ws);
  }

  auto const& cell_buckets     = bulkData.get_buckets(stk::topology::ELEMENT_RANK, select_owned_in_part);
  auto const  num_cell_buckets = cell_buckets.size();
  cell_is_erodible.resize(num_cell_buckets);
  for (std::size_t b = 0; b < num_cell_buckets; ++b) {
    auto&      cell_bucket = *cell_buckets[b];
    auto const num_cells   = cell_bucket.size();
    cell_is_erodible[b]    = Teuchos::arcp<std::uint8_t>(num_cells);
    std::fill(cell_is_erodible[b].begin(), cell_is_erodible[b].end(), 0);
    if (!have_erodible_surface) continue;
    for (std::size_t i = 0; i < num_cells; ++i) {
      auto       cell       = cell_bucket[i];
      auto const num_faces  = bulkData.num_faces(cell);
      auto const face_begin = bulkData.begin_faces(cell);
      for (unsigned f = 0; f < num_faces; ++f) {
        if (erodible_face_gids.count(gid(face_begin[f])) > 0) {
          cell_is_erodible[b][i] = 1;
          break;
        }
      }
    }
  }
}

void
STKDiscretization::computeSideSets()
{
  // Clean up existing sideset structure if remeshing
  for (size_t i = 0; i < sideSets.size(); ++i) {
    sideSets[i].clear();  // empty the ith map
  }

  // iterator over all side_rank parts found in the mesh
  std::map<std::string, stk::mesh::Part*>::iterator ss = stkMeshStruct->ssPartVec.begin();

  int numBuckets = wsEBNames.size();

  sideSets.resize(numBuckets);  // Need a sideset list per workset

  while (ss != stkMeshStruct->ssPartVec.end()) {
    // Get all owned sides in this side set
    stk::mesh::Selector select_owned_in_sspart = stk::mesh::Selector(*(ss->second)) & stk::mesh::Selector(metaData.locally_owned_part());

    std::vector<stk::mesh::Entity> sides;
    stk::mesh::get_selected_entities(
        select_owned_in_sspart,  // sides local to this processor
        bulkData.buckets(metaData.side_rank()),
        sides);

    *out << "STKDisc: sideset " << ss->first << " has size " << sides.size() << "  on Proc 0." << std::endl;

    // loop over the sides to see what they are, then fill in the data holder
    // for side set options, look at
    // $TRILINOS_DIR/packages/stk/stk_usecases/mesh/UseCase_13.cpp

    for (std::size_t localSideID = 0; localSideID < sides.size(); localSideID++) {
      stk::mesh::Entity sidee = sides[localSideID];

      ALBANY_PANIC(bulkData.num_elements(sidee) < 1, "STKDisc: side in side set " << ss->first << " has no connected elements" << std::endl);

      stk::mesh::Entity elem = bulkData.begin_elements(sidee)[0];

      // containing the side. Note that if the side is internal, it will show up
      // twice in the
      // element list, once for each element that contains it.

      SideStruct sStruct;

      // Save side (global id)
      sStruct.side_GID = bulkData.identifier(sidee) - 1;

      // Save elem id. This is the global element id
      sStruct.elem_GID = gid(elem);

      int workset = elemGIDws[sStruct.elem_GID].ws;  // Get the ws that this element lives in

      // Save elem id. This is the local element id within the workset
      sStruct.elem_LID = elemGIDws[sStruct.elem_GID].LID;

      // Save the side identifier inside of the element. This starts at zero
      // here.
      sStruct.side_local_id = determine_local_side_id(elem, sidee);

      // Save the index of the element block that this elem lives in
      sStruct.elem_ebIndex = stkMeshStruct->getMeshSpecs()[0]->ebNameToIndex[wsEBNames[workset]];

      SideSetList&          ssList = sideSets[workset];       // Get a ref to the side set map for this ws
      SideSetList::iterator it     = ssList.find(ss->first);  // Get an iterator to the correct sideset (if any)

      if (it != ssList.end()) {
        // The sideset has already been created
        it->second.push_back(sStruct);  // Save this side to the vector that
                                        // belongs to the name ss->first
      } else {
        // Add the key ss->first to the map, and the side vector to that map
        std::vector<SideStruct> tmpSSVec;
        tmpSSVec.push_back(sStruct);

        ssList.insert(SideSetList::value_type(ss->first, tmpSSVec));
      }
    }

    ss++;
  }

#if defined(ALBANY_CONTACT)
  contactManager = Teuchos::rcp(new ContactManager(discParams, *this, stkMeshStruct->getMeshSpecs()));
#endif
}

unsigned
STKDiscretization::determine_local_side_id(const stk::mesh::Entity elem, stk::mesh::Entity side)
{
  using namespace stk;

  stk::topology elem_top = bulkData.bucket(elem).topology();

  const unsigned num_elem_nodes = bulkData.num_nodes(elem);
  const unsigned num_side_nodes = bulkData.num_nodes(side);

  stk::mesh::Entity const* elem_nodes = bulkData.begin_nodes(elem);
  stk::mesh::Entity const* side_nodes = bulkData.begin_nodes(side);

  const stk::topology::rank_t side_rank = metaData.side_rank();

  int side_id = -1;

  if (num_elem_nodes == 0 || num_side_nodes == 0) {
    // Node relations are not present, look at elem->face

    const unsigned           num_sides  = bulkData.num_connectivity(elem, side_rank);
    stk::mesh::Entity const* elem_sides = bulkData.begin(elem, side_rank);

    for (unsigned i = 0; i < num_sides; ++i) {
      const stk::mesh::Entity elem_side = elem_sides[i];

      if (bulkData.identifier(elem_side) == bulkData.identifier(side)) {
        // Found the local side in the element
        side_id = static_cast<int>(i);
        return side_id;
      }
    }

    if (side_id < 0) {
      std::ostringstream msg;
      msg << "determine_local_side_id( ";
      msg << elem_top.name();
      msg << " , Element[ ";
      msg << bulkData.identifier(elem);
      msg << " ]{";
      for (unsigned i = 0; i < num_sides; ++i) {
        msg << " " << bulkData.identifier(elem_sides[i]);
      }
      msg << " } , Side[ ";
      msg << bulkData.identifier(side);
      msg << " ] ) FAILED";
      throw std::runtime_error(msg.str());
    }
  } else {  // Conventional elem->node - side->node connectivity present

    std::vector<unsigned> side_map;
    for (unsigned i = 0; side_id == -1 && i < elem_top.num_sides(); ++i) {
      stk::topology side_top = elem_top.side_topology(i);
      side_map.clear();
      elem_top.side_node_ordinals(i, std::back_inserter(side_map));

      if (num_side_nodes == side_top.num_nodes()) {
        side_id = i;

        for (unsigned j = 0; side_id == static_cast<int>(i) && j < side_top.num_nodes(); ++j) {
          stk::mesh::Entity elem_node = elem_nodes[side_map[j]];

          bool found = false;

          for (unsigned k = 0; !found && k < side_top.num_nodes(); ++k) {
            found = elem_node == side_nodes[k];
          }

          if (!found) {
            side_id = -1;
          }
        }
      }
    }

    if (side_id < 0) {
      std::ostringstream msg;
      msg << "determine_local_side_id( ";
      msg << elem_top.name();
      msg << " , Element[ ";
      msg << bulkData.identifier(elem);
      msg << " ]{";
      for (unsigned i = 0; i < num_elem_nodes; ++i) {
        msg << " " << bulkData.identifier(elem_nodes[i]);
      }
      msg << " } , Side[ ";
      msg << bulkData.identifier(side);
      msg << " ]{";
      for (unsigned i = 0; i < num_side_nodes; ++i) {
        msg << " " << bulkData.identifier(side_nodes[i]);
      }
      msg << " } ) FAILED";
      throw std::runtime_error(msg.str());
    }
  }

  return static_cast<unsigned>(side_id);
}

void
STKDiscretization::computeNodeSets()
{
  std::map<std::string, stk::mesh::Part*>::iterator ns                = stkMeshStruct->nsPartVec.begin();
  AbstractSTKFieldContainer::VectorFieldType*       coordinates_field = stkMeshStruct->getCoordinatesField();

  // Element-death Dirichlet-BC propagation. A node set whose name
  // contains "erodible" carries a Dirichlet BC on an eroding surface,
  // but the node set itself is a full-depth slab (it spans the bluff
  // interior and back face, not just the exposed face). Restrict it to
  // the nodes of the "-erodible" side-set(s): those side-sets track the
  // receding surface because process_killed_elements paints every
  // newly-exposed face into them (see Application::applyDeathToActivePart),
  // and STK induces face -> node membership. Rebuilt on every
  // rebuildWorksets(), this intersection follows the surface as it
  // erodes -- and keeps the BC off interior/back nodes from step 0.
  stk::mesh::Selector erodible_surface;
  bool                have_erodible_surface = false;
  for (auto& kv : stkMeshStruct->ssPartVec) {
    if (kv.second == nullptr) continue;
    if (kv.first.find("erodible") == std::string::npos) continue;
    erodible_surface      = have_erodible_surface ? (erodible_surface | stk::mesh::Selector(*kv.second)) :
                                                    stk::mesh::Selector(*kv.second);
    have_erodible_surface = true;
  }

  // The face -> node induced membership behind the erodible clipping is
  // rank-LOCAL: without aura ghosting, a rank can own a node of an
  // erodible face it does not have, see the node as outside the
  // erodible surface, and (post DBC elimination) write a zero into its
  // owned output slot while other ranks apply the BC for assembly.
  // Gather the union of erodible-surface node GIDs across ranks so the
  // clipped membership is globally consistent.
  std::set<GO> erodible_surface_gids;
  if (have_erodible_surface) {
    std::vector<stk::mesh::Entity> local_surface_nodes;
    stk::mesh::Selector            select_local_surface =
        erodible_surface & (stk::mesh::Selector(metaData.locally_owned_part()) | stk::mesh::Selector(metaData.globally_shared_part()));
    stk::mesh::get_selected_entities(select_local_surface, bulkData.buckets(stk::topology::NODE_RANK), local_surface_nodes);
    std::vector<GO> local_gids;
    local_gids.reserve(local_surface_nodes.size());
    for (auto const& n : local_surface_nodes) local_gids.push_back(gid(n));

    int const num_procs = comm->getSize();
    if (num_procs > 1) {
      int const        local_count = static_cast<int>(local_gids.size());
      std::vector<int> counts(num_procs);
      Teuchos::gatherAll(*comm, 1, &local_count, num_procs, counts.data());
      std::vector<int> displs(num_procs, 0);
      for (int i = 1; i < num_procs; ++i) displs[i] = displs[i - 1] + counts[i - 1];
      int const       total = displs[num_procs - 1] + counts[num_procs - 1];
      std::vector<GO> all_gids(total);
      auto const*     mpi_comm = dynamic_cast<Teuchos::MpiComm<int> const*>(comm.get());
      MPI_Allgatherv(
          local_gids.data(), local_count, MPI_LONG_LONG,
          all_gids.data(), counts.data(), displs.data(), MPI_LONG_LONG,
          *mpi_comm->getRawMpiComm());
      erodible_surface_gids.insert(all_gids.begin(), all_gids.end());
    } else {
      erodible_surface_gids.insert(local_gids.begin(), local_gids.end());
    }
  }

  auto node_indexer = createGlobalLocalIndexer(m_node_vs);
  while (ns != stkMeshStruct->nsPartVec.end()) {  // Iterate over Node Sets
    // Get all owned nodes in this node set
    stk::mesh::Selector select_owned_in_nspart = stk::mesh::Selector(*(ns->second)) & stk::mesh::Selector(metaData.locally_owned_part());

    bool const clip_to_erodible_surface = have_erodible_surface && ns->first.find("erodible") != std::string::npos;

    std::vector<stk::mesh::Entity> nodes;
    stk::mesh::get_selected_entities(select_owned_in_nspart, bulkData.buckets(stk::topology::NODE_RANK), nodes);
    // Erodible node sets are clipped to the live eroding surface, by the
    // globally gathered GID set so the result is rank-independent.
    if (clip_to_erodible_surface) {
      std::vector<stk::mesh::Entity> clipped;
      clipped.reserve(nodes.size());
      for (auto const& n : nodes) {
        if (erodible_surface_gids.count(gid(n)) > 0) clipped.push_back(n);
      }
      nodes.swap(clipped);
    }

    nodeSets[ns->first].resize(nodes.size());
    auto nsCoordsData = coordinates_field->data();
    nodeSetGIDs[ns->first].resize(nodes.size());
    nodeSetCoords[ns->first].resize(nodes.size());
    //    nodeSetIDs.push_back(ns->first); // Grab string ID
    *out << "STKDisc: nodeset " << ns->first << " has size " << nodes.size() << "  on Proc 0." << std::endl;
    for (std::size_t i = 0; i < nodes.size(); i++) {
      GO  node_gid              = gid(nodes[i]);
      int node_lid              = node_indexer->getLocalElement(node_gid);
      nodeSetGIDs[ns->first][i] = node_gid;
      nodeSets[ns->first][i].resize(neq);
      for (std::size_t eq = 0; eq < neq; ++eq) {
        nodeSets[ns->first][i][eq] = getOwnedDOF(node_lid, eq);
      }
      auto nsValues               = nsCoordsData.entity_values(nodes[i]);
      nodeSetCoords[ns->first][i] = EntityValueView(nsValues.pointer(), nsValues.component_stride());
    }

    // Overlap-scope nodeset (includes ghosted nodes): used by DBC DOF
    // elimination so every rank has descriptors for constrained DOFs it
    // ghosts.
    stk::mesh::Selector select_overlap_in_nspart =
        stk::mesh::Selector(*(ns->second)) &
        (stk::mesh::Selector(metaData.locally_owned_part()) | stk::mesh::Selector(metaData.globally_shared_part()));
    std::vector<stk::mesh::Entity> overlap_nodes;
    stk::mesh::get_selected_entities(select_overlap_in_nspart, bulkData.buckets(stk::topology::NODE_RANK), overlap_nodes);
    // Clip erodible node sets exactly as the owned-scope set above:
    // without this, DBC DOF elimination sees the authored full-depth
    // slabs (which jointly cover the whole mesh), classifies every DOF
    // as constrained, and the ACE thermal subdomain silently loses its
    // time-dependent BCs (the frozen-bluff / no-denudation regression).
    if (clip_to_erodible_surface) {
      std::vector<stk::mesh::Entity> clipped;
      clipped.reserve(overlap_nodes.size());
      for (auto const& n : overlap_nodes) {
        if (erodible_surface_gids.count(gid(n)) > 0) clipped.push_back(n);
      }
      overlap_nodes.swap(clipped);
    }
    auto nsOverlapCoordsData = coordinates_field->data();
    nodeSetOverlapGIDs[ns->first].resize(overlap_nodes.size());
    nodeSetOverlapCoords[ns->first].resize(overlap_nodes.size());
    for (std::size_t i = 0; i < overlap_nodes.size(); ++i) {
      nodeSetOverlapGIDs[ns->first][i]   = gid(overlap_nodes[i]);
      auto nsOvValues                    = nsOverlapCoordsData.entity_values(overlap_nodes[i]);
      nodeSetOverlapCoords[ns->first][i] = EntityValueView(nsOvValues.pointer(), nsOvValues.component_stride());
    }
    ns++;
  }
}

void
STKDiscretization::setupExodusOutput()
{
  if (stkMeshStruct->exoOutput) {
    outputInterval = 0;

    std::string str = stkMeshStruct->exoOutFile;

    Ioss::Init::Initializer io;

    mesh_data = Teuchos::rcp(new stk::io::StkMeshIoBroker(getMpiCommFromTeuchosComm(comm)));
    mesh_data->set_bulk_data(bulkData);
    // mesh_data->set_bulk_data(Teuchos::get_shared_ptr(bulkData));
    //  IKT, 8/16/19: The following is needed to get correct output file for
    //  Schwarz problems Please see:
    //  https://github.com/trilinos/Trilinos/issues/5479
    mesh_data->property_add(Ioss::Property("FLUSH_INTERVAL", 1));
    outputFileIdx = mesh_data->create_output_mesh(str, stk::io::WRITE_RESULTS);

    // STK and Ioss/Exodus only allow TRANSIENT fields to be exported.
    // *Some* fields with MESH role are also allowed, but only if they
    // have a predefined name (e.g., "coordinates", "ids", "connectivity",...).
    // Therefore, we *ignore* all fields not marked as TRANSIENT.
    const stk::mesh::FieldVector& fields = mesh_data->meta_data().get_fields();
    for (size_t i = 0; i < fields.size(); i++) {
      auto attr = fields[i]->attribute<Ioss::Field::RoleType>();
      if (attr != nullptr && *attr == Ioss::Field::TRANSIENT) {
        mesh_data->add_field(outputFileIdx, *fields[i]);
      }
    }
  }
}

void
STKDiscretization::reNameExodusOutput(std::string& filename)
{
  if (stkMeshStruct->exoOutput && !mesh_data.is_null()) {
    // Delete the mesh data object and recreate it
    mesh_data = Teuchos::null;

    stkMeshStruct->exoOutFile = filename;

    // reset reference value for monotonic time function call as we are writing
    // to a new file
    previous_time_label = -1.0e32;
  }
}

// Convert the stk mesh on this processor to a nodal graph.
// todo Dev/tested on linear elements only.
void
STKDiscretization::meshToGraph()
{
  if (Teuchos::is_null(stkMeshStruct->nodal_data_base)) {
    return;
  }
  if (!stkMeshStruct->nodal_data_base->isNodeDataPresent()) {
    return;
  }

  // Set up the CRS graph used for solution transfer and projection mass
  // matrices. Assume the Crs row size is 27, which is the maximum number
  // required for first-order hexahedral elements.

  nodalMatrixFactory = Teuchos::rcp(new ThyraCrsMatrixFactory(m_overlap_node_vs, m_overlap_node_vs, 27));

  // Elements that surround a given node, in the form of Entity's.
  std::vector<std::vector<stk::mesh::Entity>> sur_elem;
  // numOverlapNodes are the total # of nodes seen by this pe
  // numOwnedNodes are the total # of nodes owned by this pe
  sur_elem.resize(numOverlapNodes);

  // Get the elements owned by the current processor
  stk::mesh::Selector select_owned_in_part = stk::mesh::Selector(metaData.universal_part()) & stk::mesh::Selector(metaData.locally_owned_part());

  // Exclude deactivated (eroded) elements if active part exists
  auto* active_part_se = stkMeshStruct->getActivePart();
  if (active_part_se != nullptr) {
    select_owned_in_part &= stk::mesh::Selector(*active_part_se);
  }

  const stk::mesh::BucketVector& buckets = bulkData.get_buckets(stk::topology::ELEMENT_RANK, select_owned_in_part);

  auto ov_node_indexer = createGlobalLocalIndexer(m_overlap_node_vs);
  for (size_t b = 0; b < buckets.size(); ++b) {
    const stk::mesh::Bucket& buck_cells = *buckets[b];
    // Find the surrounding elements for each node owned by this processor.
    for (std::size_t ecnt = 0; ecnt < buck_cells.size(); ecnt++) {
      const stk::mesh::Entity  e             = buck_cells[ecnt];
      const stk::mesh::Entity* node_rels     = bulkData.begin_nodes(e);
      const size_t             num_node_rels = bulkData.num_nodes(e);

      // Loop over nodes within the element.
      for (std::size_t ncnt = 0; ncnt < num_node_rels; ++ncnt) {
        const stk::mesh::Entity rowNode = node_rels[ncnt];
        GO                      nodeGID = gid(rowNode);
        int                     nodeLID = ov_node_indexer->getLocalElement(nodeGID);
        // In the case of degenerate elements, where a node can be entered into
        // the connect table twice, need to check to make sure that this element
        // is not already listed as surrounding this node.
        std::vector<stk::mesh::Entity> const sur_elem_node_lid = sur_elem[nodeLID];
        if (sur_elem[nodeLID].empty() || !in_list(e, sur_elem_node_lid)) {
          sur_elem[nodeLID].push_back(e);
        }
      }
    }
  }

  std::size_t max_nsur = 0;
  for (int ncnt = 0; ncnt < numOverlapNodes; ncnt++) {
    if (sur_elem[ncnt].empty()) {
      ALBANY_ABORT("Node = " << ncnt + 1 << " has no elements" << std::endl);
    } else {
      std::size_t nsur = sur_elem[ncnt].size();
      if (nsur > max_nsur) max_nsur = nsur;
    }
  }

  // end find_surrnd_elems

  // find_adjacency

  // Note that the center node of a subgraph must be owned by this pe, but we
  // want all nodes in the overlap graph to be covered in the nodal graph.

  // loop over all the nodes owned by this PE
  for (LO ncnt = 0; ncnt < numOverlapNodes; ++ncnt) {
    Teuchos::Array<GO> adjacency;
    GO                 globalrow = ov_node_indexer->getGlobalElement(ncnt);
    // loop over the elements surrounding node ncnt
    for (std::size_t ecnt = 0; ecnt < sur_elem[ncnt].size(); ecnt++) {
      const stk::mesh::Entity  elem          = sur_elem[ncnt][ecnt];
      const stk::mesh::Entity* node_rels     = bulkData.begin_nodes(elem);
      const size_t             num_node_rels = bulkData.num_nodes(elem);
      // loop over the nodes in the surrounding element elem
      for (std::size_t lnode = 0; lnode < num_node_rels; ++lnode) {
        const stk::mesh::Entity node_a = node_rels[lnode];
        // entry is the GID of each node
        GO entry = gid(node_a);
        // Every node in an element adjacent to node 'globalrow' is in this
        // graph.
        if (!in_list(entry, adjacency)) {
          adjacency.push_back(entry);
        }
      }
    }
    nodalMatrixFactory->insertGlobalIndices(globalrow, adjacency());
  }

  // end find_adjacency

  nodalMatrixFactory->fillComplete();
  // Pass the graph RCP to the nodal data block
  stkMeshStruct->nodal_data_base->updateNodalGraph(nodalMatrixFactory.getConst());
}

void
STKDiscretization::printVertexConnectivity()
{
  if (Teuchos::is_null(nodalMatrixFactory)) {
    return;
  }

  auto               ov_node_indexer = createGlobalLocalIndexer(m_overlap_node_vs);
  auto               dummy_op        = nodalMatrixFactory->createOp();
  Teuchos::Array<LO> indices;
  Teuchos::Array<ST> vals;
  for (int i = 0; i < numOverlapNodes; ++i) {
    GO globalvert = ov_node_indexer->getGlobalElement(i);

    std::cout << "Center vert is : " << globalvert + 1 << std::endl;

    getLocalRowValues(dummy_op, i, indices, vals);

    for (int j = 0; j < indices.size(); j++) {
      std::cout << "                  " << ov_node_indexer->getGlobalElement(indices[j]) + 1 << std::endl;
    }
  }
}

void
STKDiscretization::buildSideSetProjectors()
{
  // Note: the Global index of a node should be the same in both this and the
  // side discretizations
  //       since the underlying STK entities should have the same ID
  Teuchos::RCP<Thyra_VectorSpace const> ss_ov_vs, ss_vs;
  Teuchos::RCP<ThyraCrsMatrixFactory>   graphP, ov_graphP;
  Teuchos::RCP<Thyra_LinearOp>          P, ov_P;

  Teuchos::Array<GO> cols(1);
  Teuchos::Array<ST> vals(1);
  vals[0] = 1.0;

  Teuchos::ArrayView<const GO> ss_indices;
  stk::mesh::EntityRank        SIDE_RANK = stkMeshStruct->metaData->side_rank();
  for (auto it : sideSetDiscretizationsSTK) {
    // Extract the discretization
    std::string const&           sideSetName = it.first;
    const STKDiscretization&     disc        = *it.second;
    const AbstractSTKMeshStruct& ss_mesh     = *disc.stkMeshStruct;

    // Get the maps
    ss_ov_vs = disc.getOverlapVectorSpace();
    ss_vs    = disc.getVectorSpace();

    // Extract the sides
    stk::mesh::Part&               part     = *stkMeshStruct->ssPartVec.find(it.first)->second;
    stk::mesh::Selector            selector = stk::mesh::Selector(part) & stk::mesh::Selector(stkMeshStruct->metaData->locally_owned_part());
    std::vector<stk::mesh::Entity> sides;
    stk::mesh::get_selected_entities(selector, stkMeshStruct->bulkData->buckets(SIDE_RANK), sides);

    // The projector: first the overlapped...
    ov_graphP = Teuchos::rcp(new ThyraCrsMatrixFactory(getOverlapVectorSpace(), ss_ov_vs, 1));

    std::map<GO, GO> const&                 side_cell_map       = sideToSideSetCellMap.at(it.first);
    std::map<GO, std::vector<int>> const&   node_numeration_map = sideNodeNumerationMap.at(it.first);
    std::set<GO>                            processed_node;
    GO                                      node_gid, ss_node_gid, side_gid, ss_cell_gid;
    std::pair<std::set<GO>::iterator, bool> check;
    stk::mesh::Entity                       ss_cell;
    for (auto side : sides) {
      side_gid    = gid(side);
      ss_cell_gid = side_cell_map.at(side_gid);
      ss_cell     = ss_mesh.bulkData->get_entity(stk::topology::ELEM_RANK, ss_cell_gid + 1);

      int                      num_side_nodes = stkMeshStruct->bulkData->num_nodes(side);
      const stk::mesh::Entity* side_nodes     = stkMeshStruct->bulkData->begin_nodes(side);
      const stk::mesh::Entity* ss_cell_nodes  = ss_mesh.bulkData->begin_nodes(ss_cell);
      for (int i(0); i < num_side_nodes; ++i) {
        node_gid = gid(side_nodes[i]);
        check    = processed_node.insert(node_gid);
        if (check.second) {
          // This node was not processed before. Let's do it.
          ss_node_gid = disc.gid(ss_cell_nodes[node_numeration_map.at(side_gid)[i]]);

          for (int eq(0); eq < static_cast<int>(neq); ++eq) {
            cols[0] = getGlobalDOF(node_gid, eq);
            ov_graphP->insertGlobalIndices(disc.getGlobalDOF(ss_node_gid, eq), cols());
          }
        }
      }
    }

    ov_graphP->fillComplete();
    ov_P = ov_graphP->createOp();
    assign(ov_P, 1.0);
    ov_projectors[sideSetName] = ov_P;

    // ...then the non-overlapped
    graphP = Teuchos::rcp(new ThyraCrsMatrixFactory(getVectorSpace(), ss_vs, ov_graphP));

    P = graphP->createOp();
    assign(P, 1.0);
    projectors[sideSetName] = P;
  }
}

void
STKDiscretization::updateMesh()
{
  auto const& nodal_param_states = stkMeshStruct->getFieldContainer()->getNodalParameterSIS();
  nodalDOFsStructContainer.addEmptyDOFsStruct("ordinary_solution", "", neq);
  nodalDOFsStructContainer.addEmptyDOFsStruct("mesh_nodes", "", 1);
  for (auto is = 0; is < nodal_param_states.size(); ++is) {
    auto const& param_state = *nodal_param_states[is];
    auto const& dim         = param_state.dim;
    auto        num_comps   = 1;
    if (dim.size() == 3) {  // vector
      num_comps = dim[2];
    } else if (dim.size() == 4) {  // tensor
      num_comps = dim[2] * dim[3];
    }

    nodalDOFsStructContainer.addEmptyDOFsStruct(param_state.name, param_state.meshPart, num_comps);
  }

  computeNodalVectorSpaces(false);
  computeOwnedNodesAndUnknowns();
  computeNodalVectorSpaces(true);
  computeOverlapNodesAndUnknowns();
  setupMLCoords();
  transformMesh();
  computeGraphs();
  computeWorksetInfo();
  computeNodeSets();
  computeSideSets();
  setupExodusOutput();

  // Build the node graph needed for the mass matrix for solution transfer and
  // projection operations
  // FIXME this only needs to be called if we are using the L2 Projection
  // response
  meshToGraph();
  //  printVertexConnectivity();
  // meshToGraph();
  // printVertexConnectivity();

  // If the mesh struct stores sideSet mesh structs, we update them
  if (stkMeshStruct->sideSetMeshStructs.size() > 0) {
    for (auto it : stkMeshStruct->sideSetMeshStructs) {
      auto side_disc = Teuchos::rcp(new STKDiscretization(discParams, it.second, comm));
      side_disc->updateMesh();
      sideSetDiscretizations.insert(std::make_pair(it.first, side_disc));
      sideSetDiscretizationsSTK.insert(std::make_pair(it.first, side_disc));

      stkMeshStruct->buildCellSideNodeNumerationMap(it.first, sideToSideSetCellMap[it.first], sideNodeNumerationMap[it.first]);
    }
    buildSideSetProjectors();
  }
}

void
STKDiscretization::rebuildWorksets()
{
  // Phase 0 of the activePart-based element-death port: re-run only the
  // workset-related subset of updateMesh(). Safe to call mid-run only when
  // the global DOF map and Jacobian graph are unchanged (true when no cells
  // have been removed from activePart, as in Phase 0). Per-cell state
  // survives because computeWorksetInfo() re-reads from STK fields.
  computeWorksetInfo();
  computeNodeSets();
  computeSideSets();
}

void
STKDiscretization::rebuildAfterTopologyChange()
{
  // A topology-changing element death (clone-before-disconnect in
  // Application::applyDeathToActivePart) added cloned nodes -- which carry
  // new global ids, so the owned/overlap DOF maps grow -- and, in parallel,
  // modification_end may have migrated ownership of boundary nodes across
  // ranks. rebuildWorksets() refreshes only worksets/nodesets/sidesets and
  // leaves the owned/overlap vector spaces, DOF maps and Jacobian graph
  // describing the pre-death partition; in parallel that stale partition makes
  // the CombineAndScatter scatter/combine target the wrong DOFs and corrupts
  // residual assembly (the bluff detonates ~step 992; serial is immune as it
  // has no overlap/combine layer). Re-run the map/graph subset of
  // updateMesh(). The nodal DOFsStruct containers were populated on the first
  // updateMesh() and persist, so we start at computeNodalVectorSpaces(); we
  // skip transformMesh() (would re-apply the coordinate transform every death)
  // and setupExodusOutput() (would reset the open output file).
  computeNodalVectorSpaces(false);
  computeOwnedNodesAndUnknowns();
  computeNodalVectorSpaces(true);
  computeOverlapNodesAndUnknowns();
  // NOTE: deliberately NOT calling setupMLCoords() here. It is a
  // once-at-construction call: RigidBodyModes::clearCoordinatesAndNullspace()
  // nulls the traits object after MueLu/FROSch builds the preconditioner the
  // first time, so setCoordinatesAndNullspace() is not re-entrant (a re-call
  // dereferences the null traits and segfaults). It is also unnecessary for
  // the erosion path: once the rigid-body nullspace has been consumed, MueLu
  // rebuilds on the new matrix with coordinate-free aggregation, so the stale
  // ML coordinates do not affect correctness.
  computeGraphs();
  computeWorksetInfo();
  computeNodeSets();
  computeSideSets();
}

stk::mesh::EntityVector
STKDiscretization::findDetachedCells(
    std::vector<std::string> const& anchor_node_sets,
    stk::mesh::EntityVector const&  pending_dead)
{
  stk::mesh::EntityVector detached;

  auto* active_part = stkMeshStruct->getActivePart();
  if (active_part == nullptr) return detached;
  auto* dead_part = stkMeshStruct->getDeadCellsPart();

  int const   num_procs = comm->getSize();
  auto const* mpi_comm  = dynamic_cast<Teuchos::MpiComm<int> const*>(comm.get());

  // Seed the reachable set with the anchor node sets (owned + shared), the
  // kinematic ground. These nodes are reachable regardless of cell
  // liveness; the flood then spreads from them only through live cells.
  std::unordered_set<GO> reachable;
  for (auto const& nsname : anchor_node_sets) {
    auto it = stkMeshStruct->nsPartVec.find(nsname);
    if (it == stkMeshStruct->nsPartVec.end() || it->second == nullptr) {
      *out << "STKDisc: WARNING -- anchor node set '" << nsname << "' not found; ignored.\n";
      continue;
    }
    stk::mesh::Selector sel =
        stk::mesh::Selector(*(it->second)) &
        (stk::mesh::Selector(metaData.locally_owned_part()) | stk::mesh::Selector(metaData.globally_shared_part()));
    std::vector<stk::mesh::Entity> nodes;
    stk::mesh::get_selected_entities(sel, bulkData.buckets(stk::topology::NODE_RANK), nodes);
    for (auto const& n : nodes) reachable.insert(gid(n));
  }

  // Guard: if no anchor node was found on any rank the seed is empty and
  // every live cell would look detached. Refuse to erode the whole mesh;
  // warn and leave the step untouched.
  {
    long long       local_seed  = static_cast<long long>(reachable.size());
    long long       global_seed = 0;
    Teuchos::reduceAll(*comm, Teuchos::REDUCE_SUM, 1, &local_seed, &global_seed);
    if (global_seed == 0) {
      *out << "STKDisc: WARNING -- no anchor nodes found for the disconnection "
              "check; skipping (no cells removed).\n";
      return detached;
    }
  }

  // Owned live cells: in activePart, not yet in deadCellsPart, and not in
  // this step's pending kills (those are treated as dead for connectivity).
  std::unordered_set<stk::mesh::EntityId> pending_gids;
  for (auto const& c : pending_dead) pending_gids.insert(bulkData.identifier(c));

  stk::mesh::Selector live_sel = stk::mesh::Selector(metaData.locally_owned_part()) & stk::mesh::Selector(*active_part);
  if (dead_part != nullptr) live_sel &= !stk::mesh::Selector(*dead_part);
  std::vector<stk::mesh::Entity> live_all;
  stk::mesh::get_selected_entities(live_sel, bulkData.buckets(stk::topology::ELEMENT_RANK), live_all);
  std::vector<stk::mesh::Entity> live;
  live.reserve(live_all.size());
  for (auto const& c : live_all) {
    if (pending_gids.count(bulkData.identifier(c)) == 0) live.push_back(c);
  }

  // Shared nodes, used to exchange reachability across ranks each round
  // (under NO_AUTO_AURA cells are never ghosted, so a connected block that
  // straddles a partition boundary is joined only through shared nodes).
  std::vector<stk::mesh::Entity> shared_nodes;
  if (num_procs > 1) {
    stk::mesh::get_selected_entities(
        stk::mesh::Selector(metaData.globally_shared_part()), bulkData.buckets(stk::topology::NODE_RANK), shared_nodes);
  }

  // Flood: a live cell touching any reachable node makes all its nodes
  // reachable. Saturate locally, then union the reachable shared-node GIDs
  // across ranks; repeat until no rank gains a node (global convergence).
  bool changed_global = true;
  while (changed_global) {
    bool local_changed = true;
    while (local_changed) {
      local_changed = false;
      for (auto const& c : live) {
        stk::mesh::Entity const* nodes = bulkData.begin_nodes(c);
        int const                nn    = bulkData.num_nodes(c);
        bool                     touches = false;
        for (int i = 0; i < nn; ++i) {
          if (reachable.count(gid(nodes[i])) > 0) {
            touches = true;
            break;
          }
        }
        if (!touches) continue;
        for (int i = 0; i < nn; ++i) {
          if (reachable.insert(gid(nodes[i])).second) local_changed = true;
        }
      }
    }

    changed_global = false;
    if (num_procs > 1) {
      std::vector<GO> local_shared;
      local_shared.reserve(shared_nodes.size());
      for (auto const& n : shared_nodes) {
        GO const g = gid(n);
        if (reachable.count(g) > 0) local_shared.push_back(g);
      }
      int const        local_count = static_cast<int>(local_shared.size());
      std::vector<int> counts(num_procs);
      Teuchos::gatherAll(*comm, 1, &local_count, num_procs, counts.data());
      std::vector<int> displs(num_procs, 0);
      for (int i = 1; i < num_procs; ++i) displs[i] = displs[i - 1] + counts[i - 1];
      int const       total = displs[num_procs - 1] + counts[num_procs - 1];
      std::vector<GO> all_shared(total);
      MPI_Allgatherv(
          local_shared.data(), local_count, MPI_LONG_LONG,
          all_shared.data(), counts.data(), displs.data(), MPI_LONG_LONG,
          *mpi_comm->getRawMpiComm());
      bool added = false;
      for (GO const g : all_shared) {
        if (reachable.insert(g).second) added = true;
      }
      int       local_added  = added ? 1 : 0;
      int       global_added = 0;
      Teuchos::reduceAll(*comm, Teuchos::REDUCE_MAX, 1, &local_added, &global_added);
      changed_global = (global_added != 0);
    }
  }

  // Any live cell with no reachable node has calved off. Mark it dead (so
  // assembly skips it and the active-element count drops) and return it for
  // the caller to feed into the element-death surgery.
  auto* cell_death_field = metaData.get_field<double>(stk::topology::ELEMENT_RANK, "cell_death");
  auto cellDeathData = (cell_death_field != nullptr)
                           ? cell_death_field->data<stk::mesh::ReadWrite>()
                           : decltype(cell_death_field->data<stk::mesh::ReadWrite>()){};
  for (auto const& c : live) {
    stk::mesh::Entity const* nodes     = bulkData.begin_nodes(c);
    int const                nn        = bulkData.num_nodes(c);
    bool                     connected = false;
    for (int i = 0; i < nn; ++i) {
      if (reachable.count(gid(nodes[i])) > 0) {
        connected = true;
        break;
      }
    }
    if (connected) continue;
    detached.push_back(c);
    if (cell_death_field != nullptr) {
      cellDeathData.entity_values(c)() = 1.0;
    }
  }

  return detached;
}

std::vector<GO>
STKDiscretization::getDeadNodeDOFGids()
{
  std::vector<GO> dead_dof_gids;

  auto* active_part = stkMeshStruct->getActivePart();
  if (active_part == nullptr) return dead_dof_gids;
  // Liveness is keyed off the cell_death STATE, not deadCellsPart membership:
  // a cell that fails mid-solve has cell_death = 1 immediately, but its move
  // into deadCellsPart lags by a step (the ACE observer applies death from a
  // death vector snapshotted before the solve). Keying off the part would miss
  // a freshly calved block for a step -- exactly when its velocity is largest.
  // No cell_death field -> erosion not enabled -> nothing to do.
  auto* cell_death_field = metaData.get_field<double>(stk::topology::ELEMENT_RANK, "cell_death");
  auto cellDeathData = (cell_death_field != nullptr)
                           ? cell_death_field->data<stk::mesh::ReadWrite>()
                           : decltype(cell_death_field->data<stk::mesh::ReadWrite>()){};
  if (cell_death_field == nullptr) return dead_dof_gids;

  // 1. Mark every node touched by a LIVE (cell_death < 0.5) owned active cell.
  std::unordered_set<GO> live_nodes;
  stk::mesh::Selector    active_sel =
      stk::mesh::Selector(metaData.locally_owned_part()) & stk::mesh::Selector(*active_part);
  std::vector<stk::mesh::Entity> active_cells;
  stk::mesh::get_selected_entities(active_sel, bulkData.buckets(stk::topology::ELEMENT_RANK), active_cells);
  for (auto const& c : active_cells) {
    // A null cell_death field means nothing has died, so every cell is live.
    if (cell_death_field != nullptr &&
        cellDeathData.entity_values(c)() >= 0.5) {
      continue;  // dead cell: do not mark its nodes live
    }
    stk::mesh::Entity const* nodes = bulkData.begin_nodes(c);
    int const                nn    = bulkData.num_nodes(c);
    for (int i = 0; i < nn; ++i) live_nodes.insert(gid(nodes[i]));
  }

  // 2. Cross-rank: a shared node kept alive by a live cell on another rank
  // must not be treated as dead here. Union the live shared-node GIDs.
  int const   num_procs = comm->getSize();
  auto const* mpi_comm  = dynamic_cast<Teuchos::MpiComm<int> const*>(comm.get());
  if (num_procs > 1) {
    std::vector<stk::mesh::Entity> shared_nodes;
    stk::mesh::get_selected_entities(
        stk::mesh::Selector(metaData.globally_shared_part()), bulkData.buckets(stk::topology::NODE_RANK), shared_nodes);
    std::vector<GO> local_live_shared;
    local_live_shared.reserve(shared_nodes.size());
    for (auto const& n : shared_nodes) {
      GO const g = gid(n);
      if (live_nodes.count(g) > 0) local_live_shared.push_back(g);
    }
    int const        local_count = static_cast<int>(local_live_shared.size());
    std::vector<int> counts(num_procs);
    Teuchos::gatherAll(*comm, 1, &local_count, num_procs, counts.data());
    std::vector<int> displs(num_procs, 0);
    for (int i = 1; i < num_procs; ++i) displs[i] = displs[i - 1] + counts[i - 1];
    int const       total = displs[num_procs - 1] + counts[num_procs - 1];
    std::vector<GO> all_live_shared(total);
    MPI_Allgatherv(
        local_live_shared.data(), local_count, MPI_LONG_LONG,
        all_live_shared.data(), counts.data(), displs.data(), MPI_LONG_LONG,
        *mpi_comm->getRawMpiComm());
    live_nodes.insert(all_live_shared.begin(), all_live_shared.end());
  }

  // 3. For every owned node not touched by a live cell, emit the GLOBAL DOF
  // ids of all its equations. The caller maps these through the (possibly
  // DBC-reduced) solution vector's own indexer and zeros only the ones that
  // map to a valid local slot -- which sidesteps both DBC elimination (raw
  // node_lid*neq+eq would overrun the reduced vector) and the deck-dependent
  // solution field name (so we never touch STK fields directly here).
  std::vector<stk::mesh::Entity> owned_nodes;
  stk::mesh::get_selected_entities(
      stk::mesh::Selector(metaData.locally_owned_part()), bulkData.buckets(stk::topology::NODE_RANK), owned_nodes);
  for (auto const& n : owned_nodes) {
    GO const g = gid(n);
    if (live_nodes.count(g) > 0) continue;
    for (unsigned int eq = 0; eq < neq; ++eq) dead_dof_gids.push_back(getGlobalDOF(g, eq));
  }
  return dead_dof_gids;
}

}  // namespace Albany
