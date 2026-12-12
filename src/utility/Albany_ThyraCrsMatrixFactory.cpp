#include "Albany_ThyraCrsMatrixFactory.hpp"

#include <algorithm>

#include "Albany_Macros.hpp"
#include "Albany_TpetraTypes.hpp"
#include "Albany_Utils.hpp"
#include "Teuchos_CommHelpers.hpp"

namespace Albany {

// The implementation of the graph
struct ThyraCrsMatrixFactory::Impl
{
  Impl() = default;

  Teuchos::RCP<Tpetra_CrsGraph> t_graph;
};

ThyraCrsMatrixFactory::ThyraCrsMatrixFactory(
    Teuchos::RCP<Thyra_VectorSpace const> const domain_vs,
    Teuchos::RCP<Thyra_VectorSpace const> const range_vs,
    int const /*nonzeros_per_row*/)
    : m_graph(new Impl()), m_domain_vs(domain_vs), m_range_vs(range_vs), m_filled(false)
{
  t_range = getTpetraMap(range_vs);
  t_local_graph.resize(t_range->getLocalNumElements());
}

ThyraCrsMatrixFactory::ThyraCrsMatrixFactory(
    Teuchos::RCP<Thyra_VectorSpace const> const     domain_vs,
    Teuchos::RCP<Thyra_VectorSpace const> const     range_vs,
    const Teuchos::RCP<const ThyraCrsMatrixFactory> overlap_src)
    : m_domain_vs(domain_vs), m_range_vs(range_vs)
{
  ALBANY_PANIC(
      !overlap_src->is_filled(),
      "Error! Can only build a graph from an overlapped source if source has "
      "been filled already.\n");
  m_graph = Teuchos::rcp(new Impl());

  auto t_range         = getTpetraMap(range_vs);
  auto t_overlap_range = getTpetraMap(overlap_src->m_range_vs);
  auto t_overlap_graph = overlap_src->m_graph->t_graph;

  // Creating an empty graph. The graph will be automatically resized when
  // exported.
  m_graph->t_graph = createCrsGraph(t_range);

  Tpetra_Export exporter(t_overlap_range, t_range);
  m_graph->t_graph->doExport(*t_overlap_graph, exporter, Tpetra::INSERT);

  auto t_domain = getTpetraMap(domain_vs);
  m_graph->t_graph->fillComplete(t_domain, t_range);
  m_filled = true;
}

void
ThyraCrsMatrixFactory::insertGlobalIndices(const GO row, const Teuchos::ArrayView<const GO>& indices)
{
  // Indices are inserted in a temporary local graph.
  // The actual graph is created and filled when fillComplete is called
  // Despite being both 64 bits, GO and Tpetra_GO *may* be different *types*.
  int lrow = t_range->getLocalElement(static_cast<Tpetra_GO>(row));

  // ignore indices that are not owned by the this processor
  if (lrow < 0) return;

  auto& row_indices = t_local_graph[lrow];
  for (int i = 0; i < indices.size(); ++i) {
    row_indices.emplace(static_cast<Tpetra_GO>(indices[i]));
  }
}

void
ThyraCrsMatrixFactory::fillComplete()
{
  // We created the CrsGraph,
  // insert indices from the temporary local graph,
  // and call fill complete.
  Teuchos::ArrayRCP<size_t> nonzeros_per_row_array(t_range->getLocalNumElements());

  for (int lrow = 0; lrow < nonzeros_per_row_array.size(); ++lrow) {
    nonzeros_per_row_array[lrow] = t_local_graph[lrow].size();
  }

  m_graph->t_graph = Teuchos::rcp(new Tpetra_CrsGraph(t_range, nonzeros_per_row_array()));

  for (int lrow = 0; lrow < nonzeros_per_row_array.size(); ++lrow) {
    auto& row_indices = t_local_graph[lrow];
    if (row_indices.size() > 0) {
      Teuchos::Array<Tpetra_GO> t_indices(row_indices.size());
      int                       i = 0;
      for (const auto& index : row_indices) t_indices[i++] = index;
      auto row = t_range->getGlobalElement(lrow);

      m_graph->t_graph->insertGlobalIndices(row, t_indices);
    }
  }

  t_local_graph.clear();
  auto t_domain = getTpetraMap(m_domain_vs);
  m_graph->t_graph->fillComplete(t_domain, t_range);
  t_range.reset();

  m_filled = true;
}

Teuchos::RCP<Thyra_LinearOp>
ThyraCrsMatrixFactory::createOp() const
{
  ALBANY_PANIC(!m_filled, "Error! Cannot create a linear operator if the graph is not filled.\n");

  Teuchos::RCP<Thyra_LinearOp>   op;
  Teuchos::RCP<Tpetra_CrsMatrix> mat  = Teuchos::rcp(new Tpetra_CrsMatrix(m_graph->t_graph));
  auto const                     zero = Teuchos::ScalarTraits<ST>::zero();
  mat->resumeFill();
  mat->setAllToScalar(zero);
  mat->fillComplete();
  op = createThyraLinearOp(Teuchos::rcp_implicit_cast<Tpetra_Operator>(mat));
  return op;
}

Teuchos::RCP<const Tpetra_CrsGraph>
ThyraCrsMatrixFactory::getTpetraGraph() const
{
  ALBANY_PANIC(!m_filled, "Error! Cannot get graph if not filled.\n");
  return m_graph->t_graph;
}

void
ThyraCrsMatrixFactory::sortColumnsByGlobalId()
{
  ALBANY_PANIC(!m_filled, "Error! Cannot reorder the columns of a graph that is not filled.\n");
  auto& graph   = m_graph->t_graph;
  auto  col_map = graph->getColMap();
  auto  gids    = col_map->getLocalElementList();

  Teuchos::Array<Tpetra_GO> sorted(gids.begin(), gids.end());
  std::sort(sorted.begin(), sorted.end());
  // Skip the rebuild only if the columns are already sorted on every rank:
  // building the new Map and graph are collective operations.
  int const local_sorted  = std::equal(sorted.begin(), sorted.end(), gids.begin()) ? 1 : 0;
  int       global_sorted = 0;
  Teuchos::reduceAll<int, int>(*col_map->getComm(), Teuchos::REDUCE_MIN, 1, &local_sorted, &global_sorted);
  if (global_sorted == 1) return;

  // Build a new graph on the sorted column Map and copy the rows into it.
  // (Reindexing the filled graph in place with reindexColumns does not update
  // the packed indices that matrices built on the graph use.)
  auto const invalid     = Teuchos::OrdinalTraits<Tpetra::global_size_t>::invalid();
  auto       new_col_map = Teuchos::rcp(new Tpetra_Map(invalid, sorted(), col_map->getIndexBase(), col_map->getComm()));
  auto       row_map     = graph->getRowMap();
  auto       new_graph   = Teuchos::rcp(new Tpetra_CrsGraph(row_map, new_col_map, graph->getLocalMaxNumRowEntries()));
  Teuchos::Array<Tpetra_GO> row_gids;
  for (Tpetra_LO lrow = 0; lrow < static_cast<Tpetra_LO>(row_map->getLocalNumElements()); ++lrow) {
    typename Tpetra_CrsGraph::local_inds_host_view_type lcols;
    graph->getLocalRowView(lrow, lcols);
    row_gids.resize(lcols.extent(0));
    for (std::size_t j = 0; j < lcols.extent(0); ++j) row_gids[j] = col_map->getGlobalElement(lcols(j));
    new_graph->insertGlobalIndices(row_map->getGlobalElement(lrow), row_gids());
  }
  new_graph->fillComplete(graph->getDomainMap(), graph->getRangeMap());
  graph = new_graph;
}

}  // namespace Albany
