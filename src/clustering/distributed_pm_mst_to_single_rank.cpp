// Copyright 2023-2026 Lawrence Livermore National Security, LLC and other ClaMS
// Project Developers. See the top-level COPYRIGHT file for details.

#define METALL_DISABLE_CONCURRENCY

#include <unistd.h>
#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <utility>
#include <vector>

#include <metall/metall.hpp>
#include <metall/utility/metall_mpi_adaptor.hpp>
#include <metall/utility/metall_mpi_datastore.hpp>
#include <ygm/utility/timer.hpp>

#include "../common.hpp"
#include "distributed_clustering/read_write.hpp"

using namespace clams;

using edge_t = std::tuple<id_t, id_t, distance_t>;

void parse_option(int argc, char *argv[], std::filesystem::path &pm_mst_path,
                  std::filesystem::path &output_path) {
  int opt_char;
  while ((opt_char = getopt(argc, argv, "i:o:h")) != -1) {
    switch (opt_char) {
      case 'i':
        pm_mst_path = std::filesystem::path(optarg);
        break;
      case 'o':
        output_path = std::filesystem::path(optarg);
        break;
      case 'h':
        std::cout << "Usage: " << argv[0]
                  << " -i <pm_mst_path> -o <output_path>" << std::endl;
        std::exit(0);
      default:
        std::cerr << "Unknown option: " << static_cast<char>(opt_char)
                  << std::endl;
        std::exit(1);
    }
  }

  if (pm_mst_path.empty()) {
    std::cerr << "No input Metall MST path is specified (-i)." << std::endl;
    std::exit(1);
  }

  if (output_path.empty()) {
    std::cerr << "No output path is specified (-o)." << std::endl;
    std::exit(1);
  }
}

int main(int argc, char *argv[]) {
  ygm::comm comm(&argc, &argv);
  MPI_Comm  mpi_comm = comm.get_mpi_comm();

  ygm::utility::timer timer;

  std::filesystem::path input_path;
  std::filesystem::path output_path;
  parse_option(argc, argv, input_path, output_path);

  // Iterate over local datastore paths and read MST from each local manager
  const auto local_paths =
      clams::clustering::get_local_datastore_paths(input_path, mpi_comm);
  comm.cout0() << "Reading distributed PM MST at: " << input_path << std::endl;
  comm.cout0() << "Number of local paths: " << local_paths.size() << std::endl;

  // Read the distributed PM MST
  std::vector<edge_t> local_mst_edges;

  for (std::size_t r = 0; r < local_paths.size(); ++r) {
    if (r % comm.size() == comm.rank()) {
      if (!metall::manager::consistent(local_paths[r])) {
        comm.cerr() << "Inconsistent local managers at rank " << comm.rank()
                    << std::endl;
        MPI_Abort(mpi_comm, EXIT_FAILURE);
      }
      metall::manager local_manager(metall::open_read_only, local_paths[r]);
      if (!local_manager.check_sanity()) {
        comm.cerr() << "Failed to open local manager at rank " << comm.rank()
                    << std::endl;
        MPI_Abort(mpi_comm, EXIT_FAILURE);
      }
      auto *input_mst_edges =
          local_manager
              .find<clams::weighted_edge_list_t>(metall::unique_instance)
              .first;

      if (!input_mst_edges) {
        comm.cerr() << "Failed to find MST edges" << std::endl;
        MPI_Abort(mpi_comm, EXIT_FAILURE);
      }

      local_mst_edges.reserve(local_mst_edges.size() +
                              (*input_mst_edges).size());
      for (auto edge : *input_mst_edges) {
        local_mst_edges.emplace_back(
            std::make_tuple(edge.ids[0], edge.ids[1], edge.distance));
      }
    }
  }
  comm.barrier();
  std::size_t num_edges = ygm::sum(local_mst_edges.size(), comm);

  comm.cout0() << "Done opening local paths. Time elapsed (s): "
               << timer.elapsed() << std::endl;

  comm.cout0() << "Total number of edges: " << num_edges << std::endl;

  //  Write the single-rank PM from rank 0
  if (comm.rank() == 0) {
    metall::manager manager(metall::create_only, output_path);
    auto           *amst_edges = manager.construct<weighted_edge_list_t>(
        metall::unique_instance)(manager.get_allocator());
    amst_edges->reserve(num_edges);

    std::cout << "Opened output PM: " << output_path << std::endl;
    std::cout << std::flush;

    // Write own edges
    for (const auto &e : local_mst_edges) {
      amst_edges->emplace_back(std::get<0>(e), std::get<1>(e), std::get<2>(e));
    }

    // Write edges for all other ranks
    for (int r = 1; r < comm.size(); ++r) {
      std::vector<edge_t> remote_edges =
          comm.mpi_recv<std::vector<edge_t>>(r, 0, mpi_comm);

      for (auto &e : remote_edges) {
        amst_edges->emplace_back(std::get<0>(e), std::get<1>(e),
                                 std::get<2>(e));
      }
    }

  } else {
    comm.mpi_send(local_mst_edges, 0, 0, mpi_comm);
  }
  comm.barrier();

  comm.cout0() << "Wrote single-rank PM MST" << std::endl;
  comm.cout0() << "Time elapsed (s): " << timer.elapsed() << std::endl;

  return 0;
}