// Copyright 2023-2026 Lawrence Livermore National Security, LLC and other ClaMS
// Project Developers. See the top-level COPYRIGHT file for details.

#define CLAMS_USE_SALTATLAS

#include "../common.hpp"
#include "bridge_edges.hpp"

struct option_t {
  std::filesystem::path pm_knng_datastore_path;
  std::string           distance_name;
  std::string           bridge_edge_output_file;
  std::filesystem::path component_size_dump_file;
  uint64_t              disjoint_set_edge_batch_size = 0;
  float                 lcc_sample_fraction          = 1.0;
  bool                  skip_small_component_bridges = false;
};

void show_usage(const char *prog_name) {
  std::cout << "Usage: " << prog_name
            << "  -d <pm_knng_datastore_path> -f <distance_name> -b "
               "<bridge_edge_output_file> [options]"
            << std::endl;
  std::cout << "  -d <path>: Path to the distributed PM kNNG datastore."
            << std::endl;
  std::cout << "  -f <string>: Distance function name (e.g., l2, cosine)."
            << std::endl;
  std::cout << "  -b <path>: Path to text file to write the bridge edges."
            << std::endl;
  std::cout << "  -s <float>: (Optional) Sample the largest connected "
               "component to only consider s fraction of points. Requires "
               "0 <= s <= 1 and if no valid is s provided, defaults to "
               "s = 1, no sampling of the LCC. If s = 0, then we sample "
               "a single representative from the LCC."
            << std::endl;
  std::cout << "  -B <int>: (Optional) Batch size (number of edges) "
               "to add the kNNG edges to the disjoint set to get connected "
               "components. After each batch of edges, the disjoint set is "
               "compressed. By default, there is no batching and all edges are "
               "added before compression."
            << std::endl;
  std::cout << "  -c <path>: (Optional) Path to dump sizes of the connected "
               "components."
            << std::endl;
  std::cout << "  -r <path>: (Optional) Skip checking bridge edges between "
               "small components and just connect each small component "
               "representative to the LCC. Instead of finding MFC bridge "
               "edges, this is like randomly connecting the small "
               "components to the LCC."
            << std::endl;
}

bool parse_option(int argc, char *argv[], option_t &opt) {
  int n;
  opt.pm_knng_datastore_path.clear();
  std::string provided_region_option = "";

  while ((n = getopt(argc, argv, "d:f:b:s:B:c:rH")) != -1) {
    switch (n) {
      case 'd':
        opt.pm_knng_datastore_path = std::filesystem::path(optarg);
        break;
      case 'f':
        opt.distance_name = optarg;
        break;
      case 'b':
        opt.bridge_edge_output_file = optarg;
        break;
      case 's':
        opt.lcc_sample_fraction = std::stof(optarg);
        break;
      case 'B':
        opt.disjoint_set_edge_batch_size = std::stoull(optarg);
        break;
      case 'c':
        opt.component_size_dump_file = std::filesystem::path(optarg);
        break;
      case 'r':
        opt.skip_small_component_bridges = true;
        break;

      default:
        return false;
    }
  }

  if (opt.pm_knng_datastore_path.empty()) {
    std::cerr << "Datastore path is required (-d)." << std::endl;
    return false;
  }
  if (!std::filesystem::exists(opt.pm_knng_datastore_path)) {
    std::cerr << "Datastore does not exist: " << opt.pm_knng_datastore_path
              << std::endl;
    return false;
  }
  if (opt.distance_name.empty()) {
    std::cerr << "Distance function is required (-f)." << std::endl;
    return false;
  }
  if (opt.bridge_edge_output_file.empty()) {
    std::cerr << "Warning! Bridge edge output path (-b) not provided. Bridge "
                 "edges found will not be saved."
              << std::endl;
  }
  if ((opt.lcc_sample_fraction < 0) | (opt.lcc_sample_fraction > 1)) {
    std::cerr << "Provided LCC sample fraction " << opt.lcc_sample_fraction
              << " is not between 0 and 1. Defaulting to 1 and not "
                 "sampling the LCC."
              << std::endl;
    opt.lcc_sample_fraction = 1.0;
  }
  // If there's an invalid edge batch size, don't do any edge batching
  if (opt.disjoint_set_edge_batch_size < 0) {
    opt.disjoint_set_edge_batch_size = 0;
  }

  return true;
}

int main(int argc, char **argv) {
  ygm::comm        comm(&argc, &argv);
  static const int comm_size = comm.size();
  static const int comm_rank = comm.rank();

  option_t   opt;
  const bool opt_parse_ret = parse_option(argc, argv, opt);
  if (!opt_parse_ret) {
    if (comm.rank0()) {
      show_usage(argv[0]);
    }
    return EXIT_FAILURE;
  }
  comm.cout0() << "PM datastore path:" << opt.pm_knng_datastore_path
               << std::endl;
  comm.cout0() << "Distance name:" << opt.distance_name << std::endl;

  ygm::utility::timer root_timer;
  ygm::utility::timer step_timer;

  // Read the input kNNG and pointstore data
  step_timer.reset();

  const auto local_paths = cls::dist_pm_knng_t::get_local_datastore_paths(
      opt.pm_knng_datastore_path, comm.get_mpi_comm());
  const int original_comm_size = static_cast<int>(local_paths.size());
  comm.cout0() << "Original comm size of PM datastore: " << original_comm_size
               << std::endl;

  std::vector<metall::manager> local_managers;
  for (std::size_t r = 0; r < local_paths.size(); ++r) {
    if (r % comm_size == comm_rank) {
      if (!metall::manager::consistent(local_paths[r])) {
        comm.cerr() << "Inconsistent local managers at rank " << comm_rank
                    << std::endl;
        MPI_Abort(comm.get_mpi_comm(), EXIT_FAILURE);
      }
      local_managers.emplace_back(metall::open_read_only, local_paths[r]);
      if (!local_managers.back().check_sanity()) {
        comm.cerr() << "Failed to open local manager at rank " << comm_rank
                    << std::endl;
        MPI_Abort(comm.get_mpi_comm(), EXIT_FAILURE);
      }
    }
  }
  comm.barrier();

  int num_local_managers     = local_managers.size();
  int max_num_local_managers = ygm::max(num_local_managers, comm);

  static std::vector<cls::dist_pm_knng<cls::id_t, cls::point_t,
                                       cls::distance_t>::point_store_type *>
      pstores;
  for (auto &local_manager : local_managers) {
    auto *pstore = cls::dist_pm_knng_t::find_point_store(local_manager);
    if (!pstore) {
      comm.cerr() << "Failed to find point store" << std::endl;
      MPI_Abort(comm.get_mpi_comm(), EXIT_FAILURE);
    }
    pstores.push_back(pstore);
  }
  comm.barrier();
  comm.cout0() << "Opened PM datastores" << std::endl;

  // Get connected components
  cls::id_t num_components = 0;  // Number of CCs
  std::vector<uint64_t>
      component_sizes;  // Total size of each CC (on all ranks)
  std::vector<std::vector<cls::id_t>>
                         local_component_members;  // Local CC members
  std::vector<cls::id_t> local_lcc_members;  // Local point ids for each CC
  uint64_t               lcc_size = 0;       // Largest connected component size
  {
    ygm::utility::timer cc_timer;

    ygm::container::disjoint_set<cls::id_t> disjoint_set(comm);

    // Make sure all kNNGs can be read
    int k = 0;  // number of neighbors in kNNG
    std::vector<cls::dist_pm_knng<cls::id_t, cls::point_t,
                                  cls::distance_t>::knng_type *>
              knngs{};
    cls::id_t _max_local_knng_size = 0;
    if (local_managers.size() > 0) {
      for (auto &local_manager : local_managers) {
        auto *knng = cls::dist_pm_knng_t::find_knng(local_manager);
        if (!knng) {
          comm.cerr() << "Failed to find kNNG" << std::endl;
          MPI_Abort(comm.get_mpi_comm(), EXIT_FAILURE);
        }

        if (knng->size() > _max_local_knng_size) {
          _max_local_knng_size = knng->size();
          auto it              = knng->begin();
          k                    = (it->second).size();
        }
        knngs.push_back(knng);
      }
    }
    comm.barrier();

    int       num_neighbors       = ygm::max(k, comm);
    cls::id_t max_local_knng_size = ygm::max(_max_local_knng_size, comm);
    comm.cout0() << "Number of neighbors in kNNG: k = " << num_neighbors
                 << std::endl;
    comm.cout0() << "Max number of local kNNG nodes: " << max_local_knng_size
                 << std::endl;

    // If not doing batching, add all edges to the disjoint set
    if (opt.disjoint_set_edge_batch_size == 0) {
      if (knngs.size() > 0) {
        for (auto knng : knngs) {
          for (const auto &[source, neighbors] : *knng) {
            for (const auto &neighbor : neighbors) {
              disjoint_set.async_union(source, neighbor.id);
            }
          }
        }
      }
      comm.barrier();
      disjoint_set.all_compress();
    }
    // Otherwise add edges in batches
    else {
      // Round up
      uint64_t batch_size_nodes =
          opt.disjoint_set_edge_batch_size / num_neighbors +
          (opt.disjoint_set_edge_batch_size % num_neighbors != 0);

      uint64_t denominator = std::min(comm.size(), original_comm_size);
      uint64_t max_local_nodes_to_process =
          batch_size_nodes / denominator +
          (batch_size_nodes % denominator != 0);
      uint64_t max_num_batches =
          max_local_knng_size / max_local_nodes_to_process +
          (max_local_knng_size % max_local_nodes_to_process != 0);

      comm.cout0() << "Adding kNNG edges to disjoint set in batches"
                   << std::endl;
      comm.cout0() << "  Max number of kNNG nodes to add in a batch: "
                   << max_local_nodes_to_process << std::endl;

      // Process all local kNNGs and add their edges to the disjoint set in
      // batches
      int batch_no = 0;
      for (; batch_no < max_num_batches; ++batch_no) {
        uint64_t min_idx    = max_local_nodes_to_process * batch_no;
        uint64_t max_idx    = max_local_nodes_to_process * (batch_no + 1);
        int      in_process = 0;

        if (knngs.size() > 0) {
          for (auto knng : knngs) {
            if (knng->size() > min_idx) {
              in_process = 1;
              auto it    = std::next(knng->begin(), min_idx);
              for (uint64_t idx = min_idx; idx < max_idx && it != knng->end();
                   ++idx, ++it) {
                for (const auto &neighbor : it->second) {
                  disjoint_set.async_union(it->first, neighbor.id);
                }
              }
            }
          }
        }
        comm.barrier();

        int num_still_in_process = ygm::sum(in_process, comm);
        if (num_still_in_process == 0) {
          break;
        }

        disjoint_set.all_compress();

        // comm.cout0() << "Done with batch " << batch_no
        //              << ": number still in process = " <<
        //              num_still_in_process
        //              << " - Time elapsed (s): " << cc_timer.elapsed()
        //              << std::endl;
      }
      comm.cout0() << "  Number of batches to fill the disjoint set: "
                   << batch_no << std::endl;
    }
    comm.barrier();
    comm.cout0() << "  Time to read edges and compress disjoint set (s): "
                 << cc_timer.elapsed() << std::endl;

    // Get connected components
    get_connected_components(disjoint_set, component_sizes,
                             local_component_members, local_lcc_members);
    num_components = component_sizes.size();
    lcc_size       = ygm::sum(local_lcc_members.size(), comm);
    disjoint_set.clear();

    // Write component sizes to file
    if (!opt.component_size_dump_file.empty()) {
      step_timer.reset();

      // Print component sizes
      if (comm.rank() == 0) {
        std::cout << "  Write component sizes to "
                  << opt.component_size_dump_file << std::endl;
        std::filesystem::path parent_dir =
            opt.component_size_dump_file.parent_path();
        std::filesystem::create_directories(parent_dir);
        std::ofstream ofs(opt.component_size_dump_file);
        if (!ofs.is_open()) {
          comm.cerr0() << "Cannot open file: " << opt.component_size_dump_file
                       << std::endl;
        } else {
          for (const auto &size : component_sizes) {
            ofs << size << "\n";
          }
          ofs.flush();
          ofs.close();
        }
      }

      comm.barrier();
      comm.cout0() << "  Writing CC sizes to file took (s): "
                   << step_timer.elapsed() << std::endl;
    }

    comm.cout0() << "CC took (s): " << cc_timer.elapsed() << std::endl;
    comm.cout0() << "#of CCs: " << num_components << std::endl;
  }

  /* Generate bridge edges */

  // YGM map of (component id i, component id j) -> best bridge edge (point
  // id, point id, distance)
  // Default value for initialization has max distance
  ygm::container::map<std::pair<cls::id_t, cls::id_t>, edge_t> bridge_edge_map(
      comm, std::make_tuple(0, 0, std::numeric_limits<cls::distance_t>::max()));
  {
    comm.cout0() << "Finding bridge edges" << std::endl;
    ygm::utility::timer connect_timer;

    // Sample from the LCC if needed
    if ((0 <= opt.lcc_sample_fraction) & (opt.lcc_sample_fraction < 1.0) &
        (lcc_size > comm.size())) {
      step_timer.reset();
      comm.cout0() << "Sampling from the LCC. Sample fraction: "
                   << opt.lcc_sample_fraction << std::endl;

      uint64_t num_samples =
          static_cast<uint64_t>(std::ceil(opt.lcc_sample_fraction * lcc_size));
      if (num_samples <= 0) {
        num_samples = 1;
      }
      comm.cout0() << "Number of samples: " << num_samples << std::endl;

      sample_largest_connected_component(comm, local_lcc_members, num_samples);

      comm.cout0() << "Time to sample LCC (s): " << step_timer.elapsed()
                   << std::endl;
    }

    // Get the points in the (possibly sampled) LCC from pstore
    step_timer.reset();
    std::vector<std::pair<cls::id_t, cls::point_t>> lcc_points =
        get_lcc_point_data(comm, pstores, local_lcc_members,
                           original_comm_size);
    comm.cout0() << "Got the LCC points from pointstore. Time (s): "
                 << step_timer.elapsed() << std::endl;  // debug

    // Rebalance the LCC points
    step_timer.reset();
    rebalance_lcc_points(comm, lcc_points);
    comm.cout0() << "Rebalanced LCC point vectors. Time (s): "
                 << step_timer.elapsed() << std::endl;  // debug

    // Randomly choose a single rep from each component that's not the LCC
    // Do this instead of using the disjoint set reps so that it's actually
    // random and go get the actual point data from pstore
    step_timer.reset();
    std::vector<std::pair<cls::id_t, cls::point_t>> reps =
        get_small_component_random_reps(comm, pstores, local_component_members,
                                        component_sizes, original_comm_size);
    comm.cout0() << "Got random rep for each component. Time (s): "
                 << step_timer.elapsed() << std::endl;  // debug

    auto dist_function =
        saltatlas::distance::distance_function<cls::point_t, cls::distance_t>(
            opt.distance_name);

    // Get the best bridge edge from each small component rep to the
    // (sampled) LCC
    step_timer.reset();
    cls::id_t lcc_component_id =
        num_components - 1;  // Give the LLC the last component id
    bridge_edges_lcc_to_small(bridge_edge_map, reps, lcc_points, dist_function,
                              lcc_component_id);
    comm.cout0() << "Done getting bridge edges between small components and "
                    "LCC. Time (s): "
                 << step_timer.elapsed() << std::endl;  // debug

    if (!opt.skip_small_component_bridges) {
      step_timer.reset();
      bridge_edges_small_to_small(bridge_edge_map, reps, dist_function);
      comm.cout0() << "Done getting bridge edges between all small "
                      "components. Time (s): "
                   << step_timer.elapsed() << std::endl;  // debug
    }

    comm.cout0() << "Number of bridge edges: " << bridge_edge_map.size()
                 << std::endl;
    comm.cout0() << "Finding bridge edges took (s): " << connect_timer.elapsed()
                 << std::endl;
  }

  // Write outputs
  if (!opt.bridge_edge_output_file.empty()) {
    step_timer.reset();
    const size_t num_edges = bridge_edge_map.size();

    // Extract bridge edges on this rank
    std::vector<edge_t> local_edges;
    local_edges.reserve(bridge_edge_map.local_size());
    for (const auto &[component_pair, bridge_edge] : bridge_edge_map) {
      local_edges.push_back(bridge_edge);
    }
    comm.barrier();

    std::ofstream ofs;
    if (comm.rank0()) {
      ofs.open(opt.bridge_edge_output_file);
      if (!ofs.is_open()) {
        std::cerr << "Failed to open bridge edge output file: "
                  << opt.bridge_edge_output_file << std::endl;
        MPI_Abort(comm.get_mpi_comm(), EXIT_FAILURE);
      }

      // Write own edges
      for (const auto &e : local_edges) {
        ofs << std::get<0>(e) << "\t" << std::get<1>(e) << "\t"
            << std::get<2>(e) << "\n";
      }

      // Write edges for all other ranks
      for (int i = 1; i < comm.size(); ++i) {
        std::vector<edge_t> remote_edges =
            comm.mpi_recv<std::vector<edge_t>>(i, 0, comm.get_mpi_comm());
        for (auto &e : remote_edges) {
          ofs << std::get<0>(e) << "\t" << std::get<1>(e) << "\t"
              << std::get<2>(e) << "\n";
        }
      }

    } else {
      comm.mpi_send(local_edges, 0, 0, comm.get_mpi_comm());
    }
    comm.barrier();
    ofs.close();

    comm.cout0() << "Wrote bridge edges to : " << opt.bridge_edge_output_file
                 << std::endl;
    comm.cout0() << "Time to write output (s): " << step_timer.elapsed()
                 << std::endl;
  }

  comm.cout0() << "Entire algorithm took (s): " << root_timer.elapsed()
               << std::endl;

  return EXIT_SUCCESS;
}
