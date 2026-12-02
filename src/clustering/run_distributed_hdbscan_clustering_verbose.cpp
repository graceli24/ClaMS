#define METALL_DISABLE_CONCURRENCY
#define METALL_DISABLE_OBJECT_CACHE

#include <unistd.h>
#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include <spdlog/spdlog.h>
#include <spdlog/stopwatch.h>
#include <boost/unordered/unordered_flat_map.hpp>
#include <cereal/types/array.hpp>

#include <ygm/comm.hpp>
#include <ygm/container/array.hpp>
#include <ygm/container/disjoint_set.hpp>
#include <ygm/container/map.hpp>
#include <ygm/container/set.hpp>
#include <ygm/io/line_parser.hpp>
#include <ygm/io/multi_output.hpp>
#include <ygm/utility/timer.hpp>

#include "../common.hpp"
#include "distributed_clustering/build_hierarchy.hpp"
#include "distributed_clustering/distributed_clustering_types.hpp"
#include "distributed_clustering/hdbscan_clustering.hpp"
#include "distributed_clustering/mst_contraction.hpp"
#include "distributed_clustering/read_write.hpp"

using namespace clams::clustering;

uint32_t HDBSCAN_LOCAL_COPY_NUM_SUPERNODES_THRESHOLD = 25000;

struct option {
  std::filesystem::path mst_edges_path;
  uint32_t              min_cluster_size{2};
  std::filesystem::path cluster_ids_out_path;
  std::filesystem::path cluster_data_out_path;
  std::filesystem::path auxiliary_info_path;
  bool                  verbose{true};
  bool                  metall_mst{false};
  bool                  write_metall_output{false};
  bool                  write_single_file_output{false};
  bool                  read_mst_with_edge_ids{false};
  bool                  print_everything_for_debug{false};
};

void show_usage(ygm::comm &comm, const char *program_name) {
  if (comm.rank() == 0) {
    std::cout
        << "Usage: " << program_name
        << " -i <input_mst_path> -m <min_cluster_size> -o "
           "<output_cluster_label_path> [options]"
        << std::endl
        << "Required arguments:" << std::endl
        << "  -i <path> Path to a file or a directory that contains the "
           "input MST."
        << std::endl
        << "  -m <int>  Min cluster size parameter in HDBSCAN." << std::endl
        << "  -o <path> Path to clustering output directory or file. By "
           "default, one text file with lines of the form <point id><cluster "
           "id> will be written per rank. The filenames will be of the form "
           "rank.txt. Use the -s flag to write a Metall datastore instead."
        << std::endl
        << "  -x <path> Path to dump other output files." << std::endl
        << "Optional arguments:" << std::endl
        << "  -M If specified, input MST is Metall datastore." << std::endl
        << "  -e If specified, read MST file with edge ids included. This "
           "option only works for text file MST input, not Metall input."
        << std::endl
        << "  -d If specified, write cluster labels to a Metall datastore."
        << std::endl
        << "  -s If specified, gather cluster labels to a single rank and then "
           "write to file (either text or Metall datastore if -d) located "
           "at the provided -o path."
        << std::endl
        << "  -c <path> Path to detailed clustering data output directory. One "
           "csv file will be written per rank."
        << std::endl
        << "  -v Verbose printout." << std::endl
        << "  -p Print everything to terminal for debugging." << std::endl
        << "  -h Show help." << std::endl
        << std::endl;
  }
}

// parse option using getopt
std::pair<bool, std::vector<int>> parse_option(int argc, char *argv[],
                                               option &opt) {
  bool             show_help = false;
  std::vector<int> unknown_opts;
  int              opt_char;
  while ((opt_char = getopt(argc, argv, "i:o:m:c:x:pMsdevh")) != -1) {
    switch (opt_char) {
      case 'i':
        opt.mst_edges_path = std::filesystem::path(optarg);
        break;
      case 'o':
        opt.cluster_ids_out_path = std::filesystem::path(optarg);
        break;
      case 'm':
        opt.min_cluster_size = std::atoi(optarg);
        break;
      case 'c':
        opt.cluster_data_out_path = std::filesystem::path(optarg);
        break;
      case 'x':
        opt.auxiliary_info_path = std::filesystem::path(optarg);
        break;
      case 'M':
        opt.metall_mst = true;
        break;
      case 'e':
        opt.read_mst_with_edge_ids = true;
        break;
      case 'd':
        opt.write_metall_output = true;
        break;
      case 's':
        opt.write_single_file_output = true;
        break;
      case 'v':
        opt.verbose = true;
        break;
      case 'p':
        opt.print_everything_for_debug = true;
        break;
      case 'h':
        show_help = true;
        std::exit(EXIT_SUCCESS);
      default:
        unknown_opts.push_back(opt_char);
        show_help = true;
    }
  }

  // Metall MST currently doesn't support already assigned edge ids
  if (opt.metall_mst) {
    opt.read_mst_with_edge_ids = false;
  }

  return std::make_pair(show_help, unknown_opts);
}

/**
 * @brief Writes YGM map contents to a single file on rank 0
 *
 * @param ygm_map YGM map of point id -> cluster label.
 * @param output_path File to write cluster data to.
 */
template <typename key_type, typename value_type>
void write_map_to_single_txt_file(
    ygm::container::map<key_type, value_type> &ygm_map,
    std::filesystem::path                      output_path) {
  ygm::comm &comm     = ygm_map.comm();
  auto       mpi_comm = comm.get_mpi_comm();

  // Get local point ids and cluster labels
  std::vector<key_type>   local_keys;
  std::vector<value_type> local_values;
  local_keys.reserve(ygm_map.local_size());
  local_values.reserve(ygm_map.local_size());

  for (const auto &[key, value] : ygm_map) {
    local_keys.push_back(key);
    local_values.push_back(value);
  }
  comm.barrier();

  std::ofstream ofs;

  if (comm.rank() == 0) {
    std::filesystem::path parent_dir = output_path.parent_path();
    std::filesystem::create_directories(parent_dir);
    ofs.open(output_path);
    if (!ofs.is_open()) {
      std::cout << "Error! Unable to open output file: " << output_path.string()
                << std::endl;
    } else {
      // Output our own keys/values
      for (size_t i = 0; i < local_keys.size(); ++i) {
        ofs << local_keys.at(i) << "\t" << local_values.at(i) << "\n";
      }
    }

    // Write edges for all other ranks
    for (int r = 1; r < comm.size(); ++r) {
      std::vector<key_type> remote_keys =
          comm.mpi_recv<std::vector<key_type>>(r, 0, mpi_comm);
      std::vector<value_type> remote_values =
          comm.mpi_recv<std::vector<value_type>>(r, 1, mpi_comm);
      if (ofs.is_open()) {
        for (size_t i = 0; i < remote_keys.size(); ++i) {
          ofs << remote_keys.at(i) << "\t" << remote_values.at(i) << "\n";
        }
      }
    }
    ofs.flush();
    ofs.close();
  } else {
    comm.mpi_send(local_keys, 0, 0, mpi_comm);
    comm.mpi_send(local_values, 0, 1, mpi_comm);
  }
  comm.barrier();
}

/**
 * @brief Start at the root chain and traverse down the cluster hierarchy to
 * calculate dendrogram height and cluster hierarchy height
 *
 * @param root_chain_cluster_map YGM map of root chain cluster edge id -> root
 * chain cluster info.
 * @param chain_map YGM map of chain name -> (cluster map, chain info).
 * @param leaf_cluster_map YGM map of leaf cluster name -> leaf cluster info.
 * @param root_chain_second_child Information on the second child for the bottom
 * root chain cluster.
 * @param root_chain_min_edge_id Id of the edge at the bottom of the root chain.
 * We start our traversal from here, assuming that the max height uses traversal
 * of the entire root chain
 * @param num_root_chain_edges Number of edges in the root chain. Used to
 * calculate dendrogram height.
 * @param num_root_chain_alpha_edges Number of alpha edges in the root chain.
 * Used to calculate cluster hierarchy height.
 *
 * @returns Pair (dendrogram height, cluster hierarchy height) where heights are
 * for the trees below the root chain.
 */
std::tuple<uint32_t, uint32_t, uint32_t, uint32_t>
traverse_down_to_get_heights_below_root_chain(
    ygm::container::map<id_t, root_chain_cluster_info> &root_chain_cluster_map,
    ygm::container::map<supernode_t,
                        std::pair<std::map<id_t, full_cluster_info>,
                                  full_chain_info>>    &chain_map,
    ygm::container::map<supernode_t, full_leaf_cluster_info> &leaf_cluster_map,
    extra_child_cluster_info root_chain_second_child,
    const id_t               root_chain_min_edge_id) {
  ygm::comm &comm                 = root_chain_cluster_map.comm();
  auto       chain_map_ptr        = chain_map.get_ygm_ptr();
  auto       leaf_cluster_map_ptr = leaf_cluster_map.get_ygm_ptr();

  // Collect the locally seen heights and number of things below the root chain
  // cluster_hierarchy_height considers all clusters regardless of if valid
  static uint32_t local_cluster_hierarchy_height;
  local_cluster_hierarchy_height = 0;
  static uint32_t local_dendrogram_height;
  local_dendrogram_height = 0;

  static uint32_t local_num_clusters;
  local_num_clusters = 0;
  static uint32_t local_num_edges;
  local_num_edges = 0;

  comm.barrier();

  // Walk down the cluster hierarchy and calculate height of each branch
  struct get_height_functor {
    void operator()(
        ygm::ygm_ptr<ygm::container::map<
            supernode_t,
            std::pair<std::map<id_t, full_cluster_info>, full_chain_info>>>
                           chain_map_ptr,
        const supernode_t &chain_name,
        std::pair<std::map<id_t, full_cluster_info>, full_chain_info> &chain,
        ygm::ygm_ptr<ygm::container::map<supernode_t, full_leaf_cluster_info>>
                 leaf_cluster_map_ptr,
        uint32_t _current_dendrogram_height,
        uint32_t _current_cluster_hierarchy_height) {
      uint32_t current_cluster_hierarchy_height =
          _current_cluster_hierarchy_height;
      uint32_t current_dendrogram_height = _current_dendrogram_height;

      // std::cout << "Visiting chain " << chain_name << std::endl;  // debug

      // Lambda to visit a leaf cluster and update the dendrogram height
      // from there
      auto visit_leaf_cluster = [](const supernode_t            &cluster_name,
                                   const full_leaf_cluster_info &cluster_info,
                                   uint32_t _current_dendrogram_height) {
        uint32_t current_dendrogram_height =
            _current_dendrogram_height + cluster_info.edges.size();
        if (current_dendrogram_height > local_dendrogram_height) {
          local_dendrogram_height = current_dendrogram_height;
        }
        local_num_edges = local_num_edges + cluster_info.edges.size();
      };

      // Traverse down the chain (traverse the cluster map in reverse)
      for (auto it = chain.first.rbegin(); it != chain.first.rend(); ++it) {
        // Update the dendrogram and cluster hierarchy heights
        current_dendrogram_height =
            current_dendrogram_height + (it->second).edges.size();
        local_num_edges = local_num_edges + (it->second).edges.size();

        ++current_cluster_hierarchy_height;
        ++local_num_clusters;

        supernode_t child = (it->second).child;

        // If the non-chain child is a leaf cluster, visit it and update the
        // height from there
        if (child.second == 1) {
          // We can update the cluster hierarchy height directly knowning
          // there's one more cluster below
          ++local_num_clusters;
          if (current_cluster_hierarchy_height + 1 >
              local_cluster_hierarchy_height) {
            local_cluster_hierarchy_height =
                current_cluster_hierarchy_height + 1;
          }

          // Visit the leaf cluster to update the dendrogram height
          leaf_cluster_map_ptr->async_visit(child, visit_leaf_cluster,
                                            current_dendrogram_height);
        }
        // Otherwise visit the child chain and continue traversal
        else {
          chain_map_ptr->async_visit(
              child, get_height_functor(), leaf_cluster_map_ptr,
              current_cluster_hierarchy_height, current_dendrogram_height);
        }

        // If we're at the bottom of the chain, visit the second chain
        // child also
        auto it_next = std::next(it);
        if (it_next == chain.first.rend()) {
          supernode_t child = chain.second.children[1];
          if (child.second == 1) {
            // We can update the cluster hierarchy height directly knowning
            // there's one more cluster below
            if (current_cluster_hierarchy_height + 1 >
                local_cluster_hierarchy_height) {
              local_cluster_hierarchy_height =
                  current_cluster_hierarchy_height + 1;
            }

            // Visit the leaf cluster to update the dendrogram height
            leaf_cluster_map_ptr->async_visit(child, visit_leaf_cluster,
                                              current_dendrogram_height);
          }
          // Otherwise visit the child chain and continue traversal
          else {
            chain_map_ptr->async_visit(
                child, get_height_functor(), leaf_cluster_map_ptr,
                current_cluster_hierarchy_height, current_dendrogram_height);
          }
        }
      }

      // std::cout << "Done visiting chain " << chain_name << std::endl;  //
      // debug
    }
  };

  // Get the heights below the root chain
  uint32_t current_cluster_hierarchy_height = 0;
  uint32_t current_dendrogram_height        = 0;

  // Lambda to visit a leaf cluster and update the dendrogram height from
  // there
  static auto visit_leaf_cluster =
      [](const supernode_t            &cluster_name,
         const full_leaf_cluster_info &cluster_info,
         uint32_t                      _current_dendrogram_height) {
        uint32_t current_dendrogram_height =
            _current_dendrogram_height + cluster_info.edges.size();
        if (current_dendrogram_height > local_dendrogram_height) {
          local_dendrogram_height = current_dendrogram_height;
        }
        local_num_edges = local_num_edges + cluster_info.edges.size();
      };

  if (comm.rank() == 0) {
    if (root_chain_second_child.name.second == 1) {
      leaf_cluster_map_ptr->async_visit(root_chain_second_child.name,
                                        visit_leaf_cluster,
                                        current_dendrogram_height);
      if (current_cluster_hierarchy_height + 1 >
          local_cluster_hierarchy_height) {
        local_cluster_hierarchy_height = current_cluster_hierarchy_height + 1;
      }
      ++local_num_clusters;
    }
    // Otherwise visit the child chain and continue traversal
    else {
      chain_map_ptr->async_visit(root_chain_second_child.name,
                                 get_height_functor(), leaf_cluster_map_ptr,
                                 current_cluster_hierarchy_height,
                                 current_dendrogram_height);
    }

    comm.cout0() << "Visited the second chain child of root chain "
                 << root_chain_second_child.name << std::endl;

    comm.cout0() << "root_chain_min_edge_id = " << root_chain_min_edge_id
                 << std::endl;

    auto visit_root_chain_bottom_lambda =
        [leaf_cluster_map_ptr, chain_map_ptr](
            const id_t                    &cluster_edge_id,
            const root_chain_cluster_info &cluster_info,
            uint32_t                       _current_cluster_hierarchy_height,
            uint32_t                       _current_dendrogram_height) {
          std::cout << "Visiting root chain cluster " << cluster_edge_id
                    << " with child " << cluster_info.child
                    << std::endl;  // debug

          uint32_t current_cluster_hierarchy_height =
              _current_cluster_hierarchy_height;
          uint32_t current_dendrogram_height = _current_dendrogram_height;

          if (cluster_info.child.second == 1) {
            leaf_cluster_map_ptr->async_visit(cluster_info.child,
                                              visit_leaf_cluster,
                                              current_dendrogram_height);
            if (current_cluster_hierarchy_height + 1 >
                local_cluster_hierarchy_height) {
              local_cluster_hierarchy_height =
                  current_cluster_hierarchy_height + 1;
            }
            ++local_num_clusters;
          }
          // Otherwise visit the child chain and continue traversal
          else {
            chain_map_ptr->async_visit(
                cluster_info.child, get_height_functor(), leaf_cluster_map_ptr,
                current_cluster_hierarchy_height, current_dendrogram_height);

            std::cout << "Visiting child " << cluster_info.child
                      << std::endl;  // debug
          }
        };

    root_chain_cluster_map.async_visit(
        root_chain_min_edge_id, visit_root_chain_bottom_lambda,
        current_cluster_hierarchy_height, current_dendrogram_height);
  }
  comm.barrier();

  // Get the dendrogram and cluster hierarchy heights and return
  uint32_t dendrogram_height          = ygm::max(local_dendrogram_height, comm);
  uint32_t num_edges_below_root_chain = ygm::max(local_num_edges, comm);
  uint32_t cluster_hierarchy_height =
      ygm::max(local_cluster_hierarchy_height, comm);
  uint32_t num_clusters_below_root_chain = ygm::max(local_num_clusters, comm);

  return std::make_tuple(dendrogram_height, num_edges_below_root_chain,
                         cluster_hierarchy_height,
                         num_clusters_below_root_chain);
}

/**
 * @brief Traverse down the valid cluster hierarchy to get its height
 *
 * @param valid_cluster_map YGM map of valid cluster name -> cluster info.
 * @param top_root_chain_cluster_name Name of the valid cluster at the top of
 * the root chain.
 *
 * @returns Height of the valid cluster hierarchy
 */
uint32_t traverse_down_to_get_valid_cluster_hierarchy_height(
    ygm::container::map<cluster_name_t, full_valid_cluster_info>
                  &valid_cluster_map,
    cluster_name_t top_root_chain_cluster_name) {
  ygm::comm &comm                  = valid_cluster_map.comm();
  auto       valid_cluster_map_ptr = valid_cluster_map.get_ygm_ptr();

  // Collect the locally seen heights
  static uint32_t local_height;
  local_height = 0;

  // Walk down the cluster hierarchy and calculate height of each branch
  struct get_valid_cluster_hierarchy_height_functor {
    void operator()(
        ygm::ygm_ptr<
            ygm::container::map<cluster_name_t, full_valid_cluster_info>>
                                       valid_cluster_map_ptr,
        const cluster_name_t          &cluster_name,
        const full_valid_cluster_info &cluster_info, uint32_t _current_height) {
      uint32_t current_height = _current_height;
      current_height          = current_height + 1;

      for (const cluster_name_t &child : cluster_info.children) {
        // If the cluster has no children, update the local height
        if (child == BLANK_CLUSTER_NAME) {
          if (current_height > local_height) {
            local_height = current_height;
          }
        }
        // Otherwise, traverse to its two children
        else {
          valid_cluster_map_ptr->async_visit(
              child, get_valid_cluster_hierarchy_height_functor(),
              current_height);
        }
      }
    }
  };

  // Start traversal down from the top root chain cluster
  if (comm.rank() == 0) {
    valid_cluster_map_ptr->async_visit(
        top_root_chain_cluster_name,
        get_valid_cluster_hierarchy_height_functor(), 0);
  }
  comm.barrier();

  // Get the valid cluster hierarchy height and return
  uint32_t height = ygm::max(local_height, comm);

  return height;
}

// -----------------------------------------------------

int main(int argc, char *argv[]) {
  ygm::comm world(&argc, &argv);

  option opt;
  auto   parse_return = parse_option(argc, argv, opt);
  if (parse_return.first) {
    if (parse_return.second.size() > 0) {
      for (int opt_char : parse_return.second) {
        spdlog::critical("Ignoring unknown option: {:c}\n", opt_char);
      }
    }
    show_usage(world, argv[0]);
  }

  if (opt.cluster_ids_out_path.empty()) {
    if (world.rank() == 0) {
      spdlog::info("Error: No output path for cluster labels is provided");
    }
    show_usage(world, argv[0]);
    std::exit(EXIT_FAILURE);
  }

  // Set the min cluster size as a static variable for easy access
  int             num_ranks        = world.size();
  static uint32_t min_cluster_size = opt.min_cluster_size;
  if (world.rank() == 0) {
    spdlog::info("Number of ranks: {}", num_ranks);
    spdlog::info("Minimum cluster size: {}", min_cluster_size);
  }

  // Timers
  ygm::utility::timer step_timer;
  spdlog::stopwatch   sw_clustering;
  spdlog::stopwatch   sw_phase;
  spdlog::stopwatch   sw_round;
  spdlog::stopwatch   sw_step;

  // Read MST edges
  sw_round.reset();
  sw_step.reset();

  // Vector to store mst edges read by this rank
  // Edges stored in the form (distance, endpoint pair (node 1, node2))
  std::vector<std::pair<distance_t, std::pair<id_t, id_t>>> mst_edge_vector;
  id_t local_num_edges_read = 0;

  if (opt.metall_mst) {
    if (world.rank() == 0) {
      spdlog::info("Reading PM MST data from: {}", opt.mst_edges_path.string());
    }
    mst_edge_vector      = read_pm_mst(opt.mst_edges_path, world);
    local_num_edges_read = mst_edge_vector.size();
  } else {
    if (opt.read_mst_with_edge_ids) {
      if (world.rank() == 0) {
        spdlog::info(
            "Reading MST edges from file with edge IDs already assigned");
        spdlog::info("Reading edges from: {}", opt.mst_edges_path.string());
      }
      std::vector<std::string> input_paths{opt.mst_edges_path.c_str()};
      local_num_edges_read =
          read_num_mst_edges_from_text_file(input_paths, world);
    } else {
      if (world.rank() == 0) {
        spdlog::info("Reading MST edges from file and sorting to assign IDs");
        spdlog::info("Reading edges from: {}", opt.mst_edges_path.string());
      }
      std::vector<std::string> input_paths{opt.mst_edges_path.c_str()};
      mst_edge_vector      = read_mst_from_text_file(input_paths, world);
      local_num_edges_read = mst_edge_vector.size();
    }
  }
  if ((world.rank() == 0) & (opt.verbose)) {
    spdlog::info("  Time to read edges (s): {:.3f}", sw_step);
  }

  // Sort and ingest MST edges
  sw_step.reset();

  id_t total_num_edges_read = ygm::sum(local_num_edges_read, world);

  // Initialize edge array of basic endpoints
  // and edge contraction array with edge_contraction_info
  ygm::container::array<std::pair<id_t, id_t>> edge_endpoints_array(
      world, total_num_edges_read);
  ygm::container::array<edge_contraction_info> edge_contraction_array(
      world, total_num_edges_read);

  {
    // Re-read the input file if edge ids are already assigned and add edges
    // to the YGM arrays
    if (opt.read_mst_with_edge_ids) {
      std::vector<std::string> input_paths{opt.mst_edges_path.c_str()};
      read_mst_edges_with_id_from_text_file(input_paths, edge_endpoints_array,
                                            edge_contraction_array);
    }
    // Sort the MST edges and add them to our edge arrays
    else {
      sort_and_process_mst_edges_into_maps(
          mst_edge_vector, edge_endpoints_array, edge_contraction_array);
    }

    if ((world.rank() == 0) & (opt.verbose)) {
      spdlog::info("  Time to sort edges and fill YGM maps (s): {:.3f}",
                   sw_step);
    }

    std::stringstream ss;
    ss << "  Number of MST edges: " << edge_endpoints_array.size();
    if (world.rank() == 0) {
      spdlog::info(ss.str());
      spdlog::info(" Time to ingest MST edges (s): {:.3f}", sw_round);
    }

    if (edge_endpoints_array.size() == 0) {
      if (world.rank() == 0) {
        spdlog::info("Error: 0 MST edges read");
        show_usage(world, argv[0]);
      }
      std::exit(EXIT_FAILURE);
    }
  }

  /* Initial set up of variables needed after phase 1 */

  // Map of supernode children of edges in the dendrogram
  // edge id -> array of supernode children (up to 2 children, actually will
  // have 0 or 2 children)
  ygm::container::map<id_t, alpha_edge_info> alpha_edge_map(world);
  auto            alpha_edge_map_ptr = alpha_edge_map.get_ygm_ptr();
  static uint32_t final_round;  // Number of MST contraction rounds
  {
    /* Phase 1: MST contraction */
    if (world.rank() == 0) {
      spdlog::info("Phase 1: MST contraction");
    }
    sw_phase.reset();

    // Phase 1 times
    float init_min_incident_edge_time = 0.0;
    float min_incident_edge_time      = 0.0;
    float contract_edges_time         = 0.0;
    float get_components_time         = 0.0;
    float update_parent_time          = 0.0;
    float update_edges_time           = 0.0;

    // Incidence map of supernode rep (we know the round, so we drop it) ->
    // vector of all incident edge ids
    ygm::container::map<id_t, id_t> min_incident_edge_map(world);

    // Create a disjoint set
    ygm::container::disjoint_set<id_t> tree_components_djset(world);

    // Initial set up
    sw_step.reset();
    fill_init_min_incident_edge_map(min_incident_edge_map,
                                    edge_endpoints_array);
    init_min_incident_edge_time += sw_step.elapsed().count();
    if (opt.verbose && world.rank() == 0) {
      spdlog::info(
          "  Time to initialize and fill min incident edge map (s): {:.3f}",
          sw_step);
    }

    // Max possible number of contraction rounds is log2(number of edges in
    // MST)
    uint32_t max_possible_rounds =
        static_cast<int>(std::ceil(std::log2(edge_endpoints_array.size())));

    // Rounds of successive MST contraction
    static uint32_t round;
    round = 1;
    while (round <= max_possible_rounds) {
      sw_round.reset();
      if (opt.verbose && world.rank() == 0) {
        spdlog::info("  MST contraction round {}", round);
      }

      // Find all edges to contract and add to disjoint set
      sw_step.reset();
      id_t num_nodes_at_start_of_round = min_incident_edge_map.size();
      id_t num_edges_contracted =
          contract_edges(round, min_incident_edge_map, edge_contraction_array,
                         alpha_edge_map_ptr, tree_components_djset);
      contract_edges_time += sw_step.elapsed().count();
      sw_step.reset();

      // When possible, update the dendrogram parent for edges that were
      // contracted before this round
      if (round >= 2) {
        if (min_incident_edge_map.size() <=
            HDBSCAN_LOCAL_COPY_NUM_SUPERNODES_THRESHOLD) {
          update_edge_chain_parent_edge_id_from_local_map(
              round, edge_contraction_array, min_incident_edge_map);
        } else {
          update_edge_chain_parent_edge_id(round, edge_contraction_array,
                                           min_incident_edge_map);
        }
      }
      world.barrier();

      update_parent_time += sw_step.elapsed().count();
      sw_step.reset();

      // clear the min incident edge map since we're done with it for this
      // round
      min_incident_edge_map.clear();
      world.barrier();

      // Get the supernodes (connected components) for this round of
      // contraction
      sw_step.reset();
      tree_components_djset.all_compress();
      world.barrier();
      get_components_time += sw_step.elapsed().count();
      sw_step.reset();

      if (opt.verbose) {
        std::stringstream ss;
        ss << "    Number of edges contracted: "
           << ygm::sum(num_edges_contracted, world)
           << ", Number of nodes at start of round: "
           << num_nodes_at_start_of_round << ", Number of new supernodes: "
           << tree_components_djset.num_sets();
        if (world.rank() == 0) {
          spdlog::info(ss.str());
        }
      }

      // If all edges are contractable, then stop, don't do another round of
      // contraction
      if (tree_components_djset.num_sets() == 1) {
        --round;
        final_round = round;
        if (world.rank() == 0) {
          spdlog::info(" Total number of MST contraction rounds: {}",
                       final_round);
        }

        break;
      }

      sw_step.reset();

      // Update the edge info: the edge endpoints and chain supernode
      // Fill the keys of the min incident edge map with the new supernode
      // reps

      // To avoid bottleneck of lookups from a small number of supernodes, if
      // we have few enough new supernodes, create a local copy of
      // tree_components_djset to update edge info
      if (tree_components_djset.num_sets() <=
          HDBSCAN_LOCAL_COPY_NUM_SUPERNODES_THRESHOLD) {
        update_edge_endpoints_and_chain_supernode_from_local_map(
            round, edge_contraction_array, tree_components_djset);
      }
      // Otherwise, avoid creating local copies and look up new edge info in
      // the supernode_map
      else {
        update_edge_endpoints_and_chain_supernode(round, edge_contraction_array,
                                                  tree_components_djset);
      }
      reinit_min_incident_edge_map(min_incident_edge_map,
                                   tree_components_djset);
      tree_components_djset.clear();
      world.barrier();

      update_edges_time += sw_step.elapsed().count();
      sw_step.reset();

      // Update the incidence map
      update_min_incident_edge_map(edge_contraction_array,
                                   min_incident_edge_map);
      min_incident_edge_time += sw_step.elapsed().count();

      ++round;

      if (opt.verbose && world.rank() == 0) {
        spdlog::info("    Time for this contraction round (s): {:.3f}",
                     sw_round);
      }
    }  // End round

    min_incident_edge_map.clear();
    tree_components_djset.clear();

    if (world.rank() == 0) {
      spdlog::info(" Time for this phase (s): {:.3f}", sw_phase);
      if (opt.verbose) {
        spdlog::info(" Phase 1 time breakdown:");
        spdlog::info(
            "   Time to fill initial min incident edge map from provided "
            "spanning tree edges (s): {:.3f}",
            init_min_incident_edge_time);
        spdlog::info(
            "   Time to fill min incident edge map after contractions (s): "
            "{:.3f}",
            min_incident_edge_time);
        spdlog::info("   Time to contract edges (s): {:.3f}",
                     contract_edges_time);
        spdlog::info(
            "   Time to get new supernode connected components (s): {:.3f}",
            get_components_time);
        spdlog::info(
            "   Time to update chain parents when possible (s): {:.3f}",
            update_parent_time);
        spdlog::info(
            "   Time to update edge endpoints, chain supernode (s): {:.3f}",
            update_edges_time);
      }
    }

    {
      step_timer.reset();
      world.cout0() << "Getting MST degree distribution" << std::endl;

      // Get MST degree distribution
      ygm::container::map<id_t, id_t> mst_degrees(world);
      edge_endpoints_array.for_all(
          [&mst_degrees](const id_t                  &edge_id,
                         const std::pair<id_t, id_t> &endpoints) {
            auto increase_degree = [](const id_t &point_id, id_t &degree) {
              ++degree;
            };
            mst_degrees.async_visit(endpoints.first, increase_degree);
            mst_degrees.async_visit(endpoints.second, increase_degree);
          });
      world.barrier();

      // Get degree histogram counts
      ygm::container::map<id_t, id_t> degree_counts(world);
      mst_degrees.for_all(
          [&degree_counts](const id_t &point_id, const id_t &degree) {
            degree_counts.async_visit(
                degree, [](const id_t &degree, id_t &count) { ++count; });
          });
      world.barrier();

      // Write degree histogram counts to file
      // Get local point ids and cluster labels
      std::filesystem::path output_path =
          opt.auxiliary_info_path / "mst_degree_counts.txt";
      world.cout0() << "Writing MST degrees to: " << output_path << std::endl;
      write_map_to_single_txt_file(degree_counts, output_path);

      world.cout0() << "Time for MST degree distribution (s): "
                    << step_timer.elapsed() << std::endl;
    }

    // Print for debug
    if (opt.print_everything_for_debug) {
      // Edge contraction info
      if (world.rank() == 0) {
        std::cout << std::endl << std::endl;
      }
      world.barrier();
      edge_contraction_array.for_all(
          [](const id_t &edge_id, const edge_contraction_info &edge_info) {
            std::cout << edge_id << ": " << edge_info << std::endl;
          });
      world.barrier();
      if (world.rank() == 0) {
        std::cout << std::endl << std::endl;
      }
      world.barrier();

      // Alpha edge info
      auto print_supernode_children_lambda = [](const id_t      &parent_edge,
                                                alpha_edge_info &info) {
        std::stringstream ss;
        ss << "Edge " << parent_edge << " has supernode children: ";
        for (const supernode_t &child : info.dendrogram_children) {
          ss << child << " ";
        }
        std::cout << ss.str() << std::endl;
      };
      alpha_edge_map.for_all(print_supernode_children_lambda);
      world.barrier();
      if (world.rank() == 0) {
        std::cout << std::endl << std::endl;
      }
      world.barrier();
    }

  }  // End phase 1

  /* Phase 2: Expand dendrogram and get cluster hierarchy */
  // Define variables needed in Phase 3 as well

  // Map of leaf clusters (identified by supernode only) to edges and info
  ygm::container::map<supernode_t, full_leaf_cluster_info> leaf_cluster_map(
      world);

  // YGM map for all chains except the root chain
  // Maps a chain name (supernode) to a pair of
  // cluster map (alpha edge id -> cluster info) and chain info
  ygm::container::map<supernode_t, std::pair<std::map<id_t, full_cluster_info>,
                                             full_chain_info>>
      chain_map(world);

  // Map of root chain edge id to its edges added
  ygm::container::map<id_t, std::vector<edge_id_with_dist_t>>
      root_chain_cluster_edges_map(world);

  // Map of root chain cluster edge id -> cluster info
  ygm::container::map<id_t, root_chain_cluster_info> root_chain_cluster_map(
      world);
  // Info of the second child for the bottom root chain cluster
  extra_child_cluster_info root_chain_second_child;
  // Store the bottom edge in the root chain for easy access
  id_t root_chain_min_edge_id;

  // A unique chain name for the root chain
  static supernode_t root_chain_supernode = {0, final_round + 1};

  // Save the number of root chain alpha and total edges to help with
  // dendrogram height calculation at the end of phase 3
  id_t num_root_chain_alpha_edges = 0;
  id_t num_root_chain_edges       = 0;
  id_t num_clusters               = 0;  // number of clusters (valid or not)

  {
    if (world.rank() == 0) {
      spdlog::info("Phase 2: Construct cluster hierarchy");
    }
    sw_phase.reset();

    // Phase 2 times
    float assign_edges_to_chains_time              = 0.0;
    float assign_contracted_edges_to_clusters_time = 0.0;
    float fill_initial_cluster_info_time           = 0.0;
    float root_chain_to_clusters_time              = 0.0;

    // Initial setup for this phase

    // Local vector of root chain alpha-edges. We will later use this to fill
    // a YGM array to avoid bottlenecks processing the root chain, which we
    // expect to be the longest
    std::vector<edge_id_with_dist_t> local_root_chain_alpha_edges;

    // YGM set of root chain non-alpha edges
    ygm::container::set<edge_id_with_dist_t> root_chain_non_alpha_edge_set(
        world);

    sw_step.reset();

    // Fill in the missing alpha edge info
    fill_alpha_edge_map(alpha_edge_map, edge_contraction_array,
                        root_chain_supernode);

    // Assign edges to chains
    {
      if ((world.rank() == 0) && opt.verbose) {
        spdlog::info(" Assigning edges to chains");
      }

      assign_edges_to_chains(
          edge_contraction_array, chain_map, local_root_chain_alpha_edges,
          root_chain_non_alpha_edge_set, leaf_cluster_map, final_round);

      assign_edges_to_chains_time += sw_step.elapsed().count();

      edge_contraction_array.clear();
      world.barrier();

      if (opt.verbose) {
        id_t num_chains =
            chain_map.size() + leaf_cluster_map.size() + 1;  //+1 for root chain
        id_t num_leaf_chains = leaf_cluster_map.size();
        num_root_chain_alpha_edges =
            ygm::sum(local_root_chain_alpha_edges.size(), world);
        id_t num_root_chain_non_alpha_edges =
            root_chain_non_alpha_edge_set.size();
        num_root_chain_edges =
            num_root_chain_alpha_edges + num_root_chain_non_alpha_edges;
        id_t local_num_non_root_chain_non_alpha_edges = 0;
        chain_map.for_all([&local_num_non_root_chain_non_alpha_edges](
                              [[maybe_unused]] const supernode_t &chain_name,
                              std::pair<std::map<id_t, full_cluster_info>,
                                        full_chain_info>         &chain) {
          local_num_non_root_chain_non_alpha_edges +=
              chain.second.non_alpha_edges.size();
        });
        world.barrier();
        id_t num_non_root_chain_non_alpha_edges =
            ygm::sum(local_num_non_root_chain_non_alpha_edges, world);

        if (world.rank() == 0) {
          spdlog::info("  Number of chains: {} ", num_chains);
          spdlog::info("  Number of leaf chains: {} ", num_leaf_chains);
          spdlog::info(
              "  Number of non-alpha edges (contracted in round 1) "
              "not in the root chain to assign to clusters: {} ",
              num_non_root_chain_non_alpha_edges);
          spdlog::info("  Number of alpha edges in root chain: {} ",
                       num_root_chain_alpha_edges);
          spdlog::info("  Number of non-alpha edges in root chain: {} ",
                       num_root_chain_non_alpha_edges);
          spdlog::info("    Time (s): {:.3f}", sw_step);
          spdlog::info(
              " Splitting chains into clusters and assigning edges to "
              "clusters");
        }
      }
    }

    // print for debug
    if (opt.print_everything_for_debug) {
      // Print chains
      auto print_chains_lambda = [](const supernode_t          &chain_name,
                                    std::pair<std::map<id_t, full_cluster_info>,
                                              full_chain_info> &chain_info) {
        std::stringstream ss;
        ss << "Chain " << chain_name << " - alpha edges: ";
        for (const auto &[edge_id, info] : chain_info.first) {
          ss << edge_id << " ";
        }
        ss << " | non-alpha edges: ";
        for (const auto &edge : chain_info.second.non_alpha_edges) {
          ss << edge.first << " ";
        }
        std::cout << ss.str() << std::endl;
      };
      world.cout0("\nEdges in chains: ");
      world.barrier();
      chain_map.for_all(print_chains_lambda);
      world.barrier();

      world.cout0("\nRoot chain alpha edges: ");
      world.barrier();
      std::stringstream ss;
      for (auto &edge : local_root_chain_alpha_edges) {
        ss << edge.first << " ";
      }
      std::cout << ss.str();
      world.barrier();
      world.cout0() << std::endl << std::endl;
      world.barrier();

      world.cout0("\nRoot chain non-alpha edges: ");
      world.barrier();
      root_chain_non_alpha_edge_set.for_all(
          [](const edge_id_with_dist_t &edge) {
            std::cout << edge.first << " ";
          });
      world.barrier();
      world.cout0() << std::endl << std::endl;
      world.barrier();
    }

    // Process the non-root chains
    {
      sw_step.reset();
      assign_non_alpha_edges_to_clusters(chain_map);

      assign_contracted_edges_to_clusters_time += sw_step.elapsed().count();

      // Process the cluster map so far and and fill in missing
      // information on birth distance, parent, children
      sw_step.reset();
      fill_missing_leaf_cluster_info(leaf_cluster_map, alpha_edge_map);
      fill_missing_non_root_chain_cluster_info(chain_map, alpha_edge_map);
      fill_initial_cluster_info_time += sw_step.elapsed().count();

      // Erase alpha edges from the map if they are not in the root chain
      auto delete_non_root_chain_alpha_edges_lambda =
          [alpha_edge_map_ptr](const id_t            &edge_id,
                               const alpha_edge_info &edge_info) {
            if (edge_info.chain_supernode != root_chain_supernode) {
              alpha_edge_map_ptr->async_erase(edge_id);
            }
          };
      alpha_edge_map.for_all(delete_non_root_chain_alpha_edges_lambda);
      world.barrier();
    }

    // Process the root chain
    sw_step.reset();

    // Get the root chain clusters in a YGM array to sort them
    std::vector<std::pair<id_t, root_chain_cluster_info>>
        local_root_chain_clusters;
    local_root_chain_clusters.reserve(local_root_chain_alpha_edges.size());
    for (edge_id_with_dist_t &edge : local_root_chain_alpha_edges) {
      root_chain_cluster_info cluster_info{.lambda_min_edge =
                                               lambda_from_dist(edge.second)};
      local_root_chain_clusters.push_back(
          std::make_pair(edge.first, cluster_info));

      // Add this cluster's own alpha edge to its edge map
      root_chain_cluster_edges_map.async_visit(
          edge.first,
          []([[maybe_unused]] const id_t      &cluster_alpha_edge_id,
             std::vector<edge_id_with_dist_t> &edges,
             const edge_id_with_dist_t        &new_edge) {
            edges.push_back(new_edge);
          },
          edge);
    }
    world.barrier();

    ygm::container::array<std::pair<id_t, root_chain_cluster_info>>
        full_root_chain_cluster_array(world, local_root_chain_clusters);
    full_root_chain_cluster_array.sort();
    local_root_chain_clusters.clear();

    assign_edges_to_chains_time += sw_step.elapsed().count();
    root_chain_to_clusters_time += sw_step.elapsed().count();
    sw_step.reset();

    // Fill in the root chain cluster info
    {
      // Send the root chain non-alpha edges to the appropriate rank for
      // processing
      std::vector<edge_id_with_dist_t> root_chain_non_alpha_edges;
      root_chain_non_alpha_edges = split_root_chain_non_alpha_edges_to_process(
          world, full_root_chain_cluster_array, root_chain_non_alpha_edge_set);
      root_chain_non_alpha_edge_set.clear();

      // Assign root-chain non-alpha edges to their clusters
      assign_root_chain_non_alpha_edges_to_clusters(
          root_chain_non_alpha_edges, full_root_chain_cluster_array,
          root_chain_cluster_edges_map);

      assign_contracted_edges_to_clusters_time += sw_step.elapsed().count();
      root_chain_to_clusters_time += sw_step.elapsed().count();
      sw_step.reset();

      // Fill in root chain cluster info
      supernode_t root_chain_second_child_supernode;
      root_chain_second_child_supernode = fill_missing_root_chain_cluster_info(
          full_root_chain_cluster_array, alpha_edge_map,
          root_chain_cluster_edges_map);
      root_chain_second_child.name = root_chain_second_child_supernode;

      alpha_edge_map.clear();

      // Get the min edge id for the root chain
      static id_t local_root_chain_min_edge_id;
      local_root_chain_min_edge_id = 0;
      if (world.rank() == 0) {
        full_root_chain_cluster_array.async_visit(
            0, []([[maybe_unused]] const id_t              &index,
                  std::pair<id_t, root_chain_cluster_info> &value) {
              local_root_chain_min_edge_id = value.first;
            });
      }
      world.barrier();

      MPI_Allreduce(&local_root_chain_min_edge_id, &root_chain_min_edge_id, 1,
                    mpi_id_type(), MPI_MAX, world.get_mpi_comm());

      fill_initial_cluster_info_time += sw_step.elapsed().count();
      sw_step.reset();

      // The root chain cluster array will go out of scope, copy the info
      // to the local root chain clusters map. We also need the map to look up
      // root chain clusters by their alpha edge id in phase 3
      full_root_chain_cluster_array.for_all(
          [&root_chain_cluster_map](
              [[maybe_unused]] const id_t                    &index,
              const std::pair<id_t, root_chain_cluster_info> &value) {
            root_chain_cluster_map.async_insert(value.first, value.second);
          });
      world.barrier();
      root_chain_to_clusters_time += sw_step.elapsed().count();
    }
    world.barrier();

    if (opt.verbose) {
      id_t        local_num_clusters = 0;
      id_t        largest_chain_size = 0;
      supernode_t largest_chain_name = BLANK_SUPERNODE;
      chain_map.for_all(
          [&local_num_clusters, &largest_chain_size, &largest_chain_name](
              const supernode_t                &chain_name,
              const std::pair<std::map<id_t, full_cluster_info>,
                              full_chain_info> &chain) {
            local_num_clusters += chain.first.size();
            if (chain.first.size() > largest_chain_size) {
              largest_chain_size = chain.first.size();
              largest_chain_name = chain_name;
            }
          });
      id_t num_leaf_clusters = leaf_cluster_map.size();
      num_clusters           = leaf_cluster_map.size() +
                     full_root_chain_cluster_array.size() +
                     ygm::sum(local_num_clusters, world);

      std::stringstream ss;
      ss << "  Most cluster splits (edges with supernode children) in a "
            "non-root chain: "
         << ygm::max(largest_chain_size, world) << " splits";
      if (largest_chain_size == ygm::max(largest_chain_size, world)) {
        ss << " in chain " << largest_chain_name << " ";
        spdlog::info(ss.str());
      }

      if (world.rank() == 0) {
        spdlog::info(
            "  Number of vertices in cluster hierarchy disregarding "
            "min_cluster_size: {} ",
            num_clusters);
        spdlog::info(
            "  Number of leaf clusters disregarding min_cluster_size: {} ",
            num_leaf_clusters);
        spdlog::info("   Time (s): {:.3f}", sw_step);
      }
    }

    full_root_chain_cluster_array.clear();

    if (world.rank() == 0) {
      spdlog::info(" Time for this phase (s): {:.3f}", sw_phase);
      if (opt.verbose) {
        spdlog::info(" Phase 2 time breakdown:");
        spdlog::info("   Time to assign edges to chains (s): {:.3f}",
                     assign_edges_to_chains_time);
        spdlog::info(
            "   Time to assign round-1 contracted edges to clusters (s): "
            "{:.3f}",
            assign_contracted_edges_to_clusters_time);
        spdlog::info(
            "   Time to fill missing cluster information (birth "
            "distance, parent, children, etc.) (s): {:.3f} ",
            fill_initial_cluster_info_time);
      }
    }

    // Get the distribution of chain sizes both in number of clusters and
    // number of edges
    {
      step_timer.reset();
      world.cout0() << "Getting chain sizes" << std::endl;

      // Number of alpha edges in a chain -> frequency
      ygm::container::map<id_t, id_t> chain_clusters_count(world);

      // Number of non-alpha edges in a chain -> frequency
      ygm::container::map<id_t, id_t> chain_non_alpha_edge_count(world);

      // Number of non-alpha edges in a chain -> frequency
      ygm::container::map<id_t, id_t> chain_total_edge_count(world);

      auto get_counts_lambda =
          [&chain_clusters_count, &chain_non_alpha_edge_count,
           &chain_total_edge_count](
              const supernode_t                &chain_name,
              const std::pair<std::map<id_t, full_cluster_info>,
                              full_chain_info> &chain_info) {
            auto increase_lambda = [](const id_t value, id_t &count) {
              ++count;
            };
            chain_clusters_count.async_visit(chain_info.first.size(),
                                             increase_lambda);

            id_t num_total_edges = 0;
            for (const auto &[alpha_edge_id, cluster_info] : chain_info.first) {
              num_total_edges = num_total_edges + cluster_info.edges.size();
            }
            chain_total_edge_count.async_visit(num_total_edges,
                                               increase_lambda);

            chain_non_alpha_edge_count.async_visit(
                num_total_edges - chain_info.first.size(), increase_lambda);
          };
      chain_map.for_all(get_counts_lambda);
      world.barrier();

      std::filesystem::path output_path =
          opt.auxiliary_info_path / "chain_clusters_count.txt";
      write_map_to_single_txt_file(chain_clusters_count, output_path);
      output_path = opt.auxiliary_info_path / "chain_non_alpha_edge_count.txt";
      write_map_to_single_txt_file(chain_non_alpha_edge_count, output_path);
      output_path = opt.auxiliary_info_path / "chain_total_edge_count.txt";
      write_map_to_single_txt_file(chain_total_edge_count, output_path);
      world.barrier();

      world.cout0() << "Time to get chain sizes (s): " << step_timer.elapsed()
                    << std::endl;
    }

  }  // End Phase 2

  /* Phase 3: Select flat clusters */

  // Initialize map of point id -> cluster id
  ygm::container::map<id_t, cluster_id_t> point_to_cluster_id_map(world);

  {
    if (world.rank() == 0) {
      spdlog::info("Phase 3: Extract flat clustering");
    }
    sw_phase.reset();

    // Phase 3 times
    float calculate_non_root_chain_size_stability_time = 0.0;
    float calculate_root_chain_size_stability_time     = 0.0;
    float select_clusters_time                         = 0.0;
    float label_points_time                            = 0.0;

    // Set up variables used through out Phase 3
    static id_t num_valid_clusters;
    num_valid_clusters = 0;

    // Traverse up the cluster hierarchy and fill in cluster stabilities
    // and sizes of everything except clusters in the root chain, which we'll
    // handle separately in serial
    {
      if (world.rank() == 0 && opt.verbose) {
        spdlog::info(
            " Traversing up cluster hierarchy and calculating stabilities "
            "and sizes for clusters not in root chain");
      }

      sw_step.reset();
      id_t num_clusters_returned =
          traverse_up_cluster_hierarchy_until_root_chain(
              leaf_cluster_map, chain_map, root_chain_cluster_map,
              min_cluster_size, root_chain_supernode);
      num_valid_clusters = ygm::sum(num_clusters_returned, world);

      calculate_non_root_chain_size_stability_time += sw_step.elapsed().count();

      if (world.rank() == 0 && opt.verbose) {
        spdlog::info(
            "   Time to traverse up cluster hierarchy before the root "
            "chain (s): {:.3f}",
            sw_step);
      }
    }

    // Merge invalid root chain clusters
    {
      sw_step.reset();

      // Make sure that the bottom two root chain children are valid with
      // at least min cluster size. We need this assumption to process merging
      // invalid root chain clusters and then propagating size/stability
      // This function also gets the root chain second child info and sets the
      // top cluster of the second root chain child as valid
      make_sure_root_chain_bottom_is_valid_and_get_second_child(
          root_chain_cluster_map, root_chain_cluster_edges_map, chain_map,
          leaf_cluster_map, root_chain_min_edge_id, root_chain_second_child,
          min_cluster_size, root_chain_supernode);

      id_t num_total_root_chain_clusters = root_chain_cluster_map.size();
      if (num_total_root_chain_clusters > 0) {
        if (world.rank() == 0 && opt.verbose) {
          spdlog::info(" Merging invalid root chain clusters");
        }

        // Initialize and sort a YGM array for all the root chain clusters
        // (ignoring min cluster size)
        std::vector<std::pair<id_t, root_chain_cluster_info>>
            local_root_chain_clusters;
        root_chain_cluster_map.for_all(
            [&local_root_chain_clusters](
                const id_t                    &cluster_edge_id,
                const root_chain_cluster_info &cluster_info) {
              local_root_chain_clusters.push_back(
                  std::make_pair(cluster_edge_id, cluster_info));
            });
        world.barrier();

        ygm::container::array<std::pair<id_t, root_chain_cluster_info>>
            full_root_chain_array(world, local_root_chain_clusters);
        world.barrier();
        local_root_chain_clusters.clear();
        full_root_chain_array.sort();
        world.barrier();

        merge_invalid_root_chain_clusters(
            full_root_chain_array, root_chain_cluster_map,
            root_chain_cluster_edges_map, chain_map, leaf_cluster_map,
            min_cluster_size);
        full_root_chain_array.clear();

        if (world.rank() == 0 && opt.verbose) {
          spdlog::info(
              "  Number of root chain clusters before merging too-small "
              "clusters: {}",
              num_total_root_chain_clusters);
          spdlog::info("   Time to merge root chain clusters (s): {:.3f}",
                       sw_step);
        }
      }
      calculate_root_chain_size_stability_time += sw_step.elapsed().count();
    }

    // Track whether we have selected a root chain cluster in our flat
    // clustering and if so, which one
    static id_t selected_root_chain_cluster_edge_id;
    selected_root_chain_cluster_edge_id = 0;

    // Initialize and sort a YGM array for the valid (post-merging) root chain
    // clusters we kept
    std::vector<std::pair<id_t, root_chain_cluster_info>>
        local_root_chain_clusters;
    root_chain_cluster_map.for_all(
        [&local_root_chain_clusters](
            const id_t                    &cluster_edge_id,
            const root_chain_cluster_info &cluster_info) {
          local_root_chain_clusters.push_back(
              std::make_pair(cluster_edge_id, cluster_info));
        });
    world.barrier();

    ygm::container::array<std::pair<id_t, root_chain_cluster_info>>
        root_chain_array(world, local_root_chain_clusters);
    world.barrier();
    local_root_chain_clusters.clear();

    id_t num_root_chain_clusters = root_chain_array.size();
    if (world.rank() == 0 && opt.verbose) {
      spdlog::info("  Number of valid root chain clusters: {}",
                   num_root_chain_clusters);
    }
    // Each root chain cluster now has 2 valid children - the bottom root
    // chain cluster has two valid chain-cluster children, and all other
    // root-chain clusters have one root chain cluster and one other-chain
    // cluster. Also include the very top root chain cluster as valid.
    num_valid_clusters += 2 * num_root_chain_clusters + 1;

    if (world.rank() == 0) {
      spdlog::info("  Number of valid unflattened clusters: {}",
                   num_valid_clusters);
    }

    if (num_root_chain_clusters > 0) {
      sw_step.reset();

      root_chain_array.sort();
      world.barrier();

      // Get the min edge id for the root chain
      static id_t local_root_chain_min_edge_id;
      local_root_chain_min_edge_id = 0;
      if (world.rank() == 0) {
        root_chain_array.async_visit(
            0, []([[maybe_unused]] const id_t              &index,
                  std::pair<id_t, root_chain_cluster_info> &value) {
              local_root_chain_min_edge_id = value.first;
            });
      }
      world.barrier();
      MPI_Allreduce(&local_root_chain_min_edge_id, &root_chain_min_edge_id, 1,
                    mpi_id_type(), MPI_MAX, world.get_mpi_comm());

      // Get cluster size, stability, and stability_traversing_up for root
      // chain by processing each chunk of the root chain array locally and
      // then doing prefix sum. For this first pass, we assume that no
      // root-chain clusters have stability > sum of child stabilities
      // traversing up. We return the edges where that inequality holds for
      // further correction
      std::vector<std::pair<id_t, root_chain_cluster_info>>
          local_possible_clusters_for_selection;
      {
        local_possible_clusters_for_selection =
            calculate_root_chain_size_stability(root_chain_array,
                                                root_chain_second_child, world);

        // Update the cluster map with new root chain info
        update_root_chain_cluster_info(root_chain_array,
                                       root_chain_cluster_map);
      }

      if (world.rank() == 0 && opt.verbose) {
        spdlog::info(
            "   Time to calculate root chain cluster sizes and "
            "stabilities (s): {:.3f}",
            sw_step);
      }
      calculate_root_chain_size_stability_time += sw_step.elapsed().count();
      sw_step.reset();

      // Create another ygm array of just possible to select clusters
      ygm::container::array<std::pair<id_t, root_chain_cluster_info>>
          possible_clusters_for_selection_array(
              world, local_possible_clusters_for_selection);
      world.barrier();
      local_possible_clusters_for_selection.clear();

      if (possible_clusters_for_selection_array.size() > 0) {
        {
          std::stringstream ss;
          ss << "  Number of root chain clusters to possibly correct "
                "stability: "
             << possible_clusters_for_selection_array.size();
          if (world.rank() == 0 && opt.verbose) {
            spdlog::info(ss.str());
          }
        }

        // Sort the clusters we may need to correct
        possible_clusters_for_selection_array.sort();
        world.barrier();

        // Get the max cluster edge id
        static id_t max_cluster_edge_id;
        max_cluster_edge_id = 0;
        if (world.rank() == 0) {
          root_chain_array.async_visit(
              num_root_chain_clusters - 1,
              []([[maybe_unused]] const id_t              &index,
                 std::pair<id_t, root_chain_cluster_info> &value) {
                max_cluster_edge_id = value.first;
              });
        }
        world.barrier();
        MPI_Allreduce(MPI_IN_PLACE, &max_cluster_edge_id, 1, mpi_id_type(),
                      MPI_MAX, world.get_mpi_comm());

        auto correction_result = correct_root_chain_stability_traversing_up(
            possible_clusters_for_selection_array, root_chain_cluster_map,
            max_cluster_edge_id);
        selected_root_chain_cluster_edge_id = correction_result.first;
        int num_correction_iterations       = correction_result.second;

        // // Update the corrected root chain stability_traversing_up
        // auto update_stability_traversing_up_lambda =
        //     []([[maybe_unused]] const id_t &cluster_edge_id,
        //        root_chain_cluster_info     &cluster_info,
        //        const float                  new_stability_traversing_up) {
        //       cluster_info.stability_traversing_up =
        //           new_stability_traversing_up;
        //     };
        // for (auto it = possible_clusters_for_selection_array.local_begin();
        //      it != possible_clusters_for_selection_array.local_end(); ++it)
        //      {
        //   root_chain_cluster_map.async_visit(
        //       it->value.first, update_stability_traversing_up_lambda,
        //       it->value.second.stability_traversing_up);
        // }
        // world.barrier();

        if (world.rank() == 0 && opt.verbose) {
          spdlog::info(
              "   Number of iterations to correct root chain "
              "stabilities: {}",
              num_correction_iterations);
          spdlog::info(
              "   Root chain cluster with edge id {} selected as a "
              "flat cluster",
              selected_root_chain_cluster_edge_id);
          spdlog::info(
              "   Time to correct root chain cluster stabilities "
              "(s): {:.3f}",
              sw_step);
        }
        calculate_root_chain_size_stability_time += sw_step.elapsed().count();
      }
    }

    // We no longer need the root chain array, just the root chain cluster map
    // at this point
    root_chain_array.clear();
    world.barrier();

    if (world.rank() == 0) {
      if (opt.verbose) {
        spdlog::info("   Time to process root chain clusters (s): {:.3f}",
                     calculate_root_chain_size_stability_time);
        spdlog::info(" Selecting flat clustering");
      }
    }

    // Select flat clustering, a cluster is selected if its stability is
    // higher than the sum of its child stabilities
    std::vector<cluster_name_t> local_selected_clusters;
    {
      sw_step.reset();

      // Traverse down the child chains for cluster selection from all root
      // chain clusters above the selected one (if there is one)
      local_selected_clusters = traverse_down_hierarchy_and_select_clusters(
          root_chain_cluster_map, chain_map, leaf_cluster_map,
          root_chain_second_child, min_cluster_size, root_chain_supernode,
          selected_root_chain_cluster_edge_id);
      world.barrier();

      // If we selected a root chain cluster as a flat cluster, set it as
      // selected and add it to local selected clusters on rank 0. This is the
      // first cluster selected, so it will have cluster id 0.
      if (world.rank() == 0 && selected_root_chain_cluster_edge_id > 0) {
        cluster_name_t cluster_name = std::make_pair(
            root_chain_supernode, selected_root_chain_cluster_edge_id);
        local_selected_clusters.insert(local_selected_clusters.begin(),
                                       cluster_name);
        root_chain_cluster_map.async_visit(
            selected_root_chain_cluster_edge_id,
            []([[maybe_unused]] const id_t &cluster_edge_id,
               root_chain_cluster_info     &cluster_info) {
              cluster_info.selected = true;
            });
      }
      world.barrier();

      select_clusters_time += sw_step.elapsed().count();

      id_t num_clusters       = local_selected_clusters.size();
      id_t total_num_clusters = ygm::sum(num_clusters, world);
      if (world.rank() == 0) {
        spdlog::info(" Number of flat clusters: {}", total_num_clusters);
        if (opt.verbose) {
          spdlog::info("   Time (s): {:.3f}", sw_step);
          spdlog::info(" Labeling points with consecutive cluster ID labels");
        }
      }
    }  // End select flat clustering

    // Assign consecutive IDs to clusters
    {
      sw_step.reset();

      cluster_id_t num_selected_clusters = local_selected_clusters.size();
      cluster_id_t start_cluster_id;

      // Prefix sum on the number of selected clusters to get consecutive
      // cluster IDs
      MPI_Scan(&num_selected_clusters, &start_cluster_id, 1, mpi_id_type(),
               MPI_SUM, world.get_mpi_comm());

      start_cluster_id = start_cluster_id - local_selected_clusters.size();

      // Assign points cluster IDs
      assign_points_cluster_ids(
          chain_map, leaf_cluster_map, root_chain_cluster_map,
          root_chain_cluster_edges_map, point_to_cluster_id_map,
          edge_endpoints_array, local_selected_clusters, start_cluster_id,
          root_chain_supernode, root_chain_second_child.name);

      label_points_time += sw_step.elapsed().count();

      if (world.rank() == 0) {
        if (opt.verbose) {
          spdlog::info("   Time (s): {:.3f}", sw_step);
        }
      }
    }

    if (world.rank() == 0) {
      spdlog::info(" Time for this phase (s): {:.3f}", sw_phase);
      if (opt.verbose) {
        spdlog::info(" Phase 3 time breakdown:");
        spdlog::info(
            "   Time to calculate non-root-chain cluster stabilities and "
            "sizes (s): {:.3f}",
            calculate_non_root_chain_size_stability_time);
        spdlog::info(
            "   Time to calculate root-chain cluster stabilities and "
            "sizes (s): {:.3f}",
            calculate_root_chain_size_stability_time);
        spdlog::info("   Time to select flat clusters (s): {:.3f}",
                     select_clusters_time);
        spdlog::info("   Time to assign cluster labels to points (s): {:.3f} ",
                     label_points_time);
      }
      spdlog::info("Total time other than writing output files (s): {:.3f}",
                   sw_clustering);
    }
    world.barrier();

    // Get the height of the dendrogram and cluster hierarchy
    {
      step_timer.reset();
      world.cout0() << "Getting dendrogram and cluster hierarchy heights"
                    << std::endl;

      // // DEBUG
      // //  Print all chains from final round
      // static uint32_t num_final_round_chains;
      // num_final_round_chains = 0;
      // chain_map.for_all(
      //     [](const supernode_t &chain_name, const auto &chain_info) {
      //       if (chain_name.second == final_round) {
      //         // std::cout << chain_name << std::endl;
      //         ++num_final_round_chains;
      //       }
      //     });
      // world.barrier();
      // world.cout0() << "Number of final round chains: "
      //               << ygm::sum(num_final_round_chains, world) << std::endl;
      // world.barrier();

      std::tuple<uint32_t, uint32_t, uint32_t, uint32_t> heights_and_sizes =
          traverse_down_to_get_heights_below_root_chain(
              root_chain_cluster_map, chain_map, leaf_cluster_map,
              root_chain_second_child, root_chain_min_edge_id);

      world.cout0() << "Dendrogram height below root chain: "
                    << std::get<0>(heights_and_sizes) << std::endl;
      world.cout0() << "Dendrogram edges below root chain: "
                    << std::get<1>(heights_and_sizes) << std::endl;
      world.cout0() << "Dendrogram imbalance below root chain: "
                    << static_cast<double>(std::get<0>(heights_and_sizes)) /
                           std::log2(std::get<1>(heights_and_sizes))
                    << std::endl
                    << std::endl;

      id_t     num_edges = edge_endpoints_array.size();
      uint32_t dendrogram_height =
          std::get<0>(heights_and_sizes) + num_root_chain_edges;
      world.cout0() << "Dendrogram height: " << dendrogram_height << std::endl;
      world.cout0() << "Dendrogram edges: " << num_edges << std::endl;
      world.cout0() << "Dendrogram imbalance below root chain: "
                    << static_cast<double>(dendrogram_height) /
                           std::log2(num_edges)
                    << std::endl
                    << std::endl;

      world.cout0() << "Cluster hierarchy heights (all clusters valid or not) "
                       "below root chain: "
                    << std::get<2>(heights_and_sizes) << std::endl;
      world.cout0() << "Number of clusters (valid or not) below root chain: "
                    << std::get<3>(heights_and_sizes) << std::endl;
      world.cout0() << "Cluster hierarchy imbalance below root chain: "
                    << static_cast<double>(std::get<2>(heights_and_sizes)) /
                           std::log2(std::get<3>(heights_and_sizes))
                    << std::endl
                    << std::endl;

      id_t num_clusters = num_root_chain_alpha_edges + leaf_cluster_map.size();
      uint32_t cluster_hierarchy_height =
          std::get<2>(heights_and_sizes) + num_root_chain_alpha_edges;
      world.cout0() << "Cluster hierarchy heights (all clusters valid or not): "
                    << cluster_hierarchy_height << std::endl;
      world.cout0() << "Number of clusters (valid or not): " << num_clusters
                    << std::endl;
      world.cout0() << "Cluster hierarchy imbalance: "
                    << static_cast<double>(cluster_hierarchy_height) /
                           std::log2(num_clusters)
                    << std::endl;

      world.cout0() << "Time to get heights (s): " << step_timer.elapsed()
                    << std::endl
                    << std::endl;
    }

  }  // End phase 3

  // Write point labels to file
  {
    sw_step.reset();

    if (opt.write_metall_output) {
      if (world.rank() == 0) {
        spdlog::info("Writing cluster labels to Metall datastore at: {}",
                     opt.cluster_ids_out_path.string());
      }
      if (opt.write_single_file_output) {
        if (world.rank() == 0) {
          spdlog::info("Writing single-rank Metall output");
        }
        write_cluster_labels_single_pm(point_to_cluster_id_map,
                                       opt.cluster_ids_out_path.string());
      } else {
        if (world.rank() == 0) {
          spdlog::info("Writing distributed Metall output");
        }
        write_cluster_labels_distributed_pm(point_to_cluster_id_map,
                                            opt.cluster_ids_out_path.string());
      }
    } else {
      if (opt.write_single_file_output) {
        if (world.rank() == 0) {
          spdlog::info("Writing single file containing cluster labels to: {}",
                       opt.cluster_ids_out_path.string());
        }
        write_cluster_labels_rank0_txt_file(point_to_cluster_id_map,
                                            opt.cluster_ids_out_path);
      } else {
        int num_files = world.size();
        if (world.rank() == 0) {
          spdlog::info("Writing {} files containing cluster labels to: {}",
                       num_files, opt.cluster_ids_out_path.string());
        }
        write_cluster_labels_one_txt_file_per_rank(point_to_cluster_id_map,
                                                   opt.cluster_ids_out_path);
      }
    }

    id_t num_points_clustered = 0;
    for (const auto &[point_id, cluster_id] : point_to_cluster_id_map) {
      if (cluster_id >= 0) {
        ++num_points_clustered;
      }
    }
    world.barrier();
    id_t total_num_points_clustered = ygm::sum(num_points_clustered, world);
    if (world.rank() == 0) {
      spdlog::info("Number of points clustered: {}",
                   total_num_points_clustered);
      spdlog::info("  Time to write point labels (s): {:.3f}", sw_step);
    }
  }

  if (!opt.cluster_data_out_path.empty()) {
    sw_step.reset();

    int num_files = world.size();
    if (world.rank() == 0) {
      spdlog::info("Writing {} files containing full cluster data to: {}",
                   num_files, opt.cluster_data_out_path.string());
      std::filesystem::create_directories(opt.cluster_data_out_path);
    }
    world.barrier();

    // Output cluster information
    std::string cluster_file_name = std::to_string(world.rank()) + ".csv";
    std::filesystem::path cluster_file_path =
        opt.cluster_data_out_path / cluster_file_name;

    // Write all cluster info valid or invalid
    if (opt.print_everything_for_debug) {
      cluster_file_path = opt.cluster_data_out_path / "valid_and_invalid";
      if (world.rank() == 0) {
        std::filesystem::create_directories(cluster_file_path);
      }
      cluster_file_path = cluster_file_path / cluster_file_name;
      write_all_clusters_to_file_including_invalid_clusters(
          cluster_file_path, root_chain_supernode, root_chain_min_edge_id,
          root_chain_second_child, root_chain_cluster_map, chain_map,
          leaf_cluster_map);
      cluster_file_path = opt.cluster_data_out_path / cluster_file_name;
    }
    world.barrier();

    // YGM map to collect info on valid clusters to write to file
    ygm::container::map<cluster_name_t, full_valid_cluster_info>
        valid_cluster_map(world);

    get_and_keep_valid_clusters_only(valid_cluster_map, root_chain_cluster_map,
                                     chain_map, leaf_cluster_map,
                                     root_chain_supernode);

    id_t num_valid_clusters = valid_cluster_map.size();
    if (world.rank() == 0 && opt.verbose) {
      spdlog::info("  Time to filter and keep valid clusters only(s): {:.3f}",
                   sw_step);
      spdlog::info("  Number of valid cluster extracted {}",
                   num_valid_clusters);
    }
    sw_step.reset();

    get_valid_cluster_parent_child_relations(
        valid_cluster_map, chain_map, leaf_cluster_map, root_chain_supernode);
    world.barrier();

    if (world.rank() == 0 && opt.verbose) {
      spdlog::info(
          "  Time to extract valid clusters and their parent/child "
          "relationships (s): {:.3f}",
          sw_step);
    }
    sw_step.reset();

    id_t total_num_points_clustered =
        write_valid_clusters_to_file(cluster_file_path, valid_cluster_map);
    world.barrier();

    if (world.rank() == 0) {
      spdlog::info("  Sum of sizes of selected clusters: {}",
                   total_num_points_clustered);
      spdlog::info("  Time to write cluster info (s): {:.3f}", sw_step);
    }

    // Get the height of the valid cluster hierarchy
    {
      step_timer.reset();
      world.cout0() << std::endl
                    << "Getting height of the valid cluster hierarchy"
                    << std::endl;

      // Get the name of the top root chain cluster
      static id_t local_top_root_chain_edge_id;
      local_top_root_chain_edge_id = 0;
      valid_cluster_map.for_all(
          [](const cluster_name_t          &cluster_name,
             const full_valid_cluster_info &cluster_info) {
            if ((cluster_name.first == root_chain_supernode) &
                (cluster_name.second > local_top_root_chain_edge_id)) {
              local_top_root_chain_edge_id = cluster_name.second;
            }
          });
      world.barrier();

      id_t top_root_chain_edge_id =
          ygm::max(local_top_root_chain_edge_id, world);
      cluster_name_t top_root_chain_cluster_name =
          std::make_pair(root_chain_supernode, top_root_chain_edge_id);

      uint32_t height = traverse_down_to_get_valid_cluster_hierarchy_height(
          valid_cluster_map, top_root_chain_cluster_name);

      uint64_t num_valid_clusters = valid_cluster_map.size();
      world.cout0() << "Height of valid cluster hierarchy: " << height
                    << std::endl;
      world.cout0() << "Number of valid clusters: " << num_valid_clusters
                    << std::endl;
      world.cout0() << "Valid cluster hierarchy imbalance: "
                    << static_cast<double>(height) /
                           std::log2(num_valid_clusters)
                    << std::endl;

      world.cout0() << "Time to find valid cluster hierarchy height (s): "
                    << step_timer.elapsed() << std::endl
                    << std::endl;
    }
  }

  if (world.rank() == 0) {
    spdlog::info("Total time elapsed (s): {:.3f}", sw_clustering);
  }

  return EXIT_SUCCESS;
}