// Copyright 2023-2026 Lawrence Livermore National Security, LLC and other ClaMS
// Project Developers. See the top-level COPYRIGHT file for details.

// This program evaluates how strongly a k-nearest-neighbor graph (kNNG) agrees
// with clustering result. For each point, it checks whether its nearest k
// neighbors belong to the same cluster as the point itself. It reports the
// correlation rate for each k, which is the fraction of neighbors that are in
// the same cluster as the point. A high correlation rate indicates that the
// clustering result is consistent with the local neighborhood structure of the
// data.
//
// Input paths (-g and -c) may name a file or a directory of files in the same
// format. Each kNNG record normally uses two whitespace-separated lines:
//   point_id neighbor_id_1 neighbor_id_2 ...
//   0        distance_1    distance_2    ...
// The leading distance is a placeholder for the point itself; neighbor order
// determines which neighbor is counted at each k.
// With -N, the kNNG has only the ID line for each point, with no distance line.
//
// Each clusters file contains one "point_id cluster_id" pair per line. A line
// beginning with '#' is a comment, and cluster ID -1 denotes a noise point.

#include <getopt.h>
#include <unistd.h>

#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#include <spdlog/spdlog.h>
#include <spdlog/stopwatch.h>
#include <boost/unordered/unordered_flat_map.hpp>

#include "../common.hpp"
#include "../details/shm_graph.hpp"

void print_usage(std::ostream &out, const char *program) {
  out << "Usage: " << program << " -g KNNG -c CLUSTERS [-k MAX_K] [-N]\n"
      << "Evaluate how often a point and its nearest neighbors share a "
         "cluster.\n"
      << "  -g PATH  kNNG file or directory\n"
      << "  -c PATH  Cluster IDs file or directory (point_id cluster_id per "
         "line)\n"
      << "  -k NUM   Maximum number of neighbors to evaluate (default: 100)\n"
      << "  -N       kNNG contains only point and neighbor IDs, without "
         "distance lines\n"
      << "  -h, --help  Show this help message\n";
}

bool parse_option(int argc, char *argv[],
                  std::filesystem::path &input_knng_path,
                  std::filesystem::path &input_clusters_path, size_t &max_k,
                  bool &no_distance) {
  input_knng_path.clear();

  const option long_options[] = {
      {"help", no_argument, nullptr, 'h'},
      {nullptr, 0, nullptr, 0},
  };
  int opt;
  while ((opt = ::getopt_long(argc, argv, "g:c:k:Nh", long_options, nullptr)) !=
         -1) {
    switch (opt) {
      case 'g': {
        input_knng_path = std::filesystem::path(optarg);
        break;
      }
      case 'c': {
        input_clusters_path = std::filesystem::path(optarg);
        break;
      }
      case 'k': {
        max_k = std::stoul(optarg);
        break;
      }
      case 'N': {
        no_distance = true;
        break;
      }
      case 'h': {
        print_usage(std::cout, argv[0]);
        std::exit(EXIT_SUCCESS);
      }
      default: {
        std::cerr << "Unknown option: " << opt << std::endl;
        return false;
      }
    }
  }

  if (input_knng_path.empty()) {
    std::cerr << "No input kNNG path is specified" << std::endl;
    return false;
  }

  if (input_clusters_path.empty()) {
    std::cerr << "No input clusters path is specified" << std::endl;
    return false;
  }

  return true;
}

int main(int argc, char *argv[]) {
  std::filesystem::path input_knng_path;
  std::filesystem::path input_clusters_path;
  size_t                max_k       = 100;  // default value
  bool                  no_distance = false;

  if (!parse_option(argc, argv, input_knng_path, input_clusters_path, max_k,
                    no_distance)) {
    return EXIT_FAILURE;
  }

  const auto knng_files = clams::find_files(input_knng_path);

  clams::shm_graph_t graph;

  std::cout << "\nRead knng" << std::endl;
  clams::read_knng(knng_files, graph, !no_distance);
  std::cout << "#of points: " << graph.num_keys() << std::endl;
  std::cout << "#of neighbors: " << graph.num_values() << std::endl;

  size_t            max_n_neighbors = 0;
  std::vector<id_t> point_ids;
  point_ids.reserve(graph.num_keys());
  for (auto itr = graph.keys_begin(); itr != graph.keys_end(); ++itr) {
    point_ids.push_back(itr->first);
    max_n_neighbors = std::max(max_n_neighbors, graph.num_values(itr->first));
  }
  std::cout << "Max neighbor size in kNNG: " << max_n_neighbors << std::endl;

  std::cout << "\nRead cluster IDs" << std::endl;
  clams::pm_point_to_cluster_id_map_t cluster_id_table;
  {
    const auto files = clams::find_files(input_clusters_path);
    const auto n_threads =
        std::min<size_t>(files.size(), std::thread::hardware_concurrency());
    clams::read_cluster_ids(files, cluster_id_table, n_threads);
  }
  std::cout << "#of points with clusters: " << cluster_id_table.size()
            << std::endl;
  const auto &cluster_ids = cluster_id_table;

  size_t n_neighbors_with_same_cluster      = 0;
  size_t n_neighbors_with_different_cluster = 0;
  size_t n_missing_neighbors                = 0;
  size_t n_missing_cluster_ids              = 0;
  size_t n_noise_cluster_points             = 0;
  std::cout << "k\tsame_cluster\tdifferent_cluster\tcorrelation_rate(%)\t"
               "noise_points\tmissing_neighbors\tmissing_cluster_ids"
            << std::endl;
  for (size_t k = 0; k < std::min<size_t>(max_n_neighbors, max_k); ++k) {
    OMP_DIRECTIVE(parallel for reduction(+ : n_neighbors_with_same_cluster, n_neighbors_with_different_cluster, n_missing_neighbors, n_missing_cluster_ids, n_noise_cluster_points))
    for (size_t pi = 0; pi < point_ids.size(); ++pi) {
      const auto pid = point_ids[pi];
      if (graph.num_values(pid) <= k) {
        ++n_missing_neighbors;
        continue;
      }

      const auto neighbor_id          = (graph.values_begin(pid) + k)->first;
      const auto point_cluster_itr    = cluster_ids.find(pid);
      const auto neighbor_cluster_itr = cluster_ids.find(neighbor_id);
      if (point_cluster_itr == cluster_ids.end() ||
          neighbor_cluster_itr == cluster_ids.end()) {
        ++n_missing_cluster_ids;
        continue;
      }
      const auto point_cluster_id    = point_cluster_itr->second;
      const auto neighbor_cluster_id = neighbor_cluster_itr->second;
      if (point_cluster_id == clams::k_noise_cluster_id ||
          neighbor_cluster_id == clams::k_noise_cluster_id) {
        ++n_noise_cluster_points;
        continue;
      }

      if (point_cluster_itr->second == neighbor_cluster_itr->second) {
        ++n_neighbors_with_same_cluster;
        continue;
      } else {
        ++n_neighbors_with_different_cluster;
        continue;
      }
      // Unexpected case: should not reach here due to the above conditions
      std::cerr << "Unexpected case for point " << pid << " and neighbor "
                << neighbor_id << " point_cluster_id: " << point_cluster_id
                << " neighbor_cluster_id: " << neighbor_cluster_id << std::endl;
    }
    // Show statistics for each k
    const auto n_neighbors_with_clusters =
        n_neighbors_with_same_cluster + n_neighbors_with_different_cluster;
    const auto correlation_rate =
        n_neighbors_with_clusters == 0
            ? 0.0
            : static_cast<double>(n_neighbors_with_same_cluster) /
                  n_neighbors_with_clusters;
    std::cout << k + 1 << "\t" << n_neighbors_with_same_cluster << "\t"
              << n_neighbors_with_different_cluster << "\t"
              << correlation_rate * 100.0 << "\t" << n_noise_cluster_points
              << "\t" << n_missing_neighbors << "\t" << n_missing_cluster_ids
              << std::endl;
  }

  return EXIT_SUCCESS;
}
