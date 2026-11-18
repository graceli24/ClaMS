// Copyright 2023-2026 Lawrence Livermore National Security, LLC and other ClaMS
// Project Developers. See the top-level COPYRIGHT file for details.

#include <algorithm>
#include <iterator>
#include <vector>
#define CLAMS_USE_SALTATLAS

#include <unistd.h>

#include <filesystem>
#include <iostream>

#include <boost/unordered/unordered_flat_map.hpp>
#include <boost/unordered/unordered_flat_set.hpp>
#include <metall/utility/metall_mpi_adaptor.hpp>
#include <ygm/comm.hpp>
#include <ygm/container/bag.hpp>
#include <ygm/container/disjoint_set.hpp>
#include <ygm/container/map.hpp>
#include <ygm/utility/timer.hpp>

#include "../src/common.hpp"
#include "../src/mfc/mfc.h"
#include "anarci_common.hpp"

/*
Hash function for std::pair
Syntax taken from: https://lists.isocpp.org/std-discussion/2020/12/0937.php
Using boost's hash_combine:
https://www.boost.org/doc/libs/1_51_0/doc/html/hash/combine.html

*/
namespace std {
template <typename T1, typename T2>
struct hash<pair<T1, T2>> {
  size_t operator()(const pair<T1, T2> &input_pair) const {
    size_t seed = 0;
    boost::hash_combine(seed, input_pair.first);
    boost::hash_combine(seed, input_pair.second);
    return seed;
  }
};
}  // namespace std

namespace cls = clams;
using edge_t  = std::tuple<cls::id_t, cls::id_t, cls::distance_t>;
// using point_t        = saltatlas::pm_feature_vector<amino_acid_t>;
// using dist_pm_knng_t = cls::dist_pm_knng<cls::id_t, point_t,
// cls::distance_t>;
using point_t        = cls::point_t;
using dist_pm_knng_t = cls::dist_pm_knng_t;

// Translates id_t to MPI type
MPI_Datatype mpi_id_type() {
  if constexpr (std::is_same_v<cls::id_t, uint32_t>) {
    return MPI_UINT32_T;
  } else if constexpr (std::is_same_v<cls::id_t, uint64_t>) {
    return MPI_UINT64_T;
  } else {
    static_assert(std::is_same_v<cls::id_t, uint32_t> ||
                      std::is_same_v<cls::id_t, uint64_t>,
                  "id_t must be uint32_t or uint64_t");
  }
}

// Translates distance_t to MPI type
MPI_Datatype mpi_distance_type() {
  if constexpr (std::is_same_v<cls::distance_t, float>) {
    return MPI_FLOAT;
  } else if constexpr (std::is_same_v<cls::distance_t, double>) {
    return MPI_DOUBLE;
  } else {
    static_assert(std::is_same_v<cls::distance_t, float> ||
                      std::is_same_v<cls::distance_t, double>,
                  "distance_t must be float or double");
  }
}

struct option_t {
  std::filesystem::path pm_knng_datastore_path;
  std::string           bridge_edge_output_file;
  std::filesystem::path component_size_dump_file;
  float                 lcc_sample_fraction          = 1.0;
  bool                  skip_small_component_bridges = false;
};

void show_usage(const char *prog_name) {
  std::cout << "Usage: " << prog_name
            << "  -d <pm_knng_datastore_path> [-b "
               "<bridge_edge_output_file>] [-c <component_size_dump_file>] "
               "[sampling options]"
            << std::endl;
  std::cout << "  -d <path>: Path to the distributed PM kNNG datastore."
            << std::endl;
  std::cout << "  -b <path>: (Optional) File to dump the bridge edges."
            << std::endl;
  std::cout << "  -s <float>: (Optional) Sample the largest connected "
               "component to only consider s fraction of points. Requires "
               "0 <= s <= 1 and if no valid is s provided, defaults to "
               "s = 1, no sampling of the LCC. If s = 0, then we sample "
               "a single representative from the LCC."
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

  while ((n = getopt(argc, argv, "d:s:f:b:c:rxH")) != -1) {
    switch (n) {
      case 'd':
        opt.pm_knng_datastore_path = std::filesystem::path(optarg);
        break;

      case 's':
        opt.lcc_sample_fraction = std::stof(optarg);
        break;

      case 'b':
        opt.bridge_edge_output_file = optarg;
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
  if ((opt.lcc_sample_fraction < 0) | (opt.lcc_sample_fraction > 1)) {
    std::cerr << "Provided LCC sample fraction " << opt.lcc_sample_fraction
              << " is not between 0 and 1. Defaulting to 1 and not "
                 "sampling the LCC."
              << std::endl;
    opt.lcc_sample_fraction = 1.0;
  }

  return true;
}

template <typename point_t>
const std::pair<int, int> get_new_owner(const point_t &point,
                                        const int      original_comm_size,
                                        const int      new_comm_size) {
  const int original_owner =
      cls::dist_pm_knng_t::get_owner(point, original_comm_size);
  const int new_owner   = original_owner % new_comm_size;
  const int local_index = original_owner / new_comm_size;
  return {new_owner, local_index};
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

  comm.cout0() << "PM datastore path\t" << opt.pm_knng_datastore_path
               << std::endl;

  ygm::utility::timer root_timer;
  ygm::utility::timer step_timer;

  {
    step_timer.reset();
    const auto local_paths = cls::dist_pm_knng_t::get_local_datastore_paths(
        opt.pm_knng_datastore_path, comm.get_mpi_comm());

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
    comm.cout0() << "Opened PM datastores" << std::endl;
    std::cout.flush();

    ygm::utility::timer cc_timer;

    ygm::container::disjoint_set<cls::id_t> disjoint_set(comm);
    for (auto &local_manager : local_managers) {
      auto *knng = cls::dist_pm_knng_t::find_knng(local_manager);
      if (!knng) {
        comm.cerr() << "Failed to find kNNG" << std::endl;
        MPI_Abort(comm.get_mpi_comm(), EXIT_FAILURE);
      }

      for (const auto &[source, neighbors] : *knng) {
        for (const auto &neighbor : neighbors) {
          disjoint_set.async_union(source, neighbor.id);
        }
      }
    }
    comm.barrier();
    comm.cout0() << "Finished reading kNNGs" << std::endl;
    comm.cout0() << "  Time to read points and add to disjoint set (s): "
                 << step_timer.elapsed() << std::endl;
    step_timer.reset();

    disjoint_set.all_compress();
    comm.cout0() << "Num sets in disjoint set: " << disjoint_set.num_sets()
                 << std::endl;  // debug

    std::set<cls::id_t> rep_set;
    disjoint_set.for_all([&]([[maybe_unused]] const auto &p, const auto &rep) {
      rep_set.insert(rep);
    });
    rep_set = ygm::all_reduce(
        rep_set,
        [](std::set<cls::id_t> a, std::set<cls::id_t> b) {
          std::set<cls::id_t> res;
          std::set_union(a.begin(), a.end(), b.begin(), b.end(),
                         std::inserter(res, res.end()));
          return res;
        },
        comm);

    comm.cout0()
        << "  Time compress disjoint set and get reps on all ranks (s): "
        << step_timer.elapsed() << std::endl;
    step_timer.reset();

    std::vector<
        std::shared_ptr<ygm::container::bag<std::pair<cls::id_t, point_t>>>>
        bags;
    std::map<cls::id_t, std::shared_ptr<
                            ygm::container::bag<std::pair<cls::id_t, point_t>>>>
                                                                     bag_map;
    static std::map<cls::id_t, std::shared_ptr<ygm::container::bag<
                                   std::pair<cls::id_t, point_t>>>> *s_bag_map;
    s_bag_map = &bag_map;

    bags.reserve(rep_set.size());
    for (auto &rep : rep_set) {
      bags.emplace_back(
          new ygm::container::bag<std::pair<cls::id_t, point_t>>(comm));
      bag_map.emplace(rep, bags.back());
    }

    static std::vector<cls::dist_pm_knng_t::point_store_type *> pstores;
    for (auto &local_manager : local_managers) {
      auto *pstore = cls::dist_pm_knng_t::find_point_store(local_manager);
      if (!pstore) {
        comm.cerr() << "Failed to find point store" << std::endl;
        MPI_Abort(comm.get_mpi_comm(), EXIT_FAILURE);
      }
      pstores.push_back(pstore);
    }

    const int original_comm_size = static_cast<int>(local_paths.size());
    disjoint_set.for_all([&](const auto &p, const auto &rep) {
      const auto [new_owner, local_index] =
          get_new_owner(p, original_comm_size, comm_size);
      comm.async(
          new_owner,
          [](const int local_index, cls::id_t p, cls::id_t rep) {
            auto point = pstores[local_index]->find(p);
            if (point == pstores[local_index]->end()) {
              std::cerr << "Cannot find point for ID: " << p << std::endl;
              std::abort();
            }
            // A copy of the PM vector retains its Metall allocator, which
            // cannot allocate when the datastore is open read only.
            point_t heap_point(point->second.begin(), point->second.end());
            s_bag_map->at(rep)->local_insert({p, std::move(heap_point)});
          },
          local_index, p, rep);
    });
    comm.barrier();

    comm.cout0() << "  Time to add points to correct component bag (s): "
                 << step_timer.elapsed() << std::endl;
    step_timer.reset();

    for (auto &b : bags) {
      if (b->size() > (size_t)comm.size()) b->rebalance();
    }

    comm.cout0() << "  Time to rebalance bags (s): " << step_timer.elapsed()
                 << std::endl;

    static cls::id_t num_components;
    num_components = bags.size();
    comm.cout0() << "CC took (s): " << cc_timer.elapsed() << std::endl;
    comm.cout0() << "#of CCs: " << bags.size() << std::endl;
    step_timer.reset();

    // Get the LCC component id and size on all ranks
    cls::id_t lcc_component_id = 0;
    size_t    lcc_size         = 0;
    {
      cls::id_t i = 0;
      for (auto &b : bags) {
        size_t size = b->size();
        if (size > lcc_size) {
          lcc_size         = size;
          lcc_component_id = i;
        }
        ++i;
      }
      comm.barrier();
    }
    comm.cout0() << "Largest connected component (LCC) size: " << lcc_size
                 << std::endl;

    // Write component sizes to file
    if (!opt.component_size_dump_file.empty()) {
      step_timer.reset();

      comm.cout0() << "Getting component sizes" << std::endl;
      // (Component id, component size)
      static std::vector<std::pair<cls::id_t, cls::id_t>> all_component_sizes;
      cls::id_t                                           i = 0;
      for (auto &b : bags) {
        size_t size = b->size();
        if (comm.rank() == 0) {
          std::pair<cls::id_t, cls::id_t> component_info{i, size};
          all_component_sizes.push_back(component_info);
        }
        ++i;
      }
      comm.barrier();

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
          ofs << "component_id,size\n";
          for (const auto &row : all_component_sizes) {
            ofs << row.first << "," << row.second << "\n";
          }
          ofs.flush();
          ofs.close();
        }
      }

      comm.barrier();
      comm.cout0() << "  Writing CC sizes to file took (s): "
                   << step_timer.elapsed() << std::endl;
    }

    // Sample from the LCC if needed
    if ((0 < opt.lcc_sample_fraction) & (opt.lcc_sample_fraction < 1.0) &
        (lcc_size > comm.size())) {
      ygm::utility::timer sample_lcc_timer;
      comm.cout0() << "Sampling from the LCC. Sample fraction: "
                   << opt.lcc_sample_fraction << std::endl;

      // Get which point indicies in the component to sample
      uint64_t num_samples =
          static_cast<uint64_t>(std::ceil(opt.lcc_sample_fraction * lcc_size));
      std::vector<uint64_t> idxs(num_samples);
      comm.cout0() << "Number of samples: " << num_samples << std::endl;

      if (comm.rank() == 0) {
        // Create a vector with index from 0 to (lcc_size - 1)
        idxs.resize(lcc_size);
        std::iota(idxs.begin(), idxs.end(), 0);

        // Partial Fischer Yates shuffle
        uint64_t                   seed = std::random_device{}();
        std::default_random_engine random(seed);
        for (int64_t i = 0; i < num_samples; ++i) {
          std::uniform_int_distribution<int64_t> dist(i, lcc_size);
          int64_t                                j = dist(random);
          std::swap(idxs[i], idxs[j]);
        }

        idxs.resize(num_samples);
      }
      MPI_Bcast(idxs.data(), num_samples, MPI_UINT64_T, 0, comm.get_mpi_comm());

      // Get the prefix sum of local LCC size
      uint64_t local_lcc_size = bags[lcc_component_id]->local_size();
      uint64_t prefix_sum     = 0;
      MPI_Exscan(&local_lcc_size, &prefix_sum, 1, MPI_UINT64_T, MPI_SUM,
                 comm.get_mpi_comm());
      if (comm.rank() == 0) {
        prefix_sum = 0;
      }

      // Give every rank vector of all consecutive prefix sums
      std::vector<uint64_t> prefix_sums(comm.size());
      MPI_Allgather(&prefix_sum, 1, MPI_UINT64_T, prefix_sums.data(), 1,
                    MPI_UINT64_T, comm.get_mpi_comm());
      // Append the lcc size as the last entry to prefix sums
      prefix_sums.push_back(lcc_size);

      // Get the sampled points on each rank
      std::vector<std::pair<cls::id_t, point_t>> sampled_points;
      int                                        rank = comm.rank();
      auto local_lcc_begin = bags[lcc_component_id]->local_begin();
      for (uint64_t &idx : idxs) {
        if ((prefix_sums.at(rank) <= idx) & (idx < prefix_sums.at(rank + 1))) {
          uint64_t local_idx = idx - prefix_sums.at(rank);
          sampled_points.push_back(*std::next(local_lcc_begin, local_idx));
        }
      }
      comm.barrier();

      // Clear the old LCC component bag, insert the sampled component points
      // and rebalance
      bags[lcc_component_id]->clear();
      for (auto &item : sampled_points) {
        bags[lcc_component_id]->local_insert(item);
      }
      comm.barrier();
      if (bags[lcc_component_id]->size() > comm.size()) {
        bags[lcc_component_id]->rebalance();
      }

      comm.cout0() << "Time to sample LCC (s): " << sample_lcc_timer.elapsed()
                   << std::endl;
    }

    comm.cout0() << "Finding bridge edges" << std::endl;

    // Find bridge edges
    ygm::utility::timer connect_timer;

    // YGM map of (component id i, component id j) -> best bridge edge (point
    // id, point id, distance)
    ygm::container::map<std::pair<cls::id_t, cls::id_t>, edge_t>
        bridge_edge_map(
            comm,
            std::make_tuple(0, 0, std::numeric_limits<cls::distance_t>::max()));
    {
      ygm::utility::timer step_timer;

      std::vector<std::pair<cls::id_t, point_t>> reps;
      reps.resize(num_components);

      // Choose a single rep from each component
      {
        uint64_t seed;
        if (comm.rank0()) {
          seed = std::random_device{}();
        }

        std::vector<uint64_t> bag_sizes;
        std::vector<uint64_t> bag_local_sizes;
        std::vector<uint64_t> bag_prefix_sum;

        bag_sizes.reserve(num_components);
        bag_local_sizes.reserve(num_components);
        bag_prefix_sum.reserve(num_components);

        for (auto &c : bags) {
          bag_sizes.push_back(c->local_size());
          bag_local_sizes.push_back(c->local_size());
          bag_prefix_sum.push_back(c->local_size());
        }

        MPI_Request req[3];
        MPI_Status  stat[3];

        static std::vector<std::pair<cls::id_t, point_t>> *s_reps;
        s_reps = &reps;

        YGM_ASSERT_MPI(MPI_Ibcast(&seed, 1, MPI_UINT64_T, 0,
                                  comm.get_mpi_comm(), req + 0));
        YGM_ASSERT_MPI(MPI_Iallreduce(MPI_IN_PLACE, bag_sizes.data(),
                                      num_components, MPI_UINT64_T, MPI_SUM,
                                      comm.get_mpi_comm(), req + 1));
        YGM_ASSERT_MPI(MPI_Iscan(MPI_IN_PLACE, bag_prefix_sum.data(),
                                 num_components, MPI_UINT64_T, MPI_SUM,
                                 comm.get_mpi_comm(), req + 2));
        YGM_ASSERT_MPI(MPI_Waitall(3, req, stat));

        std::default_random_engine random(seed);

        for (cls::id_t i = 0; i < num_components; i++) {
          cls::id_t chosen_element = std::uniform_int_distribution<ssize_t>{
              0, static_cast<long>(bag_sizes[i] - 1)}(random);
          if (chosen_element < (bag_prefix_sum[i] - bag_local_sizes[i]))
            continue;
          chosen_element -= (bag_prefix_sum[i] - bag_local_sizes[i]);
          if (chosen_element >= bag_local_sizes[i]) continue;

          std::pair<cls::id_t, point_t> element =
              *std::next(bags[i]->local_begin(), chosen_element);
          reps[i] = element;

          comm.async_bcast(
              [](auto element, size_t pos) { (*s_reps)[pos] = element; },
              element, i);
        }

        comm.barrier();
      }
      comm.cout0() << "Got random rep for each component. Time (s): "
                   << step_timer.elapsed() << std::endl;  // debug
      step_timer.reset();

      // Since we're only doing rep distances, clear the other component bags
      for (cls::id_t i = 0; i < num_components; i++) {
        if (i == lcc_component_id) {
          continue;
        };
        bags[i]->clear();
      }
      comm.barrier();

      // comm.cout0() << "  Cleared small-component bags. Time (s): "
      //              << step_timer.elapsed() << std::endl;  // debug
      // step_timer.reset();

      // Get the best bridge edge from each small component rep to the (sampled)
      // LCC
      for (cls::id_t i = 0; i < num_components; i++) {
        if (i == lcc_component_id) {
          continue;
        }

        // If we just consider the LCC rep, then no need to do multiple distance
        // checks, just get each edge from LCC rep to small component rep
        if (opt.lcc_sample_fraction == 0) {
          auto d = anarci_substitution_distance(reps[lcc_component_id].second,
                                                reps[i].second);
          std::pair<cls::id_t, cls::id_t> component_pair{
              std::min(i, lcc_component_id), std::max(i, lcc_component_id)};
          bridge_edge_map.async_insert(
              component_pair,
              std::make_tuple(reps[i].first, reps[lcc_component_id].first, d));
        }

        // Otherwise, find the best bridge edge between each small component rep
        // and the (sampled) LCC
        else {
          cls::distance_t min_dist =
              std::numeric_limits<cls::distance_t>::max();

          cls::id_t best_point_id_lcc = 0;
          cls::id_t point_id_i        = reps[i].first;
          point_t   point_i           = reps[i].second;

          for (auto ite = bags[lcc_component_id]->local_begin();
               ite != bags[lcc_component_id]->local_end(); ite++) {
            auto d = anarci_substitution_distance(point_i, (*ite).second);
            if (d < min_dist) {
              min_dist          = d;
              best_point_id_lcc = (*ite).first;
            }
          }

          // See if the local best bridge edge is better than the global one
          // stored for this pair of small component and lcc. Always store
          // component pairs as (smaller id, larger id)
          std::pair<cls::id_t, cls::id_t> component_pair{
              std::min(i, lcc_component_id), std::max(i, lcc_component_id)};
          edge_t local_best_bridge_edge{point_id_i, best_point_id_lcc,
                                        min_dist};
          bridge_edge_map.async_visit(
              component_pair,
              [](const std::pair<cls::id_t, cls::id_t> &pair_name,
                 edge_t &best_bridge_edge, const edge_t &new_bridge_edge) {
                if (std::get<2>(new_bridge_edge) <
                    std::get<2>(best_bridge_edge)) {
                  best_bridge_edge = new_bridge_edge;
                }
              },
              local_best_bridge_edge);
        }
      }

      comm.cout0() << "Done getting bridge edges between small components and "
                      "LCC. Time (s): "
                   << step_timer.elapsed() << std::endl;
      step_timer.reset();

      if (!opt.skip_small_component_bridges) {
        // Make a local copy of weight of the best bridge edges to the LCC
        std::vector<cls::distance_t> dist_to_lcc_vector(num_components);
        for (const auto &[component_pair, bridge_edge] : bridge_edge_map) {
          cls::id_t small_component_id = component_pair.first;
          if (component_pair.first == lcc_component_id) {
            small_component_id = component_pair.second;
          }
          dist_to_lcc_vector.at(small_component_id) = std::get<2>(bridge_edge);
        }
        comm.barrier();
        MPI_Allreduce(MPI_IN_PLACE, dist_to_lcc_vector.data(), num_components,
                      mpi_distance_type(), MPI_MAX, comm.get_mpi_comm());

        // Loop over every ordered pair of small components and check the rep
        // bridge edge - only store these best bridge edges if they have
        // distance
        // <= the better of the two small component bridge edges to the LCC
        for (cls::id_t i = 0; i < num_components; i++) {
          if ((i != lcc_component_id) & (i % comm.size() == comm.rank())) {
            for (cls::id_t j = 0; j < num_components; j++) {
              if ((i == j) | (j == lcc_component_id)) {
                continue;
              }

              cls::id_t point_id_i = reps[i].first;
              point_t   point_i    = reps[i].second;
              cls::id_t point_id_j = reps[j].first;
              point_t   point_j    = reps[j].second;

              cls::distance_t rep_dist =
                  anarci_substitution_distance(point_i, point_j);

              // See if the local best bridge edge is better than the global one
              // stored for this component pair - Only consider this bridge edge
              // if has distance smaller than at least one of the LCC bridge
              // edges for this component pair
              if ((rep_dist <= dist_to_lcc_vector.at(i)) |
                  (rep_dist <= dist_to_lcc_vector.at(j))) {
                std::pair<cls::id_t, cls::id_t> component_pair{std::min(i, j),
                                                               std::max(i, j)};
                edge_t bridge_edge{point_id_i, point_id_j, rep_dist};
                bridge_edge_map.async_insert(component_pair, bridge_edge);
              }
            }
          }
        }
        comm.barrier();

        comm.cout0() << "Done getting bridge edges between all small "
                        "components. Time (s): "
                     << step_timer.elapsed() << std::endl;
      }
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

    // if (!opt.bridge_edge_output_file.empty()) {
    //   // Extract bridge edges on this rank
    //   std::vector<edge_t> local_bridge_edges;
    //   local_bridge_edges.reserve(bridge_edge_map.local_size());
    //   for (const auto &[component_pair, bridge_edge] : bridge_edge_map) {
    //     local_bridge_edges.push_back(bridge_edge);
    //   }
    //   comm.barrier();

    //   std::ofstream ofs;
    //   if (comm.rank() == 0) {
    //     ofs.open(opt.bridge_edge_output_file);
    //     if (!ofs.is_open()) {
    //       std::cerr << "Failed to open bridge edge output file: "
    //                 << opt.bridge_edge_output_file << std::endl;
    //       MPI_Abort(comm.get_mpi_comm(), EXIT_FAILURE);
    //     }
    //   }
    //   for (auto &edge : local_bridge_edges) {
    //     comm.async(
    //         0,
    //         [&](const cls::id_t a, const cls::id_t b, const cls::distance_t
    //         d) {
    //           ofs << a << " " << b << " " << d << "\n";
    //         },
    //         std::get<0>(edge), std::get<1>(edge), std::get<2>(edge));
    //   }
    //   comm.barrier();
    //   ofs.close();
    //   if (comm.rank() == 0 && !ofs) {
    //     std::cerr << "Failed to write to bridge edge output file: "
    //               << opt.bridge_edge_output_file << std::endl;
    //     MPI_Abort(comm.get_mpi_comm(), EXIT_FAILURE);
    //   }
    // }
    // comm.cout0() << "Wrote bridge edges to " << opt.bridge_edge_output_file
    //              << std::endl;
    // comm.cf_barrier();

    // // Add the bridge edges found to the knng
    // for (auto &[component_pair, bridge_edge] : bridge_edge_map) {
    //   comm.async(
    //       dist_pm_knng_t::get_owner(std::get<0>(bridge_edge), comm.size()),
    //       [](cls::id_t a, cls::id_t b, cls::distance_t dist) {
    //         knng[a].emplace_back(b, dist);
    //       },
    //       std::get<0>(bridge_edge), std::get<1>(bridge_edge),
    //       std::get<2>(bridge_edge));
    // }
    // comm.barrier();

    comm.cout0() << "Number of bridge edges: " << bridge_edge_map.size()
                 << std::endl;
    comm.cout0() << "Connecting CCs with bridge edges took (s): "
                 << connect_timer.elapsed() << std::endl;
    comm.cout0() << "Entire algorithm took (s): " << root_timer.elapsed()
                 << std::endl;
  }
  comm.cout0() << "Done" << std::endl;

  return EXIT_SUCCESS;
}
