// Copyright 2023-2026 Lawrence Livermore National Security, LLC and other ClaMS
// Project Developers. See the top-level COPYRIGHT file for details.

#define CLAMS_USE_SALTATLAS

#include <unistd.h>
#include <algorithm>
#include <filesystem>
#include <iostream>
#include <iterator>
#include <type_traits>
#include <vector>

#include <boost/type_index.hpp>

#include <boost/unordered/unordered_flat_map.hpp>
#include <boost/unordered/unordered_flat_set.hpp>
#include <metall/utility/metall_mpi_adaptor.hpp>
#include <ygm/comm.hpp>
#include <ygm/container/bag.hpp>
#include <ygm/container/disjoint_set.hpp>
#include <ygm/container/map.hpp>
#include <ygm/utility/timer.hpp>

#include "../src/common.hpp"
// #include "../src/mfc/mfc.h"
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

// using fe_t           = amino_acid_t;
// using point_t        = saltatlas::pm_feature_vector<amino_acid_t>;
// using dist_pm_knng_t = cls::dist_pm_knng<cls::id_t, point_t,
// cls::distance_t>;
using fe_t           = cls::fe_t;
using point_t        = cls::point_t;
using dist_pm_knng_t = cls::dist_pm_knng_t;
using pstore_t =
    cls::dist_pm_knng<cls::id_t, point_t, cls::distance_t>::point_store_type;

struct option_t {
  std::filesystem::path pm_knng_datastore_path;
  std::string           bridge_edge_output_file;
  std::filesystem::path component_size_dump_file;
  float                 lcc_sample_fraction          = 1.0;
  bool                  skip_small_component_bridges = false;
};

void show_usage(const char *prog_name) {
  std::cout << "Usage: " << prog_name
            << "  -d <pm_knng_datastore_path> -b "
               "<bridge_edge_output_file> [-c <component_size_dump_file>] "
               "[sampling options]"
            << std::endl;
  std::cout << "  -d <path>: Path to the distributed PM kNNG datastore."
            << std::endl;
  std::cout << "  -b <path>: Path to text file to write the bridge edges."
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
  if (opt.bridge_edge_output_file.empty()) {
    std::cerr << "Warning! Bridge edge output path (-b) not provided"
              << std::endl;
    // return false;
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

template <typename T, typename... Ts>
inline constexpr bool is_one_of_v = (std::is_same_v<T, Ts> || ...);

// Translates id_t to MPI type
MPI_Datatype mpi_id_type() {
  if constexpr (std::is_same_v<cls::id_t, uint32_t>) {
    return MPI_UINT32_T;
  } else if constexpr (std::is_same_v<cls::id_t, uint64_t>) {
    return MPI_UINT64_T;
  } else {
    static_assert(is_one_of_v<cls::id_t, uint32_t, uint64_t>,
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
    static_assert(is_one_of_v<cls::distance_t, float, double>,
                  "distance_t must be float or double");
  }
}

// Translates point feature fe_t to MPI type
MPI_Datatype mpi_fe_type() {
  if constexpr (std::is_same_v<fe_t, float>) {
    return MPI_FLOAT;
  } else if constexpr (std::is_same_v<fe_t, double>) {
    return MPI_DOUBLE;
  } else if constexpr (std::is_same_v<fe_t, bool>) {
    return MPI_C_BOOL;
  } else if constexpr (std::is_same_v<fe_t, char>) {
    return MPI_CHAR;
  } else if constexpr (std::is_same_v<fe_t, uint8_t>) {
    return MPI_UINT8_T;
  } else if constexpr (std::is_same_v<fe_t, int8_t>) {
    return MPI_INT8_T;
  } else if constexpr (std::is_same_v<fe_t, uint16_t>) {
    return MPI_UINT16_T;
  } else if constexpr (std::is_same_v<fe_t, int16_t>) {
    return MPI_INT16_T;
  } else if constexpr (std::is_same_v<fe_t, uint32_t>) {
    return MPI_UINT32_T;
  } else if constexpr (std::is_same_v<fe_t, int32_t>) {
    return MPI_INT32_T;
  } else if constexpr (std::is_same_v<fe_t, uint64_t>) {
    return MPI_UINT64_T;
  } else if constexpr (std::is_same_v<fe_t, int64_t>) {
    return MPI_INT64_T;
  } else {
    static_assert(
        is_one_of_v<fe_t, float, double, bool, char, uint8_t, int8_t, uint16_t,
                    int16_t, uint32_t, int32_t, uint64_t, int64_t>,
        "fe_t is not one of the valid types considered");
  }
}

// Get new owner rank if input data MPI ranks is different from ranks when
// running this program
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

// Get connected components
void get_connected_components(
    ygm::container::disjoint_set<cls::id_t> &disjoint_set,
    std::vector<uint64_t>                   &component_sizes,
    std::vector<std::vector<cls::id_t>>     &local_component_members,
    std::vector<cls::id_t>                  &local_lcc_members) {
  ygm::comm          &comm = disjoint_set.comm();
  ygm::utility::timer step_timer;

  disjoint_set.all_compress();

  std::map<cls::id_t, uint64_t> local_component_size_map;
  disjoint_set.for_all([&local_component_size_map](
                           [[maybe_unused]] const auto &p, const auto &rep) {
    ++local_component_size_map[rep];
  });
  std::map<cls::id_t, uint64_t> component_size_map = ygm::all_reduce(
      local_component_size_map,
      [](std::map<cls::id_t, uint64_t> &a, std::map<cls::id_t, uint64_t> &b) {
        std::map<cls::id_t, uint64_t> result = a;
        for (auto &[key, value] : b) {
          result[key] += value;
        }
        return result;
      },
      comm);
  comm.barrier();
  uint64_t num_components = component_size_map.size();

  comm.cout0() << "  Time to compress disjoint set and get disjoint set reps "
                  "and component sizes on all ranks (s): "
               << step_timer.elapsed() << std::endl;  // debug
  step_timer.reset();

  // Get the representative and size of the largest connected component (LCC)
  // Find the iterator pointing to the maximum value
  auto maxIt = std::max_element(
      component_size_map.begin(), component_size_map.end(),
      [](const auto &a, const auto &b) { return a.second < b.second; });
  cls::id_t lcc_rep  = maxIt->first;
  uint64_t  lcc_size = maxIt->second;
  comm.cout0() << "  Largest connected component (LCC) size: " << lcc_size
               << std::endl;

  // Assign an index to each component other than the LCC
  std::map<cls::id_t, cls::id_t> component_rep_to_idx;
  std::vector<cls::id_t>         djset_reps;
  djset_reps.reserve(num_components);
  component_sizes.reserve(num_components);

  cls::id_t idx  = 0;
  auto      hint = component_rep_to_idx.end();
  for (auto &[rep, size] : component_size_map) {
    if (rep != lcc_rep) {
      component_rep_to_idx.emplace_hint(hint, rep, idx);
      djset_reps.push_back(rep);
      component_sizes.push_back(size);
      ++idx;
    }
  }
  // Throw in the LCC as the last component
  component_rep_to_idx.emplace_hint(hint, lcc_rep, idx);
  djset_reps.push_back(lcc_rep);
  component_sizes.push_back(component_size_map.at(lcc_rep));
  component_size_map.clear();  // no longer needed

  // Put the point ids in each component into vectors, the vector in the ith
  // position is the members for component i. LCC members are stored
  // separately
  local_component_members.resize(num_components - 1);
  disjoint_set.for_all([&local_component_members, &local_lcc_members,
                        &component_rep_to_idx,
                        &lcc_rep](const auto &point_id, const auto &rep) {
    if (rep == lcc_rep) {
      local_lcc_members.push_back(point_id);
    } else {
      local_component_members[component_rep_to_idx.at(rep)].push_back(point_id);
    }
  });
  comm.barrier();

  comm.cout0() << "  Time to add point ids to correct component vector (s): "
               << step_timer.elapsed() << std::endl;  // debug
}

// Sample LCC
void sample_largest_connected_component(
    ygm::comm &comm, std::vector<cls::id_t> &local_lcc_members,
    uint64_t num_samples) {
  uint64_t lcc_size = ygm::sum(local_lcc_members.size(), comm);

  // Get which point indicies in the component to sample
  std::vector<uint64_t> idxs(num_samples);
  if (comm.rank() == 0) {
    // Create a vector with indices from 0 to (lcc_size - 1)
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
  uint64_t local_lcc_size = local_lcc_members.size();
  uint64_t prefix_sum     = 0;
  MPI_Exscan(&local_lcc_size, &prefix_sum, 1, MPI_UINT64_T, MPI_SUM,
             comm.get_mpi_comm());
  if (comm.rank() == 0) {
    prefix_sum = 0;
  }

  // Get the sampled points on each rank
  std::vector<cls::id_t> local_sampled_points;
  local_sampled_points.clear();
  for (uint64_t &idx : idxs) {
    if ((prefix_sum <= idx) & (idx < prefix_sum + local_lcc_size)) {
      uint64_t local_idx = idx - prefix_sum;
      local_sampled_points.push_back(local_lcc_members.at(local_idx));
    }
  }

  // Clear the old LCC member vector and replace it with the sampled
  // points
  local_lcc_members.clear();
  local_lcc_members = local_sampled_points;
}

// Get the points in the (possibly sampled) LCC from pstore
std::vector<std::pair<cls::id_t, point_t>> get_lcc_point_data(
    ygm::comm &comm, std::vector<pstore_t *> &_pstores,
    std::vector<cls::id_t> &local_lcc_members, int original_comm_size) {
  static std::vector<std::pair<cls::id_t, point_t>> lcc_points;
  lcc_points.clear();

  static auto pstores = _pstores;

  int comm_size = comm.size();

  for (cls::id_t &point_id : local_lcc_members) {
    const auto [new_owner, local_index] =
        get_new_owner(point_id, original_comm_size, comm_size);

    // Go get the point from right pstore
    comm.async(
        new_owner,
        [](const int local_index, cls::id_t point_id) {
          auto point = pstores[local_index]->find(point_id);
          if (point == pstores[local_index]->end()) {
            std::cerr << "Cannot find point for ID: " << point_id << std::endl;
            std::abort();
          }

          // A copy of the PM vector retains its Metall allocator, which
          // cannot allocate when the datastore is open read only.
          cls::point_t heap_point(point->second.begin(), point->second.end());
          // point_t point_data(point->second.size());
          // std::copy(point->second.begin(), point->second.end(),
          //           point_data.begin());
          lcc_points.push_back({point_id, std::move(heap_point)});
        },
        local_index, point_id);
  }
  comm.barrier();

  return lcc_points;
}

// Rebalance the LCC points so there are approximately the same
// number of members on each rank
void rebalance_lcc_points(
    ygm::comm                                  &comm,
    std::vector<std::pair<cls::id_t, point_t>> &local_lcc_points) {
  auto mpi_comm  = comm.get_mpi_comm();
  int  comm_size = comm.size();
  int  comm_rank = comm.rank();

  uint64_t local_size  = local_lcc_points.size();
  uint64_t global_size = ygm::sum(local_size, comm);

  // Get the target sizes for each rank and the surplus or deficit of point ids
  // on each rank
  uint64_t small_block_size = global_size / comm_size;
  int      extra_points     = global_size % comm_size;
  uint64_t target_size = small_block_size + (comm_rank < extra_points ? 1 : 0);
  uint64_t surplus = local_size > target_size ? local_size - target_size : 0;
  uint64_t deficit = target_size > local_size ? target_size - local_size : 0;

  // Gather surplus and deficit values on all ranks
  std::vector<uint64_t> all_surplus(comm_size);
  std::vector<uint64_t> all_deficit(comm_size);
  MPI_Allgather(&surplus, 1, MPI_UINT64_T, all_surplus.data(), 1, MPI_UINT64_T,
                mpi_comm);
  MPI_Allgather(&deficit, 1, MPI_UINT64_T, all_deficit.data(), 1, MPI_UINT64_T,
                mpi_comm);

  // Get prefix sums of surplus and deficit
  std::vector<uint64_t> surplus_prefix(comm_size);
  std::vector<uint64_t> deficit_prefix(comm_size);
  uint64_t              total_surplus = 0;
  uint64_t              total_deficit = 0;
  for (int r = 0; r < comm_size; ++r) {
    surplus_prefix[r] = total_surplus;
    deficit_prefix[r] = total_deficit;
    total_surplus += all_surplus[r];
    total_deficit += all_deficit[r];
  }

  // Get counts of sending and receiving entries between ranks

  // send_amount[d] tells this rank how many entries to send to rank d.
  // This rank's surplus occupies one interval in the global surplus
  // stream. Each destination rank's deficit also occupies an interval.
  // The intersection of those intervals is the transfer amount.
  std::vector<uint64_t> send_amount(comm_size, 0);

  const uint64_t my_surplus_begin = surplus_prefix[comm_rank];
  const uint64_t my_surplus_end   = my_surplus_begin + surplus;

  for (int dest = 0; dest < comm_size; ++dest) {
    const uint64_t dest_deficit_begin = deficit_prefix[dest];
    const uint64_t dest_deficit_end   = dest_deficit_begin + all_deficit[dest];

    const uint64_t intersection_begin =
        std::max(my_surplus_begin, dest_deficit_begin);
    const uint64_t intersection_end =
        std::min(my_surplus_end, dest_deficit_end);

    if (intersection_end > intersection_begin) {
      send_amount[dest] = intersection_end - intersection_begin;
    }
  }

  // recv_amount[s] tells this rank how many entries to receive from rank s
  std::vector<uint64_t> recv_amount(comm_size, 0);

  const uint64_t my_deficit_begin = deficit_prefix[comm_rank];
  const uint64_t my_deficit_end   = my_deficit_begin + deficit;

  for (int src = 0; src < comm_size; ++src) {
    const uint64_t src_surplus_begin = surplus_prefix[src];
    const uint64_t src_surplus_end   = src_surplus_begin + all_surplus[src];

    const uint64_t intersection_begin =
        std::max(src_surplus_begin, my_deficit_begin);
    const uint64_t intersection_end = std::min(src_surplus_end, my_deficit_end);

    if (intersection_end > intersection_begin) {
      recv_amount[src] = intersection_end - intersection_begin;
    }
  }

  // Send and receive the point ids and point data separately
  int point_dimension = 0;
  if (local_lcc_points.size() > 0) {
    point_dimension = local_lcc_points.at(0).second.size();
  }
  MPI_Allreduce(MPI_IN_PLACE, &point_dimension, 1, MPI_INT, MPI_MAX, mpi_comm);

  std::vector<int> send_id_counts(comm_size, 0);
  std::vector<int> recv_id_counts(comm_size, 0);
  std::vector<int> send_id_displs(comm_size, 0);
  std::vector<int> recv_id_displs(comm_size, 0);

  std::vector<int> send_point_counts(comm_size, 0);
  std::vector<int> recv_point_counts(comm_size, 0);
  std::vector<int> send_point_displs(comm_size, 0);
  std::vector<int> recv_point_displs(comm_size, 0);

  for (int r = 0; r < comm_size; ++r) {
    const std::uint64_t send_ids    = send_amount[r];
    const std::uint64_t recv_ids    = recv_amount[r];
    const std::uint64_t send_points = send_ids * point_dimension;
    const std::uint64_t recv_points = recv_ids * point_dimension;

    if (send_ids > std::numeric_limits<int>::max() ||
        recv_ids > std::numeric_limits<int>::max() ||
        send_points > std::numeric_limits<int>::max() ||
        recv_points > std::numeric_limits<int>::max()) {
      throw std::overflow_error("MPI count when rebalancing exceeds INT_MAX");
    }

    send_id_counts[r]    = static_cast<int>(send_ids);
    recv_id_counts[r]    = static_cast<int>(recv_ids);
    send_point_counts[r] = static_cast<int>(send_points);
    recv_point_counts[r] = static_cast<int>(recv_points);
  }

  for (int r = 1; r < comm_size; ++r) {
    send_id_displs[r]    = send_id_displs[r - 1] + send_id_counts[r - 1];
    recv_id_displs[r]    = recv_id_displs[r - 1] + recv_id_counts[r - 1];
    send_point_displs[r] = send_point_displs[r - 1] + send_point_counts[r - 1];
    recv_point_displs[r] = recv_point_displs[r - 1] + recv_point_counts[r - 1];
  }

  // keep the first "local_size - surplus" entries locally. Any surplus entries
  // will be taken from the start of the local vector
  const uint64_t keep_size = local_size - surplus;

  // Pack surplus entries into destination-rank order
  std::vector<cls::id_t> send_ids;
  send_ids.reserve(surplus);
  std::vector<fe_t> send_points;
  send_points.reserve(surplus * point_dimension);

  uint64_t id_offset    = 0;
  uint64_t point_offset = 0;
  for (int dest = 0; dest < comm_size; ++dest) {
    const uint64_t count = send_amount[dest];

    for (std::size_t i = 0; i < count; ++i) {
      const auto &entry = local_lcc_points[keep_size + id_offset + i];

      send_ids.push_back(entry.first);
      send_points.insert(send_points.end(), entry.second.begin(),
                         entry.second.end());
    }
    id_offset += count;
  }

  // Allocate space for all incoming entries.
  const int total_received_ids = recv_id_displs.back() + recv_id_counts.back();
  const int total_received_points =
      recv_point_displs.back() + recv_point_counts.back();

  std::vector<cls::id_t> received_ids(total_received_ids);
  std::vector<fe_t>      received_points(total_received_points);

  // Exchange the surplus entries
  MPI_Alltoallv(send_ids.empty() ? nullptr : send_ids.data(),
                send_id_counts.data(), send_id_displs.data(), mpi_id_type(),
                received_ids.empty() ? nullptr : received_ids.data(),
                recv_id_counts.data(), recv_id_displs.data(), mpi_id_type(),
                mpi_comm);

  MPI_Alltoallv(send_points.empty() ? nullptr : send_points.data(),
                send_point_counts.data(), send_point_displs.data(),
                mpi_fe_type(),
                received_points.empty() ? nullptr : received_points.data(),
                recv_point_counts.data(), recv_point_displs.data(),
                mpi_fe_type(), mpi_comm);

  // Create rebalanced lcc members vector

  local_lcc_points.resize(keep_size);

  std::size_t point_offset_received = 0;
  for (int src = 0; src < comm_size; ++src) {
    const uint64_t count = recv_amount[src];

    for (uint64_t i = 0; i < count; ++i) {
      std::pair<cls::id_t, point_t> point;
      point.first =
          received_ids[static_cast<std::size_t>(recv_id_displs[src]) + i];

      point.second.resize(point_dimension);
      for (int d = 0; d < point_dimension; ++d) {
        point.second[d] =
            received_points[point_offset_received + i * point_dimension + d];
      }

      local_lcc_points.push_back(std::move(point));
    }

    point_offset_received += count * point_dimension;
  }
  comm.barrier();
}

// Randomly choose a single rep from each component that's not the LCC
// Do this instead of using the disjoint set reps so that it's actually
// random and go get the actual point data from pstore
std::vector<std::pair<cls::id_t, point_t>> get_small_component_random_reps(
    ygm::comm &comm, std::vector<pstore_t *> &_pstores,
    std::vector<std::vector<cls::id_t>> &local_component_members,
    std::vector<uint64_t> &component_sizes, int original_comm_size) {
  static auto pstores   = _pstores;
  int         comm_size = comm.size();

  static std::vector<std::pair<cls::id_t, point_t>> reps;
  reps.clear();
  reps.resize(local_component_members.size());

  uint64_t seed;
  if (comm.rank0()) {
    seed = std::random_device{}();
  }

  std::vector<uint64_t> local_sizes;
  std::vector<uint64_t> prefix_sums;
  local_sizes.reserve(local_component_members.size());
  prefix_sums.reserve(local_component_members.size());

  for (cls::id_t i = 0; i < local_component_members.size(); ++i) {
    local_sizes.push_back(local_component_members[i].size());
    prefix_sums.push_back(local_component_members[i].size());
  }

  // Broadcast the same random seed and get the prefix sums for each
  // component
  MPI_Bcast(&seed, 1, MPI_UINT64_T, 0, comm.get_mpi_comm());
  MPI_Exscan(MPI_IN_PLACE, prefix_sums.data(), local_component_members.size(),
             MPI_UINT64_T, MPI_SUM, comm.get_mpi_comm());
  if (comm.rank() == 0) {
    std::fill(prefix_sums.begin(), prefix_sums.end(), 0);
  }

  // Generate the random representative for each connected component
  std::default_random_engine random(seed);
  static std::vector<bool>   rep_on_my_rank;
  rep_on_my_rank.clear();
  rep_on_my_rank.resize(local_component_members.size());
  for (cls::id_t i = 0; i < local_component_members.size(); i++) {
    cls::id_t chosen_idx = std::uniform_int_distribution<ssize_t>{
        0, static_cast<long>(component_sizes[i] - 1)}(random);

    // If the chosen point has point id stored on this rank
    if ((prefix_sums[i] <= chosen_idx) &
        (chosen_idx < prefix_sums[i] + local_sizes[i])) {
      uint64_t local_idx = chosen_idx - prefix_sums[i];

      // Go get the point from pstore
      cls::id_t point_id = local_component_members[i].at(local_idx);
      const auto [new_owner, local_index] =
          get_new_owner(point_id, original_comm_size, comm_size);
      comm.async(
          new_owner,
          [](const int local_index, cls::id_t point_id,
             cls::id_t component_id) {
            auto point = pstores[local_index]->find(point_id);
            if (point == pstores[local_index]->end()) {
              std::cerr << "Cannot find point for ID: " << point_id
                        << std::endl;
              std::abort();
            }

            // Set the rep on this rank
            // point_t point_data(point->second.size());
            // std::copy(point->second.begin(), point->second.end(),
            //           point_data.begin());
            // std::pair<cls::id_t, point_t> rep =
            //     std::make_pair(point_id, point_data);
            point_t heap_point(point->second.begin(), point->second.end());
            std::pair<cls::id_t, point_t> rep =
                std::make_pair(point_id, std::move(heap_point));
            reps[component_id]           = rep;
            rep_on_my_rank[component_id] = true;
          },
          local_index, point_id, i);
    }
  }
  comm.barrier();

  // Broadcast the rep points to all ranks
  for (cls::id_t i = 0; i < local_component_members.size(); i++) {
    if (rep_on_my_rank[i]) {
      comm.async_bcast(
          [](auto rep, cls::id_t component_id) { reps[component_id] = rep; },
          reps[i], i);
    }
  }
  comm.barrier();

  return reps;
}

// Get the best bridge edge from each small component rep to the (sampled)
// LCC
template <typename distance_function_t>
void bridge_edges_lcc_to_small(
    ygm::container::map<std::pair<cls::id_t, cls::id_t>, edge_t>
                                               &bridge_edge_map,
    std::vector<std::pair<cls::id_t, point_t>> &reps,
    std::vector<std::pair<cls::id_t, point_t>> &lcc_points,
    const distance_function_t &distance_function, cls::id_t lcc_component_id) {
  ygm::comm &comm = bridge_edge_map.comm();

  for (cls::id_t i = 0; i < reps.size(); i++) {
    // Find the best bridge edge between each small component rep
    // and the (sampled) LCC
    cls::distance_t min_dist = std::numeric_limits<cls::distance_t>::max();

    cls::id_t best_point_id_lcc = 0;
    cls::id_t point_id_i        = reps[i].first;
    point_t   point_i           = reps[i].second;

    for (auto &lcc_point : lcc_points) {
      auto d = distance_function(point_i, lcc_point.second);
      if (d < min_dist) {
        min_dist          = d;
        best_point_id_lcc = lcc_point.first;
      }
    }

    // See if the local best bridge edge is better than the global one
    // stored for this pair of small component and lcc. Always store
    // component pairs as (smaller id, larger id)
    std::pair<cls::id_t, cls::id_t> component_pair{i, lcc_component_id};
    edge_t local_best_bridge_edge{point_id_i, best_point_id_lcc, min_dist};
    bridge_edge_map.async_visit(
        component_pair,
        [](const std::pair<cls::id_t, cls::id_t> &pair_name,
           edge_t &best_bridge_edge, const edge_t &new_bridge_edge) {
          if (std::get<2>(new_bridge_edge) < std::get<2>(best_bridge_edge)) {
            best_bridge_edge = new_bridge_edge;
          }
        },
        local_best_bridge_edge);
  }
  comm.barrier();
}

// Get the potential bridge edges between the small components
template <typename distance_function_t>
void bridge_edges_small_to_small(
    ygm::container::map<std::pair<cls::id_t, cls::id_t>, edge_t>
                                               &bridge_edge_map,
    std::vector<std::pair<cls::id_t, point_t>> &reps,
    const distance_function_t                  &distance_function) {
  ygm::comm &comm = bridge_edge_map.comm();

  int num_small_components = reps.size();

  // Make a local copy of weight of the best bridge edges to the LCC
  std::vector<cls::distance_t> dist_to_lcc_vector(num_small_components);
  for (const auto &[component_pair, bridge_edge] : bridge_edge_map) {
    cls::id_t small_component_id              = component_pair.first;
    dist_to_lcc_vector.at(small_component_id) = std::get<2>(bridge_edge);
  }
  comm.barrier();
  MPI_Allreduce(MPI_IN_PLACE, dist_to_lcc_vector.data(), num_small_components,
                mpi_distance_type(), MPI_MAX, comm.get_mpi_comm());

  // Loop over every ordered pair of small components and check the rep
  // bridge edge - only store these best bridge edges if they have
  // distance
  // <= the better of the two small component bridge edges to the LCC
  for (cls::id_t i = 0; i < num_small_components; i++) {
    if (i % comm.size() == comm.rank()) {
      for (cls::id_t j = 0; j < num_small_components; j++) {
        if (i == j) {
          continue;
        }

        cls::id_t point_id_i = reps[i].first;
        point_t   point_i    = reps[i].second;
        cls::id_t point_id_j = reps[j].first;
        point_t   point_j    = reps[j].second;

        cls::distance_t rep_dist = distance_function(point_i, point_j);

        // See if the local best bridge edge is better than the global one
        // stored for this component pair - Only consider this bridge edge
        // if has distance smaller than at least one of the LCC bridge
        // edges for this component pair
        if ((rep_dist <= dist_to_lcc_vector[i]) |
            (rep_dist <= dist_to_lcc_vector[j])) {
          std::pair<cls::id_t, cls::id_t> component_pair{std::min(i, j),
                                                         std::max(i, j)};
          edge_t bridge_edge{point_id_i, point_id_j, rep_dist};
          bridge_edge_map.async_insert(component_pair, bridge_edge);
        }
      }
    }
  }
  comm.barrier();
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

  // Read the input kNNG and pointstore data

  step_timer.reset();

  const auto local_paths = cls::dist_pm_knng_t::get_local_datastore_paths(
      opt.pm_knng_datastore_path, comm.get_mpi_comm());
  const int original_comm_size = static_cast<int>(local_paths.size());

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

  static std::vector<pstore_t *> pstores;
  for (auto &local_manager : local_managers) {
    auto *pstore = cls::dist_pm_knng_t::find_point_store(local_manager);
    if (!pstore) {
      comm.cerr() << "Failed to find point store" << std::endl;
      MPI_Abort(comm.get_mpi_comm(), EXIT_FAILURE);
    }
    pstores.push_back(pstore);
  }

  comm.cout0() << "Opened PM datastores" << std::endl;

  // dist_pm_knng_t pm_knng(comm.get_mpi_comm());
  // // cls::dist_pm_knng_t pm_knng(comm.get_mpi_comm());
  // pm_knng.open_read_only(opt.pm_knng_datastore_path);

  // static auto     &knng   = pm_knng.get_knng();
  // static pstore_t &pstore = pm_knng.get_point_store();
  // comm.cout0() << "Opened datastore" << std::endl;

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
    if (local_managers.size() > 0) {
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
    }
    comm.barrier();
    comm.cout0() << "  Time to read points and add to disjoint set (s): "
                 << cc_timer.elapsed() << std::endl;

    // Get connected components
    get_connected_components(disjoint_set, component_sizes,
                             local_component_members, local_lcc_members);
    num_components = component_sizes.size();
    lcc_size       = ygm::sum(local_lcc_members.size(), comm);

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

    // // Create a YGM bag to store the (possibly sampled) LCC points. We use a
    // YGM
    // // bag instead of a vector since it already has a rebalance function
    // // implemented
    // ygm::container::bag<std::pair<cls::id_t, point_t>> lcc_points(comm);

    // Get the points in the (possibly sampled) LCC from pstore
    step_timer.reset();
    std::vector<std::pair<cls::id_t, point_t>> lcc_points = get_lcc_point_data(
        comm, pstores, local_lcc_members, original_comm_size);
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
    std::vector<std::pair<cls::id_t, point_t>> reps =
        get_small_component_random_reps(comm, pstores, local_component_members,
                                        component_sizes, original_comm_size);
    comm.cout0() << "Got random rep for each component. Time (s): "
                 << step_timer.elapsed() << std::endl;  // debug

    auto dist_function = [](const auto &seq1, const auto &seq2) {
      return anarci_substitution_distance(seq1, seq2);
    };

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

      // metall::manager manager(metall::create_only,
      // opt.bridge_edge_output_file); auto *bridge_edges =
      // manager.construct<cls::weighted_edge_list_t>(
      //     metall::unique_instance)(manager.get_allocator());
      // bridge_edges->reserve(num_edges);

      // Write own edges
      for (const auto &e : local_edges) {
        // bridge_edges->emplace_back(std::get<0>(e), std::get<1>(e),
        //                            std::get<2>(e));
        ofs << std::get<0>(e) << "\t" << std::get<1>(e) << "\t"
            << std::get<2>(e) << "\n";
      }

      // Write edges for all other ranks
      for (int i = 1; i < comm.size(); ++i) {
        std::vector<edge_t> remote_edges =
            comm.mpi_recv<std::vector<edge_t>>(i, 0, comm.get_mpi_comm());
        for (auto &e : remote_edges) {
          // bridge_edges->emplace_back(std::get<0>(e), std::get<1>(e),
          //                            std::get<2>(e));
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

  // // Add the bridge edges found to the knng
  // for (auto &[component_pair, bridge_edge] : bridge_edge_map) {
  //   comm.async(
  //       dist_pm_knng_t::get_owner(std::get<0>(bridge_edge),
  //       comm.size()),
  //       [](cls::id_t a, cls::id_t b, cls::distance_t dist) {
  //         knng[a].emplace_back(b, dist);
  //       },
  //       std::get<0>(bridge_edge), std::get<1>(bridge_edge),
  //       std::get<2>(bridge_edge));
  // }
  // comm.barrier();
  // comm.cout0() << "Time to write output (s): " << step_timer.elapsed()
  //              << std::endl;

  comm.cout0() << "Entire algorithm took (s): " << root_timer.elapsed()
               << std::endl;

  return EXIT_SUCCESS;
}
