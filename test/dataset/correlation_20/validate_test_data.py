#!/usr/bin/env python3
"""Calculate correlation scores from knng.txt.

Each source may have any number of neighbors.
Each record has two lines:
    source_id neighbor_1 neighbor_2 ...
    dummy_distance distance_1 distance_2 ...

ASSUMPTION: For every source and neighbor, cluster ID = point_id // 5.
This means every five consecutive point IDs form one cluster.
Neighbor order matters; distances do not.
"""

from pathlib import Path


def main():
    knng_path = Path(__file__).with_name("knng.txt")
    same = []
    total = []
    source_count = 0

    with knng_path.open() as knng_file:
        while True:
            # Read the IDs, then skip their matching distance line.
            ids_line = knng_file.readline()
            if ids_line == "":
                break

            distance_line = knng_file.readline()
            if distance_line == "":
                raise ValueError("Missing distance line")

            ids = ids_line.split()
            if not ids:
                raise ValueError("Empty ID line")

            source_id = int(ids[0])
            for k in range(len(ids) - 1):
                if k == len(same):
                    same.append(0)
                    total.append(0)

                neighbor_id = int(ids[k + 1])
                total[k] += 1
                if source_id // 5 == neighbor_id // 5:
                    same[k] += 1
            source_count += 1

    if source_count == 0:
        raise ValueError("No source points found")

    # The score at k includes all available neighbors in positions 1 through k.
    print("k  same  total  correlation(%)")
    cumulative_same = 0
    cumulative_total = 0
    for k in range(len(same)):
        cumulative_same += same[k]
        cumulative_total += total[k]
        score = 100 * cumulative_same / cumulative_total
        print(f"{k + 1}  {cumulative_same}  {cumulative_total}  {score:.4f}")


if __name__ == "__main__":
    main()
