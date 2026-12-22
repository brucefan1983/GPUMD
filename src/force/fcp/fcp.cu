/*
    Copyright 2017 Zheyong Fan and GPUMD development team
    This file is part of GPUMD.
    GPUMD is free software: you can redistribute it and/or modify
    it under the terms of the GNU Lesser General Public License as published by
    the Free Software Foundation, either version 3 of the License, or
    (at your option) any later version.
    GPUMD is distributed in the hope that it will be useful,
    but WITHOUT ANY WARRANTY; without even the implied warranty of
    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
    GNU Lesser General Public License for more details.
    You should have received a copy of the GNU Lesser General Public License
    along with GPUMD.  If not, see <https://www.gnu.org/licenses/>.
*/

/*----------------------------------------------------------------------------80
The force constant potential (FCP)

Major contributors:
  Zheyong Fan: Initial implementation.
------------------------------------------------------------------------------*/

#include "fcp.cuh"
#include "utilities/error.cuh"
#include "utilities/gpu_macro.cuh"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <vector>

template <typename T>
static void upload_fcp_data(const std::vector<T>& cpu_data, GPU_Vector<T>& gpu_data)
{
  gpu_data.resize(cpu_data.size());
  gpu_data.copy_from_host(cpu_data.data());
}

FCP::FCP(FILE* fid, const int num_types, const int N, const Box& box)
{
  printf("Use the %d-element force constant potential with element(s):", num_types);
  for (int n = 0; n < num_types; ++n) {
    char atom_symbol[10];
    int count = fscanf(fid, "%s", atom_symbol);
    PRINT_SCANF_ERROR(count, 1, "Reading error for FCP potential.");
    printf(" %s", atom_symbol);
  }
  printf("\n");

  // get the highest order of the force constants
  int order;
  int count = fscanf(fid, "%d%d", &order, &heat_order_);
  PRINT_SCANF_ERROR(count, 2, "Reading error for force constant potential.");

  printf("    up to order-%d.\n", order);
  printf("    and compute heat current up to order-%d.\n", heat_order_);
  if (heat_order_ != 2 && heat_order_ != 3) {
    PRINT_INPUT_ERROR("heat current order should be 2 or 3.");
  }

  // get the path of the files related to the force constants
  count = fscanf(fid, "%s", file_path_);
  PRINT_SCANF_ERROR(count, 1, "Reading error for force constant potential.");
  printf("    Use the force constant data in %s.\n", file_path_);

  if (N <= 0 || N > std::numeric_limits<int>::max() / 13) {
    PRINT_INPUT_ERROR("Too many atoms for the FCP array indices.");
  }
  fcp_data_.u.resize(static_cast<size_t>(N) * 3);
  fcp_data_.pfv.resize(static_cast<size_t>(N) * 13);
  fcp_data_.total_force.resize(3);

  // read in the equilibrium positions and force constants
  {
    std::vector<float> r0(static_cast<size_t>(N) * 3);
    read_r0(N, r0);
    upload_fcp_data(r0, fcp_data_.r0);
    read_fc2(N, box, r0);
    if (order >= 3)
      read_fc3(N, box, r0);
  }
  if (order >= 4)
    read_fc4(N);
  if (order >= 5)
    read_fc5(N);
  if (order >= 6)
    read_fc6(N);
}

FCP::~FCP() = default;

void FCP::read_r0(const int N, std::vector<float>& r0)
{
  char file[200];
  strcpy(file, file_path_);
  strcat(file, "/r0.in");
  FILE* fid = my_fopen(file, "r");

  for (int n = 0; n < N; n++) {
    int count = fscanf(fid, "%f%f%f", &r0[n], &r0[n + N], &r0[n + N * 2]);
    PRINT_SCANF_ERROR(count, 3, "Reading error for r0.in.");
  }
  fclose(fid);
  printf("    Data in r0.in have been read in.\n");
}

void FCP::read_fc2(const int N, const Box& box, const std::vector<float>& r0)
{
  // reading fcs_order2.in
  char file_fc[200];
  strcpy(file_fc, file_path_);
  strcat(file_fc, "/fcs_order2.in");
  FILE* fid_fc = my_fopen(file_fc, "r");

  printf("    Reading data from %s\n", file_fc);

  int num_fcs = 0;
  int count = fscanf(fid_fc, "%d", &num_fcs);
  PRINT_SCANF_ERROR(count, 1, "Reading error for fcs_order2.in.");
  if (num_fcs <= 0) {
    PRINT_INPUT_ERROR("number of force constant matrix should > 0.");
  }

  if (num_fcs > std::numeric_limits<int>::max() / 9) {
    PRINT_INPUT_ERROR("Too many force constant matrix elements for order 2.");
  }
  {
    std::vector<float> phi(static_cast<size_t>(num_fcs) * 9);
    for (int n = 0; n < num_fcs; ++n)
      for (int a = 0; a < 3; ++a)
        for (int b = 0; b < 3; ++b) {
          int index = n * 9 + a * 3 + b;
          int aa, bb; // not used
          count = fscanf(fid_fc, "%d%d%f", &aa, &bb, &phi[index]);
          PRINT_SCANF_ERROR(count, 3, "Reading error for fcs_order2.in.");
        }
    upload_fcp_data(phi, fcp_data_.clusters[2].phi);
  }

  // reading clusters_order2.in
  char file_cluster[200];
  strcpy(file_cluster, file_path_);
  strcat(file_cluster, "/clusters_order2.in");
  FILE* fid_cluster = my_fopen(file_cluster, "r");

  printf("    Reading data from %s\n", file_cluster);

  int num_clusters;
  count = fscanf(fid_cluster, "%d", &num_clusters);
  PRINT_SCANF_ERROR(count, 1, "Reading error for clusters_order2.in.");
  if (num_clusters <= 0) {
    PRINT_INPUT_ERROR("number of clusters should > 0.");
  }

  std::vector<int> i2(num_clusters);
  std::vector<int> j2(num_clusters);
  std::vector<int> index2(num_clusters);
  std::vector<float> xij2(num_clusters);
  std::vector<float> yij2(num_clusters);
  std::vector<float> zij2(num_clusters);

  for (int nc = 0; nc < num_clusters; nc++) {
    int i, j, index;
    count = fscanf(fid_cluster, "%d%d%d", &i, &j, &index);
    PRINT_SCANF_ERROR(count, 3, "Reading error for clusters_order2.in.");

    if (i < 0 || i >= N) {
      PRINT_INPUT_ERROR("i < 0 or >= N.");
    }
    if (j < 0 || j >= N) {
      PRINT_INPUT_ERROR("j < 0 or >= N.");
    }
    if (index < 0 || index >= num_fcs) {
      PRINT_INPUT_ERROR("idx_fcs < 0 or >= num_fcs");
    }

    i2[nc] = i;
    j2[nc] = j;
    index2[nc] = index;

    double dx = r0[j] - r0[i];
    double dy = r0[j + N] - r0[i + N];
    double dz = r0[j + N * 2] - r0[i + N * 2];
    apply_mic(box, dx, dy, dz);
    rc = std::max(rc, std::sqrt(dx * dx + dy * dy + dz * dz));
    xij2[nc] = dx * 0.5;
    yij2[nc] = dy * 0.5;
    zij2[nc] = dz * 0.5;
  }

  upload_fcp_data(i2, fcp_data_.clusters[2].atom[0]);
  upload_fcp_data(j2, fcp_data_.clusters[2].atom[1]);
  upload_fcp_data(index2, fcp_data_.clusters[2].index);
  upload_fcp_data(xij2, fcp_data_.clusters[2].xij);
  upload_fcp_data(yij2, fcp_data_.clusters[2].yij);
  upload_fcp_data(zij2, fcp_data_.clusters[2].zij);

  fclose(fid_fc);
  fclose(fid_cluster);
}

void FCP::read_fc3(const int N, const Box& box, const std::vector<float>& r0)
{
  // reading fcs_order3.in
  char file_fc[200];
  strcpy(file_fc, file_path_);
  strcat(file_fc, "/fcs_order3.in");
  FILE* fid_fc = my_fopen(file_fc, "r");

  printf("    Reading data from %s\n", file_fc);

  int num_fcs = 0;
  int count = fscanf(fid_fc, "%d", &num_fcs);
  PRINT_SCANF_ERROR(count, 1, "Reading error for fcs_order3.in.");
  if (num_fcs <= 0) {
    PRINT_INPUT_ERROR("number of force constant matrix should > 0.");
  }

  if (num_fcs > std::numeric_limits<int>::max() / 27) {
    PRINT_INPUT_ERROR("Too many force constant matrix elements for order 3.");
  }
  {
    std::vector<float> phi(static_cast<size_t>(num_fcs) * 27);
    for (int n = 0; n < num_fcs; ++n)
      for (int a = 0; a < 3; ++a)
        for (int b = 0; b < 3; ++b)
          for (int c = 0; c < 3; ++c) {
            int index = n * 27 + a * 9 + b * 3 + c;
            int aa, bb, cc; // not used
            count = fscanf(fid_fc, "%d%d%d%f", &aa, &bb, &cc, &phi[index]);
            PRINT_SCANF_ERROR(count, 4, "Reading error for fcs_order3.in.");
          }
    upload_fcp_data(phi, fcp_data_.clusters[3].phi);
  }

  // reading clusters_order3.in
  char file_cluster[200];
  strcpy(file_cluster, file_path_);
  strcat(file_cluster, "/clusters_order3.in");
  FILE* fid_cluster = my_fopen(file_cluster, "r");

  printf("    Reading data from %s\n", file_cluster);

  int num_clusters;
  count = fscanf(fid_cluster, "%d", &num_clusters);
  PRINT_SCANF_ERROR(count, 1, "Reading error for clusters_order3.in.");
  if (num_clusters <= 0) {
    PRINT_INPUT_ERROR("number of clusters should > 0.");
  }

  std::vector<int> i3(num_clusters);
  std::vector<int> j3(num_clusters);
  std::vector<int> k3(num_clusters);
  std::vector<int> index3(num_clusters);
  std::vector<float> xij3(num_clusters);
  std::vector<float> yij3(num_clusters);
  std::vector<float> zij3(num_clusters);

  for (int nc = 0; nc < num_clusters; nc++) {
    int i, j, k, index;
    count = fscanf(fid_cluster, "%d%d%d%d", &i, &j, &k, &index);
    PRINT_SCANF_ERROR(count, 4, "Reading error for clusters_order3.in.");

    if (i < 0 || i >= N) {
      PRINT_INPUT_ERROR("i < 0 or >= N.");
    }
    if (j < 0 || j >= N) {
      PRINT_INPUT_ERROR("j < 0 or >= N.");
    }
    if (k < 0 || k >= N) {
      PRINT_INPUT_ERROR("k < 0 or >= N.");
    }
    if (index < 0 || index >= num_fcs) {
      PRINT_INPUT_ERROR("idx_fcs < 0 or >= num_fcs");
    }

    i3[nc] = i;
    j3[nc] = j;
    k3[nc] = k;
    index3[nc] = index;

    double dx = r0[j] - r0[i];
    double dy = r0[j + N] - r0[i + N];
    double dz = r0[j + N * 2] - r0[i + N * 2];
    apply_mic(box, dx, dy, dz);
    xij3[nc] = dx / 3.0;
    yij3[nc] = dy / 3.0;
    zij3[nc] = dz / 3.0;
  }

  upload_fcp_data(i3, fcp_data_.clusters[3].atom[0]);
  upload_fcp_data(j3, fcp_data_.clusters[3].atom[1]);
  upload_fcp_data(k3, fcp_data_.clusters[3].atom[2]);
  upload_fcp_data(index3, fcp_data_.clusters[3].index);
  upload_fcp_data(xij3, fcp_data_.clusters[3].xij);
  upload_fcp_data(yij3, fcp_data_.clusters[3].yij);
  upload_fcp_data(zij3, fcp_data_.clusters[3].zij);

  fclose(fid_fc);
  fclose(fid_cluster);
}

void FCP::read_fc4(const int N)
{
  // reading fcs_order4.in
  char file_fc[200];
  strcpy(file_fc, file_path_);
  strcat(file_fc, "/fcs_order4.in");
  FILE* fid_fc = my_fopen(file_fc, "r");

  printf("    Reading data from %s\n", file_fc);

  int num_fcs = 0;
  int count = fscanf(fid_fc, "%d", &num_fcs);
  PRINT_SCANF_ERROR(count, 1, "Reading error for fcs_order4.in.");
  if (num_fcs <= 0) {
    PRINT_INPUT_ERROR("number of force constant matrix should > 0.");
  }

  if (num_fcs > std::numeric_limits<int>::max() / 81) {
    PRINT_INPUT_ERROR("Too many force constant matrix elements for order 4.");
  }
  {
    std::vector<float> phi(static_cast<size_t>(num_fcs) * 81);
    for (int n = 0; n < num_fcs; ++n)
      for (int a = 0; a < 3; ++a)
        for (int b = 0; b < 3; ++b)
          for (int c = 0; c < 3; ++c)
            for (int d = 0; d < 3; ++d) {
              int index = n * 81 + a * 27 + b * 9 + c * 3 + d;
              int aa, bb, cc, dd; // not used
              count = fscanf(fid_fc, "%d%d%d%d%f", &aa, &bb, &cc, &dd, &phi[index]);
              PRINT_SCANF_ERROR(count, 5, "Reading error for fcs_order4.in.");
            }
    upload_fcp_data(phi, fcp_data_.clusters[4].phi);
  }

  // reading clusters_order4.in
  char file_cluster[200];
  strcpy(file_cluster, file_path_);
  strcat(file_cluster, "/clusters_order4.in");
  FILE* fid_cluster = my_fopen(file_cluster, "r");

  printf("    Reading data from %s\n", file_cluster);

  int num_clusters;
  count = fscanf(fid_cluster, "%d", &num_clusters);
  PRINT_SCANF_ERROR(count, 1, "Reading error for clusters_order4.in.");
  if (num_clusters <= 0) {
    PRINT_INPUT_ERROR("number of clusters should > 0.");
  }

  std::vector<int> i4(num_clusters);
  std::vector<int> j4(num_clusters);
  std::vector<int> k4(num_clusters);
  std::vector<int> l4(num_clusters);
  std::vector<int> index4(num_clusters);
  std::vector<float> weight4(num_clusters, 1.0f);

  for (int nc = 0; nc < num_clusters; nc++) {
    int i, j, k, l, index;
    count = fscanf(fid_cluster, "%d%d%d%d%d", &i, &j, &k, &l, &index);
    PRINT_SCANF_ERROR(count, 5, "Reading error for clusters_order4.in.");

    if (i < 0 || i >= N) {
      PRINT_INPUT_ERROR("i < 0 or >= N.");
    }
    if (j < 0 || j >= N) {
      PRINT_INPUT_ERROR("j < 0 or >= N.");
    }
    if (k < 0 || k >= N) {
      PRINT_INPUT_ERROR("k < 0 or >= N.");
    }
    if (l < 0 || l >= N) {
      PRINT_INPUT_ERROR("l < 0 or >= N.");
    }
    if (i > j) {
      PRINT_INPUT_ERROR("i > j.");
    }
    if (j > k) {
      PRINT_INPUT_ERROR("j > k.");
    }
    if (k > l) {
      PRINT_INPUT_ERROR("k > l.");
    }
    if (index < 0 || index >= num_fcs) {
      PRINT_INPUT_ERROR("idx_fcs < 0 or >= num_fcs");
    }

    i4[nc] = i;
    j4[nc] = j;
    k4[nc] = k;
    l4[nc] = l;
    index4[nc] = index;

    // 2^3-1 = 7 cases:
    if (i == j && j != k && k != l) {
      weight4[nc] /= 2;
    } // 1123
    if (i != j && j == k && k != l) {
      weight4[nc] /= 2;
    } // 1223
    if (i != j && j != k && k == l) {
      weight4[nc] /= 2;
    } // 1233
    if (i == j && j != k && k == l) {
      weight4[nc] /= 4;
    } // 1122
    if (i == j && j == k && k != l) {
      weight4[nc] /= 6;
    } // 1112
    if (i != j && j == k && k == l) {
      weight4[nc] /= 6;
    } // 1222
    if (i == j && j == k && k == l) {
      weight4[nc] /= 24;
    } // 1111
  }

  upload_fcp_data(i4, fcp_data_.clusters[4].atom[0]);
  upload_fcp_data(j4, fcp_data_.clusters[4].atom[1]);
  upload_fcp_data(k4, fcp_data_.clusters[4].atom[2]);
  upload_fcp_data(l4, fcp_data_.clusters[4].atom[3]);
  upload_fcp_data(index4, fcp_data_.clusters[4].index);
  upload_fcp_data(weight4, fcp_data_.clusters[4].weight);

  fclose(fid_fc);
  fclose(fid_cluster);
}

void FCP::read_fc5(const int N)
{
  // reading fcs_order5.in
  char file_fc[200];
  strcpy(file_fc, file_path_);
  strcat(file_fc, "/fcs_order5.in");
  FILE* fid_fc = my_fopen(file_fc, "r");

  printf("    Reading data from %s\n", file_fc);

  int num_fcs = 0;
  int count = fscanf(fid_fc, "%d", &num_fcs);
  PRINT_SCANF_ERROR(count, 1, "Reading error for fcs_order5.in.");
  if (num_fcs <= 0) {
    PRINT_INPUT_ERROR("number of force constant matrix should > 0.");
  }

  if (num_fcs > std::numeric_limits<int>::max() / 243) {
    PRINT_INPUT_ERROR("Too many force constant matrix elements for order 5.");
  }
  {
    std::vector<float> phi(static_cast<size_t>(num_fcs) * 243);
    for (int n = 0; n < num_fcs; ++n)
      for (int a = 0; a < 3; ++a)
        for (int b = 0; b < 3; ++b)
          for (int c = 0; c < 3; ++c)
            for (int d = 0; d < 3; ++d)
              for (int e = 0; e < 3; ++e) {
                int index = n * 243 + a * 81 + b * 27 + c * 9 + d * 3 + e;
                int aa, bb, cc, dd, ee; // not used
                count = fscanf(fid_fc, "%d%d%d%d%d%f", &aa, &bb, &cc, &dd, &ee, &phi[index]);
                PRINT_SCANF_ERROR(count, 6, "Reading error for fcs_order5.in.");
              }
    upload_fcp_data(phi, fcp_data_.clusters[5].phi);
  }

  // reading clusters_order5.in
  char file_cluster[200];
  strcpy(file_cluster, file_path_);
  strcat(file_cluster, "/clusters_order5.in");
  FILE* fid_cluster = my_fopen(file_cluster, "r");

  printf("    Reading data from %s\n", file_cluster);

  int num_clusters;
  count = fscanf(fid_cluster, "%d", &num_clusters);
  PRINT_SCANF_ERROR(count, 1, "Reading error for clusters_order5.in.");
  if (num_clusters <= 0) {
    PRINT_INPUT_ERROR("number of clusters should > 0.");
  }

  std::vector<int> i5(num_clusters);
  std::vector<int> j5(num_clusters);
  std::vector<int> k5(num_clusters);
  std::vector<int> l5(num_clusters);
  std::vector<int> m5(num_clusters);
  std::vector<int> index5(num_clusters);
  std::vector<float> weight5(num_clusters, 1.0f);

  for (int nc = 0; nc < num_clusters; nc++) {
    int i, j, k, l, m, index;
    count = fscanf(fid_cluster, "%d%d%d%d%d%d", &i, &j, &k, &l, &m, &index);
    PRINT_SCANF_ERROR(count, 6, "Reading error for clusters_order5.in.");

    if (i < 0 || i >= N) {
      PRINT_INPUT_ERROR("i < 0 or >= N.");
    }
    if (j < 0 || j >= N) {
      PRINT_INPUT_ERROR("j < 0 or >= N.");
    }
    if (k < 0 || k >= N) {
      PRINT_INPUT_ERROR("k < 0 or >= N.");
    }
    if (l < 0 || l >= N) {
      PRINT_INPUT_ERROR("l < 0 or >= N.");
    }
    if (m < 0 || m >= N) {
      PRINT_INPUT_ERROR("m < 0 or >= N.");
    }
    if (i > j) {
      PRINT_INPUT_ERROR("i > j.");
    }
    if (j > k) {
      PRINT_INPUT_ERROR("j > k.");
    }
    if (k > l) {
      PRINT_INPUT_ERROR("k > l.");
    }
    if (l > m) {
      PRINT_INPUT_ERROR("l > m.");
    }
    if (index < 0 || index >= num_fcs) {
      PRINT_INPUT_ERROR("idx_fcs < 0 or >= num_fcs");
    }

    i5[nc] = i;
    j5[nc] = j;
    k5[nc] = k;
    l5[nc] = l;
    m5[nc] = m;
    index5[nc] = index;

    // 2^4-1 = 15 cases:
    if (i == j && j != k && k != l && l != m) {
      weight5[nc] /= 2;
    } // 11234
    if (i != j && j == k && k != l && l != m) {
      weight5[nc] /= 2;
    } // 12234
    if (i != j && j != k && k == l && l != m) {
      weight5[nc] /= 2;
    } // 12334
    if (i != j && j != k && k != l && l == m) {
      weight5[nc] /= 2;
    } // 12344
    if (i == j && j == k && k != l && l != m) {
      weight5[nc] /= 6;
    } // 11123
    if (i != j && j == k && k == l && l != m) {
      weight5[nc] /= 6;
    } // 12223
    if (i != j && j != k && k == l && l == m) {
      weight5[nc] /= 6;
    } // 12333
    if (i == j && j == k && k == l && l != m) {
      weight5[nc] /= 24;
    } // 11112
    if (i != j && j == k && k == l && l == m) {
      weight5[nc] /= 24;
    } // 12222
    if (i == j && j == k && k == l && l == m) {
      weight5[nc] /= 120;
    } // 11111
    if (i == j && j != k && k == l && l != m) {
      weight5[nc] /= 4;
    } // 11223
    if (i == j && j != k && k != l && l == m) {
      weight5[nc] /= 4;
    } // 11233
    if (i != j && j == k && k != l && l == m) {
      weight5[nc] /= 4;
    } // 12233
    if (i == j && j != k && k == l && l == m) {
      weight5[nc] /= 12;
    } // 11222
    if (i == j && j == k && k != l && l == m) {
      weight5[nc] /= 12;
    } // 11122
  }

  upload_fcp_data(i5, fcp_data_.clusters[5].atom[0]);
  upload_fcp_data(j5, fcp_data_.clusters[5].atom[1]);
  upload_fcp_data(k5, fcp_data_.clusters[5].atom[2]);
  upload_fcp_data(l5, fcp_data_.clusters[5].atom[3]);
  upload_fcp_data(m5, fcp_data_.clusters[5].atom[4]);
  upload_fcp_data(index5, fcp_data_.clusters[5].index);
  upload_fcp_data(weight5, fcp_data_.clusters[5].weight);

  fclose(fid_fc);
  fclose(fid_cluster);
}

void FCP::read_fc6(const int N)
{
  // reading fcs_order6.in
  char file_fc[200];
  strcpy(file_fc, file_path_);
  strcat(file_fc, "/fcs_order6.in");
  FILE* fid_fc = my_fopen(file_fc, "r");

  printf("    Reading data from %s\n", file_fc);

  int num_fcs = 0;
  int count = fscanf(fid_fc, "%d", &num_fcs);
  PRINT_SCANF_ERROR(count, 1, "Reading error for fcs_order6.in.");
  if (num_fcs <= 0) {
    PRINT_INPUT_ERROR("number of force constant matrix should > 0.");
  }

  if (num_fcs > std::numeric_limits<int>::max() / 729) {
    PRINT_INPUT_ERROR("Too many force constant matrix elements for order 6.");
  }
  {
    std::vector<float> phi(static_cast<size_t>(num_fcs) * 729);
    for (int n = 0; n < num_fcs; ++n)
      for (int a = 0; a < 3; ++a)
        for (int b = 0; b < 3; ++b)
          for (int c = 0; c < 3; ++c)
            for (int d = 0; d < 3; ++d)
              for (int e = 0; e < 3; ++e)
                for (int f = 0; f < 3; ++f) {
                  int index = n * 729 + a * 243 + b * 81 + c * 27 + d * 9 + e * 3 + f;
                  int aa, bb, cc, dd, ee, ff; // not used
                  count =
                    fscanf(fid_fc, "%d%d%d%d%d%d%f", &aa, &bb, &cc, &dd, &ee, &ff, &phi[index]);
                  PRINT_SCANF_ERROR(count, 7, "Reading error for fcs_order6.in.");
                }
    upload_fcp_data(phi, fcp_data_.clusters[6].phi);
  }

  // reading clusters_order6.in
  char file_cluster[200];
  strcpy(file_cluster, file_path_);
  strcat(file_cluster, "/clusters_order6.in");
  FILE* fid_cluster = my_fopen(file_cluster, "r");

  printf("    Reading data from %s\n", file_cluster);

  int num_clusters;
  count = fscanf(fid_cluster, "%d", &num_clusters);
  PRINT_SCANF_ERROR(count, 1, "Reading error for clusters_order6.in.");
  if (num_clusters <= 0) {
    PRINT_INPUT_ERROR("number of clusters should > 0.");
  }

  std::vector<int> i6(num_clusters);
  std::vector<int> j6(num_clusters);
  std::vector<int> k6(num_clusters);
  std::vector<int> l6(num_clusters);
  std::vector<int> m6(num_clusters);
  std::vector<int> n6(num_clusters);
  std::vector<int> index6(num_clusters);
  std::vector<float> weight6(num_clusters, 1.0f);

  for (int nc = 0; nc < num_clusters; nc++) {
    int i, j, k, l, m, n, index;
    count = fscanf(fid_cluster, "%d%d%d%d%d%d%d", &i, &j, &k, &l, &m, &n, &index);
    PRINT_SCANF_ERROR(count, 7, "Reading error for clusters_order6.in.");

    if (i < 0 || i >= N) {
      PRINT_INPUT_ERROR("i < 0 or >= N.");
    }
    if (j < 0 || j >= N) {
      PRINT_INPUT_ERROR("j < 0 or >= N.");
    }
    if (k < 0 || k >= N) {
      PRINT_INPUT_ERROR("k < 0 or >= N.");
    }
    if (l < 0 || l >= N) {
      PRINT_INPUT_ERROR("l < 0 or >= N.");
    }
    if (m < 0 || m >= N) {
      PRINT_INPUT_ERROR("m < 0 or >= N.");
    }
    if (n < 0 || n >= N) {
      PRINT_INPUT_ERROR("n < 0 or >= N.");
    }
    if (i > j) {
      PRINT_INPUT_ERROR("i > j.");
    }
    if (j > k) {
      PRINT_INPUT_ERROR("j > k.");
    }
    if (k > l) {
      PRINT_INPUT_ERROR("k > l.");
    }
    if (l > m) {
      PRINT_INPUT_ERROR("l > m.");
    }
    if (m > n) {
      PRINT_INPUT_ERROR("m > n.");
    }
    if (index < 0 || index >= num_fcs) {
      PRINT_INPUT_ERROR("idx_fcs < 0 or >= num_fcs");
    }

    i6[nc] = i;
    j6[nc] = j;
    k6[nc] = k;
    l6[nc] = l;
    m6[nc] = m;
    n6[nc] = n;
    index6[nc] = index;

    // 2^5-1 = 31 cases:
    if (i == j && j != k && k != l && l != m && m != n) {
      weight6[nc] /= 2;
    } // 112345
    if (i != j && j == k && k != l && l != m && m != n) {
      weight6[nc] /= 2;
    } // 122345
    if (i != j && j != k && k == l && l != m && m != n) {
      weight6[nc] /= 2;
    } // 123345
    if (i != j && j != k && k != l && l == m && m != n) {
      weight6[nc] /= 2;
    } // 123445
    if (i != j && j != k && k != l && l != m && m == n) {
      weight6[nc] /= 2;
    } // 123455
    if (i == j && j == k && k != l && l != m && m != n) {
      weight6[nc] /= 6;
    } // 111234
    if (i != j && j == k && k == l && l != m && m != n) {
      weight6[nc] /= 6;
    } // 122234
    if (i != j && j != k && k == l && l == m && m != n) {
      weight6[nc] /= 6;
    } // 123334
    if (i != j && j != k && k != l && l == m && m == n) {
      weight6[nc] /= 6;
    } // 123444
    if (i == j && j == k && k == l && l != m && m != n) {
      weight6[nc] /= 24;
    } // 111123
    if (i != j && j == k && k == l && l == m && m != n) {
      weight6[nc] /= 24;
    } // 122223
    if (i != j && j != k && k == l && l == m && m == n) {
      weight6[nc] /= 24;
    } // 122223
    if (i == j && j == k && k == l && l == m && m != n) {
      weight6[nc] /= 120;
    } // 111112
    if (i != j && j == k && k == l && l == m && m == n) {
      weight6[nc] /= 120;
    } // 122222
    if (i == j && j == k && k == l && l == m && m == n) {
      weight6[nc] /= 720;
    } // 111111
    if (i == j && j != k && k == l && l != m && m != n) {
      weight6[nc] /= 4;
    } // 112234
    if (i == j && j != k && k != l && l == m && m != n) {
      weight6[nc] /= 4;
    } // 112334
    if (i == j && j != k && k != l && l != m && m == n) {
      weight6[nc] /= 4;
    } // 112344
    if (i != j && j == k && k != l && l == m && m != n) {
      weight6[nc] /= 4;
    } // 122334
    if (i != j && j == k && k != l && l != m && m == n) {
      weight6[nc] /= 4;
    } // 122344
    if (i != j && j != k && k == l && l != m && m == n) {
      weight6[nc] /= 4;
    } // 123344
    if (i == j && j != k && k == l && l == m && m != n) {
      weight6[nc] /= 12;
    } // 112223
    if (i == j && j != k && k != l && l == m && m == n) {
      weight6[nc] /= 12;
    } // 112333
    if (i != j && j == k && k != l && l == m && m == n) {
      weight6[nc] /= 12;
    } // 122333
    if (i == j && j == k && k != l && l == m && m != n) {
      weight6[nc] /= 12;
    } // 111223
    if (i == j && j == k && k != l && l != m && m == n) {
      weight6[nc] /= 12;
    } // 111233
    if (i != j && j == k && k == l && l != m && m == n) {
      weight6[nc] /= 12;
    } // 122233
    if (i == j && j != k && k == l && l == m && m == n) {
      weight6[nc] /= 48;
    } // 112222
    if (i == j && j == k && k == l && l != m && m == n) {
      weight6[nc] /= 48;
    } // 111122
    if (i == j && j == k && k != l && l == m && m == n) {
      weight6[nc] /= 36;
    } // 111222
    if (i == j && j != k && k == l && l != m && m == n) {
      weight6[nc] /= 8;
    } // 112233
  }

  upload_fcp_data(i6, fcp_data_.clusters[6].atom[0]);
  upload_fcp_data(j6, fcp_data_.clusters[6].atom[1]);
  upload_fcp_data(k6, fcp_data_.clusters[6].atom[2]);
  upload_fcp_data(l6, fcp_data_.clusters[6].atom[3]);
  upload_fcp_data(m6, fcp_data_.clusters[6].atom[4]);
  upload_fcp_data(n6, fcp_data_.clusters[6].atom[5]);
  upload_fcp_data(index6, fcp_data_.clusters[6].index);
  upload_fcp_data(weight6, fcp_data_.clusters[6].weight);

  fclose(fid_fc);
  fclose(fid_cluster);
}

// potential, force, and virial from the second-order force constants
static __global__ void gpu_find_force_fcp2(
  const int N,
  const int number_of_clusters,
  const int* g_i,
  const int* g_j,
  const int* g_index,
  const float* g_phi,
  const float* __restrict__ g_u,
  const float* g_xij2,
  const float* g_yij2,
  const float* g_zij2,
  float* g_pfv)
{
  const int nc = blockIdx.x * blockDim.x + threadIdx.x;
  if (nc >= number_of_clusters)
    return;

  const int i = g_i[nc];
  const int j = g_j[nc];
  const int index = g_index[nc];
  const float xij2 = g_xij2[nc];
  const float yij2 = g_yij2[nc];
  const float zij2 = g_zij2[nc];

  // for virial tensor
  const int x[3] = {4, 7, 8};
  const int y[3] = {10, 5, 9};
  const int z[3] = {11, 12, 6};

  for (int a = 0; a < 3; ++a)
    for (int b = 0; b < 3; ++b) {
      const int ab = a * 3 + b;
      const int ia = i + a * N;
      const int jb = j + b * N;
      const float phi = g_phi[index * 9 + ab];
      const float uia = g_u[ia];
      const float ujb = g_u[jb];

      // potential
      atomicAdd(&g_pfv[i], 0.5f * phi * uia * ujb);
      // force
      atomicAdd(&g_pfv[ia + N], -phi * ujb);
      // virial tensor
      atomicAdd(&g_pfv[i + N * x[a]], xij2 * phi * ujb);
      atomicAdd(&g_pfv[i + N * y[a]], yij2 * phi * ujb);
      atomicAdd(&g_pfv[i + N * z[a]], zij2 * phi * ujb);
    }
}

// potential and force from the third-order force constants
static __global__ void gpu_find_force_fcp3(
  const int heat_order,
  const int N,
  const int number_of_clusters,
  const int* g_i,
  const int* g_j,
  const int* g_k,
  const int* g_index,
  const float* g_phi,
  const float* __restrict__ g_u,
  const float* g_xij3,
  const float* g_yij3,
  const float* g_zij3,
  float* g_pfv)
{
  const int nc = blockIdx.x * blockDim.x + threadIdx.x;
  if (nc >= number_of_clusters)
    return;

  const int i = g_i[nc];
  const int j = g_j[nc];
  const int k = g_k[nc];
  const int index = g_index[nc];
  const float xij3 = g_xij3[nc];
  const float yij3 = g_yij3[nc];
  const float zij3 = g_zij3[nc];

  const float one_over_factorial3 = 1.0f / 6.0f;

  // for virial tensor
  const int x[3] = {4, 7, 8};
  const int y[3] = {10, 5, 9};
  const int z[3] = {11, 12, 6};

  for (int a = 0; a < 3; ++a)
    for (int b = 0; b < 3; ++b)
      for (int c = 0; c < 3; ++c) {
        const int abc = a * 9 + b * 3 + c;
        const int ia = i + a * N;
        const int jb = j + b * N;
        const int kc = k + c * N;
        const float phi = g_phi[index * 27 + abc];
        const float uia = g_u[ia];
        const float ujb = g_u[jb];
        const float ukc = g_u[kc];

        const float phi_ujb_ukc = phi * ujb * ukc;
        // potential
        atomicAdd(&g_pfv[i], one_over_factorial3 * phi_ujb_ukc * uia);
        // force
        atomicAdd(&g_pfv[ia + N], -0.5f * phi_ujb_ukc);
        // virial tensor
        if (heat_order == 3) {
          atomicAdd(&g_pfv[i + N * x[a]], xij3 * phi_ujb_ukc);
          atomicAdd(&g_pfv[i + N * y[a]], yij3 * phi_ujb_ukc);
          atomicAdd(&g_pfv[i + N * z[a]], zij3 * phi_ujb_ukc);
        }
      }
}

// potential and force from the fourth-order force constants
static __global__ void gpu_find_force_fcp4(
  const int N,
  const int number_of_clusters,
  const int* g_i,
  const int* g_j,
  const int* g_k,
  const int* g_l,
  const int* g_index,
  const float* g_weight,
  const float* g_phi,
  const float* __restrict__ g_u,
  float* g_pf)
{
  const int nc = blockIdx.x * blockDim.x + threadIdx.x;
  if (nc >= number_of_clusters)
    return;

  const int i = g_i[nc];
  const int j = g_j[nc];
  const int k = g_k[nc];
  const int l = g_l[nc];
  const int index = g_index[nc];
  const float weight = g_weight[nc];

  for (int a = 0; a < 3; ++a)
    for (int b = 0; b < 3; ++b)
      for (int c = 0; c < 3; ++c)
        for (int d = 0; d < 3; ++d) {
          const int abcd = a * 27 + b * 9 + c * 3 + d;
          const int ia = i + a * N;
          const int jb = j + b * N;
          const int kc = k + c * N;
          const int ld = l + d * N;
          const float phi = weight * g_phi[index * 81 + abcd];
          const float uia = g_u[ia];
          const float ujb = g_u[jb];
          const float ukc = g_u[kc];
          const float uld = g_u[ld];
          atomicAdd(&g_pf[i], phi * uia * ujb * ukc * uld);
          atomicAdd(&g_pf[ia + N], -phi * ujb * ukc * uld);
          atomicAdd(&g_pf[jb + N], -phi * uia * ukc * uld);
          atomicAdd(&g_pf[kc + N], -phi * uia * ujb * uld);
          atomicAdd(&g_pf[ld + N], -phi * uia * ujb * ukc);
        }
}

// potential and force from the fifth-order force constants
static __global__ void gpu_find_force_fcp5(
  const int N,
  const int number_of_clusters,
  const int* g_i,
  const int* g_j,
  const int* g_k,
  const int* g_l,
  const int* g_m,
  const int* g_index,
  const float* g_weight,
  const float* g_phi,
  const float* __restrict__ g_u,
  float* g_pf)
{
  const int nc = blockIdx.x * blockDim.x + threadIdx.x;
  if (nc >= number_of_clusters)
    return;

  const int i = g_i[nc];
  const int j = g_j[nc];
  const int k = g_k[nc];
  const int l = g_l[nc];
  const int m = g_m[nc];
  const int index = g_index[nc];
  const float weight = g_weight[nc];

  for (int a = 0; a < 3; ++a)
    for (int b = 0; b < 3; ++b)
      for (int c = 0; c < 3; ++c)
        for (int d = 0; d < 3; ++d)
          for (int e = 0; e < 3; ++e) {
            const int abcde = a * 81 + b * 27 + c * 9 + d * 3 + e;
            const int ia = i + a * N;
            const int jb = j + b * N;
            const int kc = k + c * N;
            const int ld = l + d * N;
            const int me = m + e * N;
            const float phi = weight * g_phi[index * 243 + abcde];
            const float uia = g_u[ia];
            const float ujb = g_u[jb];
            const float ukc = g_u[kc];
            const float uld = g_u[ld];
            const float ume = g_u[me];
            atomicAdd(&g_pf[i], phi * uia * ujb * ukc * uld * ume);
            atomicAdd(&g_pf[ia + N], -phi * ujb * ukc * uld * ume);
            atomicAdd(&g_pf[jb + N], -phi * uia * ukc * uld * ume);
            atomicAdd(&g_pf[kc + N], -phi * uia * ujb * uld * ume);
            atomicAdd(&g_pf[ld + N], -phi * uia * ujb * ukc * ume);
            atomicAdd(&g_pf[me + N], -phi * uia * ujb * ukc * uld);
          }
}

// potential and force from the sixth-order force constants
static __global__ void gpu_find_force_fcp6(
  const int N,
  const int number_of_clusters,
  const int* g_i,
  const int* g_j,
  const int* g_k,
  const int* g_l,
  const int* g_m,
  const int* g_n,
  const int* g_index,
  const float* g_weight,
  const float* g_phi,
  const float* __restrict__ g_u,
  float* g_pf)
{
  const int nc = blockIdx.x * blockDim.x + threadIdx.x;
  if (nc >= number_of_clusters)
    return;

  const int i = g_i[nc];
  const int j = g_j[nc];
  const int k = g_k[nc];
  const int l = g_l[nc];
  const int m = g_m[nc];
  const int n = g_n[nc];
  const int index = g_index[nc];
  const float weight = g_weight[nc];

  for (int a = 0; a < 3; ++a)
    for (int b = 0; b < 3; ++b)
      for (int c = 0; c < 3; ++c)
        for (int d = 0; d < 3; ++d)
          for (int e = 0; e < 3; ++e)
            for (int f = 0; f < 3; ++f) {
              const int abcdef = a * 243 + b * 81 + c * 27 + d * 9 + e * 3 + f;
              const int ia = i + a * N;
              const int jb = j + b * N;
              const int kc = k + c * N;
              const int ld = l + d * N;
              const int me = m + e * N;
              const int nf = n + f * N;
              const float phi = weight * g_phi[index * 729 + abcdef];
              const float uia = g_u[ia];
              const float ujb = g_u[jb];
              const float ukc = g_u[kc];
              const float uld = g_u[ld];
              const float ume = g_u[me];
              const float unf = g_u[nf];
              atomicAdd(&g_pf[i], phi * uia * ujb * ukc * uld * ume * unf);
              atomicAdd(&g_pf[ia + N], -phi * ujb * ukc * uld * ume * unf);
              atomicAdd(&g_pf[jb + N], -phi * uia * ukc * uld * ume * unf);
              atomicAdd(&g_pf[kc + N], -phi * uia * ujb * uld * ume * unf);
              atomicAdd(&g_pf[ld + N], -phi * uia * ujb * ukc * ume * unf);
              atomicAdd(&g_pf[me + N], -phi * uia * ujb * ukc * uld * unf);
              atomicAdd(&g_pf[nf + N], -phi * uia * ujb * ukc * uld * ume);
            }
}

// get the displacement (u=r-r0)
static __global__ void
gpu_get_u(const int N, const double* x, const double* y, const double* z, const float* r0, float* u)
{
  int n = blockIdx.x * blockDim.x + threadIdx.x;
  if (n < N) {
    u[n] = x[n] - r0[n];
    u[n + N] = y[n] - r0[n + N];
    u[n + N * 2] = z[n] - r0[n + N + N];
  }
}

// save potential (p), force (f), and virial (v)
static __global__ void gpu_save_pfv(
  const int N,
  const int owned,
  const float* pfv,
  double* p,
  double* fx,
  double* fy,
  double* fz,
  double* v)
{
  int n = blockIdx.x * blockDim.x + threadIdx.x;
  if (n < owned) {
    p[n] = pfv[n];              // potential energy
    fx[n] = pfv[n + N];         // fx
    fy[n] = pfv[n + N * 2];     // fy
    fz[n] = pfv[n + N * 3];     // fz
    for (int m = 0; m < 9; ++m) // virial tensor
    {
      v[n + owned * m] = pfv[n + N * (m + 4)];
    }
  }
}

// get the total force
static __global__ void gpu_sum_force(int N, double* g_fx, double* g_fy, double* g_fz, double* g_f)
{
  //<<<3, 1024>>>
  int tid = threadIdx.x;
  int bid = blockIdx.x;
  int number_of_batches = (N - 1) / 1024 + 1;
  __shared__ double s_f[1024];
  double f = 0.0;

  switch (bid) {
    case 0:
      for (int batch = 0; batch < number_of_batches; ++batch) {
        int n = tid + batch * 1024;
        if (n < N)
          f += g_fx[n];
      }
      break;
    case 1:
      for (int batch = 0; batch < number_of_batches; ++batch) {
        int n = tid + batch * 1024;
        if (n < N)
          f += g_fy[n];
      }
      break;
    case 2:
      for (int batch = 0; batch < number_of_batches; ++batch) {
        int n = tid + batch * 1024;
        if (n < N)
          f += g_fz[n];
      }
      break;
  }
  s_f[tid] = f;
  __syncthreads();

  for (int offset = blockDim.x >> 1; offset > 0; offset >>= 1) {
    if (tid < offset) {
      s_f[tid] += s_f[tid + offset];
    }
    __syncthreads();
  }

  if (tid == 0) {
    g_f[bid] = s_f[0];
  }
}

// correct the total force
static __global__ void
gpu_correct_force(int N, double one_over_N, double* g_fx, double* g_fy, double* g_fz, double* g_f)
{
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < N) {
    g_fx[i] -= g_f[0] * one_over_N;
    g_fy[i] -= g_f[1] * one_over_N;
    g_fz[i] -= g_f[2] * one_over_N;
  }
}

void FCP::compute_raw(FCP_Data& data, const Force_Domain& domain)
{
  const int number_of_atoms = domain.num_local;
  const int owned = domain.num_owned;
  const int block_size = 1024;

  gpu_get_u<<<(number_of_atoms - 1) / block_size + 1, block_size, 0, domain.stream>>>(
    number_of_atoms,
    domain.position,
    domain.position + domain.position_stride,
    domain.position + domain.position_stride * 2,
    data.r0.data(),
    data.u.data());
  GPU_CHECK_KERNEL

  data.pfv.fill_async(0.0f, domain.stream);

  if (data.clusters[2].index.size()) {
    const auto& clusters = data.clusters[2];
    const int count = clusters.index.size();
    gpu_find_force_fcp2<<<(count - 1) / block_size + 1, block_size, 0, domain.stream>>>(
      number_of_atoms,
      count,
      clusters.atom[0].data(),
      clusters.atom[1].data(),
      clusters.index.data(),
      clusters.phi.data(),
      data.u.data(),
      clusters.xij.data(),
      clusters.yij.data(),
      clusters.zij.data(),
      data.pfv.data());
    GPU_CHECK_KERNEL
  }

  if (data.clusters[3].index.size()) {
    const auto& clusters = data.clusters[3];
    const int count = clusters.index.size();
    gpu_find_force_fcp3<<<(count - 1) / block_size + 1, block_size, 0, domain.stream>>>(
      heat_order_,
      number_of_atoms,
      count,
      clusters.atom[0].data(),
      clusters.atom[1].data(),
      clusters.atom[2].data(),
      clusters.index.data(),
      clusters.phi.data(),
      data.u.data(),
      clusters.xij.data(),
      clusters.yij.data(),
      clusters.zij.data(),
      data.pfv.data());
    GPU_CHECK_KERNEL
  }

  if (data.clusters[4].index.size()) {
    const auto& clusters = data.clusters[4];
    const int count = clusters.index.size();
    gpu_find_force_fcp4<<<(count - 1) / block_size + 1, block_size, 0, domain.stream>>>(
      number_of_atoms,
      count,
      clusters.atom[0].data(),
      clusters.atom[1].data(),
      clusters.atom[2].data(),
      clusters.atom[3].data(),
      clusters.index.data(),
      clusters.weight.data(),
      clusters.phi.data(),
      data.u.data(),
      data.pfv.data());
    GPU_CHECK_KERNEL
  }

  if (data.clusters[5].index.size()) {
    const auto& clusters = data.clusters[5];
    const int count = clusters.index.size();
    gpu_find_force_fcp5<<<(count - 1) / block_size + 1, block_size, 0, domain.stream>>>(
      number_of_atoms,
      count,
      clusters.atom[0].data(),
      clusters.atom[1].data(),
      clusters.atom[2].data(),
      clusters.atom[3].data(),
      clusters.atom[4].data(),
      clusters.index.data(),
      clusters.weight.data(),
      clusters.phi.data(),
      data.u.data(),
      data.pfv.data());
    GPU_CHECK_KERNEL
  }

  if (data.clusters[6].index.size()) {
    const auto& clusters = data.clusters[6];
    const int count = clusters.index.size();
    gpu_find_force_fcp6<<<(count - 1) / block_size + 1, block_size, 0, domain.stream>>>(
      number_of_atoms,
      count,
      clusters.atom[0].data(),
      clusters.atom[1].data(),
      clusters.atom[2].data(),
      clusters.atom[3].data(),
      clusters.atom[4].data(),
      clusters.atom[5].data(),
      clusters.index.data(),
      clusters.weight.data(),
      clusters.phi.data(),
      data.u.data(),
      data.pfv.data());
    GPU_CHECK_KERNEL
  }

  gpu_save_pfv<<<(owned - 1) / block_size + 1, block_size, 0, domain.stream>>>(
    number_of_atoms,
    owned,
    data.pfv.data(),
    domain.potential,
    domain.force,
    domain.force + owned,
    domain.force + 2 * owned,
    domain.virial);

  GPU_CHECK_KERNEL

  gpu_sum_force<<<3, 1024, 0, domain.stream>>>(
    owned, domain.force, domain.force + owned, domain.force + 2 * owned, data.total_force.data());
  GPU_CHECK_KERNEL
}

void FCP::compute(
  const int number_of_atoms,
  Box& box,
  const GPU_Vector<int>& type,
  const GPU_Vector<double>& position_per_atom,
  GPU_Vector<double>& potential_per_atom,
  GPU_Vector<double>& force_per_atom,
  GPU_Vector<double>& virial_per_atom,
  const std::vector<Group>&,
  const float)
{
  const auto domain = make_force_domain(
    number_of_atoms,
    number_of_atoms,
    number_of_atoms,
    box,
    type,
    position_per_atom,
    potential_per_atom,
    force_per_atom,
    virial_per_atom,
    nullptr);
  compute_raw(fcp_data_, domain);
  gpu_correct_force<<<(number_of_atoms - 1) / 128 + 1, 128>>>(
    number_of_atoms,
    1.0 / number_of_atoms,
    force_per_atom.data(),
    force_per_atom.data() + number_of_atoms,
    force_per_atom.data() + 2 * number_of_atoms,
    fcp_data_.total_force.data());
  GPU_CHECK_KERNEL
}
