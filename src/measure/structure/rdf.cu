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

/*-----------------------------------------------------------------------------------------------100
Calculate the Radial Distribution Function (RDF)

Major contributors:
  Yong Wang: Initial implementation.
  Zheyong Fan: Faster radial distribution calculations.
--------------------------------------------------------------------------------------------------*/

#include "force/neighbor.cuh"
#include "integrate/integrate.cuh"
#include "measure/parse_utilities.cuh"
#include "model/atom.cuh"
#include "model/box.cuh"
#include "model/group.cuh"
#include "rdf.cuh"
#include "utilities/common.cuh"
#include "utilities/error.cuh"
#include "utilities/gpu_macro.cuh"
#include "utilities/read_file.cuh"
#include <cmath>

namespace
{
__device__ __forceinline__ int
find_rdf_bin(const double distance_square, const double bin_width, const int number_of_bins)
{
  int bin = static_cast<int>(sqrt(distance_square) / bin_width);
  if (bin >= number_of_bins) {
    bin = number_of_bins - 1;
  }

  double edge = bin * bin_width;
  if (distance_square <= edge * edge) {
    --bin;
  } else {
    edge = (bin + 1) * bin_width;
    if (distance_square > edge * edge) {
      ++bin;
    }
  }

  return (bin >= 0 && bin < number_of_bins) ? bin : -1;
}

__global__ void gpu_find_rdf_ON1(
  const int N,
  const int num_centers,
  const int* centers,
  const RDF::RDF_Para para,
  const Box box,
  const int* __restrict__ cell_counts,
  const int* __restrict__ cell_count_sum,
  const int* __restrict__ cell_contents,
  const int nx,
  const int ny,
  const int nz,
  const double rc_inv,
  const double* __restrict__ x,
  const double* __restrict__ y,
  const double* __restrict__ z,
  const int* __restrict__ type,
  double* rdf_)
{
  const int i1 = blockIdx.x * blockDim.x + threadIdx.x;
  double rdf_PI = 3.14159265358979323846;
  if (i1 < num_centers) {
    const int n1 = centers ? centers[i1] : i1;
    const double x1 = x[n1];
    const double y1 = y[n1];
    const double z1 = z[n1];
    int cell_id;
    int cell_id_x;
    int cell_id_y;
    int cell_id_z;
    find_cell_id(box, x1, y1, z1, rc_inv, nx, ny, nz, cell_id_x, cell_id_y, cell_id_z, cell_id);

    int z_begin, z_end;
    int y_begin, y_end;
    int x_begin, x_end;
    get_neighbor_cell_offset_range(box.pbc_z, nz, z_begin, z_end);
    get_neighbor_cell_offset_range(box.pbc_y, ny, y_begin, y_end);
    get_neighbor_cell_offset_range(box.pbc_x, nx, x_begin, x_end);

    for (int k = z_begin; k < z_end; ++k) {
      for (int j = y_begin; j < y_end; ++j) {
        for (int i = x_begin; i < x_end; ++i) {
          int neighbor_cell = cell_id + k * nx * ny + j * nx + i;
          if (cell_id_x + i < 0)
            neighbor_cell += nx;
          if (cell_id_x + i >= nx)
            neighbor_cell -= nx;
          if (cell_id_y + j < 0)
            neighbor_cell += ny * nx;
          if (cell_id_y + j >= ny)
            neighbor_cell -= ny * nx;
          if (cell_id_z + k < 0)
            neighbor_cell += nz * ny * nx;
          if (cell_id_z + k >= nz)
            neighbor_cell -= nz * ny * nx;

          const int num_atoms_neighbor_cell = cell_counts[neighbor_cell];
          const int num_atoms_previous_cells = cell_count_sum[neighbor_cell];

          for (int m = 0; m < num_atoms_neighbor_cell; ++m) {
            const int n2 = cell_contents[num_atoms_previous_cells + m];
            if (n1 != n2) {
              double x12 = x[n2] - x1;
              double y12 = y[n2] - y1;
              double z12 = z[n2] - z1;
              apply_mic(box, x12, y12, z12);
              const double d2 = x12 * x12 + y12 * y12 + z12 * z12;
              if (!(d2 > 0.0 && d2 <= para.rc_square)) {
                continue;
              }
              const int w = find_rdf_bin(d2, para.dr, para.num_bins);
              if (w >= 0) {
                const double r_mid_square = ((w + 0.5) * para.dr) * ((w + 0.5) * para.dr);
                const double dV = r_mid_square * 4 * rdf_PI * para.dr;
                atomicAdd(&rdf_[w * para.num_RDFs + 0], 1 / (N * para.density_global * dV));
                int count = 1;
                for (int a = 0; a < para.num_types; ++a) {
                  for (int b = a; b < para.num_types; ++b) {
                    if (type[n1] == para.type_index[a] && type[n2] == para.type_index[b]) {
                      atomicAdd(
                        &rdf_[w * para.num_RDFs + count],
                        1 / (para.num_atoms[a] * para.density_type[b] * dV));
                    }
                    ++count;
                  }
                }
              }
            }
          }
        }
      }
    }
  }
}
} // namespace

void RDF::find_rdf(
  Box& box,
  const GPU_Vector<int>& type,
  const GPU_Vector<double>& position,
  Structure_Cells& cells,
  int num_centers,
  const int* centers,
  int total,
  GPU_Vector<double>& histogram)
{
  if (box.is_small_box(rdf_para_.rc)) {
    PRINT_INPUT_ERROR("The box has a thickness <= 2 RDF radial cutoffs in a periodic direction.\n"
                      "Please increase the box size or reduce the RDF cutoff.");
  }

  const int N = type.size();
  const double rc_cell_list = 0.5 * rdf_para_.rc;
  const double rc_inv_cell_list = 2.0 / rdf_para_.rc;
  int num_bins[3];
  box.get_num_bins(rc_cell_list, num_bins);
  find_cell_list(
    N,
    rc_cell_list,
    num_bins,
    box,
    position,
    cells.scan,
    cells.counts,
    cells.offsets,
    cells.contents);

  gpu_find_rdf_ON1<<<(num_centers - 1) / 256 + 1, 256>>>(
    total,
    num_centers,
    centers,
    rdf_para_,
    box,
    cells.counts.data(),
    cells.offsets.data(),
    cells.contents.data(),
    num_bins[0],
    num_bins[1],
    num_bins[2],
    rc_inv_cell_list,
    position.data(),
    position.data() + N,
    position.data() + N * 2,
    type.data(),
    histogram.data());
  GPU_CHECK_KERNEL
}

void RDF::pre_run(
  const int number_of_steps,
  const double,
  Integrate&,
  std::vector<Group>&,
  Atom& atom,
  Box&,
  Force&)
{
  if (sampling_interval_ > number_of_steps) {
    PRINT_INPUT_ERROR("RDF sampling interval should not exceed the number of MD steps.\n");
  }

  if (multigpu_) {
    counts_.assign(rdf_para_.num_RDFs * rdf_para_.num_bins, 0.0);
    return;
  }
  rdf_g_.resize(rdf_para_.num_RDFs * rdf_para_.num_bins, 0);
  cells_.resize(atom.number_of_atoms);
}

void RDF::end_of_step(
  const int,
  const int step,
  const double,
  Integrate& integrate,
  std::vector<Group>&,
  Atom& atom,
  Box& box,
  GPU_Vector<double>&,
  Force&)
{
  if ((step + 1) % sampling_interval_ != 0) {
    return;
  }

  rdf_para_.volume = box.get_volume();
  rdf_para_.density_global = atom.number_of_atoms / rdf_para_.volume;
  for (int t = 0; t < rdf_para_.num_types; ++t) {
    rdf_para_.density_type[t] = rdf_para_.num_atoms[t] / rdf_para_.volume;
  }
  if (multigpu_) {
    Structure_Sample sample(*multigpu_, box, rdf_para_.rc);
    for (int p = 0; p < multigpu_->number_of_partitions(); ++p) {
      if (!multigpu_->local_atom(p).number_of_atoms)
        continue;
      gpu_detail::Device_Guard guard(multigpu_->device_id(p));
      Structure_Partition part(sample, atom, p);
      GPU_Vector<double> histogram(counts_.size(), 0.0);
      find_rdf(
        box,
        part.type,
        part.position,
        part.cells,
        part.owned.size(),
        part.centers.data(),
        atom.number_of_atoms,
        histogram);
      add_structure_counts(histogram, counts_);
    }
  } else {
    find_rdf(
      box,
      atom.type,
      is_pimd(integrate.get_type()) ? atom.position_beads[0] : atom.position_per_atom,
      cells_,
      atom.number_of_atoms,
      nullptr,
      atom.number_of_atoms,
      rdf_g_);
  }
}

void RDF::post_run(const int number_of_steps, const double, Integrate&, Atom& atom, Box&)
{
  std::vector<double> rdf_(rdf_para_.num_RDFs * rdf_para_.num_bins, 0);
  if (multigpu_) {
    rdf_.swap(counts_);
  } else {
    rdf_g_.copy_to_host(rdf_.data());
  }

  FILE* fid = fopen("rdf.out", "a");

  fprintf(fid, "#radius total");
  for (int a = 0; a < rdf_para_.num_types; a++) {
    for (int b = a; b < rdf_para_.num_types; b++) {
      fprintf(
        fid,
        " %s-%s",
        atom.type_symbols[rdf_para_.type_index[a]].c_str(),
        atom.type_symbols[rdf_para_.type_index[b]].c_str());
    }
  }
  fprintf(fid, "\n");

  const int num_repeats = number_of_steps / sampling_interval_;
  for (int bin = 0; bin < rdf_para_.num_bins; bin++) {
    fprintf(fid, "%.5f", bin * rdf_para_.dr + rdf_para_.dr / 2);
    fprintf(fid, " %.5f", rdf_[bin * rdf_para_.num_RDFs + 0] / num_repeats);
    int count = 1;
    for (int a = 0; a < rdf_para_.num_types; a++) {
      for (int b = a; b < rdf_para_.num_types; b++) {
        fprintf(fid, " %.5f", rdf_[bin * rdf_para_.num_RDFs + count++] / num_repeats);
      }
    }
    fprintf(fid, "\n");
  }

  fflush(fid);
  fclose(fid);
}

RDF::RDF(const std::vector<std::string>& tokens, const std::vector<int>& cpu_type_size)
{
  parse(tokens, cpu_type_size);
  action_name = "compute_rdf";
}

void RDF::parse(const std::vector<std::string>& tokens, const std::vector<int>& cpu_type_size)
{
  printf("Compute radial distribution function (RDF).\n");
  const int num_param = tokens.size();

  if (num_param != 4) {
    PRINT_INPUT_ERROR("compute_rdf should have 3 parameters.\n");
  }

  if (!is_valid_real(tokens[1], &rdf_para_.rc)) {
    PRINT_INPUT_ERROR("radial cutoff should be a number.\n");
  }
  if (rdf_para_.rc <= 0) {
    PRINT_INPUT_ERROR("radial cutoff should be positive.\n");
  }
  printf("    radial cutoff %g.\n", rdf_para_.rc);

  if (!is_valid_int(tokens[2], &rdf_para_.num_bins)) {
    PRINT_INPUT_ERROR("number of bins should be an integer.\n");
  }
  if (rdf_para_.num_bins <= 20) {
    PRINT_INPUT_ERROR("A larger nbins is recommended.\n");
  }

  if (rdf_para_.num_bins > 500) {
    PRINT_INPUT_ERROR("A smaller nbins is recommended.\n");
  }

  printf("    radial cutoff will be divided into %d bins.\n", rdf_para_.num_bins);

  if (!is_valid_int(tokens[3], &sampling_interval_)) {
    PRINT_INPUT_ERROR("interval step per sample should be an integer.\n");
  }
  if (sampling_interval_ <= 0) {
    PRINT_INPUT_ERROR("interval step per sample should be positive.\n");
  }
  printf("    RDF sample interval is %d step.\n", sampling_interval_);

  rdf_para_.num_types = 0;
  const int num_types = static_cast<int>(cpu_type_size.size());
  for (int t = 0; t < num_types; ++t) {
    if (cpu_type_size[t] != 0) {
      if (rdf_para_.num_types >= NUM_ELEMENTS) {
        PRINT_INPUT_ERROR("compute_rdf exceeds the supported number of atom types.");
      }
      rdf_para_.type_index[rdf_para_.num_types] = t;
      rdf_para_.num_atoms[rdf_para_.num_types] = cpu_type_size[t];
      rdf_para_.num_types++;
    }
  }
  rdf_para_.num_RDFs = 1 + (rdf_para_.num_types * (rdf_para_.num_types + 1)) / 2;
  rdf_para_.rc_square = rdf_para_.rc * rdf_para_.rc;
  rdf_para_.dr = rdf_para_.rc / rdf_para_.num_bins;

  printf("    There are %d atom types in model.xyz.\n", rdf_para_.num_types);
  for (int a = 0; a < rdf_para_.num_types; ++a) {
    printf("        Type %d has %d atoms.\n", rdf_para_.type_index[a], rdf_para_.num_atoms[a]);
  }
  printf("    Will calculate one total RDF and %d partial RDFs.\n", rdf_para_.num_RDFs - 1);
}
