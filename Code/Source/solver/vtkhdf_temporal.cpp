// SPDX-FileCopyrightText: Copyright (c) Stanford University, The Regents of the University of California, and others.
// SPDX-License-Identifier: BSD-3-Clause

#include "vtkhdf_temporal.h"

#ifdef SVMP_HAS_TEMPORAL_VTKHDF

#include "Core/Exception.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <iterator>
#include <utility>
#include <vector>

#include <vtkCellData.h>
#include <vtkHDFUtilities.h>
#include <vtkPointData.h>
#include <vtkUnstructuredGrid.h>

namespace vtkhdf_temporal {
namespace {

using namespace vtkHDF;

void require(bool condition, const std::string& operation)
{
  svmp::check<svmp::CoreException>(condition, "Temporal VTKHDF: " + operation,
                                  svmp::StatusCode::IOError);
}

ScopedH5GHandle group(hid_t parent, const std::string& name, bool create)
{
  ScopedH5GHandle result(create ? H5Gcreate2(parent, name.c_str(), H5P_DEFAULT,
                                             H5P_DEFAULT, H5P_DEFAULT)
                               : H5Gopen2(parent, name.c_str(), H5P_DEFAULT));
  require(result >= 0, "cannot open group " + name);
  return result;
}

void check_mesh_count(hid_t root, const char* name, vtkIdType expected)
{
  ScopedH5DHandle dataset(H5Dopen2(root, name, H5P_DEFAULT));
  ScopedH5SHandle space(dataset >= 0 ? H5Dget_space(dataset) : H5I_INVALID_HID);
  std::int64_t value = 0;
  require(space >= 0 && H5Sget_simple_extent_npoints(space) == 1 &&
          H5Dread(dataset, H5T_NATIVE_INT64, H5S_ALL, H5S_ALL, H5P_DEFAULT, &value) >= 0 &&
          value == expected, std::string("mesh count changed or is unreadable: ") + name);
}

// Roll back extended datasets if an append fails before publishing NSteps.
class StepAppend {
public:
  ~StepAppend()
  {
    if (!committed) {
      for (auto& entry : extensions) {
        H5Dset_extent(entry.dataset, entry.original_size.data());
      }
    }
  }

  void rows(hid_t parent, const std::string& name, hid_t memory_type,
            const void* data, hsize_t old_rows, hsize_t row_count,
            hsize_t components = 1, bool create = false,
            hid_t file_type = H5T_STD_I64LE)
  {
    const int rank = components == 1 ? 1 : 2;
    const std::array<hsize_t, 2> original{old_rows, components};
    const std::array<hsize_t, 2> next{old_rows + row_count, components};
    const std::array<hsize_t, 2> count{row_count, components};
    const std::array<hsize_t, 2> start{old_rows, 0};
    ScopedH5DHandle ds;
    if (create) {
      const std::array<hsize_t, 2> maximum{H5S_UNLIMITED, components};
      const std::array<hsize_t, 2> chunk{256, components};
      ScopedH5SHandle space(H5Screate_simple(rank, original.data(), maximum.data()));
      ScopedH5PHandle props(H5Pcreate(H5P_DATASET_CREATE));
      require(space >= 0 && props >= 0 &&
              H5Pset_chunk(props, rank, chunk.data()) >= 0,
              "cannot configure dataset " + name);
      ds = ScopedH5DHandle(H5Dcreate2(parent, name.c_str(), file_type, space,
                                     H5P_DEFAULT, props, H5P_DEFAULT));
    } else {
      ds = ScopedH5DHandle(H5Dopen2(parent, name.c_str(), H5P_DEFAULT));
    }
    require(ds >= 0, "cannot open dataset " + name);

    ScopedH5SHandle previous(H5Dget_space(ds));
    std::array<hsize_t, 2> actual{0, 1};
    require(previous >= 0 && H5Sget_simple_extent_ndims(previous) == rank &&
            H5Sget_simple_extent_dims(previous, actual.data(), nullptr) == rank &&
            actual == original, "unexpected dimensions for " + name);

    extensions.push_back({std::move(ds), original});
    const hid_t dataset = extensions.back().dataset;
    require(H5Dset_extent(dataset, next.data()) >= 0, "cannot extend " + name);
    ScopedH5SHandle target(H5Dget_space(dataset));
    ScopedH5SHandle source(H5Screate_simple(rank, count.data(), nullptr));
    require(target >= 0 && source >= 0 &&
            H5Sselect_hyperslab(target, H5S_SELECT_SET, start.data(), nullptr,
                               count.data(), nullptr) >= 0 &&
            H5Dwrite(dataset, memory_type, source, target, H5P_DEFAULT, data) >= 0,
            "cannot append to " + name);
  }

  void commit(hid_t file, hid_t nsteps, int value)
  {
    require(H5Fflush(file, H5F_SCOPE_LOCAL) >= 0, "cannot flush step data");
    require(H5Awrite(nsteps, H5T_NATIVE_INT, &value) >= 0, "cannot publish step count");
    committed = true;
    require(H5Fflush(file, H5F_SCOPE_LOCAL) >= 0, "cannot flush step count");
  }

private:
  struct Extension {
    ScopedH5DHandle dataset;
    std::array<hsize_t, 2> original_size;
  };

  std::vector<Extension> extensions;
  bool committed = false;
};

constexpr const char* static_cell_arrays[] = {"Domain_ID", "Proc_ID", "Mesh_ID"};

void write_arrays(StepAppend& append, hid_t root, hid_t steps, vtkFieldData* arrays,
                  const std::string& association, int step)
{
  const bool first = step == 0;
  auto offsets = group(steps, association + "Offsets", first);
  const std::int64_t zero[2] = {0, 0};
  hsize_t matched = 0;
  if (association == "CellData") {
    for (const auto* name : static_cell_arrays) {
      const auto exists = first ? arrays->HasArray(name)
                                : H5Lexists(offsets, name, H5P_DEFAULT);
      require(exists >= 0, std::string("cannot find cell data array ") + name);
      if (exists) {
        append.rows(offsets, name, H5T_NATIVE_INT64, zero, first ? 0 : step + 1,
                    first ? 2 : 1, 1, first);
        ++matched;
      }
    }
  }

  ScopedH5GHandle sizes;
  if (association == "FieldData") {
    sizes = group(steps, "FieldDataSizes", first);
  }

  for (int i = 0; i < arrays->GetNumberOfArrays(); ++i) {
    auto* array = arrays->GetArray(i);
    require(array != nullptr && array->GetName() != nullptr,
            "expected a named numeric array in " + association);
    std::string name = array->GetName();
    if (association == "CellData" &&
        std::any_of(std::begin(static_cell_arrays), std::end(static_cell_arrays),
                    [&](const char* id) { return name == id; })) {
      continue;
    }
    vtkHDFUtilities::MakeObjectNameValid(name);
    const auto tuples = array->GetNumberOfTuples();
    const auto components = array->GetNumberOfComponents();
    // Keep an end offset after the last step so readers can slice its array.
    const std::int64_t bounds[] = {0, (static_cast<std::int64_t>(step) + 1) * tuples};
    if (!first) {
      const auto type = array->GetDataType();
      require(type == VTK_DOUBLE || type == VTK_INT, "unsupported array type for " + name);
      append.rows(root, association + "/" + name,
                  type == VTK_DOUBLE ? H5T_NATIVE_DOUBLE : H5T_NATIVE_INT,
                  array->GetVoidPointer(0), static_cast<hsize_t>(step) * tuples,
                  tuples, components);
    }
    append.rows(offsets, name, H5T_NATIVE_INT64, first ? bounds : bounds + 1,
                first ? 0 : step + 1, first ? 2 : 1, 1, first);
    if (sizes >= 0) {
      const std::int64_t dimensions[] = {components, tuples};
      append.rows(sizes, name, H5T_NATIVE_INT64, dimensions, step, 1, 2, first);
    }
    ++matched;
  }
  H5G_info_t info{};
  require(H5Gget_info(offsets, &info) >= 0 && info.nlinks == matched,
          "the set of output arrays changed in " + association);
}

} // namespace

void write_step(const std::string& path, vtkUnstructuredGrid* grid, int step)
{
  ScopedH5FHandle file(H5Fopen(path.c_str(), H5F_ACC_RDWR, H5P_DEFAULT));
  require(file >= 0, "cannot open '" + path + "'");
  auto root = group(file, "/VTKHDF", false);
  const bool first = step == 0;
  auto steps = group(root, "Steps", first);
  ScopedH5SHandle scalar(first ? H5Screate(H5S_SCALAR) : H5I_INVALID_HID);
  ScopedH5AHandle count(first ? H5Acreate2(steps, "NSteps", H5T_STD_I32LE, scalar,
                                           H5P_DEFAULT, H5P_DEFAULT)
                             : H5Aopen(steps, "NSteps", H5P_DEFAULT));
  require(count >= 0, "cannot open step count in '" + path + "'");
  if (!first) {
    int previous = 0;
    ScopedH5SHandle count_space(H5Aget_space(count));
    require(count_space >= 0 && H5Sget_simple_extent_npoints(count_space) == 1 &&
            H5Aread(count, H5T_NATIVE_INT, &previous) >= 0 && previous == step,
            "unexpected step count in '" + path + "'");
    check_mesh_count(root, "NumberOfPoints", grid->GetNumberOfPoints());
    check_mesh_count(root, "NumberOfCells", grid->GetNumberOfCells());
    check_mesh_count(root, "NumberOfConnectivityIds", grid->GetCells()->GetNumberOfConnectivityIds());
  }

  StepAppend append;
  write_arrays(append, root, steps, grid->GetPointData(), "PointData", step);
  write_arrays(append, root, steps, grid->GetCellData(), "CellData", step);
  write_arrays(append, root, steps, grid->GetFieldData(), "FieldData", step);

  // Every time step refers to the first (and only) geometry and partition.
  const std::int64_t zero = 0;
  for (auto name : {"PointOffsets", "CellOffsets", "ConnectivityIdOffsets", "PartOffsets"}) {
    append.rows(steps, name, H5T_NATIVE_INT64, &zero, step, 1, 1, first);
  }
  const std::int64_t one = 1;
  append.rows(steps, "NumberOfParts", H5T_NATIVE_INT64, &one, step, 1, 1, first);
  auto* time_array = grid->GetFieldData()->GetArray("TimeValue");
  require(time_array != nullptr, "the snapshot has no physical time");
  const double time = time_array->GetComponent(0, 0);
  append.rows(steps, "Values", H5T_NATIVE_DOUBLE, &time, step, 1, 1, first, H5T_IEEE_F64LE);
  append.commit(file, count, step + 1);
}

} // namespace vtkhdf_temporal

#endif
