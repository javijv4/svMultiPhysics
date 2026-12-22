// SPDX-FileCopyrightText: Copyright (c) Stanford University, The Regents of the University of California, and others.
// SPDX-License-Identifier: BSD-3-Clause

#ifndef SVMP_VTKHDF_TEMPORAL_H
#define SVMP_VTKHDF_TEMPORAL_H

#include <string>

class vtkUnstructuredGrid;

namespace vtkhdf_temporal {

// Add one time step to a VTKHDF unstructured grid with fixed geometry.
// Step zero initializes temporal metadata in a snapshot written by vtkHDFWriter.
void write_step(const std::string& path, vtkUnstructuredGrid* grid, int step);

}

#endif
