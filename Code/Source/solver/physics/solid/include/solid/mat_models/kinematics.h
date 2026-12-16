// SPDX-FileCopyrightText: Copyright (c) Stanford University, The Regents of the University of California, and others.
// SPDX-License-Identifier: BSD-3-Clause

#ifndef SOLID_MAT_MODELS_KINEMATICS_H
#define SOLID_MAT_MODELS_KINEMATICS_H

/**
 * @file
 * @brief Kinematic quantities shared by the solid material models.
 *
 * Free functions computing the invariants and structural tensors used by
 * several material model contributions, so that each formula is defined once.
 *
 * Notation (with @f$d@f$ the number of spatial dimensions):
 * - @f$C = F^T F@f$, @f$J = \det F@f$.
 * - @f$\bar I_1 = J^{-2/d}\,\mathrm{tr}\,C@f$,
 *   @f$\bar I_2 = \tfrac12 (\bar I_1^2 - J^{-4/d}\,\mathrm{tr}(C^2))@f$.
 * - @f$H_{ab} = \tfrac12 (a \otimes b + b \otimes a)@f$, so that
 *   @f$H_{aa} = a \otimes a@f$.
 * - @f$I_{ab} = a \cdot C b@f$; for instance @f$I_4 = I_{ff}@f$,
 *   @f$I_6 = I_{ss}@f$, @f$I_8 = I_{fs}@f$.
 */

#include "FE/Common/FEException.h"
#include "mat_fun.h"

#include "eigen3/Eigen/Core"
#include "eigen3/Eigen/Dense"

#include <cmath>
#include <string>

namespace mat_models {

/// @brief Fiber directions at a Gauss point, one direction per column.
template <int nsd>
using FiberRef =
    Eigen::Ref<const Eigen::Matrix<double, nsd, Eigen::Dynamic>>;

namespace kinematics {

/// @brief Isochoric scaling factor @f$J^{-2/d}@f$.
template <int nsd> double isochoric_factor(const double J) {
  return std::pow(J, -2.0 / static_cast<double>(nsd));
}

/// @brief Isochoric first invariant @f$\bar I_1@f$, given @f$C@f$ and
/// @f$J^{-2/d}@f$.
template <int nsd>
double I1bar(const mat_fun::Matrix<nsd> &C, const double J2d) {
  return J2d * C.trace();
}

/// @brief Isochoric second invariant @f$\bar I_2@f$, given @f$C@f$ and
/// @f$J^{-2/d}@f$.
template <int nsd>
double I2bar(const mat_fun::Matrix<nsd> &C, const double J2d) {
  const double I1 = I1bar<nsd>(C, J2d);
  return 0.5 * (I1 * I1 - J2d * J2d * (C * C).trace());
}

/**
 * @brief Fiber direction @p k (0-based) from the fiber directions of a Gauss
 * point.
 *
 * @throws svmp::FE::InvalidArgumentException if fewer than @p k + 1 fiber
 *   directions are defined.
 */
template <int nsd>
Eigen::Matrix<double, nsd, 1> fiber(const FiberRef<nsd> &fibers, const int nfd,
                                    const int k) {
  svmp::check<svmp::FE::InvalidArgumentException>(
      nfd > k, "At least " + std::to_string(k + 1) +
                   " fiber direction(s) are required, but only " +
                   std::to_string(nfd) + " are defined.");
  return fibers.col(k);
}

/// @brief Symmetric structural tensor @f$H_{ab} = (a \otimes b + b \otimes
/// a)/2@f$.
template <int nsd>
mat_fun::Matrix<nsd> structural_tensor(const Eigen::Matrix<double, nsd, 1> &a,
                                       const Eigen::Matrix<double, nsd, 1> &b) {
  return 0.5 * (a * b.transpose() + b * a.transpose());
}

/// @brief Fiber invariant @f$I_{ab} = a \cdot C b@f$.
template <int nsd>
double fiber_invariant(const mat_fun::Matrix<nsd> &C,
                       const Eigen::Matrix<double, nsd, 1> &a,
                       const Eigen::Matrix<double, nsd, 1> &b) {
  return a.dot(C * b);
}

} // namespace kinematics
} // namespace mat_models

#endif
