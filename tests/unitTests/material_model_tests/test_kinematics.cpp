// SPDX-FileCopyrightText: Copyright (c) Stanford University, The Regents of the University of California, and others.
// SPDX-License-Identifier: BSD-3-Clause

#include "solid/mat_models/kinematics.h"

#include "FE/Common/FEException.h"

#include <gtest/gtest.h>

#include <cmath>

namespace {

namespace kin = mat_models::kinematics;

constexpr double tol = 1e-13;

template <int nsd> mat_fun::Matrix<nsd> deformation_gradient();

template <> mat_fun::Matrix<2> deformation_gradient<2>() {
  mat_fun::Matrix<2> F;
  F << 1.10, 0.20,
      -0.05, 0.95;
  return F;
}

template <> mat_fun::Matrix<3> deformation_gradient<3>() {
  mat_fun::Matrix<3> F;
  F << 1.10, 0.20, -0.10,
      -0.05, 0.95, 0.15,
       0.08, -0.12, 1.05;
  return F;
}

/// Orthonormal fiber basis: identity rotated about the last axis.
template <int nsd> Eigen::Matrix<double, nsd, nsd> fiber_basis() {
  const double a = 0.3;
  Eigen::Matrix<double, nsd, nsd> R = Eigen::Matrix<double, nsd, nsd>::Identity();
  R(0, 0) = std::cos(a);
  R(1, 0) = std::sin(a);
  R(0, 1) = -std::sin(a);
  R(1, 1) = std::cos(a);
  return R;
}

template <int nsd> void check_invariants() {
  using Matrix = mat_fun::Matrix<nsd>;
  using Vector = Eigen::Matrix<double, nsd, 1>;

  const Matrix F = deformation_gradient<nsd>();
  const Matrix C = F.transpose() * F;
  const double J = F.determinant();
  const double J2d = kin::isochoric_factor<nsd>(J);

  EXPECT_NEAR(J2d, std::pow(J, -2.0 / nsd), tol);

  // The isochoric invariants of C equal the invariants of the isochoric
  // part J^(-2/d) C.
  const Matrix Cbar = J2d * C;
  EXPECT_NEAR(kin::I1bar<nsd>(C, J2d), Cbar.trace(), tol);
  EXPECT_NEAR(kin::I2bar<nsd>(C, J2d),
              0.5 * (Cbar.trace() * Cbar.trace() - (Cbar * Cbar).trace()), tol);

  // Isochoric invariants are unchanged by a volumetric scaling of F.
  const Matrix F_scaled = 1.3 * F;
  const Matrix C_scaled = F_scaled.transpose() * F_scaled;
  const double J2d_scaled = kin::isochoric_factor<nsd>(F_scaled.determinant());
  EXPECT_NEAR(kin::I1bar<nsd>(C_scaled, J2d_scaled), kin::I1bar<nsd>(C, J2d),
              tol);
  EXPECT_NEAR(kin::I2bar<nsd>(C_scaled, J2d_scaled), kin::I2bar<nsd>(C, J2d),
              tol);

  const Eigen::Matrix<double, nsd, nsd> fibers = fiber_basis<nsd>();
  const Vector f = kin::fiber<nsd>(fibers, nsd, 0);
  const Vector s = kin::fiber<nsd>(fibers, nsd, 1);
  EXPECT_LT((f - fibers.col(0)).norm(), tol);
  EXPECT_LT((s - fibers.col(1)).norm(), tol);

  // H_aa is exactly a (x) a; H_fs is symmetric.
  EXPECT_EQ(kin::structural_tensor<nsd>(f, f), Matrix(f * f.transpose()));
  const Matrix Hfs = kin::structural_tensor<nsd>(f, s);
  EXPECT_LT((Hfs - Hfs.transpose()).norm(), tol);
  EXPECT_LT((Hfs - 0.5 * (f * s.transpose() + s * f.transpose())).norm(), tol);

  // I_ff is the squared fiber stretch |F f|^2, and I_ab = C : H_ab.
  EXPECT_NEAR(kin::fiber_invariant<nsd>(C, f, f), (F * f).squaredNorm(), tol);
  EXPECT_NEAR(kin::fiber_invariant<nsd>(C, f, s), (C.array() * Hfs.array()).sum(),
              tol);
}

TEST(Kinematics, Invariants2D) { check_invariants<2>(); }

TEST(Kinematics, Invariants3D) { check_invariants<3>(); }

TEST(Kinematics, UndeformedValues) {
  const mat_fun::Matrix<3> C = mat_fun::Matrix<3>::Identity();
  const Eigen::Matrix3d fibers = fiber_basis<3>();
  const Eigen::Vector3d f = kin::fiber<3>(fibers, 3, 0);
  const Eigen::Vector3d s = kin::fiber<3>(fibers, 3, 1);

  EXPECT_NEAR(kin::isochoric_factor<3>(1.0), 1.0, tol);
  EXPECT_NEAR(kin::I1bar<3>(C, 1.0), 3.0, tol);
  EXPECT_NEAR(kin::I2bar<3>(C, 1.0), 3.0, tol);
  EXPECT_NEAR(kin::fiber_invariant<3>(C, f, f), 1.0, tol);
  EXPECT_NEAR(kin::fiber_invariant<3>(C, f, s), 0.0, tol);
}

TEST(Kinematics, FiberRequiresEnoughDirections) {
  const Eigen::Matrix<double, 3, 1> one_fiber = fiber_basis<3>().col(0);

  EXPECT_NO_THROW(kin::fiber<3>(one_fiber, 1, 0));
  EXPECT_THROW(kin::fiber<3>(one_fiber, 1, 1),
               svmp::FE::InvalidArgumentException);

  const Eigen::Matrix<double, 3, 0> no_fibers;
  EXPECT_THROW(kin::fiber<3>(no_fibers, 0, 0),
               svmp::FE::InvalidArgumentException);
}

} // namespace
