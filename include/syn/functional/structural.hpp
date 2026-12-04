#pragma once

#include "mln/sdk/functional/batchnormgrad.hpp"
#include "mln/sdk/functional/batchnorminference.hpp"
#include "mln/sdk/functional/batchnormtraining.hpp"
#include "mln/sdk/functional/cholesky.hpp"
#include "mln/sdk/functional/dynamicbroadcast.hpp"
#include "mln/sdk/functional/dynamicpad.hpp"
#include "mln/sdk/functional/dynamicreshape.hpp"
#include "mln/sdk/functional/einsum.hpp"
#include "mln/sdk/functional/getdimensionsize.hpp"
#include "mln/sdk/functional/optimizationbarrier.hpp"
#include "mln/sdk/functional/pad.hpp"
#include "mln/sdk/functional/realdynamicslice.hpp"
#include "mln/sdk/functional/reduceprecision.hpp"
#include "mln/sdk/functional/setdimensionsize.hpp"
#include "mln/sdk/functional/triangularsolve.hpp"
#include "mln/sdk/functional/unaryeinsum.hpp"
#include "syn/dynamic_shape.hpp"
#include "syn/operation.hpp"
#include "syn/operations.hpp"

#include "stablehlo/dialect/StablehloOps.h"

#include <algorithm>
#include <numeric>
#include <stdexcept>

namespace Syn::Compiler::Functional {
    inline mlir::RankedTensorType result_type(Operations &ctx, mlir::OpBuilder &builder,
                                              mlir::Location loc, const Mln::Sdk::Tensor &input,
                                              const std::vector<int64_t> &shape) {
        mlir::Value operand = ctx.resolve(input, builder, loc);
        mlir::Type element = mlir::cast<mlir::ShapedType>(operand.getType()).getElementType();
        return mlir::RankedTensorType::get(mlir_shape(shape), element);
    }

    class GetDimensionSize : public Operation::For<Mln::Sdk::Functional::GetDimensionSize> {
        public:
            mlir::Value emit_typed(const Mln::Sdk::Functional::GetDimensionSize &node,
                                   Operations &ctx, mlir::OpBuilder &builder,
                                   mlir::Location loc) const override {
                return mlir::stablehlo::GetDimensionSizeOp::create(
                           builder, loc, ctx.resolve(node.x, builder, loc), node.dimension)
                    .getResult();
            }
    };

    class SetDimensionSize : public Operation::For<Mln::Sdk::Functional::SetDimensionSize> {
        public:
            mlir::Value emit_typed(const Mln::Sdk::Functional::SetDimensionSize &node,
                                   Operations &ctx, mlir::OpBuilder &builder,
                                   mlir::Location loc) const override {
                return mlir::stablehlo::SetDimensionSizeOp::create(
                           builder, loc, ctx.resolve(node.x, builder, loc),
                           ctx.resolve(node.size, builder, loc), node.dimension)
                    .getResult();
            }
    };

    class OptimizationBarrier : public Operation::For<Mln::Sdk::Functional::OptimizationBarrier> {
        public:
            mlir::Value emit_typed(const Mln::Sdk::Functional::OptimizationBarrier &node,
                                   Operations &ctx, mlir::OpBuilder &builder,
                                   mlir::Location loc) const override {
                auto barrier = mlir::stablehlo::OptimizationBarrierOp::create(
                    builder, loc, ctx.resolve(node.x, builder, loc));
                return barrier.getResults().front();
            }
    };

    class ReducePrecision : public Operation::For<Mln::Sdk::Functional::ReducePrecision> {
        public:
            mlir::Value emit_typed(const Mln::Sdk::Functional::ReducePrecision &node,
                                   Operations &ctx, mlir::OpBuilder &builder,
                                   mlir::Location loc) const override {
                return mlir::stablehlo::ReducePrecisionOp::create(
                           builder, loc, ctx.resolve(node.x, builder, loc), node.exponent_bits,
                           node.mantissa_bits)
                    .getResult();
            }
    };

    class Pad : public Operation::For<Mln::Sdk::Functional::Pad> {
        public:
            mlir::Value emit_typed(const Mln::Sdk::Functional::Pad &node, Operations &ctx,
                                   mlir::OpBuilder &builder, mlir::Location loc) const override {
                return mlir::stablehlo::PadOp::create(builder, loc,
                                                      ctx.resolve(node.x, builder, loc),
                                                      ctx.resolve(node.value, builder, loc),
                                                      node.low, node.high, node.interior)
                    .getResult();
            }
    };

    class DynamicReshape : public Operation::For<Mln::Sdk::Functional::DynamicReshape> {
        public:
            mlir::Value emit_typed(const Mln::Sdk::Functional::DynamicReshape &node,
                                   Operations &ctx, mlir::OpBuilder &builder,
                                   mlir::Location loc) const override {
                mlir::Value input = ctx.resolve(node.x, builder, loc);
                mlir::Value shape = ctx.resolve(node.output_shape, builder, loc);
                return mlir::stablehlo::DynamicReshapeOp::create(
                           builder, loc, result_type(ctx, builder, loc, node.x, node.shape), input,
                           shape)
                    .getResult();
            }
    };

    class DynamicBroadcast : public Operation::For<Mln::Sdk::Functional::DynamicBroadcast> {
        public:
            mlir::Value emit_typed(const Mln::Sdk::Functional::DynamicBroadcast &node,
                                   Operations &ctx, mlir::OpBuilder &builder,
                                   mlir::Location loc) const override {
                mlir::Value input = ctx.resolve(node.x, builder, loc);
                mlir::Value shape = ctx.resolve(node.output_dimensions, builder, loc);
                return mlir::stablehlo::DynamicBroadcastInDimOp::create(
                           builder, loc, result_type(ctx, builder, loc, node.x, node.shape), input,
                           shape, builder.getDenseI64ArrayAttr(node.dimensions))
                    .getResult();
            }
    };

    class RealDynamicSlice : public Operation::For<Mln::Sdk::Functional::RealDynamicSlice> {
        public:
            mlir::Value emit_typed(const Mln::Sdk::Functional::RealDynamicSlice &node,
                                   Operations &ctx, mlir::OpBuilder &builder,
                                   mlir::Location loc) const override {
                return mlir::stablehlo::RealDynamicSliceOp::create(
                           builder, loc, result_type(ctx, builder, loc, node.x, node.shape),
                           ctx.resolve(node.x, builder, loc),
                           ctx.resolve(node.starts, builder, loc),
                           ctx.resolve(node.limits, builder, loc),
                           ctx.resolve(node.strides, builder, loc))
                    .getResult();
            }
    };

    class DynamicPad : public Operation::For<Mln::Sdk::Functional::DynamicPad> {
        public:
            mlir::Value emit_typed(const Mln::Sdk::Functional::DynamicPad &node, Operations &ctx,
                                   mlir::OpBuilder &builder, mlir::Location loc) const override {
                return mlir::stablehlo::DynamicPadOp::create(
                           builder, loc, result_type(ctx, builder, loc, node.x, node.shape),
                           ctx.resolve(node.x, builder, loc), ctx.resolve(node.value, builder, loc),
                           ctx.resolve(node.low, builder, loc),
                           ctx.resolve(node.high, builder, loc),
                           ctx.resolve(node.interior, builder, loc))
                    .getResult();
            }
    };

    class Cholesky : public Operation::For<Mln::Sdk::Functional::Cholesky> {
        public:
            mlir::Value emit_typed(const Mln::Sdk::Functional::Cholesky &node, Operations &ctx,
                                   mlir::OpBuilder &builder, mlir::Location loc) const override {
                mlir::Value input = ctx.resolve(node.x, builder, loc);
                auto input_type = mlir::cast<mlir::RankedTensorType>(input.getType());
                auto complex = mlir::dyn_cast<mlir::ComplexType>(input_type.getElementType());
                const auto shape = input_type.getShape();
                if (shape.size() != 2 || shape[0] <= 0 || shape[0] != shape[1])
                    throw std::invalid_argument(
                        "Cholesky currently requires a static rank-2 square matrix");
                if (!complex && !mlir::isa<mlir::FloatType>(input_type.getElementType()))
                    throw std::invalid_argument("Cholesky requires a real or complex float tensor");

                auto context = builder.getContext();
                const auto element = input_type.getElementType();
                const auto scalar_real_type = mlir::RankedTensorType::get(
                    {1, 1}, complex ? complex.getElementType() : element);
                auto zero = [&]() -> mlir::Value {
                    const mlir::Type real_element = complex ? complex.getElementType() : element;
                    const auto real_type = mlir::RankedTensorType::get({1, 1}, real_element);
                    mlir::Value real = mlir::stablehlo::ConstantOp::create(
                                           builder, loc,
                                           mlir::DenseElementsAttr::get(
                                               real_type, builder.getZeroAttr(real_element)))
                                           .getResult();
                    if (!complex)
                        return real;
                    return mlir::stablehlo::ComplexOp::create(builder, loc, real, real).getResult();
                };
                auto conjugate = [&](mlir::Value value) -> mlir::Value {
                    if (!complex)
                        return value;
                    mlir::Value real =
                        mlir::stablehlo::RealOp::create(builder, loc, value).getResult();
                    mlir::Value imag =
                        mlir::stablehlo::ImagOp::create(builder, loc, value).getResult();
                    imag = mlir::stablehlo::NegOp::create(builder, loc, imag).getResult();
                    return mlir::stablehlo::ComplexOp::create(builder, loc, real, imag).getResult();
                };
                auto scalar = [&](mlir::Value matrix, int64_t row, int64_t column) {
                    return mlir::stablehlo::SliceOp::create(
                               builder, loc, matrix,
                               mlir::DenseI64ArrayAttr::get(context, {row, column}),
                               mlir::DenseI64ArrayAttr::get(context, {row + 1, column + 1}),
                               mlir::DenseI64ArrayAttr::get(context, {1, 1}))
                        .getResult();
                };
                auto multiply = [&](mlir::Value lhs, mlir::Value rhs) {
                    return mlir::stablehlo::MulOp::create(
                               builder, loc, mlir::ValueRange{lhs, rhs})
                        .getResult();
                };
                auto add = [&](mlir::Value lhs, mlir::Value rhs) {
                    return mlir::stablehlo::AddOp::create(
                               builder, loc, mlir::ValueRange{lhs, rhs})
                        .getResult();
                };
                auto subtract = [&](mlir::Value lhs, mlir::Value rhs) {
                    return mlir::stablehlo::SubtractOp::create(
                               builder, loc, mlir::ValueRange{lhs, rhs})
                        .getResult();
                };

                const int64_t n = shape[0];
                std::vector<mlir::Value> rows;
                rows.reserve(n);
                for (int64_t row = 0; row < n; ++row) {
                    std::vector<mlir::Value> values;
                    values.reserve(n);
                    for (int64_t column = 0; column < row; ++column) {
                        mlir::Value accumulated;
                        for (int64_t k = 0; k < column; ++k) {
                            mlir::Value term = multiply(
                                values[k], conjugate(scalar(rows[column], 0, k)));
                            accumulated = accumulated ? add(accumulated, term) : term;
                        }
                        mlir::Value residual = scalar(input, row, column);
                        if (accumulated)
                            residual = subtract(residual, accumulated);
                        mlir::Value diagonal = scalar(rows[column], 0, column);
                        values.push_back(mlir::stablehlo::DivOp::create(
                                             builder, loc,
                                             mlir::ValueRange{residual, diagonal})
                                             .getResult());
                    }

                    mlir::Value diagonal_residual = scalar(input, row, row);
                    mlir::Value diagonal_sum;
                    for (int64_t k = 0; k < row; ++k) {
                        mlir::Value term = multiply(values[k], conjugate(values[k]));
                        diagonal_sum = diagonal_sum ? add(diagonal_sum, term) : term;
                    }
                    if (diagonal_sum)
                        diagonal_residual = subtract(diagonal_residual, diagonal_sum);
                    mlir::Value root_input = diagonal_residual;
                    if (complex)
                        root_input = mlir::stablehlo::RealOp::create(builder, loc, root_input)
                                         .getResult();
                    mlir::Value root = mlir::stablehlo::SqrtOp::create(
                                           builder, loc, root_input)
                                           .getResult();
                    if (complex) {
                        mlir::Value zero_real = mlir::stablehlo::ConstantOp::create(
                                                    builder, loc,
                                                    mlir::DenseElementsAttr::get(
                                                        scalar_real_type,
                                                        builder.getZeroAttr(complex.getElementType())))
                                                    .getResult();
                        root = mlir::stablehlo::ComplexOp::create(builder, loc, root, zero_real)
                                   .getResult();
                    }
                    values.push_back(root);
                    while (static_cast<int64_t>(values.size()) < n)
                        values.push_back(zero());
                    rows.push_back(mlir::stablehlo::ConcatenateOp::create(
                                       builder, loc,
                                       mlir::RankedTensorType::get({1, n}, element),
                                       mlir::ValueRange(values), 1)
                                       .getResult());
                }
                mlir::Value result = mlir::stablehlo::ConcatenateOp::create(
                                         builder, loc, input_type, mlir::ValueRange(rows), 0)
                                         .getResult();
                if (!node.lower) {
                    result = mlir::stablehlo::TransposeOp::create(
                                 builder, loc, result,
                                 mlir::DenseI64ArrayAttr::get(context, {1, 0}))
                                 .getResult();
                    result = conjugate(result);
                }
                return result;
            }
    };

    class TriangularSolve : public Operation::For<Mln::Sdk::Functional::TriangularSolve> {
        public:
            mlir::Value emit_typed(const Mln::Sdk::Functional::TriangularSolve &node,
                                   Operations &ctx, mlir::OpBuilder &builder,
                                   mlir::Location loc) const override {
                mlir::Value a = ctx.resolve(node.a, builder, loc);
                mlir::Value b = ctx.resolve(node.b, builder, loc);
                auto a_type = mlir::cast<mlir::RankedTensorType>(a.getType());
                auto complex = mlir::dyn_cast<mlir::ComplexType>(a_type.getElementType());
                if (complex) {
                    auto b_type = mlir::cast<mlir::RankedTensorType>(b.getType());
                    auto a_shape = a_type.getShape();
                    auto b_shape = b_type.getShape();
                    if (a_shape.size() != 2 || b_shape.size() != 2 || a_shape[0] < 0 ||
                        a_shape[1] < 0 || b_shape[0] < 0 || b_shape[1] < 0 ||
                        a_shape[0] == 0 || a_shape[0] != a_shape[1] ||
                        (node.left_side ? b_shape[0] : b_shape[1]) != a_shape[0])
                        throw std::invalid_argument(
                            "complex triangular solve currently requires static rank-2 matrices");

                    auto context = builder.getContext();
                    const auto transpose = [&](mlir::Value value) {
                        return mlir::stablehlo::TransposeOp::create(
                                   builder, loc, value,
                                   mlir::DenseI64ArrayAttr::get(context, {1, 0}))
                            .getResult();
                    };
                    const auto conjugate = [&](mlir::Value value) {
                        mlir::Value real =
                            mlir::stablehlo::RealOp::create(builder, loc, value).getResult();
                        mlir::Value imag =
                            mlir::stablehlo::ImagOp::create(builder, loc, value).getResult();
                        imag = mlir::stablehlo::NegOp::create(builder, loc, imag).getResult();
                        return mlir::stablehlo::ComplexOp::create(builder, loc, real, imag)
                            .getResult();
                    };

                    bool transposed = false;
                    if (node.left_side) {
                        if (node.transpose_a == Mln::Sdk::Functional::SolveTranspose::Transpose) {
                            a = transpose(a);
                            transposed = true;
                        } else if (node.transpose_a ==
                                   Mln::Sdk::Functional::SolveTranspose::Adjoint) {
                            a = conjugate(transpose(a));
                            transposed = true;
                        }
                    } else {
                        b = transpose(b);
                        if (node.transpose_a == Mln::Sdk::Functional::SolveTranspose::None) {
                            a = transpose(a);
                            transposed = true;
                        } else if (node.transpose_a ==
                                   Mln::Sdk::Functional::SolveTranspose::Adjoint) {
                            a = conjugate(a);
                        }
                    }

                    const int64_t n = a_shape[0];
                    const int64_t columns = node.left_side ? b_shape[1] : b_shape[0];
                    const bool lower = node.lower != transposed;
                    const int64_t first = lower ? 0 : n - 1;
                    const int64_t end = lower ? n : -1;
                    const int64_t step = lower ? 1 : -1;
                    mlir::Value solution;
                    auto row_type = mlir::RankedTensorType::get({1, columns}, complex);
                    auto scalar_type = mlir::RankedTensorType::get({}, complex);
                    for (int64_t row = first; row != end; row += step) {
                        mlir::Value rhs_row = mlir::stablehlo::SliceOp::create(
                                                  builder, loc, b,
                                                  mlir::DenseI64ArrayAttr::get(context, {row, 0}),
                                                  mlir::DenseI64ArrayAttr::get(
                                                      context, {row + 1, columns}),
                                                  mlir::DenseI64ArrayAttr::get(context, {1, 1}))
                                                  .getResult();
                        const int64_t prefix = lower ? row : n - row - 1;
                        mlir::Value residual = rhs_row;
                        if (prefix > 0) {
                            const int64_t begin = lower ? 0 : row + 1;
                            const int64_t limit = lower ? row : n;
                            mlir::Value row_coefficients = mlir::stablehlo::SliceOp::create(
                                builder, loc, a,
                                mlir::DenseI64ArrayAttr::get(context, {row, begin}),
                                mlir::DenseI64ArrayAttr::get(context, {row + 1, limit}),
                                mlir::DenseI64ArrayAttr::get(context, {1, 1}));
                            mlir::Value known_rows = solution;
                            auto dimensions = mlir::stablehlo::DotDimensionNumbersAttr::get(
                                context, {}, {}, {1}, {0});
                            mlir::Value product = mlir::stablehlo::DotGeneralOp::create(
                                builder, loc, row_type, row_coefficients, known_rows, dimensions,
                                nullptr, nullptr);
                            residual = mlir::stablehlo::SubtractOp::create(
                                           builder, loc,
                                           mlir::ValueRange{rhs_row, product})
                                           .getResult();
                        }
                        if (!node.unit_diagonal) {
                            mlir::Value diagonal = mlir::stablehlo::SliceOp::create(
                                builder, loc, a,
                                mlir::DenseI64ArrayAttr::get(context, {row, row}),
                                mlir::DenseI64ArrayAttr::get(context, {row + 1, row + 1}),
                                mlir::DenseI64ArrayAttr::get(context, {1, 1}));
                            diagonal = mlir::stablehlo::ReshapeOp::create(
                                           builder, loc, scalar_type, diagonal)
                                           .getResult();
                            mlir::Value divisor = mlir::stablehlo::BroadcastInDimOp::create(
                                                      builder, loc, row_type, diagonal,
                                                      mlir::DenseI64ArrayAttr::get(context, {}))
                                                      .getResult();
                            residual = mlir::stablehlo::DivOp::create(
                                           builder, loc,
                                           mlir::ValueRange{residual, divisor})
                                           .getResult();
                        }
                        if (!solution) {
                            solution = residual;
                        } else if (lower) {
                            solution = mlir::stablehlo::ConcatenateOp::create(
                                           builder, loc,
                                           mlir::RankedTensorType::get({row + 1, columns}, complex),
                                           mlir::ValueRange{solution, residual}, 0)
                                           .getResult();
                        } else {
                            solution = mlir::stablehlo::ConcatenateOp::create(
                                           builder, loc,
                                           mlir::RankedTensorType::get({prefix + 1, columns}, complex),
                                           mlir::ValueRange{residual, solution}, 0)
                                           .getResult();
                        }
                    }
                    if (!node.left_side)
                        solution = transpose(solution);
                    return solution;
                }

                mlir::stablehlo::Transpose transpose = mlir::stablehlo::Transpose::NO_TRANSPOSE;
                if (node.transpose_a == Mln::Sdk::Functional::SolveTranspose::Transpose)
                    transpose = mlir::stablehlo::Transpose::TRANSPOSE;
                else if (node.transpose_a == Mln::Sdk::Functional::SolveTranspose::Adjoint)
                    transpose = mlir::stablehlo::Transpose::ADJOINT;
                return mlir::stablehlo::TriangularSolveOp::create(
                           builder, loc, a, b, node.left_side, node.lower,
                           node.unit_diagonal, transpose)
                    .getResult();
            }
    };

    class BatchNormInference : public Operation::For<Mln::Sdk::Functional::BatchNormInference> {
        public:
            mlir::Value emit_typed(const Mln::Sdk::Functional::BatchNormInference &node,
                                   Operations &ctx, mlir::OpBuilder &builder,
                                   mlir::Location loc) const override {
                mlir::Value input = ctx.resolve(node.x, builder, loc);
                return mlir::stablehlo::BatchNormInferenceOp::create(
                           builder, loc, input.getType(), input,
                           ctx.resolve(node.scale, builder, loc),
                           ctx.resolve(node.offset, builder, loc),
                           ctx.resolve(node.mean, builder, loc),
                           ctx.resolve(node.variance, builder, loc),
                           builder.getF32FloatAttr(node.epsilon),
                           builder.getI64IntegerAttr(node.feature_index))
                    .getResult();
            }
    };

    class BatchNormTraining : public Operation::MultiFor<Mln::Sdk::Functional::BatchNormTraining> {
        public:
            std::vector<mlir::Value> emit_typed(const Mln::Sdk::Functional::BatchNormTraining &node,
                                                Operations &ctx, mlir::OpBuilder &builder,
                                                mlir::Location loc) const override {
                mlir::Value input = ctx.resolve(node.x, builder, loc);
                auto operation = mlir::stablehlo::BatchNormTrainingOp::create(
                    builder, loc, input, ctx.resolve(node.scale, builder, loc),
                    ctx.resolve(node.offset, builder, loc), builder.getF32FloatAttr(node.epsilon),
                    builder.getI64IntegerAttr(node.feature_index));
                return {operation.getOutput(), operation.getBatchMean(), operation.getBatchVar()};
            }
    };

    class BatchNormGrad : public Operation::MultiFor<Mln::Sdk::Functional::BatchNormGrad> {
        public:
            std::vector<mlir::Value> emit_typed(const Mln::Sdk::Functional::BatchNormGrad &node,
                                                Operations &ctx, mlir::OpBuilder &builder,
                                                mlir::Location loc) const override {
                auto operation = mlir::stablehlo::BatchNormGradOp::create(
                    builder, loc, ctx.resolve(node.x, builder, loc),
                    ctx.resolve(node.scale, builder, loc), ctx.resolve(node.mean, builder, loc),
                    ctx.resolve(node.variance, builder, loc),
                    ctx.resolve(node.grad_output, builder, loc),
                    builder.getF32FloatAttr(node.epsilon),
                    builder.getI64IntegerAttr(node.feature_index));
                return {operation.getGradOperand(), operation.getGradScale(),
                        operation.getGradOffset()};
            }
    };

    class Einsum : public Operation::For<Mln::Sdk::Functional::Einsum> {
        public:
            mlir::Value emit_typed(const Mln::Sdk::Functional::Einsum &node, Operations &ctx,
                                   mlir::OpBuilder &builder, mlir::Location loc) const override {
                return mlir::stablehlo::EinsumOp::create(
                           builder, loc, result_type(ctx, builder, loc, node.lhs, node.shape),
                           ctx.resolve(node.lhs, builder, loc), ctx.resolve(node.rhs, builder, loc),
                           node.equation)
                    .getResult();
            }
    };

    class UnaryEinsum : public Operation::For<Mln::Sdk::Functional::UnaryEinsum> {
        public:
            mlir::Value emit_typed(const Mln::Sdk::Functional::UnaryEinsum &node, Operations &ctx,
                                   mlir::OpBuilder &builder, mlir::Location loc) const override {
                return mlir::stablehlo::UnaryEinsumOp::create(
                           builder, loc, result_type(ctx, builder, loc, node.x, node.shape),
                           ctx.resolve(node.x, builder, loc), node.equation)
                    .getResult();
            }
    };
}
