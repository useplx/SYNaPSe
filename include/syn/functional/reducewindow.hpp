#pragma once

#include "mln/sdk/functional/reducewindow.hpp"
#include "syn/operation.hpp"
#include "syn/operations.hpp"

#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "stablehlo/dialect/StablehloOps.h"

#include <stdexcept>

namespace Syn::Compiler::Functional {
    class ReduceWindow : public Operation::For<Mln::Sdk::Functional::ReduceWindow> {
        public:
            mlir::Value emit_typed(const Mln::Sdk::Functional::ReduceWindow &node,
                                   Operations &ctx, mlir::OpBuilder &builder,
                                   mlir::Location loc) const override {
                const mlir::Value input = ctx.resolve(node.x, builder, loc);
                const mlir::Value initial = ctx.resolve(node.initial, builder, loc);
                const auto rank = node.dimensions.size();
                const std::vector<int64_t> strides =
                    node.strides.empty() ? std::vector<int64_t>(rank, 1) : node.strides;
                const std::vector<int64_t> base_dilations =
                    node.base_dilations.empty() ? std::vector<int64_t>(rank, 1)
                                                : node.base_dilations;
                const std::vector<int64_t> window_dilations =
                    node.window_dilations.empty() ? std::vector<int64_t>(rank, 1)
                                                  : node.window_dilations;
                std::vector<int64_t> padding = node.padding.empty()
                                                   ? std::vector<int64_t>(rank * 2, 0)
                                                   : node.padding;
                auto &context = *builder.getContext();
                const auto padding_type =
                    mlir::RankedTensorType::get({static_cast<int64_t>(rank), 2},
                                                builder.getI64Type());
                const auto padding_attr = mlir::DenseIntElementsAttr::get(padding_type, padding);
                const auto result_type = mlir::RankedTensorType::get(
                    mlir_shape(node.signature()),
                    mlir::cast<mlir::RankedTensorType>(input.getType()).getElementType());
                auto reduction = mlir::stablehlo::ReduceWindowOp::create(
                    builder, loc, result_type, input, initial,
                    mlir::DenseI64ArrayAttr::get(&context, node.dimensions),
                    mlir::DenseI64ArrayAttr::get(&context, strides),
                    mlir::DenseI64ArrayAttr::get(&context, base_dilations),
                    mlir::DenseI64ArrayAttr::get(&context, window_dilations), padding_attr);

                mlir::OpBuilder::InsertionGuard guard(builder);
                const mlir::Type scalar_type = initial.getType();
                mlir::Block *body = builder.createBlock(
                    &reduction.getBody(), {}, {scalar_type, scalar_type}, {loc, loc});
                builder.setInsertionPointToStart(body);
                mlir::Value result;
                switch (node.reduction) {
                case Mln::Sdk::Functional::Reduction::Add:
                    result = mlir::stablehlo::AddOp::create(builder, loc, body->getArgument(0),
                                                            body->getArgument(1)).getResult();
                    break;
                case Mln::Sdk::Functional::Reduction::Multiply:
                    result = mlir::stablehlo::MulOp::create(builder, loc, body->getArgument(0),
                                                            body->getArgument(1)).getResult();
                    break;
                case Mln::Sdk::Functional::Reduction::Maximum:
                case Mln::Sdk::Functional::Reduction::Minimum:
                    if (mlir::isa<mlir::ComplexType>(
                            mlir::cast<mlir::RankedTensorType>(scalar_type).getElementType()))
                        throw std::invalid_argument(
                            "ordered reduce-window is undefined for complex tensors");
                    result = node.reduction == Mln::Sdk::Functional::Reduction::Maximum
                                 ? mlir::stablehlo::MaxOp::create(builder, loc, body->getArgument(0),
                                                                 body->getArgument(1)).getResult()
                                 : mlir::stablehlo::MinOp::create(builder, loc, body->getArgument(0),
                                                                 body->getArgument(1)).getResult();
                    break;
                case Mln::Sdk::Functional::Reduction::And:
                    result = mlir::stablehlo::AndOp::create(builder, loc, body->getArgument(0),
                                                            body->getArgument(1)).getResult();
                    break;
                case Mln::Sdk::Functional::Reduction::Or:
                    result = mlir::stablehlo::OrOp::create(builder, loc, body->getArgument(0),
                                                           body->getArgument(1)).getResult();
                    break;
                case Mln::Sdk::Functional::Reduction::Xor:
                    result = mlir::stablehlo::XorOp::create(builder, loc, body->getArgument(0),
                                                            body->getArgument(1)).getResult();
                    break;
                }
                mlir::stablehlo::ReturnOp::create(builder, loc, result);
                return reduction.getResult(0);
            }
    };
}
