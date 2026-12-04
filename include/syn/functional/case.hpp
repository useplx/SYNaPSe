#pragma once

#include "mln/sdk/functional/case.hpp"
#include "syn/operation.hpp"
#include "syn/operations.hpp"

#include "mlir/IR/BuiltinTypes.h"
#include "stablehlo/dialect/StablehloOps.h"

#include <stdexcept>

namespace Syn::Compiler::Functional {
    class Case : public Operation::For<Mln::Sdk::Functional::Case> {
        public:
            mlir::Value emit_typed(const Mln::Sdk::Functional::Case &node, Operations &ctx,
                                   mlir::OpBuilder &builder, mlir::Location loc) const override {
                const mlir::Value index = ctx.resolve(node.index, builder, loc);
                const Mln::Sdk::Tensor &first_result = node.results.front();
                const Police policy = ctx.police_for(first_result.def->policy_path);
                const auto dtype = first_result.dtype ? first_result.dtype : policy.dtype;
                if (!dtype)
                    throw std::invalid_argument("case branch result dtype is not resolved");
                const mlir::Type result_type =
                    tensor_type(first_result, *dtype, *builder.getContext());
                auto operation = mlir::stablehlo::CaseOp::create(
                    builder, loc, mlir::TypeRange{result_type}, index,
                    static_cast<unsigned>(node.results.size()));
                for (std::size_t i = 0; i < node.results.size(); ++i) {
                    mlir::OpBuilder::InsertionGuard guard(builder);
                    mlir::Block &block = operation.getBranches()[i].emplaceBlock();
                    builder.setInsertionPointToStart(&block);
                    const mlir::Value value = ctx.resolve(node.results[i], builder, loc);
                    mlir::stablehlo::ReturnOp::create(builder, loc, value);
                }
                return operation.getResult(0);
            }
    };
}
