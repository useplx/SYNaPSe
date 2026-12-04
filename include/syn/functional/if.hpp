#pragma once

#include "mln/sdk/functional/if.hpp"
#include "syn/operation.hpp"
#include "syn/operations.hpp"

#include "mlir/IR/BuiltinTypes.h"
#include "stablehlo/dialect/StablehloOps.h"

namespace Syn::Compiler::Functional {
    class If : public Operation::For<Mln::Sdk::Functional::If> {
        public:
            mlir::Value emit_typed(const Mln::Sdk::Functional::If &node, Operations &ctx,
                                   mlir::OpBuilder &builder, mlir::Location loc) const override {
                const mlir::Value predicate = ctx.resolve(node.predicate, builder, loc);
                const Police policy = ctx.police_for(node.true_result.def->policy_path);
                const auto dtype = node.true_result.dtype ? node.true_result.dtype : policy.dtype;
                if (!dtype)
                    throw std::invalid_argument("if branch result dtype is not resolved");
                const mlir::Type result_type = tensor_type(node.true_result, *dtype,
                                                           *builder.getContext());
                auto operation = mlir::stablehlo::IfOp::create(
                    builder, loc, mlir::TypeRange{result_type}, predicate);
                const auto emit_branch = [&](mlir::Region &region, const Mln::Sdk::Tensor &result) {
                    mlir::OpBuilder::InsertionGuard guard(builder);
                    mlir::Block &block = region.emplaceBlock();
                    builder.setInsertionPointToStart(&block);
                    const mlir::Value value = ctx.resolve(result, builder, loc);
                    mlir::stablehlo::ReturnOp::create(builder, loc, value);
                };
                emit_branch(operation.getTrueBranch(), node.true_result);
                emit_branch(operation.getFalseBranch(), node.false_result);
                return operation.getResult(0);
            }
    };
}
