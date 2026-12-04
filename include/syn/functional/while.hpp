#pragma once

#include "mln/sdk/functional/while.hpp"
#include "syn/operation.hpp"
#include "syn/operations.hpp"

#include "stablehlo/dialect/StablehloOps.h"

namespace Syn::Compiler::Functional {
    class While : public Operation::For<Mln::Sdk::Functional::While> {
        public:
            mlir::Value emit_typed(const Mln::Sdk::Functional::While &node, Operations &ctx,
                                   mlir::OpBuilder &builder, mlir::Location loc) const override {
                mlir::Value initial = ctx.resolve(node.initial, builder, loc);
                auto operation = mlir::stablehlo::WhileOp::create(
                    builder, loc, mlir::TypeRange{initial.getType()}, mlir::ValueRange{initial});

                {
                    mlir::OpBuilder::InsertionGuard guard(builder);
                    mlir::Block &block = operation.getCond().emplaceBlock();
                    block.addArgument(initial.getType(), loc);
                    builder.setInsertionPointToStart(&block);
                    ctx.seed(node.condition_argument.def.get(), block.getArgument(0));
                    mlir::Value predicate = ctx.resolve(node.condition_result, builder, loc);
                    mlir::stablehlo::ReturnOp::create(builder, loc, predicate);
                }

                {
                    mlir::OpBuilder::InsertionGuard guard(builder);
                    mlir::Block &block = operation.getBody().emplaceBlock();
                    block.addArgument(initial.getType(), loc);
                    builder.setInsertionPointToStart(&block);
                    ctx.seed(node.body_argument.def.get(), block.getArgument(0));
                    mlir::Value next = ctx.resolve(node.body_result, builder, loc);
                    mlir::stablehlo::ReturnOp::create(builder, loc, next);
                }

                return operation.getResult(0);
            }
    };
}
