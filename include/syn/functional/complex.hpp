#pragma once

#include "mln/sdk/functional/complex.hpp"
#include "syn/operation.hpp"
#include "syn/operations.hpp"

#include "stablehlo/dialect/StablehloOps.h"

namespace Syn::Compiler::Functional {
    class Complex : public Operation::For<Mln::Sdk::Functional::Complex> {
        public:
            mlir::Value emit_typed(const Mln::Sdk::Functional::Complex &node, Operations &ctx,
                                   mlir::OpBuilder &builder, mlir::Location loc) const override {
                return mlir::stablehlo::ComplexOp::create(builder, loc,
                                                          ctx.resolve(node.real, builder, loc),
                                                          ctx.resolve(node.imaginary, builder, loc))
                    .getResult();
            }
    };
}
