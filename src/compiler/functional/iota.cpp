#include "syn/functional/iota.hpp"
#include "mln/error.hpp"
#include "mln/sdk/functional/iota.hpp"
#include "syn/dynamic_shape.hpp"
#include "syn/errors/graph.hpp"
#include "syn/operations.hpp"

#include "mlir/IR/BuiltinTypes.h"

#include "stablehlo/dialect/StablehloOps.h"

#include <stdexcept>

namespace Syn::Compiler::Functional {
    mlir::Value Iota::emit_typed(const Mln::Sdk::Functional::Iota &iota, Operations &ctx,
                                 mlir::OpBuilder &builder, mlir::Location loc) const {
        (void)ctx;

        for (int64_t dimension : iota.shape)
            if (dimension == Mln::Sdk::Tensor::Dynamic)
                raise(Errors::Graph::Iota::Shape::Dynamic);
        if (iota.dimension < 0 || iota.dimension >= static_cast<int64_t>(iota.shape.size()))
            raise(Errors::Graph::Iota::Dimension::Invalid);

        auto element_type = dtype_to_mlir_type(iota.dtype, *builder.getContext());
        if (const auto complex = mlir::dyn_cast<mlir::ComplexType>(element_type)) {
            const auto component_type = complex.getElementType();
            const auto component_result_type =
                mlir::RankedTensorType::get(mlir_shape(iota.shape), component_type);
            mlir::Value real = mlir::stablehlo::IotaOp::create(
                                   builder, loc, component_result_type,
                                   static_cast<uint64_t>(iota.dimension))
                                   .getResult();
            const auto scalar_type = mlir::RankedTensorType::get({}, component_type);
            mlir::Value zero = mlir::stablehlo::ConstantOp::create(
                                   builder, loc,
                                   mlir::DenseElementsAttr::get(scalar_type,
                                                                builder.getZeroAttr(component_type)))
                                   .getResult();
            mlir::Value imaginary = mlir::stablehlo::BroadcastInDimOp::create(
                                        builder, loc, component_result_type, zero,
                                        llvm::ArrayRef<int64_t>{})
                                        .getResult();
            return mlir::stablehlo::ComplexOp::create(builder, loc, real, imaginary).getResult();
        }
        auto result_type = mlir::RankedTensorType::get(mlir_shape(iota.shape), element_type);
        return mlir::stablehlo::IotaOp::create(builder, loc, result_type,
                                               static_cast<uint64_t>(iota.dimension))
            .getResult();
    }
}
