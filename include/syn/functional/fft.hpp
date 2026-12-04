#pragma once

#include "mln/sdk/functional/fft.hpp"
#include "syn/operation.hpp"
#include "syn/operations.hpp"

#include "mlir/IR/BuiltinTypes.h"
#include "stablehlo/dialect/StablehloOps.h"

#include <stdexcept>

namespace Syn::Compiler::Functional {
    class Fft : public Operation::For<Mln::Sdk::Functional::Fft> {
        public:
            mlir::Value emit_typed(const Mln::Sdk::Functional::Fft &node, Operations &ctx,
                                   mlir::OpBuilder &builder, mlir::Location loc) const override {
                if (node.lengths.empty() || node.lengths.size() > node.x.shape.size())
                    throw std::invalid_argument("FFT length rank must be between one and input rank");
                for (int64_t length : node.lengths)
                    if (length <= 0)
                        throw std::invalid_argument("FFT lengths must be positive");
                    else if ((length & (length - 1)) != 0)
                        throw std::invalid_argument(
                            "the pinned IREE FFT lowering requires power-of-two lengths");
                if (node.x.dtype && (*node.x.dtype == Mln::DType::Float64 ||
                                     *node.x.dtype == Mln::DType::Complex128))
                    throw std::invalid_argument(
                        "the pinned IREE FFT lowering does not support f64 or c128 transforms");

                mlir::Value input = ctx.resolve(node.x, builder, loc);
                auto input_type = mlir::cast<mlir::RankedTensorType>(input.getType());
                mlir::Type element_type = input_type.getElementType();
                mlir::stablehlo::FftType fft_type = mlir::stablehlo::FftType::FFT;
                switch (node.type) {
                case Mln::Sdk::Functional::FftType::Fft:
                    fft_type = mlir::stablehlo::FftType::FFT;
                    break;
                case Mln::Sdk::Functional::FftType::Ifft:
                    fft_type = mlir::stablehlo::FftType::IFFT;
                    break;
                case Mln::Sdk::Functional::FftType::Rfft:
                    fft_type = mlir::stablehlo::FftType::RFFT;
                    element_type = mlir::ComplexType::get(element_type);
                    break;
                case Mln::Sdk::Functional::FftType::Irfft:
                    fft_type = mlir::stablehlo::FftType::IRFFT;
                    if (const auto complex = mlir::dyn_cast<mlir::ComplexType>(element_type))
                        element_type = complex.getElementType();
                    else
                        throw std::invalid_argument("IRFFT expects a complex input tensor");
                    break;
                }

                const auto result_type = mlir::RankedTensorType::get(
                    mlir_shape(node.signature()), element_type);
                return mlir::stablehlo::FftOp::create(
                           builder, loc, result_type, input, fft_type,
                           mlir::DenseI64ArrayAttr::get(builder.getContext(), node.lengths))
                    .getResult();
            }
    };
}
