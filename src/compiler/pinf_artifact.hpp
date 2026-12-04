#pragma once

#include <pinf/format.hpp>
#include <pinf/runtime.hpp>

#include <atomic>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace Syn::Compiler::Pinf {
    inline std::vector<uint8_t> package(
        std::span<const std::span<const uint8_t>> native_modules) {
        if (native_modules.empty()) return {};
        std::vector<pinf::Artifact> artifacts;
        std::vector<pinf::Record> records;
        std::set<std::string, std::less<>> identities;
        artifacts.reserve(native_modules.size());
        records.reserve(native_modules.size());
        for (const auto bytes : native_modules) {
            auto artifact = pinf::inspect(bytes);
            if (artifact.kind != pinf::Kind::native)
                throw std::runtime_error("PLeX native plugin artifact is not a PINF native module: " +
                                         artifact.id);
            if (!identities.insert(artifact.id).second)
                throw std::runtime_error("duplicate PINF module identity: " + artifact.id);
            artifacts.push_back(std::move(artifact));
            records.push_back({pinf::Section::native, bytes});
        }

        std::string links;
        for (const auto& caller : artifacts) {
            for (const auto& import : caller.imports) {
                const auto separator = import.name.rfind('/');
                const std::string_view qualifier = separator == std::string::npos
                    ? std::string_view{} : std::string_view(import.name).substr(0, separator);
                const std::string method = import.name.substr(
                    separator == std::string::npos ? 0 : separator + 1);
                const pinf::Artifact* provider = nullptr;
                for (const auto& candidate : artifacts) {
                    if (candidate.id == caller.id ||
                        (!qualifier.empty() && qualifier != candidate.id))
                        continue;
                    for (const auto& exported : candidate.exports) {
                        if (exported.name != method || exported.signature != import.signature)
                            continue;
                        if (provider)
                            throw std::runtime_error("ambiguous PINF import: " + import.name);
                        provider = &candidate;
                    }
                }
                if (!provider)
                    throw std::runtime_error("unresolved PINF import in MyeLiN package: " +
                                             caller.id + ":" + import.name);
                links += caller.id + '\t' + import.name + '\t' + provider->id + '\t' +
                         method + '\n';
            }
        }
        if (!links.empty())
            records.push_back({pinf::Section::links,
                {reinterpret_cast<const uint8_t*>(links.data()), links.size()}});

        static std::atomic_uint64_t sequence = 0;
        const auto clock = std::chrono::steady_clock::now().time_since_epoch().count();
        const auto destination = std::filesystem::temp_directory_path() /
            ("plex-plugins-" + std::to_string(clock) + "-" +
             std::to_string(sequence.fetch_add(1, std::memory_order_relaxed)) + ".pinf");
        struct Remove {
            std::filesystem::path path;
            ~Remove() {
                std::error_code error;
                std::filesystem::remove(path, error);
            }
        } remove{destination};
        pinf::write(destination, records);
        std::ifstream input(destination, std::ios::binary);
        if (!input) throw std::runtime_error("cannot read temporary PINF package");
        std::vector<uint8_t> result(std::istreambuf_iterator<char>(input), {});
        if (result.empty()) throw std::runtime_error("temporary PINF package is empty");
        return result;
    }
}
