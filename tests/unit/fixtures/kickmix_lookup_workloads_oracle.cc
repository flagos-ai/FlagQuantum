#include <iostream>
#include <string_view>
#include "kickmix/gen/lookup/gen_lookup.h"

using namespace kickmix;

int main(int argc, char **argv) {
    if (argc == 5 && std::string_view(argv[1]) == "empty") {
        size_t n = std::stoul(argv[2]);
        bool controlled = std::string_view(argv[3]) == "1";
        CircuitBuilder builder;
        auto address = builder.append_register(n);
        auto enable = builder.append_register(controlled ? 1 : 0);
        auto output = builder.append_register(1);
        auto clean = builder.reserve_qubits(n);
        CircuitGenCtx ctx{.clean_workspace = clean};
        builder.mut.clear();
        try {
            gen_lookup(builder, ctx, stride_span_z::repeat_false(0), address, output,
                       argv[4][0], controlled ? QubitOrTrue(enable[0]) : QubitOrTrue(true));
        } catch (const std::invalid_argument &error) {
            std::cerr << error.what();
            return 3;
        }
        std::cout << builder.finish_circuit().str();
        return 0;
    }
    if (argc != 2) return 2;
    CircuitBuilder builder;
    auto address = builder.append_register(8);
    auto output = builder.append_register(30);
    auto table_bits = builder.append_classical_register(30 << 8);
    auto clean = builder.reserve_qubits(10);
    CircuitGenCtx ctx{.clean_workspace = clean};
    builder.mut.clear();
    if (std::string_view(argv[1]) == "erase") {
        gen_unlookup(builder, ctx, table_bits, address, output);
    } else {
        gen_lookup(builder, ctx, table_bits, address, output, 'X', true);
    }
    std::cout << builder.finish_circuit().str();
}
