// SPDX-License-Identifier: AGPL-3.0-or-later
#include "bench.h"
#include "phy/support/resource_grid_impl.h"
#include "phy/upper/sequence_generators/low_papr_sequence_generator_impl.h"
#include "phy/upper/sequence_generators/pseudo_random_generator_impl.h"
#include "phy/upper/signal_processors/ssb/dmrs_pbch_processor_impl.h"
#include "srsran/srsvec/bit.h"

using namespace srsran;

int main(int argc, char** argv) try
{
  if (argc != 6) throw std::runtime_error("Expected operation, input, output, batch, length");
  std::string op(argv[1]);
  unsigned batch = std::stoul(argv[4]), n = std::stoul(argv[5]);
  if (batch != 1 && batch != 32 && batch != 128 && batch != 1024)
    throw std::runtime_error("Unsupported batch");
  if (op == "gold_bits" && n == 768) {
    auto seeds = read_input<uint32_t>(argv[2], batch);
    pseudo_random_generator_impl prg;
    dynamic_bit_buffer bits(n);
    std::vector<uint8_t> out(batch * n);
    measure([&] {
      for (unsigned i = 0; i < batch; ++i) {
        prg.init(seeds[i]);
        prg.advance(7);
        prg.generate(bits);
        srsvec::bit_unpack(span<uint8_t>(out).subspan(i * n, n), bits);
      }
    }, [&] { save_output(argv[3], out); });
  } else if (op == "low_papr" && n == 144) {
    auto args = read_input<int64_t>(argv[2], batch * 4);
    low_papr_sequence_generator_impl generator;
    std::vector<cf_t> out(batch * n);
    measure([&] {
      for (unsigned i = 0; i < batch; ++i) {
        generator.generate(span<cf_t>(out).subspan(i * n, n), args[i], args[batch + i],
                           args[2 * batch + i], args[3 * batch + i]);
      }
    }, [&] { save_output(argv[3], out); });
  } else if (op == "pbch_generate_map" && batch == 1 && n == 240) {
    auto args = read_input<uint32_t>(argv[2], 3);
    dmrs_pbch_processor::config_t cfg{};
    cfg.phys_cell_id = args[0];
    cfg.ssb_idx = args[1];
    cfg.L_max = args[2];
    cfg.amplitude = 1.0F;
    cfg.ports.push_back(0);
    dmrs_pbch_processor_impl processor(std::make_unique<pseudo_random_generator_impl>());
    resource_grid_impl grid(1, 4, n);
    measure([&] {
      grid.set_all_zero();
      processor.map(grid.get_writer(), cfg);
    }, [&] {
      std::vector<cf_t> out(4 * n);
      for (unsigned i = 0; i < 4; ++i)
        grid.get_reader().get(span<cf_t>(out).subspan(i * n, n), 0, i, 0);
      save_output(argv[3], out);
    });
  } else throw std::runtime_error("Unsupported sequence operation or length");
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}
