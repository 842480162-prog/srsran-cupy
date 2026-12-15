// SPDX-License-Identifier: AGPL-3.0-or-later
#include "bench.h"
#include "phy/generic_functions/dft_processor_generic_impl.h"
#include "phy/lower/modulation/ofdm_modulator_impl.h"
#include "phy/lower/modulation/ofdm_demodulator_impl.h"
#include "phy/support/resource_grid_impl.h"

using namespace srsran;

int main(int argc, char** argv) try
{
  if (argc != 6) throw std::runtime_error("Expected operation, input, output, RB, DFT size");
  std::string op(argv[1]);
  unsigned rb = std::stoul(argv[4]), n = std::stoul(argv[5]);
  if (!((rb == 24 && n == 512) || (rb == 192 && n == 4096)))
    throw std::runtime_error("Unsupported OFDM configuration");
  constexpr unsigned symbols = 14;
  unsigned width = 12 * rb;
  resource_grid_impl grid(1, symbols, width);
  dft_processor::configuration cfg{n, op == "modulate" ? dft_processor::direction::INVERSE :
                                                         dft_processor::direction::DIRECT};
  auto dft = std::make_unique<dft_processor_generic_impl>(cfg);
  if (!dft->is_valid()) throw std::runtime_error("DFT size unavailable");
  if (op == "modulate") {
    ofdm_modulator_common_configuration common{std::move(dft)};
    ofdm_modulator_configuration config{1, rb, n, cyclic_prefix::NORMAL, 1.0F, 3.5e9};
    ofdm_slot_modulator_impl mod(config, std::make_unique<ofdm_symbol_modulator_impl>(common, config));
    auto in = read_input<cf_t>(argv[2], width * symbols);
    for (unsigned i = 0; i < symbols; ++i)
      grid.get_writer().put(0, i, 0, span<const cf_t>(in).subspan(i * width, width));
    std::vector<cf_t> out(mod.get_slot_size(0));
    measure([&]{ mod.modulate(out, grid.get_reader(), 0, 0); }, [&]{ save_output(argv[3], out); });
  } else if (op == "demodulate") {
    ofdm_demodulator_common_configuration common{std::move(dft)};
    ofdm_demodulator_configuration config{1, rb, n, cyclic_prefix::NORMAL, 0, 1.0F / n, 3.5e9};
    ofdm_slot_demodulator_impl dem(config, std::make_unique<ofdm_symbol_demodulator_impl>(common, config));
    auto in = read_input<cf_t>(argv[2], dem.get_slot_size(0));
    measure([&]{ dem.demodulate(grid.get_writer(), in, 0, 0); }, [&]{
      std::vector<cf_t> out(width * symbols);
      for (unsigned i = 0; i < symbols; ++i)
        grid.get_reader().get(span<cf_t>(out).subspan(i * width, width), 0, i, 0);
      save_output(argv[3], out);
    });
  } else throw std::runtime_error("Unknown OFDM operation");
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}
