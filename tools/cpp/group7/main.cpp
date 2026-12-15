// SPDX-License-Identifier: AGPL-3.0-or-later
#include "bench.h"
#include "phy/upper/channel_coding/crc_calculator_generic_impl.h"
#include "phy/upper/channel_coding/short/short_block_detector_impl.h"
#include "phy/upper/channel_coding/short/short_block_encoder_impl.h"
#include "phy/upper/channel_coding/polar/polar_allocator_impl.h"
#include "phy/upper/channel_coding/polar/polar_code_impl.h"
#include "phy/upper/channel_coding/polar/polar_encoder_impl.h"
#include "phy/upper/channel_coding/polar/polar_decoder_impl.h"
#include "phy/upper/channel_coding/polar/polar_deallocator_impl.h"
#include "phy/upper/channel_coding/polar/polar_rate_dematcher_impl.h"
#include "phy/upper/channel_coding/polar/polar_rate_matcher_impl.h"
#include "phy/upper/channel_processors/uci/uci_decoder_impl.h"
#include "srsran/ran/uci/uci_info.h"

using namespace srsran;

// release_25_10 supplies the component encoders, but no all-in-one UCI encoder.
struct uci_tx {
  short_block_encoder_impl short_encoder;
  crc_calculator_generic_impl crc6{crc_generator_poly::CRC6}, crc11{crc_generator_poly::CRC11};
  polar_code_impl code;
  polar_allocator_impl allocator;
  polar_encoder_impl encoder;
  polar_rate_matcher_impl matcher;
  std::array<uint8_t, 1024> bits, allocated, encoded;

  void run(span<uint8_t> out, span<const uint8_t> in)
  {
    if (in.size() <= 11) {
      short_encoder.encode(out, in, modulation_scheme::QPSK);
      return;
    }
    unsigned blocks = get_nof_uci_codeblocks(in.size(), out.size());
    unsigned crc_len = get_uci_crc_size(in.size());
    unsigned payload = (in.size() + blocks - 1) / blocks;
    unsigned k = payload + crc_len, e = out.size() / blocks;
    auto& crc = crc_len == 6 ? crc6 : crc11;
    code.set(k, e, 10, polar_code_ibil::present);
    auto u = span<uint8_t>(allocated).first(code.get_N());
    auto x = span<uint8_t>(encoded).first(code.get_N());
    unsigned cursor = 0;
    for (unsigned block = 0; block < blocks; ++block) {
      unsigned pad = block == 0 ? in.size() % blocks : 0;
      for (unsigned i = 0; i < payload; ++i) bits[i] = i < pad ? 0 : in[cursor++];
      auto checksum = crc.calculate_bit(span<const uint8_t>(bits).first(payload));
      for (unsigned i = 0; i < crc_len; ++i) bits[payload + i] = (checksum >> (crc_len - 1 - i)) & 1;
      allocator.allocate(u, span<const uint8_t>(bits).first(k), code);
      encoder.encode(x, u, code.get_n());
      matcher.rate_match(out.subspan(block * e, e), x, code);
    }
    if (out.size() % blocks) out.back() = 0;
  }
};

int main(int argc, char** argv) try
{
  if (argc != 7) throw std::runtime_error("Expected operation, input, output, A, E, batch");
  std::string op(argv[1]);
  unsigned a = std::stoul(argv[4]), e = std::stoul(argv[5]), batch = std::stoul(argv[6]);
  if (!((a == 11 && e == 58) || (a == 20 && e == 312) || (a == 360 && e == 1200) ||
        (a == 1013 && e == 3000)) || (batch != 1 && batch != 32))
    throw std::runtime_error("Unsupported UCI configuration");
  if (op == "encode") {
    uci_tx tx;
    auto in = read_input<uint8_t>(argv[2], batch * a);
    std::vector<uint8_t> out(batch * e);
    measure([&]{
      for (unsigned i = 0; i < batch; ++i)
        tx.run(span<uint8_t>(out).subspan(i * e, e), span<const uint8_t>(in).subspan(i * a, a));
    }, [&]{ save_output(argv[3], out); });
  } else if (op == "decode") {
    uci_decoder_impl rx(std::make_unique<short_block_detector_impl>(), std::make_unique<polar_code_impl>(),
                        std::make_unique<polar_rate_dematcher_impl>(),
                        std::make_unique<polar_decoder_impl>(std::make_unique<polar_encoder_impl>(), 10),
                        std::make_unique<polar_deallocator_impl>(),
                        std::make_unique<crc_calculator_generic_impl>(crc_generator_poly::CRC6),
                        std::make_unique<crc_calculator_generic_impl>(crc_generator_poly::CRC11));
    auto raw = read_input<int8_t>(argv[2], batch * e);
    std::vector<log_likelihood_ratio> in(raw.begin(), raw.end());
    std::vector<uint8_t> out(batch * a);
    std::vector<uci_status> status(batch);
    measure([&]{
      for (unsigned i = 0; i < batch; ++i)
        status[i] = rx.decode(span<uint8_t>(out).subspan(i * a, a),
                              span<const log_likelihood_ratio>(in).subspan(i * e, e), {modulation_scheme::QPSK});
    }, [&]{
      for (auto s : status) if (s != uci_status::valid) throw std::runtime_error("Invalid UCI decode");
      save_output(argv[3], out);
    });
  } else throw std::runtime_error("Unknown UCI operation");
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}
