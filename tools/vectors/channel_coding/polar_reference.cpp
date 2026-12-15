// SPDX-License-Identifier: AGPL-3.0-or-later
// Emit intermediate values from the srsRAN release_25_10 scalar implementations.
#include "crc_calculator_generic_impl.h"
#include "polar_allocator_impl.h"
#include "polar_code_impl.h"
#include "polar_deallocator_impl.h"
#include "polar_decoder_impl.h"
#include "polar_encoder_impl.h"
#include "polar_rate_dematcher_impl.h"
#include "polar_rate_matcher_impl.h"
#include "srsran/ran/uci/uci_info.h"
#include <iostream>
#include <memory>
#include <vector>

using namespace srsran;

template <typename Range>
void write_array(const char* name, const Range& values)
{
  std::cout << ",\"" << name << "\":[";
  const char* separator = "";
  for (auto value : values) {
    std::cout << separator << static_cast<int>(value);
    separator = ",";
  }
  std::cout << ']';
}

int main()
{
  struct configuration {
    unsigned k;
    unsigned e;
    uint8_t n_max;
    bool ibil;
  };
  const configuration cases[] = {{18, 45, 10, true},
                                  {18, 38, 10, true},
                                  {20, 280, 10, true},
                                  {25, 250, 10, true},
                                  {31, 312, 10, true},
                                  {191, 600, 10, true},
                                  {518, 1500, 10, true},
                                  {56, 512, 9, false},
                                  {56, 864, 9, false}};
  polar_code_impl code;
  polar_allocator_impl allocator;
  polar_encoder_impl encoder;
  polar_rate_matcher_impl matcher;
  polar_rate_dematcher_impl dematcher;
  polar_decoder_impl decoder(std::make_unique<polar_encoder_impl>(), 10);
  polar_deallocator_impl deallocator;

  unsigned state = 0x925107;
  auto random = [&state]() {
    state = 1664525U * state + 1013904223U;
    return state >> 16;
  };
  std::cout << "{\"version\":\"release_25_10\",\"cases\":[\n";
  const char* separator = "";
  for (const auto& config : cases) {
    code.set(config.k, config.e, config.n_max, config.ibil ? polar_code_ibil::present : polar_code_ibil::not_present);
    const auto& mask = code.get_K_set();
    std::vector<uint16_t> information;
    mask.for_each(0, mask.size(), [&information](uint16_t index) { information.push_back(index); });
    std::vector<uint8_t> message(config.k), allocated(code.get_N()), encoded(code.get_N()), transmitted(config.e);
    std::vector<log_likelihood_ratio> llr(config.e), recovered(code.get_N());
    std::vector<uint8_t> decoded(code.get_N()), deallocated(config.k);
    for (auto& bit : message) {
      bit = random() & 1U;
    }
    allocator.allocate(allocated, message, code);
    encoder.encode(encoded, allocated, code.get_n());
    matcher.rate_match(transmitted, encoded, code);
    for (unsigned mode = 0; mode < 2; ++mode) {
      for (unsigned i = 0; i < config.e; ++i) {
        int magnitude = mode == 0 ? 100 : static_cast<int>(random() % 121U) - 30;
        llr[i] = transmitted[i] == 0 ? magnitude : -magnitude;
      }
      dematcher.rate_dematch(recovered, llr, code);
      decoder.decode(decoded, recovered, code);
      deallocator.deallocate(deallocated, decoded, code);
      std::cout << separator << "{\"k\":" << config.k << ",\"e\":" << config.e << ",\"n_max\":"
                << unsigned(config.n_max) << ",\"ibil\":" << std::boolalpha << config.ibil
                << ",\"noiseless\":" << (mode == 0);
      write_array("information", information);
      write_array("parity", code.get_PC_set().first(code.get_nPC()));
      write_array("message", message);
      write_array("allocated", allocated);
      write_array("encoded", encoded);
      write_array("transmitted", transmitted);
      write_array("llr", llr);
      write_array("recovered", recovered);
      write_array("decoded", decoded);
      write_array("deallocated", deallocated);
      std::cout << '}';
      separator = ",\n";
    }
  }
  // Assemble UCI as specified in TS 38.212 §6.3.1.2–6.3.1.5 with upstream CRC and
  // Polar operators, using the release's UCI code-block and CRC-size selectors.
  const std::pair<unsigned, unsigned> uci_cases[] = {
      {12, 180}, {19, 250}, {20, 312}, {359, 1088}, {360, 1086}, {360, 1088}, {1013, 3000}, {1013, 3001}};
  crc_calculator_generic_impl crc6(crc_generator_poly::CRC6), crc11(crc_generator_poly::CRC11);
  std::cout << "\n],\"uci_cases\":[\n";
  separator = "";
  for (auto [a, e] : uci_cases) {
    unsigned blocks = get_nof_uci_codeblocks(a, e);
    unsigned crc_bits = get_uci_crc_size(a);
    unsigned e_block = e / blocks;
    unsigned k = (a + blocks - 1) / blocks + crc_bits;
    const auto& crc = crc_bits == 6 ? crc6 : crc11;
    code.set(k, e_block, 10, polar_code_ibil::present);
    std::vector<uint8_t> payload(a), protected_bits(k), allocated(code.get_N()), encoded(code.get_N());
    std::vector<uint8_t> transmitted(e), bad_crc(e);
    for (auto& bit : payload) {
      bit = random() & 1U;
    }
    unsigned filler = a % blocks;
    for (unsigned block = 0, cursor = 0; block < blocks; ++block) {
      for (unsigned i = 0; i < k - crc_bits; ++i) {
        protected_bits[i] = i < filler ? 0 : payload[cursor++];
      }
      unsigned checksum = crc.calculate_bit(span<const uint8_t>(protected_bits).first(k - crc_bits));
      for (unsigned i = 0; i < crc_bits; ++i) {
        protected_bits[k - crc_bits + i] = (checksum >> (crc_bits - 1 - i)) & 1U;
      }
      allocator.allocate(allocated, protected_bits, code);
      encoder.encode(encoded, allocated, code.get_n());
      auto tx_block = span<uint8_t>(transmitted).subspan(block * e_block, e_block);
      auto bad_block = span<uint8_t>(bad_crc).subspan(block * e_block, e_block);
      matcher.rate_match(tx_block, encoded, code);
      // Flip one CRC bit in the last block and encode it without channel noise.
      if (block + 1 == blocks) {
        protected_bits.back() ^= 1;
        allocator.allocate(allocated, protected_bits, code);
        encoder.encode(encoded, allocated, code.get_n());
        matcher.rate_match(bad_block, encoded, code);
      } else {
        std::copy(tx_block.begin(), tx_block.end(), bad_block.begin());
      }
      filler = 0;
    }
    std::cout << separator << "{\"payload_length\":" << a << ",\"e\":" << e << ",\"blocks\":" << blocks;
    write_array("payload", payload);
    write_array("transmitted", transmitted);
    write_array("bad_crc", bad_crc);
    std::cout << '}';
    separator = ",\n";
  }
  std::cout << "\n]}\n";
}
