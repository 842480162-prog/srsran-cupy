// SPDX-License-Identifier: AGPL-3.0-or-later
#pragma once
#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

template <typename T>
std::vector<T> read_input(const char* path, size_t count)
{
  std::ifstream stream(path, std::ios::binary);
  std::vector<T> data(count);
  if (!stream.read(reinterpret_cast<char*>(data.data()), count * sizeof(T)) || stream.peek() != EOF)
    throw std::runtime_error("Incorrect input size");
  return data;
}

template <typename T>
void save_output(const char* path, const std::vector<T>& data)
{
  std::ofstream stream(path, std::ios::binary);
  stream.exceptions(std::ios::badbit | std::ios::failbit);
  stream.write(reinterpret_cast<const char*>(data.data()), data.size() * sizeof(T));
  stream.close();
}

// The Python driver validates this process's untimed result before allowing timing.
template <class Run, class Save>
void measure(Run run, Save save)
{
  run();
  save();
  std::cout << "READY" << std::endl;
  unsigned warmup, repeats;
  if (!(std::cin >> warmup >> repeats)) return;
  for (unsigned i = 0; i < warmup; ++i) run();
  using Clock = std::chrono::steady_clock;
  std::vector<double> times(repeats);
  for (auto& ms : times) {
    auto start = Clock::now();
    run();
    auto end = Clock::now();
    ms = std::chrono::duration<double, std::milli>(end - start).count();
  }
  for (double ms : times) std::cout << std::setprecision(12) << ms << '\n';
}
