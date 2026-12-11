// Minimal standalone driver for the native sky model parser, without Python.
//
// Usage: skymodel_cli <skymodel> [repeats=5]
//
// Runs the same skymodel::Model::ReadHeader() + ReadRows() calls as the
// pybind11 extension, so the difference with lsmtool's native reader is the
// cost of the bindings and astropy Table construction. Header parsing is a
// small C++ stand-in for tableio.processFormatString().

#include "parser.h"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

constexpr std::string_view kCanonical[] = {
    "Name", "Type", "Patch", "Ra", "Dec", "I", "Q", "U", "V", "MajorAxis",
    "MinorAxis", "Orientation", "OrientationIsAbsolute", "ReferenceFrequency",
    "LogarithmicSI", "SpectralIndex", "RotationMeasure", "PolarizationAngle",
    "PolarizedFraction", "Category"};

std::string Lower(std::string_view text) {
  std::string out(text);
  std::ranges::transform(out, out.begin(),
                         [](char c) { return c >= 'A' && c <= 'Z' ? c + ('a' - 'A') : c; });
  return out;
}

std::string_view Trim(std::string_view text) {
  const auto start = text.find_first_not_of(" \t\r'\"");
  if (start == text.npos) return {};
  return text.substr(start, text.find_last_not_of(" \t\r'\"") - start + 1);
}

struct Header {
  std::vector<std::string> names;
  std::vector<double> spectral_default;
};

// Parse e.g. "FORMAT = Name, Type, ..., SpectralIndex='[]', ReferenceFrequency='1e8'".
Header ParseHeader(std::string_view line) {
  if (line.starts_with('#')) line.remove_prefix(1);
  const auto lower = Lower(line);
  auto pos = lower.find("format");
  if (pos == lower.npos) throw std::invalid_argument("No format keyword");
  line.remove_prefix(pos + 6);
  if (const auto eq = line.find('='); eq != line.npos) line.remove_prefix(eq + 1);
  if (Lower(line).find("= format") != std::string::npos) line = line.substr(0, Lower(line).rfind("="));

  // Split on commas outside quotes and brackets.
  std::vector<std::string_view> entries;
  bool quoted = false, bracket = false;
  std::size_t start = 0;
  for (std::size_t i = 0; i != line.size(); ++i) {
    const char c = line[i];
    if (c == '\'' || c == '"') quoted = !quoted;
    if (c == '[') bracket = true;
    if (c == ']') bracket = false;
    if (c == ',' && !quoted && !bracket) {
      entries.push_back(line.substr(start, i - start));
      start = i + 1;
    }
  }
  entries.push_back(line.substr(start));

  Header header;
  for (auto entry : entries) {
    std::string_view value;
    if (const auto eq = entry.find('='); eq != entry.npos) {
      value = Trim(entry.substr(eq + 1));
      entry = entry.substr(0, eq);
    }
    const auto key = Lower(Trim(entry));
    if (key.empty()) continue;
    const auto* found = std::ranges::find_if(kCanonical, [&](std::string_view c) { return Lower(c) == key; });
    if (found == std::end(kCanonical)) throw std::invalid_argument("Unknown column: " + key);
    header.names.emplace_back(*found);
    if (*found == "SpectralIndex") {
      if (value.starts_with('[')) value.remove_prefix(1);
      if (value.ends_with(']')) value.remove_suffix(1);
      while (!(value = Trim(value)).empty()) {
        const auto comma = value.find(',');
        header.spectral_default.push_back(std::stod(std::string(value.substr(0, comma))));
        if (comma == value.npos) break;
        value.remove_prefix(comma + 1);
      }
    }
  }
  return header;
}

std::size_t SourceCount(const skymodel::Model& model) {
  const auto& data = model.columns.front().data;
  return std::get<std::vector<std::string_view>>(data).size();
}

}  // namespace

int main(int argc, char* argv[]) {
  if (argc < 2) {
    std::cerr << "Usage: " << argv[0] << " <skymodel> [repeats=5]\n";
    return 1;
  }
  const std::string filename = argv[1];
  const int repeats = argc > 2 ? std::max(1, std::atoi(argv[2])) : 5;
  constexpr double kHourangleToDegrees = 15.0;

  std::vector<double> times;
  std::size_t sources = 0, patches = 0, skipped = 0;
  try {
    for (int i = 0; i <= repeats; ++i) {  // iteration 0 is a warm-up
      const auto start = std::chrono::steady_clock::now();
      skymodel::Model model;
      const auto header = ParseHeader(model.ReadHeader(filename));
      model.ReadRows(header.names, header.spectral_default, kHourangleToDegrees);
      const std::chrono::duration<double, std::milli> elapsed =
          std::chrono::steady_clock::now() - start;
      if (i > 0) times.push_back(elapsed.count());
      sources = SourceCount(model);
      patches = model.patches.size();
      skipped = model.skipped_nan_rows;
    }
  } catch (const std::exception& e) {
    std::cerr << "Error: " << e.what() << '\n';
    return 1;
  }

  std::ranges::sort(times);
  std::cout << "Sources: " << sources << "\nPatches: " << patches
            << "\nSkipped NaN rows: " << skipped << "\nmin (ms): " << times.front()
            << "\nmedian (ms): " << times[times.size() / 2] << '\n';
}
