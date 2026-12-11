#ifndef LSMTOOL_SKYMODEL_PARSER_H_
#define LSMTOOL_SKYMODEL_PARSER_H_

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

namespace skymodel {

enum class Kind { kText, kNumber, kRa, kDec, kSpectral };

struct ColumnSpec {
  std::string_view name;
  Kind kind;
  std::size_t text_width = 0;
};

struct NumberData {
  std::variant<std::vector<std::int64_t>, std::vector<double>> values;
  std::vector<std::uint8_t> mask;
};

struct SpectralData {
  std::vector<double> values;
  std::vector<std::size_t> offsets{0};
  std::size_t width = 1;
};

struct Column {
  ColumnSpec spec;
  std::variant<std::vector<std::string_view>, NumberData, SpectralData> data;
};

struct Model {
  // Header, text columns and patch names refer to this buffer.
  std::string file;
  std::vector<Column> columns;
  std::vector<std::pair<std::string_view, std::array<double, 2>>> patches;
  std::size_t skipped_nan_rows = 0;

  std::string_view ReadHeader(const std::string& filename);
  void ReadRows(const std::vector<std::string>& names,
                const std::vector<double>& spectral_default,
                double hourangle_to_degrees);

 private:
  std::string_view rows_;
};

}  // namespace skymodel

#endif
