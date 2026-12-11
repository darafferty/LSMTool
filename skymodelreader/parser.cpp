#include "parser.h"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <fstream>
#include <stdexcept>

namespace skymodel {
namespace {

constexpr ColumnSpec kColumns[] = {
    {"Name", Kind::kText, 100},
    {"Type", Kind::kText, 100},
    {"Patch", Kind::kText, 100},
    {"Ra", Kind::kRa},
    {"Dec", Kind::kDec},
    {"I", Kind::kNumber},
    {"Q", Kind::kNumber},
    {"U", Kind::kNumber},
    {"V", Kind::kNumber},
    {"MajorAxis", Kind::kNumber},
    {"MinorAxis", Kind::kNumber},
    {"Orientation", Kind::kNumber},
    {"OrientationIsAbsolute", Kind::kText, 5},
    {"ReferenceFrequency", Kind::kNumber},
    {"LogarithmicSI", Kind::kText, 5},
    {"SpectralIndex", Kind::kSpectral},
    {"RotationMeasure", Kind::kNumber},
    {"PolarizationAngle", Kind::kNumber},
    {"PolarizedFraction", Kind::kNumber},
    {"Category", Kind::kNumber},
};

char Lower(char c) { return c >= 'A' && c <= 'Z' ? c + ('a' - 'A') : c; }

bool Digits(std::string_view text) {
  return !text.empty() && std::ranges::all_of(text, [](char c) { return c >= '0' && c <= '9'; });
}

std::string_view Trim(std::string_view text) {
  const auto start = text.find_first_not_of(" \t\r");
  if (start == text.npos) return {};
  return text.substr(start, text.find_last_not_of(" \t\r") - start + 1);
}

std::string_view NextLine(std::string_view& text) {
  const auto end = text.find('\n');
  const auto line = text.substr(0, end);
  text = end == text.npos ? std::string_view{} : text.substr(end + 1);
  return line;
}

void SplitFields(std::string_view line, std::size_t spectral_col,
                 std::vector<std::string_view>& fields) {
  fields.clear();
  std::size_t start = 0;
  bool bracket = false;
  for (std::size_t i = 0; i != line.size(); ++i) {
    const char c = line[i];
    if (c == '"') throw std::invalid_argument("Quoted sky model field");
    if (c == '[') {
      if (fields.size() != spectral_col)
        throw std::invalid_argument("Bracketed non-spectral sky model field");
      bracket = true;
    }
    if (c == ']') bracket = false;
    if (c == ',' && !bracket) {
      fields.push_back(Trim(line.substr(start, i - start)));
      start = i + 1;
    }
  }
  fields.push_back(Trim(line.substr(start)));
}

template <typename Number>
bool TryNumber(std::string_view text, Number& value) {
  if (text.starts_with('+')) {
    text.remove_prefix(1);
    if (text.starts_with('-')) return false;
  }
  if (text.empty()) return false;
  const auto end = text.data() + text.size();
  const auto result = std::from_chars(text.data(), end, value);
  return result.ec == std::errc{} && result.ptr == end;
}

double ParseNumber(std::string_view text) {
  double result;
  if (!TryNumber(text, result) || !std::isfinite(result))
    throw std::invalid_argument("Unsupported sky model number");
  return result;
}

void ParseTerms(std::string_view text, std::vector<double>& values) {
  if (text.starts_with('[') && text.ends_with(']')) text = text.substr(1, text.size() - 2);
  text = Trim(text);
  while (!text.empty()) {
    const auto comma = text.find(',');
    values.push_back(ParseNumber(Trim(text.substr(0, comma))));
    if (comma == text.npos) break;
    text = Trim(text.substr(comma + 1));
    if (text.empty()) throw std::invalid_argument("Incomplete spectral index");
  }
}

Column MakeColumn(std::string_view name, std::size_t spectral_width) {
  const auto* spec = std::ranges::find(kColumns, name, &ColumnSpec::name);
  if (spec == std::end(kColumns))
    throw std::invalid_argument("Unsupported sky model column");

  Column column{*spec, {}};
  switch (spec->kind) {
    case Kind::kRa:
    case Kind::kDec:
      column.data = NumberData{std::vector<double>(), {}};
      break;
    case Kind::kNumber:
      column.data = NumberData{};
      break;
    case Kind::kSpectral:
      column.data = SpectralData{};
      std::get<SpectralData>(column.data).width = spectral_width;
      break;
    case Kind::kText:
      break;
  }
  return column;
}

double ParsePosition(std::string_view text, bool ra, bool& decimal) {
  double value;
  decimal = TryNumber(text, value);
  if (decimal && std::isfinite(value)) return value;

  // Match the common sexagesimal forms handled by the Python reader. Delegate
  // other formats and boundary values to Astropy, including its warnings.
  const char separator = ra || text.find(':') != text.npos ? ':' : '.';
  const auto first = text.find(separator);
  const std::size_t sign = text.starts_with('+') || text.starts_with('-');
  if (first == text.npos || first <= sign || first > sign + 3 ||
      text.size() < first + 6 || text[first + 3] != separator)
    throw std::invalid_argument("Unsupported sky model coordinate");

  const auto major_text = text.substr(0, first);
  const auto minutes_text = text.substr(first + 1, 2);
  const auto seconds_text = text.substr(first + 4);
  if (!Digits(major_text.substr(sign)) || !Digits(minutes_text) ||
      !Digits(seconds_text.substr(0, 2)) ||
      (seconds_text.size() > 2 && (seconds_text[2] != '.' || !Digits(seconds_text.substr(3)))))
    throw std::invalid_argument("Unsupported sky model coordinate");

  const auto major = ParseNumber(major_text);
  const auto minutes = ParseNumber(minutes_text);
  const auto seconds = ParseNumber(seconds_text);
  if (minutes >= 60 || seconds >= 60 || (ra && std::abs(major) >= 24))
    throw std::invalid_argument("Unsupported sky model coordinate");

  return std::copysign(std::abs(major) + minutes / 60.0 + seconds / 3600.0, major);
}

double Wrap(double angle, double period) {
  const double value = std::fmod(angle, period);
  if (value == 0.0) return 0.0;
  return value < 0.0 ? value + period : value;
}

std::array<double, 2> Normalize(double ra, double dec) {
  ra = Wrap(ra, 360.0);
  dec = Wrap(dec + 180.0, 360.0) - 180.0;
  if (std::abs(dec) > 90.0) {
    ra = Wrap(ra + 180.0, 360.0);
    dec = Wrap(360.0 - dec, 360.0) - 180.0;
  }
  return {ra, dec};
}

void AppendNumber(NumberData& data, std::string_view text) {
  data.mask.push_back(text.empty());
  if (auto* integers = std::get_if<std::vector<std::int64_t>>(&data.values)) {
    std::int64_t value = 0;
    if (text.empty() || TryNumber(text, value)) {
      integers->push_back(value);
      return;
    }
    data.values = std::vector<double>(integers->begin(), integers->end());
  }
  std::get<std::vector<double>>(data.values).push_back(text.empty() ? 0.0 : ParseNumber(text));
}

void AppendSpectral(SpectralData& spectral, std::string_view text,
                    const std::vector<double>& defaults) {
  const auto start = spectral.values.size();
  ParseTerms(text, spectral.values);
  if (spectral.values.size() == start)
    spectral.values.insert(spectral.values.end(), defaults.begin(), defaults.end());
  spectral.offsets.push_back(spectral.values.size());
  spectral.width = std::max(spectral.width, spectral.values.size() - start);
}

}  // namespace

std::string_view Model::ReadHeader(const std::string& filename) {
  std::ifstream input(filename, std::ios::binary | std::ios::ate);
  if (!input) throw std::ios_base::failure("Could not open sky model");
  const auto size = input.tellg();
  if (size < 0) throw std::ios_base::failure("Could not determine sky model size");
  file.resize(static_cast<std::size_t>(size));
  input.seekg(0);
  if (!input.read(file.data(), size)) throw std::ios_base::failure("Could not read sky model");

  rows_ = file;
  while (!rows_.empty()) {
    const auto line = NextLine(rows_);
    if (Trim(line).empty()) continue;
    std::string lower(line);
    std::ranges::transform(lower, lower.begin(), Lower);
    if (lower.find("format") != lower.npos) {
      if (line.starts_with('#') || lower.starts_with("format")) return line;
      break;
    }
    if (!line.starts_with('#')) break;
  }
  throw std::invalid_argument("No sky model format line found");
}

void Model::ReadRows(const std::vector<std::string>& names,
                     const std::vector<double>& spectral_default,
                     double hourangle_to_degrees) {
  for (const auto& name : names) {
    auto column = MakeColumn(name, spectral_default.size());
    if (std::ranges::find(columns, name, [](const Column& c) { return c.spec.name; }) !=
        columns.end())
      throw std::invalid_argument("Duplicate sky model column");
    columns.push_back(std::move(column));
  }

  const auto index = [&](std::string_view name) {
    return static_cast<std::size_t>(
        std::ranges::find(columns, name, [](const Column& c) { return c.spec.name; }) -
        columns.begin());
  };
  const auto name_col = index("Name");
  const auto ra_col = index("Ra");
  const auto dec_col = index("Dec");
  const auto patch_col = index("Patch");
  const auto spectral_col = index("SpectralIndex");

  std::vector<std::string_view> fields;
  std::array<bool, 2> decimal_columns{};
  bool first_source = true;
  while (!rows_.empty()) {
    const auto line = Trim(NextLine(rows_));
    if (line.empty() || line.starts_with('#')) continue;

    SplitFields(line, spectral_col, fields);
    const auto field_count = fields.size();
    if (std::ranges::all_of(fields, &std::string_view::empty)) continue;
    if (field_count > columns.size() || name_col >= field_count)
      throw std::invalid_argument("Unexpected number of sky model fields");

    fields.resize(columns.size());
    bool has_nan = false;
    for (std::size_t i = 0; i != columns.size(); ++i) {
      const auto spec = columns[i].spec;
      if ((spec.kind != Kind::kText || spec.text_width == 5) &&
          fields[i].find("nan") != std::string_view::npos) {
        has_nan = true;
        break;
      }
    }
    if (has_nan) {
      ++skipped_nan_rows;
      continue;
    }

    const bool patch = fields[name_col].empty();
    if (patch && field_count <= 4) continue;
    if (patch && std::max({patch_col, ra_col, dec_col}) >= field_count)
      throw std::invalid_argument("Incomplete sky model patch definition");
    if (patch && (fields[ra_col].empty() || fields[dec_col].empty())) {
      patches.emplace_back(fields[patch_col], std::array{0.0, 0.0});
      continue;
    }

    std::array<bool, 2> decimal;
    double ra = ParsePosition(fields[ra_col], true, decimal[0]);
    const double dec = ParsePosition(fields[dec_col], false, decimal[1]);
    // The Python reader treats patch RA as a string in hours. For sources,
    // it infers numeric RA columns as degrees.
    if (patch || !decimal[0]) ra *= hourangle_to_degrees;
    const auto position = Normalize(ra, dec);
    if (patch) {
      patches.emplace_back(fields[patch_col], position);
      continue;
    }
    if (!first_source && decimal != decimal_columns)
      throw std::invalid_argument("Mixed sky model coordinate formats");
    decimal_columns = decimal;
    first_source = false;

    for (std::size_t i = 0; i != columns.size(); ++i) {
      auto& column = columns[i];
      switch (column.spec.kind) {
        case Kind::kText:
          std::get<std::vector<std::string_view>>(column.data).push_back(fields[i]);
          break;
        case Kind::kRa:
        case Kind::kDec: {
          const auto coordinate = column.spec.kind == Kind::kRa ? 0 : 1;
          std::get<std::vector<double>>(std::get<NumberData>(column.data).values)
              .push_back(position[coordinate]);
          break;
        }
        case Kind::kNumber:
          AppendNumber(std::get<NumberData>(column.data), fields[i]);
          break;
        case Kind::kSpectral:
          AppendSpectral(std::get<SpectralData>(column.data), fields[i], spectral_default);
          break;
      }
    }
  }
}

}  // namespace skymodel
