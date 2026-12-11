#include "parser.h"

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <ios>
#include <memory>

namespace py = pybind11;

namespace {

template <typename T>
py::array AsArray(std::vector<T>&& values, py::dtype dtype = py::dtype::of<T>()) {
  auto storage = std::make_unique<std::vector<T>>(std::move(values));
  const auto size = static_cast<py::ssize_t>(storage->size());
  const auto* data = storage->data();
  py::capsule owner(storage.get(), [](void* ptr) { delete static_cast<std::vector<T>*>(ptr); });
  storage.release();
  return py::array(dtype, py::array::ShapeContainer{size}, data, owner);
}

py::object AsMask(std::vector<std::uint8_t>&& mask) {
  if (std::ranges::none_of(mask, [](std::uint8_t value) { return value != 0; })) return py::none();
  return AsArray(std::move(mask), py::dtype::of<bool>());
}

py::tuple TextArrays(const std::vector<std::string_view>& values, std::size_t width) {
  const auto length = static_cast<py::ssize_t>(values.size());
  py::array data(py::dtype("U" + std::to_string(width)), py::array::ShapeContainer{length});
  auto* output = static_cast<Py_UCS4*>(data.mutable_data());
  if (length != 0) std::fill_n(output, values.size() * width, 0);
  std::vector<std::uint8_t> mask(values.size());
  for (std::size_t i = 0; i != values.size(); ++i, output += width) {
    const auto text = values[i];
    mask[i] = text.empty();
    const auto ascii = [](unsigned char ch) { return ch <= 127; };
    if (std::ranges::all_of(text, ascii)) {
      std::copy_n(text.begin(), std::min(width, text.size()), output);
    } else {
      py::str unicode(text);
      if (PyUnicode_GetLength(unicode.ptr()) > static_cast<Py_ssize_t>(width)) {
        unicode = py::reinterpret_steal<py::str>(PyUnicode_Substring(unicode.ptr(), 0, width));
        if (!unicode) throw py::error_already_set();
      }
      if (!PyUnicode_AsUCS4(unicode.ptr(), output, width, false)) throw py::error_already_set();
    }
  }
  return py::make_tuple(std::move(data), AsMask(std::move(mask)));
}

py::tuple SpectralArrays(const skymodel::SpectralData& spectral) {
  const auto rows = spectral.offsets.size() - 1;
  const auto width = spectral.width;
  const py::array::ShapeContainer shape{static_cast<py::ssize_t>(rows),
                                        static_cast<py::ssize_t>(width)};
  py::array_t<double> data(shape);
  py::array_t<bool> mask(shape);
  if (width == 0) return py::make_tuple(std::move(data), std::move(mask));
  auto* values = data.mutable_data();
  auto* masked = mask.mutable_data();
  for (std::size_t i = 0; i != rows; ++i, values += width, masked += width) {
    const auto start = spectral.offsets[i];
    const auto length = spectral.offsets[i + 1] - start;
    if (length != 0) std::copy_n(spectral.values.data() + start, length, values);
    std::fill(values + length, values + width, 0.0);
    std::fill(masked, masked + length, false);
    std::fill(masked + length, masked + width, true);
  }
  return py::make_tuple(std::move(data), std::move(mask));
}

py::tuple ReadColumns(const std::string& filename, const py::function& parse_header,
                      double hourangle_to_degrees) {
  if (filename.find('\0') != std::string::npos)
    throw py::value_error("embedded null byte in filename");

  skymodel::Model model;
  std::string_view header;
  {
    py::gil_scoped_release release;
    header = model.ReadHeader(filename);
  }
  const auto layout = parse_header(py::str(header)).cast<py::tuple>();
  const auto names = layout[0].cast<std::vector<std::string>>();
  std::vector<double> spectral_default;
  const auto spectral = std::ranges::find(names, "SpectralIndex");
  if (spectral != names.end()) {
    const auto defaults = layout[2].cast<py::list>();
    const py::object terms = defaults[spectral - names.begin()];
    if (!py::isinstance<py::list>(terms))
      throw py::value_error("Unsupported sky model spectral default");
    spectral_default = terms.cast<std::vector<double>>();
  }
  {
    py::gil_scoped_release release;
    model.ReadRows(names, spectral_default, hourangle_to_degrees);
  }

  py::list columns;
  for (auto& column : model.columns) {
    const auto name = py::str(column.spec.name);

    py::tuple arrays;
    if (auto* text = std::get_if<std::vector<std::string_view>>(&column.data)) {
      arrays = TextArrays(*text, column.spec.text_width);
    } else if (auto* numeric = std::get_if<skymodel::NumberData>(&column.data)) {
      auto values =
          std::visit([](auto& data) { return AsArray(std::move(data)); }, numeric->values);
      arrays = py::make_tuple(std::move(values), AsMask(std::move(numeric->mask)));
    } else {
      arrays = SpectralArrays(std::get<skymodel::SpectralData>(column.data));
    }
    columns.append(py::make_tuple(name, arrays[0], arrays[1]));
  }

  py::dict patches;
  for (const auto& [name, position] : model.patches) patches[py::str(name)] = py::cast(position);
  return py::make_tuple(std::move(columns), layout, std::move(patches), model.skipped_nan_rows);
}

}  // namespace

PYBIND11_MODULE(_skymodel, module) {
  py::register_exception<std::ios_base::failure>(module, "ReadError", PyExc_OSError);
  module.def("read_columns", &ReadColumns);
}
