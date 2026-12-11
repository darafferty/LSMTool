pybind11_add_module(_skymodel bindings.cpp parser.cpp)
target_compile_features(_skymodel PRIVATE cxx_std_20)
install(TARGETS _skymodel LIBRARY DESTINATION lsmtool)
