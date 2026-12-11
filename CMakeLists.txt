cmake_minimum_required(VERSION 3.18...3.26)

# Do not set language yet, but only when actually building extensions, to
# avoid the need for having a working compiler when it's not used.
project(${SKBUILD_PROJECT_NAME} LANGUAGES)

option(BUILD_SKYMODEL "Build the native sky model reader" ON)
option(BUILD_EXTENSIONS "Build the optional mean-shift grouper" OFF)

if(BUILD_SKYMODEL OR BUILD_EXTENSIONS)
  # Only now set the language, and trigger the search for a working compiler.
  enable_language(CXX)
  find_package(Python REQUIRED COMPONENTS Interpreter Development.Module)
  set(PYBIND11_FINDPYTHON ON)
  find_package(pybind11 CONFIG REQUIRED)
endif()

if(BUILD_SKYMODEL)
  add_subdirectory(skymodelreader)
endif()

if(BUILD_EXTENSIONS)
  pybind11_add_module(_grouper lsmtool/operations/_grouper.cpp)
  install(TARGETS _grouper LIBRARY DESTINATION lsmtool/operations)
endif()
