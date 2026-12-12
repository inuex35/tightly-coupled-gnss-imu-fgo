cmake_minimum_required(VERSION 3.22)
project(gnss_fgo LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

find_package(Python REQUIRED COMPONENTS Interpreter Development.Module)

execute_process(
  COMMAND "${Python_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/cmake/locate_gtsam.py"
  OUTPUT_VARIABLE _gtsam_info
  OUTPUT_STRIP_TRAILING_WHITESPACE
  RESULT_VARIABLE _gtsam_res
)
if(NOT _gtsam_res EQUAL 0)
  message(FATAL_ERROR "locate_gtsam.py failed with exit code ${_gtsam_res}")
endif()

string(REPLACE "\r\n" "\n" _gtsam_info "${_gtsam_info}")
string(REPLACE "\n" ";" _gtsam_lines "${_gtsam_info}")
list(GET _gtsam_lines 0 GTSAM_LIB_DIR)
list(GET _gtsam_lines 1 GTSAM_LIB_FILE)
list(GET _gtsam_lines 2 GTSAM_INCLUDE_DIRS_STR)
list(GET _gtsam_lines 3 GTSAM_NO_AVX)
string(REPLACE "|" ";" GTSAM_INCLUDE_DIRS "${GTSAM_INCLUDE_DIRS_STR}")

python_add_library(_extra_factors MODULE
  src/gnss_fgo/cpp/sd_doppler_factor.cpp
  src/gnss_fgo/cpp/bindings.cpp
  WITH_SOABI
)

target_include_directories(_extra_factors PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/src"
  ${GTSAM_INCLUDE_DIRS}
)

get_filename_component(_py_bin_dir "${Python_EXECUTABLE}" DIRECTORY)
get_filename_component(_py_env_root "${_py_bin_dir}" DIRECTORY)
if(EXISTS "${_py_env_root}/include")
  target_include_directories(_extra_factors PRIVATE "${_py_env_root}/include")
endif()
if(DEFINED ENV{CONDA_PREFIX} AND EXISTS "$ENV{CONDA_PREFIX}/include")
  target_include_directories(_extra_factors PRIVATE "$ENV{CONDA_PREFIX}/include")
endif()
if(EXISTS "/usr/include")
  target_include_directories(_extra_factors PRIVATE "/usr/include")
endif()

target_compile_options(_extra_factors PRIVATE -O3 -fvisibility=hidden)
if(GTSAM_NO_AVX STREQUAL "1")
  target_compile_options(_extra_factors PRIVATE -mno-avx)
endif()

target_link_libraries(_extra_factors PRIVATE "${GTSAM_LIB_FILE}")
set_target_properties(_extra_factors PROPERTIES
  INSTALL_RPATH "${GTSAM_LIB_DIR}"
  BUILD_WITH_INSTALL_RPATH TRUE
)

install(TARGETS _extra_factors DESTINATION gnss_fgo)

# ---------------------------------------------------------------------------
# C++20 cssrlib frontend + MLAMBDA module (_cpp_frontend)
# ---------------------------------------------------------------------------
set(CSSRLIB_CPP_DIR "/home/ubuntu/cssrlib-numba" CACHE PATH
    "Path to local C++20 cssrlib repository (feat/cpp-port)")

if(EXISTS "${CSSRLIB_CPP_DIR}/CMakeLists.txt")
  set(CSSRLIB_BUILD_TESTS OFF CACHE BOOL "" FORCE)
  set(CSSRLIB_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
  add_subdirectory("${CSSRLIB_CPP_DIR}" "${CMAKE_CURRENT_BINARY_DIR}/cssrlib_cpp")
else()
  include(FetchContent)
  FetchContent_Declare(
    cssrlib_cpp
    GIT_REPOSITORY https://github.com/inuex35/cssrlib-numba.git
    GIT_TAG feat/cpp-port
  )
  set(CSSRLIB_BUILD_TESTS OFF CACHE BOOL "" FORCE)
  set(CSSRLIB_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
  FetchContent_MakeAvailable(cssrlib_cpp)
endif()

python_add_library(_cpp_frontend MODULE
  src/gnss_fgo/cpp/cpp_frontend_bindings.cpp
  WITH_SOABI
)
target_compile_features(_cpp_frontend PRIVATE cxx_std_20)
target_include_directories(_cpp_frontend PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/src"
  ${GTSAM_INCLUDE_DIRS}
)
if(EXISTS "${_py_env_root}/include")
  target_include_directories(_cpp_frontend PRIVATE "${_py_env_root}/include")
endif()
if(EXISTS "/usr/include/eigen3")
  target_include_directories(_cpp_frontend PRIVATE "/usr/include/eigen3")
endif()
target_compile_options(_cpp_frontend PRIVATE -O3 -fvisibility=hidden)
target_link_libraries(_cpp_frontend PRIVATE cssrlib::cssrlib)
install(TARGETS _cpp_frontend DESTINATION gnss_fgo)
