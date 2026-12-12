cmake_minimum_required(VERSION 3.20)
project(gnss_fgo_cpp LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(Eigen3 REQUIRED)
find_package(GTSAM REQUIRED)

set(CSSRLIB_DIR "/home/ubuntu/cssrlib-numba" CACHE PATH "Path to pure C++20 cssrlib repository")
set(CSSRLIB_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(CSSRLIB_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
add_subdirectory("${CSSRLIB_DIR}" "${CMAKE_BINARY_DIR}/cssrlib_build")

set(GTSAM_BUNDLED_EIGEN "${GTSAM_INCLUDE_DIR}/gtsam/3rdparty/Eigen")
if(EXISTS "${GTSAM_BUNDLED_EIGEN}/Eigen/Core")
    target_include_directories(cssrlib BEFORE PUBLIC "${GTSAM_BUNDLED_EIGEN}")
endif()

add_library(gnss_fgo STATIC
    src/utils.cpp
    src/slip.cpp
    src/factors.cpp
    src/ar.cpp
    src/runner.cpp
)

target_include_directories(gnss_fgo
    PUBLIC
        "${CMAKE_CURRENT_SOURCE_DIR}/include"
)
if(EXISTS "${GTSAM_BUNDLED_EIGEN}/Eigen/Core")
    target_include_directories(gnss_fgo BEFORE PUBLIC "${GTSAM_BUNDLED_EIGEN}")
endif()

target_link_libraries(gnss_fgo
    PUBLIC
        gtsam
        cssrlib
)

target_compile_options(gnss_fgo PRIVATE -Wall -Wextra)

add_executable(run_imu_gnss_tc examples/run_imu_gnss_tc.cpp)
target_link_libraries(run_imu_gnss_tc PRIVATE gnss_fgo)
target_compile_options(run_imu_gnss_tc PRIVATE -Wall -Wextra)

enable_testing()
add_executable(test_gnss_fgo tests/test_gnss_fgo.cpp)
target_link_libraries(test_gnss_fgo PRIVATE gnss_fgo)
target_compile_options(test_gnss_fgo PRIVATE -Wall -Wextra)
add_test(NAME test_gnss_fgo COMMAND test_gnss_fgo)
