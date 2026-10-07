cmake_minimum_required(VERSION 3.12)
project(PROJECT_QR)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(LIBRARY_TYPE_STATIC ON)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

set(CMAKE_CXX_FLAGS_RELEASE "-O3 -march=native")
set(CMAKE_CXX_FLAGS_DEBUG "-g -O0")

find_package(MPI REQUIRED)

# ---------------------------------------------------------------------------
# BLAS / LAPACK / LAPACKE  (CBLAS + LAPACKE C interfaces)
# Recommended: OpenBLAS, which ships all four in one library.
#   Ubuntu/Debian : sudo apt install libopenblas-dev liblapacke-dev
#   macOS (brew)  : brew install openblas
#                   cmake -B build -DCMAKE_PREFIX_PATH=$(brew --prefix openblas)
#   Cluster       : module load openblas   (or MKL: -DBLA_VENDOR=Intel10_64lp)
# ---------------------------------------------------------------------------
if(NOT DEFINED BLA_VENDOR)
    set(BLA_VENDOR OpenBLAS)
endif()
find_package(BLAS)
if(NOT BLAS_FOUND)                     # fall back to whatever BLAS is installed
    unset(BLA_VENDOR)
    find_package(BLAS REQUIRED)
endif()
find_package(LAPACK REQUIRED)

find_path(CBLAS_INCLUDE_DIR   cblas.h   PATH_SUFFIXES openblas include/openblas)
find_path(LAPACKE_INCLUDE_DIR lapacke.h PATH_SUFFIXES openblas include/openblas)
if(NOT CBLAS_INCLUDE_DIR OR NOT LAPACKE_INCLUDE_DIR)
    message(FATAL_ERROR "cblas.h / lapacke.h not found. Install OpenBLAS (and liblapacke-dev on Linux) "
                        "or point CMAKE_PREFIX_PATH to it.")
endif()

# LAPACKE / CBLAS may live inside the BLAS library (OpenBLAS) or in separate ones (netlib)
include(CheckFunctionExists)
set(CMAKE_REQUIRED_LIBRARIES ${LAPACK_LIBRARIES} ${BLAS_LIBRARIES})
check_function_exists(LAPACKE_dgeqrt HAVE_LAPACKE_IN_BLAS)
check_function_exists(cblas_dgemm HAVE_CBLAS_IN_BLAS)
unset(CMAKE_REQUIRED_LIBRARIES)
set(LINALG_EXTRA_LIBS "")
if(NOT HAVE_LAPACKE_IN_BLAS)
    find_library(LAPACKE_LIBRARY NAMES lapacke REQUIRED)
    list(APPEND LINALG_EXTRA_LIBS ${LAPACKE_LIBRARY})
endif()
if(NOT HAVE_CBLAS_IN_BLAS)
    find_library(CBLAS_LIBRARY NAMES cblas)
    if(CBLAS_LIBRARY)
        list(APPEND LINALG_EXTRA_LIBS ${CBLAS_LIBRARY})
    endif()
endif()

add_library(linalg INTERFACE)
target_include_directories(linalg INTERFACE ${CBLAS_INCLUDE_DIR} ${LAPACKE_INCLUDE_DIR})
target_link_libraries(linalg INTERFACE ${LINALG_EXTRA_LIBS} ${LAPACK_LIBRARIES} ${BLAS_LIBRARIES})

set(PRECISION "double" CACHE STRING "Precision type for calculations (float or double)")
set(SIZE "uint32_t" CACHE STRING "Size type for calculations (uint32_t or uint64_t)")

add_compile_definitions(PRECISION=${PRECISION})
add_compile_definitions(SIZE=${SIZE})

add_subdirectory(libs)
add_subdirectory(Apps)
add_subdirectory(Tests)