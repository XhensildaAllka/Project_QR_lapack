add_library(mpi_utils 
    src/MPI_Utils.cpp
    )

target_include_directories(mpi_utils PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${MPI_CXX_INCLUDE_DIRS}
    )

target_link_libraries(mpi_utils PUBLIC
    matrix
    MPI::MPI_CXX
    )