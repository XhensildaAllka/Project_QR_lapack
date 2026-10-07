add_library(rbk
    src/RBK.cpp
    )

target_include_directories(rbk PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${MPI_CXX_INCLUDE_DIRS}
    )

target_link_libraries(rbk PUBLIC
    matrix
    householder_qr
    tsqr
    tsqr_q
    mpi_utils
    MPI::MPI_CXX
    )
