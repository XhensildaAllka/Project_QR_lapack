add_library(tsqr_hr 
    src/TSQR_HR.cpp 
    )

target_include_directories(tsqr_hr PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${MPI_CXX_INCLUDE_DIRS}
    )

target_link_libraries(tsqr_hr PUBLIC
    matrix
    householder_qr
    tsqr
    tsqr_q
    mpi_utils
    MPI::MPI_CXX
    )
