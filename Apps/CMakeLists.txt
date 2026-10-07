add_executable(qr_main
    main.cpp)

target_link_libraries(qr_main PRIVATE
    matrix
    householder_qr
    tsqr
    tsqr_hr
    rbk
    mpi_utils
    MPI::MPI_CXX
)

add_executable(stencil_main
    stencil_main.cpp)

target_link_libraries(stencil_main PRIVATE
    matrix
    householder_qr
    tsqr
    tsqr_hr
    rbk
    mpi_utils
    MPI::MPI_CXX
)