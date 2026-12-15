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

add_executable(stencil2d_main  # the name of the program to build
    stencil2d_main.cpp)        # the file it is built from

target_link_libraries(stencil2d_main PRIVATE
    matrix
    householder_qr
    tsqr
    tsqr_q
    tsqr_hr
    rbk
    mpi_utils
    MPI::MPI_CXX
)