add_executable(test_matrix
    matrix/test_matrix.cpp
)

target_link_libraries(test_matrix PRIVATE
    matrix)

add_executable(test_householderqr
    householder_qr/test_householder.cpp
)

target_link_libraries(test_householderqr PRIVATE
    matrix
    householder_qr)

add_executable(test_tsqr
    tsqr/test_tsqr.cpp
)

target_link_libraries(test_tsqr PRIVATE
    matrix
    householder_qr
    tsqr
    mpi_utils
    MPI::MPI_CXX)


add_executable(test_tsqr_hr
    tsqr_hr/test_tsqr_hr.cpp
)

target_link_libraries(test_tsqr_hr PRIVATE
    matrix
    householder_qr
    tsqr
    tsqr_hr
    mpi_utils
    MPI::MPI_CXX
)

add_executable(test_tsqr_q
    tsqr_q/test_tsqr_q.cpp
)

target_link_libraries(test_tsqr_q PRIVATE
    matrix
    householder_qr
    tsqr
    tsqr_q
    mpi_utils
    MPI::MPI_CXX
)


add_executable(test_rbk
    rbk/test_rbk.cpp
)

target_link_libraries(test_rbk PRIVATE
    matrix
    tsqr_q
    rbk
    mpi_utils
    MPI::MPI_CXX
)

add_executable(test_stencils
    stencils/test_stencils.cpp
)

target_link_libraries(test_stencils PRIVATE
    matrix
    rbk
    mpi_utils
    MPI::MPI_CXX
)