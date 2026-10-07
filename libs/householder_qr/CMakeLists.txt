add_library(householder_qr
    src/HouseholderQR.cpp
    )

target_include_directories(householder_qr PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include)   

target_link_libraries(householder_qr PUBLIC
    matrix
)