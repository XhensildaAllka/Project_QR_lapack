add_library(matrix
    src/Matrix.cpp 
    )

target_include_directories(matrix PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    )

target_link_libraries(matrix PUBLIC
    linalg
    )
