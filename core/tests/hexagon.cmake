add_executable(test_hexagon_hmx_utils tests/hexagon_hmx_utils.cpp)
target_include_directories(test_hexagon_hmx_utils PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/hexagon/htp
    ${CMAKE_CURRENT_SOURCE_DIR}/tests)
target_compile_options(test_hexagon_hmx_utils PRIVATE -Wall -Wextra)
add_test(NAME test_hexagon_hmx_utils COMMAND test_hexagon_hmx_utils)
