if(NOT ROAR_BUILD_ENGINE)
    return()
endif()

add_executable(engine_unit
    tests/engine_unit.cpp
    tests/fake_transcribe.cpp
    src/engine.cpp
    src/capi_engine.cpp)
add_dependencies(engine_unit transcribe_src)
target_include_directories(engine_unit PRIVATE
    include
    src
    tests
    ${TRANSCRIBE_SOURCE}/include)
target_compile_options(engine_unit PRIVATE -Wall -Wextra)
target_compile_definitions(engine_unit PRIVATE ROAR_HAS_HEXAGON=1)
target_link_libraries(engine_unit PRIVATE roar_audio Threads::Threads)
add_test(NAME engine_unit COMMAND engine_unit)

add_executable(engine_smoke
    tests/engine_smoke.cpp)
target_include_directories(engine_smoke PRIVATE tests)
target_compile_options(engine_smoke PRIVATE -Wall -Wextra)
target_link_libraries(engine_smoke PRIVATE roar)
add_test(NAME engine_smoke COMMAND engine_smoke)

add_test(NAME engine_exports
    COMMAND ${CMAKE_COMMAND} -DNM=${CMAKE_NM} -DLIB=$<TARGET_FILE:roar>
            -P ${PROJECT_SOURCE_DIR}/cmake/check-exports.cmake)
