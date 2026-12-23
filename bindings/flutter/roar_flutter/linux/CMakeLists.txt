cmake_minimum_required(VERSION 3.10)

set(PROJECT_NAME "roar_flutter")
project(${PROJECT_NAME} LANGUAGES CXX)

# Locate a user-supplied libroar.so to bundle into the Linux application's lib/ directory:
#   1. CMake cache variable ROAR_LIB_PATH (full path to libroar.so)
#   2. CMake cache variable ROAR_LIB_DIR (directory containing libroar.so)
#   3. Environment variable ROAR_LIB_DIR
#   4. Pre-placed library at linux/libs/libroar.so inside this plugin
set(_roar_lib_path "")
if(DEFINED ROAR_LIB_PATH AND EXISTS "${ROAR_LIB_PATH}")
  set(_roar_lib_path "${ROAR_LIB_PATH}")
elseif(DEFINED ROAR_LIB_DIR AND EXISTS "${ROAR_LIB_DIR}/libroar.so")
  set(_roar_lib_path "${ROAR_LIB_DIR}/libroar.so")
elseif(DEFINED ENV{ROAR_LIB_DIR} AND EXISTS "$ENV{ROAR_LIB_DIR}/libroar.so")
  set(_roar_lib_path "$ENV{ROAR_LIB_DIR}/libroar.so")
elseif(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/libs/libroar.so")
  set(_roar_lib_path "${CMAKE_CURRENT_SOURCE_DIR}/libs/libroar.so")
endif()

if(_roar_lib_path STREQUAL "")
  message(WARNING
    "roar_flutter: libroar.so not found. Set ROAR_LIB_DIR (or ROAR_LIB_PATH) "
    "or place libroar.so in linux/libs/ to bundle it into the Linux app."
  )
  set(roar_flutter_bundled_libraries "" PARENT_SCOPE)
else()
  message(STATUS "roar_flutter: bundling ${_roar_lib_path}")
  set(roar_flutter_bundled_libraries
    "${_roar_lib_path}"
    PARENT_SCOPE
  )
endif()
