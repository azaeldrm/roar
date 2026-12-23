cmake_minimum_required(VERSION 3.14)

set(PROJECT_NAME "roar_flutter")
project(${PROJECT_NAME} LANGUAGES CXX)

# Locate a user-supplied roar.dll to bundle next to the Windows application executable:
#   1. CMake cache variable ROAR_LIB_PATH (full path to roar.dll)
#   2. CMake cache variable ROAR_LIB_DIR (directory containing roar.dll)
#   3. Environment variable ROAR_LIB_DIR
#   4. Pre-placed library at windows/libs/roar.dll inside this plugin
set(_roar_lib_path "")
if(DEFINED ROAR_LIB_PATH AND EXISTS "${ROAR_LIB_PATH}")
  set(_roar_lib_path "${ROAR_LIB_PATH}")
elseif(DEFINED ROAR_LIB_DIR AND EXISTS "${ROAR_LIB_DIR}/roar.dll")
  set(_roar_lib_path "${ROAR_LIB_DIR}/roar.dll")
elseif(DEFINED ENV{ROAR_LIB_DIR} AND EXISTS "$ENV{ROAR_LIB_DIR}/roar.dll")
  set(_roar_lib_path "$ENV{ROAR_LIB_DIR}/roar.dll")
elseif(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/libs/roar.dll")
  set(_roar_lib_path "${CMAKE_CURRENT_SOURCE_DIR}/libs/roar.dll")
endif()

if(_roar_lib_path STREQUAL "")
  message(WARNING
    "roar_flutter: roar.dll not found. Set ROAR_LIB_DIR (or ROAR_LIB_PATH) "
    "or place roar.dll in windows/libs/ to bundle it into the Windows app."
  )
  set(roar_flutter_bundled_libraries "" PARENT_SCOPE)
else()
  message(STATUS "roar_flutter: bundling ${_roar_lib_path}")
  set(roar_flutter_bundled_libraries
    "${_roar_lib_path}"
    PARENT_SCOPE
  )
endif()
