# Extracts only ggml/src/ggml-hexagon from a downloaded llama.cpp tarball and removes htp/hmx-utils.h,
# or stages a pre-sanitized ggml-hexagon directory into a separate copy of transcribe.cpp for the Hexagon build.
#
# Modes:
#   -DMODE=extract -DARCHIVE=<tgz> -DOUT_DIR=<dir>
#   -DMODE=stage   -DTRANSCRIBE_SRC=<dir> -DHEXAGON_SRC=<dir> -DOUT_DIR=<dir> -DPATCH_EXECUTABLE=<patch> -DHOST_PATCH=<patch>

if(MODE STREQUAL "extract")
    file(MAKE_DIRECTORY "${OUT_DIR}")
    file(REMOVE_RECURSE "${OUT_DIR}/ggml-hexagon")

    # Discover the archive's top-level directory name without hardcoding any commit hash.
    execute_process(
        COMMAND "${CMAKE_COMMAND}" -E tar tf "${ARCHIVE}"
        OUTPUT_VARIABLE _listing
        RESULT_VARIABLE _rc)
    if(NOT _rc EQUAL 0)
        message(FATAL_ERROR "Failed to list archive ${ARCHIVE}")
    endif()
    string(REGEX MATCH "^[^/\r\n]+" _top "${_listing}")
    if(NOT _top)
        message(FATAL_ERROR "Could not determine top-level directory in ${ARCHIVE}")
    endif()

    set(_tmp_extract "${OUT_DIR}.extract")
    file(REMOVE_RECURSE "${_tmp_extract}")
    file(MAKE_DIRECTORY "${_tmp_extract}")
    execute_process(
        COMMAND "${CMAKE_COMMAND}" -E tar xf "${ARCHIVE}" -- "${_top}/ggml/src/ggml-hexagon"
        WORKING_DIRECTORY "${_tmp_extract}"
        RESULT_VARIABLE _rc)
    if(NOT _rc EQUAL 0)
        file(REMOVE_RECURSE "${_tmp_extract}")
        message(FATAL_ERROR "Failed to extract ggml/src/ggml-hexagon from ${ARCHIVE}")
    endif()

    set(_extracted "${_tmp_extract}/${_top}/ggml/src/ggml-hexagon")
    # Clean-room requirement: remove upstream htp/hmx-utils.h immediately.
    file(REMOVE "${_extracted}/htp/hmx-utils.h")
    if(EXISTS "${_extracted}/htp/hmx-utils.h")
        message(FATAL_ERROR "Failed to delete htp/hmx-utils.h")
    endif()

    file(RENAME "${_extracted}" "${OUT_DIR}/ggml-hexagon")
    file(REMOVE_RECURSE "${_tmp_extract}")

elseif(MODE STREQUAL "stage")
    if(EXISTS "${HEXAGON_SRC}/htp/hmx-utils.h")
        message(FATAL_ERROR "Refusing to stage ggml-hexagon containing htp/hmx-utils.h: ${HEXAGON_SRC}")
    endif()
    file(REMOVE_RECURSE "${OUT_DIR}")
    file(COPY "${TRANSCRIBE_SRC}/" DESTINATION "${OUT_DIR}")
    file(REMOVE_RECURSE "${OUT_DIR}/ggml/src/ggml-hexagon")
    file(COPY "${HEXAGON_SRC}/" DESTINATION "${OUT_DIR}/ggml/src/ggml-hexagon")
    file(REMOVE "${OUT_DIR}/ggml/src/ggml-hexagon/htp/hmx-utils.h")

    execute_process(
        COMMAND "${PATCH_EXECUTABLE}" -p1 -N -t -F0 -i "${HOST_PATCH}"
        WORKING_DIRECTORY "${OUT_DIR}"
        RESULT_VARIABLE _rc)
    if(NOT _rc EQUAL 0)
        message(FATAL_ERROR "Failed to apply ${HOST_PATCH} to ${OUT_DIR}")
    endif()

else()
    message(FATAL_ERROR "Unknown MODE=${MODE}")
endif()
