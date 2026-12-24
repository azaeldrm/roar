# The core library's source files: the one list every target (host, tests, Android) builds from.
get_filename_component(_roar_src_dir "${CMAKE_CURRENT_LIST_DIR}/../src" ABSOLUTE)

# Chunking, WAV, text merging, model catalog, logging: plain C++17, no dependencies.
set(ROAR_AUDIO_SOURCES
    "${_roar_src_dir}/log.cpp"
    "${_roar_src_dir}/catalog.cpp"
    "${_roar_src_dir}/capi_audio.cpp"
    "${_roar_src_dir}/audio/chunker.cpp"
    "${_roar_src_dir}/audio/merge.cpp"
    "${_roar_src_dir}/audio/unicode.cpp"
    "${_roar_src_dir}/audio/wav.cpp")

# The speech engine over transcribe.cpp.
set(ROAR_ENGINE_SOURCES
    "${_roar_src_dir}/engine_params.cpp"
    "${_roar_src_dir}/engine_device.cpp"
    "${_roar_src_dir}/engine_load.cpp"
    "${_roar_src_dir}/engine_run.cpp"
    "${_roar_src_dir}/capi_engine.cpp")
