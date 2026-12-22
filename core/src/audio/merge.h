#ifndef ROAR_AUDIO_MERGE_H
#define ROAR_AUDIO_MERGE_H

#include <string>
#include <string_view>

namespace roar {

std::string merge_chunk_texts(std::string_view prev, std::string_view next, bool has_overlap,
                              std::string_view hints = {});

} // namespace roar

#endif
