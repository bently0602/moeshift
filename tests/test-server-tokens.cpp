#include "server-common.h"

#include <stdexcept>

int main() {
    mtmd::input_chunks_ptr chunks(mtmd_test_create_input_chunks());
    GGML_ASSERT(chunks);
    const auto * image = mtmd_input_chunks_get(chunks.get(), 1);
    GGML_ASSERT(mtmd_input_chunk_get_type(image) == MTMD_INPUT_CHUNK_TYPE_IMAGE);
    const size_t image_size = mtmd_input_chunk_get_n_tokens(image);
    GGML_ASSERT(image_size > 2);

    server_tokens cached({1}, true);
    cached.push_back(image);
    const size_t second_image = cached.size();
    cached.push_back(image);
    const size_t total = cached.size();

    server_tokens edited({1}, true);
    edited.push_back(image);
    const llama_pos second_image_pos = edited.pos_next();
    edited.push_back(2);

    // Replaying the last token of an exact match needs the complete final image.
    const size_t replay = cached.chunk_start(total - 1);
    GGML_ASSERT(replay == second_image);
    GGML_ASSERT(cached.pos_next(replay) == second_image_pos);
    GGML_ASSERT(edited.chunk_start(edited.size() - 1) == edited.size() - 1);

    for (const size_t split : {second_image + 1, total - 1}) {
        bool rejected = false;
        try {
            cached.keep_first(split);
        } catch (const std::runtime_error &) {
            rejected = true;
        }
        GGML_ASSERT(rejected);
        GGML_ASSERT(cached.size() == total);
    }

    // An edit may start exactly where a second, adjacent image was cached.
    const size_t prefix = cached.get_common_prefix(edited);
    GGML_ASSERT(prefix == second_image);
    cached.keep_first(prefix);
    GGML_ASSERT(cached.size() == second_image);
    GGML_ASSERT(cached.pos_next() == second_image_pos);
    cached.push_back(2);
    GGML_ASSERT(cached.get_common_prefix(edited) == edited.size());

    return 0;
}
