#ifndef POCKET_FFI_H
#define POCKET_FFI_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct PocketHandle PocketHandle;

typedef void (*PocketTokenCallback)(const char *token_utf8, double decode_tps, void *user_data);

char *pocket_device_info_json(void);
void pocket_string_free(char *ptr);

PocketHandle *pocket_engine_load(const char *path_utf8, int32_t max_ctx, int32_t threads);
void pocket_engine_free(PocketHandle *handle);
char *pocket_engine_info_json(const PocketHandle *handle);
void pocket_engine_reset(PocketHandle *handle);
void pocket_engine_cancel(const PocketHandle *handle);

char *pocket_engine_generate_stream(
    PocketHandle *handle,
    const char *prompt_utf8,
    float temperature,
    float top_p,
    int32_t top_k,
    int32_t max_tokens,
    PocketTokenCallback cb,
    void *user_data
);

#ifdef __cplusplus
}
#endif

#endif // POCKET_FFI_H
