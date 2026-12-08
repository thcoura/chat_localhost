#pragma once

// Private to ggml-alloc.c and ggml-backend.cpp: lets the backend scheduler learn when a reserve really frees a
// compute buffer that is in use, instead of assuming that every reserve does.

#include "ggml-alloc.h"

#ifdef __cplusplus
extern "C" {
#endif

// cb(user_data) is called right before ggml_gallocr_reserve_n frees an existing buffer to allocate a larger one.
// NULL removes the callback.
void ggml_gallocr_set_buffer_realloc_callback(ggml_gallocr_t galloc, void (*cb)(void * user_data), void * user_data);

#ifdef __cplusplus
}
#endif
