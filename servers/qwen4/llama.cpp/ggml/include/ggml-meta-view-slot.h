#pragma once

#include "ggml.h"
#include "ggml-backend.h"

#ifdef __cplusplus
extern "C" {
#endif

// the view slot of the calling thread (see ggml_backend_meta_set_view_slot), so a caller can put it back
GGML_API int ggml_backend_meta_get_view_slot(void);

#ifdef __cplusplus
}
#endif
