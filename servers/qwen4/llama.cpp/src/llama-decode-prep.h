#pragma once

#include "llama.h"

// LLAMA_DECODE_PREP=1 (off by default, hybrid indexed memory only, e.g. qwen4exp): the host part of a decode, except
// the token ids, runs ahead of time while the devices still compute something else, e.g. the MTP draft.
//
// llama_decode_prepare(ctx, batch) runs the decode up to the graph launch: batch checks, memory slot search and apply,
// pool layout update, graph reuse or build, all graph inputs, device pool tables. It returns 0 when the decode is
// prepared, > 0 when it is not (nothing changed then). Only a batch that fits in one ubatch, with outputs and no
// embeddings, state rows or samplers on the context, is prepared.
//
// The next llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) with a batch equal to the prepared one except for the
// token ids writes the token ids (batch, ubatch, cells, the graph inputs that read them) and launches the graph. Any
// other batch, and any memory edit, state read or write or seq_pos query before it, drops the prepared decode first:
// the memory gets the saved cells back and re-pools from the first position of the batch, as after a rejected draft.
// No cell, pool slot or position stays taken by a step that does not happen.
LLAMA_API int32_t llama_decode_prepare(llama_context * ctx, llama_batch_ext * batch);

// drop a prepared decode, if any (also done by the calls above)
LLAMA_API void llama_decode_prepare_drop(llama_context * ctx);
