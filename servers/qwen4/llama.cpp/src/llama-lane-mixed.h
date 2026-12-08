#pragma once

#include "llama.h"

// LLAMA_MIXED_ASYNC=1 (with LLAMA_LANE_MIXED=1): in a batch whose outputs all come from the small first ubatch on lane 0
// (generated tokens of several slots, then prompt ubatches on the other lanes), the h_nextn rows are marked written
// after that ubatch and llama_synchronize waits for lane 0 only. The host samples and builds the next batch while the
// prompt ubatches still run, so the lanes do not drain at every batch. The caller sets value = true before such a
// decode only when no reader needs the h_nextn rows of the prompt ubatches (e.g. the MTP catch-up skips that prompt).
// The flag holds for the next decode only.
LLAMA_API void llama_set_out_lane0(llama_context * ctx, bool value);
