#pragma once

#include <functional>

// LLAMA_DECODE_PREP (src/llama-decode-prep.h): cb runs once on this thread, right after the next MTP draft decode is
// queued and before the draft waits for it, so the caller can prepare its next target decode while the devices compute
// the draft. A draft decode that fails does not run it. The caller clears it after the draft (nullptr).
void common_speculative_set_draft_launched(std::function<void()> cb);
