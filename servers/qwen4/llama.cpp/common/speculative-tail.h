#pragma once

#include <cstdint>

// LLAMA_MTP_PROMPT_TAIL_SEQ=1: the LLAMA_MTP_PROMPT_TAIL skip is decided per sequence. The caller sets, before each
// target decode, the prompt tokens still to come after the batch for each sequence (0 for a sequence that generates).
// In a batch that mixes generating sequences with a prompt far from its end, only the prompt sequence skips the MTP
// catch-up, as it does when it is alone. Off: the minimum over the sequences decides for the whole batch.
bool common_speculative_prompt_tail_seq();
void common_speculative_set_prompt_remaining_seq(int32_t seq_id, int32_t n_remaining);
