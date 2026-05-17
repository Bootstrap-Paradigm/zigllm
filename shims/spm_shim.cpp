// spm_shim.cpp — extern "C" wrapper around sentencepiece::SentencePieceProcessor.
//
// SentencePiece is a C++ library; this shim exposes a minimal C API so Zig
// can call it via `extern "c"` without fighting C++ STL ABI.
//
// Needed for Phase B foundation F2: BGE-M3 (XLM-RoBERTa uses SPM), T5/UMT5
// (Wan text encoder), MiniCPM (VoxCPM2). Per `project_15_models_roadmap_2026_04_17.md`.
//
// Lifecycle:
//   spm_new()       → opaque processor handle
//   spm_load(h,p)   → load .model file; returns 0 on success
//   spm_encode(h,text,len,out,max) → N tokens (or -1 on error)
//   spm_decode(h,ids,n,out,max)    → byte length (or -1)
//   spm_vocab_size(h) → int32
//   spm_free(h)     → destroy
//
// Link: -lsentencepiece (from brew install sentencepiece).

#include <sentencepiece_processor.h>
#include <cstring>
#include <cstdint>
#include <vector>

extern "C" {

void* spm_new() {
    return new sentencepiece::SentencePieceProcessor();
}

// Returns 0 on success, negative on error. path is a null-terminated C string.
int32_t spm_load(void* h, const char* path) {
    auto* sp = static_cast<sentencepiece::SentencePieceProcessor*>(h);
    const auto status = sp->Load(path);
    return status.ok() ? 0 : -1;
}

// Encode UTF-8 text → int32 ids written to out. Returns number of ids written,
// or -1 on error. If max_ids is too small, returns -2.
int32_t spm_encode(void* h, const char* text, int32_t text_len, int32_t* out, int32_t max_ids) {
    auto* sp = static_cast<sentencepiece::SentencePieceProcessor*>(h);
    std::vector<int> ids;
    std::string input(text, text_len);
    const auto status = sp->Encode(input, &ids);
    if (!status.ok()) return -1;
    if (static_cast<int32_t>(ids.size()) > max_ids) return -2;
    for (size_t i = 0; i < ids.size(); ++i) out[i] = ids[i];
    return static_cast<int32_t>(ids.size());
}

// Decode int32 ids → UTF-8 text written to out. Returns byte length written.
int32_t spm_decode(void* h, const int32_t* ids, int32_t n, char* out, int32_t max_bytes) {
    auto* sp = static_cast<sentencepiece::SentencePieceProcessor*>(h);
    std::vector<int> vec(ids, ids + n);
    std::string text;
    const auto status = sp->Decode(vec, &text);
    if (!status.ok()) return -1;
    if (static_cast<int32_t>(text.size()) > max_bytes) return -2;
    std::memcpy(out, text.data(), text.size());
    return static_cast<int32_t>(text.size());
}

int32_t spm_vocab_size(void* h) {
    auto* sp = static_cast<sentencepiece::SentencePieceProcessor*>(h);
    return sp->GetPieceSize();
}

void spm_free(void* h) {
    delete static_cast<sentencepiece::SentencePieceProcessor*>(h);
}

} // extern "C"
