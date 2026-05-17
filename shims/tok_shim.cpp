// Thin C wrapper around llama.cpp's vocab/tokenizer so Zig can call it.
// Loads a GGUF in vocab_only mode, exposes encode/decode as plain C.
#include <llama.h>
#include <cstring>
#include <cstdlib>
#include <cstdio>
#include <string>
#include <vector>

namespace {

struct TokHandle {
    llama_model* model = nullptr;
    const llama_vocab* vocab = nullptr;
};

bool g_backend_inited = false;

} // namespace

extern "C" {

void* tok_load(const char* gguf_path) {
    if (!g_backend_inited) {
        llama_backend_init();
        g_backend_inited = true;
    }
    llama_model_params mparams = llama_model_default_params();
    mparams.vocab_only = true;
    mparams.use_mmap = true;
    llama_model* model = llama_model_load_from_file(gguf_path, mparams);
    if (!model) {
        std::fprintf(stderr, "tok_load: llama_model_load_from_file failed for %s\n", gguf_path);
        return nullptr;
    }
    const llama_vocab* vocab = llama_model_get_vocab(model);
    if (!vocab) {
        std::fprintf(stderr, "tok_load: llama_model_get_vocab returned null\n");
        llama_model_free(model);
        return nullptr;
    }
    auto* h = new TokHandle{model, vocab};
    return h;
}

void tok_free(void* handle) {
    if (!handle) return;
    auto* h = static_cast<TokHandle*>(handle);
    if (h->model) llama_model_free(h->model);
    delete h;
}

int32_t tok_vocab_size(void* handle) {
    if (!handle) return -1;
    auto* h = static_cast<TokHandle*>(handle);
    return llama_vocab_n_tokens(h->vocab);
}

int32_t tok_encode(void* handle,
                   const char* text,
                   int32_t* out_ids,
                   int32_t max_ids,
                   int add_special,
                   int parse_special) {
    if (!handle || !text || !out_ids) return -1;
    auto* h = static_cast<TokHandle*>(handle);
    const int32_t text_len = (int32_t)std::strlen(text);
    static_assert(sizeof(llama_token) == sizeof(int32_t),
                  "llama_token must be int32_t for this shim");
    int32_t n = llama_tokenize(
        h->vocab,
        text,
        text_len,
        reinterpret_cast<llama_token*>(out_ids),
        max_ids,
        add_special != 0,
        parse_special != 0);
    return n;
}

char* tok_decode(void* handle,
                 const int32_t* ids,
                 int32_t n_ids,
                 int unparse_special) {
    if (!handle || !ids) return nullptr;
    auto* h = static_cast<TokHandle*>(handle);
    std::vector<char> buf(std::max(64, n_ids * 8));
    int32_t n = llama_detokenize(
        h->vocab,
        reinterpret_cast<const llama_token*>(ids),
        n_ids,
        buf.data(),
        (int32_t)buf.size(),
        false,
        unparse_special != 0);
    if (n < 0) {
        buf.resize(-n);
        n = llama_detokenize(
            h->vocab,
            reinterpret_cast<const llama_token*>(ids),
            n_ids,
            buf.data(),
            (int32_t)buf.size(),
            false,
            unparse_special != 0);
        if (n < 0) return nullptr;
    }
    char* out = (char*)std::malloc((size_t)n + 1);
    if (!out) return nullptr;
    std::memcpy(out, buf.data(), (size_t)n);
    out[n] = '\0';
    return out;
}

void tok_free_string(char* s) {
    std::free(s);
}

} // extern "C"
