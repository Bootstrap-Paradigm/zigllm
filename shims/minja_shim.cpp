// Thin C wrapper around minja so Zig can call it.
#include <minja/minja.hpp>
#include <cstring>
#include <cstdlib>
#include <string>

using json = nlohmann::ordered_json;

extern "C" {

char* minja_render(const char* template_src, const char* context_json) {
    try {
        auto tmpl = minja::Parser::parse(template_src, /* options */ {});
        auto parsed_ctx = json::parse(context_json);
        auto ctx = minja::Context::make(minja::Value(parsed_ctx));
        std::string out = tmpl->render(ctx);
        char* buf = (char*)std::malloc(out.size() + 1);
        std::memcpy(buf, out.data(), out.size());
        buf[out.size()] = '\0';
        return buf;
    } catch (const std::exception& e) {
        std::string msg = std::string("ERROR: ") + e.what();
        char* buf = (char*)std::malloc(msg.size() + 1);
        std::memcpy(buf, msg.data(), msg.size());
        buf[msg.size()] = '\0';
        return buf;
    }
}

void minja_free(char* s) {
    std::free(s);
}

} // extern "C"
