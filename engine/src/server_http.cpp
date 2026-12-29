#include "sonic/http_server.h"
#include "sonic/json.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <sstream>
#include <string_view>
#include <vector>

#ifdef _WIN32
#include <winsock2.h>
#include <ws2tcpip.h>
using socket_t = SOCKET;
static constexpr socket_t INVALID_SOCK = INVALID_SOCKET;
inline void close_sock(socket_t s) { closesocket(s); }
inline void shutdown_send(socket_t s) { ::shutdown(s, SD_SEND); }
inline bool last_sock_err_is_intr() { return WSAGetLastError() == WSAEINTR; }
#else
#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>
using socket_t = int;
static constexpr socket_t INVALID_SOCK = -1;
inline void close_sock(socket_t s) { ::close(s); }
inline void shutdown_send(socket_t s) { ::shutdown(s, SHUT_WR); }
inline bool last_sock_err_is_intr() { return errno == EINTR; }
#endif

namespace sonic {

namespace {

static constexpr size_t kMaxHttpHeaderBytes = 64ULL * 1024;
static constexpr size_t kMaxHttpBodyBytes   = 64ULL * 1024 * 1024;
static constexpr size_t kMaxStopStrings     = 8;

std::atomic<uint64_t> g_completion_id_seq{1};

int64_t unix_epoch_seconds() {
    const auto now = std::chrono::system_clock::now();
    return std::chrono::duration_cast<std::chrono::seconds>(now.time_since_epoch()).count();
}

std::string next_completion_id(const char* prefix) {
    const uint64_t seq = g_completion_id_seq.fetch_add(1, std::memory_order_relaxed);
    return std::string(prefix) + std::to_string(seq);
}

void configure_client_socket(socket_t s) {
    int nodelay = 1;
    setsockopt(s, IPPROTO_TCP, TCP_NODELAY, reinterpret_cast<const char*>(&nodelay), sizeof(nodelay));
    int buf_sz = 262144;
    setsockopt(s, SOL_SOCKET, SO_SNDBUF, reinterpret_cast<const char*>(&buf_sz), sizeof(buf_sz));
    setsockopt(s, SOL_SOCKET, SO_RCVBUF, reinterpret_cast<const char*>(&buf_sz), sizeof(buf_sz));
#ifdef _WIN32
    DWORD rcv_ms = 30000;
    DWORD snd_ms = 60000;
    setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, reinterpret_cast<const char*>(&rcv_ms), sizeof(rcv_ms));
    setsockopt(s, SOL_SOCKET, SO_SNDTIMEO, reinterpret_cast<const char*>(&snd_ms), sizeof(snd_ms));
#else
    timeval rcv_tv{30, 0};
    timeval snd_tv{60, 0};
    setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, &rcv_tv, sizeof(rcv_tv));
    setsockopt(s, SOL_SOCKET, SO_SNDTIMEO, &snd_tv, sizeof(snd_tv));
#endif
}

void finish_client_socket(socket_t s, bool graceful = true) {
    if (graceful) {
        shutdown_send(s);
    }
    close_sock(s);
}

std::string lower_ascii(std::string_view s) {
    std::string out;
    out.resize(s.size());
    for (size_t i = 0; i < s.size(); ++i) {
        out[i] = static_cast<char>(std::tolower(static_cast<unsigned char>(s[i])));
    }
    return out;
}

std::string_view trim_ascii_ws(std::string_view sv) {
    size_t b = 0;
    size_t e = sv.size();
    while (b < e && (sv[b] == ' ' || sv[b] == '\t' || sv[b] == '\r' || sv[b] == '\n')) ++b;
    while (e > b && (sv[e - 1] == ' ' || sv[e - 1] == '\t' || sv[e - 1] == '\r' || sv[e - 1] == '\n')) --e;
    return sv.substr(b, e - b);
}

int hex_nibble(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
    if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
    return -1;
}

std::string percent_decode_uri(std::string_view sv) {
    std::string out;
    out.reserve(sv.size());
    for (size_t i = 0; i < sv.size(); ++i) {
        if (sv[i] == '%' && i + 2 < sv.size()) {
            const int hi = hex_nibble(sv[i + 1]);
            const int lo = hex_nibble(sv[i + 2]);
            if (hi >= 0 && lo >= 0) {
                out.push_back(static_cast<char>((hi << 4) | lo));
                i += 2;
                continue;
            }
        }
        out.push_back(sv[i]);
    }
    return out;
}

std::string normalize_image_url(std::string_view raw_url) {
    const std::string_view trimmed = trim_ascii_ws(raw_url);
    if (trimmed.empty()) return {};

    // Case-insensitive RFC 2397 data URI normalization: lowercase prefix before ',' only, keep base64 intact!
    if (trimmed.size() >= 5 && lower_ascii(trimmed.substr(0, 5)) == "data:") {
        const size_t comma = trimmed.find(',');
        if (comma == std::string_view::npos) return std::string(trimmed);
        std::string out = lower_ascii(trimmed.substr(0, comma + 1));
        out.append(trimmed.data() + comma + 1, trimmed.size() - (comma + 1));
        return out;
    }

    // Cross-platform file:// URI handling (Windows file:///C:/... and POSIX file:///tmp/...)
    if (trimmed.size() >= 7 && lower_ascii(trimmed.substr(0, 7)) == "file://") {
        std::string_view rest = trimmed.substr(7);
        if (rest.size() >= 9 && lower_ascii(rest.substr(0, 9)) == "localhost" &&
            (rest.size() == 9 || rest[9] == '/')) {
            rest = rest.substr(9);
        }
        std::string decoded = percent_decode_uri(rest);
        if (decoded.size() >= 3 && decoded[0] == '/' &&
            std::isalpha(static_cast<unsigned char>(decoded[1])) && decoded[2] == ':') {
            decoded.erase(0, 1);
        }
        return decoded;
    }

    return std::string(trimmed);
}

// Returns the longest prefix length of `s` that does not end inside an incomplete UTF-8 multi-byte sequence.
size_t utf8_valid_prefix_len(std::string_view s) {
    const size_t n = s.size();
    if (n == 0) return 0;

    // Inspect at most the last 3 bytes for a trailing lead byte missing continuation bytes.
    const size_t max_back = std::min<size_t>(n, 3);
    for (size_t back = 1; back <= max_back; ++back) {
        const unsigned char c = static_cast<unsigned char>(s[n - back]);
        if ((c & 0x80u) == 0u) {
            return n; // ASCII terminates cleanly
        }
        if ((c & 0xC0u) == 0x80u) {
            continue; // Continuation byte; keep scanning back to find its lead byte
        }
        size_t expected = 1;
        if (c >= 0xC2u && c <= 0xDFu) expected = 2;
        else if (c >= 0xE0u && c <= 0xEFu) expected = 3;
        else if (c >= 0xF0u && c <= 0xF4u) expected = 4;
        else return n; // Invalid lead byte -> let sanitize_utf8 handle it without stalling

        if (back < expected) {
            return n - back;
        }
        return n;
    }
    return n;
}

// Fast-path UTF-8 sanitizer: replaces any invalid byte sequence with U+FFFD so JSON output is always valid UTF-8.
std::string sanitize_utf8(std::string_view s) {
    const unsigned char* p = reinterpret_cast<const unsigned char*>(s.data());
    const size_t n = s.size();

    auto is_cont = [](unsigned char b) -> bool { return (b & 0xC0u) == 0x80u; };

    std::string out;
    size_t copied = 0;
    size_t i = 0;
    while (i < n) {
        const unsigned char c0 = p[i];
        if (c0 < 0x80u) {
            ++i;
            continue;
        }
        bool valid = false;
        size_t len = 1;
        if (c0 >= 0xC2u && c0 <= 0xDFu) {
            if (i + 1 < n && is_cont(p[i + 1])) {
                valid = true;
                len = 2;
            }
        } else if (c0 >= 0xE0u && c0 <= 0xEFu) {
            if (i + 2 < n && is_cont(p[i + 1]) && is_cont(p[i + 2])) {
                const unsigned char c1 = p[i + 1];
                const bool overlong = (c0 == 0xE0u && c1 < 0xA0u);
                const bool surrogate = (c0 == 0xEDu && c1 >= 0xA0u);
                if (!overlong && !surrogate) {
                    valid = true;
                    len = 3;
                }
            }
        } else if (c0 >= 0xF0u && c0 <= 0xF4u) {
            if (i + 3 < n && is_cont(p[i + 1]) && is_cont(p[i + 2]) && is_cont(p[i + 3])) {
                const unsigned char c1 = p[i + 1];
                const bool overlong = (c0 == 0xF0u && c1 < 0x90u);
                const bool too_big  = (c0 == 0xF4u && c1 >= 0x90u);
                if (!overlong && !too_big) {
                    valid = true;
                    len = 4;
                }
            }
        }
        if (valid) {
            i += len;
        } else {
            if (out.empty()) out.reserve(n + 16);
            if (i > copied) out.append(s.data() + copied, i - copied);
            out.append("\xEF\xBF\xBD", 3);
            ++i;
            copied = i;
        }
    }
    if (out.empty()) {
        return std::string(s);
    }
    if (n > copied) out.append(s.data() + copied, n - copied);
    return out;
}

void append_json_escaped(std::string& out, std::string_view s) {
    const std::string clean = sanitize_utf8(s);
    json::detail::escape_string_into(clean, out);
}

// Trim any stop string appearing anywhere in `text` (earliest occurrence wins) and update `finish_reason`.
void trim_stop_strings_in_place(std::string& text,
                                const std::vector<std::string>& stop_strings,
                                std::string& finish_reason) {
    if (stop_strings.empty() || text.empty()) return;
    size_t earliest = std::string::npos;
    for (const auto& st_s : stop_strings) {
        if (st_s.empty()) continue;
        const size_t pos = text.find(st_s);
        if (pos != std::string::npos && pos < earliest) {
            earliest = pos;
        }
    }
    if (earliest != std::string::npos) {
        text.resize(earliest);
        finish_reason = "stop";
    }
}

// Zero-overhead-on-normal-tokens SSE buffer that guarantees:
//   1. Partial multi-token stop sequences NEVER leak over SSE before halting.
//   2. Mid-token stop sequences halt generation immediately and emit only the clean prefix.
//   3. Multi-byte UTF-8 codepoints split across BPE tokens are never broken across SSE chunks.
struct SseStopStreamBuffer {
    const std::vector<std::string>& stop_strings;
    std::string pending;
    size_t emitted_raw_bytes = 0;
    bool stopped_by_seq = false;

    template <typename EmitFn>
    bool push(std::string_view piece, EmitFn&& emit_fn) {
        if (piece.empty()) return true;
        pending.append(piece.data(), piece.size());

        if (!stop_strings.empty()) {
            size_t earliest = std::string::npos;
            for (const auto& st_s : stop_strings) {
                if (st_s.empty()) continue;
                const size_t pos = pending.find(st_s);
                if (pos != std::string::npos && pos < earliest) {
                    earliest = pos;
                }
            }
            if (earliest != std::string::npos) {
                if (earliest > 0) {
                    const std::string_view prefix(pending.data(), earliest);
                    emitted_raw_bytes += prefix.size();
                    if (!emit_fn(prefix)) return false;
                }
                pending.clear();
                stopped_by_seq = true;
                return false;
            }
        }

        size_t stop_hold = 0;
        for (const auto& st_s : stop_strings) {
            if (st_s.size() <= 1) continue;
            const size_t max_k = std::min(pending.size(), st_s.size() - 1);
            for (size_t k = max_k; k > stop_hold; --k) {
                if (pending.compare(pending.size() - k, k, st_s, 0, k) == 0) {
                    stop_hold = k;
                    break;
                }
            }
        }

        size_t safe_len = pending.size() - stop_hold;
        if (safe_len > 0) {
            safe_len = utf8_valid_prefix_len(std::string_view(pending.data(), safe_len));
        }
        if (safe_len > 0) {
            const std::string_view chunk(pending.data(), safe_len);
            emitted_raw_bytes += chunk.size();
            const bool ok = emit_fn(chunk);
            pending.erase(0, safe_len);
            return ok;
        }
        return true;
    }

    template <typename EmitFn>
    bool flush_final(std::string_view final_text, EmitFn&& emit_fn) {
        pending.clear();
        if (stopped_by_seq) return true;
        if (final_text.size() > emitted_raw_bytes) {
            const std::string_view tail = final_text.substr(emitted_raw_bytes);
            emitted_raw_bytes = final_text.size();
            return emit_fn(tail);
        }
        return true;
    }
};

struct HttpSpecDefaults {
    std::atomic<bool> use_mtp{true};
    std::atomic<bool> use_spec_tree{true};
    std::atomic<bool> use_spec_hybrid{true};
    std::atomic<bool> enable_thinking{false};
};

HttpSpecDefaults& http_spec_defaults() {
    static HttpSpecDefaults d;
    return d;
}

void apply_spec_defaults(const json::Value& j, bool drafter_avail, GenerateRequest& greq) {
    const auto& sdef = http_spec_defaults();
    const bool def_mtp = drafter_avail && sdef.use_mtp.load(std::memory_order_relaxed);
    greq.use_mtp = (j.contains("use_mtp") && j.at("use_mtp").is_bool())
                       ? j.at("use_mtp").as_bool(def_mtp)
                       : def_mtp;
    const bool def_tree = greq.use_mtp && sdef.use_spec_tree.load(std::memory_order_relaxed);
    greq.use_spec_tree = (j.contains("use_spec_tree") && j.at("use_spec_tree").is_bool())
                             ? j.at("use_spec_tree").as_bool(def_tree)
                             : def_tree;
    const bool def_hybrid = greq.use_mtp && sdef.use_spec_hybrid.load(std::memory_order_relaxed);
    greq.use_spec_hybrid = (j.contains("use_spec_hybrid") && j.at("use_spec_hybrid").is_bool())
                               ? j.at("use_spec_hybrid").as_bool(def_hybrid)
                               : def_hybrid;
    if (j.contains("mtp_draft_tokens") && j.at("mtp_draft_tokens").is_number()) {
        greq.mtp_draft_tokens = static_cast<int>(j.at("mtp_draft_tokens").as_i64(4));
    }

    // Reasoning / thinking mode defaults to OFF (`false`) unless explicitly enabled.
    bool think = sdef.enable_thinking.load(std::memory_order_relaxed);
    if (j.contains("enable_thinking") && j.at("enable_thinking").is_bool()) {
        think = j.at("enable_thinking").as_bool(think);
    } else if (j.contains("chat_template_kwargs") && j.at("chat_template_kwargs").is_object() &&
               j.at("chat_template_kwargs").contains("enable_thinking") &&
               j.at("chat_template_kwargs").at("enable_thinking").is_bool()) {
        think = j.at("chat_template_kwargs").at("enable_thinking").as_bool(think);
    } else if (j.contains("thinking")) {
        const auto& tv = j.at("thinking");
        if (tv.is_bool()) {
            think = tv.as_bool(think);
        } else if (tv.is_object() && tv.contains("type") && tv.at("type").is_string()) {
            const std::string ttype = lower_ascii(tv.at("type").as_string());
            if (ttype == "enabled") think = true;
            else if (ttype == "disabled") think = false;
        }
    } else if (j.contains("reasoning_effort") && j.at("reasoning_effort").is_string()) {
        const std::string eff = lower_ascii(j.at("reasoning_effort").as_string());
        if (eff == "none" || eff == "off" || eff == "disabled") think = false;
        else if (eff == "low" || eff == "medium" || eff == "high") think = true;
    }
    greq.enable_thinking = think;
}

void parse_stop_field(const json::Value& sv, std::vector<std::string>& out) {
    if (sv.is_string()) {
        const std::string st_str = sv.as_string();
        if (!st_str.empty() && out.size() < kMaxStopStrings) {
            out.push_back(st_str);
        }
    } else if (sv.is_array()) {
        for (const auto& item : sv.as_array()) {
            if (out.size() >= kMaxStopStrings) break;
            if (item.is_string()) {
                const std::string st_str = item.as_string();
                if (!st_str.empty()) out.push_back(st_str);
            }
        }
    }
}

void parse_common_gen_params(const json::Value& j, bool drafter_avail, GenerateRequest& greq) {
    int64_t req_max_toks = 4096;
    if (j.contains("max_completion_tokens") && j.at("max_completion_tokens").is_number()) {
        req_max_toks = j.at("max_completion_tokens").as_i64(4096);
    } else if (j.contains("max_tokens") && j.at("max_tokens").is_number()) {
        req_max_toks = j.at("max_tokens").as_i64(4096);
    }
    greq.max_tokens = static_cast<int>(req_max_toks > 0 ? req_max_toks : 4096);

    greq.sampling.temperature = (j.contains("temperature") && j.at("temperature").is_number())
                                    ? static_cast<float>(j.at("temperature").as_double(0.7))
                                    : 0.7f;
    greq.sampling.top_p = (j.contains("top_p") && j.at("top_p").is_number())
                              ? static_cast<float>(j.at("top_p").as_double(0.95))
                              : 0.95f;
    greq.sampling.top_k = (j.contains("top_k") && j.at("top_k").is_number())
                              ? static_cast<int>(j.at("top_k").as_i64(64))
                              : 64;
    if (j.contains("min_p") && j.at("min_p").is_number()) {
        greq.sampling.min_p = static_cast<float>(j.at("min_p").as_double(0.05));
    }
    if (j.contains("repeat_penalty") && j.at("repeat_penalty").is_number()) {
        greq.sampling.repeat_penalty = static_cast<float>(j.at("repeat_penalty").as_double(1.0));
    } else if (j.contains("repetition_penalty") && j.at("repetition_penalty").is_number()) {
        greq.sampling.repeat_penalty = static_cast<float>(j.at("repetition_penalty").as_double(1.0));
    }
    if (j.contains("presence_penalty") && j.at("presence_penalty").is_number()) {
        greq.sampling.presence_penalty = static_cast<float>(j.at("presence_penalty").as_double(0.0));
    }
    if (j.contains("frequency_penalty") && j.at("frequency_penalty").is_number()) {
        greq.sampling.frequency_penalty = static_cast<float>(j.at("frequency_penalty").as_double(0.0));
    }
    if (j.contains("seed") && j.at("seed").is_number()) {
        const int64_t sv = j.at("seed").as_i64(42);
        greq.sampling.seed = static_cast<uint64_t>(sv);
    }
    if (j.contains("stop")) {
        parse_stop_field(j.at("stop"), greq.stop_strings);
    }
    if (j.contains("stop_sequences")) {
        parse_stop_field(j.at("stop_sequences"), greq.stop_strings);
    }

    greq.reset_kv = (j.contains("reset_kv") && j.at("reset_kv").is_bool())
                        ? j.at("reset_kv").as_bool(false)
                        : false;
    greq.reuse_prefix_kv = (j.contains("reuse_prefix_kv") && j.at("reuse_prefix_kv").is_bool())
                               ? j.at("reuse_prefix_kv").as_bool(true)
                               : true;
    apply_spec_defaults(j, drafter_avail, greq);
}

bool send_all(socket_t s, const char* data, size_t len) {
    size_t sent = 0;
    while (sent < len) {
        const int chunk = static_cast<int>(std::min<size_t>(len - sent, 1ULL << 20));
        const int n = static_cast<int>(::send(s, data + sent, chunk, 0));
        if (n < 0) {
            if (last_sock_err_is_intr()) continue;
            return false;
        }
        if (n == 0) return false;
        sent += static_cast<size_t>(n);
    }
    return true;
}

int recv_some(socket_t s, char* buf, size_t cap) {
    for (;;) {
        const int n = static_cast<int>(::recv(s, buf, static_cast<int>(cap), 0));
        if (n < 0 && last_sock_err_is_intr()) continue;
        return n;
    }
}

void send_json_response(socket_t s, int code, const char* status_text, const std::string& body) {
    std::string msg;
    msg.reserve(192 + body.size());
    char code_buf[16];
    auto cr = std::to_chars(code_buf, code_buf + sizeof(code_buf), code);
    char len_buf[32];
    auto lr = std::to_chars(len_buf, len_buf + sizeof(len_buf), body.size());
    msg.append("HTTP/1.1 ");
    msg.append(code_buf, static_cast<size_t>(cr.ptr - code_buf));
    msg.push_back(' ');
    msg.append(status_text);
    msg.append("\r\nContent-Type: application/json\r\n"
               "Access-Control-Allow-Origin: *\r\n"
               "Access-Control-Allow-Headers: *\r\n"
               "Content-Length: ");
    msg.append(len_buf, static_cast<size_t>(lr.ptr - len_buf));
    msg.append("\r\nConnection: close\r\n\r\n");
    msg.append(body);
    send_all(s, msg.data(), msg.size());
}

void send_json_error(socket_t s, int code, const char* status_text, std::string_view err) {
    std::string body;
    body.reserve(err.size() + 32);
    body.append("{\"error\":");
    append_json_escaped(body, err);
    body.push_back('}');
    send_json_response(s, code, status_text, body);
}

void send_sse_headers(socket_t s) {
    static constexpr char hdr[] =
        "HTTP/1.1 200 OK\r\n"
        "Content-Type: text/event-stream\r\n"
        "Cache-Control: no-cache\r\n"
        "Access-Control-Allow-Origin: *\r\n"
        "Access-Control-Allow-Headers: *\r\n"
        "Connection: close\r\n\r\n";
    send_all(s, hdr, sizeof(hdr) - 1);
}

bool send_sse_data(socket_t s, std::string_view data) {
    std::string frame;
    frame.reserve(data.size() + 8);
    frame.append("data: ", 6);
    frame.append(data.data(), data.size());
    frame.append("\n\n", 2);
    return send_all(s, frame.data(), frame.size());
}

bool send_sse_event(socket_t s, std::string_view ev, std::string_view data) {
    std::string frame;
    frame.reserve(ev.size() + data.size() + 18);
    frame.append("event: ", 7);
    frame.append(ev.data(), ev.size());
    frame.append("\ndata: ", 7);
    frame.append(data.data(), data.size());
    frame.append("\n\n", 2);
    return send_all(s, frame.data(), frame.size());
}

enum class HttpReadStatus {
    Ok,
    Closed,
    BadRequest,
    PayloadTooLarge,
};

struct ParsedHttpRequest {
    std::string method;
    std::string path;
    std::string query;
    std::string body;
    std::string error;
};

bool parse_strict_u64(std::string_view sv, size_t& out) {
    sv = trim_ascii_ws(sv);
    if (sv.empty()) return false;
    uint64_t v = 0;
    const auto res = std::from_chars(sv.data(), sv.data() + sv.size(), v, 10);
    if (res.ec != std::errc() || res.ptr != sv.data() + sv.size()) return false;
    out = static_cast<size_t>(v);
    return true;
}

HttpReadStatus read_chunked_body(socket_t s,
                                 std::string& wire,
                                 size_t pos,
                                 std::string& out_body,
                                 std::string& out_err) {
    char buf[16384];
    auto ensure_bytes = [&](size_t need_end) -> bool {
        while (wire.size() < need_end) {
            const int n = recv_some(s, buf, sizeof(buf));
            if (n <= 0) return false;
            wire.append(buf, static_cast<size_t>(n));
        }
        return true;
    };
    auto find_crlf = [&](size_t from) -> size_t {
        for (;;) {
            const size_t idx = wire.find("\r\n", from);
            if (idx != std::string::npos) return idx;
            if (wire.size() - from > 8192) return std::string::npos;
            const int n = recv_some(s, buf, sizeof(buf));
            if (n <= 0) return std::string::npos;
            wire.append(buf, static_cast<size_t>(n));
        }
    };

    out_body.clear();
    for (;;) {
        const size_t line_end = find_crlf(pos);
        if (line_end == std::string::npos) {
            out_err = "Malformed chunked transfer encoding";
            return HttpReadStatus::BadRequest;
        }
        std::string_view sz_line(wire.data() + pos, line_end - pos);
        const size_t semi = sz_line.find(';');
        if (semi != std::string_view::npos) sz_line = sz_line.substr(0, semi);
        sz_line = trim_ascii_ws(sz_line);
        if (sz_line.empty()) {
            out_err = "Empty chunk size in chunked body";
            return HttpReadStatus::BadRequest;
        }
        uint64_t chunk_sz_u64 = 0;
        const auto res = std::from_chars(sz_line.data(), sz_line.data() + sz_line.size(), chunk_sz_u64, 16);
        if (res.ec != std::errc() || res.ptr != sz_line.data() + sz_line.size()) {
            out_err = "Invalid hex chunk size";
            return HttpReadStatus::BadRequest;
        }
        const size_t chunk_sz = static_cast<size_t>(chunk_sz_u64);
        pos = line_end + 2;

        if (chunk_sz == 0) {
            // Consume optional trailer headers ending in empty line (\r\n)
            for (;;) {
                const size_t t_end = find_crlf(pos);
                if (t_end == std::string::npos) break;
                if (t_end == pos) break;
                pos = t_end + 2;
            }
            return HttpReadStatus::Ok;
        }

        if (chunk_sz > kMaxHttpBodyBytes || out_body.size() + chunk_sz > kMaxHttpBodyBytes) {
            out_err = "Chunked request body exceeds 64 MiB limit";
            return HttpReadStatus::PayloadTooLarge;
        }
        if (!ensure_bytes(pos + chunk_sz + 2)) {
            out_err = "Incomplete chunked request body";
            return HttpReadStatus::BadRequest;
        }
        if (wire[pos + chunk_sz] != '\r' || wire[pos + chunk_sz + 1] != '\n') {
            out_err = "Missing CRLF terminator after chunk data";
            return HttpReadStatus::BadRequest;
        }
        out_body.append(wire.data() + pos, chunk_sz);
        pos += chunk_sz + 2;

        // Compact already-consumed wire prefix when decoding multi-megabyte chunked streams
        if (pos >= 65536) {
            wire.erase(0, pos);
            pos = 0;
        }
    }
}

HttpReadStatus read_http_request(socket_t s, ParsedHttpRequest& req) {
    std::string raw;
    raw.reserve(16384);
    char buf[16384];
    size_t header_end = std::string::npos;

    while (header_end == std::string::npos) {
        const int n = recv_some(s, buf, sizeof(buf));
        if (n <= 0) {
            if (raw.empty()) return HttpReadStatus::Closed;
            req.error = "Incomplete HTTP request headers";
            return HttpReadStatus::BadRequest;
        }
        raw.append(buf, static_cast<size_t>(n));
        header_end = raw.find("\r\n\r\n");
        if (header_end == std::string::npos && raw.size() > kMaxHttpHeaderBytes) {
            req.error = "HTTP headers exceed 64 KiB limit";
            return HttpReadStatus::BadRequest;
        }
    }

    const size_t req_line_end = raw.find("\r\n");
    if (req_line_end == std::string::npos || req_line_end > header_end) {
        req.error = "Malformed HTTP request line";
        return HttpReadStatus::BadRequest;
    }

    {
        std::istringstream iss(raw.substr(0, req_line_end));
        std::string target;
        if (!(iss >> req.method >> target)) {
            req.error = "Malformed HTTP request line";
            return HttpReadStatus::BadRequest;
        }
        const size_t qpos = target.find('?');
        if (qpos != std::string::npos) {
            req.path = target.substr(0, qpos);
            req.query = target.substr(qpos + 1);
        } else {
            req.path = std::move(target);
        }
    }

    bool has_content_length = false;
    size_t content_len = 0;
    bool is_chunked = false;
    bool expect_100 = false;

    size_t line_pos = req_line_end + 2;
    while (line_pos < header_end) {
        size_t next_crlf = raw.find("\r\n", line_pos);
        if (next_crlf == std::string::npos || next_crlf > header_end) {
            next_crlf = header_end;
        }
        const std::string_view line(raw.data() + line_pos, next_crlf - line_pos);
        const size_t colon = line.find(':');
        if (colon != std::string_view::npos) {
            const std::string hname = lower_ascii(trim_ascii_ws(line.substr(0, colon)));
            const std::string_view hval = trim_ascii_ws(line.substr(colon + 1));
            if (hname == "content-length") {
                if (!parse_strict_u64(hval, content_len)) {
                    req.error = "Invalid Content-Length header";
                    return HttpReadStatus::BadRequest;
                }
                has_content_length = true;
            } else if (hname == "transfer-encoding") {
                if (lower_ascii(hval).find("chunked") != std::string::npos) {
                    is_chunked = true;
                }
            } else if (hname == "expect") {
                if (lower_ascii(hval).find("100-continue") != std::string::npos) {
                    expect_100 = true;
                }
            }
        }
        if (next_crlf >= header_end) break;
        line_pos = next_crlf + 2;
    }

    if (!is_chunked && has_content_length && content_len > kMaxHttpBodyBytes) {
        req.error = "Request body exceeds 64 MiB limit";
        return HttpReadStatus::PayloadTooLarge;
    }

    const size_t body_start = header_end + 4;
    if (expect_100) {
        static constexpr char kContinue[] = "HTTP/1.1 100 Continue\r\n\r\n";
        send_all(s, kContinue, sizeof(kContinue) - 1);
    }

    if (is_chunked) {
        return read_chunked_body(s, raw, body_start, req.body, req.error);
    }

    if (has_content_length && content_len > 0) {
        const size_t total_needed = body_start + content_len;
        if (raw.capacity() < total_needed) {
            raw.reserve(total_needed);
        }
        while (raw.size() < total_needed) {
            const int n = recv_some(s, buf, sizeof(buf));
            if (n <= 0) {
                req.error = "Incomplete HTTP request body";
                return HttpReadStatus::BadRequest;
            }
            raw.append(buf, static_cast<size_t>(n));
        }
        req.body.assign(raw.data() + body_start, content_len);
    }

    return HttpReadStatus::Ok;
}

json::Value make_usage_json(const GenerateResult& gres) {
    json::Value usage = json::Value::object();
    usage["prompt_tokens"] = gres.prompt_tokens;
    usage["completion_tokens"] = gres.completion_tokens;
    usage["total_tokens"] = gres.prompt_tokens + gres.completion_tokens;
    return usage;
}

json::Value make_timings_json(const GenerateResult& gres) {
    json::Value tm = json::Value::object();
    tm["prompt_n"] = gres.prompt_tokens;
    tm["prompt_cached_n"] = gres.prefix_cached_tokens;
    tm["prompt_ms"] = gres.prefill_ms;
    tm["prompt_per_second"] = gres.prefill_tok_per_sec;
    tm["predicted_n"] = gres.completion_tokens;
    tm["predicted_ms"] = gres.decode_ms;
    tm["predicted_per_second"] = gres.decode_tok_per_sec;
    tm["vision_encode_ms"] = gres.vision_encode_ms;
    tm["audio_encode_ms"] = gres.audio_encode_ms;
    tm["eagle_acceptance_rate"] = gres.mtp_acceptance_rate;
    tm["eagle_tau"] = gres.mtp_speedup;
    return tm;
}

json::Value make_telemetry_json(const TelemetrySnapshot& t, bool eagle_loaded) {
    json::Value j = json::Value::object();
    j["timestamp_us"] = static_cast<uint64_t>(t.timestamp_us);
    j["vram_used_bytes"] = static_cast<uint64_t>(t.vram_used_bytes);
    j["vram_total_bytes"] = static_cast<uint64_t>(t.vram_total_bytes);
    j["ram_cache_bytes"] = static_cast<uint64_t>(t.ram_cache_bytes);
    j["nvme_bytes_read"] = static_cast<uint64_t>(t.nvme_bytes_read);
    j["nvme_read_ops"] = static_cast<uint64_t>(t.nvme_read_ops);
    j["nvme_bandwidth_gbps"] = t.nvme_bandwidth_gbps;
    j["prefill_tok_per_sec"] = t.prefill_tok_per_sec;
    j["decode_tok_per_sec"] = t.decode_tok_per_sec;
    j["mtp_acceptance_rate"] = t.mtp_acceptance_rate;
    j["mtp_speedup"] = t.mtp_speedup;
    j["kv_pages_vram"] = static_cast<int>(t.kv_pages_vram);
    j["kv_pages_ram"] = static_cast<int>(t.kv_pages_ram);
    j["kv_pages_nvme"] = static_cast<int>(t.kv_pages_nvme);
    j["kv_pages_total"] = static_cast<int>(t.kv_pages_total);
    j["active_sequences"] = static_cast<int>(t.active_sequences);
    j["cuda_graph_hits"] = static_cast<int>(t.cuda_graph_hits);
    j["model_loaded"] = t.model_loaded;
    j["mmproj_loaded"] = t.mmproj_loaded;
    j["mtp_loaded"] = t.mtp_loaded;
    j["eagle_loaded"] = eagle_loaded;
    return j;
}

const char* tier_mode_str(MemoryTierMode m) {
    switch (m) {
        case MemoryTierMode::GPU_ONLY: return "gpu_only";
        case MemoryTierMode::GPU_RAM: return "gpu_ram";
        case MemoryTierMode::GPU_NVME: return "gpu_nvme";
        case MemoryTierMode::GPU_RAM_NVME: return "gpu_ram_nvme";
        default: return "auto";
    }
}

const char* kv_dtype_str(KVCacheDType dt) {
    switch (dt) {
        case KVCacheDType::FP8_E4M3: return "fp8";
        case KVCacheDType::Q8_0: return "q8";
        case KVCacheDType::Q4_0: return "q4";
        case KVCacheDType::BF16: return "bf16";
        default: return "f16";
    }
}

json::Value make_recommended_sampling_json(const std::string& arch_raw, const std::string& name_raw) {
    const std::string arch = lower_ascii(arch_raw);
    const std::string name = lower_ascii(name_raw);

    std::string family = "generic";
    double temp = 0.7;
    double top_p = 0.9;
    int top_k = 40;
    double min_p = 0.05;
    double repeat_penalty = 1.05;
    bool supports_thinking = false;
    int max_out = 4096;
    int ctx_k = 16;
    std::string notes = "Balanced general-purpose sampling defaults.";

    if (arch == "muse-glimmer" || arch == "muse_glimmer" ||
        name.find("muse-glimmer") != std::string::npos ||
        name.find("muse_glimmer") != std::string::npos ||
        name.find("muse glimmer") != std::string::npos) {
        family = "muse-glimmer";
        temp = 1.0; top_p = 0.95; top_k = 64; min_p = 0.0; repeat_penalty = 1.0;
        supports_thinking = true; max_out = 8192; ctx_k = 32;
        notes = "Muse-Glimmer-1.5 official baseline (temp=1.0, top_p=0.95, top_k=64); thinking OFF by default in Sonic.";
    } else if (arch == "gemma4" || arch == "gemma4-assistant" ||
        name.find("gemma-4") != std::string::npos || name.find("gemma4") != std::string::npos) {
        family = "gemma4";
        temp = 1.0; top_p = 0.95; top_k = 64; min_p = 0.0; repeat_penalty = 1.0;
        supports_thinking = true; max_out = 8192; ctx_k = 128;
        notes = "Google Gemma 4 official baseline (temp=1.0, top_p=0.95, top_k=64); thinking OFF by default in Sonic.";
    } else if (arch.find("gpt-oss") != std::string::npos || name.find("gpt-oss") != std::string::npos ||
               name.find("gpt_oss") != std::string::npos) {
        family = "gpt-oss";
        temp = 1.0; top_p = 1.0; top_k = 0; min_p = 0.0; repeat_penalty = 1.0;
        supports_thinking = true; max_out = 16384; ctx_k = 64;
        notes = "OpenAI gpt-oss official Harmony defaults (temp=1.0, top_p=1.0, top_k=0).";
    } else if ((arch.find("qwen3") != std::string::npos || name.find("qwen3") != std::string::npos) &&
               name.find("coder") != std::string::npos) {
        family = "qwen3-coder";
        temp = 0.7; top_p = 0.8; top_k = 20; min_p = 0.0; repeat_penalty = 1.05;
        supports_thinking = true; max_out = 16384; ctx_k = 64;
        notes = "Qwen3-Coder official non-thinking defaults (temp=0.7, top_p=0.8, top_k=20, repeat_penalty=1.05).";
    } else if (arch.find("qwen3") != std::string::npos || name.find("qwen3") != std::string::npos) {
        family = "qwen3";
        temp = 0.7; top_p = 0.8; top_k = 20; min_p = 0.0; repeat_penalty = 1.0;
        supports_thinking = true; max_out = 8192; ctx_k = 32;
        notes = "Qwen3 official non-thinking defaults (temp=0.7, top_p=0.8, top_k=20).";
    } else if (arch.find("qwen2") != std::string::npos || name.find("qwen2.5") != std::string::npos) {
        family = "qwen2.5";
        temp = 0.7; top_p = 0.8; top_k = 20; min_p = 0.0; repeat_penalty = 1.05;
        supports_thinking = false; max_out = 8192; ctx_k = 32;
        notes = "Qwen2.5 official defaults (temp=0.7, top_p=0.8, top_k=20, repeat_penalty=1.05).";
    } else if ((arch.find("deepseek") != std::string::npos || name.find("deepseek") != std::string::npos) &&
               (name.find("-r1") != std::string::npos || name.find("_r1") != std::string::npos)) {
        family = "deepseek-r1";
        temp = 0.6; top_p = 0.95; top_k = 40; min_p = 0.0; repeat_penalty = 1.0;
        supports_thinking = true; max_out = 16384; ctx_k = 32;
        notes = "DeepSeek-R1 official sampling (temp=0.6, top_p=0.95).";
    } else if (arch.find("deepseek") != std::string::npos || name.find("deepseek") != std::string::npos) {
        family = "deepseek-v3";
        temp = 0.3; top_p = 0.95; top_k = 40; min_p = 0.0; repeat_penalty = 1.0;
        supports_thinking = (name.find("v3.1") != std::string::npos || name.find("v3.2") != std::string::npos);
        max_out = 8192; ctx_k = 32;
        notes = "DeepSeek-V3 coding-balanced defaults (temp=0.3, top_p=0.95).";
    } else if (name.find("devstral") != std::string::npos) {
        family = "devstral";
        temp = 0.15; top_p = 0.95; top_k = 0; min_p = 0.01; repeat_penalty = 1.0;
        supports_thinking = false; max_out = 8192; ctx_k = 64;
        notes = "Mistral Devstral official generation_config defaults (temp=0.15, min_p=0.01).";
    } else if (arch.find("mistral") != std::string::npos || name.find("mistral") != std::string::npos ||
               name.find("codestral") != std::string::npos) {
        family = "mistral";
        temp = (name.find("codestral") != std::string::npos) ? 0.2 : 0.3;
        top_p = 0.95; top_k = 0; min_p = 0.05; repeat_penalty = 1.0;
        supports_thinking = (name.find("magistral") != std::string::npos);
        max_out = 8192; ctx_k = 32;
        notes = "Mistral AI low-temperature instruct/coding defaults.";
    } else if (arch.find("phi") != std::string::npos || name.find("phi-4") != std::string::npos ||
               name.find("phi4") != std::string::npos) {
        family = "phi4";
        const bool is_reason = (name.find("reason") != std::string::npos);
        temp = is_reason ? 0.8 : 0.1;
        top_p = is_reason ? 0.95 : 0.7;
        top_k = 40; min_p = 0.0; repeat_penalty = 1.0;
        supports_thinking = is_reason; max_out = is_reason ? 8192 : 4096; ctx_k = 16;
        notes = "Microsoft Phi-4 official defaults (temp=0.1, top_p=0.7).";
    } else if (arch == "llama" || name.find("llama-3") != std::string::npos || name.find("llama3") != std::string::npos) {
        family = "llama3";
        temp = 0.6; top_p = 0.9; top_k = 40; min_p = 0.0; repeat_penalty = 1.0;
        supports_thinking = false; max_out = 8192; ctx_k = 32;
        notes = "Meta Llama 3.1/3.2/3.3 official instruction defaults (temp=0.6, top_p=0.9).";
    }

    json::Value s = json::Value::object();
    s["family"] = family;
    s["temperature"] = temp;
    s["top_p"] = top_p;
    s["top_k"] = top_k;
    s["min_p"] = min_p;
    s["repeat_penalty"] = repeat_penalty;
    s["supports_thinking"] = supports_thinking;
    s["recommended_thinking"] = false;
    s["recommended_max_output_tokens"] = max_out;
    s["recommended_ctx_k"] = ctx_k;
    s["notes"] = notes;
    return s;
}

json::Value make_autotune_json(SonicEngine& engine) {
    const TelemetrySnapshot t = engine.telemetry();
    const GpuMemoryInfo gi = query_gpu_memory_info(0);
    const LoadOptions& opts = engine.load_options();
    const auto& sdef = http_spec_defaults();
    const bool eagle_loaded = engine.muse_eagle().is_loaded();
    const bool drafter_avail = t.mtp_loaded || eagle_loaded;

    json::Value j = json::Value::object();
    j["model_loaded"] = engine.is_loaded();

    std::string arch_name;
    std::string model_name;
    int model_max_ctx = 0;
    int shared_kv_layers = 0;
    int swa_window = 0;
    if (engine.is_loaded()) {
        const ModelConfig& cfg = engine.model_config();
        arch_name = cfg.arch_name;
        model_name = cfg.model_name;
        model_max_ctx = cfg.max_context;
        shared_kv_layers = cfg.shared_kv_layers;
        swa_window = cfg.swa_window;
    }
    j["architecture"] = arch_name;
    j["model_name"] = model_name;

    json::Value gpu = json::Value::object();
    gpu["name"] = gi.device_name;
    gpu["sm_major"] = gi.sm_major;
    gpu["sm_minor"] = gi.sm_minor;
    gpu["vram_total_bytes"] = static_cast<uint64_t>(gi.total_bytes);
    gpu["vram_free_bytes"] = static_cast<uint64_t>(gi.free_bytes);
    gpu["vram_used_bytes"] = static_cast<uint64_t>(t.vram_used_bytes);
    gpu["vram_budget_bytes"] = static_cast<uint64_t>(opts.vram_budget_bytes);
    j["gpu"] = std::move(gpu);

    json::Value active = json::Value::object();
    active["tier"] = tier_mode_str(opts.tier_mode);
    active["kv_dtype"] = kv_dtype_str(opts.kv_dtype);
    active["max_context"] = opts.max_context;
    active["model_max_context"] = model_max_ctx;
    active["lm_head_q4"] = opts.lm_head_q4;
    active["mmproj_loaded"] = t.mmproj_loaded;
    active["mtp_loaded"] = t.mtp_loaded;
    active["eagle_loaded"] = eagle_loaded;
    active["lora_loaded"] = !opts.lora_path.empty();
    active["use_mtp"] = drafter_avail && sdef.use_mtp.load(std::memory_order_relaxed);
    active["use_spec_tree"] = drafter_avail && sdef.use_spec_tree.load(std::memory_order_relaxed);
    active["use_spec_hybrid"] = drafter_avail && sdef.use_spec_hybrid.load(std::memory_order_relaxed);
    active["enable_thinking"] = sdef.enable_thinking.load(std::memory_order_relaxed);
    j["active_config"] = std::move(active);

    const auto& kv = engine.kv_cache();
    json::Value kvj = json::Value::object();
    kvj["vram_bytes"] = static_cast<uint64_t>(kv.vram_bytes());
    kvj["pages_vram"] = static_cast<int>(kv.pages_in_vram());
    kvj["seq_len"] = kv.seq_len();
    kvj["physical_layers"] = kv.num_physical_layers();
    kvj["shared_kv_layers"] = shared_kv_layers;
    kvj["swa_window"] = swa_window;
    j["kv_cache"] = std::move(kvj);

    j["recommended_sampling"] = make_recommended_sampling_json(arch_name, model_name);
    return j;
}

void parse_openai_messages(const json::Value& msgs, GenerateRequest& greq) {
    for (const auto& m : msgs.as_array()) {
        ChatMessage cm;
        cm.role = m.at("role").as_string("user");
        cm.tool_name = m.at("name").as_string();
        cm.tool_call_id = m.at("tool_call_id").as_string();
        const auto& c = m.at("content");
        if (c.is_string()) {
            cm.content = c.as_string();
        } else if (c.is_array()) {
            for (const auto& part : c.as_array()) {
                const std::string ptype = part.at("type").as_string();
                if (ptype == "text" || ptype == "input_text") {
                    cm.content += part.at("text").as_string();
                } else if (ptype == "image_url" || ptype == "input_image") {
                    const auto& iv = part.at("image_url");
                    const std::string raw_url = iv.is_string() ? iv.as_string() : iv.at("url").as_string();
                    const std::string url = normalize_image_url(raw_url);
                    if (!url.empty()) {
                        greq.image_paths.push_back(url);
                        cm.num_images++;
                    }
                } else if (ptype == "image" && part.contains("source") && part.at("source").is_object()) {
                    // Anthropic-style {"type":"image","source":{"type":"base64","media_type":"image/png","data":"..."}}
                    const auto& src = part.at("source");
                    if (src.at("type").as_string() == "base64") {
                        const std::string media = src.at("media_type").as_string("image/png");
                        const std::string data = src.at("data").as_string();
                        if (!data.empty()) {
                            greq.image_paths.push_back("data:" + lower_ascii(media) + ";base64," + data);
                            cm.num_images++;
                        }
                    } else if (src.contains("url")) {
                        const std::string url = normalize_image_url(src.at("url").as_string());
                        if (!url.empty()) {
                            greq.image_paths.push_back(url);
                            cm.num_images++;
                        }
                    }
                } else if (ptype == "image_path") {
                    const std::string path = normalize_image_url(part.at("path").as_string());
                    if (!path.empty()) {
                        greq.image_paths.push_back(path);
                        cm.num_images++;
                    }
                } else if (ptype == "input_audio") {
                    const std::string path = normalize_image_url(part.at("input_audio").at("path").as_string());
                    if (!path.empty()) {
                        greq.audio_paths.push_back(path);
                        cm.num_audios++;
                    }
                } else if (ptype == "audio_path") {
                    const std::string path = normalize_image_url(part.at("path").as_string());
                    if (!path.empty()) {
                        greq.audio_paths.push_back(path);
                        cm.num_audios++;
                    }
                }
            }
        }
        greq.messages.push_back(std::move(cm));
    }
}

} // namespace

void set_http_spec_defaults(bool use_mtp, bool use_spec_tree, bool use_spec_hybrid) {
    auto& d = http_spec_defaults();
    d.use_mtp.store(use_mtp, std::memory_order_relaxed);
    d.use_spec_tree.store(use_spec_tree, std::memory_order_relaxed);
    d.use_spec_hybrid.store(use_spec_hybrid, std::memory_order_relaxed);
}

void set_http_thinking_default(bool enable_thinking) {
    http_spec_defaults().enable_thinking.store(enable_thinking, std::memory_order_relaxed);
}

HttpServer::HttpServer(SonicEngine& engine) : engine_(engine) {}

HttpServer::~HttpServer() {
    stop();
}

Status HttpServer::start(const std::string& host, uint16_t port) {
    stop();
    host_ = host;
    port_ = port;

#ifdef _WIN32
    WSADATA wsa{};
    if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) {
        return Status::Error(1, "WSAStartup failed");
    }
#endif

    socket_t s = ::socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    if (s == INVALID_SOCK) return Status::Error(2, "Failed to create HTTP listen socket");

    int opt = 1;
    setsockopt(s, SOL_SOCKET, SO_REUSEADDR, reinterpret_cast<const char*>(&opt), sizeof(opt));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port_);
    inet_pton(AF_INET, host_.c_str(), &addr.sin_addr);

    if (::bind(s, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
        close_sock(s);
        return Status::Error(3, "Failed to bind HTTP server to " + host_ + ":" + std::to_string(port_));
    }
    if (::listen(s, 64) != 0) {
        close_sock(s);
        return Status::Error(4, "Failed to listen on HTTP socket");
    }

    listen_sock_ = static_cast<intptr_t>(s);
    running_.store(true);
    listen_thread_ = std::thread(&HttpServer::listen_loop, this);
    return Status::Ok();
}

void HttpServer::stop() {
    if (!running_.exchange(false)) return;
    if (listen_sock_ != -1) {
        close_sock(static_cast<socket_t>(listen_sock_));
        listen_sock_ = -1;
    }
    if (listen_thread_.joinable()) listen_thread_.join();
}

void HttpServer::listen_loop() {
    socket_t srv = static_cast<socket_t>(listen_sock_);
    while (running_.load()) {
        sockaddr_in cli_addr{};
        socklen_t len = sizeof(cli_addr);
        socket_t cli = ::accept(srv, reinterpret_cast<sockaddr*>(&cli_addr), &len);
        if (cli == INVALID_SOCK) {
            if (!running_.load()) break;
            continue;
        }
        std::thread(&HttpServer::handle_client, this, static_cast<intptr_t>(cli)).detach();
    }
}

void HttpServer::handle_client(intptr_t sock_fd) {
    socket_t s = static_cast<socket_t>(sock_fd);
    configure_client_socket(s);

    ParsedHttpRequest http_req;
    const HttpReadStatus rstat = read_http_request(s, http_req);
    if (rstat == HttpReadStatus::Closed) {
        finish_client_socket(s, false);
        return;
    }
    if (rstat == HttpReadStatus::PayloadTooLarge) {
        send_json_error(s, 413, "Payload Too Large", http_req.error);
        finish_client_socket(s);
        return;
    }
    if (rstat != HttpReadStatus::Ok) {
        send_json_error(s, 400, "Bad Request", http_req.error);
        finish_client_socket(s);
        return;
    }

    const std::string& method = http_req.method;
    const std::string& path   = http_req.path;
    const std::string& body   = http_req.body;

    if (method == "OPTIONS") {
        static constexpr char cors[] =
            "HTTP/1.1 204 No Content\r\n"
            "Access-Control-Allow-Origin: *\r\n"
            "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
            "Access-Control-Allow-Headers: *\r\n"
            "Connection: close\r\n\r\n";
        send_all(s, cors, sizeof(cors) - 1);
        finish_client_socket(s);
        return;
    }

    // ---- GET /v1/models ----
    if (method == "GET" && (path == "/v1/models" || path == "/models")) {
        json::Value resp = json::Value::object();
        resp["object"] = "list";
        json::Value data = json::Value::array();
        if (engine_.is_loaded()) {
            json::Value m = json::Value::object();
            m["id"] = engine_.model_config().model_name;
            m["object"] = "model";
            m["created"] = unix_epoch_seconds();
            m["owned_by"] = "sonic";
            data.push_back(std::move(m));
        }
        resp["data"] = std::move(data);
        send_json_response(s, 200, "OK", resp.dump());
        finish_client_socket(s);
        return;
    }

    // ---- GET /sonic/v1/telemetry & /health ----
    if (method == "GET" && (path == "/sonic/v1/telemetry" || path == "/v1/telemetry" || path == "/health")) {
        send_json_response(s, 200, "OK",
                           make_telemetry_json(engine_.telemetry(), engine_.muse_eagle().is_loaded()).dump());
        finish_client_socket(s);
        return;
    }

    // ---- GET /v1/autotune ----
    if (method == "GET" && (path == "/v1/autotune" || path == "/sonic/v1/autotune")) {
        send_json_response(s, 200, "OK", make_autotune_json(engine_).dump());
        finish_client_socket(s);
        return;
    }

    // ---- GET /sonic/v1/kv/stats ----
    if (method == "GET" && path == "/sonic/v1/kv/stats") {
        const auto& kv = engine_.kv_cache();
        json::Value j = json::Value::object();
        j["seq_len"] = kv.seq_len();
        j["vram_bytes"] = static_cast<uint64_t>(kv.vram_bytes());
        j["pages_vram"] = static_cast<int>(kv.pages_in_vram());
        j["pages_ram"] = static_cast<int>(kv.pages_in_ram());
        j["pages_nvme"] = static_cast<int>(kv.pages_in_nvme());
        j["prefix_hash"] = static_cast<uint64_t>(kv.prefix_hash());
        send_json_response(s, 200, "OK", j.dump());
        finish_client_socket(s);
        return;
    }

    // ---- POST /sonic/v1/kv/save & /load ----
    if (method == "POST" && (path == "/sonic/v1/kv/save" || path == "/sonic/v1/kv/load")) {
        try {
            auto j = json::parse(body);
            std::string fpath = j.at("path").as_string("sonic_kv.bin");
            Status st = (path == "/sonic/v1/kv/save")
                            ? engine_.save_kv_prefix(fpath)
                            : engine_.load_kv_prefix(fpath);
            json::Value r = json::Value::object();
            r["ok"] = st.ok;
            r["message"] = st.message;
            send_json_response(s, st.ok ? 200 : 400, st.ok ? "OK" : "Bad Request", r.dump());
        } catch (const std::exception& e) {
            send_json_error(s, 400, "Bad Request", e.what());
        }
        finish_client_socket(s);
        return;
    }

    // ---- POST /sonic/v1/model/load & /unload ----
    if (method == "POST" && path == "/sonic/v1/model/load") {
        try {
            auto j = json::parse(body);
            LoadOptions opts;
            opts.model_path = j.at("model_path").as_string();
            opts.lora_path = j.at("lora_path").as_string();
            if (j.contains("lora_scale") && j.at("lora_scale").is_number()) {
                opts.lora_scale = static_cast<float>(j.at("lora_scale").as_double(1.0));
            }
            opts.mmproj_path = j.at("mmproj_path").as_string();
            opts.mtp_path = j.at("mtp_path").as_string();
            opts.eagle_path = j.at("eagle_path").as_string();
            opts.auto_discover_companions = j.at("auto_discover_companions").as_bool(false);
            opts.lm_head_q4 = j.at("lm_head_q4").as_bool(false);
            opts.max_context = static_cast<int>(j.at("max_context").as_i64(4096));
            opts.tier_mode = static_cast<MemoryTierMode>(j.at("tier_mode").as_u64(0));
            opts.kv_dtype = static_cast<KVCacheDType>(j.at("kv_dtype").as_u64(0));
            Status st = engine_.load(opts);
            json::Value r = json::Value::object();
            r["ok"] = st.ok;
            r["message"] = st.message;
            send_json_response(s, st.ok ? 200 : 500, st.ok ? "OK" : "Internal Server Error", r.dump());
        } catch (const std::exception& e) {
            send_json_error(s, 400, "Bad Request", e.what());
        }
        finish_client_socket(s);
        return;
    }
    if (method == "POST" && path == "/sonic/v1/model/unload") {
        engine_.unload();
        send_json_response(s, 200, "OK", "{\"ok\":true}");
        finish_client_socket(s);
        return;
    }

    // ---- POST /sonic/v1/bench ----
    if (method == "POST" && path == "/sonic/v1/bench") {
        try {
            auto j = body.empty() ? json::Value::object() : json::parse(body);
            const int pp = static_cast<int>(j.at("pp").as_i64(256));
            const int tg = static_cast<int>(j.at("tg").as_i64(64));
            const bool mtp = j.at("mtp").as_bool(false);
            double pp_tps = 0.0, tg_tps = 0.0, acc = 0.0;
            Status st = engine_.benchmark_tokens(pp, tg, mtp, 4, pp_tps, tg_tps, acc);
            json::Value r = json::Value::object();
            r["ok"] = st.ok;
            r["pp_tps"] = pp_tps;
            r["tg_tps"] = tg_tps;
            r["mtp_acceptance_rate"] = acc;
            send_json_response(s, st.ok ? 200 : 500, st.ok ? "OK" : "Internal Server Error", r.dump());
        } catch (const std::exception& e) {
            send_json_error(s, 400, "Bad Request", e.what());
        }
        finish_client_socket(s);
        return;
    }

    // ---- POST /v1/embeddings ----
    if (method == "POST" && path == "/v1/embeddings") {
        try {
            auto j = json::parse(body);
            std::string input = j.at("input").as_string();
            std::vector<float> emb;
            Status st = engine_.embed(input, emb);
            if (!st) {
                send_json_error(s, 500, "Internal Server Error", st.message);
            } else {
                json::Value arr = json::Value::array();
                for (float v : emb) arr.push_back(static_cast<double>(v));
                json::Value item = json::Value::object();
                item["object"] = "embedding";
                item["index"] = 0;
                item["embedding"] = std::move(arr);
                json::Value data = json::Value::array();
                data.push_back(std::move(item));
                json::Value resp = json::Value::object();
                resp["object"] = "list";
                resp["data"] = std::move(data);
                resp["model"] = engine_.model_config().model_name;
                send_json_response(s, 200, "OK", resp.dump());
            }
        } catch (const std::exception& e) {
            send_json_error(s, 400, "Bad Request", e.what());
        }
        finish_client_socket(s);
        return;
    }

    // ---- POST /v1/chat/completions (OpenAI-compatible, streaming SSE + non-streaming) ----
    if (method == "POST" && path == "/v1/chat/completions") {
        try {
            if (!engine_.is_loaded()) {
                send_json_error(s, 503, "Service Unavailable", "No model loaded");
                finish_client_socket(s);
                return;
            }
            auto j = json::parse(body);
            if (!j.is_object() || !j.contains("messages") || !j.at("messages").is_array() ||
                j.at("messages").as_array().empty()) {
                send_json_error(s, 400, "Bad Request", "messages must be a non-empty array");
                finish_client_socket(s);
                return;
            }

            GenerateRequest greq;
            parse_openai_messages(j.at("messages"), greq);
            if (j.contains("tools") && !j.at("tools").is_null()) {
                greq.tools_json = j.at("tools").dump();
            }
            const bool drafter_avail = engine_.mtp().is_loaded() || engine_.muse_eagle().is_loaded();
            parse_common_gen_params(j, drafter_avail, greq);

            const bool stream = j.at("stream").as_bool(false);
            const std::string model_id = engine_.model_config().model_name;
            const std::string cmpl_id = next_completion_id("chatcmpl-sonic-");
            const int64_t created_ts = unix_epoch_seconds();

            if (stream) {
                send_sse_headers(s);
                std::string escaped_model;
                escaped_model.reserve(model_id.size() + 8);
                append_json_escaped(escaped_model, model_id);
                std::string escaped_id;
                escaped_id.reserve(cmpl_id.size() + 4);
                append_json_escaped(escaped_id, cmpl_id);
                const std::string created_str = std::to_string(created_ts);

                std::string sse_buf;
                sse_buf.reserve(512);
                bool client_alive = true;
                auto send_delta_text = [&](std::string_view piece) -> bool {
                    sse_buf.clear();
                    sse_buf.append("data: {\"id\":");
                    sse_buf.append(escaped_id);
                    sse_buf.append(",\"object\":\"chat.completion.chunk\",\"created\":");
                    sse_buf.append(created_str);
                    sse_buf.append(",\"model\":");
                    sse_buf.append(escaped_model);
                    sse_buf.append(",\"choices\":[{\"index\":0,\"delta\":{\"content\":");
                    append_json_escaped(sse_buf, piece);
                    sse_buf.append("},\"finish_reason\":null}]}\n\n");
                    client_alive = send_all(s, sse_buf.data(), sse_buf.size());
                    return client_alive;
                };

                SseStopStreamBuffer stop_buf{greq.stop_strings};
                GenerateResult gres;
                Status gen_st = engine_.generate(greq, gres, [&](const TokenDelta& d) {
                    if (d.is_eos) return true;
                    return stop_buf.push(d.text, send_delta_text);
                });

                if (client_alive && !gen_st) {
                    sse_buf.clear();
                    sse_buf.append("data: {\"error\":{\"message\":");
                    append_json_escaped(sse_buf, gen_st.message);
                    sse_buf.append(",\"type\":\"engine_error\"}}\n\n");
                    send_all(s, sse_buf.data(), sse_buf.size());
                } else if (client_alive) {
                    trim_stop_strings_in_place(gres.text, greq.stop_strings, gres.finish_reason);
                    if (stop_buf.stopped_by_seq) {
                        gres.finish_reason = "stop";
                    }
                    if (stop_buf.flush_final(gres.text, send_delta_text)) {
                        const std::string reason = gres.finish_reason.empty() ? "stop" : gres.finish_reason;
                        json::Value delta = json::Value::object();
                        json::Value choice = json::Value::object();
                        choice["index"] = 0;
                        choice["delta"] = std::move(delta);
                        choice["finish_reason"] = reason;
                        json::Value choices = json::Value::array();
                        choices.push_back(std::move(choice));

                        json::Value final_chunk = json::Value::object();
                        final_chunk["id"] = cmpl_id;
                        final_chunk["object"] = "chat.completion.chunk";
                        final_chunk["created"] = created_ts;
                        final_chunk["model"] = model_id;
                        final_chunk["choices"] = std::move(choices);
                        final_chunk["usage"] = make_usage_json(gres);
                        final_chunk["timings"] = make_timings_json(gres);

                        client_alive = send_sse_data(s, final_chunk.dump());
                    }
                }
                if (client_alive) {
                    send_sse_data(s, "[DONE]");
                }
            } else {
                GenerateResult gres;
                Status st = engine_.generate(greq, gres);
                if (!st) {
                    send_json_error(s, 500, "Internal Server Error", st.message);
                } else {
                    trim_stop_strings_in_place(gres.text, greq.stop_strings, gres.finish_reason);
                    const std::string reason = gres.finish_reason.empty() ? "stop" : gres.finish_reason;
                    json::Value msg = json::Value::object();
                    msg["role"] = "assistant";
                    msg["content"] = sanitize_utf8(gres.text);
                    json::Value choice = json::Value::object();
                    choice["index"] = 0;
                    choice["message"] = std::move(msg);
                    choice["finish_reason"] = reason;
                    json::Value choices = json::Value::array();
                    choices.push_back(std::move(choice));

                    json::Value resp = json::Value::object();
                    resp["id"] = cmpl_id;
                    resp["object"] = "chat.completion";
                    resp["created"] = created_ts;
                    resp["model"] = model_id;
                    resp["choices"] = std::move(choices);
                    resp["usage"] = make_usage_json(gres);
                    resp["timings"] = make_timings_json(gres);
                    send_json_response(s, 200, "OK", resp.dump());
                }
            }
        } catch (const std::exception& e) {
            send_json_error(s, 400, "Bad Request", e.what());
        }
        finish_client_socket(s);
        return;
    }

    // ---- POST /v1/completions (OpenAI-compatible raw text completions, streaming SSE + non-streaming) ----
    if (method == "POST" && path == "/v1/completions") {
        try {
            if (!engine_.is_loaded()) {
                send_json_error(s, 503, "Service Unavailable", "No model loaded");
                finish_client_socket(s);
                return;
            }
            auto j = json::parse(body);
            if (!j.is_object() || !j.contains("prompt")) {
                send_json_error(s, 400, "Bad Request", "prompt is required");
                finish_client_socket(s);
                return;
            }

            GenerateRequest greq;
            const auto& pv = j.at("prompt");
            if (pv.is_string()) {
                greq.prompt = pv.as_string();
            } else if (pv.is_array()) {
                for (const auto& item : pv.as_array()) {
                    if (item.is_string()) greq.prompt += item.as_string();
                }
            } else {
                send_json_error(s, 400, "Bad Request", "prompt must be a string or array of strings");
                finish_client_socket(s);
                return;
            }

            const bool drafter_avail = engine_.mtp().is_loaded() || engine_.muse_eagle().is_loaded();
            parse_common_gen_params(j, drafter_avail, greq);

            const bool echo = j.at("echo").as_bool(false);
            const bool stream = j.at("stream").as_bool(false);
            const std::string model_id = engine_.model_config().model_name;
            const std::string cmpl_id = next_completion_id("cmpl-sonic-");
            const int64_t created_ts = unix_epoch_seconds();

            if (stream) {
                send_sse_headers(s);
                std::string escaped_model;
                escaped_model.reserve(model_id.size() + 8);
                append_json_escaped(escaped_model, model_id);
                std::string escaped_id;
                escaped_id.reserve(cmpl_id.size() + 4);
                append_json_escaped(escaped_id, cmpl_id);
                const std::string created_str = std::to_string(created_ts);

                std::string sse_buf;
                sse_buf.reserve(512);
                bool client_alive = true;
                auto send_delta_text = [&](std::string_view piece) -> bool {
                    sse_buf.clear();
                    sse_buf.append("data: {\"id\":");
                    sse_buf.append(escaped_id);
                    sse_buf.append(",\"object\":\"text_completion\",\"created\":");
                    sse_buf.append(created_str);
                    sse_buf.append(",\"model\":");
                    sse_buf.append(escaped_model);
                    sse_buf.append(",\"choices\":[{\"text\":");
                    append_json_escaped(sse_buf, piece);
                    sse_buf.append(",\"index\":0,\"logprobs\":null,\"finish_reason\":null}]}\n\n");
                    client_alive = send_all(s, sse_buf.data(), sse_buf.size());
                    return client_alive;
                };

                if (echo && !greq.prompt.empty()) {
                    send_delta_text(greq.prompt);
                }

                SseStopStreamBuffer stop_buf{greq.stop_strings};
                GenerateResult gres;
                Status gen_st = client_alive
                    ? engine_.generate(greq, gres, [&](const TokenDelta& d) {
                          if (d.is_eos) return true;
                          return stop_buf.push(d.text, send_delta_text);
                      })
                    : Status::Ok();

                if (client_alive && !gen_st) {
                    sse_buf.clear();
                    sse_buf.append("data: {\"error\":{\"message\":");
                    append_json_escaped(sse_buf, gen_st.message);
                    sse_buf.append(",\"type\":\"engine_error\"}}\n\n");
                    send_all(s, sse_buf.data(), sse_buf.size());
                } else if (client_alive) {
                    trim_stop_strings_in_place(gres.text, greq.stop_strings, gres.finish_reason);
                    if (stop_buf.stopped_by_seq) {
                        gres.finish_reason = "stop";
                    }
                    if (stop_buf.flush_final(gres.text, send_delta_text)) {
                        const std::string reason = gres.finish_reason.empty() ? "stop" : gres.finish_reason;
                        json::Value choice = json::Value::object();
                        choice["text"] = "";
                        choice["index"] = 0;
                        choice["logprobs"] = nullptr;
                        choice["finish_reason"] = reason;
                        json::Value choices = json::Value::array();
                        choices.push_back(std::move(choice));

                        json::Value final_chunk = json::Value::object();
                        final_chunk["id"] = cmpl_id;
                        final_chunk["object"] = "text_completion";
                        final_chunk["created"] = created_ts;
                        final_chunk["model"] = model_id;
                        final_chunk["choices"] = std::move(choices);
                        final_chunk["usage"] = make_usage_json(gres);
                        final_chunk["timings"] = make_timings_json(gres);

                        client_alive = send_sse_data(s, final_chunk.dump());
                    }
                }
                if (client_alive) {
                    send_sse_data(s, "[DONE]");
                }
            } else {
                GenerateResult gres;
                Status st = engine_.generate(greq, gres);
                if (!st) {
                    send_json_error(s, 500, "Internal Server Error", st.message);
                } else {
                    trim_stop_strings_in_place(gres.text, greq.stop_strings, gres.finish_reason);
                    const std::string reason = gres.finish_reason.empty() ? "stop" : gres.finish_reason;
                    std::string out_text = echo ? (greq.prompt + gres.text) : gres.text;
                    json::Value choice = json::Value::object();
                    choice["text"] = sanitize_utf8(out_text);
                    choice["index"] = 0;
                    choice["logprobs"] = nullptr;
                    choice["finish_reason"] = reason;
                    json::Value choices = json::Value::array();
                    choices.push_back(std::move(choice));

                    json::Value resp = json::Value::object();
                    resp["id"] = cmpl_id;
                    resp["object"] = "text_completion";
                    resp["created"] = created_ts;
                    resp["model"] = model_id;
                    resp["choices"] = std::move(choices);
                    resp["usage"] = make_usage_json(gres);
                    resp["timings"] = make_timings_json(gres);
                    send_json_response(s, 200, "OK", resp.dump());
                }
            }
        } catch (const std::exception& e) {
            send_json_error(s, 400, "Bad Request", e.what());
        }
        finish_client_socket(s);
        return;
    }

    // ---- POST /v1/messages (Anthropic-compatible, streaming SSE + non-streaming) ----
    if (method == "POST" && path == "/v1/messages") {
        try {
            if (!engine_.is_loaded()) {
                send_json_error(s, 503, "Service Unavailable", "No model loaded");
                finish_client_socket(s);
                return;
            }
            auto j = json::parse(body);
            if (!j.is_object() || !j.contains("messages") || !j.at("messages").is_array() ||
                j.at("messages").as_array().empty()) {
                send_json_error(s, 400, "Bad Request", "messages must be a non-empty array");
                finish_client_socket(s);
                return;
            }

            GenerateRequest greq;
            if (j.contains("system") && j.at("system").is_string()) {
                greq.messages.push_back({"system", j.at("system").as_string(), "", "", 0, 0});
            }
            parse_openai_messages(j.at("messages"), greq);
            if (j.contains("tools") && !j.at("tools").is_null()) {
                greq.tools_json = j.at("tools").dump();
            }
            const bool drafter_avail = engine_.mtp().is_loaded() || engine_.muse_eagle().is_loaded();
            parse_common_gen_params(j, drafter_avail, greq);

            const bool stream = j.at("stream").as_bool(false);
            const std::string model_id = engine_.model_config().model_name;
            const std::string msg_id = next_completion_id("msg_sonic_");

            if (stream) {
                send_sse_headers(s);
                std::string msg_start;
                msg_start.append("{\"type\":\"message_start\",\"message\":{\"id\":");
                append_json_escaped(msg_start, msg_id);
                msg_start.append(",\"type\":\"message\",\"role\":\"assistant\",\"content\":[]}}");
                send_sse_event(s, "message_start", msg_start);
                send_sse_event(s, "content_block_start",
                               "{\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}");

                std::string sse_buf;
                sse_buf.reserve(512);
                bool client_alive = true;
                auto send_delta_text = [&](std::string_view piece) -> bool {
                    sse_buf.clear();
                    sse_buf.append("event: content_block_delta\ndata: {\"delta\":{\"text\":");
                    append_json_escaped(sse_buf, piece);
                    sse_buf.append(",\"type\":\"text_delta\"},\"index\":0,\"type\":\"content_block_delta\"}\n\n");
                    client_alive = send_all(s, sse_buf.data(), sse_buf.size());
                    return client_alive;
                };

                SseStopStreamBuffer stop_buf{greq.stop_strings};
                GenerateResult gres;
                Status gen_st = engine_.generate(greq, gres, [&](const TokenDelta& d) {
                    if (d.is_eos) return true;
                    return stop_buf.push(d.text, send_delta_text);
                });
                if (client_alive && gen_st) {
                    trim_stop_strings_in_place(gres.text, greq.stop_strings, gres.finish_reason);
                    if (stop_buf.stopped_by_seq) {
                        gres.finish_reason = "stop";
                    }
                    stop_buf.flush_final(gres.text, send_delta_text);
                }
                if (client_alive) {
                    send_sse_event(s, "content_block_stop", "{\"type\":\"content_block_stop\",\"index\":0}");
                    json::Value md = json::Value::object();
                    md["type"] = "message_delta";
                    json::Value delta = json::Value::object();
                    delta["stop_reason"] = (gres.finish_reason == "length") ? "max_tokens" : "end_turn";
                    md["delta"] = std::move(delta);
                    json::Value usage = json::Value::object();
                    usage["input_tokens"] = gres.prompt_tokens;
                    usage["output_tokens"] = gres.completion_tokens;
                    md["usage"] = std::move(usage);
                    md["timings"] = make_timings_json(gres);
                    send_sse_event(s, "message_delta", md.dump());
                    send_sse_event(s, "message_stop", "{\"type\":\"message_stop\"}");
                }
            } else {
                GenerateResult gres;
                Status st = engine_.generate(greq, gres);
                if (!st) {
                    send_json_error(s, 500, "Internal Server Error", st.message);
                } else {
                    trim_stop_strings_in_place(gres.text, greq.stop_strings, gres.finish_reason);
                    json::Value blk = json::Value::object();
                    blk["type"] = "text";
                    blk["text"] = sanitize_utf8(gres.text);
                    json::Value content = json::Value::array();
                    content.push_back(std::move(blk));
                    json::Value usage = json::Value::object();
                    usage["input_tokens"] = gres.prompt_tokens;
                    usage["output_tokens"] = gres.completion_tokens;
                    json::Value resp = json::Value::object();
                    resp["id"] = msg_id;
                    resp["type"] = "message";
                    resp["role"] = "assistant";
                    resp["model"] = model_id;
                    resp["content"] = std::move(content);
                    resp["stop_reason"] = (gres.finish_reason == "length") ? "max_tokens" : "end_turn";
                    resp["usage"] = std::move(usage);
                    resp["timings"] = make_timings_json(gres);
                    send_json_response(s, 200, "OK", resp.dump());
                }
            }
        } catch (const std::exception& e) {
            send_json_error(s, 400, "Bad Request", e.what());
        }
        finish_client_socket(s);
        return;
    }

    send_json_response(s, 404, "Not Found", "{\"error\":\"endpoint not found\"}");
    finish_client_socket(s);
}

} // namespace sonic
