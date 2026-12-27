#include "sonic/http_server.h"
#include "sonic/json.h"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <sstream>
#include <string_view>
#include <vector>

#ifdef _WIN32
#include <winsock2.h>
#include <ws2tcpip.h>
using socket_t = SOCKET;
static constexpr socket_t INVALID_SOCK = INVALID_SOCKET;
inline void close_sock(socket_t s) { closesocket(s); }
#else
#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <unistd.h>
using socket_t = int;
static constexpr socket_t INVALID_SOCK = -1;
inline void close_sock(socket_t s) { ::close(s); }
#endif

namespace sonic {

namespace {

void configure_client_socket(socket_t s) {
    int nodelay = 1;
    setsockopt(s, IPPROTO_TCP, TCP_NODELAY, reinterpret_cast<const char*>(&nodelay), sizeof(nodelay));
    int buf_sz = 262144;
    setsockopt(s, SOL_SOCKET, SO_SNDBUF, reinterpret_cast<const char*>(&buf_sz), sizeof(buf_sz));
    setsockopt(s, SOL_SOCKET, SO_RCVBUF, reinterpret_cast<const char*>(&buf_sz), sizeof(buf_sz));
}

void append_json_escaped(std::string& out, std::string_view s) {
    json::detail::escape_string_into(s, out);
}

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

void apply_spec_defaults(const json::Value& j, bool mtp_avail, GenerateRequest& greq) {
    const auto& sdef = http_spec_defaults();
    const bool def_mtp = mtp_avail && sdef.use_mtp.load(std::memory_order_relaxed);
    greq.use_mtp = j.contains("use_mtp") ? j.at("use_mtp").as_bool(def_mtp) : def_mtp;
    const bool def_tree = greq.use_mtp && sdef.use_spec_tree.load(std::memory_order_relaxed);
    greq.use_spec_tree = j.contains("use_spec_tree") ? j.at("use_spec_tree").as_bool(def_tree) : def_tree;
    const bool def_hybrid = greq.use_mtp && sdef.use_spec_hybrid.load(std::memory_order_relaxed);
    greq.use_spec_hybrid = j.contains("use_spec_hybrid") ? j.at("use_spec_hybrid").as_bool(def_hybrid) : def_hybrid;
    if (j.contains("mtp_draft_tokens")) {
        greq.mtp_draft_tokens = static_cast<int>(j.at("mtp_draft_tokens").as_i64(4));
    }

    // Reasoning / thinking mode defaults to OFF (`false`) unless explicitly enabled
    bool think = sdef.enable_thinking.load(std::memory_order_relaxed);
    if (j.contains("enable_thinking")) {
        think = j.at("enable_thinking").as_bool(think);
    } else if (j.contains("chat_template_kwargs") && j.at("chat_template_kwargs").is_object() &&
               j.at("chat_template_kwargs").contains("enable_thinking")) {
        think = j.at("chat_template_kwargs").at("enable_thinking").as_bool(think);
    } else if (j.contains("thinking")) {
        const auto& tv = j.at("thinking");
        if (tv.is_bool()) {
            think = tv.as_bool(think);
        } else if (tv.is_object() && tv.contains("type")) {
            const std::string ttype = tv.at("type").as_string();
            if (ttype == "enabled") think = true;
            else if (ttype == "disabled") think = false;
        }
    } else if (j.contains("reasoning_effort") && j.at("reasoning_effort").is_string()) {
        const std::string eff = j.at("reasoning_effort").as_string();
        if (eff == "none" || eff == "off" || eff == "disabled") think = false;
    }
    greq.enable_thinking = think;
}

bool send_all(socket_t s, const char* data, size_t len) {
    size_t sent = 0;
    while (sent < len) {
        int n = static_cast<int>(::send(s, data + sent, static_cast<int>(len - sent), 0));
        if (n <= 0) return false;
        sent += static_cast<size_t>(n);
    }
    return true;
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
    body.reserve(err.size() + 16);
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
        "Connection: keep-alive\r\n\r\n";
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

json::Value make_telemetry_json(const TelemetrySnapshot& t) {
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
                std::string ptype = part.at("type").as_string();
                if (ptype == "text") {
                    cm.content += part.at("text").as_string();
                } else if (ptype == "image_url") {
                    std::string url = part.at("image_url").at("url").as_string();
                    if (url.rfind("file:///", 0) == 0) url = url.substr(8);
                    else if (url.rfind("file://", 0) == 0) url = url.substr(7);
                    if (!url.empty()) {
                        greq.image_paths.push_back(url);
                        cm.num_images++;
                    }
                } else if (ptype == "image_path") {
                    std::string path = part.at("path").as_string();
                    if (!path.empty()) {
                        greq.image_paths.push_back(path);
                        cm.num_images++;
                    }
                } else if (ptype == "input_audio") {
                    std::string path = part.at("input_audio").at("path").as_string();
                    if (!path.empty()) {
                        greq.audio_paths.push_back(path);
                        cm.num_audios++;
                    }
                } else if (ptype == "audio_path") {
                    std::string path = part.at("path").as_string();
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
    if (::listen(s, 32) != 0) {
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

    // Read HTTP request headers + body
    std::string raw;
    raw.reserve(16384);
    char buf[16384];
    size_t header_end = std::string::npos;
    size_t content_len = 0;

    while (raw.size() < 32ULL * 1024 * 1024) {
        int n = static_cast<int>(::recv(s, buf, sizeof(buf), 0));
        if (n <= 0) break;
        raw.append(buf, static_cast<size_t>(n));
        if (header_end == std::string::npos) {
            header_end = raw.find("\r\n\r\n");
            if (header_end != std::string::npos) {
                std::string hdrs = raw.substr(0, header_end);
                std::string lower = hdrs;
                std::transform(lower.begin(), lower.end(), lower.begin(), ::tolower);
                size_t cl = lower.find("content-length:");
                if (cl != std::string::npos) {
                    content_len = static_cast<size_t>(std::strtoull(lower.c_str() + cl + 15, nullptr, 10));
                }
            }
        }
        if (header_end != std::string::npos && raw.size() >= header_end + 4 + content_len) {
            break;
        }
    }

    if (header_end == std::string::npos) {
        close_sock(s);
        return;
    }

    std::string req_line = raw.substr(0, raw.find("\r\n"));
    std::string body = raw.substr(header_end + 4, content_len);
    std::istringstream iss(req_line);
    std::string method, path;
    iss >> method >> path;

    if (method == "OPTIONS") {
        const char* cors =
            "HTTP/1.1 204 No Content\r\n"
            "Access-Control-Allow-Origin: *\r\n"
            "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
            "Access-Control-Allow-Headers: *\r\n"
            "Connection: close\r\n\r\n";
        send_all(s, cors, std::strlen(cors));
        close_sock(s);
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
            m["owned_by"] = "sonic";
            data.push_back(std::move(m));
        }
        resp["data"] = std::move(data);
        send_json_response(s, 200, "OK", resp.dump());
        close_sock(s);
        return;
    }

    // ---- GET /sonic/v1/telemetry ----
    if (method == "GET" && (path == "/sonic/v1/telemetry" || path == "/v1/telemetry" || path == "/health")) {
        send_json_response(s, 200, "OK", make_telemetry_json(engine_.telemetry()).dump());
        close_sock(s);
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
        close_sock(s);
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
        close_sock(s);
        return;
    }

    // ---- POST /sonic/v1/model/load & /unload ----
    if (method == "POST" && path == "/sonic/v1/model/load") {
        try {
            auto j = json::parse(body);
            LoadOptions opts;
            opts.model_path = j.at("model_path").as_string();
            opts.mmproj_path = j.at("mmproj_path").as_string();
            opts.mtp_path = j.at("mtp_path").as_string();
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
        close_sock(s);
        return;
    }
    if (method == "POST" && path == "/sonic/v1/model/unload") {
        engine_.unload();
        send_json_response(s, 200, "OK", "{\"ok\":true}");
        close_sock(s);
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
            send_json_response(s, st.ok ? 200 : 500, st.ok ? "OK" : "Error", r.dump());
        } catch (const std::exception& e) {
            send_json_error(s, 400, "Bad Request", e.what());
        }
        close_sock(s);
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
                send_json_response(s, 500, "Error", std::string("{\"error\":\"") + st.message + "\"}");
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
        close_sock(s);
        return;
    }

    // ---- POST /v1/chat/completions (OpenAI-compatible, streaming SSE + non-streaming) ----
    if (method == "POST" && path == "/v1/chat/completions") {
        try {
            auto j = json::parse(body);
            GenerateRequest greq;
            parse_openai_messages(j.at("messages"), greq);
            if (j.contains("tools")) greq.tools_json = j.at("tools").dump();
            int64_t req_max_toks = 4096;
            if (j.contains("max_completion_tokens")) {
                req_max_toks = j.at("max_completion_tokens").as_i64(4096);
            } else if (j.contains("max_tokens")) {
                req_max_toks = j.at("max_tokens").as_i64(4096);
            }
            greq.max_tokens = static_cast<int>(req_max_toks > 0 ? req_max_toks : 4096);
            greq.sampling.temperature = static_cast<float>(j.at("temperature").as_double(0.7));
            greq.sampling.top_p = static_cast<float>(j.at("top_p").as_double(0.95));
            greq.sampling.top_k = static_cast<int>(j.at("top_k").as_i64(64));
            if (j.contains("min_p")) {
                greq.sampling.min_p = static_cast<float>(j.at("min_p").as_double(0.05));
            }
            if (j.contains("repeat_penalty")) {
                greq.sampling.repeat_penalty = static_cast<float>(j.at("repeat_penalty").as_double(1.0));
            }
            if (j.contains("seed")) {
                greq.sampling.seed = j.at("seed").as_u64(42);
            }
            if (j.contains("stop")) {
                const auto& sv = j.at("stop");
                if (sv.is_string()) {
                    const std::string st_str = sv.as_string();
                    if (!st_str.empty()) greq.stop_strings.push_back(st_str);
                } else if (sv.is_array()) {
                    for (const auto& item : sv.as_array()) {
                        if (item.is_string()) {
                            const std::string st_str = item.as_string();
                            if (!st_str.empty()) greq.stop_strings.push_back(st_str);
                        }
                    }
                }
            }
            greq.reset_kv = j.contains("reset_kv") ? j.at("reset_kv").as_bool(false) : false;
            greq.reuse_prefix_kv = j.contains("reuse_prefix_kv") ? j.at("reuse_prefix_kv").as_bool(true) : true;
            apply_spec_defaults(j, engine_.mtp().is_loaded(), greq);
            const bool stream = j.at("stream").as_bool(false);
            const std::string model_id = engine_.is_loaded() ? engine_.model_config().model_name : "sonic";

            if (stream) {
                send_sse_headers(s);
                std::string escaped_model;
                escaped_model.reserve(model_id.size() + 8);
                append_json_escaped(escaped_model, model_id);
                std::string sse_buf;
                sse_buf.reserve(512);
                GenerateResult gres;
                bool sent_finish = false;
                bool client_alive = true;
                Status gen_st = engine_.generate(greq, gres, [&](const TokenDelta& d) {
                    sse_buf.clear();
                    sse_buf.append("data: {\"choices\":[{\"delta\":{");
                    if (!d.is_eos) {
                        sse_buf.append("\"content\":");
                        append_json_escaped(sse_buf, d.text);
                        sse_buf.append("},\"finish_reason\":null,\"index\":0}],\"id\":\"chatcmpl-sonic\",\"model\":");
                    } else {
                        sent_finish = true;
                        sse_buf.append("},\"finish_reason\":\"stop\",\"index\":0}],\"id\":\"chatcmpl-sonic\",\"model\":");
                    }
                    sse_buf.append(escaped_model);
                    sse_buf.append(",\"object\":\"chat.completion.chunk\"}\n\n");
                    client_alive = send_all(s, sse_buf.data(), sse_buf.size());
                    return client_alive;
                });
                if (client_alive && !gen_st) {
                    sse_buf.clear();
                    sse_buf.append("data: {\"error\":{\"message\":");
                    append_json_escaped(sse_buf, gen_st.message);
                    sse_buf.append(",\"type\":\"engine_error\"}}\n\n");
                    send_all(s, sse_buf.data(), sse_buf.size());
                    sent_finish = true;
                }
                if (client_alive && !sent_finish) {
                    const std::string reason = gres.finish_reason.empty() ? "stop" : gres.finish_reason;
                    sse_buf.clear();
                    sse_buf.append("data: {\"choices\":[{\"delta\":{},\"finish_reason\":");
                    append_json_escaped(sse_buf, reason);
                    sse_buf.append(",\"index\":0}],\"id\":\"chatcmpl-sonic\",\"model\":");
                    sse_buf.append(escaped_model);
                    sse_buf.append(",\"object\":\"chat.completion.chunk\"}\n\n");
                    send_all(s, sse_buf.data(), sse_buf.size());
                }
                if (client_alive) {
                    send_sse_data(s, "[DONE]");
                }
            } else {
                GenerateResult gres;
                Status st = engine_.generate(greq, gres);
                if (!st) {
                    send_json_error(s, 500, "Error", st.message);
                } else {
                    json::Value msg = json::Value::object();
                    msg["role"] = "assistant";
                    msg["content"] = gres.text;
                    json::Value choice = json::Value::object();
                    choice["index"] = 0;
                    choice["message"] = std::move(msg);
                    choice["finish_reason"] = gres.finish_reason;
                    json::Value choices = json::Value::array();
                    choices.push_back(std::move(choice));
                    json::Value usage = json::Value::object();
                    usage["prompt_tokens"] = gres.prompt_tokens;
                    usage["completion_tokens"] = gres.completion_tokens;
                    usage["total_tokens"] = gres.prompt_tokens + gres.completion_tokens;
                    json::Value resp = json::Value::object();
                    resp["id"] = "chatcmpl-sonic";
                    resp["object"] = "chat.completion";
                    resp["model"] = model_id;
                    resp["choices"] = std::move(choices);
                    resp["usage"] = std::move(usage);
                    send_json_response(s, 200, "OK", resp.dump());
                }
            }
        } catch (const std::exception& e) {
            send_json_error(s, 400, "Bad Request", e.what());
        }
        close_sock(s);
        return;
    }

    // ---- POST /v1/messages (Anthropic-compatible, streaming SSE + non-streaming) ----
    if (method == "POST" && path == "/v1/messages") {
        try {
            auto j = json::parse(body);
            GenerateRequest greq;
            if (j.contains("system") && j.at("system").is_string()) {
                greq.messages.push_back({"system", j.at("system").as_string(), "", "", 0, 0});
            }
            parse_openai_messages(j.at("messages"), greq);
            if (j.contains("tools")) greq.tools_json = j.at("tools").dump();
            const int64_t req_max_toks = j.contains("max_tokens") ? j.at("max_tokens").as_i64(4096) : 4096;
            greq.max_tokens = static_cast<int>(req_max_toks > 0 ? req_max_toks : 4096);
            greq.sampling.temperature = static_cast<float>(j.at("temperature").as_double(0.7));
            greq.sampling.top_p = static_cast<float>(j.at("top_p").as_double(0.95));
            greq.sampling.top_k = static_cast<int>(j.at("top_k").as_i64(64));
            if (j.contains("stop_sequences") && j.at("stop_sequences").is_array()) {
                for (const auto& item : j.at("stop_sequences").as_array()) {
                    if (item.is_string()) {
                        const std::string st_str = item.as_string();
                        if (!st_str.empty()) greq.stop_strings.push_back(st_str);
                    }
                }
            }
            greq.reset_kv = j.contains("reset_kv") ? j.at("reset_kv").as_bool(false) : false;
            greq.reuse_prefix_kv = j.contains("reuse_prefix_kv") ? j.at("reuse_prefix_kv").as_bool(true) : true;
            apply_spec_defaults(j, engine_.mtp().is_loaded(), greq);
            const bool stream = j.at("stream").as_bool(false);
            const std::string model_id = engine_.is_loaded() ? engine_.model_config().model_name : "sonic";

            if (stream) {
                send_sse_headers(s);
                send_sse_event(s, "message_start", "{\"type\":\"message_start\",\"message\":{\"id\":\"msg_sonic\",\"type\":\"message\",\"role\":\"assistant\",\"content\":[]}}");
                send_sse_event(s, "content_block_start", "{\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}");
                std::string sse_buf;
                sse_buf.reserve(512);
                GenerateResult gres;
                engine_.generate(greq, gres, [&](const TokenDelta& d) {
                    if (d.is_eos) return true;
                    sse_buf.clear();
                    sse_buf.append("event: content_block_delta\ndata: {\"delta\":{\"text\":");
                    append_json_escaped(sse_buf, d.text);
                    sse_buf.append(",\"type\":\"text_delta\"},\"index\":0,\"type\":\"content_block_delta\"}\n\n");
                    return send_all(s, sse_buf.data(), sse_buf.size());
                });
                send_sse_event(s, "content_block_stop", "{\"type\":\"content_block_stop\",\"index\":0}");
                send_sse_event(s, "message_stop", "{\"type\":\"message_stop\"}");
            } else {
                GenerateResult gres;
                Status st = engine_.generate(greq, gres);
                if (!st) {
                    send_json_error(s, 500, "Error", st.message);
                } else {
                    json::Value blk = json::Value::object();
                    blk["type"] = "text";
                    blk["text"] = gres.text;
                    json::Value content = json::Value::array();
                    content.push_back(std::move(blk));
                    json::Value usage = json::Value::object();
                    usage["input_tokens"] = gres.prompt_tokens;
                    usage["output_tokens"] = gres.completion_tokens;
                    json::Value resp = json::Value::object();
                    resp["id"] = "msg_sonic";
                    resp["type"] = "message";
                    resp["role"] = "assistant";
                    resp["model"] = model_id;
                    resp["content"] = std::move(content);
                    resp["stop_reason"] = (gres.finish_reason == "length") ? "max_tokens" : "end_turn";
                    resp["usage"] = std::move(usage);
                    send_json_response(s, 200, "OK", resp.dump());
                }
            }
        } catch (const std::exception& e) {
            send_json_error(s, 400, "Bad Request", e.what());
        }
        close_sock(s);
        return;
    }

    send_json_response(s, 404, "Not Found", "{\"error\":\"endpoint not found\"}");
    close_sock(s);
}

} // namespace sonic
