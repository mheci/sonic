#include "sonic/ipc_server.h"
#include "sonic/json.h"

#include <cstring>
#include <vector>

#ifdef _WIN32
#include <windows.h>
#else
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>
#endif

namespace sonic {

namespace {

json::Value telemetry_to_json(const TelemetrySnapshot& t) {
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

} // namespace

IpcServer::IpcServer(SonicEngine& engine) : engine_(engine) {}

IpcServer::~IpcServer() {
    stop();
}

Status IpcServer::start(const std::string& endpoint) {
    stop();
    if (endpoint.empty()) {
#ifdef _WIN32
        endpoint_ = R"(\\.\pipe\sonic-ipc)";
#else
        endpoint_ = "/tmp/sonic-ipc.sock";
#endif
    } else {
        endpoint_ = endpoint;
    }
    running_.store(true);
    accept_thread_ = std::thread(&IpcServer::accept_loop, this);
    return Status::Ok();
}

void IpcServer::stop() {
    if (!running_.exchange(false)) return;
#ifdef _WIN32
    // Unblock ConnectNamedPipe with a dummy client open
    HANDLE h = CreateFileA(endpoint_.c_str(), GENERIC_READ | GENERIC_WRITE, 0, nullptr, OPEN_EXISTING, 0, nullptr);
    if (h != INVALID_HANDLE_VALUE) CloseHandle(h);
#endif
    if (accept_thread_.joinable()) accept_thread_.join();
}

void IpcServer::handle_frame(
    uint16_t type,
    uint64_t req_id,
    const std::string& payload,
    const std::function<bool(ipc::FrameType, uint64_t, const std::string&)>& send_fn) {

    const auto ft = static_cast<ipc::FrameType>(type);
    switch (ft) {
        case ipc::FrameType::PING:
            send_fn(ipc::FrameType::PONG, req_id, "{}");
            break;

        case ipc::FrameType::TELEMETRY_SUB:
            send_fn(ipc::FrameType::TELEMETRY_FRAME, req_id,
                    telemetry_to_json(engine_.telemetry()).dump());
            break;

        case ipc::FrameType::LOAD_MODEL_REQ: {
            try {
                auto j = json::parse(payload);
                LoadOptions opts;
                opts.model_path = j.at("model_path").as_string();
                opts.mmproj_path = j.at("mmproj_path").as_string();
                opts.mtp_path = j.at("mtp_path").as_string();
                opts.max_context = static_cast<int>(j.at("max_context").as_i64(4096));
                opts.tier_mode = static_cast<MemoryTierMode>(j.at("tier_mode").as_u64(0));
                opts.kv_dtype = static_cast<KVCacheDType>(j.at("kv_dtype").as_u64(0));
                Status st = engine_.load(opts);
                json::Value resp = json::Value::object();
                resp["ok"] = st.ok;
                resp["message"] = st.message;
                send_fn(ipc::FrameType::LOAD_MODEL_RESP, req_id, resp.dump());
            } catch (const std::exception& e) {
                send_fn(ipc::FrameType::ERROR_FRAME, req_id, std::string("{\"error\":\"") + e.what() + "\"}");
            }
            break;
        }

        case ipc::FrameType::UNLOAD_MODEL_REQ:
            engine_.unload();
            send_fn(ipc::FrameType::LOAD_MODEL_RESP, req_id, "{\"ok\":true}");
            break;

        case ipc::FrameType::CANCEL_REQ:
            engine_.cancel();
            break;

        case ipc::FrameType::GENERATE_REQ: {
            try {
                auto j = json::parse(payload);
                GenerateRequest greq;
                greq.prompt = j.at("prompt").as_string();
                greq.max_tokens = static_cast<int>(j.at("max_tokens").as_i64(256));
                greq.sampling.temperature = static_cast<float>(j.at("temperature").as_double(0.7));
                greq.sampling.top_k = static_cast<int>(j.at("top_k").as_i64(64));
                greq.sampling.top_p = static_cast<float>(j.at("top_p").as_double(0.95));
                greq.use_mtp = j.at("use_mtp").as_bool(false);

                GenerateResult gres;
                Status st = engine_.generate(greq, gres, [&](const TokenDelta& d) {
                    json::Value dj = json::Value::object();
                    dj["token_id"] = d.token_id;
                    dj["text"] = d.text;
                    dj["is_eos"] = d.is_eos;
                    return send_fn(ipc::FrameType::TOKEN_DELTA, req_id, dj.dump());
                });
                if (!st) {
                    send_fn(ipc::FrameType::ERROR_FRAME, req_id, std::string("{\"error\":\"") + st.message + "\"}");
                } else {
                    json::Value done = json::Value::object();
                    done["text"] = gres.text;
                    done["prompt_tokens"] = gres.prompt_tokens;
                    done["completion_tokens"] = gres.completion_tokens;
                    done["prefill_tok_per_sec"] = gres.prefill_tok_per_sec;
                    done["decode_tok_per_sec"] = gres.decode_tok_per_sec;
                    done["finish_reason"] = gres.finish_reason;
                    send_fn(ipc::FrameType::GENERATE_DONE, req_id, done.dump());
                }
            } catch (const std::exception& e) {
                send_fn(ipc::FrameType::ERROR_FRAME, req_id, std::string("{\"error\":\"") + e.what() + "\"}");
            }
            break;
        }

        case ipc::FrameType::KV_CONTROL_REQ: {
            try {
                auto j = json::parse(payload);
                std::string op = j.at("op").as_string();
                std::string path = j.at("path").as_string();
                Status st = Status::Ok();
                if (op == "save") st = engine_.save_kv_prefix(path);
                else if (op == "load") st = engine_.load_kv_prefix(path);
                else if (op == "clear") engine_.kv_cache().clear();
                json::Value r = json::Value::object();
                r["ok"] = st.ok;
                r["message"] = st.message;
                send_fn(ipc::FrameType::KV_CONTROL_RESP, req_id, r.dump());
            } catch (const std::exception& e) {
                send_fn(ipc::FrameType::ERROR_FRAME, req_id, std::string("{\"error\":\"") + e.what() + "\"}");
            }
            break;
        }

        case ipc::FrameType::BENCH_REQ: {
            double pp = 0.0, tg = 0.0, acc = 0.0;
            Status st = engine_.benchmark_tokens(128, 64, false, 4, pp, tg, acc);
            json::Value r = json::Value::object();
            r["ok"] = st.ok;
            r["pp_tps"] = pp;
            r["tg_tps"] = tg;
            send_fn(ipc::FrameType::BENCH_DONE, req_id, r.dump());
            break;
        }

        default:
            send_fn(ipc::FrameType::ERROR_FRAME, req_id, "{\"error\":\"unknown frame type\"}");
            break;
    }
}

void IpcServer::accept_loop() {
#ifdef _WIN32
    while (running_.load()) {
        HANDLE pipe = CreateNamedPipeA(
            endpoint_.c_str(),
            PIPE_ACCESS_DUPLEX,
            PIPE_TYPE_BYTE | PIPE_READMODE_BYTE | PIPE_WAIT,
            PIPE_UNLIMITED_INSTANCES,
            65536, 65536, 0, nullptr);
        if (pipe == INVALID_HANDLE_VALUE) {
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
            continue;
        }

        BOOL connected = ConnectNamedPipe(pipe, nullptr) ? TRUE : (GetLastError() == ERROR_PIPE_CONNECTED);
        if (!connected || !running_.load()) {
            CloseHandle(pipe);
            continue;
        }

        std::thread([this, pipe]() {
            auto read_all = [&](void* buf, size_t n) -> bool {
                size_t got = 0;
                while (got < n) {
                    DWORD r = 0;
                    if (!ReadFile(pipe, static_cast<uint8_t*>(buf) + got,
                                  static_cast<DWORD>(n - got), &r, nullptr) || r == 0) {
                        return false;
                    }
                    got += r;
                }
                return true;
            };
            auto send_fn = [&](ipc::FrameType type, uint64_t req_id, const std::string& payload) -> bool {
                ipc::FrameHeader hdr{};
                hdr.magic = ipc::IPC_MAGIC;
                hdr.version = ipc::IPC_VERSION;
                hdr.type = static_cast<uint16_t>(type);
                hdr.request_id = req_id;
                hdr.payload_len = static_cast<uint32_t>(payload.size());
                hdr.flags = 0;
                DWORD w = 0;
                if (!WriteFile(pipe, &hdr, sizeof(hdr), &w, nullptr) || w != sizeof(hdr)) return false;
                if (!payload.empty()) {
                    if (!WriteFile(pipe, payload.data(), static_cast<DWORD>(payload.size()), &w, nullptr) ||
                        w != payload.size()) return false;
                }
                return true;
            };

            while (running_.load()) {
                ipc::FrameHeader hdr{};
                if (!read_all(&hdr, sizeof(hdr))) break;
                if (hdr.magic != ipc::IPC_MAGIC || hdr.payload_len > 64u * 1024u * 1024u) break;
                std::string payload(hdr.payload_len, '\0');
                if (hdr.payload_len > 0 && !read_all(payload.data(), hdr.payload_len)) break;
                handle_frame(hdr.type, hdr.request_id, payload, send_fn);
            }
            DisconnectNamedPipe(pipe);
            CloseHandle(pipe);
        }).detach();
    }
#else
    ::unlink(endpoint_.c_str());
    int srv = ::socket(AF_UNIX, SOCK_STREAM, 0);
    if (srv < 0) return;
    sockaddr_un addr{};
    addr.sun_family = AF_UNIX;
    std::strncpy(addr.sun_path, endpoint_.c_str(), sizeof(addr.sun_path) - 1);
    if (::bind(srv, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0 || ::listen(srv, 16) != 0) {
        ::close(srv);
        return;
    }
    while (running_.load()) {
        int cli = ::accept(srv, nullptr, nullptr);
        if (cli < 0) continue;
        std::thread([this, cli]() {
            auto read_all = [&](void* buf, size_t n) -> bool {
                size_t got = 0;
                while (got < n) {
                    ssize_t r = ::read(cli, static_cast<uint8_t*>(buf) + got, n - got);
                    if (r <= 0) return false;
                    got += static_cast<size_t>(r);
                }
                return true;
            };
            auto send_fn = [&](ipc::FrameType type, uint64_t req_id, const std::string& payload) -> bool {
                ipc::FrameHeader hdr{ipc::IPC_MAGIC, ipc::IPC_VERSION, static_cast<uint16_t>(type),
                                     req_id, static_cast<uint32_t>(payload.size()), 0};
                if (::write(cli, &hdr, sizeof(hdr)) != static_cast<ssize_t>(sizeof(hdr))) return false;
                if (!payload.empty() && ::write(cli, payload.data(), payload.size()) != static_cast<ssize_t>(payload.size())) return false;
                return true;
            };
            while (running_.load()) {
                ipc::FrameHeader hdr{};
                if (!read_all(&hdr, sizeof(hdr)) || hdr.magic != ipc::IPC_MAGIC) break;
                std::string payload(hdr.payload_len, '\0');
                if (hdr.payload_len > 0 && !read_all(payload.data(), hdr.payload_len)) break;
                handle_frame(hdr.type, hdr.request_id, payload, send_fn);
            }
            ::close(cli);
        }).detach();
    }
    ::close(srv);
#endif
}

} // namespace sonic
