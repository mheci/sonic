#pragma once

#include "sonic/engine.h"

#include <atomic>
#include <cstdint>
#include <string>
#include <thread>

namespace sonic {

// Multithreaded OpenAI + Anthropic + /sonic/v1 HTTP/SSE server (default 127.0.0.1:11435)
class HttpServer {
public:
    explicit HttpServer(SonicEngine& engine);
    ~HttpServer();

    Status start(const std::string& host = "127.0.0.1", uint16_t port = 11435);
    void stop();
    bool is_running() const { return running_.load(); }

private:
    void listen_loop();
    void handle_client(intptr_t sock_fd);

    SonicEngine& engine_;
    std::string host_;
    uint16_t port_ = 11435;
    intptr_t listen_sock_ = -1;
    std::atomic<bool> running_{false};
    std::thread listen_thread_;
};

} // namespace sonic
