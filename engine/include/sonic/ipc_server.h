#pragma once

#include "sonic/engine.h"
#include "sonic/ipc.h"

#include <atomic>
#include <string>
#include <thread>

namespace sonic {

// Binary length-prefixed IPC server matching `sonic/ipc.h`:
// - Windows: Named Pipe `\\.\pipe\sonic-ipc`
// - Linux:   Unix domain socket `/tmp/sonic-ipc.sock`
class IpcServer {
public:
    explicit IpcServer(SonicEngine& engine);
    ~IpcServer();

    Status start(const std::string& endpoint = "");
    void stop();
    bool is_running() const { return running_.load(); }

private:
    void accept_loop();
    void handle_frame(uint16_t type,
                      uint64_t req_id,
                      const std::string& payload,
                      const std::function<bool(ipc::FrameType, uint64_t, const std::string&)>& send_fn);

    SonicEngine& engine_;
    std::string endpoint_;
    std::atomic<bool> running_{false};
    std::thread accept_thread_;
};

} // namespace sonic
