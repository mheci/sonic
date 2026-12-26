#pragma once

#include <cstdint>

namespace sonic::ipc {

constexpr uint32_t IPC_MAGIC = 0x534F4E43u; // "SONC"
constexpr uint16_t IPC_VERSION = 1;

enum class FrameType : uint16_t {
    PING              = 1,
    PONG              = 2,
    LOAD_MODEL_REQ    = 10,
    LOAD_MODEL_RESP   = 11,
    UNLOAD_MODEL_REQ  = 12,
    GENERATE_REQ      = 20,
    TOKEN_DELTA       = 21,
    GENERATE_DONE     = 22,
    CANCEL_REQ        = 23,
    TELEMETRY_SUB     = 30,
    TELEMETRY_FRAME   = 31,
    KV_CONTROL_REQ    = 40,
    KV_CONTROL_RESP   = 41,
    BENCH_REQ         = 50,
    BENCH_PROGRESS    = 51,
    BENCH_DONE        = 52,
    ERROR_FRAME       = 255,
};

#pragma pack(push, 1)
struct FrameHeader {
    uint32_t magic;
    uint16_t version;
    uint16_t type;
    uint64_t request_id;
    uint32_t payload_len;
    uint32_t flags;
};
#pragma pack(pop)

static_assert(sizeof(FrameHeader) == 24, "FrameHeader must be 24 bytes");

} // namespace sonic::ipc
