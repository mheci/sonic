#pragma once

#include "sonic/json.h"
#include "sonic/types.h"

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace sonic {

struct SafetensorsShard {
    std::string path;
    uint64_t file_size = 0;
    uint64_t data_offset = 0;
    const uint8_t* mapped_ptr = nullptr;
#ifdef _WIN32
    void* file_handle = nullptr;
    void* map_handle = nullptr;
#else
    int fd = -1;
#endif
};

class SafetensorsModel {
public:
    SafetensorsModel() = default;
    ~SafetensorsModel();

    SafetensorsModel(const SafetensorsModel&) = delete;
    SafetensorsModel& operator=(const SafetensorsModel&) = delete;

    // Opens either a single `.safetensors` file or a directory containing
    // `config.json` and one or more `*.safetensors` shards.
    Status open(const std::string& path_or_dir);
    void close();

    bool is_open() const { return !shards_.empty(); }
    const json::Value& config() const { return config_; }
    const std::vector<TensorMeta>& tensors() const { return tensors_; }
    const std::vector<SafetensorsShard>& shards() const { return shards_; }

    const TensorMeta* find_tensor(const std::string& name) const;
    const uint8_t* tensor_data(const TensorMeta& meta) const;
    const uint8_t* tensor_data(const std::string& name) const;

private:
    Status open_shard(const std::string& path, uint32_t shard_idx);

    json::Value config_;
    std::vector<SafetensorsShard> shards_;
    std::vector<TensorMeta> tensors_;
    std::unordered_map<std::string, size_t> tensor_index_;
};

} // namespace sonic
