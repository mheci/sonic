#pragma once

#include "sonic/types.h"

#include <cstdint>
#include <string>
#include <unordered_map>
#include <variant>
#include <vector>

namespace sonic {

enum class GGUFValueType : uint32_t {
    UINT8   = 0,
    INT8    = 1,
    UINT16  = 2,
    INT16   = 3,
    UINT32  = 4,
    INT32   = 5,
    FLOAT32 = 6,
    BOOL    = 7,
    STRING  = 8,
    ARRAY   = 9,
    UINT64  = 10,
    INT64   = 11,
    FLOAT64 = 12,
};

struct GGUFValue {
    GGUFValueType type = GGUFValueType::UINT32;
    GGUFValueType array_elem_type = GGUFValueType::UINT32;

    uint64_t u64 = 0;
    int64_t  i64 = 0;
    double   f64 = 0.0;
    bool     b   = false;
    std::string str;

    std::vector<uint32_t>    arr_u32;
    std::vector<int32_t>     arr_i32;
    std::vector<float>       arr_f32;
    std::vector<bool>        arr_bool;
    std::vector<std::string> arr_str;

    uint32_t as_u32(uint32_t def = 0) const;
    int32_t  as_i32(int32_t def = 0) const;
    uint64_t as_u64(uint64_t def = 0) const;
    float    as_f32(float def = 0.0f) const;
    bool     as_bool(bool def = false) const;
    const std::string& as_str() const { return str; }
};

class GGUFFile {
public:
    GGUFFile() = default;
    ~GGUFFile();

    GGUFFile(const GGUFFile&) = delete;
    GGUFFile& operator=(const GGUFFile&) = delete;
    GGUFFile(GGUFFile&& other) noexcept;
    GGUFFile& operator=(GGUFFile&& other) noexcept;

    Status open(const std::string& path);
    void close();

    bool is_open() const { return mapped_ptr_ != nullptr; }
    const std::string& path() const { return path_; }
    uint32_t version() const { return version_; }
    uint64_t file_size() const { return file_size_; }
    uint64_t data_offset() const { return data_offset_; }
    uint64_t alignment() const { return alignment_; }

    const uint8_t* mapped_base() const { return mapped_ptr_; }

    const GGUFValue* find_kv(const std::string& key) const;
    bool has_kv(const std::string& key) const { return find_kv(key) != nullptr; }

    std::string get_str(const std::string& key, const std::string& def = "") const;
    uint32_t    get_u32(const std::string& key, uint32_t def = 0) const;
    int32_t     get_i32(const std::string& key, int32_t def = 0) const;
    float       get_f32(const std::string& key, float def = 0.0f) const;
    bool        get_bool(const std::string& key, bool def = false) const;

    const std::unordered_map<std::string, GGUFValue>& kv_map() const { return kv_; }
    const std::vector<TensorMeta>& tensors() const { return tensors_; }
    const TensorMeta* find_tensor(const std::string& name) const;
    const uint8_t* tensor_data(const TensorMeta& meta) const;
    const uint8_t* tensor_data(const std::string& name) const;

private:
    std::string path_;
    uint32_t version_ = 0;
    uint64_t file_size_ = 0;
    uint64_t data_offset_ = 0;
    uint64_t alignment_ = 32;

    const uint8_t* mapped_ptr_ = nullptr;
#ifdef _WIN32
    void* file_handle_ = nullptr;
    void* map_handle_ = nullptr;
#else
    int fd_ = -1;
#endif

    std::unordered_map<std::string, GGUFValue> kv_;
    std::vector<TensorMeta> tensors_;
    std::unordered_map<std::string, size_t> tensor_index_;
};

} // namespace sonic
