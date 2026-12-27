#include "sonic/safetensors.h"

#include <algorithm>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>

#ifdef _WIN32
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace sonic {

namespace {

DType parse_st_dtype(const std::string& s) {
    if (s == "F32")   return DType::F32;
    if (s == "F16")   return DType::F16;
    if (s == "BF16")  return DType::BF16;
    if (s == "F8_E4M3") return DType::FP8_E4M3;
    if (s == "I32")   return DType::I32;
    return DType::UNKNOWN;
}

void unmap_shard(SafetensorsShard& sh) {
#ifdef _WIN32
    if (sh.mapped_ptr) { UnmapViewOfFile(sh.mapped_ptr); sh.mapped_ptr = nullptr; }
    if (sh.map_handle) { CloseHandle(static_cast<HANDLE>(sh.map_handle)); sh.map_handle = nullptr; }
    if (sh.file_handle) { CloseHandle(static_cast<HANDLE>(sh.file_handle)); sh.file_handle = nullptr; }
#else
    if (sh.mapped_ptr) {
        munmap(const_cast<uint8_t*>(sh.mapped_ptr), static_cast<size_t>(sh.file_size));
        sh.mapped_ptr = nullptr;
    }
    if (sh.fd >= 0) { ::close(sh.fd); sh.fd = -1; }
#endif
}

} // namespace

SafetensorsModel::~SafetensorsModel() {
    close();
}

void SafetensorsModel::close() {
    for (auto& sh : shards_) {
        unmap_shard(sh);
    }
    shards_.clear();
    tensors_.clear();
    tensor_index_.clear();
    config_ = json::Value();
}

Status SafetensorsModel::open_shard(const std::string& path, uint32_t shard_idx) {
    SafetensorsShard sh;
    sh.path = path;

#ifdef _WIN32
    HANDLE fh = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                            OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL | FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
    if (fh == INVALID_HANDLE_VALUE) {
        return Status::Error(1, "Failed to open safetensors shard: " + path);
    }
    LARGE_INTEGER li{};
    if (!GetFileSizeEx(fh, &li) || li.QuadPart < 10) {
        CloseHandle(fh);
        return Status::Error(2, "Invalid safetensors file size: " + path);
    }
    sh.file_size = static_cast<uint64_t>(li.QuadPart);
    HANDLE mh = CreateFileMappingA(fh, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (!mh) { CloseHandle(fh); return Status::Error(3, "CreateFileMapping failed: " + path); }
    void* view = MapViewOfFile(mh, FILE_MAP_READ, 0, 0, 0);
    if (!view) { CloseHandle(mh); CloseHandle(fh); return Status::Error(4, "MapViewOfFile failed: " + path); }
    sh.file_handle = fh;
    sh.map_handle = mh;
    sh.mapped_ptr = static_cast<const uint8_t*>(view);
#else
    sh.fd = ::open(path.c_str(), O_RDONLY);
    if (sh.fd < 0) return Status::Error(1, "Failed to open safetensors shard: " + path);
    struct stat st{};
    if (fstat(sh.fd, &st) != 0 || st.st_size < 10) {
        unmap_shard(sh);
        return Status::Error(2, "Invalid safetensors file size: " + path);
    }
    sh.file_size = static_cast<uint64_t>(st.st_size);
    void* view = mmap(nullptr, static_cast<size_t>(sh.file_size), PROT_READ, MAP_PRIVATE, sh.fd, 0);
    if (view == MAP_FAILED) {
        unmap_shard(sh);
        return Status::Error(4, "mmap failed: " + path);
    }
#ifdef MADV_SEQUENTIAL
    (void)madvise(view, static_cast<size_t>(sh.file_size), MADV_SEQUENTIAL);
#endif
    sh.mapped_ptr = static_cast<const uint8_t*>(view);
#endif

    uint64_t header_len = 0;
    std::memcpy(&header_len, sh.mapped_ptr, sizeof(uint64_t));
    if (header_len == 0 || 8 + header_len > sh.file_size) {
        unmap_shard(sh);
        return Status::Error(5, "Invalid safetensors header length in: " + path);
    }
    sh.data_offset = 8 + header_len;

    std::string_view hdr_json(reinterpret_cast<const char*>(sh.mapped_ptr + 8),
                              static_cast<size_t>(header_len));
    json::Value hdr;
    try {
        hdr = json::parse(hdr_json);
    } catch (const std::exception& e) {
        unmap_shard(sh);
        return Status::Error(6, std::string("Safetensors JSON parse error: ") + e.what());
    }
    if (!hdr.is_object()) {
        unmap_shard(sh);
        return Status::Error(7, "Safetensors header is not a JSON object");
    }

    const auto& hdr_obj = hdr.as_object();
    tensors_.reserve(tensors_.size() + hdr_obj.size());
    tensor_index_.reserve(tensor_index_.size() + hdr_obj.size());

    for (const auto& [name, entry] : hdr_obj) {
        if (name == "__metadata__" || !entry.is_object()) continue;
        TensorMeta tm;
        tm.name = name;
        tm.dtype = parse_st_dtype(entry.at("dtype").as_string());
        tm.shard_index = shard_idx;

        const auto& shape = entry.at("shape").as_array();
        tm.ndims = static_cast<uint32_t>(std::min<size_t>(shape.size(), 4));
        // Convert PyTorch row-major shape [d0, d1, ...] to GGML innermost-first dims[0]=last
        for (uint32_t i = 0; i < tm.ndims; ++i) {
            tm.dims[i] = shape[tm.ndims - 1 - i].as_u64(1);
        }
        const auto& offs = entry.at("data_offsets").as_array();
        if (offs.size() != 2) {
            unmap_shard(sh);
            return Status::Error(8, "Invalid data_offsets for tensor: " + name);
        }
        const uint64_t start = offs[0].as_u64();
        const uint64_t end = offs[1].as_u64();
        if (end < start || sh.data_offset + end > sh.file_size) {
            unmap_shard(sh);
            return Status::Error(9, "Tensor data out of bounds: " + name);
        }
        tm.file_offset = sh.data_offset + start;
        tm.nbytes = end - start;

        tensor_index_[tm.name] = tensors_.size();
        tensors_.push_back(std::move(tm));
    }

    shards_.push_back(sh);
    return Status::Ok();
}

Status SafetensorsModel::open(const std::string& path_or_dir) {
    close();
    namespace fs = std::filesystem;

    std::error_code ec;
    fs::path p(path_or_dir);
    if (!fs::exists(p, ec)) {
        return Status::Error(1, "Path does not exist: " + path_or_dir);
    }

    std::vector<std::string> shard_paths;
    fs::path dir = fs::is_directory(p, ec) ? p : p.parent_path();

    // Load config.json if present alongside the file/directory
    fs::path cfg_path = dir / "config.json";
    if (fs::exists(cfg_path, ec)) {
        std::ifstream ifs(cfg_path, std::ios::binary);
        if (ifs) {
            std::ostringstream ss;
            ss << ifs.rdbuf();
            try {
                config_ = json::parse(ss.str());
            } catch (const std::exception& e) {
                return Status::Error(2, std::string("config.json parse error: ") + e.what());
            }
        }
    }

    if (fs::is_directory(p, ec)) {
        for (const auto& entry : fs::directory_iterator(p, ec)) {
            if (entry.is_regular_file() && entry.path().extension() == ".safetensors") {
                shard_paths.push_back(entry.path().string());
            }
        }
        std::sort(shard_paths.begin(), shard_paths.end());
    } else {
        shard_paths.push_back(p.string());
    }

    if (shard_paths.empty()) {
        return Status::Error(3, "No .safetensors files found at: " + path_or_dir);
    }

    for (uint32_t i = 0; i < static_cast<uint32_t>(shard_paths.size()); ++i) {
        Status st = open_shard(shard_paths[i], i);
        if (!st) {
            close();
            return st;
        }
    }
    return Status::Ok();
}

const TensorMeta* SafetensorsModel::find_tensor(const std::string& name) const {
    auto it = tensor_index_.find(name);
    return it == tensor_index_.end() ? nullptr : &tensors_[it->second];
}

const uint8_t* SafetensorsModel::tensor_data(const TensorMeta& meta) const {
    if (meta.shard_index >= shards_.size()) return nullptr;
    const auto& sh = shards_[meta.shard_index];
    if (!sh.mapped_ptr || meta.file_offset + meta.nbytes > sh.file_size) return nullptr;
    return sh.mapped_ptr + meta.file_offset;
}

const uint8_t* SafetensorsModel::tensor_data(const std::string& name) const {
    const auto* tm = find_tensor(name);
    return tm ? tensor_data(*tm) : nullptr;
}

} // namespace sonic
