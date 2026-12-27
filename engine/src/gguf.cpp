#include "sonic/gguf.h"

#include <cstring>
#include <utility>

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

constexpr uint32_t GGUF_MAGIC = 0x46554747u; // "GGUF"

class ByteCursor {
public:
    ByteCursor(const uint8_t* base, uint64_t size) : base_(base), size_(size), pos_(0) {}

    template <typename T>
    bool read(T& out) {
        if (pos_ + sizeof(T) > size_) return false;
        std::memcpy(&out, base_ + pos_, sizeof(T));
        pos_ += sizeof(T);
        return true;
    }

    template <typename T>
    bool read_array(T* dst, uint64_t count) {
        if (count == 0) return true;
        if (count > (size_ - pos_) / sizeof(T)) return false;
        const size_t nbytes = static_cast<size_t>(count * sizeof(T));
        std::memcpy(dst, base_ + pos_, nbytes);
        pos_ += nbytes;
        return true;
    }

    bool read_string(std::string& out) {
        uint64_t len = 0;
        if (!read(len)) return false;
        if (pos_ + len > size_) return false;
        out.assign(reinterpret_cast<const char*>(base_ + pos_), static_cast<size_t>(len));
        pos_ += len;
        return true;
    }

    bool skip(uint64_t n) {
        if (pos_ + n > size_) return false;
        pos_ += n;
        return true;
    }

    uint64_t pos() const { return pos_; }

private:
    const uint8_t* base_;
    uint64_t size_;
    uint64_t pos_;
};

bool read_scalar_value(ByteCursor& cur, GGUFValueType vt, GGUFValue& out) {
    out.type = vt;
    switch (vt) {
        case GGUFValueType::UINT8: {
            uint8_t v = 0;
            if (!cur.read(v)) return false;
            out.u64 = v; out.i64 = v; out.f64 = v;
            return true;
        }
        case GGUFValueType::INT8: {
            int8_t v = 0;
            if (!cur.read(v)) return false;
            out.i64 = v; out.u64 = static_cast<uint64_t>(v); out.f64 = v;
            return true;
        }
        case GGUFValueType::UINT16: {
            uint16_t v = 0;
            if (!cur.read(v)) return false;
            out.u64 = v; out.i64 = v; out.f64 = v;
            return true;
        }
        case GGUFValueType::INT16: {
            int16_t v = 0;
            if (!cur.read(v)) return false;
            out.i64 = v; out.u64 = static_cast<uint64_t>(v); out.f64 = v;
            return true;
        }
        case GGUFValueType::UINT32: {
            uint32_t v = 0;
            if (!cur.read(v)) return false;
            out.u64 = v; out.i64 = v; out.f64 = v;
            return true;
        }
        case GGUFValueType::INT32: {
            int32_t v = 0;
            if (!cur.read(v)) return false;
            out.i64 = v; out.u64 = static_cast<uint64_t>(v); out.f64 = v;
            return true;
        }
        case GGUFValueType::FLOAT32: {
            float v = 0.0f;
            if (!cur.read(v)) return false;
            out.f64 = v; out.i64 = static_cast<int64_t>(v); out.u64 = static_cast<uint64_t>(v);
            return true;
        }
        case GGUFValueType::BOOL: {
            uint8_t v = 0;
            if (!cur.read(v)) return false;
            out.b = (v != 0); out.u64 = out.b ? 1 : 0; out.i64 = out.b ? 1 : 0;
            return true;
        }
        case GGUFValueType::STRING:
            return cur.read_string(out.str);
        case GGUFValueType::UINT64: {
            uint64_t v = 0;
            if (!cur.read(v)) return false;
            out.u64 = v; out.i64 = static_cast<int64_t>(v); out.f64 = static_cast<double>(v);
            return true;
        }
        case GGUFValueType::INT64: {
            int64_t v = 0;
            if (!cur.read(v)) return false;
            out.i64 = v; out.u64 = static_cast<uint64_t>(v); out.f64 = static_cast<double>(v);
            return true;
        }
        case GGUFValueType::FLOAT64: {
            double v = 0.0;
            if (!cur.read(v)) return false;
            out.f64 = v; out.i64 = static_cast<int64_t>(v); out.u64 = static_cast<uint64_t>(v);
            return true;
        }
        default:
            return false;
    }
}

bool read_gguf_value(ByteCursor& cur, GGUFValueType vt, GGUFValue& out) {
    if (vt != GGUFValueType::ARRAY) {
        return read_scalar_value(cur, vt, out);
    }
    out.type = GGUFValueType::ARRAY;
    uint32_t raw_elem = 0;
    uint64_t count = 0;
    if (!cur.read(raw_elem) || !cur.read(count)) return false;
    const auto et = static_cast<GGUFValueType>(raw_elem);
    out.array_elem_type = et;

    switch (et) {
        case GGUFValueType::UINT32:
            out.arr_u32.resize(static_cast<size_t>(count));
            return cur.read_array(out.arr_u32.data(), count);
        case GGUFValueType::INT32:
            out.arr_i32.resize(static_cast<size_t>(count));
            return cur.read_array(out.arr_i32.data(), count);
        case GGUFValueType::FLOAT32:
            out.arr_f32.resize(static_cast<size_t>(count));
            return cur.read_array(out.arr_f32.data(), count);
        case GGUFValueType::BOOL:
            out.arr_bool.resize(static_cast<size_t>(count));
            for (uint64_t i = 0; i < count; ++i) {
                uint8_t v = 0;
                if (!cur.read(v)) return false;
                out.arr_bool[static_cast<size_t>(i)] = (v != 0);
            }
            return true;
        case GGUFValueType::STRING:
            out.arr_str.reserve(static_cast<size_t>(count));
            for (uint64_t i = 0; i < count; ++i) {
                out.arr_str.emplace_back();
                if (!cur.read_string(out.arr_str.back())) return false;
            }
            return true;
        default: {
            // Generic fallback for rare integer/float array types
            for (uint64_t i = 0; i < count; ++i) {
                GGUFValue tmp;
                if (!read_gguf_value(cur, et, tmp)) return false;
                out.arr_u32.push_back(static_cast<uint32_t>(tmp.u64));
            }
            return true;
        }
    }
}

uint64_t align_up(uint64_t v, uint64_t a) {
    return (v + a - 1) & ~(a - 1);
}

} // namespace

uint32_t GGUFValue::as_u32(uint32_t def) const {
    if (type == GGUFValueType::STRING || type == GGUFValueType::ARRAY) return def;
    return static_cast<uint32_t>(u64);
}

int32_t GGUFValue::as_i32(int32_t def) const {
    if (type == GGUFValueType::STRING || type == GGUFValueType::ARRAY) return def;
    return static_cast<int32_t>(i64);
}

uint64_t GGUFValue::as_u64(uint64_t def) const {
    if (type == GGUFValueType::STRING || type == GGUFValueType::ARRAY) return def;
    return u64;
}

float GGUFValue::as_f32(float def) const {
    if (type == GGUFValueType::STRING || type == GGUFValueType::ARRAY) return def;
    return static_cast<float>(f64);
}

bool GGUFValue::as_bool(bool def) const {
    if (type == GGUFValueType::BOOL) return b;
    if (type == GGUFValueType::STRING || type == GGUFValueType::ARRAY) return def;
    return u64 != 0;
}

GGUFFile::~GGUFFile() {
    close();
}

GGUFFile::GGUFFile(GGUFFile&& other) noexcept
    : path_(std::move(other.path_)),
      version_(std::exchange(other.version_, 0)),
      file_size_(std::exchange(other.file_size_, 0)),
      data_offset_(std::exchange(other.data_offset_, 0)),
      alignment_(std::exchange(other.alignment_, 32)),
      mapped_ptr_(std::exchange(other.mapped_ptr_, nullptr)),
#ifdef _WIN32
      file_handle_(std::exchange(other.file_handle_, nullptr)),
      map_handle_(std::exchange(other.map_handle_, nullptr)),
#else
      fd_(std::exchange(other.fd_, -1)),
#endif
      kv_(std::move(other.kv_)),
      tensors_(std::move(other.tensors_)),
      tensor_index_(std::move(other.tensor_index_)) {}

GGUFFile& GGUFFile::operator=(GGUFFile&& other) noexcept {
    if (this != &other) {
        close();
        path_ = std::move(other.path_);
        version_ = std::exchange(other.version_, 0);
        file_size_ = std::exchange(other.file_size_, 0);
        data_offset_ = std::exchange(other.data_offset_, 0);
        alignment_ = std::exchange(other.alignment_, 32);
        mapped_ptr_ = std::exchange(other.mapped_ptr_, nullptr);
#ifdef _WIN32
        file_handle_ = std::exchange(other.file_handle_, nullptr);
        map_handle_ = std::exchange(other.map_handle_, nullptr);
#else
        fd_ = std::exchange(other.fd_, -1);
#endif
        kv_ = std::move(other.kv_);
        tensors_ = std::move(other.tensors_);
        tensor_index_ = std::move(other.tensor_index_);
    }
    return *this;
}

void GGUFFile::close() {
#ifdef _WIN32
    if (mapped_ptr_) {
        UnmapViewOfFile(mapped_ptr_);
        mapped_ptr_ = nullptr;
    }
    if (map_handle_) {
        CloseHandle(static_cast<HANDLE>(map_handle_));
        map_handle_ = nullptr;
    }
    if (file_handle_) {
        CloseHandle(static_cast<HANDLE>(file_handle_));
        file_handle_ = nullptr;
    }
#else
    if (mapped_ptr_) {
        munmap(const_cast<uint8_t*>(mapped_ptr_), static_cast<size_t>(file_size_));
        mapped_ptr_ = nullptr;
    }
    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
    }
#endif
    kv_.clear();
    tensors_.clear();
    tensor_index_.clear();
    file_size_ = 0;
    data_offset_ = 0;
    version_ = 0;
}

Status GGUFFile::open(const std::string& path) {
    close();
    path_ = path;

#ifdef _WIN32
    HANDLE fh = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                            OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL | FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
    if (fh == INVALID_HANDLE_VALUE) {
        return Status::Error(1, "Failed to open GGUF file: " + path);
    }
    LARGE_INTEGER li{};
    if (!GetFileSizeEx(fh, &li) || li.QuadPart < 24) {
        CloseHandle(fh);
        return Status::Error(2, "Invalid GGUF file size: " + path);
    }
    file_size_ = static_cast<uint64_t>(li.QuadPart);
    HANDLE mh = CreateFileMappingA(fh, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (!mh) {
        CloseHandle(fh);
        return Status::Error(3, "CreateFileMapping failed for: " + path);
    }
    void* view = MapViewOfFile(mh, FILE_MAP_READ, 0, 0, 0);
    if (!view) {
        CloseHandle(mh);
        CloseHandle(fh);
        return Status::Error(4, "MapViewOfFile failed for: " + path);
    }
    file_handle_ = fh;
    map_handle_ = mh;
    mapped_ptr_ = static_cast<const uint8_t*>(view);
#else
    fd_ = ::open(path.c_str(), O_RDONLY);
    if (fd_ < 0) {
        return Status::Error(1, "Failed to open GGUF file: " + path);
    }
    struct stat st{};
    if (fstat(fd_, &st) != 0 || st.st_size < 24) {
        close();
        return Status::Error(2, "Invalid GGUF file size: " + path);
    }
    file_size_ = static_cast<uint64_t>(st.st_size);
    void* view = mmap(nullptr, static_cast<size_t>(file_size_), PROT_READ, MAP_PRIVATE, fd_, 0);
    if (view == MAP_FAILED) {
        close();
        return Status::Error(4, "mmap failed for: " + path);
    }
    mapped_ptr_ = static_cast<const uint8_t*>(view);
#endif

    ByteCursor cur(mapped_ptr_, file_size_);
    uint32_t magic = 0;
    uint64_t n_tensors = 0;
    uint64_t n_kv = 0;
    if (!cur.read(magic) || magic != GGUF_MAGIC) {
        close();
        return Status::Error(5, "Invalid GGUF magic in: " + path);
    }
    if (!cur.read(version_) || (version_ != 2 && version_ != 3)) {
        close();
        return Status::Error(6, "Unsupported GGUF version in: " + path);
    }
    if (!cur.read(n_tensors) || !cur.read(n_kv)) {
        close();
        return Status::Error(7, "Truncated GGUF header in: " + path);
    }

    kv_.reserve(static_cast<size_t>(n_kv));
    for (uint64_t i = 0; i < n_kv; ++i) {
        std::string key;
        uint32_t raw_vt = 0;
        if (!cur.read_string(key) || !cur.read(raw_vt)) {
            close();
            return Status::Error(8, "Corrupt GGUF KV entry in: " + path);
        }
        GGUFValue val;
        if (!read_gguf_value(cur, static_cast<GGUFValueType>(raw_vt), val)) {
            close();
            return Status::Error(9, "Failed to parse GGUF KV value for key: " + key);
        }
        kv_.emplace(std::move(key), std::move(val));
    }

    alignment_ = get_u32("general.alignment", 32);
    if (alignment_ == 0 || (alignment_ & (alignment_ - 1)) != 0) {
        alignment_ = 32;
    }

    tensors_.reserve(static_cast<size_t>(n_tensors));
    tensor_index_.reserve(static_cast<size_t>(n_tensors));

    for (uint64_t i = 0; i < n_tensors; ++i) {
        TensorMeta tm;
        if (!cur.read_string(tm.name) || !cur.read(tm.ndims) || tm.ndims > 4) {
            close();
            return Status::Error(10, "Corrupt GGUF tensor header in: " + path);
        }
        for (uint32_t d = 0; d < tm.ndims; ++d) {
            if (!cur.read(tm.dims[d])) {
                close();
                return Status::Error(11, "Corrupt GGUF tensor dims in: " + path);
            }
        }
        uint32_t raw_dt = 0;
        uint64_t rel_off = 0;
        if (!cur.read(raw_dt) || !cur.read(rel_off)) {
            close();
            return Status::Error(12, "Corrupt GGUF tensor dtype/offset in: " + path);
        }
        tm.dtype = static_cast<DType>(raw_dt);
        tm.file_offset = rel_off; // Converted to absolute after data_offset_ is computed
        tm.nbytes = tensor_nbytes(tm.dtype, tm.nelements());

        tensor_index_.emplace(tm.name, tensors_.size());
        tensors_.push_back(std::move(tm));
    }

    data_offset_ = align_up(cur.pos(), alignment_);
    for (auto& tm : tensors_) {
        tm.file_offset += data_offset_;
        if (tm.file_offset + tm.nbytes > file_size_) {
            close();
            return Status::Error(13, "GGUF tensor exceeds file bounds: " + tm.name);
        }
    }

    return Status::Ok();
}

const GGUFValue* GGUFFile::find_kv(const std::string& key) const {
    auto it = kv_.find(key);
    return it == kv_.end() ? nullptr : &it->second;
}

std::string GGUFFile::get_str(const std::string& key, const std::string& def) const {
    const auto* v = find_kv(key);
    return v ? v->as_str() : def;
}

uint32_t GGUFFile::get_u32(const std::string& key, uint32_t def) const {
    const auto* v = find_kv(key);
    return v ? v->as_u32(def) : def;
}

int32_t GGUFFile::get_i32(const std::string& key, int32_t def) const {
    const auto* v = find_kv(key);
    return v ? v->as_i32(def) : def;
}

float GGUFFile::get_f32(const std::string& key, float def) const {
    const auto* v = find_kv(key);
    return v ? v->as_f32(def) : def;
}

bool GGUFFile::get_bool(const std::string& key, bool def) const {
    const auto* v = find_kv(key);
    return v ? v->as_bool(def) : def;
}

const TensorMeta* GGUFFile::find_tensor(const std::string& name) const {
    auto it = tensor_index_.find(name);
    return it == tensor_index_.end() ? nullptr : &tensors_[it->second];
}

const uint8_t* GGUFFile::tensor_data(const TensorMeta& meta) const {
    if (!mapped_ptr_ || meta.file_offset + meta.nbytes > file_size_) return nullptr;
    return mapped_ptr_ + meta.file_offset;
}

const uint8_t* GGUFFile::tensor_data(const std::string& name) const {
    const auto* tm = find_tensor(name);
    return tm ? tensor_data(*tm) : nullptr;
}

} // namespace sonic
