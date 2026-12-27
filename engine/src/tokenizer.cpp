#include "sonic/tokenizer.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>

namespace sonic {

namespace {

constexpr const char* SP_SPACE = "\xE2\x96\x81"; // U+2581 '▁'
constexpr uint64_t MERGE_META_MAGIC = 0x534F4E49434D4554ULL;

bool parse_hex_byte_token(std::string_view tok, unsigned int& out_byte) {
    if (tok.size() != 6 || tok[0] != '<' || tok[1] != '0' || tok[2] != 'x' || tok[5] != '>') {
        return false;
    }
    auto hex_val = [](char c) -> int {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
        if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
        return -1;
    };
    int hi = hex_val(tok[3]);
    int lo = hex_val(tok[4]);
    if (hi < 0 || lo < 0) return false;
    out_byte = static_cast<unsigned int>((hi << 4) | lo);
    return true;
}

inline void hash_chunk_mix(const char* p, size_t len, uint64_t& x, uint64_t& y) {
    size_t i = 0;
    while (i + 8 <= len) {
        uint64_t v = 0;
        std::memcpy(&v, p + i, 8);
        x = (x ^ v) * 0x9e3779b97f4a7c15ULL;
        y = (y ^ (v + 0x517cc1b727220a95ULL)) * 0xbf58476d1ce4e5b9ULL;
        i += 8;
    }
    if (i < len) {
        uint64_t tail = 0;
        std::memcpy(&tail, p + i, len - i);
        tail |= (static_cast<uint64_t>(len - i) << 56);
        x = (x ^ tail) * 0x9e3779b97f4a7c15ULL;
        y = (y ^ (tail + 0x94d049bb133111ebULL)) * 0xbf58476d1ce4e5b9ULL;
    }
}

inline void hash_merge_pair(std::string_view a, std::string_view b, uint64_t& h1, uint64_t& h2) {
    uint64_t x = 14695981039346656037ULL ^ (static_cast<uint64_t>(a.size()) * 0x9e3779b97f4a7c15ULL);
    uint64_t y = 0x9e3779b97f4a7c15ULL ^ (static_cast<uint64_t>(b.size()) * 0xbf58476d1ce4e5b9ULL);
    hash_chunk_mix(a.data(), a.size(), x, y);
    x = (x ^ 0xFF00FF00FF00FF00ULL) * 0x94d049bb133111ebULL;
    y = (y ^ 0xA5A5A5A5A5A5A5A5ULL) * 0xbf58476d1ce4e5b9ULL;
    hash_chunk_mix(b.data(), b.size(), x, y);
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33;
    y ^= y >> 33;
    y *= 0xc4ceb9fe1a85ec53ULL;
    y ^= y >> 33;
    h1 = x ? x : 1ULL;
    h2 = y ? y : 1ULL;
}

inline uint64_t hash_sv(std::string_view s) {
    uint64_t x = 14695981039346656037ULL ^ static_cast<uint64_t>(s.size());
    uint64_t y = 0x9e3779b97f4a7c15ULL;
    hash_chunk_mix(s.data(), s.size(), x, y);
    x ^= y >> 29;
    x *= 0xff51afd7ed558ccdULL;
    return x ^ (x >> 32);
}

inline size_t utf8_char_len(unsigned char c) {
    if ((c & 0x80) == 0) return 1;
    if ((c & 0xE0) == 0xC0) return 2;
    if ((c & 0xF0) == 0xE0) return 3;
    if ((c & 0xF8) == 0xF0) return 4;
    return 1;
}

inline void replace_spaces_with_sp(std::string_view src, std::string& out) {
    out.clear();
    out.reserve(src.size() + (src.size() >> 2) + 16);
    const char* p = src.data();
    const char* end = p + src.size();
    while (p < end) {
        const char* sp = static_cast<const char*>(std::memchr(p, ' ', static_cast<size_t>(end - p)));
        if (!sp) {
            out.append(p, static_cast<size_t>(end - p));
            break;
        }
        if (sp > p) out.append(p, static_cast<size_t>(sp - p));
        out.append(SP_SPACE, 3);
        p = sp + 1;
    }
}

std::string replace_all(const std::string& src, const std::string& from, const std::string& to) {
    if (from.empty()) return src;
    std::string out;
    out.reserve(src.size() + src.size() / 4);
    size_t pos = 0;
    while (pos < src.size()) {
        size_t found = src.find(from, pos);
        if (found == std::string::npos) {
            out.append(src, pos, std::string::npos);
            break;
        }
        out.append(src, pos, found - pos);
        out.append(to);
        pos = found + from.size();
    }
    return out;
}

inline bool starts_with_sp(std::string_view s) {
    return s.size() >= 3 &&
           static_cast<unsigned char>(s[0]) == 0xE2 &&
           static_cast<unsigned char>(s[1]) == 0x96 &&
           static_cast<unsigned char>(s[2]) == 0x81;
}

inline void set_bit256(uint64_t bits[4], unsigned char b) {
    bits[b >> 6] |= (1ULL << (b & 63));
}

inline bool test_bit256(const uint64_t bits[4], unsigned char b) {
    return (bits[b >> 6] & (1ULL << (b & 63))) != 0;
}

struct BpeSymbol {
    uint32_t off = 0;
    uint32_t len = 0;
    int32_t  prev = -1;
    int32_t  next = -1;
};

struct BpeMergeCandidate {
    int32_t  rank;
    int32_t  left;
    int32_t  right;
    uint32_t left_len;
    uint32_t right_len;
};

inline bool cand_less(const BpeMergeCandidate& a, const BpeMergeCandidate& b) {
    return (a.rank != b.rank) ? (a.rank < b.rank) : (a.left < b.left);
}

inline void heap_push(std::vector<BpeMergeCandidate>& h, const BpeMergeCandidate& c) {
    size_t idx = h.size();
    h.push_back(c);
    while (idx > 0) {
        const size_t parent = (idx - 1) >> 1;
        if (!cand_less(h[idx], h[parent])) break;
        h[idx] = h[parent];
        idx = parent;
    }
    h[idx] = c;
}

inline BpeMergeCandidate heap_pop(std::vector<BpeMergeCandidate>& h) {
    BpeMergeCandidate top = h[0];
    BpeMergeCandidate last = h.back();
    h.pop_back();
    const size_t n = h.size();
    if (n > 0) {
        size_t idx = 0;
        while (true) {
            size_t left = (idx << 1) + 1;
            if (left >= n) break;
            size_t right = left + 1;
            size_t best = (right < n && cand_less(h[right], h[left])) ? right : left;
            if (!cand_less(h[best], last)) break;
            h[idx] = h[best];
            idx = best;
        }
        h[idx] = last;
    }
    return top;
}

// Per-call flat open-addressing cache for provably isolated BPE word pieces
struct WordBpeCache {
    struct Entry {
        uint64_t hash = 0;
        uint32_t word_off = 0;
        uint16_t word_len = 0;
        uint16_t tok_count = 0;
        uint32_t tok_off = 0;
    };

    std::vector<Entry> table;
    std::vector<int32_t> tok_pool;
    size_t mask = 0;
    size_t used = 0;

    void init(size_t expected_words) {
        size_t cap = 512;
        while (cap < expected_words * 2 && cap < 32768) cap <<= 1;
        table.assign(cap, Entry{});
        tok_pool.reserve(cap);
        mask = cap - 1;
        used = 0;
    }

    const Entry* find(const char* text_base, std::string_view word, uint64_t h) const {
        if (mask == 0) return nullptr;
        const uint64_t key_h = h ? h : 1ULL;
        size_t idx = static_cast<size_t>(key_h) & mask;
        while (table[idx].hash != 0) {
            const Entry& e = table[idx];
            if (e.hash == key_h && e.word_len == word.size() &&
                std::memcmp(text_base + e.word_off, word.data(), word.size()) == 0) {
                return &e;
            }
            idx = (idx + 1) & mask;
        }
        return nullptr;
    }

    void insert(uint32_t word_off, uint16_t word_len, uint64_t h,
                const int32_t* toks, size_t count) {
        if (mask == 0 || count > 65535 || used * 2 >= table.size()) return;
        const uint64_t key_h = h ? h : 1ULL;
        size_t idx = static_cast<size_t>(key_h) & mask;
        while (table[idx].hash != 0) {
            idx = (idx + 1) & mask;
        }
        const uint32_t toff = static_cast<uint32_t>(tok_pool.size());
        tok_pool.insert(tok_pool.end(), toks, toks + count);
        table[idx] = Entry{key_h, word_off, word_len, static_cast<uint16_t>(count), toff};
        ++used;
    }
};

std::string strip_thinking_blocks(std::string_view text) {
    std::string s(text);
    // Strip Gemma 4 <|channel>thought...<channel|> and generic <think>...</think> blocks from history
    const std::pair<std::string_view, std::string_view> tags[] = {
        {"<|channel>thought", "<channel|>"},
        {"<|thought>", "<thought|>"},
        {"<think>", "</think>"},
    };
    for (const auto& [open_tag, close_tag] : tags) {
        size_t start = 0;
        while ((start = s.find(open_tag, start)) != std::string::npos) {
            size_t end = s.find(close_tag, start + open_tag.size());
            if (end == std::string::npos) {
                s.erase(start);
                break;
            }
            size_t erase_end = end + close_tag.size();
            while (erase_end < s.size() && (s[erase_end] == '\n' || s[erase_end] == '\r')) {
                ++erase_end;
            }
            s.erase(start, erase_end - start);
        }
    }
    return s;
}

} // namespace

Status Tokenizer::load_from_gguf(const GGUFFile& gguf) {
    const auto* tok_kv = gguf.find_kv("tokenizer.ggml.tokens");
    if (!tok_kv || tok_kv->arr_str.empty()) {
        return Status::Error(1, "GGUF missing tokenizer.ggml.tokens");
    }

    vocab_ = tok_kv->arr_str;
    model_type_ = gguf.get_str("tokenizer.ggml.model", "gemma4");

    if (const auto* sc = gguf.find_kv("tokenizer.ggml.scores")) {
        scores_ = sc->arr_f32;
    }
    if (scores_.size() != vocab_.size()) {
        scores_.assign(vocab_.size(), 0.0f);
    }

    if (const auto* tt = gguf.find_kv("tokenizer.ggml.token_type")) {
        token_types_ = tt->arr_i32;
    }
    if (token_types_.size() != vocab_.size()) {
        token_types_.assign(vocab_.size(), 1);
    }

    merge_table_.clear();
    merge_mask_ = 0;
    has_merges_ = false;
    if (const auto* mg = gguf.find_kv("tokenizer.ggml.merges"); mg && !mg->arr_str.empty()) {
        size_t cap = 1;
        while (cap < mg->arr_str.size() * 2) cap <<= 1;
        merge_table_.assign(cap + 3, MergeSlot{});
        merge_mask_ = cap - 1;
        has_merges_ = true;

        uint64_t can_before_sp[4] = {};
        bool can_nl_other = false;

        for (size_t i = 0; i < mg->arr_str.size(); ++i) {
            const std::string& entry = mg->arr_str[i];
            size_t sp = entry.find(' ');
            if (sp == std::string::npos) continue;
            std::string_view a(entry.data(), sp);
            std::string_view b(entry.data() + sp + 1, entry.size() - sp - 1);

            if (!a.empty() && starts_with_sp(b)) {
                set_bit256(can_before_sp, static_cast<unsigned char>(a.back()));
            }
            if (!a.empty() && !b.empty()) {
                if ((a.back() == '\n' && b.front() != '\n') ||
                    (a.back() != '\n' && b.front() == '\n')) {
                    can_nl_other = true;
                }
            }

            uint64_t h1 = 0, h2 = 0;
            hash_merge_pair(a, b, h1, h2);
            size_t idx = static_cast<size_t>(h1) & merge_mask_;
            while (merge_table_[idx].rank >= 0) {
                if (merge_table_[idx].h1 == h1 && merge_table_[idx].h2 == h2) break;
                idx = (idx + 1) & merge_mask_;
            }
            if (merge_table_[idx].rank < 0) {
                merge_table_[idx] = {h1, h2, static_cast<int32_t>(i)};
            }
        }

        // Store provably-exact boundary metadata in 3 trailing slots past merge_mask_
        merge_table_[cap + 0] = {can_before_sp[0], can_before_sp[1], 0};
        merge_table_[cap + 1] = {can_before_sp[2], can_before_sp[3], 0};
        merge_table_[cap + 2] = {MERGE_META_MAGIC, 0, can_nl_other ? 1 : 0};
    }

    bos_id_ = gguf.get_i32("tokenizer.ggml.bos_token_id", 2);
    eos_id_ = gguf.get_i32("tokenizer.ggml.eos_token_id", 1);
    unk_id_ = gguf.get_i32("tokenizer.ggml.unknown_token_id", 3);
    pad_id_ = gguf.get_i32("tokenizer.ggml.padding_token_id", 0);
    add_bos_ = gguf.get_bool("tokenizer.ggml.add_bos_token", true);
    add_space_prefix_ = gguf.get_bool("tokenizer.ggml.add_space_prefix", false);

    use_gpt2_bytes_ = (model_type_ == "gpt2");
    use_sp_space_ = !use_gpt2_bytes_;

    build_indices();
    return Status::Ok();
}

Status Tokenizer::load_from_tokenizer_json(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) {
        return Status::Error(1, "Failed to open tokenizer.json: " + path);
    }
    std::ostringstream ss;
    ss << ifs.rdbuf();
    json::Value root;
    try {
        root = json::parse(ss.str());
    } catch (const std::exception& e) {
        return Status::Error(2, std::string("tokenizer.json parse error: ") + e.what());
    }

    const auto& model = root.at("model");
    const auto& vocab_obj = model.at("vocab").as_object();
    if (vocab_obj.empty()) {
        return Status::Error(3, "tokenizer.json missing model.vocab");
    }

    size_t max_id = 0;
    for (const auto& [k, v] : vocab_obj) {
        max_id = std::max<size_t>(max_id, static_cast<size_t>(v.as_u64()));
    }
    for (const auto& at : root.at("added_tokens").as_array()) {
        max_id = std::max<size_t>(max_id, static_cast<size_t>(at.at("id").as_u64()));
    }

    vocab_.assign(max_id + 1, "");
    scores_.assign(max_id + 1, 0.0f);
    token_types_.assign(max_id + 1, 1);

    for (const auto& [k, v] : vocab_obj) {
        size_t id = static_cast<size_t>(v.as_u64());
        vocab_[id] = k;
    }
    for (const auto& at : root.at("added_tokens").as_array()) {
        size_t id = static_cast<size_t>(at.at("id").as_u64());
        vocab_[id] = at.at("content").as_string();
        if (at.at("special").as_bool(false)) {
            token_types_[id] = 3;
        }
    }

    merge_table_.clear();
    merge_mask_ = 0;
    has_merges_ = false;
    const auto& merges = model.at("merges").as_array();
    if (!merges.empty()) {
        size_t cap = 1;
        while (cap < merges.size() * 2) cap <<= 1;
        merge_table_.assign(cap + 3, MergeSlot{});
        merge_mask_ = cap - 1;
        has_merges_ = true;

        uint64_t can_before_sp[4] = {};
        bool can_nl_other = false;

        for (size_t i = 0; i < merges.size(); ++i) {
            std::string_view a, b;
            std::string tmp_s;
            if (merges[i].is_string()) {
                tmp_s = merges[i].as_string();
                size_t sp = tmp_s.find(' ');
                if (sp == std::string::npos) continue;
                a = std::string_view(tmp_s.data(), sp);
                b = std::string_view(tmp_s.data() + sp + 1, tmp_s.size() - sp - 1);
            } else if (merges[i].is_array() && merges[i].as_array().size() == 2) {
                a = merges[i].as_array()[0].as_string();
                b = merges[i].as_array()[1].as_string();
            } else {
                continue;
            }
            if (!a.empty() && starts_with_sp(b)) {
                set_bit256(can_before_sp, static_cast<unsigned char>(a.back()));
            }
            if (!a.empty() && !b.empty()) {
                if ((a.back() == '\n' && b.front() != '\n') ||
                    (a.back() != '\n' && b.front() == '\n')) {
                    can_nl_other = true;
                }
            }
            uint64_t h1 = 0, h2 = 0;
            hash_merge_pair(a, b, h1, h2);
            size_t idx = static_cast<size_t>(h1) & merge_mask_;
            while (merge_table_[idx].rank >= 0) {
                if (merge_table_[idx].h1 == h1 && merge_table_[idx].h2 == h2) break;
                idx = (idx + 1) & merge_mask_;
            }
            if (merge_table_[idx].rank < 0) {
                merge_table_[idx] = {h1, h2, static_cast<int32_t>(i)};
            }
        }
        merge_table_[cap + 0] = {can_before_sp[0], can_before_sp[1], 0};
        merge_table_[cap + 1] = {can_before_sp[2], can_before_sp[3], 0};
        merge_table_[cap + 2] = {MERGE_META_MAGIC, 0, can_nl_other ? 1 : 0};
    }

    model_type_ = model.at("type").as_string("BPE");
    use_sp_space_ = true;
    use_gpt2_bytes_ = false;
    add_space_prefix_ = false;
    add_bos_ = true;

    build_indices();
    return Status::Ok();
}

void Tokenizer::build_indices() {
    token_to_id_.clear();
    token_to_id_.reserve(vocab_.size() * 2);
    special_tokens_.clear();
    special_by_first_.clear();
    for (int i = 0; i < 256; ++i) byte_tokens_[i] = -1;

    for (size_t i = 0; i < vocab_.size(); ++i) {
        const auto& tok = vocab_[i];
        if (tok.empty()) continue;
        token_to_id_[tok] = static_cast<int32_t>(i);

        // Detect <0xXX> byte fallback tokens
        unsigned int b = 0;
        if (parse_hex_byte_token(tok, b)) {
            byte_tokens_[b] = static_cast<int32_t>(i);
            token_types_[i] = 6;
        }

        // Control or user-defined special tokens
        if (token_types_[i] == 3 || token_types_[i] == 4) {
            special_tokens_.emplace_back(tok, static_cast<int32_t>(i));
        }
    }

    // Sort special tokens longest-first so greedy matching picks exact longer delimiters
    std::sort(special_tokens_.begin(), special_tokens_.end(),
              [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });

    for (size_t i = 0; i < special_tokens_.size(); ++i) {
        if (!special_tokens_[i].first.empty()) {
            special_by_first_[special_tokens_[i].first[0]].push_back(i);
        }
    }

    auto find_id = [&](const std::string& s) -> int32_t {
        auto it = token_to_id_.find(s);
        return it == token_to_id_.end() ? -1 : it->second;
    };

    if (int32_t id = find_id("<turn|>"); id >= 0) {
        eot_id_ = id;
        template_kind_ = ChatTemplateKind::GEMMA4;
    } else if (int32_t id = find_id("<end_of_turn>"); id >= 0) {
        eot_id_ = id;
        template_kind_ = ChatTemplateKind::GEMMA2;
    } else if (int32_t id = find_id("<|im_end|>"); id >= 0) {
        eot_id_ = id;
        template_kind_ = ChatTemplateKind::CHATML;
    } else if (int32_t id = find_id("<|eot_id|>"); id >= 0) {
        eot_id_ = id;
        template_kind_ = ChatTemplateKind::LLAMA3;
    } else {
        eot_id_ = eos_id_;
        template_kind_ = ChatTemplateKind::RAW;
    }

    image_id_ = find_id("<|image|>");
    boi_id_   = find_id("<|image>");
    eoi_id_   = find_id("<image|>");
    if (image_id_ < 0) image_id_ = boi_id_;

    audio_id_ = find_id("<|audio|>");
    boa_id_   = find_id("<|audio>");
    eoa_id_   = find_id("<audio|>");
    if (audio_id_ < 0) audio_id_ = boa_id_;
}

bool Tokenizer::is_eos(int32_t id) const {
    return id == eos_id_ || (eot_id_ >= 0 && id == eot_id_);
}

bool Tokenizer::is_special(int32_t id) const {
    if (id < 0 || static_cast<size_t>(id) >= token_types_.size()) return false;
    return token_types_[static_cast<size_t>(id)] == 3 || token_types_[static_cast<size_t>(id)] == 4;
}

void Tokenizer::encode_utf8_bytes(const std::string& piece, std::vector<int32_t>& out) const {
    for (unsigned char b : piece) {
        if (byte_tokens_[b] >= 0) {
            out.push_back(byte_tokens_[b]);
        } else if (unk_id_ >= 0) {
            out.push_back(unk_id_);
        }
    }
}

int32_t Tokenizer::find_merge_rank(std::string_view left, std::string_view right) const {
    if (!has_merges_) return -1;
    uint64_t h1 = 0, h2 = 0;
    hash_merge_pair(left, right, h1, h2);
    size_t idx = static_cast<size_t>(h1) & merge_mask_;
    const MergeSlot* tbl = merge_table_.data();
    while (tbl[idx].rank >= 0) {
        if (tbl[idx].h1 == h1 && tbl[idx].h2 == h2) {
            return tbl[idx].rank;
        }
        idx = (idx + 1) & merge_mask_;
    }
    return -1;
}

void Tokenizer::encode_bpe(const std::string& text, std::vector<int32_t>& out) const {
    if (text.empty()) return;

    const char* base = text.data();
    const size_t n = text.size();

    // Reusable lookup string & heap scratch (zero per-symbol string allocations!)
    std::string lookup_tmp;
    lookup_tmp.reserve(64);
    std::vector<BpeSymbol> big_syms;
    std::vector<BpeMergeCandidate> big_heap;

    auto emit_piece = [&](const char* p, size_t len, std::vector<int32_t>& dst) {
        lookup_tmp.assign(p, len);
        auto it = token_to_id_.find(lookup_tmp);
        if (it != token_to_id_.end()) {
            dst.push_back(it->second);
        } else {
            for (size_t k = 0; k < len; ++k) {
                const unsigned char b = static_cast<unsigned char>(p[k]);
                if (byte_tokens_[b] >= 0) dst.push_back(byte_tokens_[b]);
                else if (unk_id_ >= 0) dst.push_back(unk_id_);
            }
        }
    };

    // Exact zero-copy BPE on a single isolated slice [seg_off, seg_off + seg_len)
    auto encode_chunk = [&](size_t seg_off, size_t seg_len, std::vector<int32_t>& dst) {
        if (seg_len == 0) return;

        // Fast stack-allocated path for short chunks (<= 32 UTF-8 symbols, 99.9% of words!)
        // Runs entirely in L1 cache with zero heap allocations and O(1) incremental pair rank updates.
        if (seg_len <= 64) {
            BpeSymbol syms[64];
            int32_t pair_rank[64];
            int n_syms = 0;
            for (size_t i = 0; i < seg_len;) {
                size_t clen = utf8_char_len(static_cast<unsigned char>(base[seg_off + i]));
                if (i + clen > seg_len) clen = 1;
                syms[n_syms].off = static_cast<uint32_t>(seg_off + i);
                syms[n_syms].len = static_cast<uint32_t>(clen);
                syms[n_syms].prev = n_syms - 1;
                syms[n_syms].next = -1;
                if (n_syms > 0) syms[n_syms - 1].next = n_syms;
                ++n_syms;
                i += clen;
            }
            if (n_syms == 1) {
                emit_piece(base + syms[0].off, syms[0].len, dst);
                return;
            }

            for (int i = 0; i + 1 < n_syms; ++i) {
                pair_rank[i] = find_merge_rank(
                    std::string_view(base + syms[i].off, syms[i].len),
                    std::string_view(base + syms[i + 1].off, syms[i + 1].len));
            }
            pair_rank[n_syms - 1] = -1;

            while (true) {
                int best_l = -1;
                int32_t best_rank = 0x7FFFFFFF;
                for (int idx = 0; idx >= 0; idx = syms[idx].next) {
                    const int32_t r = pair_rank[idx];
                    if (r >= 0 && r < best_rank) {
                        best_rank = r;
                        best_l = idx;
                    }
                }
                if (best_l < 0) break;

                const int r_idx = syms[best_l].next;
                syms[best_l].len += syms[r_idx].len;
                const int nxt = syms[r_idx].next;
                syms[best_l].next = nxt;
                if (nxt >= 0) syms[nxt].prev = best_l;

                const int prv = syms[best_l].prev;
                if (prv >= 0) {
                    pair_rank[prv] = find_merge_rank(
                        std::string_view(base + syms[prv].off, syms[prv].len),
                        std::string_view(base + syms[best_l].off, syms[best_l].len));
                }
                if (nxt >= 0) {
                    pair_rank[best_l] = find_merge_rank(
                        std::string_view(base + syms[best_l].off, syms[best_l].len),
                        std::string_view(base + syms[nxt].off, syms[nxt].len));
                } else {
                    pair_rank[best_l] = -1;
                }
            }

            for (int idx = 0; idx >= 0; idx = syms[idx].next) {
                emit_piece(base + syms[idx].off, syms[idx].len, dst);
            }
            return;
        }

        // General O(N log N) zero-copy flat binary min-heap path for long unsplit spans
        big_syms.clear();
        big_syms.reserve(seg_len);
        for (size_t i = 0; i < seg_len;) {
            size_t clen = utf8_char_len(static_cast<unsigned char>(base[seg_off + i]));
            if (i + clen > seg_len) clen = 1;
            const int32_t idx = static_cast<int32_t>(big_syms.size());
            if (idx > 0) big_syms[static_cast<size_t>(idx - 1)].next = idx;
            big_syms.push_back(BpeSymbol{
                static_cast<uint32_t>(seg_off + i), static_cast<uint32_t>(clen), idx - 1, -1});
            i += clen;
        }

        big_heap.clear();
        big_heap.reserve(big_syms.size() * 2);

        auto try_push = [&](int32_t l, int32_t r) {
            if (l < 0 || r < 0) return;
            const auto& sl = big_syms[static_cast<size_t>(l)];
            const auto& sr = big_syms[static_cast<size_t>(r)];
            const int32_t rank = find_merge_rank(
                std::string_view(base + sl.off, sl.len),
                std::string_view(base + sr.off, sr.len));
            if (rank >= 0) {
                heap_push(big_heap, BpeMergeCandidate{rank, l, r, sl.len, sr.len});
            }
        };

        for (size_t i = 0; i + 1 < big_syms.size(); ++i) {
            try_push(static_cast<int32_t>(i), static_cast<int32_t>(i + 1));
        }

        while (!big_heap.empty()) {
            const BpeMergeCandidate c = heap_pop(big_heap);
            auto& sl = big_syms[static_cast<size_t>(c.left)];
            auto& sr = big_syms[static_cast<size_t>(c.right)];
            if (sl.len != c.left_len || sr.len != c.right_len || sl.next != c.right) continue;

            sl.len += sr.len;
            sr.len = 0;
            sl.next = sr.next;
            if (sl.next >= 0) {
                big_syms[static_cast<size_t>(sl.next)].prev = c.left;
            }
            try_push(sl.prev, c.left);
            try_push(c.left, sl.next);
        }

        for (int32_t idx = 0; idx >= 0; idx = big_syms[static_cast<size_t>(idx)].next) {
            const auto& s = big_syms[static_cast<size_t>(idx)];
            emit_piece(base + s.off, s.len, dst);
        }
    };

    // Check provably-exact boundary metadata stored in trailing merge_table_ slots
    const size_t cap = merge_mask_ + 1;
    const bool has_meta = (merge_table_.size() >= cap + 3 &&
                           merge_table_[cap + 2].h1 == MERGE_META_MAGIC);
    if (!has_meta || n <= 64) {
        encode_chunk(0, n, out);
        return;
    }

    const uint64_t can_before_sp[4] = {
        merge_table_[cap + 0].h1, merge_table_[cap + 0].h2,
        merge_table_[cap + 1].h1, merge_table_[cap + 1].h2
    };
    const bool split_nl = (merge_table_[cap + 2].rank == 0);

    WordBpeCache cache;
    cache.init(std::min<size_t>(n / 4 + 64, 16384));

    auto flush_word = [&](size_t woff, size_t wlen) {
        if (wlen == 0) return;
        if (wlen <= 64) {
            std::string_view wsv(base + woff, wlen);
            const uint64_t h = hash_sv(wsv);
            if (const auto* hit = cache.find(base, wsv, h)) {
                const int32_t* p = cache.tok_pool.data() + hit->tok_off;
                out.insert(out.end(), p, p + hit->tok_count);
                return;
            }
            const size_t before = out.size();
            encode_chunk(woff, wlen, out);
            cache.insert(static_cast<uint32_t>(woff), static_cast<uint16_t>(wlen),
                         h, out.data() + before, out.size() - before);
        } else {
            encode_chunk(woff, wlen, out);
        }
    };

    // Split ONLY at mathematically provable zero-cross-merge boundaries!
    size_t chunk_start = 0;
    for (size_t i = 1; i < n;) {
        const unsigned char c = static_cast<unsigned char>(base[i]);
        if (use_sp_space_ && c == 0xE2 && i + 2 < n &&
            static_cast<unsigned char>(base[i + 1]) == 0x96 &&
            static_cast<unsigned char>(base[i + 2]) == 0x81) {
            const unsigned char prev_b = static_cast<unsigned char>(base[i - 1]);
            if (!test_bit256(can_before_sp, prev_b)) {
                flush_word(chunk_start, i - chunk_start);
                chunk_start = i;
            }
            i += 3;
            continue;
        }
        if (split_nl) {
            const bool cur_nl = (c == '\n');
            const bool prev_nl = (base[i - 1] == '\n');
            if (cur_nl != prev_nl) {
                flush_word(chunk_start, i - chunk_start);
                chunk_start = i;
            }
        }
        ++i;
    }
    flush_word(chunk_start, n - chunk_start);
}

void Tokenizer::encode_unigram(const std::string& text, std::vector<int32_t>& out) const {
    const size_t n = text.size();
    if (n == 0) return;

    std::vector<float> best_score(n + 1, -1e30f);
    std::vector<int32_t> best_id(n + 1, -1);
    std::vector<size_t> best_prev(n + 1, 0);
    best_score[0] = 0.0f;

    std::string sub;
    sub.reserve(32);

    for (size_t i = 0; i < n; ++i) {
        if (best_score[i] < -1e29f) continue;
        const size_t max_len = std::min<size_t>(32, n - i);
        bool matched_any = false;
        for (size_t len = 1; len <= max_len; ++len) {
            sub.assign(text.data() + i, len);
            auto it = token_to_id_.find(sub);
            if (it != token_to_id_.end()) {
                matched_any = true;
                float sc = best_score[i] + scores_[static_cast<size_t>(it->second)];
                if (sc > best_score[i + len]) {
                    best_score[i + len] = sc;
                    best_id[i + len] = it->second;
                    best_prev[i + len] = i;
                }
            }
        }
        if (!matched_any) {
            size_t clen = utf8_char_len(static_cast<unsigned char>(text[i]));
            if (i + clen > n) clen = 1;
            float sc = best_score[i] - 100.0f;
            if (sc > best_score[i + clen]) {
                best_score[i + clen] = sc;
                best_id[i + clen] = -2; // byte fallback marker
                best_prev[i + clen] = i;
            }
        }
    }

    std::vector<std::pair<size_t, int32_t>> rev;
    for (size_t pos = n; pos > 0;) {
        size_t prev = best_prev[pos];
        rev.emplace_back(prev, best_id[pos]);
        pos = prev;
    }
    std::reverse(rev.begin(), rev.end());
    for (size_t idx = 0; idx < rev.size(); ++idx) {
        if (rev[idx].second >= 0) {
            out.push_back(rev[idx].second);
        } else {
            size_t start = rev[idx].first;
            size_t end = (idx + 1 < rev.size()) ? rev[idx + 1].first : n;
            encode_utf8_bytes(text.substr(start, end - start), out);
        }
    }
}

void Tokenizer::encode_segment(const std::string& segment, std::vector<int32_t>& out) const {
    if (segment.empty()) return;
    if (use_sp_space_) {
        std::string norm;
        replace_spaces_with_sp(segment, norm);
        if (has_merges_) encode_bpe(norm, out);
        else encode_unigram(norm, out);
    } else {
        if (has_merges_) encode_bpe(segment, out);
        else encode_unigram(segment, out);
    }
}

std::vector<int32_t> Tokenizer::encode(const std::string& text,
                                       bool add_bos,
                                       bool parse_special) const {
    std::vector<int32_t> out;
    out.reserve(text.size() / 3 + 8);
    if (add_bos && bos_id_ >= 0) {
        out.push_back(bos_id_);
    }
    if (text.empty()) return out;

    if (!parse_special || special_tokens_.empty()) {
        if (add_space_prefix_) {
            std::string s;
            s.reserve(text.size() + 1);
            s.push_back(' ');
            s.append(text);
            encode_segment(s, out);
        } else {
            encode_segment(text, out);
        }
        return out;
    }

    // Build 256-bit lookup table for special token first bytes (avoids per-byte hash lookups!)
    uint64_t special_first[4] = {};
    for (const auto& [ch, _] : special_by_first_) {
        set_bit256(special_first, static_cast<unsigned char>(ch));
    }

    const char* data = text.data();
    const size_t n = text.size();
    size_t pos = 0;
    size_t seg_start = 0;
    bool at_start = true;
    bool any_special = false;
    std::string seg_buf;

    while (pos < n) {
        const unsigned char c = static_cast<unsigned char>(data[pos]);
        if (!test_bit256(special_first, c)) {
            ++pos;
            continue;
        }

        int32_t matched_id = -1;
        size_t matched_len = 0;
        auto it = special_by_first_.find(data[pos]);
        if (it != special_by_first_.end()) {
            for (size_t sidx : it->second) {
                const auto& [st, sid] = special_tokens_[sidx];
                if (pos + st.size() <= n &&
                    std::memcmp(data + pos, st.data(), st.size()) == 0) {
                    matched_id = sid;
                    matched_len = st.size();
                    break; // sorted longest-first
                }
            }
        }

        if (matched_id >= 0) {
            any_special = true;
            if (pos > seg_start) {
                seg_buf.clear();
                if (at_start && add_space_prefix_) seg_buf.push_back(' ');
                seg_buf.append(data + seg_start, pos - seg_start);
                encode_segment(seg_buf, out);
                at_start = false;
            }
            if (!(matched_id == bos_id_ && out.size() == 1 && out[0] == bos_id_)) {
                out.push_back(matched_id);
            }
            pos += matched_len;
            seg_start = pos;
            at_start = false;
        } else {
            ++pos;
        }
    }

    if (!any_special) {
        if (add_space_prefix_) {
            seg_buf.clear();
            seg_buf.reserve(n + 1);
            seg_buf.push_back(' ');
            seg_buf.append(data, n);
            encode_segment(seg_buf, out);
        } else {
            encode_segment(text, out);
        }
    } else if (n > seg_start) {
        seg_buf.clear();
        if (at_start && add_space_prefix_) seg_buf.push_back(' ');
        seg_buf.append(data + seg_start, n - seg_start);
        encode_segment(seg_buf, out);
    }

    return out;
}

std::string Tokenizer::decode_token(int32_t id, bool skip_special) const {
    if (id < 0 || static_cast<size_t>(id) >= vocab_.size()) return {};
    const int32_t tt = token_types_[static_cast<size_t>(id)];
    if (skip_special && (tt == 3 || tt == 4)) {
        return {};
    }
    const std::string& tok = vocab_[static_cast<size_t>(id)];
    unsigned int b = 0;
    if (tt == 6 && parse_hex_byte_token(tok, b)) {
        return std::string(1, static_cast<char>(b));
    }
    if (use_sp_space_) {
        return replace_all(tok, SP_SPACE, " ");
    }
    return tok;
}

std::string Tokenizer::decode(const std::vector<int32_t>& ids, bool skip_special) const {
    std::string out;
    out.reserve(ids.size() * 4);
    for (int32_t id : ids) {
        out.append(decode_token(id, skip_special));
    }
    return out;
}

std::string Tokenizer::format_chat(const std::vector<ChatMessage>& messages,
                                   const std::string& tools_json,
                                   bool add_generation_prompt,
                                   bool enable_thinking) const {
    std::string out;

    if (template_kind_ == ChatTemplateKind::GEMMA4) {
        bool has_system = !messages.empty() &&
                          (messages[0].role == "system" || messages[0].role == "developer");
        if (has_system || !tools_json.empty() || enable_thinking) {
            out += "<|turn>system\n";
            if (enable_thinking) {
                out += "<|think|>\n";
            }
            if (has_system) {
                out += messages[0].content;
            }
            if (!tools_json.empty()) {
                if (has_system || enable_thinking) out += "\n";
                out += "<|tool>" + tools_json + "<tool|>";
            }
            out += "<turn|>\n";
        }
        for (size_t i = has_system ? 1 : 0; i < messages.size(); ++i) {
            const auto& m = messages[i];
            if (m.role == "tool") {
                out += "<|turn>user\n<|tool_response>response:";
                out += m.tool_name.empty() ? "tool" : m.tool_name;
                out += "{" + m.content + "}<tool_response|><turn|>\n";
                continue;
            }
            std::string role = (m.role == "assistant") ? "model" : m.role;
            out += "<|turn>" + role + "\n";
            for (int k = 0; k < m.num_images; ++k) out += "<|image|>";
            for (int k = 0; k < m.num_audios; ++k) out += "<|audio|>";
            out += (role == "model") ? strip_thinking_blocks(m.content) : m.content;
            out += "<turn|>\n";
        }
        if (add_generation_prompt) {
            out += "<|turn>model\n";
        }
        return out;
    }

    if (template_kind_ == ChatTemplateKind::GEMMA2) {
        for (const auto& m : messages) {
            std::string role = (m.role == "assistant") ? "model" : m.role;
            out += "<start_of_turn>" + role + "\n" + m.content + "<end_of_turn>\n";
        }
        if (add_generation_prompt) out += "<start_of_turn>model\n";
        return out;
    }

    if (template_kind_ == ChatTemplateKind::CHATML) {
        for (const auto& m : messages) {
            out += "<|im_start|>" + m.role + "\n" + m.content + "<|im_end|>\n";
        }
        if (add_generation_prompt) out += "<|im_start|>assistant\n";
        return out;
    }

    if (template_kind_ == ChatTemplateKind::LLAMA3) {
        for (const auto& m : messages) {
            out += "<|start_header_id|>" + m.role + "<|end_header_id|>\n\n" +
                   m.content + "<|eot_id|>";
        }
        if (add_generation_prompt) {
            out += "<|start_header_id|>assistant<|end_header_id|>\n\n";
        }
        return out;
    }

    for (const auto& m : messages) {
        out += m.role + ": " + m.content + "\n";
    }
    if (add_generation_prompt) out += "assistant: ";
    return out;
}

} // namespace sonic
