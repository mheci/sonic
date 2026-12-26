#include "sonic/tokenizer.h"

#include <algorithm>
#include <cstdio>
#include <fstream>
#include <queue>
#include <sstream>

namespace sonic {

namespace {

constexpr const char* SP_SPACE = "\xE2\x96\x81"; // U+2581 '▁'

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

inline void hash_merge_pair(std::string_view a, std::string_view b, uint64_t& h1, uint64_t& h2) {
    uint64_t x = 14695981039346656037ULL;
    uint64_t y = 0x9e3779b97f4a7c15ULL;
    for (unsigned char c : a) {
        x = (x ^ c) * 1099511628211ULL;
        y = (y ^ (static_cast<uint64_t>(c) + 0x517cc1b727220a95ULL)) * 0xbf58476d1ce4e5b9ULL;
    }
    x = (x ^ 0xFFULL) * 1099511628211ULL;
    y = (y ^ 0xA5A5A5A5ULL) * 0xbf58476d1ce4e5b9ULL;
    for (unsigned char c : b) {
        x = (x ^ c) * 1099511628211ULL;
        y = (y ^ (static_cast<uint64_t>(c) + 0x94d049bb133111ebULL)) * 0xbf58476d1ce4e5b9ULL;
    }
    h1 = x ? x : 1ULL;
    h2 = y ? y : 1ULL;
}

size_t utf8_char_len(unsigned char c) {
    if ((c & 0x80) == 0) return 1;
    if ((c & 0xE0) == 0xC0) return 2;
    if ((c & 0xF0) == 0xE0) return 3;
    if ((c & 0xF8) == 0xF0) return 4;
    return 1;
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
        merge_table_.assign(cap, MergeSlot{});
        merge_mask_ = cap - 1;
        has_merges_ = true;
        for (size_t i = 0; i < mg->arr_str.size(); ++i) {
            const std::string& entry = mg->arr_str[i];
            size_t sp = entry.find(' ');
            if (sp == std::string::npos) continue;
            uint64_t h1 = 0, h2 = 0;
            hash_merge_pair(std::string_view(entry.data(), sp),
                            std::string_view(entry.data() + sp + 1, entry.size() - sp - 1),
                            h1, h2);
            size_t idx = static_cast<size_t>(h1) & merge_mask_;
            while (merge_table_[idx].rank >= 0) {
                if (merge_table_[idx].h1 == h1 && merge_table_[idx].h2 == h2) break;
                idx = (idx + 1) & merge_mask_;
            }
            if (merge_table_[idx].rank < 0) {
                merge_table_[idx] = {h1, h2, static_cast<int32_t>(i)};
            }
        }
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
        merge_table_.assign(cap, MergeSlot{});
        merge_mask_ = cap - 1;
        has_merges_ = true;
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
    if (image_id_ < 0) image_id_ = find_id("<|image>");
    audio_id_ = find_id("<|audio|>");
    if (audio_id_ < 0) audio_id_ = find_id("<|audio>");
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
    while (merge_table_[idx].rank >= 0) {
        if (merge_table_[idx].h1 == h1 && merge_table_[idx].h2 == h2) {
            return merge_table_[idx].rank;
        }
        idx = (idx + 1) & merge_mask_;
    }
    return -1;
}

void Tokenizer::encode_bpe(const std::string& text, std::vector<int32_t>& out) const {
    if (text.empty()) return;

    struct Symbol {
        std::string piece;
        int prev = -1;
        int next = -1;
        bool alive = true;
    };

    std::vector<Symbol> syms;
    syms.reserve(text.size());
    for (size_t i = 0; i < text.size();) {
        size_t len = utf8_char_len(static_cast<unsigned char>(text[i]));
        if (i + len > text.size()) len = 1;
        Symbol s;
        s.piece = text.substr(i, len);
        int idx = static_cast<int>(syms.size());
        s.prev = idx - 1;
        s.next = -1;
        if (idx > 0) syms[static_cast<size_t>(idx - 1)].next = idx;
        syms.push_back(std::move(s));
        i += len;
    }

    struct MergeCandidate {
        int32_t rank;
        int left;
        int right;
        size_t left_len;
        size_t right_len;
        bool operator>(const MergeCandidate& o) const {
            if (rank != o.rank) return rank > o.rank;
            return left > o.left;
        }
    };

    std::priority_queue<MergeCandidate, std::vector<MergeCandidate>, std::greater<MergeCandidate>> pq;

    auto try_push = [&](int l, int r) {
        if (l < 0 || r < 0) return;
        const int32_t rank = find_merge_rank(syms[static_cast<size_t>(l)].piece,
                                             syms[static_cast<size_t>(r)].piece);
        if (rank >= 0) {
            pq.push({rank, l, r,
                     syms[static_cast<size_t>(l)].piece.size(),
                     syms[static_cast<size_t>(r)].piece.size()});
        }
    };

    for (size_t i = 0; i + 1 < syms.size(); ++i) {
        try_push(static_cast<int>(i), static_cast<int>(i + 1));
    }

    while (!pq.empty()) {
        MergeCandidate c = pq.top();
        pq.pop();
        auto& sl = syms[static_cast<size_t>(c.left)];
        auto& sr = syms[static_cast<size_t>(c.right)];
        if (!sl.alive || !sr.alive || sl.next != c.right) continue;
        if (sl.piece.size() != c.left_len || sr.piece.size() != c.right_len) continue;

        sl.piece.append(sr.piece);
        sr.alive = false;
        sl.next = sr.next;
        if (sl.next >= 0) {
            syms[static_cast<size_t>(sl.next)].prev = c.left;
        }
        try_push(sl.prev, c.left);
        try_push(c.left, sl.next);
    }

    for (int idx = 0; idx >= 0; idx = syms[static_cast<size_t>(idx)].next) {
        const auto& piece = syms[static_cast<size_t>(idx)].piece;
        auto it = token_to_id_.find(piece);
        if (it != token_to_id_.end()) {
            out.push_back(it->second);
        } else {
            encode_utf8_bytes(piece, out);
        }
    }
}

void Tokenizer::encode_unigram(const std::string& text, std::vector<int32_t>& out) const {
    const size_t n = text.size();
    if (n == 0) return;

    std::vector<float> best_score(n + 1, -1e30f);
    std::vector<int32_t> best_id(n + 1, -1);
    std::vector<size_t> best_prev(n + 1, 0);
    best_score[0] = 0.0f;

    for (size_t i = 0; i < n; ++i) {
        if (best_score[i] < -1e29f) continue;
        const size_t max_len = std::min<size_t>(32, n - i);
        bool matched_any = false;
        for (size_t len = 1; len <= max_len; ++len) {
            std::string sub = text.substr(i, len);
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
    std::string norm = use_sp_space_ ? replace_all(segment, " ", SP_SPACE) : segment;
    if (has_merges_) {
        encode_bpe(norm, out);
    } else {
        encode_unigram(norm, out);
    }
}

std::vector<int32_t> Tokenizer::encode(const std::string& text,
                                       bool add_bos,
                                       bool parse_special) const {
    std::vector<int32_t> out;
    if (add_bos && bos_id_ >= 0) {
        out.push_back(bos_id_);
    }
    if (text.empty()) return out;

    if (!parse_special || special_tokens_.empty()) {
        std::string s = add_space_prefix_ ? (" " + text) : text;
        encode_segment(s, out);
        return out;
    }

    size_t pos = 0;
    std::string pending;
    bool at_start = true;

    while (pos < text.size()) {
        int32_t matched_id = -1;
        size_t matched_len = 0;

        auto it = special_by_first_.find(text[pos]);
        if (it != special_by_first_.end()) {
            for (size_t sidx : it->second) {
                const auto& [st, sid] = special_tokens_[sidx];
                if (pos + st.size() <= text.size() &&
                    text.compare(pos, st.size(), st) == 0) {
                    matched_id = sid;
                    matched_len = st.size();
                    break; // sorted longest-first
                }
            }
        }

        if (matched_id >= 0) {
            if (!pending.empty()) {
                if (at_start && add_space_prefix_) pending.insert(0, " ");
                encode_segment(pending, out);
                pending.clear();
                at_start = false;
            }
            // Avoid duplicating <bos> if explicitly present at position 0
            if (!(matched_id == bos_id_ && out.size() == 1 && out[0] == bos_id_)) {
                out.push_back(matched_id);
            }
            pos += matched_len;
            at_start = false;
        } else {
            pending.push_back(text[pos++]);
        }
    }

    if (!pending.empty()) {
        if (at_start && add_space_prefix_) pending.insert(0, " ");
        encode_segment(pending, out);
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
            out += m.content;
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
