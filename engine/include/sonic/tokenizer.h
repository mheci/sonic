#pragma once

#include "sonic/gguf.h"
#include "sonic/json.h"
#include "sonic/types.h"

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace sonic {

struct ChatMessage {
    std::string role;    // "system", "developer", "user", "assistant", "tool"
    std::string content;
    std::string tool_name;
    std::string tool_call_id;
    int num_images = 0;
    int num_audios = 0;
};

enum class ChatTemplateKind {
    GEMMA4,
    GEMMA2,
    CHATML,
    LLAMA3,
    MUSE_GLIMMER,
    RAW,
};

class Tokenizer {
public:
    Tokenizer() = default;

    Status load_from_gguf(const GGUFFile& gguf);
    Status load_from_tokenizer_json(const std::string& path);

    bool is_loaded() const { return !vocab_.empty(); }
    size_t vocab_size() const { return vocab_.size(); }

    int32_t bos_id() const { return bos_id_; }
    int32_t eos_id() const { return eos_id_; }
    int32_t unk_id() const { return unk_id_; }
    int32_t pad_id() const { return pad_id_; }
    int32_t eot_id() const { return eot_id_; }
    int32_t image_token_id() const { return image_id_; }
    int32_t audio_token_id() const { return audio_id_; }
    int32_t boi_token_id() const { return boi_id_; }
    int32_t eoi_token_id() const { return eoi_id_; }
    int32_t boa_token_id() const { return boa_id_; }
    int32_t eoa_token_id() const { return eoa_id_; }
    bool add_bos_default() const { return add_bos_; }
    ChatTemplateKind template_kind() const { return template_kind_; }

    bool is_eos(int32_t id) const;
    bool is_special(int32_t id) const;

    std::vector<int32_t> encode(const std::string& text,
                                bool add_bos = true,
                                bool parse_special = true) const;

    std::string decode_token(int32_t id, bool skip_special = false) const;
    std::string decode(const std::vector<int32_t>& ids, bool skip_special = true) const;

    std::string format_chat(const std::vector<ChatMessage>& messages,
                            const std::string& tools_json = "",
                            bool add_generation_prompt = true,
                            bool enable_thinking = false) const;

private:
    void build_indices();
    void encode_segment(const std::string& segment, std::vector<int32_t>& out) const;
    void encode_bpe(const std::string& text, std::vector<int32_t>& out) const;
    void encode_unigram(const std::string& text, std::vector<int32_t>& out) const;
    void encode_utf8_bytes(const std::string& piece, std::vector<int32_t>& out) const;

    struct MergeSlot {
        uint64_t h1 = 0;
        uint64_t h2 = 0;
        int32_t  rank = -1;
    };

    int32_t find_merge_rank(std::string_view left, std::string_view right) const;

    std::string model_type_;
    std::string pre_type_;
    std::vector<std::string> vocab_;
    std::vector<float> scores_;
    std::vector<int32_t> token_types_; // 1=normal, 2=unk, 3=control, 4=user_defined, 6=byte

    std::unordered_map<std::string, int32_t> token_to_id_;
    std::vector<MergeSlot> merge_table_;
    size_t merge_mask_ = 0;
    bool has_merges_ = false;
    int32_t byte_tokens_[256] = {};

    // Special tokens sorted longest-first for greedy matching
    std::vector<std::pair<std::string, int32_t>> special_tokens_;
    std::unordered_map<char, std::vector<size_t>> special_by_first_;

    int32_t bos_id_ = 2;
    int32_t eos_id_ = 1;
    int32_t unk_id_ = 3;
    int32_t pad_id_ = 0;
    int32_t eot_id_ = -1;
    int32_t image_id_ = -1;
    int32_t audio_id_ = -1;
    int32_t boi_id_ = -1;
    int32_t eoi_id_ = -1;
    int32_t boa_id_ = -1;
    int32_t eoa_id_ = -1;
    bool add_bos_ = true;
    bool add_space_prefix_ = false;
    bool use_sp_space_ = true; // Use U+2581 '▁' for space
    bool use_gpt2_bytes_ = false;
    ChatTemplateKind template_kind_ = ChatTemplateKind::GEMMA4;
};

} // namespace sonic
