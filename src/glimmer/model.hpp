#pragma once

#include "../ik2/gguf_reader.hpp"

#include <cmath>
#include <string>
#include <vector>

namespace glimmer {

constexpr int width = 6656, ffn = 19968, head = 128, queries = 4096, vocab = 202048;
constexpr int layers = 52, taps = 5, window = 2048, batch = 16, group = 16, rank = 256;
constexpr int prefill = 128;
constexpr int mask_token = 201818, eos = 200001, eot = 200008;
constexpr float epsilon = 1e-5f, theta = 500000.f;
constexpr int tap_layers[taps] = {2, 14, 26, 38, 50};

struct Matrix {
    size_t offset;
    int cols, rows;
    bool host = false; // offset is relative to the pinned system memory buffer
    int type = 0;

    size_t block_bytes() const {
        int weights = 0, bytes = 0;
        if (!strata::block_geometry(type, weights, bytes) || weights != 256)
            throw std::logic_error("expected a 256-weight block type");
        return bytes;
    }
};

struct Placement {
    size_t source, offset, size;
    bool host;
};

struct Layer {
    Matrix q, k, v, out, gate, up, down, attn_gate;
    Matrix attn_norm, q_norm, k_norm, ffn_norm, post_attn, post_ffn;
    Matrix attn_conv, attn_base, ffn_conv, ffn_base;
    bool local;
    int capacity;
    size_t cache;
};

struct Layout {
    std::vector<Layer> blocks;
    Matrix embedding, output, norm, fc, enc_norm, selector, predecessor, successor;
    std::vector<Placement> placements;
    size_t cache_size = 0, device_size = 0, host_size = 0;
    float scale = 1, cap = 0;
    bool mixed = false; // has matrices other than Q4_K

    // Spill levels, cheapest first: 1 keeps the embedding in system memory, 2 adds the
    // draft's selector tables (both are read a few rows at a time), and every further
    // level moves the Q4_K matrices of one more target layer, which cross PCIe on each pass.
    static constexpr int max_spill = 2 + layers;

    Layout(const strata::GgufFile& file, bool draft, int context, int spill = 0) {
        const std::string arch = draft ? "dflash" : "muse-glimmer";
        auto meta = [&](const std::string& name) -> const strata::MetaValue& {
            auto* value = file.get(name);
            if (!value) throw std::runtime_error("missing " + name);
            return *value;
        };
        auto require = [&](const std::string& key, double value) {
            const auto& item = meta(key);
            if (!item.is_num() || item.num() != value) throw std::runtime_error("unsupported " + key);
        };
        if (meta("general.architecture").s != arch) throw std::runtime_error("expected " + arch);
        const auto key = arch + ".";
        const int count = draft ? taps : layers;
        const int kv = draft ? 1024 : 256;
        require(key + "block_count", count);
        require(key + "embedding_length", width);
        require(key + "feed_forward_length", ffn);
        require(key + "attention.head_count", queries / head);
        require(key + "attention.head_count_kv", kv / head);
        require(key + "attention.key_length", head);
        require(key + "attention.value_length", head);
        require(key + "attention.layer_norm_rms_epsilon", epsilon);
        require(key + "attention.sliding_window", window);
        require(key + "rope.freq_base", theta);
        require("tokenizer.ggml.eos_token_id", eos);
        require("tokenizer.ggml.eot_token_id", eot);
        const auto& pattern = meta(key + "attention.sliding_window_pattern");
        if (pattern.items.size() != size_t(count) || pattern.elem != strata::MetaType::BOOL)
            throw std::runtime_error("invalid sliding window pattern");
        bool host = false;
        auto tensor = [&](const std::string& name, int cols, int rows = 1, int type = 0, bool base = false) {
            const auto* t = file.find(name);
            std::vector<uint64_t> shape{uint64_t(cols)};
            if (base)
                shape.insert(shape.end(), {2, 2});
            else if (rows > 1)
                shape.push_back(rows);
            // Some converters pad every shape to four dimensions.
            auto actual = t ? t->shape : std::vector<uint64_t>{};
            while (actual.size() > shape.size() && actual.back() == 1) actual.pop_back();
            if (actual != shape) throw std::runtime_error("missing or misshapen tensor " + name);
#ifndef STRATA_USE_HIP
            // Mixed low-bit files: IQ3_S, Q5_K and Q6_K besides Q4_K.
            if (type == 12 && (t->type == 21 || (name != "token_embd.weight" && (t->type == 13 || t->type == 14))))
                type = t->type;
#endif
            int weights, block;
            if (t->type != uint32_t(type) || !strata::block_geometry(type, weights, block))
                throw std::runtime_error(std::string("unsupported type ") + t->type_name() + " for " + name);
            mixed |= type != 0 && type != 12 && type != 30;
            const size_t size = t->elements() / weights * block;
            const size_t bytes = file.file_size() - file.data_start();
            if ((file.data_start() + t->offset) % 4 || t->offset > bytes || size > bytes - t->offset)
                throw std::runtime_error("invalid tensor extent " + name);
            // Norms stay on the GPU even in a spilled layer.
            const bool away = host && type != 0;
            size_t& used = away ? host_size : device_size;
            const size_t offset = used;
            used += (size + 255) / 256 * 256;
            placements.push_back({t->offset, offset, size, away});
            return Matrix{offset, cols, rows, away, type};
        };
        norm = tensor("output_norm.weight", width);
        if (draft) {
            const auto& causal = meta("dflash.attention.causal");
            if (causal.type != strata::MetaType::BOOL || causal.u)
                throw std::runtime_error("expected non-causal draft attention");
            require("tokenizer.ggml.mask_token_id", mask_token);
            require("dflash.block_size", batch);
            require("dflash.conv_group_size", group);
            require("dflash.conv_kernel_size", 2);
            require("dflash.selector_rank", rank);
            require("dflash.selector_top_k", 16);
            const auto& ids = meta("dflash.target_layers").items;
            if (ids.size() != taps) throw std::runtime_error("wrong draft layer count");
            for (int i = 0; i < taps; ++i)
                if (ids[i].num() != tap_layers[i]) throw std::runtime_error("wrong draft target layer");
            fc = tensor("fc.weight", taps * width, width, 12);
            enc_norm = tensor("enc.output_norm.weight", width);
            selector = tensor("selector_hidden.weight", width, rank, 30);
            host = spill >= 2;
            predecessor = tensor("selector_predecessor.weight", rank, vocab, 30);
            successor = tensor("selector_successor.weight", rank, vocab, 30);
            host = false;
        } else {
            // Third-party conversions omit these when they match the defaults.
            // The tensor shapes below still verify the vocabulary size.
            for (auto [name, value] : {std::pair<const char*, double>{"rope.freq_base_swa", theta},
                                       {"rope.dimension_count", head},
                                       {"vocab_size", vocab}})
                if (file.get(key + name)) require(key + name, value);
            scale = meta(key + "logit_scale").num();
            cap = meta(key + "final_logit_softcapping").num();
            if (!(scale > 0 && cap > 0 && std::isfinite(scale) && std::isfinite(cap)))
                throw std::runtime_error("invalid logit scaling");
            host = spill >= 1;
            embedding = tensor("token_embd.weight", width, vocab, 12);
            host = false;
            output = tensor("output.weight", width, vocab, 12);
        }
        for (int i = 0; i < count; ++i) {
            const auto prefix = "blk." + std::to_string(i) + ".";
            Layer l{};
            host = !draft && i >= count - (spill - 2);
            l.local = pattern.items[i].u;
            if (l.local != (draft || i % 4 != 3)) throw std::runtime_error("unexpected " + prefix + "window");
            // Leave room for a full prompt chunk without evicting any committed prefix.
            l.capacity = l.local ? window + prefill : context;
            l.cache = cache_size;
            cache_size += size_t(2) * kv * l.capacity;
            l.q = tensor(prefix + "attn_q.weight", width, queries, 12);
            l.k = tensor(prefix + "attn_k.weight", width, kv, 12);
            l.v = tensor(prefix + "attn_v.weight", width, kv, 12);
            l.out = tensor(prefix + "attn_output.weight", queries, width, 12);
            l.gate = tensor(prefix + "ffn_gate.weight", width, ffn, 12);
            l.up = tensor(prefix + "ffn_up.weight", width, ffn, 12);
            l.down = tensor(prefix + "ffn_down.weight", ffn, width, 12);
            l.attn_norm = tensor(prefix + "attn_norm.weight", width);
            l.q_norm = tensor(prefix + "attn_q_norm.weight", head);
            l.k_norm = tensor(prefix + "attn_k_norm.weight", head);
            l.ffn_norm = tensor(prefix + "ffn_norm.weight", width);
            if (draft) {
                l.attn_conv = tensor(prefix + "attn_conv_proj.weight", width, 4 * width / group, 30);
                l.ffn_conv = tensor(prefix + "ffn_conv_proj.weight", width, 4 * width / group, 30);
                l.attn_base = tensor(prefix + "attn_conv_base", width, 1, 0, true);
                l.ffn_base = tensor(prefix + "ffn_conv_base", width, 1, 0, true);
            } else {
                l.attn_gate = tensor(prefix + "attn_gate.weight", width, queries, 12);
                l.post_attn = tensor(prefix + "post_attention_norm.weight", width);
                l.post_ffn = tensor(prefix + "post_ffw_norm.weight", width);
            }
            blocks.push_back(l);
        }
    }
};

} // namespace glimmer
