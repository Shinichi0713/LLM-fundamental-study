#pragma once

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace mha {

namespace detail {

inline std::string shape_to_string(const std::vector<std::size_t>& shape) {
    std::string s = "(";
    for (std::size_t i = 0; i < shape.size(); ++i) {
        if (i > 0) s += ", ";
        s += std::to_string(shape[i]);
    }
    s += ")";
    return s;
}

inline std::size_t numel(const std::vector<std::size_t>& shape) {
    if (shape.empty()) return 0;
    std::size_t n = 1;
    for (std::size_t d : shape) n *= d;
    return n;
}

}  // namespace detail

// A lightweight, owning N-dimensional tensor with contiguous row-major storage.
// Designed for clarity and correctness rather than maximum performance.
template <typename T = float>
class Tensor {
public:
    Tensor() = default;

    explicit Tensor(std::vector<std::size_t> shape, T fill_value = T(0))
        : shape_(std::move(shape)), data_(detail::numel(shape_), fill_value) {}

    Tensor(std::vector<std::size_t> shape, std::vector<T> data)
        : shape_(std::move(shape)), data_(std::move(data)) {
        if (data_.size() != detail::numel(shape_)) {
            throw std::invalid_argument("Tensor: data size does not match shape " +
                                        detail::shape_to_string(shape_));
        }
    }

    static Tensor zeros(const std::vector<std::size_t>& shape) {
        return Tensor(shape, T(0));
    }

    static Tensor ones(const std::vector<std::size_t>& shape) {
        return Tensor(shape, T(1));
    }

    // Creates a tensor filled with values from a normal distribution.
    static Tensor randn(const std::vector<std::size_t>& shape, T mean = T(0), T stddev = T(1),
                        std::mt19937* rng = nullptr) {
        Tensor t(shape, T(0));
        std::mt19937 local_rng(42);
        std::mt19937& gen = rng ? *rng : local_rng;
        std::normal_distribution<T> dist(mean, stddev);
        for (auto& v : t.data_) v = dist(gen);
        return t;
    }

    const std::vector<std::size_t>& shape() const { return shape_; }
    std::size_t ndim() const { return shape_.size(); }
    std::size_t size() const { return data_.size(); }
    bool empty() const { return data_.empty(); }

    std::size_t dim(std::size_t i) const {
        if (i >= shape_.size()) {
            throw std::out_of_range("Tensor::dim: index out of range");
        }
        return shape_[i];
    }

    T* data() { return data_.data(); }
    const T* data() const { return data_.data(); }

    std::vector<T>& storage() { return data_; }
    const std::vector<T>& storage() const { return data_; }

    void fill(T value) { std::fill(data_.begin(), data_.end(), value); }

    void reshape(const std::vector<std::size_t>& new_shape) {
        if (detail::numel(new_shape) != data_.size()) {
            throw std::invalid_argument("Tensor::reshape: element count mismatch (" +
                                        std::to_string(data_.size()) + " vs " +
                                        std::to_string(detail::numel(new_shape)) + ")");
        }
        shape_ = new_shape;
    }

    // Unchecked element access for 2D tensor [i, j].
    T& at2(std::size_t i, std::size_t j) {
        return data_[i * shape_[1] + j];
    }
    const T& at2(std::size_t i, std::size_t j) const {
        return data_[i * shape_[1] + j];
    }

    // Unchecked element access for 3D tensor [i, j, k].
    T& at3(std::size_t i, std::size_t j, std::size_t k) {
        return data_[(i * shape_[1] + j) * shape_[2] + k];
    }
    const T& at3(std::size_t i, std::size_t j, std::size_t k) const {
        return data_[(i * shape_[1] + j) * shape_[2] + k];
    }

    // Unchecked element access for 4D tensor [i, j, k, l].
    T& at4(std::size_t i, std::size_t j, std::size_t k, std::size_t l) {
        return data_[((i * shape_[1] + j) * shape_[2] + k) * shape_[3] + l];
    }
    const T& at4(std::size_t i, std::size_t j, std::size_t k, std::size_t l) const {
        return data_[((i * shape_[1] + j) * shape_[2] + k) * shape_[3] + l];
    }

    bool shape_equals(const std::vector<std::size_t>& other) const {
        return shape_ == other;
    }

    // Prints a compact summary (shape and a few values) for debugging.
    void print_summary(const std::string& name = "Tensor", std::size_t max_values = 10) const {
        std::cout << name << " shape=" << detail::shape_to_string(shape_) << " data=[";
        const std::size_t n = std::min(max_values, data_.size());
        for (std::size_t i = 0; i < n; ++i) {
            if (i > 0) std::cout << ", ";
            std::cout << data_[i];
        }
        if (data_.size() > n) std::cout << ", ...";
        std::cout << "]\n";
    }

private:
    std::vector<std::size_t> shape_;
    std::vector<T> data_;
};

enum class MaskType {
    None,      // No masking.
    Bool,      // true values are masked (disallowed).
    Additive   // Added to scores directly (use -inf for masked positions).
};

// Optional attention mask. Supports shapes that broadcast to (batch, heads, seq_q, seq_k):
//   (seq_q, seq_k), (1, 1, seq_q, seq_k), (batch, 1, seq_q, seq_k), (batch, heads, seq_q, seq_k).
template <typename T = float>
struct AttentionMask {
    Tensor<T> values;
    MaskType type = MaskType::None;

    AttentionMask() = default;
    AttentionMask(Tensor<T> v, MaskType t) : values(std::move(v)), type(t) {}

    bool empty() const { return type == MaskType::None || values.empty(); }
};

// Creates a causal (look-ahead) mask of shape (1, 1, seq_len, seq_len).
// Masked positions (future tokens) are true.
template <typename T = float>
inline AttentionMask<T> make_causal_mask(std::size_t seq_len) {
    Tensor<T> m({1, 1, seq_len, seq_len}, T(0));
    for (std::size_t i = 0; i < seq_len; ++i) {
        for (std::size_t j = 0; j < seq_len; ++j) {
            m.at4(0, 0, i, j) = (j > i) ? T(1) : T(0);
        }
    }
    return AttentionMask<T>(std::move(m), MaskType::Bool);
}

// Creates a padding mask from a boolean/0-1 sequence mask.
// valid_tokens has shape (batch, seq_k) where 1/true means valid and 0 means padding.
// Returns a mask of shape (batch, 1, 1, seq_k) with true at padding positions.
template <typename T = float>
inline AttentionMask<T> make_padding_mask(const std::vector<std::uint8_t>& valid_tokens,
                                          std::size_t batch, std::size_t seq_k) {
    if (valid_tokens.size() != batch * seq_k) {
        throw std::invalid_argument("make_padding_mask: valid_tokens size mismatch");
    }
    Tensor<T> m({batch, 1, 1, seq_k}, T(0));
    for (std::size_t b = 0; b < batch; ++b) {
        for (std::size_t j = 0; j < seq_k; ++j) {
            const bool valid = valid_tokens[b * seq_k + j] != 0;
            m.at4(b, 0, 0, j) = valid ? T(0) : T(1);
        }
    }
    return AttentionMask<T>(std::move(m), MaskType::Bool);
}

namespace detail {

template <typename T>
inline void validate_shape(const Tensor<T>& t, const std::vector<std::size_t>& expected_ndim_options,
                           const std::string& name) {
    for (std::size_t n : expected_ndim_options) {
        if (t.ndim() == n) return;
    }
    std::string opts;
    for (std::size_t i = 0; i < expected_ndim_options.size(); ++i) {
        if (i > 0) opts += " or ";
        opts += std::to_string(expected_ndim_options[i]);
    }
    throw std::invalid_argument(name + ": expected ndim " + opts + ", got " +
                                std::to_string(t.ndim()) + " with shape " +
                                shape_to_string(t.shape()));
}

template <typename T>
inline std::size_t broadcast_index(const Tensor<T>& mask, std::size_t b, std::size_t h,
                                   std::size_t q, std::size_t k,
                                   std::size_t batch, std::size_t heads,
                                   std::size_t seq_q, std::size_t seq_k) {
    // Supports 2D (seq_q, seq_k), 3D (batch, seq_q, seq_k) and 4D masks.
    const auto& ms = mask.shape();
    if (ms.size() == 2) {
        if (ms[0] != seq_q || ms[1] != seq_k) {
            throw std::invalid_argument("Mask shape " + shape_to_string(ms) +
                                        " is not broadcastable to (B,H,Sq,Sk)=(" +
                                        std::to_string(batch) + "," + std::to_string(heads) + "," +
                                        std::to_string(seq_q) + "," + std::to_string(seq_k) + ")");
        }
        return q * ms[1] + k;
    }
    if (ms.size() == 3) {
        const std::size_t mb = (ms[0] == batch) ? b : 0;
        if ((ms[0] != batch && ms[0] != 1) || ms[1] != seq_q || ms[2] != seq_k) {
            throw std::invalid_argument("Mask shape " + shape_to_string(ms) +
                                        " is not broadcastable to (B,H,Sq,Sk)");
        }
        return (mb * ms[1] + q) * ms[2] + k;
    }
    if (ms.size() == 4) {
        const std::size_t mb = (ms[0] == batch) ? b : 0;
        const std::size_t mh = (ms[1] == heads) ? h : 0;
        const std::size_t mq = (ms[2] == seq_q) ? q : 0;
        const std::size_t mk = (ms[3] == seq_k) ? k : 0;
        if ((ms[0] != batch && ms[0] != 1) ||
            (ms[1] != heads && ms[1] != 1) ||
            (ms[2] != seq_q && ms[2] != 1) ||
            (ms[3] != seq_k && ms[3] != 1)) {
            throw std::invalid_argument("Mask shape " + shape_to_string(ms) +
                                        " is not broadcastable to (B,H,Sq,Sk)=(" +
                                        std::to_string(batch) + "," + std::to_string(heads) + "," +
                                        std::to_string(seq_q) + "," + std::to_string(seq_k) + ")");
        }
        return ((mb * ms[1] + mh) * ms[2] + mq) * ms[3] + mk;
    }
    throw std::invalid_argument("Mask must be 2D, 3D, or 4D, got shape " + shape_to_string(ms));
}

template <typename T>
inline bool is_masked(const AttentionMask<T>& mask, std::size_t b, std::size_t h,
                      std::size_t q, std::size_t k,
                      std::size_t batch, std::size_t heads,
                      std::size_t seq_q, std::size_t seq_k) {
    const std::size_t idx = broadcast_index(mask.values, b, h, q, k, batch, heads, seq_q, seq_k);
    const T v = mask.values.data()[idx];
    if (mask.type == MaskType::Bool) {
        return v != T(0);
    }
    // Additive: treat very negative values as masked for the purpose of "all masked" checks.
    // Actual addition is handled separately.
    return false;
}

template <typename T>
inline T mask_additive_value(const AttentionMask<T>& mask, std::size_t b, std::size_t h,
                             std::size_t q, std::size_t k,
                             std::size_t batch, std::size_t heads,
                             std::size_t seq_q, std::size_t seq_k) {
    const std::size_t idx = broadcast_index(mask.values, b, h, q, k, batch, heads, seq_q, seq_k);
    return mask.values.data()[idx];
}

}  // namespace detail

// Applies softmax over the last dimension of a 4D tensor (B, H, Sq, Sk) in-place.
// Uses the max-subtraction trick for numerical stability.
// If a row is fully masked (all -inf), outputs zeros for that row.
template <typename T = float>
inline void softmax_last_dim_4d(Tensor<T>& scores) {
    detail::validate_shape(scores, {4}, "softmax_last_dim_4d input");
    const std::size_t B = scores.dim(0);
    const std::size_t H = scores.dim(1);
    const std::size_t Sq = scores.dim(2);
    const std::size_t Sk = scores.dim(3);

    for (std::size_t b = 0; b < B; ++b) {
        for (std::size_t h = 0; h < H; ++h) {
            for (std::size_t q = 0; q < Sq; ++q) {
                T max_val = -std::numeric_limits<T>::infinity();
                for (std::size_t k = 0; k < Sk; ++k) {
                    const T v = scores.at4(b, h, q, k);
                    if (v > max_val) max_val = v;
                }

                T sum = T(0);
                if (std::isfinite(max_val)) {
                    for (std::size_t k = 0; k < Sk; ++k) {
                        const T e = std::exp(scores.at4(b, h, q, k) - max_val);
                        scores.at4(b, h, q, k) = e;
                        sum += e;
                    }
                    if (sum > T(0)) {
                        const T inv_sum = T(1) / sum;
                        for (std::size_t k = 0; k < Sk; ++k) {
                            scores.at4(b, h, q, k) *= inv_sum;
                        }
                    } else {
                        // Degenerate case: fall back to uniform.
                        const T uniform = T(1) / static_cast<T>(Sk);
                        for (std::size_t k = 0; k < Sk; ++k) {
                            scores.at4(b, h, q, k) = uniform;
                        }
                    }
                } else {
                    // All positions were -inf (fully masked row): produce zeros.
                    for (std::size_t k = 0; k < Sk; ++k) {
                        scores.at4(b, h, q, k) = T(0);
                    }
                }
            }
        }
    }
}

// Batched matrix multiplication for 4D tensors.
// A: (B, H, M, K), Bm: (B, H, K, N) -> C: (B, H, M, N)
template <typename T = float>
inline Tensor<T> matmul_4d(const Tensor<T>& A, const Tensor<T>& Bm) {
    detail::validate_shape(A, {4}, "matmul_4d A");
    detail::validate_shape(Bm, {4}, "matmul_4d B");
    const std::size_t B = A.dim(0);
    const std::size_t H = A.dim(1);
    const std::size_t M = A.dim(2);
    const std::size_t K = A.dim(3);
    if (Bm.dim(0) != B || Bm.dim(1) != H || Bm.dim(2) != K) {
        throw std::invalid_argument("matmul_4d: shape mismatch A=" + detail::shape_to_string(A.shape()) +
                                    " B=" + detail::shape_to_string(Bm.shape()));
    }
    const std::size_t N = Bm.dim(3);

    Tensor<T> C({B, H, M, N}, T(0));
    for (std::size_t b = 0; b < B; ++b) {
        for (std::size_t h = 0; h < H; ++h) {
            for (std::size_t i = 0; i < M; ++i) {
                const std::size_t c_base = ((b * H + h) * M + i) * N;
                for (std::size_t k = 0; k < K; ++k) {
                    const T a = A.at4(b, h, i, k);
                    if (a == T(0)) continue;
                    const std::size_t b_base = ((b * H + h) * K + k) * N;
                    for (std::size_t j = 0; j < N; ++j) {
                        C.data()[c_base + j] += a * Bm.data()[b_base + j];
                    }
                }
            }
        }
    }
    return C;
}

// Transposes the last two dimensions of a 4D tensor: (B, H, S, D) -> (B, H, D, S).
template <typename T = float>
inline Tensor<T> transpose_last2_4d(const Tensor<T>& x) {
    detail::validate_shape(x, {4}, "transpose_last2_4d input");
    const std::size_t B = x.dim(0);
    const std::size_t H = x.dim(1);
    const std::size_t S = x.dim(2);
    const std::size_t D = x.dim(3);
    Tensor<T> out({B, H, D, S}, T(0));
    for (std::size_t b = 0; b < B; ++b) {
        for (std::size_t h = 0; h < H; ++h) {
            for (std::size_t s = 0; s < S; ++s) {
                for (std::size_t d = 0; d < D; ++d) {
                    out.at4(b, h, d, s) = x.at4(b, h, s, d);
                }
            }
        }
    }
    return out;
}

// Applies an attention mask to a scores tensor (B, H, Sq, Sk) in-place.
template <typename T = float>
inline void apply_mask_4d(Tensor<T>& scores, const AttentionMask<T>& mask) {
    if (mask.empty()) return;
    detail::validate_shape(scores, {4}, "apply_mask_4d scores");
    const std::size_t B = scores.dim(0);
    const std::size_t H = scores.dim(1);
    const std::size_t Sq = scores.dim(2);
    const std::size_t Sk = scores.dim(3);

    // Validate broadcastability once by probing.
    (void)detail::broadcast_index(mask.values, 0, 0, 0, 0, B, H, Sq, Sk);

    const T neg_inf = -std::numeric_limits<T>::infinity();
    for (std::size_t b = 0; b < B; ++b) {
        for (std::size_t h = 0; h < H; ++h) {
            for (std::size_t q = 0; q < Sq; ++q) {
                for (std::size_t k = 0; k < Sk; ++k) {
                    if (mask.type == MaskType::Bool) {
                        if (detail::is_masked(mask, b, h, q, k, B, H, Sq, Sk)) {
                            scores.at4(b, h, q, k) = neg_inf;
                        }
                    } else if (mask.type == MaskType::Additive) {
                        scores.at4(b, h, q, k) += detail::mask_additive_value(mask, b, h, q, k, B, H, Sq, Sk);
                    }
                }
            }
        }
    }
}

// Scales all elements of a tensor in-place.
template <typename T = float>
inline void scale_inplace(Tensor<T>& t, T factor) {
    for (auto& v : t.storage()) v *= factor;
}

// Adds two tensors elementwise. Shapes must match exactly.
template <typename T = float>
inline Tensor<T> add(const Tensor<T>& a, const Tensor<T>& b) {
    if (a.shape() != b.shape()) {
        throw std::invalid_argument("add: shape mismatch " + detail::shape_to_string(a.shape()) +
                                    " vs " + detail::shape_to_string(b.shape()));
    }
    Tensor<T> out(a.shape(), T(0));
    for (std::size_t i = 0; i < a.size(); ++i) out.data()[i] = a.data()[i] + b.data()[i];
    return out;
}namespace detail {

template <typename T>
inline void xavier_uniform_init(std::vector<T>& data, std::size_t fan_in, std::size_t fan_out,
                                std::mt19937& rng) {
    const T limit = std::sqrt(T(6) / static_cast<T>(fan_in + fan_out));
    std::uniform_real_distribution<T> dist(-limit, limit);
    for (auto& v : data) v = dist(rng);
}

}  // namespace detail

// Fully-connected linear layer: y = x * W^T + b
// Weight shape: (out_features, in_features)
// Bias shape:   (out_features)
// Input:  (N, in_features) or (B, S, in_features)
// Output: (N, out_features) or (B, S, out_features)
template <typename T = float>
class Linear {
public:
    Linear() = default;

    Linear(std::size_t in_features, std::size_t out_features, bool use_bias = true, std::uint32_t seed = 42)
        : in_features_(in_features),
          out_features_(out_features),
          use_bias_(use_bias),
          weight_({out_features, in_features}, T(0)),
          bias_({out_features}, T(0)) {
        if (in_features == 0 || out_features == 0) {
            throw std::invalid_argument("Linear: in_features and out_features must be > 0");
        }
        std::mt19937 rng(seed);
        detail::xavier_uniform_init(weight_.storage(), in_features_, out_features_, rng);
        if (use_bias_) {
            // Small uniform bias init (common practice; PyTorch uses uniform(-bound, bound)).
            const T bound = T(1) / std::sqrt(static_cast<T>(in_features_));
            std::uniform_real_distribution<T> dist(-bound, bound);
            for (auto& v : bias_.storage()) v = dist(rng);
        } else {
            bias_.fill(T(0));
        }
    }

    // Loads external weights/bias. Weight must be (out_features, in_features).
    // Bias must be (out_features) when use_bias is true; ignored/empty otherwise.
    void load_weights(const Tensor<T>& weight, const Tensor<T>& bias = Tensor<T>()) {
        if (weight.ndim() != 2 || weight.dim(0) != out_features_ || weight.dim(1) != in_features_) {
            throw std::invalid_argument("Linear::load_weights: weight shape mismatch, expected (" +
                                        std::to_string(out_features_) + ", " + std::to_string(in_features_) +
                                        ") got " + detail::shape_to_string(weight.shape()));
        }
        weight_ = weight;
        if (use_bias_) {
            if (bias.ndim() != 1 || bias.dim(0) != out_features_) {
                throw std::invalid_argument("Linear::load_weights: bias shape mismatch, expected (" +
                                            std::to_string(out_features_) + ") got " +
                                            detail::shape_to_string(bias.shape()));
            }
            bias_ = bias;
        }
    }

    // Forward for 2D input (N, in_features).
    Tensor<T> forward_2d(const Tensor<T>& input) const {
        detail::validate_shape(input, {2}, "Linear::forward_2d input");
        if (input.dim(1) != in_features_) {
            throw std::invalid_argument("Linear::forward_2d: input feature dim mismatch, expected " +
                                        std::to_string(in_features_) + " got " +
                                        std::to_string(input.dim(1)));
        }
        const std::size_t N = input.dim(0);
        Tensor<T> out({N, out_features_}, T(0));

        for (std::size_t n = 0; n < N; ++n) {
            for (std::size_t o = 0; o < out_features_; ++o) {
                T sum = use_bias_ ? bias_.data()[o] : T(0);
                const std::size_t w_row = o * in_features_;
                const std::size_t x_row = n * in_features_;
                for (std::size_t i = 0; i < in_features_; ++i) {
                    sum += weight_.data()[w_row + i] * input.data()[x_row + i];
                }
                out.at2(n, o) = sum;
            }
        }
        return out;
    }

    // Forward for 3D input (B, S, in_features).
    Tensor<T> forward(const Tensor<T>& input) const {
        if (input.ndim() == 2) return forward_2d(input);
        detail::validate_shape(input, {3}, "Linear::forward input");
        if (input.dim(2) != in_features_) {
            throw std::invalid_argument("Linear::forward: input feature dim mismatch, expected " +
                                        std::to_string(in_features_) + " got " +
                                        std::to_string(input.dim(2)));
        }
        const std::size_t B = input.dim(0);
        const std::size_t S = input.dim(1);
        Tensor<T> out({B, S, out_features_}, T(0));

        for (std::size_t b = 0; b < B; ++b) {
            for (std::size_t s = 0; s < S; ++s) {
                for (std::size_t o = 0; o < out_features_; ++o) {
                    T sum = use_bias_ ? bias_.data()[o] : T(0);
                    const std::size_t w_row = o * in_features_;
                    const std::size_t x_base = (b * S + s) * in_features_;
                    for (std::size_t i = 0; i < in_features_; ++i) {
                        sum += weight_.data()[w_row + i] * input.data()[x_base + i];
                    }
                    out.data()[(b * S + s) * out_features_ + o] = sum;
                }
            }
        }
        return out;
    }

    std::size_t in_features() const { return in_features_; }
    std::size_t out_features() const { return out_features_; }
    bool use_bias() const { return use_bias_; }

    const Tensor<T>& weight() const { return weight_; }
    Tensor<T>& weight() { return weight_; }
    const Tensor<T>& bias() const { return bias_; }
    Tensor<T>& bias() { return bias_; }

private:
    std::size_t in_features_ = 0;
    std::size_t out_features_ = 0;
    bool use_bias_ = true;
    Tensor<T> weight_;
    Tensor<T> bias_;
};

// Splits (B, S, E) into (B, H, S, D) where E = H * D.
template <typename T = float>
inline Tensor<T> split_heads(const Tensor<T>& x, std::size_t num_heads) {
    detail::validate_shape(x, {3}, "split_heads input");
    const std::size_t B = x.dim(0);
    const std::size_t S = x.dim(1);
    const std::size_t E = x.dim(2);
    if (num_heads == 0 || E % num_heads != 0) {
        throw std::invalid_argument("split_heads: embed_dim (" + std::to_string(E) +
                                    ") must be divisible by num_heads (" + std::to_string(num_heads) + ")");
    }
    const std::size_t D = E / num_heads;
    Tensor<T> out({B, num_heads, S, D}, T(0));

    for (std::size_t b = 0; b < B; ++b) {
        for (std::size_t s = 0; s < S; ++s) {
            for (std::size_t h = 0; h < num_heads; ++h) {
                const std::size_t src_base = (b * S + s) * E + h * D;
                const std::size_t dst_base = ((b * num_heads + h) * S + s) * D;
                for (std::size_t d = 0; d < D; ++d) {
                    out.data()[dst_base + d] = x.data()[src_base + d];
                }
            }
        }
    }
    return out;
}

// Combines (B, H, S, D) into (B, S, H * D).
template <typename T = float>
inline Tensor<T> combine_heads(const Tensor<T>& x) {
    detail::validate_shape(x, {4}, "combine_heads input");
    const std::size_t B = x.dim(0);
    const std::size_t H = x.dim(1);
    const std::size_t S = x.dim(2);
    const std::size_t D = x.dim(3);
    const std::size_t E = H * D;
    Tensor<T> out({B, S, E}, T(0));

    for (std::size_t b = 0; b < B; ++b) {
        for (std::size_t s = 0; s < S; ++s) {
            for (std::size_t h = 0; h < H; ++h) {
                const std::size_t src_base = ((b * H + h) * S + s) * D;
                const std::size_t dst_base = (b * S + s) * E + h * D;
                for (std::size_t d = 0; d < D; ++d) {
                    out.data()[dst_base + d] = x.data()[src_base + d];
                }
            }
        }
    }
    return out;
}

// Applies dropout to a tensor in-place during training.
// Each element is zeroed with probability `dropout_prob` and the remaining
// elements are scaled by 1 / (1 - dropout_prob) (inverted dropout).
template <typename T = float>
inline void dropout_inplace(Tensor<T>& x, T dropout_prob, bool training, std::mt19937& rng) {
    if (!training || dropout_prob <= T(0)) return;
    if (dropout_prob >= T(1)) {
        x.fill(T(0));
        return;
    }
    std::bernoulli_distribution keep_dist(static_cast<double>(T(1) - dropout_prob));
    const T scale = T(1) / (T(1) - dropout_prob);
    for (auto& v : x.storage()) {
        v = keep_dist(rng) ? (v * scale) : T(0);
    }
}

// Result of a scaled dot-product attention computation.
template <typename T = float>
struct AttentionOutput {
    Tensor<T> context;   // (B, H, Sq, D)
    Tensor<T> weights;   // (B, H, Sq, Sk)
    Tensor<T> scores;    // (B, H, Sq, Sk), pre-softmax (after mask/scale), useful for debugging
};

// Scaled dot-product attention:
//
//   scores  = (Q * K^T) / sqrt(d_k)
//   weights = softmax(scores + mask)
//   context = weights * V
//
// Q: (B, H, Sq, D)
// K: (B, H, Sk, D)
// V: (B, H, Sk, Dv)
// mask: optional, broadcastable to (B, H, Sq, Sk)
template <typename T = float>
inline AttentionOutput<T> scaled_dot_product_attention(
    const Tensor<T>& query,
    const Tensor<T>& key,
    const Tensor<T>& value,
    const AttentionMask<T>& mask = AttentionMask<T>(),
    T dropout_prob = T(0),
    bool training = false,
    std::mt19937* rng = nullptr) {

    detail::validate_shape(query, {4}, "scaled_dot_product_attention query");
    detail::validate_shape(key, {4}, "scaled_dot_product_attention key");
    detail::validate_shape(value, {4}, "scaled_dot_product_attention value");

    const std::size_t B = query.dim(0);
    const std::size_t H = query.dim(1);
    const std::size_t D = query.dim(3);

    if (key.dim(0) != B || key.dim(1) != H || key.dim(3) != D) {
        throw std::invalid_argument("scaled_dot_product_attention: query/key shape mismatch Q=" +
                                    detail::shape_to_string(query.shape()) + " K=" +
                                    detail::shape_to_string(key.shape()));
    }
    const std::size_t Sk = key.dim(2);

    if (value.dim(0) != B || value.dim(1) != H || value.dim(2) != Sk) {
        throw std::invalid_argument("scaled_dot_product_attention: key/value shape mismatch K=" +
                                    detail::shape_to_string(key.shape()) + " V=" +
                                    detail::shape_to_string(value.shape()));
    }
    if (value.dim(3) == 0) {
        throw std::invalid_argument("scaled_dot_product_attention: value head_dim must be > 0");
    }

    if (dropout_prob < T(0) || dropout_prob >= T(1)) {
        throw std::invalid_argument("scaled_dot_product_attention: dropout_prob must be in [0, 1)");
    }

    // (B, H, D, Sk)
    Tensor<T> key_t = transpose_last2_4d(key);

    // (B, H, Sq, Sk)
    Tensor<T> scores = matmul_4d(query, key_t);

    const T scale = T(1) / std::sqrt(static_cast<T>(D));
    scale_inplace(scores, scale);

    apply_mask_4d(scores, mask);

    // Keep a copy of pre-softmax scores for inspection.
    Tensor<T> pre_softmax_scores = scores;

    softmax_last_dim_4d(scores);  // scores now holds attention weights

    // Optional dropout on attention weights.
    if (training && dropout_prob > T(0)) {
        std::mt19937 local_rng(42);
        std::mt19937& gen = rng ? *rng : local_rng;
        dropout_inplace(scores, dropout_prob, true, gen);
    }

    // (B, H, Sq, Dv)
    Tensor<T> context = matmul_4d(scores, value);

    AttentionOutput<T> out;
    out.context = std::move(context);
    out.weights = std::move(scores);
    out.scores = std::move(pre_softmax_scores);
    return out;
}

// Configuration for MultiHeadAttention.
template <typename T = float>
struct MultiHeadAttentionConfig {
    std::size_t embed_dim = 0;       // Model dimension (d_model)
    std::size_t num_heads = 1;       // Number of attention heads (h)
    std::size_t kv_embed_dim = 0;    // Key/value embedding dim; defaults to embed_dim when 0
    bool bias = true;                // Whether linear projections use bias
    T dropout = T(0);                // Dropout probability on attention weights
    std::uint32_t seed = 42;         // RNG seed for initialization / dropout

    std::size_t head_dim() const {
        return (num_heads == 0) ? 0 : (embed_dim / num_heads);
    }
};

// Multi-Head Attention module.
//
// Given query (B, Sq, E_q), key (B, Sk, E_k), value (B, Sk, E_k):
//   Q = query * W_q^T + b_q   -> (B, Sq, E)
//   K = key   * W_k^T + b_k   -> (B, Sk, E)
//   V = value * W_v^T + b_v   -> (B, Sk, E)
//   split into H heads of dim D = E / H
//   context = Attention(Q, K, V)  -> (B, H, Sq, D)
//   merged  = concat_heads(context) -> (B, Sq, E)
//   output  = merged * W_o^T + b_o  -> (B, Sq, E)
//
// Returns (output, attention_weights) where attention_weights has shape (B, H, Sq, Sk).
template <typename T = float>
class MultiHeadAttention {
public:
    using Config = MultiHeadAttentionConfig<T>;

    MultiHeadAttention() = default;

    explicit MultiHeadAttention(const Config& config)
        : config_(config), rng_(config.seed) {
        validate_config(config_);

        const std::size_t d_model = config_.embed_dim;
        const std::size_t kv_dim = (config_.kv_embed_dim == 0) ? config_.embed_dim : config_.kv_embed_dim;

        // Use distinct seeds per projection for reproducible but independent initialization.
        q_proj_ = Linear<T>(d_model, d_model, config_.bias, config_.seed + 1);
        k_proj_ = Linear<T>(kv_dim, d_model, config_.bias, config_.seed + 2);
        v_proj_ = Linear<T>(kv_dim, d_model, config_.bias, config_.seed + 3);
        out_proj_ = Linear<T>(d_model, d_model, config_.bias, config_.seed + 4);
    }

    explicit MultiHeadAttention(std::size_t embed_dim, std::size_t num_heads, T dropout = T(0),
                                bool bias = true, std::uint32_t seed = 42)
        : MultiHeadAttention(Config{embed_dim, num_heads, 0, bias, dropout, seed}) {}

    struct ForwardResult {
        Tensor<T> output;             // (B, Sq, embed_dim)
        Tensor<T> attention_weights;  // (B, num_heads, Sq, Sk)
    };

    // Forward pass.
    // query: (B, Sq, embed_dim)
    // key:   (B, Sk, kv_embed_dim)   (defaults conceptually to embed_dim)
    // value: (B, Sk, kv_embed_dim)
    // mask:  optional attention mask broadcastable to (B, H, Sq, Sk)
    ForwardResult forward(const Tensor<T>& query,
                          const Tensor<T>& key,
                          const Tensor<T>& value,
                          const AttentionMask<T>& mask = AttentionMask<T>(),
                          bool training = false) {
        validate_input(query, key, value);

        Tensor<T> q = q_proj_.forward(query);  // (B, Sq, E)
        Tensor<T> k = k_proj_.forward(key);    // (B, Sk, E)
        Tensor<T> v = v_proj_.forward(value);  // (B, Sk, E)

        Tensor<T> qh = split_heads(q, config_.num_heads);  // (B, H, Sq, D)
        Tensor<T> kh = split_heads(k, config_.num_heads);  // (B, H, Sk, D)
        Tensor<T> vh = split_heads(v, config_.num_heads);  // (B, H, Sk, D)

        AttentionOutput<T> attn = scaled_dot_product_attention(
            qh, kh, vh, mask, config_.dropout, training, &rng_);

        Tensor<T> merged = combine_heads(attn.context);  // (B, Sq, E)
        Tensor<T> output = out_proj_.forward(merged);    // (B, Sq, E)

        ForwardResult result;
        result.output = std::move(output);
        result.attention_weights = std::move(attn.weights);
        return result;
    }

    // Convenience: self-attention where query == key == value.
    ForwardResult forward_self(const Tensor<T>& x,
                               const AttentionMask<T>& mask = AttentionMask<T>(),
                               bool training = false) {
        return forward(x, x, x, mask, training);
    }

    // Accessors for projections (useful for loading pretrained weights / inspection).
    const Linear<T>& q_proj() const { return q_proj_; }
    const Linear<T>& k_proj() const { return k_proj_; }
    const Linear<T>& v_proj() const { return v_proj_; }
    const Linear<T>& out_proj() const { return out_proj_; }
    Linear<T>& q_proj() { return q_proj_; }
    Linear<T>& k_proj() { return k_proj_; }
    Linear<T>& v_proj() { return v_proj_; }
    Linear<T>& out_proj() { return out_proj_; }

    const Config& config() const { return config_; }
    std::size_t embed_dim() const { return config_.embed_dim; }
    std::size_t num_heads() const { return config_.num_heads; }
    std::size_t head_dim() const { return config_.head_dim(); }

    // Re-seeds the internal RNG (affects dropout only; weights are unchanged).
    void set_seed(std::uint32_t seed) { rng_.seed(seed); }

private:
    static void validate_config(const Config& cfg) {
        if (cfg.embed_dim == 0) {
            throw std::invalid_argument("MultiHeadAttention: embed_dim must be > 0");
        }
        if (cfg.num_heads == 0) {
            throw std::invalid_argument("MultiHeadAttention: num_heads must be > 0");
        }
        if (cfg.embed_dim % cfg.num_heads != 0) {
            throw std::invalid_argument("MultiHeadAttention: embed_dim (" +
                                        std::to_string(cfg.embed_dim) +
                                        ") must be divisible by num_heads (" +
                                        std::to_string(cfg.num_heads) + ")");
        }
        if (cfg.dropout < T(0) || cfg.dropout >= T(1)) {
            throw std::invalid_argument("MultiHeadAttention: dropout must be in [0, 1)");
        }
    }

    void validate_input(const Tensor<T>& query, const Tensor<T>& key, const Tensor<T>& value) const {
        detail::validate_shape(query, {3}, "MultiHeadAttention query");
        detail::validate_shape(key, {3}, "MultiHeadAttention key");
        detail::validate_shape(value, {3}, "MultiHeadAttention value");

        const std::size_t kv_dim = (config_.kv_embed_dim == 0) ? config_.embed_dim : config_.kv_embed_dim;

        if (query.dim(0) != key.dim(0) || query.dim(0) != value.dim(0)) {
            throw std::invalid_argument("MultiHeadAttention: batch size mismatch between query/key/value");
        }
        if (key.dim(1) != value.dim(1)) {
            throw std::invalid_argument("MultiHeadAttention: key/value sequence length mismatch (" +
                                        std::to_string(key.dim(1)) + " vs " + std::to_string(value.dim(1)) + ")");
        }
        if (query.dim(2) != config_.embed_dim) {
            throw std::invalid_argument("MultiHeadAttention: query embed_dim mismatch, expected " +
                                        std::to_string(config_.embed_dim) + " got " +
                                        std::to_string(query.dim(2)));
        }
        if (key.dim(2) != kv_dim) {
            throw std::invalid_argument("MultiHeadAttention: key feature dim mismatch, expected " +
                                        std::to_string(kv_dim) + " got " + std::to_string(key.dim(2)));
        }
        if (value.dim(2) != kv_dim) {
            throw std::invalid_argument("MultiHeadAttention: value feature dim mismatch, expected " +
                                        std::to_string(kv_dim) + " got " + std::to_string(value.dim(2)));
        }
    }

    Config config_{};
    Linear<T> q_proj_;
    Linear<T> k_proj_;
    Linear<T> v_proj_;
    Linear<T> out_proj_;
    std::mt19937 rng_{42};
};

}  // namespace mha
