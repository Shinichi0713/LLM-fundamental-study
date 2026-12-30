// ============================================================================
// RLVR-LLM: Transformer Language Model + RLVR Training in Pure C++17
//
// Features:
//   - Mini autograd engine (reverse-mode AD) for tensors
//   - 2-layer Transformer LM (embedding, causal self-attention, FFN, layer norm)
//   - RLVR with verifiable rewards (math verifier)
//   - GRPO-style group-relative advantage + policy gradient
//   - Demo: simple arithmetic "a+b=?" -> generate answer, reward = exact match
//
// Build: g++ -std=c++17 -O2 -o rlvr_llm_cpp rlvr_llm_cpp.cpp
// Run  : ./rlvr_llm_cpp
// ============================================================================

#include <iostream>
#include <iomanip>
#include <vector>
#include <string>
#include <memory>
#include <random>
#include <numeric>
#include <algorithm>
#include <cmath>
#include <sstream>
#include <regex>
#include <map>
#include <set>
#include <cassert>
#include <cstdlib>
#include <fstream>
#include <cstring>
#include <functional>

using std::vector;
using std::string;
using std::cout;
using std::cerr;
using std::endl;
using std::shared_ptr;
using std::make_shared;
using std::pair;
using std::make_pair;

// ============================================================================
// 0. Utility
// ============================================================================
static std::mt19937_64& global_rng() {
    static std::mt19937_64 rng(42);
    return rng;
}

double randn() {
    static std::normal_distribution<double> dist(0.0, 1.0);
    return dist(global_rng());
}

double randu() {
    static std::uniform_real_distribution<double> dist(0.0, 1.0);
    return dist(global_rng());
}

int randint(int a, int b) {
    return std::uniform_int_distribution<int>(a, b)(global_rng());
}

string trim(const string& s) {
    size_t a = s.find_first_not_of(" \t\n\r");
    if (a == string::npos) return "";
    size_t b = s.find_last_not_of(" \t\n\r");
    return s.substr(a, b - a + 1);
}

// ============================================================================
// 1. Mini Autograd Tensor
// ============================================================================
struct Tensor;
using TensorPtr = shared_ptr<Tensor>;

enum class OpType { Leaf, Add, Mul, MatMul, Softmax, Log, Sum, ReLU, LayerNorm,
                    Slice, Concat, Transpose, Neg, ScalarMul, SoftmaxCrossEntropy };

struct Tensor : std::enable_shared_from_this<Tensor> {
    vector<size_t> shape;
    vector<double> data;
    vector<double> grad;
    OpType op;
    vector<TensorPtr> inputs;
    string name;
    bool requires_grad;

    Tensor() : op(OpType::Leaf), requires_grad(true) {}

    static TensorPtr create(const vector<size_t>& sh, bool req_grad = true, const string& nm = "") {
        auto t = make_shared<Tensor>();
        t->shape = sh;
        size_t n = 1;
        for (auto s : sh) n *= s;
        t->data.resize(n, 0.0);
        t->grad.resize(n, 0.0);
        t->requires_grad = req_grad;
        t->name = nm;
        return t;
    }

    static TensorPtr create_like(TensorPtr other, bool req_grad = true, const string& nm = "") {
        return create(other->shape, req_grad, nm);
    }

    static TensorPtr scalar(double v, bool req_grad = false) {
        auto t = create({}, req_grad, "scalar");
        t->data[0] = v;
        return t;
    }

    inline size_t numel() const { return data.size(); }
    inline double& at(size_t i) { return data[i]; }
    inline const double& at(size_t i) const { return data[i]; }

    void zero_grad() {
        std::fill(grad.begin(), grad.end(), 0.0);
    }

    void backward() {
        std::fill(grad.begin(), grad.end(), 0.0);
        grad[0] = 1.0;
        _topo_backward();
    }

    void backward_from(const vector<double>& seed) {
        assert(seed.size() == grad.size());
        grad = seed;
        _topo_backward();
    }

    void print_shape(const string& label = "") const {
        if (!label.empty()) cout << label << " ";
        cout << "[";
        for (size_t i = 0; i < shape.size(); ++i) {
            cout << shape[i] << (i + 1 < shape.size() ? ", " : "");
        }
        cout << "]" << endl;
    }

    double norm() const {
        double s = 0.0;
        for (auto v : data) s += v * v;
        return std::sqrt(s);
    }

    double grad_norm() const {
        double s = 0.0;
        for (auto v : grad) s += v * v;
        return std::sqrt(s);
    }

private:
    void _topo_backward() {
        vector<TensorPtr> topo;
        std::set<Tensor*> visited;
        std::function<void(Tensor*)> build = [&](Tensor* t) {
            if (visited.count(t)) return;
            visited.insert(t);
            for (auto& inp : t->inputs) build(inp.get());
            topo.push_back(t->shared_from_this());
        };
        build(this);
        std::reverse(topo.begin(), topo.end());
        for (auto& t : topo) {
            switch (t->op) {
                case OpType::Leaf: break;
                case OpType::Add: _bw_add(t); break;
                case OpType::Neg: _bw_neg(t); break;
                case OpType::ScalarMul: _bw_scalar_mul(t); break;
                case OpType::Mul: _bw_mul(t); break;
                case OpType::MatMul: _bw_matmul(t); break;
                case OpType::Softmax: _bw_softmax(t); break;
                case OpType::Log: _bw_log(t); break;
                case OpType::Sum: _bw_sum(t); break;
                case OpType::ReLU: _bw_relu(t); break;
                case OpType::LayerNorm: _bw_layer_norm(t); break;
                case OpType::Slice: _bw_slice(t); break;
                case OpType::Concat: _bw_concat(t); break;
                case OpType::Transpose: _bw_transpose(t); break;
                case OpType::SoftmaxCrossEntropy: _bw_softmax_cross_entropy(t); break;
            }
        }
    }

    static void _bw_add(TensorPtr t) {
        auto a = t->inputs[0], b = t->inputs[1];
        if (a->requires_grad) {
            for (size_t i = 0; i < a->numel(); ++i) a->grad[i] += t->grad[i];
        }
        if (b->requires_grad) {
            for (size_t i = 0; i < b->numel(); ++i) b->grad[i] += t->grad[i];
        }
    }
    static void _bw_neg(TensorPtr t) {
        auto a = t->inputs[0];
        if (a->requires_grad) {
            for (size_t i = 0; i < a->numel(); ++i) a->grad[i] -= t->grad[i];
        }
    }
    static void _bw_scalar_mul(TensorPtr t) {
        auto a = t->inputs[0];
        double s = t->inputs[1]->data[0];
        if (a->requires_grad) {
            for (size_t i = 0; i < a->numel(); ++i) a->grad[i] += s * t->grad[i];
        }
    }
    static void _bw_mul(TensorPtr t) {
        auto a = t->inputs[0], b = t->inputs[1];
        if (a->requires_grad) {
            for (size_t i = 0; i < a->numel(); ++i) a->grad[i] += b->data[i] * t->grad[i];
        }
        if (b->requires_grad) {
            for (size_t i = 0; i < b->numel(); ++i) b->grad[i] += a->data[i] * t->grad[i];
        }
    }
    static void _bw_matmul(TensorPtr t) {
        auto a = t->inputs[0], b = t->inputs[1];
        size_t M = a->shape[0], K = a->shape[1], N = b->shape[1];
        if (a->requires_grad) {
            for (size_t m = 0; m < M; ++m)
                for (size_t k = 0; k < K; ++k)
                    for (size_t n = 0; n < N; ++n)
                        a->grad[m * K + k] += t->grad[m * N + n] * b->data[k * N + n];
        }
        if (b->requires_grad) {
            for (size_t m = 0; m < M; ++m)
                for (size_t k = 0; k < K; ++k)
                    for (size_t n = 0; n < N; ++n)
                        b->grad[k * N + n] += a->data[m * K + k] * t->grad[m * N + n];
        }
    }
    static void _bw_softmax(TensorPtr t) {
        auto a = t->inputs[0];
        if (!a->requires_grad) return;
        size_t rows = a->shape[0], cols = a->shape[1];
        for (size_t r = 0; r < rows; ++r) {
            double dot = 0.0;
            for (size_t c = 0; c < cols; ++c) dot += t->data[r * cols + c] * t->grad[r * cols + c];
            for (size_t c = 0; c < cols; ++c)
                a->grad[r * cols + c] += t->data[r * cols + c] * (t->grad[r * cols + c] - dot);
        }
    }
    static void _bw_log(TensorPtr t) {
        auto a = t->inputs[0];
        if (!a->requires_grad) return;
        for (size_t i = 0; i < a->numel(); ++i) a->grad[i] += t->grad[i] / (a->data[i] + 1e-12);
    }
    static void _bw_sum(TensorPtr t) {
        auto a = t->inputs[0];
        if (!a->requires_grad) return;
        for (size_t i = 0; i < a->numel(); ++i) a->grad[i] += t->grad[0];
    }
    static void _bw_relu(TensorPtr t) {
        auto a = t->inputs[0];
        if (!a->requires_grad) return;
        for (size_t i = 0; i < a->numel(); ++i) if (a->data[i] > 0) a->grad[i] += t->grad[i];
    }
    static void _bw_layer_norm(TensorPtr t) {
        auto x = t->inputs[0];
        if (!x->requires_grad) return;
        size_t rows = x->shape[0], cols = x->shape[1];
        double eps = 1e-5;
        for (size_t r = 0; r < rows; ++r) {
            double mean = 0.0, var = 0.0;
            for (size_t c = 0; c < cols; ++c) mean += x->data[r * cols + c];
            mean /= cols;
            for (size_t c = 0; c < cols; ++c) var += (x->data[r * cols + c] - mean) * (x->data[r * cols + c] - mean);
            var /= cols;
            double std_inv = 1.0 / std::sqrt(var + eps);
            for (size_t c = 0; c < cols; ++c) {
                double dx = t->grad[r * cols + c] * std_inv / cols;
                x->grad[r * cols + c] += dx * cols - dx;
            }
        }
    }
    static void _bw_slice(TensorPtr t) {
        auto a = t->inputs[0];
        if (!a->requires_grad) return;
        size_t start = (size_t)t->inputs[1]->data[0];
        size_t len = t->numel();
        for (size_t i = 0; i < len; ++i) a->grad[start + i] += t->grad[i];
    }
    static void _bw_concat(TensorPtr t) {
        size_t off = 0;
        for (auto& inp : t->inputs) {
            if (inp->requires_grad) {
                for (size_t i = 0; i < inp->numel(); ++i) inp->grad[i] += t->grad[off + i];
            }
            off += inp->numel();
        }
    }
    static void _bw_transpose(TensorPtr t) {
        auto a = t->inputs[0];
        if (!a->requires_grad) return;
        size_t rows = t->shape[0], cols = t->shape[1];
        for (size_t r = 0; r < rows; ++r)
            for (size_t c = 0; c < cols; ++c)
                a->grad[c * rows + r] += t->grad[r * cols + c];
    }
    static void _bw_softmax_cross_entropy(TensorPtr t) {
        auto logits = t->inputs[0];
        auto labels = t->inputs[1];
        if (!logits->requires_grad) return;
        size_t rows = logits->shape[0], cols = logits->shape[1];
        for (size_t r = 0; r < rows; ++r) {
            double maxv = logits->data[r * cols];
            for (size_t c = 1; c < cols; ++c) maxv = std::max(maxv, logits->data[r * cols + c]);
            double sum = 0.0;
            for (size_t c = 0; c < cols; ++c) {
                sum += std::exp(logits->data[r * cols + c] - maxv);
            }
            int label = (int)labels->data[r];
            for (size_t c = 0; c < cols; ++c) {
                double prob = std::exp(logits->data[r * cols + c] - maxv) / sum;
                double target = (c == (size_t)label) ? 1.0 : 0.0;
                logits->grad[r * cols + c] += t->grad[0] * (prob - target) / rows;
            }
        }
    }
};

// ============================================================================
// 2. Tensor Operations
// ============================================================================

TensorPtr operator+(TensorPtr a, TensorPtr b) {
    assert(a->shape == b->shape);
    auto out = Tensor::create(a->shape, a->requires_grad || b->requires_grad, "add");
    for (size_t i = 0; i < out->numel(); ++i) out->data[i] = a->data[i] + b->data[i];
    out->op = OpType::Add;
    out->inputs = {a, b};
    return out;
}

TensorPtr operator-(TensorPtr a) {
    auto out = Tensor::create(a->shape, a->requires_grad, "neg");
    for (size_t i = 0; i < out->numel(); ++i) out->data[i] = -a->data[i];
    out->op = OpType::Neg;
    out->inputs = {a};
    return out;
}

TensorPtr operator*(TensorPtr a, TensorPtr b) {
    assert(a->shape == b->shape);
    auto out = Tensor::create(a->shape, a->requires_grad || b->requires_grad, "mul");
    for (size_t i = 0; i < out->numel(); ++i) out->data[i] = a->data[i] * b->data[i];
    out->op = OpType::Mul;
    out->inputs = {a, b};
    return out;
}

TensorPtr operator*(double s, TensorPtr a) {
    auto s_t = Tensor::scalar(s, false);
    auto out = Tensor::create(a->shape, a->requires_grad, "scalar_mul");
    for (size_t i = 0; i < out->numel(); ++i) out->data[i] = s * a->data[i];
    out->op = OpType::ScalarMul;
    out->inputs = {a, s_t};
    return out;
}

TensorPtr matmul(TensorPtr a, TensorPtr b) {
    assert(a->shape.size() == 2 && b->shape.size() == 2);
    assert(a->shape[1] == b->shape[0]);
    size_t M = a->shape[0], K = a->shape[1], N = b->shape[1];
    auto out = Tensor::create({M, N}, a->requires_grad || b->requires_grad, "matmul");
    for (size_t m = 0; m < M; ++m)
        for (size_t n = 0; n < N; ++n) {
            double s = 0.0;
            for (size_t k = 0; k < K; ++k) s += a->data[m * K + k] * b->data[k * N + n];
            out->data[m * N + n] = s;
        }
    out->op = OpType::MatMul;
    out->inputs = {a, b};
    return out;
}

TensorPtr softmax_rows(TensorPtr x) {
    assert(x->shape.size() == 2);
    size_t rows = x->shape[0], cols = x->shape[1];
    auto out = Tensor::create(x->shape, x->requires_grad, "softmax");
    for (size_t r = 0; r < rows; ++r) {
        double maxv = x->data[r * cols];
        for (size_t c = 1; c < cols; ++c) maxv = std::max(maxv, x->data[r * cols + c]);
        double sum = 0.0;
        for (size_t c = 0; c < cols; ++c) sum += std::exp(x->data[r * cols + c] - maxv);
        for (size_t c = 0; c < cols; ++c) out->data[r * cols + c] = std::exp(x->data[r * cols + c] - maxv) / sum;
    }
    out->op = OpType::Softmax;
    out->inputs = {x};
    return out;
}

TensorPtr log_tensor(TensorPtr x) {
    auto out = Tensor::create(x->shape, x->requires_grad, "log");
    for (size_t i = 0; i < out->numel(); ++i) out->data[i] = std::log(x->data[i] + 1e-12);
    out->op = OpType::Log;
    out->inputs = {x};
    return out;
}

TensorPtr sum_tensor(TensorPtr x) {
    auto out = Tensor::scalar(0.0, x->requires_grad);
    out->name = "sum";
    for (auto v : x->data) out->data[0] += v;
    out->op = OpType::Sum;
    out->inputs = {x};
    return out;
}

TensorPtr relu(TensorPtr x) {
    auto out = Tensor::create(x->shape, x->requires_grad, "relu");
    for (size_t i = 0; i < out->numel(); ++i) out->data[i] = std::max(0.0, x->data[i]);
    out->op = OpType::ReLU;
    out->inputs = {x};
    return out;
}

TensorPtr layer_norm(TensorPtr x) {
    assert(x->shape.size() == 2);
    size_t rows = x->shape[0], cols = x->shape[1];
    auto out = Tensor::create(x->shape, x->requires_grad, "layer_norm");
    double eps = 1e-5;
    for (size_t r = 0; r < rows; ++r) {
        double mean = 0.0;
        for (size_t c = 0; c < cols; ++c) mean += x->data[r * cols + c];
        mean /= cols;
        double var = 0.0;
        for (size_t c = 0; c < cols; ++c) var += (x->data[r * cols + c] - mean) * (x->data[r * cols + c] - mean);
        var /= cols;
        double std_inv = 1.0 / std::sqrt(var + eps);
        for (size_t c = 0; c < cols; ++c) out->data[r * cols + c] = (x->data[r * cols + c] - mean) * std_inv;
    }
    out->op = OpType::LayerNorm;
    out->inputs = {x};
    return out;
}

TensorPtr slice_first_rows(TensorPtr x, size_t n_rows) {
    assert(x->shape.size() == 2 && x->shape[0] >= n_rows);
    size_t cols = x->shape[1];
    auto out = Tensor::create({n_rows, cols}, x->requires_grad, "slice");
    for (size_t r = 0; r < n_rows; ++r)
        for (size_t c = 0; c < cols; ++c)
            out->data[r * cols + c] = x->data[r * cols + c];
    out->op = OpType::Slice;
    auto start_t = Tensor::scalar(0.0, false);
    out->inputs = {x, start_t};
    return out;
}

// ============================================================================
// 3. Transformer Modules
// ============================================================================

struct LinearLayer {
    TensorPtr weight; // [out, in]
    TensorPtr bias;     // [out]

    LinearLayer(size_t in_feat, size_t out_feat, const string& name) {
        weight = Tensor::create({out_feat, in_feat}, true, name + "_W");
        bias = Tensor::create({out_feat}, true, name + "_b");
        double scale = std::sqrt(2.0 / (in_feat + out_feat));
        for (auto& v : weight->data) v = randn() * scale;
        for (auto& v : bias->data) v = 0.0;
    }

    TensorPtr forward(TensorPtr x) {
        auto y = matmul(x, transpose(weight));
        auto out = Tensor::create(y->shape, true, "linear_out");
        size_t rows = y->shape[0], cols = y->shape[1];
        for (size_t r = 0; r < rows; ++r)
            for (size_t c = 0; c < cols; ++c)
                out->data[r * cols + c] = y->data[r * cols + c] + bias->data[c];
        out->op = OpType::Add;
        out->inputs = {y, bias};
        return out;
    }

    TensorPtr transpose(TensorPtr w) {
        size_t out = w->shape[0], in = w->shape[1];
        auto out_t = Tensor::create({in, out}, w->requires_grad, "W_T");
        for (size_t i = 0; i < out; ++i)
            for (size_t j = 0; j < in; ++j)
                out_t->data[j * out + i] = w->data[i * in + j];
        out_t->op = OpType::Transpose;
        out_t->inputs = {w};
        return out_t;
    }

    vector<TensorPtr> parameters() { return {weight, bias}; }
};

using LinearPtr = shared_ptr<LinearLayer>;

struct CausalSelfAttention {
    size_t n_heads;
    size_t d_model;
    size_t d_head;
    LinearPtr q_proj, k_proj, v_proj, o_proj;

    CausalSelfAttention(size_t d_model_, size_t n_heads_, const string& name)
        : n_heads(n_heads_), d_model(d_model_), d_head(d_model_ / n_heads_) {
        q_proj = make_shared<LinearLayer>(d_model, d_model, name + "_q");
        k_proj = make_shared<LinearLayer>(d_model, d_model, name + "_k");
        v_proj = make_shared<LinearLayer>(d_model, d_model, name + "_v");
        o_proj = make_shared<LinearLayer>(d_model, d_model, name + "_o");
    }

    TensorPtr forward(TensorPtr x) {
        size_t seq = x->shape[0];
        auto q = q_proj->forward(x);
        auto k = k_proj->forward(x);
        auto v = v_proj->forward(x);

        auto k_t = _transpose(q->shape, k);
        auto scores = matmul(q, k_t);
        double scale = 1.0 / std::sqrt((double)d_model);
        auto scaled = make_shared<Tensor>();
        scaled->shape = scores->shape;
        scaled->data.resize(scores->numel());
        for (size_t i = 0; i < scores->numel(); ++i) scaled->data[i] = scores->data[i] * scale;
        scaled->op = OpType::ScalarMul;
        scaled->inputs = {scores, Tensor::scalar(scale, false)};

        auto masked = _apply_causal_mask(scaled);
        auto attn_w = softmax_rows(masked);
        auto out = matmul(attn_w, v);
        return o_proj->forward(out);
    }

    vector<TensorPtr> parameters() {
        vector<TensorPtr> params;
        for (auto& p : q_proj->parameters()) params.push_back(p);
        for (auto& p : k_proj->parameters()) params.push_back(p);
        for (auto& p : v_proj->parameters()) params.push_back(p);
        for (auto& p : o_proj->parameters()) params.push_back(p);
        return params;
    }

private:
    TensorPtr _transpose(const vector<size_t>& q_shape, TensorPtr k) {
        size_t seq = q_shape[0], d = d_model;
        auto kt = Tensor::create({d, seq}, k->requires_grad, "K_T");
        for (size_t s = 0; s < seq; ++s)
            for (size_t i = 0; i < d; ++i)
                kt->data[i * seq + s] = k->data[s * d + i];
        kt->op = OpType::Transpose;
        kt->inputs = {k};
        return kt;
    }

    TensorPtr _apply_causal_mask(TensorPtr scores) {
        size_t seq = scores->shape[0];
        auto out = Tensor::create(scores->shape, scores->requires_grad, "masked_scores");
        for (size_t i = 0; i < seq; ++i)
            for (size_t j = 0; j < seq; ++j)
                out->data[i * seq + j] = (j > i) ? -1e9 : scores->data[i * seq + j];
        out->op = OpType::Add;
        out->inputs = {scores, scores};
        return out;
    }
};

struct TransformerBlock {
    CausalSelfAttention attn;
    LinearPtr ffn1, ffn2;

    TransformerBlock(size_t d_model, size_t n_heads, const string& name)
        : attn(d_model, n_heads, name + "_attn") {
        ffn1 = make_shared<LinearLayer>(d_model, d_model * 4, name + "_ffn1");
        ffn2 = make_shared<LinearLayer>(d_model * 4, d_model, name + "_ffn2");
    }

    TensorPtr forward(TensorPtr x) {
        auto h = attn.forward(x);
        auto h2 = x + h;
        auto h3 = layer_norm(h2);
        auto f = ffn1->forward(h3);
        auto f2 = relu(f);
        auto f3 = ffn2->forward(f2);
        auto out = layer_norm(h3 + f3);
        return out;
    }

    vector<TensorPtr> parameters() {
        vector<TensorPtr> params = attn.parameters();
        for (auto& p : ffn1->parameters()) params.push_back(p);
        for (auto& p : ffn2->parameters()) params.push_back(p);
        return params;
    }
};

struct TransformerLM {
    size_t vocab_size;
    size_t d_model;
    size_t n_layers;
    size_t max_len;
    TensorPtr token_emb;
    TensorPtr pos_emb;
    vector<TransformerBlock> blocks;
    LinearPtr output_proj;

    TransformerLM(size_t vocab, size_t d_model_, size_t n_layers_, size_t max_len_)
        : vocab_size(vocab), d_model(d_model_), n_layers(n_layers_), max_len(max_len_) {
        token_emb = Tensor::create({vocab, d_model}, true, "token_emb");
        pos_emb = Tensor::create({max_len, d_model}, true, "pos_emb");
        double s1 = 1.0 / std::sqrt(d_model);
        for (auto& v : token_emb->data) v = randn() * s1;
        for (auto& v : pos_emb->data) v = randn() * s1;
        for (size_t i = 0; i < n_layers; ++i)
            blocks.emplace_back(d_model, 1, "block" + std::to_string(i));
        output_proj = make_shared<LinearLayer>(d_model, vocab, "output");
    }

    TensorPtr forward(const vector<int>& tokens) {
        size_t seq = tokens.size();
        auto h = Tensor::create({seq, d_model}, true, "hidden");
        for (size_t t = 0; t < seq; ++t)
            for (size_t d = 0; d < d_model; ++d)
                h->data[t * d_model + d] = token_emb->data[tokens[t] * d_model + d]
                                         + pos_emb->data[t * d_model + d];
        h->op = OpType::Leaf;

        for (auto& block : blocks) {
            h = block.forward(h);
        }

        return output_proj->forward(h);
    }

    vector<double> get_next_logprobs(const vector<int>& tokens) {
        size_t seq = std::min(tokens.size(), max_len);
        vector<int> trimmed(tokens.end() - seq, tokens.end());
        auto logits = forward(trimmed);
        size_t last_row = logits->shape[0] - 1;
        size_t vocab = logits->shape[1];
        double maxv = logits->data[last_row * vocab];
        for (size_t v = 1; v < vocab; ++v)
            maxv = std::max(maxv, logits->data[last_row * vocab + v]);
        double sum = 0.0;
        vector<double> probs(vocab);
        for (size_t v = 0; v < vocab; ++v) {
            probs[v] = std::exp(logits->data[last_row * vocab + v] - maxv);
            sum += probs[v];
        }
        for (auto& p : probs) p /= sum;
        vector<double> logprobs(vocab);
        for (size_t v = 0; v < vocab; ++v) logprobs[v] = std::log(probs[v] + 1e-12);
        return logprobs;
    }

    pair<int, double> sample_next(const vector<int>& tokens) {
        auto logprobs = get_next_logprobs(tokens);
        vector<double> probs(logprobs.size());
        for (size_t i = 0; i < logprobs.size(); ++i) probs[i] = std::exp(logprobs[i]);
        double u = randu();
        double cum = 0.0;
        for (size_t i = 0; i < probs.size(); ++i) {
            cum += probs[i];
            if (u <= cum) return {(int)i, logprobs[i]};
        }
        return {(int)probs.size() - 1, logprobs.back()};
    }

    vector<TensorPtr> parameters() {
        vector<TensorPtr> params = {token_emb, pos_emb};
        for (auto& block : blocks) {
            for (auto& p : block.parameters()) params.push_back(p);
        }
        for (auto& p : output_proj->parameters()) params.push_back(p);
        return params;
    }

    void zero_grad_all() {
        for (auto& p : parameters()) p->zero_grad();
    }

    void apply_gradients(double lr) {
        for (auto& p : parameters()) {
            if (!p->requires_grad) continue;
            for (size_t i = 0; i < p->numel(); ++i) {
                p->data[i] -= lr * p->grad[i];
            }
        }
    }

    void clip_grad_norm(double max_norm) {
        double total = 0.0;
        for (auto& p : parameters()) {
            for (auto& g : p->grad) total += g * g;
        }
        double norm = std::sqrt(total);
        if (norm > max_norm) {
            double scale = max_norm / (norm + 1e-12);
            for (auto& p : parameters()) {
                for (auto& g : p->grad) g *= scale;
            }
        }
    }
};

// ============================================================================
// 4. Tokenizer for Arithmetic Demo
// ============================================================================
struct ArithmeticTokenizer {
    vector<string> vocab_tokens;
    std::map<string, int> token_to_id;
    int PAD_ID;
    int EOS_ID;

    ArithmeticTokenizer() {
        vocab_tokens = {"0","1","2","3","4","5","6","7","8","9","+","-","*","/","=","?","EOS","PAD"};
        for (size_t i = 0; i < vocab_tokens.size(); ++i)
            token_to_id[vocab_tokens[i]] = (int)i;
        PAD_ID = token_to_id["PAD"];
        EOS_ID = token_to_id["EOS"];
    }

    int vocab_size() const { return (int)vocab_tokens.size(); }

    vector<int> encode(const string& text) const {
        vector<int> ids;
        for (char c : text) {
            string s(1, c);
            auto it = token_to_id.find(s);
            if (it != token_to_id.end()) ids.push_back(it->second);
        }
        return ids;
    }

    string decode(const vector<int>& ids) const {
        string out;
        for (int id : ids) {
            if (id == PAD_ID || id == EOS_ID) break;
            if (id >= 0 && id < (int)vocab_tokens.size())
                out += vocab_tokens[id];
        }
        return out;
    }

    string id_to_token(int id) const {
        if (id >= 0 && id < (int)vocab_tokens.size()) return vocab_tokens[id];
        return "?";
    }
};

// ============================================================================
// 5. Verifiers
// ============================================================================

enum class Verdict { CORRECT, INCORRECT, MALFORMED };

struct VerificationResult {
    Verdict verdict;
    double reward;
    string feedback;
    VerificationResult(Verdict v=Verdict::INCORRECT, double r=0.0, const string& f="")
        : verdict(v), reward(r), feedback(f) {}
};

class Verifier {
public:
    virtual ~Verifier() = default;
    virtual VerificationResult verify(const string& answer, const string& ground_truth) const = 0;
};

class MathVerifier : public Verifier {
public:
    VerificationResult verify(const string& answer, const string& ground_truth) const override {
        string extracted = extract_answer(answer);
        if (extracted.empty()) {
            return VerificationResult(Verdict::MALFORMED, 0.0, "No answer found");
        }
        if (trim(extracted) == trim(ground_truth)) {
            return VerificationResult(Verdict::CORRECT, 1.0, "Exact match: " + extracted);
        }
        double ve = parse_num(extracted);
        double vg = parse_num(ground_truth);
        if (!std::isnan(ve) && !std::isnan(vg) && std::abs(ve - vg) < 1e-6) {
            return VerificationResult(Verdict::CORRECT, 1.0, "Numeric match: " + extracted);
        }
        return VerificationResult(Verdict::INCORRECT, 0.0,
            "Mismatch: got \"" + extracted + "\", expected \"" + ground_truth + "\"");
    }

private:
    string extract_answer(const string& s) const {
        size_t eq = s.find('=');
        if (eq != string::npos && eq + 1 < s.size()) {
            return trim(s.substr(eq + 1));
        }
        return trim(s);
    }

    double parse_num(const string& s) const {
        try {
            return std::stod(trim(s));
        } catch (...) {
            return NAN;
        }
    }
};

// ============================================================================
// 6. RLVR Trainer with Transformer LM
// ============================================================================

struct GenerationResult {
    vector<int> token_ids;
    string text;
    double total_logprob;
    double reward;
    double advantage;
};

struct RLVRLLMTrainer {
    TransformerLM model;
    ArithmeticTokenizer tokenizer;
    shared_ptr<Verifier> verifier;
    size_t group_size;
    double lr;
    double clip_eps;
    size_t max_gen_len;

    RLVRLLMTrainer(size_t d_model, size_t n_layers, size_t max_len,
                   shared_ptr<Verifier> verif,
                   size_t group_size_ = 8,
                   double lr_ = 0.01,
                   double clip_eps_ = 0.2)
        : model(tokenizer.vocab_size(), d_model, n_layers, max_len),
          verifier(std::move(verif)),
          group_size(group_size_), lr(lr_), clip_eps(clip_eps_), max_gen_len(8) {}

    vector<GenerationResult> generate_group(const string& prompt, const string& ground_truth) {
        vector<GenerationResult> group;
        auto prompt_ids = tokenizer.encode(prompt);

        for (size_t g = 0; g < group_size; ++g) {
            vector<int> seq = prompt_ids;
            double total_lp = 0.0;
            for (size_t step = 0; step < max_gen_len; ++step) {
                auto [next_id, lp] = model.sample_next(seq);
                total_lp += lp;
                seq.push_back(next_id);
                if (next_id == tokenizer.EOS_ID) break;
            }
            string text = tokenizer.decode(seq);
            auto vr = verifier->verify(text, ground_truth);
            group.push_back({seq, text, total_lp, vr.reward, 0.0});
        }

        double mean_r = 0.0;
        for (const auto& r : group) mean_r += r.reward;
        mean_r /= group.size();
        double var_r = 0.0;
        for (const auto& r : group) var_r += (r.reward - mean_r) * (r.reward - mean_r);
        double std_r = std::sqrt(var_r / group.size() + 1e-8);
        for (auto& r : group) {
            r.advantage = (r.reward - mean_r) / std_r;
        }
        return group;
    }

    double train_step(const string& prompt, const string& ground_truth) {
        auto group = generate_group(prompt, ground_truth);
        model.zero_grad_all();

        double total_loss = 0.0;
        int valid_samples = 0;

        for (const auto& sample : group) {
            if (sample.token_ids.size() <= tokenizer.encode(prompt).size()) continue;
            valid_samples++;

            auto logits = model.forward(sample.token_ids);
            size_t prompt_len = tokenizer.encode(prompt).size();
            size_t vocab = logits->shape[1];

            double loss_val = 0.0;
            for (size_t t = prompt_len; t < sample.token_ids.size(); ++t) {
                int token_id = sample.token_ids[t];
                double maxv = logits->data[t * vocab];
                for (size_t v = 1; v < vocab; ++v)
                    maxv = std::max(maxv, logits->data[t * vocab + v]);
                double sum = 0.0;
                for (size_t v = 0; v < vocab; ++v)
                    sum += std::exp(logits->data[t * vocab + v] - maxv);
                double log_prob_t = logits->data[t * vocab + token_id] - maxv - std::log(sum);
                loss_val += -sample.advantage * log_prob_t;
            }
            loss_val /= (sample.token_ids.size() - prompt_len);
            total_loss += loss_val;

            _backward_logits(logits, sample.token_ids, prompt_len, sample.advantage);
        }

        if (valid_samples > 0) {
            for (auto& p : model.parameters()) {
                if (!p->requires_grad) continue;
                for (auto& g : p->grad) g /= valid_samples;
            }
            model.clip_grad_norm(1.0);
            model.apply_gradients(lr);
        }

        return total_loss / std::max(valid_samples, 1);
    }

    void train(const vector<pair<string, string>>& tasks, int num_epochs) {
        cout << "Training RLVR-LLM on " << tasks.size() << " tasks, "
             << num_epochs << " epochs..." << endl;
        for (int epoch = 0; epoch < num_epochs; ++epoch) {
            double epoch_loss = 0.0;
            double epoch_reward = 0.0;
            int n = 0;
            for (const auto& [prompt, gt] : tasks) {
                auto group = generate_group(prompt, gt);
                double avg_reward = 0.0;
                for (const auto& s : group) avg_reward += s.reward;
                avg_reward /= group.size();

                double loss = train_step(prompt, gt);
                epoch_loss += loss;
                epoch_reward += avg_reward;
                n++;
            }
            if ((epoch + 1) % 10 == 0 || epoch == 0) {
                cout << "Epoch " << std::setw(3) << (epoch + 1)
                     << " | avg_loss=" << std::fixed << std::setprecision(4) << (epoch_loss / n)
                     << " | avg_reward=" << (epoch_reward / n) << endl;
            }
        }
    }

private:
    void _backward_logits(TensorPtr logits, const vector<int>& seq, size_t prompt_len, double advantage) {
        size_t vocab = logits->shape[1];
        vector<double> seed(logits->numel(), 0.0);
        for (size_t t = prompt_len; t < seq.size(); ++t) {
            int token_id = seq[t];
            double maxv = logits->data[t * vocab];
            for (size_t v = 1; v < vocab; ++v)
                maxv = std::max(maxv, logits->data[t * vocab + v]);
            double sum = 0.0;
            for (size_t v = 0; v < vocab; ++v)
                sum += std::exp(logits->data[t * vocab + v] - maxv);
            for (size_t v = 0; v < vocab; ++v) {
                double prob = std::exp(logits->data[t * vocab + v] - maxv) / sum;
                double target = (v == (size_t)token_id) ? 1.0 : 0.0;
                seed[t * vocab + v] += -advantage * (prob - target) / (seq.size() - prompt_len);
            }
        }
        logits->backward_from(seed);
    }
};

// ============================================================================
// 7. Demos
// ============================================================================

vector<pair<string, string>> make_arithmetic_tasks() {
    vector<pair<string, string>> tasks;
    for (int a = 0; a <= 9; ++a) {
        for (int b = 0; b <= 9; ++b) {
            if (a + b > 9) continue;
            string prompt = std::to_string(a) + "+" + std::to_string(b) + "=?";
            string answer = std::to_string(a) + "+" + std::to_string(b) + "=" + std::to_string(a + b);
            tasks.push_back({prompt, answer});
        }
    }
    return tasks;
}

void demo_tokenizer() {
    cout << "============================================================" << endl;
    cout << "DEMO 1: Tokenizer" << endl;
    cout << "============================================================" << endl;
    ArithmeticTokenizer tok;
    cout << "Vocab size: " << tok.vocab_size() << endl;
    string text = "2+3=?";
    auto ids = tok.encode(text);
    cout << "Encode \"" << text << "\": ";
    for (int id : ids) cout << id << " ";
    cout << endl;
    cout << "Decode back: \"" << tok.decode(ids) << "\"" << endl;
}

void demo_transformer_forward() {
    cout << endl << "============================================================" << endl;
    cout << "DEMO 2: Transformer Forward Pass" << endl;
    cout << "============================================================" << endl;
    ArithmeticTokenizer tok;
    TransformerLM model(tok.vocab_size(), 32, 2, 16);
    auto ids = tok.encode("2+3=?");
    auto logits = model.forward(ids);
    cout << "Input: \"2+3=?\" -> logits shape: [" << logits->shape[0] << ", " << logits->shape[1] << "]" << endl;
    cout << "Last token logits (top 5):" << endl;
    size_t last = logits->shape[0] - 1;
    vector<pair<double, int>> scores;
    for (size_t v = 0; v < logits->shape[1]; ++v)
        scores.push_back({logits->data[last * logits->shape[1] + v], (int)v});
    std::sort(scores.begin(), scores.end(), std::greater<>());
    for (int i = 0; i < 5; ++i)
        cout << "  " << tok.id_to_token(scores[i].second) << ": " << scores[i].first << endl;
}

void demo_generation() {
    cout << endl << "============================================================" << endl;
    cout << "DEMO 3: Autoregressive Generation (before training)" << endl;
    cout << "============================================================" << endl;
    ArithmeticTokenizer tok;
    TransformerLM model(tok.vocab_size(), 32, 2, 16);
    string prompt = "2+3=?";
    auto prompt_ids = tok.encode(prompt);
    cout << "Prompt: \"" << prompt << "\"" << endl;
    for (int trial = 0; trial < 5; ++trial) {
        vector<int> seq = prompt_ids;
        double lp = 0.0;
        for (int step = 0; step < 6; ++step) {
            auto [next_id, next_lp] = model.sample_next(seq);
            lp += next_lp;
            seq.push_back(next_id);
            if (next_id == tok.EOS_ID) break;
        }
        cout << "  Sample " << (trial + 1) << ": \"" << tok.decode(seq) << "\" (logprob=" << lp << ")" << endl;
    }
}

void demo_rlvr_training() {
    cout << endl << "============================================================" << endl;
    cout << "DEMO 4: RLVR Training on Arithmetic Tasks" << endl;
    cout << "============================================================" << endl;

    auto tasks = make_arithmetic_tasks();
    cout << "Task count: " << tasks.size() << endl;
    cout << "Example: \"" << tasks[0].first << "\" -> \"" << tasks[0].second << "\"" << endl;

    auto verifier = make_shared<MathVerifier>();
    RLVRLLMTrainer trainer(32, 2, 16, verifier, 8, 0.05, 0.2);

    cout << endl << "--- Before training (random policy) ---" << endl;
    string test_prompt = "2+3=?";
    auto group = trainer.generate_group(test_prompt, "2+3=5");
    for (const auto& s : group) {
        cout << "  \"" << s.text << "\" | reward=" << s.reward << " | A=" << s.advantage << endl;
    }

    cout << endl << "--- Training ---" << endl;
    trainer.train(tasks, 100);

    cout << endl << "--- After training ---" << endl;
    group = trainer.generate_group(test_prompt, "2+3=5");
    for (const auto& s : group) {
        cout << "  \"" << s.text << "\" | reward=" << s.reward << " | A=" << s.advantage << endl;
    }

    cout << endl << "--- Test on multiple prompts ---" << endl;
    vector<string> test_prompts = {"1+2=?", "4+5=?", "3+4=?", "0+7=?"};
    for (const auto& tp : test_prompts) {
        auto g = trainer.generate_group(tp, tp.substr(0, 3) + "=" + std::to_string(
            (tp[0]-'0') + (tp[2]-'0')));
        double avg_r = 0.0;
        for (const auto& s : g) avg_r += s.reward;
        avg_r /= g.size();
        cout << "  \"" << tp << "\" -> avg_reward=" << avg_r << " | best=\"" << g[0].text << "\"" << endl;
    }
}

void demo_verifier() {
    cout << endl << "============================================================" << endl;
    cout << "DEMO 5: Verifier" << endl;
    cout << "============================================================" << endl;
    MathVerifier mv;
    vector<pair<string, string>> cases = {
        {"2+3=5", "2+3=5"},
        {"2+3=6", "2+3=5"},
        {"5", "5"},
        {"5", "6"},
    };
    for (const auto& [ans, gt] : cases) {
        auto res = mv.verify(ans, gt);
        cout << "  \"" << ans << "\" vs \"" << gt << "\" -> reward=" << res.reward << " | " << res.feedback << endl;
    }
}

// ============================================================================
// Main
// ============================================================================
int main() {
    cout << std::setprecision(4);
    demo_tokenizer();
    demo_transformer_forward();
    demo_generation();
    demo_verifier();
    demo_rlvr_training();
    return 0;
}
