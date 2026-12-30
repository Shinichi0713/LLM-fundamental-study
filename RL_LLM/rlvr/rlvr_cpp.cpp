#include <algorithm>
#include <cassert>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <map>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <vector>

// ============================================================================
// 1. テンソル・数値計算ユーティリティ (倍精度 double)
// ============================================================================
struct Tensor {
    std::vector<double> data;
    std::vector<double> grad;
    std::vector<int> shape;

    Tensor() = default;
    Tensor(std::vector<int> s, double val = 0.0) : shape(std::move(s)) {
        size_t total = 1;
        for (int d : shape) total *= d;
        data.assign(total, val);
        grad.assign(total, 0.0);
    }

    size_t size() const { return data.size(); }
    void zero_grad() { std::fill(grad.begin(), grad.end(), 0.0); }

    int dim(int i) const { return shape[i]; }
};

inline double gelu(double x) {
    const double kAlpha = std::sqrt(2.0 / M_PI);
    return 0.5 * x * (1.0 + std::tanh(kAlpha * (x + 0.044715 * x * x * x)));
}

inline double gelu_grad(double x) {
    const double kAlpha = std::sqrt(2.0 / M_PI);
    double x3 = x * x * x;
    double u = kAlpha * (x + 0.044715 * x3);
    double tanh_u = std::tanh(u);
    double sech2_u = 1.0 - tanh_u * tanh_u;
    double du_dx = kAlpha * (1.0 + 3.0 * 0.044715 * x * x);
    return 0.5 * (1.0 + tanh_u) + 0.5 * x * sech2_u * du_dx;
}

inline void softmax_inplace(double* x, int n) {
    double max_val = x[0];
    for (int i = 1; i < n; ++i) max_val = std::max(max_val, x[i]);
    double sum = 0.0;
    for (int i = 0; i < n; ++i) {
        x[i] = std::exp(x[i] - max_val);
        sum += x[i];
    }
    double inv_sum = 1.0 / std::max(sum, 1e-12);
    for (int i = 0; i < n; ++i) x[i] *= inv_sum;
}

inline double log_sum_exp(const double* x, int n) {
    double max_val = x[0];
    for (int i = 1; i < n; ++i) max_val = std::max(max_val, x[i]);
    double sum = 0.0;
    for (int i = 0; i < n; ++i) sum += std::exp(x[i] - max_val);
    return max_val + std::log(std::max(sum, 1e-12));
}

// ============================================================================
// 2. パラメータ & AdamW オプティマイザ
// ============================================================================
struct AdamWState {
    std::vector<double> m;
    std::vector<double> v;
};

class AdamW {
public:
    double lr, beta1, beta2, eps, weight_decay, max_grad_norm;
    int step_count = 0;
    std::vector<Tensor*> params;
    std::vector<AdamWState> states;

    AdamW(std::vector<Tensor*> p, double lr = 3e-3, double beta1 = 0.9,
          double beta2 = 0.999, double eps = 1e-8, double wd = 0.01,
          double max_norm = 1.0)
        : lr(lr), beta1(beta1), beta2(beta2), eps(eps),
          weight_decay(wd), max_grad_norm(max_norm), params(std::move(p)) {
        for (auto* t : params) {
            states.push_back({std::vector<double>(t->size(), 0.0),
                              std::vector<double>(t->size(), 0.0)});
        }
    }

    void zero_grad() {
        for (auto* t : params) t->zero_grad();
    }

    void step() {
        step_count++;
        // Global Gradient Norm Clipping
        double norm_sq = 0.0;
        for (auto* t : params) {
            for (double g : t->grad) norm_sq += g * g;
        }
        double total_norm = std::sqrt(norm_sq);
        double clip_coef = 1.0;
        if (total_norm > max_grad_norm) {
            clip_coef = max_grad_norm / (total_norm + 1e-6);
        }

        double bc1 = 1.0 - std::pow(beta1, step_count);
        double bc2 = 1.0 - std::pow(beta2, step_count);

        for (size_t i = 0; i < params.size(); ++i) {
            auto& p = params[i]->data;
            auto& g = params[i]->grad;
            auto& m = states[i].m;
            auto& v = states[i].v;

            for (size_t j = 0; j < p.size(); ++j) {
                double gj = g[j] * clip_coef;
                if (!std::isfinite(gj)) gj = 0.0;

                // Decoupled weight decay
                p[j] *= (1.0 - lr * weight_decay);

                m[j] = beta1 * m[j] + (1.0 - beta1) * gj;
                v[j] = beta2 * v[j] + (1.0 - beta2) * gj * gj;

                double m_hat = m[j] / bc1;
                double v_hat = v[j] / bc2;
                p[j] -= lr * m_hat / (std::sqrt(v_hat) + eps);
            }
        }
    }
};

// ============================================================================
// 3. トークナイザー（文字レベル・足し算タスク用）
// ============================================================================
class SimpleTokenizer {
public:
    std::vector<std::string> vocab;
    std::map<char, int> char2id;
    int pad_id = 0;
    int eos_id = 1;
    int vocab_size = 0;

    SimpleTokenizer() {
        vocab.push_back("<PAD>");
        vocab.push_back("<EOS>");
        std::string chars = "0123456789+=";
        for (size_t i = 0; i < chars.size(); ++i) {
            char c = chars[i];
            vocab.push_back(std::string(1, c));
            char2id[c] = static_cast<int>(i + 2);
        }
        vocab_size = static_cast<int>(vocab.size());
    }

    std::vector<int> encode(const std::string& text, bool add_eos = false) const {
        std::vector<int> ids;
        for (char c : text) {
            auto it = char2id.find(c);
            if (it != char2id.end()) ids.push_back(it->second);
        }
        if (add_eos) ids.push_back(eos_id);
        return ids;
    }

    std::string decode(const std::vector<int>& ids) const {
        std::string out;
        for (int id : ids) {
            if (id == eos_id || id == pad_id) break;
            if (id >= 2 && id < vocab_size) out += vocab[id];
        }
        return out;
    }
};

// ============================================================================
// 4. Causal Transformer レイヤー (Pre-Norm + Multi-Head Attention + GELU FFN)
// ============================================================================
struct LayerNormCache {
    std::vector<double> mean;
    std::vector<double> inv_std;
    std::vector<double> x_norm;
};

struct TransformerBlock {
    int d_model, nhead, head_dim, d_ff;
    double ln_eps = 1e-5;

    // パラメータ
    Tensor ln1_w, ln1_b;
    Tensor w_qkv, b_qkv;
    Tensor w_o, b_o;
    Tensor ln2_w, ln2_b;
    Tensor w_ff1, b_ff1;
    Tensor w_ff2, b_ff2;

    // 逆伝播用キャッシュ（forward で保存）
    int cached_T = 0;
    std::vector<double> x_in, x_mid;
    LayerNormCache ln1_c, ln2_c;
    std::vector<double> q, k, v, attn_probs, attn_out;
    std::vector<double> ff_pre, ff_act;

    TransformerBlock(int d_model, int nhead, int d_ff, std::mt19937& rng)
        : d_model(d_model), nhead(nhead), head_dim(d_model / nhead), d_ff(d_ff),
          ln1_w({d_model}, 1.0), ln1_b({d_model}, 0.0),
          w_qkv({d_model, 3 * d_model}), b_qkv({3 * d_model}, 0.0),
          w_o({d_model, d_model}), b_o({d_model}, 0.0),
          ln2_w({d_model}, 1.0), ln2_b({d_model}, 0.0),
          w_ff1({d_model, d_ff}), b_ff1({d_ff}, 0.0),
          w_ff2({d_ff, d_model}), b_ff2({d_model}, 0.0) {
        assert(d_model % nhead == 0);
        auto init_normal = [&](Tensor& t, double std) {
            std::normal_distribution<double> dist(0.0, std);
            for (double& val : t.data) val = dist(rng);
        };
        init_normal(w_qkv, 1.0 / std::sqrt(d_model));
        init_normal(w_o, 1.0 / std::sqrt(d_model));
        init_normal(w_ff1, 1.0 / std::sqrt(d_model));
        init_normal(w_ff2, 1.0 / std::sqrt(d_ff));
    }

    std::vector<Tensor*> parameters() {
        return {&ln1_w, &ln1_b, &w_qkv, &b_qkv, &w_o, &b_o,
                &ln2_w, &ln2_b, &w_ff1, &b_ff1, &w_ff2, &b_ff2};
    }

    void layernorm_forward(const std::vector<double>& x, int T,
                           const Tensor& w, const Tensor& b,
                           std::vector<double>& y, LayerNormCache& c) {
        y.assign(T * d_model, 0.0);
        c.mean.assign(T, 0.0);
        c.inv_std.assign(T, 0.0);
        c.x_norm.assign(T * d_model, 0.0);

        for (int t = 0; t < T; ++t) {
            double m = 0.0;
            for (int d = 0; d < d_model; ++d) m += x[t * d_model + d];
            m /= d_model;
            c.mean[t] = m;

            double var = 0.0;
            for (int d = 0; d < d_model; ++d) {
                double diff = x[t * d_model + d] - m;
                var += diff * diff;
            }
            var /= d_model;
            double istd = 1.0 / std::sqrt(var + ln_eps);
            c.inv_std[t] = istd;

            for (int d = 0; d < d_model; ++d) {
                double xn = (x[t * d_model + d] - m) * istd;
                c.x_norm[t * d_model + d] = xn;
                y[t * d_model + d] = xn * w.data[d] + b.data[d];
            }
        }
    }

    void layernorm_backward(const std::vector<double>& dy, int T,
                            Tensor& w, Tensor& b,
                            const LayerNormCache& c,
                            std::vector<double>& dx) {
        dx.assign(T * d_model, 0.0);
        for (int t = 0; t < T; ++t) {
            double sum_dy_w = 0.0;
            double sum_dy_w_xn = 0.0;
            for (int d = 0; d < d_model; ++d) {
                double dyd = dy[t * d_model + d];
                double xn = c.x_norm[t * d_model + d];
                w.grad[d] += dyd * xn;
                b.grad[d] += dyd;
                double dw = dyd * w.data[d];
                sum_dy_w += dw;
                sum_dy_w_xn += dw * xn;
            }
            double istd = c.inv_std[t];
            for (int d = 0; d < d_model; ++d) {
                double dw = dy[t * d_model + d] * w.data[d];
                double xn = c.x_norm[t * d_model + d];
                dx[t * d_model + d] =
                    (istd / d_model) * (d_model * dw - sum_dy_w - xn * sum_dy_w_xn);
            }
        }
    }

    std::vector<double> forward(const std::vector<double>& x, int T) {
        cached_T = T;
        x_in = x;

        // 1. Pre-LN 1
        std::vector<double> h1;
        layernorm_forward(x_in, T, ln1_w, ln1_b, h1, ln1_c);

        // 2. QKV Projection
        q.assign(T * d_model, 0.0);
        k.assign(T * d_model, 0.0);
        v.assign(T * d_model, 0.0);
        for (int t = 0; t < T; ++t) {
            for (int j = 0; j < 3 * d_model; ++j) {
                double sum = b_qkv.data[j];
                for (int i = 0; i < d_model; ++i) {
                    sum += h1[t * d_model + i] * w_qkv.data[i * (3 * d_model) + j];
                }
                if (j < d_model)
                    q[t * d_model + j] = sum;
                else if (j < 2 * d_model)
                    k[t * d_model + (j - d_model)] = sum;
                else
                    v[t * d_model + (j - 2 * d_model)] = sum;
            }
        }

        // 3. Causal Multi-Head Self-Attention
        double scale = 1.0 / std::sqrt(static_cast<double>(head_dim));
        attn_probs.assign(nhead * T * T, 0.0);
        attn_out.assign(T * d_model, 0.0);

        for (int h = 0; h < nhead; ++h) {
            int offset = h * head_dim;
            for (int t = 0; t < T; ++t) {
                double* p_row = &attn_probs[(h * T + t) * T];
                for (int s = 0; s < T; ++s) {
                    if (s > t) {
                        p_row[s] = -1e9;
                    } else {
                        double dot = 0.0;
                        for (int d = 0; d < head_dim; ++d) {
                            dot += q[t * d_model + offset + d] *
                                   k[s * d_model + offset + d];
                        }
                        p_row[s] = dot * scale;
                    }
                }
                softmax_inplace(p_row, t + 1);
                for (int s = t + 1; s < T; ++s) p_row[s] = 0.0;

                for (int d = 0; d < head_dim; ++d) {
                    double acc = 0.0;
                    for (int s = 0; s <= t; ++s) {
                        acc += p_row[s] * v[s * d_model + offset + d];
                    }
                    attn_out[t * d_model + offset + d] = acc;
                }
            }
        }

        // 4. Output Projection + Residual 1
        x_mid.assign(T * d_model, 0.0);
        for (int t = 0; t < T; ++t) {
            for (int j = 0; j < d_model; ++j) {
                double sum = b_o.data[j];
                for (int i = 0; i < d_model; ++i) {
                    sum += attn_out[t * d_model + i] * w_o.data[i * d_model + j];
                }
                x_mid[t * d_model + j] = x_in[t * d_model + j] + sum;
            }
        }

        // 5. Pre-LN 2
        std::vector<double> h2;
        layernorm_forward(x_mid, T, ln2_w, ln2_b, h2, ln2_c);

        // 6. FFN (Linear -> GELU -> Linear) + Residual 2
        ff_pre.assign(T * d_ff, 0.0);
        ff_act.assign(T * d_ff, 0.0);
        for (int t = 0; t < T; ++t) {
            for (int j = 0; j < d_ff; ++j) {
                double sum = b_ff1.data[j];
                for (int i = 0; i < d_model; ++i) {
                    sum += h2[t * d_model + i] * w_ff1.data[i * d_ff + j];
                }
                ff_pre[t * d_ff + j] = sum;
                ff_act[t * d_ff + j] = gelu(sum);
            }
        }

        std::vector<double> x_out(T * d_model, 0.0);
        for (int t = 0; t < T; ++t) {
            for (int j = 0; j < d_model; ++j) {
                double sum = b_ff2.data[j];
                for (int i = 0; i < d_ff; ++i) {
                    sum += ff_act[t * d_ff + i] * w_ff2.data[i * d_model + j];
                }
                x_out[t * d_model + j] = x_mid[t * d_model + j] + sum;
            }
        }
        return x_out;
    }

    std::vector<double> backward(const std::vector<double>& dx_out) {
        int T = cached_T;

        // 6. FFN2 backward
        std::vector<double> d_ff_act(T * d_ff, 0.0);
        for (int t = 0; t < T; ++t) {
            for (int j = 0; j < d_model; ++j) {
                double g = dx_out[t * d_model + j];
                b_ff2.grad[j] += g;
                for (int i = 0; i < d_ff; ++i) {
                    w_ff2.grad[i * d_model + j] += ff_act[t * d_ff + i] * g;
                    d_ff_act[t * d_ff + i] += g * w_ff2.data[i * d_model + j];
                }
            }
        }

        // GELU + FFN1 backward
        std::vector<double> h2(T * d_model, 0.0);
        for (int t = 0; t < T; ++t) {
            for (int d = 0; d < d_model; ++d) {
                h2[t * d_model + d] = ln2_c.x_norm[t * d_model + d] * ln2_w.data[d] + ln2_b.data[d];
            }
        }
        std::vector<double> dh2(T * d_model, 0.0);
        for (int t = 0; t < T; ++t) {
            for (int j = 0; j < d_ff; ++j) {
                double g = d_ff_act[t * d_ff + j] * gelu_grad(ff_pre[t * d_ff + j]);
                b_ff1.grad[j] += g;
                for (int i = 0; i < d_model; ++i) {
                    w_ff1.grad[i * d_ff + j] += h2[t * d_model + i] * g;
                    dh2[t * d_model + i] += g * w_ff1.data[i * d_ff + j];
                }
            }
        }

        // 5. LN2 backward + Residual 2
        std::vector<double> dx_mid;
        layernorm_backward(dh2, T, ln2_w, ln2_b, ln2_c, dx_mid);
        for (size_t i = 0; i < dx_mid.size(); ++i) dx_mid[i] += dx_out[i];

        // 4. Output Projection backward
        std::vector<double> d_attn_out(T * d_model, 0.0);
        for (int t = 0; t < T; ++t) {
            for (int j = 0; j < d_model; ++j) {
                double g = dx_mid[t * d_model + j];
                b_o.grad[j] += g;
                for (int i = 0; i < d_model; ++i) {
                    w_o.grad[i * d_model + j] += attn_out[t * d_model + i] * g;
                    d_attn_out[t * d_model + i] += g * w_o.data[i * d_model + j];
                }
            }
        }

        // 3. Causal Multi-Head Self-Attention backward
        double scale = 1.0 / std::sqrt(static_cast<double>(head_dim));
        std::vector<double> dq(T * d_model, 0.0);
        std::vector<double> dk(T * d_model, 0.0);
        std::vector<double> dv(T * d_model, 0.0);

        for (int h = 0; h < nhead; ++h) {
            int offset = h * head_dim;
            for (int t = 0; t < T; ++t) {
                const double* p_row = &attn_probs[(h * T + t) * T];
                std::vector<double> dp(t + 1, 0.0);

                for (int s = 0; s <= t; ++s) {
                    double dp_s = 0.0;
                    for (int d = 0; d < head_dim; ++d) {
                        double g = d_attn_out[t * d_model + offset + d];
                        dp_s += g * v[s * d_model + offset + d];
                        dv[s * d_model + offset + d] += p_row[s] * g;
                    }
                    dp[s] = dp_s;
                }

                // Softmax backward
                double dot_p_dp = 0.0;
                for (int s = 0; s <= t; ++s) dot_p_dp += p_row[s] * dp[s];

                for (int s = 0; s <= t; ++s) {
                    double dscore = p_row[s] * (dp[s] - dot_p_dp) * scale;
                    for (int d = 0; d < head_dim; ++d) {
                        dq[t * d_model + offset + d] +=
                            dscore * k[s * d_model + offset + d];
                        dk[s * d_model + offset + d] +=
                            dscore * q[t * d_model + offset + d];
                    }
                }
            }
        }

        // 2. QKV Projection backward
        std::vector<double> h1(T * d_model, 0.0);
        for (int t = 0; t < T; ++t) {
            for (int d = 0; d < d_model; ++d) {
                h1[t * d_model + d] = ln1_c.x_norm[t * d_model + d] * ln1_w.data[d] + ln1_b.data[d];
            }
        }
        std::vector<double> dh1(T * d_model, 0.0);
        for (int t = 0; t < T; ++t) {
            for (int j = 0; j < 3 * d_model; ++j) {
                double g = (j < d_model)
                               ? dq[t * d_model + j]
                               : ((j < 2 * d_model) ? dk[t * d_model + (j - d_model)]
                                                    : dv[t * d_model + (j - 2 * d_model)]);
                b_qkv.grad[j] += g;
                for (int i = 0; i < d_model; ++i) {
                    w_qkv.grad[i * (3 * d_model) + j] += h1[t * d_model + i] * g;
                    dh1[t * d_model + i] += g * w_qkv.data[i * (3 * d_model) + j];
                }
            }
        }

        // 1. LN1 backward + Residual 1
        std::vector<double> dx_in;
        layernorm_backward(dh1, T, ln1_w, ln1_b, ln1_c, dx_in);
        for (size_t i = 0; i < dx_in.size(); ++i) dx_in[i] += dx_mid[i];
        return dx_in;
    }
};

// ============================================================================
// 5. MiniLLM (Decoder-Only Causal Transformer + Weight Tying)
// ============================================================================
class MiniLLM {
public:
    int vocab_size, d_model, nhead, num_layers, max_seq_len, pad_id;
    Tensor token_emb, pos_emb, ln_f_w, ln_f_b;
    std::vector<TransformerBlock> blocks;

    // 逆伝播用キャッシュ
    std::vector<int> cached_ids;
    std::vector<double> cached_h_last;
    LayerNormCache ln_f_c;

    MiniLLM(int vocab_size, int d_model = 32, int nhead = 4, int num_layers = 2,
            int max_seq_len = 16, int pad_id = 0, unsigned int seed = 42)
        : vocab_size(vocab_size), d_model(d_model), nhead(nhead),
          num_layers(num_layers), max_seq_len(max_seq_len), pad_id(pad_id),
          token_emb({vocab_size, d_model}), pos_emb({max_seq_len, d_model}),
          ln_f_w({d_model}, 1.0), ln_f_b({d_model}, 0.0) {
        std::mt19937 rng(seed);
        std::normal_distribution<double> dist(0.0, 0.05);
        for (double& v : token_emb.data) v = dist(rng);
        for (double& v : pos_emb.data) v = dist(rng);

        for (int l = 0; l < num_layers; ++l) {
            blocks.emplace_back(d_model, nhead, d_model * 2, rng);
        }
    }

    // Reference Model 用ディープコピー
    MiniLLM clone_frozen() const {
        MiniLLM copy = *this;
        return copy;
    }

    std::vector<Tensor*> parameters() {
        std::vector<Tensor*> p = {&token_emb, &pos_emb, &ln_f_w, &ln_f_b};
        for (auto& b : blocks) {
            auto bp = b.parameters();
            p.insert(p.end(), bp.begin(), bp.end());
        }
        return p;
    }

    // 順伝播: logits (T * vocab_size) を返す
    std::vector<double> forward(const std::vector<int>& ids) {
        int T = static_cast<int>(ids.size());
        cached_ids = ids;

        std::vector<double> x(T * d_model, 0.0);
        for (int t = 0; t < T; ++t) {
            int tok = ids[t];
            for (int d = 0; d < d_model; ++d) {
                x[t * d_model + d] =
                    token_emb.data[tok * d_model + d] + pos_emb.data[t * d_model + d];
            }
        }

        for (auto& b : blocks) {
            x = b.forward(x, T);
        }

        // Final LayerNorm
        cached_h_last.assign(T * d_model, 0.0);
        ln_f_c.mean.assign(T, 0.0);
        ln_f_c.inv_std.assign(T, 0.0);
        ln_f_c.x_norm.assign(T * d_model, 0.0);
        for (int t = 0; t < T; ++t) {
            double m = 0.0;
            for (int d = 0; d < d_model; ++d) m += x[t * d_model + d];
            m /= d_model;
            ln_f_c.mean[t] = m;
            double var = 0.0;
            for (int d = 0; d < d_model; ++d) {
                double diff = x[t * d_model + d] - m;
                var += diff * diff;
            }
            var /= d_model;
            double istd = 1.0 / std::sqrt(var + 1e-5);
            ln_f_c.inv_std[t] = istd;
            for (int d = 0; d < d_model; ++d) {
                double xn = (x[t * d_model + d] - m) * istd;
                ln_f_c.x_norm[t * d_model + d] = xn;
                cached_h_last[t * d_model + d] = xn * ln_f_w.data[d] + ln_f_b.data[d];
            }
        }

        // LM Head (Weight Tying with token_emb)
        std::vector<double> logits(T * vocab_size, 0.0);
        for (int t = 0; t < T; ++t) {
            for (int v = 0; v < vocab_size; ++v) {
                double dot = 0.0;
                for (int d = 0; d < d_model; ++d) {
                    dot += cached_h_last[t * d_model + d] * token_emb.data[v * d_model + d];
                }
                logits[t * vocab_size + v] = dot;
            }
        }
        return logits;
    }

    // 逆伝播: d_logits (T * vocab_size) から全パラメータの勾配を蓄積
    void backward(const std::vector<double>& d_logits) {
        int T = static_cast<int>(cached_ids.size());

        // LM Head backward (Weight Tying)
        std::vector<double> dh_last(T * d_model, 0.0);
        for (int t = 0; t < T; ++t) {
            for (int v = 0; v < vocab_size; ++v) {
                double g = d_logits[t * vocab_size + v];
                if (g == 0.0) continue;
                for (int d = 0; d < d_model; ++d) {
                    dh_last[t * d_model + d] += g * token_emb.data[v * d_model + d];
                    token_emb.grad[v * d_model + d] += g * cached_h_last[t * d_model + d];
                }
            }
        }

        // Final LayerNorm backward
        std::vector<double> dx(T * d_model, 0.0);
        for (int t = 0; t < T; ++t) {
            double sum_dy_w = 0.0, sum_dy_w_xn = 0.0;
            for (int d = 0; d < d_model; ++d) {
                double dyd = dh_last[t * d_model + d];
                double xn = ln_f_c.x_norm[t * d_model + d];
                ln_f_w.grad[d] += dyd * xn;
                ln_f_b.grad[d] += dyd;
                double dw = dyd * ln_f_w.data[d];
                sum_dy_w += dw;
                sum_dy_w_xn += dw * xn;
            }
            double istd = ln_f_c.inv_std[t];
            for (int d = 0; d < d_model; ++d) {
                double dw = dh_last[t * d_model + d] * ln_f_w.data[d];
                double xn = ln_f_c.x_norm[t * d_model + d];
                dx[t * d_model + d] =
                    (istd / d_model) * (d_model * dw - sum_dy_w - xn * sum_dy_w_xn);
            }
        }

        // Transformer blocks backward (reverse order)
        for (int l = num_layers - 1; l >= 0; --l) {
            dx = blocks[l].backward(dx);
        }

        // Embedding & Positional Embedding backward
        for (int t = 0; t < T; ++t) {
            int tok = cached_ids[t];
            for (int d = 0; d < d_model; ++d) {
                double g = dx[t * d_model + d];
                token_emb.grad[tok * d_model + d] += g;
                pos_emb.grad[t * d_model + d] += g;
            }
        }
    }

    // 自己回帰生成
    std::vector<int> generate(const std::vector<int>& prompt_ids, int max_new_tokens,
                              double temperature, int eos_id, std::mt19937& rng) {
        std::vector<int> seq = prompt_ids;
        for (int step = 0; step < max_new_tokens; ++step) {
            if (static_cast<int>(seq.size()) >= max_seq_len) break;
            auto logits = forward(seq);
            int last_t = static_cast<int>(seq.size()) - 1;
            std::vector<double> probs(vocab_size);
            double inv_temp = 1.0 / std::max(temperature, 1e-4);
            for (int v = 0; v < vocab_size; ++v) {
                probs[v] = (v == pad_id) ? -1e9 : logits[last_t * vocab_size + v] * inv_temp;
            }
            softmax_inplace(probs.data(), vocab_size);

            std::discrete_distribution<int> dist(probs.begin(), probs.end());
            int next_tok = dist(rng);
            seq.push_back(next_tok);
            if (next_tok == eos_id) break;
        }
        return seq;
    }

    // 各予測位置 (t=0..T-2) における正解次トークン ids[t+1] の対数確率
    std::vector<double> get_per_token_logps(const std::vector<int>& ids,
                                            std::vector<double>* out_logits = nullptr) {
        int T = static_cast<int>(ids.size());
        auto logits = forward(ids);
        std::vector<double> logps(T - 1, 0.0);
        for (int t = 0; t < T - 1; ++t) {
            const double* row = &logits[t * vocab_size];
            double lse = log_sum_exp(row, vocab_size);
            logps[t] = row[ids[t + 1]] - lse;
        }
        if (out_logits) *out_logits = std::move(logits);
        return logps;
    }
};

// ============================================================================
// 6. 検証可能報酬関数 (Verifiable Reward)
// ============================================================================
double compute_reward(const std::string& prompt_str, const std::string& completion_str) {
    try {
        std::string expr = prompt_str;
        expr.erase(std::remove(expr.begin(), expr.end(), '='), expr.end());
        size_t plus_pos = expr.find('+');
        if (plus_pos == std::string::npos) return -0.5;
        int a = std::stoi(expr.substr(0, plus_pos));
        int b = std::stoi(expr.substr(plus_pos + 1));
        std::string target = std::to_string(a + b);

        double reward = 0.0;
        if (completion_str == target) reward += 1.0;

        bool all_digits = !completion_str.empty() &&
                          std::all_of(completion_str.begin(), completion_str.end(), ::isdigit);
        if (all_digits)
            reward += 0.2;
        else
            reward -= 0.5;

        if (completion_str.size() > target.size() + 1) reward -= 0.2;
        return reward;
    } catch (...) {
        return -0.5;
    }
}

// ============================================================================
// 7. GRPO トレーナー
// ============================================================================
struct RolloutSample {
    std::vector<int> full_ids;
    std::vector<double> mask;      // 長さ T-1 (completion 部分のみ 1.0)
    std::vector<double> old_logps; // 長さ T-1
    std::vector<double> ref_logps; // 長さ T-1
    double reward = 0.0;
    double advantage = 0.0;
};

struct StepStats {
    double mean_reward = 0.0;
    double loss = 0.0;
    double kl = 0.0;
};

class GRPOTrainer {
public:
    MiniLLM& model;
    MiniLLM ref_model;
    const SimpleTokenizer& tokenizer;
    AdamW optimizer;

    int group_size;
    double clip_eps;
    double beta_kl;
    int grpo_epochs;
    int max_new_tokens;
    double temperature;
    std::mt19937 rng;

    GRPOTrainer(MiniLLM& model, const SimpleTokenizer& tokenizer,
                double lr = 5e-3, int group_size = 8, double clip_eps = 0.2,
                double beta_kl = 0.02, int grpo_epochs = 2,
                int max_new_tokens = 3, double temperature = 1.0,
                unsigned int seed = 123)
        : model(model), ref_model(model.clone_frozen()), tokenizer(tokenizer),
          optimizer(model.parameters(), lr),
          group_size(group_size), clip_eps(clip_eps), beta_kl(beta_kl),
          grpo_epochs(grpo_epochs), max_new_tokens(max_new_tokens),
          temperature(temperature), rng(seed) {}

    StepStats train_step(const std::string& prompt_str) {
        std::vector<int> prompt_ids = tokenizer.encode(prompt_str, false);
        int prompt_len = static_cast<int>(prompt_ids.size());

        // 1. Rollout: グループサイズ G 個のサンプルを生成
        std::vector<RolloutSample> group(group_size);
        double sum_r = 0.0;
        for (int g = 0; g < group_size; ++g) {
            auto full_ids = model.generate(prompt_ids, max_new_tokens, temperature,
                                           tokenizer.eos_id, rng);
            int T = static_cast<int>(full_ids.size());

            std::vector<int> comp_ids(full_ids.begin() + prompt_len, full_ids.end());
            std::string comp_str = tokenizer.decode(comp_ids);

            group[g].full_ids = full_ids;
            group[g].reward = compute_reward(prompt_str, comp_str);
            sum_r += group[g].reward;

            // completion_mask: 最初の生成トークン予測位置 (prompt_len - 1) 以降を 1.0
            group[g].mask.assign(T - 1, 0.0);
            for (int t = prompt_len - 1; t < T - 1; ++t) {
                if (full_ids[t + 1] != tokenizer.pad_id) {
                    group[g].mask[t] = 1.0;
                }
            }

            group[g].old_logps = model.get_per_token_logps(full_ids);
            group[g].ref_logps = ref_model.get_per_token_logps(full_ids);
        }

        // 2. グループ内相対アドバンテージの計算
        double mean_r = sum_r / group_size;
        double var_r = 0.0;
        for (const auto& s : group) {
            double diff = s.reward - mean_r;
            var_r += diff * diff;
        }
        double std_r = std::sqrt(var_r / group_size);
        if (std_r < 1e-6) {
            return {mean_r, 0.0, 0.0};
        }
        for (auto& s : group) {
            s.advantage = (s.reward - mean_r) / (std_r + 1e-8);
        }

        // 3. GRPO 最適化ステップ
        double total_loss = 0.0;
        double total_kl = 0.0;
        int V = model.vocab_size;

        for (int epoch = 0; epoch < grpo_epochs; ++epoch) {
            optimizer.zero_grad();
            double epoch_loss = 0.0;
            double epoch_kl = 0.0;

            for (const auto& s : group) {
                int T = static_cast<int>(s.full_ids.size());
                double seq_len = std::accumulate(s.mask.begin(), s.mask.end(), 0.0);
                if (seq_len < 1.0) continue;

                std::vector<double> logits;
                auto new_logps = model.get_per_token_logps(s.full_ids, &logits);
                std::vector<double> d_logits(T * V, 0.0);

                double sample_loss = 0.0;
                double sample_kl = 0.0;
                double scale = 1.0 / (group_size * seq_len);

                for (int t = 0; t < T - 1; ++t) {
                    if (s.mask[t] == 0.0) continue;

                    double new_lp = new_logps[t];
                    double old_lp = s.old_logps[t];
                    double ref_lp = s.ref_logps[t];
                    double adv = s.advantage;

                    // Policy Ratio & Clipping
                    double log_ratio = std::clamp(new_lp - old_lp, -20.0, 20.0);
                    double ratio = std::exp(log_ratio);

                    double surr1 = ratio * adv;
                    double clipped_ratio = std::clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps);
                    double surr2 = clipped_ratio * adv;

                    double policy_obj = std::min(surr1, surr2);
                    double d_policy_d_new_lp = 0.0;
                    if (surr1 <= surr2) {
                        d_policy_d_new_lp = ratio * adv;
                    } else if (ratio >= 1.0 - clip_eps && ratio <= 1.0 + clip_eps) {
                        d_policy_d_new_lp = ratio * adv;
                    }

                    // KL Divergence (k3 estimator: exp(ref - new) - (ref - new) - 1)
                    double ref_diff = std::clamp(ref_lp - new_lp, -20.0, 20.0);
                    double exp_ref_diff = std::exp(ref_diff);
                    double kl_t = exp_ref_diff - ref_diff - 1.0;
                    double d_kl_d_new_lp = 1.0 - exp_ref_diff;

                    double loss_t = -(policy_obj - beta_kl * kl_t);
                    double d_loss_d_new_lp = -(d_policy_d_new_lp - beta_kl * d_kl_d_new_lp);

                    sample_loss += loss_t;
                    sample_kl += kl_t;

                    // log_softmax の勾配を d_logits へ書き込む
                    double grad_lp = d_loss_d_new_lp * scale;
                    const double* row = &logits[t * V];
                    double lse = log_sum_exp(row, V);
                    int target_id = s.full_ids[t + 1];
                    for (int v = 0; v < V; ++v) {
                        double p = std::exp(row[v] - lse);
                        double ind = (v == target_id) ? 1.0 : 0.0;
                        d_logits[t * V + v] = grad_lp * (ind - p);
                    }
                }

                epoch_loss += sample_loss / seq_len;
                epoch_kl += sample_kl / seq_len;

                model.backward(d_logits);
            }

            optimizer.step();
            total_loss += epoch_loss / group_size;
            total_kl += epoch_kl / group_size;
        }

        return {mean_r, total_loss / grpo_epochs, total_kl / grpo_epochs};
    }
};

// ============================================================================
// 8. メイン実行部
// ============================================================================
int main() {
    SimpleTokenizer tokenizer;
    MiniLLM model(tokenizer.vocab_size,
                  /*d_model=*/32, /*nhead=*/4, /*num_layers=2,*/
                  /*num_layers=*/2, /*max_seq_len=*/16, tokenizer.pad_id, /*seed=*/42);

    GRPOTrainer trainer(model, tokenizer,
                        /*lr=*/5e-3, /*group_size=*/8, /*clip_eps=*/0.2,
                        /*beta_kl=*/0.02, /*grpo_epochs=*/2,
                        /*max_new_tokens=*/3, /*temperature=*/1.0, /*seed=*/123);

    // 1桁の足し算タスクプロンプト
    std::vector<std::string> prompts;
    for (int a = 0; a < 10; ++a) {
        for (int b = 0; b < 10; ++b) {
            prompts.push_back(std::to_string(a) + "+" + std::to_string(b) + "=");
        }
    }

    std::mt19937 rng(999);
    std::uniform_int_distribution<size_t> p_dist(0, prompts.size() - 1);

    std::cout << "Starting C++17 GRPO LLM Training..." << std::endl;
    int num_steps = 400;
    double recent_reward_sum = 0.0;
    int log_interval = 40;

    for (int step = 1; step <= num_steps; ++step) {
        const std::string& p = prompts[p_dist(rng)];
        auto stats = trainer.train_step(p);
        recent_reward_sum += stats.mean_reward;

        if (step % log_interval == 0) {
            std::cout << std::fixed << std::setprecision(4)
                      << "Step " << std::setw(3) << step << "/" << num_steps
                      << " | Recent Avg Reward: " << (recent_reward_sum / log_interval)
                      << " | Loss: " << stats.loss
                      << " | KL: " << stats.kl << std::endl;
            recent_reward_sum = 0.0;
        }
    }

    std::cout << "\n--- 学習後のテスト推論 (Greedy) ---" << std::endl;
    std::vector<std::string> test_cases = {"1+2=", "3+4=", "5+5=", "2+7=", "0+6="};
    for (const auto& p : test_cases) {
        auto p_ids = tokenizer.encode(p, false);
        auto out_ids = model.generate(p_ids, 3, /*temperature=*/1e-3, tokenizer.eos_id, rng);
        std::vector<int> comp_ids(out_ids.begin() + p_ids.size(), out_ids.end());
        std::cout << "Prompt: " << p << "  ->  Model Answer: " << tokenizer.decode(comp_ids) << std::endl;
    }

    return 0;
}