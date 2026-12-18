// mod_experiment_analyzer.cpp
// ============================================================================
// MoD (Mixture-of-Depths) 縮小実験 — 純粋 C++17 解析・数値パイプライン
// ============================================================================
// Python (PyTorch) 実験コードの「数値計算・FLOPs・データ生成・評価指標・
// ルーティング解析」部分を C++17 で等価実装したものです。
//
// 【含まれるもの】
//   - FLOPs 概算（isoFLOP 比較用、Python版と同一式）
//   - 合成データ生成（マルコフ連鎖、Python SyntheticTokenDataset 相当）
//   - top-k 選択・ルーター/予測器の順伝播（簡易MLP、重み固定乱数）
//   - Softmax / Log-Softmax / 交差エントロピー / Perplexity
//   - ルーティング解析（エントロピー vs ルーティング回数の相関）
//   - 結果の JSON 出力（Python 実験との連携用）
//
// 【含まれないもの】
//   - PyTorch nn.Module / 自動微分 / CUDA カーネル / 学習ループ
//     → これらは libtorch + 数万行のフレームワークコードが必要で、
//       1ファイルの純粋 C++ では非現実です。
//   - 代わりに「Python で学習 → JSON で結果保存 → C++ で解析」という
//     2段階構成を推奨します。
//
// コンパイル:
//   g++ -std=c++17 -O2 -o mod_experiment_analyzer mod_experiment_analyzer.cpp
// 実行:
//   ./mod_experiment_analyzer
// ============================================================================

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <vector>

using namespace std;

// ============================================================================
// 1. 設定構造体 (CFG 相当)
// ============================================================================
struct Config {
    // モデル構造
    int vocab_size = 4096;
    int n_layer = 6;
    int n_head = 4;
    int n_embd = 256;
    int block_size = 512;

    // MoD
    bool use_mod = true;
    bool mod_every_other = true;
    double mod_capacity_ratio = 0.125;
    int mod_router_dim = 64;
    double mod_aux_loss_weight = 0.001;

    // 学習・評価
    int batch_size = 32;
    int max_iters = 5000;

    // データ
    int num_train_samples = 50000;
    int num_val_samples = 5000;

    // シード
    uint32_t seed = 0;
};

// ============================================================================
// 2. FLOPs 概算 (Python estimate_flops_per_step と等価)
// ============================================================================
struct FLOPResult {
    double fwd_per_seq;      // 1系列あたり forward FLOPs
    double train_per_step;   // 1ステップあたり学習 FLOPs (forward*3)
    double mod_ratio;        // MoD / Dense の FLOPs 比
};

static double estimate_flops_dense(const Config& c) {
    double B = c.batch_size;
    double S = c.block_size;
    double V = c.vocab_size;
    double L = c.n_layer;
    double D = c.n_embd;
    double H = c.n_head;
    double Dh = D / H;

    // Embedding (lookup 概算)
    double embed = B * S * D;

    // 1層あたり
    double qkv = 3.0 * B * S * D * D;
    double attn_scores = 2.0 * B * H * S * S * Dh;  // = 2 B S^2 D
    double out_proj = B * S * D * D;
    double mlp = 8.0 * B * S * D * D;  // up+down, 中間4D
    double norm = 2.0 * B * S * D;
    double layer = qkv + attn_scores + out_proj + mlp + norm;

    double output_head = B * S * D * V;
    return embed + layer * L + output_head;
}

static double estimate_flops_mod(const Config& c, double cap_ratio, int route_every) {
    double B = c.batch_size;
    double S = c.block_size;
    double V = c.vocab_size;
    double L = c.n_layer;
    double D = c.n_embd;
    double H = c.n_head;
    double Dh = D / H;
    double k = max(1.0, S * cap_ratio);

    double embed = B * S * D;
    double output_head = B * S * D * V;

    double total_layer = 0.0;
    for (int i = 0; i < c.n_layer; ++i) {
        bool routed = c.use_mod && ((i + 1) % route_every == 0);
        if (!routed) {
            double qkv = 3.0 * B * S * D * D;
            double attn_scores = 2.0 * B * H * S * S * Dh;
            double out_proj = B * S * D * D;
            double mlp = 8.0 * B * S * D * D;
            double norm = 2.0 * B * S * D;
            total_layer += qkv + attn_scores + out_proj + mlp + norm;
        } else {
            // MoD層: linear部分は k/S 倍、attention scoreも k/S 倍 (Queryがk個)
            double ratio = k / S;
            double qkv = 3.0 * B * k * D * D;
            double attn_scores = 2.0 * B * H * k * S * Dh;
            double out_proj = B * k * D * D;
            double mlp = 8.0 * B * k * D * D;
            double norm = 2.0 * B * k * D;
            double router = B * S * (D * c.mod_router_dim + c.mod_router_dim);
            total_layer += qkv + attn_scores + out_proj + mlp + norm + router;
        }
    }
    return embed + total_layer + output_head;
}

static FLOPResult compute_flops(const Config& c, double cap_ratio, int route_every) {
    FLOPResult r;
    double dense = estimate_flops_dense(c);
    double mod = estimate_flops_mod(c, cap_ratio, route_every);
    r.fwd_per_seq = mod;
    r.train_per_step = mod * 3.0;  // forward + backward 概算
    r.mod_ratio = mod / dense;
    return r;
}

// ============================================================================
// 3. 合成データ生成 (Python SyntheticTokenDataset / Markov chain 相当)
// ============================================================================
struct SyntheticDataset {
    vector<vector<int>> xs;  // 入力系列
    vector<vector<int>> ys;  // 教師ラベル（1つ右シフト）
    int vocab;
    int seq_len;

    SyntheticDataset(int n_samples, int vocab_, int seq_len_, uint32_t seed)
        : vocab(vocab_), seq_len(seq_len_) {
        mt19937_64 rng(seed);
        uniform_int_distribution<int> dist(0, vocab - 1);
        // 遷移テーブル: 各トークンから4つの後続候補
        vector<array<int,4>> succ(vocab);
        for (int v = 0; v < vocab; ++v)
            for (int j = 0; j < 4; ++j)
                succ[v][j] = dist(rng) % vocab;

        xs.reserve(n_samples);
        ys.reserve(n_samples);
        for (int i = 0; i < n_samples; ++i) {
            vector<int> x(seq_len);
            vector<int> y(seq_len);
            int cur = dist(rng) % vocab;
            for (int t = 0; t < seq_len; ++t) {
                x[t] = cur;
                int branch = dist(rng) % 4;
                cur = succ[cur][branch];
                y[t] = cur;
            }
            xs.push_back(move(x));
            ys.push_back(move(y));
        }
    }
};

// ============================================================================
// 4. ユーティリティ: Softmax, LogSoftmax, CrossEntropy
// ============================================================================
static void softmax(const vector<double>& logits, vector<double>& out) {
    double mx = *max_element(logits.begin(), logits.end());
    double sum = 0.0;
    out.resize(logits.size());
    for (size_t i = 0; i < logits.size(); ++i) {
        out[i] = exp(logits[i] - mx);
        sum += out[i];
    }
    for (auto& v : out) v /= sum;
}

static void log_softmax(const vector<double>& logits, vector<double>& out) {
    softmax(logits, out);
    for (auto& v : out) v = log(max(v, 1e-10));
}

static double cross_entropy_loss(const vector<double>& log_probs, int target) {
    return -log_probs[target];
}

static double compute_perplexity(const vector<double>& losses) {
    double sum = 0.0;
    for (double v : losses) sum += v;
    return exp(sum / losses.size());
}

// ============================================================================
// 5. top-k 選択 (Python torch.topk 相当)
// ============================================================================
static vector<int> topk_indices(const vector<double>& scores, int k) {
    int n = (int)scores.size();
    k = min(k, n);
    vector<pair<double,int>> arr;
    arr.reserve(n);
    for (int i = 0; i < n; ++i) arr.emplace_back(scores[i], i);
    // 降順で上位k個
    partial_sort(arr.begin(), arr.begin() + k, arr.end(),
        [](const auto& a, const auto& b){ return a.first > b.first; });
    vector<int> idx(k);
    for (int i = 0; i < k; ++i) idx[i] = arr[i].second;
    return idx;
}

static vector<char> topk_mask(const vector<double>& scores, int k) {
    vector<int> idx = topk_indices(scores, k);
    vector<char> mask(scores.size(), 0);
    for (int i : idx) mask[i] = 1;
    return mask;
}

// ============================================================================
// 6. 簡易ルーター / 予測器 (順伝播のみ、重みは乱数固定)
// ============================================================================
struct LinearLayer {
    int in_features, out_features;
    vector<double> weight;  // out x in
    vector<double> bias;    // out

    LinearLayer(int in_, int out_, mt19937_64& rng)
        : in_features(in_), out_features(out_) {
        normal_distribution<double> dist(0.0, 0.02);
        weight.resize(out_ * in_);
        bias.resize(out_);
        for (auto& w : weight) w = dist(rng);
        for (auto& b : bias) b = 0.0;
    }

    vector<double> forward(const vector<double>& x) const {
        vector<double> y(out_features, 0.0);
        for (int o = 0; o < out_features; ++o) {
            double sum = bias[o];
            for (int i = 0; i < in_features; ++i)
                sum += x[i] * weight[o * in_features + i];
            y[o] = sum;
        }
        return y;
    }
};

struct SimpleMLP {
    LinearLayer fc1, fc2;
    SimpleMLP(int in_, int hidden_, int out_, mt19937_64& rng)
        : fc1(in_, hidden_, rng), fc2(hidden_, out_, rng) {}

    double forward_scalar(const vector<double>& x) const {
        auto h = fc1.forward(x);
        for (auto& v : h) v = max(0.0, v);  // ReLU (Python GELU の簡易版)
        auto o = fc2.forward(h);
        return o.empty() ? 0.0 : o[0];
    }
};

// ============================================================================
// 7. ルーティング解析 (E4 相当)
// ============================================================================
static double pearson_correlation(const vector<double>& x, const vector<double>& y) {
    size_t n = x.size();
    if (n != y.size() || n == 0) return 0.0;
    double mx = accumulate(x.begin(), x.end(), 0.0) / n;
    double my = accumulate(y.begin(), y.end(), 0.0) / n;
    double num = 0.0, denx = 0.0, deny = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double dx = x[i] - mx;
        double dy = y[i] - my;
        num += dx * dy;
        denx += dx * dx;
        deny += dy * dy;
    }
    if (denx == 0.0 || deny == 0.0) return 0.0;
    return num / sqrt(denx * deny);
}

// 簡易 Spearman: ランク変換後の Pearson
static double spearman_correlation(vector<double> x, vector<double> y) {
    size_t n = x.size();
    if (n != y.size() || n == 0) return 0.0;
    auto rankify = [](vector<double> v) {
        size_t n = v.size();
        vector<pair<double,size_t>> arr;
        for (size_t i = 0; i < n; ++i) arr.emplace_back(v[i], i);
        sort(arr.begin(), arr.end());
        vector<double> rank(n);
        for (size_t i = 0; i < n; ++i) rank[arr[i].second] = static_cast<double>(i) + 1.0;
        return rank;
    };
    auto rx = rankify(x);
    auto ry = rankify(y);
    return pearson_correlation(rx, ry);
}

// ============================================================================
// 8. JSON 出力 (簡易実装)
// ============================================================================
static string to_json_string(const string& s) {
    string r = "\"";
    for (char c : s) {
        if (c == '\\' || c == '"') { r += '\\'; r += c; }
        else if (c == '\n') r += "\\n";
        else if (c == '\r') r += "\\r";
        else if (c == '\t') r += "\\t";
        else r += c;
    }
    r += "\"";
    return r;
}

static void save_json(const string& path,
                      const Config& cfg,
                      const FLOPResult& fr,
                      double ce_loss,
                      double ppl,
                      double routing_corr) {
    ofstream ofs(path);
    if (!ofs) { cerr << "Failed to open " << path << endl; return; }
    ofs << fixed << setprecision(6);
    ofs << "{\n";
    ofs << "  " << to_json_string("config") << ": {\n";
    ofs << "    " << to_json_string("vocab_size") << ": " << cfg.vocab_size << ",\n";
    ofs << "    " << to_json_string("n_layer") << ": " << cfg.n_layer << ",\n";
    ofs << "    " << to_json_string("n_embd") << ": " << cfg.n_embd << ",\n";
    ofs << "    " << to_json_string("block_size") << ": " << cfg.block_size << ",\n";
    ofs << "    " << to_json_string("capacity_ratio") << ": " << cfg.mod_capacity_ratio << "\n";
    ofs << "  },\n";
    ofs << "  " << to_json_string("flops") << ": {\n";
    ofs << "    " << to_json_string("fwd_per_seq") << ": " << fr.fwd_per_seq << ",\n";
    ofs << "    " << to_json_string("train_per_step") << ": " << fr.train_per_step << ",\n";
    ofs << "    " << to_json_string("mod_vs_dense_ratio") << ": " << fr.mod_ratio << "\n";
    ofs << "  },\n";
    ofs << "  " << to_json_string("metrics") << ": {\n";
    ofs << "    " << to_json_string("cross_entropy") << ": " << ce_loss << ",\n";
    ofs << "    " << to_json_string("perplexity") << ": " << ppl << ",\n";
    ofs << "    " << to_json_string("routing_entropy_correlation") << ": " << routing_corr << "\n";
    ofs << "  }\n";
    ofs << "}\n";
}

// ============================================================================
// 9. E0 検証テスト
// ============================================================================
static bool run_e0_verification(const Config& cfg) {
    cout << "============================================================\n";
    cout << "E0: Verification Tests (C++ equivalent)\n";
    cout << "============================================================\n";
    bool ok = true;

    // Test 1: top-k mask size check
    {
        vector<double> scores(cfg.block_size);
        iota(scores.begin(), scores.end(), 0.0);  // 0,1,2,...
        int k = max(1, (int)(cfg.block_size * cfg.mod_capacity_ratio));
        auto mask = topk_mask(scores, k);
        int cnt = count(mask.begin(), mask.end(), 1);
        bool pass = (cnt == k);
        cout << "[Test 1] top-k mask count = " << cnt << " (expected " << k << "): "
             << (pass ? "PASS" : "FAIL") << "\n";
        ok &= pass;
    }

    // Test 2: top-k selection is deterministic for same scores
    {
        vector<double> scores = {0.1, 0.5, 0.2, 0.9, 0.3};
        auto idx1 = topk_indices(scores, 2);
        auto idx2 = topk_indices(scores, 2);
        bool pass = (idx1 == idx2);
        cout << "[Test 2] top-k determinism: " << (pass ? "PASS" : "FAIL") << "\n";
        ok &= pass;
    }

    // Test 3: FLOPs ratio sanity check
    {
        auto fr = compute_flops(cfg, 1.0, 1);  // capacity=100% -> ~1.0
        bool pass = (fr.mod_ratio > 0.95 && fr.mod_ratio < 1.05);
        cout << "[Test 3] capacity=1.0 => FLOPs ratio = " << fixed << setprecision(4)
             << fr.mod_ratio << ": " << (pass ? "PASS" : "FAIL") << "\n";
        ok &= pass;
    }

    // Test 4: capacity=0.125 reduces FLOPs
    {
        auto fr = compute_flops(cfg, 0.125, 2);
        bool pass = (fr.mod_ratio < 0.9);
        cout << "[Test 4] capacity=0.125,every2 => FLOPs ratio = " << fr.mod_ratio
             << ": " << (pass ? "PASS" : "FAIL") << "\n";
        ok &= pass;
    }

    cout << "\nE0 Summary: " << (ok ? "ALL PASSED" : "SOME FAILED") << "\n\n";
    return ok;
}

// ============================================================================
// 10. E1/E2: FLOPs 比較テーブル
// ============================================================================
static void run_e1_e2_flops_table(const Config& cfg) {
    cout << "============================================================\n";
    cout << "E1/E2: FLOPs Comparison Table (C++ analytic)\n";
    cout << "============================================================\n";
    vector<double> caps = {0.125, 0.25, 0.5, 0.875};
    vector<int> everys = {2, 1};

    cout << setw(20) << "config"
         << setw(12) << "cap"
         << setw(12) << "every"
         << setw(18) << "fwd_MFLOPs"
         << setw(18) << "train_GFLOPs"
         << setw(12) << "ratio"
         << "\n";
    cout << string(90, '-') << "\n";

    auto base_fr = compute_flops(cfg, 1.0, 1);
    cout << setw(20) << "dense"
         << setw(12) << "1.0"
         << setw(12) << "-"
         << setw(18) << fixed << setprecision(2) << base_fr.fwd_per_seq / 1e6
         << setw(18) << base_fr.train_per_step / 1e9
         << setw(12) << "1.000"
         << "\n";

    for (double cap : caps) {
        for (int ev : everys) {
            auto fr = compute_flops(cfg, cap, ev);
            string label = "mod_" + to_string((int)(cap * 1000)) + "_every" + to_string(ev);
            cout << setw(20) << label
                 << setw(12) << cap
                 << setw(12) << ev
                 << setw(18) << fr.fwd_per_seq / 1e6
                 << setw(18) << fr.train_per_step / 1e9
                 << setw(12) << fixed << setprecision(4) << fr.mod_ratio
                 << "\n";
        }
    }
    cout << "\n";
}

// ============================================================================
// 11. E3/E4: 合成データ + 簡易ルーティング解析デモ
// ============================================================================
static void run_e3_e4_demo(const Config& cfg) {
    cout << "============================================================\n";
    cout << "E3/E4: Synthetic Data + Routing Analysis Demo\n";
    cout << "============================================================\n";

    // 小さなデータセット生成
    int n_demo = 100;
    SyntheticDataset ds(n_demo, cfg.vocab_size, cfg.block_size, cfg.seed);
    cout << "Generated " << n_demo << " sequences (vocab=" << cfg.vocab_size
         << ", len=" << cfg.block_size << ")\n";

    // 簡易ルーター・予測器 (重み固定乱数)
    mt19937_64 rng(cfg.seed);
    SimpleMLP router(cfg.n_embd, cfg.mod_router_dim, 1, rng);
    SimpleMLP predictor(cfg.n_embd, cfg.mod_router_dim / 2, 1, rng);

    // ダミーの隠れ状態 (実際はPython側のモデル出力を使う)
    // ここでは正規分布乱数で代用
    normal_distribution<double> h_dist(0.0, 1.0);
    int k = max(1, (int)(cfg.block_size * cfg.mod_capacity_ratio));

    vector<double> all_ce;
    vector<double> all_entropy;
    vector<double> all_routing_counts;

    for (int s = 0; s < min(n_demo, 10); ++s) {  // 10系列だけデモ
        // ダミー隠れ状態
        vector<vector<double>> h(cfg.block_size, vector<double>(cfg.n_embd));
        for (int t = 0; t < cfg.block_size; ++t)
            for (int d = 0; d < cfg.n_embd; ++d)
                h[t][d] = h_dist(rng);

        // ルータースコア
        vector<double> r_scores(cfg.block_size);
        for (int t = 0; t < cfg.block_size; ++t)
            r_scores[t] = router.forward_scalar(h[t]);

        // top-k マスク
        auto mask = topk_mask(r_scores, k);

        // 予測器スコア (causal)
        vector<double> p_scores(cfg.block_size);
        for (int t = 0; t < cfg.block_size; ++t)
            p_scores[t] = predictor.forward_scalar(h[t]);

        // ダミー logits -> softmax -> CE (ランダムターゲットでデモ)
        vector<double> ce_seq;
        for (int t = 0; t < cfg.block_size; ++t) {
            vector<double> logits(cfg.vocab_size);
            for (int v = 0; v < cfg.vocab_size; ++v)
                logits[v] = h_dist(rng);
            vector<double> log_p;
            log_softmax(logits, log_p);
            int target = ds.ys[s][t];
            ce_seq.push_back(cross_entropy_loss(log_p, target));
        }
        double avg_ce = accumulate(ce_seq.begin(), ce_seq.end(), 0.0) / ce_seq.size();
        all_ce.push_back(avg_ce);

        // エントロピー (ダミー)
        all_entropy.push_back(accumulate(r_scores.begin(), r_scores.end(), 0.0) / r_scores.size());

        // ルーティング回数 (この系列では各トークン 0 or 1)
        int rc = count(mask.begin(), mask.end(), 1);
        all_routing_counts.push_back(static_cast<double>(rc) / cfg.block_size);
    }

    double mean_ce = accumulate(all_ce.begin(), all_ce.end(), 0.0) / all_ce.size();
    double ppl = exp(mean_ce);
    double corr = pearson_correlation(all_entropy, all_routing_counts);

    cout << "Mean Cross-Entropy (demo): " << fixed << setprecision(4) << mean_ce << "\n";
    cout << "Perplexity (demo):         " << ppl << "\n";
    cout << "Entropy-Routing corr:      " << corr << "\n";
    cout << "(Note: dummy hidden states -> values are illustrative only)\n\n";

    // JSON 保存
    string out_path = "mod_cpp_results.json";
    auto fr = compute_flops(cfg, cfg.mod_capacity_ratio, cfg.mod_every_other ? 2 : 1);
    save_json(out_path, cfg, fr, mean_ce, ppl, corr);
    cout << "Results saved to: " << out_path << "\n\n";
}

// ============================================================================
// 12. main
// ============================================================================
int main(int argc, char** argv) {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);

    cout << "============================================================\n";
    cout << "MoD Experiment Analyzer (C++17 pure numeric pipeline)\n";
    cout << "============================================================\n";
    cout << "This is the C++ equivalent of the Python numerical components:\n";
    cout << "  - FLOPs estimation (isoFLOP comparison)\n";
    cout << "  - Synthetic data generation (Markov chain)\n";
    cout << "  - top-k routing selection\n";
    cout << "  - Softmax / CrossEntropy / Perplexity\n";
    cout << "  - Routing analysis (correlation)\n";
    cout << "  - JSON result export\n";
    cout << "\n";
    cout << "PyTorch training loop is NOT included (requires libtorch).\n";
    cout << "Recommended workflow: Python trains -> JSON -> C++ analyzes.\n";
    cout << "============================================================\n\n";

    Config cfg;
    if (argc > 1) cfg.mod_capacity_ratio = stod(argv[1]);
    if (argc > 2) cfg.n_layer = stoi(argv[2]);
    if (argc > 3) cfg.n_embd = stoi(argv[3]);

    bool e0_ok = run_e0_verification(cfg);
    run_e1_e2_flops_table(cfg);
    run_e3_e4_demo(cfg);

    cout << "============================================================\n";
    cout << "All C++ demos finished.\n";
    cout << "Next step: compile with Python experiment JSON output and run\n";
    cout << "  ./mod_experiment_analyzer <capacity> <n_layer> <n_embd>\n";
    cout << "============================================================\n";
    return e0_ok ? 0 : 1;
}
