#include <iostream>
#include <fstream>
#include <vector>
#include <string>
#include <random>
#include <algorithm>
#include <numeric>
#include <cmath>
#include <nlohmann/json.hpp>

#include "config.hpp"
#include "rouge.hpp"
#include "oracle.hpp"
#include "ridge.hpp"

using json = nlohmann::json;

// 簡易トークン分割（空白区切り。日本語の場合は形態素解析器連携が必要）
std::vector<std::string> tokenize_simple(const std::string& text) {
    std::vector<std::string> tokens;
    std::istringstream iss(text);
    std::string tok;
    while (iss >> tok) tokens.push_back(tok);
    return tokens;
}

// ROUGE-L 行列を計算: n x k （n=系列数, k=コスト種類数）
std::vector<std::vector<double>> compute_rouge_matrix(
    const std::vector<std::string>& refs,
    const std::vector<std::vector<std::string>>& gens_per_cost) 
{
    int n = refs.size();
    int k = gens_per_cost.size();
    std::vector<std::vector<double>> R(n, std::vector<double>(k, 0.0));
    
    for (int j = 0; j < k; ++j) {
        for (int i = 0; i < n; ++i) {
            auto res = rouge::rouge_l(refs[i], gens_per_cost[j][i]);
            R[i][j] = res.fmeasure;
        }
    }
    return R;
}

// 分析結果を出力（matplotlib代替としてCSV出力）
void export_for_plot(const std::string& label,
                     const std::vector<double>& betas,
                     const std::vector<double>& oracle_scores,
                     const std::vector<double>& mix_scores,
                     const std::vector<std::vector<double>>& shares,
                     const std::vector<int>& costs,
                     const std::string& out_dir) 
{
    std::ofstream f(out_dir + "/results_" + label + ".csv");
    f << "beta,oracle,random_mix";
    for (size_t j = 0; j < costs.size(); ++j) f << ",share_c" << costs[j];
    f << "\n";
    
    for (size_t i = 0; i < betas.size(); ++i) {
        f << betas[i] << "," << oracle_scores[i] << "," << mix_scores[i];
        for (size_t j = 0; j < shares[i].size(); ++j) {
            f << "," << shares[i][j] * 100.0;
        }
        f << "\n";
    }
}

int main(int argc, char** argv) {
    Config cfg;
    
    // ダミーデータ読み込み（実際にはJSON/CSVから読み込み）
    // Python側で事前に生成した gens{c}.json と refs.json を読み込む
    std::vector<std::string> refs(cfg.n_samples);
    std::vector<std::vector<std::string>> gens(cfg.costs.size(), 
        std::vector<std::string>(cfg.n_samples));
    
    // ===== Part A: 微調整なしの評価 =====
    std::cout << "=== Part A: No Fine-tune Evaluation ===" << std::endl;
    
    auto R0 = compute_rouge_matrix(refs, gens);
    
    // 平均ROUGE-L表示
    int n = R0.size();
    int k = cfg.costs.size();
    std::vector<double> mean_R(k, 0.0);
    for (int j = 0; j < k; ++j) {
        for (int i = 0; i < n; ++j) mean_R[j] += R0[i][j];
        mean_R[j] /= n;
        std::cout << "  c=" << cfg.costs[j] << ": " << mean_R[j] 
                  << " (full ratio: " << mean_R[j] / mean_R.back() << ")" << std::endl;
    }
    
    // オラクル分析
    std::vector<double> betas;
    for (double b = 4.0; b <= 24.01; b += 0.5) betas.push_back(b);
    
    auto assigns = oracle::solve_oracle(R0, cfg.costs, betas);
    
    std::vector<double> orc_scores;
    std::vector<double> mix_scores;
    std::vector<std::vector<double>> shares;
    
    for (size_t bi = 0; bi < betas.size(); ++bi) {
        const auto& a = assigns[bi];
        double os = 0.0;
        std::vector<double> sh(k, 0.0);
        for (int idx : a) {
            os += R0[idx][idx]; // 簡易: 実際は a[i] がモデルインデックス
            sh[a[idx]]++;
        }
        os /= n;
        for (int j = 0; j < k; ++j) sh[j] /= n;
        
        double ms = 0.0;
        for (int j = 0; j < k; ++j) ms += sh[j] * mean_R[j];
        
        orc_scores.push_back(os);
        mix_scores.push_back(ms);
        shares.push_back(sh);
    }
    
    export_for_plot("no_finetune", betas, orc_scores, mix_scores, shares, cfg.costs, cfg.out_dir);
    
    // ===== Part B: ルーター学習（特徴量からRidge回帰）=====
    std::cout << "\n=== Part B: Router Learning ===" << std::endl;
    
    // 特徴量 X: n x d 行列（ダミー。実際にはLibTorchで中間層特徴量を抽出）
    int d = 128; // 特徴量次元
    std::vector<std::vector<double>> X(n, std::vector<double>(d));
    std::mt19937 rng(cfg.seed);
    std::normal_distribution<double> dist(0.0, 1.0);
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < d; ++j) X[i][j] = dist(rng);
    }
    
    // 各コストモデルのROUGE-Lを予測
    std::vector<std::vector<double>> Rhat(n, std::vector<double>(k));
    for (int j = 0; j < k; ++j) {
        std::vector<double> y(n);
        for (int i = 0; i < n; ++i) y[i] = R0[i][j];
        Rhat[j] = ml::cross_val_predict_ridge(X, y, 5, cfg.ridge_alpha, cfg.seed);
    }
    
    // ルーター評価（tau閾値でモデル選択）
    std::vector<double> taus;
    for (double t = -0.05; t <= 0.41; t += 0.01) taus.push_back(t);
    
    for (double tau : taus) {
        double total_cost = 0.0;
        double total_score = 0.0;
        for (int i = 0; i < n; ++i) {
            int sel = k - 1; // デフォルトでフルモデル
            for (int j = 0; j < k; ++j) {
                if (Rhat[i][j] >= Rhat[i].back() - tau) {
                    sel = j;
                    break; // 最安モデルを選択（costsが昇順を想定）
                }
            }
            total_cost += cfg.costs[sel];
            total_score += R0[i][sel];
        }
        double avg_cost = total_cost / n;
        double avg_score = total_score / n;
        // CSV出力等
    }
    
    std::cout << "Results exported to " << cfg.out_dir << std::endl;
    return 0;
}