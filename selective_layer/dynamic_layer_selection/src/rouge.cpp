#pragma once
#include <vector>
#include <string>
#include <algorithm>
#include <cmath>

namespace rouge {

// 最長共通部分列（LCS）長を動的計画法で計算
inline int lcs_length(const std::vector<std::string>& X,
                      const std::vector<std::string>& Y) {
    int m = static_cast<int>(X.size());
    int n = static_cast<int>(Y.size());
    std::vector<int> prev(n + 1, 0), curr(n + 1, 0);
    
    for (int i = 1; i <= m; ++i) {
        for (int j = 1; j <= n; ++j) {
            if (X[i - 1] == Y[j - 1]) {
                curr[j] = prev[j - 1] + 1;
            } else {
                curr[j] = std::max(prev[j], curr[j - 1]);
            }
        }
        std::swap(prev, curr);
    }
    return prev[n];
}

// 文字単位LCS（日本語等に対応）
inline int lcs_length_chars(const std::string& a, const std::string& b) {
    int m = static_cast<int>(a.size());
    int n = static_cast<int>(b.size());
    std::vector<int> prev(n + 1, 0), curr(n + 1, 0);
    for (int i = 1; i <= m; ++i) {
        for (int j = 1; j <= n; ++j) {
            if (a[i - 1] == b[j - 1]) {
                curr[j] = prev[j - 1] + 1;
            } else {
                curr[j] = std::max(prev[j], curr[j - 1]);
            }
        }
        std::swap(prev, curr);
    }
    return prev[n];
}

struct RougeLResult {
    double recall;
    double precision;
    double fmeasure;
};

// ROUGE-L F値を計算（beta -> inf でリコール重視）
inline RougeLResult rouge_l(const std::string& reference,
                            const std::string& candidate,
                            double beta = 1e10) {
    int lcs = lcs_length_chars(reference, candidate);
    int m = static_cast<int>(reference.size());
    int n = static_cast<int>(candidate.size());
    
    if (m == 0 || n == 0) return {0.0, 0.0, 0.0};
    
    double R = static_cast<double>(lcs) / m;
    double P = static_cast<double>(lcs) / n;
    
    double F = 0.0;
    if (R > 0 && P > 0) {
        double beta_sq = beta * beta;
        F = (1.0 + beta_sq) * R * P / (R + beta_sq * P);
    }
    return {R, P, F};
}

// トークン列（単語/サブワード単位）でのROUGE-L
inline RougeLResult rouge_l_tokens(const std::vector<std::string>& ref,
                                   const std::vector<std::string>& cand,
                                   double beta = 1e10) {
    int lcs = lcs_length(ref, cand);
    int m = static_cast<int>(ref.size());
    int n = static_cast<int>(cand.size());
    if (m == 0 || n == 0) return {0.0, 0.0, 0.0};
    
    double R = static_cast<double>(lcs) / m;
    double P = static_cast<double>(lcs) / n;
    double F = 0.0;
    if (R > 0 && P > 0) {
        double beta_sq = beta * beta;
        F = (1.0 + beta_sq) * R * P / (R + beta_sq * P);
    }
    return {R, P, F};
}

} // namespace rouge