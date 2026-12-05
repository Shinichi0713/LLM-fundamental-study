#pragma once
#include <vector>
#include <cmath>
#include <random>
#include <algorithm>
#include <numeric>

namespace ml {

// 平均と標準偏差を計算
struct Scaler {
    std::vector<double> mean;
    std::vector<double> scale; // std
    
    void fit(const std::vector<std::vector<double>>& X) {
        int d = X[0].size();
        int n = X.size();
        mean.assign(d, 0.0);
        scale.assign(d, 0.0);
        for (int j = 0; j < d; ++j) {
            for (int i = 0; i < n; ++i) mean[j] += X[i][j];
            mean[j] /= n;
            double var = 0.0;
            for (int i = 0; i < n; ++i) {
                double diff = X[i][j] - mean[j];
                var += diff * diff;
            }
            scale[j] = std::sqrt(var / n);
            if (scale[j] < 1e-9) scale[j] = 1.0;
        }
    }
    
    std::vector<std::vector<double>> transform(const std::vector<std::vector<double>>& X) const {
        std::vector<std::vector<double>> Z = X;
        int d = mean.size();
        for (size_t i = 0; i < Z.size(); ++i) {
            for (int j = 0; j < d; ++j) {
                Z[i][j] = (Z[i][j] - mean[j]) / scale[j];
            }
        }
        return Z;
    }
};

// Ridge回帰（正規方程式: w = (X^T X + alpha I)^{-1} X^T y）
// 簡易実装: 勾配降下法で代用（数値的に安定）
class RidgeRegression {
public:
    double alpha;
    std::vector<double> w;
    double b = 0.0;
    
    RidgeRegression(double a = 1.0) : alpha(a) {}
    
    void fit(const std::vector<std::vector<double>>& X,
             const std::vector<double>& y,
             int epochs = 500,
             double lr = 0.01) 
    {
        int n = X.size();
        int d = X[0].size();
        w.assign(d, 0.0);
        b = 0.0;
        
        for (int ep = 0; ep < epochs; ++ep) {
            std::vector<double> grad_w(d, 0.0);
            double grad_b = 0.0;
            
            for (int i = 0; i < n; ++i) {
                double pred = predict_one(X[i]);
                double err = pred - y[i];
                grad_b += err;
                for (int j = 0; j < d; ++j) {
                    grad_w[j] += err * X[i][j];
                }
            }
            
            grad_b /= n;
            for (int j = 0; j < d; ++j) {
                grad_w[j] = grad_w[j] / n + alpha * w[j];
            }
            
            b -= lr * grad_b;
            for (int j = 0; j < d; ++j) {
                w[j] -= lr * grad_w[j];
            }
        }
    }
    
    double predict_one(const std::vector<double>& x) const {
        double y = b;
        for (size_t j = 0; j < w.size(); ++j) y += w[j] * x[j];
        return y;
    }
    
    std::vector<double> predict(const std::vector<std::vector<double>>& X) const {
        std::vector<double> y(X.size());
        for (size_t i = 0; i < X.size(); ++i) y[i] = predict_one(X[i]);
        return y;
    }
};

// 5分割交差検証予測（cross_val_predict相当）
inline std::vector<double> cross_val_predict_ridge(
    const std::vector<std::vector<double>>& X,
    const std::vector<double>& y,
    int n_folds = 5,
    double alpha = 1000.0,
    int seed = 0) 
{
    int n = X.size();
    std::vector<int> idx(n);
    std::iota(idx.begin(), idx.end(), 0);
    
    // シャッフル
    std::mt19937 rng(seed);
    std::shuffle(idx.begin(), idx.end(), rng);
    
    int fold_size = n / n_folds;
    std::vector<double> preds(n);
    
    for (int fold = 0; fold < n_folds; ++fold) {
        int start = fold * fold_size;
        int end = (fold == n_folds - 1) ? n : (fold + 1) * fold_size;
        
        std::vector<std::vector<double>> X_train;
        std::vector<double> y_train;
        std::vector<std::vector<double>> X_val;
        
        for (int i = 0; i < n; ++i) {
            int pos = std::find(idx.begin(), idx.end(), i) - idx.begin();
            if (pos >= start && pos < end) {
                X_val.push_back(X[i]);
            } else {
                X_train.push_back(X[i]);
                y_train.push_back(y[i]);
            }
        }
        
        Scaler scaler;
        scaler.fit(X_train);
        auto X_train_s = scaler.transform(X_train);
        auto X_val_s = scaler.transform(X_val);
        
        RidgeRegression model(alpha);
        model.fit(X_train_s, y_train, 300, 0.05);
        
        auto fold_preds = model.predict(X_val_s);
        for (size_t i = 0; i < X_val.size(); ++i) {
            // 元のインデックスに戻す
            int orig_idx = -1;
            for (int j = start; j < end; ++j) {
                if (std::find(idx.begin(), idx.end(), orig_idx) != idx.end()) {
                    // 簡易: 順序通りに割り当て
                }
            }
        }
        // 簡易実装: インデックス対応をfold内順序で割り当て
        for (size_t i = 0; i < X_val.size(); ++i) {
            preds[idx[start + i]] = fold_preds[i];
        }
    }
    return preds;
}

} // namespace ml