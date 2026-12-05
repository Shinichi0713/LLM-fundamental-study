// ============================================================
// dynamic_layer_selection_analyzer.cpp
// Dynamic Layer Selection (Glavas et al., arXiv:2410.20022)
// C++17 equivalent of the Python analysis pipeline
//
// This implements the core algorithmic components:
//   - Uniform layer skipping pattern generation (Eq. 2)
//   - ROUGE-L (LCS-based F-measure)
//   - Multiple-choice knapsack DP for oracle allocation
//   - Diagnostic metrics (repetition collapse detection)
//   - 5-condition ablation analysis
//
// Build:
//   g++ -std=c++17 -O2 -o dls_analyzer dynamic_layer_selection_analyzer.cpp
//
// Usage:
//   ./dls_analyzer <config.json>
//
// The JSON format expects:
//   {
//     "refs": ["reference text 1", "reference text 2", ...],
//     "conditions": {
//       "AS": { "4": ["gen1", ...], "8": [...], "12": [...], "24": [...] },
//       "AF": { ... },
//       ...
//     }
//   }
// ============================================================

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <map>
#include <numeric>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <vector>

// ------------------------------------------------------------------
// Minimal JSON parser (header-only equivalent using nlohmann/json)
// For production, use: https://github.com/nlohmann/json
// Here we provide a minimal implementation to keep the file self-contained
// ------------------------------------------------------------------
namespace json {

enum class Type { Null, Bool, Number, String, Array, Object };

struct Value {
    Type type = Type::Null;
    bool b_val = false;
    double n_val = 0.0;
    std::string s_val;
    std::vector<Value> a_val;
    std::map<std::string, Value> o_val;

    Value() = default;
    Value(bool v) : type(Type::Bool), b_val(v) {}
    Value(double v) : type(Type::Number), n_val(v) {}
    Value(const std::string& v) : type(Type::String), s_val(v) {}
    Value(const char* v) : type(Type::String), s_val(v) {}

    bool is_null() const { return type == Type::Null; }
    bool is_bool() const { return type == Type::Bool; }
    bool is_number() const { return type == Type::Number; }
    bool is_string() const { return type == Type::String; }
    bool is_array() const { return type == Type::Array; }
    bool is_object() const { return type == Type::Object; }

    size_t size() const {
        if (type == Type::Array) return a_val.size();
        if (type == Type::Object) return o_val.size();
        return 0;
    }

    bool has(const std::string& key) const {
        return type == Type::Object && o_val.count(key);
    }

    const Value& operator[](const std::string& key) const {
        static Value null;
        if (type != Type::Object) return null;
        auto it = o_val.find(key);
        return (it != o_val.end()) ? it->second : null;
    }
    Value& operator[](const std::string& key) {
        type = Type::Object;
        return o_val[key];
    }

    const Value& operator[](size_t idx) const {
        static Value null;
        if (type != Type::Array || idx >= a_val.size()) return null;
        return a_val[idx];
    }
    Value& operator[](size_t idx) {
        type = Type::Array;
        if (idx >= a_val.size()) a_val.resize(idx + 1);
        return a_val[idx];
    }

    void push_back(const Value& v) {
        type = Type::Array;
        a_val.push_back(v);
    }
};

// Simple JSON writer
void dump(const Value& v, std::ostream& out, int indent = 0);
void dump_indent(std::ostream& out, int indent) {
    for (int i = 0; i < indent; ++i) out << "  ";
}
void dump_string(const std::string& s, std::ostream& out) {
    out << '"';
    for (char c : s) {
        switch (c) {
            case '"': out << "\\\""; break;
            case '\\': out << "\\\\"; break;
            case '\b': out << "\\b"; break;
            case '\f': out << "\\f"; break;
            case '\n': out << "\\n"; break;
            case '\r': out << "\\r"; break;
            case '\t': out << "\\t"; break;
            default: out << c;
        }
    }
    out << '"';
}
void dump(const Value& v, std::ostream& out, int indent) {
    switch (v.type) {
        case Type::Null: out << "null"; break;
        case Type::Bool: out << (v.b_val ? "true" : "false"); break;
        case Type::Number: {
            if (std::floor(v.n_val) == v.n_val) {
                out << static_cast<long long>(v.n_val);
            } else {
                out << v.n_val;
            }
            break;
        }
        case Type::String: dump_string(v.s_val, out); break;
        case Type::Array: {
            out << "[\n";
            for (size_t i = 0; i < v.a_val.size(); ++i) {
                dump_indent(out, indent + 1);
                dump(v.a_val[i], out, indent + 1);
                if (i + 1 < v.a_val.size()) out << ",";
                out << "\n";
            }
            dump_indent(out, indent);
            out << "]";
            break;
        }
        case Type::Object: {
            out << "{\n";
            size_t i = 0;
            for (const auto& [key, val] : v.o_val) {
                dump_indent(out, indent + 1);
                dump_string(key, out);
                out << ": ";
                dump(val, out, indent + 1);
                if (++i < v.o_val.size()) out << ",";
                out << "\n";
            }
            dump_indent(out, indent);
            out << "}";
            break;
        }
    }
}

// Simple JSON parser (minimal)
class Parser {
    const std::string& s;
    size_t pos;
public:
    Parser(const std::string& str) : s(str), pos(0) {}
    Value parse() { skip(); return parse_value(); }
private:
    void skip() { while (pos < s.size() && isspace(s[pos])) ++pos; }
    Value parse_value() {
        skip();
        if (pos >= s.size()) return Value();
        char c = s[pos];
        if (c == '{') return parse_object();
        if (c == '[') return parse_array();
        if (c == '"') return parse_string();
        if (c == 't' || c == 'f') return parse_bool();
        if (c == 'n') { pos += 4; return Value(); }
        return parse_number();
    }
    Value parse_object() {
        Value v;
        v.type = Type::Object;
        ++pos; // skip '{'
        while (true) {
            skip();
            if (pos < s.size() && s[pos] == '}') { ++pos; break; }
            auto key = parse_string().s_val;
            skip(); ++pos; // skip ':'
            v.o_val[key] = parse_value();
            skip();
            if (pos < s.size() && s[pos] == ',') { ++pos; continue; }
            if (pos < s.size() && s[pos] == '}') { ++pos; break; }
        }
        return v;
    }
    Value parse_array() {
        Value v;
        v.type = Type::Array;
        ++pos; // skip '['
        while (true) {
            skip();
            if (pos < s.size() && s[pos] == ']') { ++pos; break; }
            v.a_val.push_back(parse_value());
            skip();
            if (pos < s.size() && s[pos] == ',') { ++pos; continue; }
            if (pos < s.size() && s[pos] == ']') { ++pos; break; }
        }
        return v;
    }
    Value parse_string() {
        Value v("");
        v.type = Type::String;
        ++pos; // skip '"'
        while (pos < s.size() && s[pos] != '"') {
            if (s[pos] == '\\' && pos + 1 < s.size()) {
                char e = s[pos + 1];
                if (e == 'n') v.s_val += '\n';
                else if (e == 't') v.s_val += '\t';
                else if (e == 'r') v.s_val += '\r';
                else v.s_val += e;
                pos += 2;
            } else {
                v.s_val += s[pos++];
            }
        }
        ++pos; // skip '"'
        return v;
    }
    Value parse_bool() {
        if (s.compare(pos, 4, "true") == 0) { pos += 4; return Value(true); }
        if (s.compare(pos, 5, "false") == 0) { pos += 5; return Value(false); }
        return Value();
    }
    Value parse_number() {
        size_t end = pos;
        while (end < s.size() && (isdigit(s[end]) || s[end] == '.' || s[end] == 'e' || s[end] == 'E' || s[end] == '-' || s[end] == '+')) ++end;
        double val = std::stod(s.substr(pos, end - pos));
        pos = end;
        return Value(val);
    }
};

Value parse(const std::string& s) { return Parser(s).parse(); }

} // namespace json

// ------------------------------------------------------------------
// Utility functions
// ------------------------------------------------------------------
std::string read_file(const std::string& path) {
    std::ifstream f(path);
    if (!f) { std::cerr << "Cannot open: " << path << "\n"; std::exit(1); }
    return std::string((std::istreambuf_iterator<char>(f)),
                        std::istreambuf_iterator<char>());
}

std::vector<std::string> split_words(const std::string& s) {
    std::vector<std::string> words;
    std::istringstream iss(s);
    std::string w;
    while (iss >> w) words.push_back(w);
    return words;
}

// ------------------------------------------------------------------
// 1. Uniform layer skipping pattern (Eq. 2 from the paper)
// ------------------------------------------------------------------
std::vector<int> uniform_pattern(int L, int c) {
    std::vector<int> U(L, 0);
    U[0] = 1; // layer 0 (1st layer) is always executed
    int cnt = 1;
    for (int l = 1; l < L; ++l) {
        double threshold = static_cast<double>(l) * c / L;
        if (cnt <= static_cast<int>(threshold + 1e-9)) {
            U[l] = 1;
            ++cnt;
        }
    }
    return U;
}

std::vector<int> get_keep_layers(int L, int c) {
    std::vector<int> U = uniform_pattern(L, c);
    std::vector<int> keep;
    for (int i = 0; i < L; ++i) {
        if (U[i]) keep.push_back(i);
    }
    return keep;
}

// ------------------------------------------------------------------
// 2. ROUGE-L: LCS-based F-measure (simplified, token = word)
// ------------------------------------------------------------------
double lcs_ratio(const std::vector<std::string>& a,
                 const std::vector<std::string>& b) {
    int n = a.size(), m = b.size();
    if (n == 0 || m == 0) return 0.0;
    std::vector<int> prev(m + 1, 0), curr(m + 1, 0);
    for (int i = 1; i <= n; ++i) {
        for (int j = 1; j <= m; ++j) {
            if (a[i - 1] == b[j - 1]) {
                curr[j] = prev[j - 1] + 1;
            } else {
                curr[j] = std::max(prev[j], curr[j - 1]);
            }
        }
        std::swap(prev, curr);
    }
    return static_cast<double>(prev[m]);
}

double rouge_l(const std::string& ref, const std::string& hyp) {
    auto r = split_words(ref);
    auto h = split_words(hyp);
    if (r.empty() || h.empty()) return 0.0;
    double lcs = lcs_ratio(r, h);
    double R = lcs / r.size();               // recall
    double P = lcs / h.size();               // precision
    if (R <= 0 || P <= 0) return 0.0;
    double beta = P / R;
    double denom = 1.0 + beta * beta;
    return (1.0 + beta * beta) * R * P / denom; // F-measure
}

// ------------------------------------------------------------------
// 3. Multiple-choice knapsack DP (oracle allocation)
// ------------------------------------------------------------------
struct OracleResult {
    std::vector<int> assignment; // model index for each prompt
    double score;                // mean ROUGE-L
    double avg_cost;             // average layers used
    std::vector<double> shares;  // selection proportion per model
};

int compute_gcd(int a, int b) { return b == 0 ? a : compute_gcd(b, a % b); }

OracleResult solve_oracle(const std::vector<std::vector<double>>& R,
                          const std::vector<int>& costs,
                          double beta) {
    int n = R.size();
    int k = costs.size();
    int g = costs[0];
    for (int c : costs) g = compute_gcd(g, c);
    std::vector<int> u(k);
    for (int j = 0; j < k; ++j) u[j] = costs[j] / g;
    int Wmax = n * *std::max_element(u.begin(), u.end());
    int W = std::min(static_cast<int>(std::floor(beta * n / g + 1e-9)), Wmax);

    std::vector<double> prev(Wmax + 1, -1e300);
    std::vector<std::vector<int>> choice(n, std::vector<int>(Wmax + 1, -1));
    prev[0] = 0.0;

    for (int i = 0; i < n; ++i) {
        std::vector<double> nxt(Wmax + 1, -1e300);
        std::vector<int> ch(Wmax + 1, -1);
        for (int j = 0; j < k; ++j) {
            int uj = u[j];
            for (int w = uj; w <= Wmax; ++w) {
                if (prev[w - uj] > -1e290) {
                    double cand = prev[w - uj] + R[i][j];
                    if (cand > nxt[w]) {
                        nxt[w] = cand;
                        ch[w] = j;
                    }
                }
            }
        }
        prev = std::move(nxt);
        choice[i] = std::move(ch);
    }

    OracleResult res;
    if (prev[W] <= -1e290) { res.score = 0.0; return res; }

    res.assignment.resize(n);
    int w = W;
    for (int i = n - 1; i >= 0; --i) {
        res.assignment[i] = choice[i][w];
        w -= u[choice[i][w]];
    }

    res.score = 0.0;
    res.avg_cost = 0.0;
    std::vector<int> cnt(k, 0);
    for (int i = 0; i < n; ++i) {
        int j = res.assignment[i];
        res.score += R[i][j];
        res.avg_cost += costs[j];
        cnt[j]++;
    }
    res.score /= n;
    res.avg_cost /= n;
    res.shares.resize(k);
    for (int j = 0; j < k; ++j) res.shares[j] = static_cast<double>(cnt[j]) / n;
    return res;
}

// ------------------------------------------------------------------
// 4. Diagnostics
// ------------------------------------------------------------------
struct Diagnostics {
    double median_len;
    double hit_rate;      // % reaching near max_new_tokens
    double repeat_4gram;  // 4-gram repetition rate
    double rouge_raw;
    double rouge_trunc;   // ROUGE after length truncation
};

Diagnostics diagnose(const std::vector<std::string>& gens,
                     const std::vector<std::string>& refs,
                     int max_new_tokens) {
    Diagnostics d{};
    std::vector<size_t> lens;
    double total_rouge = 0.0;
    double total_rouge_trunc = 0.0;
    double total_repeat = 0.0;
    int hit = 0;

    for (size_t i = 0; i < gens.size(); ++i) {
        auto words = split_words(gens[i]);
        lens.push_back(words.size());
        if (static_cast<int>(words.size()) >= max_new_tokens - 8) ++hit;

        // 4-gram repetition
        if (words.size() >= 4) {
            std::set<std::vector<std::string>> seen;
            int total_4 = 0;
            int uniq_4 = 0;
            for (size_t j = 0; j + 4 <= words.size(); ++j) {
                std::vector<std::string> g(words.begin() + j, words.begin() + j + 4);
                ++total_4;
                if (!seen.count(g)) { seen.insert(g); ++uniq_4; }
            }
            total_repeat += 1.0 - static_cast<double>(uniq_4) / total_4;
        }

        // ROUGE-L
        double r = rouge_l(refs[i], gens[i]);
        total_rouge += r;

        // Truncated ROUGE (truncate to 2x reference length)
        auto rwords = split_words(refs[i]);
        size_t trunc_len = std::max(size_t(1), rwords.size() * 2);
        std::string trunc;
        for (size_t j = 0; j < std::min(trunc_len, words.size()); ++j) {
            if (j > 0) trunc += " ";
            trunc += words[j];
        }
        total_rouge_trunc += rouge_l(refs[i], trunc);
    }

    std::sort(lens.begin(), lens.end());
    d.median_len = lens.empty() ? 0 : static_cast<double>(lens[lens.size() / 2]);
    d.hit_rate = static_cast<double>(hit) / gens.size();
    d.repeat_4gram = total_repeat / gens.size();
    d.rouge_raw = total_rouge / gens.size();
    d.rouge_trunc = total_rouge_trunc / gens.size();
    return d;
}

// ------------------------------------------------------------------
// 5. Analysis pipeline
// ------------------------------------------------------------------
struct ConditionResult {
    std::string name;
    std::string label;
    std::vector<double> mean_rouge; // per cost (4,8,12,24)
    std::vector<std::vector<double>> R; // [prompt][cost]
};

void print_comparison_table(const std::map<std::string, ConditionResult>& results,
                            const std::vector<int>& costs) {
    std::cout << "\n=== Static Model ROUGE-L (ratio to full in parentheses) ===\n";
    std::cout << std::string(50, ' ');
    for (int c : costs) std::cout << "  c=" << std::setw(2) << c << "      ";
    std::cout << "\n";

    for (const auto& [key, res] : results) {
        std::cout << std::setw(48) << std::left << (key + "  " + res.label);
        double full = res.mean_rouge.back();
        for (size_t j = 0; j < costs.size(); ++j) {
            double ratio = full > 0 ? res.mean_rouge[j] / full : 0;
            std::cout << std::setw(9) << std::right << std::fixed << std::setprecision(3)
                      << res.mean_rouge[j] << "(" << std::setw(4) << std::setprecision(2)
                      << ratio << ")";
        }
        std::cout << "\n";
    }
    std::cout << std::defaultfloat;
}

void print_effect_decomposition(const std::map<std::string, ConditionResult>& results,
                                const std::vector<std::string>& costs_str) {
    std::cout << "\n=== Effect Decomposition (ROUGE-L difference) ===\n";
    auto get_diff = [&](const std::string& a, const std::string& b) -> std::vector<double> {
        std::vector<double> d;
        if (!results.count(a) || !results.count(b)) return d;
        for (size_t j = 0; j < 3; ++j) {
            d.push_back(results.at(b).mean_rouge[j] - results.at(a).mean_rouge[j]);
        }
        return d;
    };
    auto print_diff = [&](const std::string& a, const std::string& b, const std::string& desc) {
        auto d = get_diff(a, b);
        if (d.empty()) return;
        std::cout << std::setw(50) << std::left << desc;
        for (size_t j = 0; j < 3; ++j) {
            std::cout << " c=" << costs_str[j] << " " << std::showpos << std::fixed << std::setprecision(3) << d[j];
        }
        std::cout << std::noshowpos << std::defaultfloat << "\n";
    };
    print_diff("AS", "AF", "Full prefill effect (AS->AF)");
    print_diff("BS", "BF", "Full prefill + per-c tuning (BS->BF)");
    print_diff("AS", "BS", "Per-c tuning effect (AS->BS)");
    print_diff("AF", "BF", "Per-c tuning + prefill (AF->BF)");
    print_diff("BF", "CF", "Faithful training effect (BF->CF)");
}

void run_oracle_analysis(const ConditionResult& res,
                         const std::vector<int>& costs,
                         double diag_beta) {
    std::cout << "\n=== Oracle Analysis [" << res.name << "] ===\n";
    int n = res.R.size();
    int k = costs.size();

    // Static means
    std::vector<double> mean_R(k, 0.0);
    for (int j = 0; j < k; ++j) {
        for (int i = 0; i < n; ++i) mean_R[j] += res.R[i][j];
        mean_R[j] /= n;
    }
    double full = mean_R.back();
    std::cout << "Full model ROUGE-L: " << std::fixed << std::setprecision(3) << full << "\n";

    // Find minimum beta to match full model
    double best_beta = -1;
    double best_score = 0;
    for (double beta = 4.0; beta <= 24.0; beta += 0.5) {
        auto o = solve_oracle(res.R, costs, beta);
        if (o.score >= full * 0.999 && best_beta < 0) {
            best_beta = beta;
            best_score = o.score;
            std::cout << "Min beta to match full: " << beta << " layers ("
                      << std::setprecision(1) << beta / 24.0 * 100.0 << "%)\n";
            std::cout << "  Selection shares: ";
            for (size_t j = 0; j < costs.size(); ++j) {
                std::cout << "c=" << costs[j] << ":" << std::setprecision(1)
                          << o.shares[j] * 100.0 << "% ";
            }
            std::cout << "\n  Oracle score: " << std::setprecision(3) << o.score << "\n";
            break;
        }
    }
    if (best_beta < 0) std::cout << "Oracle never reaches full model\n";

    // Beta = diag_beta analysis
    auto o = solve_oracle(res.R, costs, diag_beta);
    std::cout << "\nBeta=" << diag_beta << " analysis:\n";
    std::cout << "  Oracle: " << o.score << "  Avg cost: " << o.avg_cost << "\n";

    // Greedy oracle (best model per prompt within budget)
    double greedy_score = 0.0;
    for (int i = 0; i < n; ++i) {
        double best = 0.0;
        for (int j = 0; j < k; ++j) {
            if (costs[j] <= diag_beta && res.R[i][j] > best) best = res.R[i][j];
        }
        greedy_score += best;
    }
    greedy_score /= n;
    std::cout << "  Greedy oracle: " << greedy_score << "\n";

    // Static c=8
    std::cout << "  Static c=8: " << mean_R[1] << "\n";
}

// ------------------------------------------------------------------
// Main
// ------------------------------------------------------------------
int main(int argc, char** argv) {
    std::string config_path = (argc > 1) ? argv[1] : "dls_input.json";
    std::cout << "Loading: " << config_path << "\n";
    std::string raw = read_file(config_path);
    json::Value data = json::parse(raw);

    // Load references
    std::vector<std::string> refs;
    if (data.has("refs") && data["refs"].is_array()) {
        for (size_t i = 0; i < data["refs"].size(); ++i) {
            refs.push_back(data["refs"][i].s_val);
        }
    }
    std::cout << "Loaded " << refs.size() << " references\n";

    // Configuration
    std::vector<int> costs = {4, 8, 12, 24};
    int L = 24;
    int max_new_tokens = 128;
    double diag_beta = 8.0;

    // Layer patterns
    std::cout << "\n=== Layer Patterns ===\n";
    for (int c : costs) {
        auto keep = get_keep_layers(L, c);
        std::cout << "c=" << c << " (" << keep.size() << " layers): ";
        for (size_t i = 0; i < keep.size(); ++i) {
            if (i > 0) std::cout << ",";
            std::cout << (keep[i] + 1);
        }
        std::cout << "\n";
    }

    // Process conditions
    std::map<std::string, std::string> labels = {
        {"AS", "Shared c24 / Full layer skip"},
        {"AF", "Shared c24 / Full prefill"},
        {"BS", "Per-c tuning / Full layer skip"},
        {"BF", "Per-c tuning / Full prefill"},
        {"CF", "Per-c faithful / Full prefill"}
    };

    std::map<std::string, ConditionResult> results;

    if (data.has("conditions") && data["conditions"].is_object()) {
        for (const auto& [cond_name, cond_data] : data["conditions"].o_val) {
            if (!cond_data.is_object()) continue;
            ConditionResult res;
            res.name = cond_name;
            res.label = labels.count(cond_name) ? labels[cond_name] : cond_name;
            res.mean_rouge.resize(costs.size(), 0.0);

            size_t n = refs.size();
            if (n == 0) continue;
            res.R.resize(n, std::vector<double>(costs.size(), 0.0));

            for (size_t j = 0; j < costs.size(); ++j) {
                std::string ckey = std::to_string(costs[j]);
                if (!cond_data.has(ckey) || !cond_data[ckey].is_array()) continue;
                const json::Value& gens_arr = cond_data[ckey];
                size_t m = std::min(n, gens_arr.size());
                double sum_r = 0.0;
                for (size_t i = 0; i < m; ++i) {
                    double r = rouge_l(refs[i], gens_arr[i].s_val);
                    res.R[i][j] = r;
                    sum_r += r;
                }
                res.mean_rouge[j] = sum_r / m;
            }
            results[cond_name] = res;

            // Diagnostics for c=4 and c=8
            for (int target_c : {4, 8}) {
                std::string ckey = std::to_string(target_c);
                if (!cond_data.has(ckey) || !cond_data[ckey].is_array()) continue;
                const json::Value& gens_arr = cond_data[ckey];
                std::vector<std::string> gens;
                for (size_t i = 0; i < gens_arr.size() && i < refs.size(); ++i) {
                    gens.push_back(gens_arr[i].s_val);
                }
                if (gens.empty()) continue;
                auto d = diagnose(gens, refs, max_new_tokens);
                std::cout << "\n[" << cond_name << " c=" << target_c << "] Diagnostics:\n";
                std::cout << "  Median output length: " << d.median_len << "\n";
                std::cout << "  Hit rate (>= " << (max_new_tokens - 8) << "): "
                          << std::fixed << std::setprecision(1) << d.hit_rate * 100.0 << "%\n";
                std::cout << "  4-gram repetition: " << d.repeat_4gram * 100.0 << "%\n";
                std::cout << "  ROUGE-L raw: " << std::setprecision(3) << d.rouge_raw
                          << "  truncated: " << d.rouge_trunc << "\n";
            }
        }
    }

    // Comparison table
    print_comparison_table(results, costs);
    print_effect_decomposition(results, {"4", "8", "12"});

    // Oracle analysis for each condition
    for (const auto& [key, res] : results) {
        run_oracle_analysis(res, costs, diag_beta);
    }

    // Summary
    std::cout << "\n=== Summary ===\n";
    std::cout << "CF (faithful training + full prefill + per-c tuning) should be best.\n";
    std::cout << "AS is the baseline (worst).\n";
    std::cout << "Compare AS->AF (prefill effect), AS->BS (tuning effect), BF->CF (faithful effect).\n";

    return 0;
}
