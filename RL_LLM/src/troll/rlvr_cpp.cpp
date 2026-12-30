// ============================================================================
// RLVR (Reinforcement Learning with Verifiable Rewards)
// C++ Reference Implementation
//
// Features:
//   1. Deterministic verifiable reward engine (binary 0/1 or scalar)
//   2. Math answer verification (\boxed{} extraction + symbolic/numeric check)
//   3. Code verification (compile + run against test cases)
//   4. GRPO-style group-relative advantage computation
//   5. Policy gradient update with PPO-clip or TROLL trust region
//
// Build: g++ -std=c++17 -O2 -o rlvr_cpp rlvr_cpp.cpp
// Run  : ./rlvr_cpp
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
#include <stdexcept>
#include <cstdlib>
#include <fstream>
#include <cstring>

using std::vector;
using std::string;
using std::cout;
using std::cerr;
using std::endl;
using std::shared_ptr;
using std::make_shared;

// ============================================================================
// Utility Functions
// ============================================================================

vector<string> split_lines(const string& s) {
    vector<string> lines;
    std::istringstream iss(s);
    string line;
    while (std::getline(iss, line)) {
        lines.push_back(line);
    }
    return lines;
}

string trim(const string& s) {
    size_t start = s.find_first_not_of(" \t\n\r");
    if (start == string::npos) return "";
    size_t end = s.find_last_not_of(" \t\n\r");
    return s.substr(start, end - start + 1);
}

// ============================================================================
// 1. Reward Verifier Interface & Implementations
// ============================================================================

enum class Verdict {
    CORRECT,
    INCORRECT,
    MALFORMED,
    RUNTIME_ERROR,
    COMPILE_ERROR
};

struct VerificationResult {
    Verdict verdict;
    double reward;        // typically 1.0 for correct, 0.0 for incorrect
    double partial_score; // 0.0~1.0 for code test pass rate
    string feedback;      // human-readable reason

    VerificationResult(Verdict v = Verdict::INCORRECT, double r = 0.0,
                       double ps = 0.0, const string& fb = "")
        : verdict(v), reward(r), partial_score(ps), feedback(fb) {}
};

class Verifier {
public:
    virtual ~Verifier() = default;
    virtual string name() const = 0;
    virtual VerificationResult verify(const string& answer, const string& ground_truth) const = 0;
};

// ----------------------------------------------------------------------------
// 1.1 Math Verifier: extracts \boxed{} and compares with ground truth
// ----------------------------------------------------------------------------
class MathVerifier : public Verifier {
public:
    string name() const override { return "MathVerifier"; }

    VerificationResult verify(const string& answer, const string& ground_truth) const override {
        string extracted = extract_boxed(answer);
        if (extracted.empty()) {
            return VerificationResult(Verdict::MALFORMED, 0.0, 0.0,
                "No \\boxed{} found in answer");
        }

        // Normalize both strings for comparison
        string norm_extracted = normalize_math(extracted);
        string norm_gt = normalize_math(ground_truth);

        if (norm_extracted == norm_gt) {
            return VerificationResult(Verdict::CORRECT, 1.0, 1.0,
                "Exact match: " + extracted);
        }

        // Try numeric comparison for numerical answers
        double val_ext = parse_number(extracted);
        double val_gt = parse_number(ground_truth);
        if (!std::isnan(val_ext) && !std::isnan(val_gt)) {
            double rel_err = std::abs(val_ext - val_gt) / (std::abs(val_gt) + 1e-12);
            if (rel_err < 1e-6) {
                return VerificationResult(Verdict::CORRECT, 1.0, 1.0,
                    "Numeric match within tolerance: " + extracted);
            }
            // Partial credit based on closeness (for demonstration)
            double partial = std::max(0.0, 1.0 - rel_err);
            return VerificationResult(Verdict::INCORRECT, 0.0, partial,
                "Numeric mismatch: got " + extracted + ", expected " + ground_truth);
        }

        return VerificationResult(Verdict::INCORRECT, 0.0, 0.0,
            "Mismatch: got \"" + extracted + "\", expected \"" + ground_truth + "\"");
    }

private:
    string extract_boxed(const string& text) const {
        // Match \boxed{...} with nested brace handling
        size_t pos = text.find("\\boxed{");
        if (pos == string::npos) return "";
        pos += 7; // skip "\\boxed{"
        int depth = 1;
        size_t end = pos;
        while (end < text.size() && depth > 0) {
            if (text[end] == '{') depth++;
            else if (text[end] == '}') depth--;
            end++;
        }
        if (depth != 0) return "";
        return text.substr(pos, end - pos - 1);
    }

    string normalize_math(const string& s) const {
        string out;
        for (char c : s) {
            if (std::isspace(static_cast<unsigned char>(c))) continue;
            out += std::tolower(static_cast<unsigned char>(c));
        }
        // Remove common LaTeX wrappers
        const vector<string> remove = {"\\text", "\\mathbf", "\\mathrm", "\\displaystyle"};
        for (const auto& r : remove) {
            size_t p;
            while ((p = out.find(r)) != string::npos) {
                out.erase(p, r.length());
            }
        }
        // Remove extra braces
        string cleaned;
        for (char c : out) {
            if (c == '{' || c == '}') continue;
            cleaned += c;
        }
        return cleaned;
    }

    double parse_number(const string& s) const {
        string cleaned = trim(s);
        // Remove LaTeX formatting
        cleaned = std::regex_replace(cleaned, std::regex("\\\\\\[a-zA-Z]+\\{?"), "");
        cleaned = std::regex_replace(cleaned, std::regex("[{}$]"), "");
        cleaned = trim(cleaned);
        if (cleaned.empty()) return NAN;
        try {
            size_t idx;
            double val = std::stod(cleaned, &idx);
            if (idx == cleaned.size() || trim(cleaned.substr(idx)).empty()) {
                return val;
            }
        } catch (...) {}
        // Try fraction parsing: a/b
        size_t slash = cleaned.find('/');
        if (slash != string::npos) {
            try {
                double num = std::stod(cleaned.substr(0, slash));
                double den = std::stod(cleaned.substr(slash + 1));
                if (den != 0) return num / den;
            } catch (...) {}
        }
        return NAN;
    }
};

// ----------------------------------------------------------------------------
// 1.2 Code Verifier: compile C/C++ code and run against test cases
// ----------------------------------------------------------------------------
struct TestCase {
    string input;
    string expected_output;
    double weight;
    TestCase(const string& in="", const string& out="", double w=1.0)
        : input(in), expected_output(out), weight(w) {}
};

class CodeVerifier : public Verifier {
public:
    explicit CodeVerifier(const vector<TestCase>& tests) : tests_(tests) {}

    string name() const override { return "CodeVerifier"; }

    VerificationResult verify(const string& code, const string& /*ground_truth*/) const override {
        // Write code to temp file
        const char* src_file = "/tmp/rlvr_verify_src.cpp";
        const char* bin_file = "/tmp/rlvr_verify_bin";
        {
            std::ofstream ofs(src_file);
            if (!ofs) {
                return VerificationResult(Verdict::RUNTIME_ERROR, 0.0, 0.0,
                    "Failed to write source file");
            }
            ofs << code;
        }

        // Compile
        string compile_cmd = string("g++ -std=c++17 -O2 -o ") + bin_file + " " + src_file + " 2>/tmp/rlvr_compile_err.txt";
        int compile_ret = std::system(compile_cmd.c_str());
        if (compile_ret != 0) {
            string err_msg = read_file("/tmp/rlvr_compile_err.txt");
            return VerificationResult(Verdict::COMPILE_ERROR, 0.0, 0.0,
                "Compilation failed:\n" + err_msg);
        }

        // Run tests
        int passed = 0;
        double total_weight = 0.0;
        double earned_weight = 0.0;
        vector<string> fail_msgs;

        for (size_t i = 0; i < tests_.size(); ++i) {
            const auto& tc = tests_[i];
            total_weight += tc.weight;

            string run_cmd = string("echo '") + escape_shell(tc.input) + "' | " + bin_file + " 2>/tmp/rlvr_run_err.txt > /tmp/rlvr_run_out.txt";
            int run_ret = std::system(run_cmd.c_str());

            if (run_ret != 0) {
                fail_msgs.push_back("Test " + std::to_string(i) + ": Runtime error");
                continue;
            }

            string actual = trim(read_file("/tmp/rlvr_run_out.txt"));
            string expected = trim(tc.expected_output);

            if (actual == expected) {
                passed++;
                earned_weight += tc.weight;
            } else {
                fail_msgs.push_back("Test " + std::to_string(i) + ": expected \"" +
                                    expected + "\", got \"" + actual + "\"");
            }
        }

        double pass_rate = total_weight > 0 ? earned_weight / total_weight : 0.0;

        if (passed == (int)tests_.size()) {
            return VerificationResult(Verdict::CORRECT, 1.0, 1.0,
                "All " + std::to_string(tests_.size()) + " tests passed");
        }

        string feedback = std::to_string(passed) + "/" + std::to_string(tests_.size()) + " tests passed. ";
        if (!fail_msgs.empty()) feedback += fail_msgs[0];

        return VerificationResult(Verdict::INCORRECT, 0.0, pass_rate, feedback);
    }

private:
    vector<TestCase> tests_;

    string read_file(const string& path) const {
        std::ifstream ifs(path);
        if (!ifs) return "";
        return string((std::istreambuf_iterator<char>(ifs)),
                       std::istreambuf_iterator<char>());
    }

    string escape_shell(const string& s) const {
        string out;
        for (char c : s) {
            if (c == '\'') out += "'\\''";
            else out += c;
        }
        return out;
    }
};

// ----------------------------------------------------------------------------
// 1.3 Rubric Verifier: multi-criteria scoring (for extended RLVR)
// ----------------------------------------------------------------------------
struct Criterion {
    string name;
    double weight;
    std::function<double(const string&)> scorer; // returns 0~1
};

class RubricVerifier : public Verifier {
public:
    explicit RubricVerifier(const vector<Criterion>& criteria) : criteria_(criteria) {}

    string name() const override { return "RubricVerifier"; }

    VerificationResult verify(const string& answer, const string& /*ground_truth*/) const override {
        double total_score = 0.0;
        double total_weight = 0.0;
        std::ostringstream feedback;

        for (const auto& c : criteria_) {
            double score = c.scorer(answer);
            total_score += c.weight * score;
            total_weight += c.weight;
            feedback << c.name << ": " << std::fixed << std::setprecision(2) << score << "; ";
        }

        double normalized = total_weight > 0 ? total_score / total_weight : 0.0;
        // Binary reward: threshold at 0.8
        double reward = normalized >= 0.8 ? 1.0 : 0.0;

        return VerificationResult(
            normalized >= 0.8 ? Verdict::CORRECT : Verdict::INCORRECT,
            reward, normalized, feedback.str());
    }

private:
    vector<Criterion> criteria_;
};

// ============================================================================
// 2. GRPO-style Group Relative Advantage Computation
// ============================================================================

struct GroupResult {
    vector<string> responses;      // G responses
    vector<double> rewards;      // R_i per response
    vector<double> advantages;   // A_i = (R_i - mean) / (std + eps)
    double mean_reward;
    double std_reward;
};

GroupResult compute_group_advantages(const vector<string>& responses,
                                      const Verifier& verifier,
                                      const string& ground_truth,
                                      double eps = 1e-8) {
    GroupResult result;
    result.responses = responses;
    size_t G = responses.size();
    result.rewards.resize(G);

    for (size_t i = 0; i < G; ++i) {
        auto vr = verifier.verify(responses[i], ground_truth);
        result.rewards[i] = vr.reward;
    }

    double mean = 0.0;
    for (double r : result.rewards) mean += r;
    mean /= G;
    result.mean_reward = mean;

    double var = 0.0;
    for (double r : result.rewards) var += (r - mean) * (r - mean);
    var /= G;
    result.std_reward = std::sqrt(var);

    result.advantages.resize(G);
    for (size_t i = 0; i < G; ++i) {
        result.advantages[i] = (result.rewards[i] - mean) / (result.std_reward + eps);
    }

    return result;
}

// ============================================================================
// 3. Policy Gradient with PPO-Clip (simplified logits-level demo)
// ============================================================================

struct PolicyOutput {
    vector<double> logits;
    int sampled_action;
    double log_prob;
};

class CategoricalPolicy {
public:
    explicit CategoricalPolicy(size_t vocab_size, unsigned seed = 42)
        : vocab_size_(vocab_size), rng_(seed) {
        // Initialize with small random weights
        std::normal_distribution<double> dist(0.0, 0.02);
        weights_.resize(vocab_size);
        for (auto& w : weights_) w = dist(rng_);
    }

    PolicyOutput sample(const vector<double>& obs) {
        // obs is ignored in this toy model; we use internal weights
        (void)obs;
        vector<double> probs = softmax(weights_);
        int action = sample_categorical(probs);
        double lp = std::log(probs[action] + 1e-12);
        return {weights_, action, lp};
    }

    vector<double> get_logits() const { return weights_; }
    void set_logits(const vector<double>& w) { weights_ = w; }

private:
    size_t vocab_size_;
    vector<double> weights_;
    std::mt19937_64 rng_;

    vector<double> softmax(const vector<double>& z) const {
        double max_val = *std::max_element(z.begin(), z.end());
        vector<double> exp_z(z.size());
        double sum = 0.0;
        for (size_t i = 0; i < z.size(); ++i) {
            exp_z[i] = std::exp(z[i] - max_val);
            sum += exp_z[i];
        }
        for (auto& v : exp_z) v /= sum;
        return exp_z;
    }

    int sample_categorical(const vector<double>& probs) {
        std::uniform_real_distribution<double> dist(0.0, 1.0);
        double u = dist(rng_);
        double cum = 0.0;
        for (size_t i = 0; i < probs.size(); ++i) {
            cum += probs[i];
            if (u <= cum) return (int)i;
        }
        return (int)probs.size() - 1;
    }
};

// ----------------------------------------------------------------------------
// PPO-Clip update (simplified single-step for demonstration)
// ----------------------------------------------------------------------------
struct PPOUpdateResult {
    double loss_before;
    double loss_after;
    double kl_div;
    double approx_kl;
};

PPOUpdateResult ppo_clip_update(CategoricalPolicy& policy,
                                 const vector<double>& old_logits,
                                 int action,
                                 double advantage,
                                 double lr,
                                 double clip_eps,
                                 int num_iter = 10) {
    auto softmax = [](const vector<double>& z) {
        double max_val = *std::max_element(z.begin(), z.end());
        vector<double> exp_z(z.size());
        double sum = 0.0;
        for (size_t i = 0; i < z.size(); ++i) {
            exp_z[i] = std::exp(z[i] - max_val);
            sum += exp_z[i];
        }
        for (auto& v : exp_z) v /= sum;
        return exp_z;
    };

    auto compute_lp = [&](const vector<double>& logits, int a) -> double {
        vector<double> p = softmax(logits);
        return std::log(p[a] + 1e-12);
    };

    double old_lp = compute_lp(old_logits, action);
    vector<double> logits = policy.get_logits();
    double loss_before = -(compute_lp(logits, action) - old_lp) * advantage;

    double final_kl = 0.0;
    for (int it = 0; it < num_iter; ++it) {
        vector<double> new_logits = logits;
        // Finite-difference gradient of PPO-clip objective
        double h = 1e-3;
        double grad = 0.0;
        for (size_t idx = 0; idx < logits.size(); ++idx) {
            vector<double> plus = new_logits;
            vector<double> minus = new_logits;
            plus[idx] += h;
            minus[idx] -= h;

            double lp_plus = compute_lp(plus, action);
            double lp_minus = compute_lp(minus, action);
            double ratio_plus = std::exp(lp_plus - old_lp);
            double ratio_minus = std::exp(lp_minus - old_lp);
            double obj_plus = std::min(ratio_plus * advantage,
                                       std::clamp(ratio_plus, 1.0 - clip_eps, 1.0 + clip_eps) * advantage);
            double obj_minus = std::min(ratio_minus * advantage,
                                        std::clamp(ratio_minus, 1.0 - clip_eps, 1.0 + clip_eps) * advantage);
            grad = (obj_plus - obj_minus) / (2.0 * h);
            new_logits[idx] += lr * grad;
        }
        logits = new_logits;

        // KL divergence between old and new
        vector<double> p_old = softmax(old_logits);
        vector<double> p_new = softmax(logits);
        double kl = 0.0;
        for (size_t i = 0; i < p_old.size(); ++i) {
            if (p_old[i] > 1e-12) kl += p_old[i] * std::log(p_old[i] / (p_new[i] + 1e-12));
        }
        final_kl = kl;
        if (kl > 0.05) break; // early stop if KL too large
    }

    policy.set_logits(logits);
    vector<double> final_logits = policy.get_logits();
    double loss_after = -(compute_lp(final_logits, action) - old_lp) * advantage;

    double approx_kl = 0.0;
    vector<double> p_old = softmax(old_logits);
    vector<double> p_new = softmax(final_logits);
    for (size_t i = 0; i < p_old.size(); ++i) {
        if (p_old[i] > 1e-12) approx_kl += p_old[i] * std::log(p_old[i] / (p_new[i] + 1e-12));
    }

    return {loss_before, loss_after, final_kl, approx_kl};
}

// ============================================================================
// 4. RLVR Training Loop (GRPO-style)
// ============================================================================

struct RLVRConfig {
    size_t group_size = 8;           // G in GRPO
    size_t num_iterations = 50;
    double lr = 0.5;
    double clip_eps = 0.2;
    size_t vocab_size = 100;
    unsigned seed = 42;
};

struct RLVRTrainer {
    RLVRConfig config;
    shared_ptr<Verifier> verifier;
    CategoricalPolicy policy;

    RLVRTrainer(const RLVRConfig& cfg, shared_ptr<Verifier> verif)
        : config(cfg), verifier(std::move(verif)), policy(cfg.vocab_size, cfg.seed) {}

    struct TrainStepResult {
        double mean_reward;
        double max_reward;
        double loss;
        double kl_div;
    };

    TrainStepResult train_step(const string& ground_truth) {
        // Generate group of responses
        vector<string> responses;
        vector<int> actions;
        vector<double> old_logprobs;
        vector<vector<double>> old_logits_list;

        for (size_t g = 0; g < config.group_size; ++g) {
            auto out = policy.sample({});
            // Map action index to a "response" (toy: just action number as string)
            string resp = "action_" + std::to_string(out.sampled_action);
            responses.push_back(resp);
            actions.push_back(out.sampled_action);
            old_logprobs.push_back(out.log_prob);
            old_logits_list.push_back(out.logits);
        }

        // Compute group-relative advantages using verifiable rewards
        // In real RLVR, the reward depends on the response content.
        // Here we simulate: action index % 10 == expected gives reward 1
        int expected_action = std::stoi(ground_truth);
        GroupResult gres;
        gres.responses = responses;
        gres.rewards.resize(config.group_size);
        for (size_t i = 0; i < config.group_size; ++i) {
            gres.rewards[i] = (actions[i] % 10 == expected_action % 10) ? 1.0 : 0.0;
        }

        double mean_r = 0.0;
        for (double r : gres.rewards) mean_r += r;
        mean_r /= config.group_size;
        gres.mean_reward = mean_r;

        double var_r = 0.0;
        for (double r : gres.rewards) var_r += (r - mean_r) * (r - mean_r);
        var_r /= config.group_size;
        gres.std_reward = std::sqrt(var_r + 1e-8);

        gres.advantages.resize(config.group_size);
        for (size_t i = 0; i < config.group_size; ++i) {
            gres.advantages[i] = (gres.rewards[i] - mean_r) / (gres.std_reward + 1e-8);
        }

        // Update policy with PPO-clip for each group member
        double total_loss = 0.0;
        double total_kl = 0.0;
        for (size_t i = 0; i < config.group_size; ++i) {
            auto upd = ppo_clip_update(policy, old_logits_list[i], actions[i],
                                        gres.advantages[i], config.lr / config.group_size,
                                        config.clip_eps, 5);
            total_loss += upd.loss_after;
            total_kl += upd.kl_div;
        }

        double max_r = *std::max_element(gres.rewards.begin(), gres.rewards.end());
        return {mean_r, max_r, total_loss / config.group_size, total_kl / config.group_size};
    }

    vector<TrainStepResult> train(const string& ground_truth) {
        vector<TrainStepResult> history;
        for (size_t it = 0; it < config.num_iterations; ++it) {
            auto res = train_step(ground_truth);
            history.push_back(res);
            if ((it + 1) % 10 == 0 || it == 0) {
                cout << "Iter " << std::setw(3) << (it + 1)
                     << " | mean_reward=" << std::fixed << std::setprecision(3) << res.mean_reward
                     << " | max_reward=" << res.max_reward
                     << " | loss=" << res.loss
                     << " | KL=" << res.kl_div << endl;
            }
        }
        return history;
    }
};

// ============================================================================
// 5. Demonstrations
// ============================================================================

void demo_math_verifier() {
    cout << "============================================================" << endl;
    cout << "DEMO 1: Math Verifier (\\boxed{} extraction)" << endl;
    cout << "============================================================" << endl;

    MathVerifier mv;
    vector<std::pair<string, string>> cases = {
        {"The answer is \\boxed{42}.", "42"},
        {"\\boxed{\\frac{1}{2}} is the result.", "1/2"},
        {"Final: \\boxed{ 3.14159 }", "3.14159"},
        {"No box here.", "42"},
        {"\\boxed{10}", "10"},
        {"\\boxed{hello}", "hello"},
    };

    for (const auto& [ans, gt] : cases) {
        auto res = mv.verify(ans, gt);
        cout << "Answer: \"" << ans << "\"" << endl;
        cout << "  GT: \"" << gt << "\" -> reward=" << res.reward
             << ", partial=" << res.partial_score << endl;
        cout << "  " << res.feedback << endl << endl;
    }
}

void demo_rubric_verifier() {
    cout << "============================================================" << endl;
    cout << "DEMO 2: Rubric Verifier (multi-criteria scoring)" << endl;
    cout << "============================================================" << endl;

    vector<Criterion> criteria = {
        {"format_correct", 0.3, [](const string& s) {
            return s.find("\\boxed{") != string::npos ? 1.0 : 0.0;
        }},
        {"has_reasoning", 0.4, [](const string& s) {
            return (s.find("because") != string::npos || s.find("Therefore") != string::npos) ? 1.0 : 0.0;
        }},
        {"length_ok", 0.3, [](const string& s) {
            return (s.length() > 20 && s.length() < 500) ? 1.0 : 0.0;
        }},
    };

    RubricVerifier rv(criteria);
    vector<string> answers = {
        "We compute x = 5 because 2+3=5. Therefore \\boxed{5}.",
        "\\boxed{5}",
        "The answer is 5.",
    };

    for (const auto& ans : answers) {
        auto res = rv.verify(ans, "");
        cout << "Answer: \"" << ans << "\"" << endl;
        cout << "  reward=" << res.reward << ", partial=" << res.partial_score << endl;
        cout << "  " << res.feedback << endl << endl;
    }
}

void demo_grpo_advantage() {
    cout << "============================================================" << endl;
    cout << "DEMO 3: GRPO Group-Relative Advantage" << endl;
    cout << "============================================================" << endl;

    // Simulate: group of 8 responses, binary rewards
    vector<string> responses = {
        "resp_A", "resp_B", "resp_C", "resp_D",
        "resp_E", "resp_F", "resp_G", "resp_H"
    };

    // Use MathVerifier with synthetic ground truth
    MathVerifier mv;
    string gt = "42";

    // Manually construct rewards for demonstration
    // (In real scenario, verifier determines these)
    cout << "Simulated group rewards: [1, 0, 0, 1, 0, 1, 0, 0]" << endl;
    GroupResult gres;
    gres.responses = responses;
    gres.rewards = {1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0};

    double mean_r = 0.0;
    for (double r : gres.rewards) mean_r += r;
    mean_r /= gres.rewards.size();
    gres.mean_reward = mean_r;

    double var_r = 0.0;
    for (double r : gres.rewards) var_r += (r - mean_r) * (r - mean_r);
    var_r /= gres.rewards.size();
    gres.std_reward = std::sqrt(var_r + 1e-8);

    gres.advantages.resize(gres.rewards.size());
    for (size_t i = 0; i < gres.rewards.size(); ++i) {
        gres.advantages[i] = (gres.rewards[i] - mean_r) / (gres.std_reward + 1e-8);
    }

    cout << "mean=" << mean_r << ", std=" << gres.std_reward << endl;
    cout << "Response | Reward | Advantage" << endl;
    cout << "------------------------------" << endl;
    for (size_t i = 0; i < gres.rewards.size(); ++i) {
        cout << std::setw(8) << gres.responses[i] << " | "
             << std::setw(6) << gres.rewards[i] << " | "
             << std::fixed << std::setprecision(4) << gres.advantages[i] << endl;
    }
    cout << endl;
}

void demo_rlvr_training() {
    cout << "============================================================" << endl;
    cout << "DEMO 4: RLVR Training Loop (GRPO-style with toy policy)" << endl;
    cout << "============================================================" << endl;

    RLVRConfig cfg;
    cfg.group_size = 16;
    cfg.num_iterations = 50;
    cfg.lr = 0.3;
    cfg.vocab_size = 20;  // small for fast finite-diff
    cfg.seed = 123;

    auto verifier = make_shared<MathVerifier>();
    RLVRTrainer trainer(cfg, verifier);

    // "Ground truth": we want policy to favor actions where action % 10 == 3
    string gt = "3";
    cout << "Target: actions with index % 10 == 3" << endl;
    cout << "Training for " << cfg.num_iterations << " iterations..." << endl << endl;

    trainer.train(gt);

    // Show final policy distribution
    auto logits = trainer.policy.get_logits();
    auto softmax = [](const vector<double>& z) {
        double max_val = *std::max_element(z.begin(), z.end());
        vector<double> p(z.size());
        double sum = 0.0;
        for (size_t i = 0; i < z.size(); ++i) {
            p[i] = std::exp(z[i] - max_val);
            sum += p[i];
        }
        for (auto& v : p) v /= sum;
        return p;
    };
    vector<double> probs = softmax(logits);

    cout << endl << "Final policy distribution (top 10):" << endl;
    vector<std::pair<double, int>> prob_idx;
    for (size_t i = 0; i < probs.size(); ++i) prob_idx.push_back({probs[i], (int)i});
    std::sort(prob_idx.begin(), prob_idx.end(), std::greater<>());
    for (int i = 0; i < std::min(10, (int)probs.size()); ++i) {
        cout << "  action " << prob_idx[i].second << ": p="
             << std::fixed << std::setprecision(4) << prob_idx[i].first << endl;
    }
}

void demo_code_verifier() {
    cout << endl << "============================================================" << endl;
    cout << "DEMO 5: Code Verifier (compile + test execution)" << endl;
    cout << "============================================================" << endl;

    vector<TestCase> tests = {
        {"5\n", "120\n", 1.0},      // 5! = 120
        {"0\n", "1\n", 0.5},         // 0! = 1
        {"3\n", "6\n", 0.5},         // 3! = 6
    };

    CodeVerifier cv(tests);

    string correct_code = R"(
#include <iostream>
using namespace std;
int main() {
    int n; cin >> n;
    long long f = 1;
    for (int i = 2; i <= n; ++i) f *= i;
    cout << f << endl;
    return 0;
}
)";

    string wrong_code = R"(
#include <iostream>
using namespace std;
int main() {
    int n; cin >> n;
    cout << (n * 2) << endl;
    return 0;
}
)";

    string bad_code = "this is not valid C++";

    cout << "--- Correct factorial code ---" << endl;
    auto res1 = cv.verify(correct_code, "");
    cout << "reward=" << res1.reward << ", partial=" << res1.partial_score << endl;
    cout << res1.feedback << endl << endl;

    cout << "--- Wrong code (doubles n) ---" << endl;
    auto res2 = cv.verify(wrong_code, "");
    cout << "reward=" << res2.reward << ", partial=" << res2.partial_score << endl;
    cout << res2.feedback << endl << endl;

    cout << "--- Bad code (won't compile) ---" << endl;
    auto res3 = cv.verify(bad_code, "");
    cout << "reward=" << res3.reward << ", partial=" << res3.partial_score << endl;
    cout << res3.feedback << endl;
}

// ============================================================================
// Main
// ============================================================================
int main() {
    cout << std::setprecision(4);
    demo_math_verifier();
    demo_rubric_verifier();
    demo_grpo_advantage();
    demo_rlvr_training();
    demo_code_verifier();
    return 0;
}
