#pragma once
#include <torch/torch.h>
#include <string>
#include <vector>

// Python側で torch.jit.trace() または torch.jit.script() した
// OPT-IML-1.3B + LoRA アダプタを読み込むラッパー
// 実際にはPythonで事前エクスポートが必要:
//   scripted = torch.jit.trace(model, example_input)
//   scripted.save("opt_iml_lora_c4.pt")
class SkippedOPTModel {
public:
    torch::jit::Module module;
    std::vector<int> skip_pattern; // 1=実行, 0=スキップ
    int c; // 実行層数
    
    void load(const std::string& path, int cost, int total_layers = 24) {
        c = cost;
        skip_pattern = oracle::uniform_pattern(total_layers, c);
        try {
            module = torch::jit::load(path);
            module.to(torch::kCUDA);
            module.eval();
        } catch (const c10::Error& e) {
            std::cerr << "Error loading model: " << e.what() << std::endl;
            throw;
        }
    }
    
    // 推論（実際にはKVキャッシュ付き生成ループが必要）
    std::vector<std::string> generate(
        const std::vector<std::string>& prompts,
        class Tokenizer* tokenizer, // 別途SentencePiece/HuggingFace TokenizerCpp等
        int max_new_tokens = 128) 
    {
        // 1. tokenize
        // 2. forward（スキップ層を制御）
        // 3. decode
        // ※ ここは擬似コード。実装にはLibTorchのカスタムオペレータや
        //    層スキップ制御付きモジュール定義が必要
        return {}; 
    }
};

// トークナイザラッパー（HuggingFace tokenizers ライブラリの C++ バインディング推奨）
class Tokenizer {
public:
    // 実装には https://github.com/huggingface/tokenizers の C++ API を使用
    std::vector<int> encode(const std::string& text, bool add_special = true);
    std::string decode(const std::vector<int>& ids, bool skip_special = true);
    int pad_token_id = 1;
    int eos_token_id = 2;
};