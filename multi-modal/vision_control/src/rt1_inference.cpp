// rt1_inference.cpp
// RT-1 (Robotics Transformer 1) の C++ (LibTorch) 簡易推論実装
//
// ビルド方法 (LibTorch が必要):
//   mkdir build && cd build
//   cmake -DCMAKE_PREFIX_PATH=/path/to/libtorch ..
//   cmake --build .
//
// 実行:
//   ./rt1_inference
//
// 必要環境:
//   - LibTorch (PyTorch C++ API)
//   - CMake 3.18+
//   - C++17

#include <torch/torch.h>
#include <torch/nn/transformer.h>
#include <cmath>
#include <iostream>
#include <vector>
#include <string>

// ============================================================
//  1. FiLM
// ============================================================
struct FiLMImpl : torch::nn::Module {
    torch::nn::Linear gamma_proj{nullptr}, beta_proj{nullptr};

    FiLMImpl(int64_t lang_dim, int64_t feature_dim) {
        gamma_proj = register_module("gamma_proj",
            torch::nn::Linear(torch::nn::LinearOptions(lang_dim, feature_dim)));
        beta_proj = register_module("beta_proj",
            torch::nn::Linear(torch::nn::LinearOptions(lang_dim, feature_dim)));

        // 初期化: gamma=1, beta=0 に近い状態
        torch::nn::init::ones_(*gamma_proj->weight);
        torch::nn::init::zeros_(*gamma_proj->bias);
        torch::nn::init::zeros_(*beta_proj->weight);
        torch::nn::init::zeros_(*beta_proj->bias);
    }

    // feature: (B, C, H, W), lang_embed: (B, lang_dim)
    torch::Tensor forward(torch::Tensor feature, torch::Tensor lang_embed) {
        auto gamma = gamma_proj->forward(lang_embed).unsqueeze(-1).unsqueeze(-1); // (B, C, 1, 1)
        auto beta  = beta_proj->forward(lang_embed).unsqueeze(-1).unsqueeze(-1);  // (B, C, 1, 1)
        return feature * (1.0 + gamma) + beta;
    }
};
TORCH_MODULE(FiLM);

// ============================================================
//  2. TokenLearner
// ============================================================
struct TokenLearnerImpl : torch::nn::Module {
    int64_t num_tokens;
    torch::nn::Conv2d attn{nullptr};

    TokenLearnerImpl(int64_t dim, int64_t num_tokens_) : num_tokens(num_tokens_) {
        attn = register_module("attn",
            torch::nn::Conv2d(torch::nn::Conv2dOptions(dim, num_tokens_, 1).bias(false)));
    }

    // x: (B, C, H, W) -> (B, num_tokens, C)
    torch::Tensor forward(torch::Tensor x) {
        auto B = x.size(0);
        auto C = x.size(1);
        auto H = x.size(2);
        auto W = x.size(3);

        auto attn_map = attn->forward(x); // (B, num_tokens, H, W)
        attn_map = attn_map.view({B, num_tokens, H * W});
        attn_map = torch::softmax(attn_map, -1); // 空間方向

        auto x_flat = x.view({B, C, H * W}).transpose(1, 2); // (B, HW, C)
        auto tokens = torch::bmm(attn_map, x_flat); // (B, num_tokens, C)
        return tokens;
    }
};
TORCH_MODULE(TokenLearner);

// ============================================================
//  3. 簡易画像エンコーダ (CNN + FiLM)
// ============================================================
struct ImageEncoderImpl : torch::nn::Module {
    torch::nn::Conv2d conv1{nullptr};
    torch::nn::BatchNorm2d bn1{nullptr};
    torch::nn::Conv2d proj{nullptr};
    torch::nn::BatchNorm2d out_bn{nullptr};
    FiLM film{nullptr};

    ImageEncoderImpl(int64_t lang_dim = 512, int64_t output_dim = 512) {
        conv1 = register_module("conv1",
            torch::nn::Conv2d(torch::nn::Conv2dOptions(3, 64, 7).stride(2).padding(3).bias(false)));
        bn1 = register_module("bn1", torch::nn::BatchNorm2d(64));

        // 簡易ブロック
        block1 = register_module("block1",
            torch::nn::Sequential(
                torch::nn::Conv2d(torch::nn::Conv2dOptions(64, 128, 3).stride(2).padding(1).bias(false)),
                torch::nn::BatchNorm2d(128),
                torch::nn::SiLU()
            ));
        block2 = register_module("block2",
            torch::nn::Sequential(
                torch::nn::Conv2d(torch::nn::Conv2dOptions(128, 256, 3).stride(2).padding(1).bias(false)),
                torch::nn::BatchNorm2d(256),
                torch::nn::SiLU()
            ));
        block3 = register_module("block3",
            torch::nn::Sequential(
                torch::nn::Conv2d(torch::nn::Conv2dOptions(256, 512, 3).stride(2).padding(1).bias(false)),
                torch::nn::BatchNorm2d(512),
                torch::nn::SiLU()
            ));

        film = register_module("film", FiLM(lang_dim, 512));
        proj = register_module("proj",
            torch::nn::Conv2d(torch::nn::Conv2dOptions(512, output_dim, 1).bias(false)));
        out_bn = register_module("out_bn", torch::nn::BatchNorm2d(output_dim));
    }

    torch::nn::Sequential block1{nullptr}, block2{nullptr}, block3{nullptr};

    // image: (B, 3, H, W), lang_embed: (B, lang_dim)
    torch::Tensor forward(torch::Tensor image, torch::Tensor lang_embed) {
        auto x = torch::silu(bn1->forward(conv1->forward(image)));
        x = block1->forward(x);
        x = block2->forward(x);
        x = block3->forward(x); // (B, 512, H', W')
        x = film->forward(x, lang_embed);
        x = out_bn->forward(proj->forward(x)); // (B, output_dim, H', W')
        return x;
    }
};
TORCH_MODULE(ImageEncoder);

// ============================================================
//  4. 位置エンコーディング
// ============================================================
struct PositionalEncoding1D : torch::nn::Module {
    torch::Tensor pe;

    PositionalEncoding1D(int64_t dim, int64_t max_len = 5000) {
        pe = torch::zeros({max_len, dim});
        auto position = torch::arange(0, max_len, torch::kFloat32).unsqueeze(1);
        auto div_term = torch::exp(
            torch::arange(0, dim, 2, torch::kFloat32) *
            (-std::log(10000.0) / static_cast<float>(dim)));

        auto pe_a = pe.accessor<float, 2>();
        auto pos_acc = position.accessor<float, 2>();
        auto div_acc = div_term.accessor<float, 1>();

        for (int64_t i = 0; i < max_len; ++i) {
            for (int64_t j = 0; j < dim; j += 2) {
                float val = pos_acc[i][0] * div_acc[j / 2];
                pe_a[i][j] = std::sin(val);
                if (j + 1 < dim) pe_a[i][j + 1] = std::cos(val);
            }
        }
        pe = pe.unsqueeze(0); // (1, max_len, dim)
        register_buffer("pe", pe);
    }

    torch::Tensor forward(torch::Tensor x) {
        return x + pe.slice(1, 0, x.size(1)).to(x.device());
    }
};

// ============================================================
//  5. ActionTokenizer
// ============================================================
class ActionTokenizer {
public:
    int64_t bins = 256;

    // action: (..., action_dim) in [-1, 1]
    torch::Tensor discretize(const torch::Tensor& action) const {
        auto action_norm = torch::clamp(action, -1.0, 1.0);
        auto tokens = ((action_norm + 1.0) / 2.0 * (bins - 1)).to(torch::kLong);
        return torch::clamp(tokens, 0, bins - 1);
    }

    // tokens: (..., action_dim) -> action in [-1, 1]
    torch::Tensor tokens_to_continuous(const torch::Tensor& tokens) const {
        auto t = tokens.to(torch::kFloat32);
        return t / (bins - 1) * 2.0 - 1.0;
    }
};

// ============================================================
//  6. RT-1 Model
// ============================================================
struct RT1ModelImpl : torch::nn::Module {
    int64_t num_images;
    int64_t tokens_per_image;
    int64_t num_action_tokens;
    int64_t action_bins;
    int64_t d_model;

    ImageEncoder image_encoder{nullptr};
    TokenLearner token_learner{nullptr};
    torch::nn::Linear image_token_proj{nullptr};
    std::shared_ptr<PositionalEncoding1D> pos_encoding;
    torch::nn::TransformerDecoder transformer_decoder{nullptr};
    torch::nn::Linear action_head{nullptr};
    torch::nn::Embedding action_token_embed{nullptr};

    RT1ModelImpl(int64_t lang_dim = 512,
                 int64_t image_dim = 512,
                 int64_t num_images_ = 7,
                 int64_t tokens_per_image_ = 8,
                 int64_t num_action_tokens_ = 11,
                 int64_t action_bins_ = 256,
                 int64_t d_model_ = 512,
                 int64_t nhead = 8,
                 int64_t num_decoder_layers = 6,
                 int64_t dim_feedforward = 2048,
                 double dropout = 0.1)
        : num_images(num_images_),
          tokens_per_image(tokens_per_image_),
          num_action_tokens(num_action_tokens_),
          action_bins(action_bins_),
          d_model(d_model_) {

        image_encoder = register_module("image_encoder",
            ImageEncoder(lang_dim, image_dim));
        token_learner = register_module("token_learner",
            TokenLearner(image_dim, tokens_per_image_));
        image_token_proj = register_module("image_token_proj",
            torch::nn::Linear(torch::nn::LinearOptions(image_dim, d_model_)));

        pos_encoding = std::make_shared<PositionalEncoding1D>(d_model_, 5000);
        register_module("pos_encoding", pos_encoding);

        torch::nn::TransformerDecoderLayerOptions decoder_opts(d_model_, nhead);
        decoder_opts.dim_feedforward(dim_feedforward);
        decoder_opts.dropout(dropout);
        decoder_opts.activation(torch::kGELU);
        decoder_opts.norm_first(true);

        auto layer = torch::nn::TransformerDecoderLayer(decoder_opts);
        transformer_decoder = register_module("transformer_decoder",
            torch::nn::TransformerDecoder(
                torch::nn::TransformerDecoderOptions(layer, num_decoder_layers)));

        action_head = register_module("action_head",
            torch::nn::Linear(torch::nn::LinearOptions(d_model_, action_bins_)));
        action_token_embed = register_module("action_token_embed",
            torch::nn::Embedding(torch::nn::EmbeddingOptions(action_bins_, d_model_)));

        // Xavier初期化
        for (auto& p : named_parameters()) {
            auto t = p.value();
            if (t.dim() > 1) {
                torch::nn::init::xavier_uniform_(t);
            }
        }
    }

    // images: (B, T, C, H, W), lang_embed: (B, lang_dim)
    // -> logits: (B, num_action_tokens, action_bins)
    torch::Tensor forward(torch::Tensor images, torch::Tensor lang_embed,
                          c10::optional<torch::Tensor> action_tokens = {}) {
        auto B = images.size(0);
        auto T = images.size(1);
        auto C = images.size(2);
        auto H = images.size(3);
        auto W = images.size(4);

        // 画像エンコード
        auto images_flat = images.view({B * T, C, H, W});
        auto lang_rep = lang_embed.unsqueeze(1).repeat({1, static_cast<int64_t>(T), 1})
                               .view({B * T, -1});

        auto features = image_encoder->forward(images_flat, lang_rep); // (B*T, image_dim, H', W')
        auto tokens = token_learner->forward(features); // (B*T, tokens_per_image, image_dim)
        tokens = tokens.view({B, T * tokens_per_image, -1});
        tokens = image_token_proj->forward(tokens); // (B, num_image_tokens, d_model)
        tokens = pos_encoding->forward(tokens);

        auto memory = tokens.transpose(0, 1); // (S, B, E) for transformer

        torch::Tensor output;
        if (action_tokens.has_value() && this->is_training()) {
            // 学習時: 教師強制
            auto tgt = action_token_embed->forward(action_tokens.value()); // (B, A, d_model)
            tgt = pos_encoding->forward(tgt).transpose(0, 1); // (A, B, d_model)

            auto tgt_mask = torch::nn::Transformer::generate_square_subsequent_mask(
                num_action_tokens, images.device());

            output = transformer_decoder->forward(tgt, memory, tgt_mask);
            output = output.transpose(0, 1); // (B, A, d_model)
        } else {
            // 推論時: 自己回帰生成
            output = autoregressive_generate(memory, images.device());
        }

        auto logits = action_head->forward(output); // (B, A, action_bins)
        return logits;
    }

    torch::Tensor autoregressive_generate(torch::Tensor memory, torch::Device device) {
        int64_t B = memory.size(1);
        auto generated = torch::zeros({B, num_action_tokens}, torch::TensorOptions().dtype(torch::kLong).device(device));
        std::vector<torch::Tensor> outputs;

        for (int64_t t = 0; t < num_action_tokens; ++t) {
            auto tgt = action_token_embed->forward(generated.slice(1, 0, t + 1));
            tgt = pos_encoding->forward(tgt).transpose(0, 1); // (t+1, B, d_model)

            auto tgt_mask = torch::nn::Transformer::generate_square_subsequent_mask(
                t + 1, device);

            auto out = transformer_decoder->forward(tgt, memory, tgt_mask);
            outputs.push_back(out.slice(0, t, t + 1)); // 最新の出力のみ
        }

        auto output = torch::cat(outputs, 0).transpose(0, 1); // (B, A, d_model)
        return output;
    }

    // 推論用ラッパー
    torch::Tensor predict_action(torch::Tensor images, torch::Tensor lang_embed) {
        this->eval();
        torch::NoGradGuard no_grad;
        auto logits = forward(images, lang_embed);
        return std::get<1>(torch::max(logits, -1)); // (B, A)
    }
};
TORCH_MODULE(RT1Model);

// ============================================================
//  7. main (推論デモ)
// ============================================================
int main() {
    torch::manual_seed(42);
    torch::Device device(torch::kCPU);
    if (torch::cuda::is_available()) {
        device = torch::kCUDA;
    }
    std::cout << "Device: " << (device.is_cuda() ? "CUDA" : "CPU") << std::endl;

    // モデル作成
    auto model = RT1Model(
        /*lang_dim=*/512,
        /*image_dim=*/512,
        /*num_images=*/7,
        /*tokens_per_image=*/8,
        /*num_action_tokens=*/11,
        /*action_bins=*/256,
        /*d_model=*/512,
        /*nhead=*/8,
        /*num_decoder_layers=*/6,
        /*dim_feedforward=*/2048,
        /*dropout=*/0.1
    )->to(device);

    auto params = model->parameters();
    int64_t total_params = 0;
    for (const auto& p : params) {
        total_params += p.numel();
    }
    std::cout << "Total parameters: " << total_params << std::endl;

    // ダミー入力
    int64_t B = 2;
    auto images = torch::randn({B, 7, 3, 224, 224}, device);
    auto lang_embed = torch::randn({B, 512}, device);

    // 推論
    auto action_tokens = model->predict_action(images, lang_embed);
    std::cout << "Predicted action tokens shape: "
              << action_tokens.sizes() << std::endl;

    // トークン -> 連続アクション
    ActionTokenizer tokenizer;
    auto action_continuous = tokenizer.tokens_to_continuous(action_tokens);
    std::cout << "Action continuous shape: " << action_continuous.sizes() << std::endl;
    std::cout << "Action range: [" << action_continuous.min().item<float>()
              << ", " << action_continuous.max().item<float>() << "]" << std::endl;

    std::cout << "RT-1 C++ inference check passed." << std::endl;
    return 0;
}
