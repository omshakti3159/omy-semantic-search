#include "onnx_embedding_model.hpp"

#include <cmath>
#include <fstream>
#include <iostream>
#include <numeric>
#include <onnxruntime_cxx_api.h>
#include <sstream>

namespace search {

// ─── Tokenizer Implementation ────────────────────────────────────────────────

bool WordPieceTokenizer::load_vocab(const std::string &vocab_path) {
  std::ifstream file(vocab_path);
  if (!file.is_open()) {
    std::cerr << "Failed to open vocab file: " << vocab_path << std::endl;
    return false;
  }

  std::string line;
  int64_t index = 0;
  while (std::getline(file, line)) {
    // Strip trailing newline/cr
    if (!line.empty() && line.back() == '\r')
      line.pop_back();
    if (!line.empty()) {
      vocab_[line] = index;
    }
    index++;
  }
  return true;
}

std::vector<int64_t> WordPieceTokenizer::encode(const std::string &text,
                                                size_t max_length) const {
  std::vector<int64_t> tokens;
  tokens.reserve(max_length);

  // Add [CLS]
  tokens.push_back(cls_token_id_);

  // Very basic whitespace splitting for demo purposes.
  // In production, use a proper comprehensive tokenizer logic (handling
  // punctuation, etc.)
  std::stringstream ss(text);
  std::string word;

  while (ss >> word) {
    if (tokens.size() >= max_length - 1)
      break; // Leave room for [SEP]

    // WordPiece simulation:
    // 1. Check if whole word is in vocab
    if (vocab_.count(word)) {
      tokens.push_back(vocab_.at(word));
      continue;
    }

    // 2. Simplistic fallback: map to [UNK]
    // Real logic would be: check prefixes, check ##suffixes
    // Since we are building an MVP, let's just use UNK for strict OOV for now
    // to keep code concise. A better approach would be to strip punctuation and
    // lowercase everything first.

    // Let's at least lowercase it manually for better hit rate
    std::string lower_word = word;
    std::transform(lower_word.begin(), lower_word.end(), lower_word.begin(),
                   ::tolower);

    if (vocab_.count(lower_word)) {
      tokens.push_back(vocab_.at(lower_word));
    } else {
      tokens.push_back(unk_token_id_);
    }
  }

  // Add [SEP]
  if (tokens.size() < max_length) {
    tokens.push_back(sep_token_id_);
  } else {
    tokens.back() = sep_token_id_;
  }

  return tokens;
}

// ─── ONNX Embedding Model Implementation ─────────────────────────────────────

struct OnnxEmbeddingModel::Impl {
  Ort::Env env;
  Ort::Session session;
  Ort::MemoryInfo memory_info;

  Impl(const std::string &model_path)
      : env(ORT_LOGGING_LEVEL_WARNING, "search_engine"), session(nullptr),
        memory_info(
            Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault)) {
    Ort::SessionOptions session_options;
    session_options.SetIntraOpNumThreads(1);
    session_options.SetGraphOptimizationLevel(
        GraphOptimizationLevel::ORT_ENABLE_BASIC);

    session = Ort::Session(env, model_path.c_str(), session_options);
  }
};

OnnxEmbeddingModel::OnnxEmbeddingModel(const std::string &model_path,
                                       const std::string &vocab_path)
    : impl_(std::make_unique<Impl>(model_path)) {
  if (!tokenizer_.load_vocab(vocab_path)) {
    throw std::runtime_error("Failed to load vocabulary");
  }
}

OnnxEmbeddingModel::~OnnxEmbeddingModel() = default;

size_t OnnxEmbeddingModel::embedding_dim() const {
  return 384; // Fixed for all-MiniLM-L6-v2
}

Embedding OnnxEmbeddingModel::embed(const std::string &text) {
  if (text.empty())
    return Embedding(embedding_dim(), 0.0f);

  // 1. Tokenize
  std::vector<int64_t> input_ids = tokenizer_.encode(text);
  size_t batch_size = 1;
  size_t seq_len = input_ids.size();

  std::vector<int64_t> attention_mask(seq_len, 1);
  std::vector<int64_t> token_type_ids(seq_len, 0);

  // 2. Create Tensors
  std::vector<int64_t> input_shape = {(int64_t)batch_size, (int64_t)seq_len};

  auto input_ids_tensor = Ort::Value::CreateTensor<int64_t>(
      impl_->memory_info, input_ids.data(), input_ids.size(),
      input_shape.data(), input_shape.size());

  auto attention_mask_tensor = Ort::Value::CreateTensor<int64_t>(
      impl_->memory_info, attention_mask.data(), attention_mask.size(),
      input_shape.data(), input_shape.size());

  auto token_type_ids_tensor = Ort::Value::CreateTensor<int64_t>(
      impl_->memory_info, token_type_ids.data(), token_type_ids.size(),
      input_shape.data(), input_shape.size());

  // 3. Run Inference
  const char *input_names[] = {"input_ids", "attention_mask", "token_type_ids"};
  const char *output_names[] = {
      "last_hidden_state"}; // We want the last hidden state

  Ort::Value inputs[] = {std::move(input_ids_tensor),
                         std::move(attention_mask_tensor),
                         std::move(token_type_ids_tensor)};

  // Note: session.Run returns a std::vector<Ort::Value>
  // We expect 1 output tensor: [batch_size, seq_len, hidden_size] e.g. [1, 12,
  // 384]
  auto output_tensors = impl_->session.Run(
      Ort::RunOptions{nullptr}, input_names, inputs, 3, output_names, 1);

  // 4. Mean Pooling
  // We need to average the vectors for all tokens (usually ignoring padding,
  // but here mask is all 1s). The output tensor is float.
  float *floatarr = output_tensors[0].GetTensorMutableData<float>();

  // Dimensions
  auto type_info = output_tensors[0].GetTensorTypeAndShapeInfo();
  auto shape = type_info.GetShape(); // [1, seq_len, 384]

  size_t hidden_size = shape[2];
  Embedding embedding(hidden_size, 0.0f);

  // Sum up all token vectors
  for (size_t i = 0; i < seq_len; ++i) {
    for (size_t j = 0; j < hidden_size; ++j) {
      embedding[j] += floatarr[i * hidden_size + j];
    }
  }

  // Average
  for (float &val : embedding) {
    val /= static_cast<float>(seq_len);
  }

  // L2 Normalize
  float norm = std::sqrt(std::inner_product(embedding.begin(), embedding.end(),
                                            embedding.begin(), 0.0f));
  if (norm > 0.0f) {
    for (float &val : embedding)
      val /= norm;
  }

  return embedding;
}

std::vector<Embedding>
OnnxEmbeddingModel::embed_batch(const std::vector<std::string> &texts) {
  std::vector<Embedding> results;
  results.reserve(texts.size());
  for (const auto &text : texts) {
    results.push_back(embed(text));
  }
  return results;
}

} // namespace search
