#pragma once

#include "embeddings.hpp"
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

// Forward declaration to avoid including the heavy ONNX header in the public
// API if possible, but for simplicity/pimpl we might just use the header or
// void*. For now, let's just include the header implementation details in the
// cpp file and use a PIMPL or just include the header if we want to be simple.
//
// Actually, to keep compile times low and avoid dependency leakage, let's use
// PIMPL or just standard member variables if we can include the header. Since
// we are setting up include dirs, let's forward declare the Ort::Session etc if
// we can, but they are usually typedefs or inner classes.
//
// Let's stick to a clean interface.

namespace search {

class WordPieceTokenizer {
public:
  bool load_vocab(const std::string &vocab_path);
  std::vector<int64_t> encode(const std::string &text,
                              size_t max_length = 512) const;

private:
  std::unordered_map<std::string, int64_t> vocab_;
  int64_t unk_token_id_ = 100;
  int64_t cls_token_id_ = 101;
  int64_t sep_token_id_ = 102;
  int64_t pad_token_id_ = 0;
};

class OnnxEmbeddingModel : public IEmbeddingModel {
public:
  OnnxEmbeddingModel(const std::string &model_path,
                     const std::string &vocab_path);
  ~OnnxEmbeddingModel() override;

  Embedding embed(const std::string &text) override;
  std::vector<Embedding>
  embed_batch(const std::vector<std::string> &texts) override;
  size_t embedding_dim() const override;

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
  WordPieceTokenizer tokenizer_;
};

} // namespace search
