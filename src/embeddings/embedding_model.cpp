#include "embeddings.hpp"

#include <cmath>
#include <functional>
#include <numeric>

namespace search {

// ─── PlaceholderEmbeddingModel ───────────────────────────────────────────────
//
// Generates a deterministic pseudo-random vector from the text's hash.
// This is only for bootstrapping / testing.  Swap in a real model later.

PlaceholderEmbeddingModel::PlaceholderEmbeddingModel(size_t dim) : dim_(dim) {}

Embedding PlaceholderEmbeddingModel::embed(const std::string &text) {
  Embedding vec(dim_);

  // Deterministic seed from text hash
  std::hash<std::string> hasher;
  size_t seed = hasher(text);

  // Simple linear-congruential generator seeded by the hash
  auto lcg = [&seed]() -> float {
    seed = seed * 6364136223846793005ULL + 1442695040888963407ULL;
    return static_cast<float>(seed & 0xFFFF) / 65535.0f;
  };

  for (size_t i = 0; i < dim_; ++i) {
    vec[i] = lcg() * 2.0f - 1.0f; // range [-1, 1]
  }

  // L2 normalise so cosine similarity works correctly
  float norm =
      std::sqrt(std::inner_product(vec.begin(), vec.end(), vec.begin(), 0.0f));
  if (norm > 0.0f) {
    for (auto &v : vec)
      v /= norm;
  }

  return vec;
}

std::vector<Embedding>
PlaceholderEmbeddingModel::embed_batch(const std::vector<std::string> &texts) {
  std::vector<Embedding> results;
  results.reserve(texts.size());
  for (const auto &t : texts) {
    results.push_back(embed(t));
  }
  return results;
}

size_t PlaceholderEmbeddingModel::embedding_dim() const { return dim_; }

} // namespace search
