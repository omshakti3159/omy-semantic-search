#pragma once

#include "embeddings.hpp"
#include <nlohmann/json.hpp>

#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

namespace search {

/**
 * @brief Represents a single document stored in the search index.
 */
struct Document {
  std::string id;
  std::string title;
  std::string content;
  Embedding embedding;          // precomputed embedding vector
  nlohmann::json metadata = {}; // arbitrary extra fields
};

/**
 * @brief A single search result returned to the caller.
 */
struct SearchResult {
  std::string id;
  std::string title;
  std::string content;
  float score; // cosine similarity
  nlohmann::json metadata;
};

class SearchEngine {
public:
  explicit SearchEngine(std::shared_ptr<IEmbeddingModel> model);

  /**
   * @brief Add a document to the index.
   * @return The assigned document ID.
   */
  std::string add_document(const std::string &title, const std::string &content,
                           const nlohmann::json &metadata = {});

  /**
   * @brief Semantic search: find the top-k most relevant documents.
   * @param query The search query string.
   * @param top_k Number of results to return.
   * @param category Optional category to filter by (e.g., "groceries").
   */
  std::vector<SearchResult>
  search(const std::string &query, size_t top_k = 5,
         std::optional<std::string> category = std::nullopt);

  /**
   * @brief Return the total number of indexed documents.
   */
  size_t document_count() const;

private:
  float cosine_similarity(const Embedding &a, const Embedding &b) const;
  std::string generate_id() const;

  std::shared_ptr<IEmbeddingModel> model_;
  std::unordered_map<std::string, Document> documents_;
  mutable std::mutex mu_;

  // Auto-intent detection
  std::unordered_map<std::string, Embedding> category_embeddings_;
  std::optional<std::string> detect_intent(const Embedding &query_emb,
                                           float &confidence) const;
};

} // namespace search
